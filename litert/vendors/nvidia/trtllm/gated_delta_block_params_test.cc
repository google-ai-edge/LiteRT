// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// What the gated delta block (gated_delta_block.h) and the short convolution
// (gated_delta.h) decide on the host, before anything reaches a device: which
// parameters they take, and the workspace the block asks for. Runs without a
// GPU.

#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"

namespace {

// A decode step the block takes: 24 value heads over 8 key heads.
LiteRtNvidiaGatedDeltaBlockParams DecodeParams() {
  LiteRtNvidiaGatedDeltaBlockParams p = {};
  p.tokens = 1;
  p.key_heads = 8;
  p.value_heads = 24;
  p.key_dim = 128;
  p.value_dim = 128;
  p.eps = 1e-6f;
  p.norm_eps = 1e-6f;
  return p;
}

// The floats a launch keeps per row: q and k, v and the update's output, and
// the two gates of every value head.
size_t RowFloats(const LiteRtNvidiaGatedDeltaBlockParams& p) {
  return 2 * static_cast<size_t>(p.key_heads) * p.key_dim +
         2 * static_cast<size_t>(p.value_heads) * p.value_dim +
         2 * static_cast<size_t>(p.value_heads);
}

TEST(GatedDeltaBlockParamsTest, TakesTheHeadsOfTheRecurrence) {
  LiteRtNvidiaGatedDeltaBlockParams p = DecodeParams();
  EXPECT_TRUE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  p.tokens = 4096;
  EXPECT_TRUE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  for (const int32_t key_dim : {64, 256}) {
    p = DecodeParams();
    p.key_dim = key_dim;
    EXPECT_TRUE(LiteRtNvidiaGatedDeltaBlockSupports(&p)) << key_dim;
  }
  for (const int32_t value_dim : {32, 96, 544}) {
    p = DecodeParams();
    p.value_dim = value_dim;
    EXPECT_TRUE(LiteRtNvidiaGatedDeltaBlockSupports(&p)) << value_dim;
  }
  p = DecodeParams();
  p.sigmoid_gate = 1;
  EXPECT_TRUE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
}

TEST(GatedDeltaBlockParamsTest, RefusesOtherHeads) {
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(nullptr));
  LiteRtNvidiaGatedDeltaBlockParams p = DecodeParams();
  p.tokens = 0;
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  p = DecodeParams();
  p.key_dim = 96;
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  p = DecodeParams();
  p.value_dim = 48;
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  p = DecodeParams();
  p.value_heads = 20;  // not a multiple of the key heads
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  p = DecodeParams();
  p.key_heads = 0;
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  // More heads than a launch has blocks along its second dimension.
  p = DecodeParams();
  p.key_heads = 16384;
  p.value_heads = 32768;
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
}

TEST(GatedDeltaBlockParamsTest, RefusesEpsilonsThatAreNotNonNegative) {
  const float bad[] = {-1e-6f, std::numeric_limits<float>::quiet_NaN()};
  for (const float eps : bad) {
    LiteRtNvidiaGatedDeltaBlockParams p = DecodeParams();
    p.eps = eps;
    EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p)) << "eps " << eps;
    EXPECT_EQ(LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&p), 0u);
    p = DecodeParams();
    p.norm_eps = eps;
    EXPECT_FALSE(LiteRtNvidiaGatedDeltaBlockSupports(&p)) << "norm " << eps;
    EXPECT_EQ(LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&p), 0u);
  }
  LiteRtNvidiaGatedDeltaBlockParams p = DecodeParams();
  p.eps = 0.0f;
  p.norm_eps = 0.0f;
  EXPECT_TRUE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
}

// The workspace holds the update's operands and output in its layout, the
// valid length of a masked chunk, and the update's own workspace: the rows'
// floats, an int32, what the update asks for, and less than a kilobyte of
// alignment per part.
TEST(GatedDeltaBlockParamsTest, WorkspaceHoldsTheUpdatesOperands) {
  for (const int32_t tokens : {1, 7, 1024}) {
    LiteRtNvidiaGatedDeltaBlockParams p = DecodeParams();
    p.tokens = tokens;
    const size_t bytes = LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&p);
    const LiteRtNvidiaGatedDeltaParams update = {
        p.value_heads, p.key_heads, p.tokens, p.key_dim, p.value_dim};
    const size_t update_bytes =
        LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&update);
    EXPECT_EQ(update_bytes > 0, tokens >= 16) << tokens;
    const size_t needed =
        static_cast<size_t>(tokens) * RowFloats(p) * sizeof(float) +
        sizeof(int32_t) + update_bytes;
    EXPECT_GE(bytes, needed) << tokens;
    EXPECT_LT(bytes, needed + 8 * 256) << tokens;
    EXPECT_EQ(bytes % 256, 0u) << tokens;
  }
  LiteRtNvidiaGatedDeltaBlockParams p = DecodeParams();
  p.key_dim = 96;
  EXPECT_EQ(LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&p), 0u);
  EXPECT_EQ(LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(nullptr), 0u);
}

// The launch returns before it touches the device or any of its operands.
TEST(GatedDeltaBlockParamsTest, LaunchRefusesWhatItDoesNotTake) {
  float operand = 0.0f;
  LiteRtNvidiaGatedDeltaBlockParams p = DecodeParams();
  p.key_dim = 96;
  EXPECT_EQ(LiteRtNvidiaLaunchGatedDeltaBlock(
                &p, &operand, &operand, &operand, &operand, &operand, &operand,
                nullptr, &operand, &operand, &operand, nullptr),
            cudaErrorInvalidValue);
  // A workspace is not optional, a mask is.
  p = DecodeParams();
  EXPECT_EQ(LiteRtNvidiaLaunchGatedDeltaBlock(
                &p, &operand, &operand, &operand, &operand, &operand, &operand,
                nullptr, &operand, &operand, nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchGatedDeltaBlock(
                &p, &operand, &operand, &operand, &operand, &operand, nullptr,
                nullptr, &operand, &operand, &operand, nullptr),
            cudaErrorInvalidValue);
}

// The short convolution takes the same sizes in either layout of its state
// and weight.
TEST(ShortConvParamsTest, TakesBothLayouts) {
  for (const int32_t channels_last : {0, 1}) {
    LiteRtNvidiaShortConvParams p = {4100, 1, 4, 1, channels_last};
    EXPECT_TRUE(LiteRtNvidiaShortConvSupports(&p)) << channels_last;
    p.tokens = 65535;
    p.taps = 16;
    EXPECT_TRUE(LiteRtNvidiaShortConvSupports(&p)) << channels_last;
    p.taps = 17;
    EXPECT_FALSE(LiteRtNvidiaShortConvSupports(&p)) << channels_last;
    p.taps = 1;
    EXPECT_FALSE(LiteRtNvidiaShortConvSupports(&p)) << channels_last;
    p.taps = 4;
    p.tokens = 65536;
    EXPECT_FALSE(LiteRtNvidiaShortConvSupports(&p)) << channels_last;
  }
  // A launch that lacks an operand returns before it touches the device.
  const LiteRtNvidiaShortConvParams p = {16, 1, 4, 0, 1};
  float operand = 0.0f;
  EXPECT_EQ(LiteRtNvidiaLaunchShortConv(&p, &operand, &operand, nullptr,
                                        nullptr, &operand, &operand, nullptr),
            cudaErrorInvalidValue);
}

TEST(ShortConvParamsTest, ValidatesResidualScaleAndDynamicHeads) {
  LiteRtNvidiaShortConvParams p = {1024, 1, 4, 0, 1, 0.4472136f, 0};
  EXPECT_TRUE(LiteRtNvidiaShortConvSupports(&p));
  p.residual_scale = 0.3333333f;
  p.num_heads = 8;
  EXPECT_TRUE(LiteRtNvidiaShortConvSupports(&p));

  for (const float bad_scale : {-0.1f, std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity()}) {
    LiteRtNvidiaShortConvParams bad = p;
    bad.residual_scale = bad_scale;
    EXPECT_FALSE(LiteRtNvidiaShortConvSupports(&bad));
  }
  {
    LiteRtNvidiaShortConvParams bad = p;
    bad.num_heads = -1;
    EXPECT_FALSE(LiteRtNvidiaShortConvSupports(&bad));
  }
  {
    LiteRtNvidiaShortConvParams bad = p;
    bad.num_heads = 7;  // does not divide 1024
    EXPECT_FALSE(LiteRtNvidiaShortConvSupports(&bad));
  }
  // Launch enforces dyn_weight presence matches num_heads > 0.
  float operand = 0.0f;
  EXPECT_EQ(LiteRtNvidiaLaunchShortConvWithDynamic(
                &p, &operand, &operand, &operand, /*dyn_weight=*/nullptr,
                nullptr, &operand, &operand, nullptr),
            cudaErrorInvalidValue);
  LiteRtNvidiaShortConvParams static_p = p;
  static_p.num_heads = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchShortConvWithDynamic(
                &static_p, &operand, &operand, &operand,
                /*dyn_weight=*/&operand, nullptr, &operand, &operand, nullptr),
            cudaErrorInvalidValue);
}

LiteRtNvidiaFusedGatedDeltaBlockParams FusedDecodeParams() {
  LiteRtNvidiaFusedGatedDeltaBlockParams p = {};
  p.block = DecodeParams();
  const int32_t channels = 2 * p.block.key_heads * p.block.key_dim +
                           p.block.value_heads * p.block.value_dim;
  const int32_t zba = p.block.value_heads * (p.block.value_dim + 2);
  p.taps = 4;
  p.silu = 1;
  p.channels_last = 1;
  p.proj_stride = channels + zba;
  p.conv_offset = 0;
  p.zba_offset = channels;
  return p;
}

TEST(FusedGatedDeltaBlockParamsTest, TakesValidShapesAndOffsets) {
  LiteRtNvidiaFusedGatedDeltaBlockParams p = FusedDecodeParams();
  EXPECT_TRUE(LiteRtNvidiaFusedGatedDeltaBlockSupports(&p));
  // Larger stride and reversed member order (zba before conv).
  const int32_t channels = 2 * p.block.key_heads * p.block.key_dim +
                           p.block.value_heads * p.block.value_dim;
  const int32_t zba = p.block.value_heads * (p.block.value_dim + 2);
  p.proj_stride = channels + zba + 256;
  p.zba_offset = 64;
  p.conv_offset = 64 + zba + 32;
  EXPECT_TRUE(LiteRtNvidiaFusedGatedDeltaBlockSupports(&p));
  p.channels_last = 0;
  p.silu = 0;
  p.taps = 16;
  p.block.tokens = 1024;
  p.block.sigmoid_gate = 1;
  EXPECT_TRUE(LiteRtNvidiaFusedGatedDeltaBlockSupports(&p));
  EXPECT_EQ(LiteRtNvidiaFusedGatedDeltaBlockWorkspaceBytes(&p),
            LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&p.block));
}

TEST(FusedGatedDeltaBlockParamsTest, RefusesInvalidParamsAndNullOperands) {
  EXPECT_FALSE(LiteRtNvidiaFusedGatedDeltaBlockSupports(nullptr));
  EXPECT_EQ(LiteRtNvidiaFusedGatedDeltaBlockWorkspaceBytes(nullptr), 0u);
  auto check_bad = [](LiteRtNvidiaFusedGatedDeltaBlockParams p) {
    EXPECT_FALSE(LiteRtNvidiaFusedGatedDeltaBlockSupports(&p));
    EXPECT_EQ(LiteRtNvidiaFusedGatedDeltaBlockWorkspaceBytes(&p), 0u);
  };
  {
    auto p = FusedDecodeParams();
    p.taps = 1;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.taps = 17;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.block.tokens = 65536;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.conv_offset = -1;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.zba_offset = -1;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.conv_offset = p.proj_stride - 10;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.zba_offset += 1;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.proj_stride = 0;
    check_bad(p);
  }
  {
    auto p = FusedDecodeParams();
    p.block.key_dim = 96;
    check_bad(p);
  }
  // Launch refuses null required operands before touching the device.
  const auto p = FusedDecodeParams();
  float operand = 0.0f;
  EXPECT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlock(
                &p, nullptr, &operand, &operand, &operand, &operand, &operand,
                &operand, nullptr, nullptr, &operand, &operand, &operand,
                &operand, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlock(
                &p, &operand, &operand, &operand, &operand, &operand, &operand,
                &operand, nullptr, nullptr, &operand, &operand, &operand,
                nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlock(
                &p, &operand, &operand, nullptr, &operand, &operand, &operand,
                &operand, nullptr, nullptr, &operand, &operand, &operand,
                &operand, nullptr),
            cudaErrorInvalidValue);

  LiteRtNvidiaFusedGatedDeltaBlockSplitParams sp = {};
  sp.block = DecodeParams();
  const int32_t channels = 2 * sp.block.key_heads * sp.block.key_dim +
                           sp.block.value_heads * sp.block.value_dim;
  const int32_t zba = sp.block.value_heads * (sp.block.value_dim + 2);
  sp.taps = 4;
  sp.silu = 1;
  sp.channels_last = 1;
  sp.conv_stride = channels + 32;
  sp.conv_offset = 16;
  sp.zba_stride = zba + 24;
  sp.zba_offset = 8;
  EXPECT_TRUE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&sp));
  EXPECT_EQ(LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&sp),
            LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&sp.block));
  EXPECT_FALSE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(nullptr));
  EXPECT_EQ(LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(nullptr), 0u);
  {
    auto bad = sp;
    bad.conv_offset = bad.conv_stride - channels + 1;
    EXPECT_FALSE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&bad));
    EXPECT_EQ(LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&bad), 0u);
  }
  {
    auto bad = sp;
    bad.zba_offset = bad.zba_stride - zba + 1;
    EXPECT_FALSE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&bad));
  }
  {
    auto bad = sp;
    bad.zba_stride = 0;
    EXPECT_FALSE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&bad));
  }
  EXPECT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
                &sp, nullptr, &operand, &operand, &operand, &operand, &operand,
                &operand, &operand, nullptr, nullptr, &operand, &operand,
                &operand, &operand, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
                &sp, &operand, nullptr, &operand, &operand, &operand, &operand,
                &operand, &operand, nullptr, nullptr, &operand, &operand,
                &operand, &operand, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
                &sp, &operand, &operand, &operand, &operand, &operand, &operand,
                &operand, &operand, nullptr, nullptr, nullptr, &operand,
                &operand, &operand, nullptr),
            cudaErrorInvalidValue);
}

}  // namespace
