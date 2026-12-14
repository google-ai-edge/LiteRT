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

#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_reference.h"

namespace {

namespace ref = litert::nvidia::gated_delta_reference;
using Operands = ref::BlockOperands;

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation Upload(const std::vector<float>& values) {
  void* pointer = nullptr;
  EXPECT_EQ(cudaMalloc(&pointer, values.size() * sizeof(float)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(pointer, values.data(), values.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return CudaAllocation(pointer);
}

std::vector<float> Download(const void* pointer, size_t count) {
  std::vector<float> values(count);
  EXPECT_EQ(cudaMemcpy(values.data(), pointer, count * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return values;
}

// Deterministic values in [lo, hi).
std::vector<float> Fill(size_t count, uint32_t seed, float lo, float hi) {
  std::vector<float> values(count);
  uint32_t x = seed * 2654435761u + 1;
  for (auto& value : values) {
    x = x * 1664525u + 1013904223u;
    value = lo + (hi - lo) * static_cast<float>(x >> 8) / 16777216.0f;
  }
  return values;
}

Operands RandomOperands(const LiteRtNvidiaGatedDeltaBlockParams& p,
                        uint32_t seed) {
  const size_t n = p.tokens;
  const size_t keys = static_cast<size_t>(p.key_heads) * p.key_dim;
  const size_t values = static_cast<size_t>(p.value_heads) * p.value_dim;
  Operands in;
  in.conv_out = Fill(n * (2 * keys + values), seed, -1.0f, 1.0f);
  in.zba = Fill(n * (values + 2 * p.value_heads), seed + 1, -4.0f, 4.0f);
  in.a_log = Fill(p.value_heads, seed + 2, -2.0f, 0.5f);
  in.dt_bias = Fill(p.value_heads, seed + 3, -1.0f, 1.0f);
  in.norm_weight = Fill(p.value_dim, seed + 4, 0.5f, 1.5f);
  in.state = Fill(static_cast<size_t>(p.value_heads) * p.key_dim * p.value_dim,
                  seed + 5, -0.5f, 0.5f);
  return in;
}

void ExpectNear(const std::vector<float>& got, const std::vector<float>& want,
                float tolerance, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], tolerance * (1.0f + std::fabs(want[i])))
        << what << " index " << i;
  }
}

// The kernel's outputs for `in`, the new state in the state's own buffer
// when `in_place`.
struct Results {
  std::vector<float> out, state;
};

void Launch(const LiteRtNvidiaGatedDeltaBlockParams& p, const Operands& in,
            bool in_place, Results* results) {
  const size_t values = static_cast<size_t>(p.value_heads) * p.value_dim;
  const size_t workspace_bytes = LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&p);
  ASSERT_GT(workspace_bytes, 0u);
  void* workspace = nullptr;
  ASSERT_EQ(cudaMalloc(&workspace, workspace_bytes), cudaSuccess);
  const CudaAllocation d_workspace(workspace);
  auto d_conv = Upload(in.conv_out), d_zba = Upload(in.zba);
  auto d_a_log = Upload(in.a_log), d_dt_bias = Upload(in.dt_bias);
  auto d_norm = Upload(in.norm_weight), d_state = Upload(in.state);
  CudaAllocation d_mask = in.mask.has_value() ? Upload(*in.mask) : nullptr;
  auto d_out = Upload(std::vector<float>(p.tokens * values, 7.0f));
  CudaAllocation d_new =
      in_place ? CudaAllocation() : Upload(std::vector<float>(in.state.size()));
  float* new_state =
      static_cast<float*>(in_place ? d_state.get() : d_new.get());
  ASSERT_EQ(
      LiteRtNvidiaLaunchGatedDeltaBlock(
          &p, static_cast<const float*>(d_conv.get()),
          static_cast<const float*>(d_zba.get()),
          static_cast<const float*>(d_a_log.get()),
          static_cast<const float*>(d_dt_bias.get()),
          static_cast<const float*>(d_norm.get()),
          static_cast<const float*>(d_state.get()),
          static_cast<const float*>(d_mask.get()),
          static_cast<float*>(d_out.get()), new_state, workspace, nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  results->out = Download(d_out.get(), p.tokens * values);
  results->state = Download(new_state, in.state.size());
}

void RunBlock(LiteRtNvidiaGatedDeltaBlockParams p,
              std::optional<std::vector<float>> mask, bool in_place) {
  SCOPED_TRACE(::testing::Message()
               << "tokens=" << p.tokens << " key_heads=" << p.key_heads
               << " value_heads=" << p.value_heads << " dk=" << p.key_dim
               << " dv=" << p.value_dim << " sigmoid=" << p.sigmoid_gate
               << " masked=" << mask.has_value() << " in_place=" << in_place);
  ASSERT_TRUE(LiteRtNvidiaGatedDeltaBlockSupports(&p));
  Operands in = RandomOperands(p, /*seed=*/31 + p.tokens);
  in.mask = std::move(mask);
  std::vector<float> want_out, want_state;
  ref::Block(p, in, want_out, want_state);
  Results got;
  ASSERT_NO_FATAL_FAILURE(Launch(p, in, in_place, &got));
  ExpectNear(got.out, want_out, 2e-4f, "out");
  ExpectNear(got.state, want_state, 2e-4f, "state");
}

// A mask that keeps the first `valid` of `tokens` rows.
std::vector<float> RightPadded(int tokens, int valid) {
  std::vector<float> mask(tokens, 0.0f);
  std::fill(mask.begin(), mask.begin() + valid, 1.0f);
  return mask;
}

constexpr float kEps = 1e-6f;

TEST(GatedDeltaBlockTest, DecodeMatchesReference) {
  // 24 value heads over 8 key heads of 128 x 128: many blocks of one row.
  RunBlock({1, 8, 24, 128, 128, kEps, kEps, 0}, std::nullopt,
           /*in_place=*/false);
  RunBlock({1, 8, 24, 128, 128, kEps, kEps, 0}, std::nullopt,
           /*in_place=*/true);
  RunBlock({1, 4, 4, 64, 32, kEps, kEps, 0}, std::nullopt, /*in_place=*/true);
  RunBlock({1, 1, 2, 256, 64, kEps, kEps, 0}, std::nullopt, /*in_place=*/true);
}

TEST(GatedDeltaBlockTest, PrefillMatchesReference) {
  RunBlock({37, 2, 6, 128, 64, kEps, kEps, 0}, std::nullopt,
           /*in_place=*/false);
  RunBlock({128, 2, 6, 128, 128, kEps, kEps, 0}, std::nullopt,
           /*in_place=*/true);
  RunBlock({9, 4, 4, 64, 32, kEps, kEps, 0}, std::nullopt, /*in_place=*/false);
  RunBlock({5, 1, 2, 256, 32, kEps, kEps, 0}, std::nullopt, /*in_place=*/true);
}

// Rows of more and of fewer values than a block has threads, and of a count
// its warps do not divide.
TEST(GatedDeltaBlockTest, ValueDimsAcrossTheBlockSize) {
  for (int value_dim : {32, 96, 160, 256, 544}) {
    RunBlock({7, 2, 4, 64, value_dim, kEps, kEps, 0}, std::nullopt,
             /*in_place=*/true);
  }
}

TEST(GatedDeltaBlockTest, SigmoidOutputGate) {
  RunBlock({1, 2, 6, 128, 64, kEps, kEps, 1}, std::nullopt, /*in_place=*/true);
  RunBlock({21, 2, 6, 128, 64, kEps, kEps, 1}, RightPadded(21, 13),
           /*in_place=*/true);
}

TEST(GatedDeltaBlockTest, EpsilonsOfTheNorms) {
  RunBlock({11, 2, 6, 128, 64, 1e-3f, 1e-2f, 0}, std::nullopt,
           /*in_place=*/true);
  RunBlock({11, 2, 6, 128, 64, 0.5f, 0.25f, 0}, std::nullopt,
           /*in_place=*/true);
}

TEST(GatedDeltaBlockTest, MaskDropsRightPaddedRows) {
  const LiteRtNvidiaGatedDeltaBlockParams p = {40, 2,    6,    128,
                                               64, kEps, kEps, 0};
  RunBlock(p, RightPadded(40, 17), /*in_place=*/true);
  RunBlock(p, RightPadded(40, 40), /*in_place=*/false);
  RunBlock(p, RightPadded(40, 1), /*in_place=*/false);
  RunBlock(p, RightPadded(40, 0), /*in_place=*/true);
  // More rows than the valid length's block has threads.
  RunBlock({600, 1, 1, 64, 32, kEps, kEps, 0}, RightPadded(600, 431),
           /*in_place=*/true);
}

// A mask may drop rows before the last one it keeps: the valid length covers
// them, and they go by their zeroed query and gates.
TEST(GatedDeltaBlockTest, MaskWithHoles) {
  std::vector<float> mask = RightPadded(24, 19);
  for (int t : {0, 5, 6, 11}) mask[t] = 0.0f;
  RunBlock({24, 2, 6, 128, 64, kEps, kEps, 0}, mask, /*in_place=*/true);
  RunBlock({24, 2, 6, 128, 64, kEps, kEps, 1}, mask, /*in_place=*/false);
}

// A masked chunk leaves the state as it was and outputs zeros, whatever its
// rows hold.
TEST(GatedDeltaBlockTest, DroppedRowsAreZeroAndLeaveTheState) {
  const LiteRtNvidiaGatedDeltaBlockParams p = {12, 2,    6,    128,
                                               64, kEps, kEps, 0};
  Operands in = RandomOperands(p, /*seed=*/77);
  in.mask = RightPadded(12, 5);
  Results first;
  ASSERT_NO_FATAL_FAILURE(Launch(p, in, /*in_place=*/true, &first));
  const size_t values = static_cast<size_t>(p.value_heads) * p.value_dim;
  for (size_t i = 5 * values; i < first.out.size(); ++i) {
    ASSERT_EQ(first.out[i], 0.0f) << "out " << i;
  }
  // Other values in the dropped rows change nothing.
  const size_t width =
      2 * static_cast<size_t>(p.key_heads) * p.key_dim + values;
  const size_t gates = values + 2 * p.value_heads;
  for (size_t i = 5 * width; i < in.conv_out.size(); ++i) in.conv_out[i] = 3.0f;
  for (size_t i = 5 * gates; i < in.zba.size(); ++i) in.zba[i] = -2.0f;
  Results second;
  ASSERT_NO_FATAL_FAILURE(Launch(p, in, /*in_place=*/false, &second));
  ASSERT_EQ(first.out, second.out);
  ASSERT_EQ(first.state, second.state);
  // And with no row kept, the state is the one that came in.
  in.mask = RightPadded(12, 0);
  Results none;
  ASSERT_NO_FATAL_FAILURE(Launch(p, in, /*in_place=*/true, &none));
  ASSERT_EQ(none.state, in.state);
  ASSERT_EQ(none.out, std::vector<float>(none.out.size(), 0.0f));
}

// A decode step under a mask takes no valid length: a dropped row goes by its
// zeroed query and gates alone.
TEST(GatedDeltaBlockTest, MaskedDecodeStep) {
  const LiteRtNvidiaGatedDeltaBlockParams p = {1, 2, 6, 128, 64, kEps, kEps, 0};
  RunBlock(p, std::vector<float>{1.0f}, /*in_place=*/true);
  RunBlock(p, std::vector<float>{0.0f}, /*in_place=*/true);
  Operands in = RandomOperands(p, /*seed=*/5);
  in.mask = std::vector<float>{0.0f};
  Results got;
  ASSERT_NO_FATAL_FAILURE(Launch(p, in, /*in_place=*/true, &got));
  ASSERT_EQ(got.state, in.state);
  ASSERT_EQ(got.out, std::vector<float>(got.out.size(), 0.0f));
}

template <typename T>
CudaAllocation UploadRaw(const std::vector<T>& values) {
  void* pointer = nullptr;
  EXPECT_EQ(cudaMalloc(&pointer, values.size() * sizeof(T)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(pointer, values.data(), values.size() * sizeof(T),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return CudaAllocation(pointer);
}

template <typename T>
std::vector<T> DownloadRaw(const void* pointer, size_t count) {
  std::vector<T> values(count);
  EXPECT_EQ(cudaMemcpy(values.data(), pointer, count * sizeof(T),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return values;
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

void ExpectFloatBitsEqual(const std::vector<float>& got,
                          const std::vector<float>& want, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    uint32_t gb = 0;
    uint32_t wb = 0;
    std::memcpy(&gb, &got[i], sizeof(gb));
    std::memcpy(&wb, &want[i], sizeof(wb));
    ASSERT_EQ(gb, wb) << what << " index " << i << " got=" << got[i]
                      << " want=" << want[i];
  }
}

void ExpectU16BitsEqual(const std::vector<uint16_t>& got,
                        const std::vector<uint16_t>& want, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_EQ(got[i], want[i])
        << what << " index " << i << " got=" << Bf16BitsToFloat(got[i])
        << " want=" << Bf16BitsToFloat(want[i]);
  }
}

struct FusedInputs {
  std::vector<uint16_t> proj;
  std::vector<float> conv_state;
  std::vector<float> conv_weight;
  std::vector<float> a_log;
  std::vector<float> dt_bias;
  std::vector<float> norm_weight;
  std::vector<float> state;
};

FusedInputs RandomFusedInputs(const LiteRtNvidiaFusedGatedDeltaBlockParams& p,
                              uint32_t seed) {
  const auto& b = p.block;
  const size_t keys = static_cast<size_t>(b.key_heads) * b.key_dim;
  const size_t values = static_cast<size_t>(b.value_heads) * b.value_dim;
  const size_t channels = 2 * keys + values;
  FusedInputs in;
  const auto proj_f32 =
      Fill(static_cast<size_t>(b.tokens) * p.proj_stride, seed, -2.0f, 2.0f);
  in.proj.resize(proj_f32.size());
  for (size_t i = 0; i < proj_f32.size(); ++i) {
    in.proj[i] = FloatToBf16Bits(proj_f32[i]);
  }
  in.conv_state =
      Fill(static_cast<size_t>(p.taps - 1) * channels, seed + 1, -1.0f, 1.0f);
  in.conv_weight =
      Fill(static_cast<size_t>(p.taps) * channels, seed + 2, -1.0f, 1.0f);
  in.a_log = Fill(b.value_heads, seed + 3, -2.0f, 0.5f);
  in.dt_bias = Fill(b.value_heads, seed + 4, -1.0f, 1.0f);
  in.norm_weight = Fill(b.value_dim, seed + 5, 0.5f, 1.5f);
  in.state = Fill(static_cast<size_t>(b.value_heads) * b.key_dim * b.value_dim,
                  seed + 6, -0.5f, 0.5f);
  return in;
}

void ExpectFusedImpl(const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& sp,
                     const FusedInputs& in,
                     const std::vector<uint16_t>& conv_proj,
                     const std::vector<uint16_t>& zba_proj,
                     std::optional<int32_t> valid_len,
                     std::optional<std::vector<float>> mask, bool in_place,
                     bool use_split_api) {
  const auto& b = sp.block;
  SCOPED_TRACE(::testing::Message()
               << "tokens=" << b.tokens << " kh=" << b.key_heads
               << " vh=" << b.value_heads << " dk=" << b.key_dim
               << " dv=" << b.value_dim << " taps=" << sp.taps
               << " silu=" << sp.silu << " cl=" << sp.channels_last
               << " sig=" << b.sigmoid_gate << " split=" << use_split_api
               << " conv_stride=" << sp.conv_stride << " conv_off="
               << sp.conv_offset << " zba_stride=" << sp.zba_stride
               << " zba_off=" << sp.zba_offset
               << " valid_len=" << (valid_len.has_value() ? *valid_len : -1)
               << " masked=" << mask.has_value() << " in_place=" << in_place);
  ASSERT_TRUE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&sp));

  const size_t keys = static_cast<size_t>(b.key_heads) * b.key_dim;
  const size_t values = static_cast<size_t>(b.value_heads) * b.value_dim;
  const size_t channels = 2 * keys + values;
  const size_t zba_cols = values + 2 * static_cast<size_t>(b.value_heads);

  // 1. Run fused kernel (single packed proj or split conv_proj + zba_proj).
  const size_t fused_ws_bytes =
      LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&sp);
  ASSERT_GT(fused_ws_bytes, 0u);
  void* fused_ws_raw = nullptr;
  ASSERT_EQ(cudaMalloc(&fused_ws_raw, fused_ws_bytes), cudaSuccess);
  const CudaAllocation d_fused_ws(fused_ws_raw);

  auto d_conv_proj = UploadRaw(conv_proj);
  CudaAllocation d_zba_proj =
      use_split_api ? UploadRaw(zba_proj) : CudaAllocation();
  auto d_conv_state = Upload(in.conv_state);
  auto d_conv_weight = Upload(in.conv_weight);
  auto d_a_log = Upload(in.a_log);
  auto d_dt_bias = Upload(in.dt_bias);
  auto d_norm = Upload(in.norm_weight);
  auto d_state = Upload(in.state);
  CudaAllocation d_valid = valid_len.has_value()
                               ? UploadRaw(std::vector<int32_t>{*valid_len})
                               : nullptr;
  CudaAllocation d_mask = mask.has_value() ? Upload(*mask) : nullptr;
  auto d_out = UploadRaw(
      std::vector<uint16_t>(static_cast<size_t>(b.tokens) * values, 0x3c00u));
  CudaAllocation d_new_conv =
      in_place ? CudaAllocation()
               : Upload(std::vector<float>(in.conv_state.size(), 9.0f));
  CudaAllocation d_new_state =
      in_place ? CudaAllocation()
               : Upload(std::vector<float>(in.state.size(), 9.0f));
  float* fused_new_conv =
      static_cast<float*>(in_place ? d_conv_state.get() : d_new_conv.get());
  float* fused_new_state =
      static_cast<float*>(in_place ? d_state.get() : d_new_state.get());

  if (use_split_api) {
    ASSERT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
                  &sp, d_conv_proj.get(), d_zba_proj.get(),
                  static_cast<const float*>(d_conv_state.get()),
                  static_cast<const float*>(d_conv_weight.get()),
                  static_cast<const float*>(d_a_log.get()),
                  static_cast<const float*>(d_dt_bias.get()),
                  static_cast<const float*>(d_norm.get()),
                  static_cast<const float*>(d_state.get()),
                  static_cast<const int32_t*>(d_valid.get()),
                  static_cast<const float*>(d_mask.get()), d_out.get(),
                  fused_new_conv, fused_new_state, fused_ws_raw, nullptr),
              cudaSuccess);
  } else {
    LiteRtNvidiaFusedGatedDeltaBlockParams single = {
        sp.block,       sp.taps,        sp.silu,      sp.channels_last,
        sp.conv_stride, sp.conv_offset, sp.zba_offset};
    ASSERT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlock(
                  &single, d_conv_proj.get(),
                  static_cast<const float*>(d_conv_state.get()),
                  static_cast<const float*>(d_conv_weight.get()),
                  static_cast<const float*>(d_a_log.get()),
                  static_cast<const float*>(d_dt_bias.get()),
                  static_cast<const float*>(d_norm.get()),
                  static_cast<const float*>(d_state.get()),
                  static_cast<const int32_t*>(d_valid.get()),
                  static_cast<const float*>(d_mask.get()), d_out.get(),
                  fused_new_conv, fused_new_state, fused_ws_raw, nullptr),
              cudaSuccess);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto got_out = DownloadRaw<uint16_t>(
      d_out.get(), static_cast<size_t>(b.tokens) * values);
  const auto got_conv_state = Download(fused_new_conv, in.conv_state.size());
  const auto got_state = Download(fused_new_state, in.state.size());

  // 2. Run standalone chain: BF16->FP32 -> ShortConv -> RoundToBf16 ->
  //    GatedDeltaBlock -> RoundToBf16.
  std::vector<float> x_f32(static_cast<size_t>(b.tokens) * channels);
  std::vector<float> zba_f32(static_cast<size_t>(b.tokens) * zba_cols);
  for (int32_t t = 0; t < b.tokens; ++t) {
    const size_t conv_row = static_cast<size_t>(t) * sp.conv_stride;
    const size_t zba_row = static_cast<size_t>(t) * sp.zba_stride;
    for (size_t c = 0; c < channels; ++c) {
      x_f32[static_cast<size_t>(t) * channels + c] =
          Bf16BitsToFloat(conv_proj[conv_row + sp.conv_offset + c]);
    }
    for (size_t c = 0; c < zba_cols; ++c) {
      zba_f32[static_cast<size_t>(t) * zba_cols + c] =
          Bf16BitsToFloat(zba_proj[zba_row + sp.zba_offset + c]);
    }
  }

  const LiteRtNvidiaShortConvParams conv_p = {static_cast<int32_t>(channels),
                                              b.tokens, sp.taps, sp.silu,
                                              sp.channels_last};
  ASSERT_TRUE(LiteRtNvidiaShortConvSupports(&conv_p));
  auto d_x = Upload(x_f32);
  auto d_chain_conv_state = Upload(in.conv_state);
  auto d_chain_conv_out = Upload(
      std::vector<float>(static_cast<size_t>(b.tokens) * channels, 0.0f));
  ASSERT_EQ(LiteRtNvidiaLaunchShortConv(
                &conv_p, static_cast<const float*>(d_x.get()),
                static_cast<const float*>(d_chain_conv_state.get()),
                static_cast<const float*>(d_conv_weight.get()),
                static_cast<const int32_t*>(d_valid.get()),
                static_cast<float*>(d_chain_conv_out.get()),
                static_cast<float*>(d_chain_conv_state.get()), nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  auto chain_conv_out = Download(d_chain_conv_out.get(),
                                 static_cast<size_t>(b.tokens) * channels);
  const auto want_conv_state =
      Download(d_chain_conv_state.get(), in.conv_state.size());
  for (float& v : chain_conv_out) {
    v = Bf16BitsToFloat(FloatToBf16Bits(v));
  }

  Operands block_in;
  block_in.conv_out = std::move(chain_conv_out);
  block_in.zba = std::move(zba_f32);
  block_in.a_log = in.a_log;
  block_in.dt_bias = in.dt_bias;
  block_in.norm_weight = in.norm_weight;
  block_in.state = in.state;
  block_in.mask = std::move(mask);
  Results chain_results;
  ASSERT_NO_FATAL_FAILURE(
      Launch(b, block_in, /*in_place=*/true, &chain_results));

  std::vector<uint16_t> want_out(chain_results.out.size());
  for (size_t i = 0; i < chain_results.out.size(); ++i) {
    want_out[i] = FloatToBf16Bits(chain_results.out[i]);
  }

  ASSERT_NO_FATAL_FAILURE(
      ExpectU16BitsEqual(got_out, want_out, "fused_out_bf16"));
  ASSERT_NO_FATAL_FAILURE(ExpectFloatBitsEqual(got_conv_state, want_conv_state,
                                               "fused_conv_state"));
  ASSERT_NO_FATAL_FAILURE(
      ExpectFloatBitsEqual(got_state, chain_results.state, "fused_state"));
}

void ExpectFusedMatchesChain(const LiteRtNvidiaFusedGatedDeltaBlockParams& p,
                             const FusedInputs& in,
                             std::optional<int32_t> valid_len,
                             std::optional<std::vector<float>> mask,
                             bool in_place) {
  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams sp = {
      p.block,       p.taps,        p.silu,        p.channels_last,
      p.proj_stride, p.conv_offset, p.proj_stride, p.zba_offset};
  ExpectFusedImpl(sp, in, in.proj, in.proj, std::move(valid_len),
                  std::move(mask), in_place, /*use_split_api=*/false);
}

LiteRtNvidiaFusedGatedDeltaBlockParams MakeFusedParams(
    int32_t tokens, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t taps, int32_t silu, int32_t channels_last, int32_t sigmoid_gate,
    int32_t conv_offset, int32_t zba_offset, int32_t extra_tail = 0) {
  const int32_t channels = 2 * kh * dk + vh * dv;
  const int32_t zba = vh * (dv + 2);
  const int32_t stride =
      std::max(conv_offset + channels, zba_offset + zba) + extra_tail;
  return {{tokens, kh, vh, dk, dv, kEps, kEps, sigmoid_gate},
          taps,
          silu,
          channels_last,
          stride,
          conv_offset,
          zba_offset};
}

TEST(FusedGatedDeltaBlockTest, DecodeMatchesStandaloneChainBitForBit) {
  // Published-style dimensions (key_dim=128, value_dim=128, taps=4) and
  // key_dim=256 (two elements per thread with in-place conv state update) plus
  // value_dim=160 (> block thread count) and taps=2/10.
  {
    const auto p = MakeFusedParams(/*tokens=*/1, /*kh=*/4, /*vh=*/8, /*dk=*/128,
                                   /*dv=*/128, /*taps=*/4, /*silu=*/1,
                                   /*channels_last=*/1, /*sigmoid_gate=*/0,
                                   /*conv_offset=*/0,
                                   /*zba_offset=*/2 * 4 * 128 + 8 * 128);
    const auto in = RandomFusedInputs(p, 101);
    ExpectFusedMatchesChain(p, in, std::nullopt, std::nullopt, false);
    ExpectFusedMatchesChain(p, in, std::nullopt, std::nullopt, true);
    // Independent valid_len vs mask combinations: valid_len governs conv_state
    // only, mask governs gated_delta_block only.
    ExpectFusedMatchesChain(p, in, 0, std::vector<float>{1.0f}, true);
    ExpectFusedMatchesChain(p, in, 1, std::vector<float>{0.0f}, true);
    ExpectFusedMatchesChain(p, in, 0, std::vector<float>{0.0f}, false);
    ExpectFusedMatchesChain(p, in, 1, std::vector<float>{1.0f}, true);
    ExpectFusedMatchesChain(p, in, 0, std::nullopt, true);
    ExpectFusedMatchesChain(p, in, std::nullopt, std::vector<float>{0.0f},
                            true);
  }
  // key_dim=256 with in-place conv_state update and channels_last=0, silu=0,
  // sigmoid_gate=1, reversed zba_offset < conv_offset and trailing stride pad.
  {
    const auto p = MakeFusedParams(/*tokens=*/1, /*kh=*/1, /*vh=*/2, /*dk=*/256,
                                   /*dv=*/160, /*taps=*/10, /*silu=*/0,
                                   /*channels_last=*/0, /*sigmoid_gate=*/1,
                                   /*conv_offset=*/400, /*zba_offset=*/32,
                                   /*extra_tail=*/64);
    const auto in = RandomFusedInputs(p, 202);
    ExpectFusedMatchesChain(p, in, std::nullopt, std::nullopt, true);
    ExpectFusedMatchesChain(p, in, 1, std::vector<float>{1.0f}, false);
  }
  // Minimal taps=2, key_dim=64, value_dim=32.
  {
    const auto p = MakeFusedParams(/*tokens=*/1, /*kh=*/2, /*vh=*/4, /*dk=*/64,
                                   /*dv=*/32, /*taps=*/2, /*silu=*/1,
                                   /*channels_last=*/1, /*sigmoid_gate=*/1,
                                   /*conv_offset=*/64, /*zba_offset=*/500,
                                   /*extra_tail=*/32);
    const auto in = RandomFusedInputs(p, 303);
    ExpectFusedMatchesChain(p, in, std::nullopt, std::nullopt, true);
  }
}

TEST(FusedGatedDeltaBlockTest, PrefillMatchesStandaloneChainBitForBit) {
  // tokens < taps - 1 (tokens=2, taps=10) exercises history carry-over in
  // FusedConvStateKernel; tokens=64 and tokens=1024 exercise long prefill
  // chunks, multi-block valid-length scans, holes, and zero-valid chunks.
  {
    const auto p =
        MakeFusedParams(/*tokens=*/2, /*kh=*/2, /*vh=*/4, /*dk=*/256,
                        /*dv=*/64, /*taps=*/10, /*silu=*/1,
                        /*channels_last=*/1, /*sigmoid_gate=*/0,
                        /*conv_offset=*/48,
                        /*zba_offset=*/48 + 2 * 2 * 256 + 4 * 64 + 16,
                        /*extra_tail=*/24);
    const auto in = RandomFusedInputs(p, 404);
    ExpectFusedMatchesChain(p, in, std::nullopt, std::nullopt, true);
    ExpectFusedMatchesChain(p, in, 1, RightPadded(2, 1), false);
    ExpectFusedMatchesChain(p, in, 0, RightPadded(2, 0), true);
  }
  {
    const auto p =
        MakeFusedParams(/*tokens=*/64, /*kh=*/2, /*vh=*/6, /*dk=*/128,
                        /*dv=*/160, /*taps=*/4, /*silu=*/1,
                        /*channels_last=*/1, /*sigmoid_gate=*/1,
                        /*conv_offset=*/1024, /*zba_offset=*/16,
                        /*extra_tail=*/40);
    const auto in = RandomFusedInputs(p, 505);
    ExpectFusedMatchesChain(p, in, 29, RightPadded(64, 29), true);
    ExpectFusedMatchesChain(p, in, 0, RightPadded(64, 0), true);
    std::vector<float> holed = RightPadded(64, 41);
    for (int t : {0, 3, 17, 18, 35}) holed[t] = 0.0f;
    ExpectFusedMatchesChain(p, in, 41, holed, false);
  }
  {
    const auto p = MakeFusedParams(/*tokens=*/1024, /*kh=*/1, /*vh=*/2,
                                   /*dk=*/64, /*dv=*/32, /*taps=*/4, /*silu=*/0,
                                   /*channels_last=*/0, /*sigmoid_gate=*/0,
                                   /*conv_offset=*/0,
                                   /*zba_offset=*/2 * 64 + 2 * 32);
    const auto in = RandomFusedInputs(p, 606);
    ExpectFusedMatchesChain(p, in, 713, RightPadded(1024, 713), true);
  }
}

TEST(FusedGatedDeltaBlockTest, HalfwayBf16ValuesMatchRoundToNearestEven) {
  const auto p = MakeFusedParams(/*tokens=*/1, /*kh=*/2, /*vh=*/4, /*dk=*/64,
                                 /*dv=*/32, /*taps=*/4, /*silu=*/0,
                                 /*channels_last=*/1, /*sigmoid_gate=*/0,
                                 /*conv_offset=*/0,
                                 /*zba_offset=*/2 * 2 * 64 + 4 * 32);
  FusedInputs in = RandomFusedInputs(p, 707);
  const size_t channels = 2 * 2 * 64 + 4 * 32;
  // Pass conv_state[0] straight through as conv_out (tap 0 = 1, others = 0,
  // silu = 0) with exact FP32-to-BF16 halfway patterns (low 16 bits = 0x8000)
  // across even/odd BF16 LSBs, both signs, and tiny/normal/large magnitudes.
  std::fill(in.conv_weight.begin(), in.conv_weight.end(), 0.0f);
  std::fill(in.conv_weight.begin(), in.conv_weight.begin() + channels, 1.0f);
  constexpr uint32_t kHalfwayPatterns[] = {
      0x3f808000u, 0x3f818000u, 0xbf808000u, 0xbf818000u,
      0x3fc28000u, 0x3fc38000u, 0xbfc28000u, 0xbfc38000u,
      0x2b808000u, 0x2b818000u, 0xab808000u, 0xab818000u,
      0x4e808000u, 0x4e818000u, 0xce808000u, 0xce818000u,
  };
  for (size_t c = 0; c < channels; ++c) {
    const uint32_t bits =
        kHalfwayPatterns[c % (sizeof(kHalfwayPatterns) / sizeof(uint32_t))];
    std::memcpy(&in.conv_state[c], &bits, sizeof(bits));
  }
  for (size_t d = 0; d < in.norm_weight.size(); ++d) {
    const uint32_t bits = (d % 2 == 0) ? 0x3f808000u : 0x3f818000u;
    std::memcpy(&in.norm_weight[d], &bits, sizeof(bits));
  }
  ExpectFusedMatchesChain(p, in, std::nullopt, std::nullopt, true);
}

LiteRtNvidiaFusedGatedDeltaBlockSplitParams MakeSplitParams(
    int32_t tokens, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t taps, int32_t silu, int32_t channels_last, int32_t sigmoid_gate,
    int32_t conv_offset, int32_t conv_tail, int32_t zba_offset,
    int32_t zba_tail) {
  const int32_t channels = 2 * kh * dk + vh * dv;
  const int32_t zba = vh * (dv + 2);
  return {{tokens, kh, vh, dk, dv, kEps, kEps, sigmoid_gate},
          taps,
          silu,
          channels_last,
          conv_offset + channels + conv_tail,
          conv_offset,
          zba_offset + zba + zba_tail,
          zba_offset};
}

std::vector<uint16_t> RandomBf16(size_t count, uint32_t seed) {
  const auto vals = Fill(count, seed, -2.0f, 2.0f);
  std::vector<uint16_t> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = FloatToBf16Bits(vals[i]);
  return out;
}

FusedInputs RandomNonProjInputs(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& sp, uint32_t seed) {
  const LiteRtNvidiaFusedGatedDeltaBlockParams packed = {
      sp.block, sp.taps, sp.silu, sp.channels_last, 0, 0, 0};
  return RandomFusedInputs(packed, seed);
}

void ExpectSplitFusedMatchesChain(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& sp,
    const FusedInputs& in, const std::vector<uint16_t>& conv_proj,
    const std::vector<uint16_t>& zba_proj, std::optional<int32_t> valid_len,
    std::optional<std::vector<float>> mask, bool in_place) {
  ExpectFusedImpl(sp, in, conv_proj, zba_proj, std::move(valid_len),
                  std::move(mask), in_place, /*use_split_api=*/true);
}

TEST(FusedGatedDeltaBlockTest,
     SplitProjDecodeAndPrefillMatchStandaloneChainBitForBit) {
  // Decode (tokens=1): tight split buffers matching LowerFusedGatedDeltaBlock
  // and padded split buffers with independent conv/zba strides and offsets.
  for (const bool padded : {false, true}) {
    const auto sp = MakeSplitParams(
        /*tokens=*/1, /*kh=*/4, /*vh=*/8, /*dk=*/128, /*dv=*/128, /*taps=*/4,
        /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/0,
        /*conv_offset=*/padded ? 32 : 0, /*conv_tail=*/padded ? 48 : 0,
        /*zba_offset=*/padded ? 17 : 0, /*zba_tail=*/padded ? 29 : 0);
    const auto in = RandomNonProjInputs(sp, padded ? 801 : 811);
    const auto conv_proj = RandomBf16(sp.conv_stride, padded ? 802 : 812);
    const auto zba_proj = RandomBf16(sp.zba_stride, padded ? 803 : 813);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, std::nullopt,
                                 std::nullopt, false);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, std::nullopt,
                                 std::nullopt, true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 0,
                                 std::vector<float>{1.0f}, true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 1,
                                 std::vector<float>{0.0f}, true);
  }
  {
    const auto sp = MakeSplitParams(
        /*tokens=*/1, /*kh=*/1, /*vh=*/2, /*dk=*/256, /*dv=*/160, /*taps=*/10,
        /*silu=*/0, /*channels_last=*/0, /*sigmoid_gate=*/1,
        /*conv_offset=*/96, /*conv_tail=*/16, /*zba_offset=*/8,
        /*zba_tail=*/40);
    const auto in = RandomNonProjInputs(sp, 821);
    const auto conv_proj = RandomBf16(sp.conv_stride, 822);
    const auto zba_proj = RandomBf16(sp.zba_stride, 823);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, std::nullopt,
                                 std::nullopt, true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 1,
                                 std::vector<float>{1.0f}, false);
  }
  // Prefill: tokens < taps - 1, multi-block holed mask, and 1024-token chunk.
  {
    const auto sp = MakeSplitParams(
        /*tokens=*/2, /*kh=*/2, /*vh=*/4, /*dk=*/256, /*dv=*/64, /*taps=*/10,
        /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/0,
        /*conv_offset=*/16, /*conv_tail=*/8, /*zba_offset=*/24,
        /*zba_tail=*/12);
    const auto in = RandomNonProjInputs(sp, 831);
    const auto conv_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.conv_stride, 832);
    const auto zba_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.zba_stride, 833);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, std::nullopt,
                                 std::nullopt, true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 1,
                                 RightPadded(2, 1), false);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 0,
                                 RightPadded(2, 0), true);
  }
  {
    const auto sp = MakeSplitParams(
        /*tokens=*/64, /*kh=*/2, /*vh=*/6, /*dk=*/128, /*dv=*/160, /*taps=*/4,
        /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/1,
        /*conv_offset=*/64, /*conv_tail=*/20, /*zba_offset=*/12,
        /*zba_tail=*/36);
    const auto in = RandomNonProjInputs(sp, 841);
    const auto conv_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.conv_stride, 842);
    const auto zba_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.zba_stride, 843);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 29,
                                 RightPadded(64, 29), true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 0,
                                 RightPadded(64, 0), true);
    std::vector<float> holed = RightPadded(64, 41);
    for (int t : {0, 3, 17, 18, 35}) holed[t] = 0.0f;
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 41, holed, false);
  }
  {
    const auto sp = MakeSplitParams(
        /*tokens=*/1024, /*kh=*/1, /*vh=*/2, /*dk=*/64, /*dv=*/32, /*taps=*/4,
        /*silu=*/0, /*channels_last=*/0, /*sigmoid_gate=*/0,
        /*conv_offset=*/0, /*conv_tail=*/0, /*zba_offset=*/0,
        /*zba_tail=*/0);
    const auto in = RandomNonProjInputs(sp, 851);
    const auto conv_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.conv_stride, 852);
    const auto zba_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.zba_stride, 853);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 713,
                                 RightPadded(1024, 713), true);
  }
}

TEST(GatedDeltaBlockTest, ChunkedPrefillBlockShapesAndMasks) {
  for (int value_dim : {32, 96, 128}) {
    RunBlock({16, 2, 4, 128, value_dim, kEps, kEps, 1}, std::nullopt,
             /*in_place=*/true);
    RunBlock({17, 2, 4, 128, value_dim, kEps, kEps, 0}, RightPadded(17, 16),
             /*in_place=*/false);
  }
  RunBlock({64, 4, 8, 128, 128, kEps, kEps, 1}, RightPadded(64, 49),
           /*in_place=*/true);
  RunBlock({64, 4, 8, 128, 128, kEps, kEps, 1}, RightPadded(64, 0),
           /*in_place=*/false);
  std::vector<float> holed = RightPadded(48, 35);
  for (int t : {0, 15, 16, 31}) holed[t] = 0.0f;
  RunBlock({48, 2, 4, 128, 128, kEps, kEps, 1}, holed, /*in_place=*/true);
}

// Exercises folded valid_len reduction in FusedPrologueKernel and folded
// conv_state update in FusedEpilogueKernel across WY-eligible shapes
// (tokens >= 16, key_dim = 128), in-place conv_state shifts (0 < valid_len <
// taps - 1), multi-iteration channel loops (channels > value_heads * 128 and
// non-multiple), trailing-zero masks, and all-zero masks.
TEST(FusedGatedDeltaBlockTest, PrefillInPlaceConvStateAndMasksAtWyShapes) {
  for (const int channels_last : {0, 1}) {
    const auto sp = MakeSplitParams(
        /*tokens=*/32, /*kh=*/2, /*vh=*/2, /*dk=*/128, /*dv=*/128, /*taps=*/10,
        /*silu=*/1, channels_last, /*sigmoid_gate=*/0, /*conv_offset=*/16,
        /*conv_tail=*/8, /*zba_offset=*/8, /*zba_tail=*/12);
    const auto in = RandomNonProjInputs(sp, 901 + channels_last * 10);
    const auto conv_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.conv_stride, 902);
    const auto zba_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.zba_stride, 903);
    // valid_len = 3 < taps - 1 = 9: in-place conv_state shifts history inside
    // itself while channels (768) > value_heads * 128 (256).
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 3,
                                 RightPadded(32, 19), /*in_place=*/true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 3,
                                 RightPadded(32, 0), /*in_place=*/true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 0,
                                 RightPadded(32, 0), /*in_place=*/true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 19,
                                 RightPadded(32, 19), /*in_place=*/true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, std::nullopt,
                                 std::nullopt, /*in_place=*/true);
  }
  // channels (736) not a multiple of value_heads * 128 (384).
  {
    const auto sp = MakeSplitParams(
        /*tokens=*/32, /*kh=*/1, /*vh=*/3, /*dk=*/128, /*dv=*/160, /*taps=*/4,
        /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/1,
        /*conv_offset=*/0, /*conv_tail=*/0, /*zba_offset=*/0, /*zba_tail=*/0);
    const auto in = RandomNonProjInputs(sp, 921);
    const auto conv_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.conv_stride, 922);
    const auto zba_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.zba_stride, 923);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 2,
                                 RightPadded(32, 17), /*in_place=*/true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 2,
                                 RightPadded(32, 0), /*in_place=*/true);
  }
  // 1024-token prefill chunk with in-place conv_state, trailing-zero mask, and
  // all-zero mask.
  {
    const auto sp = MakeSplitParams(
        /*tokens=*/1024, /*kh=*/2, /*vh=*/4, /*dk=*/128, /*dv=*/128, /*taps=*/4,
        /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/0,
        /*conv_offset=*/0, /*conv_tail=*/0, /*zba_offset=*/0, /*zba_tail=*/0);
    const auto in = RandomNonProjInputs(sp, 931);
    const auto conv_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.conv_stride, 932);
    const auto zba_proj =
        RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.zba_stride, 933);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 2,
                                 RightPadded(1024, 600), /*in_place=*/true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, 0,
                                 RightPadded(1024, 0), /*in_place=*/true);
    ExpectSplitFusedMatchesChain(sp, in, conv_proj, zba_proj, std::nullopt,
                                 std::nullopt, /*in_place=*/true);
  }
}

// Capturing a masked multi-row fused launch produces exactly 4 kernel nodes
// (prologue+valid, the update's chunks' key products, update,
// epilogue+conv_state) and replays bit-identically on changed inputs,
// valid_len, and masks.
TEST(FusedGatedDeltaBlockTest,
     PrefillGraphCaptureLaunchesFourKernelsAndReplays) {
  const auto sp = MakeSplitParams(
      /*tokens=*/32, /*kh=*/2, /*vh=*/4, /*dk=*/128, /*dv=*/128, /*taps=*/4,
      /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/0,
      /*conv_offset=*/16, /*conv_tail=*/8, /*zba_offset=*/8, /*zba_tail=*/12);
  const auto& b = sp.block;
  const size_t values = static_cast<size_t>(b.value_heads) * b.value_dim;
  const size_t ws_bytes =
      LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&sp);
  ASSERT_GT(ws_bytes, 0u);
  void* ws_raw = nullptr;
  ASSERT_EQ(cudaMalloc(&ws_raw, ws_bytes), cudaSuccess);
  const CudaAllocation d_ws(ws_raw);

  const auto in0 = RandomNonProjInputs(sp, 951);
  const auto conv_proj0 =
      RandomBf16(static_cast<size_t>(b.tokens) * sp.conv_stride, 952);
  const auto zba_proj0 =
      RandomBf16(static_cast<size_t>(b.tokens) * sp.zba_stride, 953);
  const auto mask0 = RightPadded(b.tokens, 19);

  auto d_conv_proj = UploadRaw(conv_proj0);
  auto d_zba_proj = UploadRaw(zba_proj0);
  auto d_conv_state = Upload(in0.conv_state);
  auto d_conv_weight = Upload(in0.conv_weight);
  auto d_a_log = Upload(in0.a_log);
  auto d_dt_bias = Upload(in0.dt_bias);
  auto d_norm = Upload(in0.norm_weight);
  auto d_state = Upload(in0.state);
  auto d_valid = UploadRaw(std::vector<int32_t>{19});
  auto d_mask = Upload(mask0);
  auto d_out = UploadRaw(
      std::vector<uint16_t>(static_cast<size_t>(b.tokens) * values, 0x3c00u));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
                &sp, d_conv_proj.get(), d_zba_proj.get(),
                static_cast<const float*>(d_conv_state.get()),
                static_cast<const float*>(d_conv_weight.get()),
                static_cast<const float*>(d_a_log.get()),
                static_cast<const float*>(d_dt_bias.get()),
                static_cast<const float*>(d_norm.get()),
                static_cast<const float*>(d_state.get()),
                static_cast<const int32_t*>(d_valid.get()),
                static_cast<const float*>(d_mask.get()), d_out.get(),
                static_cast<float*>(d_conv_state.get()),
                static_cast<float*>(d_state.get()), ws_raw, stream),
            cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 4u);

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

  // Replay 1 (valid_len=19, trailing-zero mask) and Replay 2 (valid_len=2,
  // all-zero mask) with new inputs, each compared bit-for-bit to eager launch.
  struct ReplayCase {
    uint32_t seed;
    int32_t valid_len;
    std::vector<float> mask;
  };
  const ReplayCase replays[] = {
      {961, 19, RightPadded(b.tokens, 19)},
      {971, 2, RightPadded(b.tokens, 0)},
  };
  for (const ReplayCase& r : replays) {
    const auto in = RandomNonProjInputs(sp, r.seed);
    const auto conv_proj =
        RandomBf16(static_cast<size_t>(b.tokens) * sp.conv_stride, r.seed + 1);
    const auto zba_proj =
        RandomBf16(static_cast<size_t>(b.tokens) * sp.zba_stride, r.seed + 2);
    ASSERT_EQ(
        cudaMemcpy(d_conv_proj.get(), conv_proj.data(),
                   conv_proj.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_zba_proj.get(), zba_proj.data(),
                   zba_proj.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_conv_state.get(), in.conv_state.data(),
                         in.conv_state.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_conv_weight.get(), in.conv_weight.data(),
                         in.conv_weight.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_a_log.get(), in.a_log.data(),
                   in.a_log.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_dt_bias.get(), in.dt_bias.data(),
                   in.dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_norm.get(), in.norm_weight.data(),
                         in.norm_weight.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_state.get(), in.state.data(),
                   in.state.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_valid.get(), &r.valid_len, sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_mask.get(), r.mask.data(),
                         r.mask.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const auto got_out = DownloadRaw<uint16_t>(
        d_out.get(), static_cast<size_t>(b.tokens) * values);
    const auto got_conv = Download(d_conv_state.get(), in.conv_state.size());
    const auto got_state = Download(d_state.get(), in.state.size());

    // Eager reference run on the same inputs.
    auto e_conv_state = Upload(in.conv_state);
    auto e_state = Upload(in.state);
    auto e_out = UploadRaw(
        std::vector<uint16_t>(static_cast<size_t>(b.tokens) * values, 0x3c00u));
    ASSERT_EQ(LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
                  &sp, d_conv_proj.get(), d_zba_proj.get(),
                  static_cast<const float*>(e_conv_state.get()),
                  static_cast<const float*>(d_conv_weight.get()),
                  static_cast<const float*>(d_a_log.get()),
                  static_cast<const float*>(d_dt_bias.get()),
                  static_cast<const float*>(d_norm.get()),
                  static_cast<const float*>(e_state.get()),
                  static_cast<const int32_t*>(d_valid.get()),
                  static_cast<const float*>(d_mask.get()), e_out.get(),
                  static_cast<float*>(e_conv_state.get()),
                  static_cast<float*>(e_state.get()), ws_raw, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ExpectU16BitsEqual(got_out,
                       DownloadRaw<uint16_t>(
                           e_out.get(), static_cast<size_t>(b.tokens) * values),
                       "graph_out_bf16");
    ExpectFloatBitsEqual(got_conv,
                         Download(e_conv_state.get(), in.conv_state.size()),
                         "graph_conv_state");
    ExpectFloatBitsEqual(got_state, Download(e_state.get(), in.state.size()),
                         "graph_state");
  }

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest's values.
constexpr int32_t kRowsAuto = 0;
constexpr int32_t kRowsOff = 1;
constexpr int32_t kRowsOn = 2;
constexpr int32_t kRowsAll = 3;

// Restores the launch's own choice of its kernels at scope exit.
struct RestoreRowsKernels {
  ~RestoreRowsKernels() {
    LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest(kRowsAuto);
    LiteRtNvidiaSetGatedDeltaBlockRowsSegmentForTest(0);
  }
};

// What a split fused launch reads, on the host.
struct FusedCase {
  FusedInputs in;
  std::vector<uint16_t> conv_proj;
  std::vector<uint16_t> zba_proj;
  std::optional<int32_t> valid_len;
  std::optional<std::vector<float>> mask;
};

FusedCase RandomFusedCase(const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& sp,
                          uint32_t seed) {
  FusedCase c;
  c.in = RandomNonProjInputs(sp, seed);
  c.conv_proj = RandomBf16(
      static_cast<size_t>(sp.block.tokens) * sp.conv_stride, seed + 7);
  c.zba_proj = RandomBf16(static_cast<size_t>(sp.block.tokens) * sp.zba_stride,
                          seed + 8);
  return c;
}

// What it writes: its outputs, and its whole workspace (what the kernels of a
// launch hand one another: the update's operands, valid length and output).
struct FusedResults {
  std::vector<uint16_t> out;
  std::vector<float> conv_state;
  std::vector<float> state;
  std::vector<uint8_t> workspace;
};

void ExpectSameFusedResults(const FusedResults& got, const FusedResults& want) {
  ASSERT_NO_FATAL_FAILURE(ExpectU16BitsEqual(got.out, want.out, "out"));
  ASSERT_NO_FATAL_FAILURE(
      ExpectFloatBitsEqual(got.conv_state, want.conv_state, "conv_state"));
  ASSERT_NO_FATAL_FAILURE(ExpectFloatBitsEqual(got.state, want.state, "state"));
  ASSERT_EQ(got.workspace.size(), want.workspace.size());
  const auto differing = std::mismatch(
      got.workspace.begin(), got.workspace.end(), want.workspace.begin());
  ASSERT_TRUE(differing.first == got.workspace.end())
      << "workspace byte " << (differing.first - got.workspace.begin());
}

// The device buffers of a split fused launch. They may be filled anew between
// launches: a captured launch keeps their addresses.
class FusedDevice {
 public:
  // Buffers for cases of the sizes of `c`, with a valid length and a mask if
  // it has them; the new states in the states' own buffers when `in_place`.
  FusedDevice(const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& sp,
              const FusedCase& c, bool in_place)
      : sp_(sp),
        in_place_(in_place),
        out_count_(static_cast<size_t>(sp.block.tokens) * sp.block.value_heads *
                   sp.block.value_dim),
        conv_state_count_(c.in.conv_state.size()),
        state_count_(c.in.state.size()),
        workspace_bytes_(
            LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&sp)) {
    EXPECT_GT(workspace_bytes_, 0u);
    conv_proj_ = Allocate(c.conv_proj.size() * sizeof(uint16_t));
    zba_proj_ = Allocate(c.zba_proj.size() * sizeof(uint16_t));
    conv_state_ = Allocate(conv_state_count_ * sizeof(float));
    conv_weight_ = Allocate(c.in.conv_weight.size() * sizeof(float));
    a_log_ = Allocate(c.in.a_log.size() * sizeof(float));
    dt_bias_ = Allocate(c.in.dt_bias.size() * sizeof(float));
    norm_weight_ = Allocate(c.in.norm_weight.size() * sizeof(float));
    state_ = Allocate(state_count_ * sizeof(float));
    if (c.valid_len.has_value()) valid_len_ = Allocate(sizeof(int32_t));
    if (c.mask.has_value()) mask_ = Allocate(c.mask->size() * sizeof(float));
    out_ = Allocate(out_count_ * sizeof(uint16_t));
    if (!in_place) {
      new_conv_state_ = Allocate(conv_state_count_ * sizeof(float));
      new_state_ = Allocate(state_count_ * sizeof(float));
    }
    workspace_ = Allocate(workspace_bytes_);
  }

  // Copies the inputs of `c`, fills the outputs with values no launch
  // writes, and clears the workspace.
  void Upload(const FusedCase& c) {
    Copy(conv_proj_, c.conv_proj);
    Copy(zba_proj_, c.zba_proj);
    Copy(conv_state_, c.in.conv_state);
    Copy(conv_weight_, c.in.conv_weight);
    Copy(a_log_, c.in.a_log);
    Copy(dt_bias_, c.in.dt_bias);
    Copy(norm_weight_, c.in.norm_weight);
    Copy(state_, c.in.state);
    if (valid_len_ != nullptr) {
      Copy(valid_len_, std::vector<int32_t>{c.valid_len.value()});
    }
    if (mask_ != nullptr) Copy(mask_, c.mask.value());
    Copy(out_, std::vector<uint16_t>(out_count_, 0x3c00u));
    if (!in_place_) {
      Copy(new_conv_state_, std::vector<float>(conv_state_count_, 9.0f));
      Copy(new_state_, std::vector<float>(state_count_, 9.0f));
    }
    EXPECT_EQ(cudaMemset(workspace_.get(), 0, workspace_bytes_), cudaSuccess);
  }

  cudaError_t Launch(cudaStream_t stream) const {
    return LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
        &sp_, conv_proj_.get(), zba_proj_.get(),
        static_cast<const float*>(conv_state_.get()),
        static_cast<const float*>(conv_weight_.get()),
        static_cast<const float*>(a_log_.get()),
        static_cast<const float*>(dt_bias_.get()),
        static_cast<const float*>(norm_weight_.get()),
        static_cast<const float*>(state_.get()),
        static_cast<const int32_t*>(valid_len_.get()),
        static_cast<const float*>(mask_.get()), out_.get(), NewConvState(),
        NewState(), workspace_.get(), stream);
  }

  cudaError_t LaunchWithRowStates(
      const LiteRtNvidiaRowStateOutputs* conv_rs,
      const LiteRtNvidiaRowStateOutputs* rec_rs, cudaStream_t stream) const {
    return LiteRtNvidiaLaunchFusedGatedDeltaBlockSplitWithRowStates(
        &sp_, conv_proj_.get(), zba_proj_.get(),
        static_cast<const float*>(conv_state_.get()),
        static_cast<const float*>(conv_weight_.get()),
        static_cast<const float*>(a_log_.get()),
        static_cast<const float*>(dt_bias_.get()),
        static_cast<const float*>(norm_weight_.get()),
        static_cast<const float*>(state_.get()),
        static_cast<const int32_t*>(valid_len_.get()),
        static_cast<const float*>(mask_.get()), out_.get(), NewConvState(),
        NewState(), conv_rs, rec_rs, workspace_.get(), stream);
  }

  float* ConvStatePtr() const { return static_cast<float*>(conv_state_.get()); }
  float* StatePtr() const { return static_cast<float*>(state_.get()); }
  void* OutPtr() const { return out_.get(); }

  // What the launches on the device have written, once they have finished.
  FusedResults Download() const {
    FusedResults results;
    results.out = DownloadRaw<uint16_t>(out_.get(), out_count_);
    results.conv_state = DownloadRaw<float>(NewConvState(), conv_state_count_);
    results.state = DownloadRaw<float>(NewState(), state_count_);
    results.workspace =
        DownloadRaw<uint8_t>(workspace_.get(), workspace_bytes_);
    return results;
  }

 private:
  static CudaAllocation Allocate(size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
    return CudaAllocation(pointer);
  }

  template <typename T>
  static void Copy(const CudaAllocation& target, const std::vector<T>& host) {
    EXPECT_EQ(cudaMemcpy(target.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  float* NewConvState() const {
    return static_cast<float*>(in_place_ ? conv_state_.get()
                                         : new_conv_state_.get());
  }
  float* NewState() const {
    return static_cast<float*>(in_place_ ? state_.get() : new_state_.get());
  }

  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams sp_;
  const bool in_place_;
  const size_t out_count_;
  const size_t conv_state_count_;
  const size_t state_count_;
  const size_t workspace_bytes_;
  CudaAllocation conv_proj_;
  CudaAllocation zba_proj_;
  CudaAllocation conv_state_;
  CudaAllocation conv_weight_;
  CudaAllocation a_log_;
  CudaAllocation dt_bias_;
  CudaAllocation norm_weight_;
  CudaAllocation state_;
  CudaAllocation valid_len_;
  CudaAllocation mask_;
  CudaAllocation out_;
  CudaAllocation new_conv_state_;
  CudaAllocation new_state_;
  CudaAllocation workspace_;
};

// The results of one launch of the case on buffers of its own, with the
// kernels `rows_mode` picks.
FusedResults RunFused(const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& sp,
                      const FusedCase& c, bool in_place, int32_t rows_mode) {
  LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest(rows_mode);
  FusedDevice device(sp, c, in_place);
  device.Upload(c);
  EXPECT_EQ(device.Launch(/*stream=*/nullptr), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return device.Download();
}

// The rows kernels give the bits of the kernels of a block per row, in the
// outputs and in everything the kernels of a launch hand one another: chunks
// of fewer rows than a segment, of a segment and a part of one, and of
// several; every key_dim; value_dims under, of and over a block's threads;
// 2 to 16 taps in either layout; tight and padded projections; no mask, a
// right-padded one, one with holes, one that drops and one that keeps every
// row, and a valid length with and without one; new states in place and not.
TEST(FusedGatedDeltaBlockTest, RowsKernelsMatchPerRowKernelsBitForBit) {
  const RestoreRowsKernels restore;
  constexpr int kKeyDims[] = {64, 128, 256};
  constexpr int kValueDims[] = {32, 96, 128, 160};
  struct Shape {
    int tokens, key_heads, value_heads, key_dim, value_dim, taps;
    int channels_last;
    // What of the mask and valid length below, or by the shape's place.
    int masking = -1;
  };
  std::vector<Shape> shapes;
  for (const int tokens : {2, 17, 33, 64}) {
    for (const int taps : {2, 4, 8, 16}) {
      for (const int channels_last : {0, 1}) {
        const int variant = static_cast<int>(shapes.size());
        const int key_heads = 1 + variant % 2;
        shapes.push_back({tokens, key_heads, key_heads * (1 + variant % 3),
                          kKeyDims[variant % 3], kValueDims[variant % 4], taps,
                          channels_last});
      }
    }
  }
  // A prefill chunk's rows.
  shapes.push_back({1024, 1, 2, 64, 32, 4, 0});
  shapes.push_back({1024, 2, 4, 128, 128, 4, 1});
  shapes.push_back({1000, 1, 2, 256, 64, 3, 1});
  // Rows of a value head of several values per thread of a block of the
  // kernels of a block per row, and of a count its warps do not divide.
  shapes.push_back({40, 1, 2, 64, 288, 5, 1});
  shapes.push_back({33, 2, 2, 128, 544, 4, 0});
  shapes.push_back({19, 1, 3, 64, 416, 2, 1});
  shapes.push_back({25, 1, 2, 128, 96, 6, 1});
  shapes.push_back({25, 1, 2, 64, 64, 7, 0});
  // Prefill chunks that keep every row, of rows with values for every warp of
  // a block of those kernels: the outputs are rounded to BF16, and it takes
  // this many for the order of a row's sum of squares to show in them.
  shapes.push_back({1024, 2, 4, 128, 160, 4, 1, /*masking=*/0});
  shapes.push_back({1024, 1, 4, 64, 288, 2, 0, /*masking=*/4});
  const int shape_count = static_cast<int>(shapes.size());
  for (int variant = 0; variant < shape_count; ++variant) {
    const Shape& s = shapes[variant];
    const bool padded = variant % 2 == 1;
    const auto sp = MakeSplitParams(
        s.tokens, s.key_heads, s.value_heads, s.key_dim, s.value_dim, s.taps,
        /*silu=*/variant % 2 == 0 ? 1 : 0, s.channels_last,
        /*sigmoid_gate=*/(variant / 2) % 2, /*conv_offset=*/padded ? 24 : 0,
        /*conv_tail=*/padded ? 8 : 0, /*zba_offset=*/padded ? 40 : 0,
        /*zba_tail=*/padded ? 12 : 0);
    FusedCase c = RandomFusedCase(sp, 1000 + 10 * variant);
    const int tokens = s.tokens;
    switch (s.masking >= 0 ? s.masking : variant % 7) {
      case 0:
        break;
      case 1:
        c.valid_len = tokens / 2;
        c.mask = RightPadded(tokens, tokens / 2);
        break;
      case 2:
        c.valid_len = tokens - 1;
        c.mask = RightPadded(tokens, tokens - 1);
        (*c.mask)[0] = 0.0f;
        (*c.mask)[tokens / 3] = 0.0f;
        break;
      case 3:
        c.valid_len = 0;
        c.mask = RightPadded(tokens, 0);
        break;
      case 4:
        c.valid_len = tokens;
        c.mask = RightPadded(tokens, tokens);
        break;
      case 5:
        c.valid_len = 1;
        c.mask = RightPadded(tokens, 1);
        break;
      default:
        c.valid_len = tokens / 2;
        break;
    }
    const bool in_place = (variant / 3) % 2 == 0;
    SCOPED_TRACE(::testing::Message()
                 << "tokens=" << tokens << " kh=" << s.key_heads
                 << " vh=" << s.value_heads << " dk=" << s.key_dim
                 << " dv=" << s.value_dim << " taps=" << s.taps
                 << " cl=" << s.channels_last << " variant=" << variant
                 << " in_place=" << in_place);
    ASSERT_TRUE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&sp));
    const FusedResults per_row = RunFused(sp, c, in_place, kRowsOff);
    const FusedResults rows = RunFused(sp, c, in_place, kRowsOn);
    const FusedResults all_rows = RunFused(sp, c, in_place, kRowsAll);
    const FusedResults chosen = RunFused(sp, c, in_place, kRowsAuto);
    ASSERT_NO_FATAL_FAILURE(ExpectSameFusedResults(rows, per_row));
    ASSERT_NO_FATAL_FAILURE(ExpectSameFusedResults(all_rows, per_row));
    ASSERT_NO_FATAL_FAILURE(ExpectSameFusedResults(chosen, per_row));
    // Nor do the bits depend on the rows a warp takes: one, a count that
    // divides no chunk here, and more than the default.
    for (const int32_t segment : {1, 5, 32}) {
      SCOPED_TRACE(::testing::Message() << "segment=" << segment);
      LiteRtNvidiaSetGatedDeltaBlockRowsSegmentForTest(segment);
      const FusedResults segmented = RunFused(sp, c, in_place, kRowsAll);
      LiteRtNvidiaSetGatedDeltaBlockRowsSegmentForTest(0);
      ASSERT_NO_FATAL_FAILURE(ExpectSameFusedResults(segmented, per_row));
    }
    // A launch that computes something: not the values Upload left.
    EXPECT_NE(per_row.out, std::vector<uint16_t>(per_row.out.size(), 0x3c00u));
  }
  // Zero inputs with negative convolution weights: checks that unrolled
  // register-window evaluation matches the runtime loop's signed-zero bits.
  for (const int taps : {2, 4, 8}) {
    for (const int silu : {0, 1}) {
      const auto sp = MakeSplitParams(
          /*tokens=*/24, /*kh=*/1, /*vh=*/2, /*dk=*/128, /*dv=*/64, taps, silu,
          /*channels_last=*/silu, /*sigmoid_gate=*/0, /*conv_offset=*/0,
          /*conv_tail=*/0, /*zba_offset=*/0, /*zba_tail=*/0);
      FusedCase c = RandomFusedCase(sp, 1900 + 10 * taps + silu);
      std::fill(c.conv_proj.begin(), c.conv_proj.end(), uint16_t{0});
      std::fill(c.in.conv_state.begin(), c.in.conv_state.end(), 0.0f);
      std::fill(c.in.conv_weight.begin(), c.in.conv_weight.end(), -1.5f);
      SCOPED_TRACE(::testing::Message()
                   << "zero_inputs taps=" << taps << " silu=" << silu);
      const FusedResults per_row =
          RunFused(sp, c, /*in_place=*/false, kRowsOff);
      const FusedResults rows = RunFused(sp, c, /*in_place=*/false, kRowsOn);
      ASSERT_NO_FATAL_FAILURE(ExpectSameFusedResults(rows, per_row));
    }
  }
}

// With either kind of kernels a masked chunk's launch is four nodes of a
// graph captured under either mode (its update is two: the chunks' key
// products go ahead of it), and every replay gives the bits of the
// same launch enqueued on a stream, for the inputs, valid length and mask
// that the buffers hold at that replay.
TEST(FusedGatedDeltaBlockTest, RowsKernelsCaptureAsFourNodesAndReplay) {
  const RestoreRowsKernels restore;
  // Several segments of rows.
  const auto sp = MakeSplitParams(
      /*tokens=*/48, /*kh=*/2, /*vh=*/4, /*dk=*/128, /*dv=*/128, /*taps=*/4,
      /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/0,
      /*conv_offset=*/16, /*conv_tail=*/8, /*zba_offset=*/8, /*zba_tail=*/12);
  struct Replay {
    uint32_t seed;
    int32_t valid_len;
    int32_t kept;
  };
  const Replay replays[] = {{1101, 19, 19}, {1111, 2, 0}, {1121, 48, 40}};
  const auto make_case = [&sp](const Replay& r) {
    FusedCase c = RandomFusedCase(sp, r.seed);
    c.valid_len = r.valid_len;
    c.mask = RightPadded(sp.block.tokens, r.kept);
    return c;
  };
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  for (const int32_t rows_mode : {kRowsAuto, kRowsOn, kRowsAll, kRowsOff}) {
    for (const cudaStreamCaptureMode capture_mode :
         {cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeGlobal}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows_mode=" << rows_mode
                   << " capture_mode=" << static_cast<int>(capture_mode));
      LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest(rows_mode);
      FusedDevice device(sp, make_case(replays[0]), /*in_place=*/true);
      ASSERT_EQ(cudaStreamBeginCapture(stream, capture_mode), cudaSuccess);
      const cudaError_t launch_status = device.Launch(stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(launch_status, cudaSuccess);
      size_t num_nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
      EXPECT_EQ(num_nodes, 4u);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (const Replay& r : replays) {
        SCOPED_TRACE(::testing::Message() << "seed=" << r.seed);
        const FusedCase c = make_case(r);
        device.Upload(c);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const FusedResults replayed = device.Download();
        const FusedResults enqueued =
            RunFused(sp, c, /*in_place=*/true, rows_mode);
        ASSERT_NO_FATAL_FAILURE(ExpectSameFusedResults(replayed, enqueued));
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Microseconds per fused launch of a prefill chunk (all of its kernels),
// enqueued back to back on a stream and replayed from a CUDA graph, with the
// kernels of a block per row and with the rows kernels.
// GATED_DELTA_BLOCK_BENCH_SHAPE=tokens,key_heads,value_heads,key_dim,
// value_dim,taps sets the shape, and GATED_DELTA_BLOCK_BENCH_SEGMENT the rows
// a warp of the rows kernels takes (0, the default, in the output).
TEST(FusedGatedDeltaBlockTest, TimesPrefillLaunches) {
  if (std::getenv("GATED_DELTA_BLOCK_TIMING") == nullptr) {
    GTEST_SKIP() << "Set GATED_DELTA_BLOCK_TIMING=1.";
  }
  const RestoreRowsKernels restore;
  int segment = 0;
  if (const char* text = std::getenv("GATED_DELTA_BLOCK_BENCH_SEGMENT")) {
    segment = std::atoi(text);
    LiteRtNvidiaSetGatedDeltaBlockRowsSegmentForTest(segment);
  }
  int tokens = 1024, key_heads = 8, value_heads = 16;
  int key_dim = 128, value_dim = 128, taps = 4;
  if (const char* text = std::getenv("GATED_DELTA_BLOCK_BENCH_SHAPE")) {
    ASSERT_EQ(std::sscanf(text, "%d,%d,%d,%d,%d,%d", &tokens, &key_heads,
                          &value_heads, &key_dim, &value_dim, &taps),
              6)
        << "GATED_DELTA_BLOCK_BENCH_SHAPE=tokens,key_heads,value_heads,"
           "key_dim,value_dim,taps";
  }
  const auto sp = MakeSplitParams(
      tokens, key_heads, value_heads, key_dim, value_dim, taps, /*silu=*/1,
      /*channels_last=*/1, /*sigmoid_gate=*/0, /*conv_offset=*/0,
      /*conv_tail=*/0, /*zba_offset=*/0, /*zba_tail=*/0);
  ASSERT_TRUE(LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&sp));
  const FusedCase c = RandomFusedCase(sp, 1201);
  constexpr int kPasses = 3;
  constexpr int kLaunches = 20;
  constexpr int kGraphLaunches = 10;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaEvent_t start;
  cudaEvent_t stop;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  for (const int32_t rows_mode : {kRowsOff, kRowsOn}) {
    LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest(rows_mode);
    // The new states in buffers of their own: every launch does the same.
    FusedDevice device(sp, c, /*in_place=*/false);
    device.Upload(c);
    float direct_ms = 0.0f;
    for (int pass = 0; pass < kPasses; ++pass) {
      ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      for (int i = 0; i < kLaunches; ++i) {
        ASSERT_EQ(device.Launch(stream), cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      if (pass == 0 || ms < direct_ms) direct_ms = ms;
    }
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    cudaError_t capture_status = cudaSuccess;
    for (int i = 0; i < kGraphLaunches && capture_status == cudaSuccess; ++i) {
      capture_status = device.Launch(stream);
    }
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(capture_status, cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);  // warm-up
    float graph_ms = 0.0f;
    for (int pass = 0; pass < kPasses; ++pass) {
      ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      for (int i = 0; i < kLaunches / kGraphLaunches; ++i) {
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      if (pass == 0 || ms < graph_ms) graph_ms = ms;
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    std::printf(
        "gated_delta_block tokens=%d key_heads=%d value_heads=%d key_dim=%d "
        "value_dim=%d taps=%d rows_kernels=%s segment=%d: %.2f us per launch, "
        "%.2f us in a graph\n",
        tokens, key_heads, value_heads, key_dim, value_dim, taps,
        rows_mode == kRowsOn ? "on" : "off", segment,
        1000.0f * direct_ms / kLaunches, 1000.0f * graph_ms / kLaunches);
  }
  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(stop), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(FusedGatedDeltaBlockTest, RowStatesMatchPrefixMaskedAndInPlace) {
  const RestoreRowsKernels restore;
  auto expect_same_bits = [](const std::vector<float>& got,
                             const std::vector<float>& want, const char* what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    EXPECT_EQ(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)),
              0)
        << what;
  };
  struct CaseSpec {
    int tokens;
    int key_dim;
    int channels_last;
    int sigmoid_gate;
    int rows_mode;
    std::optional<int32_t> valid_len;
    std::optional<std::vector<float>> mask;
    uint32_t seed;
  };
  const CaseSpec specs[] = {
      {2, 128, 1, 0, kRowsOff, 2, std::vector<float>{1, 1}, 2001},
      {3, 128, 1, 0, kRowsOff, 3, std::vector<float>{1, 1, 1}, 2011},
      {4, 128, 1, 0, kRowsOff, 4, std::vector<float>{1, 1, 1, 1}, 2021},
      {4, 128, 1, 0, kRowsOff, 2, std::vector<float>{1, 1, 0, 0}, 2031},
      {4, 128, 1, 0, kRowsOff, 2, std::vector<float>{1, 0, 1, 0}, 2041},
      {4, 128, 1, 0, kRowsOff, 0, std::vector<float>{0, 0, 0, 0}, 2051},
      {4, 64, 0, 1, kRowsAll, std::nullopt, std::nullopt, 2061},
      {3, 256, 1, 0, kRowsOff, 3, std::vector<float>{1, 1, 1}, 2071},
  };
  for (const CaseSpec& s : specs) {
    SCOPED_TRACE(::testing::Message()
                 << "tokens=" << s.tokens << " key_dim=" << s.key_dim
                 << " seed=" << s.seed);
    const auto sp = MakeSplitParams(s.tokens, /*kh=*/2, /*vh=*/4, s.key_dim,
                                    /*dv=*/64, /*taps=*/4, /*silu=*/1,
                                    s.channels_last, s.sigmoid_gate,
                                    /*conv_offset=*/8, /*conv_tail=*/4,
                                    /*zba_offset=*/4, /*zba_tail=*/8);
    FusedCase c = RandomFusedCase(sp, s.seed);
    c.valid_len = s.valid_len;
    c.mask = s.mask;
    const FusedResults ref = RunFused(sp, c, /*in_place=*/true, s.rows_mode);

    const int n_snap = s.tokens - 1;
    std::vector<CudaAllocation> conv_bufs, rec_bufs;
    LiteRtNvidiaRowStateOutputs conv_rs{};
    LiteRtNvidiaRowStateOutputs rec_rs{};
    conv_rs.count = n_snap;
    rec_rs.count = n_snap;
    for (int t = 0; t < n_snap; ++t) {
      conv_bufs.push_back(Upload(std::vector<float>(c.in.conv_state.size(), 9)));
      rec_bufs.push_back(Upload(std::vector<float>(c.in.state.size(), 9)));
      conv_rs.ptrs[t] = static_cast<float*>(conv_bufs.back().get());
      conv_rs.steps[t] = t + 1;
      rec_rs.ptrs[t] = static_cast<float*>(rec_bufs.back().get());
      rec_rs.steps[t] = t;
    }
    LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest(s.rows_mode);
    FusedDevice device(sp, c, /*in_place=*/true);
    device.Upload(c);
    ASSERT_EQ(device.LaunchWithRowStates(&conv_rs, &rec_rs, /*stream=*/nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const FusedResults got = device.Download();
    EXPECT_EQ(got.out, ref.out);
    expect_same_bits(got.conv_state, ref.conv_state, "conv_state");
    expect_same_bits(got.state, ref.state, "rec_state");

    for (int t = 0; t < n_snap; ++t) {
      FusedCase pref = c;
      pref.valid_len = t + 1;
      std::vector<float> pm(s.tokens, 0.0f);
      for (int i = 0; i <= t; ++i) {
        pm[i] = c.mask.has_value() ? (*c.mask)[i] : 1.0f;
      }
      pref.mask = std::move(pm);
      const FusedResults pref_ref =
          RunFused(sp, pref, /*in_place=*/false, s.rows_mode);
      expect_same_bits(Download(conv_bufs[t].get(), c.in.conv_state.size()),
                       pref_ref.conv_state, "vstep_conv");
      expect_same_bits(Download(rec_bufs[t].get(), c.in.state.size()),
                       pref_ref.state, "vstep_rec");
    }
  }
}

TEST(FusedGatedDeltaBlockTest, RowStatesCaptureAsThreeNodesAndValidate) {
  const RestoreRowsKernels restore;
  const auto sp = MakeSplitParams(
      /*tokens=*/4, /*kh=*/2, /*vh=*/4, /*dk=*/128, /*dv=*/64, /*taps=*/4,
      /*silu=*/1, /*channels_last=*/1, /*sigmoid_gate=*/0, /*conv_offset=*/0,
      /*conv_tail=*/0, /*zba_offset=*/0, /*zba_tail=*/0);
  auto make_case = [&](uint32_t seed, int kept) {
    FusedCase c = RandomFusedCase(sp, seed);
    c.valid_len = kept;
    c.mask = RightPadded(4, kept);
    return c;
  };
  const FusedCase c0 = make_case(2101, 4);
  FusedDevice device(sp, c0, /*in_place=*/true);
  std::vector<CudaAllocation> conv_bufs, rec_bufs;
  LiteRtNvidiaRowStateOutputs conv_rs{};
  LiteRtNvidiaRowStateOutputs rec_rs{};
  conv_rs.count = 3;
  rec_rs.count = 3;
  for (int t = 0; t < 3; ++t) {
    conv_bufs.push_back(Upload(std::vector<float>(c0.in.conv_state.size(), 0)));
    rec_bufs.push_back(Upload(std::vector<float>(c0.in.state.size(), 0)));
    conv_rs.ptrs[t] = static_cast<float*>(conv_bufs.back().get());
    conv_rs.steps[t] = t + 1;
    rec_rs.ptrs[t] = static_cast<float*>(rec_bufs.back().get());
    rec_rs.steps[t] = t;
  }

  // Validation checks: bad count, bad step, null/aliased pointers.
  LiteRtNvidiaRowStateOutputs bad = rec_rs;
  bad.count = -1;
  EXPECT_EQ(device.LaunchWithRowStates(nullptr, &bad, nullptr),
            cudaErrorInvalidValue);
  bad.count = kLiteRtNvidiaMaxRowStateOutputs + 1;
  EXPECT_EQ(device.LaunchWithRowStates(nullptr, &bad, nullptr),
            cudaErrorInvalidValue);
  bad = rec_rs;
  bad.steps[0] = 4;  // must be < tokens (4)
  EXPECT_EQ(device.LaunchWithRowStates(nullptr, &bad, nullptr),
            cudaErrorInvalidValue);
  bad = conv_rs;
  bad.steps[0] = 5;  // must be <= tokens (4)
  EXPECT_EQ(device.LaunchWithRowStates(&bad, nullptr, nullptr),
            cudaErrorInvalidValue);
  bad = rec_rs;
  bad.ptrs[0] = device.StatePtr();
  EXPECT_EQ(device.LaunchWithRowStates(nullptr, &bad, nullptr),
            cudaErrorInvalidValue);
  bad = rec_rs;
  bad.ptrs[1] = bad.ptrs[0];
  EXPECT_EQ(device.LaunchWithRowStates(nullptr, &bad, nullptr),
            cudaErrorInvalidValue);
  bad = rec_rs;
  bad.ptrs[0] = conv_rs.ptrs[0];
  EXPECT_EQ(device.LaunchWithRowStates(&conv_rs, &bad, nullptr),
            cudaErrorInvalidValue);

  // CUDA graph capture: exactly 3 nodes (Prologue, UpdateRowStates, Epilogue).
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  for (const cudaStreamCaptureMode mode :
       {cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeGlobal}) {
    device.Upload(c0);
    ASSERT_EQ(cudaStreamBeginCapture(stream, mode), cudaSuccess);
    const cudaError_t status =
        device.LaunchWithRowStates(&conv_rs, &rec_rs, stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    size_t nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
    EXPECT_EQ(nodes, 3u);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    for (int kept : {4, 2, 0}) {
      const FusedCase ci = make_case(2110 + kept, kept);
      device.Upload(ci);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const FusedResults got = device.Download();
      const FusedResults ref = RunFused(sp, ci, /*in_place=*/true, kRowsAuto);
      EXPECT_EQ(got.out, ref.out);
      EXPECT_EQ(got.conv_state, ref.conv_state);
      EXPECT_EQ(got.state, ref.state);
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(FusedGatedDeltaBlockTest, ShortConvWithRowStatesMatchesAndInPlace) {
  for (int tokens : {2, 3, 4}) {
    for (float res_scale : {0.0f, 0.5f}) {
      const LiteRtNvidiaShortConvParams p = {
          /*channels=*/512, tokens, /*taps=*/4, /*silu=*/1,
          /*channels_last=*/1, res_scale, /*num_heads=*/0};
      const std::vector<float> x = Fill(tokens * 512, 3001 + tokens, -1, 1);
      const std::vector<float> state = Fill(3 * 512, 3011 + tokens, -1, 1);
      const std::vector<float> w = Fill(4 * 512, 3021 + tokens, -1, 1);
      const int32_t valid = tokens > 2 ? 2 : tokens;

      auto d_x = Upload(x), d_state = Upload(state), d_w = Upload(w);
      auto d_y = Upload(std::vector<float>(x.size(), 9.0f));
      void* d_vl = nullptr;
      ASSERT_EQ(cudaMalloc(&d_vl, sizeof(int32_t)), cudaSuccess);
      CudaAllocation vl_guard(d_vl);
      ASSERT_EQ(cudaMemcpy(d_vl, &valid, sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      std::vector<CudaAllocation> snaps;
      LiteRtNvidiaRowStateOutputs rs{};
      rs.count = tokens - 1;
      for (int t = 0; t < rs.count; ++t) {
        snaps.push_back(Upload(std::vector<float>(state.size(), 9.0f)));
        rs.ptrs[t] = static_cast<float*>(snaps.back().get());
        rs.steps[t] = t + 1;
      }
      ASSERT_EQ(LiteRtNvidiaLaunchShortConvWithRowStates(
                    &p, static_cast<const float*>(d_x.get()),
                    static_cast<const float*>(d_state.get()),
                    static_cast<const float*>(d_w.get()), nullptr,
                    static_cast<const int32_t*>(d_vl),
                    static_cast<float*>(d_y.get()),
                    static_cast<float*>(d_state.get()), &rs, nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      // Reference primary output + final state.
      auto r_state = Upload(state);
      auto r_y = Upload(std::vector<float>(x.size(), 0.0f));
      ASSERT_EQ(LiteRtNvidiaLaunchShortConv(
                    &p, static_cast<const float*>(d_x.get()),
                    static_cast<const float*>(r_state.get()),
                    static_cast<const float*>(d_w.get()),
                    static_cast<const int32_t*>(d_vl),
                    static_cast<float*>(r_y.get()),
                    static_cast<float*>(r_state.get()), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(Download(d_y.get(), x.size()), Download(r_y.get(), x.size()));
      EXPECT_EQ(Download(d_state.get(), state.size()),
                Download(r_state.get(), state.size()));

      // Each snapshot matches the exact window slice at begin = t + 1.
      for (int t = 0; t < rs.count; ++t) {
        const std::vector<float> got = Download(snaps[t].get(), state.size());
        std::vector<float> want(state.size());
        for (int j = 0; j < 3; ++j) {
          const int pos = (t + 1) + j;
          for (int c = 0; c < 512; ++c) {
            want[j * 512 + c] =
                pos < 3 ? state[pos * 512 + c] : x[(pos - 3) * 512 + c];
          }
        }
        EXPECT_EQ(std::memcmp(got.data(), want.data(),
                              want.size() * sizeof(float)),
                  0);
      }
    }
  }
}

}  // namespace
