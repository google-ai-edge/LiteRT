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
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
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

}  // namespace
