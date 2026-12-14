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

#include "litert/vendors/nvidia/trtllm/moe_int8.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_int8_reference.h"

namespace {

namespace ref = litert::nvidia::moe_int8_reference;

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, bytes == 0 ? 16 : bytes);
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(pointer);
}

template <typename T>
CudaAllocation Upload(const std::vector<T>& host) {
  auto device = AllocateCuda(host.size() * sizeof(T));
  if (device && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

template <typename T>
std::vector<T> Download(const void* device, size_t count) {
  std::vector<T> host(count);
  if (count > 0) {
    EXPECT_EQ(cudaMemcpy(host.data(), device, count * sizeof(T),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  return host;
}

uint32_t FloatBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

ref::Shape ToRefShape(const LiteRtNvidiaMoeShape& shape) {
  return ref::Shape{shape.rows,      shape.top_k,      shape.experts,
                    shape.model_dim, shape.hidden_dim, shape.gate};
}

// Synthetic INT8 weights covering [-128, 127], explicitly planting -128 and
// 127 across every tensor.
std::vector<int8_t> MakeSyntheticInt8(size_t count, uint32_t seed) {
  std::vector<int8_t> out(count);
  for (size_t i = 0; i < count; ++i) {
    if ((i + seed) % 37 == 0) {
      out[i] = -128;
    } else if ((i + seed) % 41 == 0) {
      out[i] = 127;
    } else {
      const uint32_t h =
          static_cast<uint32_t>(i) * 2654435761u ^ (seed * 2246822519u);
      out[i] = static_cast<int8_t>(static_cast<int>(h & 0xffu) - 128);
    }
  }
  return out;
}

std::vector<float> MakeSyntheticScales(size_t count, float base, float step,
                                       uint32_t seed) {
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    out[i] = base + step * static_cast<float>((i * 7 + seed) % 23);
  }
  return out;
}

TEST(MoeInt8Test, SupportsAndWorkspaceBytes) {
  for (int rows : {1, 3, 8, 128, 257}) {
    for (int gate : {1, 2, 3}) {
      const LiteRtNvidiaMoeShape valid = {rows,
                                          /*top_k=*/3,
                                          /*experts=*/8,
                                          /*model_dim=*/64,
                                          /*hidden_dim=*/96,
                                          gate};
      EXPECT_TRUE(LiteRtNvidiaMoeInt8Supports(&valid));
      const size_t min_bytes = static_cast<size_t>(rows) * valid.top_k *
                               valid.hidden_dim * sizeof(float);
      const size_t ws_bytes = LiteRtNvidiaMoeInt8WorkspaceBytes(&valid);
      EXPECT_GE(ws_bytes, min_bytes);
      EXPECT_EQ(ws_bytes % 256, 0u);
    }
  }

  EXPECT_FALSE(LiteRtNvidiaMoeInt8Supports(nullptr));
  EXPECT_EQ(LiteRtNvidiaMoeInt8WorkspaceBytes(nullptr), 0u);

  const LiteRtNvidiaMoeShape invalid_cases[] = {
      {0, 2, 4, 64, 96, 1},          // rows < 1
      {1, 0, 4, 64, 96, 1},          // top_k < 1
      {1, 33, 64, 64, 96, 1},        // top_k > 32
      {1, 2, 0, 64, 96, 1},          // experts < 1
      {1, 2, 1025, 64, 96, 1},       // experts > 1024
      {1, 2, 4, 0, 96, 1},           // model_dim <= 0
      {1, 2, 4, 6, 96, 1},           // model_dim % 4 != 0
      {1, 2, 4, 64, 0, 1},           // hidden_dim <= 0
      {1, 2, 4, 64, 14, 1},          // hidden_dim % 4 != 0
      {1, 2, 4, 64, 96, 0},          // gate invalid
      {1, 2, 4, 64, 96, 4},          // gate invalid
      {100000000, 8, 8, 64, 96, 1},  // rows * top_k overflow guard
  };
  for (const auto& bad : invalid_cases) {
    EXPECT_FALSE(LiteRtNvidiaMoeInt8Supports(&bad));
    EXPECT_EQ(LiteRtNvidiaMoeInt8WorkspaceBytes(&bad), 0u);
  }
}

TEST(MoeInt8Test, InvalidArgumentsReturnInvalidValue) {
  const LiteRtNvidiaMoeShape shape = {1, 2, 4, 32, 32, 1};
  int8_t dummy_i8 = 0;
  float dummy_f = 0.0f;
  int32_t dummy_i32 = 0;
  uint16_t dummy_bf16 = 0;
  const LiteRtNvidiaMoeInt8Weights valid_w = {&dummy_i8, &dummy_i8, &dummy_i8,
                                              &dummy_f,  &dummy_f,  &dummy_f};

  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(nullptr, &valid_w, &dummy_bf16,
                                            &dummy_i32, &dummy_f, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(&shape, nullptr, &dummy_bf16,
                                            &dummy_i32, &dummy_f, nullptr),
            cudaErrorInvalidValue);
  LiteRtNvidiaMoeInt8Weights missing_gate = valid_w;
  missing_gate.gate = nullptr;
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(&shape, &missing_gate, &dummy_bf16,
                                            &dummy_i32, &dummy_f, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(&shape, &valid_w, nullptr,
                                            &dummy_i32, &dummy_f, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(&shape, &valid_w, &dummy_bf16,
                                            nullptr, &dummy_f, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(&shape, &valid_w, &dummy_bf16,
                                            &dummy_i32, nullptr, nullptr),
            cudaErrorInvalidValue);

  EXPECT_EQ(
      LiteRtNvidiaLaunchMoeInt8Down(nullptr, &valid_w, &dummy_f, &dummy_i32,
                                    &dummy_f, &dummy_f, &dummy_bf16, nullptr),
      cudaErrorInvalidValue);
  LiteRtNvidiaMoeInt8Weights missing_down = valid_w;
  missing_down.down = nullptr;
  EXPECT_EQ(
      LiteRtNvidiaLaunchMoeInt8Down(&shape, &missing_down, &dummy_f, &dummy_i32,
                                    &dummy_f, &dummy_f, &dummy_bf16, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchMoeInt8Down(&shape, &valid_w, &dummy_f, &dummy_i32,
                                    &dummy_f, nullptr, &dummy_bf16, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchMoeInt8Down(&shape, &valid_w, &dummy_f, &dummy_i32,
                                    &dummy_f, &dummy_f, nullptr, nullptr),
      cudaErrorInvalidValue);
}

// Verifies that MoeInt8Hidden reproduces the reference fmaf and warp/CTA
// reduction order bit-for-bit by choosing positive gate inputs where Gelu(g)
// saturates identically to g in FP32 for all three gate activations, and also
// checks that out-of-range expert indices zero pre-poisoned workspace rows.
TEST(MoeInt8Test, HiddenSumsBitExactAgainstReference) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";

  struct HiddenCase {
    int rows;
    int top_k;
    int experts;
    int model_dim;
    int hidden_dim;
    int gate;
  };
  // Include model_dim = 544 (> 128 * 4 = 512) to exercise all 4 warps and
  // multiple iterations per thread in MoeInt8HiddenKernel.
  const HiddenCase cases[] = {
      {3, 2, 4, 64, 96, 1},
      {4, 3, 6, 96, 64, 2},
      {2, 2, 4, 544, 32, 3},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " model_dim=" << c.model_dim
                 << " hidden_dim=" << c.hidden_dim << " gate=" << c.gate);
    const LiteRtNvidiaMoeShape shape = {c.rows,      c.top_k,      c.experts,
                                        c.model_dim, c.hidden_dim, c.gate};
    const size_t gate_count =
        static_cast<size_t>(c.hidden_dim) * c.experts * c.model_dim;
    // Positive gate weights (including 127) and positive BF16 activations with
    // gate_scale >= 0.05 ensure g >= 32.0f, so Gelu(g, gate) == g bit-exact
    // in FP32 on both GPU and CPU, directly exposing any fmaf/reduction drift.
    std::vector<int8_t> gate_w(gate_count);
    for (size_t i = 0; i < gate_count; ++i) {
      gate_w[i] =
          static_cast<int8_t>((i % 29 == 0) ? 127 : (16 + (i * 13) % 112));
    }
    const std::vector<int8_t> up_w = MakeSyntheticInt8(gate_count, 19);
    const std::vector<float> gate_s = MakeSyntheticScales(
        static_cast<size_t>(c.hidden_dim) * c.experts, 0.15f, 0.002f, 3);
    const std::vector<float> up_s = MakeSyntheticScales(
        static_cast<size_t>(c.hidden_dim) * c.experts, 0.004f, 0.0007f, 7);

    std::vector<uint16_t> act(static_cast<size_t>(c.rows) * c.model_dim);
    for (size_t i = 0; i < act.size(); ++i) {
      act[i] = ref::FloatToBf16Bits(0.25f +
                                    0.0625f * static_cast<float>((i * 5) % 17));
    }
    const size_t pairs = static_cast<size_t>(c.rows) * c.top_k;
    std::vector<int32_t> top_indices(pairs);
    for (size_t p = 0; p < pairs; ++p) {
      top_indices[p] = static_cast<int32_t>(p % c.experts);
    }
    // Inject out-of-range expert indices (negative and >= experts).
    top_indices[0] = -1;
    top_indices[pairs - 1] = c.experts;

    auto d_gate = Upload(gate_w);
    auto d_up = Upload(up_w);
    auto d_gate_s = Upload(gate_s);
    auto d_up_s = Upload(up_s);
    auto d_act = Upload(act);
    auto d_idx = Upload(top_indices);
    const size_t ws_bytes = LiteRtNvidiaMoeInt8WorkspaceBytes(&shape);
    ASSERT_GT(ws_bytes, 0u);
    // Pre-poison workspace with NaN so out-of-range rows must be overwritten
    // with exact +0.0f.
    std::vector<float> poison(ws_bytes / sizeof(float),
                              std::numeric_limits<float>::quiet_NaN());
    auto d_ws = Upload(poison);

    const LiteRtNvidiaMoeInt8Weights dev_w = {
        static_cast<const int8_t*>(d_gate.get()),
        static_cast<const int8_t*>(d_up.get()),
        /*down=*/nullptr,
        static_cast<const float*>(d_gate_s.get()),
        static_cast<const float*>(d_up_s.get()),
        /*down_scale=*/nullptr};
    ASSERT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(
                  &shape, &dev_w, d_act.get(),
                  static_cast<const int32_t*>(d_idx.get()), d_ws.get(),
                  /*stream=*/nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<float> got =
        Download<float>(d_ws.get(), pairs * static_cast<size_t>(c.hidden_dim));
    const ref::Weights ref_w{gate_w.data(), up_w.data(), nullptr,
                             gate_s.data(), up_s.data(), nullptr};
    const std::vector<float> expected = ref::MoeInt8Hidden(
        ToRefShape(shape), ref_w, act.data(), top_indices.data());
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_EQ(FloatBits(got[i]), FloatBits(expected[i])) << "i=" << i;
    }
  }
}

// Verifies that MoeInt8Down reproduces the reference down dot-product sums,
// weighted combine order, out-of-range expert skipping, and round-to-nearest-
// even BF16 conversion bit-for-bit across row counts and top_k values.
TEST(MoeInt8Test, DownAndCombineBitExactAgainstReference) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";

  struct DownCase {
    int rows;
    int top_k;
    int experts;
    int model_dim;
    int hidden_dim;
  };
  // Covers rows {1, 3, 8, 128, 257}, top_k = 1..10 (including > 8 warps),
  // and hidden_dim = 160 (> 32 * 4 = 128, multi-iteration per warp lane).
  const DownCase cases[] = {
      {1, 1, 4, 64, 96},   {3, 3, 6, 96, 160},  {8, 10, 12, 64, 128},
      {128, 2, 8, 64, 96}, {257, 3, 6, 64, 96},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k
                 << " hidden_dim=" << c.hidden_dim);
    const LiteRtNvidiaMoeShape shape = {c.rows,      c.top_k,      c.experts,
                                        c.model_dim, c.hidden_dim, /*gate=*/1};
    const size_t pairs = static_cast<size_t>(c.rows) * c.top_k;
    const std::vector<int8_t> down_w = MakeSyntheticInt8(
        static_cast<size_t>(c.model_dim) * c.experts * c.hidden_dim, 29);
    const std::vector<float> down_s = MakeSyntheticScales(
        static_cast<size_t>(c.model_dim) * c.experts, 0.003f, 0.0005f, 11);
    std::vector<float> hidden(pairs * static_cast<size_t>(c.hidden_dim));
    for (size_t i = 0; i < hidden.size(); ++i) {
      hidden[i] =
          static_cast<float>(static_cast<int>((i * 19 + 5) % 97) - 48) / 13.0f;
    }
    std::vector<int32_t> top_indices(pairs);
    std::vector<float> top_weights(pairs);
    for (int r = 0; r < c.rows; ++r) {
      for (int j = 0; j < c.top_k; ++j) {
        const size_t p = static_cast<size_t>(r) * c.top_k + j;
        // Include duplicate experts on some rows.
        top_indices[p] = (r % 7 == 0 && j == 1) ? top_indices[p - 1]
                                                : ((r * 3 + j * 2) % c.experts);
        top_weights[p] = 0.1f + 0.07f * static_cast<float>((r + j) % 9);
      }
    }
    // Inject out-of-range expert indices with NaN payloads to verify skipping.
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    top_indices[0] = -1;
    top_weights[0] = kNan;
    for (int k = 0; k < c.hidden_dim; ++k) {
      hidden[static_cast<size_t>(k)] = kNan;
    }
    if (c.rows >= 3) {
      // Make every slot of row 2 out of range: output must be exact +0.0f.
      for (int j = 0; j < c.top_k; ++j) {
        const size_t p = static_cast<size_t>(2) * c.top_k + j;
        top_indices[p] = (j % 2 == 0) ? -3 : (c.experts + j);
        top_weights[p] = kNan;
      }
    }
    const std::vector<float> expert_scale =
        MakeSyntheticScales(static_cast<size_t>(c.experts), 0.75f, 0.04f, 5);

    auto d_down = Upload(down_w);
    auto d_down_s = Upload(down_s);
    auto d_hidden = Upload(hidden);
    auto d_idx = Upload(top_indices);
    auto d_tw = Upload(top_weights);
    auto d_es = Upload(expert_scale);
    auto d_out = AllocateCuda(static_cast<size_t>(c.rows) * c.model_dim *
                              sizeof(uint16_t));

    const LiteRtNvidiaMoeInt8Weights dev_w = {
        /*gate=*/nullptr,
        /*up=*/nullptr,
        static_cast<const int8_t*>(d_down.get()),
        /*gate_scale=*/nullptr,
        /*up_scale=*/nullptr,
        static_cast<const float*>(d_down_s.get())};
    ASSERT_EQ(LiteRtNvidiaLaunchMoeInt8Down(
                  &shape, &dev_w, d_hidden.get(),
                  static_cast<const int32_t*>(d_idx.get()),
                  static_cast<const float*>(d_tw.get()),
                  static_cast<const float*>(d_es.get()), d_out.get(),
                  /*stream=*/nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<uint16_t> got = Download<uint16_t>(
        d_out.get(), static_cast<size_t>(c.rows) * c.model_dim);
    const ref::Weights ref_w{nullptr, nullptr, down_w.data(),
                             nullptr, nullptr, down_s.data()};
    const std::vector<uint16_t> expected = ref::MoeInt8DownBf16(
        ToRefShape(shape), ref_w, hidden.data(), top_indices.data(),
        top_weights.data(), expert_scale.data());
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_EQ(got[i], expected[i]) << "i=" << i;
    }
    if (c.rows >= 3) {
      for (int o = 0; o < c.model_dim; ++o) {
        EXPECT_EQ(got[static_cast<size_t>(2) * c.model_dim + o], 0x0000u);
      }
    }
  }
}

TEST(MoeInt8Test, EndToEndMatchesReferenceWithinOneBf16Ulp) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";

  for (int gate : {1, 2, 3}) {
    for (int rows : {1, 3, 8, 128, 257}) {
      SCOPED_TRACE(::testing::Message() << "gate=" << gate << " rows=" << rows);
      const LiteRtNvidiaMoeShape shape = {rows,
                                          /*top_k=*/3,
                                          /*experts=*/8,
                                          /*model_dim=*/64,
                                          /*hidden_dim=*/96,
                                          gate};
      const size_t gate_count = static_cast<size_t>(shape.hidden_dim) *
                                shape.experts * shape.model_dim;
      const size_t down_count = static_cast<size_t>(shape.model_dim) *
                                shape.experts * shape.hidden_dim;
      const std::vector<int8_t> gate_w =
          MakeSyntheticInt8(gate_count, static_cast<uint32_t>(gate * 11 + 1));
      const std::vector<int8_t> up_w =
          MakeSyntheticInt8(gate_count, static_cast<uint32_t>(gate * 13 + 2));
      const std::vector<int8_t> down_w =
          MakeSyntheticInt8(down_count, static_cast<uint32_t>(gate * 17 + 3));
      const std::vector<float> gate_s = MakeSyntheticScales(
          static_cast<size_t>(shape.hidden_dim) * shape.experts, 0.002f,
          0.0002f, 1);
      const std::vector<float> up_s = MakeSyntheticScales(
          static_cast<size_t>(shape.hidden_dim) * shape.experts, 0.0025f,
          0.00015f, 2);
      const std::vector<float> down_s = MakeSyntheticScales(
          static_cast<size_t>(shape.model_dim) * shape.experts, 0.003f,
          0.00025f, 3);

      std::vector<uint16_t> act(static_cast<size_t>(shape.rows) *
                                shape.model_dim);
      for (size_t i = 0; i < act.size(); ++i) {
        const float v = static_cast<float>(
                            static_cast<int>((i * 23 + gate * 7) % 61) - 30) /
                        19.0f;
        act[i] = ref::FloatToBf16Bits(v);
      }
      const size_t pairs = static_cast<size_t>(shape.rows) * shape.top_k;
      std::vector<int32_t> top_indices(pairs);
      std::vector<float> top_weights(pairs);
      for (int r = 0; r < shape.rows; ++r) {
        for (int j = 0; j < shape.top_k; ++j) {
          const size_t p = static_cast<size_t>(r) * shape.top_k + j;
          top_indices[p] = (r + j * 3) % shape.experts;
          top_weights[p] = 0.2f + 0.15f * static_cast<float>(j);
        }
      }
      // Exercise out-of-range expert indices in end-to-end runs.
      top_indices[0] = -1;
      if (pairs > 1) top_indices[pairs - 1] = shape.experts;

      const std::vector<float> expert_scale = MakeSyntheticScales(
          static_cast<size_t>(shape.experts), 0.8f, 0.05f, 9);

      auto d_gate = Upload(gate_w);
      auto d_up = Upload(up_w);
      auto d_down = Upload(down_w);
      auto d_gate_s = Upload(gate_s);
      auto d_up_s = Upload(up_s);
      auto d_down_s = Upload(down_s);
      auto d_act = Upload(act);
      auto d_idx = Upload(top_indices);
      auto d_tw = Upload(top_weights);
      auto d_es = Upload(expert_scale);
      const size_t ws_bytes = LiteRtNvidiaMoeInt8WorkspaceBytes(&shape);
      ASSERT_GT(ws_bytes, 0u);
      auto d_ws = AllocateCuda(ws_bytes);
      auto d_out = AllocateCuda(static_cast<size_t>(shape.rows) *
                                shape.model_dim * sizeof(uint16_t));

      const LiteRtNvidiaMoeInt8Weights dev_w = {
          static_cast<const int8_t*>(d_gate.get()),
          static_cast<const int8_t*>(d_up.get()),
          static_cast<const int8_t*>(d_down.get()),
          static_cast<const float*>(d_gate_s.get()),
          static_cast<const float*>(d_up_s.get()),
          static_cast<const float*>(d_down_s.get())};
      ASSERT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(
                    &shape, &dev_w, d_act.get(),
                    static_cast<const int32_t*>(d_idx.get()), d_ws.get(),
                    /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchMoeInt8Down(
                    &shape, &dev_w, d_ws.get(),
                    static_cast<const int32_t*>(d_idx.get()),
                    static_cast<const float*>(d_tw.get()),
                    static_cast<const float*>(d_es.get()), d_out.get(),
                    /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const std::vector<float> got_hidden = Download<float>(
          d_ws.get(), pairs * static_cast<size_t>(shape.hidden_dim));
      const std::vector<uint16_t> got_out = Download<uint16_t>(
          d_out.get(), static_cast<size_t>(shape.rows) * shape.model_dim);

      const ref::Weights ref_w{gate_w.data(), up_w.data(), down_w.data(),
                               gate_s.data(), up_s.data(), down_s.data()};
      std::vector<float> half_gu;
      const std::vector<float> expected_hidden = ref::MoeInt8Hidden(
          ToRefShape(shape), ref_w, act.data(), top_indices.data(), &half_gu);
      const std::vector<uint16_t> expected_out = ref::MoeInt8DownBf16(
          ToRefShape(shape), ref_w, expected_hidden.data(), top_indices.data(),
          top_weights.data(), expert_scale.data());
      const std::vector<uint16_t> exact_from_device_hidden =
          ref::MoeInt8DownBf16(ToRefShape(shape), ref_w, got_hidden.data(),
                               top_indices.data(), top_weights.data(),
                               expert_scale.data());

      // Out-of-range pairs must produce exact +0.0f in workspace.
      for (int o = 0; o < shape.hidden_dim; ++o) {
        EXPECT_EQ(FloatBits(got_hidden[static_cast<size_t>(o)]), 0x00000000u);
        if (pairs > 1) {
          EXPECT_EQ(FloatBits(got_hidden[(pairs - 1) * shape.hidden_dim + o]),
                    0x00000000u);
        }
      }
      // Hidden rows match host-libm reference within FP32 transcendental ULP
      // tolerance (device __expf/tanhf/erff vs host std::exp/tanh/erf). When
      // g < 0, (1 + erf(g / sqrt(2))) or (1 + tanh(inner)) cancels near zero
      // while a 1-2 ULP (2^-24..2^-23) difference in erff/tanhf scales by
      // 0.5 * |g * u| (`half_gu[i]`). Bounding each element with `half_gu[i]`
      // stays tight when |g * u| is small and exact under tail cancellation.
      const float kFp32Ulp = std::ldexp(1.0f, -24);
      ASSERT_EQ(got_hidden.size(), expected_hidden.size());
      ASSERT_EQ(half_gu.size(), expected_hidden.size());
      for (size_t i = 0; i < got_hidden.size(); ++i) {
        const float tol = 1e-5f * std::fabs(expected_hidden[i]) +
                          4.0f * half_gu[i] * kFp32Ulp + 1e-6f;
        EXPECT_NEAR(got_hidden[i], expected_hidden[i], tol)
            << "hidden i=" << i << " half_gu=" << half_gu[i];
      }
      // Down + weighted combine matches the device hidden bit-for-bit, and
      // matches the host-libm end-to-end reference within 1 BF16 ULP (with a
      // tiny absolute floor so near-zero cancellation cannot flake on BF16
      // bit-pattern ULP distance).
      ASSERT_EQ(got_out.size(), expected_out.size());
      for (size_t i = 0; i < got_out.size(); ++i) {
        EXPECT_EQ(got_out[i], exact_from_device_hidden[i]) << "i=" << i;
        const float got_f = ref::Bf16BitsToFloat(got_out[i]);
        const float exp_f = ref::Bf16BitsToFloat(expected_out[i]);
        const bool within_tolerance =
            ref::Bf16UlpDistance(got_out[i], expected_out[i]) <= 1 ||
            std::fabs(got_f - exp_f) <= 1e-4f;
        EXPECT_TRUE(within_tolerance)
            << "i=" << i << " got=" << got_f << " expected=" << exp_f
            << " bf16_ulp="
            << ref::Bf16UlpDistance(got_out[i], expected_out[i]);
      }
    }
  }
}

TEST(MoeInt8Test, ExtremeInt8CodesMin128AndMax127) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";

  const LiteRtNvidiaMoeShape shape = {
      /*rows=*/2,       /*top_k=*/2,       /*experts=*/2,
      /*model_dim=*/32, /*hidden_dim=*/32,
      /*gate=*/2};
  const size_t w_count =
      static_cast<size_t>(shape.hidden_dim) * shape.experts * shape.model_dim;
  std::vector<int8_t> gate_w(w_count);
  std::vector<int8_t> up_w(w_count);
  std::vector<int8_t> down_w(w_count);
  for (int o = 0; o < shape.hidden_dim; ++o) {
    for (int e = 0; e < shape.experts; ++e) {
      const size_t row = static_cast<size_t>(o) * shape.experts + e;
      for (int k = 0; k < shape.model_dim; ++k) {
        // Expert 0: positive 127 gate, negative -128 up, -128 down.
        // Expert 1: negative -128 gate (with negative x -> positive dot),
        //           +127 up, +127 down.
        gate_w[row * shape.model_dim + k] = (e == 0) ? 127 : -128;
        up_w[row * shape.model_dim + k] = (e == 0) ? -128 : 127;
        down_w[row * shape.hidden_dim + k] = (e == 0) ? -128 : 127;
      }
    }
  }
  // 2^-6 exact power-of-two scale.
  const std::vector<float> scales(
      static_cast<size_t>(shape.hidden_dim) * shape.experts, 0.015625f);
  // Row 0: +1.0f; Row 1: -1.0f.
  std::vector<uint16_t> act(static_cast<size_t>(shape.rows) * shape.model_dim);
  for (int k = 0; k < shape.model_dim; ++k) {
    act[static_cast<size_t>(k)] = ref::FloatToBf16Bits(1.0f);
    act[static_cast<size_t>(shape.model_dim) + k] = ref::FloatToBf16Bits(-1.0f);
  }
  const std::vector<int32_t> top_indices = {0, 1, 1, 0};
  const std::vector<float> top_weights = {0.75f, 0.25f, 0.5f, 0.5f};
  const std::vector<float> expert_scale = {1.0f, 0.5f};

  auto d_gate = Upload(gate_w);
  auto d_up = Upload(up_w);
  auto d_down = Upload(down_w);
  auto d_s = Upload(scales);
  auto d_act = Upload(act);
  auto d_idx = Upload(top_indices);
  auto d_tw = Upload(top_weights);
  auto d_es = Upload(expert_scale);
  auto d_ws = AllocateCuda(LiteRtNvidiaMoeInt8WorkspaceBytes(&shape));
  auto d_out = AllocateCuda(static_cast<size_t>(shape.rows) * shape.model_dim *
                            sizeof(uint16_t));

  const LiteRtNvidiaMoeInt8Weights dev_w = {
      static_cast<const int8_t*>(d_gate.get()),
      static_cast<const int8_t*>(d_up.get()),
      static_cast<const int8_t*>(d_down.get()),
      static_cast<const float*>(d_s.get()),
      static_cast<const float*>(d_s.get()),
      static_cast<const float*>(d_s.get())};
  ASSERT_EQ(LiteRtNvidiaLaunchMoeInt8Hidden(
                &shape, &dev_w, d_act.get(),
                static_cast<const int32_t*>(d_idx.get()), d_ws.get(), nullptr),
            cudaSuccess);
  ASSERT_EQ(
      LiteRtNvidiaLaunchMoeInt8Down(
          &shape, &dev_w, d_ws.get(), static_cast<const int32_t*>(d_idx.get()),
          static_cast<const float*>(d_tw.get()),
          static_cast<const float*>(d_es.get()), d_out.get(), nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const std::vector<float> got_hidden =
      Download<float>(d_ws.get(), static_cast<size_t>(shape.rows) *
                                      shape.top_k * shape.hidden_dim);
  const std::vector<uint16_t> got_out = Download<uint16_t>(
      d_out.get(), static_cast<size_t>(shape.rows) * shape.model_dim);
  const ref::Weights ref_w{gate_w.data(), up_w.data(),   down_w.data(),
                           scales.data(), scales.data(), scales.data()};
  const std::vector<float> expected_hidden = ref::MoeInt8Hidden(
      ToRefShape(shape), ref_w, act.data(), top_indices.data());
  const std::vector<uint16_t> expected_out = ref::MoeInt8DownBf16(
      ToRefShape(shape), ref_w, expected_hidden.data(), top_indices.data(),
      top_weights.data(), expert_scale.data());

  // For g = 32 * 127 * 2^-6 = 63.5 (and 64.0 for (-1) * (-128)), erf(g/sqrt(2))
  // saturates to 1.0f, and for g = -63.5 / -64.0, erf saturates to -1.0f, so
  // both hidden AND output match bit-for-bit!
  ASSERT_EQ(got_hidden.size(), expected_hidden.size());
  for (size_t i = 0; i < got_hidden.size(); ++i) {
    EXPECT_EQ(FloatBits(got_hidden[i]), FloatBits(expected_hidden[i]))
        << "hidden i=" << i;
  }
  ASSERT_EQ(got_out.size(), expected_out.size());
  for (size_t i = 0; i < got_out.size(); ++i) {
    EXPECT_EQ(got_out[i], expected_out[i]) << "out i=" << i;
  }
}

}  // namespace
