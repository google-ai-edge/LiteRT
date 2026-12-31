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

#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/head_kernels.h"
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_hidden_rotation.h"

extern "C" void LiteRtNvidiaSetMoeDecodeOptOverrideForTest(int32_t mode);
extern "C" void LiteRtNvidiaSetGemvAdaptiveTilesOverrideForTest(int32_t mode);
extern "C" void LiteRtNvidiaSetDenseTileRowsOverrideForTest(int32_t tile_rows);
extern "C" cudaError_t LiteRtNvidiaLaunchDenseMmaVariantForTest(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, void* workspace, int rows, int input_size, int output_size,
    int warps, int splits, cudaStream_t stream);
extern "C" size_t LiteRtNvidiaDenseMmaPreNormVariantWorkspaceBytesForTest(
    int rows, int input_size, int output_size, int splits);
extern "C" cudaError_t LiteRtNvidiaLaunchDenseMmaPreNormVariantForTest(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, void* workspace, int rows, int input_size, int output_size,
    int warps, int splits, cudaStream_t stream);

namespace {

class ScopedMoeDecodeOptOverride {
 public:
  explicit ScopedMoeDecodeOptOverride(int32_t mode) {
    LiteRtNvidiaSetMoeDecodeOptOverrideForTest(mode);
  }
  ~ScopedMoeDecodeOptOverride() {
    LiteRtNvidiaSetMoeDecodeOptOverrideForTest(-1);
  }
  ScopedMoeDecodeOptOverride(const ScopedMoeDecodeOptOverride&) = delete;
  ScopedMoeDecodeOptOverride& operator=(const ScopedMoeDecodeOptOverride&) =
      delete;
};

class ScopedGemvAdaptiveTilesOverride {
 public:
  explicit ScopedGemvAdaptiveTilesOverride(int32_t mode) {
    LiteRtNvidiaSetGemvAdaptiveTilesOverrideForTest(mode);
  }
  ~ScopedGemvAdaptiveTilesOverride() {
    LiteRtNvidiaSetGemvAdaptiveTilesOverrideForTest(-1);
  }
  ScopedGemvAdaptiveTilesOverride(const ScopedGemvAdaptiveTilesOverride&) =
      delete;
  ScopedGemvAdaptiveTilesOverride& operator=(
      const ScopedGemvAdaptiveTilesOverride&) = delete;
};

class ScopedDenseTileRowsOverride {
 public:
  explicit ScopedDenseTileRowsOverride(int32_t tile_rows) {
    LiteRtNvidiaSetDenseTileRowsOverrideForTest(tile_rows);
  }
  ~ScopedDenseTileRowsOverride() {
    LiteRtNvidiaSetDenseTileRowsOverrideForTest(-1);
  }
  ScopedDenseTileRowsOverride(const ScopedDenseTileRowsOverride&) = delete;
  ScopedDenseTileRowsOverride& operator=(const ScopedDenseTileRowsOverride&) =
      delete;
};

class ScopedGemvNarrowTileRowsOverride {
 public:
  explicit ScopedGemvNarrowTileRowsOverride(int32_t tile_rows) {
    LiteRtNvidiaSetGemvNarrowTileRowsOverrideForTest(tile_rows);
  }
  ~ScopedGemvNarrowTileRowsOverride() {
    LiteRtNvidiaSetGemvNarrowTileRowsOverrideForTest(-1);
  }
  ScopedGemvNarrowTileRowsOverride(const ScopedGemvNarrowTileRowsOverride&) =
      delete;
  ScopedGemvNarrowTileRowsOverride& operator=(
      const ScopedGemvNarrowTileRowsOverride&) = delete;
};

class ScopedMoeBlockDenseTileRowsOverride {
 public:
  explicit ScopedMoeBlockDenseTileRowsOverride(int32_t tile_rows) {
    LiteRtNvidiaSetMoeBlockDenseTileRowsOverrideForTest(tile_rows);
  }
  ~ScopedMoeBlockDenseTileRowsOverride() {
    LiteRtNvidiaSetMoeBlockDenseTileRowsOverrideForTest(-1);
  }
  ScopedMoeBlockDenseTileRowsOverride(
      const ScopedMoeBlockDenseTileRowsOverride&) = delete;
  ScopedMoeBlockDenseTileRowsOverride& operator=(
      const ScopedMoeBlockDenseTileRowsOverride&) = delete;
};

class ScopedMoeBlockRouterFirstOverride {
 public:
  explicit ScopedMoeBlockRouterFirstOverride(int32_t max_rows) {
    LiteRtNvidiaSetMoeBlockRouterFirstOverrideForTest(max_rows);
  }
  ~ScopedMoeBlockRouterFirstOverride() {
    LiteRtNvidiaSetMoeBlockRouterFirstOverrideForTest(-1);
  }
  ScopedMoeBlockRouterFirstOverride(const ScopedMoeBlockRouterFirstOverride&) =
      delete;
  ScopedMoeBlockRouterFirstOverride& operator=(
      const ScopedMoeBlockRouterFirstOverride&) = delete;
};

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, bytes);
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(pointer);
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

// Round-to-nearest-even FP32 -> FP16 for normal values.
uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
  uint32_t mantissa = bits & 0x7fffffu;
  if (exponent <= 0 || exponent >= 31) {
    ADD_FAILURE() << "FP16 test value out of the normal range: " << value;
    return static_cast<uint16_t>(sign);
  }
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t remainder = mantissa & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (half & 1u))) {
    ++half;
  }
  return static_cast<uint16_t>(sign | half);
}

float HalfBitsToFloat(uint16_t value) {
  const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;
  const uint32_t exponent = (value >> 10) & 0x1fu;
  const uint32_t mantissa = value & 0x3ffu;
  uint32_t bits = sign;
  if (exponent != 0) {
    bits |= ((exponent + 127 - 15) << 23) | (mantissa << 13);
  } else if (mantissa != 0) {
    float result = std::ldexp(static_cast<float>(mantissa), -24);
    return (value & 0x8000u) ? -result : result;
  }
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

int8_t DecodeInt4(const std::vector<uint8_t>& packed, size_t index) {
  const uint8_t bits = (packed[index / 2] >> (4 * (index % 2))) & 0xf;
  return static_cast<int8_t>(static_cast<int>(bits ^ 8) - 8);
}

// Row-major [n, k] INT4 values, the even element in the low nibble.
std::vector<uint8_t> MakeInt4Weights(int n, int k, int seed) {
  std::vector<uint8_t> weights(static_cast<size_t>(n) * k / 2, 0);
  for (int row = 0; row < n; ++row) {
    for (int column = 0; column < k; ++column) {
      const int value = ((5 * row + 3 * column + seed + row / 3) % 16) - 8;
      const size_t index = static_cast<size_t>(row) * k + column;
      weights[index / 2] |= (static_cast<uint8_t>(value) & 0xf)
                            << (4 * (index % 2));
    }
  }
  return weights;
}

// FP16 scales [n, k / 32] in the range of Gemma 4 26B's blockwise scales.
std::vector<uint16_t> MakeScales(int n, int k, int seed) {
  const int blocks = k / 32;
  std::vector<uint16_t> scales(static_cast<size_t>(n) * blocks);
  for (int row = 0; row < n; ++row) {
    for (int b = 0; b < blocks; ++b) {
      scales[static_cast<size_t>(row) * blocks + b] = FloatToHalfBits(
          0.003f +
          0.0002f * static_cast<float>((row * 7 + b * 13 + seed) % 97));
    }
  }
  return scales;
}

float Gelu(float x, int gate) {
  if (gate == 3) return x / (1.0f + std::exp(-x));
  if (gate == 1) {
    return 0.5f * x *
           (1.0f +
            std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  }
  return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
}

float ActivateGateUp(float gate_val, float up_val, int gate, float gate_softcap,
                     float up_softcap) {
  if (gate_softcap == 0.0f && up_softcap == 0.0f) {
    return Gelu(gate_val, gate) * up_val;
  }
  const float g_cap = gate_softcap > 0.0f
                          ? gate_softcap * std::tanh(gate_val / gate_softcap)
                          : gate_val;
  const float u_cap =
      up_softcap > 0.0f ? up_softcap * std::tanh(up_val / up_softcap) : up_val;
  const float g_act = gate_softcap > 0.0f ? g_cap / (1.0f + std::exp(-gate_val))
                                          : Gelu(gate_val, gate);
  return g_act * u_cap;
}

// y[r][n] of the blockwise GEMV, summing each block first as the kernel's
// reference contract.
float Reference(const std::vector<uint16_t>& activation,
                const std::vector<uint8_t>& weights,
                const std::vector<uint16_t>& scales, int r, int row, int k) {
  const int blocks = k / 32;
  float total = 0.0f;
  for (int b = 0; b < blocks; ++b) {
    float partial = 0.0f;
    for (int c = b * 32; c < (b + 1) * 32; ++c) {
      partial =
          std::fma(Bf16BitsToFloat(activation[static_cast<size_t>(r) * k + c]),
                   static_cast<float>(
                       DecodeInt4(weights, static_cast<size_t>(row) * k + c)),
                   partial);
    }
    total += partial *
             HalfBitsToFloat(scales[static_cast<size_t>(row) * blocks + b]);
  }
  return total;
}

TEST(Int4BlockGemvTest, MatchesCpuReference) {
  // Every row count, over the input sizes of the 26B model's projections
  // (the expert down projection of 22 blocks runs on one warp) and a short
  // odd case; 44 channels end in a partial tile of 4. 10240 inputs run 44
  // CTAs of sixteen warps, a row each (Qwen 4's hyper-connection down
  // projection's form); 320 inputs into 8200 outputs run 32 rows a CTA in
  // decode, ending in a partial tile (its up projection's form).
  for (const auto [k, kN] : {std::pair<int, int>{64, 44},
                             {704, 44},
                             {2112, 44},
                             {2816, 44},
                             {10240, 44},
                             {320, 8200}}) {
    const std::vector<uint8_t> weights = MakeInt4Weights(kN, k, 1);
    const std::vector<uint16_t> scales = MakeScales(kN, k, 1);
    for (int rows = 1; rows <= kLiteRtNvidiaInt4BlockGemvMaxRows; ++rows) {
      SCOPED_TRACE(::testing::Message() << "K=" << k << " rows=" << rows);
      std::vector<uint16_t> activation(static_cast<size_t>(rows) * k);
      for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < k; ++i) {
          activation[static_cast<size_t>(r) * k + i] = FloatToBf16Bits(
              static_cast<float>((i * 17 + r * 29) % 101 - 50) / 37.0f);
        }
      }
      auto device_activation =
          AllocateCuda(activation.size() * sizeof(uint16_t));
      auto device_weights = AllocateCuda(weights.size());
      auto device_scales = AllocateCuda(scales.size() * sizeof(uint16_t));
      auto device_output =
          AllocateCuda(static_cast<size_t>(rows) * kN * sizeof(uint16_t));
      ASSERT_TRUE(device_activation && device_weights && device_scales &&
                  device_output);
      ASSERT_EQ(cudaMemcpy(device_activation.get(), activation.data(),
                           activation.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(device_weights.get(), weights.data(), weights.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(device_scales.get(), scales.data(),
                     scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
                    device_activation.get(),
                    static_cast<const uint8_t*>(device_weights.get()),
                    device_scales.get(), device_output.get(), rows, k, kN,
                    /*gate=*/0, /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> actual(static_cast<size_t>(rows) * kN);
      ASSERT_EQ(
          cudaMemcpy(actual.data(), device_output.get(),
                     actual.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          cudaSuccess);
      for (int r = 0; r < rows; ++r) {
        for (int row = 0; row < kN; ++row) {
          const float expected =
              Reference(activation, weights, scales, r, row, k);
          const float got =
              Bf16BitsToFloat(actual[static_cast<size_t>(r) * kN + row]);
          EXPECT_NEAR(got, expected, 1e-2f * std::fabs(expected) + 1e-3f)
              << "r=" << r << " row=" << row;
        }
      }
    }
  }
}

// The RMS norm fused in front of the product, plain and gated, over the
// channel tiles of 8 (wide), 4 and 2 (narrow) outputs.
TEST(Int4BlockGemvTest, FusedNormMatchesCpuReference) {
  struct Case {
    int n;
    int k;
    int rows;
    int gate;
  };
  const Case cases[] = {
      {44, 2816, 1, 0},    // 2-channel tiles
      {4224, 2816, 3, 0},  // 4-channel tiles (the gate+up group's width)
      {8200, 2816, 2, 0},  // 8-channel tiles
      {2112, 2816, 1, 1},  // gated, 2-channel tiles
      {4100, 2816, 4, 2},  // gated, 4-channel tiles
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "n=" << c.n << " k=" << c.k << " rows="
                                      << c.rows << " gate=" << c.gate);
    const int channels = c.gate != 0 ? 2 * c.n : c.n;
    const std::vector<uint8_t> weights = MakeInt4Weights(channels, c.k, 7);
    const std::vector<uint16_t> scales = MakeScales(channels, c.k, 7);
    std::vector<uint16_t> activation(static_cast<size_t>(c.rows) * c.k);
    for (int r = 0; r < c.rows; ++r) {
      for (int i = 0; i < c.k; ++i) {
        activation[static_cast<size_t>(r) * c.k + i] = FloatToBf16Bits(
            static_cast<float>((i * 19 + r * 23) % 97 - 48) / 11.0f);
      }
    }
    std::vector<float> norm_scale(c.k);
    for (int i = 0; i < c.k; ++i) norm_scale[i] = 0.8f + 0.001f * (i % 50);
    const float eps = 1e-6f;
    const float multiplier = 0.6f;
    auto d_w = AllocateCuda(weights.size());
    auto d_s = AllocateCuda(scales.size() * 2);
    auto d_a = AllocateCuda(activation.size() * 2);
    auto d_ns = AllocateCuda(norm_scale.size() * 4);
    auto d_o = AllocateCuda(static_cast<size_t>(c.rows) * c.n * 2);
    cudaMemcpy(d_w.get(), weights.data(), weights.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_s.get(), scales.data(), scales.size() * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_a.get(), activation.data(), activation.size() * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_ns.get(), norm_scale.data(), norm_scale.size() * 4,
               cudaMemcpyHostToDevice);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                  d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  static_cast<const float*>(d_ns.get()), eps, multiplier,
                  d_o.get(), c.rows, c.k, c.n, c.gate, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> actual(static_cast<size_t>(c.rows) * c.n);
    ASSERT_EQ(cudaMemcpy(actual.data(), d_o.get(), actual.size() * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int r = 0; r < c.rows; ++r) {
      // The normalized row as the reference sees it.
      double squares = 0.0;
      for (int i = 0; i < c.k; ++i) {
        const double x =
            Bf16BitsToFloat(activation[static_cast<size_t>(r) * c.k + i]);
        squares += x * x;
      }
      const double factor = 1.0 / std::sqrt(squares / c.k + eps) * multiplier;
      std::vector<uint16_t> normed(c.k);
      std::vector<float> normed_f(c.k);
      for (int i = 0; i < c.k; ++i) {
        normed_f[i] = static_cast<float>(
            Bf16BitsToFloat(activation[static_cast<size_t>(r) * c.k + i]) *
            factor * norm_scale[i]);
      }
      // Reference() takes BF16 rows: scale the raw row instead, in FP32
      // terms the kernel's order (x * scale, then the row factor).
      for (int row = 0; row < c.n; ++row) {
        const auto dot = [&](int channel) {
          const int blocks = c.k / 32;
          float total = 0.0f;
          for (int b = 0; b < blocks; ++b) {
            float partial = 0.0f;
            for (int col = b * 32; col < (b + 1) * 32; ++col) {
              partial = std::fma(
                  normed_f[col],
                  static_cast<float>(DecodeInt4(
                      weights, static_cast<size_t>(channel) * c.k + col)),
                  partial);
            }
            total += partial *
                     HalfBitsToFloat(
                         scales[static_cast<size_t>(channel) * blocks + b]);
          }
          return total;
        };
        float expected = dot(row);
        if (c.gate != 0) expected = Gelu(expected, c.gate) * dot(c.n + row);
        const float got =
            Bf16BitsToFloat(actual[static_cast<size_t>(r) * c.n + row]);
        EXPECT_NEAR(got, expected, 1.5e-2f * std::fabs(expected) + 2e-3f)
            << "r=" << r << " row=" << row;
      }
    }
  }
}

TEST(Int4BlockGemvTest, GatedFeedForwardMatchesCpuReference) {
  // Gate rows then up rows; gelu(gate) * up in both GELU forms.
  constexpr int kN = 40;
  constexpr int kK = 2816;
  const std::vector<uint8_t> weights = MakeInt4Weights(2 * kN, kK, 3);
  const std::vector<uint16_t> scales = MakeScales(2 * kN, kK, 3);
  for (const int gate : {1, 2}) {
    for (const int rows : {1, 3, 8}) {
      SCOPED_TRACE(::testing::Message() << "gate=" << gate << " rows=" << rows);
      std::vector<uint16_t> activation(static_cast<size_t>(rows) * kK);
      for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < kK; ++i) {
          activation[static_cast<size_t>(r) * kK + i] = FloatToBf16Bits(
              static_cast<float>((i * 23 + r * 31) % 89 - 44) / 41.0f);
        }
      }
      auto device_activation =
          AllocateCuda(activation.size() * sizeof(uint16_t));
      auto device_weights = AllocateCuda(weights.size());
      auto device_scales = AllocateCuda(scales.size() * sizeof(uint16_t));
      auto device_output =
          AllocateCuda(static_cast<size_t>(rows) * kN * sizeof(uint16_t));
      ASSERT_TRUE(device_activation && device_weights && device_scales &&
                  device_output);
      ASSERT_EQ(cudaMemcpy(device_activation.get(), activation.data(),
                           activation.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(device_weights.get(), weights.data(), weights.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(device_scales.get(), scales.data(),
                     scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
                    device_activation.get(),
                    static_cast<const uint8_t*>(device_weights.get()),
                    device_scales.get(), device_output.get(), rows, kK, kN,
                    gate, /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> actual(static_cast<size_t>(rows) * kN);
      ASSERT_EQ(
          cudaMemcpy(actual.data(), device_output.get(),
                     actual.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          cudaSuccess);
      for (int r = 0; r < rows; ++r) {
        for (int row = 0; row < kN; ++row) {
          const float g = Reference(activation, weights, scales, r, row, kK);
          const float u =
              Reference(activation, weights, scales, r, kN + row, kK);
          const float expected = Gelu(g, gate) * u;
          const float got =
              Bf16BitsToFloat(actual[static_cast<size_t>(r) * kN + row]);
          EXPECT_NEAR(got, expected, 1e-2f * std::fabs(expected) + 1e-3f)
              << "r=" << r << " row=" << row;
        }
      }
    }
  }
}

// Whether BF16 outputs `test` agree with `reference` to their rounding: each
// within two units in the last place of the larger, or of a hundredth of
// the outputs' RMS where they cancel to near zero. Returns the share of
// bit-identical values.
double ExpectBf16Close(const std::vector<uint16_t>& reference,
                       const std::vector<uint16_t>& test) {
  EXPECT_EQ(reference.size(), test.size());
  double squares = 0.0;
  for (const uint16_t value : reference) {
    squares +=
        static_cast<double>(Bf16BitsToFloat(value)) * Bf16BitsToFloat(value);
  }
  const float floor =
      0.01f * static_cast<float>(
                  std::sqrt(squares / std::max<size_t>(1, reference.size())));
  size_t same = 0;
  for (size_t i = 0; i < reference.size() && i < test.size(); ++i) {
    same += reference[i] == test[i] ? 1 : 0;
    const float a = Bf16BitsToFloat(reference[i]);
    const float b = Bf16BitsToFloat(test[i]);
    const float scale = std::max({std::fabs(a), std::fabs(b), floor});
    EXPECT_LE(std::fabs(a - b), scale * (2.0f / 128.0f))
        << "i=" << i << " " << a << " " << b;
  }
  return static_cast<double>(same) / std::max<size_t>(1, reference.size());
}

// A verify step's rows (2 or more) multiply on the tensor cores; a row alone
// takes the FP32 kernel. The products agree to the outputs' rounding (most
// bit for bit), plain, gated and with the norm fused, over the projections'
// input sizes and a partial tile of channels.
TEST(Int4BlockGemvTest, VerifyRowsMatchEachRowAlone) {
  struct Case {
    int n;
    int k;
    int gate;
    bool norm;
  };
  const Case cases[] = {
      {44, 704, 0, false},   {2816, 2112, 0, false}, {2816, 4096, 0, false},
      {1000, 2816, 0, true}, {270, 2816, 1, true},   {136, 2112, 2, false},
  };
  for (const auto& c : cases) {
    for (const int rows : {2, 5, 8}) {
      SCOPED_TRACE(::testing::Message()
                   << "n=" << c.n << " k=" << c.k << " gate=" << c.gate
                   << " norm=" << c.norm << " rows=" << rows);
      const int channels = c.gate != 0 ? 2 * c.n : c.n;
      const std::vector<uint8_t> weights = MakeInt4Weights(channels, c.k, 11);
      const std::vector<uint16_t> scales = MakeScales(channels, c.k, 11);
      std::vector<uint16_t> activation(static_cast<size_t>(rows) * c.k);
      for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = FloatToBf16Bits(
            static_cast<float>(static_cast<int>((i * 37) % 211) - 105) /
            (i % 97 == 0 ? 3.0f : 53.0f));
      }
      std::vector<float> norm_scale(c.k);
      for (int i = 0; i < c.k; ++i) norm_scale[i] = 0.6f + 0.0037f * (i % 89);
      auto d_w = AllocateCuda(weights.size());
      auto d_s = AllocateCuda(scales.size() * 2);
      auto d_a = AllocateCuda(activation.size() * 2);
      auto d_ns = AllocateCuda(norm_scale.size() * 4);
      auto d_rows = AllocateCuda(static_cast<size_t>(rows) * c.n * 2);
      auto d_one = AllocateCuda(static_cast<size_t>(rows) * c.n * 2);
      ASSERT_TRUE(d_w && d_s && d_a && d_ns && d_rows && d_one);
      cudaMemcpy(d_w.get(), weights.data(), weights.size(),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_s.get(), scales.data(), scales.size() * 2,
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_a.get(), activation.data(), activation.size() * 2,
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_ns.get(), norm_scale.data(), norm_scale.size() * 4,
                 cudaMemcpyHostToDevice);
      const float* ns =
          c.norm ? static_cast<const float*>(d_ns.get()) : nullptr;
      ASSERT_EQ(
          LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
              d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(), ns,
              1e-6f, 0.75f, d_rows.get(), rows, c.k, c.n, c.gate, nullptr),
          cudaSuccess);
      for (int r = 0; r < rows; ++r) {
        ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                      static_cast<const uint16_t*>(d_a.get()) +
                          static_cast<size_t>(r) * c.k,
                      static_cast<const uint8_t*>(d_w.get()), d_s.get(), ns,
                      1e-6f, 0.75f,
                      static_cast<uint16_t*>(d_one.get()) +
                          static_cast<size_t>(r) * c.n,
                      1, c.k, c.n, c.gate, nullptr),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> together(static_cast<size_t>(rows) * c.n);
      std::vector<uint16_t> alone(together.size());
      cudaMemcpy(together.data(), d_rows.get(), together.size() * 2,
                 cudaMemcpyDeviceToHost);
      cudaMemcpy(alone.data(), d_one.get(), alone.size() * 2,
                 cudaMemcpyDeviceToHost);
      EXPECT_GE(ExpectBf16Close(alone, together), 0.9);
    }
  }
}

// Slot rows (a batched decode step: each row its own sequence) give every row
// the bits it gets alone, plain, gated and with the fused norm.
TEST(Int4BlockGemvTest, SlotRowsMatchEachRowAloneBitForBit) {
  struct Case {
    int n;
    int k;
    int gate;
    bool norm;
  };
  const Case cases[] = {
      {44, 704, 0, false},  {2816, 2112, 0, false}, {8192, 2816, 0, true},
      {270, 2816, 1, true}, {136, 2112, 2, false},  {4096, 2816, 3, false},
  };
  for (const auto& c : cases) {
    for (int rows = 1; rows <= kLiteRtNvidiaInt4BlockGemvMaxRows; ++rows) {
      SCOPED_TRACE(::testing::Message()
                   << "n=" << c.n << " k=" << c.k << " gate=" << c.gate
                   << " norm=" << c.norm << " rows=" << rows);
      const int channels = c.gate != 0 ? 2 * c.n : c.n;
      const std::vector<uint8_t> weights = MakeInt4Weights(channels, c.k, 23);
      const std::vector<uint16_t> scales = MakeScales(channels, c.k, 23);
      std::vector<uint16_t> activation(static_cast<size_t>(rows) * c.k);
      for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = FloatToBf16Bits(
            static_cast<float>(static_cast<int>((i * 41) % 223) - 111) /
            (i % 89 == 0 ? 3.0f : 47.0f));
      }
      std::vector<float> norm_scale(c.k);
      for (int i = 0; i < c.k; ++i) norm_scale[i] = 0.7f + 0.0031f * (i % 83);
      auto d_w = AllocateCuda(weights.size());
      auto d_s = AllocateCuda(scales.size() * 2);
      auto d_a = AllocateCuda(activation.size() * 2);
      auto d_ns = AllocateCuda(norm_scale.size() * 4);
      auto d_rows = AllocateCuda(static_cast<size_t>(rows) * c.n * 2);
      auto d_one = AllocateCuda(static_cast<size_t>(rows) * c.n * 2);
      ASSERT_TRUE(d_w && d_s && d_a && d_ns && d_rows && d_one);
      cudaMemcpy(d_w.get(), weights.data(), weights.size(),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_s.get(), scales.data(), scales.size() * 2,
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_a.get(), activation.data(), activation.size() * 2,
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_ns.get(), norm_scale.data(), norm_scale.size() * 4,
                 cudaMemcpyHostToDevice);
      const float* ns =
          c.norm ? static_cast<const float*>(d_ns.get()) : nullptr;
      ASSERT_EQ(
          LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
              d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(), ns,
              1e-6f, 0.75f, d_rows.get(), rows, c.k, c.n, c.gate, nullptr),
          cudaSuccess);
      for (int r = 0; r < rows; ++r) {
        // The decode step's own launch: one row.
        ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                      static_cast<const uint16_t*>(d_a.get()) +
                          static_cast<size_t>(r) * c.k,
                      static_cast<const uint8_t*>(d_w.get()), d_s.get(), ns,
                      1e-6f, 0.75f,
                      static_cast<uint16_t*>(d_one.get()) +
                          static_cast<size_t>(r) * c.n,
                      1, c.k, c.n, c.gate, nullptr),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> together(static_cast<size_t>(rows) * c.n);
      std::vector<uint16_t> alone(together.size());
      cudaMemcpy(together.data(), d_rows.get(), together.size() * 2,
                 cudaMemcpyDeviceToHost);
      cudaMemcpy(alone.data(), d_one.get(), alone.size() * 2,
                 cudaMemcpyDeviceToHost);
      EXPECT_EQ(together, alone);
    }
  }
}

// What slot rows cost against one row, the Gemma 4 26B-A4B decode shapes
// (INT4_BLOCK_GEMV_TIMING=1).
TEST(Int4BlockGemvTest, TimesSlotRows) {
  if (std::getenv("INT4_BLOCK_GEMV_TIMING") == nullptr) {
    GTEST_SKIP() << "Set INT4_BLOCK_GEMV_TIMING=1.";
  }
  struct Shape {
    const char* name;
    int n;
    int k;
    int gate;
  };
  const Shape shapes[] = {
      {"qkv [8192 x 2816]", 8192, 2816, 0},
      {"o [2816 x 4096]", 2816, 4096, 0},
      {"gate+up [2112 x 2816], gated", 2112, 2816, 1},
      {"down [2816 x 2112]", 2816, 2112, 0},
      {"head [262144 x 2816]", 262144, 2816, 0},
  };
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  for (const auto& sh : shapes) {
    const int channels = sh.gate != 0 ? 2 * sh.n : sh.n;
    std::vector<uint8_t> weights(static_cast<size_t>(channels) * sh.k / 2,
                                 0x5a);
    std::vector<uint16_t> scales(static_cast<size_t>(channels) * (sh.k / 32),
                                 FloatToHalfBits(0.01f));
    std::vector<uint16_t> activation(8 * static_cast<size_t>(sh.k),
                                     FloatToBf16Bits(0.5f));
    auto d_w = AllocateCuda(weights.size());
    auto d_s = AllocateCuda(scales.size() * 2);
    auto d_a = AllocateCuda(activation.size() * 2);
    auto d_o = AllocateCuda(8 * static_cast<size_t>(sh.n) * 2);
    cudaMemcpy(d_w.get(), weights.data(), weights.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_s.get(), scales.data(), scales.size() * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_a.get(), activation.data(), activation.size() * 2,
               cudaMemcpyHostToDevice);
    for (int rows = 1; rows <= 4; ++rows) {
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
            d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
            nullptr, 0.0f, 1.0f, d_o.get(), rows, sh.k, sh.n, sh.gate, nullptr);
      };
      for (int i = 0; i < 200; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(start);
      constexpr int kIterations = 50;
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      std::printf("%-30s slot rows %d %8.1f us\n", sh.name, rows,
                  ms * 1000.0f / kIterations);
    }
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

// The experts' weights in the model's interleaved layout: row o of expert e
// is row o * experts + e.
struct MoeCase {
  int rows;
  int top_k;
  int experts;
  int model_dim;
  int hidden_dim;
  int gate;
  // 0: distinct experts per row, some experts never routed, some popular.
  // 1: every row to the first top_k experts (whole tiles of a few experts,
  // the others without rows). 2: every expert the same number of rows.
  int routing = 0;
  // The launch is told the experts are in host memory
  // (LiteRtNvidiaMoeArena::host_memory): prefill's grouped GEMMs then take
  // whole tiles through the dense GEMM's kernel.
  int host_memory = 0;
  float gate_softcap = 0.0f;
  float up_softcap = 0.0f;
  float activation_scale = 1.0f;
};

// The launch with each token's row scaled once (`unique_rows`,
// LiteRtNvidiaMoeShape's) or with the rows gathered ahead of the experts'
// GEMMs, in a workspace of the size its shape asks for, with bytes after it
// that the launch must leave as they are. `output`, if given, takes the
// launch's output bits, which are then not checked against the host's
// reference (minutes for a prefill chunk of a model's size).
void RunMoeCase(const MoeCase& c, bool unique_rows = false,
                std::vector<uint16_t>* output = nullptr) {
  SCOPED_TRACE(::testing::Message()
               << "rows=" << c.rows << " top_k=" << c.top_k
               << " experts=" << c.experts << " model_dim=" << c.model_dim
               << " hidden_dim=" << c.hidden_dim << " gate=" << c.gate
               << " routing=" << c.routing << " host_memory=" << c.host_memory
               << " unique_rows=" << unique_rows << " gate_softcap="
               << c.gate_softcap << " up_softcap=" << c.up_softcap);
  const LiteRtNvidiaMoeShape shape = {
      c.rows,       c.top_k, c.experts,           c.model_dim,
      c.hidden_dim, c.gate,  unique_rows ? 1 : 0, c.gate_softcap,
      c.up_softcap};
  ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));
  const int gate_rows = c.hidden_dim * c.experts;
  const int down_rows = c.model_dim * c.experts;
  const std::vector<uint8_t> gate_w =
      MakeInt4Weights(gate_rows, c.model_dim, 5);
  const std::vector<uint8_t> up_w = MakeInt4Weights(gate_rows, c.model_dim, 9);
  const std::vector<uint8_t> down_w =
      MakeInt4Weights(down_rows, c.hidden_dim, 13);
  const std::vector<uint16_t> gate_s = MakeScales(gate_rows, c.model_dim, 5);
  const std::vector<uint16_t> up_s = MakeScales(gate_rows, c.model_dim, 9);
  const std::vector<uint16_t> down_s = MakeScales(down_rows, c.hidden_dim, 13);
  std::vector<uint16_t> activation(static_cast<size_t>(c.rows) * c.model_dim);
  for (int r = 0; r < c.rows; ++r) {
    for (int i = 0; i < c.model_dim; ++i) {
      activation[static_cast<size_t>(r) * c.model_dim + i] = FloatToBf16Bits(
          c.activation_scale * static_cast<float>((i * 13 + r * 7) % 97 - 48) /
          29.0f);
    }
  }
  std::vector<int32_t> indices(static_cast<size_t>(c.rows) * c.top_k);
  std::vector<float> weights(indices.size());
  for (int r = 0; r < c.rows; ++r) {
    for (int j = 0; j < c.top_k; ++j) {
      indices[static_cast<size_t>(r) * c.top_k + j] =
          c.routing == 1 ? j
          : c.routing == 2
              ? (r * c.top_k + j) % c.experts
              : (r % 3 == 0 ? j : (r * 5 + j * 3 + r / 7)) % c.experts;
      weights[static_cast<size_t>(r) * c.top_k + j] =
          0.05f + 0.1f * static_cast<float>((r + 2 * j) % 7);
    }
  }
  std::vector<float> expert_scale(c.experts);
  for (int e = 0; e < c.experts; ++e) {
    expert_scale[e] = 0.98f + 0.0005f * static_cast<float>(e % 50);
  }
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };
  auto d_gate = upload(gate_w.data(), gate_w.size());
  auto d_up = upload(up_w.data(), up_w.size());
  auto d_down = upload(down_w.data(), down_w.size());
  auto d_gate_s = upload(gate_s.data(), gate_s.size() * 2);
  auto d_up_s = upload(up_s.data(), up_s.size() * 2);
  auto d_down_s = upload(down_s.data(), down_s.size() * 2);
  auto d_act = upload(activation.data(), activation.size() * 2);
  auto d_idx = upload(indices.data(), indices.size() * 4);
  auto d_w = upload(weights.data(), weights.size() * 4);
  auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
  const size_t workspace_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  constexpr size_t kGuard = 4096;
  auto d_ws = AllocateCuda(workspace_bytes + kGuard);
  ASSERT_EQ(cudaMemset(static_cast<char*>(d_ws.get()) + workspace_bytes, 0xa5,
                       kGuard),
            cudaSuccess);
  auto d_out = AllocateCuda(static_cast<size_t>(c.rows) * c.model_dim * 2);
  LiteRtNvidiaMoeArena arena = {static_cast<const uint8_t*>(d_gate.get()),
                                static_cast<const uint8_t*>(d_up.get()),
                                static_cast<const uint8_t*>(d_down.get()),
                                d_gate_s.get(),
                                d_up_s.get(),
                                d_down_s.get()};
  arena.host_memory = c.host_memory;
  ASSERT_EQ(
      LiteRtNvidiaLaunchMoeInt4Block(
          &shape, &arena, d_act.get(), static_cast<const int32_t*>(d_idx.get()),
          static_cast<const float*>(d_w.get()),
          static_cast<const float*>(d_es.get()), d_ws.get(), d_out.get(),
          /*stream=*/nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  {
    std::vector<uint8_t> guard(kGuard);
    ASSERT_EQ(cudaMemcpy(guard.data(),
                         static_cast<const char*>(d_ws.get()) + workspace_bytes,
                         kGuard, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
              static_cast<std::ptrdiff_t>(kGuard))
        << "the launch wrote past its workspace";
  }
  std::vector<uint16_t> actual(static_cast<size_t>(c.rows) * c.model_dim);
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out.get(), actual.size() * 2,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  if (output != nullptr) {
    *output = actual;
    return;
  }
  // Reference: expert e's row o of a projection is row o * experts + e.
  const auto dot = [&](const std::vector<uint8_t>& w,
                       const std::vector<uint16_t>& sc, int row, int k,
                       const std::vector<float>& x, double* abs_out) {
    const int blocks = k / 32;
    float total = 0.0f;
    double abs_total = 0.0;
    for (int b = 0; b < blocks; ++b) {
      float partial = 0.0f;
      double abs_partial = 0.0;
      for (int col = b * 32; col < (b + 1) * 32; ++col) {
        const float term_weight = static_cast<float>(
            DecodeInt4(w, static_cast<size_t>(row) * k + col));
        partial = std::fma(x[col], term_weight, partial);
        if (abs_out != nullptr) {
          abs_partial += std::fabs(static_cast<double>(x[col]) * term_weight);
        }
      }
      const float scale =
          HalfBitsToFloat(sc[static_cast<size_t>(row) * blocks + b]);
      total += partial * scale;
      if (abs_out != nullptr) {
        abs_total += abs_partial * std::fabs(static_cast<double>(scale));
      }
    }
    if (abs_out != nullptr) *abs_out = abs_total;
    return total;
  };
  const bool is_prefill = c.rows > kLiteRtNvidiaInt4BlockGemvMaxRows;
  std::vector<float> x(c.model_dim);
  std::vector<float> hidden(c.hidden_dim);
  for (int r = 0; r < c.rows; ++r) {
    for (int i = 0; i < c.model_dim; ++i) {
      x[i] =
          Bf16BitsToFloat(activation[static_cast<size_t>(r) * c.model_dim + i]);
    }
    std::vector<float> expected(c.model_dim, 0.0f);
    std::vector<double> expected_abs(c.model_dim, 0.0);
    std::vector<double> down_abs(c.model_dim, 0.0);
    for (int j = 0; j < c.top_k; ++j) {
      const int e = indices[static_cast<size_t>(r) * c.top_k + j];
      const float weight =
          weights[static_cast<size_t>(r) * c.top_k + j] * expert_scale[e];
      for (int o = 0; o < c.hidden_dim; ++o) {
        const int row = o * c.experts + e;
        hidden[o] =
            ActivateGateUp(dot(gate_w, gate_s, row, c.model_dim, x, nullptr),
                           dot(up_w, up_s, row, c.model_dim, x, nullptr),
                           c.gate, c.gate_softcap, c.up_softcap);
      }
      for (int o = 0; o < c.model_dim; ++o) {
        double down_abs_term = 0.0;
        const float delta =
            weight * dot(down_w, down_s, o * c.experts + e, c.hidden_dim,
                         hidden, is_prefill ? &down_abs_term : nullptr);
        expected[o] += delta;
        expected_abs[o] += std::fabs(static_cast<double>(delta));
        if (is_prefill) {
          down_abs[o] += std::fabs(static_cast<double>(weight)) * down_abs_term;
        }
      }
    }
    double error = 0.0;
    double abs_norm = 0.0;
    double down_abs_norm = 0.0;
    for (int o = 0; o < c.model_dim; ++o) {
      const float got =
          Bf16BitsToFloat(actual[static_cast<size_t>(r) * c.model_dim + o]);
      ASSERT_TRUE(std::isfinite(got)) << "r=" << r << " o=" << o;
      error += static_cast<double>(got - expected[o]) * (got - expected[o]);
      abs_norm += expected_abs[o] * expected_abs[o];
      down_abs_norm += down_abs[o] * down_abs[o];
    }
    // Decode: BF16 output rounding (2^-9 relative) plus FP32 ordering.
    // Prefill: the tensor-core path also rounds the gated hidden rows to
    // BF16 and sums the down projection in FP16 over 128-dim slices, so
    // opposing contributions inside dot(down) or across experts must use
    // pre-cancellation magnitudes rather than the cancelled sum alone.
    const double tolerance = is_prefill ? 1.5e-2 : 4e-3;
    const double bound = (is_prefill ? std::max(tolerance * std::sqrt(abs_norm),
                                                5e-3 * std::sqrt(down_abs_norm))
                                     : tolerance * std::sqrt(abs_norm)) +
                         1e-4;
    EXPECT_LE(std::sqrt(error), bound)
        << "r=" << r << " relative "
        << std::sqrt(error / std::max(abs_norm, 1e-30)) << " down_relative "
        << std::sqrt(error / std::max(down_abs_norm, 1e-30));
  }
}

TEST(Int4BlockGemvTest, MoeDecodeMatchesCpuReference) {
  // One row and a verify step's few rows: one GEMV per routed expert.
  RunMoeCase({1, 8, 16, 256, 64, 1});
  RunMoeCase({3, 4, 12, 2816, 704, 1});
  RunMoeCase({8, 2, 5, 128, 96, 2});
  // SiLU experts (Qwen's).
  RunMoeCase({1, 8, 16, 256, 64, 3});
  RunMoeCase({4, 8, 64, 512, 128, 3});
}

TEST(Int4BlockGemvTest, MoePrefillMatchesCpuReference) {
  // Many rows grouped by expert into GEMM tiles, including experts no row
  // routes to, experts with several tiles and partial last tiles; the rows
  // gathered ahead of the GEMM, and each token's row scaled once (the large
  // chunk's reference takes minutes: it is held to the first by
  // MoePrefillUniqueRowsMatchRowsGatheredAhead).
  RunMoeCase({40, 3, 7, 256, 64, 1});
  RunMoeCase({256, 8, 16, 704, 128, 2});
  RunMoeCase({130, 8, 128, 2816, 704, 1});
  RunMoeCase({1024, 8, 128, 2816, 704, 1});
  RunMoeCase({256, 8, 64, 512, 128, 3});
  RunMoeCase({40, 3, 7, 256, 64, 1}, /*unique_rows=*/true);
  RunMoeCase({256, 8, 16, 704, 128, 2}, /*unique_rows=*/true);
  RunMoeCase({130, 8, 128, 2816, 704, 1}, /*unique_rows=*/true);
  RunMoeCase({256, 8, 64, 512, 128, 3}, /*unique_rows=*/true);
  // The kernel of experts in host memory.
  RunMoeCase({130, 8, 16, 704, 128, 2, 0, 1});
  RunMoeCase({130, 8, 16, 704, 128, 2, 0, 1}, /*unique_rows=*/true);
}

TEST(Int4BlockGemvTest, MoeSoftcapSiluMatchesCpuReference) {
  // Large activation_scale drives gate and up projections well beyond 4.0 and
  // 25.0 so both softcaps saturate and sigmoid(uncapped_gate) is
  // distinguishable from silu(cap(gate)). Decode (single row + verify rows),
  // prefill device, and prefill host-spill.
  const MoeCase ref_cases[] = {
      {1, 8, 16, 256, 64, 3, 0, 0, 4.0f, 25.0f, 10.0f},
      {4, 8, 16, 256, 64, 3, 0, 0, 4.0f, 25.0f, 10.0f},
      {1, 8, 16, 256, 64, 3, 0, 0, 4.0f, 0.0f, 10.0f},
      {1, 8, 16, 256, 64, 3, 0, 0, 0.0f, 25.0f, 10.0f},
      {1, 8, 16, 256, 64, 3, 0, 0, 0.0f, 0.0f, 10.0f},
      {32, 4, 16, 256, 64, 3, 0, 0, 4.0f, 25.0f, 10.0f},
      {32, 4, 16, 256, 64, 3, 0, 1, 4.0f, 25.0f, 10.0f},
      {32, 4, 16, 256, 64, 3, 0, 0, 4.0f, 0.0f, 10.0f},
      {32, 4, 16, 256, 64, 3, 0, 1, 0.0f, 25.0f, 10.0f},
      {32, 4, 16, 256, 64, 3, 0, 0, 0.0f, 0.0f, 10.0f},
      {32, 4, 16, 256, 64, 3, 0, 1, 0.0f, 0.0f, 10.0f},
  };
  for (const MoeCase& c : ref_cases) {
    RunMoeCase(c, /*unique_rows=*/false);
    if (c.rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
      RunMoeCase(c, /*unique_rows=*/true);
    }
  }
  // Prefill bit-exact parity across device vs host-spill and unique_rows modes,
  // and confirmation that softcaps materially alter the output vs uncapped.
  const MoeCase capped = {40, 8, 16, 256, 64, 3, 0, 0, 4.0f, 25.0f, 10.0f};
  MoeCase capped_host = capped;
  capped_host.host_memory = 1;
  MoeCase uncapped = capped;
  uncapped.gate_softcap = 0.0f;
  uncapped.up_softcap = 0.0f;
  std::vector<uint16_t> dev_ahead, dev_unique, host_ahead, host_unique,
      dev_uncapped;
  RunMoeCase(capped, /*unique_rows=*/false, &dev_ahead);
  RunMoeCase(capped, /*unique_rows=*/true, &dev_unique);
  RunMoeCase(capped_host, /*unique_rows=*/false, &host_ahead);
  RunMoeCase(capped_host, /*unique_rows=*/true, &host_unique);
  RunMoeCase(uncapped, /*unique_rows=*/false, &dev_uncapped);
  EXPECT_EQ(dev_unique, dev_ahead);
  EXPECT_EQ(host_ahead, dev_ahead);
  EXPECT_EQ(host_unique, dev_ahead);
  EXPECT_NE(dev_ahead, dev_uncapped);
}

TEST(Int4BlockGemvTest, MoePrefillUniqueRowsMatchRowsGatheredAhead) {
  // Prefill with each token's row scaled once, the grouped GEMMs gathering
  // their rows and what they compute held per routed pair, against the rows
  // gathered and scaled ahead of the GEMMs, once per routed expert, and held
  // padded to the experts' tiles: the same output bit for bit
  // (MoePrefillMatchesCpuReference holds both to the host's reference), over
  // the kernel of experts in device memory and the one of experts in host
  // memory, which give each other's bits too. The experts of two models (128
  // of 704 over 2816 dims, GELU; 256
  // of 512 over 2048 dims, SiLU) and small ones; tokens that do not fill a
  // tile of 128 and that do; routings with experts of many tiles, of a few
  // rows and of none.
  const MoeCase cases[] = {
      {9, 8, 128, 2816, 704, 1},       {64, 8, 128, 2816, 704, 1},
      {1000, 8, 128, 2816, 704, 1},    {1024, 8, 128, 2816, 704, 1},
      {1024, 8, 128, 2816, 704, 1, 1}, {1024, 8, 128, 2816, 704, 1, 2},
      {9, 8, 256, 2048, 512, 3},       {64, 8, 256, 2048, 512, 3, 2},
      {1000, 8, 256, 2048, 512, 3, 1}, {1024, 8, 256, 2048, 512, 3},
      {1024, 8, 256, 2048, 512, 3, 2}, {40, 3, 7, 256, 64, 1},
      {130, 8, 16, 704, 128, 2, 1},
  };
  for (const MoeCase& c : cases) {
    std::vector<uint16_t> unique_rows;
    std::vector<uint16_t> gathered_ahead;
    RunMoeCase(c, /*unique_rows=*/true, &unique_rows);
    if (::testing::Test::HasFatalFailure()) return;
    RunMoeCase(c, /*unique_rows=*/false, &gathered_ahead);
    if (::testing::Test::HasFatalFailure()) return;
    ASSERT_EQ(unique_rows.size(), static_cast<size_t>(c.rows) * c.model_dim);
    EXPECT_EQ(unique_rows, gathered_ahead)
        << "rows=" << c.rows << " experts=" << c.experts
        << " routing=" << c.routing;
    MoeCase host = c;
    host.host_memory = 1;
    std::vector<uint16_t> host_unique_rows;
    std::vector<uint16_t> host_gathered_ahead;
    RunMoeCase(host, /*unique_rows=*/true, &host_unique_rows);
    if (::testing::Test::HasFatalFailure()) return;
    RunMoeCase(host, /*unique_rows=*/false, &host_gathered_ahead);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(host_unique_rows, host_gathered_ahead)
        << "host memory, rows=" << c.rows << " experts=" << c.experts
        << " routing=" << c.routing;
    EXPECT_EQ(host_gathered_ahead, gathered_ahead)
        << "host memory against device memory, rows=" << c.rows
        << " experts=" << c.experts << " routing=" << c.routing;
  }
}

TEST(Int4BlockGemvTest, MoePrefillUniqueRowsTakeLessWorkspace) {
  // With each token's row scaled once the workspace holds the tokens and the
  // routed pairs, not the rows padded to the experts' tiles: for a chunk of
  // 1,024 tokens over 128 experts of 704 (24,576 padded rows of 2816 and
  // twice of 704, against 1,024 and 8,192 of 2816 and twice 8,192 of 704)
  // and over 256 experts of 512 (40,960 padded rows), with and without a
  // layer block's dense feed-forward. A few rows (decode) take the same.
  struct Sizes {
    LiteRtNvidiaMoeShape shape;
    int dense_hidden;
    size_t saved;  // at least
  };
  const Sizes sizes[] = {
      {{1024, 8, 128, 2816, 704, 1}, 2112, size_t{130} << 20},
      {{1024, 8, 256, 2048, 512, 3}, 2048, size_t{190} << 20},
      {{1000, 8, 128, 2816, 704, 1}, 0, size_t{125} << 20},
  };
  for (const Sizes& s : sizes) {
    LiteRtNvidiaMoeShape unique = s.shape;
    unique.unique_rows = 1;
    const size_t ahead_bytes = LiteRtNvidiaMoeWorkspaceBytes(&s.shape);
    const size_t unique_bytes = LiteRtNvidiaMoeWorkspaceBytes(&unique);
    ASSERT_GT(unique_bytes, 0u);
    EXPECT_GE(ahead_bytes, unique_bytes + s.saved)
        << ahead_bytes << " against " << unique_bytes;
    // The tokens in tiles and the pairs' three buffers, at least.
    const size_t pairs = static_cast<size_t>(s.shape.rows) * s.shape.top_k;
    EXPECT_GE(unique_bytes,
              pairs * (s.shape.model_dim + 2 * s.shape.hidden_dim) * 2);
    if (s.dense_hidden == 0) continue;
    const size_t ahead_block =
        LiteRtNvidiaMoeBlockWorkspaceBytes(&s.shape, s.dense_hidden, 1);
    const size_t unique_block =
        LiteRtNvidiaMoeBlockWorkspaceBytes(&unique, s.dense_hidden, 1);
    ASSERT_GT(unique_block, unique_bytes);
    EXPECT_EQ(ahead_block - unique_block, ahead_bytes - unique_bytes);
  }
  LiteRtNvidiaMoeShape decode = {4, 8, 128, 2816, 704, 1};
  const size_t decode_bytes = LiteRtNvidiaMoeWorkspaceBytes(&decode);
  decode.unique_rows = 1;
  EXPECT_EQ(LiteRtNvidiaMoeWorkspaceBytes(&decode), decode_bytes);
}

// The fused block (router norm, router GEMV, softmax, top-k, renormalized
// weights, expert norm) against the plain launch fed the CPU's routing.
TEST(Int4BlockGemvTest, MoeFusedRoutingMatchesPlainLaunch) {
  const LiteRtNvidiaMoeShape shape = {5, 8, 128, 2816, 704, 1};
  const int experts = shape.experts, dim = shape.model_dim,
            hidden = shape.hidden_dim;
  const std::vector<uint8_t> gate_w = MakeInt4Weights(hidden * experts, dim, 5);
  const std::vector<uint8_t> up_w = MakeInt4Weights(hidden * experts, dim, 9);
  const std::vector<uint8_t> down_w =
      MakeInt4Weights(dim * experts, hidden, 13);
  const std::vector<uint16_t> gate_s = MakeScales(hidden * experts, dim, 5);
  const std::vector<uint16_t> up_s = MakeScales(hidden * experts, dim, 9);
  const std::vector<uint16_t> down_s = MakeScales(dim * experts, hidden, 13);
  const std::vector<uint8_t> router_w = MakeInt4Weights(experts, dim, 21);
  const std::vector<uint16_t> router_s = MakeScales(experts, dim, 21);
  std::vector<uint16_t> x(static_cast<size_t>(shape.rows) * dim);
  for (int r = 0; r < shape.rows; ++r) {
    for (int i = 0; i < dim; ++i) {
      x[static_cast<size_t>(r) * dim + i] = FloatToBf16Bits(
          static_cast<float>((i * 31 + r * 17) % 103 - 51) / 7.0f);
    }
  }
  std::vector<float> router_norm(dim), expert_norm(dim), expert_scale(experts);
  for (int i = 0; i < dim; ++i) {
    router_norm[i] = 0.7f + 0.0005f * (i % 61);
    expert_norm[i] = 1.1f - 0.0004f * (i % 53);
  }
  for (int e = 0; e < experts; ++e) expert_scale[e] = 0.98f + 0.0003f * e;
  const float eps = 1e-6f, multiplier = 0.6f;
  // The CPU's routing: norm, logits, softmax, top-8, renormalize. The
  // device's logits are BF16 (the GEMV's output), so near-ties may pick
  // another expert: the probabilities are kept to judge those.
  std::vector<int32_t> indices(static_cast<size_t>(shape.rows) * shape.top_k);
  std::vector<float> weights(indices.size());
  std::vector<std::vector<double>> probabilities(shape.rows);
  std::vector<uint16_t> normed(x.size());
  for (int r = 0; r < shape.rows; ++r) {
    double squares = 0.0;
    for (int i = 0; i < dim; ++i) {
      const double v = Bf16BitsToFloat(x[static_cast<size_t>(r) * dim + i]);
      squares += v * v;
    }
    const double inv = 1.0 / std::sqrt(squares / dim + eps);
    std::vector<float> xr(dim);
    for (int i = 0; i < dim; ++i) {
      const float v = Bf16BitsToFloat(x[static_cast<size_t>(r) * dim + i]);
      xr[i] = static_cast<float>(v * inv * multiplier * router_norm[i]);
      normed[static_cast<size_t>(r) * dim + i] =
          FloatToBf16Bits(static_cast<float>(v * inv * expert_norm[i]));
    }
    std::vector<double> logits(experts);
    for (int e = 0; e < experts; ++e) {
      double total = 0.0;
      for (int b = 0; b < dim / 32; ++b) {
        double partial = 0.0;
        for (int c = b * 32; c < (b + 1) * 32; ++c) {
          partial +=
              xr[c] * DecodeInt4(router_w, static_cast<size_t>(e) * dim + c);
        }
        total +=
            partial *
            HalfBitsToFloat(router_s[static_cast<size_t>(e) * (dim / 32) + b]);
      }
      logits[e] = total;
    }
    const double largest = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    std::vector<double> prob(experts);
    for (int e = 0; e < experts; ++e) {
      prob[e] = std::exp(logits[e] - largest);
      sum += prob[e];
    }
    for (int e = 0; e < experts; ++e) prob[e] /= sum;
    probabilities[r] = prob;
    double chosen = 0.0;
    for (int j = 0; j < shape.top_k; ++j) {
      int best = 0;
      for (int e = 1; e < experts; ++e) {
        if (prob[e] > prob[best]) best = e;
      }
      indices[static_cast<size_t>(r) * shape.top_k + j] = best;
      weights[static_cast<size_t>(r) * shape.top_k + j] =
          static_cast<float>(prob[best]);
      chosen += prob[best];
      prob[best] = -1.0;
    }
    for (int j = 0; j < shape.top_k; ++j) {
      weights[static_cast<size_t>(r) * shape.top_k + j] /=
          static_cast<float>(chosen);
    }
  }
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice);
    return device;
  };
  auto d_gate = upload(gate_w.data(), gate_w.size());
  auto d_up = upload(up_w.data(), up_w.size());
  auto d_down = upload(down_w.data(), down_w.size());
  auto d_gate_s = upload(gate_s.data(), gate_s.size() * 2);
  auto d_up_s = upload(up_s.data(), up_s.size() * 2);
  auto d_down_s = upload(down_s.data(), down_s.size() * 2);
  auto d_router = upload(router_w.data(), router_w.size());
  auto d_router_s = upload(router_s.data(), router_s.size() * 2);
  auto d_x = upload(x.data(), x.size() * 2);
  auto d_normed = upload(normed.data(), normed.size() * 2);
  auto d_idx = upload(indices.data(), indices.size() * 4);
  auto d_w = upload(weights.data(), weights.size() * 4);
  auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
  auto d_rn = upload(router_norm.data(), router_norm.size() * 4);
  auto d_en = upload(expert_norm.data(), expert_norm.size() * 4);
  const size_t workspace_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
  auto d_ws = AllocateCuda(workspace_bytes);
  const size_t out_bytes = static_cast<size_t>(shape.rows) * dim * 2;
  auto d_out_fused = AllocateCuda(out_bytes);
  auto d_out_plain = AllocateCuda(out_bytes);
  const LiteRtNvidiaMoeArena arena = {
      static_cast<const uint8_t*>(d_gate.get()),
      static_cast<const uint8_t*>(d_up.get()),
      static_cast<const uint8_t*>(d_down.get()),
      d_gate_s.get(),
      d_up_s.get(),
      d_down_s.get(),
      static_cast<const uint8_t*>(d_router.get()),
      d_router_s.get()};
  ASSERT_EQ(
      LiteRtNvidiaLaunchMoeInt4BlockFused(
          &shape, &arena, d_x.get(), static_cast<const float*>(d_es.get()),
          static_cast<const float*>(d_rn.get()), multiplier,
          static_cast<const float*>(d_en.get()), eps, /*renormalize=*/1,
          d_ws.get(), d_out_fused.get(), nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  // The routing the fused launch chose sits at the front of its workspace.
  std::vector<int32_t> got_indices(indices.size());
  std::vector<float> got_weights(weights.size());
  ASSERT_EQ(cudaMemcpy(got_indices.data(), d_ws.get(), got_indices.size() * 4,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(got_weights.data(),
                       static_cast<const char*>(d_ws.get()) +
                           ((got_indices.size() * 4 + 255) / 256) * 256,
                       got_weights.size() * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);
  // The device's set of experts carries (nearly) the probability mass of
  // the CPU's, and its weights are those experts' probabilities
  // renormalized.
  for (int r = 0; r < shape.rows; ++r) {
    double expected_mass = 0.0, got_mass = 0.0;
    for (int j = 0; j < shape.top_k; ++j) {
      const size_t pair = static_cast<size_t>(r) * shape.top_k + j;
      ASSERT_GE(got_indices[pair], 0);
      ASSERT_LT(got_indices[pair], experts);
      expected_mass += probabilities[r][indices[pair]];
      got_mass += probabilities[r][got_indices[pair]];
    }
    EXPECT_GE(got_mass, expected_mass * (1.0 - 2e-3)) << "row " << r;
    for (int j = 0; j < shape.top_k; ++j) {
      const size_t pair = static_cast<size_t>(r) * shape.top_k + j;
      EXPECT_NEAR(got_weights[pair],
                  probabilities[r][got_indices[pair]] / got_mass, 3e-3f)
          << "row " << r << " slot " << j;
    }
  }
  // The plain launch over the device's own routing and host-normalized rows.
  ASSERT_EQ(cudaMemcpy(d_idx.get(), got_indices.data(), got_indices.size() * 4,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_w.get(), got_weights.data(), got_weights.size() * 4,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(
      LiteRtNvidiaLaunchMoeInt4Block(&shape, &arena, d_normed.get(),
                                     static_cast<const int32_t*>(d_idx.get()),
                                     static_cast<const float*>(d_w.get()),
                                     static_cast<const float*>(d_es.get()),
                                     d_ws.get(), d_out_plain.get(), nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> fused(out_bytes / 2), plain(out_bytes / 2);
  ASSERT_EQ(cudaMemcpy(fused.data(), d_out_fused.get(), out_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(plain.data(), d_out_plain.get(), out_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  double error = 0.0, norm = 0.0;
  for (size_t i = 0; i < fused.size(); ++i) {
    const double a = Bf16BitsToFloat(fused[i]), b = Bf16BitsToFloat(plain[i]);
    error += (a - b) * (a - b);
    norm += b * b;
  }
  // The plain launch saw the normalized rows rounded to BF16.
  EXPECT_LE(std::sqrt(error), 1e-2 * std::sqrt(norm) + 1e-6)
      << "relative " << std::sqrt(error / norm);
}

TEST(Int4BlockGemvTest, MoeRejectsInvalidShapes) {
  const auto supports = [](LiteRtNvidiaMoeShape shape) {
    return LiteRtNvidiaMoeSupports(&shape);
  };
  EXPECT_TRUE(supports({1024, 8, 128, 2816, 704, 1}));
  EXPECT_FALSE(supports({0, 8, 128, 2816, 704, 1}));
  EXPECT_FALSE(supports({1, 0, 128, 2816, 704, 1}));
  EXPECT_FALSE(supports({1, 8, 128, 2800, 704, 1}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 700, 1}));
  // Prefill needs the GEMM's input sizes (multiples of 64); decode does not.
  EXPECT_TRUE(supports({4, 8, 16, 256, 96, 1}));
  EXPECT_FALSE(supports({64, 8, 16, 256, 96, 1}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 0}));
  EXPECT_TRUE(supports({1, 8, 128, 2816, 704, 3}));
  EXPECT_TRUE(supports({1, 8, 128, 2816, 704, 3, 0, 4.0f, 25.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 1, 0, 4.0f, 0.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 2, 0, 0.0f, 25.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 3, 0, -1.0f, 0.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 3, 0, 0.0f, -1.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 3, 0,
                         std::numeric_limits<float>::quiet_NaN(), 0.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 3, 0, 0.0f,
                         std::numeric_limits<float>::infinity()}));
  EXPECT_FALSE(supports({1, 8, 128, 2816, 704, 4}));
  EXPECT_FALSE(supports({1, 8, 2048, 2816, 704, 1}));
  EXPECT_FALSE(LiteRtNvidiaMoeSupports(nullptr));
  EXPECT_EQ(LiteRtNvidiaMoeWorkspaceBytes(nullptr), 0u);
}

// Times the decode launches at Gemma 4 26B-A4B's shapes (not a correctness
// test): INT4_BLOCK_GEMV_TIMING=1 prints microseconds and GB/s per launch.
TEST(Int4BlockGemvTest, TimesDecodeShapes) {
  if (std::getenv("INT4_BLOCK_GEMV_TIMING") == nullptr) {
    GTEST_SKIP() << "Set INT4_BLOCK_GEMV_TIMING=1.";
  }
  struct Shape {
    const char* name;
    int rows;
    int n;
    int k;
    int gate;
  };
  // The head (415 MB) streams from DRAM; the per-layer shapes fit the L2
  // when launched back to back, so their rates are L2 rates. Shapes of
  // 92 MB and more measure DRAM; the first entry warms the clocks.
  const Shape shapes[] = {
      {"warm-up [65536 x 2816]", 1, 65536, 2816, 0},
      {"qkv [8192 x 2816]", 1, 8192, 2816, 0},
      {"o [2816 x 4096]", 1, 2816, 4096, 0},
      {"gate+up group [4224 x 2816]", 1, 4224, 2816, 0},
      {"down [2816 x 2112]", 1, 2816, 2112, 0},
      {"router [128 x 2816]", 1, 128, 2816, 0},
      {"DRAM [65536 x 2816] 92 MB", 1, 65536, 2816, 0},
      {"head [262144 x 2816]", 1, 262144, 2816, 0},
      {"qkv, 4 rows", 4, 8192, 2816, 0},
      {"head, 4 rows", 4, 262144, 2816, 0},
      // A verify step's five rows (four drafts and the token before them).
      {"qkv, 5 rows", 5, 8192, 2816, 0},
      {"o, 5 rows", 5, 2816, 4096, 0},
      {"gate+up, 5 rows", 5, 4224, 2816, 0},
      {"down, 5 rows", 5, 2816, 2112, 0},
      {"head, 5 rows", 5, 262144, 2816, 0},
      // Qwen 4 at its widths (hidden 2560, hc 4, low rank 320): a
      // hyper-connection mix's two projections, a PLE layer's key and value,
      // a Gated DeltaNet layer's in and out projections.
      {"Qwen 4 HC down [320 x 10240]", 1, 320, 10240, 0},
      {"Qwen 4 HC up [10240 x 320]", 1, 10240, 320, 0},
      {"Qwen 4 PLE key [10240 x 2560]", 1, 10240, 2560, 0},
      {"Qwen 4 PLE value [2560 x 2560]", 1, 2560, 2560, 0},
      {"Qwen 4 GDN qkvz [12288 x 2560]", 1, 12288, 2560, 0},
      {"Qwen 4 GDN out [2560 x 4096]", 1, 2560, 4096, 0},
  };
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  constexpr int kIterations = 50;
  bool warmed = false;
  for (const auto& sh : shapes) {
    std::vector<uint8_t> weights(static_cast<size_t>(sh.n) * sh.k / 2, 0x5a);
    std::vector<uint16_t> scales(static_cast<size_t>(sh.n) * (sh.k / 32),
                                 FloatToHalfBits(0.01f));
    std::vector<uint16_t> activation(static_cast<size_t>(sh.rows) * sh.k,
                                     FloatToBf16Bits(0.5f));
    auto d_w = AllocateCuda(weights.size());
    auto d_s = AllocateCuda(scales.size() * 2);
    auto d_a = AllocateCuda(activation.size() * 2);
    auto d_o = AllocateCuda(static_cast<size_t>(sh.rows) * sh.n * 2);
    cudaMemcpy(d_w.get(), weights.data(), weights.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_s.get(), scales.data(), scales.size() * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_a.get(), activation.data(), activation.size() * 2,
               cudaMemcpyHostToDevice);
    const auto launch = [&]() {
      return LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
          d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
          d_o.get(), sh.rows, sh.k, sh.n, sh.gate, nullptr);
    };
    ASSERT_EQ(launch(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    if (!warmed) {
      // Half a second of launches so the clocks are up.
      for (int i = 0; i < 2000; ++i) ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      warmed = true;
    }
    cudaEventRecord(start);
    for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
    cudaEventRecord(stop);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    const double us = ms * 1000.0 / kIterations;
    const double bytes = weights.size() + scales.size() * 2.0;
    std::printf("%-30s %8.1f us  %6.0f GB/s\n", sh.name, us,
                bytes / (us * 1e-6) / 1e9);
    if (sh.n == 65536 && sh.rows == 1) {
      // The per-channel kernel on the same bytes (BF16 per-channel scales).
      std::vector<uint16_t> channel_scales(sh.n, FloatToBf16Bits(0.01f));
      auto d_cs = AllocateCuda(channel_scales.size() * 2);
      cudaMemcpy(d_cs.get(), channel_scales.data(), channel_scales.size() * 2,
                 cudaMemcpyHostToDevice);
      const auto launch_channel = [&]() {
        return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
            d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_cs.get(),
            d_o.get(), 4, sh.rows, sh.k, sh.n, nullptr);
      };
      ASSERT_EQ(launch_channel(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEventRecord(start);
      for (int i = 0; i < kIterations; ++i)
        ASSERT_EQ(launch_channel(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      cudaEventElapsedTime(&ms, start, stop);
      const double channel_us = ms * 1000.0 / kIterations;
      std::printf("%-30s %8.1f us  %6.0f GB/s\n", "  per-channel kernel, same",
                  channel_us, weights.size() / (channel_us * 1e-6) / 1e9);
    }
  }
  // Compare dense decode TileRows={2, 4, 8} and adaptive tile selection on/off
  // across fused-norm projection, wide reduction, single-warp, and verify
  // SlotRows/MMA split-K shapes.
  {
    struct AdaptiveShape {
      const char* name;
      int n;
      int k;
      int gate;
      bool normed;
      int rows;
      bool sweep_mma;
    };
    const AdaptiveShape adaptive_shapes[] = {
        {"qkv local [8192 x 2816] norm", 8192, 2816, 0, true, 1, false},
        {"qkv global [9216 x 2816] norm", 9216, 2816, 0, true, 1, false},
        {"head [262144 x 2816] norm", 262144, 2816, 0, true, 1, false},
        {"o_proj [2816 x 4096]", 2816, 4096, 0, false, 1, false},
        {"o_proj [2816 x 8192]", 2816, 8192, 0, false, 1, false},
        {"proj [2560 x 4096]", 2560, 4096, 0, false, 1, false},
        {"ffn gated [8192 x 1024]", 8192, 1024, 1, false, 1, false},
        {"qkvz [12352 x 2048]", 12352, 2048, 0, false, 1, false},
        {"qkv [9216 x 2048]", 9216, 2048, 0, false, 1, false},
        {"out_proj [2048 x 4096]", 2048, 4096, 0, false, 1, false},
        {"slot5 gate_up [1408 x 2816] n", 1408, 2816, 1, true, 5, false},
        {"slot5 gate_up [2112 x 2816] n", 2112, 2816, 1, true, 5, false},
        {"slot5 down [2816 x 704]", 2816, 704, 0, false, 5, false},
        {"slot5 down [2816 x 2112]", 2816, 2112, 0, false, 5, false},
        {"slot5 down [2816 x 2816]", 2816, 2816, 0, false, 5, false},
        {"verify5 o_proj [2816 x 4096]", 2816, 4096, 0, false, 5, true},
        {"verify5 o_proj_wide [2816 x 8192]", 2816, 8192, 0, false, 5, true},
        {"verify5 qkv_a [8192 x 2816] norm", 8192, 2816, 0, true, 5, true},
        {"verify5 qkv_b [9216 x 2816] norm", 9216, 2816, 0, true, 5, true},
        {"draft1 down [1024 x 8192]", 1024, 8192, 0, false, 1, false},
        {"draft1 o_proj [1024 x 4096]", 1024, 4096, 0, false, 1, false},
    };
    for (const auto& sh : adaptive_shapes) {
      const int weight_rows = sh.gate != 0 ? 2 * sh.n : sh.n;
      std::vector<uint8_t> weights(static_cast<size_t>(weight_rows) * sh.k / 2,
                                   0x5a);
      std::vector<uint16_t> scales(
          static_cast<size_t>(weight_rows) * (sh.k / 32),
          FloatToHalfBits(0.01f));
      std::vector<uint16_t> activation(static_cast<size_t>(sh.rows) * sh.k,
                                       FloatToBf16Bits(0.5f));
      std::vector<float> norm_scale(sh.normed ? sh.k : 0, 1.0f);
      auto d_w = AllocateCuda(weights.size());
      auto d_s = AllocateCuda(scales.size() * 2);
      auto d_a = AllocateCuda(activation.size() * 2);
      auto d_o = AllocateCuda(static_cast<size_t>(sh.rows) * sh.n * 2);
      CudaAllocation d_ns;
      if (sh.normed) d_ns = AllocateCuda(norm_scale.size() * 4);
      cudaMemcpy(d_w.get(), weights.data(), weights.size(),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_s.get(), scales.data(), scales.size() * 2,
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_a.get(), activation.data(), activation.size() * 2,
                 cudaMemcpyHostToDevice);
      if (sh.normed) {
        cudaMemcpy(d_ns.get(), norm_scale.data(), norm_scale.size() * 4,
                   cudaMemcpyHostToDevice);
      }
      const float* norm_ptr =
          sh.normed ? static_cast<const float*>(d_ns.get()) : nullptr;
      const double bytes = weights.size() + scales.size() * 2.0;
      const auto measure_fn = [&](const char* label, const auto& fn) {
        for (int i = 0; i < 100; ++i) ASSERT_EQ(fn(), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaEventRecord(start);
        for (int i = 0; i < kIterations; ++i) ASSERT_EQ(fn(), cudaSuccess);
        cudaEventRecord(stop);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        const double us = ms * 1000.0 / kIterations;
        std::printf("%-30s %-11s %7.1f us  %6.0f GB/s\n", sh.name, label, us,
                    bytes / (us * 1e-6) / 1e9);
      };
      const auto measure = [&](const char* label, int opt, int forced_tile) {
        ScopedGemvAdaptiveTilesOverride opt_guard(opt);
        ScopedDenseTileRowsOverride tile_guard(forced_tile);
        measure_fn(label, [&]() {
          if (sh.rows > 1) {
            return LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                norm_ptr, 1e-6f, 1.0f, d_o.get(), sh.rows, sh.k, sh.n, sh.gate,
                nullptr);
          }
          return LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
              d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
              norm_ptr, 1e-6f, 1.0f, d_o.get(), /*rows=*/1, sh.k, sh.n, sh.gate,
              nullptr);
        });
      };
      if (sh.rows == 1) measure("off", 0, -1);
      measure(sh.rows > 1 ? "slot-def" : "on", 1, -1);
      measure("tile=2", 1, 2);
      measure("tile=4", 1, 4);
      measure("tile=8", 1, 8);
      if (sh.sweep_mma) {
        if (sh.normed) {
          measure_fn("mma4w-norm", [&]() {
            return LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                norm_ptr, 1e-6f, 1.0f, d_o.get(), sh.rows, sh.k, sh.n, sh.gate,
                nullptr);
          });
        }
        const size_t ws_bytes =
            sh.normed ? LiteRtNvidiaDenseMmaPreNormVariantWorkspaceBytesForTest(
                            sh.rows, sh.k, sh.n, 4)
                      : static_cast<size_t>(4) * sh.rows * sh.n * sizeof(float);
        auto d_ws = AllocateCuda(ws_bytes);
        for (const int splits : {1, 2, 4}) {
          for (const int warps : {4, 2}) {
            char label[32];
            std::snprintf(label, sizeof(label), "%smma%dw-sk%d",
                          sh.normed ? "pn-" : "", warps, splits);
            measure_fn(label, [&]() {
              if (sh.normed) {
                return LiteRtNvidiaLaunchDenseMmaPreNormVariantForTest(
                    d_a.get(), static_cast<const uint8_t*>(d_w.get()),
                    d_s.get(), norm_ptr, 1e-6f, 1.0f, d_o.get(), d_ws.get(),
                    sh.rows, sh.k, sh.n, warps, splits, nullptr);
              }
              return LiteRtNvidiaLaunchDenseMmaVariantForTest(
                  d_a.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  d_o.get(), d_ws.get(), sh.rows, sh.k, sh.n, warps, splits,
                  nullptr);
            });
          }
        }
      }
    }
  }
  // The expert launch of one decode token: 8 of 128 experts.
  {
    const LiteRtNvidiaMoeShape shape = {1, 8, 128, 2816, 704, 1};
    const int gate_rows = 704 * 128;
    const int down_rows = 2816 * 128;
    std::vector<uint8_t> gate_w(static_cast<size_t>(gate_rows) * 2816 / 2,
                                0x5a);
    std::vector<uint8_t> down_w(static_cast<size_t>(down_rows) * 704 / 2, 0x5a);
    std::vector<uint16_t> gate_s(static_cast<size_t>(gate_rows) * 88,
                                 FloatToHalfBits(0.01f));
    std::vector<uint16_t> down_s(static_cast<size_t>(down_rows) * 22,
                                 FloatToHalfBits(0.01f));
    std::vector<uint16_t> activation(2816, FloatToBf16Bits(0.5f));
    const std::vector<int32_t> indices = {3, 17, 40, 61, 77, 90, 101, 120};
    const std::vector<float> weights(8, 0.125f);
    std::vector<float> expert_scale(128, 1.0f);
    const auto upload = [](const void* data, size_t bytes) {
      auto device = AllocateCuda(bytes);
      cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice);
      return device;
    };
    auto d_gate = upload(gate_w.data(), gate_w.size());
    auto d_up = upload(gate_w.data(), gate_w.size());
    auto d_down = upload(down_w.data(), down_w.size());
    auto d_gate_s = upload(gate_s.data(), gate_s.size() * 2);
    auto d_up_s = upload(gate_s.data(), gate_s.size() * 2);
    auto d_down_s = upload(down_s.data(), down_s.size() * 2);
    auto d_act = upload(activation.data(), activation.size() * 2);
    auto d_idx = upload(indices.data(), indices.size() * 4);
    auto d_w = upload(weights.data(), weights.size() * 4);
    auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_out = AllocateCuda(2816 * 2);
    const LiteRtNvidiaMoeArena arena = {
        static_cast<const uint8_t*>(d_gate.get()),
        static_cast<const uint8_t*>(d_up.get()),
        static_cast<const uint8_t*>(d_down.get()),
        d_gate_s.get(),
        d_up_s.get(),
        d_down_s.get()};
    const auto launch = [&]() {
      return LiteRtNvidiaLaunchMoeInt4Block(
          &shape, &arena, d_act.get(), static_cast<const int32_t*>(d_idx.get()),
          static_cast<const float*>(d_w.get()),
          static_cast<const float*>(d_es.get()), d_ws.get(), d_out.get(),
          nullptr);
    };
    ASSERT_EQ(launch(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cudaEventRecord(start);
    for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
    cudaEventRecord(stop);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    const double us = ms * 1000.0 / kIterations;
    const double bytes =
        8.0 * (2 * 704 * 1408 + 2816 * 352 + 2 * 704 * 88 * 2 + 2816 * 22 * 2);
    std::printf("%-30s %8.1f us  %6.0f GB/s (3 launches)\n",
                "moe decode, 8 experts", us, bytes / (us * 1e-6) / 1e9);
  }
  // The expert launch of a verify step: 5 rows of 8 experts, 28 of them
  // distinct (three experts every row routes to, five of the row's own),
  // from an expert-major arena with compact scales as the plugin loads it,
  // its rows grouped by expert (integrated GPUs) and not (discrete ones).
  {
    const LiteRtNvidiaMoeShape shape = {5, 8, 128, 2816, 704, 1};
    const size_t gate_rows = 704 * 128, down_rows = 2816 * 128;
    const auto filled = [](size_t bytes, uint8_t value) {
      auto device = AllocateCuda(bytes);
      cudaMemset(device.get(), value, bytes);
      return device;
    };
    auto d_gate = filled(gate_rows * 2816 / 2, 0x5a);
    auto d_up = filled(gate_rows * 2816 / 2, 0x3c);
    auto d_down = filled(down_rows * 704 / 2, 0x5a);
    auto d_gate_q = filled(gate_rows * 88, 200);
    auto d_up_q = filled(gate_rows * 88, 200);
    auto d_down_q = filled(down_rows * 22, 200);
    auto d_gate_m = filled(gate_rows * 2, 0x20);
    auto d_up_m = filled(gate_rows * 2, 0x20);
    auto d_down_m = filled(down_rows * 2, 0x20);
    std::vector<int32_t> indices(40);
    for (int r = 0; r < 5; ++r) {
      for (int j = 0; j < 5; ++j) indices[r * 8 + j] = (r * 5 + j) * 4 + 1;
      indices[r * 8 + 5] = 2;
      indices[r * 8 + 6] = 50;
      indices[r * 8 + 7] = 126;
    }
    std::vector<int32_t> distinct = indices;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()),
                   distinct.end());
    const std::vector<float> weights(40, 0.125f);
    const std::vector<float> expert_scale(128, 1.0f);
    std::vector<uint16_t> activation(5 * 2816);
    for (size_t i = 0; i < activation.size(); ++i) {
      activation[i] =
          FloatToBf16Bits(0.25f + 0.001f * static_cast<float>(i % 89));
    }
    const auto upload = [](const void* data, size_t bytes) {
      auto device = AllocateCuda(bytes);
      cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice);
      return device;
    };
    auto d_act = upload(activation.data(), activation.size() * 2);
    auto d_idx = upload(indices.data(), indices.size() * 4);
    auto d_w = upload(weights.data(), weights.size() * 4);
    auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_out = AllocateCuda(5 * 2816 * 2);
    LiteRtNvidiaMoeArena arena = {};
    arena.gate = static_cast<const uint8_t*>(d_gate.get());
    arena.up = static_cast<const uint8_t*>(d_up.get());
    arena.down = static_cast<const uint8_t*>(d_down.get());
    arena.gate_scales = d_gate_q.get();
    arena.up_scales = d_up_q.get();
    arena.down_scales = d_down_q.get();
    arena.gate_scale_max = d_gate_m.get();
    arena.up_scale_max = d_up_m.get();
    arena.down_scale_max = d_down_m.get();
    arena.compact_scales = 1;
    arena.expert_major = 1;
    for (const int grouped : {1, 0}) {
      arena.group_rows = grouped;
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchMoeInt4Block(
            &shape, &arena, d_act.get(),
            static_cast<const int32_t*>(d_idx.get()),
            static_cast<const float*>(d_w.get()),
            static_cast<const float*>(d_es.get()), d_ws.get(), d_out.get(),
            nullptr);
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEventRecord(start);
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      const double us = ms * 1000.0 / kIterations;
      // Each distinct expert's rows and compact scales, read once.
      const double bytes =
          static_cast<double>(distinct.size()) *
          (2.0 * 704 * (1408 + 88 + 2) + 2816 * (352 + 22 + 2));
      std::printf("%-30s %8.1f us  %6.0f GB/s (%zu experts)\n",
                  grouped ? "moe verify, grouped" : "moe verify, per pair", us,
                  bytes / (us * 1e-6) / 1e9, distinct.size());
    }
  }
  // Compare [2816 x 4096] rows=5 DenseMmaKernel vs DenseKernel<5> and full
  // [2816, 704, 128, 8, 2112] MoeLayerBlock decode/verify (ON vs OFF).
  {
    constexpr int kDim = 2816, kIn = 4096, kRows = 5;
    std::vector<uint8_t> weights(static_cast<size_t>(kDim) * kIn / 2, 0x5a);
    std::vector<uint16_t> scales(static_cast<size_t>(kDim) * (kIn / 32),
                                 FloatToHalfBits(0.01f));
    std::vector<uint16_t> act(static_cast<size_t>(kRows) * kIn,
                              FloatToBf16Bits(0.5f));
    auto d_w = AllocateCuda(weights.size());
    auto d_s = AllocateCuda(scales.size() * 2);
    auto d_a = AllocateCuda(act.size() * 2);
    auto d_o = AllocateCuda(static_cast<size_t>(kRows) * kDim * 2);
    cudaMemcpy(d_w.get(), weights.data(), weights.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_s.get(), scales.data(), scales.size() * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_a.get(), act.data(), act.size() * 2, cudaMemcpyHostToDevice);
    for (const int use_slot_rows : {0, 1}) {
      const auto launch = [&]() {
        return use_slot_rows != 0
                   ? LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                         d_a.get(), static_cast<const uint8_t*>(d_w.get()),
                         d_s.get(), nullptr, 0.0f, 1.0f, d_o.get(), kRows, kIn,
                         kDim, 0, nullptr)
                   : LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                         d_a.get(), static_cast<const uint8_t*>(d_w.get()),
                         d_s.get(), nullptr, 0.0f, 1.0f, d_o.get(), kRows, kIn,
                         kDim, 0, nullptr);
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEventRecord(start);
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      const double us = ms * 1000.0 / kIterations;
      const double bytes = weights.size() + scales.size() * 2.0;
      std::printf("%-30s %8.1f us  %6.0f GB/s\n",
                  use_slot_rows != 0 ? "o_proj 5r DenseKernel<5>"
                                     : "o_proj 5r DenseMmaKernel",
                  us, bytes / (us * 1e-6) / 1e9);
    }
  }
  {
    const LiteRtNvidiaMoeShape shape_max = {5, 8, 128, 2816, 704, 1};
    const int experts = 128, dim = 2816, hidden = 704, dense_hidden = 2112;
    const size_t gate_rows = static_cast<size_t>(hidden) * experts;
    const size_t down_rows = static_cast<size_t>(dim) * experts;
    const auto filled = [](size_t bytes, uint8_t value) {
      auto device = AllocateCuda(bytes);
      cudaMemset(device.get(), value, bytes);
      return device;
    };
    const auto uploaded_u16 = [](size_t count, float value) {
      std::vector<uint16_t> host(count, FloatToBf16Bits(value));
      auto device = AllocateCuda(count * 2);
      cudaMemcpy(device.get(), host.data(), count * 2, cudaMemcpyHostToDevice);
      return device;
    };
    const auto uploaded_f16 = [](size_t count, float value) {
      std::vector<uint16_t> host(count, FloatToHalfBits(value));
      auto device = AllocateCuda(count * 2);
      cudaMemcpy(device.get(), host.data(), count * 2, cudaMemcpyHostToDevice);
      return device;
    };
    const auto uploaded_f32 = [](size_t count, float value) {
      std::vector<float> host(count, value);
      auto device = AllocateCuda(count * 4);
      cudaMemcpy(device.get(), host.data(), count * 4, cudaMemcpyHostToDevice);
      return device;
    };
    auto d_gate = filled(gate_rows * dim / 2, 0x5a);
    auto d_up = filled(gate_rows * dim / 2, 0x3c);
    auto d_down = filled(down_rows * hidden / 2, 0x5a);
    auto d_gate_q = filled(gate_rows * (dim / 32), 200);
    auto d_up_q = filled(gate_rows * (dim / 32), 200);
    auto d_down_q = filled(down_rows * (hidden / 32), 200);
    auto d_gate_m = uploaded_f16(gate_rows, 0.01f);
    auto d_up_m = uploaded_f16(gate_rows, 0.01f);
    auto d_down_m = uploaded_f16(down_rows, 0.01f);
    auto d_router = filled(static_cast<size_t>(experts) * dim / 2, 0x5a);
    auto d_router_s =
        uploaded_f16(static_cast<size_t>(experts) * (dim / 32), 0.01f);
    auto d_dense_gu =
        filled(2 * static_cast<size_t>(dense_hidden) * dim / 2, 0x5a);
    auto d_dense_gu_s =
        uploaded_f16(2 * static_cast<size_t>(dense_hidden) * (dim / 32), 0.01f);
    auto d_dense_down =
        filled(static_cast<size_t>(dim) * dense_hidden / 2, 0x5a);
    auto d_dense_down_s =
        uploaded_f16(static_cast<size_t>(dim) * (dense_hidden / 32), 0.01f);
    auto d_act = uploaded_u16(5 * dim, 0.25f);
    auto d_es = uploaded_f32(experts, 1.0f);
    auto d_norm = uploaded_f32(dim, 1.0f);
    auto d_ws = AllocateCuda(
        LiteRtNvidiaMoeBlockWorkspaceBytes(&shape_max, dense_hidden, 1));
    auto d_out = AllocateCuda(5 * dim * 2);
    cudaStream_t main_stream = nullptr, side_stream = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming),
              cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&join, cudaEventDisableTiming),
              cudaSuccess);
    const LiteRtNvidiaMoeBlockParams block = {
        dense_hidden,
        /*dense_gate=*/1,
        1.0f,
        static_cast<const float*>(d_norm.get()),
        static_cast<const float*>(d_norm.get()),
        static_cast<const float*>(d_norm.get()),
        static_cast<const float*>(d_norm.get()),
        side_stream,
        fork,
        join};
    LiteRtNvidiaMoeArena arena = {
        static_cast<const uint8_t*>(d_gate.get()),
        static_cast<const uint8_t*>(d_up.get()),
        static_cast<const uint8_t*>(d_down.get()),
        d_gate_q.get(),
        d_up_q.get(),
        d_down_q.get(),
        static_cast<const uint8_t*>(d_router.get()),
        d_router_s.get(),
        static_cast<const uint8_t*>(d_dense_gu.get()),
        d_dense_gu_s.get(),
        static_cast<const uint8_t*>(d_dense_down.get()),
        d_dense_down_s.get(),
        d_gate_m.get(),
        d_up_m.get(),
        d_down_m.get(),
        /*compact_scales=*/1,
        /*expert_major=*/1,
        /*group_rows=*/1};
    constexpr size_t kL2FlushBytes = size_t{256} * 1024 * 1024;
    auto d_l2_flush = AllocateCuda(kL2FlushBytes);
    auto d_dense_hid = AllocateCuda(static_cast<size_t>(5) * dense_hidden * 2);
    auto d_router_out = AllocateCuda(static_cast<size_t>(5) * experts * 2);
    std::vector<int32_t> unnorm_indices(32);
    for (int i = 0; i < 32; ++i) unnorm_indices[i] = i;
    auto d_unnorm_idx = AllocateCuda(unnorm_indices.size() * sizeof(int32_t));
    auto d_unnorm_w = uploaded_f32(32, 0.125f);
    auto d_router256 = filled(static_cast<size_t>(256) * 2048 / 2, 0x5a);
    auto d_router256_s =
        uploaded_f16(static_cast<size_t>(256) * (2048 / 32), 0.01f);
    auto d_router256_out = AllocateCuda(static_cast<size_t>(256) * 2);
    ASSERT_TRUE(d_l2_flush && d_dense_hid && d_router_out && d_unnorm_idx &&
                d_unnorm_w && d_router256 && d_router256_s && d_router256_out);
    ASSERT_EQ(cudaMemcpy(d_unnorm_idx.get(), unnorm_indices.data(),
                         unnorm_indices.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(d_l2_flush.get(), 0, kL2FlushBytes), cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchL2Flush(d_l2_flush.get(), kL2FlushBytes, main_stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(main_stream), cudaSuccess);
    cudaEvent_t cold_starts[kIterations];
    cudaEvent_t cold_stops[kIterations];
    for (int i = 0; i < kIterations; ++i) {
      ASSERT_EQ(cudaEventCreate(&cold_starts[i]), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&cold_stops[i]), cudaSuccess);
    }
    const auto measure_hot_cold = [&](const char* label, const char* tag,
                                      const auto& launch) {
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(main_stream), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(start, main_stream), cudaSuccess);
      const auto host_t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      const auto host_t1 = std::chrono::steady_clock::now();
      ASSERT_EQ(cudaEventRecord(stop, main_stream), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float hot_ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&hot_ms, start, stop), cudaSuccess);
      const double hot_us = hot_ms * 1000.0 / kIterations;
      const double enqueue_us =
          std::chrono::duration<double, std::micro>(host_t1 - host_t0).count() /
          kIterations;
      for (int i = 0; i < kIterations; ++i) {
        ASSERT_EQ(LiteRtNvidiaLaunchL2Flush(d_l2_flush.get(), kL2FlushBytes,
                                            main_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaEventRecord(cold_starts[i], main_stream), cudaSuccess);
        ASSERT_EQ(launch(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(cold_stops[i], main_stream), cudaSuccess);
      }
      ASSERT_EQ(cudaEventSynchronize(cold_stops[kIterations - 1]), cudaSuccess);
      double cold_ms_sum = 0.0;
      for (int i = 0; i < kIterations; ++i) {
        float iter_ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&iter_ms, cold_starts[i], cold_stops[i]),
                  cudaSuccess);
        cold_ms_sum += iter_ms;
      }
      const double cold_us = cold_ms_sum * 1000.0 / kIterations;
      std::printf("%-24s %-12s %8.1f us  cold %8.1f us  enqueue %6.1f us\n",
                  label, tag, hot_us, cold_us, enqueue_us);
    };
    struct BenchMode {
      const char* label;
      int rows;
      int group_rows;
      bool slot_rows;
    };
    const BenchMode modes[] = {
        {"layer block rows=1", 1, 1, false},
        {"layer block rows=5 grp", 5, 1, false},
        {"layer block rows=5 slot", 5, 0, true},
    };
    for (const auto& m : modes) {
      const LiteRtNvidiaMoeShape sh = {m.rows, 8, experts, dim, hidden, 1};
      arena.group_rows = m.group_rows;
      const auto launch = [&]() {
        return (m.slot_rows ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows
                            : LiteRtNvidiaLaunchMoeLayerBlock)(
            &sh, &arena, d_act.get(), static_cast<const float*>(d_es.get()),
            static_cast<const float*>(d_norm.get()), 1.0f,
            static_cast<const float*>(d_norm.get()), 1e-6f, /*renormalize=*/1,
            &block, d_ws.get(), d_out.get(), main_stream);
      };
      {
        ScopedMoeDecodeOptOverride opt_guard(1);
        ScopedGemvNarrowTileRowsOverride narrow_guard(-1);
        ScopedMoeBlockDenseTileRowsOverride dense_guard(-1);
        ScopedMoeBlockRouterFirstOverride rf_guard(-1);
        measure_hot_cold(m.label, "defaults", launch);
      }
      {
        ScopedMoeDecodeOptOverride opt_guard(1);
        ScopedGemvNarrowTileRowsOverride narrow_guard(1);
        ScopedMoeBlockDenseTileRowsOverride dense_guard(0);
        ScopedMoeBlockRouterFirstOverride rf_guard(0);
        measure_hot_cold(m.label, "drop1", launch);
      }
      {
        ScopedMoeDecodeOptOverride opt_guard(1);
        ScopedGemvNarrowTileRowsOverride narrow_guard(-1);
        ScopedMoeBlockDenseTileRowsOverride dense_guard(-1);
        ScopedMoeBlockRouterFirstOverride rf_guard(0);
        measure_hot_cold(m.label, "rf=0", launch);
      }
      {
        ScopedMoeDecodeOptOverride opt_guard(1);
        ScopedGemvNarrowTileRowsOverride narrow_guard(-1);
        ScopedMoeBlockDenseTileRowsOverride dense_guard(-1);
        ScopedMoeBlockRouterFirstOverride rf_guard(8);
        measure_hot_cold(m.label, "rf=8", launch);
      }
    }
    // Component splits (hot, cold after 256 MB L2 flush, and host enqueue):
    // fused experts alone, un-normed experts slope probe, dense FFN alone, and
    // normed routers alone.
    struct FusedSplit {
      const char* label;
      int rows;
      int group_rows;
    };
    const FusedSplit fused_splits[] = {
        {"moe fused rows=1", 1, 1},
        {"moe fused rows=5 grp", 5, 1},
        {"moe fused rows=5 ungrp", 5, 0},
    };
    for (const auto& fs : fused_splits) {
      const LiteRtNvidiaMoeShape sh = {fs.rows, 8, experts, dim, hidden, 1};
      arena.group_rows = fs.group_rows;
      for (const int opt : {0, 1}) {
        ScopedMoeDecodeOptOverride opt_guard(opt);
        measure_hot_cold(fs.label, opt == 0 ? "opt=0" : "opt=1", [&]() {
          return LiteRtNvidiaLaunchMoeInt4BlockFused(
              &sh, &arena, d_act.get(), static_cast<const float*>(d_es.get()),
              static_cast<const float*>(d_norm.get()), 1.0f,
              static_cast<const float*>(d_norm.get()), 1e-6f, /*renormalize=*/1,
              d_ws.get(), d_out.get(), main_stream);
        });
      }
    }
    {
      arena.group_rows = 0;
      const double expert_bytes =
          2.0 * hidden * (dim / 2 + dim / 32 + 2) +
          static_cast<double>(dim) * (hidden / 2 + hidden / 32 + 2);
      // Slope probe: 8, 16, and 32 distinct experts (rows 1, 2, 4; indices
      // r * 8 + j; group_rows = 0; opt = 1).
      for (const int rows : {1, 2, 4}) {
        const LiteRtNvidiaMoeShape sh = {rows, 8, experts, dim, hidden, 1};
        const double mb = static_cast<double>(rows * 8) * expert_bytes / 1e6;
        char label[32];
        std::snprintf(label, sizeof(label), "moe unnorm r=%d %.1fMB", rows, mb);
        ScopedMoeDecodeOptOverride opt_guard(1);
        measure_hot_cold(label, "opt=1", [&]() {
          return LiteRtNvidiaLaunchMoeInt4Block(
              &sh, &arena, d_act.get(),
              static_cast<const int32_t*>(d_unnorm_idx.get()),
              static_cast<const float*>(d_unnorm_w.get()),
              static_cast<const float*>(d_es.get()), d_ws.get(), d_out.get(),
              main_stream);
        });
      }
    }
    struct DenseSplit {
      const char* label;
      int rows;
      bool slot_rows;
    };
    const DenseSplit dense_splits[] = {
        {"dense ffn rows=1", 1, false},
        {"dense ffn rows=5", 5, false},
        {"dense ffn rows=5 slot", 5, true},
    };
    for (const auto& ds : dense_splits) {
      const auto launch = [&]() -> cudaError_t {
        const cudaError_t st =
            ds.slot_rows ? LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                               d_act.get(),
                               static_cast<const uint8_t*>(d_dense_gu.get()),
                               d_dense_gu_s.get(),
                               static_cast<const float*>(d_norm.get()), 1e-6f,
                               1.0f, d_dense_hid.get(), ds.rows, dim,
                               dense_hidden, 1, main_stream)
                         : LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                               d_act.get(),
                               static_cast<const uint8_t*>(d_dense_gu.get()),
                               d_dense_gu_s.get(),
                               static_cast<const float*>(d_norm.get()), 1e-6f,
                               1.0f, d_dense_hid.get(), ds.rows, dim,
                               dense_hidden, 1, main_stream);
        if (st != cudaSuccess) return st;
        return ds.slot_rows
                   ? LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                         d_dense_hid.get(),
                         static_cast<const uint8_t*>(d_dense_down.get()),
                         d_dense_down_s.get(), nullptr, 0.0f, 1.0f, d_out.get(),
                         ds.rows, dense_hidden, dim, 0, main_stream)
                   : LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
                         d_dense_hid.get(),
                         static_cast<const uint8_t*>(d_dense_down.get()),
                         d_dense_down_s.get(), d_out.get(), ds.rows,
                         dense_hidden, dim, 0, main_stream);
      };
      measure_hot_cold(ds.label, "", launch);
    }
    for (const int rows : {1, 5}) {
      const char* label =
          rows == 1 ? "router norm rows=1" : "router norm rows=5";
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
            d_act.get(), static_cast<const uint8_t*>(d_router.get()),
            d_router_s.get(), static_cast<const float*>(d_norm.get()), 1e-6f,
            1.0f, d_router_out.get(), rows, dim, experts, 0, main_stream);
      };
      ScopedMoeDecodeOptOverride opt_guard(1);
      {
        ScopedGemvNarrowTileRowsOverride narrow_guard(-1);
        measure_hot_cold(label, "default", launch);
      }
      {
        ScopedGemvNarrowTileRowsOverride narrow_guard(1);
        measure_hot_cold(label, "narrow=1", launch);
      }
    }
    {
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
            d_act.get(), static_cast<const uint8_t*>(d_router256.get()),
            d_router256_s.get(), static_cast<const float*>(d_norm.get()), 1e-6f,
            1.0f, d_router256_out.get(), /*rows=*/1, /*input_size=*/2048,
            /*output_size=*/256, /*gate=*/0, main_stream);
      };
      ScopedMoeDecodeOptOverride opt_guard(1);
      {
        ScopedGemvNarrowTileRowsOverride narrow_guard(-1);
        measure_hot_cold("router 256x2048 rows=1", "default", launch);
      }
      {
        ScopedGemvNarrowTileRowsOverride narrow_guard(1);
        measure_hot_cold("router 256x2048 rows=1", "narrow=1", launch);
      }
    }
    for (int i = 0; i < kIterations; ++i) {
      cudaEventDestroy(cold_stops[i]);
      cudaEventDestroy(cold_starts[i]);
    }
    cudaEventDestroy(join);
    cudaEventDestroy(fork);
    cudaStreamDestroy(side_stream);
    cudaStreamDestroy(main_stream);
  }
  {
    const LiteRtNvidiaMoeShape sh = {1, 8, 256, 2048, 512, 1};
    const int experts = 256, dim = 2048, hidden = 512;
    const size_t gate_rows = static_cast<size_t>(hidden) * experts;
    const size_t down_rows = static_cast<size_t>(dim) * experts;
    const auto filled = [](size_t bytes, uint8_t value) {
      auto device = AllocateCuda(bytes);
      cudaMemset(device.get(), value, bytes);
      return device;
    };
    const auto uploaded_u16 = [](size_t count, float value) {
      std::vector<uint16_t> host(count, FloatToBf16Bits(value));
      auto device = AllocateCuda(count * 2);
      cudaMemcpy(device.get(), host.data(), count * 2, cudaMemcpyHostToDevice);
      return device;
    };
    const auto uploaded_f16 = [](size_t count, float value) {
      std::vector<uint16_t> host(count, FloatToHalfBits(value));
      auto device = AllocateCuda(count * 2);
      cudaMemcpy(device.get(), host.data(), count * 2, cudaMemcpyHostToDevice);
      return device;
    };
    const auto uploaded_f32 = [](size_t count, float value) {
      std::vector<float> host(count, value);
      auto device = AllocateCuda(count * 4);
      cudaMemcpy(device.get(), host.data(), count * 4, cudaMemcpyHostToDevice);
      return device;
    };
    auto d_gate = filled(gate_rows * dim / 2, 0x5a);
    auto d_up = filled(gate_rows * dim / 2, 0x3c);
    auto d_down = filled(down_rows * hidden / 2, 0x5a);
    auto d_gate_q = filled(gate_rows * (dim / 32), 200);
    auto d_up_q = filled(gate_rows * (dim / 32), 200);
    auto d_down_q = filled(down_rows * (hidden / 32), 200);
    auto d_gate_m = uploaded_f16(gate_rows, 0.01f);
    auto d_up_m = uploaded_f16(gate_rows, 0.01f);
    auto d_down_m = uploaded_f16(down_rows, 0.01f);
    auto d_act = uploaded_u16(dim, 0.25f);
    auto d_es = uploaded_f32(experts, 1.0f);
    std::vector<uint16_t> logits_host(experts);
    for (int e = 0; e < experts; ++e) {
      logits_host[e] = FloatToBf16Bits(-2.0f + 4.0f * ((e * 29) % experts) /
                                                   static_cast<float>(experts));
    }
    auto d_logits = AllocateCuda(logits_host.size() * 2);
    ASSERT_EQ(cudaMemcpy(d_logits.get(), logits_host.data(),
                         logits_host.size() * 2, cudaMemcpyHostToDevice),
              cudaSuccess);
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&sh));
    auto d_out = AllocateCuda(dim * 2);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    const LiteRtNvidiaMoeArena arena = {
        static_cast<const uint8_t*>(d_gate.get()),
        static_cast<const uint8_t*>(d_up.get()),
        static_cast<const uint8_t*>(d_down.get()),
        d_gate_q.get(),
        d_up_q.get(),
        d_down_q.get(),
        /*router_weights=*/nullptr,
        /*router_scales=*/nullptr,
        /*dense_gate_up_weights=*/nullptr,
        /*dense_gate_up_scales=*/nullptr,
        /*dense_down_weights=*/nullptr,
        /*dense_down_scales=*/nullptr,
        d_gate_m.get(),
        d_up_m.get(),
        d_down_m.get(),
        /*compact_scales=*/1,
        /*expert_major=*/1,
        /*group_rows=*/1};
    for (const int opt : {0, 1}) {
      ScopedMoeDecodeOptOverride opt_guard(opt);
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchMoeInt4BlockLogits(
            &sh, &arena, d_act.get(), d_logits.get(), /*logits_offset=*/0,
            /*logits_stride=*/experts, /*renormalize=*/1,
            /*select_bf16_prob=*/1, static_cast<const float*>(d_es.get()),
            d_ws.get(), d_out.get(), stream);
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      cudaEventRecord(start, stream);
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop, stream);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      std::printf("%-24s opt=%d %8.1f us\n", "logits 256e rows=1", opt,
                  ms * 1000.0 / kIterations);
    }
    cudaStreamDestroy(stream);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

// The expert launch of a 1,024-token prefill chunk (Gemma 4 26B-A4B's shape,
// an expert-major arena with compact scales, as the plugin loads it) under
// three routings: every expert 64 rows (half of a GEMM tile), a pseudo-random
// one, and all rows on 8 experts (whole tiles: LiteRT-LM's synthetic
// benchmark prompt is mostly one token, which routes alike).
TEST(Int4BlockGemvTest, TimesPrefillRoutings) {
  if (std::getenv("INT4_BLOCK_GEMV_TIMING") == nullptr) {
    GTEST_SKIP() << "Set INT4_BLOCK_GEMV_TIMING=1.";
  }
  // A chunk of 1,024 tokens over 128 experts of 704 (GELU) and over 256 of
  // 512 (SiLU), each with the rows gathered ahead of the experts' GEMM and
  // with each token's row scaled once (LiteRtNvidiaMoeShape::unique_rows).
  for (const LiteRtNvidiaMoeShape& shape :
       {LiteRtNvidiaMoeShape{1024, 8, 128, 2816, 704, 1},
        LiteRtNvidiaMoeShape{1024, 8, 256, 2048, 512, 3}}) {
    const int experts = shape.experts, dim = shape.model_dim,
              hidden = shape.hidden_dim;
    const size_t gate_rows = static_cast<size_t>(hidden) * experts;
    const size_t down_rows = static_cast<size_t>(dim) * experts;
    const auto filled = [](size_t bytes, uint8_t value) {
      auto device = AllocateCuda(bytes);
      cudaMemset(device.get(), value, bytes);
      return device;
    };
    auto d_gate = filled(gate_rows * dim / 2, 0x5a);
    auto d_up = filled(gate_rows * dim / 2, 0x3c);
    auto d_down = filled(down_rows * hidden / 2, 0x5a);
    auto d_gate_q = filled(gate_rows * (dim / 32), 200);
    auto d_up_q = filled(gate_rows * (dim / 32), 200);
    auto d_down_q = filled(down_rows * (hidden / 32), 200);
    const auto upload = [](const void* data, size_t bytes) {
      auto device = AllocateCuda(bytes);
      cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice);
      return device;
    };
    const std::vector<uint16_t> gate_max(gate_rows, FloatToHalfBits(0.01f));
    const std::vector<uint16_t> down_max(down_rows, FloatToHalfBits(0.01f));
    auto d_gate_m = upload(gate_max.data(), gate_max.size() * 2);
    auto d_up_m = upload(gate_max.data(), gate_max.size() * 2);
    auto d_down_m = upload(down_max.data(), down_max.size() * 2);
    std::vector<uint16_t> x(static_cast<size_t>(shape.rows) * dim);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = FloatToBf16Bits(static_cast<float>(i * 7 % 13) / 13.0f - 0.5f);
    }
    auto d_x = upload(x.data(), x.size() * 2);
    const std::vector<float> weights(static_cast<size_t>(shape.rows) * 8,
                                     0.125f);
    const std::vector<float> expert_scale(experts, 1.0f);
    auto d_w = upload(weights.data(), weights.size() * 4);
    auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_out = AllocateCuda(static_cast<size_t>(shape.rows) * dim * 2);
    LiteRtNvidiaMoeArena arena = {static_cast<const uint8_t*>(d_gate.get()),
                                  static_cast<const uint8_t*>(d_up.get()),
                                  static_cast<const uint8_t*>(d_down.get()),
                                  d_gate_q.get(),
                                  d_up_q.get(),
                                  d_down_q.get()};
    arena.gate_scale_max = d_gate_m.get();
    arena.up_scale_max = d_up_m.get();
    arena.down_scale_max = d_down_m.get();
    arena.compact_scales = 1;
    arena.expert_major = 1;
    struct Routing {
      const char* name;
      std::vector<int32_t> indices;
    };
    std::vector<Routing> routings(3);
    routings[0].name = "the same rows on every expert";
    routings[1].name = "pseudo-random experts";
    routings[2].name = "all rows on 8 experts";
    uint32_t state = 12345;
    for (int r = 0; r < shape.rows; ++r) {
      std::vector<int32_t> chosen;
      while (chosen.size() < 8) {
        state = state * 1664525u + 1013904223u;
        const int e = static_cast<int>((state >> 8) % experts);
        if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
          chosen.push_back(e);
        }
      }
      for (int j = 0; j < 8; ++j) {
        routings[0].indices.push_back((r * 8 + j) % experts);
        routings[1].indices.push_back(chosen[j]);
        routings[2].indices.push_back(j);
      }
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int kIterations = 20;
    for (const Routing& routing : routings) {
      auto d_idx = upload(routing.indices.data(), routing.indices.size() * 4);
      for (const int unique_rows : {0, 1}) {
        LiteRtNvidiaMoeShape timed = shape;
        timed.unique_rows = unique_rows;
        ASSERT_LE(LiteRtNvidiaMoeWorkspaceBytes(&timed),
                  LiteRtNvidiaMoeWorkspaceBytes(&shape));
        const auto launch = [&]() {
          return LiteRtNvidiaLaunchMoeInt4Block(
              &timed, &arena, d_x.get(),
              static_cast<const int32_t*>(d_idx.get()),
              static_cast<const float*>(d_w.get()),
              static_cast<const float*>(d_es.get()), d_ws.get(), d_out.get(),
              nullptr);
        };
        // A few launches so the clocks are up.
        for (int i = 0; i < 10; ++i) ASSERT_EQ(launch(), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaEventRecord(start);
        for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
        cudaEventRecord(stop);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        std::printf(
            "moe prefill, 1024 rows, %d experts of %d, %-29s unique_rows=%d "
            "%8.1f us\n",
            experts, hidden, routing.name, unique_rows,
            ms * 1000.0f / kIterations);
      }
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
}

TEST(Int4BlockGemvTest, RejectsInvalidArguments) {
  uint8_t byte = 0;
  EXPECT_EQ(
      LiteRtNvidiaLaunchBf16Int4BlockGemvRows(&byte, &byte, &byte, &byte,
                                              /*rows=*/0, 64, 8, 0, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchBf16Int4BlockGemvRows(&byte, &byte, &byte, &byte, 1,
                                              /*input_size=*/48, 8, 0, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
                &byte, &byte, &byte, &byte, 1, 64, 8, /*gate=*/4, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
                &byte, &byte, &byte, &byte,
                kLiteRtNvidiaInt4BlockGemvMaxRows + 1, 64, 8, 0, nullptr),
            cudaErrorInvalidValue);
}

// The layer block against its parts: the fused expert launch for the experts'
// output, the GEMV entries (8 rows at a time) for the dense feed-forward, and
// the three norms and the residual update on the host. Both the decode path
// (3 rows) and the prefill path (128 rows: grouped GEMMs, the gathering
// epilogue) run.
TEST(Int4BlockGemvTest, MoeLayerBlockMatchesItsParts) {
  for (const int rows : {3, 128}) {
    const LiteRtNvidiaMoeShape shape = {rows, 8, 128, 2816, 704, 1};
    const int experts = shape.experts, dim = shape.model_dim,
              hidden = shape.hidden_dim;
    const int dense_hidden = 2112;
    const std::vector<uint8_t> gate_w =
        MakeInt4Weights(hidden * experts, dim, 5);
    const std::vector<uint8_t> up_w = MakeInt4Weights(hidden * experts, dim, 9);
    const std::vector<uint8_t> down_w =
        MakeInt4Weights(dim * experts, hidden, 13);
    const std::vector<uint16_t> gate_s = MakeScales(hidden * experts, dim, 5);
    const std::vector<uint16_t> up_s = MakeScales(hidden * experts, dim, 9);
    const std::vector<uint16_t> down_s = MakeScales(dim * experts, hidden, 13);
    const std::vector<uint8_t> router_w = MakeInt4Weights(experts, dim, 21);
    const std::vector<uint16_t> router_s = MakeScales(experts, dim, 21);
    const std::vector<uint8_t> dense_gu_w =
        MakeInt4Weights(2 * dense_hidden, dim, 33);
    const std::vector<uint16_t> dense_gu_s =
        MakeScales(2 * dense_hidden, dim, 33);
    const std::vector<uint8_t> dense_down_w =
        MakeInt4Weights(dim, dense_hidden, 37);
    const std::vector<uint16_t> dense_down_s =
        MakeScales(dim, dense_hidden, 37);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * dim);
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < dim; ++i) {
        x[static_cast<size_t>(r) * dim + i] = FloatToBf16Bits(
            static_cast<float>((i * 31 + r * 17) % 103 - 51) / 7.0f);
      }
    }
    std::vector<float> router_norm(dim), expert_norm(dim), dense_norm(dim),
        dense_post(dim), moe_post(dim), sum_post(dim), expert_scale(experts);
    for (int i = 0; i < dim; ++i) {
      router_norm[i] = 0.7f + 0.0005f * (i % 61);
      expert_norm[i] = 1.1f - 0.0004f * (i % 53);
      dense_norm[i] = 0.9f + 0.0003f * (i % 47);
      dense_post[i] = 1.2f - 0.0006f * (i % 43);
      moe_post[i] = 0.8f + 0.0004f * (i % 41);
      sum_post[i] = 1.05f - 0.0002f * (i % 37);
    }
    for (int e = 0; e < experts; ++e) expert_scale[e] = 0.98f + 0.0003f * e;
    const float eps = 1e-6f, router_multiplier = 0.6f,
                residual_multiplier = 1.25f;
    const auto upload = [](const void* data, size_t bytes) {
      auto device = AllocateCuda(bytes);
      cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice);
      return device;
    };
    auto d_gate = upload(gate_w.data(), gate_w.size());
    auto d_up = upload(up_w.data(), up_w.size());
    auto d_down = upload(down_w.data(), down_w.size());
    auto d_gate_s = upload(gate_s.data(), gate_s.size() * 2);
    auto d_up_s = upload(up_s.data(), up_s.size() * 2);
    auto d_down_s = upload(down_s.data(), down_s.size() * 2);
    auto d_router = upload(router_w.data(), router_w.size());
    auto d_router_s = upload(router_s.data(), router_s.size() * 2);
    auto d_dense_gu = upload(dense_gu_w.data(), dense_gu_w.size());
    auto d_dense_gu_s = upload(dense_gu_s.data(), dense_gu_s.size() * 2);
    auto d_dense_down = upload(dense_down_w.data(), dense_down_w.size());
    auto d_dense_down_s = upload(dense_down_s.data(), dense_down_s.size() * 2);
    auto d_x = upload(x.data(), x.size() * 2);
    auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
    auto d_rn = upload(router_norm.data(), router_norm.size() * 4);
    auto d_en = upload(expert_norm.data(), expert_norm.size() * 4);
    auto d_dn = upload(dense_norm.data(), dense_norm.size() * 4);
    auto d_dp = upload(dense_post.data(), dense_post.size() * 4);
    auto d_mp = upload(moe_post.data(), moe_post.size() * 4);
    auto d_sp = upload(sum_post.data(), sum_post.size() * 4);
    const LiteRtNvidiaMoeArena arena = {
        static_cast<const uint8_t*>(d_gate.get()),
        static_cast<const uint8_t*>(d_up.get()),
        static_cast<const uint8_t*>(d_down.get()),
        d_gate_s.get(),
        d_up_s.get(),
        d_down_s.get(),
        static_cast<const uint8_t*>(d_router.get()),
        d_router_s.get(),
        static_cast<const uint8_t*>(d_dense_gu.get()),
        d_dense_gu_s.get(),
        static_cast<const uint8_t*>(d_dense_down.get()),
        d_dense_down_s.get()};
    const size_t out_bytes = static_cast<size_t>(rows) * dim * 2;
    // The experts on their own.
    auto d_ws_plain = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_moe = AllocateCuda(out_bytes);
    ASSERT_EQ(
        LiteRtNvidiaLaunchMoeInt4BlockFused(
            &shape, &arena, d_x.get(), static_cast<const float*>(d_es.get()),
            static_cast<const float*>(d_rn.get()), router_multiplier,
            static_cast<const float*>(d_en.get()), eps, /*renormalize=*/1,
            d_ws_plain.get(), d_moe.get(), nullptr),
        cudaSuccess);
    // The dense feed-forward on its own, through the GEMV entries.
    auto d_dense_hidden =
        AllocateCuda(static_cast<size_t>(rows) * dense_hidden * 2);
    auto d_dense = AllocateCuda(out_bytes);
    for (int r0 = 0; r0 < rows; r0 += kLiteRtNvidiaInt4BlockGemvMaxRows) {
      const int n = std::min(kLiteRtNvidiaInt4BlockGemvMaxRows, rows - r0);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                    static_cast<const char*>(d_x.get()) +
                        static_cast<size_t>(r0) * dim * 2,
                    arena.dense_gate_up, arena.dense_gate_up_scales,
                    static_cast<const float*>(d_dn.get()), eps, 1.0f,
                    static_cast<char*>(d_dense_hidden.get()) +
                        static_cast<size_t>(r0) * dense_hidden * 2,
                    n, dim, dense_hidden, /*gate=*/1, nullptr),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
                    static_cast<const char*>(d_dense_hidden.get()) +
                        static_cast<size_t>(r0) * dense_hidden * 2,
                    arena.dense_down, arena.dense_down_scales,
                    static_cast<char*>(d_dense.get()) +
                        static_cast<size_t>(r0) * dim * 2,
                    n, dense_hidden, dim, /*gate=*/0, nullptr),
                cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    // The block, on streams of its own like the plugin's.
    cudaStream_t main_stream = nullptr, side_stream = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming),
              cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&join, cudaEventDisableTiming),
              cudaSuccess);
    const LiteRtNvidiaMoeBlockParams params = {
        dense_hidden,
        /*dense_gate=*/1,
        residual_multiplier,
        static_cast<const float*>(d_dn.get()),
        static_cast<const float*>(d_dp.get()),
        static_cast<const float*>(d_mp.get()),
        static_cast<const float*>(d_sp.get()),
        side_stream,
        fork,
        join};
    const size_t block_bytes =
        LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, dense_hidden, 1);
    ASSERT_GT(block_bytes, LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_ws_block = AllocateCuda(block_bytes);
    auto d_y = AllocateCuda(out_bytes);
    // The block with each token's row scaled once for the experts' GEMM,
    // then with the rows gathered ahead of it, once per routed expert (the
    // launch whose output is read below): the same bits, norms and epilogue
    // included. A few rows (decode) take neither way.
    std::vector<uint16_t> y_unique_rows(x.size()), y_gathered_ahead(x.size());
    for (const int unique_rows : {1, 0}) {
      LiteRtNvidiaMoeShape block_shape = shape;
      block_shape.unique_rows = unique_rows;
      ASSERT_LE(
          LiteRtNvidiaMoeBlockWorkspaceBytes(&block_shape, dense_hidden, 1),
          block_bytes);
      ASSERT_EQ(cudaMemset(d_y.get(), 0xff, out_bytes), cudaSuccess);
      ASSERT_EQ(
          LiteRtNvidiaLaunchMoeLayerBlock(
              &block_shape, &arena, d_x.get(),
              static_cast<const float*>(d_es.get()),
              static_cast<const float*>(d_rn.get()), router_multiplier,
              static_cast<const float*>(d_en.get()), eps, /*renormalize=*/1,
              &params, d_ws_block.get(), d_y.get(), main_stream),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(main_stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(unique_rows != 0 ? y_unique_rows.data()
                                            : y_gathered_ahead.data(),
                           d_y.get(), out_bytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    EXPECT_EQ(y_unique_rows, y_gathered_ahead) << "rows " << rows;
    std::vector<uint16_t> moe(x.size()), dense(x.size()), y(x.size());
    ASSERT_EQ(
        cudaMemcpy(moe.data(), d_moe.get(), out_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dense.data(), d_dense.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(y.data(), d_y.get(), out_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    cudaEventDestroy(join);
    cudaEventDestroy(fork);
    cudaStreamDestroy(side_stream);
    cudaStreamDestroy(main_stream);
    // The norms and the residual update on the host. The prefill path's
    // dense feed-forward comes from the GEMM (FP16 partial sums) while the
    // reference's comes from the GEMV (FP32), so its tails are wider; the
    // RMS error over everything stays small either way.
    const double tail =
        rows > kLiteRtNvidiaInt4BlockGemvMaxRows ? 6e-2 : 2.5e-2;
    int mismatches = 0;
    double worst = 0.0;
    double squared = 0.0;
    for (int r = 0; r < rows; ++r) {
      const size_t base = static_cast<size_t>(r) * dim;
      double dense_sq = 0.0, moe_sq = 0.0;
      for (int o = 0; o < dim; ++o) {
        const double d = Bf16BitsToFloat(dense[base + o]);
        const double m = Bf16BitsToFloat(moe[base + o]);
        dense_sq += d * d;
        moe_sq += m * m;
      }
      const double dense_factor = 1.0 / std::sqrt(dense_sq / dim + eps);
      const double moe_factor = 1.0 / std::sqrt(moe_sq / dim + eps);
      std::vector<double> c(dim);
      double sum_sq = 0.0;
      for (int o = 0; o < dim; ++o) {
        c[o] = Bf16BitsToFloat(dense[base + o]) * dense_factor * dense_post[o] +
               Bf16BitsToFloat(moe[base + o]) * moe_factor * moe_post[o];
        sum_sq += c[o] * c[o];
      }
      const double sum_factor = 1.0 / std::sqrt(sum_sq / dim + eps);
      for (int o = 0; o < dim; ++o) {
        const double expected =
            (Bf16BitsToFloat(x[base + o]) + c[o] * sum_factor * sum_post[o]) *
            residual_multiplier;
        const double got = Bf16BitsToFloat(y[base + o]);
        const double error = std::fabs(got - expected);
        worst = std::max(worst, error);
        squared += error * error;
        if (error > tail + 1.5e-2 * std::fabs(expected)) ++mismatches;
      }
    }
    EXPECT_EQ(mismatches, 0) << "rows " << rows << " worst error " << worst;
    EXPECT_LT(std::sqrt(squared / x.size()), 1.5e-2) << "rows " << rows;
  }
}

// The compact expert scales (a byte per block as the fraction of the row's
// FP16 maximum) against the FP16 scales, decode and prefill paths, through
// the fused launch.
TEST(Int4BlockGemvTest, MoeCompactScalesMatchHalfScales) {
  for (const int rows : {3, 128}) {
    const LiteRtNvidiaMoeShape shape = {rows, 8, 128, 2816, 704, 1};
    const int experts = shape.experts, dim = shape.model_dim,
              hidden = shape.hidden_dim;
    const std::vector<uint8_t> gate_w =
        MakeInt4Weights(hidden * experts, dim, 5);
    const std::vector<uint8_t> up_w = MakeInt4Weights(hidden * experts, dim, 9);
    const std::vector<uint8_t> down_w =
        MakeInt4Weights(dim * experts, hidden, 13);
    const std::vector<uint16_t> gate_s = MakeScales(hidden * experts, dim, 5);
    const std::vector<uint16_t> up_s = MakeScales(hidden * experts, dim, 9);
    const std::vector<uint16_t> down_s = MakeScales(dim * experts, hidden, 13);
    const std::vector<uint8_t> router_w = MakeInt4Weights(experts, dim, 21);
    const std::vector<uint16_t> router_s = MakeScales(experts, dim, 21);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * dim);
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < dim; ++i) {
        x[static_cast<size_t>(r) * dim + i] = FloatToBf16Bits(
            static_cast<float>((i * 29 + r * 13) % 101 - 50) / 7.0f);
      }
    }
    std::vector<float> router_norm(dim), expert_norm(dim),
        expert_scale(experts);
    for (int i = 0; i < dim; ++i) {
      router_norm[i] = 0.7f + 0.0005f * (i % 61);
      expert_norm[i] = 1.1f - 0.0004f * (i % 53);
    }
    for (int e = 0; e < experts; ++e) expert_scale[e] = 0.98f + 0.0003f * e;
    // The compact form of each scale piece, as the plugin's loader makes it.
    auto compact = [](const std::vector<uint16_t>& halves, int row_blocks,
                      std::vector<uint8_t>* fractions,
                      std::vector<uint16_t>* maxima) {
      const size_t n_rows = halves.size() / row_blocks;
      fractions->resize(halves.size());
      maxima->resize(n_rows);
      std::vector<float> row(row_blocks);
      for (size_t r = 0; r < n_rows; ++r) {
        for (int b = 0; b < row_blocks; ++b)
          row[b] = HalfBitsToFloat(halves[r * row_blocks + b]);
        LiteRtNvidiaCompactScaleRow(row.data(), row_blocks,
                                    fractions->data() + r * row_blocks,
                                    maxima->data() + r);
      }
    };
    std::vector<uint8_t> gate_q, up_q, down_q;
    std::vector<uint16_t> gate_m, up_m, down_m;
    compact(gate_s, dim / 32, &gate_q, &gate_m);
    compact(up_s, dim / 32, &up_q, &up_m);
    compact(down_s, hidden / 32, &down_q, &down_m);
    const auto upload = [](const void* data, size_t bytes) {
      auto device = AllocateCuda(bytes);
      cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice);
      return device;
    };
    auto d_gate = upload(gate_w.data(), gate_w.size());
    auto d_up = upload(up_w.data(), up_w.size());
    auto d_down = upload(down_w.data(), down_w.size());
    auto d_gate_s = upload(gate_s.data(), gate_s.size() * 2);
    auto d_up_s = upload(up_s.data(), up_s.size() * 2);
    auto d_down_s = upload(down_s.data(), down_s.size() * 2);
    auto d_gate_q = upload(gate_q.data(), gate_q.size());
    auto d_up_q = upload(up_q.data(), up_q.size());
    auto d_down_q = upload(down_q.data(), down_q.size());
    auto d_gate_m = upload(gate_m.data(), gate_m.size() * 2);
    auto d_up_m = upload(up_m.data(), up_m.size() * 2);
    auto d_down_m = upload(down_m.data(), down_m.size() * 2);
    auto d_router = upload(router_w.data(), router_w.size());
    auto d_router_s = upload(router_s.data(), router_s.size() * 2);
    auto d_x = upload(x.data(), x.size() * 2);
    auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
    auto d_rn = upload(router_norm.data(), router_norm.size() * 4);
    auto d_en = upload(expert_norm.data(), expert_norm.size() * 4);
    LiteRtNvidiaMoeArena half_arena = {
        static_cast<const uint8_t*>(d_gate.get()),
        static_cast<const uint8_t*>(d_up.get()),
        static_cast<const uint8_t*>(d_down.get()),
        d_gate_s.get(),
        d_up_s.get(),
        d_down_s.get(),
        static_cast<const uint8_t*>(d_router.get()),
        d_router_s.get()};
    LiteRtNvidiaMoeArena compact_arena = half_arena;
    compact_arena.gate_scales = d_gate_q.get();
    compact_arena.up_scales = d_up_q.get();
    compact_arena.down_scales = d_down_q.get();
    compact_arena.gate_scale_max = d_gate_m.get();
    compact_arena.up_scale_max = d_up_m.get();
    compact_arena.down_scale_max = d_down_m.get();
    compact_arena.compact_scales = 1;
    const size_t out_bytes = static_cast<size_t>(rows) * dim * 2;
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_out_half = AllocateCuda(out_bytes);
    auto d_out_compact = AllocateCuda(out_bytes);
    for (const auto& [arena, out] :
         {std::make_pair(&half_arena, d_out_half.get()),
          std::make_pair(&compact_arena, d_out_compact.get())}) {
      ASSERT_EQ(
          LiteRtNvidiaLaunchMoeInt4BlockFused(
              &shape, arena, d_x.get(), static_cast<const float*>(d_es.get()),
              static_cast<const float*>(d_rn.get()), 0.6f,
              static_cast<const float*>(d_en.get()), 1e-6f, /*renormalize=*/1,
              d_ws.get(), out, nullptr),
          cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    std::vector<uint16_t> half_out(x.size()), compact_out(x.size());
    ASSERT_EQ(cudaMemcpy(half_out.data(), d_out_half.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(compact_out.data(), d_out_compact.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    double squared = 0.0, reference = 0.0, worst = 0.0;
    int mismatches = 0;
    for (size_t i = 0; i < half_out.size(); ++i) {
      const double a = Bf16BitsToFloat(half_out[i]),
                   b = Bf16BitsToFloat(compact_out[i]);
      const double error = std::fabs(a - b);
      squared += error * error;
      reference += a * a;
      worst = std::max(worst, error);
      if (error > 2e-2 + 2e-2 * std::fabs(a)) ++mismatches;
    }
    EXPECT_EQ(mismatches, 0) << "rows " << rows << " worst " << worst;
    EXPECT_LT(std::sqrt(squared / std::max(reference, 1e-12)), 1e-2)
        << "rows " << rows;
  }
}

// The rows of an expert piece from the model's order (row channel * experts
// + expert) to expert-major order (row expert * channels + channel).
template <typename T>
std::vector<T> ExpertMajorRows(const std::vector<T>& model, int experts,
                               int channels) {
  const size_t row = model.size() / (static_cast<size_t>(experts) * channels);
  std::vector<T> ordered(model.size());
  for (size_t c = 0; c < static_cast<size_t>(channels); ++c) {
    for (size_t e = 0; e < static_cast<size_t>(experts); ++e) {
      std::copy_n(model.begin() + (c * experts + e) * row, row,
                  ordered.begin() + (e * channels + c) * row);
    }
  }
  return ordered;
}

// The loader's kernel that takes the rows of a projection from the model's
// order to an expert-major arena, a few channels at a time.
TEST(Int4BlockGemvTest, MoeExpertRowsMatchTheHostPermutation) {
  struct Case {
    int experts;
    int channels;
    int row_bytes;
  };
  for (const Case& c : {Case{128, 704, 1408}, Case{5, 96, 64}, Case{1, 7, 16},
                        Case{16, 1, 48}}) {
    SCOPED_TRACE(::testing::Message() << c.experts << " experts, " << c.channels
                                      << " channels of " << c.row_bytes);
    std::vector<uint8_t> model(static_cast<size_t>(c.experts) * c.channels *
                               c.row_bytes);
    uint32_t state = 12345u + c.experts;
    for (uint8_t& byte : model) {
      state = state * 1664525u + 1013904223u;
      byte = static_cast<uint8_t>(state >> 24);
    }
    const std::vector<uint8_t> expected =
        ExpertMajorRows(model, c.experts, c.channels);
    auto d_major = AllocateCuda(model.size());
    ASSERT_EQ(cudaMemset(d_major.get(), 0xee, model.size()), cudaSuccess);
    // In chunks of uneven sizes, each from a scratch copy of its rows.
    const size_t channel_bytes = static_cast<size_t>(c.experts) * c.row_bytes;
    for (int first = 0, n = 1; first < c.channels; first += n, n = n * 3 + 1) {
      const int channels = std::min(n, c.channels - first);
      auto d_rows = AllocateCuda(channels * channel_bytes);
      ASSERT_EQ(cudaMemcpy(d_rows.get(), model.data() + first * channel_bytes,
                           channels * channel_bytes, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchMoeExpertRows(d_rows.get(), d_major.get(),
                                                first, channels, c.experts,
                                                c.channels, c.row_bytes,
                                                /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    std::vector<uint8_t> actual(model.size());
    ASSERT_EQ(cudaMemcpy(actual.data(), d_major.get(), actual.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(actual == expected);
  }
  uint8_t byte = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchMoeExpertRows(&byte, &byte, 0, 1, 4, 8,
                                            /*row_bytes=*/24, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeExpertRows(&byte, &byte, /*first_channel=*/6,
                                            /*channels=*/3, 4, 8, 16, nullptr),
            cudaErrorInvalidValue);
}

// An expert-major arena gives the bits of the model's order: the kernels
// read the same rows from other places. One row, a verify step's rows and
// prefill's grouped GEMMs, FP16 and compact scales.
TEST(Int4BlockGemvTest, MoeExpertMajorMatchesTheModelsOrder) {
  for (const int rows : {1, 5, 8, 130, 256}) {
    for (const bool compact : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " compact=" << compact);
      const LiteRtNvidiaMoeShape shape = {rows, 4, 12, 704, 128, 1};
      const int experts = shape.experts, dim = shape.model_dim,
                hidden = shape.hidden_dim;
      ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));
      const std::vector<uint8_t> gate_w =
          MakeInt4Weights(hidden * experts, dim, 5);
      const std::vector<uint8_t> up_w =
          MakeInt4Weights(hidden * experts, dim, 9);
      const std::vector<uint8_t> down_w =
          MakeInt4Weights(dim * experts, hidden, 13);
      const std::vector<uint16_t> gate_s = MakeScales(hidden * experts, dim, 5);
      const std::vector<uint16_t> up_s = MakeScales(hidden * experts, dim, 9);
      const std::vector<uint16_t> down_s =
          MakeScales(dim * experts, hidden, 13);
      // Compact: per row the FP16 maximum and a byte per block.
      const auto compact_of =
          [](const std::vector<uint16_t>& halves, int row_blocks,
             std::vector<uint8_t>* fractions, std::vector<uint16_t>* maxima) {
            const size_t n_rows = halves.size() / row_blocks;
            fractions->resize(halves.size());
            maxima->resize(n_rows);
            std::vector<float> row(row_blocks);
            for (size_t r = 0; r < n_rows; ++r) {
              for (int b = 0; b < row_blocks; ++b) {
                row[b] = HalfBitsToFloat(halves[r * row_blocks + b]);
              }
              LiteRtNvidiaCompactScaleRow(row.data(), row_blocks,
                                          fractions->data() + r * row_blocks,
                                          maxima->data() + r);
            }
          };
      std::vector<uint8_t> gate_q, up_q, down_q;
      std::vector<uint16_t> gate_m, up_m, down_m;
      compact_of(gate_s, dim / 32, &gate_q, &gate_m);
      compact_of(up_s, dim / 32, &up_q, &up_m);
      compact_of(down_s, hidden / 32, &down_q, &down_m);
      std::vector<uint16_t> x(static_cast<size_t>(rows) * dim);
      for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < dim; ++i) {
          x[static_cast<size_t>(r) * dim + i] = FloatToBf16Bits(
              static_cast<float>((i * 13 + r * 7) % 97 - 48) / 29.0f);
        }
      }
      std::vector<int32_t> indices(static_cast<size_t>(rows) * shape.top_k);
      std::vector<float> weights(indices.size());
      for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < shape.top_k; ++j) {
          indices[static_cast<size_t>(r) * shape.top_k + j] =
              (r * 5 + j * 3 + r / 7) % experts;
          weights[static_cast<size_t>(r) * shape.top_k + j] =
              0.05f + 0.1f * static_cast<float>((r + 2 * j) % 7);
        }
      }
      std::vector<float> expert_scale(experts);
      for (int e = 0; e < experts; ++e) expert_scale[e] = 0.98f + 0.0005f * e;
      const auto upload = [](const void* data, size_t bytes) {
        auto device = AllocateCuda(bytes);
        EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
        return device;
      };
      auto d_x = upload(x.data(), x.size() * 2);
      auto d_idx = upload(indices.data(), indices.size() * 4);
      auto d_w = upload(weights.data(), weights.size() * 4);
      auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
      auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
      const size_t out_bytes = static_cast<size_t>(rows) * dim * 2;
      std::vector<uint16_t> outputs[2];
      for (const int by_expert : {0, 1}) {
        const auto rows_of = [&](const auto& model, int channels) {
          const auto ordered = by_expert != 0
                                   ? ExpertMajorRows(model, experts, channels)
                                   : model;
          return upload(ordered.data(), ordered.size() * sizeof(ordered[0]));
        };
        auto d_gate = rows_of(gate_w, hidden);
        auto d_up = rows_of(up_w, hidden);
        auto d_down = rows_of(down_w, dim);
        auto d_gate_s =
            compact ? rows_of(gate_q, hidden) : rows_of(gate_s, hidden);
        auto d_up_s = compact ? rows_of(up_q, hidden) : rows_of(up_s, hidden);
        auto d_down_s = compact ? rows_of(down_q, dim) : rows_of(down_s, dim);
        auto d_gate_m = rows_of(gate_m, hidden);
        auto d_up_m = rows_of(up_m, hidden);
        auto d_down_m = rows_of(down_m, dim);
        LiteRtNvidiaMoeArena arena = {static_cast<const uint8_t*>(d_gate.get()),
                                      static_cast<const uint8_t*>(d_up.get()),
                                      static_cast<const uint8_t*>(d_down.get()),
                                      d_gate_s.get(),
                                      d_up_s.get(),
                                      d_down_s.get()};
        if (compact) {
          arena.gate_scale_max = d_gate_m.get();
          arena.up_scale_max = d_up_m.get();
          arena.down_scale_max = d_down_m.get();
          arena.compact_scales = 1;
        }
        arena.expert_major = by_expert;
        auto d_out = AllocateCuda(out_bytes);
        ASSERT_EQ(LiteRtNvidiaLaunchMoeInt4Block(
                      &shape, &arena, d_x.get(),
                      static_cast<const int32_t*>(d_idx.get()),
                      static_cast<const float*>(d_w.get()),
                      static_cast<const float*>(d_es.get()), d_ws.get(),
                      d_out.get(), /*stream=*/nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        outputs[by_expert].resize(out_bytes / 2);
        ASSERT_EQ(cudaMemcpy(outputs[by_expert].data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      EXPECT_TRUE(outputs[0] == outputs[1]);
      // Not a trivial agreement: the outputs are not all zero.
      EXPECT_NE(std::count(outputs[0].begin(), outputs[0].end(), 0),
                static_cast<ptrdiff_t>(outputs[0].size()));
    }
  }
}

// A verify step's rows grouped by expert (LiteRtNvidiaMoeArena::group_rows)
// agree with one launch block per routed pair to the outputs' rounding (the
// groups multiply on the tensor cores): the plain launch over routings with
// experts shared between rows, an expert that fills more than one group and
// a pair without an expert; the fused launch, which then routes before it
// groups; and the layer block.
TEST(Int4BlockGemvTest, MoeGroupedRowsMatchTheirPairs) {
  const int top_k = 4, experts = 64, dim = 704, hidden = 128, dense_hidden = 96;
  const std::vector<uint8_t> gate_w = MakeInt4Weights(hidden * experts, dim, 5);
  const std::vector<uint8_t> up_w = MakeInt4Weights(hidden * experts, dim, 9);
  const std::vector<uint8_t> down_w =
      MakeInt4Weights(dim * experts, hidden, 13);
  const std::vector<uint8_t> router_w = MakeInt4Weights(experts, dim, 21);
  const std::vector<uint16_t> router_s = MakeScales(experts, dim, 21);
  const std::vector<uint8_t> dense_gu_w =
      MakeInt4Weights(2 * dense_hidden, dim, 33);
  const std::vector<uint16_t> dense_gu_s =
      MakeScales(2 * dense_hidden, dim, 33);
  const std::vector<uint8_t> dense_down_w =
      MakeInt4Weights(dim, dense_hidden, 37);
  const std::vector<uint16_t> dense_down_s = MakeScales(dim, dense_hidden, 37);
  // Compact expert scales: per row the FP16 maximum and a byte per block.
  const auto compact_of = [](const std::vector<uint16_t>& halves,
                             int row_blocks, std::vector<uint8_t>* fractions,
                             std::vector<uint16_t>* maxima) {
    const size_t n_rows = halves.size() / row_blocks;
    fractions->resize(halves.size());
    maxima->resize(n_rows);
    std::vector<float> row(row_blocks);
    for (size_t r = 0; r < n_rows; ++r) {
      for (int b = 0; b < row_blocks; ++b) {
        row[b] = HalfBitsToFloat(halves[r * row_blocks + b]);
      }
      LiteRtNvidiaCompactScaleRow(row.data(), row_blocks,
                                  fractions->data() + r * row_blocks,
                                  maxima->data() + r);
    }
  };
  std::vector<uint8_t> gate_q, up_q, down_q;
  std::vector<uint16_t> gate_m, up_m, down_m;
  compact_of(MakeScales(hidden * experts, dim, 5), dim / 32, &gate_q, &gate_m);
  compact_of(MakeScales(hidden * experts, dim, 9), dim / 32, &up_q, &up_m);
  compact_of(MakeScales(dim * experts, hidden, 13), hidden / 32, &down_q,
             &down_m);
  std::vector<float> router_norm(dim), expert_norm(dim), dense_norm(dim),
      dense_post(dim), moe_post(dim), sum_post(dim), expert_scale(experts);
  for (int i = 0; i < dim; ++i) {
    router_norm[i] = 0.7f + 0.0005f * (i % 61);
    expert_norm[i] = 1.1f - 0.0004f * (i % 53);
    dense_norm[i] = 0.9f + 0.0003f * (i % 47);
    dense_post[i] = 1.2f - 0.0006f * (i % 43);
    moe_post[i] = 0.8f + 0.0004f * (i % 41);
    sum_post[i] = 1.05f - 0.0002f * (i % 37);
  }
  for (int e = 0; e < experts; ++e) expert_scale[e] = 0.98f + 0.0003f * e;
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };
  auto d_router = upload(router_w.data(), router_w.size());
  auto d_router_s = upload(router_s.data(), router_s.size() * 2);
  auto d_dense_gu = upload(dense_gu_w.data(), dense_gu_w.size());
  auto d_dense_gu_s = upload(dense_gu_s.data(), dense_gu_s.size() * 2);
  auto d_dense_down = upload(dense_down_w.data(), dense_down_w.size());
  auto d_dense_down_s = upload(dense_down_s.data(), dense_down_s.size() * 2);
  auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
  auto d_rn = upload(router_norm.data(), router_norm.size() * 4);
  auto d_en = upload(expert_norm.data(), expert_norm.size() * 4);
  auto d_dn = upload(dense_norm.data(), dense_norm.size() * 4);
  auto d_dp = upload(dense_post.data(), dense_post.size() * 4);
  auto d_mp = upload(moe_post.data(), moe_post.size() * 4);
  auto d_sp = upload(sum_post.data(), sum_post.size() * 4);
  cudaStream_t main_stream = nullptr, side_stream = nullptr;
  cudaEvent_t fork = nullptr, join = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming),
            cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&join, cudaEventDisableTiming),
            cudaSuccess);
  for (const int by_expert : {0, 1}) {
    const auto rows_of = [&](const auto& model, int channels) {
      const auto ordered =
          by_expert != 0 ? ExpertMajorRows(model, experts, channels) : model;
      return upload(ordered.data(), ordered.size() * sizeof(ordered[0]));
    };
    auto d_gate = rows_of(gate_w, hidden);
    auto d_up = rows_of(up_w, hidden);
    auto d_down = rows_of(down_w, dim);
    auto d_gate_q = rows_of(gate_q, hidden);
    auto d_up_q = rows_of(up_q, hidden);
    auto d_down_q = rows_of(down_q, dim);
    auto d_gate_m = rows_of(gate_m, hidden);
    auto d_up_m = rows_of(up_m, hidden);
    auto d_down_m = rows_of(down_m, dim);
    LiteRtNvidiaMoeArena arena = {
        static_cast<const uint8_t*>(d_gate.get()),
        static_cast<const uint8_t*>(d_up.get()),
        static_cast<const uint8_t*>(d_down.get()),
        d_gate_q.get(),
        d_up_q.get(),
        d_down_q.get(),
        static_cast<const uint8_t*>(d_router.get()),
        d_router_s.get(),
        static_cast<const uint8_t*>(d_dense_gu.get()),
        d_dense_gu_s.get(),
        static_cast<const uint8_t*>(d_dense_down.get()),
        d_dense_down_s.get(),
        d_gate_m.get(),
        d_up_m.get(),
        d_down_m.get(),
        /*compact_scales=*/1,
        by_expert};
    for (const int rows : {2, 5, 8}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " expert_major=" << by_expert);
      const LiteRtNvidiaMoeShape shape = {rows, top_k, experts, dim, hidden, 1};
      const int pairs = rows * top_k;
      std::vector<uint16_t> x(static_cast<size_t>(rows) * dim);
      for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < dim; ++i) {
          x[static_cast<size_t>(r) * dim + i] = FloatToBf16Bits(
              static_cast<float>((i * 31 + r * 17) % 103 - 51) / 7.0f);
        }
      }
      // Slot 0 and 1 of every row go to expert 3 (16 pairs of it at 8 rows:
      // two groups), slot 2 to an expert rows share in threes, slot 3 to the
      // row's own; one pair has no expert.
      std::vector<int32_t> indices(pairs);
      std::vector<float> weights(pairs);
      for (int r = 0; r < rows; ++r) {
        indices[r * top_k + 0] = 3;
        indices[r * top_k + 1] = 3;
        indices[r * top_k + 2] = 10 + r / 3;
        indices[r * top_k + 3] = 20 + r;
        for (int j = 0; j < top_k; ++j) {
          weights[r * top_k + j] =
              0.05f + 0.1f * static_cast<float>((r + 2 * j) % 7);
        }
      }
      indices[pairs - 1] = -1;
      auto d_x = upload(x.data(), x.size() * 2);
      auto d_idx = upload(indices.data(), indices.size() * 4);
      auto d_w = upload(weights.data(), weights.size() * 4);
      const size_t workspace_bytes =
          LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, dense_hidden, 1);
      ASSERT_GE(workspace_bytes, LiteRtNvidiaMoeWorkspaceBytes(&shape));
      auto d_ws = AllocateCuda(workspace_bytes);
      const size_t out_bytes = static_cast<size_t>(rows) * dim * 2;
      const LiteRtNvidiaMoeBlockParams block = {
          dense_hidden,
          /*dense_gate=*/1,
          /*residual_multiplier=*/1.25f,
          static_cast<const float*>(d_dn.get()),
          static_cast<const float*>(d_dp.get()),
          static_cast<const float*>(d_mp.get()),
          static_cast<const float*>(d_sp.get()),
          side_stream,
          fork,
          join};
      // launch 0: plain, 1: fused routing, 2: the layer block.
      for (int launch = 0; launch < 3; ++launch) {
        SCOPED_TRACE(::testing::Message() << "launch " << launch);
        std::vector<uint16_t> outputs[2];
        for (const int grouped : {0, 1}) {
          arena.group_rows = grouped;
          auto d_out = AllocateCuda(out_bytes);
          cudaError_t status = cudaSuccess;
          if (launch == 0) {
            status = LiteRtNvidiaLaunchMoeInt4Block(
                &shape, &arena, d_x.get(),
                static_cast<const int32_t*>(d_idx.get()),
                static_cast<const float*>(d_w.get()),
                static_cast<const float*>(d_es.get()), d_ws.get(), d_out.get(),
                main_stream);
          } else if (launch == 1) {
            status = LiteRtNvidiaLaunchMoeInt4BlockFused(
                &shape, &arena, d_x.get(),
                static_cast<const float*>(d_es.get()),
                static_cast<const float*>(d_rn.get()), 0.6f,
                static_cast<const float*>(d_en.get()), 1e-6f,
                /*renormalize=*/1, d_ws.get(), d_out.get(), main_stream);
          } else {
            status = LiteRtNvidiaLaunchMoeLayerBlock(
                &shape, &arena, d_x.get(),
                static_cast<const float*>(d_es.get()),
                static_cast<const float*>(d_rn.get()), 0.6f,
                static_cast<const float*>(d_en.get()), 1e-6f,
                /*renormalize=*/1, &block, d_ws.get(), d_out.get(),
                main_stream);
          }
          ASSERT_EQ(status, cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          outputs[grouped].resize(out_bytes / 2);
          ASSERT_EQ(cudaMemcpy(outputs[grouped].data(), d_out.get(), out_bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
        }
        EXPECT_GE(ExpectBf16Close(outputs[0], outputs[1]), 0.9);
        EXPECT_NE(std::count(outputs[0].begin(), outputs[0].end(), 0),
                  static_cast<ptrdiff_t>(outputs[0].size()));
      }
    }
  }
  cudaEventDestroy(fork);
  cudaEventDestroy(join);
  cudaStreamDestroy(side_stream);
  cudaStreamDestroy(main_stream);
}

void HostRouteRow(const uint16_t* logits_row, int experts, int top_k,
                  bool renormalize, bool select_bf16_prob, int32_t* out_indices,
                  float* out_weights) {
  std::vector<float> vals(experts);
  float largest = -INFINITY;
  for (int e = 0; e < experts; ++e) {
    vals[e] = Bf16BitsToFloat(logits_row[e]);
    largest = std::max(largest, vals[e]);
  }
  float sum = 0.0f;
  for (int e = 0; e < experts; ++e) {
    vals[e] = std::exp(vals[e] - largest);
    sum += vals[e];
  }
  if (select_bf16_prob) {
    for (int e = 0; e < experts; ++e) {
      vals[e] = Bf16BitsToFloat(FloatToBf16Bits(vals[e] / sum));
    }
  }
  float chosen_sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    float best = -1.0f;
    int best_e = experts;
    for (int e = 0; e < experts; ++e) {
      if (vals[e] > best || (vals[e] == best && e < best_e)) {
        best = vals[e];
        best_e = e;
      }
    }
    const float prob = select_bf16_prob ? best : best / sum;
    chosen_sum += prob;
    out_indices[j] = best_e;
    out_weights[j] = prob;
    vals[best_e] = -1.0f;
  }
  if (renormalize) {
    if (select_bf16_prob) {
      const float denom = Bf16BitsToFloat(FloatToBf16Bits(chosen_sum));
      for (int j = 0; j < top_k; ++j) {
        out_weights[j] =
            denom > 0.0f
                ? Bf16BitsToFloat(FloatToBf16Bits(out_weights[j] / denom))
                : 0.0f;
      }
    } else {
      const float inv = chosen_sum > 0.0f ? 1.0f / chosen_sum : 0.0f;
      for (int j = 0; j < top_k; ++j) {
        out_weights[j] *= inv;
      }
    }
  }
}

TEST(Int4BlockGemvTest, MoeLogitsRoutedMatchesPlain) {
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };
  constexpr int kDim = 128;
  constexpr int kHidden = 64;
  constexpr int kTopK = 8;

  // 1. Validate invalid argument rejection.
  {
    const LiteRtNvidiaMoeShape shape = {1, kTopK, 64, kDim, kHidden, 3, 0};
    uint8_t dummy = 0;
    float f = 1.0f;
    const LiteRtNvidiaMoeArena arena = {&dummy, &dummy, &dummy,
                                        &dummy, &dummy, &dummy};
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(&shape, &arena, &dummy,
                                                   nullptr, 0, 64, 1, 1, &f,
                                                   &dummy, &dummy, nullptr),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(&shape, &arena, &dummy,
                                                   &dummy, -1, 64, 1, 1, &f,
                                                   &dummy, &dummy, nullptr),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(&shape, &arena, &dummy,
                                                   &dummy, 0, 63, 1, 1, &f,
                                                   &dummy, &dummy, nullptr),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(&shape, &arena, &dummy,
                                                   &dummy, 33, 96, 1, 1, &f,
                                                   &dummy, &dummy, nullptr),
              cudaErrorInvalidValue);
  }

  // 2. Parity across RouteRow<4> (64, 128), RouteRow<8> (256), and
  //    RouteRow<32> (320), decode / verify (grouped & ungrouped) / prefill,
  //    strided GEMV-group views, and both renormalize modes.
  struct Case {
    int rows;
    int experts;
    int offset;
    int stride;
    int group_rows;
    int renormalize;
    int select_bf16;
  };
  const std::vector<Case> cases = {
      {1, 64, 16, 112, 0, 1, 1},       {1, 128, 0, 128, 0, 0, 1},
      {1, 256, 1024, 1280, 0, 1, 1},   {2, 256, 1024, 1280, 0, 1, 1},
      {5, 256, 1024, 1280, 1, 1, 1},   {8, 320, 64, 448, 1, 1, 0},
      {128, 256, 1024, 1280, 0, 1, 1}, {128, 320, 0, 320, 0, 0, 1},
  };
  for (const Case& tc : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << tc.rows << " experts=" << tc.experts
                 << " offset=" << tc.offset << " stride=" << tc.stride
                 << " group=" << tc.group_rows << " renorm=" << tc.renormalize
                 << " bf16=" << tc.select_bf16);
    const LiteRtNvidiaMoeShape shape = {
        tc.rows, kTopK,      tc.experts,       kDim,
        kHidden, /*gate=*/3, /*unique_rows=*/1};
    ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));
    const std::vector<uint8_t> gate_w =
        MakeInt4Weights(kHidden * tc.experts, kDim, 11 + tc.experts);
    const std::vector<uint8_t> up_w =
        MakeInt4Weights(kHidden * tc.experts, kDim, 17 + tc.experts);
    const std::vector<uint8_t> down_w =
        MakeInt4Weights(kDim * tc.experts, kHidden, 23 + tc.experts);
    const std::vector<uint16_t> gate_s =
        MakeScales(kHidden * tc.experts, kDim, 11);
    const std::vector<uint16_t> up_s =
        MakeScales(kHidden * tc.experts, kDim, 17);
    const std::vector<uint16_t> down_s =
        MakeScales(kDim * tc.experts, kHidden, 23);

    auto compact_piece = [](const std::vector<uint16_t>& scales, int rows,
                            int blocks, std::vector<uint8_t>* frac,
                            std::vector<uint16_t>* max_h) {
      frac->resize(static_cast<size_t>(rows) * blocks);
      max_h->resize(rows);
      std::vector<float> row(blocks);
      for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
          row[b] = HalfBitsToFloat(scales[static_cast<size_t>(r) * blocks + b]);
        }
        LiteRtNvidiaCompactScaleRow(
            row.data(), blocks, frac->data() + static_cast<size_t>(r) * blocks,
            max_h->data() + r);
      }
    };
    std::vector<uint8_t> gate_q, up_q, down_q;
    std::vector<uint16_t> gate_m, up_m, down_m;
    compact_piece(gate_s, kHidden * tc.experts, kDim / 32, &gate_q, &gate_m);
    compact_piece(up_s, kHidden * tc.experts, kDim / 32, &up_q, &up_m);
    compact_piece(down_s, kDim * tc.experts, kHidden / 32, &down_q, &down_m);

    std::vector<uint16_t> x(static_cast<size_t>(tc.rows) * kDim);
    for (size_t i = 0; i < x.size(); ++i) {
      const int centered =
          static_cast<int>((i * 29 + static_cast<size_t>(tc.rows) * 13) % 97) -
          48;
      x[i] = FloatToBf16Bits(static_cast<float>(centered) / 16.0f);
    }
    std::vector<uint16_t> logits(static_cast<size_t>(tc.rows) * tc.stride,
                                 FloatToBf16Bits(99.0f));
    std::vector<int32_t> ref_indices(static_cast<size_t>(tc.rows) * kTopK);
    std::vector<float> ref_weights(static_cast<size_t>(tc.rows) * kTopK);
    for (int r = 0; r < tc.rows; ++r) {
      uint16_t* row_logits =
          logits.data() + static_cast<size_t>(r) * tc.stride + tc.offset;
      for (int e = 0; e < tc.experts; ++e) {
        // Distinct logits so host/device expf cannot straddle a tie boundary.
        const int perm = (e * 73 + r * 31 + 19) % tc.experts;
        row_logits[e] = FloatToBf16Bits(-3.0f + 6.0f * perm / tc.experts);
      }
      HostRouteRow(row_logits, tc.experts, kTopK, tc.renormalize != 0,
                   tc.select_bf16 != 0, ref_indices.data() + r * kTopK,
                   ref_weights.data() + r * kTopK);
    }
    std::vector<float> expert_scale(tc.experts);
    for (int e = 0; e < tc.experts; ++e) {
      expert_scale[e] = 0.5f + 0.004f * e;
    }

    auto d_gate = upload(gate_w.data(), gate_w.size());
    auto d_up = upload(up_w.data(), up_w.size());
    auto d_down = upload(down_w.data(), down_w.size());
    auto d_gate_q = upload(gate_q.data(), gate_q.size());
    auto d_up_q = upload(up_q.data(), up_q.size());
    auto d_down_q = upload(down_q.data(), down_q.size());
    auto d_gate_m = upload(gate_m.data(), gate_m.size() * 2);
    auto d_up_m = upload(up_m.data(), up_m.size() * 2);
    auto d_down_m = upload(down_m.data(), down_m.size() * 2);
    auto d_x = upload(x.data(), x.size() * 2);
    auto d_logits = upload(logits.data(), logits.size() * 2);
    auto d_idx = upload(ref_indices.data(), ref_indices.size() * 4);
    auto d_w = upload(ref_weights.data(), ref_weights.size() * 4);
    auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);

    LiteRtNvidiaMoeArena arena = {};
    arena.gate = static_cast<const uint8_t*>(d_gate.get());
    arena.up = static_cast<const uint8_t*>(d_up.get());
    arena.down = static_cast<const uint8_t*>(d_down.get());
    arena.gate_scales = d_gate_q.get();
    arena.up_scales = d_up_q.get();
    arena.down_scales = d_down_q.get();
    arena.gate_scale_max = d_gate_m.get();
    arena.up_scale_max = d_up_m.get();
    arena.down_scale_max = d_down_m.get();
    arena.compact_scales = 1;
    arena.group_rows = tc.group_rows;

    const size_t ws_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
    ASSERT_GT(ws_bytes, 0u);
    auto d_ws = AllocateCuda(ws_bytes);
    const size_t out_bytes = static_cast<size_t>(tc.rows) * kDim * 2;
    auto d_out_logits = AllocateCuda(out_bytes);
    auto d_out_plain = AllocateCuda(out_bytes);

    ASSERT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(
                  &shape, &arena, d_x.get(), d_logits.get(), tc.offset,
                  tc.stride, tc.renormalize, tc.select_bf16,
                  static_cast<const float*>(d_es.get()), d_ws.get(),
                  d_out_logits.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchMoeInt4Block(&shape, &arena, d_x.get(),
                                       static_cast<const int32_t*>(d_idx.get()),
                                       static_cast<const float*>(d_w.get()),
                                       static_cast<const float*>(d_es.get()),
                                       d_ws.get(), d_out_plain.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> got(out_bytes / 2), want(out_bytes / 2);
    ASSERT_EQ(cudaMemcpy(got.data(), d_out_logits.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(want.data(), d_out_plain.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(got, want);
    double energy = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      const float value = Bf16BitsToFloat(got[i]);
      ASSERT_TRUE(std::isfinite(value)) << i;
      energy += std::fabs(value);
    }
    EXPECT_GT(energy, 1e-2);
    EXPECT_LT(energy, 1e6 * tc.rows);
  }

  // 3. Crafted BF16 softmax tie: expert 20 has 1 BF16 ULP higher logit than
  //    expert 10, so FP32 softmax orders 20 > 10, but both round to the exact
  //    same BF16 probability (0x3a03), so select_bf16_prob=1 must pick lower
  //    index 10.
  {
    constexpr int kExperts = 256;
    const LiteRtNvidiaMoeShape shape = {1,       kTopK, kExperts, kDim,
                                        kHidden, 3,     0};
    const std::vector<uint8_t> gate_w =
        MakeInt4Weights(kHidden * kExperts, kDim, 41);
    const std::vector<uint8_t> up_w =
        MakeInt4Weights(kHidden * kExperts, kDim, 43);
    const std::vector<uint8_t> down_w =
        MakeInt4Weights(kDim * kExperts, kHidden, 47);
    const std::vector<uint16_t> gate_s =
        MakeScales(kHidden * kExperts, kDim, 41);
    const std::vector<uint16_t> up_s = MakeScales(kHidden * kExperts, kDim, 43);
    const std::vector<uint16_t> down_s =
        MakeScales(kDim * kExperts, kHidden, 47);

    std::vector<uint16_t> x(kDim);
    for (int i = 0; i < kDim; ++i) {
      x[i] = FloatToBf16Bits(0.25f * static_cast<float>((i % 7) - 3));
    }
    std::vector<uint16_t> logits(kExperts, FloatToBf16Bits(-10.0f));
    for (int e = 0; e < 7; ++e) logits[e] = FloatToBf16Bits(6.0f - 0.1f * e);
    logits[10] = 0x3d88u;  // 0.06640625f
    logits[20] = 0x3d89u;  // 0.06689453125f (~0.049% higher -> BF16 0x3a03)

    std::vector<int32_t> idx_bf16(kTopK), idx_fp32(kTopK);
    std::vector<float> w_bf16(kTopK), w_fp32(kTopK);
    HostRouteRow(logits.data(), kExperts, kTopK, true, true, idx_bf16.data(),
                 w_bf16.data());
    HostRouteRow(logits.data(), kExperts, kTopK, true, false, idx_fp32.data(),
                 w_fp32.data());
    ASSERT_EQ(idx_bf16[7], 10);
    ASSERT_EQ(idx_fp32[7], 20);

    std::vector<float> expert_scale(kExperts, 1.0f);
    expert_scale[10] = 8.0f;
    expert_scale[20] = -8.0f;

    auto d_gate = upload(gate_w.data(), gate_w.size());
    auto d_up = upload(up_w.data(), up_w.size());
    auto d_down = upload(down_w.data(), down_w.size());
    auto d_gate_s = upload(gate_s.data(), gate_s.size() * 2);
    auto d_up_s = upload(up_s.data(), up_s.size() * 2);
    auto d_down_s = upload(down_s.data(), down_s.size() * 2);
    auto d_x = upload(x.data(), x.size() * 2);
    auto d_logits = upload(logits.data(), logits.size() * 2);
    auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
    auto d_idx_bf16 = upload(idx_bf16.data(), idx_bf16.size() * 4);
    auto d_w_bf16 = upload(w_bf16.data(), w_bf16.size() * 4);
    auto d_idx_fp32 = upload(idx_fp32.data(), idx_fp32.size() * 4);
    auto d_w_fp32 = upload(w_fp32.data(), w_fp32.size() * 4);

    LiteRtNvidiaMoeArena arena = {};
    arena.gate = static_cast<const uint8_t*>(d_gate.get());
    arena.up = static_cast<const uint8_t*>(d_up.get());
    arena.down = static_cast<const uint8_t*>(d_down.get());
    arena.gate_scales = d_gate_s.get();
    arena.up_scales = d_up_s.get();
    arena.down_scales = d_down_s.get();

    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    const size_t out_bytes = kDim * 2;
    auto d_out = AllocateCuda(out_bytes);
    auto run_logits = [&](int select_bf16) {
      EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(
                    &shape, &arena, d_x.get(), d_logits.get(), 0, kExperts,
                    /*renormalize=*/1, select_bf16,
                    static_cast<const float*>(d_es.get()), d_ws.get(),
                    d_out.get(), nullptr),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> out(kDim);
      EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      return out;
    };
    auto run_plain = [&](const void* idx, const void* w) {
      EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4Block(
                    &shape, &arena, d_x.get(), static_cast<const int32_t*>(idx),
                    static_cast<const float*>(w),
                    static_cast<const float*>(d_es.get()), d_ws.get(),
                    d_out.get(), nullptr),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> out(kDim);
      EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      return out;
    };
    const auto got_bf16 = run_logits(1);
    const auto want_bf16 = run_plain(d_idx_bf16.get(), d_w_bf16.get());
    const auto got_fp32 = run_logits(0);
    const auto want_fp32 = run_plain(d_idx_fp32.get(), d_w_fp32.get());
    EXPECT_EQ(got_bf16, want_bf16);
    EXPECT_EQ(got_fp32, want_fp32);
    EXPECT_NE(got_bf16, got_fp32);
  }
}

// Prefill MoE with valid-row-group gating and 64-row device-resident tiling:
// small-count experts, odd expert counts whose 64-row tile bound pads up to an
// even count, explicit per-expert counts spanning every 16-row group boundary
// (0, 1, 16, 17, 32, 33, 48, 49, 64, 65, 80), and a 4 KiB workspace guard band
// all match the host-memory 128-row path bit-for-bit and the CPU reference.
TEST(Int4BlockGemvTest, MoePrefillRowGatingAndCompactTilesMatchReference) {
  // Odd expert counts (3 and 5 -> odd raw 64-row tile count rounded to even)
  // and small-count experts (16 experts, 64 and 96 rows -> 16..24 avg rows per
  // expert): checked against CPU reference, 4 KiB guard band, and bit-for-bit
  // against the 128-row host-memory path.
  const MoeCase cases[] = {
      {40, 2, 3, 256, 64, 1, 0},   {40, 2, 3, 256, 64, 3, 1},
      {64, 2, 5, 256, 128, 3, 0},  {33, 3, 5, 256, 64, 2, 2},
      {64, 4, 16, 256, 128, 3, 0}, {64, 4, 16, 256, 128, 1, 2},
      {96, 4, 16, 512, 128, 3, 0},
  };
  for (const MoeCase& c : cases) {
    // RunMoeCase verifies CPU reference and a 4 KiB workspace guard band.
    RunMoeCase(c, /*unique_rows=*/true);
    if (::testing::Test::HasFatalFailure()) return;
    std::vector<uint16_t> dev_unique, dev_ahead, host_unique;
    RunMoeCase(c, /*unique_rows=*/true, &dev_unique);
    RunMoeCase(c, /*unique_rows=*/false, &dev_ahead);
    MoeCase host = c;
    host.host_memory = 1;
    RunMoeCase(host, /*unique_rows=*/true, &host_unique);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(dev_unique, host_unique)
        << "rows=" << c.rows << " experts=" << c.experts;
    EXPECT_EQ(dev_ahead, host_unique)
        << "rows=" << c.rows << " experts=" << c.experts;
  }

  // Custom skewed routing hitting exact per-expert row counts across all four
  // 16-row groups and split 64-row tiles: 0, 1, 16, 17, 32, 33, 48, 49, 64,
  // 65, 80 (plus remaining pairs on experts 11..15).
  constexpr int kRows = 128;
  constexpr int kTopK = 4;
  constexpr int kExperts = 16;
  constexpr int kDim = 256;
  constexpr int kHidden = 128;
  const int target_counts[kExperts] = {0,  1,  16, 17, 32, 33, 48, 49,
                                       64, 65, 80, 15, 25, 31, 18, 18};
  std::vector<int32_t> flat_experts;
  flat_experts.reserve(kRows * kTopK);
  for (int e = 0; e < kExperts; ++e) {
    for (int i = 0; i < target_counts[e]; ++i) flat_experts.push_back(e);
  }
  ASSERT_EQ(static_cast<int>(flat_experts.size()), kRows * kTopK);
  std::vector<int32_t> indices(kRows * kTopK);
  std::vector<float> weights(kRows * kTopK);
  for (int i = 0; i < kRows * kTopK; ++i) {
    // Permute pair order deterministically so tokens mix across experts.
    const int dst = (i * 37 + 11) % (kRows * kTopK);
    indices[dst] = flat_experts[i];
    weights[dst] = 0.05f + 0.07f * static_cast<float>(dst % 9);
  }

  const std::vector<uint8_t> gate_w =
      MakeInt4Weights(kHidden * kExperts, kDim, 31);
  const std::vector<uint8_t> up_w =
      MakeInt4Weights(kHidden * kExperts, kDim, 37);
  const std::vector<uint8_t> down_w =
      MakeInt4Weights(kDim * kExperts, kHidden, 41);
  const std::vector<uint16_t> gate_s = MakeScales(kHidden * kExperts, kDim, 31);
  const std::vector<uint16_t> up_s = MakeScales(kHidden * kExperts, kDim, 37);
  const std::vector<uint16_t> down_s = MakeScales(kDim * kExperts, kHidden, 41);
  std::vector<uint16_t> x(static_cast<size_t>(kRows) * kDim);
  for (size_t i = 0; i < x.size(); ++i) {
    const int centered = static_cast<int>((i * 19 + 5) % 97) - 48;
    x[i] = FloatToBf16Bits(static_cast<float>(centered) / 24.0f);
  }
  std::vector<float> expert_scale(kExperts);
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.9f + 0.01f * e;

  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };
  auto d_gate = upload(gate_w.data(), gate_w.size());
  auto d_up = upload(up_w.data(), up_w.size());
  auto d_down = upload(down_w.data(), down_w.size());
  auto d_gate_s = upload(gate_s.data(), gate_s.size() * 2);
  auto d_up_s = upload(up_s.data(), up_s.size() * 2);
  auto d_down_s = upload(down_s.data(), down_s.size() * 2);
  auto d_x = upload(x.data(), x.size() * 2);
  auto d_idx = upload(indices.data(), indices.size() * 4);
  auto d_w = upload(weights.data(), weights.size() * 4);
  auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);

  auto run = [&](int unique_rows, int host_memory) {
    const LiteRtNvidiaMoeShape shape = {kRows,   kTopK, kExperts,   kDim,
                                        kHidden, 3,     unique_rows};
    const size_t ws_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
    EXPECT_GT(ws_bytes, 0u);
    constexpr size_t kGuard = 4096;
    auto d_ws = AllocateCuda(ws_bytes + kGuard);
    EXPECT_EQ(
        cudaMemset(static_cast<char*>(d_ws.get()) + ws_bytes, 0xa5, kGuard),
        cudaSuccess);
    const size_t out_bytes = static_cast<size_t>(kRows) * kDim * 2;
    auto d_out = AllocateCuda(out_bytes);
    LiteRtNvidiaMoeArena arena = {static_cast<const uint8_t*>(d_gate.get()),
                                  static_cast<const uint8_t*>(d_up.get()),
                                  static_cast<const uint8_t*>(d_down.get()),
                                  d_gate_s.get(),
                                  d_up_s.get(),
                                  d_down_s.get()};
    arena.host_memory = host_memory;
    EXPECT_EQ(
        LiteRtNvidiaLaunchMoeInt4Block(&shape, &arena, d_x.get(),
                                       static_cast<const int32_t*>(d_idx.get()),
                                       static_cast<const float*>(d_w.get()),
                                       static_cast<const float*>(d_es.get()),
                                       d_ws.get(), d_out.get(), nullptr),
        cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint8_t> guard(kGuard);
    EXPECT_EQ(cudaMemcpy(guard.data(),
                         static_cast<const char*>(d_ws.get()) + ws_bytes,
                         kGuard, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
              static_cast<std::ptrdiff_t>(kGuard))
        << "workspace guard overwritten";
    std::vector<uint16_t> out(static_cast<size_t>(kRows) * kDim);
    EXPECT_EQ(
        cudaMemcpy(out.data(), d_out.get(), out_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    return out;
  };
  const auto host_ref = run(/*unique_rows=*/1, /*host_memory=*/1);
  const auto dev_unique = run(/*unique_rows=*/1, /*host_memory=*/0);
  const auto dev_ahead = run(/*unique_rows=*/0, /*host_memory=*/0);
  EXPECT_EQ(dev_unique, host_ref);
  EXPECT_EQ(dev_ahead, host_ref);
  double energy = 0.0;
  for (size_t i = 0; i < dev_unique.size(); ++i) {
    const float value = Bf16BitsToFloat(dev_unique[i]);
    ASSERT_TRUE(std::isfinite(value)) << i;
    energy += std::fabs(value);
  }
  EXPECT_GT(energy, 1e-2);
  EXPECT_LT(energy, 1e6 * kRows);
}

// Verifies MoE decode & verify optimizations (`LITERT_NVIDIA_MOE_DECODE_OPT`)
// are 100% bit-exact (`memcmp == 0`) against the baseline (`=0`) across
// [2816, 704, 128, 8, 2112] LayerBlock (`rows=1`, `SlotRows rows=5`,
// `GroupsRows rows=5`), Fused (`rows=1`), and Logits-routed (`rows=1`).
TEST(Int4BlockGemvTest, MoeDecodeOptBitExactWithSwitchOnAndOff) {
  const auto compact_of = [](const std::vector<uint16_t>& halves,
                             int row_blocks, std::vector<uint8_t>* fractions,
                             std::vector<uint16_t>* maxima) {
    const size_t n_rows = halves.size() / row_blocks;
    fractions->resize(halves.size());
    maxima->resize(n_rows);
    std::vector<float> row(row_blocks);
    for (size_t r = 0; r < n_rows; ++r) {
      for (int b = 0; b < row_blocks; ++b) {
        row[b] = HalfBitsToFloat(halves[r * row_blocks + b]);
      }
      LiteRtNvidiaCompactScaleRow(row.data(), row_blocks,
                                  fractions->data() + r * row_blocks,
                                  maxima->data() + r);
    }
  };
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };

  constexpr int kExperts = 128, kTopK = 8, kDim = 2816, kHidden = 704,
                kDenseHidden = 2112;
  const std::vector<uint8_t> gate_w =
      MakeInt4Weights(kHidden * kExperts, kDim, 7);
  const std::vector<uint8_t> up_w =
      MakeInt4Weights(kHidden * kExperts, kDim, 11);
  const std::vector<uint8_t> down_w =
      MakeInt4Weights(kDim * kExperts, kHidden, 13);
  std::vector<uint8_t> gate_q, up_q, down_q;
  std::vector<uint16_t> gate_m, up_m, down_m;
  compact_of(MakeScales(kHidden * kExperts, kDim, 7), kDim / 32, &gate_q,
             &gate_m);
  compact_of(MakeScales(kHidden * kExperts, kDim, 11), kDim / 32, &up_q, &up_m);
  compact_of(MakeScales(kDim * kExperts, kHidden, 13), kHidden / 32, &down_q,
             &down_m);
  const std::vector<uint8_t> router_w = MakeInt4Weights(kExperts, kDim, 17);
  const std::vector<uint16_t> router_s = MakeScales(kExperts, kDim, 17);
  const std::vector<uint8_t> dense_gu_w =
      MakeInt4Weights(2 * kDenseHidden, kDim, 19);
  const std::vector<uint16_t> dense_gu_s =
      MakeScales(2 * kDenseHidden, kDim, 19);
  const std::vector<uint8_t> dense_down_w =
      MakeInt4Weights(kDim, kDenseHidden, 23);
  const std::vector<uint16_t> dense_down_s = MakeScales(kDim, kDenseHidden, 23);

  std::vector<float> router_norm(kDim), expert_norm(kDim), dense_norm(kDim),
      dense_post(kDim), moe_post(kDim), sum_post(kDim), expert_scale(kExperts);
  for (int i = 0; i < kDim; ++i) {
    router_norm[i] = 0.7f + 0.0004f * (i % 61);
    expert_norm[i] = 1.1f - 0.0003f * (i % 53);
    dense_norm[i] = 0.9f + 0.0002f * (i % 47);
    dense_post[i] = 1.2f - 0.0005f * (i % 43);
    moe_post[i] = 0.8f + 0.0003f * (i % 41);
    sum_post[i] = 1.05f - 0.0002f * (i % 37);
  }
  for (int e = 0; e < kExperts; ++e) expert_scale[e] = 0.95f + 0.001f * e;

  auto d_gate =
      upload(ExpertMajorRows(gate_w, kExperts, kHidden).data(), gate_w.size());
  auto d_up =
      upload(ExpertMajorRows(up_w, kExperts, kHidden).data(), up_w.size());
  auto d_down =
      upload(ExpertMajorRows(down_w, kExperts, kDim).data(), down_w.size());
  auto d_gate_q =
      upload(ExpertMajorRows(gate_q, kExperts, kHidden).data(), gate_q.size());
  auto d_up_q =
      upload(ExpertMajorRows(up_q, kExperts, kHidden).data(), up_q.size());
  auto d_down_q =
      upload(ExpertMajorRows(down_q, kExperts, kDim).data(), down_q.size());
  auto d_gate_m = upload(ExpertMajorRows(gate_m, kExperts, kHidden).data(),
                         gate_m.size() * 2);
  auto d_up_m =
      upload(ExpertMajorRows(up_m, kExperts, kHidden).data(), up_m.size() * 2);
  auto d_down_m =
      upload(ExpertMajorRows(down_m, kExperts, kDim).data(), down_m.size() * 2);
  auto d_router = upload(router_w.data(), router_w.size());
  auto d_router_s = upload(router_s.data(), router_s.size() * 2);
  auto d_dense_gu = upload(dense_gu_w.data(), dense_gu_w.size());
  auto d_dense_gu_s = upload(dense_gu_s.data(), dense_gu_s.size() * 2);
  auto d_dense_down = upload(dense_down_w.data(), dense_down_w.size());
  auto d_dense_down_s = upload(dense_down_s.data(), dense_down_s.size() * 2);
  auto d_es = upload(expert_scale.data(), expert_scale.size() * 4);
  auto d_rn = upload(router_norm.data(), router_norm.size() * 4);
  auto d_en = upload(expert_norm.data(), expert_norm.size() * 4);
  auto d_dn = upload(dense_norm.data(), dense_norm.size() * 4);
  auto d_dp = upload(dense_post.data(), dense_post.size() * 4);
  auto d_mp = upload(moe_post.data(), moe_post.size() * 4);
  auto d_sp = upload(sum_post.data(), sum_post.size() * 4);

  cudaStream_t main_stream = nullptr, side_stream = nullptr;
  cudaEvent_t fork = nullptr, join = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming),
            cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&join, cudaEventDisableTiming),
            cudaSuccess);
  const LiteRtNvidiaMoeBlockParams block = {
      kDenseHidden,
      /*dense_gate=*/1,
      1.15f,
      static_cast<const float*>(d_dn.get()),
      static_cast<const float*>(d_dp.get()),
      static_cast<const float*>(d_mp.get()),
      static_cast<const float*>(d_sp.get()),
      side_stream,
      fork,
      join};
  const LiteRtNvidiaMoeArena arena = {
      static_cast<const uint8_t*>(d_gate.get()),
      static_cast<const uint8_t*>(d_up.get()),
      static_cast<const uint8_t*>(d_down.get()),
      d_gate_q.get(),
      d_up_q.get(),
      d_down_q.get(),
      static_cast<const uint8_t*>(d_router.get()),
      d_router_s.get(),
      static_cast<const uint8_t*>(d_dense_gu.get()),
      d_dense_gu_s.get(),
      static_cast<const uint8_t*>(d_dense_down.get()),
      d_dense_down_s.get(),
      d_gate_m.get(),
      d_up_m.get(),
      d_down_m.get(),
      /*compact_scales=*/1,
      /*expert_major=*/1,
      /*group_rows=*/1};

  std::vector<uint16_t> x(5 * kDim);
  for (int r = 0; r < 5; ++r) {
    for (int i = 0; i < kDim; ++i) {
      x[static_cast<size_t>(r) * kDim + i] = FloatToBf16Bits(
          static_cast<float>((i * 31 + r * 17) % 103 - 51) / 11.0f);
    }
  }
  auto d_x = upload(x.data(), x.size() * 2);

  constexpr int kOffset = 16, kStride = 160;
  std::vector<uint16_t> logits(5 * kStride, FloatToBf16Bits(25.0f));
  for (int r = 0; r < 5; ++r) {
    for (int e = 0; e < kExperts; ++e) {
      logits[static_cast<size_t>(r) * kStride + kOffset + e] = FloatToBf16Bits(
          -2.0f +
          4.0f * static_cast<float>((e * 29 + r * 13) % kExperts) / kExperts);
    }
  }
  auto d_logits = upload(logits.data(), logits.size() * 2);

  enum class Mode {
    kBlock1,
    kBlock5Group,
    kBlock5Slot,
    kFused1,
    kFused5,
    kLogits1
  };
  std::vector<uint16_t> slot5_on;
  std::vector<uint16_t> block1_on;
  for (const Mode mode : {Mode::kBlock1, Mode::kBlock5Group, Mode::kBlock5Slot,
                          Mode::kFused1, Mode::kFused5, Mode::kLogits1}) {
    const int rows = (mode == Mode::kBlock5Group || mode == Mode::kBlock5Slot ||
                      mode == Mode::kFused5)
                         ? 5
                         : 1;
    const LiteRtNvidiaMoeShape shape = {rows, kTopK,   kExperts,
                                        kDim, kHidden, 1};
    const size_t ws_bytes =
        mode == Mode::kFused5
            ? LiteRtNvidiaMoeWorkspaceBytes(&shape)
            : LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, kDenseHidden, 1);
    ASSERT_GT(ws_bytes, 0u);
    constexpr size_t kGuard = 4096;
    auto d_ws = AllocateCuda(ws_bytes + kGuard);
    const size_t out_bytes = static_cast<size_t>(rows) * kDim * 2;
    auto d_out = AllocateCuda(out_bytes);
    std::vector<uint16_t> outputs[2];
    for (const int opt : {0, 1}) {
      ScopedMoeDecodeOptOverride opt_guard(opt);
      ASSERT_EQ(
          cudaMemset(static_cast<char*>(d_ws.get()) + ws_bytes, 0xa5, kGuard),
          cudaSuccess);
      ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
      cudaError_t status = cudaErrorInvalidValue;
      if (mode == Mode::kBlock1 || mode == Mode::kBlock5Group) {
        status = LiteRtNvidiaLaunchMoeLayerBlock(
            &shape, &arena, d_x.get(), static_cast<const float*>(d_es.get()),
            static_cast<const float*>(d_rn.get()), 0.6f,
            static_cast<const float*>(d_en.get()), 1e-6f, /*renormalize=*/1,
            &block, d_ws.get(), d_out.get(), main_stream);
      } else if (mode == Mode::kBlock5Slot) {
        status = LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
            &shape, &arena, d_x.get(), static_cast<const float*>(d_es.get()),
            static_cast<const float*>(d_rn.get()), 0.6f,
            static_cast<const float*>(d_en.get()), 1e-6f, /*renormalize=*/1,
            &block, d_ws.get(), d_out.get(), main_stream);
      } else if (mode == Mode::kFused1 || mode == Mode::kFused5) {
        status = LiteRtNvidiaLaunchMoeInt4BlockFused(
            &shape, &arena, d_x.get(), static_cast<const float*>(d_es.get()),
            static_cast<const float*>(d_rn.get()), 0.6f,
            static_cast<const float*>(d_en.get()), 1e-6f, /*renormalize=*/1,
            d_ws.get(), d_out.get(), main_stream);
      } else {
        status = LiteRtNvidiaLaunchMoeInt4BlockLogits(
            &shape, &arena, d_x.get(), d_logits.get(), kOffset, kStride,
            /*renormalize=*/1, /*select_bf16_prob=*/1,
            static_cast<const float*>(d_es.get()), d_ws.get(), d_out.get(),
            main_stream);
      }
      ASSERT_EQ(status, cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(main_stream), cudaSuccess);
      std::vector<uint8_t> guard(kGuard);
      ASSERT_EQ(cudaMemcpy(guard.data(),
                           static_cast<const char*>(d_ws.get()) + ws_bytes,
                           kGuard, cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
                static_cast<std::ptrdiff_t>(kGuard));
      outputs[opt].resize(out_bytes / 2);
      ASSERT_EQ(cudaMemcpy(outputs[opt].data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    EXPECT_EQ(std::memcmp(outputs[1].data(), outputs[0].data(), out_bytes), 0)
        << "mode=" << static_cast<int>(mode);
    int finite = 0, nonzero = 0;
    for (uint16_t bits : outputs[1]) {
      finite += (bits & 0x7f80u) != 0x7f80u ? 1 : 0;
      nonzero += (bits & 0x7fffu) != 0 ? 1 : 0;
    }
    EXPECT_EQ(finite, rows * kDim);
    EXPECT_GT(nonzero, rows * kDim / 2);
    if (mode == Mode::kBlock1) block1_on = outputs[1];
    if (mode == Mode::kBlock5Slot) slot5_on = outputs[1];
  }
  ASSERT_EQ(block1_on.size(), static_cast<size_t>(kDim));
  ASSERT_GE(slot5_on.size(), static_cast<size_t>(kDim));
  EXPECT_EQ(std::memcmp(slot5_on.data(), block1_on.data(), kDim * 2), 0);

  // Verify TileRows=1 router GEMV bit-exactness across rows = 1..8.
  {
    std::vector<uint16_t> x_rows(
        static_cast<size_t>(kLiteRtNvidiaInt4BlockGemvMaxRows) * kDim);
    for (int r = 0; r < kLiteRtNvidiaInt4BlockGemvMaxRows; ++r) {
      for (int i = 0; i < kDim; ++i) {
        x_rows[static_cast<size_t>(r) * kDim + i] = FloatToBf16Bits(
            static_cast<float>((i * 31 + r * 17) % 103 - 51) / 11.0f);
      }
    }
    auto d_x_rows = upload(x_rows.data(), x_rows.size() * 2);
    auto d_router_out = AllocateCuda(
        static_cast<size_t>(kLiteRtNvidiaInt4BlockGemvMaxRows) * kExperts * 2);
    for (int rows = 1; rows <= kLiteRtNvidiaInt4BlockGemvMaxRows; ++rows) {
      const size_t out_bytes = static_cast<size_t>(rows) * kExperts * 2;
      std::vector<uint16_t> r_out[2];
      for (const int opt : {0, 1}) {
        ScopedMoeDecodeOptOverride opt_guard(opt);
        ASSERT_EQ(cudaMemset(d_router_out.get(), 0, out_bytes), cudaSuccess);
        const auto* router_w_ptr = static_cast<const uint8_t*>(d_router.get());
        ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                      d_x_rows.get(), router_w_ptr, d_router_s.get(),
                      static_cast<const float*>(d_rn.get()), 1e-6f, 0.6f,
                      d_router_out.get(), rows, kDim, kExperts, /*gate=*/0,
                      main_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(main_stream), cudaSuccess);
        r_out[opt].resize(static_cast<size_t>(rows) * kExperts);
        ASSERT_EQ(cudaMemcpy(r_out[opt].data(), d_router_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      EXPECT_EQ(std::memcmp(r_out[1].data(), r_out[0].data(), out_bytes), 0)
          << "router rows=" << rows;
      for (uint16_t bits : r_out[1]) {
        ASSERT_NE(bits & 0x7f80u, 0x7f80u);
      }
    }
  }

  // Also verify [2048, 512, 256, 8] logits-routed decode (norm_scale ==
  // nullptr, block == nullptr) bit-exactness with MOE_DECODE_OPT on vs off.
  {
    constexpr int kLogitsExperts = 256, kLogitsDim = 2048, kLogitsHidden = 512;
    const std::vector<uint8_t> lg_w =
        MakeInt4Weights(kLogitsHidden * kLogitsExperts, kLogitsDim, 31);
    const std::vector<uint8_t> lu_w =
        MakeInt4Weights(kLogitsHidden * kLogitsExperts, kLogitsDim, 37);
    const std::vector<uint8_t> ld_w =
        MakeInt4Weights(kLogitsDim * kLogitsExperts, kLogitsHidden, 41);
    std::vector<uint8_t> lg_q, lu_q, ld_q;
    std::vector<uint16_t> lg_m, lu_m, ld_m;
    compact_of(MakeScales(kLogitsHidden * kLogitsExperts, kLogitsDim, 31),
               kLogitsDim / 32, &lg_q, &lg_m);
    compact_of(MakeScales(kLogitsHidden * kLogitsExperts, kLogitsDim, 37),
               kLogitsDim / 32, &lu_q, &lu_m);
    compact_of(MakeScales(kLogitsDim * kLogitsExperts, kLogitsHidden, 41),
               kLogitsHidden / 32, &ld_q, &ld_m);
    std::vector<float> l_es(kLogitsExperts);
    for (int e = 0; e < kLogitsExperts; ++e) {
      l_es[e] = 0.90f + 0.001f * (e % 97);
    }
    auto dl_g =
        upload(ExpertMajorRows(lg_w, kLogitsExperts, kLogitsHidden).data(),
               lg_w.size());
    auto dl_u =
        upload(ExpertMajorRows(lu_w, kLogitsExperts, kLogitsHidden).data(),
               lu_w.size());
    auto dl_d = upload(ExpertMajorRows(ld_w, kLogitsExperts, kLogitsDim).data(),
                       ld_w.size());
    auto dl_gq =
        upload(ExpertMajorRows(lg_q, kLogitsExperts, kLogitsHidden).data(),
               lg_q.size());
    auto dl_uq =
        upload(ExpertMajorRows(lu_q, kLogitsExperts, kLogitsHidden).data(),
               lu_q.size());
    auto dl_dq = upload(
        ExpertMajorRows(ld_q, kLogitsExperts, kLogitsDim).data(), ld_q.size());
    auto dl_gm =
        upload(ExpertMajorRows(lg_m, kLogitsExperts, kLogitsHidden).data(),
               lg_m.size() * 2);
    auto dl_um =
        upload(ExpertMajorRows(lu_m, kLogitsExperts, kLogitsHidden).data(),
               lu_m.size() * 2);
    auto dl_dm =
        upload(ExpertMajorRows(ld_m, kLogitsExperts, kLogitsDim).data(),
               ld_m.size() * 2);
    auto dl_es = upload(l_es.data(), l_es.size() * 4);

    std::vector<uint16_t> lx(kLogitsDim);
    for (int i = 0; i < kLogitsDim; ++i) {
      lx[i] =
          FloatToBf16Bits(static_cast<float>((i * 29 + 7) % 101 - 50) / 11.0f);
    }
    auto dl_x = upload(lx.data(), lx.size() * 2);

    constexpr int kLogitsOffset256 = 16, kLogitsStride256 = 288;
    std::vector<uint16_t> l_logits(kLogitsStride256, FloatToBf16Bits(25.0f));
    for (int e = 0; e < kLogitsExperts; ++e) {
      l_logits[kLogitsOffset256 + e] = FloatToBf16Bits(
          -2.0f + 4.0f * static_cast<float>((e * 31 + 5) % kLogitsExperts) /
                      kLogitsExperts);
    }
    auto dl_logits = upload(l_logits.data(), l_logits.size() * 2);
    const LiteRtNvidiaMoeArena l_arena = {
        static_cast<const uint8_t*>(dl_g.get()),
        static_cast<const uint8_t*>(dl_u.get()),
        static_cast<const uint8_t*>(dl_d.get()),
        dl_gq.get(),
        dl_uq.get(),
        dl_dq.get(),
        /*router_weights=*/nullptr,
        /*router_scales=*/nullptr,
        /*dense_gate_up_weights=*/nullptr,
        /*dense_gate_up_scales=*/nullptr,
        /*dense_down_weights=*/nullptr,
        /*dense_down_scales=*/nullptr,
        dl_gm.get(),
        dl_um.get(),
        dl_dm.get(),
        /*compact_scales=*/1,
        /*expert_major=*/1,
        /*group_rows=*/1};
    const LiteRtNvidiaMoeShape l_shape = {/*rows=*/1,     kTopK,
                                          kLogitsExperts, kLogitsDim,
                                          kLogitsHidden,  1};
    const size_t l_ws_bytes = LiteRtNvidiaMoeWorkspaceBytes(&l_shape);
    ASSERT_GT(l_ws_bytes, 0u);
    constexpr size_t kGuard = 4096;
    auto dl_ws = AllocateCuda(l_ws_bytes + kGuard);
    const size_t l_out_bytes = static_cast<size_t>(kLogitsDim) * 2;
    auto dl_out = AllocateCuda(l_out_bytes);
    std::vector<uint16_t> l_outputs[2];
    for (const int opt : {0, 1}) {
      ScopedMoeDecodeOptOverride opt_guard(opt);
      ASSERT_EQ(cudaMemset(static_cast<char*>(dl_ws.get()) + l_ws_bytes, 0xa5,
                           kGuard),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(dl_out.get(), 0, l_out_bytes), cudaSuccess);
      ASSERT_EQ(
          LiteRtNvidiaLaunchMoeInt4BlockLogits(
              &l_shape, &l_arena, dl_x.get(), dl_logits.get(), kLogitsOffset256,
              kLogitsStride256, /*renormalize=*/1,
              /*select_bf16_prob=*/1, static_cast<const float*>(dl_es.get()),
              dl_ws.get(), dl_out.get(), main_stream),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(main_stream), cudaSuccess);
      std::vector<uint8_t> guard(kGuard);
      ASSERT_EQ(cudaMemcpy(guard.data(),
                           static_cast<const char*>(dl_ws.get()) + l_ws_bytes,
                           kGuard, cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
                static_cast<std::ptrdiff_t>(kGuard));
      l_outputs[opt].resize(kLogitsDim);
      ASSERT_EQ(cudaMemcpy(l_outputs[opt].data(), dl_out.get(), l_out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    EXPECT_EQ(
        std::memcmp(l_outputs[1].data(), l_outputs[0].data(), l_out_bytes), 0);
    int l_finite = 0, l_nonzero = 0;
    for (uint16_t bits : l_outputs[1]) {
      l_finite += (bits & 0x7f80u) != 0x7f80u ? 1 : 0;
      l_nonzero += (bits & 0x7fffu) != 0 ? 1 : 0;
    }
    EXPECT_EQ(l_finite, kLogitsDim);
    EXPECT_GT(l_nonzero, kLogitsDim / 2);
  }

  cudaEventDestroy(join);
  cudaEventDestroy(fork);
  cudaStreamDestroy(side_stream);
  cudaStreamDestroy(main_stream);
}

// Verifies adaptive dense GEMV tile selection
// (`LITERT_NVIDIA_GEMV_ADAPTIVE_TILES`) is 100% bit-exact (`memcmp == 0`, 0 ULP
// diff) against baseline (`=0`) and across explicit TileRows in {2, 4, 8} for
// single-row decode projections and SlotRows (`rows = 1..8`).
TEST(Int4BlockGemvTest, GemvAdaptiveTilesBitExactWithSwitchOnAndOff) {
  struct Case {
    int n;
    int k;
    int gate;
    bool normed;
    bool check_slot_rows;
  };
  const Case cases[] = {
      {8192, 2816, 0, true, true},   {9216, 2816, 0, true, false},
      {2816, 4096, 0, false, true},  {2816, 8192, 0, false, false},
      {2560, 4096, 0, false, false}, {8192, 1024, 1, false, true},
      {8192, 1024, 3, true, false},  {4101, 2816, 0, true, true},
      {2051, 4096, 0, false, true},  {4099, 1024, 2, false, true},
      {10240, 320, 0, false, false}, {12352, 2048, 0, false, false},
      {9216, 2048, 0, false, true},  {2048, 4096, 0, false, true},
      {1024, 8192, 0, false, true},  {1024, 4096, 0, false, true},
  };
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message() << "n=" << c.n << " k=" << c.k << " gate="
                                      << c.gate << " normed=" << c.normed);
    const int weight_rows = c.gate != 0 ? 2 * c.n : c.n;
    const std::vector<uint8_t> weights =
        MakeInt4Weights(weight_rows, c.k, 19 + c.n % 17);
    const std::vector<uint16_t> scales =
        MakeScales(weight_rows, c.k, 23 + c.k % 13);
    auto d_w = upload(weights.data(), weights.size());
    auto d_s = upload(scales.data(), scales.size() * 2);

    std::vector<float> norm_scale;
    CudaAllocation d_ns;
    if (c.normed) {
      norm_scale.resize(c.k);
      for (int i = 0; i < c.k; ++i) {
        norm_scale[i] = 0.75f + 0.001f * static_cast<float>(i % 43);
      }
      d_ns = upload(norm_scale.data(), norm_scale.size() * 4);
    }
    const float* norm_ptr =
        c.normed ? static_cast<const float*>(d_ns.get()) : nullptr;

    constexpr int kMaxRows = kLiteRtNvidiaInt4BlockGemvMaxRows;
    std::vector<uint16_t> x(static_cast<size_t>(kMaxRows) * c.k);
    for (size_t i = 0; i < x.size(); ++i) {
      const int centered = static_cast<int>((i * 29 + 7) % 101) - 50;
      x[i] = FloatToBf16Bits(static_cast<float>(centered) / 19.0f);
    }
    auto d_x = upload(x.data(), x.size() * 2);
    auto d_out = AllocateCuda(static_cast<size_t>(kMaxRows) * c.n * 2);

    auto run_single = [&](int opt, int forced_tile) {
      ScopedGemvAdaptiveTilesOverride opt_guard(opt);
      ScopedDenseTileRowsOverride tile_guard(forced_tile);
      const size_t out_bytes = static_cast<size_t>(c.n) * 2;
      EXPECT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                    d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                    d_s.get(), norm_ptr, 1e-6f, 1.0f, d_out.get(), /*rows=*/1,
                    c.k, c.n, c.gate, nullptr),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> out(c.n);
      EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      return out;
    };

    const std::vector<uint16_t> off = run_single(/*opt=*/0, -1);
    const std::vector<uint16_t> on = run_single(/*opt=*/1, -1);
    const std::vector<uint16_t> def = run_single(/*opt=*/-1, -1);
    const size_t row_bytes = static_cast<size_t>(c.n) * 2;
    EXPECT_EQ(std::memcmp(on.data(), off.data(), row_bytes), 0);
    EXPECT_EQ(std::memcmp(def.data(), on.data(), row_bytes), 0);
    for (const int tile : {2, 4, 8}) {
      const std::vector<uint16_t> forced = run_single(/*opt=*/1, tile);
      EXPECT_EQ(std::memcmp(forced.data(), off.data(), row_bytes), 0)
          << "tile=" << tile;
    }

    double energy = 0.0;
    int nonzero = 0;
    for (size_t i = 0; i < on.size(); ++i) {
      const float value = Bf16BitsToFloat(on[i]);
      ASSERT_TRUE(std::isfinite(value)) << i;
      energy += std::fabs(value);
      nonzero += (on[i] & 0x7fffu) != 0 ? 1 : 0;
    }
    EXPECT_GT(energy, 1e-2);
    EXPECT_LT(energy, 1e6);
    EXPECT_GT(nonzero, c.n / 2);

    if (!c.check_slot_rows) continue;
    for (int rows = 1; rows <= kMaxRows; ++rows) {
      auto run_slots = [&](int opt) {
        ScopedGemvAdaptiveTilesOverride opt_guard(opt);
        const size_t out_bytes = static_cast<size_t>(rows) * c.n * 2;
        EXPECT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
        EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                      d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                      d_s.get(), norm_ptr, 1e-6f, 1.0f, d_out.get(), rows, c.k,
                      c.n, c.gate, nullptr),
                  cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> out(static_cast<size_t>(rows) * c.n);
        EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return out;
      };
      const std::vector<uint16_t> slot_off = run_slots(/*opt=*/0);
      const std::vector<uint16_t> slot_on = run_slots(/*opt=*/1);
      EXPECT_EQ(
          std::memcmp(slot_on.data(), slot_off.data(), slot_on.size() * 2), 0)
          << "rows=" << rows;
      // Row 0 of SlotRows matches the single-row launch bit for bit.
      EXPECT_EQ(std::memcmp(slot_on.data(), on.data(), row_bytes), 0)
          << "rows=" << rows;
    }
  }
}

// Verifies SlotRows TileRows overrides across verify-sized batches and
// confirms DenseMma 2-warp / Split-K test-eval kernels agree with DenseMma and
// CPU FP32 reference.
TEST(Int4BlockGemvTest, DenseSlotTileOverridesAndMmaSplitKMatchReference) {
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };
  struct SlotCase {
    int n;
    int k;
    int gate;
    bool normed;
  };
  const SlotCase slot_cases[] = {
      {1408, 2816, 1, true},
      {2816, 704, 0, false},
      {2816, 2112, 0, false},
      {2816, 4096, 0, false},
  };
  constexpr int kVerifyRows = 5;
  for (const SlotCase& c : slot_cases) {
    SCOPED_TRACE(::testing::Message()
                 << "n=" << c.n << " k=" << c.k << " gate=" << c.gate);
    const int weight_rows = c.gate != 0 ? 2 * c.n : c.n;
    const std::vector<uint8_t> weights =
        MakeInt4Weights(weight_rows, c.k, 41 + c.n % 19);
    const std::vector<uint16_t> scales =
        MakeScales(weight_rows, c.k, 43 + c.k % 17);
    auto d_w = upload(weights.data(), weights.size());
    auto d_s = upload(scales.data(), scales.size() * 2);
    std::vector<float> norm_scale;
    CudaAllocation d_ns;
    if (c.normed) {
      norm_scale.resize(c.k);
      for (int i = 0; i < c.k; ++i) {
        norm_scale[i] = 0.8f + 0.001f * static_cast<float>(i % 37);
      }
      d_ns = upload(norm_scale.data(), norm_scale.size() * 4);
    }
    const float* norm_ptr =
        c.normed ? static_cast<const float*>(d_ns.get()) : nullptr;
    std::vector<uint16_t> x(static_cast<size_t>(kVerifyRows) * c.k);
    for (size_t i = 0; i < x.size(); ++i) {
      const int centered = static_cast<int>((i * 31 + 11) % 97) - 48;
      x[i] = FloatToBf16Bits(static_cast<float>(centered) / 23.0f);
    }
    auto d_x = upload(x.data(), x.size() * 2);
    const size_t out_bytes = static_cast<size_t>(kVerifyRows) * c.n * 2;
    auto d_out = AllocateCuda(out_bytes);
    auto run_slot = [&](int forced_tile) {
      ScopedDenseTileRowsOverride tile_guard(forced_tile);
      EXPECT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                    d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                    d_s.get(), norm_ptr, 1e-6f, 1.0f, d_out.get(), kVerifyRows,
                    c.k, c.n, c.gate, nullptr),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> out(static_cast<size_t>(kVerifyRows) * c.n);
      EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      return out;
    };
    const std::vector<uint16_t> base = run_slot(-1);
    for (const int tile : {2, 4, 8}) {
      const std::vector<uint16_t> got = run_slot(tile);
      EXPECT_EQ(std::memcmp(got.data(), base.data(), out_bytes), 0)
          << "tile=" << tile;
    }
  }

  // Validate 2-warp DenseMma and deterministic Split-K against production
  // DenseMma and FP32 reference across aligned and tail output widths.
  struct MmaCase {
    int rows;
    int n;
    int k;
  };
  const MmaCase mma_cases[] = {
      {5, 2816, 4096},
      {5, 2051, 4096},
      {3, 2816, 2048},
  };
  for (const MmaCase& c : mma_cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " n=" << c.n << " k=" << c.k);
    const std::vector<uint8_t> weights = MakeInt4Weights(c.n, c.k, 53);
    const std::vector<uint16_t> scales = MakeScales(c.n, c.k, 59);
    std::vector<uint16_t> x(static_cast<size_t>(c.rows) * c.k);
    for (size_t i = 0; i < x.size(); ++i) {
      const int centered = static_cast<int>((i * 23 + 13) % 89) - 44;
      x[i] = FloatToBf16Bits(static_cast<float>(centered) / 21.0f);
    }
    auto d_w = upload(weights.data(), weights.size());
    auto d_s = upload(scales.data(), scales.size() * 2);
    auto d_x = upload(x.data(), x.size() * 2);
    const size_t out_bytes = static_cast<size_t>(c.rows) * c.n * 2;
    auto d_out = AllocateCuda(out_bytes);
    auto d_ws =
        AllocateCuda(static_cast<size_t>(4) * c.rows * c.n * sizeof(float));

    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  d_out.get(), c.rows, c.k, c.n, /*gate=*/0, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ref_mma(static_cast<size_t>(c.rows) * c.n);
    ASSERT_EQ(cudaMemcpy(ref_mma.data(), d_out.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    const int blocks = c.k / 32;
    std::vector<float> cpu_ref(static_cast<size_t>(c.rows) * c.n, 0.0f);
    double ref_norm = 0.0;
    for (int r = 0; r < c.rows; ++r) {
      for (int n = 0; n < c.n; ++n) {
        float acc = 0.0f;
        for (int b = 0; b < blocks; ++b) {
          float p = 0.0f;
          for (int col = b * 32; col < (b + 1) * 32; ++col) {
            const float xv =
                Bf16BitsToFloat(x[static_cast<size_t>(r) * c.k + col]);
            const float wv = static_cast<float>(
                DecodeInt4(weights, static_cast<size_t>(n) * c.k + col));
            p = std::fma(xv, wv, p);
          }
          acc +=
              p * HalfBitsToFloat(scales[static_cast<size_t>(n) * blocks + b]);
        }
        cpu_ref[static_cast<size_t>(r) * c.n + n] = acc;
        ref_norm += static_cast<double>(acc) * acc;
      }
    }

    for (const int splits : {1, 2, 4}) {
      for (const int warps : {4, 2}) {
        ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchDenseMmaVariantForTest(
                      d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                      d_s.get(), d_out.get(), d_ws.get(), c.rows, c.k, c.n,
                      warps, splits, nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> got(static_cast<size_t>(c.rows) * c.n);
        ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        if (splits == 1 && warps == 4) {
          EXPECT_EQ(std::memcmp(got.data(), ref_mma.data(), out_bytes), 0);
        }
        double err_cpu = 0.0;
        double err_mma = 0.0;
        double energy = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
          const float gv = Bf16BitsToFloat(got[i]);
          const float mv = Bf16BitsToFloat(ref_mma[i]);
          ASSERT_TRUE(std::isfinite(gv)) << i;
          energy += std::fabs(gv);
          err_cpu += static_cast<double>(gv - cpu_ref[i]) * (gv - cpu_ref[i]);
          err_mma += static_cast<double>(gv - mv) * (gv - mv);
        }
        EXPECT_GT(energy, 1e-2);
        EXPECT_LT(energy, 1e6 * c.rows);
        EXPECT_LE(std::sqrt(err_cpu), 4e-3 * std::sqrt(ref_norm) + 1e-4)
            << "warps=" << warps << " splits=" << splits;
        EXPECT_LE(std::sqrt(err_mma), 2e-3 * std::sqrt(ref_norm) + 1e-4)
            << "warps=" << warps << " splits=" << splits;
      }
    }
  }

  // Validate normed pre-split DenseMma variants (2/4 warps x 1/2/4 splits)
  // against production DenseMma<0, true> and FP32 normed reference.
  for (const MmaCase& c : {MmaCase{5, 8192, 2816}, MmaCase{5, 2051, 2816},
                           MmaCase{3, 2816, 2048}}) {
    SCOPED_TRACE(::testing::Message()
                 << "normed rows=" << c.rows << " n=" << c.n << " k=" << c.k);
    const std::vector<uint8_t> weights = MakeInt4Weights(c.n, c.k, 61);
    const std::vector<uint16_t> scales = MakeScales(c.n, c.k, 67);
    std::vector<float> norm_scale(c.k);
    for (int i = 0; i < c.k; ++i) {
      norm_scale[i] = 0.7f + 0.002f * static_cast<float>(i % 41);
    }
    std::vector<uint16_t> x(static_cast<size_t>(c.rows) * c.k);
    for (size_t i = 0; i < x.size(); ++i) {
      const int centered = static_cast<int>((i * 19 + 7) % 83) - 41;
      x[i] = FloatToBf16Bits(static_cast<float>(centered) / 17.0f);
    }
    auto d_w = upload(weights.data(), weights.size());
    auto d_s = upload(scales.data(), scales.size() * 2);
    auto d_ns = upload(norm_scale.data(), norm_scale.size() * 4);
    auto d_x = upload(x.data(), x.size() * 2);
    const size_t out_bytes = static_cast<size_t>(c.rows) * c.n * 2;
    auto d_out = AllocateCuda(out_bytes);
    const size_t norm_ws_bytes =
        LiteRtNvidiaDenseMmaPreNormVariantWorkspaceBytesForTest(c.rows, c.k,
                                                                c.n, 4);
    auto d_ws = AllocateCuda(norm_ws_bytes);
    constexpr float kEps = 1e-6f;
    constexpr float kMult = 1.125f;

    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  static_cast<const float*>(d_ns.get()), kEps, kMult,
                  d_out.get(), c.rows, c.k, c.n, /*gate=*/0, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ref_mma(static_cast<size_t>(c.rows) * c.n);
    ASSERT_EQ(cudaMemcpy(ref_mma.data(), d_out.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    const int blocks = c.k / 32;
    std::vector<float> cpu_ref(static_cast<size_t>(c.rows) * c.n, 0.0f);
    double ref_norm = 0.0;
    for (int r = 0; r < c.rows; ++r) {
      float sq = 0.0f;
      for (int col = 0; col < c.k; ++col) {
        const float xv = Bf16BitsToFloat(x[static_cast<size_t>(r) * c.k + col]);
        sq += xv * xv;
      }
      const float factor =
          (1.0f / std::sqrt(sq / static_cast<float>(c.k) + kEps)) * kMult;
      for (int n = 0; n < c.n; ++n) {
        float acc = 0.0f;
        for (int b = 0; b < blocks; ++b) {
          float p = 0.0f;
          for (int col = b * 32; col < (b + 1) * 32; ++col) {
            const float xv =
                Bf16BitsToFloat(x[static_cast<size_t>(r) * c.k + col]) *
                norm_scale[col] * factor;
            const float wv = static_cast<float>(
                DecodeInt4(weights, static_cast<size_t>(n) * c.k + col));
            p = std::fma(xv, wv, p);
          }
          acc +=
              p * HalfBitsToFloat(scales[static_cast<size_t>(n) * blocks + b]);
        }
        cpu_ref[static_cast<size_t>(r) * c.n + n] = acc;
        ref_norm += static_cast<double>(acc) * acc;
      }
    }

    for (const int splits : {1, 2, 4}) {
      for (const int warps : {4, 2}) {
        ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
        ASSERT_EQ(
            LiteRtNvidiaLaunchDenseMmaPreNormVariantForTest(
                d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                static_cast<const float*>(d_ns.get()), kEps, kMult, d_out.get(),
                d_ws.get(), c.rows, c.k, c.n, warps, splits, nullptr),
            cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> got(static_cast<size_t>(c.rows) * c.n);
        ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        double err_cpu = 0.0;
        double err_mma = 0.0;
        double energy = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
          const float gv = Bf16BitsToFloat(got[i]);
          const float mv = Bf16BitsToFloat(ref_mma[i]);
          ASSERT_TRUE(std::isfinite(gv)) << i;
          energy += std::fabs(gv);
          err_cpu += static_cast<double>(gv - cpu_ref[i]) * (gv - cpu_ref[i]);
          err_mma += static_cast<double>(gv - mv) * (gv - mv);
        }
        EXPECT_GT(energy, 1e-2);
        EXPECT_LT(energy, 1e6 * c.rows);
        EXPECT_LE(std::sqrt(err_cpu), 4e-3 * std::sqrt(ref_norm) + 1e-4)
            << "warps=" << warps << " splits=" << splits;
        EXPECT_LE(std::sqrt(err_mma), 2e-3 * std::sqrt(ref_norm) + 1e-4)
            << "warps=" << warps << " splits=" << splits;
      }
    }
  }
}

// --- The single-pass gate+up hidden kernel (MoeHiddenDualKernel) ------------

// Restores the environment's choice of the decode kernels at scope exit.
struct RestoreMoeHiddenKernels {
  ~RestoreMoeHiddenKernels() {
    LiteRtNvidiaSetMoeDecodeOptOverrideForTest(-1);
    LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(-1);
    LiteRtNvidiaSetMoeInt2DualOverrideForTest(-1);
    LiteRtNvidiaSetMoeInt4DualOverrideForTest(-1);
    LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(-1);
  }
};

// A deterministic generator (xorshift64*), the same on every platform.
class TestRandom {
 public:
  explicit TestRandom(uint64_t seed)
      : state_(seed * 0x9e3779b97f4a7c15ULL + 0x2545f4914f6cdd1dULL) {
    if (state_ == 0) state_ = 1;
  }
  uint64_t Next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545f4914f6cdd1dULL;
  }
  uint32_t Below(uint32_t count) {
    return static_cast<uint32_t>((Next() >> 33) % count);
  }
  float Uniform(float low, float high) {
    return low +
           (high - low) * (static_cast<float>(Next() >> 40) / 16777216.0f);
  }
  std::vector<uint8_t> Bytes(size_t count) {
    std::vector<uint8_t> bytes(count);
    for (size_t i = 0; i < count; i += sizeof(uint64_t)) {
      const uint64_t value = Next();
      std::memcpy(bytes.data() + i, &value,
                  std::min(sizeof(uint64_t), count - i));
    }
    return bytes;
  }

 private:
  uint64_t state_;
};

template <typename T>
CudaAllocation UploadVector(const std::vector<T>& host) {
  auto device = AllocateCuda(std::max<size_t>(host.size(), 1) * sizeof(T));
  if (device && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

// Experts for the hidden kernels' tests: the three projections as INT4 codes
// and as INT2 codes (random bytes: every code, in whichever row order the
// arena then claims), compact scales, which both codes take, and FP16 scales
// for the INT4 ones, with zero scales among them.
struct DualExperts {
  struct Projection {
    CudaAllocation int4;       // [rows, cols / 2]
    CudaAllocation int2;       // [rows, cols / 4]
    CudaAllocation fractions;  // [rows, cols / 32] bytes
    CudaAllocation maxima;     // [rows] FP16
    CudaAllocation halves;     // [rows, cols / 32] FP16
  };
  Projection gate;
  Projection up;
  Projection down;

  DualExperts(int experts, int model_dim, int hidden_dim, uint64_t seed) {
    TestRandom random(seed);
    Fill(&gate, static_cast<size_t>(hidden_dim) * experts, model_dim, &random);
    Fill(&up, static_cast<size_t>(hidden_dim) * experts, model_dim, &random);
    Fill(&down, static_cast<size_t>(model_dim) * experts, hidden_dim, &random);
  }

  static void Fill(Projection* p, size_t rows, size_t cols,
                   TestRandom* random) {
    const size_t blocks = cols / 32;
    p->int4 = UploadVector(random->Bytes(rows * cols / 2));
    p->int2 = UploadVector(random->Bytes(rows * cols / 4));
    std::vector<uint8_t> fractions = random->Bytes(rows * blocks);
    std::vector<uint16_t> maxima(rows);
    for (uint16_t& m : maxima) {
      m = FloatToHalfBits(random->Uniform(0.02f, 0.2f));
    }
    std::vector<uint16_t> halves(rows * blocks);
    for (uint16_t& h : halves) {
      h = FloatToHalfBits(random->Uniform(0.003f, 0.02f));
    }
    // A row of zero scales, and a zero block in rows that have others.
    maxima[rows / 2] = 0;
    for (size_t b = 0; b < blocks; ++b) halves[(rows / 2) * blocks + b] = 0;
    for (size_t row = 1; row < rows; row += 5) {
      fractions[row * blocks + row % blocks] = 0;
      halves[row * blocks + row % blocks] = 0;
    }
    p->fractions = UploadVector(fractions);
    p->maxima = UploadVector(maxima);
    p->halves = UploadVector(halves);
  }

  // 0: INT4 codes with compact scales; 1: INT4 with FP16 scales; 2: INT2;
  // 3: centered INT2.
  static constexpr int kKinds = 4;
  LiteRtNvidiaMoeArena Arena(int kind, int expert_major) const {
    LiteRtNvidiaMoeArena arena = {};
    const bool int2 = kind >= 2;
    arena.gate =
        static_cast<const uint8_t*>((int2 ? gate.int2 : gate.int4).get());
    arena.up = static_cast<const uint8_t*>((int2 ? up.int2 : up.int4).get());
    arena.down =
        static_cast<const uint8_t*>((int2 ? down.int2 : down.int4).get());
    if (kind == 1) {
      arena.gate_scales = gate.halves.get();
      arena.up_scales = up.halves.get();
      arena.down_scales = down.halves.get();
    } else {
      arena.gate_scales = gate.fractions.get();
      arena.up_scales = up.fractions.get();
      arena.down_scales = down.fractions.get();
      arena.gate_scale_max = gate.maxima.get();
      arena.up_scale_max = up.maxima.get();
      arena.down_scale_max = down.maxima.get();
      arena.compact_scales = 1;
    }
    arena.expert_major = expert_major;
    arena.weight_bits = int2 ? 2 : 4;
    arena.centered = kind == 3 ? 1 : 0;
    return arena;
  }
};

// What a launch left: the output's BF16 words and the whole workspace (the
// routing a logits launch wrote, the FP32 hidden values, the partial sums).
struct DualResult {
  std::vector<uint16_t> output;
  std::vector<uint8_t> workspace;
};

// A decode launch's inputs on the device, which Rewrite replaces in place
// (a captured graph reads the same addresses), and a workspace and an
// output for it.
struct DualInputs {
  static constexpr int kLogitsOffset = 3;
  static constexpr size_t kGuard = 4096;
  LiteRtNvidiaMoeShape shape;
  int rot_d = 0;
  size_t workspace_bytes = 0;
  std::vector<uint16_t> activation;   // BF16 [rows, model_dim]
  std::vector<int32_t> indices;       // [rows, top_k], some of no expert
  std::vector<float> weights;         // [rows, top_k]
  std::vector<uint16_t> logits_bf16;  // [rows, LogitsStride()]
  std::vector<float> logits_fp32;     // [rows, LogitsStride()]
  CudaAllocation d_activation;
  CudaAllocation d_indices;
  CudaAllocation d_weights;
  CudaAllocation d_logits_bf16;
  CudaAllocation d_logits_fp32;
  CudaAllocation d_expert_scale;
  CudaAllocation d_q2;
  CudaAllocation d_q1;
  CudaAllocation d_workspace;
  CudaAllocation d_output;

  DualInputs(const LiteRtNvidiaMoeShape& shape, int rot_d, uint64_t seed)
      : shape(shape), rot_d(rot_d) {
    workspace_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
    EXPECT_GT(workspace_bytes, 0u);
    TestRandom random(seed);
    std::vector<float> expert_scale(shape.experts);
    for (float& s : expert_scale) s = random.Uniform(0.9f, 1.1f);
    const int m = shape.hidden_dim / rot_d;
    std::vector<float> q2(static_cast<size_t>(rot_d) * rot_d);
    for (float& v : q2) v = random.Uniform(-0.3f, 0.3f);
    std::vector<float> q1(static_cast<size_t>(m) * m);
    for (float& v : q1) v = random.Uniform(-0.3f, 0.3f);
    d_expert_scale = UploadVector(expert_scale);
    d_q2 = UploadVector(q2);
    d_q1 = UploadVector(q1);
    const size_t pairs = static_cast<size_t>(shape.rows) * shape.top_k;
    const size_t logits = static_cast<size_t>(shape.rows) * LogitsStride();
    d_activation = AllocateCuda(OutputBytes());
    d_indices = AllocateCuda(pairs * sizeof(int32_t));
    d_weights = AllocateCuda(pairs * sizeof(float));
    d_logits_bf16 = AllocateCuda(logits * sizeof(uint16_t));
    d_logits_fp32 = AllocateCuda(logits * sizeof(float));
    d_workspace = AllocateCuda(workspace_bytes + kGuard);
    d_output = AllocateCuda(OutputBytes());
    Rewrite(seed + 1, /*activations=*/true, /*routing=*/true);
  }

  int LogitsStride() const { return shape.experts + 5; }
  size_t OutputBytes() const {
    return static_cast<size_t>(shape.rows) * shape.model_dim * sizeof(uint16_t);
  }

  // New activations and a new routing (indices, weights and logits) in the
  // device buffers the launches read.
  void Rewrite(uint64_t seed, bool activations, bool routing) {
    TestRandom random(seed);
    if (activations) {
      activation.resize(static_cast<size_t>(shape.rows) * shape.model_dim);
      for (uint16_t& a : activation) {
        a = FloatToBf16Bits(random.Uniform(-1.0f, 1.0f));
      }
      Write(d_activation, activation);
    }
    if (!routing) return;
    const int experts = shape.experts;
    indices.resize(static_cast<size_t>(shape.rows) * shape.top_k);
    weights.resize(indices.size());
    for (int r = 0; r < shape.rows; ++r) {
      // A row's experts a step apart, some rows meeting an expert twice.
      const int first = static_cast<int>(random.Below(experts));
      const int step =
          experts > 2
              ? 1 + 2 * static_cast<int>(random.Below((experts - 1) / 2))
              : 1;
      for (int j = 0; j < shape.top_k; ++j) {
        const size_t pair = static_cast<size_t>(r) * shape.top_k + j;
        indices[pair] = (first + j * step) % experts;
        weights[pair] = random.Uniform(0.05f, 0.6f);
      }
    }
    // Pairs of no expert: below the range in a row that has other pairs, and
    // above it.
    if (shape.top_k > 1) indices[shape.top_k - 1] = -1;
    if (shape.rows > 1) indices.back() = experts;
    const int stride = LogitsStride();
    logits_bf16.resize(static_cast<size_t>(shape.rows) * stride);
    logits_fp32.resize(logits_bf16.size());
    for (int r = 0; r < shape.rows; ++r) {
      for (int i = 0; i < stride; ++i) {
        const size_t at = static_cast<size_t>(r) * stride + i;
        // Columns that are no expert's would win every round.
        const bool expert = i >= kLogitsOffset && i < kLogitsOffset + experts;
        logits_bf16[at] =
            FloatToBf16Bits(expert ? random.Uniform(-4.0f, 4.0f) : 30.0f);
        logits_fp32[at] = expert ? random.Uniform(-4.0f, 4.0f) : 30.0f;
      }
    }
    Write(d_indices, indices);
    Write(d_weights, weights);
    Write(d_logits_bf16, logits_bf16);
    Write(d_logits_fp32, logits_fp32);
  }

  template <typename T>
  static void Write(const CudaAllocation& device, const std::vector<T>& host) {
    ASSERT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  // `arena` with the hidden rotation of `stages` stages (0: none).
  LiteRtNvidiaMoeArena Rotated(LiteRtNvidiaMoeArena arena, int stages) const {
    if (stages > 0) {
      arena.hidden_rot_q2 = static_cast<const float*>(d_q2.get());
      arena.hidden_rot_q1 =
          stages > 1 ? static_cast<const float*>(d_q1.get()) : nullptr;
      arena.hidden_rot_d = rot_d;
    }
    return arena;
  }

  // The launch routed by the indices (routing 0), by the BF16 logits (1) or
  // by the FP32 logits (2), at a nonzero offset of a wider row.
  cudaError_t Launch(const LiteRtNvidiaMoeShape& launch_shape,
                     const LiteRtNvidiaMoeArena& arena, int routing,
                     int renormalize, int select_bf16_prob, void* workspace,
                     void* output, cudaStream_t stream) const {
    const auto* expert_scale = static_cast<const float*>(d_expert_scale.get());
    if (routing == 0) {
      return LiteRtNvidiaLaunchMoeInt4Block(
          &launch_shape, &arena, d_activation.get(),
          static_cast<const int32_t*>(d_indices.get()),
          static_cast<const float*>(d_weights.get()), expert_scale, workspace,
          output, stream);
    }
    if (routing == 1) {
      return LiteRtNvidiaLaunchMoeInt4BlockLogits(
          &launch_shape, &arena, d_activation.get(), d_logits_bf16.get(),
          kLogitsOffset, LogitsStride(), renormalize, select_bf16_prob,
          expert_scale, workspace, output, stream);
    }
    return LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
        &launch_shape, &arena, d_activation.get(),
        static_cast<const float*>(d_logits_fp32.get()), kLogitsOffset,
        LogitsStride(), renormalize, select_bf16_prob, expert_scale, workspace,
        output, stream);
  }

  // The same bytes in a workspace and an output before every launch, which
  // are no launch's: what a launch did not write shows.
  void Prepare(void* workspace, void* output) const {
    ASSERT_EQ(cudaMemset(workspace, 0x5a, workspace_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(static_cast<char*>(workspace) + workspace_bytes, 0xa5,
                         kGuard),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(output, 0xff, OutputBytes()), cudaSuccess);
  }

  void Read(const void* workspace, const void* output,
            DualResult* result) const {
    std::vector<uint8_t> guarded(workspace_bytes + kGuard);
    ASSERT_EQ(cudaMemcpy(guarded.data(), workspace, guarded.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(
        std::count(guarded.begin() + workspace_bytes, guarded.end(), 0xa5),
        static_cast<std::ptrdiff_t>(kGuard))
        << "the launch wrote past its workspace";
    guarded.resize(workspace_bytes);
    result->workspace = std::move(guarded);
    result->output.resize(OutputBytes() / sizeof(uint16_t));
    ASSERT_EQ(cudaMemcpy(result->output.data(), output, OutputBytes(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }

  // An eager launch in the inputs' own workspace and output.
  DualResult Run(const LiteRtNvidiaMoeShape& launch_shape,
                 const LiteRtNvidiaMoeArena& arena, int routing,
                 int renormalize, int select_bf16_prob) const {
    DualResult result;
    Prepare(d_workspace.get(), d_output.get());
    EXPECT_EQ(Launch(launch_shape, arena, routing, renormalize,
                     select_bf16_prob, d_workspace.get(), d_output.get(),
                     /*stream=*/nullptr),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Read(d_workspace.get(), d_output.get(), &result);
    return result;
  }
};

// Every output value written (finite: not the fill), and outputs and
// workspaces the same bit for bit.
void ExpectSameDualResult(const DualResult& got, const DualResult& want) {
  ASSERT_FALSE(got.output.empty());
  ASSERT_EQ(got.output.size(), want.output.size());
  ASSERT_EQ(got.workspace.size(), want.workspace.size());
  size_t unwritten = 0;
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t i = 0; i < got.output.size(); ++i) {
    unwritten += std::isfinite(Bf16BitsToFloat(got.output[i])) ? 0 : 1;
    if (got.output[i] != want.output[i] && mismatches++ == 0) first = i;
  }
  EXPECT_EQ(unwritten, 0u) << "of " << got.output.size();
  EXPECT_EQ(mismatches, 0u)
      << "output words of " << got.output.size() << ", first at " << first;
  const auto difference = std::mismatch(
      got.workspace.begin(), got.workspace.end(), want.workspace.begin());
  EXPECT_TRUE(difference.first == got.workspace.end())
      << "the workspaces differ from byte "
      << (difference.first - got.workspace.begin()) << " of "
      << got.workspace.size();
}

// The bounds of the sub-tiles a grid sized to the device takes, from the
// device's multiprocessors alone: each holds 1 to 32 blocks at once.
void ExpectDeviceSizedSubTiles(const LiteRtNvidiaMoeShape& shape,
                               int32_t sub_tiles) {
  int device = 0;
  int multiprocessors = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&multiprocessors,
                                   cudaDevAttrMultiProcessorCount, device),
            cudaSuccess);
  ASSERT_GT(multiprocessors, 0);
  const int64_t blocks =
      static_cast<int64_t>(shape.hidden_dim / 4) * shape.rows * shape.top_k;
  const auto waves = [blocks](int64_t slots) {
    return static_cast<int32_t>(std::min<int64_t>(
        4, std::max<int64_t>(1, (blocks + slots - 1) / slots)));
  };
  EXPECT_GE(sub_tiles, waves(static_cast<int64_t>(multiprocessors) * 32));
  EXPECT_LE(sub_tiles, waves(multiprocessors));
}

// The single-pass hidden kernel gives the two-pass kernel's bits: the BF16
// outputs and every byte of the workspace (the routing, the FP32 hidden
// values), for INT4 experts with compact and with FP16 scales and for INT2
// experts of both mappings, with 1 to 4 tiles a block and with the grid sized
// to the device, over hidden dims whose last block is short of its tiles
// (64 and 96 with 3 tiles a block; 512), rows 1, 3 and 8, top_k 1, 4 and 8,
// model dims of 8, 32 and 64 input blocks (the 32- and 64-thread tiers), the
// three gates, both row orders, a routing given with pairs of no expert, BF16
// and FP32 logits at an offset of a wider row with and without BF16
// probabilities and renormalization, and no, one and two stages of hidden
// rotation.
TEST(Int4BlockGemvTest, MoeDualHiddenMatchesTwoPassBitForBit) {
  const RestoreMoeHiddenKernels restore;
  constexpr int kExperts = 12;
  constexpr int kRotD = 16;
  int covered_routing[DualExperts::kKinds][3] = {};
  int covered_rotation[DualExperts::kKinds][3] = {};
  int covered_logits[2][2] = {};
  int covered_gate[4] = {};
  int covered_order[2] = {};
  int device_sized[5] = {};
  uint64_t variant = 0;
  for (const int hidden_dim : {64, 96, 512}) {
    for (const int model_dim : {256, 1024, 2048}) {
      const DualExperts experts(kExperts, model_dim, hidden_dim,
                                7 * hidden_dim + model_dim);
      for (const int rows : {1, 3, 8}) {
        for (const int top_k : {1, 4, 8}) {
          LiteRtNvidiaMoeShape shape = {rows,
                                        top_k,
                                        kExperts,
                                        model_dim,
                                        hidden_dim,
                                        /*gate=*/1,
                                        /*unique_rows=*/0};
          const DualInputs inputs(shape, kRotD, 1000 + variant);
          for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
            // The rest of the matrix, drawn per launch; the counts below
            // hold every combination to have been drawn.
            TestRandom pick(++variant);
            const int routing = static_cast<int>(pick.Below(3));
            const int renormalize = static_cast<int>(pick.Below(2));
            const int select_bf16_prob = static_cast<int>(pick.Below(2));
            const int rotation = static_cast<int>(pick.Below(3));
            const int expert_major = static_cast<int>(pick.Below(2));
            shape.gate = 1 + static_cast<int>(pick.Below(3));
            SCOPED_TRACE(
                ::testing::Message()
                << "rows=" << rows << " top_k=" << top_k
                << " model_dim=" << model_dim << " hidden_dim=" << hidden_dim
                << " gate=" << shape.gate << " kind=" << kind
                << " expert_major=" << expert_major << " routing=" << routing
                << " renormalize=" << renormalize << " select_bf16_prob="
                << select_bf16_prob << " rotation=" << rotation);
            ++covered_routing[kind][routing];
            ++covered_rotation[kind][rotation];
            if (routing != 0) ++covered_logits[renormalize][select_bf16_prob];
            ++covered_gate[shape.gate];
            ++covered_order[expert_major];
            const LiteRtNvidiaMoeArena arena =
                inputs.Rotated(experts.Arena(kind, expert_major), rotation);
            LiteRtNvidiaSetMoeInt2DualOverrideForTest(0);
            LiteRtNvidiaSetMoeInt4DualOverrideForTest(0);
            ASSERT_EQ(LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, &arena,
                                                               /*normed=*/0),
                      0);
            const DualResult two_pass = inputs.Run(
                shape, arena, routing, renormalize, select_bf16_prob);
            LiteRtNvidiaSetMoeInt2DualOverrideForTest(1);
            LiteRtNvidiaSetMoeInt4DualOverrideForTest(1);
            for (const int32_t setting : {1, 2, 3, 4, 0}) {
              SCOPED_TRACE(::testing::Message() << "sub_tiles=" << setting);
              LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(setting);
              const int32_t sub_tiles =
                  LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, &arena,
                                                           /*normed=*/0);
              if (setting != 0) {
                ASSERT_EQ(sub_tiles, setting);
              } else {
                ASSERT_GE(sub_tiles, 1);
                ASSERT_LE(sub_tiles, 4);
                ExpectDeviceSizedSubTiles(shape, sub_tiles);
                ++device_sized[sub_tiles];
              }
              const DualResult dual = inputs.Run(shape, arena, routing,
                                                 renormalize, select_bf16_prob);
              ExpectSameDualResult(dual, two_pass);
            }
            LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(-1);
          }
        }
      }
    }
  }
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_GT(covered_routing[kind][i], 0) << "kind=" << kind << " " << i;
      EXPECT_GT(covered_rotation[kind][i], 0) << "kind=" << kind << " " << i;
    }
  }
  for (int i = 0; i < 4; ++i) {
    EXPECT_GT(covered_logits[i / 2][i % 2], 0) << i;
  }
  for (int gate = 1; gate <= 3; ++gate) EXPECT_GT(covered_gate[gate], 0);
  EXPECT_GT(covered_order[0], 0);
  EXPECT_GT(covered_order[1], 0);
  // 16 blocks are one wave on any device.
  EXPECT_GT(device_sized[1], 0);
  std::printf(
      "device-sized sub-tiles over the matrix: 1: %d, 2: %d, 3: %d, "
      "4: %d launches\n",
      device_sized[1], device_sized[2], device_sized[3], device_sized[4]);
}

// Which launches take the single-pass hidden kernel, and its bits on the
// wider tiers: INT4 experts on the 32- and 64-thread tiers by default and on
// the 96- and 128-thread ones only when asked (2), never with a fused norm;
// INT2 experts on every tier, as before. With the decode kernels'
// optimizations off (the down kernel per pair and its combine) as with them.
TEST(Int4BlockGemvTest, MoeDualHiddenTiersAndSwitches) {
  const RestoreMoeHiddenKernels restore;
  constexpr int kExperts = 12;
  struct Case {
    int rows;
    int top_k;
    int model_dim;
    int hidden_dim;
    int two_warp_tier;  // 0: 33 to 64 input blocks take 96 threads
    int threads;        // of a hidden block
  };
  const Case cases[] = {
      {1, 8, 1024, 96, 1, 32},  {2, 4, 2048, 96, 1, 64},
      {1, 4, 2048, 64, 0, 96},  {3, 2, 2816, 96, 1, 96},
      {1, 8, 4096, 64, 1, 128}, {8, 9, 3200, 96, 1, 128},
  };
  const bool default_environment =
      std::getenv("LITERT_NVIDIA_MOE_INT4_DUAL") == nullptr &&
      std::getenv("LITERT_NVIDIA_MOE_INT2_DUAL") == nullptr;
  uint64_t variant = 0;
  for (const Case& c : cases) {
    LiteRtNvidiaMoeShape shape = {c.rows,           c.top_k,      kExperts,
                                  c.model_dim,      c.hidden_dim, /*gate=*/3,
                                  /*unique_rows=*/0};
    const DualExperts experts(kExperts, c.model_dim, c.hidden_dim,
                              c.model_dim + c.threads);
    const DualInputs inputs(shape, /*rot_d=*/32, 5000 + variant);
    LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(c.two_warp_tier);
    const bool narrow = c.threads <= 64;
    for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
      for (const int32_t decode_opt : {1, 0}) {
        TestRandom pick(++variant);
        const int routing = static_cast<int>(pick.Below(3));
        const int rotation = static_cast<int>(pick.Below(3));
        const int expert_major = static_cast<int>(pick.Below(2));
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << c.rows << " top_k=" << c.top_k
                     << " model_dim=" << c.model_dim << " hidden_dim="
                     << c.hidden_dim << " threads=" << c.threads
                     << " kind=" << kind << " decode_opt=" << decode_opt
                     << " routing=" << routing << " rotation=" << rotation
                     << " expert_major=" << expert_major);
        LiteRtNvidiaSetMoeDecodeOptOverrideForTest(decode_opt);
        const LiteRtNvidiaMoeArena arena =
            inputs.Rotated(experts.Arena(kind, expert_major), rotation);
        const bool int2 = kind >= 2;
        const auto planned = [&](int32_t normed) {
          return LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, &arena,
                                                          normed);
        };
        LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(-1);
        LiteRtNvidiaSetMoeInt2DualOverrideForTest(-1);
        LiteRtNvidiaSetMoeInt4DualOverrideForTest(-1);
        if (default_environment) {
          // The defaults: INT2 on every tier, INT4 on the narrow ones.
          EXPECT_EQ(planned(0) > 0, int2 || narrow);
        }
        LiteRtNvidiaSetMoeInt2DualOverrideForTest(0);
        LiteRtNvidiaSetMoeInt4DualOverrideForTest(0);
        ASSERT_EQ(planned(0), 0);
        const DualResult two_pass =
            inputs.Run(shape, arena, routing, /*renormalize=*/1,
                       /*select_bf16_prob=*/0);
        LiteRtNvidiaSetMoeInt2DualOverrideForTest(1);
        LiteRtNvidiaSetMoeInt4DualOverrideForTest(1);
        EXPECT_EQ(planned(0) > 0, int2 || narrow);
        LiteRtNvidiaSetMoeInt4DualOverrideForTest(2);
        // A fused norm keeps its own kernels (INT2 experts take no norm).
        if (!int2) EXPECT_EQ(planned(1), 0);
        for (const int32_t setting : {1, 3, 4, 0}) {
          SCOPED_TRACE(::testing::Message() << "sub_tiles=" << setting);
          LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(setting);
          const int32_t sub_tiles = planned(0);
          if (setting != 0) {
            ASSERT_EQ(sub_tiles, setting);
          } else {
            ASSERT_GE(sub_tiles, 1);
            ExpectDeviceSizedSubTiles(shape, sub_tiles);
          }
          const DualResult dual =
              inputs.Run(shape, arena, routing, /*renormalize=*/1,
                         /*select_bf16_prob=*/0);
          ExpectSameDualResult(dual, two_pass);
        }
      }
    }
  }
  // A prefill's shape and a verify step's grouped rows run other kernels.
  LiteRtNvidiaSetMoeInt2DualOverrideForTest(1);
  LiteRtNvidiaSetMoeInt4DualOverrideForTest(2);
  LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(2);
  const DualExperts experts(kExperts, 256, 64, 3);
  LiteRtNvidiaMoeArena arena = experts.Arena(/*kind=*/0, /*expert_major=*/1);
  LiteRtNvidiaMoeShape shape = {4, 4, kExperts, 256, 64, 1, 0};
  EXPECT_EQ(LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, &arena, 0), 2);
  arena.group_rows = 1;
  EXPECT_EQ(LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, &arena, 0), 0);
  arena.group_rows = 0;
  shape.rows = 128;
  EXPECT_EQ(LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, &arena, 0), 0);
  EXPECT_EQ(LiteRtNvidiaMoeDualHiddenSubTilesForTest(nullptr, &arena, 0), 0);
  EXPECT_EQ(LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, nullptr, 0), 0);
}

// The decode launch with the single-pass hidden kernel captured into a CUDA
// graph (cudaStreamCaptureModeThreadLocal, the mode in which a query of the
// device that is not relaxed invalidates the capture) and replayed three
// times while the activations and the routing (logits, or indices and
// weights) are rewritten in place: every replay gives the bits of an eager
// launch over the same inputs. The first capture is of a launch that has yet
// to ask the device for the kernel's occupancy, the second of one that has:
// both hold the same nodes.
TEST(Int4BlockGemvTest, MoeDualDecodeCapturedReplayBitExact) {
  const RestoreMoeHiddenKernels restore;
  constexpr int kExperts = 12;
  struct Case {
    int rows;
    int top_k;
    int model_dim;
    int hidden_dim;
    int gate;
    int kind;  // DualExperts::Arena's
    int routing;
    int renormalize;
    int select_bf16_prob;
    int rotation;
    int32_t sub_tiles;  // 0: sized to the device
  };
  const Case cases[] = {
      // A decode step of INT4 experts: 64 input blocks, 512 hidden dims.
      {1, 8, 2048, 512, 1, 0, 1, 1, 0, 2, 0},
      // The same of centered INT2 experts, FP32 logits.
      {1, 8, 2048, 512, 3, 3, 2, 1, 1, 2, 0},
      // Rows that take several waves of blocks on any device.
      {8, 8, 2048, 512, 1, 2, 1, 0, 1, 0, 0},
      // A verify step's rows, a short last block, the routing given.
      {4, 4, 1024, 96, 2, 1, 0, 1, 0, 1, 3},
      {3, 1, 256, 64, 3, 0, 2, 0, 0, 0, 4},
  };
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  uint64_t seed = 9000;
  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k << " model_dim="
                 << c.model_dim << " hidden_dim=" << c.hidden_dim
                 << " kind=" << c.kind << " routing=" << c.routing
                 << " rotation=" << c.rotation << " sub_tiles=" << c.sub_tiles);
    const LiteRtNvidiaMoeShape shape = {
        c.rows,           c.top_k, kExperts, c.model_dim, c.hidden_dim, c.gate,
        /*unique_rows=*/0};
    const DualExperts experts(kExperts, c.model_dim, c.hidden_dim, ++seed);
    DualInputs inputs(shape, /*rot_d=*/16, ++seed);
    const LiteRtNvidiaMoeArena arena =
        inputs.Rotated(experts.Arena(c.kind, /*expert_major=*/1), c.rotation);
    LiteRtNvidiaSetMoeInt2DualOverrideForTest(1);
    LiteRtNvidiaSetMoeInt4DualOverrideForTest(1);
    LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(c.sub_tiles);
    ASSERT_GT(LiteRtNvidiaMoeDualHiddenSubTilesForTest(&shape, &arena, 0), 0);
    // The graph's own workspace and output; the eager launches take the
    // inputs'.
    auto graph_workspace =
        AllocateCuda(inputs.workspace_bytes + DualInputs::kGuard);
    auto graph_output = AllocateCuda(inputs.OutputBytes());
    ASSERT_TRUE(graph_workspace && graph_output);
    const auto capture = [&](cudaGraph_t* graph, size_t* nodes) {
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      const cudaError_t launched = inputs.Launch(
          shape, arena, c.routing, c.renormalize, c.select_bf16_prob,
          graph_workspace.get(), graph_output.get(), stream);
      ASSERT_EQ(cudaStreamEndCapture(stream, graph), cudaSuccess);
      ASSERT_EQ(launched, cudaSuccess);
      ASSERT_NE(*graph, nullptr);
      ASSERT_EQ(cudaGraphGetNodes(*graph, nullptr, nodes), cudaSuccess);
    };
    cudaGraph_t graph = nullptr;
    size_t nodes = 0;
    LiteRtNvidiaResetMoeDualOccupancyForTest();
    capture(&graph, &nodes);
    ASSERT_NE(graph, nullptr);
    cudaGraph_t warm_graph = nullptr;
    size_t warm_nodes = 0;
    capture(&warm_graph, &warm_nodes);
    ASSERT_NE(warm_graph, nullptr);
    EXPECT_GT(nodes, 0u);
    EXPECT_EQ(nodes, warm_nodes);
    EXPECT_EQ(cudaGraphDestroy(warm_graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    std::vector<uint16_t> previous;
    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "replay=" << replay);
      // The second replay changes the routing alone.
      inputs.Rewrite(++seed, /*activations=*/replay != 1, /*routing=*/true);
      const DualResult eager = inputs.Run(shape, arena, c.routing,
                                          c.renormalize, c.select_bf16_prob);
      DualResult replayed;
      inputs.Prepare(graph_workspace.get(), graph_output.get());
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      inputs.Read(graph_workspace.get(), graph_output.get(), &replayed);
      ExpectSameDualResult(replayed, eager);
      // The graph read what was rewritten.
      EXPECT_TRUE(replayed.output != previous);
      previous = replayed.output;
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// --- Prefill routing and combine (MoeRouteTileKernel, MoeGatherCombineVec) --

// Restores the environment's choice of the prefill kernels at scope exit.
struct RestoreMoePrefillKernels {
  ~RestoreMoePrefillKernels() {
    LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(-1);
    LiteRtNvidiaSetMoeCombineVectorOverrideForTest(-1);
  }
};

struct PrefillCase {
  int rows;
  int top_k;
  int experts;
  int model_dim;
  int hidden_dim;
  int routing;      // RunMoeCase's: 0 mixed, 1 the first top_k experts, 2 even
  int invalid;      // nonzero: some pairs of no expert (-1 and `experts`)
  int unique_rows;  // LiteRtNvidiaMoeShape's
  int host_memory;  // LiteRtNvidiaMoeArena's: tiles of 128 rows
  int kind;         // DualExperts::Arena's
};

// What a prefill launch left: its output's BF16 words and the routing tables
// its GEMMs and its combine read from the workspace.
struct PrefillResult {
  LiteRtNvidiaMoePrefillPlan plan = {};
  std::vector<uint16_t> output;
  std::vector<int32_t> tile_experts;  // [max_tiles]
  std::vector<int32_t> row_source;    // [max_tiles * tile_rows]
  std::vector<int32_t> row_self;      // [max_tiles * tile_rows]
  std::vector<int32_t> pair_row;      // [rows * top_k]
};

// A prefill launch's inputs on the device, a workspace with a guard after
// it and an output with guards around it.
struct PrefillInputs {
  static constexpr size_t kGuard = 4096;
  static constexpr size_t kOutputGuard = 64;
  PrefillCase c;
  LiteRtNvidiaMoeShape shape;
  std::vector<int32_t> indices;  // [rows, top_k]
  size_t workspace_bytes = 0;
  CudaAllocation d_activation;
  CudaAllocation d_indices;
  CudaAllocation d_weights;
  CudaAllocation d_expert_scale;
  CudaAllocation d_workspace;
  CudaAllocation d_output;

  PrefillInputs(const PrefillCase& c, uint64_t seed)
      : c(c), shape{c.rows,       c.top_k, c.experts,    c.model_dim,
                    c.hidden_dim, 1,       c.unique_rows} {
    EXPECT_TRUE(LiteRtNvidiaMoeSupports(&shape));
    workspace_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
    EXPECT_GT(workspace_bytes, 0u);
    TestRandom random(seed);
    std::vector<uint16_t> activation(static_cast<size_t>(c.rows) * c.model_dim);
    for (uint16_t& a : activation) {
      a = FloatToBf16Bits(random.Uniform(-1.0f, 1.0f));
    }
    indices.resize(static_cast<size_t>(c.rows) * c.top_k);
    std::vector<float> weights(indices.size());
    for (int r = 0; r < c.rows; ++r) {
      for (int j = 0; j < c.top_k; ++j) {
        const size_t pair = static_cast<size_t>(r) * c.top_k + j;
        indices[pair] =
            c.routing == 1 ? j
            : c.routing == 2
                ? (r * c.top_k + j) % c.experts
                : (r % 3 == 0 ? j : (r * 5 + j * 3 + r / 7)) % c.experts;
        if (c.invalid != 0 && pair % 11 == 3) indices[pair] = -1;
        if (c.invalid != 0 && pair % 13 == 5) indices[pair] = c.experts;
        weights[pair] = random.Uniform(0.05f, 0.6f);
      }
    }
    if (c.invalid != 0 && c.rows > 2) {
      // A token without an expert.
      for (int j = 0; j < c.top_k; ++j) {
        indices[static_cast<size_t>(2) * c.top_k + j] =
            j % 2 == 0 ? -1 : c.experts;
      }
    }
    std::vector<float> expert_scale(c.experts);
    for (float& s : expert_scale) s = random.Uniform(0.9f, 1.1f);
    d_activation = UploadVector(activation);
    d_indices = UploadVector(indices);
    d_weights = UploadVector(weights);
    d_expert_scale = UploadVector(expert_scale);
    d_workspace = AllocateCuda(workspace_bytes + kGuard);
    d_output = AllocateCuda(OutputBytes() + 2 * kOutputGuard);
  }

  size_t OutputBytes() const {
    return static_cast<size_t>(c.rows) * c.model_dim * sizeof(uint16_t);
  }

  // The launch over `arena` with its output `misalign` bytes (below
  // kOutputGuard / 2) past an address aligned to 16 bytes.
  PrefillResult Run(LiteRtNvidiaMoeArena arena, size_t misalign = 0) const {
    PrefillResult result;
    arena.host_memory = c.host_memory;
    char* const workspace = static_cast<char*>(d_workspace.get());
    char* const output_buffer = static_cast<char*>(d_output.get());
    char* const output = output_buffer + kOutputGuard / 2 + misalign;
    EXPECT_EQ(cudaMemset(workspace, 0x5a, workspace_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemset(workspace + workspace_bytes, 0xa5, kGuard),
              cudaSuccess);
    EXPECT_EQ(cudaMemset(output_buffer, 0xa5, OutputBytes() + 2 * kOutputGuard),
              cudaSuccess);
    EXPECT_EQ(cudaMemset(output, 0xff, OutputBytes()), cudaSuccess);
    EXPECT_TRUE(LiteRtNvidiaMoePrefillPlanForTest(&shape, &arena, workspace,
                                                  output, &result.plan));
    EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4Block(
                  &shape, &arena, d_activation.get(),
                  static_cast<const int32_t*>(d_indices.get()),
                  static_cast<const float*>(d_weights.get()),
                  static_cast<const float*>(d_expert_scale.get()), workspace,
                  output, /*stream=*/nullptr),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint8_t> guard(kGuard);
    EXPECT_EQ(cudaMemcpy(guard.data(), workspace + workspace_bytes, kGuard,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
              static_cast<std::ptrdiff_t>(kGuard))
        << "the launch wrote past its workspace";
    std::vector<uint8_t> buffer(OutputBytes() + 2 * kOutputGuard);
    EXPECT_EQ(cudaMemcpy(buffer.data(), output_buffer, buffer.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    const size_t before = kOutputGuard / 2 + misalign;
    EXPECT_EQ(std::count(buffer.begin(), buffer.begin() + before, 0xa5),
              static_cast<std::ptrdiff_t>(before))
        << "the launch wrote before its output";
    EXPECT_EQ(
        std::count(buffer.begin() + before + OutputBytes(), buffer.end(), 0xa5),
        static_cast<std::ptrdiff_t>(buffer.size() - before - OutputBytes()))
        << "the launch wrote past its output";
    result.output.resize(OutputBytes() / sizeof(uint16_t));
    std::memcpy(result.output.data(), buffer.data() + before, OutputBytes());
    const size_t padded =
        static_cast<size_t>(result.plan.max_tiles) * result.plan.tile_rows;
    const auto table = [workspace](size_t offset, size_t count,
                                   std::vector<int32_t>* values) {
      values->resize(count);
      EXPECT_EQ(cudaMemcpy(values->data(), workspace + offset,
                           count * sizeof(int32_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
    };
    table(result.plan.tile_experts, result.plan.max_tiles,
          &result.tile_experts);
    table(result.plan.row_source, padded, &result.row_source);
    table(result.plan.row_self, padded, &result.row_self);
    table(result.plan.pair_row, indices.size(), &result.pair_row);
    return result;
  }
};

void ExpectSameOutputBits(const std::vector<uint16_t>& got,
                          const std::vector<uint16_t>& want) {
  ASSERT_FALSE(got.empty());
  ASSERT_EQ(got.size(), want.size());
  size_t unwritten = 0;
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    unwritten += std::isfinite(Bf16BitsToFloat(got[i])) ? 0 : 1;
    if (got[i] != want[i] && mismatches++ == 0) first = i;
  }
  EXPECT_EQ(unwritten, 0u) << "of " << got.size();
  EXPECT_EQ(mismatches, 0u)
      << "output words of " << got.size() << ", first at " << first;
}

// The routing tables of a prefill launch against the routing itself: an
// expert's tiles follow those of the experts before it, its pairs' rows
// first (in any order: the kernels place them as their atomics fall), then
// zero rows up to the end of the last block of 64 rows that holds a pair,
// then unused rows; tiles past the last expert's are unused.
void ExpectPrefillTables(const PrefillInputs& in, const PrefillResult& r) {
  const int tile_rows = r.plan.tile_rows;
  const int top_k = in.c.top_k;
  const bool compact = in.c.unique_rows != 0;
  const int32_t pairs = static_cast<int32_t>(in.indices.size());
  ASSERT_TRUE(tile_rows == 64 || tile_rows == 128);
  ASSERT_EQ(tile_rows, in.c.host_memory != 0 ? 128 : r.plan.tile_rows);
  std::vector<std::vector<int32_t>> expert_pairs(in.c.experts);
  for (int32_t pair = 0; pair < pairs; ++pair) {
    const int32_t e = in.indices[pair];
    if (e >= 0 && e < in.c.experts) expert_pairs[e].push_back(pair);
  }
  size_t errors = 0;
  const auto expect = [&errors](bool ok, const char* what, int64_t e,
                                int64_t at, int64_t got) {
    if (ok) return;
    if (errors++ < 8) {
      ADD_FAILURE() << what << ": expert " << e << " at " << at << " got "
                    << got;
    }
  };
  int tile = 0;
  for (int e = 0; e < in.c.experts; ++e) {
    const std::vector<int32_t>& mine = expert_pairs[e];
    const int count = static_cast<int>(mine.size());
    const int tiles = (count + tile_rows - 1) / tile_rows;
    ASSERT_LE(tile + tiles, r.plan.max_tiles);
    const int first_row = tile * tile_rows;
    for (int t = 0; t < tiles; ++t) {
      expect(r.tile_experts[tile + t] == e, "tile_experts", e, tile + t,
             r.tile_experts[tile + t]);
    }
    // The tokens (or with unique_rows the pairs) the expert's rows hold.
    std::vector<int32_t> held;
    std::vector<int32_t> want;
    for (int i = 0; i < count; ++i) {
      const int row = first_row + i;
      if (compact) {
        const int32_t pair = r.row_self[row];
        const bool valid = pair >= 0 && pair < pairs;
        expect(valid && r.row_source[row] == pair / top_k, "row_source", e, row,
               r.row_source[row]);
        held.push_back(pair);
        want.push_back(mine[i]);
      } else {
        expect(r.row_self[row] == row, "row_self", e, row, r.row_self[row]);
        held.push_back(r.row_source[row]);
        want.push_back(mine[i] / top_k);
      }
    }
    std::sort(held.begin(), held.end());
    std::sort(want.begin(), want.end());
    expect(held == want, "the expert's rows", e, first_row, count);
    std::vector<uint8_t> taken(count, 0);
    for (const int32_t pair : mine) {
      const int32_t row = r.pair_row[pair];
      if (compact) {
        expect(row == pair, "pair_row", e, pair, row);
        continue;
      }
      const bool inside = row >= first_row && row < first_row + count;
      expect(inside && r.row_source[row] == pair / top_k &&
                 taken[row - first_row] == 0,
             "pair_row", e, pair, row);
      if (inside) taken[row - first_row] = 1;
    }
    for (int i = count; i < tiles * tile_rows; ++i) {
      const int row = first_row + i;
      const bool zero_row = i / 64 * 64 < count;
      const int32_t source = zero_row ? -1 : -2;
      const int32_t self = !zero_row ? -2 : compact ? -1 : row;
      expect(r.row_source[row] == source, "padding row_source", e, row,
             r.row_source[row]);
      expect(r.row_self[row] == self, "padding row_self", e, row,
             r.row_self[row]);
    }
    tile += tiles;
  }
  for (int t = tile; t < r.plan.max_tiles; ++t) {
    expect(r.tile_experts[t] == -1, "unused tile_experts", -1, t,
           r.tile_experts[t]);
    for (int i = 0; i < tile_rows; ++i) {
      const int row = t * tile_rows + i;
      expect(r.row_source[row] == -2 && r.row_self[row] == -2, "unused row", -1,
             row, r.row_source[row]);
    }
  }
  EXPECT_EQ(errors, 0u);
}

// One routing and tiling kernel gives the tables of the five kernels it
// replaces (to the order of an expert's pairs within its rows, which neither
// fixes) and the launch the same output bits: experts 7, 128, 256 and 1024
// (every thread an expert), rows 9, 64, 130, 1000 and 1024, the three
// routings (an expert with every row and experts with none among them),
// pairs of no expert, rows gathered ahead and on the fly (unique_rows), tiles
// of 64 and of 128 rows (host_memory), INT4 and INT2 experts; up to 65536
// pairs, above which the launch keeps the five kernels.
TEST(Int4BlockGemvTest, MoePrefillFusedRouteMatchesLegacyBitForBit) {
  const RestoreMoePrefillKernels restore;
  struct Experts {
    int experts;
    int model_dim;
    int hidden_dim;
  };
  const Experts expert_sets[] = {
      {7, 128, 64}, {128, 64, 128}, {256, 64, 64}, {1024, 64, 64}};
  int covered_invalid[2] = {};
  int covered_kind[DualExperts::kKinds] = {};
  uint64_t variant = 0;
  for (const Experts& set : expert_sets) {
    const DualExperts experts(set.experts, set.model_dim, set.hidden_dim,
                              set.experts);
    for (const int rows : {9, 64, 130, 1000, 1024}) {
      for (const int routing : {0, 1, 2}) {
        for (const int unique_rows : {0, 1}) {
          for (const int host_memory : {0, 1}) {
            TestRandom pick(++variant);
            const int top_ks[3] = {1, 4, std::min(8, set.experts)};
            const int top_k = top_ks[pick.Below(3)];
            const int invalid = static_cast<int>(pick.Below(2));
            // INT2 experts are device memory's.
            const int kind = static_cast<int>(
                pick.Below(host_memory != 0 ? 2 : DualExperts::kKinds));
            const PrefillCase c = {
                rows,    top_k,   set.experts, set.model_dim, set.hidden_dim,
                routing, invalid, unique_rows, host_memory,   kind};
            SCOPED_TRACE(::testing::Message()
                         << "rows=" << rows << " top_k=" << top_k
                         << " experts=" << set.experts << " routing=" << routing
                         << " invalid=" << invalid
                         << " unique_rows=" << unique_rows
                         << " host_memory=" << host_memory << " kind=" << kind);
            ++covered_invalid[invalid];
            ++covered_kind[kind];
            const PrefillInputs inputs(c, 100 + variant);
            const LiteRtNvidiaMoeArena arena =
                experts.Arena(kind, /*expert_major=*/1);
            LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(0);
            const PrefillResult legacy = inputs.Run(arena);
            ASSERT_EQ(legacy.plan.fused_route, 0);
            ExpectPrefillTables(inputs, legacy);
            LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(1);
            const PrefillResult fused = inputs.Run(arena);
            ASSERT_EQ(fused.plan.fused_route, 1);
            ASSERT_EQ(fused.plan.tile_rows, legacy.plan.tile_rows);
            ASSERT_EQ(fused.plan.max_tiles, legacy.plan.max_tiles);
            ExpectPrefillTables(inputs, fused);
            EXPECT_TRUE(fused.tile_experts == legacy.tile_experts);
            ExpectSameOutputBits(fused.output, legacy.output);
          }
        }
      }
    }
  }
  EXPECT_GT(covered_invalid[0], 0);
  EXPECT_GT(covered_invalid[1], 0);
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    EXPECT_GT(covered_kind[kind], 0) << kind;
  }
  // 65536 pairs are the most the one kernel takes; one more token keeps the
  // five kernels. On by default.
  const DualExperts experts(64, 64, 64, 77);
  for (const int rows : {2048, 2049}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows);
    const PrefillCase c = {rows, 32, 64, 64, 64, 0, 1, 1, 0, 0};
    const PrefillInputs inputs(c, 200 + rows);
    const LiteRtNvidiaMoeArena arena = experts.Arena(0, /*expert_major=*/1);
    LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(0);
    const PrefillResult legacy = inputs.Run(arena);
    EXPECT_EQ(legacy.plan.fused_route, 0);
    ExpectPrefillTables(inputs, legacy);
    LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(1);
    const PrefillResult fused = inputs.Run(arena);
    EXPECT_EQ(fused.plan.fused_route, rows * 32 <= 65536 ? 1 : 0);
    ExpectPrefillTables(inputs, fused);
    ExpectSameOutputBits(fused.output, legacy.output);
    LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(-1);
    if (std::getenv("LITERT_NVIDIA_MOE_PREFILL_FUSED_ROUTE") == nullptr) {
      EXPECT_EQ(inputs.Run(arena).plan.fused_route, rows * 32 <= 65536 ? 1 : 0);
    }
  }
}

// The gather-combine of eight columns a thread gives the bits of the one of
// a column a thread: top_k 1 to 32, pairs and whole tokens of no expert,
// model dims of 8 to 512 words of eight columns (512: two a thread), rows
// gathered ahead and on the fly, both routing kernels. An output that is not
// aligned to 16 bytes takes the scalar kernel, with the same bits; nothing
// is written outside the output either way.
TEST(Int4BlockGemvTest, MoeGatherCombineVectorMatchesScalarBitForBit) {
  const RestoreMoePrefillKernels restore;
  const PrefillCase cases[] = {
      {9, 1, 7, 64, 64, 0, 1, 1, 0, 0},
      {64, 4, 16, 320, 64, 2, 0, 0, 0, 1},
      {130, 8, 32, 2048, 64, 0, 1, 1, 0, 2},
      {33, 32, 40, 128, 128, 2, 1, 1, 0, 0},
      {17, 2, 4, 4096, 64, 1, 0, 0, 1, 0},
      {200, 8, 256, 256, 64, 0, 1, 1, 0, 3},
      {1024, 8, 64, 192, 64, 2, 1, 0, 0, 1},
  };
  uint64_t seed = 300;
  for (const PrefillCase& c : cases) {
    const DualExperts experts(c.experts, c.model_dim, c.hidden_dim, ++seed);
    const PrefillInputs inputs(c, ++seed);
    const LiteRtNvidiaMoeArena arena =
        experts.Arena(c.kind, /*expert_major=*/1);
    for (const int32_t fused_route : {1, 0}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << c.rows << " top_k=" << c.top_k
                   << " experts=" << c.experts << " model_dim=" << c.model_dim
                   << " routing=" << c.routing << " invalid=" << c.invalid
                   << " unique_rows=" << c.unique_rows << " kind=" << c.kind
                   << " fused_route=" << fused_route);
      LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(fused_route);
      LiteRtNvidiaSetMoeCombineVectorOverrideForTest(0);
      const PrefillResult scalar = inputs.Run(arena);
      ASSERT_EQ(scalar.plan.vector_combine, 0);
      LiteRtNvidiaSetMoeCombineVectorOverrideForTest(1);
      const PrefillResult vector = inputs.Run(arena);
      ASSERT_EQ(vector.plan.vector_combine, 1);
      ExpectSameOutputBits(vector.output, scalar.output);
      for (const size_t misalign : {2, 8, 14}) {
        SCOPED_TRACE(::testing::Message() << "misalign=" << misalign);
        const PrefillResult misaligned = inputs.Run(arena, misalign);
        ASSERT_EQ(misaligned.plan.vector_combine, 0);
        ExpectSameOutputBits(misaligned.output, scalar.output);
      }
      LiteRtNvidiaSetMoeCombineVectorOverrideForTest(-1);
      if (std::getenv("LITERT_NVIDIA_MOE_COMBINE_VECTOR") == nullptr) {
        // On by default.
        EXPECT_EQ(inputs.Run(arena).plan.vector_combine, 1);
      }
    }
  }
}

// --- Staged decode of an arena in host memory --------------------------------

struct HostDeleter {
  void operator()(void* pointer) const { cudaFreeHost(pointer); }
};
using HostAllocation = std::unique_ptr<void, HostDeleter>;

// The pieces of a DualExperts copied to page-locked host memory that is
// mapped for the device (cudaHostAllocMapped), each `misalign` bytes past an
// address aligned to 16 bytes.
struct MappedExperts {
  struct Piece {
    const void* device = nullptr;  // the DualExperts' piece
    uint8_t* host = nullptr;       // its copy, as the host addresses it
    const void* mapped = nullptr;  // and as the device does
    size_t bytes = 0;
  };
  std::vector<Piece> pieces;
  std::vector<HostAllocation> allocations;

  MappedExperts(const DualExperts& experts, int count, int model_dim,
                int hidden_dim, size_t misalign) {
    Add(experts.gate, static_cast<size_t>(hidden_dim) * count, model_dim,
        misalign);
    Add(experts.up, static_cast<size_t>(hidden_dim) * count, model_dim,
        misalign);
    Add(experts.down, static_cast<size_t>(model_dim) * count, hidden_dim,
        misalign);
  }

  void Add(const DualExperts::Projection& p, size_t rows, size_t cols,
           size_t misalign) {
    AddPiece(p.int4, rows * cols / 2, misalign);
    AddPiece(p.int2, rows * cols / 4, misalign);
    AddPiece(p.fractions, rows * (cols / 32), misalign);
    AddPiece(p.maxima, rows * sizeof(uint16_t), misalign);
    AddPiece(p.halves, rows * (cols / 32) * sizeof(uint16_t), misalign);
  }

  void AddPiece(const CudaAllocation& device, size_t bytes, size_t misalign) {
    void* host = nullptr;
    ASSERT_EQ(cudaHostAlloc(&host, bytes + 16,
                            cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    allocations.emplace_back(host);
    void* mapped = nullptr;
    ASSERT_EQ(cudaHostGetDevicePointer(&mapped, host, 0), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(static_cast<char*>(host) + misalign, device.get(),
                         bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    Piece piece;
    piece.device = device.get();
    piece.host = static_cast<uint8_t*>(host) + misalign;
    piece.mapped = static_cast<const char*>(mapped) + misalign;
    piece.bytes = bytes;
    pieces.push_back(piece);
  }

  const Piece* Find(const void* device) const {
    for (const Piece& piece : pieces) {
      if (piece.device == device) return &piece;
    }
    return nullptr;
  }

  // `arena` (a DualExperts::Arena) over the copies, told to be host memory.
  LiteRtNvidiaMoeArena Remap(LiteRtNvidiaMoeArena arena) const {
    const auto mapped = [this](const void* device) -> const void* {
      if (device == nullptr) return nullptr;
      const Piece* piece = Find(device);
      EXPECT_NE(piece, nullptr);
      return piece != nullptr ? piece->mapped : nullptr;
    };
    arena.gate = static_cast<const uint8_t*>(mapped(arena.gate));
    arena.up = static_cast<const uint8_t*>(mapped(arena.up));
    arena.down = static_cast<const uint8_t*>(mapped(arena.down));
    arena.gate_scales = mapped(arena.gate_scales);
    arena.up_scales = mapped(arena.up_scales);
    arena.down_scales = mapped(arena.down_scales);
    arena.gate_scale_max = mapped(arena.gate_scale_max);
    arena.up_scale_max = mapped(arena.up_scale_max);
    arena.down_scale_max = mapped(arena.down_scale_max);
    arena.host_memory = 1;
    return arena;
  }
};

// A stage's buffer: zero-filled, with bytes after it that the launches must
// leave as they are.
struct TestStage {
  static constexpr size_t kGuard = 4096;
  size_t bytes = 0;
  CudaAllocation buffer;
  LiteRtNvidiaMoeStage stage = {};

  TestStage(const LiteRtNvidiaMoeShape& shape,
            const LiteRtNvidiaMoeArena& arena, int32_t slots, int32_t sticky) {
    bytes = LiteRtNvidiaMoeStageBytes(&shape, &arena, slots);
    EXPECT_GT(bytes, static_cast<size_t>(4096));
    buffer = AllocateCuda(bytes + kGuard);
    if (!buffer) return;
    EXPECT_EQ(cudaMemset(buffer.get(), 0, bytes), cudaSuccess);
    EXPECT_EQ(
        cudaMemset(static_cast<char*>(buffer.get()) + bytes, 0xa5, kGuard),
        cudaSuccess);
    stage.buffer = buffer.get();
    stage.slots = slots;
    stage.sticky = sticky;
  }

  void ExpectGuard() const {
    std::vector<uint8_t> guard(kGuard);
    ASSERT_EQ(
        cudaMemcpy(guard.data(), static_cast<const char*>(buffer.get()) + bytes,
                   kGuard, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
              static_cast<std::ptrdiff_t>(kGuard))
        << "the launch wrote past its stage";
  }

  void Counters(uint64_t* hits, uint64_t* copies) const {
    ASSERT_EQ(LiteRtNvidiaMoeStageCounters(&stage, hits, copies), cudaSuccess);
  }
};

// The staged launch of a DualInputs, routed as DualInputs::Launch's.
cudaError_t LaunchStaged(const DualInputs& in,
                         const LiteRtNvidiaMoeShape& shape,
                         const LiteRtNvidiaMoeArena& source,
                         const LiteRtNvidiaMoeStage& stage, int routing,
                         int renormalize, int select_bf16_prob, void* workspace,
                         void* output, cudaStream_t stream) {
  const auto* expert_scale = static_cast<const float*>(in.d_expert_scale.get());
  if (routing == 0) {
    return LiteRtNvidiaLaunchMoeInt4BlockStaged(
        &shape, &source, &stage, in.d_activation.get(),
        static_cast<const int32_t*>(in.d_indices.get()),
        static_cast<const float*>(in.d_weights.get()), expert_scale, workspace,
        output, stream);
  }
  return LiteRtNvidiaLaunchMoeInt4BlockLogitsStaged(
      &shape, &source, &stage, in.d_activation.get(),
      routing == 1 ? in.d_logits_bf16.get() : in.d_logits_fp32.get(),
      DualInputs::kLogitsOffset, in.LogitsStride(), renormalize,
      select_bf16_prob, /*logits_fp32=*/routing == 1 ? 0 : 1, expert_scale,
      workspace, output, stream);
}

// An eager staged launch in the inputs' own workspace and output.
DualResult RunStaged(const DualInputs& in, const LiteRtNvidiaMoeShape& shape,
                     const LiteRtNvidiaMoeArena& source, const TestStage& stage,
                     int routing, int renormalize, int select_bf16_prob) {
  DualResult result;
  in.Prepare(in.d_workspace.get(), in.d_output.get());
  EXPECT_EQ(LaunchStaged(in, shape, source, stage.stage, routing, renormalize,
                         select_bf16_prob, in.d_workspace.get(),
                         in.d_output.get(), /*stream=*/nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  in.Read(in.d_workspace.get(), in.d_output.get(), &result);
  stage.ExpectGuard();
  return result;
}

// The decode launch over an arena in mapped host memory through a stage gives
// every row the bits of the launch over the same arena in device memory with
// its rows not grouped: INT4 experts with compact and with FP16 scales and
// native INT2 experts of both mappings (which the kernels do not read from
// host memory), sources in both row orders and at addresses that are and are
// not aligned to 16 bytes, rows 1, 3 and 8, top_k 1 to 9 (the fused down
// kernel and the kernel per pair), every thread tier, hidden dims of 32 to
// 96, as many slots as top_k, a few more and as many as there are (64 of 80
// experts), sticky and not, launched twice (the second finds its experts
// staged), a routing given with pairs of no expert and experts met twice,
// BF16 and FP32 logits, and no, one and two stages of hidden rotation.
TEST(Int4BlockGemvTest, MoeStagedDecodeMatchesDeviceBitForBit) {
  const RestoreMoeHiddenKernels restore;
  struct Dims {
    int experts;
    int model_dim;
    int hidden_dim;
  };
  const Dims dims[] = {{12, 256, 64},
                       {12, 2048, 96},
                       {80, 1024, 32},
                       {6, 2816, 64},
                       {5, 4096, 32}};
  int covered_kind[DualExperts::kKinds][2][2] = {};  // order, misaligned
  int covered_routing[3] = {};
  int covered_rotation[3] = {};
  int covered_sticky[2] = {};
  int covered_slots[3] = {};
  int covered_grouped = 0;
  uint64_t variant = 0;
  for (const Dims& d : dims) {
    const DualExperts experts(d.experts, d.model_dim, d.hidden_dim,
                              31 * d.model_dim + d.hidden_dim);
    const MappedExperts aligned(experts, d.experts, d.model_dim, d.hidden_dim,
                                /*misalign=*/0);
    const MappedExperts misaligned(experts, d.experts, d.model_dim,
                                   d.hidden_dim, /*misalign=*/8);
    const int most = std::min<int>(d.experts, kLiteRtNvidiaMoeStageMaxSlots);
    for (const int rows : {1, 3, 8}) {
      for (const int wanted_top_k : {1, 4, 8, 9}) {
        const int top_k = std::min(wanted_top_k, d.experts);
        LiteRtNvidiaMoeShape shape = {rows,
                                      top_k,
                                      d.experts,
                                      d.model_dim,
                                      d.hidden_dim,
                                      /*gate=*/1,
                                      /*unique_rows=*/0};
        const DualInputs inputs(shape, /*rot_d=*/16, 3000 + variant);
        for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
          // The rest of the matrix, drawn per launch; the counts below hold
          // every value to have been drawn.
          TestRandom pick(7000 + ++variant);
          const int routing = static_cast<int>(pick.Below(3));
          const int renormalize = static_cast<int>(pick.Below(2));
          const int select_bf16_prob = static_cast<int>(pick.Below(2));
          const int rotation = static_cast<int>(pick.Below(3));
          const int expert_major = static_cast<int>(pick.Below(2));
          const int32_t sticky = static_cast<int32_t>(pick.Below(2));
          const int odd = static_cast<int>(pick.Below(2));
          const int slots_choice = static_cast<int>(pick.Below(3));
          const int grouped = static_cast<int>(pick.Below(2));
          shape.gate = 1 + static_cast<int>(pick.Below(3));
          const int32_t slots = slots_choice == 0   ? top_k
                                : slots_choice == 1 ? std::min(top_k + 3, most)
                                                    : most;
          SCOPED_TRACE(::testing::Message()
                       << "experts=" << d.experts << " rows=" << rows
                       << " top_k=" << top_k << " model_dim=" << d.model_dim
                       << " hidden_dim=" << d.hidden_dim
                       << " gate=" << shape.gate << " kind=" << kind
                       << " expert_major=" << expert_major
                       << " misaligned=" << odd << " slots=" << slots
                       << " sticky=" << sticky << " routing=" << routing
                       << " renormalize=" << renormalize << " select_bf16_prob="
                       << select_bf16_prob << " rotation=" << rotation);
          ++covered_kind[kind][expert_major][odd];
          ++covered_routing[routing];
          ++covered_rotation[rotation];
          ++covered_sticky[sticky];
          ++covered_slots[slots_choice];
          const LiteRtNvidiaMoeArena device =
              inputs.Rotated(experts.Arena(kind, expert_major), rotation);
          const DualResult want =
              inputs.Run(shape, device, routing, renormalize, select_bf16_prob);
          LiteRtNvidiaMoeArena source =
              (odd != 0 ? misaligned : aligned).Remap(device);
          if (kind >= 2 && grouped != 0) {
            // INT2 rows that the arena asks to be grouped are staged, and get
            // the bits of rows that are not.
            source.group_rows = 1;
            ++covered_grouped;
          }
          const TestStage stage(shape, source, slots, sticky);
          ASSERT_TRUE(stage.buffer);
          ASSERT_TRUE(
              LiteRtNvidiaMoeStagedSupports(&shape, &source, &stage.stage));
          for (int launch = 0; launch < 2; ++launch) {
            SCOPED_TRACE(::testing::Message() << "launch=" << launch);
            const DualResult got =
                RunStaged(inputs, shape, source, stage, routing, renormalize,
                          select_bf16_prob);
            ExpectSameOutputBits(got.output, want.output);
          }
          // Every routed pair of an expert was found in a slot or had its
          // expert copied; logits route top_k experts a row.
          uint64_t routed = static_cast<uint64_t>(rows) * top_k;
          std::vector<int32_t> row_experts;
          if (routing == 0) {
            routed = 0;
            for (size_t pair = 0; pair < inputs.indices.size(); ++pair) {
              const int32_t e = inputs.indices[pair];
              if (e < 0 || e >= d.experts) continue;
              ++routed;
              if (pair < static_cast<size_t>(top_k)) row_experts.push_back(e);
            }
          }
          uint64_t hits = 0;
          uint64_t copies = 0;
          stage.Counters(&hits, &copies);
          EXPECT_EQ(hits + copies, 2 * routed);
          if (rows == 1 && sticky != 0) {
            // The second launch copied nothing.
            std::sort(row_experts.begin(), row_experts.end());
            const uint64_t distinct =
                routing == 0
                    ? static_cast<uint64_t>(
                          std::unique(row_experts.begin(), row_experts.end()) -
                          row_experts.begin())
                    : static_cast<uint64_t>(top_k);
            EXPECT_EQ(copies, distinct);
          }
        }
      }
    }
  }
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    for (int i = 0; i < 4; ++i) {
      EXPECT_GT(covered_kind[kind][i / 2][i % 2], 0)
          << "kind=" << kind << " expert_major=" << i / 2
          << " misaligned=" << i % 2;
    }
  }
  for (int i = 0; i < 3; ++i) {
    EXPECT_GT(covered_routing[i], 0) << i;
    EXPECT_GT(covered_rotation[i], 0) << i;
    EXPECT_GT(covered_slots[i], 0) << i;
  }
  EXPECT_GT(covered_sticky[0], 0);
  EXPECT_GT(covered_sticky[1], 0);
  EXPECT_GT(covered_grouped, 0);
}

// The plan of a stage's slots on the host, by the rules the launch documents:
// the pairs whose expert a slot holds keep it; each other expert takes the
// slot used longest ago that the row does not use, the lowest such slot among
// equals; a stage that is not sticky forgets its experts before every row.
struct StageModel {
  bool sticky;
  uint64_t epoch = 0;
  uint64_t hits = 0;
  uint64_t copies = 0;
  std::vector<int32_t> tag;
  std::vector<uint64_t> age;

  StageModel(int slots, bool sticky)
      : sticky(sticky), tag(slots, 0), age(slots, 0) {}

  int Find(int32_t expert) const {
    for (size_t s = 0; s < tag.size(); ++s) {
      if (tag[s] == expert + 1) return static_cast<int>(s);
    }
    return -1;
  }

  void Plan(const int32_t* indices, int top_k, int experts) {
    ++epoch;
    if (!sticky) std::fill(tag.begin(), tag.end(), 0);
    const auto routed = [experts](int32_t e) { return e >= 0 && e < experts; };
    for (int j = 0; j < top_k; ++j) {
      if (!routed(indices[j])) continue;
      const int slot = Find(indices[j]);
      if (slot >= 0) age[slot] = epoch;
    }
    for (int j = 0; j < top_k; ++j) {
      if (!routed(indices[j])) continue;
      int slot = Find(indices[j]);
      if (slot >= 0) {
        ++hits;
      } else {
        for (size_t s = 0; s < tag.size(); ++s) {
          if (age[s] != epoch && (slot < 0 || age[s] < age[slot])) {
            slot = static_cast<int>(s);
          }
        }
        ASSERT_GE(slot, 0);
        tag[slot] = indices[j] + 1;
        ++copies;
      }
      age[slot] = epoch;
    }
  }
};

// A sticky stage keeps its experts between launches and counts what it found
// and what it copied; a stage that is not copies what every row routes. The
// counts over a sequence of routings (experts kept, evicted, met twice, of no
// expert, rows of a verify step) are the host model's, and the outputs the
// device arena's throughout. That a found expert is served from its slot and
// not read again shows with the source overwritten after a launch.
TEST(Int4BlockGemvTest, MoeStagedStickySlotsCountHitsAndCopies) {
  const RestoreMoeHiddenKernels restore;
  constexpr int kExperts = 12;
  constexpr int kTopK = 4;
  constexpr int kSlots = 6;
  constexpr int kModelDim = 256;
  constexpr int kHiddenDim = 64;
  const DualExperts experts(kExperts, kModelDim, kHiddenDim, 41);
  const LiteRtNvidiaMoeShape one = {1,
                                    kTopK,
                                    kExperts,
                                    kModelDim,
                                    kHiddenDim,
                                    /*gate=*/1,
                                    /*unique_rows=*/0};
  LiteRtNvidiaMoeShape three = one;
  three.rows = 3;
  DualInputs inputs_one(one, /*rot_d=*/16, 51);
  DualInputs inputs_three(three, /*rot_d=*/16, 52);
  struct Step {
    int rows;
    int32_t indices[3 * kTopK];
  };
  const Step steps[] = {
      {1, {0, 1, 2, 3}},   {1, {0, 1, 2, 3}},
      {1, {2, 3, 4, 5}},   {1, {6, 7, 0, 1}},
      {1, {5, 5, -1, 12}}, {3, {0, 1, 2, 3, 8, 9, 10, 11, 3, 3, 0, 8}},
      {1, {11, 10, 9, 8}}, {3, {4, -1, 4, 6, 12, 12, -1, -5, 7, 6, 5, 4}},
  };
  const auto set_indices = [](DualInputs* inputs, const int32_t* indices,
                              int count) {
    inputs->indices.assign(indices, indices + count);
    DualInputs::Write(inputs->d_indices, inputs->indices);
  };
  const MappedExperts mapped(experts, kExperts, kModelDim, kHiddenDim,
                             /*misalign=*/0);
  for (const int kind : {0, 3}) {
    for (const int32_t sticky : {1, 0}) {
      const LiteRtNvidiaMoeArena device =
          experts.Arena(kind, /*expert_major=*/1);
      const LiteRtNvidiaMoeArena source = mapped.Remap(device);
      const TestStage stage(one, source, kSlots, sticky);
      ASSERT_TRUE(stage.buffer);
      StageModel model(kSlots, sticky != 0);
      int index = 0;
      for (const Step& step : steps) {
        SCOPED_TRACE(::testing::Message() << "kind=" << kind << " sticky="
                                          << sticky << " step=" << index);
        DualInputs& inputs = step.rows == 1 ? inputs_one : inputs_three;
        set_indices(&inputs, step.indices, step.rows * kTopK);
        const DualResult want =
            inputs.Run(inputs.shape, device, /*routing=*/0, 1, 0);
        const DualResult got =
            RunStaged(inputs, inputs.shape, source, stage, /*routing=*/0, 1, 0);
        ExpectSameOutputBits(got.output, want.output);
        for (int r = 0; r < step.rows; ++r) {
          model.Plan(step.indices + r * kTopK, kTopK, kExperts);
        }
        uint64_t hits = ~0ULL;
        uint64_t copies = ~0ULL;
        stage.Counters(&hits, &copies);
        EXPECT_EQ(hits, model.hits);
        EXPECT_EQ(copies, model.copies);
        // The first steps by hand: four experts copied; the same four again;
        // two of them and two more.
        if (index == 0) {
          EXPECT_EQ(hits, 0u);
          EXPECT_EQ(copies, 4u);
        } else if (index == 1) {
          EXPECT_EQ(hits, sticky != 0 ? 4u : 0u);
          EXPECT_EQ(copies, sticky != 0 ? 4u : 8u);
        } else if (index == 2) {
          EXPECT_EQ(hits, sticky != 0 ? 6u : 0u);
          EXPECT_EQ(copies, sticky != 0 ? 6u : 12u);
        }
        ++index;
      }
    }
  }
  // The source's gate weights overwritten after a launch: the sticky stage
  // that ran it still gives the launch's bits (it reads nothing), an empty
  // stage and a stage that is not sticky give others (they copy), and with
  // the source restored the latter gives the launch's bits again while the
  // sticky one that copied the overwritten bytes keeps them.
  const int32_t routing[kTopK] = {0, 1, 2, 3};
  set_indices(&inputs_one, routing, kTopK);
  const MappedExperts scratch(experts, kExperts, kModelDim, kHiddenDim,
                              /*misalign=*/0);
  const LiteRtNvidiaMoeArena device = experts.Arena(0, /*expert_major=*/1);
  const LiteRtNvidiaMoeArena source = scratch.Remap(device);
  const DualResult want = inputs_one.Run(one, device, /*routing=*/0, 1, 0);
  const auto staged = [&](const TestStage& stage) {
    return RunStaged(inputs_one, one, source, stage, /*routing=*/0, 1, 0)
        .output;
  };
  const TestStage held(one, source, kSlots, /*sticky=*/1);
  const TestStage empty(one, source, kSlots, /*sticky=*/1);
  const TestStage loose(one, source, kSlots, /*sticky=*/0);
  ASSERT_TRUE(held.buffer && empty.buffer && loose.buffer);
  ExpectSameOutputBits(staged(held), want.output);
  ExpectSameOutputBits(staged(loose), want.output);
  const MappedExperts::Piece* gate = scratch.Find(device.gate);
  ASSERT_NE(gate, nullptr);
  for (size_t i = 0; i < gate->bytes; ++i) gate->host[i] ^= 0xff;
  ExpectSameOutputBits(staged(held), want.output);
  EXPECT_TRUE(staged(empty) != want.output);
  EXPECT_TRUE(staged(loose) != want.output);
  for (size_t i = 0; i < gate->bytes; ++i) gate->host[i] ^= 0xff;
  ExpectSameOutputBits(staged(held), want.output);
  ExpectSameOutputBits(staged(loose), want.output);
  EXPECT_TRUE(staged(empty) != want.output);
}

// The staged launch captured into a CUDA graph
// (cudaStreamCaptureModeThreadLocal) and replayed three times while the
// activations and the routing (logits, or indices and weights) are rewritten
// in place: every replay gives the bits of an eager launch over the arena in
// device memory. The capture itself runs nothing (the stage stays empty), and
// the stage's state, which the replays carry from one to the next, changes no
// output.
TEST(Int4BlockGemvTest, MoeStagedCapturedReplayBitExact) {
  const RestoreMoeHiddenKernels restore;
  constexpr int kExperts = 12;
  struct Case {
    int rows;
    int top_k;
    int model_dim;
    int hidden_dim;
    int gate;
    int kind;  // DualExperts::Arena's
    int expert_major;
    int routing;
    int renormalize;
    int select_bf16_prob;
    int rotation;
    int32_t slots;
    int32_t sticky;
  };
  const Case cases[] = {
      // A decode step of INT4 experts: 64 input blocks, 512 hidden dims.
      {1, 8, 2048, 512, 1, 0, 1, 1, 1, 0, 2, 8, 1},
      // The same of centered INT2 experts, FP32 logits, more slots.
      {1, 8, 2048, 512, 3, 3, 1, 2, 1, 1, 2, 12, 1},
      // A verify step's rows, the routing given, a stage that is not sticky.
      {4, 4, 1024, 96, 2, 1, 0, 0, 1, 0, 1, 6, 0},
      {3, 2, 256, 64, 3, 2, 0, 1, 0, 0, 0, 5, 1},
  };
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  uint64_t seed = 11000;
  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k
                 << " model_dim=" << c.model_dim
                 << " hidden_dim=" << c.hidden_dim << " kind=" << c.kind
                 << " routing=" << c.routing << " rotation=" << c.rotation
                 << " slots=" << c.slots << " sticky=" << c.sticky);
    const LiteRtNvidiaMoeShape shape = {
        c.rows,           c.top_k, kExperts, c.model_dim, c.hidden_dim, c.gate,
        /*unique_rows=*/0};
    const DualExperts experts(kExperts, c.model_dim, c.hidden_dim, ++seed);
    const MappedExperts mapped(experts, kExperts, c.model_dim, c.hidden_dim,
                               /*misalign=*/0);
    DualInputs inputs(shape, /*rot_d=*/16, ++seed);
    const LiteRtNvidiaMoeArena device =
        inputs.Rotated(experts.Arena(c.kind, c.expert_major), c.rotation);
    const LiteRtNvidiaMoeArena source = mapped.Remap(device);
    const TestStage stage(shape, source, c.slots, c.sticky);
    ASSERT_TRUE(stage.buffer);
    ASSERT_TRUE(LiteRtNvidiaMoeStagedSupports(&shape, &source, &stage.stage));
    // The graph's own workspace and output; the eager launches take the
    // inputs'.
    auto graph_workspace =
        AllocateCuda(inputs.workspace_bytes + DualInputs::kGuard);
    auto graph_output = AllocateCuda(inputs.OutputBytes());
    ASSERT_TRUE(graph_workspace && graph_output);
    // The capture is of a launch that has yet to ask the device anything.
    LiteRtNvidiaResetMoeDualOccupancyForTest();
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t launched = LaunchStaged(
        inputs, shape, source, stage.stage, c.routing, c.renormalize,
        c.select_bf16_prob, graph_workspace.get(), graph_output.get(), stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(launched, cudaSuccess);
    ASSERT_NE(graph, nullptr);
    uint64_t hits = ~0ULL;
    uint64_t copies = ~0ULL;
    stage.Counters(&hits, &copies);
    EXPECT_EQ(hits, 0u);
    EXPECT_EQ(copies, 0u);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    std::vector<uint16_t> previous;
    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "replay=" << replay);
      // The second replay changes the routing alone.
      inputs.Rewrite(++seed, /*activations=*/replay != 1, /*routing=*/true);
      const DualResult eager = inputs.Run(shape, device, c.routing,
                                          c.renormalize, c.select_bf16_prob);
      DualResult replayed;
      inputs.Prepare(graph_workspace.get(), graph_output.get());
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      inputs.Read(graph_workspace.get(), graph_output.get(), &replayed);
      ExpectSameOutputBits(replayed.output, eager.output);
      // The graph read what was rewritten.
      EXPECT_TRUE(replayed.output != previous);
      previous = replayed.output;
    }
    stage.Counters(&hits, &copies);
    EXPECT_GT(copies, 0u);
    stage.ExpectGuard();
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// What the staged launches refuse, each next to what they take: the caller
// then runs the existing launch. A refused launch launches nothing, and the
// existing launches go on refusing INT2 experts in host memory.
TEST(Int4BlockGemvTest, MoeStagedRejectsWhatItDoesNotTake) {
  constexpr int kExperts = 12;
  constexpr int kTopK = 4;
  constexpr int kSlots = 6;
  constexpr int kModelDim = 256;
  constexpr int kHiddenDim = 64;
  const DualExperts experts(kExperts, kModelDim, kHiddenDim, 71);
  const MappedExperts mapped(experts, kExperts, kModelDim, kHiddenDim,
                             /*misalign=*/0);
  const LiteRtNvidiaMoeShape shape = {2,
                                      kTopK,
                                      kExperts,
                                      kModelDim,
                                      kHiddenDim,
                                      /*gate=*/1,
                                      /*unique_rows=*/0};
  const DualInputs inputs(shape, /*rot_d=*/16, 72);
  const LiteRtNvidiaMoeArena device_int4 = experts.Arena(0, 1);
  const LiteRtNvidiaMoeArena device_int2 = experts.Arena(3, 1);
  const LiteRtNvidiaMoeArena int4 = mapped.Remap(device_int4);
  const LiteRtNvidiaMoeArena int4_halves = mapped.Remap(experts.Arena(1, 1));
  const LiteRtNvidiaMoeArena int2 = mapped.Remap(device_int2);

  // The bytes of a stage: the header and the pieces, each a multiple of 256
  // bytes. They do not depend on the rows.
  const auto round = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
  const size_t product = static_cast<size_t>(kHiddenDim) * kModelDim;
  const size_t maxima =
      2 * round(kSlots * static_cast<size_t>(kHiddenDim) * 2) +
      round(kSlots * static_cast<size_t>(kModelDim) * 2);
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&shape, &int4, kSlots),
            4096 + 3 * round(kSlots * product / 2) +
                3 * round(kSlots * product / 32) + maxima);
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&shape, &int4_halves, kSlots),
            4096 + 3 * round(kSlots * product / 2) +
                3 * round(kSlots * product / 32 * 2));
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&shape, &int2, kSlots),
            4096 + 3 * round(kSlots * product / 4) +
                3 * round(kSlots * product / 32) + maxima);
  LiteRtNvidiaMoeShape prefill = shape;
  prefill.rows = 1000;
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&prefill, &int4, kSlots),
            LiteRtNvidiaMoeStageBytes(&shape, &int4, kSlots));
  LiteRtNvidiaMoeShape many = shape;
  many.experts = 80;
  EXPECT_GT(LiteRtNvidiaMoeStageBytes(&many, &int4, 64), 0u);
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&many, &int4, 65), 0u);
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&shape, &int4, kTopK - 1), 0u);
  EXPECT_GT(LiteRtNvidiaMoeStageBytes(&shape, &int4, kTopK), 0u);
  EXPECT_GT(LiteRtNvidiaMoeStageBytes(&shape, &int4, kExperts), 0u);
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&shape, &int4, kExperts + 1), 0u);
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(nullptr, &int4, kSlots), 0u);
  EXPECT_EQ(LiteRtNvidiaMoeStageBytes(&shape, nullptr, kSlots), 0u);

  // What is taken: both codes, through stages of their own.
  const TestStage taken_int4(shape, int4, kSlots, /*sticky=*/1);
  const TestStage taken_int2(shape, int2, kSlots, /*sticky=*/1);
  ASSERT_TRUE(taken_int4.buffer && taken_int2.buffer);
  ASSERT_TRUE(LiteRtNvidiaMoeStagedSupports(&shape, &int4, &taken_int4.stage));
  ASSERT_TRUE(LiteRtNvidiaMoeStagedSupports(&shape, &int2, &taken_int2.stage));
  ExpectSameOutputBits(
      RunStaged(inputs, shape, int4, taken_int4, /*routing=*/0, 1, 0).output,
      inputs.Run(shape, device_int4, /*routing=*/0, 1, 0).output);
  ExpectSameOutputBits(
      RunStaged(inputs, shape, int2, taken_int2, /*routing=*/1, 1, 0).output,
      inputs.Run(shape, device_int2, /*routing=*/1, 1, 0).output);

  // What is refused, over a stage that then holds what it held: nothing.
  const TestStage untouched(shape, int4, kSlots, /*sticky=*/1);
  ASSERT_TRUE(untouched.buffer);
  const void* const activation = inputs.d_activation.get();
  const auto* const indices =
      static_cast<const int32_t*>(inputs.d_indices.get());
  const auto* const weights = static_cast<const float*>(inputs.d_weights.get());
  const auto* const scale =
      static_cast<const float*>(inputs.d_expert_scale.get());
  const void* const logits = inputs.d_logits_bf16.get();
  void* const workspace = inputs.d_workspace.get();
  void* const output = inputs.d_output.get();
  const int32_t stride = inputs.LogitsStride();
  const auto launch = [&](const LiteRtNvidiaMoeShape* s,
                          const LiteRtNvidiaMoeArena* a,
                          const LiteRtNvidiaMoeStage* stage) {
    return LiteRtNvidiaLaunchMoeInt4BlockStaged(s, a, stage, activation,
                                                indices, weights, scale,
                                                workspace, output, nullptr);
  };
  const auto launch_logits = [&](const LiteRtNvidiaMoeShape* s,
                                 const LiteRtNvidiaMoeArena* a,
                                 const LiteRtNvidiaMoeStage* stage) {
    return LiteRtNvidiaLaunchMoeInt4BlockLogitsStaged(
        s, a, stage, activation, logits, DualInputs::kLogitsOffset, stride, 1,
        0, /*logits_fp32=*/0, scale, workspace, output, nullptr);
  };
  const auto refused = [&](const char* what, const LiteRtNvidiaMoeShape* s,
                           const LiteRtNvidiaMoeArena* a,
                           const LiteRtNvidiaMoeStage* stage) {
    SCOPED_TRACE(what);
    EXPECT_FALSE(LiteRtNvidiaMoeStagedSupports(s, a, stage));
    EXPECT_EQ(launch(s, a, stage), cudaErrorInvalidValue);
    EXPECT_EQ(launch_logits(s, a, stage), cudaErrorInvalidValue);
  };
  const LiteRtNvidiaMoeStage* const stage = &untouched.stage;
  const auto with_slots = [&](int32_t slots) {
    LiteRtNvidiaMoeStage other = untouched.stage;
    other.slots = slots;
    return other;
  };

  refused("no shape", nullptr, &int4, stage);
  refused("no arena", &shape, nullptr, stage);
  refused("no stage", &shape, &int4, nullptr);
  {
    LiteRtNvidiaMoeShape s = shape;
    s.rows = kLiteRtNvidiaInt4BlockGemvMaxRows + 1;
    refused("a prefill's rows", &s, &int4, stage);
    s.rows = kLiteRtNvidiaInt4BlockGemvMaxRows;
    EXPECT_TRUE(LiteRtNvidiaMoeStagedSupports(&s, &int4, stage));
    s = shape;
    s.top_k = 33;
    refused("top_k past 32", &s, &int4, stage);
    s = shape;
    s.hidden_dim = 48;
    refused("a hidden dim that is no multiple of 32", &s, &int4, stage);
  }
  {
    LiteRtNvidiaMoeStage other = untouched.stage;
    other.buffer = nullptr;
    refused("no buffer", &shape, &int4, &other);
    other.buffer = static_cast<char*>(untouched.stage.buffer) + 16;
    refused("a buffer that is not aligned to 256 bytes", &shape, &int4, &other);
    other = with_slots(kTopK - 1);
    refused("fewer slots than top_k", &shape, &int4, &other);
    other = with_slots(kExperts + 1);
    refused("more slots than experts", &shape, &int4, &other);
    other = with_slots(65);
    refused("more than 64 slots", &many, &int4, &other);
    other = with_slots(64);
    EXPECT_TRUE(LiteRtNvidiaMoeStagedSupports(&many, &int4, &other));
    other = with_slots(kTopK);
    EXPECT_TRUE(LiteRtNvidiaMoeStagedSupports(&shape, &int4, &other));
  }
  {
    // A router or dense pieces: the fused launches', which are not staged.
    LiteRtNvidiaMoeArena a = int4;
    a.router = int4.gate;
    refused("a router", &shape, &a, stage);
    a = int4;
    a.router_scales = int4.gate_scales;
    refused("router scales", &shape, &a, stage);
    a = int4;
    a.dense_gate_up = int4.gate;
    refused("a dense gate and up", &shape, &a, stage);
    a = int4;
    a.dense_gate_up_scales = int4.gate_scales;
    refused("dense gate and up scales", &shape, &a, stage);
    a = int4;
    a.dense_down = int4.down;
    refused("a dense down", &shape, &a, stage);
    a = int4;
    a.dense_down_scales = int4.down_scales;
    refused("dense down scales", &shape, &a, stage);
  }
  {
    // INT4 rows grouped by expert round as the tensor cores do. One row is
    // not grouped, rotated rows are not, and INT2 rows are staged ungrouped.
    LiteRtNvidiaMoeArena a = int4;
    a.group_rows = 1;
    refused("INT4 rows grouped by expert", &shape, &a, stage);
    LiteRtNvidiaMoeShape one = shape;
    one.rows = 1;
    EXPECT_TRUE(LiteRtNvidiaMoeStagedSupports(&one, &a, stage));
    const LiteRtNvidiaMoeArena rotated = inputs.Rotated(a, 2);
    EXPECT_TRUE(LiteRtNvidiaMoeStagedSupports(&shape, &rotated, stage));
    a = int2;
    a.group_rows = 1;
    EXPECT_TRUE(LiteRtNvidiaMoeStagedSupports(&shape, &a, &taken_int2.stage));
  }
  {
    // Codes and scales no decode launch takes, and pieces that are missing.
    LiteRtNvidiaMoeArena a = int2;
    a.compact_scales = 0;
    refused("INT2 without compact scales", &shape, &a, stage);
    a = int2;
    a.centered = 2;
    refused("an INT2 mapping that is neither", &shape, &a, stage);
    a = int4;
    a.weight_bits = 3;
    refused("codes of three bits", &shape, &a, stage);
    a = int4;
    a.centered = 1;
    refused("centered INT4", &shape, &a, stage);
    a = int4;
    a.gate = nullptr;
    refused("no gate weights", &shape, &a, stage);
    a = int4;
    a.down_scales = nullptr;
    refused("no down scales", &shape, &a, stage);
    a = int4;
    a.up_scale_max = nullptr;
    refused("compact scales without maxima", &shape, &a, stage);
    a = inputs.Rotated(int4, 2);
    a.hidden_rot_q2 = nullptr;
    refused("a second rotation stage without the first", &shape, &a, stage);
    a = inputs.Rotated(int4, 2);
    a.hidden_rot_d = 48;
    refused("a rotation block that does not divide the row", &shape, &a, stage);
  }
  // Arguments that are missing or do not fit.
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockStaged(&shape, &int4, stage, nullptr,
                                                 indices, weights, scale,
                                                 workspace, output, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockStaged(
                &shape, &int4, stage, activation, nullptr, weights, scale,
                workspace, output, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockStaged(
                &shape, &int4, stage, activation, indices, nullptr, scale,
                workspace, output, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockStaged(
                &shape, &int4, stage, activation, indices, weights, nullptr,
                workspace, output, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockStaged(
                &shape, &int4, stage, activation, indices, weights, scale,
                nullptr, output, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockStaged(
                &shape, &int4, stage, activation, indices, weights, scale,
                workspace, nullptr, nullptr),
            cudaErrorInvalidValue);
  const auto logits_launch = [&](const void* row_logits, int32_t offset,
                                 int32_t row_stride) {
    return LiteRtNvidiaLaunchMoeInt4BlockLogitsStaged(
        &shape, &int4, stage, activation, row_logits, offset, row_stride, 1, 0,
        /*logits_fp32=*/0, scale, workspace, output, nullptr);
  };
  EXPECT_EQ(logits_launch(nullptr, DualInputs::kLogitsOffset, stride),
            cudaErrorInvalidValue);
  EXPECT_EQ(logits_launch(logits, -1, stride), cudaErrorInvalidValue);
  EXPECT_EQ(logits_launch(logits, 0, kExperts - 1), cudaErrorInvalidValue);
  EXPECT_EQ(logits_launch(logits, stride - kExperts + 1, stride),
            cudaErrorInvalidValue);
  uint64_t hits = 0;
  uint64_t copies = 0;
  EXPECT_EQ(LiteRtNvidiaMoeStageCounters(nullptr, &hits, &copies),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaMoeStageCounters(stage, nullptr, &copies),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaMoeStageCounters(stage, &hits, nullptr),
            cudaErrorInvalidValue);

  // Nothing was launched: the stage is as it was filled, and no error is
  // left behind.
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<uint8_t> front(untouched.bytes, 0xff);
  ASSERT_EQ(cudaMemcpy(front.data(), untouched.buffer.get(), front.size(),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(std::count(front.begin(), front.end(), 0),
            static_cast<std::ptrdiff_t>(front.size()));
  untouched.ExpectGuard();

  // The existing launches refuse INT2 experts in host memory as before.
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4Block(&shape, &int2, activation, indices,
                                           weights, scale, workspace, output,
                                           nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeInt4BlockLogits(
                &shape, &int2, activation, logits, DualInputs::kLogitsOffset,
                stride, 1, 0, scale, workspace, output, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// --- Prefill: the hidden rotation with the down GEMM's row scaling ----------

// Restores the environment's choice of the rotation launches at scope exit.
struct RestoreMoeRotationScaleFused {
  ~RestoreMoeRotationScaleFused() {
    LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(-1);
    LiteRtNvidiaSetMoeHiddenRotationFusedForTest(-1);
    LiteRtNvidiaSetMoeHiddenRotationStagedForTest(-1);
  }
};

// The nodes of the CUDA graph a launch of the inputs is captured into
// (cudaStreamCaptureModeThreadLocal). The capture runs nothing.
size_t CapturedNodes(const DualInputs& in, const LiteRtNvidiaMoeShape& shape,
                     const LiteRtNvidiaMoeArena& arena, int routing,
                     int renormalize, int select_bf16_prob,
                     cudaStream_t stream) {
  size_t nodes = 0;
  EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t launched =
      in.Launch(shape, arena, routing, renormalize, select_bf16_prob,
                in.d_workspace.get(), in.d_output.get(), stream);
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  EXPECT_EQ(launched, cudaSuccess);
  if (graph != nullptr) {
    EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  return nodes;
}

// A prefill whose rows are gathered on the fly rotates its hidden rows and
// scales them for the down GEMM in one launch where the scaled rotation
// takes them, with the bits of the two launches: INT4 experts with compact
// and with FP16 scales, INT2 experts of both mappings, the routing given
// (pairs of no expert among them) and from BF16 and FP32 logits, tiles of 64
// and of 128 rows. That the one launch ran shows in the nodes of the launch's
// graph, which are fewer than the two launches'. Where it does not take the
// rows (a shape of the rotation's other kernel, one stage, rows gathered
// ahead, a rotation matrix that is not aligned, the rotation's own two stages
// as two launches) the nodes are the same, and so are the bits.
TEST(Int4BlockGemvTest, MoePrefillRotationScaleFusedMatchesUnfusedBitForBit) {
  const RestoreMoePrefillKernels restore_prefill;
  const RestoreMoeRotationScaleFused restore;
  constexpr int kExperts = 12;
  // The shapes the tests below hold the scaled rotation to take, and not.
  ASSERT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(512, 32));
  ASSERT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(128, 32));
  ASSERT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(704, 32));
  struct Case {
    int rows;
    int top_k;
    int model_dim;
    int hidden_dim;
    int rot_d;
    int gate;
    int kind;  // DualExperts::Arena's
    int unique_rows;
    int stages;
    int routing;
    int host_memory;
    int misaligned_q2;   // q2 four bytes past an address aligned to 16
    int rotation_fused;  // 0: the rotation's two stages as two launches
    bool taken;          // by the scaled rotation, in a default environment
  };
  const Case cases[] = {
      {130, 8, 128, 512, 32, 1, 0, 1, 2, 0, 0, 0, 1, true},
      {9, 1, 64, 128, 32, 2, 1, 1, 2, 1, 0, 0, 1, true},
      {1000, 4, 64, 128, 32, 3, 2, 1, 2, 2, 0, 0, 1, true},
      {64, 8, 256, 512, 32, 1, 3, 1, 2, 1, 0, 0, 1, true},
      {200, 2, 64, 128, 32, 2, 0, 1, 2, 0, 1, 0, 1, true},
      {129, 3, 64, 512, 32, 3, 3, 1, 2, 2, 0, 0, 1, true},
      // A shape of the rotation's other kernel.
      {130, 4, 64, 704, 32, 1, 0, 1, 2, 0, 0, 0, 1, false},
      // One stage.
      {130, 4, 64, 512, 32, 2, 2, 1, 1, 1, 0, 0, 1, false},
      // Rows gathered ahead of the GEMMs.
      {130, 4, 64, 512, 32, 3, 1, 0, 2, 0, 0, 0, 1, false},
      // A q2 that is not aligned to 16 bytes.
      {130, 4, 64, 512, 32, 1, 3, 1, 2, 2, 0, 1, 1, false},
      // The rotation's own stages as two launches, which round differently.
      {130, 4, 64, 512, 32, 2, 0, 1, 2, 1, 0, 0, 0, false},
  };
  const bool default_environment =
      std::getenv("LITERT_NVIDIA_MOE_ROTATION_SCALE_FUSED") == nullptr &&
      std::getenv("LITERT_NVIDIA_MOE_ROTATION_FUSED") == nullptr &&
      std::getenv("LITERT_NVIDIA_MOE_ROTATION_STAGED") == nullptr;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  uint64_t seed = 13000;
  int taken = 0;
  int declined = 0;
  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k
                 << " model_dim=" << c.model_dim
                 << " hidden_dim=" << c.hidden_dim << " kind=" << c.kind
                 << " unique_rows=" << c.unique_rows << " stages=" << c.stages
                 << " routing=" << c.routing << " host_memory=" << c.host_memory
                 << " misaligned_q2=" << c.misaligned_q2
                 << " rotation_fused=" << c.rotation_fused);
    const LiteRtNvidiaMoeShape shape = {c.rows,       c.top_k,      kExperts,
                                        c.model_dim,  c.hidden_dim, c.gate,
                                        c.unique_rows};
    ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));
    const DualExperts experts(kExperts, c.model_dim, c.hidden_dim, ++seed);
    const DualInputs inputs(shape, c.rot_d, ++seed);
    LiteRtNvidiaMoeArena arena =
        inputs.Rotated(experts.Arena(c.kind, /*expert_major=*/1), c.stages);
    arena.host_memory = c.host_memory;
    const size_t q2_bytes =
        static_cast<size_t>(c.rot_d) * c.rot_d * sizeof(float);
    auto shifted_q2 = AllocateCuda(q2_bytes + 16);
    ASSERT_TRUE(shifted_q2);
    if (c.misaligned_q2 != 0) {
      float* const q2 = reinterpret_cast<float*>(
          static_cast<char*>(shifted_q2.get()) + sizeof(float));
      ASSERT_EQ(cudaMemcpy(q2, arena.hidden_rot_q2, q2_bytes,
                           cudaMemcpyDeviceToDevice),
                cudaSuccess);
      arena.hidden_rot_q2 = q2;
    }
    LiteRtNvidiaSetMoeHiddenRotationFusedForTest(c.rotation_fused != 0 ? -1
                                                                       : 0);
    LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(0);
    const size_t nodes_two = CapturedNodes(inputs, shape, arena, c.routing,
                                           /*renormalize=*/1, 0, stream);
    const DualResult two =
        inputs.Run(shape, arena, c.routing, /*renormalize=*/1, 0);
    LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(1);
    const size_t nodes_one = CapturedNodes(inputs, shape, arena, c.routing,
                                           /*renormalize=*/1, 0, stream);
    const DualResult one =
        inputs.Run(shape, arena, c.routing, /*renormalize=*/1, 0);
    ASSERT_GT(nodes_two, 0u);
    ExpectSameOutputBits(one.output, two.output);
    if (nodes_one < nodes_two) {
      ++taken;
    } else {
      ++declined;
      EXPECT_EQ(nodes_one, nodes_two);
    }
    if (default_environment) {
      EXPECT_EQ(nodes_one < nodes_two, c.taken);
      // On by default.
      LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(-1);
      EXPECT_EQ(CapturedNodes(inputs, shape, arena, c.routing,
                              /*renormalize=*/1, 0, stream),
                nodes_one);
    }
    LiteRtNvidiaSetMoeHiddenRotationFusedForTest(-1);
  }
  if (default_environment) {
    EXPECT_GT(taken, 0);
    EXPECT_GT(declined, 0);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// The prefill launch with one routing kernel, the scaled rotation and the
// vectorized combine captured into a CUDA graph
// (cudaStreamCaptureModeThreadLocal) and replayed three times while the
// activations and the routing (logits, or indices and weights) are rewritten
// in place: every replay gives the bits of an eager launch over the same
// inputs, and of an eager launch with the three switches off. A prefill that
// takes none of them replays likewise.
TEST(Int4BlockGemvTest, MoePrefillCapturedReplayBitExact) {
  const RestoreMoePrefillKernels restore_prefill;
  const RestoreMoeRotationScaleFused restore;
  constexpr int kExperts = 12;
  constexpr int kRotD = 32;
  struct Case {
    int rows;
    int top_k;
    int model_dim;
    int hidden_dim;
    int gate;
    int kind;  // DualExperts::Arena's
    int unique_rows;
    int stages;
    int routing;
    int renormalize;
    int select_bf16_prob;
    bool fused;  // the pipeline of the three switches
  };
  const Case cases[] = {
      // INT4 experts routed from BF16 logits.
      {130, 8, 128, 512, 1, 0, 1, 2, 1, 1, 0, true},
      // Centered INT2 experts routed from FP32 logits, a chunk's rows.
      {1024, 4, 64, 128, 3, 3, 1, 2, 2, 1, 1, true},
      {64, 8, 256, 512, 2, 2, 1, 2, 1, 0, 0, true},
      // Rows gathered ahead, one stage, the routing given: the launches
      // before the switches.
      {200, 4, 64, 512, 1, 1, 0, 1, 0, 1, 0, false},
  };
  const bool rotation_default =
      std::getenv("LITERT_NVIDIA_MOE_ROTATION_FUSED") == nullptr &&
      std::getenv("LITERT_NVIDIA_MOE_ROTATION_STAGED") == nullptr;
  const auto set_switches = [](int32_t mode) {
    LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(mode);
    LiteRtNvidiaSetMoeCombineVectorOverrideForTest(mode);
    LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(mode);
  };
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  uint64_t seed = 15000;
  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k << " model_dim="
                 << c.model_dim << " hidden_dim=" << c.hidden_dim
                 << " kind=" << c.kind << " unique_rows=" << c.unique_rows
                 << " stages=" << c.stages << " routing=" << c.routing);
    const LiteRtNvidiaMoeShape shape = {c.rows,       c.top_k,      kExperts,
                                        c.model_dim,  c.hidden_dim, c.gate,
                                        c.unique_rows};
    ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));
    const DualExperts experts(kExperts, c.model_dim, c.hidden_dim, ++seed);
    DualInputs inputs(shape, kRotD, ++seed);
    const LiteRtNvidiaMoeArena arena =
        inputs.Rotated(experts.Arena(c.kind, /*expert_major=*/1), c.stages);
    const int32_t mode = c.fused ? 1 : 0;
    // The graph's own workspace and output; the eager launches take the
    // inputs'.
    auto graph_workspace =
        AllocateCuda(inputs.workspace_bytes + DualInputs::kGuard);
    auto graph_output = AllocateCuda(inputs.OutputBytes());
    ASSERT_TRUE(graph_workspace && graph_output);
    set_switches(mode);
    LiteRtNvidiaMoePrefillPlan plan = {};
    ASSERT_TRUE(LiteRtNvidiaMoePrefillPlanForTest(
        &shape, &arena, graph_workspace.get(), graph_output.get(), &plan));
    EXPECT_EQ(plan.fused_route, mode);
    EXPECT_EQ(plan.vector_combine, mode);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t launched = inputs.Launch(
        shape, arena, c.routing, c.renormalize, c.select_bf16_prob,
        graph_workspace.get(), graph_output.get(), stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(launched, cudaSuccess);
    ASSERT_NE(graph, nullptr);
    size_t nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
    if (c.fused) {
      // The graph holds the one rotation launch (a node less than with the
      // rotation and the scaling apart) and the one routing kernel (five
      // nodes less than with the memset and the five kernels).
      LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(0);
      const size_t nodes_two_launches =
          CapturedNodes(inputs, shape, arena, c.routing, c.renormalize,
                        c.select_bf16_prob, stream);
      LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(1);
      if (rotation_default) EXPECT_LT(nodes, nodes_two_launches);
      LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(0);
      const size_t nodes_five_kernels =
          CapturedNodes(inputs, shape, arena, c.routing, c.renormalize,
                        c.select_bf16_prob, stream);
      LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(1);
      EXPECT_EQ(nodes + 5, nodes_five_kernels);
    }
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    std::vector<uint16_t> previous;
    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "replay=" << replay);
      // The second replay changes the routing alone.
      inputs.Rewrite(++seed, /*activations=*/replay != 1, /*routing=*/true);
      const DualResult eager = inputs.Run(shape, arena, c.routing,
                                          c.renormalize, c.select_bf16_prob);
      set_switches(0);
      const DualResult legacy = inputs.Run(shape, arena, c.routing,
                                           c.renormalize, c.select_bf16_prob);
      set_switches(mode);
      DualResult replayed;
      inputs.Prepare(graph_workspace.get(), graph_output.get());
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      inputs.Read(graph_workspace.get(), graph_output.get(), &replayed);
      ExpectSameOutputBits(replayed.output, eager.output);
      ExpectSameOutputBits(replayed.output, legacy.output);
      // The graph read what was rewritten.
      EXPECT_TRUE(replayed.output != previous);
      previous = replayed.output;
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// --- Multi-item stage plan and staged layer-block launches -------------------

int PopCount64(uint64_t value) {
  int count = 0;
  while (value != 0) {
    value &= value - 1;
    ++count;
  }
  return count;
}

TEST(Int4BlockGemvHostTest, MoeBlockStageWavesTable) {
  const auto waves = [](int32_t rows, int32_t top_k, int32_t experts,
                        int32_t slots, bool group_rows, int32_t slot_rows = 0,
                        int32_t compact_scales = 1,
                        const float* hidden_rot_q2 = nullptr) {
    LiteRtNvidiaMoeShape shape = {rows, top_k, experts, 2816, 704, 1, 0};
    LiteRtNvidiaMoeArena arena = {};
    arena.compact_scales = compact_scales;
    arena.group_rows = group_rows ? 1 : 0;
    arena.hidden_rot_q2 = hidden_rot_q2;
    return LiteRtNvidiaMoeBlockStageWaves(&shape, &arena, slots, slot_rows);
  };

  // Reference wave counts (grouped and ungrouped).
  EXPECT_EQ(waves(1, 8, 128, 8, false), 1);
  EXPECT_EQ(waves(5, 8, 128, 40, true), 1);
  EXPECT_EQ(waves(5, 8, 128, 39, true), 2);
  EXPECT_EQ(waves(5, 8, 128, 20, true), 2);
  EXPECT_EQ(waves(5, 8, 128, 19, true), 3);
  EXPECT_EQ(waves(5, 8, 128, 8, true), 5);
  EXPECT_EQ(waves(8, 8, 128, 64, true), 1);
  EXPECT_EQ(waves(8, 8, 128, 63, true), 2);
  EXPECT_EQ(waves(8, 8, 128, 8, true), 8);
  EXPECT_EQ(waves(5, 8, 128, 39, false), 2);
  EXPECT_EQ(waves(5, 8, 128, 16, false), 3);
  EXPECT_EQ(waves(5, 8, 128, 8, false), 5);
  EXPECT_EQ(waves(8, 8, 128, 24, false), 3);
  EXPECT_EQ(waves(5, 8, 128, 24, false), 2);
  EXPECT_EQ(waves(5, 8, 128, 23, false), 3);
  EXPECT_EQ(waves(8, 8, 32, 32, true), 1);
  EXPECT_EQ(waves(8, 8, 48, 40, true), 2);
  EXPECT_EQ(waves(5, 8, 128, 7, true), 0);
  EXPECT_EQ(waves(9, 8, 128, 64, true), 0);

  // slot_rows != 0, compact_scales == 0, and hidden rotation disable grouping.
  EXPECT_EQ(waves(5, 8, 128, 23, true, /*slot_rows=*/0), 2);
  EXPECT_EQ(waves(5, 8, 128, 23, true, /*slot_rows=*/1), 3);
  EXPECT_EQ(waves(5, 8, 128, 23, true, /*slot_rows=*/0, /*compact_scales=*/0),
            3);
  const float dummy_q2 = 1.0f;
  EXPECT_EQ(waves(5, 8, 128, 23, true, /*slot_rows=*/0, /*compact_scales=*/1,
                  &dummy_q2),
            3);

  // GroupsRows workspace-fit check: 8 * 6 * 12 = 576 > RoundUp256(8 * 24 * 2)
  // = 512, so rows are not grouped (floor(16 / 6) = 2 rows/wave -> 4 waves,
  // whereas grouped would be ceil(48 / 16) = 3).
  EXPECT_EQ(waves(8, 6, 24, 16, true, /*slot_rows=*/0), 4);
  // With 32 experts, RoundUp256(8 * 32 * 2) = 512 still < 576; with 40
  // experts, RoundUp256(8 * 40 * 2) = 768 >= 576 -> grouped -> 3 waves.
  EXPECT_EQ(waves(8, 6, 40, 16, true, /*slot_rows=*/0), 3);

  // Small shape {rows, 2, 16} waves.
  EXPECT_EQ(waves(1, 2, 16, 2, true), 1);
  EXPECT_EQ(waves(3, 2, 16, 2, true), 3);
  EXPECT_EQ(waves(3, 2, 16, 4, true), 2);
  EXPECT_EQ(waves(3, 2, 16, 16, true), 1);
  EXPECT_EQ(waves(8, 2, 16, 2, true), 8);
  EXPECT_EQ(waves(8, 2, 16, 4, true), 4);
  EXPECT_EQ(waves(8, 2, 16, 16, true), 1);
  EXPECT_EQ(waves(8, 3, 16, 16, false), 1);

  // Invalid and null arguments return 0.
  EXPECT_EQ(waves(0, 8, 128, 8, true), 0);
  EXPECT_EQ(waves(1, 0, 128, 8, true), 0);
  EXPECT_EQ(waves(1, 8, 0, 8, true), 0);
  EXPECT_EQ(waves(1, 8, 128, 65, true), 0);
  EXPECT_EQ(waves(1, 8, 16, 17, false), 0);
  LiteRtNvidiaMoeShape valid_shape = {1, 8, 128, 2816, 704, 1, 0};
  LiteRtNvidiaMoeArena valid_arena = {};
  EXPECT_EQ(LiteRtNvidiaMoeBlockStageWaves(nullptr, &valid_arena, 8, 0), 0);
  EXPECT_EQ(LiteRtNvidiaMoeBlockStageWaves(&valid_shape, nullptr, 8, 0), 0);
}

TEST(Int4BlockGemvHostTest, MoeStagePlanReferenceInvariants) {
  // Hand-crafted edge cases: empty slots first, hits before evictions,
  // duplicates, invalid ids, LRU tie-break by lowest index, sticky 0/1,
  // overflow (> slots distinct experts), count 0, and aliasing.
  {
    LiteRtNvidiaMoeStagePlanState state = {};
    int32_t in1[4] = {10, 20, 30, 40};
    int32_t out1[4] = {};
    LiteRtNvidiaMoeStagePlanReference(&state, in1, 4, 128, 4, /*sticky=*/1,
                                      out1);
    EXPECT_EQ(state.epoch, 1u);
    EXPECT_EQ(state.hits, 0u);
    EXPECT_EQ(state.copies, 4u);
    EXPECT_EQ(state.copy_mask, 0xfu);
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(out1[i], i);
      EXPECT_EQ(state.tag[i], in1[i] + 1);
      EXPECT_EQ(state.age[i], 1u);
    }
    // Age slots differently: touch 10 at epoch 2, 20 at epoch 3, 30 at epoch 4.
    int32_t single = 10;
    int32_t out_s = -1;
    LiteRtNvidiaMoeStagePlanReference(&state, &single, 1, 128, 4, 1, &out_s);
    EXPECT_EQ(out_s, 0);
    single = 20;
    LiteRtNvidiaMoeStagePlanReference(&state, &single, 1, 128, 4, 1, &out_s);
    EXPECT_EQ(out_s, 1);
    single = 30;
    LiteRtNvidiaMoeStagePlanReference(&state, &single, 1, 128, 4, 1, &out_s);
    EXPECT_EQ(out_s, 2);
    // Now ages are {2, 3, 4, 1}: slot 3 (expert 40) is oldest!
    // Request {50, 60, 70, 40}: hits-before-evictions MUST keep expert 40 in
    // slot 3 and evict slots 0, 1, 2 (ages 2, 3, 4) in LRU order!
    int32_t in2[4] = {50, 60, 70, 40};
    int32_t out2[4] = {};
    LiteRtNvidiaMoeStagePlanReference(&state, in2, 4, 128, 4, 1, out2);
    EXPECT_EQ(out2[0], 0);
    EXPECT_EQ(out2[1], 1);
    EXPECT_EQ(out2[2], 2);
    EXPECT_EQ(out2[3], 3);
    EXPECT_EQ(state.copy_mask, 0x7u);
    EXPECT_EQ(state.tag[3], 41);

    // Overflow (> slots distinct valid experts): existing hits preserved,
    // excess items get -1 and do not increment hits or copies.
    const uint64_t hits_before = state.hits;
    const uint64_t copies_before = state.copies;
    int32_t in3[6] = {100, 101, 102, 103, 104, 40};
    int32_t out3[6] = {};
    LiteRtNvidiaMoeStagePlanReference(&state, in3, 6, 128, 4, 1, out3);
    EXPECT_EQ(out3[5], 3);  // expert 40 kept as hit
    EXPECT_EQ(out3[0], 0);  // slots 0, 1, 2 evicted in lowest-index tie order
    EXPECT_EQ(out3[1], 1);
    EXPECT_EQ(out3[2], 2);
    EXPECT_EQ(out3[3], -1);  // overflow
    EXPECT_EQ(out3[4], -1);  // overflow
    EXPECT_EQ(state.hits - hits_before, 1u);
    EXPECT_EQ(state.copies - copies_before, 3u);

    // Count 0 advances epoch, clears copy_mask, keeps tags/ages when sticky=1.
    const LiteRtNvidiaMoeStagePlanState before_empty = state;
    LiteRtNvidiaMoeStagePlanReference(&state, nullptr, 0, 128, 4, 1, nullptr);
    EXPECT_EQ(state.epoch, before_empty.epoch + 1);
    EXPECT_EQ(state.copy_mask, 0u);
    EXPECT_EQ(state.hits, before_empty.hits);
    EXPECT_EQ(state.copies, before_empty.copies);
    EXPECT_EQ(std::memcmp(state.tag, before_empty.tag, sizeof(state.tag)), 0);
    EXPECT_EQ(std::memcmp(state.age, before_empty.age, sizeof(state.age)), 0);

    // Aliasing experts_in == slots_out matches separate output buffer.
    LiteRtNvidiaMoeStagePlanState aliased = state;
    int32_t in_sep[5] = {40, -1, 101, 101, 128};
    int32_t out_sep[5] = {};
    int32_t inout[5] = {40, -1, 101, 101, 128};
    LiteRtNvidiaMoeStagePlanReference(&state, in_sep, 5, 128, 4, 1, out_sep);
    LiteRtNvidiaMoeStagePlanReference(&aliased, inout, 5, 128, 4, 1, inout);
    EXPECT_EQ(std::memcmp(out_sep, inout, sizeof(out_sep)), 0);
    EXPECT_EQ(std::memcmp(&state, &aliased, sizeof(state)), 0);
  }

  // Random sweep verifying I-PLAN (1)-(4) across slots, counts, and sticky 0/1.
  TestRandom rng(20261211);
  const int32_t slot_choices[] = {1, 4, 8, 16, 40, 64};
  const int32_t count_choices[] = {0, 1, 8, 40, 64, 256};
  constexpr int32_t kExperts = 128;
  for (const int32_t slots : slot_choices) {
    for (const int32_t sticky : {0, 1}) {
      LiteRtNvidiaMoeStagePlanState state = {};
      for (int step = 0; step < 100; ++step) {
        const int32_t count = count_choices[rng.Below(static_cast<uint32_t>(
            sizeof(count_choices) / sizeof(count_choices[0])))];
        // Pick a pool of <= slots distinct valid experts (so distinct <= slots)
        // and mix in duplicates and invalid ids.
        const int32_t pool_size =
            1 + static_cast<int32_t>(rng.Below(static_cast<uint32_t>(slots)));
        std::vector<int32_t> pool;
        pool.reserve(pool_size);
        while (static_cast<int32_t>(pool.size()) < pool_size) {
          const int32_t e = static_cast<int32_t>(rng.Below(kExperts));
          if (std::find(pool.begin(), pool.end(), e) == pool.end()) {
            pool.push_back(e);
          }
        }
        std::vector<int32_t> input(count);
        for (int32_t i = 0; i < count; ++i) {
          const uint32_t r = rng.Below(10);
          if (r == 0) {
            input[i] = -1 - static_cast<int32_t>(rng.Below(3));
          } else if (r == 1) {
            input[i] = kExperts + static_cast<int32_t>(rng.Below(5));
          } else {
            input[i] = pool[rng.Below(static_cast<uint32_t>(pool.size()))];
          }
        }

        const LiteRtNvidiaMoeStagePlanState prev = state;
        std::vector<int32_t> out(count, -99);
        LiteRtNvidiaMoeStagePlanReference(&state, input.data(), count, kExperts,
                                          slots, sticky, out.data());

        ASSERT_EQ(state.epoch, prev.epoch + 1);
        // Slots >= slots stay untouched.
        for (int32_t s = slots; s < kLiteRtNvidiaMoeStageMaxSlots; ++s) {
          EXPECT_EQ(state.tag[s], 0);
          EXPECT_EQ(state.age[s], 0u);
          EXPECT_EQ((state.copy_mask >> s) & uint64_t{1}, 0u);
        }

        // Compute pre-existing tags (cleared when !sticky) and distinct valid
        // experts of this step.
        std::vector<int32_t> valid_distinct;
        int32_t valid_items = 0;
        for (int32_t i = 0; i < count; ++i) {
          const int32_t e = input[i];
          if (e < 0 || e >= kExperts) {
            EXPECT_EQ(out[i], -1);
            continue;
          }
          ++valid_items;
          if (std::find(valid_distinct.begin(), valid_distinct.end(), e) ==
              valid_distinct.end()) {
            valid_distinct.push_back(e);
          }
        }

        // I-PLAN (1): every pre-staged expert present in this step keeps its
        // slot (when sticky != 0), never evicted for another expert in the
        // same step.
        std::vector<int32_t> expected_evict_experts;
        std::vector<bool> protected_slot(slots, false);
        for (int32_t e : valid_distinct) {
          int32_t prev_slot = -1;
          if (sticky != 0) {
            for (int32_t s = 0; s < slots; ++s) {
              if (prev.tag[s] == e + 1) {
                prev_slot = s;
                break;
              }
            }
          }
          if (prev_slot >= 0) {
            protected_slot[prev_slot] = true;
            EXPECT_EQ(state.tag[prev_slot], e + 1);
            EXPECT_EQ(state.age[prev_slot], state.epoch);
            EXPECT_EQ((state.copy_mask >> prev_slot) & uint64_t{1}, 0u);
          } else {
            expected_evict_experts.push_back(e);
          }
        }

        // I-PLAN (2): distinct valid experts get distinct slots; same expert
        // gets one slot across all its items.
        for (int32_t i = 0; i < count; ++i) {
          if (input[i] < 0 || input[i] >= kExperts) continue;
          ASSERT_GE(out[i], 0);
          ASSERT_LT(out[i], slots);
          EXPECT_EQ(state.tag[out[i]], input[i] + 1);
          EXPECT_EQ(state.age[out[i]], state.epoch);
          for (int32_t j = i + 1; j < count; ++j) {
            if (input[j] < 0 || input[j] >= kExperts) continue;
            if (input[i] == input[j]) {
              EXPECT_EQ(out[i], out[j]);
            } else {
              EXPECT_NE(out[i], out[j]);
            }
          }
        }

        // I-PLAN (3): d(hits) + d(copies) == valid items, and d(copies) ==
        // distinct experts not staged before.
        const uint64_t dhits = state.hits - prev.hits;
        const uint64_t dcopies = state.copies - prev.copies;
        EXPECT_EQ(dhits + dcopies, static_cast<uint64_t>(valid_items));
        EXPECT_EQ(dcopies,
                  static_cast<uint64_t>(expected_evict_experts.size()));
        EXPECT_EQ(PopCount64(state.copy_mask), static_cast<int>(dcopies));

        // I-PLAN (4): victims chosen in least (prev.age, index) order among
        // unprotected slots (empty slots have age 0 so come first).
        std::vector<int32_t> candidates;
        for (int32_t s = 0; s < slots; ++s) {
          if (!protected_slot[s]) candidates.push_back(s);
        }
        std::sort(candidates.begin(), candidates.end(),
                  [&](int32_t a, int32_t b) {
                    if (prev.age[a] != prev.age[b]) {
                      return prev.age[a] < prev.age[b];
                    }
                    return a < b;
                  });
        ASSERT_GE(candidates.size(), expected_evict_experts.size());
        for (size_t k = 0; k < expected_evict_experts.size(); ++k) {
          const int32_t victim = candidates[k];
          EXPECT_EQ(state.tag[victim], expected_evict_experts[k] + 1);
          EXPECT_EQ(state.age[victim], state.epoch);
          EXPECT_EQ((state.copy_mask >> victim) & uint64_t{1}, 1u);
        }
      }
    }
  }
}

TEST(Int4BlockGemvTest, MoeStagePlanKernelMatchesReference) {
  constexpr size_t kHeaderBytes = 4096;
  constexpr size_t kGuard = 4096;
  auto d_stage = AllocateCuda(kHeaderBytes + kGuard);
  ASSERT_TRUE(d_stage);
  constexpr int32_t kExperts = 128;
  const int32_t slot_choices[] = {8, 16, 40, 64};
  const int32_t count_choices[] = {1, 8, 40, 64, 256};
  TestRandom rng(9001);

  for (const int32_t slots : slot_choices) {
    for (const int32_t count : count_choices) {
      for (const int32_t sticky : {0, 1}) {
        SCOPED_TRACE(::testing::Message() << "slots=" << slots << " count="
                                          << count << " sticky=" << sticky);
        ASSERT_EQ(cudaMemset(d_stage.get(), 0, kHeaderBytes), cudaSuccess);
        ASSERT_EQ(cudaMemset(static_cast<char*>(d_stage.get()) + kHeaderBytes,
                             0xa5, kGuard),
                  cudaSuccess);
        LiteRtNvidiaMoeStage stage = {d_stage.get(), slots, sticky};
        LiteRtNvidiaMoeStagePlanState ref_state = {};

        for (int step = 0; step < 50; ++step) {
          // Ensure distinct valid experts <= slots on most steps, plus
          // occasional overflow steps (when count > slots) to test -1 parity.
          const bool allow_overflow = (count > slots) && (step % 17 == 16);
          const int32_t pool_size =
              allow_overflow ? std::min(kExperts, slots + 4)
                             : (1 + static_cast<int32_t>(rng.Below(
                                        static_cast<uint32_t>(slots))));
          std::vector<int32_t> pool;
          pool.reserve(pool_size);
          while (static_cast<int32_t>(pool.size()) < pool_size) {
            const int32_t e = static_cast<int32_t>(rng.Below(kExperts));
            if (std::find(pool.begin(), pool.end(), e) == pool.end()) {
              pool.push_back(e);
            }
          }
          std::vector<int32_t> experts_in(count);
          for (int32_t i = 0; i < count; ++i) {
            const uint32_t r = rng.Below(12);
            if (r == 0) {
              experts_in[i] = -1 - static_cast<int32_t>(rng.Below(3));
            } else if (r == 1) {
              experts_in[i] = kExperts + static_cast<int32_t>(rng.Below(4));
            } else if (i < static_cast<int32_t>(pool.size()) && step % 3 == 0) {
              experts_in[i] = pool[i];
            } else {
              experts_in[i] =
                  pool[rng.Below(static_cast<uint32_t>(pool.size()))];
            }
          }

          std::vector<int32_t> ref_slots(count, -99);
          LiteRtNvidiaMoeStagePlanReference(&ref_state, experts_in.data(),
                                            count, kExperts, slots, sticky,
                                            ref_slots.data());
          std::vector<int32_t> gpu_slots(count, -88);
          LiteRtNvidiaMoeStagePlanState gpu_state = {};
          ASSERT_EQ(LiteRtNvidiaMoeStagePlanForTest(
                        &stage, experts_in.data(), count, kExperts,
                        gpu_slots.data(), &gpu_state),
                    cudaSuccess)
              << "step=" << step;

          EXPECT_EQ(gpu_slots, ref_slots) << "step=" << step;
          EXPECT_EQ(gpu_state.epoch, ref_state.epoch) << "step=" << step;
          EXPECT_EQ(gpu_state.hits, ref_state.hits) << "step=" << step;
          EXPECT_EQ(gpu_state.copies, ref_state.copies) << "step=" << step;
          EXPECT_EQ(gpu_state.copy_mask, ref_state.copy_mask)
              << "step=" << step;
          EXPECT_EQ(
              std::memcmp(gpu_state.age, ref_state.age, sizeof(ref_state.age)),
              0)
              << "step=" << step;
          EXPECT_EQ(
              std::memcmp(gpu_state.tag, ref_state.tag, sizeof(ref_state.tag)),
              0)
              << "step=" << step;
        }
        std::vector<uint8_t> guard(kGuard);
        ASSERT_EQ(
            cudaMemcpy(guard.data(),
                       static_cast<const char*>(d_stage.get()) + kHeaderBytes,
                       kGuard, cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
                  static_cast<std::ptrdiff_t>(kGuard));
      }
    }
  }
}

struct ScopedBlockStreams {
  cudaStream_t main_stream = nullptr;
  cudaStream_t side_stream = nullptr;
  cudaEvent_t fork = nullptr;
  cudaEvent_t join = nullptr;

  ScopedBlockStreams() {
    EXPECT_EQ(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking),
              cudaSuccess);
    EXPECT_EQ(cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking),
              cudaSuccess);
    EXPECT_EQ(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming),
              cudaSuccess);
    EXPECT_EQ(cudaEventCreateWithFlags(&join, cudaEventDisableTiming),
              cudaSuccess);
  }
  ~ScopedBlockStreams() {
    if (join != nullptr) cudaEventDestroy(join);
    if (fork != nullptr) cudaEventDestroy(fork);
    if (side_stream != nullptr) cudaStreamDestroy(side_stream);
    if (main_stream != nullptr) cudaStreamDestroy(main_stream);
  }
  ScopedBlockStreams(const ScopedBlockStreams&) = delete;
  ScopedBlockStreams& operator=(const ScopedBlockStreams&) = delete;
};

// Layer-block arena on device with optional mapped host copies of the expert
// pieces only (router and dense pieces remain on device).
struct BlockTestArena {
  struct Projection {
    CudaAllocation int4;
    CudaAllocation fractions;
    CudaAllocation maxima;
    CudaAllocation halves;
    HostAllocation host_int4;
    HostAllocation host_fractions;
    HostAllocation host_maxima;
    HostAllocation host_halves;
    const void* mapped_int4 = nullptr;
    const void* mapped_fractions = nullptr;
    const void* mapped_maxima = nullptr;
    const void* mapped_halves = nullptr;
  };

  int experts = 0;
  int model_dim = 0;
  int hidden_dim = 0;
  int dense_hidden = 0;
  bool with_halves = false;
  Projection gate;
  Projection up;
  Projection down;
  CudaAllocation router;
  CudaAllocation router_scales;
  CudaAllocation dense_gu;
  CudaAllocation dense_gu_scales;
  CudaAllocation dense_down;
  CudaAllocation dense_down_scales;
  CudaAllocation per_expert_scale;
  CudaAllocation router_norm;
  CudaAllocation expert_norm;
  CudaAllocation dense_norm;
  CudaAllocation dense_post;
  CudaAllocation moe_post;
  CudaAllocation sum_post;

  BlockTestArena(int experts, int model_dim, int hidden_dim, int dense_hidden,
                 uint64_t seed, bool with_halves = false,
                 size_t host_misalign = 0)
      : experts(experts),
        model_dim(model_dim),
        hidden_dim(hidden_dim),
        dense_hidden(dense_hidden),
        with_halves(with_halves) {
    TestRandom rng(seed);
    FillProjection(&gate, static_cast<size_t>(hidden_dim) * experts, model_dim,
                   &rng, with_halves, host_misalign);
    FillProjection(&up, static_cast<size_t>(hidden_dim) * experts, model_dim,
                   &rng, with_halves, host_misalign);
    FillProjection(&down, static_cast<size_t>(model_dim) * experts, hidden_dim,
                   &rng, with_halves, host_misalign);
    router =
        UploadVector(rng.Bytes(static_cast<size_t>(experts) * model_dim / 2));
    router_scales = UploadVector(
        RandomHalves(static_cast<size_t>(experts) * (model_dim / 32), &rng));
    dense_gu = UploadVector(
        rng.Bytes(static_cast<size_t>(2 * dense_hidden) * model_dim / 2));
    dense_gu_scales = UploadVector(RandomHalves(
        static_cast<size_t>(2 * dense_hidden) * (model_dim / 32), &rng));
    dense_down = UploadVector(
        rng.Bytes(static_cast<size_t>(model_dim) * dense_hidden / 2));
    dense_down_scales = UploadVector(RandomHalves(
        static_cast<size_t>(model_dim) * (dense_hidden / 32), &rng));
    std::vector<float> es(experts);
    for (int e = 0; e < experts; ++e) es[e] = rng.Uniform(0.75f, 1.25f);
    per_expert_scale = UploadVector(es);
    const auto make_norm = [&](float lo, float hi) {
      std::vector<float> v(model_dim);
      for (int i = 0; i < model_dim; ++i) v[i] = rng.Uniform(lo, hi);
      return UploadVector(v);
    };
    router_norm = make_norm(0.7f, 1.3f);
    expert_norm = make_norm(0.7f, 1.3f);
    dense_norm = make_norm(0.7f, 1.3f);
    dense_post = make_norm(0.7f, 1.3f);
    moe_post = make_norm(0.7f, 1.3f);
    sum_post = make_norm(0.7f, 1.3f);
  }

  static std::vector<uint16_t> RandomHalves(size_t count, TestRandom* rng) {
    std::vector<uint16_t> out(count);
    for (uint16_t& h : out) h = FloatToHalfBits(rng->Uniform(0.003f, 0.02f));
    return out;
  }

  static void UploadAndMap(const void* data, size_t bytes, size_t misalign,
                           CudaAllocation* device_out, HostAllocation* host_out,
                           const void** mapped_out) {
    *device_out = AllocateCuda(bytes);
    ASSERT_TRUE(*device_out);
    ASSERT_EQ(
        cudaMemcpy(device_out->get(), data, bytes, cudaMemcpyHostToDevice),
        cudaSuccess);
    void* host = nullptr;
    ASSERT_EQ(cudaHostAlloc(&host, bytes + 16,
                            cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    host_out->reset(host);
    void* mapped = nullptr;
    ASSERT_EQ(cudaHostGetDevicePointer(&mapped, host, 0), cudaSuccess);
    std::memcpy(static_cast<char*>(host) + misalign, data, bytes);
    *mapped_out = static_cast<const char*>(mapped) + misalign;
  }

  static void FillProjection(Projection* p, size_t rows, size_t cols,
                             TestRandom* rng, bool halves_too,
                             size_t misalign) {
    const size_t blocks = cols / 32;
    const std::vector<uint8_t> weights = rng->Bytes(rows * cols / 2);
    std::vector<uint8_t> fractions = rng->Bytes(rows * blocks);
    std::vector<uint16_t> maxima(rows);
    for (uint16_t& m : maxima) m = FloatToHalfBits(rng->Uniform(0.02f, 0.2f));
    maxima[rows / 2] = 0;
    for (size_t r = 1; r < rows; r += 7) fractions[r * blocks + r % blocks] = 0;
    UploadAndMap(weights.data(), weights.size(), misalign, &p->int4,
                 &p->host_int4, &p->mapped_int4);
    UploadAndMap(fractions.data(), fractions.size(), misalign, &p->fractions,
                 &p->host_fractions, &p->mapped_fractions);
    UploadAndMap(maxima.data(), maxima.size() * sizeof(uint16_t), misalign,
                 &p->maxima, &p->host_maxima, &p->mapped_maxima);
    if (halves_too) {
      std::vector<uint16_t> h = RandomHalves(rows * blocks, rng);
      for (size_t b = 0; b < blocks; ++b) h[(rows / 2) * blocks + b] = 0;
      UploadAndMap(h.data(), h.size() * sizeof(uint16_t), misalign, &p->halves,
                   &p->host_halves, &p->mapped_halves);
    }
  }

  LiteRtNvidiaMoeArena DeviceArena(int32_t expert_major, int32_t group_rows,
                                   int32_t compact_scales = 1) const {
    LiteRtNvidiaMoeArena a = {};
    a.gate = static_cast<const uint8_t*>(gate.int4.get());
    a.up = static_cast<const uint8_t*>(up.int4.get());
    a.down = static_cast<const uint8_t*>(down.int4.get());
    if (compact_scales != 0) {
      a.gate_scales = gate.fractions.get();
      a.up_scales = up.fractions.get();
      a.down_scales = down.fractions.get();
      a.gate_scale_max = gate.maxima.get();
      a.up_scale_max = up.maxima.get();
      a.down_scale_max = down.maxima.get();
    } else {
      a.gate_scales = gate.halves.get();
      a.up_scales = up.halves.get();
      a.down_scales = down.halves.get();
    }
    a.router = static_cast<const uint8_t*>(router.get());
    a.router_scales = router_scales.get();
    a.dense_gate_up = static_cast<const uint8_t*>(dense_gu.get());
    a.dense_gate_up_scales = dense_gu_scales.get();
    a.dense_down = static_cast<const uint8_t*>(dense_down.get());
    a.dense_down_scales = dense_down_scales.get();
    a.compact_scales = compact_scales;
    a.expert_major = expert_major;
    a.group_rows = group_rows;
    a.weight_bits = 4;
    return a;
  }

  // Remaps the 9 expert pieces to mapped host memory while keeping router and
  // dense pieces on device (like MappedExperts::Remap).
  LiteRtNvidiaMoeArena Remap(LiteRtNvidiaMoeArena a) const {
    a.gate = static_cast<const uint8_t*>(gate.mapped_int4);
    a.up = static_cast<const uint8_t*>(up.mapped_int4);
    a.down = static_cast<const uint8_t*>(down.mapped_int4);
    if (a.compact_scales != 0) {
      a.gate_scales = gate.mapped_fractions;
      a.up_scales = up.mapped_fractions;
      a.down_scales = down.mapped_fractions;
      a.gate_scale_max = gate.mapped_maxima;
      a.up_scale_max = up.mapped_maxima;
      a.down_scale_max = down.mapped_maxima;
    } else {
      a.gate_scales = gate.mapped_halves;
      a.up_scales = up.mapped_halves;
      a.down_scales = down.mapped_halves;
    }
    a.host_memory = 1;
    return a;
  }

  LiteRtNvidiaMoeBlockParams Params(const ScopedBlockStreams& streams,
                                    int32_t dense_gate = 1,
                                    float residual_multiplier = 1.15f) const {
    LiteRtNvidiaMoeBlockParams p = {};
    p.dense_hidden = dense_hidden;
    p.dense_gate = dense_gate;
    p.residual_multiplier = residual_multiplier;
    p.dense_norm_scale = static_cast<const float*>(dense_norm.get());
    p.dense_post_scale = static_cast<const float*>(dense_post.get());
    p.moe_post_scale = static_cast<const float*>(moe_post.get());
    p.sum_post_scale = static_cast<const float*>(sum_post.get());
    p.side_stream = streams.side_stream;
    p.fork = streams.fork;
    p.join = streams.join;
    return p;
  }
};

std::vector<uint16_t> MakeBlockActivation(int rows, int model_dim,
                                          uint64_t seed) {
  TestRandom rng(seed);
  std::vector<uint16_t> x(static_cast<size_t>(rows) * model_dim);
  for (uint16_t& v : x) v = FloatToBf16Bits(rng.Uniform(-2.0f, 2.0f));
  return x;
}

struct ReusableStage {
  static constexpr size_t kGuard = 4096;
  size_t capacity = 0;
  size_t bytes = 0;
  CudaAllocation buffer;
  LiteRtNvidiaMoeStage stage = {};

  explicit ReusableStage(size_t max_bytes) : capacity(max_bytes) {
    buffer = AllocateCuda(max_bytes + kGuard);
  }

  void Reset(size_t stage_bytes, int32_t slots, int32_t sticky) {
    ASSERT_GT(stage_bytes, static_cast<size_t>(4096));
    ASSERT_LE(stage_bytes, capacity);
    bytes = stage_bytes;
    ASSERT_EQ(cudaMemset(buffer.get(), 0, bytes), cudaSuccess);
    ASSERT_EQ(
        cudaMemset(static_cast<char*>(buffer.get()) + bytes, 0xa5, kGuard),
        cudaSuccess);
    stage.buffer = buffer.get();
    stage.slots = slots;
    stage.sticky = sticky;
  }

  void ExpectGuard() const {
    std::vector<uint8_t> guard(kGuard);
    ASSERT_EQ(
        cudaMemcpy(guard.data(), static_cast<const char*>(buffer.get()) + bytes,
                   kGuard, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
              static_cast<std::ptrdiff_t>(kGuard))
        << "the launch wrote past its stage";
  }
};

TEST(Int4BlockGemvTest, MoeBlockStagedMatchesDeviceBitForBit) {
  constexpr int kExperts = 128;
  constexpr int kTopK = 8;
  constexpr int kModelDim = 2816;
  constexpr int kHiddenDim = 704;
  constexpr int kDenseHidden = 2112;
  constexpr float kRouterMul = 0.6f;
  constexpr float kEps = 1e-6f;
  constexpr size_t kWsGuard = 4096;

  const BlockTestArena fixture(kExperts, kModelDim, kHiddenDim, kDenseHidden,
                               4201);
  const ScopedBlockStreams streams;
  const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);

  const LiteRtNvidiaMoeShape max_shape = {
      8, kTopK, kExperts, kModelDim, kHiddenDim, 1, 0};
  const LiteRtNvidiaMoeArena sample_arena = fixture.DeviceArena(1, 1);
  const size_t max_stage_bytes =
      LiteRtNvidiaMoeStageBytes(&max_shape, &sample_arena, 64);
  ASSERT_GT(max_stage_bytes, 0u);
  ReusableStage stage(max_stage_bytes);
  ASSERT_TRUE(stage.buffer);

  const size_t max_ws_bytes =
      LiteRtNvidiaMoeBlockWorkspaceBytes(&max_shape, kDenseHidden, 1);
  auto d_ws = AllocateCuda(max_ws_bytes + kWsGuard);
  auto d_out = AllocateCuda(static_cast<size_t>(8) * kModelDim * 2);
  ASSERT_TRUE(d_ws && d_out);

  CudaAllocation d_acts[3];
  for (int a = 0; a < 3; ++a) {
    d_acts[a] = UploadVector(MakeBlockActivation(8, kModelDim, 5000 + a));
    ASSERT_TRUE(d_acts[a]);
  }

  const auto run_device = [&](const LiteRtNvidiaMoeShape& shape,
                              const LiteRtNvidiaMoeArena& device_arena,
                              int slot_rows, const void* d_act,
                              std::vector<uint16_t>* out) {
    const size_t out_bytes =
        static_cast<size_t>(shape.rows) * kModelDim * sizeof(uint16_t);
    ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
    const cudaError_t st =
        slot_rows != 0
            ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                  &shape, &device_arena, d_act,
                  static_cast<const float*>(fixture.per_expert_scale.get()),
                  static_cast<const float*>(fixture.router_norm.get()),
                  kRouterMul,
                  static_cast<const float*>(fixture.expert_norm.get()), kEps,
                  /*renormalize=*/1, &params, d_ws.get(), d_out.get(),
                  streams.main_stream)
            : LiteRtNvidiaLaunchMoeLayerBlock(
                  &shape, &device_arena, d_act,
                  static_cast<const float*>(fixture.per_expert_scale.get()),
                  static_cast<const float*>(fixture.router_norm.get()),
                  kRouterMul,
                  static_cast<const float*>(fixture.expert_norm.get()), kEps,
                  /*renormalize=*/1, &params, d_ws.get(), d_out.get(),
                  streams.main_stream);
    ASSERT_EQ(st, cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
    out->resize(static_cast<size_t>(shape.rows) * kModelDim);
    ASSERT_EQ(
        cudaMemcpy(out->data(), d_out.get(), out_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
  };

  struct RunConfig {
    int rows;
    int group_rows;
    int slot_rows;
  };
  const RunConfig configs[] = {
      {1, 0, 0}, {1, 1, 0}, {2, 0, 0}, {2, 1, 0}, {5, 0, 0},
      {5, 1, 0}, {8, 0, 0}, {8, 1, 0}, {3, 1, 1},
  };

  for (const RunConfig& cfg : configs) {
    const LiteRtNvidiaMoeShape shape = {cfg.rows,   kTopK, kExperts, kModelDim,
                                        kHiddenDim, 1,     0};
    const size_t out_bytes =
        static_cast<size_t>(cfg.rows) * kModelDim * sizeof(uint16_t);
    const size_t ws_bytes =
        LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, kDenseHidden, 1);
    for (const int decode_opt : {0, 1}) {
      ScopedMoeDecodeOptOverride opt_guard(decode_opt);
      for (const int expert_major : {1, 0}) {
        const LiteRtNvidiaMoeArena device_arena =
            fixture.DeviceArena(expert_major, cfg.group_rows);
        const LiteRtNvidiaMoeArena host_arena = fixture.Remap(device_arena);
        std::vector<uint16_t> want[3];
        for (int a = 0; a < 3; ++a) {
          run_device(shape, device_arena, cfg.slot_rows, d_acts[a].get(),
                     &want[a]);
        }
        ASSERT_NE(want[0], want[1]);
        ASSERT_NE(want[1], want[2]);

        for (const int32_t slots : {8, 16, 40, 64}) {
          const size_t stage_bytes =
              LiteRtNvidiaMoeStageBytes(&shape, &host_arena, slots);
          ASSERT_GT(stage_bytes, 0u);
          for (const int32_t sticky : {0, 1}) {
            SCOPED_TRACE(::testing::Message()
                         << "rows=" << cfg.rows << " group_rows="
                         << cfg.group_rows << " slot_rows=" << cfg.slot_rows
                         << " decode_opt=" << decode_opt
                         << " expert_major=" << expert_major
                         << " slots=" << slots << " sticky=" << sticky);
            stage.Reset(stage_bytes, slots, sticky);
            ASSERT_TRUE(LiteRtNvidiaMoeBlockStagedSupports(&shape, &host_arena,
                                                           &stage.stage));
            for (int a = 0; a < 3; ++a) {
              ASSERT_EQ(cudaMemset(static_cast<char*>(d_ws.get()) + ws_bytes,
                                   0xa5, kWsGuard),
                        cudaSuccess);
              ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
              ASSERT_EQ(
                  LiteRtNvidiaLaunchMoeLayerBlockStaged(
                      &shape, &host_arena, &stage.stage, d_acts[a].get(),
                      static_cast<const float*>(fixture.per_expert_scale.get()),
                      static_cast<const float*>(fixture.router_norm.get()),
                      kRouterMul,
                      static_cast<const float*>(fixture.expert_norm.get()),
                      kEps, /*renormalize=*/1, &params, cfg.slot_rows,
                      d_ws.get(), d_out.get(), streams.main_stream),
                  cudaSuccess)
                  << "launch=" << a;
              ASSERT_EQ(cudaStreamSynchronize(streams.main_stream),
                        cudaSuccess);
              std::vector<uint16_t> got(static_cast<size_t>(cfg.rows) *
                                        kModelDim);
              ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), out_bytes,
                                   cudaMemcpyDeviceToHost),
                        cudaSuccess);
              ASSERT_EQ(std::memcmp(got.data(), want[a].data(), out_bytes), 0)
                  << "launch=" << a;
              stage.ExpectGuard();
              std::vector<uint8_t> ws_guard(kWsGuard);
              ASSERT_EQ(
                  cudaMemcpy(ws_guard.data(),
                             static_cast<const char*>(d_ws.get()) + ws_bytes,
                             kWsGuard, cudaMemcpyDeviceToHost),
                  cudaSuccess);
              EXPECT_EQ(std::count(ws_guard.begin(), ws_guard.end(), 0xa5),
                        static_cast<std::ptrdiff_t>(kWsGuard));
            }
          }
        }
      }
    }
  }
}

TEST(Int4BlockGemvTest, MoeBlockStagedCountsHitsAndCopies) {
  constexpr int kExperts = 128;
  constexpr int kTopK = 8;
  constexpr int kModelDim = 2816;
  constexpr int kHiddenDim = 704;
  constexpr int kDenseHidden = 2112;
  constexpr float kRouterMul = 0.6f;
  constexpr float kEps = 1e-6f;

  const BlockTestArena fixture(kExperts, kModelDim, kHiddenDim, kDenseHidden,
                               6101);
  const ScopedBlockStreams streams;
  const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);

  const LiteRtNvidiaMoeShape max_shape = {
      5, kTopK, kExperts, kModelDim, kHiddenDim, 1, 0};
  const LiteRtNvidiaMoeArena sample_arena = fixture.DeviceArena(1, 1);
  ReusableStage stage(LiteRtNvidiaMoeStageBytes(&max_shape, &sample_arena, 40));
  ASSERT_TRUE(stage.buffer);
  auto d_ws_ref = AllocateCuda(
      LiteRtNvidiaMoeBlockWorkspaceBytes(&max_shape, kDenseHidden, 1));
  auto d_ws_staged = AllocateCuda(
      LiteRtNvidiaMoeBlockWorkspaceBytes(&max_shape, kDenseHidden, 1));
  auto d_out_ref = AllocateCuda(static_cast<size_t>(5) * kModelDim * 2);
  auto d_out_staged = AllocateCuda(static_cast<size_t>(5) * kModelDim * 2);
  ASSERT_TRUE(d_ws_ref && d_ws_staged && d_out_ref && d_out_staged);

  CudaAllocation d_acts[3];
  for (int a = 0; a < 3; ++a) {
    d_acts[a] = UploadVector(MakeBlockActivation(5, kModelDim, 6200 + a));
    ASSERT_TRUE(d_acts[a]);
  }

  struct Case {
    int rows;
    int32_t slots;
    int group_rows;
    int slot_rows;
    int32_t sticky;
    bool expect_zero_copies_on_repeat;
  };
  const Case cases[] = {
      {1, 40, 1, 0, 1, true}, {5, 40, 1, 0, 1, true},  {5, 40, 0, 0, 1, true},
      {5, 40, 1, 1, 1, true}, {5, 8, 1, 0, 1, false},  {5, 8, 1, 0, 0, false},
      {5, 8, 0, 0, 1, false}, {5, 16, 0, 0, 1, false}, {5, 16, 1, 0, 1, false},
  };
  // Sequence with repeats: 0, 0 (repeat!), 1, 1 (repeat!), 2, 0.
  const int act_seq[] = {0, 0, 1, 1, 2, 0};

  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " slots=" << c.slots
                 << " group_rows=" << c.group_rows
                 << " slot_rows=" << c.slot_rows << " sticky=" << c.sticky);
    const LiteRtNvidiaMoeShape shape = {c.rows,     kTopK, kExperts, kModelDim,
                                        kHiddenDim, 1,     0};
    const LiteRtNvidiaMoeArena device_arena =
        fixture.DeviceArena(/*expert_major=*/1, c.group_rows);
    const LiteRtNvidiaMoeArena host_arena = fixture.Remap(device_arena);
    const size_t stage_bytes =
        LiteRtNvidiaMoeStageBytes(&shape, &host_arena, c.slots);
    stage.Reset(stage_bytes, c.slots, c.sticky);
    const int32_t waves = LiteRtNvidiaMoeBlockStageWaves(&shape, &host_arena,
                                                         c.slots, c.slot_rows);
    ASSERT_GT(waves, 0);
    const bool grouped = c.slot_rows == 0 && c.group_rows != 0 && c.rows >= 2;
    const size_t out_bytes =
        static_cast<size_t>(c.rows) * kModelDim * sizeof(uint16_t);

    LiteRtNvidiaMoeStagePlanState ref = {};
    uint64_t prev_copies = 0;
    uint64_t prev_hits = 0;
    for (size_t step = 0; step < sizeof(act_seq) / sizeof(act_seq[0]); ++step) {
      const int a = act_seq[step];
      // Run unstaged device launch to capture exact routing at workspace + 0.
      const cudaError_t ref_st =
          c.slot_rows != 0
              ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                    &shape, &device_arena, d_acts[a].get(),
                    static_cast<const float*>(fixture.per_expert_scale.get()),
                    static_cast<const float*>(fixture.router_norm.get()),
                    kRouterMul,
                    static_cast<const float*>(fixture.expert_norm.get()), kEps,
                    /*renormalize=*/1, &params, d_ws_ref.get(), d_out_ref.get(),
                    streams.main_stream)
              : LiteRtNvidiaLaunchMoeLayerBlock(
                    &shape, &device_arena, d_acts[a].get(),
                    static_cast<const float*>(fixture.per_expert_scale.get()),
                    static_cast<const float*>(fixture.router_norm.get()),
                    kRouterMul,
                    static_cast<const float*>(fixture.expert_norm.get()), kEps,
                    /*renormalize=*/1, &params, d_ws_ref.get(), d_out_ref.get(),
                    streams.main_stream);
      ASSERT_EQ(ref_st, cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
      std::vector<int32_t> top_indices(static_cast<size_t>(c.rows) * kTopK);
      ASSERT_EQ(cudaMemcpy(top_indices.data(), d_ws_ref.get(),
                           top_indices.size() * sizeof(int32_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);

      // Run staged launch.
      ASSERT_EQ(
          LiteRtNvidiaLaunchMoeLayerBlockStaged(
              &shape, &host_arena, &stage.stage, d_acts[a].get(),
              static_cast<const float*>(fixture.per_expert_scale.get()),
              static_cast<const float*>(fixture.router_norm.get()), kRouterMul,
              static_cast<const float*>(fixture.expert_norm.get()), kEps,
              /*renormalize=*/1, &params, c.slot_rows, d_ws_staged.get(),
              d_out_staged.get(), streams.main_stream),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);

      std::vector<uint16_t> got(static_cast<size_t>(c.rows) * kModelDim);
      std::vector<uint16_t> want(static_cast<size_t>(c.rows) * kModelDim);
      ASSERT_EQ(cudaMemcpy(got.data(), d_out_staged.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(want.data(), d_out_ref.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(std::memcmp(got.data(), want.data(), out_bytes), 0);

      // Feed the reference the exact waves of this launch.
      if (grouped) {
        std::vector<int32_t> distinct;
        for (int32_t e : top_indices) {
          if (e < 0 || e >= kExperts) continue;
          if (std::find(distinct.begin(), distinct.end(), e) ==
              distinct.end()) {
            distinct.push_back(e);
          }
        }
        const size_t step_groups =
            waves == 1 ? distinct.size() : static_cast<size_t>(c.slots);
        for (size_t g0 = 0; g0 < distinct.size(); g0 += step_groups) {
          const int32_t n =
              static_cast<int32_t>(std::min(step_groups, distinct.size() - g0));
          std::vector<int32_t> dummy_slots(n);
          LiteRtNvidiaMoeStagePlanReference(&ref, distinct.data() + g0, n,
                                            kExperts, c.slots, c.sticky,
                                            dummy_slots.data());
        }
      } else {
        const int rows_per_wave = waves == 1 ? c.rows : (c.slots / kTopK);
        for (int r0 = 0; r0 < c.rows; r0 += rows_per_wave) {
          const int n = std::min(rows_per_wave, c.rows - r0);
          const int32_t count = n * kTopK;
          std::vector<int32_t> dummy_slots(count);
          LiteRtNvidiaMoeStagePlanReference(
              &ref, top_indices.data() + static_cast<size_t>(r0) * kTopK, count,
              kExperts, c.slots, c.sticky, dummy_slots.data());
        }
      }

      uint64_t hits = ~uint64_t{0};
      uint64_t copies = ~uint64_t{0};
      ASSERT_EQ(LiteRtNvidiaMoeStageCounters(&stage.stage, &hits, &copies),
                cudaSuccess);
      EXPECT_EQ(hits, ref.hits) << "step=" << step;
      EXPECT_EQ(copies, ref.copies) << "step=" << step;
      if (c.expect_zero_copies_on_repeat && step > 0 &&
          act_seq[step] == act_seq[step - 1]) {
        EXPECT_EQ(copies, prev_copies) << "repeat copied experts";
        EXPECT_GT(hits, prev_hits) << "repeat had no hits";
      }
      prev_hits = hits;
      prev_copies = copies;
    }
    stage.ExpectGuard();
  }
}

TEST(Int4BlockGemvTest, MoeBlockStagedCapturedReplayBitExact) {
  constexpr int kExperts = 128;
  constexpr int kTopK = 8;
  constexpr int kModelDim = 2816;
  constexpr int kHiddenDim = 704;
  constexpr int kDenseHidden = 2112;
  constexpr float kRouterMul = 0.6f;
  constexpr float kEps = 1e-6f;

  const BlockTestArena fixture(kExperts, kModelDim, kHiddenDim, kDenseHidden,
                               7101);
  const ScopedBlockStreams streams;
  const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);

  const LiteRtNvidiaMoeShape max_shape = {
      5, kTopK, kExperts, kModelDim, kHiddenDim, 1, 0};
  const LiteRtNvidiaMoeArena sample_arena = fixture.DeviceArena(1, 1);
  ReusableStage stage(LiteRtNvidiaMoeStageBytes(&max_shape, &sample_arena, 40));
  ASSERT_TRUE(stage.buffer);

  const size_t max_ws =
      LiteRtNvidiaMoeBlockWorkspaceBytes(&max_shape, kDenseHidden, 1);
  auto d_ws_graph = AllocateCuda(max_ws);
  auto d_ws_eager = AllocateCuda(max_ws);
  auto d_out_graph = AllocateCuda(static_cast<size_t>(5) * kModelDim * 2);
  auto d_out_eager = AllocateCuda(static_cast<size_t>(5) * kModelDim * 2);
  auto d_act = AllocateCuda(static_cast<size_t>(5) * kModelDim * 2);
  ASSERT_TRUE(d_ws_graph && d_ws_eager && d_out_graph && d_out_eager && d_act);

  std::vector<uint16_t> host_acts[3];
  for (int i = 0; i < 3; ++i) {
    host_acts[i] = MakeBlockActivation(5, kModelDim, 7200 + i);
  }

  struct Case {
    int rows;
    int32_t slots;
    int group_rows;
    int slot_rows;
  };
  const Case cases[] = {
      {1, 40, 1, 0}, {5, 40, 1, 0}, {5, 8, 1, 0}, {5, 8, 0, 0}, {3, 16, 1, 1},
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " slots=" << c.slots << " group_rows="
                 << c.group_rows << " slot_rows=" << c.slot_rows);
    const LiteRtNvidiaMoeShape shape = {c.rows,     kTopK, kExperts, kModelDim,
                                        kHiddenDim, 1,     0};
    const LiteRtNvidiaMoeArena device_arena =
        fixture.DeviceArena(/*expert_major=*/1, c.group_rows);
    const LiteRtNvidiaMoeArena host_arena = fixture.Remap(device_arena);
    const size_t stage_bytes =
        LiteRtNvidiaMoeStageBytes(&shape, &host_arena, c.slots);
    stage.Reset(stage_bytes, c.slots, /*sticky=*/1);
    ASSERT_TRUE(
        LiteRtNvidiaMoeBlockStagedSupports(&shape, &host_arena, &stage.stage));

    ASSERT_EQ(cudaStreamBeginCapture(streams.main_stream,
                                     cudaStreamCaptureModeGlobal),
              cudaSuccess);
    const cudaError_t launched = LiteRtNvidiaLaunchMoeLayerBlockStaged(
        &shape, &host_arena, &stage.stage, d_act.get(),
        static_cast<const float*>(fixture.per_expert_scale.get()),
        static_cast<const float*>(fixture.router_norm.get()), kRouterMul,
        static_cast<const float*>(fixture.expert_norm.get()), kEps,
        /*renormalize=*/1, &params, c.slot_rows, d_ws_graph.get(),
        d_out_graph.get(), streams.main_stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(streams.main_stream, &graph), cudaSuccess);
    ASSERT_EQ(launched, cudaSuccess);
    ASSERT_NE(graph, nullptr);

    // Capture itself must not execute any plan/gather step.
    uint64_t hits = ~uint64_t{0};
    uint64_t copies = ~uint64_t{0};
    ASSERT_EQ(LiteRtNvidiaMoeStageCounters(&stage.stage, &hits, &copies),
              cudaSuccess);
    EXPECT_EQ(hits, 0u);
    EXPECT_EQ(copies, 0u);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

    const size_t out_bytes =
        static_cast<size_t>(c.rows) * kModelDim * sizeof(uint16_t);
    std::vector<uint16_t> prev_output;
    uint64_t prev_total = 0;
    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "replay=" << replay);
      ASSERT_EQ(cudaMemcpy(d_act.get(), host_acts[replay].data(), out_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(d_out_eager.get(), 0, out_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(d_out_graph.get(), 0, out_bytes), cudaSuccess);

      // Eager device reference for this activation.
      const cudaError_t eager_st =
          c.slot_rows != 0
              ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                    &shape, &device_arena, d_act.get(),
                    static_cast<const float*>(fixture.per_expert_scale.get()),
                    static_cast<const float*>(fixture.router_norm.get()),
                    kRouterMul,
                    static_cast<const float*>(fixture.expert_norm.get()), kEps,
                    /*renormalize=*/1, &params, d_ws_eager.get(),
                    d_out_eager.get(), streams.main_stream)
              : LiteRtNvidiaLaunchMoeLayerBlock(
                    &shape, &device_arena, d_act.get(),
                    static_cast<const float*>(fixture.per_expert_scale.get()),
                    static_cast<const float*>(fixture.router_norm.get()),
                    kRouterMul,
                    static_cast<const float*>(fixture.expert_norm.get()), kEps,
                    /*renormalize=*/1, &params, d_ws_eager.get(),
                    d_out_eager.get(), streams.main_stream);
      ASSERT_EQ(eager_st, cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);

      // Replay captured graph.
      ASSERT_EQ(cudaGraphLaunch(exec, streams.main_stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);

      std::vector<uint16_t> eager_out(static_cast<size_t>(c.rows) * kModelDim);
      std::vector<uint16_t> graph_out(static_cast<size_t>(c.rows) * kModelDim);
      ASSERT_EQ(cudaMemcpy(eager_out.data(), d_out_eager.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(graph_out.data(), d_out_graph.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(std::memcmp(graph_out.data(), eager_out.data(), out_bytes), 0);
      EXPECT_NE(graph_out, prev_output);
      prev_output = graph_out;

      ASSERT_EQ(LiteRtNvidiaMoeStageCounters(&stage.stage, &hits, &copies),
                cudaSuccess);
      EXPECT_GT(hits + copies, prev_total);
      prev_total = hits + copies;
    }
    stage.ExpectGuard();
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
}

TEST(Int4BlockGemvTest, MoeBlockStagedRejectsWhatItDoesNotTake) {
  constexpr int kExperts = 16;
  constexpr int kTopK = 2;
  constexpr int kModelDim = 256;
  constexpr int kHiddenDim = 128;
  constexpr int kDenseHidden = 64;

  const BlockTestArena fixture(kExperts, kModelDim, kHiddenDim, kDenseHidden,
                               8101);
  const ScopedBlockStreams streams;
  const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);
  const LiteRtNvidiaMoeShape shape = {3,          kTopK, kExperts, kModelDim,
                                      kHiddenDim, 1,     0};
  const LiteRtNvidiaMoeArena base_arena =
      fixture.Remap(fixture.DeviceArena(/*expert_major=*/1, /*group_rows=*/1));
  const size_t stage_bytes =
      LiteRtNvidiaMoeStageBytes(&shape, &base_arena, /*slots=*/4);
  ASSERT_GT(stage_bytes, 0u);
  ReusableStage untouched(stage_bytes);
  ASSERT_TRUE(untouched.buffer);
  untouched.Reset(stage_bytes, /*slots=*/4, /*sticky=*/1);

  auto d_act = UploadVector(MakeBlockActivation(3, kModelDim, 8102));
  auto d_ws =
      AllocateCuda(LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, kDenseHidden, 1));
  auto d_out = AllocateCuda(static_cast<size_t>(3) * kModelDim * 2);
  ASSERT_TRUE(d_act && d_ws && d_out);
  ASSERT_TRUE(LiteRtNvidiaMoeBlockStagedSupports(&shape, &base_arena,
                                                 &untouched.stage));

  const auto launch =
      [&](const LiteRtNvidiaMoeShape* s, const LiteRtNvidiaMoeArena* a,
          const LiteRtNvidiaMoeStage* st, const LiteRtNvidiaMoeBlockParams* blk,
          int slot_rows) {
        return LiteRtNvidiaLaunchMoeLayerBlockStaged(
            s, a, st, d_act.get(),
            static_cast<const float*>(fixture.per_expert_scale.get()),
            static_cast<const float*>(fixture.router_norm.get()), 0.6f,
            static_cast<const float*>(fixture.expert_norm.get()), 1e-6f,
            /*renormalize=*/1, blk, slot_rows, d_ws.get(), d_out.get(),
            streams.main_stream);
      };
  const auto refused = [&](const char* what, const LiteRtNvidiaMoeShape* s,
                           const LiteRtNvidiaMoeArena* a,
                           const LiteRtNvidiaMoeStage* st) {
    SCOPED_TRACE(what);
    EXPECT_FALSE(LiteRtNvidiaMoeBlockStagedSupports(s, a, st));
    EXPECT_EQ(launch(s, a, st, &params, 0), cudaErrorInvalidValue);
    EXPECT_EQ(launch(s, a, st, &params, 1), cudaErrorInvalidValue);
  };

  refused("null shape", nullptr, &base_arena, &untouched.stage);
  refused("null arena", &shape, nullptr, &untouched.stage);
  refused("null stage", &shape, &base_arena, nullptr);

  // Null and misaligned stage buffer; slots out of range.
  {
    LiteRtNvidiaMoeStage bad = untouched.stage;
    bad.buffer = nullptr;
    refused("null stage buffer", &shape, &base_arena, &bad);
    bad.buffer = static_cast<char*>(untouched.stage.buffer) + 16;
    refused("misaligned stage buffer", &shape, &base_arena, &bad);
    bad = untouched.stage;
    bad.slots = kTopK - 1;
    refused("slots < top_k", &shape, &base_arena, &bad);
    bad.slots = kExperts + 1;
    refused("slots > experts", &shape, &base_arena, &bad);
    LiteRtNvidiaMoeShape many = shape;
    many.experts = 80;
    bad.slots = 65;
    refused("slots > 64", &many, &base_arena, &bad);
  }

  // Shape rejections: rows 9, rows 0, odd experts, model_dim > 4096.
  {
    LiteRtNvidiaMoeShape bad = shape;
    bad.rows = kLiteRtNvidiaInt4BlockGemvMaxRows + 1;
    refused("rows 9", &bad, &base_arena, &untouched.stage);
    bad = shape;
    bad.rows = 0;
    refused("rows 0", &bad, &base_arena, &untouched.stage);
    bad = shape;
    bad.experts = 15;
    refused("odd experts", &bad, &base_arena, &untouched.stage);
    bad = shape;
    bad.model_dim = 4128;
    refused("model_dim > 4096", &bad, &base_arena, &untouched.stage);
  }

  // Arena rejections: INT2, centered, missing router/dense/expert pieces,
  // hidden rotation.
  {
    LiteRtNvidiaMoeArena bad = base_arena;
    bad.weight_bits = 2;
    refused("INT2 experts", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.weight_bits = 3;
    refused("3-bit experts", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.centered = 1;
    refused("centered INT4", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.router = nullptr;
    refused("no router", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.router_scales = nullptr;
    refused("no router scales", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.dense_gate_up = nullptr;
    refused("no dense_gate_up", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.dense_gate_up_scales = nullptr;
    refused("no dense_gate_up_scales", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.dense_down = nullptr;
    refused("no dense_down", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.dense_down_scales = nullptr;
    refused("no dense_down_scales", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.gate = nullptr;
    refused("no gate", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.down_scale_max = nullptr;
    refused("compact scales without maxima", &shape, &bad, &untouched.stage);
    bad = base_arena;
    const float dummy_rot = 1.0f;
    bad.hidden_rot_q2 = &dummy_rot;
    refused("hidden rotation q2", &shape, &bad, &untouched.stage);
    bad = base_arena;
    bad.hidden_rot_q1 = &dummy_rot;
    refused("hidden rotation q1", &shape, &bad, &untouched.stage);
  }

  // Launch-argument rejections (must launch nothing).
  EXPECT_EQ(launch(&shape, &base_arena, &untouched.stage, nullptr, 0),
            cudaErrorInvalidValue);
  {
    LiteRtNvidiaMoeBlockParams bad_blk = params;
    bad_blk.dense_hidden = 0;
    EXPECT_EQ(launch(&shape, &base_arena, &untouched.stage, &bad_blk, 0),
              cudaErrorInvalidValue);
    bad_blk = params;
    bad_blk.side_stream = nullptr;
    EXPECT_EQ(launch(&shape, &base_arena, &untouched.stage, &bad_blk, 0),
              cudaErrorInvalidValue);
  }
  EXPECT_EQ(LiteRtNvidiaLaunchMoeLayerBlockStaged(
                &shape, &base_arena, &untouched.stage, nullptr,
                static_cast<const float*>(fixture.per_expert_scale.get()),
                static_cast<const float*>(fixture.router_norm.get()), 0.6f,
                static_cast<const float*>(fixture.expert_norm.get()), 1e-6f, 1,
                &params, 0, d_ws.get(), d_out.get(), streams.main_stream),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeLayerBlockStaged(
                &shape, &base_arena, &untouched.stage, d_act.get(), nullptr,
                static_cast<const float*>(fixture.router_norm.get()), 0.6f,
                static_cast<const float*>(fixture.expert_norm.get()), 1e-6f, 1,
                &params, 0, d_ws.get(), d_out.get(), streams.main_stream),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeLayerBlockStaged(
                &shape, &base_arena, &untouched.stage, d_act.get(),
                static_cast<const float*>(fixture.per_expert_scale.get()),
                static_cast<const float*>(fixture.router_norm.get()), 0.6f,
                static_cast<const float*>(fixture.expert_norm.get()), 1e-6f, 1,
                &params, 0, d_ws.get(), nullptr, streams.main_stream),
            cudaErrorInvalidValue);

  // PlanForTest invalid-argument rejections.
  {
    int32_t in_id = 0;
    int32_t out_slot = -1;
    LiteRtNvidiaMoeStagePlanState st_out = {};
    EXPECT_EQ(LiteRtNvidiaMoeStagePlanForTest(nullptr, &in_id, 1, kExperts,
                                              &out_slot, &st_out),
              cudaErrorInvalidValue);
    LiteRtNvidiaMoeStage bad = untouched.stage;
    bad.buffer = static_cast<char*>(untouched.stage.buffer) + 8;
    EXPECT_EQ(LiteRtNvidiaMoeStagePlanForTest(&bad, &in_id, 1, kExperts,
                                              &out_slot, &st_out),
              cudaErrorInvalidValue);
    bad = untouched.stage;
    bad.slots = 65;
    EXPECT_EQ(LiteRtNvidiaMoeStagePlanForTest(&bad, &in_id, 1, 80, &out_slot,
                                              &st_out),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaMoeStagePlanForTest(&untouched.stage, &in_id, 257,
                                              kExperts, &out_slot, &st_out),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaMoeStagePlanForTest(&untouched.stage, &in_id, 1,
                                              kExperts, &out_slot, nullptr),
              cudaErrorInvalidValue);
  }

  // Nothing was launched: stage stays all zero and guard bytes are intact.
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<uint8_t> front(untouched.bytes, 0xff);
  ASSERT_EQ(cudaMemcpy(front.data(), untouched.buffer.get(), front.size(),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(std::count(front.begin(), front.end(), 0),
            static_cast<std::ptrdiff_t>(front.size()));
  untouched.ExpectGuard();
}

TEST(Int4BlockGemvTest, MoeBlockStagedSmallShapeWaves) {
  constexpr int kExperts = 16;
  constexpr int kModelDim = 256;
  constexpr int kHiddenDim = 128;
  constexpr int kDenseHidden = 64;
  constexpr float kRouterMul = 0.7f;
  constexpr float kEps = 1e-6f;

  const BlockTestArena fixture(kExperts, kModelDim, kHiddenDim, kDenseHidden,
                               9101, /*with_halves=*/true,
                               /*host_misalign=*/8);
  const ScopedBlockStreams streams;
  const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);

  const LiteRtNvidiaMoeShape max_shape = {8,          3, kExperts, kModelDim,
                                          kHiddenDim, 1, 0};
  const LiteRtNvidiaMoeArena sample_halves =
      fixture.DeviceArena(1, 0, /*compact_scales=*/0);
  const LiteRtNvidiaMoeArena sample_compact =
      fixture.DeviceArena(1, 1, /*compact_scales=*/1);
  const size_t max_stage_bytes = std::max(
      LiteRtNvidiaMoeStageBytes(&max_shape, &sample_halves, kExperts),
      LiteRtNvidiaMoeStageBytes(&max_shape, &sample_compact, kExperts));
  ReusableStage stage(max_stage_bytes);
  ASSERT_TRUE(stage.buffer);

  auto d_ws = AllocateCuda(
      LiteRtNvidiaMoeBlockWorkspaceBytes(&max_shape, kDenseHidden, 1));
  auto d_out = AllocateCuda(static_cast<size_t>(8) * kModelDim * 2);
  ASSERT_TRUE(d_ws && d_out);

  CudaAllocation d_acts[3];
  for (int a = 0; a < 3; ++a) {
    d_acts[a] = UploadVector(MakeBlockActivation(8, kModelDim, 9200 + a));
    ASSERT_TRUE(d_acts[a]);
  }

  int covered_one_wave_all_experts = 0;
  int covered_grouped_waves = 0;
  int covered_row_waves = 0;

  for (const int rows : {1, 3, 8}) {
    const LiteRtNvidiaMoeShape shape = {
        rows, /*top_k=*/2, kExperts, kModelDim, kHiddenDim, 1, 0};
    const size_t out_bytes =
        static_cast<size_t>(rows) * kModelDim * sizeof(uint16_t);
    for (const int decode_opt : {0, 1}) {
      ScopedMoeDecodeOptOverride opt_guard(decode_opt);
      for (const int compact_scales : {1, 0}) {
        for (const int expert_major : {1, 0}) {
          for (const int group_rows : {1, 0}) {
            if (compact_scales == 0 && group_rows == 1) continue;
            for (const int slot_rows : {0, 1}) {
              if (slot_rows == 1 && group_rows == 0) continue;
              const LiteRtNvidiaMoeArena device_arena =
                  fixture.DeviceArena(expert_major, group_rows, compact_scales);
              const LiteRtNvidiaMoeArena host_arena =
                  fixture.Remap(device_arena);
              std::vector<uint16_t> want[3];
              for (int a = 0; a < 3; ++a) {
                ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
                const cudaError_t ref_st =
                    slot_rows != 0
                        ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                              &shape, &device_arena, d_acts[a].get(),
                              static_cast<const float*>(
                                  fixture.per_expert_scale.get()),
                              static_cast<const float*>(
                                  fixture.router_norm.get()),
                              kRouterMul,
                              static_cast<const float*>(
                                  fixture.expert_norm.get()),
                              kEps, /*renormalize=*/1, &params, d_ws.get(),
                              d_out.get(), streams.main_stream)
                        : LiteRtNvidiaLaunchMoeLayerBlock(
                              &shape, &device_arena, d_acts[a].get(),
                              static_cast<const float*>(
                                  fixture.per_expert_scale.get()),
                              static_cast<const float*>(
                                  fixture.router_norm.get()),
                              kRouterMul,
                              static_cast<const float*>(
                                  fixture.expert_norm.get()),
                              kEps, /*renormalize=*/1, &params, d_ws.get(),
                              d_out.get(), streams.main_stream);
                ASSERT_EQ(ref_st, cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(streams.main_stream),
                          cudaSuccess);
                want[a].resize(static_cast<size_t>(rows) * kModelDim);
                ASSERT_EQ(cudaMemcpy(want[a].data(), d_out.get(), out_bytes,
                                     cudaMemcpyDeviceToHost),
                          cudaSuccess);
              }
              for (const int32_t slots : {2, 4, 16}) {
                const int32_t w = LiteRtNvidiaMoeBlockStageWaves(
                    &shape, &host_arena, slots, slot_rows);
                const bool grouped = slot_rows == 0 && group_rows != 0 &&
                                     compact_scales != 0 && rows >= 2;
                if (slots >= kExperts) {
                  EXPECT_EQ(w, 1);
                  ++covered_one_wave_all_experts;
                } else if (w > 1) {
                  if (grouped) {
                    ++covered_grouped_waves;
                  } else {
                    ++covered_row_waves;
                  }
                }
                const size_t stage_bytes =
                    LiteRtNvidiaMoeStageBytes(&shape, &host_arena, slots);
                for (const int32_t sticky : {1, 0}) {
                  SCOPED_TRACE(::testing::Message()
                               << "rows=" << rows << " decode_opt="
                               << decode_opt << " compact=" << compact_scales
                               << " expert_major=" << expert_major
                               << " group_rows=" << group_rows
                               << " slot_rows=" << slot_rows
                               << " slots=" << slots << " sticky=" << sticky);
                  stage.Reset(stage_bytes, slots, sticky);
                  ASSERT_TRUE(LiteRtNvidiaMoeBlockStagedSupports(
                      &shape, &host_arena, &stage.stage));
                  for (int a = 0; a < 3; ++a) {
                    ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes),
                              cudaSuccess);
                    ASSERT_EQ(
                        LiteRtNvidiaLaunchMoeLayerBlockStaged(
                            &shape, &host_arena, &stage.stage, d_acts[a].get(),
                            static_cast<const float*>(
                                fixture.per_expert_scale.get()),
                            static_cast<const float*>(
                                fixture.router_norm.get()),
                            kRouterMul,
                            static_cast<const float*>(
                                fixture.expert_norm.get()),
                            kEps, /*renormalize=*/1, &params, slot_rows,
                            d_ws.get(), d_out.get(), streams.main_stream),
                        cudaSuccess);
                    ASSERT_EQ(cudaStreamSynchronize(streams.main_stream),
                              cudaSuccess);
                    std::vector<uint16_t> got(static_cast<size_t>(rows) *
                                              kModelDim);
                    ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), out_bytes,
                                         cudaMemcpyDeviceToHost),
                              cudaSuccess);
                    ASSERT_EQ(
                        std::memcmp(got.data(), want[a].data(), out_bytes), 0);
                    stage.ExpectGuard();
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // Also verify one wave with slots == experts < rows * top_k (8 * 3 = 24 > 16)
  // in ungrouped mode: all 8 rows fit in one wave because distinct experts <=
  // 16.
  {
    const LiteRtNvidiaMoeShape shape = {
        8, /*top_k=*/3, kExperts, kModelDim, kHiddenDim, 1, 0};
    const size_t out_bytes =
        static_cast<size_t>(8) * kModelDim * sizeof(uint16_t);
    const LiteRtNvidiaMoeArena device_arena = fixture.DeviceArena(1, 0, 1);
    const LiteRtNvidiaMoeArena host_arena = fixture.Remap(device_arena);
    EXPECT_EQ(LiteRtNvidiaMoeBlockStageWaves(&shape, &host_arena, kExperts, 0),
              1);
    const size_t stage_bytes =
        LiteRtNvidiaMoeStageBytes(&shape, &host_arena, kExperts);
    stage.Reset(stage_bytes, kExperts, /*sticky=*/1);
    for (int a = 0; a < 3; ++a) {
      ASSERT_EQ(
          LiteRtNvidiaLaunchMoeLayerBlock(
              &shape, &device_arena, d_acts[a].get(),
              static_cast<const float*>(fixture.per_expert_scale.get()),
              static_cast<const float*>(fixture.router_norm.get()), kRouterMul,
              static_cast<const float*>(fixture.expert_norm.get()), kEps, 1,
              &params, d_ws.get(), d_out.get(), streams.main_stream),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
      std::vector<uint16_t> want(static_cast<size_t>(8) * kModelDim);
      ASSERT_EQ(cudaMemcpy(want.data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
      ASSERT_EQ(
          LiteRtNvidiaLaunchMoeLayerBlockStaged(
              &shape, &host_arena, &stage.stage, d_acts[a].get(),
              static_cast<const float*>(fixture.per_expert_scale.get()),
              static_cast<const float*>(fixture.router_norm.get()), kRouterMul,
              static_cast<const float*>(fixture.expert_norm.get()), kEps, 1,
              &params, /*slot_rows=*/0, d_ws.get(), d_out.get(),
              streams.main_stream),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
      std::vector<uint16_t> got(static_cast<size_t>(8) * kModelDim);
      ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(std::memcmp(got.data(), want.data(), out_bytes), 0);
      stage.ExpectGuard();
    }
  }

  EXPECT_GT(covered_one_wave_all_experts, 0);
  EXPECT_GT(covered_grouped_waves, 0);
  EXPECT_GT(covered_row_waves, 0);
}

TEST(Int4BlockGemvTest, NarrowTileRowsBitExact) {
  struct Shape {
    int n;
    int k;
  };
  const Shape shapes[] = {
      {128, 2816},  // 96-thread tier
      {130, 2816},  // 96-thread tier, partial last block
      {256, 2048},  // 64-thread tier
      {128, 2048},  // 64-thread tier
  };
  const auto upload = [](const void* data, size_t bytes) {
    auto device = AllocateCuda(bytes);
    EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  };

  constexpr int kMaxRows = kLiteRtNvidiaInt4BlockGemvMaxRows;
  for (const Shape& sh : shapes) {
    SCOPED_TRACE(::testing::Message() << "n=" << sh.n << " k=" << sh.k);
    const std::vector<uint8_t> weights =
        MakeInt4Weights(sh.n, sh.k, 31 + sh.n % 19);
    const std::vector<uint16_t> scales = MakeScales(sh.n, sh.k, 41 + sh.k % 17);
    auto d_w = upload(weights.data(), weights.size());
    auto d_s = upload(scales.data(), scales.size() * sizeof(uint16_t));
    std::vector<float> norm_scale(sh.k);
    for (int i = 0; i < sh.k; ++i) {
      norm_scale[i] = 0.75f + 0.001f * static_cast<float>(i % 43);
    }
    auto d_ns = upload(norm_scale.data(), norm_scale.size() * sizeof(float));
    std::vector<uint16_t> x(static_cast<size_t>(kMaxRows) * sh.k);
    for (size_t i = 0; i < x.size(); ++i) {
      const int centered = static_cast<int>((i * 29 + 11) % 101) - 50;
      x[i] = FloatToBf16Bits(static_cast<float>(centered) / 19.0f);
    }
    auto d_x = upload(x.data(), x.size() * sizeof(uint16_t));
    auto d_out =
        AllocateCuda(static_cast<size_t>(kMaxRows) * sh.n * sizeof(uint16_t));
    ASSERT_TRUE(d_w && d_s && d_ns && d_x && d_out);

    ScopedMoeDecodeOptOverride opt_on(1);
    for (const bool normed : {false, true}) {
      const float* norm_ptr =
          normed ? static_cast<const float*>(d_ns.get()) : nullptr;
      const float norm_mul = normed ? 1.15f : 1.0f;
      auto run_launch = [&](bool use_rows_api, int rows, int32_t narrow_tile) {
        ScopedGemvNarrowTileRowsOverride narrow_guard(narrow_tile);
        const size_t out_bytes =
            static_cast<size_t>(rows) * sh.n * sizeof(uint16_t);
        EXPECT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
        const cudaError_t status =
            use_rows_api
                ? LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                      d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                      d_s.get(), norm_ptr, 1e-6f, norm_mul, d_out.get(), rows,
                      sh.k, sh.n, /*gate=*/0, nullptr)
                : LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                      d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                      d_s.get(), norm_ptr, 1e-6f, norm_mul, d_out.get(), rows,
                      sh.k, sh.n, /*gate=*/0, nullptr);
        EXPECT_EQ(status, cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> out(static_cast<size_t>(rows) * sh.n);
        EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return out;
      };

      for (const int rows : {1, 5, 8}) {
        const size_t out_bytes =
            static_cast<size_t>(rows) * sh.n * sizeof(uint16_t);
        const std::vector<uint16_t> ref = run_launch(false, rows, 1);
        for (const int32_t narrow : {2, 4, -1}) {
          const std::vector<uint16_t> got = run_launch(false, rows, narrow);
          ASSERT_EQ(std::memcmp(got.data(), ref.data(), out_bytes), 0)
              << "slot rows=" << rows << " normed=" << normed
              << " narrow=" << narrow;
        }
        int nonzero = 0;
        for (uint16_t bits : ref) {
          ASSERT_TRUE(std::isfinite(Bf16BitsToFloat(bits)));
          nonzero += (bits & 0x7fffu) != 0 ? 1 : 0;
        }
        EXPECT_GT(nonzero, rows * sh.n / 2);
      }

      // Single-row RowsNormed entry matches SlotRows narrow=1 bit for bit.
      const size_t row_bytes = static_cast<size_t>(sh.n) * sizeof(uint16_t);
      const std::vector<uint16_t> rows_ref = run_launch(true, 1, 1);
      for (const int32_t narrow : {2, 4, -1}) {
        const std::vector<uint16_t> got = run_launch(true, 1, narrow);
        ASSERT_EQ(std::memcmp(got.data(), rows_ref.data(), row_bytes), 0)
            << "rows=1 RowsNormed normed=" << normed << " narrow=" << narrow;
      }
    }
  }
}

TEST(Int4BlockGemvTest, MoeLayerBlockDispatchSwitchesBitExact) {
  constexpr float kRouterMul = 0.6f;
  constexpr float kEps = 1e-6f;
  constexpr size_t kWsGuard = 4096;

  struct ShapeConfig {
    const char* name;
    int model_dim;
    int hidden_dim;
    int experts;
    int top_k;
    int dense_hidden;
  };
  const ShapeConfig configs[] = {
      {"26B", 2816, 704, 128, 8, 2112},
      // Small shape: 64-thread tier, partial last router tile (130), odd dense
      // width in blocks (96 = 3 * 32).
      {"small_odd_dense", 2048, 64, 130, 4, 96},
  };

  struct Mode {
    const char* name;
    int rows;
    int group_rows;
    int slot_rows;
  };
  const Mode modes[] = {
      {"rows1", 1, 1, 0},
      {"rows5_grp", 5, 1, 0},
      {"rows5_slot", 5, 0, 1},
      {"rows8_slot", 8, 0, 1},
  };

  const ScopedBlockStreams streams;
  uint64_t seed = 9400;
  for (const ShapeConfig& cfg : configs) {
    SCOPED_TRACE(::testing::Message() << "shape=" << cfg.name);
    const BlockTestArena fixture(cfg.experts, cfg.model_dim, cfg.hidden_dim,
                                 cfg.dense_hidden, ++seed);
    const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);
    const LiteRtNvidiaMoeShape max_shape = {
        8, cfg.top_k, cfg.experts, cfg.model_dim, cfg.hidden_dim, 1, 0};
    const size_t max_ws =
        LiteRtNvidiaMoeBlockWorkspaceBytes(&max_shape, cfg.dense_hidden, 1);
    ASSERT_GT(max_ws, 0u);
    auto d_ws = AllocateCuda(max_ws + kWsGuard);
    auto d_ws_graph = AllocateCuda(max_ws + kWsGuard);
    auto d_out =
        AllocateCuda(static_cast<size_t>(8) * cfg.model_dim * sizeof(uint16_t));
    auto d_out_graph =
        AllocateCuda(static_cast<size_t>(8) * cfg.model_dim * sizeof(uint16_t));
    auto d_act =
        AllocateCuda(static_cast<size_t>(8) * cfg.model_dim * sizeof(uint16_t));
    ASSERT_TRUE(d_ws && d_ws_graph && d_out && d_out_graph && d_act);

    std::vector<uint16_t> host_acts[3];
    for (int i = 0; i < 3; ++i) {
      host_acts[i] = MakeBlockActivation(8, cfg.model_dim, ++seed);
    }

    const auto check_ws_guard = [&](void* ws, size_t ws_bytes) {
      std::vector<uint8_t> guard(kWsGuard);
      ASSERT_EQ(
          cudaMemcpy(guard.data(), static_cast<const char*>(ws) + ws_bytes,
                     kWsGuard, cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
                static_cast<std::ptrdiff_t>(kWsGuard));
    };

    ScopedMoeDecodeOptOverride opt_on(1);
    for (const Mode& mode : modes) {
      SCOPED_TRACE(::testing::Message() << "mode=" << mode.name);
      const LiteRtNvidiaMoeShape shape = {
          mode.rows, cfg.top_k, cfg.experts, cfg.model_dim, cfg.hidden_dim,
          1,         0};
      const LiteRtNvidiaMoeArena dev_arena =
          fixture.DeviceArena(/*expert_major=*/1, mode.group_rows,
                              /*compact_scales=*/1);
      const size_t ws_bytes =
          LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, cfg.dense_hidden, 1);
      ASSERT_GT(ws_bytes, 0u);
      const size_t out_bytes =
          static_cast<size_t>(mode.rows) * cfg.model_dim * sizeof(uint16_t);
      ASSERT_EQ(cudaMemcpy(d_act.get(), host_acts[0].data(), out_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      auto run_eager = [&](int32_t narrow, int32_t dense, int32_t rf) {
        ScopedGemvNarrowTileRowsOverride narrow_guard(narrow);
        ScopedMoeBlockDenseTileRowsOverride dense_guard(dense);
        ScopedMoeBlockRouterFirstOverride rf_guard(rf);
        EXPECT_EQ(cudaMemset(static_cast<char*>(d_ws.get()) + ws_bytes, 0xa5,
                             kWsGuard),
                  cudaSuccess);
        EXPECT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
        const cudaError_t status =
            mode.slot_rows != 0
                ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                      &shape, &dev_arena, d_act.get(),
                      static_cast<const float*>(fixture.per_expert_scale.get()),
                      static_cast<const float*>(fixture.router_norm.get()),
                      kRouterMul,
                      static_cast<const float*>(fixture.expert_norm.get()),
                      kEps, /*renormalize=*/1, &params, d_ws.get(), d_out.get(),
                      streams.main_stream)
                : LiteRtNvidiaLaunchMoeLayerBlock(
                      &shape, &dev_arena, d_act.get(),
                      static_cast<const float*>(fixture.per_expert_scale.get()),
                      static_cast<const float*>(fixture.router_norm.get()),
                      kRouterMul,
                      static_cast<const float*>(fixture.expert_norm.get()),
                      kEps, /*renormalize=*/1, &params, d_ws.get(), d_out.get(),
                      streams.main_stream);
        EXPECT_EQ(status, cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
        check_ws_guard(d_ws.get(), ws_bytes);
        std::vector<uint16_t> out(static_cast<size_t>(mode.rows) *
                                  cfg.model_dim);
        EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return out;
      };

      // All-off reference: narrow=1, dense=0, router-first=0.
      const std::vector<uint16_t> all_off = run_eager(1, 0, 0);
      int nonzero = 0;
      for (uint16_t bits : all_off) {
        ASSERT_TRUE(std::isfinite(Bf16BitsToFloat(bits)));
        nonzero += (bits & 0x7fffu) != 0 ? 1 : 0;
      }
      EXPECT_GT(nonzero, mode.rows * cfg.model_dim / 2);

      // All 8 switch combinations match all-off bit for bit (router-first=8 so
      // 5-row and 8-row launches also exercise the reordered enqueue path).
      for (const int32_t narrow : {1, -1}) {
        for (const int32_t dense : {0, 4}) {
          for (const int32_t rf : {0, 8}) {
            const std::vector<uint16_t> got = run_eager(narrow, dense, rf);
            ASSERT_EQ(std::memcmp(got.data(), all_off.data(), out_bytes), 0)
                << "narrow=" << narrow << " dense=" << dense << " rf=" << rf;
          }
        }
      }
      // Production defaults (all switches unset) match all-off bit for bit.
      {
        const std::vector<uint16_t> got = run_eager(-1, -1, -1);
        ASSERT_EQ(std::memcmp(got.data(), all_off.data(), out_bytes), 0)
            << "all-defaults";
      }

      // All-on captured under cudaStreamCaptureModeGlobal, replayed 3 times.
      cudaGraph_t graph = nullptr;
      {
        ScopedGemvNarrowTileRowsOverride narrow_guard(-1);
        ScopedMoeBlockDenseTileRowsOverride dense_guard(4);
        ScopedMoeBlockRouterFirstOverride rf_guard(8);
        ASSERT_EQ(cudaStreamBeginCapture(streams.main_stream,
                                         cudaStreamCaptureModeGlobal),
                  cudaSuccess);
        const cudaError_t launched =
            mode.slot_rows != 0
                ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                      &shape, &dev_arena, d_act.get(),
                      static_cast<const float*>(fixture.per_expert_scale.get()),
                      static_cast<const float*>(fixture.router_norm.get()),
                      kRouterMul,
                      static_cast<const float*>(fixture.expert_norm.get()),
                      kEps, /*renormalize=*/1, &params, d_ws_graph.get(),
                      d_out_graph.get(), streams.main_stream)
                : LiteRtNvidiaLaunchMoeLayerBlock(
                      &shape, &dev_arena, d_act.get(),
                      static_cast<const float*>(fixture.per_expert_scale.get()),
                      static_cast<const float*>(fixture.router_norm.get()),
                      kRouterMul,
                      static_cast<const float*>(fixture.expert_norm.get()),
                      kEps, /*renormalize=*/1, &params, d_ws_graph.get(),
                      d_out_graph.get(), streams.main_stream);
        ASSERT_EQ(cudaStreamEndCapture(streams.main_stream, &graph),
                  cudaSuccess);
        ASSERT_EQ(launched, cudaSuccess);
        ASSERT_NE(graph, nullptr);
      }
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

      std::vector<uint16_t> prev_output;
      for (int replay = 0; replay < 3; ++replay) {
        ASSERT_EQ(cudaMemcpy(d_act.get(), host_acts[replay].data(), out_bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        const std::vector<uint16_t> eager_ref = run_eager(1, 0, 0);
        ASSERT_EQ(cudaMemset(static_cast<char*>(d_ws_graph.get()) + ws_bytes,
                             0xa5, kWsGuard),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_out_graph.get(), 0, out_bytes), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, streams.main_stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
        check_ws_guard(d_ws_graph.get(), ws_bytes);
        std::vector<uint16_t> graph_out(static_cast<size_t>(mode.rows) *
                                        cfg.model_dim);
        ASSERT_EQ(cudaMemcpy(graph_out.data(), d_out_graph.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(std::memcmp(graph_out.data(), eager_ref.data(), out_bytes), 0)
            << "replay=" << replay;
        EXPECT_NE(graph_out, prev_output) << "replay=" << replay;
        prev_output = graph_out;
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }

    // Staged launch: rows=1 (1 wave) and rows=3 slot rows with slots == top_k
    // (3 waves), all-on against all-off.
    const LiteRtNvidiaMoeArena sample_arena =
        fixture.DeviceArena(/*expert_major=*/1, /*group_rows=*/0,
                            /*compact_scales=*/1);
    const size_t stage_bytes =
        LiteRtNvidiaMoeStageBytes(&max_shape, &sample_arena, cfg.top_k);
    ASSERT_GT(stage_bytes, 0u);
    ReusableStage stage(stage_bytes);
    ASSERT_TRUE(stage.buffer);

    struct StagedCase {
      int rows;
      int slot_rows;
      int32_t expected_waves;
    };
    const StagedCase staged_cases[] = {
        {1, 0, 1},
        {3, 1, 3},
    };
    for (const StagedCase& sc : staged_cases) {
      SCOPED_TRACE(::testing::Message() << "staged rows=" << sc.rows
                                        << " slot_rows=" << sc.slot_rows);
      const LiteRtNvidiaMoeShape shape = {
          sc.rows, cfg.top_k, cfg.experts, cfg.model_dim, cfg.hidden_dim, 1, 0};
      const LiteRtNvidiaMoeArena dev_arena =
          fixture.DeviceArena(/*expert_major=*/1, /*group_rows=*/0,
                              /*compact_scales=*/1);
      const LiteRtNvidiaMoeArena host_arena = fixture.Remap(dev_arena);
      ASSERT_EQ(LiteRtNvidiaMoeBlockStageWaves(&shape, &host_arena, cfg.top_k,
                                               sc.slot_rows),
                sc.expected_waves);
      const size_t ws_bytes =
          LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, cfg.dense_hidden, 1);
      const size_t out_bytes =
          static_cast<size_t>(sc.rows) * cfg.model_dim * sizeof(uint16_t);
      ASSERT_EQ(cudaMemcpy(d_act.get(), host_acts[1].data(), out_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      auto run_staged = [&](int32_t narrow, int32_t dense, int32_t rf) {
        ScopedGemvNarrowTileRowsOverride narrow_guard(narrow);
        ScopedMoeBlockDenseTileRowsOverride dense_guard(dense);
        ScopedMoeBlockRouterFirstOverride rf_guard(rf);
        stage.Reset(stage_bytes, cfg.top_k, /*sticky=*/1);
        EXPECT_EQ(cudaMemset(static_cast<char*>(d_ws.get()) + ws_bytes, 0xa5,
                             kWsGuard),
                  cudaSuccess);
        EXPECT_EQ(cudaMemset(d_out.get(), 0, out_bytes), cudaSuccess);
        EXPECT_EQ(
            LiteRtNvidiaLaunchMoeLayerBlockStaged(
                &shape, &host_arena, &stage.stage, d_act.get(),
                static_cast<const float*>(fixture.per_expert_scale.get()),
                static_cast<const float*>(fixture.router_norm.get()),
                kRouterMul,
                static_cast<const float*>(fixture.expert_norm.get()), kEps,
                /*renormalize=*/1, &params, sc.slot_rows, d_ws.get(),
                d_out.get(), streams.main_stream),
            cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
        check_ws_guard(d_ws.get(), ws_bytes);
        stage.ExpectGuard();
        std::vector<uint16_t> out(static_cast<size_t>(sc.rows) * cfg.model_dim);
        EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return out;
      };

      const std::vector<uint16_t> staged_off = run_staged(1, 0, 0);
      const std::vector<uint16_t> staged_on = run_staged(-1, 4, 8);
      ASSERT_EQ(std::memcmp(staged_on.data(), staged_off.data(), out_bytes), 0);
      const std::vector<uint16_t> staged_def = run_staged(-1, -1, -1);
      ASSERT_EQ(std::memcmp(staged_def.data(), staged_off.data(), out_bytes),
                0);
    }
  }
}

// --- The fused decode down projection (MoeDownFusedKernel) ------------------
//
// A decode launch with the decode optimizations on and at most 8 routed
// experts a row adds a row's experts in one kernel, in FP32: for each routed
// expert in the row's order, a chain of fused multiply-adds per block of 32
// hidden dims (lane b % 32 of a warp continues its chain with block b), the
// 32 lanes' sums added pairwise 16, 8, 4, 2 and 1 lanes apart, the result
// times the pair's weight, and that added to the row's sum. The tests below
// hold every launch that reaches the kernel to the bits of that order as the
// host computes it. They state outputs alone, never a grid or a block size:
// they hold as they are for any kernel that keeps the order.

size_t RoundUpTo256(size_t bytes) { return (bytes + 255) / 256 * 256; }

// Where the workspace of a decode launch (at most
// kLiteRtNvidiaInt4BlockGemvMaxRows rows) holds the FP32 hidden rows
// [rows * top_k, hidden_dim]: behind the routing's indices and weights and
// the logits.
size_t DecodeHiddenOffset(const LiteRtNvidiaMoeShape& shape) {
  const size_t pairs = static_cast<size_t>(shape.rows) * shape.top_k;
  return RoundUpTo256(pairs * sizeof(int32_t)) +
         RoundUpTo256(pairs * sizeof(float)) +
         RoundUpTo256(static_cast<size_t>(shape.rows) * shape.experts *
                      sizeof(uint16_t));
}

// Where it holds the FP32 sums of the down projection, which a layer block's
// epilogue reads [rows, model_dim]: behind the hidden rows.
size_t DecodePartialOffset(const LiteRtNvidiaMoeShape& shape) {
  const size_t pairs = static_cast<size_t>(shape.rows) * shape.top_k;
  return DecodeHiddenOffset(shape) +
         RoundUpTo256(pairs * shape.hidden_dim * sizeof(float));
}

template <typename T>
std::vector<T> ReadDevice(const void* device, size_t count) {
  std::vector<T> host(count);
  if (count != 0) {
    EXPECT_EQ(cudaMemcpy(host.data(), device, count * sizeof(T),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  return host;
}

// `count` values from byte `offset` of a workspace read back to the host.
template <typename T>
std::vector<T> ValuesAt(const std::vector<uint8_t>& bytes, size_t offset,
                        size_t count) {
  std::vector<T> values(count);
  if (offset + count * sizeof(T) > bytes.size()) {
    ADD_FAILURE() << count << " values at " << offset << " of " << bytes.size()
                  << " bytes";
    return values;
  }
  std::memcpy(values.data(), bytes.data() + offset, count * sizeof(T));
  return values;
}

// The pieces of a down projection on the host, [model_dim * experts] rows of
// hidden_dim columns in the order the arena then claims. A piece the arena
// does not hold is empty.
struct HostDownPieces {
  std::vector<uint8_t> int4;       // [rows, hidden_dim / 2]
  std::vector<uint8_t> int2;       // [rows, hidden_dim / 4]
  std::vector<uint8_t> fractions;  // [rows, hidden_dim / 32]
  std::vector<uint16_t> maxima;    // FP16 [rows]
  std::vector<uint16_t> halves;    // FP16 [rows, hidden_dim / 32]
};

HostDownPieces ReadDownPieces(const void* int4, const void* int2,
                              const void* fractions, const void* maxima,
                              const void* halves, size_t rows,
                              size_t hidden_dim) {
  HostDownPieces pieces;
  const size_t blocks = hidden_dim / 32;
  if (int4 != nullptr) {
    pieces.int4 = ReadDevice<uint8_t>(int4, rows * hidden_dim / 2);
  }
  if (int2 != nullptr) {
    pieces.int2 = ReadDevice<uint8_t>(int2, rows * hidden_dim / 4);
  }
  if (fractions != nullptr) {
    pieces.fractions = ReadDevice<uint8_t>(fractions, rows * blocks);
  }
  if (maxima != nullptr) pieces.maxima = ReadDevice<uint16_t>(maxima, rows);
  if (halves != nullptr) {
    pieces.halves = ReadDevice<uint16_t>(halves, rows * blocks);
  }
  return pieces;
}

// How an arena reads the pieces (LiteRtNvidiaMoeArena's fields).
struct HostDownCodes {
  int weight_bits;  // 4 or 2
  int centered;
  int compact_scales;
  int expert_major;
};

// The sums [rows, model_dim] of the fused down projection over the hidden
// rows the device computed, in the kernel's FP32 order. Every operand is a
// float and every product that an addition follows is a fused multiply-add
// of the kernel's or is rounded on its own (the kernel's crosses shared
// memory; the host's a volatile), so the host's bits are the device's.
std::vector<float> HostFusedDown(const LiteRtNvidiaMoeShape& shape,
                                 const HostDownPieces& down,
                                 const HostDownCodes& codes,
                                 const std::vector<float>& hidden,
                                 const std::vector<int32_t>& indices,
                                 const std::vector<float>& weights,
                                 const std::vector<float>& expert_scale) {
  const size_t hidden_dim = static_cast<size_t>(shape.hidden_dim);
  const size_t model_dim = static_cast<size_t>(shape.model_dim);
  const size_t blocks = hidden_dim / 32;
  const bool int2 = codes.weight_bits == 2;
  const std::vector<uint8_t>& packed = int2 ? down.int2 : down.int4;
  const size_t row_bytes = hidden_dim / (int2 ? 4 : 2);
  std::vector<float> sums(static_cast<size_t>(shape.rows) * model_dim, 0.0f);
  for (int r = 0; r < shape.rows; ++r) {
    for (size_t o = 0; o < model_dim; ++o) {
      float m = 0.0f;
      for (int j = 0; j < shape.top_k; ++j) {
        const size_t pair = static_cast<size_t>(r) * shape.top_k + j;
        const int32_t expert = indices[pair];
        if (expert < 0 || expert >= shape.experts) {
          m = m + 0.0f;
          continue;
        }
        const size_t row = codes.expert_major != 0
                               ? static_cast<size_t>(expert) * model_dim + o
                               : o * shape.experts + expert;
        const uint8_t* row_codes = packed.data() + row * row_bytes;
        float lanes[32];
        for (float& lane : lanes) lane = 0.0f;
        for (size_t b = 0; b < blocks; ++b) {
          float scale = 0.0f;
          if (codes.compact_scales != 0) {
            volatile float unit =
                HalfBitsToFloat(down.maxima[row]) * (1.0f / 255.0f);
            scale = unit * static_cast<float>(down.fractions[row * blocks + b]);
          } else {
            scale = HalfBitsToFloat(down.halves[row * blocks + b]);
          }
          // INT2: a weight is fmaf(q, mul, add) (CrumbMul, CrumbAdd).
          const float mul = codes.centered != 0 ? scale + scale : scale;
          const float add =
              codes.centered != 0 && scale != 0.0f ? scale : -0.0f;
          float acc = lanes[b % 32];
          for (size_t c = b * 32; c < (b + 1) * 32; ++c) {
            const float x = hidden[pair * hidden_dim + c];
            float weight = 0.0f;
            if (int2) {
              const int crumb = (row_codes[c / 4] >> (2 * (c % 4))) & 0x3;
              weight = std::fma(static_cast<float>((crumb ^ 2) - 2), mul, add);
            } else {
              const int nibble = (row_codes[c / 2] >> (4 * (c % 2))) & 0xf;
              weight = static_cast<float>((nibble ^ 8) - 8) * scale;
            }
            acc = std::fma(x, weight, acc);
          }
          lanes[b % 32] = acc;
        }
        for (int offset = 16; offset > 0; offset /= 2) {
          for (int lane = 0; lane < offset; ++lane) {
            lanes[lane] = lanes[lane] + lanes[lane + offset];
          }
        }
        const float pair_weight = weights[pair] * expert_scale[expert];
        volatile float product = pair_weight * lanes[0];
        m = m + product;
      }
      sums[static_cast<size_t>(r) * model_dim + o] = m;
    }
  }
  return sums;
}

// A launch's BF16 words are the host's sums rounded to BF16, every one of
// them written.
void ExpectOutputIsHostSums(const std::vector<uint16_t>& got,
                            const std::vector<float>& want) {
  ASSERT_FALSE(got.empty());
  ASSERT_EQ(got.size(), want.size());
  size_t unwritten = 0;
  size_t nonzero = 0;
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    unwritten += std::isfinite(Bf16BitsToFloat(got[i])) ? 0 : 1;
    nonzero += (got[i] & 0x7fffu) != 0 ? 1 : 0;
    if (got[i] != FloatToBf16Bits(want[i]) && mismatches++ == 0) first = i;
  }
  EXPECT_EQ(unwritten, 0u) << "of " << got.size();
  EXPECT_GT(nonzero, 0u);
  EXPECT_EQ(mismatches, 0u)
      << "output words of " << got.size() << ", first at " << first << ": "
      << got[first] << " for the host's " << FloatToBf16Bits(want[first]);
}

// The FP32 sums a launch left are the host's, bit for bit.
void ExpectSumsAreHostSums(const std::vector<float>& got,
                           const std::vector<float>& want) {
  ASSERT_FALSE(got.empty());
  ASSERT_EQ(got.size(), want.size());
  size_t nonzero = 0;
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    uint32_t got_bits = 0;
    uint32_t want_bits = 0;
    std::memcpy(&got_bits, &got[i], sizeof(got_bits));
    std::memcpy(&want_bits, &want[i], sizeof(want_bits));
    nonzero += (got_bits & 0x7fffffffu) != 0 ? 1 : 0;
    if (got_bits != want_bits && mismatches++ == 0) first = i;
  }
  EXPECT_GT(nonzero, 0u);
  EXPECT_EQ(mismatches, 0u)
      << "sums of " << got.size() << ", first at " << first << ": "
      << got[first] << " for the host's " << want[first];
}

// A decode launch whose down projection is the fused kernel's.
struct MoeDownCase {
  int rows;
  int top_k;
  int experts;
  int model_dim;
  int hidden_dim;
  int kind;          // DualExperts::Arena's
  int expert_major;  // LiteRtNvidiaMoeArena's
  int routing;       // DualInputs::Launch's (the captured launches)
};

// Hidden dims of 8, 16, 22, 32 and 64 blocks (half a warp's lanes and fewer,
// more, a block a lane, and two blocks a lane), every top_k from 1 to 8, the
// four kinds of experts, one row and three, both row orders, with pairs of no
// expert; then the two widths the kernel decodes at.
std::vector<MoeDownCase> MoeDownFusedCases() {
  std::vector<MoeDownCase> cases;
  const int hidden_dims[] = {256, 512, 704, 1024, 2048};
  const int top_ks[] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (int h = 0; h < 5; ++h) {
    for (int t = 0; t < 8; ++t) {
      for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
        cases.push_back({(t + kind) % 2 == 0 ? 1 : 3, top_ks[t],
                         /*experts=*/12, /*model_dim=*/256, hidden_dims[h],
                         kind, (h + t + kind / 2) % 2 == 0 ? 1 : 0,
                         (h + t + kind) % 3});
      }
    }
  }
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    cases.push_back({1, 8, 16, 2048, 512, kind, 1, kind % 3});
  }
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    cases.push_back({1, 8, 16, 2816, 704, kind, 1, (kind + 1) % 3});
  }
  return cases;
}

// The experts of the cases' dims, built anew where the dims change, and the
// host's copy of their down projection.
struct MoeDownExperts {
  std::unique_ptr<DualExperts> experts;
  HostDownPieces down;
  int count = 0;
  int model_dim = 0;
  int hidden_dim = 0;

  void Take(const MoeDownCase& c, uint64_t seed) {
    if (experts != nullptr && count == c.experts && model_dim == c.model_dim &&
        hidden_dim == c.hidden_dim) {
      return;
    }
    count = c.experts;
    model_dim = c.model_dim;
    hidden_dim = c.hidden_dim;
    experts = std::make_unique<DualExperts>(count, model_dim, hidden_dim, seed);
    const DualExperts::Projection& p = experts->down;
    down = ReadDownPieces(p.int4.get(), p.int2.get(), p.fractions.get(),
                          p.maxima.get(), p.halves.get(),
                          static_cast<size_t>(model_dim) * count, hidden_dim);
  }
};

// The fused launch's output is the host's FP32 order rounded to BF16, and the
// launch without the decode optimizations (a kernel per pair and a combine)
// gives the same words.
void ExpectMoeDownFusedMatchesHostFp32(const std::vector<MoeDownCase>& cases) {
  const RestoreMoeHiddenKernels restore;
  MoeDownExperts experts;
  uint64_t seed = 41000;
  for (const MoeDownCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k
                 << " experts=" << c.experts << " model_dim=" << c.model_dim
                 << " hidden_dim=" << c.hidden_dim << " kind=" << c.kind
                 << " expert_major=" << c.expert_major);
    experts.Take(c, ++seed);
    const LiteRtNvidiaMoeShape shape = {c.rows,           c.top_k,
                                        c.experts,        c.model_dim,
                                        c.hidden_dim,     /*gate=*/1,
                                        /*unique_rows=*/0};
    const DualInputs inputs(shape, /*rot_d=*/16, ++seed);
    const LiteRtNvidiaMoeArena arena =
        experts.experts->Arena(c.kind, c.expert_major);
    LiteRtNvidiaSetMoeDecodeOptOverrideForTest(1);
    const DualResult on = inputs.Run(shape, arena, /*routing=*/0,
                                     /*renormalize=*/1, /*select_bf16_prob=*/0);
    const size_t pairs = static_cast<size_t>(c.rows) * c.top_k;
    const HostDownCodes codes = {arena.weight_bits, arena.centered,
                                 arena.compact_scales, arena.expert_major};
    const std::vector<float> want = HostFusedDown(
        shape, experts.down, codes,
        ValuesAt<float>(on.workspace, DecodeHiddenOffset(shape),
                        pairs * c.hidden_dim),
        inputs.indices, inputs.weights,
        ReadDevice<float>(inputs.d_expert_scale.get(), c.experts));
    ExpectOutputIsHostSums(on.output, want);
    LiteRtNvidiaSetMoeDecodeOptOverrideForTest(0);
    const DualResult off =
        inputs.Run(shape, arena, /*routing=*/0,
                   /*renormalize=*/1, /*select_bf16_prob=*/0);
    ExpectSameOutputBits(off.output, on.output);
  }
}

// A captured fused launch, replayed over inputs rewritten in place (the
// routing, by indices or by logits, and the activations), gives the bits of an
// eager launch over the same inputs: the outputs and every byte of the
// workspace.
void ExpectMoeDownFusedCapturedReplayBitExact(
    const std::vector<MoeDownCase>& cases) {
  const RestoreMoeHiddenKernels restore;
  LiteRtNvidiaSetMoeDecodeOptOverrideForTest(1);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  MoeDownExperts experts;
  uint64_t seed = 43000;
  int index = 0;
  for (const MoeDownCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k
                 << " experts=" << c.experts << " model_dim=" << c.model_dim
                 << " hidden_dim=" << c.hidden_dim << " kind=" << c.kind
                 << " expert_major=" << c.expert_major
                 << " routing=" << c.routing);
    experts.Take(c, ++seed);
    const int renormalize = index % 2;
    const int select_bf16_prob = (index / 2) % 2;
    ++index;
    const LiteRtNvidiaMoeShape shape = {c.rows,           c.top_k,
                                        c.experts,        c.model_dim,
                                        c.hidden_dim,     /*gate=*/1,
                                        /*unique_rows=*/0};
    DualInputs inputs(shape, /*rot_d=*/16, ++seed);
    const LiteRtNvidiaMoeArena arena =
        experts.experts->Arena(c.kind, c.expert_major);
    // The graph's own workspace and output; the eager launches take the
    // inputs'.
    auto graph_workspace =
        AllocateCuda(inputs.workspace_bytes + DualInputs::kGuard);
    auto graph_output = AllocateCuda(inputs.OutputBytes());
    ASSERT_TRUE(graph_workspace && graph_output);
    // A launch before the capture: the captured one finds what a first launch
    // asks the device for.
    inputs.Run(shape, arena, c.routing, renormalize, select_bf16_prob);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t launched =
        inputs.Launch(shape, arena, c.routing, renormalize, select_bf16_prob,
                      graph_workspace.get(), graph_output.get(), stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(launched, cudaSuccess);
    ASSERT_NE(graph, nullptr);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    std::vector<uint16_t> previous;
    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "replay=" << replay);
      // The second replay of a routing by indices changes the routing alone
      // (new experts and weights); logits may choose the experts they chose
      // before, so their replays change the activations too.
      inputs.Rewrite(++seed, /*activations=*/replay != 1 || c.routing != 0,
                     /*routing=*/true);
      const DualResult eager =
          inputs.Run(shape, arena, c.routing, renormalize, select_bf16_prob);
      DualResult replayed;
      inputs.Prepare(graph_workspace.get(), graph_output.get());
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      inputs.Read(graph_workspace.get(), graph_output.get(), &replayed);
      ExpectSameDualResult(replayed, eager);
      // The graph read what was rewritten.
      EXPECT_TRUE(replayed.output != previous);
      previous = replayed.output;
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(Int4BlockGemvTest, MoeDownFusedMatchesHostFp32BitForBit) {
  const std::vector<MoeDownCase> cases = MoeDownFusedCases();
  // What the cases cover.
  int covered_top_k[9] = {};
  int covered_blocks[65] = {};
  int covered_kind_rows[DualExperts::kKinds][2] = {};
  int covered_kind_order[DualExperts::kKinds][2] = {};
  for (const MoeDownCase& c : cases) {
    ASSERT_GE(c.top_k, 1);
    ASSERT_LE(c.top_k, 8);
    ASSERT_LE(c.hidden_dim, 2048);
    ++covered_top_k[c.top_k];
    ++covered_blocks[c.hidden_dim / 32];
    ++covered_kind_rows[c.kind][c.rows > 1 ? 1 : 0];
    ++covered_kind_order[c.kind][c.expert_major != 0 ? 1 : 0];
  }
  for (const int top_k : {1, 2, 3, 4, 5, 6, 7, 8}) {
    EXPECT_GT(covered_top_k[top_k], 0) << "top_k=" << top_k;
  }
  for (const int blocks : {8, 16, 22, 32, 64}) {
    EXPECT_GT(covered_blocks[blocks], 0) << "blocks=" << blocks;
  }
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    for (int i = 0; i < 2; ++i) {
      EXPECT_GT(covered_kind_rows[kind][i], 0) << "kind=" << kind;
      EXPECT_GT(covered_kind_order[kind][i], 0) << "kind=" << kind;
    }
  }
  ExpectMoeDownFusedMatchesHostFp32(cases);
}

TEST(Int4BlockGemvTest, MoeDownFusedCapturedReplayBitExact) {
  const std::vector<MoeDownCase> cases = MoeDownFusedCases();
  int covered_kind_routing[DualExperts::kKinds][3] = {};
  for (const MoeDownCase& c : cases) {
    ASSERT_GE(c.routing, 0);
    ASSERT_LT(c.routing, 3);
    ++covered_kind_routing[c.kind][c.routing];
  }
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    for (int routing = 0; routing < 3; ++routing) {
      EXPECT_GT(covered_kind_routing[kind][routing], 0)
          << "kind=" << kind << " routing=" << routing;
    }
  }
  ExpectMoeDownFusedCapturedReplayBitExact(cases);
}

// A layer block's launch leaves the fused down projection's sums in FP32 for
// its epilogue: they are the host's, bit for bit, over the routing and the
// hidden rows the launch left in its workspace. One row, and a verify step's
// rows as slot rows (which no launch groups by expert), hidden dims of 8, 16
// and 22 blocks, odd and even top_k, compact and FP16 scales, both row
// orders.
void ExpectMoeDownFusedBlockPartialMatchesHostFp32() {
  constexpr int kExperts = 16;
  constexpr int kModelDim = 256;
  constexpr int kDenseHidden = 64;
  constexpr float kRouterMul = 0.7f;
  constexpr float kEps = 1e-6f;
  const ScopedMoeDecodeOptOverride opt_guard(1);
  const ScopedBlockStreams streams;
  uint64_t seed = 45000;
  for (const int hidden_dim : {256, 512, 704}) {
    const BlockTestArena fixture(kExperts, kModelDim, hidden_dim, kDenseHidden,
                                 ++seed, /*with_halves=*/true);
    const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);
    const BlockTestArena::Projection& p = fixture.down;
    const HostDownPieces down = ReadDownPieces(
        p.int4.get(), /*int2=*/nullptr, p.fractions.get(), p.maxima.get(),
        p.halves.get(), static_cast<size_t>(kModelDim) * kExperts, hidden_dim);
    const std::vector<float> expert_scale =
        ReadDevice<float>(fixture.per_expert_scale.get(), kExperts);
    for (const int top_k : {1, 3, 4, 5, 8}) {
      for (const int compact_scales : {1, 0}) {
        for (const int expert_major : {1, 0}) {
          for (const int rows : {1, 3}) {
            SCOPED_TRACE(::testing::Message()
                         << "hidden_dim=" << hidden_dim << " top_k=" << top_k
                         << " compact=" << compact_scales << " expert_major="
                         << expert_major << " rows=" << rows);
            const LiteRtNvidiaMoeShape shape = {
                rows,       top_k,      kExperts,         kModelDim,
                hidden_dim, /*gate=*/1, /*unique_rows=*/0};
            const LiteRtNvidiaMoeArena arena = fixture.DeviceArena(
                expert_major, /*group_rows=*/0, compact_scales);
            const size_t ws_bytes =
                LiteRtNvidiaMoeBlockWorkspaceBytes(&shape, kDenseHidden, 1);
            ASSERT_GT(ws_bytes, 0u);
            auto d_ws = AllocateCuda(ws_bytes);
            auto d_out =
                AllocateCuda(static_cast<size_t>(rows) * kModelDim * 2);
            auto d_act =
                UploadVector(MakeBlockActivation(rows, kModelDim, ++seed));
            ASSERT_TRUE(d_ws && d_out && d_act);
            // No launch's bytes: what a launch did not write shows. The
            // launch's streams do not wait for the default stream, which the
            // uploads took.
            ASSERT_EQ(cudaMemsetAsync(d_ws.get(), 0xff, ws_bytes,
                                      streams.main_stream),
                      cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto* scale =
                static_cast<const float*>(fixture.per_expert_scale.get());
            const auto* router_norm =
                static_cast<const float*>(fixture.router_norm.get());
            const auto* expert_norm =
                static_cast<const float*>(fixture.expert_norm.get());
            ASSERT_EQ(rows > 1 ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                                     &shape, &arena, d_act.get(), scale,
                                     router_norm, kRouterMul, expert_norm, kEps,
                                     /*renormalize=*/1, &params, d_ws.get(),
                                     d_out.get(), streams.main_stream)
                               : LiteRtNvidiaLaunchMoeLayerBlock(
                                     &shape, &arena, d_act.get(), scale,
                                     router_norm, kRouterMul, expert_norm, kEps,
                                     /*renormalize=*/1, &params, d_ws.get(),
                                     d_out.get(), streams.main_stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(streams.main_stream), cudaSuccess);
            const std::vector<uint8_t> workspace =
                ReadDevice<uint8_t>(d_ws.get(), ws_bytes);
            // The routing the launch chose sits at the front of its
            // workspace.
            const size_t pairs = static_cast<size_t>(rows) * top_k;
            const std::vector<int32_t> indices =
                ValuesAt<int32_t>(workspace, 0, pairs);
            const std::vector<float> weights = ValuesAt<float>(
                workspace, RoundUpTo256(pairs * sizeof(int32_t)), pairs);
            for (const int32_t expert : indices) {
              ASSERT_GE(expert, 0);
              ASSERT_LT(expert, kExperts);
            }
            const HostDownCodes codes = {/*weight_bits=*/4, /*centered=*/0,
                                         compact_scales, expert_major};
            const std::vector<float> want = HostFusedDown(
                shape, down, codes,
                ValuesAt<float>(workspace, DecodeHiddenOffset(shape),
                                pairs * hidden_dim),
                indices, weights, expert_scale);
            ExpectSumsAreHostSums(
                ValuesAt<float>(workspace, DecodePartialOffset(shape),
                                static_cast<size_t>(rows) * kModelDim),
                want);
          }
        }
      }
    }
  }
}

TEST(Int4BlockGemvTest, MoeDownFusedBlockPartialMatchesHostFp32BitForBit) {
  ExpectMoeDownFusedBlockPartialMatchesHostFp32();
}

// A layer block over a stage of 16 hidden blocks, top_k 3 and 8, gives the
// device launch's bits (MoeBlockStagedSmallShapeWaves' launches at this
// shape): one row and three, a stage of the row's experts and one of every
// expert, the decode optimizations on (the fused down projection, a wave of
// rows at a time) and off.
void ExpectMoeDownFusedBlockStagedMatchesDevice() {
  constexpr int kExperts = 16;
  constexpr int kModelDim = 256;
  constexpr int kHiddenDim = 512;
  constexpr int kDenseHidden = 64;
  constexpr int kMaxRows = 3;
  constexpr float kRouterMul = 0.7f;
  constexpr float kEps = 1e-6f;

  const BlockTestArena fixture(kExperts, kModelDim, kHiddenDim, kDenseHidden,
                               9301, /*with_halves=*/true);
  const ScopedBlockStreams streams;
  const LiteRtNvidiaMoeBlockParams params = fixture.Params(streams);
  const auto* scale = static_cast<const float*>(fixture.per_expert_scale.get());
  const auto* router_norm =
      static_cast<const float*>(fixture.router_norm.get());
  const auto* expert_norm =
      static_cast<const float*>(fixture.expert_norm.get());

  const LiteRtNvidiaMoeShape max_shape = {
      kMaxRows, /*top_k=*/8, kExperts, kModelDim, kHiddenDim, 1, 0};
  const LiteRtNvidiaMoeArena sample_halves =
      fixture.DeviceArena(1, 0, /*compact_scales=*/0);
  const LiteRtNvidiaMoeArena sample_compact =
      fixture.DeviceArena(1, 1, /*compact_scales=*/1);
  const size_t max_stage_bytes = std::max(
      LiteRtNvidiaMoeStageBytes(&max_shape, &sample_halves, kExperts),
      LiteRtNvidiaMoeStageBytes(&max_shape, &sample_compact, kExperts));
  ASSERT_GT(max_stage_bytes, 0u);
  ReusableStage stage(max_stage_bytes);
  ASSERT_TRUE(stage.buffer);

  auto d_ws = AllocateCuda(
      LiteRtNvidiaMoeBlockWorkspaceBytes(&max_shape, kDenseHidden, 1));
  auto d_out = AllocateCuda(static_cast<size_t>(kMaxRows) * kModelDim * 2);
  ASSERT_TRUE(d_ws && d_out);

  CudaAllocation d_acts[3];
  for (int a = 0; a < 3; ++a) {
    d_acts[a] =
        UploadVector(MakeBlockActivation(kMaxRows, kModelDim, 9400 + a));
    ASSERT_TRUE(d_acts[a]);
  }
  // The launches' streams do not wait for the default stream, which the
  // uploads took.
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  int covered_waves = 0;
  int covered_one_wave = 0;
  for (const int rows : {1, 3}) {
    for (const int top_k : {3, 8}) {
      const LiteRtNvidiaMoeShape shape = {
          rows, top_k, kExperts, kModelDim, kHiddenDim, 1, 0};
      const size_t out_bytes =
          static_cast<size_t>(rows) * kModelDim * sizeof(uint16_t);
      for (const int decode_opt : {0, 1}) {
        const ScopedMoeDecodeOptOverride opt_guard(decode_opt);
        for (const int compact_scales : {1, 0}) {
          for (const int expert_major : {1, 0}) {
            for (const int group_rows : {1, 0}) {
              if (compact_scales == 0 && group_rows == 1) continue;
              for (const int slot_rows : {0, 1}) {
                if (slot_rows == 1 && group_rows == 0) continue;
                const LiteRtNvidiaMoeArena device_arena = fixture.DeviceArena(
                    expert_major, group_rows, compact_scales);
                const LiteRtNvidiaMoeArena host_arena =
                    fixture.Remap(device_arena);
                std::vector<uint16_t> want[3];
                for (int a = 0; a < 3; ++a) {
                  ASSERT_EQ(cudaMemsetAsync(d_out.get(), 0, out_bytes,
                                            streams.main_stream),
                            cudaSuccess);
                  ASSERT_EQ(
                      slot_rows != 0
                          ? LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
                                &shape, &device_arena, d_acts[a].get(), scale,
                                router_norm, kRouterMul, expert_norm, kEps,
                                /*renormalize=*/1, &params, d_ws.get(),
                                d_out.get(), streams.main_stream)
                          : LiteRtNvidiaLaunchMoeLayerBlock(
                                &shape, &device_arena, d_acts[a].get(), scale,
                                router_norm, kRouterMul, expert_norm, kEps,
                                /*renormalize=*/1, &params, d_ws.get(),
                                d_out.get(), streams.main_stream),
                      cudaSuccess);
                  ASSERT_EQ(cudaStreamSynchronize(streams.main_stream),
                            cudaSuccess);
                  want[a] = ReadDevice<uint16_t>(
                      d_out.get(), static_cast<size_t>(rows) * kModelDim);
                }
                ASSERT_NE(want[0], want[1]);
                ASSERT_NE(want[1], want[2]);
                for (const int32_t slots : {top_k, kExperts}) {
                  const int32_t waves = LiteRtNvidiaMoeBlockStageWaves(
                      &shape, &host_arena, slots, slot_rows);
                  ASSERT_GT(waves, 0);
                  if (waves > 1) {
                    ++covered_waves;
                  } else {
                    ++covered_one_wave;
                  }
                  const size_t stage_bytes =
                      LiteRtNvidiaMoeStageBytes(&shape, &host_arena, slots);
                  for (const int32_t sticky : {1, 0}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "rows=" << rows << " top_k=" << top_k
                                 << " decode_opt=" << decode_opt
                                 << " compact=" << compact_scales
                                 << " expert_major=" << expert_major
                                 << " group_rows=" << group_rows
                                 << " slot_rows=" << slot_rows
                                 << " slots=" << slots << " sticky=" << sticky);
                    stage.Reset(stage_bytes, slots, sticky);
                    // The stage is clear before a launch's stream reads it.
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    ASSERT_TRUE(LiteRtNvidiaMoeBlockStagedSupports(
                        &shape, &host_arena, &stage.stage));
                    for (int a = 0; a < 3; ++a) {
                      ASSERT_EQ(cudaMemsetAsync(d_out.get(), 0, out_bytes,
                                                streams.main_stream),
                                cudaSuccess);
                      ASSERT_EQ(
                          LiteRtNvidiaLaunchMoeLayerBlockStaged(
                              &shape, &host_arena, &stage.stage,
                              d_acts[a].get(), scale, router_norm, kRouterMul,
                              expert_norm, kEps,
                              /*renormalize=*/1, &params, slot_rows, d_ws.get(),
                              d_out.get(), streams.main_stream),
                          cudaSuccess);
                      ASSERT_EQ(cudaStreamSynchronize(streams.main_stream),
                                cudaSuccess);
                      const std::vector<uint16_t> got = ReadDevice<uint16_t>(
                          d_out.get(), static_cast<size_t>(rows) * kModelDim);
                      ASSERT_EQ(
                          std::memcmp(got.data(), want[a].data(), out_bytes), 0)
                          << "launch=" << a;
                      stage.ExpectGuard();
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  EXPECT_GT(covered_waves, 0);
  EXPECT_GT(covered_one_wave, 0);
}

TEST(Int4BlockGemvTest, MoeDownFusedBlockStagedMatchesDevice) {
  ExpectMoeDownFusedBlockStagedMatchesDevice();
}

// --- The kernel a shape's fused down projection takes -----------------------

// The launch of the fused down projection of a decode row: a block of
// `threads` per `tile_rows` output channels.
struct MoeDownLaunch {
  int tile_rows;
  int threads;
};

// The launch of a shape, as the launches decide it: up to 16 input blocks,
// two slots a warp and 4 output channels a block (MoeDownFusedSlotsKernel);
// above, a slot a warp and 8 output channels a block (MoeDownFusedKernel).
MoeDownLaunch MoeDownLaunchOf(int top_k, int hidden_dim) {
  if (hidden_dim / 32 <= 16) return {4, (top_k + 1) / 2 * 32};
  return {8, top_k * 32};
}

// --- What the fused decode down projection costs -----------------------------

// The value at fraction `q` of the sorted values (linear between two).
double Quantile(std::vector<double> values, double q) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double at = q * static_cast<double>(values.size() - 1);
  const size_t low = static_cast<size_t>(at);
  const size_t high = std::min(low + 1, values.size() - 1);
  return values[low] +
         (values[high] - values[low]) * (at - static_cast<double>(low));
}

// The interquartile range of the values as a percentage of their median.
double IqrPercent(const std::vector<double>& values) {
  const double median = Quantile(values, 0.5);
  if (median <= 0.0) return 0.0;
  return 100.0 * (Quantile(values, 0.75) - Quantile(values, 0.25)) / median;
}

// The kernel node of a captured launch that no node waits for (the launch's
// last kernel), or null unless there is exactly one.
cudaGraphNode_t CapturedSinkKernel(cudaGraph_t graph) {
  size_t count = 0;
  if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess || count == 0) {
    return nullptr;
  }
  std::vector<cudaGraphNode_t> nodes(count);
  if (cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) {
    return nullptr;
  }
  cudaGraphNode_t sink = nullptr;
  for (size_t i = 0; i < count; ++i) {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess) return nullptr;
    if (type != cudaGraphNodeTypeKernel) continue;
    size_t dependents = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t status =
        cudaGraphNodeGetDependentNodes(nodes[i], nullptr, nullptr, &dependents);
#else
    const cudaError_t status =
        cudaGraphNodeGetDependentNodes(nodes[i], nullptr, &dependents);
#endif
    if (status != cudaSuccess) return nullptr;
    if (dependents != 0) continue;
    if (sink != nullptr) return nullptr;
    sink = nodes[i];
  }
  return sink;
}

// A decode step's shape of experts whose down projection is far larger than
// the L2, so that launches over routes that share no expert read it cold.
struct MoeDownBenchCase {
  const char* name;
  int hidden_dim;
  int model_dim;
  int experts;
  int weight_bits;  // 4, or 2 (compact scales)
  int compact_scales;
};

// What the timed launches share: their stream, the events around them and a
// buffer larger than the L2 to flush it with.
struct MoeDownBenchClock {
  static constexpr int kColdLaunches = 128;
  static constexpr size_t kFlushBytes = size_t{256} * 1024 * 1024;
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaEvent_t cold_starts[kColdLaunches] = {};
  cudaEvent_t cold_stops[kColdLaunches] = {};
  CudaAllocation flush;

  MoeDownBenchClock() {
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    EXPECT_EQ(cudaEventCreate(&start), cudaSuccess);
    EXPECT_EQ(cudaEventCreate(&stop), cudaSuccess);
    for (int i = 0; i < kColdLaunches; ++i) {
      EXPECT_EQ(cudaEventCreate(&cold_starts[i]), cudaSuccess);
      EXPECT_EQ(cudaEventCreate(&cold_stops[i]), cudaSuccess);
    }
    flush = AllocateCuda(kFlushBytes);
    if (flush) {
      EXPECT_EQ(cudaMemsetAsync(flush.get(), 0, kFlushBytes, stream),
                cudaSuccess);
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
  }
  ~MoeDownBenchClock() {
    for (int i = 0; i < kColdLaunches; ++i) {
      if (cold_stops[i] != nullptr) cudaEventDestroy(cold_stops[i]);
      if (cold_starts[i] != nullptr) cudaEventDestroy(cold_starts[i]);
    }
    if (stop != nullptr) cudaEventDestroy(stop);
    if (start != nullptr) cudaEventDestroy(start);
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
  MoeDownBenchClock(const MoeDownBenchClock&) = delete;
  MoeDownBenchClock& operator=(const MoeDownBenchClock&) = delete;

  // The microseconds between two events of the stream that have both run.
  double Microseconds(cudaEvent_t from, cudaEvent_t to) const {
    float ms = 0.0f;
    EXPECT_EQ(cudaEventElapsedTime(&ms, from, to), cudaSuccess);
    return static_cast<double>(ms) * 1000.0;
  }
};

// The down projection's kernel alone, taken out of captured decode launches:
// graphs of one node over routes 0, 2, ..., 14 (the cold launches take them
// in turn, so that no one graph's own state decides an entry's time), and a
// chain of nodes over every route, each after the one before it.
struct MoeDownBenchGraphs {
  static constexpr int kSingles = 8;
  cudaGraph_t single[kSingles] = {};
  cudaGraph_t chain = nullptr;
  cudaGraphExec_t exec_single[kSingles] = {};
  cudaGraphExec_t exec_chain = nullptr;
  cudaKernelNodeParams node = {};  // the first route's grid and block
  // The node alone gives the launch's output: otherwise whole launches are
  // timed in its place.
  bool standalone = false;
  // The blocks of the node a multiprocessor holds at once.
  int occupancy = 0;

  MoeDownBenchGraphs() = default;
  ~MoeDownBenchGraphs() {
    if (exec_chain != nullptr) cudaGraphExecDestroy(exec_chain);
    if (chain != nullptr) cudaGraphDestroy(chain);
    for (int i = 0; i < kSingles; ++i) {
      if (exec_single[i] != nullptr) cudaGraphExecDestroy(exec_single[i]);
      if (single[i] != nullptr) cudaGraphDestroy(single[i]);
    }
  }
  MoeDownBenchGraphs(const MoeDownBenchGraphs&) = delete;
  MoeDownBenchGraphs& operator=(const MoeDownBenchGraphs&) = delete;
};

// The timings of an entry over the rounds, in microseconds a launch.
struct MoeDownBenchSamples {
  std::vector<double> cold;      // one down launch, its experts out of the L2
  std::vector<double> graph;     // a replayed chain of down launches
  std::vector<double> hot;       // one down launch again and again
  std::vector<double> full_hot;  // the whole decode launch again and again
};

// Times the down projection of one decode row of 8 experts once per entry of
// `names`, each entry with graphs of its own, the entries in alternating
// order round by round, and prints a line per entry and one per entry against
// the first: the entries are the same kernel, so those ratios are what the
// timing cannot tell apart.
void TimeMoeDownFusedCase(const MoeDownBenchCase& c,
                          const std::vector<const char*>& names,
                          const MoeDownBenchClock& clock) {
  constexpr int kTopK = 8;
  constexpr int kRounds = 9;
  constexpr int kHotLaunches = 2048;
  constexpr int kFullLaunches = 512;
  const int routes = c.experts / kTopK;
  const int chain_replays = std::max(4, kHotLaunches / routes);
  const LiteRtNvidiaMoeShape shape = {/*rows=*/1,   kTopK,
                                      c.experts,    c.model_dim,
                                      c.hidden_dim, /*gate=*/1};
  ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));
  ASSERT_GE(routes, 2 * MoeDownBenchGraphs::kSingles);
  ASSERT_TRUE(clock.flush);
  ASSERT_FALSE(names.empty());
  const bool int2 = c.weight_bits == 2;
  const size_t code_bytes = int2 ? 4 : 2;  // columns a byte
  const size_t gate_rows = static_cast<size_t>(c.hidden_dim) * c.experts;
  const size_t down_rows = static_cast<size_t>(c.model_dim) * c.experts;
  const size_t gate_blocks = static_cast<size_t>(c.model_dim) / 32;
  const size_t down_blocks = static_cast<size_t>(c.hidden_dim) / 32;
  // What a launch reads of the down projection: 8 experts' codes and scales.
  const size_t launch_bytes =
      static_cast<size_t>(kTopK) * c.model_dim *
      (c.hidden_dim / code_bytes +
       (c.compact_scales != 0 ? down_blocks + 2 : down_blocks * 2));

  const auto filled = [](size_t bytes, int value) {
    auto device = AllocateCuda(bytes);
    if (device) {
      EXPECT_EQ(cudaMemset(device.get(), value, bytes), cudaSuccess);
    }
    return device;
  };
  const auto halves = [](size_t count, float value) {
    return UploadVector(std::vector<uint16_t>(count, FloatToHalfBits(value)));
  };
  // The gate and up projections share their bytes; INT2 crumbs of every
  // value.
  const int code = int2 ? 0x1b : 0x5a;
  const CudaAllocation d_gate =
      filled(gate_rows * c.model_dim / code_bytes, code);
  const CudaAllocation d_down =
      filled(down_rows * c.hidden_dim / code_bytes, code);
  const CudaAllocation d_gate_scales =
      c.compact_scales != 0 ? filled(gate_rows * gate_blocks, 200)
                            : halves(gate_rows * gate_blocks, 0.01f);
  const CudaAllocation d_down_scales =
      c.compact_scales != 0 ? filled(down_rows * down_blocks, 200)
                            : halves(down_rows * down_blocks, 0.01f);
  CudaAllocation d_gate_max;
  CudaAllocation d_down_max;
  if (c.compact_scales != 0) {
    d_gate_max = halves(gate_rows, 0.01f);
    d_down_max = halves(down_rows, 0.01f);
  }
  // Route r takes experts r, r + routes, ...: the routes share no expert and
  // between them take every one.
  std::vector<int32_t> indices(static_cast<size_t>(routes) * kTopK);
  for (int r = 0; r < routes; ++r) {
    for (int j = 0; j < kTopK; ++j) {
      indices[static_cast<size_t>(r) * kTopK + j] = r + j * routes;
    }
  }
  const CudaAllocation d_indices = UploadVector(indices);
  const CudaAllocation d_weights =
      UploadVector(std::vector<float>(kTopK, 0.125f));
  const CudaAllocation d_expert_scale =
      UploadVector(std::vector<float>(c.experts, 1.0f));
  const CudaAllocation d_activation =
      UploadVector(std::vector<uint16_t>(c.model_dim, FloatToBf16Bits(0.25f)));
  const size_t workspace_bytes = LiteRtNvidiaMoeWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  const CudaAllocation d_workspace = AllocateCuda(workspace_bytes);
  const size_t output_bytes =
      static_cast<size_t>(c.model_dim) * sizeof(uint16_t);
  const CudaAllocation d_output = AllocateCuda(output_bytes);
  ASSERT_TRUE(d_gate && d_down && d_gate_scales && d_down_scales && d_indices &&
              d_weights && d_expert_scale && d_activation && d_workspace &&
              d_output);
  if (c.compact_scales != 0) {
    ASSERT_TRUE(d_gate_max && d_down_max);
  }
  // The fills and uploads took the default stream, which the launches' stream
  // does not wait for.
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  LiteRtNvidiaMoeArena arena = {};
  arena.gate = static_cast<const uint8_t*>(d_gate.get());
  arena.up = static_cast<const uint8_t*>(d_gate.get());
  arena.down = static_cast<const uint8_t*>(d_down.get());
  arena.gate_scales = d_gate_scales.get();
  arena.up_scales = d_gate_scales.get();
  arena.down_scales = d_down_scales.get();
  arena.gate_scale_max = d_gate_max.get();
  arena.up_scale_max = d_gate_max.get();
  arena.down_scale_max = d_down_max.get();
  arena.compact_scales = c.compact_scales;
  arena.expert_major = 1;
  arena.weight_bits = c.weight_bits;

  const cudaStream_t stream = clock.stream;
  // The whole decode launch of a route: the hidden rows, then the down
  // projection into the output.
  const auto launch_full = [&](int route) {
    return LiteRtNvidiaLaunchMoeInt4Block(
        &shape, &arena, d_activation.get(),
        static_cast<const int32_t*>(d_indices.get()) +
            static_cast<size_t>(route) * kTopK,
        static_cast<const float*>(d_weights.get()),
        static_cast<const float*>(d_expert_scale.get()), d_workspace.get(),
        d_output.get(), stream);
  };

  // The entries' graphs: the down kernel's node of every route's launch.
  const MoeDownLaunch said = MoeDownLaunchOf(kTopK, c.hidden_dim);
  std::vector<std::unique_ptr<MoeDownBenchGraphs>> graphs;
  for (const char* name : names) {
    graphs.push_back(std::make_unique<MoeDownBenchGraphs>());
    MoeDownBenchGraphs& g = *graphs.back();
    bool built = cudaGraphCreate(&g.chain, 0) == cudaSuccess;
    for (int i = 0; i < MoeDownBenchGraphs::kSingles; ++i) {
      built = built && cudaGraphCreate(&g.single[i], 0) == cudaSuccess;
    }
    cudaGraphNode_t previous = nullptr;
    for (int r = 0; built && r < routes; ++r) {
      cudaGraph_t captured = nullptr;
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      const cudaError_t launched = launch_full(r);
      ASSERT_EQ(cudaStreamEndCapture(stream, &captured), cudaSuccess);
      ASSERT_EQ(launched, cudaSuccess);
      ASSERT_NE(captured, nullptr);
      // The nodes copy the kernel's arguments, which the captured graph
      // holds until then.
      const cudaGraphNode_t sink = CapturedSinkKernel(captured);
      cudaKernelNodeParams node = {};
      cudaGraphNode_t added = nullptr;
      built = sink != nullptr &&
              cudaGraphKernelNodeGetParams(sink, &node) == cudaSuccess &&
              cudaGraphAddKernelNode(
                  &added, g.chain, previous == nullptr ? nullptr : &previous,
                  previous == nullptr ? 0 : 1, &node) == cudaSuccess;
      previous = added;
      if (built && r == 0) {
        // The first route's launch, without its arguments.
        g.node = node;
        g.node.kernelParams = nullptr;
        g.node.extra = nullptr;
      }
      if (built && r % 2 == 0 && r < 2 * MoeDownBenchGraphs::kSingles) {
        built = cudaGraphAddKernelNode(&added, g.single[r / 2], nullptr, 0,
                                       &node) == cudaSuccess;
      }
      EXPECT_EQ(cudaGraphDestroy(captured), cudaSuccess);
    }
    built =
        built && cudaGraphInstantiate(&g.exec_chain, g.chain, 0) == cudaSuccess;
    for (int i = 0; i < MoeDownBenchGraphs::kSingles; ++i) {
      built = built && cudaGraphInstantiate(&g.exec_single[i], g.single[i],
                                            0) == cudaSuccess;
    }
    if (built) {
      EXPECT_EQ(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &g.occupancy, g.node.func,
                    static_cast<int>(g.node.blockDim.x), g.node.sharedMemBytes),
                cudaSuccess);
    }
    // The node alone, over the hidden rows a launch left, gives the launch's
    // output, and is the launch of the shape.
    ASSERT_EQ(launch_full(0), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const std::vector<uint16_t> want =
        ReadDevice<uint16_t>(d_output.get(), c.model_dim);
    if (built) {
      ASSERT_EQ(cudaMemsetAsync(d_output.get(), 0xff, output_bytes, stream),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(g.exec_single[0], stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const std::vector<uint16_t> got =
          ReadDevice<uint16_t>(d_output.get(), c.model_dim);
      size_t unwritten = 0;
      size_t nonzero = 0;
      for (const uint16_t word : got) {
        unwritten += std::isfinite(Bf16BitsToFloat(word)) ? 0 : 1;
        nonzero += (word & 0x7fffu) != 0 ? 1 : 0;
      }
      const bool as_said =
          g.node.gridDim.x ==
              static_cast<unsigned int>((c.model_dim + said.tile_rows - 1) /
                                        said.tile_rows) &&
          g.node.gridDim.y == 1 && g.node.gridDim.z == 1 &&
          g.node.blockDim.x == static_cast<unsigned int>(said.threads) &&
          g.node.blockDim.y == 1 && g.node.blockDim.z == 1;
      g.standalone = unwritten == 0 && nonzero > 0 && got == want && as_said;
    }
    if (!g.standalone) {
      ADD_FAILURE() << c.name << " " << name
                    << ": the down kernel's node alone is not the launch's "
                       "down projection; whole launches are timed instead";
    }
  }

  // One down launch of route 2 * single, and one of every route in turn.
  const auto launch_down = [&](const MoeDownBenchGraphs& g, int single) {
    return g.standalone ? cudaGraphLaunch(g.exec_single[single], stream)
                        : launch_full(2 * single);
  };
  const auto launch_chain = [&](const MoeDownBenchGraphs& g) {
    if (g.standalone) return cudaGraphLaunch(g.exec_chain, stream);
    for (int r = 0; r < routes; ++r) {
      const cudaError_t status = launch_full(r);
      if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
  };

  // Half a second of launches so the clocks are up.
  {
    const auto begin = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - begin <
           std::chrono::milliseconds(500)) {
      for (int i = 0; i < 4; ++i) {
        ASSERT_EQ(launch_chain(*graphs[0]), cudaSuccess);
      }
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
  }

  std::vector<MoeDownBenchSamples> samples(names.size());
  const auto measure = [&](const MoeDownBenchGraphs& g,
                           MoeDownBenchSamples* s) {
    // Cold: the L2 flushed, then a decode launch of the route after the timed
    // one, which brings back what a decode step has in the L2 (the hidden
    // rows, the routing) and none of the timed route's experts.
    for (int i = 0; i < MoeDownBenchClock::kColdLaunches; ++i) {
      const int single = i % MoeDownBenchGraphs::kSingles;
      ASSERT_EQ(LiteRtNvidiaLaunchL2Flush(
                    clock.flush.get(), MoeDownBenchClock::kFlushBytes, stream),
                cudaSuccess);
      ASSERT_EQ(launch_full(2 * single + 1), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(clock.cold_starts[i], stream), cudaSuccess);
      ASSERT_EQ(launch_down(g, single), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(clock.cold_stops[i], stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
    double cold = 0.0;
    for (int i = 0; i < MoeDownBenchClock::kColdLaunches; ++i) {
      cold += clock.Microseconds(clock.cold_starts[i], clock.cold_stops[i]);
    }
    s->cold.push_back(cold / MoeDownBenchClock::kColdLaunches);
    // A graph's replays: the routes in turn, back to back, each reading
    // experts that the launches since its last turn pushed out of the L2.
    ASSERT_EQ(launch_chain(g), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(clock.start, stream), cudaSuccess);
    for (int i = 0; i < chain_replays; ++i) {
      ASSERT_EQ(launch_chain(g), cudaSuccess);
    }
    ASSERT_EQ(cudaEventRecord(clock.stop, stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(clock.stop), cudaSuccess);
    s->graph.push_back(clock.Microseconds(clock.start, clock.stop) /
                       (static_cast<double>(chain_replays) * routes));
    // Hot: the first route's experts stay in the L2.
    for (int i = 0; i < 16; ++i) ASSERT_EQ(launch_down(g, 0), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(clock.start, stream), cudaSuccess);
    for (int i = 0; i < kHotLaunches; ++i) {
      ASSERT_EQ(launch_down(g, 0), cudaSuccess);
    }
    ASSERT_EQ(cudaEventRecord(clock.stop, stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(clock.stop), cudaSuccess);
    s->hot.push_back(clock.Microseconds(clock.start, clock.stop) /
                     kHotLaunches);
    // The whole decode launch, hot.
    for (int i = 0; i < 16; ++i) ASSERT_EQ(launch_full(0), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(clock.start, stream), cudaSuccess);
    for (int i = 0; i < kFullLaunches; ++i) {
      ASSERT_EQ(launch_full(0), cudaSuccess);
    }
    ASSERT_EQ(cudaEventRecord(clock.stop, stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(clock.stop), cudaSuccess);
    s->full_hot.push_back(clock.Microseconds(clock.start, clock.stop) /
                          kFullLaunches);
  };
  for (int round = 0; round < kRounds; ++round) {
    for (size_t i = 0; i < names.size(); ++i) {
      const size_t v = round % 2 == 0 ? i : names.size() - 1 - i;
      measure(*graphs[v], &samples[v]);
      if (::testing::Test::HasFatalFailure()) return;
    }
  }

  const auto gbps = [launch_bytes](double us) {
    return us > 0.0 ? static_cast<double>(launch_bytes) / (us * 1e-6) / 1e9
                    : 0.0;
  };
  for (size_t v = 0; v < names.size(); ++v) {
    const MoeDownBenchGraphs& g = *graphs[v];
    const MoeDownBenchSamples& s = samples[v];
    const double cold = Quantile(s.cold, 0.5);
    const double graph = Quantile(s.graph, 0.5);
    const double hot = Quantile(s.hot, 0.5);
    std::printf(
        "MOE_DOWN_BENCH case=%s variant=%s grid=%ux%u block=%u smem=%u occ=%d "
        "bytes=%zu selfcheck=%s cold_us=%.2f cold_gbps=%.1f cold_iqr=%.1f%% "
        "graph_us=%.2f graph_gbps=%.1f graph_iqr=%.1f%% hot_us=%.2f "
        "hot_gbps=%.1f hot_iqr=%.1f%% full_hot_us=%.2f\n",
        c.name, names[v], g.node.gridDim.x, g.node.gridDim.y, g.node.blockDim.x,
        g.node.sharedMemBytes, g.occupancy, launch_bytes,
        g.standalone ? "OK" : "FAILED", cold, gbps(cold), IqrPercent(s.cold),
        graph, gbps(graph), IqrPercent(s.graph), hot, gbps(hot),
        IqrPercent(s.hot), Quantile(s.full_hot, 0.5));
  }
  // An entry against the first, round by round: above 1, the entry is the
  // faster.
  const auto ratio = [](const std::vector<double>& first,
                        const std::vector<double>& entry) {
    std::vector<double> ratios;
    for (size_t i = 0; i < first.size() && i < entry.size(); ++i) {
      ratios.push_back(entry[i] > 0.0 ? first[i] / entry[i] : 0.0);
    }
    return Quantile(ratios, 0.5);
  };
  for (size_t v = 1; v < names.size(); ++v) {
    std::printf(
        "MOE_DOWN_PAIR  case=%s variant=%s vs=%s cold_x=%.4f graph_x=%.4f "
        "hot_x=%.4f\n",
        c.name, names[v], names[0], ratio(samples[0].cold, samples[v].cold),
        ratio(samples[0].graph, samples[v].graph),
        ratio(samples[0].hot, samples[v].hot));
  }
  std::fflush(stdout);
}

// Times the fused down projection alone (not a correctness test):
// INT4_BLOCK_GEMV_TIMING=1 prints, per shape, the microseconds and GB/s of a
// launch whose experts are out of the L2, of the launches of a replayed graph
// and of a launch whose experts stay in the L2, as medians over the rounds
// with their spread, and the blocks of the kernel a multiprocessor holds.
// Every shape is timed twice over: the two entries' ratio is what the timing
// cannot tell apart.
TEST(Int4BlockGemvTest, TimesMoeDownFused) {
  if (std::getenv("INT4_BLOCK_GEMV_TIMING") == nullptr) {
    GTEST_SKIP() << "Set INT4_BLOCK_GEMV_TIMING=1.";
  }
  const RestoreMoeHiddenKernels restore;
  LiteRtNvidiaSetMoeDecodeOptOverrideForTest(1);
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  cudaDeviceProp properties = {};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
  std::printf("MOE_DOWN_DEVICE name=\"%s\" multiprocessors=%d l2_bytes=%d\n",
              properties.name, properties.multiProcessorCount,
              properties.l2CacheSize);
  // Down projections of 254 to 268 MB.
  const MoeDownBenchCase cases[] = {
      {"K512_N2048_int4_cs0", 512, 2048, 512, 4, 0},
      {"K512_N2048_int4_cs1", 512, 2048, 512, 4, 1},
      {"K512_N2048_int2", 512, 2048, 1024, 2, 1},
      {"K704_N2816_int4_cs0", 704, 2816, 256, 4, 0},
      {"K704_N2816_int4_cs1", 704, 2816, 256, 4, 1},
  };
  const std::vector<const char*> names = {"fused", "fused_ctl"};
  const MoeDownBenchClock clock;
  for (const MoeDownBenchCase& c : cases) {
    TimeMoeDownFusedCase(c, names, clock);
    if (HasFatalFailure()) break;
  }
}

// --- The kernels the fused down projection launches --------------------------

// A decode launch of every case ends in the launch of its shape, by the last
// kernel's grid (one layer) and block, and the cases take the kernels the
// launches hold for them, by the kernels' functions: for every kind of
// experts one kernel up to 16 input blocks and another above. Bits cannot
// tell these apart: both give the host's sums.
TEST(Int4BlockGemvTest, MoeDownFusedLaunchesTheKernelOfItsShape) {
  const RestoreMoeHiddenKernels restore;
  LiteRtNvidiaSetMoeDecodeOptOverrideForTest(1);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  // The function of the last kernel per kind of experts and input blocks.
  const void* kernels[DualExperts::kKinds][65] = {};
  MoeDownExperts experts;
  uint64_t seed = 46000;
  for (const MoeDownCase& c : MoeDownFusedCases()) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " top_k=" << c.top_k
                 << " model_dim=" << c.model_dim
                 << " hidden_dim=" << c.hidden_dim << " kind=" << c.kind);
    ASSERT_LE(c.hidden_dim, 2048);
    experts.Take(c, ++seed);
    const LiteRtNvidiaMoeShape shape = {c.rows,           c.top_k,
                                        c.experts,        c.model_dim,
                                        c.hidden_dim,     /*gate=*/1,
                                        /*unique_rows=*/0};
    const DualInputs inputs(shape, /*rot_d=*/16, ++seed);
    const LiteRtNvidiaMoeArena arena =
        experts.experts->Arena(c.kind, c.expert_major);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t launched = inputs.Launch(
        shape, arena, /*routing=*/0, /*renormalize=*/1, /*select_bf16_prob=*/0,
        inputs.d_workspace.get(), inputs.d_output.get(), stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(launched, cudaSuccess);
    ASSERT_NE(graph, nullptr);
    // The down projection is the launch's last kernel.
    const cudaGraphNode_t sink = CapturedSinkKernel(graph);
    ASSERT_NE(sink, nullptr);
    cudaKernelNodeParams node = {};
    ASSERT_EQ(cudaGraphKernelNodeGetParams(sink, &node), cudaSuccess);
    const MoeDownLaunch said = MoeDownLaunchOf(c.top_k, c.hidden_dim);
    EXPECT_EQ(node.blockDim.x, static_cast<unsigned int>(said.threads));
    EXPECT_EQ(node.gridDim.x,
              static_cast<unsigned int>((c.model_dim + said.tile_rows - 1) /
                                        said.tile_rows));
    EXPECT_EQ(node.gridDim.y, static_cast<unsigned int>(c.rows));
    EXPECT_EQ(node.gridDim.z, 1u);
    // One kernel per kind and hidden dim, whatever the rows and top_k.
    const void*& kernel = kernels[c.kind][c.hidden_dim / 32];
    if (kernel == nullptr) kernel = node.func;
    EXPECT_EQ(node.func, kernel);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  for (int kind = 0; kind < DualExperts::kKinds; ++kind) {
    SCOPED_TRACE(::testing::Message() << "kind=" << kind);
    const void* const* of_blocks = kernels[kind];
    for (const int blocks : {8, 16, 22, 32, 64}) {
      ASSERT_NE(of_blocks[blocks], nullptr) << "blocks=" << blocks;
    }
    EXPECT_EQ(of_blocks[8], of_blocks[16]);
    EXPECT_NE(of_blocks[16], of_blocks[22]);
    EXPECT_EQ(of_blocks[22], of_blocks[32]);
    EXPECT_EQ(of_blocks[32], of_blocks[64]);
  }
}

// --- Scale blocks of a multiple of 32 input dims and FP32 zero points --------
//
// LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed against the host's
//   y[n] = sum_k scales[n][k / block] * (q[n][k] - zero_points[n][k / block])
//          * x[k]
// summed in double.
//
// The tolerance has no empirical part. The kernel adds FP32 products with one
// rounding each (fmaf), a thread at most 32 * ceil(K / 4096) of them in a
// chain (it owns every 128th block of 32 input dims at most), and the warp
// and block reductions add at most 9 more rounded additions (a block of
// sixteen warps adds 21 to a chain a quarter as long); the dequantized
// weight (q - z) * s carries two roundings and a fused norm's scaled
// activation one. Every rounding is at most 2^-24 of a partial sum, which the
// sum of the products' magnitudes bounds, so the FP32 result lies within
//   error = 1.01 * (32 * ceil(K / 4096) + 13) * 2^-24 * sum_k |s (q - z) x|
// of the reference, and the BF16 output is the rounding of such a value: it
// lies between the BF16 roundings of reference - error and reference +
// error. For the 6144 input dims of the shapes below that is ~4.6e-6 of the
// sum of the magnitudes, a few parts in 10^4 of a typical output and a
// fraction of BF16's own rounding step. The fused norm's row factor and the
// gate widen the interval by the bounds WideOutputBounds states.

constexpr double kFp32Unit = 1.0 / 16777216.0;  // 2^-24

// FP32 `value` rounded to FP16 and back: 0, or a value of FP16's normal range.
float RoundToHalf(float value) {
  return value == 0.0f ? 0.0f : HalfBitsToFloat(FloatToHalfBits(value));
}

struct WideWeights {
  int rows = 0;   // weight rows: with a gate, the gate's then the up's
  int k = 0;      // input dims
  int block = 0;  // input dims per scale and zero point
  std::vector<uint8_t> packed;     // [rows, k / 2]
  std::vector<uint16_t> scales;    // FP16 [rows, k / block]
  std::vector<float> zero_points;  // FP32 [rows, k / block]
  size_t fp16_inexact = 0;         // zero points that are not FP16 values
  size_t minus_eight = 0;          // weights of value -8
};

// Random INT4 weights (every value, -8 included), scales in the range of a
// language model's blockwise scales, and zero points of every kind: zero,
// integers, halves, and FP32 values that FP16 does not hold.
WideWeights MakeWideWeights(int rows, int k, int block, uint64_t seed) {
  WideWeights w;
  w.rows = rows;
  w.k = k;
  w.block = block;
  TestRandom random(seed);
  w.packed = random.Bytes(static_cast<size_t>(rows) * k / 2);
  for (const uint8_t byte : w.packed) {
    w.minus_eight += ((byte & 0xf) == 8 ? 1 : 0) + ((byte >> 4) == 8 ? 1 : 0);
  }
  const size_t blocks = static_cast<size_t>(rows) * (k / block);
  w.scales.resize(blocks);
  w.zero_points.resize(blocks);
  for (size_t i = 0; i < blocks; ++i) {
    w.scales[i] = FloatToHalfBits(random.Uniform(0.002f, 0.02f));
    float zero = 0.0f;
    switch (random.Below(8)) {
      case 0:
        break;
      case 1:
        zero = static_cast<float>(static_cast<int>(random.Below(16)) - 8);
        break;
      case 2:
        zero =
            static_cast<float>(static_cast<int>(random.Below(16)) - 8) + 0.5f;
        break;
      default:
        zero = random.Uniform(-8.0f, 8.0f);
        // Keep the value in FP16's normal range for RoundToHalf.
        if (std::fabs(zero) < 1.0f / 1024.0f) zero = 1.0f / 3.0f;
        break;
    }
    w.zero_points[i] = zero;
    w.fp16_inexact += RoundToHalf(zero) != zero ? 1 : 0;
  }
  return w;
}

// BF16 activation rows with a few outliers.
std::vector<uint16_t> MakeWideActivation(int rows, int k, uint64_t seed) {
  TestRandom random(seed);
  std::vector<uint16_t> activation(static_cast<size_t>(rows) * k);
  for (auto& value : activation) {
    const float scale = random.Below(97) == 0 ? 9.0f : 2.0f;
    value = FloatToBf16Bits(random.Uniform(-scale, scale));
  }
  return activation;
}

struct WideSum {
  double sum = 0.0;  // sum_k s (q - z) x
  double abs = 0.0;  // sum_k |s (q - z) x|
};

// One weight row of `w` against `x` (k values) in double. `zero_points`
// overrides the row's (the same layout), or nullptr takes none.
WideSum WideRowSum(const WideWeights& w, int row, const double* x,
                   const float* zero_points) {
  const int blocks = w.k / w.block;
  const uint8_t* bytes = w.packed.data() + static_cast<size_t>(row) * w.k / 2;
  WideSum total;
  for (int b = 0; b < blocks; ++b) {
    const size_t at = static_cast<size_t>(row) * blocks + b;
    const double scale = HalfBitsToFloat(w.scales[at]);
    const double zero = zero_points != nullptr ? zero_points[at] : 0.0;
    double sum = 0.0;
    double abs = 0.0;
    for (int c = b * w.block; c < (b + 1) * w.block; c += 2) {
      const uint8_t byte = bytes[c / 2];
      const double t0 =
          (static_cast<double>(static_cast<int>((byte & 0xf) ^ 8) - 8) - zero) *
          x[c];
      const double t1 =
          (static_cast<double>(static_cast<int>((byte >> 4) ^ 8) - 8) - zero) *
          x[c + 1];
      sum += t0 + t1;
      abs += std::fabs(t0) + std::fabs(t1);
    }
    total.sum += scale * sum;
    total.abs += std::fabs(scale) * abs;
  }
  return total;
}

// The interval a correct BF16 output lies in.
struct WideBounds {
  double reference = 0.0;
  double error = 0.0;
  bool Holds(uint16_t bits) const {
    const float got = Bf16BitsToFloat(bits);
    const float low =
        Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(reference - error)));
    const float high =
        Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(reference + error)));
    return got >= low && got <= high;
  }
};

double GateInDouble(double x, int gate) {
  if (gate == 3) return x / (1.0 + std::exp(-x));
  if (gate == 1) {
    return 0.5 * x *
           (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
  }
  return 0.5 * x * (1.0 + std::erf(x * 0.70710678118654752));
}

// The reference of a launch: the weights, one activation row as doubles
// (times the fused norm's scale vector, if any) and the row's norm factor.
struct WideRow {
  std::vector<double> x;
  double factor = 1.0;      // rsqrt(mean(x^2) + eps) * multiplier, or 1
  double factor_error = 0;  // its relative error bound in FP32
  bool norm = false;
};

WideRow MakeWideRow(const uint16_t* activation, int k, const float* norm_scale,
                    float eps, float multiplier) {
  WideRow row;
  row.x.resize(k);
  double squares = 0.0;
  for (int i = 0; i < k; ++i) {
    const double value = Bf16BitsToFloat(activation[i]);
    squares += value * value;
    row.x[i] = norm_scale != nullptr ? value * norm_scale[i] : value;
  }
  if (norm_scale != nullptr) {
    row.norm = true;
    row.factor = 1.0 / std::sqrt(squares / k + eps) * multiplier;
    // The squares add up with at most as many roundings as the products
    // (their relative error is halved by the root); the division, the sum
    // with eps, rsqrtf (2 ulp) and the multiplier add a few more.
    row.factor_error = (0.51 * (32.0 * ((k + 4095) / 4096) + 13.0) + 16.0) *
                       kFp32Unit;
  }
  return row;
}

// The bounds of output channel n of a launch with `gate` over `w` (its
// zero points, `zero_points` instead, or none with has_zero_points false).
WideBounds WideOutputBounds(const WideWeights& w, const WideRow& row, int n,
                            int channels, int gate, const float* zero_points) {
  const double chain = 32.0 * ((w.k + 4095) / 4096) + 13.0;
  const auto projection = [&](int weight_row) {
    const WideSum sum = WideRowSum(w, weight_row, row.x.data(), zero_points);
    WideBounds b;
    b.reference = sum.sum * row.factor;
    const double sum_error = 1.01 * chain * kFp32Unit * sum.abs;
    b.error = sum_error * row.factor * (1.0 + row.factor_error) +
              std::fabs(b.reference) * (row.factor_error + 2.0 * kFp32Unit);
    return b;
  };
  const WideBounds g = projection(n);
  if (gate == 0) return g;
  const WideBounds up = projection(channels + n);
  // The activations' slopes stay below 1.2. Their FP32 forms round a few
  // times (the fast exponential of the SiLU within 2 + 1.173 |x| ulp), and
  // where 1 + tanh or 1 + erf cancels the error is a few 2^-24 of |x|.
  const double act = GateInDouble(g.reference, gate);
  const double act_error =
      1.2 * g.error +
      (16.0 + 4.0 * std::fabs(g.reference)) * kFp32Unit * std::fabs(act) +
      8.0 * kFp32Unit * (1.0 + std::fabs(g.reference));
  WideBounds out;
  out.reference = act * up.reference;
  out.error = act_error * std::fabs(up.reference) + std::fabs(act) * up.error +
              act_error * up.error + 4.0 * kFp32Unit * std::fabs(out.reference);
  return out;
}

struct WideDevice {
  CudaAllocation weights;
  CudaAllocation scales;
  CudaAllocation zero_points;
};

WideDevice UploadWide(const WideWeights& w) {
  return {UploadVector(w.packed), UploadVector(w.scales),
          UploadVector(w.zero_points)};
}

// A launch of `rows` activation rows over `device`; `channels` outputs a row.
std::vector<uint16_t> LaunchWide(const WideWeights& w, const WideDevice& device,
                                 const void* activation, int rows, int channels,
                                 int gate, const float* zero_points,
                                 const float* norm_scale, float eps,
                                 float multiplier, int slot_rows) {
  std::vector<uint16_t> output(static_cast<size_t>(rows) * channels, 0x7fc0);
  auto d_output = UploadVector(output);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
                activation, static_cast<const uint8_t*>(device.weights.get()),
                device.scales.get(), zero_points, w.block, norm_scale, eps,
                multiplier, d_output.get(), rows, w.k, channels, gate,
                slot_rows, /*stream=*/nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(output.data(), d_output.get(),
                 output.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  return output;
}

// Checks the outputs of activation row r against the reference and returns
// how many lie outside their bounds.
size_t CountOutsideBounds(const WideWeights& w, const WideRow& row,
                          const uint16_t* output, int channels, int gate,
                          const float* zero_points, bool report) {
  size_t outside = 0;
  for (int n = 0; n < channels; ++n) {
    const WideBounds bounds =
        WideOutputBounds(w, row, n, channels, gate, zero_points);
    if (bounds.Holds(output[n])) continue;
    if (report && outside < 8) {
      ADD_FAILURE() << "channel " << n << ": got " << Bf16BitsToFloat(output[n])
                    << ", reference " << bounds.reference << " +- "
                    << bounds.error;
    }
    ++outside;
  }
  return outside;
}

// The decode launch (one activation row) of a fully connected layer whose
// INT4 weights carry an FP16 scale and an FP32 zero point per 256 input dims,
// at the shapes of a large language model's projections, full size: a tall one,
// a wide one, the two others of a layer, and a large-vocabulary output head.
TEST(Int4BlockGemvWideTest, Block256ZeroPointsMatchHostReference) {
  struct Shape {
    const char* name;
    int n;
    int k;
  };
  const Shape shapes[] = {
      {"tall", 36864, 6144},  {"wide", 6144, 18432},  {"layer_a", 7168, 6144},
      {"layer_b", 6144, 4096}, {"head", 131136, 6144},
  };
  constexpr int kBlockSize = 256;
  uint64_t seed = 301;
  for (const Shape& shape : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << shape.name << " n=" << shape.n << " k=" << shape.k);
    const WideWeights w = MakeWideWeights(shape.n, shape.k, kBlockSize, ++seed);
    // The data the reference has to tell apart: the value -8 and zero points
    // that FP16 does not hold.
    EXPECT_GT(w.minus_eight, static_cast<size_t>(shape.n));
    EXPECT_GT(w.fp16_inexact, w.zero_points.size() / 2);
    const std::vector<uint16_t> activation =
        MakeWideActivation(1, shape.k, seed * 7);
    const WideDevice device = UploadWide(w);
    auto d_activation = UploadVector(activation);
    ASSERT_TRUE(device.weights && device.scales && device.zero_points &&
                d_activation);
    const std::vector<uint16_t> output = LaunchWide(
        w, device, d_activation.get(), /*rows=*/1, shape.n, /*gate=*/0,
        static_cast<const float*>(device.zero_points.get()),
        /*norm_scale=*/nullptr, 0.0f, 1.0f, /*slot_rows=*/0);
    const WideRow row =
        MakeWideRow(activation.data(), shape.k, nullptr, 0.0f, 1.0f);
    const size_t outside = CountOutsideBounds(
        w, row, output.data(), shape.n, /*gate=*/0, w.zero_points.data(),
        /*report=*/true);
    EXPECT_EQ(outside, 0u);
    // The reference tells the zero points apart: without them most outputs
    // leave their bounds.
    const size_t without = CountOutsideBounds(
        w, row, output.data(), std::min(shape.n, 2048), /*gate=*/0,
        /*zero_points=*/nullptr, /*report=*/false);
    EXPECT_GT(without, static_cast<size_t>(std::min(shape.n, 2048)) * 9 / 10);
    std::printf("[wide] %s [%d x %d] block=%d zero_points=%zu fp16_inexact=%zu "
                "minus_eight=%zu outside=%zu of %d\n",
                shape.name, shape.n, shape.k, kBlockSize, w.zero_points.size(),
                w.fp16_inexact, w.minus_eight, outside, shape.n);
  }
}

// A zero point keeps every bit of its FP32 value. Every weight of a row is
// one value q and every zero point q + d with |d| at most 3 * 2^-14, which
// FP32 holds and FP16 rounds to q: the row's weights are -d * scale, and
// zero points rounded to FP16 anywhere on the way would give a zero output.
TEST(Int4BlockGemvWideTest, ZeroPointsKeepTheirFp32Bits) {
  constexpr int kN = 1030;
  constexpr int kBlockSize = 256;
  for (const int k : {6144, 18432}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    WideWeights w = MakeWideWeights(kN, k, kBlockSize, 401);
    const int blocks = k / kBlockSize;
    std::vector<float> rounded(w.zero_points.size());
    for (int n = 0; n < kN; ++n) {
      // -8 to 7 without 0: FP16 holds every value that close to zero.
      int q = n % 15 - 8;
      if (q >= 0) ++q;
      const uint8_t nibble = static_cast<uint8_t>(q) & 0xf;
      std::fill_n(w.packed.begin() + static_cast<size_t>(n) * k / 2, k / 2,
                  static_cast<uint8_t>(nibble | (nibble << 4)));
      for (int b = 0; b < blocks; ++b) {
        const float d = ((n + b) % 3 == 0 ? 3.0f : 2.0f) / 16384.0f *
                        ((n / 15 + b) % 2 == 0 ? 1.0f : -1.0f);
        const size_t at = static_cast<size_t>(n) * blocks + b;
        w.zero_points[at] = static_cast<float>(q) + d;
        rounded[at] = RoundToHalf(w.zero_points[at]);
        ASSERT_EQ(rounded[at], static_cast<float>(q));
        ASSERT_NE(w.zero_points[at], static_cast<float>(q));
      }
    }
    // Activations of one sign, so that a row's products do not cancel.
    TestRandom random(k);
    std::vector<uint16_t> activation(k);
    for (auto& value : activation) {
      value = FloatToBf16Bits(random.Uniform(0.5f, 1.5f));
    }
    const WideDevice device = UploadWide(w);
    auto d_activation = UploadVector(activation);
    ASSERT_TRUE(device.weights && device.scales && device.zero_points &&
                d_activation);
    const std::vector<uint16_t> output = LaunchWide(
        w, device, d_activation.get(), 1, kN, 0,
        static_cast<const float*>(device.zero_points.get()), nullptr, 0.0f,
        1.0f, 0);
    const WideRow row = MakeWideRow(activation.data(), k, nullptr, 0.0f, 1.0f);
    EXPECT_EQ(CountOutsideBounds(w, row, output.data(), kN, 0,
                                 w.zero_points.data(), /*report=*/true),
              0u);
    // With the zero points rounded to FP16 every weight is zero: no output
    // is.
    size_t zeros = 0;
    for (const uint16_t bits : output) zeros += (bits & 0x7fff) == 0 ? 1 : 0;
    EXPECT_EQ(zeros, 0u);
    EXPECT_EQ(CountOutsideBounds(w, row, output.data(), kN, 0, rounded.data(),
                                 /*report=*/false),
              static_cast<size_t>(kN));
  }
}

// Every fused form with zero points and a scale block of 256: the RMS norm in
// front of the product, the gated feed-forward in both GELU forms and as
// SwiGLU (SiLU), norm and gate together, at 1, 3 and 8 rows, as a verify
// step's rows and as slot rows, and over each tile of output channels. Every
// row of a launch has the bits it gets alone.
TEST(Int4BlockGemvWideTest, FusedFormsWithZeroPointsMatchHostReference) {
  struct Case {
    int n;
    int k;
    int gate;
    bool norm;
  };
  const Case cases[] = {
      {1030, 6144, 0, true},   // norm into the GEMV
      {522, 6144, 1, false},   // GELU (tanh) gate
      {514, 4096, 2, true},    // GELU (erf) gate with the norm
      {1026, 6144, 3, false},  // SwiGLU
      {258, 18432, 3, true},   // SwiGLU with the norm, long rows
      {4100, 6144, 3, true},   // 4-channel tiles
      {8200, 4096, 0, true},   // 8-channel tiles
  };
  constexpr int kBlockSize = 256;
  constexpr float kEps = 1e-6f;
  constexpr float kMultiplier = 0.75f;
  uint64_t seed = 501;
  for (const Case& c : cases) {
    const int weight_rows = c.gate != 0 ? 2 * c.n : c.n;
    const WideWeights w =
        MakeWideWeights(weight_rows, c.k, kBlockSize, ++seed);
    const WideDevice device = UploadWide(w);
    std::vector<float> norm_scale(c.k);
    for (int i = 0; i < c.k; ++i) norm_scale[i] = 0.7f + 0.0031f * (i % 83);
    auto d_norm = UploadVector(norm_scale);
    const float* d_ns =
        c.norm ? static_cast<const float*>(d_norm.get()) : nullptr;
    const auto* d_zero = static_cast<const float*>(device.zero_points.get());
    for (const int rows : {1, 3, 8}) {
      SCOPED_TRACE(::testing::Message()
                   << "n=" << c.n << " k=" << c.k << " gate=" << c.gate
                   << " norm=" << c.norm << " rows=" << rows);
      const std::vector<uint16_t> activation =
          MakeWideActivation(rows, c.k, seed * 13 + rows);
      auto d_activation = UploadVector(activation);
      ASSERT_TRUE(device.weights && device.scales && device.zero_points &&
                  d_norm && d_activation);
      const std::vector<uint16_t> output =
          LaunchWide(w, device, d_activation.get(), rows, c.n, c.gate, d_zero,
                     d_ns, kEps, kMultiplier, /*slot_rows=*/0);
      const std::vector<uint16_t> slots =
          LaunchWide(w, device, d_activation.get(), rows, c.n, c.gate, d_zero,
                     d_ns, kEps, kMultiplier, /*slot_rows=*/1);
      EXPECT_EQ(output, slots);
      for (int r = 0; r < rows; ++r) {
        const WideRow row = MakeWideRow(
            activation.data() + static_cast<size_t>(r) * c.k, c.k,
            c.norm ? norm_scale.data() : nullptr, kEps, kMultiplier);
        EXPECT_EQ(CountOutsideBounds(
                      w, row, output.data() + static_cast<size_t>(r) * c.n, c.n,
                      c.gate, w.zero_points.data(), /*report=*/true),
                  0u)
            << "r=" << r;
        if (rows == 1) continue;
        const std::vector<uint16_t> alone = LaunchWide(
            w, device,
            static_cast<const uint16_t*>(d_activation.get()) +
                static_cast<size_t>(r) * c.k,
            1, c.n, c.gate, d_zero, d_ns, kEps, kMultiplier, /*slot_rows=*/0);
        EXPECT_EQ(std::memcmp(alone.data(),
                              output.data() + static_cast<size_t>(r) * c.n,
                              alone.size() * sizeof(uint16_t)),
                  0)
            << "r=" << r;
      }
      // The channels of a block do not change a channel's sums.
      for (const int tile_rows : {2, 4, 8}) {
        LiteRtNvidiaSetInt4WideBlockGemvTileRowsOverrideForTest(tile_rows);
        const std::vector<uint16_t> tiled =
            LaunchWide(w, device, d_activation.get(), rows, c.n, c.gate, d_zero,
                       d_ns, kEps, kMultiplier, /*slot_rows=*/0);
        LiteRtNvidiaSetInt4WideBlockGemvTileRowsOverrideForTest(-1);
        EXPECT_EQ(tiled, output) << "tile_rows=" << tile_rows;
      }
    }
  }
}

// Projections that read one activation run as one launch over their
// row-concatenated weights, scales and zero points (the q, k and v projections
// of an attention block, with the block's norm fused): every member's outputs
// are the bits of its own launch, and match the reference.
TEST(Int4BlockGemvWideTest, GroupedProjectionsWithZeroPointsMatchTheirMembers) {
  constexpr int kK = 6144;
  constexpr int kBlockSize = 256;
  constexpr float kEps = 1e-6f;
  constexpr float kMultiplier = 1.0f;
  const int member_rows[] = {1030, 258, 770};
  std::vector<float> norm_scale(kK);
  for (int i = 0; i < kK; ++i) norm_scale[i] = 0.9f + 0.002f * (i % 61);
  auto d_norm = UploadVector(norm_scale);
  const std::vector<uint16_t> activation = MakeWideActivation(1, kK, 611);
  auto d_activation = UploadVector(activation);
  ASSERT_TRUE(d_norm && d_activation);
  for (const bool norm : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "norm=" << norm);
    const float* d_ns =
        norm ? static_cast<const float*>(d_norm.get()) : nullptr;
    WideWeights group;
    group.k = kK;
    group.block = kBlockSize;
    std::vector<uint16_t> member_outputs;
    uint64_t seed = 601;
    for (const int rows : member_rows) {
      const WideWeights member = MakeWideWeights(rows, kK, kBlockSize, ++seed);
      const WideDevice device = UploadWide(member);
      ASSERT_TRUE(device.weights && device.scales && device.zero_points);
      const std::vector<uint16_t> output = LaunchWide(
          member, device, d_activation.get(), 1, rows, 0,
          static_cast<const float*>(device.zero_points.get()), d_ns, kEps,
          kMultiplier, 0);
      member_outputs.insert(member_outputs.end(), output.begin(), output.end());
      group.rows += rows;
      group.packed.insert(group.packed.end(), member.packed.begin(),
                          member.packed.end());
      group.scales.insert(group.scales.end(), member.scales.begin(),
                          member.scales.end());
      group.zero_points.insert(group.zero_points.end(),
                               member.zero_points.begin(),
                               member.zero_points.end());
    }
    const WideDevice device = UploadWide(group);
    ASSERT_TRUE(device.weights && device.scales && device.zero_points);
    const std::vector<uint16_t> output = LaunchWide(
        group, device, d_activation.get(), 1, group.rows, 0,
        static_cast<const float*>(device.zero_points.get()), d_ns, kEps,
        kMultiplier, 0);
    EXPECT_EQ(output, member_outputs);
    const WideRow row = MakeWideRow(activation.data(), kK,
                                    norm ? norm_scale.data() : nullptr, kEps,
                                    kMultiplier);
    EXPECT_EQ(CountOutsideBounds(group, row, output.data(), group.rows, 0,
                                 group.zero_points.data(), /*report=*/true),
              0u);
  }
}

// Existing models do not change. A scale per 32 input dims without zero
// points is the launch it has always been: LiteRtNvidiaLaunchBf16Int4Wide-
// BlockGemvRowsNormed gives the bits of the unchanged entry points (the
// goldens, recorded here from LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed
// and -SlotRowsNormed), one row, a verify step's rows on the tensor cores and
// slot rows, plain, gated and with the norm fused. And the kernels of the
// wide form themselves reproduce the FP32 kernels' bits where they compute
// the same weights: at a scale per 32 input dims without zero points, with
// zero points that are all zero, and with every scale of a block of 256
// written out eight times.
TEST(Int4BlockGemvWideTest, Block32WithoutZeroPointsKeepsTheBaseKernelsBits) {
  struct Case {
    int n;
    int k;
    int gate;
    bool norm;
  };
  const Case cases[] = {
      {44, 704, 0, false},    {2816, 2112, 0, false}, {8192, 2816, 0, true},
      {270, 2816, 1, true},   {136, 2112, 2, false},  {4096, 2816, 3, false},
      {1030, 6144, 0, false}, {522, 18432, 3, true},  {300, 10240, 0, false},
      {8200, 320, 0, false},  {7168, 6144, 0, true},  {2056, 4096, 3, true},
  };
  constexpr float kEps = 1e-6f;
  constexpr float kMultiplier = 0.75f;
  for (const Case& c : cases) {
    const int channels = c.gate != 0 ? 2 * c.n : c.n;
    const std::vector<uint8_t> weights = MakeInt4Weights(channels, c.k, 31);
    const std::vector<uint16_t> scales = MakeScales(channels, c.k, 31);
    const std::vector<float> no_zero_points(scales.size(), 0.0f);
    std::vector<float> norm_scale(c.k);
    for (int i = 0; i < c.k; ++i) norm_scale[i] = 0.7f + 0.0031f * (i % 83);
    auto d_w = UploadVector(weights);
    auto d_s = UploadVector(scales);
    auto d_z = UploadVector(no_zero_points);
    auto d_ns = UploadVector(norm_scale);
    const auto* w = static_cast<const uint8_t*>(d_w.get());
    const float* ns = c.norm ? static_cast<const float*>(d_ns.get()) : nullptr;
    // The same weights with a scale per 256 input dims, and those scales
    // written out per 32 input dims.
    const bool wide = c.k % 256 == 0;
    std::vector<uint16_t> scales_256;
    std::vector<uint16_t> scales_256_as_32;
    if (wide) {
      scales_256 = MakeScales(channels, c.k / 8, 37);
      scales_256_as_32.resize(scales.size());
      for (size_t i = 0; i < scales_256_as_32.size(); ++i) {
        scales_256_as_32[i] = scales_256[i / 8];
      }
    }
    auto d_s256 = UploadVector(scales_256);
    auto d_s256_as_32 = UploadVector(scales_256_as_32);
    for (const int rows : {1, 2, 5, 8}) {
      SCOPED_TRACE(::testing::Message()
                   << "n=" << c.n << " k=" << c.k << " gate=" << c.gate
                   << " norm=" << c.norm << " rows=" << rows);
      std::vector<uint16_t> activation(static_cast<size_t>(rows) * c.k);
      for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = FloatToBf16Bits(
            static_cast<float>(static_cast<int>((i * 41) % 223) - 111) /
            (i % 89 == 0 ? 3.0f : 47.0f));
      }
      auto d_a = UploadVector(activation);
      ASSERT_TRUE(d_w && d_s && d_z && d_ns && d_a && d_s256 && d_s256_as_32);
      const size_t count = static_cast<size_t>(rows) * c.n;
      const auto run = [&](const auto& launch) {
        std::vector<uint16_t> output(count, 0x7fc0);
        auto d_o = UploadVector(output);
        EXPECT_EQ(launch(d_o.get()), cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(output.data(), d_o.get(), count * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return output;
      };
      // The goldens: the entry points and kernels as they were.
      const std::vector<uint16_t> golden_rows = run([&](void* o) {
        return LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
            d_a.get(), w, d_s.get(), ns, kEps, kMultiplier, o, rows, c.k, c.n,
            c.gate, nullptr);
      });
      const std::vector<uint16_t> golden_slots = run([&](void* o) {
        return LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
            d_a.get(), w, d_s.get(), ns, kEps, kMultiplier, o, rows, c.k, c.n,
            c.gate, nullptr);
      });
      if (rows == 1) EXPECT_EQ(golden_rows, golden_slots);
      // The new entry point at a scale per 32 input dims without zero points.
      EXPECT_EQ(run([&](void* o) {
                  return LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
                      d_a.get(), w, d_s.get(), /*zero_points=*/nullptr, 32, ns,
                      kEps, kMultiplier, o, rows, c.k, c.n, c.gate,
                      /*slot_rows=*/0, nullptr);
                }),
                golden_rows);
      EXPECT_EQ(run([&](void* o) {
                  return LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
                      d_a.get(), w, d_s.get(), /*zero_points=*/nullptr, 32, ns,
                      kEps, kMultiplier, o, rows, c.k, c.n, c.gate,
                      /*slot_rows=*/1, nullptr);
                }),
                golden_slots);
      // The wide form's kernels on the same weights.
      EXPECT_EQ(run([&](void* o) {
                  return LiteRtNvidiaLaunchInt4WideBlockGemvKernelForTest(
                      d_a.get(), w, d_s.get(), /*zero_points=*/nullptr, 32, ns,
                      kEps, kMultiplier, o, rows, c.k, c.n, c.gate, nullptr);
                }),
                golden_slots)
          << "the wide kernels without zero points";
      for (const int slot_rows : {0, 1}) {
        EXPECT_EQ(run([&](void* o) {
                    return LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
                        d_a.get(), w, d_s.get(),
                        static_cast<const float*>(d_z.get()), 32, ns, kEps,
                        kMultiplier, o, rows, c.k, c.n, c.gate, slot_rows,
                        nullptr);
                  }),
                  golden_slots)
            << "zero points that are all zero, slot_rows=" << slot_rows;
      }
      if (!wide) continue;
      const std::vector<uint16_t> golden_256 = run([&](void* o) {
        return LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
            d_a.get(), w, d_s256_as_32.get(), ns, kEps, kMultiplier, o, rows,
            c.k, c.n, c.gate, nullptr);
      });
      for (const int slot_rows : {0, 1}) {
        EXPECT_EQ(run([&](void* o) {
                    return LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
                        d_a.get(), w, d_s256.get(), /*zero_points=*/nullptr,
                        256, ns, kEps, kMultiplier, o, rows, c.k, c.n, c.gate,
                        slot_rows, nullptr);
                  }),
                  golden_256)
            << "a scale per 256 input dims, slot_rows=" << slot_rows;
      }
    }
  }
}

TEST(Int4BlockGemvWideTest, RejectsInvalidArguments) {
  alignas(16) uint8_t bytes[16] = {};
  const auto* zero_points = reinterpret_cast<const float*>(bytes);
  const auto launch = [&](const float* zeros, int scale_block, int rows,
                          int input_size, int gate) {
    return LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
        bytes, bytes, bytes, zeros, scale_block, nullptr, 0.0f, 1.0f, bytes,
        rows, input_size, /*output_size=*/8, gate, /*slot_rows=*/0, nullptr);
  };
  // The scale block is a multiple of 32 that divides the input dims.
  EXPECT_EQ(launch(zero_points, 0, 1, 512, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(zero_points, 16, 1, 512, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(zero_points, 48, 1, 480, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(zero_points, -256, 1, 512, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(zero_points, 256, 1, 640, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(nullptr, 256, 1, 640, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(nullptr, 0, 1, 512, 0), cudaErrorInvalidValue);
  // Rows, gates and null pointers as the other launches have them.
  EXPECT_EQ(launch(zero_points, 256, 0, 512, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(zero_points, 256, kLiteRtNvidiaInt4BlockGemvMaxRows + 1,
                   512, 0),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch(zero_points, 256, 1, 512, 4), cudaErrorInvalidValue);
  EXPECT_EQ(launch(zero_points, 32, 1, 48, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(nullptr, 32, 1, 48, 0), cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
                bytes, nullptr, bytes, zero_points, 256, nullptr, 0.0f, 1.0f,
                bytes, 1, 512, 8, 0, 0, nullptr),
            cudaErrorInvalidValue);
  // FP32 zero points are aligned to 4 bytes.
  EXPECT_EQ(launch(reinterpret_cast<const float*>(bytes + 2), 256, 1, 512, 0),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch(reinterpret_cast<const float*>(bytes + 1), 32, 1, 512, 0),
            cudaErrorInvalidValue);
}

// Covers power-of-two (shift path) and non-power-of-two (division path) wide
// scale blocks with factored FP32 zero points, verifying reference bounds,
// single-row parity, and tile-width invariance.
TEST(Int4BlockGemvWideTest,
     PowerOfTwoAndNonPowerOfTwoWideBlocksMatchReference) {
  struct Case {
    int n;
    int k;
    int block;
    int gate;
    bool norm;
  };
  const Case cases[] = {
      {258, 512, 64, 0, false},
      {514, 1024, 128, 3, true},
      {518, 960, 96, 0, true},
      {260, 1600, 160, 3, false},
      {516, 1408, 352, 0, true},
      {520, 2048, 512, 3, true},
  };
  constexpr float kEps = 1e-6f;
  constexpr float kMultiplier = 0.8f;
  uint64_t seed = 811;
  for (const Case& c : cases) {
    const int weight_rows = c.gate != 0 ? 2 * c.n : c.n;
    const WideWeights w = MakeWideWeights(weight_rows, c.k, c.block, ++seed);
    const WideDevice device = UploadWide(w);
    std::vector<float> norm_scale(c.k);
    for (int i = 0; i < c.k; ++i) norm_scale[i] = 0.75f + 0.0029f * (i % 71);
    auto d_norm = UploadVector(norm_scale);
    const float* d_ns =
        c.norm ? static_cast<const float*>(d_norm.get()) : nullptr;
    const auto* d_zero = static_cast<const float*>(device.zero_points.get());
    for (const int rows : {1, 3}) {
      SCOPED_TRACE(::testing::Message()
                   << "n=" << c.n << " k=" << c.k << " block=" << c.block
                   << " gate=" << c.gate << " norm=" << c.norm
                   << " rows=" << rows);
      const std::vector<uint16_t> activation =
          MakeWideActivation(rows, c.k, seed * 19 + rows);
      auto d_activation = UploadVector(activation);
      ASSERT_TRUE(device.weights && device.scales && device.zero_points &&
                  d_norm && d_activation);
      const std::vector<uint16_t> output =
          LaunchWide(w, device, d_activation.get(), rows, c.n, c.gate, d_zero,
                     d_ns, kEps, kMultiplier, /*slot_rows=*/0);
      for (int r = 0; r < rows; ++r) {
        const WideRow row = MakeWideRow(
            activation.data() + static_cast<size_t>(r) * c.k, c.k,
            c.norm ? norm_scale.data() : nullptr, kEps, kMultiplier);
        EXPECT_EQ(CountOutsideBounds(
                      w, row, output.data() + static_cast<size_t>(r) * c.n, c.n,
                      c.gate, w.zero_points.data(), /*report=*/true),
                  0u)
            << "r=" << r;
        if (rows > 1) {
          const std::vector<uint16_t> alone = LaunchWide(
              w, device,
              static_cast<const uint16_t*>(d_activation.get()) +
                  static_cast<size_t>(r) * c.k,
              1, c.n, c.gate, d_zero, d_ns, kEps, kMultiplier, /*slot_rows=*/0);
          EXPECT_EQ(std::memcmp(alone.data(),
                                output.data() + static_cast<size_t>(r) * c.n,
                                alone.size() * sizeof(uint16_t)),
                    0)
              << "r=" << r;
        }
      }
      for (const int tile_rows : {2, 4, 8}) {
        LiteRtNvidiaSetInt4WideBlockGemvTileRowsOverrideForTest(tile_rows);
        const std::vector<uint16_t> tiled =
            LaunchWide(w, device, d_activation.get(), rows, c.n, c.gate, d_zero,
                       d_ns, kEps, kMultiplier, /*slot_rows=*/0);
        LiteRtNvidiaSetInt4WideBlockGemvTileRowsOverrideForTest(-1);
        EXPECT_EQ(tiled, output) << "tile_rows=" << tile_rows;
      }
    }
  }
}

// What the wide form costs against the kernels of a scale per 32 input dims
// at the same shapes, one activation row (INT4_BLOCK_GEMV_TIMING=1).
TEST(Int4BlockGemvWideTest, TimesDecodeShapes) {
  if (std::getenv("INT4_BLOCK_GEMV_TIMING") == nullptr) {
    GTEST_SKIP() << "Set INT4_BLOCK_GEMV_TIMING=1.";
  }
  struct Shape {
    const char* name;
    int n;
    int k;
    int gate;
    bool norm;
  };
  const Shape shapes[] = {
      {"[7168 x 6144]", 7168, 6144, 0, false},
      {"[7168 x 6144] norm", 7168, 6144, 0, true},
      {"[6144 x 4096]", 6144, 4096, 0, false},
      {"[36864 x 6144]", 36864, 6144, 0, false},
      {"[2 x 18432 x 6144] swiglu norm", 18432, 6144, 3, true},
      {"[6144 x 18432]", 6144, 18432, 0, false},
      {"[131136 x 6144]", 131136, 6144, 0, false},
  };
  constexpr int kIterations = 50;
  for (const Shape& shape : shapes) {
    const int weight_rows = shape.gate != 0 ? 2 * shape.n : shape.n;
    const WideWeights w = MakeWideWeights(weight_rows, shape.k, 256, 701);
    const WideDevice device = UploadWide(w);
    std::vector<uint16_t> scales_32(static_cast<size_t>(weight_rows) *
                                    (shape.k / 32));
    for (size_t i = 0; i < scales_32.size(); ++i) {
      scales_32[i] = w.scales[i / 8];
    }
    auto d_s32 = UploadVector(scales_32);
    const std::vector<float> norm_scale(shape.k, 1.0f);
    auto d_norm = UploadVector(norm_scale);
    const std::vector<uint16_t> activation =
        MakeWideActivation(1, shape.k, 703);
    auto d_a = UploadVector(activation);
    auto d_o = AllocateCuda(static_cast<size_t>(shape.n) * sizeof(uint16_t));
    ASSERT_TRUE(device.weights && device.scales && device.zero_points &&
                d_s32 && d_norm && d_a && d_o);
    const float* ns =
        shape.norm ? static_cast<const float*>(d_norm.get()) : nullptr;
    const auto* weights = static_cast<const uint8_t*>(device.weights.get());
    const auto time = [&](const auto& launch) {
      for (int i = 0; i < 5; ++i) EXPECT_EQ(launch(), cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < kIterations; ++i) EXPECT_EQ(launch(), cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      return std::chrono::duration<double, std::micro>(
                 std::chrono::steady_clock::now() - start)
                 .count() /
             kIterations;
    };
    const double base = time([&] {
      return LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
          d_a.get(), weights, d_s32.get(), ns, 1e-6f, 1.0f, d_o.get(), 1,
          shape.k, shape.n, shape.gate, nullptr);
    });
    const double wide = time([&] {
      return LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
          d_a.get(), weights, device.scales.get(), nullptr, 256, ns, 1e-6f,
          1.0f, d_o.get(), 1, shape.k, shape.n, shape.gate, 0, nullptr);
    });
    const double wide_zero_points = time([&] {
      return LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
          d_a.get(), weights, device.scales.get(),
          static_cast<const float*>(device.zero_points.get()), 256, ns, 1e-6f,
          1.0f, d_o.get(), 1, shape.k, shape.n, shape.gate, 0, nullptr);
    });
    const double weight_gb = static_cast<double>(w.packed.size()) / 1e9;
    std::printf(
        "[wide timing] %-32s block32 %8.1f us (%6.1f GB/s) | block256 %8.1f us "
        "(%6.1f GB/s) | block256+zero_points %8.1f us (%6.1f GB/s)\n",
        shape.name, base, weight_gb / (base * 1e-6), wide,
        weight_gb / (wide * 1e-6), wide_zero_points,
        weight_gb / (wide_zero_points * 1e-6));
  }
}

}  // namespace
