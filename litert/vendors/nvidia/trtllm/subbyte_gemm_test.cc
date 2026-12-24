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

#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

#include <algorithm>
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
#include "driver_types.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm_reference.h"

namespace {

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(pointer);
}

template <typename T>
CudaAllocation Upload(const std::vector<T>& host) {
  auto device = AllocateCuda(host.size() * sizeof(T));
  if (device != nullptr) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

// Round-to-nearest-even FP32 -> FP16 for normal values.
uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xff) - 112;
  const uint32_t mantissa = bits & 0x7fffffu;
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
  const uint32_t exponent = (value >> 10) & 0x1fu;
  const uint32_t mantissa = value & 0x3ffu;
  const uint32_t bits = (static_cast<uint32_t>(value & 0x8000u) << 16) |
                        ((exponent + 112) << 23) | (mantissa << 13);
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return exponent == 0 ? 0.0f : result;
}

double Gelu(double x, int gate) {
  if (gate == kLiteRtNvidiaGemmGateSilu) {
    return x / (1.0 + std::exp(-x));
  }
  if (gate == kLiteRtNvidiaGemmGateGeluTanh) {
    return 0.5 * x *
           (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
  }
  return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865476));
}

enum class Rows {
  kUniform,   // every activation in [-scale, scale)
  kOutliers,  // rows of different magnitude, a few activations 40 times larger
  kSparse,    // mostly zeros, some rows all zeros
};

struct Case {
  LiteRtNvidiaGemmShape shape;
  Rows rows;
  float scale;
};

void RunCase(const Case& test_case) {
  const auto& shape = test_case.shape;
  SCOPED_TRACE(::testing::Message()
               << "rows=" << shape.rows << " input_size=" << shape.input_size
               << " output_size=" << shape.output_size << " gate=" << shape.gate
               << " kind=" << static_cast<int>(test_case.rows)
               << " scale=" << test_case.scale);
  ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape));
  const int input = shape.input_size;
  const int output = shape.output_size;
  const int channels = shape.gate != 0 ? 2 * output : output;
  uint32_t state = 2463534242u + shape.rows + input + output;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) * input);
  for (size_t i = 0; i < activation.size(); ++i) {
    const size_t row = i / input;
    float value = next() * test_case.scale;
    if (test_case.rows == Rows::kOutliers) {
      value *= 1.0f + static_cast<float>(row % 7) * 3.0f;
      if (i % 997 == 0) value *= 40.0f;
    } else if (test_case.rows == Rows::kSparse) {
      if (row % 5 == 3 || i % 11 != 0) value = 0.0f;
    }
    activation[i] = FloatToBf16Bits(value);
  }
  std::vector<uint8_t> weights(static_cast<size_t>(channels) * input / 2);
  for (auto& byte : weights) {
    state = state * 1664525u + 1013904223u;
    byte = static_cast<uint8_t>(state >> 24);
  }
  // Per-channel BF16 scales, or FP16 scales per block of scale_block input
  // dims.
  const bool blockwise = shape.scale_block != 0;
  const int blocks = blockwise ? input / shape.scale_block : 1;
  std::vector<uint16_t> scales(static_cast<size_t>(channels) * blocks);
  for (auto& scale : scales) {
    const float value = 0.002f + 0.004f * std::fabs(next());
    scale = blockwise ? FloatToHalfBits(value) : FloatToBf16Bits(value);
  }

  ASSERT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), weights.size());

  const size_t workspace_bytes = LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  auto activation_device = Upload(activation);
  auto weights_device = Upload(weights);
  auto scales_device = Upload(scales);
  const size_t output_bytes =
      static_cast<size_t>(shape.rows) * output * sizeof(uint16_t);
  auto output_device = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_NE(output_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4Gemm(
                &shape, activation_device.get(),
                static_cast<const uint8_t*>(weights_device.get()),
                scales_device.get(), output_device.get(), workspace.get(),
                /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> actual(static_cast<size_t>(shape.rows) * output);
  ASSERT_EQ(cudaMemcpy(actual.data(), output_device.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  // The first and last rows of the first and last row tiles and a sample of
  // the others.
  for (int row = 0; row < shape.rows; ++row) {
    if (row != 0 && row != 127 && row != shape.rows - 128 &&
        row != shape.rows - 1 && row % 89 != 0) {
      continue;
    }
    const auto dot = [&](int channel) {
      const uint8_t* packed =
          weights.data() + static_cast<size_t>(channel) * input / 2;
      double sum = 0.0;
      double block_sum = 0.0;
      for (int k = 0; k < input; ++k) {
        const int nibble = (packed[k / 2] >> ((k & 1) * 4)) & 15;
        block_sum += static_cast<double>(Bf16BitsToFloat(
                         activation[static_cast<size_t>(row) * input + k])) *
                     ((nibble ^ 8) - 8);
        if (blockwise && (k + 1) % shape.scale_block == 0) {
          sum += block_sum *
                 HalfBitsToFloat(scales[static_cast<size_t>(channel) * blocks +
                                        k / shape.scale_block]);
          block_sum = 0.0;
        }
      }
      return blockwise ? sum : block_sum * Bf16BitsToFloat(scales[channel]);
    };
    // The error of a row against the rounding error BF16 results have anyway:
    // the FP16 sums over 128 input dims add less than that.
    double error = 0.0;
    double rounding = 0.0;
    double norm = 0.0;
    for (int n = 0; n < output; ++n) {
      const double expected =
          shape.gate != 0 ? Gelu(dot(n), shape.gate) * dot(output + n) : dot(n);
      const double value =
          Bf16BitsToFloat(actual[static_cast<size_t>(row) * output + n]);
      ASSERT_TRUE(std::isfinite(value)) << "row=" << row << " channel=" << n;
      const double rounded =
          Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(expected)));
      error += (value - expected) * (value - expected);
      rounding += (rounded - expected) * (rounded - expected);
      norm += expected * expected;
    }
    if (norm == 0.0) {
      EXPECT_EQ(error, 0.0) << "row=" << row;
      continue;
    }
    EXPECT_LE(std::sqrt(error),
              1.5 * std::sqrt(rounding) + 1e-4 * std::sqrt(norm))
        << "row=" << row << " relative error " << std::sqrt(error / norm)
        << ", of rounding " << std::sqrt(rounding / norm);
  }
}

TEST(SubbyteGemmTest, SupportsRowsAndInputsInMultiplesOf128) {
  const auto supports = [](LiteRtNvidiaGemmShape shape) {
    return LiteRtNvidiaSubbyteGemmSupports(&shape);
  };
  EXPECT_TRUE(supports({1024, 3840, 15360, kLiteRtNvidiaGemmGateNone}));
  EXPECT_TRUE(supports({128, 15360, 3840, kLiteRtNvidiaGemmGateNone}));
  EXPECT_TRUE(supports({1024, 1536, 6144, kLiteRtNvidiaGemmGateGeluTanh}));
  EXPECT_TRUE(supports({128, 256, 2, kLiteRtNvidiaGemmGateGeluErf}));
  EXPECT_FALSE(supports({1, 3840, 15360, kLiteRtNvidiaGemmGateNone}));
  EXPECT_FALSE(supports({100, 3840, 15360, kLiteRtNvidiaGemmGateNone}));
  EXPECT_FALSE(supports({128, 3872, 15360, kLiteRtNvidiaGemmGateNone}));
  EXPECT_FALSE(supports({128, 3840, 15361, kLiteRtNvidiaGemmGateNone}));
  EXPECT_FALSE(supports({128, 3840, 0, kLiteRtNvidiaGemmGateNone}));
  // 3 is the SiLU gate (Qwen 3.5's SwiGLU); the first value that names no gate
  // is 4.
  EXPECT_FALSE(supports({128, 3840, 15360, 4}));
  // Gemma 4 26B-A4B: input sizes of an odd number of 64-dim chunks, and
  // scales per block of 32.
  EXPECT_TRUE(supports({128, 704, 2816, kLiteRtNvidiaGemmGateNone}));
  EXPECT_TRUE(supports({128, 2112, 2816, kLiteRtNvidiaGemmGateNone, 32}));
  EXPECT_TRUE(supports({1024, 2816, 704, kLiteRtNvidiaGemmGateGeluTanh, 32}));
  EXPECT_FALSE(supports({128, 2816, 704, kLiteRtNvidiaGemmGateNone, 16}));
  EXPECT_FALSE(LiteRtNvidiaSubbyteGemmSupports(nullptr));
  LiteRtNvidiaGemmShape unsupported = {100, 3840, 15360, 0};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&unsupported), 0u);
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&unsupported), 0u);
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmBlocks(&unsupported), 0);
}

TEST(SubbyteGemmTest, CountsBlocks) {
  LiteRtNvidiaGemmShape shape = {1024, 3840, 3840, kLiteRtNvidiaGemmGateNone};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmBlocks(&shape), 8 * 30);
  shape = {128, 3840, 130, kLiteRtNvidiaGemmGateNone};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmBlocks(&shape), 2);
  shape = {256, 3840, 15360, kLiteRtNvidiaGemmGateGeluTanh};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmBlocks(&shape), 2 * 240);
}

TEST(SubbyteGemmTest, LargeProductsFillTheDevice) {
  int device = 0;
  int multiprocessors = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&multiprocessors,
                                   cudaDevAttrMultiProcessorCount, device),
            cudaSuccess);
  ASSERT_GT(multiprocessors, 0);
  // Three blocks per two multiprocessors, in column tiles of one row tile.
  const int tiles = (multiprocessors * 3 + 1) / 2;
  LiteRtNvidiaGemmShape shape = {128, 256, tiles * 128,
                                 kLiteRtNvidiaGemmGateNone};
  EXPECT_TRUE(LiteRtNvidiaSubbyteGemmFillsDevice(&shape));
  shape.output_size -= 128;
  EXPECT_FALSE(LiteRtNvidiaSubbyteGemmFillsDevice(&shape));
  shape.rows = 256;
  EXPECT_TRUE(LiteRtNvidiaSubbyteGemmFillsDevice(&shape));
  shape.rows = 100;
  EXPECT_FALSE(LiteRtNvidiaSubbyteGemmFillsDevice(&shape));
  EXPECT_FALSE(LiteRtNvidiaSubbyteGemmFillsDevice(nullptr));
}

TEST(SubbyteGemmTest, ReadsRowMajorWeights) {
  // The weights are the TFLite bytes: a row of input_size / 2 bytes per
  // channel, with a gate for the gate and the up projection.
  LiteRtNvidiaGemmShape shape = {128, 256, 130, kLiteRtNvidiaGemmGateNone};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), 130u * 128);
  shape = {1024, 3840, 15360, kLiteRtNvidiaGemmGateGeluTanh};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), 2u * 15360 * 1920);
  // The size does not depend on the activation rows.
  shape.rows = 128;
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), 2u * 15360 * 1920);
}

TEST(SubbyteGemmTest, RejectsInvalidArguments) {
  uint16_t sentinel = 0;
  uint8_t weights = 0;
  LiteRtNvidiaGemmShape shape = {128, 256, 128, kLiteRtNvidiaGemmGateNone};
  EXPECT_NE(LiteRtNvidiaLaunchBf16Int4Gemm(&shape, nullptr, &weights, &sentinel,
                                           &sentinel, &sentinel, nullptr),
            cudaSuccess);
  EXPECT_NE(
      LiteRtNvidiaLaunchBf16Int4Gemm(&shape, &sentinel, nullptr, &sentinel,
                                     &sentinel, &sentinel, nullptr),
      cudaSuccess);
  EXPECT_NE(
      LiteRtNvidiaLaunchBf16Int4Gemm(&shape, &sentinel, &weights, &sentinel,
                                     &sentinel, nullptr, nullptr),
      cudaSuccess);
  shape.rows = 100;
  EXPECT_NE(
      LiteRtNvidiaLaunchBf16Int4Gemm(&shape, &sentinel, &weights, &sentinel,
                                     &sentinel, &sentinel, nullptr),
      cudaSuccess);
}

TEST(SubbyteGemmTest, MatchesReference) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  // One block of one pair of chunks; several row and column tiles with a
  // partial last column tile; Gemma 4 12B's shapes.
  RunCase({{128, 128, 128, kLiteRtNvidiaGemmGateNone}, Rows::kUniform, 1.0f});
  RunCase({{256, 1152, 330, kLiteRtNvidiaGemmGateNone}, Rows::kUniform, 1.0f});
  RunCase({{128, 896, 2050, kLiteRtNvidiaGemmGateNone}, Rows::kOutliers, 1.0f});
  RunCase(
      {{1024, 3840, 4096, kLiteRtNvidiaGemmGateNone}, Rows::kOutliers, 1.0f});
  RunCase(
      {{128, 15360, 3840, kLiteRtNvidiaGemmGateNone}, Rows::kUniform, 3.0f});
}

TEST(SubbyteGemmTest, ScalesRowsOfAnyMagnitude) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  // Activations far outside the FP16 range, tiny ones, and rows of zeros.
  RunCase(
      {{128, 1024, 256, kLiteRtNvidiaGemmGateNone}, Rows::kOutliers, 3.0e6f});
  RunCase(
      {{128, 1024, 256, kLiteRtNvidiaGemmGateNone}, Rows::kUniform, 1.0e-9f});
  RunCase({{256, 1024, 256, kLiteRtNvidiaGemmGateNone}, Rows::kSparse, 2.0f});
}

// The RMS norm fused into the activation pre-pass: the normed launch over
// raw rows equals the plain launch over rows normalized on the host.
TEST(SubbyteGemmTest, FusedNormMatchesPlainLaunchOnNormalizedRows) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  const LiteRtNvidiaGemmShape shape = {128, 2816, 704,
                                       kLiteRtNvidiaGemmGateGeluTanh, 32};
  const int channels = 2 * shape.output_size;
  const int input = shape.input_size;
  std::vector<uint16_t> raw(static_cast<size_t>(shape.rows) * input);
  std::vector<uint16_t> normed(raw.size());
  std::vector<float> norm_scale(input);
  for (int i = 0; i < input; ++i) norm_scale[i] = 0.9f + 0.002f * (i % 40);
  const float eps = 1e-6f;
  const float multiplier = 1.7f;
  for (int r = 0; r < shape.rows; ++r) {
    double squares = 0.0;
    for (int i = 0; i < input; ++i) {
      const float x = static_cast<float>((i * 13 + r * 7) % 101 - 50) / 23.0f;
      raw[static_cast<size_t>(r) * input + i] = FloatToBf16Bits(x);
      const float rounded =
          Bf16BitsToFloat(raw[static_cast<size_t>(r) * input + i]);
      squares += static_cast<double>(rounded) * rounded;
    }
    const float factor =
        static_cast<float>(1.0 / std::sqrt(squares / input + eps) * multiplier);
    for (int i = 0; i < input; ++i) {
      normed[static_cast<size_t>(r) * input + i] = FloatToBf16Bits(
          Bf16BitsToFloat(raw[static_cast<size_t>(r) * input + i]) * factor *
          norm_scale[i]);
    }
  }
  std::vector<uint8_t> weights(static_cast<size_t>(channels) * input / 2);
  uint32_t state = 12345u;
  for (auto& byte : weights) {
    state = state * 1664525u + 1013904223u;
    byte = static_cast<uint8_t>(state >> 24);
  }
  std::vector<uint16_t> scales(static_cast<size_t>(channels) * (input / 32),
                               FloatToHalfBits(0.01f));
  auto raw_device = Upload(raw);
  auto normed_device = Upload(normed);
  auto weights_device = Upload(weights);
  auto scales_device = Upload(scales);
  auto norm_scale_device = Upload(norm_scale);
  const size_t output_bytes =
      static_cast<size_t>(shape.rows) * shape.output_size * 2;
  auto out_normed = AllocateCuda(output_bytes);
  auto out_plain = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));
  ASSERT_EQ(
      LiteRtNvidiaLaunchBf16Int4GemmNormed(
          &shape, raw_device.get(),
          static_cast<const float*>(norm_scale_device.get()), eps, multiplier,
          static_cast<const uint8_t*>(weights_device.get()),
          scales_device.get(), out_normed.get(), workspace.get(), nullptr),
      cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4Gemm(
                &shape, normed_device.get(),
                static_cast<const uint8_t*>(weights_device.get()),
                scales_device.get(), out_plain.get(), workspace.get(), nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> a(output_bytes / 2), b(output_bytes / 2);
  ASSERT_EQ(cudaMemcpy(a.data(), out_normed.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(b.data(), out_plain.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  double error = 0.0, norm = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = Bf16BitsToFloat(a[i]);
    const double y = Bf16BitsToFloat(b[i]);
    error += (x - y) * (x - y);
    norm += y * y;
  }
  // The host rounds the normalized rows to BF16 before the GEMM; the fused
  // pass keeps them in FP32 until the FP16 tiles.
  EXPECT_LE(std::sqrt(error), 1e-2 * std::sqrt(norm) + 1e-6)
      << "relative " << std::sqrt(error / norm);
}

TEST(SubbyteGemmTest, OddChunkCountsMatchReference) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  // 704 and 2112 input dims are 11 and 33 chunks of 64: the last buffer of
  // the pair holds no chunk.
  RunCase({{128, 704, 256, kLiteRtNvidiaGemmGateNone}, Rows::kUniform, 1.0f});
  RunCase(
      {{256, 2112, 2816, kLiteRtNvidiaGemmGateNone}, Rows::kOutliers, 1.0f});
  RunCase(
      {{128, 192, 64, kLiteRtNvidiaGemmGateGeluTanh}, Rows::kUniform, 1.0f});
}

TEST(SubbyteGemmTest, BlockwiseScalesMatchReference) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  // Gemma 4 26B-A4B's dense and expert projections with FP16 scales per
  // block of 32 input dims.
  RunCase(
      {{128, 2816, 704, kLiteRtNvidiaGemmGateNone, 32}, Rows::kUniform, 1.0f});
  RunCase(
      {{256, 704, 2816, kLiteRtNvidiaGemmGateNone, 32}, Rows::kOutliers, 1.0f});
  RunCase(
      {{128, 2112, 2816, kLiteRtNvidiaGemmGateNone, 32}, Rows::kSparse, 2.0f});
  RunCase({{1024, 2816, 8192, kLiteRtNvidiaGemmGateNone, 32},
           Rows::kOutliers,
           1.0f});
  RunCase({{128, 2816, 704, kLiteRtNvidiaGemmGateGeluTanh, 32},
           Rows::kUniform,
           1.0f});
  RunCase({{256, 2816, 2112, kLiteRtNvidiaGemmGateGeluErf, 32},
           Rows::kOutliers,
           1.0f});
}

// Defined in subbyte_gemm.cu; declared here rather than subbyte_gemm.h so
// modifying the test hook does not recompile sibling CUDA translation units.
extern "C" void LiteRtNvidiaSetGemmAsyncPipeline(int32_t enabled);

struct ScopedGemmAsyncPipeline {
  explicit ScopedGemmAsyncPipeline(int32_t enabled) {
    LiteRtNvidiaSetGemmAsyncPipeline(enabled);
  }
  ~ScopedGemmAsyncPipeline() { LiteRtNvidiaSetGemmAsyncPipeline(-1); }
};

// Times the GEMM at model prefill shapes (not a correctness test):
// SUBBYTE_GEMM_TIMING=1 prints microseconds per launch.
TEST(SubbyteGemmTest, TimesModelShapes) {
  if (std::getenv("SUBBYTE_GEMM_TIMING") == nullptr ||
      !LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Set SUBBYTE_GEMM_TIMING=1 on a capable GPU.";
  }
  struct Shape {
    const char* name;
    LiteRtNvidiaGemmShape shape;
  };
  const Shape shapes[] = {
      {"[1024,2816->8192] blockwise",
       {1024, 2816, 8192, kLiteRtNvidiaGemmGateNone, 32}},
      {"[1024,2816->2112] gate+up",
       {1024, 2816, 2112, kLiteRtNvidiaGemmGateGeluTanh, 32}},
      {"[1024,2112->2816] blockwise",
       {1024, 2112, 2816, kLiteRtNvidiaGemmGateNone, 32}},
      {"[1024,2112->2816] per-channel",
       {1024, 2112, 2816, kLiteRtNvidiaGemmGateNone, 0}},
      {"[1024,4096->2816] blockwise",
       {1024, 4096, 2816, kLiteRtNvidiaGemmGateNone, 32}},
      {"[1024,2176->2816] blockwise",
       {1024, 2176, 2816, kLiteRtNvidiaGemmGateNone, 32}},
      {"[1024,2816->8192] per-channel",
       {1024, 2816, 8192, kLiteRtNvidiaGemmGateNone, 0}},
  };
  for (const auto& [name, shape] : shapes) {
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape)) << name;
    const int channels =
        shape.gate != 0 ? 2 * shape.output_size : shape.output_size;
    const size_t weight_bytes = LiteRtNvidiaSubbyteGemmWeightBytes(&shape);
    const size_t scale_count =
        static_cast<size_t>(channels) *
        (shape.scale_block != 0 ? shape.input_size / shape.scale_block : 1);
    std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) *
                                     shape.input_size);
    for (size_t i = 0; i < activation.size(); ++i) {
      activation[i] =
          FloatToBf16Bits(static_cast<float>((i * 7) % 13) / 13.0f - 0.5f);
    }
    std::vector<uint8_t> weights(weight_bytes);
    for (size_t i = 0; i < weights.size(); ++i)
      weights[i] = static_cast<uint8_t>(i * 31 + 7);
    std::vector<uint16_t> scales(scale_count);
    for (size_t i = 0; i < scales.size(); ++i) {
      scales[i] = shape.scale_block != 0 ? FloatToHalfBits(0.01f)
                                         : FloatToBf16Bits(0.01f);
    }
    auto activation_device = Upload(activation);
    auto weights_device = Upload(weights);
    auto scales_device = Upload(scales);
    auto output_device =
        AllocateCuda(static_cast<size_t>(shape.rows) * shape.output_size * 2);
    auto workspace =
        AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));
    for (const int32_t async_mode : {0, 1}) {
      ScopedGemmAsyncPipeline async_guard(async_mode);
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchBf16Int4Gemm(
            &shape, activation_device.get(),
            static_cast<const uint8_t*>(weights_device.get()),
            scales_device.get(), output_device.get(), workspace.get(), nullptr);
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      constexpr int kIterations = 20;
      cudaEventRecord(start);
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      const double flops = 2.0 * shape.rows * shape.input_size * channels;
      std::printf("%-34s async=%d  %8.1f us  %6.1f TFLOPS\n", name, async_mode,
                  ms * 1000.0f / kIterations,
                  flops / (ms / kIterations * 1e-3) / 1e12);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    }
  }
}

TEST(SubbyteGemmTest, GatedProjectionsMatchReference) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  RunCase(
      {{128, 512, 64, kLiteRtNvidiaGemmGateGeluTanh}, Rows::kUniform, 1.0f});
  RunCase({{256, 1536, 6144, kLiteRtNvidiaGemmGateGeluTanh},
           Rows::kOutliers,
           1.0f});
  RunCase(
      {{128, 1536, 250, kLiteRtNvidiaGemmGateGeluErf}, Rows::kUniform, 2.0f});
  RunCase(
      {{256, 768, 512, kLiteRtNvidiaGemmGateGeluTanh}, Rows::kSparse, 2.0f});
}

// The grouped GEMM's own kernel against the dense one, over the same rows,
// weights and blockwise scales (one expert): the products are the same, so
// every row it multiplies is bit-identical. The second half of its second
// tile holds no gathered rows (row_source -2): that block is skipped and its
// output rows keep what they held.
TEST(SubbyteGemmTest, GroupedGemmMatchesDenseAndSkipsBlocksWithoutRows) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  constexpr int kRows = 256;
  constexpr int kInput = 832;  // 13 chunks
  constexpr int kOutput = 200;
  constexpr int kKept = 192;
  for (const int gate :
       {kLiteRtNvidiaGemmGateNone, kLiteRtNvidiaGemmGateGeluTanh}) {
    SCOPED_TRACE(::testing::Message() << "gate=" << gate);
    const int channels = gate != 0 ? 2 * kOutput : kOutput;
    uint32_t state = 4242;
    const auto next = [&state] {
      state = state * 1664525u + 1013904223u;
      return state;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(kRows) * kInput);
    for (auto& value : activation) {
      value = FloatToBf16Bits(
          static_cast<float>(next() >> 8 & 0xffff) / 16384.0f - 2.0f);
    }
    std::vector<uint8_t> weights(static_cast<size_t>(channels) * kInput / 2);
    for (auto& byte : weights) byte = static_cast<uint8_t>(next() >> 24);
    std::vector<uint16_t> scales(static_cast<size_t>(channels) * kInput / 32);
    for (auto& scale : scales) {
      scale = FloatToHalfBits(
          0.001f +
          0.003f * static_cast<float>(next() >> 8 & 0xffff) / 65535.0f);
    }
    const LiteRtNvidiaGemmShape shape = {kRows, kInput, kOutput, gate, 32};
    auto activation_device = Upload(activation);
    auto weights_device = Upload(weights);
    auto scales_device = Upload(scales);
    const size_t output_bytes =
        static_cast<size_t>(kRows) * kOutput * sizeof(uint16_t);
    auto dense = AllocateCuda(output_bytes);
    auto workspace =
        AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));
    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4Gemm(
                  &shape, activation_device.get(),
                  static_cast<const uint8_t*>(weights_device.get()),
                  scales_device.get(), dense.get(), workspace.get(), nullptr),
              cudaSuccess);

    auto row_scale = AllocateCuda(kRows * sizeof(float));
    auto scaled = AllocateCuda(static_cast<size_t>(kRows) * kInput * 2);
    ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleRows(
                  activation_device.get(), nullptr, kRows, kInput,
                  static_cast<float*>(row_scale.get()), scaled.get(), nullptr),
              cudaSuccess);
    auto tile_experts = Upload(std::vector<int32_t>{0, 0});
    std::vector<int32_t> sources(kRows);
    for (int r = 0; r < kRows; ++r) sources[r] = r < kKept ? r : -2;
    auto row_source = Upload(sources);
    const auto* bytes = static_cast<const uint8_t*>(weights_device.get());
    const auto* halves = static_cast<const uint16_t*>(scales_device.get());
    const LiteRtNvidiaGroupedGemmWeights grouped_weights = {
        bytes,
        bytes + static_cast<size_t>(kOutput) * kInput / 2,
        halves,
        halves + static_cast<size_t>(kOutput) * kInput / 32,
        kInput / 2,
        kInput / 32,
        0,
        0,
        static_cast<const int32_t*>(tile_experts.get()),
        nullptr,
        nullptr,
        0,
        0,
        0,
        static_cast<const int32_t*>(row_source.get())};
    auto grouped = AllocateCuda(output_bytes);
    ASSERT_EQ(cudaMemset(grouped.get(), 0xff, output_bytes), cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16Int4GroupedGemm(
            &shape, &grouped_weights, scaled.get(),
            static_cast<const float*>(row_scale.get()), grouped.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> expected(static_cast<size_t>(kRows) * kOutput);
    std::vector<uint16_t> actual(expected.size());
    ASSERT_EQ(cudaMemcpy(expected.data(), dense.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(actual.data(), grouped.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int r = 0; r < kRows; ++r) {
      for (int n = 0; n < kOutput; ++n) {
        const size_t i = static_cast<size_t>(r) * kOutput + n;
        ASSERT_EQ(actual[i], r < kKept ? expected[i] : 0xffff)
            << "row=" << r << " channel=" << n;
      }
    }
  }
}

// The grouped GEMM that gathers its rows from source rows scaled once
// (gather_rows) against the same GEMM over the rows gathered and scaled ahead
// of it: the same bytes are multiplied, so the outputs are the same bit for
// bit. Two experts over three tiles, the sources fewer than a tile's multiple
// and many of them gathered more than once: a tile and six rows of the first
// expert (the rest of that block zero rows), half a tile of the second and
// ten rows of a third tile, whose blocks without rows are skipped either way;
// with and without a gate and the pre-pass's RMS norm. With targets
// (row_target) the GEMM stores the rows with a source one after the other and
// nothing else. The kernel for weights in host memory gathers and stores the
// same way, and gives the same bits.
TEST(SubbyteGemmTest, GroupedGemmGathersItsRowsLikeRowsGatheredAhead) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  constexpr int kSources = 200;
  constexpr int kRows = 384;
  constexpr int kInput = 832;  // 13 chunks
  constexpr int kOutput = 200;
  constexpr int kExperts = 2;
  for (const int gate :
       {kLiteRtNvidiaGemmGateNone, kLiteRtNvidiaGemmGateGeluTanh}) {
    for (const bool normed : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "gate=" << gate << " normed=" << normed);
      const int channels = gate != 0 ? 2 * kOutput : kOutput;
      uint32_t state = 777 + gate;
      const auto next = [&state] {
        state = state * 1664525u + 1013904223u;
        return state;
      };
      std::vector<uint16_t> activation(static_cast<size_t>(kSources) * kInput);
      for (auto& value : activation) {
        value = FloatToBf16Bits(
            static_cast<float>(next() >> 8 & 0xffff) / 16384.0f - 2.0f);
      }
      // A source of zeros and one of large values among them.
      std::fill_n(activation.begin() + 5 * kInput, kInput,
                  FloatToBf16Bits(0.0f));
      for (int i = 0; i < kInput; ++i) {
        activation[static_cast<size_t>(7) * kInput + i] =
            FloatToBf16Bits(static_cast<float>(i % 17 - 8) * 300.0f);
      }
      std::vector<float> norm(kInput);
      for (int i = 0; i < kInput; ++i) norm[i] = 0.8f + 0.001f * (i % 97);
      const size_t expert_bytes = static_cast<size_t>(channels) * kInput / 2;
      const size_t expert_scales = static_cast<size_t>(channels) * kInput / 32;
      std::vector<uint8_t> weights(kExperts * expert_bytes);
      for (auto& byte : weights) byte = static_cast<uint8_t>(next() >> 24);
      std::vector<uint16_t> scales(kExperts * expert_scales);
      for (auto& scale : scales) {
        scale = FloatToHalfBits(
            0.001f +
            0.003f * static_cast<float>(next() >> 8 & 0xffff) / 65535.0f);
      }
      // Row m of the GEMM: a source, a zero row (-1) in a block that holds
      // rows, or nothing (-2).
      std::vector<int32_t> sources(kRows, -2);
      for (int m = 0; m < 128; ++m) {
        sources[m] = m < 70 ? static_cast<int32_t>(next() >> 8) % kSources : -1;
      }
      for (int m = 0; m < 64; ++m) {
        sources[128 + m] = (m * 37 + 5) % kSources;
      }
      for (int m = 0; m < 64; ++m) {
        sources[256 + m] = m < 10 ? kSources - 1 - m : -1;
      }
      sources[3] = 5;  // the source of zeros
      sources[9] = 7;  // the large one
      const LiteRtNvidiaGemmShape shape = {kRows, kInput, kOutput, gate, 32};
      auto activation_device = Upload(activation);
      auto norm_device = Upload(norm);
      auto weights_device = Upload(weights);
      auto scales_device = Upload(scales);
      auto tile_experts = Upload(std::vector<int32_t>{0, 1, 1});
      auto row_source = Upload(sources);
      const auto* norm_scale =
          normed ? static_cast<const float*>(norm_device.get()) : nullptr;
      const auto* bytes = static_cast<const uint8_t*>(weights_device.get());
      const auto* halves = static_cast<const uint16_t*>(scales_device.get());
      LiteRtNvidiaGroupedGemmWeights grouped_weights = {
          bytes,
          bytes + static_cast<size_t>(kOutput) * kInput / 2,
          halves,
          halves + static_cast<size_t>(kOutput) * kInput / 32,
          kInput / 2,
          kInput / 32,
          expert_bytes,
          expert_scales,
          static_cast<const int32_t*>(tile_experts.get()),
          nullptr,
          nullptr,
          0,
          0,
          0,
          static_cast<const int32_t*>(row_source.get())};
      const size_t output_bytes =
          static_cast<size_t>(kRows) * kOutput * sizeof(uint16_t);

      // The rows gathered and scaled ahead of the GEMM.
      auto ahead_scale = AllocateCuda(kRows * sizeof(float));
      auto ahead_scaled = AllocateCuda(static_cast<size_t>(kRows) * kInput * 2);
      ASSERT_EQ(
          LiteRtNvidiaLaunchGemmScaleRowsNormed(
              activation_device.get(),
              static_cast<const int32_t*>(row_source.get()), kRows, kInput,
              norm_scale, 1e-6f, 0.75f, static_cast<float*>(ahead_scale.get()),
              ahead_scaled.get(), nullptr),
          cudaSuccess);
      auto ahead = AllocateCuda(output_bytes);
      ASSERT_EQ(cudaMemset(ahead.get(), 0xff, output_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &grouped_weights, ahead_scaled.get(),
                    static_cast<const float*>(ahead_scale.get()), ahead.get(),
                    nullptr),
                cudaSuccess);

      // The sources scaled once, in the tiles they start (256 rows), and
      // gathered by the GEMM.
      auto source_scale = AllocateCuda(kSources * sizeof(float));
      auto source_scaled = AllocateCuda(static_cast<size_t>(256) * kInput * 2);
      ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                    activation_device.get(), kSources, kInput, norm_scale,
                    1e-6f, 0.75f, static_cast<float*>(source_scale.get()),
                    source_scaled.get(), nullptr),
                cudaSuccess);
      grouped_weights.gather_rows = 1;
      auto gathered = AllocateCuda(output_bytes);
      ASSERT_EQ(cudaMemset(gathered.get(), 0xff, output_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &grouped_weights, source_scaled.get(),
                    static_cast<const float*>(source_scale.get()),
                    gathered.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> expected(static_cast<size_t>(kRows) * kOutput);
      std::vector<uint16_t> actual(expected.size());
      ASSERT_EQ(cudaMemcpy(expected.data(), ahead.get(), output_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(actual.data(), gathered.get(), output_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      int multiplied_rows = 0;
      for (int r = 0; r < kRows; ++r) {
        // A block without rows is skipped: its output keeps what it held.
        const bool skipped = sources[r / 64 * 64] < 0;
        for (int n = 0; n < kOutput; ++n) {
          const size_t i = static_cast<size_t>(r) * kOutput + n;
          ASSERT_EQ(actual[i], expected[i]) << "row=" << r << " channel=" << n;
          if (skipped) {
            ASSERT_EQ(actual[i], 0xffff) << "row=" << r << " channel=" << n;
          }
        }
        if (!skipped) ++multiplied_rows;
      }
      EXPECT_EQ(multiplied_rows, 128 + 64 + 64);

      // The rows with a source stored one after the other: row m's output is
      // output row targets[m], and the output's next row stays as it was.
      std::vector<int32_t> targets(kRows);
      int stored_rows = 0;
      for (int m = 0; m < kRows; ++m) {
        targets[m] = sources[m] >= 0 ? stored_rows++ : sources[m];
      }
      ASSERT_EQ(stored_rows, 70 + 64 + 10);
      auto row_target = Upload(targets);
      grouped_weights.row_target =
          static_cast<const int32_t*>(row_target.get());
      const size_t stored_bytes =
          static_cast<size_t>(stored_rows + 1) * kOutput * sizeof(uint16_t);
      for (const int host_memory : {0, 1}) {
        SCOPED_TRACE(::testing::Message() << "host_memory=" << host_memory);
        grouped_weights.host_memory = host_memory;
        auto stored = AllocateCuda(stored_bytes);
        ASSERT_EQ(cudaMemset(stored.get(), 0xff, stored_bytes), cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                      &shape, &grouped_weights, source_scaled.get(),
                      static_cast<const float*>(source_scale.get()),
                      stored.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> compact(static_cast<size_t>(stored_rows + 1) *
                                      kOutput);
        ASSERT_EQ(cudaMemcpy(compact.data(), stored.get(), stored_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (int m = 0; m < kRows; ++m) {
          if (targets[m] < 0) continue;
          for (int n = 0; n < kOutput; ++n) {
            ASSERT_EQ(compact[static_cast<size_t>(targets[m]) * kOutput + n],
                      expected[static_cast<size_t>(m) * kOutput + n])
                << "row=" << m << " channel=" << n;
          }
        }
        for (int n = 0; n < kOutput; ++n) {
          ASSERT_EQ(compact[static_cast<size_t>(stored_rows) * kOutput + n],
                    0xffff)
              << "channel=" << n;
        }
      }
      // The kernel for weights in host memory without targets: the rows with
      // a source where the GEMM has them.
      grouped_weights.row_target = nullptr;
      grouped_weights.host_memory = 1;
      ASSERT_EQ(cudaMemset(gathered.get(), 0xff, output_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &grouped_weights, source_scaled.get(),
                    static_cast<const float*>(source_scale.get()),
                    gathered.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(actual.data(), gathered.get(), output_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (int m = 0; m < kRows; ++m) {
        if (sources[m] < 0) continue;
        for (int n = 0; n < kOutput; ++n) {
          const size_t i = static_cast<size_t>(m) * kOutput + n;
          ASSERT_EQ(actual[i], expected[i]) << "row=" << m << " channel=" << n;
        }
      }

      // The gathering GEMM needs the indices, and targets need the gathering.
      grouped_weights.host_memory = 0;
      grouped_weights.row_source = nullptr;
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &grouped_weights, source_scaled.get(),
                    static_cast<const float*>(source_scale.get()),
                    gathered.get(), nullptr),
                cudaErrorInvalidValue);
      grouped_weights.row_source =
          static_cast<const int32_t*>(row_source.get());
      grouped_weights.row_target =
          static_cast<const int32_t*>(row_target.get());
      grouped_weights.gather_rows = 0;
      EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &grouped_weights, source_scaled.get(),
                    static_cast<const float*>(source_scale.get()),
                    gathered.get(), nullptr),
                cudaErrorInvalidValue);
    }
  }
}

struct HostDeleter {
  void operator()(void* pointer) const { cudaFreeHost(pointer); }
};

// Weights and scales in mapped host memory (an expert arena that did not fit
// the device) are multiplied in whole tiles by the dense GEMM's kernel, with
// the same products as the half tiles over device memory: over two experts,
// with FP16 or compact scales, every row of a half tile that holds gathered
// rows is bit-identical, and an unused tile's rows are not written.
TEST(SubbyteGemmTest, GroupedGemmOverHostMemoryMatchesDeviceMemory) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  constexpr int kRows = 384;   // three tiles
  constexpr int kInput = 832;  // 13 chunks
  constexpr int kOutput = 200;
  constexpr int kExperts = 2;
  for (int variant = 0; variant < 4; ++variant) {
    const int compact = variant / 2;
    const int gate = variant % 2 != 0 ? kLiteRtNvidiaGemmGateGeluTanh
                                      : kLiteRtNvidiaGemmGateNone;
    SCOPED_TRACE(::testing::Message()
                 << "compact=" << compact << " gate=" << gate);
    // An expert's rows: its gate projection's channels, then its up
    // projection's (an expert-major arena).
    const int channels = gate != 0 ? 2 * kOutput : kOutput;
    uint32_t state = 4343;
    const auto next = [&state] {
      state = state * 1664525u + 1013904223u;
      return state;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(kRows) * kInput);
    for (auto& value : activation) {
      value = FloatToBf16Bits(
          static_cast<float>(next() >> 8 & 0xffff) / 16384.0f - 2.0f);
    }
    const size_t expert_bytes = static_cast<size_t>(channels) * kInput / 2;
    const size_t expert_scales = static_cast<size_t>(channels) * kInput / 32;
    std::vector<uint8_t> weights(kExperts * expert_bytes);
    for (auto& byte : weights) byte = static_cast<uint8_t>(next() >> 24);
    // FP16 scales, or compact ones: a byte per block (255ths of the
    // channel's maximum) and the channels' FP16 maxima after them.
    std::vector<uint16_t> scales;
    if (compact != 0) {
      std::vector<uint8_t> bytes(kExperts * expert_scales);
      for (auto& byte : bytes) byte = static_cast<uint8_t>(1 + next() % 255);
      scales.resize(bytes.size() / 2 + kExperts * channels);
      std::memcpy(scales.data(), bytes.data(), bytes.size());
      for (size_t i = bytes.size() / 2; i < scales.size(); ++i) {
        scales[i] = FloatToHalfBits(
            0.002f +
            0.004f * static_cast<float>(next() >> 8 & 0xffff) / 65535.0f);
      }
    } else {
      scales.resize(kExperts * expert_scales);
      for (auto& scale : scales) {
        scale = FloatToHalfBits(
            0.001f +
            0.003f * static_cast<float>(next() >> 8 & 0xffff) / 65535.0f);
      }
    }
    // Tile 0: expert 1, every row gathered. Tile 1: expert 0, rows 128-167
    // gathered, 168-191 zero rows, 192-255 none (-2). Tile 2: unused.
    std::vector<int32_t> sources(kRows);
    for (int r = 0; r < kRows; ++r) {
      sources[r] = r < 168 ? r : r < 192 ? -1 : -2;
    }
    auto activation_device = Upload(activation);
    auto row_source = Upload(sources);
    auto tile_experts = Upload(std::vector<int32_t>{1, 0, -1});
    auto row_scale = AllocateCuda(kRows * sizeof(float));
    auto scaled = AllocateCuda(static_cast<size_t>(kRows) * kInput * 2);
    ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleRows(
                  activation_device.get(),
                  static_cast<const int32_t*>(row_source.get()), kRows, kInput,
                  static_cast<float*>(row_scale.get()), scaled.get(), nullptr),
              cudaSuccess);

    void* host_weights = nullptr;
    void* host_scales = nullptr;
    ASSERT_EQ(cudaHostAlloc(&host_weights, weights.size(),
                            cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    std::unique_ptr<void, HostDeleter> weights_host(host_weights);
    ASSERT_EQ(cudaHostAlloc(&host_scales, scales.size() * sizeof(uint16_t),
                            cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    std::unique_ptr<void, HostDeleter> scales_host(host_scales);
    std::memcpy(host_weights, weights.data(), weights.size());
    std::memcpy(host_scales, scales.data(), scales.size() * sizeof(uint16_t));
    void* mapped_weights = nullptr;
    void* mapped_scales = nullptr;
    ASSERT_EQ(cudaHostGetDevicePointer(&mapped_weights, host_weights, 0),
              cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&mapped_scales, host_scales, 0),
              cudaSuccess);
    auto weights_device = Upload(weights);
    auto scales_device = Upload(scales);

    const LiteRtNvidiaGemmShape shape = {kRows, kInput, kOutput, gate, 32};
    const size_t output_bytes =
        static_cast<size_t>(kRows) * kOutput * sizeof(uint16_t);
    const auto run = [&](const void* weight_base, const void* scale_base,
                         int32_t host_memory, std::vector<uint16_t>* out) {
      const auto* bytes = static_cast<const uint8_t*>(weight_base);
      const auto* halves = static_cast<const uint16_t*>(scale_base);
      const size_t up_scales = static_cast<size_t>(kOutput) * kInput / 32;
      const auto* maxima = reinterpret_cast<const uint16_t*>(
          static_cast<const uint8_t*>(scale_base) + kExperts * expert_scales);
      const LiteRtNvidiaGroupedGemmWeights grouped_weights = {
          bytes,
          bytes + static_cast<size_t>(kOutput) * kInput / 2,
          scale_base,
          compact != 0
              ? static_cast<const void*>(
                    static_cast<const uint8_t*>(scale_base) + up_scales)
              : static_cast<const void*>(halves + up_scales),
          kInput / 2,
          kInput / 32,
          expert_bytes,
          expert_scales,
          static_cast<const int32_t*>(tile_experts.get()),
          compact != 0 ? maxima : nullptr,
          compact != 0 ? maxima + kOutput : nullptr,
          compact != 0 ? 1u : 0u,
          compact != 0 ? static_cast<uint64_t>(channels) : 0u,
          compact,
          static_cast<const int32_t*>(row_source.get()),
          host_memory};
      auto output = AllocateCuda(output_bytes);
      ASSERT_EQ(cudaMemset(output.get(), 0xff, output_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &grouped_weights, scaled.get(),
                    static_cast<const float*>(row_scale.get()), output.get(),
                    nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      out->resize(static_cast<size_t>(kRows) * kOutput);
      ASSERT_EQ(cudaMemcpy(out->data(), output.get(), output_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };
    std::vector<uint16_t> device_rows;
    std::vector<uint16_t> host_rows;
    ASSERT_NO_FATAL_FAILURE(
        run(weights_device.get(), scales_device.get(), 0, &device_rows));
    ASSERT_NO_FATAL_FAILURE(run(mapped_weights, mapped_scales, 1, &host_rows));
    for (int r = 0; r < 192; ++r) {
      for (int n = 0; n < kOutput; ++n) {
        const size_t i = static_cast<size_t>(r) * kOutput + n;
        ASSERT_NE(device_rows[i], 0xffff) << "row=" << r << " channel=" << n;
        ASSERT_EQ(host_rows[i], device_rows[i])
            << "row=" << r << " channel=" << n;
      }
    }
    for (size_t i = static_cast<size_t>(256) * kOutput; i < host_rows.size();
         ++i) {
      ASSERT_EQ(host_rows[i], 0xffff) << "index=" << i;
    }
  }
}

TEST(SubbyteGemmTest, GroupedGemmSoftcapSiluHostMatchesDeviceAndReference) {
  constexpr int kExperts = 2;
  constexpr int kRows = 256;
  constexpr int kInput = 256;
  constexpr int kOutput = 64;
  uint32_t state = 0x51a7b3c9u;
  const auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  // Large activations so gate and up projections exceed 4.0 and 25.0.
  std::vector<uint16_t> activation(static_cast<size_t>(kRows) * kInput);
  for (auto& a : activation) {
    const float v =
        (static_cast<float>(next() >> 8) / 8388608.0f - 1.0f) * 16.0f;
    a = FloatToBf16Bits(v);
  }
  const size_t expert_bytes = static_cast<size_t>(2 * kOutput) * kInput / 2;
  const size_t expert_scales = static_cast<size_t>(2 * kOutput) * kInput / 32;
  std::vector<uint8_t> weights(kExperts * expert_bytes);
  for (auto& byte : weights) byte = static_cast<uint8_t>(next() >> 24);
  std::vector<uint16_t> scales(kExperts * expert_scales);
  for (auto& scale : scales) {
    scale = FloatToHalfBits(
        0.005f +
        0.015f * static_cast<float>((next() >> 8) & 0xffff) / 65535.0f);
  }
  std::vector<int32_t> sources(kRows);
  for (int r = 0; r < kRows; ++r) {
    sources[r] = r < 168 ? r : (r < 192 ? -1 : -2);
  }
  auto activation_device = Upload(activation);
  auto row_source = Upload(sources);
  auto tile_experts = Upload(std::vector<int32_t>{1, 0});
  auto row_scale = AllocateCuda(kRows * sizeof(float));
  auto scaled = AllocateCuda(static_cast<size_t>(kRows) * kInput * 2);
  ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleRows(
                activation_device.get(),
                static_cast<const int32_t*>(row_source.get()), kRows, kInput,
                static_cast<float*>(row_scale.get()), scaled.get(), nullptr),
            cudaSuccess);
  auto weights_device = Upload(weights);
  auto scales_device = Upload(scales);

  void* host_weights = nullptr;
  void* host_scales = nullptr;
  ASSERT_EQ(cudaHostAlloc(&host_weights, weights.size(),
                          cudaHostAllocMapped | cudaHostAllocPortable),
            cudaSuccess);
  std::unique_ptr<void, HostDeleter> weights_host(host_weights);
  ASSERT_EQ(cudaHostAlloc(&host_scales, scales.size() * sizeof(uint16_t),
                          cudaHostAllocMapped | cudaHostAllocPortable),
            cudaSuccess);
  std::unique_ptr<void, HostDeleter> scales_host(host_scales);
  std::memcpy(host_weights, weights.data(), weights.size());
  std::memcpy(host_scales, scales.data(), scales.size() * sizeof(uint16_t));
  void* mapped_weights = nullptr;
  void* mapped_scales = nullptr;
  ASSERT_EQ(cudaHostGetDevicePointer(&mapped_weights, host_weights, 0),
            cudaSuccess);
  ASSERT_EQ(cudaHostGetDevicePointer(&mapped_scales, host_scales, 0),
            cudaSuccess);

  const size_t output_bytes =
      static_cast<size_t>(kRows) * kOutput * sizeof(uint16_t);
  auto output = AllocateCuda(output_bytes);
  const auto make_weights = [&](const void* w_base, const void* s_base,
                                int32_t host_memory, float gate_cap,
                                float up_cap) {
    const auto* bytes = static_cast<const uint8_t*>(w_base);
    const auto* halves = static_cast<const uint16_t*>(s_base);
    const size_t up_scales = static_cast<size_t>(kOutput) * kInput / 32;
    return LiteRtNvidiaGroupedGemmWeights{
        bytes,
        bytes + static_cast<size_t>(kOutput) * kInput / 2,
        s_base,
        halves + up_scales,
        kInput / 2,
        kInput / 32,
        expert_bytes,
        expert_scales,
        static_cast<const int32_t*>(tile_experts.get()),
        nullptr,
        nullptr,
        0u,
        0u,
        0,
        static_cast<const int32_t*>(row_source.get()),
        host_memory,
        0,
        nullptr,
        0,
        /*weight_bits=*/0,
        /*centered=*/0,
        gate_cap,
        up_cap};
  };

  // Reject invalid softcaps (negative, NaN, Inf, non-SiLU).
  const LiteRtNvidiaGemmShape silu_shape = {kRows, kInput, kOutput,
                                            kLiteRtNvidiaGemmGateSilu, 32};
  const LiteRtNvidiaGemmShape gelu_shape = {kRows, kInput, kOutput,
                                            kLiteRtNvidiaGemmGateGeluTanh, 32};
  for (const auto [g_cap, u_cap] : {
           std::pair<float, float>{-1.0f, 0.0f},
           {0.0f, -2.0f},
           {std::numeric_limits<float>::quiet_NaN(), 0.0f},
           {0.0f, std::numeric_limits<float>::infinity()},
       }) {
    const auto bad = make_weights(weights_device.get(), scales_device.get(), 0,
                                  g_cap, u_cap);
    EXPECT_EQ(
        LiteRtNvidiaLaunchBf16Int4GroupedGemm(
            &silu_shape, &bad, scaled.get(),
            static_cast<const float*>(row_scale.get()), output.get(), nullptr),
        cudaErrorInvalidValue);
  }
  {
    const auto non_silu =
        make_weights(weights_device.get(), scales_device.get(), 0, 4.0f, 25.0f);
    EXPECT_EQ(
        LiteRtNvidiaLaunchBf16Int4GroupedGemm(
            &gelu_shape, &non_silu, scaled.get(),
            static_cast<const float*>(row_scale.get()), output.get(), nullptr),
        cudaErrorInvalidValue);
  }

  // Verify host-spill and device-resident paths are bit-identical and match
  // the FP32 CPU reference for both capped, one-sided, and uncapped modes.
  const auto decode_int4 = [](const uint8_t* ptr, size_t idx) -> double {
    const int nibble = (ptr[idx / 2] >> (4 * (idx % 2))) & 0xf;
    return static_cast<double>(nibble >= 8 ? nibble - 16 : nibble);
  };
  for (const auto [gate_cap, up_cap] : {std::pair<float, float>{4.0f, 25.0f},
                                        {4.0f, 0.0f},
                                        {0.0f, 25.0f},
                                        {0.0f, 0.0f}}) {
    SCOPED_TRACE(::testing::Message()
                 << "gate_softcap=" << gate_cap << " up_softcap=" << up_cap);
    const auto w_dev = make_weights(weights_device.get(), scales_device.get(),
                                    0, gate_cap, up_cap);
    const auto w_host =
        make_weights(mapped_weights, mapped_scales, 1, gate_cap, up_cap);
    std::vector<uint16_t> dev_out(static_cast<size_t>(kRows) * kOutput);
    std::vector<uint16_t> host_out(dev_out.size());
    ASSERT_EQ(cudaMemset(output.get(), 0xff, output_bytes), cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16Int4GroupedGemm(
            &silu_shape, &w_dev, scaled.get(),
            static_cast<const float*>(row_scale.get()), output.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dev_out.data(), output.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    ASSERT_EQ(cudaMemset(output.get(), 0xff, output_bytes), cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16Int4GroupedGemm(
            &silu_shape, &w_host, scaled.get(),
            static_cast<const float*>(row_scale.get()), output.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(host_out.data(), output.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (int r = 0; r < 192; ++r) {
      const int expert = r < 128 ? 1 : 0;
      const uint8_t* exp_w = weights.data() + expert * expert_bytes;
      const uint16_t* exp_s = scales.data() + expert * expert_scales;
      for (int n = 0; n < kOutput; ++n) {
        const size_t idx = static_cast<size_t>(r) * kOutput + n;
        ASSERT_EQ(host_out[idx], dev_out[idx])
            << "row=" << r << " channel=" << n;
        double g = 0.0;
        double u = 0.0;
        if (sources[r] >= 0) {
          const uint16_t* act =
              activation.data() + static_cast<size_t>(sources[r]) * kInput;
          const uint8_t* gw = exp_w + static_cast<size_t>(n) * (kInput / 2);
          const uint8_t* uw =
              exp_w + static_cast<size_t>(kOutput + n) * (kInput / 2);
          const uint16_t* gs = exp_s + static_cast<size_t>(n) * (kInput / 32);
          const uint16_t* us =
              exp_s + static_cast<size_t>(kOutput + n) * (kInput / 32);
          for (int b = 0; b < kInput / 32; ++b) {
            double gp = 0.0;
            double up = 0.0;
            for (int c = b * 32; c < (b + 1) * 32; ++c) {
              const double xv = Bf16BitsToFloat(act[c]);
              gp += xv * decode_int4(gw, c);
              up += xv * decode_int4(uw, c);
            }
            g += gp * HalfBitsToFloat(gs[b]);
            u += up * HalfBitsToFloat(us[b]);
          }
        }
        const double gc =
            gate_cap > 0.0f ? gate_cap * std::tanh(g / gate_cap) : g;
        const double uc = up_cap > 0.0f ? up_cap * std::tanh(u / up_cap) : u;
        const double ref = (gc / (1.0 + std::exp(-g))) * uc;
        const double got = Bf16BitsToFloat(dev_out[idx]);
        ASSERT_TRUE(std::isfinite(got));
        sq_err += (got - ref) * (got - ref);
        sq_ref += ref * ref;
      }
    }
    EXPECT_LE(std::sqrt(sq_err), 2e-2 * std::sqrt(sq_ref) + 1e-2)
        << "rel=" << std::sqrt(sq_err / std::max(sq_ref, 1e-30));
  }
}

void RunInt8WeightCase(const Case& test_case, bool normed = false) {
  const auto& shape = test_case.shape;
  SCOPED_TRACE(::testing::Message()
               << "rows=" << shape.rows << " input_size=" << shape.input_size
               << " output_size=" << shape.output_size
               << " kind=" << static_cast<int>(test_case.rows)
               << " scale=" << test_case.scale << " normed=" << normed);
  ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape));
  ASSERT_FALSE(LiteRtNvidiaInt8GemmSupports(&shape));
  ASSERT_EQ(LiteRtNvidiaInt8GemmWorkspaceBytes(&shape), 0u);
  const int input = shape.input_size;
  const int output = shape.output_size;
  uint32_t state = 314159265u + shape.rows * 17 + input * 31 + output;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) * input);
  for (size_t i = 0; i < activation.size(); ++i) {
    const size_t row = i / input;
    float value = next() * test_case.scale;
    if (test_case.rows == Rows::kOutliers) {
      value *= 1.0f + static_cast<float>(row % 7) * 3.0f;
      if (i % 997 == 0) value *= 40.0f;
    } else if (test_case.rows == Rows::kSparse) {
      if (row % 5 == 3 || i % 11 != 0) value = 0.0f;
    }
    activation[i] = FloatToBf16Bits(value);
  }
  std::vector<int8_t> weights(static_cast<size_t>(output) * input);
  for (auto& w : weights) {
    state = state * 1664525u + 1013904223u;
    w = static_cast<int8_t>(state >> 24);
  }
  std::vector<uint16_t> scales(output);
  for (auto& scale : scales) {
    scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(next()));
  }
  std::vector<float> norm_scale;
  CudaAllocation norm_scale_device;
  constexpr float kNormEps = 1e-6f;
  constexpr float kNormMultiplier = 0.75f;
  if (normed) {
    norm_scale.resize(input);
    for (float& s : norm_scale) {
      s = 0.5f + 0.5f * next();
    }
    norm_scale_device = Upload(norm_scale);
  }

  ASSERT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), weights.size());
  const size_t workspace_bytes = LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  auto activation_device = Upload(activation);
  auto weights_device = Upload(weights);
  auto scales_device = Upload(scales);
  const size_t output_bytes =
      static_cast<size_t>(shape.rows) * output * sizeof(uint16_t);
  auto output_device = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
  ASSERT_EQ(
      LiteRtNvidiaLaunchBf16Int8GemmNormed(
          &shape, activation_device.get(),
          normed ? static_cast<const float*>(norm_scale_device.get()) : nullptr,
          normed ? kNormEps : 0.0f, normed ? kNormMultiplier : 1.0f,
          static_cast<const uint8_t*>(weights_device.get()),
          scales_device.get(), output_device.get(), workspace.get(),
          /*stream=*/nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> actual(static_cast<size_t>(shape.rows) * output);
  ASSERT_EQ(cudaMemcpy(actual.data(), output_device.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  for (int row = 0; row < shape.rows; ++row) {
    if (row != 0 && row != 63 && row != 64 && row != 127 &&
        row != shape.rows - 128 && row != shape.rows - 1 && row % 193 != 0) {
      continue;
    }
    std::vector<double> row_x(input);
    double sum_sq = 0.0;
    for (int k = 0; k < input; ++k) {
      row_x[k] =
          Bf16BitsToFloat(activation[static_cast<size_t>(row) * input + k]);
      sum_sq += row_x[k] * row_x[k];
    }
    if (normed) {
      const double factor =
          kNormMultiplier / std::sqrt(sum_sq / input + kNormEps);
      for (int k = 0; k < input; ++k) {
        row_x[k] *= factor * norm_scale[k];
      }
    }
    double error = 0.0;
    double rounding = 0.0;
    double norm = 0.0;
    for (int n = 0; n < output; ++n) {
      const int8_t* row_w = weights.data() + static_cast<size_t>(n) * input;
      double sum = 0.0;
      for (int k = 0; k < input; ++k) {
        sum += row_x[k] * static_cast<double>(row_w[k]);
      }
      const double expected = sum * Bf16BitsToFloat(scales[n]);
      const double value =
          Bf16BitsToFloat(actual[static_cast<size_t>(row) * output + n]);
      ASSERT_TRUE(std::isfinite(value)) << "row=" << row << " channel=" << n;
      const double rounded =
          Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(expected)));
      error += (value - expected) * (value - expected);
      rounding += (rounded - expected) * (rounded - expected);
      norm += expected * expected;
    }
    if (norm == 0.0) {
      EXPECT_EQ(error, 0.0) << "row=" << row;
      continue;
    }
    EXPECT_LE(std::sqrt(error),
              1.5 * std::sqrt(rounding) + 1e-4 * std::sqrt(norm))
        << "row=" << row << " relative error " << std::sqrt(error / norm)
        << ", of rounding " << std::sqrt(rounding / norm);
  }
}

TEST(SubbyteGemmTest, Int8WeightGemmSupportsAndRejects) {
  const auto supports = [](LiteRtNvidiaGemmShape shape) {
    return LiteRtNvidiaSubbyteGemmSupports(&shape);
  };
  EXPECT_TRUE(supports({1024, 8192, 260, kLiteRtNvidiaGemmGateNone, 0, 8}));
  EXPECT_TRUE(supports({128, 64, 2, kLiteRtNvidiaGemmGateNone, 0, 8}));
  EXPECT_FALSE(supports({1024, 256, 256, kLiteRtNvidiaGemmGateSilu, 0, 8}));
  EXPECT_FALSE(supports({1024, 256, 256, kLiteRtNvidiaGemmGateNone, 32, 8}));
  EXPECT_FALSE(supports({1024, 256, 255, kLiteRtNvidiaGemmGateNone, 0, 8}));
  EXPECT_FALSE(supports({1024, 96, 256, kLiteRtNvidiaGemmGateNone, 0, 8}));
  EXPECT_FALSE(supports({64, 256, 256, kLiteRtNvidiaGemmGateNone, 0, 8}));
  EXPECT_FALSE(supports({128, 256, 256, kLiteRtNvidiaGemmGateNone, 0, 2}));
  EXPECT_FALSE(supports({128, 256, 256, kLiteRtNvidiaGemmGateNone, 0, 16}));

  const LiteRtNvidiaGemmShape w8 = {1024, 8192, 260, kLiteRtNvidiaGemmGateNone,
                                    0,    8};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&w8), 260u * 8192);
  EXPECT_GT(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&w8), 0u);
  EXPECT_FALSE(LiteRtNvidiaInt8GemmSupports(&w8));
  EXPECT_EQ(LiteRtNvidiaInt8GemmWorkspaceBytes(&w8), 0u);

  uint16_t sentinel = 0;
  uint8_t byte_sentinel = 0;
  // INT4 launcher refuses weight_bits == 8; INT8 launcher refuses weight_bits
  // != 8 and invalid tile sizes.
  EXPECT_EQ(
      LiteRtNvidiaLaunchBf16Int4Gemm(&w8, &sentinel, &byte_sentinel, &sentinel,
                                     &sentinel, &sentinel, nullptr),
      cudaErrorInvalidValue);
  const LiteRtNvidiaGemmShape w4 = {128, 256, 128, kLiteRtNvidiaGemmGateNone,
                                    0,   4};
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8GemmNormed(
                &w4, &sentinel, nullptr, 0.0f, 1.0f, &byte_sentinel, &sentinel,
                &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
                &w8, &sentinel, nullptr, 0.0f, 1.0f, &byte_sentinel, &sentinel,
                &sentinel, &sentinel, /*tile_size=*/32, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8GemmNormed(
                &w8, nullptr, nullptr, 0.0f, 1.0f, &byte_sentinel, &sentinel,
                &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
}

TEST(SubbyteGemmTest, Int8WeightGemmMatchesReference) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const Case cases[] = {
      // Small-N, large-K and full-tile projection geometries.
      {{1024, 8192, 260, kLiteRtNvidiaGemmGateNone, 0, 8},
       Rows::kUniform,
       1.0f},
      {{1024, 8192, 256, kLiteRtNvidiaGemmGateNone, 0, 8},
       Rows::kOutliers,
       1.0f},
      {{1024, 256, 8192, kLiteRtNvidiaGemmGateNone, 0, 8},
       Rows::kUniform,
       1.0f},
      {{1024, 2048, 1280, kLiteRtNvidiaGemmGateNone, 0, 8},
       Rows::kOutliers,
       1.0f},
      {{1024, 512, 2048, kLiteRtNvidiaGemmGateNone, 0, 8}, Rows::kSparse, 1.0f},
      {{1024, 2048, 640, kLiteRtNvidiaGemmGateNone, 0, 8},
       Rows::kUniform,
       1.0f},
      {{1024, 2048, 10240, kLiteRtNvidiaGemmGateNone, 0, 8},
       Rows::kUniform,
       1.0f},
      // Odd and single chunk counts, plus huge and tiny activation magnitudes.
      {{128, 64, 66, kLiteRtNvidiaGemmGateNone, 0, 8}, Rows::kUniform, 1.0f},
      {{128, 192, 130, kLiteRtNvidiaGemmGateNone, 0, 8}, Rows::kUniform, 3e6f},
      {{256, 704, 260, kLiteRtNvidiaGemmGateNone, 0, 8}, Rows::kUniform, 1e-9f},
  };
  for (const Case& c : cases) {
    ASSERT_NO_FATAL_FAILURE(RunInt8WeightCase(c));
  }
  ASSERT_NO_FATAL_FAILURE(RunInt8WeightCase(
      {{256, 256, 260, kLiteRtNvidiaGemmGateNone, 0, 8}, Rows::kOutliers, 1.0f},
      /*normed=*/true));
}

TEST(SubbyteGemmTest, Int8WeightSmallAndLargeTilesAreBitIdentical) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const LiteRtNvidiaGemmShape shapes[] = {
      {128, 192, 260, kLiteRtNvidiaGemmGateNone, 0, 8},
      {256, 512, 66, kLiteRtNvidiaGemmGateNone, 0, 8},
      {1024, 256, 512, kLiteRtNvidiaGemmGateNone, 0, 8},
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << shape.rows << " in=" << shape.input_size
                 << " out=" << shape.output_size);
    uint32_t state =
        55112233u + shape.rows + shape.input_size + shape.output_size;
    const auto next = [&]() -> float {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) *
                                     shape.input_size);
    for (auto& value : activation) {
      value = FloatToBf16Bits(next() * 2.0f);
    }
    std::vector<int8_t> weights(static_cast<size_t>(shape.output_size) *
                                shape.input_size);
    for (auto& w : weights) {
      state = state * 1664525u + 1013904223u;
      w = static_cast<int8_t>(state >> 24);
    }
    std::vector<uint16_t> scales(shape.output_size);
    for (auto& scale : scales) {
      scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(next()));
    }
    auto d_act = Upload(activation);
    auto d_weights = Upload(weights);
    auto d_scales = Upload(scales);
    const size_t out_count =
        static_cast<size_t>(shape.rows) * shape.output_size;
    auto d_small = AllocateCuda(out_count * sizeof(uint16_t));
    auto d_large = AllocateCuda(out_count * sizeof(uint16_t));
    auto workspace =
        AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));
    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
                  &shape, d_act.get(), nullptr, 0.0f, 1.0f,
                  static_cast<const uint8_t*>(d_weights.get()), d_scales.get(),
                  d_small.get(), workspace.get(), /*tile_size=*/64, nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
                  &shape, d_act.get(), nullptr, 0.0f, 1.0f,
                  static_cast<const uint8_t*>(d_weights.get()), d_scales.get(),
                  d_large.get(), workspace.get(), /*tile_size=*/128, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> small_out(out_count);
    std::vector<uint16_t> large_out(out_count);
    ASSERT_EQ(cudaMemcpy(small_out.data(), d_small.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(large_out.data(), d_large.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(small_out, large_out);
  }
}

// The operands of an INT8-weight GEMM on the device.
struct Int8WeightProduct {
  LiteRtNvidiaGemmShape shape;
  CudaAllocation activation;
  CudaAllocation weights;
  CudaAllocation scales;
  CudaAllocation workspace;
  CudaAllocation output;

  // The output of one way to launch the product
  // (LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks).
  std::vector<uint16_t> Run(int tile_size, int stream_blocks,
                            int split_k) const {
    const size_t count = static_cast<size_t>(shape.rows) * shape.output_size;
    EXPECT_EQ(cudaMemset(output.get(), 0xff, count * sizeof(uint16_t)),
              cudaSuccess);
    EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks(
                  &shape, activation.get(), nullptr, 0.0f, 1.0f,
                  static_cast<const uint8_t*>(weights.get()), scales.get(),
                  output.get(), workspace.get(), tile_size, stream_blocks,
                  split_k, /*stream=*/nullptr),
              cudaSuccess)
        << "tile_size=" << tile_size << " stream_blocks=" << stream_blocks
        << " split_k=" << split_k;
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> host(count);
    EXPECT_EQ(cudaMemcpy(host.data(), output.get(), count * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }
};

// With `exact`, activations of 0, 1 and -1 and weights in [-15, 15]: a row is
// scaled to 0.5 in magnitude, so 128 products add up to a multiple of 0.5 of
// at most 960, which FP16 holds, and the FP32 sums of those are exact in any
// order. Otherwise activations in [-2, 2) and weights in [-128, 127].
Int8WeightProduct MakeInt8WeightProduct(const LiteRtNvidiaGemmShape& shape,
                                        bool exact) {
  uint32_t state =
      55112233u + shape.rows + shape.input_size + shape.output_size;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  };
  std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) *
                                   shape.input_size);
  for (auto& value : activation) {
    const float x = next();
    value = FloatToBf16Bits(
        exact ? (x > 0.75f ? 1.0f : x < -0.75f ? -1.0f : 0.0f) : x * 2.0f);
  }
  std::vector<int8_t> weights(static_cast<size_t>(shape.output_size) *
                              shape.input_size);
  for (auto& w : weights) {
    state = state * 1664525u + 1013904223u;
    const int8_t value = static_cast<int8_t>(state >> 24);
    w = exact ? static_cast<int8_t>(value % 16) : value;
  }
  std::vector<uint16_t> scales(shape.output_size);
  for (auto& scale : scales) {
    scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(next()));
  }
  Int8WeightProduct product;
  product.shape = shape;
  product.activation = Upload(activation);
  product.weights = Upload(weights);
  product.scales = Upload(scales);
  product.workspace =
      AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));
  product.output = AllocateCuda(static_cast<size_t>(shape.rows) *
                                shape.output_size * sizeof(uint16_t));
  return product;
}

// Blocks that walk whole tiles store what the 2-D grid of 128x128 tiles
// stores, for every tile size and block count: fewer blocks than tiles, as
// many, and more. The shapes have a tail of channels, an odd count of chunks,
// a single chunk, and channels that the tile of 136 weight rows covers with
// fewer tiles.
TEST(SubbyteGemmTest, Int8WeightBlocksOverWholeTilesAreBitIdentical) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const LiteRtNvidiaGemmShape shapes[] = {
      {128, 192, 260, kLiteRtNvidiaGemmGateNone, 0, 8},
      {256, 512, 66, kLiteRtNvidiaGemmGateNone, 0, 8},
      {1024, 256, 512, kLiteRtNvidiaGemmGateNone, 0, 8},
      {256, 320, 1032, kLiteRtNvidiaGemmGateNone, 0, 8},
      {128, 64, 130, kLiteRtNvidiaGemmGateNone, 0, 8},
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << shape.rows << " in=" << shape.input_size
                 << " out=" << shape.output_size);
    const Int8WeightProduct product =
        MakeInt8WeightProduct(shape, /*exact=*/false);
    const std::vector<uint16_t> grid = product.Run(128, 0, 0);
    const int tiles = shape.rows / 128 * ((shape.output_size + 127) / 128);
    EXPECT_EQ(product.Run(64, 0, 0), grid);
    EXPECT_EQ(product.Run(136, 0, 0), grid);
    for (const int blocks : {1, 3, tiles, tiles + 7}) {
      EXPECT_EQ(product.Run(128, blocks, 0), grid) << "blocks=" << blocks;
    }
    EXPECT_EQ(product.Run(64, 5, 0), grid);
    EXPECT_EQ(product.Run(136, 2, 0), grid);
  }
}

// Stream-K adds the FP32 sums of a tile's blocks of 128 input dims in another
// grouping than the grid. On operands whose sums are exact it stores what the
// grid stores, for both tiles and every block count: a block per tile and
// fewer, parts that end inside a tile, a block per 128 input dims, and more
// blocks than there are blocks of 128 input dims.
TEST(SubbyteGemmTest, Int8WeightStreamKIsBitIdenticalForExactSums) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  struct StreamCase {
    LiteRtNvidiaGemmShape shape;
    std::vector<int> blocks;
  };
  const StreamCase cases[] = {
      // 6 tiles of 128 columns or 4 of 136, 16 blocks of 128 input dims each.
      {{256, 2048, 260, kLiteRtNvidiaGemmGateNone, 0, 8},
       {2, 3, 7, 61, 64, 96, 105, 176}},
      // 11 chunks: the last block of 128 input dims holds one chunk.
      {{128, 704, 130, kLiteRtNvidiaGemmGateNone, 0, 8}, {2, 5, 6, 12, 13, 30}},
      // Two blocks of 128 input dims per tile.
      {{1024, 256, 136, kLiteRtNvidiaGemmGateNone, 0, 8}, {3, 16, 31, 40}},
  };
  for (const StreamCase& stream_case : cases) {
    const LiteRtNvidiaGemmShape& shape = stream_case.shape;
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << shape.rows << " in=" << shape.input_size
                 << " out=" << shape.output_size);
    ASSERT_GT(LiteRtNvidiaInt8WeightGemmPartBytes(&shape), 0u);
    const Int8WeightProduct product =
        MakeInt8WeightProduct(shape, /*exact=*/true);
    const std::vector<uint16_t> grid = product.Run(128, 0, 0);
    // The operands must not make every output zero.
    ASSERT_GT(std::count_if(grid.begin(), grid.end(),
                            [](uint16_t bits) { return (bits & 0x7fff) != 0; }),
              static_cast<ptrdiff_t>(grid.size() / 2));
    for (const int tile_size : {128, 136}) {
      for (const int blocks : stream_case.blocks) {
        EXPECT_EQ(product.Run(tile_size, blocks, 1), grid)
            << "tile_size=" << tile_size << " blocks=" << blocks;
      }
    }
  }
}

struct ScopedInt8WeightGemmStream {
  explicit ScopedInt8WeightGemmStream(int32_t mode) {
    LiteRtNvidiaSetInt8WeightGemmStream(mode);
  }
  ~ScopedInt8WeightGemmStream() { LiteRtNvidiaSetInt8WeightGemmStream(-1); }
};

// On operands whose FP32 sums round, Stream-K stays within one BF16 step of
// the grid, on few outputs: the HyperConnection down projection of Qwen 4.
TEST(SubbyteGemmTest, Int8WeightStreamKStaysWithinOutputRounding) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const LiteRtNvidiaGemmShape shape = {1024, 8192, 260,
                                       kLiteRtNvidiaGemmGateNone, 0, 8};
  const Int8WeightProduct product =
      MakeInt8WeightProduct(shape, /*exact=*/false);
  const std::vector<uint16_t> grid = product.Run(128, 0, 0);
  const struct {
    int tile_size;
    int blocks;
  } launches[] = {{128, 128}, {136, 128}, {136, 84}, {136, 176}};
  for (const auto& launch : launches) {
    SCOPED_TRACE(::testing::Message() << "tile_size=" << launch.tile_size
                                      << " blocks=" << launch.blocks);
    const std::vector<uint16_t> split =
        product.Run(launch.tile_size, launch.blocks, 1);
    ASSERT_EQ(split.size(), grid.size());
    size_t differing = 0;
    for (size_t i = 0; i < grid.size(); ++i) {
      if (split[i] == grid[i]) continue;
      ++differing;
      const float a = Bf16BitsToFloat(split[i]);
      const float b = Bf16BitsToFloat(grid[i]);
      // BF16 keeps 8 significant bits: neighbors are 2^-7 apart at most.
      ASSERT_LE(std::fabs(a - b),
                std::max(std::fabs(a), std::fabs(b)) * 0.0078125f)
          << "index " << i;
    }
    EXPECT_LE(differing, grid.size() / 1000);
  }
  // The launch's own choice with Stream-K on: the same bound.
  std::vector<uint16_t> split;
  {
    ScopedInt8WeightGemmStream guard(1);
    split = product.Run(0, 0, 0);
  }
  ASSERT_EQ(split.size(), grid.size());
  for (size_t i = 0; i < grid.size(); ++i) {
    if (split[i] == grid[i]) continue;
    const float a = Bf16BitsToFloat(split[i]);
    const float b = Bf16BitsToFloat(grid[i]);
    ASSERT_LE(std::fabs(a - b),
              std::max(std::fabs(a), std::fabs(b)) * 0.0078125f)
        << "index " << i;
  }
}

// The launch's own choice stores what the grid stores when
// LITERT_NVIDIA_INT8_GEMM_STREAM, here through its override, keeps the grids
// (0) or whole tiles per block (2): a product that Stream-K would split, one
// with more tiles than multiprocessors, and one between the two.
TEST(SubbyteGemmTest, Int8WeightStreamSwitchKeepsOutputs) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const LiteRtNvidiaGemmShape shapes[] = {
      {256, 2048, 260, kLiteRtNvidiaGemmGateNone, 0, 8},
      {1024, 256, 8192, kLiteRtNvidiaGemmGateNone, 0, 8},
      {1024, 512, 1280, kLiteRtNvidiaGemmGateNone, 0, 8},
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << shape.rows << " in=" << shape.input_size
                 << " out=" << shape.output_size);
    const Int8WeightProduct product =
        MakeInt8WeightProduct(shape, /*exact=*/false);
    const std::vector<uint16_t> grid = product.Run(128, 0, 0);
    for (const int mode : {0, 2}) {
      ScopedInt8WeightGemmStream guard(mode);
      EXPECT_EQ(product.Run(0, 0, 0), grid) << "mode=" << mode;
    }
  }
}

// Without an environment override, the launch's own choice uses Stream-K
// (mode 1) on a shape that Stream-K splits, and demonstrably differs from the
// 2-D grid launch on GPUs with enough multiprocessors to split the shape.
TEST(SubbyteGemmTest, Int8WeightDefaultUsesStreamK) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const char* stream = std::getenv("LITERT_NVIDIA_INT8_GEMM_STREAM");
  const char* split = std::getenv("LITERT_NVIDIA_INT8_GEMM_STREAM_K");
  if ((stream != nullptr && std::strcmp(stream, "0") == 0) ||
      (split != nullptr && std::strcmp(split, "0") == 0)) {
    GTEST_SKIP() << "Stream-K disabled by environment variable.";
  }
  const LiteRtNvidiaGemmShape shape = {1024, 8192, 260,
                                       kLiteRtNvidiaGemmGateNone, 0, 8};
  ASSERT_GT(LiteRtNvidiaInt8WeightGemmPartBytes(&shape), 0u);
  const Int8WeightProduct product =
      MakeInt8WeightProduct(shape, /*exact=*/false);
  LiteRtNvidiaSetInt8WeightGemmStream(-1);
  const std::vector<uint16_t> default_out = product.Run(0, 0, 0);
  std::vector<uint16_t> split_out;
  {
    ScopedInt8WeightGemmStream guard(1);
    split_out = product.Run(0, 0, 0);
  }
  EXPECT_EQ(default_out, split_out);

  int device = 0;
  int sms = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
            cudaSuccess);
  const int blocks = std::min(sms, 176);
  // 16 wide tiles: Stream-K triggers whenever 16 <= blocks * 2 / 3 (blocks >= 24).
  if (blocks >= 24) {
    // Construct row 0, channel 0 so sequential FP32 addition cancels to 0 while
    // Stream-K regrouping preserves the small middle terms:
    //   block 0:   128 * 0.5 * 127 = +8128 (ulp = 2^-11, half ulp = 2^-12)
    //   blocks 1..62: 2^-13 each (< half ulp, swallowed sequentially, >= 1 ulp
    //                 once grouped in a separate Stream-K partial sum)
    //   block 63:  128 * (-0.5) * 127 = -8128
    std::vector<uint16_t> act(
        static_cast<size_t>(shape.rows) * shape.input_size, 0);
    std::vector<int8_t> weights(
        static_cast<size_t>(shape.output_size) * shape.input_size, 0);
    std::vector<uint16_t> scales(shape.output_size, FloatToBf16Bits(1.0f));
    const uint16_t one_bf16 = FloatToBf16Bits(1.0f);
    const uint16_t neg_one_bf16 = FloatToBf16Bits(-1.0f);
    const uint16_t tiny_bf16 = FloatToBf16Bits(std::ldexp(1.0f, -12));
    for (int k = 0; k < 128; ++k) {
      act[k] = one_bf16;
      weights[k] = 127;
      act[63 * 128 + k] = neg_one_bf16;
      weights[63 * 128 + k] = 127;
    }
    for (int b = 1; b < 63; ++b) {
      act[b * 128] = tiny_bf16;
      weights[b * 128] = 1;
    }
    Int8WeightProduct cancel;
    cancel.shape = shape;
    cancel.activation = Upload(act);
    cancel.weights = Upload(weights);
    cancel.scales = Upload(scales);
    const size_t total_ws = LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape);
    const size_t part_bytes = LiteRtNvidiaInt8WeightGemmPartBytes(&shape);
    const size_t parts_offset = total_ws - part_bytes;
    cancel.workspace = AllocateCuda(total_ws);
    cancel.output = AllocateCuda(static_cast<size_t>(shape.rows) *
                                 shape.output_size * sizeof(uint16_t));

    // Verify grid leaves parts workspace untouched and cancels to 0.
    ASSERT_EQ(cudaMemset(static_cast<char*>(cancel.workspace.get()) +
                             parts_offset,
                         0x5a, part_bytes),
              cudaSuccess);
    const std::vector<uint16_t> grid_cancel = cancel.Run(128, 0, 0);
    std::vector<uint8_t> parts_probe(4096);
    ASSERT_EQ(cudaMemcpy(parts_probe.data(),
                         static_cast<const char*>(cancel.workspace.get()) +
                             parts_offset,
                         parts_probe.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(std::all_of(parts_probe.begin(), parts_probe.end(),
                            [](uint8_t b) { return b == 0x5a; }));
    EXPECT_EQ(Bf16BitsToFloat(grid_cancel[0]), 0.0f);

    // Verify default launch writes parts workspace, equals explicit Stream-K,
    // and produces a nonzero result that differs from the 2-D grid.
    LiteRtNvidiaSetInt8WeightGemmStream(-1);
    const std::vector<uint16_t> default_cancel = cancel.Run(0, 0, 0);
    ASSERT_EQ(cudaMemcpy(parts_probe.data(),
                         static_cast<const char*>(cancel.workspace.get()) +
                             parts_offset,
                         parts_probe.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(std::any_of(parts_probe.begin(), parts_probe.end(),
                            [](uint8_t b) { return b != 0x5a; }));
    const std::vector<uint16_t> explicit_cancel = cancel.Run(136, blocks, 1);
    EXPECT_EQ(default_cancel, explicit_cancel);
    EXPECT_NE(default_cancel[0], grid_cancel[0]);
    EXPECT_GT(Bf16BitsToFloat(default_cancel[0]), 0.0f);
  }
}

TEST(SubbyteGemmTest, Int8WeightStreamKPartBytesAndRejects) {
  const LiteRtNvidiaGemmShape down = {1024, 8192, 260,
                                      kLiteRtNvidiaGemmGateNone, 0, 8};
  const LiteRtNvidiaGemmShape gate_up = {1024, 2048, 1280,
                                         kLiteRtNvidiaGemmGateNone, 0, 8};
  const LiteRtNvidiaGemmShape up = {1024, 256, 8192,
                                    kLiteRtNvidiaGemmGateNone, 0, 8};
  const LiteRtNvidiaGemmShape one_chunk = {1024, 64, 260,
                                           kLiteRtNvidiaGemmGateNone, 0, 8};
  const LiteRtNvidiaGemmShape int4 = {1024, 8192, 260,
                                      kLiteRtNvidiaGemmGateNone, 0, 4};
  // A slot per block, 176 at most, and per tile: 16 tiles of 136 weight rows
  // (17 vectors of 16 bytes per thread), 80 tiles of 128 (16 vectors).
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmPartBytes(&down),
            (176u + 16u) * 17u * 256u * 16u);
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmPartBytes(&gate_up),
            (176u + 80u) * 16u * 256u * 16u);
  // Tiles for every block, one chunk, INT4 weights: no Stream-K.
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmPartBytes(&up), 0u);
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmPartBytes(&one_chunk), 0u);
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmPartBytes(&int4), 0u);
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmPartBytes(nullptr), 0u);
  // The parts follow the row scales and the scaled rows.
  const size_t rows_bytes = 4096u + 1024u * 8192u * 2u;
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&down),
            rows_bytes + LiteRtNvidiaInt8WeightGemmPartBytes(&down));
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&int4), rows_bytes);

  uint16_t sentinel = 0;
  uint8_t byte_sentinel = 0;
  const auto launch = [&](const LiteRtNvidiaGemmShape& shape, int tile_size,
                          int stream_blocks, int split_k) {
    return LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks(
        &shape, &sentinel, nullptr, 0.0f, 1.0f, &byte_sentinel, &sentinel,
        &sentinel, &sentinel, tile_size, stream_blocks, split_k, nullptr);
  };
  // No such tile, blocks for the launch's own choice, Stream-K on the small
  // tile or on the grid, parts that the workspace has no room for, a negative
  // block count, and 2-D grids that exceed CUDA's gridDim.y limit (65535).
  EXPECT_EQ(launch(down, 32, 0, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(down, 0, 128, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(down, 0, 0, 1), cudaErrorInvalidValue);
  EXPECT_EQ(launch(down, 64, 128, 1), cudaErrorInvalidValue);
  EXPECT_EQ(launch(down, 128, 0, 1), cudaErrorInvalidValue);
  EXPECT_EQ(launch(up, 128, 128, 1), cudaErrorInvalidValue);
  EXPECT_EQ(launch(down, 136, 100000, 1), cudaErrorInvalidValue);
  EXPECT_EQ(launch(down, 128, -1, 0), cudaErrorInvalidValue);
  const LiteRtNvidiaGemmShape too_wide = {128, 128, 65536 * 128,
                                          kLiteRtNvidiaGemmGateNone, 0, 8};
  EXPECT_EQ(launch(too_wide, 128, 0, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(too_wide, 64, 0, 0), cudaErrorInvalidValue);
  {
    ScopedInt8WeightGemmStream guard(0);
    EXPECT_EQ(launch(too_wide, 0, 0, 0), cudaErrorInvalidValue);
  }
  // Column tile endpoints that would exceed INT32_MAX (e.g. N = 2,147,483,646
  // with tile 136, where n0 + kMainCols would overflow 32-bit int).
  const LiteRtNvidiaGemmShape near_int_max = {128, 64, 2147483646,
                                              kLiteRtNvidiaGemmGateNone, 0, 8};
  EXPECT_EQ(launch(near_int_max, 136, 128, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(near_int_max, 128, 128, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(near_int_max, 64, 128, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(near_int_max, 0, 0, 0), cudaErrorInvalidValue);
  const LiteRtNvidiaGemmShape past_large_bound = {
      128, 64, 2147483522, kLiteRtNvidiaGemmGateNone, 0, 8};
  EXPECT_EQ(launch(past_large_bound, 136, 128, 0), cudaErrorInvalidValue);
  EXPECT_EQ(launch(past_large_bound, 128, 128, 0), cudaErrorInvalidValue);
  const LiteRtNvidiaGemmShape past_small_bound = {
      128, 64, 2147483586, kLiteRtNvidiaGemmGateNone, 0, 8};
  EXPECT_EQ(launch(past_small_bound, 64, 128, 0), cudaErrorInvalidValue);
}

TEST(SubbyteGemmTest, Int8WeightWorkspaceRowRangeBoundsNonMonotonicSplit) {
  // With K=512, N=2048: 1024 rows has 128 tiles (> 176*2/3), so PartBytes == 0,
  // while 512..896 rows qualify for Stream-K parts and need more workspace.
  const LiteRtNvidiaGemmShape max_shape = {1024, 512, 2048,
                                           kLiteRtNvidiaGemmGateNone, 0, 8};
  const LiteRtNvidiaGemmShape mid_shape = {512, 512, 2048,
                                           kLiteRtNvidiaGemmGateNone, 0, 8};
  const LiteRtNvidiaGemmShape peak_shape = {896, 512, 2048,
                                            kLiteRtNvidiaGemmGateNone, 0, 8};
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmPartBytes(&max_shape), 0u);
  EXPECT_GT(LiteRtNvidiaInt8WeightGemmPartBytes(&mid_shape), 0u);
  EXPECT_GT(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&mid_shape),
            LiteRtNvidiaSubbyteGemmWorkspaceBytes(&max_shape));

  const size_t dynamic_ws =
      LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(128, &max_shape);
  EXPECT_EQ(dynamic_ws, LiteRtNvidiaSubbyteGemmWorkspaceBytes(&peak_shape));
  for (int32_t rows = 128; rows <= 1024; rows += 128) {
    LiteRtNvidiaGemmShape s = max_shape;
    s.rows = rows;
    EXPECT_GE(dynamic_ws, LiteRtNvidiaSubbyteGemmWorkspaceBytes(&s))
        << "rows=" << rows;
  }
  // A static [1024, 1024] profile adds no Stream-K overhead.
  EXPECT_EQ(
      LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(1024, &max_shape),
      LiteRtNvidiaSubbyteGemmWorkspaceBytes(&max_shape));
  // Non-multiple-of-128 profile bounds round inward to supported multiples.
  LiteRtNvidiaGemmShape unaligned_max = max_shape;
  unaligned_max.rows = 1000;
  EXPECT_EQ(
      LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(1, &unaligned_max),
      LiteRtNvidiaSubbyteGemmWorkspaceBytes(&peak_shape));
  // Invalid ranges or non-INT8 shapes return 0.
  EXPECT_EQ(
      LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(2048, &max_shape),
      0u);
  EXPECT_EQ(LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(128, nullptr),
            0u);
}

TEST(SubbyteGemmTest, Int8WeightNoSplitMatchesGridWithoutWritingParts) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const LiteRtNvidiaGemmShape shape = {1024, 8192, 260,
                                       kLiteRtNvidiaGemmGateNone, 0, 8};
  ASSERT_GT(LiteRtNvidiaInt8WeightGemmPartBytes(&shape), 0u);
  const Int8WeightProduct product =
      MakeInt8WeightProduct(shape, /*exact=*/false);
  const std::vector<uint16_t> grid = product.Run(128, 0, 0);

  const size_t legacy_ws =
      LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape) -
      LiteRtNvidiaInt8WeightGemmPartBytes(&shape);
  constexpr size_t kCanaryBytes = 65536;
  auto workspace = AllocateCuda(legacy_ws + kCanaryBytes);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(static_cast<char*>(workspace.get()) + legacy_ws, 0x5a,
                       kCanaryBytes),
            cudaSuccess);
  const size_t count = static_cast<size_t>(shape.rows) * shape.output_size;
  ASSERT_EQ(cudaMemset(product.output.get(), 0xff, count * sizeof(uint16_t)),
            cudaSuccess);
  cudaError_t status = cudaSuccess;
  {
    ScopedInt8WeightGemmStream guard(1);
    status = LiteRtNvidiaLaunchBf16Int8GemmNormedNoSplit(
        &shape, product.activation.get(), nullptr, 0.0f, 1.0f,
        static_cast<const uint8_t*>(product.weights.get()),
        product.scales.get(), product.output.get(), workspace.get(),
        /*stream=*/nullptr);
  }
  ASSERT_EQ(status, cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> actual(count);
  ASSERT_EQ(cudaMemcpy(actual.data(), product.output.get(),
                       count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(actual, grid);

  std::vector<uint8_t> canary(kCanaryBytes);
  ASSERT_EQ(cudaMemcpy(canary.data(),
                       static_cast<const char*>(workspace.get()) + legacy_ws,
                       kCanaryBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_TRUE(std::all_of(canary.begin(), canary.end(),
                          [](uint8_t b) { return b == 0x5a; }));
}

// Valid-row-group gating and compact 64-row expert tiles in the grouped GEMM
// against the dense GEMM: covers every valid-group count 1..4 (1, 16, 17, 32,
// 33, 48, 49, 64 active rows), non-contiguous -1 gaps, a zero row carrying a
// valid row_target, odd active tile counts padded to a multiple of 128 rows,
// both 64-row and 128-row tile indexing, all gate modes, and both null and
// compact row_target outputs.
TEST(SubbyteGemmTest, GroupedGemmRowGatingAndCompactTilesMatchDense) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  constexpr int kSources = 128;
  constexpr int kBlocks = 12;  // 11 active blocks + 1 unused trailing block
  constexpr int kRows = kBlocks * kLiteRtNvidiaGroupedGemmBlockRows;  // 768
  constexpr int kInput = 832;   // 13 chunks (odd)
  constexpr int kOutput = 200;  // partial trailing column tile
  constexpr int kExperts = 4;

  // Argument validation for grouped_tile_rows and tile_experts.
  {
    uint8_t dummy_u8 = 0;
    uint16_t dummy_u16 = 0;
    float dummy_f = 1.0f;
    int32_t dummy_i32 = 0;
    const LiteRtNvidiaGemmShape shape = {128, 128, 64,
                                         kLiteRtNvidiaGemmGateNone, 32};
    LiteRtNvidiaGroupedGemmWeights w = {};
    w.gate = &dummy_u8;
    w.gate_scales = &dummy_u16;
    w.channel_stride = 64;
    w.scale_channel_stride = 4;
    w.tile_experts = &dummy_i32;
    w.grouped_tile_rows = 32;
    EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                  &shape, &w, &dummy_u16, &dummy_f, &dummy_u16, nullptr),
              cudaErrorInvalidValue);
    w.grouped_tile_rows = 256;
    EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                  &shape, &w, &dummy_u16, &dummy_f, &dummy_u16, nullptr),
              cudaErrorInvalidValue);
    w.grouped_tile_rows = kLiteRtNvidiaGroupedGemmBlockRows;
    w.host_memory = 1;
    EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                  &shape, &w, &dummy_u16, &dummy_f, &dummy_u16, nullptr),
              cudaErrorInvalidValue);
    w.host_memory = 0;
    w.tile_experts = nullptr;
    EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                  &shape, &w, &dummy_u16, &dummy_f, &dummy_u16, nullptr),
              cudaErrorInvalidValue);
  }

  for (const int gate :
       {kLiteRtNvidiaGemmGateNone, kLiteRtNvidiaGemmGateGeluTanh,
        kLiteRtNvidiaGemmGateSilu}) {
    const int channels = gate != 0 ? 2 * kOutput : kOutput;
    uint32_t state = 9187u + static_cast<uint32_t>(gate) * 101u;
    const auto next = [&state] {
      state = state * 1664525u + 1013904223u;
      return state;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(kSources) * kInput);
    for (auto& value : activation) {
      value = FloatToBf16Bits(
          static_cast<float>((next() >> 8) & 0xffff) / 16384.0f - 2.0f);
    }
    const size_t expert_bytes = static_cast<size_t>(channels) * kInput / 2;
    const size_t expert_scales = static_cast<size_t>(channels) * kInput / 32;
    std::vector<uint8_t> weights(kExperts * expert_bytes);
    for (auto& byte : weights) byte = static_cast<uint8_t>(next() >> 24);
    std::vector<uint16_t> scales(kExperts * expert_scales);
    for (auto& scale : scales) {
      scale = FloatToHalfBits(
          0.001f +
          0.003f * static_cast<float>((next() >> 8) & 0xffff) / 65535.0f);
    }

    auto activation_device = Upload(activation);
    auto weights_device = Upload(weights);
    auto scales_device = Upload(scales);

    // Dense reference for each expert over the 128 source rows.
    const LiteRtNvidiaGemmShape dense_shape = {kSources, kInput, kOutput, gate,
                                               32};
    auto dense_ws =
        AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&dense_shape));
    const size_t dense_out_bytes =
        static_cast<size_t>(kSources) * kOutput * sizeof(uint16_t);
    auto dense_out = AllocateCuda(dense_out_bytes);
    std::vector<std::vector<uint16_t>> dense_ref(
        kExperts,
        std::vector<uint16_t>(static_cast<size_t>(kSources) * kOutput));
    for (int e = 0; e < kExperts; ++e) {
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4Gemm(
                    &dense_shape, activation_device.get(),
                    static_cast<const uint8_t*>(weights_device.get()) +
                        e * expert_bytes,
                    static_cast<const uint16_t*>(scales_device.get()) +
                        e * expert_scales,
                    dense_out.get(), dense_ws.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(dense_ref[e].data(), dense_out.get(),
                           dense_out_bytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
    }

    // Build row_source covering valid_groups 1..4, a non-contiguous -1 gap,
    // a sparse block for target-on-zero testing, an odd 11th active block,
    // and an unused 12th block.
    std::vector<int32_t> sources(kRows, -1);
    const int prefix_counts[8] = {1, 16, 17, 32, 33, 48, 49, 64};
    for (int b = 0; b < 8; ++b) {
      for (int r = 0; r < prefix_counts[b]; ++r) {
        sources[b * 64 + r] = (b * 19 + r * 7 + 3) % kSources;
      }
    }
    // Block 8: non-contiguous -1 gap across rg=1 (rows 16..31) with active
    // row 40 in rg=2 and zero rows in rg=3.
    sources[8 * 64 + 0] = 11;
    sources[8 * 64 + 5] = 29;
    sources[8 * 64 + 40] = 73;
    // Block 9: active rows in rg=0 only; target-mode test assigns a target to
    // zero row 50 (in rg=3).
    for (int r = 0; r < 4; ++r) sources[9 * 64 + r] = 90 + r;
    // Block 10: odd 11th active block (7 active rows, valid_groups = 1).
    for (int r = 0; r < 7; ++r) sources[10 * 64 + r] = (r * 13 + 2) % kSources;
    // Block 11: unused trailing padding block.
    for (int r = 0; r < 64; ++r) sources[11 * 64 + r] = -2;

    auto row_source_device = Upload(sources);
    auto ahead_scale = AllocateCuda(kRows * sizeof(float));
    auto ahead_scaled = AllocateCuda(static_cast<size_t>(kRows) * kInput * 2);
    ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleRows(
                  activation_device.get(),
                  static_cast<const int32_t*>(row_source_device.get()), kRows,
                  kInput, static_cast<float*>(ahead_scale.get()),
                  ahead_scaled.get(), nullptr),
              cudaSuccess);

    auto source_scale = AllocateCuda(kSources * sizeof(float));
    auto source_scaled =
        AllocateCuda(static_cast<size_t>(kSources) * kInput * 2);
    ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                  activation_device.get(), kSources, kInput, nullptr, 0.0f,
                  1.0f, static_cast<float*>(source_scale.get()),
                  source_scaled.get(), nullptr),
              cudaSuccess);

    // Compact row_target: all active rows plus zero row 50 of block 9.
    std::vector<int32_t> targets(kRows, -1);
    int stored_rows = 0;
    for (int m = 0; m < kRows; ++m) {
      if (sources[m] >= 0 || m == 9 * 64 + 50) {
        targets[m] = stored_rows++;
      } else if (sources[m] == -2) {
        targets[m] = -2;
      }
    }
    auto row_target_device = Upload(targets);

    const std::vector<int32_t> tile_experts_64 = {0, 1, 2, 3, 1, 2,
                                                  3, 0, 2, 3, 1, -1};
    const std::vector<int32_t> tile_experts_128 = {0, 1, 2, 3, 0, 1};
    auto tile_experts_64_dev = Upload(tile_experts_64);
    auto tile_experts_128_dev = Upload(tile_experts_128);

    const auto* w_bytes = static_cast<const uint8_t*>(weights_device.get());
    const auto* s_halves = static_cast<const uint16_t*>(scales_device.get());
    const LiteRtNvidiaGemmShape shape = {kRows, kInput, kOutput, gate, 32};
    const size_t full_out_bytes =
        static_cast<size_t>(kRows) * kOutput * sizeof(uint16_t);
    const size_t target_out_bytes =
        static_cast<size_t>(stored_rows + 1) * kOutput * sizeof(uint16_t);

    for (const int32_t tile_rows : {kLiteRtNvidiaGroupedGemmBlockRows, 128}) {
      const auto expert_of_block = [&](int b) {
        return tile_rows == kLiteRtNvidiaGroupedGemmBlockRows
                   ? tile_experts_64[b]
                   : tile_experts_128[b / 2];
      };
      for (const int gather : {0, 1}) {
        for (const bool with_target : {false, true}) {
          if (with_target && gather == 0) continue;
          SCOPED_TRACE(::testing::Message() << "gate=" << gate << " tile_rows="
                                            << tile_rows << " gather=" << gather
                                            << " with_target=" << with_target);
          const LiteRtNvidiaGroupedGemmWeights grouped_weights = {
              w_bytes,
              w_bytes + static_cast<size_t>(kOutput) * kInput / 2,
              s_halves,
              s_halves + static_cast<size_t>(kOutput) * kInput / 32,
              kInput / 2,
              kInput / 32,
              expert_bytes,
              expert_scales,
              static_cast<const int32_t*>(
                  tile_rows == kLiteRtNvidiaGroupedGemmBlockRows
                      ? tile_experts_64_dev.get()
                      : tile_experts_128_dev.get()),
              nullptr,
              nullptr,
              0,
              0,
              0,
              static_cast<const int32_t*>(row_source_device.get()),
              /*host_memory=*/0,
              gather,
              with_target ? static_cast<const int32_t*>(row_target_device.get())
                          : nullptr,
              tile_rows};
          const size_t out_bytes =
              with_target ? target_out_bytes : full_out_bytes;
          auto out_device = AllocateCuda(out_bytes);
          ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
          ASSERT_EQ(
              LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                  &shape, &grouped_weights,
                  gather != 0 ? source_scaled.get() : ahead_scaled.get(),
                  static_cast<const float*>(gather != 0 ? source_scale.get()
                                                        : ahead_scale.get()),
                  out_device.get(), nullptr),
              cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          std::vector<uint16_t> actual(out_bytes / sizeof(uint16_t));
          ASSERT_EQ(cudaMemcpy(actual.data(), out_device.get(), out_bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          if (with_target) {
            for (int m = 0; m < kRows; ++m) {
              if (targets[m] < 0) continue;
              const int e = expert_of_block(m / 64);
              ASSERT_GE(e, 0);
              for (int n = 0; n < kOutput; ++n) {
                const uint16_t want =
                    sources[m] >= 0
                        ? dense_ref[e]
                                   [static_cast<size_t>(sources[m]) * kOutput +
                                    n]
                        : uint16_t{0};
                ASSERT_EQ(actual[static_cast<size_t>(targets[m]) * kOutput + n],
                          want)
                    << "row=" << m << " target=" << targets[m]
                    << " channel=" << n;
              }
            }
            for (int n = 0; n < kOutput; ++n) {
              ASSERT_EQ(actual[static_cast<size_t>(stored_rows) * kOutput + n],
                        0xffffu)
                  << "sentinel overwritten at channel=" << n;
            }
          } else {
            for (int m = 0; m < kRows; ++m) {
              const int b = m / 64;
              const int e = expert_of_block(b);
              const bool skipped = e < 0 || sources[b * 64] < 0;
              for (int n = 0; n < kOutput; ++n) {
                const uint16_t got =
                    actual[static_cast<size_t>(m) * kOutput + n];
                if (skipped) {
                  ASSERT_EQ(got, 0xffffu) << "row=" << m << " channel=" << n;
                } else if (sources[m] < 0) {
                  ASSERT_EQ(got, 0x0000u) << "row=" << m << " channel=" << n;
                } else {
                  const uint16_t want =
                      dense_ref[e]
                               [static_cast<size_t>(sources[m]) * kOutput + n];
                  ASSERT_EQ(got, want) << "row=" << m << " channel=" << n;
                }
              }
            }
          }
        }
      }
    }
  }
}

struct ScopedScaleRowsFast {
  explicit ScopedScaleRowsFast(int32_t enabled) {
    LiteRtNvidiaSetGemmScaleRowsFast(enabled);
  }
  ~ScopedScaleRowsFast() { LiteRtNvidiaSetGemmScaleRowsFast(-1); }
};

TEST(SubbyteGemmTest, ScaleRowsFastMatchesSwitchOffBitForBit) {
  struct ScaleCase {
    int rows;
    int input_size;
    bool gathered;
    bool normed;
  };
  const ScaleCase cases[] = {
      {128, 704, true, false},   {128, 2048, true, true},
      {256, 2112, false, false}, {256, 2112, true, true},
      {256, 2816, true, true},   {128, 4096, true, false},
      {128, 4224, true, true},
  };
  for (const ScaleCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " input_size=" << c.input_size
                 << " gathered=" << c.gathered << " normed=" << c.normed);
    const int source_rows = c.gathered ? 64 : c.rows;
    uint32_t state = 918273645u + c.rows + c.input_size + (c.normed ? 17u : 0u);
    const auto next_float = [&]() -> float {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(source_rows) *
                                     c.input_size);
    for (size_t i = 0; i < activation.size(); ++i) {
      float v = next_float() * 4.0f;
      if (i % 199 == 0) v *= 32.0f;
      if ((i / c.input_size) == 7) v = 0.0f;
      activation[i] = FloatToBf16Bits(v);
    }
    std::vector<int32_t> indices;
    if (c.gathered) {
      indices.resize(c.rows);
      for (int r = 0; r < c.rows; ++r) {
        if (r % 29 == 0) {
          indices[r] = -1;  // zero row
        } else if (r >= c.rows - 16) {
          indices[r] = -2;  // unused tile row left untouched
        } else {
          indices[r] = (r * 13 + 5) % source_rows;
        }
      }
    }
    std::vector<float> norm_scale;
    if (c.normed) {
      norm_scale.resize(c.input_size);
      for (int i = 0; i < c.input_size; ++i) {
        norm_scale[i] = 0.7f + 0.6f * std::fabs(next_float());
      }
    }
    auto d_act = Upload(activation);
    auto d_idx = c.gathered ? Upload(indices) : CudaAllocation();
    auto d_norm = c.normed ? Upload(norm_scale) : CudaAllocation();
    const size_t scale_bytes = static_cast<size_t>(c.rows) * sizeof(float);
    const size_t scaled_bytes =
        static_cast<size_t>(c.rows) * c.input_size * sizeof(uint16_t);
    auto d_scale_on = AllocateCuda(scale_bytes);
    auto d_scaled_on = AllocateCuda(scaled_bytes);
    auto d_scale_off = AllocateCuda(scale_bytes);
    auto d_scaled_off = AllocateCuda(scaled_bytes);

    const auto run_variant = [&](int32_t enabled, void* row_scale_out,
                                 void* scaled_out, std::vector<uint8_t>* s_raw,
                                 std::vector<uint8_t>* a_raw) {
      ScopedScaleRowsFast guard(enabled);
      ASSERT_EQ(cudaMemset(row_scale_out, 0xa5, scale_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(scaled_out, 0xa5, scaled_bytes), cudaSuccess);
      ASSERT_EQ(
          LiteRtNvidiaLaunchGemmScaleRowsNormed(
              d_act.get(),
              c.gathered ? static_cast<const int32_t*>(d_idx.get()) : nullptr,
              c.rows, c.input_size,
              c.normed ? static_cast<const float*>(d_norm.get()) : nullptr,
              1e-6f, c.normed ? 1.5f : 1.0f, static_cast<float*>(row_scale_out),
              scaled_out, nullptr),
          cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      s_raw->resize(scale_bytes);
      a_raw->resize(scaled_bytes);
      ASSERT_EQ(cudaMemcpy(s_raw->data(), row_scale_out, scale_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(a_raw->data(), scaled_out, scaled_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint8_t> scale_on, scaled_on, scale_off, scaled_off;
    ASSERT_NO_FATAL_FAILURE(run_variant(1, d_scale_on.get(), d_scaled_on.get(),
                                        &scale_on, &scaled_on));
    ASSERT_NO_FATAL_FAILURE(run_variant(
        0, d_scale_off.get(), d_scaled_off.get(), &scale_off, &scaled_off));
    EXPECT_EQ(std::memcmp(scale_on.data(), scale_off.data(), scale_bytes), 0);
    EXPECT_EQ(std::memcmp(scaled_on.data(), scaled_off.data(), scaled_bytes),
              0);
  }
}

TEST(SubbyteGemmTest, ScaleSourceRowsFastMatchesSwitchOffBitForBit) {
  // The source-row pre-pass of a gathering grouped GEMM: any row count, a
  // block per row. It takes the register-cached kernel where the gathered
  // pre-pass does (rows of at most 4096 values), and writes the bits the
  // two-pass kernel writes, where LiteRtNvidiaLaunchGemmScaleRowsNormed puts
  // the same rows.
  struct SourceCase {
    int rows;
    int input_size;
    bool normed;
  };
  const SourceCase cases[] = {
      {1, 704, false},   {100, 704, true},   {128, 2048, false},
      {200, 2816, true}, {1000, 2112, true}, {129, 4096, false},
      {257, 4096, true}, {72, 4160, true},   {300, 6144, false},
  };
  for (const SourceCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << c.rows << " input_size=" << c.input_size
                 << " normed=" << c.normed);
    const int padded = (c.rows + 127) / 128 * 128;
    uint32_t state = 192837465u + c.rows + c.input_size + (c.normed ? 17u : 0u);
    const auto next_float = [&]() -> float {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(c.rows) *
                                     c.input_size);
    for (size_t i = 0; i < activation.size(); ++i) {
      float v = next_float() * 4.0f;
      if (i % 199 == 0) v *= 32.0f;
      if ((i / c.input_size) == 7) v = 0.0f;  // a row of zeros
      activation[i] = FloatToBf16Bits(v);
    }
    std::vector<float> norm_scale;
    if (c.normed) {
      norm_scale.resize(c.input_size);
      for (int i = 0; i < c.input_size; ++i) {
        norm_scale[i] = 0.7f + 0.6f * std::fabs(next_float());
      }
    }
    // The identity over the rows, the rest of the last tile left untouched.
    std::vector<int32_t> indices(padded, -2);
    for (int r = 0; r < c.rows; ++r) indices[r] = r;
    auto d_act = Upload(activation);
    auto d_idx = Upload(indices);
    auto d_norm = c.normed ? Upload(norm_scale) : CudaAllocation();
    const size_t scale_bytes = static_cast<size_t>(padded) * sizeof(float);
    const size_t scaled_bytes =
        static_cast<size_t>(padded) * c.input_size * sizeof(uint16_t);
    auto d_scale = AllocateCuda(scale_bytes);
    auto d_scaled = AllocateCuda(scaled_bytes);

    // variant 0: source rows, two-pass kernel; 1: source rows, register-cached
    // kernel; 2: the gathered pre-pass over the identity.
    const auto run_variant = [&](int variant, std::vector<uint8_t>* s_raw,
                                 std::vector<uint8_t>* a_raw) {
      ScopedScaleRowsFast guard(variant == 0 ? 0 : 1);
      ASSERT_EQ(cudaMemset(d_scale.get(), 0xa5, scale_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(d_scaled.get(), 0xa5, scaled_bytes), cudaSuccess);
      const float* norm =
          c.normed ? static_cast<const float*>(d_norm.get()) : nullptr;
      const float multiplier = c.normed ? 1.5f : 1.0f;
      if (variant == 2) {
        ASSERT_EQ(
            LiteRtNvidiaLaunchGemmScaleRowsNormed(
                d_act.get(), static_cast<const int32_t*>(d_idx.get()), padded,
                c.input_size, norm, 1e-6f, multiplier,
                static_cast<float*>(d_scale.get()), d_scaled.get(), nullptr),
            cudaSuccess);
      } else {
        ASSERT_EQ(
            LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                d_act.get(), c.rows, c.input_size, norm, 1e-6f, multiplier,
                static_cast<float*>(d_scale.get()), d_scaled.get(), nullptr),
            cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      s_raw->resize(scale_bytes);
      a_raw->resize(scaled_bytes);
      ASSERT_EQ(cudaMemcpy(s_raw->data(), d_scale.get(), scale_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(a_raw->data(), d_scaled.get(), scaled_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint8_t> scale[3];
    std::vector<uint8_t> scaled[3];
    for (int variant = 0; variant < 3; ++variant) {
      ASSERT_NO_FATAL_FAILURE(
          run_variant(variant, &scale[variant], &scaled[variant]));
    }
    EXPECT_EQ(std::memcmp(scale[1].data(), scale[0].data(), scale_bytes), 0);
    EXPECT_EQ(std::memcmp(scaled[1].data(), scaled[0].data(), scaled_bytes), 0);
    EXPECT_EQ(std::memcmp(scale[2].data(), scale[0].data(), scale_bytes), 0);
    EXPECT_EQ(std::memcmp(scaled[2].data(), scaled[0].data(), scaled_bytes), 0);
    // The rows past the source rows keep what the buffers held.
    bool untouched = true;
    for (size_t i = static_cast<size_t>(c.rows) * sizeof(float);
         i < scale_bytes; ++i) {
      untouched = untouched && scale[1][i] == 0xa5;
    }
    EXPECT_TRUE(untouched);
    // A row of zeros scales by one.
    if (c.rows > 7) {
      float zero_row_scale = 0.0f;
      std::memcpy(&zero_row_scale, scale[1].data() + 7 * sizeof(float),
                  sizeof(float));
      EXPECT_EQ(zero_row_scale, 1.0f);
    }
  }
}

TEST(SubbyteGemmTest, TimesScaleRowsShapes) {
  if (std::getenv("SUBBYTE_GEMM_TIMING") == nullptr ||
      !LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Set SUBBYTE_GEMM_TIMING=1 on a capable GPU.";
  }
  struct BenchCase {
    const char* name;
    int rows;
    int input_size;
    bool gathered;
    bool normed;
  };
  const BenchCase cases[] = {
      {"[1024,2816] normed", 1024, 2816, false, true},
      {"[24576,2816] gathered normed", 24576, 2816, true, true},
      {"[24576,704] gathered", 24576, 704, true, false},
      {"[40960,2048] gathered normed", 40960, 2048, true, true},
      {"[1024,4096] normed", 1024, 4096, false, true},
      {"[1024,4096]", 1024, 4096, false, false},
  };
  for (const BenchCase& c : cases) {
    const int src_rows = c.gathered ? 1024 : c.rows;
    std::vector<uint16_t> activation(static_cast<size_t>(src_rows) *
                                     c.input_size);
    for (size_t i = 0; i < activation.size(); ++i) {
      activation[i] =
          FloatToBf16Bits(static_cast<float>((i * 11) % 37) / 19.0f - 0.9f);
    }
    std::vector<int32_t> indices(c.gathered ? c.rows : 0);
    for (int r = 0; r < static_cast<int>(indices.size()); ++r) {
      indices[r] = (r % 8 == 7) ? -1 : ((r * 7) % src_rows);
    }
    std::vector<float> norm_scale(c.normed ? c.input_size : 0, 1.1f);
    auto d_act = Upload(activation);
    auto d_idx = c.gathered ? Upload(indices) : CudaAllocation();
    auto d_norm = c.normed ? Upload(norm_scale) : CudaAllocation();
    auto d_scale = AllocateCuda(static_cast<size_t>(c.rows) * sizeof(float));
    auto d_scaled = AllocateCuda(static_cast<size_t>(c.rows) * c.input_size *
                                 sizeof(uint16_t));
    for (const int32_t mode : {0, 1}) {
      ScopedScaleRowsFast guard(mode);
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchGemmScaleRowsNormed(
            d_act.get(),
            c.gathered ? static_cast<const int32_t*>(d_idx.get()) : nullptr,
            c.rows, c.input_size,
            c.normed ? static_cast<const float*>(d_norm.get()) : nullptr, 1e-6f,
            1.0f, static_cast<float*>(d_scale.get()), d_scaled.get(), nullptr);
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      constexpr int kIterations = 30;
      cudaEventRecord(start);
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      std::printf("%-30s fast=%d  %8.1f us\n", c.name, mode,
                  ms * 1000.0f / kIterations);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    }
  }
}

TEST(SubbyteGemmTest, AsyncPipelineMatchesSwitchOffBitForBit) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  const LiteRtNvidiaGemmShape dense_shapes[] = {
      {128, 64, 128, kLiteRtNvidiaGemmGateNone, 32},
      {128, 64, 256, kLiteRtNvidiaGemmGateSilu, 0},
      {128, 128, 256, kLiteRtNvidiaGemmGateGeluTanh, 32},
      {128, 192, 130, kLiteRtNvidiaGemmGateNone, 32},
      {256, 832, 200, kLiteRtNvidiaGemmGateGeluErf, 32},
      {256, 2112, 256, kLiteRtNvidiaGemmGateSilu, 32},
      {256, 2816, 256, kLiteRtNvidiaGemmGateGeluTanh, 32},
      {256, 2112, 256, kLiteRtNvidiaGemmGateNone, 0},
  };
  for (const LiteRtNvidiaGemmShape& shape : dense_shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << shape.rows << " input_size=" << shape.input_size
                 << " output_size=" << shape.output_size << " gate="
                 << shape.gate << " scale_block=" << shape.scale_block);
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape));
    const int channels =
        shape.gate != 0 ? 2 * shape.output_size : shape.output_size;
    const bool blockwise = shape.scale_block == 32;
    const int blocks = blockwise ? shape.input_size / 32 : 1;
    uint32_t state = 77112233u + shape.input_size * 17 + shape.gate;
    const auto next = [&]() -> float {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) *
                                     shape.input_size);
    for (uint16_t& value : activation) {
      value = FloatToBf16Bits(next() * 2.0f);
    }
    std::vector<uint8_t> weights(LiteRtNvidiaSubbyteGemmWeightBytes(&shape));
    for (uint8_t& byte : weights) {
      state = state * 1664525u + 1013904223u;
      byte = static_cast<uint8_t>(state >> 24);
    }
    std::vector<uint16_t> scales(static_cast<size_t>(channels) * blocks);
    for (uint16_t& scale : scales) {
      const float value = 0.002f + 0.004f * std::fabs(next());
      scale = blockwise ? FloatToHalfBits(value) : FloatToBf16Bits(value);
    }
    auto d_act = Upload(activation);
    auto d_w = Upload(weights);
    auto d_s = Upload(scales);
    const size_t output_bytes =
        static_cast<size_t>(shape.rows) * shape.output_size * sizeof(uint16_t);
    auto d_on = AllocateCuda(output_bytes);
    auto d_off = AllocateCuda(output_bytes);
    auto workspace =
        AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));

    auto run_variant = [&](int32_t enabled, void* out_ptr, bool capture_graph,
                           std::vector<uint16_t>* host_out) {
      ScopedGemmAsyncPipeline guard(enabled);
      ASSERT_EQ(cudaMemset(out_ptr, 0xff, output_bytes), cudaSuccess);
      if (capture_graph) {
        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                  cudaSuccess);
        ASSERT_EQ(
            LiteRtNvidiaLaunchBf16Int4Gemm(
                &shape, d_act.get(), static_cast<const uint8_t*>(d_w.get()),
                d_s.get(), out_ptr, workspace.get(), stream),
            cudaSuccess);
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
      } else {
        ASSERT_EQ(
            LiteRtNvidiaLaunchBf16Int4Gemm(
                &shape, d_act.get(), static_cast<const uint8_t*>(d_w.get()),
                d_s.get(), out_ptr, workspace.get(), nullptr),
            cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      }
      host_out->resize(static_cast<size_t>(shape.rows) * shape.output_size);
      ASSERT_EQ(cudaMemcpy(host_out->data(), out_ptr, output_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };
    std::vector<uint16_t> out_on, out_off;
    ASSERT_NO_FATAL_FAILURE(run_variant(0, d_off.get(), false, &out_off));
    ASSERT_NO_FATAL_FAILURE(run_variant(1, d_on.get(), false, &out_on));
    EXPECT_EQ(std::memcmp(out_on.data(), out_off.data(), output_bytes), 0);
    if (shape.input_size == 832) {
      std::vector<uint16_t> out_graph;
      ASSERT_NO_FATAL_FAILURE(run_variant(1, d_on.get(), true, &out_graph));
      EXPECT_EQ(std::memcmp(out_graph.data(), out_off.data(), output_bytes), 0);
    }
  }

  // Host-memory grouped GEMM tiles reuse the dense pipeline (both FP16 and
  // compact scales, skipped tiles untouched at 0xffff).
  constexpr int kRows = 256;
  constexpr int kInput = 832;
  constexpr int kOutput = 192;
  constexpr int kChannels = 2 * kOutput;
  uint32_t state = 991144u;
  const auto next_u32 = [&state]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  std::vector<uint16_t> activation(static_cast<size_t>(kRows) * kInput);
  for (uint16_t& v : activation) {
    v = FloatToBf16Bits(
        static_cast<float>((next_u32() >> 8) & 0xffff) / 16384.0f - 2.0f);
  }
  std::vector<uint8_t> weights(static_cast<size_t>(kChannels) * kInput / 2);
  for (uint8_t& b : weights) b = static_cast<uint8_t>(next_u32() >> 24);
  std::vector<uint16_t> scales(static_cast<size_t>(kChannels) * (kInput / 32));
  for (uint16_t& s : scales) {
    s = FloatToHalfBits(
        0.001f +
        0.003f * static_cast<float>((next_u32() >> 8) & 0xffff) / 65535.0f);
  }
  std::vector<int32_t> sources(kRows);
  for (int r = 0; r < kRows; ++r) {
    sources[r] = r < 100 ? r : r < 128 ? -1 : -2;
  }
  auto d_act = Upload(activation);
  auto d_src = Upload(sources);
  auto d_exp = Upload(std::vector<int32_t>{0, -1});
  auto d_row_scale = AllocateCuda(kRows * sizeof(float));
  auto d_scaled = AllocateCuda(static_cast<size_t>(kRows) * kInput * 2);
  ASSERT_EQ(
      LiteRtNvidiaLaunchGemmScaleRows(
          d_act.get(), static_cast<const int32_t*>(d_src.get()), kRows, kInput,
          static_cast<float*>(d_row_scale.get()), d_scaled.get(), nullptr),
      cudaSuccess);
  void* host_weights = nullptr;
  void* host_scales = nullptr;
  ASSERT_EQ(cudaHostAlloc(&host_weights, weights.size(),
                          cudaHostAllocMapped | cudaHostAllocPortable),
            cudaSuccess);
  std::unique_ptr<void, HostDeleter> weights_host(host_weights);
  ASSERT_EQ(cudaHostAlloc(&host_scales, scales.size() * sizeof(uint16_t),
                          cudaHostAllocMapped | cudaHostAllocPortable),
            cudaSuccess);
  std::unique_ptr<void, HostDeleter> scales_host(host_scales);
  std::memcpy(host_weights, weights.data(), weights.size());
  std::memcpy(host_scales, scales.data(), scales.size() * sizeof(uint16_t));
  void* mapped_weights = nullptr;
  void* mapped_scales = nullptr;
  ASSERT_EQ(cudaHostGetDevicePointer(&mapped_weights, host_weights, 0),
            cudaSuccess);
  ASSERT_EQ(cudaHostGetDevicePointer(&mapped_scales, host_scales, 0),
            cudaSuccess);
  const LiteRtNvidiaGemmShape shape = {kRows, kInput, kOutput,
                                       kLiteRtNvidiaGemmGateSilu, 32};
  const auto* bytes = static_cast<const uint8_t*>(mapped_weights);
  const auto* halves = static_cast<const uint16_t*>(mapped_scales);
  const LiteRtNvidiaGroupedGemmWeights grouped_weights = {
      bytes,
      bytes + static_cast<size_t>(kOutput) * kInput / 2,
      halves,
      halves + static_cast<size_t>(kOutput) * (kInput / 32),
      static_cast<uint64_t>(kInput / 2),
      static_cast<uint64_t>(kInput / 32),
      0,
      0,
      static_cast<const int32_t*>(d_exp.get()),
      nullptr,
      nullptr,
      0,
      0,
      0,
      static_cast<const int32_t*>(d_src.get()),
      /*host_memory=*/1};
  const size_t out_bytes =
      static_cast<size_t>(kRows) * kOutput * sizeof(uint16_t);
  auto d_on = AllocateCuda(out_bytes);
  auto d_off = AllocateCuda(out_bytes);
  auto run_grouped = [&](int32_t enabled, void* out_ptr,
                         std::vector<uint16_t>* out) {
    ScopedGemmAsyncPipeline guard(enabled);
    ASSERT_EQ(cudaMemset(out_ptr, 0xff, out_bytes), cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16Int4GroupedGemm(
            &shape, &grouped_weights, d_scaled.get(),
            static_cast<const float*>(d_row_scale.get()), out_ptr, nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    out->resize(static_cast<size_t>(kRows) * kOutput);
    ASSERT_EQ(
        cudaMemcpy(out->data(), out_ptr, out_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
  };
  std::vector<uint16_t> grouped_on, grouped_off;
  ASSERT_NO_FATAL_FAILURE(run_grouped(0, d_off.get(), &grouped_off));
  ASSERT_NO_FATAL_FAILURE(run_grouped(1, d_on.get(), &grouped_on));
  EXPECT_EQ(std::memcmp(grouped_on.data(), grouped_off.data(), out_bytes), 0);
}

struct ScopedGroupedGemmWide {
  explicit ScopedGroupedGemmWide(int32_t enabled) {
    LiteRtNvidiaSetGroupedGemmWideOverrideForTest(enabled);
  }
  ~ScopedGroupedGemmWide() {
    LiteRtNvidiaSetGroupedGemmWideOverrideForTest(-1);
  }
};

TEST(SubbyteGemmTest, GroupedGemmWideMatchesDefaultBitForBit) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }

  struct WideCase {
    int input_size;
    int output_size;
    int gate;
    int scale_block;
    int compact_scales;
    int weight_bits;
    int centered;
    int tile_rows;
    int gather;
    bool with_target;
  };
  const WideCase cases[] = {
      // Single column tile (entire second half out-of-bounds).
      {64, 64, kLiteRtNvidiaGemmGateNone, 32, 0, 4, 0, 64, 1, true},
      {64, 64, kLiteRtNvidiaGemmGateSilu, 32, 1, 4, 0, 64, 1, false},
      {64, 64, kLiteRtNvidiaGemmGateGeluTanh, 32, 1, 2, 1, 64, 1, true},
      // Odd/partial second column tile bounds (2 cols in partial tile, 3
      // tiles).
      {128, 130, kLiteRtNvidiaGemmGateNone, 32, 0, 4, 0, 64, 0, false},
      {192, 130, kLiteRtNvidiaGemmGateGeluErf, 32, 1, 4, 0, 64, 1, true},
      {192, 192, kLiteRtNvidiaGemmGateSilu, 32, 1, 2, 0, 64, 1, true},
      {192, 192, kLiteRtNvidiaGemmGateGeluTanh, 32, 1, 2, 1, 128, 0, false},
      // Partial 2nd / 4th / 3rd tiles with deep odd chunk count (13 chunks).
      {832, 200, kLiteRtNvidiaGemmGateNone, 32, 1, 4, 0, 64, 1, true},
      {832, 200, kLiteRtNvidiaGemmGateSilu, 32, 0, 4, 0, 128, 1, false},
      {832, 320, kLiteRtNvidiaGemmGateNone, 32, 1, 2, 1, 64, 1, true},
      {832, 320, kLiteRtNvidiaGemmGateNone, 32, 0, 2, 0, 64, 0, false},
      // Per-channel scales (scale_block == 0), gate on and off, odd tiles.
      {192, 130, kLiteRtNvidiaGemmGateNone, 0, 0, 4, 0, 64, 1, true},
      {192, 192, kLiteRtNvidiaGemmGateGeluTanh, 0, 0, 4, 0, 128, 0, false},
      // Production-like multi-tile shapes (8 / 4 column tiles).
      {512, 512, kLiteRtNvidiaGemmGateSilu, 32, 1, 4, 0, 64, 1, true},
      {512, 512, kLiteRtNvidiaGemmGateSilu, 32, 1, 2, 1, 64, 1, true},
      {512, 512, kLiteRtNvidiaGemmGateNone, 32, 1, 2, 0, 64, 1, false},
  };

  constexpr int kSources = 96;
  constexpr int kBlocks = 12;  // 11 active blocks + 1 unused trailing block
  constexpr int kRows = kBlocks * kLiteRtNvidiaGroupedGemmBlockRows;  // 768
  constexpr int kExperts = 4;

  // Tail M rows covering valid_groups 1..4, non-contiguous -1 gap, target on
  // zero row, odd active block count, and unused trailing padding block.
  std::vector<int32_t> sources(kRows, -1);
  const int prefix_counts[8] = {1, 16, 17, 32, 33, 48, 49, 64};
  for (int b = 0; b < 8; ++b) {
    for (int r = 0; r < prefix_counts[b]; ++r) {
      sources[b * 64 + r] = (b * 17 + r * 5 + 1) % kSources;
    }
  }
  sources[8 * 64 + 0] = 7;
  sources[8 * 64 + 9] = 23;
  sources[8 * 64 + 41] = 61;
  for (int r = 0; r < 5; ++r) sources[9 * 64 + r] = 70 + r;
  for (int r = 0; r < 11; ++r) sources[10 * 64 + r] = (r * 11 + 3) % kSources;
  for (int r = 0; r < 64; ++r) sources[11 * 64 + r] = -2;

  std::vector<int32_t> targets(kRows, -1);
  int stored_rows = 0;
  for (int m = 0; m < kRows; ++m) {
    if (sources[m] >= 0 || m == 9 * 64 + 50) {
      targets[m] = stored_rows++;
    } else if (sources[m] == -2) {
      targets[m] = -2;
    }
  }

  auto d_sources = Upload(sources);
  auto d_targets = Upload(targets);
  auto d_exp_64 =
      Upload(std::vector<int32_t>{0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 1, -1});
  auto d_exp_128 = Upload(std::vector<int32_t>{0, 1, 2, 3, 0, 1});

  for (size_t idx = 0; idx < sizeof(cases) / sizeof(cases[0]); ++idx) {
    const WideCase& c = cases[idx];
    SCOPED_TRACE(::testing::Message()
                 << "case=" << idx << " in=" << c.input_size
                 << " out=" << c.output_size << " gate=" << c.gate
                 << " sb=" << c.scale_block << " compact=" << c.compact_scales
                 << " bits=" << c.weight_bits << " cen=" << c.centered
                 << " tile_rows=" << c.tile_rows << " gather=" << c.gather
                 << " target=" << c.with_target);

    const int channels = c.gate != 0 ? 2 * c.output_size : c.output_size;
    uint32_t state = 0x51a7c3u + static_cast<uint32_t>(idx) * 977u;
    const auto next = [&state]() {
      state = state * 1664525u + 1013904223u;
      return state;
    };

    std::vector<uint16_t> activation(static_cast<size_t>(kSources) *
                                     c.input_size);
    for (uint16_t& v : activation) {
      v = FloatToBf16Bits(
          static_cast<float>((next() >> 8) & 0xffffu) / 16384.0f - 2.0f);
    }
    auto d_act = Upload(activation);

    const size_t row_weight_bytes = c.weight_bits == 2
                                        ? static_cast<size_t>(c.input_size) / 4
                                        : static_cast<size_t>(c.input_size) / 2;
    const size_t expert_weight_bytes =
        static_cast<size_t>(channels) * row_weight_bytes;
    std::vector<uint8_t> weights(kExperts * expert_weight_bytes);
    for (uint8_t& b : weights) b = static_cast<uint8_t>(next() >> 24);
    auto d_weights = Upload(weights);

    CudaAllocation d_scales;
    CudaAllocation d_scale_max;
    uint64_t scale_channel_stride = 0;
    uint64_t expert_scale_stride = 0;
    uint64_t max_channel_stride = 0;
    uint64_t max_expert_stride = 0;
    const void* gate_scales_ptr = nullptr;
    const void* up_scales_ptr = nullptr;
    const void* gate_max_ptr = nullptr;
    const void* up_max_ptr = nullptr;

    if (c.scale_block == 32 && c.compact_scales != 0) {
      const size_t blocks = static_cast<size_t>(c.input_size) / 32;
      const size_t expert_fracs = static_cast<size_t>(channels) * blocks;
      std::vector<uint8_t> fracs(kExperts * expert_fracs);
      for (uint8_t& f : fracs)
        f = static_cast<uint8_t>(16u + (next() >> 24) % 240u);
      std::vector<uint16_t> maxima(static_cast<size_t>(kExperts) * channels);
      for (uint16_t& m : maxima) {
        m = FloatToHalfBits(
            0.002f +
            0.004f * static_cast<float>((next() >> 8) & 0xffffu) / 65535.0f);
      }
      d_scales = Upload(fracs);
      d_scale_max = Upload(maxima);
      scale_channel_stride = blocks;
      expert_scale_stride = expert_fracs;
      max_channel_stride = 1;
      max_expert_stride = static_cast<uint64_t>(channels);
      const auto* frac_base = static_cast<const uint8_t*>(d_scales.get());
      const auto* max_base = static_cast<const uint16_t*>(d_scale_max.get());
      gate_scales_ptr = frac_base;
      up_scales_ptr = frac_base + static_cast<size_t>(c.output_size) * blocks;
      gate_max_ptr = max_base;
      up_max_ptr = max_base + c.output_size;
    } else if (c.scale_block == 32) {
      const size_t blocks = static_cast<size_t>(c.input_size) / 32;
      const size_t expert_s = static_cast<size_t>(channels) * blocks;
      std::vector<uint16_t> scales(kExperts * expert_s);
      for (uint16_t& s : scales) {
        s = FloatToHalfBits(
            0.001f +
            0.003f * static_cast<float>((next() >> 8) & 0xffffu) / 65535.0f);
      }
      d_scales = Upload(scales);
      scale_channel_stride = blocks;
      expert_scale_stride = expert_s;
      const auto* s_base = static_cast<const uint16_t*>(d_scales.get());
      gate_scales_ptr = s_base;
      up_scales_ptr = s_base + static_cast<size_t>(c.output_size) * blocks;
    } else {
      std::vector<uint16_t> scales(static_cast<size_t>(channels));
      for (uint16_t& s : scales) {
        s = FloatToBf16Bits(
            0.002f +
            0.004f * static_cast<float>((next() >> 8) & 0xffffu) / 65535.0f);
      }
      d_scales = Upload(scales);
      scale_channel_stride = 1;
      expert_scale_stride = 0;
      const auto* s_base = static_cast<const uint16_t*>(d_scales.get());
      gate_scales_ptr = s_base;
      up_scales_ptr = s_base + c.output_size;
    }

    CudaAllocation d_row_scale;
    CudaAllocation d_scaled;
    if (c.gather != 0) {
      const int padded_src = (kSources + 127) / 128 * 128;
      d_row_scale = AllocateCuda(static_cast<size_t>(kSources) * sizeof(float));
      d_scaled = AllocateCuda(static_cast<size_t>(padded_src) * c.input_size *
                              sizeof(uint16_t));
      ASSERT_EQ(
          LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
              d_act.get(), kSources, c.input_size, nullptr, 0.0f, 1.0f,
              static_cast<float*>(d_row_scale.get()), d_scaled.get(), nullptr),
          cudaSuccess);
    } else {
      d_row_scale = AllocateCuda(static_cast<size_t>(kRows) * sizeof(float));
      d_scaled = AllocateCuda(static_cast<size_t>(kRows) * c.input_size *
                              sizeof(uint16_t));
      ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleRows(
                    d_act.get(), static_cast<const int32_t*>(d_sources.get()),
                    kRows, c.input_size, static_cast<float*>(d_row_scale.get()),
                    d_scaled.get(), nullptr),
                cudaSuccess);
    }

    const auto* w_base = static_cast<const uint8_t*>(d_weights.get());
    const LiteRtNvidiaGemmShape shape = {kRows,  c.input_size,  c.output_size,
                                         c.gate, c.scale_block, 4};
    const LiteRtNvidiaGroupedGemmWeights gw = {
        w_base,
        w_base + static_cast<size_t>(c.output_size) * row_weight_bytes,
        gate_scales_ptr,
        up_scales_ptr,
        row_weight_bytes,
        scale_channel_stride,
        expert_weight_bytes,
        expert_scale_stride,
        static_cast<const int32_t*>(c.tile_rows == 64 ? d_exp_64.get()
                                                      : d_exp_128.get()),
        gate_max_ptr,
        up_max_ptr,
        max_channel_stride,
        max_expert_stride,
        c.compact_scales,
        static_cast<const int32_t*>(d_sources.get()),
        /*host_memory=*/0,
        c.gather,
        c.with_target ? static_cast<const int32_t*>(d_targets.get()) : nullptr,
        c.tile_rows,
        c.weight_bits,
        c.centered};

    const size_t out_rows = c.with_target ? static_cast<size_t>(stored_rows + 1)
                                          : static_cast<size_t>(kRows);
    const size_t out_elems = out_rows * static_cast<size_t>(c.output_size);
    const size_t out_bytes = out_elems * sizeof(uint16_t);
    auto d_out = AllocateCuda(out_bytes);

    auto run_mode = [&](int32_t mode, std::vector<uint16_t>* host_out) {
      ScopedGroupedGemmWide guard(mode);
      ASSERT_EQ(cudaMemset(d_out.get(), 0xff, out_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &gw, d_scaled.get(),
                    static_cast<const float*>(d_row_scale.get()), d_out.get(),
                    nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      host_out->resize(out_elems);
      ASSERT_EQ(cudaMemcpy(host_out->data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint16_t> out_default;
    std::vector<uint16_t> out_wide;
    ASSERT_NO_FATAL_FAILURE(run_mode(0, &out_default));
    ASSERT_NO_FATAL_FAILURE(run_mode(1, &out_wide));
    EXPECT_EQ(out_wide, out_default);

    // Check untouched sentinels and non-trivial finite output.
    if (c.with_target) {
      for (int n = 0; n < c.output_size; ++n) {
        EXPECT_EQ(
            out_wide[static_cast<size_t>(stored_rows) * c.output_size + n],
            0xffffu)
            << "sentinel overwritten at n=" << n;
      }
    } else {
      for (int n = 0; n < c.output_size; ++n) {
        EXPECT_EQ(out_wide[static_cast<size_t>(11 * 64) * c.output_size + n],
                  0xffffu)
            << "unused block overwritten at n=" << n;
      }
    }
    int nonzero_active = 0;
    for (int n = 0; n < c.output_size; ++n) {
      const uint16_t bits = out_wide[n];
      EXPECT_NE(bits & 0x7f80u, 0x7f80u);
      if ((bits & 0x7fffu) != 0) ++nonzero_active;
    }
    EXPECT_GT(nonzero_active, c.output_size / 4);
  }
}

TEST(SubbyteGemmTest, GroupedGemmWideCapturedReplayBitExact) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }

  struct CaptureCase {
    const char* name;
    int input_size;
    int output_size;
    int gate;
    int weight_bits;
    int centered;
    bool with_target;
  };
  // Both cases have 3 column tiles (odd -> partial/OOB second half).
  const CaptureCase cases[] = {
      {"int4_gate_silu_odd3tiles", 256, 160, kLiteRtNvidiaGemmGateSilu, 4, 0,
       true},
      {"int2_centered_down_odd3tiles", 256, 300, kLiteRtNvidiaGemmGateNone, 2,
       1, false},
  };

  constexpr int kSources = 64;
  constexpr int kBlocks = 4;
  constexpr int kRows = kBlocks * kLiteRtNvidiaGroupedGemmBlockRows;  // 256
  constexpr int kExperts = 4;

  for (const CaptureCase& c : cases) {
    SCOPED_TRACE(c.name);
    const int channels = c.gate != 0 ? 2 * c.output_size : c.output_size;
    uint32_t state = 0x13579bu + static_cast<uint32_t>(c.output_size);
    const auto next = [&state]() {
      state = state * 1664525u + 1013904223u;
      return state;
    };

    const size_t row_weight_bytes = c.weight_bits == 2
                                        ? static_cast<size_t>(c.input_size) / 4
                                        : static_cast<size_t>(c.input_size) / 2;
    const size_t expert_weight_bytes =
        static_cast<size_t>(channels) * row_weight_bytes;
    std::vector<uint8_t> weights(kExperts * expert_weight_bytes);
    for (uint8_t& b : weights) b = static_cast<uint8_t>(next() >> 24);
    const size_t blocks = static_cast<size_t>(c.input_size) / 32;
    const size_t expert_fracs = static_cast<size_t>(channels) * blocks;
    std::vector<uint8_t> fracs(kExperts * expert_fracs);
    for (uint8_t& f : fracs)
      f = static_cast<uint8_t>(20u + (next() >> 24) % 230u);
    std::vector<uint16_t> maxima(static_cast<size_t>(kExperts) * channels);
    for (uint16_t& m : maxima) {
      m = FloatToHalfBits(0.002f +
                          0.004f * static_cast<float>((next() >> 8) & 0xffffu) /
                              65535.0f);
    }

    auto d_weights = Upload(weights);
    auto d_fracs = Upload(fracs);
    auto d_maxima = Upload(maxima);
    const int padded_src = (kSources + 127) / 128 * 128;
    auto d_act = AllocateCuda(static_cast<size_t>(kSources) * c.input_size *
                              sizeof(uint16_t));
    auto d_row_scale =
        AllocateCuda(static_cast<size_t>(kSources) * sizeof(float));
    auto d_scaled = AllocateCuda(static_cast<size_t>(padded_src) *
                                 c.input_size * sizeof(uint16_t));
    auto d_sources = AllocateCuda(static_cast<size_t>(kRows) * sizeof(int32_t));
    auto d_targets = AllocateCuda(static_cast<size_t>(kRows) * sizeof(int32_t));
    auto d_experts =
        AllocateCuda(static_cast<size_t>(kBlocks) * sizeof(int32_t));
    const size_t out_bytes =
        static_cast<size_t>(kRows) * c.output_size * sizeof(uint16_t);
    auto d_out_graph = AllocateCuda(out_bytes);
    auto d_out_eager = AllocateCuda(out_bytes);

    auto populate_step = [&](int step) {
      std::vector<uint16_t> act(static_cast<size_t>(kSources) * c.input_size);
      for (uint16_t& v : act) {
        v = FloatToBf16Bits(
            static_cast<float>((next() >> 8) & 0xffffu) / 16384.0f - 2.0f);
      }
      std::vector<int32_t> src(kRows, -1);
      std::vector<int32_t> tgt(kRows, -1);
      const int counts[4] = {12 + step * 7, 25 + step * 5, 44 + step * 3, 64};
      int t_idx = 0;
      for (int b = 0; b < kBlocks; ++b) {
        const int n = std::min(counts[b], 64);
        for (int r = 0; r < n; ++r) {
          src[b * 64 + r] = (b * 13 + r * 3 + step * 11) % kSources;
          tgt[b * 64 + r] = t_idx++;
        }
      }
      const std::vector<int32_t> exps = {
          (step + 0) % kExperts, (step + 1) % kExperts, (step + 2) % kExperts,
          (step + 3) % kExperts};
      ASSERT_EQ(
          cudaMemcpy(d_act.get(), act.data(), act.size() * sizeof(uint16_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_sources.get(), src.data(), src.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_targets.get(), tgt.data(), tgt.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_experts.get(), exps.data(),
                     exps.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
              d_act.get(), kSources, c.input_size, nullptr, 0.0f, 1.0f,
              static_cast<float*>(d_row_scale.get()), d_scaled.get(), nullptr),
          cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    const auto* w_base = static_cast<const uint8_t*>(d_weights.get());
    const auto* frac_base = static_cast<const uint8_t*>(d_fracs.get());
    const auto* max_base = static_cast<const uint16_t*>(d_maxima.get());
    const LiteRtNvidiaGemmShape shape = {kRows,  c.input_size, c.output_size,
                                         c.gate, 32,           4};
    const LiteRtNvidiaGroupedGemmWeights gw = {
        w_base,
        w_base + static_cast<size_t>(c.output_size) * row_weight_bytes,
        frac_base,
        frac_base + static_cast<size_t>(c.output_size) * blocks,
        row_weight_bytes,
        blocks,
        expert_weight_bytes,
        expert_fracs,
        static_cast<const int32_t*>(d_experts.get()),
        max_base,
        max_base + c.output_size,
        1,
        static_cast<uint64_t>(channels),
        /*compact_scales=*/1,
        static_cast<const int32_t*>(d_sources.get()),
        /*host_memory=*/0,
        /*gather_rows=*/1,
        c.with_target ? static_cast<const int32_t*>(d_targets.get()) : nullptr,
        /*grouped_tile_rows=*/64,
        c.weight_bits,
        c.centered};

    // Capture the wide grouped GEMM launch once on a non-blocking stream with
    // ThreadLocal capture mode.
    ASSERT_NO_FATAL_FAILURE(populate_step(0));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    cudaGraph_t graph = nullptr;
    {
      ScopedGroupedGemmWide wide_on(1);
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                    &shape, &gw, d_scaled.get(),
                    static_cast<const float*>(d_row_scale.get()),
                    d_out_graph.get(), stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    }
    ASSERT_NE(graph, nullptr);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

    // Replay 3 times while rewriting activations, routing, and experts in place
    // between replays; compare each replay bit-for-bit to eager default.
    std::vector<uint16_t> prev_replay;
    for (int step = 0; step < 3; ++step) {
      SCOPED_TRACE(::testing::Message() << "replay=" << step);
      ASSERT_NO_FATAL_FAILURE(populate_step(step));
      ASSERT_EQ(cudaMemset(d_out_graph.get(), 0xa5, out_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(d_out_eager.get(), 0xa5, out_bytes), cudaSuccess);

      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      {
        ScopedGroupedGemmWide wide_off(0);
        ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(
                      &shape, &gw, d_scaled.get(),
                      static_cast<const float*>(d_row_scale.get()),
                      d_out_eager.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      }

      std::vector<uint16_t> got_graph(out_bytes / sizeof(uint16_t));
      std::vector<uint16_t> got_eager(out_bytes / sizeof(uint16_t));
      ASSERT_EQ(cudaMemcpy(got_graph.data(), d_out_graph.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(got_eager.data(), d_out_eager.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(got_graph, got_eager);
      if (step > 0) {
        EXPECT_NE(got_graph, prev_replay);
      }
      prev_replay = std::move(got_graph);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
  }
}

// The inputs of a dense product, a function of the shape and a seed alone:
// BF16 activations with rows of different magnitude, random INT4 weights with
// -8 in every channel, FP16 scales per block of shape.scale_block input dims
// (BF16 scales per channel for 0) and the scale vector of a fused norm.
struct FixedProduct {
  LiteRtNvidiaGemmShape shape;
  std::vector<uint16_t> activation;
  std::vector<uint8_t> weights;
  std::vector<uint16_t> scales;
  std::vector<float> norm_scale;
};

FixedProduct MakeFixedProduct(const LiteRtNvidiaGemmShape& shape,
                              uint32_t seed) {
  FixedProduct product;
  product.shape = shape;
  const int input = shape.input_size;
  const int channels =
      shape.gate != 0 ? 2 * shape.output_size : shape.output_size;
  uint32_t state = seed + 2654435761u * static_cast<uint32_t>(shape.rows) +
                   40503u * static_cast<uint32_t>(input) +
                   static_cast<uint32_t>(channels);
  if (state == 0) state = 1;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  product.activation.resize(static_cast<size_t>(shape.rows) * input);
  for (size_t i = 0; i < product.activation.size(); ++i) {
    const size_t row = i / input;
    float value = next() * (1.0f + static_cast<float>(row % 5) * 2.5f);
    if (i % 1009 == 0) value *= 24.0f;
    product.activation[i] = FloatToBf16Bits(value);
  }
  product.weights.resize(static_cast<size_t>(channels) * input / 2);
  for (uint8_t& byte : product.weights) {
    state = state * 1664525u + 1013904223u;
    byte = static_cast<uint8_t>(state >> 24);
  }
  for (int channel = 0; channel < channels; ++channel) {
    // -8, the value without a positive counterpart, in both nibbles.
    uint8_t* row = product.weights.data() +
                   static_cast<size_t>(channel) * input / 2;
    row[channel % (input / 2)] = 0x88;
  }
  const int blocks = shape.scale_block != 0 ? input / shape.scale_block : 1;
  product.scales.resize(static_cast<size_t>(channels) * blocks);
  for (uint16_t& scale : product.scales) {
    const float value = 0.002f + 0.004f * std::fabs(next());
    scale = shape.scale_block != 0 ? FloatToHalfBits(value)
                                   : FloatToBf16Bits(value);
  }
  product.norm_scale.resize(input);
  for (int i = 0; i < input; ++i) {
    product.norm_scale[i] = 0.75f + 0.5f * std::fabs(next());
  }
  return product;
}

constexpr float kFixedNormEps = 1e-6f;
constexpr float kFixedNormMultiplier = 1.25f;

// The BF16 bits LiteRtNvidiaLaunchBf16Int4GemmNormed gives for the product,
// with the fused norm of its rows when `normed`. Empty after a failure.
std::vector<uint16_t> LaunchFixedProduct(const FixedProduct& product,
                                         bool normed) {
  const LiteRtNvidiaGemmShape& shape = product.shape;
  std::vector<uint16_t> output;
  auto activation = Upload(product.activation);
  auto weights = Upload(product.weights);
  auto scales = Upload(product.scales);
  auto norm_scale = Upload(product.norm_scale);
  const size_t output_bytes =
      static_cast<size_t>(shape.rows) * shape.output_size * sizeof(uint16_t);
  auto output_device = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));
  if (activation == nullptr || weights == nullptr || scales == nullptr ||
      norm_scale == nullptr || output_device == nullptr ||
      workspace == nullptr) {
    return output;
  }
  EXPECT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
  const cudaError_t status = LiteRtNvidiaLaunchBf16Int4GemmNormed(
      &shape, activation.get(),
      normed ? static_cast<const float*>(norm_scale.get()) : nullptr,
      kFixedNormEps, kFixedNormMultiplier,
      static_cast<const uint8_t*>(weights.get()), scales.get(),
      output_device.get(), workspace.get(), /*stream=*/nullptr);
  EXPECT_EQ(status, cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  if (status != cudaSuccess) return output;
  output.resize(static_cast<size_t>(shape.rows) * shape.output_size);
  EXPECT_EQ(cudaMemcpy(output.data(), output_device.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return output;
}

uint64_t Fnv1a(const std::vector<uint16_t>& values) {
  uint64_t hash = 14695981039346656037ull;
  for (const uint16_t value : values) {
    hash = (hash ^ (value & 0xffu)) * 1099511628211ull;
    hash = (hash ^ (value >> 8)) * 1099511628211ull;
  }
  return hash;
}

// The products of fixed inputs, launched twice, are the same bits, and their
// checksums are logged: two builds of this test on one device print the same
// lines exactly when the launch gives the same bits in both, which is how a
// change to this file's kernels is held to leaving the products of existing
// models as they were. (The checksums are not asserted: the FP16 sums of the
// tensor cores are not specified across GPU architectures.)
TEST(SubbyteGemmTest, FixedProductsRepeatBitForBitAndLogChecksums) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  // Per-channel and block-32 scales, each gate, odd and even chunk counts,
  // rows the register-cached pre-pass takes (at most 4,096 dims) and wider
  // ones, a partial last column tile, and tall and wide prefill products.
  const LiteRtNvidiaGemmShape shapes[] = {
      {128, 64, 128, kLiteRtNvidiaGemmGateNone, 32},
      {128, 2816, 704, kLiteRtNvidiaGemmGateNone, 32},
      {256, 832, 200, kLiteRtNvidiaGemmGateGeluErf, 32},
      {256, 2112, 258, kLiteRtNvidiaGemmGateSilu, 32},
      {128, 2816, 704, kLiteRtNvidiaGemmGateGeluTanh, 32},
      {256, 2112, 256, kLiteRtNvidiaGemmGateNone, 0},
      {128, 1536, 250, kLiteRtNvidiaGemmGateSilu, 0},
      {128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 32},
      {1024, 4096, 6144, kLiteRtNvidiaGemmGateNone, 32},
      {1024, 6144, 1024, kLiteRtNvidiaGemmGateNone, 32},
      {128, 18432, 512, kLiteRtNvidiaGemmGateNone, 32},
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape));
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/20261219u);
    for (const bool normed : {false, true}) {
      for (const int32_t async_mode : {0, 1}) {
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << shape.rows << " input_size="
                     << shape.input_size << " output_size=" << shape.output_size
                     << " gate=" << shape.gate << " scale_block="
                     << shape.scale_block << " normed=" << normed
                     << " async=" << async_mode);
        ScopedGemmAsyncPipeline async_guard(async_mode);
        const std::vector<uint16_t> first = LaunchFixedProduct(product, normed);
        const std::vector<uint16_t> second =
            LaunchFixedProduct(product, normed);
        ASSERT_FALSE(first.empty());
        EXPECT_EQ(first, second);
        std::printf(
            "[gemm-checksum] rows=%d input=%d output=%d gate=%d block=%d "
            "normed=%d async=%d fnv1a=%016llx\n",
            shape.rows, shape.input_size, shape.output_size, shape.gate,
            shape.scale_block, normed ? 1 : 0, async_mode,
            static_cast<unsigned long long>(Fnv1a(first)));
      }
    }
  }
}

TEST(SubbyteGemmTest, SupportsScaleBlocksOfWholeSegments) {
  const auto supports = [](LiteRtNvidiaGemmShape shape) {
    return LiteRtNvidiaSubbyteGemmSupports(&shape);
  };
  // Scales per 256 input dims over rows of 6,144, 4,096 and 18,432 dims, at
  // 128 and 1,024 activation rows; blocks of a segment count that is no
  // power of two; one block per row.
  EXPECT_TRUE(supports({128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256}));
  EXPECT_TRUE(supports({1024, 4096, 6144, kLiteRtNvidiaGemmGateNone, 256}));
  EXPECT_TRUE(supports({1024, 6144, 36864, kLiteRtNvidiaGemmGateNone, 256}));
  EXPECT_TRUE(supports({128, 18432, 6144, kLiteRtNvidiaGemmGateSilu, 256}));
  EXPECT_TRUE(supports({128, 2112, 2816, kLiteRtNvidiaGemmGateNone, 96}));
  EXPECT_TRUE(supports({128, 2816, 704, kLiteRtNvidiaGemmGateGeluTanh, 2816}));
  // Part of a segment, a block that does not divide the row, and blocks with
  // INT8 weights.
  EXPECT_FALSE(supports({128, 2880, 704, kLiteRtNvidiaGemmGateNone, 48}));
  EXPECT_FALSE(supports({128, 2112, 2816, kLiteRtNvidiaGemmGateNone, 256}));
  EXPECT_FALSE(supports({128, 2816, 704, kLiteRtNvidiaGemmGateNone, -32}));
  EXPECT_FALSE(supports({128, 2816, 704, kLiteRtNvidiaGemmGateNone, 256, 8}));
  EXPECT_FALSE(supports({128, 2816, 704, kLiteRtNvidiaGemmGateNone, 32, 8}));
  // The block size changes neither the weights nor the workspace nor the grid.
  const LiteRtNvidiaGemmShape narrow = {1024, 6144, 7168,
                                        kLiteRtNvidiaGemmGateNone, 32};
  const LiteRtNvidiaGemmShape wide = {1024, 6144, 7168,
                                      kLiteRtNvidiaGemmGateNone, 256};
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&wide),
            LiteRtNvidiaSubbyteGemmWeightBytes(&narrow));
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&wide),
            LiteRtNvidiaSubbyteGemmWorkspaceBytes(&narrow));
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmBlocks(&wide),
            LiteRtNvidiaSubbyteGemmBlocks(&narrow));
  // The grouped GEMM takes blocks of 32 only: it refuses the shape before it
  // reads any of its arguments.
  const uint8_t byte = 0;
  const uint16_t half = 0;
  const int32_t expert = 0;
  const float scale = 1.0f;
  uint16_t out = 0;
  LiteRtNvidiaGroupedGemmWeights grouped = {};
  grouped.gate = &byte;
  grouped.gate_scales = &half;
  grouped.tile_experts = &expert;
  const LiteRtNvidiaGemmShape grouped_wide = {128, 2816, 704,
                                              kLiteRtNvidiaGemmGateNone, 256};
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GroupedGemm(&grouped_wide, &grouped,
                                                  &half, &scale, &out, nullptr),
            cudaErrorInvalidValue);
}

// The product with each scale repeated for every 32 input dims of its block:
// the form with scale blocks of 32, which the launch has always taken.
FixedProduct RepeatScalesPerSegment(const FixedProduct& product) {
  FixedProduct repeated = product;
  const int segments = product.shape.scale_block / 32;
  repeated.shape.scale_block = 32;
  repeated.scales.clear();
  repeated.scales.reserve(product.scales.size() * segments);
  for (const uint16_t scale : product.scales) {
    repeated.scales.insert(repeated.scales.end(), segments, scale);
  }
  return repeated;
}

// Scales per block of more than 32 input dims give the bits of the same
// scales repeated per 32 input dims through the kernels for blocks of 32,
// which this change leaves as they were: at 128 and 1,024 rows, over rows of
// 6,144, 4,096 and 18,432 input dims with blocks of 256, with each gate, a
// fused norm, both pipelines, a partial last column tile, odd chunk counts
// and block sizes that the kernel finds by a division.
TEST(SubbyteGemmTest, ScaleBlocksMatchRepeatedScalesOfBlock32BitForBit) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  struct BlockCase {
    LiteRtNvidiaGemmShape shape;
    bool every_variant;  // norm and both pipelines, or the default launch
  };
  const BlockCase cases[] = {
      {{128, 64, 128, kLiteRtNvidiaGemmGateNone, 64}, true},
      {{128, 704, 256, kLiteRtNvidiaGemmGateNone, 352}, true},
      {{256, 2112, 258, kLiteRtNvidiaGemmGateGeluTanh, 96}, true},
      {{128, 2816, 704, kLiteRtNvidiaGemmGateGeluErf, 2816}, true},
      {{128, 6144, 1024, kLiteRtNvidiaGemmGateSilu, 256}, true},
      {{128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256}, true},
      {{1024, 4096, 6144, kLiteRtNvidiaGemmGateNone, 256}, true},
      {{1024, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256}, false},
      {{128, 18432, 6144, kLiteRtNvidiaGemmGateNone, 256}, false},
      {{128, 6144, 36864, kLiteRtNvidiaGemmGateNone, 256}, false},
  };
  for (const BlockCase& block_case : cases) {
    const LiteRtNvidiaGemmShape& shape = block_case.shape;
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape));
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/77003311u);
    const FixedProduct repeated = RepeatScalesPerSegment(product);
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&repeated.shape));
    for (const bool normed : {false, true}) {
      for (const int32_t async_mode : {-1, 0, 1}) {
        if (!block_case.every_variant && (normed || async_mode >= 0)) continue;
        if (block_case.every_variant && async_mode < 0) continue;
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << shape.rows << " input_size="
                     << shape.input_size << " output_size=" << shape.output_size
                     << " gate=" << shape.gate << " scale_block="
                     << shape.scale_block << " normed=" << normed
                     << " async=" << async_mode);
        ScopedGemmAsyncPipeline async_guard(async_mode);
        const std::vector<uint16_t> blocks =
            LaunchFixedProduct(product, normed);
        const std::vector<uint16_t> segments =
            LaunchFixedProduct(repeated, normed);
        ASSERT_FALSE(blocks.empty());
        ASSERT_EQ(blocks.size(), segments.size());
        EXPECT_EQ(std::memcmp(blocks.data(), segments.data(),
                              blocks.size() * sizeof(uint16_t)),
                  0);
        // No output is left as the launch found it.
        EXPECT_EQ(std::count(blocks.begin(), blocks.end(), 0xffff), 0);
      }
    }
  }
}

TEST(SubbyteGemmTest, ScaleBlocksMatchReference) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  RunCase({{128, 6144, 704, kLiteRtNvidiaGemmGateNone, 256},
           Rows::kOutliers,
           1.0f});
  RunCase({{1024, 4096, 258, kLiteRtNvidiaGemmGateNone, 256},
           Rows::kUniform,
           1.0f});
  RunCase(
      {{128, 18432, 256, kLiteRtNvidiaGemmGateNone, 256}, Rows::kSparse, 2.0f});
  RunCase(
      {{256, 2112, 512, kLiteRtNvidiaGemmGateSilu, 96}, Rows::kOutliers, 1.0f});
  RunCase({{128, 2816, 704, kLiteRtNvidiaGemmGateGeluTanh, 704},
           Rows::kUniform,
           1.0f});
}

// FP32 zero points beside the product's scales, a function of the seed:
// fractions in [-8, 7.5) that FP16 does not hold, with whole numbers and
// zeros among them.
std::vector<float> MakeZeroPoints(const FixedProduct& product, uint32_t seed) {
  std::vector<float> zero_points(product.scales.size());
  uint32_t state = seed * 2246822519u + 374761393u;
  if (state == 0) state = 1;
  for (size_t i = 0; i < zero_points.size(); ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    const float unit = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    float value = -0.25f + 7.75f * unit;
    if (i % 13 == 5) value = std::round(value);
    if (i % 29 == 7) value = 0.0f;
    zero_points[i] = value;
  }
  return zero_points;
}

// The BF16 bits LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints gives for the
// product with `zero_points` (null: none), with the fused norm of its rows
// when `normed`, launched directly or replayed from a captured CUDA graph.
// Empty after a failure.
std::vector<uint16_t> LaunchZeroPointProduct(
    const FixedProduct& product, const std::vector<float>* zero_points,
    bool normed, bool capture_graph = false) {
  const LiteRtNvidiaGemmShape& shape = product.shape;
  std::vector<uint16_t> output;
  auto activation = Upload(product.activation);
  auto weights = Upload(product.weights);
  auto scales = Upload(product.scales);
  auto norm_scale = Upload(product.norm_scale);
  CudaAllocation zero_points_device;
  if (zero_points != nullptr) zero_points_device = Upload(*zero_points);
  const size_t output_bytes =
      static_cast<size_t>(shape.rows) * shape.output_size * sizeof(uint16_t);
  auto output_device = AllocateCuda(output_bytes);
  const size_t workspace_bytes =
      zero_points != nullptr
          ? LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&shape)
          : LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape);
  EXPECT_GT(workspace_bytes, 0u);
  auto workspace = AllocateCuda(workspace_bytes);
  if (activation == nullptr || weights == nullptr || scales == nullptr ||
      norm_scale == nullptr || output_device == nullptr ||
      workspace == nullptr ||
      (zero_points != nullptr && zero_points_device == nullptr)) {
    return output;
  }
  EXPECT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
  const auto launch = [&](cudaStream_t stream) {
    return LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
        &shape, activation.get(),
        normed ? static_cast<const float*>(norm_scale.get()) : nullptr,
        kFixedNormEps, kFixedNormMultiplier,
        static_cast<const uint8_t*>(weights.get()), scales.get(),
        static_cast<const float*>(zero_points_device.get()),
        output_device.get(), workspace.get(), stream);
  };
  cudaError_t status = cudaSuccess;
  if (capture_graph) {
    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    status = launch(stream);
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    // The capture ran nothing: the outputs are those of the replay.
    EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
  } else {
    status = launch(nullptr);
  }
  EXPECT_EQ(status, cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  if (status != cudaSuccess) return output;
  output.resize(static_cast<size_t>(shape.rows) * shape.output_size);
  EXPECT_EQ(cudaMemcpy(output.data(), output_device.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return output;
}

// The activation pre-pass of the product on the device: the scale of each
// row and its scaled FP16 bits, in the row's order.
struct ScaledRows {
  std::vector<float> row_scale;
  std::vector<uint16_t> scaled;
};

ScaledRows DownloadScaledRows(const FixedProduct& product, bool normed) {
  const int rows = product.shape.rows;
  const int input = product.shape.input_size;
  ScaledRows result;
  auto activation = Upload(product.activation);
  auto norm_scale = Upload(product.norm_scale);
  const size_t scaled_bytes =
      static_cast<size_t>(rows) * input * sizeof(uint16_t);
  auto row_scale = AllocateCuda(rows * sizeof(float));
  auto scaled = AllocateCuda(scaled_bytes);
  if (activation == nullptr || norm_scale == nullptr || row_scale == nullptr ||
      scaled == nullptr) {
    return result;
  }
  const cudaError_t status = LiteRtNvidiaLaunchGemmScaleRowsNormed(
      activation.get(), /*row_indices=*/nullptr, rows, input,
      normed ? static_cast<const float*>(norm_scale.get()) : nullptr,
      kFixedNormEps, kFixedNormMultiplier, static_cast<float*>(row_scale.get()),
      scaled.get(), /*stream=*/nullptr);
  EXPECT_EQ(status, cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  if (status != cudaSuccess) return result;
  result.row_scale.resize(rows);
  EXPECT_EQ(cudaMemcpy(result.row_scale.data(), row_scale.get(),
                       rows * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  // The device lays the rows out as [row tile][64-dim chunk][row][64].
  std::vector<uint16_t> tiles(static_cast<size_t>(rows) * input);
  EXPECT_EQ(cudaMemcpy(tiles.data(), scaled.get(), scaled_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  result.scaled.resize(tiles.size());
  for (int row = 0; row < rows; ++row) {
    const uint16_t* tile =
        tiles.data() + static_cast<size_t>(row / 128) * 128 * input;
    for (int dim = 0; dim < input; ++dim) {
      result.scaled[static_cast<size_t>(row) * input + dim] =
          tile[static_cast<size_t>(dim / 64) * (128 * 64) + (row % 128) * 64 +
               dim % 64];
    }
  }
  return result;
}

// The spacing of BF16 values at `value`: 8 significant bits.
double Bf16Ulp(float value) {
  const float magnitude = std::fabs(value);
  if (magnitude < std::numeric_limits<float>::min()) {
    return std::ldexp(1.0, -133);
  }
  return std::ldexp(1.0, std::ilogb(magnitude) - 7);
}

double Bf16RoundingError(double value) {
  return Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(value))) - value;
}

TEST(SubbyteGemmTest, ZeroPointWorkspaceHoldsTheBlockSums) {
  const LiteRtNvidiaGemmShape shape = {1024, 6144, 7168,
                                       kLiteRtNvidiaGemmGateNone, 256};
  // A float per row and scale block follows the workspace of the launch
  // without zero points.
  const size_t plain = LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape);
  const size_t with_sums =
      LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&shape);
  EXPECT_GE(with_sums, plain + 1024u * 24u * sizeof(float));
  EXPECT_LT(with_sums, plain + 1024u * 24u * sizeof(float) + 256u);
  LiteRtNvidiaGemmShape narrow = shape;
  narrow.scale_block = 32;
  EXPECT_GE(LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&narrow),
            LiteRtNvidiaSubbyteGemmWorkspaceBytes(&narrow) +
                1024u * 192u * sizeof(float));
  // Zero points lie beside blockwise scales: none per channel, nor for a
  // shape the GEMM does not take.
  LiteRtNvidiaGemmShape per_channel = shape;
  per_channel.scale_block = 0;
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&per_channel), 0u);
  LiteRtNvidiaGemmShape odd_rows = shape;
  odd_rows.rows = 100;
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&odd_rows), 0u);
  EXPECT_EQ(LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(nullptr), 0u);
}

TEST(SubbyteGemmTest, ZeroPointLaunchRejectsInvalidArguments) {
  uint16_t sentinel = 0;
  uint8_t weights = 0;
  float zero_point = 0.0f;
  float sums = 0.0f;
  LiteRtNvidiaGemmShape shape = {128, 256, 128, kLiteRtNvidiaGemmGateNone, 256};
  // Zero points without blockwise scales.
  LiteRtNvidiaGemmShape per_channel = shape;
  per_channel.scale_block = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
                &per_channel, &sentinel, nullptr, 0.0f, 1.0f, &weights,
                &sentinel, &zero_point, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  // Missing arguments, and a shape the GEMM does not take.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
                nullptr, &sentinel, nullptr, 0.0f, 1.0f, &weights, &sentinel,
                &zero_point, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
                &shape, nullptr, nullptr, 0.0f, 1.0f, &weights, &sentinel,
                &zero_point, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
                &shape, &sentinel, nullptr, 0.0f, 1.0f, &weights, &sentinel,
                &zero_point, &sentinel, nullptr, nullptr),
            cudaErrorInvalidValue);
  shape.scale_block = 96;  // does not divide 256 input dims
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
                &shape, &sentinel, nullptr, 0.0f, 1.0f, &weights, &sentinel,
                &zero_point, &sentinel, &sentinel, nullptr),
            cudaErrorInvalidValue);
  // The block sums: rows in tiles of 128, whole blocks, both buffers.
  EXPECT_EQ(
      LiteRtNvidiaLaunchGemmBlockSums(nullptr, 128, 256, 256, &sums, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchGemmBlockSums(&sentinel, 128, 256, 256, nullptr,
                                            nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchGemmBlockSums(&sentinel, 100, 256, 256, &sums, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchGemmBlockSums(&sentinel, 128, 256, 96, &sums, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchGemmBlockSums(&sentinel, 128, 256, 0, &sums, nullptr),
      cudaErrorInvalidValue);
}

// Existing models: the launch that takes zero points, given none, is the
// launch without them, for per-channel scales and scale blocks of 32: the
// goldens are the bits of the unchanged launch in this binary. And scale
// blocks of 32 with zero points that are all zero, which take the new kernel
// and its block sums, give the same bits too: the products of that kernel
// are those of the kernel for blocks of 32, and a term of zero changes none.
TEST(SubbyteGemmTest, Block32WithoutZeroPointsIsTheUnchangedLaunchBitForBit) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  const LiteRtNvidiaGemmShape shapes[] = {
      {128, 64, 128, kLiteRtNvidiaGemmGateNone, 32},
      {128, 2816, 704, kLiteRtNvidiaGemmGateNone, 32},
      {256, 832, 200, kLiteRtNvidiaGemmGateGeluErf, 32},
      {256, 2112, 258, kLiteRtNvidiaGemmGateSilu, 32},
      {128, 2816, 704, kLiteRtNvidiaGemmGateGeluTanh, 32},
      {256, 2112, 256, kLiteRtNvidiaGemmGateNone, 0},
      {128, 1536, 250, kLiteRtNvidiaGemmGateSilu, 0},
      {128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 32},
      {1024, 4096, 6144, kLiteRtNvidiaGemmGateNone, 32},
      {1024, 6144, 1024, kLiteRtNvidiaGemmGateNone, 32},
      {128, 18432, 512, kLiteRtNvidiaGemmGateNone, 32},
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/20261219u);
    // +0 and -0.
    std::vector<float> zeros(product.scales.size(), 0.0f);
    for (size_t i = 0; i < zeros.size(); i += 3) zeros[i] = -0.0f;
    for (const bool normed : {false, true}) {
      for (const int32_t async_mode : {0, 1}) {
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << shape.rows << " input_size="
                     << shape.input_size << " output_size=" << shape.output_size
                     << " gate=" << shape.gate
                     << " scale_block=" << shape.scale_block
                     << " normed=" << normed << " async=" << async_mode);
        ScopedGemmAsyncPipeline async_guard(async_mode);
        const std::vector<uint16_t> golden =
            LaunchFixedProduct(product, normed);
        ASSERT_FALSE(golden.empty());
        const std::vector<uint16_t> without =
            LaunchZeroPointProduct(product, /*zero_points=*/nullptr, normed);
        ASSERT_EQ(without.size(), golden.size());
        EXPECT_EQ(std::memcmp(without.data(), golden.data(),
                              golden.size() * sizeof(uint16_t)),
                  0);
        if (shape.scale_block == 0) continue;
        const std::vector<uint16_t> with_zeros =
            LaunchZeroPointProduct(product, &zeros, normed);
        ASSERT_EQ(with_zeros.size(), golden.size());
        EXPECT_EQ(std::memcmp(with_zeros.data(), golden.data(),
                              golden.size() * sizeof(uint16_t)),
                  0);
      }
    }
  }
}

// The pre-pass of a row and its block sums are what the host reference
// computes, bit for bit: the scaled FP16 rows without a norm, and the block
// sums of the device's scaled rows with and without one, for block sizes of
// one segment, of a power of two of them and of other counts.
TEST(SubbyteGemmTest, BlockSumsMatchHostReferenceBitForBit) {
  struct SumCase {
    int rows;
    int input_size;
    int scale_block;
  };
  const SumCase cases[] = {
      {128, 64, 32},     {128, 704, 352},   {256, 2112, 96},   {128, 6144, 256},
      {1024, 4096, 256}, {128, 18432, 256}, {128, 6144, 6144}, {256, 2816, 32},
  };
  for (const SumCase& sum_case : cases) {
    const int rows = sum_case.rows;
    const int input = sum_case.input_size;
    const int block = sum_case.scale_block;
    const int blocks = input / block;
    FixedProduct product = MakeFixedProduct(
        {rows, input, 2, kLiteRtNvidiaGemmGateNone, block}, /*seed=*/4401u);
    // A row of zeros and rows with values far below the row's largest, which
    // FP16 holds as subnormals or not at all.
    for (int k = 0; k < input; ++k) {
      product.activation[static_cast<size_t>(rows - 1) * input + k] = 0;
      if (k % 5 != 0) {
        product.activation[static_cast<size_t>(rows / 2) * input + k] =
            FloatToBf16Bits(static_cast<float>(k % 7 - 3) * 3.0e-7f);
      }
    }
    for (const bool normed : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " input_size=" << input
                   << " scale_block=" << block << " normed=" << normed);
      const ScaledRows device = DownloadScaledRows(product, normed);
      ASSERT_EQ(device.scaled.size(), product.activation.size());
      if (!normed) {
        std::vector<uint16_t> scaled(input);
        for (int row = 0; row < rows; ++row) {
          const float scale = litert::nvidia::subbyte_gemm::ScaleRowReference(
              product.activation.data() + static_cast<size_t>(row) * input,
              input, scaled.data());
          ASSERT_EQ(device.row_scale[row], scale) << "row=" << row;
          ASSERT_EQ(std::memcmp(
                        scaled.data(),
                        device.scaled.data() + static_cast<size_t>(row) * input,
                        input * sizeof(uint16_t)),
                    0)
              << "row=" << row;
        }
      }
      // The block sums of the device's own pre-pass output.
      auto activation = Upload(product.activation);
      auto norm_scale = Upload(product.norm_scale);
      auto row_scale = AllocateCuda(rows * sizeof(float));
      auto scaled_device =
          AllocateCuda(static_cast<size_t>(rows) * input * sizeof(uint16_t));
      const size_t sums_bytes =
          static_cast<size_t>(rows) * blocks * sizeof(float);
      auto sums_device = AllocateCuda(sums_bytes);
      ASSERT_EQ(cudaMemset(sums_device.get(), 0xff, sums_bytes), cudaSuccess);
      ASSERT_EQ(
          LiteRtNvidiaLaunchGemmScaleRowsNormed(
              activation.get(), nullptr, rows, input,
              normed ? static_cast<const float*>(norm_scale.get()) : nullptr,
              kFixedNormEps, kFixedNormMultiplier,
              static_cast<float*>(row_scale.get()), scaled_device.get(),
              nullptr),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchGemmBlockSums(
                    scaled_device.get(), rows, input, block,
                    static_cast<float*>(sums_device.get()), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<float> sums(static_cast<size_t>(rows) * blocks);
      ASSERT_EQ(cudaMemcpy(sums.data(), sums_device.get(), sums_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      std::vector<float> expected(blocks);
      for (int row = 0; row < rows; ++row) {
        litert::nvidia::subbyte_gemm::BlockSumsReference(
            device.scaled.data() + static_cast<size_t>(row) * input, input,
            block, expected.data());
        ASSERT_EQ(std::memcmp(expected.data(),
                              sums.data() + static_cast<size_t>(row) * blocks,
                              blocks * sizeof(float)),
                  0)
            << "row=" << row;
      }
    }
  }
}

// What the zero points add to a launch, on every output: the launch with
// zero points gives the outputs of the same product without them, through
// the kernels for scale blocks of 32 that this change leaves as they were
// (the scales repeated per 32 input dims), plus the zero points' term that
// the host computes in FP32 from the device's scaled rows, bit for bit as
// the kernel does. Both launches round their FP32 sum to BF16, so an output
// differs from that sum by at most half a BF16 step of each of the two
// results, plus the rounding of one FP32 addition (2^-22 of the terms).
void ExpectZeroPointsAddTheirTerm(const FixedProduct& product,
                                  const std::vector<float>& zero_points,
                                  bool normed) {
  using litert::nvidia::subbyte_gemm::BlockSumsReference;
  using litert::nvidia::subbyte_gemm::ZeroPointTermReference;
  const LiteRtNvidiaGemmShape& shape = product.shape;
  ASSERT_EQ(shape.gate, kLiteRtNvidiaGemmGateNone);
  const int input = shape.input_size;
  const int output = shape.output_size;
  const int blocks = input / shape.scale_block;
  const std::vector<uint16_t> actual =
      LaunchZeroPointProduct(product, &zero_points, normed);
  const std::vector<uint16_t> products = LaunchFixedProduct(
      shape.scale_block == 32 ? product : RepeatScalesPerSegment(product),
      normed);
  const ScaledRows rows = DownloadScaledRows(product, normed);
  ASSERT_EQ(actual.size(), static_cast<size_t>(shape.rows) * output);
  ASSERT_EQ(products.size(), actual.size());
  ASSERT_EQ(rows.scaled.size(), product.activation.size());
  std::vector<float> sums(blocks);
  size_t failures = 0;
  double worst = 0.0;
  double largest_term = 0.0;
  for (int row = 0; row < shape.rows; ++row) {
    BlockSumsReference(rows.scaled.data() + static_cast<size_t>(row) * input,
                       input, shape.scale_block, sums.data());
    for (int n = 0; n < output; ++n) {
      const float term = ZeroPointTermReference(
          sums.data(), product.scales.data() + static_cast<size_t>(n) * blocks,
          zero_points.data() + static_cast<size_t>(n) * blocks, blocks);
      // The kernel multiplies the sum of both terms by the reciprocal of the
      // row's scale, a power of two.
      const double added = static_cast<double>(term) / rows.row_scale[row];
      const size_t index = static_cast<size_t>(row) * output + n;
      const float base = Bf16BitsToFloat(products[index]);
      const float value = Bf16BitsToFloat(actual[index]);
      const double bound = 0.5 * Bf16Ulp(base) + 0.5 * Bf16Ulp(value) +
                           std::ldexp(std::fabs(base) + std::fabs(added), -22);
      const double error = std::fabs(value - (base + added));
      worst = std::max(worst, error / bound);
      largest_term = std::max(largest_term, std::fabs(added));
      if (!(error <= bound)) {
        if (++failures <= 5) {
          ADD_FAILURE() << "row=" << row << " channel=" << n << " output "
                        << value << " product " << base << " zero-point term "
                        << added << " error " << error << " bound " << bound;
        }
      }
    }
  }
  EXPECT_EQ(failures, 0u);
  // The term is no rounding error: it moves outputs.
  EXPECT_GT(largest_term, 0.0);
  std::printf(
      "[gemm-zero-points] rows=%d input=%d output=%d block=%d normed=%d: "
      "largest |output - (block-32 output + host term)| = %.3f of its bound, "
      "largest term %.4g\n",
      shape.rows, input, output, shape.scale_block, normed ? 1 : 0, worst,
      largest_term);
}

TEST(SubbyteGemmTest, ZeroPointsAddTheirTermToTheBlock32Outputs) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  struct TermCase {
    LiteRtNvidiaGemmShape shape;
    bool every_variant;  // norm and both pipelines, or the default launch
  };
  // Scale blocks of 256 with zero points at 128 and 1,024 rows, over rows of
  // 6,144, 4,096 and 18,432 input dims and up to 36,864 channels; blocks of
  // 32 and of segment counts that are no power of two; a partial last column
  // tile; odd chunk counts.
  const TermCase cases[] = {
      {{128, 64, 128, kLiteRtNvidiaGemmGateNone, 32}, true},
      {{128, 704, 258, kLiteRtNvidiaGemmGateNone, 352}, true},
      {{256, 2112, 130, kLiteRtNvidiaGemmGateNone, 96}, true},
      {{128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256}, true},
      {{1024, 4096, 6144, kLiteRtNvidiaGemmGateNone, 256}, true},
      {{1024, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256}, false},
      {{128, 18432, 6144, kLiteRtNvidiaGemmGateNone, 256}, false},
      {{128, 6144, 36864, kLiteRtNvidiaGemmGateNone, 256}, false},
  };
  for (const TermCase& term_case : cases) {
    const LiteRtNvidiaGemmShape& shape = term_case.shape;
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/90210u);
    const std::vector<float> zero_points =
        MakeZeroPoints(product, /*seed=*/31337u);
    for (const bool normed : {false, true}) {
      for (const int32_t async_mode : {-1, 0, 1}) {
        if (!term_case.every_variant && (normed || async_mode >= 0)) continue;
        if (term_case.every_variant && async_mode < 0) continue;
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << shape.rows << " input_size="
                     << shape.input_size << " output_size=" << shape.output_size
                     << " scale_block=" << shape.scale_block
                     << " normed=" << normed << " async=" << async_mode);
        ScopedGemmAsyncPipeline async_guard(async_mode);
        ASSERT_NO_FATAL_FAILURE(
            ExpectZeroPointsAddTheirTerm(product, zero_points, normed));
      }
    }
  }
}

// The launch with zero points against the product it is, on a sample of
// rows: y = sum_k x[k] * s[block(k)] * (q[k] - z[block(k)]) in double, and
// the two terms sum_k x[k] * (q[k] * s) + sum_b blocksum(x)[b] * -(s * z)[b]
// that the host computes in FP32. The zero points include values that FP16
// does not hold, the weights -8. Per row, the error (L2 over the channels)
// is within 1.5 times the BF16 rounding of the result plus what the GEMM's
// own test (RunCase) grants the product term, 1.5 times its BF16 rounding
// plus 1e-4 of it: the zero points' term is computed in FP32 and adds none
// of its own. Gated products, where the terms do not separate, are held to
// RunCase's bound on the result.
void ExpectZeroPointsMatchReferences(const FixedProduct& product,
                                     const std::vector<float>& zero_points,
                                     int channel_step) {
  using litert::nvidia::subbyte_gemm::AffineDotReference;
  using litert::nvidia::subbyte_gemm::TwoTermReference;
  using litert::nvidia::subbyte_gemm::TwoTerms;
  const LiteRtNvidiaGemmShape& shape = product.shape;
  const int input = shape.input_size;
  const int output = shape.output_size;
  const int block = shape.scale_block;
  const int blocks = input / block;
  const std::vector<uint16_t> actual =
      LaunchZeroPointProduct(product, &zero_points, /*normed=*/false);
  ASSERT_EQ(actual.size(), static_cast<size_t>(shape.rows) * output);
  double worst_of_bound = 0.0;
  double worst_relative = 0.0;
  for (int row = 0; row < shape.rows; ++row) {
    if (row != 0 && row != 127 && row != shape.rows - 128 &&
        row != shape.rows - 1 && row % 89 != 0) {
      continue;
    }
    const uint16_t* x =
        product.activation.data() + static_cast<size_t>(row) * input;
    const auto packed = [&](int channel) {
      return product.weights.data() + static_cast<size_t>(channel) * input / 2;
    };
    const auto scales = [&](int channel) {
      return product.scales.data() + static_cast<size_t>(channel) * blocks;
    };
    const auto zeros = [&](int channel) {
      return zero_points.data() + static_cast<size_t>(channel) * blocks;
    };
    double error = 0.0, two_term_error = 0.0, rounding = 0.0, norm = 0.0;
    double product_rounding = 0.0, product_norm = 0.0, term_norm = 0.0;
    for (int n = 0; n < output;
         n += (n + channel_step < output ? channel_step : 1)) {
      const double value =
          Bf16BitsToFloat(actual[static_cast<size_t>(row) * output + n]);
      ASSERT_TRUE(std::isfinite(value)) << "row=" << row << " channel=" << n;
      double expected = 0.0;
      double two_terms = 0.0;
      if (shape.gate == 0) {
        expected =
            AffineDotReference(x, packed(n), scales(n), zeros(n), input, block);
        const double products =
            AffineDotReference(x, packed(n), scales(n), nullptr, input, block);
        const TwoTerms terms =
            TwoTermReference(x, packed(n), scales(n), zeros(n), input, block);
        two_terms = static_cast<double>(terms.product + terms.zero_point);
        product_rounding +=
            Bf16RoundingError(products) * Bf16RoundingError(products);
        product_norm += products * products;
        term_norm += (expected - products) * (expected - products);
      } else {
        const double gate =
            AffineDotReference(x, packed(n), scales(n), zeros(n), input, block);
        const double up =
            AffineDotReference(x, packed(output + n), scales(output + n),
                               zeros(output + n), input, block);
        expected = Gelu(gate, shape.gate) * up;
        const TwoTerms gate_terms =
            TwoTermReference(x, packed(n), scales(n), zeros(n), input, block);
        const TwoTerms up_terms =
            TwoTermReference(x, packed(output + n), scales(output + n),
                             zeros(output + n), input, block);
        two_terms = Gelu(static_cast<double>(gate_terms.product +
                                             gate_terms.zero_point),
                         shape.gate) *
                    static_cast<double>(up_terms.product + up_terms.zero_point);
      }
      error += (value - expected) * (value - expected);
      two_term_error += (value - two_terms) * (value - two_terms);
      rounding += Bf16RoundingError(expected) * Bf16RoundingError(expected);
      norm += expected * expected;
    }
    ASSERT_GT(norm, 0.0);
    const double bound = 1.5 * std::sqrt(rounding) +
                         (shape.gate == 0 ? 1.5 * std::sqrt(product_rounding) +
                                                1e-4 * std::sqrt(product_norm)
                                          : 1e-4 * std::sqrt(norm));
    EXPECT_LE(std::sqrt(error), bound)
        << "row=" << row << " relative error " << std::sqrt(error / norm)
        << ", of rounding " << std::sqrt(rounding / norm);
    // The FP32 sums of the host's two terms add 1e-5 of the terms at most.
    EXPECT_LE(std::sqrt(two_term_error),
              bound + 1e-5 * (std::sqrt(shape.gate == 0 ? product_norm : norm) +
                              std::sqrt(term_norm)))
        << "row=" << row << " relative error of the two-term form "
        << std::sqrt(two_term_error / norm);
    worst_of_bound = std::max(worst_of_bound, std::sqrt(error) / bound);
    worst_relative = std::max(worst_relative, std::sqrt(error / norm));
  }
  std::printf(
      "[gemm-zero-points] rows=%d input=%d output=%d gate=%d block=%d: "
      "largest row error %.3g of the result, %.3f of the bound\n",
      shape.rows, input, output, shape.gate, block, worst_relative,
      worst_of_bound);
}

TEST(SubbyteGemmTest, ZeroPointsMatchReferences) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  struct ReferenceCase {
    LiteRtNvidiaGemmShape shape;
    int channel_step;  // every channel, or a sample of them
  };
  // Scale blocks of 256 at 128 and 1,024 rows: tall, wide and many-channel
  // products, with and without a gate; and other block sizes.
  const ReferenceCase cases[] = {
      {{128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256}, 5},
      {{1024, 4096, 6144, kLiteRtNvidiaGemmGateNone, 256}, 13},
      {{1024, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256}, 17},
      {{128, 18432, 6144, kLiteRtNvidiaGemmGateNone, 256}, 11},
      {{128, 6144, 36864, kLiteRtNvidiaGemmGateNone, 256}, 23},
      {{128, 6144, 1024, kLiteRtNvidiaGemmGateSilu, 256}, 1},
      {{1024, 4096, 258, kLiteRtNvidiaGemmGateGeluTanh, 256}, 1},
      {{256, 2112, 130, kLiteRtNvidiaGemmGateNone, 96}, 1},
      {{128, 704, 256, kLiteRtNvidiaGemmGateGeluErf, 352}, 1},
      {{128, 2816, 704, kLiteRtNvidiaGemmGateNone, 32}, 1},
  };
  for (const ReferenceCase& reference_case : cases) {
    const LiteRtNvidiaGemmShape& shape = reference_case.shape;
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << shape.rows << " input_size=" << shape.input_size
                 << " output_size=" << shape.output_size << " gate="
                 << shape.gate << " scale_block=" << shape.scale_block);
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/5551212u);
    const std::vector<float> zero_points =
        MakeZeroPoints(product, /*seed=*/8675309u);
    // The data holds what the test is about: -8 among the weights, and zero
    // points that FP16 does not hold.
    size_t minus_eight = 0;
    for (const uint8_t byte : product.weights) {
      minus_eight += (byte & 0x0f) == 0x08;
      minus_eight += (byte & 0xf0) == 0x80;
    }
    EXPECT_GT(minus_eight, product.weights.size() / 16);
    size_t not_fp16 = 0;
    for (const float zero_point : zero_points) {
      not_fp16 += litert::nvidia::subbyte_gemm::HalfValueOf(
                      litert::nvidia::subbyte_gemm::HalfBitsOf(zero_point)) !=
                  zero_point;
    }
    EXPECT_GT(not_fp16, zero_points.size() / 2);
    ASSERT_NO_FATAL_FAILURE(ExpectZeroPointsMatchReferences(
        product, zero_points, reference_case.channel_step));
  }
}

// Zero points of zero add nothing, bit for bit, at any block size and with a
// gate; and a launch with zero points gives the same bits through both
// pipelines and replayed from a captured CUDA graph.
TEST(SubbyteGemmTest, ZeroPointLaunchesAgreeBitForBit) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  const LiteRtNvidiaGemmShape shapes[] = {
      {128, 6144, 1024, kLiteRtNvidiaGemmGateSilu, 256},
      {256, 2112, 258, kLiteRtNvidiaGemmGateGeluTanh, 96},
      {128, 704, 256, kLiteRtNvidiaGemmGateGeluErf, 352},
      {1024, 4096, 1024, kLiteRtNvidiaGemmGateNone, 256},
      {128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256},
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/1234567u);
    const std::vector<float> zeros(product.scales.size(), 0.0f);
    const std::vector<float> zero_points =
        MakeZeroPoints(product, /*seed=*/7654321u);
    for (const bool normed : {false, true}) {
      SCOPED_TRACE(
          ::testing::Message()
          << "rows=" << shape.rows << " input_size=" << shape.input_size
          << " output_size=" << shape.output_size << " gate=" << shape.gate
          << " scale_block=" << shape.scale_block << " normed=" << normed);
      std::vector<uint16_t> without, with_zeros, sync, async, graph;
      {
        ScopedGemmAsyncPipeline async_guard(0);
        without = LaunchFixedProduct(product, normed);
        with_zeros = LaunchZeroPointProduct(product, &zeros, normed);
        sync = LaunchZeroPointProduct(product, &zero_points, normed);
      }
      {
        ScopedGemmAsyncPipeline async_guard(1);
        async = LaunchZeroPointProduct(product, &zero_points, normed);
      }
      graph = LaunchZeroPointProduct(product, &zero_points, normed,
                                     /*capture_graph=*/true);
      ASSERT_FALSE(without.empty());
      ASSERT_FALSE(sync.empty());
      EXPECT_EQ(with_zeros, without);
      EXPECT_EQ(async, sync);
      EXPECT_EQ(graph, sync);
      // The zero points change the outputs.
      EXPECT_NE(sync, without);
    }
  }
}

// Exercises the tiled shared-memory zero-point reduction across block-count
// tile boundaries (1, 15, 16, 17, 32, 33 blocks), both plain and gated.
TEST(SubbyteGemmTest, ZeroPointsMultiTileBlockBoundariesMatchReference) {
  if (!LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 81 KB of "
                    "shared memory per block.";
  }
  const LiteRtNvidiaGemmShape shapes[] = {
      {128, 64, 130, kLiteRtNvidiaGemmGateNone, 64},     // 1 block
      {128, 960, 256, kLiteRtNvidiaGemmGateNone, 64},    // 15 blocks
      {128, 4096, 258, kLiteRtNvidiaGemmGateNone, 256},  // 16 blocks (1 tile)
      {128, 1088, 256, kLiteRtNvidiaGemmGateNone, 64},   // 17 blocks (1+1)
      {128, 8192, 130, kLiteRtNvidiaGemmGateNone, 256},  // 32 blocks (2 tiles)
      {128, 2112, 258, kLiteRtNvidiaGemmGateNone, 64},   // 33 blocks (2+1)
      {128, 1088, 256, kLiteRtNvidiaGemmGateSilu, 64},   // 17 blocks gated
      {128, 2112, 130, kLiteRtNvidiaGemmGateSilu, 64},   // 33 blocks gated
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << shape.rows << " input_size=" << shape.input_size
                 << " output_size=" << shape.output_size
                 << " gate=" << shape.gate
                 << " scale_block=" << shape.scale_block);
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/424242u);
    const std::vector<float> zero_points =
        MakeZeroPoints(product, /*seed=*/535353u);
    const std::vector<float> zeros(product.scales.size(), 0.0f);
    if (shape.gate == kLiteRtNvidiaGemmGateNone) {
      ASSERT_NO_FATAL_FAILURE(
          ExpectZeroPointsAddTheirTerm(product, zero_points, /*normed=*/true));
    } else {
      ASSERT_NO_FATAL_FAILURE(
          ExpectZeroPointsMatchReferences(product, zero_points,
                                          /*channel_step=*/1));
    }
    std::vector<uint16_t> without, with_zeros, sync, async;
    {
      ScopedGemmAsyncPipeline async_guard(0);
      without = LaunchFixedProduct(product, /*normed=*/false);
      with_zeros = LaunchZeroPointProduct(product, &zeros, /*normed=*/false);
      sync = LaunchZeroPointProduct(product, &zero_points, /*normed=*/false);
    }
    {
      ScopedGemmAsyncPipeline async_guard(1);
      async = LaunchZeroPointProduct(product, &zero_points, /*normed=*/false);
    }
    EXPECT_EQ(with_zeros, without);
    EXPECT_EQ(async, sync);
  }
}

// Times the launch at prefill shapes with scale blocks of 256 (not a
// correctness test): SUBBYTE_GEMM_TIMING=1 prints microseconds per launch
// with the scales repeated per 32 input dims (the launch as it was), with
// blocks of 256, and with zero points.
TEST(SubbyteGemmTest, TimesZeroPointShapes) {
  if (std::getenv("SUBBYTE_GEMM_TIMING") == nullptr ||
      !LiteRtNvidiaSubbyteGemmAvailable()) {
    GTEST_SKIP() << "Set SUBBYTE_GEMM_TIMING=1 on a capable GPU.";
  }
  const LiteRtNvidiaGemmShape shapes[] = {
      {1024, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256},
      {1024, 4096, 6144, kLiteRtNvidiaGemmGateNone, 256},
      {1024, 6144, 36864, kLiteRtNvidiaGemmGateNone, 256},
      {1024, 18432, 6144, kLiteRtNvidiaGemmGateNone, 256},
      {128, 6144, 7168, kLiteRtNvidiaGemmGateNone, 256},
      {128, 4096, 6144, kLiteRtNvidiaGemmGateNone, 256},
      {128, 6144, 36864, kLiteRtNvidiaGemmGateNone, 256},
      {128, 18432, 6144, kLiteRtNvidiaGemmGateNone, 256},
  };
  for (const LiteRtNvidiaGemmShape& shape : shapes) {
    const FixedProduct product = MakeFixedProduct(shape, /*seed=*/42u);
    const FixedProduct repeated = RepeatScalesPerSegment(product);
    const std::vector<float> zero_points =
        MakeZeroPoints(product, /*seed=*/43u);
    auto activation = Upload(product.activation);
    auto weights = Upload(product.weights);
    auto scales = Upload(product.scales);
    auto repeated_scales = Upload(repeated.scales);
    auto zero_points_device = Upload(zero_points);
    auto output = AllocateCuda(static_cast<size_t>(shape.rows) *
                               shape.output_size * sizeof(uint16_t));
    auto workspace =
        AllocateCuda(LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&shape));
    ASSERT_NE(output, nullptr);
    ASSERT_NE(workspace, nullptr);
    struct Variant {
      const char* name;
      const LiteRtNvidiaGemmShape* shape;
      const void* scales;
      const float* zero_points;
    };
    const Variant variants[] = {
        {"block 32 (repeated scales)", &repeated.shape, repeated_scales.get(),
         nullptr},
        {"block 256", &shape, scales.get(), nullptr},
        {"block 256 + zero points", &shape, scales.get(),
         static_cast<const float*>(zero_points_device.get())},
    };
    for (const Variant& variant : variants) {
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
            variant.shape, activation.get(), nullptr, 0.0f, 1.0f,
            static_cast<const uint8_t*>(weights.get()), variant.scales,
            variant.zero_points, output.get(), workspace.get(), nullptr);
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      constexpr int kIterations = 10;
      cudaEventRecord(start);
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      std::printf("[gemm-timing] [%d,%d->%d] %-28s %9.1f us\n", shape.rows,
                  shape.input_size, shape.output_size, variant.name,
                  ms * 1000.0f / kIterations);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    }
  }
}

}  // namespace
