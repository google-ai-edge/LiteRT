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

// The int8 tensor-core GEMM against a double-precision reference: its error
// is the int8 quantization of the activations (a block of 128 dims scaled by
// its largest magnitude) on top of the BF16 output rounding, and the outlier
// dims (the 32 largest over the rows) do not coarsen it. Given the rows'
// positions, the padding past a chunk's rows does not choose those dims.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

namespace {

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaBuffer = std::unique_ptr<void, CudaDeleter>;

CudaBuffer AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  if (cudaMalloc(&pointer, bytes) != cudaSuccess) return nullptr;
  return CudaBuffer(pointer);
}

template <typename T>
CudaBuffer Upload(const std::vector<T>& host) {
  auto device = AllocateCuda(host.size() * sizeof(T));
  if (device != nullptr) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t rounding = ((bits >> 16) & 1u) + 0x7fffu;
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t widened = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

// Positive normal values (the test's weight scales), rounded to nearest.
uint16_t FloatToHalfBits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t exponent = ((bits >> 23) & 0xff) - 127 + 15;
  uint32_t half = (exponent << 10) | ((bits >> 13) & 0x3ff);
  const uint32_t rest = bits & 0x1fff;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1) != 0)) ++half;
  return static_cast<uint16_t>(half);
}

double HalfBitsToDouble(uint16_t bits) {
  return std::ldexp(1.0 + (bits & 0x3ff) / 1024.0, ((bits >> 10) & 0x1f) - 15);
}

double Gelu(double x, int gate) {
  if (gate == kLiteRtNvidiaGemmGateSilu) return x / (1.0 + std::exp(-x));
  if (gate == kLiteRtNvidiaGemmGateGeluTanh) {
    return 0.5 * x *
           (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
  }
  return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865476));
}

enum class Rows {
  kUniform,  // every activation in [-scale, scale), rows of different magnitude
  kChannels,  // sixteen input dims forty times larger in every row (massive
              // activations)
  kSparse,    // mostly zeros, some rows all zeros
  kHuge,  // uniform rows, three of them with an activation past fp16's reach
};

struct Case {
  LiteRtNvidiaGemmShape shape;
  Rows rows;
  bool norm;
};

void RunCase(const Case& test_case) {
  const auto& shape = test_case.shape;
  SCOPED_TRACE(::testing::Message()
               << "rows=" << shape.rows << " input_size=" << shape.input_size
               << " output_size=" << shape.output_size << " gate=" << shape.gate
               << " scale_block=" << shape.scale_block
               << " kind=" << static_cast<int>(test_case.rows)
               << " norm=" << test_case.norm);
  ASSERT_TRUE(LiteRtNvidiaInt8GemmSupports(&shape));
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
    const int k = static_cast<int>(i % input);
    float value = next() * (1.0f + static_cast<float>(row % 7) * 3.0f);
    if (test_case.rows == Rows::kChannels && k % 241 == 7 && k < 241 * 16)
      value *= 40.0f;
    if (test_case.rows == Rows::kSparse && (row % 5 == 3 || i % 11 != 0))
      value = 0.0f;
    if (test_case.rows == Rows::kHuge) {
      // In rows the check samples: the fp16 outlier path would overflow on
      // them.
      if (row == 0 && k == 5) value = 7.0e4f;
      if (row == 89 && k == 1000) value = -3.0e5f;
      if (row == shape.rows - 1 && k == 77) value = 1.2e5f;
    }
    activation[i] = FloatToBf16Bits(value);
  }
  std::vector<uint8_t> weights(static_cast<size_t>(channels) * input / 2);
  for (auto& byte : weights) {
    state = state * 1664525u + 1013904223u;
    byte = static_cast<uint8_t>(state >> 24);
  }
  // BF16 per channel, or fp16 per channel and 32-dim block.
  const bool blockwise = shape.scale_block == 32;
  const int blocks = input / 32;
  std::vector<uint16_t> scales(
      blockwise ? static_cast<size_t>(channels) * blocks : channels);
  for (auto& scale : scales) {
    const float value = 0.002f + 0.004f * std::fabs(next());
    scale = blockwise ? FloatToHalfBits(value) : FloatToBf16Bits(value);
  }
  std::vector<float> norm_scale(input);
  for (auto& s : norm_scale) s = 0.5f + std::fabs(next());
  const float norm_eps = 1e-6f;
  const float norm_multiplier = 1.0f;

  const size_t workspace_bytes = LiteRtNvidiaInt8GemmWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  auto activation_device = Upload(activation);
  auto weights_device = Upload(weights);
  auto scales_device = Upload(scales);
  auto norm_device = Upload(norm_scale);
  const size_t output_bytes =
      static_cast<size_t>(shape.rows) * output * sizeof(uint16_t);
  auto output_device = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_NE(output_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
                &shape, activation_device.get(), /*positions=*/nullptr,
                test_case.norm ? static_cast<const float*>(norm_device.get())
                               : nullptr,
                norm_eps, norm_multiplier,
                static_cast<const uint8_t*>(weights_device.get()),
                scales_device.get(), output_device.get(), workspace.get(),
                /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> actual(static_cast<size_t>(shape.rows) * output);
  ASSERT_EQ(cudaMemcpy(actual.data(), output_device.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  // A sample of rows: the first and last of the first and last tiles, and every
  // 89th.
  for (int row = 0; row < shape.rows; ++row) {
    if (row != 0 && row != 127 && row != shape.rows - 128 &&
        row != shape.rows - 1 && row % 89 != 0)
      continue;
    double factor = 1.0;
    if (test_case.norm) {
      double squares = 0.0;
      for (int k = 0; k < input; ++k) {
        const double a =
            Bf16BitsToFloat(activation[static_cast<size_t>(row) * input + k]);
        squares += a * a;
      }
      factor = 1.0 / std::sqrt(squares / input + norm_eps) * norm_multiplier;
    }
    const auto dot = [&](int channel) {
      const uint8_t* packed =
          weights.data() + static_cast<size_t>(channel) * input / 2;
      double sum = 0.0;
      double block_sum = 0.0;
      for (int k = 0; k < input; ++k) {
        const int nibble = (packed[k / 2] >> ((k & 1) * 4)) & 15;
        double a =
            Bf16BitsToFloat(activation[static_cast<size_t>(row) * input + k]);
        if (test_case.norm) a *= factor * norm_scale[k];
        block_sum += a * ((nibble ^ 8) - 8);
        if (blockwise && (k + 1) % 32 == 0) {
          sum += block_sum *
                 HalfBitsToDouble(
                     scales[static_cast<size_t>(channel) * blocks + k / 32]);
          block_sum = 0.0;
        }
      }
      return blockwise ? sum : block_sum * Bf16BitsToFloat(scales[channel]);
    };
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
    // The int8 activations add a few times the BF16 rounding of the results
    // (measured: 4e-3 of the results' RMS on uniform rows, 2.3e-3 with the
    // outlier channels taken out, 9e-3 for a gated product with a fused norm,
    // against 1.7e-3 of rounding alone). This bounds the kernel's error; the
    // model's quality under it is the LiveCodeBench evaluation's to show.
    EXPECT_LE(std::sqrt(error),
              6.0 * std::sqrt(rounding) + 4e-3 * std::sqrt(norm))
        << "row=" << row << " relative error " << std::sqrt(error / norm)
        << ", of rounding " << std::sqrt(rounding / norm);
  }
}

// The product of `activation` given the rows' `positions` (empty: none), as
// BF16 bits; the weights and scales are the same in every call.
std::vector<uint16_t> Multiply(const LiteRtNvidiaGemmShape& shape,
                               const std::vector<uint16_t>& activation,
                               const std::vector<int32_t>& positions,
                               bool norm) {
  const int input = shape.input_size;
  const int channels =
      shape.gate != 0 ? 2 * shape.output_size : shape.output_size;
  uint32_t state = 12345u;
  std::vector<uint8_t> weights(static_cast<size_t>(channels) * input / 2);
  for (auto& byte : weights) {
    state = state * 1664525u + 1013904223u;
    byte = static_cast<uint8_t>(state >> 24);
  }
  std::vector<uint16_t> scales(channels);
  for (int n = 0; n < channels; ++n)
    scales[n] = FloatToBf16Bits(0.002f + 0.0001f * static_cast<float>(n % 37));
  std::vector<float> norm_scale(input);
  for (int k = 0; k < input; ++k)
    norm_scale[k] = 0.5f + 0.01f * static_cast<float>(k % 97);
  auto activation_device = Upload(activation);
  auto weights_device = Upload(weights);
  auto scales_device = Upload(scales);
  auto norm_device = Upload(norm_scale);
  CudaBuffer positions_device =
      positions.empty() ? CudaBuffer() : Upload(positions);
  const size_t output_bytes =
      static_cast<size_t>(shape.rows) * shape.output_size * sizeof(uint16_t);
  auto output_device = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(LiteRtNvidiaInt8GemmWorkspaceBytes(&shape));
  std::vector<uint16_t> output(static_cast<size_t>(shape.rows) *
                               shape.output_size);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
                &shape, activation_device.get(),
                static_cast<const int32_t*>(positions_device.get()),
                norm ? static_cast<const float*>(norm_device.get()) : nullptr,
                1e-6f, 1.0f, static_cast<const uint8_t*>(weights_device.get()),
                scales_device.get(), output_device.get(), workspace.get(),
                /*stream=*/nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(output.data(), output_device.get(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return output;
}

// The outputs of the first `rows` rows that differ between `a` and `b`.
size_t Differences(const std::vector<uint16_t>& a,
                   const std::vector<uint16_t>& b, int rows, int output_size) {
  size_t count = 0;
  for (size_t i = 0; i < static_cast<size_t>(rows) * output_size; ++i)
    count += a[i] != b[i] ? 1 : 0;
  return count;
}

class ScopedFusedPrep {
 public:
  explicit ScopedFusedPrep(int32_t enabled) {
    LiteRtNvidiaSetInt8GemmFusedPrep(enabled);
  }
  ~ScopedFusedPrep() { LiteRtNvidiaSetInt8GemmFusedPrep(-1); }
};

struct ParityInputs {
  std::vector<uint16_t> activation;
  std::vector<uint8_t> weights;
  std::vector<uint16_t> scales;
  std::vector<float> norm_scale;
};

ParityInputs BuildParityInputs(const LiteRtNvidiaGemmShape& shape, Rows kind,
                               uint32_t seed) {
  const int input = shape.input_size;
  const int output = shape.output_size;
  const int channels = shape.gate != 0 ? 2 * output : output;
  uint32_t state = seed + shape.rows + input + output;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  };
  ParityInputs in;
  in.activation.resize(static_cast<size_t>(shape.rows) * input);
  for (size_t i = 0; i < in.activation.size(); ++i) {
    const size_t row = i / input;
    const int k = static_cast<int>(i % input);
    float value = next() * (1.0f + static_cast<float>(row % 7) * 3.0f);
    if (kind == Rows::kChannels && k % 241 == 7 && k < 241 * 16) value *= 40.0f;
    if (kind == Rows::kSparse && (row % 5 == 3 || i % 11 != 0)) value = 0.0f;
    if (kind == Rows::kHuge) {
      if (row == 0 && k == 5) value = 7.0e4f;
      if (row == 89 && k == (1000 % input)) value = -3.0e5f;
      if (row == static_cast<size_t>(shape.rows - 1) && k == (77 % input)) {
        value = 1.2e5f;
      }
    }
    in.activation[i] = FloatToBf16Bits(value);
  }
  in.weights.resize(static_cast<size_t>(channels) * input / 2);
  for (auto& byte : in.weights) {
    state = state * 1664525u + 1013904223u;
    byte = static_cast<uint8_t>(state >> 24);
  }
  const bool blockwise = shape.scale_block == 32;
  const int blocks = input / 32;
  in.scales.resize(blockwise ? static_cast<size_t>(channels) * blocks
                             : channels);
  for (auto& scale : in.scales) {
    const float value = 0.002f + 0.004f * std::fabs(next());
    scale = blockwise ? FloatToHalfBits(value) : FloatToBf16Bits(value);
  }
  in.norm_scale.resize(input);
  for (auto& s : in.norm_scale) s = 0.5f + std::fabs(next());
  return in;
}

void VerifyBitExactParity(const LiteRtNvidiaGemmShape& shape,
                          const ParityInputs& in,
                          const std::vector<int32_t>& positions, bool norm) {
  SCOPED_TRACE(::testing::Message()
               << "rows=" << shape.rows << " input_size=" << shape.input_size
               << " output_size=" << shape.output_size << " gate=" << shape.gate
               << " scale_block=" << shape.scale_block << " norm=" << norm
               << " positions=" << !positions.empty());
  ASSERT_TRUE(LiteRtNvidiaInt8GemmSupports(&shape));
  const size_t workspace_bytes = LiteRtNvidiaInt8GemmWorkspaceBytes(&shape);
  const size_t output_elems =
      static_cast<size_t>(shape.rows) * shape.output_size;
  const size_t output_bytes = output_elems * sizeof(uint16_t);
  auto activation_device = Upload(in.activation);
  auto weights_device = Upload(in.weights);
  auto scales_device = Upload(in.scales);
  auto norm_device = Upload(in.norm_scale);
  CudaBuffer positions_device =
      positions.empty() ? CudaBuffer() : Upload(positions);
  auto output_device = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_NE(output_device, nullptr);
  ASSERT_NE(workspace, nullptr);

  auto run = [&](int32_t fused_flag) {
    ScopedFusedPrep scope(fused_flag);
    EXPECT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemset(workspace.get(), 0xff, workspace_bytes), cudaSuccess);
    EXPECT_EQ(
        LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
            &shape, activation_device.get(),
            static_cast<const int32_t*>(positions_device.get()),
            norm ? static_cast<const float*>(norm_device.get()) : nullptr,
            1e-6f, 1.0f, static_cast<const uint8_t*>(weights_device.get()),
            scales_device.get(), output_device.get(), workspace.get(),
            /*stream=*/nullptr),
        cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> out(output_elems);
    EXPECT_EQ(cudaMemcpy(out.data(), output_device.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  };
  const std::vector<uint16_t> fused = run(/*fused_flag=*/1);
  const std::vector<uint16_t> legacy = run(/*fused_flag=*/0);
  EXPECT_EQ(std::memcmp(fused.data(), legacy.data(), output_bytes), 0)
      << "differing elements="
      << Differences(fused, legacy, shape.rows, shape.output_size);
}

// Keep this test first so a fresh test process exercises stream capture before
// any uncaptured launch initializes kernel dynamic-shared-memory attributes.
TEST(SubbyteGemmInt8Test, FusedPrepWorksInsideCudaGraphCapture) {
  const LiteRtNvidiaGemmShape shape = {256, 4096, 256,
                                       kLiteRtNvidiaGemmGateNone, 32};
  ASSERT_TRUE(LiteRtNvidiaInt8GemmSupports(&shape));
  const ParityInputs in = BuildParityInputs(shape, Rows::kChannels, 7001u);
  std::vector<int32_t> positions(shape.rows, 0);
  for (int r = 0; r < 193; ++r) positions[r] = 512 + r;

  const size_t workspace_bytes = LiteRtNvidiaInt8GemmWorkspaceBytes(&shape);
  const size_t output_elems =
      static_cast<size_t>(shape.rows) * shape.output_size;
  const size_t output_bytes = output_elems * sizeof(uint16_t);
  auto activation_device = Upload(in.activation);
  auto weights_device = Upload(in.weights);
  auto scales_device = Upload(in.scales);
  auto norm_device = Upload(in.norm_scale);
  auto positions_device = Upload(positions);
  auto output_device = AllocateCuda(output_bytes);
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_NE(output_device, nullptr);
  ASSERT_NE(workspace, nullptr);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(workspace.get(), 0xff, workspace_bytes), cudaSuccess);

  std::vector<uint16_t> captured(output_elems);
  {
    ScopedFusedPrep scope(1);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
            &shape, activation_device.get(),
            static_cast<const int32_t*>(positions_device.get()),
            static_cast<const float*>(norm_device.get()), 1e-6f, 1.0f,
            static_cast<const uint8_t*>(weights_device.get()),
            scales_device.get(), output_device.get(), workspace.get(), stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(captured.data(), output_device.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }

  std::vector<uint16_t> legacy(output_elems);
  {
    ScopedFusedPrep scope(0);
    ASSERT_EQ(cudaMemset(output_device.get(), 0xff, output_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(workspace.get(), 0xff, workspace_bytes), cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
            &shape, activation_device.get(),
            static_cast<const int32_t*>(positions_device.get()),
            static_cast<const float*>(norm_device.get()), 1e-6f, 1.0f,
            static_cast<const uint8_t*>(weights_device.get()),
            scales_device.get(), output_device.get(), workspace.get(), stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(legacy.data(), output_device.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(std::memcmp(captured.data(), legacy.data(), output_bytes), 0)
      << "differing elements="
      << Differences(captured, legacy, shape.rows, shape.output_size);
}

TEST(SubbyteGemmInt8Test, Supports) {
  const auto supports = [](LiteRtNvidiaGemmShape shape) {
    return LiteRtNvidiaInt8GemmSupports(&shape);
  };
  EXPECT_TRUE(supports({1024, 3840, 8192, kLiteRtNvidiaGemmGateNone, 0}));
  EXPECT_TRUE(supports({128, 15360, 3840, kLiteRtNvidiaGemmGateGeluTanh, 0}));
  EXPECT_TRUE(supports({1024, 3840, 8192, kLiteRtNvidiaGemmGateNone, 32}));
  EXPECT_TRUE(supports({1024, 17408, 5120, kLiteRtNvidiaGemmGateNone, 32}));
  EXPECT_FALSE(supports({1024, 3904, 8192, kLiteRtNvidiaGemmGateNone,
                         0}));  // not a multiple of 128
  EXPECT_FALSE(supports({1024, 24704, 8192, kLiteRtNvidiaGemmGateNone,
                         0}));  // past the selection's buffer
  EXPECT_FALSE(supports({100, 3840, 8192, kLiteRtNvidiaGemmGateNone, 0}));
  // Blockwise weights also gather the low halves of their outliers' weights.
  LiteRtNvidiaGemmShape per_channel = {1024, 3840, 8192,
                                       kLiteRtNvidiaGemmGateNone, 0};
  LiteRtNvidiaGemmShape blockwise = {1024, 3840, 8192,
                                     kLiteRtNvidiaGemmGateNone, 32};
  EXPECT_GT(LiteRtNvidiaInt8GemmWorkspaceBytes(&blockwise),
            LiteRtNvidiaInt8GemmWorkspaceBytes(&per_channel));
}

TEST(SubbyteGemmInt8Test, UniformRows) {
  RunCase(
      {{256, 1536, 768, kLiteRtNvidiaGemmGateNone, 0}, Rows::kUniform, false});
  RunCase({{128, 3840, 512, kLiteRtNvidiaGemmGateGeluTanh, 0},
           Rows::kUniform,
           false});
  RunCase({{128, 4096, 384, kLiteRtNvidiaGemmGateGeluErf, 0},
           Rows::kUniform,
           true});
}

TEST(SubbyteGemmInt8Test, OutliersPastFp16Reach) {
  RunCase({{256, 1536, 768, kLiteRtNvidiaGemmGateNone, 0}, Rows::kHuge, false});
  RunCase(
      {{128, 3840, 512, kLiteRtNvidiaGemmGateGeluTanh, 0}, Rows::kHuge, false});
}

TEST(SubbyteGemmInt8Test, OutlierChannelsAreExact) {
  RunCase(
      {{256, 3840, 512, kLiteRtNvidiaGemmGateNone, 0}, Rows::kChannels, false});
  RunCase({{128, 2560, 384, kLiteRtNvidiaGemmGateGeluTanh, 0},
           Rows::kChannels,
           true});
}

TEST(SubbyteGemmInt8Test, SparseRows) {
  RunCase(
      {{256, 1536, 256, kLiteRtNvidiaGemmGateNone, 0}, Rows::kSparse, false});
}

// An fp16 scale per channel and 32-dim block (Gemma 4's and Qwen 3.5's
// weights): the same error as per-channel scales, outliers included.
TEST(SubbyteGemmInt8Test, BlockwiseScales) {
  RunCase(
      {{256, 1536, 768, kLiteRtNvidiaGemmGateNone, 32}, Rows::kUniform, false});
  RunCase(
      {{128, 5120, 512, kLiteRtNvidiaGemmGateSilu, 32}, Rows::kUniform, true});
  RunCase({{128, 3840, 384, kLiteRtNvidiaGemmGateGeluTanh, 32},
           Rows::kChannels,
           false});
  RunCase(
      {{256, 1536, 768, kLiteRtNvidiaGemmGateNone, 32}, Rows::kHuge, false});
  RunCase(
      {{256, 1536, 256, kLiteRtNvidiaGemmGateNone, 32}, Rows::kSparse, false});
}

// Qwen 3.5's down projection, wider than the 16384 dims the outlier selection
// held before.
TEST(SubbyteGemmInt8Test, WideInput) {
  RunCase({{128, 17408, 256, kLiteRtNvidiaGemmGateNone, 32},
           Rows::kChannels,
           false});
}

// LiteRT-LM pads a prefill chunk past its tokens with rows at position 0,
// whose activations depend on whatever the cache held (their attention sees no
// key and averages every value). Given the positions, the chunk's rows
// multiply the same whatever the padding holds, and as they would with zero
// padding and no positions; without them, loud padding takes the outlier set.
TEST(SubbyteGemmInt8Test, PaddingRowsDoNotChooseOutliers) {
  for (const bool norm : {false, true}) {
    for (const int32_t start : {0, 3000}) {
      SCOPED_TRACE(::testing::Message()
                   << "norm=" << norm << " start=" << start);
      const LiteRtNvidiaGemmShape shape = {
          256, 1536, 384,
          norm ? kLiteRtNvidiaGemmGateGeluTanh : kLiteRtNvidiaGemmGateNone, 0};
      const int input = shape.input_size;
      const int chunk = 200;  // the chunk's rows; 56 rows of padding past them
      uint32_t state = 88172645u;
      const auto next = [&]() -> float {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
      };
      std::vector<uint16_t> loud(static_cast<size_t>(shape.rows) * input);
      std::vector<uint16_t> quiet(loud.size());
      for (size_t i = 0; i < loud.size(); ++i) {
        const int row = static_cast<int>(i / input);
        const int k = static_cast<int>(i % input);
        float value = next();
        if (row < chunk) {
          if (k % 241 == 7) value *= 40.0f;  // the chunk's massive activations
          loud[i] = quiet[i] = FloatToBf16Bits(value);
        } else {
          // Padding: loud in 48 dims, more than the outlier set holds, or
          // zeros.
          loud[i] = FloatToBf16Bits(k % 32 == 5 ? 900.0f * value : value);
          quiet[i] = FloatToBf16Bits(0.0f);
        }
      }
      std::vector<int32_t> positions(shape.rows, 0);
      for (int r = 0; r < chunk; ++r) positions[r] = start + r;
      const auto loud_with = Multiply(shape, loud, positions, norm);
      const auto quiet_with = Multiply(shape, quiet, positions, norm);
      const auto quiet_without = Multiply(shape, quiet, {}, norm);
      const auto loud_without = Multiply(shape, loud, {}, norm);
      EXPECT_EQ(Differences(loud_with, quiet_with, chunk, shape.output_size),
                0u);
      EXPECT_EQ(
          Differences(quiet_with, quiet_without, chunk, shape.output_size), 0u);
      EXPECT_GT(
          Differences(loud_without, quiet_without, chunk, shape.output_size),
          0u);
    }
  }
}

TEST(SubbyteGemmInt8Test, FusedPrepBitExactParity) {
  const Case cases[] = {
      {{128, 128, 128, kLiteRtNvidiaGemmGateNone, 0}, Rows::kUniform, false},
      {{128, 128, 128, kLiteRtNvidiaGemmGateSilu, 32}, Rows::kChannels, true},
      {{256, 2048, 384, kLiteRtNvidiaGemmGateNone, 0}, Rows::kUniform, false},
      {{256, 2048, 384, kLiteRtNvidiaGemmGateGeluTanh, 32},
       Rows::kChannels,
       true},
      {{256, 2048, 256, kLiteRtNvidiaGemmGateGeluErf, 0}, Rows::kSparse, true},
      {{256, 2048, 256, kLiteRtNvidiaGemmGateNone, 32}, Rows::kHuge, true},
      {{1024, 2048, 256, kLiteRtNvidiaGemmGateNone, 32}, Rows::kChannels, true},
      {{1024, 4096, 256, kLiteRtNvidiaGemmGateSilu, 32}, Rows::kUniform, false},
      {{128, 17408, 256, kLiteRtNvidiaGemmGateNone, 32},
       Rows::kChannels,
       false},
      {{128, 24576, 128, kLiteRtNvidiaGemmGateNone, 32}, Rows::kChannels, true},
  };
  uint32_t seed = 9101u;
  for (const Case& c : cases) {
    const ParityInputs in = BuildParityInputs(c.shape, c.rows, seed++);
    VerifyBitExactParity(c.shape, in, /*positions=*/{}, c.norm);
  }

  // Padded chunk with loud padding rows past valid positions.
  {
    const LiteRtNvidiaGemmShape shape = {256, 2048, 256,
                                         kLiteRtNvidiaGemmGateNone, 32};
    ParityInputs in = BuildParityInputs(shape, Rows::kChannels, 9301u);
    const int chunk = 177;
    for (int r = chunk; r < shape.rows; ++r) {
      for (int k = 0; k < shape.input_size; ++k) {
        if (k % 32 == 3) {
          in.activation[static_cast<size_t>(r) * shape.input_size + k] =
              FloatToBf16Bits(800.0f);
        }
      }
    }
    std::vector<int32_t> positions(shape.rows, 0);
    for (int r = 0; r < chunk; ++r) positions[r] = 2048 + r;
    VerifyBitExactParity(shape, in, positions, /*norm=*/false);
    VerifyBitExactParity(shape, in, positions, /*norm=*/true);
  }

  // Adversarial tie-breaking: all-equal activations (must pick dims 0..31),
  // all-zero activations, and exact cutoff ties scattered across 256-dim
  // chunks.
  for (int input_size : {4096, 17408}) {
    for (bool norm : {false, true}) {
      const LiteRtNvidiaGemmShape shape = {128, input_size, 128,
                                           kLiteRtNvidiaGemmGateNone, 32};
      ParityInputs in = BuildParityInputs(shape, Rows::kUniform, 9501u);
      std::fill(in.activation.begin(), in.activation.end(),
                FloatToBf16Bits(2.5f));
      std::fill(in.norm_scale.begin(), in.norm_scale.end(), 1.0f);
      VerifyBitExactParity(shape, in, /*positions=*/{}, norm);
    }
  }
  {
    const LiteRtNvidiaGemmShape shape = {256, 4096, 128,
                                         kLiteRtNvidiaGemmGateNone, 0};
    ParityInputs in = BuildParityInputs(shape, Rows::kUniform, 9601u);
    std::fill(in.activation.begin(), in.activation.end(),
              FloatToBf16Bits(0.0f));
    VerifyBitExactParity(shape, in, /*positions=*/{}, /*norm=*/false);

    // 10 strictly larger dims + 80 exact ties at the cutoff across chunks.
    std::fill(in.activation.begin(), in.activation.end(),
              FloatToBf16Bits(0.25f));
    const int gt_dims[] = {13,   255,  256,  511,  1024,
                           1537, 2047, 2048, 3333, 4095};
    for (int k : gt_dims) {
      in.activation[static_cast<size_t>(17) * shape.input_size + k] =
          FloatToBf16Bits(9.0f);
    }
    for (int k = 0; k < shape.input_size; k += 51) {
      in.activation[static_cast<size_t>(140) * shape.input_size + k] =
          FloatToBf16Bits(4.0f);
    }
    VerifyBitExactParity(shape, in, /*positions=*/{}, /*norm=*/false);
  }
}

TEST(SubbyteGemmInt8Test, FusedPrepGraphTiming) {
  struct TimingCase {
    LiteRtNvidiaGemmShape shape;
    bool norm;
  };
  const TimingCase cases[] = {
      {{1024, 2048, 12352, kLiteRtNvidiaGemmGateNone, 32}, false},
      {{1024, 4096, 2048, kLiteRtNvidiaGemmGateNone, 32}, false},
      {{1024, 2048, 2048, kLiteRtNvidiaGemmGateNone, 32}, true},
  };
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  for (const TimingCase& tc : cases) {
    const auto& shape = tc.shape;
    ASSERT_TRUE(LiteRtNvidiaInt8GemmSupports(&shape));
    const ParityInputs in = BuildParityInputs(shape, Rows::kChannels, 8101u);
    const size_t workspace_bytes = LiteRtNvidiaInt8GemmWorkspaceBytes(&shape);
    const size_t output_elems =
        static_cast<size_t>(shape.rows) * shape.output_size;
    const size_t output_bytes = output_elems * sizeof(uint16_t);
    auto activation_device = Upload(in.activation);
    auto weights_device = Upload(in.weights);
    auto scales_device = Upload(in.scales);
    auto norm_device = Upload(in.norm_scale);
    auto output_device = AllocateCuda(output_bytes);
    auto workspace = AllocateCuda(workspace_bytes);
    ASSERT_NE(output_device, nullptr);
    ASSERT_NE(workspace, nullptr);

    auto measure = [&](int32_t fused_flag, std::vector<uint16_t>& out_host) {
      ScopedFusedPrep scope(fused_flag);
      cudaGraph_t graph = nullptr;
      EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      EXPECT_EQ(
          LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
              &shape, activation_device.get(), /*positions=*/nullptr,
              tc.norm ? static_cast<const float*>(norm_device.get()) : nullptr,
              1e-6f, 1.0f, static_cast<const uint8_t*>(weights_device.get()),
              scales_device.get(), output_device.get(), workspace.get(),
              stream),
          cudaSuccess);
      EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      }
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      constexpr int kIters = 100;
      EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      for (int i = 0; i < kIters; ++i) {
        EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      }
      EXPECT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      out_host.resize(output_elems);
      EXPECT_EQ(cudaMemcpy(out_host.data(), output_device.get(), output_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      return ms * 1000.0f / kIters;
    };
    std::vector<uint16_t> fused_out;
    std::vector<uint16_t> legacy_out;
    const float fused_us = measure(/*fused_flag=*/1, fused_out);
    const float legacy_us = measure(/*fused_flag=*/0, legacy_out);
    EXPECT_EQ(std::memcmp(fused_out.data(), legacy_out.data(), output_bytes),
              0);
    std::printf(
        "Int8Gemm %dx%d->%d norm=%d: fused=%.2f us legacy=%.2f us (%.2fx)\n",
        shape.rows, shape.input_size, shape.output_size, tc.norm ? 1 : 0,
        fused_us, legacy_us, legacy_us / fused_us);
  }
  ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
