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

// The per-channel GEMV with its fused RMS norm against a double-precision
// reference, and against the plain kernel over rows normed on the host.

#include "litert/vendors/nvidia/trtllm/int2_gemv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

namespace {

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

int DecodeInt4(const std::vector<uint8_t>& packed, size_t index) {
  const int nibble = (packed[index / 2] >> (4 * (index % 2))) & 15;
  return (nibble ^ 8) - 8;
}

// A deterministic pseudo-random float in [-1, 1).
struct Random {
  uint32_t state;
  float Next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
};

struct Case {
  int rows;
  int input_size;
  int output_size;
};

TEST(Int2GemvTest, NormedPerChannelGemvMatchesReference) {
  const Case cases[] = {
      {1, 256, 40}, {3, 3840, 72}, {8, 4096, 24}, {2, 8192, 16}};
  for (const Case& c : cases) {
    Random random{2463534242u +
                  static_cast<uint32_t>(c.rows * 7 + c.input_size)};
    std::vector<uint16_t> activation(static_cast<size_t>(c.rows) *
                                     c.input_size);
    for (size_t i = 0; i < activation.size(); ++i) {
      // Rows of different magnitude: the norm's factor differs per row.
      activation[i] = FloatToBf16Bits(
          random.Next() * (1.0f + static_cast<float>(i / c.input_size)));
    }
    std::vector<uint8_t> weights(static_cast<size_t>(c.output_size) *
                                 c.input_size / 2);
    for (auto& byte : weights) {
      byte = static_cast<uint8_t>(random.state >> 24);
      random.Next();
    }
    std::vector<uint16_t> scales(c.output_size);
    for (auto& scale : scales)
      scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(random.Next()));
    std::vector<float> norm_scale(c.input_size);
    for (auto& value : norm_scale) value = 1.0f + 0.5f * random.Next();
    const float eps = 1e-6f;
    const float multiplier = 1.5f;

    auto device_activation = AllocateCuda(activation.size() * 2);
    auto device_weights = AllocateCuda(weights.size());
    auto device_scales = AllocateCuda(scales.size() * 2);
    auto device_norm = AllocateCuda(norm_scale.size() * 4);
    auto device_output =
        AllocateCuda(static_cast<size_t>(c.rows) * c.output_size * 2);
    ASSERT_EQ(cudaMemcpy(device_activation.get(), activation.data(),
                         activation.size() * 2, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_weights.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_scales.get(), scales.data(), scales.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_norm.get(), norm_scale.data(),
                         norm_scale.size() * 4, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
            device_activation.get(),
            static_cast<const uint8_t*>(device_weights.get()),
            device_scales.get(), static_cast<const float*>(device_norm.get()),
            eps, multiplier, device_output.get(), 4, c.rows, c.input_size,
            c.output_size, nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> output(static_cast<size_t>(c.rows) * c.output_size);
    ASSERT_EQ(cudaMemcpy(output.data(), device_output.get(), output.size() * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    // The plain kernel over the rows normed on the host in double, rounded to
    // BF16: the fused kernel skips that rounding, so it is closer to the
    // reference than the plain path is.
    std::vector<uint16_t> normed(activation.size());
    std::vector<double> factor(c.rows);
    for (int r = 0; r < c.rows; ++r) {
      double squares = 0.0;
      for (int k = 0; k < c.input_size; ++k) {
        const double x = Bf16BitsToFloat(
            activation[static_cast<size_t>(r) * c.input_size + k]);
        squares += x * x;
      }
      factor[r] = 1.0 / std::sqrt(squares / c.input_size + eps) * multiplier;
      for (int k = 0; k < c.input_size; ++k) {
        const double x = Bf16BitsToFloat(
            activation[static_cast<size_t>(r) * c.input_size + k]);
        normed[static_cast<size_t>(r) * c.input_size + k] =
            FloatToBf16Bits(static_cast<float>(x * factor[r] * norm_scale[k]));
      }
    }
    for (int r = 0; r < c.rows; ++r) {
      double error = 0.0, norm = 0.0, plain_error = 0.0;
      for (int n = 0; n < c.output_size; ++n) {
        double expected = 0.0, plain = 0.0;
        for (int k = 0; k < c.input_size; ++k) {
          const int w =
              DecodeInt4(weights, static_cast<size_t>(n) * c.input_size + k);
          const double x = Bf16BitsToFloat(
              activation[static_cast<size_t>(r) * c.input_size + k]);
          expected += w * x * norm_scale[k];
          plain += w * static_cast<double>(Bf16BitsToFloat(
                           normed[static_cast<size_t>(r) * c.input_size + k]));
        }
        expected *= factor[r] * Bf16BitsToFloat(scales[n]);
        plain *= Bf16BitsToFloat(scales[n]);
        const double got =
            Bf16BitsToFloat(output[static_cast<size_t>(r) * c.output_size + n]);
        error += (got - expected) * (got - expected);
        plain_error += (plain - expected) * (plain - expected);
        norm += expected * expected;
      }
      // BF16 output rounding is about 1.7e-3 of a row's norm.
      EXPECT_LE(std::sqrt(error), 3.0e-3 * std::sqrt(norm))
          << "rows=" << c.rows << " input=" << c.input_size << " row=" << r;
      EXPECT_LE(std::sqrt(error),
                std::sqrt(plain_error) + 3.0e-3 * std::sqrt(norm))
          << "the fused norm is no worse than the host-normed plain path";
    }
  }
}

TEST(Int2GemvTest, NormedLauncherRefusesOtherWidthsAndFallsBackWithoutScale) {
  const int rows = 1, input_size = 256, output_size = 8;
  std::vector<uint16_t> activation(input_size, FloatToBf16Bits(0.5f));
  std::vector<uint8_t> weights(
      static_cast<size_t>(output_size) * input_size / 2, 0x5a);
  std::vector<uint16_t> scales(output_size, FloatToBf16Bits(0.01f));
  auto device_activation = AllocateCuda(activation.size() * 2);
  auto device_weights = AllocateCuda(weights.size());
  auto device_scales = AllocateCuda(scales.size() * 2);
  auto device_norm = AllocateCuda(input_size * 4);
  auto device_output = AllocateCuda(output_size * 2);
  ASSERT_EQ(cudaMemcpy(device_activation.get(), activation.data(),
                       activation.size() * 2, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_weights.get(), weights.data(), weights.size(),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_scales.get(), scales.data(), scales.size() * 2,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  // INT2 weights have no fused norm.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
                device_activation.get(),
                static_cast<const uint8_t*>(device_weights.get()),
                device_scales.get(),
                static_cast<const float*>(device_norm.get()), 1e-6f, 1.0f,
                device_output.get(), 2, rows, input_size, output_size, nullptr),
            cudaErrorInvalidValue);
  // A negative epsilon is no norm.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
                device_activation.get(),
                static_cast<const uint8_t*>(device_weights.get()),
                device_scales.get(),
                static_cast<const float*>(device_norm.get()), -1.0f, 1.0f,
                device_output.get(), 4, rows, input_size, output_size, nullptr),
            cudaErrorInvalidValue);
  // Without a scale vector the plain product runs.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
                device_activation.get(),
                static_cast<const uint8_t*>(device_weights.get()),
                device_scales.get(), nullptr, 1e-6f, 1.0f, device_output.get(),
                2, rows, input_size, output_size, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

struct ScopedAdaptiveTiles {
  explicit ScopedAdaptiveTiles(int32_t enabled) {
    LiteRtNvidiaSetSubbyteGemvAdaptiveTiles(enabled);
  }
  ~ScopedAdaptiveTiles() { LiteRtNvidiaSetSubbyteGemvAdaptiveTiles(-1); }
};

struct ScopedOutputsPerBlock {
  explicit ScopedOutputsPerBlock(int32_t outputs_per_block) {
    LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(outputs_per_block);
  }
  ~ScopedOutputsPerBlock() { LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(0); }
};

TEST(Int2GemvTest, AdaptiveTilesMatchDefaultBitForBit) {
  struct ParityCase {
    int bit_width;
    int rows;
    int input_size;
    int output_size;
    bool normed;
  };
  const ParityCase cases[] = {
      // Adaptive OutputsPerBlock = 1 (output_size <= 384), 128 and 256 threads.
      {2, 1, 512, 256, false},
      {4, 1, 2048, 264, false},
      {8, 1, 4096, 264, false},
      {8, 1, 4096, 259, false},
      {4, 1, 4096, 264, true},
      {4, 1, 2048, 256, true},
      // Adaptive OutputsPerBlock = 2 (384 < output_size <= 2048).
      {2, 1, 512, 1280, false},
      {4, 1, 2048, 1280, false},
      {8, 1, 2048, 1280, false},
      {8, 1, 4096, 1281, false},
      {8, 1, 4096, 2048, false},
      {4, 1, 2048, 1280, true},
      {4, 1, 4096, 2048, true},
      // Fixed OutputsPerBlock = 8 (output_size > 2048) and multi-row verify.
      {2, 1, 512, 8192, false},
      {4, 1, 4096, 8192, false},
      {8, 1, 2048, 8192, false},
      {4, 1, 4096, 8192, true},
      {8, 2, 2048, 264, false},
      {4, 5, 4096, 1280, true},
  };

  for (const ParityCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "bits=" << c.bit_width << " rows=" << c.rows
                 << " in=" << c.input_size << " out=" << c.output_size
                 << " normed=" << c.normed);
    Random random{314159265u +
                  static_cast<uint32_t>(c.bit_width * 97 + c.rows * 31 +
                                        c.input_size + c.output_size * 7 +
                                        (c.normed ? 53 : 0))};
    std::vector<uint16_t> activation(static_cast<size_t>(c.rows) *
                                     c.input_size);
    for (auto& value : activation) {
      value = FloatToBf16Bits(random.Next() * 2.0f);
    }
    const size_t weight_bytes =
        static_cast<size_t>(c.output_size) * c.input_size * c.bit_width / 8;
    std::vector<uint8_t> weights(weight_bytes);
    for (auto& byte : weights) {
      byte = static_cast<uint8_t>(random.state >> 24);
      random.Next();
    }
    std::vector<uint16_t> scales(c.output_size);
    for (auto& scale : scales) {
      scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(random.Next()));
    }
    std::vector<float> norm_scale;
    if (c.normed) {
      norm_scale.resize(c.input_size);
      for (auto& value : norm_scale) {
        value = 0.8f + 0.4f * random.Next();
      }
    }

    auto d_act = AllocateCuda(activation.size() * sizeof(uint16_t));
    auto d_weights = AllocateCuda(weights.size());
    auto d_scales = AllocateCuda(scales.size() * sizeof(uint16_t));
    auto d_norm = c.normed ? AllocateCuda(norm_scale.size() * sizeof(float))
                           : CudaAllocation();
    const size_t out_bytes =
        static_cast<size_t>(c.rows) * c.output_size * sizeof(uint16_t);
    auto d_out_default = AllocateCuda(out_bytes);
    auto d_out_variant = AllocateCuda(out_bytes);

    ASSERT_EQ(cudaMemcpy(d_act.get(), activation.data(),
                         activation.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_weights.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_scales.get(), scales.data(),
                   scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    if (c.normed) {
      ASSERT_EQ(
          cudaMemcpy(d_norm.get(), norm_scale.data(),
                     norm_scale.size() * sizeof(float), cudaMemcpyHostToDevice),
          cudaSuccess);
    }

    const auto run_launch = [&](void* d_out, std::vector<uint8_t>* host_bytes) {
      ASSERT_EQ(cudaMemset(d_out, 0xa5, out_bytes), cudaSuccess);
      cudaError_t status = cudaSuccess;
      if (c.normed) {
        status = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
            d_act.get(), static_cast<const uint8_t*>(d_weights.get()),
            d_scales.get(), static_cast<const float*>(d_norm.get()), 1e-6f,
            1.25f, d_out, c.bit_width, c.rows, c.input_size, c.output_size,
            nullptr);
      } else {
        status = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
            d_act.get(), static_cast<const uint8_t*>(d_weights.get()),
            d_scales.get(), d_out, c.bit_width, c.rows, c.input_size,
            c.output_size, nullptr);
      }
      ASSERT_EQ(status, cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      host_bytes->resize(out_bytes);
      ASSERT_EQ(cudaMemcpy(host_bytes->data(), d_out, out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint8_t> baseline;
    {
      ScopedAdaptiveTiles off(0);
      ASSERT_NO_FATAL_FAILURE(run_launch(d_out_default.get(), &baseline));
    }
    std::vector<uint8_t> adaptive;
    {
      ScopedAdaptiveTiles on(1);
      ASSERT_NO_FATAL_FAILURE(run_launch(d_out_variant.get(), &adaptive));
    }
    EXPECT_EQ(std::memcmp(adaptive.data(), baseline.data(), out_bytes), 0);

    if (c.rows == 1) {
      for (const int32_t tile : {1, 2, 4}) {
        std::vector<uint8_t> forced;
        ScopedOutputsPerBlock tile_guard(tile);
        ASSERT_NO_FATAL_FAILURE(run_launch(d_out_variant.get(), &forced));
        EXPECT_EQ(std::memcmp(forced.data(), baseline.data(), out_bytes), 0)
            << "outputs_per_block=" << tile;
      }
    }
  }
}

TEST(Int2GemvTest, TimesSubbyteGemvShapes) {
  if (std::getenv("INT2_GEMV_TIMING") == nullptr) {
    GTEST_SKIP() << "Set INT2_GEMV_TIMING=1 on a capable GPU.";
  }
  struct BenchCase {
    const char* name;
    int bit_width;
    int input_size;
    int output_size;
    int tiles[4];
    int num_tiles;
  };
  const BenchCase cases[] = {
      {"[4096->264] int8", 8, 4096, 264, {1, 2, 8, 0}, 3},
      {"[2048->1280] int8", 8, 2048, 1280, {2, 4, 8, 0}, 3},
      {"[2048->8192] int8", 8, 2048, 8192, {4, 8, 0, 0}, 2},
      {"[2048->8192] int4", 4, 2048, 8192, {4, 8, 0, 0}, 2},
  };
  for (const BenchCase& c : cases) {
    std::vector<uint16_t> activation(c.input_size, FloatToBf16Bits(0.25f));
    const size_t weight_bytes =
        static_cast<size_t>(c.output_size) * c.input_size * c.bit_width / 8;
    std::vector<uint8_t> weights(weight_bytes, 0x3cu);
    std::vector<uint16_t> scales(c.output_size, FloatToBf16Bits(0.01f));
    auto d_act = AllocateCuda(activation.size() * sizeof(uint16_t));
    auto d_weights = AllocateCuda(weights.size());
    auto d_scales = AllocateCuda(scales.size() * sizeof(uint16_t));
    auto d_out =
        AllocateCuda(static_cast<size_t>(c.output_size) * sizeof(uint16_t));
    ASSERT_EQ(cudaMemcpy(d_act.get(), activation.data(),
                         activation.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_weights.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_scales.get(), scales.data(),
                   scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);

    const auto benchmark_variant = [&](const char* label) {
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchBf16SubbytePerChannelGemv(
            d_act.get(), static_cast<const uint8_t*>(d_weights.get()),
            d_scales.get(), d_out.get(), c.bit_width, c.input_size,
            c.output_size, nullptr);
      };
      for (int w = 0; w < 5; ++w) {
        ASSERT_EQ(launch(), cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
      constexpr int kIterations = 100;
      ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
      for (int i = 0; i < kIterations; ++i) {
        ASSERT_EQ(launch(), cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      std::printf("%-22s %-12s %7.2f us\n", c.name, label,
                  ms * 1000.0f / kIterations);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    };

    {
      ScopedAdaptiveTiles guard(0);
      ASSERT_NO_FATAL_FAILURE(benchmark_variant("adaptive=0"));
    }
    {
      ScopedAdaptiveTiles guard(1);
      ASSERT_NO_FATAL_FAILURE(benchmark_variant("adaptive=1"));
    }
    for (int t = 0; t < c.num_tiles; ++t) {
      char label[24];
      std::snprintf(label, sizeof(label), "outputs=%d", c.tiles[t]);
      ScopedOutputsPerBlock guard(c.tiles[t]);
      ASSERT_NO_FATAL_FAILURE(benchmark_variant(label));
    }
  }

  // Group dynamic-INT8 GEMV benchmark (OutputsPerBlock 1/2/4/8, rows 1 and 8)
  // against separate prologue + single GEMV launches.
  for (const int rows : {1, 8}) {
    constexpr int kIn = 2048;
    constexpr int kOut0 = 1024;
    constexpr int kOut1 = 512;
    constexpr int kOut2 = 256;
    constexpr int kTotalOut = kOut0 + kOut1 + kOut2;
    constexpr int kTiles = 8;
    constexpr int kPaddedTiles =
        (kTiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
        ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
    auto d_x_bf16 = AllocateCuda(static_cast<size_t>(rows) * kIn * 2);
    auto d_x_fp32 = AllocateCuda(static_cast<size_t>(rows) * kIn * 4);
    auto d_ranges = AllocateCuda(static_cast<size_t>(rows) * kPaddedTiles * 8);
    auto d_pro_act = AllocateCuda(static_cast<size_t>(rows) * kIn * 2);
    auto d_w0 = AllocateCuda(static_cast<size_t>(kOut0) * kIn * 2 / 8);
    auto d_w1 = AllocateCuda(static_cast<size_t>(kOut1) * kIn * 4 / 8);
    auto d_w2 = AllocateCuda(static_cast<size_t>(kOut2) * kIn * 8 / 8);
    auto d_s_f32 = AllocateCuda(static_cast<size_t>(kTotalOut) * 4);
    auto d_s_bf16 = AllocateCuda(static_cast<size_t>(kTotalOut) * 2);
    auto d_out = AllocateCuda(static_cast<size_t>(rows) * kTotalOut * 2);
    ASSERT_EQ(
        cudaMemset(d_x_bf16.get(), 0x3c, static_cast<size_t>(rows) * kIn * 2),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_x_fp32.get(), 0, static_cast<size_t>(rows) * kIn * 4),
        cudaSuccess);
    ASSERT_EQ(cudaMemset(d_ranges.get(), 0,
                         static_cast<size_t>(rows) * kPaddedTiles * 8),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_w0.get(), 0x55, static_cast<size_t>(kOut0) * kIn * 2 / 8),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_w1.get(), 0x33, static_cast<size_t>(kOut1) * kIn * 4 / 8),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_w2.get(), 0x11, static_cast<size_t>(kOut2) * kIn * 8 / 8),
        cudaSuccess);
    ASSERT_EQ(cudaMemset(d_s_f32.get(), 0, static_cast<size_t>(kTotalOut) * 4),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_s_bf16.get(), 0x3c, static_cast<size_t>(kTotalOut) * 2),
        cudaSuccess);

    LiteRtNvidiaSubbyteGemvGroupMember members[3] = {};
    members[0].activation = d_x_fp32.get();
    members[0].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[0].num_tiles = kTiles;
    members[0].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[0].packed_weights = static_cast<const uint8_t*>(d_w0.get());
    members[0].scales = d_s_f32.get();
    members[0].output = d_out.get();
    members[0].bit_width = 2;
    members[0].output_size = kOut0;
    members[0].output_stride = kTotalOut;
    members[0].output_offset = 0;
    members[0].centered = 1;

    members[1].activation = d_x_fp32.get();
    members[1].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[1].num_tiles = kTiles;
    members[1].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[1].packed_weights = static_cast<const uint8_t*>(d_w1.get());
    members[1].scales = static_cast<const float*>(d_s_f32.get()) + kOut0;
    members[1].output = d_out.get();
    members[1].bit_width = 4;
    members[1].output_size = kOut1;
    members[1].output_stride = kTotalOut;
    members[1].output_offset = kOut0;
    members[1].centered = 0;

    members[2].activation = d_x_bf16.get();
    members[2].tile_ranges = nullptr;
    members[2].num_tiles = 0;
    members[2].act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
    members[2].packed_weights = static_cast<const uint8_t*>(d_w2.get());
    members[2].scales =
        static_cast<const float*>(d_s_f32.get()) + kOut0 + kOut1;
    members[2].output = d_out.get();
    members[2].bit_width = 8;
    members[2].output_size = kOut2;
    members[2].output_stride = kTotalOut;
    members[2].output_offset = kOut0 + kOut1;
    members[2].centered = 0;

    auto time_fn = [&](const char* label, auto&& fn) {
      for (int w = 0; w < 5; ++w) ASSERT_EQ(fn(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
      constexpr int kIters = 100;
      ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
      for (int i = 0; i < kIters; ++i) ASSERT_EQ(fn(), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      std::printf("group_dyn rows=%d %-14s %7.2f us\n", rows, label,
                  ms * 1000.0f / kIters);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    };

    const LiteRtNvidiaRotatedLinearPrologueShape pro_shape = {
        rows,
        kIn,
        0,
        0,
        kLiteRtNvidiaRotatedLinearQuantMain,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    time_fn("pro+3x_single", [&]() -> cudaError_t {
      cudaError_t s = LiteRtNvidiaLaunchRotatedLinearPrologue(
          &pro_shape, d_x_bf16.get(), nullptr, nullptr, d_pro_act.get(),
          nullptr, nullptr, nullptr);
      if (s != cudaSuccess) return s;
      s = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w0.get()),
          d_s_bf16.get(), d_out.get(), 2, rows, kIn, kOut0, nullptr);
      if (s != cudaSuccess) return s;
      s = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w1.get()),
          d_s_bf16.get(), d_out.get(), 4, rows, kIn, kOut1, nullptr);
      if (s != cudaSuccess) return s;
      return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w2.get()),
          d_s_bf16.get(), d_out.get(), 8, rows, kIn, kOut2, nullptr);
    });
    time_fn("dyn_mixed_def", [&]() {
      return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(members, 3, rows, kIn,
                                                    nullptr);
    });
    // Also time realistic rotated-only (kActKind=1) and uniform-bit groups.
    LiteRtNvidiaSubbyteGemvGroupMember rot_members[3] = {members[0], members[1],
                                                         members[2]};
    rot_members[2].activation = d_x_fp32.get();
    rot_members[2].tile_ranges = static_cast<const float*>(d_ranges.get());
    rot_members[2].num_tiles = kTiles;
    rot_members[2].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    time_fn("dyn_rot_def", [&]() {
      return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(rot_members, 3, rows, kIn,
                                                    nullptr);
    });
    for (const int opb : {1, 2, 4, 8}) {
      char label[24];
      std::snprintf(label, sizeof(label), "dyn_rot_opb=%d", opb);
      ScopedOutputsPerBlock guard(opb);
      time_fn(label, [&]() {
        return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(rot_members, 3, rows, kIn,
                                                      nullptr);
      });
    }
    LiteRtNvidiaSubbyteGemvGroupMember unif_rot = rot_members[1];
    unif_rot.output_offset = 0;
    time_fn("single_w4_512", [&]() {
      return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w1.get()),
          d_s_bf16.get(), d_out.get(), 4, rows, kIn, kOut1, nullptr);
    });
    time_fn("dyn_rot_w4_512", [&]() {
      return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&unif_rot, 1, rows, kIn,
                                                    nullptr);
    });
  }
}

TEST(Int2GemvTest, GroupGemvPlainMatchesSingleLaunchesBitForBit) {
  struct MemberSpec {
    int act_key;
    int bit_width;
    int output_size;
    int out_buf;  // members with same out_buf pack into one strided buffer
  };
  struct GroupCase {
    const char* name;
    int rows;
    int input_size;
    int num_act_keys;
    std::vector<MemberSpec> members;
    int pad_leading;
    int pad_trailing;
  };

  const std::vector<GroupCase> cases = {
      // K=1 single member with padding & offset.
      {"k1_rows1_i512_odd", 1, 512, 1, {{0, 2, 5, 0}}, 3, 4},
      // K=2 mixed bits sharing one concatenated output buffer, O below tile.
      {"k2_rows2_i1088_concat", 2, 1088, 1, {{0, 2, 3, 0}, {0, 8, 7, 0}}, 2, 5},
      // K=3 mixed {2, 4, 8} across 2 activation keys, rows=3, non-power-of-two
      // I.
      {"k3_rows3_i1088_mixed_keys",
       3,
       1088,
       2,
       {{0, 2, 1, 0}, {0, 4, 13, 0}, {1, 8, 17, 1}},
       1,
       3},
      // K=4 crossing adaptive tile thresholds (<=384, <=2048, >2048) at rows=1.
      {"k4_rows1_i4096_adaptive_tiers",
       1,
       4096,
       2,
       {{0, 2, 7, 0}, {0, 4, 385, 0}, {1, 8, 2051, 1}, {1, 4, 19, 1}},
       0,
       2},
      // Rows 4, 5, 6, 7 across I = 512, 4096, 8192.
      {"k5_rows4_i512",
       4,
       512,
       2,
       {{0, 2, 6, 0}, {0, 4, 9, 0}, {1, 8, 11, 1}, {1, 2, 4, 1}, {0, 8, 15, 2}},
       2,
       2},
      {"k6_rows5_i4096",
       5,
       4096,
       2,
       {{0, 8, 5, 0},
        {0, 4, 8, 0},
        {0, 2, 12, 0},
        {1, 4, 3, 1},
        {1, 8, 9, 1},
        {1, 2, 7, 1}},
       1,
       1},
      {"k7_rows6_i8192",
       6,
       8192,
       2,
       {{0, 2, 3, 0},
        {0, 4, 7, 0},
        {0, 8, 5, 0},
        {1, 2, 9, 1},
        {1, 4, 2, 1},
        {1, 8, 11, 1},
        {0, 4, 6, 2}},
       0,
       4},
      {"k8_rows7_i1088",
       7,
       1088,
       3,
       {{0, 2, 1, 0},
        {0, 4, 2, 0},
        {0, 8, 3, 0},
        {1, 2, 4, 1},
        {1, 4, 5, 1},
        {1, 8, 6, 1},
        {2, 2, 7, 2},
        {2, 4, 9, 2}},
       3,
       1},
      // K=8 at max rows=8 and I=8192.
      {"k8_rows8_i8192",
       8,
       8192,
       2,
       {{0, 2, 5, 0},
        {0, 4, 10, 0},
        {0, 8, 3, 0},
        {1, 4, 17, 1},
        {1, 8, 4, 1},
        {1, 2, 8, 1},
        {0, 8, 9, 2},
        {1, 4, 6, 2}},
       2,
       2},
      // K=10 > max members per launch (splits into 8 + 2 launches).
      {"k10_rows1_i512_split",
       1,
       512,
       2,
       {{0, 2, 3, 0},
        {0, 4, 5, 0},
        {0, 8, 7, 0},
        {1, 2, 9, 1},
        {1, 4, 11, 1},
        {1, 8, 2, 1},
        {0, 4, 6, 2},
        {1, 2, 8, 2},
        {0, 8, 4, 2},
        {1, 4, 13, 3}},
       1,
       2},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const GroupCase& c = cases[ci];
    SCOPED_TRACE(c.name);
    Random rng{700001u +
               static_cast<uint32_t>(ci * 131 + c.rows * 17 + c.input_size)};

    // Allocate distinct activation keys.
    std::vector<std::vector<uint16_t>> h_acts(c.num_act_keys);
    std::vector<CudaAllocation> d_acts;
    for (int k = 0; k < c.num_act_keys; ++k) {
      h_acts[k].resize(static_cast<size_t>(c.rows) * c.input_size);
      for (uint16_t& v : h_acts[k]) {
        v = FloatToBf16Bits(rng.Next() * 2.5f);
      }
      d_acts.push_back(AllocateCuda(h_acts[k].size() * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_acts[k].get(), h_acts[k].data(),
                           h_acts[k].size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    // Group output buffer layout: pack members sharing `out_buf` with leading
    // and trailing sentinel padding.
    int num_out_bufs = 0;
    for (const MemberSpec& ms : c.members) {
      if (ms.out_buf + 1 > num_out_bufs) num_out_bufs = ms.out_buf + 1;
    }
    std::vector<int> buf_stride(num_out_bufs, c.pad_leading);
    std::vector<int> member_offsets(c.members.size(), 0);
    for (size_t i = 0; i < c.members.size(); ++i) {
      member_offsets[i] = buf_stride[c.members[i].out_buf];
      buf_stride[c.members[i].out_buf] += c.members[i].output_size;
    }
    for (int b = 0; b < num_out_bufs; ++b) {
      buf_stride[b] += c.pad_trailing;
    }

    constexpr uint16_t kSentinel = 0x5aa5u;
    std::vector<CudaAllocation> d_group_outs;
    for (int b = 0; b < num_out_bufs; ++b) {
      const size_t elems = static_cast<size_t>(c.rows) * buf_stride[b];
      std::vector<uint16_t> init(elems, kSentinel);
      d_group_outs.push_back(AllocateCuda(elems * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_group_outs[b].get(), init.data(),
                           elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    std::vector<CudaAllocation> d_weights;
    std::vector<CudaAllocation> d_scales;
    std::vector<CudaAllocation> d_single_outs;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> group_members(
        c.members.size());

    for (size_t i = 0; i < c.members.size(); ++i) {
      const MemberSpec& ms = c.members[i];
      const size_t w_bytes =
          static_cast<size_t>(ms.output_size) * c.input_size * ms.bit_width / 8;
      std::vector<uint8_t> h_w(w_bytes);
      for (uint8_t& byte : h_w) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      std::vector<uint16_t> h_s(ms.output_size);
      for (uint16_t& s : h_s) {
        s = FloatToBf16Bits(0.002f + 0.005f * std::fabs(rng.Next()));
      }
      d_weights.push_back(AllocateCuda(w_bytes));
      d_scales.push_back(AllocateCuda(h_s.size() * sizeof(uint16_t)));
      d_single_outs.push_back(AllocateCuda(static_cast<size_t>(c.rows) *
                                           ms.output_size * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_weights[i].get(), h_w.data(), w_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_scales[i].get(), h_s.data(),
                     h_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          cudaSuccess);

      // Run standalone single-member launch as the bitwise oracle.
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
                    d_acts[ms.act_key].get(),
                    static_cast<const uint8_t*>(d_weights[i].get()),
                    d_scales[i].get(), d_single_outs[i].get(), ms.bit_width,
                    c.rows, c.input_size, ms.output_size, nullptr),
                cudaSuccess);

      LiteRtNvidiaSubbyteGemvGroupMember& gm = group_members[i];
      gm.activation = d_acts[ms.act_key].get();
      gm.tile_ranges = nullptr;
      gm.num_tiles = 0;
      gm.act_mode = kLiteRtNvidiaSubbyteGemvActBf16Plain;
      gm.packed_weights = static_cast<const uint8_t*>(d_weights[i].get());
      gm.scales = d_scales[i].get();
      gm.output = d_group_outs[ms.out_buf].get();
      gm.bit_width = ms.bit_width;
      gm.output_size = ms.output_size;
      gm.output_stride = buf_stride[ms.out_buf];
      gm.output_offset = member_offsets[i];
      gm.centered = 0;
    }

    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                  group_members.data(), static_cast<int>(group_members.size()),
                  c.rows, c.input_size, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::vector<uint16_t>> h_group_outs(num_out_bufs);
    for (int b = 0; b < num_out_bufs; ++b) {
      h_group_outs[b].resize(static_cast<size_t>(c.rows) * buf_stride[b]);
      ASSERT_EQ(cudaMemcpy(h_group_outs[b].data(), d_group_outs[b].get(),
                           h_group_outs[b].size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      // Verify leading and trailing sentinel columns were untouched.
      for (int r = 0; r < c.rows; ++r) {
        const size_t row_base = static_cast<size_t>(r) * buf_stride[b];
        for (int p = 0; p < c.pad_leading; ++p) {
          EXPECT_EQ(h_group_outs[b][row_base + p], kSentinel)
              << "leading pad clobbered buf=" << b << " r=" << r << " p=" << p;
        }
        for (int p = 0; p < c.pad_trailing; ++p) {
          EXPECT_EQ(h_group_outs[b][row_base + buf_stride[b] - 1 - p],
                    kSentinel)
              << "trailing pad clobbered buf=" << b << " r=" << r << " p=" << p;
        }
      }
    }

    for (size_t i = 0; i < c.members.size(); ++i) {
      const MemberSpec& ms = c.members[i];
      std::vector<uint16_t> expected(static_cast<size_t>(c.rows) *
                                     ms.output_size);
      ASSERT_EQ(cudaMemcpy(expected.data(), d_single_outs[i].get(),
                           expected.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (int r = 0; r < c.rows; ++r) {
        const uint16_t* got_row =
            h_group_outs[ms.out_buf].data() +
            static_cast<size_t>(r) * buf_stride[ms.out_buf] + member_offsets[i];
        const uint16_t* exp_row =
            expected.data() + static_cast<size_t>(r) * ms.output_size;
        ASSERT_EQ(
            std::memcmp(got_row, exp_row,
                        static_cast<size_t>(ms.output_size) * sizeof(uint16_t)),
            0)
            << "member=" << i << " bits=" << ms.bit_width << " row=" << r;
      }
    }

    // For rows == 1 with mixed {2, 4, 8} bit widths, also verify forced
    // OutputsPerBlock = 4 matches single launches bit-for-bit across every
    // output buffer.
    if (c.rows == 1 && ci == cases.size() - 1) {
      ScopedOutputsPerBlock tile_guard(4);
      ASSERT_EQ(
          LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
              group_members.data(), static_cast<int>(group_members.size()),
              c.rows, c.input_size, nullptr),
          cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (int b = 0; b < num_out_bufs; ++b) {
        std::vector<uint16_t> got_forced(buf_stride[b]);
        ASSERT_EQ(cudaMemcpy(got_forced.data(), d_group_outs[b].get(),
                             got_forced.size() * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(got_forced, h_group_outs[b]) << "buf=" << b;
      }
    }
  }
}

TEST(Int2GemvTest, GroupGemvRejectsInvalidArguments) {
  auto d_act = AllocateCuda(1024);
  auto d_weights = AllocateCuda(1024);
  auto d_scales = AllocateCuda(1024);
  auto d_out = AllocateCuda(1024);
  ASSERT_EQ(cudaMemset(d_act.get(), 0, 1024), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_weights.get(), 0, 1024), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_scales.get(), 0, 1024), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out.get(), 0, 1024), cudaSuccess);
  LiteRtNvidiaSubbyteGemvGroupMember valid = {};
  valid.activation = d_act.get();
  valid.packed_weights = static_cast<const uint8_t*>(d_weights.get());
  valid.scales = d_scales.get();
  valid.output = d_out.get();
  valid.bit_width = 4;
  valid.output_size = 8;
  valid.output_stride = 8;
  valid.output_offset = 0;
  valid.act_mode = kLiteRtNvidiaSubbyteGemvActBf16Plain;

  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(nullptr, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 0, 1, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 0, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 9, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 1, 48, nullptr),
            cudaSuccess);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 1, 40, nullptr),
            cudaErrorInvalidValue);

  LiteRtNvidiaSubbyteGemvGroupMember bad = valid;
  bad.bit_width = 3;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.output_offset = 4;
  bad.output_stride = 11;  // < 4 + 8
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.output_offset = -1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.act_mode = 99;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.centered = 1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);

  // DynamicInt8 validation rules.
  auto d_ranges = AllocateCuda(1024);
  ASSERT_EQ(cudaMemset(d_ranges.get(), 0, 1024), cudaSuccess);
  LiteRtNvidiaSubbyteGemvGroupMember dyn = valid;
  dyn.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
  dyn.centered = 1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaSuccess);
  dyn.centered = 2;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  dyn.centered = 0;
  dyn.tile_ranges = static_cast<const float*>(d_ranges.get());
  dyn.num_tiles = 2;  // tile_ranges only valid for Fp32DynamicInt8
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);

  dyn.act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
  dyn.tile_ranges = nullptr;
  dyn.num_tiles = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaSuccess);
  dyn.num_tiles = 2;  // non-zero num_tiles requires non-null tile_ranges
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  dyn.tile_ranges = static_cast<const float*>(d_ranges.get());
  dyn.num_tiles = 0;  // zero num_tiles requires null tile_ranges
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  dyn.num_tiles = -1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

int DecodeSubbyte(const std::vector<uint8_t>& packed, size_t index, int bits) {
  const int per_byte = 8 / bits;
  const int mask = (1 << bits) - 1;
  const int sign = 1 << (bits - 1);
  const int raw =
      (packed[index / per_byte] >> ((index % per_byte) * bits)) & mask;
  return (raw ^ sign) - sign;
}

float RoundHalfToEvenHost(float value) {
  const float floor_val = std::floor(value);
  const float rest = value - floor_val;
  float rounded = floor_val;
  if (rest > 0.5f) {
    rounded = floor_val + 1.0f;
  } else if (rest == 0.5f) {
    rounded = std::fmod(floor_val, 2.0f) == 0.0f ? floor_val : floor_val + 1.0f;
  }
  return rounded == 0.0f ? 0.0f : rounded;
}

float ClampInt8Host(float value) {
  return std::fmin(std::fmax(value, -128.0f), 127.0f);
}

uint32_t FloatToU32Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Reproduces the exact thread stride, warp shuffle tree, ascending warp sum,
// dynamic INT8 quantization, and FP32 epilogue of Bf16SubbyteGroupGemvKernel,
// returning the exact FP32 value before BF16 rounding.
std::vector<float> EvalGroupGemvDynamicInt8HostFp32(
    const std::vector<float>& act_fp32, const std::vector<uint8_t>& packed,
    const std::vector<float>& scales, int bit_width, int rows, int input_size,
    int output_size, bool centered) {
  const int block_size = input_size >= 4096 ? 256 : 128;
  const int warps = block_size / 32;
  const int weights_per_word = 32 / bit_width;
  const int words_per_row = input_size / weights_per_word;
  std::vector<float> out(static_cast<size_t>(rows) * output_size);

  for (int r = 0; r < rows; ++r) {
    const float* row = act_fp32.data() + static_cast<size_t>(r) * input_size;
    float rmin = 0.0f;
    float rmax = 0.0f;
    for (int k = 0; k < input_size; ++k) {
      rmin = std::fmin(rmin, row[k]);
      rmax = std::fmax(rmax, row[k]);
    }
    const float range = rmax - rmin;
    const float row_scale = range / 255.0f;
    const float row_inv = 255.0f / std::fmax(range, 1e-30f);
    const float row_zp =
        ClampInt8Host(RoundHalfToEvenHost(std::fma(-rmin, row_inv, -128.0f)));

    // Compute row_sum in exact kernel reduction order (independent of channel).
    float total_row_sum = 0.0f;
    if (centered) {
      std::vector<float> thread_rsum(block_size, 0.0f);
      for (int tid = 0; tid < block_size; ++tid) {
        float acc = 0.0f;
        for (int pw = tid; pw < words_per_row; pw += block_size) {
          const int base = pw * weights_per_word;
          for (int k = 0; k < weights_per_word; ++k) {
            acc += row[base + k];
          }
        }
        thread_rsum[tid] = acc;
      }
      for (int w = 0; w < warps; ++w) {
        float lanes[32];
        for (int l = 0; l < 32; ++l) lanes[l] = thread_rsum[w * 32 + l];
        for (int offset = 16; offset > 0; offset /= 2) {
          for (int l = 0; l < offset; ++l) lanes[l] += lanes[l + offset];
        }
        total_row_sum += lanes[0];
      }
    }

    for (int o = 0; o < output_size; ++o) {
      std::vector<float> thread_acc(block_size, 0.0f);
      for (int tid = 0; tid < block_size; ++tid) {
        float acc = 0.0f;
        for (int pw = tid; pw < words_per_row; pw += block_size) {
          const int base = pw * weights_per_word;
          for (int k = 0; k < weights_per_word; ++k) {
            const float v = row[base + k];
            const float a = ClampInt8Host(RoundHalfToEvenHost(
                                std::fma(v, row_inv, row_zp))) -
                            row_zp;
            const float wval = static_cast<float>(DecodeSubbyte(
                packed, static_cast<size_t>(o) * input_size + base + k,
                bit_width));
            acc = std::fma(a, wval, acc);
          }
        }
        thread_acc[tid] = acc;
      }
      float total_acc = 0.0f;
      for (int w = 0; w < warps; ++w) {
        float lanes[32];
        for (int l = 0; l < 32; ++l) lanes[l] = thread_acc[w * 32 + l];
        for (int offset = 16; offset > 0; offset /= 2) {
          for (int l = 0; l < offset; ++l) lanes[l] += lanes[l + offset];
        }
        total_acc += lanes[0];
      }
      const float s = scales[o];
      float t = (total_acc * row_scale) * s;
      if (centered) {
        t = std::fma(0.5f * s, total_row_sum, t);
      }
      out[static_cast<size_t>(r) * output_size + o] = t;
    }
  }
  return out;
}

std::vector<uint16_t> EvalGroupGemvDynamicInt8Host(
    const std::vector<float>& act_fp32, const std::vector<uint8_t>& packed,
    const std::vector<float>& scales, int bit_width, int rows, int input_size,
    int output_size, bool centered) {
  const std::vector<float> fp32 =
      EvalGroupGemvDynamicInt8HostFp32(act_fp32, packed, scales, bit_width,
                                       rows, input_size, output_size, centered);
  std::vector<uint16_t> out(fp32.size());
  for (size_t i = 0; i < fp32.size(); ++i) {
    out[i] = FloatToBf16Bits(fp32[i]);
  }
  return out;
}

// Double-precision reference matching compiler/rotated_linear_reference.h.
std::vector<double> EvalRotatedLinearDoubleReference(
    const std::vector<float>& act_fp32, const std::vector<uint8_t>& packed,
    const std::vector<float>& scales, int bit_width, int rows, int input_size,
    int output_size, bool centered) {
  std::vector<double> out(static_cast<size_t>(rows) * output_size);
  std::vector<float> a_int(input_size);
  for (int r = 0; r < rows; ++r) {
    const float* row = act_fp32.data() + static_cast<size_t>(r) * input_size;
    float rmin = 0.0f;
    float rmax = 0.0f;
    double row_sum = 0.0;
    for (int k = 0; k < input_size; ++k) {
      rmin = std::fmin(rmin, row[k]);
      rmax = std::fmax(rmax, row[k]);
      row_sum += static_cast<double>(row[k]);
    }
    const float range = rmax - rmin;
    const float row_scale = range / 255.0f;
    const float row_inv = 255.0f / std::fmax(range, 1e-30f);
    const float row_zp =
        ClampInt8Host(RoundHalfToEvenHost(std::fma(-rmin, row_inv, -128.0f)));
    for (int k = 0; k < input_size; ++k) {
      a_int[k] = ClampInt8Host(
                     RoundHalfToEvenHost(std::fma(row[k], row_inv, row_zp))) -
                 row_zp;
    }
    for (int o = 0; o < output_size; ++o) {
      double sum = 0.0;
      for (int k = 0; k < input_size; ++k) {
        sum +=
            static_cast<double>(a_int[k]) *
            static_cast<double>(DecodeSubbyte(
                packed, static_cast<size_t>(o) * input_size + k, bit_width)) *
            static_cast<double>(scales[o]);
      }
      double val = sum * static_cast<double>(row_scale);
      if (centered) {
        val += 0.5 * static_cast<double>(scales[o]) * row_sum;
      }
      out[static_cast<size_t>(r) * output_size + o] = val;
    }
  }
  return out;
}

int Bf16UlpDistance(uint16_t a, uint16_t b) {
  auto to_ordered = [](uint16_t bits) -> int32_t {
    if ((bits & 0x7fffu) == 0u) return 0;  // +0 and -0 equal
    if ((bits & 0x8000u) != 0u) return -static_cast<int32_t>(bits & 0x7fffu);
    return static_cast<int32_t>(bits & 0x7fffu);
  };
  const int32_t diff = to_ordered(a) - to_ordered(b);
  return diff < 0 ? -diff : diff;
}

TEST(Int2GemvTest, GroupGemvDynamicInt8IntegersMatchPrologueBitForBit) {
  // Use an INT8 identity weight matrix [I, I] with scales = 1.0f so output[r,
  // k] equals bf16(a[r, k] * row_scale[r]), directly verifying that the
  // quantized integers `a = q - zp` match
  // LiteRtNvidiaLaunchRotatedLinearPrologue's emit=Integer output bit-for-bit
  // across all edge rows (with range=255 on positive, negative, tie-to-even,
  // and random rows so row_scale == 1.0f and BF16 separates every adjacent
  // integer, plus zero, constant, sub-1e-30, and extreme-magnitude rows).
  constexpr int kRows = 8;
  constexpr int kInput = 64;

  std::vector<uint16_t> h_x_bf16(static_cast<size_t>(kRows) * kInput, 0);
  // Row 0: all zeros (with -0.0).
  h_x_bf16[1] = 0x8000u;
  // Row 1: all positive, range = 255 (row_scale == 1.0f).
  h_x_bf16[1 * kInput + 0] = FloatToBf16Bits(255.0f);
  for (int k = 1; k < kInput; ++k) {
    h_x_bf16[1 * kInput + k] =
        FloatToBf16Bits(0.5f + 2.0f * static_cast<float>(k % 63));
  }
  // Row 2: all negative, range = 255 (row_scale == 1.0f).
  h_x_bf16[2 * kInput + 0] = FloatToBf16Bits(-255.0f);
  for (int k = 1; k < kInput; ++k) {
    h_x_bf16[2 * kInput + k] =
        FloatToBf16Bits(-0.5f - 2.0f * static_cast<float>(k % 63));
  }
  // Row 3: exact tie-to-even values on range [-128, 127] (scale = 1, zp = 0).
  h_x_bf16[3 * kInput + 0] = FloatToBf16Bits(-128.0f);
  h_x_bf16[3 * kInput + 1] = FloatToBf16Bits(127.0f);
  const float ties[6] = {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f};
  for (int k = 2; k < kInput; ++k) {
    h_x_bf16[3 * kInput + k] = FloatToBf16Bits(ties[k % 6]);
  }
  // Row 4: constant non-zero row.
  for (int k = 0; k < kInput; ++k) {
    h_x_bf16[4 * kInput + k] = FloatToBf16Bits(5.0f);
  }
  // Row 5: sub-1e-30 values (exercises fmaxf(range, 1e-30f) clamp).
  for (int k = 0; k < kInput; ++k) {
    h_x_bf16[5 * kInput + k] = FloatToBf16Bits((k & 1) == 0 ? 1e-35f : -1e-35f);
  }
  // Row 6: extreme range (rmax - rmin overflows to +inf in FP32).
  h_x_bf16[6 * kInput + 0] = FloatToBf16Bits(-2.0e38f);
  h_x_bf16[6 * kInput + 1] = FloatToBf16Bits(2.0e38f);
  for (int k = 2; k < kInput; ++k) {
    h_x_bf16[6 * kInput + k] = FloatToBf16Bits(static_cast<float>(k - 32));
  }
  // Row 7: general random values anchored to exact range 255 ([-100, 155]).
  Random rng{55123u};
  h_x_bf16[7 * kInput + 0] = FloatToBf16Bits(-100.0f);
  h_x_bf16[7 * kInput + 1] = FloatToBf16Bits(155.0f);
  for (int k = 2; k < kInput; ++k) {
    h_x_bf16[7 * kInput + k] = FloatToBf16Bits(rng.Next() * 90.0f + 20.0f);
  }

  std::vector<float> h_x_fp32(h_x_bf16.size());
  for (size_t i = 0; i < h_x_bf16.size(); ++i) {
    h_x_fp32[i] = Bf16BitsToFloat(h_x_bf16[i]);
  }
  // Build 4-tile per-tile (min, max) ranges padded to 16 pairs per row.
  constexpr int kTiles = 4;
  constexpr int kPaddedTiles =
      (kTiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
      ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
  std::vector<float> h_tile_ranges(
      static_cast<size_t>(kRows) * kPaddedTiles * 2, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    for (int t = 0; t < kTiles; ++t) {
      float tmin = 0.0f;
      float tmax = 0.0f;
      for (int k = t * (kInput / kTiles); k < (t + 1) * (kInput / kTiles);
           ++k) {
        const float v = h_x_fp32[static_cast<size_t>(r) * kInput + k];
        tmin = std::fmin(tmin, v);
        tmax = std::fmax(tmax, v);
      }
      h_tile_ranges[(static_cast<size_t>(r) * kPaddedTiles + t) * 2 + 0] = tmin;
      h_tile_ranges[(static_cast<size_t>(r) * kPaddedTiles + t) * 2 + 1] = tmax;
    }
  }

  std::vector<uint8_t> h_id(static_cast<size_t>(kInput) * kInput, 0);
  for (int i = 0; i < kInput; ++i) {
    h_id[static_cast<size_t>(i) * kInput + i] = 1u;
  }
  std::vector<float> h_scales(kInput, 1.0f);

  auto d_x_bf16 = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
  auto d_x_fp32 = AllocateCuda(h_x_fp32.size() * sizeof(float));
  auto d_tiles = AllocateCuda(h_tile_ranges.size() * sizeof(float));
  auto d_w = AllocateCuda(h_id.size());
  auto d_scales = AllocateCuda(h_scales.size() * sizeof(float));
  auto d_pro_int = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
  auto d_pro_scale = AllocateCuda(static_cast<size_t>(kRows) * sizeof(float));
  auto d_out_bf16 = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
  auto d_out_fp32 = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));

  ASSERT_EQ(
      cudaMemcpy(d_x_bf16.get(), h_x_bf16.data(),
                 h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x_fp32.get(), h_x_fp32.data(),
                       h_x_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_tiles.get(), h_tile_ranges.data(),
                 h_tile_ranges.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_w.get(), h_id.data(), h_id.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_scales.get(), h_scales.data(),
                       h_scales.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);

  const LiteRtNvidiaRotatedLinearPrologueShape pro_shape = {
      kRows,
      kInput,
      /*d=*/0,
      /*two_stage=*/0,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitInteger};
  ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                &pro_shape, d_x_bf16.get(), nullptr, nullptr, d_pro_int.get(),
                static_cast<float*>(d_pro_scale.get()), nullptr, nullptr),
            cudaSuccess);

  LiteRtNvidiaSubbyteGemvGroupMember members[2] = {};
  members[0].activation = d_x_bf16.get();
  members[0].act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
  members[0].packed_weights = static_cast<const uint8_t*>(d_w.get());
  members[0].scales = d_scales.get();
  members[0].output = d_out_bf16.get();
  members[0].bit_width = 8;
  members[0].output_size = kInput;
  members[0].output_stride = kInput;
  members[0].output_offset = 0;

  members[1] = members[0];
  members[1].activation = d_x_fp32.get();
  members[1].tile_ranges = static_cast<const float*>(d_tiles.get());
  members[1].num_tiles = kTiles;
  members[1].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
  members[1].output = d_out_fp32.get();

  ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(members, 2, kRows, kInput,
                                                   nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> h_pro_int(h_x_bf16.size());
  std::vector<float> h_pro_scale(kRows);
  std::vector<uint16_t> h_out_bf16(h_x_bf16.size());
  std::vector<uint16_t> h_out_fp32(h_x_bf16.size());
  ASSERT_EQ(
      cudaMemcpy(h_pro_int.data(), d_pro_int.get(),
                 h_pro_int.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(h_pro_scale.data(), d_pro_scale.get(),
                 h_pro_scale.size() * sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(h_out_bf16.data(), d_out_bf16.get(),
                 h_out_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(h_out_fp32.data(), d_out_fp32.get(),
                 h_out_fp32.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);

  for (int r = 0; r < kRows; ++r) {
    for (int k = 0; k < kInput; ++k) {
      const size_t idx = static_cast<size_t>(r) * kInput + k;
      const float expected_f = Bf16BitsToFloat(h_pro_int[idx]) * h_pro_scale[r];
      if (std::isnan(expected_f)) {
        EXPECT_TRUE(std::isnan(Bf16BitsToFloat(h_out_bf16[idx])))
            << "bf16 nan row=" << r << " k=" << k;
        EXPECT_TRUE(std::isnan(Bf16BitsToFloat(h_out_fp32[idx])))
            << "fp32 nan row=" << r << " k=" << k;
      } else {
        const uint16_t expected = FloatToBf16Bits(expected_f);
        EXPECT_EQ(h_out_bf16[idx], expected) << "bf16 row=" << r << " k=" << k;
        EXPECT_EQ(h_out_fp32[idx], expected) << "fp32 row=" << r << " k=" << k;
      }
      if (r == 1 || r == 2 || r == 3 || r == 7) {
        EXPECT_EQ(h_out_bf16[idx], h_pro_int[idx])
            << "exact-scale-1 row=" << r << " k=" << k;
        EXPECT_EQ(h_out_fp32[idx], h_pro_int[idx])
            << "exact-scale-1 fp32 row=" << r << " k=" << k;
      }
    }
  }
}

TEST(Int2GemvTest, GroupGemvDynamicInt8MatchesHostBitForBitAndReference) {
  struct DynMemberSpec {
    int act_mode;
    int num_tiles;
    int bit_width;
    int output_size;
    int centered;
    int out_buf;
  };
  struct DynCase {
    const char* name;
    int rows;
    int input_size;
    std::vector<DynMemberSpec> members;
  };

  const std::vector<DynCase> cases = {
      {"rows1_i512_mixed",
       1,
       512,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 8, 2, 7, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 8, 4, 13, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 8, 5, 0, 1},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 2, 9, 1, 1}}},
      {"rows4_i1088_mixed",
       4,
       1088,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 0, 2, 11, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 4, 4, 6, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 8, 17, 0, 1}}},
      {"rows2_i4096_256threads",
       2,
       4096,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 2, 9, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 4, 15, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 8, 12, 0, 1}}},
      {"rows3_i512_odd",
       3,
       512,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 4, 2, 7, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 9, 0, 0}}},
      {"rows5_i1088_odd",
       5,
       1088,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 8, 4, 6, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 2, 11, 1, 1}}},
      {"rows7_i4096_odd",
       7,
       4096,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 8, 5, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 2, 8, 1, 0}}},
      {"rows1_i4096_tiles20_rot_only",
       1,
       4096,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 20, 2, 13, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 20, 2, 9, 0, 0}}},
      {"rows1_i512_bf16_uniform_w4",
       1,
       512,
       {{kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 15, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 11, 0, 0}}},
      {"rows8_i2048_tiles24_rot_only",
       8,
       2048,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 24, 2, 7, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 24, 4, 9, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 24, 8, 5, 0, 1}}},
      {"rows8_i8192_256threads",
       8,
       8192,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 32, 2, 5, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 10, 0, 1},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 1, 8, 7, 0, 1}}},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const DynCase& c = cases[ci];
    SCOPED_TRACE(c.name);
    Random rng{910001u + static_cast<uint32_t>(ci * 97 + c.input_size)};

    // Prepare one BF16 activation and one FP32 activation (non-BF16-exact).
    std::vector<uint16_t> h_act_bf16(static_cast<size_t>(c.rows) *
                                     c.input_size);
    std::vector<float> h_act_bf16_as_f32(h_act_bf16.size());
    std::vector<float> h_act_fp32(static_cast<size_t>(c.rows) * c.input_size);
    for (int r = 0; r < c.rows; ++r) {
      const float dc = (r & 1) ? 0.6f : -0.4f;
      for (int k = 0; k < c.input_size; ++k) {
        const size_t idx = static_cast<size_t>(r) * c.input_size + k;
        h_act_bf16[idx] = FloatToBf16Bits(dc + rng.Next() * 1.8f);
        h_act_bf16_as_f32[idx] = Bf16BitsToFloat(h_act_bf16[idx]);
        h_act_fp32[idx] = dc + rng.Next() * 1.8f + 0.00137f;
      }
    }
    auto d_act_bf16 = AllocateCuda(h_act_bf16.size() * sizeof(uint16_t));
    auto d_act_fp32 = AllocateCuda(h_act_fp32.size() * sizeof(float));
    ASSERT_EQ(cudaMemcpy(d_act_bf16.get(), h_act_bf16.data(),
                         h_act_bf16.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_act_fp32.get(), h_act_fp32.data(),
                   h_act_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);

    int num_out_bufs = 0;
    for (const DynMemberSpec& ms : c.members) {
      if (ms.out_buf + 1 > num_out_bufs) num_out_bufs = ms.out_buf + 1;
    }
    constexpr int kPad = 2;
    std::vector<int> buf_stride(num_out_bufs, kPad);
    std::vector<int> member_offsets(c.members.size(), 0);
    for (size_t i = 0; i < c.members.size(); ++i) {
      member_offsets[i] = buf_stride[c.members[i].out_buf];
      buf_stride[c.members[i].out_buf] += c.members[i].output_size;
    }
    for (int b = 0; b < num_out_bufs; ++b) buf_stride[b] += kPad;

    constexpr uint16_t kSentinel = 0xa55au;
    std::vector<CudaAllocation> d_outs;
    for (int b = 0; b < num_out_bufs; ++b) {
      const size_t elems = static_cast<size_t>(c.rows) * buf_stride[b];
      std::vector<uint16_t> init(elems, kSentinel);
      d_outs.push_back(AllocateCuda(elems * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_outs[b].get(), init.data(),
                           elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    std::vector<std::vector<uint8_t>> h_weights(c.members.size());
    std::vector<std::vector<float>> h_scales(c.members.size());
    std::vector<CudaAllocation> d_weights;
    std::vector<CudaAllocation> d_scales;
    std::vector<CudaAllocation> d_tile_ranges;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> group_members(
        c.members.size());

    for (size_t i = 0; i < c.members.size(); ++i) {
      const DynMemberSpec& ms = c.members[i];
      const size_t w_bytes =
          static_cast<size_t>(ms.output_size) * c.input_size * ms.bit_width / 8;
      h_weights[i].resize(w_bytes);
      for (uint8_t& byte : h_weights[i]) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      h_scales[i].resize(ms.output_size);
      for (int o = 0; o < ms.output_size; ++o) {
        // Non-BF16-exact FP32 scales.
        h_scales[i][o] = 0.00317f + 0.00211f * std::fabs(rng.Next());
      }
      d_weights.push_back(AllocateCuda(w_bytes));
      d_scales.push_back(AllocateCuda(h_scales[i].size() * sizeof(float)));
      ASSERT_EQ(cudaMemcpy(d_weights[i].get(), h_weights[i].data(), w_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_scales[i].get(), h_scales[i].data(),
                           h_scales[i].size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      const float* tile_ptr = nullptr;
      if (ms.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8 &&
          ms.num_tiles > 0) {
        const int padded_tiles =
            (ms.num_tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
            ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
        std::vector<float> tr(static_cast<size_t>(c.rows) * padded_tiles * 2,
                              0.0f);
        for (int r = 0; r < c.rows; ++r) {
          for (int t = 0; t < ms.num_tiles; ++t) {
            const int begin = t * c.input_size / ms.num_tiles;
            const int end = (t + 1) * c.input_size / ms.num_tiles;
            float tmin = 0.0f;
            float tmax = 0.0f;
            for (int k = begin; k < end; ++k) {
              const float v =
                  h_act_fp32[static_cast<size_t>(r) * c.input_size + k];
              tmin = std::fmin(tmin, v);
              tmax = std::fmax(tmax, v);
            }
            tr[(static_cast<size_t>(r) * padded_tiles + t) * 2 + 0] = tmin;
            tr[(static_cast<size_t>(r) * padded_tiles + t) * 2 + 1] = tmax;
          }
        }
        d_tile_ranges.push_back(AllocateCuda(tr.size() * sizeof(float)));
        ASSERT_EQ(cudaMemcpy(d_tile_ranges.back().get(), tr.data(),
                             tr.size() * sizeof(float), cudaMemcpyHostToDevice),
                  cudaSuccess);
        tile_ptr = static_cast<const float*>(d_tile_ranges.back().get());
      }

      LiteRtNvidiaSubbyteGemvGroupMember& gm = group_members[i];
      gm.activation = ms.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8
                          ? d_act_fp32.get()
                          : d_act_bf16.get();
      gm.tile_ranges = tile_ptr;
      gm.num_tiles = ms.num_tiles;
      gm.act_mode = ms.act_mode;
      gm.packed_weights = static_cast<const uint8_t*>(d_weights[i].get());
      gm.scales = d_scales[i].get();
      gm.output = d_outs[ms.out_buf].get();
      gm.bit_width = ms.bit_width;
      gm.output_size = ms.output_size;
      gm.output_stride = buf_stride[ms.out_buf];
      gm.output_offset = member_offsets[i];
      gm.centered = ms.centered;
    }

    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                  group_members.data(), static_cast<int>(group_members.size()),
                  c.rows, c.input_size, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::vector<uint16_t>> h_outs(num_out_bufs);
    for (int b = 0; b < num_out_bufs; ++b) {
      h_outs[b].resize(static_cast<size_t>(c.rows) * buf_stride[b]);
      ASSERT_EQ(cudaMemcpy(h_outs[b].data(), d_outs[b].get(),
                           h_outs[b].size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (int r = 0; r < c.rows; ++r) {
        const size_t rb = static_cast<size_t>(r) * buf_stride[b];
        for (int p = 0; p < kPad; ++p) {
          EXPECT_EQ(h_outs[b][rb + p], kSentinel);
          EXPECT_EQ(h_outs[b][rb + buf_stride[b] - 1 - p], kSentinel);
        }
      }
    }

    for (size_t i = 0; i < c.members.size(); ++i) {
      const DynMemberSpec& ms = c.members[i];
      const std::vector<float>& act =
          ms.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8
              ? h_act_fp32
              : h_act_bf16_as_f32;
      const std::vector<uint16_t> host_exact = EvalGroupGemvDynamicInt8Host(
          act, h_weights[i], h_scales[i], ms.bit_width, c.rows, c.input_size,
          ms.output_size, ms.centered != 0);
      const std::vector<double> double_ref = EvalRotatedLinearDoubleReference(
          act, h_weights[i], h_scales[i], ms.bit_width, c.rows, c.input_size,
          ms.output_size, ms.centered != 0);

      for (int r = 0; r < c.rows; ++r) {
        const uint16_t* got_row =
            h_outs[ms.out_buf].data() +
            static_cast<size_t>(r) * buf_stride[ms.out_buf] + member_offsets[i];
        const uint16_t* exp_row =
            host_exact.data() + static_cast<size_t>(r) * ms.output_size;
        ASSERT_EQ(
            std::memcmp(got_row, exp_row,
                        static_cast<size_t>(ms.output_size) * sizeof(uint16_t)),
            0)
            << "host bit-exact mismatch member=" << i << " row=" << r;
        for (int o = 0; o < ms.output_size; ++o) {
          const uint16_t ref_bf16 = FloatToBf16Bits(static_cast<float>(
              double_ref[static_cast<size_t>(r) * ms.output_size + o]));
          EXPECT_LE(Bf16UlpDistance(got_row[o], ref_bf16), 1)
              << "member=" << i << " row=" << r << " o=" << o
              << " got=" << Bf16BitsToFloat(got_row[o]) << " ref="
              << double_ref[static_cast<size_t>(r) * ms.output_size + o];
        }
      }
    }
  }
}

TEST(Int2GemvTest, GroupGemvDynamicInt8ErrorNoLargerThanHeadOnDcInputs) {
  // Compare D2's exact-integer + FP32-epilogue group GEMV against HEAD's GPU
  // path (prologue emit=Dequantized -> BF16 GEMV with BF16 scales -> FP32
  // centered epilogue) on inputs with mean/std in {0, 0.35, 1.0}, both
  // centered INT2 and non-centered INT4/INT8.
  constexpr int kRows = 4;
  constexpr int kInput = 1024;
  constexpr int kOut = 64;
  struct ModeCase {
    int bit_width;
    bool centered;
  };
  const ModeCase mode_cases[] = {{2, true}, {4, false}, {8, false}};

  for (const ModeCase& mc : mode_cases) {
    for (const float dc_ratio : {0.0f, 0.35f, 1.0f}) {
      SCOPED_TRACE(::testing::Message()
                   << "bits=" << mc.bit_width << " centered=" << mc.centered
                   << " dc_ratio=" << dc_ratio);
      Random rng{330001u +
                 static_cast<uint32_t>(mc.bit_width * 97 +
                                       static_cast<int>(dc_ratio * 100))};
      std::vector<uint16_t> h_x_bf16(static_cast<size_t>(kRows) * kInput);
      std::vector<float> h_x_fp32(h_x_bf16.size());
      for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        // Uniform in [-sqrt(3), sqrt(3)] has std ~1.0, shifted by dc_ratio.
        const float v = dc_ratio + rng.Next() * 1.7320508f;
        h_x_bf16[i] = FloatToBf16Bits(v);
        h_x_fp32[i] = Bf16BitsToFloat(h_x_bf16[i]);
      }

      const size_t w_bytes =
          static_cast<size_t>(kOut) * kInput * mc.bit_width / 8;
      std::vector<uint8_t> h_w(w_bytes);
      for (uint8_t& byte : h_w) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      std::vector<float> h_scales_f32(kOut);
      std::vector<uint16_t> h_scales_bf16(kOut);
      for (int o = 0; o < kOut; ++o) {
        h_scales_f32[o] = 0.0113f + 0.0017f * static_cast<float>(o % 7);
        h_scales_bf16[o] = FloatToBf16Bits(h_scales_f32[o]);
      }

      auto d_x = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
      auto d_w = AllocateCuda(w_bytes);
      auto d_scales_f32 = AllocateCuda(h_scales_f32.size() * sizeof(float));
      auto d_scales_bf16 =
          AllocateCuda(h_scales_bf16.size() * sizeof(uint16_t));
      auto d_head_act = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
      auto d_head_rsum =
          AllocateCuda(static_cast<size_t>(kRows) * sizeof(float));
      auto d_head_out =
          AllocateCuda(static_cast<size_t>(kRows) * kOut * sizeof(uint16_t));
      auto d_d2_out =
          AllocateCuda(static_cast<size_t>(kRows) * kOut * sizeof(uint16_t));

      ASSERT_EQ(cudaMemcpy(d_x.get(), h_x_bf16.data(),
                           h_x_bf16.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_w.get(), h_w.data(), w_bytes, cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_scales_f32.get(), h_scales_f32.data(),
                           h_scales_f32.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_scales_bf16.get(), h_scales_bf16.data(),
                           h_scales_bf16.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      // HEAD path: prologue emit=Dequantized -> plain GEMV -> FP32 centered
      // add.
      const LiteRtNvidiaRotatedLinearPrologueShape pro_shape = {
          kRows,
          kInput,
          /*d=*/0,
          /*two_stage=*/0,
          kLiteRtNvidiaRotatedLinearQuantMain,
          kLiteRtNvidiaRotatedLinearEmitDequantized};
      ASSERT_EQ(
          LiteRtNvidiaLaunchRotatedLinearPrologue(
              &pro_shape, d_x.get(), nullptr, nullptr, d_head_act.get(),
              nullptr,
              mc.centered ? static_cast<float*>(d_head_rsum.get()) : nullptr,
              nullptr),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
                    d_head_act.get(), static_cast<const uint8_t*>(d_w.get()),
                    d_scales_bf16.get(), d_head_out.get(), mc.bit_width, kRows,
                    kInput, kOut, nullptr),
                cudaSuccess);

      // D2 path: quantizing group GEMV with exact FP32 epilogue.
      LiteRtNvidiaSubbyteGemvGroupMember member = {};
      member.activation = d_x.get();
      member.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
      member.packed_weights = static_cast<const uint8_t*>(d_w.get());
      member.scales = d_scales_f32.get();
      member.output = d_d2_out.get();
      member.bit_width = mc.bit_width;
      member.output_size = kOut;
      member.output_stride = kOut;
      member.output_offset = 0;
      member.centered = mc.centered ? 1 : 0;
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&member, 1, kRows,
                                                       kInput, nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> h_head_out(static_cast<size_t>(kRows) * kOut);
      std::vector<float> h_head_rsum(kRows, 0.0f);
      std::vector<uint16_t> h_d2_out(static_cast<size_t>(kRows) * kOut);
      ASSERT_EQ(cudaMemcpy(h_head_out.data(), d_head_out.get(),
                           h_head_out.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      if (mc.centered) {
        ASSERT_EQ(cudaMemcpy(h_head_rsum.data(), d_head_rsum.get(),
                             h_head_rsum.size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaMemcpy(h_d2_out.data(), d_d2_out.get(),
                           h_d2_out.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);

      const std::vector<double> ref = EvalRotatedLinearDoubleReference(
          h_x_fp32, h_w, h_scales_f32, mc.bit_width, kRows, kInput, kOut,
          mc.centered);

      double head_sq = 0.0;
      double d2_sq = 0.0;
      double head_max = 0.0;
      double d2_max = 0.0;
      for (int r = 0; r < kRows; ++r) {
        for (int o = 0; o < kOut; ++o) {
          const size_t idx = static_cast<size_t>(r) * kOut + o;
          float head_val = Bf16BitsToFloat(h_head_out[idx]);
          if (mc.centered) {
            head_val = Bf16BitsToFloat(FloatToBf16Bits(
                head_val + 0.5f * h_scales_f32[o] * h_head_rsum[r]));
          }
          const float d2_val = Bf16BitsToFloat(h_d2_out[idx]);
          const double e_head =
              std::fabs(static_cast<double>(head_val) - ref[idx]);
          const double e_d2 = std::fabs(static_cast<double>(d2_val) - ref[idx]);
          head_sq += e_head * e_head;
          d2_sq += e_d2 * e_d2;
          head_max = std::max(head_max, e_head);
          d2_max = std::max(d2_max, e_d2);
          EXPECT_LE(
              Bf16UlpDistance(h_d2_out[idx],
                              FloatToBf16Bits(static_cast<float>(ref[idx]))),
              1)
              << "r=" << r << " o=" << o;
        }
      }
      const double head_rms =
          std::sqrt(head_sq / static_cast<double>(ref.size()));
      const double d2_rms = std::sqrt(d2_sq / static_cast<double>(ref.size()));
      EXPECT_LE(d2_rms, head_rms)
          << "d2_rms=" << d2_rms << " head_rms=" << head_rms;
      EXPECT_LE(d2_max, head_max)
          << "d2_max=" << d2_max << " head_max=" << head_max;
    }
  }
}

TEST(Int2GemvTest, PlainPerChannelGemvFp32OutputAndScalesMatchBitForBit) {
  // Verifies LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx with FP32 output
  // and/or FP32 per-channel scales across bit widths {2, 4, 8}, rows {1, 4},
  // short/long inputs, and fused INT4 RMS norm:
  //   1. output_fp32=1 rounded to BF16 matches output_fp32=0 bitwise.
  //   2. scales_fp32=1 with non-BF16-exact scales matches FP32 reference
  //   tightly
  //      and avoids both scale quantization and the 0.125 BF16 logit grid.
  //   3. Invalid flags are rejected cleanly.
  struct Case {
    int bit_width;
    int rows;
    int input_size;
    int output_size;
    bool normed;
  };
  const std::vector<Case> kCases = {
      {2, 1, 512, 37, false},  {4, 1, 512, 37, false},  {4, 4, 512, 29, true},
      {8, 1, 4096, 41, false}, {2, 3, 4096, 19, false},
  };

  for (const Case& c : kCases) {
    SCOPED_TRACE(::testing::Message()
                 << "bits=" << c.bit_width << " rows=" << c.rows
                 << " I=" << c.input_size << " O=" << c.output_size
                 << " normed=" << c.normed);
    const size_t x_count = static_cast<size_t>(c.rows) * c.input_size;
    const size_t w_bytes =
        static_cast<size_t>(c.output_size) * c.input_size * c.bit_width / 8;
    const size_t y_count = static_cast<size_t>(c.rows) * c.output_size;

    std::vector<uint16_t> h_x_bf16(x_count);
    std::vector<float> h_x_f32(x_count);
    for (size_t i = 0; i < x_count; ++i) {
      const float v =
          1.25f + 0.0625f * static_cast<float>(static_cast<int>(i % 31) - 15);
      h_x_bf16[i] = FloatToBf16Bits(v);
      h_x_f32[i] = Bf16BitsToFloat(h_x_bf16[i]);
    }
    std::vector<uint8_t> h_w(w_bytes);
    for (size_t i = 0; i < w_bytes; ++i) {
      h_w[i] = static_cast<uint8_t>((i * 53 + 17) & 0xffu);
    }
    // Non-BF16-exact FP32 scales producing logits in ~[16, 32) where BF16 has a
    // 0.125 grid spacing.
    std::vector<float> h_scales_f32(c.output_size);
    std::vector<uint16_t> h_scales_bf16(c.output_size);
    for (int o = 0; o < c.output_size; ++o) {
      h_scales_f32[o] = 0.037123f + 0.001319f * static_cast<float>(o % 11);
      h_scales_bf16[o] = FloatToBf16Bits(h_scales_f32[o]);
    }
    std::vector<float> h_norm_scale(c.input_size);
    for (int k = 0; k < c.input_size; ++k) {
      h_norm_scale[k] = 0.75f + 0.005f * static_cast<float>(k % 29);
    }

    auto d_x = AllocateCuda(x_count * sizeof(uint16_t));
    auto d_w = AllocateCuda(w_bytes);
    auto d_s_bf16 = AllocateCuda(c.output_size * sizeof(uint16_t));
    auto d_s_f32 = AllocateCuda(c.output_size * sizeof(float));
    auto d_norm = AllocateCuda(c.input_size * sizeof(float));
    auto d_out_bf16_sbf16 = AllocateCuda(y_count * sizeof(uint16_t));
    auto d_out_f32_sbf16 = AllocateCuda(y_count * sizeof(float));
    auto d_out_bf16_sf32 = AllocateCuda(y_count * sizeof(uint16_t));
    auto d_out_f32_sf32 = AllocateCuda(y_count * sizeof(float));

    ASSERT_EQ(cudaMemcpy(d_x.get(), h_x_bf16.data(), x_count * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_w.get(), h_w.data(), w_bytes, cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_s_bf16.get(), h_scales_bf16.data(),
                   c.output_size * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s_f32.get(), h_scales_f32.data(),
                         c.output_size * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_norm.get(), h_norm_scale.data(),
                         c.input_size * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);

    const float* norm_ptr =
        c.normed ? static_cast<const float*>(d_norm.get()) : nullptr;
    const float norm_eps = 1e-6f;
    const float norm_mult = 1.25f;

    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
            d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s_bf16.get(),
            norm_ptr, norm_eps, norm_mult, d_out_bf16_sbf16.get(), c.bit_width,
            c.rows, c.input_size, c.output_size, nullptr),
        cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_bf16.get(), norm_ptr, norm_eps, norm_mult,
                  d_out_f32_sbf16.get(), c.bit_width, c.rows, c.input_size,
                  c.output_size, /*output_fp32=*/1, /*scales_fp32=*/0, nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), norm_ptr, norm_eps, norm_mult,
                  d_out_bf16_sf32.get(), c.bit_width, c.rows, c.input_size,
                  c.output_size, /*output_fp32=*/0, /*scales_fp32=*/1, nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), norm_ptr, norm_eps, norm_mult,
                  d_out_f32_sf32.get(), c.bit_width, c.rows, c.input_size,
                  c.output_size, /*output_fp32=*/1, /*scales_fp32=*/1, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> out_bf16_sbf16(y_count);
    std::vector<float> out_f32_sbf16(y_count);
    std::vector<uint16_t> out_bf16_sf32(y_count);
    std::vector<float> out_f32_sf32(y_count);
    ASSERT_EQ(cudaMemcpy(out_bf16_sbf16.data(), d_out_bf16_sbf16.get(),
                         y_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_f32_sbf16.data(), d_out_f32_sbf16.get(),
                         y_count * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_bf16_sf32.data(), d_out_bf16_sf32.get(),
                         y_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_f32_sf32.data(), d_out_f32_sf32.get(),
                         y_count * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    bool saw_sub_bf16_precision = false;
    for (int r = 0; r < c.rows; ++r) {
      double sum_sq = 0.0;
      for (int k = 0; k < c.input_size; ++k) {
        const double xk = h_x_f32[static_cast<size_t>(r) * c.input_size + k];
        sum_sq += xk * xk;
      }
      const double row_factor =
          c.normed
              ? (1.0 / std::sqrt(sum_sq / c.input_size + norm_eps)) * norm_mult
              : 1.0;
      for (int o = 0; o < c.output_size; ++o) {
        const size_t idx = static_cast<size_t>(r) * c.output_size + o;
        // Rounding the FP32 output to BF16 must match the BF16 store bitwise.
        EXPECT_EQ(FloatToBf16Bits(out_f32_sbf16[idx]), out_bf16_sbf16[idx])
            << "sbf16 r=" << r << " o=" << o;
        EXPECT_EQ(FloatToBf16Bits(out_f32_sf32[idx]), out_bf16_sf32[idx])
            << "sf32 r=" << r << " o=" << o;
        double acc = 0.0;
        for (int k = 0; k < c.input_size; ++k) {
          const double xk = h_x_f32[static_cast<size_t>(r) * c.input_size + k] *
                            (c.normed ? h_norm_scale[k] : 1.0);
          const double wv = static_cast<double>(DecodeSubbyte(
              h_w, static_cast<size_t>(o) * c.input_size + k, c.bit_width));
          acc += xk * wv;
        }
        const double ref_f32 = acc * h_scales_f32[o] * row_factor;
        EXPECT_NEAR(out_f32_sf32[idx], ref_f32,
                    1e-4 * (1.0 + std::fabs(ref_f32)))
            << "r=" << r << " o=" << o;
        if (FloatToU32Bits(out_f32_sf32[idx]) !=
            FloatToU32Bits(Bf16BitsToFloat(out_bf16_sf32[idx]))) {
          saw_sub_bf16_precision = true;
        }
      }
    }
    EXPECT_TRUE(saw_sub_bf16_precision);

    // Invalid flag values rejected.
    EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), nullptr, 0.0f, 1.0f, d_out_f32_sf32.get(),
                  c.bit_width, c.rows, c.input_size, c.output_size,
                  /*output_fp32=*/2, /*scales_fp32=*/1, nullptr),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), nullptr, 0.0f, 1.0f, d_out_f32_sf32.get(),
                  c.bit_width, c.rows, c.input_size, c.output_size,
                  /*output_fp32=*/1, /*scales_fp32=*/-1, nullptr),
              cudaErrorInvalidValue);
  }
}

TEST(Int2GemvTest, GroupGemvDynamicInt8Fp32OutputMatchesPreRoundingBitForBit) {
  // Verifies LiteRtNvidiaSubbyteGemvGroupMember::output_fp32 == 1 produces
  // FP32 outputs bitwise equal to EvalGroupGemvDynamicInt8HostFp32 (the exact
  // FP32 value before BF16 rounding), including mixed FP32 + BF16 members in
  // one launch and rotated FP32 tiled activations.
  constexpr int kInput = 512;
  constexpr int kOut0 = 29;
  constexpr int kOut1 = 17;
  constexpr int kOut2 = 23;
  constexpr int kTiles = 8;
  constexpr int kPaddedTiles = kLiteRtNvidiaSubbyteGemvTileRangePad;

  for (const int rows : {1, 4}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows);
    const size_t x_count = static_cast<size_t>(rows) * kInput;
    std::vector<float> h_x_fp32(x_count);
    std::vector<uint16_t> h_x_bf16(x_count);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < kInput; ++k) {
        const float v =
            0.35f +
            0.0913f * static_cast<float>(
                          static_cast<int>((r * 37 + k * 13) % 41) - 20);
        h_x_fp32[static_cast<size_t>(r) * kInput + k] = v;
        h_x_bf16[static_cast<size_t>(r) * kInput + k] = FloatToBf16Bits(v);
      }
    }
    std::vector<float> h_x_bf16_f32(x_count);
    for (size_t i = 0; i < x_count; ++i) {
      h_x_bf16_f32[i] = Bf16BitsToFloat(h_x_bf16[i]);
    }
    // Build valid padded tile_ranges for h_x_fp32.
    std::vector<float> h_ranges(static_cast<size_t>(rows) * kPaddedTiles * 2,
                                0.0f);
    for (int r = 0; r < rows; ++r) {
      const int chunk = kInput / kTiles;
      for (int t = 0; t < kTiles; ++t) {
        float mn = 0.0f;
        float mx = 0.0f;
        for (int k = t * chunk; k < (t + 1) * chunk; ++k) {
          const float v = h_x_fp32[static_cast<size_t>(r) * kInput + k];
          mn = std::fmin(mn, v);
          mx = std::fmax(mx, v);
        }
        const size_t idx = (static_cast<size_t>(r) * kPaddedTiles + t) * 2;
        h_ranges[idx + 0] = mn;
        h_ranges[idx + 1] = mx;
      }
    }

    auto make_w = [&](int bits, int out_ch, uint32_t seed) {
      std::vector<uint8_t> w(static_cast<size_t>(out_ch) * kInput * bits / 8);
      for (size_t i = 0; i < w.size(); ++i) {
        w[i] = static_cast<uint8_t>((i * 41 + seed) & 0xffu);
      }
      return w;
    };
    auto make_s = [](int out_ch, float base) {
      std::vector<float> s(out_ch);
      for (int o = 0; o < out_ch; ++o) {
        s[o] = base + 0.00173f * static_cast<float>(o % 13);
      }
      return s;
    };
    const std::vector<uint8_t> h_w0 = make_w(2, kOut0, 11);
    const std::vector<uint8_t> h_w1 = make_w(4, kOut1, 29);
    const std::vector<uint8_t> h_w2 = make_w(8, kOut2, 53);
    const std::vector<float> h_s0 = make_s(kOut0, 0.0193f);
    const std::vector<float> h_s1 = make_s(kOut1, 0.0137f);
    const std::vector<float> h_s2 = make_s(kOut2, 0.0079f);

    auto d_x_fp32 = AllocateCuda(x_count * sizeof(float));
    auto d_x_bf16 = AllocateCuda(x_count * sizeof(uint16_t));
    auto d_ranges = AllocateCuda(h_ranges.size() * sizeof(float));
    auto d_w0 = AllocateCuda(h_w0.size());
    auto d_w1 = AllocateCuda(h_w1.size());
    auto d_w2 = AllocateCuda(h_w2.size());
    auto d_s0 = AllocateCuda(h_s0.size() * sizeof(float));
    auto d_s1 = AllocateCuda(h_s1.size() * sizeof(float));
    auto d_s2 = AllocateCuda(h_s2.size() * sizeof(float));
    auto d_y0_f32 =
        AllocateCuda(static_cast<size_t>(rows) * kOut0 * sizeof(float));
    auto d_y1_bf16 =
        AllocateCuda(static_cast<size_t>(rows) * kOut1 * sizeof(uint16_t));
    auto d_y2_f32 =
        AllocateCuda(static_cast<size_t>(rows) * kOut2 * sizeof(float));

    ASSERT_EQ(cudaMemcpy(d_x_fp32.get(), h_x_fp32.data(),
                         x_count * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_x_bf16.get(), h_x_bf16.data(),
                         x_count * sizeof(uint16_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_ranges.get(), h_ranges.data(),
                   h_ranges.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w0.get(), h_w0.data(), h_w0.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w1.get(), h_w1.data(), h_w1.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w2.get(), h_w2.data(), h_w2.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s0.get(), h_s0.data(), h_s0.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s1.get(), h_s1.data(), h_s1.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s2.get(), h_s2.data(), h_s2.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    // Mixed group: m0 centered INT2 FP32 output (tiled FP32 act), m1 INT4 BF16
    // output (tiled FP32 act), m2 INT8 FP32 output (unrotated BF16 act).
    LiteRtNvidiaSubbyteGemvGroupMember members[3] = {};
    members[0].activation = d_x_fp32.get();
    members[0].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[0].num_tiles = kTiles;
    members[0].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[0].packed_weights = static_cast<const uint8_t*>(d_w0.get());
    members[0].scales = d_s0.get();
    members[0].output = d_y0_f32.get();
    members[0].bit_width = 2;
    members[0].output_size = kOut0;
    members[0].output_stride = kOut0;
    members[0].output_offset = 0;
    members[0].centered = 1;
    members[0].output_fp32 = 1;

    members[1].activation = d_x_fp32.get();
    members[1].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[1].num_tiles = kTiles;
    members[1].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[1].packed_weights = static_cast<const uint8_t*>(d_w1.get());
    members[1].scales = d_s1.get();
    members[1].output = d_y1_bf16.get();
    members[1].bit_width = 4;
    members[1].output_size = kOut1;
    members[1].output_stride = kOut1;
    members[1].output_offset = 0;
    members[1].centered = 0;
    members[1].output_fp32 = 0;

    members[2].activation = d_x_bf16.get();
    members[2].act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
    members[2].packed_weights = static_cast<const uint8_t*>(d_w2.get());
    members[2].scales = d_s2.get();
    members[2].output = d_y2_f32.get();
    members[2].bit_width = 8;
    members[2].output_size = kOut2;
    members[2].output_stride = kOut2;
    members[2].output_offset = 0;
    members[2].centered = 0;
    members[2].output_fp32 = 1;

    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(members, 3, rows, kInput,
                                                     nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got0(static_cast<size_t>(rows) * kOut0);
    std::vector<uint16_t> got1(static_cast<size_t>(rows) * kOut1);
    std::vector<float> got2(static_cast<size_t>(rows) * kOut2);
    ASSERT_EQ(cudaMemcpy(got0.data(), d_y0_f32.get(),
                         got0.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(got1.data(), d_y1_bf16.get(), got1.size() * sizeof(uint16_t),
                   cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got2.data(), d_y2_f32.get(),
                         got2.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    const std::vector<float> exp0 = EvalGroupGemvDynamicInt8HostFp32(
        h_x_fp32, h_w0, h_s0, 2, rows, kInput, kOut0, /*centered=*/true);
    const std::vector<uint16_t> exp1 = EvalGroupGemvDynamicInt8Host(
        h_x_fp32, h_w1, h_s1, 4, rows, kInput, kOut1, /*centered=*/false);
    const std::vector<float> exp2 = EvalGroupGemvDynamicInt8HostFp32(
        h_x_bf16_f32, h_w2, h_s2, 8, rows, kInput, kOut2, /*centered=*/false);

    ASSERT_EQ(got0.size(), exp0.size());
    for (size_t i = 0; i < got0.size(); ++i) {
      EXPECT_EQ(FloatToU32Bits(got0[i]), FloatToU32Bits(exp0[i]))
          << "m0 i=" << i << " got=" << got0[i] << " exp=" << exp0[i];
    }
    EXPECT_EQ(got1, exp1);
    ASSERT_EQ(got2.size(), exp2.size());
    for (size_t i = 0; i < got2.size(); ++i) {
      EXPECT_EQ(FloatToU32Bits(got2[i]), FloatToU32Bits(exp2[i]))
          << "m2 i=" << i << " got=" << got2[i] << " exp=" << exp2[i];
    }

    // Invalid output_fp32 is rejected.
    LiteRtNvidiaSubbyteGemvGroupMember bad = members[0];
    bad.output_fp32 = 2;
    EXPECT_EQ(
        LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, rows, kInput, nullptr),
        cudaErrorInvalidValue);
  }
}

}  // namespace
