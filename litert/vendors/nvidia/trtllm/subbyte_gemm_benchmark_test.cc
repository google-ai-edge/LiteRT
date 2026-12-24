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

// The INT4 GEMMs on the shapes of the Gemma 4 prefill: time per launch,
// throughput, a checksum of the output (so two builds of a kernel can be told
// identical or not without a model run) and the error against double
// precision on a sample of rows.
//   bazel test //litert/vendors/nvidia/trtllm:subbyte_gemm_benchmark_test \
//     --test_output=all   (needs a GPU)
// GEMM_BENCH_ITERS=N for more samples; GEMM_VARIANT=int8 runs the int8
// tensor-core kernel on the shapes it takes; GEMM_OUTLIERS=channel gives
// sixteen input dims forty times larger (massive activations), GEMM_OUTLIERS=1
// one activation in 997 forty times larger.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

CudaBuffer Allocate(size_t bytes) {
  void* pointer = nullptr;
  if (cudaMalloc(&pointer, bytes) != cudaSuccess) return nullptr;
  return CudaBuffer(pointer);
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t rounding = ((bits >> 16) & 1u) + 0x7fffu;
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

uint16_t FloatToHalfBits(float value) {
  // Values here are small positives: a plain conversion suffices.
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const int exponent = static_cast<int>((bits >> 23) & 0xff) - 127 + 15;
  const uint32_t mantissa = (bits >> 13) & 0x3ff;
  if (exponent <= 0) return 0;
  return static_cast<uint16_t>((exponent << 10) | mantissa);
}

struct Shape {
  const char* name;
  LiteRtNvidiaGemmShape shape;
};

// The 12B's prefill products at the 1,024-token batch: the fused QKV, the
// output projection, the gated MLP and the down projection; the E4B's and
// E2B's MLPs for the small families.
const Shape kShapes[] = {
    {"12b qkv 1024x3840->8192",
     {1024, 3840, 8192, kLiteRtNvidiaGemmGateNone, 32}},
    {"12b o 1024x4096->3840",
     {1024, 4096, 3840, kLiteRtNvidiaGemmGateNone, 32}},
    {"12b gate+up 1024x3840->15360 gelu",
     {1024, 3840, 15360, kLiteRtNvidiaGemmGateGeluTanh, 32}},
    {"12b down 1024x15360->3840",
     {1024, 15360, 3840, kLiteRtNvidiaGemmGateNone, 32}},
    {"12b qkv per-channel", {1024, 3840, 8192, kLiteRtNvidiaGemmGateNone, 0}},
    {"12b gate+up per-channel",
     {1024, 3840, 15360, kLiteRtNvidiaGemmGateGeluTanh, 0}},
    {"e4b gate+up 1024x2560->10240 gelu",
     {1024, 2560, 10240, kLiteRtNvidiaGemmGateGeluTanh, 32}},
    {"e2b gate+up 1024x1536->6144 gelu",
     {1024, 1536, 6144, kLiteRtNvidiaGemmGateGeluTanh, 32}},
    {"12b down 128 rows", {128, 15360, 3840, kLiteRtNvidiaGemmGateNone, 32}},
    // Qwen 3.5 27B: the linear-attention in-projection, the full-attention
    // q/gate/k/v projection, the output projections, the SwiGLU MLP and its
    // down projection; then the per-channel forms the int8 kernel takes.
    {"qwen qkv 1024x5120->10240",
     {1024, 5120, 10240, kLiteRtNvidiaGemmGateNone, 32}},
    {"qwen attn 1024x5120->14336",
     {1024, 5120, 14336, kLiteRtNvidiaGemmGateNone, 32}},
    {"qwen out 1024x6144->5120",
     {1024, 6144, 5120, kLiteRtNvidiaGemmGateNone, 32}},
    {"qwen gate+up 1024x5120->17408 silu",
     {1024, 5120, 17408, kLiteRtNvidiaGemmGateSilu, 32}},
    {"qwen down 1024x17408->5120",
     {1024, 17408, 5120, kLiteRtNvidiaGemmGateNone, 32}},
    {"qwen qkv per-channel", {1024, 5120, 10240, kLiteRtNvidiaGemmGateNone, 0}},
    {"qwen gate+up per-channel",
     {1024, 5120, 17408, kLiteRtNvidiaGemmGateSilu, 0}},
    {"qwen out per-channel", {1024, 6144, 5120, kLiteRtNvidiaGemmGateNone, 0}},
};

uint64_t Checksum(const std::vector<uint16_t>& values) {
  uint64_t hash = 1469598103934665603ull;
  for (const uint16_t value : values) {
    hash ^= value;
    hash *= 1099511628211ull;
  }
  return hash;
}

TEST(SubbyteGemmBenchmark, PrefillShapes) {
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
  int shared_optin = 0;
  int shared_per_sm = 0;
  int clock_khz = 0;
  int memory_clock_khz = 0;
  cudaDeviceGetAttribute(&shared_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                         device);
  cudaDeviceGetAttribute(&shared_per_sm,
                         cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
  // CUDA 13 dropped the clock fields of cudaDeviceProp.
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device);
  cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device);
  std::printf(
      "device %s: sm_%d%d, %d multiprocessors, %d KB shared per block "
      "(opt-in), %d KB per multiprocessor, %d registers per block, clock %d "
      "MHz, memory clock %d MHz, bus %d bits\n",
      properties.name, properties.major, properties.minor,
      properties.multiProcessorCount, shared_optin / 1024, shared_per_sm / 1024,
      properties.regsPerBlock, clock_khz / 1000, memory_clock_khz / 1000,
      properties.memoryBusWidth);
  const char* iters_env = std::getenv("GEMM_BENCH_ITERS");
  const int iters = iters_env != nullptr ? std::atoi(iters_env) : 20;
  std::printf("%-40s %10s %10s %10s %18s\n", "shape", "us/launch", "TFLOPS",
              "blocks", "checksum");
  for (const Shape& entry : kShapes) {
    const LiteRtNvidiaGemmShape& shape = entry.shape;
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape)) << entry.name;
    const int input = shape.input_size;
    const int output = shape.output_size;
    const int channels = shape.gate != 0 ? 2 * output : output;
    uint32_t state = 2463534242u + shape.rows + input + output;
    const auto next = [&]() -> float {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) * input);
    for (size_t i = 0; i < activation.size(); ++i) {
      const size_t row = i / input;
      float value = next() * (1.0f + static_cast<float>(row % 7));
      const char* outliers = std::getenv("GEMM_OUTLIERS");
      if (outliers != nullptr && std::strcmp(outliers, "channel") == 0) {
        if ((i % input) % 241 == 7) value *= 40.0f;
      } else if (outliers != nullptr && i % 997 == 0) {
        value *= 40.0f;
      }
      activation[i] = FloatToBf16Bits(value);
    }
    std::vector<uint8_t> weights(static_cast<size_t>(channels) * input / 2);
    for (auto& byte : weights) {
      state = state * 1664525u + 1013904223u;
      byte = static_cast<uint8_t>(state >> 24);
    }
    const bool blockwise = shape.scale_block == 32;
    const int blocks = blockwise ? input / 32 : 1;
    std::vector<uint16_t> scales(static_cast<size_t>(channels) * blocks);
    for (auto& scale : scales) {
      const float value = 0.002f + 0.004f * std::fabs(next());
      scale = blockwise ? FloatToHalfBits(value) : FloatToBf16Bits(value);
    }
    ASSERT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), weights.size());
    auto activation_device = Allocate(activation.size() * 2);
    auto weights_device = Allocate(weights.size());
    auto scales_device = Allocate(scales.size() * 2);
    const size_t output_bytes = static_cast<size_t>(shape.rows) * output * 2;
    auto output_device = Allocate(output_bytes);
    auto workspace = Allocate(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape));
    ASSERT_TRUE(activation_device && weights_device && scales_device &&
                output_device && workspace);
    ASSERT_EQ(cudaMemcpy(activation_device.get(), activation.data(),
                         activation.size() * 2, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(weights_device.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(scales_device.get(), scales.data(), scales.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    const char* variant = std::getenv("GEMM_VARIANT");
    const bool int8 = variant != nullptr && std::strcmp(variant, "int8") == 0;
    if (int8 && !LiteRtNvidiaInt8GemmSupports(&shape)) continue;
    auto workspace8 =
        Allocate(int8 ? LiteRtNvidiaInt8GemmWorkspaceBytes(&shape) : 16);
    ASSERT_TRUE(workspace8);
    const auto launch = [&]() {
      if (int8) {
        return LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
            &shape, activation_device.get(), /*positions=*/nullptr, nullptr,
            0.0f, 1.0f, static_cast<const uint8_t*>(weights_device.get()),
            scales_device.get(), output_device.get(), workspace8.get(),
            nullptr);
      }
      return LiteRtNvidiaLaunchBf16Int4Gemm(
          &shape, activation_device.get(),
          static_cast<const uint8_t*>(weights_device.get()),
          scales_device.get(), output_device.get(), workspace.get(), nullptr);
    };
    for (int i = 0; i < 3; ++i) ASSERT_EQ(launch(), cudaSuccess) << entry.name;
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) launch();
    cudaEventRecord(stop);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    const double us = ms * 1000.0 / iters;
    const double flops =
        2.0 * shape.rows * static_cast<double>(channels) * input;
    std::vector<uint16_t> result(static_cast<size_t>(shape.rows) * output);
    ASSERT_EQ(cudaMemcpy(result.data(), output_device.get(), output_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    // The error against double precision on a sample of rows and channels,
    // relative to the results' RMS (the BF16 output rounding alone is
    // about 1.7e-3).
    double err = 0.0, norm = 0.0;
    for (int row = 0; row < shape.rows; row += 97) {
      for (int n = 0; n < output; n += 37) {
        const auto dot = [&](int channel) {
          const uint8_t* packed =
              weights.data() + static_cast<size_t>(channel) * input / 2;
          double sum = 0.0, block_sum = 0.0;
          for (int k = 0; k < input; ++k) {
            const int nibble = (packed[k / 2] >> ((k & 1) * 4)) & 15;
            const uint32_t w =
                static_cast<uint32_t>(
                    activation[static_cast<size_t>(row) * input + k])
                << 16;
            float a;
            std::memcpy(&a, &w, 4);
            block_sum += static_cast<double>(a) * ((nibble ^ 8) - 8);
            if (blockwise && (k + 1) % 32 == 0) {
              const uint16_t sb =
                  scales[static_cast<size_t>(channel) * blocks + k / 32];
              sum += block_sum * std::ldexp(1.0 + (sb & 0x3ff) / 1024.0,
                                            ((sb >> 10) & 0x1f) - 15);
              block_sum = 0.0;
            }
          }
          if (blockwise) return sum;
          const uint32_t w = static_cast<uint32_t>(scales[channel]) << 16;
          float sv;
          std::memcpy(&sv, &w, 4);
          return block_sum * sv;
        };
        const double x = dot(n);
        const double gelu =
            shape.gate == kLiteRtNvidiaGemmGateSilu
                ? x / (1.0 + std::exp(-x))
                : 0.5 * x *
                      (1.0 + std::tanh(0.7978845608028654 *
                                       (x + 0.044715 * x * x * x)));
        const double expected = shape.gate != 0 ? gelu * dot(output + n) : x;
        const uint32_t w =
            static_cast<uint32_t>(result[static_cast<size_t>(row) * output + n])
            << 16;
        float v;
        std::memcpy(&v, &w, 4);
        err += (v - expected) * (v - expected);
        norm += expected * expected;
      }
    }
    std::printf("%-40s %10.1f %10.1f %10d %18llx  rel.err %.2e\n", entry.name,
                us, flops / us * 1e-6, LiteRtNvidiaSubbyteGemmBlocks(&shape),
                static_cast<unsigned long long>(Checksum(result)),
                std::sqrt(err / norm));
  }
}

// The signed INT8 per-channel GEMMs (subbyte_gemm_w8.cu) of the Qwen 4
// 35B-A3B prefill at the 1,024-token batch, with the launches of each per
// chunk: the HyperConnection down and up projections, the shared expert's
// gate, up and router projection and its down projection, the sparse
// attention's indexer, the first layer's projection and the last down
// projection.
struct Int8WeightShape {
  const char* name;
  int calls;
  LiteRtNvidiaGemmShape shape;
};

const Int8WeightShape kInt8WeightShapes[] = {
    {"hc_down 1024x8192->260",
     80,
     {1024, 8192, 260, kLiteRtNvidiaGemmGateNone, 0, 8}},
    {"hc_up 1024x256->8192",
     81,
     {1024, 256, 8192, kLiteRtNvidiaGemmGateNone, 0, 8}},
    {"shexp_gu+rtr 1024x2048->1280",
     40,
     {1024, 2048, 1280, kLiteRtNvidiaGemmGateNone, 0, 8}},
    {"shexp_down 1024x512->2048",
     40,
     {1024, 512, 2048, kLiteRtNvidiaGemmGateNone, 0, 8}},
    {"qsa_idx 1024x2048->640",
     10,
     {1024, 2048, 640, kLiteRtNvidiaGemmGateNone, 0, 8}},
    {"layer0_proj 1024x2048->10240",
     1,
     {1024, 2048, 10240, kLiteRtNvidiaGemmGateNone, 0, 8}},
    {"hc_final 1024x8192->256",
     1,
     {1024, 8192, 256, kLiteRtNvidiaGemmGateNone, 0, 8}},
};

// The median over five timings of `iters` launches each, in microseconds per
// launch. Fails the test on any CUDA error.
template <typename Launch>
void MeasureMedianMicros(int iters, const Launch& launch, double* median_us) {
  std::vector<double> samples;
  for (int repeat = 0; repeat < 5; ++repeat) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
    for (int i = 0; i < iters; ++i) {
      ASSERT_EQ(launch(), cudaSuccess);
    }
    ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
    samples.push_back(ms * 1000.0 / iters);
  }
  std::sort(samples.begin(), samples.end());
  *median_us = samples[samples.size() / 2];
}

// One way to launch the INT8-weight GEMM: the arguments tile_size,
// stream_blocks and split_k of LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks.
struct Int8WeightLaunch {
  int tile_size;
  int stream_blocks;
  int split_k;
};

// Returns whether `mode` is a supported launch configuration for `shape` under
// LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks (and fits its Stream-K workspace).
bool Int8WeightLaunchSupported(const LiteRtNvidiaGemmShape& shape,
                               const Int8WeightLaunch& mode) {
  if (mode.tile_size == 0) {
    return mode.stream_blocks == 0 && mode.split_k == 0;
  }
  if (mode.tile_size != 64 && mode.tile_size != 128 && mode.tile_size != 136) {
    return false;
  }
  if (mode.stream_blocks < 0) return false;
  if (mode.split_k == 0) return true;
  if (mode.tile_size == 64 || mode.stream_blocks == 0) return false;
  const size_t limit = LiteRtNvidiaInt8WeightGemmPartBytes(&shape);
  if (limit == 0) return false;
  const uint64_t row_tiles = static_cast<uint64_t>(shape.rows / 128);
  const uint64_t col_tiles =
      (static_cast<uint64_t>(shape.output_size) + mode.tile_size - 1) /
      mode.tile_size;
  const uint64_t slot_bytes = mode.tile_size == 136 ? 69632ull : 65536ull;
  const uint64_t tiles = row_tiles * col_tiles;
  const uint64_t max_slots = static_cast<uint64_t>(limit) / slot_bytes;
  return tiles <= max_slots &&
         static_cast<uint64_t>(mode.stream_blocks) <= max_slots - tiles;
}

// GEMM_W8_LAUNCHES lists the launches to time as tile_size[:stream_blocks[:
// split_k]], separated by commas: "0,128,64,128:128,136:128:1" is the
// launch's own choice, the two grids, 128 blocks over whole 128x128 tiles and
// Stream-K with 128 blocks over the wide tiles. The default is "0". A launch
// that the shape does not take prints "-". Each line gives the pre-pass alone,
// then per launch the whole product with its pre-pass, its throughput and the
// values that differ from the first launch's output; the last line gives the
// time of the launches of one chunk.
// GEMM_W8_COLD=N (default 1) gives the launches N copies of the weights, the
// workspace and the output and takes them in turn. With 8 copies a launch
// finds none of them in the device's cache, as in a model, whose other layers
// use the cache between two launches of a product. The activations stay one
// buffer: in a model the layer before has just written them.
TEST(SubbyteGemmBenchmark, Int8WeightPrefillShapes) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  const char* iters_env = std::getenv("GEMM_BENCH_ITERS");
  const int iters = iters_env != nullptr ? std::atoi(iters_env) : 40;
  const char* cold_env = std::getenv("GEMM_W8_COLD");
  const int copies = cold_env != nullptr ? std::max(1, std::atoi(cold_env)) : 1;
  std::vector<Int8WeightLaunch> launches;
  const char* launches_env = std::getenv("GEMM_W8_LAUNCHES");
  for (const char* p = launches_env != nullptr ? launches_env : "0";
       *p != '\0';) {
    Int8WeightLaunch launch = {0, 0, 0};
    int* fields[] = {&launch.tile_size, &launch.stream_blocks, &launch.split_k};
    for (int* field : fields) {
      char* end = nullptr;
      *field = static_cast<int>(std::strtol(p, &end, 10));
      ASSERT_NE(end, p) << "GEMM_W8_LAUNCHES";
      p = end;
      if (*p != ':') break;
      ++p;
    }
    launches.push_back(launch);
    if (*p == ',') ++p;
  }
  std::vector<double> chunk_us(launches.size(), 0.0);
  std::vector<size_t> mode_shapes(launches.size(), 0);
  double chunk_prepass_us = 0.0;
  for (const Int8WeightShape& entry : kInt8WeightShapes) {
    const LiteRtNvidiaGemmShape& shape = entry.shape;
    ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&shape)) << entry.name;
    const int input = shape.input_size;
    const int output = shape.output_size;
    uint32_t state = 2463534242u + shape.rows + input + output;
    const auto next = [&]() -> float {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };
    std::vector<uint16_t> activation(static_cast<size_t>(shape.rows) * input);
    for (size_t i = 0; i < activation.size(); ++i) {
      activation[i] = FloatToBf16Bits(
          next() * (1.0f + static_cast<float>((i / input) % 7)));
    }
    std::vector<uint8_t> weights(static_cast<size_t>(output) * input);
    for (auto& byte : weights) {
      state = state * 1664525u + 1013904223u;
      byte = static_cast<uint8_t>(state >> 24);
    }
    std::vector<uint16_t> scales(output);
    for (auto& scale : scales) {
      scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(next()));
    }
    ASSERT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), weights.size());
    auto activation_device = Allocate(activation.size() * 2);
    auto scales_device = Allocate(scales.size() * 2);
    const size_t output_bytes = static_cast<size_t>(shape.rows) * output * 2;
    ASSERT_TRUE(activation_device && scales_device);
    ASSERT_EQ(cudaMemcpy(activation_device.get(), activation.data(),
                         activation.size() * 2, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(scales_device.get(), scales.data(), scales.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    // The copies that the launches take in turn.
    std::vector<CudaBuffer> weights_copies;
    std::vector<CudaBuffer> workspaces;
    std::vector<CudaBuffer> outputs;
    for (int copy = 0; copy < copies; ++copy) {
      weights_copies.push_back(Allocate(weights.size()));
      workspaces.push_back(
          Allocate(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape)));
      outputs.push_back(Allocate(output_bytes));
      ASSERT_TRUE(weights_copies.back() && workspaces.back() && outputs.back());
      ASSERT_EQ(cudaMemcpy(weights_copies.back().get(), weights.data(),
                           weights.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    int turn = 0;
    // The pre-pass writes the row scales, then the scaled rows, as the launch
    // lays its workspace out.
    const size_t scale_bytes =
        (static_cast<size_t>(shape.rows) * sizeof(float) + 255) / 256 * 256;
    const auto prepass = [&]() {
      void* workspace = workspaces[turn++ % copies].get();
      return LiteRtNvidiaLaunchGemmScaleRowsNormed(
          activation_device.get(), nullptr, shape.rows, input, nullptr, 0.0f,
          1.0f, static_cast<float*>(workspace),
          static_cast<char*>(workspace) + scale_bytes, nullptr);
    };
    for (int i = 0; i < 3; ++i) ASSERT_EQ(prepass(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    double prepass_us = 0.0;
    ASSERT_NO_FATAL_FAILURE(MeasureMedianMicros(iters, prepass, &prepass_us));
    chunk_prepass_us += prepass_us * entry.calls;
    const double flops = 2.0 * shape.rows * static_cast<double>(output) * input;
    std::printf("%-30s x%-2d pre-pass %5.1f us", entry.name, entry.calls,
                prepass_us);
    std::vector<uint16_t> reference;
    for (size_t v = 0; v < launches.size(); ++v) {
      const Int8WeightLaunch& mode = launches[v];
      const auto launch = [&]() {
        const int copy = turn++ % copies;
        return LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks(
            &shape, activation_device.get(), nullptr, 0.0f, 1.0f,
            static_cast<const uint8_t*>(weights_copies[copy].get()),
            scales_device.get(), outputs[copy].get(), workspaces[copy].get(),
            mode.tile_size, mode.stream_blocks, mode.split_k, nullptr);
      };
      for (const CudaBuffer& buffer : outputs) {
        ASSERT_EQ(cudaMemset(buffer.get(), 0xff, output_bytes), cudaSuccess);
      }
      if (!Int8WeightLaunchSupported(shape, mode)) {
        EXPECT_EQ(launch(), cudaErrorInvalidValue);
        std::printf(" | %d:%d:%d -", mode.tile_size, mode.stream_blocks,
                    mode.split_k);
        continue;
      }
      ASSERT_EQ(launch(), cudaSuccess);
      for (int i = 0; i < 2 * copies; ++i) ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      double us = 0.0;
      ASSERT_NO_FATAL_FAILURE(MeasureMedianMicros(iters, launch, &us));
      chunk_us[v] += us * entry.calls;
      ++mode_shapes[v];
      std::vector<uint16_t> result(static_cast<size_t>(shape.rows) * output);
      ASSERT_EQ(cudaMemcpy(result.data(), outputs[0].get(), output_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      size_t differing = 0;
      if (reference.empty()) {
        reference = result;
      } else {
        for (size_t i = 0; i < result.size(); ++i) {
          differing += result[i] != reference[i];
        }
      }
      std::printf(" | %d:%d:%d %5.1f us %5.1f TFLOPS diff %zu", mode.tile_size,
                  mode.stream_blocks, mode.split_k, us, flops / us * 1e-6,
                  differing);
    }
    if (reference.empty()) {
      std::printf(" | -\n");
    } else {
      std::printf(" | %016llx\n",
                  static_cast<unsigned long long>(Checksum(reference)));
    }
  }
  const size_t total_shapes = std::size(kInt8WeightShapes);
  std::printf("%-30s     pre-pass %5.2f ms", "one chunk",
              chunk_prepass_us * 1e-3);
  for (size_t v = 0; v < launches.size(); ++v) {
    if (mode_shapes[v] == total_shapes) {
      std::printf(" | %d:%d:%d %5.2f ms", launches[v].tile_size,
                  launches[v].stream_blocks, launches[v].split_k,
                  chunk_us[v] * 1e-3);
    } else {
      std::printf(" | %d:%d:%d n/a (%zu/%zu)", launches[v].tile_size,
                  launches[v].stream_blocks, launches[v].split_k,
                  mode_shapes[v], total_shapes);
    }
  }
  std::printf("\n");
}

}  // namespace
