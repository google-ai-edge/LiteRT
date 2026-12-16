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

// A bench of diffusion graphs under the diffusion partition policy: either
// built-in single-stream transformer blocks (SingleStreamBlockGraph) or real
// .tflite models (--bench_model). Each case is built with the plugin's graph
// builder as the other GPU tests build their graphs, run on the device, and
// timed as a whole and layer by layer.
//
// For each case it prints
//   FLUX_BENCH_BUILD case="..." engine_bytes= build_ms=
//   FLUX_BENCH case="..." median_ms= min_ms= max_ms= engine_bytes=
//       device_memory_bytes= aux_streams= non_finite=
//   FLUX_BENCH_LAYER case="..." ms= name="..."      (slowest first, up to
//                                                    --bench_layers entries)
//   FLUX_ENGINE_INFO case="..." / the engine inspector's JSON /
//   FLUX_ENGINE_INFO_END
// and asserts only that the outputs are finite (not under 16-bit FP16
// activations, whose range the values of a block exceed: there only the time
// counts).
//
// Run on a GPU host with the TensorRT-RTX library on the path:
//   LD_LIBRARY_PATH=<sdk>/lib diffusion_block_bench_gpu_test \
//       [--bench_cases=<substring>] \
//       [--bench_model=<file.tflite>[,<file>...]] \
//       [--bench_env="<name>:<VAR>=<v>,<VAR>=<v>;<name>:..."] \
//       [--bench_layers=<n|all>]
// --bench_build_only builds the plan of each case and stops, which needs no
// GPU.

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model_load.h"
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/compiler/flux_lowering_test_graphs.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"

ABSL_FLAG(std::string, bench_cases, "",
          "A case runs when its name contains this string; empty runs every "
          "case. Built-in names are \"<size>x<blocks> <weights> <set>\"; "
          "model names are \"<file-stem> <set>\".");
ABSL_FLAG(std::string, bench_model, "",
          "Comma-separated list of .tflite model files to bench (subgraph 0) "
          "instead of the built-in single-stream transformer blocks.");
ABSL_FLAG(std::string, bench_env, "",
          "Runtime environment sets \"<name>:<VAR>=<v>,<VAR>=<v>;<name>:...\" "
          "(empty list after ':' sets no overrides). Replaces built-in sets "
          "when non-empty, for built-in graphs and --bench_model alike.");
ABSL_FLAG(std::string, bench_layers, "16",
          "Maximum number of FLUX_BENCH_LAYER lines per case (non-negative "
          "integer, or \"all\" for every layer).");
ABSL_FLAG(bool, bench_build_only, false,
          "Build the plan of each selected case and stop: needs no GPU.");
ABSL_FLAG(int32_t, bench_warmup_runs, 5,
          "Executions of a case before the timed ones.");
ABSL_FLAG(int32_t, bench_timed_runs, 30, "Timed executions of a case.");

namespace {

using ::litert::nvidia::FloatToHalfBits;
using ::litert::nvidia::HalfBitsToFloat;
using ::litert::nvidia::TensorRtBuildResult;
using ::litert::nvidia::TensorRtLogger;
using ::litert::nvidia::flux_test::BlockWeightKind;
using ::litert::nvidia::flux_test::BlockWeightKindName;
using ::litert::nvidia::flux_test::kActivations;
using ::litert::nvidia::flux_test::kFoldInt4Weights;
using ::litert::nvidia::flux_test::kFp8DynamicInputs;
using ::litert::nvidia::flux_test::kFp8QdqShared;
using ::litert::nvidia::flux_test::kGemmShift;
using ::litert::nvidia::flux_test::kHalfScores;
using ::litert::nvidia::flux_test::kInt8Products;
using ::litert::nvidia::flux_test::kNarrowProducts;
using ::litert::nvidia::flux_test::kPolicy;
using ::litert::nvidia::flux_test::ScopedTestEnv;
using ::litert::nvidia::flux_test::SingleStreamBlockGraph;
using ::litert::nvidia::flux_test::SingleStreamBlockShape;
using ::litert::nvidia::flux_test::SingleStreamBlockWeights;

constexpr char kMaxAuxStreams[] = "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS";
constexpr char kDumpEngineInfo[] = "LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO";

// The heads of a block and the depth of a head: a token is 3072 wide.
constexpr int32_t kHeads = 24;
constexpr int32_t kHeadDepth = 128;
constexpr int32_t kMaxBlocks = 2;

// The tokens of a block: a large image behind a short text, where the
// kernels are long, and a small image behind a long text, where they are
// short and the cost of launching them shows.
struct BenchSize {
  const char* name;
  int32_t text_tokens;
  int32_t image_tokens;
};

constexpr BenchSize kBenchSizes[] = {
    {"t80+i4096", 80, 4096},
    {"t512+i256", 512, 256},
};

constexpr BlockWeightKind kBenchWeightKinds[] = {
    BlockWeightKind::kFloat16,
    BlockWeightKind::kFp8PerRow,
    BlockWeightKind::kFp8StaticQdq,
    BlockWeightKind::kInt4Blockwise,
};

// One environment variable set for the build of a case, next to the
// diffusion policy.
struct BenchEnvironment {
  std::string name;
  std::vector<std::pair<std::string, std::string>> vars;
  // When non-empty, the environment runs only for these built-in weight kinds.
  std::vector<BlockWeightKind> allowed_kinds;
  // Whether the outputs have to be finite.
  bool finite_outputs = true;
};

std::vector<BenchEnvironment> BuiltinBenchEnvironments() {
  return {
      // The plan as it is built today.
      {"base", {}, {}, true},
      // No auxiliary streams: their effect on the time, and on what the
      // profiler attributes to each layer.
      {"aux0", {{kMaxAuxStreams, "0"}}, {}, true},
      // Every activation in 16 bits: the ceiling of what typed values between
      // the products can win. The values of a real model overflow it.
      {"half", {{kActivations, "1"}}, {}, false},
      // One stream and kHALF: attributes the kHALF ceiling kernel by kernel.
      {"aux0_half", {{kMaxAuxStreams, "0"}, {kActivations, "1"}}, {}, false},
      // Rollback for default-ON HALF_SCORES (schema v15): FP32 scores/softmax
      // with one stream (directly comparable against aux0).
      {"half_scores0", {{kMaxAuxStreams, "0"}, {kHalfScores, "0"}}, {}, true},
      // The cost of the power-of-two scales around the 16-bit products.
      {"shift0", {{kGemmShift, "0"}}, {}, true},
      // Candidates: the products that share one Q/DQ pair fused, with one
      // quantize for the pair and with one per product.
      {"qdq_shared1",
       {{kFp8QdqShared, "1"}},
       {BlockWeightKind::kFp8StaticQdq},
       true},
      {"qdq_shared2",
       {{kFp8QdqShared, "2"}},
       {BlockWeightKind::kFp8StaticQdq},
       true},
      // Dynamic E4M3FN activation quantization on direct per-row FP8 products
      // is default 1 (base); fp8_dyn0 rolls back and fp8_dyn2 uses one
      // quantize per product.
      {"fp8_dyn0",
       {{kFp8DynamicInputs, "0"}},
       {BlockWeightKind::kFp8PerRow},
       true},
      {"fp8_dyn2",
       {{kFp8DynamicInputs, "2"}},
       {BlockWeightKind::kFp8PerRow},
       true},
      // Candidate W5-int8: per-token dynamic INT8 x per-row INT8 products, on
      // every eligible FC (1), shared-input FCs only (2), or the kHALF-dequant
      // probe (4, one stream), for FP16 and FP8 weight kinds.
      {"int8",
       {{kInt8Products, "1"}},
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow,
        BlockWeightKind::kFp8StaticQdq},
       true},
      {"int8_shared",
       {{kInt8Products, "2"}},
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow,
        BlockWeightKind::kFp8StaticQdq},
       true},
      {"int8_half",
       {{kMaxAuxStreams, "0"}, {kInt8Products, "4"}},
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow,
        BlockWeightKind::kFp8StaticQdq},
       true},
      // Candidate NP: narrow private-input products dynamically quantized in
      // INT8 or FP8, with one stream (comparable directly against aux0).
      {"narrow_int8",
       {{kMaxAuxStreams, "0"}, {kNarrowProducts, "int8"}},
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow},
       true},
      {"narrow_fp8",
       {{kMaxAuxStreams, "0"}, {kNarrowProducts, "fp8"}},
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow},
       true},
      // Candidate F4: fold blockwise INT4 weights to FLOAT16 constants on the
      // host, with one stream (comparable against aux0 and base).
      {"fold_int4",
       {{kMaxAuxStreams, "0"}, {kFoldInt4Weights, "1"}},
       {BlockWeightKind::kInt4Blockwise},
       true},
  };
}

std::vector<std::string> SplitChar(const std::string& input, char delim) {
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= input.size()) {
    const size_t pos = input.find(delim, start);
    if (pos == std::string::npos) {
      parts.push_back(input.substr(start));
      break;
    }
    parts.push_back(input.substr(start, pos - start));
    start = pos + 1;
  }
  return parts;
}

// Parses --bench_env="<name>:<VAR>=<v>,<VAR>=<v>;<name>:...".
bool ParseBenchEnvironments(const std::string& spec,
                            std::vector<BenchEnvironment>* out,
                            std::string* error) {
  out->clear();
  if (spec.empty()) {
    return true;
  }
  for (const std::string& entry : SplitChar(spec, ';')) {
    if (entry.empty()) {
      continue;
    }
    const size_t colon = entry.find(':');
    if (colon == std::string::npos || colon == 0) {
      *error = "Invalid --bench_env entry (expected <name>:<vars>): " + entry;
      return false;
    }
    BenchEnvironment env;
    env.name = entry.substr(0, colon);
    env.finite_outputs = true;
    const std::string rest = entry.substr(colon + 1);
    if (!rest.empty()) {
      for (const std::string& assignment : SplitChar(rest, ',')) {
        const size_t eq = assignment.find('=');
        if (eq == std::string::npos || eq == 0) {
          *error = "Invalid --bench_env assignment (expected VAR=val): " +
                   assignment;
          return false;
        }
        const std::string key = assignment.substr(0, eq);
        const std::string value = assignment.substr(eq + 1);
        if (key == kActivations && value == "1") {
          env.finite_outputs = false;
        }
        env.vars.emplace_back(key, value);
      }
    }
    out->push_back(std::move(env));
  }
  if (out->empty()) {
    *error = "--bench_env parsed no environment sets: " + spec;
    return false;
  }
  return true;
}

bool ParseBenchLayersLimit(const std::string& flag, size_t* limit,
                           std::string* error) {
  if (flag == "all") {
    *limit = std::numeric_limits<size_t>::max();
    return true;
  }
  if (flag.empty()) {
    *error = "Empty --bench_layers value (expected non-negative int or all)";
    return false;
  }
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(flag.c_str(), &end, 10);
  if (end == flag.c_str() || *end != '\0' || flag[0] == '-') {
    *error =
        "Invalid --bench_layers value (expected non-negative int or all): " +
        flag;
    return false;
  }
  *limit = static_cast<size_t>(parsed);
  return true;
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_) {
    other.ptr_ = nullptr;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      ptr_ = other.ptr_;
      other.ptr_ = nullptr;
    }
    return *this;
  }

  cudaError_t Allocate(size_t bytes) {
    Reset();
    return cudaMalloc(&ptr_, bytes);
  }

  void* data() const { return ptr_; }

 private:
  void Reset() {
    if (ptr_ != nullptr) {
      EXPECT_EQ(cudaFree(ptr_), cudaSuccess);
      ptr_ = nullptr;
    }
  }

  void* ptr_ = nullptr;
};

class CudaStream {
 public:
  CudaStream() = default;
  ~CudaStream() {
    if (stream_ != nullptr) {
      EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
    }
  }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  cudaError_t Create() { return cudaStreamCreate(&stream_); }
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

// Keeps the time TensorRT reports for each layer of an execution, in the
// order of the reports.
class LayerTimes final : public nvinfer1::IProfiler {
 public:
  void reportLayerTime(const char* layer_name, float ms) noexcept override {
    layers_.emplace_back(layer_name == nullptr ? "" : layer_name, ms);
  }

  // The layers, slowest first; layers of one time stay in report order.
  std::vector<std::pair<std::string, float>> SlowestFirst() const {
    std::vector<std::pair<std::string, float>> sorted = layers_;
    std::stable_sort(
        sorted.begin(), sorted.end(),
        [](const auto& a, const auto& b) { return a.second > b.second; });
    return sorted;
  }

 private:
  std::vector<std::pair<std::string, float>> layers_;
};

size_t TensorVolume(const nvinfer1::Dims& dims) {
  if (dims.nbDims < 0) return 0;
  size_t volume = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) return 0;
    volume *= static_cast<size_t>(dims.d[i]);
  }
  return volume;
}

size_t ElementSizeBytes(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
      return 2;
    case nvinfer1::DataType::kINT64:
      return 8;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kFP8:
      return 1;
    default:
      return 0;
  }
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t raw = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

float NextUnitNormal(uint32_t* state) {
  const double u1 =
      1.0 - static_cast<double>(SingleStreamBlockWeights::NextUniform(state));
  const double u2 =
      static_cast<double>(SingleStreamBlockWeights::NextUniform(state));
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                            std::cos(6.283185307179586 * u2));
}

// Generates deterministic host input bytes for an arbitrary engine tensor:
// floats are unit normal from a fixed seed, integers/bools are zero.
std::vector<uint8_t> GenerateInputBytes(nvinfer1::DataType type,
                                        size_t elements, uint32_t seed) {
  const size_t elem_bytes = ElementSizeBytes(type);
  std::vector<uint8_t> bytes(elements * elem_bytes, 0);
  uint32_t state = seed;
  if (type == nvinfer1::DataType::kFLOAT) {
    auto* dst = reinterpret_cast<float*>(bytes.data());
    for (size_t i = 0; i < elements; ++i) {
      dst[i] = NextUnitNormal(&state);
    }
  } else if (type == nvinfer1::DataType::kHALF) {
    auto* dst = reinterpret_cast<uint16_t*>(bytes.data());
    for (size_t i = 0; i < elements; ++i) {
      dst[i] = FloatToHalfBits(NextUnitNormal(&state));
    }
  } else if (type == nvinfer1::DataType::kBF16) {
    auto* dst = reinterpret_cast<uint16_t*>(bytes.data());
    for (size_t i = 0; i < elements; ++i) {
      dst[i] = FloatToBf16Bits(NextUnitNormal(&state));
    }
  }
  return bytes;
}

size_t CountNonFiniteBytes(nvinfer1::DataType type,
                           const std::vector<uint8_t>& bytes, size_t elements) {
  size_t non_finite = 0;
  if (type == nvinfer1::DataType::kFLOAT) {
    const auto* src = reinterpret_cast<const float*>(bytes.data());
    for (size_t i = 0; i < elements; ++i) {
      if (!std::isfinite(src[i])) ++non_finite;
    }
  } else if (type == nvinfer1::DataType::kHALF) {
    const auto* src = reinterpret_cast<const uint16_t*>(bytes.data());
    for (size_t i = 0; i < elements; ++i) {
      if (!std::isfinite(HalfBitsToFloat(src[i]))) ++non_finite;
    }
  } else if (type == nvinfer1::DataType::kBF16) {
    const auto* src = reinterpret_cast<const uint16_t*>(bytes.data());
    for (size_t i = 0; i < elements; ++i) {
      if (!std::isfinite(Bf16BitsToFloat(src[i]))) ++non_finite;
    }
  }
  return non_finite;
}

double MillisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

// Runs the plan of `built` on the device and prints the lines of the case.
// If `explicit_float_inputs` is non-null, binds those FLOAT32 host vectors;
// otherwise generates deterministic inputs for each engine input tensor.
void RunAndReport(const std::string& name, const TensorRtBuildResult& built,
                  const std::vector<std::vector<float>>* explicit_float_inputs,
                  bool finite_outputs, size_t layers_limit) {
  if (explicit_float_inputs != nullptr) {
    ASSERT_EQ(built.input_names.size(), explicit_float_inputs->size());
  }

  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(built.engine.data(), built.engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  std::vector<DeviceBuffer> device_inputs(built.input_names.size());
  for (size_t i = 0; i < built.input_names.size(); ++i) {
    const char* input_name = built.input_names[i].c_str();
    const nvinfer1::DataType dtype = engine->getTensorDataType(input_name);
    const size_t elements = TensorVolume(engine->getTensorShape(input_name));
    const size_t elem_bytes = ElementSizeBytes(dtype);
    ASSERT_GT(elem_bytes, 0u) << "unsupported input dtype for " << input_name;
    const size_t bytes = elements * elem_bytes;
    ASSERT_EQ(device_inputs[i].Allocate(std::max<size_t>(bytes, 1)),
              cudaSuccess);
    if (explicit_float_inputs != nullptr) {
      ASSERT_EQ(dtype, nvinfer1::DataType::kFLOAT) << "input " << input_name;
      ASSERT_EQ(elements, (*explicit_float_inputs)[i].size())
          << "input " << input_name;
      ASSERT_EQ(cudaMemcpy(device_inputs[i].data(),
                           (*explicit_float_inputs)[i].data(), bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    } else if (bytes > 0) {
      const std::vector<uint8_t> generated = GenerateInputBytes(
          dtype, elements, 0x2545F491u + static_cast<uint32_t>(i));
      ASSERT_EQ(cudaMemcpy(device_inputs[i].data(), generated.data(), bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    ASSERT_TRUE(context->setTensorAddress(input_name, device_inputs[i].data()));
  }

  std::vector<DeviceBuffer> device_outputs(built.output_names.size());
  std::vector<nvinfer1::DataType> output_types(built.output_names.size());
  std::vector<size_t> output_elements(built.output_names.size());
  for (size_t i = 0; i < built.output_names.size(); ++i) {
    const char* output_name = built.output_names[i].c_str();
    output_types[i] = engine->getTensorDataType(output_name);
    output_elements[i] = TensorVolume(engine->getTensorShape(output_name));
    const size_t elem_bytes = ElementSizeBytes(output_types[i]);
    ASSERT_GT(elem_bytes, 0u) << "unsupported output dtype for " << output_name;
    const size_t bytes = output_elements[i] * elem_bytes;
    ASSERT_EQ(device_outputs[i].Allocate(std::max<size_t>(bytes, 1)),
              cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(output_name, device_outputs[i].data()));
  }

  CudaStream stream;
  ASSERT_EQ(stream.Create(), cudaSuccess);
  const int warmup_runs = std::max(0, absl::GetFlag(FLAGS_bench_warmup_runs));
  const int timed_runs = std::max(1, absl::GetFlag(FLAGS_bench_timed_runs));
  for (int i = 0; i < warmup_runs; ++i) {
    ASSERT_TRUE(context->enqueueV3(stream.get()));
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  }
  std::vector<double> times_ms;
  times_ms.reserve(timed_runs);
  for (int i = 0; i < timed_runs; ++i) {
    const auto start = std::chrono::steady_clock::now();
    ASSERT_TRUE(context->enqueueV3(stream.get()));
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    times_ms.push_back(MillisecondsSince(start));
  }
  std::sort(times_ms.begin(), times_ms.end());
  const size_t middle = times_ms.size() / 2;
  const double median_ms =
      times_ms.size() % 2 == 1
          ? times_ms[middle]
          : 0.5 * (times_ms[middle - 1] + times_ms[middle]);

  size_t non_finite = 0;
  for (size_t i = 0; i < built.output_names.size(); ++i) {
    const size_t bytes = output_elements[i] * ElementSizeBytes(output_types[i]);
    if (bytes == 0) continue;
    std::vector<uint8_t> host_bytes(bytes);
    ASSERT_EQ(cudaMemcpy(host_bytes.data(), device_outputs[i].data(), bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    non_finite +=
        CountNonFiniteBytes(output_types[i], host_bytes, output_elements[i]);
  }
  std::printf(
      "FLUX_BENCH case=\"%s\" median_ms=%.3f min_ms=%.3f max_ms=%.3f "
      "engine_bytes=%zu device_memory_bytes=%lld aux_streams=%d "
      "non_finite=%zu\n",
      name.c_str(), median_ms, times_ms.front(), times_ms.back(),
      built.engine.size(),
      static_cast<long long>(engine->getDeviceMemorySizeV2()),
      engine->getNbAuxStreams(), non_finite);
  std::fflush(stdout);
  if (finite_outputs) {
    EXPECT_EQ(non_finite, 0u) << name;
  }

  // One more execution, under a profiler: the time of each layer.
  LayerTimes layer_times;
  context->setProfiler(&layer_times);
  const bool profiled = context->enqueueV3(stream.get());
  const cudaError_t synchronized = cudaStreamSynchronize(stream.get());
  context->setProfiler(nullptr);
  ASSERT_TRUE(profiled);
  ASSERT_EQ(synchronized, cudaSuccess);
  const auto sorted_layers = layer_times.SlowestFirst();
  const size_t to_print = std::min(layers_limit, sorted_layers.size());
  for (size_t i = 0; i < to_print; ++i) {
    std::printf("FLUX_BENCH_LAYER case=\"%s\" ms=%.4f name=\"%s\"\n",
                name.c_str(), sorted_layers[i].second,
                sorted_layers[i].first.c_str());
  }

  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  const char* info = inspector ? inspector->getEngineInformation(
                                     nvinfer1::LayerInformationFormat::kJSON)
                               : nullptr;
  std::printf("FLUX_ENGINE_INFO case=\"%s\"\n%s\nFLUX_ENGINE_INFO_END\n",
              name.c_str(), info != nullptr ? info : "(null)");
  std::fflush(stdout);
}

std::string CaseName(const BenchSize& size, int32_t blocks,
                     BlockWeightKind kind,
                     const BenchEnvironment& environment) {
  return std::string(size.name) + "x" + std::to_string(blocks) + " " +
         BlockWeightKindName(kind) + " " + environment.name;
}

bool CaseSelected(const std::string& name) {
  const std::string wanted = absl::GetFlag(FLAGS_bench_cases);
  return wanted.empty() || name.find(wanted) != std::string::npos;
}

TEST(DiffusionBlockBench, SingleStreamBlock) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  // Each plan carries the names of its layers.
  ScopedTestEnv engine_info(kDumpEngineInfo, "1");
  const bool build_only = absl::GetFlag(FLAGS_bench_build_only);

  size_t layers_limit = 16;
  std::string parse_error;
  ASSERT_TRUE(ParseBenchLayersLimit(absl::GetFlag(FLAGS_bench_layers),
                                    &layers_limit, &parse_error))
      << parse_error;

  const std::string custom_env_spec = absl::GetFlag(FLAGS_bench_env);
  std::vector<BenchEnvironment> custom_envs;
  ASSERT_TRUE(
      ParseBenchEnvironments(custom_env_spec, &custom_envs, &parse_error))
      << parse_error;

  const std::string model_flag = absl::GetFlag(FLAGS_bench_model);
  if (!model_flag.empty()) {
    const std::vector<BenchEnvironment> envs =
        custom_envs.empty()
            ? std::vector<BenchEnvironment>{{"base", {}, {}, true}}
            : custom_envs;
    size_t cases = 0;
    for (const std::string& model_path : SplitChar(model_flag, ',')) {
      if (model_path.empty()) continue;
      auto model = litert::internal::LoadModelFromFile(model_path);
      ASSERT_TRUE(model.HasValue())
          << "Failed to load --bench_model=" << model_path;
      ASSERT_GE((*model)->NumSubgraphs(), 1u) << model_path;
      const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                                &(*model)->Subgraph(0));
      const std::string stem =
          std::filesystem::path(model_path).stem().string();
      for (const BenchEnvironment& environment : envs) {
        const std::string name = stem + " " + environment.name;
        if (!CaseSelected(name)) {
          continue;
        }
        SCOPED_TRACE(name);
        ++cases;
        std::vector<std::unique_ptr<ScopedTestEnv>> scoped_vars;
        scoped_vars.reserve(environment.vars.size());
        for (const auto& [var, val] : environment.vars) {
          scoped_vars.push_back(std::make_unique<ScopedTestEnv>(
              var.c_str(), val.empty() ? nullptr : val.c_str()));
        }
        bool all_supported = true;
        for (const auto& op : subgraph.Ops()) {
          if (!litert::nvidia::IsTensorRtOpSupported(op)) {
            ADD_FAILURE() << name << ": unsupported op";
            all_supported = false;
            break;
          }
        }
        if (!all_supported) {
          continue;
        }
        const auto build_start = std::chrono::steady_clock::now();
        auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
        const double build_ms = MillisecondsSince(build_start);
        if (!built.HasValue()) {
          ADD_FAILURE() << built.Error().Message();
          continue;
        }
        std::printf(
            "FLUX_BENCH_BUILD case=\"%s\" engine_bytes=%zu build_ms=%.0f\n",
            name.c_str(), built->engine.size(), build_ms);
        std::fflush(stdout);
        if (build_only) {
          continue;
        }
        RunAndReport(name, *built, /*explicit_float_inputs=*/nullptr,
                     environment.finite_outputs, layers_limit);
      }
    }
    EXPECT_GT(cases, 0u) << "--bench_cases=" << absl::GetFlag(FLAGS_bench_cases)
                         << " selects no model case";
    return;
  }

  // Built-in single-stream transformer block matrix.
  // Clear built-in set variables so caller env doesn't distort built-in sets
  // unless --bench_env overrides the set list.
  std::optional<ScopedTestEnv> no_aux_streams;
  std::optional<ScopedTestEnv> no_activations;
  std::optional<ScopedTestEnv> no_shift;
  std::optional<ScopedTestEnv> no_shared_qdq;
  std::optional<ScopedTestEnv> no_fp8_dyn;
  std::optional<ScopedTestEnv> no_int8_products;
  std::optional<ScopedTestEnv> no_half_scores;
  std::optional<ScopedTestEnv> no_narrow_products;
  std::optional<ScopedTestEnv> no_fold_int4;
  if (custom_envs.empty()) {
    no_aux_streams.emplace(kMaxAuxStreams, nullptr);
    no_activations.emplace(kActivations, nullptr);
    no_shift.emplace(kGemmShift, nullptr);
    no_shared_qdq.emplace(kFp8QdqShared, nullptr);
    no_fp8_dyn.emplace(kFp8DynamicInputs, nullptr);
    no_int8_products.emplace(kInt8Products, nullptr);
    no_half_scores.emplace(kHalfScores, nullptr);
    no_narrow_products.emplace(kNarrowProducts, nullptr);
    no_fold_int4.emplace(kFoldInt4Weights, nullptr);
  }
  const std::vector<BenchEnvironment> envs =
      custom_envs.empty() ? BuiltinBenchEnvironments() : custom_envs;

  size_t cases = 0;
  for (const BlockWeightKind kind : kBenchWeightKinds) {
    // The weights of a kind are generated when its first case runs.
    std::unique_ptr<SingleStreamBlockWeights> weights;
    for (const BenchSize& size : kBenchSizes) {
      for (int32_t blocks = 1; blocks <= kMaxBlocks; ++blocks) {
        std::unique_ptr<SingleStreamBlockGraph> graph;
        std::vector<std::vector<float>> inputs;
        for (const BenchEnvironment& environment : envs) {
          if (!environment.allowed_kinds.empty() &&
              std::find(environment.allowed_kinds.begin(),
                        environment.allowed_kinds.end(),
                        kind) == environment.allowed_kinds.end()) {
            continue;
          }
          const std::string name = CaseName(size, blocks, kind, environment);
          if (!CaseSelected(name)) {
            continue;
          }
          SCOPED_TRACE(name);
          ++cases;
          if (weights == nullptr) {
            weights = std::make_unique<SingleStreamBlockWeights>(
                kind, kHeads, kHeadDepth, kMaxBlocks);
          }
          if (graph == nullptr) {
            SingleStreamBlockShape shape;
            shape.text_tokens = size.text_tokens;
            shape.image_tokens = size.image_tokens;
            shape.heads = kHeads;
            shape.head_depth = kHeadDepth;
            shape.blocks = blocks;
            graph = std::make_unique<SingleStreamBlockGraph>(shape, *weights);
            ASSERT_TRUE(graph->AllOpsSupported());
            if (!build_only) {
              inputs = graph->Inputs();
            }
          }
          std::vector<std::unique_ptr<ScopedTestEnv>> scoped_vars;
          scoped_vars.reserve(environment.vars.size());
          for (const auto& [var, val] : environment.vars) {
            scoped_vars.push_back(std::make_unique<ScopedTestEnv>(
                var.c_str(), val.empty() ? nullptr : val.c_str()));
          }
          const auto build_start = std::chrono::steady_clock::now();
          auto built = graph->Build();
          const double build_ms = MillisecondsSince(build_start);
          if (!built.HasValue()) {
            // The other cases still run.
            ADD_FAILURE() << built.Error().Message();
            continue;
          }
          std::printf(
              "FLUX_BENCH_BUILD case=\"%s\" engine_bytes=%zu build_ms=%.0f\n",
              name.c_str(), built->engine.size(), build_ms);
          std::fflush(stdout);
          if (build_only) {
            continue;
          }
          RunAndReport(name, *built, &inputs, environment.finite_outputs,
                       layers_limit);
        }
      }
    }
  }
  EXPECT_GT(cases, 0u) << "--bench_cases=" << absl::GetFlag(FLAGS_bench_cases)
                       << " selects no case";
}

}  // namespace
