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

// A bench of one block of a single-stream diffusion transformer under the
// diffusion partition policy: the block is built with the plugin's graph
// builder as the other GPU tests build their graphs, run on the device, and
// timed as a whole and layer by layer. It is the unit by which candidate
// lowerings of the transformer are compared: a case is one size of the
// block, one form of its weights and one set of environment variables.
//
// For each case it prints
//   FLUX_BENCH_BUILD case="..." engine_bytes= build_ms=
//   FLUX_BENCH case="..." median_ms= min_ms= max_ms= engine_bytes=
//       aux_streams= non_finite=
//   FLUX_BENCH_LAYER case="..." ms= name="..."      (every layer, slowest
//                                                    first, of one more run
//                                                    under a profiler)
//   FLUX_ENGINE_INFO case="..." / the engine inspector's JSON /
//   FLUX_ENGINE_INFO_END
// and asserts only that the outputs are finite (not under 16-bit activations,
// whose range the values of a block exceed: there only the time counts).
//
// Run on a GPU host with the TensorRT-RTX library on the path:
//   LD_LIBRARY_PATH=<sdk>/lib diffusion_block_bench_gpu_test \
//       [--bench_cases=<substring of the case names to run>]
// --bench_build_only builds the plan of each case and stops, which needs no
// GPU.

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/flux_lowering_test_graphs.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"

ABSL_FLAG(std::string, bench_cases, "",
          "A case runs when its name contains this string; empty runs every "
          "case. A name is \"<size>x<blocks> <weights> <set>\", for example "
          "\"t80+i4096x1 fp8_static_qdq base\".");
ABSL_FLAG(bool, bench_build_only, false,
          "Build the plan of each selected case and stop: needs no GPU.");
ABSL_FLAG(int32_t, bench_warmup_runs, 5,
          "Executions of a case before the timed ones.");
ABSL_FLAG(int32_t, bench_timed_runs, 30, "Timed executions of a case.");

namespace {

using ::litert::nvidia::TensorRtBuildResult;
using ::litert::nvidia::TensorRtLogger;
using ::litert::nvidia::flux_test::BlockWeightKind;
using ::litert::nvidia::flux_test::BlockWeightKindName;
using ::litert::nvidia::flux_test::kActivations;
using ::litert::nvidia::flux_test::kFp8DynamicInputs;
using ::litert::nvidia::flux_test::kFp8QdqShared;
using ::litert::nvidia::flux_test::kGemmShift;
using ::litert::nvidia::flux_test::kInt8Products;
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
};

// One environment variable set for the build of a case, next to the
// diffusion policy.
struct BenchEnvironment {
  const char* name;
  // Null: nothing is set.
  const char* variable;
  const char* value;
  // When set, the environment runs only for this weight kind.
  std::optional<BlockWeightKind> only_for_kind;
  // Whether the outputs have to be finite.
  bool finite_outputs;
};

constexpr BenchEnvironment kBenchEnvironments[] = {
    // The plan as it is built today.
    {"base", nullptr, nullptr, std::nullopt, true},
    // No auxiliary streams: their effect on the time, and on what the
    // profiler attributes to each layer.
    {"aux0", kMaxAuxStreams, "0", std::nullopt, true},
    // Every activation in 16 bits: the ceiling of what typed values between
    // the products can win. The values of a real model overflow it.
    {"half", kActivations, "1", std::nullopt, false},
    // The cost of the power-of-two scales around the 16-bit products.
    {"shift0", kGemmShift, "0", std::nullopt, true},
    // Candidates: the products that share one Q/DQ pair fused, with one
    // quantize for the pair and with one per product.
    {"qdq_shared1", kFp8QdqShared, "1", BlockWeightKind::kFp8StaticQdq, true},
    {"qdq_shared2", kFp8QdqShared, "2", BlockWeightKind::kFp8StaticQdq, true},
    // Dynamic E4M3FN activation quantization on direct per-row FP8 products
    // is default 1 (base); fp8_dyn0 rolls back and fp8_dyn2 uses one quantize
    // per product.
    {"fp8_dyn0", kFp8DynamicInputs, "0", BlockWeightKind::kFp8PerRow, true},
    {"fp8_dyn2", kFp8DynamicInputs, "2", BlockWeightKind::kFp8PerRow, true},
    // Candidate W5-int8: per-token dynamic INT8 x per-row INT8 products, on
    // every eligible FC (1) or shared-input FCs only (2), for all weight kinds.
    {"int8", kInt8Products, "1", std::nullopt, true},
    {"int8_shared", kInt8Products, "2", std::nullopt, true},
};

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

double MillisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

// Runs the plan of `built` on the device over `inputs` (in the order of its
// input names) and prints the lines of the case.
void RunAndReport(const std::string& name, const TensorRtBuildResult& built,
                  const std::vector<std::vector<float>>& inputs,
                  const std::vector<size_t>& output_elements,
                  bool finite_outputs) {
  ASSERT_EQ(built.input_names.size(), inputs.size());
  ASSERT_EQ(built.output_names.size(), output_elements.size());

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

  std::vector<DeviceBuffer> device_inputs(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const char* input_name = built.input_names[i].c_str();
    ASSERT_EQ(engine->getTensorDataType(input_name), nvinfer1::DataType::kFLOAT)
        << "input " << input_name;
    ASSERT_EQ(TensorVolume(engine->getTensorShape(input_name)),
              inputs[i].size())
        << "input " << input_name;
    const size_t bytes = inputs[i].size() * sizeof(float);
    ASSERT_EQ(device_inputs[i].Allocate(bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_inputs[i].data(), inputs[i].data(), bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(input_name, device_inputs[i].data()));
  }
  std::vector<DeviceBuffer> device_outputs(output_elements.size());
  for (size_t i = 0; i < output_elements.size(); ++i) {
    const char* output_name = built.output_names[i].c_str();
    ASSERT_EQ(engine->getTensorDataType(output_name),
              nvinfer1::DataType::kFLOAT)
        << "output " << output_name;
    ASSERT_EQ(TensorVolume(engine->getTensorShape(output_name)),
              output_elements[i])
        << "output " << output_name;
    ASSERT_EQ(device_outputs[i].Allocate(output_elements[i] * sizeof(float)),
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
  for (size_t i = 0; i < output_elements.size(); ++i) {
    std::vector<float> values(output_elements[i]);
    ASSERT_EQ(cudaMemcpy(values.data(), device_outputs[i].data(),
                         values.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (const float value : values) {
      if (!std::isfinite(value)) {
        ++non_finite;
      }
    }
  }
  std::printf(
      "FLUX_BENCH case=\"%s\" median_ms=%.3f min_ms=%.3f max_ms=%.3f "
      "engine_bytes=%zu aux_streams=%d non_finite=%zu\n",
      name.c_str(), median_ms, times_ms.front(), times_ms.back(),
      built.engine.size(), engine->getNbAuxStreams(), non_finite);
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
  for (const auto& [layer_name, ms] : layer_times.SlowestFirst()) {
    std::printf("FLUX_BENCH_LAYER case=\"%s\" ms=%.4f name=\"%s\"\n",
                name.c_str(), ms, layer_name.c_str());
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
  // The variables of the sets start unset, whatever the caller's
  // environment holds; any other variable of the caller reaches every case.
  ScopedTestEnv no_aux_streams(kMaxAuxStreams, nullptr);
  ScopedTestEnv no_activations(kActivations, nullptr);
  ScopedTestEnv no_shift(kGemmShift, nullptr);
  ScopedTestEnv no_shared_qdq(kFp8QdqShared, nullptr);
  ScopedTestEnv no_fp8_dyn(kFp8DynamicInputs, nullptr);
  ScopedTestEnv no_int8_products(kInt8Products, nullptr);
  const bool build_only = absl::GetFlag(FLAGS_bench_build_only);

  size_t cases = 0;
  for (const BlockWeightKind kind : kBenchWeightKinds) {
    // The weights of a kind are generated when its first case runs.
    std::unique_ptr<SingleStreamBlockWeights> weights;
    for (const BenchSize& size : kBenchSizes) {
      for (int32_t blocks = 1; blocks <= kMaxBlocks; ++blocks) {
        std::unique_ptr<SingleStreamBlockGraph> graph;
        std::vector<std::vector<float>> inputs;
        for (const BenchEnvironment& environment : kBenchEnvironments) {
          if (environment.only_for_kind.has_value() &&
              kind != *environment.only_for_kind) {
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
          std::optional<ScopedTestEnv> variable;
          if (environment.variable != nullptr) {
            variable.emplace(environment.variable, environment.value);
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
          RunAndReport(name, *built, inputs, graph->OutputElements(),
                       environment.finite_outputs);
        }
      }
    }
  }
  EXPECT_GT(cases, 0u) << "--bench_cases=" << absl::GetFlag(FLAGS_bench_cases)
                       << " selects no case";
}

}  // namespace
