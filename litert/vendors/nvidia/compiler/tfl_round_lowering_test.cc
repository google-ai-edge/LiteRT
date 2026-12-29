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

// The lowering of TFLite's ROUND (round half to even) to
// nvinfer1::UnaryOperation::kROUND: what the builder and the partition policy
// take of it (host cases, which make no TensorRT call), and its values in an
// engine (GPU cases).
//
// Built twice. tfl_round_lowering_test links the TensorRT-RTX loader and has
// every case; like any binary that links it, it starts only where
// libtensorrt_rtx.so is: the plugins of the builder register themselves with
// TensorRT's registry in static initializers. tfl_round_lowering_host_test
// defines LITERT_NVIDIA_TEST_WITHOUT_TENSORRT: this file then provides
// TensorRT's entry points itself, a registry that takes those registrations
// and nothing else and the version of the headers (the plugin checks the
// runtime's version when it is created), and has the host cases only.

#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

#ifndef LITERT_NVIDIA_TEST_WITHOUT_TENSORRT
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#endif  // LITERT_NVIDIA_TEST_WITHOUT_TENSORRT

#ifdef LITERT_NVIDIA_TEST_WITHOUT_TENSORRT

namespace {

// Takes the registrations of REGISTER_TENSORRT_PLUGIN and keeps none.
class NoOpPluginRegistry final : public nvinfer1::IPluginRegistry {
 public:
  void setErrorRecorder(nvinfer1::IErrorRecorder* const) noexcept override {}
  nvinfer1::IErrorRecorder* getErrorRecorder() const noexcept override {
    return nullptr;
  }
  bool isParentSearchEnabled() const override { return false; }
  void setParentSearchEnabled(bool const) override {}
  PluginLibraryHandle loadLibrary(
      nvinfer1::AsciiChar const*) noexcept override {
    return nullptr;
  }
  void deregisterLibrary(PluginLibraryHandle) noexcept override {}
  bool registerCreator(nvinfer1::IPluginCreatorInterface&,
                       nvinfer1::AsciiChar const* const) noexcept override {
    return true;
  }
  nvinfer1::IPluginCreatorInterface* const* getAllCreators(
      int32_t* const numCreators) const noexcept override {
    if (numCreators != nullptr) *numCreators = 0;
    return nullptr;
  }
  nvinfer1::IPluginCreatorInterface* getCreator(
      nvinfer1::AsciiChar const* const, nvinfer1::AsciiChar const* const,
      nvinfer1::AsciiChar const* const) noexcept override {
    return nullptr;
  }
  bool deregisterCreator(
      nvinfer1::IPluginCreatorInterface const&) noexcept override {
    return false;
  }
  nvinfer1::IPluginResource* acquirePluginResource(
      nvinfer1::AsciiChar const*,
      nvinfer1::IPluginResource*) noexcept override {
    return nullptr;
  }
  int32_t releasePluginResource(nvinfer1::AsciiChar const*) noexcept override {
    return 0;
  }
  nvinfer1::IPluginCreatorInterface* const* getAllCreatorsRecursive(
      int32_t* const numCreators) noexcept override {
    if (numCreators != nullptr) *numCreators = 0;
    return nullptr;
  }
};

// A host case that reaches TensorRT fails here, by name.
[[noreturn]] void TensorRtReached(const char* entry_point) {
  std::fprintf(stderr,
               "tfl_round_lowering_host_test: %s called, and this target "
               "links no TensorRT-RTX\n",
               entry_point);
  std::abort();
}

}  // namespace

// The entry points tensorrt_rtx/stub/nvinfer_rtx.cc forwards to
// libtensorrt_rtx.so, which this target does not link.
extern "C" {

TENSORRTAPI nvinfer1::IPluginRegistry* getPluginRegistry() noexcept {
  static auto* const registry = new NoOpPluginRegistry();
  return registry;
}

TENSORRTAPI void* getPrivateApi_INTERNAL(uint64_t, int32_t) noexcept {
  TensorRtReached("getPrivateApi_INTERNAL");
}

TENSORRTAPI void* createInferBuilder_INTERNAL(void*, int32_t) noexcept {
  TensorRtReached("createInferBuilder_INTERNAL");
}

TENSORRTAPI nvinfer1::IPluginRegistry* getBuilderPluginRegistry(
    nvinfer1::EngineCapability) noexcept {
  TensorRtReached("getBuilderPluginRegistry");
}

TENSORRTAPI bool setInternalLibraryPath(nvinfer1::AsciiChar const*) noexcept {
  TensorRtReached("setInternalLibraryPath");
}

TENSORRTAPI void* createInferRuntime_INTERNAL(void*, int32_t) noexcept {
  TensorRtReached("createInferRuntime_INTERNAL");
}

TENSORRTAPI void* createInferRefitter_INTERNAL(void*, void*, int32_t) noexcept {
  TensorRtReached("createInferRefitter_INTERNAL");
}

TENSORRTAPI nvinfer1::ILogger* getLogger() noexcept {
  TensorRtReached("getLogger");
}

// The version queries answer with the version of the headers: the plugin
// refuses a runtime of another version when it is created, and no host case
// depends on the number.
TENSORRTAPI int32_t getInferLibMajorVersion() noexcept {
  return NV_TENSORRT_MAJOR;
}

TENSORRTAPI int32_t getInferLibMinorVersion() noexcept {
  return NV_TENSORRT_MINOR;
}

TENSORRTAPI int32_t getInferLibPatchVersion() noexcept {
  return NV_TENSORRT_PATCH;
}

TENSORRTAPI int32_t getInferLibBuildVersion() noexcept {
  return NV_TENSORRT_BUILD;
}

TENSORRTAPI int32_t getInferLibVersion() noexcept {
  return NV_TENSORRT_VERSION;
}

}  // extern "C"

#endif  // LITERT_NVIDIA_TEST_WITHOUT_TENSORRT

namespace {

constexpr char kPolicyVariable[] = "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY";
constexpr char kDisableOpsVariable[] = "LITERT_NVIDIA_TENSORRT_DISABLE_OPS";

// Sets (or with nullptr, unsets) a variable for a scope.
class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name_)) {
      had_previous_ = true;
      previous_ = prev;
    }
    if (value != nullptr) {
      setenv(name_, value, 1);
    } else {
      unsetenv(name_);
    }
  }
  ~ScopedTestEnv() {
    if (had_previous_) {
      setenv(name_, previous_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  const char* name_;
  bool had_previous_ = false;
  std::string previous_;
};

// A chain of unary ops of `codes` over tensors of `type` and `dims`, from the
// subgraph's input to its output.
LiteRtSubgraphT& AddUnaryChain(LiteRtModelT& model,
                               const std::vector<LiteRtOpCode>& codes,
                               LiteRtElementType type,
                               const std::vector<int32_t>& dims) {
  auto& graph = model.EmplaceSubgraph();
  auto* value = &graph.EmplaceTensor();
  value->SetType(MakeRankedTensorType(type, dims));
  graph.Inputs().push_back(value);
  for (const LiteRtOpCode code : codes) {
    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(type, dims));
    auto& op = graph.EmplaceOp();
    op.SetOpCode(code);
    // ROUND has no builtin options.
    tflite::BuiltinOptionsUnion options;
    if (code == kLiteRtOpCodeTflExp) options.Set(tflite::ExpOptionsT{});
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(value, op);
    litert::internal::AttachOutput(&output, op);
    value = &output;
  }
  graph.Outputs().push_back(value);
  return graph;
}

bool BuilderTakesTheOnlyOp(LiteRtSubgraphT& subgraph) {
  litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
  EXPECT_EQ(graph.Ops().size(), 1u);
  return litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]);
}

#ifndef LITERT_NVIDIA_TEST_WITHOUT_TENSORRT
constexpr char kActivationsVariable[] =
    "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS";

bool HasCudaDevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

// The low 16 bits of an FP32 value that BF16 holds exactly are zero.
bool IsExactInBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0xffffu) == 0;
}
#endif  // LITERT_NVIDIA_TEST_WITHOUT_TENSORRT

class TflRoundLoweringTest : public testing::Test {
 protected:
  void SetUp() override {
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtCompilerPluginQueryInterface(
                  kLiteRtCompilerPluginInterfaceBasic,
                  {LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_PATCH},
                  &raw_interface),
              kLiteRtStatusOk);
    api_ = static_cast<const LiteRtCompilerPluginInterface_V1*>(raw_interface);
    ASSERT_NE(api_, nullptr);
    ASSERT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin_,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
  }

  void TearDown() override {
    if (plugin_ != nullptr) api_->destroy_compiler_plugin(plugin_);
  }

  // The ops a partition of `graph` selects under `policy` (nullptr: unset)
  // with LITERT_NVIDIA_TENSORRT_DISABLE_OPS at `disabled_ops` (nullptr:
  // unset), each with its partition index.
  std::vector<LiteRtOpWithPartitionIndex> Partition(
      LiteRtSubgraphT& graph, const char* policy,
      const char* disabled_ops = nullptr) {
    ScopedTestEnv policy_env(kPolicyVariable, policy);
    ScopedTestEnv disabled_env(kDisableOpsVariable, disabled_ops);
    LiteRtOpListT selected;
    EXPECT_EQ(api_->compiler_plugin_partition(plugin_, /*soc_model=*/nullptr,
                                              &graph, &selected),
              kLiteRtStatusOk);
    return selected.Values();
  }

#ifndef LITERT_NVIDIA_TEST_WITHOUT_TENSORRT
  // Builds an engine of one ROUND over `inputs` with the activations of
  // `activations` (nullptr: the default), runs it, and compares each value
  // with std::nearbyint in the default rounding mode, which rounds half to
  // even as TFLite's ROUND does.
  void ExpectEngineRoundsHalfToEven(const char* activations,
                                    const std::vector<float>& inputs) {
    ASSERT_EQ(std::fegetround(), FE_TONEAREST);
    const int32_t count = static_cast<int32_t>(inputs.size());
    LiteRtModelT model;
    auto& subgraph = AddUnaryChain(model, {kLiteRtOpCodeTflRound},
                                   kLiteRtElementTypeFloat32, {1, count});
    litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]));

    ScopedTestEnv activations_env(kActivationsVariable, activations);
    auto built = litert::nvidia::BuildTensorRtEngine(graph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), 1u);
    ASSERT_EQ(built->output_names.size(), 1u);

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    // The engine's bindings stay FP32 whatever its activations are.
    ASSERT_EQ(engine->getTensorDataType(built->input_names[0].c_str()),
              nvinfer1::DataType::kFLOAT);
    ASSERT_EQ(engine->getTensorDataType(built->output_names[0].c_str()),
              nvinfer1::DataType::kFLOAT);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    const size_t bytes = inputs.size() * sizeof(float);
    // A value no ROUND returns, so that an output left unwritten fails.
    std::vector<float> outputs(inputs.size(), 0.25f);
    void* d_in = nullptr;
    void* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_in, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in, inputs.data(), bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_out, outputs.data(), bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_in));
    ASSERT_TRUE(
        context->setTensorAddress(built->output_names[0].c_str(), d_out));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(outputs.data(), d_out, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(d_in), cudaSuccess);
    EXPECT_EQ(cudaFree(d_out), cudaSuccess);

    // The sign of a zero is reported and not compared: TFLite's reference
    // kernel returns +0.0 for the inputs in [-0.5, -0.0), IEEE rint -0.0.
    int zeros = 0;
    int zero_sign_differences = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const float expected = std::nearbyint(inputs[i]);
      const float got = outputs[i];
      if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(got))
            << "input " << i << " (" << inputs[i] << "): " << got;
        continue;
      }
      EXPECT_EQ(got, expected) << "input " << i << " (" << inputs[i] << ")";
      if (expected == 0.0f && got == 0.0f) {
        ++zeros;
        const bool differs = std::signbit(got) != std::signbit(expected);
        zero_sign_differences += differs ? 1 : 0;
        std::printf(
            "[TFL_ROUND] activations=%s input=%.9g zero_sign_engine=%c "
            "zero_sign_nearbyint=%c\n",
            activations != nullptr ? activations : "default",
            static_cast<double>(inputs[i]), std::signbit(got) ? '-' : '+',
            std::signbit(expected) ? '-' : '+');
      }
    }
    std::printf(
        "[TFL_ROUND] activations=%s values=%zu zeros=%d "
        "zero_sign_differences=%d\n",
        activations != nullptr ? activations : "default", inputs.size(), zeros,
        zero_sign_differences);
  }
#endif  // LITERT_NVIDIA_TEST_WITHOUT_TENSORRT

  const LiteRtCompilerPluginInterface_V1* api_ = nullptr;
  LiteRtCompilerPlugin plugin_ = nullptr;

 private:
  // Host cases make no TensorRT call: without an AOT cache directory the
  // plugin names no configuration. The partition variables start unset.
  ScopedTestEnv no_aot_cache_{"LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR", nullptr};
  ScopedTestEnv no_policy_{kPolicyVariable, nullptr};
  ScopedTestEnv no_disabled_ops_{kDisableOpsVariable, nullptr};
  ScopedTestEnv no_enabled_ops_{"LITERT_NVIDIA_TENSORRT_ENABLE_OPS", nullptr};
};

TEST_F(TflRoundLoweringTest, BuilderSupportsFloatRound) {
  LiteRtModelT float_model;
  EXPECT_TRUE(BuilderTakesTheOnlyOp(
      AddUnaryChain(float_model, {kLiteRtOpCodeTflRound},
                    kLiteRtElementTypeFloat32, {128, 128})));
  LiteRtModelT int_model;
  EXPECT_FALSE(BuilderTakesTheOnlyOp(
      AddUnaryChain(int_model, {kLiteRtOpCodeTflRound}, kLiteRtElementTypeInt32,
                    {128, 128})));
  LiteRtModelT dynamic_model;
  EXPECT_FALSE(BuilderTakesTheOnlyOp(
      AddUnaryChain(dynamic_model, {kLiteRtOpCodeTflRound},
                    kLiteRtElementTypeFloat32, {-1, 128})));
}

// Eight ROUND ops over a 64 KiB tensor are one island by size: the default
// policy and the list it shares its ops with take them, the narrower lists and
// LITERT_NVIDIA_TENSORRT_DISABLE_OPS leave them on the CPU.
TEST_F(TflRoundLoweringTest, DefaultPolicySelectsRoundInOnePartition) {
  LiteRtModelT model;
  auto& graph =
      AddUnaryChain(model, std::vector<LiteRtOpCode>(8, kLiteRtOpCodeTflRound),
                    kLiteRtElementTypeFloat32, {128, 128});
  for (const char* policy : {static_cast<const char*>(nullptr), "qwen3_5"}) {
    const auto selected = Partition(graph, policy);
    EXPECT_EQ(selected.size(), 8u) << (policy != nullptr ? policy : "default");
    std::set<LiteRtParamIndex> partitions;
    for (const auto& entry : selected) partitions.insert(entry.second);
    EXPECT_EQ(partitions.size(), 1u)
        << (policy != nullptr ? policy : "default");
  }
  EXPECT_EQ(Partition(graph, "gemma4").size(), 0u);
  EXPECT_EQ(Partition(graph, "safe").size(), 0u);
  EXPECT_EQ(Partition(graph, /*policy=*/nullptr, "round").size(), 0u);
  // Another op's name in the list leaves ROUND in the engine.
  EXPECT_EQ(Partition(graph, /*policy=*/nullptr, "exp").size(), 8u);
}

// A ROUND between EXPs keeps them in one island of eight ops. On the CPU it
// would split them into islands of three and four, both under the size an
// island is kept at, and none of the eight would be selected.
TEST_F(TflRoundLoweringTest, RoundDoesNotSplitAnIsland) {
  LiteRtModelT model;
  std::vector<LiteRtOpCode> codes(8, kLiteRtOpCodeTflExp);
  codes[3] = kLiteRtOpCodeTflRound;
  auto& graph =
      AddUnaryChain(model, codes, kLiteRtElementTypeFloat32, {128, 128});
  const auto selected = Partition(graph, /*policy=*/nullptr);
  ASSERT_EQ(selected.size(), 8u);
  std::set<LiteRtParamIndex> partitions;
  std::set<LiteRtOp> ops;
  for (const auto& entry : selected) {
    ops.insert(entry.first);
    partitions.insert(entry.second);
  }
  EXPECT_EQ(ops.size(), 8u);
  EXPECT_EQ(partitions.size(), 1u);
  // The same graph with ROUND left out of the engine selects nothing.
  EXPECT_EQ(Partition(graph, /*policy=*/nullptr, "round").size(), 0u);
}

#ifndef LITERT_NVIDIA_TEST_WITHOUT_TENSORRT

TEST_F(TflRoundLoweringTest, RoundsHalfToEvenFp32) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = std::numeric_limits<float>::denorm_min();
  // Ties, the neighbours of a tie, zeros, values under any tie, the last
  // values with a fraction (2^23 - 0.5) and the first without, and the values
  // no rounding changes.
  const std::vector<float> inputs = {
      0.5f,     -0.5f,      1.5f,        -1.5f,       2.5f,       -2.5f,
      3.5f,     -3.5f,      0.49999997f, 0.50000006f, 0.0f,       -0.0f,
      1e-30f,   -1e-30f,    8388607.5f,  -8388607.5f, 8388608.0f, 16777216.0f,
      1e20f,    -1e20f,     inf,         -inf,        nan,        FLT_MAX,
      -FLT_MAX, tiny,       -tiny,       0.75f,       -0.75f,     1.25f,
      -1.25f,   2.4999998f, 2.5000002f,  1023.5f,     -1024.5f};
  ExpectEngineRoundsHalfToEven("0", inputs);
}

TEST_F(TflRoundLoweringTest, RoundsHalfToEvenBf16) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  // The op rounds the BF16 value it is given: every input is one BF16 holds
  // exactly, so that the cast into the engine's activations changes none.
  const std::vector<float> inputs = {
      0.5f,   -0.5f,   1.5f,      -1.5f,       2.5f,        -2.5f,
      3.5f,   -3.5f,   0.0f,      -0.0f,       0.25f,       -0.25f,
      0.75f,  -0.75f,  1.25f,     -1.25f,      4.5f,        -4.5f,
      5.5f,   -5.5f,   126.5f,    -126.5f,     127.5f,      -127.5f,
      100.0f, -100.0f, 0x1p-100f, -0x1p-100f,  0x1.8p40f,   -0x1.8p40f,
      inf,    -inf,    nan,       0x1.fep127f, -0x1.fep127f};
  for (const float value : inputs) {
    if (!std::isnan(value)) {
      ASSERT_TRUE(IsExactInBf16(value)) << value;
    }
  }
  ExpectEngineRoundsHalfToEven(/*activations=*/nullptr, inputs);
}

#endif  // LITERT_NVIDIA_TEST_WITHOUT_TENSORRT

}  // namespace
