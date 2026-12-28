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

#include "litert/vendors/nvidia/compiler/wide_residual_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/clamped_relu_square.h"
#include "litert/vendors/nvidia/trtllm/wide_residual.h"
#include "litert/vendors/nvidia/trtllm/wide_residual_reference.h"

namespace litert::nvidia {
namespace {

namespace ref = wide_residual_reference;
using nvinfer1::DataType;
using nvinfer1::Dims;
using nvinfer1::DynamicPluginTensorDesc;
using nvinfer1::PluginCapabilityType;
using nvinfer1::PluginFieldCollection;
using nvinfer1::PluginFieldType;
using nvinfer1::PluginTensorDesc;
using Bytes = std::vector<uint8_t>;
using Plugin = std::unique_ptr<nvinfer1::IPluginV3>;

enum class Op { kRead, kWrite };
constexpr std::array<DataType, 3> kTypes = {DataType::kFLOAT, DataType::kHALF,
                                            DataType::kBF16};
constexpr int kBatch = 2;
constexpr int kStreams = 3;
constexpr int kDim = 3072;
// Give even the unused slots distinct bits to check their serialization.
constexpr WideResidualReadPluginParams kReadParams = {
    kStreams, kDim, 0.025f, {0.75f, -0.25f, 0.5f, -0.0f, 4, 5, 6, 7}};
constexpr WideResidualWritePluginParams kWriteParams = {
    kStreams,
    kDim,
    {0.875f, -0.5f, 0.25f, 3, 4, 5, 6, 7},
    {-0.125f, 0.625f, 1.25f, 8, 9, 10, 11, 12}};

Plugin MakePlugin(Op op) {
  return Plugin(op == Op::kRead ? CreateWideResidualReadPlugin(kReadParams)
                                : CreateWideResidualWritePlugin(kWriteParams));
}

struct ResidualIO {
  Dims streams;
  const char* second_name;
  DataType second_type;
  Dims second;
  const char* output_name;
  Dims output;
};

ResidualIO Layout(Op op, DataType type, int tokens) {
  const Dims streams{4, {kBatch, tokens, kStreams, kDim}};
  const Dims rows{3, {kBatch, tokens, kDim}};
  if (op == Op::kRead) {
    return {streams, "norm_w", DataType::kFLOAT, {1, {kDim}}, "out", rows};
  }
  return {streams, "update", type, rows, "streams_out", streams};
}

DynamicPluginTensorDesc Desc(DataType type, Dims dims) {
  return {
      {dims, type, nvinfer1::TensorFormat::kLINEAR, -1.0f}, dims, dims, dims};
}

TEST(WideResidualPluginTest, RejectsUnsupportedShapesAndNonfiniteWeights) {
  for (int streams : {0, 9}) {
    SCOPED_TRACE(streams);
    auto read = kReadParams;
    auto write = kWriteParams;
    read.streams = write.streams = streams;
    EXPECT_EQ(Plugin(CreateWideResidualReadPlugin(read)), nullptr);
    EXPECT_EQ(Plugin(CreateWideResidualWritePlugin(write)), nullptr);
  }
  for (int dim : {0, 6, 65540}) {
    SCOPED_TRACE(dim);
    auto read = kReadParams;
    auto write = kWriteParams;
    read.dim = write.dim = dim;
    EXPECT_EQ(Plugin(CreateWideResidualReadPlugin(read)), nullptr);
    EXPECT_EQ(Plugin(CreateWideResidualWritePlugin(write)), nullptr);
  }

  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto read = kReadParams;
  read.eps = nan;
  EXPECT_EQ(Plugin(CreateWideResidualReadPlugin(read)), nullptr);
  read = kReadParams;
  read.read_w[2] = nan;
  EXPECT_EQ(Plugin(CreateWideResidualReadPlugin(read)), nullptr);
  auto write = kWriteParams;
  write.ret_w[2] = nan;
  EXPECT_EQ(Plugin(CreateWideResidualWritePlugin(write)), nullptr);
  write = kWriteParams;
  write.write_w[2] = nan;
  EXPECT_EQ(Plugin(CreateWideResidualWritePlugin(write)), nullptr);
}

class WideResidualContractTest : public ::testing::TestWithParam<Op> {
 protected:
  void SetUp() override {
    EnsureWideResidualPluginsRegistered();
    auto* registry = getPluginRegistry();
    ASSERT_NE(registry, nullptr);
    const char* name = GetParam() == Op::kRead ? kWideResidualReadPluginName
                                               : kWideResidualWritePluginName;
    creator_ = static_cast<nvinfer1::IPluginCreatorV3One*>(
        registry->getCreator(name, "1", ""));
    ASSERT_NE(creator_, nullptr) << name;
    plugin_ = MakePlugin(GetParam());
    ASSERT_NE(plugin_, nullptr);
    runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin_->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    ASSERT_NE(runtime_, nullptr);
    fields_ = runtime_->getFieldsToSerialize();
    ASSERT_NE(fields_, nullptr);
    ASSERT_NE(fields_->fields, nullptr);
    ASSERT_EQ(fields_->nbFields, GetParam() == Op::kRead ? 11 : 18);
  }

  Plugin plugin_;
  nvinfer1::IPluginCreatorV3One* creator_ = nullptr;
  nvinfer1::IPluginV3OneRuntime* runtime_ = nullptr;
  const PluginFieldCollection* fields_ = nullptr;
};

TEST_P(WideResidualContractTest, CreatorRejectsMalformedFields) {
  const auto create = [&](const PluginFieldCollection* fields) {
    return Plugin(
        creator_->createPlugin("bad", fields, nvinfer1::TensorRTPhase::kBUILD));
  };
  std::vector<nvinfer1::PluginField> fields(
      fields_->fields, fields_->fields + fields_->nbFields);
  PluginFieldCollection collection{fields_->nbFields - 1, fields.data()};
  EXPECT_EQ(create(nullptr), nullptr);
  EXPECT_EQ(create(&collection), nullptr);
  ++collection.nbFields;
  fields.back().type = PluginFieldType::kFLOAT32;
  EXPECT_EQ(create(&collection), nullptr);
  fields.back().type = PluginFieldType::kINT32;
  fields.back().length = 2;
  EXPECT_EQ(create(&collection), nullptr);
}

TEST_P(WideResidualContractTest, RoundTripPreservesEveryFieldBit) {
  Plugin rebuilt(creator_->createPlugin("roundtrip", fields_,
                                        nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(rebuilt, nullptr);
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      rebuilt->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  const PluginFieldCollection* actual = runtime->getFieldsToSerialize();
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(actual->fields, nullptr);
  ASSERT_EQ(actual->nbFields, fields_->nbFields);
  const auto read = WideResidualReadPluginToFields(kReadParams);
  const auto write = WideResidualWritePluginToFields(kWriteParams);
  const bool is_read = GetParam() == Op::kRead;
  for (int i = 0; i < actual->nbFields; ++i) {
    const char* name = is_read ? kWideResidualReadPluginFieldNames[i]
                               : kWideResidualWritePluginFieldNames[i];
    SCOPED_TRACE(name);
    const int32_t bits = is_read ? read[i] : write[i];
    for (const auto* collection : {fields_, actual}) {
      const auto& field = collection->fields[i];
      EXPECT_STREQ(field.name, name);
      ASSERT_EQ(field.type, PluginFieldType::kINT32);
      ASSERT_EQ(field.length, 1);
      ASSERT_NE(field.data, nullptr);
      EXPECT_EQ(std::memcmp(field.data, &bits, sizeof(bits)), 0);
    }
  }
}

TEST_P(WideResidualContractTest, RebuiltPluginChecksTypesFormatsAndShapes) {
  Plugin rebuilt(creator_->createPlugin("roundtrip", fields_,
                                        nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(rebuilt, nullptr);
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      rebuilt->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  EXPECT_EQ(build->getNbOutputs(), 1);
  for (DataType type : kTypes) {
    SCOPED_TRACE(static_cast<int>(type));
    const ResidualIO io = Layout(GetParam(), type, 1);
    DataType inputs[] = {type, io.second_type};
    DataType output = DataType::kINT32;
    EXPECT_EQ(build->getOutputDataTypes(&output, 1, inputs, 2), 0);
    EXPECT_EQ(output, type);
    DynamicPluginTensorDesc descs[] = {Desc(type, io.streams),
                                       Desc(io.second_type, io.second),
                                       Desc(type, io.output)};
    for (int pos = 0; pos < 3; ++pos) {
      EXPECT_TRUE(build->supportsFormatCombination(pos, descs, 2, 1)) << pos;
    }
    EXPECT_EQ(build->getWorkspaceSize(descs, 2, &descs[2], 1), 0u);
    EXPECT_EQ(build->configurePlugin(descs, 2, &descs[2], 1), 0);

    inputs[1] =
        io.second_type == DataType::kFLOAT ? DataType::kHALF : DataType::kFLOAT;
    EXPECT_NE(build->getOutputDataTypes(&output, 1, inputs, 2), 0);
    descs[1].desc.type = inputs[1];
    EXPECT_FALSE(build->supportsFormatCombination(1, descs, 2, 1));
    descs[1].desc.type = io.second_type;
    inputs[0] = DataType::kINT32;
    inputs[1] = GetParam() == Op::kRead ? DataType::kFLOAT : DataType::kINT32;
    EXPECT_NE(build->getOutputDataTypes(&output, 1, inputs, 2), 0);
    descs[2].desc.type = DataType::kINT32;
    EXPECT_FALSE(build->supportsFormatCombination(2, descs, 2, 1));
    descs[2].desc.type = type;
    descs[2].desc.format = nvinfer1::TensorFormat::kCHW2;
    EXPECT_FALSE(build->supportsFormatCombination(2, descs, 2, 1));
    descs[2].desc.format = nvinfer1::TensorFormat::kLINEAR;
    Dims wrong = io.streams;
    wrong.d[3] -= 4;
    descs[0] = Desc(type, wrong);
    EXPECT_NE(build->configurePlugin(descs, 2, &descs[2], 1), 0);
  }
}

TEST_P(WideResidualContractTest, EnqueueRejectsNullArraysAndWrongDimensions) {
  constexpr DataType type = DataType::kHALF;
  const ResidualIO io = Layout(GetParam(), type, 1);
  PluginTensorDesc in[] = {Desc(type, io.streams).desc,
                           Desc(io.second_type, io.second).desc};
  const PluginTensorDesc out = Desc(type, io.output).desc;
  ASSERT_EQ(runtime_->onShapeChange(in, 2, &out, 1), 0);
  // These errors must be caught on the host, before any device access.
  float a = 0, b = 0, result = 0;
  const void* inputs[] = {&a, &b};
  void* outputs[] = {&result};
  EXPECT_NE(runtime_->enqueue(in, &out, nullptr, outputs, nullptr, nullptr), 0);
  EXPECT_NE(runtime_->enqueue(in, &out, inputs, nullptr, nullptr, nullptr), 0);
  in[0].dims.d[3] -= 4;
  EXPECT_NE(runtime_->onShapeChange(in, 2, &out, 1), 0);
  EXPECT_NE(runtime_->enqueue(in, &out, inputs, outputs, nullptr, nullptr), 0);
}

INSTANTIATE_TEST_SUITE_P(Both, WideResidualContractTest,
                         ::testing::Values(Op::kRead, Op::kWrite),
                         [](const ::testing::TestParamInfo<Op>& info) {
                           return info.param == Op::kRead ? "Read" : "Write";
                         });

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      ADD_FAILURE() << "TensorRT-RTX: " << message;
    }
  }
};

bool SameDims(Dims a, Dims b) {
  return a.nbDims == b.nbDims && std::equal(a.d, a.d + a.nbDims, b.d);
}

// Own the logger through destruction of the engine and its runtime. Drop the
// original network and plugin before deserializing the engine.
struct TestEngine {
  TestLogger logger;
  Plugin plugin;
  std::unique_ptr<nvinfer1::IBuilder> builder{
      nvinfer1::createInferBuilder(logger)};
  std::unique_ptr<nvinfer1::INetworkDefinition> network{
      builder ? builder->createNetworkV2(/*flags=*/0) : nullptr};
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;

  void Build(nvinfer1::ITensor* output, const char* name, DataType type,
             Dims dims) {
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->getType(), type);
    ASSERT_TRUE(SameDims(output->getDimensions(), dims));
    output->setName(name);
    network->markOutput(*output);
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    ASSERT_NE(config, nullptr);
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    ASSERT_NE(serialized, nullptr);
    network.reset();
    plugin.reset();
    runtime.reset(nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    engine.reset(
        runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
    ASSERT_NE(engine, nullptr);
    ASSERT_EQ(engine->getTensorDataType(name), type);
    ASSERT_TRUE(SameDims(engine->getTensorShape(name), dims));
  }
};

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ScopedDeviceBuffer() = default;
  ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
  ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
};

struct ScopedStream {
  cudaStream_t stream = nullptr;
  ScopedStream() = default;
  ScopedStream(const ScopedStream&) = delete;
  ScopedStream& operator=(const ScopedStream&) = delete;
  ~ScopedStream() {
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
};

size_t ElementBytes(DataType type) { return type == DataType::kFLOAT ? 4 : 2; }

Bytes Pack(DataType type, const std::vector<float>& values) {
  Bytes bytes(values.size() * ElementBytes(type));
  if (type == DataType::kFLOAT) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  } else {
    for (size_t i = 0; i < values.size(); ++i) {
      const uint16_t bits = type == DataType::kHALF
                                ? ref::FloatToHalfBits(values[i])
                                : ref::FloatToBf16Bits(values[i]);
      std::memcpy(&bytes[2 * i], &bits, sizeof(bits));
    }
  }
  return bytes;
}

std::vector<float> Unpack(DataType type, const Bytes& bytes) {
  std::vector<float> values(bytes.size() / ElementBytes(type));
  if (type == DataType::kFLOAT) {
    std::memcpy(values.data(), bytes.data(), bytes.size());
  } else {
    for (size_t i = 0; i < values.size(); ++i) {
      uint16_t bits;
      std::memcpy(&bits, &bytes[2 * i], sizeof(bits));
      values[i] = type == DataType::kHALF ? ref::HalfBitsToFloat(bits)
                                          : ref::Bf16BitsToFloat(bits);
    }
  }
  return values;
}

// Deterministic samples in [lo, hi).
std::vector<float> Fill(size_t count, uint32_t seed, float lo, float hi) {
  std::vector<float> values(count);
  for (float& value : values) {
    seed = seed * 1664525u + 1013904223u;
    value = lo + (hi - lo) * static_cast<float>(seed >> 8) / 16777216.0f;
  }
  return values;
}

void ExpectClose(DataType type, const Bytes& result,
                 const std::vector<double>& want) {
  const auto got = Unpack(type, result);
  const double tol = type == DataType::kFLOAT ? 1e-4 : 5e-3;
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    const double bound = tol * std::max(1.0, std::abs(want[i]));
    if (!std::isfinite(got[i]) || !std::isfinite(want[i]) ||
        std::abs(got[i] - want[i]) > bound) {
      FAIL() << "element " << i << ": got " << got[i] << ", want " << want[i]
             << ", tolerance " << bound;
    }
  }
}

struct Upload {
  void* device;
  const Bytes& bytes;
};

// Poison before restoring inputs so a shared input/output gets restored too.
void RunOnce(nvinfer1::IExecutionContext& context, cudaStream_t stream,
             std::initializer_list<Upload> inputs, void* output,
             Bytes& result) {
  ASSERT_EQ(cudaMemsetAsync(output, 0x5a, result.size(), stream), cudaSuccess);
  for (const auto& input : inputs) {
    ASSERT_EQ(
        cudaMemcpyAsync(input.device, input.bytes.data(), input.bytes.size(),
                        cudaMemcpyHostToDevice, stream),
        cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_TRUE(context.enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(result.data(), output, result.size(), cudaMemcpyDeviceToHost),
      cudaSuccess);
}

std::string TypeName(DataType type) {
  if (type == DataType::kFLOAT) return "Fp32";
  return type == DataType::kHALF ? "Fp16" : "Bf16";
}

using ResidualCase = std::tuple<Op, DataType, int>;
class WideResidualEngineTest : public ::testing::TestWithParam<ResidualCase> {};

TEST_P(WideResidualEngineTest, MatchesReferenceAndReplaysExactly) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  EnsureWideResidualPluginsRegistered();
  const auto [op, type, tokens] = GetParam();
  const ResidualIO io = Layout(op, type, tokens);
  TestEngine test;
  ASSERT_NE(test.network, nullptr);
  nvinfer1::ITensor* inputs[] = {
      test.network->addInput("streams", type, io.streams),
      test.network->addInput(io.second_name, io.second_type, io.second)};
  ASSERT_NE(inputs[0], nullptr);
  ASSERT_NE(inputs[1], nullptr);
  test.plugin = MakePlugin(op);
  ASSERT_NE(test.plugin, nullptr);
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(*test.network, inputs, 2,
                                                   *test.plugin);
  ASSERT_NE(layer, nullptr);
  ASSERT_EQ(layer->getNbOutputs(), 1);
  ASSERT_NO_FATAL_FAILURE(
      test.Build(layer->getOutput(0), io.output_name, type, io.output));

  LiteRtNvidiaWideResidualParams p{};
  p.rows = kBatch * tokens;
  p.streams = kStreams;
  p.dim = kDim;
  p.act_type = type == DataType::kFLOAT  ? ref::kFloat32
               : type == DataType::kHALF ? ref::kFloat16
                                         : ref::kBFloat16;
  const size_t count = p.rows * kDim;
  const Bytes streams = Pack(type, Fill(count * kStreams, 11, -1, 1));
  const Bytes second = op == Op::kRead
                           ? Pack(DataType::kFLOAT, Fill(kDim, 12, 0.5f, 1.5f))
                           : Pack(type, Fill(count, 13, -2, 2));
  // Decode exactly the input bytes we upload, including activation rounding.
  std::vector<double> want;
  if (op == Op::kRead) {
    p.eps = kReadParams.eps;
    std::copy_n(kReadParams.read_w.begin(), kStreams, p.w0);
    ref::Read(p, Unpack(type, streams), Unpack(io.second_type, second), want);
  } else {
    std::copy_n(kWriteParams.ret_w.begin(), kStreams, p.w0);
    std::copy_n(kWriteParams.write_w.begin(), kStreams, p.w1);
    ref::Write(p, Unpack(type, streams), Unpack(type, second), want);
  }
  // Account for FP16 saturation, but do not round the reference a second time.
  for (double& value : want) value = ref::Expected(p.act_type, value);

  Bytes plain(want.size() * ElementBytes(type));
  Bytes result(plain.size());
  ScopedDeviceBuffer a, b, out;
  ASSERT_EQ(cudaMalloc(&a.ptr, streams.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&b.ptr, second.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out.ptr, plain.size()), cudaSuccess);
  ScopedStream stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream.stream, cudaStreamNonBlocking),
            cudaSuccess);
  const std::initializer_list<Upload> uploads = {{a.ptr, streams},
                                                 {b.ptr, second}};
  const auto bind = [&](nvinfer1::IExecutionContext& ctx) {
    return ctx.setTensorAddress("streams", a.ptr) &&
           ctx.setTensorAddress(io.second_name, b.ptr) &&
           ctx.setTensorAddress(io.output_name, out.ptr);
  };
  {
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        test.engine->createExecutionContext());
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(bind(*ctx));
    ASSERT_NO_FATAL_FAILURE(
        RunOnce(*ctx, stream.stream, uploads, out.ptr, plain));
    ExpectClose(type, plain, want);
    if (op == Op::kWrite) {
      ASSERT_TRUE(ctx->setTensorAddress("streams_out", a.ptr));
      ASSERT_NO_FATAL_FAILURE(
          RunOnce(*ctx, stream.stream, uploads, a.ptr, result));
      EXPECT_EQ(result, plain) << "in-place write";
    }
  }
  {
    // TensorRT-RTX retains some internal host allocations for graph capture.
    absl::LeakCheckDisabler leak_disabler;
    std::unique_ptr<nvinfer1::IRuntimeConfig> config(
        test.engine->createRuntimeConfig());
    ASSERT_NE(config, nullptr);
    ASSERT_TRUE(config->setCudaGraphStrategy(
        nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        test.engine->createExecutionContext(config.get()));
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(bind(*ctx));
    for (const char* phase : {"plain", "capture", "replay"}) {
      SCOPED_TRACE(phase);
      ASSERT_NO_FATAL_FAILURE(
          RunOnce(*ctx, stream.stream, uploads, out.ptr, result));
      EXPECT_EQ(result, plain);
    }
  }
}

std::string ResidualCaseName(
    const ::testing::TestParamInfo<ResidualCase>& info) {
  const auto [op, type, tokens] = info.param;
  return (op == Op::kRead ? "Read" : "Write") + TypeName(type) + "T" +
         std::to_string(tokens);
}

INSTANTIATE_TEST_SUITE_P(
    All, WideResidualEngineTest,
    ::testing::Combine(::testing::Values(Op::kRead, Op::kWrite),
                       ::testing::ValuesIn(kTypes), ::testing::Values(1, 128)),
    ResidualCaseName);

using ActivationCase = std::tuple<DataType, int, bool>;
class ClampedReluSquareTest : public ::testing::TestWithParam<ActivationCase> {
};

TEST_P(ClampedReluSquareTest, NativeLayersMatchReference) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  const auto [type, limit, scaled_tanh] = GetParam();
  const char* form = limit == 0 ? "plain squared ReLU"
                                : (scaled_tanh ? "kSCALED_TANH" : "decomposed");
  RecordProperty("tanh_form", form);
  SCOPED_TRACE(::testing::Message() << form << ", limit=" << limit);
  // The decomposed form borrows weights from the plan until build completes.
  const auto plan = clamped_relu_square::MakePlan(
      limit, /*half_tensor=*/type == DataType::kHALF, scaled_tanh);
  TestEngine test;
  ASSERT_NE(test.network, nullptr);
  const Dims dims{2, {2, 64}};
  auto* x = test.network->addInput("x", type, dims);
  ASSERT_NE(x, nullptr);
  auto* output = clamped_relu_square::AddLayers(*test.network, *x, plan);
  ASSERT_NO_FATAL_FAILURE(test.Build(output, "out", type, dims));

  std::vector<float> values = Fill(2 * 64, 14, -40, 40);
  constexpr float kEdges[] = {-1e30f, -320.1f, -1,  -0.0f,  0,   1e-30f, 1,
                              15.9f,  16,      100, 319.9f, 320, 320.1f, 1e4f};
  std::copy(std::begin(kEdges), std::end(kEdges), values.begin());
  const Bytes input = Pack(type, values);
  std::vector<double> want;
  for (float value : Unpack(type, input)) {
    double y = clamped_relu_square::Reference(value, limit);
    want.push_back(plan.saturate ? std::min(y, 65500.0) : y);
  }

  ScopedDeviceBuffer a, out;
  ASSERT_EQ(cudaMalloc(&a.ptr, input.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out.ptr, input.size()), cudaSuccess);
  ScopedStream stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream.stream, cudaStreamNonBlocking),
            cudaSuccess);
  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      test.engine->createExecutionContext());
  ASSERT_NE(ctx, nullptr);
  ASSERT_TRUE(ctx->setTensorAddress("x", a.ptr));
  ASSERT_TRUE(ctx->setTensorAddress("out", out.ptr));
  Bytes result(input.size());
  ASSERT_NO_FATAL_FAILURE(
      RunOnce(*ctx, stream.stream, {{a.ptr, input}}, out.ptr, result));
  ExpectClose(type, result, want);
}

std::string ActivationCaseName(
    const ::testing::TestParamInfo<ActivationCase>& info) {
  const auto [type, limit, scaled_tanh] = info.param;
  return TypeName(type) + "Limit" + std::to_string(limit) +
         (scaled_tanh ? "ScaledTanh" : "Decomposed");
}

INSTANTIATE_TEST_SUITE_P(All, ClampedReluSquareTest,
                         ::testing::Combine(::testing::ValuesIn(kTypes),
                                            ::testing::Values(16, 0),
                                            ::testing::Bool()),
                         ActivationCaseName);

}  // namespace
}  // namespace litert::nvidia
