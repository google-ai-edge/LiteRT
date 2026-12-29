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

#include "litert/vendors/nvidia/compiler/gdp3_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/gdp3_block.h"
#include "litert/vendors/nvidia/trtllm/gdp3_reference.h"

namespace litert::nvidia {
namespace {

namespace ref = gdp3_reference;
using nvinfer1::DataType;
using nvinfer1::PluginCapabilityType;
using nvinfer1::PluginFieldType;
using nvinfer1::PluginTensorDesc;
using Plugin = std::unique_ptr<nvinfer1::IPluginV3>;
using Bytes = std::vector<uint8_t>;

constexpr int kBatch = 2;
constexpr int kHeads = 24;
constexpr int kKeyDim = 128;
constexpr int kValueDim = 64;
constexpr int kUpdates = 3;
constexpr int kWidth = kHeads * (kKeyDim + kUpdates * (kKeyDim + kValueDim));
constexpr int kValues = kHeads * kValueDim;
constexpr int kState = 7;
constexpr std::array<const char*, 9> kInputNames = {
    "conv_out", "alpha",  "beta",  "z_gate",   "a_neg_exp",
    "dt_bias",  "o_norm", "state", "valid_len"};

Gdp3PluginParams Params(int tokens) {
  return {kHeads,
          kKeyDim,
          kValueDim,
          kUpdates,
          /*l2_eps=*/2e-6f,
          /*rms_eps=*/3e-5f,
          /*decay_min=*/-0.5f,
          /*has_valid_len=*/tokens == 128};
}

PluginTensorDesc Desc(DataType type, nvinfer1::Dims dims) {
  return {dims, type, nvinfer1::TensorFormat::kLINEAR, /*scale=*/-1.0f};
}

std::vector<PluginTensorDesc> InputDescs(DataType type, int tokens) {
  std::vector<PluginTensorDesc> inputs = {
      Desc(type, {3, {kBatch, tokens, kWidth}}),
      Desc(type, {3, {kBatch, tokens, kHeads}}),
      Desc(type, {3, {kBatch, tokens, kUpdates * kHeads}}),
      Desc(type, {3, {kBatch, tokens, kValues}}),
      Desc(DataType::kFLOAT, {1, {kHeads}}),
      Desc(DataType::kFLOAT, {1, {kHeads}}),
      Desc(DataType::kFLOAT, {1, {kValues}}),
      Desc(DataType::kFLOAT, {4, {kBatch, kHeads, kValueDim, kKeyDim}})};
  if (tokens == 128) inputs.push_back(Desc(DataType::kINT32, {1, {1}}));
  return inputs;
}

nvinfer1::IPluginCreatorV3One* Creator() {
  EnsureGdp3PluginRegistered();
  auto* registry = getPluginRegistry();
  if (registry == nullptr) return nullptr;
  return static_cast<nvinfer1::IPluginCreatorV3One*>(
      registry->getCreator("LiteRtNvidiaGdp3Block", "1", ""));
}

TEST(Gdp3PluginTest, RejectsUnsupportedParameters) {
  auto make = [](const Gdp3PluginParams& params) {
    return Plugin(CreateGdp3BlockPlugin(params));
  };
  EXPECT_EQ(make({24, 96, 64, 3}), nullptr);
  EXPECT_EQ(make({24, 128, 48, 3}), nullptr);
  EXPECT_EQ(make({24, 128, 64, 0}), nullptr);
  EXPECT_EQ(make({24, 128, 64, 9}), nullptr);
  EXPECT_EQ(make({0, 128, 64, 3}), nullptr);
  for (float eps : {-1.0f, std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(eps);
    auto params = Params(1);
    params.l2_eps = eps;
    EXPECT_EQ(make(params), nullptr);
    params = Params(1);
    params.rms_eps = eps;
    EXPECT_EQ(make(params), nullptr);
  }
}

TEST(Gdp3PluginTest, RegisteredCreatorRejectsMalformedFields) {
  auto* creator = Creator();
  ASSERT_NE(creator, nullptr);
  EXPECT_STREQ(creator->getPluginName(), kGdp3PluginName);
  EXPECT_STREQ(creator->getPluginVersion(), "1");
  EXPECT_STREQ(creator->getPluginNamespace(), "");
  const auto create = [&](const nvinfer1::PluginFieldCollection* fields) {
    return Plugin(
        creator->createPlugin("gdp3", fields, nvinfer1::TensorRTPhase::kBUILD));
  };
  const auto values = Gdp3PluginToFields(Params(128));
  std::array<nvinfer1::PluginField, kGdp3PluginFieldNames.size()> fields;
  for (size_t i = 0; i < fields.size(); ++i) {
    fields[i] = {kGdp3PluginFieldNames[i], &values[i], PluginFieldType::kINT32,
                 1};
  }
  nvinfer1::PluginFieldCollection collection{
      static_cast<int32_t>(fields.size()), fields.data()};
  ASSERT_NE(create(&collection), nullptr);
  EXPECT_EQ(create(nullptr), nullptr);
  --collection.nbFields;
  EXPECT_EQ(create(&collection), nullptr);
  ++collection.nbFields;
  fields[0].type = PluginFieldType::kFLOAT32;
  EXPECT_EQ(create(&collection), nullptr);
  fields[0].type = PluginFieldType::kINT32;
  fields[0].length = 2;
  EXPECT_EQ(create(&collection), nullptr);
}

void CheckBuildContract(nvinfer1::IPluginV3OneBuild& build, DataType type,
                        int tokens) {
  SCOPED_TRACE(static_cast<int>(type));
  auto inputs = InputDescs(type, tokens);
  const int n = static_cast<int>(inputs.size());
  std::array<DataType, 9> in_types{};
  std::array<nvinfer1::DynamicPluginTensorDesc, 11> io{};
  for (int i = 0; i < n; ++i) {
    in_types[i] = inputs[i].type;
    const auto& dims = inputs[i].dims;
    io[i] = {inputs[i], dims, dims, dims};
  }
  io[n] = io[3];  // out has the shape and type of z_gate.
  io[n + 1] = io[kState];
  DataType out_types[2] = {DataType::kINT32, DataType::kINT32};
  EXPECT_EQ(build.getOutputDataTypes(out_types, 2, in_types.data(), n), 0);
  EXPECT_EQ(out_types[0], type);
  EXPECT_EQ(out_types[1], DataType::kFLOAT);
  for (int i = 0; i < n + 2; ++i) {
    EXPECT_TRUE(build.supportsFormatCombination(i, io.data(), n, 2)) << i;
  }
  EXPECT_EQ(build.configurePlugin(io.data(), n, &io[n], 2), 0);
  EXPECT_EQ(build.getWorkspaceSize(io.data(), n, &io[n], 2), 0u);

  in_types[1] = type == DataType::kFLOAT ? DataType::kHALF : DataType::kFLOAT;
  EXPECT_NE(build.getOutputDataTypes(out_types, 2, in_types.data(), n), 0);
  io[1].desc.type = in_types[1];
  EXPECT_FALSE(build.supportsFormatCombination(1, io.data(), n, 2));
  io[1].desc.type = type;
  --inputs[0].dims.d[2];
  const auto& wrong = inputs[0].dims;
  io[0] = {inputs[0], wrong, wrong, wrong};
  EXPECT_NE(build.configurePlugin(io.data(), n, &io[n], 2), 0);
}

TEST(Gdp3PluginTest, SerializationPreservesFieldsAndBuildContract) {
  auto* creator = Creator();
  ASSERT_NE(creator, nullptr);
  for (int tokens : {1, 128}) {
    SCOPED_TRACE(tokens);
    const auto params = Params(tokens);
    const auto expected = Gdp3PluginToFields(params);
    Plugin original(CreateGdp3BlockPlugin(params));
    ASSERT_NE(original, nullptr);
    auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        original->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    ASSERT_NE(runtime, nullptr);
    const auto* serialized = runtime->getFieldsToSerialize();
    ASSERT_NE(serialized, nullptr);
    Plugin rebuilt(creator->createPlugin("rebuilt", serialized,
                                         nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(rebuilt, nullptr);
    for (auto* plugin : {original.get(), rebuilt.get()}) {
      SCOPED_TRACE(plugin == original.get() ? "original" : "rebuilt");
      auto* core = static_cast<nvinfer1::IPluginV3OneCore*>(
          plugin->getCapabilityInterface(PluginCapabilityType::kCORE));
      ASSERT_NE(core, nullptr);
      EXPECT_STREQ(core->getPluginName(), kGdp3PluginName);
      EXPECT_STREQ(core->getPluginVersion(), "1");
      EXPECT_STREQ(core->getPluginNamespace(), "");
      auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
          plugin->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
      ASSERT_NE(rt, nullptr);
      const auto* fields = rt->getFieldsToSerialize();
      ASSERT_NE(fields, nullptr);
      ASSERT_NE(fields->fields, nullptr);
      ASSERT_EQ(fields->nbFields, static_cast<int32_t>(expected.size()));
      for (size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& field = fields->fields[i];
        EXPECT_STREQ(field.name, kGdp3PluginFieldNames[i]);
        ASSERT_EQ(field.type, PluginFieldType::kINT32);
        ASSERT_EQ(field.length, 1);
        ASSERT_NE(field.data, nullptr);
        EXPECT_EQ(*static_cast<const int32_t*>(field.data), expected[i]);
      }
      auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
          plugin->getCapabilityInterface(PluginCapabilityType::kBUILD));
      ASSERT_NE(build, nullptr);
      EXPECT_EQ(build->getNbOutputs(), 2);
      for (auto type : {DataType::kFLOAT, DataType::kHALF, DataType::kBF16}) {
        CheckBuildContract(*build, type, tokens);
      }
    }
  }
}

TEST(Gdp3PluginTest, EnqueueRejectsInvalidArgumentsBeforeLaunching) {
  Plugin plugin(CreateGdp3BlockPlugin(Params(1)));
  ASSERT_NE(plugin, nullptr);
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  auto in = InputDescs(DataType::kFLOAT, 1);
  const PluginTensorDesc out[] = {in[3], in[kState]};
  float dummy[10] = {};
  const void* inputs[8];
  for (int i = 0; i < 8; ++i) inputs[i] = &dummy[i];
  void* outputs[] = {&dummy[8], &dummy[9]};
  EXPECT_NE(
      runtime->enqueue(in.data(), out, nullptr, outputs, nullptr, nullptr), 0);
  EXPECT_NE(runtime->enqueue(in.data(), out, inputs, nullptr, nullptr, nullptr),
            0);
  --in[kState].dims.d[3];
  EXPECT_NE(runtime->enqueue(in.data(), out, inputs, outputs, nullptr, nullptr),
            0);
}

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

struct ScopedDeviceBuffer {
  ScopedDeviceBuffer() = default;
  ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
  ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  void* ptr = nullptr;
};

struct ScopedStream {
  ScopedStream() = default;
  ScopedStream(const ScopedStream&) = delete;
  ScopedStream& operator=(const ScopedStream&) = delete;
  ~ScopedStream() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    static_cast<void>(cudaGetLastError());
  }
  cudaStream_t stream = nullptr;
};

Bytes Pack(int act, const std::vector<float>& values) {
  if (act == ref::kFloat32) {
    Bytes bytes(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
  }
  Bytes bytes(values.size() * sizeof(uint16_t));
  for (size_t i = 0; i < values.size(); ++i) {
    const uint16_t bits = act == ref::kFloat16
                              ? ref::FloatToHalfBits(values[i])
                              : ref::FloatToBf16Bits(values[i]);
    std::memcpy(&bytes[2 * i], &bits, sizeof(bits));
  }
  return bytes;
}

std::vector<float> Unpack(int act, const Bytes& bytes) {
  if (act == ref::kFloat32) {
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
  }
  std::vector<float> values(bytes.size() / sizeof(uint16_t));
  for (size_t i = 0; i < values.size(); ++i) {
    uint16_t bits;
    std::memcpy(&bits, &bytes[2 * i], sizeof(bits));
    values[i] = act == ref::kFloat16 ? ref::HalfBitsToFloat(bits)
                                     : ref::Bf16BitsToFloat(bits);
  }
  return values;
}

std::vector<float> Fill(size_t count, uint32_t seed, float lo, float hi) {
  std::vector<float> values(count);
  uint32_t x = seed * 2654435761u + 1;
  for (float& value : values) {
    x = x * 1664525u + 1013904223u;
    value = lo + (hi - lo) * static_cast<float>(x >> 8) / 16777216.0f;
  }
  return values;
}

ref::Operands RandomOperands(const LiteRtNvidiaGdp3Params& p) {
  const size_t rows = kBatch * p.tokens;
  ref::Operands in;
  in.conv_out = Fill(rows * kWidth, 1, -1.0f, 1.0f);
  in.alpha = Fill(rows * kHeads, 2, -2.0f, 2.0f);
  in.beta = Fill(rows * kUpdates * kHeads, 3, -2.0f, 2.0f);
  in.z_gate = Fill(rows * kValues, 4, -2.0f, 2.0f);
  for (auto* input : {&in.conv_out, &in.alpha, &in.beta, &in.z_gate}) {
    for (float& value : *input) value = ref::Rounded(p.act_type, value);
  }
  in.a_neg_exp = Fill(kHeads, 5, -1.5f, -0.1f);
  in.dt_bias = Fill(kHeads, 6, -1.0f, 1.0f);
  in.o_norm = Fill(kValues, 7, 0.5f, 1.5f);
  in.state = Fill(kBatch * kValues * kKeyDim, 8, -0.5f, 0.5f);
  if (p.tokens == 128) in.valid_len = 100;
  return in;
}

// |got - want| <= tolerance * max(1, |want|), element by element.
template <class Want>
void ExpectClose(const std::vector<float>& got, const std::vector<Want>& want,
                 double tolerance, const char* name) {
  ASSERT_EQ(got.size(), want.size()) << name;
  int failures = 0;
  for (size_t i = 0; i < want.size() && failures < 8; ++i) {
    const double expected = want[i];
    const double bound = tolerance * std::max(1.0, std::abs(expected));
    if (!(std::abs(got[i] - expected) <= bound)) {
      ++failures;
      ADD_FAILURE() << name << '[' << i << "]: got " << got[i] << ", want "
                    << expected << " within " << bound;
    }
  }
}

void BuildNetwork(TestLogger& logger, const Gdp3PluginParams& params,
                  const std::vector<PluginTensorDesc>& inputs,
                  std::unique_ptr<nvinfer1::IHostMemory>& serialized) {
  EnsureGdp3PluginRegistered();
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  Plugin plugin(CreateGdp3BlockPlugin(params));
  ASSERT_NE(plugin, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);
  std::array<nvinfer1::ITensor*, 9> tensors{};
  for (size_t i = 0; i < inputs.size(); ++i) {
    tensors[i] =
        network->addInput(kInputNames[i], inputs[i].type, inputs[i].dims);
    ASSERT_NE(tensors[i], nullptr) << kInputNames[i];
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, tensors.data(), static_cast<int32_t>(inputs.size()), *plugin);
  ASSERT_NE(layer, nullptr);
  ASSERT_EQ(layer->getNbOutputs(), 2);
  const PluginTensorDesc outputs[] = {inputs[3], inputs[kState]};
  const char* names[] = {"out", "state_out"};
  for (int i = 0; i < 2; ++i) {
    SCOPED_TRACE(names[i]);
    auto* tensor = layer->getOutput(i);
    ASSERT_NE(tensor, nullptr);
    ASSERT_EQ(tensor->getType(), outputs[i].type);
    const auto dims = tensor->getDimensions();
    ASSERT_EQ(dims.nbDims, outputs[i].dims.nbDims);
    for (int j = 0; j < dims.nbDims; ++j) {
      ASSERT_EQ(dims.d[j], outputs[i].dims.d[j]) << "axis " << j;
    }
    tensor->setName(names[i]);
    network->markOutput(*tensor);
  }
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  serialized.reset(builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
}

struct EngineCase {
  const char* name;
  DataType type;
  int act;
  int tokens;
};

class Gdp3EngineTest : public ::testing::TestWithParam<EngineCase> {};

TEST_P(Gdp3EngineTest, MatchesReferenceInPlaceAndUnderGraphCapture) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  const auto& c = GetParam();
  const auto params = Params(c.tokens);
  const auto inputs = InputDescs(c.type, c.tokens);
  TestLogger logger;
  std::unique_ptr<nvinfer1::IHostMemory> serialized;
  ASSERT_NO_FATAL_FAILURE(BuildNetwork(logger, params, inputs, serialized));
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
  ASSERT_NE(engine, nullptr);

  const LiteRtNvidiaGdp3Params p{
      kBatch,   c.tokens, kHeads,        kKeyDim,        kValueDim,
      kUpdates, c.act,    params.l2_eps, params.rms_eps, params.decay_min};
  const ref::Operands in = RandomOperands(p);
  std::array<Bytes, 9> host = {Pack(c.act, in.conv_out),
                               Pack(c.act, in.alpha),
                               Pack(c.act, in.beta),
                               Pack(c.act, in.z_gate),
                               Pack(ref::kFloat32, in.a_neg_exp),
                               Pack(ref::kFloat32, in.dt_bias),
                               Pack(ref::kFloat32, in.o_norm),
                               Pack(ref::kFloat32, in.state),
                               Bytes(sizeof(int32_t))};
  if (in.valid_len) {
    std::memcpy(host[8].data(), &*in.valid_len, sizeof(int32_t));
  }
  const size_t out_bytes = host[3].size();
  const size_t state_bytes = host[kState].size();
  std::array<ScopedDeviceBuffer, 9> device;
  ScopedDeviceBuffer out, separate_state;
  ScopedStream stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream.stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out.ptr, out_bytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&separate_state.ptr, state_bytes), cudaSuccess);
  for (size_t i = 0; i < inputs.size(); ++i) {
    SCOPED_TRACE(kInputNames[i]);
    ASSERT_EQ(cudaMalloc(&device[i].ptr, host[i].size()), cudaSuccess);
    if (i == kState) continue;  // Reset before every enqueue, including replay.
    ASSERT_EQ(cudaMemcpyAsync(device[i].ptr, host[i].data(), host[i].size(),
                              cudaMemcpyHostToDevice, stream.stream),
              cudaSuccess);
  }

  Bytes plain_out(out_bytes), plain_state(state_bytes);
  Bytes got_out(out_bytes), got_state(state_bytes);
  auto run = [&](nvinfer1::IExecutionContext& ctx, bool in_place, int calls) {
    SCOPED_TRACE(in_place ? "in place" : "separate state");
    void* state_out = in_place ? device[kState].ptr : separate_state.ptr;
    for (size_t i = 0; i < inputs.size(); ++i) {
      ASSERT_TRUE(ctx.setTensorAddress(kInputNames[i], device[i].ptr))
          << kInputNames[i];
    }
    ASSERT_TRUE(ctx.setTensorAddress("out", out.ptr));
    ASSERT_TRUE(ctx.setTensorAddress("state_out", state_out));
    for (int call = 0; call < calls; ++call) {
      SCOPED_TRACE(call);
      ASSERT_EQ(
          cudaMemcpyAsync(device[kState].ptr, host[kState].data(), state_bytes,
                          cudaMemcpyHostToDevice, stream.stream),
          cudaSuccess);
      // Poison the outputs so an omitted launch or unwritten tail cannot pass.
      ASSERT_EQ(cudaMemsetAsync(out.ptr, 0x5a, out_bytes, stream.stream),
                cudaSuccess);
      if (!in_place) {
        ASSERT_EQ(cudaMemsetAsync(state_out, 0x5a, state_bytes, stream.stream),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
      ASSERT_TRUE(ctx.enqueueV3(stream.stream));
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(got_out.data(), out.ptr, out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(got_state.data(), state_out, state_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      if (in_place) {
        EXPECT_EQ(got_out, plain_out);
        EXPECT_EQ(got_state, plain_state);
      } else {
        plain_out = got_out;
        plain_state = got_state;
        ASSERT_EQ(cudaMemcpy(got_state.data(), device[kState].ptr, state_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(got_state, host[kState]) << "Input state was overwritten";
      }
    }
  };

  {
    std::unique_ptr<nvinfer1::IExecutionContext> plain(
        engine->createExecutionContext());
    ASSERT_NE(plain, nullptr);
    ASSERT_NO_FATAL_FAILURE(run(*plain, /*in_place=*/false, 1));
    ASSERT_NO_FATAL_FAILURE(run(*plain, /*in_place=*/true, 1));
  }
  // Against the exact reference: a rounded one can sit a whole unit in the
  // last place from the kernel's result across a rounding midpoint.
  std::vector<double> want_out;
  std::vector<float> want_state;
  ref::Block(p, in, want_out, want_state);
  for (auto& value : want_out) value = ref::Expected(c.act, value);
  const double tolerance = c.act == ref::kFloat32 ? 1e-4 : 5e-3;
  ExpectClose(Unpack(c.act, plain_out), want_out, tolerance, "out");
  ExpectClose(Unpack(ref::kFloat32, plain_state), want_state, tolerance,
              "state_out");

  {
    // TensorRT-RTX retains small host allocations in the capture context.
    absl::LeakCheckDisabler leak_disabler;
    std::unique_ptr<nvinfer1::IRuntimeConfig> config(
        engine->createRuntimeConfig());
    ASSERT_NE(config, nullptr);
    ASSERT_TRUE(config->setCudaGraphStrategy(
        nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
    std::unique_ptr<nvinfer1::IExecutionContext> captured(
        engine->createExecutionContext(config.get()));
    ASSERT_NE(captured, nullptr);
    // Bind once for plain execution, capture and replay on the same stream.
    ASSERT_NO_FATAL_FAILURE(run(*captured, /*in_place=*/true, 3));
  }
}

INSTANTIATE_TEST_SUITE_P(
    Gdp3, Gdp3EngineTest,
    ::testing::Values(
        EngineCase{"FloatDecode", DataType::kFLOAT, ref::kFloat32, 1},
        EngineCase{"FloatPrefill", DataType::kFLOAT, ref::kFloat32, 128},
        EngineCase{"HalfDecode", DataType::kHALF, ref::kFloat16, 1},
        EngineCase{"HalfPrefill", DataType::kHALF, ref::kFloat16, 128},
        EngineCase{"BFloat16Decode", DataType::kBF16, ref::kBFloat16, 1},
        EngineCase{"BFloat16Prefill", DataType::kBF16, ref::kBFloat16, 128}),
    [](const ::testing::TestParamInfo<EngineCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace litert::nvidia
