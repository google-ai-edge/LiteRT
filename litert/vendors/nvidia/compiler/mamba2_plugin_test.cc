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

#include "litert/vendors/nvidia/compiler/mamba2_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <cuda_bf16.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"
#include "litert/vendors/nvidia/trtllm/mamba2_reference.h"
#include "litert/vendors/nvidia/trtllm/slot_test_util.h"

namespace litert::nvidia {
namespace {

using nvinfer1::DataType;
using nvinfer1::Dims;
using nvinfer1::DynamicPluginTensorDesc;
using slot_test::Upload;

constexpr int kHeads = 128;
constexpr int kHeadDim = 64;
constexpr int kState = 128;
constexpr int kGroups = 8;
constexpr int kKernel = 4;
constexpr int kInner = kHeads * kHeadDim;
constexpr int kChannels = kInner + 2 * kGroups * kState;
constexpr int kWidth = kInner + kChannels + kHeads;
constexpr int kParams = kChannels + 3 * kHeads + kInner;
const nvinfer1::Dims3 kConvDims{1, kKernel - 1, kChannels};
const nvinfer1::Dims4 kSsmDims{1, kHeads, kHeadDim, kState};
constexpr std::array<const char*, 3> kOutputs = {"output", "next_conv",
                                                "next_ssm"};

LiteRtNvidiaMamba2BlockShape Shape(int rows) {
  const int flags = rows == 1 ? 0
                              : kLiteRtNvidiaMamba2HasValid |
                                    kLiteRtNvidiaMamba2ClampMin |
                                    kLiteRtNvidiaMamba2ClampMax;
  return {rows, kHeads, kHeadDim, kState, kGroups, kGroups, kKernel, flags,
          /*eps=*/2e-5f, /*dt_min=*/0.5f, /*dt_max=*/0.8f,
          /*softplus_threshold=*/20.0f};
}

TEST(Mamba2PluginTest, RuntimeCreatorRejectsMalformedFieldDescriptors) {
  EnsureMamba2PluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMamba2Block", "1", ""));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateMamba2Plugin(Shape(1), 0, 0));
  ASSERT_NE(plugin, nullptr);
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  const auto* fields = runtime->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);
  ASSERT_GT(fields->nbFields, 0);
  ASSERT_NE(fields->fields, nullptr);
  std::vector<nvinfer1::PluginField> copy(fields->fields,
                                         fields->fields + fields->nbFields);
  const nvinfer1::PluginFieldCollection blob{fields->nbFields, copy.data()};
  const auto restore = [&] {
    return std::unique_ptr<nvinfer1::IPluginV3>(creator->createPlugin(
        "block", &blob, nvinfer1::TensorRTPhase::kRUNTIME));
  };
  ASSERT_NE(restore(), nullptr);
  copy[0].length = 0;
  EXPECT_EQ(restore(), nullptr);
  copy[0] = fields->fields[0];
  copy[0].type = nvinfer1::PluginFieldType::kFLOAT32;
  EXPECT_EQ(restore(), nullptr);
}

DynamicPluginTensorDesc Descriptor(Dims dims,
                                   DataType type = DataType::kFLOAT) {
  DynamicPluginTensorDesc d{};
  d.desc.type = type;
  d.desc.format = nvinfer1::TensorFormat::kLINEAR;
  d.min = d.opt = d.max = d.desc.dims = dims;
  return d;
}

TEST(Mamba2PluginTest, WorkspaceCoversMaximumRowsNotJustOptimum) {
  const auto shape = Shape(128);
  std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateMamba2Plugin(shape, 1, 1));
  ASSERT_NE(plugin, nullptr);
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  std::array<DynamicPluginTensorDesc, 6> inputs = {
      Descriptor({3, {1, shape.rows, kWidth}}, DataType::kBF16),
      Descriptor(kConvDims), Descriptor(kSsmDims),
      Descriptor({2, {kKernel, kChannels}}), Descriptor({1, {kParams}}),
      Descriptor({1, {shape.rows}})};
  std::array<DynamicPluginTensorDesc, 3> outputs = {
      Descriptor({3, {1, shape.rows, kInner}}, DataType::kBF16),
      Descriptor(kConvDims), Descriptor(kSsmDims)};
  const auto configure = [&] {
    return build->configurePlugin(inputs.data(), inputs.size(), outputs.data(),
                                  outputs.size());
  };
  const auto workspace = [&] {
    return build->getWorkspaceSize(inputs.data(), inputs.size(), outputs.data(),
                                   outputs.size());
  };
  ASSERT_EQ(configure(), 0);
  ASSERT_GT(LiteRtNvidiaMamba2BlockWorkspaceBytes(&shape), 0u);
  EXPECT_EQ(workspace(), LiteRtNvidiaMamba2BlockWorkspaceBytes(&shape));

  const auto largest = Shape(1024);
  const auto vary_rows = [&](DynamicPluginTensorDesc& d, int axis) {
    d.desc.dims.d[axis] = -1;
    d.min.d[axis] = 1;
    d.max.d[axis] = largest.rows;
  };
  vary_rows(inputs[0], 1);
  vary_rows(inputs[5], 0);
  vary_rows(outputs[0], 1);
  ASSERT_EQ(configure(), 0);
  EXPECT_EQ(workspace(), LiteRtNvidiaMamba2BlockWorkspaceBytes(&largest));

  // An otherwise valid profile cannot supply a shorter mask at its maximum.
  inputs[5].max.d[0] = largest.rows - 1;
  EXPECT_NE(configure(), 0);
}

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) ADD_FAILURE() << message;
  }
};

nvinfer1::ITensor* Constant(nvinfer1::INetworkDefinition& network, Dims dims,
                            const std::vector<float>& values) {
  const nvinfer1::Weights weights{DataType::kFLOAT, values.data(),
                                 static_cast<int64_t>(values.size())};
  auto* layer = network.addConstant(dims, weights);
  return layer == nullptr ? nullptr : layer->getOutput(0);
}

void AddBlock(nvinfer1::INetworkDefinition& network,
              nvinfer1::IPluginV3& plugin,
              const LiteRtNvidiaMamba2BlockShape& shape, DataType type,
              const std::vector<float>& kernel,
              const std::vector<float>& params) {
  std::vector<nvinfer1::ITensor*> inputs = {
      network.addInput("projected", type, Dims{3, {1, shape.rows, kWidth}}),
      network.addInput("conv", DataType::kFLOAT, kConvDims),
      network.addInput("ssm", DataType::kFLOAT, kSsmDims),
      Constant(network, {2, {kKernel, kChannels}}, kernel),
      Constant(network, {1, {kParams}}, params)};
  if (shape.flags & kLiteRtNvidiaMamba2HasValid) {
    inputs.push_back(network.addInput("valid", DataType::kFLOAT,
                                      Dims{1, {shape.rows}}));
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    ASSERT_NE(inputs[i], nullptr) << "input " << i;
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      network, inputs.data(), inputs.size(), plugin);
  ASSERT_NE(layer, nullptr);
  ASSERT_EQ(layer->getNbOutputs(), 3);
  for (int i = 0; i < 3; ++i) {
    ASSERT_NE(layer->getOutput(i), nullptr) << kOutputs[i];
    layer->getOutput(i)->setName(kOutputs[i]);
    network.markOutput(*layer->getOutput(i));
  }
}

// Download the entire binding, including all padded rows. Fail on NaNs as well
// as out-of-tolerance differences and report just the first offending element.
template <typename T>
::testing::AssertionResult Matches(const void* device,
                                   const std::vector<double>& reference,
                                   double tolerance) {
  std::vector<T> values(reference.size());
  const cudaError_t status = cudaMemcpy(values.data(), device,
                                        values.size() * sizeof(T),
                                        cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) {
    return ::testing::AssertionFailure() << cudaGetErrorString(status);
  }
  for (size_t i = 0; i < values.size(); ++i) {
    const float actual = static_cast<float>(values[i]);
    const double limit = tolerance * std::max(1.0, std::abs(reference[i]));
    if (!(std::abs(actual - reference[i]) <= limit)) {
      return ::testing::AssertionFailure()
             << "index " << i << ": expected " << reference[i] << " +/- "
             << limit << ", got " << actual;
    }
  }
  return ::testing::AssertionSuccess();
}

struct TimedStream {
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr;
  cudaEvent_t end = nullptr;
  ~TimedStream() {
    if (end != nullptr) cudaEventDestroy(end);
    if (begin != nullptr) cudaEventDestroy(begin);
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
};

struct Case {
  int rows;
  bool bf16;
  int limit_us;
};

void Measure(nvinfer1::IExecutionContext& context, TimedStream& timer,
             Case test) {
  ASSERT_EQ(cudaEventCreate(&timer.begin), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&timer.end), cudaSuccess);
  for (int i = 0; i < 20; ++i) {
    ASSERT_TRUE(context.enqueueV3(timer.stream)) << "warmup " << i;
  }
  std::array<float, 200> ms;
  for (size_t i = 0; i < ms.size(); ++i) {
    SCOPED_TRACE(i);
    ASSERT_EQ(cudaEventRecord(timer.begin, timer.stream), cudaSuccess);
    ASSERT_TRUE(context.enqueueV3(timer.stream));
    ASSERT_EQ(cudaEventRecord(timer.end, timer.stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(timer.end), cudaSuccess);
    ASSERT_EQ(cudaEventElapsedTime(&ms[i], timer.begin, timer.end),
              cudaSuccess);
  }
  std::sort(ms.begin(), ms.end());
  const float median_ms = (ms[ms.size() / 2 - 1] + ms[ms.size() / 2]) / 2;
  const float us = median_ms * 1000;
  std::printf("MAMBA2_PERF shape=%d,%d,%d,%d,%d rows=%d us=%.3f "
              "dtype=%s backend=plugin\n",
              kHeads, kHeadDim, kState, kGroups, kKernel, test.rows, us,
              test.bf16 ? "BF16" : "FP32");
  EXPECT_LE(us, test.limit_us);
}

class Mamba2PluginGpuTest : public ::testing::TestWithParam<Case> {};

TEST_P(Mamba2PluginGpuTest, SerializedNetworkUpdatesBothStatesInPlace) {
  const auto test = GetParam();
  const auto shape = Shape(test.rows);
  const bool masked = shape.flags & kLiteRtNvidiaMamba2HasValid;
  const DataType type = test.bf16 ? DataType::kBF16 : DataType::kFLOAT;
  std::mt19937 rng(12345);
  const auto sample = [&](int count, float radius) {
    std::uniform_real_distribution<float> dist(-radius, radius);
    std::vector<float> values(count);
    for (float& x : values) x = dist(rng);
    return values;
  };
  const auto kernel = sample(kKernel * kChannels, 0.3f);
  auto params = sample(kParams, 0.2f);
  // Packed constants: conv bias | dt bias | A (negative) | D | norm gain.
  const int a = kChannels + kHeads;
  for (int i = a; i < a + kHeads; ++i) params[i] -= 0.6f;
  for (int i = a + kHeads; i < kParams; ++i) params[i] += 1.0f;
  const LiteRtNvidiaMamba2BlockWeights weights{
      kernel.data(), params.data(), params.data() + kChannels,
      params.data() + a, params.data() + a + kHeads,
      params.data() + a + 2 * kHeads};
  const auto conv = sample((kKernel - 1) * kChannels, 0.4f);
  const auto ssm = sample(kInner * kState, 0.1f);
  auto projected = sample(test.rows * kWidth, 0.7f);
  std::vector<float> valid(test.rows, 1.0f);
  if (masked) valid.back() = 0.0f;
  std::vector<__nv_bfloat16> rounded;
  if (test.bf16) {
    rounded.resize(projected.size());
    for (size_t i = 0; i < projected.size(); ++i) {
      rounded[i] = __float2bfloat16_rn(projected[i]);
      projected[i] = __bfloat162float(rounded[i]);
    }
  }
  const auto expected = mamba2_reference::Run<double>(
      shape, weights, projected.data(), masked ? valid.data() : nullptr,
      conv.data(), ssm.data());

  EnsureMamba2PluginRegistered();
  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateMamba2Plugin(shape, test.bf16, test.bf16));
  ASSERT_NE(plugin, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(0));
  ASSERT_NE(network, nullptr);
  ASSERT_NO_FATAL_FAILURE(
      AddBlock(*network, *plugin, shape, type, kernel, params));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  std::unique_ptr<nvinfer1::IHostMemory> plan(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(plan, nullptr);
  network.reset();
  plugin.reset();
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(plan->data(), plan->size()));
  ASSERT_NE(engine, nullptr);
  ASSERT_EQ(engine->getTensorDataType("projected"), type);
  const std::array<Dims, 3> shapes = {Dims{3, {1, test.rows, kInner}},
                                      kConvDims, kSsmDims};
  for (int i = 0; i < 3; ++i) {
    SCOPED_TRACE(kOutputs[i]);
    ASSERT_EQ(engine->getTensorDataType(kOutputs[i]),
              i == 0 ? type : DataType::kFLOAT);
    const Dims dims = engine->getTensorShape(kOutputs[i]);
    ASSERT_EQ(dims.nbDims, shapes[i].nbDims);
    for (int j = 0; j < dims.nbDims; ++j) {
      ASSERT_EQ(dims.d[j], shapes[i].d[j]) << "dimension " << j;
    }
  }

  auto d_projected = test.bf16 ? Upload(rounded) : Upload(projected);
  auto d_conv = Upload(conv);
  auto d_ssm = Upload(ssm);
  const size_t bytes = test.bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
  auto d_output = Upload(nullptr, expected.output.size() * bytes);
  auto d_valid = masked ? Upload(valid) : nullptr;
  ASSERT_NE(d_projected, nullptr);
  ASSERT_NE(d_conv, nullptr);
  ASSERT_NE(d_ssm, nullptr);
  ASSERT_NE(d_output, nullptr);
  TimedStream timer;
  ASSERT_EQ(cudaStreamCreate(&timer.stream), cudaSuccess);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  ASSERT_TRUE(context->setTensorAddress("projected", d_projected.get()));
  ASSERT_TRUE(context->setTensorAddress("output", d_output.get()));
  ASSERT_TRUE(context->setTensorAddress("conv", d_conv.get()));
  ASSERT_TRUE(context->setTensorAddress("next_conv", d_conv.get()));
  ASSERT_TRUE(context->setTensorAddress("ssm", d_ssm.get()));
  ASSERT_TRUE(context->setTensorAddress("next_ssm", d_ssm.get()));
  if (masked) {
    ASSERT_NE(d_valid, nullptr);
    ASSERT_TRUE(context->setTensorAddress("valid", d_valid.get()));
  }
  ASSERT_TRUE(context->enqueueV3(timer.stream));
  ASSERT_EQ(cudaStreamSynchronize(timer.stream), cudaSuccess);

  if (test.bf16) {
    EXPECT_TRUE(Matches<__nv_bfloat16>(d_output.get(), expected.output, 8e-3));
  } else {
    EXPECT_TRUE(Matches<float>(d_output.get(), expected.output, 1e-4));
  }
  EXPECT_TRUE(Matches<float>(d_conv.get(), expected.conv_state, 0.0));
  EXPECT_TRUE(Matches<float>(d_ssm.get(), expected.ssm_state, 1e-4));
  Measure(*context, timer, test);
}

INSTANTIATE_TEST_SUITE_P(
    LargeBlock, Mamba2PluginGpuTest,
    ::testing::Values(Case{1, false, 250}, Case{1, true, 250},
                      Case{128, false, 1500}, Case{128, true, 1500},
                      Case{1024, false, 8000}, Case{1024, true, 8000}),
    [](const ::testing::TestParamInfo<Case>& info) {
      return std::string(info.param.bf16 ? "Bf16Rows" : "Fp32Rows") +
             std::to_string(info.param.rows);
    });

}  // namespace
}  // namespace litert::nvidia
