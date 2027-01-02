// Copyright 2026 The LiteRT Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
// <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0
//

#include "litert/vendors/arm_vulkan_ml/compiler/conv2d.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "TosaForSpirvCodegen.hpp"
#include <gtest/gtest.h>
#include "tosa-for-spirv-codegen/tosa/Graph.hpp"  // from @tosa_for_spirv_codegen
#include "tosa-for-spirv-codegen/tosa/OperatorEnum.hpp"  // from @tosa_for_spirv_codegen
#include "tosa-for-spirv-codegen/tosa/Tensor.hpp"  // from @tosa_for_spirv_codegen
#include "litert/vendors/arm_vulkan_ml/compiler/emission.h"
#include "litert/vendors/arm_vulkan_ml/compiler/quantization.h"
#include "spirv/unified1/spirv.hpp"  // from @arm_vulkan_ml_dep_spirv_headers
#include "tflite/kernels/internal/quantization_util.h"
namespace litert::arm_vulkan_ml {
namespace {
Conv2dSpec Fixture() {
  Conv2dSpec s{};
  s.input_shape = {1, 8, 8, 2};
  s.weight_shape = {3, 3, 3, 2};
  s.output_shape = {1, 3, 3, 3};
  s.padding = {0, 0, 0, 0};
  s.stride = {2, 2};
  s.dilation = {1, 1};
  s.weights.assign(54, 2);
  s.bias = {10, -20, 30};
  s.input_scale = .125;
  s.output_scale = .25;
  s.input_zero_point = -14;
  s.output_zero_point = -128;
  s.weight_scales = {.25, .125, 1e-12};
  s.bias_scales = {.03125, .015625, 1.25e-13};
  s.activation = Activation::kRelu;
  return s;
}
TEST(Conv2d, TrailingSlicePreservesValidOutput) {
  std::string reason;
  auto plan = AnalyzeConv2d(Fixture(), reason);
  ASSERT_TRUE(plan) << reason;
  EXPECT_EQ(plan->convolution_input_shape,
            (std::array<uint32_t, 4>{1, 7, 7, 2}));
  EXPECT_EQ(plan->scales[2].shift, 62);
  auto module = tfsc::CreateModule();
  tfsc::tosa::Graph graph(module, "main");
  auto input = graph.AddInput(
      tfsc::tosa::Tensor(tfsc::tosa::DataType::int8_t, {1, 8, 8, 2}), 0);
  GraphConstantPool constants;
  auto result = EmitConv2d(graph, input, *plan, constants);
  ASSERT_FALSE(tfsc::IsError(result)) << tfsc::GetErrorMsg(result);
  graph.AddOutput(result, 1);
  graph.FinalizeGraph();
  EXPECT_FALSE(tfsc::WriteToBinary(module).empty());
  ASSERT_GE(constants.values.size(), 4);
  EXPECT_EQ(constants.values[0].bytes.size(), 54);
  EXPECT_EQ(constants.values[1].bytes.size(), 12);
}
TEST(Conv2d, GroupedChannelsAreSlicedAndConcatenated) {
  auto spec = Fixture();
  spec.input_shape[3] = 4;
  spec.output_shape[3] = 6;
  spec.weight_shape[0] = 6;
  spec.weights.assign(108, 2);
  spec.bias.assign(6, 0);
  spec.weight_scales.assign(6, .25);
  spec.bias_scales.assign(6, .03125);
  std::string reason;
  auto plan = AnalyzeConv2d(spec, reason);
  ASSERT_TRUE(plan) << reason;
  auto module = tfsc::CreateModule();
  tfsc::tosa::Graph graph(module, "main");
  auto input = graph.AddInput(
      tfsc::tosa::Tensor(tfsc::tosa::DataType::int8_t, {1, 8, 8, 4}), 0);
  GraphConstantPool constants;
  tfsc::tosa::ResId accumulator = nullptr;
  auto output = EmitConv2d(graph, input, *plan, constants, &accumulator);
  ASSERT_TRUE(output);
  EXPECT_NE(accumulator, nullptr);
  ASSERT_FALSE(tfsc::IsError(output)) << tfsc::GetErrorMsg(output);
  graph.AddOutput(output, 1);
  graph.FinalizeGraph();
  EXPECT_FALSE(tfsc::WriteToBinary(module).empty());
  spec.input_shape[3] = 3;
  EXPECT_FALSE(AnalyzeConv2d(spec, reason));
  spec.input_shape[3] = 4;
  spec.weight_shape[0] = 5;
  spec.output_shape[3] = 5;
  EXPECT_FALSE(AnalyzeConv2d(spec, reason));
}
TEST(Conv2d, ChannelwiseConvolutionKeepsTheNativeFusionPattern) {
  using ::tfsc::tosa::OperatorEnum;
  for (bool depthwise : {false, true}) {
    for (bool large_bias : {false, true}) {
      auto spec = Fixture();
      // Keep a nontrivial activation and avoid a geometry slice.
      spec.input_shape = {1, 7, 7, depthwise ? 3u : 2u};
      spec.output_zero_point = -17;
      spec.depthwise = depthwise;
      if (depthwise) {
        spec.weight_shape[3] = 1;
        spec.weights.assign(27, 2);
      }
      if (large_bias) spec.bias[2] = 1073741824;
      std::string reason;
      auto plan = AnalyzeConv2d(spec, reason);
      ASSERT_TRUE(plan) << reason;
      EXPECT_EQ(plan->scales[2].shift, 62);
      auto module = tfsc::CreateModule();
      tfsc::tosa::Graph graph(module, "main");
      auto input = graph.AddInput(
          tfsc::tosa::Tensor(
              tfsc::tosa::DataType::int8_t,
              {spec.input_shape.begin(), spec.input_shape.end()}),
          0);
      GraphConstantPool constants;
      auto output = EmitConv2d(graph, input, *plan, constants);
      ASSERT_NE(output, nullptr);
      ASSERT_FALSE(tfsc::IsError(output)) << tfsc::GetErrorMsg(output);
      graph.AddOutput(output, 1);
      graph.FinalizeGraph();
      ASSERT_FALSE(tfsc::WriteToBinary(module).empty());
      std::vector<OperatorEnum> operators;
      for (const auto& instruction : module->GetSpirvGraph()) {
        if (instruction.m_Opcode == spv::Op::OpExtInst) {
          operators.push_back(static_cast<OperatorEnum>(
              instruction.m_Operands[3].m_LiteralWord));
        }
      }
      EXPECT_EQ(operators, (std::vector<OperatorEnum>{
                               depthwise ? OperatorEnum::DepthwiseConv2d
                                         : OperatorEnum::Conv2d,
                               OperatorEnum::Rescale, OperatorEnum::Clamp}));
      // Only weights, bias, multipliers and shifts; no rounding-correction
      // data.
      EXPECT_EQ(constants.values.size(), 4);
    }
  }
}

TEST(Conv2d, ConstantInterningRequiresIdenticalStorageTypeShapeAndBytes) {
  for (bool intern : {false, true}) {
    auto module = tfsc::CreateModule();
    tfsc::tosa::Graph graph(module, "main");
    GraphConstantPool constants;
    constants.deduplicate = intern;
    tfsc::tosa::Tensor bytes(tfsc::tosa::DataType::int8_t, {1, 4});
    auto first = AddGraphConstant(graph, bytes, {1, 2, 3, 4}, constants);
    auto second = AddGraphConstant(graph, bytes, {1, 2, 3, 4}, constants);
    EXPECT_EQ(first == second, intern);
    EXPECT_NE(first, AddGraphConstant(graph,
                                      tfsc::tosa::Tensor(
                                          tfsc::tosa::DataType::int8_t, {4, 1}),
                                      {1, 2, 3, 4}, constants));
    EXPECT_NE(
        first,
        AddGraphConstant(
            graph, tfsc::tosa::Tensor(tfsc::tosa::DataType::int32_t, {1, 1}),
            {1, 2, 3, 4}, constants));
    EXPECT_NE(first, AddGraphConstant(graph, bytes, {4, 3, 2, 1}, constants));
    EXPECT_EQ(constants.values.size(), intern ? 4 : 5);
    EXPECT_EQ(constants.reused, intern ? 1 : 0);
  }
}

TEST(Conv2d, NativeRescaleRejectsUnprovenRanges) {
  auto module = tfsc::CreateModule();
  tfsc::tosa::Graph graph(module, "main");
  auto input = graph.AddInput(
      tfsc::tosa::Tensor(tfsc::tosa::DataType::int32_t, {1, 1}), 0);
  GraphConstantPool constants;
  const Scale32 scale{1 << 30, 30};
  EXPECT_EQ(
      EmitRescale(graph, input, {1, 1}, 0, {scale}, {{0, 1 << 29}}, constants),
      nullptr);
  EXPECT_EQ(
      EmitRescale(graph, input, {1, 1}, 128, {scale}, {{0, 127}}, constants),
      nullptr);
  EXPECT_TRUE(constants.values.empty());
}

TEST(Conv2d, SixteenBitRescaleMultiplierAndReplicatedShapeConstants) {
  auto module = tfsc::CreateModule();
  tfsc::tosa::Graph graph(module, "main");
  auto input = graph.AddInput(
      tfsc::tosa::Tensor(tfsc::tosa::DataType::int32_t, {2, 8}), 0);
  GraphConstantPool constants;
  constants.rescale_multiplier_bits = 16;
  const Scale32 near_one = *MakeScale32(0.99999);
  auto rescaled = EmitNativeRescale(graph, input, tfsc::tosa::DataType::int32_t,
                                    tfsc::tosa::DataType::int8_t, {2, 8}, 0, 0,
                                    {near_one}, constants, {-128}, {127});
  ASSERT_NE(rescaled, nullptr);
  const std::vector<uint32_t> square_shape{4, 4};
  auto reshaped = ReshapeTensor(
      graph, rescaled,
      graph.AddTensorConstant(tfsc::tosa::Attribute(square_shape)),
      tfsc::tosa::Tensor(tfsc::tosa::DataType::int8_t, square_shape));
  ASSERT_NE(reshaped, nullptr);
  graph.AddOutput(reshaped, 1);
  graph.FinalizeGraph();
  EXPECT_FALSE(tfsc::WriteToBinary(module).empty());
}
TEST(Conv2d, RejectsUnsafeOrInconsistentMetadata) {
  std::string reason;
  auto s = Fixture();
  s.bias_scales[1] *= 2;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  EXPECT_NE(reason.find("bias scale"), std::string::npos);
  s = Fixture();
  s.bias[0] = INT32_MAX;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  EXPECT_NE(reason.find("range safety"), std::string::npos);
  s = Fixture();
  s.output_shape[1] = 4;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  s = Fixture();
  s.input_shape[0] = 0;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  s = Fixture();
  s.weights.pop_back();
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  s = Fixture();
  s.stride[0] = 0;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
}

TEST(Conv2d, AcceptsMismatchedScaleForZeroBias) {
  auto spec = Fixture();
  spec.bias[1] = 0;
  spec.bias_scales[1] *= 2;
  std::string reason;
  const auto plan = AnalyzeConv2d(spec, reason);
  ASSERT_TRUE(plan) << reason;
  EXPECT_EQ(plan->spec.bias[1], 0);
}

TEST(Conv2d, ClearsUnsafeChannelWithIneffectiveMultiplier) {
  auto spec = Fixture();
  spec.bias[2] = INT32_MIN;
  std::string reason;
  const auto plan = AnalyzeConv2d(spec, reason);
  ASSERT_TRUE(plan) << reason;
  EXPECT_EQ(plan->spec.bias[2], 0);
  EXPECT_EQ(plan->accumulator_ranges[2].minimum, 0);
  EXPECT_EQ(plan->accumulator_ranges[2].maximum, 0);
  EXPECT_EQ((std::vector<int8_t>(plan->spec.weights.begin() + 36,
                                 plan->spec.weights.end())),
            std::vector<int8_t>(18, 0));
  EXPECT_EQ(plan->spec.weights[35], 2);
}

TEST(Conv2d, PreservesMultiplierRoundedUpAtUnderflowBoundary) {
  auto spec = Fixture();
  spec.input_scale = 1.0f + 0x1p-23f;
  spec.output_scale = 1.0f;
  spec.weight_scales[0] = (1.0f - 0x1p-23f) * 0x1p-32f;
  for (size_t i = 0; i < spec.bias_scales.size(); ++i) {
    spec.bias_scales[i] = spec.input_scale * spec.weight_scales[i];
  }
  spec.bias[0] = INT32_MAX;
  const double scale = spec.bias_scales[0] / spec.output_scale;
  ASSERT_LT(scale, 0x1p-32);
  int32_t multiplier;
  int shift;
  tflite::QuantizeMultiplier(scale, &multiplier, &shift);
  ASSERT_NE(multiplier, 0);
  ASSERT_EQ(shift, -31);
  std::string reason;
  EXPECT_FALSE(AnalyzeConv2d(spec, reason));
  EXPECT_NE(reason.find("range safety"), std::string::npos);
}

TEST(Conv2d,
     Int16ActivationWithInt8WeightsUsesInt48AccumulatorAndNativeRescale) {
  using ::tfsc::tosa::OperatorEnum;
  for (bool depthwise : {false, true}) {
    auto spec = Fixture();
    spec.int16_activation = true;
    spec.input_zero_point = 0;
    spec.output_zero_point = 0;
    spec.bias.clear();
    spec.bias64 = {10, -20, 1LL << 33};
    spec.input_shape = {1, 7, 7, depthwise ? 3u : 2u};
    spec.depthwise = depthwise;
    if (depthwise) {
      spec.weight_shape[3] = 1;
      spec.weights.assign(27, 2);
    }
    std::string reason;
    auto plan = AnalyzeConv2d(spec, reason);
    ASSERT_TRUE(plan) << reason;
    EXPECT_TRUE(plan->spec.int16_activation);
    EXPECT_EQ(plan->wide_min_bounds.size(), 3);
    EXPECT_EQ(plan->wide_max_bounds.size(), 3);
    auto module = tfsc::CreateModule();
    tfsc::tosa::Graph graph(module, "main");
    auto input = graph.AddInput(
        tfsc::tosa::Tensor(tfsc::tosa::DataType::int16_t,
                           {spec.input_shape.begin(), spec.input_shape.end()}),
        0);
    GraphConstantPool constants;
    auto output = EmitConv2d(graph, input, *plan, constants);
    ASSERT_NE(output, nullptr);
    ASSERT_FALSE(tfsc::IsError(output)) << tfsc::GetErrorMsg(output);
    graph.AddOutput(output, 1);
    graph.FinalizeGraph();
    ASSERT_FALSE(tfsc::WriteToBinary(module).empty());
    std::vector<OperatorEnum> operators;
    for (const auto& instruction : module->GetSpirvGraph()) {
      if (instruction.m_Opcode == spv::Op::OpExtInst) {
        operators.push_back(
            static_cast<OperatorEnum>(instruction.m_Operands[3].m_LiteralWord));
      }
    }
    EXPECT_EQ(operators, (std::vector<OperatorEnum>{
                             depthwise ? OperatorEnum::DepthwiseConv2d
                                       : OperatorEnum::Conv2d,
                             OperatorEnum::Rescale, OperatorEnum::Clamp}));
    EXPECT_EQ(constants.values.size(), 4);
    EXPECT_EQ(constants.values[1].bytes.size(), 3 * sizeof(int64_t));
  }
}

TEST(Conv2d, Int16ActivationGroupedChannelsSliceAndConcatenate) {
  auto spec = Fixture();
  spec.int16_activation = true;
  spec.input_zero_point = 0;
  spec.output_zero_point = 0;
  spec.bias.clear();
  spec.bias64 = {10, -20, 30, -40};
  spec.input_shape = {1, 8, 8, 4};
  spec.weight_shape = {4, 3, 3, 2};
  spec.output_shape = {1, 3, 3, 4};
  spec.weights.assign(4 * 3 * 3 * 2, 2);
  spec.weight_scales = {.25, .125, .25, .125};
  spec.bias_scales = {.03125, .015625, .03125, .015625};
  std::string reason;
  auto plan = AnalyzeConv2d(spec, reason);
  ASSERT_TRUE(plan) << reason;
  auto module = tfsc::CreateModule();
  tfsc::tosa::Graph graph(module, "main");
  auto input = graph.AddInput(
      tfsc::tosa::Tensor(tfsc::tosa::DataType::int16_t, {1, 8, 8, 4}), 0);
  GraphConstantPool constants;
  auto output = EmitConv2d(graph, input, *plan, constants);
  ASSERT_NE(output, nullptr);
  ASSERT_FALSE(tfsc::IsError(output)) << tfsc::GetErrorMsg(output);
  graph.AddOutput(output, 1);
  graph.FinalizeGraph();
  EXPECT_FALSE(tfsc::WriteToBinary(module).empty());
}

TEST(Conv2d, Int16ActivationRejectsAsymmetricZeroPointsAndInt48Overflow) {
  std::string reason;
  auto base = [&] {
    auto s = Fixture();
    s.int16_activation = true;
    s.input_zero_point = 0;
    s.output_zero_point = 0;
    s.bias.clear();
    s.bias64 = {10, -20, 30};
    return s;
  };
  auto s = base();
  s.input_zero_point = 1;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  EXPECT_NE(reason.find("invalid activation quantization"), std::string::npos)
      << reason;

  s = base();
  s.output_zero_point = -1;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  EXPECT_NE(reason.find("invalid activation quantization"), std::string::npos)
      << reason;

  s = base();
  s.bias64[0] = 1LL << 47;
  EXPECT_FALSE(AnalyzeConv2d(s, reason));
  EXPECT_NE(reason.find("INT48 accumulator range"), std::string::npos)
      << reason;
}
}  // namespace
}  // namespace litert::arm_vulkan_ml
