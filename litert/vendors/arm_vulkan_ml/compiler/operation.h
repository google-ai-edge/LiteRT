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

#ifndef ODML_LITERT_LITERT_VENDORS_ARM_VULKAN_ML_COMPILER_OPERATION_H_
#define ODML_LITERT_LITERT_VENDORS_ARM_VULKAN_ML_COMPILER_OPERATION_H_
#include <optional>
#include <string>
#include <vector>

#include "litert/cc/internal/litert_extended_model.h"
#include "litert/vendors/arm_vulkan_ml/compiler/conv2d.h"
#include "litert/vendors/arm_vulkan_ml/compiler/op_registry.h"
#include "litert/vendors/arm_vulkan_ml/compiler/softmax.h"
namespace litert::arm_vulkan_ml {
struct QuantizedTensor {
  std::vector<uint32_t> shape;
  double scale;
  int32_t zero_point;
  bool floating = false;
  tfsc::tosa::DataType type = tfsc::tosa::DataType::int8_t;
};
struct PortablePlan;
struct DecompositionPlan;
struct SpecialPlan;
struct OperationPlan {
  std::shared_ptr<SpecialPlan> special;
  std::shared_ptr<PortablePlan> portable;
  std::shared_ptr<DecompositionPlan> decomposition;
  LiteRtOpCode code;
  LoweringRoute route = LoweringRoute::kGeneral;
  std::vector<std::string> required_extensions;
  bool typed = false;
  std::vector<tfsc::tosa::DataType> input_types;
  tfsc::tosa::DataType output_type = tfsc::tosa::DataType::int8_t;
  std::vector<int> runtime_inputs;
  std::vector<QuantizedTensor> inputs;
  QuantizedTensor output;
  std::optional<Conv2dPlan> convolution;
  std::optional<QuantizedSoftmaxPlan> softmax;
  std::optional<Int16SoftmaxPlan> softmax16;
  std::optional<ProFpSoftmaxPlan> softmax_pro_fp;
  std::vector<int32_t> parameters;
  std::vector<int32_t> kernel, stride;
  std::vector<uint32_t> cropped_shape;
  Int8Range activation{-128, 127};
  std::vector<Scale32> scales;
  std::vector<AccumulatorRange> ranges;
  std::vector<int64_t> min64, max64;
  std::vector<int8_t> table;
  std::vector<int16_t> table16;
  std::vector<float> float_weights, float_bias;
  std::vector<uint8_t> half_fc_weights, half_fc_bias;
  std::vector<int8_t> hybrid_fc_weights;
  std::vector<float> hybrid_fc_scales;
  bool hybrid_fc_asymmetric = false;
  std::vector<uint32_t> weight_shape;
  std::vector<int32_t> padding, dilation;
  uint32_t float_activation = 0;
  int32_t axis = 0;
  int32_t pad_value = 0;
  bool equal_scale_fast_path = false;
  bool scalar_mul_fast_path = false;
  bool requires_float_fallback = false;
};
// Validates and lowers `op` into an `OperationPlan`, or populates `reason` on
// failure.
std::optional<OperationPlan> AnalyzeOperation(
    const Op& op, std::string& reason,
    SoftmaxLutType softmax_lut = SoftmaxLutType::kAuto,
    Int16NormMode int16_norm_mode = Int16NormMode::kAuto);

// Emits TOSA instructions for a validated `OperationPlan` onto `graph`.
tfsc::tosa::ResId EmitOperation(tfsc::tosa::Graph& graph,
                                const std::vector<tfsc::tosa::ResId>& inputs,
                                const OperationPlan& plan,
                                GraphConstantPool& constants);
}  // namespace litert::arm_vulkan_ml
#endif  // ODML_LITERT_LITERT_VENDORS_ARM_VULKAN_ML_COMPILER_OPERATION_H_
