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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_IR_MOE_EXPERTS_PARSER_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_IR_MOE_EXPERTS_PARSER_H_

#include <optional>

#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"

namespace litert::ml_drift::ir {

using MoeScaleTensor =
    ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>;

struct MoeExpertsAttributes {
  enum class WeightType {
    kFp32,
    kInt8,
    kInt4,
    kInt2,
  };
  enum class Activation {
    kGeluTanh,
    kSilu,
  };

  int num_experts = 0;
  int num_active_experts = 0;
  int model_dim = 0;
  int hidden_dim = 0;
  WeightType weight_type = WeightType::kFp32;
  Activation activation = Activation::kGeluTanh;
  float gate_softcap = 0.0f;
  float up_softcap = 0.0f;
  float weight_zero_point = 0.0f;
  std::optional<MoeScaleTensor> ff_gate_scale;
  std::optional<MoeScaleTensor> ff1_scale;
  std::optional<MoeScaleTensor> linear_scale;
  std::optional<MoeScaleTensor> hidden_rot_q2;
  std::optional<MoeScaleTensor> hidden_rot_q1;
  int hidden_rot_q2_input_index = -1;
  int hidden_rot_q1_input_index = -1;
};

CustomIrOpParser GetMoeExpertsParser();

}  // namespace litert::ml_drift::ir

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_IR_MOE_EXPERTS_PARSER_H_
