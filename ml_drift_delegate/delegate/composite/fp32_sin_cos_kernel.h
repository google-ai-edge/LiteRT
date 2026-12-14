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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FP32_SIN_COS_KERNEL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FP32_SIN_COS_KERNEL_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

inline constexpr absl::string_view kFp32SinCosType = "fp32_sin_cos";

// Attributes for the fused FP32 position-angle sin/cos operation.
// Evaluates sin/cos of `pos * freq` (or `pos / freq` when `is_div` is true,
// folded to FP32 reciprocals on CPU) in FP32 before converting the [-1, 1]
// outputs to the destination tensor type. When both `emit_sin` and `emit_cos`
// are true, output 0 is sin and output 1 is cos; otherwise output 0 is
// whichever of sin/cos is enabled.
struct Fp32SinCosAttributes {
  std::vector<float> freq;
  bool is_div = false;
  bool emit_sin = false;
  bool emit_cos = false;
};

// Returns true iff `type` is an integer position dtype supported by
// `fp32_sin_cos`.
bool IsSupportedFp32SinCosPosType(::ml_drift::DataType type);

// Returns true iff `freq` is non-empty and all entries are valid for the given
// mode: finite for MUL, or non-NaN/non-zero with a finite FP32 reciprocal (or
// +/-inf, which folds to +/-0) for DIV.
bool IsValidFp32SinCosFreq(const std::vector<float>& freq, bool is_div);

// Lowers a `GraphFloat32` `fp32_sin_cos` node into `model_builder`.
absl::Status CreateFp32SinCosFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder);

// Lowers an `IrModel` `fp32_sin_cos` op into `model_builder`.
absl::Status CreateFp32SinCosFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& op, ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FP32_SIN_COS_KERNEL_H_
