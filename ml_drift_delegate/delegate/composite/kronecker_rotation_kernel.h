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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_KRONECKER_ROTATION_KERNEL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_KRONECKER_ROTATION_KERNEL_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift

namespace litert::ml_drift {

// Operation type of a Kronecker channel rotation `Y = rot_outer @ X @
// rot_inner^T` (or 1-stage `Y = X @ rot_inner^T` when `outer_weights` is
// empty), where the `C` channels of a tensor are viewed as
// `X[outer_size, inner_size]` (row-major, `C == outer_size * inner_size`).
// Reads and writes the tensor in its original `[..., C]` shape so no `Reshape`
// or `Transpose` is needed around it, and fuses both stages into a single GPU
// dispatch via threadgroup shared memory whenever supported by the device.
inline constexpr absl::string_view kKroneckerRotationType =
    "odml.kronecker_rotation";

struct KroneckerRotationAttributes {
  int inner_size = 0;
  int outer_size = 0;
  // Row-major `[inner_size, inner_size]` inner rotation matrix,
  // `inner_weights[row * inner_size + col]` (required).
  std::vector<float> inner_weights;
  // Optional row-major `[outer_size, outer_size]` outer rotation matrix,
  // `outer_weights[row * outer_size + col]`. Empty for a 1-stage rotation.
  std::vector<float> outer_weights;
};

// Whether the rotation can run on a tensor of `shape` as Kronecker rotation
// kernel(s). A block of `inner_size` channels must start on a slice boundary,
// and the outer stage, if present, reads its weights 4 blocks at a time. `B`,
// `H` and `W` must be positive and `B * H * W` must fit in `int`.
bool IsKroneckerRotationSupported(const ::ml_drift::BHWC& shape, int inner_size,
                                  int outer_size, bool has_outer_stage);

// Whether the rotation of a tensor of `shape` should be lowered to the
// Kronecker rotation kernel(s) instead of the generic `Reshape -> FC ->
// Transpose -> FC -> Transpose -> Reshape` chain.
bool ShouldUseKroneckerRotationKernels(const ::ml_drift::BHWC& shape,
                                       int inner_size, int outer_size,
                                       bool has_outer_stage);

// Adds the Kronecker rotation (fused 1-dispatch when `outer_weights` is
// non-empty and fits device workgroup/shared-memory limits, 1-stage inner
// kernel when `outer_weights` is empty, or 2-stage fallback for very large
// `outer_size`) on `src` and returns the rotated tensor with the shape and
// type of `src`. Returns an error if `src` is not a float32 or float16 tensor
// for which `IsKroneckerRotationSupported` holds, or if the device cannot
// launch enough work groups for it.
absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> AddKroneckerRotation(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& src,
    const KroneckerRotationAttributes& attr);

absl::Status CreateKroneckerRotationFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder);

absl::Status CreateKroneckerRotationFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& op, ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_KRONECKER_ROTATION_KERNEL_H_
