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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSED_NORM_KERNELS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSED_NORM_KERNELS_H_

#include <set>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

// Matches and fuses Q/K/V head-norm (+ optional RoPE, scalar Mul, trailing
// Cast/QDQ, and layout Reshape/Transpose) subgraphs starting at the
// `[1, 1, T, H * D] -> [1, T, H, D]` Reshape node into a single GPU dispatch.
//
// Returns OK and inserts all consumed node IDs into `*new_consumed_nodes` on
// match; returns non-OK with zero side effects on `model_builder` otherwise.
absl::Status TryFusedNormRope(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const ::ml_drift::GpuInfo& gpu_info, const ::ml_drift::GraphFloat32& graph,
    ::ml_drift::NodeId first_node_id,
    const std::set<::ml_drift::NodeId>& consumed_nodes,
    std::set<::ml_drift::NodeId>* new_consumed_nodes,
    ::ml_drift::GpuModelBuilder* model_builder);

absl::Status TryFusedNormRopeFromIrModel(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const ::ml_drift::GpuInfo& gpu_info,
    const ::ml_drift::ir::IrModel& ir_model,
    ::ml_drift::ir::IrOpId first_op_id,
    const absl::flat_hash_set<::ml_drift::ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<::ml_drift::ir::IrOpId>* new_consumed_ops,
    ::ml_drift::GpuModelBuilder* model_builder);

// Matches and fuses transformer layer residual boundaries:
//   Cast(F16->F32) -> RmsNorm1 -> Cast(F32->F16) -> Add(residual)
//     -> [Mul(skip_scale)] -> res_out
//     -> Cast(F16->F32) -> RmsNorm2 -> Cast(F32->F16) -> [Cast(F16->F32)] ->
//     [QDQ*] -> norm_out
// into a single register-resident GPU dispatch (1 or 2 outputs depending on
// whether `res_out` has remaining consumers or is a graph output).
//
// Returns OK and inserts all consumed node IDs into `*new_consumed_nodes` on
// match; returns non-OK with zero side effects on `model_builder` otherwise.
absl::Status TryFusedPostNormResidualPreNorm(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const ::ml_drift::GpuInfo& gpu_info, const ::ml_drift::GraphFloat32& graph,
    ::ml_drift::NodeId first_node_id,
    const std::set<::ml_drift::NodeId>& consumed_nodes,
    std::set<::ml_drift::NodeId>* new_consumed_nodes,
    ::ml_drift::GpuModelBuilder* model_builder);

absl::Status TryFusedPostNormResidualPreNormFromIrModel(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const ::ml_drift::GpuInfo& gpu_info,
    const ::ml_drift::ir::IrModel& ir_model,
    ::ml_drift::ir::IrOpId first_op_id,
    const absl::flat_hash_set<::ml_drift::ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<::ml_drift::ir::IrOpId>* new_consumed_ops,
    ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSED_NORM_KERNELS_H_
