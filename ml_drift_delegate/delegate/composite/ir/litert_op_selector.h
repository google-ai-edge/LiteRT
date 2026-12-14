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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_IR_LITERT_OP_SELECTOR_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_IR_LITERT_OP_SELECTOR_H_

#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/ir_model_util.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"
#include "tflite/c/common.h"

namespace litert::ml_drift::ir {

class LiteRtOpSelector : public ::ml_drift::ir::IrModelOpSelector {
 public:
  LiteRtOpSelector() = default;
  explicit LiteRtOpSelector(const ::ml_drift::CreateGpuModelInfo* create_info,
                            const ::ml_drift::GpuInfo* gpu_info);
  ~LiteRtOpSelector() override = default;

  absl::Status GPUOperationFromNode(
      const ::ml_drift::OperationDef& op_def,
      const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
      const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
      const ::ml_drift::ir::IrOp& op,
      ::ml_drift::GpuModelBuilder* model_builder) override;

  absl::Status GPUSubgraphFromIrModel(
      const ::ml_drift::ir::IrModel& ir_model,
      ::ml_drift::ir::IrOpId first_op_id,
      const absl::flat_hash_set<::ml_drift::ir::IrOpId>& consumed_ops,
      absl::flat_hash_set<::ml_drift::ir::IrOpId>* new_consumed_ops,
      ::ml_drift::GpuModelBuilder* model_builder) override;

 private:
  // If `tensor` does not have BUFFER storage type, creates a new tensor with
  // BUFFER storage type and records the replacement in `replaced_tensors_`.
  // When `copy_from_original` is true (used for input param tensors), emits a
  // Copy from the original tensor to the new BUFFER tensor so existing
  // producers and non-BUFFER consumers of the original tensor remain intact.
  // When `copy_from_original` is false (used for output tensors of ops like
  // `add_values_to_cache`), no Copy is emitted because the op itself produces
  // the tensor directly into the new BUFFER tensor.
  void TensorToBuffer(const ::ml_drift::ir::IrTensor& tensor,
                      bool copy_from_original,
                      ::ml_drift::GpuModelBuilder* model_builder);

  // Promotes `inputs[param_index]` (if `param_index >= 0`) to BUFFER storage
  // and returns a copy of `inputs` with any tensors present in
  // `replaced_tensors_` (such as the promoted param tensor or intermediate KV
  // cache outputs from `add_values_to_cache`) substituted with their BUFFER
  // replacements.
  std::vector<const ::ml_drift::ir::IrTensor*> ResolveInputsWithBufferParam(
      int param_index,
      const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
      ::ml_drift::GpuModelBuilder* model_builder);

 protected:
  ::ml_drift::CreateGpuModelInfo create_info_;
  ::ml_drift::GpuInfo gpu_info_;

 private:
  // Stores replaced tensors if they require different tensor descriptors than
  // the original tensors.
  absl::flat_hash_map<::ml_drift::ir::IrTensorId,
                      std::unique_ptr<::ml_drift::ir::IrTensor>>
      replaced_tensors_;
};

class MetalMoeOpSelector final : public LiteRtOpSelector {
 public:
  MetalMoeOpSelector(const ::ml_drift::CreateGpuModelInfo* info,
                     const ::ml_drift::GpuInfo* gpu,
                     const TfLiteContext* context = nullptr);
  const MetalMoeSelection& selection() const { return selection_; }
  absl::Status GPUOperationFromNode(
      const ::ml_drift::OperationDef& op_def,
      const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
      const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
      const ::ml_drift::ir::IrOp& op,
      ::ml_drift::GpuModelBuilder* model_builder) override;

  absl::Status GPUSubgraphFromIrModel(
      const ::ml_drift::ir::IrModel& ir_model,
      ::ml_drift::ir::IrOpId first_op_id,
      const absl::flat_hash_set<::ml_drift::ir::IrOpId>& consumed_ops,
      absl::flat_hash_set<::ml_drift::ir::IrOpId>* new_consumed_ops,
      ::ml_drift::GpuModelBuilder* model_builder) override;

 private:
  const TfLiteContext* context_;
  std::optional<std::set<::ml_drift::ValueId>> external_destinations_;
  MetalMoeSelection selection_;
};

}  // namespace litert::ml_drift::ir

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_IR_LITERT_OP_SELECTOR_H_
