// Copyright 2026 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_ML_DRIFT_CUSTOM_OP_REGISTRY_BRIDGE_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_ML_DRIFT_CUSTOM_OP_REGISTRY_BRIDGE_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/op_attrs.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"

// Connects a MlDriftCustomOpRegistry to the IrModel pipeline of the delegate.

namespace litert::ml_drift {

// The attribute stored on an IrOp that was converted from a node of a
// registered custom operator. The op selector recognizes such an op by this
// type, not by its name, so a registered name cannot shadow another op.
// The name of an IrOp that was converted from a registered custom operator is
// this prefix followed by the registered name. The prefix keeps the name apart
// from the names of built-in IR operations, which some graph passes match on.
inline constexpr char kRegisteredCustomOpNamePrefix[] = "registered_custom_op.";

struct RegisteredMlDriftCustomOp {
  // Owned by the registry, which outlives the delegate.
  const MlDriftCustomOpRegistry::Entry* entry = nullptr;
  ::ml_drift::OpAttrs attrs;
};

// Adds a parser to `parsers` for each operator in `registry`.
//
// A registered operator replaces the delegate's own implementation of the same
// name. That covers the parsers already in `parsers`, which is reported in the
// log, and the custom and composite operators that the IrModel builder handles
// by name, because the builder looks in `parsers` first.
// Does nothing if `registry` is nullptr.
void AddMlDriftCustomOpParsers(const MlDriftCustomOpRegistry* registry,
                               ir::CustomIrOpMap* parsers);

// Builds the kernels of a registered custom operator into `model_builder`.
absl::Status BuildRegisteredMlDriftCustomOp(
    const RegisteredMlDriftCustomOp& custom_op,
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_ML_DRIFT_CUSTOM_OP_REGISTRY_BRIDGE_H_
