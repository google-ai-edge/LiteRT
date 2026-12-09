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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_HC_OPS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_HC_OPS_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/model.h"  // from @ml_drift

namespace ml_drift::ir {
class IrModel;
}  // namespace ml_drift::ir

namespace litert::ml_drift {

// Fuses Qwen4 Hyper-Connection (HC) residual mixer subgraphs on GraphFloat32:
//   1. `odml.hc_norm`: grouped RMSNorm + reshape + per-stream scale + reshape
//   2. `odml.hc_scaled_swish_slice`: [slice] -> [scalar mul] -> sigmoid -> mul
//   3. `odml.hc_mix_mean`: sigmoid -> mul -> reshape -> mean -> [reshape]
//   4. `odml.hc_inject_add`: slice -> sigmoid -> mul(gate_scale) -> reshape ->
//                            [reshape(sub)] -> mul -> add
//   5. `odml.hc_inject_add_norm`: fuses adjacent `odml.hc_inject_add` ->
//                                 `odml.hc_norm` into one two-output dispatch.
absl::Status FuseHcOps(::ml_drift::GraphFloat32* graph);

namespace ir {

// Fuses Qwen4 Hyper-Connection (HC) residual mixer subgraphs on IrModel.
absl::Status FuseHcOps(::ml_drift::ir::IrModel* model);

}  // namespace ir

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_HC_OPS_H_
