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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_DEDUPLICATE_KRONECKER_ROTATIONS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_DEDUPLICATE_KRONECKER_ROTATIONS_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

// Common-subexpression elimination (CSE) for `odml.kronecker_rotation` nodes in
// `GraphFloat32`. When multiple sibling projections (e.g., Q/K/V, GDN
// in_proj_*, or shared-expert gate/up) apply identical Kronecker rotation
// matrices `(inner_size, outer_size, inner_weights, outer_weights)` to the same
// source tensor, rewires all duplicate consumers to the first canonical rotated
// output and removes the redundant rotation nodes.
absl::Status DeduplicateKroneckerRotations(::ml_drift::GraphFloat32* graph);

namespace ir {

// `IrModel` counterpart of `DeduplicateKroneckerRotations`.
absl::Status DeduplicateKroneckerRotations(::ml_drift::ir::IrModel* model);

}  // namespace ir
}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_DEDUPLICATE_KRONECKER_ROTATIONS_H_
