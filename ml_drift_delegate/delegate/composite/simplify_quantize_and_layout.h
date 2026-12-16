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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SIMPLIFY_QUANTIZE_AND_LAYOUT_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SIMPLIFY_QUANTIZE_AND_LAYOUT_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

// Simplifies redundant QuantizeAndDequantize ops and layout-only chains:
//   1. Removes QuantizeAndDequantize ops whose input already lies on the exact
//      same (min, max, scale) grid (propagating across value-preserving unary
//      layout ops: Copy, Reshape, Slice, Transpose).
//   2. Rewrites unit-axis-only 4D Transpose ops into Reshape, merges
//      consecutive 4D Reshapes, and removes identity Reshapes exposed after
//      QuantizeAndDequantize removal.
//   3. Sinks standalone QuantizeAndDequantize ops that cannot fuse upstream
//      (graph inputs, multi-consumer tensors, or SDPA composite outputs) past a
//      single-consumer Reshape, Transpose, or Slice so ML Drift can fuse them.
absl::Status SimplifyQuantizeAndLayout(::ml_drift::GraphFloat32* graph);

namespace ir {

absl::Status SimplifyQuantizeAndLayout(::ml_drift::ir::IrModel* model);

}  // namespace ir
}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SIMPLIFY_QUANTIZE_AND_LAYOUT_H_
