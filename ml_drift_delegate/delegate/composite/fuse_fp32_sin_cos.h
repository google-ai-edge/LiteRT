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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_FP32_SIN_COS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_FP32_SIN_COS_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

// Fuses decomposed integer-position rotary angle trig chains
// (`INT -> [RESHAPE] -> CAST(F32) -> [RESHAPE] -> MUL/DIV(const freq) ->
// [RESHAPE / self-CONCAT / scalar MUL or DIV] -> SIN/COS`) into `fp32_sin_cos`
// ops.
//
// Under default FP16 GPU activations, ML Drift downcasts intermediate FP32
// tensors to FP16, which rounds integer positions above 2048 (2^11) and
// degrades large-angle trig precision. Fusing the chain evaluates the cast,
// frequency scaling, range reduction, and sin/cos in FP32 directly from the
// integer positions, converting only the [-1, 1] results to the target dtype.
absl::Status FuseFp32SinCos(::ml_drift::GraphFloat32* graph);

namespace ir {

// `IrModel` counterpart of `FuseFp32SinCos`.
absl::Status FuseFp32SinCos(::ml_drift::ir::IrModel* model);

}  // namespace ir
}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_FP32_SIN_COS_H_
