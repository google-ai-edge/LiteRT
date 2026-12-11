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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_GENERIC_KRONECKER_ROTATIONS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_GENERIC_KRONECKER_ROTATIONS_H_

#include <cstdint>
#include <functional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

using ExternalWeightBytesReader =
    std::function<absl::Span<const uint8_t>(int tflite_tensor_id)>;

// Matches generic 2-stage Kronecker channel rotation subgraphs:
//   Reshape([B, H, W, m*d] -> [b0, h0, m, d])
//   -> Linear_d(d -> d, no bias)
//   -> Transpose(0, 1, 3, 2)
//   -> Linear_m(m -> m, no bias)
//   -> Transpose(0, 1, 3, 2)
//   -> Reshape([b0, h0, m, d] -> [B, H, W, m*d])
// (such as unmerged MoE input rotations exported as standard TFLite ops) and
// replaces them with a single `odml.kronecker_rotation` op when supported.
// Running this pass before `DeduplicateKroneckerRotations` also allows
// identical generic rotations to be deduplicated with sibling
// `odml.rotated_linear` rotations on the same activation tensor.
absl::Status FuseGenericKroneckerRotations(
    ::ml_drift::GraphFloat32* graph, TfLiteContext* tflite_context = nullptr,
    SharedConstTensorsMap* shared_tensors = nullptr,
    const ExternalWeightBytesReader& read_external_weight_bytes = nullptr);

namespace ir {

// `IrModel` counterpart of `FuseGenericKroneckerRotations`.
absl::Status FuseGenericKroneckerRotations(
    ::ml_drift::ir::IrModel* model, TfLiteContext* tflite_context = nullptr,
    SharedConstTensorsMap* shared_tensors = nullptr,
    const ExternalWeightBytesReader& read_external_weight_bytes = nullptr);

}  // namespace ir
}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_FUSE_GENERIC_KRONECKER_ROTATIONS_H_
