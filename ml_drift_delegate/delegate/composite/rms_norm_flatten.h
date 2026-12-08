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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_RMS_NORM_FLATTEN_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_RMS_NORM_FLATTEN_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

inline constexpr char kRmsNormFlattenType[] = "litert.rms_norm_flatten";

// Rewrites
//   x [.., G, C] -> RMS_NORM over C -> m -> RESHAPE -> out [.., G * C]
// into one kRmsNormFlattenType node that reads x and writes out, when the
// reshape only merges the group axis (width) into the channels and keeps the
// rows, m has a single consumer, and neither m nor out is a graph output or a
// variable input. The reshape is a real copy in the GPU tensor layout, so this
// removes a dispatch and a full read and write of m. The node
// keeps the RmsNormAttributes. The pattern appears when a model normalizes
// several streams separately and then flattens them for one matmul (for
// example the hyper-connection norms of Qwen4, twice per layer).
absl::Status FuseRmsNormFlatten(::ml_drift::GraphFloat32* graph);

// Builds the kernel of a kRmsNormFlattenType node: the RMS normalization of
// each row of C channels, written at channel g * C + c of the output row, then
// the norm's scale and bias as linked elementwise ops (tiled G times).
absl::Status CreateRmsNormFlattenFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_RMS_NORM_FLATTEN_H_
