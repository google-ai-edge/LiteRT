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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_OUTER_PRODUCT_ADD_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_OUTER_PRODUCT_ADD_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

inline constexpr char kOuterProductAddType[] = "litert.outer_product_add";

// Rewrites
//   x [1, T, C] -> RESHAPE -> [T, 1, C] --.
//                                          MUL -> [T, S, C] -> ADD(h) -> out
//   g [1, T, S] -> RESHAPE -> [T, S, 1] --'
// (h and out [T, S, C]) into one kOuterProductAddType node that reads h, x and
// g and writes out[t, s, c] = h[t, s, c] + x[t, c] * g[t, s]. In the GPU
// tensor layout the two reshapes move the rows from width to batch, so each is
// a real copy; the fused node reads x and g where they are and removes both
// copies and their dispatches. The reshaped values and the MUL output must
// have one consumer each, these and out must be neither graph outputs nor
// variable inputs, h, x and g must be made by nodes of the graph and not be
// exported, all values must have one float type and C must fill whole slices
// of 4. The pattern appears where a model adds a token's output to
// several residual streams with a weight per stream (for example the
// hyper-connection inject of Qwen4, twice per layer).
absl::Status FuseOuterProductAdd(::ml_drift::GraphFloat32* graph);

// Builds the kernel of a kOuterProductAddType node with inputs h, x and g (in
// this order). It multiplies and adds in the tensors' type, as the MUL and the
// linked ADD it replaces do.
absl::Status CreateOuterProductAddFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_OUTER_PRODUCT_ADD_H_
