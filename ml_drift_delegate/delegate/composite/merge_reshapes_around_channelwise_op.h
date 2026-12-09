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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MERGE_RESHAPES_AROUND_CHANNELWISE_OP_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MERGE_RESHAPES_AROUND_CHANNELWISE_OP_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

// Rewrites
//   x -> RESHAPE(r1) -> y -> ADD/SUB/MUL/DIV with a per-channel constant -> z
//     -> RESHAPE(r2) -> out
// into
//   x -> RESHAPE(to out's shape) -> y' -> the same op -> out
// when r2 keeps the channel count (so every element keeps its channel index and
// the per-channel constant applies unchanged), the channels fill whole slices
// of 4, y and z each have a single consumer, and none of y, z and out is a
// graph output or a variable input. This removes one reshape dispatch. The
// pattern appears when a model flattens a [tokens, streams, hidden] tensor,
// scales it by a [1, C] weight and reshapes it to [1, tokens, C] (for example
// the hyper-connection norms of Qwen4, twice per layer). The general reshape
// merge in ML Drift does not see these reshapes as consecutive because of the
// op between them.
absl::Status MergeReshapesAroundChannelwiseOp(::ml_drift::GraphFloat32* graph);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MERGE_RESHAPES_AROUND_CHANNELWISE_OP_H_
