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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_CHANNEL_GROUP_MEAN_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_CHANNEL_GROUP_MEAN_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

// Type of the node that FuseChannelGroupMean creates.
inline constexpr char kChannelGroupMeanType[] = "litert.channel_group_mean";

struct ChannelGroupMeanAttributes {
  // The input has `groups` times as many channels as the output. Output
  // channel c is the mean of input channels c + g * C for g in [0, groups),
  // where C is the output channel count.
  int groups = 1;
};

// Rewrites
//   x [1, H, W, G * C] -> RESHAPE -> [1, H * W, G, C] -> MEAN over the G axis
//     -> [1, H * W, 1, C] -> RESHAPE -> out [1, H, W, C]
// into one kChannelGroupMeanType node that reads x and writes out, for 2 to 7
// groups. The reshapes are real copies in the GPU tensor layout, so this
// removes two dispatches and one full read and write of x (one dispatch when
// the second reshape is absent because MEAN's output already has out's shape,
// as with a single row). The [1, H * W, G, C] value must be neither a graph
// output nor a variable input, and the second reshape is folded in only when
// MEAN's output and out are neither. The pattern appears when a model averages
// several streams that sit side by side in the channel axis (for example the
// hyper-connection streams of Qwen4, twice per layer).
absl::Status FuseChannelGroupMean(::ml_drift::GraphFloat32* graph);

// Creates the GPU operation of a kChannelGroupMeanType node.
absl::Status CreateChannelGroupMeanFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_CHANNEL_GROUP_MEAN_H_
