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

#ifndef LITERT_ML_DRIFT_DELEGATE_DELEGATE_COMPOSITE_DECODE_RESHAPES_H_
#define LITERT_ML_DRIFT_DELEGATE_DELEGATE_COMPOSITE_DECODE_RESHAPES_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift

namespace litert::ml_drift {

inline constexpr char kDirectTopKOutputsType[] = "litert.direct_topk_outputs";
inline constexpr char kStreamGateMulType[] = "litert.stream_gate_mul";
inline constexpr char kReshapedChannelSliceType[] =
    "litert.reshaped_channel_slice";

// Fold single-row channel-to-width reshapes into a broadcast multiply
// (one scalar per stream) or a preceding aligned contiguous channel slice.
// Avoid the identity output reshapes introduced by single-row top-8 lowering.
absl::Status FuseDecodeReshapes(::ml_drift::GraphFloat32* graph);

absl::Status CreateDirectTopKOutputsFromNode(
    const ::ml_drift::GpuInfo& gpu_info, const ::ml_drift::OperationDef& op_def,
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    ::ml_drift::GpuModelBuilder* model_builder);

absl::Status CreateStreamGateMulFromNode(
    const ::ml_drift::OperationDef& op_def,
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder);

absl::Status CreateReshapedChannelSliceFromNode(
    const ::ml_drift::OperationDef& op_def,
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // LITERT_ML_DRIFT_DELEGATE_DELEGATE_COMPOSITE_DECODE_RESHAPES_H_
