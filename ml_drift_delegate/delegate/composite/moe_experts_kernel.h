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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_EXPERTS_KERNEL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_EXPERTS_KERNEL_H_

#include <set>
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "tflite/c/common.h"

namespace litert::ml_drift {

struct SharedExpert;

struct MetalMoeSelection {
  using FcFactory = decltype(&::ml_drift::CreateFullyConnectedWeightsBatchIds);
  FcFactory create_fc = ::ml_drift::CreateFullyConnectedWeightsBatchIds;
  int routed = 0;
  int folded = 0;
  int router_folded = 0;
};

bool MightSelectMoeDecode(const ::ml_drift::GraphFloat32& graph,
                          const TfLiteContext& context,
                          const ::ml_drift::CreateGpuModelInfo& info);
bool MightSelectMoeDecode(const ::ml_drift::ir::IrModel& model,
                          const TfLiteContext& context,
                          const ::ml_drift::CreateGpuModelInfo& info);

// Includes external destinations reachable by linking a consumer into decode.
std::set<::ml_drift::ValueId> MoeExternalDestinations(
    const ::ml_drift::GraphFloat32& graph,
    const ::ml_drift::CreateGpuModelInfo& info);
std::set<::ml_drift::ValueId> MoeExternalDestinations(
    const ::ml_drift::ir::IrModel& graph,
    const ::ml_drift::CreateGpuModelInfo& info);

bool IsDecodeMetalDevice(const ::ml_drift::GpuInfo& gpu, int routes);

// Returns the scale block width in channels, or zero for a partial slice.
int MoeDecodeBlockSize(int input, int blocks_per_row);

inline constexpr char kMoeDecodePipelineLimit[] =
    "type.googleapis.com/litert.MoeDecodePipelineLimit";

// Runs synchronous Metal initialization and preserves a decode tuning error.
absl::Status WithMoeDecodeTuningStatus(
    absl::FunctionRef<absl::Status()> initialize);

absl::Status CreateMoeExpertsFromNode(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder,
    const SharedExpert* shared = nullptr, bool probe_decode = false,
    const std::set<::ml_drift::ValueId>* external_destinations = nullptr,
    MetalMoeSelection* selection = nullptr,
    const TfLiteContext* context = nullptr);

absl::Status CreateMoeExpertsFromIrOp(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder,
    const std::set<::ml_drift::ValueId>* external_destinations = nullptr,
    MetalMoeSelection* selection = nullptr,
    const TfLiteContext* context = nullptr);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_EXPERTS_KERNEL_H_
