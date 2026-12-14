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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_UP_MEAN_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_UP_MEAN_H_

#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

inline bool SupportsHcUpMean(bool enabled, const ::ml_drift::GpuInfo* gpu) {
  return enabled && gpu && gpu->IsApiMetal() && gpu->IsApple() &&
         gpu->apple_info.IsMSeries() && gpu->GetMaxWorkGroupSizeForX() >= 4 &&
         gpu->GetMaxWorkGroupSizeForY() >= 2 &&
         gpu->GetMaxWorkGroupTotalSize() >=
             (gpu->GetComputeUnitsCount() >= 16 ? 256 : 128);
}

// Registered constant bindings. Their backing can overlap any externally
// supplied writer; the registered object alone proves no such disjointness.
using HcSharedConstants =
    decltype(::ml_drift::CreateGpuModelInfo::external_immutable_tensors);

bool IsHcSiteSeed(const ::ml_drift::GraphFloat32& graph,
                  const ::ml_drift::Node& node);
bool MayFoldHcSites(const ::ml_drift::GraphFloat32& graph,
                    absl::Span<const ::ml_drift::NodeId> seeds,
                    const ::ml_drift::CreateGpuModelInfo& info);
// A negative result is a construction error. Discard the entire model.
int FoldHcSites(const ::ml_drift::GraphFloat32& graph,
                const ::ml_drift::CreateGpuModelInfo& info,
                const ::ml_drift::GpuInfo& gpu,
                absl::Span<const ::ml_drift::NodeId> seeds,
                ::ml_drift::GpuModel* model,
                const HcSharedConstants& shared = {});

}  // namespace litert::ml_drift
#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_UP_MEAN_H_
