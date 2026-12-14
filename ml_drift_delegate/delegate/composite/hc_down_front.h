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

#ifndef LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_DOWN_FRONT_H_
#define LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_DOWN_FRONT_H_

#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift

namespace litert::ml_drift {

// The HC down-side front end of a single decode token: the gate reshape and
// residual update (when present), the RMS normalization of the four residual
// rows and the flat scale that feeds the down projection. The seed is the RMS
// node. Seeds of the up/mean fold can share the same list; they never match.
bool IsHcDownFrontSeed(const ::ml_drift::GraphFloat32& graph,
                       const ::ml_drift::Node& node);
bool MayFoldHcDownFront(const ::ml_drift::GraphFloat32& graph,
                        absl::Span<const ::ml_drift::NodeId> seeds,
                        const ::ml_drift::CreateGpuModelInfo& info);
// Runs on the lowered model, after FoldHcSites when both are enabled.
// Returns the number of merged sites. A negative result is a construction
// error. Discard the entire model.
int FoldHcDownFront(const ::ml_drift::GraphFloat32& graph,
                    const ::ml_drift::CreateGpuModelInfo& info,
                    const ::ml_drift::GpuInfo& gpu,
                    absl::Span<const ::ml_drift::NodeId> seeds,
                    ::ml_drift::GpuModel* model);

}  // namespace litert::ml_drift
#endif  // LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_DOWN_FRONT_H_
