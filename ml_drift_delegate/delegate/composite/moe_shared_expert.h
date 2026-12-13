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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_SHARED_EXPERT_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_SHARED_EXPERT_H_

#include <optional>
#include <set>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "tflite/c/common.h"

namespace litert::ml_drift {

struct MetalMoeSelection;

struct SharedProjection {
  ::ml_drift::GpuModelBuilder::TensorHandle weights, scale;
  ::ml_drift::OHWI shape;
  int rows;  // Reduction width of the standalone dense FC.
  // Affine INT8 FCs bind the parser's per-output zero points.
  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> zero_point;
};

struct SharedExpert {
  SharedProjection gate_up, down;
  ::ml_drift::GpuModelBuilder::TensorHandle row;
  enum class AddInput { kNeither, kWeighted, kRouted };
  AddInput linked_add_input;
  bool scalar_first;
  bool row_first;
  int shared_block;
  const ::ml_drift::Node* moe;
  std::vector<::ml_drift::Value*> moe_inputs;
  ::ml_drift::NodeId add;
  std::set<::ml_drift::NodeId> replaced;
};

std::optional<SharedExpert> MatchSharedExpert(
    const ::ml_drift::GraphFloat32& graph, ::ml_drift::NodeId first,
    const std::set<::ml_drift::NodeId>& consumed, const TfLiteContext* context,
    const std::set<::ml_drift::ValueId>& external_destinations,
    const ::ml_drift::CreateGpuModelInfo& info,
    ::ml_drift::GpuModelBuilder* builder,
    const std::set<::ml_drift::ValueId>* shared_ids,
    const absl::flat_hash_map<int, int>* fc_weights,
    MetalMoeSelection* selection, std::set<::ml_drift::NodeId>* stock_nodes);

std::string SharedCombineCode(const SharedExpert& expert);

void BindSharedProjection(::ml_drift::GPUOperation* op,
                          const SharedProjection& projection);

// Called inside MAIN_FUNCTION before any routed early return. All workgroup
// barriers are reached uniformly, including those for partially filled tiles.
void AddSharedGateCode(const SharedExpert& expert, int routes,
                       int routed_slices, ::ml_drift::int3 group, int block,
                       ::ml_drift::CalculationsPrecision precision,
                       ::ml_drift::GPUOperation* op);
// The dense pass writes whole subtiles, so a tile must be a multiple of the
// subtile that fits the workgroup.
bool SharedTileFits(const SharedProjection& projection, int tile, int threads);
std::string SharedDownCode(const SharedExpert& expert, int tile,
                           ::ml_drift::int3 group, int block,
                           ::ml_drift::CalculationsPrecision precision);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_SHARED_EXPERT_H_
