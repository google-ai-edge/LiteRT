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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_VISION_POOLING_OPS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_VISION_POOLING_OPS_H_

#include <string>
#include <unordered_set>

#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/compiler/qsa_position_preamble.h"

namespace litert::nvidia {

// A vision encoder that pools image patches by their (x, y) coordinates.
// Require the two-input signature: other encoders also take positions_xy
// but have an additional input and should keep their existing partitions.
inline bool IsPatchPositionVisionGraph(
    const litert::compiler::Subgraph& graph) {
  using qsa_position_preamble_internal::HasSignatureKey;
  using qsa_position_preamble_internal::IsFloatLike;
  const auto inputs = graph.Inputs();
  if (inputs.size() != 2) return false;
  for (const auto& input : inputs) {
    if (input.HasWeights() || input.QTypeId() != kLiteRtQuantizationNone) {
      return false;
    }
  }
  const int image = IsFloatLike(inputs[0].ElementType()) ? 0 : 1;
  const auto& images = inputs[image];
  const auto& positions = inputs[1 - image];
  if (!IsFloatLike(images.ElementType()) ||
      positions.ElementType() != litert::ElementType::Int32 ||
      !HasSignatureKey(std::string(images.Name()), "images") ||
      !HasSignatureKey(std::string(positions.Name()), "positions_xy")) {
    return false;
  }
  const auto image_type = images.RankedTensorType();
  const auto position_type = positions.RankedTensorType();
  if (!image_type || !position_type) return false;
  const auto patches = image_type->Layout().Dimensions();
  const auto xy = position_type->Layout().Dimensions();
  return patches.size() == 3 && xy.size() == 3 && patches[0] > 0 &&
         patches[1] > 0 && patches[2] > 0 && xy[0] == patches[0] &&
         xy[1] == patches[1] && xy[2] == 2;
}

inline bool IsBoolLogicalNot(const litert::compiler::Op& op) {
  return op.Code() == kLiteRtOpCodeTflLogicalNot && op.Inputs().size() == 1 &&
         op.Outputs().size() == 1 &&
         op.Inputs()[0].ElementType() == litert::ElementType::Bool &&
         op.Outputs()[0].ElementType() == litert::ElementType::Bool;
}

inline bool IsBoolReduceAny(const litert::compiler::Op& op) {
  return op.Code() == kLiteRtOpCodeTflReduceAny && op.Inputs().size() == 2 &&
         op.Outputs().size() == 1 &&
         op.Inputs()[0].ElementType() == litert::ElementType::Bool &&
         op.Outputs()[0].ElementType() == litert::ElementType::Bool;
}

// The integer divisions that group the patches and the masks of the patches
// and pooled tokens. The builder still checks support for each individual op.
inline std::unordered_set<LiteRtOp> VisionPoolingOps(
    const litert::compiler::Subgraph& graph) {
  std::unordered_set<LiteRtOp> pooling;
  if (!IsPatchPositionVisionGraph(graph)) return pooling;
  for (const auto& op : graph.Ops()) {
    if (IsInt32Select(op) || IsInt32Sign(op) || IsBoolLogicalNot(op) ||
        IsBoolReduceAny(op)) {
      pooling.insert(op.Get());
    }
  }
  return pooling;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_VISION_POOLING_OPS_H_
