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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_ROTATED_JOIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_ROTATED_JOIN_H_

// Pure host predicates (no TensorRT/CUDA dependency) recognizing projection
// tensors produced by odml.rotated_linear composites — directly or through a
// last-axis CONCATENATION of odml.rotated_linear composites — so
// FindFusedGatedDeltaBlocks can join them for FusedGatedDeltaBlockPlugin while
// leaving plain FULLY_CONNECTED pairs on the grouped GEMV path unchanged.

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_op.h"

namespace litert::nvidia {

namespace gated_delta_rotated_join_internal {

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16;
}

inline std::optional<std::vector<int32_t>> PositiveStaticRank3Dims(
    const litert::compiler::Tensor& tensor) {
  if (tensor.HasWeights() || !IsFloatLike(tensor.ElementType())) {
    return std::nullopt;
  }
  const auto type = tensor.RankedTensorType();
  if (!type) return std::nullopt;
  const auto dims = type->Layout().Dimensions();
  if (dims.size() != 3 || dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0) {
    return std::nullopt;
  }
  return std::vector<int32_t>{dims[0], dims[1], dims[2]};
}

inline bool IsSingleConsumer(
    const litert::compiler::Tensor& tensor,
    const std::unordered_set<LiteRtTensor>* graph_outputs) {
  if (graph_outputs != nullptr && graph_outputs->count(tensor.Get()) != 0) {
    return false;
  }
  return tensor.Uses().size() == 1;
}

inline bool IsRotatedLinearComposite(const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeShloComposite) return false;
  const LiteRtCompilerContext* ctx = op.ctx();
  if (ctx == nullptr ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_shlo_composite_op_name)) {
    return false;
  }
  const char* name = nullptr;
  if (ctx->get_shlo_composite_op_name(op.Get(), &name) != kLiteRtStatusOk ||
      name == nullptr) {
    return false;
  }
  return std::strcmp(name, kRotatedLinearCompositeName) == 0;
}

}  // namespace gated_delta_rotated_join_internal

// Returns true iff `tensor` is a single-consumer rank-3 float tensor produced
// directly by an `odml.rotated_linear` composite (any weight dtype).
inline bool IsSingleRotatedLinearProjection(
    const litert::compiler::Tensor& tensor,
    const std::unordered_set<LiteRtTensor>* graph_outputs = nullptr) {
  using namespace gated_delta_rotated_join_internal;
  if (!PositiveStaticRank3Dims(tensor).has_value() ||
      !IsSingleConsumer(tensor, graph_outputs)) {
    return false;
  }
  const auto def = tensor.GetDefiningOp();
  if (!def || !IsRotatedLinearComposite(*def)) return false;
  return def->Outputs().size() == 1 && def->Outputs()[0].Get() == tensor.Get();
}

// Returns true iff `tensor` is a single-consumer rank-3 float tensor produced
// either directly by one `odml.rotated_linear` composite or by a last-axis
// `CONCATENATION` (axis 2 or -1, fused activation NONE, >= 2 inputs) whose
// inputs are all single-consumer `odml.rotated_linear` composites with matching
// leading dimensions. Plain `FULLY_CONNECTED` ops never match.
inline bool IsRotatedLinearProjection(
    const litert::compiler::Tensor& tensor,
    const std::unordered_set<LiteRtTensor>* graph_outputs = nullptr) {
  using namespace gated_delta_rotated_join_internal;
  if (IsSingleRotatedLinearProjection(tensor, graph_outputs)) return true;

  const auto out_dims = PositiveStaticRank3Dims(tensor);
  if (!out_dims.has_value() || !IsSingleConsumer(tensor, graph_outputs)) {
    return false;
  }
  const auto def = tensor.GetDefiningOp();
  if (!def || def->Code() != kLiteRtOpCodeTflConcatenation ||
      def->Inputs().size() < 2 || def->Outputs().size() != 1 ||
      def->Outputs()[0].Get() != tensor.Get()) {
    return false;
  }
  const LiteRtCompilerContext* ctx = def->ctx();
  if (ctx == nullptr) return false;
  int32_t axis = 0;
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                          get_concatenation_axis_option) ||
      ctx->get_concatenation_axis_option(def->Get(), &axis) !=
          kLiteRtStatusOk ||
      (axis != 2 && axis != -1)) {
    return false;
  }
  uint32_t activation = litert::kActivationFunctionTypeNone;
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                          get_concatenation_fused_activation_option) ||
      ctx->get_concatenation_fused_activation_option(def->Get(), &activation) !=
          kLiteRtStatusOk ||
      activation != litert::kActivationFunctionTypeNone) {
    return false;
  }

  int64_t width_sum = 0;
  for (const auto& piece : def->Inputs()) {
    if (!IsSingleRotatedLinearProjection(piece, graph_outputs)) return false;
    const auto pdims = PositiveStaticRank3Dims(piece);
    if (!pdims.has_value() || (*pdims)[0] != (*out_dims)[0] ||
        (*pdims)[1] != (*out_dims)[1]) {
      return false;
    }
    if (width_sum > std::numeric_limits<int64_t>::max() - (*pdims)[2]) {
      return false;
    }
    width_sum += (*pdims)[2];
  }
  return width_sum == static_cast<int64_t>((*out_dims)[2]);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_ROTATED_JOIN_H_
