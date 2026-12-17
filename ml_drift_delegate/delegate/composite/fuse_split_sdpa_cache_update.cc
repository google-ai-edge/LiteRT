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

#include "ml_drift_delegate/delegate/composite/fuse_split_sdpa_cache_update.h"

#include <any>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/fused_sdpa_cache_update_parser.h"
#include "ml_drift_delegate/delegate/composite/graph_transform_utils.h"
#include "ml_drift_delegate/delegate/composite/runtime_batched_matmul_parser.h"

namespace litert::ml_drift {
namespace {

constexpr float kExpectedMaskFillValue = -10000.0f;
constexpr float kMaskFillTolerance = 1.0f;
// Softmax infinite-float capping clamps to +/- kMaxHalf (65504) or +/- FLT_MAX.
constexpr float kMinFloatCapMagnitude = ::ml_drift::kMaxHalf - 1.0f;
// Parameter channel index holding the aligned active-token bound set by
// `RuntimeBatchedMatMulOperationParser`.
constexpr int kExpectedActiveTokensAlignedParamIndex = 2;

// Returns true iff `(min_cap, max_cap)` is a symmetric finite float-capping
// pair (`[-cap, +cap]`) with `cap >= kMinFloatCapMagnitude`.
bool IsValidFloatCapPair(float min_cap, float max_cap) {
  return std::isfinite(min_cap) && std::isfinite(max_cap) &&
         min_cap >= kMinFloatCapMagnitude &&
         std::abs(max_cap + min_cap) <= 1e-3f * min_cap;
}

// Returns true iff `value` matches the `-10000.0f` mask fill value emitted by
// `fused_sdpa_cache_update_kernel.cc`.
bool IsMaskFillNeg10000(float value) {
  return std::isfinite(value) &&
         std::abs(value - kExpectedMaskFillValue) <= kMaskFillTolerance;
}

// Returns true iff `runtime_check` has no runtime channel bounds configured.
bool HasEmptyRuntimeCheck(const ::ml_drift::RuntimeCheckParams& runtime_check) {
  return !runtime_check.src_start_ch_index.has_value() &&
         !runtime_check.src_end_ch_index.has_value() &&
         !runtime_check.dst_start_ch_index.has_value() &&
         !runtime_check.dst_end_ch_index.has_value();
}

// Returns true iff `attr_any` holds a float external-weights
// `RuntimeBatchedMatMulAttributes` eligible for fusion into
// `fused_sdpa_cache_update`:
// - Unquantized float external weights (`IsFloatType`, no `scale`).
// - Exact aligned-active-tokens parameter index (`2`) on `src_end_ch_index`
//   (V-cache, `is_src == true`) or `dst_end_ch_index` (K-cache, `false`), with
//   the other bound unset.
// - Weight layout and `OHWI` shape matching the hardcoded layouts in
//   `fused_sdpa_cache_update_kernel.cc` (`kOSpatialIOGroupI4O4` for V-cache,
//   `kOSpatialIOGroupO4I4` for K-cache).
bool MatchesFloatKvCacheRuntimeBmmAttr(const std::any& attr_any, bool is_src,
                                       int heads, int cache_size,
                                       int head_dim) {
  const auto* attr = std::any_cast<RuntimeBatchedMatMulAttributes>(&attr_any);
  if (attr == nullptr || !attr->external_weights.has_value() ||
      attr->scale.has_value()) {
    return false;
  }
  const ExternalWeightsAttributes& ext = *attr->external_weights;
  if (!::ml_drift::IsFloatType(ext.desc.type)) {
    return false;
  }
  if (is_src) {
    return attr->runtime_check.src_end_ch_index ==
               kExpectedActiveTokensAlignedParamIndex &&
           !attr->runtime_check.dst_end_ch_index.has_value() &&
           ext.desc.layout == ::ml_drift::WeightsLayout::kOSpatialIOGroupI4O4 &&
           ext.weights_shape ==
               ::ml_drift::OHWI(head_dim, heads, 1, cache_size);
  }
  return attr->runtime_check.dst_end_ch_index ==
             kExpectedActiveTokensAlignedParamIndex &&
         !attr->runtime_check.src_end_ch_index.has_value() &&
         ext.desc.layout == ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4 &&
         ext.weights_shape == ::ml_drift::OHWI(cache_size, heads, 1, head_dim);
}

// Returns true iff `attr_any` holds an unquantized float ring-buffer
// `AddValuesToCacheAttributes` whose cache dimensions, parameter indices, and
// K/V update timestamp axes match the fused ring-cache writer contract.
bool MatchesRingBufferCacheUpdateAttrForFusion(const std::any& attr_any,
                                               int heads, int cache_size,
                                               int head_dim,
                                               int expected_v_update_ts_idx) {
  const auto* attr = std::any_cast<AddValuesToCacheAttributes>(&attr_any);
  if (attr == nullptr) {
    return false;
  }
  return attr->kv_cache_batch_size == heads && attr->cache_size == cache_size &&
         attr->head_size == head_dim && attr->is_ring_buffer.value_or(false) &&
         attr->kv_cache_dtype == ::ml_drift::DataType::kUnknown &&
         !attr->scale_k.has_value() && !attr->scale_v.has_value() &&
         attr->token_index_offset_param_idx == 0 &&
         attr->active_tokens_param_idx == 1 && attr->k_cache_ts_idx == 2 &&
         attr->v_cache_ts_idx == 3 && attr->k_update_ts_idx == 2 &&
         attr->v_update_ts_idx == expected_v_update_ts_idx;
}

// ============================================================================
// Graph traits unifying read-only matching across GraphFloat32 and IrModel
// ============================================================================

struct GraphFloat32Traits {
  using Graph = ::ml_drift::GraphFloat32;
  using NodeHandle = ::ml_drift::Node*;
  using NodeId = ::ml_drift::NodeId;
  using TensorHandle = ::ml_drift::Value*;
  using TensorId = ::ml_drift::ValueId;

  static constexpr TensorHandle kNullTensor = nullptr;

  static bool IsValidTensor(const Graph* /*graph*/, TensorHandle tensor) {
    return tensor != nullptr;
  }
  static TensorId GetTensorId(TensorHandle tensor) { return tensor->id; }
  static NodeId GetNodeId(NodeHandle node) { return node->id; }
  static absl::string_view GetOpType(NodeHandle node) {
    return node->operation.type;
  }
  static const std::any& GetOpAttr(NodeHandle node) {
    return node->operation.attributes;
  }
  static NodeHandle FindProducer(const Graph* graph, TensorHandle tensor) {
    return tensor != nullptr ? graph->FindProducer(tensor->id) : nullptr;
  }
  static std::vector<TensorHandle> FindInputs(const Graph* graph,
                                              NodeHandle node) {
    return graph->FindInputs(node->id);
  }
  static std::vector<TensorHandle> FindOutputs(const Graph* graph,
                                               NodeHandle node) {
    return graph->FindOutputs(node->id);
  }
  static std::vector<NodeHandle> FindConsumers(const Graph* graph,
                                               TensorHandle tensor) {
    return tensor != nullptr ? graph->FindConsumers(tensor->id)
                             : std::vector<NodeHandle>{};
  }
  static size_t ConsumerCount(const Graph* graph, TensorHandle tensor) {
    return tensor != nullptr ? graph->FindConsumers(tensor->id).size() : 0;
  }
  static bool IsGraphInput(const Graph* graph, TensorHandle tensor) {
    return tensor != nullptr && graph->IsGraphInput(tensor->id);
  }
  static std::optional<::ml_drift::BHWC> GetShape4D(const Graph* /*graph*/,
                                                    TensorHandle tensor) {
    if (tensor == nullptr) {
      return std::nullopt;
    }
    return tensor->tensor.shape;
  }
  static ::ml_drift::DataType GetDataType(const Graph* /*graph*/,
                                          TensorHandle tensor) {
    return tensor != nullptr ? tensor->tensor.type
                             : ::ml_drift::DataType::kUnknown;
  }
  static bool HasQuantParams(const Graph* /*graph*/, TensorHandle tensor) {
    return tensor != nullptr && tensor->quant_params.has_value();
  }
  static int GetTfLiteTensorId(const Graph* /*graph*/, TensorHandle tensor) {
    return tensor != nullptr ? tensor->tensor.ref : -1;
  }
  static TensorHandle PeelCopy(const Graph* graph, TensorHandle tensor) {
    return ::litert::ml_drift::PeelCopy(graph, tensor);
  }
  static bool IsSingleUseInternal(
      const Graph* graph, TensorHandle tensor,
      const absl::flat_hash_set<TensorId>& orig_outputs) {
    return ::litert::ml_drift::IsSingleUseInternal(graph, tensor, orig_outputs);
  }
  static TensorHandle MatchElementwiseIntConst(const Graph* graph,
                                               NodeHandle node,
                                               ::ml_drift::OperationType op,
                                               int expected,
                                               bool require_first_runtime) {
    return ::litert::ml_drift::MatchElementwiseIntConst(
        graph, node, op, expected, require_first_runtime);
  }
};

struct IrModelTraits {
  using Graph = ::ml_drift::ir::IrModel;
  using NodeHandle = ::ml_drift::ir::IrOp*;
  using NodeId = ::ml_drift::ir::IrOpId;
  using TensorHandle = ::ml_drift::ir::IrTensorId;
  using TensorId = ::ml_drift::ir::IrTensorId;

  static constexpr TensorHandle kNullTensor =
      std::numeric_limits<TensorHandle>::max();

  static bool IsValidTensor(const Graph* model, TensorHandle tensor) {
    return tensor != kNullTensor && model->tensor(tensor) != nullptr;
  }
  static TensorId GetTensorId(TensorHandle tensor) { return tensor; }
  static NodeId GetNodeId(NodeHandle node) { return node->id; }
  static absl::string_view GetOpType(NodeHandle node) { return node->name; }
  static const std::any& GetOpAttr(NodeHandle node) { return node->attr; }
  static NodeHandle FindProducer(const Graph* model, TensorHandle tensor) {
    return IsValidTensor(model, tensor) ? model->FindProducer(tensor) : nullptr;
  }
  static const std::vector<TensorHandle>& FindInputs(const Graph* /*model*/,
                                                     NodeHandle node) {
    return node->inputs;
  }
  static const std::vector<TensorHandle>& FindOutputs(const Graph* /*model*/,
                                                      NodeHandle node) {
    return node->outputs;
  }
  static std::vector<NodeHandle> FindConsumers(const Graph* model,
                                               TensorHandle tensor) {
    return IsValidTensor(model, tensor) ? model->FindConsumers(tensor)
                                        : std::vector<NodeHandle>{};
  }
  static size_t ConsumerCount(const Graph* model, TensorHandle tensor) {
    const ::ml_drift::ir::IrTensor* t =
        IsValidTensor(model, tensor) ? model->tensor(tensor) : nullptr;
    return t != nullptr ? t->consumers.size() : 0;
  }
  static bool IsGraphInput(const Graph* model, TensorHandle tensor) {
    return IsValidTensor(model, tensor) && model->IsGraphInput(tensor);
  }
  static std::optional<::ml_drift::BHWC> GetShape4D(const Graph* model,
                                                    TensorHandle tensor) {
    const ::ml_drift::ir::IrTensor* t =
        IsValidTensor(model, tensor) ? model->tensor(tensor) : nullptr;
    if (t == nullptr || t->desc.GetBHWDCShape().d != 1) {
      return std::nullopt;
    }
    return t->desc.GetBHWCShape();
  }
  static ::ml_drift::DataType GetDataType(const Graph* model,
                                          TensorHandle tensor) {
    const ::ml_drift::ir::IrTensor* t =
        IsValidTensor(model, tensor) ? model->tensor(tensor) : nullptr;
    return t != nullptr ? t->desc.GetDataType()
                        : ::ml_drift::DataType::kUnknown;
  }
  static bool HasQuantParams(const Graph* model, TensorHandle tensor) {
    const ::ml_drift::ir::IrTensor* t =
        IsValidTensor(model, tensor) ? model->tensor(tensor) : nullptr;
    return t != nullptr && t->quant_params.has_value();
  }
  static int GetTfLiteTensorId(const Graph* model, TensorHandle tensor) {
    const ::ml_drift::ir::IrTensor* t =
        IsValidTensor(model, tensor) ? model->tensor(tensor) : nullptr;
    return t != nullptr ? t->buffer_source.tensor_id : -1;
  }
  static TensorHandle PeelCopy(const Graph* model, TensorHandle tensor) {
    return IsValidTensor(model, tensor)
               ? ::litert::ml_drift::ir::PeelCopy(model, tensor)
               : kNullTensor;
  }
  static bool IsSingleUseInternal(
      const Graph* model, TensorHandle tensor,
      const absl::flat_hash_set<TensorId>& orig_outputs) {
    return IsValidTensor(model, tensor) &&
           ::litert::ml_drift::ir::IsSingleUseInternal(model, tensor,
                                                       orig_outputs);
  }
  static TensorHandle MatchElementwiseIntConst(const Graph* model,
                                               NodeHandle node,
                                               ::ml_drift::OperationType op,
                                               int expected,
                                               bool require_first_runtime) {
    std::optional<TensorHandle> matched =
        ::litert::ml_drift::ir::MatchElementwiseIntConst(
            model, node, op, expected, require_first_runtime);
    return matched.value_or(kNullTensor);
  }
};

// ============================================================================
// Shared read-only subgraph matchers
// ============================================================================

// Returns true iff `tensor` is an unquantized 4D tensor of float dtype.
template <typename Traits>
bool IsUnquantizedFloatTensor(const typename Traits::Graph* graph,
                              typename Traits::TensorHandle tensor) {
  return Traits::IsValidTensor(graph, tensor) &&
         !Traits::HasQuantParams(graph, tensor) &&
         ::ml_drift::IsFloatType(Traits::GetDataType(graph, tensor)) &&
         Traits::GetShape4D(graph, tensor).has_value();
}

// Returns true iff `tensor` is a valid unquantized 4D tensor with exact `dtype`
// and `expected_shape`.
template <typename Traits>
bool HasExactUnquantizedTypeAndShape(const typename Traits::Graph* graph,
                                     typename Traits::TensorHandle tensor,
                                     ::ml_drift::DataType dtype,
                                     const ::ml_drift::BHWC& expected_shape) {
  if (!Traits::IsValidTensor(graph, tensor) ||
      Traits::HasQuantParams(graph, tensor) ||
      Traits::GetDataType(graph, tensor) != dtype) {
    return false;
  }
  std::optional<::ml_drift::BHWC> shape = Traits::GetShape4D(graph, tensor);
  return shape.has_value() && *shape == expected_shape;
}

// Returns true iff `tensor` is eligible as a `kBuffer`-backed KV cache tensor
// under `is_buffer_storage_tensor` (when non-null).
template <typename Traits>
bool IsBufferBackedCacheTensor(
    const typename Traits::Graph* graph, typename Traits::TensorHandle tensor,
    const IsBufferStorageTensorFn& is_buffer_storage_tensor) {
  if (!is_buffer_storage_tensor) {
    return true;
  }
  const int tflite_id = Traits::GetTfLiteTensorId(graph, tensor);
  return tflite_id >= 0 && is_buffer_storage_tensor(tflite_id);
}

// Unwraps a `g`-way width concatenation repeating the same `[1, 1, t,
// expected_c]` mask slice (or peels copies directly when `g == 1`).
template <typename Traits>
typename Traits::TensorHandle UnwrapRepeatedMaskRows(
    const typename Traits::Graph* graph, typename Traits::TensorHandle value,
    int g, int t, int expected_c, const CommonOpNames& op_names) {
  if (!Traits::IsValidTensor(graph, value)) {
    return Traits::kNullTensor;
  }
  if (g == 1) {
    return Traits::PeelCopy(graph, value);
  }
  typename Traits::NodeHandle rep_node = Traits::FindProducer(graph, value);
  if (rep_node == nullptr || Traits::GetOpType(rep_node) != op_names.concat ||
      !IsConcatOnAxis(Traits::GetOpAttr(rep_node), ::ml_drift::Axis::kWidth)) {
    return Traits::kNullTensor;
  }
  const auto rep_ins = Traits::FindInputs(graph, rep_node);
  if (static_cast<int>(rep_ins.size()) != g) {
    return Traits::kNullTensor;
  }
  typename Traits::TensorHandle base = Traits::PeelCopy(graph, rep_ins[0]);
  std::optional<::ml_drift::BHWC> base_shape = Traits::GetShape4D(graph, base);
  if (!Traits::IsValidTensor(graph, base) || !base_shape.has_value() ||
      *base_shape != ::ml_drift::BHWC(1, 1, t, expected_c)) {
    return Traits::kNullTensor;
  }
  for (int i = 1; i < g; ++i) {
    if (Traits::PeelCopy(graph, rep_ins[i]) != base) {
      return Traits::kNullTensor;
    }
  }
  return base;
}

// Extracts the original unrepeated `[1, 1, t, w + t]` bool mask from `mask_all`
// `[1, 1, g * t, w + t]`. Supports direct row repetition (`concat_W`), split
// past/new repetition (`concat_C(repeat(slice_past), repeat(slice_new))`), and
// unrepeated `g == 1` masks.
template <typename Traits>
typename Traits::TensorHandle MatchOriginalMask(
    const typename Traits::Graph* graph, typename Traits::TensorHandle mask_all,
    int g, int t, int w, const CommonOpNames& op_names) {
  if (!HasExactUnquantizedTypeAndShape<Traits>(
          graph, mask_all, ::ml_drift::DataType::kBool,
          ::ml_drift::BHWC(1, 1, g * t, w + t))) {
    return Traits::kNullTensor;
  }

  // Direct row repeat without past/new split: concat_W([mask_raw] * g).
  if (g > 1) {
    typename Traits::TensorHandle direct =
        UnwrapRepeatedMaskRows<Traits>(graph, mask_all, g, t, w + t, op_names);
    if (HasExactUnquantizedTypeAndShape<Traits>(
            graph, direct, ::ml_drift::DataType::kBool,
            ::ml_drift::BHWC(1, 1, t, w + t))) {
      return direct;
    }
  }

  typename Traits::NodeHandle concat_node =
      Traits::FindProducer(graph, mask_all);
  if (concat_node != nullptr &&
      Traits::GetOpType(concat_node) == op_names.concat &&
      IsConcatOnAxis(Traits::GetOpAttr(concat_node),
                     ::ml_drift::Axis::kChannels)) {
    const auto c_ins = Traits::FindInputs(graph, concat_node);
    if (c_ins.size() == 2) {
      typename Traits::TensorHandle m_past =
          UnwrapRepeatedMaskRows<Traits>(graph, c_ins[0], g, t, w, op_names);
      typename Traits::TensorHandle m_new =
          UnwrapRepeatedMaskRows<Traits>(graph, c_ins[1], g, t, t, op_names);
      if (Traits::IsValidTensor(graph, m_past) &&
          Traits::IsValidTensor(graph, m_new)) {
        typename Traits::NodeHandle sp = Traits::FindProducer(graph, m_past);
        typename Traits::NodeHandle sn = Traits::FindProducer(graph, m_new);
        if (sp != nullptr && sn != nullptr &&
            Traits::GetOpType(sp) == op_names.slice &&
            Traits::GetOpType(sn) == op_names.slice &&
            IsUnitStrideSlice(Traits::GetOpAttr(sp),
                              ::ml_drift::BHWC(0, 0, 0, 0),
                              ::ml_drift::BHWC(1, 1, t, w)) &&
            IsUnitStrideSlice(Traits::GetOpAttr(sn),
                              ::ml_drift::BHWC(0, 0, 0, w),
                              ::ml_drift::BHWC(1, 1, t, w + t))) {
          const auto sp_ins = Traits::FindInputs(graph, sp);
          const auto sn_ins = Traits::FindInputs(graph, sn);
          if (sp_ins.size() == 1 && sn_ins.size() == 1 &&
              sp_ins[0] == sn_ins[0] &&
              HasExactUnquantizedTypeAndShape<Traits>(
                  graph, sp_ins[0], ::ml_drift::DataType::kBool,
                  ::ml_drift::BHWC(1, 1, t, w + t))) {
            return sp_ins[0];
          }
        }
      }
    }
  }

  return g == 1 ? mask_all : Traits::kNullTensor;
}

template <typename Traits>
struct MatchedParam {
  typename Traits::TensorHandle param_raw = Traits::kNullTensor;
  typename Traits::TensorHandle param_src = Traits::kNullTensor;
  typename Traits::TensorHandle offset_val = Traits::kNullTensor;
};

// Returns true iff `tensor` is an unquantized 4D int32 parameter tensor with
// shape `[1, 1, 1, c]` and `c >= min_channels`.
template <typename Traits>
bool IsValidRawParamTensor(const typename Traits::Graph* graph,
                           typename Traits::TensorHandle tensor,
                           int min_channels) {
  if (!Traits::IsValidTensor(graph, tensor) ||
      Traits::HasQuantParams(graph, tensor) ||
      Traits::GetDataType(graph, tensor) != ::ml_drift::DataType::kInt32) {
    return false;
  }
  std::optional<::ml_drift::BHWC> shape = Traits::GetShape4D(graph, tensor);
  return shape.has_value() && shape->b == 1 && shape->h == 1 && shape->w == 1 &&
         shape->c >= min_channels;
}

// Recovers the raw runtime parameter tensor (`param_raw[0] = start`,
// `param_raw[1] = end`) from
// `param_past = concat_C(start % w, min(start, w), min(start, w), rest)`.
template <typename Traits>
std::optional<MatchedParam<Traits>> MatchOriginalParam(
    const typename Traits::Graph* graph,
    typename Traits::TensorHandle param_past, int w,
    const CommonOpNames& op_names) {
  if (!HasExactUnquantizedTypeAndShape<Traits>(graph, param_past,
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 7))) {
    return std::nullopt;
  }
  typename Traits::NodeHandle concat_node =
      Traits::FindProducer(graph, param_past);
  if (concat_node == nullptr ||
      Traits::GetOpType(concat_node) != op_names.concat ||
      !IsConcatOnAxis(Traits::GetOpAttr(concat_node),
                      ::ml_drift::Axis::kChannels)) {
    return std::nullopt;
  }
  const auto ins = Traits::FindInputs(graph, concat_node);
  if (ins.size() < 4) {
    return std::nullopt;
  }
  // Verify scalar channel-1 shapes on inputs 0..2 so `param_past[2]` aligns
  // with `kExpectedActiveTokensAlignedParamIndex`.
  if (!HasExactUnquantizedTypeAndShape<Traits>(graph, ins[0],
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 1)) ||
      !HasExactUnquantizedTypeAndShape<Traits>(graph, ins[1],
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 1)) ||
      !HasExactUnquantizedTypeAndShape<Traits>(graph, ins[2],
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 1))) {
    return std::nullopt;
  }

  typename Traits::TensorHandle offset_val = Traits::PeelCopy(graph, ins[0]);
  typename Traits::TensorHandle active0 = Traits::PeelCopy(graph, ins[1]);
  typename Traits::TensorHandle active1 = Traits::PeelCopy(graph, ins[2]);
  if (!Traits::IsValidTensor(graph, offset_val) ||
      !Traits::IsValidTensor(graph, active0) || active0 != active1) {
    return std::nullopt;
  }

  typename Traits::TensorHandle mod_in = Traits::MatchElementwiseIntConst(
      graph, Traits::FindProducer(graph, offset_val),
      ::ml_drift::OperationType::kFloorMod, w, /*require_first_runtime=*/true);
  typename Traits::TensorHandle min_in = Traits::MatchElementwiseIntConst(
      graph, Traits::FindProducer(graph, active0),
      ::ml_drift::OperationType::kMinimum, w, /*require_first_runtime=*/false);
  if (!Traits::IsValidTensor(graph, mod_in) ||
      !Traits::IsValidTensor(graph, min_in)) {
    return std::nullopt;
  }
  typename Traits::TensorHandle start_slice = Traits::PeelCopy(graph, mod_in);
  if (!Traits::IsValidTensor(graph, start_slice) ||
      start_slice != Traits::PeelCopy(graph, min_in)) {
    return std::nullopt;
  }

  typename Traits::NodeHandle slice_start =
      Traits::FindProducer(graph, start_slice);
  if (slice_start == nullptr ||
      Traits::GetOpType(slice_start) != op_names.slice ||
      !IsUnitStrideSlice(Traits::GetOpAttr(slice_start),
                         ::ml_drift::BHWC(0, 0, 0, 0),
                         ::ml_drift::BHWC(1, 1, 1, 1))) {
    return std::nullopt;
  }
  const auto slice_start_ins = Traits::FindInputs(graph, slice_start);
  if (slice_start_ins.size() != 1) {
    return std::nullopt;
  }
  typename Traits::TensorHandle param_src =
      Traits::PeelCopy(graph, slice_start_ins[0]);
  if (!Traits::IsValidTensor(graph, param_src)) {
    return std::nullopt;
  }
  typename Traits::TensorHandle param_raw = param_src;

  // Step through an optional channel-concat rewrite
  // `concat([param_raw[..., :3], update_length, param_raw[..., 4:]])` emitted
  // by `exportable_module.py` when slices were not folded through it.
  if (typename Traits::NodeHandle concat_prod =
          Traits::FindProducer(graph, param_raw);
      concat_prod != nullptr &&
      Traits::GetOpType(concat_prod) == op_names.concat &&
      IsConcatOnAxis(Traits::GetOpAttr(concat_prod),
                     ::ml_drift::Axis::kChannels)) {
    const auto concat_ins = Traits::FindInputs(graph, concat_prod);
    if (!concat_ins.empty()) {
      typename Traits::TensorHandle concat_in0 =
          Traits::PeelCopy(graph, concat_ins[0]);
      if (IsValidRawParamTensor<Traits>(graph, concat_in0,
                                        /*min_channels=*/2)) {
        param_raw = concat_in0;
      }
    }
  }

  // Step through an optional prefix slice `param_raw[..., 0:k]` (e.g. 0:3)
  // only when the outer tensor also satisfies the `[1, 1, 1, >=2]` int32
  // parameter tensor contract.
  if (typename Traits::NodeHandle src_prod =
          Traits::FindProducer(graph, param_raw);
      src_prod != nullptr && Traits::GetOpType(src_prod) == op_names.slice) {
    const auto* slice_attr = std::any_cast<::ml_drift::SliceAttributes>(
        &Traits::GetOpAttr(src_prod));
    const auto outer_ins = Traits::FindInputs(graph, src_prod);
    if (slice_attr != nullptr && outer_ins.size() == 1 &&
        slice_attr->starts == ::ml_drift::BHWC(0, 0, 0, 0) &&
        slice_attr->strides == ::ml_drift::BHWC(1, 1, 1, 1) &&
        slice_attr->ends.b == 1 && slice_attr->ends.h == 1 &&
        slice_attr->ends.w == 1 && slice_attr->ends.c >= 2) {
      typename Traits::TensorHandle outer_in0 =
          Traits::PeelCopy(graph, outer_ins[0]);
      if (IsValidRawParamTensor<Traits>(graph, outer_in0,
                                        /*min_channels=*/2)) {
        param_raw = outer_in0;
      }
    }
  }

  if (!IsValidRawParamTensor<Traits>(graph, param_raw, /*min_channels=*/2)) {
    return std::nullopt;
  }
  return MatchedParam<Traits>{
      .param_raw = param_raw,
      .param_src = param_src,
      .offset_val = offset_val,
  };
}

// Returns true iff `tensor` is a unit-stride single-channel slice
// `param[channel : channel + 1]` rooted at `matched_param.param_raw`,
// `matched_param.param_src`, or a prefix slice `param_raw[0 : k]` (`k > ch`).
template <typename Traits>
bool IsParamChannelSlice(const typename Traits::Graph* graph,
                         typename Traits::TensorHandle tensor,
                         const MatchedParam<Traits>& matched_param, int channel,
                         const CommonOpNames& op_names) {
  typename Traits::TensorHandle peeled = Traits::PeelCopy(graph, tensor);
  if (!Traits::IsValidTensor(graph, peeled)) {
    return false;
  }
  typename Traits::NodeHandle slice_node = Traits::FindProducer(graph, peeled);
  if (slice_node == nullptr ||
      Traits::GetOpType(slice_node) != op_names.slice ||
      !IsUnitStrideSlice(Traits::GetOpAttr(slice_node),
                         ::ml_drift::BHWC(0, 0, 0, channel),
                         ::ml_drift::BHWC(1, 1, 1, channel + 1))) {
    return false;
  }
  const auto slice_ins = Traits::FindInputs(graph, slice_node);
  if (slice_ins.size() != 1) {
    return false;
  }
  typename Traits::TensorHandle src = Traits::PeelCopy(graph, slice_ins[0]);
  if (src == matched_param.param_raw || src == matched_param.param_src) {
    return true;
  }
  typename Traits::NodeHandle src_prod = Traits::FindProducer(graph, src);
  if (src_prod != nullptr && Traits::GetOpType(src_prod) == op_names.slice) {
    const auto* slice_attr = std::any_cast<::ml_drift::SliceAttributes>(
        &Traits::GetOpAttr(src_prod));
    const auto outer_ins = Traits::FindInputs(graph, src_prod);
    if (slice_attr != nullptr && outer_ins.size() == 1 &&
        slice_attr->starts == ::ml_drift::BHWC(0, 0, 0, 0) &&
        slice_attr->strides == ::ml_drift::BHWC(1, 1, 1, 1) &&
        slice_attr->ends.b == 1 && slice_attr->ends.h == 1 &&
        slice_attr->ends.w == 1 && slice_attr->ends.c > channel &&
        Traits::PeelCopy(graph, outer_ins[0]) == matched_param.param_raw) {
      return true;
    }
  }
  return false;
}

// Returns true iff `tensor` computes `param_raw[1:2] - param_raw[0:1]`, which
// `exportable_module.py` writes into `param_upd[3]` (`update_length`).
template <typename Traits>
bool IsComputedUpdateLength(const typename Traits::Graph* graph,
                            typename Traits::TensorHandle tensor,
                            const MatchedParam<Traits>& matched_param,
                            const CommonOpNames& op_names) {
  typename Traits::TensorHandle peeled = Traits::PeelCopy(graph, tensor);
  if (!HasExactUnquantizedTypeAndShape<Traits>(graph, peeled,
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 1))) {
    return false;
  }
  typename Traits::NodeHandle sub_node = Traits::FindProducer(graph, peeled);
  if (sub_node == nullptr || Traits::GetOpType(sub_node) != op_names.sub) {
    return false;
  }
  if (const auto* elem_attr = std::any_cast<::ml_drift::ElementwiseAttributes>(
          &Traits::GetOpAttr(sub_node));
      elem_attr != nullptr && elem_attr->runtime_tensor_is_second) {
    return false;
  }
  const auto sub_ins = Traits::FindInputs(graph, sub_node);
  return sub_ins.size() == 2 &&
         IsParamChannelSlice<Traits>(graph, sub_ins[0], matched_param,
                                     /*channel=*/1, op_names) &&
         IsParamChannelSlice<Traits>(graph, sub_ins[1], matched_param,
                                     /*channel=*/0, op_names);
}

// Returns true iff `upd_rest` (`[1, 1, 1, 4]` int32, occupying channels 3..6 of
// `param_upd`) provides a valid `update_length` at channel 0 (`param_upd[3]`):
// - Direct `Slice(param_raw, 3:7)` (relies on runtime contract
//   `param_raw[3] == clamp(param_raw[1] - param_raw[0], 0, new_len)`).
// - Folded `Concat([param[1:2] - param[0:1], suffix_3], axis=C)` emitted when
//   XLA folds `rewritten[3:7]`.
// - Unfolded `Slice(rewritten, 3:7)` where `rewritten` is a channel concat
//   placing `param[1:2] - param[0:1]` at channel 3.
template <typename Traits>
bool IsValidUpdateParamRest(const typename Traits::Graph* graph,
                            typename Traits::TensorHandle upd_rest,
                            const MatchedParam<Traits>& matched_param,
                            const CommonOpNames& op_names) {
  typename Traits::TensorHandle peeled = Traits::PeelCopy(graph, upd_rest);
  if (!Traits::IsValidTensor(graph, peeled)) {
    return false;
  }
  typename Traits::NodeHandle prod = Traits::FindProducer(graph, peeled);
  if (prod == nullptr) {
    return false;
  }
  if (Traits::GetOpType(prod) == op_names.concat &&
      IsConcatOnAxis(Traits::GetOpAttr(prod), ::ml_drift::Axis::kChannels)) {
    const auto concat_ins = Traits::FindInputs(graph, prod);
    return !concat_ins.empty() &&
           IsComputedUpdateLength<Traits>(graph, concat_ins[0], matched_param,
                                          op_names);
  }
  if (Traits::GetOpType(prod) == op_names.slice &&
      IsUnitStrideSlice(Traits::GetOpAttr(prod), ::ml_drift::BHWC(0, 0, 0, 3),
                        ::ml_drift::BHWC(1, 1, 1, 7))) {
    const auto rest_ins = Traits::FindInputs(graph, prod);
    if (rest_ins.size() != 1) {
      return false;
    }
    typename Traits::TensorHandle src = Traits::PeelCopy(graph, rest_ins[0]);
    // Check unfolded `Slice(Concat([prefix_3, update_length, suffix_3]), 3:7)`
    // before the `src == param_raw` short-circuit: if `param_src` is a
    // `kChannels` `kConcat` whose first input has `c == 1`,
    // `MatchOriginalParam` leaves `param_raw == param_src`, so channel 3 must
    // still be validated via `IsComputedUpdateLength`.
    typename Traits::NodeHandle src_prod = Traits::FindProducer(graph, src);
    if (src_prod != nullptr && Traits::GetOpType(src_prod) == op_names.concat &&
        IsConcatOnAxis(Traits::GetOpAttr(src_prod),
                       ::ml_drift::Axis::kChannels)) {
      int ch_offset = 0;
      for (typename Traits::TensorHandle c_in :
           Traits::FindInputs(graph, src_prod)) {
        std::optional<::ml_drift::BHWC> s = Traits::GetShape4D(graph, c_in);
        if (!s.has_value() || s->c <= 0) {
          return false;
        }
        if (ch_offset == 3) {
          return IsComputedUpdateLength<Traits>(graph, c_in, matched_param,
                                                op_names);
        }
        ch_offset += s->c;
        if (ch_offset > 3) {
          return false;
        }
      }
      return false;
    }
    if (src == matched_param.param_raw) {
      return true;
    }
  }
  return false;
}

// Verifies that `param_upd` is built from the same `offset_val`,
// `min(param[1:2], w)`, a 1-channel slot at `ins[2]` (preserving channel-3
// alignment for `update_length`), and a valid `update_length` at channel 3
// (either computed in-graph as `param[1:2] - param[0:1]` or sliced from
// `param_raw[3:7]`).
//
// Runtime invariant relied upon by `fused_sdpa_cache_update_kernel.cc`:
// `add_values_to_cache` in ring-buffer mode bounds writes using `param_upd[3]`
// (`update_length`), whereas the fused kernel computes
// `valid = clamp(param_raw[1] - param_raw[0], 0, new_len)`. When `param_upd[3]`
// is computed as `param[1:2] - param[0:1]` (standard `exportable_module.py`
// export) this matches directly; when sliced from `param_raw[3:7]` it relies on
// the caller's contract that
// `param_raw[3] == clamp(param_raw[1] - param_raw[0], 0, new_len)`.
template <typename Traits>
bool MatchesUpdateParam(const typename Traits::Graph* graph,
                        typename Traits::TensorHandle param_upd,
                        const MatchedParam<Traits>& matched_param, int w,
                        const CommonOpNames& op_names) {
  if (!HasExactUnquantizedTypeAndShape<Traits>(graph, param_upd,
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 7))) {
    return false;
  }
  typename Traits::NodeHandle concat_node =
      Traits::FindProducer(graph, param_upd);
  if (concat_node == nullptr ||
      Traits::GetOpType(concat_node) != op_names.concat ||
      !IsConcatOnAxis(Traits::GetOpAttr(concat_node),
                      ::ml_drift::Axis::kChannels)) {
    return false;
  }
  const auto ins = Traits::FindInputs(graph, concat_node);
  if (ins.size() != 4 && ins.size() != 5) {
    return false;
  }
  if (Traits::PeelCopy(graph, ins[0]) != matched_param.offset_val) {
    return false;
  }
  // Confirm `ins[1]` and `ins[2]` are single-channel tensors so `ins[3]` starts
  // cleanly at `param_upd[3]`.
  if (!HasExactUnquantizedTypeAndShape<Traits>(graph, ins[1],
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 1)) ||
      !HasExactUnquantizedTypeAndShape<Traits>(graph, ins[2],
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 1))) {
    return false;
  }

  typename Traits::TensorHandle active_val = Traits::PeelCopy(graph, ins[1]);
  if (!Traits::IsValidTensor(graph, active_val)) {
    return false;
  }
  typename Traits::TensorHandle min_in = Traits::MatchElementwiseIntConst(
      graph, Traits::FindProducer(graph, active_val),
      ::ml_drift::OperationType::kMinimum, w, /*require_first_runtime=*/false);
  if (!Traits::IsValidTensor(graph, min_in) ||
      !IsParamChannelSlice<Traits>(graph, min_in, matched_param, /*channel=*/1,
                                   op_names)) {
    return false;
  }

  if (ins.size() == 5) {
    return IsComputedUpdateLength<Traits>(graph, ins[3], matched_param,
                                          op_names) &&
           HasExactUnquantizedTypeAndShape<Traits>(
               graph, ins[4], ::ml_drift::DataType::kInt32,
               ::ml_drift::BHWC(1, 1, 1, 3));
  }
  if (!HasExactUnquantizedTypeAndShape<Traits>(graph, ins[3],
                                               ::ml_drift::DataType::kInt32,
                                               ::ml_drift::BHWC(1, 1, 1, 4))) {
    return false;
  }
  return IsValidUpdateParamRest<Traits>(graph, ins[3], matched_param, op_names);
}

// Optionally peels infinite-float capping (`max(x, -cap) -> min(x, +cap)`)
// inserted before Softmax by `SoftmaxOperationParser`. Updates `cur_val` and
// appends matched node IDs to `extra_nodes` on match.
template <typename Traits>
void TryPeelSoftmaxFloatCapping(
    const typename Traits::Graph* graph, typename Traits::TensorHandle& cur_val,
    std::vector<typename Traits::NodeId>& extra_nodes,
    const absl::flat_hash_set<typename Traits::TensorId>& orig_graph_outputs,
    const CommonOpNames& op_names) {
  if (!Traits::IsSingleUseInternal(graph, cur_val, orig_graph_outputs)) {
    return;
  }
  typename Traits::NodeHandle min_node = Traits::FindProducer(graph, cur_val);
  if (min_node == nullptr || Traits::GetOpType(min_node) != op_names.minimum) {
    return;
  }
  const auto min_ins = Traits::FindInputs(graph, min_node);
  std::optional<float> min_cap =
      GetScalarFloatFromElementwiseAttr(Traits::GetOpAttr(min_node));
  if (min_ins.size() != 1 || !min_cap.has_value() ||
      !Traits::IsSingleUseInternal(graph, min_ins[0], orig_graph_outputs)) {
    return;
  }
  typename Traits::NodeHandle max_node =
      Traits::FindProducer(graph, min_ins[0]);
  if (max_node == nullptr || Traits::GetOpType(max_node) != op_names.maximum) {
    return;
  }
  const auto max_ins = Traits::FindInputs(graph, max_node);
  std::optional<float> max_cap =
      GetScalarFloatFromElementwiseAttr(Traits::GetOpAttr(max_node));
  if (max_ins.size() != 1 || !max_cap.has_value() ||
      !IsValidFloatCapPair(*min_cap, *max_cap)) {
    return;
  }
  extra_nodes.push_back(Traits::GetNodeId(min_node));
  extra_nodes.push_back(Traits::GetNodeId(max_node));
  cur_val = max_ins[0];
}

// Optionally peels `logits = tanh(logits / cap) * cap` (or `* (1 / cap)`).
// Updates `cur_val`, `softcap`, and `extra_nodes` on match.
template <typename Traits>
void TryPeelSoftcap(
    const typename Traits::Graph* graph, typename Traits::TensorHandle& cur_val,
    std::optional<float>& softcap,
    std::vector<typename Traits::NodeId>& extra_nodes,
    const absl::flat_hash_set<typename Traits::TensorId>& orig_graph_outputs,
    const CommonOpNames& op_names) {
  if (!Traits::IsSingleUseInternal(graph, cur_val, orig_graph_outputs)) {
    return;
  }
  typename Traits::NodeHandle mul_out = Traits::FindProducer(graph, cur_val);
  if (mul_out == nullptr || Traits::GetOpType(mul_out) != op_names.mul) {
    return;
  }
  const auto mul_out_ins = Traits::FindInputs(graph, mul_out);
  if (mul_out_ins.size() != 1) {
    return;
  }
  std::optional<float> cap =
      GetScalarFloatFromElementwiseAttr(Traits::GetOpAttr(mul_out));
  if (!cap.has_value() || !std::isfinite(*cap) || *cap <= 0.0f) {
    return;
  }

  typename Traits::TensorHandle tanh_out = mul_out_ins[0];
  if (!Traits::IsSingleUseInternal(graph, tanh_out, orig_graph_outputs)) {
    return;
  }
  typename Traits::NodeHandle tanh_node = Traits::FindProducer(graph, tanh_out);
  if (tanh_node == nullptr || Traits::GetOpType(tanh_node) != op_names.tanh) {
    return;
  }
  const auto tanh_ins = Traits::FindInputs(graph, tanh_node);
  if (tanh_ins.size() != 1) {
    return;
  }

  typename Traits::TensorHandle scaled_in = tanh_ins[0];
  if (!Traits::IsSingleUseInternal(graph, scaled_in, orig_graph_outputs)) {
    return;
  }
  typename Traits::NodeHandle scale_node =
      Traits::FindProducer(graph, scaled_in);
  if (scale_node == nullptr) {
    return;
  }
  const auto scale_ins = Traits::FindInputs(graph, scale_node);
  if (scale_ins.size() != 1) {
    return;
  }
  std::optional<float> scale_param =
      GetScalarFloatFromElementwiseAttr(Traits::GetOpAttr(scale_node));
  if (!scale_param.has_value() || !std::isfinite(*scale_param)) {
    return;
  }

  bool scale_matches = false;
  if (Traits::GetOpType(scale_node) == op_names.mul) {
    scale_matches = std::abs(*scale_param * (*cap) - 1.0f) <= 1e-3f;
  } else if (Traits::GetOpType(scale_node) == op_names.div) {
    const auto* div_attr = std::any_cast<::ml_drift::ElementwiseAttributes>(
        &Traits::GetOpAttr(scale_node));
    scale_matches = div_attr != nullptr &&
                    !div_attr->runtime_tensor_is_second &&
                    std::abs(*scale_param - *cap) <= 1e-3f * (*cap);
  }
  if (!scale_matches) {
    return;
  }

  softcap = *cap;
  extra_nodes.push_back(Traits::GetNodeId(mul_out));
  extra_nodes.push_back(Traits::GetNodeId(tanh_node));
  extra_nodes.push_back(Traits::GetNodeId(scale_node));
  cur_val = scale_ins[0];
}

// Matched output of `MatchValueProjection`: the `Add(bmm_past_v, bmm_new_v)`
// tail, probability slices, and Softmax op.
template <typename Traits>
struct ValueProjectionMatch {
  typename Traits::NodeHandle add_node = nullptr;
  typename Traits::NodeHandle bmm_past_v = nullptr;
  typename Traits::NodeHandle bmm_new_v = nullptr;
  typename Traits::NodeHandle slice_past = nullptr;
  typename Traits::NodeHandle slice_new = nullptr;
  typename Traits::NodeHandle softmax_node = nullptr;

  typename Traits::TensorHandle value_cache = Traits::kNullTensor;
  typename Traits::TensorHandle value_new = Traits::kNullTensor;
  typename Traits::TensorHandle param_past = Traits::kNullTensor;
  typename Traits::TensorHandle attention = Traits::kNullTensor;
  typename Traits::TensorHandle softmax_input = Traits::kNullTensor;
  typename Traits::TensorHandle bmm_new_v_output = Traits::kNullTensor;

  bool value_new_needs_transpose = false;
  int heads = 0;
  int head_dim = 0;
  int cache_size = 0;
  int rows = 0;
  int new_len = 0;
  int g = 0;
};

// Matches the value-projection tail rooted at `add_node`:
// `Softmax -> (Slice_past, Slice_new) -> (bmm_past_v, bmm_new_v) -> Add`.
template <typename Traits>
std::optional<ValueProjectionMatch<Traits>> MatchValueProjection(
    const typename Traits::Graph* graph, typename Traits::NodeHandle add_node,
    const absl::flat_hash_set<typename Traits::TensorId>& orig_graph_outputs,
    const IsBufferStorageTensorFn& is_buffer_storage_tensor,
    const CommonOpNames& op_names) {
  const auto add_ins = Traits::FindInputs(graph, add_node);
  const auto add_outs = Traits::FindOutputs(graph, add_node);
  if (add_ins.size() != 2 || add_outs.size() != 1) {
    return std::nullopt;
  }
  if (!Traits::IsSingleUseInternal(graph, add_ins[0], orig_graph_outputs) ||
      !Traits::IsSingleUseInternal(graph, add_ins[1], orig_graph_outputs)) {
    return std::nullopt;
  }

  typename Traits::NodeHandle prod0 = Traits::FindProducer(graph, add_ins[0]);
  typename Traits::NodeHandle prod1 = Traits::FindProducer(graph, add_ins[1]);
  if (prod0 == nullptr || prod1 == nullptr) {
    return std::nullopt;
  }

  typename Traits::NodeHandle bmm_past_v = nullptr;
  typename Traits::NodeHandle bmm_new_v = nullptr;
  typename Traits::TensorHandle bmm_new_v_output = Traits::kNullTensor;
  if (Traits::GetOpType(prod0) == kRuntimeBatchedMatMulType &&
      Traits::GetOpType(prod1) == op_names.batched_matmul) {
    bmm_past_v = prod0;
    bmm_new_v = prod1;
    bmm_new_v_output = add_ins[1];
  } else if (Traits::GetOpType(prod1) == kRuntimeBatchedMatMulType &&
             Traits::GetOpType(prod0) == op_names.batched_matmul) {
    bmm_past_v = prod1;
    bmm_new_v = prod0;
    bmm_new_v_output = add_ins[0];
  } else {
    return std::nullopt;
  }

  const auto* bmm_new_v_attr =
      std::any_cast<::ml_drift::BatchedMatMulAttributes>(
          &Traits::GetOpAttr(bmm_new_v));
  if (bmm_new_v_attr == nullptr || bmm_new_v_attr->transpose_left ||
      !HasEmptyRuntimeCheck(bmm_new_v_attr->runtime_check)) {
    return std::nullopt;
  }

  const auto pv_ins = Traits::FindInputs(graph, bmm_past_v);
  const auto nv_ins = Traits::FindInputs(graph, bmm_new_v);
  if (pv_ins.size() != 3 || nv_ins.size() != 2) {
    return std::nullopt;
  }
  typename Traits::TensorHandle probs_past = pv_ins[0];
  typename Traits::TensorHandle value_cache = pv_ins[1];
  typename Traits::TensorHandle param_past = pv_ins[2];
  typename Traits::TensorHandle probs_new = nv_ins[0];
  typename Traits::TensorHandle value_new = nv_ins[1];
  typename Traits::TensorHandle attention = add_outs[0];

  if (!Traits::IsGraphInput(graph, value_cache) ||
      !IsBufferBackedCacheTensor<Traits>(graph, value_cache,
                                         is_buffer_storage_tensor) ||
      !IsUnquantizedFloatTensor<Traits>(graph, value_cache) ||
      !IsUnquantizedFloatTensor<Traits>(graph, value_new) ||
      !IsUnquantizedFloatTensor<Traits>(graph, attention)) {
    return std::nullopt;
  }

  const ::ml_drift::BHWC vc_shape = *Traits::GetShape4D(graph, value_cache);
  const ::ml_drift::BHWC vn_shape = *Traits::GetShape4D(graph, value_new);
  const ::ml_drift::BHWC out_shape = *Traits::GetShape4D(graph, attention);
  const int heads = vc_shape.h;
  const int head_dim = vc_shape.w;
  const int cache_size = vc_shape.c;
  const int rows = out_shape.w;
  if (vc_shape.b != 1 || out_shape.b != 1 || out_shape.h != heads ||
      out_shape.c != head_dim || heads <= 0 || head_dim <= 0 ||
      cache_size <= 0 || head_dim % 4 != 0 || cache_size % 4 != 0) {
    return std::nullopt;
  }

  if (!MatchesFloatKvCacheRuntimeBmmAttr(Traits::GetOpAttr(bmm_past_v),
                                         /*is_src=*/true, heads, cache_size,
                                         head_dim)) {
    return std::nullopt;
  }

  const bool value_new_needs_transpose = !bmm_new_v_attr->transpose_right;
  const int new_len = value_new_needs_transpose ? vn_shape.w : vn_shape.c;
  const ::ml_drift::BHWC expected_vn_shape =
      value_new_needs_transpose ? ::ml_drift::BHWC(1, heads, new_len, head_dim)
                                : ::ml_drift::BHWC(1, heads, head_dim, new_len);
  if (new_len <= 1 || rows <= 0 || rows % new_len != 0 ||
      vn_shape != expected_vn_shape) {
    return std::nullopt;
  }
  const int g = rows / new_len;

  if (!Traits::IsSingleUseInternal(graph, probs_past, orig_graph_outputs) ||
      !Traits::IsSingleUseInternal(graph, probs_new, orig_graph_outputs)) {
    return std::nullopt;
  }
  typename Traits::NodeHandle slice_past =
      Traits::FindProducer(graph, probs_past);
  typename Traits::NodeHandle slice_new =
      Traits::FindProducer(graph, probs_new);
  if (slice_past == nullptr || slice_new == nullptr ||
      Traits::GetOpType(slice_past) != op_names.slice ||
      Traits::GetOpType(slice_new) != op_names.slice ||
      !IsUnitStrideSlice(Traits::GetOpAttr(slice_past),
                         ::ml_drift::BHWC(0, 0, 0, 0),
                         ::ml_drift::BHWC(1, heads, rows, cache_size)) ||
      !IsUnitStrideSlice(
          Traits::GetOpAttr(slice_new), ::ml_drift::BHWC(0, 0, 0, cache_size),
          ::ml_drift::BHWC(1, heads, rows, cache_size + new_len))) {
    return std::nullopt;
  }

  const auto sp_ins = Traits::FindInputs(graph, slice_past);
  const auto sn_ins = Traits::FindInputs(graph, slice_new);
  if (sp_ins.size() != 1 || sn_ins.size() != 1 || sp_ins[0] != sn_ins[0]) {
    return std::nullopt;
  }
  typename Traits::TensorHandle probs_all = sp_ins[0];
  std::optional<::ml_drift::BHWC> probs_all_shape =
      Traits::GetShape4D(graph, probs_all);
  if (!Traits::IsValidTensor(graph, probs_all) ||
      orig_graph_outputs.contains(Traits::GetTensorId(probs_all)) ||
      Traits::ConsumerCount(graph, probs_all) != 2 ||
      !probs_all_shape.has_value() ||
      *probs_all_shape !=
          ::ml_drift::BHWC(1, heads, rows, cache_size + new_len)) {
    return std::nullopt;
  }

  typename Traits::NodeHandle softmax_node =
      Traits::FindProducer(graph, probs_all);
  if (softmax_node == nullptr ||
      Traits::GetOpType(softmax_node) != op_names.softmax) {
    return std::nullopt;
  }
  const auto* softmax_attr = std::any_cast<::ml_drift::SoftmaxAttributes>(
      &Traits::GetOpAttr(softmax_node));
  const auto softmax_ins = Traits::FindInputs(graph, softmax_node);
  if (softmax_attr == nullptr ||
      softmax_attr->axis != ::ml_drift::Axis::kChannels ||
      softmax_ins.size() != 1) {
    return std::nullopt;
  }

  return ValueProjectionMatch<Traits>{
      .add_node = add_node,
      .bmm_past_v = bmm_past_v,
      .bmm_new_v = bmm_new_v,
      .slice_past = slice_past,
      .slice_new = slice_new,
      .softmax_node = softmax_node,
      .value_cache = value_cache,
      .value_new = value_new,
      .param_past = param_past,
      .attention = attention,
      .softmax_input = softmax_ins[0],
      .bmm_new_v_output = bmm_new_v_output,
      .value_new_needs_transpose = value_new_needs_transpose,
      .heads = heads,
      .head_dim = head_dim,
      .cache_size = cache_size,
      .rows = rows,
      .new_len = new_len,
      .g = g,
  };
}

// Matched output of `MatchMaskedLogitsAndKeys`: optional float capping,
// SelectV2 bool mask, optional softcap, logit concat, and K-projection BMMs.
template <typename Traits>
struct MaskedLogitsMatch {
  typename Traits::NodeHandle select_node = nullptr;
  typename Traits::NodeHandle concat_logits = nullptr;
  typename Traits::NodeHandle bmm_past_k = nullptr;
  typename Traits::NodeHandle bmm_new_k = nullptr;
  std::vector<typename Traits::NodeId> extra_nodes;

  typename Traits::TensorHandle query = Traits::kNullTensor;
  typename Traits::TensorHandle key_cache = Traits::kNullTensor;
  typename Traits::TensorHandle key_new = Traits::kNullTensor;
  typename Traits::TensorHandle mask_all = Traits::kNullTensor;
  typename Traits::TensorHandle mask_raw = Traits::kNullTensor;
  typename Traits::TensorHandle fill_val = Traits::kNullTensor;
  MatchedParam<Traits> matched_param;
  std::optional<float> softcap;
};

// Matches the masked-logits and key-projection subgraph feeding
// `vp.softmax_input`:
// `(bmm_past_k, bmm_new_k) -> Concat -> [Softcap] -> SelectV2(mask, -10000)
// -> [FloatCapping]`.
template <typename Traits>
std::optional<MaskedLogitsMatch<Traits>> MatchMaskedLogitsAndKeys(
    const typename Traits::Graph* graph, const ValueProjectionMatch<Traits>& vp,
    const absl::flat_hash_set<typename Traits::TensorId>& orig_graph_outputs,
    const IsBufferStorageTensorFn& is_buffer_storage_tensor,
    const CommonOpNames& op_names) {
  std::vector<typename Traits::NodeId> extra_nodes;
  typename Traits::TensorHandle cur_val = vp.softmax_input;
  TryPeelSoftmaxFloatCapping<Traits>(graph, cur_val, extra_nodes,
                                     orig_graph_outputs, op_names);

  if (!Traits::IsSingleUseInternal(graph, cur_val, orig_graph_outputs)) {
    return std::nullopt;
  }
  typename Traits::NodeHandle select_node =
      Traits::FindProducer(graph, cur_val);
  if (select_node == nullptr ||
      Traits::GetOpType(select_node) != op_names.select_v2) {
    return std::nullopt;
  }
  const auto sel_ins = Traits::FindInputs(graph, select_node);
  if (sel_ins.size() != 3) {
    return std::nullopt;
  }
  typename Traits::TensorHandle mask_all = sel_ins[0];
  typename Traits::TensorHandle logits_pre_mask = sel_ins[1];
  typename Traits::TensorHandle fill_val = sel_ins[2];

  typename Traits::NodeHandle fill_prod = Traits::FindProducer(graph, fill_val);
  if (fill_prod == nullptr ||
      Traits::GetOpType(fill_prod) != op_names.constant) {
    return std::nullopt;
  }
  std::optional<float> fill_scalar =
      GetScalarFloatFromConstAttr(Traits::GetOpAttr(fill_prod));
  if (!fill_scalar.has_value() || !IsMaskFillNeg10000(*fill_scalar)) {
    return std::nullopt;
  }

  typename Traits::TensorHandle mask_raw = MatchOriginalMask<Traits>(
      graph, mask_all, vp.g, vp.new_len, vp.cache_size, op_names);
  if (!Traits::IsValidTensor(graph, mask_raw)) {
    return std::nullopt;
  }

  std::optional<float> softcap;
  typename Traits::TensorHandle logits_all = logits_pre_mask;
  TryPeelSoftcap<Traits>(graph, logits_all, softcap, extra_nodes,
                         orig_graph_outputs, op_names);

  if (!Traits::IsSingleUseInternal(graph, logits_all, orig_graph_outputs)) {
    return std::nullopt;
  }
  typename Traits::NodeHandle concat_logits =
      Traits::FindProducer(graph, logits_all);
  if (concat_logits == nullptr ||
      Traits::GetOpType(concat_logits) != op_names.concat ||
      !IsConcatOnAxis(Traits::GetOpAttr(concat_logits),
                      ::ml_drift::Axis::kChannels)) {
    return std::nullopt;
  }
  const auto cl_ins = Traits::FindInputs(graph, concat_logits);
  if (cl_ins.size() != 2 ||
      !Traits::IsSingleUseInternal(graph, cl_ins[0], orig_graph_outputs) ||
      !Traits::IsSingleUseInternal(graph, cl_ins[1], orig_graph_outputs)) {
    return std::nullopt;
  }
  typename Traits::TensorHandle logits_past = cl_ins[0];
  typename Traits::TensorHandle logits_new = cl_ins[1];
  std::optional<::ml_drift::BHWC> lp_shape =
      Traits::GetShape4D(graph, logits_past);
  std::optional<::ml_drift::BHWC> ln_shape =
      Traits::GetShape4D(graph, logits_new);
  if (!lp_shape.has_value() || !ln_shape.has_value() ||
      *lp_shape != ::ml_drift::BHWC(1, vp.heads, vp.rows, vp.cache_size) ||
      *ln_shape != ::ml_drift::BHWC(1, vp.heads, vp.rows, vp.new_len)) {
    return std::nullopt;
  }

  typename Traits::NodeHandle bmm_past_k =
      Traits::FindProducer(graph, logits_past);
  typename Traits::NodeHandle bmm_new_k =
      Traits::FindProducer(graph, logits_new);
  if (bmm_past_k == nullptr || bmm_new_k == nullptr ||
      Traits::GetOpType(bmm_past_k) != kRuntimeBatchedMatMulType ||
      Traits::GetOpType(bmm_new_k) != op_names.batched_matmul) {
    return std::nullopt;
  }
  if (!MatchesFloatKvCacheRuntimeBmmAttr(Traits::GetOpAttr(bmm_past_k),
                                         /*is_src=*/false, vp.heads,
                                         vp.cache_size, vp.head_dim)) {
    return std::nullopt;
  }
  const auto* bmm_new_k_attr =
      std::any_cast<::ml_drift::BatchedMatMulAttributes>(
          &Traits::GetOpAttr(bmm_new_k));
  if (bmm_new_k_attr == nullptr || bmm_new_k_attr->transpose_left ||
      !bmm_new_k_attr->transpose_right ||
      !HasEmptyRuntimeCheck(bmm_new_k_attr->runtime_check)) {
    return std::nullopt;
  }

  const auto pk_ins = Traits::FindInputs(graph, bmm_past_k);
  const auto nk_ins = Traits::FindInputs(graph, bmm_new_k);
  if (pk_ins.size() != 3 || nk_ins.size() != 2) {
    return std::nullopt;
  }
  typename Traits::TensorHandle query = pk_ins[0];
  typename Traits::TensorHandle key_cache = pk_ins[1];
  typename Traits::TensorHandle param_past_k = pk_ins[2];
  typename Traits::TensorHandle key_new = nk_ins[1];

  if (nk_ins[0] != query || param_past_k != vp.param_past ||
      !Traits::IsGraphInput(graph, key_cache) ||
      !IsBufferBackedCacheTensor<Traits>(graph, key_cache,
                                         is_buffer_storage_tensor) ||
      !IsUnquantizedFloatTensor<Traits>(graph, query) ||
      !IsUnquantizedFloatTensor<Traits>(graph, key_cache) ||
      !IsUnquantizedFloatTensor<Traits>(graph, key_new) ||
      Traits::GetDataType(graph, key_cache) !=
          Traits::GetDataType(graph, vp.value_cache) ||
      *Traits::GetShape4D(graph, query) !=
          ::ml_drift::BHWC(1, vp.heads, vp.rows, vp.head_dim) ||
      *Traits::GetShape4D(graph, key_cache) !=
          ::ml_drift::BHWC(1, vp.heads, vp.cache_size, vp.head_dim) ||
      *Traits::GetShape4D(graph, key_new) !=
          ::ml_drift::BHWC(1, vp.heads, vp.new_len, vp.head_dim)) {
    return std::nullopt;
  }

  std::optional<MatchedParam<Traits>> matched_param =
      MatchOriginalParam<Traits>(graph, vp.param_past, vp.cache_size, op_names);
  if (!matched_param.has_value()) {
    return std::nullopt;
  }

  return MaskedLogitsMatch<Traits>{
      .select_node = select_node,
      .concat_logits = concat_logits,
      .bmm_past_k = bmm_past_k,
      .bmm_new_k = bmm_new_k,
      .extra_nodes = std::move(extra_nodes),
      .query = query,
      .key_cache = key_cache,
      .key_new = key_new,
      .mask_all = mask_all,
      .mask_raw = mask_raw,
      .fill_val = fill_val,
      .matched_param = *matched_param,
      .softcap = softcap,
  };
}

// Matched output of `MatchAccompanyingRingCacheUpdate`.
template <typename Traits>
struct CacheUpdateMatch {
  typename Traits::NodeHandle cache_update_node = nullptr;
  typename Traits::TensorHandle key_cache_out = Traits::kNullTensor;
  typename Traits::TensorHandle value_cache_out = Traits::kNullTensor;
  typename Traits::TensorHandle param_upd = Traits::kNullTensor;
  typename Traits::TensorHandle cu_v_in = Traits::kNullTensor;
  // Set when `cache_update_node` already consumes
  // `Transpose(value_new, perm=(0, 1, 3, 2))` and the fused op can reuse it.
  typename Traits::NodeHandle cu_v_transpose_node = nullptr;
};

// Looks for an accompanying ring-buffer `add_values_to_cache` consumer on
// `key_new`. Returns `std::nullopt` only when an incompatible
// `add_values_to_cache` consumer is present (so the caller skips fusing that
// layer rather than dropping or reordering an unsafe cache write).
template <typename Traits>
std::optional<CacheUpdateMatch<Traits>> MatchAccompanyingRingCacheUpdate(
    const typename Traits::Graph* graph, const ValueProjectionMatch<Traits>& vp,
    const MaskedLogitsMatch<Traits>& ml,
    const absl::flat_hash_set<typename Traits::TensorId>& orig_graph_outputs,
    const IsBufferStorageTensorFn& is_buffer_storage_tensor,
    const CommonOpNames& op_names) {
  CacheUpdateMatch<Traits> result;
  const ::ml_drift::BHWC kc_shape = *Traits::GetShape4D(graph, ml.key_cache);
  const ::ml_drift::BHWC vc_shape = *Traits::GetShape4D(graph, vp.value_cache);
  const ::ml_drift::DataType kc_dtype =
      Traits::GetDataType(graph, ml.key_cache);
  const ::ml_drift::DataType vc_dtype =
      Traits::GetDataType(graph, vp.value_cache);

  for (typename Traits::NodeHandle consumer :
       Traits::FindConsumers(graph, ml.key_new)) {
    if (consumer == nullptr ||
        Traits::GetOpType(consumer) != kAddValuesToCacheType) {
      continue;
    }
    if (result.cache_update_node != nullptr) {
      return std::nullopt;
    }
    const auto cu_ins = Traits::FindInputs(graph, consumer);
    const auto cu_outs = Traits::FindOutputs(graph, consumer);
    if (cu_ins.size() != 3 || cu_outs.size() != 2 || cu_ins[0] != ml.key_new) {
      return std::nullopt;
    }

    int expected_v_update_ts_idx = -1;
    typename Traits::NodeHandle cu_v_transpose_node = nullptr;
    if (cu_ins[1] == vp.value_new) {
      expected_v_update_ts_idx = vp.value_new_needs_transpose ? 2 : 3;
    } else {
      typename Traits::NodeHandle cu_v_prod =
          Traits::FindProducer(graph, cu_ins[1]);
      if (cu_v_prod != nullptr &&
          Traits::GetOpType(cu_v_prod) == op_names.transpose &&
          IsSwapLastTwoDimsTranspose(Traits::GetOpAttr(cu_v_prod))) {
        const auto tr_ins = Traits::FindInputs(graph, cu_v_prod);
        if (tr_ins.size() == 1 && tr_ins[0] == vp.value_new) {
          expected_v_update_ts_idx = vp.value_new_needs_transpose ? 3 : 2;
          cu_v_transpose_node = cu_v_prod;
        }
      }
    }

    const bool attr_ok = MatchesRingBufferCacheUpdateAttrForFusion(
        Traits::GetOpAttr(consumer), vp.heads, vp.cache_size, vp.head_dim,
        expected_v_update_ts_idx);
    const bool param_ok = attr_ok && MatchesUpdateParam<Traits>(
                                         graph, cu_ins[2], ml.matched_param,
                                         vp.cache_size, op_names);
    if (expected_v_update_ts_idx < 0 || vp.new_len > vp.cache_size ||
        !attr_ok || !param_ok) {
      ABSL_VLOG(1) << "FuseSplitSdpaCacheUpdate: rejecting add_node="
                   << Traits::GetNodeId(vp.add_node)
                   << " (v_update_ts=" << expected_v_update_ts_idx
                   << ", new_len=" << vp.new_len
                   << ", cache_size=" << vp.cache_size
                   << ", attr_ok=" << attr_ok << ", param_ok=" << param_ok
                   << ").";
      return std::nullopt;
    }

    // Require in-place cache safety: no other consumers read the pre-write
    // caches, cache outputs are pure `kBuffer`-backed graph outputs, and
    // shapes/dtypes match the cache inputs.
    if (Traits::ConsumerCount(graph, ml.key_cache) != 1 ||
        Traits::ConsumerCount(graph, vp.value_cache) != 1 ||
        !Traits::IsValidTensor(graph, cu_outs[0]) ||
        !Traits::IsValidTensor(graph, cu_outs[1]) ||
        !orig_graph_outputs.contains(Traits::GetTensorId(cu_outs[0])) ||
        !orig_graph_outputs.contains(Traits::GetTensorId(cu_outs[1])) ||
        Traits::ConsumerCount(graph, cu_outs[0]) != 0 ||
        Traits::ConsumerCount(graph, cu_outs[1]) != 0 ||
        !IsBufferBackedCacheTensor<Traits>(graph, cu_outs[0],
                                           is_buffer_storage_tensor) ||
        !IsBufferBackedCacheTensor<Traits>(graph, cu_outs[1],
                                           is_buffer_storage_tensor) ||
        !HasExactUnquantizedTypeAndShape<Traits>(graph, cu_outs[0], kc_dtype,
                                                 kc_shape) ||
        !HasExactUnquantizedTypeAndShape<Traits>(graph, cu_outs[1], vc_dtype,
                                                 vc_shape)) {
      return std::nullopt;
    }

    result.cache_update_node = consumer;
    result.key_cache_out = cu_outs[0];
    result.value_cache_out = cu_outs[1];
    result.param_upd = cu_ins[2];
    result.cu_v_in = cu_ins[1];
    result.cu_v_transpose_node = cu_v_transpose_node;
  }
  return result;
}

// Complete matched subgraph ready for backend-specific rewriting.
template <typename Traits>
struct SplitSdpaSubgraphMatch {
  typename Traits::TensorHandle query = Traits::kNullTensor;
  typename Traits::TensorHandle key_cache = Traits::kNullTensor;
  typename Traits::TensorHandle value_cache = Traits::kNullTensor;
  typename Traits::TensorHandle key_new = Traits::kNullTensor;
  typename Traits::TensorHandle value_new = Traits::kNullTensor;
  typename Traits::TensorHandle reused_v_transposed = Traits::kNullTensor;
  typename Traits::TensorHandle mask_raw = Traits::kNullTensor;
  typename Traits::TensorHandle param_raw = Traits::kNullTensor;

  typename Traits::TensorHandle attention = Traits::kNullTensor;
  typename Traits::TensorHandle key_cache_out = Traits::kNullTensor;
  typename Traits::TensorHandle value_cache_out = Traits::kNullTensor;
  typename Traits::TensorHandle bmm_new_v_output = Traits::kNullTensor;

  std::optional<typename Traits::NodeId> cache_update_node_id;
  typename Traits::NodeId add_node_id = 0;
  typename Traits::NodeId bmm_new_v_id = 0;

  std::optional<float> softcap;
  bool value_new_needs_transpose = false;
  int heads = 0;
  int head_dim = 0;
  int new_len = 0;

  std::vector<typename Traits::NodeId> matched_nodes;
  std::vector<typename Traits::TensorId> dead_tensor_candidates;
};

// Verifies that all tensors passed as inputs to the fused op have pairwise
// distinct IDs (`GraphFloat32::AddConsumer` aborts on duplicate inputs).
template <typename Traits>
bool HasPairwiseDistinctInputs(
    const std::vector<typename Traits::TensorId>& input_ids) {
  for (size_t i = 0; i < input_ids.size(); ++i) {
    for (size_t j = i + 1; j < input_ids.size(); ++j) {
      if (input_ids[i] == input_ids[j]) {
        return false;
      }
    }
  }
  return true;
}

// Attempts to match a full decomposed ring-buffer SDPA subgraph rooted at
// `add_node`. `can_reuse_v_transpose(transpose_node, add_node)` reports whether
// an existing `Transpose(value_new)` from `add_values_to_cache` precedes
// `add_node` in execution order and can be reused without emitting a duplicate
// transpose.
template <typename Traits, typename CanReuseTransposeFn,
          typename ExtraValidateFn>
std::optional<SplitSdpaSubgraphMatch<Traits>> TryMatchSplitSdpaSubgraph(
    const typename Traits::Graph* graph, typename Traits::NodeHandle add_node,
    const absl::flat_hash_set<typename Traits::TensorId>& orig_graph_outputs,
    absl::flat_hash_set<typename Traits::NodeId>& matched_node_ids,
    const IsBufferStorageTensorFn& is_buffer_storage_tensor,
    const CommonOpNames& op_names, CanReuseTransposeFn can_reuse_v_transpose,
    ExtraValidateFn extra_validate) {
  if (add_node == nullptr ||
      matched_node_ids.contains(Traits::GetNodeId(add_node)) ||
      Traits::GetOpType(add_node) != op_names.add) {
    return std::nullopt;
  }

  std::optional<ValueProjectionMatch<Traits>> vp = MatchValueProjection<Traits>(
      graph, add_node, orig_graph_outputs, is_buffer_storage_tensor, op_names);
  if (!vp.has_value()) {
    return std::nullopt;
  }

  std::optional<MaskedLogitsMatch<Traits>> ml =
      MatchMaskedLogitsAndKeys<Traits>(graph, *vp, orig_graph_outputs,
                                       is_buffer_storage_tensor, op_names);
  if (!ml.has_value()) {
    return std::nullopt;
  }

  std::optional<CacheUpdateMatch<Traits>> cu =
      MatchAccompanyingRingCacheUpdate<Traits>(
          graph, *vp, *ml, orig_graph_outputs, is_buffer_storage_tensor,
          op_names);
  if (!cu.has_value()) {
    return std::nullopt;
  }

  // Reuse `cu->cu_v_in` when `cache_update` already computes
  // `Transpose(value_new, (0, 1, 3, 2))` before `add_node`.
  typename Traits::TensorHandle reused_v_transposed = Traits::kNullTensor;
  bool needs_fresh_transpose = vp->value_new_needs_transpose;
  if (vp->value_new_needs_transpose && cu->cu_v_transpose_node != nullptr &&
      HasExactUnquantizedTypeAndShape<Traits>(
          graph, cu->cu_v_in, Traits::GetDataType(graph, vp->value_new),
          ::ml_drift::BHWC(1, vp->heads, vp->head_dim, vp->new_len)) &&
      can_reuse_v_transpose(cu->cu_v_transpose_node, add_node)) {
    reused_v_transposed = cu->cu_v_in;
    needs_fresh_transpose = false;
  }

  // Reject aliased fused inputs (`GraphFloat32::AddConsumer` QCHECK-aborts on
  // duplicate inputs to a single node).
  std::vector<typename Traits::TensorId> fused_input_ids = {
      Traits::GetTensorId(ml->query),
      Traits::GetTensorId(ml->key_cache),
      Traits::GetTensorId(vp->value_cache),
      Traits::GetTensorId(ml->key_new),
      Traits::GetTensorId(ml->mask_raw),
      Traits::GetTensorId(ml->matched_param.param_raw),
  };
  if (!needs_fresh_transpose) {
    typename Traits::TensorHandle effective_v =
        Traits::IsValidTensor(graph, reused_v_transposed) ? reused_v_transposed
                                                          : vp->value_new;
    fused_input_ids.push_back(Traits::GetTensorId(effective_v));
  }
  if (!HasPairwiseDistinctInputs<Traits>(fused_input_ids)) {
    return std::nullopt;
  }

  if (!extra_validate(*vp, *ml, reused_v_transposed, needs_fresh_transpose)) {
    return std::nullopt;
  }

  std::vector<typename Traits::NodeId> all_nodes = {
      Traits::GetNodeId(vp->add_node),    Traits::GetNodeId(vp->bmm_new_v),
      Traits::GetNodeId(vp->bmm_past_v),  Traits::GetNodeId(vp->slice_new),
      Traits::GetNodeId(vp->slice_past),  Traits::GetNodeId(vp->softmax_node),
      Traits::GetNodeId(ml->select_node), Traits::GetNodeId(ml->concat_logits),
      Traits::GetNodeId(ml->bmm_new_k),   Traits::GetNodeId(ml->bmm_past_k),
  };
  all_nodes.insert(all_nodes.end(), ml->extra_nodes.begin(),
                   ml->extra_nodes.end());
  if (cu->cache_update_node != nullptr) {
    all_nodes.push_back(Traits::GetNodeId(cu->cache_update_node));
  }

  for (typename Traits::NodeId nid : all_nodes) {
    if (matched_node_ids.contains(nid)) {
      return std::nullopt;
    }
  }
  for (typename Traits::NodeId nid : all_nodes) {
    matched_node_ids.insert(nid);
  }

  SplitSdpaSubgraphMatch<Traits> match;
  match.query = ml->query;
  match.key_cache = ml->key_cache;
  match.value_cache = vp->value_cache;
  match.key_new = ml->key_new;
  match.value_new = vp->value_new;
  match.reused_v_transposed = reused_v_transposed;
  match.mask_raw = ml->mask_raw;
  match.param_raw = ml->matched_param.param_raw;
  match.attention = vp->attention;
  match.key_cache_out = cu->key_cache_out;
  match.value_cache_out = cu->value_cache_out;
  match.bmm_new_v_output = vp->bmm_new_v_output;
  if (cu->cache_update_node != nullptr) {
    match.cache_update_node_id = Traits::GetNodeId(cu->cache_update_node);
  }
  match.add_node_id = Traits::GetNodeId(vp->add_node);
  match.bmm_new_v_id = Traits::GetNodeId(vp->bmm_new_v);
  match.softcap = ml->softcap;
  match.value_new_needs_transpose = needs_fresh_transpose;
  match.heads = vp->heads;
  match.head_dim = vp->head_dim;
  match.new_len = vp->new_len;
  match.matched_nodes = std::move(all_nodes);
  match.dead_tensor_candidates = {
      Traits::GetTensorId(ml->mask_all),
      Traits::GetTensorId(ml->fill_val),
      Traits::GetTensorId(vp->param_past),
  };
  if (Traits::IsValidTensor(graph, cu->param_upd)) {
    match.dead_tensor_candidates.push_back(Traits::GetTensorId(cu->param_upd));
  }
  if (Traits::IsValidTensor(graph, cu->cu_v_in) &&
      cu->cu_v_in != vp->value_new && cu->cu_v_in != reused_v_transposed) {
    match.dead_tensor_candidates.push_back(Traits::GetTensorId(cu->cu_v_in));
  }
  return match;
}

// ============================================================================
// Fast-path scans and graph-specific rewriters
// ============================================================================

// Returns true iff `graph` contains at least one `runtime_batched_matmul` node.
bool HasRuntimeBatchedMatMul(const ::ml_drift::GraphFloat32* graph) {
  for (const ::ml_drift::Node* node : graph->nodes()) {
    if (node != nullptr && node->operation.type == kRuntimeBatchedMatMulType) {
      return true;
    }
  }
  return false;
}

// Returns true iff `model` contains at least one `runtime_batched_matmul` op.
bool HasRuntimeBatchedMatMul(const ::ml_drift::ir::IrModel* model) {
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr != nullptr && op_ptr->name == kRuntimeBatchedMatMulType) {
      return true;
    }
  }
  return false;
}

// Rewrites a single matched `GraphFloat32` subgraph into an optional
// `Transpose(value_new)` + `fused_sdpa_cache_update` node and appends dead
// helper value candidates to `dead_value_worklist`.
absl::Status RewriteSplitSdpaMatchGraphFloat32(
    ::ml_drift::GraphFloat32* graph,
    const SplitSdpaSubgraphMatch<GraphFloat32Traits>& match,
    const CommonOpNames& op_names,
    std::vector<::ml_drift::ValueId>& dead_value_worklist) {
  ::ml_drift::NodeId insert_after = match.add_node_id;
  ::ml_drift::Value* value_new_for_sdpa = match.reused_v_transposed != nullptr
                                              ? match.reused_v_transposed
                                              : match.value_new;
  if (match.value_new_needs_transpose) {
    ::ml_drift::Node* transpose_node = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(insert_after, &transpose_node));
    transpose_node->operation.type = op_names.transpose;
    ::ml_drift::TransposeAttributes t_attr;
    t_attr.perm = ::ml_drift::BHWC(0, 1, 3, 2);
    transpose_node->operation.attributes = t_attr;
    ::ml_drift::Value* v_transposed = graph->NewValue();
    v_transposed->tensor.type = match.value_new->tensor.type;
    v_transposed->tensor.shape =
        ::ml_drift::BHWC(1, match.heads, match.head_dim, match.new_len);
    v_transposed->tensor.ref = -1;
    graph->AddConsumer(transpose_node->id, match.value_new->id);
    graph->SetProducer(transpose_node->id, v_transposed->id);
    value_new_for_sdpa = v_transposed;
    insert_after = transpose_node->id;
  }

  ::ml_drift::Node* fused_node = nullptr;
  ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(insert_after, &fused_node));
  fused_node->operation.type = kFusedSdpaCacheUpdateType;
  FusedSdpaCacheUpdateAttributes fused_attr;
  fused_attr.softcap = match.softcap;
  fused_attr.update_cache = match.key_cache_out != nullptr;
  fused_node->operation.attributes = fused_attr;

  graph->AddConsumer(fused_node->id, match.query->id);
  graph->AddConsumer(fused_node->id, match.key_cache->id);
  graph->AddConsumer(fused_node->id, match.value_cache->id);
  graph->AddConsumer(fused_node->id, match.key_new->id);
  graph->AddConsumer(fused_node->id, value_new_for_sdpa->id);
  graph->AddConsumer(fused_node->id, match.mask_raw->id);
  graph->AddConsumer(fused_node->id, match.param_raw->id);

  graph->SetProducer(fused_node->id, match.attention->id);
  if (match.key_cache_out != nullptr && match.value_cache_out != nullptr) {
    graph->SetProducer(fused_node->id, match.key_cache_out->id);
    graph->SetProducer(fused_node->id, match.value_cache_out->id);
  }

  std::vector<::ml_drift::ValueId> internal_values_to_delete;
  for (::ml_drift::NodeId nid : match.matched_nodes) {
    for (const ::ml_drift::Value* out : graph->FindOutputs(nid)) {
      if (out != nullptr && out != match.attention &&
          out != match.key_cache_out && out != match.value_cache_out) {
        internal_values_to_delete.push_back(out->id);
      }
    }
  }
  for (::ml_drift::NodeId nid : match.matched_nodes) {
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(nid));
  }
  for (::ml_drift::ValueId vid : internal_values_to_delete) {
    if (graph->GetValue(vid) != nullptr &&
        graph->FindProducer(vid) == nullptr &&
        graph->FindConsumers(vid).empty()) {
      ABSL_RETURN_IF_ERROR(graph->DeleteValue(vid));
    }
  }
  dead_value_worklist.insert(dead_value_worklist.end(),
                             match.dead_tensor_candidates.begin(),
                             match.dead_tensor_candidates.end());
  return absl::OkStatus();
}

// Rewrites a single matched `IrModel` subgraph in place (reusing `bmm_new_v`
// for a fresh `Transpose` when needed and `add_node` for
// `fused_sdpa_cache_update` to preserve topological order), cleans up any
// orphaned internal `IrTensor`s, and appends dead helper tensor candidates to
// `dead_tensor_worklist`.
absl::Status RewriteSplitSdpaMatchIrModel(
    ::ml_drift::ir::IrModel* model,
    const SplitSdpaSubgraphMatch<IrModelTraits>& match,
    const absl::flat_hash_set<::ml_drift::ir::IrTensorId>& orig_graph_outputs,
    const CommonOpNames& op_names,
    std::vector<::ml_drift::ir::IrTensorId>& dead_tensor_worklist) {
  ::ml_drift::ir::IrTensorId value_new_for_sdpa =
      IrModelTraits::IsValidTensor(model, match.reused_v_transposed)
          ? match.reused_v_transposed
          : match.value_new;

  if (match.value_new_needs_transpose) {
    ::ml_drift::ir::IrOp* transpose_op_ptr =
        model->ops()[match.bmm_new_v_id].get();
    ir::ClearOpInPlace(model, transpose_op_ptr);
    transpose_op_ptr->name = op_names.transpose;
    ::ml_drift::TransposeAttributes t_attr;
    t_attr.perm = ::ml_drift::BHWC(0, 1, 3, 2);
    transpose_op_ptr->attr = t_attr;
    const ::ml_drift::DataType v_dtype =
        model->tensor(match.value_new)->desc.GetDataType();
    ::ml_drift::ir::IrTensor* v_transposed = model->add_tensor(
        v_dtype,
        ::ml_drift::BHWC(1, match.heads, match.head_dim, match.new_len));
    model->AddConsumer(match.value_new, transpose_op_ptr->id);
    model->SetProducer(v_transposed->id, transpose_op_ptr->id);
    value_new_for_sdpa = v_transposed->id;
  }

  // Detach cache outputs from `cache_update` before transferring ownership to
  // `fused_op` so `RemoveOp(cache_update)` does not clear their producer.
  if (match.cache_update_node_id.has_value()) {
    ::ml_drift::ir::IrOp* cu_op =
        model->ops()[*match.cache_update_node_id].get();
    if (cu_op != nullptr) {
      for (::ml_drift::ir::IrTensorId out_id : cu_op->outputs) {
        if (::ml_drift::ir::IrTensor* t = model->GetMutableTensor(out_id);
            t != nullptr && t->producer == cu_op->id) {
          t->producer.reset();
        }
      }
      cu_op->outputs.clear();
    }
  }

  ::ml_drift::ir::IrOp* fused_op = model->ops()[match.add_node_id].get();
  ir::ClearOpInPlace(model, fused_op);
  fused_op->name = kFusedSdpaCacheUpdateType;
  FusedSdpaCacheUpdateAttributes fused_attr;
  fused_attr.softcap = match.softcap;
  fused_attr.update_cache =
      IrModelTraits::IsValidTensor(model, match.key_cache_out);
  fused_op->attr = fused_attr;

  model->AddConsumer(match.query, fused_op->id);
  model->AddConsumer(match.key_cache, fused_op->id);
  model->AddConsumer(match.value_cache, fused_op->id);
  model->AddConsumer(match.key_new, fused_op->id);
  model->AddConsumer(value_new_for_sdpa, fused_op->id);
  model->AddConsumer(match.mask_raw, fused_op->id);
  model->AddConsumer(match.param_raw, fused_op->id);

  model->SetProducer(match.attention, fused_op->id);
  if (IrModelTraits::IsValidTensor(model, match.key_cache_out) &&
      IrModelTraits::IsValidTensor(model, match.value_cache_out)) {
    model->SetProducer(match.key_cache_out, fused_op->id);
    model->SetProducer(match.value_cache_out, fused_op->id);
  }

  // When `bmm_new_v` was reused in place as `Transpose`, its original output
  // (`out_new`) was detached by `ClearOpInPlace` on both `bmm_new_v` and
  // `add_node`; delete it explicitly so no orphaned `IrTensor` remains.
  if (match.value_new_needs_transpose) {
    ABSL_RETURN_IF_ERROR(ir::DeleteOrphanedTensor(model, match.bmm_new_v_output,
                                                  orig_graph_outputs));
  }

  // Detach remaining matched ops via `ClearOpInPlace` before `RemoveOp` so
  // `IrModel::RemoveOp` never adds external produced inputs (`param_past`,
  // `param_upd`, `mask_all`, `fill_val`, un-reused `cu_v_in`) to
  // `model->outputs()`, then delete matched internal outputs explicitly before
  // `ir::PruneDeadOps` runs its output-leak-safe pruning pass.
  std::vector<::ml_drift::ir::IrOpId> ops_to_delete;
  ops_to_delete.reserve(match.matched_nodes.size());
  for (::ml_drift::ir::IrOpId oid : match.matched_nodes) {
    if (oid == match.add_node_id) {
      continue;
    }
    if (match.value_new_needs_transpose && oid == match.bmm_new_v_id) {
      continue;
    }
    ops_to_delete.push_back(oid);
  }
  std::vector<::ml_drift::ir::IrTensorId> internal_outputs_to_delete;
  for (::ml_drift::ir::IrOpId oid : ops_to_delete) {
    if (oid < model->ops().size() && model->ops()[oid] != nullptr) {
      ::ml_drift::ir::IrOp* op = model->ops()[oid].get();
      internal_outputs_to_delete.insert(internal_outputs_to_delete.end(),
                                        op->outputs.begin(), op->outputs.end());
      ir::ClearOpInPlace(model, op);
      ABSL_RETURN_IF_ERROR(model->RemoveOp(oid));
    }
  }
  for (::ml_drift::ir::IrTensorId out_id : internal_outputs_to_delete) {
    ABSL_RETURN_IF_ERROR(
        ir::DeleteOrphanedTensor(model, out_id, orig_graph_outputs));
  }

  dead_tensor_worklist.insert(dead_tensor_worklist.end(),
                              match.dead_tensor_candidates.begin(),
                              match.dead_tensor_candidates.end());
  return absl::OkStatus();
}

}  // namespace

absl::Status FuseSplitSdpaCacheUpdate(
    ::ml_drift::GraphFloat32* graph,
    const IsBufferStorageTensorFn& is_buffer_storage_tensor) {
  if (graph == nullptr || !HasRuntimeBatchedMatMul(graph)) {
    return absl::OkStatus();
  }

  const CommonOpNames& op_names = GetCommonOpNames();
  absl::flat_hash_set<::ml_drift::ValueId> orig_graph_outputs;
  for (const ::ml_drift::Value* out : graph->outputs()) {
    if (out != nullptr) {
      orig_graph_outputs.insert(out->id);
    }
  }

  absl::flat_hash_map<::ml_drift::NodeId, size_t> node_order;
  const std::vector<::ml_drift::Node*> nodes = graph->nodes();
  node_order.reserve(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i] != nullptr) {
      node_order.emplace(nodes[i]->id, i);
    }
  }

  std::vector<SplitSdpaSubgraphMatch<GraphFloat32Traits>> matches;
  absl::flat_hash_set<::ml_drift::NodeId> matched_node_ids;
  auto can_reuse_transpose = [&](::ml_drift::Node* transpose_node,
                                 ::ml_drift::Node* add_node) {
    auto tr_it = node_order.find(transpose_node->id);
    auto add_it = node_order.find(add_node->id);
    return tr_it != node_order.end() && add_it != node_order.end() &&
           tr_it->second < add_it->second;
  };
  auto extra_validate = [](const ValueProjectionMatch<GraphFloat32Traits>&,
                           const MaskedLogitsMatch<GraphFloat32Traits>&,
                           ::ml_drift::Value*, bool) { return true; };

  for (::ml_drift::Node* node : nodes) {
    std::optional<SplitSdpaSubgraphMatch<GraphFloat32Traits>> match =
        TryMatchSplitSdpaSubgraph<GraphFloat32Traits>(
            graph, node, orig_graph_outputs, matched_node_ids,
            is_buffer_storage_tensor, op_names, can_reuse_transpose,
            extra_validate);
    if (match.has_value()) {
      matches.push_back(std::move(*match));
    }
  }

  if (matches.empty()) {
    return absl::OkStatus();
  }

  ABSL_VLOG(1) << "FuseSplitSdpaCacheUpdate: fusing " << matches.size()
               << " sliding-window SDPA subgraph(s) into "
               << kFusedSdpaCacheUpdateType << ".";

  std::vector<::ml_drift::ValueId> dead_value_worklist;
  for (const auto& match : matches) {
    ABSL_RETURN_IF_ERROR(RewriteSplitSdpaMatchGraphFloat32(
        graph, match, op_names, dead_value_worklist));
  }
  return PruneDeadNodes(graph, std::move(dead_value_worklist),
                        orig_graph_outputs);
}

namespace ir {

absl::Status FuseSplitSdpaCacheUpdate(
    ::ml_drift::ir::IrModel* model,
    const IsBufferStorageTensorFn& is_buffer_storage_tensor) {
  if (model == nullptr || !HasRuntimeBatchedMatMul(model)) {
    return absl::OkStatus();
  }

  const CommonOpNames& op_names = GetCommonOpNames();
  absl::flat_hash_set<::ml_drift::ir::IrTensorId> orig_graph_outputs(
      model->outputs().begin(), model->outputs().end());

  std::vector<SplitSdpaSubgraphMatch<IrModelTraits>> matches;
  absl::flat_hash_set<::ml_drift::ir::IrOpId> matched_op_ids;
  auto can_reuse_transpose = [](::ml_drift::ir::IrOp* transpose_op,
                                ::ml_drift::ir::IrOp* add_node) {
    return transpose_op->id < add_node->id;
  };
  auto extra_validate = [&](const ValueProjectionMatch<IrModelTraits>& vp,
                            const MaskedLogitsMatch<IrModelTraits>& ml,
                            ::ml_drift::ir::IrTensorId reused_v_transposed,
                            bool needs_fresh_transpose) {
    if (needs_fresh_transpose) {
      if (vp.bmm_new_v->id >= vp.add_node->id) {
        return false;
      }
      const ::ml_drift::ir::IrTensor* vn_t = model->tensor(vp.value_new);
      if (vn_t == nullptr ||
          (vn_t->producer.has_value() && *vn_t->producer >= vp.bmm_new_v->id)) {
        return false;
      }
    }
    const ::ml_drift::ir::IrTensorId v_in =
        IrModelTraits::IsValidTensor(model, reused_v_transposed)
            ? reused_v_transposed
            : vp.value_new;
    const ::ml_drift::ir::IrTensorId input_tids[7] = {
        ml.query,
        ml.key_cache,
        vp.value_cache,
        ml.key_new,
        v_in,
        ml.mask_raw,
        ml.matched_param.param_raw,
    };
    for (::ml_drift::ir::IrTensorId tid : input_tids) {
      const ::ml_drift::ir::IrTensor* t = model->tensor(tid);
      if (t == nullptr ||
          (t->producer.has_value() && *t->producer >= vp.add_node->id)) {
        return false;
      }
    }
    return true;
  };

  for (size_t i = 0; i < model->ops().size(); ++i) {
    std::optional<SplitSdpaSubgraphMatch<IrModelTraits>> match =
        TryMatchSplitSdpaSubgraph<IrModelTraits>(
            model, model->ops()[i].get(), orig_graph_outputs, matched_op_ids,
            is_buffer_storage_tensor, op_names, can_reuse_transpose,
            extra_validate);
    if (match.has_value()) {
      matches.push_back(std::move(*match));
    }
  }

  if (matches.empty()) {
    return absl::OkStatus();
  }

  ABSL_VLOG(1) << "ir::FuseSplitSdpaCacheUpdate: fusing " << matches.size()
               << " sliding-window SDPA subgraph(s) into "
               << kFusedSdpaCacheUpdateType << ".";

  std::vector<::ml_drift::ir::IrTensorId> dead_tensor_worklist;
  for (const auto& match : matches) {
    ABSL_RETURN_IF_ERROR(RewriteSplitSdpaMatchIrModel(
        model, match, orig_graph_outputs, op_names, dead_tensor_worklist));
  }
  return ir::PruneDeadOps(model, std::move(dead_tensor_worklist),
                          orig_graph_outputs);
}

}  // namespace ir
}  // namespace litert::ml_drift
