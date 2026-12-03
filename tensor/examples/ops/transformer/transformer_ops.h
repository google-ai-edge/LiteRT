/* Copyright 2025 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/source_location.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_graph.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

// Applies the split-half variant of Rotary Position Embedding (RoPE).
//
// In this variant, the last dimension (head_dim) is split into two halves:
// x = [x1, x2]. The rotated tensor is defined as: rotated = [-x2, x1].
// The output is computed as: x * cos + rotated * sin.
template <class... Mixins>
Tensor<Mixins...> RoPE(const Tensor<Mixins...>& x, const Tensor<Mixins...>& cos,
                       const Tensor<Mixins...>& sin) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(x, cos, sin));
  graph::ScopeGuard scope("rope");
  scope.Bind("input", x.GetRaw())
      .Bind("cos", cos.GetRaw())
      .Bind("sin", sin.GetRaw());

  // We assume a shape of [batch, ..., head_dim].
  const Shape& x_shape = x.GetShape();
  if (x_shape.empty()) {
    return absl::InvalidArgumentError(
        "RoPE expects input `x` with rank >= 1, got scalar.");
  }
  if (x_shape.back() <= 0 || x_shape.back() % 2 != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("RoPE expects an even last dimension (head_dim), got ",
                     x_shape.back(), "."));
  }
  const int last_axis = static_cast<int>(x_shape.size()) - 1;
  const int half_dim = x_shape[last_axis] / 2;
  const Shape slice_size = [&] {
    Shape s = x_shape;
    s.back() = half_dim;
    return s;
  }();

  // Split x in half along head_dim.
  std::vector<int> slice_begin(x_shape.size(), 0);
  Tensor x1 = Slice(x, slice_begin, slice_size);
  slice_begin.back() = half_dim;
  Tensor x2 = Slice(x, slice_begin, slice_size);

  Tensor neg_x2 = Neg(x2);
  Tensor rotated = Concatenation({neg_x2, x1}, last_axis);

  Tensor x_cos = Mul(x, cos);
  Tensor rotated_sin = Mul(rotated, sin);
  Tensor out = Add(x_cos, rotated_sin);
  scope.Bind("output", out.GetRaw());
  return out;
}

template <class... Mixins>
Tensor<Mixins...> RotaryEmbedding(const Tensor<Mixins...>& input,
                                  const Tensor<Mixins...>& segment_pos,
                                  float min_timescale, float max_timescale) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(input, segment_pos));
  auto op = std::make_shared<graph::RotaryEmbeddingOperation>();
  RegisterMixins<Mixins...>(op);
  op->min_timescale = min_timescale;
  op->max_timescale = max_timescale;
  op->inputs = {input.GetRaw(), segment_pos.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

// Parameters for decomposed Rotary Position Embedding (RoPE) using
// precomputed `cos` and `sin` tables.
template <class... Mixins>
struct RopeCosSinParams {
  Tensor<Mixins...> cos;
  Tensor<Mixins...> sin;
};

// Parameters for the fused `RotaryEmbedding` op using a runtime `position_ids`
// tensor and timescale bounds.
template <class... Mixins>
struct RotaryEmbeddingParams {
  Tensor<Mixins...> position_ids;
  float min_timescale = 1.0f;
  float max_timescale = 10000.0f;
};

template <class... Mixins>
Tensor<Mixins...> RoPE(const Tensor<Mixins...>& x,
                       const RopeCosSinParams<Mixins...>& params) {
  return RoPE(x, params.cos, params.sin);
}

template <class... Mixins>
Tensor<Mixins...> RoPE(const Tensor<Mixins...>& x,
                       const RotaryEmbeddingParams<Mixins...>& params) {
  return RotaryEmbedding(x, params.position_ids, params.min_timescale,
                         params.max_timescale);
}

// Computes the Swish (SiLU) activation function: x * sigmoid(x).
template <class... Mixins>
Tensor<Mixins...> Swish(Tensor<Mixins...> x) {
  graph::ScopeGuard scope("swish");
  scope.Bind("input", x.GetRaw());
  Tensor out = Mul(x, Logistic(x));
  scope.Bind("output", out.GetRaw());
  return out;
}

enum class FFNActivation {
  kSwish,
  kGeluApproximate,
};

// Applies a Gated Feed-Forward Network (SwiGLU or GeGLU).
//
// x: input activations of shape [..., embed_dim].
// gate_weight: gate projection of shape [hidden_dim, embed_dim].
// up_weight: up projection of shape [hidden_dim, embed_dim].
// down_weight: down projection of shape [embed_dim, hidden_dim].
// activation: activation applied to the gate branch.
//
// Returns a tensor of shape [..., embed_dim].
template <class... Mixins>
Tensor<Mixins...> FeedForward(Tensor<Mixins...> x,
                              Tensor<Mixins...> gate_weight,
                              Tensor<Mixins...> up_weight,
                              Tensor<Mixins...> down_weight,
                              FFNActivation activation) {
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckTensors(x, gate_weight, up_weight, down_weight));
  graph::ScopeGuard scope("feed_forward");
  scope.Bind("input", x.GetRaw())
      .Bind("gate_weight", gate_weight.GetRaw())
      .Bind("up_weight", up_weight.GetRaw())
      .Bind("down_weight", down_weight.GetRaw())
      .Attr("activation", activation == FFNActivation::kGeluApproximate
                              ? "gelu_approximate"
                              : "swish");
  Tensor gate = FullyConnected(x, gate_weight);
  Tensor up = FullyConnected(x, up_weight);
  Tensor activated_gate = activation == FFNActivation::kGeluApproximate
                              ? Gelu(gate, /*approximate=*/true)
                              : Swish(gate);
  Tensor intermediate = Mul(activated_gate, up);
  Tensor out = FullyConnected(intermediate, down_weight, kActNone, true);
  scope.Bind("output", out.GetRaw());
  return out;
}

// Repeats each KV head for Grouped-Query Attention (GQA), keeping the copies
// of a head adjacent.
//
// x: KV tensor of shape [batch, num_kv_heads, seq_len, head_dim].
// num_groups: number of query heads sharing a KV head.
//
// For 2 batches, 2 KV heads and 3 groups:
//
//    A B -> A A A B B B
//    C D -> C C C D D D
//
// Returns a tensor of shape [batch, num_kv_heads * num_groups, seq_len,
// head_dim], or an error tensor if `x` is not rank 4.
template <class... Mixins>
Tensor<Mixins...> RepeatKVHeads(const Tensor<Mixins...>& x, int num_groups) {
  LRT_TENSOR_RETURN_IF_ERROR(x);
  const Shape& shape = x.GetShape();
  if (shape.size() != 4) {
    return Tensor<Mixins...>(graph::ErrorTensor(absl::InvalidArgumentError(
        absl::StrCat("RepeatKVHeads expects a rank 4 input of shape [batch, "
                     "num_kv_heads, seq_len, head_dim], got rank ",
                     shape.size(), "."))));
  }
  if (num_groups <= 1) {
    return x;
  }
  graph::ScopeGuard scope("repeat_kv_heads");
  scope.Bind("input", x.GetRaw()).Attr("num_groups", num_groups);
  const int batch_size = shape[0];
  const int num_kv_heads = shape[1];
  const int head_dim = shape[3];

  if (num_kv_heads == 1) {
    Tensor out = Tile(x, {1, num_groups, 1, 1});
    scope.Bind("output", out.GetRaw());
    return out;
  }

  Tensor reshaped =
      Reshape(x, {batch_size * num_kv_heads, 1, kInferredDim, head_dim});
  Tensor tiled = Tile(reshaped, {1, num_groups, 1, 1});
  Tensor out = Reshape(
      tiled, {batch_size, num_kv_heads * num_groups, kInferredDim, head_dim});
  scope.Bind("output", out.GetRaw());
  return out;
}

// Computes scaled dot-product attention:
// Attention(Q, K, V) = softmax(soft_cap(Q * K^T * scale) + mask) * V
//
// attention_mask: added to the logits after soft-capping; broadcastable to
//   [..., num_heads, seq_len_q, seq_len_kv]. An invalid tensor (the default)
//   means no mask is applied.
// scale: if set, the logits are multiplied by it; the logits are left as-is
//   otherwise.
// soft_cap: if set, logits are squashed through tanh(x / cap) * cap.
// datatype: type of the scale and cap constants; deduced from `q` when unset.
//   It is only used when `scale` or `soft_cap` requires a constant to be
//   materialized; in that case an untyped `q` and an unset `datatype` are an
//   error, as there is nothing left to deduce the constant type from.
// adj_v: if true, v has shape [..., num_kv_heads, head_dim, seq_len_kv] and is
//   transposed on its last two axes in the final matmul.
//
// Expected tensor shapes (any leading dimensions are batch dimensions, shared
// by q, k and v):
//   q: [..., num_heads, seq_len_q, head_dim]
//   k: [..., num_kv_heads, seq_len_kv, head_dim]
//   v: [..., num_kv_heads, seq_len_kv, head_dim]
//   output: [..., num_heads, seq_len_q, head_dim]
//
// Note: Grouped-query attention: when `num_kv_heads` < `num_heads`, `num_heads`
// must be a multiple of `num_kv_heads` and query head `h` attends to KV head
// `h / (num_heads / num_kv_heads)` (i.e. the copies of a KV head are adjacent).
//
namespace internal {

inline bool IsFloatType(Type type) {
  return type == Type::kFP16 || type == Type::kBF16 || type == Type::kFP32 ||
         type == Type::kFP64;
}

inline Type PromoteSubFp32(Type type) {
  return (type == Type::kFP16 || type == Type::kBF16) ? Type::kFP32 : type;
}

}  // namespace internal

// Returns an error tensor if the constant type cannot be resolved or if
// `soft_cap` is zero.
template <class... Mixins>
Tensor<Mixins...> ScaledDotProductAttention(
    const Tensor<Mixins...>& q, const Tensor<Mixins...>& k,
    const Tensor<Mixins...>& v,
    const Tensor<Mixins...>& attention_mask = TensorHandle::Invalid(),
    std::optional<float> scale = std::nullopt,
    std::optional<float> soft_cap = std::nullopt,
    Type datatype = Type::kUnknown, bool adj_v = false,
    std::optional<Type> softmax_type = std::nullopt) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(q, k, v));
  if (softmax_type.has_value() && !internal::IsFloatType(*softmax_type)) {
    return TensorHandle(absl::InvalidArgumentError(
        "ScaledDotProductAttention `softmax_type` must be a floating-point "
        "type."));
  }
  graph::ScopeGuard scope("sdpa");
  scope.Bind("q", q.GetRaw()).Bind("k", k.GetRaw()).Bind("v", v.GetRaw());
  if (attention_mask != TensorHandle::Invalid()) {
    LRT_TENSOR_RETURN_IF_ERROR(attention_mask);
    scope.Bind("attention_mask", attention_mask.GetRaw());
  }
  if (scale.has_value()) {
    scope.Attr("scale", static_cast<double>(*scale));
  }
  if (soft_cap.has_value()) {
    scope.Attr("soft_cap", static_cast<double>(*soft_cap));
  }

  // Grouped-query attention: fold the query heads that share a KV head into
  // the rows of the matrix multiplication. Tensors are [..., heads, seq,
  // head_dim]; any leading dimensions are batch dimensions shared by q and k.
  struct GroupedDims {
    int num_heads;
    int num_kv_heads;
    int seq_len_q;
    int head_dim;
    int num_groups() const { return num_heads / num_kv_heads; }
  };
  const Shape& q_shape = q.GetShape();
  const Shape& k_shape = k.GetShape();
  const size_t rank = q_shape.size();
  const size_t head_axis = rank >= 3 ? rank - 3 : 0;
  // Only set when the query heads are grouped.
  std::optional<GroupedDims> grouped;
  if (rank >= 3 && k_shape.size() == rank &&
      std::equal(q_shape.begin(), q_shape.begin() + head_axis,
                 k_shape.begin()) &&
      k_shape[head_axis] > 0 && q_shape[head_axis] != k_shape[head_axis] &&
      q_shape[head_axis] % k_shape[head_axis] == 0) {
    grouped = GroupedDims{.num_heads = q_shape[head_axis],
                          .num_kv_heads = k_shape[head_axis],
                          .seq_len_q = q_shape[head_axis + 1],
                          .head_dim = q_shape[head_axis + 2]};
  }
  // Returns the batch dimensions of `q` followed by `heads, rows, cols`.
  auto BatchDimsShape = [&](int heads, int rows, int cols) {
    std::vector<int> shape(q_shape.begin(), q_shape.begin() + head_axis);
    shape.insert(shape.end(), {heads, rows, cols});
    return shape;
  };

  Tensor<Mixins...> q_rows = q;
  if (grouped) {
    // [..., H, Sq, D] -> [..., Hkv, G * Sq, D]
    q_rows =
        Reshape(q, BatchDimsShape(grouped->num_kv_heads,
                                  grouped->num_groups() * grouped->seq_len_q,
                                  grouped->head_dim));
  }
  const bool need_unfold_for_mask =
      grouped.has_value() && (grouped->seq_len_q != 1 ||
                              (attention_mask != TensorHandle::Invalid() &&
                               attention_mask.GetShape().size() == rank &&
                               (attention_mask.GetShape()[head_axis] > 1 ||
                                attention_mask.GetShape()[head_axis + 1] > 1)));
  Tensor scores = BatchMatMul(q_rows, k, /*adj_x=*/false, /*adj_y=*/true);
  LRT_TENSOR_RETURN_IF_ERROR(scores);
  if (need_unfold_for_mask) {
    // [..., Hkv, G * Sq, Skv] -> [..., H, Sq, Skv] so that the mask broadcasts.
    scores = Reshape(scores, BatchDimsShape(grouped->num_heads,
                                            grouped->seq_len_q, kInferredDim));
  }

  if (softmax_type.has_value()) {
    scores = Cast(scores, *softmax_type);
    datatype = *softmax_type;
  } else if (datatype == Type::kUnknown) {
    datatype = q.GetType();
  }

  const bool scale_constant_needed = scale.has_value() && *scale != 1.0f;
  if (datatype == Type::kUnknown &&
      (scale_constant_needed || soft_cap.has_value())) {
    return TensorHandle(absl::InvalidArgumentError(
        "ScaledDotProductAttention cannot deduce the type of the scale and "
        "soft cap constants from an untyped `q`; pass `datatype` "
        "explicitly."));
  }

  if (scale_constant_needed) {
    Tensor<Mixins...> scale_tensor(
        {.type = datatype, .shape = {1}, .buffer = *scale});
    scores = Mul(scores, scale_tensor);
  }

  if (soft_cap.has_value()) {
    const float cap = *soft_cap;
    if (cap == 0.0f) {
      return TensorHandle(absl::InvalidArgumentError(
          "ScaledDotProductAttention `soft_cap` must not be zero."));
    }
    Tensor<Mixins...> cap_tensor(
        {.type = datatype, .shape = {1}, .buffer = cap});
    Tensor<Mixins...> inv_cap_tensor(
        {.type = datatype, .shape = {1}, .buffer = 1.0f / cap});
    Tensor scaled_scores = Mul(scores, inv_cap_tensor);
    Tensor tanh_scores = Tanh(scaled_scores);
    scores = Mul(tanh_scores, cap_tensor);
  }

  if (attention_mask != TensorHandle::Invalid()) {
    Tensor<Mixins...> mask = softmax_type.has_value()
                                 ? Cast(attention_mask, *softmax_type)
                                 : attention_mask;
    scores = Add(scores, mask);
  }
  scope.Bind("scores", scores);

  Tensor attention_weights = Softmax(scores);
  scope.Bind("attn_weights", attention_weights);
  if (need_unfold_for_mask) {
    attention_weights =
        Reshape(attention_weights,
                BatchDimsShape(grouped->num_kv_heads,
                               grouped->num_groups() * grouped->seq_len_q,
                               kInferredDim));
  }
  if (v.GetType() != Type::kUnknown) {
    attention_weights = Cast(attention_weights, v.GetType());
  }

  Tensor out =
      BatchMatMul(attention_weights, v, /*adj_x=*/false, /*adj_y=*/adj_v);
  if (grouped) {
    out = Reshape(out, BatchDimsShape(grouped->num_heads, grouped->seq_len_q,
                                      grouped->head_dim));
  }
  scope.Bind("output", out.GetRaw());
  return out;
}

// Computes scaled dot-product attention over a split `[key_cache; k_cur]` and
// `[value_cache; v_cur]` KV sequence without concatenating the full KV cache
// tensors (`O(cache_len * head_dim)` copy avoided on every decode step):
//   scores = [q @ key_cache^T, q @ k_cur^T]
//   probs  = softmax(soft_cap(scores * scale) + attention_mask)
//   out    = probs[..., :-Sq] @ value_cache + probs[..., -Sq:] @ v_cur
//
// Uses relative end/begin slice indices (`-1 - Sq` and `-Sq`) so dynamic KV
// cache reshaping (`active_len <= cache_capacity`) works without recompilation.
template <class... Mixins>
Tensor<Mixins...> ScaledDotProductAttentionWithKvCache(
    const Tensor<Mixins...>& q, const Tensor<Mixins...>& key_cache,
    const Tensor<Mixins...>& k_cur, const Tensor<Mixins...>& value_cache,
    const Tensor<Mixins...>& v_cur,
    const Tensor<Mixins...>& attention_mask = TensorHandle::Invalid(),
    std::optional<float> scale = std::nullopt,
    std::optional<float> soft_cap = std::nullopt,
    Type datatype = Type::kUnknown) {
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckTensors(q, key_cache, k_cur, value_cache, v_cur));
  const Shape& q_shape = q.GetShape();
  const Shape& k_cur_shape = k_cur.GetShape();
  const Shape& k_cache_shape = key_cache.GetShape();
  const size_t rank = q_shape.size();
  if (rank < 3 || k_cur_shape.size() != rank || k_cache_shape.size() != rank ||
      k_cache_shape[rank - 2] <= 0 || k_cur_shape[rank - 2] <= 0) {
    Tensor<Mixins...> k_all =
        Concatenation({key_cache, k_cur}, static_cast<int>(rank - 2));
    Tensor<Mixins...> v_all =
        Concatenation({value_cache, v_cur}, static_cast<int>(rank - 2));
    return ScaledDotProductAttention(q, k_all, v_all, attention_mask, scale,
                                     soft_cap, datatype);
  }

  graph::ScopeGuard scope("sdpa_kv_cache");
  const size_t head_axis = rank - 3;
  const int num_heads = q_shape[head_axis];
  const int num_kv_heads = k_cur_shape[head_axis];
  const int seq_len_q = q_shape[head_axis + 1];
  const int seq_len_cur = k_cur_shape[head_axis + 1];
  const int head_dim = q_shape[head_axis + 2];
  const bool is_grouped =
      num_kv_heads > 0 && num_heads != num_kv_heads &&
      num_heads % num_kv_heads == 0 &&
      std::equal(q_shape.begin(), q_shape.begin() + head_axis,
                 k_cur_shape.begin());
  const int num_groups = is_grouped ? (num_heads / num_kv_heads) : 1;
  const int q_rows_dim = num_groups * seq_len_q;

  auto BatchDimsShape = [&](int heads, int rows, int cols) {
    std::vector<int> shape(q_shape.begin(), q_shape.begin() + head_axis);
    shape.insert(shape.end(), {heads, rows, cols});
    return shape;
  };

  Tensor<Mixins...> q_rows =
      is_grouped
          ? Reshape(q, BatchDimsShape(num_kv_heads, q_rows_dim, head_dim))
          : q;
  Tensor<Mixins...> scores_cache =
      BatchMatMul(q_rows, key_cache, /*adj_x=*/false, /*adj_y=*/true);
  Tensor<Mixins...> scores_cur =
      BatchMatMul(q_rows, k_cur, /*adj_x=*/false, /*adj_y=*/true);
  Tensor<Mixins...> scores = Concatenation({scores_cache, scores_cur},
                                           /*axis=*/static_cast<int>(rank - 1));

  const bool need_unfold_for_mask =
      is_grouped &&
      (seq_len_q != 1 || (attention_mask != TensorHandle::Invalid() &&
                          attention_mask.GetShape().size() == rank &&
                          (attention_mask.GetShape()[head_axis] > 1 ||
                           attention_mask.GetShape()[head_axis + 1] > 1)));
  if (need_unfold_for_mask) {
    scores =
        Reshape(scores, BatchDimsShape(num_heads, seq_len_q, kInferredDim));
  }

  const bool scale_constant_needed = scale.has_value() && *scale != 1.0f;
  if (datatype == Type::kUnknown) {
    datatype = q.GetType();
  }
  if (datatype == Type::kUnknown &&
      (scale_constant_needed || soft_cap.has_value())) {
    return TensorHandle(absl::InvalidArgumentError(
        "ScaledDotProductAttentionWithKvCache cannot deduce constant type."));
  }
  if (scale_constant_needed) {
    Tensor<Mixins...> scale_tensor(
        {.type = datatype, .shape = {1}, .buffer = *scale});
    scores = Mul(scores, scale_tensor);
  }
  if (soft_cap.has_value()) {
    const float cap = *soft_cap;
    if (cap == 0.0f) {
      return TensorHandle(absl::InvalidArgumentError(
          "ScaledDotProductAttentionWithKvCache `soft_cap` must not be zero."));
    }
    Tensor<Mixins...> cap_tensor(
        {.type = datatype, .shape = {1}, .buffer = cap});
    Tensor<Mixins...> inv_cap_tensor(
        {.type = datatype, .shape = {1}, .buffer = 1.0f / cap});
    scores = Mul(Tanh(Mul(scores, inv_cap_tensor)), cap_tensor);
  }
  if (attention_mask != TensorHandle::Invalid()) {
    LRT_TENSOR_RETURN_IF_ERROR(attention_mask);
    scores = Add(scores, attention_mask);
  }

  Tensor<Mixins...> probs = Softmax(scores);
  if (need_unfold_for_mask) {
    probs =
        Reshape(probs, BatchDimsShape(num_kv_heads, q_rows_dim, kInferredDim));
  }

  const int probs_heads = is_grouped ? num_kv_heads : num_heads;
  std::vector<int> cache_begin(rank, 0);
  std::vector<int> cache_size =
      BatchDimsShape(probs_heads, q_rows_dim, -1 - seq_len_cur);
  std::vector<int> cur_begin(rank, 0);
  cur_begin.back() = -seq_len_cur;
  std::vector<int> cur_size =
      BatchDimsShape(probs_heads, q_rows_dim, seq_len_cur);

  Tensor<Mixins...> probs_cache = Slice(probs, cache_begin, cache_size);
  Tensor<Mixins...> probs_cur = Slice(probs, cur_begin, cur_size);
  Tensor<Mixins...> out_cache =
      BatchMatMul(probs_cache, value_cache, /*adj_x=*/false, /*adj_y=*/false);
  Tensor<Mixins...> out_cur =
      BatchMatMul(probs_cur, v_cur, /*adj_x=*/false, /*adj_y=*/false);
  Tensor<Mixins...> out = Add(out_cache, out_cur);
  if (is_grouped) {
    out = Reshape(out, BatchDimsShape(num_heads, seq_len_q, head_dim));
  }
  scope.Bind("output", out.GetRaw());
  return out;
}

// Causal & sliding-window KV-tiled SDPA for uncached prefill (`Sq == Skv`):
// partitions queries into blocks `[q0, q1)` of `tile_q` tokens and slices `K`,
// `V`, and `attention_mask` to `[kv_begin, q1)`, where
// `kv_begin = sliding_window > 0 ? max(0, q0 - sliding_window + 1) : 0`
// (aligned down to 16), eliminating masked upper-triangular and out-of-window
// lower-triangular FLOPs and keeping score tiles inside CPU L2/L3 cache.
template <class... Mixins>
Tensor<Mixins...> TiledCausalScaledDotProductAttention(
    const Tensor<Mixins...>& q, const Tensor<Mixins...>& k,
    const Tensor<Mixins...>& v,
    const Tensor<Mixins...>& attention_mask = TensorHandle::Invalid(),
    std::optional<float> scale = std::nullopt,
    std::optional<float> soft_cap = std::nullopt, int sliding_window = 0,
    int tile_q = 128) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(q, k, v));
  const Shape& q_shape = q.GetShape();
  const Shape& k_shape = k.GetShape();
  const Shape& v_shape = v.GetShape();
  if (q_shape.size() != 4 || k_shape.size() != 4 || v_shape.size() != 4 ||
      tile_q <= 0 || q_shape[2] != k_shape[2] || k_shape[2] != v_shape[2] ||
      q_shape[2] <= tile_q || attention_mask == TensorHandle::Invalid() ||
      attention_mask.GetShape().size() != 4) {
    return ScaledDotProductAttention(q, k, v, attention_mask, scale, soft_cap);
  }
  const int batch = q_shape[0];
  const int num_heads = q_shape[1];
  const int num_kv_heads = k_shape[1];
  const int seq_len = q_shape[2];
  const int head_dim = q_shape[3];
  const Shape& mask_shape = attention_mask.GetShape();
  if (mask_shape[3] != seq_len ||
      (mask_shape[2] != seq_len && mask_shape[2] != 1)) {
    return ScaledDotProductAttention(q, k, v, attention_mask, scale, soft_cap);
  }

  std::vector<Tensor<Mixins...>> out_tiles;
  out_tiles.reserve((seq_len + tile_q - 1) / tile_q);
  for (int q0 = 0; q0 < seq_len; q0 += tile_q) {
    const int q1 = std::min(seq_len, q0 + tile_q);
    const int q_len = q1 - q0;
    int kv_begin =
        sliding_window > 0 ? std::max(0, q0 - sliding_window + 1) : 0;
    kv_begin = (kv_begin / 16) * 16;
    const int kv_len = q1 - kv_begin;

    Tensor<Mixins...> q_tile =
        Slice(q, {0, 0, q0, 0}, {batch, num_heads, q_len, head_dim});
    Tensor<Mixins...> k_tile =
        (kv_begin == 0 && q1 == seq_len)
            ? k
            : Slice(k, {0, 0, kv_begin, 0},
                    {batch, num_kv_heads, kv_len, head_dim});
    Tensor<Mixins...> v_tile =
        (kv_begin == 0 && q1 == seq_len)
            ? v
            : Slice(v, {0, 0, kv_begin, 0},
                    {batch, num_kv_heads, kv_len, head_dim});
    const int mask_q0 = mask_shape[2] == 1 ? 0 : q0;
    const int mask_q_len = mask_shape[2] == 1 ? 1 : q_len;
    Tensor<Mixins...> mask_tile =
        Slice(attention_mask, {0, 0, mask_q0, kv_begin},
              {mask_shape[0], mask_shape[1], mask_q_len, kv_len});

    out_tiles.push_back(ScaledDotProductAttention(q_tile, k_tile, v_tile,
                                                  mask_tile, scale, soft_cap));
  }
  // XNNPACK's `concatenate` node accepts at most 5 inputs per node; reduce in
  // 4-way fan-in stages so arbitrarily many query tiles work cleanly.
  while (out_tiles.size() > 1) {
    std::vector<Tensor<Mixins...>> next_tiles;
    next_tiles.reserve((out_tiles.size() + 3) / 4);
    for (size_t i = 0; i < out_tiles.size(); i += 4) {
      const size_t count = std::min<size_t>(4, out_tiles.size() - i);
      if (count == 1) {
        next_tiles.push_back(out_tiles[i]);
      } else {
        next_tiles.push_back(
            Concatenation(absl::MakeSpan(&out_tiles[i], count), /*axis=*/2));
      }
    }
    out_tiles = std::move(next_tiles);
  }
  return out_tiles.front();
}

template <class... Mixins>
Tensor<Mixins...> RmsNorm(const Tensor<Mixins...>& input,
                          const Tensor<Mixins...>& scale,
                          const Tensor<Mixins...>& epsilon) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(input, epsilon));
  if (scale != TensorHandle::Invalid()) {
    LRT_TENSOR_RETURN_IF_ERROR(scale);
  }
  auto op = std::make_shared<graph::RmsNormOperation>();
  RegisterMixins<Mixins...>(op);
  op->inputs = {input.GetRaw(), scale.GetRaw(), epsilon.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> FillSegmentPos(const Tensor<Mixins...>& params,
                                 const std::vector<int>& shape, int param_index,
                                 Type output_type = Type::kI32) {
  auto op = std::make_shared<graph::FillSegmentPosOperation>();
  RegisterMixins<Mixins...>(op);
  op->param_index = param_index;
  op->inputs = {params.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = shape;
  output_info.type = output_type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> FillAttentionMask(const Tensor<Mixins...>& params,
                                    const std::vector<int>& shape,
                                    bool is_local, int sliding_window_size,
                                    bool is_decode = false) {
  auto op = std::make_shared<graph::FillAttentionMaskOperation>();
  RegisterMixins<Mixins...>(op);
  op->is_local = is_local;
  op->sliding_window_size = sliding_window_size;
  op->is_decode = is_decode;
  op->inputs = {params.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = shape;
  output_info.type = Type::kFP32;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> FillRopeCosSin(
    int seq_len, int head_dim, float rope_base) {
  auto op = std::make_shared<graph::FillRopeCosSinOperation>();
  RegisterMixins<Mixins...>(op);
  op->rope_base = rope_base;

  auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
  op->outputs_group = out_group;
  out_group->producer = op;

  std::pair<Tensor<Mixins...>, Tensor<Mixins...>> outputs{
      Tensor<Mixins...>(graph::GetTensor(0, out_group)),
      Tensor<Mixins...>(graph::GetTensor(1, out_group))};

  graph::TensorInformation& cos_info = *GetInfo(outputs.first.GetRaw());
  cos_info.shape = {1, 1, seq_len, head_dim};
  cos_info.type = Type::kFP32;
  graph::TensorInformation& sin_info = *GetInfo(outputs.second.GetRaw());
  sin_info.shape = {1, 1, seq_len, head_dim};
  sin_info.type = Type::kFP32;

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> AddValuesToKvCache(
    const Tensor<Mixins...>& key_cache, const Tensor<Mixins...>& value_cache,
    const Tensor<Mixins...>& key, const Tensor<Mixins...>& value,
    const Tensor<Mixins...>& params, int num_of_kv_heads,
    int kv_cache_batch_size, int cache_size, int head_dimension,
    int token_index_offset, int active_tokens) {
  auto op = std::make_shared<graph::AddValuesToKvCacheOperation>();
  RegisterMixins<Mixins...>(op);
  op->num_of_kv_heads = num_of_kv_heads;
  op->kv_cache_batch_size = kv_cache_batch_size;
  op->token_index_offset = token_index_offset;
  op->active_tokens = active_tokens;
  op->cache_size = cache_size;
  op->head_dimension = head_dimension;
  op->inputs = {key_cache.GetRaw(), value_cache.GetRaw(), key.GetRaw(),
                value.GetRaw(), params.GetRaw()};

  auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
  op->outputs_group = out_group;
  out_group->producer = op;
  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(2);

  const graph::TensorInformation& key_cache_info = *GetInfo(key_cache.GetRaw());
  auto& output_key_cache_info = out_group->tensor_infos[0];
  output_key_cache_info.shape = key_cache_info.shape;
  output_key_cache_info.type = key_cache_info.type;
  outputs.emplace_back(graph::GetTensor(0, out_group));

  const graph::TensorInformation& value_cache_info =
      *GetInfo(value_cache.GetRaw());
  auto& output_value_cache_info = out_group->tensor_infos[1];
  output_value_cache_info.shape = value_cache_info.shape;
  output_value_cache_info.type = value_cache_info.type;
  outputs.emplace_back(graph::GetTensor(1, out_group));

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> AddValuesToCache(
    const Tensor<Mixins...>& key_cache, const Tensor<Mixins...>& value_cache,
    const Tensor<Mixins...>& key, const Tensor<Mixins...>& value,
    const Tensor<Mixins...>& params, int num_of_kv_heads,
    int kv_cache_batch_size, int cache_size, int head_dimension,
    int token_index_offset, int active_tokens) {
  auto op = std::make_shared<graph::AddValuesToCacheOperation>();
  RegisterMixins<Mixins...>(op);
  op->num_of_kv_heads = num_of_kv_heads;
  op->kv_cache_batch_size = kv_cache_batch_size;
  op->token_index_offset = token_index_offset;
  op->active_tokens = active_tokens;
  op->cache_size = cache_size;
  op->head_dimension = head_dimension;
  op->inputs = {key_cache.GetRaw(), value_cache.GetRaw(), key.GetRaw(),
                value.GetRaw(), params.GetRaw()};

  auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
  op->outputs_group = out_group;
  out_group->producer = op;
  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(2);

  const graph::TensorInformation& key_cache_info = *GetInfo(key_cache.GetRaw());
  auto& output_key_cache_info = out_group->tensor_infos[0];
  output_key_cache_info.shape = key_cache_info.shape;
  output_key_cache_info.type = key_cache_info.type;
  outputs.emplace_back(graph::GetTensor(0, out_group));

  const graph::TensorInformation& value_cache_info =
      *GetInfo(value_cache.GetRaw());
  auto& output_value_cache_info = out_group->tensor_infos[1];
  output_value_cache_info.shape = value_cache_info.shape;
  output_value_cache_info.type = value_cache_info.type;
  outputs.emplace_back(graph::GetTensor(1, out_group));

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
Tensor<Mixins...> QkNorm(const Tensor<Mixins...>& input,
                         const Tensor<Mixins...>& scale,
                         float epsilon = 1e-6f) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(input));
  if (scale != TensorHandle::Invalid()) {
    LRT_TENSOR_RETURN_IF_ERROR(scale);
  }
  auto op = std::make_shared<graph::QkNormOperation>();
  RegisterMixins<Mixins...>(op);
  op->epsilon = epsilon;
  op->inputs = {input.GetRaw(), scale.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> QkNorm(const Tensor<Mixins...>& input,
                         const Tensor<Mixins...>& scale,
                         const Tensor<Mixins...>& epsilon) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(input, epsilon));
  if (scale != TensorHandle::Invalid()) {
    LRT_TENSOR_RETURN_IF_ERROR(scale);
  }
  auto op = std::make_shared<graph::QkNormOperation>();
  RegisterMixins<Mixins...>(op);
  op->inputs = {input.GetRaw(), scale.GetRaw(), epsilon.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ActivationSparsity(const Tensor<Mixins...>& input,
                                     float stddev_multiplier) {
  auto op = std::make_shared<graph::ActivationSparsityOperation>();
  RegisterMixins<Mixins...>(op);
  op->stddev_multiplier = stddev_multiplier;
  op->inputs = {input.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> SelectMask(const Tensor<Mixins...>& scores,
                             const Tensor<Mixins...>& mask) {
  auto op = std::make_shared<graph::SelectMaskOperation>();
  RegisterMixins<Mixins...>(op);
  op->inputs = {scores.GetRaw(), mask.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  const graph::TensorInformation& scores_info = *GetInfo(scores.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = scores_info.shape;
  output_info.type = scores_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> WriteCurrentTokens(const Tensor<Mixins...>& input,
                                     const Tensor<Mixins...>& params) {
  auto op = std::make_shared<graph::WriteCurrentTokensOperation>();
  RegisterMixins<Mixins...>(op);
  op->inputs = {input.GetRaw(), params.GetRaw()};
  LRT_TENSOR_ASSIGN_OR_ABORT(auto input_info, graph::GetInfo(input.GetRaw()));
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = {1};
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> MatMulWithCache(const Tensor<Mixins...>& lhs,
                                  const Tensor<Mixins...>& rhs,
                                  const Tensor<Mixins...>& params,
                                  bool is_v = false, bool is_local = false,
                                  int sliding_window_size = 0) {
  auto op = std::make_shared<graph::MatMulWithCacheOperation>();
  RegisterMixins<Mixins...>(op);
  op->inputs = {lhs.GetRaw(), rhs.GetRaw(), params.GetRaw()};
  op->is_v = is_v;
  op->is_local = is_local;
  op->sliding_window_size = sliding_window_size;
  LRT_TENSOR_ASSIGN_OR_ABORT(auto lhs_info, graph::GetInfo(lhs.GetRaw()));
  LRT_TENSOR_ASSIGN_OR_ABORT(auto rhs_info, graph::GetInfo(rhs.GetRaw()));
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  std::vector<int> out_shape = lhs_info.shape;
  if (!out_shape.empty() && rhs_info.shape.size() >= 2) {
    if (is_v) {
      out_shape.back() = rhs_info.shape.back();
    } else {
      out_shape.back() = rhs_info.shape[rhs_info.shape.size() - 2];
    }
  }

  output_info.shape = out_shape;
  output_info.type = lhs_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> ExtractLocalCache(
    const Tensor<Mixins...>& k, const Tensor<Mixins...>& v,
    const Tensor<Mixins...>& params, int local_cache_size, int kv_heads_count,
    int head_size, int window_size, int global_cache_size) {
  auto op = std::make_shared<graph::ExtractLocalCacheOperation>();
  RegisterMixins<Mixins...>(op);
  op->local_cache_size = local_cache_size;
  op->kv_heads_count = kv_heads_count;
  op->head_size = head_size;
  op->window_size = window_size;
  op->global_cache_size = global_cache_size;
  op->inputs = {k.GetRaw(), v.GetRaw(), params.GetRaw()};

  auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
  op->outputs_group = out_group;
  out_group->producer = op;

  std::pair<Tensor<Mixins...>, Tensor<Mixins...>> outputs{
      Tensor<Mixins...>(graph::GetTensor(0, out_group)),
      Tensor<Mixins...>(graph::GetTensor(1, out_group))};

  LRT_TENSOR_ASSIGN_OR_ABORT(auto k_info, graph::GetInfo(k.GetRaw()));

  graph::TensorInformation& k_local_info = *GetInfo(outputs.first.GetRaw());
  k_local_info.shape = {1, kv_heads_count, local_cache_size, head_size};
  k_local_info.type = k_info.type;

  graph::TensorInformation& v_local_info = *GetInfo(outputs.second.GetRaw());
  v_local_info.shape = {1, kv_heads_count, head_size, local_cache_size};
  v_local_info.type = k_info.type;

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
Tensor<Mixins...> SoftmaxWithRuntimeCheck(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& params,
    std::optional<int> start_ch_index = std::nullopt,
    std::optional<int> end_ch_index = std::nullopt) {
  auto op = std::make_shared<graph::SoftmaxWithRuntimeCheckOperation>();
  RegisterMixins<Mixins...>(op);
  op->start_ch_index = start_ch_index;
  op->end_ch_index = end_ch_index;
  op->inputs = {input.GetRaw(), params.GetRaw()};
  Tensor<Mixins...> output = AddOutput(op, absl::SourceLocation::current());
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

// Numerically stable softplus: max(x, 0) + log(1 + exp(-|x|)).
template <class... Mixins>
Tensor<Mixins...> Softplus(const Tensor<Mixins...>& x) {
  graph::ScopeGuard scope("softplus");
  scope.Bind("input", x);
  Tensor<Mixins...> one({.type = Type::kFP32, .shape = {1}, .buffer = 1.0f});
  Tensor out = Add(Relu(x), Log(Add(Exp(Neg(Abs(x))), one)));
  scope.Bind("output", out);
  return out;
}

// FLA-style l2norm, `x * rsqrt(sum(x^2) + eps)`, times `scale`, over the last
// axis of size `dim`. Expressed as an RmsNorm:
//   rsqrt(sum(x^2) + eps) = rsqrt(dim) * rsqrt(mean(x^2) + eps / dim).
template <class... Mixins>
Tensor<Mixins...> ScaledL2Norm(const Tensor<Mixins...>& x, int dim, float eps,
                               float scale) {
  graph::ScopeGuard scope("scaled_l2_norm");
  scope.Attr("dim", static_cast<int64_t>(dim))
      .Attr("eps", eps)
      .Attr("scale", scale)
      .Bind("input", x);
  Tensor<Mixins...> weight(
      {.type = Type::kFP32,
       .shape = {dim},
       .buffer = std::vector<float>(
           dim, scale / std::sqrt(static_cast<float>(dim)))});
  Tensor<Mixins...> norm_eps(
      {.type = Type::kFP32, .shape = {1}, .buffer = eps / dim});
  Tensor out = RmsNorm(x, weight, norm_eps);
  scope.Bind("output", out);
  return out;
}

// Concatenates any number of tensors along `axis` as a tree of
// `Concatenation` ops with at most `kMaxConcatInputs` inputs each (XNNPACK's
// concatenate takes at most 5 inputs).
inline constexpr int kMaxConcatInputs = 4;

template <class... Mixins>
Tensor<Mixins...> ConcatenateMany(std::vector<Tensor<Mixins...>> parts,
                                  int axis) {
  if (parts.empty()) {
    return TensorHandle(
        absl::InvalidArgumentError("ConcatenateMany requires >= 1 tensor."));
  }
  while (parts.size() > 1) {
    std::vector<Tensor<Mixins...>> merged;
    merged.reserve((parts.size() + kMaxConcatInputs - 1) / kMaxConcatInputs);
    for (size_t begin = 0; begin < parts.size(); begin += kMaxConcatInputs) {
      const size_t end = std::min(parts.size(), begin + kMaxConcatInputs);
      if (end - begin == 1) {
        merged.push_back(parts[begin]);
      } else {
        merged.push_back(Concatenation(
            absl::MakeSpan(parts).subspan(begin, end - begin), axis));
      }
    }
    parts = std::move(merged);
  }
  return parts[0];
}

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_H_
