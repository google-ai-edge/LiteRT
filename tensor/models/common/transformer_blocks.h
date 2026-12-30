/* Copyright 2026 Google LLC.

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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_BLOCKS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_BLOCKS_H_

// Reusable, backend-agnostic transformer graph building blocks for decoder
// models under `tensor/models/` (built purely from Tier-1 ops and
// `examples/ops/transformer/transformer_ops.h`):
//   * `ApplyPartialOrFullRoPE`: split-half RoPE on either the full `head_dim`
//     or the leading `rotary_dim` channels of a `[batch, heads, seq_len,
//     head_dim]` tensor;
//   * `GqaAttention`: grouped-query / multi-head / multi-query attention with
//     optional per-head Q/K RMSNorm, optional value RMSNorm (with or without a
//     scale), full or partial RoPE, live-length KV cache concatenation,
//     `RepeatKVHeads`, optional attention logit softcapping
//     (`tanh(scores / cap) * cap`), optional Qwen3.5-style per-head output
//     gate (`gated_q_proj`), and optional cross-layer KV sharing;
//   * `GatedMlp`: SwiGLU / GeGLU feed-forward block;
//   * `Mlp`: non-gated feed-forward block (`down_proj(act(up_proj(x)))`).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/casts.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/source_location.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_ops_graph.h"
#include "tensor/tensor.h"

namespace litert::tensor {

struct ExecutionPlanMixinTag;
struct MlDriftMixinTag;
struct XnnpackMixinTag;
struct YnnpackMixinTag;

namespace models::common {

using ::litert::tensor::graph::GqaQkvPrepOperationData;
using ::litert::tensor::graph::GqaSdpaGateOperationData;

// Closed static activation clamp range `[min, max]` applied before linear
// projections (e.g. from TFLite QAT static activation quantization bounds).
struct ActivationClampRange {
  float min = 0.0f;
  float max = 0.0f;
};

// Optional static activation clamps for `GatedMlp`.
struct GatedMlpClamps {
  std::optional<ActivationClampRange> gate_up_input;
  std::optional<ActivationClampRange> down_input;
};

// Clamps `x` to `[range->min, range->max]` when `range` is present; otherwise
// returns `x` unchanged.
template <class... Mixins>
Tensor<Mixins...> MaybeClamp(
    const Tensor<Mixins...>& x,
    const std::optional<ActivationClampRange>& range,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  if (!range.has_value()) {
    return x;
  }
  return Clamp(x, range->min, range->max, loc);
}

template <class... Mixins>
inline constexpr bool kHasExecutionPlanMixin =
    (std::is_same_v<Mixins, ExecutionPlanMixinTag> || ...);

template <class... Mixins>
inline constexpr bool kHasMlDriftMixin =
    (std::is_same_v<Mixins, MlDriftMixinTag> || ...);

template <class... Mixins>
inline constexpr bool kHasXnnpackMixin =
    (std::is_same_v<Mixins, XnnpackMixinTag> || ...);

template <class... Mixins>
inline constexpr bool kHasYnnpackMixin =
    (std::is_same_v<Mixins, YnnpackMixinTag> || ...);
namespace transformer_blocks_internal {

// Non-template implementation of `TryConcatConstantFcWeights` over the graph
// tensors of the weights: the `TensorInit` of the fused weight, or
// `std::nullopt` when the weights cannot be fused.
std::optional<TensorInit> ConcatConstantFcWeights(
    absl::Span<const graph::Tensor> weights, int out_dim_multiple);

// The zero points of the `count` consecutive rows (or blocks) starting at each
// of `starts`, keeping their kind (integer or float), out of the per-row (or
// per-block) `zero_points` of `total` rows (or blocks). Empty or single zero
// points are kept as is. Returns `std::nullopt` for any other number of zero
// points or an out-of-range slice.
std::optional<ZeroPoints> SliceZeroPoints(const ZeroPoints& zero_points,
                                          size_t total,
                                          absl::Span<const size_t> starts,
                                          size_t count);

// Returns the packed byte size of `elems` constant FC weight elements of
// `type`, or `std::nullopt` if `type` is unsupported or sub-byte elements are
// not byte-aligned.
inline std::optional<size_t> FcWeightSliceBytes(Type type, size_t elems) {
  switch (type) {
    case Type::kI2:
      return (elems % 4 == 0) ? std::make_optional(elems / 4) : std::nullopt;
    case Type::kI4:
      return (elems % 2 == 0) ? std::make_optional(elems / 2) : std::nullopt;
    case Type::kI8:
      return elems;
    case Type::kFP16:
    case Type::kBF16:
      return elems * 2;
    case Type::kFP32:
      return elems * 4;
    default:
      return std::nullopt;
  }
}

// Non-template implementation of `RowShardedFullyConnected`: splits the
// constant 2-D `[rows, cols]` weight `info` into up to `num_shards` row blocks
// (multiples of `row_alignment` rows, except the last) that view the original
// buffer without copies, slicing per-channel quantization along axis 0.
// Returns an empty vector when the weight can't be split (no buffer, fewer
// than two blocks, blockwise or non-axis-0 quantization, unsupported type).
std::vector<TensorInit> SplitConstantFcWeightRows(
    const graph::TensorInformation& info, int num_shards, int row_alignment);

// Number of row blocks CPU backends split very large FullyConnected weights
// (e.g. tied `lm_head`) into: 8 on desktop x86-64, 1 (no split) elsewhere, or
// `LRT_LM_HEAD_SHARDS` when set (1 disables).
int DefaultCpuLmHeadShards();

// Builds lightweight quantization metadata for one half of a bufferless split
// fused gate/up constant weight stub (`[half_total_rows, cols]`). Mirrors
// `StripStubQuantization` for `BlockwiseQuantization` so unmaterialized lazy
// symmetric weights are not turned into asymmetric stubs.
inline std::optional<std::shared_ptr<Quantization>> MakeSplitStubQuantization(
    const std::shared_ptr<Quantization>& quantization, int half_total_rows,
    int cols) {
  if (quantization == nullptr) return std::shared_ptr<Quantization>();
  if (auto pcq = quantization->As<const PerChannelAffineQuantization>();
      pcq.ok()) {
    if (pcq->quantized_dimension != 0) return std::nullopt;
    ZeroPoints zps;
    if (!pcq->zero_points.IsSymmetric()) {
      zps = pcq->zero_points.Data<float>().ok()
                ? ZeroPoints::Float(std::vector<float>{1.0f})
                : ZeroPoints::Int(std::vector<int64_t>{1});
    }
    return std::make_shared<PerChannelAffineQuantization>(
        std::vector<float>(half_total_rows, 1.0f), std::move(zps),
        pcq->quantized_dimension);
  }
  if (auto bwq = quantization->As<const BlockwiseQuantization>(); bwq.ok()) {
    if (bwq->quantized_dimension != 0 || bwq->block_size <= 0 ||
        cols % bwq->block_size != 0) {
      return std::nullopt;
    }
    const bool materialized = bwq->IsMaterialized();
    ZeroPoints zps;
    if (materialized && bwq->MayHaveFloatZeroPoints()) {
      zps = ZeroPoints::Float(std::vector<float>{1.0f});
    } else if (materialized && bwq->HasIntegerZeroPoints()) {
      zps = ZeroPoints::Int(std::vector<int64_t>{1});
    }
    auto stub = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{}, std::move(zps), bwq->block_size,
        bwq->quantized_dimension);
    stub->SetPreSanitized(bwq->IsPreSanitized());
    return stub;
  }
  return std::nullopt;
}

// Non-template implementation of `SplitFusedGateUpConstantFcWeights` over the
// flattened 2D `[num_experts * 2 * moe_inter, cols]` weight `flat`, shared by
// every `Mixins...` instantiation (one cache and one mutex).
std::optional<std::pair<TensorHandle, TensorHandle>>
SplitFusedGateUpConstantFcWeights(const graph::Tensor& flat, int num_experts,
                                  bool release_source);

// Returns true iff `part` is a synthetic zero-padding suffix generated by
// `ConcatConstantFcWeights` (`"zeros"` followed by one or more ASCII digits).
bool IsZeroPaddingComponent(absl::string_view part);

}  // namespace transformer_blocks_internal

// RAII guard overriding the thread-local default `out_dim_multiple` used by
// `TryConcatConstantFcWeights` when callers omit an explicit multiple.
// `multiple` must be 1 or a positive multiple of 4 (matching
// `ConcatConstantFcWeights`); invalid values are normalized to 1. Callers
// stacking fixed-stride tensors (such as per-expert MoE weights) should pass
// `out_dim_multiple = 1` explicitly.
class ScopedDefaultFcOutDimMultiple {
 public:
  explicit ScopedDefaultFcOutDimMultiple(int multiple);
  ~ScopedDefaultFcOutDimMultiple();
  ScopedDefaultFcOutDimMultiple(const ScopedDefaultFcOutDimMultiple&) = delete;
  ScopedDefaultFcOutDimMultiple& operator=(
      const ScopedDefaultFcOutDimMultiple&) = delete;

  // Returns the calling thread's active default `out_dim_multiple` (1 when no
  // guard is active).
  static int Current();

 private:
  int prev_;
};

// While alive, makes `TryConcatConstantFcWeights` on the calling thread fuse
// bufferless weight stubs (named weights without host buffers, e.g. served from
// a backend weight cache) only if `has_fused_weight` returns true for the fused
// name. Otherwise `TryConcatConstantFcWeights` returns `std::nullopt`, so the
// projections stay unfused and bind their own cached weights. Filters nest; the
// innermost one applies.
class BufferlessFcFusionFilter {
 public:
  explicit BufferlessFcFusionFilter(
      absl::AnyInvocable<bool(absl::string_view) const> has_fused_weight);
  ~BufferlessFcFusionFilter();

  BufferlessFcFusionFilter(const BufferlessFcFusionFilter&) = delete;
  BufferlessFcFusionFilter& operator=(const BufferlessFcFusionFilter&) = delete;

  // Whether the innermost filter on the calling thread (if any) allows a
  // bufferless fused stub named `fused_name`.
  static bool AllowsFusedStub(absl::string_view fused_name);

 private:
  absl::AnyInvocable<bool(absl::string_view) const> has_fused_weight_;
  const BufferlessFcFusionFilter* prev_;
};

// `FullyConnected(x, weight)` computed as `num_shards` FullyConnected ops over
// zero-copy row blocks of the constant 2-D `weight`, concatenated along the
// last axis. Same result; lets CPU backends pack the blocks of a very large
// projection (e.g. a 262144-row tied `lm_head`, whose packing is otherwise
// single-threaded) in parallel. Falls back to one `FullyConnected` when the
// weight can't be split (see `SplitConstantFcWeightRows`).
template <class... Mixins>
Tensor<Mixins...> RowShardedFullyConnected(
    const Tensor<Mixins...>& x, const Tensor<Mixins...>& weight,
    int num_shards, int row_alignment = 256) {
  absl::StatusOr<const graph::TensorInformation&> info =
      graph::GetInfo(weight.GetRaw());
  if (num_shards <= 1 || !info.ok()) return FullyConnected(x, weight);
  std::vector<TensorInit> shards =
      transformer_blocks_internal::SplitConstantFcWeightRows(*info, num_shards,
                                                             row_alignment);
  if (shards.size() <= 1) return FullyConnected(x, weight);
  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(shards.size());
  for (TensorInit& shard : shards) {
    outputs.push_back(FullyConnected(x, Tensor<Mixins...>(std::move(shard))));
  }
  const int axis = static_cast<int>(outputs.front().GetShape().size()) - 1;
  // Concatenate in order with a fan-in of at most 4 (XNNPACK concatenates at
  // most 5 inputs per node).
  constexpr size_t kMaxConcatInputs = 4;
  while (outputs.size() > 1) {
    std::vector<Tensor<Mixins...>> merged;
    merged.reserve((outputs.size() + kMaxConcatInputs - 1) / kMaxConcatInputs);
    for (size_t begin = 0; begin < outputs.size(); begin += kMaxConcatInputs) {
      const size_t count = std::min(kMaxConcatInputs, outputs.size() - begin);
      if (count == 1) {
        merged.push_back(outputs[begin]);
      } else {
        merged.push_back(Concatenation(
            absl::MakeSpan(outputs).subspan(begin, count), axis));
      }
    }
    outputs = std::move(merged);
  }
  return outputs.front();
}

// Concatenates constant 2D `[O_k, I]` weight tensors along axis 0 into a single
// `[sum(O_k), I]` constant weight tensor (merging quantization parameters if
// present) so multiple `FullyConnected` projections sharing the same input `x`
// (such as `q_proj + k_proj + v_proj`, `gate_proj + up_proj`, or hybrid SSM
// input projections) can execute as a single kernel. Appends zero rows up to a
// multiple of `out_dim_multiple` output channels. When `out_dim_multiple` is
// `std::nullopt`, uses the calling thread's active
// `ScopedDefaultFcOutDimMultiple` (default 1); explicit values override the
// guard (`out_dim_multiple` must be 1 or a positive multiple of 4; GPU matmul
// kernels pick their widest tiles only for aligned channel counts). The padded
// channels follow all the weights, so the offsets of the concatenated
// projections in the output do not change. Returns `std::nullopt` if
// `out_dim_multiple` is invalid or if any tensor is not a constant 2D weight
// with compatible type, input dimension, or quantization (none, or per-channel
// / blockwise along the output channels, i.e. `quantized_dimension == 0`).
template <class... Mixins>
std::optional<Tensor<Mixins...>> TryConcatConstantFcWeights(
    absl::Span<const Tensor<Mixins...>> weights,
    std::optional<int> out_dim_multiple = std::nullopt) {
  std::vector<graph::Tensor> raw_weights;
  raw_weights.reserve(weights.size());
  for (const Tensor<Mixins...>& weight : weights) {
    raw_weights.push_back(weight.GetRaw());
  }
  const int resolved_multiple =
      out_dim_multiple.value_or(ScopedDefaultFcOutDimMultiple::Current());
  std::optional<TensorInit> fused =
      transformer_blocks_internal::ConcatConstantFcWeights(raw_weights,
                                                           resolved_multiple);
  if (!fused.has_value()) return std::nullopt;
  return Tensor<Mixins...>(*std::move(fused));
}

// Applies split-half `RoPE` to the leading `rotary_dim` channels of `x`
// (`[batch, heads, seq_len, head_dim]`). When `rotary_dim <= 0` or
// `rotary_dim >= head_dim`, rotates all `head_dim` channels.
//
// `rope_proportion` (in [0, 1]) is the fraction of the
// `half = effective_rotary_dim / 2` frequency pairs that rotate (proportional
// RoPE); the `cos` / `sin` tables must hold `cos = 1, sin = 0` for the other
// (stationary) pairs, as `RopeTables(..., proportion)` builds them. On CPU
// backends with `0 < rope_angles < half` (`rope_angles =
// int(rope_proportion * half)`), only the active pairs `[0, rope_angles)` and
// `[half, half + rope_angles)` are rotated and the stationary channels are
// passed through directly. Every other case (including ML Drift, where the
// extra slices and concatenation would cost more GPU dispatches than they
// save) applies RoPE with the tables to all rotary channels, which leaves the
// stationary channels unchanged and keeps `cos` / `sin` consumed by the graph.
template <class... Mixins>
Tensor<Mixins...> ApplyPartialOrFullRoPE(const Tensor<Mixins...>& x,
                                         const Tensor<Mixins...>& cos,
                                         const Tensor<Mixins...>& sin,
                                         int rotary_dim = 0,
                                         float rope_proportion = 1.0f) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(x, cos, sin));
  // Also rejects NaN.
  if (!(rope_proportion >= 0.0f && rope_proportion <= 1.0f)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ApplyPartialOrFullRoPE: rope_proportion must be in [0, 1], got ",
        rope_proportion));
  }
  const Shape& shape = x.GetShape();
  if (shape.size() != 4 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 ||
      shape[3] <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ApplyPartialOrFullRoPE: x must be [batch, heads, seq_len, head_dim] "
        "with positive dimensions, got rank ",
        shape.size()));
  }
  const int batch = shape[0];
  const int heads = shape[1];
  const int seq_len = shape[2];
  const int head_dim = shape[3];
  const int effective_rotary_dim =
      (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
  if constexpr (!kHasMlDriftMixin<Mixins...>) {
    const int half = effective_rotary_dim / 2;
    const int rope_angles =
        effective_rotary_dim % 2 == 0
            ? std::clamp(
                  static_cast<int>(rope_proportion * static_cast<float>(half)),
                  0, half)
            : half;
    if (rope_angles > 0 && rope_angles < half) {
      const Shape& cos_shape = cos.GetShape();
      const Shape& sin_shape = sin.GetShape();
      // The table slices below read `[0, rope_angles)` of the last axis and
      // broadcast the leading axes against `x`.
      const auto valid_table = [&](const Shape& t) {
        if (t.size() != 4 || t[3] < rope_angles) return false;
        for (int i = 0; i < 3; ++i) {
          if (t[i] != 1 && t[i] != shape[i]) return false;
        }
        return true;
      };
      if (!valid_table(cos_shape) || !valid_table(sin_shape)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "ApplyPartialOrFullRoPE: cos / sin must be rank-4 tables "
            "broadcastable to x with at least ",
            rope_angles, " channels"));
      }
      Tensor<Mixins...> x_r1 =
          Slice(x, {0, 0, 0, 0}, {batch, heads, seq_len, rope_angles});
      Tensor<Mixins...> x_p1 =
          Slice(x, {0, 0, 0, rope_angles},
                {batch, heads, seq_len, half - rope_angles});
      Tensor<Mixins...> x_r2 =
          Slice(x, {0, 0, 0, half}, {batch, heads, seq_len, rope_angles});
      Tensor<Mixins...> x_p2 =
          Slice(x, {0, 0, 0, half + rope_angles},
                {batch, heads, seq_len, head_dim - (half + rope_angles)});
      Tensor<Mixins...> c =
          Slice(cos, {0, 0, 0, 0},
                {cos_shape[0], cos_shape[1], cos_shape[2], rope_angles});
      Tensor<Mixins...> s =
          Slice(sin, {0, 0, 0, 0},
                {sin_shape[0], sin_shape[1], sin_shape[2], rope_angles});
      Tensor<Mixins...> out_r1 = Sub(Mul(x_r1, c), Mul(x_r2, s));
      Tensor<Mixins...> out_r2 = Add(Mul(x_r2, c), Mul(x_r1, s));
      LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(out_r1, x_p1, out_r2, x_p2));
      return Concatenation({out_r1, x_p1, out_r2, x_p2}, /*axis=*/3);
    }
  }
  if (effective_rotary_dim == head_dim) {
    return RoPE(x, cos, sin);
  }
  Tensor<Mixins...> x_rot =
      Slice(x, {0, 0, 0, 0}, {batch, heads, seq_len, effective_rotary_dim});
  Tensor<Mixins...> x_pass =
      Slice(x, {0, 0, 0, effective_rotary_dim},
            {batch, heads, seq_len, head_dim - effective_rotary_dim});
  x_rot = RoPE(x_rot, cos, sin);
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(x_rot, x_pass));
  return Concatenation({x_rot, x_pass}, /*axis=*/3);
}

// Builds `[seq_len, eff_rot]` RoPE weights (`[cos_half, sin_half]`) for
// XNNPACK's fused SIMD `xnn_define_rope` (`Rope`) operator when `cos` and `sin`
// carry `seq_len * eff_rot` elements; returns an invalid tensor otherwise.
template <class... Mixins>
Tensor<Mixins...> TryBuildXnnpackRopeWeights(const Tensor<Mixins...>& cos,
                                             const Tensor<Mixins...>& sin,
                                             int seq_len, int eff_rot) {
  if (!cos.GetStatus().ok() || !sin.GetStatus().ok() || seq_len <= 0 ||
      eff_rot <= 0 || eff_rot % 2 != 0) {
    return TensorHandle::Invalid();
  }
  auto elem_count = [](const Shape& s) -> int64_t {
    if (s.empty()) return 0;
    int64_t n = 1;
    for (int d : s) {
      if (d <= 0) return -1;
      n *= d;
    }
    return n;
  };
  const int64_t expected = static_cast<int64_t>(seq_len) * eff_rot;
  if (elem_count(cos.GetShape()) != expected ||
      elem_count(sin.GetShape()) != expected) {
    return TensorHandle::Invalid();
  }
  const int half_rot = eff_rot / 2;
  Tensor<Mixins...> cos_2d = Reshape(cos, {seq_len, eff_rot});
  Tensor<Mixins...> sin_2d = Reshape(sin, {seq_len, eff_rot});
  Tensor<Mixins...> cos_half = Slice(cos_2d, {0, 0}, {seq_len, half_rot});
  Tensor<Mixins...> sin_half = Slice(sin_2d, {0, 0}, {seq_len, half_rot});
  return Concatenation({cos_half, sin_half}, /*axis=*/1);
}

// Applies XNNPACK's fused SIMD `Rope` directly in `[batch, seq_len, heads,
// head_dim]` (`NTHC`) layout before head-transposition.
template <class... Mixins>
Tensor<Mixins...> ApplyXnnpackNthcRoPE(const Tensor<Mixins...>& x_nthc,
                                       const Tensor<Mixins...>& rope_weights,
                                       int eff_rot) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(x_nthc, rope_weights));
  const Shape& shape = x_nthc.GetShape();
  if (shape.size() != 4) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ApplyXnnpackNthcRoPE expects rank-4 [B, T, H, D] tensor, got rank ",
        shape.size()));
  }
  const int batch = shape[0];
  const int seq_len = shape[1];
  const int heads = shape[2];
  const int head_dim = shape[3];
  if (eff_rot <= 0 || eff_rot >= head_dim) {
    return Rope(x_nthc, rope_weights);
  }
  Tensor<Mixins...> x_rot =
      Slice(x_nthc, {0, 0, 0, 0}, {batch, seq_len, heads, eff_rot});
  Tensor<Mixins...> x_pass = Slice(x_nthc, {0, 0, 0, eff_rot},
                                   {batch, seq_len, heads, head_dim - eff_rot});
  x_rot = Rope(x_rot, rope_weights);
  return Concatenation({x_rot, x_pass}, /*axis=*/3);
}

// Fused SwiGLU / GeGLU MLP Gate + Up + Activation + Mul on ML Drift (with
// Tier-1 fallback on other backends):
//   `act(FullyConnected(x, gate_proj)) * FullyConnected(x, up_proj)`
template <class... Mixins>
Tensor<Mixins...> SwiGluMlpGateUp(
    const Tensor<Mixins...>& x, const Tensor<Mixins...>& gate_proj,
    const Tensor<Mixins...>& up_proj,
    FFNActivation activation = FFNActivation::kSwish) {
  graph::ScopeGuard scope("swiglu_mlp_gate_up");
  scope.Bind("x", x).Bind("gate_proj", gate_proj).Bind("up_proj", up_proj);
  const bool use_gelu = (activation == FFNActivation::kGeluApproximate);

  if constexpr (kHasMlDriftMixin<Mixins...>) {
    const Tensor<Mixins...> weights_arr[] = {gate_proj, up_proj};
    if (auto gate_up_proj =
            TryConcatConstantFcWeights(absl::MakeConstSpan(weights_arr));
        gate_up_proj.has_value()) {
      Tensor<Mixins...> gate_up = FullyConnected(x, *gate_up_proj);
      auto op = std::make_shared<graph::SwiGluMlpGateUpOperation>();
      RegisterMixins<Mixins...>(op);
      op->use_gelu = use_gelu;
      op->inputs = {gate_up.GetRaw()};
      Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
      const graph::TensorInformation& gate_up_info = *GetInfo(gate_up.GetRaw());
      const graph::TensorInformation& gate_proj_info =
          *GetInfo(gate_proj.GetRaw());
      graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
      out_info.shape = gate_up_info.shape;
      if (!out_info.shape.empty() && !gate_proj_info.shape.empty()) {
        out_info.shape.back() = gate_proj_info.shape.front();
      }
      out_info.type = gate_up_info.type;
      graph::OpDebugger::DebugOp(*op);
      scope.Bind("output", out);
      return out;
    }
    Tensor<Mixins...> gate = FullyConnected(x, gate_proj);
    Tensor<Mixins...> up = FullyConnected(x, up_proj);
    auto op = std::make_shared<graph::SwiGluMlpGateUpOperation>();
    RegisterMixins<Mixins...>(op);
    op->use_gelu = use_gelu;
    op->inputs = {gate.GetRaw(), up.GetRaw()};
    Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
    const graph::TensorInformation& gate_info = *GetInfo(gate.GetRaw());
    graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
    out_info.shape = gate_info.shape;
    out_info.type = gate_info.type;
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("output", out);
    return out;
  } else {
    Tensor<Mixins...> gate = FullyConnected(x, gate_proj);
    gate = use_gelu ? Gelu(gate, /*approximate=*/true) : Swish(gate);
    Tensor up = FullyConnected(x, up_proj);
    Tensor out = Mul(gate, up);
    scope.Bind("output", out);
    return out;
  }
}

template <class... Mixins>
struct GqaQkvPrepResult {
  Tensor<Mixins...> q;     // [batch, num_heads, seq_len, head_dim]
  Tensor<Mixins...> gate;  // [batch, seq_len, num_heads * head_dim] or Invalid
  Tensor<Mixins...> k;     // [batch, num_kv_heads, seq_len, head_dim]
  Tensor<Mixins...> v;     // [batch, num_kv_heads, seq_len, head_dim]
};

// Optional behaviors of `GqaQkvPrep`.
struct GqaQkvPrepOptions {
  // Also applies a scale-free per-head RMSNorm to V.
  bool value_rms_norm = false;
  // Uses the (pre-norm, pre-RoPE) K projection as V.
  bool use_k_as_v = false;
  // Computes only Q (and the optional gate) for KV-shared layers: the K/V
  // inputs are ignored, and the K/V outputs are invalid.
  bool q_only = false;
  // Fraction of the rotary dimensions that proportional RoPE rotates.
  float rope_proportion = 1.0f;
};

// Optional in-graph KV cache write target for `GqaQkvPrep` on ML Drift decode
// passes (`seq_len == 1`, `!q_only`).
template <class... Mixins>
struct GqaQkvCacheWrite {
  // INT32 `[1, 1, 1, 4]` input placeholder holding `start_pos` in element 0.
  Tensor<Mixins...> pos = TensorHandle::Invalid();
  int capacity = 0;
  bool ring_buffer = false;
  // Populated by `GqaQkvPrep`: `[batch, num_kv_heads, capacity, head_dim]`.
  Tensor<Mixins...> key_cache_write = TensorHandle::Invalid();
  Tensor<Mixins...> value_cache_write = TensorHandle::Invalid();
};

// Fused QKV split + transpose + per-head QK (and optional scale-free V)
// RMSNorm + partial/full/proportional RoPE on ML Drift (with Tier-1 fallback on
// other backends).
template <class... Mixins>
GqaQkvPrepResult<Mixins...> GqaQkvPrep(
    const Tensor<Mixins...>& q_raw, const Tensor<Mixins...>& k_raw,
    const Tensor<Mixins...>& v_raw, const Tensor<Mixins...>& q_norm,
    const Tensor<Mixins...>& k_norm, const Tensor<Mixins...>& cos,
    const Tensor<Mixins...>& sin, const Tensor<Mixins...>& eps, int batch,
    int seq_len, int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    bool gated_q_proj, float rms_norm_eps = 1e-6f,
    const GqaQkvPrepOptions& options = {},
    GqaQkvCacheWrite<Mixins...>* kv_cache_write = nullptr) {
  const bool value_rms_norm = options.value_rms_norm;
  const bool use_k_as_v = options.use_k_as_v;
  const bool q_only = options.q_only;
  const float rope_proportion = options.rope_proportion;
  graph::ScopeGuard scope("gqa_qkv_prep");
  const int effective_rotary_dim =
      (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
  scope.Attr("num_heads", static_cast<int64_t>(num_heads))
      .Attr("num_kv_heads", static_cast<int64_t>(num_kv_heads))
      .Attr("head_dim", static_cast<int64_t>(head_dim))
      .Attr("rotary_dim", static_cast<int64_t>(effective_rotary_dim))
      .Bind("q_raw", q_raw)
      .Bind("q_norm", q_norm)
      .Bind("cos", cos)
      .Bind("sin", sin);
  if (!q_only) {
    scope.Bind("k_raw", k_raw).Bind("v_raw", v_raw).Bind("k_norm", k_norm);
  }

  if constexpr (kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::GqaQkvPrepOperation>();
    RegisterMixins<Mixins...>(op);
    op->num_heads = num_heads;
    op->num_kv_heads = num_kv_heads;
    op->head_dim = head_dim;
    op->rotary_dim = effective_rotary_dim;
    op->gated_q_proj = gated_q_proj;
    op->rms_norm_eps = rms_norm_eps;
    op->value_rms_norm = value_rms_norm;
    op->use_k_as_v = use_k_as_v;
    op->q_only = q_only;
    op->rope_proportion = rope_proportion;
    const bool write_kv_cache =
        !q_only && seq_len == 1 && kv_cache_write != nullptr &&
        kv_cache_write->pos.GetStatus().ok() && kv_cache_write->capacity > 0;
    op->write_kv_cache = write_kv_cache;
    op->kv_cache_capacity = write_kv_cache ? kv_cache_write->capacity : 0;
    op->kv_cache_ring_buffer = write_kv_cache && kv_cache_write->ring_buffer;
    if (q_only) {
      op->inputs = {q_raw.GetRaw(), q_norm.GetRaw(), cos.GetRaw(),
                    sin.GetRaw()};
    } else {
      op->inputs = {q_raw.GetRaw(),  k_raw.GetRaw(),  v_raw.GetRaw(),
                    q_norm.GetRaw(), k_norm.GetRaw(), cos.GetRaw(),
                    sin.GetRaw()};
      if (write_kv_cache) {
        op->inputs.push_back(kv_cache_write->pos.GetRaw());
      }
    }

    const int num_outputs =
        (q_only ? 1 : 3) + (gated_q_proj ? 1 : 0) + (write_kv_cache ? 2 : 0);
    auto out_group =
        graph::NewTensorGroup(num_outputs, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& in_info = *GetInfo(q_raw.GetRaw());
    out_group->tensor_infos[0].shape = {batch, num_heads, seq_len, head_dim};
    out_group->tensor_infos[0].type = in_info.type;
    int next_out = 1;
    if (gated_q_proj) {
      out_group->tensor_infos[next_out].shape = {batch, seq_len,
                                                 num_heads * head_dim};
      out_group->tensor_infos[next_out].type = in_info.type;
      ++next_out;
    }
    if (!q_only) {
      out_group->tensor_infos[next_out].shape = {batch, num_kv_heads, seq_len,
                                                 head_dim};
      out_group->tensor_infos[next_out].type = in_info.type;
      out_group->tensor_infos[next_out + 1].shape = {batch, num_kv_heads,
                                                     seq_len, head_dim};
      out_group->tensor_infos[next_out + 1].type = in_info.type;
      if (write_kv_cache) {
        out_group->tensor_infos[next_out + 2].shape = {
            batch, num_kv_heads, kv_cache_write->capacity, head_dim};
        out_group->tensor_infos[next_out + 2].type = in_info.type;
        out_group->tensor_infos[next_out + 3].shape = {
            batch, num_kv_heads, kv_cache_write->capacity, head_dim};
        out_group->tensor_infos[next_out + 3].type = in_info.type;
      }
    }

    Tensor<Mixins...> q(graph::GetTensor(0, out_group));
    Tensor<Mixins...> gate =
        gated_q_proj ? Tensor<Mixins...>(graph::GetTensor(1, out_group))
                     : Tensor<Mixins...>(TensorHandle::Invalid());
    Tensor<Mixins...> k = q_only ? Tensor<Mixins...>(TensorHandle::Invalid())
                                 : Tensor<Mixins...>(graph::GetTensor(
                                       gated_q_proj ? 2 : 1, out_group));
    Tensor<Mixins...> v = q_only ? Tensor<Mixins...>(TensorHandle::Invalid())
                                 : Tensor<Mixins...>(graph::GetTensor(
                                       gated_q_proj ? 3 : 2, out_group));
    if (write_kv_cache) {
      const int cache_out_idx = (gated_q_proj ? 2 : 1) + 2;
      kv_cache_write->key_cache_write =
          Tensor<Mixins...>(graph::GetTensor(cache_out_idx, out_group));
      kv_cache_write->value_cache_write =
          Tensor<Mixins...>(graph::GetTensor(cache_out_idx + 1, out_group));
    }
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("q", q);
    if (!q_only) scope.Bind("k", k).Bind("v", v);
    if (gated_q_proj) scope.Bind("gate", gate);
    return {q, gate, k, v};
  } else {
    const int q_dim = (gated_q_proj ? 2 : 1) * num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const bool fused_qk = (q_raw.GetRaw() == k_raw.GetRaw());
    const bool fused_qkv =
        fused_qk && !use_k_as_v && (q_raw.GetRaw() == v_raw.GetRaw());
    Tensor<Mixins...> q_src =
        fused_qk ? Slice(q_raw, {0, 0, 0}, {batch, seq_len, q_dim}) : q_raw;
    Tensor<Mixins...> k_src =
        fused_qk ? Slice(k_raw, {0, 0, q_dim}, {batch, seq_len, kv_dim})
                 : k_raw;
    Tensor<Mixins...> v_src = fused_qkv ? Slice(v_raw, {0, 0, q_dim + kv_dim},
                                                {batch, seq_len, kv_dim})
                                        : v_raw;

    Tensor<Mixins...> q = TensorHandle::Invalid();
    Tensor<Mixins...> gate = TensorHandle::Invalid();
    if (gated_q_proj) {
      Tensor<Mixins...> q_and_gate =
          Reshape(q_src, {batch, seq_len, num_heads, 2 * head_dim});
      q = Slice(q_and_gate, {0, 0, 0, 0},
                {batch, seq_len, num_heads, head_dim});
      gate = Slice(q_and_gate, {0, 0, 0, head_dim},
                   {batch, seq_len, num_heads, head_dim});
      gate = Reshape(gate, {batch, seq_len, num_heads * head_dim});
    } else {
      q = Reshape(q_src, {batch, seq_len, num_heads, head_dim});
    }
    Tensor<Mixins...> xnn_rope_w = TensorHandle::Invalid();
    if constexpr (kHasXnnpackMixin<Mixins...>) {
      xnn_rope_w =
          TryBuildXnnpackRopeWeights(cos, sin, seq_len, effective_rotary_dim);
    }
    if (xnn_rope_w.GetStatus().ok()) {
      q = RmsNorm(q, q_norm, eps);
      q = ApplyXnnpackNthcRoPE(q, xnn_rope_w, effective_rotary_dim);
      q = Transpose(q, {0, 2, 1, 3});
    } else {
      q = Transpose(q, {0, 2, 1, 3});
      q = RmsNorm(q, q_norm, eps);
      q = ApplyPartialOrFullRoPE(q, cos, sin, effective_rotary_dim,
                                 rope_proportion);
    }
    scope.Bind("q", q);
    if (gated_q_proj) scope.Bind("gate", gate);
    if (q_only) {
      return {q, gate, Tensor<Mixins...>(TensorHandle::Invalid()),
              Tensor<Mixins...>(TensorHandle::Invalid())};
    }
    Tensor<Mixins...> k_reshaped =
        Reshape(k_src, {batch, seq_len, num_kv_heads, head_dim});
    Tensor<Mixins...> v =
        use_k_as_v ? k_reshaped
                   : Reshape(v_src, {batch, seq_len, num_kv_heads, head_dim});
    if (value_rms_norm) {
      v = RmsNorm(v, Tensor<Mixins...>(TensorHandle::Invalid()), eps);
    }
    v = Transpose(v, {0, 2, 1, 3});
    Tensor<Mixins...> k = TensorHandle::Invalid();
    if (xnn_rope_w.GetStatus().ok()) {
      k = RmsNorm(k_reshaped, k_norm, eps);
      k = ApplyXnnpackNthcRoPE(k, xnn_rope_w, effective_rotary_dim);
      k = Transpose(k, {0, 2, 1, 3});
    } else {
      k = Transpose(k_reshaped, {0, 2, 1, 3});
      k = RmsNorm(k, k_norm, eps);
      k = ApplyPartialOrFullRoPE(k, cos, sin, effective_rotary_dim,
                                 rope_proportion);
    }
    scope.Bind("k", k).Bind("v", v);
    return {q, gate, k, v};
  }
}

// Fused GQA SDPA over `[key_cache; k]` and `[value_cache; v]` + Transpose +
// Reshape + optional SigmoidGate on ML Drift (with Tier-1 fallback on other
// backends).
//
// `sliding_window > 0` is an optimization hint for uncached ML Drift prefill:
// it promises that `attention_mask` hides every key more than
// `sliding_window - 1` tokens before its query, so whole key tiles can be
// skipped. The Tier-1 fallback ignores it and relies on `attention_mask`.
//
// Passing valid `q_norm`, `rope_cos`, and `rope_sin` selects the ML Drift-only
// inline Q prep: `q` is then the raw packed `[batch, seq_len, num_heads *
// head_dim]` Q projection, and the kernel applies the per-head RMSNorm
// (`q_norm`, `rms_norm_eps`) and RoPE (`rotary_dim`, `rope_proportion`) itself.
// Otherwise `q` is the prepared `[batch, num_heads, seq_len, head_dim]` query.
// Other backends return an error tensor for inline Q prep.
template <class... Mixins>
Tensor<Mixins...> GqaSdpaGate(const Tensor<Mixins...>& q,
                              const Tensor<Mixins...>& k,
                              const Tensor<Mixins...>& v,
                              const Tensor<Mixins...>& key_cache,
                              const Tensor<Mixins...>& value_cache,
                              const Tensor<Mixins...>& attention_mask,
                              const Tensor<Mixins...>& gate, int batch,
                              int seq_len, int num_heads, int num_kv_heads,
                              int head_dim, float scale, int sliding_window = 0,
                              const Tensor<Mixins...>& q_norm =
                                  Tensor<Mixins...>(TensorHandle::Invalid()),
                              const Tensor<Mixins...>& rope_cos =
                                  Tensor<Mixins...>(TensorHandle::Invalid()),
                              const Tensor<Mixins...>& rope_sin =
                                  Tensor<Mixins...>(TensorHandle::Invalid()),
                              int rotary_dim = 0, float rms_norm_eps = 1e-6f,
                              float rope_proportion = 1.0f) {
  graph::ScopeGuard scope("gqa_sdpa_gate");
  const bool has_cache =
      key_cache.GetStatus().ok() && value_cache.GetStatus().ok() &&
      key_cache.GetShape().size() == 4 && key_cache.GetShape()[2] > 0;
  const bool has_gate = gate.GetStatus().ok();
  const bool inline_q_prep = q_norm.GetStatus().ok() &&
                             rope_cos.GetStatus().ok() &&
                             rope_sin.GetStatus().ok();
  scope.Attr("num_heads", static_cast<int64_t>(num_heads))
      .Attr("num_kv_heads", static_cast<int64_t>(num_kv_heads))
      .Attr("head_dim", static_cast<int64_t>(head_dim))
      .Attr("scale", scale)
      .Bind("q", q)
      .Bind("k", k)
      .Bind("v", v)
      .Bind("attention_mask", attention_mask);

  if constexpr (kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::GqaSdpaGateOperation>();
    RegisterMixins<Mixins...>(op);
    op->num_heads = num_heads;
    op->num_kv_heads = num_kv_heads;
    op->head_dim = head_dim;
    op->scale = scale;
    op->has_cache = has_cache;
    op->has_gate = has_gate;
    op->sliding_window = sliding_window;
    op->inline_q_prep = inline_q_prep;
    op->rotary_dim =
        (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    op->rms_norm_eps = rms_norm_eps;
    op->rope_proportion = rope_proportion;
    op->inputs = {q.GetRaw(), k.GetRaw(), v.GetRaw()};
    if (has_cache) {
      op->inputs.push_back(key_cache.GetRaw());
      op->inputs.push_back(value_cache.GetRaw());
    }
    op->inputs.push_back(attention_mask.GetRaw());
    if (has_gate) {
      op->inputs.push_back(gate.GetRaw());
    }
    if (inline_q_prep) {
      op->inputs.push_back(q_norm.GetRaw());
      op->inputs.push_back(rope_cos.GetRaw());
      op->inputs.push_back(rope_sin.GetRaw());
    }

    Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
    const graph::TensorInformation& q_info = *GetInfo(q.GetRaw());
    graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
    out_info.shape = {batch, seq_len, num_heads * head_dim};
    out_info.type = q_info.type;
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("output", out);
    return out;
  } else {
    if (inline_q_prep) {
      return Tensor<Mixins...>(absl::UnimplementedError(
          "GqaSdpaGate inline Q prep is only supported on ML Drift"));
    }
    Tensor<Mixins...> k_all = k;
    Tensor<Mixins...> v_all = v;
    if (has_cache) {
      k_all = Concatenation({key_cache, k}, /*axis=*/2);
      v_all = Concatenation({value_cache, v}, /*axis=*/2);
    }
    if constexpr (!kHasYnnpackMixin<Mixins...>) {
      const int num_groups = num_heads / num_kv_heads;
      if (num_groups > 1) {
        k_all = RepeatKVHeads(k_all, num_groups);
        v_all = RepeatKVHeads(v_all, num_groups);
      }
    }
    Tensor<Mixins...> context =
        ScaledDotProductAttention(q, k_all, v_all, attention_mask, scale);
    context = Transpose(context, {0, 2, 1, 3});
    context = Reshape(context, {batch, seq_len, num_heads * head_dim});
    if (has_gate) {
      context = Mul(context, Logistic(gate));
    }
    scope.Bind("output", context);
    return context;
  }
}

struct GqaAttentionConfig {
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  // Number of rotated channels per head (`0` = full `head_dim`).
  int rotary_dim = 0;
  // Fraction in [0, 1] of `rotary_dim / 2` frequency pairs that rotate
  // (Gemma 4 proportional RoPE); pairs outside `[0, int(proportion * half))`
  // stay unrotated without multiplying by `cos = 1, sin = 0`.
  float rope_proportion = 1.0f;
  // Attention score scale (`0.0f` = `1.0f / sqrt(head_dim)`).
  float scale = 0.0f;
  // Optional attention logit softcap (`> 0.0f` applies `tanh(x / cap) * cap`).
  float attn_logit_softcapping = 0.0f;
  // Per-head Q/K RMSNorm epsilon (used by the fused ML Drift `GqaQkvPrep` op).
  float rms_norm_eps = 1e-6f;
  // When true, `q_proj` has output dimension `2 * num_attention_heads *
  // head_dim` with per-head `[q, gate]` layout and multiplies the SDPA output
  // by `Logistic(gate)` before `o_proj` (Qwen3.5).
  bool gated_q_proj = false;
  // When true (`attention_k_eq_v = true` on Gemma 4 full-attention layers),
  // `v_proj` is omitted and the un-normalized, un-rotated `k_proj(input)` is
  // reused as the raw value projection.
  bool use_k_as_v = false;
  // When true, applies per-head RMSNorm over `head_dim` (with `norm_eps`) to
  // the values of the current tokens before transposing to `[batch,
  // num_kv_heads, seq_len, head_dim]`, i.e. before they are cached and
  // attended to: scaled by `GqaAttentionWeights::v_norm` when it is valid,
  // scale-free (`with_scale=False`, Gemma 4) otherwise. Requires `norm_eps`.
  // KV-sharing layers, which reuse already normalized values, skip it.
  bool value_rms_norm = false;
  // Static per-tensor KV cache quantization of quantization-aware trained
  // models (`QuantizeDequantize` with `kv_cache_bits` and `k_cache_scale` /
  // `v_cache_scale`): the keys of the current tokens (after RoPE) and their
  // values (after the value norm) are rounded onto the cache's integer grid
  // before they are cached and attended to. `0` disables it.
  int kv_cache_bits = 0;
  float k_cache_scale = 0.0f;
  float v_cache_scale = 0.0f;
  // When true, uncached prefill (`cache_len == 0`) uses causal (and optional
  // `sliding_window`) KV-tiled attention on CPU to skip masked-out upper /
  // out-of-window blocks and keep attention score tiles in L2/L3 cache.
  bool is_causal = false;
  int sliding_window = 0;
  // When true and `seq_len > 1` on a non-KV-shared layer, computes full
  // `seq_len` keys/values for the KV cache and shared-KV consumers, but slices
  // Q / attention / output projection to the final token (`[batch, 1,
  // hidden]`).
  bool last_token_output_only = false;
  // Optional static activation clamps applied before `q/k/v_proj` and `o_proj`.
  std::optional<ActivationClampRange> qkv_input_clamp;
  std::optional<ActivationClampRange> o_input_clamp;
};

// Smallest scale of `QuantizeDequantize`: the smallest normal FP16 value
// (2^-14), so that the scale constant stays nonzero (and `x / scale` finite)
// on backends that compute in FP16.
inline constexpr float kQuantizeDequantizeMinScale = 6.103515625e-05f;

// Static per-tensor quantize-dequantize: rounds `x` onto the `bits`-bit integer
// grid of `scale` and returns the grid values, `clip(round(x / scale),
// -2^(bits - 1), 2^(bits - 1) - 1) * scale` (the scale lower-bounded by
// `kQuantizeDequantizeMinScale`), from Tier-1 elementwise ops. Used at
// inference for tensors a model was trained to see quantized (e.g. KV caches).
// `x` is clamped to the grid's range before the division so that `x / scale`
// can't overflow FP16; `bits` must be in [2, 11] (FP16 represents the grid's
// integers exactly up to 2^11), else the result is an error tensor. The
// constants are named after the bit patterns of their values (ML Drift keys
// constants by name, and reserves `+` for fused weights), so equal ones are
// shared.
template <class... Mixins>
Tensor<Mixins...> QuantizeDequantize(const Tensor<Mixins...>& x, float scale,
                                     int bits) {
  if (bits < 2 || bits > 11) {
    return Tensor<Mixins...>(absl::InvalidArgumentError(absl::StrCat(
        "QuantizeDequantize: bits must be in [2, 11], got ", bits)));
  }
  scale = std::max(scale, kQuantizeDequantizeMinScale);
  const float qmin = -std::ldexp(1.0f, bits - 1);
  const float qmax = std::ldexp(1.0f, bits - 1) - 1.0f;
  const auto constant = [](float value) {
    return Tensor<Mixins...>(
        TensorInit{.name = absl::StrFormat("quantize_dequantize_constant_%08x",
                                           absl::bit_cast<uint32_t>(value)),
                   .type = Type::kFP32,
                   .shape = {1},
                   .buffer = value});
  };
  // ML Drift has no `Minimum`: `min(a, b) = -max(-a, -b)`.
  // `-clip(x, qmin * s, qmax * s)`, then `round(-clip(x) / -s)`.
  Tensor<Mixins...> neg_clipped =
      Maximum(Mul(Maximum(x, constant(qmin * scale)), constant(-1.0f)),
              constant(-qmax * scale));
  Tensor<Mixins...> q = Round(Div(neg_clipped, constant(-scale)));
  // Clamping `q` too keeps it on the grid when the FP16 rounding of the
  // bounds above moves `x / scale` past them.
  q = Maximum(q, constant(qmin));
  return Mul(Maximum(Mul(q, constant(-1.0f)), constant(-qmax)),
             constant(-scale));
}

template <class... Mixins>
struct GqaAttentionWeights {
  Tensor<Mixins...> q_proj = TensorHandle::Invalid();
  Tensor<Mixins...> k_proj = TensorHandle::Invalid();
  Tensor<Mixins...> v_proj = TensorHandle::Invalid();
  Tensor<Mixins...> o_proj = TensorHandle::Invalid();
  // Optional per-head RMSNorm scales (`[head_dim]`). Note: for zero-centered
  // `(1 + weight)` RMSNorm, add `+1` in the checkpoint weight hook so standard
  // `RmsNorm` runs at graph execution time.
  Tensor<Mixins...> q_norm = TensorHandle::Invalid();
  Tensor<Mixins...> k_norm = TensorHandle::Invalid();
  // Optional value RMSNorm scale (`[head_dim]`); only valid together with
  // `GqaAttentionConfig::value_rms_norm`, which without it normalizes the
  // values scale-free.
  Tensor<Mixins...> v_norm = TensorHandle::Invalid();
};

template <class... Mixins>
struct GqaAttentionOutput {
  // `[batch, seq_len, hidden_size]`.
  Tensor<Mixins...> output = TensorHandle::Invalid();
  // Current tokens' post-norm, post-RoPE key `[batch, num_kv_heads, seq_len,
  // head_dim]` (invalid when reusing a shared KV cache).
  Tensor<Mixins...> key = TensorHandle::Invalid();
  // Current tokens' value `[batch, num_kv_heads, seq_len, head_dim]` (invalid
  // when reusing a shared KV cache).
  Tensor<Mixins...> value = TensorHandle::Invalid();
  // Full `[cache; current]` key and value (`[batch, num_kv_heads, total_kv_len,
  // head_dim]`), suitable for passing as `shared_key_all` / `shared_value_all`
  // to subsequent KV-sharing layers.
  Tensor<Mixins...> key_all = TensorHandle::Invalid();
  Tensor<Mixins...> value_all = TensorHandle::Invalid();
  // Optional in-graph KV cache write outputs (ML Drift decode passes when
  // `kv_write_pos` is passed to `GqaAttention`).
  Tensor<Mixins...> key_cache_write = TensorHandle::Invalid();
  Tensor<Mixins...> value_cache_write = TensorHandle::Invalid();
};

// Builds a Grouped-Query Attention (GQA) block.
//
// When `shared_key_all` and `shared_value_all` are valid tensors, the layer
// operates in cross-layer KV-sharing mode (`LayerStateKind::kNone`): it
// skips `k_proj`, `v_proj`, `k_norm`, the value RMSNorm, and KV cache
// concatenation, attending directly over `shared_key_all` and
// `shared_value_all` (or, on ML Drift when `shared_key` and `shared_value` are
// also provided alongside the owner layer's `key_cache` / `value_cache`, over
// the un-concatenated split `[key_cache; shared_key]` via fused `GqaSdpaGate`).
namespace transformer_blocks_internal {

template <class... Mixins>
absl::StatusOr<GqaAttentionOutput<Mixins...>> GqaAttentionImpl(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& attention_mask,
    const Tensor<Mixins...>& rope_cos, const Tensor<Mixins...>& rope_sin,
    const Tensor<Mixins...>& key_cache, const Tensor<Mixins...>& value_cache,
    const GqaAttentionConfig& config,
    const GqaAttentionWeights<Mixins...>& weights,
    const Tensor<Mixins...>& norm_eps = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_key_all = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_value_all = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_key = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_value = TensorHandle::Invalid(),
    const Tensor<Mixins...>& kv_write_pos = TensorHandle::Invalid()) {
  if (config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
      config.head_dim <= 0 ||
      config.num_attention_heads % config.num_key_value_heads != 0) {
    return absl::InvalidArgumentError(
        "GqaAttention: invalid head counts or head_dim");
  }
  // Also rejects NaN.
  if (!(config.rope_proportion >= 0.0f && config.rope_proportion <= 1.0f)) {
    return absl::InvalidArgumentError(
        absl::StrCat("GqaAttention: rope_proportion must be in [0, 1], got ",
                     config.rope_proportion));
  }
  if (config.value_rms_norm && norm_eps == TensorHandle::Invalid()) {
    return absl::InvalidArgumentError(
        "GqaAttention: value_rms_norm requires norm_eps");
  }
  if (!config.value_rms_norm && weights.v_norm != TensorHandle::Invalid()) {
    return absl::InvalidArgumentError(
        "GqaAttention: weights.v_norm is set but config.value_rms_norm is "
        "false");
  }
  const Shape& input_shape = input.GetShape();
  const int batch = input_shape[0];
  const int seq_len = input_shape[1];
  const int num_heads = config.num_attention_heads;
  const int num_kv_heads = config.num_key_value_heads;
  const int head_dim = config.head_dim;
  const float scale = config.scale > 0.0f
                          ? config.scale
                          : (1.0f / std::sqrt(static_cast<float>(head_dim)));

  if constexpr (kHasMlDriftMixin<Mixins...>) {
    const bool has_shared_kv =
        shared_key_all.GetStatus().ok() && shared_value_all.GetStatus().ok();
    const bool has_split_shared_kv =
        shared_key.GetStatus().ok() && shared_value.GetStatus().ok();
    const bool has_q_norm =
        weights.q_norm.GetStatus().ok() && norm_eps.GetStatus().ok();
    const bool has_qk_norm = has_q_norm && weights.k_norm.GetStatus().ok();
    const bool has_rope =
        rope_cos.GetStatus().ok() && rope_sin.GetStatus().ok();
    const bool supported_v_norm =
        !config.value_rms_norm || !weights.v_norm.GetStatus().ok();
    const int eff_rotary_dim =
        (config.rotary_dim <= 0 || config.rotary_dim > head_dim)
            ? head_dim
            : config.rotary_dim;
    const bool supported_dims =
        head_dim % 4 == 0 && (eff_rotary_dim == 4 || eff_rotary_dim % 8 == 0);
    // The fused prefill SDPA kernels index the shared K/V over the query's
    // `seq_len` tokens; decode (`seq_len == 1`) reads any K/V width.
    const bool can_fuse_shared =
        has_shared_kv && has_split_shared_kv && has_q_norm &&
        shared_key.GetShape().size() == 4 &&
        shared_value.GetShape().size() == 4 &&
        (seq_len == 1 || shared_key.GetShape()[2] == seq_len) &&
        shared_value.GetShape()[2] == shared_key.GetShape()[2];
    const bool can_fuse_owned =
        !has_shared_kv && has_qk_norm && supported_v_norm;
    // The fused path doesn't apply KV cache quantization or attention logit
    // softcapping.
    if ((can_fuse_shared || can_fuse_owned) && config.kv_cache_bits == 0 &&
        config.attn_logit_softcapping <= 0.0f && has_rope && supported_dims) {
      if (has_shared_kv) {
        Tensor<Mixins...> q_raw = FullyConnected(input, weights.q_proj);
        Tensor<Mixins...> context = TensorHandle::Invalid();
        if (seq_len == 1 && !config.gated_q_proj &&
            (head_dim == 128 || head_dim == 256 || head_dim == 512) &&
            eff_rotary_dim == head_dim) {
          context = GqaSdpaGate(
              q_raw, shared_key, shared_value, key_cache, value_cache,
              attention_mask, Tensor<Mixins...>(TensorHandle::Invalid()), batch,
              seq_len, num_heads, num_kv_heads, head_dim, scale,
              config.sliding_window, weights.q_norm, rope_cos, rope_sin,
              eff_rotary_dim, config.rms_norm_eps, config.rope_proportion);
        } else {
          auto [q, gate, unused_k, unused_v] = GqaQkvPrep(
              q_raw, Tensor<Mixins...>(TensorHandle::Invalid()),
              Tensor<Mixins...>(TensorHandle::Invalid()), weights.q_norm,
              Tensor<Mixins...>(TensorHandle::Invalid()), rope_cos, rope_sin,
              norm_eps, batch, seq_len, num_heads, num_kv_heads, head_dim,
              config.rotary_dim, config.gated_q_proj, config.rms_norm_eps,
              {.q_only = true, .rope_proportion = config.rope_proportion});
          context =
              GqaSdpaGate(q, shared_key, shared_value, key_cache, value_cache,
                          attention_mask, gate, batch, seq_len, num_heads,
                          num_kv_heads, head_dim, scale, config.sliding_window);
        }
        GqaAttentionOutput<Mixins...> result;
        context = MaybeClamp(context, config.o_input_clamp);
        result.output = FullyConnected(context, weights.o_proj);
        result.key_all = shared_key_all;
        result.value_all = shared_value_all;
        return result;
      }

      Tensor<Mixins...> q_raw;
      Tensor<Mixins...> k_raw;
      Tensor<Mixins...> v_raw;
      if (config.use_k_as_v) {
        const Tensor<Mixins...> qk_weights[] = {weights.q_proj, weights.k_proj};
        if (auto qk_proj =
                TryConcatConstantFcWeights(absl::MakeConstSpan(qk_weights));
            qk_proj.has_value()) {
          Tensor<Mixins...> qk_raw = FullyConnected(input, *qk_proj);
          q_raw = qk_raw;
          k_raw = qk_raw;
          v_raw = qk_raw;
        } else {
          q_raw = FullyConnected(input, weights.q_proj);
          k_raw = FullyConnected(input, weights.k_proj);
          v_raw = k_raw;
        }
      } else {
        const Tensor<Mixins...> qkv_weights[] = {weights.q_proj, weights.k_proj,
                                                 weights.v_proj};
        if (auto qkv_proj =
                TryConcatConstantFcWeights(absl::MakeConstSpan(qkv_weights));
            qkv_proj.has_value()) {
          Tensor<Mixins...> qkv_raw = FullyConnected(input, *qkv_proj);
          q_raw = qkv_raw;
          k_raw = qkv_raw;
          v_raw = qkv_raw;
        } else if (auto qk_proj = TryConcatConstantFcWeights(
                       absl::MakeConstSpan(qkv_weights).subspan(0, 2));
                   qk_proj.has_value()) {
          // Mixed-precision checkpoints (e.g. GGUF `Q4_K_M`, where `q_proj`
          // and `k_proj` are 4-bit `Q4_K` while `v_proj` is 8-bit `Q6_K`) fuse
          // Q+K into one projection and run V as a second projection.
          Tensor<Mixins...> qk_raw = FullyConnected(input, *qk_proj);
          q_raw = qk_raw;
          k_raw = qk_raw;
          v_raw = FullyConnected(input, weights.v_proj);
        } else {
          q_raw = FullyConnected(input, weights.q_proj);
          k_raw = FullyConnected(input, weights.k_proj);
          v_raw = FullyConnected(input, weights.v_proj);
        }
      }

      GqaQkvCacheWrite<Mixins...> kv_write;
      const bool use_kv_write =
          seq_len == 1 && kv_write_pos.GetStatus().ok() &&
          key_cache.GetStatus().ok() && value_cache.GetStatus().ok() &&
          key_cache.GetShape().size() == 4 && key_cache.GetShape()[2] > 0;
      if (use_kv_write) {
        kv_write.pos = kv_write_pos;
        kv_write.capacity = key_cache.GetShape()[2];
        kv_write.ring_buffer = (config.sliding_window > 0);
      }
      auto [q, gate, k, v] = GqaQkvPrep(
          q_raw, k_raw, v_raw, weights.q_norm, weights.k_norm, rope_cos,
          rope_sin, norm_eps, batch, seq_len, num_heads, num_kv_heads, head_dim,
          config.rotary_dim, config.gated_q_proj, config.rms_norm_eps,
          {.value_rms_norm = config.value_rms_norm,
           .use_k_as_v = config.use_k_as_v,
           .rope_proportion = config.rope_proportion},
          use_kv_write ? &kv_write : nullptr);

      const bool slice_last_out = config.last_token_output_only && seq_len > 1;
      Tensor<Mixins...> q_sdpa = q;
      Tensor<Mixins...> gate_sdpa = gate;
      Tensor<Mixins...> mask_sdpa = attention_mask;
      int sdpa_seq_len = seq_len;
      if (slice_last_out) {
        q_sdpa =
            Slice(q, {0, 0, seq_len - 1, 0}, {batch, num_heads, 1, head_dim});
        if (config.gated_q_proj) {
          gate_sdpa = Slice(gate, {0, seq_len - 1, 0},
                            {batch, 1, num_heads * head_dim});
        }
        if (attention_mask.GetStatus().ok()) {
          const Shape& ms = attention_mask.GetShape();
          if (ms.size() == 4 && ms[2] == seq_len) {
            mask_sdpa = Slice(attention_mask, {0, 0, seq_len - 1, 0},
                              {ms[0], ms[1], 1, -1});
          }
        }
        sdpa_seq_len = 1;
      }

      Tensor<Mixins...> context =
          GqaSdpaGate(q_sdpa, k, v, key_cache, value_cache, mask_sdpa,
                      gate_sdpa, batch, sdpa_seq_len, num_heads, num_kv_heads,
                      head_dim, scale, config.sliding_window);

      GqaAttentionOutput<Mixins...> result;
      context = MaybeClamp(context, config.o_input_clamp);
      result.output = FullyConnected(context, weights.o_proj);
      result.key = k;
      result.value = v;
      if (use_kv_write) {
        result.key_cache_write = kv_write.key_cache_write;
        result.value_cache_write = kv_write.value_cache_write;
      }
      // For layers that share this layer's keys and values via `shared_key_all`
      // (pruned during graph lowering when shared layers pass split
      // `(shared_key, key_cache)` instead).
      result.key_all = k;
      result.value_all = v;
      if (key_cache.GetStatus().ok() && value_cache.GetStatus().ok() &&
          key_cache.GetShape().size() == 4 && key_cache.GetShape()[2] > 0) {
        result.key_all = Concatenation({key_cache, k}, /*axis=*/2);
        result.value_all = Concatenation({value_cache, v}, /*axis=*/2);
      }
      return result;
    }
  }

  const bool has_shared_kv =
      shared_key_all.GetStatus().ok() && shared_value_all.GetStatus().ok();
  const bool slice_q_last =
      config.last_token_output_only && !has_shared_kv && seq_len > 1;
  const int q_seq_len = slice_q_last ? 1 : seq_len;
  const int q_begin = slice_q_last ? (seq_len - 1) : 0;
  auto slice_last_token = [&](const Tensor<Mixins...>& t) -> Tensor<Mixins...> {
    if (!t.GetStatus().ok()) return t;
    const Shape& s = t.GetShape();
    if (s.size() == 4 && s[2] == seq_len) {
      return Slice(t, {0, 0, seq_len - 1, 0}, {s[0], s[1], 1, -1});
    }
    if (s.size() == 3 && s[1] == seq_len) {
      return Slice(t, {0, seq_len - 1, 0}, {s[0], 1, s[2]});
    }
    if (s.size() == 2 && s[0] == seq_len) {
      return Slice(t, {seq_len - 1, 0}, {1, s[1]});
    }
    return t;
  };
  Tensor<Mixins...> q_raw = TensorHandle::Invalid();
  Tensor<Mixins...> k_fused = TensorHandle::Invalid();
  Tensor<Mixins...> v_fused = TensorHandle::Invalid();
  if constexpr (!kHasExecutionPlanMixin<Mixins...>) {
    // Fuse sibling Q/K/V (or Q/K when `use_k_as_v`) projections into one
    // `FullyConnected` so backends quantize/read `input` once instead of 2-3x.
    if (!has_shared_kv && batch > 0 && seq_len > 0) {
      const int q_dim = (config.gated_q_proj ? 2 : 1) * num_heads * head_dim;
      const int kv_dim = num_kv_heads * head_dim;
      if (config.use_k_as_v) {
        const Tensor<Mixins...> qk_weights[] = {weights.q_proj, weights.k_proj};
        if (auto qk_proj =
                TryConcatConstantFcWeights(absl::MakeConstSpan(qk_weights));
            qk_proj.has_value()) {
          Tensor<Mixins...> qk = FullyConnected(input, *qk_proj);
          q_raw = Slice(qk, {0, q_begin, 0}, {batch, q_seq_len, q_dim});
          k_fused = Slice(qk, {0, 0, q_dim}, {batch, seq_len, kv_dim});
        }
      } else {
        const Tensor<Mixins...> qkv_weights[] = {weights.q_proj, weights.k_proj,
                                                 weights.v_proj};
        if (auto qkv_proj =
                TryConcatConstantFcWeights(absl::MakeConstSpan(qkv_weights));
            qkv_proj.has_value()) {
          Tensor<Mixins...> qkv = FullyConnected(input, *qkv_proj);
          q_raw = Slice(qkv, {0, q_begin, 0}, {batch, q_seq_len, q_dim});
          k_fused = Slice(qkv, {0, 0, q_dim}, {batch, seq_len, kv_dim});
          v_fused =
              Slice(qkv, {0, 0, q_dim + kv_dim}, {batch, seq_len, kv_dim});
        }
      }
    }
  }
  if (!q_raw.GetStatus().ok()) {
    Tensor<Mixins...> q_in = slice_q_last ? Slice(input, {0, seq_len - 1, 0},
                                                  {batch, 1, input_shape[2]})
                                          : input;
    q_raw = FullyConnected(q_in, weights.q_proj);
  }
  Tensor<Mixins...> q = TensorHandle::Invalid();
  Tensor<Mixins...> gate = TensorHandle::Invalid();
  if (config.gated_q_proj) {
    Tensor<Mixins...> q_and_gate =
        Reshape(q_raw, {batch, q_seq_len, num_heads, 2 * head_dim});
    q = Slice(q_and_gate, {0, 0, 0, 0},
              {batch, q_seq_len, num_heads, head_dim});
    gate = Slice(q_and_gate, {0, 0, 0, head_dim},
                 {batch, q_seq_len, num_heads, head_dim});
    gate = Reshape(gate, {batch, q_seq_len, num_heads * head_dim});
  } else {
    q = Reshape(q_raw, {batch, q_seq_len, num_heads, head_dim});
  }
  if (weights.q_norm.GetStatus().ok() && norm_eps.GetStatus().ok()) {
    q = RmsNorm(q, weights.q_norm, norm_eps);
  }
  const int effective_rotary_dim =
      (config.rotary_dim <= 0 || config.rotary_dim > head_dim)
          ? head_dim
          : config.rotary_dim;
  Tensor<Mixins...> q_rope_cos =
      slice_q_last ? slice_last_token(rope_cos) : rope_cos;
  Tensor<Mixins...> q_rope_sin =
      slice_q_last ? slice_last_token(rope_sin) : rope_sin;
  Tensor<Mixins...> q_attn_mask =
      slice_q_last ? slice_last_token(attention_mask) : attention_mask;
  Tensor<Mixins...> q_xnn_rope_w = TensorHandle::Invalid();
  Tensor<Mixins...> xnn_rope_w = TensorHandle::Invalid();
  if constexpr (kHasXnnpackMixin<Mixins...>) {
    if (q_rope_cos.GetStatus().ok() && q_rope_sin.GetStatus().ok()) {
      q_xnn_rope_w = TryBuildXnnpackRopeWeights(
          q_rope_cos, q_rope_sin, q_seq_len, effective_rotary_dim);
    }
    if (slice_q_last && rope_cos.GetStatus().ok() &&
        rope_sin.GetStatus().ok()) {
      xnn_rope_w = TryBuildXnnpackRopeWeights(rope_cos, rope_sin, seq_len,
                                              effective_rotary_dim);
    } else {
      xnn_rope_w = q_xnn_rope_w;
    }
  }
  if (q_xnn_rope_w.GetStatus().ok()) {
    q = ApplyXnnpackNthcRoPE(q, q_xnn_rope_w, effective_rotary_dim);
    q = Transpose(q, {0, 2, 1, 3});
  } else {
    q = Transpose(q, {0, 2, 1, 3});
    if (q_rope_cos.GetStatus().ok() && q_rope_sin.GetStatus().ok()) {
      q = ApplyPartialOrFullRoPE(q, q_rope_cos, q_rope_sin, config.rotary_dim,
                                 config.rope_proportion);
      LRT_TENSOR_RETURN_IF_ERROR(q.GetStatus());
    }
  }

  const bool has_kv_cache =
      key_cache.GetStatus().ok() && value_cache.GetStatus().ok() &&
      key_cache.GetShape().size() == 4 && key_cache.GetShape()[2] > 0;
  const std::optional<float> soft_cap =
      config.attn_logit_softcapping > 0.0f
          ? std::optional<float>(config.attn_logit_softcapping)
          : std::nullopt;

  GqaAttentionOutput<Mixins...> result;
  Tensor<Mixins...> context = TensorHandle::Invalid();
  if (has_shared_kv) {
    result.key_all = shared_key_all;
    result.value_all = shared_value_all;
    const bool has_split_shared_kv =
        shared_key.GetStatus().ok() && shared_value.GetStatus().ok();
    if constexpr (sizeof...(Mixins) == 1 && kHasXnnpackMixin<Mixins...>) {
      if (has_kv_cache && has_split_shared_kv) {
        context = ScaledDotProductAttentionWithKvCache(
            q, key_cache, shared_key, value_cache, shared_value, q_attn_mask,
            scale, soft_cap);
      } else if (!has_kv_cache && config.is_causal && q_seq_len >= 256) {
        context = TiledCausalScaledDotProductAttention(
            q, result.key_all, result.value_all, q_attn_mask, scale, soft_cap,
            config.sliding_window);
      }
    }
  } else {
    Tensor<Mixins...> k_raw = k_fused.GetStatus().ok()
                                  ? k_fused
                                  : FullyConnected(input, weights.k_proj);
    k_raw = Reshape(k_raw, {batch, seq_len, num_kv_heads, head_dim});
    Tensor<Mixins...> k = k_raw;
    if (weights.k_norm.GetStatus().ok() && norm_eps.GetStatus().ok()) {
      k = RmsNorm(k, weights.k_norm, norm_eps);
    }
    if (xnn_rope_w.GetStatus().ok()) {
      k = ApplyXnnpackNthcRoPE(k, xnn_rope_w, effective_rotary_dim);
      k = Transpose(k, {0, 2, 1, 3});
    } else {
      k = Transpose(k, {0, 2, 1, 3});
      if (rope_cos.GetStatus().ok() && rope_sin.GetStatus().ok()) {
        k = ApplyPartialOrFullRoPE(k, rope_cos, rope_sin, config.rotary_dim,
                                   config.rope_proportion);
        LRT_TENSOR_RETURN_IF_ERROR(k.GetStatus());
      }
    }

    Tensor<Mixins...> v =
        config.use_k_as_v ? k_raw
                          : Reshape(v_fused.GetStatus().ok()
                                        ? v_fused
                                        : FullyConnected(input, weights.v_proj),
                                    {batch, seq_len, num_kv_heads, head_dim});
    if (config.value_rms_norm && norm_eps.GetStatus().ok()) {
      v = RmsNorm(v, weights.v_norm, norm_eps);
    }
    v = Transpose(v, {0, 2, 1, 3});
    // Models trained with quantized KV caches see keys and values on the
    // integer grid. Rounding them here, before they are cached and attended
    // to, gives backends that run this graph (e.g. XNNPACK) the trained
    // numerics; it isn't only for reference values. Backends with fused
    // attention kernels round inside those kernels instead.
    if (config.kv_cache_bits > 0) {
      k = QuantizeDequantize(k, config.k_cache_scale, config.kv_cache_bits);
      v = QuantizeDequantize(v, config.v_cache_scale, config.kv_cache_bits);
    }

    result.key = k;
    result.value = v;
    result.key_all = k;
    result.value_all = v;
    if (has_kv_cache) {
      result.key_all = Concatenation({key_cache, k}, /*axis=*/2);
      result.value_all = Concatenation({value_cache, v}, /*axis=*/2);
      if constexpr (sizeof...(Mixins) == 1 && kHasXnnpackMixin<Mixins...>) {
        context = ScaledDotProductAttentionWithKvCache(
            q, key_cache, k, value_cache, v, q_attn_mask, scale, soft_cap);
      }
    } else if constexpr (kHasXnnpackMixin<Mixins...>) {
      if (config.is_causal && q_seq_len >= 256) {
        context = TiledCausalScaledDotProductAttention(
            q, k, v, q_attn_mask, scale, soft_cap, config.sliding_window);
      }
    }
  }

  if (!context.GetStatus().ok()) {
    context = ScaledDotProductAttention(q, result.key_all, result.value_all,
                                        q_attn_mask, scale, soft_cap);
  }
  context = Transpose(context, {0, 2, 1, 3});
  context = Reshape(context, {batch, q_seq_len, num_heads * head_dim});
  if (config.gated_q_proj) {
    context = Mul(context, Logistic(gate));
  }
  context = MaybeClamp(context, config.o_input_clamp);
  result.output = FullyConnected(context, weights.o_proj);
  return result;
}

}  // namespace transformer_blocks_internal

template <class... Mixins>
absl::StatusOr<GqaAttentionOutput<Mixins...>> GqaAttention(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& attention_mask,
    const Tensor<Mixins...>& rope_cos, const Tensor<Mixins...>& rope_sin,
    const Tensor<Mixins...>& key_cache, const Tensor<Mixins...>& value_cache,
    const GqaAttentionConfig& config,
    const GqaAttentionWeights<Mixins...>& weights,
    const Tensor<Mixins...>& norm_eps = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_key_all = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_value_all = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_key = TensorHandle::Invalid(),
    const Tensor<Mixins...>& shared_value = TensorHandle::Invalid(),
    const Tensor<Mixins...>& kv_write_pos = TensorHandle::Invalid()) {
  if (config.qkv_input_clamp.has_value() &&
      !(config.qkv_input_clamp->min <= config.qkv_input_clamp->max)) {
    return absl::InvalidArgumentError(
        "GqaAttention: qkv_input_clamp requires min <= max");
  }
  if (config.o_input_clamp.has_value() &&
      !(config.o_input_clamp->min <= config.o_input_clamp->max)) {
    return absl::InvalidArgumentError(
        "GqaAttention: o_input_clamp requires min <= max");
  }
  Tensor<Mixins...> qkv_input = MaybeClamp(input, config.qkv_input_clamp);
  return transformer_blocks_internal::GqaAttentionImpl(
      qkv_input, attention_mask, rope_cos, rope_sin, key_cache, value_cache,
      config, weights, norm_eps, shared_key_all, shared_value_all, shared_key,
      shared_value, kv_write_pos);
}

// Builds a SwiGLU (`FFNActivation::kSwish`) or GeGLU
// (`FFNActivation::kGeluApproximate`) feed-forward block from Tier-1 primitives
// (`down_proj(act(gate_proj(x)) * up_proj(x))`), or fused `SwiGluMlpGateUp` on
// ML Drift.
template <class... Mixins>
Tensor<Mixins...> GatedMlp(const Tensor<Mixins...>& input,
                           const Tensor<Mixins...>& gate_proj,
                           const Tensor<Mixins...>& up_proj,
                           const Tensor<Mixins...>& down_proj,
                           FFNActivation activation = FFNActivation::kSwish,
                           const GatedMlpClamps& clamps = {}) {
  Tensor<Mixins...> gate_up_in = MaybeClamp(input, clamps.gate_up_input);
  if constexpr (kHasMlDriftMixin<Mixins...>) {
    if (activation == FFNActivation::kSwish ||
        activation == FFNActivation::kGeluApproximate) {
      Tensor<Mixins...> mlp_hidden = MaybeClamp(
          SwiGluMlpGateUp(gate_up_in, gate_proj, up_proj, activation),
          clamps.down_input);
      return FullyConnected(mlp_hidden, down_proj);
    }
  }
  if constexpr (!kHasExecutionPlanMixin<Mixins...>) {
    const Shape& in_shape = gate_up_in.GetShape();
    const bool static_dims =
        !in_shape.empty() && std::all_of(in_shape.begin(), in_shape.end(),
                                         [](int d) { return d > 0; });
    if (static_dims) {
      const Tensor<Mixins...> weights_arr[] = {gate_proj, up_proj};
      if (auto gate_up_proj =
              TryConcatConstantFcWeights(absl::MakeConstSpan(weights_arr));
          gate_up_proj.has_value()) {
        const int gate_dim = gate_proj.GetShape()[0];
        const int up_dim = up_proj.GetShape()[0];
        Tensor<Mixins...> gate_up = FullyConnected(gate_up_in, *gate_up_proj);
        const Shape& out_shape = gate_up.GetShape();
        std::vector<int> begin(out_shape.size(), 0);
        std::vector<int> gate_size(out_shape.begin(), out_shape.end());
        gate_size.back() = gate_dim;
        std::vector<int> up_size(out_shape.begin(), out_shape.end());
        up_size.back() = up_dim;
        Tensor<Mixins...> gate = Slice(gate_up, begin, gate_size);
        begin.back() = gate_dim;
        Tensor<Mixins...> up = Slice(gate_up, begin, up_size);
        gate = (activation == FFNActivation::kGeluApproximate)
                   ? Gelu(gate, /*approximate=*/true)
                   : Swish(gate);
        return FullyConnected(MaybeClamp(Mul(gate, up), clamps.down_input),
                              down_proj);
      }
    }
  }
  Tensor<Mixins...> gate = FullyConnected(gate_up_in, gate_proj);
  gate = (activation == FFNActivation::kGeluApproximate)
             ? Gelu(gate, /*approximate=*/true)
             : Swish(gate);
  Tensor<Mixins...> up = FullyConnected(gate_up_in, up_proj);
  return FullyConnected(MaybeClamp(Mul(gate, up), clamps.down_input),
                        down_proj);
}

// Causal depthwise conv1d + SiLU activation with rolling state update on ML
// Drift (with Tier-1 fallback on other backends):
//   `qkv = SiLU(CausalDepthwiseConv1D([conv_state; mixed_qkv], conv_filter))`
template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> CausalConv1dSiLU(
    const Tensor<Mixins...>& mixed_qkv, const Tensor<Mixins...>& conv_state_in,
    const Tensor<Mixins...>& conv_filter, int batch, int seq_len, int conv_dim,
    int kernel) {
  graph::ScopeGuard scope("causal_conv1d");
  const int state_len = kernel - 1;
  scope.Attr("conv_dim", static_cast<int64_t>(conv_dim))
      .Attr("kernel", static_cast<int64_t>(kernel))
      .Bind("mixed_qkv", mixed_qkv)
      .Bind("conv_state_in", conv_state_in)
      .Bind("conv1d", conv_filter);

  Tensor<Mixins...> conv_state = conv_state_in;
  if (!conv_state.GetStatus().ok()) {
    conv_state = Tensor<Mixins...>(
        {.type = Type::kFP32,
         .shape = {batch, state_len, conv_dim},
         .buffer = std::vector<float>(
             static_cast<size_t>(batch) * state_len * conv_dim, 0.0f)});
  }

  if constexpr (kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::CausalConv1dSiLUOperation>();
    RegisterMixins<Mixins...>(op);
    op->conv_dim = conv_dim;
    op->kernel_size = kernel;
    op->inputs = {mixed_qkv.GetRaw(), conv_state.GetRaw(),
                  conv_filter.GetRaw()};

    auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& qkv_info = *GetInfo(mixed_qkv.GetRaw());
    out_group->tensor_infos[0].shape = {batch, seq_len, conv_dim};
    out_group->tensor_infos[0].type = qkv_info.type;
    out_group->tensor_infos[1].shape = {batch, state_len, conv_dim};
    out_group->tensor_infos[1].type = qkv_info.type;

    Tensor<Mixins...> qkv(graph::GetTensor(0, out_group));
    Tensor<Mixins...> conv_state_out(graph::GetTensor(1, out_group));
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("qkv", qkv).Bind("conv_state_out", conv_state_out);
    return {qkv, conv_state_out};
  } else {
    Tensor conv_input = Concatenation({conv_state, mixed_qkv}, /*axis=*/1);
    Tensor conv_state_out =
        Slice(conv_input, {0, seq_len, 0}, {batch, state_len, conv_dim});
    Tensor conv_out = DepthwiseConv2D(
        Reshape(conv_input, {batch, 1, seq_len + state_len, conv_dim}),
        conv_filter, /*stride_h=*/1, /*stride_w=*/1, kPaddingValid);
    Tensor qkv = Swish(Reshape(conv_out, {batch, seq_len, conv_dim}));
    scope.Bind("qkv", qkv).Bind("conv_state_out", conv_state_out);
    return {qkv, conv_state_out};
  }
}

// Flattens a 3D `[num_experts, rows_per_expert, cols]` constant weight tensor
// into a 2D `[num_experts * rows_per_expert, cols]` constant weight tensor
// preserving its buffer and quantization metadata. Returns `weight` unchanged
// if it is already 2D.
template <class... Mixins>
Tensor<Mixins...> Flatten3dConstantFcWeight(const Tensor<Mixins...>& weight) {
  const graph::Tensor& raw = weight.GetRaw();
  const auto info = graph::GetInfo(raw);
  if (!info.ok() || info->shape.size() != 3 ||
      (raw.group != nullptr && raw.group->producer != nullptr) ||
      (info->buffer == nullptr && info->name.empty())) {
    return weight;
  }
  const int rows = info->shape[0] * info->shape[1];
  const int cols = info->shape[2];
  return Tensor<Mixins...>(TensorInit{.name = info->name,
                                      .type = info->type,
                                      .shape = {rows, cols},
                                      .buffer = info->buffer,
                                      .quantization = info->quantization});
}

// Returns a constant 2D `[num_rows, cols]` weight tensor containing the first
// `num_rows` rows of `weight` (`[total_rows, cols]`), preserving per-channel or
// blockwise quantization metadata along axis 0. Returns `std::nullopt` if
// `weight` is not a supported constant 2D weight or `num_rows` is out of range.
template <class... Mixins>
std::optional<Tensor<Mixins...>> SliceLeadingRowsConstantFcWeight(
    const Tensor<Mixins...>& weight, int num_rows) {
  absl::StatusOr<const graph::TensorInformation&> info =
      graph::GetInfo(weight.GetRaw());
  if (!info.ok()) return std::nullopt;
  if (info->buffer == nullptr || info->shape.size() != 2 ||
      info->shape[0] <= 0 || info->shape[1] <= 0 || num_rows <= 0 ||
      num_rows > info->shape[0]) {
    return std::nullopt;
  }
  if (num_rows == info->shape[0]) {
    return weight;
  }
  const int total_rows = info->shape[0];
  const int cols = info->shape[1];
  const Type type = info->type;
  if (type != Type::kFP32 && type != Type::kFP16 && type != Type::kI8 &&
      type != Type::kI4) {
    return std::nullopt;
  }
  const size_t total_elems = static_cast<size_t>(total_rows) * cols;
  const size_t slice_elems = static_cast<size_t>(num_rows) * cols;
  if (type == Type::kI4 && (total_elems % 2 != 0 || slice_elems % 2 != 0)) {
    return std::nullopt;
  }
  const auto elem_bytes = [&](size_t elems) -> size_t {
    if (type == Type::kI4) return elems / 2;
    if (type == Type::kI8) return elems;
    if (type == Type::kFP16) return elems * 2;
    return elems * 4;
  };
  const size_t total_bytes = elem_bytes(total_elems);
  const size_t slice_bytes = elem_bytes(slice_elems);
  const absl::StatusOr<size_t> actual_bytes = info->buffer->ByteSize();
  if (!actual_bytes.ok() || *actual_bytes != total_bytes) {
    return std::nullopt;
  }

  std::shared_ptr<Quantization> slice_quant = nullptr;
  if (info->quantization != nullptr) {
    if (auto pcq = info->quantization->As<const PerChannelAffineQuantization>();
        pcq.ok()) {
      if (pcq->quantized_dimension != 0) return std::nullopt;
      std::vector<float> slice_scales;
      if (pcq->scales.size() == 1) {
        slice_scales = pcq->scales;
      } else if (pcq->scales.size() == static_cast<size_t>(total_rows)) {
        slice_scales.assign(pcq->scales.begin(),
                            pcq->scales.begin() + num_rows);
      } else {
        return std::nullopt;
      }
      std::optional<ZeroPoints> slice_zps =
          transformer_blocks_internal::SliceZeroPoints(
              pcq->zero_points, static_cast<size_t>(total_rows), {0},
              static_cast<size_t>(num_rows));
      if (!slice_zps.has_value()) return std::nullopt;
      slice_quant = std::make_shared<PerChannelAffineQuantization>(
          std::move(slice_scales), *std::move(slice_zps),
          pcq->quantized_dimension);
    } else if (auto bwq = info->quantization->As<const BlockwiseQuantization>();
               bwq.ok()) {
      if (bwq->quantized_dimension != 0 || bwq->block_size <= 0 ||
          cols % bwq->block_size != 0) {
        return std::nullopt;
      }
      const size_t blocks_per_row = static_cast<size_t>(cols / bwq->block_size);
      const size_t total_blocks =
          static_cast<size_t>(total_rows) * blocks_per_row;
      const size_t slice_blocks =
          static_cast<size_t>(num_rows) * blocks_per_row;
      // Lazy (e.g. mmap'ed GGUF) quantizations only fill `scales` once
      // materialized.
      bwq->EnsureMaterialized();
      if (bwq->scales.size() != total_blocks) return std::nullopt;
      std::vector<float> slice_scales(bwq->scales.begin(),
                                      bwq->scales.begin() + slice_blocks);
      std::optional<ZeroPoints> slice_zps =
          transformer_blocks_internal::SliceZeroPoints(
              bwq->zero_points, total_blocks, {0}, slice_blocks);
      if (!slice_zps.has_value()) return std::nullopt;
      auto slice_bwq = std::make_shared<BlockwiseQuantization>(
          std::move(slice_scales), *std::move(slice_zps), bwq->block_size,
          bwq->quantized_dimension);
      slice_bwq->SetPreSanitized(bwq->IsPreSanitized());
      slice_quant = std::move(slice_bwq);
    } else {
      return std::nullopt;
    }
  }

  std::shared_ptr<OwningCpuBuffer> slice_buf =
      OwningCpuBuffer::AllocateAs(type, slice_elems);
  if (slice_buf == nullptr || slice_buf->size() != slice_bytes) {
    return std::nullopt;
  }
  LockedBufferSpan<const std::byte> src_lock = info->buffer->Lock();
  if (src_lock.data() == nullptr || src_lock.size() < slice_bytes) {
    return std::nullopt;
  }
  std::memcpy(slice_buf->data(), src_lock.data(), slice_bytes);
  return Tensor<Mixins...>(TensorInit{
      .name = info->name.empty() ? ""
                                 : absl::StrCat(info->name, "#rows_", num_rows),
      .type = type,
      .shape = {num_rows, cols},
      .buffer = std::move(slice_buf),
      .quantization = std::move(slice_quant)});
}

// Slices a stacked 2D `[num_experts * rows_per_expert, cols]` (or 3D
// `[num_experts, rows_per_expert, cols]`) constant weight tensor into
// `num_experts` per-expert 2D `[rows_per_expert, cols]` constant weight
// tensors, preserving per-channel or blockwise quantization metadata.
template <class... Mixins>
std::optional<std::vector<Tensor<Mixins...>>> SliceConstantFcWeights(
    const Tensor<Mixins...>& stacked_weight, int num_experts) {
  if (num_experts <= 0) return std::nullopt;
  const Tensor<Mixins...> flat = Flatten3dConstantFcWeight(stacked_weight);
  const auto flat_info = graph::GetInfo(flat.GetRaw());
  if (!flat_info.ok()) return std::nullopt;
  const graph::TensorInformation& info = *flat_info;
  if (info.buffer == nullptr || info.shape.size() != 2 || info.shape[0] <= 0 ||
      info.shape[0] % num_experts != 0 || info.shape[1] <= 0) {
    return std::nullopt;
  }
  const int total_rows = info.shape[0];
  const int rows_per_exp = total_rows / num_experts;
  const int cols = info.shape[1];
  const Type type = info.type;
  const size_t elems_per_exp = static_cast<size_t>(rows_per_exp) * cols;
  const std::optional<size_t> bytes_per_exp_opt =
      transformer_blocks_internal::FcWeightSliceBytes(type, elems_per_exp);
  if (!bytes_per_exp_opt.has_value()) {
    return std::nullopt;
  }
  const size_t bytes_per_exp = *bytes_per_exp_opt;
  const auto total_bytes = info.buffer->ByteSize();
  if (!total_bytes.ok() ||
      *total_bytes != bytes_per_exp * static_cast<size_t>(num_experts)) {
    return std::nullopt;
  }

  struct CacheEntry {
    std::weak_ptr<Buffer> src_buffer;
    int num_experts = 0;
    std::vector<TensorHandle> slices;
  };
  static absl::Mutex* const cache_mu = new absl::Mutex();
  static auto* const cache = new std::vector<CacheEntry>();
  {
    absl::MutexLock lock(*cache_mu);
    cache->erase(std::remove_if(cache->begin(), cache->end(),
                                [](const CacheEntry& e) {
                                  return e.src_buffer.expired();
                                }),
                 cache->end());
    for (const CacheEntry& entry : *cache) {
      if (entry.num_experts == num_experts &&
          entry.src_buffer.lock() == info.buffer) {
        std::vector<Tensor<Mixins...>> result;
        result.reserve(entry.slices.size());
        for (const TensorHandle& h : entry.slices) {
          result.emplace_back(h);
        }
        return result;
      }
    }
  }

  LockedBufferSpan<const std::byte> src_lock = info.buffer->Lock();
  std::vector<TensorHandle> handle_slices;
  handle_slices.reserve(num_experts);
  std::vector<Tensor<Mixins...>> slices;
  slices.reserve(num_experts);

  for (int e = 0; e < num_experts; ++e) {
    // `OwningCpuBuffer::AllocateAs` allocates an independent 64-byte-aligned
    // (`kCpuBufferAlignment = 64`) buffer for each expert slice.
    std::shared_ptr<OwningCpuBuffer> exp_buf =
        OwningCpuBuffer::AllocateAs(type, elems_per_exp);
    if (exp_buf == nullptr || exp_buf->size() != bytes_per_exp) {
      return std::nullopt;
    }
    std::memcpy(exp_buf->data(),
                src_lock.data() + static_cast<size_t>(e) * bytes_per_exp,
                bytes_per_exp);

    std::shared_ptr<Quantization> exp_quant = nullptr;
    if (info.quantization != nullptr) {
      if (auto pcq =
              info.quantization->As<const PerChannelAffineQuantization>();
          pcq.ok()) {
        if (pcq->quantized_dimension != 0) {
          return std::nullopt;
        }
        std::vector<float> exp_scales;
        if (pcq->scales.size() == 1) {
          exp_scales.assign(rows_per_exp, pcq->scales[0]);
        } else if (pcq->scales.size() == static_cast<size_t>(total_rows)) {
          exp_scales.assign(
              pcq->scales.begin() + static_cast<size_t>(e) * rows_per_exp,
              pcq->scales.begin() + static_cast<size_t>(e + 1) * rows_per_exp);
        } else {
          return std::nullopt;
        }
        std::optional<ZeroPoints> exp_zps =
            transformer_blocks_internal::SliceZeroPoints(
                pcq->zero_points, static_cast<size_t>(total_rows),
                {static_cast<size_t>(e) * rows_per_exp},
                static_cast<size_t>(rows_per_exp));
        if (!exp_zps.has_value()) {
          return std::nullopt;
        }
        exp_quant = std::make_shared<PerChannelAffineQuantization>(
            std::move(exp_scales), *std::move(exp_zps),
            pcq->quantized_dimension);
      } else if (auto bwq =
                     info.quantization->As<const BlockwiseQuantization>();
                 bwq.ok()) {
        if (bwq->quantized_dimension != 0 || bwq->block_size <= 0 ||
            cols % bwq->block_size != 0) {
          return std::nullopt;
        }
        bwq->EnsureMaterialized();
        const size_t blocks_per_exp =
            static_cast<size_t>(rows_per_exp) * (cols / bwq->block_size);
        if (bwq->scales.size() !=
            blocks_per_exp * static_cast<size_t>(num_experts)) {
          return std::nullopt;
        }
        std::vector<float> exp_scales(
            bwq->scales.begin() + static_cast<size_t>(e) * blocks_per_exp,
            bwq->scales.begin() + static_cast<size_t>(e + 1) * blocks_per_exp);
        std::optional<ZeroPoints> exp_zps =
            transformer_blocks_internal::SliceZeroPoints(
                bwq->zero_points,
                blocks_per_exp * static_cast<size_t>(num_experts),
                {static_cast<size_t>(e) * blocks_per_exp}, blocks_per_exp);
        if (!exp_zps.has_value()) {
          return std::nullopt;
        }
        exp_quant = std::make_shared<BlockwiseQuantization>(
            std::move(exp_scales), *std::move(exp_zps), bwq->block_size,
            bwq->quantized_dimension);
      } else {
        return std::nullopt;
      }
    }

    const std::string exp_name =
        info.name.empty() ? "" : absl::StrCat(info.name, ".exp", e);
    Tensor<Mixins...> slice_tensor(
        TensorInit{.name = exp_name,
                   .type = type,
                   .shape = {rows_per_exp, cols},
                   .buffer = std::move(exp_buf),
                   .quantization = std::move(exp_quant)});
    handle_slices.push_back(slice_tensor);
    slices.push_back(std::move(slice_tensor));
  }
  {
    absl::MutexLock lock(*cache_mu);
    cache->push_back(CacheEntry{
        .src_buffer = info.buffer,
        .num_experts = num_experts,
        .slices = std::move(handle_slices),
    });
  }
  return slices;
}

// Splits a fused `[num_experts * 2 * moe_inter, hidden_size]` (or 3D
// `[num_experts, 2 * moe_inter, hidden_size]`) `gate_up_proj` constant weight
// tensor where each expert's rows are `[gate (moe_inter); up (moe_inter)]` into
// separate stacked `gate_exps` `[num_experts * moe_inter, hidden_size]` and
// `up_exps` `[num_experts * moe_inter, hidden_size]` constant weight tensors.
// Splits of the same source buffer are cached and shared.
//
// With `release_source`, the source's materialized host data (and lazy
// quantization parameters) are released once both halves own copies, to avoid
// holding the MoE weights twice. Precondition: nothing else reads the source
// concurrently or afterwards without re-materializing it (e.g. through
// `BlockwiseQuantization::EnsureMaterialized()`).
template <class... Mixins>
std::optional<std::pair<Tensor<Mixins...>, Tensor<Mixins...>>>
SplitFusedGateUpConstantFcWeights(const Tensor<Mixins...>& gate_up_exps,
                                  int num_experts,
                                  bool release_source = false) {
  if (num_experts <= 0) return std::nullopt;
  const Tensor<Mixins...> flat = Flatten3dConstantFcWeight(gate_up_exps);
  std::optional<std::pair<TensorHandle, TensorHandle>> halves =
      transformer_blocks_internal::SplitFusedGateUpConstantFcWeights(
          flat.GetRaw(), num_experts, release_source);
  if (!halves.has_value()) return std::nullopt;
  return std::make_pair(Tensor<Mixins...>(halves->first),
                        Tensor<Mixins...>(halves->second));
}

struct SparseMoeGatedMlpConfig {
  int num_experts = 0;
  int num_experts_per_tok = 0;
  int hidden_size = 0;
  int moe_intermediate_size = 0;
  bool use_sigmoid_gating = true;
  bool norm_topk_prob = true;
  float norm_eps = 1e-6f;
  float routed_scaling_factor = 1.0f;
  FFNActivation activation = FFNActivation::kSwish;
};

template <class... Mixins>
struct SparseMoeGatedMlpWeights {
  Tensor<Mixins...> router_gate =
      TensorHandle::Invalid();  // [num_experts, hidden_size] (FP32)
  // Optional separate router input `[batch, seq_len, hidden_size]` when the
  // router projects a differently-normalized activation than `input` (Gemma 4).
  Tensor<Mixins...> router_input = TensorHandle::Invalid();
  Tensor<Mixins...> expert_bias =
      TensorHandle::Invalid();  // [num_experts] (FP32) or Invalid
  // Optional `[num_experts]` per-expert multiplier applied to the routing
  // weights after top-k normalization (Gemma 4 `router.per_expert_scale`).
  Tensor<Mixins...> per_expert_scale = TensorHandle::Invalid();
  // [num_experts * moe_inter, hidden_size], or [num_experts * 2 * moe_inter,
  // hidden_size] (or 3D [num_experts, 2 * moe_inter, hidden_size]) interleaved
  // per expert as [gate; up] when `up_exps` is `TensorHandle::Invalid()` under
  // `ScopedEmitFusedSparseMoeOp` on a non-ML-Drift backend.
  Tensor<Mixins...> gate_exps = TensorHandle::Invalid();
  Tensor<Mixins...> up_exps =
      TensorHandle::Invalid();  // [num_experts * moe_inter, hidden_size], or
                                // Invalid when fused into `gate_exps`.
  Tensor<Mixins...> down_exps =
      TensorHandle::Invalid();  // [num_experts * hidden_size, moe_inter]
  // Optional shared expert (`GatedMlp(input, shared_gate, shared_up,
  // shared_down)`), optionally gated by `Logistic(FullyConnected(input,
  // shared_expert_gate))`.
  Tensor<Mixins...> shared_gate = TensorHandle::Invalid();
  Tensor<Mixins...> shared_up = TensorHandle::Invalid();
  Tensor<Mixins...> shared_down = TensorHandle::Invalid();
  Tensor<Mixins...> shared_expert_gate = TensorHandle::Invalid();
};

// RAII scope enabling fused `SparseMoeGatedMlpOperation` emission when a
// backend lowers the `sparse_moe_gated_mlp` scope directly without
// materializing per-expert CPU slices. Scopes nest cleanly and restore the
// previous enabled state on the calling thread upon destruction.
class ScopedEmitFusedSparseMoeOp {
 public:
  explicit ScopedEmitFusedSparseMoeOp(bool enable = true);
  ~ScopedEmitFusedSparseMoeOp();

  ScopedEmitFusedSparseMoeOp(const ScopedEmitFusedSparseMoeOp&) = delete;
  ScopedEmitFusedSparseMoeOp& operator=(const ScopedEmitFusedSparseMoeOp&) =
      delete;

  // Returns whether direct fused `SparseMoeGatedMlpOperation` lowering is
  // enabled on the calling thread.
  static bool IsEnabled();

 private:
  bool prev_;
};

// Builds a Sparse Mixture-of-Experts SwiGLU / GeGLU feed-forward block
// supporting both ML Drift (fused 3-kernel GPU implementation) and XNNPACK /
// Tier-1 decomposed execution (with `MaxPool2D` + `Sign` exact top-k masking
// and per-expert `down_proj` slices).
template <class... Mixins>
Tensor<Mixins...> SparseMoeGatedMlp(
    const Tensor<Mixins...>& input, const SparseMoeGatedMlpConfig& config,
    const SparseMoeGatedMlpWeights<Mixins...>& weights) {
  const Shape& in_shape = input.GetShape();
  const int batch = in_shape[0];
  const int seq_len = in_shape[1];
  const int hidden_size =
      config.hidden_size > 0 ? config.hidden_size : in_shape[2];
  const int num_experts = config.num_experts;
  const int top_k = config.num_experts_per_tok;
  const int moe_inter = config.moe_intermediate_size;
  const bool has_expert_bias = weights.expert_bias.GetStatus().ok();
  const bool has_separate_router_input = weights.router_input.GetStatus().ok();
  const bool has_per_expert_scale = weights.per_expert_scale.GetStatus().ok();

  const bool up_omitted = (weights.up_exps == TensorHandle::Invalid());
  const bool fused_gate_up = !kHasMlDriftMixin<Mixins...> &&
                             ScopedEmitFusedSparseMoeOp::IsEnabled() &&
                             up_omitted;
  if (!fused_gate_up) {
    if (up_omitted) {
      return Tensor<Mixins...>(absl::InvalidArgumentError(
          "SparseMoeGatedMlp requires up_exps unless fused_gate_up is enabled "
          "on a non-ML-Drift backend."));
    }
    if (!weights.up_exps.GetStatus().ok()) {
      return weights.up_exps;
    }
  }
  Tensor<Mixins...> gate_exps = Flatten3dConstantFcWeight(weights.gate_exps);
  if (fused_gate_up) {
    if (!gate_exps.GetStatus().ok()) {
      return gate_exps;
    }
    if (num_experts <= 0 || moe_inter <= 0 || hidden_size <= 0 ||
        int64_t{num_experts} * moe_inter >
            std::numeric_limits<int>::max() / 2) {
      return Tensor<Mixins...>(absl::InvalidArgumentError(
          "SparseMoeGatedMlp requires positive dimensions within bounds for "
          "fused gate_exps."));
    }
    const int64_t expected_rows = int64_t{2} * num_experts * moe_inter;
    const Shape& gate_shape = gate_exps.GetShape();
    if (gate_shape.size() != 2 ||
        static_cast<int64_t>(gate_shape[0]) != expected_rows ||
        gate_shape[1] != hidden_size) {
      return Tensor<Mixins...>(absl::InvalidArgumentError(absl::StrCat(
          "SparseMoeGatedMlp fused gate_exps must have shape [", expected_rows,
          ", ", hidden_size, "].")));
    }
  }
  Tensor<Mixins...> up_exps =
      fused_gate_up ? Tensor<Mixins...>(TensorHandle::Invalid())
                    : Flatten3dConstantFcWeight(weights.up_exps);
  Tensor<Mixins...> down_exps = Flatten3dConstantFcWeight(weights.down_exps);

  Tensor<Mixins...> routed_out;
  {
    graph::ScopeGuard scope("sparse_moe_gated_mlp");
    scope.Attr("num_experts", static_cast<int64_t>(num_experts))
        .Attr("num_experts_per_tok", static_cast<int64_t>(top_k))
        .Attr("hidden_size", static_cast<int64_t>(hidden_size))
        .Attr("moe_intermediate_size", static_cast<int64_t>(moe_inter))
        .Attr("fused_gate_up", fused_gate_up)
        .Bind("input", input)
        .Bind("router_gate", weights.router_gate)
        .Bind("gate_exps", gate_exps)
        .Bind("down_exps", down_exps);
    if (!fused_gate_up) {
      scope.Bind("up_exps", up_exps);
    }
    if (has_expert_bias) {
      scope.Bind("expert_bias", weights.expert_bias);
    }
    if (has_separate_router_input) {
      scope.Bind("router_input", weights.router_input);
    }
    if (has_per_expert_scale) {
      scope.Bind("per_expert_scale", weights.per_expert_scale);
    }

    if (kHasMlDriftMixin<Mixins...> ||
        ScopedEmitFusedSparseMoeOp::IsEnabled()) {
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckTensors(input, weights.router_gate, gate_exps,
                       fused_gate_up ? gate_exps : up_exps, down_exps));
      scope.Attr("use_sigmoid_gating", config.use_sigmoid_gating)
          .Attr("norm_topk_prob", config.norm_topk_prob)
          .Attr("use_gelu",
                config.activation == FFNActivation::kGeluApproximate)
          .Attr("norm_eps", static_cast<double>(config.norm_eps))
          .Attr("routed_scaling_factor",
                static_cast<double>(config.routed_scaling_factor));
      auto op = std::make_shared<graph::SparseMoeGatedMlpOperation>();
      RegisterMixins<Mixins...>(op);
      op->num_experts = num_experts;
      op->num_experts_per_tok = top_k;
      op->hidden_size = hidden_size;
      op->moe_intermediate_size = moe_inter;
      op->use_sigmoid_gating = config.use_sigmoid_gating;
      op->has_expert_bias = has_expert_bias;
      op->has_separate_router_input = has_separate_router_input;
      op->has_per_expert_scale = has_per_expert_scale;
      op->norm_topk_prob = config.norm_topk_prob;
      op->norm_eps = config.norm_eps;
      op->routed_scaling_factor = config.routed_scaling_factor;
      op->use_gelu = (config.activation == FFNActivation::kGeluApproximate);
      op->inputs = {input.GetRaw(), weights.router_gate.GetRaw(),
                    gate_exps.GetRaw(),
                    (fused_gate_up ? gate_exps : up_exps).GetRaw(),
                    down_exps.GetRaw()};
      if (has_expert_bias) {
        op->inputs.push_back(weights.expert_bias.GetRaw());
      }
      if (has_separate_router_input) {
        op->inputs.push_back(weights.router_input.GetRaw());
      }
      if (has_per_expert_scale) {
        op->inputs.push_back(weights.per_expert_scale.GetRaw());
      }
      routed_out = AddOutput(op, absl::SourceLocation::current());
      const graph::TensorInformation& in_info = *GetInfo(input.GetRaw());
      graph::TensorInformation& out_info = *GetInfo(routed_out.GetRaw());
      out_info.shape = {batch, seq_len, hidden_size};
      out_info.type = in_info.type;
      graph::OpDebugger::DebugOp(*op);
    } else {
      // 1. Router logits and gating probabilities `[B, T, E]`.
      const Tensor<Mixins...>& router_in =
          has_separate_router_input ? weights.router_input : input;
      Tensor<Mixins...> router_logits =
          FullyConnected(router_in, weights.router_gate);
      Tensor<Mixins...> routing_weights = config.use_sigmoid_gating
                                              ? Logistic(router_logits)
                                              : Softmax(router_logits);
      Tensor<Mixins...> scores_cur =
          has_expert_bias
              ? Add(routing_weights,
                    Reshape(weights.expert_bias, {1, 1, num_experts}))
              : routing_weights;

      // 2. Iterative Top-K selection using `MaxPool2D` + `Sign` with exact
      // tie-breaking to the smallest expert index `e`.
      std::vector<float> rank_vals(num_experts);
      for (int e = 0; e < num_experts; ++e) {
        rank_vals[e] = static_cast<float>(num_experts - e);
      }
      Tensor<Mixins...> rank_weights(TensorInit{
          .type = Type::kFP32,
          .shape = {1, 1, num_experts},
          .buffer = std::move(rank_vals),
      });
      Tensor<Mixins...> ones(TensorInit{
          .type = Type::kFP32,
          .shape = {1, 1, 1},
          .buffer = std::vector<float>{1.0f},
      });
      Tensor<Mixins...> penalty(TensorInit{
          .type = Type::kFP32,
          .shape = {1, 1, 1},
          .buffer = std::vector<float>{1e9f},
      });

      Tensor<Mixins...> selected_mask;
      for (int k = 0; k < top_k; ++k) {
        Tensor<Mixins...> max_val = Reshape(
            MaxPool2D(Reshape(scores_cur, {batch, seq_len, num_experts, 1}),
                      /*filter_height=*/1, /*filter_width=*/num_experts,
                      /*stride_h=*/1, /*stride_w=*/num_experts, kPaddingValid),
            {batch, seq_len, 1});
        Tensor<Mixins...> is_tied = Add(ones, Sign(Sub(scores_cur, max_val)));
        Tensor<Mixins...> ranked_ties = Mul(is_tied, rank_weights);
        Tensor<Mixins...> max_rank = Reshape(
            MaxPool2D(Reshape(ranked_ties, {batch, seq_len, num_experts, 1}),
                      /*filter_height=*/1, /*filter_width=*/num_experts,
                      /*stride_h=*/1, /*stride_w=*/num_experts, kPaddingValid),
            {batch, seq_len, 1});
        Tensor<Mixins...> one_hot_k =
            Add(ones, Sign(Sub(ranked_ties, max_rank)));
        if (k == 0) {
          selected_mask = one_hot_k;
        } else {
          selected_mask = Add(selected_mask, one_hot_k);
        }
        if (k + 1 < top_k) {
          scores_cur = Sub(scores_cur, Mul(one_hot_k, penalty));
        }
      }

      // 3. Gather un-biased routing weights at selected experts, normalize, and
      // scale.
      Tensor<Mixins...> masked_weights = Mul(routing_weights, selected_mask);
      if (config.norm_topk_prob) {
        Tensor<Mixins...> num_exp_const(TensorInit{
            .type = Type::kFP32,
            .shape = {1, 1, 1},
            .buffer = std::vector<float>{static_cast<float>(num_experts)},
        });
        Tensor<Mixins...> eps_const(TensorInit{
            .type = Type::kFP32,
            .shape = {1, 1, 1},
            .buffer = std::vector<float>{config.norm_eps},
        });
        Tensor<Mixins...> sum_w =
            Mul(Mean(masked_weights, {2}, /*keep_dims=*/true), num_exp_const);
        masked_weights = Div(masked_weights, Add(sum_w, eps_const));
      }
      if (config.routed_scaling_factor != 1.0f) {
        Tensor<Mixins...> scale_const(TensorInit{
            .type = Type::kFP32,
            .shape = {1, 1, 1},
            .buffer = std::vector<float>{config.routed_scaling_factor},
        });
        masked_weights = Mul(masked_weights, scale_const);
      }
      if (has_per_expert_scale) {
        masked_weights = Mul(
            masked_weights,
            Reshape(weights.per_expert_scale, {1, 1, num_experts}));
      }

      // 4. Stacked gate + up projections & activation `[B, T, E * moe_inter]`.
      Tensor<Mixins...> gate_all = FullyConnected(input, gate_exps);
      gate_all = (config.activation == FFNActivation::kGeluApproximate)
                     ? Gelu(gate_all, /*approximate=*/true)
                     : Swish(gate_all);
      Tensor<Mixins...> up_all = FullyConnected(input, up_exps);
      Tensor<Mixins...> hidden_all = Reshape(
          Mul(gate_all, up_all), {batch, seq_len, num_experts, moe_inter});
      Tensor<Mixins...> weighted_hidden =
          Mul(hidden_all,
              Reshape(masked_weights, {batch, seq_len, num_experts, 1}));

      // 5. Per-expert `down_proj` and sum over experts.
      auto down_slices = SliceConstantFcWeights(down_exps, num_experts);
      for (int e = 0; e < num_experts; ++e) {
        Tensor<Mixins...> exp_h = Reshape(
            Slice(weighted_hidden, {0, 0, e, 0},
                  {batch, seq_len, 1, moe_inter}),
            {batch, seq_len, moe_inter});
        Tensor<Mixins...> down_w = down_slices.has_value()
                                       ? (*down_slices)[e]
                                       : Slice(down_exps, {e * hidden_size, 0},
                                               {hidden_size, moe_inter});
        Tensor<Mixins...> exp_out = FullyConnected(exp_h, down_w);
        if (e == 0) {
          routed_out = exp_out;
        } else {
          routed_out = Add(routed_out, exp_out);
        }
      }
    }
    scope.Bind("output", routed_out);
  }

  if (weights.shared_gate.GetStatus().ok() &&
      weights.shared_up.GetStatus().ok() &&
      weights.shared_down.GetStatus().ok()) {
    // Compute the scalar shared-expert gate before `GatedMlp` so ML Drift's
    // `LinkNodes` pass sees the gate ready when visiting `shared_down`,
    // allowing both broadcast `Mul` and residual `Add(routed_out, shared_out)`
    // to fuse directly into the `shared_down` epilogue.
    std::optional<Tensor<Mixins...>> shared_gate_scalar;
    if (weights.shared_expert_gate.GetStatus().ok()) {
      shared_gate_scalar =
          Logistic(FullyConnected(input, weights.shared_expert_gate));
    }
    Tensor<Mixins...> shared_out =
        GatedMlp(input, weights.shared_gate, weights.shared_up,
                 weights.shared_down, config.activation);
    if (shared_gate_scalar.has_value()) {
      shared_out = Mul(shared_out, *shared_gate_scalar);
    }
    routed_out = Add(routed_out, shared_out);
  }

  return routed_out;
}

// Builds a non-gated feed-forward block from Tier-1 primitives:
// `down_proj(act(up_proj(x)))`, with `act` Swish (`FFNActivation::kSwish`) or
// tanh-approximated GELU (`FFNActivation::kGeluApproximate`). `up_proj` is
// `[intermediate_size, hidden_size]` and `down_proj` `[hidden_size,
// intermediate_size]`.
template <class... Mixins>
Tensor<Mixins...> Mlp(const Tensor<Mixins...>& input,
                      const Tensor<Mixins...>& up_proj,
                      const Tensor<Mixins...>& down_proj,
                      FFNActivation activation = FFNActivation::kSwish) {
  Tensor<Mixins...> hidden = FullyConnected(input, up_proj);
  hidden = (activation == FFNActivation::kGeluApproximate)
               ? Gelu(hidden, /*approximate=*/true)
               : Swish(hidden);
  return FullyConnected(hidden, down_proj);
}

// Precomputes combined Per-Layer Input Embeddings (`[batch, seq_len,
// num_layers * ple_dim]`) from `proj` (`FullyConnected(hidden, model_proj_w)`)
// and `per_layer_inputs` (`[batch, seq_len, num_layers * ple_dim]`):
//   `proj_scaled = proj * (1 / sqrt(hidden_size))`
//   `proj_normed = RmsNorm(Reshape(proj_scaled, [B, S * L, ple_dim]), norm_w)`
//   `ple_scaled  = per_layer_inputs * sqrt(ple_dim)`
//   `out         = (Reshape(proj_normed, [B, S, L * ple_dim]) + ple_scaled) /
//   sqrt(2)`
//
// On ML Drift when `ple_dim % 4 == 0`, emits a single fused
// `PerLayerInputPrepOperation` GPU kernel (`1` dispatch instead of `6`, and `0`
// full-tensor `Reshape` copy kernels). On CPU backends, decomposes into Tier-1
// ops.
template <class... Mixins>
Tensor<Mixins...> PerLayerInputPrep(const Tensor<Mixins...>& proj,
                                    const Tensor<Mixins...>& per_layer_inputs,
                                    const Tensor<Mixins...>& proj_norm_weight,
                                    const Tensor<Mixins...>& eps_scalar,
                                    int batch, int seq_len, int num_layers,
                                    int ple_dim, int hidden_size,
                                    float rms_norm_eps) {
  if (batch <= 0 || seq_len <= 0 || num_layers <= 0 || ple_dim <= 0 ||
      hidden_size <= 0 ||
      int64_t{num_layers} * ple_dim > std::numeric_limits<int>::max() ||
      int64_t{seq_len} * num_layers > std::numeric_limits<int>::max()) {
    return Tensor<Mixins...>(absl::InvalidArgumentError(
        absl::StrCat("PerLayerInputPrep: invalid dimensions batch=", batch,
                     ", seq_len=", seq_len, ", num_layers=", num_layers,
                     ", ple_dim=", ple_dim, ", hidden_size=", hidden_size)));
  }
  const int total_ple_dim = num_layers * ple_dim;
  if constexpr (kHasMlDriftMixin<Mixins...>) {
    if (ple_dim > 0 && ple_dim % 4 == 0) {
      auto op = std::make_shared<graph::PerLayerInputPrepOperation>();
      RegisterMixins<Mixins...>(op);
      op->num_layers = num_layers;
      op->ple_dim = ple_dim;
      op->hidden_size = hidden_size;
      op->rms_norm_eps = rms_norm_eps;
      op->inputs = {proj.GetRaw(), per_layer_inputs.GetRaw(),
                    proj_norm_weight.GetRaw()};
      Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
      graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
      out_info.shape = {batch, seq_len, total_ple_dim};
      out_info.type = proj.GetType();
      graph::OpDebugger::DebugOp(*op);
      return out;
    }
  }
  Tensor<Mixins...> inv_sqrt_hidden(
      {.type = Type::kFP32,
       .shape = {1, 1, 1},
       .buffer = 1.0f / std::sqrt(static_cast<float>(hidden_size))});
  Tensor<Mixins...> proj_scaled = Mul(proj, inv_sqrt_hidden);
  Tensor<Mixins...> proj_3d =
      Reshape(proj_scaled, {batch, seq_len * num_layers, ple_dim});
  Tensor<Mixins...> proj_normed =
      RmsNorm(proj_3d, proj_norm_weight, eps_scalar);
  Tensor<Mixins...> ple_tok_scale(
      {.type = Type::kFP32,
       .shape = {1, 1, 1},
       .buffer = std::sqrt(static_cast<float>(ple_dim))});
  Tensor<Mixins...> ple_tok_3d =
      Mul(Reshape(per_layer_inputs, {batch, seq_len * num_layers, ple_dim}),
          ple_tok_scale);
  Tensor<Mixins...> inv_sqrt_2({.type = Type::kFP32,
                                .shape = {1, 1, 1},
                                .buffer = 1.0f / std::sqrt(2.0f)});
  Tensor<Mixins...> combined_3d = Mul(Add(proj_normed, ple_tok_3d), inv_sqrt_2);
  return Reshape(combined_3d, {batch, seq_len, total_ple_dim});
}

// Computes `Gelu(fc_gate, approximate=true) * Slice(ple_all, layer_idx *
// ple_dim, ple_dim)`.
//
// On ML Drift when `ple_dim % 4 == 0`, emits a linkable elementwise
// `PleGateSliceMulOperation` that fuses directly into the epilogue of the
// preceding `FullyConnected(hidden, ple_gate_w)` (`0` extra kernel dispatches
// instead of `StridedSlice` + `Gelu` + `Mul` = `3` dispatches per layer).
template <class... Mixins>
Tensor<Mixins...> PleGateSliceMul(const Tensor<Mixins...>& fc_gate,
                                  const Tensor<Mixins...>& ple_all,
                                  int layer_idx, int ple_dim, int batch,
                                  int seq_len) {
  if (layer_idx < 0 || ple_dim <= 0 || batch <= 0 || seq_len <= 0 ||
      int64_t{layer_idx} * ple_dim > std::numeric_limits<int>::max()) {
    return Tensor<Mixins...>(absl::InvalidArgumentError(absl::StrCat(
        "PleGateSliceMul: invalid dimensions layer_idx=", layer_idx,
        ", ple_dim=", ple_dim, ", batch=", batch, ", seq_len=", seq_len)));
  }
  if constexpr (kHasMlDriftMixin<Mixins...>) {
    if (ple_dim % 4 == 0) {
      auto op = std::make_shared<graph::PleGateSliceMulOperation>();
      RegisterMixins<Mixins...>(op);
      op->layer_idx = layer_idx;
      op->ple_dim = ple_dim;
      op->inputs = {fc_gate.GetRaw(), ple_all.GetRaw()};
      Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
      graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
      out_info.shape = {batch, seq_len, ple_dim};
      out_info.type = fc_gate.GetType();
      graph::OpDebugger::DebugOp(*op);
      return out;
    }
  }
  Tensor<Mixins...> ple_l =
      Slice(ple_all, {0, 0, layer_idx * ple_dim}, {batch, seq_len, ple_dim});
  Tensor<Mixins...> gate = Gelu(fc_gate, /*approximate=*/true);
  return Mul(gate, ple_l);
}

// Computes:
//   `new_residual = (RmsNorm(x, norm1_scale, eps) + residual) * residual_scale`
//   `normed = has_norm2 ? RmsNorm(new_residual, norm2_scale, eps) :
//   new_residual` `out = output_clamp ? clamp(normed, min, max) : normed`
// where `norm2_scale`, `residual_scale`, and `output_clamp` are optional
// (omitted when invalid / `std::nullopt`) and `new_residual` is only returned
// when `emit_residual` is true.
//
// On ML Drift when `hidden_size % 4 == 0`, emits a single fused
// `RmsNormResidualRmsNormOperation` GPU kernel (`1` dispatch instead of `2-3`,
// keeping `new_residual` in registers for decode and coalescing along `X` for
// prefill). On CPU backends, decomposes into Tier-1 ops.
template <class... Mixins>
struct RmsNormResidualRmsNormOutput {
  // `out`.
  Tensor<Mixins...> normed = TensorHandle::Invalid();
  // `new_residual` (invalid unless `emit_residual`).
  Tensor<Mixins...> residual = TensorHandle::Invalid();
};

template <class... Mixins>
RmsNormResidualRmsNormOutput<Mixins...> RmsNormResidualRmsNorm(
    const Tensor<Mixins...>& x, const Tensor<Mixins...>& residual,
    const Tensor<Mixins...>& norm1_scale, const Tensor<Mixins...>& norm2_scale,
    const Tensor<Mixins...>& eps_scalar, float rms_norm_eps,
    const Tensor<Mixins...>& residual_scale =
        Tensor<Mixins...>(TensorHandle::Invalid()),
    bool emit_residual = true,
    const std::optional<ActivationClampRange>& output_clamp = std::nullopt) {
  if (output_clamp.has_value() && !(output_clamp->min <= output_clamp->max)) {
    return {Tensor<Mixins...>(TensorHandle::Invalid()),
            Tensor<Mixins...>(TensorHandle::Invalid())};
  }
  if (!x.GetStatus().ok()) {
    return {x, x};
  }
  // Fail like the unfused `RmsNorm` fallback, which checks `eps_scalar`.
  if (!eps_scalar.GetStatus().ok()) {
    return {eps_scalar, eps_scalar};
  }
  const bool has_norm2 = norm2_scale != TensorHandle::Invalid();
  if (has_norm2 && !norm2_scale.GetStatus().ok()) {
    return {norm2_scale, norm2_scale};
  }
  const bool has_residual_scale = residual_scale != TensorHandle::Invalid();
  if (has_residual_scale && !residual_scale.GetStatus().ok()) {
    return {residual_scale, residual_scale};
  }
  const Shape& x_shape = x.GetShape();
  if constexpr (kHasMlDriftMixin<Mixins...>) {
    auto is_supported_tensor = [](const Tensor<Mixins...>& t) {
      if (!t.GetStatus().ok()) return false;
      const absl::StatusOr<const graph::TensorInformation&> info =
          graph::GetInfo(t.GetRaw());
      return info.ok() && BitSize(info->type) >= 8 &&
             !(info->buffer != nullptr && info->quantization != nullptr);
    };
    auto to_bhwc = [](const Shape& s, int* b, int* h, int* w, int* c) {
      if (s.empty() || s.size() > 4) return false;
      for (int dim : s) {
        if (dim <= 0) return false;
      }
      *b = *h = *w = 1;
      switch (s.size()) {
        case 1:
          *c = s[0];
          return true;
        case 2:
          *b = s[0];
          *c = s[1];
          return true;
        case 3:
          *h = s[0];
          *w = s[1];
          *c = s[2];
          return true;
        case 4:
          *b = s[0];
          *h = s[1];
          *w = s[2];
          *c = s[3];
          return true;
        default:
          return false;
      }
    };
    int xb = 0, xh = 0, xw = 0, xc = 0;
    auto is_supported_scale = [&](const Tensor<Mixins...>& s) {
      if (!is_supported_tensor(s)) return false;
      int sb = 0, sh = 0, sw = 0, sc = 0;
      if (!to_bhwc(s.GetShape(), &sb, &sh, &sw, &sc)) return false;
      return sc == xc && (sb == 1 || sb == xb) && (sh == 1 || sh == xh) &&
             (sw == 1 || sw == xw);
    };
    auto is_scalar_res_scale = [&]() {
      if (!has_residual_scale) return true;
      if (!is_supported_tensor(residual_scale)) return false;
      const absl::StatusOr<const graph::TensorInformation&> info =
          graph::GetInfo(residual_scale.GetRaw());
      return info.ok() && info->GetSize() == 1;
    };
    if (to_bhwc(x_shape, &xb, &xh, &xw, &xc) && xc % 4 == 0 &&
        is_supported_tensor(x) && is_supported_tensor(residual) &&
        residual.GetShape() == x_shape && is_supported_scale(norm1_scale) &&
        (!has_norm2 || is_supported_scale(norm2_scale)) &&
        is_scalar_res_scale()) {
      auto op = std::make_shared<graph::RmsNormResidualRmsNormOperation>();
      RegisterMixins<Mixins...>(op);
      op->rms_norm_eps = rms_norm_eps;
      op->emit_residual = emit_residual;
      op->has_norm2 = has_norm2;
      if (output_clamp.has_value()) {
        op->has_output_clamp = true;
        op->output_clamp_min = output_clamp->min;
        op->output_clamp_max = output_clamp->max;
      }
      op->inputs = {x.GetRaw(), residual.GetRaw(), norm1_scale.GetRaw()};
      if (has_norm2) {
        op->inputs.push_back(norm2_scale.GetRaw());
      }
      if (has_residual_scale) {
        op->inputs.push_back(residual_scale.GetRaw());
      }
      Tensor<Mixins...> normed = AddOutput(op, absl::SourceLocation::current());
      graph::TensorInformation& normed_info = *GetInfo(normed.GetRaw());
      normed_info.shape = x_shape;
      normed_info.type = x.GetType();
      Tensor<Mixins...> res_out = TensorHandle::Invalid();
      if (emit_residual) {
        res_out = AddOutput(op, absl::SourceLocation::current());
        graph::TensorInformation& res_info = *GetInfo(res_out.GetRaw());
        res_info.shape = x_shape;
        res_info.type = x.GetType();
      }
      graph::OpDebugger::DebugOp(*op);
      return {std::move(normed), std::move(res_out)};
    }
  }
  Tensor<Mixins...> h = Add(RmsNorm(x, norm1_scale, eps_scalar), residual);
  if (has_residual_scale) {
    Tensor<Mixins...> scale = residual_scale;
    if constexpr (!kHasMlDriftMixin<Mixins...>) {
      // CPU backends multiply a 1-element `residual_scale` (e.g. Gemma 4
      // `layer_scalar`) reshaped to the rank of `x`, so `h` keeps `x`'s shape.
      const Shape& scale_shape = residual_scale.GetShape();
      if (scale_shape.size() != x_shape.size() &&
          std::all_of(scale_shape.begin(), scale_shape.end(),
                      [](int dim) { return dim == 1; })) {
        scale = Reshape(residual_scale, std::vector<int>(x_shape.size(), 1));
      }
    }
    h = Mul(h, scale);
  }
  Tensor<Mixins...> normed =
      has_norm2 ? RmsNorm(h, norm2_scale, eps_scalar) : h;
  if (output_clamp.has_value() && normed.GetStatus().ok()) {
    // `Maximum` / `Mul` need operands of one type: create the clamp constants
    // in the type of `normed` (e.g. FP16 / BF16).
    const Type clamp_type = normed.GetType();
    auto scalar_const = [&](float val) {
      return Tensor<Mixins...>(
          {.type = clamp_type, .shape = {1}, .buffer = val});
    };
    normed = Mul(Maximum(Mul(Maximum(normed, scalar_const(output_clamp->min)),
                             scalar_const(-1.0f)),
                         scalar_const(-output_clamp->max)),
                 scalar_const(-1.0f));
  }
  return {std::move(normed), emit_residual
                                 ? std::move(h)
                                 : Tensor<Mixins...>(TensorHandle::Invalid())};
}

}  // namespace models::common
}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_BLOCKS_H_
