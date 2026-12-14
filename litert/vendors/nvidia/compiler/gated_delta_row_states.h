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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_ROW_STATES_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_ROW_STATES_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include "litert/vendors/nvidia/compiler/state_readers.h"

// Pure-host matchers for multi-row Gated DeltaNet and short-conv per-row state
// snapshot graphs (e.g. speculative verify signatures):
//   * A primary `odml.gated_delta_block` sharing its recurrent state with
//     prefix-masked sibling `odml.gated_delta_block` composites whose
//     attention outputs are unread and whose state outputs are per-row
//     snapshots (kv_cache_vstep<t>_r_*).
//   * A channels-last `odml.short_conv_step` sharing its conv state with
//     `CONCATENATION(state, x)` windows and `SLICE`s (plus any direct
//     `SLICE(x, [0, r, 0])` folded when rows >= taps) that emit per-row conv
//     snapshots (kv_cache_vstep<t>_c_* / kv_cache_vstep<t>_ple_c_*).
//
// When matched, the compiler folds all sibling blocks / window slices into a
// single in-place plugin emitting the primary outputs plus the per-row state
// snapshots in one launch (zero staging copies). Plain predicates without
// TensorRT so a fast host test holds them.
namespace litert::nvidia {

struct GatedDeltaRowStateTap {
  LiteRtOp block_op = nullptr;
  LiteRtTensor state_output = nullptr;
  // Last row index in [0, tokens - 1] included in the prefix mask (prefix
  // length = step + 1).
  int32_t step = 0;
};

struct ShortConvRowStateTap {
  LiteRtOp slice_op = nullptr;
  LiteRtTensor state_output = nullptr;
  // Start row in concat(state, x) in [0, tokens] for the (taps - 1)-row slice.
  int32_t step = 0;
};

struct ShortConvRowStateGroup {
  std::vector<LiteRtOp> window_ops;
  std::vector<ShortConvRowStateTap> taps;
};

namespace gated_delta_row_states_internal {

inline bool IsUnquantizedFloat32(const litert::compiler::Tensor& tensor) {
  return tensor.ElementType() == litert::ElementType::Float32 &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

inline bool SameFloat32Weights(const litert::compiler::Tensor& a,
                               const litert::compiler::Tensor& b) {
  if (a.Get() == b.Get()) return true;
  if (!a.HasWeights() || !b.HasWeights() || !IsUnquantizedFloat32(a) ||
      !IsUnquantizedFloat32(b)) {
    return false;
  }
  const auto ab = a.Weights().Bytes();
  const auto bb = b.Weights().Bytes();
  return ab.size() == bb.size() &&
         (ab.empty() || std::memcmp(ab.data(), bb.data(), ab.size()) == 0);
}

// Whether `tensor` is an unquantized FP32 constant of `tokens` elements holding
// `[1, ..., 1 (step + 1 ones), 0, ..., 0]` with `0 <= step < tokens`.
inline std::optional<int32_t> MatchFloat32PrefixConstant(
    const litert::compiler::Tensor& tensor, int32_t tokens) {
  if (tokens < 1 || !tensor.HasWeights() || !IsUnquantizedFloat32(tensor)) {
    return std::nullopt;
  }
  const auto bytes = tensor.Weights().Bytes();
  if (bytes.size() != static_cast<size_t>(tokens) * sizeof(float)) {
    return std::nullopt;
  }
  int32_t ones = 0;
  bool seen_zero = false;
  for (int32_t i = 0; i < tokens; ++i) {
    float value = 0.0f;
    std::memcpy(&value, bytes.data() + static_cast<size_t>(i) * sizeof(float),
                sizeof(float));
    if (!seen_zero && value == 1.0f) {
      ++ones;
    } else if (value == 0.0f) {
      seen_zero = true;
    } else {
      return std::nullopt;
    }
  }
  if (ones < 1 || ones > tokens) return std::nullopt;
  return ones - 1;
}

inline bool IsAllOnesFloat32Constant(const litert::compiler::Tensor& tensor,
                                     int32_t tokens) {
  const auto step = MatchFloat32PrefixConstant(tensor, tokens);
  return step.has_value() && *step == tokens - 1;
}

inline bool MulHasNoFusedActivation(const litert::compiler::Op& op) {
  const LiteRtCompilerContext* ctx = op.ctx();
  uint32_t activation = litert::kActivationFunctionTypeNone;
  return ctx != nullptr &&
         LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_mul_fused_activation_option) &&
         ctx->get_mul_fused_activation_option(op.Get(), &activation) ==
             kLiteRtStatusOk &&
         activation == litert::kActivationFunctionTypeNone;
}

}  // namespace gated_delta_row_states_internal

// Matches a prefix-masked `odml.gated_delta_block` sibling against `base_mask`
// (the primary block's optional mask input, or nullopt if the primary block is
// unmasked / has a constant all-ones mask). Returns `step` in [0, tokens - 1]
// (prefix length = step + 1) if `block`'s operand 6 is either:
//   - MUL(base_mask, const_prefix) (either operand order, no fused activation),
//   - const_prefix directly (when base_mask is absent or constant all-ones).
inline std::optional<int32_t> MatchGatedDeltaPrefixMask(
    const litert::compiler::Op& block,
    const std::optional<litert::compiler::Tensor>& base_mask, int32_t tokens) {
  using gated_delta_row_states_internal::IsAllOnesFloat32Constant;
  using gated_delta_row_states_internal::MatchFloat32PrefixConstant;
  using gated_delta_row_states_internal::MulHasNoFusedActivation;
  if (block.Inputs().size() != 7 || tokens < 2) return std::nullopt;
  const auto mask = block.Inputs()[6];
  const bool base_is_all_ones =
      !base_mask.has_value() || IsAllOnesFloat32Constant(*base_mask, tokens);
  if (base_is_all_ones) {
    if (const auto direct = MatchFloat32PrefixConstant(mask, tokens);
        direct.has_value()) {
      return direct;
    }
  }
  if (!base_mask.has_value()) return std::nullopt;
  const auto def = mask.GetDefiningOp();
  if (!def || def->Code() != kLiteRtOpCodeTflMul || def->Inputs().size() != 2 ||
      def->Outputs().size() != 1 || !MulHasNoFusedActivation(*def)) {
    return std::nullopt;
  }
  const auto lhs = def->Inputs()[0];
  const auto rhs = def->Inputs()[1];
  if (lhs.Get() == base_mask->Get()) {
    return MatchFloat32PrefixConstant(rhs, tokens);
  }
  if (rhs.Get() == base_mask->Get()) {
    return MatchFloat32PrefixConstant(lhs, tokens);
  }
  return std::nullopt;
}

// Matches a primary `odml.gated_delta_block` (`primary`) and all sibling
// prefix-masked blocks sharing `primary.Inputs()[5]` (state) and
// `primary.Inputs()[0]` (conv_out). `same_params(other)` verifies that `other`
// parses with identical LiteRtNvidiaGatedDeltaBlockParams to `primary`.
// Returns the sibling taps (at least 1, at most `max_row_states`), or nullopt
// if any sibling fails the prefix-mask, input-identity, or unread-output checks.
template <typename SameParamsFn>
inline std::optional<std::vector<GatedDeltaRowStateTap>>
MatchGatedDeltaRowStateGroup(const litert::compiler::Op& primary,
                             int32_t tokens, int32_t max_row_states,
                             SameParamsFn same_params) {
  using gated_delta_row_states_internal::SameFloat32Weights;
  using state_readers_internal::IsComposite;
  if (tokens < 2 || max_row_states < 1 || primary.Inputs().size() < 6 ||
      primary.Inputs().size() > 7 || primary.Outputs().size() != 2) {
    return std::nullopt;
  }
  const auto conv_out = primary.Inputs()[0];
  const auto zba = primary.Inputs()[1];
  const auto rec_state = primary.Inputs()[kGatedDeltaBlockStateOperand];
  if (conv_out.IsSubgraphOutput() ||
      ClassifyStateReaders(rec_state) != StateReaders::kSharedBlocks) {
    return std::nullopt;
  }
  std::optional<litert::compiler::Tensor> base_mask;
  if (primary.Inputs().size() == 7) {
    base_mask = primary.Inputs()[6];
  }
  std::vector<GatedDeltaRowStateTap> taps;
  std::unordered_set<LiteRtOp> group_ops;
  group_ops.insert(primary.Get());
  for (const auto& use : rec_state.Uses()) {
    if (use.user.Get() == primary.Get()) continue;
    const auto other = use.user;
    if (!IsComposite(other, "odml.gated_delta_block") ||
        other.Inputs().size() != 7 || other.Outputs().size() != 2 ||
        other.Inputs()[0].Get() != conv_out.Get() ||
        other.Inputs()[1].Get() != zba.Get() ||
        !SameFloat32Weights(other.Inputs()[2], primary.Inputs()[2]) ||
        !SameFloat32Weights(other.Inputs()[3], primary.Inputs()[3]) ||
        !SameFloat32Weights(other.Inputs()[4], primary.Inputs()[4]) ||
        other.Inputs()[5].Get() != rec_state.Get() ||
        !other.Outputs()[0].Uses().empty() ||
        other.Outputs()[0].IsSubgraphOutput() ||
        !other.Outputs()[1].Uses().empty() || !same_params(other)) {
      return std::nullopt;
    }
    const auto step = MatchGatedDeltaPrefixMask(other, base_mask, tokens);
    if (!step.has_value()) return std::nullopt;
    if (!group_ops.insert(other.Get()).second) return std::nullopt;
    taps.push_back(
        GatedDeltaRowStateTap{other.Get(), other.Outputs()[1].Get(), *step});
  }
  if (taps.empty() || static_cast<int32_t>(taps.size()) > max_row_states) {
    return std::nullopt;
  }
  // Every reader of conv_out must belong to this matched block group.
  for (const auto& use : conv_out.Uses()) {
    if (group_ops.count(use.user.Get()) == 0) {
      return std::nullopt;
    }
  }
  return taps;
}

// Matches the per-row conv state windows (`CONCATENATION(state, x)` + `SLICE`s)
// of a channels-last `odml.short_conv_step` whose state classifies as
// `StateReaders::kStateAndWindows`, plus any direct `SLICE(x, [0, r, 0])`
// graph outputs folded when `tokens >= taps`. Returns nullopt when the state is
// not `kStateAndWindows`, when any slice is malformed, or when the total tap
// count exceeds `max_row_states`.
inline std::optional<ShortConvRowStateGroup> MatchShortConvRowStateTaps(
    const litert::compiler::Op& conv_op, int32_t tokens, int32_t taps,
    int32_t channels, int32_t max_row_states) {
  using state_readers_internal::Int32Constant;
  using state_readers_internal::IsUnquantizedFloat32;
  using state_readers_internal::Rank3Dims;
  if (tokens < 2 || taps < 2 || channels < 1 || max_row_states < 1 ||
      conv_op.Inputs().size() < 3) {
    return std::nullopt;
  }
  const auto conv_in = conv_op.Inputs()[0];
  const auto conv_state = conv_op.Inputs()[kShortConvStateOperand];
  std::vector<LiteRtOp> windows;
  if (ClassifyStateReaders(conv_state, &windows) !=
          StateReaders::kStateAndWindows ||
      windows.empty()) {
    return std::nullopt;
  }
  const int32_t history = taps - 1;
  const std::vector<int32_t> state_dims = {1, history, channels};
  if (Rank3Dims(conv_state) != state_dims) return std::nullopt;

  ShortConvRowStateGroup group;
  group.window_ops = std::move(windows);
  std::unordered_set<LiteRtOp> seen_slices;
  for (const LiteRtOp window_raw : group.window_ops) {
    const litert::compiler::Op window_op(conv_op.ctx(), window_raw);
    if (window_op.Outputs().size() != 1) return std::nullopt;
    const auto window_out = window_op.Outputs()[0];
    for (const auto& use : window_out.Uses()) {
      const auto slice = use.user;
      if (slice.Code() != kLiteRtOpCodeTflSlice || slice.Inputs().size() != 3 ||
          slice.Outputs().size() != 1) {
        return std::nullopt;
      }
      const auto begin = Int32Constant(slice.Inputs()[1], 3);
      const auto size = Int32Constant(slice.Inputs()[2], 3);
      const auto given = slice.Outputs()[0];
      if (begin.size() != 3 || begin[0] != 0 || begin[2] != 0 ||
          begin[kShortConvRowAxis] < 0 || begin[kShortConvRowAxis] > tokens ||
          size != state_dims || !IsUnquantizedFloat32(given) ||
          Rank3Dims(given) != state_dims || !given.Uses().empty() ||
          !given.IsSubgraphOutput() || !seen_slices.insert(slice.Get()).second) {
        return std::nullopt;
      }
      group.taps.push_back(ShortConvRowStateTap{slice.Get(), given.Get(),
                                                begin[kShortConvRowAxis]});
    }
  }
  // Also absorb direct `SLICE(conv_in, [0, r, 0], state_dims)` outputs that
  // constant-folded out of `CONCAT(conv_state, conv_in)` when `tokens >= taps`.
  for (const auto& use : conv_in.Uses()) {
    if (use.user_arg_ind != 0 || use.user.Code() != kLiteRtOpCodeTflSlice ||
        use.user.Inputs().size() != 3 || use.user.Outputs().size() != 1) {
      continue;
    }
    const auto slice = use.user;
    const auto begin = Int32Constant(slice.Inputs()[1], 3);
    const auto size = Int32Constant(slice.Inputs()[2], 3);
    const auto given = slice.Outputs()[0];
    if (begin.size() != 3 || begin[0] != 0 || begin[2] != 0 ||
        begin[kShortConvRowAxis] < 0 || tokens < history ||
        begin[kShortConvRowAxis] > tokens - history || size != state_dims ||
        !IsUnquantizedFloat32(given) || Rank3Dims(given) != state_dims ||
        !given.Uses().empty() || !given.IsSubgraphOutput()) {
      continue;
    }
    if (seen_slices.insert(slice.Get()).second) {
      group.taps.push_back(ShortConvRowStateTap{
          slice.Get(), given.Get(), history + begin[kShortConvRowAxis]});
    }
  }
  if (static_cast<int32_t>(group.taps.size()) > max_row_states) {
    return std::nullopt;
  }
  return group;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_ROW_STATES_H_
