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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_STATE_READERS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_STATE_READERS_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// The readers of a recurrent state of a linear-attention layer: the state of
// an odml.gated_delta_block, or the shift register of an
// odml.short_conv_step. Such a state is an FP32 input of the graph, and the
// composite's second output is its updated value.
//
// A graph that takes one step has one reader per state, the composite, whose
// plugin then updates the state in place. A graph that takes several rows and
// also gives the state as it was after each of them, so that its caller keeps
// the rows it accepts, reads a state several times:
//   * the state of a block by one odml.gated_delta_block per state it gives,
//     all over the same rows, each under its own mask of the rows;
//   * the state of a convolution by the odml.short_conv_step and by the
//     windows of its shift register: CONCATENATION(state, x) along the rows,
//     x being the rows the convolution reads, and one SLICE of it, of the
//     state's shape, per state it gives.
// Each of those readers takes the graph's input, and the updated states leave
// through outputs of their own: such a state is updated out of place.
//
// The readers of such a state go to one engine or none of its composites
// does (SplitSharedStates): an engine is compiled from its own ops alone, and
// one that held a part of the readers would take the state for its own and
// update it in place under the others.
//
// Plain predicates over the graph, without TensorRT, so that a host test
// holds them.
namespace litert::nvidia {

// What reads a state.
enum class StateReaders {
  // One reader.
  kSole,
  // Two or more odml.gated_delta_block composites, each reading it as its
  // state and each with an updated state that nothing reads.
  kSharedBlocks,
  // One odml.short_conv_step, reading it as its state, and windows of the
  // shift register (IsStateWindow).
  kStateAndWindows,
  // Anything else.
  kOther,
};

// The operand of an odml.gated_delta_block and of an odml.short_conv_step
// that is the state, and the axis of a convolution's rows, which is that of
// its channels-last state's taps.
inline constexpr LiteRtParamIndex kGatedDeltaBlockStateOperand = 5;
inline constexpr LiteRtParamIndex kShortConvStateOperand = 1;
inline constexpr int kShortConvRowAxis = 1;

namespace state_readers_internal {

inline bool IsComposite(const litert::compiler::Op& op, const char* name) {
  if (op.Code() != kLiteRtOpCodeShloComposite) {
    return false;
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  const char* have = nullptr;
  return ctx != nullptr &&
         LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_shlo_composite_op_name) &&
         ctx->get_shlo_composite_op_name(op.Get(), &have) == kLiteRtStatusOk &&
         have != nullptr && std::strcmp(have, name) == 0;
}

inline bool IsUnquantizedFloat32(const litert::compiler::Tensor& tensor) {
  return tensor.ElementType() == litert::ElementType::Float32 &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

// The dimensions of a tensor of rank 3 whose dimensions are all positive;
// empty for any other.
inline std::vector<int32_t> Rank3Dims(const litert::compiler::Tensor& tensor) {
  const auto type = tensor.RankedTensorType();
  if (!type) {
    return {};
  }
  const auto dims = type->Layout().Dimensions();
  if (dims.size() != 3 || dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0) {
    return {};
  }
  return {dims[0], dims[1], dims[2]};
}

// The values of a constant INT32 tensor of `count` elements; empty for any
// other.
inline std::vector<int32_t> Int32Constant(
    const litert::compiler::Tensor& tensor, size_t count) {
  if (!tensor.HasWeights() ||
      tensor.ElementType() != litert::ElementType::Int32) {
    return {};
  }
  const auto bytes = tensor.Weights().Bytes();
  if (bytes.size() != count * sizeof(int32_t)) {
    return {};
  }
  std::vector<int32_t> values(count);
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

// Whether `op` reads rows of `window`, the CONCATENATION of `state` and
// `rows` rows, as one state: a SLICE of the state's shape that begins at a
// constant row, which gives an unquantized FP32 output of the graph that
// nothing reads.
inline bool IsWindowState(const litert::compiler::Op& op,
                          const litert::compiler::Tensor& window,
                          const std::vector<int32_t>& state, int32_t rows) {
  if (op.Code() != kLiteRtOpCodeTflSlice || op.Inputs().size() != 3 ||
      op.Outputs().size() != 1 || op.Inputs()[0].Get() != window.Get()) {
    return false;
  }
  const auto begin = Int32Constant(op.Inputs()[1], 3);
  const auto given = op.Outputs()[0];
  return begin.size() == 3 && begin[0] == 0 && begin[2] == 0 &&
         begin[kShortConvRowAxis] >= 0 && begin[kShortConvRowAxis] <= rows &&
         IsUnquantizedFloat32(given) && Rank3Dims(given) == state &&
         given.Uses().empty() && given.IsSubgraphOutput();
}

}  // namespace state_readers_internal

// Whether `op` is a window of the shift register `state` of a convolution
// that reads the rows `x`: CONCATENATION(state, x) along the rows without a
// fused activation, unquantized FP32, no output of the graph, and read only
// by SLICEs that each give one state (IsWindowState).
inline bool IsStateWindow(const litert::compiler::Op& op,
                          const litert::compiler::Tensor& state,
                          const litert::compiler::Tensor& x) {
  using state_readers_internal::IsUnquantizedFloat32;
  using state_readers_internal::IsWindowState;
  using state_readers_internal::Rank3Dims;
  if (op.Code() != kLiteRtOpCodeTflConcatenation || op.Inputs().size() != 2 ||
      op.Outputs().size() != 1 || op.Inputs()[0].Get() != state.Get() ||
      op.Inputs()[1].Get() != x.Get()) {
    return false;
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  int32_t axis = 0;
  uint32_t activation = litert::kActivationFunctionTypeNone;
  if (ctx == nullptr ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                          get_concatenation_axis_option) ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                          get_concatenation_fused_activation_option) ||
      ctx->get_concatenation_axis_option(op.Get(), &axis) != kLiteRtStatusOk ||
      ctx->get_concatenation_fused_activation_option(op.Get(), &activation) !=
          kLiteRtStatusOk ||
      (axis != kShortConvRowAxis && axis != kShortConvRowAxis - 3) ||
      activation != litert::kActivationFunctionTypeNone) {
    return false;
  }
  const auto window = op.Outputs()[0];
  const auto state_dims = Rank3Dims(state);
  const auto x_dims = Rank3Dims(x);
  if (state_dims.empty() || x_dims.empty() || x_dims[0] != state_dims[0] ||
      x_dims[2] != state_dims[2] || !IsUnquantizedFloat32(state) ||
      !IsUnquantizedFloat32(x) || !IsUnquantizedFloat32(window) ||
      Rank3Dims(window) != std::vector<int32_t>{state_dims[0],
                                                state_dims[1] + x_dims[1],
                                                state_dims[2]} ||
      window.IsSubgraphOutput()) {
    return false;
  }
  for (const auto& use : window.Uses()) {
    if (use.user_arg_ind != 0 ||
        !IsWindowState(use.user, window, state_dims, x_dims[1])) {
      return false;
    }
  }
  return true;
}

// What reads `state`. One reader is kSole whatever the state is, as the
// plugins of the composites have always asked; the other kinds are of an
// unquantized FP32 input of the graph. The readers are told by their form
// alone: whether the engine takes each of them is not asked. With
// kStateAndWindows, `windows` (when given) gets the windows.
inline StateReaders ClassifyStateReaders(
    const litert::compiler::Tensor& state,
    std::vector<LiteRtOp>* windows = nullptr) {
  using state_readers_internal::IsComposite;
  const auto uses = state.Uses();
  if (uses.size() == 1) {
    return StateReaders::kSole;
  }
  if (uses.empty() || !state.IsSubgraphInput() ||
      !state_readers_internal::IsUnquantizedFloat32(state)) {
    return StateReaders::kOther;
  }
  bool blocks = true;
  for (const auto& use : uses) {
    blocks = blocks && IsComposite(use.user, "odml.gated_delta_block") &&
             use.user_arg_ind == kGatedDeltaBlockStateOperand &&
             use.user.Outputs().size() == 2 &&
             use.user.Outputs()[1].Uses().empty();
  }
  if (blocks) {
    return StateReaders::kSharedBlocks;
  }
  const litert::compiler::Tensor::TensorUse* conv = nullptr;
  for (const auto& use : uses) {
    if (!IsComposite(use.user, "odml.short_conv_step")) {
      continue;
    }
    if (conv != nullptr || use.user_arg_ind != kShortConvStateOperand) {
      return StateReaders::kOther;
    }
    conv = &use;
  }
  if (conv == nullptr) {
    return StateReaders::kOther;
  }
  const auto x = conv->user.Inputs()[0];
  std::vector<LiteRtOp> found;
  for (const auto& use : uses) {
    if (&use == conv) {
      continue;
    }
    if (!IsStateWindow(use.user, state, x)) {
      return StateReaders::kOther;
    }
    found.push_back(use.user.Get());
  }
  if (windows != nullptr) {
    *windows = std::move(found);
  }
  return StateReaders::kStateAndWindows;
}

// A state with several readers that a selection of ops splits, and every
// composite reading it (including any not in the selection, so dropping them
// from candidates prevents a later filter pass from bringing one back).
struct SplitSharedState {
  LiteRtTensor state = nullptr;
  std::vector<LiteRtOp> composites;
};

// The states of `graph` with several readers (kSharedBlocks,
// kStateAndWindows) that have a composite in a selection of ops without
// having every reader in that composite's island: a block, the convolution
// or a window that is not selected, or that is in another island. `island_of`
// has the island of each selected op. The SLICEs of a window read the window,
// not the state, and may be anywhere. An engine is compiled from the ops of
// its island alone: to one that held a part of the readers the state would
// have fewer readers, or one, and a state with one reader is updated in
// place. The composites of such a state are to leave the selection.
inline std::vector<SplitSharedState> SplitSharedStates(
    const litert::compiler::Subgraph& graph,
    const std::unordered_map<LiteRtOp, size_t>& island_of) {
  using state_readers_internal::IsComposite;
  std::vector<SplitSharedState> split;
  std::unordered_set<LiteRtTensor> seen;
  for (const auto& op : graph.Ops()) {
    LiteRtParamIndex operand = 0;
    if (IsComposite(op, "odml.gated_delta_block")) {
      operand = kGatedDeltaBlockStateOperand;
    } else if (IsComposite(op, "odml.short_conv_step")) {
      operand = kShortConvStateOperand;
    } else {
      continue;
    }
    if (op.Inputs().size() <= operand) {
      continue;
    }
    const auto state = op.Inputs()[operand];
    if (!seen.insert(state.Get()).second) {
      continue;
    }
    const StateReaders readers = ClassifyStateReaders(state);
    if (readers != StateReaders::kSharedBlocks &&
        readers != StateReaders::kStateAndWindows) {
      continue;
    }
    // Every reader of such a state is a composite or a window.
    SplitSharedState found;
    found.state = state.Get();
    bool together = true;
    bool any_selected_composite = false;
    const size_t* island = nullptr;
    for (const auto& use : state.Uses()) {
      const bool composite = use.user.Code() == kLiteRtOpCodeShloComposite;
      if (composite) {
        found.composites.push_back(use.user.Get());
      }
      const auto selected = island_of.find(use.user.Get());
      if (selected == island_of.end()) {
        together = false;
        continue;
      }
      together = together && (island == nullptr || *island == selected->second);
      island = &selected->second;
      any_selected_composite = any_selected_composite || composite;
    }
    if (!together && any_selected_composite) {
      split.push_back(std::move(found));
    }
  }
  return split;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_STATE_READERS_H_
