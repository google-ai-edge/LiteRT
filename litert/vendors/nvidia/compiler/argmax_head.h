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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ARGMAX_HEAD_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ARGMAX_HEAD_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// Recognizes ARG_MAX in its vocabulary-head role: reducing the last axis of
// the float logits produced by a FULLY_CONNECTED head with constant
// [vocab, dim] weights (through single-use RESHAPE / float CAST), over 1..8
// rows, whose integer index result reaches only graph outputs (through
// RESHAPE / integer CAST). The logits tensor itself may also be exported as a
// graph output alongside ARG_MAX.
//
// Plain predicates over the graph, without TensorRT, so that a host test
// holds them.
namespace litert::nvidia {

inline constexpr int32_t kMaxArgMaxHeadRows = 8;

struct ArgMaxHeadMatch {
  LiteRtOp head_fc = nullptr;
  LiteRtTensor logits = nullptr;
  int32_t rows = 0;
  int32_t vocab = 0;
};

namespace argmax_head_internal {

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
}

inline bool IsIntegerIndexType(litert::ElementType type) {
  return type == litert::ElementType::Int32 ||
         type == litert::ElementType::Int64;
}

inline bool IsUnquantizedFloat(const litert::compiler::Tensor& tensor) {
  return IsFloatLike(tensor.ElementType()) &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

inline bool IsUnquantizedIndex(const litert::compiler::Tensor& tensor) {
  return IsIntegerIndexType(tensor.ElementType()) &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

inline bool IsGraphOutput(
    const litert::compiler::Tensor& tensor,
    const std::unordered_set<LiteRtTensor>* graph_outputs) {
  if (graph_outputs != nullptr) {
    return graph_outputs->count(tensor.Get()) != 0;
  }
  return tensor.IsSubgraphOutput();
}

// Static positive dimensions of `tensor`; empty if unranked or any dim <= 0.
inline std::optional<std::vector<int32_t>> StaticPositiveDims(
    const litert::compiler::Tensor& tensor) {
  const auto type = tensor.RankedTensorType();
  if (!type) return std::nullopt;
  const auto dims = type->Layout().Dimensions();
  std::vector<int32_t> result(dims.begin(), dims.end());
  for (int32_t d : result) {
    if (d <= 0) return std::nullopt;
  }
  return result;
}

// Reads a single scalar or 1-element constant INT32/INT64 tensor.
inline std::optional<int64_t> ReadIntScalarConstant(
    const litert::compiler::Tensor& tensor) {
  if (!tensor.HasWeights() || !IsUnquantizedIndex(tensor)) {
    return std::nullopt;
  }
  const auto dims = StaticPositiveDims(tensor);
  if (!dims.has_value()) return std::nullopt;
  int64_t count = 1;
  for (int32_t d : *dims) {
    if (count > std::numeric_limits<int64_t>::max() / d) return std::nullopt;
    count *= d;
  }
  if (count != 1) return std::nullopt;
  const auto bytes = tensor.Weights().Bytes();
  if (tensor.ElementType() == litert::ElementType::Int32) {
    if (bytes.size() != sizeof(int32_t)) return std::nullopt;
    int32_t value = 0;
    std::memcpy(&value, bytes.data(), sizeof(value));
    return value;
  }
  if (bytes.size() != sizeof(int64_t)) return std::nullopt;
  int64_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return value;
}

// Verifies that every forward path from `root` stays integer (INT32/INT64)
// through RESHAPE / integer CAST only and ends at a graph output.
inline bool ReachesOnlyGraphOutputs(
    const litert::compiler::Tensor& root,
    const std::unordered_set<LiteRtTensor>* graph_outputs) {
  constexpr size_t kMaxVisited = 16;
  std::vector<litert::compiler::Tensor> worklist = {root};
  std::unordered_set<LiteRtTensor> visited = {root.Get()};
  bool reached_output = false;
  for (size_t i = 0; i < worklist.size(); ++i) {
    const auto cur = worklist[i];
    if (!IsUnquantizedIndex(cur)) {
      return false;
    }
    const bool is_out = IsGraphOutput(cur, graph_outputs);
    if (is_out) {
      reached_output = true;
    }
    const auto uses = cur.Uses();
    if (uses.empty()) {
      if (!is_out) {
        return false;
      }
      continue;
    }
    for (const auto& use : uses) {
      const auto code = use.user.Code();
      if ((code != kLiteRtOpCodeTflReshape && code != kLiteRtOpCodeTflCast) ||
          use.user_arg_ind != 0 || use.user.Outputs().size() != 1) {
        return false;
      }
      const auto next = use.user.Outputs()[0];
      if (!IsUnquantizedIndex(next)) {
        return false;
      }
      if (visited.insert(next.Get()).second) {
        if (visited.size() > kMaxVisited) {
          return false;
        }
        worklist.push_back(next);
      }
    }
  }
  return reached_output;
}

}  // namespace argmax_head_internal

// Matches `op` if it is an ARG_MAX over the last axis of a vocabulary head's
// logits (rows 1..8), whose integer output reaches only graph outputs.
// When `graph_outputs` is non-null, output membership is checked against it;
// otherwise Tensor::IsSubgraphOutput() is used.
inline std::optional<ArgMaxHeadMatch> MatchArgMaxHead(
    const litert::compiler::Op& op,
    const std::unordered_set<LiteRtTensor>* graph_outputs = nullptr) {
  using namespace argmax_head_internal;
  if (op.Code() != kLiteRtOpCodeTflArgMax || op.Inputs().size() != 2 ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  const auto logits = op.Inputs()[0];
  const auto axis_tensor = op.Inputs()[1];
  const auto indices = op.Outputs()[0];
  if (logits.HasWeights() || !IsUnquantizedFloat(logits) ||
      !IsUnquantizedIndex(indices)) {
    return std::nullopt;
  }
  const auto logits_dims = StaticPositiveDims(logits);
  const auto out_dims = StaticPositiveDims(indices);
  if (!logits_dims.has_value() || !out_dims.has_value() ||
      logits_dims->empty()) {
    return std::nullopt;
  }
  const int64_t rank = static_cast<int64_t>(logits_dims->size());
  const auto axis = ReadIntScalarConstant(axis_tensor);
  if (!axis.has_value() || (*axis != rank - 1 && *axis != -1)) {
    return std::nullopt;
  }
  if (out_dims->size() != logits_dims->size() - 1) {
    return std::nullopt;
  }
  int64_t rows = 1;
  for (size_t d = 0; d + 1 < logits_dims->size(); ++d) {
    if ((*out_dims)[d] != (*logits_dims)[d]) {
      return std::nullopt;
    }
    if (rows > kMaxArgMaxHeadRows) {
      return std::nullopt;
    }
    rows *= (*logits_dims)[d];
  }
  if (rows < 1 || rows > kMaxArgMaxHeadRows) {
    return std::nullopt;
  }
  const int32_t vocab = logits_dims->back();
  if (vocab < 1) {
    return std::nullopt;
  }
  // Logits may also be a graph output, but internally ARG_MAX must be its sole
  // reader.
  const auto logits_uses = logits.Uses();
  if (logits_uses.size() != 1 || logits_uses[0].user.Get() != op.Get() ||
      logits_uses[0].user_arg_ind != 0) {
    return std::nullopt;
  }
  if (!ReachesOnlyGraphOutputs(indices, graph_outputs)) {
    return std::nullopt;
  }

  // Walk backwards through single-use RESHAPE / float CAST to a
  // FULLY_CONNECTED with constant [vocab, dim] weights.
  litert::compiler::Tensor cur = logits;
  for (int hops = 0; hops < 8; ++hops) {
    if (hops > 0) {
      if (cur.Uses().size() != 1 || IsGraphOutput(cur, graph_outputs)) {
        return std::nullopt;
      }
    }
    const auto def = cur.GetDefiningOp();
    if (!def || def->Outputs().size() != 1 ||
        def->Outputs()[0].Get() != cur.Get()) {
      return std::nullopt;
    }
    if (def->Code() == kLiteRtOpCodeTflFullyConnected) {
      if (def->Inputs().size() < 2) {
        return std::nullopt;
      }
      const auto activation = def->Inputs()[0];
      const auto weights = def->Inputs()[1];
      if (activation.HasWeights() || !weights.HasWeights()) {
        return std::nullopt;
      }
      const auto w_dims = StaticPositiveDims(weights);
      if (!w_dims.has_value() || w_dims->size() != 2 || (*w_dims)[0] != vocab ||
          (*w_dims)[1] < 1) {
        return std::nullopt;
      }
      ArgMaxHeadMatch match;
      match.head_fc = def->Get();
      match.logits = logits.Get();
      match.rows = static_cast<int32_t>(rows);
      match.vocab = vocab;
      return match;
    }
    if (def->Code() == kLiteRtOpCodeTflReshape) {
      if (def->Inputs().empty()) return std::nullopt;
      const auto next = def->Inputs()[0];
      const auto next_dims = StaticPositiveDims(next);
      if (next.HasWeights() || !IsUnquantizedFloat(next) ||
          !next_dims.has_value() || next_dims->empty() ||
          next_dims->back() != vocab) {
        return std::nullopt;
      }
      cur = next;
    } else if (def->Code() == kLiteRtOpCodeTflCast) {
      if (def->Inputs().size() != 1) return std::nullopt;
      const auto next = def->Inputs()[0];
      if (next.HasWeights() || !IsUnquantizedFloat(next)) {
        return std::nullopt;
      }
      cur = next;
    } else {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

// All vocabulary-head ARG_MAX ops in `graph` admitted by the default policy.
inline std::unordered_set<LiteRtOp> ArgMaxHeadOps(
    const litert::compiler::Subgraph& graph) {
  std::unordered_set<LiteRtTensor> graph_outputs;
  for (const auto& output : graph.Outputs()) {
    graph_outputs.insert(output.Get());
  }
  std::unordered_set<LiteRtOp> ops;
  for (const auto& op : graph.Ops()) {
    if (op.Code() == kLiteRtOpCodeTflArgMax &&
        MatchArgMaxHead(op, &graph_outputs).has_value()) {
      ops.insert(op.Get());
    }
  }
  return ops;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ARGMAX_HEAD_H_
