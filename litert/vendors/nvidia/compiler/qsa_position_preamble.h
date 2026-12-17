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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QSA_POSITION_PREAMBLE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QSA_POSITION_PREAMBLE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_set>

#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// The position preamble of a graph with QSA composites: the integer
// arithmetic that turns a step's positions into rows of small constant
// tables, and the lookups of those rows, whose products are the rotary
// factors of the graph's attention and of the QSA indexer's blocks. The
// blocks' positions span the whole context, so their lookups give a row per
// block of the context. On LiteRT's CPU those rows cross to the engine on
// every step, megabytes of them per token at a long context; in the engine
// they are read from the tables by a few integers.
//
// The default partition policy leaves GATHER, SELECT and SIGN ops on the CPU:
// other models hold such ops that keep their place. PositionPreambleOps takes
// the preamble's:
//   * in a graph with a QSA composite (QsaPositionPreambleOps):
//     - the GATHER of rows (axis 0) of a constant FP32 table [rows, width] of
//       at most kMaxPositionTableBytes, by a vector of INT32 indices computed
//       at run time, into a tensor that is no output of the graph;
//     - the SELECT between INT32 tensors by a BOOL one and the SIGN of an INT32
//       tensor, by which the preamble's integer divisions round down.
//   * in a step graph without a QSA composite that has an INT32 positions
//     input (signature key `input_pos` or `positions`) and a float `embeddings`
//     input: the same ops restricted to the integer/bool cone of the positions
//     input alone (so nothing reached from another input, nor any other model's
//     GATHER/SELECT/SIGN, enters).
//
// Plain predicates over the graph, without TensorRT, so that a host test
// holds them.
namespace litert::nvidia {

// The largest table of a lookup the policy takes: a table of rotary factors
// is a few hundred kilobytes, an embedding table that should stay where it is
// hundreds of megabytes.
inline constexpr size_t kMaxPositionTableBytes = size_t{16} << 20;

// SIGN of an INT32 as the engine computes it, with two elementwise layers
// (TensorRT's unary layers take floats): the value held to [-1, 1].
inline constexpr int32_t kInt32SignLowest = -1;
inline constexpr int32_t kInt32SignHighest = 1;
constexpr int32_t Int32SignByClamp(int32_t value) {
  return std::min(std::max(value, kInt32SignLowest), kInt32SignHighest);
}

namespace qsa_position_preamble_internal {

// The rank of a tensor, -1 for one without a ranked type.
inline int Rank(const litert::compiler::Tensor& tensor) {
  const auto type = tensor.RankedTensorType();
  return type ? static_cast<int>(type->Layout().Rank()) : -1;
}

// Whether a signature tensor's name carries `key`: the tensors carry the
// signature's key behind the signature's name (mtp_step_input_pos,
// decode_embeddings), some models with an output index after it
// (decode_input_pos:0). Matches TensorRtGraphBuilder::HasSignatureKey.
inline bool HasSignatureKey(std::string name, const char* key) {
  const size_t colon = name.rfind(':');
  if (colon != std::string::npos && colon + 1 < name.size() &&
      name.find_first_not_of("0123456789", colon + 1) == std::string::npos) {
    name.erase(colon);
  }
  const std::string suffix = std::string("_") + key;
  return name == key || (name.size() > suffix.size() &&
                         name.compare(name.size() - suffix.size(),
                                      suffix.size(), suffix) == 0);
}

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
}

inline bool IsPositionConeType(litert::ElementType type) {
  return type == litert::ElementType::Int32 ||
         type == litert::ElementType::Bool;
}

// Whether `op` reads at least one tensor in `cone` and every other input of
// `op` is a constant.
inline bool ReadsOnlyConeAndConstants(
    const litert::compiler::Op& op,
    const std::unordered_set<LiteRtTensor>& cone) {
  bool reads_cone = false;
  for (const auto& input : op.Inputs()) {
    if (cone.count(input.Get()) != 0) {
      reads_cone = true;
    } else if (!input.HasWeights()) {
      return false;
    }
  }
  return reads_cone;
}

// The INT32/BOOL cone of the positions input(s) in a step graph that also
// takes float `embeddings` (not `per_layer_embeddings`). Empty if the graph
// lacks either input.
inline std::unordered_set<LiteRtTensor> StepGraphPositionCone(
    const litert::compiler::Subgraph& graph) {
  std::unordered_set<LiteRtTensor> cone;
  bool has_embeddings = false;
  for (const auto& input : graph.Inputs()) {
    if (input.HasWeights() || input.QTypeId() != kLiteRtQuantizationNone) {
      continue;
    }
    const std::string name(input.Name());
    if (input.ElementType() == litert::ElementType::Int32 &&
        (HasSignatureKey(name, "input_pos") ||
         HasSignatureKey(name, "positions"))) {
      cone.insert(input.Get());
    } else if (IsFloatLike(input.ElementType()) &&
               HasSignatureKey(name, "embeddings") &&
               !HasSignatureKey(name, "per_layer_embeddings")) {
      has_embeddings = true;
    }
  }
  if (!has_embeddings || cone.empty()) {
    cone.clear();
    return cone;
  }
  const auto ops = graph.Ops();
  for (bool changed = true; changed;) {
    changed = false;
    for (const auto& op : ops) {
      if (!ReadsOnlyConeAndConstants(op, cone)) {
        continue;
      }
      for (const auto& output : op.Outputs()) {
        if (IsPositionConeType(output.ElementType()) &&
            output.QTypeId() == kLiteRtQuantizationNone &&
            cone.insert(output.Get()).second) {
          changed = true;
        }
      }
    }
  }
  return cone;
}

}  // namespace qsa_position_preamble_internal

// Whether the graph holds a QSA composite: the indexer or the sparse
// attention.
inline bool HasQsaComposite(const litert::compiler::Subgraph& graph) {
  for (const auto& op : graph.Ops()) {
    if (op.Code() != kLiteRtOpCodeShloComposite) {
      continue;
    }
    const char* name = nullptr;
    if (op.ctx()->get_shlo_composite_op_name(op.Get(), &name) ==
            kLiteRtStatusOk &&
        name != nullptr &&
        (std::strcmp(name, "odml.qsa_indexer_update") == 0 ||
         std::strcmp(name, "odml.sparse_sdpa_transposed") == 0)) {
      return true;
    }
  }
  return false;
}

// Whether `op` looks rows of a small constant FP32 table up by INT32 indices
// computed at run time, into a tensor that is none of `graph_outputs`.
inline bool IsPositionTableLookup(
    const litert::compiler::Op& op,
    const std::unordered_set<LiteRtTensor>& graph_outputs) {
  using qsa_position_preamble_internal::Rank;
  if (op.Code() != kLiteRtOpCodeTflGather || op.Inputs().size() != 2 ||
      op.Outputs().size() != 1) {
    return false;
  }
  int32_t axis = 0;
  int32_t batch_dims = 0;
  if (op.ctx()->get_gather_axis_option(op.Get(), &axis) != kLiteRtStatusOk ||
      op.ctx()->get_gather_batch_dims_option(op.Get(), &batch_dims) !=
          kLiteRtStatusOk ||
      (axis != 0 && axis != -2) || batch_dims != 0) {
    return false;
  }
  const auto table = op.Inputs()[0];
  const auto indices = op.Inputs()[1];
  const auto rows = op.Outputs()[0];
  return table.HasWeights() &&
         table.ElementType() == litert::ElementType::Float32 &&
         table.QTypeId() == kLiteRtQuantizationNone && Rank(table) == 2 &&
         table.Weights().Bytes().size() <= kMaxPositionTableBytes &&
         !indices.HasWeights() &&
         indices.ElementType() == litert::ElementType::Int32 &&
         Rank(indices) == 1 &&
         rows.ElementType() == litert::ElementType::Float32 &&
         Rank(rows) == 2 && graph_outputs.count(rows.Get()) == 0;
}

// Whether `op` is a SELECT between INT32 tensors by a BOOL one.
inline bool IsInt32Select(const litert::compiler::Op& op) {
  return op.Code() == kLiteRtOpCodeTflSelect && op.Inputs().size() == 3 &&
         op.Outputs().size() == 1 &&
         op.Inputs()[0].ElementType() == litert::ElementType::Bool &&
         op.Inputs()[1].ElementType() == litert::ElementType::Int32 &&
         op.Inputs()[2].ElementType() == litert::ElementType::Int32 &&
         op.Outputs()[0].ElementType() == litert::ElementType::Int32;
}

// Whether `op` is the SIGN of an INT32 tensor.
inline bool IsInt32Sign(const litert::compiler::Op& op) {
  return op.Code() == kLiteRtOpCodeTflSign && op.Inputs().size() == 1 &&
         op.Outputs().size() == 1 &&
         op.Inputs()[0].ElementType() == litert::ElementType::Int32 &&
         op.Outputs()[0].ElementType() == litert::ElementType::Int32;
}

// The ops of the position preamble that the default policy takes into the
// engine besides its own: none for a graph without a QSA composite.
inline std::unordered_set<LiteRtOp> QsaPositionPreambleOps(
    const litert::compiler::Subgraph& graph) {
  std::unordered_set<LiteRtOp> preamble;
  if (!HasQsaComposite(graph)) {
    return preamble;
  }
  std::unordered_set<LiteRtTensor> graph_outputs;
  for (const auto& output : graph.Outputs()) {
    graph_outputs.insert(output.Get());
  }
  for (const auto& op : graph.Ops()) {
    if (IsPositionTableLookup(op, graph_outputs) || IsInt32Select(op) ||
        IsInt32Sign(op)) {
      preamble.insert(op.Get());
    }
  }
  return preamble;
}

// The position preamble ops that the default policy takes into the engine:
// for graphs with a QSA composite, QsaPositionPreambleOps unchanged; for a
// step graph without one (having an INT32 `input_pos`/`positions` input and a
// float `embeddings` input), only the lookups whose indices lie in the
// integer/bool cone of the positions input, and the INT32 SELECT / SIGN ops
// whose non-constant inputs all lie in that cone.
inline std::unordered_set<LiteRtOp> PositionPreambleOps(
    const litert::compiler::Subgraph& graph) {
  if (HasQsaComposite(graph)) {
    return QsaPositionPreambleOps(graph);
  }
  std::unordered_set<LiteRtOp> preamble;
  const auto cone =
      qsa_position_preamble_internal::StepGraphPositionCone(graph);
  if (cone.empty()) {
    return preamble;
  }
  std::unordered_set<LiteRtTensor> graph_outputs;
  for (const auto& output : graph.Outputs()) {
    graph_outputs.insert(output.Get());
  }
  for (const auto& op : graph.Ops()) {
    if (IsPositionTableLookup(op, graph_outputs)) {
      if (cone.count(op.Inputs()[1].Get()) != 0) {
        preamble.insert(op.Get());
      }
    } else if (IsInt32Sign(op)) {
      if (cone.count(op.Inputs()[0].Get()) != 0) {
        preamble.insert(op.Get());
      }
    } else if (IsInt32Select(op) &&
               qsa_position_preamble_internal::ReadsOnlyConeAndConstants(
                   op, cone)) {
      preamble.insert(op.Get());
    }
  }
  return preamble;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QSA_POSITION_PREAMBLE_H_
