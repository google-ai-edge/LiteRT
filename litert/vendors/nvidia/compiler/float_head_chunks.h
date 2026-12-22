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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_HEAD_CHUNKS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_HEAD_CHUNKS_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// A vocabulary head with float weights larger than the plugin's cap on the
// float weights of one FULLY_CONNECTED op. The cap keeps such constants out
// of the engines; a head whose result only leaves the graph, through the
// elementwise tail of a logits output, is instead lowered as products over
// row ranges of its weights, each a constant under the cap, joined along the
// output's last axis.
//
// Plain functions over sizes and the graph, without TensorRT or CUDA, so that
// a host test holds them.
namespace litert::nvidia {

// The kind of such an op in the compile log's tracked ops
// (tracked_ops_log.h), and why one is not taken. The first two are
// MatchTerminalFloatHead's; the others are the graph builder's.
inline constexpr char kFloatHeadTrackedKind[] = "float_head";
inline constexpr char kFloatHeadWeightsForm[] = "weights_form";
inline constexpr char kFloatHeadNotTerminal[] = "not_terminal";
inline constexpr char kFloatHeadChunkPlan[] = "chunk_plan";
inline constexpr char kFloatHeadSwitchOff[] = "switch_off";

// Rows [first_row, first_row + rows) of the weights.
struct FloatHeadChunk {
  uint64_t first_row = 0;
  uint64_t rows = 0;
};

// The most pieces a head is lowered in: a cap that splits a head into more
// than that was not set for heads.
inline constexpr uint64_t kMaxFloatHeadChunks = 64;

// The row ranges that cover weights [rows, columns] of `element_bytes` bytes
// per element, in order, each of at most `max_chunk_bytes` bytes and all but
// the last of as many rows as fit. nullopt when a single row exceeds the cap,
// when a size is zero or the bytes of a row do not fit 64 bits, or when the
// ranges would be more than kMaxFloatHeadChunks.
inline std::optional<std::vector<FloatHeadChunk>> PlanFloatHeadChunks(
    uint64_t rows, uint64_t columns, uint64_t element_bytes,
    uint64_t max_chunk_bytes) {
  if (rows == 0 || columns == 0 || element_bytes == 0 ||
      columns > std::numeric_limits<uint64_t>::max() / element_bytes) {
    return std::nullopt;
  }
  const uint64_t row_bytes = columns * element_bytes;
  if (row_bytes > max_chunk_bytes) {
    return std::nullopt;
  }
  const uint64_t chunk_rows = max_chunk_bytes / row_bytes;
  const uint64_t count = rows / chunk_rows + (rows % chunk_rows != 0 ? 1 : 0);
  if (count > kMaxFloatHeadChunks) {
    return std::nullopt;
  }
  std::vector<FloatHeadChunk> chunks;
  chunks.reserve(static_cast<size_t>(count));
  for (uint64_t first = 0; first < rows; first += chunk_rows) {
    const uint64_t left = rows - first;
    chunks.push_back({first, left < chunk_rows ? left : chunk_rows});
  }
  return chunks;
}

// A FULLY_CONNECTED op of the form: its weights [rows, columns].
struct TerminalFloatHead {
  uint64_t rows = 0;
  uint64_t columns = 0;
  // The elementwise ops between the head and the graph's output.
  int tail_ops = 0;
};

// The form, or the token of the first condition it fails.
struct TerminalFloatHeadMatch {
  std::optional<TerminalFloatHead> head;
  const char* reject_reason = nullptr;
};

namespace float_head_internal {

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
}

inline bool IsUnquantizedFloat(const litert::compiler::Tensor& tensor) {
  return IsFloatLike(tensor.ElementType()) &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

// A constant of one FLOAT32 or FLOAT16 element: the factor of a soft cap.
inline bool IsFloatScalarConstant(const litert::compiler::Tensor& tensor) {
  if (!tensor.HasWeights() || tensor.QTypeId() != kLiteRtQuantizationNone ||
      (tensor.ElementType() != litert::ElementType::Float32 &&
       tensor.ElementType() != litert::ElementType::Float16)) {
    return false;
  }
  const auto type = tensor.RankedTensorType();
  if (!type) {
    return false;
  }
  for (const int32_t d : type->Layout().Dimensions()) {
    if (d != 1) {
      return false;
    }
  }
  return true;
}

// A FLOAT32 constant: a bias kept outside the projection.
inline bool IsFloat32Constant(const litert::compiler::Tensor& tensor) {
  return tensor.HasWeights() &&
         tensor.ElementType() == litert::ElementType::Float32 &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

// Whether an ADD, SUB, MUL or DIV has no fused activation.
inline bool HasNoFusedActivation(const litert::compiler::Op& op) {
  const LiteRtCompilerContext* ctx = op.ctx();
  if (ctx == nullptr) {
    return false;
  }
  uint32_t activation = litert::kActivationFunctionTypeNone;
  LiteRtStatus status = kLiteRtStatusErrorUnsupported;
  switch (op.Code()) {
    case kLiteRtOpCodeTflAdd:
      status = ctx->get_add_fused_activation_option(op.Get(), &activation);
      break;
    case kLiteRtOpCodeTflSub:
      status = ctx->get_sub_fused_activation_option(op.Get(), &activation);
      break;
    case kLiteRtOpCodeTflMul:
      status = ctx->get_mul_fused_activation_option(op.Get(), &activation);
      break;
    case kLiteRtOpCodeTflDiv:
      status = ctx->get_div_fused_activation_option(op.Get(), &activation);
      break;
    default:
      break;
  }
  return status == kLiteRtStatusOk &&
         activation == litert::kActivationFunctionTypeNone;
}

// The most elementwise ops of a tail: those the builder's walk from a logits
// output back to its producer follows.
inline constexpr int kMaxTailOps = 11;

}  // namespace float_head_internal

// Matches `op` against the form:
//  - FULLY_CONNECTED with constant unquantized FLOAT32 weights of rank 2 and,
//    when it has one, a constant unquantized float bias (weights_form);
//  - whose result reaches an output of the graph that nothing reads through
//    single-consumer float ops only: RESHAPE, CAST, TANH, MUL or DIV by a
//    constant scalar, ADD or SUB of a FLOAT32 constant, the last four without
//    a fused activation (not_terminal).
inline TerminalFloatHeadMatch MatchTerminalFloatHead(
    const litert::compiler::Op& op) {
  namespace internal = float_head_internal;
  const auto reject = [](const char* reason) {
    return TerminalFloatHeadMatch{std::nullopt, reason};
  };
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (op.Code() != kLiteRtOpCodeTflFullyConnected ||
      (inputs.size() != 2 && inputs.size() != 3) || outputs.size() != 1) {
    return reject(kFloatHeadWeightsForm);
  }
  const litert::compiler::Tensor weights = inputs[1];
  const auto weights_type = weights.RankedTensorType();
  if (!internal::IsFloat32Constant(weights) || !weights_type ||
      weights_type->Layout().Rank() != 2 ||
      weights_type->Layout().HasStrides()) {
    return reject(kFloatHeadWeightsForm);
  }
  const auto dims = weights_type->Layout().Dimensions();
  if (dims[0] <= 0 || dims[1] <= 0) {
    return reject(kFloatHeadWeightsForm);
  }
  TerminalFloatHead head;
  head.rows = static_cast<uint64_t>(dims[0]);
  head.columns = static_cast<uint64_t>(dims[1]);
  // The constant holds every element, so that a row range is a byte range.
  if (head.columns >
          std::numeric_limits<uint64_t>::max() / sizeof(float) / head.rows ||
      static_cast<uint64_t>(weights.Weights().Bytes().size()) !=
          head.rows * head.columns * sizeof(float)) {
    return reject(kFloatHeadWeightsForm);
  }
  if (inputs.size() == 3 &&
      (!inputs[2].HasWeights() || !internal::IsUnquantizedFloat(inputs[2]))) {
    return reject(kFloatHeadWeightsForm);
  }

  litert::compiler::Tensor value = outputs[0];
  for (int tail_ops = 0; tail_ops <= internal::kMaxTailOps; ++tail_ops) {
    if (!internal::IsUnquantizedFloat(value)) {
      return reject(kFloatHeadNotTerminal);
    }
    const auto uses = value.Uses();
    if (uses.empty()) {
      if (!value.IsSubgraphOutput()) {
        return reject(kFloatHeadNotTerminal);
      }
      head.tail_ops = tail_ops;
      return TerminalFloatHeadMatch{head, nullptr};
    }
    // One reader, and a value that does not also leave the graph here.
    if (uses.size() != 1 || value.IsSubgraphOutput()) {
      return reject(kFloatHeadNotTerminal);
    }
    const litert::compiler::Op user = uses[0].user;
    const auto user_inputs = user.Inputs();
    const auto user_outputs = user.Outputs();
    if (user_outputs.size() != 1) {
      return reject(kFloatHeadNotTerminal);
    }
    const LiteRtParamIndex operand = uses[0].user_arg_ind;
    switch (user.Code()) {
      case kLiteRtOpCodeTflReshape:
        if (operand != 0) {
          return reject(kFloatHeadNotTerminal);
        }
        break;
      case kLiteRtOpCodeTflCast:
      case kLiteRtOpCodeTflTanh:
        if (user_inputs.size() != 1) {
          return reject(kFloatHeadNotTerminal);
        }
        break;
      case kLiteRtOpCodeTflMul:
      case kLiteRtOpCodeTflDiv:
        if (user_inputs.size() != 2 || !internal::HasNoFusedActivation(user) ||
            !internal::IsFloatScalarConstant(user_inputs[1 - operand])) {
          return reject(kFloatHeadNotTerminal);
        }
        break;
      case kLiteRtOpCodeTflAdd:
      case kLiteRtOpCodeTflSub:
        if (user_inputs.size() != 2 || !internal::HasNoFusedActivation(user) ||
            !internal::IsFloat32Constant(user_inputs[1 - operand])) {
          return reject(kFloatHeadNotTerminal);
        }
        break;
      default:
        return reject(kFloatHeadNotTerminal);
    }
    value = user_outputs[0];
  }
  return reject(kFloatHeadNotTerminal);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLOAT_HEAD_CHUNKS_H_
