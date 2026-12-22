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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ELEMENT_SCATTER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ELEMENT_SCATTER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// Two ops found in graphs that extend read-only caches (cache_extension.h)
// and that otherwise split the graph on the CPU:
//  - shlo.scatter that overwrites one element of an INT32 tensor with an
//    assign update computation (old, new) -> new, at an unambiguous constant
//    position;
//  - tfl.broadcast_to with a static input, a static output and a constant
//    INT32 or INT64 target shape equal to the output's dimensions.
//
// The plugin cannot read which operand axis each scatter index is for (the
// scatter's dimension numbers are not among the options the compiler context
// gives), so the scatter form is the one where the element does not depend
// on them: every index zero, or one index that is not zero and fits a single
// axis.
//
// Plain predicates over the graph, without TensorRT or CUDA, so that a host
// test holds them.
namespace litert::nvidia {

// The kind of a SCATTER in the compile log's tracked ops (tracked_ops_log.h)
// and why one is not taken.
inline constexpr char kElementScatterTrackedKind[] = "shlo.scatter";
inline constexpr char kElementScatterNoRegionSource[] = "no_region_source";
inline constexpr char kElementScatterBodyNotAssign[] = "body_not_assign";
inline constexpr char kElementScatterIndicesNotConstant[] =
    "indices_not_constant";
inline constexpr char kElementScatterIndexAmbiguous[] = "index_ambiguous";
inline constexpr char kElementScatterIndexOutOfBounds[] = "index_out_of_bounds";
inline constexpr char kElementScatterUpdateNotScalar[] = "update_not_scalar";
inline constexpr char kElementScatterTypeOrShape[] = "type_or_shape";

// The kind of a BROADCAST_TO in the compile log's tracked ops and why one is
// not taken.
inline constexpr char kBroadcastToTrackedKind[] = "tfl.broadcast_to";
inline constexpr char kBroadcastToDynamicShape[] = "dynamic_shape";
inline constexpr char kBroadcastToTargetShape[] = "target_shape";
inline constexpr char kBroadcastToFillBytes[] = "fill_bytes";

// The most dimensions of a tensor: those of a TensorRT tensor.
inline constexpr size_t kMaxElementScatterRank = 8;

// Default byte cap for the constant masks built when lowering a broadcast or
// scatter (matches the graph builder's fill byte cap).
inline constexpr uint64_t kDefaultMaxStaticBroadcastBytes = uint64_t{16} << 20;

// A scatter of the form.
struct ElementScatter {
  // The operand's dimensions.
  size_t rank = 0;
  std::array<int32_t, kMaxElementScatterRank> dims = {};
  // The element written: its index along each axis, and among the operand's
  // elements in row-major order.
  std::array<int32_t, kMaxElementScatterRank> position = {};
  uint64_t offset = 0;
  // The operand's elements.
  uint64_t elements = 0;
};

// The scatter form, or the token of the first condition it fails.
struct ElementScatterMatch {
  std::optional<ElementScatter> scatter;
  const char* reject_reason = nullptr;
};

// A broadcast of the form.
struct StaticBroadcast {
  size_t input_rank = 0;
  size_t output_rank = 0;
  std::array<int32_t, kMaxElementScatterRank> output_dims = {};
  uint64_t output_elements = 0;
  uint64_t output_bytes = 0;
};

// The broadcast form, or the token of the first condition it fails.
struct StaticBroadcastMatch {
  std::optional<StaticBroadcast> broadcast;
  const char* reject_reason = nullptr;
};

namespace element_scatter_internal {

// The dimensions of a ranked tensor of rank up to kMaxElementScatterRank
// whose dimensions are all positive and that has no strides.
inline bool StaticPositiveDims(
    const litert::compiler::Tensor& tensor,
    std::array<int32_t, kMaxElementScatterRank>* dims, size_t* rank) {
  const auto type = tensor.RankedTensorType();
  if (!type || type->Layout().HasStrides() ||
      type->Layout().Rank() > kMaxElementScatterRank) {
    return false;
  }
  const auto shape = type->Layout().Dimensions();
  *rank = shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] <= 0) {
      return false;
    }
    (*dims)[i] = shape[i];
  }
  return true;
}

// The dimensions of an unquantized INT32 tensor of rank up to
// kMaxElementScatterRank whose dimensions are all positive and that has no
// strides.
inline bool StaticInt32Dims(const litert::compiler::Tensor& tensor,
                            std::array<int32_t, kMaxElementScatterRank>* dims,
                            size_t* rank) {
  if (tensor.ElementType() != litert::ElementType::Int32 ||
      tensor.QTypeId() != kLiteRtQuantizationNone) {
    return false;
  }
  return StaticPositiveDims(tensor, dims, rank);
}

// Byte width of an element type that TensorRT's Select layer accepts, or 0.
inline uint64_t BroadcastElementBytes(litert::ElementType type) {
  switch (type) {
    case litert::ElementType::Float32:
    case litert::ElementType::Int32:
      return 4;
    case litert::ElementType::Float16:
    case litert::ElementType::BFloat16:
      return 2;
    case litert::ElementType::Int8:
    case litert::ElementType::Bool:
      return 1;
    case litert::ElementType::Int64:
      return 8;
    default:
      return 0;
  }
}

// The `count` values of a constant INT32 or INT64 index vector of that many
// elements (at most one axis larger than 1, so a 1D vector [R] or singleton-
// padded [1, ..., R], never a multi-index matrix), read from its bytes.
inline bool ReadIndexConstant(
    const litert::compiler::Tensor& tensor, size_t count,
    std::array<int64_t, kMaxElementScatterRank>* values) {
  const bool wide = tensor.ElementType() == litert::ElementType::Int64;
  if ((!wide && tensor.ElementType() != litert::ElementType::Int32) ||
      tensor.QTypeId() != kLiteRtQuantizationNone) {
    return false;
  }
  const auto type = tensor.RankedTensorType();
  if (!type || type->Layout().HasStrides() ||
      type->Layout().Rank() > kMaxElementScatterRank) {
    return false;
  }
  uint64_t elements = 1;
  size_t non_unit_axes = 0;
  for (const int32_t d : type->Layout().Dimensions()) {
    if (d <= 0 || d > static_cast<int32_t>(kMaxElementScatterRank)) {
      return false;
    }
    if (d > 1) {
      ++non_unit_axes;
    }
    elements *= static_cast<uint64_t>(d);
    if (elements > kMaxElementScatterRank) {
      return false;
    }
  }
  const auto bytes = tensor.Weights().Bytes();
  const size_t width = wide ? sizeof(int64_t) : sizeof(int32_t);
  if (non_unit_axes > 1 || elements != count || bytes.size() != count * width) {
    return false;
  }
  for (size_t i = 0; i < count; ++i) {
    if (wide) {
      int64_t value = 0;
      std::memcpy(&value, bytes.data() + i * width, width);
      (*values)[i] = value;
    } else {
      int32_t value = 0;
      std::memcpy(&value, bytes.data() + i * width, width);
      (*values)[i] = value;
    }
  }
  return true;
}

// The `output_rank` dimensions from a rank-1 constant INT32 or INT64 target
// shape tensor, read from its bytes.
inline bool ReadTargetShape(
    const litert::compiler::Tensor& tensor, size_t output_rank,
    std::array<int64_t, kMaxElementScatterRank>* target) {
  if (!tensor.HasWeights() || tensor.QTypeId() != kLiteRtQuantizationNone) {
    return false;
  }
  const bool wide = tensor.ElementType() == litert::ElementType::Int64;
  if (!wide && tensor.ElementType() != litert::ElementType::Int32) {
    return false;
  }
  const auto type = tensor.RankedTensorType();
  if (!type || type->Layout().HasStrides() || type->Layout().Rank() != 1) {
    return false;
  }
  const auto shape = type->Layout().Dimensions();
  if (shape[0] <= 0 || static_cast<size_t>(shape[0]) != output_rank) {
    return false;
  }
  const auto bytes = tensor.Weights().Bytes();
  const size_t width = wide ? sizeof(int64_t) : sizeof(int32_t);
  if (bytes.size() != output_rank * width) {
    return false;
  }
  for (size_t i = 0; i < output_rank; ++i) {
    if (wide) {
      int64_t value = 0;
      std::memcpy(&value, bytes.data() + i * width, width);
      (*target)[i] = value;
    } else {
      int32_t value = 0;
      std::memcpy(&value, bytes.data() + i * width, width);
      (*target)[i] = value;
    }
  }
  return true;
}

}  // namespace element_scatter_internal

// Whether `body`, the update computation of a scatter, gives the update for
// the element's new value: two distinct inputs, no operator, and the second
// input as its one output.
inline bool IsAssignUpdateComputation(const litert::compiler::Subgraph& body) {
  const auto inputs = body.Inputs();
  const auto outputs = body.Outputs();
  return body.Ops().empty() && inputs.size() == 2 && outputs.size() == 1 &&
         outputs[0].Get() == inputs[1].Get() &&
         inputs[0].Get() != inputs[1].Get();
}

// Matches `op` against the single-element scatter form, with `body` its
// update computation when the caller can read it (region_source.h):
//  - an update computation the caller can read (no_region_source) that gives
//    the update (body_not_assign);
//  - a SCATTER of three inputs whose operand and result are unquantized
//    INT32 tensors of the same static shape, of rank 1 to 8, and whose
//    update is an unquantized INT32 tensor (type_or_shape);
//  - the indices a constant (indices_not_constant) of as many INT32 or INT64
//    elements as the operand has axes (type_or_shape);
//  - none of them negative, and every non-zero index below the largest axis
//    (index_out_of_bounds);
//  - all of them zero, or exactly one not zero that is below the size of a
//    single axis: the element's index along that axis (index_ambiguous);
//  - an update of one element (update_not_scalar);
//  - the operand's one-hot BOOL mask fitting in `max_mask_bytes`
//    (type_or_shape).
// There is no condition on the readers of the result, nor on where the
// operand and the update come from.
inline ElementScatterMatch MatchElementScatter(
    const litert::compiler::Op& op,
    const std::optional<litert::compiler::Subgraph>& body,
    uint64_t max_mask_bytes = kDefaultMaxStaticBroadcastBytes) {
  namespace internal = element_scatter_internal;
  const auto reject = [](const char* reason) {
    return ElementScatterMatch{std::nullopt, reason};
  };
  if (op.Code() != kLiteRtOpCodeShloScatter) {
    return reject(kElementScatterTypeOrShape);
  }
  if (!body.has_value()) {
    return reject(kElementScatterNoRegionSource);
  }
  if (!IsAssignUpdateComputation(*body)) {
    return reject(kElementScatterBodyNotAssign);
  }
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (inputs.size() != 3 || outputs.size() != 1) {
    return reject(kElementScatterTypeOrShape);
  }
  ElementScatter scatter;
  std::array<int32_t, kMaxElementScatterRank> result_dims = {};
  size_t result_rank = 0;
  if (!internal::StaticInt32Dims(inputs[0], &scatter.dims, &scatter.rank) ||
      !internal::StaticInt32Dims(outputs[0], &result_dims, &result_rank) ||
      scatter.rank == 0 || result_rank != scatter.rank ||
      result_dims != scatter.dims) {
    return reject(kElementScatterTypeOrShape);
  }
  std::array<int32_t, kMaxElementScatterRank> update_dims = {};
  size_t update_rank = 0;
  if (!internal::StaticInt32Dims(inputs[2], &update_dims, &update_rank)) {
    return reject(kElementScatterTypeOrShape);
  }

  if (!inputs[1].HasWeights()) {
    return reject(kElementScatterIndicesNotConstant);
  }
  std::array<int64_t, kMaxElementScatterRank> indices = {};
  if (!internal::ReadIndexConstant(inputs[1], scatter.rank, &indices)) {
    return reject(kElementScatterTypeOrShape);
  }
  int64_t max_dim = 0;
  for (size_t i = 0; i < scatter.rank; ++i) {
    if (scatter.dims[i] > max_dim) {
      max_dim = scatter.dims[i];
    }
  }
  // The one index that is not zero, when there is exactly one.
  size_t not_zero = 0;
  int64_t value = 0;
  for (size_t i = 0; i < scatter.rank; ++i) {
    if (indices[i] < 0 || indices[i] >= max_dim) {
      return reject(kElementScatterIndexOutOfBounds);
    }
    if (indices[i] != 0) {
      ++not_zero;
      value = indices[i];
    }
  }
  if (not_zero > 1) {
    // Which index is for which axis decides the element.
    return reject(kElementScatterIndexAmbiguous);
  }
  if (not_zero == 1) {
    size_t fits = 0;
    size_t axis = 0;
    for (size_t i = 0; i < scatter.rank; ++i) {
      if (value < static_cast<int64_t>(scatter.dims[i])) {
        ++fits;
        axis = i;
      }
    }
    if (fits == 0) {
      return reject(kElementScatterIndexOutOfBounds);
    }
    if (fits > 1) {
      return reject(kElementScatterIndexAmbiguous);
    }
    scatter.position[axis] = static_cast<int32_t>(value);
  }

  for (size_t i = 0; i < update_rank; ++i) {
    if (update_dims[i] != 1) {
      return reject(kElementScatterUpdateNotScalar);
    }
  }
  if (max_mask_bytes == 0) {
    return reject(kElementScatterTypeOrShape);
  }
  scatter.elements = 1;
  for (size_t i = 0; i < scatter.rank; ++i) {
    const uint64_t dim = static_cast<uint64_t>(scatter.dims[i]);
    if (scatter.elements > max_mask_bytes / dim) {
      return reject(kElementScatterTypeOrShape);
    }
    scatter.elements *= dim;
    scatter.offset =
        scatter.offset * dim + static_cast<uint64_t>(scatter.position[i]);
  }
  return ElementScatterMatch{scatter, nullptr};
}

// Matches `op` against a static BROADCAST_TO:
//  - static ranked input and output of positive dimensions, no strides,
//    output rank 1 to 8 (dynamic_shape);
//  - unquantized matching TensorRT element type, input broadcast-compatible
//    from the right with the output, and input 1 a constant INT32 or INT64
//    rank-1 vector equal to the output's dimensions (target_shape);
//  - target volume in bytes at most `max_fill_bytes` (fill_bytes).
inline StaticBroadcastMatch MatchStaticBroadcast(
    const litert::compiler::Op& op,
    uint64_t max_fill_bytes = kDefaultMaxStaticBroadcastBytes) {
  namespace internal = element_scatter_internal;
  const auto reject = [](const char* reason) {
    return StaticBroadcastMatch{std::nullopt, reason};
  };
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (op.Code() != kLiteRtOpCodeTflBroadcastTo || inputs.size() != 2 ||
      outputs.size() != 1) {
    return reject(kBroadcastToDynamicShape);
  }
  std::array<int32_t, kMaxElementScatterRank> input_dims = {};
  StaticBroadcast broadcast;
  if (!internal::StaticPositiveDims(inputs[0], &input_dims,
                                    &broadcast.input_rank) ||
      !internal::StaticPositiveDims(outputs[0], &broadcast.output_dims,
                                    &broadcast.output_rank) ||
      broadcast.output_rank == 0) {
    return reject(kBroadcastToDynamicShape);
  }
  const uint64_t element_bytes =
      internal::BroadcastElementBytes(inputs[0].ElementType());
  if (element_bytes == 0 || inputs[0].QTypeId() != kLiteRtQuantizationNone ||
      outputs[0].QTypeId() != kLiteRtQuantizationNone ||
      inputs[0].ElementType() != outputs[0].ElementType() ||
      broadcast.input_rank > broadcast.output_rank) {
    return reject(kBroadcastToTargetShape);
  }
  for (size_t i = 0; i < broadcast.input_rank; ++i) {
    const int32_t in_dim = input_dims[broadcast.input_rank - 1 - i];
    const int32_t out_dim =
        broadcast.output_dims[broadcast.output_rank - 1 - i];
    if (in_dim != out_dim && in_dim != 1) {
      return reject(kBroadcastToTargetShape);
    }
  }
  std::array<int64_t, kMaxElementScatterRank> target = {};
  if (!internal::ReadTargetShape(inputs[1], broadcast.output_rank, &target)) {
    return reject(kBroadcastToTargetShape);
  }
  for (size_t i = 0; i < broadcast.output_rank; ++i) {
    if (target[i] != static_cast<int64_t>(broadcast.output_dims[i])) {
      return reject(kBroadcastToTargetShape);
    }
  }
  const uint64_t max_elements = max_fill_bytes / element_bytes;
  if (max_elements == 0) {
    return reject(kBroadcastToFillBytes);
  }
  uint64_t elements = 1;
  for (size_t i = 0; i < broadcast.output_rank; ++i) {
    const uint64_t dim = static_cast<uint64_t>(broadcast.output_dims[i]);
    if (elements > max_elements / dim) {
      return reject(kBroadcastToFillBytes);
    }
    elements *= dim;
  }
  broadcast.output_elements = elements;
  broadcast.output_bytes = elements * element_bytes;
  return StaticBroadcastMatch{broadcast, nullptr};
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ELEMENT_SCATTER_H_
