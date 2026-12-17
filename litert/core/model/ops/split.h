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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_SPLIT_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_SPLIT_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "SafeInt.hpp"  // from @SafeInt
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/inlined_vector.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/internal/litert_consts.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"

namespace litert::internal {

namespace split_internal {

inline bool HasValidDims(const Dims& shape) {
  for (int32_t d : shape) {
    if (d < -1) return false;
  }
  return true;
}

// Validates the axis tensor element type unconditionally and decodes a static
// scalar axis value when present. Sets `has_axis = false` only when axis data
// is not statically available (`buf.empty()`); malformed, wrong-sized,
// wrong-typed, or out-of-range static axis buffers return
// `kLiteRtStatusErrorInvalidArgument`.
inline LiteRtStatus ReadScalarAxis(const ShapeInferenceContext& ctx,
                                   size_t arg_index, int32_t& out,
                                   bool& has_axis) {
  has_axis = false;
  const LiteRtElementType elem_type = ctx.GetInputElementType(arg_index);
  if (elem_type != kLiteRtElementTypeNone &&
      elem_type != kLiteRtElementTypeInt32 &&
      elem_type != kLiteRtElementTypeInt64) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const absl::Span<const uint8_t> buf = ctx.GetInputData(arg_index);
  if (buf.empty()) {
    return kLiteRtStatusOk;
  }

  const bool is_int64 =
      (elem_type == kLiteRtElementTypeInt64) ||
      (elem_type == kLiteRtElementTypeNone && buf.size() == sizeof(int64_t));
  if (is_int64) {
    if (buf.size() != sizeof(int64_t)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    int64_t val = 0;
    std::memcpy(&val, buf.data(), sizeof(int64_t));
    if (val < std::numeric_limits<int32_t>::min() ||
        val > std::numeric_limits<int32_t>::max()) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    out = static_cast<int32_t>(val);
    has_axis = true;
    return kLiteRtStatusOk;
  }

  if (buf.size() != sizeof(int32_t)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::memcpy(&out, buf.data(), sizeof(int32_t));
  has_axis = true;
  return kLiteRtStatusOk;
}

template <typename T>
inline LiteRtStatus ParseSplitSizes(absl::Span<const uint8_t> splits_data,
                                    int32_t num_splits,
                                    std::vector<int32_t>& split_sizes) {
  if (splits_data.size() % sizeof(T) != 0 ||
      splits_data.size() / sizeof(T) != static_cast<size_t>(num_splits)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  split_sizes.clear();
  split_sizes.reserve(static_cast<size_t>(num_splits));
  for (int32_t i = 0; i < num_splits; ++i) {
    T val = 0;
    std::memcpy(&val, splits_data.data() + i * sizeof(T), sizeof(T));
    if (val < -1 || val > std::numeric_limits<int32_t>::max()) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    split_sizes.push_back(static_cast<int32_t>(val));
  }
  return kLiteRtStatusOk;
}

}  // namespace split_internal

// Infers the output shapes for a Split op (inputs: axis, value).
inline LiteRtStatus InferSplit(const ShapeInferenceContext& ctx,
                               InferenceResult& result) {
  constexpr size_t kSplitNumArgs = 2;
  constexpr size_t kAxisArgIndex = 0;
  constexpr size_t kInputArgIndex = 1;

  if (ctx.GetNumInputs() != kSplitNumArgs) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t expected_outputs = ctx.GetNumOutputs() > 0
                                      ? ctx.GetNumOutputs()
                                      : result.output_shapes.size();
  if (expected_outputs == 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const Dims input_shape = ctx.GetInputShape(kInputArgIndex);
  if (input_shape.empty() || !split_internal::HasValidDims(input_shape)) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const auto* split_opts = ctx.GetOptions().AsSplitOptions();
  const int32_t num_splits = split_opts
                                 ? split_opts->num_splits
                                 : static_cast<int32_t>(expected_outputs);
  if (num_splits <= 0 || static_cast<size_t>(num_splits) != expected_outputs) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  int32_t axis = 0;
  bool has_axis = false;
  if (const LiteRtStatus status =
          split_internal::ReadScalarAxis(ctx, kAxisArgIndex, axis, has_axis);
      status != kLiteRtStatusOk) {
    return status;
  }

  result.output_shapes.resize(static_cast<size_t>(num_splits));

  if (has_axis) {
    if ((axis < 0 && !SafeAdd(axis, input_shape.size(), axis)) || axis < 0 ||
        static_cast<size_t>(axis) >= input_shape.size()) {
      return kLiteRtStatusErrorInvalidArgument;
    }

    Dims out_shape = input_shape;
    if (out_shape[axis] != -1) {
      if (out_shape[axis] % num_splits != 0) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      out_shape[axis] /= num_splits;
    }

    for (Dims& out : result.output_shapes) {
      out = out_shape;
    }
    return kLiteRtStatusOk;
  }

  // Dynamic axis: preserve rank with dynamic dimensions on every output.
  const Dims dynamic_shape(input_shape.size(), -1);
  for (Dims& out : result.output_shapes) {
    out = dynamic_shape;
  }
  return kLiteRtStatusOk;
}

inline LiteRtStatus InferSplit(const LiteRtOpT& op,
                               absl::Span<const Dims> input_shapes,
                               std::vector<Dims>& output_shapes) {
  constexpr size_t kSplitNumArgs = 2;
  constexpr size_t kAxisArgIndex = 0;
  if (input_shapes.size() != kSplitNumArgs || output_shapes.empty() ||
      op.Inputs().size() != kSplitNumArgs ||
      op.Inputs()[kAxisArgIndex] == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  StandaloneShapeInferenceContext ctx(op, input_shapes);
  InferenceResult result;
  result.output_shapes = std::move(output_shapes);
  const LiteRtStatus status = InferSplit(ctx, result);
  output_shapes = std::move(result.output_shapes);
  return status;
}

// Infers the output shapes for a SplitV op (inputs: value, size_splits, axis).
inline LiteRtStatus InferSplitV(const ShapeInferenceContext& ctx,
                                InferenceResult& result) {
  constexpr size_t kSplitVNumArgs = 3;
  constexpr size_t kInputArgIndex = 0;
  constexpr size_t kSizeSplitsArgIndex = 1;
  constexpr size_t kAxisArgIndex = 2;

  if (ctx.GetNumInputs() != kSplitVNumArgs) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t expected_outputs = ctx.GetNumOutputs() > 0
                                      ? ctx.GetNumOutputs()
                                      : result.output_shapes.size();
  if (expected_outputs == 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const Dims input_shape = ctx.GetInputShape(kInputArgIndex);
  if (input_shape.empty() || !split_internal::HasValidDims(input_shape)) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const Dims size_splits_shape = ctx.GetInputShape(kSizeSplitsArgIndex);
  if (size_splits_shape.size() != 1 || size_splits_shape[0] < -1) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const LiteRtElementType splits_type =
      ctx.GetInputElementType(kSizeSplitsArgIndex);
  if (splits_type != kLiteRtElementTypeNone &&
      splits_type != kLiteRtElementTypeInt32 &&
      splits_type != kLiteRtElementTypeInt64) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const auto* split_v_opts = ctx.GetOptions().AsSplitVOptions();
  const int32_t num_splits = split_v_opts
                                 ? split_v_opts->num_splits
                                 : static_cast<int32_t>(expected_outputs);
  if (num_splits <= 0 || static_cast<size_t>(num_splits) != expected_outputs) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (size_splits_shape[0] != -1 && size_splits_shape[0] != num_splits) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  int32_t axis = 0;
  bool has_axis = false;
  if (const LiteRtStatus status =
          split_internal::ReadScalarAxis(ctx, kAxisArgIndex, axis, has_axis);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (has_axis) {
    if ((axis < 0 && !SafeAdd(axis, input_shape.size(), axis)) || axis < 0 ||
        static_cast<size_t>(axis) >= input_shape.size()) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }

  result.output_shapes.resize(static_cast<size_t>(num_splits));

  const absl::Span<const uint8_t> splits_data =
      ctx.GetInputData(kSizeSplitsArgIndex);
  if (!has_axis || splits_data.empty()) {
    Dims fallback_shape = has_axis ? input_shape : Dims(input_shape.size(), -1);
    if (has_axis) {
      fallback_shape[axis] = -1;
    }
    for (Dims& out : result.output_shapes) {
      out = fallback_shape;
    }
    return kLiteRtStatusOk;
  }

  const bool is_int64 =
      (splits_type == kLiteRtElementTypeInt64) ||
      (splits_type == kLiteRtElementTypeNone &&
       splits_data.size() % sizeof(int64_t) == 0 &&
       splits_data.size() / sizeof(int64_t) == static_cast<size_t>(num_splits));

  std::vector<int32_t> split_sizes;
  const LiteRtStatus parse_status =
      is_int64 ? split_internal::ParseSplitSizes<int64_t>(
                     splits_data, num_splits, split_sizes)
               : split_internal::ParseSplitSizes<int32_t>(
                     splits_data, num_splits, split_sizes);
  if (parse_status != kLiteRtStatusOk) {
    return parse_status;
  }

  int32_t minus_one_idx = -1;
  int64_t known_sum = 0;
  for (int32_t i = 0; i < num_splits; ++i) {
    if (split_sizes[i] == -1) {
      if (minus_one_idx != -1) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      minus_one_idx = i;
    } else if (!SafeAdd(known_sum, static_cast<int64_t>(split_sizes[i]),
                        known_sum)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }

  const int32_t axis_dim = input_shape[axis];
  if (axis_dim != -1) {
    if (minus_one_idx != -1) {
      if (known_sum > axis_dim) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      split_sizes[minus_one_idx] = static_cast<int32_t>(axis_dim - known_sum);
    } else if (known_sum != axis_dim) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }

  for (int32_t i = 0; i < num_splits; ++i) {
    Dims out_shape = input_shape;
    out_shape[axis] = split_sizes[i];
    result.output_shapes[i] = std::move(out_shape);
  }
  return kLiteRtStatusOk;
}

namespace detail {

template <typename T>
inline LiteRtStatus ExecuteSplitVWithLayout(
    const AxisLayout& layout, const T* absl_nullable input_data,
    absl::Span<const int32_t> split_sizes,
    absl::Span<T* absl_nullable const> outputs) {
  if (outputs.size() < split_sizes.size()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  size_t total_split = 0;
  for (size_t s = 0; s < split_sizes.size(); ++s) {
    if (split_sizes[s] < 0 ||
        !SafeAdd(total_split, static_cast<size_t>(split_sizes[s]),
                 total_split) ||
        total_split > layout.axis_size) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  if (total_split != layout.axis_size) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (layout.IsEmpty() || split_sizes.empty()) {
    return kLiteRtStatusOk;
  }
  if (input_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (size_t s = 0; s < split_sizes.size(); ++s) {
    if (split_sizes[s] > 0 && outputs[s] == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  for (size_t o = 0; o < layout.outer_size; ++o) {
    size_t in_offset = o * layout.axis_size * layout.inner_size;
    for (size_t s = 0; s < split_sizes.size(); ++s) {
      const size_t chunk =
          static_cast<size_t>(split_sizes[s]) * layout.inner_size;
      if (chunk > 0) {
        std::copy_n(input_data + in_offset, chunk, outputs[s] + o * chunk);
      }
      in_offset += chunk;
    }
  }
  return kLiteRtStatusOk;
}

}  // namespace detail

// Splits `input_data` along `axis` in `[-input_rank, input_rank - 1]` into
// `split_sizes.size()` variable-sized outputs (`sum(split_sizes)` must equal
// the dimension along `axis`, and `outputs.size() >= split_sizes.size()`).
// Zero-sized splits allow null output pointers, and valid empty tensors return
// `kLiteRtStatusOk` without dereferencing data pointers.
template <typename T>
inline LiteRtStatus ReferenceSplitV(
    const T* absl_nullable input_data, const int32_t* absl_nonnull input_dims,
    int input_rank, int32_t axis, absl::Span<const int32_t> split_sizes,
    absl::Span<T* absl_nullable const> outputs) {
  if (input_rank <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  Expected<AxisLayout> layout = PrepareAxisLayout(
      absl::MakeConstSpan(input_dims, input_rank), axis, sizeof(T));
  if (!layout) {
    return layout.Error().Status();
  }
  return detail::ExecuteSplitVWithLayout(*layout, input_data, split_sizes,
                                         outputs);
}

// Splits `input_data` equally along `axis` in `[-input_rank, input_rank - 1]`
// into `outputs.size()` equal chunks (`outputs` must be non-empty and divide
// the dimension along `axis` evenly). Valid empty tensors return
// `kLiteRtStatusOk` without dereferencing data pointers.
template <typename T>
inline LiteRtStatus ReferenceSplit(const T* absl_nullable input_data,
                                   const int32_t* absl_nonnull input_dims,
                                   int input_rank, int32_t axis,
                                   absl::Span<T* absl_nullable const> outputs) {
  if (input_rank <= 0 || outputs.empty()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  Expected<AxisLayout> layout = PrepareAxisLayout(
      absl::MakeConstSpan(input_dims, input_rank), axis, sizeof(T));
  if (!layout) {
    return layout.Error().Status();
  }
  if (layout->axis_size % outputs.size() != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int32_t split_size =
      static_cast<int32_t>(layout->axis_size / outputs.size());
  absl::InlinedVector<int32_t, kExpectedMaxTensorRank> split_sizes(
      outputs.size(), split_size);
  return detail::ExecuteSplitVWithLayout(*layout, input_data, split_sizes,
                                         outputs);
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_SPLIT_H_
