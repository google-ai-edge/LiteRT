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
#include <vector>

#include "SafeInt.hpp"  // from @SafeInt
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/inlined_vector.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/internal/litert_consts.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"

namespace litert::internal {

inline LiteRtStatus InferSplit(const LiteRtOpT& op,
                               absl::Span<const Dims> input_shapes,
                               std::vector<Dims>& output_shapes) {
  constexpr int kSplitMinArgs = 2;
  constexpr int kAxisArgIndex = 0;
  constexpr int kInputArgIndex = 1;
  constexpr size_t kShapeTensorSize = sizeof(int32_t);

  // Inputs: Axis, Input.
  if (input_shapes.size() < kSplitMinArgs || output_shapes.empty() ||
      op.Inputs().size() < kSplitMinArgs ||
      op.Inputs()[kAxisArgIndex] == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto& axis_tensor = op.Input(kAxisArgIndex);
  const auto& input_shape = input_shapes[kInputArgIndex];

  const auto& opts = GetTflOptions(op);
  const auto* split_opts = opts.AsSplitOptions();
  int32_t num_splits = split_opts ? split_opts->num_splits : op.NumOutputs();
  if (num_splits <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (axis_tensor.Weights().Buffer().Size() >= kShapeTensorSize) {
    auto buf = axis_tensor.Weights().Buffer();
    int32_t axis = *reinterpret_cast<const int32_t*>(buf.Data());
    if ((axis < 0 && !SafeAdd(axis, input_shape.size(), axis)) || axis < 0 ||
        static_cast<size_t>(axis) >= input_shape.size()) {
      return kLiteRtStatusErrorInvalidArgument;
    }

    Dims out_shape = input_shape;
    if (out_shape[axis] != -1) {
      out_shape[axis] /= num_splits;
    }

    output_shapes.resize(num_splits);
    for (size_t i = 0; i < output_shapes.size(); ++i)
      output_shapes[i] = out_shape;
    return kLiteRtStatusOk;
  }

  // Assume generic split if axis unknown.
  output_shapes[0] = Dims(input_shape.size(), -1);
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
