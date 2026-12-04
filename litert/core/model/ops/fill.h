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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_FILL_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_FILL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/core/model/shape_inference_types.h"

namespace litert::internal {

namespace fill_internal {

template <typename T>
inline LiteRtStatus ParseNonNegativeDims(absl::Span<const uint8_t> dims_data,
                                         int32_t expected_rank,
                                         Dims& out_shape) {
  if (dims_data.size() % sizeof(T) != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t rank = dims_data.size() / sizeof(T);
  if ((expected_rank >= 0 && rank != static_cast<size_t>(expected_rank)) ||
      rank > LITERT_TENSOR_MAX_RANK) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  out_shape.clear();
  out_shape.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    T val = 0;
    std::memcpy(&val, dims_data.data() + i * sizeof(T), sizeof(T));
    if (val < 0 || val > std::numeric_limits<int32_t>::max()) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    out_shape.push_back(static_cast<int32_t>(val));
  }
  return kLiteRtStatusOk;
}

}  // namespace fill_internal

// Infers the output shape for a Fill op (inputs: dims, value).
inline LiteRtStatus InferFill(const ShapeInferenceContext& ctx,
                              InferenceResult& result) {
  constexpr size_t kFillNumInputs = 2;
  constexpr size_t kDimsArgIndex = 0;
  constexpr size_t kValueArgIndex = 1;

  if (ctx.GetNumInputs() != kFillNumInputs || ctx.GetNumOutputs() != 1) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const Dims dims_shape = ctx.GetInputShape(kDimsArgIndex);
  if (dims_shape.size() != 1 || dims_shape[0] < -1) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  // Value input must be a 0-D scalar (or unranked, which yields empty Dims).
  const Dims value_shape = ctx.GetInputShape(kValueArgIndex);
  if (!value_shape.empty()) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  // Validate dims element type unconditionally (matching TFLite fill::Prepare).
  const LiteRtElementType elem_type = ctx.GetInputElementType(kDimsArgIndex);
  if (elem_type != kLiteRtElementTypeNone &&
      elem_type != kLiteRtElementTypeInt32 &&
      elem_type != kLiteRtElementTypeInt64) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (result.output_shapes.empty()) {
    result.output_shapes.resize(1);
  }

  const absl::Span<const uint8_t> dims_data = ctx.GetInputData(kDimsArgIndex);
  if (!dims_data.empty()) {
    const bool is_int64 =
        (elem_type == kLiteRtElementTypeInt64) ||
        (elem_type == kLiteRtElementTypeNone && dims_shape[0] > 0 &&
         dims_data.size() % sizeof(int64_t) == 0 &&
         dims_data.size() / sizeof(int64_t) ==
             static_cast<size_t>(dims_shape[0]));

    Dims out_shape;
    const LiteRtStatus status =
        is_int64 ? fill_internal::ParseNonNegativeDims<int64_t>(
                       dims_data, dims_shape[0], out_shape)
                 : fill_internal::ParseNonNegativeDims<int32_t>(
                       dims_data, dims_shape[0], out_shape);
    if (status != kLiteRtStatusOk) {
      return status;
    }
    result.output_shapes[0] = std::move(out_shape);
    return kLiteRtStatusOk;
  }

  // Empty 1-D dims tensor specifies a 0-D scalar output.
  if (dims_shape[0] == 0) {
    result.output_shapes[0].clear();
    return kLiteRtStatusOk;
  }

  // Dynamic dims tensor with known rank.
  if (dims_shape[0] > 0) {
    if (static_cast<size_t>(dims_shape[0]) > LITERT_TENSOR_MAX_RANK) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    result.output_shapes[0] = Dims(static_cast<size_t>(dims_shape[0]), -1);
    return kLiteRtStatusOk;
  }

  // dims_shape[0] == -1 (dynamic rank).
  return kLiteRtStatusErrorUnsupported;
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_FILL_H_
