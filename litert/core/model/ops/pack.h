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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_PACK_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_PACK_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "SafeInt.hpp"  // from @SafeInt
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"

namespace litert::internal {

inline LiteRtStatus InferPack(const ShapeInferenceContext& ctx,
                              InferenceResult& result) {
  const size_t num_inputs = ctx.GetNumInputs();
  if (num_inputs == 0) return kLiteRtStatusErrorInvalidArgument;

  const auto& opts = ctx.GetOptions();
  const auto* pack_opts = opts.AsPackOptions();
  constexpr int32_t kDefaultAxis = 0;
  int32_t axis = pack_opts ? pack_opts->axis : kDefaultAxis;

  constexpr size_t kFirstInputIndex = 0;
  Dims element_shape = ctx.GetInputShape(kFirstInputIndex);
  int rank = element_shape.size();
  int rank_plus_one = 0;
  if ((axis < 0 && (!SafeAdd(rank, 1, rank_plus_one) ||
                    !SafeAdd(axis, rank_plus_one, axis))) ||
      axis < 0 || axis > rank) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  // Unify across all inputs to catch mismatches and resolve dynamic -1
  // dimensions.
  for (size_t i = 1; i < num_inputs; ++i) {
    const auto& si = ctx.GetInputShape(i);
    if (si.size() != static_cast<size_t>(rank)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    for (size_t j = 0; j < static_cast<size_t>(rank); ++j) {
      if (element_shape[j] == -1 && si[j] != -1) {
        element_shape[j] = si[j];
      } else if (element_shape[j] != -1 && si[j] != -1 &&
                 element_shape[j] != si[j]) {
        return kLiteRtStatusErrorInvalidArgument;
      }
    }
  }

  Dims out_shape = element_shape;
  out_shape.insert(out_shape.begin() + axis, num_inputs);

  if (result.output_shapes.empty()) {
    result.output_shapes.resize(1);
  }
  result.output_shapes[0] = std::move(out_shape);

  // Check if all input data buffers are statically available and uniform.
  bool all_static = true;
  size_t elem_bytes = 0;
  for (size_t i = 0; i < num_inputs; ++i) {
    auto data = ctx.GetInputData(i);
    if (data.empty() || (i == 0 ? (elem_bytes = data.size()) == 0
                                : data.size() != elem_bytes)) {
      all_static = false;
      break;
    }
  }

  if (all_static) {
    // Determine outer and inner chunk sizes (in bytes) around `axis`.
    size_t outer_size = 1;
    for (int j = 0; j < axis; ++j) {
      if (element_shape[j] <= 0 ||
          !SafeMultiply(outer_size, static_cast<size_t>(element_shape[j]),
                        outer_size)) {
        all_static = false;
        break;
      }
    }
    if (all_static && elem_bytes % outer_size == 0) {
      size_t inner_bytes = elem_bytes / outer_size;
      std::vector<uint8_t> packed_data(num_inputs * elem_bytes);
      for (size_t o = 0; o < outer_size; ++o) {
        for (size_t i = 0; i < num_inputs; ++i) {
          auto data = ctx.GetInputData(i);
          const uint8_t* src = data.data() + o * inner_bytes;
          uint8_t* dst =
              packed_data.data() + (o * num_inputs + i) * inner_bytes;
          std::memcpy(dst, src, inner_bytes);
        }
      }
      result.propagated_data[0] = std::move(packed_data);
    }
  }

  return kLiteRtStatusOk;
}

inline LiteRtStatus InferPack(const LiteRtOpT& op,
                              absl::Span<const Dims> input_shapes,
                              std::vector<Dims>& output_shapes) {
  StandaloneShapeInferenceContext ctx(op, input_shapes);
  InferenceResult result;
  result.output_shapes = std::move(output_shapes);
  auto status = InferPack(ctx, result);
  output_shapes = std::move(result.output_shapes);
  return status;
}

// Packs `inputs.size()` equal-shape tensors along a newly inserted `axis` in
// `[-(input_rank + 1), input_rank]`. Rejects empty `inputs`, invalid
// rank/dimensions/axis, element/byte count overflow, or null data pointers on
// non-empty tensors with `kLiteRtStatusErrorInvalidArgument`. Valid empty
// tensors return `kLiteRtStatusOk` without dereferencing data pointers.
template <typename T>
inline LiteRtStatus ReferencePack(
    absl::Span<const T* absl_nullable const> inputs,
    const int32_t* absl_nullable input_dims, int input_rank, int32_t axis,
    T* absl_nullable output_data) {
  if (inputs.empty()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  Expected<absl::Span<const int32_t>> dims_span =
      MakeDimsSpan(input_dims, input_rank);
  if (!dims_span) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  Expected<InsertAxisLayout> layout =
      PrepareInsertAxisLayout(*dims_span, axis, sizeof(T));
  if (!layout) {
    return layout.Error().Status();
  }
  if (layout->IsEmpty()) {
    return kLiteRtStatusOk;
  }
  const size_t num_inputs = inputs.size();
  size_t total_out = 0;
  if (!SafeMultiply(layout->num_elements, num_inputs, total_out) ||
      !CheckedByteCount(total_out, sizeof(T))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (output_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (const T* in_ptr : inputs) {
    if (in_ptr == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  for (size_t o = 0; o < layout->outer_size; ++o) {
    for (size_t n = 0; n < num_inputs; ++n) {
      std::copy_n(inputs[n] + o * layout->inner_size, layout->inner_size,
                  output_data + (o * num_inputs + n) * layout->inner_size);
    }
  }
  return kLiteRtStatusOk;
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_PACK_H_
