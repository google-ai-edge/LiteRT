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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_PAD_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_PAD_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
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

inline LiteRtStatus InferPad(const LiteRtOpT& op,
                             absl::Span<const Dims> input_shapes,
                             std::vector<Dims>& output_shapes) {
  constexpr size_t kPadMinArgs = 2;
  constexpr size_t kInputArgIndex = 0;
  constexpr size_t kPaddingsArgIndex = 1;
  constexpr size_t kPairsPerDim = 2;
  constexpr size_t kShapeTensorSize = sizeof(int32_t);

  if (input_shapes.size() < kPadMinArgs || output_shapes.size() != 1 ||
      op.Inputs().size() < kPadMinArgs ||
      op.Inputs()[kPaddingsArgIndex] == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto& input_shape = input_shapes[kInputArgIndex];
  const auto& paddings_tensor = op.Input(kPaddingsArgIndex);

  if (paddings_tensor.Weights().Buffer().Size() < kShapeTensorSize) {
    // Dynamic padding.
    output_shapes[0] = Dims(input_shape.size(), -1);
    return kLiteRtStatusErrorUnsupported;
  }

  auto buf = paddings_tensor.Weights().Buffer();
  // Padding tensor is [Rank, 2] int32 or int64.
  const size_t num_elements = input_shape.size() * kPairsPerDim;
  std::vector<int64_t> paddings(num_elements);

  if (buf.Size() == num_elements * sizeof(int32_t)) {
    const uint8_t* data = buf.Data();
    for (size_t i = 0; i < num_elements; ++i) {
      int32_t val;
      std::memcpy(&val, data + i * sizeof(int32_t), sizeof(int32_t));
      paddings[i] = val;
    }
  } else if (buf.Size() == num_elements * sizeof(int64_t)) {
    std::memcpy(paddings.data(), buf.Data(), num_elements * sizeof(int64_t));
  } else {
    return kLiteRtStatusErrorInvalidArgument;
  }

  Dims out_shape = input_shape;
  for (int i = 0; i < input_shape.size(); ++i) {
    int64_t before = paddings[i * kPairsPerDim];
    int64_t after = paddings[i * kPairsPerDim + 1];
    if (before < 0 || after < 0 || out_shape[i] < -1) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (out_shape[i] != -1) {
      int32_t padded_dim = 0;
      if (!SafeAdd(out_shape[i], before, padded_dim) ||
          !SafeAdd(padded_dim, after, padded_dim)) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      out_shape[i] = padded_dim;
    }
  }

  output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

inline LiteRtStatus InferPadv2(const LiteRtOpT& op,
                               absl::Span<const Dims> input_shapes,
                               std::vector<Dims>& output_shapes) {
  return InferPad(op, input_shapes, output_shapes);
}

inline LiteRtStatus InferMirrorPad(const LiteRtOpT& op,
                                   absl::Span<const Dims> input_shapes,
                                   std::vector<Dims>& output_shapes) {
  return InferPad(op, input_shapes, output_shapes);
}

namespace detail {

struct PadLayouts {
  ContiguousLayout in_layout;
  ContiguousLayout out_layout;
  absl::InlinedVector<int32_t, kExpectedMaxTensorRank> out_dims;
};

inline Expected<PadLayouts> PreparePadLayouts(
    const int32_t* absl_nullable input_dims, int rank,
    const int32_t* absl_nullable paddings, size_t elem_size) {
  if (input_dims == nullptr || paddings == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Pad input_dims and paddings must be non-null");
  }
  const absl::Span<const int32_t> in_span =
      absl::MakeConstSpan(input_dims, rank);
  Expected<ContiguousLayout> in_layout =
      PrepareContiguousLayout(in_span, elem_size);
  if (!in_layout) {
    return in_layout.Error();
  }
  PadLayouts result;
  result.in_layout = std::move(*in_layout);
  result.out_dims.resize(rank);
  for (int d = 0; d < rank; ++d) {
    if (paddings[2 * d] < 0 || paddings[2 * d + 1] < 0) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Pad paddings must be non-negative");
    }
    int32_t out_dim = 0;
    if (!SafeAdd(input_dims[d], paddings[2 * d], out_dim) ||
        !SafeAdd(out_dim, paddings[2 * d + 1], out_dim)) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Padded dimension overflows int32_t");
    }
    result.out_dims[d] = out_dim;
  }
  Expected<ContiguousLayout> out_layout =
      PrepareContiguousLayout(result.out_dims, elem_size);
  if (!out_layout) {
    return out_layout.Error();
  }
  result.out_layout = std::move(*out_layout);
  return result;
}

}  // namespace detail

// Pads `input_data` with `constant_value` according to `paddings` (`[rank, 2]`
// before/after pairs). Rank-0 scalars copy one element without dereferencing
// `input_dims` or `paddings`. Valid empty outputs return `kLiteRtStatusOk`
// without dereferencing data pointers; empty inputs with non-empty padded
// outputs fill `output_data` with `constant_value` without reading
// `input_data`.
template <typename T>
inline LiteRtStatus ReferencePadv2(const T* absl_nullable input_data,
                                   const int32_t* absl_nullable input_dims,
                                   int rank,
                                   const int32_t* absl_nullable paddings,
                                   T constant_value,
                                   T* absl_nullable output_data) {
  if (rank < 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (rank == 0) {
    if (input_data == nullptr || output_data == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    output_data[0] = input_data[0];
    return kLiteRtStatusOk;
  }
  Expected<detail::PadLayouts> layouts =
      detail::PreparePadLayouts(input_dims, rank, paddings, sizeof(T));
  if (!layouts) {
    return layouts.Error().Status();
  }
  if (layouts->out_layout.IsEmpty()) {
    return kLiteRtStatusOk;
  }
  if (output_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (layouts->in_layout.IsEmpty()) {
    std::fill_n(output_data, layouts->out_layout.num_elements, constant_value);
    return kLiteRtStatusOk;
  }
  if (input_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  absl::InlinedVector<int32_t, kExpectedMaxTensorRank> pos(rank, 0);
  for (size_t out_idx = 0; out_idx < layouts->out_layout.num_elements;
       ++out_idx) {
    bool in_bounds = true;
    size_t in_idx = 0;
    for (int d = 0; d < rank; ++d) {
      const int32_t c = pos[d] - paddings[2 * d];
      if (c < 0 || c >= input_dims[d]) {
        in_bounds = false;
        break;
      }
      in_idx += static_cast<size_t>(c) * layouts->in_layout.strides[d];
    }
    output_data[out_idx] = in_bounds ? input_data[in_idx] : constant_value;
    for (int d = rank - 1; d >= 0; --d) {
      if (++pos[d] < layouts->out_dims[d]) break;
      pos[d] = 0;
    }
  }
  return kLiteRtStatusOk;
}

// Mirror-pads `input_data` according to `paddings` (`[rank, 2]` before/after
// pairs) in either `SYMMETRIC` (`symmetric == true`, border element included)
// or `REFLECT` (`symmetric == false`, border element excluded) mode. Enforces
// TFLite's padding bound (`pad <= dim` for `SYMMETRIC`, `pad <= dim - 1` for
// `REFLECT`, and `pad == 0` when `dim == 0`) so reflection executes in O(1)
// per coordinate.
template <typename T>
inline LiteRtStatus ReferenceMirrorPad(const T* absl_nullable input_data,
                                       const int32_t* absl_nullable input_dims,
                                       int rank,
                                       const int32_t* absl_nullable paddings,
                                       bool symmetric,
                                       T* absl_nullable output_data) {
  if (rank < 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (rank == 0) {
    if (input_data == nullptr || output_data == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    output_data[0] = input_data[0];
    return kLiteRtStatusOk;
  }
  Expected<detail::PadLayouts> layouts =
      detail::PreparePadLayouts(input_dims, rank, paddings, sizeof(T));
  if (!layouts) {
    return layouts.Error().Status();
  }
  for (int d = 0; d < rank; ++d) {
    const int32_t max_pad =
        input_dims[d] == 0 ? 0
                           : (symmetric ? input_dims[d] : (input_dims[d] - 1));
    if (paddings[2 * d] > max_pad || paddings[2 * d + 1] > max_pad) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  if (layouts->out_layout.IsEmpty()) {
    return kLiteRtStatusOk;
  }
  if (layouts->in_layout.IsEmpty() || input_data == nullptr ||
      output_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto mirror_idx = [symmetric](int64_t idx, int64_t dim) -> int64_t {
    if (idx < 0) {
      return symmetric ? (-idx - 1) : -idx;
    }
    if (idx >= dim) {
      return symmetric ? (2 * dim - 1 - idx) : (2 * dim - 2 - idx);
    }
    return idx;
  };
  absl::InlinedVector<int32_t, kExpectedMaxTensorRank> pos(rank, 0);
  for (size_t out_idx = 0; out_idx < layouts->out_layout.num_elements;
       ++out_idx) {
    size_t in_idx = 0;
    for (int d = 0; d < rank; ++d) {
      const int64_t c = mirror_idx(
          static_cast<int64_t>(pos[d]) - paddings[2 * d], input_dims[d]);
      in_idx += static_cast<size_t>(c) * layouts->in_layout.strides[d];
    }
    output_data[out_idx] = input_data[in_idx];
    for (int d = rank - 1; d >= 0; --d) {
      if (++pos[d] < layouts->out_dims[d]) break;
      pos[d] = 0;
    }
  }
  return kLiteRtStatusOk;
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_PAD_H_
