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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_GATHER_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_GATHER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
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
#include "litert/core/util/tensor_type_util.h"

namespace litert::internal {

inline LiteRtStatus InferGather(const ShapeInferenceContext& ctx,
                                InferenceResult& result) {
  constexpr size_t kGatherNumArgs = 2;
  constexpr size_t kInputArgIndex = 0;
  constexpr size_t kIndicesArgIndex = 1;
  constexpr size_t kMaxPropagatedBytes = 1024;

  if (ctx.GetNumInputs() != kGatherNumArgs) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (ctx.GetNumOutputs() > 1 ||
      (ctx.GetNumOutputs() == 0 && result.output_shapes.size() != 1)) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const Dims input_shape = ctx.GetInputShape(kInputArgIndex);
  const Dims indices_shape = ctx.GetInputShape(kIndicesArgIndex);
  for (int32_t d : input_shape) {
    if (d < -1) return kLiteRtStatusErrorInvalidArgument;
  }
  for (int32_t d : indices_shape) {
    if (d < -1) return kLiteRtStatusErrorInvalidArgument;
  }

  const LiteRtElementType in_type = ctx.GetInputElementType(kInputArgIndex);
  const LiteRtElementType idx_type = ctx.GetInputElementType(kIndicesArgIndex);
  if (idx_type != kLiteRtElementTypeNone &&
      idx_type != kLiteRtElementTypeInt16 &&
      idx_type != kLiteRtElementTypeInt32 &&
      idx_type != kLiteRtElementTypeInt64) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (in_type == kLiteRtElementTypeTfString && input_shape.size() != 1) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const auto* gather_opts = ctx.GetOptions().AsGatherOptions();
  int32_t axis = gather_opts ? gather_opts->axis : 0;
  int32_t batch_dims = gather_opts ? gather_opts->batch_dims : 0;

  if (axis < 0 && !SafeAdd(axis, input_shape.size(), axis)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (axis < 0 || static_cast<size_t>(axis) >= input_shape.size()) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (batch_dims < 0 &&
      !SafeAdd(batch_dims, indices_shape.size(), batch_dims)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (batch_dims < 0 ||
      static_cast<size_t>(batch_dims) > indices_shape.size() ||
      batch_dims > axis) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  Dims out_shape;
  out_shape.reserve(input_shape.size() - 1 + indices_shape.size() - batch_dims);
  // Leading batch dims must match (or resolve dynamic -1 against a static dim).
  for (int32_t i = 0; i < batch_dims; ++i) {
    const int32_t in_dim = input_shape[i];
    const int32_t idx_dim = indices_shape[i];
    if (in_dim != -1 && idx_dim != -1 && in_dim != idx_dim) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    out_shape.push_back(in_dim != -1 ? in_dim : idx_dim);
  }
  // Output = batch_dims + input_shape[batch_dims:axis] +
  //          indices_shape[batch_dims:] + input_shape[axis+1:]
  for (int32_t i = batch_dims; i < axis; ++i) {
    out_shape.push_back(input_shape[i]);
  }
  for (size_t i = static_cast<size_t>(batch_dims); i < indices_shape.size();
       ++i) {
    out_shape.push_back(indices_shape[i]);
  }
  for (size_t i = static_cast<size_t>(axis) + 1; i < input_shape.size(); ++i) {
    out_shape.push_back(input_shape[i]);
  }

  if (result.output_shapes.empty()) {
    result.output_shapes.resize(1);
  }
  result.output_shapes[0] = out_shape;

  // Propagate constant/transient INT32/INT64 data for shape-computation chains
  // (e.g. SHAPE -> GATHER -> PACK -> RESHAPE).
  const absl::Span<const uint8_t> in_data = ctx.GetInputData(kInputArgIndex);
  const absl::Span<const uint8_t> idx_data = ctx.GetInputData(kIndicesArgIndex);
  if (!in_data.empty() && !idx_data.empty()) {
    auto static_num_elems = [](const Dims& dims, size_t& num_elems) -> bool {
      num_elems = 1;
      for (int32_t d : dims) {
        if (d < 0 ||
            !SafeMultiply(num_elems, static_cast<size_t>(d), num_elems)) {
          return false;
        }
      }
      return true;
    };

    size_t in_elems = 0;
    size_t idx_elems = 0;
    size_t out_elems = 0;
    if (static_num_elems(input_shape, in_elems) &&
        static_num_elems(indices_shape, idx_elems) &&
        static_num_elems(out_shape, out_elems) && in_elems > 0 &&
        out_elems > 0) {
      auto infer_int_elem_size = [](LiteRtElementType type,
                                    absl::Span<const uint8_t> data,
                                    size_t num_elems) -> size_t {
        if (type == kLiteRtElementTypeInt32) return sizeof(int32_t);
        if (type == kLiteRtElementTypeInt64) return sizeof(int64_t);
        if (type == kLiteRtElementTypeNone) {
          if (data.size() % sizeof(int32_t) == 0 &&
              data.size() / sizeof(int32_t) == num_elems) {
            return sizeof(int32_t);
          }
          if (data.size() % sizeof(int64_t) == 0 &&
              data.size() / sizeof(int64_t) == num_elems) {
            return sizeof(int64_t);
          }
        }
        return 0;
      };

      const size_t elem_size = infer_int_elem_size(in_type, in_data, in_elems);
      const size_t idx_size =
          infer_int_elem_size(idx_type, idx_data, idx_elems);

      size_t in_bytes = 0;
      size_t idx_bytes = 0;
      size_t out_bytes = 0;
      if (elem_size > 0 && idx_size > 0 &&
          SafeMultiply(in_elems, elem_size, in_bytes) &&
          SafeMultiply(idx_elems, idx_size, idx_bytes) &&
          SafeMultiply(out_elems, elem_size, out_bytes) &&
          in_data.size() == in_bytes && idx_data.size() == idx_bytes &&
          out_bytes <= kMaxPropagatedBytes) {
        std::vector<int64_t> indices(idx_elems);
        bool all_in_bounds = true;
        const int64_t axis_size = input_shape[axis];
        for (size_t i = 0; i < idx_elems; ++i) {
          int64_t raw_idx = 0;
          if (idx_size == sizeof(int64_t)) {
            std::memcpy(&raw_idx, idx_data.data() + i * sizeof(int64_t),
                        sizeof(int64_t));
          } else {
            int32_t v = 0;
            std::memcpy(&v, idx_data.data() + i * sizeof(int32_t),
                        sizeof(int32_t));
            raw_idx = v;
          }
          // Skip data propagation rather than failing shape inference on OOB
          // indices so dead/conditional branches carrying transient data do
          // not abort graph-wide inference.
          if (raw_idx < 0 || raw_idx >= axis_size) {
            all_in_bounds = false;
            break;
          }
          indices[i] = raw_idx;
        }

        if (all_in_bounds) {
          size_t batch_size = 1;
          for (int32_t i = 0; i < batch_dims; ++i) {
            batch_size *= static_cast<size_t>(input_shape[i]);
          }
          size_t outer_size = 1;
          for (int32_t i = batch_dims; i < axis; ++i) {
            outer_size *= static_cast<size_t>(input_shape[i]);
          }
          size_t inner_bytes = elem_size;
          for (size_t i = static_cast<size_t>(axis) + 1; i < input_shape.size();
               ++i) {
            inner_bytes *= static_cast<size_t>(input_shape[i]);
          }
          const size_t num_indices =
              batch_size > 0 ? idx_elems / batch_size : 0;

          std::vector<uint8_t> out_data(out_bytes);
          uint8_t* dst = out_data.data();
          for (size_t b = 0; b < batch_size; ++b) {
            for (size_t o = 0; o < outer_size; ++o) {
              for (size_t i = 0; i < num_indices; ++i) {
                const size_t idx =
                    static_cast<size_t>(indices[b * num_indices + i]);
                const uint8_t* src =
                    in_data.data() +
                    ((b * outer_size + o) * static_cast<size_t>(axis_size) +
                     idx) *
                        inner_bytes;
                std::memcpy(dst, src, inner_bytes);
                dst += inner_bytes;
              }
            }
          }
          result.propagated_data[0] = std::move(out_data);
        }
      }
    }
  }

  return kLiteRtStatusOk;
}

inline LiteRtStatus InferGather(const LiteRtOpT& op,
                                absl::Span<const Dims> input_shapes,
                                std::vector<Dims>& output_shapes) {
  if (output_shapes.size() != 1) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  StandaloneShapeInferenceContext ctx(op, input_shapes);
  InferenceResult result;
  result.output_shapes = std::move(output_shapes);
  const LiteRtStatus status = InferGather(ctx, result);
  output_shapes = std::move(result.output_shapes);
  return status;
}

inline LiteRtStatus InferGatherNd(const LiteRtOpT& op,
                                  absl::Span<const Dims> input_shapes,
                                  std::vector<Dims>& output_shapes) {
  constexpr size_t kGatherNdMinArgs = 2;
  constexpr size_t kInputArgIndex = 0;
  constexpr size_t kIndicesArgIndex = 1;

  if (input_shapes.size() < kGatherNdMinArgs || output_shapes.size() != 1) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto& input_shape = input_shapes[kInputArgIndex];
  const auto& indices_shape = input_shapes[kIndicesArgIndex];

  if (indices_shape.empty()) return kLiteRtStatusErrorInvalidArgument;
  int32_t index_rank = indices_shape.back();

  // Output = indices_shape[:-1] + input_shape[index_rank:]
  Dims out_shape;
  for (size_t i = 0; i < indices_shape.size() - 1; ++i) {
    out_shape.push_back(indices_shape[i]);
  }

  if (index_rank < 0) {
    return kLiteRtStatusErrorUnsupported;
  }

  for (size_t i = index_rank; i < input_shape.size(); ++i) {
    out_shape.push_back(input_shape[i]);
  }

  output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

inline bool HasRankedElementType(const LiteRtTensorT* tensor,
                                 LiteRtElementType expected_type) {
  return tensor != nullptr && tensor->Type().first == kLiteRtRankedTensorType &&
         tensor->Type().second.ranked_tensor_type.element_type == expected_type;
}

inline Dims BuildAxis0LookupOutputShape(const Dims& lookup_shape,
                                        const Dims& value_shape) {
  Dims out_shape = lookup_shape;
  for (size_t i = 1; i < value_shape.size(); ++i) {
    out_shape.push_back(value_shape[i]);
  }
  return out_shape;
}

inline LiteRtStatus InferEmbeddingLookup(const LiteRtOpT& op,
                                         absl::Span<const Dims> input_shapes,
                                         std::vector<Dims>& output_shapes) {
  // EmbeddingLookup looks up rows from a matrix/tensor along axis 0.
  // Inputs: ids (1D int32), params (rank >= 2).
  constexpr size_t kEmbeddingLookupArgs = 2;
  constexpr size_t kIdsArgIndex = 0;
  constexpr size_t kParamsArgIndex = 1;

  if (input_shapes.size() != kEmbeddingLookupArgs ||
      output_shapes.size() != 1) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto& ids_shape = input_shapes[kIdsArgIndex];
  const auto& params_shape = input_shapes[kParamsArgIndex];
  if (ids_shape.size() != 1 || params_shape.size() < 2) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!op.Inputs().empty()) {
    if (op.Inputs().size() != kEmbeddingLookupArgs ||
        !HasRankedElementType(op.Inputs()[kIdsArgIndex],
                              kLiteRtElementTypeInt32)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const LiteRtTensorT* params_tensor = op.Inputs()[kParamsArgIndex];
    if (params_tensor != nullptr &&
        params_tensor->Qparams().first == kLiteRtQuantizationBlockWise) {
      if (params_shape.size() != 2 ||
          params_tensor->Type().first != kLiteRtRankedTensorType) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      const LiteRtElementType params_type =
          params_tensor->Type().second.ranked_tensor_type.element_type;
      if (params_type != kLiteRtElementTypeInt4 &&
          params_type != kLiteRtElementTypeInt2) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      const auto& bw = params_tensor->Qparams().second.block_wise;
      const LiteRtTensorT* scales_tensor = bw.scales;
      if (bw.block_size <= 0 || params_shape[0] < 0 || params_shape[1] < 0 ||
          params_shape[1] % bw.block_size != 0 ||
          !HasRankedElementType(scales_tensor, kLiteRtElementTypeFloat16)) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      const auto& scale_layout =
          scales_tensor->Type().second.ranked_tensor_type.layout;
      size_t scale_elements = 1;
      for (unsigned int d = 0; d < scale_layout.rank; ++d) {
        if (scale_layout.dimensions[d] < 0 ||
            !SafeMultiply(scale_elements, scale_layout.dimensions[d],
                          scale_elements)) {
          return kLiteRtStatusErrorInvalidArgument;
        }
      }
      size_t required_scales = 0;
      if (!SafeMultiply(static_cast<size_t>(params_shape[0]),
                        static_cast<size_t>(params_shape[1] / bw.block_size),
                        required_scales) ||
          scale_elements < required_scales) {
        return kLiteRtStatusErrorInvalidArgument;
      }
    }
  }

  output_shapes[0] = BuildAxis0LookupOutputShape(ids_shape, params_shape);
  return kLiteRtStatusOk;
}

inline LiteRtStatus InferHashtableLookup(const LiteRtOpT& op,
                                         absl::Span<const Dims> input_shapes,
                                         std::vector<Dims>& output_shapes) {
  // HashtableLookup looks up keys in a sorted 1D key tensor and copies rows
  // from value along axis 0.
  // Inputs: lookup (1D int32), key (1D int32), value (rank >= 1).
  // Outputs: output ([lookup[0], value[1:]...]), hits ([lookup[0]] uint8).
  constexpr size_t kHashtableLookupArgs = 3;
  constexpr size_t kHashtableLookupOutputs = 2;
  constexpr size_t kLookupArgIndex = 0;
  constexpr size_t kKeyArgIndex = 1;
  constexpr size_t kValueArgIndex = 2;

  if (input_shapes.size() != kHashtableLookupArgs ||
      output_shapes.size() != kHashtableLookupOutputs) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto& lookup_shape = input_shapes[kLookupArgIndex];
  const auto& key_shape = input_shapes[kKeyArgIndex];
  const auto& value_shape = input_shapes[kValueArgIndex];
  if (lookup_shape.size() != 1 || key_shape.size() != 1 ||
      value_shape.empty()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (key_shape[0] >= 0 && value_shape[0] >= 0 &&
      key_shape[0] != value_shape[0]) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!op.Inputs().empty()) {
    if (op.Inputs().size() != kHashtableLookupArgs ||
        !HasRankedElementType(op.Inputs()[kLookupArgIndex],
                              kLiteRtElementTypeInt32) ||
        !HasRankedElementType(op.Inputs()[kKeyArgIndex],
                              kLiteRtElementTypeInt32) ||
        op.Inputs()[kValueArgIndex] == nullptr ||
        op.Inputs()[kValueArgIndex]->Type().first != kLiteRtRankedTensorType) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const LiteRtElementType value_type =
        op.Inputs()[kValueArgIndex]
            ->Type()
            .second.ranked_tensor_type.element_type;
    if (value_type == kLiteRtElementTypeTfString && value_shape.size() != 1) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (!op.Outputs().empty()) {
      if (op.Outputs().size() != kHashtableLookupOutputs ||
          !HasRankedElementType(op.Outputs()[0], value_type) ||
          !HasRankedElementType(op.Outputs()[1], kLiteRtElementTypeUInt8)) {
        return kLiteRtStatusErrorInvalidArgument;
      }
    }
  }

  output_shapes[0] = BuildAxis0LookupOutputShape(lookup_shape, value_shape);
  output_shapes[1] = lookup_shape;
  return kLiteRtStatusOk;
}

template <typename T, typename IndexT = int32_t>
inline void ReferenceGather(const T* input_data, const int32_t* input_dims,
                            int input_rank, const IndexT* indices_data,
                            const int32_t* indices_dims, int indices_rank,
                            int axis, int batch_dims, T* output_data) {
  if (axis < 0) axis += input_rank;
  if (batch_dims < 0) batch_dims += indices_rank;

  int64_t batch_size = 1;
  for (int i = 0; i < batch_dims; ++i) batch_size *= input_dims[i];
  int64_t outer_size = 1;
  for (int i = batch_dims; i < axis; ++i) outer_size *= input_dims[i];
  int64_t inner_size = 1;
  for (int i = axis + 1; i < input_rank; ++i) inner_size *= input_dims[i];
  int64_t num_indices = 1;
  for (int i = batch_dims; i < indices_rank; ++i) {
    num_indices *= indices_dims[i];
  }

  int64_t axis_size = input_dims[axis];
  for (int64_t b = 0; b < batch_size; ++b) {
    for (int64_t o = 0; o < outer_size; ++o) {
      for (int64_t i = 0; i < num_indices; ++i) {
        int64_t idx = indices_data[b * num_indices + i];
        if (idx >= 0 && idx < axis_size) {
          const T* src = input_data +
                         ((b * outer_size + o) * axis_size + idx) * inner_size;
          std::memcpy(output_data, src, inner_size * sizeof(T));
        } else {
          std::memset(output_data, 0, inner_size * sizeof(T));
        }
        output_data += inner_size;
      }
    }
  }
}

// Gathers slices from `params_data` indexed by `indices_data` where
// `index_depth = indices_dims[indices_rank - 1]` must lie in
// `[1, params_rank]`. Out-of-bounds index coordinates zero-fill (`T{}`) the
// corresponding output slice. Valid empty outputs return `kLiteRtStatusOk`
// without dereferencing data pointers; invalid ranks, dimensions, overflow, or
// null pointers on non-empty tensors return `kLiteRtStatusErrorInvalidArgument`
// without modifying `output_data`.
template <typename T, typename IndexT = int32_t>
inline LiteRtStatus ReferenceGatherNd(const T* absl_nullable params_data,
                                      const int32_t* absl_nonnull params_dims,
                                      int params_rank,
                                      const IndexT* absl_nullable indices_data,
                                      const int32_t* absl_nonnull indices_dims,
                                      int indices_rank,
                                      T* absl_nullable output_data) {
  static_assert(std::is_integral_v<IndexT> && !std::is_same_v<IndexT, bool>,
                "ReferenceGatherNd requires a non-bool integer IndexT.");
  if (indices_rank <= 0 || params_rank <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int index_depth = indices_dims[indices_rank - 1];
  if (index_depth <= 0 || index_depth > params_rank) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const absl::Span<const int32_t> params_span =
      absl::MakeConstSpan(params_dims, params_rank);
  const absl::Span<const int32_t> indices_span =
      absl::MakeConstSpan(indices_dims, indices_rank);
  Expected<ContiguousLayout> params_layout =
      PrepareContiguousLayout(params_span, sizeof(T));
  if (!params_layout) {
    return params_layout.Error().Status();
  }
  Expected<ContiguousLayout> indices_layout =
      PrepareContiguousLayout(indices_span, sizeof(IndexT));
  if (!indices_layout) {
    return indices_layout.Error().Status();
  }
  absl::InlinedVector<int32_t, kExpectedMaxTensorRank> out_dims;
  out_dims.reserve(static_cast<size_t>(indices_rank - 1) +
                   static_cast<size_t>(params_rank - index_depth));
  out_dims.insert(out_dims.end(), indices_span.begin(),
                  indices_span.begin() + (indices_rank - 1));
  out_dims.insert(out_dims.end(), params_span.begin() + index_depth,
                  params_span.end());
  Expected<ContiguousLayout> out_layout =
      PrepareContiguousLayout(out_dims, sizeof(T));
  if (!out_layout) {
    return out_layout.Error().Status();
  }
  if (out_layout->IsEmpty()) {
    return kLiteRtStatusOk;
  }
  if ((!params_layout->IsEmpty() && params_data == nullptr) ||
      indices_data == nullptr || output_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  Expected<size_t> num_slices =
      GetNumElements(indices_span.subspan(0, indices_rank - 1));
  Expected<size_t> slice_size =
      GetNumElements(params_span.subspan(index_depth));
  if (!num_slices || !slice_size) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (size_t s = 0; s < *num_slices; ++s) {
    const IndexT* idx_ptr = indices_data + s * index_depth;
    bool in_bounds = true;
    size_t offset = 0;
    for (int d = 0; d < index_depth; ++d) {
      const IndexT coord = idx_ptr[d];
      if constexpr (std::is_signed_v<IndexT>) {
        if (coord < 0) {
          in_bounds = false;
          break;
        }
      }
      if (static_cast<uint64_t>(coord) >=
          static_cast<uint64_t>(params_dims[d])) {
        in_bounds = false;
        break;
      }
      offset += static_cast<size_t>(coord) * params_layout->strides[d];
    }
    if (in_bounds) {
      std::copy_n(params_data + offset, *slice_size,
                  output_data + s * *slice_size);
    } else {
      std::fill_n(output_data + s * *slice_size, *slice_size, T{});
    }
  }
  return kLiteRtStatusOk;
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_GATHER_H_
