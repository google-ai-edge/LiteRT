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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_SPATIAL_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_SPATIAL_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "SafeInt.hpp"  // from @SafeInt
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/reference_numeric_utils.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"

namespace litert::internal {

inline LiteRtStatus InferDepthToSpace(const LiteRtOpT& op,
                                      absl::Span<const Dims> input_shapes,
                                      std::vector<Dims>& output_shapes) {
  constexpr int kInputArgIndex = 0;
  constexpr int kHeightDimIndex = 1;
  constexpr int kWidthDimIndex = 2;
  constexpr int kDepthDimIndex = 3;
  constexpr int kSpatialRank = 4;

  if (input_shapes.empty() || output_shapes.size() != 1) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  const auto& input_shape = input_shapes[kInputArgIndex];
  if (input_shape.size() != kSpatialRank) {
    return kLiteRtStatusErrorShapeInferenceFailed;  // NHWC
  }
  for (int32_t dim : input_shape) {
    if (dim < -1) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }

  const auto& opts = GetTflOptions(op);
  const auto* d2s_opts = opts.AsDepthToSpaceOptions();
  int32_t block_size = d2s_opts ? d2s_opts->block_size : 0;
  int32_t block_area = 0;
  if (block_size <= 0 || !SafeMultiply(block_size, block_size, block_area)) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }

  Dims out_shape = input_shape;
  int32_t height = input_shape[kHeightDimIndex];
  int32_t width = input_shape[kWidthDimIndex];
  int32_t depth = input_shape[kDepthDimIndex];

  if (depth != -1) {
    if (depth % block_area != 0) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
    out_shape[kDepthDimIndex] = depth / block_area;
  }
  if (height != -1 &&
      !SafeMultiply(height, block_size, out_shape[kHeightDimIndex])) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  if (width != -1 &&
      !SafeMultiply(width, block_size, out_shape[kWidthDimIndex])) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }

  output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

inline LiteRtStatus InferSpaceToDepth(const LiteRtOpT& op,
                                      absl::Span<const Dims> input_shapes,
                                      std::vector<Dims>& output_shapes) {
  constexpr int kInputArgIndex = 0;
  constexpr int kHeightDimIndex = 1;
  constexpr int kWidthDimIndex = 2;
  constexpr int kDepthDimIndex = 3;
  constexpr int kSpatialRank = 4;

  if (input_shapes.empty() || output_shapes.size() != 1) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  const auto& input_shape = input_shapes[kInputArgIndex];
  if (input_shape.size() != kSpatialRank) {
    return kLiteRtStatusErrorShapeInferenceFailed;  // NHWC
  }
  for (int32_t dim : input_shape) {
    if (dim < -1) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }

  const auto& opts = GetTflOptions(op);
  const auto* s2d_opts = opts.AsSpaceToDepthOptions();
  int32_t block_size = s2d_opts ? s2d_opts->block_size : 0;
  int32_t block_area = 0;
  if (block_size <= 0 || !SafeMultiply(block_size, block_size, block_area)) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }

  Dims out_shape = input_shape;
  int32_t height = input_shape[kHeightDimIndex];
  int32_t width = input_shape[kWidthDimIndex];
  int32_t depth = input_shape[kDepthDimIndex];

  if (depth != -1 &&
      !SafeMultiply(depth, block_area, out_shape[kDepthDimIndex])) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  if (height != -1) {
    if (height % block_size != 0) return kLiteRtStatusErrorShapeInferenceFailed;
    out_shape[kHeightDimIndex] = height / block_size;
  }
  if (width != -1) {
    if (width % block_size != 0) return kLiteRtStatusErrorShapeInferenceFailed;
    out_shape[kWidthDimIndex] = width / block_size;
  }

  output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

inline LiteRtStatus InferResizeOp(const LiteRtOpT& op,
                                  absl::Span<const Dims> input_shapes,
                                  std::vector<Dims>& output_shapes) {
  constexpr int kInputArgIndex = 0;
  constexpr int kSizeArgIndex = 1;
  constexpr int kResizeMinArgs = 2;
  constexpr int kSpatialRank = 4;
  constexpr int kResizeSizeTensorSize = 2 * sizeof(int32_t);

  // Inputs: Input, Size.
  if (input_shapes.size() < kResizeMinArgs || output_shapes.size() != 1 ||
      op.Inputs().size() < kResizeMinArgs ||
      op.Inputs()[kSizeArgIndex] == nullptr) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  const auto& input_shape = input_shapes[kInputArgIndex];
  const auto& size_tensor = op.Input(kSizeArgIndex);

  if (input_shape.size() != kSpatialRank)
    return kLiteRtStatusErrorShapeInferenceFailed;  // Expect NHWC

  Dims out_shape = input_shape;

  if (size_tensor.Weights().Buffer().Size() == kResizeSizeTensorSize) {
    auto buf = size_tensor.Weights().Buffer();
    const int32_t* size_data = reinterpret_cast<const int32_t*>(buf.Data());
    if (size_data[0] <= 0 || size_data[1] <= 0) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }

    out_shape[1] = size_data[0];  // New Height
    out_shape[2] = size_data[1];  // New Width
  } else {
    // Dynamic size
    out_shape[1] = -1;
    out_shape[2] = -1;
  }

  output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

inline LiteRtStatus InferResizeBilinear(const LiteRtOpT& op,
                                        absl::Span<const Dims> input_shapes,
                                        std::vector<Dims>& output_shapes) {
  return InferResizeOp(op, input_shapes, output_shapes);
}

inline LiteRtStatus InferResizeNearestNeighbor(
    const LiteRtOpT& op, absl::Span<const Dims> input_shapes,
    std::vector<Dims>& output_shapes) {
  return InferResizeOp(op, input_shapes, output_shapes);
}

inline LiteRtStatus InferSpaceToBatchNd(const ShapeInferenceContext& ctx,
                                        InferenceResult& result) {
  constexpr size_t kInputArgIndex = 0;
  constexpr size_t kBlockShapeArgIndex = 1;
  constexpr size_t kPaddingsArgIndex = 2;

  if (result.output_shapes.empty()) {
    result.output_shapes.resize(1);
  }

  Dims input_shape = ctx.GetInputShape(kInputArgIndex);
  Dims block_shape_shape = ctx.GetInputShape(kBlockShapeArgIndex);
  Dims paddings_shape = ctx.GetInputShape(kPaddingsArgIndex);

  if (input_shape.size() < 3) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  const size_t spatial_dims_num = input_shape.size() - 2;

  if (!block_shape_shape.empty()) {
    if (block_shape_shape.size() != 1 ||
        (block_shape_shape[0] != -1 &&
         block_shape_shape[0] != static_cast<int32_t>(spatial_dims_num))) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }
  if (!paddings_shape.empty()) {
    if (paddings_shape.size() != 2 ||
        (paddings_shape[0] != -1 &&
         paddings_shape[0] != static_cast<int32_t>(spatial_dims_num)) ||
        (paddings_shape[1] != -1 && paddings_shape[1] != 2)) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }

  auto block_shape_buf = ctx.GetInputData(kBlockShapeArgIndex);
  auto paddings_buf = ctx.GetInputData(kPaddingsArgIndex);

  if (!block_shape_buf.empty() &&
      block_shape_buf.size() != spatial_dims_num * sizeof(int32_t) &&
      block_shape_buf.size() != spatial_dims_num * sizeof(int64_t)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!paddings_buf.empty() &&
      paddings_buf.size() != spatial_dims_num * 2 * sizeof(int32_t) &&
      paddings_buf.size() != spatial_dims_num * 2 * sizeof(int64_t)) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (block_shape_buf.empty() || paddings_buf.empty()) {
    Dims out_shape = input_shape;
    out_shape[0] = -1;
    for (size_t i = 0; i < spatial_dims_num; ++i) {
      out_shape[i + 1] = -1;
    }
    result.output_shapes[0] = std::move(out_shape);
    return kLiteRtStatusOk;
  }

  std::vector<int64_t> block_shape_vals(spatial_dims_num);
  if (block_shape_buf.size() == spatial_dims_num * sizeof(int32_t)) {
    const uint8_t* data = block_shape_buf.data();
    for (size_t i = 0; i < spatial_dims_num; ++i) {
      int32_t val;
      std::memcpy(&val, data + i * sizeof(int32_t), sizeof(int32_t));
      block_shape_vals[i] = val;
    }
  } else if (block_shape_buf.size() == spatial_dims_num * sizeof(int64_t)) {
    const uint8_t* data = block_shape_buf.data();
    for (size_t i = 0; i < spatial_dims_num; ++i) {
      int64_t val;
      std::memcpy(&val, data + i * sizeof(int64_t), sizeof(int64_t));
      block_shape_vals[i] = val;
    }
  } else {
    return kLiteRtStatusErrorInvalidArgument;
  }

  std::vector<int64_t> paddings_vals(spatial_dims_num * 2);
  if (paddings_buf.size() == spatial_dims_num * 2 * sizeof(int32_t)) {
    const uint8_t* data = paddings_buf.data();
    for (size_t i = 0; i < spatial_dims_num * 2; ++i) {
      int32_t val;
      std::memcpy(&val, data + i * sizeof(int32_t), sizeof(int32_t));
      paddings_vals[i] = val;
    }
  } else if (paddings_buf.size() == spatial_dims_num * 2 * sizeof(int64_t)) {
    const uint8_t* data = paddings_buf.data();
    for (size_t i = 0; i < spatial_dims_num * 2; ++i) {
      int64_t val;
      std::memcpy(&val, data + i * sizeof(int64_t), sizeof(int64_t));
      paddings_vals[i] = val;
    }
  } else {
    return kLiteRtStatusErrorInvalidArgument;
  }

  Dims out_shape = input_shape;
  for (int32_t dim : input_shape) {
    if (dim < -1) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }
  int64_t output_batch_size = input_shape[0];
  for (size_t dim = 0; dim < spatial_dims_num; ++dim) {
    int64_t bs = block_shape_vals[dim];
    if (bs <= 0) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
    if (output_batch_size != -1 &&
        !SafeMultiply(output_batch_size, bs, output_batch_size)) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
    int64_t pad_before = paddings_vals[dim * 2];
    int64_t pad_after = paddings_vals[dim * 2 + 1];
    if (pad_before < 0 || pad_after < 0) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
    if (input_shape[dim + 1] != -1) {
      int64_t final_dim_size = 0;
      if (!SafeAdd(static_cast<int64_t>(input_shape[dim + 1]), pad_before,
                   final_dim_size) ||
          !SafeAdd(final_dim_size, pad_after, final_dim_size) ||
          final_dim_size % bs != 0) {
        return kLiteRtStatusErrorShapeInferenceFailed;
      }
      int64_t scaled_dim = final_dim_size / bs;
      if (scaled_dim > std::numeric_limits<int32_t>::max()) {
        return kLiteRtStatusErrorShapeInferenceFailed;
      }
      out_shape[dim + 1] = static_cast<int32_t>(scaled_dim);
    } else {
      out_shape[dim + 1] = -1;
    }
  }
  if (output_batch_size != -1 &&
      output_batch_size > std::numeric_limits<int32_t>::max()) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  out_shape[0] =
      (output_batch_size == -1) ? -1 : static_cast<int32_t>(output_batch_size);
  result.output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

inline LiteRtStatus InferBatchToSpaceNd(const ShapeInferenceContext& ctx,
                                        InferenceResult& result) {
  constexpr size_t kInputArgIndex = 0;
  constexpr size_t kBlockShapeArgIndex = 1;
  constexpr size_t kCropsArgIndex = 2;

  if (result.output_shapes.empty()) {
    result.output_shapes.resize(1);
  }

  Dims input_shape = ctx.GetInputShape(kInputArgIndex);
  Dims block_shape_shape = ctx.GetInputShape(kBlockShapeArgIndex);
  Dims crops_shape = ctx.GetInputShape(kCropsArgIndex);

  if (input_shape.size() < 3) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  const size_t spatial_dims_num = input_shape.size() - 2;

  if (!block_shape_shape.empty()) {
    if (block_shape_shape.size() != 1 ||
        (block_shape_shape[0] != -1 &&
         block_shape_shape[0] != static_cast<int32_t>(spatial_dims_num))) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }
  if (!crops_shape.empty()) {
    if (crops_shape.size() != 2 ||
        (crops_shape[0] != -1 &&
         crops_shape[0] != static_cast<int32_t>(spatial_dims_num)) ||
        (crops_shape[1] != -1 && crops_shape[1] != 2)) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }

  auto block_shape_buf = ctx.GetInputData(kBlockShapeArgIndex);
  auto crops_buf = ctx.GetInputData(kCropsArgIndex);

  if (!block_shape_buf.empty() &&
      block_shape_buf.size() != spatial_dims_num * sizeof(int32_t) &&
      block_shape_buf.size() != spatial_dims_num * sizeof(int64_t)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!crops_buf.empty() &&
      crops_buf.size() != spatial_dims_num * 2 * sizeof(int32_t) &&
      crops_buf.size() != spatial_dims_num * 2 * sizeof(int64_t)) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (block_shape_buf.empty() || crops_buf.empty()) {
    Dims out_shape = input_shape;
    out_shape[0] = -1;
    for (size_t i = 0; i < spatial_dims_num; ++i) {
      out_shape[i + 1] = -1;
    }
    result.output_shapes[0] = std::move(out_shape);
    return kLiteRtStatusOk;
  }

  std::vector<int64_t> block_shape_vals(spatial_dims_num);
  if (block_shape_buf.size() == spatial_dims_num * sizeof(int32_t)) {
    const uint8_t* data = block_shape_buf.data();
    for (size_t i = 0; i < spatial_dims_num; ++i) {
      int32_t val;
      std::memcpy(&val, data + i * sizeof(int32_t), sizeof(int32_t));
      block_shape_vals[i] = val;
    }
  } else if (block_shape_buf.size() == spatial_dims_num * sizeof(int64_t)) {
    const uint8_t* data = block_shape_buf.data();
    for (size_t i = 0; i < spatial_dims_num; ++i) {
      int64_t val;
      std::memcpy(&val, data + i * sizeof(int64_t), sizeof(int64_t));
      block_shape_vals[i] = val;
    }
  } else {
    return kLiteRtStatusErrorInvalidArgument;
  }

  std::vector<int64_t> crops_vals(spatial_dims_num * 2);
  if (crops_buf.size() == spatial_dims_num * 2 * sizeof(int32_t)) {
    const uint8_t* data = crops_buf.data();
    for (size_t i = 0; i < spatial_dims_num * 2; ++i) {
      int32_t val;
      std::memcpy(&val, data + i * sizeof(int32_t), sizeof(int32_t));
      crops_vals[i] = val;
    }
  } else if (crops_buf.size() == spatial_dims_num * 2 * sizeof(int64_t)) {
    const uint8_t* data = crops_buf.data();
    for (size_t i = 0; i < spatial_dims_num * 2; ++i) {
      int64_t val;
      std::memcpy(&val, data + i * sizeof(int64_t), sizeof(int64_t));
      crops_vals[i] = val;
    }
  } else {
    return kLiteRtStatusErrorInvalidArgument;
  }

  Dims out_shape = input_shape;
  for (int32_t dim : input_shape) {
    if (dim < -1) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }
  int64_t output_batch_size = input_shape[0];
  for (size_t dim = 0; dim < spatial_dims_num; ++dim) {
    int64_t bs = block_shape_vals[dim];
    if (bs <= 0) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
    if (output_batch_size != -1) {
      if (output_batch_size % bs != 0) {
        return kLiteRtStatusErrorShapeInferenceFailed;
      }
      output_batch_size /= bs;
    }
    int64_t crop_before = crops_vals[dim * 2];
    int64_t crop_after = crops_vals[dim * 2 + 1];
    if (crop_before < 0 || crop_after < 0) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
    if (input_shape[dim + 1] != -1) {
      int64_t final_dim_size = 0;
      if (!SafeMultiply(static_cast<int64_t>(input_shape[dim + 1]), bs,
                        final_dim_size) ||
          !SafeSubtract(final_dim_size, crop_before, final_dim_size) ||
          !SafeSubtract(final_dim_size, crop_after, final_dim_size) ||
          final_dim_size < 0 ||
          final_dim_size > std::numeric_limits<int32_t>::max()) {
        return kLiteRtStatusErrorShapeInferenceFailed;
      }
      out_shape[dim + 1] = static_cast<int32_t>(final_dim_size);
    } else {
      out_shape[dim + 1] = -1;
    }
  }
  if (output_batch_size != -1 &&
      output_batch_size > std::numeric_limits<int32_t>::max()) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  out_shape[0] =
      (output_batch_size == -1) ? -1 : static_cast<int32_t>(output_batch_size);
  result.output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

namespace detail {

struct InterpCoord {
  float scaled;
  int32_t lo;
  int32_t hi;
};

inline InterpCoord ComputeBilinearCoord(int idx, float scale, bool half_pixel,
                                        int in_size) {
  const float scaled =
      half_pixel ? ((idx + 0.5f) * scale - 0.5f) : (idx * scale);
  const int64_t max_idx = static_cast<int64_t>(in_size - 1);
  const int32_t lo = static_cast<int32_t>(std::clamp(
      static_cast<int64_t>(std::floor(scaled)), int64_t{0}, max_idx));
  const int32_t hi = static_cast<int32_t>(
      std::clamp(static_cast<int64_t>(std::ceil(scaled)), int64_t{0}, max_idx));
  return InterpCoord{scaled, lo, hi};
}

}  // namespace detail

// Resizes an NHWC tensor `[batch, in_h, in_w, channels]` to
// `[batch, out_h, out_w, channels]` using bilinear interpolation. Supports
// built-in/custom floating-point (`kIsFloatingPoint<T>`) and `<= 32-bit`
// integer types (half-away-from-zero rounding matching TFLite). Requires all
// dimensions to be strictly positive, non-null buffers, and rejects
// `align_corners && half_pixel_centers` with
// `kLiteRtStatusErrorInvalidArgument`.
template <typename T>
inline LiteRtStatus ReferenceResizeBilinear(const T* absl_nonnull input_data,
                                            int batch, int in_h, int in_w,
                                            int channels, int out_h, int out_w,
                                            bool align_corners,
                                            bool half_pixel_centers,
                                            T* absl_nonnull output_data) {
  if (batch <= 0 || in_h <= 0 || in_w <= 0 || channels <= 0 || out_h <= 0 ||
      out_w <= 0 || (align_corners && half_pixel_centers)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const std::array<int32_t, 4> in_dims = {batch, in_h, in_w, channels};
  const std::array<int32_t, 4> out_dims = {batch, out_h, out_w, channels};
  if (!PrepareContiguousLayout(in_dims, sizeof(T)) ||
      !PrepareContiguousLayout(out_dims, sizeof(T))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  float height_scale = static_cast<float>(in_h) / out_h;
  float width_scale = static_cast<float>(in_w) / out_w;
  if (align_corners && out_h > 1) {
    height_scale = static_cast<float>(in_h - 1) / (out_h - 1);
  }
  if (align_corners && out_w > 1) {
    width_scale = static_cast<float>(in_w - 1) / (out_w - 1);
  }
  auto to_double = [](const T& value) -> double {
    if constexpr (kIsFloatingPoint<T> && !std::is_floating_point_v<T>) {
      return static_cast<double>(static_cast<float>(value));
    } else {
      return static_cast<double>(value);
    }
  };
  for (int b = 0; b < batch; ++b) {
    for (int y = 0; y < out_h; ++y) {
      const detail::InterpCoord y_coord = detail::ComputeBilinearCoord(
          y, height_scale, half_pixel_centers, in_h);
      const double wy1 = std::clamp(
          static_cast<double>(y_coord.scaled) - static_cast<double>(y_coord.lo),
          0.0, 1.0);
      const double wy0 = 1.0 - wy1;
      for (int x = 0; x < out_w; ++x) {
        const detail::InterpCoord x_coord = detail::ComputeBilinearCoord(
            x, width_scale, half_pixel_centers, in_w);
        const double wx1 = std::clamp(static_cast<double>(x_coord.scaled) -
                                          static_cast<double>(x_coord.lo),
                                      0.0, 1.0);
        const double wx0 = 1.0 - wx1;
        for (int c = 0; c < channels; ++c) {
          const double v00 = to_double(
              input_data[((static_cast<size_t>(b) * in_h + y_coord.lo) * in_w +
                          x_coord.lo) *
                             channels +
                         c]);
          const double v10 = to_double(
              input_data[((static_cast<size_t>(b) * in_h + y_coord.hi) * in_w +
                          x_coord.lo) *
                             channels +
                         c]);
          const double v01 = to_double(
              input_data[((static_cast<size_t>(b) * in_h + y_coord.lo) * in_w +
                          x_coord.hi) *
                             channels +
                         c]);
          const double v11 = to_double(
              input_data[((static_cast<size_t>(b) * in_h + y_coord.hi) * in_w +
                          x_coord.hi) *
                             channels +
                         c]);
          const double val = v00 * wy0 * wx0 + v10 * wy1 * wx0 +
                             v01 * wy0 * wx1 + v11 * wy1 * wx1;
          const size_t out_idx =
              ((static_cast<size_t>(b) * out_h + y) * out_w + x) * channels + c;
          if constexpr (kIsFloatingPoint<T>) {
            if constexpr (std::is_floating_point_v<T>) {
              output_data[out_idx] = static_cast<T>(val);
            } else {
              output_data[out_idx] = static_cast<T>(static_cast<float>(val));
            }
          } else {
            static_assert(kIsSupportedQuantizedInt<T>,
                          "ReferenceResizeBilinear supports floating-point and "
                          "<=32-bit integer types.");
            // Match TFLite's ResizeBilinearInteger half-away-from-zero rounding
            // (`tflite/kernels/internal/reference/resize_bilinear.h`), clamping
            // in `double` before integer conversion.
            const double clamped = std::clamp(
                val, static_cast<double>(std::numeric_limits<T>::min()),
                static_cast<double>(std::numeric_limits<T>::max()));
            output_data[out_idx] = static_cast<T>(std::round(clamped));
          }
        }
      }
    }
  }
  return kLiteRtStatusOk;
}

// Resizes an NHWC tensor `[batch, in_h, in_w, channels]` to
// `[batch, out_h, out_w, channels]` using nearest-neighbor sampling. Requires
// all dimensions to be strictly positive and non-null buffers; returns
// `kLiteRtStatusErrorInvalidArgument` on invalid arguments or layout overflow.
template <typename T>
inline LiteRtStatus ReferenceResizeNearestNeighbor(
    const T* absl_nonnull input_data, int batch, int in_h, int in_w,
    int channels, int out_h, int out_w, bool align_corners,
    bool half_pixel_centers, T* absl_nonnull output_data) {
  if (batch <= 0 || in_h <= 0 || in_w <= 0 || channels <= 0 || out_h <= 0 ||
      out_w <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const std::array<int32_t, 4> in_dims = {batch, in_h, in_w, channels};
  const std::array<int32_t, 4> out_dims = {batch, out_h, out_w, channels};
  if (!PrepareContiguousLayout(in_dims, sizeof(T)) ||
      !PrepareContiguousLayout(out_dims, sizeof(T))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto nearest = [](int idx, int in_size, int out_size, bool align,
                    bool half_pixel) -> int32_t {
    const float scale = (align && out_size > 1)
                            ? (in_size - 1) / static_cast<float>(out_size - 1)
                            : in_size / static_cast<float>(out_size);
    const float offset = half_pixel ? 0.5f : 0.0f;
    const int64_t raw =
        align ? static_cast<int64_t>(std::round((idx + offset) * scale))
              : static_cast<int64_t>(std::floor((idx + offset) * scale));
    return static_cast<int32_t>(
        std::clamp(raw, int64_t{0}, static_cast<int64_t>(in_size - 1)));
  };
  for (int b = 0; b < batch; ++b) {
    for (int y = 0; y < out_h; ++y) {
      const int32_t in_y =
          nearest(y, in_h, out_h, align_corners, half_pixel_centers);
      for (int x = 0; x < out_w; ++x) {
        const int32_t in_x =
            nearest(x, in_w, out_w, align_corners, half_pixel_centers);
        std::copy_n(
            input_data +
                ((static_cast<size_t>(b) * in_h + in_y) * in_w + in_x) *
                    channels,
            channels,
            output_data +
                ((static_cast<size_t>(b) * out_h + y) * out_w + x) * channels);
      }
    }
  }
  return kLiteRtStatusOk;
}

// Rearranges spatial blocks of an NHWC tensor `[batch, in_h, in_w, in_c]` into
// depth `[batch, in_h / block_size, in_w / block_size, in_c * block_size^2]`.
// Requires strictly positive dimensions, `in_h` and `in_w` divisible by
// `block_size`, and non-null buffers.
template <typename T>
inline LiteRtStatus ReferenceSpaceToDepth(const T* absl_nonnull input_data,
                                          int batch, int in_h, int in_w,
                                          int in_c, int block_size,
                                          T* absl_nonnull output_data) {
  int32_t block_area = 0;
  if (batch <= 0 || in_h <= 0 || in_w <= 0 || in_c <= 0 || block_size <= 0 ||
      !SafeMultiply(block_size, block_size, block_area) ||
      in_h % block_size != 0 || in_w % block_size != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const std::array<int32_t, 4> in_dims = {batch, in_h, in_w, in_c};
  if (!PrepareContiguousLayout(in_dims, sizeof(T))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t out_h = static_cast<size_t>(in_h / block_size);
  const size_t out_w = static_cast<size_t>(in_w / block_size);
  const size_t out_c =
      static_cast<size_t>(in_c) * static_cast<size_t>(block_area);
  for (int b = 0; b < batch; ++b) {
    for (int ih = 0; ih < in_h; ++ih) {
      const size_t oh = static_cast<size_t>(ih / block_size);
      const size_t by = static_cast<size_t>(ih % block_size);
      for (int iw = 0; iw < in_w; ++iw) {
        const size_t ow = static_cast<size_t>(iw / block_size);
        const size_t bx = static_cast<size_t>(iw % block_size);
        const size_t oc_base = (by * block_size + bx) * in_c;
        std::copy_n(
            input_data +
                ((static_cast<size_t>(b) * in_h + ih) * in_w + iw) * in_c,
            in_c,
            output_data +
                ((static_cast<size_t>(b) * out_h + oh) * out_w + ow) * out_c +
                oc_base);
      }
    }
  }
  return kLiteRtStatusOk;
}

// Rearranges depth slices of an NHWC tensor `[batch, in_h, in_w, in_c]` into
// spatial blocks `[batch, in_h * block_size, in_w * block_size,
// in_c / block_size^2]`. Requires strictly positive dimensions, `in_c`
// divisible by `block_size^2`, and non-null buffers.
template <typename T>
inline LiteRtStatus ReferenceDepthToSpace(const T* absl_nonnull input_data,
                                          int batch, int in_h, int in_w,
                                          int in_c, int block_size,
                                          T* absl_nonnull output_data) {
  int32_t block_area = 0;
  if (batch <= 0 || in_h <= 0 || in_w <= 0 || in_c <= 0 || block_size <= 0 ||
      !SafeMultiply(block_size, block_size, block_area) ||
      in_c % block_area != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const std::array<int32_t, 4> in_dims = {batch, in_h, in_w, in_c};
  if (!PrepareContiguousLayout(in_dims, sizeof(T))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t out_h = static_cast<size_t>(in_h) * block_size;
  const size_t out_w = static_cast<size_t>(in_w) * block_size;
  const size_t out_c = static_cast<size_t>(in_c / block_area);
  for (int b = 0; b < batch; ++b) {
    for (int ih = 0; ih < in_h; ++ih) {
      for (int iw = 0; iw < in_w; ++iw) {
        for (int by = 0; by < block_size; ++by) {
          for (int bx = 0; bx < block_size; ++bx) {
            const size_t oh = static_cast<size_t>(ih) * block_size + by;
            const size_t ow = static_cast<size_t>(iw) * block_size + bx;
            const size_t ic_base =
                (static_cast<size_t>(by) * block_size + bx) * out_c;
            std::copy_n(
                input_data +
                    ((static_cast<size_t>(b) * in_h + ih) * in_w + iw) * in_c +
                    ic_base,
                out_c,
                output_data +
                    ((static_cast<size_t>(b) * out_h + oh) * out_w + ow) *
                        out_c);
          }
        }
      }
    }
  }
  return kLiteRtStatusOk;
}

// Pads the spatial dimensions of an NHWC tensor `[batch, in_h, in_w, channels]`
// with `pad_val` and divides spatial blocks `[block_h, block_w]` into the
// batch dimension. Requires strictly positive dimensions/blocks, non-negative
// paddings divisible by block sizes after padding, and non-null buffers.
template <typename T>
inline LiteRtStatus ReferenceSpaceToBatchNd(const T* absl_nonnull input_data,
                                            int batch, int in_h, int in_w,
                                            int channels, int block_h,
                                            int block_w, int pad_t, int pad_b,
                                            int pad_l, int pad_r, T pad_val,
                                            T* absl_nonnull output_data) {
  int32_t padded_h = 0;
  int32_t padded_w = 0;
  int32_t block_area = 0;
  int32_t out_batch = 0;
  if (batch <= 0 || in_h <= 0 || in_w <= 0 || channels <= 0 || block_h <= 0 ||
      block_w <= 0 || pad_t < 0 || pad_b < 0 || pad_l < 0 || pad_r < 0 ||
      !SafeAdd(in_h, pad_t, padded_h) || !SafeAdd(padded_h, pad_b, padded_h) ||
      !SafeAdd(in_w, pad_l, padded_w) || !SafeAdd(padded_w, pad_r, padded_w) ||
      padded_h % block_h != 0 || padded_w % block_w != 0 ||
      !SafeMultiply(block_h, block_w, block_area) ||
      !SafeMultiply(batch, block_area, out_batch)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int out_h = padded_h / block_h;
  const int out_w = padded_w / block_w;
  const std::array<int32_t, 4> in_dims = {batch, in_h, in_w, channels};
  const std::array<int32_t, 4> out_dims = {out_batch, out_h, out_w, channels};
  if (!PrepareContiguousLayout(in_dims, sizeof(T)) ||
      !PrepareContiguousLayout(out_dims, sizeof(T))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (int ob = 0; ob < out_batch; ++ob) {
    const int in_b = ob % batch;
    const int shift_w = (ob / batch) % block_w;
    const int shift_h = (ob / batch) / block_w;
    for (int oy = 0; oy < out_h; ++oy) {
      const int ih = oy * block_h + shift_h - pad_t;
      for (int ox = 0; ox < out_w; ++ox) {
        const int iw = ox * block_w + shift_w - pad_l;
        T* out =
            output_data +
            ((static_cast<size_t>(ob) * out_h + oy) * out_w + ox) * channels;
        if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
          std::fill_n(out, channels, pad_val);
        } else {
          const T* in =
              input_data +
              ((static_cast<size_t>(in_b) * in_h + ih) * in_w + iw) * channels;
          std::copy_n(in, channels, out);
        }
      }
    }
  }
  return kLiteRtStatusOk;
}

// Inverse of `ReferenceSpaceToBatchNd`: reshapes the batch dimension back into
// spatial blocks `[block_h, block_w]` and crops `[crop_t, crop_b, crop_l,
// crop_r]`. Requires strictly positive dimensions/blocks, `batch` divisible by
// `block_h * block_w`, non-negative crops strictly smaller than scaled spatial
// extents, and non-null buffers.
template <typename T>
inline LiteRtStatus ReferenceBatchToSpaceNd(const T* absl_nonnull input_data,
                                            int batch, int in_h, int in_w,
                                            int channels, int block_h,
                                            int block_w, int crop_t, int crop_b,
                                            int crop_l, int crop_r,
                                            T* absl_nonnull output_data) {
  int32_t block_area = 0;
  int32_t scaled_h = 0;
  int32_t scaled_w = 0;
  int32_t total_crop_h = 0;
  int32_t total_crop_w = 0;
  if (batch <= 0 || in_h <= 0 || in_w <= 0 || channels <= 0 || block_h <= 0 ||
      block_w <= 0 || crop_t < 0 || crop_b < 0 || crop_l < 0 || crop_r < 0 ||
      !SafeMultiply(block_h, block_w, block_area) || batch % block_area != 0 ||
      !SafeMultiply(in_h, block_h, scaled_h) ||
      !SafeMultiply(in_w, block_w, scaled_w) ||
      !SafeAdd(crop_t, crop_b, total_crop_h) ||
      !SafeAdd(crop_l, crop_r, total_crop_w) || total_crop_h >= scaled_h ||
      total_crop_w >= scaled_w) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int out_batch = batch / block_area;
  const int out_h = scaled_h - total_crop_h;
  const int out_w = scaled_w - total_crop_w;
  const std::array<int32_t, 4> in_dims = {batch, in_h, in_w, channels};
  const std::array<int32_t, 4> out_dims = {out_batch, out_h, out_w, channels};
  if (!PrepareContiguousLayout(in_dims, sizeof(T)) ||
      !PrepareContiguousLayout(out_dims, sizeof(T))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (int ib = 0; ib < batch; ++ib) {
    const int out_b = ib % out_batch;
    const int spatial_offset = ib / out_batch;
    const int shift_h = spatial_offset / block_w;
    const int shift_w = spatial_offset % block_w;
    for (int iy = 0; iy < in_h; ++iy) {
      const int oh = iy * block_h + shift_h - crop_t;
      if (oh < 0 || oh >= out_h) continue;
      for (int ix = 0; ix < in_w; ++ix) {
        const int ow = ix * block_w + shift_w - crop_l;
        if (ow < 0 || ow >= out_w) continue;
        std::copy_n(
            input_data +
                ((static_cast<size_t>(ib) * in_h + iy) * in_w + ix) * channels,
            channels,
            output_data +
                ((static_cast<size_t>(out_b) * out_h + oh) * out_w + ow) *
                    channels);
      }
    }
  }
  return kLiteRtStatusOk;
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_SPATIAL_H_
