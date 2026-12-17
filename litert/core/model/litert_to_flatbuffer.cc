// Copyright 2024 Google LLC.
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

#include "litert/core/model/litert_to_flatbuffer.h"

#include <cstdint>
#include <memory>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/model/model.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {

namespace {

Expected<TflElementType> MapElementType(LiteRtElementType litert_element_type) {
  switch (litert_element_type) {
    case kLiteRtElementTypeBool:
      return tflite::TensorType_BOOL;
    case kLiteRtElementTypeInt4:
      return tflite::TensorType_INT4;
    case kLiteRtElementTypeInt8:
      return tflite::TensorType_INT8;
    case kLiteRtElementTypeInt16:
      return tflite::TensorType_INT16;
    case kLiteRtElementTypeInt32:
      return tflite::TensorType_INT32;
    case kLiteRtElementTypeInt64:
      return tflite::TensorType_INT64;
    case kLiteRtElementTypeUInt8:
      return tflite::TensorType_UINT8;
    case kLiteRtElementTypeUInt4:
      return tflite::TensorType_UINT4;
    case kLiteRtElementTypeUInt16:
      return tflite::TensorType_UINT16;
    case kLiteRtElementTypeUInt32:
      return tflite::TensorType_UINT32;
    case kLiteRtElementTypeUInt64:
      return tflite::TensorType_UINT64;
    case kLiteRtElementTypeFloat16:
      return tflite::TensorType_FLOAT16;
    case kLiteRtElementTypeFloat8E4M3FN:
      return tflite::TensorType_FLOAT8_E4M3FN;
    case kLiteRtElementTypeFloat8E5M2:
      return tflite::TensorType_FLOAT8_E5M2;
    case kLiteRtElementTypeBFloat16:
      return tflite::TensorType_BFLOAT16;
    case kLiteRtElementTypeFloat32:
      return tflite::TensorType_FLOAT32;
    case kLiteRtElementTypeFloat64:
      return tflite::TensorType_FLOAT64;
    case kLiteRtElementTypeComplex64:
      return tflite::TensorType_COMPLEX64;
    case kLiteRtElementTypeComplex128:
      return tflite::TensorType_COMPLEX128;
    case kLiteRtElementTypeTfResource:
      return tflite::TensorType_RESOURCE;
    case kLiteRtElementTypeTfString:
      return tflite::TensorType_STRING;
    case kLiteRtElementTypeTfVariant:
      return tflite::TensorType_VARIANT;
    case kLiteRtElementTypeInt2:
      return tflite::TensorType_INT2;
    default:
      return Error(kLiteRtStatusErrorUnsupported);
  }
}

template <class LiteRtTenzorType>
Expected<TflTensorType> MapTensorTypeDetail(
    const LiteRtTenzorType& litert_tensor_type) {
  return Error(kLiteRtStatusErrorUnsupported);
}

template <>
Expected<TflTensorType> MapTensorTypeDetail<LiteRtRankedTensorType>(
    const LiteRtRankedTensorType& litert_tensor_type) {
  auto tfl_element_type = MapElementType(litert_tensor_type.element_type);
  if (!tfl_element_type) {
    return tfl_element_type.Error();
  }

  auto litert_shape = absl::MakeConstSpan(litert_tensor_type.layout.dimensions,
                                          litert_tensor_type.layout.rank);
  return std::make_pair(*tfl_element_type, TflShapeInfo(litert_shape));
}

template <class LiteRtQuantDetail>
Expected<TflQuantizationPtr> MapQuantizationDetail(
    const LiteRtQuantDetail& litert_quantization) {
  return Error(kLiteRtStatusErrorUnsupported);
}

template <>
Expected<TflQuantizationPtr> MapQuantizationDetail<LiteRtQuantizationPerTensor>(
    const LiteRtQuantizationPerTensor& litert_quantization) {
  auto tfl_quantization = std::make_unique<TflQuantization>();
  tfl_quantization->scale.assign({litert_quantization.scale});
  tfl_quantization->zero_point.assign({litert_quantization.zero_point});
  return tfl_quantization;
}

template <>
Expected<TflQuantizationPtr>
MapQuantizationDetail<LiteRtQuantizationPerChannel>(
    const LiteRtQuantizationPerChannel& litert_quantization) {
  auto tfl_quantization = std::make_unique<TflQuantization>();

  for (int i = 0; i < litert_quantization.num_channels; ++i) {
    tfl_quantization->scale.push_back(litert_quantization.scales[i]);
    tfl_quantization->zero_point.push_back(litert_quantization.zero_points[i]);
  }
  tfl_quantization->quantized_dimension =
      litert_quantization.quantized_dimension;
  return tfl_quantization;
}

Expected<TflQuantizationPtr> MapQuantizationBlockWise(
    const LiteRtQuantizationBlockWise& litert_quantization,
    const absl::flat_hash_map<LiteRtTensor, int32_t>& tensor_map,
    absl::Span<const int32_t> block_shape) {
  auto tfl_quantization = std::make_unique<TflQuantization>();

  auto blockwise_details = std::make_unique<tflite::BlockwiseQuantizationT>();

  auto scales_it = tensor_map.find(litert_quantization.scales);
  if (scales_it == tensor_map.end()) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to find scales tensor in map during serialization");
    return Error(kLiteRtStatusErrorInvalidArgument);
  }
  blockwise_details->scales = scales_it->second;

  if (litert_quantization.zero_points) {
    auto zps_it = tensor_map.find(litert_quantization.zero_points);
    if (zps_it == tensor_map.end()) {
      LITERT_LOG(
          LITERT_ERROR,
          "Failed to find zero points tensor in map during serialization");
      return Error(kLiteRtStatusErrorInvalidArgument);
    }
    blockwise_details->zero_points = zps_it->second;
  } else {
    blockwise_details->zero_points = -1;
  }

  blockwise_details->block_size = litert_quantization.block_size;

  // The block shape generalizes the block size, and readers ignore the block
  // size once there is a block shape. Write the block shape only while the
  // block size still agrees with it, so that a tensor whose block size changed
  // is not serialized with the block shape it was loaded with.
  if (!block_shape.empty() &&
      BlockSizeFromBlockShape(block_shape) == litert_quantization.block_size) {
    blockwise_details->block_shape.assign(block_shape.begin(),
                                          block_shape.end());
  }

  tfl_quantization->details.type =
      tflite::QuantizationDetails_BlockwiseQuantization;
  tfl_quantization->details.value = blockwise_details.release();

  return tfl_quantization;
}

}  // namespace

Expected<TflTensorType> MapTensorType(const TensorType& litert_tensor_type) {
  switch (litert_tensor_type.first) {
    case kLiteRtRankedTensorType:
      return MapTensorTypeDetail(litert_tensor_type.second.ranked_tensor_type);
    default:
      return Error(kLiteRtStatusErrorUnsupported);
  }
}

Expected<TflQuantizationPtr> MapQuantization(
    const Quantization& litert_quantization,
    const absl::flat_hash_map<LiteRtTensor, int32_t>& tensor_map,
    absl::Span<const int32_t> block_shape) {
  switch (litert_quantization.first) {
    case kLiteRtQuantizationNone:
      return TflQuantizationPtr(nullptr);
    case kLiteRtQuantizationPerTensor:
      return MapQuantizationDetail(litert_quantization.second.per_tensor);
    case kLiteRtQuantizationPerChannel:
      return MapQuantizationDetail(litert_quantization.second.per_channel);
    case kLiteRtQuantizationBlockWise:
      return MapQuantizationBlockWise(litert_quantization.second.block_wise,
                                      tensor_map, block_shape);
    default:
      return Error(kLiteRtStatusErrorUnsupported);
  }
}

}  // namespace litert::internal
