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
#include "litert/vendors/qualcomm/compiler/qnn_compose_graph.h"

#include <stdbool.h>
#include <stdio.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "QnnCommon.h"  // from @qairt
#include "QnnOpDef.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"
#include "litert/vendors/cc/namespace_heuristics.h"
#include "litert/vendors/qualcomm/common.h"
#include "litert/vendors/qualcomm/compiler/graph_mapper.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/builders/addn_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/arg_min_max_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/broadcast_to_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/cast_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/concatenation_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/conv2d_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/conv3d_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/cumsum_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/custom_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/depthwise_conv2d_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/detection_postprocess_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/dynamic_update_slice_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/elementwise_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/embedding_lookup_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/fully_connected_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/gather_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/gathernd_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/gelu_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/group_norm_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/l2_norm_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/layer_norm_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/leaky_relu_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/local_response_norm_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/log_softmax_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/logistic_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/matmul_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/onehot_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/builders/pack_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/pad_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/pool2d_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/prelu_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/quantize_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/reduce_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/relu6_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/relu_0to1_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/relu_n1to1_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/relu_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/reshape_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/resize_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/reverse_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/rms_norm_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/scatter_nd_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/select_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/slice_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/softmax_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/spatial_transform_nd_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/spatial_transform_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/split_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/splitv_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/squeeze_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/strided_slice_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/tanh_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/tile_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/topk_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/transpose_conv3d_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/transpose_conv_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/transpose_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/unpack_op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/dump/dump_graph.h"
#include "litert/vendors/qualcomm/core/transformation/graph_to_graph.h"
#include "litert/vendors/qualcomm/core/utils/flexbuffer_helpers.h"
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "litert/vendors/qualcomm/core/utils/miscs.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "litert/vendors/qualcomm/qnn_manager.h"

namespace litert::qnn {
namespace {
static const char* kLiteRtStr = "litert";

std::string SanitizeName(std::string_view name) {
  std::string out;
  out.reserve(name.size());
  bool underscore_added = false;

  // This does the same as python re.sub(r"[^a-zA-Z0-9_]+", "_", name).
  for (char c : name) {
    if (absl::ascii_isalnum(c) || c == '_') {
      out.push_back(c);
      underscore_added = false;
    } else if (!underscore_added) {
      out.push_back('_');
      underscore_added = true;
    }
  }
  return out;
}

void ApplyDetailedOpNames(const litert::compiler::Op& op, int id,
                          std::vector<::qnn::OpWrapper>& op_wrappers) {
  for (auto& op_wrapper : op_wrappers) {
    op_wrapper.AddSuffixToName(
        absl::StrCat("_LiteRt_OpId_", std::to_string(id)));
  }
  if (op.Outputs().empty()) return;
  std::vector<std::string> candidate_names;
  for (const auto& output_tensor : op.Outputs()) {
    for (const auto& name :
         absl::StrSplit(output_tensor.Name(), ';', absl::SkipEmpty())) {
      candidate_names.emplace_back(name);
    }
  }
  auto op_namespace =
      TfliteNodeNamespaceHeuristic(GetTfliteOpName(op.Code()), candidate_names);
  for (auto& op_wrapper : op_wrappers) {
    op_wrapper.AddPrefixToName(absl::StrCat(op_namespace, "/"));
  }
}

template <typename T>
T ReadUnaligned(const std::uint8_t* data, size_t index) {
  T val{};
  std::memcpy(&val, data + index * sizeof(T), sizeof(T));
  return val;
}

}  // namespace

LiteRtStatus ConvertPaddingType(const uint32_t litert_padding,
                                ::qnn::PaddingType& qnn_padding) {
  switch (litert_padding) {
    case 0: {
      qnn_padding = ::qnn::PaddingType::Same;
      break;
    }
    case 1: {
      qnn_padding = ::qnn::PaddingType::Valid;
      break;
    }
    default: {
      return kLiteRtStatusErrorUnsupported;
    }
  }
  return kLiteRtStatusOk;
}

LiteRtStatus ConvertDataType(const litert::ElementType litert_type,
                             const bool is_quantized,
                             Qnn_DataType_t& qnn_type) {
  qnn_type = QNN_DATATYPE_UNDEFINED;
  switch (litert_type) {
    case litert::ElementType::Bool:
      qnn_type = QNN_DATATYPE_BOOL_8;
      break;
    case litert::ElementType::Int4:
    case litert::ElementType::Int2:
      if (!is_quantized) {
        LITERT_LOG(LITERT_ERROR,
                   "QNN only supports quantized Int4/Int2 tensors.");
        return kLiteRtStatusErrorInvalidArgument;
      }
      // Use QNN_DATATYPE_SFIXED_POINT_8 here since QNN uses this to store 4-bit
      // or 2-bit quantization data
      qnn_type = QNN_DATATYPE_SFIXED_POINT_8;
      break;
    case litert::ElementType::Int8:
      qnn_type =
          is_quantized ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_INT_8;
      break;
    case litert::ElementType::Int16:
      qnn_type =
          is_quantized ? QNN_DATATYPE_SFIXED_POINT_16 : QNN_DATATYPE_INT_16;
      break;
    case litert::ElementType::Int32:
      qnn_type =
          is_quantized ? QNN_DATATYPE_SFIXED_POINT_32 : QNN_DATATYPE_INT_32;
      break;
    case litert::ElementType::Int64:
      qnn_type = QNN_DATATYPE_INT_64;
      break;
    case litert::ElementType::UInt8:
      qnn_type =
          is_quantized ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_UINT_8;
      break;
    case litert::ElementType::UInt16:
      qnn_type =
          is_quantized ? QNN_DATATYPE_UFIXED_POINT_16 : QNN_DATATYPE_UINT_16;
      break;
    case litert::ElementType::UInt32:
      qnn_type =
          is_quantized ? QNN_DATATYPE_UFIXED_POINT_32 : QNN_DATATYPE_UINT_32;
      break;
    case litert::ElementType::UInt64:
      qnn_type = QNN_DATATYPE_UINT_64;
      break;
    case litert::ElementType::Float16:
      qnn_type = QNN_DATATYPE_FLOAT_16;
      break;
    case litert::ElementType::Float32:
      qnn_type = QNN_DATATYPE_FLOAT_32;
      break;
    case litert::ElementType::Float64:
      qnn_type = QNN_DATATYPE_FLOAT_64;
      break;
    default:
      LITERT_LOG(LITERT_ERROR, "QNN Unsupported data type, litert type: %d",
                 litert_type);
      return kLiteRtStatusErrorUnsupported;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus ConvertTensor(const litert::compiler::Tensor& litert_tensor,
                           ::qnn::TensorPool& tensor_pool,
                           ::qnn::TensorWrapper*& tensor_wrapper,
                           const absl::flat_hash_set<std::int32_t>& ids_to_dump,
                           bool is_tensor_output) {
  tensor_wrapper = nullptr;

  if (litert_tensor.TypeId() != kLiteRtRankedTensorType) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const auto ranked_tensor_type = litert_tensor.RankedTensorType();
  if (!ranked_tensor_type) {
    LITERT_LOG(LITERT_ERROR, "%s", ranked_tensor_type.Error().Message().data());
    return ranked_tensor_type.Error().Status();
  }

  Qnn_DataType_t qnn_data_type;
  LITERT_RETURN_IF_ERROR(ConvertDataType(ranked_tensor_type->ElementType(),
                                         litert_tensor.HasQuantization(),
                                         qnn_data_type));

  std::vector<std::uint32_t> dimensions;
  const auto litert_layout = ranked_tensor_type->Layout();
  if (litert_layout.Rank() == 0) {
    dimensions.resize(1, 1);
  } else {
    dimensions.resize(litert_layout.Rank());
    for (size_t i = 0; i < dimensions.size(); ++i) {
      // TODO(jiunkaiy): Integrate QNN dynamic dimension.
      // If any dimension sizes are unknown, they are indicated with -1.
      const auto dim = litert_layout.Dimensions()[i];
      if (dim == -1) {
        dimensions[i] = 1;
      } else if (dim < 0 || dim > std::numeric_limits<std::uint32_t>::max()) {
        LITERT_LOG(LITERT_ERROR, "Invalid tensor dimension at axis %zu.", i);
        return kLiteRtStatusErrorInvalidArgument;
      } else {
        dimensions[i] = static_cast<std::uint32_t>(dim);
      }
    }
  }

  size_t num_elements = 1;
  for (const std::uint32_t dim : dimensions) {
    if (dim == 0) {
      num_elements = 0;
      break;
    }
    if (dim > std::numeric_limits<std::uint32_t>::max() / num_elements) {
      LITERT_LOG(LITERT_ERROR, "Tensor element count overflows uint32_t.");
      return kLiteRtStatusErrorInvalidArgument;
    }
    num_elements *= dim;
  }
  size_t min_bytes = 0;
  switch (ranked_tensor_type->ElementType()) {
    case litert::ElementType::Int2:
      min_bytes = num_elements / 4 + (num_elements % 4 != 0 ? 1 : 0);
      if (min_bytes > std::numeric_limits<std::uint32_t>::max() / 4) {
        LITERT_LOG(LITERT_ERROR,
                   "Unpacked Int2 tensor exceeds uint32_t byte limit.");
        return kLiteRtStatusErrorInvalidArgument;
      }
      break;
    case litert::ElementType::Int4:
      min_bytes = num_elements / 2 + (num_elements % 2 != 0 ? 1 : 0);
      if (min_bytes > std::numeric_limits<std::uint32_t>::max() / 2) {
        LITERT_LOG(LITERT_ERROR,
                   "Unpacked Int4 tensor exceeds uint32_t byte limit.");
        return kLiteRtStatusErrorInvalidArgument;
      }
      break;
    default: {
      const auto elem_bytes =
          litert::GetByteWidth(ranked_tensor_type->ElementType());
      if (!elem_bytes.has_value()) {
        LITERT_LOG(LITERT_ERROR, "Unsupported tensor element byte width.");
        return kLiteRtStatusErrorUnsupported;
      }
      const size_t stride = elem_bytes->NumBytes(1);
      if (stride > 0 &&
          num_elements > std::numeric_limits<std::uint32_t>::max() / stride) {
        LITERT_LOG(LITERT_ERROR, "Tensor byte size exceeds uint32_t limit.");
        return kLiteRtStatusErrorInvalidArgument;
      }
      min_bytes = num_elements * stride;
      break;
    }
  }

  ::qnn::QuantizeParamsWrapperVariant quantize_params;
  switch (litert_tensor.QTypeId()) {
    case kLiteRtQuantizationPerTensor: {
      const auto per_tensor_quant = litert_tensor.PerTensorQuantization();
      if (ranked_tensor_type->ElementType() == litert::ElementType::Int4) {
        quantize_params.emplace<::qnn::BwScaleOffsetQuantizeParamsWrapper>(
            ::qnn::kQuantBitWidth4, per_tensor_quant.scale,
            per_tensor_quant.zero_point);
      } else if (ranked_tensor_type->ElementType() ==
                 litert::ElementType::Int2) {
        quantize_params.emplace<::qnn::BwScaleOffsetQuantizeParamsWrapper>(
            ::qnn::kQuantBitWidth2, per_tensor_quant.scale,
            per_tensor_quant.zero_point);
      } else {
        quantize_params.emplace<::qnn::ScaleOffsetQuantizeParamsWrapper>(
            per_tensor_quant.scale, per_tensor_quant.zero_point);
      }
      break;
    }
    case kLiteRtQuantizationPerChannel: {
      const auto per_channel_quant = litert_tensor.PerChannelQuantization();
      // convert zero points from std::int64_t to std::int32_t
      std::vector<std::int32_t> zero_points(per_channel_quant.num_channels);
      for (size_t i = 0; i < zero_points.size(); ++i) {
        zero_points[i] = per_channel_quant.zero_points[i];
      }
      if (ranked_tensor_type->ElementType() == litert::ElementType::Int4) {
        quantize_params.emplace<::qnn::BwAxisScaleOffsetQuantizeParamsWrapper>(
            ::qnn::kQuantBitWidth4, per_channel_quant.quantized_dimension,
            absl::Span<const float>{
                per_channel_quant.scales,
                static_cast<size_t>(per_channel_quant.num_channels)},
            absl::Span<const std::int32_t>{zero_points.data(),
                                           zero_points.size()});
      } else if (ranked_tensor_type->ElementType() ==
                 litert::ElementType::Int2) {
        quantize_params.emplace<::qnn::BwAxisScaleOffsetQuantizeParamsWrapper>(
            ::qnn::kQuantBitWidth2, per_channel_quant.quantized_dimension,
            absl::Span<const float>{
                per_channel_quant.scales,
                static_cast<size_t>(per_channel_quant.num_channels)},
            absl::Span<const std::int32_t>{zero_points.data(),
                                           zero_points.size()});
      } else {
        quantize_params.emplace<::qnn::AxisScaleOffsetQuantizeParamsWrapper>(
            per_channel_quant.quantized_dimension,
            absl::Span<const float>{
                per_channel_quant.scales,
                static_cast<size_t>(per_channel_quant.num_channels)},
            absl::Span<const std::int32_t>{zero_points.data(),
                                           zero_points.size()});
      }
      break;
    }
    case kLiteRtQuantizationBlockWise: {
      const auto block_wise_quant = litert_tensor.BlockWiseQuantization();
      if (block_wise_quant.scales == nullptr ||
          block_wise_quant.block_size <= 0) {
        LITERT_LOG(LITERT_ERROR,
                   "Invalid block-wise quantization: missing scales or "
                   "non-positive block_size.");
        return kLiteRtStatusErrorInvalidArgument;
      }

      std::uint32_t bitwidth = 0;
      switch (ranked_tensor_type->ElementType()) {
        case litert::ElementType::Int2:
          bitwidth = ::qnn::kQuantBitWidth2;
          break;
        case litert::ElementType::Int4:
          bitwidth = ::qnn::kQuantBitWidth4;
          break;
        case litert::ElementType::Int8:
          bitwidth = 8;
          break;
        default:
          LITERT_LOG(LITERT_ERROR,
                     "Unsupported element type for block-wise quantization.");
          return kLiteRtStatusErrorInvalidArgument;
      }

      const litert::compiler::Tensor scales_tensor(litert_tensor.ctx(),
                                                   block_wise_quant.scales);
      const auto scales_type = scales_tensor.RankedTensorType();
      if (!scales_type || !scales_tensor.HasWeights()) {
        LITERT_LOG(LITERT_ERROR,
                   "Block-wise quantization scales tensor must be a static "
                   "ranked tensor.");
        return kLiteRtStatusErrorInvalidArgument;
      }
      const auto scales_dims = scales_type->Layout().Dimensions();
      if (litert_layout.Rank() == 0 ||
          scales_dims.size() != litert_layout.Rank()) {
        LITERT_LOG(LITERT_ERROR,
                   "Block-wise quantization scales rank (%zu) does not match "
                   "non-scalar tensor rank (%zu).",
                   scales_dims.size(), litert_layout.Rank());
        return kLiteRtStatusErrorInvalidArgument;
      }

      const std::uint32_t quant_block_size =
          static_cast<std::uint32_t>(block_wise_quant.block_size);
      std::vector<std::uint32_t> block_sizes(dimensions.size(), 1);
      size_t num_blocks = 1;
      for (size_t i = 0; i < dimensions.size(); ++i) {
        const auto dim = litert_layout.Dimensions()[i];
        if (dim <= 0 || dim > std::numeric_limits<std::uint32_t>::max()) {
          LITERT_LOG(LITERT_ERROR,
                     "Invalid block-wise tensor dimension at axis %zu.", i);
          return kLiteRtStatusErrorInvalidArgument;
        }
        const auto s_dim_signed = scales_dims[i];
        if (s_dim_signed <= 0 || s_dim_signed > dim) {
          LITERT_LOG(LITERT_ERROR,
                     "Invalid block-wise scales dimension at axis %zu.", i);
          return kLiteRtStatusErrorInvalidArgument;
        }
        const std::uint32_t u_dim = static_cast<std::uint32_t>(dim);
        const std::uint32_t s_dim = static_cast<std::uint32_t>(s_dim_signed);
        const std::uint32_t block_size =
            (s_dim == u_dim) ? 1u : quant_block_size;
        // Verify QNN's ceil(u_dim / block_size) matches s_dim without overflow.
        if (1u + (u_dim - 1u) / block_size != s_dim) {
          LITERT_LOG(LITERT_ERROR,
                     "Block-wise scales dimension at axis %zu is incompatible "
                     "with block_size (%u).",
                     i, block_size);
          return kLiteRtStatusErrorInvalidArgument;
        }
        block_sizes[i] = block_size;
        if (s_dim > std::numeric_limits<size_t>::max() / num_blocks) {
          LITERT_LOG(LITERT_ERROR,
                     "Block-wise quantization block count overflow.");
          return kLiteRtStatusErrorInvalidArgument;
        }
        num_blocks *= s_dim;
      }

      auto fp16_to_fp32 = [](std::uint16_t h) -> float {
        const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u)
                                   << 16;
        const std::uint32_t exp = (h >> 10) & 0x1Fu;
        const std::uint32_t mant = h & 0x03FFu;
        std::uint32_t f_bits = 0;
        if (exp == 0) {
          if (mant == 0) {
            f_bits = sign;
          } else {
            // Subnormal half-precision value.
            std::uint32_t m = mant;
            std::int32_t e = -14;
            while ((m & 0x0400u) == 0) {
              m <<= 1;
              --e;
            }
            m &= 0x03FFu;
            f_bits =
                sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
          }
        } else if (exp == 31) {
          f_bits = sign | 0x7F800000u | (mant << 13);
        } else {
          f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &f_bits, sizeof(out));
        return out;
      };

      const auto scale_bytes = scales_tensor.Weights().Bytes();
      const auto scale_elem_type = scales_type->ElementType();
      size_t scale_elem_size = 0;
      if (scale_elem_type == litert::ElementType::Float16) {
        scale_elem_size = sizeof(std::uint16_t);
      } else if (scale_elem_type == litert::ElementType::Float32) {
        scale_elem_size = sizeof(float);
      } else {
        LITERT_LOG(LITERT_ERROR,
                   "Unsupported scales element type for block-wise "
                   "quantization.");
        return kLiteRtStatusErrorInvalidArgument;
      }
      if (scale_bytes.size() % scale_elem_size != 0 ||
          scale_bytes.size() / scale_elem_size != num_blocks) {
        LITERT_LOG(LITERT_ERROR,
                   "Unexpected scales byte size for block-wise quantization.");
        return kLiteRtStatusErrorInvalidArgument;
      }

      std::vector<float> scales(num_blocks);
      if (scale_elem_type == litert::ElementType::Float16) {
        for (size_t i = 0; i < num_blocks; ++i) {
          scales[i] =
              fp16_to_fp32(ReadUnaligned<std::uint16_t>(scale_bytes.data(), i));
        }
      } else {
        for (size_t i = 0; i < num_blocks; ++i) {
          scales[i] = ReadUnaligned<float>(scale_bytes.data(), i);
        }
      }

      std::vector<float> zero_points;
      if (block_wise_quant.zero_points != nullptr) {
        const litert::compiler::Tensor zp_tensor(litert_tensor.ctx(),
                                                 block_wise_quant.zero_points);
        const auto zp_type = zp_tensor.RankedTensorType();
        if (!zp_type || !zp_tensor.HasWeights()) {
          LITERT_LOG(LITERT_ERROR,
                     "Block-wise quantization zero_points tensor must be a "
                     "static ranked tensor.");
          return kLiteRtStatusErrorInvalidArgument;
        }
        if (zp_type->Layout().Dimensions() != scales_dims) {
          LITERT_LOG(LITERT_ERROR,
                     "Block-wise quantization zero_points shape does not match "
                     "scales shape.");
          return kLiteRtStatusErrorInvalidArgument;
        }
        const auto zp_bytes = zp_tensor.Weights().Bytes();
        const auto zp_elem_type = zp_type->ElementType();
        size_t zp_elem_size = 0;
        if (zp_elem_type == litert::ElementType::Float16) {
          zp_elem_size = sizeof(std::uint16_t);
        } else if (zp_elem_type == litert::ElementType::Float32) {
          zp_elem_size = sizeof(float);
        } else if (zp_elem_type == litert::ElementType::Int8) {
          zp_elem_size = sizeof(std::int8_t);
        } else if (zp_elem_type == litert::ElementType::Int32) {
          zp_elem_size = sizeof(std::int32_t);
        } else {
          LITERT_LOG(LITERT_ERROR,
                     "Unsupported zero_points element type for block-wise "
                     "quantization.");
          return kLiteRtStatusErrorInvalidArgument;
        }
        if (zp_bytes.size() % zp_elem_size != 0 ||
            zp_bytes.size() / zp_elem_size != num_blocks) {
          LITERT_LOG(LITERT_ERROR,
                     "Unexpected zero_points byte size for block-wise "
                     "quantization.");
          return kLiteRtStatusErrorInvalidArgument;
        }
        zero_points.resize(num_blocks);
        if (zp_elem_type == litert::ElementType::Float16) {
          for (size_t i = 0; i < num_blocks; ++i) {
            zero_points[i] =
                fp16_to_fp32(ReadUnaligned<std::uint16_t>(zp_bytes.data(), i));
          }
        } else if (zp_elem_type == litert::ElementType::Float32) {
          for (size_t i = 0; i < num_blocks; ++i) {
            zero_points[i] = ReadUnaligned<float>(zp_bytes.data(), i);
          }
        } else if (zp_elem_type == litert::ElementType::Int8) {
          for (size_t i = 0; i < num_blocks; ++i) {
            zero_points[i] = static_cast<float>(
                ReadUnaligned<std::int8_t>(zp_bytes.data(), i));
          }
        } else {
          for (size_t i = 0; i < num_blocks; ++i) {
            zero_points[i] = static_cast<float>(
                ReadUnaligned<std::int32_t>(zp_bytes.data(), i));
          }
        }
      }

      quantize_params.emplace<::qnn::BwFloatBlockQuantizeParamsWrapper>(
          bitwidth, block_sizes, scales, zero_points);
      break;
    }
    case kLiteRtQuantizationNone:
    default:
      break;
  }

  if (ranked_tensor_type->ElementType() == litert::ElementType::Int4 ||
      ranked_tensor_type->ElementType() == litert::ElementType::Int2) {
    const bool has_bw_quant =
        std::holds_alternative<::qnn::BwScaleOffsetQuantizeParamsWrapper>(
            quantize_params) ||
        std::holds_alternative<::qnn::BwAxisScaleOffsetQuantizeParamsWrapper>(
            quantize_params) ||
        std::holds_alternative<::qnn::BwFloatBlockQuantizeParamsWrapper>(
            quantize_params);
    if (!has_bw_quant) {
      LITERT_LOG(LITERT_ERROR,
                 "Int4/Int2 tensors require supported bitwidth quantization.");
      return kLiteRtStatusErrorInvalidArgument;
    }
  }

  uint32_t tensor_index = litert_tensor.TensorIndex();
  auto litert_suffix =
      "_" + std::string(kLiteRtStr) + "_" + std::to_string(tensor_index);
  if (litert_tensor.IsSubgraphInput()) {
    auto& res = tensor_pool.CreateInputTensorWithName(
        SanitizeName(litert_tensor.Name()), qnn_data_type, quantize_params,
        dimensions);
    tensor_wrapper = &res;
  } else if (is_tensor_output) {
    // Only tensors explicitly declared as subgraph outputs should be created
    // as QNN Graph Outputs. Do NOT use `litert_tensor.Uses().empty()` here:
    // intermediate or orphaned tensors left behind by transformations or
    // multi-output ops have no uses, but are not model outputs. If marked as
    // QNN outputs, QNN will require client buffers for them at execution time,
    // causing runtime crashes ("clientBuf is null", status 0x1774).
    // TODO: yunandrew - Use "Uses().empty()" once all transformations
    // properly set output tensors.
    auto& res = tensor_pool.CreateOutputTensorWithName(
        SanitizeName(litert_tensor.Name()), qnn_data_type, quantize_params,
        dimensions);
    tensor_wrapper = &res;
  } else if (litert_tensor.IsConstant()) {
    LITERT_RETURN_IF_ERROR(
        litert_tensor.HasWeights(),
        ErrorStatusBuilder(kLiteRtStatusErrorInvalidLegalization))
        << "Empty weights for constant tensor.";
    const auto weight_bytes = litert_tensor.Weights().Bytes();
    if (weight_bytes.size() < min_bytes) {
      LITERT_LOG(LITERT_ERROR,
                 "Constant tensor weight buffer (%zu bytes) is smaller than "
                 "expected (%zu bytes).",
                 weight_bytes.size(), min_bytes);
      return kLiteRtStatusErrorInvalidArgument;
    }
    auto& res = tensor_pool.CreateStaticTensorWithSuffix(
        qnn_data_type, quantize_params, dimensions, litert_suffix,
        static_cast<std::uint32_t>(min_bytes),
        reinterpret_cast<const void*>(weight_bytes.data()), false);
    tensor_wrapper = &res;
  } else {
    auto& res = tensor_pool.CreateNativeTensorWithSuffix(
        qnn_data_type, quantize_params, dimensions, litert_suffix);
    // -1 in ids_to_dump will dump all tensors
    if (ids_to_dump.count(-1) > 0 || ids_to_dump.count(tensor_index) > 0) {
      LITERT_LOG(LITERT_INFO, "LiteRT tensor index: %d is dumped",
                 tensor_index);
      res.MarkDump();
    }
    tensor_wrapper = &res;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus AddCustomOpOptionsAsParams(
    absl::Span<const uint8_t> custom_options, ::qnn::TensorPool& tensor_pool,
    ::qnn::OpWrapper& custom_op) {
  // Custom ops may legitimately omit custom options.
  if (custom_options.empty()) {
    return kLiteRtStatusOk;
  }

  if (!flexbuffers::VerifyBuffer(custom_options.data(),
                                 custom_options.size())) {
    LITERT_LOG(LITERT_ERROR,
               "Custom op custom options are not a valid flexbuffer.");
    return kLiteRtStatusErrorInvalidArgument;
  }

  const auto root =
      flexbuffers::GetRoot(custom_options.data(), custom_options.size());
  if (!root.IsMap()) {
    LITERT_LOG(LITERT_ERROR,
               "Custom op custom options are not a flexbuffer "
               "map.");
    return kLiteRtStatusErrorInvalidArgument;
  }

  const auto map = root.AsMap();
  const auto keys = map.Keys();
  const auto values = map.Values();
  for (size_t i = 0; i < map.size(); ++i) {
    const char* key = keys[i].AsKey();
    const auto& value = values[i];

    if (value.IsUntypedVector() || value.IsTypedVector() ||
        value.IsFixedTypedVector()) {
      const auto dimensions = ::qnn::InferShape(value);
      if (!dimensions.has_value()) {
        LITERT_LOG(LITERT_ERROR,
                   "BuildCustomOp: custom options key '%s' has ragged vector "
                   "dimensions.",
                   key);
        return kLiteRtStatusErrorUnsupported;
      }

      const uint32_t num_elements =
          std::accumulate(dimensions->begin(), dimensions->end(), uint32_t{1},
                          std::multiplies<uint32_t>());

      // Resolve the uniform scalar type once, then fill with the matching T.
      auto fill_vector = [&](auto type_tag, Qnn_DataType_t qnn_dtype) {
        using T = decltype(type_tag);
        std::vector<T> data;
        data.reserve(num_elements);
        ::qnn::FillBuffer<T>(value, data);
        auto& tensor = tensor_pool.CreateStaticTensor(
            qnn_dtype, {}, dimensions.value(),
            static_cast<uint32_t>(num_elements * sizeof(T)), data.data());
        custom_op.AddTensorParam(key, tensor);
      };

      switch (::qnn::GetUniformScalarType(value)) {
        case ::qnn::FlexbufferScalarType::kBool:
          fill_vector(uint8_t{}, QNN_DATATYPE_BOOL_8);
          break;
        case ::qnn::FlexbufferScalarType::kInt:
          fill_vector(int32_t{}, QNN_DATATYPE_INT_32);
          break;
        case ::qnn::FlexbufferScalarType::kUint:
          fill_vector(uint32_t{}, QNN_DATATYPE_UINT_32);
          break;
        case ::qnn::FlexbufferScalarType::kFloat:
          fill_vector(float{}, QNN_DATATYPE_FLOAT_32);
          break;
        default:
          LITERT_LOG(LITERT_ERROR,
                     "BuildCustomOp: unsupported scalar type for vector "
                     "param key '%s'.",
                     key);
          return kLiteRtStatusErrorUnsupported;
      }
    } else if (value.IsBool()) {
      custom_op.AddScalarParam<bool>(key, value.AsBool());
    } else if (value.IsInt()) {
      custom_op.AddScalarParam<std::int32_t>(key, value.AsInt32());
    } else if (value.IsUInt()) {
      custom_op.AddScalarParam<std::uint32_t>(key, value.AsUInt32());
    } else if (value.IsFloat()) {
      custom_op.AddScalarParam<float>(key, value.AsFloat());
    } else {
      LITERT_LOG(LITERT_ERROR,
                 "BuildCustomOp: unsupported scalar type for param key '%s'.",
                 key);
      return kLiteRtStatusErrorUnsupported;
    }
  }
  return kLiteRtStatusOk;
}

namespace {

using OpBuilder = LiteRtStatus (*)(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers, bool use_int64_bias_as_int32,
    ::qnn::SdkVersion sdk_version, ::qnn::BackendType backend_type);

// Wrapper to call the op builder with or without the bias parameter.
template <auto F>
LiteRtStatus Adapt(const litert::compiler::Op& op, ::qnn::TensorPool& tp,
                   std::vector<::qnn::TensorWrapperRef>& in,
                   std::vector<::qnn::TensorWrapperRef>& out,
                   std::vector<::qnn::OpWrapper>& ow, bool bias,
                   ::qnn::SdkVersion sdk_version,
                   ::qnn::BackendType backend_type) {
  if constexpr (std::is_invocable_v<decltype(F), const litert::compiler::Op&,
                                    ::qnn::TensorPool&,
                                    std::vector<::qnn::TensorWrapperRef>&,
                                    std::vector<::qnn::TensorWrapperRef>&,
                                    std::vector<::qnn::OpWrapper>&, bool>) {
    return F(op, tp, in, out, ow, bias);
  } else if constexpr (std::is_invocable_v<
                           decltype(F), const litert::compiler::Op&,
                           ::qnn::TensorPool&,
                           std::vector<::qnn::TensorWrapperRef>&,
                           std::vector<::qnn::TensorWrapperRef>&,
                           std::vector<::qnn::OpWrapper>&, bool,
                           ::qnn::SdkVersion>) {
    return F(op, tp, in, out, ow, bias, sdk_version);
  } else if constexpr (std::is_invocable_v<
                           decltype(F), const litert::compiler::Op&,
                           ::qnn::TensorPool&,
                           std::vector<::qnn::TensorWrapperRef>&,
                           std::vector<::qnn::TensorWrapperRef>&,
                           std::vector<::qnn::OpWrapper>&,
                           ::qnn::BackendType>) {
    return F(op, tp, in, out, ow, backend_type);
  } else {
    return F(op, tp, in, out, ow);
  }
}

#define REGISTER_SIMPLE_OP_BUILDER(OpName, BuildFunc)                       \
  LiteRtStatus OpName(const litert::compiler::Op& litert_op,                \
                      ::qnn::TensorPool& tensor_pool,                       \
                      std::vector<::qnn::TensorWrapperRef>& input_tensors,  \
                      std::vector<::qnn::TensorWrapperRef>& output_tensors, \
                      std::vector<::qnn::OpWrapper>& op_wrappers) {         \
    op_wrappers =                                                           \
        ::qnn::BuildFunc(tensor_pool, input_tensors, output_tensors);       \
    return kLiteRtStatusOk;                                                 \
  }

REGISTER_SIMPLE_OP_BUILDER(BuildLogicalAndOp, BuildElementwiseAndOp)
REGISTER_SIMPLE_OP_BUILDER(BuildBroadcastToOp, BuildBroadcastToOp)
REGISTER_SIMPLE_OP_BUILDER(BuildCeilOp, BuildElementwiseCeilOp)
REGISTER_SIMPLE_OP_BUILDER(BuildCosOp, BuildElementwiseCosOp)
REGISTER_SIMPLE_OP_BUILDER(BuildGreaterOp, BuildElementwiseGreaterOp)
REGISTER_SIMPLE_OP_BUILDER(BuildLessOp, BuildElementwiseLessOp)
REGISTER_SIMPLE_OP_BUILDER(BuildRsqrtOp, BuildElementwiseRsqrtOp)
REGISTER_SIMPLE_OP_BUILDER(BuildSqrtOp, BuildElementwiseSqrtOp)
REGISTER_SIMPLE_OP_BUILDER(BuildSinOp, BuildElementwiseSinOp)
REGISTER_SIMPLE_OP_BUILDER(BuildSquaredDifferenceOp,
                           BuildElementwiseSquaredDifferenceOp)
REGISTER_SIMPLE_OP_BUILDER(BuildSquareOp, BuildElementwiseSquareOp)
REGISTER_SIMPLE_OP_BUILDER(BuildMinimumOp, BuildElementwiseMinimumOp)
REGISTER_SIMPLE_OP_BUILDER(BuildMaximumOp, BuildElementwiseMaximumOp)
REGISTER_SIMPLE_OP_BUILDER(BuildEluOp, BuildElementwiseEluOp)
REGISTER_SIMPLE_OP_BUILDER(BuildFloorOp, BuildElementwiseFloorOp)
REGISTER_SIMPLE_OP_BUILDER(BuildFloorDivOp, BuildElementwiseFloorDivOp)
REGISTER_SIMPLE_OP_BUILDER(BuildFloorModOp, BuildElementwiseFloorModOp)
REGISTER_SIMPLE_OP_BUILDER(BuildLogicalOrOp, BuildElementwiseOrOp)
REGISTER_SIMPLE_OP_BUILDER(BuildEmbeddingLookupOp, BuildEmbeddingLookupOp)
REGISTER_SIMPLE_OP_BUILDER(BuildGeluOp, BuildGeluOp)
REGISTER_SIMPLE_OP_BUILDER(BuildReluOp, BuildReluOp)
REGISTER_SIMPLE_OP_BUILDER(BuildReluN1To1Op, BuildReluN1To1Op)
REGISTER_SIMPLE_OP_BUILDER(BuildRelu0To1Op, BuildRelu0To1Op)
REGISTER_SIMPLE_OP_BUILDER(BuildRelu6Op, BuildRelu6Op)
REGISTER_SIMPLE_OP_BUILDER(BuildPreluOp, BuildPreluOp)
REGISTER_SIMPLE_OP_BUILDER(BuildLogisticOp, BuildLogisticOp)
REGISTER_SIMPLE_OP_BUILDER(BuildDequantizeOp, BuildDequantizeOp)
REGISTER_SIMPLE_OP_BUILDER(BuildSliceOp, BuildSliceOp)
REGISTER_SIMPLE_OP_BUILDER(BuildTanhOp, BuildTanhOp)
REGISTER_SIMPLE_OP_BUILDER(BuildTransposeOp, BuildTransposeOp)
REGISTER_SIMPLE_OP_BUILDER(BuildTileOp, BuildTileOp)
REGISTER_SIMPLE_OP_BUILDER(BuildDynamicUpdateSliceOp, BuildDynamicUpdateSliceOp)
REGISTER_SIMPLE_OP_BUILDER(BuildHardSwishOp, BuildElementwiseHardSwishOp)
REGISTER_SIMPLE_OP_BUILDER(BuildGatherNdOp, BuildGatherNdOp)
REGISTER_SIMPLE_OP_BUILDER(BuildPowOp, BuildElementwisePowerOp)
REGISTER_SIMPLE_OP_BUILDER(BuildLessEqualOp, BuildElementwiseLessEqualOp)
REGISTER_SIMPLE_OP_BUILDER(BuildGreaterEqualOp, BuildElementwiseGreaterEqualOp)
REGISTER_SIMPLE_OP_BUILDER(BuildExpOp, BuildElementwiseExpOp)
REGISTER_SIMPLE_OP_BUILDER(BuildLogOp, BuildElementwiseLogOp)
REGISTER_SIMPLE_OP_BUILDER(BuildAbsOp, BuildElementwiseAbsOp)
REGISTER_SIMPLE_OP_BUILDER(BuildReverseV2Op, BuildReverseOp)
REGISTER_SIMPLE_OP_BUILDER(BuildArgMaxOp, BuildArgMaxOp)
REGISTER_SIMPLE_OP_BUILDER(BuildArgMinOp, BuildArgMinOp)
REGISTER_SIMPLE_OP_BUILDER(BuildNegOp, BuildElementwiseNegOp)
REGISTER_SIMPLE_OP_BUILDER(BuildRoundOp, BuildElementwiseRoundOp)
REGISTER_SIMPLE_OP_BUILDER(BuildSignOp, BuildElementwiseSignOp)
REGISTER_SIMPLE_OP_BUILDER(BuildScatterNdOp, BuildScatterNdOp)
REGISTER_SIMPLE_OP_BUILDER(BuildBatchToSpaceNdOp, BuildBatchToSpaceNdOp)
REGISTER_SIMPLE_OP_BUILDER(BuildSpaceToBatchNdOp, BuildSpaceToBatchNdOp)
REGISTER_SIMPLE_OP_BUILDER(BuildAddNOp, BuildAddNOp)

#undef REGISTER_SIMPLE_OP_BUILDER

LiteRtStatus BuildAtan2Op(const litert::compiler::Op& litert_op,
                          ::qnn::TensorPool& tensor_pool,
                          std::vector<::qnn::TensorWrapperRef>& input_tensors,
                          std::vector<::qnn::TensorWrapperRef>& output_tensors,
                          std::vector<::qnn::OpWrapper>& op_wrappers) {
  if (input_tensors.size() != 2 || output_tensors.size() != 1) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!input_tensors[0].get().IsF32() || !input_tensors[1].get().IsF32() ||
      !output_tensors[0].get().IsF32()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  op_wrappers =
      ::qnn::BuildElementwiseAtan2Op(tensor_pool, input_tensors, output_tensors);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildCastOp(
    const litert::compiler::Op&, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers,
    ::qnn::BackendType backend_type) {
  op_wrappers = ::qnn::BuildCastOp(tensor_pool, input_tensors, output_tensors,
                                   backend_type);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildQuantizeOp(
    const litert::compiler::Op&, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers,
    ::qnn::BackendType backend_type) {
  op_wrappers = ::qnn::BuildQuantizeOp(tensor_pool, input_tensors,
                                       output_tensors, backend_type);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildConstantPadOp(
    const litert::compiler::Op&, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers,
    ::qnn::BackendType backend_type) {
  op_wrappers = ::qnn::BuildConstantPadOp(tensor_pool, input_tensors,
                                          output_tensors, backend_type);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildNotEqualOp(
    const compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers, bool use_htp_preferences) {
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateElementWiseNotEqualOp(
      input_tensors[0], input_tensors[1], output_tensors[0]));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildReshapeOp(
    const compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers, bool use_htp_preferences) {
  op_wrappers.clear();
  op_wrappers.emplace_back(
      ::qnn::CreateReshapeOp(input_tensors[0], output_tensors[0]));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSelectOp(const compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers,
                           bool use_htp_preferences) {
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateSelectOp(
      input_tensors[0], input_tensors[1], input_tensors[2], output_tensors[0]));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildLogicalNotOp(
    const compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers, bool use_htp_preferences) {
  op_wrappers.clear();
  op_wrappers.emplace_back(
      ::qnn::CreateElementWiseNotOp(input_tensors[0], output_tensors[0]));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildEqualOp(const compiler::Op& litert_op,
                          ::qnn::TensorPool& tensor_pool,
                          std::vector<::qnn::TensorWrapperRef>& input_tensors,
                          std::vector<::qnn::TensorWrapperRef>& output_tensors,
                          std::vector<::qnn::OpWrapper>& op_wrappers,
                          bool use_htp_preferences) {
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateElementWiseEqualOp(
      input_tensors[0], input_tensors[1], output_tensors[0]));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildConcatenationOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::ConcatenationOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t axis = options->axis;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  std::uint32_t adjusted_axis =
      (axis >= 0) ? axis : axis + input_tensors[0].get().GetRank();
  const auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateConcatenationOp(
      std::vector<::qnn::ConstTensorWrapperRef>(input_tensors.begin(),
                                                input_tensors.end()),
      activation_input, adjusted_axis));
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildAddOp(const litert::compiler::Op& litert_op,
                        ::qnn::TensorPool& tensor_pool,
                        std::vector<::qnn::TensorWrapperRef>& input_tensors,
                        std::vector<::qnn::TensorWrapperRef>& output_tensors,
                        std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::AddOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateElementWiseAddOp(
      input_tensors[0], input_tensors[1], activation_input));
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildDivOp(const litert::compiler::Op& litert_op,
                        ::qnn::TensorPool& tensor_pool,
                        std::vector<::qnn::TensorWrapperRef>& input_tensors,
                        std::vector<::qnn::TensorWrapperRef>& output_tensors,
                        std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::DivOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildElementwiseDivOp(tensor_pool, input_tensors,
                                             {activation_input});
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildMulOp(const litert::compiler::Op& litert_op,
                        ::qnn::TensorPool& tensor_pool,
                        std::vector<::qnn::TensorWrapperRef>& input_tensors,
                        std::vector<::qnn::TensorWrapperRef>& output_tensors,
                        std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::MulOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateElementWiseMulOp(
      input_tensors[0], input_tensors[1], activation_input));
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSubOp(const litert::compiler::Op& litert_op,
                        ::qnn::TensorPool& tensor_pool,
                        std::vector<::qnn::TensorWrapperRef>& input_tensors,
                        std::vector<::qnn::TensorWrapperRef>& output_tensors,
                        std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::SubOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildElementwiseSubOp(tensor_pool, input_tensors,
                                             {activation_input});
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildFullyConnectedOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers, bool use_int64_bias_as_int32,
    ::qnn::SdkVersion sdk_version) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::FullyConnectedOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);
  bool keep_num_dims = options->keep_num_dims;

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildFullyConnectedOp(
      tensor_pool, input_tensors, {activation_input}, keep_num_dims,
      use_int64_bias_as_int32, sdk_version);
  if (!op_wrappers.empty()) {
    ::qnn::AddFusedActivationNode(op_wrappers, fused_activation,
                                  activation_input, output_tensors[0]);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus BuildGatherOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::GatherOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t axis = options->axis;
  int32_t batch_dims = options->batch_dims;
  op_wrappers = ::qnn::BuildGatherOp(tensor_pool, input_tensors, output_tensors,
                                     axis, batch_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildBatchMatmulOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::BatchMatmulOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool adj_x = options->adj_x;
  bool adj_y = options->adj_y;
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateMatmulOp(
      input_tensors[0], input_tensors[1], output_tensors[0], adj_x, adj_y));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSumOp(const litert::compiler::Op& litert_op,
                        ::qnn::TensorPool& tensor_pool,
                        std::vector<::qnn::TensorWrapperRef>& input_tensors,
                        std::vector<::qnn::TensorWrapperRef>& output_tensors,
                        std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::SumOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool keep_dims = options->keep_dims;
  op_wrappers = ::qnn::BuildReduceSumOp(tensor_pool, input_tensors,
                                        output_tensors, keep_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildMeanOp(const litert::compiler::Op& litert_op,
                         ::qnn::TensorPool& tensor_pool,
                         std::vector<::qnn::TensorWrapperRef>& input_tensors,
                         std::vector<::qnn::TensorWrapperRef>& output_tensors,
                         std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::MeanOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool keep_dims = options->keep_dims;
  op_wrappers = ::qnn::BuildReduceMeanOp(tensor_pool, input_tensors,
                                         output_tensors, keep_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildReduceMaxOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::ReduceMaxOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool keep_dims = options->keep_dims;
  op_wrappers = ::qnn::BuildReduceMaxOp(tensor_pool, input_tensors,
                                        output_tensors, keep_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildReduceMinOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::ReduceMinOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool keep_dims = options->keep_dims;
  op_wrappers = ::qnn::BuildReduceMinOp(tensor_pool, input_tensors,
                                        output_tensors, keep_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildReduceAllOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::ReduceAllOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool keep_dims = options->keep_dims;
  op_wrappers = ::qnn::BuildReduceAllOp(tensor_pool, input_tensors,
                                        output_tensors, keep_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildReduceAnyOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::ReduceAnyOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool keep_dims = options->keep_dims;
  op_wrappers = ::qnn::BuildReduceAnyOp(tensor_pool, input_tensors,
                                        output_tensors, keep_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSoftmaxOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::SoftmaxOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  float beta = options->beta;
  op_wrappers.clear();
  op_wrappers.emplace_back(
      ::qnn::CreateSoftmaxOp(input_tensors[0], output_tensors[0], beta));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSplitOp(const litert::compiler::Op& litert_op,
                          ::qnn::TensorPool& tensor_pool,
                          std::vector<::qnn::TensorWrapperRef>& input_tensors,
                          std::vector<::qnn::TensorWrapperRef>& output_tensors,
                          std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::SplitOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t num_splits = options->num_splits;
  op_wrappers = ::qnn::BuildSplitOp(tensor_pool, input_tensors, output_tensors,
                                    num_splits);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSplitVOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers) {
  if (output_tensors.empty()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  op_wrappers =
      ::qnn::BuildSplitVOp(tensor_pool, input_tensors, output_tensors,
                           static_cast<std::uint32_t>(output_tensors.size()));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSqueezeOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::SqueezeOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  op_wrappers = ::qnn::BuildSqueezeOp(tensor_pool, input_tensors,
                                      output_tensors, options->squeeze_dims);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildTopkV2Op(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers) {
  // TODO (Graham): Refactor all OpBuilder to follow QNN master definition
  ::qnn::TensorWrapper k_tensor = input_tensors[1].get();
  if (!k_tensor.IsTensorStatic() || k_tensor.GetTensorNumElements() != 1) {
    QNN_LOG_ERROR("The param 'k' of TopK OP is not static or not 1 element");
    return kLiteRtStatusOk;
  }

  std::uint32_t k_data = 0;
  switch (k_tensor.GetDataType()) {
    case QNN_DATATYPE_UINT_32:
      if (auto k = k_tensor.GetTensorData<std::uint32_t>(); k.has_value()) {
        k_data = k.value()[0];
      }
      break;
    case QNN_DATATYPE_INT_32:
      if (auto k = k_tensor.GetTensorData<std::int32_t>(); k.has_value()) {
        k_data = static_cast<std::uint32_t>(k.value()[0]);
      }
      break;
    default:
      QNN_LOG_ERROR("Unsupported data type: %d for k in TopK OP",
                    k_tensor.GetDataType());
      return kLiteRtStatusOk;
  }
  op_wrappers =
      ::qnn::BuildTopKOp(tensor_pool, input_tensors, output_tensors, k_data);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildPackOp(const litert::compiler::Op& litert_op,
                         ::qnn::TensorPool& tensor_pool,
                         std::vector<::qnn::TensorWrapperRef>& input_tensors,
                         std::vector<::qnn::TensorWrapperRef>& output_tensors,
                         std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<litert::compiler::PackOptions>(
      litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t axis = options->axis;
  op_wrappers =
      ::qnn::BuildPackOp(tensor_pool, input_tensors, output_tensors, axis);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildUnpackOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::UnpackOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t axis = options->axis;

  const std::uint32_t adjusted_axis =
      axis < 0 ? axis + input_tensors[0].get().GetRank() : axis;
  op_wrappers.clear();
  op_wrappers.emplace_back(
      ::qnn::CreateUnpackOp(input_tensors[0],
                            std::vector<::qnn::ConstTensorWrapperRef>{
                                output_tensors.begin(), output_tensors.end()},
                            adjusted_axis));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildShloCompositeOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  using ::litert::compiler::CompositeOptions;
  using ::litert::compiler::GetOptionsAs;

  auto info = GetOptionsAs<CompositeOptions>(litert_op.ctx(), litert_op.Get());
  if (!info) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (info->name == CompositeOptions::kRmsNorm) {
    auto attributes_map = info->attributes_map.value();
    float epsilon = attributes_map["epsilon"].AsFloat();
    op_wrappers = ::qnn::BuildRmsNormOp(tensor_pool, input_tensors,
                                        output_tensors, epsilon);
  }
  if (info->name == CompositeOptions::kGroupNorm) {
    auto attributes_map = info->attributes_map.value();
    float epsilon = attributes_map["epsilon"].AsFloat();
    int num_groups = attributes_map["num_groups"].AsInt32();
    if (num_groups == 1) {
      op_wrappers = ::qnn::BuildLayerNormOp(tensor_pool, input_tensors,
                                            output_tensors, epsilon);
    } else {
      op_wrappers = ::qnn::BuildGroupNormOp(
          tensor_pool, input_tensors, output_tensors, epsilon, num_groups);
    }
  }
  if (info->name == CompositeOptions::kL2Norm) {
    auto attributes_map = info->attributes_map.value();
    float epsilon = attributes_map["epsilon"].AsFloat();
    op_wrappers = ::qnn::BuildL2NormOp(tensor_pool, input_tensors,
                                       output_tensors, epsilon);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus BuildL2NormalizationOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  // TODO(yunandrew): Support custom epsilon for L2 Norm.
  op_wrappers = ::qnn::BuildL2NormOp(tensor_pool, input_tensors, output_tensors,
                                     9.99999997E-7);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildConv2dOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers,
                           bool use_int64_bias_as_int32) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::Conv2dOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  int32_t dilation_w_factor = options->dilation_w_factor;
  int32_t dilation_h_factor = options->dilation_h_factor;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildConv2dOp(tensor_pool, input_tensors,
                                     {activation_input}, stride_h, stride_w,
                                     dilation_h_factor, dilation_w_factor,
                                     qnn_padding, use_int64_bias_as_int32);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildConv3dOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::Conv3dOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_d = options->stride_d;
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  int32_t dilation_d_factor = options->dilation_d_factor;
  int32_t dilation_w_factor = options->dilation_w_factor;
  int32_t dilation_h_factor = options->dilation_h_factor;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers =
      ::qnn::BuildConv3dOp(tensor_pool, input_tensors, {activation_input},
                           stride_d, stride_h, stride_w, dilation_d_factor,
                           dilation_h_factor, dilation_w_factor, qnn_padding);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildTransposeConvOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers, bool use_int64_bias_as_int32) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::TransposeConvOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildTransposeConvOp(
      tensor_pool, input_tensors, {activation_input}, stride_h, stride_w,
      qnn_padding, use_int64_bias_as_int32);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildTransposeConv3dOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::Conv3dTransposeOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_d = options->stride_d;
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  int32_t dilation_d_factor = options->dilation_d_factor;
  int32_t dilation_w_factor = options->dilation_w_factor;
  int32_t dilation_h_factor = options->dilation_h_factor;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildTransposeConv3dOp(
      tensor_pool, input_tensors, {activation_input}, stride_d, stride_h,
      stride_w, dilation_d_factor, dilation_h_factor, dilation_w_factor,
      qnn_padding);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildDepthwiseConv2dOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::DepthwiseConv2dOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  int32_t dilation_w_factor = options->dilation_w_factor;
  int32_t dilation_h_factor = options->dilation_h_factor;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildDepthwiseConv2dOp(
      tensor_pool, input_tensors, {activation_input}, stride_h, stride_w,
      dilation_h_factor, dilation_w_factor, qnn_padding);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildAveragePool2dOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::AveragePool2dOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  int32_t filter_width = options->filter_width;
  int32_t filter_height = options->filter_height;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildAveragePoolOp(
      tensor_pool, input_tensors, {activation_input}, stride_h, stride_w,
      filter_height, filter_width, qnn_padding);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildMaxPool2dOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::MaxPool2dOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  int32_t filter_width = options->filter_width;
  int32_t filter_height = options->filter_height;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildMaxPoolOp(tensor_pool, input_tensors,
                                      {activation_input}, stride_h, stride_w,
                                      filter_height, filter_width, qnn_padding);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildL2Pool2dOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::L2Pool2dOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t padding = static_cast<uint32_t>(options->padding);
  int32_t stride_w = options->stride_w;
  int32_t stride_h = options->stride_h;
  int32_t filter_width = options->filter_width;
  int32_t filter_height = options->filter_height;
  uint32_t fused_activation =
      static_cast<uint32_t>(options->fused_activation_function);

  ::qnn::PaddingType qnn_padding;
  LITERT_RETURN_IF_ERROR(ConvertPaddingType(padding, qnn_padding));

  auto& activation_input = ::qnn::CreateFusedActivationInputTensor(
      tensor_pool, fused_activation, output_tensors);
  op_wrappers = ::qnn::BuildL2PoolOp(tensor_pool, input_tensors,
                                     {activation_input}, stride_h, stride_w,
                                     filter_height, filter_width, qnn_padding);
  ::qnn::AddFusedActivationNode(op_wrappers, fused_activation, activation_input,
                                output_tensors[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildDepthToSpaceOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::DepthToSpaceOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t block_size = options->block_size;
  op_wrappers = ::qnn::BuildDepthToSpaceOp(tensor_pool, input_tensors,
                                           output_tensors, block_size);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildSpaceToDepthOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::SpaceToDepthOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t block_size = options->block_size;
  op_wrappers = ::qnn::BuildSpaceToDepthOp(tensor_pool, input_tensors,
                                           output_tensors, block_size);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildLeakyReluOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::LeakyReluOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  float alpha = options->alpha;
  op_wrappers = ::qnn::BuildLeakyReluOp(tensor_pool, input_tensors,
                                        output_tensors, alpha);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildLocalResponseNormOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<
      litert::compiler::LocalResponseNormalizationOptions>(litert_op.ctx(),
                                                           litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t radius = options->radius;
  float bias = options->bias;
  float alpha = options->alpha;
  float beta = options->beta;
  op_wrappers.emplace_back(::qnn::CreateLocalResponseNormOp(
      input_tensors[0], output_tensors[0], radius, bias, alpha, beta));
  return kLiteRtStatusOk;
}

LiteRtStatus BuildResizeBilinearOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::ResizeBilinearOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool align_corners = options->align_corners;
  bool half_pixel_centers = options->half_pixel_centers;
  op_wrappers =
      ::qnn::BuildResizeBilinearOp(tensor_pool, input_tensors, output_tensors,
                                   align_corners, half_pixel_centers);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildResizeNearestNeighborOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options = litert::compiler::GetOptionsAs<
      litert::compiler::ResizeNearestNeighborOptions>(litert_op.ctx(),
                                                      litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool align_corners = options->align_corners;
  bool half_pixel_centers = options->half_pixel_centers;
  op_wrappers =
      ::qnn::BuildResizeNearestOp(tensor_pool, input_tensors, output_tensors,
                                  align_corners, half_pixel_centers);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildMirrorPadOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers,
    ::qnn::BackendType backend_type) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::MirrorPadOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  uint32_t mode = static_cast<uint32_t>(options->mode);
  op_wrappers = ::qnn::BuildMirrorPadOp(tensor_pool, input_tensors,
                                        output_tensors, mode, backend_type);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildCumsumOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::CumSumOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  bool exclusive = options->exclusive;
  bool reverse = options->reverse;
  op_wrappers = ::qnn::BuildCumsumOp(tensor_pool, input_tensors, output_tensors,
                                     exclusive, reverse);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildStridedSliceOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::StridedSliceOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::int32_t begin_mask = options->begin_mask;
  std::int32_t end_mask = options->end_mask;
  std::int32_t ellipsis_mask = options->ellipsis_mask;
  std::int32_t shrink_axis_mask = options->shrink_axis_mask;
  std::int32_t new_axis_mask = options->new_axis_mask;
  bool offset = options->offset;
  op_wrappers = ::qnn::BuildStridedSliceOp(
      tensor_pool, input_tensors, output_tensors, begin_mask, end_mask,
      ellipsis_mask, shrink_axis_mask, new_axis_mask, offset);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildLogSoftmaxOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  std::uint32_t axis = input_tensors[0].get().GetRank() - 1;
  float beta{1.0};
  op_wrappers = ::qnn::BuildLogSoftmaxOp(tensor_pool, input_tensors,
                                         output_tensors, axis, beta);
  return kLiteRtStatusOk;
}

LiteRtStatus BuildOneHotOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto options =
      litert::compiler::GetOptionsAs<litert::compiler::OneHotOptions>(
          litert_op.ctx(), litert_op.Get());
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  int32_t axis = options->axis;
  op_wrappers =
      ::qnn::BuildOneHotOp(tensor_pool, input_tensors, output_tensors, axis);
  return kLiteRtStatusOk;
}

constexpr std::array<OpBuilder, kLiteRtOpCodeShloComposite + 1>
GetOpBuilders() {
  std::array<OpBuilder, kLiteRtOpCodeShloComposite + 1> builders{};
  builders[kLiteRtOpCodeTflAdd] = Adapt<BuildAddOp>;
  builders[kLiteRtOpCodeTflAddN] = Adapt<BuildAddNOp>;
  builders[kLiteRtOpCodeTflAtan2] = Adapt<BuildAtan2Op>;
  builders[kLiteRtOpCodeTflAveragePool2d] = Adapt<BuildAveragePool2dOp>;
  builders[kLiteRtOpCodeTflConcatenation] = Adapt<BuildConcatenationOp>;
  builders[kLiteRtOpCodeTflConv2d] = Adapt<BuildConv2dOp>;
  builders[kLiteRtOpCodeTflDepthwiseConv2d] = Adapt<BuildDepthwiseConv2dOp>;
  builders[kLiteRtOpCodeTflDepthToSpace] = Adapt<BuildDepthToSpaceOp>;
  builders[kLiteRtOpCodeTflDequantize] = Adapt<BuildDequantizeOp>;
  builders[kLiteRtOpCodeTflEmbeddingLookup] = Adapt<BuildEmbeddingLookupOp>;
  builders[kLiteRtOpCodeTflFloor] = Adapt<BuildFloorOp>;
  builders[kLiteRtOpCodeTflFullyConnected] = Adapt<BuildFullyConnectedOp>;
  builders[kLiteRtOpCodeTflL2Normalization] = Adapt<BuildL2NormalizationOp>;
  builders[kLiteRtOpCodeTflL2Pool2d] = Adapt<BuildL2Pool2dOp>;
  builders[kLiteRtOpCodeTflLocalResponseNormalization] =
      Adapt<BuildLocalResponseNormOp>;
  builders[kLiteRtOpCodeTflLogistic] = Adapt<BuildLogisticOp>;
  builders[kLiteRtOpCodeTflMaxPool2d] = Adapt<BuildMaxPool2dOp>;
  builders[kLiteRtOpCodeTflMul] = Adapt<BuildMulOp>;
  builders[kLiteRtOpCodeTflRelu] = Adapt<BuildReluOp>;
  builders[kLiteRtOpCodeTflReluN1To1] = Adapt<BuildReluN1To1Op>;
  builders[kLiteRtOpCodeTflRelu6] = Adapt<BuildRelu6Op>;
  builders[kLiteRtOpCodeTflReshape] = Adapt<BuildReshapeOp>;
  builders[kLiteRtOpCodeTflResizeBilinear] = Adapt<BuildResizeBilinearOp>;
  builders[kLiteRtOpCodeTflSoftmax] = Adapt<BuildSoftmaxOp>;
  builders[kLiteRtOpCodeTflSpaceToDepth] = Adapt<BuildSpaceToDepthOp>;
  builders[kLiteRtOpCodeTflBatchToSpaceNd] = Adapt<BuildBatchToSpaceNdOp>;
  builders[kLiteRtOpCodeTflSpaceToBatchNd] = Adapt<BuildSpaceToBatchNdOp>;
  builders[kLiteRtOpCodeTflSqueeze] = Adapt<BuildSqueezeOp>;
  builders[kLiteRtOpCodeTflTanh] = Adapt<BuildTanhOp>;
  builders[kLiteRtOpCodeTflPad] = Adapt<BuildConstantPadOp>;
  builders[kLiteRtOpCodeTflGather] = Adapt<BuildGatherOp>;
  builders[kLiteRtOpCodeTflTranspose] = Adapt<BuildTransposeOp>;
  builders[kLiteRtOpCodeTflMean] = Adapt<BuildMeanOp>;
  builders[kLiteRtOpCodeTflSub] = Adapt<BuildSubOp>;
  builders[kLiteRtOpCodeTflDiv] = Adapt<BuildDivOp>;
  builders[kLiteRtOpCodeTflStridedSlice] = Adapt<BuildStridedSliceOp>;
  builders[kLiteRtOpCodeTflExp] = Adapt<BuildExpOp>;
  builders[kLiteRtOpCodeTflTopkV2] = Adapt<BuildTopkV2Op>;
  builders[kLiteRtOpCodeTflSplit] = Adapt<BuildSplitOp>;
  builders[kLiteRtOpCodeTflSplitV] = Adapt<BuildSplitVOp>;
  builders[kLiteRtOpCodeTflLogSoftmax] = Adapt<BuildLogSoftmaxOp>;
  builders[kLiteRtOpCodeTflCast] = Adapt<BuildCastOp>;
  builders[kLiteRtOpCodeTflPrelu] = Adapt<BuildPreluOp>;
  builders[kLiteRtOpCodeTflMaximum] = Adapt<BuildMaximumOp>;
  builders[kLiteRtOpCodeTflArgMax] = Adapt<BuildArgMaxOp>;
  builders[kLiteRtOpCodeTflMinimum] = Adapt<BuildMinimumOp>;
  builders[kLiteRtOpCodeTflLess] = Adapt<BuildLessOp>;
  builders[kLiteRtOpCodeTflNeg] = Adapt<BuildNegOp>;
  builders[kLiteRtOpCodeTflPadv2] = Adapt<BuildConstantPadOp>;
  builders[kLiteRtOpCodeTflGreater] = Adapt<BuildGreaterOp>;
  builders[kLiteRtOpCodeTflGreaterEqual] = Adapt<BuildGreaterEqualOp>;
  builders[kLiteRtOpCodeTflLessEqual] = Adapt<BuildLessEqualOp>;
  builders[kLiteRtOpCodeTflSelect] = Adapt<BuildSelectOp>;
  builders[kLiteRtOpCodeTflSlice] = Adapt<BuildSliceOp>;
  builders[kLiteRtOpCodeTflSin] = Adapt<BuildSinOp>;
  builders[kLiteRtOpCodeTflTransposeConv] = Adapt<BuildTransposeConvOp>;
  builders[kLiteRtOpCodeTflTile] = Adapt<BuildTileOp>;
  builders[kLiteRtOpCodeTflEqual] = Adapt<BuildEqualOp>;
  builders[kLiteRtOpCodeTflNotEqual] = Adapt<BuildNotEqualOp>;
  builders[kLiteRtOpCodeTflLog] = Adapt<BuildLogOp>;
  builders[kLiteRtOpCodeTflSum] = Adapt<BuildSumOp>;
  builders[kLiteRtOpCodeTflSqrt] = Adapt<BuildSqrtOp>;
  builders[kLiteRtOpCodeTflRsqrt] = Adapt<BuildRsqrtOp>;
  builders[kLiteRtOpCodeTflPow] = Adapt<BuildPowOp>;
  builders[kLiteRtOpCodeTflArgMin] = Adapt<BuildArgMinOp>;
  builders[kLiteRtOpCodeTflReduceMax] = Adapt<BuildReduceMaxOp>;
  builders[kLiteRtOpCodeTflPack] = Adapt<BuildPackOp>;
  builders[kLiteRtOpCodeTflLogicalOr] = Adapt<BuildLogicalOrOp>;
  builders[kLiteRtOpCodeTflOneHot] = Adapt<BuildOneHotOp>;
  builders[kLiteRtOpCodeTflLogicalAnd] = Adapt<BuildLogicalAndOp>;
  builders[kLiteRtOpCodeTflLogicalNot] = Adapt<BuildLogicalNotOp>;
  builders[kLiteRtOpCodeTflUnpack] = Adapt<BuildUnpackOp>;
  builders[kLiteRtOpCodeTflReduceMin] = Adapt<BuildReduceMinOp>;
  builders[kLiteRtOpCodeTflFloorDiv] = Adapt<BuildFloorDivOp>;
  builders[kLiteRtOpCodeTflFloorMod] = Adapt<BuildFloorModOp>;
  builders[kLiteRtOpCodeTflReduceAny] = Adapt<BuildReduceAnyOp>;
  builders[kLiteRtOpCodeTflSquare] = Adapt<BuildSquareOp>;
  builders[kLiteRtOpCodeTflResizeNearestNeighbor] =
      Adapt<BuildResizeNearestNeighborOp>;
  builders[kLiteRtOpCodeTflLeakyRelu] = Adapt<BuildLeakyReluOp>;
  builders[kLiteRtOpCodeTflSquaredDifference] = Adapt<BuildSquaredDifferenceOp>;
  builders[kLiteRtOpCodeTflMirrorPad] = Adapt<BuildMirrorPadOp>;
  builders[kLiteRtOpCodeTflAbs] = Adapt<BuildAbsOp>;
  builders[kLiteRtOpCodeTflCeil] = Adapt<BuildCeilOp>;
  builders[kLiteRtOpCodeTflReverseV2] = Adapt<BuildReverseV2Op>;
  builders[kLiteRtOpCodeTflGatherNd] = Adapt<BuildGatherNdOp>;
  builders[kLiteRtOpCodeTflCos] = Adapt<BuildCosOp>;
  builders[kLiteRtOpCodeTflElu] = Adapt<BuildEluOp>;
  builders[kLiteRtOpCodeTflQuantize] = Adapt<BuildQuantizeOp>;
  builders[kLiteRtOpCodeTflRound] = Adapt<BuildRoundOp>;
  builders[kLiteRtOpCodeTflHardSwish] = Adapt<BuildHardSwishOp>;
  builders[kLiteRtOpCodeTflScatterNd] = Adapt<BuildScatterNdOp>;
  builders[kLiteRtOpCodeTflSelectV2] = Adapt<BuildSelectOp>;
  builders[kLiteRtOpCodeTflBatchMatmul] = Adapt<BuildBatchMatmulOp>;
  builders[kLiteRtOpCodeTflCumsum] = Adapt<BuildCumsumOp>;
  builders[kLiteRtOpCodeTflBroadcastTo] = Adapt<BuildBroadcastToOp>;
  builders[kLiteRtOpCodeTflConv3d] = Adapt<BuildConv3dOp>;
  builders[kLiteRtOpCodeTflConv3dTranspose] = Adapt<BuildTransposeConv3dOp>;
  builders[kLiteRtOpCodeTflReduceAll] = Adapt<BuildReduceAllOp>;
  builders[kLiteRtOpCodeTflGelu] = Adapt<BuildGeluOp>;
  builders[kLiteRtOpCodeTflDynamicUpdateSlice] =
      Adapt<BuildDynamicUpdateSliceOp>;
  builders[kLiteRtOpCodeTflRelu0To1] = Adapt<BuildRelu0To1Op>;
  builders[kLiteRtOpCodeTflSign] = Adapt<BuildSignOp>;
  builders[kLiteRtOpCodeTflExpandDims] = Adapt<BuildReshapeOp>;
  builders[kLiteRtOpCodeShloComposite] = Adapt<BuildShloCompositeOp>;
  return builders;
}

constexpr std::array<OpBuilder, kLiteRtOpCodeShloComposite + 1> kOpBuilders =
    GetOpBuilders();
static_assert(kOpBuilders.size() == kLiteRtOpCodeShloComposite + 1);

LiteRtStatus BuildDetectionPostprocessCustomOp(
    const litert::compiler::Op& litert_op, ::qnn::TensorPool& tensor_pool,
    std::vector<::qnn::TensorWrapperRef>& input_tensors,
    std::vector<::qnn::TensorWrapperRef>& output_tensors,
    std::vector<::qnn::OpWrapper>& op_wrappers) {
  auto custom_options = litert_op.CustomOptions();
  if (!custom_options.HasValue() || custom_options->empty()) {
    LITERT_LOG(LITERT_ERROR,
               "TFLite_Detection_PostProcess: missing custom options.");
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (!flexbuffers::VerifyBuffer(custom_options->data(),
                                 custom_options->size())) {
    LITERT_LOG(LITERT_ERROR,
               "TFLite_Detection_PostProcess: custom options are not valid "
               "flexbuffer.");
    return kLiteRtStatusErrorInvalidArgument;
  }

  return ::qnn::BuildDetectionPostprocessOp(*custom_options, tensor_pool,
                                            input_tensors, output_tensors,
                                            op_wrappers);
}

LiteRtStatus BuildCustomOp(const litert::compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers,
                           const ::qnn::CustomOpPackage& custom_op_package) {
  // Use tflite custom code as op type in QNN custom op package.
  auto custom_code = litert_op.CustomCode();
  if (!custom_code.HasValue() || custom_code->empty()) {
    LITERT_LOG(LITERT_ERROR, "Custom op missing custom code.");
    return kLiteRtStatusErrorInvalidArgument;
  }

  // TFLite_Detection_PostProcess is translated to the QNN DetectionOutput op.
  if (*custom_code == "TFLite_Detection_PostProcess") {
    return BuildDetectionPostprocessCustomOp(litert_op, tensor_pool,
                                             input_tensors, output_tensors,
                                             op_wrappers);
  }

  if (custom_op_package.name.empty()) {
    LITERT_LOG(LITERT_WARNING,
               "No custom package registered for custom op, won't create QNN "
               "custom op.");
    return kLiteRtStatusOk;
  }

  auto custom_options = litert_op.CustomOptions();
  if (!custom_options.HasValue()) {
    LITERT_LOG(LITERT_ERROR, "Custom op missing custom options.");
    return kLiteRtStatusErrorInvalidArgument;
  }

  const char* package_name = custom_op_package.name.c_str();
  auto& custom_op = op_wrappers.emplace_back(
      ::qnn::CreateCustomOp(package_name, custom_code->data(),
                            std::vector<::qnn::ConstTensorWrapperRef>(
                                input_tensors.begin(), input_tensors.end()),
                            std::vector<::qnn::ConstTensorWrapperRef>(
                                output_tensors.begin(), output_tensors.end())));

  return AddCustomOpOptionsAsParams(*custom_options, tensor_pool, custom_op);
}

}  // namespace

std::string DescribeUnsupportedOp(size_t op_index,
                                  const litert::compiler::Op& litert_op) {
  const auto op_code = litert_op.Code();
  std::ostringstream dump;
  // Leading newline so this multi-line block starts on its own line and is not
  // glued onto preceding QNN SDK stdout.
  dump << "\nLiteRT Op #" << op_index << " ";
  dump << "'" << GetTfliteOpName(op_code)
       << "' (code=" << static_cast<int>(op_code)
       << ") is not supported in Qualcomm Compiler.";
  dump << "\n  Inputs:";
  const auto inputs = litert_op.Inputs();
  for (size_t i = 0; i < inputs.size(); ++i) {
    dump << "\n    [" << i << "] name=\"" << inputs[i].Name()
         << "\"  tensor_idx=" << inputs[i].TensorIndex();
  }
  dump << "\n  Outputs:";
  const auto outputs = litert_op.Outputs();
  for (size_t i = 0; i < outputs.size(); ++i) {
    dump << "\n    [" << i << "] name=\"" << outputs[i].Name()
         << "\"  tensor_idx=" << outputs[i].TensorIndex();
  }
  return dump.str();
}

LiteRtStatus ConvertOp(const ::qnn::Options& options,
                       const litert::compiler::Op& litert_op,
                       ::qnn::TensorPool& tensor_pool,
                       std::vector<::qnn::TensorWrapperRef>& input_tensors,
                       std::vector<::qnn::TensorWrapperRef>& output_tensors,
                       std::vector<::qnn::OpWrapper>& op_wrappers,
                       size_t op_index, ::qnn::SdkVersion sdk_version) {
  const auto& builders = GetOpBuilders();
  const auto op_code = litert_op.Code();
  const auto is_bw_float_block_tensor = [](const ::qnn::TensorWrapperRef& t) {
    return std::holds_alternative<::qnn::BwFloatBlockQuantizeParamsWrapper>(
        t.get().GetQuantParams());
  };
  const bool has_unsupported_bw_float_block =
      std::any_of(output_tensors.begin(), output_tensors.end(),
                  is_bw_float_block_tensor) ||
      [&]() {
        for (size_t i = 0; i < input_tensors.size(); ++i) {
          if (op_code == kLiteRtOpCodeTflFullyConnected && i == 1) {
            continue;
          }
          if (is_bw_float_block_tensor(input_tensors[i])) {
            return true;
          }
        }
        return false;
      }();
  if (has_unsupported_bw_float_block) {
    LITERT_LOG(LITERT_WARNING,
               "BW_FLOAT_BLOCK quantization is currently only supported for "
               "FullyConnected weight tensors.");
    return kLiteRtStatusOk;
  }
  if (op_code < builders.size() && builders[op_code]) {
    return builders[op_code](litert_op, tensor_pool, input_tensors,
                             output_tensors, op_wrappers,
                             options.GetUseInt64BiasAsInt32(), sdk_version,
                             options.GetBackendType());
  }
  if (op_code == kLiteRtOpCodeTflCustom) {
    return BuildCustomOp(litert_op, tensor_pool, input_tensors, output_tensors,
                         op_wrappers, options.GetCustomOpPackage());
  }
  LITERT_LOG(LITERT_ERROR, "%s",
             DescribeUnsupportedOp(op_index, litert_op).c_str());
  return kLiteRtStatusOk;
}

LiteRtStatus AddTensorToQnn(
    const QnnApi* qnn_api, Qnn_GraphHandle_t& graph_handle,
    ::qnn::TensorWrapper& tensor,
    absl::flat_hash_set<const ::qnn::TensorWrapper*>& created_tensors) {
  if (created_tensors.count(&tensor)) {
    return kLiteRtStatusOk;
  }
  auto error =
      qnn_api->tensorCreateGraphTensor(graph_handle, &(tensor.GetQnnTensor()));
  if (QNN_SUCCESS == error) {
    created_tensors.emplace(&tensor);
    return kLiteRtStatusOk;
  }

  const char* message = nullptr;
  auto get_message_error = qnn_api->errorGetMessage(error, &message);
  if (QNN_SUCCESS == get_message_error) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to create graph tensor, error: %d, message: %s", error,
               message);
  } else {
    LITERT_LOG(LITERT_ERROR,
               "Failed to create graph tensor and get error message, error: %d",
               error);
  }
  return kLiteRtStatusErrorRuntimeFailure;
}

LiteRtStatus MapGraph(const LiteRtCompilerContext* ctx, QnnManager& qnn,
                      ::qnn::QnnBackend& qnn_backend,
                      Qnn_ContextHandle_t context_handle,
                      Qnn_ProfileHandle_t profile_handle,
                      LiteRtSubgraph subgraph, absl::string_view qnn_graph_name,
                      const ::qnn::Options& options,
                      std::vector<::qnn::TensorWrapper>* inputs = nullptr,
                      std::vector<::qnn::TensorWrapper>* outputs = nullptr) {
  GraphMapper graph_mapper(ctx, subgraph, qnn, context_handle, profile_handle);
  LITERT_RETURN_IF_ERROR(
      graph_mapper.InitQnnGraph(qnn_graph_name, qnn_backend, options));

  //
  // Legalize subgraph inputs and update tensors in scope
  //

  ::qnn::TensorPool tensor_pool;
  absl::flat_hash_map<LiteRtTensor, ::qnn::TensorWrapper*>
      litert_tensor_to_wrapper;
  absl::flat_hash_set<const ::qnn::TensorWrapper*> created_tensors;
  auto dump_ids = options.GetDumpTensorIds();
  absl::flat_hash_set<std::int32_t> ids_to_dump(dump_ids.begin(),
                                                dump_ids.end());
  const auto subgraph_inputs = graph_mapper.Graph().Inputs();
  for (const auto& subgraph_input : subgraph_inputs) {
    ::qnn::TensorWrapper* tensor_wrapper{nullptr};
    LITERT_RETURN_IF_ERROR(ConvertTensor(subgraph_input, tensor_pool,
                                         tensor_wrapper, ids_to_dump));
    if (options.GetGraphIOTensorMemType() ==
        ::qnn::GraphIOTensorMemType::kMemHandle) {
      if (tensor_wrapper != nullptr) {
        tensor_wrapper->SetMemHandle(nullptr);
      }
    }
    litert_tensor_to_wrapper.emplace(subgraph_input.Get(), tensor_wrapper);
  }

  for (const auto& subgraph_output : graph_mapper.Graph().Outputs()) {
    graph_mapper.RegisterOutput(subgraph_output.Get());
  }
  //
  // Topologically traverse graph, legalizing and updating tensors in scope
  //

  // TODO: make ConvertOp accept a vector and append OpWrapper in it.
  std::vector<::qnn::OpWrapper> graph_op_wrappers;
  std::ostringstream dump;
  auto ops = graph_mapper.Graph().Ops();
  for (size_t id = 0; id < ops.size(); ++id) {
    const auto& op = ops.at(id);
    std::vector<::qnn::TensorWrapperRef> input_tensors;
    for (const auto& input : op.Inputs()) {
      if (const auto it = litert_tensor_to_wrapper.find(input.Get());
          it == litert_tensor_to_wrapper.end()) {
        ::qnn::TensorWrapper* tensor_wrapper{nullptr};
        LITERT_RETURN_IF_ERROR(
            ConvertTensor(input, tensor_pool, tensor_wrapper, ids_to_dump));
        // add into map to capture re-used static tensor
        litert_tensor_to_wrapper.emplace(input.Get(), tensor_wrapper);
        input_tensors.emplace_back(*tensor_wrapper);
      } else {
        input_tensors.emplace_back(*(it->second));
      }
    }

    std::vector<::qnn::TensorWrapperRef> output_tensors;
    for (const auto& output : op.Outputs()) {
      const bool is_tensor_output = graph_mapper.IsTensorOutput(output.Get());
      ::qnn::TensorWrapper* tensor_wrapper{nullptr};
      LITERT_RETURN_IF_ERROR(ConvertTensor(output, tensor_pool, tensor_wrapper,
                                           ids_to_dump, is_tensor_output));
      if (is_tensor_output && options.GetGraphIOTensorMemType() ==
                                  ::qnn::GraphIOTensorMemType::kMemHandle) {
        tensor_wrapper->SetMemHandle(nullptr);
      }
      litert_tensor_to_wrapper.emplace(output.Get(), tensor_wrapper);
      output_tensors.emplace_back(*tensor_wrapper);
    }

    std::vector<::qnn::OpWrapper> op_wrappers;
    LITERT_RETURN_IF_ERROR(ConvertOp(options, op, tensor_pool, input_tensors,
                                     output_tensors, op_wrappers, id,
                                     qnn.GetSdkVersion()));
    if (options.GetOpNameFormat() == ::qnn::OpNameFormat::kDetailed) {
      ApplyDetailedOpNames(op, id, op_wrappers);
    }
    // Move op_wrappers to graph_op_wrappers.
    std::move(op_wrappers.begin(), op_wrappers.end(),
              std::back_inserter(graph_op_wrappers));
  }
  // TODO (jiunkaiy): Set this graph-to-graph transformation as a compile flag.
  const ::qnn::G2GConfig g2g_option = ::qnn::G2GConfig::kMHAOptPrefill;
  GraphToGraphTransform(g2g_option, graph_op_wrappers, tensor_pool,
                        [&qnn, &qnn_backend](::qnn::OpWrapper& op) -> bool {
                          return qnn.ValidateOp(qnn_backend, op) ==
                                 kLiteRtStatusOk;
                        });

  if (absl::StrContains(options.GetGraphTransform(), "kv_uint")) {
    tensor_pool.ForEach([](::qnn::TensorWrapper& tensor_wrapper) {
      if ((tensor_wrapper.IsSubgraphInput() ||
           tensor_wrapper.IsSubgraphOutput()) &&
          absl::StrContains(tensor_wrapper.GetName(), "kv")) {
        tensor_wrapper.ConvertFromQuantI16ToQuantU16();
      }
    });
  }

  // Create input tensors.
  for (const auto& subgraph_input : subgraph_inputs) {
    ::qnn::TensorWrapper* tensor_wrapper =
        litert_tensor_to_wrapper[subgraph_input.Get()];
    LITERT_RETURN_IF_ERROR(AddTensorToQnn(qnn.Api(), graph_mapper.QnnGraph(),
                                          *tensor_wrapper, created_tensors));
    if (inputs != nullptr) {
      inputs->push_back(*tensor_wrapper);
    }
  }

  // Create ops and their corresponding tensors.
  for (auto& op_wrapper : graph_op_wrappers) {
    for (const auto& tensor_wrapper_ref : op_wrapper.GetAllTensors()) {
      LITERT_RETURN_IF_ERROR(AddTensorToQnn(qnn.Api(), graph_mapper.QnnGraph(),
                                            tensor_wrapper_ref.get(),
                                            created_tensors));
    }
    auto error = qnn.Api()->graphAddNode(graph_mapper.QnnGraph(),
                                         op_wrapper.GetOpConfig());
    if (QNN_SUCCESS == error) {
      continue;
    }

    const char* message = nullptr;
    auto get_message_error = qnn.Api()->errorGetMessage(error, &message);
    if (QNN_SUCCESS == get_message_error) {
      LITERT_LOG(LITERT_ERROR,
                 "Failed to add node into graph, error: %d, message: %s", error,
                 message);
    } else {
      LITERT_LOG(
          LITERT_ERROR,
          "Failed to add node into graph and get error message, error: %d",
          error);
    }
    return kLiteRtStatusErrorRuntimeFailure;
  }

  // Dump IR Json to understand Qnn graph.
  if (!options.GetIrJsonDir().empty()) {
    ::qnn::DumpIrJson(created_tensors, graph_op_wrappers,
                      options.GetIrJsonDir(), qnn_graph_name);
  }

  if (outputs != nullptr) {
    outputs->clear();
    for (const auto& subgraph_output : graph_mapper.Graph().Outputs()) {
      auto it = litert_tensor_to_wrapper.find(subgraph_output.Get());
      if (it != litert_tensor_to_wrapper.end()) {
        outputs->push_back(*(it->second));
      }
    }
  }

  LITERT_RETURN_STATUS_IF_QNN_NOT_OK(graph_mapper.Finalize());

  return kLiteRtStatusOk;
}

//===----------------------------------------------------------------------===//
//
//                                           [WIP] LiteRT SUBGRAPH -> QNN GRAPH
//
// Core driver for IR translation. Traverses LiteRt Subgraph, iteratively
// "legalizing" (mapping) LiteRt entities to their QNN counterpart.
//
// APPROACH:
//
// To support the general case we will need a driver loop that either
// traverses input recursively through edges or just iterates topologically.
//
// The algorithm is pretty straightforward:
// * Store mapping between already evaluated LiteRtTensors and their
//   newly constructed Qnn Tensor counterpart.
// * Look up QNN Tensors when setting QNN Op inputs.
// * Add new QNN Tensor when setting QNN Op outputs.
//
// NOTES ON QNN API:
//
// After QNN Tensors are registered in the context, they need only
// be stored as their ID. QNN Tensor and "id" : uint32_t are used
// interchangeably.
//
//===----------------------------------------------------------------------===//

LiteRtStatus ComposeGraph(const LiteRtCompilerContext* ctx, QnnManager& qnn,
                          ::qnn::QnnBackend& qnn_backend,
                          Qnn_ContextHandle_t context_handle,
                          Qnn_ProfileHandle_t profile_handle,
                          LiteRtSubgraph subgraph,
                          absl::string_view qnn_graph_name,
                          const ::qnn::Options& options,
                          std::vector<::qnn::TensorWrapper>* inputs,
                          std::vector<::qnn::TensorWrapper>* outputs) {
  LITERT_RETURN_IF_ERROR(MapGraph(ctx, qnn, qnn_backend, context_handle,
                                  profile_handle, subgraph, qnn_graph_name,
                                  options, inputs, outputs));
  return kLiteRtStatusOk;
}

}  // namespace litert::qnn
