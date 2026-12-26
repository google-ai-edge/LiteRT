// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "litert/vendors/qualcomm/core/utils/miscs.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"

namespace qnn {
namespace {
constexpr int32_t kSUFixed16OffsetDiff = 32768;
}  // namespace
std::size_t GetDataTypeSize(const Qnn_DataType_t data_type) {
  std::size_t bytes = 0;
  switch (data_type) {
    case QNN_DATATYPE_INT_8:
    case QNN_DATATYPE_UINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_BOOL_8:
      bytes = 1;
      break;
    case QNN_DATATYPE_INT_16:
    case QNN_DATATYPE_UINT_16:
    case QNN_DATATYPE_FLOAT_16:
    case QNN_DATATYPE_SFIXED_POINT_16:
    case QNN_DATATYPE_UFIXED_POINT_16:
      bytes = 2;
      break;
    case QNN_DATATYPE_INT_32:
    case QNN_DATATYPE_UINT_32:
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_SFIXED_POINT_32:
    case QNN_DATATYPE_UFIXED_POINT_32:
      bytes = 4;
      break;
    case QNN_DATATYPE_INT_64:
    case QNN_DATATYPE_UINT_64:
    case QNN_DATATYPE_FLOAT_64:
      bytes = 8;
      break;
    case QNN_DATATYPE_UNDEFINED:
    case QNN_DATATYPE_SFIXED_POINT_4:
    case QNN_DATATYPE_UFIXED_POINT_4:
    default:
      bytes = 0;
      break;
  }
  return bytes;
}

TensorWrapper::TensorWrapper() = default;

TensorWrapper::TensorWrapper(
    std::string name, Qnn_TensorType_t tensor_type, Qnn_DataType_t data_type,
    const QuantizeParamsWrapperVariant& quantize_params,
    const std::vector<std::uint32_t>& dimensions)
    : name_{std::move(name)},
      dimensions_{dimensions},
      quantize_params_{quantize_params} {
  qnn_tensor_.v2.name = name_.c_str();
  qnn_tensor_.v2.type = tensor_type;
  qnn_tensor_.v2.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
  qnn_tensor_.v2.dataType = data_type;
  UpdateQnnQuantParams();
  qnn_tensor_.v2.rank = dimensions_.size();
  qnn_tensor_.v2.dimensions = dimensions_.data();
  qnn_tensor_.v2.memType = QNN_TENSORMEMTYPE_RAW;
}

TensorWrapper::TensorWrapper(
    std::string name, Qnn_TensorType_t tensor_type, Qnn_DataType_t data_type,
    const QuantizeParamsWrapperVariant& quantize_params,
    const std::vector<std::uint32_t>& dimensions, std::uint32_t bytes,
    const void* data, bool copy_data)
    : TensorWrapper(std::move(name), tensor_type, data_type, quantize_params,
                    dimensions) {
  // Already map to QNN_DATATYPE_SFIXED_POINT_8 for 4-bit and 2-bit
  // quantization
  if (IsQuantBitwidth(kQuantBitWidth4)) {
    QNN_LOG_DEBUG("4-bit Qunat, converting data to 8-bit for QNN.");
    const auto tensor_bytes_opt = TryGetTensorBytes();
    if (!tensor_bytes_opt.has_value()) {
      QNN_LOG_ERROR("4-bit tensor byte size overflows size_t.");
      std::abort();
    }
    const size_t tensor_bytes = *tensor_bytes_opt;
    const size_t required_packed_bytes =
        tensor_bytes / 2 + (tensor_bytes % 2 != 0 ? 1 : 0);
    if (bytes < required_packed_bytes ||
        required_packed_bytes > std::numeric_limits<std::uint32_t>::max() / 2 ||
        (required_packed_bytes > 0 && data == nullptr)) {
      QNN_LOG_ERROR(
          "Invalid 4-bit packed buffer size (%u bytes, required %zu bytes).",
          bytes, required_packed_bytes);
      std::abort();
    }
    if (tensor_bytes == 0) {
      SetDataBy(0, nullptr, /*copy_data=*/true);
    } else {
      auto int8_data = UnpackInt4Data(data, required_packed_bytes);
      // Set copy_data to true to prevent loss of int8_data.
      SetDataBy(static_cast<std::uint32_t>(int8_data.size()), int8_data.data(),
                true);
    }
  } else if (IsQuantBitwidth(kQuantBitWidth2)) {
    QNN_LOG_DEBUG("2-bit Qunat, converting data to 8-bit for QNN.");
    const auto tensor_bytes_opt = TryGetTensorBytes();
    if (!tensor_bytes_opt.has_value()) {
      QNN_LOG_ERROR("2-bit tensor byte size overflows size_t.");
      std::abort();
    }
    const size_t tensor_bytes = *tensor_bytes_opt;
    const size_t required_packed_bytes =
        tensor_bytes / 4 + (tensor_bytes % 4 != 0 ? 1 : 0);
    if (bytes < required_packed_bytes ||
        required_packed_bytes > std::numeric_limits<std::uint32_t>::max() / 4 ||
        (required_packed_bytes > 0 && data == nullptr)) {
      QNN_LOG_ERROR(
          "Invalid 2-bit packed buffer size (%u bytes, required %zu bytes).",
          bytes, required_packed_bytes);
      std::abort();
    }
    if (tensor_bytes == 0) {
      SetDataBy(0, nullptr, /*copy_data=*/true);
    } else {
      auto int8_data = UnpackInt2Data(data, required_packed_bytes);
      SetDataBy(static_cast<std::uint32_t>(int8_data.size()), int8_data.data(),
                true);
    }
  } else {
    SetDataBy(bytes, data, copy_data);
  }
}

TensorWrapper::TensorWrapper(const TensorWrapper& other)
    : qnn_tensor_{other.qnn_tensor_},
      name_{other.name_},
      dimensions_{other.dimensions_},
      quantize_params_{other.quantize_params_},
      owned_data_{other.owned_data_} {
  qnn_tensor_.v2.name = name_.c_str();
  qnn_tensor_.v2.dimensions = dimensions_.data();
  if (!owned_data_.empty()) {
    qnn_tensor_.v2.clientBuf.data = owned_data_.data();
  }
  UpdateQnnQuantParams();
}

TensorWrapper::TensorWrapper(TensorWrapper&& other)
    : qnn_tensor_{other.qnn_tensor_},
      name_{std::move(other.name_)},
      dimensions_{std::move(other.dimensions_)},
      quantize_params_{std::move(other.quantize_params_)},
      owned_data_{std::move(other.owned_data_)} {
  qnn_tensor_.v2.name = name_.c_str();
  qnn_tensor_.v2.dimensions = dimensions_.data();
  if (!owned_data_.empty()) {
    qnn_tensor_.v2.clientBuf.data = owned_data_.data();
  }
  UpdateQnnQuantParams();
}

TensorWrapper::~TensorWrapper() = default;

std::uint32_t TensorWrapper::GetDimension(size_t index) const {
  return dimensions_[index];
}

Qnn_DataType_t TensorWrapper::GetDataType() const {
  return qnn_tensor_.v2.dataType;
}

bool TensorWrapper::operator==(const TensorWrapper& other) const {
  // Compare the address.
  if (this == &other) {
    return true;
  }
  // Compare the name.
  if (!miscs::IsStrEq(qnn_tensor_.v2.name, other.qnn_tensor_.v2.name))
    return false;
  // Compare the value.
  if (qnn_tensor_.version != other.qnn_tensor_.version) return false;
  if (qnn_tensor_.v2.type != other.qnn_tensor_.v2.type) return false;
  if (qnn_tensor_.v2.dataFormat != other.qnn_tensor_.v2.dataFormat)
    return false;
  if (qnn_tensor_.v2.dataType != other.qnn_tensor_.v2.dataType) return false;
  if (qnn_tensor_.v2.rank != other.qnn_tensor_.v2.rank) return false;
  if (!std::equal(qnn_tensor_.v2.dimensions,
                  qnn_tensor_.v2.dimensions + qnn_tensor_.v2.rank,
                  other.qnn_tensor_.v2.dimensions))
    return false;
  if (qnn_tensor_.v2.memType != other.qnn_tensor_.v2.memType) return false;
  if (qnn_tensor_.v2.clientBuf.dataSize !=
      other.qnn_tensor_.v2.clientBuf.dataSize)
    return false;
  // Since the clientBuf may store different data types (e.g., float,
  // int32_t), and type-aware comparison could fail or misinterpret
  // padding/alignment, compare client buffer contents byte-by-byte to
  // ensure we have an exact match.
  if (std::memcmp(qnn_tensor_.v2.clientBuf.data,
                  other.qnn_tensor_.v2.clientBuf.data,
                  qnn_tensor_.v2.clientBuf.dataSize) != 0)
    return false;

  // Compare quantize params
  return quantize_params_ == other.quantize_params_;
}

void TensorWrapper::CloneTo(Qnn_Tensor_t& dst) const { dst = qnn_tensor_; }

std::uint32_t TensorWrapper::GetRank() const { return qnn_tensor_.v2.rank; }

Qnn_TensorType_t TensorWrapper::GetTensorType() const {
  return qnn_tensor_.v2.type;
}

std::uint32_t TensorWrapper::GetTensorNumElements() const {
  return GetDimensions().empty()
             ? 0
             : std::accumulate(GetDimensions().begin(), GetDimensions().end(),
                               1, std::multiplies<>());
}

std::optional<size_t> TensorWrapper::TryGetTensorBytes() const {
  if (dimensions_.empty()) {
    return 0;
  }
  size_t bytes = GetDataTypeSize(GetDataType());
  if (bytes == 0) {
    return 0;
  }
  for (const std::uint32_t dim : dimensions_) {
    if (dim == 0) {
      return 0;
    }
    if (dim > std::numeric_limits<size_t>::max() / bytes) {
      return std::nullopt;
    }
    bytes *= dim;
  }
  return bytes;
}

size_t TensorWrapper::GetTensorBytes() const {
  const auto bytes = TryGetTensorBytes();
  if (!bytes.has_value()) {
    QNN_LOG_ERROR("Tensor byte size overflows size_t.");
    return 0;
  }
  return *bytes;
}

bool TensorWrapper::IsPerTensorQuantWithOffsetDiff(
    const TensorWrapper& rhs) const {
  const auto& lhs_quant = qnn_tensor_.v2.quantizeParams;
  const auto& rhs_quant = rhs.qnn_tensor_.v2.quantizeParams;

  if (lhs_quant.encodingDefinition != QNN_DEFINITION_DEFINED ||
      rhs_quant.encodingDefinition != QNN_DEFINITION_DEFINED) {
    return false;
  }

  if (lhs_quant.quantizationEncoding !=
          QNN_QUANTIZATION_ENCODING_SCALE_OFFSET ||
      rhs_quant.quantizationEncoding !=
          QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
    return false;
  }

  const auto lhs_scale = lhs_quant.scaleOffsetEncoding.scale;
  const auto lhs_offset = lhs_quant.scaleOffsetEncoding.offset;
  const auto rhs_scale = rhs_quant.scaleOffsetEncoding.scale;
  const auto rhs_offset = rhs_quant.scaleOffsetEncoding.offset;
  if ((GetDataType() == QNN_DATATYPE_SFIXED_POINT_8 &&
       rhs.GetDataType() == QNN_DATATYPE_UFIXED_POINT_8) ||
      (GetDataType() == QNN_DATATYPE_UFIXED_POINT_8 &&
       rhs.GetDataType() == QNN_DATATYPE_SFIXED_POINT_8)) {
    constexpr int kSUFixed8OffsetDiff = 128;
    if (std::fabs(lhs_scale - rhs_scale) <
            std::numeric_limits<float>::epsilon() &&
        std::abs(lhs_offset - rhs_offset) == kSUFixed8OffsetDiff) {
      return true;
    }
  } else if ((GetDataType() == QNN_DATATYPE_SFIXED_POINT_16 &&
              rhs.GetDataType() == QNN_DATATYPE_UFIXED_POINT_16) ||
             (GetDataType() == QNN_DATATYPE_UFIXED_POINT_16 &&
              rhs.GetDataType() == QNN_DATATYPE_SFIXED_POINT_16)) {
    if (std::fabs(lhs_scale - rhs_scale) <
            std::numeric_limits<float>::epsilon() &&
        std::abs(lhs_offset - rhs_offset) == kSUFixed16OffsetDiff) {
      return true;
    }
  }
  return false;
}

void TensorWrapper::SetDataBy(std::uint32_t bytes, const void* data,
                              bool copy_data) {
  const auto tensor_bytes_opt = TryGetTensorBytes();
  if (!tensor_bytes_opt.has_value()) {
    QNN_LOG_ERROR("Tensor byte size overflows size_t; refusing SetDataBy.");
    std::abort();
  }
  const size_t tensor_bytes = *tensor_bytes_opt;
  if (bytes < tensor_bytes) {
    QNN_LOG_ERROR(
        "Buffer size (%u) is smaller than tensor byte size (%zu); refusing to "
        "read past buffer.",
        bytes, tensor_bytes);
    std::abort();
  }
  if (bytes > tensor_bytes) {
    QNN_LOG_WARNING(
        "Bytes: %u > GetTensorBytes(): %zu, clamping to GetTensorBytes().",
        bytes, tensor_bytes);
    bytes = static_cast<std::uint32_t>(tensor_bytes);
  }
  if (bytes > 0 && data == nullptr) {
    QNN_LOG_ERROR("Null data pointer with non-zero byte size (%u).", bytes);
    std::abort();
  }
  if (copy_data) {
    owned_data_.resize(bytes);
    if (bytes > 0) {
      std::memcpy(owned_data_.data(), reinterpret_cast<const char*>(data),
                  bytes);
    }
    qnn_tensor_.v2.clientBuf.dataSize = owned_data_.size();
    qnn_tensor_.v2.clientBuf.data =
        owned_data_.empty() ? nullptr : owned_data_.data();
  } else {
    qnn_tensor_.v2.clientBuf.dataSize = bytes;
    qnn_tensor_.v2.clientBuf.data =
        bytes > 0 ? const_cast<void*>(data) : nullptr;
  }
}

TensorWrapper::TensorWrapper(const Qnn_Tensor_t& qnn_tensor)
    : qnn_tensor_{qnn_tensor} {
  if (qnn_tensor_.version == QNN_TENSOR_VERSION_1) {
    name_ = qnn_tensor_.v1.name;
    qnn_tensor_.v1.name = name_.data();
    dimensions_.reserve(qnn_tensor_.v1.rank);
    std::copy(
        qnn_tensor_.v1.dimensions,
        qnn_tensor_.v1.dimensions + qnn_tensor_.v1.rank,
        std::back_insert_iterator<std::vector<std::uint32_t>>(dimensions_));
    qnn_tensor_.v1.dimensions = dimensions_.data();
    if (const auto& quant_params = qnn_tensor_.v1.quantizeParams;
        quant_params.encodingDefinition == QNN_DEFINITION_DEFINED) {
      if (quant_params.quantizationEncoding ==
          QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        quantize_params_.emplace<ScaleOffsetQuantizeParamsWrapper>(
            quant_params.scaleOffsetEncoding);
      } else if (quant_params.quantizationEncoding ==
                 QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
        quantize_params_.emplace<AxisScaleOffsetQuantizeParamsWrapper>(
            quant_params.axisScaleOffsetEncoding);
      } else {
        QNN_LOG_ERROR("Unsupported quantization encoding: %d",
                      quant_params.quantizationEncoding);
      }
    }
    UpdateQnnQuantParams();
  } else if (qnn_tensor_.version == Qnn_TensorVersion_t::QNN_TENSOR_VERSION_2) {
    // TODO: support v2 only
    name_ = qnn_tensor_.v2.name;
    qnn_tensor_.v2.name = name_.data();
    dimensions_.reserve(qnn_tensor_.v2.rank);
    std::copy(
        qnn_tensor_.v2.dimensions,
        qnn_tensor_.v2.dimensions + qnn_tensor_.v2.rank,
        std::back_insert_iterator<std::vector<std::uint32_t>>(dimensions_));
    qnn_tensor_.v2.dimensions = dimensions_.data();
    if (const auto& quant_params = qnn_tensor_.v2.quantizeParams;
        quant_params.encodingDefinition == QNN_DEFINITION_DEFINED) {
      if (quant_params.quantizationEncoding ==
          QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        quantize_params_.emplace<ScaleOffsetQuantizeParamsWrapper>(
            quant_params.scaleOffsetEncoding);
      } else if (quant_params.quantizationEncoding ==
                 QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
        quantize_params_.emplace<AxisScaleOffsetQuantizeParamsWrapper>(
            quant_params.axisScaleOffsetEncoding);
      } else {
        QNN_LOG_ERROR("Unsupported quantization encoding: %d",
                      quant_params.quantizationEncoding);
      }
    }
    std::visit(
        [this](auto&& quantize_params) -> void {
          quantize_params.CloneTo(qnn_tensor_.v2.quantizeParams);
        },
        quantize_params_);
  } else {
    // TODO: tensor.v3
  }
}

bool TensorWrapper::IsQuantBitwidth(std::uint32_t bitwidth) const {
  if (const auto* wrapper =
          std::get_if<BwScaleOffsetQuantizeParamsWrapper>(&quantize_params_)) {
    return wrapper->GetBitwidth() == bitwidth;

  } else if (const auto* wrapper =
                 std::get_if<BwAxisScaleOffsetQuantizeParamsWrapper>(
                     &quantize_params_)) {
    return wrapper->GetBitwidth() == bitwidth;
  } else if (const auto* wrapper =
                 std::get_if<BwFloatBlockQuantizeParamsWrapper>(
                     &quantize_params_)) {
    return wrapper->GetBitwidth() == bitwidth;
  }
  return false;
}

void TensorWrapper::SetQuantBitwidth(std::uint32_t bitwidth) {
  if (auto* wrapper =
          std::get_if<BwScaleOffsetQuantizeParamsWrapper>(&quantize_params_)) {
    wrapper->SetBitwidth(bitwidth);

  } else if (auto* wrapper =
                 std::get_if<BwAxisScaleOffsetQuantizeParamsWrapper>(
                     &quantize_params_)) {
    wrapper->SetBitwidth(bitwidth);
  } else if (auto* wrapper = std::get_if<BwFloatBlockQuantizeParamsWrapper>(
                 &quantize_params_)) {
    wrapper->SetBitwidth(bitwidth);
  } else {
    QNN_LOG_WARNING(
        "Cannot update bitwidth for non bitwidth-based quantization.");
    return;
  }

  UpdateQnnQuantParams();
}

void TensorWrapper::ConvertFromQuantI16ToQuantU16() {
  auto* p =
      std::get_if<::qnn::ScaleOffsetQuantizeParamsWrapper>(&quantize_params_);
  if (IsTensorStatic() || !IsQuantI16() || !p) {
    QNN_LOG_WARNING("Cannot convert %s to UINT16.", GetName().data());
    return;
  }

  // Signed and unsigned 16-bit differ only by where zero sits.
  quantize_params_ = ::qnn::ScaleOffsetQuantizeParamsWrapper(
      p->GetScale(), p->GetZeroPoint() + kSUFixed16OffsetDiff);
  qnn_tensor_.v2.dataType = QNN_DATATYPE_UFIXED_POINT_16;
  UpdateQnnQuantParams();
  QNN_LOG_INFO("Convert %s to UINT16.", GetName().data());
}

std::string TensorWrapper::ToString() const {
  std::ostringstream out;
  out << "name=\"" << GetName()
      << "\" dtype=" << QnnDataTypeName(GetDataType());
  out << " dims=[";
  for (size_t i = 0; i < dimensions_.size(); ++i) {
    out << (i == 0 ? "" : ",") << dimensions_[i];
  }
  out << "]";
  // Quantization kind, stated factually without diagnosing any failure.
  if (IsPerChannelQuant()) {
    out << " per-channel-quant";
  } else if (IsPerTensorQuant()) {
    out << " per-tensor-quant";
  } else if (std::holds_alternative<BwFloatBlockQuantizeParamsWrapper>(
                 quantize_params_)) {
    out << " block-quant";
  } else if (IsQuant()) {
    out << " quant";
  } else {
    out << " (no quantization)";
  }
  return out.str();
}
}  // namespace qnn
