// Copyright (c) Qualcomm Innovation Center, Inc.
// All Rights Reserved.
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include "absl/types/span.h"  // from @com_google_absl

namespace qnn {

bool UndefinedQuantizeParamsWrapper::operator==(
    const UndefinedQuantizeParamsWrapper& other) const {
  return qnn_quantize_param_.encodingDefinition ==
             other.qnn_quantize_param_.encodingDefinition &&
         qnn_quantize_param_.quantizationEncoding ==
             other.qnn_quantize_param_.quantizationEncoding;
}

void UndefinedQuantizeParamsWrapper::CloneTo(Qnn_QuantizeParams_t& dst) {
  dst = qnn_quantize_param_;
}

ScaleOffsetQuantizeParamsWrapper::ScaleOffsetQuantizeParamsWrapper(
    const float scale, const std::int32_t zero_point) {
  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
  qnn_quantize_param_.scaleOffsetEncoding.scale = scale;
  qnn_quantize_param_.scaleOffsetEncoding.offset = -1 * zero_point;
}

ScaleOffsetQuantizeParamsWrapper::ScaleOffsetQuantizeParamsWrapper(
    const Qnn_ScaleOffset_t& scale_offset) {
  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
  qnn_quantize_param_.scaleOffsetEncoding = scale_offset;
}

bool ScaleOffsetQuantizeParamsWrapper::operator==(
    const ScaleOffsetQuantizeParamsWrapper& other) const {
  return qnn_quantize_param_.encodingDefinition ==
             other.qnn_quantize_param_.encodingDefinition &&
         qnn_quantize_param_.quantizationEncoding ==
             other.qnn_quantize_param_.quantizationEncoding &&
         qnn_quantize_param_.scaleOffsetEncoding.scale ==
             other.qnn_quantize_param_.scaleOffsetEncoding.scale &&
         qnn_quantize_param_.scaleOffsetEncoding.offset ==
             other.qnn_quantize_param_.scaleOffsetEncoding.offset;
}

void ScaleOffsetQuantizeParamsWrapper::CloneTo(Qnn_QuantizeParams_t& dst) {
  dst = qnn_quantize_param_;
}

AxisScaleOffsetQuantizeParamsWrapper::AxisScaleOffsetQuantizeParamsWrapper(
    std::int32_t axis, absl::Span<const float> scales,
    absl::Span<const std::int32_t> zero_points)
    : scale_offsets_(scales.size()) {
  assert(scales.size() == zero_points.size());
  for (size_t i = 0; i < scale_offsets_.size(); ++i) {
    scale_offsets_[i].scale = scales[i];
    scale_offsets_[i].offset = -1 * zero_points[i];
  }

  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET;
  qnn_quantize_param_.axisScaleOffsetEncoding.axis = axis;
  qnn_quantize_param_.axisScaleOffsetEncoding.numScaleOffsets =
      scale_offsets_.size();
  qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset =
      scale_offsets_.data();
}

AxisScaleOffsetQuantizeParamsWrapper::AxisScaleOffsetQuantizeParamsWrapper(
    std::int32_t axis, std::uint32_t num_scale_offsets, float scale,
    std::int32_t zero_point)
    : scale_offsets_(num_scale_offsets) {
  const auto offset = -zero_point;
  for (auto& scale_offset : scale_offsets_) {
    scale_offset.scale = scale;
    scale_offset.offset = offset;
  }

  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET;
  qnn_quantize_param_.axisScaleOffsetEncoding.axis = axis;
  qnn_quantize_param_.axisScaleOffsetEncoding.numScaleOffsets =
      scale_offsets_.size();
  qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset =
      scale_offsets_.data();
}

AxisScaleOffsetQuantizeParamsWrapper::AxisScaleOffsetQuantizeParamsWrapper(
    const Qnn_AxisScaleOffset_t& axis_scale_offset) {
  scale_offsets_.resize(axis_scale_offset.numScaleOffsets);
  for (size_t i = 0; i < scale_offsets_.size(); ++i) {
    scale_offsets_[i].scale = axis_scale_offset.scaleOffset[i].scale;
    scale_offsets_[i].offset = axis_scale_offset.scaleOffset[i].offset;
  }
  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET;
  qnn_quantize_param_.axisScaleOffsetEncoding.axis = axis_scale_offset.axis;
  qnn_quantize_param_.axisScaleOffsetEncoding.numScaleOffsets =
      scale_offsets_.size();
  qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset =
      scale_offsets_.data();
}

AxisScaleOffsetQuantizeParamsWrapper::AxisScaleOffsetQuantizeParamsWrapper(
    const AxisScaleOffsetQuantizeParamsWrapper& rhs)
    : scale_offsets_{rhs.scale_offsets_},
      qnn_quantize_param_{rhs.qnn_quantize_param_} {
  qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset =
      scale_offsets_.data();
}

AxisScaleOffsetQuantizeParamsWrapper&
AxisScaleOffsetQuantizeParamsWrapper::operator=(
    const AxisScaleOffsetQuantizeParamsWrapper& rhs) {
  if (this != &rhs) {
    scale_offsets_ = rhs.scale_offsets_;
    qnn_quantize_param_ = rhs.qnn_quantize_param_;
    qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset =
        scale_offsets_.data();
  }
  return *this;
}

AxisScaleOffsetQuantizeParamsWrapper::AxisScaleOffsetQuantizeParamsWrapper(
    AxisScaleOffsetQuantizeParamsWrapper&& rhs) noexcept
    : scale_offsets_{std::move(rhs.scale_offsets_)},
      qnn_quantize_param_{rhs.qnn_quantize_param_} {
  qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset =
      scale_offsets_.data();
  rhs.qnn_quantize_param_ = QNN_QUANTIZE_PARAMS_INIT;
}

bool AxisScaleOffsetQuantizeParamsWrapper::operator==(
    const AxisScaleOffsetQuantizeParamsWrapper& other) const {
  if (qnn_quantize_param_.encodingDefinition !=
      other.qnn_quantize_param_.encodingDefinition)
    return false;
  if (qnn_quantize_param_.quantizationEncoding !=
      other.qnn_quantize_param_.quantizationEncoding)
    return false;
  if (qnn_quantize_param_.axisScaleOffsetEncoding.axis !=
      other.qnn_quantize_param_.axisScaleOffsetEncoding.axis)
    return false;
  if (qnn_quantize_param_.axisScaleOffsetEncoding.numScaleOffsets !=
      other.qnn_quantize_param_.axisScaleOffsetEncoding.numScaleOffsets)
    return false;

  return std::equal(
      qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset,
      qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset +
          qnn_quantize_param_.axisScaleOffsetEncoding.numScaleOffsets,
      other.qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset,
      [](const Qnn_ScaleOffset_t& a, const Qnn_ScaleOffset_t& b) {
        return a.scale == b.scale && a.offset == b.offset;
      });
}

AxisScaleOffsetQuantizeParamsWrapper&
AxisScaleOffsetQuantizeParamsWrapper::operator=(
    AxisScaleOffsetQuantizeParamsWrapper&& rhs) noexcept {
  if (this != &rhs) {
    qnn_quantize_param_ = rhs.qnn_quantize_param_;
    scale_offsets_ = std::move(rhs.scale_offsets_);
    qnn_quantize_param_.axisScaleOffsetEncoding.scaleOffset =
        scale_offsets_.data();
    rhs.qnn_quantize_param_ = QNN_QUANTIZE_PARAMS_INIT;
  }
  return *this;
}

void AxisScaleOffsetQuantizeParamsWrapper::CloneTo(Qnn_QuantizeParams_t& dst) {
  dst = qnn_quantize_param_;
}

std::int32_t AxisScaleOffsetQuantizeParamsWrapper::GetAxis() const {
  return qnn_quantize_param_.axisScaleOffsetEncoding.axis;
}

void AxisScaleOffsetQuantizeParamsWrapper::SetAxis(const std::int32_t axis) {
  qnn_quantize_param_.axisScaleOffsetEncoding.axis = axis;
}

std::vector<float> AxisScaleOffsetQuantizeParamsWrapper::GetScales() const {
  std::vector<float> scales;
  scales.reserve(scale_offsets_.size());
  for (size_t i = 0; i < scale_offsets_.size(); ++i) {
    scales.emplace_back(scale_offsets_[i].scale);
  }
  return scales;
}

std::vector<std::int32_t> AxisScaleOffsetQuantizeParamsWrapper::GetZeroPoints()
    const {
  std::vector<std::int32_t> zero_points;
  zero_points.reserve(scale_offsets_.size());
  for (size_t i = 0; i < scale_offsets_.size(); ++i) {
    zero_points.emplace_back(-1 * scale_offsets_[i].offset);
  }
  return zero_points;
}

BwScaleOffsetQuantizeParamsWrapper::BwScaleOffsetQuantizeParamsWrapper(
    const std::uint32_t bitwidth, const float scale,
    const std::int32_t zero_point) {
  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET;
  qnn_quantize_param_.bwScaleOffsetEncoding.bitwidth = bitwidth;
  qnn_quantize_param_.bwScaleOffsetEncoding.scale = scale;
  qnn_quantize_param_.bwScaleOffsetEncoding.offset = -1 * zero_point;
}

bool BwScaleOffsetQuantizeParamsWrapper::operator==(
    const BwScaleOffsetQuantizeParamsWrapper& other) const {
  return qnn_quantize_param_.encodingDefinition ==
             other.qnn_quantize_param_.encodingDefinition &&
         qnn_quantize_param_.quantizationEncoding ==
             other.qnn_quantize_param_.quantizationEncoding &&
         qnn_quantize_param_.bwScaleOffsetEncoding.bitwidth ==
             other.qnn_quantize_param_.bwScaleOffsetEncoding.bitwidth &&
         qnn_quantize_param_.bwScaleOffsetEncoding.scale ==
             other.qnn_quantize_param_.bwScaleOffsetEncoding.scale &&
         qnn_quantize_param_.bwScaleOffsetEncoding.offset ==
             other.qnn_quantize_param_.bwScaleOffsetEncoding.offset;
}

void BwScaleOffsetQuantizeParamsWrapper::CloneTo(Qnn_QuantizeParams_t& dst) {
  dst = qnn_quantize_param_;
}

BwAxisScaleOffsetQuantizeParamsWrapper::BwAxisScaleOffsetQuantizeParamsWrapper(
    const std::uint32_t bitwidth, const std::int32_t axis,
    const absl::Span<const float> scales,
    const absl::Span<const std::int32_t> zero_points)
    : scales_(scales.size()), offsets_(zero_points.size()) {
  assert(scales.size() == zero_points.size());
  for (size_t i = 0; i < scales.size(); ++i) {
    scales_[i] = scales[i];
    offsets_[i] = -1 * zero_points[i];
  }
  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET;
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.bitwidth = bitwidth;
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.axis = axis;
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.numElements = scales_.size();
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales = scales_.data();
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets = offsets_.data();
}

BwAxisScaleOffsetQuantizeParamsWrapper::BwAxisScaleOffsetQuantizeParamsWrapper(
    const BwAxisScaleOffsetQuantizeParamsWrapper& rhs)
    : scales_{rhs.scales_},
      offsets_{rhs.offsets_},
      qnn_quantize_param_{rhs.qnn_quantize_param_} {
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales = scales_.data();
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets = offsets_.data();
}

BwAxisScaleOffsetQuantizeParamsWrapper&
BwAxisScaleOffsetQuantizeParamsWrapper::operator=(
    const BwAxisScaleOffsetQuantizeParamsWrapper& rhs) {
  if (this != &rhs) {
    scales_ = rhs.scales_;
    offsets_ = rhs.offsets_;
    qnn_quantize_param_ = rhs.qnn_quantize_param_;
    qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales = scales_.data();
    qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets = offsets_.data();
  }
  return *this;
}

BwAxisScaleOffsetQuantizeParamsWrapper::BwAxisScaleOffsetQuantizeParamsWrapper(
    BwAxisScaleOffsetQuantizeParamsWrapper&& rhs) noexcept
    : scales_{std::move(rhs.scales_)},
      offsets_{std::move(rhs.offsets_)},
      qnn_quantize_param_{rhs.qnn_quantize_param_} {
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales = scales_.data();
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets = offsets_.data();
  rhs.qnn_quantize_param_ = QNN_QUANTIZE_PARAMS_INIT;
}

BwAxisScaleOffsetQuantizeParamsWrapper&
BwAxisScaleOffsetQuantizeParamsWrapper::operator=(
    BwAxisScaleOffsetQuantizeParamsWrapper&& rhs) noexcept {
  if (this != &rhs) {
    qnn_quantize_param_ = rhs.qnn_quantize_param_;
    scales_ = std::move(rhs.scales_);
    offsets_ = std::move(rhs.offsets_);
    qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales = scales_.data();
    qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets = offsets_.data();
    rhs.qnn_quantize_param_ = QNN_QUANTIZE_PARAMS_INIT;
  }
  return *this;
}

bool BwAxisScaleOffsetQuantizeParamsWrapper::operator==(
    const BwAxisScaleOffsetQuantizeParamsWrapper& other) const {
  if (qnn_quantize_param_.encodingDefinition !=
      other.qnn_quantize_param_.encodingDefinition)
    return false;
  if (qnn_quantize_param_.quantizationEncoding !=
      other.qnn_quantize_param_.quantizationEncoding)
    return false;
  if (qnn_quantize_param_.bwAxisScaleOffsetEncoding.bitwidth !=
      other.qnn_quantize_param_.bwAxisScaleOffsetEncoding.bitwidth)
    return false;
  if (qnn_quantize_param_.bwAxisScaleOffsetEncoding.axis !=
      other.qnn_quantize_param_.bwAxisScaleOffsetEncoding.axis)
    return false;
  if (qnn_quantize_param_.bwAxisScaleOffsetEncoding.numElements !=
      other.qnn_quantize_param_.bwAxisScaleOffsetEncoding.numElements)
    return false;

  return std::equal(
             qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales,
             qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales +
                 qnn_quantize_param_.bwAxisScaleOffsetEncoding.numElements,
             other.qnn_quantize_param_.bwAxisScaleOffsetEncoding.scales) &&
         std::equal(
             qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets,
             qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets +
                 qnn_quantize_param_.bwAxisScaleOffsetEncoding.numElements,
             other.qnn_quantize_param_.bwAxisScaleOffsetEncoding.offsets);
}

void BwAxisScaleOffsetQuantizeParamsWrapper::CloneTo(
    Qnn_QuantizeParams_t& dst) {
  dst = qnn_quantize_param_;
}

std::int32_t BwAxisScaleOffsetQuantizeParamsWrapper::GetAxis() const {
  return qnn_quantize_param_.bwAxisScaleOffsetEncoding.axis;
}

void BwAxisScaleOffsetQuantizeParamsWrapper::SetAxis(const std::int32_t axis) {
  qnn_quantize_param_.bwAxisScaleOffsetEncoding.axis = axis;
}

BwFloatBlockQuantizeParamsWrapper::BwFloatBlockQuantizeParamsWrapper(
    const std::uint32_t bitwidth,
    const absl::Span<const std::uint32_t> block_sizes,
    const absl::Span<const float> scales,
    const absl::Span<const float> zero_points)
    : block_sizes_(block_sizes.begin(), block_sizes.end()),
      float_scale_offsets_(scales.size()) {
  if (!zero_points.empty() && scales.size() != zero_points.size()) {
    std::abort();
  }
  for (const std::uint32_t block_size : block_sizes_) {
    if (block_size == 0) {
      std::abort();
    }
  }
  for (size_t i = 0; i < scales.size(); ++i) {
    float_scale_offsets_[i].scale = scales[i];
    const float zp = zero_points.empty() ? 0.0f : zero_points[i];
    // QNN HTP dequantizes BW_FLOAT_BLOCK as (q + offset) * scale, so
    // offset = -zero_point (matching QAIRT converter and other QNN wrappers).
    float_scale_offsets_[i].offset = zp == 0.0f ? 0.0f : -1.0f * zp;
  }
  qnn_quantize_param_.encodingDefinition = QNN_DEFINITION_DEFINED;
  qnn_quantize_param_.quantizationEncoding =
      QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK;
  qnn_quantize_param_.bwFloatBlockEncoding.bitwidth = bitwidth;
  qnn_quantize_param_.bwFloatBlockEncoding.blockSize = block_sizes_.data();
  qnn_quantize_param_.bwFloatBlockEncoding.floatScaleOffset =
      float_scale_offsets_.data();
}

BwFloatBlockQuantizeParamsWrapper::BwFloatBlockQuantizeParamsWrapper(
    const BwFloatBlockQuantizeParamsWrapper& rhs)
    : block_sizes_{rhs.block_sizes_},
      float_scale_offsets_{rhs.float_scale_offsets_},
      qnn_quantize_param_{rhs.qnn_quantize_param_} {
  qnn_quantize_param_.bwFloatBlockEncoding.blockSize = block_sizes_.data();
  qnn_quantize_param_.bwFloatBlockEncoding.floatScaleOffset =
      float_scale_offsets_.data();
}

BwFloatBlockQuantizeParamsWrapper& BwFloatBlockQuantizeParamsWrapper::operator=(
    const BwFloatBlockQuantizeParamsWrapper& rhs) {
  if (this != &rhs) {
    block_sizes_ = rhs.block_sizes_;
    float_scale_offsets_ = rhs.float_scale_offsets_;
    qnn_quantize_param_ = rhs.qnn_quantize_param_;
    qnn_quantize_param_.bwFloatBlockEncoding.blockSize = block_sizes_.data();
    qnn_quantize_param_.bwFloatBlockEncoding.floatScaleOffset =
        float_scale_offsets_.data();
  }
  return *this;
}

BwFloatBlockQuantizeParamsWrapper::BwFloatBlockQuantizeParamsWrapper(
    BwFloatBlockQuantizeParamsWrapper&& rhs) noexcept
    : block_sizes_{std::move(rhs.block_sizes_)},
      float_scale_offsets_{std::move(rhs.float_scale_offsets_)},
      qnn_quantize_param_{rhs.qnn_quantize_param_} {
  qnn_quantize_param_.bwFloatBlockEncoding.blockSize = block_sizes_.data();
  qnn_quantize_param_.bwFloatBlockEncoding.floatScaleOffset =
      float_scale_offsets_.data();
  rhs.qnn_quantize_param_ = QNN_QUANTIZE_PARAMS_INIT;
}

BwFloatBlockQuantizeParamsWrapper& BwFloatBlockQuantizeParamsWrapper::operator=(
    BwFloatBlockQuantizeParamsWrapper&& rhs) noexcept {
  if (this != &rhs) {
    qnn_quantize_param_ = rhs.qnn_quantize_param_;
    block_sizes_ = std::move(rhs.block_sizes_);
    float_scale_offsets_ = std::move(rhs.float_scale_offsets_);
    qnn_quantize_param_.bwFloatBlockEncoding.blockSize = block_sizes_.data();
    qnn_quantize_param_.bwFloatBlockEncoding.floatScaleOffset =
        float_scale_offsets_.data();
    rhs.qnn_quantize_param_ = QNN_QUANTIZE_PARAMS_INIT;
  }
  return *this;
}

bool BwFloatBlockQuantizeParamsWrapper::operator==(
    const BwFloatBlockQuantizeParamsWrapper& other) const {
  if (qnn_quantize_param_.encodingDefinition !=
      other.qnn_quantize_param_.encodingDefinition) {
    return false;
  }
  if (qnn_quantize_param_.quantizationEncoding !=
      other.qnn_quantize_param_.quantizationEncoding) {
    return false;
  }
  if (qnn_quantize_param_.bwFloatBlockEncoding.bitwidth !=
      other.qnn_quantize_param_.bwFloatBlockEncoding.bitwidth) {
    return false;
  }
  if (block_sizes_ != other.block_sizes_) {
    return false;
  }
  if (float_scale_offsets_.size() != other.float_scale_offsets_.size()) {
    return false;
  }
  return std::equal(
      float_scale_offsets_.begin(), float_scale_offsets_.end(),
      other.float_scale_offsets_.begin(),
      [](const Qnn_FloatScaleOffset_t& a, const Qnn_FloatScaleOffset_t& b) {
        return a.scale == b.scale && a.offset == b.offset;
      });
}

void BwFloatBlockQuantizeParamsWrapper::CloneTo(Qnn_QuantizeParams_t& dst) {
  dst = qnn_quantize_param_;
}

}  // namespace qnn
