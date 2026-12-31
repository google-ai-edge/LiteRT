// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/builders/pad_op_builder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>

#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "QnnOpDef.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt

namespace qnn {

namespace {

constexpr size_t kInputIndex = 0;
constexpr size_t kPadAmountIndex = 1;
constexpr size_t kPadConstValueIndex = 2;
constexpr size_t kOutputIndex = 0;

template <typename T>
std::optional<std::int32_t> ReadPadConstValueAsInt32(
    const TensorWrapper& tensor) {
  const auto pad_const_data = tensor.GetTensorData<T>();
  if (!pad_const_data.has_value()) {
    QNN_LOG_ERROR("Failed to get pad const value data.");
    return std::nullopt;
  }
  return static_cast<std::int32_t>(pad_const_data.value()[0]);
}

std::optional<std::int32_t> GetQuantizedPadConstValue(
    const TensorWrapper& input_tensor, const TensorWrapper& const_tensor) {
  if (input_tensor.GetDataType() != const_tensor.GetDataType()) {
    QNN_LOG_ERROR(
        "Pad const value tensor data type %d does not match input tensor data "
        "type %d.",
        const_tensor.GetDataType(), input_tensor.GetDataType());
    return std::nullopt;
  }

  switch (input_tensor.GetDataType()) {
    case QNN_DATATYPE_SFIXED_POINT_8:
      return ReadPadConstValueAsInt32<std::int8_t>(const_tensor);
    case QNN_DATATYPE_UFIXED_POINT_8:
      return ReadPadConstValueAsInt32<std::uint8_t>(const_tensor);
    default:
      QNN_LOG_ERROR("Unsupported quantized pad tensor data type %d.",
                    input_tensor.GetDataType());
      return std::nullopt;
  }
}

bool ShouldDecomposeHtpQuantI8RightPad(
    const TensorWrapper& input_tensor, const TensorWrapper& pad_amount_tensor,
    const std::uint32_t scheme_value, const BackendType backend_type,
    const std::optional<std::int32_t> pad_const_value) {
  if (backend_type != BackendType::kHtpBackend ||
      scheme_value != QNN_OP_PAD_SCHEME_CONSTANT || !input_tensor.IsQuantI8() ||
      !input_tensor.IsPerTensorQuant() || !pad_const_value.has_value()) {
    return false;
  }
  if (*pad_const_value < std::numeric_limits<std::int8_t>::min() ||
      *pad_const_value > std::numeric_limits<std::int8_t>::max()) {
    return false;
  }

  const auto& input_dims = input_tensor.GetDimensions();
  const size_t rank = input_dims.size();
  if (rank < 2 || std::any_of(input_dims.begin(), input_dims.end(),
                              [](const std::uint32_t d) { return d == 0; })) {
    return false;
  }

  const auto pad_data = pad_amount_tensor.GetTensorData<std::uint32_t>();
  if (!pad_data.has_value() || pad_data->size() != rank * 2) {
    return false;
  }

  const std::uint32_t pad_before_last = (*pad_data)[2 * (rank - 1)];
  const std::uint32_t pad_after_last = (*pad_data)[2 * (rank - 1) + 1];
  if (pad_before_last != 0 || pad_after_last == 0) {
    return false;
  }

  for (size_t d = 0; d + 1 < rank; ++d) {
    if ((*pad_data)[2 * d] > 0 || (*pad_data)[2 * d + 1] > 0) {
      return true;
    }
  }
  return false;
}

std::vector<OpWrapper> BuildHtpQuantI8RightPadOps(
    TensorPool& tensor_pool, TensorWrapper& input_tensor,
    const TensorWrapper& pad_amount_tensor, TensorWrapper& output_tensor,
    const std::int32_t pad_const_value) {
  std::vector<OpWrapper> res;
  const auto& input_dims = input_tensor.GetDimensions();
  const size_t rank = input_dims.size();
  const auto pad_data = pad_amount_tensor.GetTensorData<std::uint32_t>();
  const std::uint32_t pad_after_last = (*pad_data)[2 * (rank - 1) + 1];

  // Work around an HTP SFIXED_POINT_8 constant Pad bug where padding both a
  // non-last dimension and only the trailing side of the last dimension
  // (pad_before == 0 && pad_after > 0) corrupts the trailing padded elements on
  // existing interior rows. Decompose into Tile + Concat along the last
  // dimension followed by Pad on the non-last dimensions.
  const std::vector<std::uint32_t> scalar_dims(rank, 1);
  const auto const_val_i8 = static_cast<std::int8_t>(pad_const_value);
  auto& const_scalar_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, input_tensor.GetQuantParams(), scalar_dims,
      sizeof(const_val_i8), &const_val_i8);

  std::vector<std::uint32_t> fill_dims = input_dims;
  fill_dims.back() = pad_after_last;
  auto& multiples_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, {}, {static_cast<std::uint32_t>(rank)},
      static_cast<std::uint32_t>(fill_dims.size() * sizeof(std::uint32_t)),
      fill_dims.data());
  auto& fill_tensor =
      tensor_pool.CloneNativeTensorFrom(input_tensor, fill_dims);

  OpWrapper& tile_op = CreateOpWrapper(res, QNN_OP_TILE);
  tile_op.AddInputTensor(const_scalar_tensor);
  tile_op.AddOutputTensor(fill_tensor);
  tile_op.AddTensorParam(QNN_OP_TILE_PARAM_MULTIPLES, multiples_tensor);

  std::vector<std::uint32_t> concat_dims = input_dims;
  concat_dims.back() += pad_after_last;
  auto& concat_out_tensor =
      tensor_pool.CloneNativeTensorFrom(input_tensor, concat_dims);

  OpWrapper& concat_op = CreateOpWrapper(res, QNN_OP_CONCAT);
  concat_op.AddInputTensor(input_tensor);
  concat_op.AddInputTensor(fill_tensor);
  concat_op.AddOutputTensor(concat_out_tensor);
  concat_op.AddScalarParam<std::uint32_t>(
      QNN_OP_CONCAT_PARAM_AXIS, static_cast<std::uint32_t>(rank - 1));

  std::vector<std::uint32_t> non_last_pad_data(pad_data->begin(),
                                               pad_data->end());
  non_last_pad_data[2 * (rank - 1)] = 0;
  non_last_pad_data[2 * (rank - 1) + 1] = 0;
  auto& non_last_pad_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, {}, {static_cast<std::uint32_t>(rank), 2},
      static_cast<std::uint32_t>(non_last_pad_data.size() *
                                 sizeof(std::uint32_t)),
      non_last_pad_data.data());

  OpWrapper& pad_op = CreateOpWrapper(res, QNN_OP_PAD);
  pad_op.AddInputTensor(concat_out_tensor);
  pad_op.AddOutputTensor(output_tensor);
  pad_op.AddScalarParam<std::uint32_t>(QNN_OP_PAD_PARAM_SCHEME,
                                       QNN_OP_PAD_SCHEME_CONSTANT);
  pad_op.AddTensorParam(QNN_OP_PAD_PARAM_PAD_AMOUNT, non_last_pad_tensor);
  pad_op.AddScalarParam<std::int32_t>(QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE,
                                      pad_const_value);

  return res;
}

}  // namespace

std::vector<OpWrapper> BuildPadOp(TensorPool& tensor_pool,
                                  const std::vector<TensorWrapperRef>& inputs,
                                  const std::vector<TensorWrapperRef>& outputs,
                                  const std::uint32_t scheme_value,
                                  BackendType backend_type) {
  std::vector<OpWrapper> res;
  // TFLite Pad has input and padding tensors; PadV2 adds a third scalar
  // constant-value tensor.
  if (inputs.size() < kPadAmountIndex + 1 || outputs.empty()) {
    QNN_LOG_ERROR("Invalid number of inputs or outputs for Pad op.");
    return res;
  }

  TensorWrapper& pad_tensor = inputs[kPadAmountIndex];
  if (!pad_tensor.IsTensorStatic()) {
    QNN_LOG_ERROR("QNN only support static pad amount tensor.")
    return res;
  }

  auto* converted_pad_tensor =
      tensor_pool.ConvertStaticTensorFrom<std::uint32_t>(pad_tensor);
  if (converted_pad_tensor == nullptr) {
    QNN_LOG_ERROR("Failed to convert uint32 pad amount tensor.")
    return res;
  }

  TensorWrapper& input_tensor = inputs[kInputIndex];
  if (input_tensor.IsQuantI8() || input_tensor.IsQuantU8() ||
      input_tensor.IsQuantI16() || input_tensor.IsQuantU16()) {
    std::optional<std::int32_t> pad_const_value;
    if (inputs.size() >= kPadConstValueIndex + 1) {
      pad_const_value =
          GetQuantizedPadConstValue(input_tensor, inputs[kPadConstValueIndex]);
      if (!pad_const_value.has_value()) {
        return {};
      }
    } else if (backend_type == BackendType::kHtpBackend) {
      // TODO: Remove this workaround after the HTP backend correctly handles
      // omitted pad constant values.
      const auto* quant_params = std::get_if<ScaleOffsetQuantizeParamsWrapper>(
          &input_tensor.GetQuantParams());
      if (quant_params == nullptr) {
        QNN_LOG_ERROR("Unsupported quantization parameters for Pad op.");
        return {};
      }
      // Quantized encoding of real zero is the input tensor's zero point.
      pad_const_value = quant_params->GetZeroPoint();
    }

    if (ShouldDecomposeHtpQuantI8RightPad(input_tensor, *converted_pad_tensor,
                                          scheme_value, backend_type,
                                          pad_const_value)) {
      return BuildHtpQuantI8RightPadOps(tensor_pool, input_tensor,
                                        *converted_pad_tensor,
                                        outputs[kOutputIndex],
                                        *pad_const_value);
    }

    OpWrapper& pad_op = CreateOpWrapper(res, QNN_OP_PAD);
    pad_op.AddInputTensor(input_tensor);
    pad_op.AddOutputTensor(outputs[kOutputIndex]);
    pad_op.AddScalarParam<std::uint32_t>(QNN_OP_PAD_PARAM_SCHEME, scheme_value);
    pad_op.AddTensorParam(QNN_OP_PAD_PARAM_PAD_AMOUNT, *converted_pad_tensor);
    if (pad_const_value.has_value()) {
      if (backend_type == BackendType::kLpaiBackend) {
        const auto* quant_params =
            std::get_if<ScaleOffsetQuantizeParamsWrapper>(
                &input_tensor.GetQuantParams());
        if (quant_params == nullptr) {
          QNN_LOG_ERROR("Unsupported quantization parameters for Pad op.");
          return {};
        }
        // LPAI rejects INT_32 for pad_constant_value and expects FLOAT_32.
        const float float_pad_const_value =
            quant_params->GetScale() *
            (*pad_const_value - quant_params->GetZeroPoint());
        pad_op.AddScalarParam<float>(QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE,
                                     float_pad_const_value);
      } else {
        pad_op.AddScalarParam<std::int32_t>(
            QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE, *pad_const_value);
      }
    }
    return res;
  }

  OpWrapper& pad_op = CreateOpWrapper(res, QNN_OP_PAD);
  pad_op.AddInputTensor(input_tensor);
  pad_op.AddOutputTensor(outputs[kOutputIndex]);
  pad_op.AddScalarParam<std::uint32_t>(QNN_OP_PAD_PARAM_SCHEME, scheme_value);
  pad_op.AddTensorParam(QNN_OP_PAD_PARAM_PAD_AMOUNT, *converted_pad_tensor);

  if (input_tensor.IsF16() || input_tensor.IsF32()) {
    if (inputs.size() >= kPadConstValueIndex + 1) {
      const auto pad_const_data =
          inputs[kPadConstValueIndex].get().GetTensorData<float>();
      if (!pad_const_data.has_value()) {
        QNN_LOG_ERROR("Failed to get pad const value data.");
        return {};
      }
      // TODO(jiunkaiy): Remove this magic number (-65472) after HTP resolves
      // accuracy issues.
      const float pad_const_value =
          std::max(pad_const_data.value()[0], -65472.f);
      pad_op.AddScalarParam<float>(QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE,
                                   pad_const_value);
    } else if (backend_type == BackendType::kHtpBackend) {
      // TODO: Remove this workaround after the HTP backend correctly handles
      // omitted pad constant values.
      pad_op.AddScalarParam<float>(QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE, 0.0f);
    }
  } else {
    QNN_LOG_ERROR("Unsupported input tensor type.")
    return {};
  }

  return res;
}

std::vector<OpWrapper> BuildConstantPadOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, BackendType backend_type) {
  return BuildPadOp(tensor_pool, inputs, outputs, QNN_OP_PAD_SCHEME_CONSTANT,
                    backend_type);
}

std::vector<OpWrapper> BuildMirrorPadOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, std::uint32_t mode,
    BackendType backend_type) {
  std::uint32_t scheme_value = QNN_OP_PAD_SCHEME_CONSTANT;
  // get scheme if mirror pad
  switch (static_cast<MirrorPadMode>(mode)) {
    case MirrorPadMode::REFLECT:
      scheme_value = QNN_OP_PAD_SCHEME_MIRROR_REFLECT;
      break;
    case MirrorPadMode::SYMMETRIC:
      scheme_value = QNN_OP_PAD_SCHEME_MIRROR_SYMMETRIC;
      break;
    default:
      QNN_LOG_ERROR(
          "QNN only support reflect and symmetric mode for mirror pad op.")
      return {};
  }
  return BuildPadOp(tensor_pool, inputs, outputs, scheme_value, backend_type);
}

}  // namespace qnn
