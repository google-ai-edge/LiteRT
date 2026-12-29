// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/qualcomm/core/builders/pad_op_builder.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/qnn_validation_test_utils.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/qnn_backend_test/test_utils.h"
#include "QnnOpDef.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt

namespace litert::qnn {
namespace {

class PadOpBuilderQnnModelTest : public QnnModelTest {};

INSTANTIATE_TEST_SUITE_P(, PadOpBuilderQnnModelTest, GetDefaultQnnModelParams(),
                         QnnTestPrinter);

constexpr std::uint32_t kInputHeight = 2;
constexpr std::uint32_t kInputWidth = 2;
constexpr std::uint32_t kOutputHeight = 4;
constexpr std::uint32_t kOutputWidth = 4;

std::vector<::qnn::OpWrapper> BuildFloatPadOp(::qnn::TensorPool& tensor_pool) {
  const std::vector<std::uint32_t> input_dims{1, kInputHeight, kInputWidth, 1};
  const std::vector<std::uint32_t> output_dims{1, kOutputHeight, kOutputWidth,
                                               1};
  const std::vector<std::uint32_t> pad_dims{4, 2};

  auto& input = tensor_pool.CreateInputTensorWithName(
      "in", QNN_DATATYPE_FLOAT_32, {}, input_dims);
  auto& output = tensor_pool.CreateOutputTensorWithName(
      "out", QNN_DATATYPE_FLOAT_32, {}, output_dims);

  const std::vector<std::uint32_t> pad_data = {0, 0, 1, 1, 1, 1, 0, 0};
  auto& pad_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, {}, pad_dims,
      pad_data.size() * sizeof(std::uint32_t), pad_data.data());

  return ::qnn::BuildConstantPadOp(tensor_pool, {input, pad_tensor}, {output},
                                   ::qnn::BackendType::kHtpBackend);
}

std::vector<::qnn::OpWrapper> BuildQuantizedPadDefaultOp(
    ::qnn::TensorPool& tensor_pool, ::qnn::BackendType backend_type) {
  const std::vector<std::uint32_t> input_dims{1, kInputHeight, kInputWidth, 1};
  const std::vector<std::uint32_t> output_dims{1, kOutputHeight, kOutputWidth,
                                               1};
  const std::vector<std::uint32_t> pad_dims{4, 2};
  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, 0.5f, 10};

  auto& input = tensor_pool.CreateInputTensorWithName(
      "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, input_dims);
  auto& output = tensor_pool.CreateOutputTensorWithName(
      "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, output_dims);

  const std::vector<std::uint32_t> pad_data = {0, 0, 1, 1, 1, 1, 0, 0};
  auto& pad_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, {}, pad_dims,
      pad_data.size() * sizeof(std::uint32_t), pad_data.data());

  return ::qnn::BuildConstantPadOp(tensor_pool, {input, pad_tensor}, {output},
                                   backend_type);
}

template <typename T>
std::vector<::qnn::OpWrapper> BuildQuantizedPadV2Op(
    ::qnn::TensorPool& tensor_pool, Qnn_DataType_t data_type, T const_value) {
  const std::vector<std::uint32_t> input_dims{1, kInputHeight, kInputWidth, 1};
  const std::vector<std::uint32_t> output_dims{1, kOutputHeight, kOutputWidth,
                                               1};
  const std::vector<std::uint32_t> pad_dims{4, 2};
  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, 0.25f, 0};

  auto& input = tensor_pool.CreateInputTensorWithName("in", data_type,
                                                     quant_params, input_dims);
  auto& output = tensor_pool.CreateOutputTensorWithName(
      "out", data_type, quant_params, output_dims);

  const std::vector<std::uint32_t> pad_data = {0, 0, 1, 1, 1, 1, 0, 0};
  auto& pad_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, {}, pad_dims,
      pad_data.size() * sizeof(std::uint32_t), pad_data.data());
  auto& const_tensor = tensor_pool.CreateStaticTensor(
      data_type, quant_params, {1}, sizeof(T), &const_value);

  return ::qnn::BuildConstantPadOp(tensor_pool,
                                   {input, pad_tensor, const_tensor}, {output},
                                   ::qnn::BackendType::kHtpBackend);
}

std::vector<::qnn::OpWrapper> BuildQuantizedPadV2MismatchedInt32ConstOp(
    ::qnn::TensorPool& tensor_pool, std::int32_t const_value) {
  const std::vector<std::uint32_t> input_dims{1, kInputHeight, kInputWidth, 1};
  const std::vector<std::uint32_t> output_dims{1, kOutputHeight, kOutputWidth,
                                               1};
  const std::vector<std::uint32_t> pad_dims{4, 2};
  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, 0.25f, 0};

  auto& input = tensor_pool.CreateInputTensorWithName(
      "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, input_dims);
  auto& output = tensor_pool.CreateOutputTensorWithName(
      "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, output_dims);

  const std::vector<std::uint32_t> pad_data = {0, 0, 1, 1, 1, 1, 0, 0};
  auto& pad_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, {}, pad_dims,
      pad_data.size() * sizeof(std::uint32_t), pad_data.data());
  auto& const_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_INT_32, {}, {1}, sizeof(std::int32_t), &const_value);

  return ::qnn::BuildConstantPadOp(tensor_pool,
                                   {input, pad_tensor, const_tensor}, {output},
                                   ::qnn::BackendType::kHtpBackend);
}

::testing::AssertionResult ValidateQnnPadModel(
    ::qnn::QnnModel& qnn_model, std::vector<::qnn::OpWrapper> ops) {
  if (ops.empty()) {
    return ::testing::AssertionFailure() << "Pad builder returned no ops";
  }

  qnn_model.MoveOpsToGraph(std::move(ops));
  if (!qnn_model.ValidateOpConfig()) {
    return ::testing::AssertionFailure()
           << "QNN rejected the Pad op configuration";
  }
  if (!qnn_model.Finalize()) {
    return ::testing::AssertionFailure() << "QNN failed to finalize Pad model";
  }

  return ::testing::AssertionSuccess();
}

std::optional<std::int32_t> GetPadConstantValue(const ::qnn::OpWrapper& op) {
  constexpr size_t kPadConstantValueScalarIndex = 1;
  const auto scalar_param = op.GetScalarParam(kPadConstantValueScalarIndex);
  if (!scalar_param.has_value()) {
    return std::nullopt;
  }

  Qnn_Param_t qnn_param = QNN_PARAM_INIT;
  scalar_param->CloneTo(qnn_param);
  if (qnn_param.name == nullptr ||
      std::string_view(qnn_param.name) !=
          QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE ||
      qnn_param.paramType != QNN_PARAMTYPE_SCALAR ||
      qnn_param.scalarParam.dataType != QNN_DATATYPE_INT_32) {
    return std::nullopt;
  }

  return qnn_param.scalarParam.int32Value;
}

template <typename T>
void ExpectQuantizedPadV2ConstantValue(Qnn_DataType_t data_type, T pad_value) {
  ::qnn::TensorPool tensor_pool;
  auto ops = BuildQuantizedPadV2Op<T>(tensor_pool, data_type, pad_value);

  ASSERT_EQ(ops.size(), 1);
  EXPECT_TRUE(ops.front().IsOpCode(::qnn::QnnOpCode::kPad));
  const auto pad_constant_value = GetPadConstantValue(ops.front());
  ASSERT_TRUE(pad_constant_value.has_value());
  EXPECT_EQ(*pad_constant_value, static_cast<std::int32_t>(pad_value));
}

TEST_P(PadOpBuilderQnnModelTest, FloatPadValidatesWithQnn) {
  const auto validation = CaptureQnnValidation([&] {
    return ValidateQnnPadModel(qnn_model_, BuildFloatPadOp(tensor_pool_));
  });
  if (!validation.result && validation.ReportsUnsupportedFp16()) {
    GTEST_SKIP() << kUnsupportedHtpFp16Message;
  }
  ASSERT_TRUE(validation.result) << validation.log;
}

TEST_P(PadOpBuilderQnnModelTest,
       QuantizedPadDefaultConstValueValidatesWithQnn) {
  EXPECT_TRUE(ValidateQnnPadModel(
      qnn_model_, BuildQuantizedPadDefaultOp(tensor_pool_,
                                             ::qnn::BackendType::kHtpBackend)));
}

TEST_P(PadOpBuilderQnnModelTest, QuantizedPadDefaultZeroAccuracy) {
  constexpr float kInputScale = 1.0f;
  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, kInputScale,
      -1};
  auto& input = tensor_pool_.CreateInputTensorWithName(
      "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {1, 1, 1, 1});
  auto& output = tensor_pool_.CreateOutputTensorWithName(
      "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {1, 3, 3, 1});
  static constexpr std::array<std::uint32_t, 8> pad_data{0, 0, 1, 1,
                                                         1, 1, 0, 0};
  auto& pad_tensor = tensor_pool_.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, {}, {4, 2}, sizeof(pad_data), pad_data.data());
  auto pad_ops =
      ::qnn::BuildConstantPadOp(tensor_pool_, {input, pad_tensor}, {output},
                                ::qnn::BackendType::kHtpBackend);
  ASSERT_EQ(pad_ops.size(), 1);
  qnn_model_.MoveOpsToGraph(std::move(pad_ops));
  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

  const auto input_idx = qnn_model_.AddInputTensor(input);
  const auto output_idx = qnn_model_.AddOutputTensor(output);
  const std::vector<std::int8_t> input_data(1, 0);
  ASSERT_TRUE(qnn_model_.SetInputData<std::int8_t>(input_idx, input_data));
  ASSERT_TRUE(qnn_model_.Execute());

  const auto output_data = qnn_model_.GetOutputData<std::int8_t>(output_idx);
  ASSERT_TRUE(output_data.has_value());
  ASSERT_EQ(output_data->size(), 3 * 3);
  for (std::uint32_t y = 0; y < 3; ++y) {
    for (std::uint32_t x = 0; x < 3; ++x) {
      const std::int8_t expected = y == 1 && x == 1 ? 0 : -1;
      ASSERT_EQ((*output_data)[y * 3 + x], expected)
          << "Mismatch at [" << y << ", " << x << "]";
    }
  }
}

TEST_P(PadOpBuilderQnnModelTest, QuantizedPadV2Int8ConstValueValidatesWithQnn) {
  EXPECT_TRUE(ValidateQnnPadModel(
      qnn_model_, BuildQuantizedPadV2Op<std::int8_t>(
                      tensor_pool_, QNN_DATATYPE_SFIXED_POINT_8, -5)));
}

TEST_P(PadOpBuilderQnnModelTest,
       QuantizedPadV2Uint8ConstValueValidatesWithQnn) {
  EXPECT_TRUE(ValidateQnnPadModel(
      qnn_model_, BuildQuantizedPadV2Op<std::uint8_t>(
                      tensor_pool_, QNN_DATATYPE_UFIXED_POINT_8, 5)));
}

TEST(PadOpBuilderTest, QuantizedPadV2ReadsPadConstTensorDataType) {
  ExpectQuantizedPadV2ConstantValue<std::int8_t>(QNN_DATATYPE_SFIXED_POINT_8,
                                                -7);
  ExpectQuantizedPadV2ConstantValue<std::uint8_t>(QNN_DATATYPE_UFIXED_POINT_8,
                                                 13);
}

TEST(PadOpBuilderTest,
     QuantizedPadWithNoConstTensorUsesZeroPointForHtpBackend) {
  ::qnn::TensorPool tensor_pool;
  auto ops =
      BuildQuantizedPadDefaultOp(tensor_pool, ::qnn::BackendType::kHtpBackend);

  ASSERT_EQ(ops.size(), 1);
  const auto pad_constant_value = GetPadConstantValue(ops.front());
  ASSERT_TRUE(pad_constant_value.has_value());
  EXPECT_EQ(*pad_constant_value, 10);
}

TEST(PadOpBuilderTest,
     QuantizedPadWithNoConstTensorOmitsPadConstantValueForNonHtpBackend) {
  for (const auto backend_type :
       {::qnn::BackendType::kGpuBackend, ::qnn::BackendType::kDspBackend,
        ::qnn::BackendType::kIrBackend, ::qnn::BackendType::kLpaiBackend}) {
    ::qnn::TensorPool tensor_pool;
    auto ops = BuildQuantizedPadDefaultOp(tensor_pool, backend_type);

    ASSERT_EQ(ops.size(), 1);
    const auto pad_constant_value = GetPadConstantValue(ops.front());
    EXPECT_FALSE(pad_constant_value.has_value());
  }
}

TEST(PadOpBuilderTest, QuantizedPadV2RejectsMismatchedPadConstTensorType) {
  ::qnn::TensorPool tensor_pool;
  auto ops = BuildQuantizedPadV2MismatchedInt32ConstOp(tensor_pool, -100);

  EXPECT_TRUE(ops.empty());
}

}  // namespace
}  // namespace litert::qnn
