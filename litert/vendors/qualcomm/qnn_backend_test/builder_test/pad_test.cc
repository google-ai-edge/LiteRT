// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/qualcomm/core/builders/pad_op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/op_code.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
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

class PadOpBuilderQuantizedExecutionTest : public QnnModelTest {};

INSTANTIATE_TEST_SUITE_P(, PadOpBuilderQuantizedExecutionTest,
                         GetHtpAndLpaiQnnModelParams(), QnnTestPrinter);

constexpr std::uint32_t kInputHeight = 2;
constexpr std::uint32_t kInputWidth = 2;
constexpr std::uint32_t kOutputHeight = 4;
constexpr std::uint32_t kOutputWidth = 4;

::testing::AssertionResult FinalizePadModel(
    ::qnn::QnnModel& qnn_model, ::qnn::QnnBackend& qnn_backend,
    const ::qnn::Options& options) {
  if (!qnn_model.ValidateOpConfig()) {
    return ::testing::AssertionFailure()
           << "QNN rejected the Pad op configuration";
  }
  const bool finalized =
      options.GetBackendType() == ::qnn::BackendType::kLpaiBackend
          ? qnn_model.Finalize(qnn_backend.BuildGraphConfigs(options, "test")
                                   .GetNullTerminatedConfigs()
                                   .data())
          : qnn_model.Finalize();
  if (!finalized) {
    return ::testing::AssertionFailure() << "QNN failed to finalize Pad model";
  }
  return ::testing::AssertionSuccess();
}

::testing::AssertionResult ValidateQnnPadModel(
    ::qnn::QnnModel& qnn_model, ::qnn::QnnBackend& qnn_backend,
    const ::qnn::Options& options, std::vector<::qnn::OpWrapper> ops) {
  if (ops.empty()) {
    return ::testing::AssertionFailure() << "Pad builder returned no ops";
  }
  qnn_model.MoveOpsToGraph(std::move(ops));
  return FinalizePadModel(qnn_model, qnn_backend, options);
}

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
    ::qnn::TensorPool& tensor_pool, Qnn_DataType_t data_type, T const_value,
    ::qnn::BackendType backend_type = ::qnn::BackendType::kHtpBackend,
    float scale = 0.25f, std::int32_t zero_point = 0) {
  const std::vector<std::uint32_t> input_dims{1, kInputHeight, kInputWidth, 1};
  const std::vector<std::uint32_t> output_dims{1, kOutputHeight, kOutputWidth,
                                               1};
  const std::vector<std::uint32_t> pad_dims{4, 2};
  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, scale,
      zero_point};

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

  return ::qnn::BuildConstantPadOp(
      tensor_pool, {input, pad_tensor, const_tensor}, {output}, backend_type);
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

std::optional<float> GetPadConstantFloatValue(const ::qnn::OpWrapper& op) {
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
      qnn_param.scalarParam.dataType != QNN_DATATYPE_FLOAT_32) {
    return std::nullopt;
  }

  return qnn_param.scalarParam.floatValue;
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

template <typename T>
void ExpectQuantizedPadAccuracy(
    ::qnn::TensorPool& tensor_pool, ::qnn::QnnModel& qnn_model,
    ::qnn::QnnBackend& qnn_backend, const ::qnn::Options& options,
    Qnn_DataType_t data_type, const std::vector<std::uint32_t>& input_dims,
    const std::vector<std::int32_t>& pad_data, std::int32_t zero_point,
    std::optional<T> const_value) {
  const size_t rank = input_dims.size();
  ASSERT_EQ(pad_data.size(), rank * 2);

  std::vector<std::uint32_t> output_dims(rank);
  size_t input_elements = 1;
  size_t output_elements = 1;
  for (size_t d = 0; d < rank; ++d) {
    output_dims[d] = input_dims[d] +
                     static_cast<std::uint32_t>(pad_data[2 * d]) +
                     static_cast<std::uint32_t>(pad_data[2 * d + 1]);
    input_elements *= input_dims[d];
    output_elements *= output_dims[d];
  }

  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, 0.02f,
      zero_point};
  auto& input = tensor_pool.CreateInputTensorWithName("in", data_type,
                                                      quant_params, input_dims);
  auto& output = tensor_pool.CreateOutputTensorWithName(
      "out", data_type, quant_params, output_dims);
  auto& pad_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_INT_32, {}, {static_cast<std::uint32_t>(rank), 2},
      static_cast<std::uint32_t>(pad_data.size() * sizeof(std::int32_t)),
      pad_data.data());

  std::vector<::qnn::TensorWrapperRef> op_inputs{input, pad_tensor};
  if (const_value.has_value()) {
    auto& const_tensor = tensor_pool.CreateStaticTensor(
        data_type, quant_params, {1}, sizeof(T), &(*const_value));
    op_inputs.push_back(const_tensor);
  }

  auto pad_ops = ::qnn::BuildConstantPadOp(tensor_pool, op_inputs, {output},
                                           options.GetBackendType());
  ASSERT_FALSE(pad_ops.empty());
  qnn_model.MoveOpsToGraph(std::move(pad_ops));
  ASSERT_TRUE(FinalizePadModel(qnn_model, qnn_backend, options));

  std::vector<T> input_data(input_elements);
  for (size_t i = 0; i < input_elements; ++i) {
    input_data[i] = static_cast<T>((i % 50) + 10);
  }

  const auto input_idx = qnn_model.AddInputTensor(input);
  const auto output_idx = qnn_model.AddOutputTensor(output);
  ASSERT_TRUE(qnn_model.SetInputData<T>(input_idx, input_data));
  ASSERT_TRUE(qnn_model.Execute());

  const auto output_data = qnn_model.GetOutputData<T>(output_idx);
  ASSERT_TRUE(output_data.has_value());
  ASSERT_EQ(output_data->size(), output_elements);

  std::vector<size_t> input_strides(rank, 1);
  std::vector<size_t> output_strides(rank, 1);
  for (size_t d = rank - 1; d > 0; --d) {
    input_strides[d - 1] = input_strides[d] * input_dims[d];
    output_strides[d - 1] = output_strides[d] * output_dims[d];
  }

  const T expected_pad_value =
      const_value.value_or(static_cast<T>(zero_point));
  for (size_t idx = 0; idx < output_elements; ++idx) {
    size_t rem = idx;
    bool in_interior = true;
    size_t input_flat_idx = 0;
    for (size_t d = 0; d < rank; ++d) {
      const std::uint32_t coord =
          static_cast<std::uint32_t>(rem / output_strides[d]);
      rem %= output_strides[d];
      const std::uint32_t before = static_cast<std::uint32_t>(pad_data[2 * d]);
      if (coord < before || coord >= before + input_dims[d]) {
        in_interior = false;
      } else {
        input_flat_idx += (coord - before) * input_strides[d];
      }
    }
    const T expected =
        in_interior ? input_data[input_flat_idx] : expected_pad_value;
    EXPECT_EQ((*output_data)[idx], expected)
        << "Mismatch at flat index " << idx;
  }
}

TEST_P(PadOpBuilderQnnModelTest, FloatPadValidatesWithQnn) {
  const auto& options = std::get<0>(GetParam());
  EXPECT_TRUE(ValidateQnnPadModel(qnn_model_, *qnn_backend_ptr_, options,
                                  BuildFloatPadOp(tensor_pool_)));
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadDefaultConstValueValidatesWithQnn) {
  const auto& options = std::get<0>(GetParam());
  EXPECT_TRUE(ValidateQnnPadModel(
      qnn_model_, *qnn_backend_ptr_, options,
      BuildQuantizedPadDefaultOp(tensor_pool_, options.GetBackendType())));
}

TEST_P(PadOpBuilderQuantizedExecutionTest, QuantizedPadDefaultZeroAccuracy) {
  const auto& options = std::get<0>(GetParam());
  ExpectQuantizedPadAccuracy<std::int8_t>(
      tensor_pool_, qnn_model_, *qnn_backend_ptr_, options,
      QNN_DATATYPE_SFIXED_POINT_8, {1, 1, 1, 1}, {0, 0, 1, 1, 1, 1, 0, 0},
      /*zero_point=*/-1, /*const_value=*/std::nullopt);
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadV2Int8ConstValueValidatesWithQnn) {
  const auto& options = std::get<0>(GetParam());
  EXPECT_TRUE(ValidateQnnPadModel(
      qnn_model_, *qnn_backend_ptr_, options,
      BuildQuantizedPadV2Op<std::int8_t>(tensor_pool_,
                                         QNN_DATATYPE_SFIXED_POINT_8, -5,
                                         options.GetBackendType())));
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadV2Uint8ConstValueValidatesWithQnn) {
  const auto& options = std::get<0>(GetParam());
  EXPECT_TRUE(ValidateQnnPadModel(
      qnn_model_, *qnn_backend_ptr_, options,
      BuildQuantizedPadV2Op<std::uint8_t>(tensor_pool_,
                                          QNN_DATATYPE_UFIXED_POINT_8, 5,
                                          options.GetBackendType())));
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadV2Int8RightPad2DAccuracy) {
  const auto& options = std::get<0>(GetParam());
  ExpectQuantizedPadAccuracy<std::int8_t>(
      tensor_pool_, qnn_model_, *qnn_backend_ptr_, options,
      QNN_DATATYPE_SFIXED_POINT_8, {5, 3}, {0, 2, 0, 1}, /*zero_point=*/0,
      /*const_value=*/3);
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadV2Int8RightPad2DCroutonBoundaryAccuracy) {
  const auto& options = std::get<0>(GetParam());
  ExpectQuantizedPadAccuracy<std::int8_t>(
      tensor_pool_, qnn_model_, *qnn_backend_ptr_, options,
      QNN_DATATYPE_SFIXED_POINT_8, {5, 33}, {0, 2, 0, 1}, /*zero_point=*/0,
      /*const_value=*/3);
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadV2Int8RightPad3DAccuracy) {
  const auto& options = std::get<0>(GetParam());
  ExpectQuantizedPadAccuracy<std::int8_t>(
      tensor_pool_, qnn_model_, *qnn_backend_ptr_, options,
      QNN_DATATYPE_SFIXED_POINT_8, {3, 4, 4}, {1, 2, 1, 1, 0, 2},
      /*zero_point=*/0, /*const_value=*/3);
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadV2Int8RightPad4DAccuracy) {
  const auto& options = std::get<0>(GetParam());
  ExpectQuantizedPadAccuracy<std::int8_t>(
      tensor_pool_, qnn_model_, *qnn_backend_ptr_, options,
      QNN_DATATYPE_SFIXED_POINT_8, {2, 3, 4, 5}, {1, 1, 1, 1, 1, 1, 0, 2},
      /*zero_point=*/-10, /*const_value=*/3);
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadV2Uint8RightPad2DAccuracy) {
  const auto& options = std::get<0>(GetParam());
  ExpectQuantizedPadAccuracy<std::uint8_t>(
      tensor_pool_, qnn_model_, *qnn_backend_ptr_, options,
      QNN_DATATYPE_UFIXED_POINT_8, {5, 3}, {0, 2, 0, 1}, /*zero_point=*/128,
      /*const_value=*/131);
}

TEST_P(PadOpBuilderQuantizedExecutionTest,
       QuantizedPadInt8DefaultRightPad2DAccuracy) {
  const auto& options = std::get<0>(GetParam());
  ExpectQuantizedPadAccuracy<std::int8_t>(
      tensor_pool_, qnn_model_, *qnn_backend_ptr_, options,
      QNN_DATATYPE_SFIXED_POINT_8, {5, 3}, {0, 2, 0, 1}, /*zero_point=*/-10,
      /*const_value=*/std::nullopt);
}

TEST(PadOpBuilderTest, QuantizedPadV2ReadsPadConstTensorDataType) {
  ExpectQuantizedPadV2ConstantValue<std::int8_t>(QNN_DATATYPE_SFIXED_POINT_8,
                                                -7);
  ExpectQuantizedPadV2ConstantValue<std::uint8_t>(QNN_DATATYPE_UFIXED_POINT_8,
                                                 13);
}

TEST(PadOpBuilderTest, QuantizedPadV2UsesFloatConstValueForLpaiBackend) {
  {
    ::qnn::TensorPool tensor_pool;
    auto ops = BuildQuantizedPadV2Op<std::int8_t>(
        tensor_pool, QNN_DATATYPE_SFIXED_POINT_8, /*const_value=*/3,
        ::qnn::BackendType::kLpaiBackend, /*scale=*/0.02f, /*zero_point=*/-10);
    ASSERT_EQ(ops.size(), 1);
    EXPECT_TRUE(ops.front().IsOpCode(::qnn::QnnOpCode::kPad));
    const auto pad_constant_value = GetPadConstantFloatValue(ops.front());
    ASSERT_TRUE(pad_constant_value.has_value());
    EXPECT_FLOAT_EQ(*pad_constant_value, 0.26f);
  }
  {
    ::qnn::TensorPool tensor_pool;
    auto ops = BuildQuantizedPadV2Op<std::uint8_t>(
        tensor_pool, QNN_DATATYPE_UFIXED_POINT_8, /*const_value=*/133,
        ::qnn::BackendType::kLpaiBackend, /*scale=*/0.25f, /*zero_point=*/128);
    ASSERT_EQ(ops.size(), 1);
    EXPECT_TRUE(ops.front().IsOpCode(::qnn::QnnOpCode::kPad));
    const auto pad_constant_value = GetPadConstantFloatValue(ops.front());
    ASSERT_TRUE(pad_constant_value.has_value());
    EXPECT_FLOAT_EQ(*pad_constant_value, 1.25f);
  }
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
    EXPECT_FALSE(GetPadConstantFloatValue(ops.front()).has_value());
  }
}

TEST(PadOpBuilderTest, QuantizedPadV2RejectsMismatchedPadConstTensorType) {
  ::qnn::TensorPool tensor_pool;
  auto ops = BuildQuantizedPadV2MismatchedInt32ConstOp(tensor_pool, -100);

  EXPECT_TRUE(ops.empty());
}

TEST(PadOpBuilderTest, HtpQuantizedInt8RightPadDecomposesToTileConcatPad) {
  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, 0.02f, -10};
  static constexpr std::array<std::int32_t, 4> pad_data{0, 2, 0, 1};

  // 3-input PadV2.
  {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {5, 3});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {7, 4});
    auto& pad_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_INT_32, {}, {2, 2}, sizeof(pad_data), pad_data.data());
    constexpr std::int8_t kConstValue = 3;
    auto& const_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_SFIXED_POINT_8, quant_params, {1}, sizeof(kConstValue),
        &kConstValue);

    auto ops = ::qnn::BuildConstantPadOp(
        tensor_pool, {input, pad_tensor, const_tensor}, {output},
        ::qnn::BackendType::kHtpBackend);
    ASSERT_EQ(ops.size(), 3);
    EXPECT_TRUE(ops[0].IsOpCode(::qnn::QnnOpCode::kTile));
    EXPECT_TRUE(ops[1].IsOpCode(::qnn::QnnOpCode::kConcat));
    EXPECT_TRUE(ops[2].IsOpCode(::qnn::QnnOpCode::kPad));
    const auto pad_constant_value = GetPadConstantValue(ops[2]);
    ASSERT_TRUE(pad_constant_value.has_value());
    EXPECT_EQ(*pad_constant_value, 3);
  }

  // 2-input Pad (defaults to zero point).
  {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {5, 3});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {7, 4});
    auto& pad_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_INT_32, {}, {2, 2}, sizeof(pad_data), pad_data.data());

    auto ops = ::qnn::BuildConstantPadOp(tensor_pool, {input, pad_tensor},
                                         {output},
                                         ::qnn::BackendType::kHtpBackend);
    ASSERT_EQ(ops.size(), 3);
    EXPECT_TRUE(ops[0].IsOpCode(::qnn::QnnOpCode::kTile));
    EXPECT_TRUE(ops[1].IsOpCode(::qnn::QnnOpCode::kConcat));
    EXPECT_TRUE(ops[2].IsOpCode(::qnn::QnnOpCode::kPad));
    const auto pad_constant_value = GetPadConstantValue(ops[2]);
    ASSERT_TRUE(pad_constant_value.has_value());
    EXPECT_EQ(*pad_constant_value, -10);
  }
}

TEST(PadOpBuilderTest, SinglePadOpWhenRightPadDecompositionNotNeeded) {
  const ::qnn::QuantizeParamsWrapperVariant quant_params{
      std::in_place_type<::qnn::ScaleOffsetQuantizeParamsWrapper>, 0.02f, 0};

  // Non-HTP backends keep a single Pad op.
  for (const auto backend_type :
       {::qnn::BackendType::kGpuBackend, ::qnn::BackendType::kLpaiBackend}) {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {5, 3});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {7, 4});
    static constexpr std::array<std::uint32_t, 4> pad_data{0, 2, 0, 1};
    auto& pad_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_UINT_32, {}, {2, 2}, sizeof(pad_data), pad_data.data());
    constexpr std::int8_t kConstValue = 3;
    auto& const_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_SFIXED_POINT_8, quant_params, {1}, sizeof(kConstValue),
        &kConstValue);

    auto ops = ::qnn::BuildConstantPadOp(
        tensor_pool, {input, pad_tensor, const_tensor}, {output}, backend_type);
    ASSERT_EQ(ops.size(), 1);
    EXPECT_TRUE(ops[0].IsOpCode(::qnn::QnnOpCode::kPad));
  }

  // UFIXED_POINT_8 keeps a single Pad op.
  {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "in", QNN_DATATYPE_UFIXED_POINT_8, quant_params, {5, 3});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "out", QNN_DATATYPE_UFIXED_POINT_8, quant_params, {7, 4});
    static constexpr std::array<std::uint32_t, 4> pad_data{0, 2, 0, 1};
    auto& pad_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_UINT_32, {}, {2, 2}, sizeof(pad_data), pad_data.data());
    constexpr std::uint8_t kConstValue = 3;
    auto& const_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_UFIXED_POINT_8, quant_params, {1}, sizeof(kConstValue),
        &kConstValue);

    auto ops = ::qnn::BuildConstantPadOp(
        tensor_pool, {input, pad_tensor, const_tensor}, {output},
        ::qnn::BackendType::kHtpBackend);
    ASSERT_EQ(ops.size(), 1);
    EXPECT_TRUE(ops[0].IsOpCode(::qnn::QnnOpCode::kPad));
  }

  // Non-zero pad_before on last dimension keeps a single Pad op.
  {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {5, 3});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {7, 5});
    static constexpr std::array<std::uint32_t, 4> pad_data{0, 2, 1, 1};
    auto& pad_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_UINT_32, {}, {2, 2}, sizeof(pad_data), pad_data.data());
    constexpr std::int8_t kConstValue = 3;
    auto& const_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_SFIXED_POINT_8, quant_params, {1}, sizeof(kConstValue),
        &kConstValue);

    auto ops = ::qnn::BuildConstantPadOp(
        tensor_pool, {input, pad_tensor, const_tensor}, {output},
        ::qnn::BackendType::kHtpBackend);
    ASSERT_EQ(ops.size(), 1);
    EXPECT_TRUE(ops[0].IsOpCode(::qnn::QnnOpCode::kPad));
  }

  // Last-dimension-only padding keeps a single Pad op.
  {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {5, 3});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {5, 4});
    static constexpr std::array<std::uint32_t, 4> pad_data{0, 0, 0, 1};
    auto& pad_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_UINT_32, {}, {2, 2}, sizeof(pad_data), pad_data.data());
    constexpr std::int8_t kConstValue = 3;
    auto& const_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_SFIXED_POINT_8, quant_params, {1}, sizeof(kConstValue),
        &kConstValue);

    auto ops = ::qnn::BuildConstantPadOp(
        tensor_pool, {input, pad_tensor, const_tensor}, {output},
        ::qnn::BackendType::kHtpBackend);
    ASSERT_EQ(ops.size(), 1);
    EXPECT_TRUE(ops[0].IsOpCode(::qnn::QnnOpCode::kPad));
  }

  // 1D tensor keeps a single Pad op.
  {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "in", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {3});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "out", QNN_DATATYPE_SFIXED_POINT_8, quant_params, {4});
    static constexpr std::array<std::uint32_t, 2> pad_data{0, 1};
    auto& pad_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_UINT_32, {}, {1, 2}, sizeof(pad_data), pad_data.data());
    constexpr std::int8_t kConstValue = 3;
    auto& const_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_SFIXED_POINT_8, quant_params, {1}, sizeof(kConstValue),
        &kConstValue);

    auto ops = ::qnn::BuildConstantPadOp(
        tensor_pool, {input, pad_tensor, const_tensor}, {output},
        ::qnn::BackendType::kHtpBackend);
    ASSERT_EQ(ops.size(), 1);
    EXPECT_TRUE(ops[0].IsOpCode(::qnn::QnnOpCode::kPad));
  }
}

}  // namespace
}  // namespace litert::qnn
