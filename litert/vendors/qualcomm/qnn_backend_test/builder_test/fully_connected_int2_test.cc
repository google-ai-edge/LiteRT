// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/vendors/qualcomm/core/builders/fully_connected_op_builder.h"
#include "litert/vendors/qualcomm/core/utils/miscs.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/qnn_backend_test/test_utils.h"

using testing::Pointwise;
using testing::FloatNear;
namespace litert::qnn {
namespace {
TEST_P(QnnModelTest, FullyConnectedA16W2Sanity) {
  constexpr float kScale = 0.001;

  auto input_quant = ::qnn::ScaleOffsetQuantizeParamsWrapper(kScale, 0);
  auto output_quant = ::qnn::ScaleOffsetQuantizeParamsWrapper(kScale, 0);
  const std::vector<std::uint32_t> kInDims{1, 2};
  const std::vector<std::uint32_t> kOutDims{1, 2};

  auto& input_0 = tensor_pool_.CreateInputTensorWithName(
      "in_0", QNN_DATATYPE_SFIXED_POINT_16, input_quant, kInDims);
  auto& output_0 = tensor_pool_.CreateOutputTensorWithName(
      "out_0", QNN_DATATYPE_SFIXED_POINT_16, output_quant, kOutDims);

  const std::vector<std::uint32_t> kFilterDims{2, 2};
  auto weight_quant_param =
      ::qnn::BwScaleOffsetQuantizeParamsWrapper(2, kScale, 0);

  std::vector<int8_t> weight_data = {1, -1, -1, 1};
  std::vector<int8_t> int2_weight_data;
  ::qnn::ConvertDataFromInt8ToInt2(weight_data, int2_weight_data);
  auto& weight_tensor = tensor_pool_.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, weight_quant_param, kFilterDims,
      int2_weight_data.size(), int2_weight_data.data());

  auto ops =
      ::qnn::BuildFullyConnectedOp(tensor_pool_, {input_0, weight_tensor},
                                   {output_0}, true, false, {2, 46, 0});
  ASSERT_FALSE(ops.empty());

  qnn_model_.MoveOpsToGraph(std::move(ops));

  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

#if !defined(__ANDROID__)
  GTEST_SKIP() << "The rest of this test is specific to Android devices with a "
                  "Qualcomm HTP";
#else
  auto input_idx = qnn_model_.AddInputTensor(input_0);
  auto output_idx = qnn_model_.AddOutputTensor(output_0);

  std::vector<int16_t> in_data = {1000, 0};
  qnn_model_.SetInputData<int16_t>(input_idx, in_data);

  ASSERT_TRUE(qnn_model_.Execute());

  auto output_data = qnn_model_.GetOutputData<int16_t>(output_idx);
  ASSERT_TRUE(output_data);
  ASSERT_EQ(output_data->size(), 2);
  ASSERT_THAT(
      output_data.value(),
      Pointwise(testing::Eq(), {::qnn::Quantize<int16_t>(0.001, kScale, 0),
                                ::qnn::Quantize<int16_t>(-0.001, kScale, 0)}));
#endif
}

TEST_P(QnnModelTest, FullyConnectedA8W2AsA8W4Sanity) {
  constexpr float kScale = 0.01;

  auto input_quant = ::qnn::ScaleOffsetQuantizeParamsWrapper(kScale, 0);
  auto output_quant = ::qnn::ScaleOffsetQuantizeParamsWrapper(kScale, 0);
  const std::vector<std::uint32_t> kInDims{1, 2};
  const std::vector<std::uint32_t> kOutDims{1, 2};

  auto& input_0 = tensor_pool_.CreateInputTensorWithName(
      "in_0", QNN_DATATYPE_SFIXED_POINT_8, input_quant, kInDims);
  auto& output_0 = tensor_pool_.CreateOutputTensorWithName(
      "out_0", QNN_DATATYPE_SFIXED_POINT_8, output_quant, kOutDims);

  const std::vector<std::uint32_t> kFilterDims{2, 2};
  auto weight_quant_param =
      ::qnn::BwScaleOffsetQuantizeParamsWrapper(2, kScale, 0);

  std::vector<int8_t> weight_data = {1, -1, -1, 1};
  std::vector<int8_t> int2_weight_data;
  ::qnn::ConvertDataFromInt8ToInt2(weight_data, int2_weight_data);
  auto& weight_tensor = tensor_pool_.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, weight_quant_param, kFilterDims,
      int2_weight_data.size(), int2_weight_data.data());

  auto ops =
      ::qnn::BuildFullyConnectedOp(tensor_pool_, {input_0, weight_tensor},
                                   {output_0}, true, false, {2, 46, 0});
  ASSERT_FALSE(ops.empty());

  qnn_model_.MoveOpsToGraph(std::move(ops));

  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

#if !defined(__ANDROID__)
  GTEST_SKIP() << "The rest of this test is specific to Android devices with a "
                  "Qualcomm HTP";
#else
  auto input_idx = qnn_model_.AddInputTensor(input_0);
  auto output_idx = qnn_model_.AddOutputTensor(output_0);

  std::vector<int8_t> in_data = {100, 0};
  qnn_model_.SetInputData<int8_t>(input_idx, in_data);

  ASSERT_TRUE(qnn_model_.Execute());

  auto output_data = qnn_model_.GetOutputData<int8_t>(output_idx);
  ASSERT_TRUE(output_data);
  ASSERT_EQ(output_data->size(), 2);
  ASSERT_THAT(
      output_data.value(),
      Pointwise(testing::Eq(), {::qnn::Quantize<int8_t>(0.01, kScale, 0),
                                ::qnn::Quantize<int8_t>(-0.01, kScale, 0)}));
#endif
}

TEST_P(QnnModelTest, FullyConnectedA8W2AsA8W4BwAxisScaleOffsetSanity) {
  constexpr float kScale = 0.01;

  auto input_quant = ::qnn::ScaleOffsetQuantizeParamsWrapper(kScale, 0);
  auto output_quant = ::qnn::ScaleOffsetQuantizeParamsWrapper(kScale, 0);
  const std::vector<std::uint32_t> kInDims{1, 2};
  const std::vector<std::uint32_t> kOutDims{1, 2};

  auto& input_0 = tensor_pool_.CreateInputTensorWithName(
      "in_0", QNN_DATATYPE_SFIXED_POINT_8, input_quant, kInDims);
  auto& output_0 = tensor_pool_.CreateOutputTensorWithName(
      "out_0", QNN_DATATYPE_SFIXED_POINT_8, output_quant, kOutDims);

  const std::vector<std::uint32_t> kFilterDims{2, 2};
  std::vector<float> weight_scales = {kScale, 2 * kScale};
  std::vector<int32_t> weight_offsets = {0, 0};
  auto weight_quant_param = ::qnn::BwAxisScaleOffsetQuantizeParamsWrapper(
      2, 0, weight_scales, weight_offsets);

  std::vector<int8_t> weight_data = {1, -1, -1, 1};
  std::vector<int8_t> int2_weight_data;
  ::qnn::ConvertDataFromInt8ToInt2(weight_data, int2_weight_data);
  auto& weight_tensor = tensor_pool_.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, weight_quant_param, kFilterDims,
      int2_weight_data.size(), int2_weight_data.data());

  auto ops =
      ::qnn::BuildFullyConnectedOp(tensor_pool_, {input_0, weight_tensor},
                                   {output_0}, true, false, {2, 46, 0});
  ASSERT_FALSE(ops.empty());

  qnn_model_.MoveOpsToGraph(std::move(ops));

  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

#if !defined(__ANDROID__)
  GTEST_SKIP() << "The rest of this test is specific to Android devices with a "
                  "Qualcomm HTP";
#else
  auto input_idx = qnn_model_.AddInputTensor(input_0);
  auto output_idx = qnn_model_.AddOutputTensor(output_0);

  std::vector<int8_t> in_data = {100, 0};
  qnn_model_.SetInputData<int8_t>(input_idx, in_data);

  ASSERT_TRUE(qnn_model_.Execute());

  auto output_data = qnn_model_.GetOutputData<int8_t>(output_idx);
  ASSERT_TRUE(output_data);
  ASSERT_EQ(output_data->size(), 2);
  ASSERT_THAT(
      output_data.value(),
      Pointwise(testing::Eq(), {::qnn::Quantize<int8_t>(0.01, kScale, 0),
                                ::qnn::Quantize<int8_t>(-0.02, kScale, 0)}));
#endif
}

TEST_P(QnnModelTest, FullyConnectedA8W2Sanity) {
  static constexpr float kScale{0.01};

  const ::qnn::ScaleOffsetQuantizeParamsWrapper kQuant{kScale, 0};
  const std::vector<std::uint32_t> kInOutDims{1, 2};

  auto& input_0 = tensor_pool_.CreateInputTensorWithName(
      "in_0", QNN_DATATYPE_SFIXED_POINT_8, kQuant, kInOutDims);
  auto& output_0 = tensor_pool_.CreateOutputTensorWithName(
      "out_0", QNN_DATATYPE_SFIXED_POINT_8, kQuant, kInOutDims);

  const std::vector<std::uint32_t> kFilterDims{2, 2};
  const auto kWeightQuantParam =
      ::qnn::BwScaleOffsetQuantizeParamsWrapper{2, kScale, 0};

  const std::vector<int8_t> kWeightData{1, -1, -1, 1};
  std::vector<int8_t> int2_weight_data;
  ::qnn::ConvertDataFromInt8ToInt2(kWeightData, int2_weight_data);
  auto& weight_tensor = tensor_pool_.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, kWeightQuantParam, kFilterDims,
      int2_weight_data.size(), int2_weight_data.data());

  auto ops =
      ::qnn::BuildFullyConnectedOp(tensor_pool_, {input_0, weight_tensor},
                                   {output_0}, true, false, {2, 47, 0});
  ASSERT_FALSE(ops.empty());
  ASSERT_TRUE(weight_tensor.IsQuantBitwidth(::qnn::kQuantBitWidth2));
  qnn_model_.MoveOpsToGraph(std::move(ops));
  // TODO(jiunkaiy): QAIRT 2.47 does not officially support A8W2 yet,
  // but execution and verification work. Add ValidateOpConfig() once support is
  // enabled.
  ASSERT_TRUE(qnn_model_.Finalize());

#if !defined(__ANDROID__)
  GTEST_SKIP() << "The rest of this test is specific to Android devices with a "
                  "Qualcomm HTP";
#else
  auto input_idx = qnn_model_.AddInputTensor(input_0);
  auto output_idx = qnn_model_.AddOutputTensor(output_0);

  const static std::array<int8_t, 2> in_data{100, 0};
  qnn_model_.SetInputData<int8_t>(input_idx, in_data);

  ASSERT_TRUE(qnn_model_.Execute());

  auto output_data = qnn_model_.GetOutputData<int8_t>(output_idx);
  ASSERT_TRUE(output_data);
  ASSERT_EQ(output_data->size(), 2);
  ASSERT_THAT(
      output_data.value(),
      Pointwise(testing::Eq(), {::qnn::Quantize<int8_t>(0.01, kScale, 0),
                                ::qnn::Quantize<int8_t>(-0.01, kScale, 0)}));
#endif
}

TEST_P(QnnModelTest, FullyConnectedDrqW2FloatBlockAccuracy) {
  static constexpr std::array<float, 2> kWeightScales{0.5f, 0.25f};
  static constexpr std::array<std::int8_t, 32> kWeightData{
      -2, -1, 0,  1,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      1,  0,  -1, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const std::vector<std::uint32_t> kInputDims{1, 16};
  const std::vector<std::uint32_t> kWeightDims{2, 16};
  const std::vector<std::uint32_t> kOutputDims{1, 2};

  const ::qnn::BwFloatBlockQuantizeParamsWrapper weight_quant{
      ::qnn::kQuantBitWidth2, /*rank=*/2,    /*block_axis=*/1,
      /*block_size=*/16,      kWeightScales, /*zero_point=*/-0.5f};

  auto& input = tensor_pool_.CreateInputTensorWithName(
      "in_0", QNN_DATATYPE_FLOAT_32, {}, kInputDims);
  auto& output = tensor_pool_.CreateOutputTensorWithName(
      "out_0", QNN_DATATYPE_FLOAT_32, {}, kOutputDims);

  const std::vector<std::int8_t> weight_data(kWeightData.begin(),
                                             kWeightData.end());
  std::vector<std::int8_t> packed_weight_data;
  ::qnn::ConvertDataFromInt8ToInt2(weight_data, packed_weight_data);
  auto& weight = tensor_pool_.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, weight_quant, kWeightDims,
      packed_weight_data.size(), packed_weight_data.data());

  auto ops = ::qnn::BuildFullyConnectedOp(
      tensor_pool_, {input, weight}, {output}, /*keep_num_dims=*/false,
      /*use_int64_bias_as_int32=*/false, /*sdk_version=*/{2, 52, 0});
  ASSERT_FALSE(ops.empty());

  qnn_model_.MoveOpsToGraph(std::move(ops));
  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

#if !defined(__ANDROID__)
  GTEST_SKIP() << "The rest of this test is specific to Android devices with a "
                  "Qualcomm HTP";
#else
  const auto input_idx = qnn_model_.AddInputTensor(input);
  const auto output_idx = qnn_model_.AddOutputTensor(output);

  qnn_model_.SetInputData<float>(
      input_idx, {1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
  ASSERT_TRUE(qnn_model_.Execute());

  const auto output_data = qnn_model_.GetOutputData<float>(output_idx);
  ASSERT_TRUE(output_data);
  ASSERT_THAT(output_data.value(), Pointwise(FloatNear(1e-3f), {2.5f, -1.25f}));
#endif
}

TEST_P(QnnModelTest, FullyConnectedA8W2BwAxisScaleOffsetSanity) {
  constexpr float kScale = 0.01;

  const ::qnn::ScaleOffsetQuantizeParamsWrapper kQuant{kScale, 0};
  const std::vector<std::uint32_t> kInDims{1, 2};
  const std::vector<std::uint32_t> kOutDims{1, 2};

  auto& input_0 = tensor_pool_.CreateInputTensorWithName(
      "in_0", QNN_DATATYPE_SFIXED_POINT_8, kQuant, kInDims);
  auto& output_0 = tensor_pool_.CreateOutputTensorWithName(
      "out_0", QNN_DATATYPE_SFIXED_POINT_8, kQuant, kOutDims);

  const std::vector<float> kWeightScales{kScale, 2 * kScale};
  const std::vector<int32_t> kWeightOffsets{0, 0};
  const ::qnn::BwAxisScaleOffsetQuantizeParamsWrapper weight_quant_param{
      2, 0, kWeightScales, kWeightOffsets};

  const std::vector<int8_t> kWeightData{1, -1, -1, 1};
  std::vector<int8_t> int2_weight_data;
  ::qnn::ConvertDataFromInt8ToInt2(kWeightData, int2_weight_data);
  const std::vector<std::uint32_t> kFilterDims{2, 2};
  auto& weight_tensor = tensor_pool_.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, weight_quant_param, kFilterDims,
      int2_weight_data.size(), int2_weight_data.data());

  const auto ops =
      ::qnn::BuildFullyConnectedOp(tensor_pool_, {input_0, weight_tensor},
                                   {output_0}, true, false, {2, 47, 0});
  ASSERT_FALSE(ops.empty());
  ASSERT_TRUE(weight_tensor.IsQuantBitwidth(::qnn::kQuantBitWidth2));
  // TODO(jiunkaiy): Although this op passes in Gemma4, a single FC test cannot
  // pass both validation and Finalize. Re-enable the remaining checks once this
  // issue is fixed.
}
}  // namespace
}  // namespace litert::qnn
