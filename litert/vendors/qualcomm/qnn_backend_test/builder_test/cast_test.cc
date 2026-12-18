// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <tuple>  // IWYU pragma: keep
#include <utility>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/vendors/qualcomm/core/builders/cast_op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/op_code.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/qnn_model.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "litert/vendors/qualcomm/qnn_backend_test/test_utils.h"

namespace litert::qnn {
namespace {

using ::testing::ElementsAre;
using ::testing::Eq;

std::uint32_t FloatBits(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  return bits;
}

std::uint32_t UlpDiff(float a, float b) {
  const std::uint32_t ua = FloatBits(a);
  const std::uint32_t ub = FloatBits(b);
  // Only valid when a and b have the same sign (or both zero).
  return ua >= ub ? (ua - ub) : (ub - ua);
}

void VerifyInt32ToBool(
    ::qnn::QnnModel& qnn_model, ::qnn::TensorPool& tensor_pool,
    const std::vector<std::uint32_t>& dims,
    const std::vector<std::int32_t>& input_values) {
  auto& input = tensor_pool.CreateInputTensorWithName(
      "input", QNN_DATATYPE_INT_32, {}, dims);
  auto& output = tensor_pool.CreateOutputTensorWithName(
      "output", QNN_DATATYPE_BOOL_8, {}, dims);

  auto ops = ::qnn::BuildCastOp(tensor_pool, {input}, {output},
                                ::qnn::BackendType::kHtpBackend);
  ASSERT_EQ(ops.size(), 1u);
  EXPECT_EQ(ops[0].GetOpCode(), ::qnn::QnnOpCode::kElementWiseNotEqual);
  ASSERT_EQ(ops[0].GetInputCount(), 2u);
  EXPECT_EQ(ops[0].GetInputTensor(0).GetDataType(), QNN_DATATYPE_INT_32);

  const ::qnn::TensorWrapper& zero_tensor = ops[0].GetInputTensor(1);
  EXPECT_TRUE(zero_tensor.IsTensorStatic());
  EXPECT_EQ(zero_tensor.GetDataType(), QNN_DATATYPE_INT_32);
  EXPECT_THAT(zero_tensor.GetDimensions(), ElementsAre(1u));
  ASSERT_EQ(zero_tensor.GetTensorBytes(), sizeof(std::int32_t));
  const auto* zero_ptr = static_cast<const std::int32_t*>(
      zero_tensor.GetQnnTensor().v2.clientBuf.data);
  ASSERT_NE(zero_ptr, nullptr);
  EXPECT_EQ(*zero_ptr, 0);

  EXPECT_EQ(ops[0].GetOutputTensor(0).GetDataType(), QNN_DATATYPE_BOOL_8);

  qnn_model.MoveOpsToGraph(std::move(ops));
  ASSERT_TRUE(qnn_model.ValidateOpConfig());
  ASSERT_TRUE(qnn_model.Finalize());

  const auto in_idx = qnn_model.AddInputTensor(input);
  const auto out_idx = qnn_model.AddOutputTensor(output);
  ASSERT_TRUE(qnn_model.SetInputData<std::int32_t>(in_idx, input_values));
  ASSERT_TRUE(qnn_model.Execute());

  const auto out = qnn_model.GetOutputData<bool>(out_idx);
  ASSERT_TRUE(out.has_value());
  ASSERT_EQ(out->size(), input_values.size());
  const auto* raw_bytes = reinterpret_cast<const std::uint8_t*>(out->data());
  std::ostringstream mismatches;
  for (std::size_t i = 0; i < input_values.size(); ++i) {
    const std::uint8_t expected = input_values[i] != 0 ? 1 : 0;
    if (raw_bytes[i] != expected) {
      mismatches << "[" << i << "] in=" << input_values[i]
                 << " actual=" << static_cast<int>(raw_bytes[i])
                 << " expected=" << static_cast<int>(expected) << "; ";
    }
  }
  EXPECT_EQ(mismatches.str(), "");
}

TEST(CastOpBuilderTest, Int32ToBoolUsesElementWiseNotEqualForHtpBackend) {
  ::qnn::TensorPool tensor_pool;
  auto& input = tensor_pool.CreateInputTensorWithName(
      "input", QNN_DATATYPE_INT_32, {}, {4});
  auto& output = tensor_pool.CreateOutputTensorWithName(
      "output", QNN_DATATYPE_BOOL_8, {}, {4});

  auto ops = ::qnn::BuildCastOp(tensor_pool, {input}, {output},
                                ::qnn::BackendType::kHtpBackend);
  ASSERT_EQ(ops.size(), 1u);
  EXPECT_EQ(ops[0].GetOpCode(), ::qnn::QnnOpCode::kElementWiseNotEqual);
  ASSERT_EQ(ops[0].GetInputCount(), 2u);
  EXPECT_TRUE(ops[0].GetInputTensor(1).IsTensorStatic());
}

TEST(CastOpBuilderTest, Int32ToBoolUsesCastForNonHtpBackends) {
  for (const auto backend_type :
       {::qnn::BackendType::kGpuBackend, ::qnn::BackendType::kDspBackend,
        ::qnn::BackendType::kIrBackend, ::qnn::BackendType::kLpaiBackend}) {
    ::qnn::TensorPool tensor_pool;
    auto& input = tensor_pool.CreateInputTensorWithName(
        "input", QNN_DATATYPE_INT_32, {}, {4});
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "output", QNN_DATATYPE_BOOL_8, {}, {4});

    auto ops = ::qnn::BuildCastOp(tensor_pool, {input}, {output}, backend_type);
    ASSERT_EQ(ops.size(), 1u);
    EXPECT_EQ(ops[0].GetOpCode(), ::qnn::QnnOpCode::kCast);
    ASSERT_EQ(ops[0].GetInputCount(), 1u);
  }
}

TEST_P(QnnModelTest, BuildCastInt32ToBool1D) {
  const std::vector<std::int32_t> kInputs = {
      -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 256, -256, 1000000,
      std::numeric_limits<std::int32_t>::min(),
      std::numeric_limits<std::int32_t>::max()};
  VerifyInt32ToBool(qnn_model_, tensor_pool_,
                    {static_cast<std::uint32_t>(kInputs.size())}, kInputs);
}

TEST_P(QnnModelTest, BuildCastInt32ToBool2D) {
  const std::vector<std::int32_t> kInputs = {-5, -1, 0, 1, 256, -256};
  VerifyInt32ToBool(qnn_model_, tensor_pool_, {2, 3}, kInputs);
}

TEST_P(QnnModelTest, BuildCastInt32ToBool3D) {
  const std::vector<std::int32_t> kInputs = {0,  -3,  2, 256,  -256, 0,
                                             1,  -1,  5, 512,  -512, 42};
  VerifyInt32ToBool(qnn_model_, tensor_pool_, {2, 2, 3}, kInputs);
}

TEST_P(QnnModelTest, BuildCastInt32ToBool4D) {
  const std::vector<std::int32_t> kInputs = {
      -5, 0, 1, 256, -256, 7, 0, std::numeric_limits<std::int32_t>::max()};
  VerifyInt32ToBool(qnn_model_, tensor_pool_, {1, 2, 2, 2}, kInputs);
}

TEST_P(QnnModelTest, BuildCastInt32ToFloat32) {
  // Values with |x| <= 2^24 are exactly representable in FP32; values with
  // |x| > 2^24 require rounding to 24 significand bits.
  const std::vector<std::int32_t> kExactInputs = {
      0,       1,       -1,      5,        -5,       100,      -100,
      1000,    -1000,   2048,    2049,     -2049,    65504,    65505,
      100000,  -100000, 16777215, -16777215, 16777216, -16777216};
  const std::vector<std::int32_t> kLargeInputs = {
      16777217, 16777218, 16777219, 16777220, 16777221,
      -16777217, -16777218, -16777219, -16777220, -16777221,
      33554435, -33554435, 1000000001, -1000000001,
      std::numeric_limits<std::int32_t>::max(),
      std::numeric_limits<std::int32_t>::min(),
      std::numeric_limits<std::int32_t>::min() + 1};
  std::vector<std::int32_t> all_inputs = kExactInputs;
  all_inputs.insert(all_inputs.end(), kLargeInputs.begin(), kLargeInputs.end());

  const std::vector<std::uint32_t> kDims{
      static_cast<std::uint32_t>(all_inputs.size())};
  auto& input = tensor_pool_.CreateInputTensorWithName(
      "input", QNN_DATATYPE_INT_32, {}, kDims);
  auto& output = tensor_pool_.CreateOutputTensorWithName(
      "output", QNN_DATATYPE_FLOAT_32, {}, kDims);

  auto ops = ::qnn::BuildCastOp(tensor_pool_, {input}, {output},
                                ::qnn::BackendType::kHtpBackend);
  ASSERT_EQ(ops.size(), 1u);
  EXPECT_EQ(ops[0].GetOpCode(), ::qnn::QnnOpCode::kCast);

  qnn_model_.MoveOpsToGraph(std::move(ops));
  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

  const auto in_idx = qnn_model_.AddInputTensor(input);
  const auto out_idx = qnn_model_.AddOutputTensor(output);
  ASSERT_TRUE(qnn_model_.SetInputData<std::int32_t>(in_idx, all_inputs));
  ASSERT_TRUE(qnn_model_.Execute());

  const auto out = qnn_model_.GetOutputData<float>(out_idx);
  ASSERT_TRUE(out.has_value());
  ASSERT_EQ(out->size(), all_inputs.size());

  std::ostringstream exact_mismatches;
  for (std::size_t i = 0; i < kExactInputs.size(); ++i) {
    const float expected = static_cast<float>(all_inputs[i]);
    if (FloatBits((*out)[i]) != FloatBits(expected)) {
      exact_mismatches << "[" << i << "] in=" << all_inputs[i]
                       << " actual=" << (*out)[i] << " expected=" << expected
                       << "; ";
    }
  }
  EXPECT_EQ(exact_mismatches.str(), "");

  std::ostringstream ulp_mismatches;
  for (std::size_t i = kExactInputs.size(); i < all_inputs.size(); ++i) {
    const float expected = static_cast<float>(all_inputs[i]);
    const std::uint32_t ulp = UlpDiff((*out)[i], expected);
    if (ulp > 1u) {
      ulp_mismatches << "[" << i << "] in=" << all_inputs[i]
                     << " actual=" << (*out)[i] << " expected=" << expected
                     << " ulp=" << ulp << "; ";
    }
  }
  EXPECT_EQ(ulp_mismatches.str(), "");
}

TEST_P(QnnModelTest, BuildCastBoolToInt32) {
  const std::vector<std::uint32_t> kDims{4};
  auto& input = tensor_pool_.CreateInputTensorWithName(
      "input", QNN_DATATYPE_BOOL_8, {}, kDims);
  auto& output = tensor_pool_.CreateOutputTensorWithName(
      "output", QNN_DATATYPE_INT_32, {}, kDims);

  auto ops = ::qnn::BuildCastOp(tensor_pool_, {input}, {output},
                                ::qnn::BackendType::kHtpBackend);
  ASSERT_EQ(ops.size(), 1u);
  EXPECT_EQ(ops[0].GetOpCode(), ::qnn::QnnOpCode::kCast);

  qnn_model_.MoveOpsToGraph(std::move(ops));
  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

  const auto in_idx = qnn_model_.AddInputTensor(input);
  const auto out_idx = qnn_model_.AddOutputTensor(output);
  ASSERT_TRUE(
      qnn_model_.SetInputData<bool>(in_idx, {false, true, false, true}));
  ASSERT_TRUE(qnn_model_.Execute());

  const auto out = qnn_model_.GetOutputData<std::int32_t>(out_idx);
  ASSERT_TRUE(out.has_value());
  EXPECT_THAT(*out, ElementsAre(Eq(0), Eq(1), Eq(0), Eq(1)));
}

TEST_P(QnnModelTest, BuildCastFloat32ToInt32) {
  const std::vector<std::uint32_t> kDims{4};
  auto& input = tensor_pool_.CreateInputTensorWithName(
      "input", QNN_DATATYPE_FLOAT_32, {}, kDims);
  auto& output = tensor_pool_.CreateOutputTensorWithName(
      "output", QNN_DATATYPE_INT_32, {}, kDims);

  auto ops = ::qnn::BuildCastOp(tensor_pool_, {input}, {output},
                                ::qnn::BackendType::kHtpBackend);
  ASSERT_EQ(ops.size(), 1u);
  EXPECT_EQ(ops[0].GetOpCode(), ::qnn::QnnOpCode::kCast);

  qnn_model_.MoveOpsToGraph(std::move(ops));
  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  ASSERT_TRUE(qnn_model_.Finalize());

  const auto in_idx = qnn_model_.AddInputTensor(input);
  const auto out_idx = qnn_model_.AddOutputTensor(output);
  ASSERT_TRUE(
      qnn_model_.SetInputData<float>(in_idx, {0.0f, 1.9f, -1.9f, 999.9f}));
  ASSERT_TRUE(qnn_model_.Execute());

  const auto out = qnn_model_.GetOutputData<std::int32_t>(out_idx);
  ASSERT_TRUE(out.has_value());
  EXPECT_THAT(*out, ElementsAre(Eq(0), Eq(1), Eq(-1), Eq(999)));
}

class CastOpBuilderExecutionTest : public QnnModelTest {};

INSTANTIATE_TEST_SUITE_P(, CastOpBuilderExecutionTest,
                         GetHtpAndLpaiQnnModelParams(), QnnTestPrinter);

TEST_P(CastOpBuilderExecutionTest, BuildCastSfixed8ToSfixed8) {
  const auto& options = std::get<0>(GetParam());
  const ::qnn::ScaleOffsetQuantizeParamsWrapper quant{0.5f, 0};
  const std::vector<std::int8_t> kInputs = {-10, -1, 0, 1, 10, 127};
  const std::vector<std::uint32_t> kDims{
      1, 1, 1, static_cast<std::uint32_t>(kInputs.size())};
  auto& input = tensor_pool_.CreateInputTensorWithName(
      "input", QNN_DATATYPE_SFIXED_POINT_8, quant, kDims);
  auto& output = tensor_pool_.CreateOutputTensorWithName(
      "output", QNN_DATATYPE_SFIXED_POINT_8, quant, kDims);

  auto ops = ::qnn::BuildCastOp(tensor_pool_, {input}, {output},
                                options.GetBackendType());
  ASSERT_EQ(ops.size(), 1u);
  EXPECT_EQ(ops[0].GetOpCode(), ::qnn::QnnOpCode::kCast);

  qnn_model_.MoveOpsToGraph(std::move(ops));
  ASSERT_TRUE(qnn_model_.ValidateOpConfig());
  if (options.GetBackendType() == ::qnn::BackendType::kLpaiBackend) {
    auto graph_configs = qnn_backend_ptr_->BuildGraphConfigs(options, "test");
    auto configs = graph_configs.GetNullTerminatedConfigs();
    ASSERT_TRUE(qnn_model_.Finalize(configs.data()));
  } else {
    ASSERT_TRUE(qnn_model_.Finalize());
  }

  const auto in_idx = qnn_model_.AddInputTensor(input);
  const auto out_idx = qnn_model_.AddOutputTensor(output);
  ASSERT_TRUE(qnn_model_.SetInputData<std::int8_t>(in_idx, kInputs));
  ASSERT_TRUE(qnn_model_.Execute());

  const auto out = qnn_model_.GetOutputData<std::int8_t>(out_idx);
  ASSERT_TRUE(out.has_value());
  EXPECT_EQ(*out, kInputs);
}

}  // namespace
}  // namespace litert::qnn
