// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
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
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "litert/vendors/qualcomm/qnn_backend_test/test_utils.h"

namespace litert::qnn {
namespace {

using ::testing::ElementsAre;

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

}  // namespace
}  // namespace litert::qnn
