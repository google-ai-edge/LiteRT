// Copyright 2026 Google LLC.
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

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include <gmock/gmock.h>  // NOLINT
#include <gtest/gtest.h>
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/builders/gather_op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/qnn_model.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"  // IWYU pragma: keep
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "litert/vendors/qualcomm/qnn_backend_test/test_utils.h"

namespace litert::qnn {
namespace {

using ::testing::Pointwise;

template <typename T>
std::vector<T> ComputeReferenceGather(
    const std::vector<T>& params, const std::vector<std::uint32_t>& params_dims,
    const std::vector<std::int32_t>& indices,
    const std::vector<std::uint32_t>& indices_dims, std::int32_t axis) {
  const std::int32_t norm_axis =
      axis >= 0 ? axis : axis + static_cast<std::int32_t>(params_dims.size());
  std::size_t outer = 1;
  for (std::int32_t i = 0; i < norm_axis; ++i) {
    outer *= params_dims[i];
  }
  const std::size_t axis_dim = params_dims[norm_axis];
  std::size_t inner = 1;
  for (std::size_t i = static_cast<std::size_t>(norm_axis) + 1;
       i < params_dims.size(); ++i) {
    inner *= params_dims[i];
  }
  std::size_t num_indices = 1;
  for (auto d : indices_dims) {
    num_indices *= d;
  }

  std::vector<T> out(outer * num_indices * inner);
  for (std::size_t o = 0; o < outer; ++o) {
    for (std::size_t idx_pos = 0; idx_pos < num_indices; ++idx_pos) {
      const std::size_t src_idx = static_cast<std::size_t>(indices[idx_pos]);
      for (std::size_t in = 0; in < inner; ++in) {
        out[(o * num_indices + idx_pos) * inner + in] =
            params[(o * axis_dim + src_idx) * inner + in];
      }
    }
  }
  return out;
}

std::vector<std::uint32_t> ComputeGatherOutputDims(
    const std::vector<std::uint32_t>& params_dims,
    const std::vector<std::uint32_t>& indices_dims, std::int32_t axis) {
  const std::int32_t norm_axis =
      axis >= 0 ? axis : axis + static_cast<std::int32_t>(params_dims.size());
  std::vector<std::uint32_t> out_dims;
  for (std::int32_t i = 0; i < norm_axis; ++i) {
    out_dims.push_back(params_dims[i]);
  }
  for (auto d : indices_dims) {
    out_dims.push_back(d);
  }
  for (std::size_t i = static_cast<std::size_t>(norm_axis) + 1;
       i < params_dims.size(); ++i) {
    out_dims.push_back(params_dims[i]);
  }
  return out_dims;
}

template <typename T>
void RunGatherTest(::qnn::TensorPool& tensor_pool, ::qnn::QnnModel& qnn_model,
                   ::qnn::QnnBackend* qnn_backend,
                   const ::qnn::Options& options, Qnn_DataType_t data_type,
                   const ::qnn::QuantizeParamsWrapperVariant& quant_params,
                   const std::vector<std::uint32_t>& params_dims,
                   const std::vector<std::uint32_t>& indices_dims,
                   std::int32_t axis, bool static_indices, bool static_params,
                   std::size_t expected_num_ops) {
  const std::int32_t norm_axis =
      axis >= 0 ? axis : axis + static_cast<std::int32_t>(params_dims.size());
  const auto output_dims =
      ComputeGatherOutputDims(params_dims, indices_dims, norm_axis);
  std::size_t num_params = 1;
  for (auto d : params_dims) num_params *= d;
  std::size_t num_indices = 1;
  for (auto d : indices_dims) num_indices *= d;

  std::vector<T> params_data(num_params);
  for (std::size_t i = 0; i < num_params; ++i) {
    params_data[i] = static_cast<T>((static_cast<int>(i) % 100) + 1);
  }
  std::vector<std::int32_t> indices_data(num_indices);
  for (std::size_t i = 0; i < num_indices; ++i) {
    indices_data[i] =
        static_cast<std::int32_t>((i * 3 + 1) % params_dims[norm_axis]);
  }

  ::qnn::TensorWrapper* params_tensor_ptr = nullptr;
  if (static_params) {
    params_tensor_ptr = &tensor_pool.CreateStaticTensor(
        data_type, quant_params, params_dims, params_data.size() * sizeof(T),
        params_data.data());
  } else {
    params_tensor_ptr = &tensor_pool.CreateInputTensorWithName(
        "params", data_type, quant_params, params_dims);
  }

  ::qnn::TensorWrapper* indices_tensor_ptr = nullptr;
  if (static_indices) {
    indices_tensor_ptr = &tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_INT_32, {}, indices_dims,
        indices_data.size() * sizeof(std::int32_t), indices_data.data());
  } else {
    indices_tensor_ptr = &tensor_pool.CreateInputTensorWithName(
        "indices", QNN_DATATYPE_INT_32, {}, indices_dims);
  }

  auto& output_tensor = tensor_pool.CreateOutputTensorWithName(
      "output", data_type, quant_params, output_dims);

  auto ops = ::qnn::BuildGatherOp(
      tensor_pool, {*params_tensor_ptr, *indices_tensor_ptr}, {output_tensor},
      axis, /*batch_dims=*/0, options.GetBackendType());
  ASSERT_EQ(ops.size(), expected_num_ops);

  qnn_model.MoveOpsToGraph(std::move(ops));
  ASSERT_TRUE(qnn_model.ValidateOpConfig());
  if (options.GetBackendType() == ::qnn::BackendType::kLpaiBackend) {
    auto graph_configs = qnn_backend->BuildGraphConfigs(options, "test");
    auto configs = graph_configs.GetNullTerminatedConfigs();
    ASSERT_TRUE(qnn_model.Finalize(configs.data()));
  } else {
    ASSERT_TRUE(qnn_model.Finalize());
  }

  int params_idx = -1;
  if (!static_params) {
    params_idx = qnn_model.AddInputTensor(*params_tensor_ptr);
  }
  int indices_idx = -1;
  if (!static_indices) {
    indices_idx = qnn_model.AddInputTensor(*indices_tensor_ptr);
  }
  const auto output_idx = qnn_model.AddOutputTensor(output_tensor);

  if (!static_params) {
    qnn_model.SetInputData<T>(params_idx, params_data);
  }
  if (!static_indices) {
    qnn_model.SetInputData<std::int32_t>(indices_idx, indices_data);
  }
  ASSERT_TRUE(qnn_model.Execute());

  const auto output_data = qnn_model.GetOutputData<T>(output_idx);
  ASSERT_TRUE(output_data);
  const auto expected = ComputeReferenceGather<T>(
      params_data, params_dims, indices_data, indices_dims, norm_axis);
  EXPECT_THAT(output_data.value(), Pointwise(testing::Eq(), expected));
}

// Verify unaffected non-quantized INT32 Gather lowers to a single op on HTP.
TEST_P(QnnModelTest, Gather3DInt32Axis2Static2DIndices1x3SingleOp) {
  RunGatherTest<std::int32_t>(tensor_pool_, qnn_model_, qnn_backend_ptr_.get(),
                              std::get<0>(GetParam()), QNN_DATATYPE_INT_32, {},
                              {5, 2, 4}, {1, 3}, /*axis=*/2,
                              /*static_indices=*/true, /*static_params=*/false,
                              /*expected_num_ops=*/1);
}

// Verify non-HTP backends do not apply the HTP-specific Gather workaround.
TEST(GatherOpBuilderTest, NonHtpBackendsLowerToSingleGatherOp) {
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  const std::vector<std::int32_t> kIndices = {1, 0, 2};
  for (const auto backend_type :
       {::qnn::BackendType::kGpuBackend, ::qnn::BackendType::kDspBackend,
        ::qnn::BackendType::kIrBackend, ::qnn::BackendType::kLpaiBackend}) {
    ::qnn::TensorPool tensor_pool;
    auto& params = tensor_pool.CreateInputTensorWithName(
        "params", QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4});
    auto& indices = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_INT_32, {}, {1, 3}, kIndices.size() * sizeof(std::int32_t),
        kIndices.data());
    auto& output = tensor_pool.CreateOutputTensorWithName(
        "output", QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 1, 3});

    auto ops = ::qnn::BuildGatherOp(tensor_pool, {params, indices}, {output},
                                    /*axis=*/2, /*batch_dims=*/0, backend_type);
    EXPECT_EQ(ops.size(), 1u);
  }
}

// Verify HTP (SM8650/SM8750/SM8850) and LPAI (v5/SM8750 and v6/SM8850)
// compilation and numerical execution across 3D quantized Gather variants.
class QnnGatherHtpAndLpaiTest : public QnnModelTest {};

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8Axis2Static2DIndices1x3) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 2 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 3}, /*axis=*/2,
      /*static_indices=*/true, /*static_params=*/false, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8NegativeAxisStatic2DIndices1x3) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 2 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 3}, /*axis=*/-1,
      /*static_indices=*/true, /*static_params=*/false, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8Axis2Dynamic2DIndices1x3) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 3 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 3}, /*axis=*/2,
      /*static_indices=*/false, /*static_params=*/false, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest,
       Gather3DInt8StaticParamsAxis2Dynamic2DIndices1x3) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 3 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 3}, /*axis=*/2,
      /*static_indices=*/false, /*static_params=*/true, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DUint8Axis2Static2DIndices1x3) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 2 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 128};
  RunGatherTest<std::uint8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_UFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 3}, /*axis=*/2,
      /*static_indices=*/true, /*static_params=*/false, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8Axis2Static2DIndices1x1) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 2 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 1}, /*axis=*/2,
      /*static_indices=*/true, /*static_params=*/false, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8Axis2Static2DIndices1x32) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 2 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 32}, /*axis=*/2,
      /*static_indices=*/true, /*static_params=*/false, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8Dim1OneAxis2Static2DIndices1x3) {
  const auto& options = std::get<0>(GetParam());
  const std::size_t expected_ops =
      options.GetBackendType() == ::qnn::BackendType::kHtpBackend ? 2 : 1;
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 1, 4}, {1, 3}, /*axis=*/2,
      /*static_indices=*/true, /*static_params=*/false, expected_ops);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8Axis2Static2DIndices2x3SingleOp) {
  const auto& options = std::get<0>(GetParam());
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {2, 3}, /*axis=*/2,
      /*static_indices=*/true, /*static_params=*/false, /*expected_num_ops=*/1);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt8Axis1Static2DIndices1x3SingleOp) {
  const auto& options = std::get<0>(GetParam());
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4}, {1, 3}, /*axis=*/1,
      /*static_indices=*/true, /*static_params=*/false, /*expected_num_ops=*/1);
}

TEST_P(QnnGatherHtpAndLpaiTest, Gather3DInt16Axis2Static2DIndices1x3SingleOp) {
  const auto& options = std::get<0>(GetParam());
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int16_t>(
      tensor_pool_, qnn_model_, qnn_backend_ptr_.get(), options,
      QNN_DATATYPE_SFIXED_POINT_16, kQuant, {5, 2, 4}, {1, 3}, /*axis=*/2,
      /*static_indices=*/true, /*static_params=*/false, /*expected_num_ops=*/1);
}

auto GetHtpAndLpaiGatherParams() {
  ::qnn::Options lpai_options;
  lpai_options.SetBackendType(::qnn::BackendType::kLpaiBackend);
  lpai_options.SetLpaiTarget(::qnn::LpaiTarget::kX86);
#if defined(__ANDROID__)
  const char* kSoc = nullptr;
  return ::testing::Values(std::make_tuple(GetTestingDefaultQnnOptions(), kSoc),
                           std::make_tuple(lpai_options, kSoc));
#else
  return ::testing::Values(
      std::make_tuple(GetTestingDefaultQnnOptions(), "SM8650"),
      std::make_tuple(GetTestingDefaultQnnOptions(), "SM8750"),
      std::make_tuple(GetTestingDefaultQnnOptions(), "SM8850"),
      std::make_tuple(lpai_options, "SM8750"),
      std::make_tuple(lpai_options, "SM8850"));
#endif
}

INSTANTIATE_TEST_SUITE_P(, QnnGatherHtpAndLpaiTest, GetHtpAndLpaiGatherParams(),
                         QnnTestPrinter);

// Verify the workaround is preserved under HTP O3 optimization (matching ATS)
// and across SM8450..SM8850.
class QnnGatherO3Test : public QnnModelTest {};

::qnn::Options GetO3QnnOptions() {
  ::qnn::Options options = GetTestingDefaultQnnOptions();
  options.SetOptimizationLevel(
      ::qnn::OptimizationLevel::kHtpOptimizeForInferenceO3);
  return options;
}

auto GetO3QnnModelParams() {
#if defined(__x86_64__) || defined(_M_X64)
  static constexpr std::array<const char*, 4> kSocs = {"SM8450", "SM8650",
                                                       "SM8750", "SM8850"};
#else
  static constexpr std::array<const char*, 1> kSocs = {nullptr};
#endif
  return ::testing::Combine(::testing::Values(GetO3QnnOptions()),
                            ::testing::ValuesIn(kSocs));
}

TEST_P(QnnGatherO3Test, Gather3DInt8Axis2Static2DIndices1x3O3) {
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(tensor_pool_, qnn_model_, qnn_backend_ptr_.get(),
                             std::get<0>(GetParam()),
                             QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4},
                             {1, 3}, /*axis=*/2, /*static_indices=*/true,
                             /*static_params=*/false, /*expected_num_ops=*/2);
}

TEST_P(QnnGatherO3Test, Gather3DInt8Axis2Dynamic2DIndices1x3O3) {
  const auto kQuant = ::qnn::ScaleOffsetQuantizeParamsWrapper{0.02f, 0};
  RunGatherTest<std::int8_t>(tensor_pool_, qnn_model_, qnn_backend_ptr_.get(),
                             std::get<0>(GetParam()),
                             QNN_DATATYPE_SFIXED_POINT_8, kQuant, {5, 2, 4},
                             {1, 3}, /*axis=*/2, /*static_indices=*/false,
                             /*static_params=*/false, /*expected_num_ops=*/3);
}

INSTANTIATE_TEST_SUITE_P(, QnnGatherO3Test, GetO3QnnModelParams(),
                         QnnTestPrinter);

}  // namespace
}  // namespace litert::qnn
