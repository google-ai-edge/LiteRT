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

#include "ml_drift_delegate/delegate/composite/l2_clip_kernel.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/l2_clip_parser.h"

namespace litert::ml_drift {
namespace {

using ::testing::Combine;
using ::testing::ValuesIn;

class L2ClipFloatTest : public ::ml_drift::FloatTest {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type)) {
      GTEST_SKIP() << "Unsupported data type: "
                   << ::ml_drift::ToString(data_type)
                   << " storage type: " << ::ml_drift::ToString(storage());
    }
  }
};

absl::Status RunL2ClipTest(::ml_drift::TestExecutionEnvironment& env,
                           ::ml_drift::CalculationsPrecision precision,
                           ::ml_drift::TensorStorageType storage, int seq_len,
                           int num_heads, int head_dim, float threshold,
                           bool with_scale, bool with_tau) {
  const ::ml_drift::DataType data_type =
      ::ml_drift::DeduceDataTypeFromPrecision(precision);

  ::ml_drift::TensorDescriptor src_desc(data_type, storage,
                                        ::ml_drift::Layout::kBHWC);
  src_desc.SetBHWCShape(::ml_drift::BHWC(1, seq_len, num_heads, head_dim));

  std::unique_ptr<::ml_drift::TensorDescriptor> scale_desc;
  if (with_scale) {
    scale_desc = std::make_unique<::ml_drift::TensorDescriptor>(
        data_type, storage, ::ml_drift::Layout::kBHWC);
    scale_desc->SetBHWCShape(::ml_drift::BHWC(1, 1, num_heads, head_dim));
  }

  std::unique_ptr<::ml_drift::TensorDescriptor> tau_desc;
  if (with_tau) {
    tau_desc = std::make_unique<::ml_drift::TensorDescriptor>(
        data_type, storage, ::ml_drift::Layout::kBHWC);
    tau_desc->SetBHWCShape(::ml_drift::BHWC(1, seq_len, 1, 1));
  }

  ::ml_drift::TensorDescriptor dst_desc(data_type, storage,
                                        ::ml_drift::Layout::kBHWC);
  dst_desc.SetBHWCShape(::ml_drift::BHWC(1, seq_len, num_heads, head_dim));

  auto op = CreateFusedL2Clip(src_desc, scale_desc.get(), tau_desc.get(),
                              dst_desc, threshold);

  // Mix of clipped vectors (large norm), unclipped vectors (small norm), and an
  // all-zero vector (head 0 at token 0) to verify FP16/FP32 numerical safety.
  std::vector<float> src_data(seq_len * num_heads * head_dim, 0.0f);
  for (int t = 0; t < seq_len; ++t) {
    for (int h = 0; h < num_heads; ++h) {
      if (t == 0 && h == 0) continue;  // All-zero vector.
      const float amp = (h % 2 == 0) ? 12.0f : 0.25f;
      for (int d = 0; d < head_dim; ++d) {
        const float sign = ((t + h + d) % 2 == 0) ? 1.0f : -1.0f;
        src_data[(t * num_heads + h) * head_dim + d] =
            sign * amp * (0.5f + 0.1f * (d % 5));
      }
    }
  }

  std::vector<float> scale_data(num_heads * head_dim, 1.0f);
  if (with_scale) {
    for (int h = 0; h < num_heads; ++h) {
      for (int d = 0; d < head_dim; ++d) {
        scale_data[h * head_dim + d] = 0.8f + 0.05f * ((h + d) % 7);
      }
    }
    scale_desc->UploadData(scale_data.data());
  }

  std::vector<float> tau_data(seq_len, 1.0f);
  if (with_tau) {
    for (int t = 0; t < seq_len; ++t) {
      tau_data[t] = 1.0f + 0.15f * t;
    }
    tau_desc->UploadData(tau_data.data());
  }

  src_desc.UploadData(src_data.data());
  std::vector<float> zeros(seq_len * num_heads * head_dim, 0.0f);
  dst_desc.UploadData(zeros.data());

  std::vector<::ml_drift::TensorDescriptor*> srcs = {&src_desc};
  if (with_scale) srcs.push_back(scale_desc.get());
  if (with_tau) srcs.push_back(tau_desc.get());
  std::vector<::ml_drift::TensorDescriptor*> dsts = {&dst_desc};

  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(srcs, dsts, std::move(op)));

  std::vector<float> actual(seq_len * num_heads * head_dim);
  dst_desc.DownloadData(actual.data());

  const float eps =
      precision == ::ml_drift::CalculationsPrecision::kF32 ? 1e-4f : 5e-2f;
  for (int t = 0; t < seq_len; ++t) {
    for (int h = 0; h < num_heads; ++h) {
      double sq_sum = 0.0;
      std::vector<double> v(head_dim);
      for (int d = 0; d < head_dim; ++d) {
        double x = src_data[(t * num_heads + h) * head_dim + d];
        if (with_scale) x *= scale_data[h * head_dim + d];
        v[d] = x;
        sq_sum += x * x;
      }
      const double norm = std::sqrt(sq_sum);
      double factor = norm > threshold ? (threshold / norm) : 1.0;
      if (with_tau) factor *= tau_data[t];
      for (int d = 0; d < head_dim; ++d) {
        const float expected = static_cast<float>(v[d] * factor);
        const float got = actual[(t * num_heads + h) * head_dim + d];
        EXPECT_NEAR(got, expected, eps)
            << "Mismatch at t=" << t << " h=" << h << " d=" << d;
      }
    }
  }
  return absl::OkStatus();
}

TEST_P(L2ClipFloatTest, UnscaledDecodeAndPrefill) {
  ASSERT_OK(RunL2ClipTest(*exec_env, precision(), storage(), /*seq_len=*/1,
                          /*num_heads=*/8, /*head_dim=*/128,
                          /*threshold=*/22.627417f, /*with_scale=*/false,
                          /*with_tau=*/false));
  ASSERT_OK(RunL2ClipTest(*exec_env, precision(), storage(), /*seq_len=*/4,
                          /*num_heads=*/8, /*head_dim=*/16,
                          /*threshold=*/8.0f, /*with_scale=*/false,
                          /*with_tau=*/false));
}

TEST_P(L2ClipFloatTest, ScaledAndLogScaled) {
  ASSERT_OK(RunL2ClipTest(*exec_env, precision(), storage(), /*seq_len=*/1,
                          /*num_heads=*/24, /*head_dim=*/128,
                          /*threshold=*/22.627417f, /*with_scale=*/true,
                          /*with_tau=*/false));
  ASSERT_OK(RunL2ClipTest(*exec_env, precision(), storage(), /*seq_len=*/4,
                          /*num_heads=*/24, /*head_dim=*/16,
                          /*threshold=*/8.0f, /*with_scale=*/true,
                          /*with_tau=*/true));
}

TEST_P(L2ClipFloatTest, PartialChannelSlice) {
  ASSERT_OK(RunL2ClipTest(*exec_env, precision(), storage(), /*seq_len=*/2,
                          /*num_heads=*/4, /*head_dim=*/6,
                          /*threshold=*/3.5f, /*with_scale=*/true,
                          /*with_tau=*/true));
}

TEST_P(L2ClipFloatTest, PartialChannelSliceMasksPaddedTailLanesToZero) {
  if (precision() == ::ml_drift::CalculationsPrecision::kF16) {
    GTEST_SKIP() << "Raw float4 tail-lane inspection uses FP32 storage.";
  }
  constexpr int kDim = 6;  // rem == 2 -> final slice lanes 2 and 3 are padded.
  ::ml_drift::TensorDescriptor src_desc(::ml_drift::DataType::kFloat32,
                                        storage(), ::ml_drift::Layout::kBHWC);
  src_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, kDim));
  ::ml_drift::TensorDescriptor tau_desc(::ml_drift::DataType::kFloat32,
                                        storage(), ::ml_drift::Layout::kBHWC);
  tau_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, 1));
  ::ml_drift::TensorDescriptor dst_desc = src_desc;

  std::vector<float> src_data = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  src_desc.UploadData(src_data.data());
  // Poison padded tail lanes in the final slice with Inf and NaN so any
  // unmasked multiplication by tau=0.0f would write NaN into dst.
  const absl::Span<const uint8_t> src_bytes = src_desc.GetData();
  const auto* src_floats = reinterpret_cast<const float*>(src_bytes.data());
  std::vector<float> raw_src(src_floats,
                             src_floats + src_bytes.size() / sizeof(float));
  const int pad_idx_2 =
      src_desc.GetLinearIndex(src_desc.GetBHWDCShape(), 0, 0, 0, 0, 1, 2);
  const int pad_idx_3 =
      src_desc.GetLinearIndex(src_desc.GetBHWDCShape(), 0, 0, 0, 0, 1, 3);
  raw_src[pad_idx_2] = std::numeric_limits<float>::infinity();
  raw_src[pad_idx_3] = std::numeric_limits<float>::quiet_NaN();
  src_desc.UploadDataRaw<float>(raw_src);

  const float zero_tau = 0.0f;
  tau_desc.UploadData(&zero_tau);
  std::vector<float> zeros(kDim, 0.0f);
  dst_desc.UploadData(zeros.data());

  auto op = CreateFusedL2Clip(src_desc, /*scale_desc=*/nullptr, &tau_desc,
                              dst_desc, /*threshold=*/4.0f);
  ASSERT_OK(exec_env->ExecuteGPUOperation({&src_desc, &tau_desc}, {&dst_desc},
                                          std::move(op)));

  std::vector<float> actual(kDim);
  dst_desc.DownloadData(actual.data());
  for (int d = 0; d < kDim; ++d) {
    EXPECT_FLOAT_EQ(actual[d], 0.0f) << "d=" << d;
  }

  const absl::Span<const uint8_t> dst_bytes = dst_desc.GetData();
  const auto* dst_floats = reinterpret_cast<const float*>(dst_bytes.data());
  EXPECT_FLOAT_EQ(dst_floats[pad_idx_2], 0.0f);
  EXPECT_FLOAT_EQ(dst_floats[pad_idx_3], 0.0f);
}

TEST_P(L2ClipFloatTest, SmallThresholdDoesNotOverClipNearZeroVectors) {
  if (precision() == ::ml_drift::CalculationsPrecision::kF16) {
    GTEST_SKIP() << "1e-7f threshold underflows FP16 storage.";
  }
  constexpr int kSeq = 1;
  constexpr int kHeads = 3;
  constexpr int kDim = 4;
  constexpr float kThreshold = 1e-7f;

  ::ml_drift::TensorDescriptor src_desc(::ml_drift::DataType::kFloat32,
                                        storage(), ::ml_drift::Layout::kBHWC);
  src_desc.SetBHWCShape(::ml_drift::BHWC(1, kSeq, kHeads, kDim));
  ::ml_drift::TensorDescriptor dst_desc = src_desc;

  auto op = CreateFusedL2Clip(src_desc, /*scale_desc=*/nullptr,
                              /*tau_desc=*/nullptr, dst_desc, kThreshold);

  // Head 0: all zeros.
  // Head 1: norm = 5e-8 < threshold (must remain unclipped).
  // Head 2: norm = 2e-6 > threshold (must clip to norm == 1e-7).
  std::vector<float> src_data = {
      0.0f,  0.0f,  0.0f,  0.0f,
      2.5e-8f, -2.5e-8f, 2.5e-8f, -2.5e-8f,
      1.0e-6f, -1.0e-6f, 1.0e-6f, -1.0e-6f,
  };
  src_desc.UploadData(src_data.data());
  std::vector<float> zeros(src_data.size(), 0.0f);
  dst_desc.UploadData(zeros.data());

  ASSERT_OK(exec_env->ExecuteGPUOperation({&src_desc}, {&dst_desc},
                                          std::move(op)));
  std::vector<float> actual(src_data.size());
  dst_desc.DownloadData(actual.data());

  for (int d = 0; d < kDim; ++d) {
    EXPECT_FLOAT_EQ(actual[d], 0.0f);
    EXPECT_NEAR(actual[kDim + d], src_data[kDim + d], 1e-12f);
    const float expected_clipped =
        src_data[2 * kDim + d] * (kThreshold / 2e-6f);
    EXPECT_NEAR(actual[2 * kDim + d], expected_clipped, 1e-11f);
  }
}

TEST(L2ClipKernelValidationTest, RejectsLinearLayoutTensors) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  auto make_desc = [](const ::ml_drift::BHWC& shape,
                      ::ml_drift::Layout layout) {
    ::ml_drift::TensorDescriptor desc(::ml_drift::DataType::kFloat32,
                                      ::ml_drift::TensorStorageType::kBuffer,
                                      layout);
    desc.SetBHWCShape(shape);
    return desc;
  };
  ::ml_drift::ir::IrOp op(0);
  L2ClipAttributes attr;
  attr.threshold = 4.0f;
  op.attr = attr;

  // 1. Linear src.
  {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    auto src = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 1, 1, 8), ::ml_drift::Layout::kLinear));
    auto out = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 1, 1, 8), ::ml_drift::Layout::kHWC));
    ::ml_drift::ir::IrTensor src_ir(src.id);
    ::ml_drift::ir::IrTensor out_ir(out.id);
    EXPECT_THAT(CreateL2ClipFromIrOp({&src_ir}, {&out_ir}, op, &builder),
                ::testing::status::StatusIs(absl::StatusCode::kUnimplemented));
  }
  // 2. Linear output.
  {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    auto src = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 1, 1, 8), ::ml_drift::Layout::kHWC));
    auto out = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 1, 1, 8), ::ml_drift::Layout::kLinear));
    ::ml_drift::ir::IrTensor src_ir(src.id);
    ::ml_drift::ir::IrTensor out_ir(out.id);
    EXPECT_THAT(CreateL2ClipFromIrOp({&src_ir}, {&out_ir}, op, &builder),
                ::testing::status::StatusIs(absl::StatusCode::kUnimplemented));
  }
  // 3. Linear scale.
  {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    auto src = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 2, 1, 8), ::ml_drift::Layout::kHWC));
    auto scale = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 1, 1, 8), ::ml_drift::Layout::kLinear));
    auto out = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 2, 1, 8), ::ml_drift::Layout::kHWC));
    ::ml_drift::ir::IrTensor src_ir(src.id);
    ::ml_drift::ir::IrTensor scale_ir(scale.id);
    ::ml_drift::ir::IrTensor out_ir(out.id);
    EXPECT_THAT(
        CreateL2ClipFromIrOp({&src_ir, &scale_ir}, {&out_ir}, op, &builder),
        ::testing::status::StatusIs(absl::StatusCode::kUnimplemented));
  }
  // 4. Linear tau.
  {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    auto src = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 4, 2, 8), ::ml_drift::Layout::kHWC));
    auto tau = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 4, 1, 1), ::ml_drift::Layout::kLinear));
    auto out = builder.AddTensor(
        make_desc(::ml_drift::BHWC(1, 4, 2, 8), ::ml_drift::Layout::kHWC));
    ::ml_drift::ir::IrTensor src_ir(src.id);
    ::ml_drift::ir::IrTensor tau_ir(tau.id);
    ::ml_drift::ir::IrTensor out_ir(out.id);
    EXPECT_THAT(
        CreateL2ClipFromIrOp({&src_ir, &tau_ir}, {&out_ir}, op, &builder),
        ::testing::status::StatusIs(absl::StatusCode::kUnimplemented));
  }
}

TEST(L2ClipKernelValidationTest, RejectsMismatchedOutputShapeAnd5DDepth) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  ::ml_drift::ir::IrOp op(0);
  L2ClipAttributes attr;
  attr.threshold = 4.0f;
  op.attr = attr;

  // 1. Mismatched output shape.
  {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    ::ml_drift::TensorDescriptor src_desc(
        ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kHWC);
    src_desc.SetBHWCShape(::ml_drift::BHWC(1, 2, 4, 8));
    ::ml_drift::TensorDescriptor out_desc(
        ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kHWC);
    out_desc.SetBHWCShape(::ml_drift::BHWC(1, 2, 4, 16));
    auto src = builder.AddTensor(src_desc);
    auto out = builder.AddTensor(out_desc);
    ::ml_drift::ir::IrTensor src_ir(src.id);
    ::ml_drift::ir::IrTensor out_ir(out.id);
    EXPECT_THAT(
        CreateL2ClipFromIrOp({&src_ir}, {&out_ir}, op, &builder),
        ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // 2. 5D tensor with depth > 1.
  {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    ::ml_drift::TensorDescriptor desc5d(::ml_drift::DataType::kFloat32,
                                        ::ml_drift::TensorStorageType::kBuffer,
                                        ::ml_drift::Layout::kHWDC);
    desc5d.SetBHWDCShape(::ml_drift::BHWDC(1, 2, 4, 2, 8));
    auto src = builder.AddTensor(desc5d);
    auto out = builder.AddTensor(desc5d);
    ::ml_drift::ir::IrTensor src_ir(src.id);
    ::ml_drift::ir::IrTensor out_ir(out.id);
    EXPECT_THAT(
        CreateL2ClipFromIrOp({&src_ir}, {&out_ir}, op, &builder),
        ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

INSTANTIATE_TEST_SUITE_P(
    L2ClipFloatTestSuite, L2ClipFloatTest,
    Combine(ValuesIn({::ml_drift::CalculationsPrecision::kF32,
                      ::ml_drift::CalculationsPrecision::kF16}),
            ValuesIn({::ml_drift::TensorStorageType::kBuffer,
                      ::ml_drift::TensorStorageType::kTexture2D})),
    [](const ::testing::TestParamInfo<L2ClipFloatTest::ParamType>& info) {
      return ::ml_drift::ToString(info.param);
    });

}  // namespace
}  // namespace litert::ml_drift
