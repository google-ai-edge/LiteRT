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

#include "ml_drift_delegate/delegate/composite/hc_kernel.h"

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::testing::Combine;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

class HcKernelTest : public ::ml_drift::FloatTest {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type)) {
      GTEST_SKIP() << "Unsupported storage type.";
    }
  }

  ::ml_drift::TensorDescriptor Desc(const ::ml_drift::BHWC& shape,
                                    ::ml_drift::DataType dtype) const {
    const ::ml_drift::Layout layout =
        shape.b > 1 ? ::ml_drift::Layout::kBHWC : ::ml_drift::Layout::kHWC;
    ::ml_drift::TensorDescriptor desc(dtype, storage(), layout);
    desc.SetBHWCShape(shape);
    return desc;
  }

  ::ml_drift::TensorDescriptor Desc(const ::ml_drift::BHWC& shape) const {
    return Desc(shape, ::ml_drift::DeduceDataTypeFromPrecision(precision()));
  }

  float Tol() const {
    return precision() == ::ml_drift::CalculationsPrecision::kF32 ? 1e-4f
                                                                  : 2e-2f;
  }
};

float Val(int i, float a, float b) {
  return a * std::sin(0.37f * static_cast<float>(i) + b);
}

absl::Status ExpectNear(const std::vector<float>& got,
                        const std::vector<float>& want, float tol) {
  if (got.size() != want.size()) {
    return absl::InternalError("size mismatch");
  }
  for (size_t i = 0; i < got.size(); ++i) {
    const float bound = tol * (1.0f + std::fabs(want[i]));
    if (!(std::fabs(got[i] - want[i]) <= bound)) {
      return absl::InternalError(
          absl::StrCat("mismatch at ", i, ": got ", got[i], " want ", want[i]));
    }
  }
  return absl::OkStatus();
}

absl::Status RunHcNormGrouped(HcKernelTest& t, int tokens, int hc, int d) {
  const int c = hc * d;
  const float eps = 1e-6f;
  std::vector<float> x(tokens * c), w(c);
  for (int i = 0; i < tokens * c; ++i) x[i] = Val(i, 2.0f, 0.1f);
  for (int i = 0; i < c; ++i) w[i] = 1.0f + Val(i, 0.5f, 1.3f);

  auto src = t.Desc(::ml_drift::BHWC(tokens, 1, hc, d));
  auto weight =
      t.Desc(::ml_drift::BHWC(1, 1, 1, c), ::ml_drift::DataType::kFloat32);
  auto dst = t.Desc(::ml_drift::BHWC(1, 1, tokens, c));
  src.UploadData(x.data());
  weight.UploadData(w.data());
  auto op = CreateHcNormOp(src, weight, dst, hc, eps);
  ABSL_RETURN_IF_ERROR(
      exec_env->ExecuteGPUOperation({&src, &weight}, {&dst}, std::move(op)));
  std::vector<float> got(tokens * c);
  dst.DownloadData(got.data());

  std::vector<float> want(tokens * c);
  for (int s = 0; s < tokens; ++s) {
    for (int g = 0; g < hc; ++g) {
      double sq = 0.0;
      for (int k = 0; k < d; ++k) {
        const float v = x[s * c + g * d + k];
        sq += v * v;
      }
      const float inv = 1.0f / std::sqrt(static_cast<float>(sq / d) + eps);
      for (int k = 0; k < d; ++k) {
        const int idx = s * c + g * d + k;
        want[idx] = x[idx] * inv * w[g * d + k];
      }
    }
  }
  return ExpectNear(got, want, t.Tol());
}

TEST_P(HcKernelTest, NormDecodeQwen4Shape) {
  ASSERT_OK(RunHcNormGrouped(*this, 1, 4, 2048));
}
TEST_P(HcKernelTest, NormPrefillGrouped) {
  ASSERT_OK(RunHcNormGrouped(*this, 3, 4, 2048));
}
TEST_P(HcKernelTest, NormSmallGrouped) {
  ASSERT_OK(RunHcNormGrouped(*this, 2, 4, 16));
}

absl::Status RunSwishSlice(HcKernelTest& t, int tokens, int k, int size,
                           float scale) {
  std::vector<float> x(tokens * k);
  for (int i = 0; i < tokens * k; ++i) x[i] = Val(i, 6.0f, 0.4f);
  auto src = t.Desc(::ml_drift::BHWC(1, 1, tokens, k));
  auto dst = t.Desc(::ml_drift::BHWC(1, 1, tokens, size));
  src.UploadData(x.data());
  auto op = CreateHcScaledSwishSliceOp(src, dst, scale);
  ABSL_RETURN_IF_ERROR(
      exec_env->ExecuteGPUOperation({&src}, {&dst}, std::move(op)));
  std::vector<float> got(tokens * size), want(tokens * size);
  dst.DownloadData(got.data());
  for (int s = 0; s < tokens; ++s) {
    for (int i = 0; i < size; ++i) {
      const float v = x[s * k + i] * scale;
      want[s * size + i] = v / (1.0f + std::exp(-v));
    }
  }
  return ExpectNear(got, want, t.Tol());
}

TEST_P(HcKernelTest, SwishSliceDecodeQwen4) {
  ASSERT_OK(RunSwishSlice(*this, 1, 260, 256, 1.0f));
}
TEST_P(HcKernelTest, SwishSlicePrefillScaled) {
  ASSERT_OK(RunSwishSlice(*this, 4, 260, 256, 0.25f));
}

absl::Status RunMixMean(HcKernelTest& t, int tokens, int hc, int d) {
  const int c = hc * d;
  std::vector<float> up(tokens * c), normed(tokens * c);
  for (int i = 0; i < tokens * c; ++i) {
    up[i] = Val(i, 4.0f, 0.2f);
    normed[i] = Val(i, 1.5f, 2.1f);
  }
  auto up_d = t.Desc(::ml_drift::BHWC(1, 1, tokens, c));
  auto n_d = t.Desc(::ml_drift::BHWC(1, 1, tokens, c));
  auto dst = t.Desc(::ml_drift::BHWC(1, 1, tokens, d));
  up_d.UploadData(up.data());
  n_d.UploadData(normed.data());
  auto op = CreateHcMixMeanOp(up_d, n_d, dst, hc);
  ABSL_RETURN_IF_ERROR(
      exec_env->ExecuteGPUOperation({&up_d, &n_d}, {&dst}, std::move(op)));
  std::vector<float> got(tokens * d), want(tokens * d, 0.0f);
  dst.DownloadData(got.data());
  for (int s = 0; s < tokens; ++s) {
    for (int k = 0; k < d; ++k) {
      float acc = 0.0f;
      for (int g = 0; g < hc; ++g) {
        const int idx = s * c + g * d + k;
        acc += normed[idx] / (1.0f + std::exp(-up[idx]));
      }
      want[s * d + k] = acc / hc;
    }
  }
  return ExpectNear(got, want, t.Tol());
}

TEST_P(HcKernelTest, MixMeanDecodeQwen4) {
  ASSERT_OK(RunMixMean(*this, 1, 4, 2048));
}
TEST_P(HcKernelTest, MixMeanPrefill) {
  ASSERT_OK(RunMixMean(*this, 3, 4, 256));
}

absl::Status RunInjectAdd(HcKernelTest& t, int tokens, int hc, int d,
                          int src_channels, int offset, float scale,
                          float gate_scale) {
  const int c = hc * d;
  std::vector<float> h(tokens * c), sub(tokens * d), src(tokens * src_channels);
  for (int i = 0; i < tokens * c; ++i) h[i] = Val(i, 3.0f, 0.7f);
  for (int i = 0; i < tokens * d; ++i) sub[i] = Val(i, 2.0f, 1.9f);
  for (int i = 0; i < tokens * src_channels; ++i) src[i] = Val(i, 5.0f, 0.3f);

  auto h_d = t.Desc(::ml_drift::BHWC(tokens, 1, hc, d));
  auto sub_d = t.Desc(::ml_drift::BHWC(1, 1, tokens, d));
  auto src_d = t.Desc(::ml_drift::BHWC(1, 1, tokens, src_channels));
  auto dst = t.Desc(::ml_drift::BHWC(tokens, 1, hc, d));
  h_d.UploadData(h.data());
  sub_d.UploadData(sub.data());
  src_d.UploadData(src.data());
  auto op = CreateHcInjectAddOp(h_d, sub_d, src_d, dst, hc, offset, scale,
                                gate_scale);
  ABSL_RETURN_IF_ERROR(exec_env->ExecuteGPUOperation({&h_d, &sub_d, &src_d},
                                                     {&dst}, std::move(op)));
  std::vector<float> got(tokens * c), want(tokens * c);
  dst.DownloadData(got.data());
  for (int s = 0; s < tokens; ++s) {
    for (int g = 0; g < hc; ++g) {
      const float logit = src[s * src_channels + offset + g] * scale;
      const float gate = gate_scale / (1.0f + std::exp(-logit));
      for (int k = 0; k < d; ++k) {
        const int idx = s * c + g * d + k;
        want[idx] = h[idx] + sub[s * d + k] * gate;
      }
    }
  }
  return ExpectNear(got, want, t.Tol());
}

TEST_P(HcKernelTest, InjectAddDecodeQwen4) {
  ASSERT_OK(RunInjectAdd(*this, 1, 4, 2048, 260, 256, 1.0f, 2.0f));
}
TEST_P(HcKernelTest, InjectAddPrefill) {
  ASSERT_OK(RunInjectAdd(*this, 3, 4, 64, 260, 256, 1.0f, 2.0f));
}

absl::Status RunInjectAddNorm(HcKernelTest& t, int tokens, int hc, int d,
                              int src_channels, int offset, float scale,
                              float gate_scale) {
  const int c = hc * d;
  const float eps = 1e-6f;
  std::vector<float> h(tokens * c), sub(tokens * d), src(tokens * src_channels),
      w(c);
  for (int i = 0; i < tokens * c; ++i) h[i] = Val(i, 3.0f, 0.7f);
  for (int i = 0; i < tokens * d; ++i) sub[i] = Val(i, 2.0f, 1.9f);
  for (int i = 0; i < tokens * src_channels; ++i) src[i] = Val(i, 5.0f, 0.3f);
  for (int i = 0; i < c; ++i) w[i] = 1.0f + Val(i, 0.4f, 0.9f);

  auto h_d = t.Desc(::ml_drift::BHWC(tokens, 1, hc, d));
  auto sub_d = t.Desc(::ml_drift::BHWC(1, 1, tokens, d));
  auto src_d = t.Desc(::ml_drift::BHWC(1, 1, tokens, src_channels));
  auto w_d =
      t.Desc(::ml_drift::BHWC(1, 1, 1, c), ::ml_drift::DataType::kFloat32);
  auto h_next_d = t.Desc(::ml_drift::BHWC(tokens, 1, hc, d));
  auto norm_d = t.Desc(::ml_drift::BHWC(1, 1, tokens, c));
  h_d.UploadData(h.data());
  sub_d.UploadData(sub.data());
  src_d.UploadData(src.data());
  w_d.UploadData(w.data());

  auto op = CreateHcInjectAddNormOp(h_d, sub_d, src_d, w_d, h_next_d, norm_d,
                                    hc, offset, scale, gate_scale, eps);
  ABSL_RETURN_IF_ERROR(exec_env->ExecuteGPUOperation(
      {&h_d, &sub_d, &src_d, &w_d}, {&h_next_d, &norm_d}, std::move(op)));
  std::vector<float> got_h(tokens * c), got_norm(tokens * c);
  h_next_d.DownloadData(got_h.data());
  norm_d.DownloadData(got_norm.data());

  std::vector<float> want_h(tokens * c), want_norm(tokens * c);
  for (int s = 0; s < tokens; ++s) {
    for (int g = 0; g < hc; ++g) {
      const float logit = src[s * src_channels + offset + g] * scale;
      const float gate = gate_scale / (1.0f + std::exp(-logit));
      double sq = 0.0;
      for (int k = 0; k < d; ++k) {
        const int idx = s * c + g * d + k;
        const float hv = h[idx] + sub[s * d + k] * gate;
        want_h[idx] = hv;
        sq += hv * hv;
      }
      const float inv = 1.0f / std::sqrt(static_cast<float>(sq / d) + eps);
      for (int k = 0; k < d; ++k) {
        const int idx = s * c + g * d + k;
        want_norm[idx] = want_h[idx] * inv * w[g * d + k];
      }
    }
  }
  ABSL_RETURN_IF_ERROR(ExpectNear(got_h, want_h, t.Tol()));
  return ExpectNear(got_norm, want_norm, t.Tol());
}

TEST_P(HcKernelTest, InjectAddNormDecodeQwen4) {
  ASSERT_OK(RunInjectAddNorm(*this, 1, 4, 2048, 260, 256, 1.0f, 2.0f));
}
TEST_P(HcKernelTest, InjectAddNormPrefillQwen4) {
  ASSERT_OK(RunInjectAddNorm(*this, 3, 4, 2048, 260, 256, 1.0f, 2.0f));
}
TEST_P(HcKernelTest, InjectAddNormSmall) {
  ASSERT_OK(RunInjectAddNorm(*this, 2, 4, 16, 20, 16, 0.25f, 2.0f));
}

INSTANTIATE_TEST_SUITE_P(
    HcKernelTestSuite, HcKernelTest,
    Combine(ValuesIn({::ml_drift::CalculationsPrecision::kF32,
                      ::ml_drift::CalculationsPrecision::kF16}),
            ValuesIn({::ml_drift::TensorStorageType::kBuffer})),
    [](const TestParamInfo<HcKernelTest::ParamType>& info) {
      return ::ml_drift::ToString(info.param);
    });

}  // namespace
}  // namespace litert::ml_drift
