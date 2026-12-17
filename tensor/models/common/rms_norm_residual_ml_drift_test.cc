/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Parity tests for `RmsNormResidualRmsNorm` on ML Drift (OpenCL), covering
// 2-D coalesced prefill (`seq_len >= 16`), 1-D register-resident decode
// (`spt <= 16`), and 1-D loop fallback (`spt > 16`) with optional `norm2_scale`
// and static `output_clamp` bounds in both FP32 and FP16.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/source_location.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/datatypes.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/transformer_ops_graph.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_cl_model_runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"

namespace litert::tensor::models::common {
namespace {

using ::testing::FloatNear;
using ::testing::Pointwise;
using Runner = CompiledMlDriftModelRunner<MlDriftClBackend>;
using TensorMLD = Tensor<MlDriftMixinTag>;

bool DeviceAvailable() {
  MlDriftClBackend::Environment env;
  return MlDriftClBackend::InitEnvironment(&env).ok();
}

bool DeviceSupportsFp16() {
  MlDriftClBackend::Environment env;
  return MlDriftClBackend::InitEnvironment(&env).ok() &&
         env.IsSupported(ml_drift::CalculationsPrecision::kF16);
}

std::vector<float> FillPattern(int count, uint32_t seed, float scale) {
  std::vector<float> v(count);
  uint32_t s = seed;
  for (int i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(s >> 8) / static_cast<float>(1u << 24);
    v[i] = (u * 2.0f - 1.0f) * scale;
  }
  return v;
}

struct RmsNormResidualCase {
  int seq_len;
  int hidden_size;
  bool has_norm2;
  bool emit_residual;
  bool has_res_scale;
  std::optional<ActivationClampRange> clamp;
  ml_drift::CalculationsPrecision precision;
};

void Reference(const std::vector<float>& x, const std::vector<float>& res,
               const std::vector<float>& g1, const std::vector<float>& g2,
               float eps, float res_scale, const RmsNormResidualCase& c,
               std::vector<float>* out_normed,
               std::vector<float>* out_residual) {
  const int n = c.hidden_size;
  out_normed->resize(c.seq_len * n);
  out_residual->resize(c.seq_len * n);
  auto rms_norm = [&](absl::Span<const float> src,
                      absl::Span<const float> scale) {
    float sq = 0.0f;
    for (float v : src) sq += v * v;
    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(n) + eps);
    std::vector<float> y(n);
    for (int i = 0; i < n; ++i) y[i] = src[i] * inv * scale[i];
    return y;
  };
  for (int t = 0; t < c.seq_len; ++t) {
    const auto n1 = rms_norm(absl::MakeConstSpan(x).subspan(t * n, n), g1);
    std::vector<float> h(n);
    for (int i = 0; i < n; ++i) {
      h[i] = (n1[i] + res[t * n + i]) * res_scale;
      (*out_residual)[t * n + i] = h[i];
    }
    const std::vector<float> y = c.has_norm2 ? rms_norm(h, g2) : h;
    for (int i = 0; i < n; ++i) {
      float v = y[i];
      if (c.clamp.has_value()) {
        v = std::clamp(v, c.clamp->min, c.clamp->max);
      }
      (*out_normed)[t * n + i] = v;
    }
  }
}

class RmsNormResidualMlDriftTest
    : public ::testing::TestWithParam<RmsNormResidualCase> {};

TEST_P(RmsNormResidualMlDriftTest, MatchesReferenceAcrossPathsAndPrecision) {
  if (!DeviceAvailable()) {
    GTEST_SKIP() << "OpenCL device unavailable";
  }
  const RmsNormResidualCase& c = GetParam();
  if (c.precision == ml_drift::CalculationsPrecision::kF16 &&
      !DeviceSupportsFp16()) {
    GTEST_SKIP() << "OpenCL device lacks cl_khr_fp16";
  }

  constexpr float kEps = 1e-6f;
  constexpr float kResScale = 0.8f;
  const std::vector<float> x = FillPattern(c.seq_len * c.hidden_size, 11, 2.5f);
  const std::vector<float> res =
      FillPattern(c.seq_len * c.hidden_size, 22, 2.0f);
  const std::vector<float> g1 = FillPattern(c.hidden_size, 33, 1.4f);
  const std::vector<float> g2 = FillPattern(c.hidden_size, 44, 1.4f);

  const Shape act_shape = {1, c.seq_len, c.hidden_size};
  TensorMLD x_t({.name = "x", .type = Type::kFP32, .shape = act_shape});
  TensorMLD res_t({.name = "res", .type = Type::kFP32, .shape = act_shape});
  TensorMLD g1_t({.name = "g1",
                  .type = Type::kFP32,
                  .shape = {c.hidden_size},
                  .buffer = g1});
  TensorMLD g2_t(TensorHandle::Invalid());
  if (c.has_norm2) {
    g2_t = TensorMLD({.name = "g2",
                      .type = Type::kFP32,
                      .shape = {c.hidden_size},
                      .buffer = g2});
  }
  TensorMLD eps_t(
      {.name = "eps", .type = Type::kFP32, .shape = {1}, .buffer = kEps});
  TensorMLD rs_t(TensorHandle::Invalid());
  if (c.has_res_scale) {
    rs_t = TensorMLD(
        {.name = "rs", .type = Type::kFP32, .shape = {1}, .buffer = kResScale});
  }

  auto [normed_out, residual_out] = RmsNormResidualRmsNorm(
      x_t, res_t, g1_t, g2_t, eps_t, kEps, rs_t, c.emit_residual, c.clamp);
  ASSERT_THAT(normed_out.GetStatus(), IsOk());
  normed_out.SetName("normed_out");

  std::vector<TensorHandle> outputs = {normed_out};
  if (c.emit_residual) {
    ASSERT_THAT(residual_out.GetStatus(), IsOk());
    residual_out.SetName("residual_out");
    outputs.push_back(residual_out);
  } else {
    EXPECT_FALSE(residual_out.GetStatus().ok());
  }

  Runner runner({x_t, res_t}, outputs, c.precision);
  ASSERT_THAT(runner.BuildModel(), IsOk());
  EXPECT_EQ(runner.compile_timing().num_nodes, 1);

  TensorMLD x_fed(
      {.name = "x", .type = Type::kFP32, .shape = act_shape, .buffer = x});
  TensorMLD res_fed(
      {.name = "res", .type = Type::kFP32, .shape = act_shape, .buffer = res});
  ASSERT_THAT(runner.SetInput("x", x_fed), IsOk());
  ASSERT_THAT(runner.SetInput("res", res_fed), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());

  std::vector<float> expected_normed;
  std::vector<float> expected_res;
  Reference(x, res, g1, g2, kEps, c.has_res_scale ? kResScale : 1.0f, c,
            &expected_normed, &expected_res);

  const float tol =
      (c.precision == ml_drift::CalculationsPrecision::kF16) ? 2e-2f : 1e-4f;
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> actual_normed,
                                  runner.GetFloatOutput("normed_out"));
  EXPECT_THAT(actual_normed, Pointwise(FloatNear(tol), expected_normed));

  if (c.emit_residual) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> actual_res,
                                    runner.GetFloatOutput("residual_out"));
    EXPECT_THAT(actual_res, Pointwise(FloatNear(tol), expected_res));
  }
}

INSTANTIATE_TEST_SUITE_P(
    RegimesAndClamps, RmsNormResidualMlDriftTest,
    ::testing::Values(
        // 1-D keep_in_regs (`slices = 35 <= wg_z * 16`)
        RmsNormResidualCase{1, 140, true, true, true,
                            ActivationClampRange{-0.45f, 0.55f},
                            ml_drift::CalculationsPrecision::kF32},
        RmsNormResidualCase{1, 140, false, true, false,
                            ActivationClampRange{-0.5f, 0.6f},
                            ml_drift::CalculationsPrecision::kF32},
        RmsNormResidualCase{1, 140, false, true, true,
                            ActivationClampRange{-0.5f, 0.6f},
                            ml_drift::CalculationsPrecision::kF16},
        RmsNormResidualCase{1, 140, true, false, false,
                            ActivationClampRange{-0.4f, 0.5f},
                            ml_drift::CalculationsPrecision::kF16},
        // 1-D loop fallback (`slices = 2052 > 2048 -> wg_z = 32, spt = 65`)
        RmsNormResidualCase{1, 8208, true, true, false,
                            ActivationClampRange{-0.35f, 0.45f},
                            ml_drift::CalculationsPrecision::kF32},
        RmsNormResidualCase{1, 8208, false, true, true,
                            ActivationClampRange{-0.35f, 0.45f},
                            ml_drift::CalculationsPrecision::kF32},
        RmsNormResidualCase{1, 8208, false, true, false,
                            ActivationClampRange{-0.4f, 0.5f},
                            ml_drift::CalculationsPrecision::kF16},
        // 2-D coalesced prefill (`seq_len = 20 >= 16`)
        RmsNormResidualCase{20, 140, true, true, true,
                            ActivationClampRange{-0.45f, 0.55f},
                            ml_drift::CalculationsPrecision::kF32},
        RmsNormResidualCase{20, 140, false, true, false,
                            ActivationClampRange{-0.5f, 0.6f},
                            ml_drift::CalculationsPrecision::kF32},
        RmsNormResidualCase{20, 140, false, true, true,
                            ActivationClampRange{-0.5f, 0.6f},
                            ml_drift::CalculationsPrecision::kF16}),
    [](const ::testing::TestParamInfo<RmsNormResidualCase>& info) {
      const auto& c = info.param;
      return absl::StrCat("Seq", c.seq_len, "Hid", c.hidden_size,
                          c.has_norm2 ? "Norm2" : "Norm1Only",
                          c.emit_residual ? "Res" : "NoRes",
                          c.has_res_scale ? "Scaled" : "Unscaled",
                          c.precision == ml_drift::CalculationsPrecision::kF16
                              ? "Fp16"
                              : "Fp32");
    });

TEST(RmsNormResidualFallbackTest, BroadcastAndVectorScaleFallBackToTier1) {
  if (!DeviceAvailable()) {
    GTEST_SKIP() << "OpenCL device unavailable";
  }
  constexpr int kSeqLen = 4;
  constexpr int kHidden = 16;
  constexpr float kEps = 1e-6f;
  const std::vector<float> x = FillPattern(kSeqLen * kHidden, 101, 2.0f);
  const std::vector<float> res_row = FillPattern(kHidden, 102, 1.5f);
  const std::vector<float> g1_vec = FillPattern(kHidden, 103, 1.2f);
  const std::vector<float> g2_vec = FillPattern(kHidden, 104, 1.2f);
  const std::vector<float> rs_vec = FillPattern(kHidden, 105, 0.9f);

  // 1) Broadcast residual `{1, 1, kHidden}` + vector `res_scale` `{kHidden}`.
  TensorMLD x_t(
      {.name = "x", .type = Type::kFP32, .shape = {1, kSeqLen, kHidden}});
  TensorMLD res_t({.name = "res",
                   .type = Type::kFP32,
                   .shape = {1, 1, kHidden},
                   .buffer = res_row});
  TensorMLD g1_t({.name = "g1",
                  .type = Type::kFP32,
                  .shape = {kHidden},
                  .buffer = g1_vec});
  TensorMLD g2_t({.name = "g2",
                  .type = Type::kFP32,
                  .shape = {kHidden},
                  .buffer = g2_vec});
  TensorMLD eps_t(
      {.name = "eps", .type = Type::kFP32, .shape = {1}, .buffer = kEps});
  TensorMLD rs_t({.name = "rs",
                  .type = Type::kFP32,
                  .shape = {kHidden},
                  .buffer = rs_vec});

  auto [out_vec_rs, res_vec_rs] =
      RmsNormResidualRmsNorm(x_t, res_t, g1_t, g2_t, eps_t, kEps, rs_t);
  ASSERT_THAT(out_vec_rs.GetStatus(), IsOk());
  out_vec_rs.SetName("out_vec_rs");
  res_vec_rs.SetName("res_vec_rs");

  // 2) Broadcast `{1}` norm scale (channels != x_shape.c).
  TensorMLD g1_scalar(
      {.name = "g1_s", .type = Type::kFP32, .shape = {1}, .buffer = 1.5f});
  TensorMLD res_full({.name = "res_full",
                      .type = Type::kFP32,
                      .shape = {1, kSeqLen, kHidden}});
  auto [out_scalar_g, unused] = RmsNormResidualRmsNorm(
      x_t, res_full, g1_scalar, TensorMLD(TensorHandle::Invalid()), eps_t, kEps,
      TensorMLD(TensorHandle::Invalid()), /*emit_residual=*/false);
  ASSERT_THAT(out_scalar_g.GetStatus(), IsOk());
  out_scalar_g.SetName("out_scalar_g");

  Runner runner({x_t, res_full}, {out_vec_rs, res_vec_rs, out_scalar_g},
                ml_drift::CalculationsPrecision::kF32);
  ASSERT_THAT(runner.BuildModel(), IsOk());
  EXPECT_GT(runner.compile_timing().num_nodes, 2);

  TensorMLD x_fed({.name = "x",
                   .type = Type::kFP32,
                   .shape = {1, kSeqLen, kHidden},
                   .buffer = x});
  std::vector<float> res_full_buf(kSeqLen * kHidden);
  for (int t = 0; t < kSeqLen; ++t) {
    absl::c_copy(res_row, res_full_buf.begin() + t * kHidden);
  }
  TensorMLD res_full_fed({.name = "res_full",
                          .type = Type::kFP32,
                          .shape = {1, kSeqLen, kHidden},
                          .buffer = res_full_buf});
  ASSERT_THAT(runner.SetInput("x", x_fed), IsOk());
  ASSERT_THAT(runner.SetInput("res_full", res_full_fed), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());

  std::vector<float> exp_out(kSeqLen * kHidden);
  std::vector<float> exp_res(kSeqLen * kHidden);
  std::vector<float> exp_scalar_g(kSeqLen * kHidden);
  for (int t = 0; t < kSeqLen; ++t) {
    float sq1 = 0.0f;
    for (int i = 0; i < kHidden; ++i) {
      float v = x[t * kHidden + i];
      sq1 += v * v;
    }
    float inv1 = 1.0f / std::sqrt(sq1 / kHidden + kEps);
    std::vector<float> h(kHidden);
    for (int i = 0; i < kHidden; ++i) {
      float n1 = x[t * kHidden + i] * inv1 * g1_vec[i];
      h[i] = (n1 + res_row[i]) * rs_vec[i];
      exp_res[t * kHidden + i] = h[i];
      exp_scalar_g[t * kHidden + i] =
          x[t * kHidden + i] * inv1 * 1.5f + res_full_buf[t * kHidden + i];
    }
    float sq2 = 0.0f;
    for (float hv : h) sq2 += hv * hv;
    float inv2 = 1.0f / std::sqrt(sq2 / kHidden + kEps);
    for (int i = 0; i < kHidden; ++i) {
      exp_out[t * kHidden + i] = h[i] * inv2 * g2_vec[i];
    }
  }
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> act_out,
                                  runner.GetFloatOutput("out_vec_rs"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> act_res,
                                  runner.GetFloatOutput("res_vec_rs"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> act_sg,
                                  runner.GetFloatOutput("out_scalar_g"));
  EXPECT_THAT(act_out, Pointwise(FloatNear(1e-4f), exp_out));
  EXPECT_THAT(act_res, Pointwise(FloatNear(1e-4f), exp_res));
  EXPECT_THAT(act_sg, Pointwise(FloatNear(1e-4f), exp_scalar_g));
}

TEST(RmsNormResidualValidationTest,
     ClampsWorkgroupLimitsAndRejectsInvalidLayoutsOrScales) {
  auto make_opencl_gpu = [](int max_x, int max_z, int max_total) {
    ml_drift::GpuInfo info;
    info.gpu_api = ml_drift::GpuApi::kOpenCl;
    info.opencl_info.max_work_group_size_x = max_x;
    info.opencl_info.max_work_group_size_y = 256;
    info.opencl_info.max_work_group_size_z = max_z;
    info.opencl_info.max_work_group_total_size = max_total;
    return info;
  };
  auto build_direct = [&](const ml_drift::GpuInfo& gpu_info, int seq_len,
                          int hidden, Shape rs_shape,
                          bool linear_x) -> absl::StatusOr<std::string> {
    TensorMLD x_t(
        {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, hidden}});
    TensorMLD res_t(
        {.name = "res", .type = Type::kFP32, .shape = {1, seq_len, hidden}});
    std::vector<float> g(hidden, 1.0f);
    TensorMLD g1_t(
        {.name = "g1", .type = Type::kFP32, .shape = {hidden}, .buffer = g});
    auto op = std::make_shared<graph::RmsNormResidualRmsNormOperation>();
    RegisterMixins<MlDriftMixinTag>(op);
    op->rms_norm_eps = 1e-6f;
    op->emit_residual = false;
    op->has_norm2 = false;
    op->inputs = {x_t.GetRaw(), res_t.GetRaw(), g1_t.GetRaw()};
    std::optional<TensorMLD> rs_t;
    if (!rs_shape.empty()) {
      rs_t.emplace(
          TensorInit{.name = "rs", .type = Type::kFP32, .shape = rs_shape});
      op->inputs.push_back(rs_t->GetRaw());
    }
    TensorMLD out(AddOutput(op, absl::SourceLocation::current()));
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                                graph::GetInfo(out.GetRaw()));
    out_info.shape = {1, seq_len, hidden};
    out_info.type = Type::kFP32;

    ml_drift::ModelHints hints;
    ml_drift::GpuModelBuilder builder(gpu_info, hints,
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    MlDriftBuildContext ctx;
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat32;
    ctx.hints = hints;
    auto add_input = [&](const graph::Tensor& gt, ml_drift::Layout layout) {
      ml_drift::TensorDescriptor desc(ml_drift::DataType::kFloat32,
                                      ml_drift::TensorStorageType::kBuffer,
                                      layout);
      desc.SetBHWCShape(ml_drift::BHWC(1, 1, seq_len, hidden));
      ctx.graph_tensor_to_handle.insert({gt, builder.AddTensor(desc)});
    };
    add_input(x_t.GetRaw(),
              linear_x ? ml_drift::Layout::kLinear : ml_drift::Layout::kHWC);
    add_input(res_t.GetRaw(), ml_drift::Layout::kHWC);
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto handles,
        AppendGpuModelBuilder(ctx, absl::Span<const TensorMLD>({out})));
    ml_drift::GpuModel model;
    LRT_TENSOR_RETURN_IF_ERROR(builder.GetGpuModel(
        {handles.at(x_t.GetRaw()).id, handles.at(res_t.GetRaw()).id},
        {handles.at(out.GetRaw()).id}, &model));
    return model.nodes[0].gpu_operation->code_;
  };

  // 1-D with slices = 1344 (> 1024) wants wg_z=128, clamped to max_z=64.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::string code_1d,
      build_direct(make_opencl_gpu(256, 64, 256), 1, 5376, {}, false));
  EXPECT_TRUE(absl::StrContains(code_1d, "reqd_work_group_size(1, 1, 64)"));

  // 2-D wants (32, 8) = 256, halved to (32, 4) when total limit is 128.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::string code_2d,
      build_direct(make_opencl_gpu(256, 256, 128), 20, 128, {}, false));
  EXPECT_TRUE(absl::StrContains(code_2d, "reqd_work_group_size(32, 1, 4)"));

  // Minimum 1-D workgroup 32 rejected if Z limit < 32.
  EXPECT_EQ(build_direct(make_opencl_gpu(256, 16, 256), 1, 128, {}, false)
                .status()
                .code(),
            absl::StatusCode::kUnimplemented);

  // Non-scalar res_scale and LINEAR tensor layout rejected cleanly.
  EXPECT_EQ(build_direct(make_opencl_gpu(256, 256, 256), 1, 128, {128}, false)
                .status()
                .code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(build_direct(make_opencl_gpu(256, 256, 256), 1, 128, {}, true)
                .status()
                .code(),
            absl::StatusCode::kUnimplemented);
}

}  // namespace
}  // namespace litert::tensor::models::common
