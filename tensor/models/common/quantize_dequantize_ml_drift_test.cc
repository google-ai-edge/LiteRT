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

// `QuantizeDequantize` on ML Drift (OpenCL), FP32 and FP16, against its
// formula.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/datatypes.h"
#include "tensor/models/common/transformer_blocks.h"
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

// The reference formula, with the scale lower bound of `QuantizeDequantize`.
std::vector<float> Formula(const std::vector<float>& x, float scale, int bits) {
  scale = std::max(scale, kQuantizeDequantizeMinScale);
  const float qmax = std::ldexp(1.0f, bits - 1) - 1.0f;
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] =
        std::clamp(std::nearbyint(x[i] / scale), -qmax - 1.0f, qmax) * scale;
  }
  return out;
}

// Runs `QuantizeDequantize(x, scale, bits)` on ML Drift at `precision`.
absl::StatusOr<std::vector<float>> RunOnMlDrift(
    const std::vector<float>& x, float scale, int bits,
    ml_drift::CalculationsPrecision precision) {
  const Shape shape = {1, 1, 1, static_cast<int>(x.size())};
  TensorMLD in({.name = "x", .type = Type::kFP32, .shape = shape});
  TensorMLD out = QuantizeDequantize(in, scale, bits);
  out.SetName("y");
  Runner runner({in}, {out}, precision);
  LRT_TENSOR_RETURN_IF_ERROR(runner.BuildModel());
  TensorMLD fed(
      {.name = "x", .type = Type::kFP32, .shape = shape, .buffer = x});
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput("x", fed));
  LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  return runner.GetFloatOutput("y");
}

bool DeviceSupportsFp16() {
  MlDriftClBackend::Environment env;
  return MlDriftClBackend::InitEnvironment(&env).ok() &&
         env.IsSupported(ml_drift::CalculationsPrecision::kF16);
}

// Zeros, values on the grid (a quarter step off the integers, away from
// ties), and values far beyond it (up to near the FP16 maximum) for `scale`.
std::vector<float> EdgeInputs(float scale, int bits) {
  scale = std::max(scale, kQuantizeDequantizeMinScale);
  const int qmax = (1 << (bits - 1)) - 1;
  std::vector<float> x = {0.0f,    -0.0f,    10.0f,    -10.0f,
                          1000.0f, -1000.0f, 60000.0f, -60000.0f};
  for (int k = -qmax - 3; k <= qmax + 3; k += std::max(1, qmax / 8)) {
    x.push_back((static_cast<float>(k) + 0.25f) * scale);
  }
  while (x.size() % 4 != 0) x.push_back(0.0f);
  return x;
}

class QuantizeDequantizeMlDriftTest : public ::testing::TestWithParam<int> {};

TEST_P(QuantizeDequantizeMlDriftTest, MatchesTheFormula) {
  const int bits = GetParam();
  constexpr float kScale = 0.3f;
  // [1, 2, 3, 8] values across and beyond the grid, avoiding exact ties.
  std::vector<float> x(48);
  for (int i = 0; i < x.size(); ++i) {
    x[i] = 0.137f * static_cast<float>(i - 24) * (bits == 4 ? 1.0f : 6.0f);
  }
  TensorMLD in({.name = "x", .type = Type::kFP32, .shape = {1, 2, 3, 8}});
  TensorMLD out = QuantizeDequantize(in, kScale, bits);
  out.SetName("y");
  Runner runner({in}, {out}, ml_drift::CalculationsPrecision::kF32);
  ASSERT_THAT(runner.BuildModel(), IsOk());
  TensorMLD fed(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2, 3, 8}, .buffer = x});
  ASSERT_THAT(runner.SetInput("x", fed), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<float> actual,
                                  runner.GetFloatOutput("y"));
  EXPECT_THAT(actual, Pointwise(FloatNear(1e-5f), Formula(x, kScale, bits)));
}

INSTANTIATE_TEST_SUITE_P(Bits, QuantizeDequantizeMlDriftTest,
                         ::testing::Values(4, 8));

struct EdgeCase {
  ml_drift::CalculationsPrecision precision;
  int bits;
  float scale;
};

class QuantizeDequantizeEdgeTest : public ::testing::TestWithParam<EdgeCase> {};

// Zero, large |x| and scales below the smallest normal FP16 value stay finite
// and on the grid, in FP32 and in FP16.
TEST_P(QuantizeDequantizeEdgeTest, StaysFiniteAndOnTheGrid) {
  const EdgeCase& c = GetParam();
  const bool fp16 = c.precision == ml_drift::CalculationsPrecision::kF16;
  if (fp16 && !DeviceSupportsFp16()) {
    GTEST_SKIP() << "The OpenCL device does not support cl_khr_fp16";
  }
  const std::vector<float> x = EdgeInputs(c.scale, c.bits);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const std::vector<float> actual,
      RunOnMlDrift(x, c.scale, c.bits, c.precision));
  const std::vector<float> expected = Formula(x, c.scale, c.bits);
  ASSERT_EQ(actual.size(), expected.size());
  const float step = std::max(c.scale, kQuantizeDequantizeMinScale);
  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i])) << "x = " << x[i];
    // FP16 rounds `x` and the grid value `q * scale` to 11 bits (and may
    // flush subnormal inputs), which can move a value next to a rounding
    // boundary by one grid step.
    const float tolerance =
        fp16 ? step + 1e-3f * std::abs(expected[i]) : 1e-6f * step;
    EXPECT_NEAR(actual[i], expected[i], tolerance) << "x = " << x[i];
  }
}

INSTANTIATE_TEST_SUITE_P(
    Cases, QuantizeDequantizeEdgeTest,
    ::testing::Values(EdgeCase{ml_drift::CalculationsPrecision::kF32, 8, 0.03f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF32, 8, 1e-4f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF32, 4, 1e-8f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF32, 4, 0.0f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF16, 8, 0.03f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF16, 8, 1e-4f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF16, 4, 1e-8f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF16, 4, 0.0f},
                      EdgeCase{ml_drift::CalculationsPrecision::kF16, 11,
                               1.0f / 256}),
    [](const ::testing::TestParamInfo<EdgeCase>& info) {
      const EdgeCase& c = info.param;
      return absl::StrCat(c.precision == ml_drift::CalculationsPrecision::kF16
                              ? "Fp16"
                              : "Fp32",
                          "Bits", c.bits, "Case", info.index);
    });

TEST(QuantizeDequantizeTest, RejectsUnsupportedBits) {
  TensorMLD in({.name = "x", .type = Type::kFP32, .shape = {1, 1, 1, 4}});
  EXPECT_FALSE(QuantizeDequantize(in, 0.3f, 1).GetStatus().ok());
  EXPECT_FALSE(QuantizeDequantize(in, 0.3f, 12).GetStatus().ok());
  EXPECT_THAT(QuantizeDequantize(in, 0.3f, 2).GetStatus(), IsOk());
  EXPECT_THAT(QuantizeDequantize(in, 0.3f, 11).GetStatus(), IsOk());
}

}  // namespace
}  // namespace litert::tensor::models::common
