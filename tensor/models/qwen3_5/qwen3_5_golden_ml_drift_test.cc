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

// The checked-in Qwen3.5 teacher-forced goldens (generated on XNNPACK, see
// `qwen3_5_test_fixture.h`) on the ML Drift (OpenCL) GPU backend, so that the
// goldens are anchored by two independent backends rather than by the one
// that produced them.

#include <memory>
#include <optional>

#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/testing/logit_matchers.h"
#include "tensor/models/common/testing/text_decoder_golden_test_suite.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/qwen3_5/qwen3_5_test_fixture.h"

namespace litert::tensor::models::qwen3_5 {

// FP32 is the exact cross-check of the XNNPACK goldens. The quantized modes
// compare XNNPACK's dynamically quantized activations (`qd8`) against ML
// Drift's weight-only dequantization, so their tolerances only guard against
// gross breakage; the argmax check still applies.
struct Qwen3_5MlDriftGoldenFixture : Qwen3_5RuntimeFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int /*num_threads*/) {
    return std::make_unique<common::MlDriftRuntimeBackend<Qwen3_5ModelTraits>>(
        common::MlDriftBackendOptions{.use_fp16 = false});
  }
  static absl::Status CheckAvailable() {
    return common::MlDriftRuntimeBackend<Qwen3_5ModelTraits>::CheckAvailable();
  }
  static std::optional<common::testing::LogitTolerance> GoldenTolerance(
      common::WeightQuantization scheme) {
    switch (scheme) {
      case common::WeightQuantization::kNone:
        return common::testing::LogitTolerance{.atol = 2e-3f, .rtol = 2e-3f};
      case common::WeightQuantization::kInt8Channel:
        return common::testing::LogitTolerance{.atol = 0.2f, .rtol = 0.05f};
      case common::WeightQuantization::kQ4_0:
        return common::testing::LogitTolerance{.atol = 0.4f, .rtol = 0.05f};
      default:
        return std::nullopt;
    }
  }
};

// The same goldens with FP16 activations and state (`use_fp16 = true`,
// FP32 accumulation). FP16 rounding compounds over 24 positions, so the FP32
// mode gets a looser, measured tolerance and the quantized modes are skipped
// (their gap to the XNNPACK goldens is dominated by activation quantization,
// which the FP32 instantiation already covers).
struct Qwen3_5MlDriftFp16GoldenFixture : Qwen3_5MlDriftGoldenFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int /*num_threads*/) {
    return std::make_unique<common::MlDriftRuntimeBackend<Qwen3_5ModelTraits>>(
        common::MlDriftBackendOptions{.use_fp16 = true});
  }
  static std::optional<common::testing::LogitTolerance> GoldenTolerance(
      common::WeightQuantization scheme) {
    if (scheme != common::WeightQuantization::kNone) return std::nullopt;
    return common::testing::LogitTolerance{.atol = 5e-2f, .rtol = 2e-2f};
  }
};

}  // namespace litert::tensor::models::qwen3_5

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(MlDrift, TextDecoderGoldenTest,
                               qwen3_5::Qwen3_5MlDriftGoldenFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(MlDriftFp16, TextDecoderGoldenTest,
                               qwen3_5::Qwen3_5MlDriftFp16GoldenFixture);
}  // namespace litert::tensor::models::common::testing
