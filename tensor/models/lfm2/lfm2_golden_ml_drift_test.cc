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

// The checked-in LFM2 teacher-forced goldens (generated on XNNPACK, see
// `lfm2_test_fixture.h`) on the ML Drift (OpenCL) GPU backend, so that the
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
#include "tensor/models/lfm2/lfm2_forward_pass.h"
#include "tensor/models/lfm2/lfm2_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/lfm2/lfm2_test_fixture.h"

namespace litert::tensor::models::lfm2 {

// Quantized modes carry a systematic ~0.02 offset against the XNNPACK goldens
// because XNNPACK quantizes activations dynamically (`qd8`) while ML Drift
// dequantizes weights only (as in `lfm2_runtime_ml_drift_test.cc`).
struct Lfm2MlDriftGoldenFixture : Lfm2RuntimeFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int /*num_threads*/) {
    return std::make_unique<common::MlDriftRuntimeBackend<Lfm2ModelTraits>>(
        common::MlDriftBackendOptions{.use_fp16 = false});
  }
  static absl::Status CheckAvailable() {
    return common::MlDriftRuntimeBackend<Lfm2ModelTraits>::CheckAvailable();
  }
  static std::optional<common::testing::LogitTolerance> GoldenTolerance(
      common::WeightQuantization scheme) {
    if (scheme == common::WeightQuantization::kNone) {
      return common::testing::LogitTolerance{.atol = 2e-3f, .rtol = 2e-3f};
    }
    return common::testing::LogitTolerance{
        .atol = 8e-2f, .rtol = 2e-2f, .argmax_min_margin = 0.1f};
  }
};

// The same goldens with FP16 activations and state (`use_fp16 = true`,
// FP32 accumulation). FP16 rounding compounds over 24 positions, so the FP32
// mode gets a looser, measured tolerance and the quantized modes are skipped
// (their gap to the XNNPACK goldens is dominated by activation quantization,
// which the FP32 instantiation already covers).
struct Lfm2MlDriftFp16GoldenFixture : Lfm2MlDriftGoldenFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int /*num_threads*/) {
    return std::make_unique<common::MlDriftRuntimeBackend<Lfm2ModelTraits>>(
        common::MlDriftBackendOptions{.use_fp16 = true});
  }
  static std::optional<common::testing::LogitTolerance> GoldenTolerance(
      common::WeightQuantization scheme) {
    if (scheme != common::WeightQuantization::kNone) return std::nullopt;
    return common::testing::LogitTolerance{.atol = 5e-2f, .rtol = 2e-2f};
  }
};

}  // namespace litert::tensor::models::lfm2

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(MlDrift, TextDecoderGoldenTest,
                               lfm2::Lfm2MlDriftGoldenFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(MlDriftFp16, TextDecoderGoldenTest,
                               lfm2::Lfm2MlDriftFp16GoldenFixture);
}  // namespace litert::tensor::models::common::testing
