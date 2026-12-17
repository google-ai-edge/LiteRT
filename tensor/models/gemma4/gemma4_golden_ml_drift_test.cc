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

// The checked-in Gemma 4 teacher-forced goldens (generated on XNNPACK, see
// `gemma4_test_fixture.h`) on the ML Drift (OpenCL) GPU backend, so that the
// goldens are anchored by two independent backends rather than by the one
// that produced them.

#include <memory>
#include <optional>

#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/testing/logit_matchers.h"
#include "tensor/models/common/testing/text_decoder_golden_test_suite.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_test_fixture.h"

namespace litert::tensor::models::gemma4 {

// FP32 is the exact cross-check of the XNNPACK goldens (2e-3 over all 24
// positions). The quantized modes compare different activation semantics:
// XNNPACK quantizes activations dynamically (`qd8`) while ML Drift dequantizes
// weights only, and over 24 positions of this 4-layer PLE / double-wide-MLP
// configuration the gap reaches 0.11 (INT8) and 0.27 (Q4_0) on a few logits
// without changing any greedy token. Their tolerances only guard against gross
// breakage; greedy-token parity is pinned separately by `argmax_min_margin`,
// which is set well below `2 * atol` so it actually fires on these goldens.
struct Gemma4MlDriftGoldenFixture : Gemma4RuntimeFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int /*num_threads*/) {
    return std::make_unique<common::MlDriftRuntimeBackend<Gemma4ModelTraits>>(
        common::MlDriftBackendOptions{.use_fp16 = false});
  }
  static absl::Status CheckAvailable() {
    return common::MlDriftRuntimeBackend<Gemma4ModelTraits>::CheckAvailable();
  }
  static std::optional<common::testing::LogitTolerance> GoldenTolerance(
      common::WeightQuantization scheme) {
    switch (scheme) {
      case common::WeightQuantization::kNone:
        return common::testing::LogitTolerance{.atol = 2e-3f, .rtol = 2e-3f};
      case common::WeightQuantization::kInt8Channel:
        return common::testing::LogitTolerance{
            .atol = 0.2f, .rtol = 0.05f, .argmax_min_margin = 0.25f};
      case common::WeightQuantization::kQ4_0:
        return common::testing::LogitTolerance{
            .atol = 0.4f, .rtol = 0.05f, .argmax_min_margin = 0.5f};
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
struct Gemma4MlDriftFp16GoldenFixture : Gemma4MlDriftGoldenFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int /*num_threads*/) {
    return std::make_unique<common::MlDriftRuntimeBackend<Gemma4ModelTraits>>(
        common::MlDriftBackendOptions{.use_fp16 = true});
  }
  static std::optional<common::testing::LogitTolerance> GoldenTolerance(
      common::WeightQuantization scheme) {
    if (scheme != common::WeightQuantization::kNone) return std::nullopt;
    return common::testing::LogitTolerance{.atol = 5e-2f, .rtol = 2e-2f};
  }
};

}  // namespace litert::tensor::models::gemma4

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(MlDrift, TextDecoderGoldenTest,
                               gemma4::Gemma4MlDriftGoldenFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(MlDriftFp16, TextDecoderGoldenTest,
                               gemma4::Gemma4MlDriftFp16GoldenFixture);
}  // namespace litert::tensor::models::common::testing
