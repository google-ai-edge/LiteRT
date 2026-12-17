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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_TEST_FIXTURE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_TEST_FIXTURE_H_

// The Qwen3.5 fixture of the shared `tensor/models/common/testing` suites
// (`TextDecoderRuntimeTest`, `TextDecoderGoldenTest`): the tiny hybrid
// (GatedDeltaNet + GQA) configuration of `test_model.h` and the XNNPACK
// backend. Backend-specific tests derive from it and override `MakeBackend`
// (and `GoldenTolerance`) so every backend runs on the configuration the
// checked-in goldens were generated for.

#include <memory>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_runtime.h"
#include "tensor/models/qwen3_5/test_model.h"

namespace litert::tensor::models::qwen3_5 {

struct Qwen3_5RuntimeFixture {
  using Traits = Qwen3_5RuntimeTraits;
  static Config TinyConfig() { return TinyHybridModel().config; }
  static Config TinyQuantizableConfig() {
    // Q4_0 requires 2-D linear weight inner dimensions divisible by 32.
    Config config = TinyHybridModel().config;
    config.hidden_size = 32;
    config.intermediate_size = 64;
    config.head_dim = 16;
    config.linear_key_head_dim = 16;
    config.linear_value_head_dim = 16;
    return config;
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::XnnpackRuntimeBackend<Qwen3_5ModelTraits>>(
        common::XnnpackBackendOptions{.num_threads = num_threads});
  }
  // Teacher-forced goldens of `TinyQuantizableConfig()` (see
  // `text_decoder_golden_test_suite.h` for how to regenerate them).
  static constexpr absl::string_view kGoldenPath =
      "qwen3_5/testdata/qwen3_5_teacher_forced_goldens.textproto";
};

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_TEST_FIXTURE_H_
