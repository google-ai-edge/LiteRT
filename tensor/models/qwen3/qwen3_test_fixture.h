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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_TEST_FIXTURE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_TEST_FIXTURE_H_

// The Qwen3 fixture of the shared `tensor/models/common/testing` suites
// (`TextDecoderRuntimeTest`, `TextDecoderGoldenTest`): the tiny hermetic
// configurations of `qwen3_test_util.h` and the XNNPACK backend.
// Backend-specific tests derive from it and override `MakeBackend` (and
// `GoldenTolerance`) so every backend runs on the configuration the checked-in
// goldens were generated for.

#include <memory>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_forward_pass.h"
#include "tensor/models/qwen3/qwen3_runtime.h"
#include "tensor/models/qwen3/qwen3_test_util.h"

namespace litert::tensor::models::qwen3 {

struct Qwen3RuntimeFixture {
  using Traits = Qwen3RuntimeTraits;
  static Config TinyConfig() { return testing::TinyConfig(); }
  static Config TinyQuantizableConfig() {
    return testing::TinyQuantizableConfig();
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::XnnpackRuntimeBackend<Qwen3ModelTraits>>(
        common::XnnpackBackendOptions{.num_threads = num_threads});
  }
  // Teacher-forced goldens of `TinyQuantizableConfig()` (see
  // `text_decoder_golden_test_suite.h` for how to regenerate them).
  static constexpr absl::string_view kGoldenPath =
      "qwen3/testdata/qwen3_teacher_forced_goldens.textproto";
};

}  // namespace litert::tensor::models::qwen3

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_TEST_FIXTURE_H_
