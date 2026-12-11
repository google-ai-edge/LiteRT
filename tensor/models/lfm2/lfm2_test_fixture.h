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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_TEST_FIXTURE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_TEST_FIXTURE_H_

// The LFM2 fixture of the shared `tensor/models/common/testing` suites
// (`TextDecoderRuntimeTest`, `TextDecoderGoldenTest`): tiny hermetic
// configurations and the XNNPACK backend. Backend-specific tests derive from
// it and override `MakeBackend` (and `GoldenTolerance`) so every backend runs
// on the configuration the checked-in goldens were generated for.

#include <memory>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/lfm2/lfm2_config.h"
#include "tensor/models/lfm2/lfm2_forward_pass.h"
#include "tensor/models/lfm2/lfm2_runtime.h"

namespace litert::tensor::models::lfm2 {

struct Lfm2RuntimeFixture {
  using Traits = Lfm2RuntimeTraits;
  // conv, attention, conv: both mixers and a conv layer after an attention
  // layer, 2 KV heads for GQA repetition.
  static Config TinyConfig() {
    Config c;
    c.vocab_size = 64;
    c.hidden_size = 16;
    c.intermediate_size = 48;
    c.block_multiple_of = 16;
    c.num_hidden_layers = 3;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.conv_L_cache = 3;
    c.rope_theta = 10000.0f;
    c.layer_types = {LayerType::kConv, LayerType::kFullAttention,
                     LayerType::kConv};
    return c;
  }
  // Q4_0 needs 2-D linear inner dimensions divisible by 32.
  static Config TinyQuantizableConfig() {
    Config c = TinyConfig();
    c.hidden_size = 32;
    c.intermediate_size = 96;
    c.block_multiple_of = 32;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    return c;
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::XnnpackRuntimeBackend<Lfm2ModelTraits>>(
        common::XnnpackBackendOptions{.num_threads = num_threads});
  }
  // Teacher-forced goldens of `TinyQuantizableConfig()` (see
  // `text_decoder_golden_test_suite.h` for how to regenerate them).
  static constexpr absl::string_view kGoldenPath =
      "lfm2/testdata/lfm2_teacher_forced_goldens.textproto";
};

}  // namespace litert::tensor::models::lfm2

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_TEST_FIXTURE_H_
