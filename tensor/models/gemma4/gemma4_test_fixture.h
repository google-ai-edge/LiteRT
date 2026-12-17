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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_TEST_FIXTURE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_TEST_FIXTURE_H_

// The Gemma 4 fixture of the shared `tensor/models/common/testing` suites
// (`TextDecoderRuntimeTest`, `TextDecoderGoldenTest`): tiny hermetic
// configurations and the XNNPACK backend. Backend-specific tests derive from
// it and override `MakeBackend` (and `GoldenTolerance`) so every backend runs
// on the configuration the checked-in goldens were generated for.

#include <memory>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"

namespace litert::tensor::models::gemma4 {

struct Gemma4RuntimeFixture {
  using Traits = Gemma4RuntimeTraits;
  // 4-layer E2B-style hybrid config:
  //   - layers 0 (sliding) and 1 (full) own KV caches (`head_dim = 16`,
  //     `global_head_dim = 32`);
  //   - layers 2 (sliding) and 3 (full) share KV from layers 0 and 1
  //     (`num_kv_shared_layers = 2`) and use double-wide MLPs;
  //   - Per-Layer Input Embeddings (`hidden_size_per_layer_input = 16`) are
  //     active across all 4 layers.
  static Config TinyConfig() {
    Config c;
    c.vocab_size = 64;
    c.hidden_size = 32;
    c.intermediate_size = 64;
    c.num_hidden_layers = 4;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.num_global_key_value_heads = 1;
    c.head_dim = 16;
    c.global_head_dim = 32;
    c.sliding_window = 16;
    c.num_kv_shared_layers = 2;
    c.vocab_size_per_layer_input = 64;
    c.hidden_size_per_layer_input = 16;
    c.use_double_wide_mlp = true;
    c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                     LayerType::kLocalAttention, LayerType::kFullAttention};
    return c;
  }
  // Q4_0 needs 2-D linear inner dimensions divisible by 32.
  static Config TinyQuantizableConfig() {
    Config c = TinyConfig();
    c.head_dim = 32;
    c.global_head_dim = 32;
    c.hidden_size_per_layer_input = 32;
    return c;
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
        common::XnnpackBackendOptions{.num_threads = num_threads});
  }
  // Teacher-forced goldens of `TinyQuantizableConfig()` (see
  // `text_decoder_golden_test_suite.h` for how to regenerate them).
  static constexpr absl::string_view kGoldenPath =
      "gemma4/testdata/gemma4_teacher_forced_goldens.textproto";
};

}  // namespace litert::tensor::models::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_TEST_FIXTURE_H_
