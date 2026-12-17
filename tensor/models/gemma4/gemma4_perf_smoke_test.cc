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

// Hermetic performance smoke test of `Gemma4Runtime::Benchmark` (TAP): the
// shared suite on a compact hybrid (sliding + full attention, PLE, KV sharing)
// Gemma 4 model with a small vocabulary.

#include <memory>

#include <gtest/gtest.h>
#include "tensor/models/common/testing/text_decoder_perf_smoke_test_suite.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"

namespace litert::tensor::models::gemma4 {

struct Gemma4PerfFixture {
  using Traits = Gemma4RuntimeTraits;
  static Config TinyConfig() {
    Config c;
    c.vocab_size = 256;
    c.hidden_size = 256;
    c.intermediate_size = 512;
    c.num_hidden_layers = 4;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 1;
    c.num_global_key_value_heads = 1;
    c.head_dim = 64;
    c.global_head_dim = 64;
    c.sliding_window = 64;
    c.num_kv_shared_layers = 2;
    c.vocab_size_per_layer_input = 256;
    c.hidden_size_per_layer_input = 32;
    c.use_double_wide_mlp = true;
    c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                     LayerType::kLocalAttention, LayerType::kFullAttention};
    return c;
  }
  static Config TinyQuantizableConfig() {
    Config c;
    c.vocab_size = 64;
    c.hidden_size = 32;
    c.intermediate_size = 64;
    c.num_hidden_layers = 4;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.num_global_key_value_heads = 1;
    c.head_dim = 32;
    c.global_head_dim = 32;
    c.sliding_window = 16;
    c.num_kv_shared_layers = 2;
    c.vocab_size_per_layer_input = 64;
    c.hidden_size_per_layer_input = 32;
    c.use_double_wide_mlp = true;
    c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                     LayerType::kLocalAttention, LayerType::kFullAttention};
    return c;
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
        common::XnnpackBackendOptions{.num_threads = num_threads});
  }
};

}  // namespace litert::tensor::models::gemma4

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderPerfSmokeTest,
                               gemma4::Gemma4PerfFixture);
}  // namespace litert::tensor::models::common::testing
