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

// Hermetic performance smoke test of `Qwen3Runtime::Benchmark` (TAP): the
// shared suite on a two-layer model with the Qwen3-0.6B layer sizes and a
// small vocabulary.

#include <memory>

#include <gtest/gtest.h>
#include "tensor/models/common/testing/text_decoder_perf_smoke_test_suite.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_forward_pass.h"
#include "tensor/models/qwen3/qwen3_runtime.h"

namespace litert::tensor::models::qwen3 {

struct Qwen3PerfFixture {
  using Traits = Qwen3RuntimeTraits;
  static Config TinyConfig() {
    Config c = Config::Qwen3_0_6B();
    c.vocab_size = 256;
    c.num_hidden_layers = 2;
    return c;
  }
  static Config TinyQuantizableConfig() {
    Config c;
    c.vocab_size = 64;
    c.hidden_size = 64;
    c.intermediate_size = 96;
    c.num_hidden_layers = 2;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 32;
    return c;
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::XnnpackRuntimeBackend<Qwen3ModelTraits>>(
        common::XnnpackBackendOptions{.num_threads = num_threads});
  }
};

}  // namespace litert::tensor::models::qwen3

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderPerfSmokeTest,
                               qwen3::Qwen3PerfFixture);
}  // namespace litert::tensor::models::common::testing
