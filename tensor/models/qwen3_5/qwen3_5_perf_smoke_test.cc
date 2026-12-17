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

#include <memory>

#include <gtest/gtest.h>
#include "tensor/models/common/testing/text_decoder_perf_smoke_test_suite.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_runtime.h"
#include "tensor/models/qwen3_5/test_model.h"

namespace litert::tensor::models::qwen3_5 {
namespace {

using XnnpackRuntimeBackend =
    common::XnnpackRuntimeBackend<Qwen3_5ModelTraits>;

// Hermetic performance smoke test of `Qwen3_5Runtime::Benchmark` (TAP): the
// shared suite on a real-size (hidden 1024) two-layer hybrid model with a
// small vocabulary, and on the tiny quantizable model for the quantized /
// low-memory modes.
struct Qwen3_5PerfFixture {
  using Traits = Qwen3_5RuntimeTraits;
  static Config TinyConfig() {
    Config config = RealSizeHybridModel().config;
    config.vocab_size = 256;
    return config;
  }
  static Config TinyQuantizableConfig() {
    Config config = TinyHybridModel().config;
    config.vocab_size = 64;
    config.hidden_size = 32;
    config.intermediate_size = 64;
    config.head_dim = 32;
    config.linear_key_head_dim = 16;
    config.linear_value_head_dim = 16;
    return config;
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<XnnpackRuntimeBackend>(
        common::XnnpackBackendOptions{.num_threads = num_threads});
  }
};

}  // namespace
}  // namespace litert::tensor::models::qwen3_5

// Typed-suite instantiations live in the suite's namespace.
namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderPerfSmokeTest,
                               qwen3_5::Qwen3_5PerfFixture);
}  // namespace litert::tensor::models::common::testing
