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

// GPU (ML Drift: OpenCL, or Metal on Apple platforms) runtime tests of the
// Qwen3 decoder on `common::MlDriftRuntimeBackend<Qwen3ModelTraits>`, which
// lowers the attention to the shared fused kernels (fused QKV projection,
// QK-norm + RoPE prep, flash / GEMM prefill SDPA, decode SDPA) and keeps the
// KV caches on the device:
//   * the shared `TextDecoderRuntimeTest` suite (FP32);
//   * the Hugging Face goldens of reference/qwen3_reference.py;
//   * XNNPACK vs. ML Drift parity at the Qwen3-0.6B layer sizes for short and
//     long (GEMM SDPA) prefills, decode over a long cache (one and several KV
//     splits, splits without visible keys), cached-prefix prefill buckets,
//     FP16 and Q4_0 weights, and for the GQA 4:1 attention of Qwen3-4B / 8B.

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/testing/text_decoder_runtime_test_suite.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_forward_pass.h"
#include "tensor/models/qwen3/qwen3_runtime.h"
#include "tensor/models/qwen3/qwen3_test_util.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3 {

using MlDriftBackend = common::MlDriftRuntimeBackend<Qwen3ModelTraits>;
using XnnpackBackend = common::XnnpackRuntimeBackend<Qwen3ModelTraits>;

struct Qwen3MlDriftRuntimeFixture {
  using Traits = Qwen3RuntimeTraits;
  static Config TinyConfig() { return testing::TinyConfig(); }
  static Config TinyQuantizableConfig() {
    return testing::TinyQuantizableConfig();
  }
  static std::unique_ptr<RuntimeBackend> MakeBackend(int /*num_threads*/) {
    return std::make_unique<MlDriftBackend>(
        common::MlDriftBackendOptions{.use_fp16 = false});
  }
};

namespace {

using testing::ExpectAllClose;

std::unique_ptr<RuntimeBackend> MlDrift(bool use_fp16 = false) {
  return std::make_unique<MlDriftBackend>(
      common::MlDriftBackendOptions{.use_fp16 = use_fp16});
}

std::unique_ptr<RuntimeBackend> Xnnpack() {
  return std::make_unique<XnnpackBackend>(
      common::XnnpackBackendOptions{.num_threads = 4});
}

class Qwen3MlDriftRuntimeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
      GTEST_SKIP() << s.message();
    }
  }
};

std::vector<int> Tokens(int count, int vocab_size) {
  std::vector<int> tokens(count);
  for (int i = 0; i < count; ++i) tokens[i] = (i * 7 + 3) % vocab_size;
  return tokens;
}

TEST_F(Qwen3MlDriftRuntimeTest, MatchesTransformers) {
  ASSERT_OK_AND_ASSIGN(const std::vector<testing::HfGoldenCase> goldens,
                       testing::LoadHfGoldens());
  for (const testing::HfGoldenCase& golden : goldens) {
    ASSERT_OK_AND_ASSIGN(auto runtime,
                         Qwen3Runtime::CreateSynthetic(
                             golden.config, {.max_seq_len = 16}, MlDrift()));
    testing::ExpectMatchesHfGolden(*runtime, golden, /*atol=*/1e-3f,
                                   /*rtol=*/1e-3f);
  }
}

// Short prefill (flash SDPA), decode steps over the device KV cache.
TEST_F(Qwen3MlDriftRuntimeTest, RealSizeShortPrefillAndDecodeMatchXnnpack) {
  const Config config = testing::RealSize2LayerConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 16}, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(auto gpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 16}, MlDrift()));
  const std::vector<int> tokens = Tokens(7, config.vocab_size);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu->Prefill(tokens));
  ExpectAllClose(gpu_logits, cpu_logits, 2e-3f, 2e-3f);

  // prefill(4) + 3 decode steps == prefill(7).
  ASSERT_OK_AND_ASSIGN(std::vector<float> step,
                       gpu->Prefill(absl::MakeConstSpan(tokens).first(4)));
  for (int i = 4; i < 7; ++i) {
    SCOPED_TRACE(i);
    ASSERT_OK_AND_ASSIGN(step, gpu->Decode(tokens[i]));
    ExpectAllClose(step,
                   absl::MakeConstSpan(cpu_logits)
                       .subspan(i * config.vocab_size, config.vocab_size),
                   2e-3f, 2e-3f);
  }
}

// A 300-token uncached prefill takes the GEMM SDPA path; decode then attends
// over a 301-token cache.
TEST_F(Qwen3MlDriftRuntimeTest, RealSizeLongPrefillAndDecodeMatchXnnpack) {
  const Config config = testing::RealSize2LayerConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 320}, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(auto gpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 320}, MlDrift()));
  const std::vector<int> tokens = Tokens(300, config.vocab_size);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(tokens, /*last_token_logits_only=*/true));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu->Prefill(tokens, /*last_token_logits_only=*/true));
  ASSERT_EQ(gpu_logits.size(), static_cast<size_t>(config.vocab_size));
  ExpectAllClose(gpu_logits, cpu_logits, 3e-3f, 3e-3f);

  for (const int token : {11, 5, 42}) {
    SCOPED_TRACE(token);
    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_decode,
                         cpu->Decode(token));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_decode,
                         gpu->Decode(token));
    ExpectAllClose(gpu_decode, cpu_decode, 3e-3f, 3e-3f);
  }
}

// GQA 4:1 at head_dim 128 (the Qwen3-4B / 8B attention): short and long
// prefills, decode with one KV split (16-slot cache) and with several (a
// 320-slot cache), where one decode SDPA work group serves 4 query heads.
TEST_F(Qwen3MlDriftRuntimeTest, Gqa4Head128MatchesXnnpack) {
  const Config config = testing::Gqa4Head128Config();
  for (const auto& [max_seq_len, prefill] :
       {std::pair{16, 7}, std::pair{320, 300}}) {
    SCOPED_TRACE(prefill);
    ASSERT_OK_AND_ASSIGN(auto cpu,
                         Qwen3Runtime::CreateSynthetic(
                             config, {.max_seq_len = max_seq_len}, Xnnpack()));
    ASSERT_OK_AND_ASSIGN(auto gpu,
                         Qwen3Runtime::CreateSynthetic(
                             config, {.max_seq_len = max_seq_len}, MlDrift()));
    const std::vector<int> tokens = Tokens(prefill, config.vocab_size);
    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                         cpu->Prefill(tokens, /*last_token_logits_only=*/true));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                         gpu->Prefill(tokens, /*last_token_logits_only=*/true));
    ExpectAllClose(gpu_logits, cpu_logits, 3e-3f, 3e-3f);
    for (const int token : {11, 5, 42}) {
      SCOPED_TRACE(token);
      ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_decode,
                           cpu->Decode(token));
      ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_decode,
                           gpu->Decode(token));
      ExpectAllClose(gpu_decode, cpu_decode, 3e-3f, 3e-3f);
    }
  }
}

// A short context in a long cache: most decode KV splits see only masked keys
// and must not contribute to the merged output.
TEST_F(Qwen3MlDriftRuntimeTest, RealSizeDecodeWithEmptyKvSplitsMatchesXnnpack) {
  const Config config = testing::RealSize2LayerConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 1024}, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(auto gpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 1024}, MlDrift()));
  const std::vector<int> tokens = Tokens(20, config.vocab_size);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(tokens, /*last_token_logits_only=*/true));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu->Prefill(tokens, /*last_token_logits_only=*/true));
  ExpectAllClose(gpu_logits, cpu_logits, 2e-3f, 2e-3f);
  for (const int token : {11, 5, 42}) {
    SCOPED_TRACE(token);
    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_decode,
                         cpu->Decode(token));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_decode,
                         gpu->Decode(token));
    ExpectAllClose(gpu_decode, cpu_decode, 2e-3f, 2e-3f);
  }
}

// `Append` over cached-prefix buckets (flash SDPA with a cache) and decode
// steps reproduces a full prefill.
TEST_F(Qwen3MlDriftRuntimeTest, RealSizeAppendBucketsMatchFullPrefill) {
  const Config config = testing::RealSize2LayerConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 64}, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(
      auto gpu,
      Qwen3Runtime::CreateSynthetic(
          config, {.max_seq_len = 64, .prefill_buckets = {16, 4}}, MlDrift()));
  const std::vector<int> tokens = Tokens(23, config.vocab_size);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(tokens));
  // 23 tokens: a 16-token bucket, a 4-token bucket and 3 decode steps.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_last, gpu->Append(tokens));
  ExpectAllClose(gpu_last,
                 absl::MakeConstSpan(cpu_logits).last(config.vocab_size), 2e-3f,
                 2e-3f);
  ASSERT_OK_AND_ASSIGN(const int next, gpu->AppendNextToken({9}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_next, cpu->Decode(9));
  EXPECT_EQ(next, ArgMax(cpu_next));
}

TEST_F(Qwen3MlDriftRuntimeTest, RealSizeFp16PrefillAndDecodeAgree) {
  const Config config = testing::RealSize2LayerConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu, Qwen3Runtime::CreateSynthetic(
                                     config, {.max_seq_len = 16}, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(
      auto gpu, Qwen3Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                                              MlDrift(/*use_fp16=*/true)));
  const std::vector<int> tokens = Tokens(6, config.vocab_size);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu->Prefill(tokens));
  ExpectAllClose(gpu_logits, cpu_logits, 5e-2f, 5e-2f);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix,
                       gpu->Prefill(absl::MakeConstSpan(tokens).first(5)));
  (void)prefix;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode,
                       gpu->Decode(tokens.back()));
  ExpectAllClose(decode,
                 absl::MakeConstSpan(gpu_logits).last(config.vocab_size), 5e-2f,
                 5e-2f);
}

// Load-time Q4_0 weights (block-32 INT4 + INT8 tied head): the GPU (shader
// dequantization, FP32 activations) matches XNNPACK (dynamically quantized
// activations) within the activation-quantization error, and its decode
// matches its prefill.
TEST_F(Qwen3MlDriftRuntimeTest, RealSizeQ4_0MatchesXnnpack) {
  const Config config = testing::RealSize2LayerConfig();
  const RuntimeOptions options{
      .max_seq_len = 16,
      .weight_quantization = common::WeightQuantization::kQ4_0};
  ASSERT_OK_AND_ASSIGN(
      auto cpu, Qwen3Runtime::CreateSynthetic(config, options, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(
      auto gpu, Qwen3Runtime::CreateSynthetic(config, options, MlDrift()));
  const std::vector<int> tokens = Tokens(6, config.vocab_size);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu->Prefill(tokens));
  ExpectAllClose(gpu_logits, cpu_logits, 8e-2f, 5e-2f);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix,
                       gpu->Prefill(absl::MakeConstSpan(tokens).first(5)));
  (void)prefix;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode,
                       gpu->Decode(tokens.back()));
  ExpectAllClose(decode,
                 absl::MakeConstSpan(gpu_logits).last(config.vocab_size), 2e-3f,
                 2e-3f);
}

}  // namespace
}  // namespace litert::tensor::models::qwen3

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(MlDrift, TextDecoderRuntimeTest,
                               qwen3::Qwen3MlDriftRuntimeFixture);
}  // namespace litert::tensor::models::common::testing
