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

// The registered Qwen 3.5 `TensorApiDecoder` behaves like the runtime it
// wraps.

#include <sys/stat.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_graph.h"
#include "tensor/models/qwen3_5/qwen3_5_runtime.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3_5 {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

// A tiny text-only Qwen 3.5 with one linear-attention and one full-attention
// layer.
constexpr absl::string_view kTinyConfigJson = R"({
  "model_type": "qwen3_5_text",
  "vocab_size": 64,
  "hidden_size": 32,
  "intermediate_size": 64,
  "num_hidden_layers": 2,
  "rms_norm_eps": 1e-6,
  "tie_word_embeddings": true,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 32,
  "attn_output_gate": true,
  "rope_theta": 10000.0,
  "partial_rotary_factor": 0.5,
  "layer_types": ["linear_attention", "full_attention"],
  "linear_num_key_heads": 2,
  "linear_num_value_heads": 2,
  "linear_key_head_dim": 16,
  "linear_value_head_dim": 16,
  "linear_conv_kernel_dim": 4
})";

std::string WriteModelDir(absl::string_view name) {
  const std::string dir = absl::StrCat(::testing::TempDir(), "/", name);
  mkdir(dir.c_str(), 0755);
  std::ofstream(absl::StrCat(dir, "/config.json")) << kTinyConfigJson;
  return dir;
}

TEST(Qwen3_5DecoderTest, IsRegisteredForTheMultimodalAndTextModelTypes) {
  EXPECT_TRUE(common::DecoderRegistry::Instance().IsRegistered("qwen3_5"));
  EXPECT_TRUE(common::DecoderRegistry::Instance().IsRegistered("qwen3_5_text"));
}

TEST(Qwen3_5DecoderTest, SyntheticDecoderMatchesTheRuntime) {
  const std::string model_dir = WriteModelDir("qwen3_5_tiny");
  ASSERT_OK_AND_ASSIGN(const std::string model_type,
                       common::ReadModelType(model_dir));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           model_type, {.model_dir = model_dir,
                                        .max_seq_len = 16,
                                        .prefill_buckets = {4, 2},
                                        .num_threads = 1,
                                        .synthetic_weights = true}));
  const common::DecoderInfo& info = decoder->info();
  EXPECT_EQ(info.model_type, "qwen3_5");
  EXPECT_EQ(info.model_name, "Qwen3.5");
  EXPECT_EQ(info.backend_name, "xnnpack");
  EXPECT_EQ(info.vocab_size, 64);
  EXPECT_EQ(info.hidden_size, 32);
  EXPECT_EQ(info.max_seq_len, 16);
  EXPECT_THAT(info.prefill_buckets, ElementsAre(4, 2));
  EXPECT_FALSE(info.supports_truncate);  // Gated DeltaNet state.

  ASSERT_OK_AND_ASSIGN(const Config config,
                       Qwen3_5RuntimeTraits::ParseConfig(kTinyConfigJson));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> runtime,
      Qwen3_5Runtime::CreateSynthetic(
          config, {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Qwen3_5ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));
  const std::vector<int> tokens = {1, 3, 5, 2, 4, 1, 7};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       runtime->Prefill(tokens));

  ASSERT_OK(decoder->Warmup());
  ASSERT_OK_AND_ASSIGN(std::vector<float> logits,
                       decoder->Append(absl::MakeConstSpan(tokens).first(3)));
  ASSERT_OK_AND_ASSIGN(logits,
                       decoder->Append(absl::MakeConstSpan(tokens).subspan(3)));
  ASSERT_THAT(logits, SizeIs(64));
  EXPECT_EQ(decoder->position(), 7);
  EXPECT_THAT(logits, Pointwise(FloatNear(1e-5f),
                                absl::MakeConstSpan(ref_logits).last(64)));

  EXPECT_THAT(decoder->Truncate(3),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  ASSERT_OK(decoder->Truncate(0));
  EXPECT_EQ(decoder->position(), 0);
  for (const int token : {0, 1, 63}) {
    EXPECT_EQ(decoder->IsEndOfTurn(token),
              Qwen3_5RuntimeTraits::IsEndOfTurn(token));
  }
}

TEST(Qwen3_5DecoderTest, AppendNextTokenPicksTheArgMaxOfAppend) {
  const std::string model_dir = WriteModelDir("qwen3_5_next_token");
  const common::DecoderOptions options = {.model_dir = model_dir,
                                          .max_seq_len = 16,
                                          .prefill_buckets = {4, 2},
                                          .num_threads = 1,
                                          .synthetic_weights = true};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<common::TensorApiDecoder> logits_decoder,
      common::DecoderRegistry::Instance().Create("qwen3_5", options));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<common::TensorApiDecoder> token_decoder,
      common::DecoderRegistry::Instance().Create("qwen3_5", options));

  // A prompt of a bucket pass and a decode step, then decode steps.
  std::vector<int> appended = {1, 3, 5, 2, 4};
  for (int step = 0; step < 4; ++step) {
    ASSERT_OK_AND_ASSIGN(const std::vector<float> logits,
                         logits_decoder->Append(appended));
    const int expected = static_cast<int>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    EXPECT_THAT(token_decoder->AppendNextToken(appended),
                IsOkAndHolds(expected));
    appended = {expected};
  }
  EXPECT_EQ(token_decoder->position(), logits_decoder->position());
}

TEST(Qwen3_5DecoderTest, DefaultPrefillBucketsFitTheGatedDeltaNetPasses) {
  const std::string model_dir = WriteModelDir("qwen3_5_default_buckets");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           "qwen3_5", {.model_dir = model_dir,
                                       .max_seq_len = 512,
                                       .num_threads = 1,
                                       .synthetic_weights = true}));
  // XNNPACK runs Gated DeltaNet passes of up to 64 tokens.
  EXPECT_THAT(decoder->info().prefill_buckets,
              ElementsAre(kMaxRecurrentPrefillTokens, 16));
  // Each pass compiles, and a prompt longer than the largest one runs.
  ASSERT_OK(decoder->Warmup());
  const std::vector<int> prompt(100, 3);
  EXPECT_THAT(decoder->Append(prompt), IsOkAndHolds(SizeIs(64)));
}

TEST(Qwen3_5DecoderTest, ReportsMissingCheckpoints) {
  const std::string model_dir = WriteModelDir("qwen3_5_no_weights");
  EXPECT_FALSE(
      common::DecoderRegistry::Instance()
          .Create("qwen3_5", {.model_dir = model_dir, .num_threads = 1})
          .ok());
}

}  // namespace
}  // namespace litert::tensor::models::qwen3_5
