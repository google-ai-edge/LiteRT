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

// The registered Qwen3 `TensorApiDecoder` behaves like the runtime it wraps.

#include <sys/stat.h>

#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_forward_pass.h"
#include "tensor/models/qwen3/qwen3_runtime.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3 {
namespace {

using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

// A tiny Qwen3 with two attention layers.
constexpr absl::string_view kTinyConfigJson = R"({
  "architectures": ["Qwen3ForCausalLM"],
  "model_type": "qwen3",
  "vocab_size": 64,
  "hidden_size": 32,
  "intermediate_size": 64,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 16,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000,
  "rope_scaling": null,
  "tie_word_embeddings": true
})";

std::string WriteTinyModelDir(absl::string_view name) {
  const std::string model_dir = absl::StrCat(::testing::TempDir(), "/", name);
  mkdir(model_dir.c_str(), 0755);
  std::ofstream(absl::StrCat(model_dir, "/config.json")) << kTinyConfigJson;
  return model_dir;
}

TEST(Qwen3DecoderTest, SyntheticDecoderMatchesTheRuntimeAndTruncates) {
  EXPECT_TRUE(common::DecoderRegistry::Instance().IsRegistered("qwen3"));
  const std::string model_dir = WriteTinyModelDir("qwen3_tiny");

  ASSERT_OK_AND_ASSIGN(const std::string model_type,
                       common::ReadModelType(model_dir));
  EXPECT_EQ(model_type, "qwen3");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           model_type, {.model_dir = model_dir,
                                        .max_seq_len = 16,
                                        .prefill_buckets = {2},
                                        .num_threads = 1,
                                        .synthetic_weights = true}));
  EXPECT_EQ(decoder->info().model_type, "qwen3");
  EXPECT_EQ(decoder->info().model_name, "Qwen3");
  EXPECT_EQ(decoder->info().backend_name, "xnnpack");
  EXPECT_EQ(decoder->info().vocab_size, 64);
  EXPECT_THAT(decoder->info().prefill_buckets, ElementsAre(2));
  EXPECT_TRUE(decoder->info().supports_truncate);  // KV caches only.
  EXPECT_TRUE(decoder->IsEndOfTurn(kImEndToken));

  ASSERT_OK_AND_ASSIGN(const Config config,
                       Qwen3RuntimeTraits::ParseConfig(kTinyConfigJson));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3Runtime> runtime,
      Qwen3Runtime::CreateSynthetic(
          config, {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Qwen3ModelTraits>>(
              common::XnnpackBackendOptions{.num_threads = 1})));
  const std::vector<int> tokens = {2, 4, 1, 7, 3};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       runtime->Prefill(tokens));

  ASSERT_OK_AND_ASSIGN(std::vector<float> logits,
                       decoder->Append(absl::MakeConstSpan(tokens).first(2)));
  ASSERT_OK_AND_ASSIGN(logits,
                       decoder->Append(absl::MakeConstSpan(tokens).subspan(2)));
  ASSERT_THAT(logits, SizeIs(64));
  EXPECT_THAT(logits, Pointwise(FloatNear(1e-5f),
                                absl::MakeConstSpan(ref_logits).last(64)));
  EXPECT_EQ(decoder->position(), 5);

  // Rewinding to 3 tokens and re-appending the 4th reproduces its logits.
  ASSERT_OK(decoder->Truncate(3));
  ASSERT_OK_AND_ASSIGN(logits, decoder->Append({tokens[3]}));
  EXPECT_THAT(logits,
              Pointwise(FloatNear(1e-5f),
                        absl::MakeConstSpan(ref_logits).subspan(3 * 64, 64)));
  ASSERT_OK_AND_ASSIGN(const int next, decoder->AppendNextToken({tokens[4]}));
  EXPECT_EQ(next, ArgMax(absl::MakeConstSpan(ref_logits).last(64)));
}

TEST(Qwen3DecoderTest, DefaultPrefillBucketsFitTheSequence) {
  const std::string model_dir = WriteTinyModelDir("qwen3_default_buckets");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           "qwen3", {.model_dir = model_dir,
                                     .max_seq_len = 128,
                                     .num_threads = 1,
                                     .synthetic_weights = true}));
  EXPECT_THAT(decoder->info().prefill_buckets, ElementsAre(64, 16));
}

}  // namespace
}  // namespace litert::tensor::models::qwen3
