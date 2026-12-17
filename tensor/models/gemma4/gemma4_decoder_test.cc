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

// The registered Gemma 4 `TensorApiDecoder` ("gemma4" and "gemma4_text")
// behaves like the runtime it wraps across both E2B/E4B (PLE + KV sharing +
// double-wide MLP) and 26B-A4B (parallel Sparse MoE + `attention_k_eq_v`)
// configurations.

#include <sys/stat.h>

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
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::gemma4 {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

// A tiny Gemma 4 E2B-style multimodal config with PLE, KV sharing, and
// double-wide MLP on shared layers.
constexpr absl::string_view kTinyE2bConfigJson = R"({
  "model_type": "gemma4",
  "text_config": {
    "model_type": "gemma4_text",
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "global_head_dim": 32,
    "sliding_window": 16,
    "num_kv_shared_layers": 2,
    "vocab_size_per_layer_input": 64,
    "hidden_size_per_layer_input": 16,
    "use_double_wide_mlp": true,
    "layer_types": [
      "sliding_attention",
      "full_attention",
      "sliding_attention",
      "full_attention"
    ]
  }
})";

TEST(Gemma4DecoderTest, SyntheticDecoderMatchesTheRuntime) {
  EXPECT_TRUE(common::DecoderRegistry::Instance().IsRegistered("gemma4"));
  EXPECT_TRUE(common::DecoderRegistry::Instance().IsRegistered("gemma4_text"));
  const std::string model_dir =
      absl::StrCat(::testing::TempDir(), "/gemma4_e2b_tiny");
  mkdir(model_dir.c_str(), 0755);
  std::ofstream(absl::StrCat(model_dir, "/config.json")) << kTinyE2bConfigJson;

  ASSERT_OK_AND_ASSIGN(const std::string model_type,
                       common::ReadModelType(model_dir));
  EXPECT_EQ(model_type, "gemma4");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           model_type, {.model_dir = model_dir,
                                        .max_seq_len = 16,
                                        .prefill_buckets = {2},
                                        .num_threads = 1,
                                        .synthetic_weights = true}));
  EXPECT_EQ(decoder->info().model_type, "gemma4");
  EXPECT_EQ(decoder->info().backend_name, "xnnpack");
  EXPECT_THAT(decoder->info().prefill_buckets, ElementsAre(2));
  EXPECT_FALSE(decoder->info().supports_truncate);  // Sliding-window KV cache.

  ASSERT_OK_AND_ASSIGN(const Config config,
                       Gemma4RuntimeTraits::ParseConfig(kTinyE2bConfigJson));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Gemma4Runtime> runtime,
      Gemma4Runtime::CreateSynthetic(
          config, {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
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
  EXPECT_THAT(decoder->Truncate(1),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(Gemma4DecoderTest, DefaultPrefillBucketsFitTheSequence) {
  const std::string model_dir =
      absl::StrCat(::testing::TempDir(), "/gemma4_default_buckets");
  mkdir(model_dir.c_str(), 0755);
  std::ofstream(absl::StrCat(model_dir, "/config.json")) << kTinyE2bConfigJson;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           "gemma4", {.model_dir = model_dir,
                                      .max_seq_len = 128,
                                      .num_threads = 1,
                                      .synthetic_weights = true}));
  EXPECT_THAT(decoder->info().prefill_buckets, ElementsAre(64, 16));
}

TEST(Gemma4DecoderTest, SyntheticMoeDecoderMatchesTheRuntime) {
  constexpr absl::string_view kTinyMoeConfigJson = R"({
    "model_type": "gemma4_text",
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "head_dim": 16,
    "global_head_dim": 32,
    "sliding_window": 16,
    "attention_k_eq_v": true,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "use_double_wide_mlp": false,
    "enable_moe_block": true,
    "num_experts": 4,
    "top_k_experts": 2,
    "moe_intermediate_size": 32,
    "layer_types": ["sliding_attention", "full_attention"]
  })";
  const std::string model_dir =
      absl::StrCat(::testing::TempDir(), "/gemma4_moe_tiny");
  mkdir(model_dir.c_str(), 0755);
  std::ofstream(absl::StrCat(model_dir, "/config.json")) << kTinyMoeConfigJson;

  ASSERT_OK_AND_ASSIGN(const std::string model_type,
                       common::ReadModelType(model_dir));
  EXPECT_EQ(model_type, "gemma4_text");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           model_type, {.model_dir = model_dir,
                                        .max_seq_len = 16,
                                        .prefill_buckets = {2},
                                        .num_threads = 1,
                                        .synthetic_weights = true}));
  EXPECT_EQ(decoder->info().model_type, "gemma4_text");

  ASSERT_OK_AND_ASSIGN(const Config config,
                       Gemma4RuntimeTraits::ParseConfig(kTinyMoeConfigJson));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Gemma4Runtime> runtime,
      Gemma4Runtime::CreateSynthetic(
          config, {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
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
}

}  // namespace
}  // namespace litert::tensor::models::gemma4
