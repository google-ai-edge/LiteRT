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

// The registered LFM 2 `TensorApiDecoder` behaves like the runtime it wraps.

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
#include "tensor/models/lfm2/lfm2_config.h"
#include "tensor/models/lfm2/lfm2_forward_pass.h"
#include "tensor/models/lfm2/lfm2_runtime.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::lfm2 {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

// A tiny LFM 2 with one short-convolution and one full-attention layer.
constexpr absl::string_view kTinyConfigJson = R"({
  "model_type": "lfm2",
  "vocab_size": 64,
  "hidden_size": 32,
  "intermediate_size": 96,
  "block_multiple_of": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "layer_types": ["conv", "full_attention"]
})";

TEST(Lfm2DecoderTest, SyntheticDecoderMatchesTheRuntime) {
  EXPECT_TRUE(common::DecoderRegistry::Instance().IsRegistered("lfm2"));
  const std::string model_dir =
      absl::StrCat(::testing::TempDir(), "/lfm2_tiny");
  mkdir(model_dir.c_str(), 0755);
  std::ofstream(absl::StrCat(model_dir, "/config.json")) << kTinyConfigJson;

  ASSERT_OK_AND_ASSIGN(const std::string model_type,
                       common::ReadModelType(model_dir));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           model_type, {.model_dir = model_dir,
                                        .max_seq_len = 16,
                                        .prefill_buckets = {2},
                                        .num_threads = 1,
                                        .synthetic_weights = true}));
  EXPECT_EQ(decoder->info().model_type, "lfm2");
  EXPECT_EQ(decoder->info().backend_name, "xnnpack");
  EXPECT_THAT(decoder->info().prefill_buckets, ElementsAre(2));
  EXPECT_FALSE(decoder->info().supports_truncate);  // Conv window state.

  ASSERT_OK_AND_ASSIGN(const Config config,
                       Lfm2RuntimeTraits::ParseConfig(kTinyConfigJson));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Lfm2Runtime> runtime,
      Lfm2Runtime::CreateSynthetic(
          config, {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Lfm2ModelTraits>>(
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

TEST(Lfm2DecoderTest, DefaultPrefillBucketsFitTheSequence) {
  const std::string model_dir =
      absl::StrCat(::testing::TempDir(), "/lfm2_default_buckets");
  mkdir(model_dir.c_str(), 0755);
  std::ofstream(absl::StrCat(model_dir, "/config.json")) << kTinyConfigJson;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           "lfm2", {.model_dir = model_dir,
                                    .max_seq_len = 128,
                                    .num_threads = 1,
                                    .synthetic_weights = true}));
  EXPECT_THAT(decoder->info().prefill_buckets, ElementsAre(64, 16));
}

TEST(Lfm2DecoderTest, SyntheticMoeDecoderMatchesTheRuntime) {
  EXPECT_TRUE(common::DecoderRegistry::Instance().IsRegistered("lfm2_moe"));
  constexpr absl::string_view kTinyMoeConfigJson = R"({
    "model_type": "lfm2_moe",
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 3,
    "num_dense_layers": 1,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "use_expert_bias": true,
    "norm_topk_prob": true,
    "routed_scaling_factor": 1.0,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "layer_types": ["conv", "full_attention", "conv"]
  })";
  const std::string model_dir =
      absl::StrCat(::testing::TempDir(), "/lfm2_moe_tiny");
  mkdir(model_dir.c_str(), 0755);
  std::ofstream(absl::StrCat(model_dir, "/config.json")) << kTinyMoeConfigJson;

  ASSERT_OK_AND_ASSIGN(const std::string model_type,
                       common::ReadModelType(model_dir));
  EXPECT_EQ(model_type, "lfm2_moe");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<common::TensorApiDecoder> decoder,
                       common::DecoderRegistry::Instance().Create(
                           model_type, {.model_dir = model_dir,
                                        .max_seq_len = 16,
                                        .prefill_buckets = {2},
                                        .num_threads = 1,
                                        .synthetic_weights = true}));
  EXPECT_EQ(decoder->info().model_type, "lfm2_moe");

  ASSERT_OK_AND_ASSIGN(const Config config,
                       Lfm2RuntimeTraits::ParseConfig(kTinyMoeConfigJson));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Lfm2Runtime> runtime,
      Lfm2Runtime::CreateSynthetic(
          config, {.max_seq_len = 16},
          std::make_unique<common::XnnpackRuntimeBackend<Lfm2ModelTraits>>(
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
}  // namespace litert::tensor::models::lfm2
