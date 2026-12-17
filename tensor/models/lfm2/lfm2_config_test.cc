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

#include "tensor/models/lfm2/lfm2_config.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::lfm2 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

constexpr absl::string_view kConfigPath =
    "lfm2/testdata/lfm2_5_1_2b_config.json";

std::string ReadTestConfig() {
  absl::StatusOr<std::string> contents = common::testing::ReadFileContents(
      common::testing::TestSrcPath(kConfigPath));
  ABSL_CHECK_OK(contents.status());
  return *contents;
}

TEST(Lfm2ConfigTest, ParsesTheHuggingFaceConfigOf1_2B) {
  ASSERT_OK_AND_ASSIGN(Config config,
                       Config::FromHfConfigJson(ReadTestConfig()));
  const Config expected = Config::Lfm2_5_1_2B();

  EXPECT_EQ(config.vocab_size, 65536);
  EXPECT_EQ(config.hidden_size, 2048);
  EXPECT_EQ(config.intermediate_size, 12288);
  EXPECT_EQ(config.FfnDim(), 8192);
  EXPECT_EQ(config.num_hidden_layers, 16);
  EXPECT_FLOAT_EQ(config.norm_eps, 1e-5f);
  EXPECT_TRUE(config.tie_word_embeddings);
  EXPECT_EQ(config.num_attention_heads, 32);
  EXPECT_EQ(config.num_key_value_heads, 8);
  EXPECT_EQ(config.HeadDim(), 64);
  EXPECT_EQ(config.RotaryDim(), 64);
  EXPECT_FLOAT_EQ(config.rope_theta, 1e6f);
  EXPECT_EQ(config.conv_L_cache, 3);
  EXPECT_EQ(config.ConvStateLen(), 2);
  EXPECT_FALSE(config.conv_bias);
  EXPECT_EQ(config.ConvInProjDim(), 3 * 2048);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kFullAttention), 6);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kConv), 10);
  EXPECT_EQ(config.layer_types, expected.layer_types);
  for (int l : {2, 5, 8, 10, 12, 14}) {
    EXPECT_EQ(config.GetLayerType(l), LayerType::kFullAttention) << l;
  }
  EXPECT_THAT(config.Validate(), IsOk());
  EXPECT_THAT(expected.Validate(), IsOk());
}

TEST(Lfm2ConfigTest, AcceptsCanonicalNamesAndFullAttnIdxs) {
  ASSERT_OK_AND_ASSIGN(Config config, Config::FromHfConfigJson(R"({
    "model_type": "lfm2", "vocab_size": 100, "hidden_size": 64,
    "intermediate_size": 96, "block_multiple_of": 32,
    "num_hidden_layers": 4, "num_attention_heads": 4,
    "num_key_value_heads": 2, "norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 50000.0, "rope_type": "default"},
    "full_attn_idxs": [1, 3]})"));
  EXPECT_EQ(config.hidden_size, 64);
  EXPECT_EQ(config.FfnDim(), 64);
  EXPECT_FLOAT_EQ(config.norm_eps, 1e-6f);
  EXPECT_FLOAT_EQ(config.rope_theta, 50000.0f);
  EXPECT_THAT(config.layer_types,
              ElementsAre(LayerType::kConv, LayerType::kFullAttention,
                          LayerType::kConv, LayerType::kFullAttention));
}

TEST(Lfm2ConfigTest, DefaultsToAttentionEverywhereWithoutASchedule) {
  ASSERT_OK_AND_ASSIGN(Config config, Config::FromHfConfigJson(R"({
    "model_type": "lfm2", "vocab_size": 100, "hidden_size": 64,
    "num_hidden_layers": 2, "num_attention_heads": 4,
    "num_key_value_heads": 2})"));
  EXPECT_THAT(config.layer_types, ElementsAre(LayerType::kFullAttention,
                                              LayerType::kFullAttention));
}

TEST(Lfm2ConfigTest, ParsesLfm2Moe8BA1BConfig) {
  ASSERT_OK_AND_ASSIGN(Config config, Config::FromHfConfigJson(R"({
    "model_type": "lfm2_moe",
    "vocab_size": 65536,
    "hidden_size": 2048,
    "intermediate_size": 7168,
    "moe_intermediate_size": 1792,
    "num_hidden_layers": 24,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "num_dense_layers": 2,
    "num_experts": 32,
    "num_experts_per_tok": 4,
    "use_expert_bias": true,
    "norm_topk_prob": true,
    "routed_scaling_factor": 1.0,
    "norm_eps": 1e-5,
    "rope_theta": 1000000.0,
    "conv_L_cache": 3,
    "full_attn_idxs": [2, 6, 10, 14, 18, 21]
  })"));
  const Config expected = Config::Lfm2_8B_A1B();
  EXPECT_TRUE(config.IsMoe());
  EXPECT_FALSE(config.IsMoeLayer(0));
  EXPECT_FALSE(config.IsMoeLayer(1));
  EXPECT_TRUE(config.IsMoeLayer(2));
  EXPECT_TRUE(config.IsMoeLayer(23));
  EXPECT_EQ(config.FfnDim(), 7168);
  EXPECT_EQ(config.moe_intermediate_size, 1792);
  EXPECT_EQ(config.num_experts, 32);
  EXPECT_EQ(config.num_experts_per_tok, 4);
  EXPECT_EQ(config.layer_types, expected.layer_types);
  EXPECT_THAT(config.Validate(), IsOk());
  EXPECT_THAT(expected.Validate(), IsOk());
}

TEST(Lfm2ConfigTest, RejectsMalformedInput) {
  EXPECT_THAT(Config::FromHfConfigJson("not json").status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(Config::FromHfConfigJson(R"({"model_type": "llama"})").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported model_type")));
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"hidden_size": "big"})").status(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("hidden_size")));
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"model_type": "lfm2", "vocab_size": 8,
        "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 1,
        "num_key_value_heads": 1, "layer_types": ["moe"]})")
          .status(),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("moe")));
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"model_type": "lfm2",
        "vocab_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
        "num_attention_heads": 1, "num_key_value_heads": 1,
        "full_attn_idxs": [3]})")
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("out of range")));

  Config bad = Config::Lfm2_5_1_2B();
  bad.num_key_value_heads = 3;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  bad = Config::Lfm2_5_1_2B();
  bad.conv_bias = true;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kUnimplemented));
  bad = Config::Lfm2_5_1_2B();
  bad.layer_types.pop_back();
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::tensor::models::lfm2
