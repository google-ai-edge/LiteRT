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

#include "tensor/models/qwen3/qwen3_config.h"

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

namespace litert::tensor::models::qwen3 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

std::string ReadTestdata(absl::string_view name) {
  absl::StatusOr<std::string> contents =
      common::testing::ReadFileContents(common::testing::TestSrcPath(
          common::testing::JoinPath("qwen3/testdata", name)));
  ABSL_CHECK_OK(contents.status());
  return *contents;
}

void ExpectSameConfig(const Config& actual, const Config& expected) {
  EXPECT_EQ(actual.vocab_size, expected.vocab_size);
  EXPECT_EQ(actual.hidden_size, expected.hidden_size);
  EXPECT_EQ(actual.intermediate_size, expected.intermediate_size);
  EXPECT_EQ(actual.num_hidden_layers, expected.num_hidden_layers);
  EXPECT_FLOAT_EQ(actual.rms_norm_eps, expected.rms_norm_eps);
  EXPECT_EQ(actual.tie_word_embeddings, expected.tie_word_embeddings);
  EXPECT_EQ(actual.num_attention_heads, expected.num_attention_heads);
  EXPECT_EQ(actual.num_key_value_heads, expected.num_key_value_heads);
  EXPECT_EQ(actual.head_dim, expected.head_dim);
  EXPECT_FLOAT_EQ(actual.rope_theta, expected.rope_theta);
  EXPECT_EQ(actual.max_position_embeddings, expected.max_position_embeddings);
}

TEST(Qwen3ConfigTest, ParsesTheQwen3_0_6BConfig) {
  ASSERT_OK_AND_ASSIGN(
      const Config config,
      Config::FromHfConfigJson(ReadTestdata("qwen3_0_6b_config.json")));
  const Config expected = Config::Qwen3_0_6B();
  ExpectSameConfig(config, expected);
  EXPECT_EQ(config.vocab_size, 151936);
  EXPECT_EQ(config.hidden_size, 1024);
  EXPECT_EQ(config.intermediate_size, 3072);
  EXPECT_EQ(config.num_hidden_layers, 28);
  EXPECT_EQ(config.num_attention_heads, 16);
  EXPECT_EQ(config.num_key_value_heads, 8);
  EXPECT_EQ(config.head_dim, 128);
  EXPECT_TRUE(config.tie_word_embeddings);
  EXPECT_FLOAT_EQ(config.rope_theta, 1e6f);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-6f);
  EXPECT_EQ(config.QueryProjectionDim(), 2048);
  EXPECT_EQ(config.KvProjectionDim(), 1024);
  EXPECT_EQ(config.RotaryDim(), 128);
  EXPECT_THAT(config.Validate(), IsOk());
}

TEST(Qwen3ConfigTest, ParsesTheQwen3_4BConfig) {
  ASSERT_OK_AND_ASSIGN(
      const Config config,
      Config::FromHfConfigJson(ReadTestdata("qwen3_4b_config.json")));
  ExpectSameConfig(config, Config::Qwen3_4B());
  EXPECT_EQ(config.hidden_size, 2560);
  EXPECT_EQ(config.intermediate_size, 9728);
  EXPECT_EQ(config.num_hidden_layers, 36);
  EXPECT_EQ(config.num_attention_heads, 32);
  EXPECT_EQ(config.num_key_value_heads, 8);
  EXPECT_EQ(config.QueryProjectionDim(), 4096);
  EXPECT_TRUE(config.tie_word_embeddings);
}

// The 1.7B and 8B `config.json` fields that differ from 0.6B (8B unties the
// lm_head).
TEST(Qwen3ConfigTest, ParsesThe1_7BAnd8BConfigs) {
  ASSERT_OK_AND_ASSIGN(const Config config_1_7b, Config::FromHfConfigJson(R"({
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
    "attention_bias": false, "head_dim": 128, "hidden_act": "silu",
    "hidden_size": 2048, "intermediate_size": 6144,
    "max_position_embeddings": 40960, "num_attention_heads": 16,
    "num_hidden_layers": 28, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
    "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null,
    "tie_word_embeddings": true, "use_sliding_window": false,
    "vocab_size": 151936})"));
  ExpectSameConfig(config_1_7b, Config::Qwen3_1_7B());

  ASSERT_OK_AND_ASSIGN(const Config config_8b, Config::FromHfConfigJson(R"({
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
    "attention_bias": false, "head_dim": 128, "hidden_act": "silu",
    "hidden_size": 4096, "intermediate_size": 12288,
    "max_position_embeddings": 40960, "num_attention_heads": 32,
    "num_hidden_layers": 36, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
    "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null,
    "tie_word_embeddings": false, "use_sliding_window": false,
    "vocab_size": 151936})"));
  ExpectSameConfig(config_8b, Config::Qwen3_8B());
  EXPECT_FALSE(config_8b.tie_word_embeddings);
  for (const Config& config : {Config::Qwen3_0_6B(), Config::Qwen3_1_7B(),
                               Config::Qwen3_4B(), Config::Qwen3_8B()}) {
    EXPECT_THAT(config.Validate(), IsOk());
  }
}

// transformers >= 4.57 writes `rope_parameters` and `layer_types`; like
// `Qwen3Config`, a missing `head_dim` is `hidden_size / num_attention_heads`
// and a missing `tie_word_embeddings` means untied.
TEST(Qwen3ConfigTest, AcceptsRopeParametersLayerTypesAndDefaults) {
  ASSERT_OK_AND_ASSIGN(const Config config, Config::FromHfConfigJson(R"({
    "model_type": "qwen3", "vocab_size": 64, "hidden_size": 64,
    "intermediate_size": 96, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2,
    "rope_parameters": {"rope_type": "default", "rope_theta": 50000.0},
    "layer_types": ["full_attention", "full_attention"]})"));
  EXPECT_EQ(config.head_dim, 16);
  EXPECT_FALSE(config.tie_word_embeddings);
  EXPECT_FLOAT_EQ(config.rope_theta, 50000.0f);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-6f);
}

TEST(Qwen3ConfigTest, RejectsMalformedAndUnsupportedConfigs) {
  EXPECT_THAT(Config::FromHfConfigJson("not json").status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(Config::FromHfConfigJson(R"({"model_type": "qwen3_5"})").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported model_type")));
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"hidden_size": "big"})").status(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("hidden_size")));
  // Missing required fields.
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"model_type": "qwen3", "vocab_size": 8})")
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("missing")));

  constexpr absl::string_view kTinyFields = R"(
    "model_type": "qwen3", "vocab_size": 64, "hidden_size": 64,
    "intermediate_size": 96, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16)";
  auto parse_with = [&](absl::string_view extra) {
    return Config::FromHfConfigJson(std::string("{") +
                                    std::string(kTinyFields) + ", " +
                                    std::string(extra) + "}")
        .status();
  };
  EXPECT_THAT(
      parse_with(R"("attention_bias": true)"),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("attention_bias")));
  EXPECT_THAT(
      parse_with(R"("use_sliding_window": true)"),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("sliding_window")));
  EXPECT_THAT(parse_with(R"("hidden_act": "gelu")"),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("gelu")));
  EXPECT_THAT(parse_with(R"("rope_scaling": {"rope_type": "yarn",
                            "factor": 4.0})"),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("yarn")));
  EXPECT_THAT(
      parse_with(R"("layer_types": ["full_attention", "sliding_attention"])"),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("sliding_attention")));
  EXPECT_THAT(
      parse_with(R"("layer_types": ["full_attention"])"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("layer_types")));

  Config bad = Config::Qwen3_0_6B();
  bad.head_dim = 127;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument,
                                       HasSubstr("head_dim")));
  bad = Config::Qwen3_0_6B();
  bad.num_key_value_heads = 3;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  bad = Config::Qwen3_0_6B();
  bad.vocab_size = 0;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::tensor::models::qwen3
