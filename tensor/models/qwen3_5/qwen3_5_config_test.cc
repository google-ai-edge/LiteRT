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

#include "tensor/models/qwen3_5/qwen3_5_config.h"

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

namespace litert::tensor::models::qwen3_5 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

constexpr absl::string_view kConfigPath =
    "qwen3_5/testdata/qwen3_5_0_8b_config.json";
constexpr absl::string_view kConfig27BPath =
    "qwen3_5/testdata/qwen3_5_27b_config.json";

std::string ReadTestConfig(absl::string_view path = kConfigPath) {
  absl::StatusOr<std::string> contents =
      common::testing::ReadFileContents(common::testing::TestSrcPath(path));
  ABSL_CHECK_OK(contents.status());
  return *contents;
}

TEST(Qwen3_5ConfigTest, ParsesTheHuggingFaceConfigOf0_8B) {
  ASSERT_OK_AND_ASSIGN(Config config,
                       Config::FromHfConfigJson(ReadTestConfig()));

  EXPECT_EQ(config.vocab_size, 248320);
  EXPECT_EQ(config.hidden_size, 1024);
  EXPECT_EQ(config.intermediate_size, 3584);
  EXPECT_EQ(config.num_hidden_layers, 24);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-6f);
  EXPECT_TRUE(config.tie_word_embeddings);

  EXPECT_EQ(config.num_attention_heads, 8);
  EXPECT_EQ(config.num_key_value_heads, 2);
  EXPECT_EQ(config.head_dim, 256);
  EXPECT_TRUE(config.attn_output_gate);
  EXPECT_FLOAT_EQ(config.rope_theta, 1e7f);
  EXPECT_FLOAT_EQ(config.partial_rotary_factor, 0.25f);

  EXPECT_EQ(config.linear_num_key_heads, 16);
  EXPECT_EQ(config.linear_num_value_heads, 16);
  EXPECT_EQ(config.linear_key_head_dim, 128);
  EXPECT_EQ(config.linear_value_head_dim, 128);
  EXPECT_EQ(config.linear_conv_kernel_dim, 4);
}

TEST(Qwen3_5ConfigTest, ReadsTheHybridLayerSchedule) {
  ASSERT_OK_AND_ASSIGN(Config config,
                       Config::FromHfConfigJson(ReadTestConfig()));

  ASSERT_EQ(config.layer_types.size(), 24);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kLinearAttention), 18);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kFullAttention), 6);
  // Every 4th layer is full attention: 3, 7, 11, 15, 19, 23.
  for (int i = 0; i < 24; ++i) {
    EXPECT_EQ(config.GetLayerType(i), (i + 1) % 4 == 0
                                          ? LayerType::kFullAttention
                                          : LayerType::kLinearAttention)
        << "layer " << i;
  }
}

TEST(Qwen3_5ConfigTest, DerivedSizesMatchTheCheckpointShapes) {
  ASSERT_OK_AND_ASSIGN(Config config,
                       Config::FromHfConfigJson(ReadTestConfig()));

  // self_attn.q_proj.weight is [8 * 256 * 2, 1024]: query and gate per head.
  EXPECT_EQ(config.QueryProjectionDim(), 4096);
  EXPECT_EQ(config.KvProjectionDim(), 512);
  EXPECT_EQ(config.RotaryDim(), 64);
  // linear_attn.in_proj_qkv.weight is [2 * 2048 + 2048, 1024].
  EXPECT_EQ(config.LinearKeyDim(), 2048);
  EXPECT_EQ(config.LinearValueDim(), 2048);
  EXPECT_EQ(config.LinearConvDim(), 6144);
}

TEST(Qwen3_5ConfigTest, PresetMatchesTheParsedConfig) {
  ASSERT_OK_AND_ASSIGN(Config parsed,
                       Config::FromHfConfigJson(ReadTestConfig()));
  const Config preset = Config::Qwen3_5_0_8B();

  EXPECT_THAT(preset.Validate(), IsOk());
  EXPECT_EQ(preset.vocab_size, parsed.vocab_size);
  EXPECT_EQ(preset.hidden_size, parsed.hidden_size);
  EXPECT_EQ(preset.intermediate_size, parsed.intermediate_size);
  EXPECT_EQ(preset.num_hidden_layers, parsed.num_hidden_layers);
  EXPECT_EQ(preset.num_attention_heads, parsed.num_attention_heads);
  EXPECT_EQ(preset.num_key_value_heads, parsed.num_key_value_heads);
  EXPECT_EQ(preset.head_dim, parsed.head_dim);
  EXPECT_EQ(preset.layer_types, parsed.layer_types);
}

TEST(Qwen3_5ConfigTest, AcceptsABareTextConfigWithAnInterval) {
  constexpr absl::string_view kBare = R"json({
    "model_type": "qwen3_5_text",
    "vocab_size": 100, "hidden_size": 16, "intermediate_size": 32,
    "num_hidden_layers": 8, "num_attention_heads": 2,
    "num_key_value_heads": 1, "head_dim": 8,
    "full_attention_interval": 2,
    "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
    "tie_word_embeddings": false
  })json";
  ASSERT_OK_AND_ASSIGN(Config config, Config::FromHfConfigJson(kBare));

  EXPECT_FALSE(config.tie_word_embeddings);
  EXPECT_FLOAT_EQ(config.rope_theta, 10000.0f);
  EXPECT_EQ(config.RotaryDim(), 4);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kFullAttention), 4);
  EXPECT_EQ(config.GetLayerType(0), LayerType::kLinearAttention);
  EXPECT_EQ(config.GetLayerType(1), LayerType::kFullAttention);
}

TEST(Qwen3_5ConfigTest, RejectsMalformedInput) {
  EXPECT_THAT(Config::FromHfConfigJson("not json").status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"hidden_size": "big"})").status(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("hidden_size")));
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"layer_types": ["moe_attention"]})")
          .status(),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("moe_attention")));
  EXPECT_THAT(Config::FromHfConfigJson(R"({"model_type": "qwen2"})").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported model_type 'qwen2'")));
  EXPECT_THAT(
      Config::FromHfConfigJson(R"({"model_type": "qwen3_5_moe"})").status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("unsupported model_type 'qwen3_5_moe'")));
  EXPECT_THAT(Config::FromHfConfigJson(R"({})").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("missing required field 'model_type'")));
  EXPECT_THAT(Config::FromHfConfigJson(R"({"model_type": "qwen3_5"})").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("missing required field")));
}

TEST(Qwen3_5ConfigTest, ValidateCatchesInconsistentHeads) {
  Config config = Config::Qwen3_5_0_8B();
  config.num_key_value_heads = 3;
  EXPECT_THAT(config.Validate(), StatusIs(absl::StatusCode::kInvalidArgument,
                                          HasSubstr("num_key_value_heads")));

  config = Config::Qwen3_5_0_8B();
  config.partial_rotary_factor = 0.3f;  // 76.8 -> 76, fine; 0.03 -> 7, odd.
  EXPECT_THAT(config.Validate(), IsOk());
  config.partial_rotary_factor = 0.03f;
  EXPECT_THAT(config.Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("even")));
}

TEST(Qwen3_5ConfigTest, ParsesTheHuggingFaceConfigOf27B) {
  ASSERT_OK_AND_ASSIGN(
      Config config, Config::FromHfConfigJson(ReadTestConfig(kConfig27BPath)));

  EXPECT_EQ(config.vocab_size, 248320);
  EXPECT_EQ(config.hidden_size, 5120);
  EXPECT_EQ(config.intermediate_size, 17408);
  EXPECT_EQ(config.num_hidden_layers, 64);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-6f);
  EXPECT_FALSE(config.tie_word_embeddings);

  EXPECT_EQ(config.num_attention_heads, 24);
  EXPECT_EQ(config.num_key_value_heads, 4);
  EXPECT_EQ(config.head_dim, 256);
  EXPECT_TRUE(config.attn_output_gate);
  EXPECT_FLOAT_EQ(config.rope_theta, 1e7f);
  EXPECT_FLOAT_EQ(config.partial_rotary_factor, 0.25f);

  EXPECT_EQ(config.linear_num_key_heads, 16);
  EXPECT_EQ(config.linear_num_value_heads, 48);
  EXPECT_EQ(config.linear_key_head_dim, 128);
  EXPECT_EQ(config.linear_value_head_dim, 128);
  EXPECT_EQ(config.linear_conv_kernel_dim, 4);

  EXPECT_EQ(config.NumLayersOfType(LayerType::kLinearAttention), 48);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kFullAttention), 16);
  EXPECT_EQ(config.QueryProjectionDim(), 12288);
  EXPECT_EQ(config.KvProjectionDim(), 1024);
  EXPECT_EQ(config.RotaryDim(), 64);
  EXPECT_EQ(config.LinearKeyDim(), 2048);
  EXPECT_EQ(config.LinearValueDim(), 6144);
  EXPECT_EQ(config.LinearConvDim(), 10240);

  const Config preset = Config::Qwen3_5_27B();
  EXPECT_THAT(preset.Validate(), IsOk());
  EXPECT_EQ(preset.vocab_size, config.vocab_size);
  EXPECT_EQ(preset.hidden_size, config.hidden_size);
  EXPECT_EQ(preset.intermediate_size, config.intermediate_size);
  EXPECT_EQ(preset.num_hidden_layers, config.num_hidden_layers);
  EXPECT_EQ(preset.tie_word_embeddings, config.tie_word_embeddings);
  EXPECT_EQ(preset.num_attention_heads, config.num_attention_heads);
  EXPECT_EQ(preset.num_key_value_heads, config.num_key_value_heads);
  EXPECT_EQ(preset.head_dim, config.head_dim);
  EXPECT_EQ(preset.linear_num_key_heads, config.linear_num_key_heads);
  EXPECT_EQ(preset.linear_num_value_heads, config.linear_num_value_heads);
  EXPECT_EQ(preset.layer_types, config.layer_types);
}

TEST(Qwen3_5ConfigTest, DenseFamilyPresetsAreValid) {
  for (const Config& preset :
       {Config::Qwen3_5_0_8B(), Config::Qwen3_5_2B(), Config::Qwen3_5_4B(),
        Config::Qwen3_5_9B(), Config::Qwen3_5_27B()}) {
    EXPECT_THAT(preset.Validate(), IsOk());
  }
  EXPECT_TRUE(Config::Qwen3_5_2B().tie_word_embeddings);
  EXPECT_TRUE(Config::Qwen3_5_4B().tie_word_embeddings);
  EXPECT_FALSE(Config::Qwen3_5_9B().tie_word_embeddings);
  EXPECT_FALSE(Config::Qwen3_5_27B().tie_word_embeddings);
}

}  // namespace
}  // namespace litert::tensor::models::qwen3_5
