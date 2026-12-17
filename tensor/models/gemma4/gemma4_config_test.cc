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

#include "tensor/models/gemma4/gemma4_config.h"

#include <limits>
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

namespace litert::tensor::models::gemma4 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

std::string ReadTestConfig(absl::string_view filename) {
  absl::StatusOr<std::string> contents =
      common::testing::ReadFileContents(common::testing::TestSrcPath(
          common::testing::JoinPath("gemma4/testdata", filename)));
  ABSL_CHECK_OK(contents.status());
  return *contents;
}

TEST(Gemma4ConfigTest, ParsesE2BConfigAndResolvesKvSharingAndDoubleWideMlp) {
  ASSERT_OK_AND_ASSIGN(
      Config config,
      Config::FromHfConfigJson(ReadTestConfig("gemma4_e2b_config.json")));
  const Config expected = Config::Gemma4_E2B();

  EXPECT_EQ(config.vocab_size, 262144);
  EXPECT_EQ(config.hidden_size, 1536);
  EXPECT_EQ(config.intermediate_size, 6144);
  EXPECT_EQ(config.num_hidden_layers, 35);
  EXPECT_EQ(config.num_kv_shared_layers, 20);
  EXPECT_EQ(config.FirstKvSharedLayerIdx(), 15);
  EXPECT_EQ(config.num_attention_heads, 8);
  EXPECT_EQ(config.num_key_value_heads, 1);
  EXPECT_EQ(config.head_dim, 256);
  EXPECT_EQ(config.global_head_dim, 512);
  EXPECT_EQ(config.sliding_window, 512);
  EXPECT_TRUE(config.HasPle());
  EXPECT_EQ(config.hidden_size_per_layer_input, 256);
  EXPECT_TRUE(config.use_double_wide_mlp);
  EXPECT_FALSE(config.IsMoe());
  EXPECT_FLOAT_EQ(config.final_logit_softcapping, 30.0f);
  EXPECT_FLOAT_EQ(config.local_rope_theta, 10000.0f);
  EXPECT_FLOAT_EQ(config.global_rope_theta, 1000000.0f);
  EXPECT_FLOAT_EQ(config.global_partial_rotary_factor, 0.25f);
  EXPECT_EQ(config.layer_types, expected.layer_types);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kFullAttention), 7);
  EXPECT_EQ(config.NumLayersOfType(LayerType::kLocalAttention), 28);

  // Layers 0..14 own KV caches (width 6144); layers 15..34 share layer 13
  // (sliding) or layer 14 (full) and double their MLP width to 12288.
  EXPECT_FALSE(config.IsKvSharedLayer(14));
  EXPECT_EQ(config.SharedKvSourceLayer(14), -1);
  EXPECT_EQ(config.LayerIntermediateSize(14), 6144);
  EXPECT_TRUE(config.IsKvSharedLayer(15));
  EXPECT_EQ(config.SharedKvSourceLayer(15), 13);
  EXPECT_EQ(config.SharedKvSourceLayer(19), 14);
  EXPECT_EQ(config.LayerIntermediateSize(15), 12288);
  EXPECT_THAT(config.Validate(), IsOk());
  EXPECT_THAT(expected.Validate(), IsOk());
}

TEST(Gemma4ConfigTest, ParsesE4B26BA4BAnd31BConfigs) {
  ASSERT_OK_AND_ASSIGN(
      Config e4b,
      Config::FromHfConfigJson(ReadTestConfig("gemma4_e4b_config.json")));
  const Config expected_e4b = Config::Gemma4_E4B();
  EXPECT_EQ(e4b.hidden_size, 2560);
  EXPECT_EQ(e4b.num_hidden_layers, 42);
  EXPECT_EQ(e4b.num_kv_shared_layers, 18);
  EXPECT_EQ(e4b.FirstKvSharedLayerIdx(), 24);
  EXPECT_EQ(e4b.SharedKvSourceLayer(24), 22);
  EXPECT_EQ(e4b.SharedKvSourceLayer(29), 23);
  EXPECT_EQ(e4b.layer_types, expected_e4b.layer_types);
  EXPECT_THAT(e4b.Validate(), IsOk());

  ASSERT_OK_AND_ASSIGN(
      Config moe26b,
      Config::FromHfConfigJson(ReadTestConfig("gemma4_26b_a4b_config.json")));
  const Config expected_26b = Config::Gemma4_26B_A4B();
  EXPECT_EQ(moe26b.hidden_size, 2816);
  EXPECT_EQ(moe26b.intermediate_size, 2112);
  EXPECT_EQ(moe26b.num_hidden_layers, 30);
  EXPECT_FALSE(moe26b.HasPle());
  EXPECT_TRUE(moe26b.IsMoe());
  EXPECT_EQ(moe26b.num_experts, 128);
  EXPECT_EQ(moe26b.top_k_experts, 8);
  EXPECT_EQ(moe26b.moe_intermediate_size, 704);
  EXPECT_EQ(moe26b.LayerNumKvHeads(0), 8);
  EXPECT_EQ(moe26b.LayerNumKvHeads(5), 2);
  EXPECT_TRUE(moe26b.LayerUseKAsV(5));
  EXPECT_FALSE(moe26b.LayerUseKAsV(0));
  EXPECT_EQ(moe26b.layer_types, expected_26b.layer_types);
  EXPECT_THAT(moe26b.Validate(), IsOk());

  ASSERT_OK_AND_ASSIGN(
      Config dense31b,
      Config::FromHfConfigJson(ReadTestConfig("gemma4_31b_config.json")));
  const Config expected_31b = Config::Gemma4_31B();
  EXPECT_EQ(dense31b.hidden_size, 5376);
  EXPECT_EQ(dense31b.intermediate_size, 21504);
  EXPECT_EQ(dense31b.num_hidden_layers, 60);
  EXPECT_EQ(dense31b.LayerNumKvHeads(0), 16);
  EXPECT_EQ(dense31b.LayerNumKvHeads(5), 4);
  EXPECT_TRUE(dense31b.LayerUseKAsV(5));
  EXPECT_EQ(dense31b.layer_types, expected_31b.layer_types);
  EXPECT_THAT(dense31b.Validate(), IsOk());
}

TEST(Gemma4ConfigTest, RejectsInvalidConfigs) {
  EXPECT_THAT(Config::FromHfConfigJson("not json").status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(Config::FromHfConfigJson(R"({"model_type": "llama"})").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported model_type")));

  Config bad = Config::Gemma4_E2B();
  bad.attention_bias = true;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kUnimplemented));

  bad = Config::Gemma4_E2B();
  bad.num_kv_shared_layers = 35;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));

  bad = Config::Gemma4_26B_A4B();
  bad.top_k_experts = 0;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Gemma4ConfigTest, RejectsInvalidActivationClamps) {
  Config cfg = Config::Gemma4_E2B();
  cfg.layer_activation_clamps.resize(cfg.num_hidden_layers);
  cfg.per_layer_model_projection_input_clamp =
      StaticClampRange{.min = -4.0f, .max = 4.0f};
  EXPECT_THAT(cfg.Validate(), IsOk());

  Config bad = cfg;
  bad.per_layer_model_projection_input_clamp =
      StaticClampRange{.min = 1.0f, .max = -1.0f};
  EXPECT_THAT(bad.Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("per_layer_model_projection")));

  bad = cfg;
  bad.layer_activation_clamps[3].o_input = StaticClampRange{
      .min = std::numeric_limits<float>::quiet_NaN(), .max = 1.0f};
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument,
                                       HasSubstr("layer_3.o_input")));

  bad = cfg;
  bad.layer_activation_clamps.pop_back();
  EXPECT_THAT(bad.Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must match num_hidden_layers")));
}

}  // namespace
}  // namespace litert::tensor::models::gemma4
