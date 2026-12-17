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

#include "tensor/examples/gemma4/gemma4_config.h"

#include <cstddef>
#include <limits>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "tensor/utils/matchers.h"

namespace litert::tensor::examples::gemma4 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(Gemma4ConfigTest, TestE4BConfig) {
  Config config = Config::E4B();
  EXPECT_EQ(config.vocab_size, 262144);
  EXPECT_EQ(config.embed_dim, 2560);
  EXPECT_EQ(config.hidden_dim, 10240);
  EXPECT_EQ(config.head_dim, 256);
  EXPECT_EQ(config.num_heads, 8);
  EXPECT_EQ(config.num_kv_heads, 2);
  EXPECT_EQ(config.num_layers, 42);
  EXPECT_FLOAT_EQ(config.final_logit_softcap, 30.0f);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-6f);
  EXPECT_FALSE(config.attn_logits_soft_cap.has_value());
  EXPECT_EQ(config.sliding_window_size, 512);
  EXPECT_EQ(config.global_key_size, 512);
  EXPECT_TRUE(config.use_post_attn_norm);
  EXPECT_TRUE(config.use_post_ffw_norm);
  EXPECT_EQ(config.per_layer_input_dim, 256);
  EXPECT_FLOAT_EQ(config.local_base_frequency, 10000.0f);
  EXPECT_FLOAT_EQ(config.global_base_frequency, 1000000.0f);
  EXPECT_FLOAT_EQ(config.global_rope_proportion, 0.25f);
  EXPECT_FLOAT_EQ(config.local_rope_proportion, 1.0f);
  EXPECT_FLOAT_EQ(config.frac_shared_layers, 18.0f / 42.0f);
  EXPECT_TRUE(config.share_global);
  EXPECT_TRUE(config.share_local);
  EXPECT_EQ(config.attention_pattern_size, 6);

  for (size_t i = 0; i < config.num_layers; ++i) {
    if ((i + 1) % config.attention_pattern_size) {
      EXPECT_THAT(config.GetLayerType(i), Config::LayerType::kLocalSliding)
          << "Layer " << i;
    } else {
      EXPECT_THAT(config.GetLayerType(i), Config::LayerType::kGlobal)
          << "Layer " << i;
    }
  }
}

TEST(Gemma4ConfigTest, TestE2BConfig) {
  Config config = Config::E2B();
  EXPECT_EQ(config.vocab_size, 262144);
  EXPECT_EQ(config.embed_dim, 1536);
  EXPECT_EQ(config.hidden_dim, 6144);
  EXPECT_EQ(config.head_dim, 256);
  EXPECT_EQ(config.num_heads, 8);
  EXPECT_EQ(config.num_kv_heads, 1);
  EXPECT_EQ(config.num_layers, 35);
  EXPECT_FLOAT_EQ(config.final_logit_softcap, 30.0f);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-6f);
  EXPECT_FALSE(config.attn_logits_soft_cap.has_value());
  EXPECT_EQ(config.sliding_window_size, 512);
  EXPECT_EQ(config.global_key_size, 512);
  EXPECT_TRUE(config.use_post_attn_norm);
  EXPECT_TRUE(config.use_post_ffw_norm);
  EXPECT_EQ(config.per_layer_input_dim, 256);
  EXPECT_FLOAT_EQ(config.local_base_frequency, 10000.0f);
  EXPECT_FLOAT_EQ(config.global_base_frequency, 1000000.0f);
  EXPECT_FLOAT_EQ(config.global_rope_proportion, 0.25f);
  EXPECT_FLOAT_EQ(config.local_rope_proportion, 1.0f);
  EXPECT_FLOAT_EQ(config.frac_shared_layers, 20.0f / 35.0f);
  EXPECT_TRUE(config.share_global);
  EXPECT_TRUE(config.share_local);
  EXPECT_EQ(config.attention_pattern_size, 5);

  for (size_t i = 0; i < config.num_layers; ++i) {
    if ((i + 1) % config.attention_pattern_size) {
      EXPECT_THAT(config.GetLayerType(i), Config::LayerType::kLocalSliding)
          << "Layer " << i;
    } else {
      EXPECT_THAT(config.GetLayerType(i), Config::LayerType::kGlobal)
          << "Layer " << i;
    }
  }
}

TEST(Gemma4ConfigTest, LocalLayersOnlyKeepTheSlidingWindow) {
  const Config config = Config::E2B();
  constexpr size_t kLocalLayer = 0;
  constexpr size_t kGlobalLayer = 4;
  ASSERT_EQ(config.GetLayerType(kLocalLayer), Config::LayerType::kLocalSliding);
  ASSERT_EQ(config.GetLayerType(kGlobalLayer), Config::LayerType::kGlobal);

  EXPECT_EQ(config.KvCacheWindow(kLocalLayer), 511);
  EXPECT_EQ(config.KvCacheWindow(kGlobalLayer), 0);

  EXPECT_EQ(config.KvCacheLen(kLocalLayer, 0), 0);
  EXPECT_EQ(config.KvCacheLen(kLocalLayer, 200), 200);
  EXPECT_EQ(config.KvCacheLen(kLocalLayer, 511), 511);
  EXPECT_EQ(config.KvCacheLen(kLocalLayer, 2000), 511);
  EXPECT_EQ(config.KvCacheLen(kGlobalLayer, 2000), 2000);

  EXPECT_EQ(config.SlidingWindowKvCacheLen(200), 200);
  EXPECT_EQ(config.SlidingWindowKvCacheLen(2000), 511);
}

TEST(Gemma4ConfigTest, NoSlidingWindowKeepsEveryToken) {
  Config config = Config::E2B();
  config.sliding_window_size = 0;

  EXPECT_EQ(config.KvCacheWindow(0), 0);
  EXPECT_EQ(config.KvCacheLen(0, 2000), 2000);
  EXPECT_EQ(config.SlidingWindowKvCacheLen(2000), 2000);
}

TEST(Gemma4ConfigTest, LastLayerIsAlwaysGlobal) {
  Config config = Config::E4B();
  config.num_layers = 3;
  config.attention_pattern_size = 6;

  EXPECT_EQ(config.GetLayerType(0), Config::LayerType::kLocalSliding);
  EXPECT_EQ(config.GetLayerType(1), Config::LayerType::kLocalSliding);
  EXPECT_EQ(config.GetLayerType(2), Config::LayerType::kGlobal);
}

TEST(Gemma4ConfigTest, E2BKvSharedLayersHaveADoubleWideMlp) {
  const Config config = Config::E2B();
  EXPECT_TRUE(config.use_double_wide_mlp);
  EXPECT_EQ(config.NumKvSharedLayers(), 20);
  for (int i = 0; i < config.num_layers; ++i) {
    EXPECT_EQ(config.LayerHiddenDim(i), i < 15 ? 6144 : 12288) << "Layer " << i;
  }
}

TEST(Gemma4ConfigTest, HelpersHandleOutOfRangeValues) {
  Config config = Config::E2B();
  config.frac_shared_layers = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(config.NumKvSharedLayers(), 0);
  config.frac_shared_layers = -0.5f;
  EXPECT_EQ(config.NumKvSharedLayers(), 0);
  config.frac_shared_layers = std::numeric_limits<float>::infinity();
  EXPECT_EQ(config.NumKvSharedLayers(), config.num_layers);
  config.frac_shared_layers = 1e30f;
  EXPECT_EQ(config.NumKvSharedLayers(), config.num_layers);

  // Layers past the last one aren't KV shared layers.
  config.frac_shared_layers = 0.5f;
  EXPECT_EQ(config.LayerHiddenDim(config.num_layers - 1), 12288);
  EXPECT_EQ(config.LayerHiddenDim(config.num_layers), 6144);
  config.frac_shared_layers = 0.0f;
  EXPECT_EQ(config.LayerHiddenDim(config.num_layers), 6144);

  config.num_layers = 0;
  EXPECT_EQ(config.NumKvSharedLayers(), 0);
  EXPECT_EQ(config.LayerHiddenDim(0), 6144);
  EXPECT_EQ(config.GetLayerType(0), Config::LayerType::kLocalSliding);
}

TEST(Gemma4ConfigTest, E4BMlpHasTheSameWidthInEveryLayer) {
  const Config config = Config::E4B();
  EXPECT_FALSE(config.use_double_wide_mlp);
  EXPECT_EQ(config.NumKvSharedLayers(), 18);
  for (int i = 0; i < config.num_layers; ++i) {
    EXPECT_EQ(config.LayerHiddenDim(i), 10240) << "Layer " << i;
  }
}

void ExpectSameConfig(const Config& actual, const Config& expected) {
  EXPECT_EQ(actual.vocab_size, expected.vocab_size);
  EXPECT_EQ(actual.embed_dim, expected.embed_dim);
  EXPECT_EQ(actual.hidden_dim, expected.hidden_dim);
  EXPECT_EQ(actual.head_dim, expected.head_dim);
  EXPECT_EQ(actual.num_heads, expected.num_heads);
  EXPECT_EQ(actual.num_kv_heads, expected.num_kv_heads);
  EXPECT_EQ(actual.num_layers, expected.num_layers);
  EXPECT_FLOAT_EQ(actual.final_logit_softcap, expected.final_logit_softcap);
  EXPECT_FLOAT_EQ(actual.rms_norm_eps, expected.rms_norm_eps);
  EXPECT_EQ(actual.attn_logits_soft_cap, expected.attn_logits_soft_cap);
  EXPECT_EQ(actual.sliding_window_size, expected.sliding_window_size);
  EXPECT_EQ(actual.global_key_size, expected.global_key_size);
  EXPECT_EQ(actual.use_post_attn_norm, expected.use_post_attn_norm);
  EXPECT_EQ(actual.use_post_ffw_norm, expected.use_post_ffw_norm);
  EXPECT_EQ(actual.per_layer_input_dim, expected.per_layer_input_dim);
  EXPECT_FLOAT_EQ(actual.local_base_frequency, expected.local_base_frequency);
  EXPECT_FLOAT_EQ(actual.global_base_frequency,
                  expected.global_base_frequency);
  EXPECT_FLOAT_EQ(actual.global_rope_proportion,
                  expected.global_rope_proportion);
  EXPECT_FLOAT_EQ(actual.local_rope_proportion,
                  expected.local_rope_proportion);
  EXPECT_EQ(actual.NumKvSharedLayers(), expected.NumKvSharedLayers());
  EXPECT_EQ(actual.share_global, expected.share_global);
  EXPECT_EQ(actual.share_local, expected.share_local);
  EXPECT_EQ(actual.attention_pattern_size, expected.attention_pattern_size);
  EXPECT_EQ(actual.use_double_wide_mlp, expected.use_double_wide_mlp);
  EXPECT_EQ(actual.num_global_kv_heads, expected.num_global_kv_heads);
  EXPECT_EQ(actual.attention_k_eq_v, expected.attention_k_eq_v);
  EXPECT_EQ(actual.empty_thought_channel, expected.empty_thought_channel);
  EXPECT_EQ(actual.tie_word_embeddings, expected.tie_word_embeddings);
  if (expected.vocab_size_per_layer_input != 0) {
    EXPECT_EQ(actual.vocab_size_per_layer_input,
              expected.vocab_size_per_layer_input);
  }
}

// Returns `count` comma separated layer types with a full attention layer
// every `pattern` layers.
std::string LayerTypes(int count, int pattern) {
  std::string types;
  for (int i = 0; i < count; ++i) {
    absl::StrAppend(&types, i == 0 ? "" : ", ",
                    (i + 1) % pattern == 0 ? "\"full_attention\""
                                           : "\"sliding_attention\"");
  }
  return types;
}

constexpr char kRopeParameters[] = R"json(
    "rope_parameters": {
      "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
      "full_attention": {"rope_type": "proportional",
                         "partial_rotary_factor": 0.25,
                         "rope_theta": 1000000.0}
    })json";

// The text config of HuggingFace's google/gemma-4-E2B-it, nested in a
// multimodal config.
std::string E2BConfigJson() {
  return absl::StrCat(R"json({
  "model_type": "gemma4",
  "tie_word_embeddings": true,
  "text_config": {
    "model_type": "gemma4_text",
    "vocab_size": 262144,
    "vocab_size_per_layer_input": 262144,
    "hidden_size": 1536,
    "hidden_size_per_layer_input": 256,
    "intermediate_size": 6144,
    "num_hidden_layers": 35,
    "num_kv_shared_layers": 20,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "num_global_key_value_heads": null,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 512,
    "attention_k_eq_v": false,
    "use_double_wide_mlp": true,
    "enable_moe_block": false,
    "use_bidirectional_attention": null,
    "rms_norm_eps": 1e-06,
    "final_logit_softcapping": 30.0,)json",
                      kRopeParameters, R"json(,
    "layer_types": [)json",
                      LayerTypes(35, 5), R"json(]
  }
})json");
}

TEST(Gemma4ConfigTest, ParsesE2BHfConfig) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config config,
                                  Config::FromHfConfigJson(E2BConfigJson()));
  ExpectSameConfig(config, Config::E2B());
}

TEST(Gemma4ConfigTest, ParsesE4BTextConfig) {
  // A text-only config, without "text_config" nesting.
  const std::string json = absl::StrCat(R"json({
    "model_type": "gemma4_text",
    "vocab_size": 262144,
    "hidden_size": 2560,
    "hidden_size_per_layer_input": 256,
    "intermediate_size": 10240,
    "num_hidden_layers": 42,
    "num_kv_shared_layers": 18,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 512,
    "rms_norm_eps": 1e-06,
    "final_logit_softcapping": 30.0,)json",
                                        kRopeParameters, R"json(,
    "layer_types": [)json",
                                        LayerTypes(42, 6), "]}");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config config,
                                  Config::FromHfConfigJson(json));
  ExpectSameConfig(config, Config::E4B());
}

// The text config of HuggingFace's google/gemma-4-31B-it, which has no
// "layer_types" and no per-layer inputs.
std::string Dense31BConfigJson() {
  return absl::StrCat(R"json({
  "model_type": "gemma4",
  "text_config": {
    "vocab_size": 262144,
    "vocab_size_per_layer_input": 262144,
    "hidden_size": 5376,
    "hidden_size_per_layer_input": 0,
    "intermediate_size": 21504,
    "num_hidden_layers": 60,
    "num_kv_shared_layers": 0,
    "num_attention_heads": 32,
    "num_key_value_heads": 16,
    "num_global_key_value_heads": 4,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 1024,
    "attention_k_eq_v": true,
    "use_double_wide_mlp": false,
    "enable_moe_block": false,
    "rms_norm_eps": 1e-06,
    "final_logit_softcapping": 30.0,)json",
                      kRopeParameters, "}}");
}

TEST(Gemma4ConfigTest, ParsesDense31BHfConfig) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Config config, Config::FromHfConfigJson(Dense31BConfigJson()));
  ExpectSameConfig(config, Config::Dense31B());
}

TEST(Gemma4ConfigTest, Dense31BGlobalLayersUseKAsVWithFewerKvHeads) {
  const Config config = Config::Dense31B();
  constexpr size_t kLocalLayer = 0;
  constexpr size_t kGlobalLayer = 5;
  ASSERT_EQ(config.GetLayerType(kGlobalLayer), Config::LayerType::kGlobal);

  EXPECT_FALSE(config.LayerUsesKAsV(kLocalLayer));
  EXPECT_TRUE(config.LayerUsesKAsV(kGlobalLayer));
  EXPECT_EQ(config.LayerNumKvHeads(kLocalLayer), 16);
  EXPECT_EQ(config.LayerNumKvHeads(kGlobalLayer), 4);
  EXPECT_EQ(config.LayerHeadDim(kLocalLayer), 256);
  EXPECT_EQ(config.LayerHeadDim(kGlobalLayer), 512);
  EXPECT_EQ(config.NumKvSharedLayers(), 0);
}

TEST(Gemma4ConfigTest, TopLevelTieWordEmbeddingsWins) {
  // Like the multimodal QAT checkpoints, whose text config says the opposite.
  const std::string base_json = E2BConfigJson();
  std::string json = base_json;
  absl::StrReplaceAll({{R"("model_type": "gemma4_text",)",
                        R"("model_type": "gemma4_text",
                           "tie_word_embeddings": false,)"}},
                      &json);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Config config,
                                  Config::FromHfConfigJson(json));
  EXPECT_TRUE(config.tie_word_embeddings);

  // Top-level false over a text config true.
  json = base_json;
  absl::StrReplaceAll({{R"("tie_word_embeddings": true)",
                        R"("tie_word_embeddings": false)"},
                       {R"("model_type": "gemma4_text",)",
                        R"("model_type": "gemma4_text",
                           "tie_word_embeddings": true,)"}},
                      &json);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(config, Config::FromHfConfigJson(json));
  EXPECT_FALSE(config.tie_word_embeddings);

  // The text config applies without a top-level value.
  json = base_json;
  absl::StrReplaceAll({{R"("tie_word_embeddings": true,)", ""},
                       {R"("model_type": "gemma4_text",)",
                        R"("model_type": "gemma4_text",
                           "tie_word_embeddings": false,)"}},
                      &json);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(config, Config::FromHfConfigJson(json));
  EXPECT_FALSE(config.tie_word_embeddings);
}

TEST(Gemma4ConfigTest, GlobalHeadDimDefaultsTo512) {
  std::string json = Dense31BConfigJson();
  absl::StrReplaceAll({{R"("global_head_dim": 512,)", ""}}, &json);
  ASSERT_THAT(json, ::testing::Not(HasSubstr("global_head_dim")));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config config,
                                  Config::FromHfConfigJson(json));
  EXPECT_EQ(config.global_key_size, 512);
}

// Returns `json` with `from` replaced by `to`, which must be in `json`.
std::string Replace(std::string json, const std::string& from,
                    const std::string& to) {
  EXPECT_THAT(json, HasSubstr(from));
  absl::StrReplaceAll({{from, to}}, &json);
  return json;
}

TEST(Gemma4ConfigTest, ParsesAndUnparsesModelVariantFlags) {
  const struct {
    const char* text;
    ModelVariant expected;
  } kCases[] = {{"e2b", ModelVariant::kE2B}, {"E2B", ModelVariant::kE2B},
                {"e4b", ModelVariant::kE4B}, {"E4B", ModelVariant::kE4B},
                {"31b", ModelVariant::k31B}, {"31B", ModelVariant::k31B}};
  for (const auto& c : kCases) {
    ModelVariant variant = ModelVariant::kE4B;
    std::string error;
    EXPECT_TRUE(AbslParseFlag(c.text, &variant, &error)) << c.text;
    EXPECT_EQ(variant, c.expected) << c.text;
    ModelVariant round_trip = ModelVariant::kE4B;
    EXPECT_TRUE(AbslParseFlag(AbslUnparseFlag(variant), &round_trip, &error));
    EXPECT_EQ(round_trip, c.expected) << c.text;
  }
  ModelVariant variant = ModelVariant::kE4B;
  std::string error;
  EXPECT_FALSE(AbslParseFlag("26b", &variant, &error));
  EXPECT_THAT(error, HasSubstr("e2b, e4b or 31b"));
}

TEST(Gemma4ConfigTest, AbsentOrNullFinalLogitSoftcappingDisablesIt) {
  const std::string absent =
      Replace(Dense31BConfigJson(), R"("final_logit_softcapping": 30.0,)", "");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config config,
                                  Config::FromHfConfigJson(absent));
  EXPECT_EQ(config.final_logit_softcap, 0.0f);

  const std::string null =
      Replace(Dense31BConfigJson(), R"("final_logit_softcapping": 30.0)",
              R"("final_logit_softcapping": null)");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config null_config,
                                  Config::FromHfConfigJson(null));
  EXPECT_EQ(null_config.final_logit_softcap, 0.0f);
}

TEST(Gemma4ConfigTest, NullSlidingWindowDisablesItAndAbsentKeepsTheDefault) {
  const std::string null =
      Replace(Dense31BConfigJson(), R"("sliding_window": 1024)",
              R"("sliding_window": null)");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config null_config,
                                  Config::FromHfConfigJson(null));
  EXPECT_EQ(null_config.sliding_window_size, 0);

  const std::string absent =
      Replace(Dense31BConfigJson(), R"("sliding_window": 1024,)", "");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config config,
                                  Config::FromHfConfigJson(absent));
  EXPECT_EQ(config.sliding_window_size, 512);
}

TEST(Gemma4ConfigTest, AbsentRopeParametersUseTheHfDefaults) {
  const std::string json =
      Replace(Dense31BConfigJson(), absl::StrCat(",", kRopeParameters), "");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config config,
                                  Config::FromHfConfigJson(json));
  EXPECT_FLOAT_EQ(config.local_base_frequency, 10000.0f);
  EXPECT_FLOAT_EQ(config.global_base_frequency, 1000000.0f);
  EXPECT_FLOAT_EQ(config.local_rope_proportion, 1.0f);
  EXPECT_FLOAT_EQ(config.global_rope_proportion, 0.25f);
}

TEST(Gemma4ConfigTest, DefaultRopeIgnoresPartialRotaryFactor) {
  const std::string json = Replace(
      Dense31BConfigJson(), R"("rope_type": "default", "rope_theta": 10000.0)",
      R"("rope_type": "default", "partial_rotary_factor": 0.5,
         "rope_theta": 10000.0)");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Config config,
                                  Config::FromHfConfigJson(json));
  EXPECT_FLOAT_EQ(config.local_rope_proportion, 1.0f);
  EXPECT_FLOAT_EQ(config.global_rope_proportion, 0.25f);
}

TEST(Gemma4ConfigTest, RejectsScaledProportionalRope) {
  const std::string json =
      Replace(Dense31BConfigJson(), R"("partial_rotary_factor": 0.25,)",
              R"("partial_rotary_factor": 0.25, "factor": 8.0,)");
  EXPECT_THAT(Config::FromHfConfigJson(json),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("factor")));
}

TEST(Gemma4ConfigTest, RejectsNumbersThatDontFitTheirField) {
  for (const char* heads : {"3000000000", "-3000000000", "32.5", "1e400"}) {
    const std::string json =
        Replace(Dense31BConfigJson(), R"("num_attention_heads": 32)",
                absl::StrCat(R"("num_attention_heads": )", heads));
    EXPECT_THAT(Config::FromHfConfigJson(json),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("num_attention_heads")))
        << heads;
  }
  for (const char* eps : {"1e40", "-1e400"}) {
    const std::string json =
        Replace(Dense31BConfigJson(), R"("rms_norm_eps": 1e-06)",
                absl::StrCat(R"("rms_norm_eps": )", eps));
    EXPECT_THAT(
        Config::FromHfConfigJson(json),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rms_norm_eps")))
        << eps;
  }
}

TEST(Gemma4ConfigTest, RejectsOutOfDomainHyperparameters) {
  const struct {
    const char* from;
    const char* to;
  } kCases[] = {
      {R"("hidden_size_per_layer_input": 0)",
       R"("hidden_size_per_layer_input": -1)"},
      {R"("vocab_size_per_layer_input": 262144)",
       R"("vocab_size_per_layer_input": -1)"},
      {R"("num_global_key_value_heads": 4)",
       R"("num_global_key_value_heads": -4)"},
      {R"("sliding_window": 1024)", R"("sliding_window": -2)"},
      {R"("sliding_window": 1024)", R"("sliding_window": 1)"},
      {R"("rms_norm_eps": 1e-06)", R"("rms_norm_eps": 0)"},
      {R"("rope_theta": 10000.0)", R"("rope_theta": -1.0)"},
      {R"("final_logit_softcapping": 30.0)",
       R"("final_logit_softcapping": -1.0)"},
      {R"("final_logit_softcapping": 30.0)",
       R"("final_logit_softcapping": 30.0, "attn_logit_softcapping": 0)"},
      {R"("partial_rotary_factor": 0.25)", R"("partial_rotary_factor": 0)"},
      {R"("partial_rotary_factor": 0.25)", R"("partial_rotary_factor": 1.5)"},
      {R"("num_kv_shared_layers": 0)", R"("num_kv_shared_layers": 60)"},
  };
  for (const auto& c : kCases) {
    EXPECT_THAT(
        Config::FromHfConfigJson(Replace(Dense31BConfigJson(), c.from, c.to)),
        StatusIs(absl::StatusCode::kInvalidArgument))
        << c.to;
  }
}

TEST(Gemma4ConfigTest, RejectsDimensionsWhoseProductsOverflowInt) {
  const struct {
    std::string json;
    const char* product;
  } kCases[] = {
      {Replace(Dense31BConfigJson(), R"("head_dim": 256)",
               R"("head_dim": 100000000)"),
       "num_attention_heads * head_dim"},
      {Replace(Dense31BConfigJson(), R"("num_attention_heads": 32)",
               R"("num_attention_heads": 134217728)"),
       "num_attention_heads * head_dim"},
      {Replace(Dense31BConfigJson(), R"("global_head_dim": 512)",
               R"("global_head_dim": 100000000)"),
       "num_attention_heads * global_head_dim"},
      {Replace(E2BConfigJson(), R"("hidden_size_per_layer_input": 256)",
               R"("hidden_size_per_layer_input": 100000000)"),
       "num_hidden_layers * hidden_size_per_layer_input"},
      {Replace(E2BConfigJson(), R"("intermediate_size": 6144)",
               R"("intermediate_size": 1100000000)"),
       "2 * intermediate_size"},
  };
  for (const auto& c : kCases) {
    EXPECT_THAT(
        Config::FromHfConfigJson(c.json),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(c.product)))
        << c.product;
  }
  // The double wide MLP still fits.
  EXPECT_THAT(Config::FromHfConfigJson(
                  Replace(E2BConfigJson(), R"("intermediate_size": 6144)",
                          R"("intermediate_size": 1000000000)")),
              IsOk());
}

// Returns `Dense31BConfigJson` with an extra member that nests arrays `depth`
// levels deep in total.
std::string NestedDense31BConfigJson(const int depth) {
  return Replace(Dense31BConfigJson(), R"("model_type": "gemma4",)",
                 absl::StrCat(R"("extra": )", std::string(depth - 1, '['),
                              std::string(depth - 1, ']'),
                              R"(, "model_type": "gemma4",)"));
}

TEST(Gemma4ConfigTest, RejectsDeeplyNestedHfConfigs) {
  EXPECT_THAT(Config::FromHfConfigJson(NestedDense31BConfigJson(64)), IsOk());
  EXPECT_THAT(Config::FromHfConfigJson(NestedDense31BConfigJson(65)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("deeper than 64 levels")));
  EXPECT_THAT(Config::FromHfConfigJson(
                  absl::StrCat("{\"extra\": ", std::string(1'000'000, '['))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("deeper than 64 levels")));
  // Brackets in strings don't count, even after escaped quotes.
  EXPECT_THAT(Config::FromHfConfigJson(Replace(
                  Dense31BConfigJson(), R"("model_type": "gemma4",)",
                  absl::StrCat(R"("name": "\")", std::string(100, '['),
                               R"(\\",)", R"( "model_type": "gemma4",)"))),
              IsOk());
}

TEST(Gemma4ConfigTest, FromHfConfigFileRejectsHugeFiles) {
  // A device that never ends.
  EXPECT_THAT(Config::FromHfConfigFile("/dev/zero"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("is larger than 16777216 bytes")));
}

TEST(Gemma4ConfigTest, RejectsUnsupportedLayerTypesAfterTheFirstGlobalLayer) {
  // Layer 34 is the last one, which is always global.
  for (const int layer : {9, 34}) {
    std::string json = E2BConfigJson();
    const size_t begin = json.find("\"layer_types\"");
    ASSERT_NE(begin, std::string::npos);
    size_t pos = json.find('"', json.find('[', begin));
    for (int i = 0; i < layer; ++i) {
      pos = json.find('"', json.find('"', pos + 1) + 1);
    }
    const size_t end = json.find('"', pos + 1);
    json.replace(pos, end - pos + 1, "\"chunked_attention\"");
    EXPECT_THAT(Config::FromHfConfigJson(json),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr("chunked_attention")))
        << "Layer " << layer;
  }
}

TEST(Gemma4ConfigTest, PerLayerInputTokenFallsBackToTokenZero) {
  Config config = Config::E2B();
  config.vocab_size_per_layer_input = 100;
  EXPECT_EQ(config.PerLayerInputToken(99), 99);
  EXPECT_EQ(config.PerLayerInputToken(100), 0);
  config.vocab_size_per_layer_input = 0;
  EXPECT_EQ(config.PerLayerInputToken(100), 100);
}

TEST(Gemma4ConfigTest, RejectsUnsupportedHfConfigs) {
  EXPECT_THAT(Config::FromHfConfigJson("{"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(Config::FromHfConfigJson("[]"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  std::string missing = Dense31BConfigJson();
  absl::StrReplaceAll({{R"("hidden_size": 5376,)", ""}}, &missing);
  EXPECT_THAT(Config::FromHfConfigJson(missing),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("\"hidden_size\" is missing")));

  std::string moe = Dense31BConfigJson();
  absl::StrReplaceAll(
      {{R"("enable_moe_block": false)", R"("enable_moe_block": true)"}}, &moe);
  EXPECT_THAT(Config::FromHfConfigJson(moe),
              StatusIs(absl::StatusCode::kUnimplemented));

  std::string irregular = E2BConfigJson();
  absl::StrReplaceAll({{R"("full_attention", "sliding_attention")",
                        R"("sliding_attention", "full_attention")"}},
                      &irregular);
  EXPECT_THAT(Config::FromHfConfigJson(irregular),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("layer_types")));

  std::string bad_type = Dense31BConfigJson();
  absl::StrReplaceAll({{R"("num_attention_heads": 32)",
                        R"("num_attention_heads": "32")"}},
                      &bad_type);
  EXPECT_THAT(Config::FromHfConfigJson(bad_type),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unexpected type")));
}

TEST(Gemma4ConfigTest, FromHfConfigFileFailsWithoutFile) {
  EXPECT_THAT(Config::FromHfConfigFile("/nonexistent/config.json"),
              StatusIs(absl::StatusCode::kNotFound));
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4
