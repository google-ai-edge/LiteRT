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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::tensor::examples::gemma4 {
namespace {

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

}  // namespace
}  // namespace litert::tensor::examples::gemma4
