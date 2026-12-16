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

#include "tensor/examples/gemma4/gemma4_weights.h"

#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/gemma4/gemma4_config.h"
#include "tensor/examples/utils/safetensor_loader.h"
#include "tensor/examples/utils/safetensor_test_util.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"

namespace litert::tensor::examples::gemma4 {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatEq;
using ::testing::Pair;
using ::testing::SizeIs;

constexpr char kProjectionName[] = "model.per_layer_model_projection.weight";

// Number of checkpoint tensors that are mapped once for the whole model.
constexpr int kNumGlobalWeights = 6;
// Number of checkpoint tensors that are mapped for each layer.
constexpr int kNumWeightsPerLayer = 17;

// Small config of the checkpoint loading test.
Config SmallConfig() {
  Config config = Config::E2B();
  config.num_layers = 3;
  config.per_layer_input_dim = 2;
  config.embed_dim = 3;
  return config;
}

// Returns `count` consecutive floats starting at `start`.
std::vector<float> Iota(int count, float start = 0) {
  std::vector<float> values(count);
  std::iota(values.begin(), values.end(), start);
  return values;
}

TEST(GetGemma4WeightMappingTest, MapsGlobalWeightsWithoutLayers) {
  absl::flat_hash_map<std::string, std::string> mapping =
      GetGemma4WeightMapping(/*n_layers=*/0);

  EXPECT_THAT(mapping, SizeIs(kNumGlobalWeights));
  EXPECT_THAT(mapping, Contains(Pair("model.language_model.embed_tokens.weight",
                                     "model.embed_tokens.weight")));
  EXPECT_THAT(mapping, Contains(Pair("lm_head.weight", "lm_head.weight")));
  EXPECT_THAT(mapping, Contains(Pair("model.language_model.norm.weight",
                                     "model.norm.weight")));
  EXPECT_THAT(mapping, Contains(Pair(
                           "model.language_model.embed_tokens_per_layer.weight",
                           "model.embed_tokens_per_layer.weight")));
  EXPECT_THAT(
      mapping,
      Contains(Pair("model.language_model.per_layer_model_projection.weight",
                    kProjectionName)));
  EXPECT_THAT(
      mapping,
      Contains(Pair("model.language_model.per_layer_projection_norm.weight",
                    "model.per_layer_projection_norm.weight")));
}

TEST(GetGemma4WeightMappingTest, MapsEveryLayerWeight) {
  constexpr int kNumLayers = 2;
  absl::flat_hash_map<std::string, std::string> mapping =
      GetGemma4WeightMapping(kNumLayers);

  EXPECT_THAT(mapping,
              SizeIs(kNumGlobalWeights + kNumLayers * kNumWeightsPerLayer));
  for (int layer = 0; layer < kNumLayers; ++layer) {
    SCOPED_TRACE(absl::StrCat("layer ", layer));
    for (const char* suffix : {
             ".self_attn.q_proj.weight",
             ".self_attn.k_proj.weight",
             ".self_attn.v_proj.weight",
             ".self_attn.o_proj.weight",
             ".self_attn.q_norm.weight",
             ".self_attn.k_norm.weight",
             ".mlp.gate_proj.weight",
             ".mlp.up_proj.weight",
             ".mlp.down_proj.weight",
             ".input_layernorm.weight",
             ".post_attention_layernorm.weight",
             ".pre_feedforward_layernorm.weight",
             ".post_feedforward_layernorm.weight",
             ".per_layer_input_gate.weight",
             ".per_layer_projection.weight",
             ".post_per_layer_input_norm.weight",
             ".layer_scalar",
         }) {
      EXPECT_THAT(mapping,
                  Contains(Pair(absl::StrCat("model.language_model.layers.",
                                             layer, suffix),
                                absl::StrCat("model.layers.", layer, suffix))));
    }
  }
  // Layers past `n_layers` aren't mapped.
  EXPECT_FALSE(mapping.contains(absl::StrCat(
      "model.language_model.layers.", kNumLayers, ".self_attn.q_proj.weight")));
}

TEST(Gemma4WeightHooksTest, LmHeadFallsBackToTiedEmbeddings) {
  TensorHandle embeddings({.name = "model.embed_tokens.weight",
                           .type = Type::kFP32,
                           .shape = {2, 2},
                           .buffer = std::vector<float>({1, 2, 3, 4})});
  LazyTensorMapping mapping =
      LazyTensorMapping({{"model.embed_tokens.weight", embeddings}})
          .Register<Gemma4WeightHooks>();

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lm_head,
                                  mapping.Get("lm_head.weight"));
  EXPECT_EQ(lm_head.GetBufferPtr(), embeddings.GetBufferPtr());
  EXPECT_THAT(lm_head.GetShape(), ElementsAre(2, 2));
}

TEST(Gemma4WeightHooksTest, LmHeadFailsWithoutEmbeddings) {
  LazyTensorMapping mapping;
  mapping.Register<Gemma4WeightHooks>();

  EXPECT_THAT(mapping.Get("lm_head.weight"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(Gemma4WeightHooksTest, FailsForUnknownWeights) {
  LazyTensorMapping mapping;
  mapping.Register<Gemma4WeightHooks>();

  EXPECT_THAT(mapping.Get("model.unknown.weight"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(FallbackBF16ToFp32HooksTest, ConvertsBF16Weights) {
  TensorHandle weight({.name = "weight",
                       .type = Type::kBF16,
                       .shape = {3},
                       .buffer = std::vector<bf16_t>({1.0f, -2.5f, 0.125f})});

  FallbackBF16ToFp32Hooks hooks;
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  EXPECT_EQ(weight.GetType(), Type::kFP32);
  EXPECT_THAT(weight.GetShape(), ElementsAre(3));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & buffer, weight.GetBuffer());
  EXPECT_THAT(buffer.Lock().As<const float>(),
              ElementsAre(FloatEq(1.0f), FloatEq(-2.5f), FloatEq(0.125f)));
}

TEST(FallbackBF16ToFp32HooksTest, KeepsHostOnlyWeightsInBF16) {
  TensorHandle host_only({.name = "host_only",
                          .type = Type::kBF16,
                          .shape = {2},
                          .buffer = std::vector<bf16_t>({1.0f, -2.5f})});
  const std::shared_ptr<Buffer> original_buffer = host_only.GetBufferPtr();
  TensorHandle other({.name = "other",
                      .type = Type::kBF16,
                      .shape = {2},
                      .buffer = std::vector<bf16_t>({1.0f, -2.5f})});

  FallbackBF16ToFp32Hooks hooks({"host_only"});
  ASSERT_THAT(hooks.OnLoaded("host_only", host_only), IsOk());
  ASSERT_THAT(hooks.OnLoaded("other", other), IsOk());

  EXPECT_EQ(host_only.GetType(), Type::kBF16);
  EXPECT_EQ(host_only.GetBufferPtr(), original_buffer);
  EXPECT_EQ(other.GetType(), Type::kFP32);
}

TEST(FallbackBF16ToFp32HooksTest, LeavesOtherTypesUnchanged) {
  TensorHandle weight({.name = "weight",
                       .type = Type::kFP32,
                       .shape = {2},
                       .buffer = std::vector<float>({1, 2})});
  const std::shared_ptr<Buffer> original_buffer = weight.GetBufferPtr();

  FallbackBF16ToFp32Hooks hooks;
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  EXPECT_EQ(weight.GetType(), Type::kFP32);
  EXPECT_EQ(weight.GetBufferPtr(), original_buffer);
}

// Loads a HuggingFace-style checkpoint through the Gemma 4 mapping and hooks.
TEST(Gemma4WeightsTest, LoadsCheckpointWithMappingAndHooks) {
  const Config config = SmallConfig();
  const int projection_elements =
      config.num_layers * config.per_layer_input_dim * config.embed_dim;
  SafetensorFileGuard file = CreateTempSafetensor(
      {
          {.name = "model.language_model.embed_tokens.weight",
           .type = Type::kBF16,
           .shape = {2, 2},
           .buffer = std::vector<bf16_t>({1, 2, 3, 4})},
          {.name = "model.language_model.per_layer_model_projection.weight",
           .type = Type::kFP32,
           .shape = {config.num_layers * config.per_layer_input_dim,
                     config.embed_dim},
           .buffer = Iota(projection_elements)},
      },
      /*quant_config_json=*/"");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                  SafetensorLoader::Load(file.GetPath()));
  LazyTensorMapping mapping =
      LazyTensorMapping(GetGemma4WeightMapping(config.num_layers),
                        std::move(loader))
          .Register<Gemma4WeightHooks>()
          .Register<FallbackBF16ToFp32Hooks>();

  // The checkpoint doesn't hold the LM head, which is tied to the BF16
  // embeddings and converted to FP32.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lm_head,
                                  mapping.Get("lm_head.weight"));
  EXPECT_EQ(lm_head.GetType(), Type::kFP32);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & lm_head_buffer, lm_head.GetBuffer());
  EXPECT_THAT(lm_head_buffer.Lock().As<const float>(),
              ElementsAre(FloatEq(1), FloatEq(2), FloatEq(3), FloatEq(4)));

  // The per-layer model projection of all the layers is a single weight.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle projection,
                                  mapping.Get(kProjectionName));
  EXPECT_THAT(projection.GetShape(),
              ElementsAre(config.num_layers * config.per_layer_input_dim,
                          config.embed_dim));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & projection_buffer,
                                  projection.GetBuffer());
  EXPECT_THAT(projection_buffer.Lock().As<const float>(),
              ElementsAreArray(Iota(projection_elements)));
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4
