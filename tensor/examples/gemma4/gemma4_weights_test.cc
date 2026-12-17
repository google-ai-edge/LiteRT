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

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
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
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatEq;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

constexpr char kProjectionName[] = "model.per_layer_model_projection.weight";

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

TEST(GetGemma4ModelNameTest, MapsTheTextModelOfEveryLayout) {
  // Multimodal checkpoints.
  EXPECT_EQ(
      GetGemma4ModelName("model.language_model.layers.3.mlp.up_proj.weight"),
      "model.layers.3.mlp.up_proj.weight");
  EXPECT_EQ(GetGemma4ModelName("language_model.model.norm.weight"),
            "model.norm.weight");
  EXPECT_EQ(GetGemma4ModelName("language_model.lm_head.weight"),
            "lm_head.weight");
  // Text-only checkpoints.
  EXPECT_EQ(GetGemma4ModelName("model.embed_tokens.weight"),
            "model.embed_tokens.weight");
  EXPECT_EQ(GetGemma4ModelName("model.layers.0.layer_scalar"),
            "model.layers.0.layer_scalar");
  EXPECT_EQ(GetGemma4ModelName("lm_head.weight"), "lm_head.weight");
  EXPECT_EQ(GetGemma4ModelName(
                "model.language_model.per_layer_model_projection.weight"),
            kProjectionName);
}

TEST(GetGemma4ModelNameTest, MapsPackedWeightsToTheirLogicalName) {
  EXPECT_EQ(GetGemma4ModelName(
                "model.language_model.layers.1.self_attn.q_proj.weight_packed"),
            "model.layers.1.self_attn.q_proj.weight");
  for (const char* name :
       {"model.language_model.layers.1.self_attn.q_proj.weight_scale",
        "model.language_model.layers.1.self_attn.q_proj.weight_zero_point",
        "model.language_model.layers.1.self_attn.q_proj.weight_shape"}) {
    EXPECT_EQ(GetGemma4ModelName(name), std::nullopt) << name;
  }
}

TEST(GetGemma4ModelNameTest, IgnoresTheOtherModalities) {
  for (const char* name :
       {"model.vision_tower.encoder.layers.0.mlp.fc1.weight",
        "model.audio_tower.layers.0.norm_out.weight",
        "model.embed_vision.embedding_projection.weight",
        "model.language_model.unknown.weight", "lm_head.bias"}) {
    EXPECT_EQ(GetGemma4ModelName(name), std::nullopt) << name;
  }
}

TEST(GetGemma4WeightMappingTest, MapsCheckpointNamesToGraphNames) {
  const std::vector<std::string> names = {
      "model.language_model.embed_tokens.weight",
      "model.language_model.layers.0.mlp.gate_proj.weight_packed",
      "model.language_model.layers.0.mlp.gate_proj.weight_scale",
      "model.vision_tower.encoder.layers.0.mlp.fc1.weight",
  };
  EXPECT_THAT(
      GetGemma4WeightMapping(names),
      UnorderedElementsAre(
          Pair("model.language_model.embed_tokens.weight",
               "model.embed_tokens.weight"),
          // Packed weights are loaded through their logical name.
          Pair("model.language_model.layers.0.mlp.gate_proj.weight",
               "model.layers.0.mlp.gate_proj.weight")));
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

TEST(Gemma4WeightHooksTest, UntiedLmHeadDoesntFallBackToEmbeddings) {
  TensorHandle embeddings({.name = "model.embed_tokens.weight",
                           .type = Type::kFP32,
                           .shape = {2, 2},
                           .buffer = std::vector<float>({1, 2, 3, 4})});
  LazyTensorMapping mapping =
      LazyTensorMapping({{"model.embed_tokens.weight", embeddings}})
          .Register<Gemma4WeightHooks>(/*tie_word_embeddings=*/false);

  EXPECT_THAT(mapping.Get("lm_head.weight"),
              StatusIs(absl::StatusCode::kNotFound));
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

TEST(SanitizeQuantizedScalesHooksTest, ClampsPerChannelScales) {
  TensorHandle weight(
      {.name = "weight",
       .type = Type::kI8,
       .shape = {5, 1},
       .buffer = std::vector<int8_t>(5),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{0.0f, 0.5f, -1.0f,
                              std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()},
           std::vector<int64_t>{0, 0, 0, 0, 0})});

  SanitizeQuantizedScalesHooks hooks;
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& quantization,
      weight.GetQuantization()->As<PerChannelAffineQuantization>());
  const float min = std::numeric_limits<float>::min();
  EXPECT_THAT(quantization.scales,
              ElementsAre(FloatEq(min), FloatEq(0.5f), FloatEq(min),
                          FloatEq(min), FloatEq(min)));
}

TEST(SanitizeQuantizedScalesHooksTest, ClampsBlockwiseScalesToFp16) {
  TensorHandle weight(
      {.name = "weight",
       .type = Type::kI8,
       .shape = {4, 2},
       .buffer = std::vector<int8_t>(8),
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.0f, 0.25f, 1e6f,
                              std::numeric_limits<float>::infinity()},
           std::vector<int64_t>{0, 0, 0, 0},
           /*block_size=*/2)});

  SanitizeQuantizedScalesHooks hooks;
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& quantization,
      weight.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_THAT(quantization.scales,
              ElementsAre(FloatEq(6.103515625e-5f), FloatEq(0.25f),
                          FloatEq(65504.0f), FloatEq(6.103515625e-5f)));
}

// Returns a blockwise quantized weight whose scales are 0, small, negative,
// large and non-finite.
TensorHandle UnclampedBlockwiseWeight() {
  return TensorHandle(
      {.name = "weight",
       .type = Type::kI8,
       .shape = {7, 2},
       .buffer = std::vector<int8_t>(14),
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.0f, 1e-6f, -0.5f, 1e6f,
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()},
           std::vector<int64_t>(7, 0),
           /*block_size=*/2)});
}

void ExpectOnlyNonFiniteScalesReplaced(const TensorHandle& weight) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& quantization,
      weight.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_THAT(quantization.scales,
              ElementsAre(FloatEq(0.0f), FloatEq(1e-6f), FloatEq(-0.5f),
                          FloatEq(1e6f), FloatEq(0.0f), FloatEq(0.0f),
                          FloatEq(0.0f)));
}

TEST(SanitizeQuantizedScalesHooksTest,
     OnlyReplacesNonFiniteBlockwiseScalesWithoutFp16Clamping) {
  TensorHandle weight = UnclampedBlockwiseWeight();

  SanitizeQuantizedScalesHooks hooks(/*clamp_blockwise_to_fp16=*/false);
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  ExpectOnlyNonFiniteScalesReplaced(weight);
}

TEST(SanitizeQuantizedScalesHooksTest,
     OnlyReplacesNonFiniteBlockwiseScalesOfHostOnlyWeights) {
  TensorHandle weight = UnclampedBlockwiseWeight();

  SanitizeQuantizedScalesHooks hooks(/*clamp_blockwise_to_fp16=*/true,
                                     /*host_only_weights=*/{"host_only"});
  ASSERT_THAT(hooks.OnLoaded("host_only", weight), IsOk());

  ExpectOnlyNonFiniteScalesReplaced(weight);
}

TEST(SanitizeQuantizedScalesHooksTest, LeavesSharedQuantizationUnchanged) {
  // Like a tied LM head cloned from the host-only embedding table.
  TensorHandle embeddings = UnclampedBlockwiseWeight();
  TensorHandle lm_head = embeddings.ShallowClone();
  const std::shared_ptr<const Quantization> shared =
      std::as_const(embeddings).GetQuantization();

  SanitizeQuantizedScalesHooks hooks;
  ASSERT_THAT(hooks.OnLoaded("lm_head.weight", lm_head), IsOk());

  EXPECT_EQ(std::as_const(embeddings).GetQuantization(), shared);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& embeddings_quantization,
      shared->As<const BlockwiseQuantization>());
  EXPECT_FLOAT_EQ(embeddings_quantization.scales[1], 1e-6f);
  EXPECT_TRUE(std::isinf(embeddings_quantization.scales[4]));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& lm_head_quantization,
      std::as_const(lm_head).GetQuantization()
          ->As<const BlockwiseQuantization>());
  EXPECT_FLOAT_EQ(lm_head_quantization.scales[1], 6.103515625e-5f);
  EXPECT_FLOAT_EQ(lm_head_quantization.scales[4], 6.103515625e-5f);
}

TEST(SanitizeQuantizedScalesHooksTest, KeepsTheQuantizationOfValidScales) {
  TensorHandle weight(
      {.name = "weight",
       .type = Type::kI8,
       .shape = {2, 2},
       .buffer = std::vector<int8_t>(4),
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.5f, 0.25f}, std::vector<int64_t>{0, 0},
           /*block_size=*/2)});
  const std::shared_ptr<const Quantization> original =
      std::as_const(weight).GetQuantization();

  SanitizeQuantizedScalesHooks hooks;
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  EXPECT_EQ(std::as_const(weight).GetQuantization(), original);
}

// Returns a 2x2 weight whose blockwise scales {0, 0.5} are lazily materialized.
TensorHandle LazyBlockwiseWeight(const bool pre_sanitized) {
  return TensorHandle(
      {.name = "weight",
       .type = Type::kI8,
       .shape = {2, 2},
       .buffer = std::vector<int8_t>(4),
       .quantization = BlockwiseQuantization::CreateLazily(
           /*block_size=*/2, /*quantized_dimension=*/0, /*num_blocks=*/2,
           [] {
             return BlockwiseQuantization::MaterializedBlockwiseParams{
                 .scales = {0.0f, 0.5f}};
           },
           {.pre_sanitized = pre_sanitized})});
}

TEST(SanitizeQuantizedScalesHooksTest, ClampsLazyBlockwiseScales) {
  TensorHandle weight = LazyBlockwiseWeight(/*pre_sanitized=*/false);

  SanitizeQuantizedScalesHooks hooks;
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization& quantization,
      weight.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_FALSE(quantization.HasLazySpec());
  EXPECT_TRUE(quantization.IsPreSanitized());
  EXPECT_EQ(quantization.block_size, 2);
  // Releasing host data must keep the sanitized scales.
  quantization.ReleaseMaterializedData();
  EXPECT_THAT(quantization.scales,
              ElementsAre(FloatEq(6.103515625e-5f), FloatEq(0.5f)));
}

TEST(SanitizeQuantizedScalesHooksTest, LeavesPreSanitizedScalesLazy) {
  TensorHandle weight = LazyBlockwiseWeight(/*pre_sanitized=*/true);
  const std::shared_ptr<const Quantization> original =
      std::as_const(weight).GetQuantization();

  SanitizeQuantizedScalesHooks hooks;
  ASSERT_THAT(hooks.OnLoaded("weight", weight), IsOk());

  EXPECT_EQ(std::as_const(weight).GetQuantization(), original);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const BlockwiseQuantization& quantization,
                                  original->As<const BlockwiseQuantization>());
  EXPECT_FALSE(quantization.IsMaterialized());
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
  const absl::flat_hash_map<std::string, std::string> names =
      GetGemma4WeightMapping(loader.GetTensorNames());
  LazyTensorMapping mapping =
      LazyTensorMapping(names, std::move(loader))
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
