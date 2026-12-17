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

#include "tensor/models/gemma4/gemma4_weights.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::gemma4::weights {
namespace {

using ::testing::IsEmpty;

TEST(Gemma4WeightsTest, HfSafetensorsFusedMoeNamesSatisfyDeclareWeights) {
  const Config config = Config::Gemma4_26B_A4B();
  const common::WeightMap declared = DeclareWeights(config);

  std::vector<std::string> hf_names = {
      "model.language_model.embed_tokens.weight",
      "model.language_model.norm.weight",
      "model.vision_tower.patch_embed.weight",
  };
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    const std::string p = absl::StrCat("model.language_model.layers.", l, ".");
    hf_names.push_back(absl::StrCat(p, "input_layernorm.weight"));
    hf_names.push_back(absl::StrCat(p, "post_attention_layernorm.weight"));
    hf_names.push_back(absl::StrCat(p, "pre_feedforward_layernorm.weight"));
    hf_names.push_back(absl::StrCat(p, "post_feedforward_layernorm.weight"));
    hf_names.push_back(absl::StrCat(p, "layer_scalar"));
    hf_names.push_back(absl::StrCat(p, "self_attn.q_proj.weight"));
    hf_names.push_back(absl::StrCat(p, "self_attn.q_norm.weight"));
    hf_names.push_back(absl::StrCat(p, "self_attn.o_proj.weight"));
    hf_names.push_back(absl::StrCat(p, "self_attn.k_proj.weight"));
    hf_names.push_back(absl::StrCat(p, "self_attn.k_norm.weight"));
    if (!config.LayerUseKAsV(l)) {
      hf_names.push_back(absl::StrCat(p, "self_attn.v_proj.weight"));
    }
    hf_names.push_back(absl::StrCat(p, "mlp.gate_proj.weight"));
    hf_names.push_back(absl::StrCat(p, "mlp.up_proj.weight"));
    hf_names.push_back(absl::StrCat(p, "mlp.down_proj.weight"));
    hf_names.push_back(absl::StrCat(p, "pre_feedforward_layernorm_2.weight"));
    hf_names.push_back(absl::StrCat(p, "post_feedforward_layernorm_1.weight"));
    hf_names.push_back(absl::StrCat(p, "post_feedforward_layernorm_2.weight"));
    hf_names.push_back(absl::StrCat(p, "router.proj.weight"));
    hf_names.push_back(absl::StrCat(p, "router.scale"));
    hf_names.push_back(absl::StrCat(p, "router.per_expert_scale"));
    // Official HF Gemma4-26B-A4B safetensors store fused 3-D expert tensors
    // without `.weight` suffix.
    hf_names.push_back(absl::StrCat(p, "experts.gate_up_proj"));
    hf_names.push_back(absl::StrCat(p, "experts.down_proj"));
  }

  const absl::flat_hash_map<std::string, std::string> mapping =
      TextDecoderNameMapping(hf_names);
  EXPECT_THAT(declared.Missing(mapping), IsEmpty());
  EXPECT_FALSE(mapping.contains("model.vision_tower.patch_embed.weight"));
}

TEST(Gemma4WeightsTest, GgufFusedMoeNamesSatisfyDeclareWeights) {
  const Config config = Config::Gemma4_26B_A4B();
  const common::WeightMap declared = DeclareWeights(config);

  std::vector<std::string> gguf_names = {
      "token_embd.weight",
      "output_norm.weight",
  };
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    const std::string p = absl::StrCat("blk.", l, ".");
    gguf_names.push_back(absl::StrCat(p, "attn_norm.weight"));
    gguf_names.push_back(absl::StrCat(p, "post_attention_norm.weight"));
    gguf_names.push_back(absl::StrCat(p, "ffn_norm.weight"));
    gguf_names.push_back(absl::StrCat(p, "post_ffw_norm.weight"));
    gguf_names.push_back(absl::StrCat(p, "layer_output_scale.weight"));
    gguf_names.push_back(absl::StrCat(p, "attn_q.weight"));
    gguf_names.push_back(absl::StrCat(p, "attn_q_norm.weight"));
    gguf_names.push_back(absl::StrCat(p, "attn_output.weight"));
    gguf_names.push_back(absl::StrCat(p, "attn_k.weight"));
    gguf_names.push_back(absl::StrCat(p, "attn_k_norm.weight"));
    if (!config.LayerUseKAsV(l)) {
      gguf_names.push_back(absl::StrCat(p, "attn_v.weight"));
    }
    gguf_names.push_back(absl::StrCat(p, "ffn_gate.weight"));
    gguf_names.push_back(absl::StrCat(p, "ffn_up.weight"));
    gguf_names.push_back(absl::StrCat(p, "ffn_down.weight"));
    gguf_names.push_back(absl::StrCat(p, "pre_ffw_norm_2.weight"));
    gguf_names.push_back(absl::StrCat(p, "post_ffw_norm_1.weight"));
    gguf_names.push_back(absl::StrCat(p, "post_ffw_norm_2.weight"));
    gguf_names.push_back(absl::StrCat(p, "ffn_gate_inp.weight"));
    gguf_names.push_back(absl::StrCat(p, "ffn_gate_inp.scale"));
    gguf_names.push_back(absl::StrCat(p, "ffn_down_exps.scale"));
    gguf_names.push_back(absl::StrCat(p, "ffn_gate_up_exps.weight"));
    gguf_names.push_back(absl::StrCat(p, "ffn_down_exps.weight"));
  }

  const absl::flat_hash_map<std::string, std::string> mapping =
      GgufTextDecoderNameMapping(gguf_names);
  EXPECT_THAT(declared.Missing(mapping), IsEmpty());
}

TEST(Gemma4WeightsTest, IsLinearWeightClassifiesFusedMoeAndExcludesNorms) {
  EXPECT_TRUE(IsLinearWeight(AttnQProj(0)));
  EXPECT_TRUE(IsLinearWeight(MoeGateExps(0)));
  EXPECT_TRUE(IsLinearWeight(MoeDownExps(0)));
  EXPECT_TRUE(IsLinearWeight(MoeFusedGateUpExps(0)));
  EXPECT_TRUE(IsLinearWeight(MoeFusedDownExps(0)));

  EXPECT_FALSE(IsLinearWeight(InputLayerNorm(0)));
  EXPECT_FALSE(IsLinearWeight(PreFeedforwardLayerNorm2(0)));
  EXPECT_FALSE(IsLinearWeight(PostFeedforwardLayerNorm1(0)));
  EXPECT_FALSE(IsLinearWeight(PostFeedforwardLayerNorm2(0)));
  EXPECT_FALSE(IsLinearWeight(LayerScalar(0)));
  EXPECT_FALSE(IsLinearWeight(MoeRouterGate(0)));
  EXPECT_FALSE(IsLinearWeight(MoeRouterScale(0)));
  EXPECT_FALSE(IsLinearWeight(MoePerExpertScale(0)));
}

// The GGUF checkpoint hooks quantize only the (unquantized) per-layer model
// projection, and only when it's at least 256 columns wide.
TEST(Gemma4WeightsTest,
     GgufCheckpointHooksQuantizeWidePerLayerModelProjection) {
  const std::string q_proj = AttnQProj(0);
  auto load = [&](int cols) {
    return [cols](absl::string_view) -> absl::StatusOr<TensorHandle> {
      return TensorHandle({.type = Type::kFP32,
                           .shape = {32, cols},
                           .buffer = std::vector<float>(32 * cols, 0.25f)});
    };
  };
  const absl::flat_hash_map<std::string, std::string> names = {
      {std::string(kPerLayerModelProjection),
       std::string(kPerLayerModelProjection)},
      {q_proj, q_proj}};

  ::litert::tensor::examples::LazyTensorMapping wide(names, load(256));
  RegisterGgufCheckpointHooks(wide);
  ASSERT_OK_AND_ASSIGN(TensorHandle wide_projection,
                       wide.Get(kPerLayerModelProjection));
  EXPECT_EQ(wide_projection.GetType(), Type::kI4);
  ASSERT_OK_AND_ASSIGN(TensorHandle wide_q_proj, wide.Get(q_proj));
  EXPECT_EQ(wide_q_proj.GetType(), Type::kFP32);

  ::litert::tensor::examples::LazyTensorMapping narrow(names, load(128));
  RegisterGgufCheckpointHooks(narrow);
  ASSERT_OK_AND_ASSIGN(TensorHandle narrow_projection,
                       narrow.Get(kPerLayerModelProjection));
  EXPECT_EQ(narrow_projection.GetType(), Type::kFP32);
}

}  // namespace
}  // namespace litert::tensor::models::gemma4::weights
