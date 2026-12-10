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

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::gemma4::weights {

std::string LayerPrefix(int layer_idx) {
  return absl::StrCat("model.layers.", layer_idx, ".");
}

std::string InputLayerNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "input_layernorm.weight");
}
std::string PostAttentionLayerNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "post_attention_layernorm.weight");
}
std::string PreFeedforwardLayerNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "pre_feedforward_layernorm.weight");
}
std::string PostFeedforwardLayerNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "post_feedforward_layernorm.weight");
}
std::string PreFeedforwardLayerNorm2(int l) {
  return absl::StrCat(LayerPrefix(l), "pre_feedforward_layernorm_2.weight");
}
std::string PostFeedforwardLayerNorm1(int l) {
  return absl::StrCat(LayerPrefix(l), "post_feedforward_layernorm_1.weight");
}
std::string PostFeedforwardLayerNorm2(int l) {
  return absl::StrCat(LayerPrefix(l), "post_feedforward_layernorm_2.weight");
}
std::string LayerScalar(int l) {
  return absl::StrCat(LayerPrefix(l), "layer_scalar");
}

std::string AttnQProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.q_proj.weight");
}
std::string AttnKProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.k_proj.weight");
}
std::string AttnVProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.v_proj.weight");
}
std::string AttnOProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.o_proj.weight");
}
std::string AttnQNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.q_norm.weight");
}
std::string AttnKNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.k_norm.weight");
}

std::string MlpGateProj(int l) {
  return absl::StrCat(LayerPrefix(l), "mlp.gate_proj.weight");
}
std::string MlpUpProj(int l) {
  return absl::StrCat(LayerPrefix(l), "mlp.up_proj.weight");
}
std::string MlpDownProj(int l) {
  return absl::StrCat(LayerPrefix(l), "mlp.down_proj.weight");
}

std::string MoeRouterGate(int l) {
  return absl::StrCat(LayerPrefix(l), "router.proj.weight");
}
std::string MoeRouterScale(int l) {
  return absl::StrCat(LayerPrefix(l), "router.scale");
}
std::string MoePerExpertScale(int l) {
  return absl::StrCat(LayerPrefix(l), "router.per_expert_scale");
}
std::string MoeGateExps(int l) {
  return absl::StrCat(LayerPrefix(l), "experts.gate_proj.weight");
}
std::string MoeUpExps(int l) {
  return absl::StrCat(LayerPrefix(l), "experts.up_proj.weight");
}
std::string MoeDownExps(int l) {
  return absl::StrCat(LayerPrefix(l), "experts.down_proj.weight");
}
std::string MoeFusedGateUpExps(int l) {
  return absl::StrCat(LayerPrefix(l), "experts.gate_up_proj");
}
std::string MoeFusedDownExps(int l) {
  return absl::StrCat(LayerPrefix(l), "experts.down_proj");
}

std::string PerLayerInputGate(int l) {
  return absl::StrCat(LayerPrefix(l), "per_layer_input_gate.weight");
}
std::string PerLayerProjection(int l) {
  return absl::StrCat(LayerPrefix(l), "per_layer_projection.weight");
}
std::string PostPerLayerInputNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "post_per_layer_input_norm.weight");
}

common::WeightMap DeclareWeights(const Config& c) {
  const float proj_scale =
      c.hidden_size >= 256 ? 1.0f / std::sqrt(static_cast<float>(c.hidden_size))
                           : 0.5f;
  const float out_scale = proj_scale * 0.5f;
  const float norm_scale = 0.25f;
  const float norm_offset = 1.0f;
  const float embed_scale = proj_scale;

  common::WeightMap map;
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    const int head_dim = c.LayerHeadDim(l);
    const int q_dim = c.num_attention_heads * head_dim;
    const int kv_dim = c.LayerNumKvHeads(l) * head_dim;
    const int ffn_dim = c.LayerIntermediateSize(l);

    map.Add(InputLayerNorm(l), {c.hidden_size}, norm_scale, norm_offset);
    map.Add(PostAttentionLayerNorm(l), {c.hidden_size}, norm_scale,
            norm_offset);
    map.Add(PreFeedforwardLayerNorm(l), {c.hidden_size}, norm_scale,
            norm_offset);
    map.Add(PostFeedforwardLayerNorm(l), {c.hidden_size}, norm_scale,
            norm_offset);
    map.Add(LayerScalar(l), {1}, 0.0f, 1.0f);

    map.Add(AttnQProj(l), {q_dim, c.hidden_size}, proj_scale);
    map.Add(AttnQNorm(l), {head_dim}, norm_scale, norm_offset);
    map.Add(AttnOProj(l), {c.hidden_size, q_dim}, out_scale);
    if (!c.IsKvSharedLayer(l)) {
      map.Add(AttnKProj(l), {kv_dim, c.hidden_size}, proj_scale);
      map.Add(AttnKNorm(l), {head_dim}, norm_scale, norm_offset);
      if (!c.LayerUseKAsV(l)) {
        map.Add(AttnVProj(l), {kv_dim, c.hidden_size}, proj_scale);
      }
    }

    map.Add(MlpGateProj(l), {ffn_dim, c.hidden_size}, proj_scale);
    map.Add(MlpUpProj(l), {ffn_dim, c.hidden_size}, proj_scale);
    map.Add(MlpDownProj(l), {c.hidden_size, ffn_dim}, out_scale);

    if (c.IsMoe()) {
      map.Add(PreFeedforwardLayerNorm2(l), {c.hidden_size}, norm_scale,
              norm_offset);
      map.Add(PostFeedforwardLayerNorm1(l), {c.hidden_size}, norm_scale,
              norm_offset);
      map.Add(PostFeedforwardLayerNorm2(l), {c.hidden_size}, norm_scale,
              norm_offset);
      map.Add(MoeRouterGate(l), {c.num_experts, c.hidden_size}, proj_scale);
      map.Add(MoeRouterScale(l), {c.hidden_size}, norm_scale, norm_offset);
      map.Add(MoePerExpertScale(l), {c.num_experts}, 0.1f, 1.0f);
      map.Add(MoeGateExps(l),
              {c.num_experts * c.moe_intermediate_size, c.hidden_size},
              proj_scale, /*offset=*/0.0f,
              /*alt_name_groups=*/{{MoeFusedGateUpExps(l)}});
      map.Add(MoeUpExps(l),
              {c.num_experts * c.moe_intermediate_size, c.hidden_size},
              proj_scale, /*offset=*/0.0f,
              /*alt_name_groups=*/{{MoeFusedGateUpExps(l)}});
      map.Add(MoeDownExps(l),
              {c.num_experts * c.hidden_size, c.moe_intermediate_size},
              out_scale, /*offset=*/0.0f,
              /*alt_name_groups=*/{{MoeFusedDownExps(l)}});
    }

    if (c.HasPle()) {
      const int ple_dim = c.hidden_size_per_layer_input;
      map.Add(PerLayerInputGate(l), {ple_dim, c.hidden_size}, proj_scale);
      map.Add(PerLayerProjection(l), {c.hidden_size, ple_dim}, out_scale);
      map.Add(PostPerLayerInputNorm(l), {c.hidden_size}, norm_scale,
              norm_offset);
    }
  }

  if (c.HasPle()) {
    const int total_ple_dim =
        c.num_hidden_layers * c.hidden_size_per_layer_input;
    map.Add(std::string(kEmbedTokensPerLayer),
            {c.vocab_size_per_layer_input, total_ple_dim}, embed_scale);
    map.Add(std::string(kPerLayerModelProjection),
            {total_ple_dim, c.hidden_size}, proj_scale);
    map.Add(std::string(kPerLayerProjectionNorm),
            {c.hidden_size_per_layer_input}, norm_scale, norm_offset);
  }
  map.Add(std::string(kFinalNorm), {c.hidden_size}, norm_scale, norm_offset);
  map.Add(std::string(kEmbedTokens), {c.vocab_size, c.hidden_size},
          embed_scale);
  return map;
}

bool IsLinearWeight(absl::string_view model_name) {
  if (!absl::StartsWith(model_name, "model.")) return false;
  if (model_name == kEmbedTokensPerLayer ||
      absl::EndsWith(model_name, "norm.weight") ||
      absl::EndsWith(model_name, "layernorm.weight") ||
      absl::EndsWith(model_name, "layernorm_1.weight") ||
      absl::EndsWith(model_name, "layernorm_2.weight") ||
      absl::EndsWith(model_name, ".layer_scalar") ||
      absl::EndsWith(model_name, ".router.proj.weight") ||
      absl::EndsWith(model_name, ".router.scale") ||
      absl::EndsWith(model_name, ".router.per_expert_scale")) {
    return false;
  }
  return absl::EndsWith(model_name, ".weight") ||
         absl::EndsWith(model_name, ".experts.gate_up_proj") ||
         absl::EndsWith(model_name, ".experts.down_proj");
}

bool IsTextDecoderTensor(absl::string_view checkpoint_name) {
  if (absl::StartsWith(checkpoint_name, "model.language_model.")) return true;
  if (!absl::StartsWith(checkpoint_name, "model.")) return false;
  return !absl::StartsWith(checkpoint_name, "model.vision_tower.") &&
         !absl::StartsWith(checkpoint_name, "model.audio_tower.") &&
         !absl::StartsWith(checkpoint_name, "model.embed_vision.") &&
         !absl::StartsWith(checkpoint_name, "model.embed_audio.") &&
         !absl::StartsWith(checkpoint_name, "model.multi_modal_projector.");
}

void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    common::WeightQuantization scheme, bool use_blockwise_int2) {
  if (scheme != common::WeightQuantization::kNone) {
    mapping.Register<common::LinearWeightQuantizationHooks>(
        scheme, &IsLinearWeight, use_blockwise_int2);
  }
  mapping.Register<common::BF16ToFp32Hooks>();
  mapping.Register<common::QuantizedScaleHooks>();
}

// Quantizes a GGUF checkpoint's `kPerLayerModelProjection` weights (stored
// unquantized) to `Q4_0` when they are at least 256 columns wide.
class GgufPerLayerModelProjQuantizationHooks
    : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override {
    if (model_name != kPerLayerModelProjection ||
        weight.GetQuantization() != nullptr || weight.GetShape().size() != 2 ||
        weight.GetShape()[1] < 256) {
      return absl::OkStatus();
    }
    return q4_0_hooks_.OnLoaded(model_name, weight);
  }

 private:
  // Only called for `kPerLayerModelProjection`.
  common::LinearWeightQuantizationHooks q4_0_hooks_{
      common::WeightQuantization::kQ4_0,
      [](absl::string_view) { return true; }};
};

void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping) {
  mapping.Register<GgufPerLayerModelProjQuantizationHooks>();
  mapping.Register<common::BF16ToFp32Hooks>();
  mapping.Register<common::QuantizedScaleHooks>();
}

absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names) {
  absl::flat_hash_map<std::string, std::string> mapping;
  constexpr absl::string_view kMultimodalPrefix = "model.language_model.";
  for (const std::string& name : checkpoint_names) {
    if (!IsTextDecoderTensor(name)) continue;
    absl::string_view stripped = name;
    if (absl::ConsumePrefix(&stripped, kMultimodalPrefix)) {
      mapping.emplace(name, absl::StrCat("model.", stripped));
    } else {
      mapping.emplace(name, name);
    }
  }
  return mapping;
}

namespace {

std::string MapGgufTensorName(absl::string_view gguf_name) {
  if (gguf_name == "token_embd.weight") return std::string(kEmbedTokens);
  if (gguf_name == "output_norm.weight") return std::string(kFinalNorm);
  if (gguf_name == "per_layer_token_embd.weight") {
    return std::string(kEmbedTokensPerLayer);
  }
  if (gguf_name == "per_layer_model_proj.weight") {
    return std::string(kPerLayerModelProjection);
  }
  if (gguf_name == "per_layer_proj_norm.weight") {
    return std::string(kPerLayerProjectionNorm);
  }

  absl::string_view rest = gguf_name;
  if (!absl::ConsumePrefix(&rest, "blk.")) return "";
  const size_t dot = rest.find('.');
  if (dot == absl::string_view::npos) return "";
  int layer_idx = -1;
  if (!absl::SimpleAtoi(rest.substr(0, dot), &layer_idx) || layer_idx < 0) {
    return "";
  }
  const absl::string_view suffix = rest.substr(dot + 1);
  if (suffix == "attn_norm.weight") return InputLayerNorm(layer_idx);
  if (suffix == "post_attention_norm.weight") {
    return PostAttentionLayerNorm(layer_idx);
  }
  if (suffix == "ffn_norm.weight") return PreFeedforwardLayerNorm(layer_idx);
  if (suffix == "post_ffw_norm.weight") {
    return PostFeedforwardLayerNorm(layer_idx);
  }
  if (suffix == "pre_ffw_norm_2.weight") {
    return PreFeedforwardLayerNorm2(layer_idx);
  }
  if (suffix == "post_ffw_norm_1.weight") {
    return PostFeedforwardLayerNorm1(layer_idx);
  }
  if (suffix == "post_ffw_norm_2.weight") {
    return PostFeedforwardLayerNorm2(layer_idx);
  }
  if (suffix == "layer_output_scale.weight") return LayerScalar(layer_idx);

  // Attention.
  if (suffix == "attn_q.weight") return AttnQProj(layer_idx);
  if (suffix == "attn_k.weight") return AttnKProj(layer_idx);
  if (suffix == "attn_v.weight") return AttnVProj(layer_idx);
  if (suffix == "attn_output.weight") return AttnOProj(layer_idx);
  if (suffix == "attn_q_norm.weight") return AttnQNorm(layer_idx);
  if (suffix == "attn_k_norm.weight") return AttnKNorm(layer_idx);

  // Dense GeGLU MLP.
  if (suffix == "ffn_gate.weight") return MlpGateProj(layer_idx);
  if (suffix == "ffn_up.weight") return MlpUpProj(layer_idx);
  if (suffix == "ffn_down.weight") return MlpDownProj(layer_idx);

  // Parallel Sparse MoE (`26B-A4B`).
  if (suffix == "ffn_gate_inp.weight") return MoeRouterGate(layer_idx);
  if (suffix == "ffn_gate_inp.scale") return MoeRouterScale(layer_idx);
  if (suffix == "ffn_down_exps.scale") return MoePerExpertScale(layer_idx);
  if (suffix == "ffn_gate_up_exps.weight") {
    return MoeFusedGateUpExps(layer_idx);
  }
  if (suffix == "ffn_gate_exps.weight") return MoeGateExps(layer_idx);
  if (suffix == "ffn_up_exps.weight") return MoeUpExps(layer_idx);
  if (suffix == "ffn_down_exps.weight") return MoeDownExps(layer_idx);

  // Per-Layer Input Embeddings (PLE).
  if (suffix == "inp_gate.weight") return PerLayerInputGate(layer_idx);
  if (suffix == "proj.weight") return PerLayerProjection(layer_idx);
  if (suffix == "post_norm.weight") return PostPerLayerInputNorm(layer_idx);

  return "";
}

}  // namespace

absl::flat_hash_map<std::string, std::string> GgufTextDecoderNameMapping(
    absl::Span<const std::string> gguf_names) {
  absl::flat_hash_map<std::string, std::string> mapping;
  for (const std::string& gguf_name : gguf_names) {
    std::string model_name = MapGgufTensorName(gguf_name);
    if (!model_name.empty()) {
      mapping.emplace(gguf_name, std::move(model_name));
    }
  }
  return mapping;
}

}  // namespace litert::tensor::models::gemma4::weights
