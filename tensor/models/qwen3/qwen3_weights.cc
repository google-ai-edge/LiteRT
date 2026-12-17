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

#include "tensor/models/qwen3/qwen3_weights.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/qwen3/qwen3_config.h"

namespace litert::tensor::models::qwen3::weights {
namespace {

std::string LayerPrefix(int layer_idx) {
  return absl::StrCat("model.layers.", layer_idx, ".");
}

}  // namespace

std::string InputLayerNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "input_layernorm.weight");
}
std::string PostAttentionLayerNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "post_attention_layernorm.weight");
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

common::WeightMap DeclareWeights(const Config& c) {
  // Synthetic scales keep the logits O(1): ~1/sqrt(fan_in) for projections,
  // half of that for the output projections, plain RMSNorm scales around 1.
  const float proj_scale =
      c.hidden_size >= 256 ? 1.0f / std::sqrt(static_cast<float>(c.hidden_size))
                           : 0.5f;
  const float out_scale = proj_scale * 0.5f;
  const float norm_scale = 0.25f;
  const float norm_offset = 1.0f;
  const float embed_scale = proj_scale;

  common::WeightMap map;
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    map.Add(InputLayerNorm(l), {c.hidden_size}, norm_scale, norm_offset);
    map.Add(PostAttentionLayerNorm(l), {c.hidden_size}, norm_scale,
            norm_offset);
    map.Add(AttnQProj(l), {c.QueryProjectionDim(), c.hidden_size}, proj_scale);
    map.Add(AttnKProj(l), {c.KvProjectionDim(), c.hidden_size}, proj_scale);
    map.Add(AttnVProj(l), {c.KvProjectionDim(), c.hidden_size}, proj_scale);
    map.Add(AttnOProj(l), {c.hidden_size, c.QueryProjectionDim()}, out_scale);
    map.Add(AttnQNorm(l), {c.head_dim}, norm_scale, norm_offset);
    map.Add(AttnKNorm(l), {c.head_dim}, norm_scale, norm_offset);
    map.Add(MlpGateProj(l), {c.intermediate_size, c.hidden_size}, proj_scale);
    map.Add(MlpUpProj(l), {c.intermediate_size, c.hidden_size}, proj_scale);
    map.Add(MlpDownProj(l), {c.hidden_size, c.intermediate_size}, out_scale);
  }
  map.Add(std::string(kFinalNorm), {c.hidden_size}, norm_scale, norm_offset);
  map.Add(std::string(kEmbedTokens), {c.vocab_size, c.hidden_size},
          embed_scale);
  if (!c.tie_word_embeddings) {
    map.Add(std::string(kLmHead), {c.vocab_size, c.hidden_size}, proj_scale);
  }
  return map;
}

bool IsTextDecoderTensor(absl::string_view checkpoint_name) {
  return absl::StartsWith(checkpoint_name, "model.") ||
         checkpoint_name == kLmHead;
}

bool IsLinearWeight(absl::string_view model_name) {
  return IsTextDecoderTensor(model_name) &&
         absl::EndsWith(model_name, ".weight") &&
         !absl::EndsWith(model_name, "norm.weight");
}

void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    common::WeightQuantization scheme) {
  if (scheme != common::WeightQuantization::kNone) {
    mapping.Register<common::LinearWeightQuantizationHooks>(scheme,
                                                            &IsLinearWeight);
  }
  mapping.Register<common::BF16ToFp32Hooks>();
  mapping.Register<common::QuantizedScaleHooks>();
}

void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping) {
  mapping.Register<common::BF16ToFp32Hooks>();
  mapping.Register<common::QuantizedScaleHooks>();
}

absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names) {
  return common::IdentityNameMapping(checkpoint_names, &IsTextDecoderTensor);
}

namespace {

std::string MapGgufTensorName(absl::string_view gguf_name) {
  if (gguf_name == "token_embd.weight") return std::string(kEmbedTokens);
  if (gguf_name == "output_norm.weight") return std::string(kFinalNorm);
  if (gguf_name == "output.weight") return std::string(kLmHead);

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
  if (suffix == "ffn_norm.weight") return PostAttentionLayerNorm(layer_idx);
  if (suffix == "attn_q.weight") return AttnQProj(layer_idx);
  if (suffix == "attn_k.weight") return AttnKProj(layer_idx);
  if (suffix == "attn_v.weight") return AttnVProj(layer_idx);
  if (suffix == "attn_output.weight") return AttnOProj(layer_idx);
  if (suffix == "attn_q_norm.weight") return AttnQNorm(layer_idx);
  if (suffix == "attn_k_norm.weight") return AttnKNorm(layer_idx);
  if (suffix == "ffn_gate.weight") return MlpGateProj(layer_idx);
  if (suffix == "ffn_up.weight") return MlpUpProj(layer_idx);
  if (suffix == "ffn_down.weight") return MlpDownProj(layer_idx);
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

}  // namespace litert::tensor::models::qwen3::weights
