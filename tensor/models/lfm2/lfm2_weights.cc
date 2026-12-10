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

#include "tensor/models/lfm2/lfm2_weights.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/lfm2/lfm2_config.h"

namespace litert::tensor::models::lfm2::weights {

common::WeightMap DeclareWeights(const Config& c) {
  const float proj_scale =
      c.hidden_size >= 256 ? 1.0f / std::sqrt(static_cast<float>(c.hidden_size))
                           : 0.5f;
  const float out_scale = proj_scale * 0.5f;
  // Plain (non-centred) RMSNorm scales: noise around 1.
  const float norm_scale = 0.25f;
  const float norm_offset = 1.0f;
  const float embed_scale = proj_scale;
  const int head_dim = c.HeadDim();

  common::WeightMap map;
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    map.Add(OperatorNorm(l), {c.hidden_size}, norm_scale, norm_offset);
    map.Add(FfnNorm(l), {c.hidden_size}, norm_scale, norm_offset);
    if (c.GetLayerType(l) == LayerType::kFullAttention) {
      map.Add(AttnQProj(l), {c.QueryProjectionDim(), c.hidden_size},
              proj_scale);
      map.Add(AttnKProj(l), {c.KvProjectionDim(), c.hidden_size}, proj_scale);
      map.Add(AttnVProj(l), {c.KvProjectionDim(), c.hidden_size}, proj_scale);
      map.Add(AttnOProj(l), {c.hidden_size, c.QueryProjectionDim()}, out_scale);
      map.Add(AttnQNorm(l), {head_dim}, norm_scale, norm_offset);
      map.Add(AttnKNorm(l), {head_dim}, norm_scale, norm_offset);
    } else {
      map.Add(ConvInProj(l), {c.ConvInProjDim(), c.hidden_size}, proj_scale);
      map.Add(ConvFilter(l), {c.hidden_size, 1, c.conv_L_cache}, 1.0f);
      map.Add(ConvOutProj(l), {c.hidden_size, c.hidden_size}, out_scale);
    }
    if (c.IsMoeLayer(l)) {
      map.Add(MoeRouterGate(l), {c.num_experts, c.hidden_size}, proj_scale);
      if (c.use_expert_bias) {
        map.Add(MoeExpertBias(l), {c.num_experts}, 0.05f, 0.0f);
      }
      std::vector<std::string> v4_gate_exps;
      std::vector<std::string> v4_up_exps;
      std::vector<std::string> v4_down_exps;
      v4_gate_exps.reserve(c.num_experts);
      v4_up_exps.reserve(c.num_experts);
      v4_down_exps.reserve(c.num_experts);
      for (int e = 0; e < c.num_experts; ++e) {
        v4_gate_exps.push_back(MoeExpertGateProj(l, e));
        v4_up_exps.push_back(MoeExpertUpProj(l, e));
        v4_down_exps.push_back(MoeExpertDownProj(l, e));
      }
      map.Add(MoeGateExps(l),
              {c.num_experts * c.moe_intermediate_size, c.hidden_size},
              proj_scale, /*init_offset=*/0.0f,
              {{MoeFusedGateUpExps(l)}, std::move(v4_gate_exps)});
      map.Add(MoeUpExps(l),
              {c.num_experts * c.moe_intermediate_size, c.hidden_size},
              proj_scale, /*init_offset=*/0.0f,
              {{MoeFusedGateUpExps(l)}, std::move(v4_up_exps)});
      map.Add(MoeDownExps(l),
              {c.num_experts * c.hidden_size, c.moe_intermediate_size},
              out_scale, /*init_offset=*/0.0f,
              {{MoeFusedDownExps(l)}, std::move(v4_down_exps)});
    } else {
      map.Add(MlpGateProj(l), {c.FfnDim(), c.hidden_size}, proj_scale);
      map.Add(MlpUpProj(l), {c.FfnDim(), c.hidden_size}, proj_scale);
      map.Add(MlpDownProj(l), {c.hidden_size, c.FfnDim()}, out_scale);
    }
  }
  map.Add(std::string(kFinalNorm), {c.hidden_size}, norm_scale, norm_offset);
  map.Add(std::string(kEmbedTokens), {c.vocab_size, c.hidden_size},
          embed_scale);
  return map;
}

bool IsConvFilter(absl::string_view model_name) {
  return absl::EndsWith(model_name, ".conv.conv.weight");
}

bool IsLinearWeight(absl::string_view model_name) {
  if (!IsTextDecoderTensor(model_name)) return false;
  if (IsConvFilter(model_name) || absl::EndsWith(model_name, "norm.weight") ||
      absl::EndsWith(model_name, ".feed_forward.gate.weight")) {
    return false;
  }
  return absl::EndsWith(model_name, ".weight") ||
         absl::EndsWith(model_name, ".experts.gate_up_proj") ||
         absl::EndsWith(model_name, ".experts.down_proj");
}

bool IsTextDecoderTensor(absl::string_view checkpoint_name) {
  return absl::StartsWith(checkpoint_name, "model.") &&
         !absl::StartsWith(checkpoint_name, "model.vision_tower.") &&
         !absl::StartsWith(checkpoint_name, "model.multi_modal_projector.");
}

void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    common::WeightQuantization scheme) {
  if (scheme != common::WeightQuantization::kNone) {
    mapping.Register<common::LinearWeightQuantizationHooks>(scheme,
                                                            &IsLinearWeight);
  }
  mapping.Register<common::BF16ToFp32Hooks>();
  mapping.Register<common::Conv1dLayoutHooks>(&IsConvFilter);
  mapping.Register<common::QuantizedScaleHooks>();
}

void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping) {
  mapping.Register<common::BF16ToFp32Hooks>();
  mapping.Register<common::Conv1dLayoutHooks>(&IsConvFilter);
  mapping.Register<common::QuantizedScaleHooks>();
}

absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names) {
  return common::IdentityNameMapping(checkpoint_names, &IsTextDecoderTensor);
}

namespace {

std::string MapGgufTensorName(absl::string_view gguf_name) {
  if (gguf_name == "token_embd.weight") return std::string(kEmbedTokens);
  // `convert_hf_to_gguf.py` maps `model.embedding_norm.weight` to
  // `token_embd_norm.weight` (`LLM_TENSOR_OUTPUT_NORM_LFM2` in `llama.cpp`),
  // while custom exporters may emit `output_norm.weight`.
  if (gguf_name == "token_embd_norm.weight" ||
      gguf_name == "output_norm.weight") {
    return std::string(kFinalNorm);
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
  if (suffix == "attn_norm.weight") return OperatorNorm(layer_idx);
  if (suffix == "ffn_norm.weight" || suffix == "post_attention_norm.weight") {
    return FfnNorm(layer_idx);
  }
  if (suffix == "ffn_gate.weight") return MlpGateProj(layer_idx);
  if (suffix == "ffn_up.weight") return MlpUpProj(layer_idx);
  if (suffix == "ffn_down.weight") return MlpDownProj(layer_idx);
  if (suffix == "ffn_gate_inp.weight") return MoeRouterGate(layer_idx);
  if (suffix == "exp_probs_b.bias") return MoeExpertBias(layer_idx);
  if (suffix == "ffn_gate_exps.weight") return MoeGateExps(layer_idx);
  if (suffix == "ffn_up_exps.weight") return MoeUpExps(layer_idx);
  if (suffix == "ffn_down_exps.weight") return MoeDownExps(layer_idx);

  // Full attention (`self_attn.*`).
  if (suffix == "attn_q.weight") return AttnQProj(layer_idx);
  if (suffix == "attn_k.weight") return AttnKProj(layer_idx);
  if (suffix == "attn_v.weight") return AttnVProj(layer_idx);
  if (suffix == "attn_output.weight") return AttnOProj(layer_idx);
  if (suffix == "attn_q_norm.weight") return AttnQNorm(layer_idx);
  if (suffix == "attn_k_norm.weight") return AttnKNorm(layer_idx);

  // ShortConv (`conv.*`).
  if (suffix == "shortconv.in_proj.weight") return ConvInProj(layer_idx);
  if (suffix == "shortconv.conv.weight") return ConvFilter(layer_idx);
  if (suffix == "shortconv.out_proj.weight") return ConvOutProj(layer_idx);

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

}  // namespace litert::tensor::models::lfm2::weights
