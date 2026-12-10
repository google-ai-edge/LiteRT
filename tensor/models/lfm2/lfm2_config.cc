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

#include "tensor/models/lfm2/lfm2_config.h"

#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/hf_config.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::lfm2 {
namespace {

constexpr absl::string_view kConv = "conv";
constexpr absl::string_view kFullAttention = "full_attention";

}  // namespace

absl::string_view LayerTypeName(LayerType type) {
  switch (type) {
    case LayerType::kConv:
      return kConv;
    case LayerType::kFullAttention:
      return kFullAttention;
  }
  return "unknown";
}

LayerType Config::GetLayerType(int layer_idx) const {
  // HF's default (`full_attn_idxs == None`) is attention everywhere.
  if (layer_types.empty()) return LayerType::kFullAttention;
  return layer_types[layer_idx];
}

int Config::NumLayersOfType(LayerType type) const {
  int count = 0;
  for (int i = 0; i < num_hidden_layers; ++i) {
    if (GetLayerType(i) == type) ++count;
  }
  return count;
}

int Config::FfnDim() const {
  if (!block_auto_adjust_ff_dim) return intermediate_size;
  int dim = static_cast<int>(2 * intermediate_size / 3);
  dim = static_cast<int>(block_ffn_dim_multiplier * dim);
  return block_multiple_of *
         ((dim + block_multiple_of - 1) / block_multiple_of);
}

absl::Status Config::Validate() const {
  if (num_hidden_layers <= 0 || hidden_size <= 0 || vocab_size <= 0 ||
      intermediate_size <= 0) {
    return absl::InvalidArgumentError(
        "num_hidden_layers, hidden_size, vocab_size and intermediate_size "
        "must be positive");
  }
  if (!layer_types.empty() &&
      static_cast<int>(layer_types.size()) != num_hidden_layers) {
    return absl::InvalidArgumentError(
        absl::StrCat("layer_types has ", layer_types.size(), " entries but ",
                     "num_hidden_layers is ", num_hidden_layers));
  }
  if (num_attention_heads <= 0 || hidden_size % num_attention_heads != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("hidden_size (", hidden_size,
                     ") must be a multiple of num_attention_heads (",
                     num_attention_heads, ")"));
  }
  if (num_key_value_heads <= 0 ||
      num_attention_heads % num_key_value_heads != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_attention_heads (", num_attention_heads,
                     ") must be a multiple of num_key_value_heads (",
                     num_key_value_heads, ")"));
  }
  if (HeadDim() % 2 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "head_dim (", HeadDim(), ") must be even for rotate-half RoPE"));
  }
  if (conv_L_cache <= 1) {
    return absl::InvalidArgumentError("conv_L_cache must be at least 2");
  }
  if (conv_bias) {
    return absl::UnimplementedError(
        "conv_bias=true is not supported (no released LFM2 checkpoint uses "
        "it)");
  }
  if (block_multiple_of <= 0) {
    return absl::InvalidArgumentError("block_multiple_of must be positive");
  }
  if (IsMoe()) {
    if (num_dense_layers < 0 || num_dense_layers > num_hidden_layers) {
      return absl::InvalidArgumentError(
          absl::StrCat("num_dense_layers (", num_dense_layers,
                       ") must be in [0, ", num_hidden_layers, "]"));
    }
    if (moe_intermediate_size <= 0) {
      return absl::InvalidArgumentError(
          "moe_intermediate_size must be positive when num_experts > 1");
    }
    if (num_experts_per_tok <= 0 || num_experts_per_tok > num_experts) {
      return absl::InvalidArgumentError(
          absl::StrCat("num_experts_per_tok (", num_experts_per_tok,
                       ") must be in [1, num_experts=", num_experts, "]"));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<Config> Config::FromHfConfigJson(absl::string_view json) {
  using common::HfConfigReader;
  LRT_TENSOR_ASSIGN_OR_RETURN(HfConfigReader reader,
                              HfConfigReader::Parse(json));
  constexpr absl::string_view kModelTypes[] = {"lfm2", "lfm2_moe"};
  LRT_TENSOR_RETURN_IF_ERROR(
      reader.ExpectModelType(kModelTypes, /*required=*/false));
  const HfConfigReader text = reader.text();

  Config config;
  config.layer_types.clear();
  std::string model_type;
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("model_type", &model_type));
  if (model_type == "lfm2_moe") {
    // HF `Lfm2MoeConfig` defaults: `intermediate_size = 7168`,
    // `block_auto_adjust_ff_dim = false`, `num_dense_layers = 2`,
    // `moe_intermediate_size = 1792`, `num_experts = 32`,
    // `num_experts_per_tok = 4`.
    config.intermediate_size = 7168;
    config.block_auto_adjust_ff_dim = false;
    config.num_dense_layers = 2;
    config.moe_intermediate_size = 1792;
    config.num_experts = 32;
    config.num_experts_per_tok = 4;
    config.use_expert_bias = true;
    config.norm_topk_prob = true;
    config.routed_scaling_factor = 1.0f;
  }
  // Canonical names first, then the `block_*` aliases of the released
  // checkpoints (the alias wins when both exist, matching HF's
  // `__post_init__`).
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("vocab_size", &config.vocab_size));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("hidden_size", &config.hidden_size));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("block_dim", &config.hidden_size));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("intermediate_size", &config.intermediate_size));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("block_ff_dim", &config.intermediate_size));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("block_auto_adjust_ff_dim", &config.block_auto_adjust_ff_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("block_ffn_dim_multiplier", &config.block_ffn_dim_multiplier));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("block_multiple_of", &config.block_multiple_of));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_hidden_layers", &config.num_hidden_layers));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("norm_eps", &config.norm_eps));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("block_norm_eps", &config.norm_eps));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_attention_heads", &config.num_attention_heads));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_key_value_heads", &config.num_key_value_heads));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("conv_L_cache", &config.conv_L_cache));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("conv_bias", &config.conv_bias));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("tie_word_embeddings", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("tie_embedding", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_dense_layers", &config.num_dense_layers));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("moe_intermediate_size", &config.moe_intermediate_size));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("num_experts", &config.num_experts));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_experts_per_tok", &config.num_experts_per_tok));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("use_expert_bias", &config.use_expert_bias));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("norm_topk_prob", &config.norm_topk_prob));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("routed_scaling_factor", &config.routed_scaling_factor));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.ReadRopeParameters(&config.rope_theta, /*partial_rotary_factor=*/
                              nullptr));

  // Layer schedule: `layer_types`, else `full_attn_idxs`, else all attention.
  if (text.Has("layer_types")) {
    std::vector<std::string> names;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("layer_types", &names));
    config.layer_types.reserve(names.size());
    for (const std::string& name : names) {
      if (name == kConv) {
        config.layer_types.push_back(LayerType::kConv);
      } else if (name == kFullAttention) {
        config.layer_types.push_back(LayerType::kFullAttention);
      } else {
        return absl::UnimplementedError(
            absl::StrCat("unsupported layer type '", name, "'"));
      }
    }
  } else {
    std::vector<int> full_attn_idxs;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("full_attn_idxs", &full_attn_idxs));
    config.layer_types.assign(config.num_hidden_layers, LayerType::kConv);
    if (!text.Has("full_attn_idxs")) {
      config.layer_types.assign(config.num_hidden_layers,
                                LayerType::kFullAttention);
    }
    for (int idx : full_attn_idxs) {
      if (idx < 0 || idx >= config.num_hidden_layers) {
        return absl::InvalidArgumentError(
            absl::StrCat("full_attn_idxs entry ", idx, " is out of range"));
      }
      config.layer_types[idx] = LayerType::kFullAttention;
    }
  }

  LRT_TENSOR_RETURN_IF_ERROR(reader.ExpectModelType(kModelTypes));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.RequireKeys({"vocab_size", "num_hidden_layers",
                        "num_attention_heads", "num_key_value_heads"}));
  if (!text.Has("hidden_size") && !text.Has("block_dim")) {
    return absl::InvalidArgumentError(
        "config.json missing required field 'hidden_size' (or 'block_dim')");
  }
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  return config;
}

Config Config::Lfm2_5_1_2B() {
  Config config;  // The field defaults are the 1.2B values.
  config.layer_types.assign(config.num_hidden_layers, LayerType::kConv);
  for (int idx : {2, 5, 8, 10, 12, 14}) {
    config.layer_types[idx] = LayerType::kFullAttention;
  }
  return config;
}

Config Config::Lfm2_8B_A1B() {
  Config config;
  config.vocab_size = 65536;
  config.hidden_size = 2048;
  config.intermediate_size = 7168;
  config.block_auto_adjust_ff_dim = false;
  config.num_hidden_layers = 24;
  config.norm_eps = 1e-5f;
  config.tie_word_embeddings = true;
  config.num_attention_heads = 32;
  config.num_key_value_heads = 8;
  config.rope_theta = 1e6f;
  config.conv_L_cache = 3;
  config.conv_bias = false;
  config.num_dense_layers = 2;
  config.moe_intermediate_size = 1792;
  config.num_experts = 32;
  config.num_experts_per_tok = 4;
  config.use_expert_bias = true;
  config.norm_topk_prob = true;
  config.routed_scaling_factor = 1.0f;
  config.layer_types.assign(config.num_hidden_layers, LayerType::kConv);
  for (int idx : {2, 6, 10, 14, 18, 21}) {
    config.layer_types[idx] = LayerType::kFullAttention;
  }
  return config;
}

}  // namespace litert::tensor::models::lfm2
