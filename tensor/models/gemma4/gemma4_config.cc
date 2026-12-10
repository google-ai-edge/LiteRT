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

#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/hf_config.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::gemma4 {
namespace {

constexpr absl::string_view kLocalAttentionJson = "sliding_attention";
constexpr absl::string_view kFullAttentionJson = "full_attention";

std::vector<LayerType> MakePeriodicSchedule(int num_layers, int period) {
  std::vector<LayerType> types(num_layers, LayerType::kLocalAttention);
  for (int i = 0; i < num_layers; ++i) {
    if ((i + 1) % period == 0) {
      types[i] = LayerType::kFullAttention;
    }
  }
  if (!types.empty()) {
    types.back() = LayerType::kFullAttention;
  }
  return types;
}

}  // namespace

absl::string_view LayerTypeName(LayerType type) {
  switch (type) {
    case LayerType::kLocalAttention:
      return kLocalAttentionJson;
    case LayerType::kFullAttention:
      return kFullAttentionJson;
  }
  return "unknown";
}

LayerType Config::GetLayerType(int layer_idx) const {
  if (layer_types.empty()) {
    return ((layer_idx + 1) % 6 == 0 || layer_idx == num_hidden_layers - 1)
               ? LayerType::kFullAttention
               : LayerType::kLocalAttention;
  }
  return layer_types[layer_idx];
}

int Config::NumLayersOfType(LayerType type) const {
  int count = 0;
  for (int i = 0; i < num_hidden_layers; ++i) {
    if (GetLayerType(i) == type) ++count;
  }
  return count;
}

int Config::SharedKvSourceLayer(int layer_idx) const {
  if (!IsKvSharedLayer(layer_idx)) return -1;
  const LayerType target = GetLayerType(layer_idx);
  for (int prev = FirstKvSharedLayerIdx() - 1; prev >= 0; --prev) {
    if (GetLayerType(prev) == target) return prev;
  }
  return -1;
}

absl::Status Config::Validate() const {
  if (vocab_size <= 0 || hidden_size <= 0 || intermediate_size <= 0 ||
      num_hidden_layers <= 0) {
    return absl::InvalidArgumentError(
        "vocab_size, hidden_size, intermediate_size, and num_hidden_layers "
        "must be positive");
  }
  if (!layer_types.empty() &&
      static_cast<int>(layer_types.size()) != num_hidden_layers) {
    return absl::InvalidArgumentError(
        absl::StrCat("layer_types size (", layer_types.size(),
                     ") must match num_hidden_layers (", num_hidden_layers,
                     ")"));
  }
  if (num_attention_heads <= 0 || num_key_value_heads <= 0 ||
      num_attention_heads % num_key_value_heads != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_attention_heads (", num_attention_heads,
                     ") must be a positive multiple of num_key_value_heads (",
                     num_key_value_heads, ")"));
  }
  if (attention_k_eq_v && num_global_key_value_heads > 0 &&
      num_attention_heads % num_global_key_value_heads != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "num_attention_heads (", num_attention_heads,
        ") must be a multiple of num_global_key_value_heads (",
        num_global_key_value_heads, ")"));
  }
  if (head_dim <= 0 || head_dim % 2 != 0 || global_head_dim <= 0 ||
      global_head_dim % 2 != 0) {
    return absl::InvalidArgumentError(
        "head_dim and global_head_dim must be positive and even");
  }
  const int global_rotary_dim =
      static_cast<int>(global_partial_rotary_factor * global_head_dim);
  if (global_partial_rotary_factor <= 0.0f ||
      global_partial_rotary_factor > 1.0f || global_rotary_dim % 2 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "global_partial_rotary_factor (", global_partial_rotary_factor,
        ") * global_head_dim (", global_head_dim,
        ") must be positive and even"));
  }
  if (sliding_window <= 0 &&
      NumLayersOfType(LayerType::kLocalAttention) > 0) {
    return absl::InvalidArgumentError(
        "sliding_window must be positive when local attention layers exist");
  }
  if (attention_bias) {
    return absl::UnimplementedError(
        "attention_bias=true is not supported by Gemma 4");
  }
  if (num_kv_shared_layers < 0 || num_kv_shared_layers >= num_hidden_layers) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_kv_shared_layers (", num_kv_shared_layers,
                     ") must be in [0, ", num_hidden_layers - 1, "]"));
  }
  for (int l = FirstKvSharedLayerIdx(); l < num_hidden_layers; ++l) {
    if (SharedKvSourceLayer(l) < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "KV-shared layer ", l, " of type ", LayerTypeName(GetLayerType(l)),
          " has no non-shared source layer before ", FirstKvSharedLayerIdx()));
    }
  }
  if (hidden_size_per_layer_input < 0 ||
      (hidden_size_per_layer_input > 0 && vocab_size_per_layer_input <= 0)) {
    return absl::InvalidArgumentError(
        "vocab_size_per_layer_input must be positive when "
        "hidden_size_per_layer_input > 0");
  }
  if (enable_moe_block) {
    if (num_experts <= 1 || top_k_experts <= 0 ||
        top_k_experts > num_experts || moe_intermediate_size <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "enable_moe_block=true requires num_experts > 1, top_k_experts in "
          "[1, num_experts], and moe_intermediate_size > 0 (got num_experts=",
          num_experts, ", top_k_experts=", top_k_experts,
          ", moe_intermediate_size=", moe_intermediate_size, ")"));
    }
  }
  auto check_clamp = [](const std::optional<StaticClampRange>& range,
                        absl::string_view label) -> absl::Status {
    if (range.has_value() && !(range->min <= range->max)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid static clamp range for ", label, ": [",
                       range->min, ", ", range->max, "]"));
    }
    return absl::OkStatus();
  };
  LRT_TENSOR_RETURN_IF_ERROR(check_clamp(per_layer_model_projection_input_clamp,
                                         "per_layer_model_projection"));
  if (!layer_activation_clamps.empty() &&
      static_cast<int>(layer_activation_clamps.size()) != num_hidden_layers) {
    return absl::InvalidArgumentError(absl::StrCat(
        "layer_activation_clamps size (", layer_activation_clamps.size(),
        ") must match num_hidden_layers (", num_hidden_layers, ")"));
  }
  for (int l = 0; l < static_cast<int>(layer_activation_clamps.size()); ++l) {
    const LayerActivationClamps& c = layer_activation_clamps[l];
    LRT_TENSOR_RETURN_IF_ERROR(
        check_clamp(c.qkv_input, absl::StrCat("layer_", l, ".qkv_input")));
    LRT_TENSOR_RETURN_IF_ERROR(
        check_clamp(c.o_input, absl::StrCat("layer_", l, ".o_input")));
    LRT_TENSOR_RETURN_IF_ERROR(check_clamp(
        c.mlp_gate_up_input, absl::StrCat("layer_", l, ".mlp_gate_up_input")));
    LRT_TENSOR_RETURN_IF_ERROR(check_clamp(
        c.mlp_down_input, absl::StrCat("layer_", l, ".mlp_down_input")));
    LRT_TENSOR_RETURN_IF_ERROR(check_clamp(
        c.ple_gate_input, absl::StrCat("layer_", l, ".ple_gate_input")));
    LRT_TENSOR_RETURN_IF_ERROR(check_clamp(
        c.ple_proj_input, absl::StrCat("layer_", l, ".ple_proj_input")));
  }
  return absl::OkStatus();
}

absl::StatusOr<Config> Config::FromHfConfigJson(absl::string_view json) {
  using common::HfConfigReader;
  LRT_TENSOR_ASSIGN_OR_RETURN(HfConfigReader reader,
                              HfConfigReader::Parse(json));
  static constexpr absl::string_view kModelTypes[] = {"gemma4", "gemma4_text"};
  LRT_TENSOR_RETURN_IF_ERROR(reader.ExpectModelType(kModelTypes));
  const HfConfigReader root = reader.root();
  const HfConfigReader text = reader.text();

  // Start from HF `Gemma4TextConfig` defaults (`hidden_size_per_layer_input =
  // 256`, `num_kv_shared_layers = 0`, `use_double_wide_mlp = false`,
  // `attention_k_eq_v = false`, `final_logit_softcapping = 0.0f` unless set).
  Config config;
  config.vocab_size = 262144;
  config.hidden_size = 2304;
  config.intermediate_size = 9216;
  config.num_hidden_layers = 30;
  config.num_attention_heads = 8;
  config.num_key_value_heads = 4;
  config.num_global_key_value_heads = 0;
  config.head_dim = 256;
  config.global_head_dim = 512;
  config.sliding_window = 512;
  config.rms_norm_eps = 1e-6f;
  config.tie_word_embeddings = true;
  config.final_logit_softcapping = 0.0f;
  config.vocab_size_per_layer_input = 262144;
  config.hidden_size_per_layer_input = 256;
  config.attention_k_eq_v = false;
  config.num_kv_shared_layers = 0;
  config.use_double_wide_mlp = false;
  config.enable_moe_block = false;
  config.num_experts = 0;
  config.top_k_experts = 0;
  config.moe_intermediate_size = 0;
  config.layer_types.clear();

  LRT_TENSOR_RETURN_IF_ERROR(
      root.Read("tie_word_embeddings", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("tie_word_embeddings", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("vocab_size", &config.vocab_size));
  config.vocab_size_per_layer_input = config.vocab_size;
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("hidden_size", &config.hidden_size));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("intermediate_size", &config.intermediate_size));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_hidden_layers", &config.num_hidden_layers));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("rms_norm_eps", &config.rms_norm_eps));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_attention_heads", &config.num_attention_heads));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_key_value_heads", &config.num_key_value_heads));
  config.num_global_key_value_heads = config.num_key_value_heads;
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("num_global_key_value_heads",
                                       &config.num_global_key_value_heads));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("head_dim", &config.head_dim));
  config.global_head_dim = config.head_dim;
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("global_head_dim", &config.global_head_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("sliding_window", &config.sliding_window));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("attention_bias", &config.attention_bias));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("attention_k_eq_v", &config.attention_k_eq_v));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_kv_shared_layers", &config.num_kv_shared_layers));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("final_logit_softcapping", &config.final_logit_softcapping));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("vocab_size_per_layer_input",
                                       &config.vocab_size_per_layer_input));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("hidden_size_per_layer_input",
                                       &config.hidden_size_per_layer_input));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("use_double_wide_mlp", &config.use_double_wide_mlp));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("enable_moe_block", &config.enable_moe_block));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("num_experts", &config.num_experts));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("top_k_experts", &config.top_k_experts));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_experts_per_tok", &config.top_k_experts));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("expert_intermediate_size",
                                       &config.moe_intermediate_size));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("moe_intermediate_size", &config.moe_intermediate_size));

  // RoPE parameters: Gemma 4 nests `"sliding_attention"` (local) and
  // `"full_attention"` (global) sub-objects under `"rope_parameters"`, or may
  // provide flat `"sliding_rope_theta"` / `"local_rope_theta"` /
  // `"global_rope_theta"` / `"rope_theta"` keys.
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("rope_theta", &config.global_rope_theta));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("sliding_rope_theta", &config.local_rope_theta));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("local_rope_theta", &config.local_rope_theta));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("global_rope_theta", &config.global_rope_theta));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("partial_rotary_factor",
                                       &config.global_partial_rotary_factor));
  LRT_TENSOR_ASSIGN_OR_RETURN(const common::HfConfigReader rope,
                              text.Object("rope_parameters"));
  LRT_TENSOR_RETURN_IF_ERROR(
      rope.Read("rope_theta", &config.global_rope_theta));
  LRT_TENSOR_RETURN_IF_ERROR(
      rope.Read("partial_rotary_factor", &config.global_partial_rotary_factor));
  LRT_TENSOR_ASSIGN_OR_RETURN(const common::HfConfigReader local_rope,
                              rope.Object(kLocalAttentionJson));
  LRT_TENSOR_RETURN_IF_ERROR(
      local_rope.Read("rope_theta", &config.local_rope_theta));
  LRT_TENSOR_ASSIGN_OR_RETURN(const common::HfConfigReader full_rope,
                              rope.Object(kFullAttentionJson));
  LRT_TENSOR_RETURN_IF_ERROR(
      full_rope.Read("rope_theta", &config.global_rope_theta));
  LRT_TENSOR_RETURN_IF_ERROR(full_rope.Read(
      "partial_rotary_factor", &config.global_partial_rotary_factor));

  if (text.Has("layer_types")) {
    std::vector<std::string> names;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("layer_types", &names));
    config.layer_types.reserve(names.size());
    for (const std::string& name : names) {
      if (name == kLocalAttentionJson) {
        config.layer_types.push_back(LayerType::kLocalAttention);
      } else if (name == kFullAttentionJson) {
        config.layer_types.push_back(LayerType::kFullAttention);
      } else {
        return absl::UnimplementedError(
            absl::StrCat("unsupported Gemma 4 layer type '", name, "'"));
      }
    }
  } else {
    int pattern = 6;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("sliding_window_pattern", &pattern));
    if (pattern <= 0) {
      return absl::InvalidArgumentError(
          "sliding_window_pattern must be positive");
    }
    config.layer_types =
        MakePeriodicSchedule(config.num_hidden_layers, pattern);
  }

  LRT_TENSOR_RETURN_IF_ERROR(
      text.RequireKeys({"vocab_size", "hidden_size", "intermediate_size",
                        "num_hidden_layers", "num_attention_heads",
                        "num_key_value_heads"}));
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  return config;
}

Config Config::Gemma4_E2B() {
  Config c;
  c.vocab_size = 262144;
  c.hidden_size = 1536;
  c.intermediate_size = 6144;
  c.num_hidden_layers = 35;
  c.rms_norm_eps = 1e-6f;
  c.tie_word_embeddings = true;
  c.final_logit_softcapping = 30.0f;
  c.num_attention_heads = 8;
  c.num_key_value_heads = 1;
  c.num_global_key_value_heads = 1;
  c.head_dim = 256;
  c.global_head_dim = 512;
  c.sliding_window = 512;
  c.attention_k_eq_v = false;
  c.num_kv_shared_layers = 20;
  c.local_rope_theta = 10000.0f;
  c.global_rope_theta = 1000000.0f;
  c.global_partial_rotary_factor = 0.25f;
  c.vocab_size_per_layer_input = 262144;
  c.hidden_size_per_layer_input = 256;
  c.use_double_wide_mlp = true;
  c.enable_moe_block = false;
  c.layer_types = MakePeriodicSchedule(35, /*period=*/5);
  return c;
}

Config Config::Gemma4_E4B() {
  Config c;
  c.vocab_size = 262144;
  c.hidden_size = 2560;
  c.intermediate_size = 10240;
  c.num_hidden_layers = 42;
  c.rms_norm_eps = 1e-6f;
  c.tie_word_embeddings = true;
  c.final_logit_softcapping = 30.0f;
  c.num_attention_heads = 8;
  c.num_key_value_heads = 2;
  c.num_global_key_value_heads = 2;
  c.head_dim = 256;
  c.global_head_dim = 512;
  c.sliding_window = 512;
  c.attention_k_eq_v = false;
  c.num_kv_shared_layers = 18;
  c.local_rope_theta = 10000.0f;
  c.global_rope_theta = 1000000.0f;
  c.global_partial_rotary_factor = 0.25f;
  c.vocab_size_per_layer_input = 262144;
  c.hidden_size_per_layer_input = 256;
  c.use_double_wide_mlp = false;
  c.enable_moe_block = false;
  c.layer_types = MakePeriodicSchedule(42, /*period=*/6);
  return c;
}

Config Config::Gemma4_26B_A4B() {
  Config c;
  c.vocab_size = 262144;
  c.hidden_size = 2816;
  c.intermediate_size = 2112;
  c.num_hidden_layers = 30;
  c.rms_norm_eps = 1e-6f;
  c.tie_word_embeddings = true;
  c.final_logit_softcapping = 30.0f;
  c.num_attention_heads = 16;
  c.num_key_value_heads = 8;
  c.num_global_key_value_heads = 2;
  c.head_dim = 256;
  c.global_head_dim = 512;
  c.sliding_window = 1024;
  c.attention_k_eq_v = true;
  c.num_kv_shared_layers = 0;
  c.local_rope_theta = 10000.0f;
  c.global_rope_theta = 1000000.0f;
  c.global_partial_rotary_factor = 0.25f;
  c.vocab_size_per_layer_input = 262144;
  c.hidden_size_per_layer_input = 0;
  c.use_double_wide_mlp = false;
  c.enable_moe_block = true;
  c.num_experts = 128;
  c.top_k_experts = 8;
  c.moe_intermediate_size = 704;
  c.layer_types = MakePeriodicSchedule(30, /*period=*/6);
  return c;
}

Config Config::Gemma4_31B() {
  Config c;
  c.vocab_size = 262144;
  c.hidden_size = 5376;
  c.intermediate_size = 21504;
  c.num_hidden_layers = 60;
  c.rms_norm_eps = 1e-6f;
  c.tie_word_embeddings = true;
  c.final_logit_softcapping = 30.0f;
  c.num_attention_heads = 32;
  c.num_key_value_heads = 16;
  c.num_global_key_value_heads = 4;
  c.head_dim = 256;
  c.global_head_dim = 512;
  c.sliding_window = 1024;
  c.attention_k_eq_v = true;
  c.num_kv_shared_layers = 0;
  c.local_rope_theta = 10000.0f;
  c.global_rope_theta = 1000000.0f;
  c.global_partial_rotary_factor = 0.25f;
  c.vocab_size_per_layer_input = 262144;
  c.hidden_size_per_layer_input = 0;
  c.use_double_wide_mlp = false;
  c.enable_moe_block = false;
  c.layer_types = MakePeriodicSchedule(60, /*period=*/6);
  return c;
}

}  // namespace litert::tensor::models::gemma4
