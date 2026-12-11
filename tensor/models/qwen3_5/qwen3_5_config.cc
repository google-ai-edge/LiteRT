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

#include "tensor/models/qwen3_5/qwen3_5_config.h"

#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/hf_config.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3_5 {
namespace {

constexpr absl::string_view kLinearAttention = "linear_attention";
constexpr absl::string_view kFullAttention = "full_attention";
constexpr int kDefaultFullAttentionInterval = 4;

}  // namespace

absl::string_view LayerTypeName(LayerType type) {
  switch (type) {
    case LayerType::kLinearAttention:
      return kLinearAttention;
    case LayerType::kFullAttention:
      return kFullAttention;
  }
  return "unknown";
}

LayerType Config::GetLayerType(int layer_idx) const {
  if (!layer_types.empty()) return layer_types[layer_idx];
  return (layer_idx + 1) % kDefaultFullAttentionInterval == 0
             ? LayerType::kFullAttention
             : LayerType::kLinearAttention;
}

int Config::NumLayersOfType(LayerType type) const {
  int count = 0;
  for (int i = 0; i < num_hidden_layers; ++i) {
    if (GetLayerType(i) == type) ++count;
  }
  return count;
}

absl::Status Config::Validate() const {
  if (num_hidden_layers <= 0 || hidden_size <= 0 || vocab_size <= 0) {
    return absl::InvalidArgumentError(
        "num_hidden_layers, hidden_size and vocab_size must be positive");
  }
  if (!layer_types.empty() &&
      static_cast<int>(layer_types.size()) != num_hidden_layers) {
    return absl::InvalidArgumentError(
        absl::StrCat("layer_types has ", layer_types.size(), " entries but ",
                     "num_hidden_layers is ", num_hidden_layers));
  }
  if (num_key_value_heads <= 0 ||
      num_attention_heads % num_key_value_heads != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_attention_heads (", num_attention_heads,
                     ") must be a multiple of num_key_value_heads (",
                     num_key_value_heads, ")"));
  }
  if (RotaryDim() <= 0 || RotaryDim() % 2 != 0 || RotaryDim() > head_dim) {
    return absl::InvalidArgumentError(absl::StrCat(
        "partial_rotary_factor ", partial_rotary_factor, " with head_dim ",
        head_dim, " gives a rotary dim of ", RotaryDim(),
        "; it must be a positive even number not larger than head_dim"));
  }
  if (linear_num_key_heads <= 0 ||
      linear_num_value_heads % linear_num_key_heads != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("linear_num_value_heads (", linear_num_value_heads,
                     ") must be a multiple of linear_num_key_heads (",
                     linear_num_key_heads, ")"));
  }
  if (linear_conv_kernel_dim <= 0) {
    return absl::InvalidArgumentError(
        "linear_conv_kernel_dim must be positive");
  }
  return absl::OkStatus();
}

absl::StatusOr<Config> Config::FromHfConfigJson(absl::string_view json) {
  using common::HfConfigReader;
  LRT_TENSOR_ASSIGN_OR_RETURN(HfConfigReader reader,
                              HfConfigReader::Parse(json));
  // A wrong `model_type` is rejected up front; a missing one only after the
  // fields parsed, so malformed fields get the more specific error.
  constexpr absl::string_view kModelTypes[] = {"qwen3_5", "qwen3_5_text"};
  LRT_TENSOR_RETURN_IF_ERROR(
      reader.ExpectModelType(kModelTypes, /*required=*/false));
  // Multimodal checkpoints nest the decoder under `text_config`.
  const HfConfigReader text = reader.text();

  Config config;
  config.layer_types.clear();
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("vocab_size", &config.vocab_size));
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
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("head_dim", &config.head_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("attn_output_gate", &config.attn_output_gate));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("linear_num_key_heads", &config.linear_num_key_heads));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("linear_num_value_heads", &config.linear_num_value_heads));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("linear_key_head_dim", &config.linear_key_head_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("linear_value_head_dim", &config.linear_value_head_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("linear_conv_kernel_dim", &config.linear_conv_kernel_dim));

  // `tie_word_embeddings` lives on the root for multimodal checkpoints and on
  // the text config for bare ones; the text config wins when both exist.
  LRT_TENSOR_RETURN_IF_ERROR(
      reader.root().Read("tie_word_embeddings", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("tie_word_embeddings", &config.tie_word_embeddings));

  // RoPE: `rope_parameters` (transformers >= 4.57) or the legacy flat fields.
  LRT_TENSOR_RETURN_IF_ERROR(text.ReadRopeParameters(
      &config.rope_theta, &config.partial_rotary_factor));

  // Layer schedule.
  if (text.Has("layer_types")) {
    std::vector<std::string> names;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("layer_types", &names));
    config.layer_types.reserve(names.size());
    for (const std::string& name : names) {
      if (name == kLinearAttention) {
        config.layer_types.push_back(LayerType::kLinearAttention);
      } else if (name == kFullAttention) {
        config.layer_types.push_back(LayerType::kFullAttention);
      } else {
        return absl::UnimplementedError(
            absl::StrCat("unsupported layer type '", name, "'"));
      }
    }
  } else {
    int interval = kDefaultFullAttentionInterval;
    LRT_TENSOR_RETURN_IF_ERROR(
        text.Read("full_attention_interval", &interval));
    config.layer_types.reserve(config.num_hidden_layers);
    for (int i = 0; i < config.num_hidden_layers; ++i) {
      config.layer_types.push_back((i + 1) % interval == 0
                                       ? LayerType::kFullAttention
                                       : LayerType::kLinearAttention);
    }
  }

  LRT_TENSOR_RETURN_IF_ERROR(reader.ExpectModelType(kModelTypes));
  LRT_TENSOR_RETURN_IF_ERROR(text.RequireKeys(
      {"vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
       "num_attention_heads", "num_key_value_heads"}));
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  return config;
}

namespace {

std::vector<LayerType> MakeDefaultHybridSchedule(int num_layers) {
  std::vector<LayerType> schedule;
  schedule.reserve(num_layers);
  for (int i = 0; i < num_layers; ++i) {
    schedule.push_back((i + 1) % kDefaultFullAttentionInterval == 0
                           ? LayerType::kFullAttention
                           : LayerType::kLinearAttention);
  }
  return schedule;
}

}  // namespace

// Static presets for hermetic tests and `--synthetic` benchmark runs without a
// checkpoint on disk; real safetensors/GGUF runs parse `config.json` via
// `Config::FromHfConfigJson`.
Config Config::Qwen3_5_0_8B() {
  Config config;  // The field defaults are the 0.8B values.
  config.layer_types = MakeDefaultHybridSchedule(config.num_hidden_layers);
  return config;
}

Config Config::Qwen3_5_2B() {
  Config config;
  config.hidden_size = 2048;
  config.intermediate_size = 6144;
  config.num_hidden_layers = 24;
  config.tie_word_embeddings = true;
  config.num_attention_heads = 8;
  config.num_key_value_heads = 2;
  config.linear_num_key_heads = 16;
  config.linear_num_value_heads = 16;
  config.layer_types = MakeDefaultHybridSchedule(config.num_hidden_layers);
  return config;
}

Config Config::Qwen3_5_4B() {
  Config config;
  config.hidden_size = 2560;
  config.intermediate_size = 9216;
  config.num_hidden_layers = 32;
  config.tie_word_embeddings = true;
  config.num_attention_heads = 16;
  config.num_key_value_heads = 4;
  config.linear_num_key_heads = 16;
  config.linear_num_value_heads = 32;
  config.layer_types = MakeDefaultHybridSchedule(config.num_hidden_layers);
  return config;
}

Config Config::Qwen3_5_9B() {
  Config config;
  config.hidden_size = 4096;
  config.intermediate_size = 12288;
  config.num_hidden_layers = 32;
  config.tie_word_embeddings = false;
  config.num_attention_heads = 16;
  config.num_key_value_heads = 4;
  config.linear_num_key_heads = 16;
  config.linear_num_value_heads = 32;
  config.layer_types = MakeDefaultHybridSchedule(config.num_hidden_layers);
  return config;
}

Config Config::Qwen3_5_27B() {
  Config config;
  config.hidden_size = 5120;
  config.intermediate_size = 17408;
  config.num_hidden_layers = 64;
  config.tie_word_embeddings = false;
  config.num_attention_heads = 24;
  config.num_key_value_heads = 4;
  config.linear_num_key_heads = 16;
  config.linear_num_value_heads = 48;
  config.layer_types = MakeDefaultHybridSchedule(config.num_hidden_layers);
  return config;
}

}  // namespace litert::tensor::models::qwen3_5
