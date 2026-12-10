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

#include "tensor/models/qwen3/qwen3_config.h"

#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/hf_config.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3 {
namespace {

using ::litert::tensor::models::common::HfConfigReader;

// RoPE scaling (e.g. YaRN for 128K contexts) is not implemented: accepts a
// missing or `null` `rope_scaling` and a "default" `rope_type` in either
// `rope_scaling` or `rope_parameters` (transformers >= 4.57).
absl::Status CheckDefaultRope(const HfConfigReader& text) {
  for (absl::string_view key : {"rope_scaling", "rope_parameters"}) {
    // `Object` fails for non-objects such as `null`.
    absl::StatusOr<HfConfigReader> rope = text.Object(key);
    if (!rope.ok()) continue;
    std::string rope_type = "default";
    LRT_TENSOR_RETURN_IF_ERROR(rope->Read("type", &rope_type));
    LRT_TENSOR_RETURN_IF_ERROR(rope->Read("rope_type", &rope_type));
    if (rope_type != "default") {
      return absl::UnimplementedError(absl::StrCat(
          "RoPE scaling '", rope_type, "' (", key, ") is not supported"));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status Config::Validate() const {
  if (vocab_size <= 0 || hidden_size <= 0 || intermediate_size <= 0 ||
      num_hidden_layers <= 0) {
    return absl::InvalidArgumentError(
        "vocab_size, hidden_size, intermediate_size and num_hidden_layers "
        "must be positive");
  }
  if (num_attention_heads <= 0 || num_key_value_heads <= 0 ||
      num_attention_heads % num_key_value_heads != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_attention_heads (", num_attention_heads,
                     ") must be a positive multiple of num_key_value_heads (",
                     num_key_value_heads, ")"));
  }
  if (head_dim <= 0 || head_dim % 2 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "head_dim (", head_dim, ") must be positive and even for RoPE"));
  }
  if (!(rms_norm_eps > 0.0f)) {
    return absl::InvalidArgumentError("rms_norm_eps must be positive");
  }
  if (!(rope_theta > 0.0f)) {
    return absl::InvalidArgumentError("rope_theta must be positive");
  }
  return absl::OkStatus();
}

absl::StatusOr<Config> Config::FromHfConfigJson(absl::string_view json) {
  LRT_TENSOR_ASSIGN_OR_RETURN(HfConfigReader reader,
                              HfConfigReader::Parse(json));
  // A wrong `model_type` is rejected up front; a missing one only after the
  // fields parsed, so malformed fields get the more specific error.
  constexpr absl::string_view kModelTypes[] = {"qwen3"};
  LRT_TENSOR_RETURN_IF_ERROR(
      reader.ExpectModelType(kModelTypes, /*required=*/false));
  const HfConfigReader text = reader.text();

  Config config;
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
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("max_position_embeddings", &config.max_position_embeddings));
  // `Qwen3Config` derives a missing `head_dim` from the residual width.
  if (text.Has("head_dim")) {
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("head_dim", &config.head_dim));
  } else if (config.num_attention_heads > 0) {
    config.head_dim = config.hidden_size / config.num_attention_heads;
  }
  // `Qwen3Config` defaults to untied embeddings.
  config.tie_word_embeddings = false;
  LRT_TENSOR_RETURN_IF_ERROR(
      reader.root().Read("tie_word_embeddings", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("tie_word_embeddings", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(text.ReadRopeParameters(
      &config.rope_theta, /*partial_rotary_factor=*/nullptr));
  LRT_TENSOR_RETURN_IF_ERROR(CheckDefaultRope(text));

  // Features of `Qwen3Config` that no released dense checkpoint enables and
  // the graph does not implement.
  bool attention_bias = false;
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("attention_bias", &attention_bias));
  if (attention_bias) {
    return absl::UnimplementedError("attention_bias=true is not supported");
  }
  bool use_sliding_window = false;
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("use_sliding_window", &use_sliding_window));
  if (use_sliding_window) {
    return absl::UnimplementedError("use_sliding_window=true is not supported");
  }
  std::string hidden_act = "silu";
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("hidden_act", &hidden_act));
  if (hidden_act != "silu") {
    return absl::UnimplementedError(
        absl::StrCat("hidden_act '", hidden_act, "' is not supported"));
  }
  if (text.Has("layer_types")) {
    std::vector<std::string> layer_types;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("layer_types", &layer_types));
    for (const std::string& layer_type : layer_types) {
      if (layer_type != "full_attention") {
        return absl::UnimplementedError(
            absl::StrCat("unsupported layer type '", layer_type, "'"));
      }
    }
    if (static_cast<int>(layer_types.size()) != config.num_hidden_layers) {
      return absl::InvalidArgumentError(
          absl::StrCat("layer_types has ", layer_types.size(), " entries but ",
                       "num_hidden_layers is ", config.num_hidden_layers));
    }
  }

  LRT_TENSOR_RETURN_IF_ERROR(reader.ExpectModelType(kModelTypes));
  LRT_TENSOR_RETURN_IF_ERROR(text.RequireKeys(
      {"vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
       "num_attention_heads", "num_key_value_heads"}));
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  return config;
}

Config Config::Qwen3_0_6B() {
  return Config();  // The field defaults are the 0.6B values.
}

Config Config::Qwen3_1_7B() {
  Config config;
  config.hidden_size = 2048;
  config.intermediate_size = 6144;
  return config;
}

Config Config::Qwen3_4B() {
  Config config;
  config.hidden_size = 2560;
  config.intermediate_size = 9728;
  config.num_hidden_layers = 36;
  config.num_attention_heads = 32;
  return config;
}

Config Config::Qwen3_8B() {
  Config config;
  config.hidden_size = 4096;
  config.intermediate_size = 12288;
  config.num_hidden_layers = 36;
  config.num_attention_heads = 32;
  config.tie_word_embeddings = false;
  return config;
}

}  // namespace litert::tensor::models::qwen3
