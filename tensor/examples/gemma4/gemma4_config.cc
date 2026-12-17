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

#include "tensor/examples/gemma4/gemma4_config.h"

#include <cmath>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/minijson.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::examples::gemma4 {
namespace {

constexpr absl::string_view kSlidingAttention = "sliding_attention";
constexpr absl::string_view kFullAttention = "full_attention";

// Read-only view of a JSON object of a HuggingFace config.
//
// Absent keys and `null` values leave the outputs untouched, so that they keep
// their defaults. Use `IsNull` where `null` means something else.
class JsonObject {
 public:
  // An empty object.
  JsonObject() = default;

  // The object held by `value`, which must hold an object.
  explicit JsonObject(std::shared_ptr<const minijson::value> value)
      : value_(std::move(value)), object_(value_->as<minijson::object>()) {}

  bool Has(absl::string_view key) const {
    return Find(key, /*holder=*/nullptr);
  }

  // Returns true if `key` is present and explicitly `null`.
  bool IsNull(absl::string_view key) const {
    minijson::value value;
    return object_ != nullptr && object_->at(std::string(key), &value) &&
           value.is<minijson::null_t>();
  }

  // Returns the object at `key`, which is empty if `key` is absent.
  absl::StatusOr<JsonObject> Object(absl::string_view key) const {
    auto value = std::make_shared<minijson::value>();
    if (!Find(key, value.get())) {
      return JsonObject();
    }
    if (value->as<minijson::object>() == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("config.json: \"", key, "\" isn't an object."));
    }
    return JsonObject(std::move(value));
  }

  template <class T>
  absl::Status Read(absl::string_view key, T* out) const {
    minijson::value value;
    if (!Find(key, &value)) {
      return absl::OkStatus();
    }
    if constexpr (std::is_same_v<T, bool>) {
      if (const minijson::boolean* b = value.as<minijson::boolean>()) {
        *out = *b;
        return absl::OkStatus();
      }
    } else if constexpr (std::is_same_v<T, std::string>) {
      if (const minijson::string* str = value.as<minijson::string>()) {
        *out = *str;
        return absl::OkStatus();
      }
    } else {
      if (const minijson::number* number = value.as<minijson::number>()) {
        // Casting a double that `T` can't represent is undefined behavior.
        const double x = *number;
        bool representable = std::isfinite(x);
        if constexpr (std::is_integral_v<T>) {
          representable =
              representable && std::trunc(x) == x &&
              x >= static_cast<double>(std::numeric_limits<T>::min()) &&
              x <= static_cast<double>(std::numeric_limits<T>::max());
        } else {
          representable = representable &&
                          std::fabs(x) <= static_cast<double>(
                                              std::numeric_limits<T>::max());
        }
        if (!representable) {
          return absl::InvalidArgumentError(absl::StrCat(
              "config.json: \"", key, "\" (", x, ") is out of range",
              std::is_integral_v<T> ? " or isn't an integer." : "."));
        }
        *out = static_cast<T>(x);
        return absl::OkStatus();
      }
    }
    return absl::InvalidArgumentError(
        absl::StrCat("config.json: \"", key, "\" has an unexpected type."));
  }

  absl::Status Read(absl::string_view key,
                    std::vector<std::string>* out) const {
    minijson::value value;
    if (!Find(key, &value)) {
      return absl::OkStatus();
    }
    const minijson::array* array = value.as<minijson::array>();
    if (array == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("config.json: \"", key, "\" isn't an array."));
    }
    out->clear();
    for (const minijson::value& item : *array) {
      const minijson::string* str = item.as<minijson::string>();
      if (str == nullptr) {
        return absl::InvalidArgumentError(absl::StrCat(
            "config.json: \"", key, "\" isn't an array of strings."));
      }
      out->push_back(*str);
    }
    return absl::OkStatus();
  }

  absl::Status Require(absl::string_view key) const {
    if (!Has(key)) {
      return absl::InvalidArgumentError(
          absl::StrCat("config.json: \"", key, "\" is missing."));
    }
    return absl::OkStatus();
  }

 private:
  // Returns true if `key` holds a non-null value, which is copied to `holder`
  // if it isn't null.
  bool Find(absl::string_view key, minijson::value* holder) const {
    if (object_ == nullptr) {
      return false;
    }
    minijson::value value;
    if (!object_->at(std::string(key), &value) ||
        value.is<minijson::null_t>()) {
      return false;
    }
    if (holder != nullptr) {
      *holder = value;
    }
    return true;
  }

  // Owns the object.
  std::shared_ptr<const minijson::value> value_;
  const minijson::object* object_ = nullptr;
};

// Sets `config.attention_pattern_size` from the HuggingFace `layer_types`.
absl::Status SetAttentionPattern(const std::vector<std::string>& layer_types,
                                 Config& config) {
  if (static_cast<int>(layer_types.size()) != config.num_layers) {
    return absl::InvalidArgumentError(absl::StrCat(
        "config.json: \"layer_types\" holds ", layer_types.size(),
        " layers but \"num_hidden_layers\" is ", config.num_layers, "."));
  }
  for (const std::string& layer_type : layer_types) {
    if (layer_type != kSlidingAttention && layer_type != kFullAttention) {
      return absl::UnimplementedError(absl::StrCat(
          "config.json: unsupported layer type \"", layer_type, "\"."));
    }
  }
  int pattern = config.num_layers;
  for (int i = 0; i < config.num_layers; ++i) {
    if (layer_types[i] == kFullAttention) {
      pattern = i + 1;
      break;
    }
  }
  config.attention_pattern_size = pattern;
  // The last layer is always global, whatever `layer_types` says.
  for (int i = 0; i + 1 < config.num_layers; ++i) {
    const bool is_global = layer_types[i] == kFullAttention;
    if (is_global !=
        (config.GetLayerType(i) == Config::LayerType::kGlobal)) {
      return absl::UnimplementedError(absl::StrCat(
          "config.json: \"layer_types\" must have a full attention layer "
          "every ",
          pattern, " layers, which layer ", i, " breaks."));
    }
  }
  return absl::OkStatus();
}

absl::Status ReadRopeParameters(const JsonObject& text, Config& config) {
  if (!text.Has("rope_parameters")) {
    // HF Gemma4TextConfig's default: proportional RoPE on a quarter of the
    // global heads, with the default base frequencies.
    config.global_rope_proportion = 0.25f;
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const JsonObject rope,
                              text.Object("rope_parameters"));
  LRT_TENSOR_ASSIGN_OR_RETURN(const JsonObject local_rope,
                              rope.Object(kSlidingAttention));
  LRT_TENSOR_ASSIGN_OR_RETURN(const JsonObject global_rope,
                              rope.Object(kFullAttention));

  std::string local_type = "default";
  LRT_TENSOR_RETURN_IF_ERROR(local_rope.Read("rope_type", &local_type));
  std::string global_type = "proportional";
  LRT_TENSOR_RETURN_IF_ERROR(global_rope.Read("rope_type", &global_type));
  if (local_type != "default" ||
      (global_type != "proportional" && global_type != "default")) {
    return absl::UnimplementedError(absl::StrCat(
        "config.json: unsupported rope_type \"", local_type,
        "\" (sliding attention) or \"", global_type, "\" (full attention)."));
  }

  // HF's default RoPE rotates the whole head and ignores
  // "partial_rotary_factor" and "factor": only proportional RoPE reads them.
  LRT_TENSOR_RETURN_IF_ERROR(
      local_rope.Read("rope_theta", &config.local_base_frequency));
  LRT_TENSOR_RETURN_IF_ERROR(
      global_rope.Read("rope_theta", &config.global_base_frequency));
  if (global_type == "proportional") {
    LRT_TENSOR_RETURN_IF_ERROR(global_rope.Read(
        "partial_rotary_factor", &config.global_rope_proportion));
    float factor = 1.0f;
    LRT_TENSOR_RETURN_IF_ERROR(global_rope.Read("factor", &factor));
    if (factor != 1.0f) {
      return absl::UnimplementedError(absl::StrCat(
          "config.json: unsupported RoPE scaling factor ", factor, "."));
    }
  }
  return absl::OkStatus();
}

// Deepest nesting of arrays and objects that `FromHfConfigJson` accepts.
// minijson parses and destroys values recursively, without a limit of its own.
// Real configs nest 3 levels.
constexpr int kMaxConfigJsonDepth = 64;

// Largest config.json that `FromHfConfigFile` reads. Real ones are a few KiB.
constexpr std::streamsize kMaxConfigJsonBytes = std::streamsize{16} << 20;

// Returns true if `json` nests arrays and objects deeper than `max_depth`
// levels, ignoring the brackets in strings.
bool NestsDeeperThan(const absl::string_view json, const int max_depth) {
  int depth = 0;
  bool in_string = false;
  for (auto it = json.begin(); it != json.end(); ++it) {
    const char c = *it;
    if (in_string) {
      if (c == '\\') {
        // Skips the escaped character.
        if (++it == json.end()) {
          break;
        }
      } else if (c == '"') {
        in_string = false;
      }
    } else if (c == '"') {
      in_string = true;
    } else if (c == '[' || c == '{') {
      if (++depth > max_depth) {
        return true;
      }
    } else if ((c == ']' || c == '}') && depth > 0) {
      --depth;
    }
  }
  return false;
}

absl::Status Validate(const Config& config) {
  if (config.vocab_size <= 0 || config.embed_dim <= 0 ||
      config.hidden_dim <= 0 || config.num_layers <= 0) {
    return absl::InvalidArgumentError(
        "config.json: vocab_size, hidden_size, intermediate_size and "
        "num_hidden_layers must be positive.");
  }
  for (const int num_kv_heads :
       {config.num_kv_heads, config.num_global_kv_heads > 0
                                 ? config.num_global_kv_heads
                                 : config.num_kv_heads}) {
    if (config.num_heads <= 0 || num_kv_heads <= 0 ||
        config.num_heads % num_kv_heads != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "config.json: num_attention_heads (", config.num_heads,
          ") must be a positive multiple of the number of KV heads (",
          num_kv_heads, ")."));
    }
  }
  if (config.head_dim <= 0 || config.head_dim % 2 != 0 ||
      config.global_key_size <= 0 || config.global_key_size % 2 != 0) {
    return absl::InvalidArgumentError(
        "config.json: head_dim and global_head_dim must be positive and "
        "even.");
  }
  // Written so that NaN fails every check.
  if (!(config.global_rope_proportion > 0.0f &&
        config.global_rope_proportion <= 1.0f) ||
      !(config.local_rope_proportion > 0.0f &&
        config.local_rope_proportion <= 1.0f)) {
    return absl::InvalidArgumentError(
        "config.json: partial_rotary_factor must be in (0, 1].");
  }
  if (config.per_layer_input_dim < 0 || config.vocab_size_per_layer_input < 0 ||
      config.num_global_kv_heads < 0) {
    return absl::InvalidArgumentError(
        "config.json: hidden_size_per_layer_input, vocab_size_per_layer_input "
        "and num_global_key_value_heads can't be negative.");
  }
  // Downstream code computes these products in `int`. The number of KV heads
  // divides `num_heads`, which bounds their products with the head sizes too.
  const struct {
    int a;
    int b;
    absl::string_view name;
  } products[] = {
      {config.num_heads, config.head_dim, "num_attention_heads * head_dim"},
      {config.num_heads, config.global_key_size,
       "num_attention_heads * global_head_dim"},
      {config.num_layers, config.per_layer_input_dim,
       "num_hidden_layers * hidden_size_per_layer_input"},
      {config.use_double_wide_mlp ? 2 : 1, config.hidden_dim,
       "the width of the double wide MLP (2 * intermediate_size)"},
  };
  for (const auto& [a, b, name] : products) {
    if (b > 0 && a > std::numeric_limits<int>::max() / b) {
      return absl::InvalidArgumentError(absl::StrCat(
          "config.json: ", name, " (", a, " * ", b, ") overflows int."));
    }
  }
  const auto is_positive = [](float x) { return std::isfinite(x) && x > 0.0f; };
  if (!is_positive(config.rms_norm_eps) ||
      !is_positive(config.local_base_frequency) ||
      !is_positive(config.global_base_frequency) ||
      (config.attn_logits_soft_cap.has_value() &&
       !is_positive(*config.attn_logits_soft_cap))) {
    return absl::InvalidArgumentError(
        "config.json: rms_norm_eps, rope_theta and attn_logit_softcapping must "
        "be positive and finite.");
  }
  if (!(std::isfinite(config.final_logit_softcap) &&
        config.final_logit_softcap >= 0.0f)) {
    return absl::InvalidArgumentError(
        "config.json: final_logit_softcapping must be finite and non-negative "
        "(0 disables it).");
  }
  if (config.sliding_window_size < 0 || config.sliding_window_size == 1) {
    return absl::InvalidArgumentError(
        "config.json: sliding_window must be 0 (disabled) or at least 2.");
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<Config> Config::FromHfConfigJson(absl::string_view json) {
  if (NestsDeeperThan(json, kMaxConfigJsonDepth)) {
    return absl::InvalidArgumentError(
        absl::StrCat("config.json nests arrays and objects deeper than ",
                     kMaxConfigJsonDepth, " levels."));
  }
  const std::string json_str(json);
  const char* json_ptr = json_str.c_str();
  minijson::value root_value;
  if (minijson::parse(json_ptr, root_value) != minijson::no_error) {
    return absl::InvalidArgumentError("config.json isn't valid JSON.");
  }
  if (root_value.as<minijson::object>() == nullptr) {
    return absl::InvalidArgumentError("config.json doesn't hold an object.");
  }
  const JsonObject root(
      std::make_shared<const minijson::value>(std::move(root_value)));
  // Multimodal checkpoints nest the text model config.
  LRT_TENSOR_ASSIGN_OR_RETURN(JsonObject text_config,
                              root.Object("text_config"));
  const JsonObject& text = root.Has("text_config") ? text_config : root;

  for (const absl::string_view key :
       {"vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim"}) {
    LRT_TENSOR_RETURN_IF_ERROR(text.Require(key));
  }

  bool enable_moe_block = false;
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("enable_moe_block", &enable_moe_block));
  if (enable_moe_block) {
    return absl::UnimplementedError(
        "config.json: mixture of experts models aren't supported.");
  }
  bool attention_bias = false;
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("attention_bias", &attention_bias));
  if (attention_bias) {
    return absl::UnimplementedError(
        "config.json: attention_bias isn't supported.");
  }

  // Start from the values that every Gemma 4 model shares and that the HF
  // config may omit (e.g. `global_head_dim`, which defaults to 512).
  Config config = E4B();
  config.attn_logits_soft_cap = std::nullopt;
  // HF disables the final logit soft cap unless the config sets it.
  config.final_logit_softcap = 0.0f;
  config.per_layer_input_dim = 0;
  config.frac_shared_layers = 0.0f;
  config.local_rope_proportion = 1.0f;
  config.global_rope_proportion = 1.0f;

  LRT_TENSOR_RETURN_IF_ERROR(text.Read("vocab_size", &config.vocab_size));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("hidden_size", &config.embed_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("intermediate_size", &config.hidden_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_hidden_layers", &config.num_layers));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_attention_heads", &config.num_heads));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_key_value_heads", &config.num_kv_heads));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("num_global_key_value_heads",
                                       &config.num_global_kv_heads));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("head_dim", &config.head_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("global_head_dim", &config.global_key_size));
  // An absent "sliding_window" keeps HF's default (512), `null` disables it.
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("sliding_window", &config.sliding_window_size));
  if (text.IsNull("sliding_window")) {
    config.sliding_window_size = 0;
  }
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("rms_norm_eps", &config.rms_norm_eps));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("final_logit_softcapping", &config.final_logit_softcap));
  if (text.Has("attn_logit_softcapping")) {
    float soft_cap = 0.0f;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("attn_logit_softcapping", &soft_cap));
    config.attn_logits_soft_cap = soft_cap;
  }
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("hidden_size_per_layer_input",
                                       &config.per_layer_input_dim));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("vocab_size_per_layer_input",
                                       &config.vocab_size_per_layer_input));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("use_double_wide_mlp", &config.use_double_wide_mlp));
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("attention_k_eq_v", &config.attention_k_eq_v));
  // Multimodal checkpoints may say it in both configs: the top-level one
  // describes the whole model, which is what the checkpoint holds.
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("tie_word_embeddings", &config.tie_word_embeddings));
  LRT_TENSOR_RETURN_IF_ERROR(
      root.Read("tie_word_embeddings", &config.tie_word_embeddings));
  int num_kv_shared_layers = 0;
  LRT_TENSOR_RETURN_IF_ERROR(
      text.Read("num_kv_shared_layers", &num_kv_shared_layers));
  if (num_kv_shared_layers < 0 || num_kv_shared_layers >= config.num_layers) {
    return absl::InvalidArgumentError(absl::StrCat(
        "config.json: num_kv_shared_layers (", num_kv_shared_layers,
        ") must be in [0, num_hidden_layers)."));
  }
  if (config.num_layers > 0) {
    config.frac_shared_layers =
        static_cast<float>(num_kv_shared_layers) / config.num_layers;
  }
  LRT_TENSOR_RETURN_IF_ERROR(ReadRopeParameters(text, config));
  // config.json doesn't describe the chat template. Heuristic: the models
  // without per-layer inputs (26B-A4B and 31B) are the ones whose template
  // opens the model turn with an empty thought channel. Presets set it
  // explicitly.
  config.empty_thought_channel = config.per_layer_input_dim == 0;

  if (text.Has("layer_types")) {
    std::vector<std::string> layer_types;
    LRT_TENSOR_RETURN_IF_ERROR(text.Read("layer_types", &layer_types));
    LRT_TENSOR_RETURN_IF_ERROR(SetAttentionPattern(layer_types, config));
  } else {
    config.attention_pattern_size = 6;
    LRT_TENSOR_RETURN_IF_ERROR(
        text.Read("sliding_window_pattern", &config.attention_pattern_size));
    if (config.attention_pattern_size <= 0) {
      return absl::InvalidArgumentError(
          "config.json: sliding_window_pattern must be positive.");
    }
  }

  LRT_TENSOR_RETURN_IF_ERROR(Validate(config));
  return config;
}

absl::StatusOr<Config> Config::FromHfConfigFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return absl::NotFoundError(absl::StrCat("Can't open ", path));
  }
  // Reads by chunks, which also bounds what pipes and devices can return.
  std::string contents;
  char buffer[1 << 16];
  while (file.read(buffer, sizeof(buffer)) || file.gcount() > 0) {
    if (file.gcount() >
        kMaxConfigJsonBytes - static_cast<std::streamsize>(contents.size())) {
      return absl::InvalidArgumentError(absl::StrCat(
          path, " is larger than ", kMaxConfigJsonBytes, " bytes."));
    }
    contents.append(buffer, static_cast<std::string::size_type>(file.gcount()));
  }
  if (file.bad()) {
    return absl::DataLossError(absl::StrCat("Can't read ", path));
  }
  absl::StatusOr<Config> config = FromHfConfigJson(contents);
  if (!config.ok()) {
    return absl::Status(config.status().code(),
                        absl::StrCat(path, ": ", config.status().message()));
  }
  return config;
}

}  // namespace litert::tensor::examples::gemma4
