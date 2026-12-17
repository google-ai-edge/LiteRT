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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_CONFIG_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::examples::gemma4 {

enum class ModelVariant { kE2B, kE4B, k31B };

inline bool AbslParseFlag(absl::string_view text, ModelVariant* model_variant,
                          std::string* error) {
  if (text == "e2b" || text == "E2B") {
    *model_variant = ModelVariant::kE2B;
    return true;
  }
  if (text == "e4b" || text == "E4B") {
    *model_variant = ModelVariant::kE4B;
    return true;
  }
  if (text == "31b" || text == "31B") {
    *model_variant = ModelVariant::k31B;
    return true;
  }
  *error = "unknown value for ModelVariant enum (expected e2b, e4b or 31b)";
  return false;
}

inline std::string AbslUnparseFlag(ModelVariant model_variant) {
  switch (model_variant) {
    case ModelVariant::kE2B:
      return "E2B";
    case ModelVariant::kE4B:
      return "E4B";
    case ModelVariant::k31B:
      return "31B";
  }
  return "<unknown model variant>";
}

// Configuration parameters for the Gemma 4 model.
struct Config {
  int vocab_size;
  int embed_dim;
  int hidden_dim;
  int head_dim;
  int num_heads;
  int num_kv_heads;
  int num_layers;
  float final_logit_softcap;
  float rms_norm_eps;
  std::optional<float> attn_logits_soft_cap;
  int sliding_window_size;
  int global_key_size;
  bool use_post_attn_norm;
  bool use_post_ffw_norm;
  int per_layer_input_dim;

  // RoPE parameters
  float local_base_frequency;
  float global_base_frequency;
  float global_rope_proportion;
  float local_rope_proportion;

  // KV cache sharing
  float frac_shared_layers;
  bool share_global;
  bool share_local;

  // Attention pattern
  int attention_pattern_size;

  // Whether the MLP of the KV shared layers is twice as wide
  // (`2 * hidden_dim`), see `LayerHiddenDim`.
  bool use_double_wide_mlp = false;

  // Number of KV heads of the global layers, or 0 when they have
  // `num_kv_heads` like the local layers. See `LayerNumKvHeads`.
  int num_global_kv_heads = 0;

  // Whether the global layers reuse their K projection as V (they have no V
  // projection). See `LayerUsesKAsV`.
  bool attention_k_eq_v = false;

  // Number of tokens that have per-layer embeddings, or 0 for all of them.
  // See `PerLayerInputToken`.
  int vocab_size_per_layer_input = 0;

  // Whether the chat template opens the model turn with an empty thought
  // channel, like the ones of the 26B-A4B and 31B models.
  bool empty_thought_channel = false;

  // Whether the LM head is the token embedding table. Checkpoints with an
  // untied LM head hold "lm_head.weight".
  bool tie_word_embeddings = true;

  enum class LayerType { kGlobal, kLocalSliding };

  // Every `attention_pattern_size`-th layer is global and the others are
  // local, except for the last layer, which is always global.
  LayerType GetLayerType(size_t layer_idx) const {
    if (attention_pattern_size <= 0 ||
        (num_layers > 0 && layer_idx == static_cast<size_t>(num_layers - 1))) {
      return LayerType::kGlobal;
    }
    return (layer_idx + 1) % attention_pattern_size ? LayerType::kLocalSliding
                                                    : LayerType::kGlobal;
  }

  // Returns the number of last layers that reuse the K/V of an earlier layer
  // (for the layer types that `share_global` and `share_local` enable).
  int NumKvSharedLayers() const {
    // Also handles NaN, which `std::lround` can't round.
    if (num_layers <= 0 || !(frac_shared_layers > 0.0f)) {
      return 0;
    }
    if (frac_shared_layers >= 1.0f) {
      return num_layers;
    }
    return std::clamp(
        static_cast<int>(std::lround(static_cast<double>(frac_shared_layers) *
                                     num_layers)),
        0, num_layers);
  }

  // Returns the width of the MLP of layer `layer_idx`.
  int LayerHiddenDim(size_t layer_idx) const {
    const int num_shared = NumKvSharedLayers();
    const bool is_kv_shared_layer =
        num_shared > 0 && layer_idx < static_cast<size_t>(num_layers) &&
        layer_idx >= static_cast<size_t>(num_layers - num_shared);
    return use_double_wide_mlp && is_kv_shared_layer ? 2 * hidden_dim
                                                     : hidden_dim;
  }

  // Returns the head size of layer `layer_idx`.
  int LayerHeadDim(size_t layer_idx) const {
    return GetLayerType(layer_idx) == LayerType::kGlobal ? global_key_size
                                                         : head_dim;
  }

  // Returns the number of KV heads of layer `layer_idx`.
  int LayerNumKvHeads(size_t layer_idx) const {
    return GetLayerType(layer_idx) == LayerType::kGlobal &&
                   num_global_kv_heads > 0
               ? num_global_kv_heads
               : num_kv_heads;
  }

  // Returns true if layer `layer_idx` uses its K projection as V: V is then the
  // K projection before the K norm and RoPE.
  bool LayerUsesKAsV(size_t layer_idx) const {
    return attention_k_eq_v &&
           GetLayerType(layer_idx) == LayerType::kGlobal;
  }

  // Returns the token whose per-layer embeddings `token` uses: the tokens past
  // `vocab_size_per_layer_input` use the ones of token 0.
  int32_t PerLayerInputToken(int32_t token) const {
    return vocab_size_per_layer_input > 0 &&
                   token >= vocab_size_per_layer_input
               ? 0
               : token;
  }

  // Returns the maximum number of past tokens that layer `layer_idx` attends
  // to, or 0 when it attends to all of them.
  //
  // A local sliding window layer attends to `sliding_window_size` keys: the
  // current token and the last `sliding_window_size - 1` ones.
  int KvCacheWindow(size_t layer_idx) const {
    if (GetLayerType(layer_idx) == LayerType::kLocalSliding &&
        sliding_window_size > 1) {
      return sliding_window_size - 1;
    }
    return 0;
  }

  // Returns the number of past tokens that layer `layer_idx` attends to after
  // `cache_len` tokens.
  int KvCacheLen(size_t layer_idx, int cache_len) const {
    return GetLayerType(layer_idx) == LayerType::kLocalSliding
               ? SlidingWindowKvCacheLen(cache_len)
               : cache_len;
  }

  // Returns the number of past tokens that the local sliding window layers
  // attend to after `cache_len` tokens.
  int SlidingWindowKvCacheLen(int cache_len) const {
    return sliding_window_size > 1
               ? std::min(cache_len, sliding_window_size - 1)
               : cache_len;
  }

  static Config E4B() {
    Config c;
    c.vocab_size = 262144;
    c.embed_dim = 2560;
    c.hidden_dim = 10240;
    c.head_dim = 256;
    c.num_heads = 8;
    c.num_kv_heads = 2;
    c.num_layers = 42;
    c.final_logit_softcap = 30.0f;
    c.rms_norm_eps = 1e-6f;
    c.attn_logits_soft_cap = std::nullopt;
    c.sliding_window_size = 512;
    c.global_key_size = 512;
    c.use_post_attn_norm = true;
    c.use_post_ffw_norm = true;
    c.per_layer_input_dim = 256;
    c.local_base_frequency = 10000.0f;
    c.global_base_frequency = 1000000.0f;
    c.global_rope_proportion = 0.25f;
    c.local_rope_proportion = 1.0f;
    c.frac_shared_layers = 18.0f / 42.0f;
    c.share_global = true;
    c.share_local = true;
    c.attention_pattern_size = 6;  // 5 local, 1 global for E4B
    return c;
  }

  static Config E2B() {
    Config c;
    c.vocab_size = 262144;
    c.embed_dim = 1536;
    c.hidden_dim = 6144;
    c.head_dim = 256;
    c.num_heads = 8;
    c.num_kv_heads = 1;
    c.num_layers = 35;
    c.final_logit_softcap = 30.0f;
    c.rms_norm_eps = 1e-6f;
    c.attn_logits_soft_cap = std::nullopt;
    c.sliding_window_size = 512;
    c.global_key_size = 512;
    c.use_post_attn_norm = true;
    c.use_post_ffw_norm = true;
    c.per_layer_input_dim = 256;
    c.local_base_frequency = 10000.0f;
    c.global_base_frequency = 1000000.0f;
    c.global_rope_proportion = 0.25f;
    c.local_rope_proportion = 1.0f;
    c.frac_shared_layers = 20.0f / 35.0f;
    c.share_global = true;
    c.share_local = true;
    c.attention_pattern_size = 5;  // 4 local, 1 global for E2B
    // The MLP of the 20 KV shared layers is 12288 wide.
    c.use_double_wide_mlp = true;
    return c;
  }

  // Gemma 4 31B (dense).
  static Config Dense31B() {
    Config c;
    c.vocab_size = 262144;
    c.embed_dim = 5376;
    c.hidden_dim = 21504;
    c.head_dim = 256;
    c.num_heads = 32;
    c.num_kv_heads = 16;
    c.num_layers = 60;
    c.final_logit_softcap = 30.0f;
    c.rms_norm_eps = 1e-6f;
    c.attn_logits_soft_cap = std::nullopt;
    c.sliding_window_size = 1024;
    c.global_key_size = 512;
    c.use_post_attn_norm = true;
    c.use_post_ffw_norm = true;
    c.per_layer_input_dim = 0;
    c.local_base_frequency = 10000.0f;
    c.global_base_frequency = 1000000.0f;
    c.global_rope_proportion = 0.25f;
    c.local_rope_proportion = 1.0f;
    c.frac_shared_layers = 0.0f;
    c.share_global = true;
    c.share_local = true;
    c.attention_pattern_size = 6;  // 5 local, 1 global for 31B
    c.num_global_kv_heads = 4;
    c.attention_k_eq_v = true;
    c.empty_thought_channel = true;
    return c;
  }

  static Config From(ModelVariant variant) {
    switch (variant) {
      case ModelVariant::kE2B:
        return E2B();
      case ModelVariant::kE4B:
        return E4B();
      case ModelVariant::k31B:
        return Dense31B();
    }
    return {};
  }

  // Parses a HuggingFace Gemma 4 `config.json`: either a text config or a
  // multimodal config that nests it under "text_config".
  //
  // The local/global layer schedule must be periodic (`attention_pattern_size`)
  // apart from the last layer, which is always global.
  static absl::StatusOr<Config> FromHfConfigJson(absl::string_view json);

  // Reads and parses the HuggingFace `config.json` at `path`. Returns a
  // `NotFoundError` if there is no such file.
  static absl::StatusOr<Config> FromHfConfigFile(const std::string& path);
};

template <class Sink>
void AbslStringify(Sink& sink, Config::LayerType layer_type) {
  switch (layer_type) {
    case Config::LayerType::kGlobal:
      sink.Append("global");
      break;
    case Config::LayerType::kLocalSliding:
      sink.Append("sliding");
      break;
  }
}

}  // namespace litert::tensor::examples::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_CONFIG_H_
