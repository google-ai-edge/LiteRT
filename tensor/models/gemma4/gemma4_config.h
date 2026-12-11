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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_CONFIG_H_

#include <optional>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::models::gemma4 {

// Type of a decoder layer in the hybrid Gemma 4 attention schedule.
enum class LayerType {
  // Local attention (`"sliding_attention"` in `config.json`), with head width
  // `head_dim`, `num_key_value_heads` KV heads, window `sliding_window`, and
  // full rotate-half RoPE at `local_rope_theta`.
  kLocalAttention,
  // Global full-context causal attention (`"full_attention"` in `config.json`),
  // with head width `global_head_dim`, `LayerNumKvHeads(l)` KV heads, optional
  // `attention_k_eq_v`, and proportional RoPE (`global_partial_rotary_factor`)
  // at `global_rope_theta`.
  kFullAttention,
};

absl::string_view LayerTypeName(LayerType type);

// Static closed `[min, max]` activation clamp range read from quantized TFLite
// activation tensors and applied at FC inputs in the Tensor API graph.
struct StaticClampRange {
  float min = 0.0f;
  float max = 0.0f;
};

// Optional per-layer FC input clamp bounds; unset entries leave activations
// unclipped.
struct LayerActivationClamps {
  std::optional<StaticClampRange> qkv_input;
  std::optional<StaticClampRange> o_input;
  std::optional<StaticClampRange> mlp_gate_up_input;
  std::optional<StaticClampRange> mlp_down_input;
  std::optional<StaticClampRange> ple_gate_input;
  std::optional<StaticClampRange> ple_proj_input;
};

// Configuration of the Gemma 4 text decoder across all four released variants:
//   - `Gemma4_E2B()`     (google/gemma-4-E2B-it: 35L, PLE=256, KV-share 20L,
//                         double-wide MLP on shared layers)
//   - `Gemma4_E4B()`     (google/gemma-4-E4B-it: 42L, PLE=256, KV-share 18L)
//   - `Gemma4_26B_A4B()` (google/gemma-4-26B-A4B-it: 30L, 128-expert top-8
//                         parallel GeGLU MoE + shared MLP, k_eq_v on global)
//   - `Gemma4_31B()`     (google/gemma-4-31B-it: 60L dense, k_eq_v on global)
//
// Field names follow Hugging Face `Gemma4TextConfig` (`config.json` /
// `text_config`). Defaults match `Gemma4_E2B()`.
struct Config {
  // Embedding and residual stream.
  int vocab_size = 262144;
  int hidden_size = 1536;
  int intermediate_size = 6144;
  int num_hidden_layers = 35;
  float rms_norm_eps = 1e-6f;
  bool tie_word_embeddings = true;
  float final_logit_softcapping = 30.0f;  // <= 0 disables logit softcapping.

  // Hybrid local (sliding) + global (full) attention.
  int num_attention_heads = 8;
  int num_key_value_heads = 1;
  // Number of KV heads on full-attention layers when `attention_k_eq_v` is true
  // (or when explicitly overridden); defaults to `num_key_value_heads` when
  // unset (`<= 0`).
  int num_global_key_value_heads = 1;
  int head_dim = 256;
  int global_head_dim = 512;
  int sliding_window = 512;
  bool attention_bias = false;
  // When true, full-attention layers reuse `k_proj` for V (`v_proj` is omitted
  // from the checkpoint and `v_norm` normalizes the pre-RoPE K projection).
  bool attention_k_eq_v = false;
  // Last `num_kv_shared_layers` layers (`l >= FirstKvSharedLayerIdx()`) reuse
  // the KV states computed by the last non-shared layer of the same
  // `LayerType`.
  int num_kv_shared_layers = 20;

  // RoPE parameters for local and global attention layers.
  float local_rope_theta = 10000.0f;
  float global_rope_theta = 1000000.0f;
  // Proportional RoPE factor on full-attention layers (`rope_type =
  // "proportional"`): the first `global_partial_rotary_factor * global_head_dim`
  // channels rotate at `global_rope_theta` and the remaining channels are
  // stationary (`cos = 1, sin = 0`).
  float global_partial_rotary_factor = 0.25f;

  // Per-Layer Input Embeddings (PLE; E2B and E4B have
  // `hidden_size_per_layer_input = 256`, while 26B-A4B and 31B have `0`).
  int vocab_size_per_layer_input = 262144;
  int hidden_size_per_layer_input = 256;

  // Feed-forward & Mixture-of-Experts (`26B-A4B`).
  // When `use_double_wide_mlp` is true (E2B), KV-shared layers (`l >=
  // FirstKvSharedLayerIdx()`) double their dense `intermediate_size`.
  bool use_double_wide_mlp = true;
  bool enable_moe_block = false;
  int num_experts = 0;
  int top_k_experts = 0;
  int moe_intermediate_size = 0;

  // Per-layer schedule (`kLocalAttention` or `kFullAttention`).
  std::vector<LayerType> layer_types;

  // Optional static FC input activation clamp bounds (populated for native QAT
  // `.tflite`/`.litertlm` checkpoints; empty for unquantized HF/GGUF models).
  std::optional<StaticClampRange> per_layer_model_projection_input_clamp;
  std::vector<LayerActivationClamps> layer_activation_clamps;

  LayerType GetLayerType(int layer_idx) const;
  const LayerActivationClamps* LayerClamps(int layer_idx) const {
    if (layer_idx < 0 ||
        layer_idx >= static_cast<int>(layer_activation_clamps.size())) {
      return nullptr;
    }
    return &layer_activation_clamps[layer_idx];
  }
  int NumLayersOfType(LayerType type) const;

  // Per-layer derived dimensions and KV sharing queries.
  int FirstKvSharedLayerIdx() const {
    return num_hidden_layers - num_kv_shared_layers;
  }
  bool IsKvSharedLayer(int layer_idx) const {
    return num_kv_shared_layers > 0 && layer_idx >= FirstKvSharedLayerIdx();
  }
  // For a KV-shared layer (`IsKvSharedLayer(layer_idx)`), returns the index of
  // the last non-shared layer (`< FirstKvSharedLayerIdx()`) with the same
  // `LayerType`, or -1 if the layer owns its own KV cache (or no matching
  // non-shared layer exists).
  int SharedKvSourceLayer(int layer_idx) const;

  int LayerHeadDim(int layer_idx) const {
    return GetLayerType(layer_idx) == LayerType::kFullAttention
               ? global_head_dim
               : head_dim;
  }
  int LayerNumKvHeads(int layer_idx) const {
    if (GetLayerType(layer_idx) == LayerType::kFullAttention &&
        num_global_key_value_heads > 0 && attention_k_eq_v) {
      return num_global_key_value_heads;
    }
    return num_key_value_heads;
  }
  bool LayerUseKAsV(int layer_idx) const {
    return attention_k_eq_v &&
           GetLayerType(layer_idx) == LayerType::kFullAttention;
  }
  int LayerSlidingWindow(int layer_idx) const {
    return GetLayerType(layer_idx) == LayerType::kLocalAttention
               ? sliding_window
               : 0;
  }
  int LayerIntermediateSize(int layer_idx) const {
    return (use_double_wide_mlp && IsKvSharedLayer(layer_idx))
               ? intermediate_size * 2
               : intermediate_size;
  }
  bool HasPle() const { return hidden_size_per_layer_input > 0; }
  bool IsMoe() const { return enable_moe_block && num_experts > 1; }

  // Validates internal consistency across all fields.
  absl::Status Validate() const;

  // Parses a Hugging Face `config.json` (`model_type` `"gemma4"` or
  // `"gemma4_text"`, either flat or nested under `"text_config"`).
  static absl::StatusOr<Config> FromHfConfigJson(absl::string_view json);

  // Released Gemma 4 model family presets.
  static Config Gemma4_E2B();
  static Config Gemma4_E4B();
  static Config Gemma4_26B_A4B();
  static Config Gemma4_31B();
};

}  // namespace litert::tensor::models::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_CONFIG_H_
