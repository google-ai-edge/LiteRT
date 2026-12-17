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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_CONFIG_H_

#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::models::qwen3_5 {

// Type of a decoder layer in the hybrid Qwen3.5 stack.
enum class LayerType {
  // Gated DeltaNet ("linear_attention" in the HF config): a causal depthwise
  // conv over the sequence followed by a gated delta-rule recurrence.
  kLinearAttention,
  // Gated grouped-query attention with QK-norm and partial RoPE
  // ("full_attention" in the HF config).
  kFullAttention,
};

absl::string_view LayerTypeName(LayerType type);

// Configuration of the Qwen3.5 text decoder.
//
// Field names follow `text_config` in the Hugging Face `config.json` so that
// `FromHfConfigJson` is a straight mapping; derived quantities are methods.
// The vision tower and the MTP (multi-token prediction) head are deliberately
// not modelled: the P0 pipeline brings up the text decoder only.
struct Config {
  // Embedding and residual stream.
  int vocab_size = 248320;
  int hidden_size = 1024;
  int intermediate_size = 3584;
  int num_hidden_layers = 24;
  float rms_norm_eps = 1e-6f;
  bool tie_word_embeddings = true;

  // Full attention layers.
  int num_attention_heads = 8;
  int num_key_value_heads = 2;
  int head_dim = 256;
  // When true, `q_proj` produces [query, gate] per head and the attention
  // output is multiplied by sigmoid(gate) before `o_proj`.
  bool attn_output_gate = true;
  float rope_theta = 1e7f;
  // Fraction of `head_dim` that RoPE rotates (the leading dims); the rest
  // passes through unrotated.
  float partial_rotary_factor = 0.25f;

  // Gated DeltaNet layers.
  int linear_num_key_heads = 16;
  int linear_num_value_heads = 16;
  int linear_key_head_dim = 128;
  int linear_value_head_dim = 128;
  int linear_conv_kernel_dim = 4;

  // Layer schedule, one entry per layer. Qwen3.5 repeats
  // [linear, linear, linear, full] (`full_attention_interval` = 4).
  std::vector<LayerType> layer_types;

  // Returns the type of layer `layer_idx`. Falls back to the interval pattern
  // when `layer_types` is empty.
  LayerType GetLayerType(int layer_idx) const;

  int NumLayersOfType(LayerType type) const;

  // Derived sizes.
  int QueryProjectionDim() const {
    return num_attention_heads * head_dim * (attn_output_gate ? 2 : 1);
  }
  int KvProjectionDim() const { return num_key_value_heads * head_dim; }
  int RotaryDim() const {
    return static_cast<int>(head_dim * partial_rotary_factor);
  }
  int LinearKeyDim() const {
    return linear_num_key_heads * linear_key_head_dim;
  }
  int LinearValueDim() const {
    return linear_num_value_heads * linear_value_head_dim;
  }
  // Channels entering the causal conv: [query, key, value] concatenated.
  int LinearConvDim() const { return 2 * LinearKeyDim() + LinearValueDim(); }

  // Checks internal consistency (head divisibility, even rotary dim, ...).
  absl::Status Validate() const;

  // Parses the Hugging Face `config.json` of a Qwen3.5 checkpoint. Accepts
  // both the multimodal layout (`text_config` nested under the root) and a
  // bare text config.
  static absl::StatusOr<Config> FromHfConfigJson(absl::string_view json);

  // Dense Qwen3.5 text decoder presets matching the Hugging Face
  // `Qwen/Qwen3.5-*` checkpoints. Note: real checkpoints (both safetensors and
  // `.gguf` paired with a checkpoint directory) parse `config.json` dynamically
  // via `FromHfConfigJson`; these static presets are for hermetic unit tests
  // and `--synthetic` benchmark runs that execute without a checkpoint on disk.
  static Config Qwen3_5_0_8B();
  static Config Qwen3_5_2B();
  static Config Qwen3_5_4B();
  static Config Qwen3_5_9B();
  static Config Qwen3_5_27B();
};

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_CONFIG_H_
