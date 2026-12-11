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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_CONFIG_H_

#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::models::lfm2 {

// Type of a decoder layer in the hybrid LFM2 stack.
enum class LayerType {
  // Gated short convolution ("conv" in the HF config): in_proj -> (B, C, x),
  // depthwise causal conv over B * x, times C, out_proj.
  kConv,
  // Grouped-query attention with per-head QK-norm and full RoPE
  // ("full_attention" in the HF config).
  kFullAttention,
};

absl::string_view LayerTypeName(LayerType type);

// Configuration of the LFM2 / LFM2.5 text decoder.
//
// Field names follow the Hugging Face `Lfm2Config` (`config.json`) so that
// `FromHfConfigJson` is a straight mapping; derived quantities are methods.
// Field defaults are the LFM2.5-1.2B values.
struct Config {
  // Embedding and residual stream.
  int vocab_size = 65536;
  int hidden_size = 2048;
  // `intermediate_size` as stored in the checkpoint (`block_ff_dim`); the
  // actual SwiGLU width is `FfnDim()`.
  int intermediate_size = 12288;
  bool block_auto_adjust_ff_dim = true;
  float block_ffn_dim_multiplier = 1.0f;
  int block_multiple_of = 256;
  int num_hidden_layers = 16;
  float norm_eps = 1e-5f;
  bool tie_word_embeddings = true;

  // Attention layers.
  int num_attention_heads = 32;
  int num_key_value_heads = 8;
  float rope_theta = 1e6f;

  // Short-conv layers.
  int conv_L_cache = 3;  // depthwise conv kernel size
  bool conv_bias = false;

  // Sparse Mixture-of-Experts (`lfm2_moe` checkpoints such as LFM2-8B-A1B and
  // LFM2.5-8B-A1B). When `num_experts <= 1`, all layers use a dense SwiGLU MLP
  // of width `FfnDim()`. When `num_experts > 1`, layers `[0, num_dense_layers)`
  // use a dense SwiGLU MLP and layers `[num_dense_layers, num_hidden_layers)`
  // use a routed sparse MoE SwiGLU block with `num_experts` experts,
  // `num_experts_per_tok` active experts per token, and per-expert width
  // `moe_intermediate_size`.
  int num_dense_layers = 0;
  int moe_intermediate_size = 1792;
  int num_experts = 0;
  int num_experts_per_tok = 4;
  bool use_expert_bias = true;
  bool norm_topk_prob = true;
  float routed_scaling_factor = 1.0f;

  bool IsMoe() const { return num_experts > 1; }
  bool IsMoeLayer(int layer_idx) const {
    return IsMoe() && layer_idx >= num_dense_layers;
  }

  // Layer schedule, one entry per layer. LFM2.5-1.2B: attention at layers
  // {2, 5, 8, 10, 12, 14}, conv elsewhere.
  std::vector<LayerType> layer_types;

  LayerType GetLayerType(int layer_idx) const;
  int NumLayersOfType(LayerType type) const;

  // Derived sizes.
  int HeadDim() const { return hidden_size / num_attention_heads; }
  int QueryProjectionDim() const { return num_attention_heads * HeadDim(); }
  int KvProjectionDim() const { return num_key_value_heads * HeadDim(); }
  // RoPE rotates the whole head.
  int RotaryDim() const { return HeadDim(); }
  // SwiGLU width after HF's `block_auto_adjust_ff_dim` rule:
  // round_up(int(2/3 * intermediate_size * multiplier), block_multiple_of).
  int FfnDim() const;
  // Channels of the short-conv `in_proj` output: [B, C, x], each hidden_size.
  int ConvInProjDim() const { return 3 * hidden_size; }
  int ConvStateLen() const { return conv_L_cache - 1; }

  // Checks internal consistency (head divisibility, positive sizes, ...).
  absl::Status Validate() const;

  // Parses the Hugging Face `config.json` of an LFM2 checkpoint (`model_type`
  // `lfm2`). Accepts the `block_*` aliases of the released checkpoints
  // (`block_dim`, `block_ff_dim`, `block_norm_eps`, `tie_embedding`) and the
  // `layer_types` / `full_attn_idxs` schedules.
  static absl::StatusOr<Config> FromHfConfigJson(absl::string_view json);

  // LiquidAI/LFM2.5-1.2B-Instruct, as published on 2026-01-28.
  static Config Lfm2_5_1_2B();

  // LiquidAI/LFM2-8B-A1B and LiquidAI/LFM2.5-8B-A1B (24 layers: 2 dense + 22
  // MoE with 32 experts, top-4 sigmoid + expert_bias routing).
  static Config Lfm2_8B_A1B();
};

}  // namespace litert::tensor::models::lfm2

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_CONFIG_H_
