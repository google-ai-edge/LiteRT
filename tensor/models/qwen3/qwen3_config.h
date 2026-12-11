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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_CONFIG_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::models::qwen3 {

// Configuration of the dense Qwen3 text decoder (`Qwen3ForCausalLM`,
// `model_type` "qwen3").
//
// Every layer is a pre-norm block of grouped-query attention (per-head
// q_norm / k_norm RMSNorm before a full rotate-half RoPE, no bias, no output
// gate) and a SwiGLU MLP; there is no sliding window in the released
// checkpoints. Field names follow the Hugging Face `Qwen3Config`
// (`config.json`) so that `FromHfConfigJson` is a straight mapping. Field
// defaults are the Qwen3-0.6B values.
struct Config {
  // Embedding and residual stream.
  int vocab_size = 151936;
  int hidden_size = 1024;
  int intermediate_size = 3072;
  int num_hidden_layers = 28;
  float rms_norm_eps = 1e-6f;
  // True for Qwen3-0.6B / 1.7B / 4B (the lm_head is `embed_tokens`); the 8B
  // and larger checkpoints carry a separate `lm_head.weight`.
  bool tie_word_embeddings = true;

  // Attention (every layer).
  int num_attention_heads = 16;
  int num_key_value_heads = 8;
  // Explicit in every released config: 128, which is not
  // `hidden_size / num_attention_heads` for most sizes (e.g. 0.6B: 64).
  int head_dim = 128;
  float rope_theta = 1e6f;
  // Context the checkpoint was trained for (informational; the runtime's
  // `max_seq_len` sizes the KV cache).
  int max_position_embeddings = 40960;

  // Derived sizes.
  int QueryProjectionDim() const { return num_attention_heads * head_dim; }
  int KvProjectionDim() const { return num_key_value_heads * head_dim; }
  // RoPE rotates the whole head.
  int RotaryDim() const { return head_dim; }

  // Checks internal consistency (positive sizes, GQA ratio, even head_dim).
  absl::Status Validate() const;

  // Parses the Hugging Face `config.json` of a Qwen3 checkpoint
  // (`model_type` "qwen3"). Rejects the features the graph does not implement
  // (attention bias, sliding-window layers, non-default RoPE scaling such as
  // YaRN, activations other than SiLU) with `kUnimplemented`. Like
  // `Qwen3Config`, a missing `head_dim` defaults to
  // `hidden_size / num_attention_heads` and a missing `tie_word_embeddings`
  // to false.
  static absl::StatusOr<Config> FromHfConfigJson(absl::string_view json);

  // The `config.json` values of Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B,
  // Qwen/Qwen3-4B and Qwen/Qwen3-8B (revisions pinned in README.md).
  static Config Qwen3_0_6B();
  static Config Qwen3_1_7B();
  static Config Qwen3_4B();
  static Config Qwen3_8B();
};

}  // namespace litert::tensor::models::qwen3

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_CONFIG_H_
