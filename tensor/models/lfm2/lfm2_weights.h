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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_WEIGHTS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_WEIGHTS_H_

// Weight names, declarations and load-time hooks of the LFM2 text decoder.
//
// Tensor names are the Hugging Face `.safetensors` keys (`model.*`), used
// unchanged as graph names. Conventions of the released checkpoints:
//   * every RMSNorm (`operator_norm`, `ffn_norm`, `q/k_layernorm`,
//     `embedding_norm`) is a plain scale `w` -- no zero-centering offset;
//   * the short-conv filter is a PyTorch depthwise `Conv1d`
//     `[hidden, 1, kernel]`, consumed as `[1, 1, kernel, hidden]`
//     (`common::Conv1dLayoutHooks`);
//   * the lm_head is tied to `embed_tokens`.

#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/lfm2/lfm2_config.h"

namespace litert::tensor::models::lfm2::weights {

inline constexpr absl::string_view kEmbedTokens = "model.embed_tokens.weight";
// The final norm (HF names it `embedding_norm`; it is applied after the last
// layer, not to the embeddings).
inline constexpr absl::string_view kFinalNorm = "model.embedding_norm.weight";

inline std::string LayerPrefix(int layer_idx) {
  return absl::StrCat("model.layers.", layer_idx, ".");
}
inline std::string OperatorNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "operator_norm.weight");
}
inline std::string FfnNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "ffn_norm.weight");
}
// SwiGLU: `w2(silu(w1 x) * w3 x)` -> gate = w1, up = w3, down = w2.
inline std::string MlpGateProj(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.w1.weight");
}
inline std::string MlpUpProj(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.w3.weight");
}
inline std::string MlpDownProj(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.w2.weight");
}
// Sparse Mixture-of-Experts (`lfm2_moe` layers `l >= num_dense_layers`):
//   router_gate: [num_experts, hidden]
//   expert_bias: [num_experts]
//   gate_exps:   [num_experts * moe_inter, hidden] (GGUF `ffn_gate_exps`)
//   up_exps:     [num_experts * moe_inter, hidden] (GGUF `ffn_up_exps`)
//   down_exps:   [num_experts * hidden, moe_inter] (GGUF `ffn_down_exps`, or
//                HF `.safetensors` `feed_forward.experts.down_proj`)
//   gate_up_exps:[num_experts * 2 * moe_inter, hidden] (HF v5 `.safetensors`
//                `feed_forward.experts.gate_up_proj`)
//   per-expert HF v4 `.safetensors` fallback:
//                `feed_forward.experts.{e}.w1/w3/w2.weight`
inline std::string MoeRouterGate(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.gate.weight");
}
inline std::string MoeExpertBias(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.expert_bias");
}
inline std::string MoeGateExps(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.gate_proj.weight");
}
inline std::string MoeUpExps(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.up_proj.weight");
}
inline std::string MoeDownExps(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.down_proj.weight");
}
inline std::string MoeFusedGateUpExps(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.gate_up_proj");
}
inline std::string MoeFusedDownExps(int l) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.down_proj");
}
inline std::string MoeExpertGateProj(int l, int e) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.", e, ".w1.weight");
}
inline std::string MoeExpertUpProj(int l, int e) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.", e, ".w3.weight");
}
inline std::string MoeExpertDownProj(int l, int e) {
  return absl::StrCat(LayerPrefix(l), "feed_forward.experts.", e, ".w2.weight");
}
// Attention layers (`self_attn.*`).
inline std::string AttnQProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.q_proj.weight");
}
inline std::string AttnKProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.k_proj.weight");
}
inline std::string AttnVProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.v_proj.weight");
}
inline std::string AttnOProj(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.out_proj.weight");
}
inline std::string AttnQNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.q_layernorm.weight");
}
inline std::string AttnKNorm(int l) {
  return absl::StrCat(LayerPrefix(l), "self_attn.k_layernorm.weight");
}
// Short-conv layers (`conv.*`):
//   in_proj:  [3 * hidden, hidden]  -> (B, C, x) chunks along the output axis
//   conv:     [hidden, 1, kernel]   (depthwise, causal)
//   out_proj: [hidden, hidden]
inline std::string ConvInProj(int l) {
  return absl::StrCat(LayerPrefix(l), "conv.in_proj.weight");
}
inline std::string ConvFilter(int l) {
  return absl::StrCat(LayerPrefix(l), "conv.conv.weight");
}
inline std::string ConvOutProj(int l) {
  return absl::StrCat(LayerPrefix(l), "conv.out_proj.weight");
}

// Graph-convention name and shape of every decoder tensor of `config`
// (no `lm_head`: tied to `embed_tokens`), with the synthetic initialisation
// scales used by hermetic tests and `--synthetic` runs.
common::WeightMap DeclareWeights(const Config& config);

// True for the depthwise short-conv filter (`conv.conv.weight`).
bool IsConvFilter(absl::string_view model_name);
// True for the 2-D `FullyConnected` projection weights (`self_attn.*_proj`,
// `conv.in_proj` / `conv.out_proj`, `feed_forward.w*`, `embed_tokens`).
bool IsLinearWeight(absl::string_view model_name);
// True for the tensors of the text decoder (`model.*`); LFM2-VL checkpoints
// also carry a vision tower and projector, which are not part of the graph.
bool IsTextDecoderTensor(absl::string_view checkpoint_name);

// Registers, in the required order, the hooks that turn a checkpoint tensor
// into the graph's convention: `LinearWeightQuantizationHooks` (when `scheme !=
// kNone`), `BF16ToFp32Hooks`, `Conv1dLayoutHooks`, `QuantizedScaleHooks`.
// There is no `NormOffsetHooks`: LFM2 norms are plain scales.
void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    common::WeightQuantization scheme = common::WeightQuantization::kNone);
// Registers the layout and quantized-scale hooks for `.gguf` checkpoints
// (`llama.cpp`'s `convert_hf_to_gguf.py` squeezes `conv.conv.weight` from
// `[hidden, 1, kernel]` to `[hidden, kernel]`, which `Conv1dLayoutHooks`
// transposes to `[1, 1, kernel, hidden]`).
void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping);

// Identity name mapping (checkpoint name -> graph name) over the text decoder
// tensors among `checkpoint_names`, for `LazyTensorMapping`.
absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names);
// Maps GGUF tensor names (`token_embd.weight`, `token_embd_norm.weight` /
// `output_norm.weight`, `blk.<i>.shortconv.*`, `blk.<i>.attn_*`,
// `blk.<i>.ffn_*`) to LFM2 graph tensor names (`model.*`).
absl::flat_hash_map<std::string, std::string> GgufTextDecoderNameMapping(
    absl::Span<const std::string> gguf_names);

}  // namespace litert::tensor::models::lfm2::weights

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_WEIGHTS_H_
