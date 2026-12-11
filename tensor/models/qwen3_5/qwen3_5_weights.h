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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_WEIGHTS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_WEIGHTS_H_

#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/tensor.h"

// Tensor names of a Qwen3.5 safetensors checkpoint (multimodal layout, e.g.
// Qwen/Qwen3.5-0.8B). The graph asks `TensorMapping` for these names, so a
// checkpoint can be served directly by `SafetensorLoader` with no renaming.
//
// Only the text decoder is listed. `model.visual.*` (vision tower) and
// `mtp.*` (multi-token prediction head) are out of scope for P0.
namespace litert::tensor::models::qwen3_5::weights {

inline constexpr absl::string_view kEmbedTokens =
    "model.language_model.embed_tokens.weight";
inline constexpr absl::string_view kFinalNorm =
    "model.language_model.norm.weight";
// Only present when `tie_word_embeddings` is false; otherwise the graph reuses
// `kEmbedTokens`.
inline constexpr absl::string_view kLmHead = "lm_head.weight";

inline std::string LayerPrefix(int layer_idx) {
  return absl::StrCat("model.language_model.layers.", layer_idx, ".");
}

// Norms and MLP, present in every layer.
inline std::string InputLayerNorm(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "input_layernorm.weight");
}
inline std::string PostAttentionLayerNorm(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx),
                      "post_attention_layernorm.weight");
}
inline std::string MlpGateProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "mlp.gate_proj.weight");
}
inline std::string MlpUpProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "mlp.up_proj.weight");
}
inline std::string MlpDownProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "mlp.down_proj.weight");
}

// Full attention layers (`self_attn.*`). `q_proj` is
// [num_heads * head_dim * 2, hidden] when `attn_output_gate` is set: each
// head's slice is [query (head_dim), gate (head_dim)].
inline std::string AttnQProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "self_attn.q_proj.weight");
}
inline std::string AttnKProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "self_attn.k_proj.weight");
}
inline std::string AttnVProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "self_attn.v_proj.weight");
}
inline std::string AttnOProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "self_attn.o_proj.weight");
}
inline std::string AttnQNorm(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "self_attn.q_norm.weight");
}
inline std::string AttnKNorm(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "self_attn.k_norm.weight");
}

// Gated DeltaNet layers (`linear_attn.*`).
//   in_proj_qkv: [2 * key_dim + value_dim, hidden]  (conv input channels)
//   in_proj_z:   [value_dim, hidden]                (output gate)
//   in_proj_b:   [num_v_heads, hidden]              (beta, before sigmoid)
//   in_proj_a:   [num_v_heads, hidden]              (decay, before softplus)
//   conv1d:      [conv_dim, 1, kernel]              (depthwise, causal)
//   A_log:       [num_v_heads]
//   dt_bias:     [num_v_heads]
//   norm:        [value_head_dim]                   (gated RMSNorm)
//   out_proj:    [hidden, value_dim]
inline std::string LinearAttnInProjQkv(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.in_proj_qkv.weight");
}
inline std::string LinearAttnInProjZ(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.in_proj_z.weight");
}
inline std::string LinearAttnInProjB(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.in_proj_b.weight");
}
inline std::string LinearAttnInProjA(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.in_proj_a.weight");
}
inline std::string LinearAttnConv1d(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.conv1d.weight");
}
inline std::string LinearAttnALog(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.A_log");
}
inline std::string LinearAttnDtBias(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.dt_bias");
}
inline std::string LinearAttnNorm(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.norm.weight");
}
inline std::string LinearAttnOutProj(int layer_idx) {
  return absl::StrCat(LayerPrefix(layer_idx), "linear_attn.out_proj.weight");
}

// Norm convention. HF's `Qwen3_5RMSNorm` (input/post layer norms, q/k norms,
// final norm) is zero-centered: it scales by `1 + weight`. The Tensor API
// `RmsNorm` scales by `weight`, so those tensors must be offset by +1 once at
// load time. `Qwen3_5RMSNormGated` (`linear_attn.norm.weight`) is *not*
// zero-centered and is left untouched.
bool IsZeroCenteredNorm(absl::string_view model_name);

// `TensorMappingHooks` that applies the +1 offset to zero-centered norms.
// Register it after any type-conversion hook: it expects FP32 tensors.
class NormOffsetHooks : public common::NormOffsetHooks {
 public:
  NormOffsetHooks() : common::NormOffsetHooks(&IsZeroCenteredNorm) {}
};

// Conv layout. HF stores the Gated DeltaNet depthwise conv as
// `[conv_dim, 1, kernel]` (PyTorch Conv1d); the graph consumes it as a
// `DepthwiseConv2D` filter `[1, 1, kernel, conv_dim]` applied along the
// sequence axis. This hook transposes it once at load time.
bool IsLinearAttnConv1d(absl::string_view model_name);

class Conv1dLayoutHooks : public common::Conv1dLayoutHooks {
 public:
  Conv1dLayoutHooks() : common::Conv1dLayoutHooks(&IsLinearAttnConv1d) {}
};

// Type conversion (BF16 -> FP32; register it before the hooks above, which
// expect FP32) and quantized-scale sanitizing, shared with the other models.
using BF16ToFp32Hooks = common::BF16ToFp32Hooks;
using QuantizedScaleHooks = common::QuantizedScaleHooks;

// Load-time weight quantization schemes (`kNone`, `kInt8Channel`, `kQ4_0`)
// and the per-tensor quantizers, shared with the other models.
using WeightQuantization = common::WeightQuantization;
using common::kQ4_0BlockSize;
using common::QuantizeTensorToInt8Channel;
using common::QuantizeTensorToQ4_0;
using common::WeightQuantizationName;

// True for the 2-D `FullyConnected` projection weights of the text decoder
// (`self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,
// in_proj_a,out_proj}`, `mlp.{gate,up,down}_proj`, `embed_tokens`, `lm_head`).
// Norms, `conv1d`, `A_log` and `dt_bias` return false.
bool IsLinearWeight(absl::string_view model_name);

// `TensorMappingHooks` that quantizes unquantized (BF16 or FP32) linear weights
// at load time according to `scheme` (`kInt8Channel` or `kQ4_0`). Register it
// before `BF16ToFp32Hooks` so BF16 linear weights are quantized directly from
// the mmap'ed BF16 buffer without an intermediate FP32 allocation.
class LinearWeightQuantizationHooks
    : public common::LinearWeightQuantizationHooks {
 public:
  explicit LinearWeightQuantizationHooks(WeightQuantization scheme)
      : common::LinearWeightQuantizationHooks(scheme, &IsLinearWeight) {}
};

// Registers, in the required order, the hooks that turn a checkpoint tensor
// into the graph's convention: `LinearWeightQuantizationHooks` (when `scheme !=
// kNone`), `BF16ToFp32Hooks`, `NormOffsetHooks`, `Conv1dLayoutHooks`,
// `QuantizedScaleHooks`. Works for the bf16 checkpoint (with or without
// load-time quantization) and for `compressed-tensors` INT8/INT4 checkpoints.
void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    WeightQuantization scheme = WeightQuantization::kNone);

// GGUF stores `blk.i.ssm_a` as `-exp(A_log)` (negative values), whereas the
// Tensor API `GatedDeltaNet` computes `Neg(Exp(a_log))`. This hook converts
// each stored `v` of `linear_attn.A_log` to `std::log(-v)` so `Neg(Exp(a_log))`
// recovers `v` bit-for-bit.
bool IsLinearAttnALog(absl::string_view model_name);

class SsmAToALogHooks : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;
};

// `convert_hf_to_gguf.py` (`_LinearAttentionVReorderBase`) reorders Gated
// DeltaNet V-head weights from Hugging Face's K-grouped order
// `[num_k_heads, num_v_per_k, head_dim]` to GGML's tiled broadcast order
// `[num_v_per_k, num_k_heads, head_dim]` whenever
// `linear_num_value_heads != linear_num_key_heads` (4B, 9B, 27B). Because the
// Tensor API graph repeats K/Q heads via `RepeatKVHeads` (matching Hugging Face
// safetensors), this hook restores the K-grouped V-head order at GGUF load time
// across all Gated DeltaNet V-head tensors (`in_proj_qkv` V slice, `in_proj_z`,
// `in_proj_b`, `in_proj_a`, `conv1d` V slice, `A_log`, `dt_bias`, and
// `out_proj` columns). Register before `Conv1dLayoutHooks`.
class GgufLinearAttnVHeadOrderHooks
    : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  explicit GgufLinearAttnVHeadOrderHooks(const Config& config)
      : num_k_heads_(config.linear_num_key_heads),
        num_v_heads_(config.linear_num_value_heads),
        head_k_dim_(config.linear_key_head_dim),
        head_v_dim_(config.linear_value_head_dim) {}

  absl::Status OnLoaded(absl::string_view weight_name,
                        TensorHandle& weight) override;

 private:
  int num_k_heads_;
  int num_v_heads_;
  int head_k_dim_;
  int head_v_dim_;
};

// Registers the hooks for a GGUF checkpoint: `SsmAToALogHooks`,
// `GgufLinearAttnVHeadOrderHooks` (when `linear_num_value_heads !=
// linear_num_key_heads`), `Conv1dLayoutHooks`, `QuantizedScaleHooks`. Note that
// GGUF checkpoints already have `+1.0` folded into zero-centered RMSNorm
// weights by `convert_hf_to_gguf.py`, so `NormOffsetHooks` is intentionally
// omitted.
void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    const Config& config);

// Text decoder tensors of a checkpoint (`model.language_model.*`); the vision
// tower (`model.visual.*`) and the multi-token-prediction head (`mtp.*`) are
// not part of the graph.
bool IsTextDecoderTensor(absl::string_view checkpoint_name);

// Identity name mapping (checkpoint name -> graph name) over the text decoder
// tensors among `checkpoint_names`, for `LazyTensorMapping`.
absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names);

// Maps GGUF tensor names (`token_embd.weight`, `output_norm.weight`,
// `blk.i.attn_*`, `blk.i.ssm_*`, `blk.i.ffn_*`) to the Qwen3.5 graph tensor
// names (`model.language_model.*`), for `LazyTensorMapping`.
absl::flat_hash_map<std::string, std::string> GgufTextDecoderNameMapping(
    absl::Span<const std::string> gguf_names);

// Graph-convention name and shape of every text decoder tensor of `config`
// (including `lm_head.weight` when `!config.tie_word_embeddings`), with the
// synthetic initialisation scales used by hermetic tests and `--synthetic`
// runs.
common::WeightMap DeclareWeights(const Config& config);

}  // namespace litert::tensor::models::qwen3_5::weights

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_WEIGHTS_H_
