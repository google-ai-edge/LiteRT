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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_WEIGHTS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_WEIGHTS_H_

// Weight names, declarations and load-time hooks of the Qwen3 text decoder.
//
// Tensor names are the Hugging Face `.safetensors` keys (`model.*`,
// `lm_head.weight`), used unchanged as graph names. Conventions of the
// released checkpoints:
//   * every RMSNorm (`input_layernorm`, `post_attention_layernorm`,
//     `self_attn.{q,k}_norm`, `model.norm`) is a plain scale `w` -- no
//     zero-centering offset, so there is no `NormOffsetHooks`;
//   * the lm_head is tied to `embed_tokens` for Qwen3-0.6B / 1.7B / 4B (their
//     safetensors still store an identical `lm_head.weight`, which the graph
//     ignores) and separate (`lm_head.weight`) for 8B and larger.

#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/qwen3/qwen3_config.h"

namespace litert::tensor::models::qwen3::weights {

constexpr absl::string_view kEmbedTokens = "model.embed_tokens.weight";
constexpr absl::string_view kFinalNorm = "model.norm.weight";
// Only read when `tie_word_embeddings` is false; otherwise the graph reuses
// `kEmbedTokens`.
constexpr absl::string_view kLmHead = "lm_head.weight";

std::string InputLayerNorm(int l);
std::string PostAttentionLayerNorm(int l);
std::string AttnQProj(int l);
std::string AttnKProj(int l);
std::string AttnVProj(int l);
std::string AttnOProj(int l);
std::string AttnQNorm(int l);
std::string AttnKNorm(int l);
// SwiGLU: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
std::string MlpGateProj(int l);
std::string MlpUpProj(int l);
std::string MlpDownProj(int l);

// Graph-convention name and shape of every decoder tensor of `config`
// (`lm_head.weight` only when the head is not tied), with the synthetic
// initialisation scales used by hermetic tests and `--synthetic` runs. The
// declaration order seeds the synthetic weights; reference/qwen3_reference.py
// mirrors it.
common::WeightMap DeclareWeights(const Config& config);

// True for the 2-D `FullyConnected` weights (`self_attn.*_proj`,
// `mlp.*_proj`, `embed_tokens`, `lm_head`), i.e. what load-time quantization
// applies to.
bool IsLinearWeight(absl::string_view model_name);
// True for the tensors of the text decoder (`model.*` and `lm_head.weight`).
bool IsTextDecoderTensor(absl::string_view checkpoint_name);

// Registers, in the required order, the hooks that turn a safetensors tensor
// into the graph's convention: `LinearWeightQuantizationHooks` (when `scheme
// != kNone`), `BF16ToFp32Hooks`, `QuantizedScaleHooks`.
void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    common::WeightQuantization scheme = common::WeightQuantization::kNone);
// Registers the hooks of `.gguf` checkpoints (`BF16ToFp32Hooks`,
// `QuantizedScaleHooks`); `llama.cpp` stores Qwen3's Q / K projections in
// the Hugging Face (rotate-half) layout, so no permutation is needed.
void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping);

// Identity name mapping (checkpoint name -> graph name) over the text decoder
// tensors among `checkpoint_names`, for `LazyTensorMapping`.
absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names);
// Maps the `llama.cpp` tensor names of a `qwen3` GGUF (`token_embd.weight`,
// `output_norm.weight`, `output.weight`, `blk.<i>.attn_{q,k,v,output}`,
// `blk.<i>.attn_{q,k}_norm`, `blk.<i>.attn_norm`, `blk.<i>.ffn_{gate,up,down}`,
// `blk.<i>.ffn_norm`) to Qwen3 graph tensor names.
absl::flat_hash_map<std::string, std::string> GgufTextDecoderNameMapping(
    absl::Span<const std::string> gguf_names);

}  // namespace litert::tensor::models::qwen3::weights

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_WEIGHTS_H_
