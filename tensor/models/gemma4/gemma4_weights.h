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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_WEIGHTS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_WEIGHTS_H_

// Weight names, declarations, and load-time hooks of the Gemma 4 text decoder
// (`E2B`, `E4B`, `26B-A4B` MoE, and `31B`).
//
// Graph tensor names follow the Hugging Face `Gemma4TextModel` convention
// (`model.*`). Multimodal `Gemma4ForConditionalGeneration` checkpoints prefix
// text weights with `model.language_model.*`, which `TextDecoderNameMapping`
// normalizes to `model.*`. Unlike Gemma 3, Gemma 4 `Gemma4RMSNorm` uses plain
// direct scales `w` (no `(1 + w)` zero-centered offset), and `v_norm` /
// `router.norm` are scale-free RMSNorms (`with_scale=False`).

#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/gemma4/gemma4_config.h"

namespace litert::tensor::models::gemma4::weights {

constexpr absl::string_view kEmbedTokens = "model.embed_tokens.weight";
constexpr absl::string_view kFinalNorm = "model.norm.weight";

// Per-Layer Input Embeddings (PLE; E2B and E4B).
constexpr absl::string_view kEmbedTokensPerLayer =
    "model.embed_tokens_per_layer.weight";
constexpr absl::string_view kPerLayerModelProjection =
    "model.per_layer_model_projection.weight";
constexpr absl::string_view kPerLayerProjectionNorm =
    "model.per_layer_projection_norm.weight";

std::string LayerPrefix(int layer_idx);

// Per-layer RMSNorms and residual scalar.
std::string InputLayerNorm(int l);
std::string PostAttentionLayerNorm(int l);
std::string PreFeedforwardLayerNorm(int l);
std::string PostFeedforwardLayerNorm(int l);
std::string PreFeedforwardLayerNorm2(int l);
std::string PostFeedforwardLayerNorm1(int l);
std::string PostFeedforwardLayerNorm2(int l);
std::string LayerScalar(int l);

// Self-attention (`self_attn.*`).
std::string AttnQProj(int l);
std::string AttnKProj(int l);
std::string AttnVProj(int l);
std::string AttnOProj(int l);
std::string AttnQNorm(int l);
std::string AttnKNorm(int l);

// Dense GeGLU MLP (`mlp.*`).
std::string MlpGateProj(int l);
std::string MlpUpProj(int l);
std::string MlpDownProj(int l);

// Parallel Sparse Mixture-of-Experts (`26B-A4B`: `router.*` and `experts.*`).
std::string MoeRouterGate(int l);
std::string MoeRouterScale(int l);
std::string MoePerExpertScale(int l);
std::string MoeGateExps(int l);
std::string MoeUpExps(int l);
std::string MoeDownExps(int l);
std::string MoeFusedGateUpExps(int l);
std::string MoeFusedDownExps(int l);

// Per-layer PLE gate, projection, and post-norm (`hidden_size_per_layer_input >
// 0`).
std::string PerLayerInputGate(int l);
std::string PerLayerProjection(int l);
std::string PostPerLayerInputNorm(int l);

// Declares the graph-convention names and shapes of every text decoder tensor
// of `config`.
common::WeightMap DeclareWeights(const Config& config);

// True for 2D/3D linear projection weights eligible for load-time weight
// quantization (`kInt8Channel`, `kQ4_0`). Excludes RMSNorm scales,
// `layer_scalar`, and MoE router parameters (`router.proj.weight`,
// `router.scale`, `router.per_expert_scale`).
bool IsLinearWeight(absl::string_view model_name);

// True if `checkpoint_name` belongs to the Gemma 4 text decoder (`model.*` or
// `model.language_model.*`, excluding `vision_tower`, `audio_tower`, and
// `multi_modal_projector` / `embed_vision` / `embed_audio`).
bool IsTextDecoderTensor(absl::string_view checkpoint_name);

void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    common::WeightQuantization scheme = common::WeightQuantization::kNone,
    bool use_blockwise_int2 = false);

void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping);

// Maps Hugging Face `.safetensors` keys (`model.language_model.*` or
// `model.*`) to the canonical graph names (`model.*`).
absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names);

// Maps GGUF tensor names (`token_embd.weight`, `per_layer_token_embd.weight`,
// `per_layer_model_proj.weight`, `per_layer_proj_norm.weight`,
// `output_norm.weight`, `blk.<i>.*`) to canonical Gemma 4 graph names.
absl::flat_hash_map<std::string, std::string> GgufTextDecoderNameMapping(
    absl::Span<const std::string> gguf_names);

}  // namespace litert::tensor::models::gemma4::weights

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_WEIGHTS_H_
