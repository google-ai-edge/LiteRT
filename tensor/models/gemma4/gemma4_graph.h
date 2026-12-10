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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_GRAPH_H_

// Gemma 4 (`E2B`, `E4B`, `26B-A4B`, `31B`) text decoder as a Tensor API graph.
//
// Architecture (`transformers.models.gemma4.modeling_gemma4`):
//   * Scaled token embedding: `h = embed_tokens(tok) * sqrt(hidden_size)`.
//   * Optional Per-Layer Input Embeddings (PLE; E2B and E4B):
//       `proj = rmsnorm(per_layer_model_projection(h) / sqrt(hidden_size),
//                       per_layer_projection_norm)`
//       `ple  = (proj + embed_tokens_per_layer(tok) * sqrt(ple_dim)) / sqrt(2)`
//     injected after FFN in every layer `l`:
//       `h += post_per_layer_input_norm(
//                 per_layer_projection(gelu_tanh(per_layer_input_gate(h)) *
//                                      ple_l))`
//   * Hybrid local (`sliding_attention`) + global (`full_attention`) GQA:
//       - Q/K/V RMSNorm before RoPE (`v_norm` has no learnable scale);
//       - attention scaling `1.0` (Q and K are unit-RMS normalized);
//       - `attention_k_eq_v` on global layers (26B-A4B, 31B) reuses `k_proj`
//         as the raw V projection before `v_norm`;
//       - `num_kv_shared_layers` (E2B, E4B): layers `l >=
//         FirstKvSharedLayerIdx()` reuse the full-sequence `(key_all,
//         value_all)` tensors of `SharedKvSourceLayer(l)`.
//   * Feed-forward:
//       - Dense GeGLU (`gelu_pytorch_tanh`) MLP on all layers, with
//         `use_double_wide_mlp` doubling `intermediate_size` on KV-shared
//         layers;
//       - Parallel Sparse MoE (`26B-A4B`, `enable_moe_block = true`):
//         runs the dense MLP (`post_feedforward_layernorm_1`) in parallel with
//         a 128-expert top-8 softmax-routed GeGLU MoE block
//         (`pre_feedforward_layernorm_2`, `post_feedforward_layernorm_2`),
//         where the router input is `rmsnorm_no_scale(h) * router.scale /
//         sqrt(hidden_size)` and top-k normalized weights are scaled by
//         `router.per_expert_scale`; the sum of the two branches is normalized
//         by `post_feedforward_layernorm` before joining the residual stream.
//   * Per-layer residual multiplier `layer_scalar` (`[1]`), final `norm`, tied
//     `embed_tokens` LM head, and `final_logit_softcapping` (`tanh(x / 30) *
//     30`).

#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::gemma4 {

using ::litert::tensor::examples::TensorMapping;

template <class... Mixins>
using Gemma4Inputs = common::DecoderInputs<Mixins...>;
template <class... Mixins>
using Gemma4Outputs = common::DecoderOutputs<Mixins...>;

// Optional in-graph KV cache writes for ML Drift decode passes (`seq_len == 1`,
// `cache_len > 0`): `pos` is the INT32 `[1, 1, 1, 4]` `kv_write_pos`
// placeholder, and `key_caches` / `value_caches` are populated per KV-owner
// layer with the outputs written directly into the device caches.
template <class... Mixins>
struct Gemma4GraphKvWrites {
  Tensor<Mixins...> pos = TensorHandle::Invalid();
  std::vector<Tensor<Mixins...>> key_caches;
  std::vector<Tensor<Mixins...>> value_caches;
};

// Converts a `Config` clamp range to the common transformer-block type.
inline std::optional<common::ActivationClampRange> ToCommonClamp(
    const std::optional<StaticClampRange>& range) {
  if (!range.has_value()) return std::nullopt;
  return common::ActivationClampRange{range->min, range->max};
}

// Builds one layer's GeGLU MLP (`mlp.{gate,up,down}_proj.weight`).
template <class... Mixins>
absl::StatusOr<Tensor<Mixins...>> DenseGeGluMlp(
    const Tensor<Mixins...>& input, TensorMapping& weights, int layer_idx,
    const common::GatedMlpClamps& clamps = {}) {
  graph::ScopeGuard scope("geglu_mlp", absl::StrCat("layer_", layer_idx));
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx)).Bind("input", input);
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> gate_proj,
                              weights.Get(weights::MlpGateProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> up_proj,
                              weights.Get(weights::MlpUpProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> down_proj,
                              weights.Get(weights::MlpDownProj(layer_idx)));
  scope.Bind("gate_proj", gate_proj)
      .Bind("up_proj", up_proj)
      .Bind("down_proj", down_proj);
  Tensor output = common::GatedMlp(input, gate_proj, up_proj, down_proj,
                                   FFNActivation::kGeluApproximate, clamps);
  scope.Bind("output", output);
  return output;
}

// Builds the parallel routed GeGLU MoE branch of Gemma 4 (`26B-A4B`).
// `residual` is the pre-FFN hidden state (`[batch, seq_len, hidden_size]`),
// which feeds both the router (`rmsnorm_no_scale(residual) * router.scale /
// sqrt(hidden_size)`) and `pre_feedforward_layernorm_2(residual)` for the
// experts.
template <class... Mixins>
absl::StatusOr<Tensor<Mixins...>> SparseMoeBranch(
    const Tensor<Mixins...>& residual, const Config& config,
    TensorMapping& weights, int layer_idx, const Tensor<Mixins...>& eps) {
  graph::ScopeGuard scope("gemma4_sparse_moe",
                          absl::StrCat("layer_", layer_idx));
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
      .Bind("residual", residual);

  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> pre_norm_2,
      weights.Get(weights::PreFeedforwardLayerNorm2(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> post_norm_2,
      weights.Get(weights::PostFeedforwardLayerNorm2(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> router_scale,
      weights.Get(weights::MoeRouterScale(layer_idx)));

  // Router input: scale-free RMSNorm(residual) * (router.scale /
  // sqrt(hidden_size)).
  Tensor<Mixins...> inv_sqrt_hidden(
      {.type = Type::kFP32,
       .shape = {1, 1, 1},
       .buffer = 1.0f / std::sqrt(static_cast<float>(config.hidden_size))});
  Tensor<Mixins...> scaled_router_weight =
      Mul(Reshape(router_scale, {1, 1, config.hidden_size}), inv_sqrt_hidden);
  Tensor<Mixins...> router_normed =
      RmsNorm(residual, Tensor<Mixins...>(TensorHandle::Invalid()), eps);
  Tensor<Mixins...> router_input = Mul(router_normed, scaled_router_weight);

  common::SparseMoeGatedMlpWeights<Mixins...> moe_w;
  moe_w.router_input = router_input;
  LRT_TENSOR_ASSIGN_OR_RETURN(moe_w.router_gate,
                              weights.Get(weights::MoeRouterGate(layer_idx)));
  if (absl::StatusOr<Tensor<Mixins...>> per_exp_scale =
          weights.Get(weights::MoePerExpertScale(layer_idx));
      per_exp_scale.ok()) {
    moe_w.per_expert_scale = *std::move(per_exp_scale);
  }

  absl::StatusOr<Tensor<Mixins...>> gate_exps =
      weights.Get(weights::MoeGateExps(layer_idx));
  absl::StatusOr<Tensor<Mixins...>> up_exps =
      weights.Get(weights::MoeUpExps(layer_idx));
  absl::StatusOr<Tensor<Mixins...>> down_exps =
      weights.Get(weights::MoeDownExps(layer_idx));
  if (gate_exps.ok() && up_exps.ok() && down_exps.ok()) {
    moe_w.gate_exps = *std::move(gate_exps);
    moe_w.up_exps = *std::move(up_exps);
    moe_w.down_exps = *std::move(down_exps);
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        Tensor<Mixins...> fused_gu,
        weights.Get(weights::MoeFusedGateUpExps(layer_idx)));
    if (!common::kHasMlDriftMixin<Mixins...> &&
        common::ScopedEmitFusedSparseMoeOp::IsEnabled()) {
      // Keep `[num_experts * 2 * moe_inter, hidden_size]` fused when emitting
      // `SparseMoeGatedMlpOperation` so CUDA avoids slicing and duplicating
      // gigabytes of expert weights on CPU host RAM.
      moe_w.gate_exps = common::Flatten3dConstantFcWeight(fused_gu);
      moe_w.up_exps = Tensor<Mixins...>(TensorHandle::Invalid());
    } else {
      auto split_gu = common::SplitFusedGateUpConstantFcWeights(
          fused_gu, config.num_experts);
      if (!split_gu.has_value()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Failed to split fused Gemma 4 MoE gate_up_proj for layer ",
            layer_idx));
      }
      moe_w.gate_exps = std::move(split_gu->first);
      moe_w.up_exps = std::move(split_gu->second);
    }
    if (down_exps.ok()) {
      moe_w.down_exps = *std::move(down_exps);
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          Tensor<Mixins...> fused_down,
          weights.Get(weights::MoeFusedDownExps(layer_idx)));
      moe_w.down_exps = common::Flatten3dConstantFcWeight(fused_down);
    }
  }

  Tensor<Mixins...> moe_in = RmsNorm(residual, pre_norm_2, eps);
  common::SparseMoeGatedMlpConfig moe_cfg{
      .num_experts = config.num_experts,
      .num_experts_per_tok = config.top_k_experts,
      .hidden_size = config.hidden_size,
      .moe_intermediate_size = config.moe_intermediate_size,
      .use_sigmoid_gating = false,
      .norm_topk_prob = true,
      .norm_eps = config.rms_norm_eps,
      .routed_scaling_factor = 1.0f,
      .activation = FFNActivation::kGeluApproximate,
  };
  Tensor<Mixins...> moe_raw = common::SparseMoeGatedMlp(moe_in, moe_cfg, moe_w);
  Tensor<Mixins...> moe_out = RmsNorm(moe_raw, post_norm_2, eps);
  scope.Bind("output", moe_out);
  return moe_out;
}

// Precomputes combined Per-Layer Input Embeddings (`[batch, seq_len,
// num_ple_layers * ple_dim]`) when `config.HasPle()` is true. When
// `num_ple_layers < config.num_hidden_layers` (KV-only prefix prefill), slices
// `per_layer_model_projection` and `per_layer_inputs` to the leading
// `num_ple_layers` layers.
template <class... Mixins>
absl::StatusOr<Tensor<Mixins...>> PreparePerLayerInputs(
    const Tensor<Mixins...>& hidden, const Tensor<Mixins...>& per_layer_inputs,
    const Tensor<Mixins...>& eps, const Config& config, TensorMapping& weights,
    int batch, int seq_len, int num_ple_layers) {
  const int ple_dim = config.hidden_size_per_layer_input;
  const int active_ple_dim = num_ple_layers * ple_dim;
  if (!per_layer_inputs.GetStatus().ok()) {
    return absl::InvalidArgumentError(
        "Gemma 4 config with hidden_size_per_layer_input > 0 requires "
        "inputs.per_layer_inputs");
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> model_proj_w,
                              weights.Get(weights::kPerLayerModelProjection));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> proj_norm_w,
                              weights.Get(weights::kPerLayerProjectionNorm));

  Tensor<Mixins...> proj_input = common::MaybeClamp(
      hidden, ToCommonClamp(config.per_layer_model_projection_input_clamp));
  Tensor<Mixins...> proj_raw = TensorHandle::Invalid();
  if (num_ple_layers < config.num_hidden_layers) {
    if (auto sliced_w = common::SliceLeadingRowsConstantFcWeight(
            model_proj_w, active_ple_dim);
        sliced_w.has_value()) {
      proj_raw = FullyConnected(proj_input, *sliced_w);
    } else {
      proj_raw = Slice(FullyConnected(proj_input, model_proj_w), {0, 0, 0},
                       {batch, seq_len, active_ple_dim});
    }
  } else {
    proj_raw = FullyConnected(proj_input, model_proj_w);
  }

  Tensor<Mixins...> ple_tok_in =
      num_ple_layers < config.num_hidden_layers
          ? Slice(per_layer_inputs, {0, 0, 0}, {batch, seq_len, active_ple_dim})
          : per_layer_inputs;
  return common::PerLayerInputPrep(proj_raw, ple_tok_in, proj_norm_w, eps,
                                   batch, seq_len, num_ple_layers, ple_dim,
                                   config.hidden_size, config.rms_norm_eps);
}

// Builds only the K/V cache update for the final KV-owner layer `l` during
// KV-only prefix prefill (skipping Q projection, attention, output projection,
// FFN, PLE, and `layer_scalar`, which have no persistent consumers for prefix
// tokens `0..S-2`).
template <class... Mixins>
absl::Status BuildGemma4LayerKvOnly(const Tensor<Mixins...>& hidden, int l,
                                    int batch, int seq_len,
                                    const Gemma4Inputs<Mixins...>& inputs,
                                    TensorMapping& weights,
                                    const Config& config,
                                    const Tensor<Mixins...>& eps,
                                    Gemma4Outputs<Mixins...>& outputs) {
  const LayerType layer_type = config.GetLayerType(l);
  const bool is_global = (layer_type == LayerType::kFullAttention);
  const int head_dim = config.LayerHeadDim(l);
  const int num_kv_heads = config.LayerNumKvHeads(l);
  const bool use_k_as_v = config.LayerUseKAsV(l);
  const float rope_proportion =
      is_global ? config.global_partial_rotary_factor : 1.0f;

  graph::ScopeGuard layer_scope("decoder_layer_kv_only",
                                absl::StrCat("layer_", l));
  layer_scope.Attr("layer_idx", static_cast<int64_t>(l))
      .Attr("layer_type", LayerTypeName(layer_type))
      .Bind("input", hidden);

  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> input_norm,
                              weights.Get(weights::InputLayerNorm(l)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> k_proj,
                              weights.Get(weights::AttnKProj(l)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> k_norm,
                              weights.Get(weights::AttnKNorm(l)));
  const LayerActivationClamps* clamps = config.LayerClamps(l);
  Tensor<Mixins...> normed = common::MaybeClamp(
      RmsNorm(hidden, input_norm, eps),
      clamps != nullptr ? ToCommonClamp(clamps->qkv_input) : std::nullopt);

  Tensor<Mixins...> k_raw = FullyConnected(normed, k_proj);
  k_raw = Reshape(k_raw, {batch, seq_len, num_kv_heads, head_dim});
  Tensor<Mixins...> k = RmsNorm(k_raw, k_norm, eps);

  const Tensor<Mixins...>& rope_cos =
      (is_global || !inputs.local_rope_cos.GetStatus().ok())
          ? inputs.rope_cos
          : inputs.local_rope_cos;
  const Tensor<Mixins...>& rope_sin =
      (is_global || !inputs.local_rope_sin.GetStatus().ok())
          ? inputs.rope_sin
          : inputs.local_rope_sin;
  Tensor<Mixins...> xnn_rope_w = TensorHandle::Invalid();
  if constexpr (common::kHasXnnpackMixin<Mixins...>) {
    if (rope_cos.GetStatus().ok() && rope_sin.GetStatus().ok()) {
      xnn_rope_w = common::TryBuildXnnpackRopeWeights(rope_cos, rope_sin,
                                                      seq_len, head_dim);
    }
  }
  if (xnn_rope_w.GetStatus().ok()) {
    k = common::ApplyXnnpackNthcRoPE(k, xnn_rope_w, head_dim);
    k = Transpose(k, {0, 2, 1, 3});
  } else {
    k = Transpose(k, {0, 2, 1, 3});
    if (rope_cos.GetStatus().ok() && rope_sin.GetStatus().ok()) {
      k = common::ApplyPartialOrFullRoPE(k, rope_cos, rope_sin, head_dim,
                                         rope_proportion);
    }
  }

  Tensor<Mixins...> v = k_raw;
  if (!use_k_as_v) {
    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> v_proj,
                                weights.Get(weights::AttnVProj(l)));
    v = Reshape(FullyConnected(normed, v_proj),
                {batch, seq_len, num_kv_heads, head_dim});
  }
  v = RmsNorm(v, Tensor<Mixins...>(TensorHandle::Invalid()), eps);
  v = Transpose(v, {0, 2, 1, 3});

  outputs.key_caches[l] = k;
  outputs.value_caches[l] = v;
  return absl::OkStatus();
}

// Builds a single Gemma 4 decoder layer `l` (attention + dense/MoE FFN +
// optional PLE residual + optional `layer_scalar`). When `precomputed_normed`
// is valid, skips computing `input_layernorm(hidden)`. When `next_norm_w` is
// valid and `next_normed_out != nullptr`, fuses the layer's trailing residual
// norm + `Add` + optional `layer_scalar` with the next norm (`input_layernorm`
// of layer `l + 1`, or `final_norm`), returning the un-normed residual only
// when `emit_layer_hidden` is true.
template <class... Mixins>
absl::StatusOr<Tensor<Mixins...>> BuildGemma4Layer(
    Tensor<Mixins...> hidden, int l, int batch, int seq_len,
    const Gemma4Inputs<Mixins...>& inputs, TensorMapping& weights,
    const Config& config, const Tensor<Mixins...>& eps,
    const Tensor<Mixins...>& ple_all,
    std::vector<Tensor<Mixins...>>& layer_key_all,
    std::vector<Tensor<Mixins...>>& layer_value_all,
    Gemma4Outputs<Mixins...>& outputs,
    Gemma4GraphKvWrites<Mixins...>* kv_writes = nullptr,
    const Tensor<Mixins...>& precomputed_normed =
        Tensor<Mixins...>(TensorHandle::Invalid()),
    const Tensor<Mixins...>& next_norm_w =
        Tensor<Mixins...>(TensorHandle::Invalid()),
    bool emit_layer_hidden = true,
    Tensor<Mixins...>* next_normed_out = nullptr,
    bool last_token_output_only = false) {
  const LayerType layer_type = config.GetLayerType(l);
  const bool is_global = (layer_type == LayerType::kFullAttention);
  const bool is_kv_shared = config.IsKvSharedLayer(l);
  const int head_dim = config.LayerHeadDim(l);
  const int num_kv_heads = config.LayerNumKvHeads(l);
  const bool slice_last_after_kv =
      last_token_output_only && !is_kv_shared && seq_len > 1;

  graph::ScopeGuard layer_scope("decoder_layer", absl::StrCat("layer_", l));
  layer_scope.Attr("layer_idx", static_cast<int64_t>(l))
      .Attr("layer_type", LayerTypeName(layer_type))
      .Bind("input", hidden);

  // 1. Pre-attention RMSNorm + Self-Attention + Post-attention RMSNorm.
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> post_attn_norm,
                              weights.Get(weights::PostAttentionLayerNorm(l)));
  const LayerActivationClamps* clamps = config.LayerClamps(l);
  Tensor<Mixins...> normed = precomputed_normed;
  if (normed == TensorHandle::Invalid()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> input_norm,
                                weights.Get(weights::InputLayerNorm(l)));
    normed = RmsNorm(hidden, input_norm, eps);
  }

  common::GqaAttentionConfig attn_cfg{
      .num_attention_heads = config.num_attention_heads,
      .num_key_value_heads = num_kv_heads,
      .head_dim = head_dim,
      .rotary_dim = head_dim,
      .rope_proportion = is_global ? config.global_partial_rotary_factor : 1.0f,
      .scale = 1.0f,
      .rms_norm_eps = config.rms_norm_eps,
      .gated_q_proj = false,
      .use_k_as_v = config.LayerUseKAsV(l),
      .value_rms_norm = true,
      .is_causal = true,
      .sliding_window = is_global ? 0 : config.sliding_window,
      .last_token_output_only = slice_last_after_kv,
      .qkv_input_clamp =
          clamps != nullptr ? ToCommonClamp(clamps->qkv_input) : std::nullopt,
      .o_input_clamp =
          clamps != nullptr ? ToCommonClamp(clamps->o_input) : std::nullopt,
  };
  common::GqaAttentionWeights<Mixins...> attn_w;
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_w.q_proj,
                              weights.Get(weights::AttnQProj(l)));
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_w.o_proj,
                              weights.Get(weights::AttnOProj(l)));
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_w.q_norm,
                              weights.Get(weights::AttnQNorm(l)));

  Tensor<Mixins...> key_cache = TensorHandle::Invalid();
  Tensor<Mixins...> value_cache = TensorHandle::Invalid();
  Tensor<Mixins...> shared_key_all = TensorHandle::Invalid();
  Tensor<Mixins...> shared_value_all = TensorHandle::Invalid();
  Tensor<Mixins...> shared_key = TensorHandle::Invalid();
  Tensor<Mixins...> shared_value = TensorHandle::Invalid();
  if (is_kv_shared) {
    const int src_layer = config.SharedKvSourceLayer(l);
    if (src_layer < 0 || !layer_key_all[src_layer].GetStatus().ok() ||
        !layer_value_all[src_layer].GetStatus().ok()) {
      return absl::InternalError(absl::StrCat(
          "Missing shared KV source layer ", src_layer, " for layer ", l));
    }
    shared_key_all = layer_key_all[src_layer];
    shared_value_all = layer_value_all[src_layer];
    shared_key = outputs.key_caches[src_layer];
    shared_value = outputs.value_caches[src_layer];
    if (src_layer < static_cast<int>(inputs.key_caches.size())) {
      key_cache = inputs.key_caches[src_layer];
    }
    if (src_layer < static_cast<int>(inputs.value_caches.size())) {
      value_cache = inputs.value_caches[src_layer];
    }
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(attn_w.k_proj,
                                weights.Get(weights::AttnKProj(l)));
    LRT_TENSOR_ASSIGN_OR_RETURN(attn_w.k_norm,
                                weights.Get(weights::AttnKNorm(l)));
    if (!attn_cfg.use_k_as_v) {
      LRT_TENSOR_ASSIGN_OR_RETURN(attn_w.v_proj,
                                  weights.Get(weights::AttnVProj(l)));
    }
    if (l < static_cast<int>(inputs.key_caches.size())) {
      key_cache = inputs.key_caches[l];
    }
    if (l < static_cast<int>(inputs.value_caches.size())) {
      value_cache = inputs.value_caches[l];
    }
  }

  const Tensor<Mixins...>& attn_mask =
      (is_global || !inputs.local_attention_mask.GetStatus().ok())
          ? inputs.attention_mask
          : inputs.local_attention_mask;
  const Tensor<Mixins...>& rope_cos =
      (is_global || !inputs.local_rope_cos.GetStatus().ok())
          ? inputs.rope_cos
          : inputs.local_rope_cos;
  const Tensor<Mixins...>& rope_sin =
      (is_global || !inputs.local_rope_sin.GetStatus().ok())
          ? inputs.rope_sin
          : inputs.local_rope_sin;

  const Tensor<Mixins...> kv_write_pos = (!is_kv_shared && kv_writes != nullptr)
                                             ? kv_writes->pos
                                             : TensorHandle::Invalid();
  LRT_TENSOR_ASSIGN_OR_RETURN(
      common::GqaAttentionOutput<Mixins...> attn,
      common::GqaAttention(normed, attn_mask, rope_cos, rope_sin, key_cache,
                           value_cache, attn_cfg, attn_w, eps, shared_key_all,
                           shared_value_all, shared_key, shared_value,
                           kv_write_pos));
  if (!is_kv_shared) {
    outputs.key_caches[l] = attn.key;
    outputs.value_caches[l] = attn.value;
    layer_key_all[l] = attn.key_all;
    layer_value_all[l] = attn.value_all;
    if (kv_writes != nullptr && attn.key_cache_write.GetStatus().ok() &&
        attn.value_cache_write.GetStatus().ok()) {
      kv_writes->key_caches[l] = attn.key_cache_write;
      kv_writes->value_caches[l] = attn.value_cache_write;
    }
  }
  int post_attn_seq_len = seq_len;
  Tensor<Mixins...> layer_ple_all = ple_all;
  if (slice_last_after_kv) {
    if (attn.output.GetShape().size() == 3 && attn.output.GetShape()[1] > 1) {
      attn.output = Slice(attn.output, {0, seq_len - 1, 0},
                          {batch, 1, config.hidden_size});
    }
    hidden = Slice(hidden, {0, seq_len - 1, 0}, {batch, 1, config.hidden_size});
    if (config.HasPle() && ple_all.GetStatus().ok()) {
      const Shape& ps = ple_all.GetShape();
      layer_ple_all = Slice(ple_all, {0, seq_len - 1, 0}, {ps[0], 1, ps[2]});
    }
    post_attn_seq_len = 1;
  }

  // 2. Feed-forward (dense GeGLU MLP, plus parallel Sparse MoE on 26B-A4B).
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> pre_ffn_norm,
                              weights.Get(weights::PreFeedforwardLayerNorm(l)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> post_ffn_norm,
      weights.Get(weights::PostFeedforwardLayerNorm(l)));
  auto [mlp_in, ffn_residual] =
      common::RmsNormResidualRmsNorm(attn.output, hidden, post_attn_norm,
                                     pre_ffn_norm, eps, config.rms_norm_eps);
  hidden = ffn_residual;
  common::GatedMlpClamps mlp_clamps;
  if (clamps != nullptr) {
    mlp_clamps.gate_up_input = ToCommonClamp(clamps->mlp_gate_up_input);
    mlp_clamps.down_input = ToCommonClamp(clamps->mlp_down_input);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> ffn_out,
                              DenseGeGluMlp(mlp_in, weights, l, mlp_clamps));
  if (config.IsMoe()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        Tensor<Mixins...> post_ffn_norm_1,
        weights.Get(weights::PostFeedforwardLayerNorm1(l)));
    Tensor<Mixins...> mlp_branch = RmsNorm(ffn_out, post_ffn_norm_1, eps);
    LRT_TENSOR_ASSIGN_OR_RETURN(
        Tensor<Mixins...> moe_branch,
        SparseMoeBranch(ffn_residual, config, weights, l, eps));
    ffn_out = Add(moe_branch, mlp_branch);
  }

  Tensor<Mixins...> layer_scalar = TensorHandle::Invalid();
  if (absl::StatusOr<Tensor<Mixins...>> ls =
          weights.Get(weights::LayerScalar(l));
      ls.ok()) {
    layer_scalar = *std::move(ls);
  }
  const bool fuse_next_norm =
      next_norm_w.GetStatus().ok() && next_normed_out != nullptr;

  // 3. Per-Layer Input Embedding (PLE) residual gate + projection + optional
  //    `layer_scalar` (+ optional fused next RMSNorm).
  if (config.HasPle()) {
    ffn_out = RmsNorm(ffn_out, post_ffn_norm, eps);
    hidden = Add(ffn_out, ffn_residual);
    const int ple_dim = config.hidden_size_per_layer_input;
    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> ple_gate_w,
                                weights.Get(weights::PerLayerInputGate(l)));
    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> ple_proj_w,
                                weights.Get(weights::PerLayerProjection(l)));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        Tensor<Mixins...> ple_post_norm_w,
        weights.Get(weights::PostPerLayerInputNorm(l)));
    Tensor<Mixins...> ple_gate_in = common::MaybeClamp(
        hidden, clamps != nullptr ? ToCommonClamp(clamps->ple_gate_input)
                                  : std::nullopt);
    Tensor<Mixins...> gated = common::PleGateSliceMul(
        FullyConnected(ple_gate_in, ple_gate_w), layer_ple_all, l, ple_dim,
        batch, post_attn_seq_len);
    gated = common::MaybeClamp(
        gated, clamps != nullptr ? ToCommonClamp(clamps->ple_proj_input)
                                 : std::nullopt);
    Tensor<Mixins...> proj = FullyConnected(gated, ple_proj_w);
    if (fuse_next_norm) {
      auto [next_normed, next_hidden] = common::RmsNormResidualRmsNorm(
          proj, hidden, ple_post_norm_w, next_norm_w, eps, config.rms_norm_eps,
          layer_scalar, emit_layer_hidden);
      *next_normed_out = std::move(next_normed);
      hidden = std::move(next_hidden);
    } else {
      Tensor<Mixins...> ple_out = RmsNorm(proj, ple_post_norm_w, eps);
      hidden = Add(ple_out, hidden);
      if (layer_scalar.GetStatus().ok()) {
        if constexpr (common::kHasMlDriftMixin<Mixins...>) {
          hidden = Mul(hidden, layer_scalar);
        } else {
          hidden = Mul(hidden, Reshape(layer_scalar, {1, 1, 1}));
        }
      }
    }
  } else if (fuse_next_norm) {
    auto [next_normed, next_hidden] = common::RmsNormResidualRmsNorm(
        ffn_out, ffn_residual, post_ffn_norm, next_norm_w, eps,
        config.rms_norm_eps, layer_scalar, emit_layer_hidden);
    *next_normed_out = std::move(next_normed);
    hidden = std::move(next_hidden);
  } else {
    ffn_out = RmsNorm(ffn_out, post_ffn_norm, eps);
    hidden = Add(ffn_out, ffn_residual);
    if (layer_scalar.GetStatus().ok()) {
      if constexpr (common::kHasMlDriftMixin<Mixins...>) {
        hidden = Mul(hidden, layer_scalar);
      } else {
        hidden = Mul(hidden, Reshape(layer_scalar, {1, 1, 1}));
      }
    }
  }
  if (hidden.GetStatus().ok()) {
    layer_scope.Bind("output", hidden);
  }
  return hidden;
}

// Builds the Gemma 4 text decoder forward graph. When `kv_only_prefix` is true
// on a KV-sharing model (`num_kv_shared_layers > 0`), runs only layers
// `0..last_owner - 1` fully plus K/V-only on `last_owner`, slices
// `per_layer_model_projection` to `last_owner` layers, and skips KV-shared
// upper layers, `final_norm`, and `lm_head`.
template <class... Mixins>
absl::StatusOr<Gemma4Outputs<Mixins...>> BuildGemma4Graph(
    const Gemma4Inputs<Mixins...>& inputs, TensorMapping& weights,
    const Config& config, bool last_token_logits_only = false,
    bool kv_only_prefix = false,
    Gemma4GraphKvWrites<Mixins...>* kv_writes = nullptr) {
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  const Shape& emb_shape = inputs.embedded_input.GetShape();
  const int batch = emb_shape[0];
  const int seq_len = emb_shape[1];
  ABSL_VLOG(4) << "Building Gemma 4 graph, seq_len=" << seq_len
               << ", kv_only_prefix=" << kv_only_prefix;

  const bool run_kv_only = kv_only_prefix && config.num_kv_shared_layers > 0 &&
                           config.FirstKvSharedLayerIdx() > 0;
  const int last_owner = config.FirstKvSharedLayerIdx() - 1;
  const int num_ple_layers =
      run_kv_only ? last_owner : config.num_hidden_layers;

  graph::ScopeGuard model_scope("gemma4_decoder", "gemma4");
  model_scope.Attr("vocab_size", static_cast<int64_t>(config.vocab_size))
      .Attr("hidden_size", static_cast<int64_t>(config.hidden_size))
      .Attr("num_hidden_layers", static_cast<int64_t>(config.num_hidden_layers))
      .Bind("embedded_input", inputs.embedded_input);

  Tensor<Mixins...> eps(
      {.type = Type::kFP32, .shape = {1}, .buffer = config.rms_norm_eps});
  Tensor<Mixins...> embed_scale(
      {.type = Type::kFP32,
       .shape = {1, 1, 1},
       .buffer = std::sqrt(static_cast<float>(config.hidden_size))});
  Tensor<Mixins...> hidden = Mul(inputs.embedded_input, embed_scale);

  // Precompute combined Per-Layer Input Embeddings (`[batch, seq_len,
  // num_ple_layers * ple_dim]`) when `config.HasPle()` is true.
  Tensor<Mixins...> ple_all = TensorHandle::Invalid();
  if (config.HasPle() && num_ple_layers > 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ple_all,
        PreparePerLayerInputs(hidden, inputs.per_layer_inputs, eps, config,
                              weights, batch, seq_len, num_ple_layers));
  }

  Gemma4Outputs<Mixins...> outputs;
  for (auto* list : {&outputs.key_caches, &outputs.value_caches,
                     &outputs.conv_states, &outputs.recurrent_states}) {
    list->assign(config.num_hidden_layers,
                 Tensor<Mixins...>(TensorHandle::Invalid()));
  }
  if (kv_writes != nullptr) {
    kv_writes->key_caches.assign(config.num_hidden_layers,
                                 Tensor<Mixins...>(TensorHandle::Invalid()));
    kv_writes->value_caches.assign(config.num_hidden_layers,
                                   Tensor<Mixins...>(TensorHandle::Invalid()));
  }

  // Full-sequence `(key_all, value_all)` tensors of non-shared layers, reused
  // by KV-shared layers (`l >= config.FirstKvSharedLayerIdx()`).
  std::vector<Tensor<Mixins...>> layer_key_all(
      config.num_hidden_layers, Tensor<Mixins...>(TensorHandle::Invalid()));
  std::vector<Tensor<Mixins...>> layer_value_all(
      config.num_hidden_layers, Tensor<Mixins...>(TensorHandle::Invalid()));

  if (run_kv_only) {
    Tensor<Mixins...> precomputed_normed = TensorHandle::Invalid();
    for (int l = 0; l < last_owner; ++l) {
      Tensor<Mixins...> next_norm_w = TensorHandle::Invalid();
      if (l + 1 < last_owner) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            next_norm_w, weights.Get(weights::InputLayerNorm(l + 1)));
      }
      Tensor<Mixins...> next_normed = TensorHandle::Invalid();
      LRT_TENSOR_ASSIGN_OR_RETURN(
          hidden, BuildGemma4Layer(
                      hidden, l, batch, seq_len, inputs, weights, config, eps,
                      ple_all, layer_key_all, layer_value_all, outputs,
                      static_cast<Gemma4GraphKvWrites<Mixins...>*>(nullptr),
                      precomputed_normed, next_norm_w,
                      /*emit_layer_hidden=*/true, &next_normed));
      precomputed_normed = std::move(next_normed);
    }
    LRT_TENSOR_RETURN_IF_ERROR(BuildGemma4LayerKvOnly(hidden, last_owner, batch,
                                                      seq_len, inputs, weights,
                                                      config, eps, outputs));
    // Placeholder logits handle required by `BuildDecoderForwardGraph`; callers
    // run KV-only prefix passes with `skip_logits = true`.
    outputs.logits = Reshape(
        Slice(outputs.key_caches[last_owner], {0, 0, 0, 0}, {1, 1, 1, 1}),
        {1, 1, 1});
    return outputs;
  }

  const bool early_slice_shared =
      last_token_logits_only && !run_kv_only && seq_len > 1 &&
      config.num_kv_shared_layers > 0 && config.FirstKvSharedLayerIdx() > 0;
  const bool slice_last_owner_output =
      last_token_logits_only && !run_kv_only && seq_len > 1;
  const int last_full_seq_layer =
      early_slice_shared ? last_owner : (config.num_hidden_layers - 1);
  const int first_shared = config.FirstKvSharedLayerIdx();
  Gemma4Inputs<Mixins...> shared_inputs = inputs;
  Tensor<Mixins...> shared_ple_all = ple_all;
  int layer_seq_len = seq_len;
  const Gemma4Inputs<Mixins...>* active_inputs = &inputs;
  const Tensor<Mixins...>* active_ple_all = &ple_all;

  auto slice_last_token = [&](const Tensor<Mixins...>& t) -> Tensor<Mixins...> {
    if (!t.GetStatus().ok()) return t;
    const Shape& s = t.GetShape();
    if (s.size() == 4 && s[2] == seq_len) {
      return Slice(t, {0, 0, seq_len - 1, 0}, {s[0], s[1], 1, -1});
    }
    if (s.size() == 3 && s[1] == seq_len) {
      return Slice(t, {0, seq_len - 1, 0}, {s[0], 1, s[2]});
    }
    if (s.size() == 2 && s[0] == seq_len) {
      return Slice(t, {seq_len - 1, 0}, {1, s[1]});
    }
    return t;
  };

  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> final_norm,
                              weights.Get(weights::kFinalNorm));
  Tensor<Mixins...> precomputed_normed = TensorHandle::Invalid();
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    if (early_slice_shared && l == first_shared) {
      if (hidden.GetShape().size() == 3 && hidden.GetShape()[1] > 1) {
        hidden =
            Slice(hidden, {0, seq_len - 1, 0}, {batch, 1, config.hidden_size});
      }
      if (config.HasPle()) {
        shared_ple_all = slice_last_token(ple_all);
      }
      shared_inputs.attention_mask = slice_last_token(inputs.attention_mask);
      shared_inputs.local_attention_mask =
          slice_last_token(inputs.local_attention_mask);
      shared_inputs.rope_cos = slice_last_token(inputs.rope_cos);
      shared_inputs.rope_sin = slice_last_token(inputs.rope_sin);
      shared_inputs.local_rope_cos = slice_last_token(inputs.local_rope_cos);
      shared_inputs.local_rope_sin = slice_last_token(inputs.local_rope_sin);
      active_inputs = &shared_inputs;
      active_ple_all = &shared_ple_all;
      layer_seq_len = 1;
      precomputed_normed = TensorHandle::Invalid();
    }
    const bool layer_last_token_only =
        slice_last_owner_output && l == last_full_seq_layer;
    Tensor<Mixins...> next_norm_w = TensorHandle::Invalid();
    bool emit_layer_hidden = true;
    if (l + 1 < config.num_hidden_layers) {
      if (!(early_slice_shared && l + 1 == first_shared)) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            next_norm_w, weights.Get(weights::InputLayerNorm(l + 1)));
      }
    } else if (!(last_token_logits_only && layer_seq_len > 1)) {
      next_norm_w = final_norm;
      emit_layer_hidden = false;
    }
    Tensor<Mixins...> next_normed = TensorHandle::Invalid();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        hidden, BuildGemma4Layer(
                    hidden, l, batch, layer_seq_len, *active_inputs, weights,
                    config, eps, *active_ple_all, layer_key_all,
                    layer_value_all, outputs, kv_writes, precomputed_normed,
                    next_norm_w, emit_layer_hidden, &next_normed,
                    layer_last_token_only));
    precomputed_normed = std::move(next_normed);
  }

  Tensor<Mixins...> final_hidden = precomputed_normed;
  if (final_hidden == TensorHandle::Invalid()) {
    if (!hidden.GetStatus().ok()) {
      final_hidden = hidden;
    } else {
      Tensor<Mixins...> logits_hidden = hidden;
      const Shape& hidden_shape = hidden.GetShape();
      if (last_token_logits_only && hidden_shape.size() == 3 &&
          hidden_shape[1] > 1) {
        logits_hidden = Slice(hidden, {0, hidden_shape[1] - 1, 0},
                              {hidden_shape[0], 1, hidden_shape[2]});
      }
      final_hidden = RmsNorm(logits_hidden, final_norm, eps);
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> lm_head,
                              weights.Get(weights::kEmbedTokens));
  // XNNPACK packs each FullyConnected weight single-threaded; row blocks of
  // the 262144-row tied head pack in parallel (~1.1 s -> ~0.15 s on E2B).
  Tensor<Mixins...> logits = [&]() -> Tensor<Mixins...> {
    if constexpr (common::kHasXnnpackMixin<Mixins...>) {
      return common::RowShardedFullyConnected(
          final_hidden, lm_head,
          common::transformer_blocks_internal::DefaultCpuLmHeadShards());
    } else {
      return FullyConnected(final_hidden, lm_head);
    }
  }();
  if (config.final_logit_softcapping > 0.0f) {
    const float cap = config.final_logit_softcapping;
    Tensor<Mixins...> inv_cap(
        {.type = Type::kFP32, .shape = {1, 1, 1}, .buffer = 1.0f / cap});
    Tensor<Mixins...> cap_t(
        {.type = Type::kFP32, .shape = {1, 1, 1}, .buffer = cap});
    logits = Mul(Tanh(Mul(logits, inv_cap)), cap_t);
  }
  outputs.logits = logits;
  model_scope.Bind("final_norm", final_norm)
      .Bind("lm_head", lm_head)
      .Bind("logits", outputs.logits);
  return outputs;
}

}  // namespace litert::tensor::models::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_GRAPH_H_
