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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_GRAPH_H_

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_ops.h"  // IWYU pragma: export
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

// Qwen3.5 text decoder as a Tensor API graph.
//
// Status (see README.md for the architecture card and the gap list):
//   * full_attention layers: gated GQA with QK-norm and partial RoPE — built.
//   * linear_attention layers (Gated DeltaNet): built in the recurrent form
//     (decode, and prefills of up to `kMaxRecurrentPrefillTokens`); the
//     chunked form for long prefills is the remaining gap, reported by
//     `BuildQwen3_5Graph` as kUnimplemented with `GatedDeltaNetGapMessage`.
//   * MLP (SwiGLU), norms, tied lm_head — built.
//
// Weight conventions: norm weights are consumed as plain scales (HF stores
// the zero-centered ones as `1 + w`, see `weights::NormOffsetHooks`), and the
// Gated DeltaNet conv is consumed as a `[1, 1, kernel, conv_dim]` depthwise
// filter (see `weights::Conv1dLayoutHooks`).
namespace litert::tensor::models::qwen3_5 {

using ::litert::tensor::examples::TensorMapping;

// Longest prefill the unrolled (recurrent) Gated DeltaNet handles. Longer
// prefills need the chunked form of the delta rule, which is not lowered yet;
// see `GatedDeltaNetGapMessage`.
inline constexpr int kMaxRecurrentPrefillTokens = 64;

// Graph placeholders and outputs of one forward pass: the model-agnostic
// decoder I/O of `models/common/decoder_forward_pass.h`. For Qwen3.5,
// `key_caches` / `value_caches` apply to full_attention layers and
// `conv_states` / `recurrent_states` (conv window `[batch, kernel - 1,
// LinearConvDim()]`, recurrent state `[batch, num_value_heads, key_head_dim,
// value_head_dim]`) to linear_attention (Gated DeltaNet) layers.
template <class... Mixins>
using Qwen3_5Inputs = common::DecoderInputs<Mixins...>;
template <class... Mixins>
using Qwen3_5Outputs = common::DecoderOutputs<Mixins...>;

// Describes what is still missing for Gated DeltaNet layers: the chunked form
// of the delta rule for long prefills. Decode and prefills of up to
// `kMaxRecurrentPrefillTokens` tokens use the unrolled recurrence.
inline std::string GatedDeltaNetGapMessage(const Config& config, int layer_idx,
                                           int seq_len) {
  return absl::StrCat(
      "layer ", layer_idx, " is linear_attention (Gated DeltaNet) and the ",
      "prefill is ", seq_len, " tokens long; only the recurrent form is ",
      "lowered, which is unrolled per token and capped at ",
      kMaxRecurrentPrefillTokens, " tokens. Missing: the chunked delta rule ",
      "(chunk 64) over the state [batch, ", config.linear_num_value_heads, ", ",
      config.linear_key_head_dim, ", ", config.linear_value_head_dim,
      "]. Reference: export_hf/model_ext/qwen3_5/gated_delta_rule.py.");
}

template <class... Mixins>
struct AttentionOutput {
  Tensor<Mixins...> output;
  Tensor<Mixins...> key;    // [batch, num_key_value_heads, seq_len, head_dim]
  Tensor<Mixins...> value;  // [batch, num_key_value_heads, seq_len, head_dim]
};

// Gated grouped-query attention of a full_attention layer:
//   q, gate = split(q_proj(x)); q = RoPE(q_norm(q)); k = RoPE(k_norm(k));
//   out = o_proj(SDPA(q, [cache; k], [cache; v]) * sigmoid(gate)).
template <class... Mixins>
absl::StatusOr<AttentionOutput<Mixins...>> GatedAttention(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& attention_mask,
    const Tensor<Mixins...>& cos, const Tensor<Mixins...>& sin,
    const Tensor<Mixins...>& key_cache, const Tensor<Mixins...>& value_cache,
    const Config& config, TensorMapping& weights, int layer_idx,
    const Tensor<Mixins...>& eps) {
  graph::ScopeGuard scope("gated_attention", absl::StrCat("layer_", layer_idx));
  const int num_heads = config.num_attention_heads;
  const int num_kv_heads = config.num_key_value_heads;
  const int head_dim = config.head_dim;
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
      .Attr("num_attention_heads", static_cast<int64_t>(num_heads))
      .Attr("num_key_value_heads", static_cast<int64_t>(num_kv_heads))
      .Attr("head_dim", static_cast<int64_t>(head_dim))
      .Attr("rotary_dim", static_cast<int64_t>(config.RotaryDim()))
      .Attr("attn_output_gate",
            config.attn_output_gate ? int64_t{1} : int64_t{0})
      .Bind("input", input)
      .Bind("attention_mask", attention_mask)
      .Bind("cos", cos)
      .Bind("sin", sin)
      .Bind("key_cache", key_cache)
      .Bind("value_cache", value_cache);

  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> q_proj,
                              weights.Get(weights::AttnQProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> k_proj,
                              weights.Get(weights::AttnKProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> v_proj,
                              weights.Get(weights::AttnVProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> o_proj,
                              weights.Get(weights::AttnOProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> q_norm,
                              weights.Get(weights::AttnQNorm(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> k_norm,
                              weights.Get(weights::AttnKNorm(layer_idx)));
  scope.Bind("q_proj", q_proj)
      .Bind("k_proj", k_proj)
      .Bind("v_proj", v_proj)
      .Bind("o_proj", o_proj)
      .Bind("q_norm", q_norm)
      .Bind("k_norm", k_norm);

  if constexpr (!kHasExecutionPlanMixin<Mixins...>) {
    common::GqaAttentionConfig attn_cfg{
        .num_attention_heads = num_heads,
        .num_key_value_heads = num_kv_heads,
        .head_dim = head_dim,
        .rotary_dim = config.RotaryDim(),
        .rms_norm_eps = config.rms_norm_eps,
        .gated_q_proj = config.attn_output_gate,
    };
    common::GqaAttentionWeights<Mixins...> attn_weights{
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .o_proj = o_proj,
        .q_norm = q_norm,
        .k_norm = k_norm,
    };
    LRT_TENSOR_ASSIGN_OR_RETURN(
        common::GqaAttentionOutput<Mixins...> attn,
        common::GqaAttention(input, attention_mask, cos, sin, key_cache,
                             value_cache, attn_cfg, attn_weights, eps));
    scope.Bind("output", attn.output)
        .Bind("key", attn.key)
        .Bind("value", attn.value);
    return AttentionOutput<Mixins...>{attn.output, attn.key, attn.value};
  } else {
    const Shape& input_shape = input.GetShape();
    const int batch = input_shape[0];
    const int seq_len = input_shape[1];

    // Query and output gate share `q_proj`: per head [query, gate].
    Tensor q_raw = FullyConnected(input, q_proj);
    Tensor<Mixins...> q;
    Tensor<Mixins...> gate = TensorHandle::Invalid();
    if (config.attn_output_gate) {
      std::tie(q, gate) =
          SplitQGate(q_raw, batch, seq_len, num_heads, head_dim);
    } else {
      q = Reshape(q_raw, {batch, seq_len, num_heads, head_dim});
    }
    q = Transpose(q, {0, 2, 1, 3});

    Tensor k = FullyConnected(input, k_proj);
    k = Reshape(k, {batch, seq_len, num_kv_heads, head_dim});
    k = Transpose(k, {0, 2, 1, 3});

    std::tie(q, k) = DualQkNorm(q, k, q_norm, k_norm, eps, config.rms_norm_eps);
    q = PartialRoPE(q, cos, sin, config.RotaryDim());
    k = PartialRoPE(k, cos, sin, config.RotaryDim());

    Tensor v = FullyConnected(input, v_proj);
    v = Reshape(v, {batch, seq_len, num_kv_heads, head_dim});
    v = Transpose(v, {0, 2, 1, 3});

    // Live-length KV: attend over [cache; current] without a fixed capacity.
    Tensor<Mixins...> k_all = k;
    Tensor<Mixins...> v_all = v;
    if (key_cache.GetStatus().ok() && value_cache.GetStatus().ok() &&
        key_cache.GetShape().size() == 4 && key_cache.GetShape()[2] > 0) {
      k_all = Concatenation({key_cache, k}, /*axis=*/2);
      v_all = Concatenation({value_cache, v}, /*axis=*/2);
    }

    const int num_groups = num_heads / num_kv_heads;
    if (num_groups > 1) {
      k_all = RepeatKVHeads(k_all, num_groups);
      v_all = RepeatKVHeads(v_all, num_groups);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    Tensor context =
        ScaledDotProductAttention(q, k_all, v_all, attention_mask, scale);
    context = Transpose(context, {0, 2, 1, 3});
    context = Reshape(context, {batch, seq_len, num_heads * head_dim});
    if (config.attn_output_gate) {
      context = SigmoidGate(context, gate);
    }

    Tensor output = FullyConnected(context, o_proj);
    scope.Bind("output", output).Bind("key", k).Bind("value", v);
    return AttentionOutput<Mixins...>{output, k, v};
  }
}

template <class... Mixins>
struct GatedDeltaNetOutput {
  Tensor<Mixins...> output;
  Tensor<Mixins...> conv_state;       // [batch, kernel - 1, conv_dim]
  Tensor<Mixins...> recurrent_state;  // [batch, heads, key_dim, value_dim]
};

// Gated DeltaNet (linear_attention) layer, recurrent form:
//
//   qkv = silu(causal_dwconv([conv_state; in_proj_qkv(x)]))
//   q, k = l2norm(q) / sqrt(Dk), l2norm(k);  beta = sigmoid(in_proj_b(x))
//   g = -exp(A_log) * softplus(in_proj_a(x) + dt_bias)
//   per token:  S = S * exp(g);  S += k^T (beta * (v - k S));  o = q S
//   out = out_proj(rmsnorm(o) * silu(in_proj_z(x)))
//
// The recurrence is unrolled over the sequence, so this is the decode path
// and a prefill path for short sequences (<= kMaxRecurrentPrefillTokens); the
// chunked form for long prefills is not lowered yet. `conv_state` /
// `recurrent_state` may be invalid (start of sequence).
template <class... Mixins>
absl::StatusOr<GatedDeltaNetOutput<Mixins...>> GatedDeltaNet(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& conv_state_in,
    const Tensor<Mixins...>& recurrent_state_in, const Config& config,
    TensorMapping& weights, int layer_idx, const Tensor<Mixins...>& eps) {
  graph::ScopeGuard scope("gated_deltanet", absl::StrCat("layer_", layer_idx));
  const Shape& input_shape = input.GetShape();
  const int seq_len = input_shape[1];
  // ML Drift lowers the chunked delta rule for power-of-two prefill chunks.
  // `QWEN3_5_ALLOW_LONG_GDN_CHUNK=1` lets other non-CPU backends whose fused
  // GatedDeltaNet kernel runs the chunked delta rule for any length (e.g.
  // CUDA) opt in to long prefills; CPU backends always keep the recurrent
  // guard.
  constexpr bool kIsCpuBackend = common::kHasXnnpackMixin<Mixins...> ||
                                 common::kHasYnnpackMixin<Mixins...>;
  const char* allow_long_env = std::getenv("QWEN3_5_ALLOW_LONG_GDN_CHUNK");
  const bool allow_long_gpu_chunk =
      (kHasMlDriftMixin<Mixins...> &&
       (seq_len == 128 || seq_len == 256 || seq_len == 512 ||
        seq_len == 1024)) ||
      (!kHasMlDriftMixin<Mixins...> && !kIsCpuBackend &&
       allow_long_env != nullptr && absl::string_view(allow_long_env) == "1");
  if (seq_len > kMaxRecurrentPrefillTokens && !allow_long_gpu_chunk) {
    return absl::UnimplementedError(
        GatedDeltaNetGapMessage(config, layer_idx, seq_len));
  }
  const int num_k_heads = config.linear_num_key_heads;
  const int num_v_heads = config.linear_num_value_heads;
  const int k_dim = config.linear_key_head_dim;
  const int v_dim = config.linear_value_head_dim;
  const int conv_dim = config.LinearConvDim();
  const int kernel = config.linear_conv_kernel_dim;
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
      .Attr("linear_num_key_heads", static_cast<int64_t>(num_k_heads))
      .Attr("linear_num_value_heads", static_cast<int64_t>(num_v_heads))
      .Attr("linear_key_head_dim", static_cast<int64_t>(k_dim))
      .Attr("linear_value_head_dim", static_cast<int64_t>(v_dim))
      .Attr("linear_conv_kernel_dim", static_cast<int64_t>(kernel))
      .Bind("input", input)
      .Bind("conv_state_in", conv_state_in)
      .Bind("recurrent_state_in", recurrent_state_in);

  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> in_proj_qkv,
      weights.Get(weights::LinearAttnInProjQkv(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> in_proj_z,
      weights.Get(weights::LinearAttnInProjZ(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> in_proj_b,
      weights.Get(weights::LinearAttnInProjB(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> in_proj_a,
      weights.Get(weights::LinearAttnInProjA(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> conv_filter,
      weights.Get(weights::LinearAttnConv1d(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> a_log,
                              weights.Get(weights::LinearAttnALog(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> dt_bias,
      weights.Get(weights::LinearAttnDtBias(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> gated_norm,
                              weights.Get(weights::LinearAttnNorm(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> out_proj,
      weights.Get(weights::LinearAttnOutProj(layer_idx)));
  if (conv_filter.GetShape() != Shape{1, 1, kernel, conv_dim}) {
    return absl::InvalidArgumentError(
        absl::StrCat("Gated DeltaNet conv weight of layer ", layer_idx,
                     " must be [1, 1, kernel, conv_dim] (load it through "
                     "weights::Conv1dLayoutHooks)."));
  }
  scope.Bind("in_proj_qkv", in_proj_qkv)
      .Bind("in_proj_z", in_proj_z)
      .Bind("in_proj_b", in_proj_b)
      .Bind("in_proj_a", in_proj_a)
      .Bind("conv1d", conv_filter)
      .Bind("a_log", a_log)
      .Bind("dt_bias", dt_bias)
      .Bind("norm", gated_norm)
      .Bind("out_proj", out_proj);

  // Projections.
  Tensor<Mixins...> mixed_qkv;
  Tensor<Mixins...> z;
  Tensor<Mixins...> a;
  Tensor<Mixins...> b;
  bool fused_qkvz = false;
  bool fused_ab = false;
  if constexpr (kHasMlDriftMixin<Mixins...>) {
    // Prefer one FullyConnected for [qkv; z; a; b], zero-padded to a multiple
    // of 128 output channels when all four matrices share the same dtype /
    // quantization scheme (e.g. uniform Q4_0 or FP32). In GGUF checkpoints
    // (`Qwen3.5-27B-Q4_0.gguf`), `in_proj_qkv` and `in_proj_z` are blockwise
    // Q4_0 (`kI4`) while `in_proj_a` and `in_proj_b` are Q8_0 (`kI8`), so
    // 4-way concatenation is rejected due to mixed types; in that case, fuse
    // `[qkv; z]` (`kI4`) and `[a; b]` (`kI8`) into two `FullyConnected` ops
    // instead of four separate GEMVs/GEMMs per GDN layer.
    const Tensor<Mixins...> gdn_weights[] = {in_proj_qkv, in_proj_z, in_proj_a,
                                             in_proj_b};
    if (auto qkvzab_proj = TryConcatConstantFcWeights(
            absl::MakeConstSpan(gdn_weights), /*out_dim_multiple=*/128);
        qkvzab_proj.has_value()) {
      Tensor<Mixins...> qkvzab = FullyConnected(input, *qkvzab_proj);
      mixed_qkv = qkvzab;
      z = qkvzab;
      a = qkvzab;
      b = qkvzab;
      fused_qkvz = true;
      fused_ab = true;
    } else {
      const Tensor<Mixins...> qkvz_weights[] = {in_proj_qkv, in_proj_z};
      if (auto qkvz_proj = TryConcatConstantFcWeights(
              absl::MakeConstSpan(qkvz_weights), /*out_dim_multiple=*/128);
          qkvz_proj.has_value()) {
        Tensor<Mixins...> qkvz = FullyConnected(input, *qkvz_proj);
        mixed_qkv = qkvz;
        z = qkvz;
        fused_qkvz = true;
      }
      if (config.linear_num_value_heads % 4 == 0) {
        const Tensor<Mixins...> ab_weights[] = {in_proj_a, in_proj_b};
        if (auto ab_proj = TryConcatConstantFcWeights(
                absl::MakeConstSpan(ab_weights), /*out_dim_multiple=*/1);
            ab_proj.has_value()) {
          Tensor<Mixins...> ab = FullyConnected(input, *ab_proj);
          a = ab;
          b = ab;
          fused_ab = true;
        }
      }
    }
  }
  if (!fused_qkvz) {
    mixed_qkv = FullyConnected(input, in_proj_qkv);  // [B, T, conv_dim]
    z = FullyConnected(input, in_proj_z);            // [B, T, value_dim]
  }
  if (!fused_ab) {
    std::tie(a, b) = SsmProjAb(input, in_proj_a, in_proj_b);  // [B, T, Hv] each
  }

  // Causal depthwise conv over the sequence + SiLU, then the recurrent delta
  // rule + gated RMSNorm.
  auto [o, conv_state_out, state] = GatedDeltaNetConvRecurrent(
      mixed_qkv, conv_state_in, conv_filter, z, a, b, recurrent_state_in,
      a_log, dt_bias, gated_norm, config, eps);

  Tensor output = FullyConnected(o, out_proj);
  scope.Bind("output", output)
      .Bind("conv_state_out", conv_state_out)
      .Bind("recurrent_state_out", state);
  return GatedDeltaNetOutput<Mixins...>{output, conv_state_out, state};
}

// SwiGLU MLP: down(silu(gate(x)) * up(x)).
template <class... Mixins>
absl::StatusOr<Tensor<Mixins...>> Mlp(const Tensor<Mixins...>& input,
                                      TensorMapping& weights, int layer_idx) {
  graph::ScopeGuard scope("swiglu_mlp", absl::StrCat("layer_", layer_idx));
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
  if constexpr (!kHasExecutionPlanMixin<Mixins...>) {
    Tensor output = common::GatedMlp(input, gate_proj, up_proj, down_proj);
    scope.Bind("output", output);
    return output;
  } else {
    Tensor intermediate = SwiGluMlpGateUp(input, gate_proj, up_proj);
    Tensor output = FullyConnected(intermediate, down_proj);
    scope.Bind("output", output);
    return output;
  }
}

// Builds the text decoder: embeddings -> N x (norm, mixer, norm, MLP) ->
// norm -> lm_head. Gated DeltaNet layers use the recurrent form; a prefill
// longer than `kMaxRecurrentPrefillTokens` returns kUnimplemented with
// `GatedDeltaNetGapMessage`.
template <class... Mixins>
absl::StatusOr<Qwen3_5Outputs<Mixins...>> BuildQwen3_5Graph(
    const Qwen3_5Inputs<Mixins...>& inputs, TensorMapping& weights,
    const Config& config, bool last_token_logits_only = false) {
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  ABSL_VLOG(4) << "Building Qwen3.5 graph, seq_len="
               << inputs.embedded_input.GetShape()[1];

  graph::ScopeGuard model_scope("qwen3_5_decoder", "qwen3_5");
  model_scope.Attr("vocab_size", static_cast<int64_t>(config.vocab_size))
      .Attr("hidden_size", static_cast<int64_t>(config.hidden_size))
      .Attr("intermediate_size", static_cast<int64_t>(config.intermediate_size))
      .Attr("num_hidden_layers", static_cast<int64_t>(config.num_hidden_layers))
      .Attr("num_attention_heads",
            static_cast<int64_t>(config.num_attention_heads))
      .Attr("num_key_value_heads",
            static_cast<int64_t>(config.num_key_value_heads))
      .Attr("head_dim", static_cast<int64_t>(config.head_dim))
      .Attr("rotary_dim", static_cast<int64_t>(config.RotaryDim()))
      .Attr("attn_output_gate",
            config.attn_output_gate ? int64_t{1} : int64_t{0})
      .Attr("linear_num_key_heads",
            static_cast<int64_t>(config.linear_num_key_heads))
      .Attr("linear_num_value_heads",
            static_cast<int64_t>(config.linear_num_value_heads))
      .Attr("linear_key_head_dim",
            static_cast<int64_t>(config.linear_key_head_dim))
      .Attr("linear_value_head_dim",
            static_cast<int64_t>(config.linear_value_head_dim))
      .Attr("linear_conv_kernel_dim",
            static_cast<int64_t>(config.linear_conv_kernel_dim))
      .Attr("tie_word_embeddings",
            config.tie_word_embeddings ? int64_t{1} : int64_t{0})
      .Attr("rms_norm_eps", config.rms_norm_eps)
      .Attr("rope_theta", config.rope_theta)
      .Bind("embedded_input", inputs.embedded_input);

  Tensor<Mixins...> eps(
      {.type = Type::kFP32, .shape = {1}, .buffer = config.rms_norm_eps});
  Tensor<Mixins...> hidden = inputs.embedded_input;

  Qwen3_5Outputs<Mixins...> outputs;
  for (auto* list : {&outputs.key_caches, &outputs.value_caches,
                     &outputs.conv_states, &outputs.recurrent_states}) {
    list->assign(config.num_hidden_layers,
                 Tensor<Mixins...>(TensorHandle::Invalid()));
  }
  auto optional_input = [&](const std::vector<Tensor<Mixins...>>& list,
                            int layer_idx) {
    return layer_idx < list.size() ? list[layer_idx]
                                   : Tensor<Mixins...>(TensorHandle::Invalid());
  };

  for (int layer_idx = 0; layer_idx < config.num_hidden_layers; ++layer_idx) {
    const LayerType layer_type = config.GetLayerType(layer_idx);
    ABSL_VLOG(4) << "  Layer " << layer_idx << " (" << LayerTypeName(layer_type)
                 << ")";
    graph::ScopeGuard layer_scope("transformer_layer",
                                  absl::StrCat("layer_", layer_idx));
    layer_scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
        .Attr("layer_type", LayerTypeName(layer_type))
        .Bind("input", hidden);

    LRT_TENSOR_ASSIGN_OR_RETURN(
        Tensor<Mixins...> input_norm,
        weights.Get(weights::InputLayerNorm(layer_idx)));
    layer_scope.Bind("input_norm", input_norm);
    Tensor normed = RmsNorm(hidden, input_norm, eps);

    Tensor<Mixins...> mixed;
    if (layer_type == LayerType::kFullAttention) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          AttentionOutput<Mixins...> attn,
          GatedAttention(normed, inputs.attention_mask, inputs.rope_cos,
                         inputs.rope_sin,
                         optional_input(inputs.key_caches, layer_idx),
                         optional_input(inputs.value_caches, layer_idx), config,
                         weights, layer_idx, eps));
      mixed = attn.output;
      outputs.key_caches[layer_idx] = attn.key;
      outputs.value_caches[layer_idx] = attn.value;
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          GatedDeltaNetOutput<Mixins...> gdn,
          GatedDeltaNet(normed, optional_input(inputs.conv_states, layer_idx),
                        optional_input(inputs.recurrent_states, layer_idx),
                        config, weights, layer_idx, eps));
      mixed = gdn.output;
      outputs.conv_states[layer_idx] = gdn.conv_state;
      outputs.recurrent_states[layer_idx] = gdn.recurrent_state;
    }
    hidden = Add(hidden, mixed);

    LRT_TENSOR_ASSIGN_OR_RETURN(
        Tensor<Mixins...> post_norm,
        weights.Get(weights::PostAttentionLayerNorm(layer_idx)));
    layer_scope.Bind("post_attention_norm", post_norm);
    Tensor mlp_in = RmsNorm(hidden, post_norm, eps);
    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> mlp_out,
                                Mlp(mlp_in, weights, layer_idx));
    hidden = Add(hidden, mlp_out);
    layer_scope.Bind("output", hidden);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> final_norm,
                              weights.Get(weights::kFinalNorm));
  Tensor<Mixins...> logits_hidden = hidden;
  const Shape& hidden_shape = hidden.GetShape();
  if (last_token_logits_only && hidden_shape.size() == 3 &&
      hidden_shape[1] > 1) {
    logits_hidden = Slice(hidden, {0, hidden_shape[1] - 1, 0},
                          {hidden_shape[0], 1, hidden_shape[2]});
  }
  Tensor final_hidden = RmsNorm(logits_hidden, final_norm, eps);

  // Tied embeddings reuse the [vocab, hidden] table as the lm_head weight.
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> lm_head,
      weights.Get(config.tie_word_embeddings ? weights::kEmbedTokens
                                             : weights::kLmHead));
  if constexpr (kHasExecutionPlanMixin<Mixins...>) {
    absl::StatusOr<Tensor<Mixins...>> embed_tokens =
        weights.Get(weights::kEmbedTokens);
    if (embed_tokens.ok()) {
      model_scope.Bind("embed_tokens", *embed_tokens);
    }
  } else if (config.tie_word_embeddings) {
    model_scope.Bind("embed_tokens", lm_head);
  }
  outputs.logits = FullyConnected(final_hidden, lm_head);
  model_scope.Bind("final_norm", final_norm)
      .Bind("lm_head", lm_head)
      .Bind("logits", outputs.logits);
  return outputs;
}

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_GRAPH_H_
