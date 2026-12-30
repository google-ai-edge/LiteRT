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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_GRAPH_H_

// LFM2 / LFM2.5 text decoder as a Tensor API graph.
//
// Architecture (LiquidAI/LFM2.5-1.2B-Instruct, transformers `modeling_lfm2`):
//   * 16 layers: 10 gated short-conv blocks + 6 GQA attention blocks
//     (attention at {2, 5, 8, 10, 12, 14});
//   * pre-norm residual blocks: x += mixer(operator_norm(x));
//     x += swiglu(ffn_norm(x)); final `embedding_norm`; tied lm_head;
//   * attention: 32 heads / 8 KV heads, head_dim 64, per-head RMSNorm on q and
//     k, full rotate-half RoPE (theta 1e6), scale 1/sqrt(head_dim), no gate;
//   * short conv: B, C, x = chunk(in_proj(x)); y = out_proj(C *
//     causal_dwconv_k3(B * x)); the conv window of the last `kernel - 1`
//     tokens of `B * x` is the layer's carried state.
//
// Weight conventions: RMSNorm weights are plain scales; the conv filter is
// consumed as a `[1, 1, kernel, hidden]` depthwise filter (see
// `weights::RegisterCheckpointHooks`). Built from Tier-1 ops and the shared
// transformer ops on CPU, with fused ML Drift GPU ops (`Lfm2ShortConv`,
// `Lfm2GqaQkvPrep`, `Lfm2GqaSdpa`, `Lfm2SwiGluMlpGateUp`) when `MlDriftMixinTag`
// is present.

#include <cstddef>
#include <cstdint>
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
#include "tensor/models/lfm2/lfm2_config.h"
#include "tensor/models/lfm2/lfm2_ops.h"  // IWYU pragma: export
#include "tensor/models/lfm2/lfm2_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::lfm2 {

using ::litert::tensor::examples::TensorMapping;

// Graph placeholders and outputs of one forward pass (the model-agnostic
// decoder I/O). For LFM2, `key_caches` / `value_caches` apply to attention
// layers and `conv_states` (window `[batch, kernel - 1, hidden]`) to conv
// layers; `recurrent_states` are unused.
template <class... Mixins>
using Lfm2Inputs = common::DecoderInputs<Mixins...>;
template <class... Mixins>
using Lfm2Outputs = common::DecoderOutputs<Mixins...>;

template <class... Mixins>
struct AttentionOutput {
  Tensor<Mixins...> output;
  Tensor<Mixins...> key;    // [batch, num_key_value_heads, seq_len, head_dim]
  Tensor<Mixins...> value;  // [batch, num_key_value_heads, seq_len, head_dim]
};

// Grouped-query attention with per-head QK-norm and full RoPE:
//   q = RoPE(rmsnorm(q_proj(x))); k = RoPE(rmsnorm(k_proj(x)));
//   out = out_proj(SDPA(q, [cache; k], [cache; v])).
template <class... Mixins>
absl::StatusOr<AttentionOutput<Mixins...>> Attention(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& attention_mask,
    const Tensor<Mixins...>& cos, const Tensor<Mixins...>& sin,
    const Tensor<Mixins...>& key_cache, const Tensor<Mixins...>& value_cache,
    const Config& config, TensorMapping& weights, int layer_idx,
    const Tensor<Mixins...>& eps) {
  graph::ScopeGuard scope("attention", absl::StrCat("layer_", layer_idx));
  const int num_heads = config.num_attention_heads;
  const int num_kv_heads = config.num_key_value_heads;
  const int head_dim = config.HeadDim();
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
      .Attr("num_attention_heads", static_cast<int64_t>(num_heads))
      .Attr("num_key_value_heads", static_cast<int64_t>(num_kv_heads))
      .Attr("head_dim", static_cast<int64_t>(head_dim))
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

  common::GqaAttentionConfig attn_cfg{
      .num_attention_heads = num_heads,
      .num_key_value_heads = num_kv_heads,
      .head_dim = head_dim,
      .rotary_dim = config.RotaryDim(),
      .rms_norm_eps = config.norm_eps,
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
}

template <class... Mixins>
struct ShortConvOutput {
  Tensor<Mixins...> output;
  Tensor<Mixins...> conv_state;  // [batch, kernel - 1, hidden]
};

// Gated short convolution (LFM2 "conv" layer):
//   B, C, x = chunk(in_proj(h), 3)      (each [batch, seq_len, hidden])
//   u = B * x
//   y = causal_dwconv([conv_state; u])  (kernel `conv_L_cache`, no bias)
//   out = out_proj(C * y);  conv_state' = last `kernel - 1` rows of u
// `conv_state_in` may be invalid (start of sequence: zero window).
template <class... Mixins>
absl::StatusOr<ShortConvOutput<Mixins...>> ShortConv(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& conv_state_in,
    const Config& config, TensorMapping& weights, int layer_idx) {
  graph::ScopeGuard scope("short_conv", absl::StrCat("layer_", layer_idx));
  const Shape& input_shape = input.GetShape();
  const int batch = input_shape[0];
  const int seq_len = input_shape[1];
  const int hidden = config.hidden_size;
  const int kernel = config.conv_L_cache;
  const int state_len = config.ConvStateLen();
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
      .Attr("kernel", static_cast<int64_t>(kernel))
      .Bind("input", input)
      .Bind("conv_state_in", conv_state_in);

  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> in_proj,
                              weights.Get(weights::ConvInProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> conv_filter,
                              weights.Get(weights::ConvFilter(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> out_proj,
                              weights.Get(weights::ConvOutProj(layer_idx)));
  if (conv_filter.GetShape() != Shape{1, 1, kernel, hidden}) {
    return absl::InvalidArgumentError(
        absl::StrCat("short-conv filter of layer ", layer_idx,
                     " must be [1, 1, kernel, hidden] (load it through "
                     "weights::RegisterCheckpointHooks)."));
  }
  scope.Bind("in_proj", in_proj)
      .Bind("conv1d", conv_filter)
      .Bind("out_proj", out_proj);

  // in_proj output channels are ordered [B, C, x] (torch `chunk(3, dim=-2)`
  // after the transpose to channels-first).
  Tensor bcx = FullyConnected(input, in_proj);  // [batch, seq_len, 3 * hidden]
  if constexpr (kHasMlDriftMixin<Mixins...>) {
    auto [y, conv_state_out] =
        Lfm2ShortConv(bcx, conv_state_in, conv_filter, batch, seq_len, hidden,
                      kernel);
    Tensor output = FullyConnected(y, out_proj);
    scope.Bind("output", output).Bind("conv_state_out", conv_state_out);
    return ShortConvOutput<Mixins...>{output, conv_state_out};
  }
  Tensor b = Slice(bcx, {0, 0, 0}, {batch, seq_len, hidden});
  Tensor c = Slice(bcx, {0, 0, hidden}, {batch, seq_len, hidden});
  Tensor x = Slice(bcx, {0, 0, 2 * hidden}, {batch, seq_len, hidden});
  Tensor u = Mul(b, x);

  Tensor<Mixins...> conv_state = conv_state_in;
  if (!conv_state.GetStatus().ok()) {
    conv_state = Tensor<Mixins...>(
        {.name = absl::StrCat("layer_", layer_idx, "_zero_conv_state"),
         .type = Type::kFP32,
         .shape = {batch, state_len, hidden},
         .buffer = std::vector<float>(
             static_cast<size_t>(batch) * state_len * hidden, 0.0f)});
  }
  Tensor conv_input = Concatenation({conv_state, u}, /*axis=*/1);
  Tensor conv_state_out =
      Slice(conv_input, {0, seq_len, 0}, {batch, state_len, hidden});
  Tensor conv_out = DepthwiseConv2D(
      Reshape(conv_input, {batch, 1, seq_len + state_len, hidden}), conv_filter,
      /*stride_h=*/1, /*stride_w=*/1, kPaddingValid);
  Tensor y = Mul(c, Reshape(conv_out, {batch, seq_len, hidden}));
  Tensor output = FullyConnected(y, out_proj);
  scope.Bind("output", output).Bind("conv_state_out", conv_state_out);
  return ShortConvOutput<Mixins...>{output, conv_state_out};
}

// SwiGLU MLP: w2(silu(w1 x) * w3 x).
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
  Tensor output = common::GatedMlp(input, gate_proj, up_proj, down_proj);
  scope.Bind("output", output);
  return output;
}

// Sparse Mixture-of-Experts SwiGLU MLP (`lfm2_moe` layers `l >=
// num_dense_layers`). Supports all three checkpoint layouts:
//   1. Stacked 2D/3D `gate_exps`, `up_exps`, `down_exps` (GGUF `lfm2moe` and
//      `DeclareWeights`);
//   2. Fused `gate_up_proj` + `down_proj` (HF transformers v5 `.safetensors`);
//   3. Per-expert `experts.{e}.w1/w3/w2.weight` (HF transformers v4
//      `.safetensors`).
template <class... Mixins>
absl::StatusOr<Tensor<Mixins...>> MoeMlp(const Tensor<Mixins...>& input,
                                         const Config& config,
                                         TensorMapping& weights,
                                         int layer_idx) {
  graph::ScopeGuard scope("sparse_moe_mlp", absl::StrCat("layer_", layer_idx));
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx)).Bind("input", input);

  common::SparseMoeGatedMlpWeights<Mixins...> moe_w;
  LRT_TENSOR_ASSIGN_OR_RETURN(moe_w.router_gate,
                              weights.Get(weights::MoeRouterGate(layer_idx)));
  if (config.use_expert_bias) {
    if (auto bias_or = weights.Get(weights::MoeExpertBias(layer_idx));
        bias_or.ok()) {
      moe_w.expert_bias = *bias_or;
    }
  }

  auto gate_exps_or = weights.Get(weights::MoeGateExps(layer_idx));
  auto up_exps_or = weights.Get(weights::MoeUpExps(layer_idx));
  auto down_exps_or = weights.Get(weights::MoeDownExps(layer_idx));
  if (gate_exps_or.ok() && up_exps_or.ok() && down_exps_or.ok()) {
    moe_w.gate_exps = *gate_exps_or;
    moe_w.up_exps = *up_exps_or;
    moe_w.down_exps = *down_exps_or;
  } else if (auto fused_gu_or =
                 weights.Get(weights::MoeFusedGateUpExps(layer_idx));
             fused_gu_or.ok()) {
    Tensor<Mixins...> fused_gu = *fused_gu_or;
    auto split_gu =
        common::SplitFusedGateUpConstantFcWeights(fused_gu, config.num_experts);
    if (!split_gu.has_value()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Failed to split fused MoE gate_up_proj for layer ", layer_idx));
    }
    moe_w.gate_exps = std::move(split_gu->first);
    moe_w.up_exps = std::move(split_gu->second);
    LRT_TENSOR_ASSIGN_OR_RETURN(
        Tensor<Mixins...> fused_down,
        weights.Get(weights::MoeFusedDownExps(layer_idx)));
    moe_w.down_exps = common::Flatten3dConstantFcWeight(fused_down);
  } else {
    std::vector<Tensor<Mixins...>> gate_list;
    std::vector<Tensor<Mixins...>> up_list;
    std::vector<Tensor<Mixins...>> down_list;
    gate_list.reserve(config.num_experts);
    up_list.reserve(config.num_experts);
    down_list.reserve(config.num_experts);
    for (int e = 0; e < config.num_experts; ++e) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          Tensor<Mixins...> ge,
          weights.Get(weights::MoeExpertGateProj(layer_idx, e)));
      LRT_TENSOR_ASSIGN_OR_RETURN(
          Tensor<Mixins...> ue,
          weights.Get(weights::MoeExpertUpProj(layer_idx, e)));
      LRT_TENSOR_ASSIGN_OR_RETURN(
          Tensor<Mixins...> de,
          weights.Get(weights::MoeExpertDownProj(layer_idx, e)));
      gate_list.push_back(std::move(ge));
      up_list.push_back(std::move(ue));
      down_list.push_back(std::move(de));
    }
    // Keep `out_dim_multiple = 1` so expert rows stay tightly packed.
    auto gate_cat = common::TryConcatConstantFcWeights(
        absl::MakeConstSpan(gate_list), /*out_dim_multiple=*/1);
    auto up_cat = common::TryConcatConstantFcWeights(
        absl::MakeConstSpan(up_list), /*out_dim_multiple=*/1);
    auto down_cat = common::TryConcatConstantFcWeights(
        absl::MakeConstSpan(down_list), /*out_dim_multiple=*/1);
    if (!gate_cat.has_value() || !up_cat.has_value() || !down_cat.has_value()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Failed to concatenate per-expert MoE weights for layer ",
          layer_idx));
    }
    moe_w.gate_exps = std::move(*gate_cat);
    moe_w.up_exps = std::move(*up_cat);
    moe_w.down_exps = std::move(*down_cat);
  }

  common::SparseMoeGatedMlpConfig moe_cfg{
      .num_experts = config.num_experts,
      .num_experts_per_tok = config.num_experts_per_tok,
      .hidden_size = config.hidden_size,
      .moe_intermediate_size = config.moe_intermediate_size,
      .use_sigmoid_gating = true,
      .norm_topk_prob = config.norm_topk_prob,
      .norm_eps = config.norm_eps,
      .routed_scaling_factor = config.routed_scaling_factor,
      .activation = FFNActivation::kSwish,
  };
  Tensor<Mixins...> output = common::SparseMoeGatedMlp(input, moe_cfg, moe_w);
  scope.Bind("output", output);
  return output;
}

// Builds the text decoder: embeddings -> N x (norm, mixer, norm, MLP) ->
// norm -> lm_head.
template <class... Mixins>
absl::StatusOr<Lfm2Outputs<Mixins...>> BuildLfm2Graph(
    const Lfm2Inputs<Mixins...>& inputs, TensorMapping& weights,
    const Config& config, bool last_token_logits_only = false) {
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  ABSL_VLOG(4) << "Building LFM2 graph, seq_len="
               << inputs.embedded_input.GetShape()[1];

  graph::ScopeGuard model_scope("lfm2_decoder", "lfm2");
  model_scope.Attr("vocab_size", static_cast<int64_t>(config.vocab_size))
      .Attr("hidden_size", static_cast<int64_t>(config.hidden_size))
      .Attr("ffn_dim", static_cast<int64_t>(config.FfnDim()))
      .Attr("num_hidden_layers", static_cast<int64_t>(config.num_hidden_layers))
      .Attr("num_attention_heads",
            static_cast<int64_t>(config.num_attention_heads))
      .Attr("num_key_value_heads",
            static_cast<int64_t>(config.num_key_value_heads))
      .Attr("head_dim", static_cast<int64_t>(config.HeadDim()))
      .Attr("conv_L_cache", static_cast<int64_t>(config.conv_L_cache))
      .Attr("norm_eps", config.norm_eps)
      .Attr("rope_theta", config.rope_theta)
      .Bind("embedded_input", inputs.embedded_input);

  Tensor<Mixins...> eps(
      {.type = Type::kFP32, .shape = {1}, .buffer = config.norm_eps});
  Tensor<Mixins...> hidden = inputs.embedded_input;

  Lfm2Outputs<Mixins...> outputs;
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
    graph::ScopeGuard layer_scope("decoder_layer",
                                  absl::StrCat("layer_", layer_idx));
    layer_scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
        .Attr("layer_type", LayerTypeName(layer_type))
        .Bind("input", hidden);

    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> operator_norm,
                                weights.Get(weights::OperatorNorm(layer_idx)));
    layer_scope.Bind("operator_norm", operator_norm);
    Tensor normed = RmsNorm(hidden, operator_norm, eps);

    Tensor<Mixins...> mixed;
    if (layer_type == LayerType::kFullAttention) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          AttentionOutput<Mixins...> attn,
          Attention(normed, inputs.attention_mask, inputs.rope_cos,
                    inputs.rope_sin,
                    optional_input(inputs.key_caches, layer_idx),
                    optional_input(inputs.value_caches, layer_idx), config,
                    weights, layer_idx, eps));
      mixed = attn.output;
      outputs.key_caches[layer_idx] = attn.key;
      outputs.value_caches[layer_idx] = attn.value;
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          ShortConvOutput<Mixins...> conv,
          ShortConv(normed, optional_input(inputs.conv_states, layer_idx),
                    config, weights, layer_idx));
      mixed = conv.output;
      outputs.conv_states[layer_idx] = conv.conv_state;
    }
    hidden = Add(hidden, mixed);

    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> ffn_norm,
                                weights.Get(weights::FfnNorm(layer_idx)));
    layer_scope.Bind("ffn_norm", ffn_norm);
    Tensor mlp_in = RmsNorm(hidden, ffn_norm, eps);
    Tensor<Mixins...> mlp_out;
    if (config.IsMoeLayer(layer_idx)) {
      LRT_TENSOR_ASSIGN_OR_RETURN(mlp_out,
                                  MoeMlp(mlp_in, config, weights, layer_idx));
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(mlp_out, Mlp(mlp_in, weights, layer_idx));
    }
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
  // Tied embeddings: the [vocab, hidden] table is the lm_head weight.
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> lm_head,
                              weights.Get(weights::kEmbedTokens));
  outputs.logits = FullyConnected(final_hidden, lm_head);
  model_scope.Bind("final_norm", final_norm)
      .Bind("lm_head", lm_head)
      .Bind("logits", outputs.logits);
  return outputs;
}

}  // namespace litert::tensor::models::lfm2

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_GRAPH_H_
