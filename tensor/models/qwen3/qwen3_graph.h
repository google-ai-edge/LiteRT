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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_GRAPH_H_

// Dense Qwen3 text decoder as a Tensor API graph.
//
// Architecture (Qwen/Qwen3-0.6B ... 8B, transformers `modeling_qwen3`):
//   * N identical pre-norm layers:
//       x += o_proj(attention(input_layernorm(x)));
//       x += down_proj(silu(gate_proj(h)) * up_proj(h)),
//            h = post_attention_layernorm(x);
//     then the final `model.norm` and the (tied or separate) lm_head;
//   * attention: GQA (e.g. 16 heads / 8 KV heads), head_dim 128, per-head
//     RMSNorm on q and k (`q_norm` / `k_norm`, over head_dim) before a full
//     rotate-half RoPE (theta 1e6), scale 1/sqrt(head_dim), no bias, no gate.
//
// All RMSNorm weights are plain scales. Built from the shared blocks only
// (`common::GqaAttention`, `common::GatedMlp`), which on ML Drift lower to the
// fused GPU kernels (fused QKV / gate-up projections, QK-norm + RoPE prep,
// flash / GEMM prefill and subgroup decode SDPA).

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
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3 {

using ::litert::tensor::examples::TensorMapping;

// Graph placeholders and outputs of one forward pass (the model-agnostic
// decoder I/O). Qwen3 only uses `key_caches` / `value_caches`.
template <class... Mixins>
using Qwen3Inputs = common::DecoderInputs<Mixins...>;
template <class... Mixins>
using Qwen3Outputs = common::DecoderOutputs<Mixins...>;

// Grouped-query attention with per-head QK-norm and full RoPE:
//   q = RoPE(q_norm(q_proj(x))); k = RoPE(k_norm(k_proj(x))); v = v_proj(x);
//   out = o_proj(SDPA(q, [cache; k], [cache; v])).
template <class... Mixins>
absl::StatusOr<common::GqaAttentionOutput<Mixins...>> Attention(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& attention_mask,
    const Tensor<Mixins...>& cos, const Tensor<Mixins...>& sin,
    const Tensor<Mixins...>& key_cache, const Tensor<Mixins...>& value_cache,
    const Config& config, TensorMapping& weights, int layer_idx,
    const Tensor<Mixins...>& eps) {
  graph::ScopeGuard scope("attention", absl::StrCat("layer_", layer_idx));
  scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
      .Attr("num_attention_heads",
            static_cast<int64_t>(config.num_attention_heads))
      .Attr("num_key_value_heads",
            static_cast<int64_t>(config.num_key_value_heads))
      .Attr("head_dim", static_cast<int64_t>(config.head_dim))
      .Bind("input", input)
      .Bind("attention_mask", attention_mask)
      .Bind("cos", cos)
      .Bind("sin", sin)
      .Bind("key_cache", key_cache)
      .Bind("value_cache", value_cache);

  common::GqaAttentionWeights<Mixins...> attn_weights;
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_weights.q_proj,
                              weights.Get(weights::AttnQProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_weights.k_proj,
                              weights.Get(weights::AttnKProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_weights.v_proj,
                              weights.Get(weights::AttnVProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_weights.o_proj,
                              weights.Get(weights::AttnOProj(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_weights.q_norm,
                              weights.Get(weights::AttnQNorm(layer_idx)));
  LRT_TENSOR_ASSIGN_OR_RETURN(attn_weights.k_norm,
                              weights.Get(weights::AttnKNorm(layer_idx)));
  scope.Bind("q_proj", attn_weights.q_proj)
      .Bind("k_proj", attn_weights.k_proj)
      .Bind("v_proj", attn_weights.v_proj)
      .Bind("o_proj", attn_weights.o_proj)
      .Bind("q_norm", attn_weights.q_norm)
      .Bind("k_norm", attn_weights.k_norm);

  const common::GqaAttentionConfig attn_config{
      .num_attention_heads = config.num_attention_heads,
      .num_key_value_heads = config.num_key_value_heads,
      .head_dim = config.head_dim,
      .rotary_dim = config.RotaryDim(),
      .rms_norm_eps = config.rms_norm_eps,
  };
  LRT_TENSOR_ASSIGN_OR_RETURN(
      common::GqaAttentionOutput<Mixins...> attn,
      common::GqaAttention(input, attention_mask, cos, sin, key_cache,
                           value_cache, attn_config, attn_weights, eps));
  scope.Bind("output", attn.output)
      .Bind("key", attn.key)
      .Bind("value", attn.value);
  return attn;
}

// SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x)).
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
  Tensor<Mixins...> output =
      common::GatedMlp(input, gate_proj, up_proj, down_proj);
  scope.Bind("output", output);
  return output;
}

// Single Qwen3 transformer layer `layer_idx` (pre-norm GQA attention + pre-norm
// SwiGLU MLP).
template <class... Mixins>
absl::StatusOr<Tensor<Mixins...>> BuildQwen3Layer(
    Tensor<Mixins...> hidden, int layer_idx,
    const Qwen3Inputs<Mixins...>& inputs, TensorMapping& weights,
    const Config& config, const Tensor<Mixins...>& eps,
    Qwen3Outputs<Mixins...>& outputs) {
  graph::ScopeGuard layer_scope("decoder_layer",
                                absl::StrCat("layer_", layer_idx));
  layer_scope.Attr("layer_idx", static_cast<int64_t>(layer_idx))
      .Bind("input", hidden);

  auto optional_input = [](const std::vector<Tensor<Mixins...>>& list,
                           int idx) {
    return idx < static_cast<int>(list.size())
               ? list[idx]
               : Tensor<Mixins...>(TensorHandle::Invalid());
  };

  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> input_layernorm,
                              weights.Get(weights::InputLayerNorm(layer_idx)));
  layer_scope.Bind("input_layernorm", input_layernorm);
  Tensor<Mixins...> normed = RmsNorm(hidden, input_layernorm, eps);
  LRT_TENSOR_ASSIGN_OR_RETURN(
      common::GqaAttentionOutput<Mixins...> attn,
      Attention(normed, inputs.attention_mask, inputs.rope_cos, inputs.rope_sin,
                optional_input(inputs.key_caches, layer_idx),
                optional_input(inputs.value_caches, layer_idx), config, weights,
                layer_idx, eps));
  outputs.key_caches[layer_idx] = attn.key;
  outputs.value_caches[layer_idx] = attn.value;
  hidden = Add(hidden, attn.output);

  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> post_attention_layernorm,
      weights.Get(weights::PostAttentionLayerNorm(layer_idx)));
  layer_scope.Bind("post_attention_layernorm", post_attention_layernorm);
  Tensor<Mixins...> mlp_in = RmsNorm(hidden, post_attention_layernorm, eps);
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Mixins...> mlp_out,
                              Mlp(mlp_in, weights, layer_idx));
  hidden = Add(hidden, mlp_out);
  layer_scope.Bind("output", hidden);
  return hidden;
}

// Builds the text decoder: embeddings -> N x (norm, attention, norm, MLP) ->
// norm -> lm_head. With `last_token_logits_only`, a multi-token pass computes
// the final norm and the lm_head for the last position only.
template <class... Mixins>
absl::StatusOr<Qwen3Outputs<Mixins...>> BuildQwen3Graph(
    const Qwen3Inputs<Mixins...>& inputs, TensorMapping& weights,
    const Config& config, bool last_token_logits_only = false) {
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  ABSL_VLOG(4) << "Building Qwen3 graph, seq_len="
               << inputs.embedded_input.GetShape()[1];

  graph::ScopeGuard model_scope("qwen3_decoder", "qwen3");
  model_scope.Attr("vocab_size", static_cast<int64_t>(config.vocab_size))
      .Attr("hidden_size", static_cast<int64_t>(config.hidden_size))
      .Attr("intermediate_size", static_cast<int64_t>(config.intermediate_size))
      .Attr("num_hidden_layers", static_cast<int64_t>(config.num_hidden_layers))
      .Attr("num_attention_heads",
            static_cast<int64_t>(config.num_attention_heads))
      .Attr("num_key_value_heads",
            static_cast<int64_t>(config.num_key_value_heads))
      .Attr("head_dim", static_cast<int64_t>(config.head_dim))
      .Attr("rms_norm_eps", config.rms_norm_eps)
      .Attr("rope_theta", config.rope_theta)
      .Attr("tie_word_embeddings",
            config.tie_word_embeddings ? int64_t{1} : int64_t{0})
      .Bind("embedded_input", inputs.embedded_input);

  Tensor<Mixins...> eps(
      {.type = Type::kFP32, .shape = {1}, .buffer = config.rms_norm_eps});
  Tensor<Mixins...> hidden = inputs.embedded_input;

  Qwen3Outputs<Mixins...> outputs;
  for (auto* list : {&outputs.key_caches, &outputs.value_caches,
                     &outputs.conv_states, &outputs.recurrent_states}) {
    list->assign(config.num_hidden_layers,
                 Tensor<Mixins...>(TensorHandle::Invalid()));
  }

  for (int layer_idx = 0; layer_idx < config.num_hidden_layers; ++layer_idx) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        hidden, BuildQwen3Layer(hidden, layer_idx, inputs, weights, config, eps,
                                outputs));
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
  Tensor<Mixins...> final_hidden = RmsNorm(logits_hidden, final_norm, eps);
  // Tied embeddings reuse the [vocab, hidden] table as the lm_head weight.
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Tensor<Mixins...> lm_head,
      weights.Get(config.tie_word_embeddings ? weights::kEmbedTokens
                                             : weights::kLmHead));
  outputs.logits = FullyConnected(final_hidden, lm_head);
  model_scope.Bind("final_norm", final_norm)
      .Bind("lm_head", lm_head)
      .Bind("logits", outputs.logits);
  return outputs;
}

}  // namespace litert::tensor::models::qwen3

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_GRAPH_H_
