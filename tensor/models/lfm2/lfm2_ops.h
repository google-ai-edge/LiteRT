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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_OPS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_OPS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/types/source_location.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/datatypes.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/lfm2/lfm2_ops_graph.h"
#include "tensor/tensor.h"

namespace litert::tensor {

struct ExecutionPlanMixinTag;
struct MlDriftMixinTag;

namespace models::lfm2 {

template <class... Mixins>
inline constexpr bool kHasExecutionPlanMixin =
    (std::is_same_v<Mixins, ExecutionPlanMixinTag> || ...);

template <class... Mixins>
inline constexpr bool kHasMlDriftMixin =
    (std::is_same_v<Mixins, MlDriftMixinTag> || ...);

using ::litert::tensor::models::common::TryConcatConstantFcWeights;

// Fused LFM2 ShortConv:
//   B, C, x = chunk(bcx, 3)  (each [batch, seq_len, hidden_size])
//   u = B * x
//   y = C * causal_dwconv([conv_state_in; u], conv_filter)
//   conv_state_out = last (kernel_size - 1) tokens of [conv_state_in; u]
template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> Lfm2ShortConv(
    const Tensor<Mixins...>& bcx, const Tensor<Mixins...>& conv_state_in,
    const Tensor<Mixins...>& conv_filter, int batch, int seq_len,
    int hidden_size, int kernel_size) {
  graph::ScopeGuard scope("lfm2_short_conv");
  const int state_len = kernel_size - 1;
  scope.Attr("hidden_size", static_cast<int64_t>(hidden_size))
      .Attr("kernel", static_cast<int64_t>(kernel_size))
      .Bind("bcx", bcx)
      .Bind("conv_state_in", conv_state_in)
      .Bind("conv1d", conv_filter);

  Tensor<Mixins...> conv_state = conv_state_in;
  if (!conv_state.GetStatus().ok()) {
    conv_state = Tensor<Mixins...>(
        {.type = Type::kFP32,
         .shape = {batch, state_len, hidden_size},
         .buffer = std::vector<float>(
             static_cast<size_t>(batch) * state_len * hidden_size, 0.0f)});
  }

  if constexpr (kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::Lfm2ShortConvOperation>();
    RegisterMixins<Mixins...>(op);
    op->hidden_size = hidden_size;
    op->kernel_size = kernel_size;
    op->inputs = {bcx.GetRaw(), conv_state.GetRaw(), conv_filter.GetRaw()};

    auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& bcx_info = *GetInfo(bcx.GetRaw());
    out_group->tensor_infos[0].shape = {batch, seq_len, hidden_size};
    out_group->tensor_infos[0].type = bcx_info.type;
    out_group->tensor_infos[1].shape = {batch, state_len, hidden_size};
    out_group->tensor_infos[1].type = bcx_info.type;

    Tensor<Mixins...> y(graph::GetTensor(0, out_group));
    Tensor<Mixins...> conv_state_out(graph::GetTensor(1, out_group));
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("y", y).Bind("conv_state_out", conv_state_out);
    return {y, conv_state_out};
  } else {
    Tensor b = Slice(bcx, {0, 0, 0}, {batch, seq_len, hidden_size});
    Tensor c = Slice(bcx, {0, 0, hidden_size}, {batch, seq_len, hidden_size});
    Tensor x =
        Slice(bcx, {0, 0, 2 * hidden_size}, {batch, seq_len, hidden_size});
    Tensor u = Mul(b, x);
    Tensor conv_input = Concatenation({conv_state, u}, /*axis=*/1);
    Tensor conv_state_out =
        Slice(conv_input, {0, seq_len, 0}, {batch, state_len, hidden_size});
    Tensor conv_out = DepthwiseConv2D(
        Reshape(conv_input, {batch, 1, seq_len + state_len, hidden_size}),
        conv_filter, /*stride_h=*/1, /*stride_w=*/1, kPaddingValid);
    Tensor y = Mul(c, Reshape(conv_out, {batch, seq_len, hidden_size}));
    scope.Bind("y", y).Bind("conv_state_out", conv_state_out);
    return {y, conv_state_out};
  }
}

// Fused SwiGLU MLP Gate + Up + SiLU + Mul on ML Drift:
//   `Swish(FullyConnected(x, gate_proj)) * FullyConnected(x, up_proj)`
template <class... Mixins>
Tensor<Mixins...> Lfm2SwiGluMlpGateUp(const Tensor<Mixins...>& x,
                                      const Tensor<Mixins...>& gate_proj,
                                      const Tensor<Mixins...>& up_proj) {
  return common::SwiGluMlpGateUp(x, gate_proj, up_proj);
}

template <class... Mixins>
struct Lfm2GqaQkvPrepResult {
  Tensor<Mixins...> q;  // [batch, num_heads, seq_len, head_dim]
  Tensor<Mixins...> k;  // [batch, num_kv_heads, seq_len, head_dim]
  Tensor<Mixins...> v;  // [batch, num_kv_heads, seq_len, head_dim]
};

// Fused QKV split + transpose + per-head QK RMSNorm + full RoPE.
template <class... Mixins>
Lfm2GqaQkvPrepResult<Mixins...> Lfm2GqaQkvPrep(
    const Tensor<Mixins...>& q_raw, const Tensor<Mixins...>& k_raw,
    const Tensor<Mixins...>& v_raw, const Tensor<Mixins...>& q_norm,
    const Tensor<Mixins...>& k_norm, const Tensor<Mixins...>& cos,
    const Tensor<Mixins...>& sin, const Tensor<Mixins...>& eps, int batch,
    int seq_len, int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    float rms_norm_eps) {
  auto [q, gate, k, v] = common::GqaQkvPrep(
      q_raw, k_raw, v_raw, q_norm, k_norm, cos, sin, eps, batch, seq_len,
      num_heads, num_kv_heads, head_dim, rotary_dim, /*gated_q_proj=*/false,
      rms_norm_eps);
  return {q, k, v};
}

// Fused GQA SDPA over `[key_cache; k]` and `[value_cache; v]` + Transpose +
// Reshape (no output gate).
template <class... Mixins>
Tensor<Mixins...> Lfm2GqaSdpa(
    const Tensor<Mixins...>& q, const Tensor<Mixins...>& k,
    const Tensor<Mixins...>& v, const Tensor<Mixins...>& key_cache,
    const Tensor<Mixins...>& value_cache,
    const Tensor<Mixins...>& attention_mask, int batch, int seq_len,
    int num_heads, int num_kv_heads, int head_dim, float scale) {
  return common::GqaSdpaGate(
      q, k, v, key_cache, value_cache, attention_mask,
      /*gate=*/Tensor<Mixins...>(TensorHandle::Invalid()), batch, seq_len,
      num_heads, num_kv_heads, head_dim, scale);
}

}  // namespace models::lfm2
}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_OPS_H_
