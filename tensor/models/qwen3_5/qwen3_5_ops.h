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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/types/source_location.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_graph.h"
#include "tensor/tensor.h"

namespace litert::tensor {

struct ExecutionPlanMixinTag;
struct MlDriftMixinTag;

namespace models::qwen3_5 {

template <class... Mixins>
inline constexpr bool kHasExecutionPlanMixin =
    (std::is_same_v<Mixins, ExecutionPlanMixinTag> || ...);

template <class... Mixins>
inline constexpr bool kHasMlDriftMixin =
    (std::is_same_v<Mixins, MlDriftMixinTag> || ...);

using ::litert::tensor::models::common::kHasYnnpackMixin;
using ::litert::tensor::models::common::TryConcatConstantFcWeights;

// Splits interleaved `q_raw` [batch, seq_len, num_heads * 2 * head_dim] into:
//   - `q`:    [batch, seq_len, num_heads, head_dim]
//   - `gate`: [batch, seq_len, num_heads * head_dim]
template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> SplitQGate(
    const Tensor<Mixins...>& q_raw, int batch, int seq_len, int num_heads,
    int head_dim) {
  graph::ScopeGuard scope("split_q_gate");
  scope.Attr("num_heads", static_cast<int64_t>(num_heads))
      .Attr("head_dim", static_cast<int64_t>(head_dim))
      .Bind("q_raw", q_raw);

  if constexpr (kHasExecutionPlanMixin<Mixins...> ||
                kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::SplitQGateOperation>();
    RegisterMixins<Mixins...>(op);
    op->num_heads = num_heads;
    op->head_dim = head_dim;
    op->inputs = {q_raw.GetRaw()};

    auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& in_info = *GetInfo(q_raw.GetRaw());
    out_group->tensor_infos[0].shape = {batch, seq_len, num_heads, head_dim};
    out_group->tensor_infos[0].type = in_info.type;
    out_group->tensor_infos[1].shape = {batch, seq_len, num_heads * head_dim};
    out_group->tensor_infos[1].type = in_info.type;

    Tensor<Mixins...> q(graph::GetTensor(0, out_group));
    Tensor<Mixins...> gate(graph::GetTensor(1, out_group));
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("q", q).Bind("gate", gate);
    return {q, gate};
  } else {
    Tensor q_heads = Reshape(q_raw, {batch, seq_len, num_heads, 2 * head_dim});
    const std::vector<int> head_size = {batch, seq_len, num_heads, head_dim};
    const std::vector<int> q_begin = {0, 0, 0, 0};
    const std::vector<int> gate_begin = {0, 0, 0, head_dim};
    Tensor q = Slice(q_heads, q_begin, head_size);
    Tensor gate_heads = Slice(q_heads, gate_begin, head_size);
    Tensor gate = Reshape(gate_heads, {batch, seq_len, num_heads * head_dim});
    scope.Bind("q", q).Bind("gate", gate);
    return {q, gate};
  }
}

// Per-head RMSNorm on both Q [B, Hq, T, D] and K [B, Hkv, T, D].
template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> DualQkNorm(
    const Tensor<Mixins...>& q, const Tensor<Mixins...>& k,
    const Tensor<Mixins...>& q_norm, const Tensor<Mixins...>& k_norm,
    const Tensor<Mixins...>& eps, float eps_scalar = 1e-6f) {
  graph::ScopeGuard scope("dual_qk_norm");
  scope.Attr("epsilon", eps_scalar)
      .Bind("q", q)
      .Bind("k", k)
      .Bind("q_norm", q_norm)
      .Bind("k_norm", k_norm);

  if constexpr (kHasExecutionPlanMixin<Mixins...> ||
                kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::DualQkNormOperation>();
    RegisterMixins<Mixins...>(op);
    op->epsilon = eps_scalar;
    op->inputs = {q.GetRaw(), k.GetRaw(), q_norm.GetRaw(), k_norm.GetRaw(),
                  eps.GetRaw()};

    auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& q_info = *GetInfo(q.GetRaw());
    const graph::TensorInformation& k_info = *GetInfo(k.GetRaw());
    out_group->tensor_infos[0].shape = q_info.shape;
    out_group->tensor_infos[0].type = q_info.type;
    out_group->tensor_infos[1].shape = k_info.shape;
    out_group->tensor_infos[1].type = k_info.type;

    Tensor<Mixins...> q_out(graph::GetTensor(0, out_group));
    Tensor<Mixins...> k_out(graph::GetTensor(1, out_group));
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("q_out", q_out).Bind("k_out", k_out);
    return {q_out, k_out};
  } else {
    Tensor q_out = RmsNorm(q, q_norm, eps);
    Tensor k_out = RmsNorm(k, k_norm, eps);
    scope.Bind("q_out", q_out).Bind("k_out", k_out);
    return {q_out, k_out};
  }
}

// Applies RoPE to the leading `rotary_dim` elements of the last axis and
// passes the rest through unchanged. `x` is [batch, heads, seq_len, head_dim].
template <class... Mixins>
Tensor<Mixins...> PartialRoPE(const Tensor<Mixins...>& x,
                              const Tensor<Mixins...>& cos,
                              const Tensor<Mixins...>& sin, int rotary_dim) {
  graph::ScopeGuard scope("partial_rope");
  scope.Attr("rotary_dim", static_cast<int64_t>(rotary_dim))
      .Bind("x", x)
      .Bind("cos", cos)
      .Bind("sin", sin);

  if constexpr (kHasExecutionPlanMixin<Mixins...> ||
                kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::PartialRopeOperation>();
    RegisterMixins<Mixins...>(op);
    op->rotary_dim = rotary_dim;
    op->inputs = {x.GetRaw(), cos.GetRaw(), sin.GetRaw()};
    Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
    const graph::TensorInformation& in_info = *GetInfo(x.GetRaw());
    graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
    out_info.shape = in_info.shape;
    out_info.type = in_info.type;
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("output", out);
    return out;
  } else {
    Tensor out = common::ApplyPartialOrFullRoPE(x, cos, sin, rotary_dim);
    scope.Bind("output", out);
    return out;
  }
}

// Fused output gate: `x * sigmoid(gate)`.
template <class... Mixins>
Tensor<Mixins...> SigmoidGate(const Tensor<Mixins...>& x,
                              const Tensor<Mixins...>& gate) {
  graph::ScopeGuard scope("sigmoid_gate");
  scope.Bind("x", x).Bind("gate", gate);

  if constexpr (kHasExecutionPlanMixin<Mixins...> ||
                kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::SigmoidGateOperation>();
    RegisterMixins<Mixins...>(op);
    op->inputs = {x.GetRaw(), gate.GetRaw()};
    Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
    const graph::TensorInformation& in_info = *GetInfo(x.GetRaw());
    graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
    out_info.shape = in_info.shape;
    out_info.type = in_info.type;
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("output", out);
    return out;
  } else {
    Tensor out = Mul(x, Logistic(gate));
    scope.Bind("output", out);
    return out;
  }
}

// Fused SwiGLU MLP Gate + Up + SiLU + Mul:
//   `Swish(FullyConnected(x, gate_proj)) * FullyConnected(x, up_proj)`
template <class... Mixins>
Tensor<Mixins...> SwiGluMlpGateUp(const Tensor<Mixins...>& x,
                                  const Tensor<Mixins...>& gate_proj,
                                  const Tensor<Mixins...>& up_proj) {
  if constexpr (kHasExecutionPlanMixin<Mixins...>) {
    graph::ScopeGuard scope("swiglu_mlp_gate_up");
    scope.Bind("x", x).Bind("gate_proj", gate_proj).Bind("up_proj", up_proj);
    auto op = std::make_shared<graph::SwiGluMlpGateUpOperation>();
    RegisterMixins<Mixins...>(op);
    op->inputs = {x.GetRaw(), gate_proj.GetRaw(), up_proj.GetRaw()};
    Tensor<Mixins...> out = AddOutput(op, absl::SourceLocation::current());
    const graph::TensorInformation& x_info = *GetInfo(x.GetRaw());
    const graph::TensorInformation& gate_info = *GetInfo(gate_proj.GetRaw());
    graph::TensorInformation& out_info = *GetInfo(out.GetRaw());
    out_info.shape = x_info.shape;
    if (!out_info.shape.empty() && !gate_info.shape.empty()) {
      out_info.shape.back() = gate_info.shape.front();
    }
    out_info.type = x_info.type;
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("output", out);
    return out;
  } else {
    return common::SwiGluMlpGateUp(x, gate_proj, up_proj);
  }
}

using ::litert::tensor::models::common::GqaQkvPrepResult;

// Fused QKV split + transpose + per-head QK RMSNorm + PartialRoPE.
template <class... Mixins>
GqaQkvPrepResult<Mixins...> GqaQkvPrep(
    const Tensor<Mixins...>& q_raw, const Tensor<Mixins...>& k_raw,
    const Tensor<Mixins...>& v_raw, const Tensor<Mixins...>& q_norm,
    const Tensor<Mixins...>& k_norm, const Tensor<Mixins...>& cos,
    const Tensor<Mixins...>& sin, const Tensor<Mixins...>& eps, int batch,
    int seq_len, int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    bool gated_q_proj, float rms_norm_eps = 1e-6f) {
  if constexpr (!kHasExecutionPlanMixin<Mixins...>) {
    return common::GqaQkvPrep(q_raw, k_raw, v_raw, q_norm, k_norm, cos, sin,
                              eps, batch, seq_len, num_heads, num_kv_heads,
                              head_dim, rotary_dim, gated_q_proj, rms_norm_eps);
  } else {
    graph::ScopeGuard scope("gqa_qkv_prep");
    scope.Attr("num_heads", static_cast<int64_t>(num_heads))
        .Attr("num_kv_heads", static_cast<int64_t>(num_kv_heads))
        .Attr("head_dim", static_cast<int64_t>(head_dim))
        .Attr("rotary_dim", static_cast<int64_t>(rotary_dim))
        .Bind("q_raw", q_raw)
        .Bind("k_raw", k_raw)
        .Bind("v_raw", v_raw)
        .Bind("q_norm", q_norm)
        .Bind("k_norm", k_norm)
        .Bind("cos", cos)
        .Bind("sin", sin);
    const int q_proj_dim = (gated_q_proj ? 2 : 1) * num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    // `GqaQkvPrep` does not force QKV fusion; it only inspects whether the
    // caller passed aliased handles and unpacks whatever backend-specific
    // fusion (e.g. ML Drift fused QK/QKV vs. unfused XNNPACK/ExecutionPlan)
    // the caller selected upstream.
    const bool fused_qk = (q_raw.GetRaw() == k_raw.GetRaw());
    const bool fused_qkv = fused_qk && (q_raw.GetRaw() == v_raw.GetRaw());
    const Tensor<Mixins...> q_src =
        fused_qk ? Slice(q_raw, {0, 0, 0}, {batch, seq_len, q_proj_dim})
                 : q_raw;
    const Tensor<Mixins...> k_src =
        fused_qk ? Slice(q_raw, {0, 0, q_proj_dim}, {batch, seq_len, kv_dim})
                 : k_raw;
    const Tensor<Mixins...> v_src =
        fused_qkv ? Slice(q_raw, {0, 0, q_proj_dim + kv_dim},
                          {batch, seq_len, kv_dim})
                  : v_raw;
    Tensor<Mixins...> q;
    Tensor<Mixins...> gate = TensorHandle::Invalid();
    if (gated_q_proj) {
      std::tie(q, gate) =
          SplitQGate(q_src, batch, seq_len, num_heads, head_dim);
    } else {
      q = Reshape(q_src, {batch, seq_len, num_heads, head_dim});
    }
    q = Transpose(q, {0, 2, 1, 3});
    Tensor<Mixins...> k = Transpose(
        Reshape(k_src, {batch, seq_len, num_kv_heads, head_dim}), {0, 2, 1, 3});
    Tensor<Mixins...> v = Transpose(
        Reshape(v_src, {batch, seq_len, num_kv_heads, head_dim}), {0, 2, 1, 3});
    std::tie(q, k) = DualQkNorm(q, k, q_norm, k_norm, eps, rms_norm_eps);
    q = PartialRoPE(q, cos, sin, rotary_dim);
    k = PartialRoPE(k, cos, sin, rotary_dim);
    scope.Bind("q", q).Bind("k", k).Bind("v", v);
    if (gated_q_proj) scope.Bind("gate", gate);
    return {q, gate, k, v};
  }
}

// Fused GQA SDPA over `[key_cache; k]` and `[value_cache; v]` + Transpose +
// Reshape + optional SigmoidGate.
template <class... Mixins>
Tensor<Mixins...> GqaSdpaGate(const Tensor<Mixins...>& q,
                              const Tensor<Mixins...>& k,
                              const Tensor<Mixins...>& v,
                              const Tensor<Mixins...>& key_cache,
                              const Tensor<Mixins...>& value_cache,
                              const Tensor<Mixins...>& attention_mask,
                              const Tensor<Mixins...>& gate, int batch,
                              int seq_len, int num_heads, int num_kv_heads,
                              int head_dim, float scale) {
  if constexpr (kHasMlDriftMixin<Mixins...>) {
    return common::GqaSdpaGate(q, k, v, key_cache, value_cache, attention_mask,
                               gate, batch, seq_len, num_heads, num_kv_heads,
                               head_dim, scale);
  } else {
    graph::ScopeGuard scope("gqa_sdpa_gate");
    const bool has_cache =
        key_cache.GetStatus().ok() && value_cache.GetStatus().ok() &&
        key_cache.GetShape().size() == 4 && key_cache.GetShape()[2] > 0;
    const bool has_gate = gate.GetStatus().ok();
    scope.Attr("num_heads", static_cast<int64_t>(num_heads))
        .Attr("num_kv_heads", static_cast<int64_t>(num_kv_heads))
        .Attr("head_dim", static_cast<int64_t>(head_dim))
        .Attr("scale", scale)
        .Bind("q", q)
        .Bind("k", k)
        .Bind("v", v)
        .Bind("attention_mask", attention_mask);
    Tensor<Mixins...> k_all = k;
    Tensor<Mixins...> v_all = v;
    if (has_cache) {
      k_all = Concatenation({key_cache, k}, /*axis=*/2);
      v_all = Concatenation({value_cache, v}, /*axis=*/2);
    }
    if constexpr (!kHasYnnpackMixin<Mixins...>) {
      const int num_groups = num_heads / num_kv_heads;
      if (num_groups > 1) {
        k_all = RepeatKVHeads(k_all, num_groups);
        v_all = RepeatKVHeads(v_all, num_groups);
      }
    }
    Tensor<Mixins...> context =
        ScaledDotProductAttention(q, k_all, v_all, attention_mask, scale);
    context = Transpose(context, {0, 2, 1, 3});
    context = Reshape(context, {batch, seq_len, num_heads * head_dim});
    if (has_gate) {
      context = SigmoidGate(context, gate);
    }
    scope.Bind("output", context);
    return context;
  }
}

// Gated DeltaNet A/B projections: `a = in_proj_a(x)`, `b = in_proj_b(x)`.
template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> SsmProjAb(
    const Tensor<Mixins...>& input, const Tensor<Mixins...>& in_proj_a,
    const Tensor<Mixins...>& in_proj_b) {
  graph::ScopeGuard scope("ssm_proj_ab");
  scope.Bind("input", input)
      .Bind("in_proj_a", in_proj_a)
      .Bind("in_proj_b", in_proj_b);

  if constexpr (kHasExecutionPlanMixin<Mixins...>) {
    auto op = std::make_shared<graph::SsmProjAbOperation>();
    RegisterMixins<Mixins...>(op);
    op->inputs = {input.GetRaw(), in_proj_a.GetRaw(), in_proj_b.GetRaw()};

    auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& in_info = *GetInfo(input.GetRaw());
    const graph::TensorInformation& a_info = *GetInfo(in_proj_a.GetRaw());
    std::vector<int> out_shape = in_info.shape;
    if (!out_shape.empty() && !a_info.shape.empty()) {
      out_shape.back() = a_info.shape.front();
    }
    out_group->tensor_infos[0].shape = out_shape;
    out_group->tensor_infos[0].type = in_info.type;
    out_group->tensor_infos[1].shape = out_shape;
    out_group->tensor_infos[1].type = in_info.type;

    Tensor<Mixins...> a(graph::GetTensor(0, out_group));
    Tensor<Mixins...> b(graph::GetTensor(1, out_group));
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("a", a).Bind("b", b);
    return {a, b};
  } else {
    Tensor b = FullyConnected(input, in_proj_b);
    Tensor a = FullyConnected(input, in_proj_a);
    scope.Bind("a", a).Bind("b", b);
    return {a, b};
  }
}

// Causal depthwise conv1d + SiLU activation with rolling state update:
//   `qkv = SiLU(CausalDepthwiseConv1D([conv_state; mixed_qkv], conv_filter))`
template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> CausalConv1dSiLU(
    const Tensor<Mixins...>& mixed_qkv, const Tensor<Mixins...>& conv_state_in,
    const Tensor<Mixins...>& conv_filter, int batch, int seq_len, int conv_dim,
    int kernel) {
  if constexpr (!kHasExecutionPlanMixin<Mixins...>) {
    return common::CausalConv1dSiLU(mixed_qkv, conv_state_in, conv_filter,
                                    batch, seq_len, conv_dim, kernel);
  } else {
    graph::ScopeGuard scope("causal_conv1d");
    const int state_len = kernel - 1;
    scope.Attr("conv_dim", static_cast<int64_t>(conv_dim))
        .Attr("kernel", static_cast<int64_t>(kernel))
        .Bind("mixed_qkv", mixed_qkv)
        .Bind("conv_state_in", conv_state_in)
        .Bind("conv1d", conv_filter);

    Tensor<Mixins...> conv_state = conv_state_in;
    if (!conv_state.GetStatus().ok()) {
      conv_state = Tensor<Mixins...>(
          {.type = Type::kFP32,
           .shape = {batch, state_len, conv_dim},
           .buffer = std::vector<float>(
               static_cast<size_t>(batch) * state_len * conv_dim, 0.0f)});
    }

    auto op = std::make_shared<graph::CausalConv1dSiLUOperation>();
    RegisterMixins<Mixins...>(op);
    op->conv_dim = conv_dim;
    op->kernel_size = kernel;
    op->inputs = {mixed_qkv.GetRaw(), conv_state.GetRaw(),
                  conv_filter.GetRaw()};

    auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& qkv_info = *GetInfo(mixed_qkv.GetRaw());
    out_group->tensor_infos[0].shape = {batch, seq_len, conv_dim};
    out_group->tensor_infos[0].type = qkv_info.type;
    out_group->tensor_infos[1].shape = {batch, state_len, conv_dim};
    out_group->tensor_infos[1].type = qkv_info.type;

    Tensor<Mixins...> qkv(graph::GetTensor(0, out_group));
    Tensor<Mixins...> conv_state_out(graph::GetTensor(1, out_group));
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("qkv", qkv).Bind("conv_state_out", conv_state_out);
    return {qkv, conv_state_out};
  }
}

// Fused Gated DeltaNet recurrent update + gated RMSNorm:
//   Computes L2-normalized Q/K, decay & beta gates, recurrent state update
//   `S = S * decay + k^T * beta * (v - k * S)`, `o = q * S`, and
//   `rmsnorm(o, gated_norm) * gate(z)` where `gate` is `SiLU` (default) or
//   `sigmoid` when `sigmoid_output_gate` is true.
template <class... Mixins>
std::pair<Tensor<Mixins...>, Tensor<Mixins...>> GatedDeltaNetRecurrent(
    const Tensor<Mixins...>& qkv, const Tensor<Mixins...>& z,
    const Tensor<Mixins...>& a, const Tensor<Mixins...>& b,
    const Tensor<Mixins...>& recurrent_state_in, const Tensor<Mixins...>& a_log,
    const Tensor<Mixins...>& dt_bias, const Tensor<Mixins...>& gated_norm,
    const Config& config, const Tensor<Mixins...>& eps,
    bool sigmoid_output_gate = false) {
  graph::ScopeGuard scope("recurrent_deltanet");
  const Shape& qkv_shape = qkv.GetShape();
  const int batch = qkv_shape[0];
  const int seq_len = qkv_shape[1];
  const int num_k_heads = config.linear_num_key_heads;
  const int num_v_heads = config.linear_num_value_heads;
  const int k_dim = config.linear_key_head_dim;
  const int v_dim = config.linear_value_head_dim;
  const int key_dim = config.LinearKeyDim();
  const int value_dim = config.LinearValueDim();

  scope.Attr("num_k_heads", static_cast<int64_t>(num_k_heads))
      .Attr("num_v_heads", static_cast<int64_t>(num_v_heads))
      .Attr("head_k_dim", static_cast<int64_t>(k_dim))
      .Attr("head_v_dim", static_cast<int64_t>(v_dim))
      .Bind("qkv", qkv)
      .Bind("z", z)
      .Bind("a", a)
      .Bind("b", b)
      .Bind("a_log", a_log)
      .Bind("dt_bias", dt_bias)
      .Bind("norm", gated_norm);

  Tensor<Mixins...> state = recurrent_state_in;
  if (!state.GetStatus().ok()) {
    state = Tensor<Mixins...>(
        {.type = Type::kFP32,
         .shape = {batch, num_v_heads, k_dim, v_dim},
         .buffer = std::vector<float>(
             static_cast<size_t>(batch) * num_v_heads * k_dim * v_dim, 0.0f)});
  }

  if constexpr (kHasExecutionPlanMixin<Mixins...> ||
                kHasMlDriftMixin<Mixins...>) {
    auto op = std::make_shared<graph::GatedDeltaNetRecurrentOperation>();
    RegisterMixins<Mixins...>(op);
    op->num_k_heads = num_k_heads;
    op->num_v_heads = num_v_heads;
    op->head_k_dim = k_dim;
    op->head_v_dim = v_dim;
    op->rms_norm_eps = config.rms_norm_eps;
    op->sigmoid_output_gate = sigmoid_output_gate;
    op->inputs = {qkv.GetRaw(),     z.GetRaw(),         a.GetRaw(),
                  b.GetRaw(),       state.GetRaw(),     a_log.GetRaw(),
                  dt_bias.GetRaw(), gated_norm.GetRaw()};

    auto out_group = graph::NewTensorGroup(2, absl::SourceLocation::current());
    op->outputs_group = out_group;
    out_group->producer = op;

    const graph::TensorInformation& qkv_info = *GetInfo(qkv.GetRaw());
    out_group->tensor_infos[0].shape = {batch, seq_len, value_dim};
    out_group->tensor_infos[0].type = qkv_info.type;
    out_group->tensor_infos[1].shape = {batch, num_v_heads, k_dim, v_dim};
    out_group->tensor_infos[1].type = Type::kFP32;

    Tensor<Mixins...> o(graph::GetTensor(0, out_group));
    Tensor<Mixins...> state_out(graph::GetTensor(1, out_group));
    graph::OpDebugger::DebugOp(*op);
    scope.Bind("output", o).Bind("recurrent_state_out", state_out);
    return {o, state_out};
  } else {
    constexpr float kL2NormEps = 1e-6f;
    Tensor decay_scale = Neg(Exp(a_log));
    Tensor g = Mul(Softplus(Add(a, dt_bias)), decay_scale);

    // Single-token decode fast path (`seq_len == 1`): reshape directly to
    // `[B, H, 1, D]` without `Transpose` or `ConcatenateMany` ops.
    if (seq_len == 1) {
      auto to_heads_1 = [&](Tensor<Mixins...> x, int begin, int width,
                            int heads, int dim) {
        Tensor sliced = Slice(x, {0, 0, begin}, {batch, 1, width});
        return Reshape(sliced, {batch, heads, 1, dim});
      };
      Tensor q = to_heads_1(qkv, 0, key_dim, num_k_heads, k_dim);
      Tensor k = to_heads_1(qkv, key_dim, key_dim, num_k_heads, k_dim);
      Tensor v = to_heads_1(qkv, 2 * key_dim, value_dim, num_v_heads, v_dim);
      q = ScaledL2Norm(q, k_dim, kL2NormEps,
                       1.0f / std::sqrt(static_cast<float>(k_dim)));
      k = ScaledL2Norm(k, k_dim, kL2NormEps, 1.0f);
      if (num_v_heads > num_k_heads) {
        q = RepeatKVHeads(q, num_v_heads / num_k_heads);
        k = RepeatKVHeads(k, num_v_heads / num_k_heads);
      }

      Tensor beta = Reshape(Logistic(b), {batch, num_v_heads, 1, 1});
      Tensor decay = Reshape(Exp(g), {batch, num_v_heads, 1, 1});

      state = Mul(state, decay);
      Tensor kv_mem = BatchMatMul(k, state);
      Tensor delta = Mul(Sub(v, kv_mem), beta);
      Tensor outer = Mul(Reshape(k, {batch, num_v_heads, k_dim, 1}), delta);
      state = Add(state, outer);
      Tensor o = Reshape(BatchMatMul(q, state), {batch, 1, num_v_heads, v_dim});
      o = RmsNorm(o, gated_norm, eps);
      Tensor z_4d = Reshape(z, {batch, 1, num_v_heads, v_dim});
      o = Mul(o, sigmoid_output_gate ? Logistic(z_4d) : Swish(z_4d));
      o = Reshape(o, {batch, 1, value_dim});
      scope.Bind("output", o).Bind("recurrent_state_out", state);
      return {o, state};
    }

    auto to_heads = [&](Tensor<Mixins...> x, int begin, int width, int heads,
                        int dim) {
      Tensor sliced = Slice(x, {0, 0, begin}, {batch, seq_len, width});
      return Transpose(Reshape(sliced, {batch, seq_len, heads, dim}),
                       {0, 2, 1, 3});
    };
    Tensor q = to_heads(qkv, 0, key_dim, num_k_heads, k_dim);
    Tensor k = to_heads(qkv, key_dim, key_dim, num_k_heads, k_dim);
    Tensor v = to_heads(qkv, 2 * key_dim, value_dim, num_v_heads, v_dim);
    q = ScaledL2Norm(q, k_dim, kL2NormEps,
                     1.0f / std::sqrt(static_cast<float>(k_dim)));
    k = ScaledL2Norm(k, k_dim, kL2NormEps, 1.0f);
    if (num_v_heads > num_k_heads) {
      q = RepeatKVHeads(q, num_v_heads / num_k_heads);
      k = RepeatKVHeads(k, num_v_heads / num_k_heads);
    }

    Tensor beta = Transpose(
        Reshape(Logistic(b), {batch, seq_len, num_v_heads, 1}), {0, 2, 1, 3});
    Tensor g_heads =
        Transpose(Reshape(g, {batch, seq_len, num_v_heads, 1}), {0, 2, 1, 3});

    constexpr int kChunk = 16;
    const int num_chunks = seq_len / kChunk;
    std::vector<Tensor<Mixins...>> outputs;
    outputs.reserve(num_chunks + (seq_len % kChunk));

    if (num_chunks > 0) {
      const Type act_type = qkv.GetType();
      constexpr size_t kChunkSq = static_cast<size_t>(kChunk) * kChunk;
      std::vector<float> eye_vec(kChunkSq, 0.0f);
      std::vector<float> strict_tril_mask_vec(kChunkSq, 0.0f);
      for (int i = 0; i < kChunk; ++i) {
        eye_vec[i * kChunk + i] = 1.0f;
        for (int j = 0; j < i; ++j) {
          strict_tril_mask_vec[i * kChunk + j] = 1.0f;
        }
      }
      Tensor<Mixins...> zero_scalar({.type = act_type,
                                     .shape = {1, 1, 1, 1},
                                     .buffer = std::vector<float>{0.0f}});
      Tensor<Mixins...> zero_pad = TensorHandle::Invalid();
      Tensor<Mixins...> upper_ones = TensorHandle::Invalid();
      if constexpr (kHasYnnpackMixin<Mixins...>) {
        std::vector<float> upper_ones_vec(kChunkSq, 0.0f);
        for (int j = 0; j < kChunk; ++j) {
          for (int i = j; i < kChunk; ++i) {
            upper_ones_vec[j * kChunk + i] = 1.0f;
          }
        }
        upper_ones = Tensor<Mixins...>({.type = act_type,
                                        .shape = {1, 1, kChunk, kChunk},
                                        .buffer = std::move(upper_ones_vec)});
      } else {
        const size_t bh = static_cast<size_t>(batch) * num_v_heads;
        zero_pad = Tensor<Mixins...>(
            {.type = act_type,
             .shape = {batch, num_v_heads, kChunk / 2, 1},
             .buffer = std::vector<float>(bh * (kChunk / 2), 0.0f)});
      }
      Tensor<Mixins...> eye_c({.type = act_type,
                               .shape = {1, 1, kChunk, kChunk},
                               .buffer = std::move(eye_vec)});
      Tensor<Mixins...> strict_tril_mask(
          {.type = act_type,
           .shape = {1, 1, kChunk, kChunk},
           .buffer = std::move(strict_tril_mask_vec)});

      // Exact chunked WY recurrence (`kChunk = 16`): replaces 16 sequential
      // `[1, Dk] x [Dk, Dv]` vector-state passes per chunk with batched
      // `[16, Dk] x [Dk, Dv]` GEMMs and exact nilpotent Neumann series
      // `(I + L)^-1 = (I - L)(I + L^2)(I + L^4)(I + L^8)` since strictly
      // lower-triangular `16x16` `L` satisfies `L^16 = 0`.
      for (int c = 0; c < num_chunks; ++c) {
        const int c0 = c * kChunk;
        auto slice_chunk = [&](const Tensor<Mixins...>& x, int dim) {
          return Slice(x, {0, 0, c0, 0}, {batch, num_v_heads, kChunk, dim});
        };
        Tensor q_c = slice_chunk(q, k_dim);
        Tensor k_c = slice_chunk(k, k_dim);
        Tensor v_c = slice_chunk(v, v_dim);
        Tensor beta_c = slice_chunk(beta, 1);
        Tensor g_c = slice_chunk(g_heads, 1);

        Tensor<Mixins...> gamma_c = TensorHandle::Invalid();
        Tensor<Mixins...> gamma_row = TensorHandle::Invalid();
        if constexpr (kHasYnnpackMixin<Mixins...>) {
          // On YNNPACK, a single `[1, 16] x [16, 16]` dot against the static
          // upper-triangular `upper_ones` constant (deduplicated and packed
          // once at compile time) replaces 12 `Slice`+`Concatenation`+`Add`
          // Slinky loop nests per chunk.
          gamma_row = BatchMatMul(Reshape(g_c, {batch, num_v_heads, 1, kChunk}),
                                  upper_ones);
          gamma_c = Reshape(gamma_row, {batch, num_v_heads, kChunk, 1});
        } else {
          // Hillis-Steele inclusive prefix sum along `kChunk = 16` (`4` log2
          // shifts) avoids constant-weight `BatchMatMul` packing overhead.
          gamma_c = g_c;
          for (int shift = 1; shift < kChunk; shift <<= 1) {
            Tensor pad_s = shift == (kChunk / 2)
                               ? zero_pad
                               : Slice(zero_pad, {0, 0, 0, 0},
                                       {batch, num_v_heads, shift, 1});
            Tensor shifted = Concatenation(
                {pad_s, Slice(gamma_c, {0, 0, 0, 0},
                              {batch, num_v_heads, kChunk - shift, 1})},
                /*axis=*/2);
            gamma_c = Add(gamma_c, shifted);
          }
          gamma_row = Reshape(gamma_c, {batch, num_v_heads, 1, kChunk});
        }
        Tensor gamma_diff = Sub(gamma_c, gamma_row);
        Tensor exp_gamma = Exp(gamma_c);

        Tensor k_beta = Mul(k_c, beta_c);
        Tensor kk = BatchMatMul(k_beta, k_c, /*adj_x=*/false, /*adj_y=*/true);
        // Clamp `gamma_diff` to `<= 0` before `Exp` and zero out `j >= i` via
        // `strict_tril_mask` so positive upper-triangular `gamma[i] - gamma[j]`
        // never overflows FP16 (`+Inf * 0 -> NaN`) or leaks above the diagonal.
        Tensor strict_decay =
            Mul(Exp(Minimum(gamma_diff, zero_scalar)), strict_tril_mask);
        Tensor L = Mul(kk, strict_decay);

        Tensor L2 = BatchMatMul(L, L);
        Tensor L4 = BatchMatMul(L2, L2);
        Tensor L8 = BatchMatMul(L4, L4);
        Tensor T_mat = BatchMatMul(
            Sub(eye_c, L),
            BatchMatMul(Add(eye_c, L2),
                        BatchMatMul(Add(eye_c, L4), Add(eye_c, L8))));

        Tensor P = BatchMatMul(k_c, state);
        Tensor R = Mul(beta_c, Sub(v_c, Mul(exp_gamma, P)));
        Tensor v_prime = BatchMatMul(T_mat, R);

        Tensor qk = BatchMatMul(q_c, k_c, /*adj_x=*/false, /*adj_y=*/true);
        Tensor causal_decay = Add(strict_decay, eye_c);
        Tensor o_inter = Mul(exp_gamma, BatchMatMul(q_c, state));
        Tensor o_intra = BatchMatMul(Mul(qk, causal_decay), v_prime);
        Tensor<Mixins...> o_c = TensorHandle::Invalid();
        if constexpr (kHasYnnpackMixin<Mixins...>) {
          if (seq_len != kChunk) {
            // Reshaping across `[Hv, kChunk]` around the sum keeps YNNPACK's
            // source-region inference from fusing the 16-row `o_c` dots into
            // the `seq_len`-row `ConcatenateMany` loop (which would otherwise
            // invoke `get_dot_kernel` on empty `[16, 16)` row tiles during the
            // tail iterations).
            o_c = Reshape(
                Add(Reshape(o_inter, {batch, num_v_heads * kChunk, v_dim}),
                    Reshape(o_intra, {batch, num_v_heads * kChunk, v_dim})),
                {batch, num_v_heads, kChunk, v_dim});
          } else {
            o_c = Add(o_inter, o_intra);
          }
        } else {
          o_c = Add(o_inter, o_intra);
        }
        outputs.push_back(o_c);

        Tensor gamma_last =
            Slice(gamma_c, {0, 0, kChunk - 1, 0}, {batch, num_v_heads, 1, 1});
        Tensor k_end = Mul(k_c, Exp(Sub(gamma_last, gamma_c)));
        state = Add(Mul(state, Exp(gamma_last)),
                    BatchMatMul(Transpose(k_end, {0, 1, 3, 2}), v_prime));
      }
    }

    const int tail_start = num_chunks * kChunk;
    if (tail_start < seq_len) {
      Tensor decay = Exp(g_heads);
      for (int t = tail_start; t < seq_len; ++t) {
        auto token = [&](const Tensor<Mixins...>& x, int dim) {
          return Slice(x, {0, 0, t, 0}, {batch, num_v_heads, 1, dim});
        };
        Tensor q_t = token(q, k_dim);
        Tensor k_t = token(k, k_dim);
        Tensor v_t = token(v, v_dim);
        Tensor beta_t = token(beta, 1);
        Tensor decay_t = token(decay, 1);

        state = Mul(state, decay_t);
        Tensor kv_mem = BatchMatMul(k_t, state);
        Tensor delta = Mul(Sub(v_t, kv_mem), beta_t);
        Tensor outer = Mul(Reshape(k_t, {batch, num_v_heads, k_dim, 1}), delta);
        state = Add(state, outer);
        outputs.push_back(BatchMatMul(q_t, state));
      }
    }

    Tensor o = outputs.size() == 1
                   ? std::move(outputs[0])
                   : ConcatenateMany(std::move(outputs), /*axis=*/2);

    o = Transpose(o, {0, 2, 1, 3});
    o = RmsNorm(o, gated_norm, eps);
    Tensor z_4d = Reshape(z, {batch, seq_len, num_v_heads, v_dim});
    o = Mul(o, sigmoid_output_gate ? Logistic(z_4d) : Swish(z_4d));
    o = Reshape(o, {batch, seq_len, value_dim});
    scope.Bind("output", o).Bind("recurrent_state_out", state);
    return {o, state};
  }
}

// Causal depthwise conv1d + SiLU (`CausalConv1dSiLU`) followed by the Gated
// DeltaNet recurrence + gated RMSNorm (`GatedDeltaNetRecurrent`). On ML Drift
// both run as one `GatedDeltaNetRecurrentOperation` whose conv epilogue writes
// the L2-normalized q / k, v and the (decay, beta) gates directly, so the
// convolved `qkv` is never materialized. `z`, `a` and `b` may be channel ranges
// of wider projections (see `GatedDeltaNet` in qwen3_5_graph.h). Returns
// {o, conv_state_out, recurrent_state_out}.
template <class... Mixins>
std::tuple<Tensor<Mixins...>, Tensor<Mixins...>, Tensor<Mixins...>>
GatedDeltaNetConvRecurrent(
    const Tensor<Mixins...>& mixed_qkv, const Tensor<Mixins...>& conv_state_in,
    const Tensor<Mixins...>& conv_filter, const Tensor<Mixins...>& z,
    const Tensor<Mixins...>& a, const Tensor<Mixins...>& b,
    const Tensor<Mixins...>& recurrent_state_in, const Tensor<Mixins...>& a_log,
    const Tensor<Mixins...>& dt_bias, const Tensor<Mixins...>& gated_norm,
    const Config& config, const Tensor<Mixins...>& eps,
    bool sigmoid_output_gate = false) {
  const Shape& in_shape = mixed_qkv.GetShape();
  const int batch = in_shape[0];
  const int seq_len = in_shape[1];
  const int conv_dim = config.LinearConvDim();
  const int kernel = config.linear_conv_kernel_dim;
  if constexpr (kHasMlDriftMixin<Mixins...> &&
                !kHasExecutionPlanMixin<Mixins...>) {
    const int k_dim = config.linear_key_head_dim;
    const int v_dim = config.linear_value_head_dim;
    // The ML Drift kernel convolves one head per 32-lane work group.
    if (kernel >= 1 && k_dim % 4 == 0 && k_dim <= 128 && v_dim % 4 == 0 &&
        v_dim <= 128) {
      graph::ScopeGuard scope("conv_recurrent_deltanet");
      const int num_k_heads = config.linear_num_key_heads;
      const int num_v_heads = config.linear_num_value_heads;
      const int state_len = kernel - 1;
      scope.Attr("num_k_heads", static_cast<int64_t>(num_k_heads))
          .Attr("num_v_heads", static_cast<int64_t>(num_v_heads))
          .Attr("head_k_dim", static_cast<int64_t>(k_dim))
          .Attr("head_v_dim", static_cast<int64_t>(v_dim))
          .Attr("conv_kernel", static_cast<int64_t>(kernel))
          .Bind("mixed_qkv", mixed_qkv)
          .Bind("conv_state_in", conv_state_in)
          .Bind("conv1d", conv_filter)
          .Bind("z", z)
          .Bind("a", a)
          .Bind("b", b)
          .Bind("a_log", a_log)
          .Bind("dt_bias", dt_bias)
          .Bind("norm", gated_norm);

      Tensor<Mixins...> conv_state = conv_state_in;
      if (!conv_state.GetStatus().ok()) {
        conv_state = Tensor<Mixins...>(
            {.type = Type::kFP32,
             .shape = {batch, state_len, conv_dim},
             .buffer = std::vector<float>(
                 static_cast<size_t>(batch) * state_len * conv_dim, 0.0f)});
      }
      Tensor<Mixins...> state = recurrent_state_in;
      if (!state.GetStatus().ok()) {
        state = Tensor<Mixins...>(
            {.type = Type::kFP32,
             .shape = {batch, num_v_heads, k_dim, v_dim},
             .buffer = std::vector<float>(
                 static_cast<size_t>(batch) * num_v_heads * k_dim * v_dim,
                 0.0f)});
      }

      auto op = std::make_shared<graph::GatedDeltaNetRecurrentOperation>();
      RegisterMixins<Mixins...>(op);
      op->num_k_heads = num_k_heads;
      op->num_v_heads = num_v_heads;
      op->head_k_dim = k_dim;
      op->head_v_dim = v_dim;
      op->rms_norm_eps = config.rms_norm_eps;
      op->conv_kernel_size = kernel;
      op->sigmoid_output_gate = sigmoid_output_gate;
      op->inputs = {mixed_qkv.GetRaw(),  z.GetRaw(),
                    a.GetRaw(),          b.GetRaw(),
                    state.GetRaw(),      a_log.GetRaw(),
                    dt_bias.GetRaw(),    gated_norm.GetRaw(),
                    conv_state.GetRaw(), conv_filter.GetRaw()};

      auto out_group =
          graph::NewTensorGroup(3, absl::SourceLocation::current());
      op->outputs_group = out_group;
      out_group->producer = op;
      const graph::TensorInformation& in_info = *GetInfo(mixed_qkv.GetRaw());
      out_group->tensor_infos[0].shape = {batch, seq_len,
                                          config.LinearValueDim()};
      out_group->tensor_infos[0].type = in_info.type;
      out_group->tensor_infos[1].shape = {batch, num_v_heads, k_dim, v_dim};
      out_group->tensor_infos[1].type = Type::kFP32;
      out_group->tensor_infos[2].shape = {batch, state_len, conv_dim};
      out_group->tensor_infos[2].type = in_info.type;

      Tensor<Mixins...> o(graph::GetTensor(0, out_group));
      Tensor<Mixins...> state_out(graph::GetTensor(1, out_group));
      Tensor<Mixins...> conv_state_out(graph::GetTensor(2, out_group));
      graph::OpDebugger::DebugOp(*op);
      scope.Bind("output", o)
          .Bind("conv_state_out", conv_state_out)
          .Bind("recurrent_state_out", state_out);
      return {o, conv_state_out, state_out};
    }
  }
  auto [qkv, conv_state_out] = CausalConv1dSiLU(
      mixed_qkv, conv_state_in, conv_filter, batch, seq_len, conv_dim, kernel);
  auto [o, state_out] =
      GatedDeltaNetRecurrent(qkv, z, a, b, recurrent_state_in, a_log, dt_bias,
                             gated_norm, config, eps, sigmoid_output_gate);
  return {o, conv_state_out, state_out};
}

// Output of `GatedDeltaNetConvRecurrentWithPackedSnapshots`: final states plus
// packed intermediate states after tokens `0 .. seq_len - 2` (`seq_len >= 2`).
template <class... Mixins>
struct GatedDeltaNetPackedSnapshotsOutput {
  Tensor<Mixins...> output;
  Tensor<Mixins...> conv_state_out;
  Tensor<Mixins...> recurrent_state_out;
  // `[B, (seq_len - 1) * (kernel - 1), conv_dim]` (invalid if `seq_len < 2`).
  Tensor<Mixins...> conv_snapshots_packed;
  // `[B, (seq_len - 1) * num_v_heads, k_dim, v_dim]` (invalid if
  // `seq_len < 2`).
  Tensor<Mixins...> recurrent_snapshots_packed;
};

// Multi-token Gated DeltaNet conv + recurrence + gated RMSNorm that also
// captures packed post-token `conv_state` and `recurrent_state` snapshots for
// speculative verification (`seq_len >= 2`). On ML Drift (`2 <= seq_len <= 8`),
// lowers to a single `GatedDeltaNetRecurrentOperation` with
// `capture_snapshots = true`, avoiding token-by-token `Slice`/`Concat`
// dispatches and redundant `recurrent_state` DRAM reloads.
template <class... Mixins>
GatedDeltaNetPackedSnapshotsOutput<Mixins...>
GatedDeltaNetConvRecurrentWithPackedSnapshots(
    const Tensor<Mixins...>& mixed_qkv, const Tensor<Mixins...>& conv_state_in,
    const Tensor<Mixins...>& conv_filter, const Tensor<Mixins...>& z,
    const Tensor<Mixins...>& a, const Tensor<Mixins...>& b,
    const Tensor<Mixins...>& recurrent_state_in, const Tensor<Mixins...>& a_log,
    const Tensor<Mixins...>& dt_bias, const Tensor<Mixins...>& gated_norm,
    const Config& config, const Tensor<Mixins...>& eps,
    bool sigmoid_output_gate = false) {
  const Shape& in_shape = mixed_qkv.GetShape();
  const int batch = in_shape[0];
  const int seq_len = in_shape[1];
  const int conv_dim = config.LinearConvDim();
  const int kernel = config.linear_conv_kernel_dim;
  if (seq_len <= 1) {
    auto [o, conv_out, state_out] = GatedDeltaNetConvRecurrent(
        mixed_qkv, conv_state_in, conv_filter, z, a, b, recurrent_state_in,
        a_log, dt_bias, gated_norm, config, eps, sigmoid_output_gate);
    return {std::move(o), std::move(conv_out), std::move(state_out),
            Tensor<Mixins...>(TensorHandle::Invalid()),
            Tensor<Mixins...>(TensorHandle::Invalid())};
  }
  if constexpr (kHasMlDriftMixin<Mixins...> &&
                !kHasExecutionPlanMixin<Mixins...>) {
    const int k_dim = config.linear_key_head_dim;
    const int v_dim = config.linear_value_head_dim;
    if (seq_len <= 8 && kernel >= 2 && k_dim % 4 == 0 && k_dim <= 128 &&
        v_dim % 4 == 0 && v_dim <= 128) {
      graph::ScopeGuard scope("conv_recurrent_deltanet_snapshots");
      const int num_k_heads = config.linear_num_key_heads;
      const int num_v_heads = config.linear_num_value_heads;
      const int state_len = kernel - 1;
      scope.Attr("num_k_heads", static_cast<int64_t>(num_k_heads))
          .Attr("num_v_heads", static_cast<int64_t>(num_v_heads))
          .Attr("head_k_dim", static_cast<int64_t>(k_dim))
          .Attr("head_v_dim", static_cast<int64_t>(v_dim))
          .Attr("conv_kernel", static_cast<int64_t>(kernel))
          .Bind("mixed_qkv", mixed_qkv)
          .Bind("conv_state_in", conv_state_in)
          .Bind("conv1d", conv_filter)
          .Bind("z", z)
          .Bind("a", a)
          .Bind("b", b)
          .Bind("a_log", a_log)
          .Bind("dt_bias", dt_bias)
          .Bind("norm", gated_norm);

      Tensor<Mixins...> conv_state = conv_state_in;
      if (!conv_state.GetStatus().ok()) {
        conv_state = Tensor<Mixins...>(
            {.type = Type::kFP32,
             .shape = {batch, state_len, conv_dim},
             .buffer = std::vector<float>(
                 static_cast<size_t>(batch) * state_len * conv_dim, 0.0f)});
      }
      Tensor<Mixins...> state = recurrent_state_in;
      if (!state.GetStatus().ok()) {
        state = Tensor<Mixins...>(
            {.type = Type::kFP32,
             .shape = {batch, num_v_heads, k_dim, v_dim},
             .buffer = std::vector<float>(
                 static_cast<size_t>(batch) * num_v_heads * k_dim * v_dim,
                 0.0f)});
      }

      auto op = std::make_shared<graph::GatedDeltaNetRecurrentOperation>();
      RegisterMixins<Mixins...>(op);
      op->num_k_heads = num_k_heads;
      op->num_v_heads = num_v_heads;
      op->head_k_dim = k_dim;
      op->head_v_dim = v_dim;
      op->rms_norm_eps = config.rms_norm_eps;
      op->conv_kernel_size = kernel;
      op->sigmoid_output_gate = sigmoid_output_gate;
      op->capture_snapshots = true;
      op->inputs = {mixed_qkv.GetRaw(),  z.GetRaw(),
                    a.GetRaw(),          b.GetRaw(),
                    state.GetRaw(),      a_log.GetRaw(),
                    dt_bias.GetRaw(),    gated_norm.GetRaw(),
                    conv_state.GetRaw(), conv_filter.GetRaw()};

      auto out_group =
          graph::NewTensorGroup(5, absl::SourceLocation::current());
      op->outputs_group = out_group;
      out_group->producer = op;
      const graph::TensorInformation& in_info = *GetInfo(mixed_qkv.GetRaw());
      out_group->tensor_infos[0].shape = {batch, seq_len,
                                          config.LinearValueDim()};
      out_group->tensor_infos[0].type = in_info.type;
      out_group->tensor_infos[1].shape = {batch, num_v_heads, k_dim, v_dim};
      out_group->tensor_infos[1].type = Type::kFP32;
      out_group->tensor_infos[2].shape = {batch, state_len, conv_dim};
      out_group->tensor_infos[2].type = in_info.type;
      out_group->tensor_infos[3].shape = {batch, (seq_len - 1) * num_v_heads,
                                          k_dim, v_dim};
      out_group->tensor_infos[3].type = Type::kFP32;
      out_group->tensor_infos[4].shape = {batch, (seq_len - 1) * state_len,
                                          conv_dim};
      out_group->tensor_infos[4].type = in_info.type;

      Tensor<Mixins...> o(graph::GetTensor(0, out_group));
      Tensor<Mixins...> state_out(graph::GetTensor(1, out_group));
      Tensor<Mixins...> conv_state_out(graph::GetTensor(2, out_group));
      Tensor<Mixins...> rec_snaps(graph::GetTensor(3, out_group));
      Tensor<Mixins...> conv_snaps(graph::GetTensor(4, out_group));
      graph::OpDebugger::DebugOp(*op);
      scope.Bind("output", o)
          .Bind("conv_state_out", conv_state_out)
          .Bind("recurrent_state_out", state_out)
          .Bind("conv_snapshots_packed", conv_snaps)
          .Bind("recurrent_snapshots_packed", rec_snaps);
      return {std::move(o), std::move(conv_state_out), std::move(state_out),
              std::move(conv_snaps), std::move(rec_snaps)};
    }
  }

  std::vector<Tensor<Mixins...>> o_steps;
  std::vector<Tensor<Mixins...>> conv_snaps;
  std::vector<Tensor<Mixins...>> rec_snaps;
  o_steps.reserve(seq_len);
  conv_snaps.reserve(seq_len - 1);
  rec_snaps.reserve(seq_len - 1);
  Tensor<Mixins...> step_conv = conv_state_in;
  Tensor<Mixins...> step_rec = recurrent_state_in;
  const int qkv_width = mixed_qkv.GetShape()[2];
  const int z_width = z.GetShape()[2];
  const int a_width = a.GetShape()[2];
  const int b_width = b.GetShape()[2];
  for (int t = 0; t < seq_len; ++t) {
    Tensor<Mixins...> step_qkv =
        Slice(mixed_qkv, {0, t, 0}, {batch, 1, qkv_width});
    Tensor<Mixins...> step_z = (z.GetRaw() == mixed_qkv.GetRaw())
                                   ? step_qkv
                                   : Slice(z, {0, t, 0}, {batch, 1, z_width});
    Tensor<Mixins...> step_a =
        (a.GetRaw() == mixed_qkv.GetRaw())
            ? step_qkv
            : ((a.GetRaw() == z.GetRaw())
                   ? step_z
                   : Slice(a, {0, t, 0}, {batch, 1, a_width}));
    Tensor<Mixins...> step_b = (b.GetRaw() == a.GetRaw())
                                   ? step_a
                                   : Slice(b, {0, t, 0}, {batch, 1, b_width});
    auto [step_o, next_conv, next_rec] = GatedDeltaNetConvRecurrent(
        step_qkv, step_conv, conv_filter, step_z, step_a, step_b, step_rec,
        a_log, dt_bias, gated_norm, config, eps, sigmoid_output_gate);
    o_steps.push_back(std::move(step_o));
    step_conv = std::move(next_conv);
    step_rec = std::move(next_rec);
    if (t + 1 < seq_len) {
      conv_snaps.push_back(step_conv);
      rec_snaps.push_back(step_rec);
    }
  }
  Tensor<Mixins...> o = ConcatenateMany(std::move(o_steps), /*axis=*/1);
  Tensor<Mixins...> conv_snaps_packed =
      conv_snaps.size() == 1
          ? std::move(conv_snaps[0])
          : ConcatenateMany(std::move(conv_snaps), /*axis=*/1);
  Tensor<Mixins...> rec_snaps_packed =
      rec_snaps.size() == 1 ? std::move(rec_snaps[0])
                            : ConcatenateMany(std::move(rec_snaps), /*axis=*/1);
  return {std::move(o), std::move(step_conv), std::move(step_rec),
          std::move(conv_snaps_packed), std::move(rec_snaps_packed)};
}

}  // namespace models::qwen3_5
}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_H_
