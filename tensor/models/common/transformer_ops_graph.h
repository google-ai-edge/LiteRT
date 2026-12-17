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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_OPS_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_OPS_GRAPH_H_

// Graph operation descriptors for the shared composite transformer blocks in
// `transformer_blocks.h` (`SwiGluMlpGateUp`, `GqaQkvPrep`, `GqaSdpaGate`,
// `CausalConv1dSiLU`).

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/internal/graph.h"

namespace litert::tensor::graph {

struct SwiGluMlpGateUpOperation : Operation {
  bool use_gelu = false;
  absl::string_view GetName() const override { return "SwiGluMlpGateUp"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct GqaQkvPrepOperationData {
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  int rotary_dim = 0;
  bool gated_q_proj = false;
  float rms_norm_eps = 1e-6f;
  bool value_rms_norm = false;
  bool use_k_as_v = false;
  bool q_only = false;
  float rope_proportion = 1.0f;
  // When true (decode passes with `seq_len == 1` and `!q_only`), takes an
  // extra INT32 `[1, 1, 1, 4]` `kv_write_pos` input and produces two extra
  // `[1, num_kv_heads, kv_cache_capacity, head_dim]` outputs into which the
  // kernel writes the new token's K and V directly at the target slot.
  bool write_kv_cache = false;
  int kv_cache_capacity = 0;
  bool kv_cache_ring_buffer = false;
};

struct GqaQkvPrepOperation : public GqaQkvPrepOperationData, Operation {
  absl::string_view GetName() const override { return "GqaQkvPrep"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct GqaSdpaGateOperationData {
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  float scale = 1.0f;
  bool has_cache = false;
  bool has_gate = false;
  int sliding_window = 0;
  // When true (`seq_len == 1`, `!has_gate`), `inputs[0]` is the raw projected Q
  // `[batch, 1, num_heads * head_dim]` and three trailing inputs
  // (`q_norm`, `cos`, `sin`) provide per-head RMSNorm and RoPE inline inside
  // the decode SDPA kernel, eliminating a separate Q-only `GqaQkvPrep` pass.
  bool inline_q_prep = false;
  int rotary_dim = 0;
  float rms_norm_eps = 1e-6f;
  float rope_proportion = 1.0f;
};

struct GqaSdpaGateOperation : public GqaSdpaGateOperationData, Operation {
  absl::string_view GetName() const override { return "GqaSdpaGate"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct CausalConv1dSiLUOperationData {
  int conv_dim = 0;
  int kernel_size = 0;
};

struct CausalConv1dSiLUOperation : public CausalConv1dSiLUOperationData,
                                   Operation {
  absl::string_view GetName() const override { return "CausalConv1dSiLU"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct SparseMoeGatedMlpOperationData {
  int num_experts = 0;
  int num_experts_per_tok = 0;
  int hidden_size = 0;
  int moe_intermediate_size = 0;
  bool use_sigmoid_gating = true;
  bool has_expert_bias = false;
  bool has_separate_router_input = false;
  bool has_per_expert_scale = false;
  bool norm_topk_prob = true;
  float norm_eps = 1e-6f;
  float routed_scaling_factor = 1.0f;
  bool use_gelu = false;
};

struct SparseMoeGatedMlpOperation : public SparseMoeGatedMlpOperationData,
                                    Operation {
  absl::string_view GetName() const override { return "SparseMoeGatedMlp"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct PerLayerInputPrepOperationData {
  int num_layers = 0;
  int ple_dim = 0;
  int hidden_size = 0;
  float rms_norm_eps = 1e-6f;
};

struct PerLayerInputPrepOperation : public PerLayerInputPrepOperationData,
                                    Operation {
  absl::string_view GetName() const override { return "PerLayerInputPrep"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct PleGateSliceMulOperationData {
  int layer_idx = 0;
  int ple_dim = 0;
};

struct PleGateSliceMulOperation : public PleGateSliceMulOperationData,
                                  Operation {
  absl::string_view GetName() const override { return "PleGateSliceMul"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct RmsNormResidualRmsNormOperationData {
  float rms_norm_eps = 1e-6f;
  bool emit_residual = true;
  bool has_norm2 = true;
  bool has_output_clamp = false;
  float output_clamp_min = 0.0f;
  float output_clamp_max = 0.0f;
};

struct RmsNormResidualRmsNormOperation
    : public RmsNormResidualRmsNormOperationData,
      Operation {
  absl::string_view GetName() const override {
    return "RmsNormResidualRmsNorm";
  }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

}  // namespace litert::tensor::graph

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_OPS_GRAPH_H_
