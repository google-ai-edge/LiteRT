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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_GRAPH_H_

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_ops_graph.h"  // IWYU pragma: export

namespace litert::tensor::graph {

struct SplitQGateOperationData {
  int num_heads = 0;
  int head_dim = 0;
};

struct SplitQGateOperation : public SplitQGateOperationData, Operation {
  absl::string_view GetName() const override { return "SplitQGate"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct DualQkNormOperationData {
  float epsilon = 1e-6f;
};

struct DualQkNormOperation : public DualQkNormOperationData, Operation {
  absl::string_view GetName() const override { return "DualQkNorm"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct PartialRopeOperationData {
  int rotary_dim = 0;
};

struct PartialRopeOperation : public PartialRopeOperationData, Operation {
  absl::string_view GetName() const override { return "PartialRope"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct SigmoidGateOperation : Operation {
  absl::string_view GetName() const override { return "SigmoidGate"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct SsmProjAbOperation : Operation {
  absl::string_view GetName() const override { return "SsmProjAb"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

struct GatedDeltaNetRecurrentOperationData {
  int num_k_heads = 0;
  int num_v_heads = 0;
  int head_k_dim = 0;
  int head_v_dim = 0;
  float rms_norm_eps = 1e-6f;
  // When > 0, the operation also runs the causal depthwise conv1d + SiLU of
  // this kernel size: input 0 is the pre-conv projection, inputs 8 and 9 are
  // `conv_state_in` and the conv filter, and output 2 is `conv_state_out`
  // (see `GatedDeltaNetConvRecurrent` in qwen3_5_ops.h).
  int conv_kernel_size = 0;
  // When true, uses `sigmoid(z)` (for `output_gate_type = "sigmoid"`) instead
  // of `SiLU(z)` (`z * sigmoid(z)`) as the post-RMSNorm output gate.
  bool sigmoid_output_gate = false;
  // When true (requires `conv_kernel_size > 0` and `seq_len >= 2`), the
  // operation emits two additional packed intermediate-state outputs for
  // speculative verify rollback:
  //   - output 3: `recurrent_snapshots_out`
  //     `[B, (seq_len - 1) * H_v, D_k, D_v]`
  //   - output 4: `conv_snapshots_out` `[B, (seq_len - 1) * (K - 1), conv_dim]`
  // holding the post-token states for tokens `t = 0 .. seq_len - 2`.
  bool capture_snapshots = false;
};

struct GatedDeltaNetRecurrentOperation
    : public GatedDeltaNetRecurrentOperationData,
      Operation {
  absl::string_view GetName() const override {
    return "GatedDeltaNetRecurrent";
  }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

}  // namespace litert::tensor::graph

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_GRAPH_H_
