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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_OPS_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_OPS_GRAPH_H_

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_ops_graph.h"  // IWYU pragma: export

namespace litert::tensor::graph {

// Fused LFM2 ShortConv:
//   B, C, x = chunk(bcx, 3)  (bcx is [batch, seq_len, 3 * hidden_size])
//   u = B * x
//   y = C * causal_dwconv([conv_state_in; u], conv_filter)
//   conv_state_out = last (kernel_size - 1) tokens of [conv_state_in; u]
struct Lfm2ShortConvOperationData {
  int hidden_size = 0;
  int kernel_size = 0;
};

struct Lfm2ShortConvOperation : public Lfm2ShortConvOperationData, Operation {
  absl::string_view GetName() const override { return "Lfm2ShortConv"; }
  LRT_TENSOR_DEFINE_OPERATION_TYPE_IDENTIFICATION
};

using Lfm2SwiGluMlpGateUpOperation = SwiGluMlpGateUpOperation;
using Lfm2GqaQkvPrepOperationData = GqaQkvPrepOperationData;
using Lfm2GqaQkvPrepOperation = GqaQkvPrepOperation;
using Lfm2GqaSdpaOperationData = GqaSdpaGateOperationData;
using Lfm2GqaSdpaOperation = GqaSdpaGateOperation;

}  // namespace litert::tensor::graph

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_OPS_GRAPH_H_
