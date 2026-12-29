// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_EXPERTS_PARSER_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_EXPERTS_PARSER_H_

#include <cstdint>
#include <optional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

constexpr const char kMoeExpertsType[] = "moe_experts";

using MoeScaleTensor =
    ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>;

struct MoeExpertsAttributes {
  enum class WeightType {
    kFp32,
    kInt8,
    kInt4,
    kInt2,
  };
  enum class Activation {
    kGeluTanh,
    kSilu,
  };

  int num_experts = 0;
  int num_active_experts = 0;
  int model_dim = 0;
  int hidden_dim = 0;
  WeightType weight_type = WeightType::kFp32;
  Activation activation = Activation::kGeluTanh;
  // Optional softcaps applied to the linear gate factor and up (`ff1`)
  // projection (disabled when <= 0). For SiLU, `gate_softcap` bounds the
  // linear factor only while sigmoid sees the uncapped gate:
  // `tanh(gate / gate_softcap) * gate_softcap * sigmoid(gate)`.
  float gate_softcap = 0.0f;
  float up_softcap = 0.0f;
  float weight_zero_point = 0.0f;
  // Non-shared quantized weights borrow the packed TFLite constant buffers
  // until GPU model construction. Shared weights remain graph inputs instead.
  using LocalWeights = std::optional<absl::Span<const int8_t>>;
  LocalWeights ff_gate_weight;
  LocalWeights ff1_weight;
  LocalWeights linear_weight;
  // Per-expert (blockwise) weight scales, shaped
  // [out_channels, experts, 1, blocks_per_row]. When a scale tensor is shared
  // across subgraphs it is converted to the GPU scale layout once by
  // SharedMemoryManager and consumed through the node's scale input; the
  // attribute then only carries the shape (`empty()` is true). Otherwise the
  // attribute holds the data and the kernel uploads it per subgraph.
  std::optional<MoeScaleTensor> ff_gate_scale;
  std::optional<MoeScaleTensor> ff1_scale;
  std::optional<MoeScaleTensor> linear_scale;
  // Optional Kronecker rotation factors applied to the intermediate hidden
  // activation (`act(gate) * ff1`) before `linear_weight`: `q2` (`[d, 1, 1, d]`,
  // storing `Q2^T`) and optional `q1` (`[m, 1, 1, m]`, storing `Q1`, where
  // `m * d == hidden_dim`).
  std::optional<MoeScaleTensor> hidden_rot_q2;
  std::optional<MoeScaleTensor> hidden_rot_q1;
  int hidden_rot_q2_input_index = -1;
  int hidden_rot_q1_input_index = -1;
};

class MoeExpertsOperationParser : public TFLiteOperationParser {
 public:
  absl::Status IsSupported(const TfLiteContext* context,
                           const TfLiteNode* tflite_node,
                           const TfLiteRegistration*) final;

  void Parse(const TfLiteNode* tflite_node, const TfLiteRegistration*,
             ::ml_drift::GraphFloat32* graph, ObjectReader* reader) final;
};

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_EXPERTS_PARSER_H_
