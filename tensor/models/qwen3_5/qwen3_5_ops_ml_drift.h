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

// IWYU pragma: always_keep

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_ML_DRIFT_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_ML_DRIFT_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/internal/graph.h"
#include "tensor/internal/mixin.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: export
#include "tensor/models/qwen3_5/qwen3_5_ops_graph.h"

namespace litert::tensor::graph {

#define LRT_TENSOR_DECLARE_QWEN35_ML_DRIFT_MIXIN(OpType)     \
  template <>                                                \
  class OpMixin<OpType, MlDriftMixinTag>                     \
      : public MlDriftOperation {                            \
   public:                                                   \
    absl::Status ToMlDrift(                                  \
        const graph::Operation& op,                          \
        MlDriftBuildContext& ctx) const override;            \
  };

LRT_TENSOR_DECLARE_QWEN35_ML_DRIFT_MIXIN(SplitQGateOperation)
LRT_TENSOR_DECLARE_QWEN35_ML_DRIFT_MIXIN(DualQkNormOperation)
LRT_TENSOR_DECLARE_QWEN35_ML_DRIFT_MIXIN(PartialRopeOperation)
LRT_TENSOR_DECLARE_QWEN35_ML_DRIFT_MIXIN(SigmoidGateOperation)
LRT_TENSOR_DECLARE_QWEN35_ML_DRIFT_MIXIN(GatedDeltaNetRecurrentOperation)

#undef LRT_TENSOR_DECLARE_QWEN35_ML_DRIFT_MIXIN

}  // namespace litert::tensor::graph

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_OPS_ML_DRIFT_H_
