/* Copyright 2025 Google LLC.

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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_ML_DRIFT_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_ML_DRIFT_H_

#include "absl/status/status.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/examples/ops/transformer/transformer_ops_graph.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/mixin.h"

namespace litert::tensor {
namespace graph {

template <>
class OpMixin<RotaryEmbeddingOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<RmsNormOperation, MlDriftMixinTag> : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<FillSegmentPosOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<FillAttentionMaskOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<FillRopeCosSinOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<AddValuesToKvCacheOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<AddValuesToCacheOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<QkNormOperation, MlDriftMixinTag> : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<ActivationSparsityOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<SelectMaskOperation, MlDriftMixinTag> : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<WriteCurrentTokensOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<MatMulWithCacheOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<ExtractLocalCacheOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<SoftmaxWithRuntimeCheckOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

}  // namespace graph
}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_ML_DRIFT_H_
