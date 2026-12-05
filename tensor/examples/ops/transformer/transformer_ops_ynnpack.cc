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

#include "tensor/examples/ops/transformer/transformer_ops_ynnpack.h"

#include "absl/status/status.h"  // from @com_google_absl
#include "tensor/backends/ynnpack/arithmetic.h"
#include "tensor/backends/ynnpack/conversion.h"
#include "tensor/examples/ops/transformer/transformer_ops_graph.h"
#include "tensor/examples/ops/transformer/transformer_ops_nnpack.h"
#include "tensor/internal/graph.h"

namespace litert::tensor::graph {

absl::Status OpMixin<FillAttentionMaskOperation, YnnpackMixinTag>::ToYnnpack(
    const graph::Operation& op, YnnpackBuildContext& ctx) const {
  return LowerFillAttentionMaskOp(op, ctx);
}

absl::Status OpMixin<FillRopeCosSinOperation, YnnpackMixinTag>::ToYnnpack(
    const graph::Operation& op, YnnpackBuildContext& ctx) const {
  return LowerFillRopeCosSinOp(op, ctx);
}

absl::Status OpMixin<RmsNormOperation, YnnpackMixinTag>::ToYnnpack(
    const graph::Operation& op, YnnpackBuildContext& ctx) const {
  return LowerRmsNormLikeOp<YnnpackMixinTag, RmsNormOperation>(op, ctx,
                                                               "RmsNorm");
}

absl::Status OpMixin<QkNormOperation, YnnpackMixinTag>::ToYnnpack(
    const graph::Operation& op, YnnpackBuildContext& ctx) const {
  return LowerRmsNormLikeOp<YnnpackMixinTag, QkNormOperation>(op, ctx,
                                                              "QkNorm");
}

}  // namespace litert::tensor::graph
