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

#include "tensor/examples/ops/transformer/transformer_ops_nnpack.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/conversion.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_common.h"
#include "tensor/examples/ops/transformer/transformer_ops_graph.h"
#include "tensor/internal/graph.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {

absl::Status LowerFillAttentionMaskOp(const graph::Operation& op,
                                      NnpackBuildContext& ctx) {
  constexpr absl::string_view op_name = "FillAttentionMask";

  LRT_TENSOR_ASSIGN_OR_RETURN(const FillAttentionMaskOperation& data,
                              op.As<FillAttentionMaskOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<graph::Tensor> outputs,
                              graph::GetOutputs(op));
  if (outputs.size() != 1) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 1 output, got %d", op_name, outputs.size()));
  }
  Tensor output = outputs.front();
  LRT_TENSOR_RETURN_IF_ERROR(ValidateFp32Tensor(output, op_name));

  LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & output_info,
                              graph::GetInfo(output));
  if (output_info.shape.size() < 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s output shape must have at least 2 dims, got %d",
                        op_name, output_info.shape.size()));
  }

  const int32_t seq_q = output_info.shape[output_info.shape.size() - 2];
  const int32_t seq_k = output_info.shape[output_info.shape.size() - 1];
  if (seq_q <= 0 || seq_k <= 0 || seq_q != seq_k) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects output shape [..., S, S] with S>0; got [%s]", op_name,
        absl::StrJoin(output_info.shape, ", ")));
  }

  constexpr int64_t kMaxElems = std::numeric_limits<int32_t>::max();
  const int seq_len = static_cast<int>(seq_q);
  const int64_t elems_per_matrix =
      static_cast<int64_t>(seq_len) * static_cast<int64_t>(seq_len);
  if (elems_per_matrix <= 0 || elems_per_matrix > kMaxElems) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s output shape [%s] too large for current implementation", op_name,
        absl::StrJoin(output_info.shape, ", ")));
  }

  int64_t leading = 1;
  for (size_t i = 0; i + 2 < output_info.shape.size(); ++i) {
    const int32_t dim = output_info.shape[i];
    if (dim <= 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s does not support non-positive leading dims. Got shape [%s]",
          op_name, absl::StrJoin(output_info.shape, ", ")));
    }
    if (leading > kMaxElems / dim) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s output shape [%s] too large for current implementation", op_name,
          absl::StrJoin(output_info.shape, ", ")));
    }
    leading *= static_cast<int64_t>(dim);
  }

  if (leading > kMaxElems / elems_per_matrix) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s output shape [%s] too large for current implementation", op_name,
        absl::StrJoin(output_info.shape, ", ")));
  }
  const int64_t total_elems = leading * elems_per_matrix;

  const float neg_inf = std::numeric_limits<float>::lowest();
  std::vector<float> values(static_cast<size_t>(total_elems));
  const bool is_local = data.is_local;
  const int sliding_window_size = data.sliding_window_size;
  for (int64_t b = 0; b < leading; ++b) {
    const int64_t base = b * elems_per_matrix;
    for (int i = 0; i < seq_len; ++i) {
      for (int j = 0; j < seq_len; ++j) {
        const bool is_causal_masked = (j > i);
        const bool is_sliding_masked = is_local && (sliding_window_size > 0) &&
                                       (i - j >= sliding_window_size);
        values[static_cast<size_t>(base + i * seq_len + j)] =
            (is_causal_masked || is_sliding_masked) ? neg_inf : 0.0f;
      }
    }
  }

  output_info.buffer = OwningCpuBuffer::Copy<Type::kFP32>(values);
  LRT_TENSOR_RETURN_IF_ERROR(ctx.DefineValue(output).status());
  return absl::OkStatus();
}

absl::Status LowerFillRopeCosSinOp(const graph::Operation& op,
                                   NnpackBuildContext& ctx) {
  LRT_TENSOR_ASSIGN_OR_RETURN(RopeCosSinTensors cos_sin,
                              PopulateFillRopeCosSinBuffers(op));
  LRT_TENSOR_RETURN_IF_ERROR(ctx.DefineValue(cos_sin.cos).status());
  LRT_TENSOR_RETURN_IF_ERROR(ctx.DefineValue(cos_sin.sin).status());
  return absl::OkStatus();
}

}  // namespace litert::tensor::graph
