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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_NNPACK_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_NNPACK_H_

#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/backends/common_nnpack/conversion.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_common.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {

// Lowers a `FillAttentionMaskOperation` for `NnpackBuildContext`-based CPU
// backends (XNNPACK, YNNPACK) by materializing a static causal (and optional
// local sliding-window) FP32 attention mask buffer on the output tensor and
// defining it in `ctx`. Note: ignores runtime `params`/`is_decode` inputs and
// requires a square `[..., S, S]` output shape.
absl::Status LowerFillAttentionMaskOp(const graph::Operation& op,
                                      NnpackBuildContext& ctx);

// Lowers a `FillRopeCosSinOperation` for `NnpackBuildContext`-based CPU
// backends (XNNPACK, YNNPACK) by precomputing the `[1, 1, seq_len, head_dim]`
// FP32 cosine and sine RoPE lookup tables and defining both outputs in `ctx`.
absl::Status LowerFillRopeCosSinOp(const graph::Operation& op,
                                   NnpackBuildContext& ctx);

// Lowers an RMSNorm-like operation (`RmsNormOperation` or `QkNormOperation`)
// for backends without a dedicated fused RMSNorm primitive (XNNPACK, YNNPACK)
// by inlining the decomposed `input * rsqrt(mean(input^2) + eps) * scale`
// implementation graph into `ctx`.
template <typename MixinTag, typename NormOp>
absl::Status LowerRmsNormLikeOp(const graph::Operation& op,
                                NnpackBuildContext& ctx,
                                absl::string_view op_name) {
  if (op.inputs.size() < 2 || op.inputs.size() > 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 2 or 3 inputs (input, scale[, epsilon])", op_name));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<graph::Tensor> outputs,
                              graph::GetOutputs(op));
  if (outputs.size() != 1) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 1 output, got %d", op_name, outputs.size()));
  }
  const graph::Tensor& original_output = outputs.front();
  LRT_TENSOR_RETURN_IF_ERROR(ctx.DefineValue(original_output).status());

  LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(op.inputs[0]));
  using BackendTensor = litert::tensor::Tensor<MixinTag>;
  BackendTensor input(BackendTensor(op.inputs[0]).ShallowClone());
  if (input.GetShape().empty()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s input tensor must have at least 1 dimension.", op_name));
  }

  BackendTensor scale = TensorHandle::Invalid();
  const bool has_scale = op.inputs[1].group != nullptr;
  if (has_scale) {
    LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(op.inputs[1]));
    scale = BackendTensor(op.inputs[1]).ShallowClone();
  }

  BackendTensor eps = TensorHandle::Invalid();
  const bool has_epsilon =
      op.inputs.size() > 2 && op.inputs[2].group != nullptr;
  if (has_epsilon) {
    LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(op.inputs[2]));
    LRT_TENSOR_RETURN_IF_ERROR(
        ValidateScalarOrSize1Tensor(op.inputs[2], "epsilon", op_name));
    eps = BackendTensor(op.inputs[2]).ShallowClone();
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(const NormOp& data, op.As<NormOp>());
    const Type input_type = input.GetType();
    std::shared_ptr<OwningCpuBuffer> eps_buf;
    if (input_type == Type::kFP32) {
      eps_buf = OwningCpuBuffer::Copy<Type::kFP32>({data.epsilon});
    } else if (input_type == Type::kFP16) {
      eps_buf = OwningCpuBuffer::Copy<Type::kFP16>({fp16_t(data.epsilon)});
    } else if (input_type == Type::kBF16) {
      eps_buf = OwningCpuBuffer::Copy<Type::kBF16>({bf16_t(data.epsilon)});
    } else {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s only supports FP32, FP16, or BF16 input tensors. Got type id %d.",
          op_name, static_cast<int>(input_type)));
    }
    eps = BackendTensor({.name = "epsilon",
                         .type = input_type,
                         .shape = {},
                         .buffer = std::move(eps_buf)});
  }

  BackendTensor x2 = Square(input);
  const int last_axis = static_cast<int>(input.GetShape().size()) - 1;
  BackendTensor mean_x2 = Mean(x2, {last_axis}, /*keep_dims=*/true);
  BackendTensor mean_x2_eps = Add(mean_x2, eps);
  BackendTensor rsqrt_mean_x2_eps = Rsqrt(mean_x2_eps);
  BackendTensor norm_input = Mul(input, rsqrt_mean_x2_eps);

  BackendTensor composite_output =
      has_scale ? Mul(std::move(norm_input), scale) : std::move(norm_input);

  std::vector<graph::Tensor> inlined_inputs = {input.GetRaw(), scale.GetRaw()};
  if (op.inputs.size() > 2) {
    inlined_inputs.push_back(has_epsilon ? eps.GetRaw()
                                         : TensorHandle::Invalid().GetRaw());
  }
  return InlineImplementationGraphFor(op, inlined_inputs,
                                      {composite_output.GetRaw()}, ctx);
}

}  // namespace litert::tensor::graph

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_NNPACK_H_
