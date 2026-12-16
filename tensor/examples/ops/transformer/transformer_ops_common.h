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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_COMMON_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_COMMON_H_

#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {

// Output tensor pair returned by `PopulateFillRopeCosSinBuffers`.
struct RopeCosSinTensors {
  Tensor cos;
  Tensor sin;
};

// Validates that `tensor` has either a scalar shape `[]` or a 1-element shape
// `[1]`, returning `InvalidArgumentError` referencing `op_name` and `name`
// otherwise.
absl::Status ValidateScalarOrSize1Tensor(const Tensor& tensor,
                                         absl::string_view name,
                                         absl::string_view op_name);

// Validates that `tensor` is valid and has element type `Type::kFP32`,
// returning an error referencing `op_name` otherwise.
absl::Status ValidateFp32Tensor(const Tensor& tensor,
                                absl::string_view op_name);

// Validates a `FillRopeCosSinOperation`, precomputes the `[1, 1, seq_len,
// head_dim]` FP32 cosine and sine RoPE lookup tables, attaches them as CPU
// buffers on the op's two output tensors, and returns `{cos, sin}`.
absl::StatusOr<RopeCosSinTensors> PopulateFillRopeCosSinBuffers(
    const graph::Operation& op);

}  // namespace litert::tensor::graph

namespace litert::tensor {

// The value of `RmsNorm` (transformer_ops.h) built from elementary operations:
// `input * rsqrt(mean(input^2, last axis) + epsilon) * scale`.
//
// For backends without an RMS norm primitive. `scale` may be invalid, for a
// norm without a scale. `epsilon` is a scalar or has shape `[1]`.
template <class... Mixins>
Tensor<Mixins...> DecomposedRmsNorm(const Tensor<Mixins...>& input,
                                    const Tensor<Mixins...>& scale,
                                    const Tensor<Mixins...>& epsilon) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(input, epsilon));
  const bool has_scale = scale != TensorHandle::Invalid();
  if (has_scale) {
    LRT_TENSOR_RETURN_IF_ERROR(scale);
  }
  if (input.GetShape().empty()) {
    return TensorHandle(absl::InvalidArgumentError(
        "RmsNorm input tensor must have at least 1 dimension."));
  }
  LRT_TENSOR_RETURN_IF_ERROR(graph::ValidateScalarOrSize1Tensor(
      epsilon.GetRaw(), "epsilon", "RmsNorm"));

  const int last_axis = static_cast<int>(input.GetShape().size()) - 1;
  Tensor<Mixins...> mean_x2 =
      Mean(Square(input), {last_axis}, /*keep_dims=*/true);
  Tensor<Mixins...> norm_input = Mul(input, Rsqrt(Add(mean_x2, epsilon)));
  return has_scale ? Mul(std::move(norm_input), scale) : std::move(norm_input);
}

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_COMMON_H_
