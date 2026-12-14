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

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/internal/graph.h"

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

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_OPS_TRANSFORMER_TRANSFORMER_OPS_COMMON_H_
