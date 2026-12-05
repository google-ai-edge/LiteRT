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

#include "tensor/examples/ops/transformer/transformer_ops_common.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_graph.h"
#include "tensor/internal/graph.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {

absl::Status ValidateScalarOrSize1Tensor(const Tensor& tensor,
                                         absl::string_view name,
                                         absl::string_view op_name) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(tensor));
  if (info.shape.empty()) {
    return absl::OkStatus();
  }
  if (info.shape.size() == 1 && info.shape[0] == 1) {
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError(absl::StrFormat(
      "%s %s tensor must be a scalar or have shape [1]. Got shape [%s]",
      op_name, name, absl::StrJoin(info.shape, ", ")));
}

absl::Status ValidateFp32Tensor(const Tensor& tensor,
                                absl::string_view op_name) {
  LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(tensor))
      << op_name << " missing tensor information.";
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(tensor));
  if (info.type != Type::kFP32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s only supports FP32 tensors. Got type id %d.",
                        op_name, static_cast<int>(info.type)));
  }
  return absl::OkStatus();
}

absl::StatusOr<RopeCosSinTensors> PopulateFillRopeCosSinBuffers(
    const graph::Operation& op) {
  constexpr absl::string_view op_name = "FillRopeCosSin";

  LRT_TENSOR_ASSIGN_OR_RETURN(const FillRopeCosSinOperation& data,
                              op.As<FillRopeCosSinOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<graph::Tensor> outputs,
                              graph::GetOutputs(op));
  if (outputs.size() != 2) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 2 outputs, got %d", op_name, outputs.size()));
  }

  Tensor cos_tensor = outputs[0];
  Tensor sin_tensor = outputs[1];
  LRT_TENSOR_RETURN_IF_ERROR(ValidateFp32Tensor(cos_tensor, op_name));
  LRT_TENSOR_RETURN_IF_ERROR(ValidateFp32Tensor(sin_tensor, op_name));

  LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & cos_info,
                              graph::GetInfo(cos_tensor));
  LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & sin_info,
                              graph::GetInfo(sin_tensor));
  if (cos_info.shape.size() != 4 || sin_info.shape.size() != 4 ||
      cos_info.shape != sin_info.shape || cos_info.shape[0] != 1 ||
      cos_info.shape[1] != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects matching cos/sin shape [1,1,seq,dim]; got "
                        "cos=[%s] sin=[%s]",
                        op_name, absl::StrJoin(cos_info.shape, ", "),
                        absl::StrJoin(sin_info.shape, ", ")));
  }

  const int32_t seq_len = cos_info.shape[2];
  const int32_t head_dim = cos_info.shape[3];
  if (seq_len <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s invalid shape [1,1,%d,%d]; requires seq>0, dim>0, dim even",
        op_name, seq_len, head_dim));
  }

  const float rope_base = data.rope_base;
  if (!std::isfinite(rope_base) || rope_base <= 0.0f) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s requires positive finite rope_base; got %g", op_name, rope_base));
  }

  std::vector<float> cos_values(static_cast<size_t>(seq_len) *
                                static_cast<size_t>(head_dim));
  std::vector<float> sin_values(static_cast<size_t>(seq_len) *
                                static_cast<size_t>(head_dim));

  const int half_dim = head_dim / 2;
  for (int pos = 0; pos < seq_len; ++pos) {
    for (int i = 0; i < half_dim; ++i) {
      const float freq = 1.0f / std::pow(rope_base, 2.0f * i / head_dim);
      const float angle = static_cast<float>(pos) * freq;
      const float cos_val = std::cos(angle);
      const float sin_val = std::sin(angle);
      cos_values[static_cast<size_t>(pos) * head_dim + i] = cos_val;
      cos_values[static_cast<size_t>(pos) * head_dim + half_dim + i] = cos_val;
      sin_values[static_cast<size_t>(pos) * head_dim + i] = sin_val;
      sin_values[static_cast<size_t>(pos) * head_dim + half_dim + i] = sin_val;
    }
  }

  cos_info.buffer = OwningCpuBuffer::Copy<Type::kFP32>(cos_values);
  sin_info.buffer = OwningCpuBuffer::Copy<Type::kFP32>(sin_values);
  return RopeCosSinTensors{.cos = cos_tensor, .sin = sin_tensor};
}

}  // namespace litert::tensor::graph
