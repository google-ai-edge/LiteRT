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

#include "ml_drift_delegate/delegate/composite/l2_clip_parser.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"
#include "tflite/kernels/kernel_util.h"

namespace litert::ml_drift {

absl::StatusOr<L2ClipAttributes> ParseL2ClipAttributes(
    const TfLiteNode& tflite_node) {
  L2ClipAttributes attr;
  const uint8_t* buffer_t = nullptr;
  size_t length = 0;
  if (tflite_node.custom_initial_data != nullptr &&
      tflite_node.custom_initial_data_size != 0) {
    if (tflite_node.custom_initial_data_size < 0) {
      return absl::InvalidArgumentError(
          "Negative custom_initial_data_size in L2Clip.");
    }
    buffer_t =
        reinterpret_cast<const uint8_t*>(tflite_node.custom_initial_data);
    length = static_cast<size_t>(tflite_node.custom_initial_data_size);
  } else if (tflite_node.builtin_data != nullptr) {
    const auto* composite_params =
        static_cast<const TfLiteStablehloCompositeParams*>(
            tflite_node.builtin_data);
    if (composite_params != nullptr &&
        composite_params->attributes != nullptr &&
        composite_params->attributes_size > 0) {
      buffer_t = reinterpret_cast<const uint8_t*>(composite_params->attributes);
      length = composite_params->attributes_size;
    }
  }
  if (buffer_t != nullptr && length > 0) {
    constexpr size_t kMaxAttrBufferBytes = 1 << 20;
    if (length > kMaxAttrBufferBytes ||
        !flexbuffers::VerifyBuffer(buffer_t, length)) {
      return absl::InvalidArgumentError(
          "Malformed FlexBuffers attribute buffer in L2Clip.");
    }
    const flexbuffers::Reference root = flexbuffers::GetRoot(buffer_t, length);
    if (!root.IsMap()) {
      return absl::InvalidArgumentError(
          "Expected FlexBuffers map root for L2Clip attributes.");
    }
    const flexbuffers::Map flexbuffer_map = root.AsMap();
    const flexbuffers::Reference threshold_ref = flexbuffer_map["threshold"];
    if (!threshold_ref.IsNull()) {
      if (!threshold_ref.IsNumeric()) {
        return absl::InvalidArgumentError(
            "L2Clip attribute 'threshold' must be numeric.");
      }
      attr.threshold = threshold_ref.AsFloat();
    }
  }
  return attr;
}

namespace {

absl::StatusOr<const TfLiteTensor*> GetValidatedTensor(
    const TfLiteContext* context, const TfLiteIntArray* indices, int index,
    absl::string_view name, bool allow_constant) {
  if (context == nullptr || context->tensors == nullptr || indices == nullptr ||
      index < 0 || index >= indices->size) {
    return absl::InvalidArgumentError(
        absl::StrCat("L2Clip is missing ", name, "."));
  }
  const int tensor_index = indices->data[index];
  if (tensor_index < 0 ||
      static_cast<size_t>(tensor_index) >= context->tensors_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("L2Clip has out-of-range ", name, " index."));
  }
  const TfLiteTensor* tensor = &context->tensors[tensor_index];
  if (tensor->dims == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("L2Clip requires a static ", name, " shape."));
  }
  if (tensor->type != kTfLiteFloat32 && tensor->type != kTfLiteFloat16) {
    return absl::UnimplementedError(absl::StrCat(
        "L2Clip supports only float32/float16 tensors for ", name, "."));
  }
  if (tflite::IsConstantTensor(tensor)) {
    if (!allow_constant) {
      return absl::InvalidArgumentError(
          absl::StrCat("L2Clip ", name, " tensor cannot be constant."));
    }
    if (tensor->sparsity != nullptr) {
      return absl::UnimplementedError(
          absl::StrCat("L2Clip does not support sparse constant ", name, "."));
    }
    if (tensor->data.raw_const == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("L2Clip constant ", name, " has null data buffer."));
    }
    const size_t elem_size =
        tensor->type == kTfLiteFloat32 ? sizeof(float) : sizeof(uint16_t);
    size_t expected_bytes = elem_size;
    for (int d = 0; d < tensor->dims->size; ++d) {
      const int dim = tensor->dims->data[d];
      if (dim <= 0 ||
          expected_bytes >
              std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
        return absl::InvalidArgumentError(
            absl::StrCat("L2Clip constant ", name, " has invalid shape."));
      }
      expected_bytes *= static_cast<size_t>(dim);
    }
    if (tensor->bytes != expected_bytes) {
      return absl::InvalidArgumentError(
          absl::StrCat("L2Clip constant ", name, " byte size ", tensor->bytes,
                       " does not match expected ", expected_bytes, "."));
    }
  }
  return tensor;
}

std::string DimsToString(const TfLiteIntArray& dims) {
  std::string s = "[";
  for (int i = 0; i < dims.size; ++i) {
    absl::StrAppend(&s, i > 0 ? ", " : "", dims.data[i]);
  }
  return s + "]";
}

}  // namespace

absl::Status CheckL2ClipSupported(const TfLiteContext* context,
                                  const TfLiteNode* tflite_node) {
  if (context == nullptr || context->tensors == nullptr ||
      tflite_node == nullptr || tflite_node->inputs == nullptr ||
      tflite_node->outputs == nullptr) {
    return absl::InvalidArgumentError(
        "L2Clip received null context or node tensors.");
  }
  if (tflite_node->inputs->size < 1 || tflite_node->inputs->size > 3) {
    return absl::InvalidArgumentError(absl::StrCat(
        "L2Clip expects 1 to 3 inputs, got ", tflite_node->inputs->size));
  }
  if (tflite_node->outputs->size != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "L2Clip expects 1 output, got ", tflite_node->outputs->size));
  }
  ABSL_ASSIGN_OR_RETURN(const L2ClipAttributes attr,
                        ParseL2ClipAttributes(*tflite_node));
  if (!std::isfinite(attr.threshold) || attr.threshold <= 0.0f) {
    return absl::InvalidArgumentError(absl::StrCat(
        "L2Clip requires finite threshold > 0, got ", attr.threshold));
  }

  ABSL_ASSIGN_OR_RETURN(
      const TfLiteTensor* x_tensor,
      GetValidatedTensor(context, tflite_node->inputs, 0, "input",
                         /*allow_constant=*/true));
  ABSL_ASSIGN_OR_RETURN(
      const TfLiteTensor* out_tensor,
      GetValidatedTensor(context, tflite_node->outputs, 0, "output",
                         /*allow_constant=*/false));
  const TfLiteIntArray* x_dims = x_tensor->dims;
  const TfLiteIntArray* out_dims = out_tensor->dims;
  if (x_dims->size != 4 || x_dims->data[0] != 1 || x_dims->data[1] <= 0 ||
      x_dims->data[2] <= 0 || x_dims->data[3] <= 0) {
    return absl::UnimplementedError(absl::StrCat(
        "L2Clip expects 4D input [1, T, H, D] with positive dims, got ",
        DimsToString(*x_dims)));
  }
  if (out_dims->size != 4 || out_dims->data[0] != x_dims->data[0] ||
      out_dims->data[1] != x_dims->data[1] ||
      out_dims->data[2] != x_dims->data[2] ||
      out_dims->data[3] != x_dims->data[3]) {
    return absl::InvalidArgumentError(
        absl::StrCat("L2Clip output shape ", DimsToString(*out_dims),
                     " must match input shape ", DimsToString(*x_dims)));
  }

  const int seq_len = x_dims->data[1];
  const int num_heads = x_dims->data[2];
  const int head_dim = x_dims->data[3];
  bool has_scale = false;
  bool has_tau = false;
  for (int i = 1; i < tflite_node->inputs->size; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        const TfLiteTensor* extra_tensor,
        GetValidatedTensor(context, tflite_node->inputs, i, "extra_input",
                           /*allow_constant=*/true));
    const TfLiteIntArray* extra_dims = extra_tensor->dims;
    const bool is_scale_4d =
        extra_dims->size == 4 && extra_dims->data[0] == 1 &&
        extra_dims->data[1] == 1 && extra_dims->data[2] == num_heads &&
        extra_dims->data[3] == head_dim;
    const bool is_scale_3d =
        extra_dims->size == 3 && extra_dims->data[0] == 1 &&
        extra_dims->data[1] == num_heads && extra_dims->data[2] == head_dim;
    const bool is_tau_4d = extra_dims->size == 4 && extra_dims->data[0] == 1 &&
                           extra_dims->data[1] == seq_len &&
                           extra_dims->data[2] == 1 && extra_dims->data[3] == 1;
    const bool is_scale = is_scale_4d || is_scale_3d;
    const bool is_ambiguous_unit =
        is_scale &&
        (is_tau_4d || (is_scale_3d && seq_len == 1 && num_heads == 1 &&
                       head_dim == 1));
    if (is_ambiguous_unit) {
      return absl::UnimplementedError(absl::StrCat(
          "L2Clip extra input shape ", DimsToString(*extra_dims),
          " is ambiguous between scale and tau for [1, 1, 1, 1] input."));
    }
    if (is_scale) {
      if (has_scale) {
        return absl::InvalidArgumentError(
            "L2Clip received duplicate scale input.");
      }
      has_scale = true;
    } else if (is_tau_4d) {
      if (has_tau) {
        return absl::InvalidArgumentError(
            "L2Clip received duplicate tau input.");
      }
      has_tau = true;
    } else {
      return absl::UnimplementedError(
          absl::StrCat("L2Clip extra input ", i, " has unsupported shape ",
                       DimsToString(*extra_dims), " for input [1, ", seq_len,
                       ", ", num_heads, ", ", head_dim, "]"));
    }
  }
  return absl::OkStatus();
}

absl::Status L2ClipOperationParser::IsSupported(const TfLiteContext* context,
                                                const TfLiteNode* tflite_node,
                                                const TfLiteRegistration*) {
  ABSL_RETURN_IF_ERROR(CheckL2ClipSupported(context, tflite_node));
  for (int i = 0; i < tflite_node->inputs->size; ++i) {
    const TfLiteTensor* input = &context->tensors[tflite_node->inputs->data[i]];
    // `CheckL2ClipSupported` already validates constant buffers, sparsity,
    // float32/float16 dtypes, and byte counts. Skip `PreCheckRuntimeOrConstant`
    // for constants because `PreCheckReadValue` rejects non-shared FP16
    // constants even though `Parse` supports them via `AddConstInput`.
    if (!tflite::IsConstantTensor(input)) {
      ABSL_RETURN_IF_ERROR(
          PreCheckRuntimeOrConstantInput(context, tflite_node, i));
    }
  }
  ABSL_RETURN_IF_ERROR(PreCheckOutputs(context, tflite_node));
  return absl::OkStatus();
}

void L2ClipOperationParser::Parse(const TfLiteNode* tflite_node,
                                  const TfLiteRegistration*,
                                  ::ml_drift::GraphFloat32* graph,
                                  ObjectReader* reader) {
  auto* node = graph->NewNode();
  node->operation.type = kL2ClipType;
  for (int i = 0; i < tflite_node->inputs->size; ++i) {
    if (reader->IsConstantTensor(i)) {
      const ::ml_drift::Value* input = reader->AddConstInput(i, /*layout=*/{});
      graph->AddConsumer(node->id, input->id);
    } else {
      reader->AddInput(node, i);
    }
  }
  reader->AddOutputs(node);
  absl::StatusOr<L2ClipAttributes> attr = ParseL2ClipAttributes(*tflite_node);
  node->operation.attributes = attr.ok() ? *attr : L2ClipAttributes{};
}

}  // namespace litert::ml_drift
