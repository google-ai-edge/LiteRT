// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/tflite/support/support_unpooling2d.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift_delegate/tflite/support/support_aux.h"
#include "tflite/c/common.h"
#include "tflite/core/c/builtin_op_data.h"

namespace litert::ml_drift::ir {

bool IsUnpooling2dSupported(const TfLiteContext* absl_nonnull context,
                            const TfLiteNode* absl_nonnull node,
                            const TfLiteRegistration* absl_nonnull registration,
                            std::string* absl_nonnull error) {
  // Check number of inputs.
  if (!CheckInputOutputCounts(*node, /*expected_inputs=*/2,
                              /*expected_outputs=*/1, *error)) {
    return false;
  }
  // Validate tensor IDs.
  const TfLiteIntArray* inputs = node->inputs;
  const TfLiteIntArray* outputs = node->outputs;

  if (!ValidateTensorIds(*context, *inputs, "inputs", *error)) return false;
  if (!ValidateTensorIds(*context, *outputs, "outputs", *error)) return false;

  const int input_id = inputs->data[0];
  const int indices_id = inputs->data[1];
  const int output_id = outputs->data[0];

  // Check dtype.
  const absl::flat_hash_set<TfLiteType> supported_dtypes = {
      // clang-format off
      // go/keep-sorted start numeric=yes
      kTfLiteBFloat16,
      kTfLiteFloat16,
      kTfLiteFloat32,
      // go/keep-sorted end
      // clang-format on
  };
  // TODO(b/595692650): Re-enable kTfLiteBFloat16 indices once ML Drift's
  // kBfloat16 -> kInt32 read conversion is fixed on OpenCL and Metal.
  const absl::flat_hash_set<TfLiteType> supported_indices_dtypes = {
      // clang-format off
      // go/keep-sorted start numeric=yes
      kTfLiteFloat16,
      kTfLiteFloat32,
      kTfLiteInt32,
      // go/keep-sorted end
      // clang-format on
  };
  const TfLiteTensor& input = context->tensors[input_id];
  if (!CheckTensorDtype(input, supported_dtypes, "input", *error)) {
    return false;
  }
  const TfLiteTensor& indices = context->tensors[indices_id];
  if (!CheckTensorDtype(indices, supported_indices_dtypes, "indices", *error)) {
    return false;
  }
  const TfLiteTensor& output = context->tensors[output_id];
  if (!CheckTensorDtype(output, supported_dtypes, "output", *error)) {
    return false;
  }
  if (input.type != output.type) {
    *error = absl::StrCat("Input and output dtypes must match: ", input.type,
                          " != ", output.type);
    return false;
  }

  // Check const inputs.
  if (!CheckNotConstant(input, "input", *error)) {
    return false;
  }
  if (!CheckNotConstant(indices, "indices", *error)) {
    return false;
  }

  // Check shapes.
  if (!CheckTensorDims(input, /*min_dims=*/3, /*max_dims=*/4, "input",
                       *error)) {
    return false;
  }
  if (!CheckTensorDims(indices, /*min_dims=*/3, /*max_dims=*/4, "indices",
                       *error)) {
    return false;
  }
  if (!CheckTensorDims(output, /*min_dims=*/3, /*max_dims=*/4, "output",
                       *error)) {
    return false;
  }
  if (!TfLiteIntArrayEqual(input.dims, indices.dims)) {
    *error = "Input and indices dimensions must match.";
    return false;
  }
  if (output.dims->size != input.dims->size) {
    *error = absl::StrCat("Output and input dimensions must match: ",
                          output.dims->size, " != ", input.dims->size);
    return false;
  }
  const int rank = input.dims->size;
  for (int i = 0; i < rank; ++i) {
    if (input.dims->data[i] <= 0 || output.dims->data[i] <= 0) {
      *error = absl::StrCat(
          "Input and output dimensions must be positive at "
          "axis ",
          i, ".");
      return false;
    }
  }
  if (input.dims->data[0] != output.dims->data[0] ||
      input.dims->data[rank - 1] != output.dims->data[rank - 1]) {
    *error = "Output batch and channel dimensions must match input.";
    return false;
  }

  // Parse params. Legacy MediaPipe models (e.g. hair_segmentation.tflite) store
  // 32-byte TfLitePoolParams before width_offset/height_offset were added to
  // TfLitePaddingValues; only the fields preceding `computed` are serialized.
  if (node->custom_initial_data == nullptr ||
      node->custom_initial_data_size <
          static_cast<int>(offsetof(TfLitePoolParams, computed))) {
    *error = "Unpooling2d is missing or has truncated params.";
    return false;
  }
  // Validate enum fields from raw bytes before reading them as enum types so
  // malformed custom_initial_data cannot trigger out-of-range enum UB.
  static_assert(sizeof(TfLitePadding) == sizeof(int));
  static_assert(sizeof(TfLiteFusedActivation) == sizeof(int));
  const auto* raw_data = static_cast<const char*>(node->custom_initial_data);
  int raw_padding = 0;
  std::memcpy(&raw_padding, raw_data + offsetof(TfLitePoolParams, padding),
              sizeof(raw_padding));
  // TODO(b/595692650): Re-enable kTfLitePaddingSame once ML Drift's
  // max_unpooling kernel binds attr.padding.prepended instead of appended.
  if (raw_padding != kTfLitePaddingValid) {
    *error = absl::StrCat("Unsupported padding type: ", raw_padding);
    return false;
  }
  int raw_activation = 0;
  std::memcpy(&raw_activation,
              raw_data + offsetof(TfLitePoolParams, activation),
              sizeof(raw_activation));
  switch (raw_activation) {
    case kTfLiteActNone:
    case kTfLiteActRelu:
    case kTfLiteActReluN1To1:
    case kTfLiteActRelu6:
    case kTfLiteActTanh:
    case kTfLiteActSignBit:
    case kTfLiteActSigmoid:
      break;
    default:
      *error = absl::StrCat("Unsupported fused activation: ", raw_activation);
      return false;
  }

  TfLitePoolParams params{};
  std::memcpy(&params, node->custom_initial_data,
              std::min(static_cast<size_t>(node->custom_initial_data_size),
                       sizeof(TfLitePoolParams)));
  if (params.filter_height <= 0 || params.filter_width <= 0) {
    *error = absl::StrCat("Unsupported filter size: ", params.filter_height,
                          "x", params.filter_width);
    return false;
  }
  if (params.filter_height != params.stride_height ||
      params.filter_width != params.stride_width) {
    *error = absl::StrCat("Filter size (", params.filter_height, "x",
                          params.filter_width, ") must match stride size (",
                          params.stride_height, "x", params.stride_width, ").");
    return false;
  }
  const int64_t in_w = input.dims->data[rank - 2];
  const int64_t out_w = output.dims->data[rank - 2];
  if (out_w != in_w * params.stride_width) {
    *error = absl::StrCat("Unsupported output width: ", out_w, ", expected ",
                          in_w * params.stride_width);
    return false;
  }
  if (rank == 4) {
    const int64_t in_h = input.dims->data[1];
    const int64_t out_h = output.dims->data[1];
    if (out_h != in_h * params.stride_height) {
      *error = absl::StrCat("Unsupported output height: ", out_h, ", expected ",
                            in_h * params.stride_height);
      return false;
    }
  }
  return true;
}

}  // namespace litert::ml_drift::ir
