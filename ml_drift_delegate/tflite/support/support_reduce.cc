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

#include "ml_drift_delegate/tflite/support/support_reduce.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/support/support_aux.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/kernels/kernel_util.h"

namespace litert::ml_drift::ir {
namespace {

std::optional<int> ComputeSafeNumElements(const TfLiteIntArray* dims,
                                          bool allow_zero_dim = false) {
  if (dims == nullptr) return std::nullopt;
  int64_t num_elements = 1;
  for (int i = 0; i < dims->size; ++i) {
    const int dim = dims->data[i];
    if (dim < 0 || (!allow_zero_dim && dim == 0)) {
      return std::nullopt;
    }
    if (dim == 0) {
      num_elements = 0;
      continue;
    }
    if (num_elements > std::numeric_limits<int>::max() / dim) {
      return std::nullopt;
    }
    num_elements *= dim;
  }
  return static_cast<int>(num_elements);
}

bool HasExpectedByteSize(size_t actual_bytes, size_t elements, size_t elem_size,
                         bool exact) {
  if (elements > std::numeric_limits<size_t>::max() / elem_size) {
    return false;
  }
  const size_t expected_bytes = elements * elem_size;
  if (exact) {
    return actual_bytes == expected_bytes;
  }
  return actual_bytes % elem_size == 0 && actual_bytes >= expected_bytes;
}

// Validates invariants required to materialize a constant `input` tensor for a
// REDUCE op (non-null dims/data, rank <= 4, non-sparse, overflow-safe element
// count, supported dtype/quantization, and exact byte size). Populates `error`
// and returns false if any check fails.
bool ValidateConstReduceInput(const TfLiteTensor& input,
                              const TfLiteTensor& output, int builtin_code,
                              std::string& error) {
  if (input.dims == nullptr) {
    error = "Missing dims on constant inputs[0].";
    return false;
  }
  if (input.sparsity != nullptr) {
    error = "Sparse constant inputs[0] is not supported.";
    return false;
  }
  if (input.dims->size > 4) {
    error = absl::StrCat("Constant inputs[0] with rank > 4 is not supported: ",
                         input.dims->size);
    return false;
  }
  if (input.data.raw_const == nullptr) {
    error = "Constant inputs[0] has null data.";
    return false;
  }
  const std::optional<int> num_elements = ComputeSafeNumElements(input.dims);
  if (!num_elements.has_value() || *num_elements <= 0) {
    error = "Constant inputs[0] has invalid shape or element count.";
    return false;
  }
  if (builtin_code == kTfLiteBuiltinMean && input.type == kTfLiteInt32) {
    error = "MEAN does not support int32 constant inputs[0].";
    return false;
  }
  const auto* quant_params =
      static_cast<const TfLiteAffineQuantization*>(input.quantization.params);
  const bool quantized =
      input.quantization.type == kTfLiteAffineQuantization &&
      quant_params != nullptr && quant_params->scale != nullptr &&
      quant_params->scale->size > 0 && quant_params->zero_point != nullptr &&
      quant_params->zero_point->size > 0 &&
      (quant_params->scale->size == 1 ||
       (quant_params->quantized_dimension >= 0 &&
        quant_params->quantized_dimension < input.dims->size &&
        quant_params->scale->size ==
            input.dims->data[quant_params->quantized_dimension]));
  const bool supported_const_dtype =
      input.type == kTfLiteFloat32 || input.type == kTfLiteFloat16 ||
      input.type == kTfLiteInt32 || input.type == kTfLiteBool ||
      (quantized && input.type == kTfLiteInt8);
  if (!supported_const_dtype) {
    error = absl::StrCat("Unsupported constant inputs[0] dtype: ",
                         TfLiteTypeGetName(input.type));
    return false;
  }
  if (input.type == kTfLiteInt8) {
    const auto* out_quant_params = static_cast<const TfLiteAffineQuantization*>(
        output.quantization.params);
    const bool valid_quant_output =
        output.quantization.type == kTfLiteAffineQuantization &&
        out_quant_params != nullptr && out_quant_params->scale != nullptr &&
        out_quant_params->scale->size == 1 &&
        out_quant_params->zero_point != nullptr &&
        out_quant_params->zero_point->size > 0;
    if (!valid_quant_output) {
      error =
          "Quantized int8 constant inputs[0] requires per-tensor "
          "affine-quantized outputs[0].";
      return false;
    }
  }
  const size_t elements = static_cast<size_t>(*num_elements);
  bool valid_bytes = false;
  switch (input.type) {
    case kTfLiteFloat32:
      valid_bytes =
          HasExpectedByteSize(input.bytes, elements, sizeof(float), true);
      break;
    case kTfLiteFloat16:
      valid_bytes =
          HasExpectedByteSize(input.bytes, elements, sizeof(uint16_t), true);
      break;
    case kTfLiteInt32:
      valid_bytes =
          HasExpectedByteSize(input.bytes, elements, sizeof(int32_t), true);
      break;
    case kTfLiteBool:
    case kTfLiteInt8:
      valid_bytes = input.bytes == elements;
      break;
    default:
      break;
  }
  if (!valid_bytes) {
    error =
        absl::StrCat("Constant inputs[0] has invalid byte size: ", input.bytes);
    return false;
  }
  return true;
}

}  // namespace

bool IsReduceSupported(const TfLiteContext* absl_nonnull context,
                       const TfLiteNode* absl_nonnull node,
                       const TfLiteRegistration* absl_nonnull registration,
                       std::string* absl_nonnull error) {
  // Check number of inputs and outputs.
  if (!CheckInputOutputCounts(*node, /*expected_inputs=*/2,
                              /*expected_outputs=*/1, *error)) {
    return false;
  }

  const TfLiteIntArray* inputs = node->inputs;
  const TfLiteIntArray* outputs = node->outputs;

  // Validate tensor IDs.
  if (!ValidateTensorIds(*context, *inputs, "inputs", *error)) return false;
  if (!ValidateTensorIds(*context, *outputs, "outputs", *error)) return false;

  const int input_id = inputs->data[0];
  const int axes_id = inputs->data[1];
  const int output_id = outputs->data[0];

  // Check dtype.
  const absl::flat_hash_set<TfLiteType> supported_dtypes_b = {kTfLiteBool};
  const absl::flat_hash_set<TfLiteType> supported_dtypes_fi = {
      // clang-format off
      // go/keep-sorted start numeric=yes
      kTfLiteFloat16,
      kTfLiteFloat32,
      kTfLiteInt8,
      kTfLiteInt16,
      kTfLiteInt32
      // go/keep-sorted end
      // clang-format on
  };
  const bool is_bool_op =
      registration->builtin_code == kTfLiteBuiltinReduceAll ||
      registration->builtin_code == kTfLiteBuiltinReduceAny;
  const absl::flat_hash_set<TfLiteType> supported_dtypes =
      is_bool_op ? supported_dtypes_b : supported_dtypes_fi;

  const TfLiteTensor& input = context->tensors[input_id];
  if (!CheckTensorDtype(input, supported_dtypes, "inputs[0]", *error)) {
    return false;
  }
  const TfLiteTensor& output = context->tensors[output_id];
  if (!CheckTensorDtype(output, supported_dtypes, "outputs[0]", *error)) {
    return false;
  }
  const bool is_fp16_const_to_fp32 = ::tflite::IsConstantTensor(&input) &&
                                     input.type == kTfLiteFloat16 &&
                                     output.type == kTfLiteFloat32;
  if (input.type != output.type && !is_fp16_const_to_fp32) {
    *error = absl::StrCat("Input and output types must match, got ",
                          TfLiteTypeGetName(input.type), " and ",
                          TfLiteTypeGetName(output.type));
    return false;
  }
  const TfLiteTensor& axes = context->tensors[axes_id];
  if (!CheckTensorDtype(axes, {kTfLiteInt32}, "inputs[1]", *error)) {
    return false;
  }

  // Check const inputs.
  if (::tflite::IsConstantTensor(&input) &&
      !ValidateConstReduceInput(input, output, registration->builtin_code,
                                *error)) {
    return false;
  }
  if (!CheckIsConstant(axes, "inputs[1]", *error)) {
    return false;
  }

  // Check params.
  const auto* params =
      static_cast<const TfLiteReducerParams*>(node->builtin_data);
  if (!params) {
    *error = "Missing TfLiteReducerParams.";
    return false;
  }

  // Check axes values.
  const std::optional<int> num_axes =
      ComputeSafeNumElements(axes.dims, /*allow_zero_dim=*/true);
  if (!num_axes.has_value() ||
      !HasExpectedByteSize(axes.bytes, static_cast<size_t>(*num_axes),
                           sizeof(int32_t), /*exact=*/false) ||
      (*num_axes > 0 && axes.data.i32 == nullptr)) {
    *error = "Invalid axes constant tensor.";
    return false;
  }
  if (input.dims == nullptr) {
    *error = "Missing dims on inputs[0].";
    return false;
  }
  const int32_t* axes_data = axes.data.i32;
  const int num_dims = input.dims->size;
  for (int i = 0; i < *num_axes; ++i) {
    int axis = ResolveNegativeIndex(axes_data[i], num_dims);
    if (axis < 0 || axis >= num_dims) {
      *error =
          absl::StrCat("Invalid axis value: ", axes_data[i],
                       ", for input tensor with ", num_dims, " dimensions.");
      return false;
    }
  }

  return true;
}

}  // namespace litert::ml_drift::ir
