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

#include "ml_drift_delegate/tflite/support/support_pad.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/support/support_aux.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"
#include "tflite/kernels/kernel_util.h"
#include "tflite/util.h"

namespace litert::ml_drift::ir {
namespace {

constexpr int kMaxDims = 4;

bool IsScalarDims(const TfLiteIntArray* dims) {
  if (dims == nullptr) {
    return false;
  }
  for (int i = 0; i < dims->size; ++i) {
    if (dims->data[i] != 1) {
      return false;
    }
  }
  return true;
}

bool HasValidAffineQuantization(const TfLiteTensor& tensor,
                                bool allow_per_channel) {
  if (tensor.quantization.type != kTfLiteAffineQuantization) {
    return false;
  }
  const auto* quant_params =
      static_cast<const TfLiteAffineQuantization*>(tensor.quantization.params);
  if (quant_params == nullptr || quant_params->scale == nullptr ||
      quant_params->scale->size <= 0 || quant_params->zero_point == nullptr ||
      quant_params->zero_point->size <= 0) {
    return false;
  }
  if (quant_params->scale->size == 1) {
    return quant_params->zero_point->size == 1;
  }
  if (!allow_per_channel || tensor.dims == nullptr ||
      quant_params->quantized_dimension < 0 ||
      quant_params->quantized_dimension >= tensor.dims->size) {
    return false;
  }
  return quant_params->scale->size ==
             tensor.dims->data[quant_params->quantized_dimension] &&
         (quant_params->zero_point->size == 1 ||
          quant_params->zero_point->size == quant_params->scale->size);
}

bool HasExpectedConstBytes(const TfLiteTensor& tensor) {
  if (tensor.data.raw_const == nullptr || tensor.dims == nullptr) {
    return false;
  }
  size_t elem_size = 0;
  if (::tflite::GetSizeOfType(/*context=*/nullptr, tensor.type, &elem_size) !=
          kTfLiteOk ||
      elem_size == 0) {
    return false;
  }
  size_t expected_bytes = elem_size;
  for (int i = 0; i < tensor.dims->size; ++i) {
    const int dim = tensor.dims->data[i];
    if (dim <= 0) {
      return false;
    }
    if (expected_bytes >
        std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
      return false;
    }
    expected_bytes *= static_cast<size_t>(dim);
  }
  return tensor.bytes == expected_bytes;
}

}  // namespace

bool IsPadSupported(const TfLiteContext* absl_nonnull context,
                    const TfLiteNode* absl_nonnull node,
                    const TfLiteRegistration* absl_nonnull registration,
                    std::string* absl_nonnull error) {
  // Check version.
  if (registration->version > 5) {
    *error = absl::StrCat("Unsupported version: ", registration->version);
    return false;
  }

  // Check number of inputs.
  // input 0: input tensor
  // input 1: paddings tensor
  // input 2: constant_values tensor (optional, for PADV2)
  const TfLiteIntArray* inputs = node->inputs;
  if (inputs->size < 2 || inputs->size > 3) {
    *error = absl::StrCat("Invalid number of inputs: ", inputs->size,
                          ", should be 2 or 3");
    return false;
  }
  if ((registration->builtin_code == kTfLiteBuiltinPad ||
       registration->builtin_code == kTfLiteBuiltinMirrorPad) &&
      inputs->size != 2) {
    *error = absl::StrCat("Invalid number of inputs: ", inputs->size,
                          ", should be 2");
    return false;
  }

  // Check number of outputs.
  const TfLiteIntArray* outputs = node->outputs;
  if (!CheckInputOutputCounts(*node, /*expected_inputs=*/inputs->size,
                              /*expected_outputs=*/1, *error)) {
    return false;
  }

  if (registration->builtin_code == kTfLiteBuiltinMirrorPad) {
    const auto* params =
        static_cast<TfLiteMirrorPaddingParams*>(node->builtin_data);
    if (!params) {
      *error = "Incompatible node->builtin_data for MirrorPad";
      return false;
    }
    if (params->mode != kTfLiteMirrorPaddingReflect) {
      *error = "Only Reflective padding is supported for Mirror Pad operation.";
      return false;
    }
  }

  // Validate tensor IDs.
  if (!ValidateTensorIds(*context, *inputs, "inputs", *error)) return false;
  if (!ValidateTensorIds(*context, *outputs, "outputs", *error)) return false;

  const int input_id = inputs->data[0];
  const int paddings_id = inputs->data[1];
  const int output_id = outputs->data[0];

  // Check dtype.
  const absl::flat_hash_set<TfLiteType> supported_dtypes = {
      // clang-format off
      // go/keep-sorted start numeric=yes
      kTfLiteBFloat16,
      kTfLiteBool,
      kTfLiteFloat16,
      kTfLiteFloat32,
      kTfLiteInt8,
      kTfLiteInt16,
      kTfLiteInt32,
      kTfLiteUInt8,
      kTfLiteUInt16,
      kTfLiteUInt32,
      // go/keep-sorted end
      // clang-format on
  };
  const TfLiteTensor& input_tensor = context->tensors[input_id];
  if (!CheckTensorDtype(input_tensor, supported_dtypes, "inputs[0]", *error)) {
    return false;
  }
  const TfLiteTensor& output_tensor = context->tensors[output_id];
  if (!CheckTensorDtype(output_tensor, supported_dtypes, "outputs[0]",
                        *error)) {
    return false;
  }
  const bool is_const_input = ::tflite::IsConstantTensor(&input_tensor);
  if (input_tensor.type != output_tensor.type &&
      !(is_const_input && input_tensor.type == kTfLiteFloat16 &&
        output_tensor.type == kTfLiteFloat32)) {
    *error = "Input and output types must match for Pad.";
    return false;
  }
  const TfLiteTensor& paddings_tensor = context->tensors[paddings_id];
  if (!CheckTensorDtype(paddings_tensor, {kTfLiteInt32}, "inputs[1]", *error)) {
    return false;
  }

  // Validate tensor ranks/dims before accessing `.dims` or populating tensors.
  if (!CheckTensorDims(input_tensor, /*min_dims=*/1, /*max_dims=*/kMaxDims,
                       "inputs[0]", *error)) {
    return false;
  }
  const int rank = input_tensor.dims->size;
  if (output_tensor.dims == nullptr || output_tensor.dims->size != rank) {
    *error = "Pad output dimensions must match input rank.";
    return false;
  }
  if (!CheckTensorDims(paddings_tensor, /*min_dims=*/2, /*max_dims=*/2,
                       "inputs[1]", *error)) {
    return false;
  }
  if (paddings_tensor.dims->data[1] != 2) {
    *error = "Paddings tensor second dimension must be 2";
    return false;
  }
  if (paddings_tensor.dims->data[0] != rank) {
    *error = "Paddings tensor first dimension must be equal to input rank.";
    return false;
  }

  if (is_const_input) {
    const bool valid_quantized =
        (input_tensor.type == kTfLiteInt8 ||
         input_tensor.type == kTfLiteUInt8) &&
        HasValidAffineQuantization(input_tensor, /*allow_per_channel=*/true);
    const absl::flat_hash_set<TfLiteType> supported_const_dtypes = {
        kTfLiteBool,
        kTfLiteFloat16,
        kTfLiteFloat32,
        kTfLiteInt32,
    };
    if (!supported_const_dtypes.contains(input_tensor.type) &&
        !valid_quantized) {
      *error = absl::StrCat("Unsupported constant dtype for inputs[0]: ",
                            TfLiteTypeGetName(input_tensor.type));
      return false;
    }
    if (!HasExpectedConstBytes(input_tensor)) {
      *error =
          "Constant inputs[0] data is missing or has unexpected byte size.";
      return false;
    }
  }

  // Check const inputs.
  if (!CheckIsConstant(paddings_tensor, "inputs[1]", *error)) {
    return false;
  }
  const absl::Status paddings_status =
      CheckPopulateTensor<::ml_drift::HW, ::ml_drift::DataType::kInt32>(
          &paddings_tensor);
  if (!paddings_status.ok()) {
    *error = paddings_status.message();
    return false;
  }
  if (inputs->size == 3) {
    const TfLiteTensor& const_val_tensor = context->tensors[inputs->data[2]];
    if (!CheckIsConstant(const_val_tensor, "inputs[2]", *error)) {
      return false;
    }
    if (!CheckTensorDtype(const_val_tensor, {input_tensor.type}, "inputs[2]",
                          *error)) {
      return false;
    }
    if (!IsScalarDims(const_val_tensor.dims)) {
      *error = "constant_values tensor must be scalar.";
      return false;
    }
    const bool valid_quantized_const_val =
        (const_val_tensor.type == kTfLiteInt8 ||
         const_val_tensor.type == kTfLiteUInt8) &&
        HasValidAffineQuantization(const_val_tensor,
                                   /*allow_per_channel=*/false);
    if (const_val_tensor.type != kTfLiteFloat32 &&
        const_val_tensor.type != kTfLiteFloat16 && !valid_quantized_const_val) {
      *error = absl::StrCat("Unsupported constant_values dtype for inputs[2]: ",
                            TfLiteTypeGetName(const_val_tensor.type));
      return false;
    }
    if (!HasExpectedConstBytes(const_val_tensor)) {
      *error =
          "constant_values tensor data is missing or has unexpected byte size.";
      return false;
    }
    const absl::Status const_val_status =
        CheckPopulateTensor<::ml_drift::Scalar, ::ml_drift::DataType::kFloat32>(
            &const_val_tensor);
    if (!const_val_status.ok()) {
      *error = const_val_status.message();
      return false;
    }
  }

  // Validate paddings values.
  if (paddings_tensor.data.i32 == nullptr ||
      paddings_tensor.bytes !=
          static_cast<size_t>(rank) * 2 * sizeof(int32_t)) {
    *error = "Paddings tensor data is missing or has unexpected byte size.";
    return false;
  }
  const int32_t* paddings_data = paddings_tensor.data.i32;
  for (int i = 0; i < rank; ++i) {
    const int32_t pad_before = paddings_data[2 * i];
    const int32_t pad_after = paddings_data[2 * i + 1];
    if (pad_before < 0 || pad_after < 0) {
      *error = "Padding values must be non-negative.";
      return false;
    }
    const int32_t input_dim = input_tensor.dims->data[i];
    if (input_dim <= 0) {
      *error = "Input dimensions must be positive.";
      return false;
    }
    if (output_tensor.dims->data[i] !=
        static_cast<int64_t>(input_dim) + pad_before + pad_after) {
      *error =
          "Pad output dimensions must match input dimensions plus paddings.";
      return false;
    }
    if (registration->builtin_code == kTfLiteBuiltinMirrorPad &&
        (pad_before >= input_dim || pad_after >= input_dim)) {
      *error =
          "MirrorPad padding values must be strictly less than input "
          "dimensions.";
      return false;
    }
  }
  // ML Drift's padding kernel gates batch bounds checks on the source tensor
  // having Axis::kBatch (b > 1), so padding dim 0 from 1 to > 1 replicates
  // slice 0 instead of padding. Fall back to CPU for this case.
  if (input_tensor.dims->data[0] == 1 &&
      (paddings_data[0] > 0 || paddings_data[1] > 0)) {
    *error = "Padding dimension 0 from size 1 to > 1 is not supported.";
    return false;
  }

  return true;
}

}  // namespace litert::ml_drift::ir
