/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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
#include <stdint.h>

#include <limits>
#include <vector>

#include "tflite/core/c/builtin_op_data.h"
#include "tflite/core/c/common.h"
#include "tflite/kernels/internal/optimized/optimized_ops.h"
#include "tflite/kernels/internal/reference/reference_ops.h"
#include "tflite/kernels/internal/tensor.h"
#include "tflite/kernels/internal/tensor_ctypes.h"
#include "tflite/kernels/internal/types.h"
#include "tflite/kernels/kernel_util.h"

namespace tflite {
namespace ops {
namespace builtin {
namespace split_v {

struct OpContext {
  OpContext(TfLiteContext* context, TfLiteNode* node) {
    params = reinterpret_cast<TfLiteSplitVParams*>(node->builtin_data);
    input = GetInput(context, node, 0);
    size_splits = GetInput(context, node, 1);
    axis = GetInput(context, node, 2);
  }
  TfLiteSplitVParams* params;
  const TfLiteTensor* input;
  const TfLiteTensor* size_splits;
  const TfLiteTensor* axis;
};

TfLiteStatus UseDynamicOutputTensors(TfLiteContext* context, TfLiteNode* node) {
  for (int i = 0; i < NumOutputs(node); ++i) {
    TfLiteTensor* tensor;
    TF_LITE_ENSURE_OK(context, GetOutputSafe(context, node, i, &tensor));
    SetTensorToDynamic(tensor);
  }
  return kTfLiteOk;
}

template <typename T>
void GetSizeSplitsVector(const TfLiteTensor* size_splits,
                         std::vector<int64_t>* size_splits_vector) {
  const auto num_elements = NumElements(size_splits);
  for (int i = 0; i < num_elements; ++i) {
    size_splits_vector->push_back(GetTensorData<T>(size_splits)[i]);
  }
}

TfLiteStatus ResizeOutputTensors(TfLiteContext* context, TfLiteNode* node,
                                 const TfLiteTensor* input,
                                 const TfLiteTensor* size_splits,
                                 const TfLiteTensor* axis) {
  TF_LITE_ENSURE(context, input != nullptr && input->dims != nullptr);
  TF_LITE_ENSURE(context,
                 size_splits != nullptr && size_splits->dims != nullptr);
  TF_LITE_ENSURE(context, axis != nullptr && axis->dims != nullptr);
  TF_LITE_ENSURE_EQ(context, NumElements(axis), 1);
  const int* axis_data = GetTensorData<int>(axis);
  TF_LITE_ENSURE(context, axis_data != nullptr);
  int axis_value = axis_data[0];
  if (axis_value < 0) {
    axis_value += NumDimensions(input);
  }

  TF_LITE_ENSURE_EQ(context, NumDimensions(size_splits), 1);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), NumElements(size_splits));
  std::vector<int64_t> size_splits_vector;
  if (size_splits->type == kTfLiteInt32) {
    TF_LITE_ENSURE(context, GetTensorData<int32_t>(size_splits) != nullptr ||
                                NumElements(size_splits) == 0);
    GetSizeSplitsVector<int32_t>(size_splits, &size_splits_vector);
  } else if (size_splits->type == kTfLiteInt64) {
    TF_LITE_ENSURE(context, GetTensorData<int64_t>(size_splits) != nullptr ||
                                NumElements(size_splits) == 0);
    GetSizeSplitsVector<int64_t>(size_splits, &size_splits_vector);
  } else {
    TF_LITE_KERNEL_LOG(context, "size_splits only support type int32|int64.");
    return kTfLiteError;
  }

  int minus_one_index = -1;
  int64_t size_splits_sum = 0;

  for (int i = 0; i < size_splits_vector.size(); ++i) {
    if (size_splits_vector.at(i) == -1) {
      if (minus_one_index == -1) {
        minus_one_index = i;
      } else {
        TF_LITE_KERNEL_LOG(context,
                           "The size_splits contains more than one -1.");
        return kTfLiteError;
      }
    } else {
      TF_LITE_ENSURE_MSG(context, size_splits_vector.at(i) >= 0,
                         "The size_splits must be non-negative.");
      TF_LITE_ENSURE_MSG(
          context,
          size_splits_vector.at(i) <=
              std::numeric_limits<int64_t>::max() - size_splits_sum,
          "The sum of size_splits overflowed.");
      size_splits_sum += size_splits_vector.at(i);
    }
  }

  TF_LITE_ENSURE(context, axis_value >= 0);
  TF_LITE_ENSURE(context, axis_value < NumDimensions(input));
  TF_LITE_ENSURE(context, axis_value <= INT16_MAX);
  const int input_size = SizeOfDimension(input, axis_value);

  if (minus_one_index != -1) {
    if (size_splits_sum > input_size) {
      TF_LITE_KERNEL_LOG(
          context,
          "The sum of size_splits must be less than the dimension of value.");
      return kTfLiteError;
    } else {
      size_splits_vector[minus_one_index] = input_size - size_splits_sum;
    }
  } else if (size_splits_sum != input_size) {
    TF_LITE_KERNEL_LOG(
        context,
        "The size_splits must sum to the dimension of value along axis.");
    return kTfLiteError;
  }

  for (int i = 0; i < NumOutputs(node); ++i) {
    TfLiteTensor* output;
    TF_LITE_ENSURE_OK(context, GetOutputSafe(context, node, i, &output));
    TfLiteIntArray* output_dims = TfLiteIntArrayCopy(input->dims);
    TF_LITE_ENSURE(context, output_dims != nullptr);
    output_dims->data[axis_value] = static_cast<int>(size_splits_vector.at(i));
    TF_LITE_ENSURE_STATUS(context->ResizeTensor(context, output, output_dims));
  }

  return kTfLiteOk;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 3);

  OpContext op_context(context, node);

  TF_LITE_ENSURE(context, op_context.input != nullptr &&
                              op_context.input->dims != nullptr);
  TF_LITE_ENSURE(context, op_context.size_splits != nullptr &&
                              op_context.size_splits->dims != nullptr);
  TF_LITE_ENSURE(context, op_context.axis != nullptr &&
                              op_context.axis->dims != nullptr);
  TF_LITE_ENSURE(context, op_context.params != nullptr);
  TF_LITE_ENSURE(context, op_context.params->num_splits > 0);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), op_context.params->num_splits);
  TF_LITE_ENSURE_TYPES_EQ(context, op_context.axis->type, kTfLiteInt32);
  TF_LITE_ENSURE_EQ(context, NumElements(op_context.axis), 1);
  auto input_type = op_context.input->type;
  bool is_supported_type =
      input_type == kTfLiteFloat32 || input_type == kTfLiteUInt8 ||
      input_type == kTfLiteInt16 || input_type == kTfLiteInt32 ||
      input_type == kTfLiteInt64 || input_type == kTfLiteInt8;
#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
  is_supported_type = is_supported_type || input_type == kTfLiteFloat8E4M3FN ||
                      input_type == kTfLiteFloat8E5M2;
#endif
  TF_LITE_ENSURE(context, is_supported_type);
  for (int i = 0; i < NumOutputs(node); ++i) {
    TfLiteTensor* tensor;
    TF_LITE_ENSURE_OK(context, GetOutputSafe(context, node, i, &tensor));
    tensor->type = input_type;
  }

  auto size_splits = op_context.size_splits;
  TF_LITE_ENSURE_EQ(context, NumDimensions(size_splits), 1);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), NumElements(size_splits));

  // If we know the contents of the 'size_splits' tensor and the 'axis' tensor,
  // resize all outputs. Otherwise, wait until Eval().
  if (IsConstantOrPersistentTensor(op_context.size_splits) &&
      IsConstantOrPersistentTensor(op_context.axis)) {
    return ResizeOutputTensors(context, node, op_context.input,
                               op_context.size_splits, op_context.axis);
  } else {
    return UseDynamicOutputTensors(context, node);
  }
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  OpContext op_context(context, node);

  // When the 'size_splits' and the 'axis' tensor is non-const we can't resize
  // output tensors in Prepare(), and we have to do it now.
  TF_LITE_ENSURE(context, op_context.input != nullptr &&
                              op_context.input->dims != nullptr);
  TF_LITE_ENSURE(context, op_context.size_splits != nullptr &&
                              op_context.size_splits->dims != nullptr);
  TF_LITE_ENSURE(context, op_context.axis != nullptr &&
                              op_context.axis->dims != nullptr);
  if (!IsConstantOrPersistentTensor(op_context.axis) ||
      !IsConstantOrPersistentTensor(op_context.size_splits)) {
    TF_LITE_ENSURE_OK(
        context, ResizeOutputTensors(context, node, op_context.input,
                                     op_context.size_splits, op_context.axis));
  }

  TF_LITE_ENSURE_EQ(context, NumElements(op_context.axis), 1);
  const int* axis_data = GetTensorData<int>(op_context.axis);
  TF_LITE_ENSURE(context, axis_data != nullptr);
  int axis_value = axis_data[0];
  if (axis_value < 0) {
    axis_value += NumDimensions(op_context.input);
  }
  TF_LITE_ENSURE(context, axis_value >= 0);
  TF_LITE_ENSURE(context, axis_value < NumDimensions(op_context.input));
  TF_LITE_ENSURE(context, axis_value <= INT16_MAX);

  // Use split function to build the outputs since they share the same logic.
#define TF_LITE_SPLIT_V(scalar)                                     \
  VectorOfTensors<scalar> all_outputs(*context, *node->outputs);    \
  tflite::SplitParams op_params;                                    \
  op_params.num_split = NumOutputs(node);                           \
  op_params.axis = static_cast<int16_t>(axis_value);                \
  reference_ops::Split(op_params, GetTensorShape(op_context.input), \
                       GetTensorData<scalar>(op_context.input),     \
                       all_outputs.shapes(), all_outputs.data());
  switch (TfLiteTypeGetSizeBits(op_context.input->type)) {
    case 8: {
      TF_LITE_SPLIT_V(uint8_t);
      break;
    }
    case 16: {
      TF_LITE_SPLIT_V(uint16_t);
      break;
    }
    case 32: {
      TF_LITE_SPLIT_V(uint32_t);
      break;
    }
    case 64: {
      TF_LITE_SPLIT_V(uint64_t);
      break;
    }
    default:
      TF_LITE_KERNEL_LOG(context, "Type %s currently not supported.",
                         TfLiteTypeGetName(op_context.input->type));
      return kTfLiteError;
  }
#undef TF_LITE_SPLIT_V

  return kTfLiteOk;
}

}  // namespace split_v

TfLiteRegistration* Register_SPLIT_V() {
  static TfLiteRegistration r = {nullptr, nullptr, split_v::Prepare,
                                 split_v::Eval};
  return &r;
}

}  // namespace builtin
}  // namespace ops
}  // namespace tflite
