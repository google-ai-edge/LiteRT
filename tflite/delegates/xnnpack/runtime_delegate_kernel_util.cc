/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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
#include "tflite/delegates/xnnpack/runtime_delegate_kernel_util.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>  // NOLINT: We don't have `absl::Mutex`.
#include <optional>

#include "xnnpack.h"  // from @XNNPACK
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "pthreadpool.h"  // from @pthreadpool
#include "tflite/builtin_ops.h"
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/core/c/common.h"
#include "tflite/delegates/xnnpack/flexbuffers_util.h"
#include "tflite/kernels/kernel_util.h"

namespace tflite {
namespace xnnpack {

bool ComputeCheckedTensorByteSize(const size_t* dims, size_t rank,
                                  size_t elem_size, size_t* bytes_out) {
  size_t bytes = elem_size;
  for (size_t i = 0; i < rank; ++i) {
    if (!CheckedMultiplySize(bytes, dims[i], &bytes)) {
      return false;
    }
  }
  if (bytes > std::numeric_limits<size_t>::max() - XNN_EXTRA_BYTES) {
    return false;
  }
  if (bytes_out != nullptr) {
    *bytes_out = bytes;
  }
  return true;
}

bool GetCompositeOrCustomOpInfo(const TfLiteRegistration* registration,
                                const TfLiteNode* node, const char** name_out,
                                const uint8_t** attr_buffer_out,
                                size_t* attr_buffer_size_out) {
  if (registration == nullptr || node == nullptr || name_out == nullptr) {
    return false;
  }
  if (registration->builtin_code == kTfLiteBuiltinStablehloComposite &&
      node->builtin_data != nullptr) {
    const auto* composite_params =
        static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
    if (composite_params->name == nullptr) {
      return false;
    }
    *name_out = composite_params->name;
    if (attr_buffer_out != nullptr) {
      *attr_buffer_out = composite_params->attributes;
    }
    if (attr_buffer_size_out != nullptr) {
      *attr_buffer_size_out = composite_params->attributes_size;
    }
    return true;
  }
  if (registration->builtin_code == kTfLiteBuiltinCustom &&
      registration->custom_name != nullptr) {
    *name_out = registration->custom_name;
    if (attr_buffer_out != nullptr) {
      *attr_buffer_out =
          reinterpret_cast<const uint8_t*>(node->custom_initial_data);
    }
    if (attr_buffer_size_out != nullptr) {
      *attr_buffer_size_out = node->custom_initial_data_size;
    }
    return true;
  }
  return false;
}

std::optional<flexbuffers::Map> GetFlexbufferAttributeMap(const uint8_t* buffer,
                                                          size_t buffer_size) {
  if (buffer == nullptr || buffer_size == 0 ||
      !flexbuffers::VerifyBuffer(buffer, buffer_size)) {
    return std::nullopt;
  }
  const flexbuffers::Reference root = flexbuffers::GetRoot(buffer, buffer_size);
  if (!root.IsMap()) {
    return std::nullopt;
  }
  return root.AsMap();
}

bool ParseFiniteFloatAttr(const flexbuffers::Map& flexbuffer_map,
                          const char* key, float* value_out,
                          bool* specified_out, const float** float_ptr_out) {
  const flexbuffers::Reference ref = flexbuffer_map[key];
  if (ref.IsNull()) {
    if (specified_out != nullptr) {
      *specified_out = false;
    }
    if (float_ptr_out != nullptr) {
      *float_ptr_out = nullptr;
    }
    return true;
  }
  if (!ref.IsNumeric()) {
    return false;
  }
  const double value = ref.AsDouble();
  if (!std::isfinite(value) ||
      std::abs(value) >
          static_cast<double>(std::numeric_limits<float>::max())) {
    return false;
  }
  if (value_out != nullptr) {
    *value_out = static_cast<float>(value);
  }
  if (specified_out != nullptr) {
    *specified_out = true;
  }
  if (float_ptr_out != nullptr) {
    *float_ptr_out = ref.As<FloatPointer>().ptr;
  }
  return true;
}

bool GetSymmetricPerTensorInt8Scale(const TfLiteTensor& tensor,
                                    float* scale_out) {
  if (tensor.type != kTfLiteInt8 ||
      tensor.quantization.type != kTfLiteAffineQuantization ||
      tensor.quantization.params == nullptr) {
    return false;
  }
  const auto* quant_params =
      static_cast<const TfLiteAffineQuantization*>(tensor.quantization.params);
  if (quant_params->scale == nullptr || quant_params->scale->size != 1) {
    return false;
  }
  const float scale = quant_params->scale->data[0];
  if (!std::isfinite(scale) || scale <= 0.0f) {
    return false;
  }
  if (quant_params->zero_point != nullptr &&
      quant_params->zero_point->size > 0) {
    if (quant_params->zero_point->size != 1 ||
        quant_params->zero_point->data[0] != 0) {
      return false;
    }
  }
  if (scale_out != nullptr) {
    *scale_out = scale;
  }
  return true;
}

TfLiteStatus ValidateRuntimeParamTensor(TfLiteContext* context,
                                        const TfLiteTensor& param) {
  TF_LITE_ENSURE(context,
                 param.type == kTfLiteInt32 || param.type == kTfLiteInt64);
  TF_LITE_ENSURE_EQ(context, param.quantization.type, kTfLiteNoQuantization);
  TF_LITE_ENSURE(context, param.sparsity == nullptr && param.dims != nullptr);
  for (int i = 0; i < param.dims->size; ++i) {
    TF_LITE_ENSURE(context, param.dims->data[i] > 0);
  }
  TF_LITE_ENSURE(context, NumElements(&param) >= 1);
  return kTfLiteOk;
}

bool ReadIntParamElement(const TfLiteTensor& param, size_t index,
                         int64_t* value_out) {
  if (param.data.raw == nullptr || value_out == nullptr) {
    return false;
  }
  if (param.type == kTfLiteInt32 &&
      param.bytes >= (index + 1) * sizeof(int32_t)) {
    *value_out = reinterpret_cast<const int32_t*>(param.data.raw)[index];
    return true;
  }
  if (param.type == kTfLiteInt64 &&
      param.bytes >= (index + 1) * sizeof(int64_t)) {
    *value_out = reinterpret_cast<const int64_t*>(param.data.raw)[index];
    return true;
  }
  return false;
}

size_t ReadActiveSequenceLength(const TfLiteTensor& param, size_t max_seq_len) {
  const int64_t num_param_elements = NumElements(&param);
  if (num_param_elements > 0 && param.data.raw != nullptr) {
    const size_t index = (num_param_elements >= 2) ? 1 : 0;
    int64_t active_tokens = 0;
    if (ReadIntParamElement(param, index, &active_tokens) &&
        active_tokens > 0) {
      return std::min<size_t>(static_cast<size_t>(active_tokens), max_seq_len);
    }
  }
  return max_seq_len;
}

TfLiteStatus ResizeOutputTensorIfNeeded(TfLiteContext* context,
                                        TfLiteTensor* output,
                                        const size_t* expected_dims,
                                        size_t num_dims) {
  TF_LITE_ENSURE(context, output != nullptr);
  bool output_shape_matches =
      output->dims != nullptr &&
      static_cast<size_t>(output->dims->size) == num_dims;
  if (output_shape_matches) {
    for (size_t d = 0; d < num_dims; ++d) {
      if (expected_dims[d] >
              static_cast<size_t>(std::numeric_limits<int>::max()) ||
          output->dims->data[d] != static_cast<int>(expected_dims[d])) {
        output_shape_matches = false;
        break;
      }
    }
  }
  if (output_shape_matches) {
    return kTfLiteOk;
  }
  TfLiteIntArray* output_shape =
      TfLiteIntArrayCreate(static_cast<int>(num_dims));
  TF_LITE_ENSURE(context, output_shape != nullptr);
  for (size_t d = 0; d < num_dims; ++d) {
    if (expected_dims[d] >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
      TfLiteIntArrayFree(output_shape);
      return kTfLiteError;
    }
    output_shape->data[d] = static_cast<int>(expected_dims[d]);
  }
  return context->ResizeTensor(context, output, output_shape);
}

TfLiteStatus ResizeOutputTensorIfNeeded(TfLiteContext* context,
                                        TfLiteTensor* output,
                                        const TfLiteIntArray* expected_dims) {
  TF_LITE_ENSURE(context, output != nullptr && expected_dims != nullptr);
  if (output->dims != nullptr &&
      TfLiteIntArrayEqual(output->dims, expected_dims)) {
    return kTfLiteOk;
  }
  TfLiteIntArray* output_shape = TfLiteIntArrayCopy(expected_dims);
  TF_LITE_ENSURE(context, output_shape != nullptr);
  return context->ResizeTensor(context, output, output_shape);
}

uint32_t BuildXnnpackRuntimeFlags(const TfLiteContext* context,
                                  uint32_t base_runtime_flags,
                                  bool consistent_arithmetic) {
  uint32_t flags = XNN_FLAG_DONT_SPIN_WORKERS;
  if (consistent_arithmetic) {
    flags |= XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
  }
  if (context != nullptr && context->profiler != nullptr) {
    flags |= XNN_FLAG_BASIC_PROFILING;
  }
  flags |= base_runtime_flags;
  return flags;
}

TfLiteStatus CreateAndSwapXnnpackRuntime(
    TfLiteContext* context, const char* op_name, xnn_subgraph_t subgraph,
    xnn_workspace_t workspace, pthreadpool_t threadpool, uint32_t flags,
    std::mutex* workspace_mutex,  // NOLINT: We don't have `absl::Mutex`.
    XnnRuntimePtr* runtime) {
  xnn_runtime_t runtime_ptr = nullptr;
  std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
      *workspace_mutex);
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, /*weights_cache=*/nullptr, workspace,
                            threadpool, flags, &runtime_ptr);
  if (status != xnn_status_success) {
    TF_LITE_KERNEL_LOG(context, "failed to create XNNPACK runtime for %s",
                       op_name);
    return kTfLiteError;
  }
  // Replace *runtime under *workspace_mutex before the caller replaces its
  // subgraph so the previous runtime is always destroyed before its subgraph.
  runtime->reset(runtime_ptr);
  return kTfLiteOk;
}

void DestroyXnnpackRuntime(
    std::mutex* workspace_mutex,  // NOLINT: We don't have `absl::Mutex`.
    XnnRuntimePtr* runtime) {
  if (workspace_mutex != nullptr && runtime != nullptr && *runtime != nullptr) {
    std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
        *workspace_mutex);
    runtime->reset();
  }
}

TfLiteStatus SetupXnnpackExternalValuesIfNeeded(
    TfLiteContext* context, xnn_runtime_t runtime, const char* op_name,
    void* const* current_ptrs, void** cached_ptrs, size_t num_external,
    bool* need_setup) {
  constexpr size_t kMaxExternalValues = 8;
  TF_LITE_ENSURE(context, num_external <= kMaxExternalValues);
  if (!*need_setup) {
    for (size_t i = 0; i < num_external; ++i) {
      if (current_ptrs[i] != cached_ptrs[i]) {
        *need_setup = true;
        break;
      }
    }
  }
  if (!*need_setup) {
    return kTfLiteOk;
  }
  std::array<xnn_external_value, kMaxExternalValues> external_values;
  for (size_t i = 0; i < num_external; ++i) {
    external_values[i] = {static_cast<uint32_t>(i), current_ptrs[i]};
  }
  if (xnn_setup_runtime_v2(runtime, num_external, external_values.data()) !=
      xnn_status_success) {
    TF_LITE_KERNEL_LOG(context, "failed to setup XNNPACK runtime for %s",
                       op_name);
    return kTfLiteError;
  }
  for (size_t i = 0; i < num_external; ++i) {
    cached_ptrs[i] = current_ptrs[i];
  }
  *need_setup = false;
  return kTfLiteOk;
}

void ReportXnnpackProfilerEvents(
    TfLiteContext* context,
    TfLiteStatus (*add_events_to_profiler)(Profiler*, xnn_runtime_t),
    xnn_runtime_t runtime) {
  if (context != nullptr && context->profiler != nullptr &&
      add_events_to_profiler != nullptr) {
    if (add_events_to_profiler(reinterpret_cast<Profiler*>(context->profiler),
                               runtime) != kTfLiteOk) {
      TF_LITE_KERNEL_LOG(context, "failed to get XNNPACK profile information.");
    }
  }
}

}  // namespace xnnpack
}  // namespace tflite
