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
#include "tflite/delegates/xnnpack/runtime_bmm_delegate_kernel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>  // NOLINT: We don't have `absl::Mutex`.
#include <optional>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "pthreadpool.h"  // from @pthreadpool
#include "tflite/builtin_ops.h"
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/core/c/common.h"
#include "tflite/core/subgraph.h"
#include "tflite/delegates/xnnpack/runtime_delegate_kernel_util.h"
#include "tflite/kernels/kernel_util.h"

namespace tflite {
namespace xnnpack {
namespace {

constexpr char kOdmlRuntimeBMM[] = "odml.runtime_bmm";

struct RuntimeBmmInputs {
  int a_index = kTfLiteOptionalTensor;
  int b_index = kTfLiteOptionalTensor;
  int param_index = kTfLiteOptionalTensor;
  int output_index = kTfLiteOptionalTensor;
};

struct RuntimeBmmAttributes {
  bool is_src = false;
  bool is_global = true;
  bool scale_specified = false;
  float scale = 1.0f;
  bool sliding_window_specified = false;
  size_t sliding_window_size = 0;  // 0 means no sliding window ([0, s_end)).
};

struct RuntimeBmmShapes {
  size_t rank_a = 0;
  size_t rank_b = 0;
  size_t rank_out = 0;
  std::array<size_t, XNN_MAX_TENSOR_DIMS> dims_a{};
  std::array<size_t, XNN_MAX_TENSOR_DIMS> dims_b{};
  std::array<size_t, XNN_MAX_TENSOR_DIMS> dims_out{};
  bool b_is_int8 = false;
  float b_scale = 1.0f;
  size_t s_max = 0;
  size_t a_bytes = 0;
  size_t b_bytes = 0;
  size_t out_bytes = 0;
};

bool MatchOdmlRuntimeBmmNode(const TfLiteRegistration* registration,
                             const TfLiteNode* node,
                             const uint8_t** attr_buffer,
                             size_t* attr_buffer_size) {
  const char* name = nullptr;
  const uint8_t* attrs = nullptr;
  size_t attrs_size = 0;
  if (!GetCompositeOrCustomOpInfo(registration, node, &name, &attrs,
                                  &attrs_size) ||
      strcmp(name, kOdmlRuntimeBMM) != 0) {
    return false;
  }
  if (attr_buffer != nullptr) {
    *attr_buffer = attrs;
  }
  if (attr_buffer_size != nullptr) {
    *attr_buffer_size = attrs_size;
  }
  return true;
}

bool ParseRuntimeBmmInputs(const TfLiteContext* context, const TfLiteNode* node,
                           RuntimeBmmInputs* out) {
  if (context == nullptr || node == nullptr || node->inputs == nullptr ||
      node->outputs == nullptr || out == nullptr || node->inputs->size != 3 ||
      node->outputs->size != 1) {
    return false;
  }
  const int a_idx = node->inputs->data[0];
  const int b_idx = node->inputs->data[1];
  const int param_idx = node->inputs->data[2];
  const int out_idx = node->outputs->data[0];
  if (!IsValidTensorIndex(context, a_idx) ||
      !IsValidTensorIndex(context, b_idx) ||
      !IsValidTensorIndex(context, param_idx) ||
      !IsValidTensorIndex(context, out_idx) || a_idx == b_idx ||
      a_idx == param_idx || a_idx == out_idx || b_idx == param_idx ||
      b_idx == out_idx || param_idx == out_idx) {
    return false;
  }
  out->a_index = a_idx;
  out->b_index = b_idx;
  out->param_index = param_idx;
  out->output_index = out_idx;
  return true;
}

bool ParseRuntimeBmmAttributes(const uint8_t* attr_buffer,
                               size_t attr_buffer_size,
                               RuntimeBmmAttributes* out) {
  if (out == nullptr) {
    return false;
  }
  RuntimeBmmAttributes attrs;
  if (attr_buffer == nullptr || attr_buffer_size == 0) {
    *out = attrs;
    return true;
  }
  const std::optional<flexbuffers::Map> flexbuffer_map_opt =
      GetFlexbufferAttributeMap(attr_buffer, attr_buffer_size);
  if (!flexbuffer_map_opt.has_value()) {
    return false;
  }
  const flexbuffers::Map flexbuffer_map = *flexbuffer_map_opt;
  const flexbuffers::Reference is_src_ref = flexbuffer_map["is_src"];
  if (!is_src_ref.IsNull()) {
    if (!is_src_ref.IsBool()) {
      return false;
    }
    attrs.is_src = is_src_ref.AsBool();
  }
  const flexbuffers::Reference is_global_ref = flexbuffer_map["is_global"];
  if (!is_global_ref.IsNull()) {
    if (!is_global_ref.IsBool()) {
      return false;
    }
    attrs.is_global = is_global_ref.AsBool();
  }
  if (!ParseFiniteFloatAttr(flexbuffer_map, "scale", &attrs.scale,
                            &attrs.scale_specified)) {
    return false;
  }
  const flexbuffers::Reference window_ref =
      flexbuffer_map["sliding_window_size"];
  if (!window_ref.IsNull()) {
    if (!window_ref.IsIntOrUint()) {
      return false;
    }
    const int64_t w = window_ref.AsInt64();
    if (w < 0) {
      return false;
    }
    attrs.sliding_window_size = static_cast<size_t>(w);
    attrs.sliding_window_specified = true;
  }
  *out = attrs;
  return true;
}

bool ReadConstIntScalar(const TfLiteTensor* tensor, int64_t* value_out) {
  if (tensor == nullptr || tensor->allocation_type != kTfLiteMmapRo ||
      tensor->data.raw == nullptr || NumElements(tensor) != 1) {
    return false;
  }
  if (tensor->type == kTfLiteInt32 && tensor->bytes >= sizeof(int32_t)) {
    *value_out = *reinterpret_cast<const int32_t*>(tensor->data.raw);
    return true;
  }
  if (tensor->type == kTfLiteInt64 && tensor->bytes >= sizeof(int64_t)) {
    *value_out = *reinterpret_cast<const int64_t*>(tensor->data.raw);
    return true;
  }
  return false;
}

bool IsConstIntVectorEqual(const TfLiteTensor* tensor, int64_t expected) {
  if (tensor == nullptr || tensor->allocation_type != kTfLiteMmapRo ||
      tensor->data.raw == nullptr) {
    return false;
  }
  const int64_t n = NumElements(tensor);
  if (n < 1) {
    return false;
  }
  if (tensor->type == kTfLiteInt32 &&
      tensor->bytes >= static_cast<size_t>(n) * sizeof(int32_t)) {
    const auto* data = reinterpret_cast<const int32_t*>(tensor->data.raw);
    for (int64_t i = 0; i < n; ++i) {
      if (data[i] != expected) {
        return false;
      }
    }
    return true;
  }
  if (tensor->type == kTfLiteInt64 &&
      tensor->bytes >= static_cast<size_t>(n) * sizeof(int64_t)) {
    const auto* data = reinterpret_cast<const int64_t*>(tensor->data.raw);
    for (int64_t i = 0; i < n; ++i) {
      if (data[i] != expected) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Extracts the sliding window width W from a local `odml.runtime_bmm`
// StableHLO composite's decomposition subgraph when it matches:
//   SLICE(param, begin=[0..0], size=[1..1]) -> pos
//   ADD(pos, 1) -> pos_plus_1
//   SUB(pos_plus_1, W) -> diff
//   MAXIMUM(diff, 0) -> start
// Returns 0 if the decomposition does not match (e.g. LoRA or global ops).
size_t ExtractSlidingWindowFromDecomposition(TfLiteContext* context,
                                             const TfLiteNode* node) {
  if (context == nullptr || context->impl_ == nullptr || node == nullptr ||
      node->builtin_data == nullptr) {
    return 0;
  }
  const auto* composite_params =
      static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
  if (composite_params->subgraph_index < 0) {
    return 0;
  }
  const auto* this_subgraph =
      reinterpret_cast<const tflite::Subgraph*>(context->impl_);
  const auto* subgraphs = this_subgraph->GetSubgraphs();
  if (subgraphs == nullptr ||
      static_cast<size_t>(composite_params->subgraph_index) >=
          subgraphs->size()) {
    return 0;
  }
  const tflite::Subgraph* decomp =
      (*subgraphs)[composite_params->subgraph_index].get();
  if (decomp == nullptr || decomp->inputs().size() < 3 ||
      decomp->nodes_size() < 4) {
    return 0;
  }
  const int param_in = decomp->inputs()[2];
  int t_pos = -1;
  int t_plus1 = -1;
  int t_sub = -1;
  int64_t window_size = 0;
  for (const auto& [dnode, dreg] : decomp->nodes_and_registration()) {
    if (dnode.inputs == nullptr || dnode.outputs == nullptr ||
        dnode.outputs->size != 1) {
      continue;
    }
    if (t_pos < 0) {
      if (dreg.builtin_code == kTfLiteBuiltinSlice && dnode.inputs->size == 3 &&
          dnode.inputs->data[0] == param_in &&
          IsConstIntVectorEqual(decomp->tensor(dnode.inputs->data[1]), 0) &&
          IsConstIntVectorEqual(decomp->tensor(dnode.inputs->data[2]), 1)) {
        t_pos = dnode.outputs->data[0];
      }
    } else if (t_plus1 < 0) {
      if (dreg.builtin_code == kTfLiteBuiltinAdd && dnode.inputs->size == 2) {
        int64_t c = 0;
        if ((dnode.inputs->data[0] == t_pos &&
             ReadConstIntScalar(decomp->tensor(dnode.inputs->data[1]), &c) &&
             c == 1) ||
            (dnode.inputs->data[1] == t_pos &&
             ReadConstIntScalar(decomp->tensor(dnode.inputs->data[0]), &c) &&
             c == 1)) {
          t_plus1 = dnode.outputs->data[0];
        }
      }
    } else if (t_sub < 0) {
      if (dreg.builtin_code == kTfLiteBuiltinSub && dnode.inputs->size == 2 &&
          dnode.inputs->data[0] == t_plus1 &&
          ReadConstIntScalar(decomp->tensor(dnode.inputs->data[1]),
                             &window_size) &&
          window_size > 0) {
        t_sub = dnode.outputs->data[0];
      }
    } else {
      if (dreg.builtin_code == kTfLiteBuiltinMaximum &&
          dnode.inputs->size == 2) {
        int64_t c = 0;
        if ((dnode.inputs->data[0] == t_sub &&
             ReadConstIntScalar(decomp->tensor(dnode.inputs->data[1]), &c) &&
             c == 0) ||
            (dnode.inputs->data[1] == t_sub &&
             ReadConstIntScalar(decomp->tensor(dnode.inputs->data[0]), &c) &&
             c == 0)) {
          return static_cast<size_t>(window_size);
        }
      }
    }
  }
  return 0;
}

TfLiteStatus ValidateRuntimeBmmTensors(TfLiteContext* context,
                                       const RuntimeBmmInputs& inputs,
                                       const RuntimeBmmAttributes& attrs,
                                       bool support_signed_8bit_quantization,
                                       bool check_output_dims,
                                       RuntimeBmmShapes* out) {
  TF_LITE_ENSURE(context, IsValidTensorIndex(context, inputs.a_index));
  TF_LITE_ENSURE(context, IsValidTensorIndex(context, inputs.b_index));
  TF_LITE_ENSURE(context, IsValidTensorIndex(context, inputs.param_index));
  TF_LITE_ENSURE(context, IsValidTensorIndex(context, inputs.output_index));

  const TfLiteTensor& input_a = context->tensors[inputs.a_index];
  const TfLiteTensor& input_b = context->tensors[inputs.b_index];
  const TfLiteTensor& param = context->tensors[inputs.param_index];
  const TfLiteTensor& output = context->tensors[inputs.output_index];

  TF_LITE_ENSURE_EQ(context, input_a.type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, output.type, kTfLiteFloat32);
  TF_LITE_ENSURE(context,
                 input_b.type == kTfLiteFloat32 || input_b.type == kTfLiteInt8);
  TF_LITE_ENSURE(context, input_a.allocation_type != kTfLiteMmapRo &&
                              input_b.allocation_type != kTfLiteMmapRo);
  TF_LITE_ENSURE(context, input_a.sparsity == nullptr &&
                              input_b.sparsity == nullptr &&
                              output.sparsity == nullptr);
  TF_LITE_ENSURE(context, input_a.dims != nullptr && input_b.dims != nullptr);

  const bool b_is_int8 = (input_b.type == kTfLiteInt8);
  float b_scale = 1.0f;
  if (b_is_int8) {
    TF_LITE_ENSURE(context, support_signed_8bit_quantization);
    TF_LITE_ENSURE(context, GetSymmetricPerTensorInt8Scale(input_b, &b_scale));
  }
  if (attrs.scale_specified) {
    const float expected_scale = b_is_int8 ? b_scale : 1.0f;
    TF_LITE_ENSURE(context,
                   std::abs(attrs.scale - expected_scale) <=
                       1e-5f * std::max(1.0f, std::abs(expected_scale)));
  }

  TF_LITE_ENSURE_OK(context, ValidateRuntimeParamTensor(context, param));

  const int rank_a = NumDimensions(&input_a);
  const int rank_b = NumDimensions(&input_b);
  TF_LITE_ENSURE(context, rank_a >= 2 && rank_a <= XNN_MAX_TENSOR_DIMS &&
                              rank_b >= 2 && rank_b <= XNN_MAX_TENSOR_DIMS);

  RuntimeBmmShapes shapes;
  shapes.rank_a = static_cast<size_t>(rank_a);
  shapes.rank_b = static_cast<size_t>(rank_b);
  shapes.rank_out = std::max(shapes.rank_a, shapes.rank_b);
  shapes.b_is_int8 = b_is_int8;
  shapes.b_scale = b_scale;

  for (int i = 0; i < rank_a; ++i) {
    TF_LITE_ENSURE(context, input_a.dims->data[i] > 0);
    shapes.dims_a[i] = static_cast<size_t>(input_a.dims->data[i]);
  }
  for (int i = 0; i < rank_b; ++i) {
    TF_LITE_ENSURE(context, input_b.dims->data[i] > 0);
    shapes.dims_b[i] = static_cast<size_t>(input_b.dims->data[i]);
  }

  // `odml.runtime_bmm` computes BatchMatMul(A, B, adj_x=false, adj_y=true):
  // A[..., M, K] @ B[..., N, K]^T -> Out[..., M, N].
  TF_LITE_ENSURE_EQ(context, shapes.dims_a[shapes.rank_a - 1],
                    shapes.dims_b[shapes.rank_b - 1]);
  shapes.dims_out[shapes.rank_out - 2] = shapes.dims_a[shapes.rank_a - 2];
  shapes.dims_out[shapes.rank_out - 1] = shapes.dims_b[shapes.rank_b - 2];
  for (size_t d = 0; d + 2 < shapes.rank_out; ++d) {
    const size_t da =
        (d < shapes.rank_out - shapes.rank_a)
            ? 1
            : shapes.dims_a[d - (shapes.rank_out - shapes.rank_a)];
    const size_t db =
        (d < shapes.rank_out - shapes.rank_b)
            ? 1
            : shapes.dims_b[d - (shapes.rank_out - shapes.rank_b)];
    TF_LITE_ENSURE(context, da == db || da == 1 || db == 1);
    shapes.dims_out[d] = std::max(da, db);
  }

  if (check_output_dims) {
    TF_LITE_ENSURE(
        context, output.dims != nullptr &&
                     static_cast<size_t>(output.dims->size) == shapes.rank_out);
    for (size_t d = 0; d < shapes.rank_out; ++d) {
      TF_LITE_ENSURE(context, output.dims->data[d] > 0);
      TF_LITE_ENSURE_EQ(context, static_cast<size_t>(output.dims->data[d]),
                        shapes.dims_out[d]);
    }
  }

  const size_t b_elem_size = b_is_int8 ? sizeof(int8_t) : sizeof(float);
  TF_LITE_ENSURE(
      context, ComputeCheckedTensorByteSize(shapes.dims_a.data(), shapes.rank_a,
                                            sizeof(float), &shapes.a_bytes));
  TF_LITE_ENSURE(
      context, ComputeCheckedTensorByteSize(shapes.dims_b.data(), shapes.rank_b,
                                            b_elem_size, &shapes.b_bytes));
  TF_LITE_ENSURE(context, ComputeCheckedTensorByteSize(
                              shapes.dims_out.data(), shapes.rank_out,
                              sizeof(float), &shapes.out_bytes));
  shapes.s_max = attrs.is_src ? shapes.dims_b[shapes.rank_b - 1]
                              : shapes.dims_b[shapes.rank_b - 2];
  TF_LITE_ENSURE(context, shapes.s_max > 0);

  if (out != nullptr) {
    *out = shapes;
  }
  return kTfLiteOk;
}

class RuntimeBmmKernel final : public RuntimeDelegateKernel {
 public:
  using Options = RuntimeBmmDelegateKernel::Options;
  using Scratch = RuntimeBmmDelegateKernel::Scratch;

  static constexpr uint32_t kInputAExternalId = 0;
  static constexpr uint32_t kInputBExternalId = 1;
  static constexpr uint32_t kOutputExternalId = 2;
  static constexpr uint32_t kNumExternalValues = 3;

  static std::unique_ptr<RuntimeDelegateKernel> Create(
      TfLiteContext* context, const TfLiteDelegateParams* params,
      Options options) {
    if (context == nullptr || !options.enable_subgraph_reshaping ||
        params == nullptr || params->nodes_to_replace == nullptr ||
        params->nodes_to_replace->size != 1) {
      return nullptr;
    }
    const int node_index = params->nodes_to_replace->data[0];
    TfLiteNode* node = nullptr;
    TfLiteRegistration* registration = nullptr;
    if (context->GetNodeAndRegistration(context, node_index, &node,
                                        &registration) != kTfLiteOk) {
      return nullptr;
    }
    const uint8_t* attr_buffer = nullptr;
    size_t attr_buffer_size = 0;
    if (!MatchOdmlRuntimeBmmNode(registration, node, &attr_buffer,
                                 &attr_buffer_size)) {
      return nullptr;
    }
    RuntimeBmmInputs inputs;
    RuntimeBmmAttributes attrs;
    RuntimeBmmShapes shapes;
    if (!ParseRuntimeBmmInputs(context, node, &inputs) ||
        !ParseRuntimeBmmAttributes(attr_buffer, attr_buffer_size, &attrs) ||
        ValidateRuntimeBmmTensors(
            context, inputs, attrs, options.support_signed_8bit_quantization,
            /*check_output_dims=*/true, &shapes) != kTfLiteOk) {
      return nullptr;
    }
    if (!attrs.sliding_window_specified && !attrs.is_global &&
        registration->builtin_code == kTfLiteBuiltinStablehloComposite) {
      attrs.sliding_window_size =
          ExtractSlidingWindowFromDecomposition(context, node);
    }

    auto impl = std::unique_ptr<RuntimeBmmKernel>(new RuntimeBmmKernel(
        std::move(options), node_index, inputs, attrs, shapes));
    if (impl->BuildRuntime(context) != kTfLiteOk) {
      return nullptr;
    }
    return impl;
  }

  ~RuntimeBmmKernel() override {
    DestroyXnnpackRuntime(workspace_mutex_.get(), &runtime_);
  }

  TfLiteStatus Prepare(TfLiteContext* context) override {
    RuntimeBmmShapes new_shapes;
    TF_LITE_ENSURE_OK(context, ValidateRuntimeBmmTensors(
                                   context, inputs_, attrs_,
                                   support_signed_8bit_quantization_,
                                   /*check_output_dims=*/false, &new_shapes));

    TfLiteTensor& output = context->tensors[inputs_.output_index];
    TF_LITE_ENSURE_OK(context, ResizeOutputTensorIfNeeded(
                                   context, &output, new_shapes.dims_out.data(),
                                   new_shapes.rank_out));

    const bool need_rebuild = runtime_ == nullptr ||
                              new_shapes.rank_a != shapes_.rank_a ||
                              new_shapes.rank_b != shapes_.rank_b ||
                              new_shapes.b_is_int8 != shapes_.b_is_int8 ||
                              new_shapes.b_scale != shapes_.b_scale ||
                              ShouldDynamicallyQuantizeA(new_shapes) !=
                                  ShouldDynamicallyQuantizeA(shapes_);
    shapes_ = new_shapes;
    if (need_rebuild) {
      TF_LITE_ENSURE_OK(context, BuildRuntime(context));
    }

    // Pre-size the shared workspace at full S_max so runtime shrinking never
    // needs to grow the workspace during Invoke().
    {
      std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
          *workspace_mutex_);
      TF_LITE_ENSURE(context, runtime_ != nullptr);
      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_reshape_external_value(runtime_.get(), kInputAExternalId,
                                     shapes_.rank_a, shapes_.dims_a.data()));
      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_reshape_external_value(runtime_.get(), kInputBExternalId,
                                     shapes_.rank_b, shapes_.dims_b.data()));
      if (xnn_reshape_runtime(runtime_.get()) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(
            context, "XNNPack delegate failed to reshape runtime_bmm runtime");
        return kTfLiteError;
      }
    }

    last_s_len_ = shapes_.s_max;
    need_setup_ = true;
    cached_external_ptrs_.fill(nullptr);
    return kTfLiteOk;
  }

  TfLiteStatus Invoke(TfLiteContext* context) override {
    const TfLiteTensor& input_a = context->tensors[inputs_.a_index];
    const TfLiteTensor& input_b = context->tensors[inputs_.b_index];
    const TfLiteTensor& param = context->tensors[inputs_.param_index];
    TfLiteTensor& output = context->tensors[inputs_.output_index];

    TF_LITE_ENSURE(context, input_a.data.raw != nullptr &&
                                input_b.data.raw != nullptr &&
                                output.data.raw != nullptr);
    const size_t s_max = shapes_.s_max;
    TF_LITE_ENSURE(context, s_max > 0);
    TF_LITE_ENSURE(context, input_a.bytes >= shapes_.a_bytes &&
                                input_b.bytes >= shapes_.b_bytes &&
                                output.bytes >= shapes_.out_bytes);

    const size_t s_end = ReadActiveSequenceLength(param, s_max);
    size_t s_start = 0;
    if (attrs_.sliding_window_size > 0 && NumElements(&param) >= 2) {
      int64_t pos = 0;
      if (ReadIntParamElement(param, 0, &pos) && pos >= 0) {
        const uint64_t pos_plus_one = static_cast<uint64_t>(pos) + 1;
        if (pos_plus_one > attrs_.sliding_window_size) {
          const size_t window_start =
              static_cast<size_t>(pos_plus_one - attrs_.sliding_window_size);
          s_start = std::min(window_start, s_end - 1);
        }
      }
    }
    const size_t s_len = s_end - s_start;

    std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
        *workspace_mutex_);
    if (runtime_ == nullptr) {
      TF_LITE_KERNEL_LOG(context, "XNNPACK runtime_bmm runtime is null.");
      return kTfLiteError;
    }

    const size_t b_elem_size =
        shapes_.b_is_int8 ? sizeof(int8_t) : sizeof(float);
    void* a_ptr = input_a.data.raw;
    void* b_ptr = input_b.data.raw;
    void* out_ptr = output.data.raw;

    auto pack_b_slices = [&](size_t outer_slices,
                             size_t inner_elems) -> TfLiteStatus {
      const size_t full_slice_elems = s_max * inner_elems;
      const size_t active_slice_elems = s_len * inner_elems;
      const size_t start_offset_elems = s_start * inner_elems;
      if (shapes_.b_is_int8) {
        return SliceToScratch(context, threadpool_, input_b, shapes_.b_bytes,
                              outer_slices, full_slice_elems,
                              start_offset_elems, active_slice_elems,
                              scratch_->b_i8_scratch, &b_ptr);
      }
      return SliceToScratch(context, threadpool_, input_b, shapes_.b_bytes,
                            outer_slices, full_slice_elems, start_offset_elems,
                            active_slice_elems, scratch_->b_f32_scratch,
                            &b_ptr);
    };

    if (s_len < s_max) {
      if (!attrs_.is_src) {
        size_t batch_b = 1;
        for (size_t d = 0; d + 2 < shapes_.rank_b; ++d) {
          batch_b *= shapes_.dims_b[d];
        }
        const size_t h_dim = shapes_.dims_b[shapes_.rank_b - 1];
        if (batch_b == 1) {
          b_ptr = input_b.data.raw + s_start * h_dim * b_elem_size;
        } else {
          TF_LITE_ENSURE_OK(context, pack_b_slices(batch_b, h_dim));
        }
      } else {
        size_t outer_a = 1;
        for (size_t d = 0; d + 1 < shapes_.rank_a; ++d) {
          outer_a *= shapes_.dims_a[d];
        }
        if (outer_a == 1) {
          a_ptr = input_a.data.f + s_start;
        } else {
          TF_LITE_ENSURE_OK(
              context, SliceToScratch(context, threadpool_, input_a,
                                      shapes_.a_bytes, outer_a, s_max, s_start,
                                      s_len, scratch_->a_f32_scratch, &a_ptr));
        }

        size_t outer_b = 1;
        for (size_t d = 0; d + 1 < shapes_.rank_b; ++d) {
          outer_b *= shapes_.dims_b[d];
        }
        if (outer_b == 1) {
          b_ptr = input_b.data.raw + s_start * b_elem_size;
        } else {
          TF_LITE_ENSURE_OK(context, pack_b_slices(outer_b, /*inner_elems=*/1));
        }
      }
    }

    if (s_len != last_s_len_) {
      last_s_len_ = 0;
      need_setup_ = true;
      std::array<size_t, XNN_MAX_TENSOR_DIMS> dims_b = shapes_.dims_b;
      dims_b[attrs_.is_src ? shapes_.rank_b - 1 : shapes_.rank_b - 2] = s_len;
      if (xnn_reshape_external_value(runtime_.get(), kInputBExternalId,
                                     shapes_.rank_b,
                                     dims_b.data()) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(context,
                           "XNNPack delegate failed to reshape runtime_bmm B");
        return kTfLiteError;
      }
      if (attrs_.is_src) {
        std::array<size_t, XNN_MAX_TENSOR_DIMS> dims_a = shapes_.dims_a;
        dims_a[shapes_.rank_a - 1] = s_len;
        if (xnn_reshape_external_value(runtime_.get(), kInputAExternalId,
                                       shapes_.rank_a,
                                       dims_a.data()) != xnn_status_success) {
          TF_LITE_KERNEL_LOG(
              context, "XNNPack delegate failed to reshape runtime_bmm A");
          return kTfLiteError;
        }
      }
      if (xnn_reshape_runtime(runtime_.get()) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(context,
                           "XNNPack delegate failed to reshape runtime_bmm");
        return kTfLiteError;
      }
      last_s_len_ = s_len;
    }

    const std::array<void*, kNumExternalValues> current_ptrs = {a_ptr, b_ptr,
                                                                out_ptr};
    TF_LITE_ENSURE_OK(
        context,
        SetupXnnpackExternalValuesIfNeeded(
            context, runtime_.get(), kOdmlRuntimeBMM, current_ptrs.data(),
            cached_external_ptrs_.data(), kNumExternalValues, &need_setup_));

    if (xnn_invoke_runtime(runtime_.get()) != xnn_status_success) {
      TF_LITE_KERNEL_LOG(context,
                         "failed to invoke XNNPACK runtime for runtime_bmm");
      return kTfLiteError;
    }

    // For `is_src == false` (Q @ K^T), XNNPACK wrote packed [outer_rows, s_len]
    // into the start of `output`. Scatter rows in-place backward into
    // [outer_rows, s_max] at columns [s_start, s_end) and zero inactive slots.
    if (!attrs_.is_src && s_len < s_max) {
      size_t outer_rows = 1;
      for (size_t d = 0; d + 1 < shapes_.rank_out; ++d) {
        outer_rows *= shapes_.dims_out[d];
      }
      float* out_f = output.data.f;
      for (size_t r = outer_rows; r-- > 0;) {
        float* dst_row = out_f + r * s_max;
        if (r > 0 || s_start > 0) {
          std::memmove(dst_row + s_start, out_f + r * s_len,
                       s_len * sizeof(float));
        }
        if (s_start > 0) {
          std::memset(dst_row, 0, s_start * sizeof(float));
        }
        if (s_end < s_max) {
          std::memset(dst_row + s_end, 0, (s_max - s_end) * sizeof(float));
        }
      }
    }

    ReportXnnpackProfilerEvents(context, add_events_to_profiler_,
                                runtime_.get());
    return kTfLiteOk;
  }

 private:
  RuntimeBmmKernel(Options options, int node_index,
                   const RuntimeBmmInputs& inputs,
                   const RuntimeBmmAttributes& attrs,
                   const RuntimeBmmShapes& shapes)
      : node_index_(node_index),
        inputs_(inputs),
        attrs_(attrs),
        shapes_(shapes),
        workspace_(options.workspace),
        threadpool_(options.threadpool),
        runtime_flags_(options.runtime_flags),
        consistent_arithmetic_(options.consistent_arithmetic),
        support_signed_8bit_quantization_(
            options.support_signed_8bit_quantization),
        disable_dynamically_quantized_ops_(
            options.disable_dynamically_quantized_ops),
        add_events_to_profiler_(options.add_events_to_profiler),
        workspace_mutex_(
            options.workspace_mutex != nullptr
                ? std::move(options.workspace_mutex)
                : std::make_shared<std::mutex>()),  // NOLINT: We don't have
                                                    // `absl::Mutex`.
        scratch_(options.scratch != nullptr ? std::move(options.scratch)
                                            : std::make_shared<Scratch>()) {}

  bool ShouldDynamicallyQuantizeA(const RuntimeBmmShapes& shapes) const {
    return shapes.b_is_int8 && !disable_dynamically_quantized_ops_ &&
           shapes.dims_a[shapes.rank_a - 2] > 1;
  }

  TfLiteStatus BuildRuntime(TfLiteContext* context) {
    XnnSubgraphPtr subgraph(nullptr, &xnn_delete_subgraph);
    for (bool use_dynamic_quant = ShouldDynamicallyQuantizeA(shapes_);;
         use_dynamic_quant = false) {
      xnn_subgraph_t subgraph_ptr = nullptr;
      if (xnn_create_subgraph(/*external_value_ids=*/kNumExternalValues,
                              /*flags=*/0,
                              &subgraph_ptr) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(context,
                           "failed to create XNNPACK subgraph for %s node #%d",
                           kOdmlRuntimeBMM, node_index_);
        return kTfLiteError;
      }
      subgraph.reset(subgraph_ptr);

      uint32_t a_id = XNN_INVALID_VALUE_ID;
      uint32_t b_id = XNN_INVALID_VALUE_ID;
      uint32_t out_id = XNN_INVALID_VALUE_ID;

      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                  shapes_.rank_a, shapes_.dims_a.data(),
                                  /*data=*/nullptr, kInputAExternalId,
                                  XNN_VALUE_FLAG_EXTERNAL_INPUT, &a_id));
      if (shapes_.b_is_int8) {
        TF_LITE_ENSURE_EQ(
            context, xnn_status_success,
            xnn_define_quantized_tensor_value(
                subgraph.get(), xnn_datatype_qint8, /*zero_point=*/0,
                shapes_.b_scale, shapes_.rank_b, shapes_.dims_b.data(),
                /*data=*/nullptr, kInputBExternalId,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &b_id));
      } else {
        TF_LITE_ENSURE_EQ(
            context, xnn_status_success,
            xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                    shapes_.rank_b, shapes_.dims_b.data(),
                                    /*data=*/nullptr, kInputBExternalId,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &b_id));
      }
      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                  shapes_.rank_out, shapes_.dims_out.data(),
                                  /*data=*/nullptr, kOutputExternalId,
                                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out_id));

      uint32_t a_lhs_id = a_id;
      uint32_t b_rhs_id = b_id;
      if (shapes_.b_is_int8) {
        if (use_dynamic_quant) {
          // Dynamically quantize A for multi-row BMMs (`M > 1`) so XNNPACK
          // dispatches integer dot-product GEMM kernels; single-row GEMVs
          // (`M == 1`) stay on `f32_qc8w` to avoid per-step dynamic
          // quantization and row-sum weight repacking overhead when B has no
          // row reuse.
          uint32_t dq_a_id = XNN_INVALID_VALUE_ID;
          if (xnn_define_dynamically_quantized_tensor_value(
                  subgraph.get(), xnn_datatype_qdint8, shapes_.rank_a,
                  /*num_nonbatch_dims=*/1, shapes_.dims_a.data(),
                  XNN_INVALID_VALUE_ID, /*flags=*/0,
                  &dq_a_id) != xnn_status_success) {
            TF_LITE_KERNEL_LOG(context,
                               "failed to define dynamically quantized A "
                               "tensor for %s node #%d",
                               kOdmlRuntimeBMM, node_index_);
            return kTfLiteError;
          }
          if (xnn_define_unary(subgraph.get(), xnn_unary_convert,
                               /*params=*/nullptr, a_lhs_id, dq_a_id,
                               /*flags=*/0) != xnn_status_success) {
            TF_LITE_KERNEL_LOG(context,
                               "failed to define A convert for %s node #%d",
                               kOdmlRuntimeBMM, node_index_);
            return kTfLiteError;
          }
          a_lhs_id = dq_a_id;
        } else {
          uint32_t b_f32_id = XNN_INVALID_VALUE_ID;
          if (xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                      shapes_.rank_b, shapes_.dims_b.data(),
                                      /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                      /*flags=*/0,
                                      &b_f32_id) != xnn_status_success) {
            TF_LITE_KERNEL_LOG(
                context,
                "failed to define dequantized B tensor for %s node #%d",
                kOdmlRuntimeBMM, node_index_);
            return kTfLiteError;
          }
          // Classic XNNPACK automatically rewrites convert(qint8->fp32) + bmm
          // into convert_nc_qs8_qc8 + batch_matrix_multiply_nc_f32_qc8w;
          // YNNPACK lowers the scalar-scale qint8 convert + dot dynamically
          // across S.
          if (xnn_define_unary(subgraph.get(), xnn_unary_convert,
                               /*params=*/nullptr, b_rhs_id, b_f32_id,
                               /*flags=*/0) != xnn_status_success) {
            TF_LITE_KERNEL_LOG(context,
                               "failed to define B convert for %s node #%d",
                               kOdmlRuntimeBMM, node_index_);
            return kTfLiteError;
          }
          b_rhs_id = b_f32_id;
        }
      }

      const xnn_status bmm_status = xnn_define_batch_matrix_multiply(
          subgraph.get(), a_lhs_id, b_rhs_id, out_id,
          /*flags=*/XNN_FLAG_TRANSPOSE_B);
      if (bmm_status == xnn_status_success) {
        break;
      }
      if (use_dynamic_quant && bmm_status == xnn_status_unsupported_parameter) {
        // Fall back to f32_qc8w when linked against an older XNNPACK build that
        // does not yet accept (qdint8, qint8 -> fp32) BMMs.
        continue;
      }
      TF_LITE_KERNEL_LOG(context, "failed to delegate %s node #%d",
                         kOdmlRuntimeBMM, node_index_);
      return kTfLiteError;
    }

    uint32_t flags = BuildXnnpackRuntimeFlags(context, runtime_flags_,
                                              consistent_arithmetic_);
    // Keep FP16 inference disabled so XNNPACK's
    // xnn_subgraph_rewrite_dequant_bmm fires and attention logits stay FP32.
    flags &= ~static_cast<uint32_t>(XNN_FLAG_FORCE_FP16_INFERENCE |
                                    XNN_FLAG_HINT_FP16_INFERENCE);

    TF_LITE_ENSURE_OK(
        context, CreateAndSwapXnnpackRuntime(
                     context, kOdmlRuntimeBMM, subgraph.get(), workspace_,
                     threadpool_, flags, workspace_mutex_.get(), &runtime_));
    subgraph_ = std::move(subgraph);
    last_s_len_ = 0;
    need_setup_ = true;
    cached_external_ptrs_.fill(nullptr);
    return kTfLiteOk;
  }

  int node_index_ = -1;
  RuntimeBmmInputs inputs_;
  RuntimeBmmAttributes attrs_;
  RuntimeBmmShapes shapes_;
  xnn_workspace_t workspace_ = nullptr;
  pthreadpool_t threadpool_ = nullptr;
  uint32_t runtime_flags_ = 0;
  bool consistent_arithmetic_ = false;
  bool support_signed_8bit_quantization_ = false;
  bool disable_dynamically_quantized_ops_ = false;
  TfLiteStatus (*add_events_to_profiler_)(Profiler*, xnn_runtime_t) = nullptr;
  std::shared_ptr<std::mutex>  // NOLINT: We don't have `absl::Mutex`.
      workspace_mutex_;
  std::shared_ptr<Scratch> scratch_;
  XnnSubgraphPtr subgraph_{nullptr, &xnn_delete_subgraph};
  XnnRuntimePtr runtime_{nullptr, &xnn_delete_runtime};
  size_t last_s_len_ = 0;
  bool need_setup_ = true;
  std::array<void*, kNumExternalValues> cached_external_ptrs_ = {
      nullptr, nullptr, nullptr};
};

}  // namespace

bool RuntimeBmmDelegateKernel::IsRuntimeBmmNode(
    const TfLiteRegistration* registration, const TfLiteNode* node) {
  return MatchOdmlRuntimeBmmNode(registration, node, /*attr_buffer=*/nullptr,
                                 /*attr_buffer_size=*/nullptr);
}

TfLiteStatus RuntimeBmmDelegateKernel::IsSupported(
    TfLiteContext* context, const TfLiteNode* node,
    const TfLiteRegistration* registration, int /*node_index*/,
    bool support_signed_8bit_quantization, bool enable_subgraph_reshaping) {
  if (context == nullptr || !enable_subgraph_reshaping) {
    return kTfLiteError;
  }
  const uint8_t* attr_buffer = nullptr;
  size_t attr_buffer_size = 0;
  TF_LITE_ENSURE(context,
                 MatchOdmlRuntimeBmmNode(registration, node, &attr_buffer,
                                         &attr_buffer_size));
  RuntimeBmmInputs inputs;
  TF_LITE_ENSURE(context, ParseRuntimeBmmInputs(context, node, &inputs));
  RuntimeBmmAttributes attrs;
  TF_LITE_ENSURE(context, ParseRuntimeBmmAttributes(attr_buffer,
                                                    attr_buffer_size, &attrs));
  return ValidateRuntimeBmmTensors(context, inputs, attrs,
                                   support_signed_8bit_quantization,
                                   /*check_output_dims=*/true,
                                   /*out=*/nullptr);
}

std::unique_ptr<RuntimeDelegateKernel> RuntimeBmmDelegateKernel::Create(
    TfLiteContext* context, const TfLiteDelegateParams* params,
    Options options) {
  return RuntimeBmmKernel::Create(context, params, std::move(options));
}

}  // namespace xnnpack
}  // namespace tflite
