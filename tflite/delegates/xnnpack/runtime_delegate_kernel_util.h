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
#ifndef TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_DELEGATE_KERNEL_UTIL_H_
#define TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_DELEGATE_KERNEL_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>  // NOLINT: We don't have `absl::Mutex`.
#include <optional>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "pthreadpool.h"  // from @pthreadpool
#include "tflite/core/c/common.h"

namespace tflite {
class Profiler;

namespace xnnpack {

// Abstract base class for singleton delegate kernels that manage their own
// execution (or private `xnn_runtime_t`) outside the main XNNPACK partition.
class RuntimeDelegateKernel {
 public:
  virtual ~RuntimeDelegateKernel() = default;
  virtual TfLiteStatus Prepare(TfLiteContext* context) = 0;
  virtual TfLiteStatus Invoke(TfLiteContext* context) = 0;
};

using XnnSubgraphPtr =
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>;
using XnnRuntimePtr =
    std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)>;

inline bool IsValidTensorIndex(const TfLiteContext* context, int index) {
  return context != nullptr && index >= 0 &&
         static_cast<size_t>(index) < context->tensors_size;
}

inline bool CheckedMultiplySize(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    return false;
  }
  *out = a * b;
  return true;
}

// Computes the byte size of a tensor with `dims[0..rank)` and `elem_size` bytes
// per element, verifying no `size_t` overflow occurs even after adding
// `XNN_EXTRA_BYTES`.
bool ComputeCheckedTensorByteSize(const size_t* dims, size_t rank,
                                  size_t elem_size, size_t* bytes_out);

// Extracts the op name and optional flexbuffer attribute buffer from a
// `STABLEHLO_COMPOSITE` or `CUSTOM` TFLite node. Returns false if `node` is
// neither or has a null name.
bool GetCompositeOrCustomOpInfo(const TfLiteRegistration* registration,
                                const TfLiteNode* node, const char** name_out,
                                const uint8_t** attr_buffer_out = nullptr,
                                size_t* attr_buffer_size_out = nullptr);

// Verifies and decodes a flexbuffer attribute buffer as a `flexbuffers::Map`.
// Returns `std::nullopt` if `buffer` is null/empty, fails
// `flexbuffers::VerifyBuffer`, or does not have a map root.
std::optional<flexbuffers::Map> GetFlexbufferAttributeMap(const uint8_t* buffer,
                                                          size_t buffer_size);

// Parses an optional finite numeric flexbuffer attribute into a `float`. If the
// key is absent, sets `*specified_out = false` (when non-null) and returns
// true. Returns false if present with a non-numeric or non-finite/out-of-range
// value.
bool ParseFiniteFloatAttr(const flexbuffers::Map& flexbuffer_map,
                          const char* key, float* value_out,
                          bool* specified_out = nullptr,
                          const float** float_ptr_out = nullptr);

// Extracts the scale of a symmetric per-tensor `INT8` tensor (affine
// quantization with a single finite `scale > 0` and absent or zero
// `zero_point`). Returns false otherwise.
bool GetSymmetricPerTensorInt8Scale(const TfLiteTensor& tensor,
                                    float* scale_out = nullptr);

// Validates a runtime active-sequence-length `param` tensor (unquantized,
// non-sparse `INT32` or `INT64` tensor with positive dimensions and >= 1
// element).
TfLiteStatus ValidateRuntimeParamTensor(TfLiteContext* context,
                                        const TfLiteTensor& param);

// Reads element `index` from an `INT32` or `INT64` `param` tensor, checking
// buffer bounds against `param.bytes`.
bool ReadIntParamElement(const TfLiteTensor& param, size_t index,
                         int64_t* value_out);

// Reads the active sequence length from `param` (index 1 when `NumElements >=
// 2`, else index 0), clamped to `max_seq_len` when > 0 and falling back to
// `max_seq_len` otherwise.
size_t ReadActiveSequenceLength(const TfLiteTensor& param, size_t max_seq_len);

// Resizes `output` via `context->ResizeTensor` if its current shape differs
// from `expected_dims[0..num_dims)`.
TfLiteStatus ResizeOutputTensorIfNeeded(TfLiteContext* context,
                                        TfLiteTensor* output,
                                        const size_t* expected_dims,
                                        size_t num_dims);

// Resizes `output` via `context->ResizeTensor` if its current shape differs
// from `expected_dims`.
TfLiteStatus ResizeOutputTensorIfNeeded(TfLiteContext* context,
                                        TfLiteTensor* output,
                                        const TfLiteIntArray* expected_dims);

// Executes `fn(start, count)` over `[0, count)`, dispatching to `threadpool`
// with dynamic 1-item tiling when total byte work is at least 64 KB.
template <typename Fn>
void Parallelize1D(pthreadpool_t threadpool, size_t count, size_t item_bytes,
                   const Fn& fn) {
  constexpr size_t kMinParallelBytes = 64 * 1024;
  if (count * item_bytes >= kMinParallelBytes) {
    pthreadpool_parallelize_1d_tile_1d_dynamic(threadpool, fn, count,
                                               /*tile=*/1);
    return;
  }
  fn(0, count);
}

// Packs `outer_slices` contiguous slices of `active_slice_elems` elements each
// (starting at `start_offset_elems` within each `full_slice_elems` stride) from
// `tensor` into `scratch` with `XNN_EXTRA_BYTES` padding.
template <typename T>
TfLiteStatus SliceToScratch(TfLiteContext* context, pthreadpool_t threadpool,
                            const TfLiteTensor& tensor, size_t required_bytes,
                            size_t outer_slices, size_t full_slice_elems,
                            size_t start_offset_elems,
                            size_t active_slice_elems, std::vector<T>& scratch,
                            void** out_ptr) {
  TF_LITE_ENSURE(context, tensor.bytes >= required_bytes);
  constexpr size_t kExtraElems = (XNN_EXTRA_BYTES + sizeof(T) - 1) / sizeof(T);
  const size_t needed_elems = outer_slices * active_slice_elems;
  if (scratch.size() < needed_elems + kExtraElems) {
    scratch.resize(needed_elems + kExtraElems);
  }
  const T* src = reinterpret_cast<const T*>(tensor.data.raw_const);
  T* dst = scratch.data();
  const size_t active_slice_bytes = active_slice_elems * sizeof(T);
  Parallelize1D(
      threadpool, outer_slices, active_slice_bytes,
      [src, dst, full_slice_elems, start_offset_elems, active_slice_elems,
       active_slice_bytes](size_t start, size_t count) {
        for (size_t i = start; i < start + count; ++i) {
          std::memcpy(dst + i * active_slice_elems,
                      src + i * full_slice_elems + start_offset_elems,
                      active_slice_bytes);
        }
      });
  *out_ptr = dst;
  return kTfLiteOk;
}

// Computes standard XNNPACK runtime flags for a singleton delegate kernel.
uint32_t BuildXnnpackRuntimeFlags(const TfLiteContext* context,
                                  uint32_t base_runtime_flags,
                                  bool consistent_arithmetic);

// Creates a new `xnn_runtime_t` for `subgraph` under `*workspace_mutex` and
// swaps it into `*runtime` (destroying any prior runtime under the lock so the
// caller can safely replace its subgraph afterward).
TfLiteStatus CreateAndSwapXnnpackRuntime(
    TfLiteContext* context, const char* op_name, xnn_subgraph_t subgraph,
    xnn_workspace_t workspace, pthreadpool_t threadpool, uint32_t flags,
    std::mutex* workspace_mutex,  // NOLINT: We don't have `absl::Mutex`.
    XnnRuntimePtr* runtime);

// Destroys `*runtime` while holding `*workspace_mutex`.
void DestroyXnnpackRuntime(
    std::mutex* workspace_mutex,  // NOLINT: We don't have `absl::Mutex`.
    XnnRuntimePtr* runtime);

// Calls `xnn_setup_runtime_v2` for external IDs `0..num_external-1` whenever
// `*need_setup` is true or any pointer in `current_ptrs` differs from
// `cached_ptrs`.
TfLiteStatus SetupXnnpackExternalValuesIfNeeded(
    TfLiteContext* context, xnn_runtime_t runtime, const char* op_name,
    void* const* current_ptrs, void** cached_ptrs, size_t num_external,
    bool* need_setup);

// Forwards XNNPACK runtime profiling events to TFLite's profiler when active.
void ReportXnnpackProfilerEvents(
    TfLiteContext* context,
    TfLiteStatus (*add_events_to_profiler)(Profiler*, xnn_runtime_t),
    xnn_runtime_t runtime);

}  // namespace xnnpack
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_DELEGATE_KERNEL_UTIL_H_
