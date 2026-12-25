// Copyright 2026 Amlogic, Inc.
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

#include "litert/vendors/amlogic/dispatch/litert_dispatch_invocation_context.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/amlogic/core/amlogic_dispatch_info.h"
#include "litert/vendors/amlogic/core/nnsdk_func.h"
#include "litert/vendors/amlogic/dispatch/amlogic_tensor_buffer.h"
#include "litert/vendors/amlogic/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/c/litert_dispatch.h"

using litert::Expected;
using litert::Unexpected;

namespace {

// LiteRtTensorBufferHandle is uint64_t; -1 (wrapping to the max value) marks
// "not attached". A signed "< 0" check on it would be a dead tautology.
constexpr LiteRtTensorBufferHandle kInvalidTensorBufferHandle =
    static_cast<LiteRtTensorBufferHandle>(-1);

// Dispatch is not linked to libLiteRt.so. RankedTensorType::Bytes() would
// reference LiteRtGetNumLayoutElements and fail dlopen(RTLD_NOW).
Expected<size_t> HostTensorByteSize(const LiteRtRankedTensorType& tensor_type) {
  const LiteRtLayout& layout = tensor_type.layout;
  if (layout.rank > LITERT_TENSOR_MAX_RANK) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Tensor rank exceeds the maximum");
  }
  size_t num_elements = 1;
  for (uint32_t i = 0; i < layout.rank; ++i) {
    if (layout.dimensions[i] < 0) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Dynamic tensor dimensions are not supported");
    }
    const size_t dimension = static_cast<size_t>(layout.dimensions[i]);
    if (num_elements != 0 &&
        dimension > std::numeric_limits<size_t>::max() / num_elements) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Tensor element count overflows");
    }
    num_elements *= dimension;
  }
  const auto byte_width = litert::GetByteWidth(
      static_cast<litert::ElementType>(tensor_type.element_type));
  if (!byte_width) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Unsupported tensor element type");
  }
  return byte_width->NumBytes(num_elements);
}

}  // namespace

LiteRtDispatchInvocationContextT::LiteRtDispatchInvocationContextT(
    LiteRtDispatchDeviceContextT& device_context, int num_inputs,
    int num_outputs)
    : device_context_(device_context) {
  input_buffer_handles_.assign(num_inputs, kInvalidTensorBufferHandle);
  output_buffer_handles_.assign(num_outputs, kInvalidTensorBufferHandle);
  // Index-based (not push_back): LiteRT may Detach+Attach new output buffers
  // every frame (e.g. camera demo). push_back would accumulate and cause
  // "NPU output count 3 < LiteRT output count 6".
  output_buffer_ptr_.assign(num_outputs, nullptr);
  output_buffer_sizes_.assign(num_outputs, 0);
  LITERT_LOG(LITERT_DEBUG, "[AML_DELEGATE_Kernel] InitState");
}

LiteRtDispatchInvocationContextT::~LiteRtDispatchInvocationContextT() {
  // Nothing to release here: the shared AdlaRuntime (qcontext + libnnsdk.so
  // reference + bytecode copy) is owned by the device-context cache and freed
  // when the device context or the last invocation context drops it.
}

Expected<LiteRtDispatchInvocationContextT::Ptr>
LiteRtDispatchInvocationContextT::Create(
    LiteRtDispatchDeviceContextT& device_context,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs) {
  if (exec_bytecode_buffer == nullptr ||
      exec_bytecode_buffer->base_addr == nullptr ||
      exec_bytecode_buffer->size == 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "ADLA bytecode is empty");
  }
  if (num_inputs < 0 || num_outputs < 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "num_inputs and num_outputs must be non-negative");
  }
  int subgraph_idx = 0;
  if (!ParseAmlogicPartitionCallInfo(function_name, &subgraph_idx)) {
    LITERT_LOG(LITERT_ERROR, "Invalid AML call info: %s",
               function_name != nullptr ? function_name : "(null)");
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "AML call info must be aml_partition_<subgraph_idx>");
  }

  LITERT_LOG(LITERT_DEBUG, "InvocationContext Create");
  LITERT_LOG(LITERT_DEBUG,
             "[AML Dispatch] call_info=%s subgraph_idx=%d bytecode_size=%zu",
             function_name, subgraph_idx, exec_bytecode_buffer->size);
  auto ptr = std::unique_ptr<LiteRtDispatchInvocationContextT>(
      new LiteRtDispatchInvocationContextT(device_context, num_inputs,
                                           num_outputs));

  // The qcontext is loaded once per ADLA binary and shared by every
  // aml_partition_N; this context only binds its own subgraph on it.
  auto runtime_or = device_context.GetOrLoadAdlaRuntime(exec_bytecode_buffer);
  if (!runtime_or) {
    return Unexpected(runtime_or.Error());
  }
  ptr->runtime_ = std::move(*runtime_or);

  if (auto status = ptr->BindSubgraph(subgraph_idx); !status) {
    return Unexpected(status.Error());
  }

  return litert::Expected<Ptr>(std::move(ptr));
}

namespace {

Expected<LiteRtTensorBufferRequirements> GetTensorBufferRequirements(
    const LiteRtRuntimeContext* runtime_context,
    const LiteRtRankedTensorType& tensor_type, size_t buffer_size,
    bool dma_buf_available) {
  if (runtime_context == nullptr ||
      runtime_context->create_tensor_buffer_requirements == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Runtime context is required");
  }
  if (tensor_type.layout.has_strides) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Tensor strides are not supported");
  }

  std::vector<LiteRtTensorBufferType> supported_tensor_buffer_types;
  if (dma_buf_available) {
    // Type 103 first: runtime auto-allocation picks supported_types[0].
    supported_tensor_buffer_types.push_back(kAmlogicDmaTensorBufferType);
    buffer_size = AmlogicDmaPageAlign(buffer_size);
  }
  supported_tensor_buffer_types.push_back(kLiteRtTensorBufferTypeHostMemory);
  LITERT_LOG(LITERT_DEBUG,
             "[AML] TensorBuffer requirements dma_available=%d first_type=%d "
             "num_types=%zu buffer_size=%zu",
             static_cast<int>(dma_buf_available),
             static_cast<int>(supported_tensor_buffer_types.front()),
             supported_tensor_buffer_types.size(), buffer_size);

  LiteRtTensorBufferRequirements requirements;
  if (auto status = runtime_context->create_tensor_buffer_requirements(
          supported_tensor_buffer_types.size(),
          supported_tensor_buffer_types.data(), buffer_size, /*num_strides=*/0,
          /*strides=*/nullptr, &requirements);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to create tensor buffer requirements");
  }

  return requirements;
}

bool InvocationDmaBufAvailable(const std::shared_ptr<AdlaRuntime>& runtime) {
  return runtime != nullptr &&
         aml_nnsdk::DmaBufBindSymbolsAvailable(&runtime->aml_nn);
}

Expected<AmlogicDmaTensorBuffer*> ResolveAmlogicDmaBuffer(
    LiteRtDispatchDeviceContextT& device_context,
    LiteRtTensorBuffer tensor_buffer) {
  const LiteRtRuntimeContext* runtime_context = device_context.runtime_context();
  if (runtime_context == nullptr ||
      runtime_context->get_tensor_buffer_custom_tensor_buffer_handle ==
          nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Custom tensor buffer handle API is missing");
  }
  HwMemoryHandle hw_memory_handle = nullptr;
  if (auto status =
          runtime_context->get_tensor_buffer_custom_tensor_buffer_handle(
              tensor_buffer, &hw_memory_handle);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get Amlogic DMA tensor buffer");
  }
  AmlogicDmaTensorBuffer* dma_buffer =
      GetAmlogicDmaTensorBuffer(hw_memory_handle);
  if (dma_buffer == nullptr || dma_buffer->fd < 0 || dma_buffer->size == 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Amlogic DMA tensor buffer is invalid");
  }
  return dma_buffer;
}

}  // namespace

Expected<void> LiteRtDispatchInvocationContextT::BindSubgraph(
    int subgraph_idx) {
  if (runtime_ == nullptr || runtime_->aml_nn.qcontext == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AML NPU context is not initialized");
  }

  subgraph_idx_ = subgraph_idx;
  aml_nnsdk::AML_NN* aml_nn = &runtime_->aml_nn;
  void* ctx = aml_nn->qcontext;

  // The active-subgraph cursor is state of the shared qcontext; hold the
  // runtime lock so select + IO queries cannot interleave with another
  // partition's select/run.
  std::lock_guard<std::mutex> invoke_lock(runtime_->invoke_mutex);

  // Match NNSDK sample: amlnn_select_subgraph then query IO for that subgraph.
  if (aml_nnsdk::Nnsdk2SelectSubgraphIfNeeded(aml_nn, ctx, subgraph_idx_,
                                              runtime_->subgraph_num) < 0) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "amlnn_select_subgraph fail");
  }

  memset(&v2_io_num_, 0, sizeof(v2_io_num_));
  if (aml_nn->nnsdk2_func_ptr.query(ctx, AMLNN_QUERY_IN_OUT_NUM, &v2_io_num_,
                                    sizeof(v2_io_num_)) != AMLNN_SUCCESS) {
    LITERT_LOG(LITERT_ERROR, "amlnn_query IN_OUT_NUM fail subgraph_idx=%d",
               subgraph_idx_);
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "amlnn_query IN_OUT_NUM fail");
  }

  LITERT_LOG(LITERT_DEBUG,
             "[AML Dispatch] BindSubgraph idx=%d/%d input=%u output=%u",
             subgraph_idx_, runtime_->subgraph_num, v2_io_num_.n_input,
             v2_io_num_.n_output);
  if (v2_io_num_.n_input != input_buffer_handles_.size() ||
      v2_io_num_.n_output != output_buffer_handles_.size()) {
    LITERT_LOG(LITERT_ERROR,
               "[AML Dispatch] IO count mismatch litert in/out=%zu/%zu "
               "nnsdk in/out=%u/%u",
               input_buffer_handles_.size(), output_buffer_handles_.size(),
               v2_io_num_.n_input, v2_io_num_.n_output);
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "NNSDK IO count does not match LiteRT");
  }

  v2_inputs_.assign(v2_io_num_.n_input, {});
  input_attr_sizes_.assign(v2_io_num_.n_input, 0);
  output_attr_sizes_.assign(v2_io_num_.n_output, 0);
  for (uint32_t i = 0; i < v2_io_num_.n_input; ++i) {
    amlnn_tensor_attr input_attr;
    memset(&input_attr, 0, sizeof(input_attr));
    input_attr.index = i;
    if (aml_nn->nnsdk2_func_ptr.query(ctx, AMLNN_QUERY_INPUT_ATTR, &input_attr,
                                      sizeof(input_attr)) != AMLNN_SUCCESS) {
      LITERT_LOG(LITERT_ERROR, "amlnn_query INPUT_ATTR[%u] fail", i);
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "amlnn_query INPUT_ATTR fail");
    }
    LITERT_LOG(LITERT_VERBOSE,
               "[AML Dispatch] NNSDK2 input[%u] name=%s size=%u", i,
               input_attr.name, input_attr.size);
    input_attr_sizes_[i] = input_attr.size;
  }

  for (uint32_t i = 0; i < v2_io_num_.n_output; ++i) {
    amlnn_tensor_attr output_attr;
    memset(&output_attr, 0, sizeof(output_attr));
    output_attr.index = i;
    if (aml_nn->nnsdk2_func_ptr.query(ctx, AMLNN_QUERY_OUTPUT_ATTR,
                                      &output_attr,
                                      sizeof(output_attr)) != AMLNN_SUCCESS) {
      LITERT_LOG(LITERT_ERROR, "amlnn_query OUTPUT_ATTR[%u] fail", i);
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "amlnn_query OUTPUT_ATTR fail");
    }
    LITERT_LOG(LITERT_VERBOSE,
               "[AML Dispatch] NNSDK2 output[%u] name=%s size=%u", i,
               output_attr.name, output_attr.size);
    output_attr_sizes_[i] = output_attr.size;
  }

  return {};
}

Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetInputRequirements(
    int input_index, const LiteRtRankedTensorType& tensor_type) {
  (void)input_index;
  auto buffer_size = HostTensorByteSize(tensor_type);
  if (!buffer_size) {
    return Unexpected(buffer_size.Error());
  }
  return GetTensorBufferRequirements(
      device_context_.runtime_context(), tensor_type, *buffer_size,
      InvocationDmaBufAvailable(runtime_));
}

Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetOutputRequirements(
    int output_index, const LiteRtRankedTensorType& tensor_type) {
  (void)output_index;
  auto buffer_size = HostTensorByteSize(tensor_type);
  if (!buffer_size) {
    return Unexpected(buffer_size.Error());
  }
  return GetTensorBufferRequirements(
      device_context_.runtime_context(), tensor_type, *buffer_size,
      InvocationDmaBufAvailable(runtime_));
}

Expected<void> LiteRtDispatchInvocationContextT::AttachInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (graph_input_index < 0 ||
      static_cast<size_t>(graph_input_index) >= input_buffer_handles_.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid graph_input_index");
  }

  if (auto status = AttachInputBuffer(tensor_buffer_handle, graph_input_index);
      !status) {
    return Unexpected(status.Error());
  }
  input_buffer_handles_[graph_input_index] = tensor_buffer_handle;
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::AttachOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (graph_output_index < 0 || static_cast<size_t>(graph_output_index) >=
                                    output_buffer_handles_.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid graph_output_index");
  }

  if (auto status =
          AttachOutputBuffer(tensor_buffer_handle, graph_output_index);
      !status) {
    return Unexpected(status.Error());
  }
  output_buffer_handles_[graph_output_index] = tensor_buffer_handle;
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::DetachInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  (void)tensor_buffer_handle;
  if (graph_input_index < 0 ||
      static_cast<size_t>(graph_input_index) >= input_buffer_handles_.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid graph_input_index in DetachInput");
  }
  input_buffer_handles_[graph_input_index] = kInvalidTensorBufferHandle;
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::DetachOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  (void)tensor_buffer_handle;
  if (graph_output_index < 0 ||
      static_cast<size_t>(graph_output_index) >=
          output_buffer_handles_.size() ||
      static_cast<size_t>(graph_output_index) >= output_buffer_sizes_.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid graph_output_index in DetachOutput");
  }
  output_buffer_handles_[graph_output_index] = kInvalidTensorBufferHandle;
  output_buffer_ptr_[graph_output_index] = nullptr;
  output_buffer_sizes_[graph_output_index] = 0;
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::AttachInputBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle, int graph_index) {
  LITERT_LOG(LITERT_DEBUG,
             "LiteRtDispatchInvocationContextT::AttachInputBuffer");
  auto tensor_buffer = device_context_.GetTensorBuffer(tensor_buffer_handle);
  if (!tensor_buffer) {
    return Unexpected(tensor_buffer.Error());
  }

  LiteRtTensorBufferType tensor_buffer_type;
  if (auto status = device_context_.runtime_context()->get_tensor_buffer_type(
          *tensor_buffer, &tensor_buffer_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer type");
  }
  size_t tensor_buffer_size;
  if (auto status = device_context_.runtime_context()->get_tensor_buffer_size(
          *tensor_buffer, &tensor_buffer_size);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer size");
  }
  LiteRtRankedTensorType tensor_type;
  if (auto status =
          device_context_.runtime_context()->get_tensor_buffer_tensor_type(
              *tensor_buffer, &tensor_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer's type");
  }

  if (tensor_type.layout.has_strides) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Tensor strides are not supported");
  }

  // The host-memory fetch is a validity probe for attach; the actual address
  // is re-taken from the lock in ExecuteModel.
  void* buffer_host_addr = nullptr;

  switch (tensor_buffer_type) {
    case kLiteRtTensorBufferTypeHostMemory:
      if (auto status =
              device_context_.runtime_context()->get_tensor_buffer_host_memory(
                  *tensor_buffer, &buffer_host_addr);
          status != kLiteRtStatusOk) {
        return Unexpected(status, "Failed to get host memory buffer");
      }
      if (buffer_host_addr == nullptr) {
        return Unexpected(kLiteRtStatusErrorInvalidArgument,
                          "Host memory pointer is null");
      }
      break;

    case kAmlogicDmaTensorBufferType: {
      auto dma_buffer =
          ResolveAmlogicDmaBuffer(device_context_, *tensor_buffer);
      if (!dma_buffer) {
        return Unexpected(dma_buffer.Error());
      }
      buffer_host_addr = (*dma_buffer)->mapped_addr;
      break;
    }

    case kLiteRtTensorBufferTypeFastRpc:
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "FastRPC tensor buffers are not supported by AML");

    case kLiteRtTensorBufferTypeDmaBuf:
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "DMA-BUF tensor buffers are not supported by AML");

    default:
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Unsupported tensor buffer type");
  }

  if (static_cast<size_t>(graph_index) >= input_attr_sizes_.size() ||
      tensor_buffer_size < input_attr_sizes_[graph_index]) {
    LITERT_LOG(LITERT_ERROR, "input[%d] size %zu != nnsdk %u", graph_index,
               tensor_buffer_size,
               static_cast<size_t>(graph_index) < input_attr_sizes_.size()
                   ? input_attr_sizes_[graph_index]
                   : 0);
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "LiteRT input size does not match NNSDK");
  }
  if (graph_index < 0 ||
      static_cast<size_t>(graph_index) >= v2_inputs_.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid NNSDK2 input index");
  }
  v2_inputs_[graph_index].index = static_cast<uint32_t>(graph_index);
  v2_inputs_[graph_index].buf = buffer_host_addr;
  v2_inputs_[graph_index].size = static_cast<uint32_t>(tensor_buffer_size);
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::AttachOutputBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle, int graph_index) {
  LITERT_LOG(LITERT_DEBUG,
             "LiteRtDispatchInvocationContextT::AttachOutputBuffer");
  auto tensor_buffer = device_context_.GetTensorBuffer(tensor_buffer_handle);
  if (!tensor_buffer) {
    return Unexpected(tensor_buffer.Error());
  }
  LiteRtTensorBufferType tensor_buffer_type;
  if (auto status = device_context_.runtime_context()->get_tensor_buffer_type(
          *tensor_buffer, &tensor_buffer_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer type");
  }
  size_t tensor_buffer_size;
  if (auto status = device_context_.runtime_context()->get_tensor_buffer_size(
          *tensor_buffer, &tensor_buffer_size);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer size");
  }
  LiteRtRankedTensorType tensor_type;
  if (auto status =
          device_context_.runtime_context()->get_tensor_buffer_tensor_type(
              *tensor_buffer, &tensor_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer's type");
  }

  if (tensor_type.layout.has_strides) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Tensor strides are not supported");
  }

  // The host-memory fetch is a validity probe for attach; the actual address
  // is re-taken from the lock in ExecuteModel.
  void* buffer_host_addr = nullptr;

  switch (tensor_buffer_type) {
    case kLiteRtTensorBufferTypeHostMemory:
      if (auto status =
              device_context_.runtime_context()->get_tensor_buffer_host_memory(
                  *tensor_buffer, &buffer_host_addr);
          status != kLiteRtStatusOk) {
        return Unexpected(status, "Failed to get host memory buffer");
      }
      if (buffer_host_addr == nullptr) {
        return Unexpected(kLiteRtStatusErrorInvalidArgument,
                          "Host memory pointer is null");
      }
      break;

    case kAmlogicDmaTensorBufferType: {
      auto dma_buffer =
          ResolveAmlogicDmaBuffer(device_context_, *tensor_buffer);
      if (!dma_buffer) {
        return Unexpected(dma_buffer.Error());
      }
      buffer_host_addr = (*dma_buffer)->mapped_addr;
      break;
    }

    case kLiteRtTensorBufferTypeFastRpc:
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "FastRPC tensor buffers are not supported by AML");

    case kLiteRtTensorBufferTypeDmaBuf:
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "DMA-BUF tensor buffers are not supported by AML");

    default:
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Unsupported tensor buffer type");
  }

  if (graph_index < 0 ||
      static_cast<size_t>(graph_index) >= output_buffer_ptr_.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid graph_output_index in AttachOutputBuffer");
  }
  if (static_cast<size_t>(graph_index) >= output_attr_sizes_.size() ||
      tensor_buffer_size < output_attr_sizes_[graph_index]) {
    LITERT_LOG(LITERT_ERROR, "output[%d] size %zu != nnsdk %u", graph_index,
               tensor_buffer_size,
               static_cast<size_t>(graph_index) < output_attr_sizes_.size()
                   ? output_attr_sizes_[graph_index]
                   : 0);
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "LiteRT output size does not match NNSDK");
  }
  output_buffer_ptr_[graph_index] = buffer_host_addr;
  output_buffer_sizes_[graph_index] = tensor_buffer_size;
  return {};
}

Expected<LiteRtTensorBufferType>
LiteRtDispatchInvocationContextT::GetAttachedBufferType(
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  auto tensor_buffer = device_context_.GetTensorBuffer(tensor_buffer_handle);
  if (!tensor_buffer) {
    return Unexpected(tensor_buffer.Error());
  }
  LiteRtTensorBufferType tensor_buffer_type;
  if (auto status = device_context_.runtime_context()->get_tensor_buffer_type(
          *tensor_buffer, &tensor_buffer_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer type");
  }
  return tensor_buffer_type;
}

Expected<void> LiteRtDispatchInvocationContextT::ExecuteHostMemoryModel() {
  aml_nnsdk::AML_NN* aml_nn = &runtime_->aml_nn;
  void* ctx = aml_nn->qcontext;

  struct TensorBufferLock {
    const LiteRtRuntimeContext* runtime_context = nullptr;
    LiteRtTensorBuffer buffer = nullptr;
    ~TensorBufferLock() {
      if (buffer != nullptr && runtime_context != nullptr) {
        runtime_context->unlock_tensor_buffer(buffer);
      }
    }
  };
  std::vector<TensorBufferLock> input_locks(input_buffer_handles_.size());
  std::vector<TensorBufferLock> output_locks(output_buffer_handles_.size());
  for (size_t i = 0; i < input_buffer_handles_.size(); ++i) {
    if (input_buffer_handles_[i] == kInvalidTensorBufferHandle) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Input buffer is not attached");
    }
    auto tensor_buffer =
        device_context_.GetTensorBuffer(input_buffer_handles_[i]);
    if (!tensor_buffer) {
      return Unexpected(tensor_buffer.Error());
    }
    void* addr = nullptr;
    if (device_context_.runtime_context()->lock_tensor_buffer(
            *tensor_buffer, &addr, kLiteRtTensorBufferLockModeRead) !=
            kLiteRtStatusOk ||
        addr == nullptr) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Failed to lock input tensor buffer");
    }
    input_locks[i].runtime_context = device_context_.runtime_context();
    input_locks[i].buffer = *tensor_buffer;
    v2_inputs_[i].index = static_cast<uint32_t>(i);
    v2_inputs_[i].buf = addr;
    v2_inputs_[i].size = input_attr_sizes_[i];
  }
  for (size_t i = 0; i < output_buffer_handles_.size(); ++i) {
    if (output_buffer_handles_[i] == kInvalidTensorBufferHandle) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Output buffer is not attached");
    }
    auto tensor_buffer =
        device_context_.GetTensorBuffer(output_buffer_handles_[i]);
    if (!tensor_buffer) {
      return Unexpected(tensor_buffer.Error());
    }
    void* addr = nullptr;
    if (device_context_.runtime_context()->lock_tensor_buffer(
            *tensor_buffer, &addr, kLiteRtTensorBufferLockModeWrite) !=
            kLiteRtStatusOk ||
        addr == nullptr) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Failed to lock output tensor buffer");
    }
    output_locks[i].runtime_context = device_context_.runtime_context();
    output_locks[i].buffer = *tensor_buffer;
    output_buffer_ptr_[i] = addr;
  }

  const int set_ret = aml_nn->nnsdk2_func_ptr.inputs_set(
      ctx, v2_io_num_.n_input, v2_inputs_.data());
  if (set_ret < 0) {
    LITERT_LOG(LITERT_ERROR, "amlnn_inputs_set fail, ret=%d", set_ret);
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "amlnn_inputs_set fail");
  }

  const int run_ret = aml_nn->nnsdk2_func_ptr.run(ctx, nullptr);
  if (run_ret < 0) {
    LITERT_LOG(LITERT_ERROR, "amlnn_run fail, ret=%d", run_ret);
    return Unexpected(kLiteRtStatusErrorRuntimeFailure, "amlnn_run fail");
  }

  std::vector<amlnn_output> outputs(v2_io_num_.n_output);
  for (uint32_t i = 0; i < v2_io_num_.n_output; ++i) {
    memset(&outputs[i], 0, sizeof(amlnn_output));
    outputs[i].index = i;
    outputs[i].is_float = 0;
  }

  const int get_ret = aml_nn->nnsdk2_func_ptr.outputs_get(
      ctx, v2_io_num_.n_output, outputs.data());
  if (get_ret < 0) {
    LITERT_LOG(LITERT_ERROR, "amlnn_outputs_get fail, ret=%d", get_ret);
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "amlnn_outputs_get fail");
  }

  if (outputs.size() != output_buffer_ptr_.size()) {
    LITERT_LOG(LITERT_ERROR,
               "NNSDK2 output count %zu != LiteRT output count %zu",
               outputs.size(), output_buffer_ptr_.size());
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "NNSDK2 output count mismatch");
  }

  for (size_t i = 0; i < output_buffer_ptr_.size(); ++i) {
    if (outputs[i].buf == nullptr || output_buffer_ptr_[i] == nullptr) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "NNSDK2 or LiteRT output buffer is null");
    }
    const size_t npu_bytes = static_cast<size_t>(outputs[i].size);
    if (output_buffer_sizes_[i] < npu_bytes ||
        npu_bytes != output_attr_sizes_[i]) {
      LITERT_LOG(LITERT_ERROR,
                 "output[%zu] size mismatch npu=%zu buffer=%zu attr=%u", i,
                 npu_bytes, output_buffer_sizes_[i], output_attr_sizes_[i]);
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "NNSDK output size does not match LiteRT");
    }
    memcpy(output_buffer_ptr_[i], outputs[i].buf, npu_bytes);
  }

  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::ExecuteDmaBufModel() {
  aml_nnsdk::AML_NN* aml_nn = &runtime_->aml_nn;
  void* ctx = aml_nn->qcontext;
  if (!aml_nnsdk::DmaBufBindSymbolsAvailable(aml_nn)) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "NNSDK DMA-BUF bind symbols are unavailable");
  }

  auto unbind = [&]() -> Expected<void> {
    const int unbind_ret = aml_nn->nnsdk2_func_ptr.unbind_dma_mem(ctx);
    if (unbind_ret < 0) {
      LITERT_LOG(LITERT_ERROR, "amlnn_unbind_dma_mem fail, ret=%d", unbind_ret);
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "amlnn_unbind_dma_mem fail");
    }
    return {};
  };

  // Unbind after a bind/run failure. Surface unbind failure so the caller
  // does not treat still-bound DMA buffers as released.
  auto fail_after_unbind = [&](Expected<void> status) -> Expected<void> {
    if (auto unbind_status = unbind(); !unbind_status) {
      return unbind_status;
    }
    return status;
  };

  auto bind_one = [&](LiteRtTensorBufferHandle handle, uint32_t index,
                      amlnn_ext_io_type io_type) -> Expected<void> {
    auto tensor_buffer = device_context_.GetTensorBuffer(handle);
    if (!tensor_buffer) {
      return Unexpected(tensor_buffer.Error());
    }
    auto dma_buffer = ResolveAmlogicDmaBuffer(device_context_, *tensor_buffer);
    if (!dma_buffer) {
      return Unexpected(dma_buffer.Error());
    }
    if (auto status = SyncAmlogicDmaTensorBuffer(
            *dma_buffer, /*start=*/true, /*read=*/true, /*write=*/true);
        status != kLiteRtStatusOk) {
      return Unexpected(status, "Failed to start DMA-BUF CPU sync");
    }
    if (auto status = SyncAmlogicDmaTensorBuffer(
            *dma_buffer, /*start=*/false, /*read=*/true, /*write=*/true);
        status != kLiteRtStatusOk) {
      return Unexpected(status, "Failed to end DMA-BUF CPU sync");
    }

    amlnn_dma_memory dma_memory;
    memset(&dma_memory, 0, sizeof(dma_memory));
    dma_memory.index = index;
    dma_memory.size = static_cast<int64_t>((*dma_buffer)->size);
    dma_memory.fd = (*dma_buffer)->fd;

    amlnn_dma_config dma_config;
    memset(&dma_config, 0, sizeof(dma_config));
    dma_config.cacheable = 1;
    dma_config.access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
    dma_config.buffer_type = AMLNN_EXT_BUFFER_DMA_BUF;
    dma_config.io_type = io_type;

    const int bind_ret =
        aml_nn->nnsdk2_func_ptr.bind_dma_mem(ctx, &dma_memory, &dma_config);
    if (bind_ret != AMLNN_SUCCESS) {
      LITERT_LOG(LITERT_ERROR,
                 "amlnn_bind_dma_mem fail index=%u io=%d ret=%d", index,
                 static_cast<int>(io_type), bind_ret);
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "amlnn_bind_dma_mem fail");
    }
    return {};
  };

  for (size_t i = 0; i < input_buffer_handles_.size(); ++i) {
    if (input_buffer_handles_[i] == kInvalidTensorBufferHandle) {
      return fail_after_unbind(Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                          "Input buffer is not attached"));
    }
    if (auto status = bind_one(input_buffer_handles_[i],
                               static_cast<uint32_t>(i), AMLNN_EXT_IO_INPUT);
        !status) {
      return fail_after_unbind(status);
    }
  }
  for (size_t i = 0; i < output_buffer_handles_.size(); ++i) {
    if (output_buffer_handles_[i] == kInvalidTensorBufferHandle) {
      return fail_after_unbind(Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                          "Output buffer is not attached"));
    }
    if (auto status = bind_one(output_buffer_handles_[i],
                               static_cast<uint32_t>(i), AMLNN_EXT_IO_OUTPUT);
        !status) {
      return fail_after_unbind(status);
    }
  }

  const int run_ret = aml_nn->nnsdk2_func_ptr.run(ctx, nullptr);
  auto unbind_status = unbind();
  if (run_ret < 0) {
    LITERT_LOG(LITERT_ERROR, "amlnn_run fail, ret=%d", run_ret);
    if (!unbind_status) {
      return unbind_status;
    }
    return Unexpected(kLiteRtStatusErrorRuntimeFailure, "amlnn_run fail");
  }
  if (!unbind_status) {
    return unbind_status;
  }

  for (size_t i = 0; i < output_buffer_handles_.size(); ++i) {
    auto tensor_buffer =
        device_context_.GetTensorBuffer(output_buffer_handles_[i]);
    if (!tensor_buffer) {
      return Unexpected(tensor_buffer.Error());
    }
    auto dma_buffer = ResolveAmlogicDmaBuffer(device_context_, *tensor_buffer);
    if (!dma_buffer) {
      return Unexpected(dma_buffer.Error());
    }
    if (auto status = SyncAmlogicDmaTensorBuffer(
            *dma_buffer, /*start=*/true, /*read=*/true, /*write=*/false);
        status != kLiteRtStatusOk) {
      return Unexpected(status, "Failed to sync DMA-BUF output");
    }
    if (auto status = SyncAmlogicDmaTensorBuffer(
            *dma_buffer, /*start=*/false, /*read=*/true, /*write=*/false);
        status != kLiteRtStatusOk) {
      return Unexpected(status, "Failed to finish DMA-BUF output sync");
    }
    output_buffer_ptr_[i] = (*dma_buffer)->mapped_addr;
    output_buffer_sizes_[i] = (*dma_buffer)->size;
  }
  return {};
}

Expected<void> LiteRtDispatchInvocationContextT::ExecuteModel() {
  aml_nnsdk::AML_NN* aml_nn = &runtime_->aml_nn;
  void* ctx = aml_nn->qcontext;

  // The active-subgraph cursor is state of the shared qcontext; hold the
  // runtime lock across select -> bind/set -> run -> unbind/get so a
  // concurrent partition cannot switch it underneath this invocation.
  std::lock_guard<std::mutex> invoke_lock(runtime_->invoke_mutex);

  // Ensure the active subgraph matches this partition before set/run/get.
  if (aml_nnsdk::Nnsdk2SelectSubgraphIfNeeded(aml_nn, ctx, subgraph_idx_,
                                              runtime_->subgraph_num) < 0) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "amlnn_select_subgraph fail");
  }

  if (v2_io_num_.n_input != input_buffer_handles_.size() ||
      v2_io_num_.n_output != output_buffer_handles_.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "NNSDK IO count does not match LiteRT");
  }

  bool saw_host = false;
  bool saw_dma = false;
  auto classify = [&](LiteRtTensorBufferHandle handle) -> Expected<void> {
    if (handle == kInvalidTensorBufferHandle) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Tensor buffer is not attached");
    }
    auto type = GetAttachedBufferType(handle);
    if (!type) {
      return Unexpected(type.Error());
    }
    if (*type == kLiteRtTensorBufferTypeHostMemory) {
      saw_host = true;
      return {};
    }
    if (*type == kAmlogicDmaTensorBufferType) {
      saw_dma = true;
      return {};
    }
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Unsupported tensor buffer type");
  };
  for (LiteRtTensorBufferHandle handle : input_buffer_handles_) {
    if (auto status = classify(handle); !status) {
      return status;
    }
  }
  for (LiteRtTensorBufferHandle handle : output_buffer_handles_) {
    if (auto status = classify(handle); !status) {
      return status;
    }
  }
  if (saw_host && saw_dma) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Mixed HostMemory and Amlogic DMA buffers are not "
                      "supported in one invocation");
  }
  if (saw_dma) {
    LITERT_LOG(LITERT_DEBUG,
               "[AML] Execute DMA-BUF path subgraph=%d inputs=%zu outputs=%zu",
               subgraph_idx_, input_buffer_handles_.size(),
               output_buffer_handles_.size());
    return ExecuteDmaBufModel();
  }
  LITERT_LOG(LITERT_DEBUG,
             "[AML] Execute HostMemory path subgraph=%d inputs=%zu outputs=%zu",
             subgraph_idx_, input_buffer_handles_.size(),
             output_buffer_handles_.size());
  return ExecuteHostMemoryModel();
}

Expected<void> LiteRtDispatchInvocationContextT::Execute() {
  LITERT_LOG(LITERT_DEBUG, "InvocationContext Execute");
  if (runtime_ == nullptr || runtime_->aml_nn.qcontext == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AML NPU context is not initialized");
  }
  if (output_buffer_ptr_.size() != output_buffer_sizes_.size()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Output buffer metadata mismatch");
  }

  return ExecuteModel();
}
