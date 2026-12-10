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

#include "litert/vendors/amlogic/dispatch/litert_dispatch_device_context.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/amlogic/core/nnsdk_func.h"
#include "litert/vendors/c/litert_dispatch.h"

using litert::Expected;
using litert::Unexpected;

AdlaRuntime::~AdlaRuntime() {
  // Serialize against in-flight select/run sequences (the same contract that
  // already protects amlnn_destroy).
  std::lock_guard<std::mutex> invoke_lock(invoke_mutex);
  const aml_nnsdk::NNSDK2_FUNC_PTR& func = aml_nn.nnsdk2_func_ptr;
  // Release DMA output bindings before destroying the qcontext: unbind is
  // context-wide, and freeing bound memory is not documented as safe.
  if (aml_nn.qcontext != nullptr && !output_dma_by_subgraph_.empty() &&
      func.unbind_dma_mem != nullptr) {
    func.unbind_dma_mem(aml_nn.qcontext);
  }
  for (auto& entry : output_dma_by_subgraph_) {
    if (aml_nn.qcontext == nullptr || func.free_dma_mem == nullptr) {
      break;
    }
    for (auto& mem : entry.second.mems) {
      func.free_dma_mem(aml_nn.qcontext, &mem, &entry.second.config);
    }
  }
  output_dma_by_subgraph_.clear();
  if (aml_nn.qcontext != nullptr && aml_nn.nnsdk2_func_ptr.destroy != nullptr) {
    LITERT_LOG(LITERT_DEBUG, "[AML Dispatch] amlnn_destroy (shared runtime)");
    aml_nn.nnsdk2_func_ptr.destroy(aml_nn.qcontext);
    aml_nn.qcontext = nullptr;
  }
  if (aml_nn.available) {
    aml_nnsdk::ReleaseNnsdk();
  }
}

bool AdlaRuntime::AllocOutputDma(
    uint32_t subgraph_idx, const std::vector<uint32_t>& sizes_with_stride) {
  const aml_nnsdk::NNSDK2_FUNC_PTR& func = aml_nn.nnsdk2_func_ptr;
  if (aml_nn.qcontext == nullptr || sizes_with_stride.empty() ||
      func.alloc_dma_mem == nullptr || func.bind_dma_mem == nullptr ||
      func.unbind_dma_mem == nullptr || func.free_dma_mem == nullptr) {
    return false;
  }
  // One group per subgraph lives as long as the qcontext: when the same
  // runtime is bound again (new invocation context on the same partition),
  // reuse the existing allocation instead of leaking it.
  if (output_dma_by_subgraph_.count(subgraph_idx) != 0) {
    return true;
  }

  OutputDmaGroup group;
  memset(&group.config, 0, sizeof(group.config));
  // Follow the NNSDK sample: cacheable, cpu read-write, SDK-allocated
  // virtual addresses, bound as outputs.
  group.config.cacheable = 1;
  group.config.access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
  group.config.buffer_type = AMLNN_EXT_BUFFER_VIRTUAL_ADDR;
  group.config.io_type = AMLNN_EXT_IO_OUTPUT;

  group.mems.resize(sizes_with_stride.size());
  for (size_t i = 0; i < sizes_with_stride.size(); ++i) {
    amlnn_dma_memory& mem = group.mems[i];
    memset(&mem, 0, sizeof(mem));
    mem.index = static_cast<uint32_t>(i);
    mem.size = sizes_with_stride[i];
    if (func.alloc_dma_mem(aml_nn.qcontext, &mem, &group.config) !=
        AMLNN_SUCCESS) {
      LITERT_LOG(LITERT_DEBUG,
                 "[AML Dispatch] amlnn_alloc_dma_mem fail subgraph=%u out=%zu",
                 subgraph_idx, i);
      for (size_t j = 0; j < i; ++j) {
        func.free_dma_mem(aml_nn.qcontext, &group.mems[j], &group.config);
      }
      return false;
    }
  }

  output_dma_by_subgraph_.emplace(subgraph_idx, std::move(group));
  LITERT_LOG(LITERT_DEBUG,
             "[AML Dispatch] DMA outputs ready subgraph=%u count=%zu",
             subgraph_idx, sizes_with_stride.size());
  return true;
}

bool AdlaRuntime::BindOutputDma(uint32_t subgraph_idx) {
  const aml_nnsdk::NNSDK2_FUNC_PTR& func = aml_nn.nnsdk2_func_ptr;
  auto iter = output_dma_by_subgraph_.find(subgraph_idx);
  if (iter == output_dma_by_subgraph_.end() || aml_nn.qcontext == nullptr ||
      func.bind_dma_mem == nullptr || func.unbind_dma_mem == nullptr) {
    return false;
  }
  OutputDmaGroup& group = iter->second;

  // Rebind on every run: the SDK does not document binding persistence across
  // amlnn_select_subgraph, and unbind is context-wide.
  if (func.unbind_dma_mem(aml_nn.qcontext) != AMLNN_SUCCESS) {
    LITERT_LOG(LITERT_DEBUG, "[AML Dispatch] amlnn_unbind_dma_mem fail");
    output_dma_by_subgraph_.erase(iter);
    return false;
  }
  for (size_t i = 0; i < group.mems.size(); ++i) {
    if (func.bind_dma_mem(aml_nn.qcontext, &group.mems[i], &group.config) !=
        AMLNN_SUCCESS) {
      LITERT_LOG(LITERT_DEBUG,
                 "[AML Dispatch] amlnn_bind_dma_mem fail subgraph=%u out=%zu",
                 subgraph_idx, i);
      func.unbind_dma_mem(aml_nn.qcontext);  // Clear partial bindings.
      output_dma_by_subgraph_.erase(iter);
      return false;
    }
    if (group.mems[i].viraddr == nullptr) {
      LITERT_LOG(LITERT_DEBUG,
                 "[AML Dispatch] dma output %zu has no viraddr (subgraph=%u)",
                 i, subgraph_idx);
      func.unbind_dma_mem(aml_nn.qcontext);
      output_dma_by_subgraph_.erase(iter);
      return false;
    }
  }
  return true;
}

LiteRtDispatchDeviceContextT::~LiteRtDispatchDeviceContextT() = default;

Expected<LiteRtDispatchDeviceContextT::Ptr>
LiteRtDispatchDeviceContextT::Create(
    const LiteRtRuntimeContext* runtime_context) {
  LITERT_LOG(LITERT_DEBUG, "[AML] LiteRtDispatchDeviceContextT Enter");
  if (runtime_context == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Runtime context is required");
  }
  auto context = Ptr(new LiteRtDispatchDeviceContextT());
  context->runtime_context_ = runtime_context;
  return context;
}

Expected<std::shared_ptr<AdlaRuntime>>
LiteRtDispatchDeviceContextT::GetOrLoadAdlaRuntime(
    const LiteRtMemBuffer* exec_bytecode_buffer) {
  if (exec_bytecode_buffer == nullptr ||
      exec_bytecode_buffer->base_addr == nullptr ||
      exec_bytecode_buffer->size == 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "ADLA bytecode is empty");
  }
  const uint8_t* bytecode_data =
      static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr) +
      exec_bytecode_buffer->offset;
  const AdlaRuntimeKey key(bytecode_data, exec_bytecode_buffer->size);

  // Load under the cache mutex: creation is once per model, so the lost
  // concurrency is irrelevant while it keeps single-init semantics trivial.
  std::lock_guard<std::mutex> cache_lock(adla_runtime_cache_mutex_);
  auto cached = adla_runtime_cache_.find(key);
  if (cached != adla_runtime_cache_.end()) {
    LITERT_LOG(LITERT_DEBUG,
               "[AML Dispatch] Reusing shared ADLA runtime %p subgraph_num=%d",
               cached->second.get(), cached->second->subgraph_num);
    return cached->second;
  }

  auto runtime = std::make_shared<AdlaRuntime>();
  runtime->adla_bin.assign(bytecode_data,
                           bytecode_data + exec_bytecode_buffer->size);
  runtime->adla_bin_size = exec_bytecode_buffer->size;
  runtime->aml_nn = aml_nnsdk::CreateAmlNn();
  if (!aml_nnsdk::IsNnsdk2Available(&runtime->aml_nn)) {
    LITERT_LOG(LITERT_ERROR, "NNSDK2 symbols not available");
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "NNSDK2 required but not available");
  }

  amlnn_init_config init_config;
  memset(&init_config, 0, sizeof(init_config));
  init_config.backend_type = AMLNN_BACKEND_ADLA_NPU;

  void* ctx = nullptr;
  const int ret = runtime->aml_nn.nnsdk2_func_ptr.init(
      &ctx, runtime->adla_bin.data(),
      static_cast<uint32_t>(runtime->adla_bin_size), &init_config);
  if (ret < 0 || ctx == nullptr) {
    LITERT_LOG(LITERT_ERROR, "amlnn_init fail from memory, size=%zu, ret=%d",
               runtime->adla_bin_size, ret);
    return Unexpected(kLiteRtStatusErrorRuntimeFailure, "amlnn_init fail");
  }
  runtime->aml_nn.qcontext = ctx;

  if (aml_nnsdk::Nnsdk2QuerySubgraphNum(&runtime->aml_nn, ctx,
                                        &runtime->subgraph_num) < 0) {
    LITERT_LOG(LITERT_ERROR, "[AML Dispatch] query subgraph num fail");
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AMLNN_QUERY_SUBGRAPH_NUM fail");
  }
  LITERT_LOG(LITERT_DEBUG,
             "[AML Dispatch] Loaded shared ADLA runtime %p size=%zu "
             "subgraph_num=%d",
             runtime.get(), runtime->adla_bin_size, runtime->subgraph_num);

  // On any failure above the local shared_ptr runs ~AdlaRuntime, which
  // destroys the qcontext (if any) and drops the libnnsdk.so reference.
  adla_runtime_cache_.emplace(key, runtime);
  return runtime;
}

Expected<LiteRtTensorBuffer> LiteRtDispatchDeviceContextT::GetTensorBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_LOG(LITERT_DEBUG, "[AML] GetTensorBuffer Enter");
  auto registry_entry = tensor_buffer_registry_.Get(tensor_buffer_handle);
  if (!registry_entry) {
    return Unexpected(registry_entry.Error());
  }

  return (*registry_entry)->tensor_buffer;
}

Expected<LiteRtTensorBufferHandle>
LiteRtDispatchDeviceContextT::RegisterTensorBuffer(
    LiteRtTensorBuffer tensor_buffer) {
  LITERT_LOG(LITERT_DEBUG, "Registering tensor buffer %p", tensor_buffer);
  LiteRtTensorBufferType tensor_buffer_type;
  if (auto status = runtime_context_->get_tensor_buffer_type(
          tensor_buffer, &tensor_buffer_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer type");
  }
  LiteRtRankedTensorType tensor_type;
  if (auto status = runtime_context_->get_tensor_buffer_tensor_type(
          tensor_buffer, &tensor_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer's type");
  }

  if (tensor_type.layout.has_strides) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Tensor strides are not supported");
  }

  // The host-memory fetch is a validity probe: an unreadable/null host
  // pointer must fail here, before the handle is registered.
  void* buffer_host_addr = nullptr;

  switch (tensor_buffer_type) {
    case kLiteRtTensorBufferTypeHostMemory:
      if (auto status = runtime_context_->get_tensor_buffer_host_memory(
              tensor_buffer, &buffer_host_addr);
          status != kLiteRtStatusOk) {
        return Unexpected(status, "Failed to get host memory buffer");
      }
      break;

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

  return tensor_buffer_registry_.Register(
      TensorBufferRegistryEntry(tensor_buffer));
}

litert::Expected<void> LiteRtDispatchDeviceContextT::UnregisterTensorBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_ASSIGN_OR_RETURN(auto tensor_buffer,
                          GetTensorBuffer(tensor_buffer_handle));
  LITERT_LOG(LITERT_DEBUG, "Unregistering tensor buffer %p", tensor_buffer);
  LITERT_RETURN_IF_ERROR(
      tensor_buffer_registry_.Unregister(tensor_buffer_handle));
  return {};
}
