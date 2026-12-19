// Copyright 2024 Google LLC.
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

#include "litert/vendors/qualcomm/dispatch/litert_dispatch_device_context.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "HTP/QnnHtpMem.h"  // from @qairt
#include "QnnCommon.h"  // from @qairt
#include "QnnContext.h"  // from @qairt
#include "QnnMem.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/qualcomm/common.h"
#include "litert/vendors/qualcomm/core/backends/backend_utils.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/context_config_builder.h"
#include "litert/vendors/qualcomm/qnn_manager.h"

#if LITERT_HAS_AHWB_SUPPORT
#include <dlfcn.h>
#endif  // LITERT_HAS_AHWB_SUPPORT

using litert::Expected;
using litert::Unexpected;
using litert::qnn::QnnManager;

namespace {

#if LITERT_HAS_AHWB_SUPPORT
// Stable Android cutils native_handle_t ABI used by
// AHardwareBuffer_getNativeHandle() in libnativewindow.so.
struct LiteRtNativeHandle {
  int version;
  int num_fds;
  int num_ints;
  int data[1];
};

using AhwbGetNativeHandleFn =
    const LiteRtNativeHandle* (*)(const AHardwareBuffer*);

AhwbGetNativeHandleFn GetAhwbNativeHandleFn() {
  static AhwbGetNativeHandleFn fn = []() -> AhwbGetNativeHandleFn {
    void* lib = dlopen("libnativewindow.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return nullptr;
    return reinterpret_cast<AhwbGetNativeHandleFn>(
        dlsym(lib, "AHardwareBuffer_getNativeHandle"));
  }();
  return fn;
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
const LiteRtNativeHandle* CallGetAhwbNativeHandle(const AHardwareBuffer* ahwb) {
  auto fn = GetAhwbNativeHandleFn();
  if (fn == nullptr) {
    return nullptr;
  }
  return fn(ahwb);
}
#endif  // LITERT_HAS_AHWB_SUPPORT

::qnn::ContextConfigs BuildDispatchContextConfigs(
    const ::qnn::Options& options, std::vector<std::string> enable_graphs) {
  ::qnn::ContextConfigsBuilder builder;
  if (!enable_graphs.empty()) {
    builder.Emplace<::qnn::EnableGraphsConfig>(std::move(enable_graphs));
  }
  if (options.GetBackendType() != ::qnn::BackendType::kHtpBackend) {
    return std::move(builder).Build();
  }
  if (options.GetGraphPriority() != ::qnn::GraphPriority::kDefault) {
    builder.Emplace<::qnn::PriorityConfig>(
        ::qnn::GetGraphPriorityValue(options.GetGraphPriority()));
  }
  if (const uint32_t budget_mb = options.GetHtpFileReadMemoryBudgetMB();
      budget_mb > 0) {
    builder.Emplace<::qnn::HtpFileReadMemoryBudgetConfig>(budget_mb);
  }
  if (options.GetHtpContextInitAcceleration()) {
    builder.Emplace<::qnn::HtpInitAccelerationConfig>(true);
  }
  return std::move(builder).Build();
}

}  // namespace

Expected<LiteRtDispatchDeviceContextT::Ptr>
LiteRtDispatchDeviceContextT::Create(
    const LiteRtRuntimeContext* runtime_context, QnnManager& qnn,
    ::qnn::QnnBackend& qnn_backend) {
  return Ptr(
      new LiteRtDispatchDeviceContextT(runtime_context, qnn, qnn_backend));
}

Expected<void> LiteRtDispatchDeviceContextT::SetExpectedFunctions(
    absl::flat_hash_set<std::string> expected_functions) {
  if (!context_registries_.empty()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Expected functions must be set before any QNN context "
                      "is created");
  }
  expected_functions_ = std::move(expected_functions);
  return {};
}

Expected<LiteRtTensorBuffer> LiteRtDispatchDeviceContextT::GetTensorBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  auto registry_entry = tensor_buffer_registry_.Get(tensor_buffer_handle);
  if (!registry_entry) {
    return Unexpected(registry_entry.Error());
  }

  return (*registry_entry)->tensor_buffer;
}

Expected<Qnn_MemHandle_t> LiteRtDispatchDeviceContextT::GetMemHandle(
    LiteRtTensorBufferHandle tensor_buffer_handle, const Qnn_Tensor_t& tensor,
    Qnn_ContextHandle_t context_handle) {
  auto registry_entry = tensor_buffer_registry_.Get(tensor_buffer_handle);
  if (!registry_entry) {
    return Unexpected(registry_entry.Error());
  }

  if (context_handle == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Missing QNN context handle");
  }

  auto& handles = (*registry_entry)->qnn_mem_handles;
  if (auto it = handles.find(context_handle); it != handles.end()) {
    return it->second;
  }

  LITERT_ASSIGN_OR_RETURN(
      auto qnn_mem_handle,
      RegisterTensorBuffer((*registry_entry)->tensor_buffer, tensor,
                           context_handle));
  handles.emplace(context_handle, qnn_mem_handle);
  return qnn_mem_handle;
}

Expected<Qnn_MemHandle_t> LiteRtDispatchDeviceContextT::RegisterTensorBuffer(
    LiteRtTensorBuffer tensor_buffer, const Qnn_Tensor_t& tensor,
    Qnn_ContextHandle_t context_handle) {
  LITERT_LOG(LITERT_DEBUG, "Registering tensor buffer %p", tensor_buffer);
  if (context_handle == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Missing QNN context handle");
  }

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

  auto element_type =
      static_cast<enum litert::ElementType>(tensor_type.element_type);
  Qnn_DataType_t tensor_data_type;
  if (auto status = LegalizeElementType(element_type, &tensor_data_type);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to legalize datatype");
  }

  uint32_t tensor_rank = tensor_type.layout.rank;
  uint32_t* tensor_dimensions = reinterpret_cast<uint32_t*>(
      const_cast<int32_t*>(tensor_type.layout.dimensions));
  if (tensor_type.layout.has_strides) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Tensor strides are not supported by QNN");
  }

  void* buffer_host_addr;
  int buffer_fd;

  switch (tensor_buffer_type) {
    case kLiteRtTensorBufferTypeFastRpc:
#if LITERT_HAS_FASTRPC_SUPPORT
      if (auto status = runtime_context_->get_tensor_buffer_fast_rpc_buffer(
              tensor_buffer, &buffer_host_addr, &buffer_fd);
          status != kLiteRtStatusOk) {
        return Unexpected(status, "Failed to get FastRPC buffer");
      }
#else
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "FastRPC support is missing on this platform");
#endif  // LRT_HAS_FASTRPC_SUPPORT
      break;

    case kLiteRtTensorBufferTypeDmaBuf:
#if LITERT_HAS_DMABUF_SUPPORT
      if (auto status = runtime_context_->get_tensor_buffer_dma_buf_buffer(
              tensor_buffer, &buffer_host_addr, &buffer_fd);
          status != kLiteRtStatusOk) {
        return Unexpected(status, "Failed to get DMA-BUF buffer");
      }
#else
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "DmaBuf support is missing on this platform");
#endif  // LRT_HAS_DMABUF_SUPPORT
      break;

    case kLiteRtTensorBufferTypeAhwb:
#if LITERT_HAS_AHWB_SUPPORT
    {
      AHardwareBuffer* ahwb = nullptr;
      if (auto status = runtime_context_->get_tensor_buffer_ahwb(
              tensor_buffer, &ahwb);
          status != kLiteRtStatusOk || ahwb == nullptr) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Failed to get AHardwareBuffer");
      }
      const LiteRtNativeHandle* nh = CallGetAhwbNativeHandle(ahwb);
      if (nh == nullptr || nh->num_fds < 1 || nh->data[0] < 0) {
        return Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            "Failed to extract backing DMA-BUF fd from AHardwareBuffer");
      }
      buffer_fd = nh->data[0];
      buffer_host_addr = nullptr;
      break;
    }
#else
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "AHardwareBuffer support is missing on this platform");
#endif  // LITERT_HAS_AHWB_SUPPORT

    default:
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Unsupported tensor buffer type");
  }

  size_t tensor_buffer_offset;
  if (auto status = runtime_context_->get_tensor_buffer_offset(
          tensor_buffer, &tensor_buffer_offset);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to get tensor buffer offset");
  }

  MemHandleCacheKey cache_key{context_handle, buffer_fd, tensor_buffer_offset};
  if (auto cache_it = mem_handle_cache_.find(cache_key);
      cache_it != mem_handle_cache_.end()) {
    ++cache_it->second.ref_count;
    return cache_it->second.handle;
  }

  Qnn_MemDescriptor_t mem_descriptor = {};
  // QNN does not support 0-dimensional tensors.
  std::array<uint32_t, 1> dim{1};
  if (tensor_rank == 0) {
    mem_descriptor.memShape = {1, dim.data(), nullptr};
  } else {
    mem_descriptor.memShape = {tensor_rank, tensor_dimensions, nullptr};
  }
  mem_descriptor.dataType = tensor_data_type;

  QnnMemHtp_Descriptor_t mem_htp_descriptor = {};
  switch (qnn_manager_.GetOptions().GetBackendType()) {
    case ::qnn::BackendType::kGpuBackend:
      // QnnGpu imports the DMA-BUF fd as OpenCL memory; it does not accept
      // QNN_MEM_TYPE_ION (returns QNN_MEM_ERROR_UNSUPPORTED_MEMTYPE, 8005).
      if (tensor_buffer_type != kLiteRtTensorBufferTypeDmaBuf) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "GPU backend only supports DMA-BUF tensor buffers");
      }
      mem_descriptor.memType = QNN_MEM_TYPE_DMA_BUF;
      mem_descriptor.dmaBufInfo =
          Qnn_MemDmaBufInfo_t{buffer_fd, buffer_host_addr};
      break;
    // DSP Backend only supports QNN_MEM_TYPE_ION.
    case ::qnn::BackendType::kDspBackend:
      mem_descriptor.memType = QNN_MEM_TYPE_ION;
      mem_descriptor.ionInfo.fd = buffer_fd;

      break;
    case ::qnn::BackendType::kHtpBackend:
      [[fallthrough]];
    default:
      size_t tensor_buffer_size;
      if (auto status = runtime_context_->get_tensor_buffer_size(
              tensor_buffer, &tensor_buffer_size);
          status != kLiteRtStatusOk) {
        return Unexpected(status, "Failed to get tensor buffer size");
      }

      mem_htp_descriptor.type = QNN_HTP_MEM_SHARED_BUFFER;
      mem_htp_descriptor.size = tensor_buffer_size;
      mem_htp_descriptor.sharedBufferConfig =
          QnnHtpMem_SharedBufferConfig_t{buffer_fd, tensor_buffer_offset};
      mem_descriptor.memType = QNN_MEM_TYPE_CUSTOM;
      mem_descriptor.customInfo = &mem_htp_descriptor;

      break;
  }

  Qnn_MemHandle_t mem_handle = nullptr;
  if (auto status = qnn_manager_.Api()->memRegister(
          context_handle, &mem_descriptor, 1UL, &mem_handle);
      status != QNN_SUCCESS) {
    return Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrFormat("Failed to register tensor buffer, QNN error code: %d",
                        status));
  }

  if (!mem_handle) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to register buffer: null mem_handle");
  }

  mem_handle_cache_.emplace(cache_key, CachedMemHandle{mem_handle, 1});
  return mem_handle;
}

Expected<const litert::qnn::QnnManager::ContextHandle&>
LiteRtDispatchDeviceContextT::GetOrCreateContext(
    const void* bytecode_ptr, size_t bytecode_size,
    absl::flat_hash_set<std::string> available_graphs,
    absl::string_view required_graph, Qnn_ProfileHandle_t profile_handle) {
  const size_t available_graph_count = available_graphs.size();
  ContextCacheKey key{bytecode_ptr, bytecode_size};
  auto registry_it =
      context_registries_
          .try_emplace(key, std::move(available_graphs), expected_functions_)
          .first;
  auto& registry = registry_it->second;
  if (auto* context = registry.FindContext(required_graph)) {
    LITERT_LOG(LITERT_INFO,
               "Reusing cached QNN context for bytecode %p (size %zu)",
               bytecode_ptr, bytecode_size);
    return *context;
  }

  LITERT_ASSIGN_OR_RETURN(
      std::vector<std::string> graphs_to_enable,
      registry.PlanAdditionalGraphsToEnable(required_graph));

  const auto bytecode =
      absl::MakeSpan(static_cast<const uint8_t*>(bytecode_ptr), bytecode_size);
  if (!graphs_to_enable.empty() &&
      graphs_to_enable.size() < available_graph_count) {
    LITERT_LOG(LITERT_INFO,
               "Creating new QNN context for bytecode %p (size %zu) with %zu "
               "of %zu graphs enabled: %s",
               bytecode_ptr, bytecode_size, graphs_to_enable.size(),
               available_graph_count,
               absl::StrJoin(graphs_to_enable, ", ").c_str());
    const auto context_configs = BuildDispatchContextConfigs(
        qnn_manager_.GetOptions(), graphs_to_enable);
    if (auto handle = qnn_manager_.CreateContextHandle(
            qnn_backend_,
            context_configs.NullTerminatedConfigs(), bytecode, profile_handle);
        handle) {
      return registry.RegisterContext(
          std::make_unique<QnnManager::ContextHandle>(std::move(*handle)),
          graphs_to_enable);
    } else {
      LITERT_LOG(LITERT_WARNING,
                 "Failed to create QNN context with selected graphs, "
                 "falling back to enabling all graphs: %s",
                 handle.Error().Message().c_str());
    }
  }

  LITERT_LOG(LITERT_INFO, "Creating new QNN context for bytecode %p (size %zu)",
             bytecode_ptr, bytecode_size);
  const auto context_configs = BuildDispatchContextConfigs(
      qnn_manager_.GetOptions(), /*enable_graphs=*/{});
  LITERT_ASSIGN_OR_RETURN(
      auto handle,
      qnn_manager_.CreateContextHandle(
          qnn_backend_,
          context_configs.NullTerminatedConfigs(), bytecode, profile_handle));
  return registry.RegisterContextWithAllAvailableGraphs(
      std::make_unique<QnnManager::ContextHandle>(std::move(handle)));
}

litert::Expected<void> LiteRtDispatchDeviceContextT::UnregisterTensorBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_ASSIGN_OR_RETURN(auto* registry_entry,
                          tensor_buffer_registry_.Get(tensor_buffer_handle));
  LITERT_LOG(LITERT_DEBUG, "Unregistering tensor buffer %p",
             registry_entry->tensor_buffer);
  auto handles = std::move(registry_entry->qnn_mem_handles);
  registry_entry->qnn_mem_handles.clear();
  LITERT_RETURN_IF_ERROR(
      tensor_buffer_registry_.Unregister(tensor_buffer_handle));
  litert::Expected<void> result;
  for (auto& [ctx, mem_handle] : handles) {
    bool should_deregister = false;
    for (auto it = mem_handle_cache_.begin(); it != mem_handle_cache_.end();
         ++it) {
      if (it->first.context_handle == ctx && it->second.handle == mem_handle) {
        if (--it->second.ref_count == 0) {
          mem_handle_cache_.erase(it);
          should_deregister = true;
        }
        break;
      }
    }
    if (should_deregister) {
      if (auto status = qnn_manager_.Api()->memDeRegister(&mem_handle, 1UL);
          status != QNN_SUCCESS && result) {
        result = Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            absl::StrFormat(
                "Failed to unregister tensor buffer, QNN error code: %d",
                status));
      }
    }
  }
  return result;
}
