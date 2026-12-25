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
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/amlogic/core/adla_compiler_version.h"
#include "litert/vendors/amlogic/core/nnsdk_func.h"
#include "litert/vendors/amlogic/dispatch/amlogic_tensor_buffer.h"
#include "litert/vendors/c/litert_dispatch.h"

using litert::Expected;
using litert::Unexpected;

namespace {

uint64_t HashBytecode(const uint8_t* data, size_t size) {
  uint64_t hash = 14695981039346656037ull;
  for (size_t i = 0; i < size; ++i) {
    hash ^= data[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

}  // namespace

AdlaRuntime::~AdlaRuntime() {
  // Serialize against in-flight select/run sequences (the same contract that
  // already protects amlnn_destroy).
  std::lock_guard<std::mutex> invoke_lock(invoke_mutex);
  if (aml_nn.qcontext != nullptr && aml_nn.nnsdk2_func_ptr.destroy != nullptr) {
    LITERT_LOG(LITERT_DEBUG, "[AML Dispatch] amlnn_destroy (shared runtime)");
    aml_nn.nnsdk2_func_ptr.destroy(aml_nn.qcontext);
    aml_nn.qcontext = nullptr;
  }
  if (aml_nn.available) {
    aml_nnsdk::ReleaseNnsdk();
  }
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
  const AdlaRuntimeKey key(
      HashBytecode(bytecode_data, exec_bytecode_buffer->size),
      exec_bytecode_buffer->size);

  // Load under the cache mutex: creation is once per model, so the lost
  // concurrency is irrelevant while it keeps single-init semantics trivial.
  std::lock_guard<std::mutex> cache_lock(adla_runtime_cache_mutex_);
  auto cached = adla_runtime_cache_.find(key);
  if (cached != adla_runtime_cache_.end()) {
    if (std::shared_ptr<AdlaRuntime> live = cached->second.lock()) {
      LITERT_LOG(
          LITERT_DEBUG,
          "[AML Dispatch] Reusing shared ADLA runtime %p subgraph_num=%d",
          live.get(), live->subgraph_num);
      return live;
    }
    adla_runtime_cache_.erase(cached);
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

  amlnn_sdk_version sdk_version;
  if (aml_nnsdk::Nnsdk2QuerySdkVersion(&runtime->aml_nn, &sdk_version) == 0) {
    LITERT_LOG(LITERT_INFO,
               "[AML Dispatch] NNSDK2 version sdk2=%s adla_kmd=%s delegate=%s",
               sdk_version.sdk2_api_version, sdk_version.adla_kmd_version,
               sdk_version.delegate_version);
  } else {
    LITERT_LOG(LITERT_ERROR, "[AML Dispatch] failed to query NNSDK2 version");
    return Unexpected(kLiteRtStatusErrorUnsupportedRuntimeVersion,
                      "failed to query NNSDK2 version");
  }

  Nnsdk2Version nnsdk_version;
  if (!ParseNnsdk2Version(sdk_version.sdk2_api_version, &nnsdk_version)) {
    LITERT_LOG(LITERT_ERROR,
               "[AML Dispatch] failed to parse NNSDK2 version sdk2=%s",
               sdk_version.sdk2_api_version);
    return Unexpected(kLiteRtStatusErrorUnsupportedRuntimeVersion,
                      "failed to parse NNSDK2 version");
  }

  AdlaCompilerVersion adla_version;
  if (ParseAdlaCompilerVersion(runtime->adla_bin.data(), runtime->adla_bin_size,
                               &adla_version)) {
    LITERT_LOG(LITERT_INFO,
               "[AML Dispatch] ADLA compiler version %u.%u.%u branch=%s "
               "commit=%s",
               adla_version.major, adla_version.minor, adla_version.patch,
               adla_version.branch.c_str(), adla_version.commit.c_str());
  } else {
    LITERT_LOG(LITERT_ERROR,
               "[AML Dispatch] failed to parse ADLA compiler version");
    return Unexpected(kLiteRtStatusErrorIncompatibleByteCodeVersion,
                      "failed to parse ADLA compiler version");
  }

  switch (CheckAdlaNnsdkCompatibility(nnsdk_version, adla_version)) {
    case AdlaNnsdkMatchResult::kCompatible:
      LITERT_LOG(LITERT_INFO,
                 "[AML Dispatch] version match passed: NNSDK %u.%u.%u ADLA "
                 "compiler %u.%u.%u",
                 nnsdk_version.major, nnsdk_version.minor, nnsdk_version.patch,
                 adla_version.major, adla_version.minor, adla_version.patch);
      break;
    case AdlaNnsdkMatchResult::kOldAdlaAllowed:
      LITERT_LOG(LITERT_WARNING,
                 "[AML Dispatch] ADLA compiler version %u.%u.%u is older than "
                 "3.6.x; allowing load on NNSDK %u.%u.%u",
                 adla_version.major, adla_version.minor, adla_version.patch,
                 nnsdk_version.major, nnsdk_version.minor, nnsdk_version.patch);
      break;
    case AdlaNnsdkMatchResult::kNewerNnsdkAllowed:
      LITERT_LOG(LITERT_WARNING,
                 "[AML Dispatch] NNSDK2 version %u.%u.%u is newer than 1.1.0; "
                 "allowing load with ADLA compiler %u.%u.%u. Confirm driver "
                 "forward compatibility before relying on this combination",
                 nnsdk_version.major, nnsdk_version.minor, nnsdk_version.patch,
                 adla_version.major, adla_version.minor, adla_version.patch);
      if (adla_version.major == 3 && adla_version.minor == 5 &&
          adla_version.patch == 3) {
        LITERT_LOG(LITERT_WARNING,
                   "[AML Dispatch] ADLA compiler version %u.%u.%u is older "
                   "than 3.6.x; allowing load on NNSDK %u.%u.%u",
                   adla_version.major, adla_version.minor, adla_version.patch,
                   nnsdk_version.major, nnsdk_version.minor,
                   nnsdk_version.patch);
      }
      break;
    case AdlaNnsdkMatchResult::kUnsupportedNnsdk:
      LITERT_LOG(LITERT_ERROR,
                 "[AML Dispatch] unsupported NNSDK2 version %u.%u.%u; current "
                 "dispatch baseline is 1.1.0",
                 nnsdk_version.major, nnsdk_version.minor, nnsdk_version.patch);
      return Unexpected(kLiteRtStatusErrorUnsupportedRuntimeVersion,
                        "unsupported NNSDK2 version");
    case AdlaNnsdkMatchResult::kIncompatibleAdla:
      LITERT_LOG(LITERT_ERROR,
                 "[AML Dispatch] incompatible ADLA compiler version %u.%u.%u "
                 "for NNSDK %u.%u.%u; current dispatch baseline is compiler "
                 "3.6.x, update dispatch before loading a newer compiler",
                 adla_version.major, adla_version.minor, adla_version.patch,
                 nnsdk_version.major, nnsdk_version.minor, nnsdk_version.patch);
      return Unexpected(kLiteRtStatusErrorIncompatibleByteCodeVersion,
                        "incompatible ADLA compiler version");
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
    // NNSDK reports a bytecode/runtime mismatch as AMLNN_ERR_NOT_MATCH.
    if (ret == AMLNN_ERR_NOT_MATCH) {
      return Unexpected(kLiteRtStatusErrorIncompatibleByteCodeVersion,
                        "amlnn_init version mismatch");
    }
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
  adla_runtime_cache_.insert_or_assign(key, runtime);
  return runtime;
}

Expected<LiteRtTensorBuffer> LiteRtDispatchDeviceContextT::GetTensorBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_LOG(LITERT_DEBUG, "[AML] GetTensorBuffer Enter");
  std::lock_guard<std::mutex> lock(tensor_buffer_registry_mutex_);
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
      if (buffer_host_addr == nullptr) {
        return Unexpected(kLiteRtStatusErrorInvalidArgument,
                          "Host memory pointer is null");
      }
      break;

    case kAmlogicDmaTensorBufferType: {
      if (runtime_context_->get_tensor_buffer_custom_tensor_buffer_handle ==
          nullptr) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Custom tensor buffer handle API is missing");
      }
      HwMemoryHandle hw_memory_handle = nullptr;
      if (auto status =
              runtime_context_->get_tensor_buffer_custom_tensor_buffer_handle(
                  tensor_buffer, &hw_memory_handle);
          status != kLiteRtStatusOk) {
        return Unexpected(status, "Failed to get Amlogic DMA tensor buffer");
      }
      AmlogicDmaTensorBuffer* dma_buffer =
          GetAmlogicDmaTensorBuffer(hw_memory_handle);
      if (dma_buffer == nullptr || dma_buffer->fd < 0 ||
          dma_buffer->mapped_addr == nullptr || dma_buffer->size == 0) {
        return Unexpected(kLiteRtStatusErrorInvalidArgument,
                          "Amlogic DMA tensor buffer is invalid");
      }
      LITERT_LOG(LITERT_DEBUG,
                 "[AML] Register DMA TensorBuffer type=%d fd=%d size=%zu "
                 "mapped=%p",
                 static_cast<int>(tensor_buffer_type), dma_buffer->fd,
                 dma_buffer->size, dma_buffer->mapped_addr);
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

  std::lock_guard<std::mutex> lock(tensor_buffer_registry_mutex_);
  return tensor_buffer_registry_.Register(
      TensorBufferRegistryEntry(tensor_buffer));
}

litert::Expected<void> LiteRtDispatchDeviceContextT::UnregisterTensorBuffer(
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  std::lock_guard<std::mutex> lock(tensor_buffer_registry_mutex_);
  auto registry_entry = tensor_buffer_registry_.Get(tensor_buffer_handle);
  if (!registry_entry) {
    return Unexpected(registry_entry.Error());
  }
  LITERT_LOG(LITERT_DEBUG, "Unregistering tensor buffer %p",
             (*registry_entry)->tensor_buffer);
  return tensor_buffer_registry_.Unregister(tensor_buffer_handle);
}
