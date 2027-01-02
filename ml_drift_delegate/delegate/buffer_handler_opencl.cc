// Copyright 2026 Google LLC.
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

#include "ml_drift_delegate/delegate/buffer_handler_opencl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "ml_drift/cl/cl_command_queue.h"  // from @ml_drift
#include "ml_drift/cl/cl_context.h"  // from @ml_drift
#if LITERT_HAS_OPENGL_SUPPORT
#include "ml_drift/cl/cl_memory.h"  // from @ml_drift
#include "ml_drift/cl/gl_interop.h"  // from @ml_drift
#include "ml_drift/common/access_type.h"  // from @ml_drift
#endif
#include "ml_drift/cl/opencl_wrapper.h"  // from @ml_drift
#include "ml_drift/cl/tensor.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/internal/litert_tensor_buffer_utils.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/tensor_buffer_lockstate.h"
#include "ml_drift_delegate/delegate/buffer_handler_utils.h"
#include <CL/cl.h>
#include <CL/cl_ext.h>

using ::litert::internal::LockState;

namespace {

// A `HwMemoryInfo` implementation for OpenCL Custom Buffer integration.
struct OpenClMemoryInfo : public HwMemoryInfo {
  // MLD Tensor owns an OpenCL memory.
  ::ml_drift::cl::Tensor cl_tensor;
  bool owns_tensor;
  cl_mem imported_cl_mem =
      nullptr;  // For tracking ownership of imported buffers.
  LiteRtRankedTensorType tensor_type;
  LiteRtTensorBufferType buffer_type;
  size_t packed_bytes;
  void* host_memory;
  LockState lock_state;
  cl_context context;
  cl_command_queue command_queue;
};

// Calls `ml_drift::cl` OpenCL function pointers without kCFI checks because
// they are resolved via dlsym from host libOpenCL.so, which lacks kCFI hashes.
template <typename Fn, typename... Args>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI decltype(auto) CallOpenCl(Fn fn,
                                                         Args&&... args) {
  return fn(std::forward<Args>(args)...);
}

#if LITERT_HAS_AHWB_SUPPORT
#ifndef CL_MEM_EXT_HOST_PTR_QCOM
#define CL_MEM_EXT_HOST_PTR_QCOM (1u << 29)
#endif
#ifndef CL_MEM_HOST_UNCACHED_QCOM
#define CL_MEM_HOST_UNCACHED_QCOM 0x40A4
#endif
#ifndef CL_MEM_HOST_WRITEBACK_QCOM
#define CL_MEM_HOST_WRITEBACK_QCOM 0x40A6
#endif
#ifndef CL_MEM_HOST_IOCOHERENT_QCOM
#define CL_MEM_HOST_IOCOHERENT_QCOM 0x40A9
#endif
#ifndef CL_MEM_ANDROID_AHARDWAREBUFFER_HOST_PTR_QCOM
#define CL_MEM_ANDROID_AHARDWAREBUFFER_HOST_PTR_QCOM 0x4119
struct QcomAhbHostPtr {
  cl_mem_ext_host_ptr ext_host_ptr;
  void* ahb_ptr;
};
#else
using QcomAhbHostPtr = cl_mem_ahardwarebuffer_host_ptr;
#endif

bool ContextSupportsQcomAhwbImport(cl_context context) {
  if (::ml_drift::cl::clGetContextInfo == nullptr ||
      ::ml_drift::cl::clGetDeviceInfo == nullptr) {
    return false;
  }
  size_t devices_size = 0;
  if (CallOpenCl(::ml_drift::cl::clGetContextInfo, context, CL_CONTEXT_DEVICES,
                 0, nullptr, &devices_size) != CL_SUCCESS ||
      devices_size < sizeof(cl_device_id)) {
    return false;
  }
  std::vector<cl_device_id> devices(devices_size / sizeof(cl_device_id));
  if (CallOpenCl(::ml_drift::cl::clGetContextInfo, context, CL_CONTEXT_DEVICES,
                 devices_size, devices.data(), nullptr) != CL_SUCCESS ||
      devices.empty()) {
    return false;
  }
  size_t ext_size = 0;
  if (CallOpenCl(::ml_drift::cl::clGetDeviceInfo, devices[0],
                 CL_DEVICE_EXTENSIONS, 0, nullptr, &ext_size) != CL_SUCCESS ||
      ext_size == 0) {
    return false;
  }
  std::string extensions(ext_size, '\0');
  if (CallOpenCl(::ml_drift::cl::clGetDeviceInfo, devices[0],
                 CL_DEVICE_EXTENSIONS, ext_size, extensions.data(),
                 nullptr) != CL_SUCCESS) {
    return false;
  }
  return extensions.find("cl_qcom_ext_host_ptr") != std::string::npos &&
         extensions.find("cl_qcom_android_ahardwarebuffer_host_ptr") !=
             std::string::npos;
}

cl_mem TryImportQcomAhwb(cl_context context, void* ahwb_ptr, size_t bytes) {
  constexpr cl_uint kQcomPolicies[] = {
      CL_MEM_HOST_IOCOHERENT_QCOM,
      CL_MEM_HOST_WRITEBACK_QCOM,
      CL_MEM_HOST_UNCACHED_QCOM,
  };
  for (cl_uint policy : kQcomPolicies) {
    QcomAhbHostPtr ahb_host_ptr = {};
    ahb_host_ptr.ext_host_ptr.allocation_type =
        CL_MEM_ANDROID_AHARDWAREBUFFER_HOST_PTR_QCOM;
    ahb_host_ptr.ext_host_ptr.host_cache_policy = policy;
    ahb_host_ptr.ahb_ptr = ahwb_ptr;
    cl_int error = CL_SUCCESS;
    cl_mem mem = CallOpenCl(
        ::ml_drift::cl::clCreateBuffer, context,
        CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM,
        bytes, &ahb_host_ptr, &error);
    if (error == CL_SUCCESS && mem != nullptr) {
      return mem;
    }
  }
  return nullptr;
}
#endif  // LITERT_HAS_AHWB_SUPPORT

std::string GetClDeviceStringInfo(cl_device_id device, cl_device_info info) {
  constexpr size_t kMaxDeviceInfoBytes = 4096;
  size_t value_size = 0;
  if (CallOpenCl(::ml_drift::cl::clGetDeviceInfo, device, info, 0, nullptr,
                 &value_size) != CL_SUCCESS ||
      value_size == 0 || value_size > kMaxDeviceInfoBytes) {
    return "";
  }
  std::string result(value_size, '\0');
  if (CallOpenCl(::ml_drift::cl::clGetDeviceInfo, device, info, result.size(),
                 result.data(), nullptr) != CL_SUCCESS) {
    return "";
  }
  while (!result.empty() && result.back() == '\0') {
    result.pop_back();
  }
  return result;
}

bool SupportsHostAllocPackedBuffer(cl_context context) {
  if (context == nullptr || ::ml_drift::cl::clGetContextInfo == nullptr ||
      ::ml_drift::cl::clGetDeviceInfo == nullptr) {
    return false;
  }
  cl_device_id device = nullptr;
  size_t returned_size = 0;
  if (CallOpenCl(::ml_drift::cl::clGetContextInfo, context, CL_CONTEXT_DEVICES,
                 sizeof(device), &device, &returned_size) != CL_SUCCESS ||
      returned_size < sizeof(device) || device == nullptr) {
    return false;
  }
  cl_device_id parent_device = nullptr;
  if (CallOpenCl(::ml_drift::cl::clGetDeviceInfo, device,
                 CL_DEVICE_PARENT_DEVICE, sizeof(parent_device), &parent_device,
                 nullptr) == CL_SUCCESS &&
      parent_device != nullptr) {
    device = parent_device;
  }
  struct CachedDeviceEntry {
    cl_device_id device = nullptr;
    bool use_host_alloc = false;
  };
  static absl::NoDestructor<absl::Mutex> cache_mu;
  static CachedDeviceEntry cached_device;
  {
    absl::MutexLock lock(*cache_mu);
    if (cached_device.device == device) {
      return cached_device.use_host_alloc;
    }
  }
  const std::string name = GetClDeviceStringInfo(device, CL_DEVICE_NAME);
  const std::string vendor = GetClDeviceStringInfo(device, CL_DEVICE_VENDOR);
  const std::string opencl_c_version =
      GetClDeviceStringInfo(device, CL_DEVICE_OPENCL_C_VERSION);
  ::ml_drift::GpuInfo gpu_info;
  ::ml_drift::GetGpuInfoFromDeviceDescription(
      absl::StrCat(name, " ", vendor, " ", opencl_c_version),
      ::ml_drift::GpuApi::kOpenCl, &gpu_info);
  // Gate to verified PowerVR generations (D-Series DXT and C-Series CXT/CXTP)
  // where CL_MEM_ALLOC_HOST_PTR allocates CPU Write-Back cached memory with
  // coherent map/unmap cache maintenance.
  const bool use_host_alloc =
      gpu_info.IsPowerVR() &&
      (gpu_info.powervr_info.IsImgDxx() || gpu_info.powervr_info.IsImgCxx());
  {
    absl::MutexLock lock(*cache_mu);
    cached_device = {device, use_host_alloc};
  }
  return use_host_alloc;
}

bool TryCreateHostAllocPackedTensor(
    cl_context cl_ctx_handle, LiteRtTensorBufferType buffer_type,
    const ::ml_drift::TensorDescriptor& tensor_desc, size_t desc_bytes,
    size_t bytes, size_t packed_bytes, ::ml_drift::cl::Tensor* out_tensor) {
  // On verified PowerVR GPUs (DXT and CXT/CXTP), standard
  // `clCreateBuffer(CL_MEM_READ_WRITE)` maps with uncached Write-Combined CPU
  // page attributes on `clEnqueueMapBuffer`, making CPU readback expensive.
  // `CL_MEM_ALLOC_HOST_PTR` allocates zero-copy Write-Back CPU-cached pages on
  // those drivers while avoiding regressions on other vendors (e.g. Adreno) or
  // unverified PowerVR generations.
  if (buffer_type != kLiteRtTensorBufferTypeOpenClBufferPacked ||
      !SupportsHostAllocPackedBuffer(cl_ctx_handle)) {
    return false;
  }
  const size_t alloc_bytes =
      std::max({bytes, packed_bytes, desc_bytes, size_t{1}});
  cl_int err = CL_SUCCESS;
  cl_mem mem = CallOpenCl(::ml_drift::cl::clCreateBuffer, cl_ctx_handle,
                          CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                          alloc_bytes, nullptr, &err);
  if (err == CL_SUCCESS && mem != nullptr) {
    *out_tensor =
        ::ml_drift::cl::Tensor(mem, /*memory_owner=*/true, tensor_desc);
    return true;
  }
  if (mem != nullptr && ::ml_drift::cl::clReleaseMemObject != nullptr) {
    CallOpenCl(::ml_drift::cl::clReleaseMemObject, mem);
  }
  ABSL_LOG(WARNING) << "clCreateBuffer(CL_MEM_ALLOC_HOST_PTR) failed (" << err
                    << "); falling back to standard allocation.";
  return false;
}

}  // namespace

LiteRtStatus LiteRtDestroyOpenClMemory(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto* memory_info = static_cast<OpenClMemoryInfo*>(hw_memory_info);
  if (memory_info->host_memory != nullptr) {
    if (memory_info->buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked) {
      CallOpenCl(::ml_drift::cl::clEnqueueUnmapMemObject,
                 memory_info->command_queue,
                 memory_info->cl_tensor.GetMemoryPtr(),
                 memory_info->host_memory, 0, nullptr, nullptr);
      memory_info->host_memory = nullptr;
    } else {
      litert_aligned_free(memory_info->host_memory);
    }
  }
  if (memory_info->imported_cl_mem) {
    CallOpenCl(::ml_drift::cl::clReleaseMemObject,
               memory_info->imported_cl_mem);
  }
  delete memory_info;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtLockOpenClMemory(HwMemoryInfoPtr hw_memory_info,
                                    LiteRtTensorBufferLockMode mode,
                                    void** host_memory_ptr) {
  if (hw_memory_info == nullptr || host_memory_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto* memory_info = reinterpret_cast<OpenClMemoryInfo*>(hw_memory_info);

  LITERT_RETURN_IF_ERROR(
      memory_info->lock_state == LockState::kUnlocked,
      litert::ErrorStatusBuilder(kLiteRtStatusErrorRuntimeFailure)
          << "The OpenCL memory is already locked.");

  LockState new_lock_state = litert::internal::ToLockState(mode);
  auto& gpu_tensor = memory_info->cl_tensor;

  if (memory_info->buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked) {
    if (memory_info->host_memory == nullptr) {
      if (memory_info->command_queue == nullptr ||
          ::ml_drift::cl::clEnqueueMapBuffer == nullptr) {
        ABSL_LOG(ERROR)
            << "OpenCL command queue is null; cannot map OpenClBufferPacked.";
        return kLiteRtStatusErrorRuntimeFailure;
      }
      cl_map_flags map_flags = CL_MAP_READ | CL_MAP_WRITE;
      if (mode == kLiteRtTensorBufferLockModeRead) {
        map_flags = CL_MAP_READ;
      } else if (mode == kLiteRtTensorBufferLockModeWrite) {
        // Use CL_MAP_WRITE (not CL_MAP_WRITE_INVALIDATE_REGION) so OpenCL
        // drivers that gate unmap CPU cache clean on
        // `map_flags & CL_MAP_WRITE` flush dirty CPU cache lines to DRAM/GPU.
        map_flags = CL_MAP_WRITE;
      }
      const size_t map_bytes = std::max<size_t>(memory_info->packed_bytes, 1);
      cl_int error_code = CL_SUCCESS;
      void* mapped_ptr = CallOpenCl(
          ::ml_drift::cl::clEnqueueMapBuffer, memory_info->command_queue,
          gpu_tensor.GetMemoryPtr(), CL_TRUE, map_flags, 0, map_bytes, 0,
          nullptr, nullptr, &error_code);
      if (error_code != CL_SUCCESS || mapped_ptr == nullptr) {
        ABSL_LOG(ERROR) << "clEnqueueMapBuffer failed with: " << error_code;
        return kLiteRtStatusErrorRuntimeFailure;
      }
      memory_info->host_memory = mapped_ptr;
    }
    *host_memory_ptr = memory_info->host_memory;
    memory_info->lock_state = new_lock_state;
    return kLiteRtStatusOk;
  }

  if (memory_info->host_memory == nullptr) {
    // Ensure the data is aligned.
    if (auto rc = posix_memalign(&memory_info->host_memory,
                                 LITERT_HOST_MEMORY_BUFFER_ALIGNMENT,
                                 memory_info->packed_bytes);
        rc) {
      ABSL_LOG(ERROR) << "Failed to allocate aligned memory";
      return kLiteRtStatusErrorRuntimeFailure;
    }
  }
  *host_memory_ptr = memory_info->host_memory;

  // Don't download data if write only.
  if (new_lock_state == LockState::kWriteLocked) {
    memory_info->lock_state = new_lock_state;
    return kLiteRtStatusOk;
  }

  ::ml_drift::cl::CLCommandQueue queue(memory_info->command_queue,
                                       /*has_ownership=*/false);

  auto descriptor_with_data = gpu_tensor.GetDescriptor();
  LITERT_RETURN_IF_ERROR(
      gpu_tensor.ToDescriptor(&descriptor_with_data, &queue));

  ::litert::ml_drift::ConvertDataFromDescriptor(
      descriptor_with_data, memory_info->host_memory,
      memory_info->tensor_type.element_type);

  memory_info->lock_state = new_lock_state;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtUnlockOpenClMemory(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto* memory_info = static_cast<OpenClMemoryInfo*>(hw_memory_info);

  LITERT_RETURN_IF_ERROR(
      memory_info->lock_state != LockState::kUnlocked,
      litert::ErrorStatusBuilder(kLiteRtStatusErrorRuntimeFailure)
          << "The OpenCL memory is already unlocked.");
  absl::Cleanup unlock = [&memory_info] {
    memory_info->lock_state = LockState::kUnlocked;
  };

  auto& gpu_tensor = memory_info->cl_tensor;

  if (memory_info->buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked) {
    if (memory_info->command_queue == nullptr ||
        ::ml_drift::cl::clEnqueueUnmapMemObject == nullptr) {
      ABSL_LOG(ERROR)
          << "OpenCL command queue is null; cannot unmap OpenClBufferPacked.";
      return kLiteRtStatusErrorRuntimeFailure;
    }
    void* mapped_ptr = memory_info->host_memory;
    memory_info->host_memory = nullptr;
    const cl_int error_code = CallOpenCl(
        ::ml_drift::cl::clEnqueueUnmapMemObject, memory_info->command_queue,
        gpu_tensor.GetMemoryPtr(), mapped_ptr, 0, nullptr, nullptr);
    if (error_code != CL_SUCCESS) {
      ABSL_LOG(ERROR) << "clEnqueueUnmapMemObject failed with: " << error_code;
      return kLiteRtStatusErrorRuntimeFailure;
    }
    return kLiteRtStatusOk;
  }

  // Don't upload data if read only.
  if (memory_info->lock_state == LockState::kReadLocked) {
    return kLiteRtStatusOk;
  }

  ::ml_drift::cl::CLCommandQueue queue(memory_info->command_queue,
                                       /*has_ownership=*/false);

  ::ml_drift::cl::CLContext context(memory_info->context,
                                    /*has_ownership=*/false);

  auto descriptor_with_data = gpu_tensor.GetDescriptor();
  ::litert::ml_drift::ConvertDataToDescriptor(
      memory_info->host_memory, descriptor_with_data,
      memory_info->tensor_type.element_type);
  auto status = gpu_tensor.UploadDescriptorData(descriptor_with_data, &queue);
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Failed to upload data to tensor: " << status;
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtClearOpenClMemory(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto* memory_info = reinterpret_cast<OpenClMemoryInfo*>(hw_memory_info);
  LITERT_RETURN_IF_ERROR(
      memory_info->lock_state == LockState::kUnlocked,
      litert::ErrorStatusBuilder(kLiteRtStatusErrorRuntimeFailure)
          << "Cannot clear OpenCL memory while it is locked.");

  if (memory_info->buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked) {
    if (memory_info->packed_bytes == 0) {
      return kLiteRtStatusOk;
    }
    void* mapped_ptr = nullptr;
    LITERT_RETURN_IF_ERROR(LiteRtLockOpenClMemory(
        hw_memory_info, kLiteRtTensorBufferLockModeWrite, &mapped_ptr));
    std::memset(mapped_ptr, 0, memory_info->packed_bytes);
    LITERT_RETURN_IF_ERROR(LiteRtUnlockOpenClMemory(hw_memory_info));
    if (::ml_drift::cl::clFinish != nullptr) {
      const cl_int error_code =
          CallOpenCl(::ml_drift::cl::clFinish, memory_info->command_queue);
      if (error_code != CL_SUCCESS) {
        ABSL_LOG(ERROR) << "clFinish for Clear failed with: " << error_code;
        return kLiteRtStatusErrorRuntimeFailure;
      }
    }
    return kLiteRtStatusOk;
  }

  auto& gpu_tensor = memory_info->cl_tensor;
  ::ml_drift::cl::CLCommandQueue queue(memory_info->command_queue,
                                       /*has_ownership=*/false);
  // Write via ML drift tensor API
  // Need a descriptor for uploading.
  auto desc_with_data = gpu_tensor.GetDescriptor();
  std::vector<uint8_t> zeros(desc_with_data.GetMemorySizeInBytes(), 0);
  desc_with_data.SetData(std::move(zeros));
  LITERT_RETURN_IF_ERROR(
      gpu_tensor.UploadDescriptorData(desc_with_data, &queue));

  return kLiteRtStatusOk;
}

namespace {

bool HasSameRankedTensorType(const LiteRtRankedTensorType& a,
                             const LiteRtRankedTensorType& b) {
  if (a.element_type != b.element_type || a.layout.rank != b.layout.rank ||
      a.layout.rank > LITERT_TENSOR_MAX_RANK) {
    return false;
  }
  for (uint32_t i = 0; i < a.layout.rank; ++i) {
    if (a.layout.dimensions[i] != b.layout.dimensions[i]) {
      return false;
    }
  }
  return true;
}

}  // namespace

LiteRtStatus LiteRtCopyOpenClMemory(HwMemoryInfoPtr dst_memory_info,
                                    HwMemoryInfoPtr src_memory_info) {
  if (dst_memory_info == nullptr || src_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto* dst_info = static_cast<OpenClMemoryInfo*>(dst_memory_info);
  auto* src_info = static_cast<OpenClMemoryInfo*>(src_memory_info);

  if (dst_info->lock_state != LockState::kUnlocked ||
      src_info->lock_state != LockState::kUnlocked) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  if (dst_info->tensor_type.layout.has_strides ||
      src_info->tensor_type.layout.has_strides) {
    return kLiteRtStatusErrorUnsupported;
  }

  if (dst_info->buffer_type != src_info->buffer_type ||
      dst_info->context != src_info->context) {
    return kLiteRtStatusErrorUnsupported;
  }

  if (dst_info == src_info) {
    return kLiteRtStatusOk;
  }

  if (!HasSameRankedTensorType(dst_info->tensor_type, src_info->tensor_type)) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const ::ml_drift::TensorDescriptor dst_desc =
      dst_info->cl_tensor.GetDescriptor();
  const ::ml_drift::TensorDescriptor src_desc =
      src_info->cl_tensor.GetDescriptor();
  if (dst_desc != src_desc ||
      dst_desc.GetBHWDCShape() != src_desc.GetBHWDCShape()) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  cl_command_queue queue_handle =
      dst_info->command_queue != nullptr ? dst_info->command_queue
                                           : src_info->command_queue;
  if (queue_handle == nullptr || ::ml_drift::cl::clFinish == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  auto sync_source_queue = [&]() -> LiteRtStatus {
    if (src_info->command_queue != nullptr &&
        src_info->command_queue != queue_handle) {
      const cl_int src_err =
          CallOpenCl(::ml_drift::cl::clFinish, src_info->command_queue);
      if (src_err != CL_SUCCESS) {
        ABSL_LOG(ERROR) << "clFinish on OpenCL source queue failed with: "
                        << src_err;
        return kLiteRtStatusErrorRuntimeFailure;
      }
    }
    return kLiteRtStatusOk;
  };

  auto copy_cl_buffer = [&](cl_mem src_mem, cl_mem dst_mem,
                            size_t size_bytes) -> LiteRtStatus {
    if (src_mem == nullptr || dst_mem == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (size_bytes == 0 || src_mem == dst_mem) {
      return sync_source_queue();
    }
    if (::ml_drift::cl::clEnqueueCopyBuffer == nullptr) {
      ABSL_LOG(ERROR) << "clEnqueueCopyBuffer function pointer is null.";
      return kLiteRtStatusErrorRuntimeFailure;
    }
    LITERT_RETURN_IF_ERROR(sync_source_queue());
    const cl_int copy_err = CallOpenCl(
        ::ml_drift::cl::clEnqueueCopyBuffer, queue_handle, src_mem, dst_mem,
        /*src_offset=*/0, /*dst_offset=*/0, size_bytes, 0, nullptr, nullptr);
    if (copy_err == CL_MEM_COPY_OVERLAP) {
      return kLiteRtStatusErrorUnsupported;
    }
    if (copy_err != CL_SUCCESS) {
      ABSL_LOG(ERROR) << "clEnqueueCopyBuffer failed with: " << copy_err;
      return kLiteRtStatusErrorRuntimeFailure;
    }
    const cl_int finish_err =
        CallOpenCl(::ml_drift::cl::clFinish, queue_handle);
    if (finish_err != CL_SUCCESS) {
      ABSL_LOG(ERROR) << "clFinish after clEnqueueCopyBuffer failed with: "
                      << finish_err;
      return kLiteRtStatusErrorRuntimeFailure;
    }
    return kLiteRtStatusOk;
  };

  if (dst_info->buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked) {
    if (dst_info->packed_bytes != src_info->packed_bytes) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    return copy_cl_buffer(src_info->cl_tensor.GetMemoryPtr(),
                          dst_info->cl_tensor.GetMemoryPtr(),
                          dst_info->packed_bytes);
  }

  switch (dst_info->cl_tensor.GetStorageType()) {
    case ::ml_drift::TensorStorageType::kBuffer:
    case ::ml_drift::TensorStorageType::kImageBuffer: {
      const uint64_t dst_bytes = dst_info->cl_tensor.GetMemorySizeInBytes();
      const uint64_t src_bytes = src_info->cl_tensor.GetMemorySizeInBytes();
      if (dst_bytes != src_bytes ||
          dst_bytes > std::numeric_limits<size_t>::max()) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      return copy_cl_buffer(src_info->cl_tensor.GetMemoryPtrForWriting(),
                            dst_info->cl_tensor.GetMemoryPtrForWriting(),
                            static_cast<size_t>(dst_bytes));
    }
    case ::ml_drift::TensorStorageType::kTexture2D:
    case ::ml_drift::TensorStorageType::kSingleTexture2D:
    case ::ml_drift::TensorStorageType::kTexture3D:
    case ::ml_drift::TensorStorageType::kTextureArray: {
      if (dst_desc.GetStorageDims() != src_desc.GetStorageDims()) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      cl_mem src_mem = src_info->cl_tensor.GetMemoryPtr();
      cl_mem dst_mem = dst_info->cl_tensor.GetMemoryPtr();
      if (src_mem == nullptr || dst_mem == nullptr) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      const auto full_region = dst_desc.GetFullTensorRegion();
      if (full_region.x < 0 || full_region.y < 0 || full_region.z < 0) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      size_t origin[3] = {0, 0, 0};
      size_t region[3] = {static_cast<size_t>(full_region.x),
                          static_cast<size_t>(full_region.y),
                          static_cast<size_t>(full_region.z)};
      if (src_mem == dst_mem || region[0] == 0 || region[1] == 0 ||
          region[2] == 0) {
        return sync_source_queue();
      }
      if (::ml_drift::cl::clEnqueueCopyImage == nullptr) {
        ABSL_LOG(ERROR) << "clEnqueueCopyImage function pointer is null.";
        return kLiteRtStatusErrorRuntimeFailure;
      }
      LITERT_RETURN_IF_ERROR(sync_source_queue());
      const cl_int copy_err =
          CallOpenCl(::ml_drift::cl::clEnqueueCopyImage, queue_handle, src_mem,
                     dst_mem, origin, origin, region, 0, nullptr, nullptr);
      if (copy_err != CL_SUCCESS) {
        ABSL_LOG(ERROR) << "clEnqueueCopyImage failed with: " << copy_err;
        return kLiteRtStatusErrorRuntimeFailure;
      }
      const cl_int finish_err =
          CallOpenCl(::ml_drift::cl::clFinish, queue_handle);
      if (finish_err != CL_SUCCESS) {
        ABSL_LOG(ERROR) << "clFinish after clEnqueueCopyImage failed with: "
                        << finish_err;
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return kLiteRtStatusOk;
    }
    default:
      return kLiteRtStatusErrorUnsupported;
  }
}

LiteRtStatus LiteRtCreateOpenClMemory(LiteRtGpuDeviceId device_id,
                                      LiteRtGpuQueueId queue_id,
                                      const LiteRtRankedTensorType* tensor_type,
                                      LiteRtTensorBufferType buffer_type,
                                      size_t bytes, size_t packed_bytes,
                                      HwMemoryInfoPtr* opencl_memory_info) {
  if (tensor_type == nullptr || opencl_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const uint64_t fp16_scale = IsGpuFloat16Memory(buffer_type) ? 2 : 1;
  auto tensor_desc =
      ::litert::ml_drift::CreateTensorDescriptor(*tensor_type, buffer_type);
  if (!tensor_desc.ok()) {
    ABSL_LOG(ERROR) << "Failed to create tensor descriptor: "
                    << tensor_desc.status();
    return kLiteRtStatusErrorUnsupported;
  }
  const uint64_t desc_bytes = tensor_desc->GetMemorySizeInBytes();
  if (desc_bytes > std::numeric_limits<size_t>::max() ||
      desc_bytes > std::numeric_limits<uint64_t>::max() / fp16_scale) {
    ABSL_LOG(ERROR) << "Tensor descriptor memory size overflows size_t: "
                    << desc_bytes;
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (desc_bytes * fp16_scale < static_cast<uint64_t>(packed_bytes)) {
    ABSL_LOG(ERROR) << "Too big memory requested: max_size=" << desc_bytes
                    << " vs requested=" << packed_bytes;
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (device_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  cl_context cl_ctx_handle = static_cast<cl_context>(device_id);
  ::ml_drift::cl::CLContext context(cl_ctx_handle, /*has_ownership=*/false);

  if (buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked &&
      ::ml_drift::cl::clCreateBuffer == nullptr) {
    ABSL_LOG(ERROR) << "clCreateBuffer is null; cannot allocate OpenCL buffer.";
    return kLiteRtStatusErrorRuntimeFailure;
  }

  auto memory_info = std::make_unique<OpenClMemoryInfo>(OpenClMemoryInfo{
      .cl_tensor = {},
      .owns_tensor = true,
      .tensor_type = *tensor_type,
      .buffer_type = buffer_type,
      .packed_bytes = packed_bytes,
      .host_memory = nullptr,
      .lock_state = LockState::kUnlocked,
      .context = cl_ctx_handle,
      .command_queue = static_cast<cl_command_queue>(queue_id)});

  if (!TryCreateHostAllocPackedTensor(
          cl_ctx_handle, buffer_type, *tensor_desc,
          static_cast<size_t>(desc_bytes), bytes, packed_bytes,
          &memory_info->cl_tensor)) {
    LITERT_RETURN_IF_ERROR(::ml_drift::cl::CreateTensor(
        context, *tensor_desc, &memory_info->cl_tensor));
  }

  // Returns `Tensor*` as the `memory_handle`.
  memory_info->memory_handle = &memory_info->cl_tensor;
  memory_info->raw_handle = memory_info->cl_tensor.GetMemoryPtrForWriting();

  *opencl_memory_info = memory_info.release();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtImportOpenClMemory(LiteRtGpuDeviceId device_id,
                                      LiteRtGpuQueueId queue_id,
                                      const LiteRtRankedTensorType* tensor_type,
                                      LiteRtTensorBufferType buffer_type,
                                      HwMemoryHandle hw_buffer_handle,
                                      size_t bytes, size_t packed_bytes,
                                      HwMemoryInfoPtr* hw_memory_info) {
  if (tensor_type == nullptr || hw_buffer_handle == nullptr ||
      hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto tensor_desc =
      ::litert::ml_drift::CreateTensorDescriptor(*tensor_type, buffer_type);
  if (!tensor_desc.ok()) {
    ABSL_LOG(ERROR) << "Failed to create tensor descriptor for import: "
                    << tensor_desc.status();
    return kLiteRtStatusErrorUnsupported;
  }

  if (device_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  cl_context cl_ctx_handle = static_cast<cl_context>(device_id);
  ::ml_drift::cl::CLContext context(cl_ctx_handle, /*has_ownership=*/false);

  auto memory_info = std::make_unique<OpenClMemoryInfo>(OpenClMemoryInfo{
      .cl_tensor = {},
      .owns_tensor = false,
      .tensor_type = *tensor_type,
      .buffer_type = buffer_type,
      .packed_bytes = packed_bytes,
      .host_memory = nullptr,
      .lock_state = LockState::kUnlocked,
      .context = cl_ctx_handle,
      .command_queue = static_cast<cl_command_queue>(queue_id)});
  // Releases a `cl_mem` created by an import below if this function fails
  // before ownership is handed to the caller; on success,
  // `LiteRtDestroyOpenClMemory` releases it instead.
  absl::Cleanup release_imported_cl_mem = [&memory_info] {
    if (memory_info != nullptr && memory_info->imported_cl_mem != nullptr &&
        ::ml_drift::cl::clReleaseMemObject != nullptr) {
      CallOpenCl(::ml_drift::cl::clReleaseMemObject,
                 memory_info->imported_cl_mem);
    }
  };

  // TODO(487801415): Add support for AHWB and OpenGL memory.
  cl_mem cl_memory = nullptr;

  // Try to infer the source buffer type.
  cl_mem candidate_cl_mem = static_cast<cl_mem>(hw_buffer_handle);
  cl_mem_object_type cl_mem_type;
  if (CallOpenCl(::ml_drift::cl::clGetMemObjectInfo, candidate_cl_mem,
                 CL_MEM_TYPE, sizeof(cl_mem_type), &cl_mem_type,
                 nullptr) == CL_SUCCESS) {
    cl_memory = candidate_cl_mem;
#if LITERT_HAS_AHWB_SUPPORT
  } else if (::ml_drift::cl::clImportMemoryARM != nullptr &&
             hw_buffer_handle != nullptr) {
    const cl_import_properties_arm properties[] = {
        CL_IMPORT_TYPE_ARM,
        CL_IMPORT_TYPE_ANDROID_HARDWARE_BUFFER_ARM,
        0,
    };

    cl_int error = CL_SUCCESS;
    cl_mem candidate_cl_mem = CallOpenCl(
        ::ml_drift::cl::clImportMemoryARM, cl_ctx_handle, CL_MEM_READ_WRITE,
        properties, hw_buffer_handle, bytes, &error);
    if (error == CL_SUCCESS) {
      cl_memory = candidate_cl_mem;
      memory_info->imported_cl_mem = cl_memory;
    }
#endif
  }

  bool tried_gl_import = false;
#if LITERT_HAS_OPENGL_SUPPORT
  const auto handle_bits = reinterpret_cast<uintptr_t>(hw_buffer_handle);
  // Avoid passing a 32-bit OpenGL buffer ID as an AHardwareBuffer* to the
  // Qualcomm OpenCL driver when OpenGL interop is enabled.
  if (cl_memory == nullptr &&
      handle_bits <= std::numeric_limits<cl_GLuint>::max()) {
    tried_gl_import = true;
    cl_GLuint gl_buffer_id = static_cast<cl_GLuint>(handle_bits);
    ::ml_drift::cl::CLMemory cl_mem_obj;
    auto status = ::ml_drift::cl::CreateClMemoryFromGlBuffer(
        gl_buffer_id, ::ml_drift::AccessType::kReadWrite, &context,
        &cl_mem_obj);
    if (status.ok()) {
      cl_memory = cl_mem_obj.Release();
      memory_info->imported_cl_mem = cl_memory;
    }
  }
#endif

#if LITERT_HAS_AHWB_SUPPORT
  if (cl_memory == nullptr && hw_buffer_handle != nullptr &&
      reinterpret_cast<uintptr_t>(hw_buffer_handle) >= 4096 &&
      ContextSupportsQcomAhwbImport(cl_ctx_handle)) {
    cl_mem qcom_mem = TryImportQcomAhwb(cl_ctx_handle, hw_buffer_handle, bytes);
    if (qcom_mem != nullptr) {
      cl_memory = qcom_mem;
      memory_info->imported_cl_mem = cl_memory;
    }
  }
#endif

  if (cl_memory == nullptr && !tried_gl_import) {
#if LITERT_HAS_OPENGL_SUPPORT
    // Assume it is an OpenGL buffer ID.
    cl_GLuint gl_buffer_id =
        static_cast<cl_GLuint>(reinterpret_cast<uintptr_t>(hw_buffer_handle));
    ::ml_drift::cl::CLMemory cl_mem_obj;
    auto status = ::ml_drift::cl::CreateClMemoryFromGlBuffer(
        gl_buffer_id, ::ml_drift::AccessType::kReadWrite, &context,
        &cl_mem_obj);
    if (status.ok()) {
      cl_memory = cl_mem_obj.Release();
      memory_info->imported_cl_mem = cl_memory;
    }
#else
    ABSL_LOG(ERROR)
        << "OpenGL support is disabled, cannot import OpenGL buffer.";
    return kLiteRtStatusErrorUnsupported;
#endif
  }
  if (cl_memory == nullptr) {
    return kLiteRtStatusErrorUnsupported;
  }
  // Re-use `buffer_handler_webgpu.cc`'s logic for parsing
  // `kLiteRtTensorBufferTypeWebGpuBuffer` /
  // `kLiteRtTensorBufferTypeWebGpuTexture`
  if (buffer_type == kLiteRtTensorBufferTypeOpenClBuffer ||
      buffer_type == kLiteRtTensorBufferTypeOpenClBufferFp16 ||
      buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked) {
    LITERT_RETURN_IF_ERROR(::ml_drift::cl::CreateTensorShared(
        context, cl_memory, *tensor_desc, &memory_info->cl_tensor));
  } else if (buffer_type == kLiteRtTensorBufferTypeOpenClTexture ||
             buffer_type == kLiteRtTensorBufferTypeOpenClTextureFp16 ||
             buffer_type == kLiteRtTensorBufferTypeOpenClImageBuffer ||
             buffer_type == kLiteRtTensorBufferTypeOpenClImageBufferFp16) {
    // For Image buffer, use `CreateTensorSharedImage2DBuffer`
    // However, it is not general enough, so we re-use `CreateTensorShared`.
    LITERT_RETURN_IF_ERROR(::ml_drift::cl::CreateTensorShared(
        context, cl_memory, *tensor_desc, &memory_info->cl_tensor));
  } else {
    ABSL_LOG(ERROR) << "Unsupported buffer type for import: "
                    << litert::BufferTypeToString(buffer_type);
    return kLiteRtStatusErrorUnsupported;
  }

  // Returns `Tensor*` as the `memory_handle`.
  memory_info->memory_handle = &memory_info->cl_tensor;
  memory_info->raw_handle = memory_info->cl_tensor.GetMemoryPtrForWriting();
  std::move(release_imported_cl_mem).Cancel();
  *hw_memory_info = memory_info.release();
  return kLiteRtStatusOk;
}
