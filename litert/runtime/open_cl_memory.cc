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

#include "litert/runtime/open_cl_memory.h"

#include <stdlib.h>

#include <cstddef>
#include <utility>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "ml_drift/cl/buffer.h"  // from @ml_drift
#include "ml_drift/cl/cl_context.h"  // from @ml_drift
#include "ml_drift/cl/opencl_wrapper.h"  // from @ml_drift
#include "ml_drift/cl/util.h"  // from @ml_drift
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/runtime/ahwb_buffer.h"
#include "litert/runtime/gl_buffer.h"
#include "litert/runtime/gpu_environment.h"
#include "litert/runtime/open_cl_sync.h"
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <CL/cl_platform.h>

#if LITERT_HAS_OPENCL_SUPPORT

namespace litert::internal {

template Expected<float*> OpenClMemory::Lock<float>(
    LiteRtTensorBufferLockMode mode);
template Expected<char*> OpenClMemory::Lock<char>(
    LiteRtTensorBufferLockMode mode);
template Expected<void> OpenClMemory::Unlock<float>();
template Expected<void> OpenClMemory::Unlock<char>();

template <typename T>
Expected<T*> OpenClMemory::Lock(LiteRtTensorBufferLockMode mode) {
  absl::MutexLock lock(mutex_);
  LITERT_RETURN_IF_ERROR(
      IsSupported(),
      Unexpected(kLiteRtStatusErrorRuntimeFailure, "OpenCL is not supported"));
  LITERT_RETURN_IF_ERROR(lock_state_ == LockState::kUnlocked,
                         Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                    "The OpenCL memory is already locked."));
  bool lock_success = false;
  LockState lock_state = ToLockState(mode);
  absl::Cleanup lock_set = [this, &lock_success, &lock_state] {
    if (lock_success) {
      lock_state_ = lock_state;
    }
  };

  if (data_ == nullptr) {
    // The current Lock() always provides a packed buffer regardless of the
    // underlying H/W buffer type. If the underlying H/W buffer has a stride,
    // the data will be converted to the packed buffer by
    // LiteRtGpuMemoryDownload().
    // TODO b/413449050 - Update behavior to return raw H/W buffer and its size.
    LITERT_ASSIGN_OR_RETURN(cpu_buffer_size_,
                            litert::internal::GetNumPackedBytes(tensor_type_));
    // Ensure the data is aligned.
    if (auto rc = posix_memalign(&data_, LITERT_HOST_MEMORY_BUFFER_ALIGNMENT,
                                 cpu_buffer_size_);
        rc) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Failed to allocate aligned memory");
    }
  }
  if (lock_state == LockState::kReadLocked ||
      lock_state == LockState::kReadWriteLocked) {
    if (buffer_type_ == kLiteRtTensorBufferTypeOpenClBufferPacked) {
      LITERT_RETURN_IF_ERROR(gpu_env_->GetCommandQueue()
                                 ->EnqueueReadBuffer(GetMemoryPtr(),
                                                     cpu_buffer_size_, data_,
                                                     /*async=*/false)
                                 .ok());
    } else {
      // Use the GPU Delegate API to download the data from the OpenCL buffer
      // to the aligned memory.
      LITERT_RETURN_IF_ERROR(
          LiteRtGpuMemoryDownload(gpu_env_, &tensor_type_, buffer_type_,
                                  cpu_buffer_size_, GetMemoryPtr(), data_));
    }
  }
  lock_success = true;
  return Expected<T*>(static_cast<T*>(data_));
}

template <typename T>
Expected<void> OpenClMemory::Unlock() {
  absl::MutexLock lock(mutex_);
  LITERT_RETURN_IF_ERROR(
      IsSupported(),
      Unexpected(kLiteRtStatusErrorRuntimeFailure, "OpenCL is not supported"));
  LITERT_RETURN_IF_ERROR(lock_state_ != LockState::kUnlocked,
                         Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                    "The OpenCL memory is already unlocked."));
  absl::Cleanup unlock = [this] { lock_state_ = LockState::kUnlocked; };
  if (lock_state_ == LockState::kWriteLocked ||
      lock_state_ == LockState::kReadWriteLocked) {
    if (buffer_type_ == kLiteRtTensorBufferTypeOpenClBufferPacked) {
      LITERT_RETURN_IF_ERROR(gpu_env_->GetCommandQueue()
                                 ->EnqueueWriteBuffer(GetMemoryPtr(),
                                                      cpu_buffer_size_, data_,
                                                      /*async=*/true)
                                 .ok());
    } else {
      // The current Unlock() translates the packed buffer (data_) if the
      // underlying H/W buffer has a stride. This conversion is done by
      // LiteRtGpuMemoryUpload().
      // TODO b/413449050 - Update behavior to upload raw H/W buffer as it is.
      LITERT_RETURN_IF_ERROR(
          LiteRtGpuMemoryUpload(gpu_env_, &tensor_type_, buffer_type_,
                                cpu_buffer_size_, data_, GetMemoryPtr()));
    }
  }
  return Expected<void>();
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
Expected<void> OpenClMemory::Clear() {
  LITERT_RETURN_IF_ERROR(
      IsSupported(),
      Unexpected(kLiteRtStatusErrorRuntimeFailure, "OpenCL is not supported"));
  const cl_int zero = 0;
  auto error_code = ::ml_drift::cl::clEnqueueFillBuffer(
      gpu_env_->GetCommandQueue()->queue(), GetMemoryPtr(), &zero, sizeof(zero),
      0, size_, 0, /*event_wait_list=*/nullptr, /*event=*/nullptr);
  if (error_code != CL_SUCCESS) {
    return Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to clear OpenCL buffer: ",
                     ::ml_drift::cl::CLErrorCodeToString(error_code)));
  }
  return Expected<void>();
}

bool OpenClMemory::IsSupported() {
  static bool is_supported = ::ml_drift::cl::LoadOpenCL().ok();
  return is_supported;
}

Expected<OpenClMemory> OpenClMemory::Alloc(
    GpuEnvironment* gpu_env, const LiteRtRankedTensorType& tensor_type,
    LiteRtTensorBufferType buffer_type, size_t bytes_size) {
  LITERT_RETURN_IF_ERROR(
      IsSupported(),
      Unexpected(kLiteRtStatusErrorRuntimeFailure, "OpenCL is not supported"));
  if (gpu_env == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "OpenCL is not supported");
  }

  if (buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked) {
    ::ml_drift::cl::Buffer buffer;
    LITERT_RETURN_IF_ERROR(::ml_drift::cl::CreateReadWriteBuffer(
                               bytes_size, gpu_env->GetContext(), &buffer)
                               .ok());
    return Expected<OpenClMemory>(gpu_env, tensor_type, buffer_type,
                                  std::move(buffer));
  }

  cl_mem cl_memory;
  LITERT_RETURN_IF_ERROR(LiteRtGpuMemoryCreate(
      gpu_env, &tensor_type, buffer_type, bytes_size, &cl_memory));

  ::ml_drift::cl::Buffer buffer(cl_memory, bytes_size);

  return Expected<OpenClMemory>(gpu_env, tensor_type, buffer_type,
                                std::move(buffer));
}

namespace {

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
typedef struct _litert_cl_mem_ahardwarebuffer_host_ptr {
  cl_mem_ext_host_ptr ext_host_ptr;
  void* ahb_ptr;
} litert_cl_mem_ahardwarebuffer_host_ptr;
#else
using litert_cl_mem_ahardwarebuffer_host_ptr = cl_mem_ahardwarebuffer_host_ptr;
#endif

bool IsAhwbToClInteropSupported(GpuEnvironment* gpu_env) {
  if (gpu_env == nullptr || gpu_env->GetDevice() == nullptr) {
    return ::ml_drift::cl::clImportMemoryARM != nullptr;
  }
  const auto& gpu_info = gpu_env->GetDevice()->GetInfo();
  const bool arm_supported =
      gpu_info.SupportsExtension(
          "cl_arm_import_memory_android_hardware_buffer") &&
      ::ml_drift::cl::clImportMemoryARM != nullptr;
  const bool qcom_supported =
      gpu_info.SupportsExtension("cl_qcom_ext_host_ptr") &&
      gpu_info.SupportsExtension("cl_qcom_android_ahardwarebuffer_host_ptr");
  return arm_supported || qcom_supported;
}

}  // namespace

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
Expected<OpenClMemory> OpenClMemory::AllocFromAhwbBuffer(
    GpuEnvironment* gpu_env, const LiteRtRankedTensorType& tensor_type,
    AhwbBuffer& ahwb_buffer) {
  if (gpu_env == nullptr || gpu_env->GetDevice() == nullptr ||
      gpu_env->GetContext() == nullptr) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "OpenCL GPU environment is not initialized");
  }
  LITERT_RETURN_IF_ERROR(
      IsAhwbToClInteropSupported(gpu_env),
      Unexpected(kLiteRtStatusErrorRuntimeFailure,
                 "Neither ARM nor Qualcomm AHardwareBuffer OpenCL import "
                 "extension is supported"));

  cl_context context = gpu_env->GetContext()->context();
  const auto& gpu_info = gpu_env->GetDevice()->GetInfo();
  LITERT_ASSIGN_OR_RETURN(size_t size_bytes,
                          AhwbBuffer::GetSize(ahwb_buffer.ahwb));

  cl_int error = CL_SUCCESS;
  cl_mem buffer = nullptr;

  if (gpu_info.SupportsExtension(
          "cl_arm_import_memory_android_hardware_buffer") &&
      ::ml_drift::cl::clImportMemoryARM != nullptr) {
    const cl_import_properties_arm properties[] = {
        CL_IMPORT_TYPE_ARM,
        CL_IMPORT_TYPE_ANDROID_HARDWARE_BUFFER_ARM,
        0,
    };
    buffer = ::ml_drift::cl::clImportMemoryARM(
        context, CL_MEM_READ_WRITE, properties, ahwb_buffer.ahwb, size_bytes,
        &error);
  } else if (gpu_info.SupportsExtension("cl_qcom_ext_host_ptr") &&
             gpu_info.SupportsExtension(
                 "cl_qcom_android_ahardwarebuffer_host_ptr")) {
    // Prefer hardware I/O-coherent mapping on Adreno, falling back to
    // writeback / uncached on devices without I/O coherency support.
    const cl_uint kPolicies[] = {
        CL_MEM_HOST_IOCOHERENT_QCOM,
        CL_MEM_HOST_WRITEBACK_QCOM,
        CL_MEM_HOST_UNCACHED_QCOM,
    };
    for (cl_uint policy : kPolicies) {
      litert_cl_mem_ahardwarebuffer_host_ptr ahb_host_ptr = {};
      ahb_host_ptr.ext_host_ptr.allocation_type =
          CL_MEM_ANDROID_AHARDWAREBUFFER_HOST_PTR_QCOM;
      ahb_host_ptr.ext_host_ptr.host_cache_policy = policy;
      ahb_host_ptr.ahb_ptr = ahwb_buffer.ahwb;
      error = CL_SUCCESS;
      buffer = ::ml_drift::cl::clCreateBuffer(
          context,
          CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM,
          size_bytes, &ahb_host_ptr, &error);
      if (error == CL_SUCCESS && buffer != nullptr) {
        break;
      }
    }
  } else {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AHardwareBuffer to OpenCL import is not supported");
  }

  LITERT_RETURN_IF_ERROR(
      error == CL_SUCCESS && buffer != nullptr,
      Unexpected(kLiteRtStatusErrorRuntimeFailure,
                 absl::StrCat("Failed to create OpenCL buffer from "
                              "AHardwareBuffer: ",
                              ::ml_drift::cl::CLErrorCodeToString(error))));

  ::ml_drift::cl::Buffer cl_buffer(buffer, size_bytes);

  return OpenClMemory(gpu_env, tensor_type, kLiteRtTensorBufferTypeOpenClBuffer,
                      std::move(cl_buffer), ahwb_buffer.ahwb);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
Expected<OpenClMemory> OpenClMemory::AllocFromGlBuffer(
    GpuEnvironment* gpu_env, const LiteRtRankedTensorType& tensor_type,
    GlBuffer& gl_buffer) {
#ifndef CL_DELEGATE_NO_GL
  LITERT_RETURN_IF_ERROR(
      IsSupported(),
      Unexpected(kLiteRtStatusErrorRuntimeFailure, "OpenCL is not supported"));
  ::ml_drift::cl::CLContext* context = gpu_env->GetContext();
  cl_int error;
  cl_mem buffer = ::ml_drift::cl::clCreateFromGLBuffer(
      context->context(), CL_MEM_READ_WRITE, gl_buffer.id(), &error);
  LITERT_RETURN_IF_ERROR(
      error == CL_SUCCESS,
      Unexpected(kLiteRtStatusErrorRuntimeFailure,
                 absl::StrCat("Failed to create OpenCL buffer from GL buffer: ",
                              ::ml_drift::cl::CLErrorCodeToString(error))));

  ::ml_drift::cl::Buffer cl_buffer(buffer, gl_buffer.size_bytes());
  return OpenClMemory(gpu_env, tensor_type, kLiteRtTensorBufferTypeOpenClBuffer,
                      std::move(cl_buffer));
#else
  return Unexpected(
      kLiteRtStatusErrorRuntimeFailure,
      "GL interop is not supported when compiled with CL_DELEGATE_NO_GL");
#endif
}

}  // namespace litert::internal

#endif  // LITERT_HAS_OPENCL_SUPPORT
