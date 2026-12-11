// Copyright 2025 Google LLC.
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

#import <Metal/Metal.h>
#include "ml_drift/metal/buffer.h"  // from @ml_drift
#include "ml_drift/metal/common.h"  // from @ml_drift
#include "ml_drift/metal/metal_device.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/internal/litert_tensor_buffer_utils.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/tensor_buffer_lockstate.h"
#include "ml_drift_delegate/delegate/buffer_handler_metal.h"
#include "ml_drift_delegate/delegate/buffer_handler_utils.h"
#include "ml_drift_delegate/delegate/kv_cache_metal.h"

using ::litert::internal::LockState;

namespace {

// A `HwMemoryInfo` implementation for Metal Custom Buffer integration.
struct MetalMemoryInfo : public HwMemoryInfo {
  // MLD Tensor owns a GPU memory.
  ::ml_drift::metal::MetalSpatialTensor metal_tensor;
  bool owns_tensor;
  LiteRtRankedTensorType tensor_type;
  LiteRtTensorBufferType buffer_type;
  size_t packed_bytes;
  void* host_memory;
  LockState lock_state;
  // True while locked directly against `[MTLBuffer contents]` on a coherent
  // shared packed buffer without allocating a host shadow copy.
  bool is_direct_shared_lock;
  // Managed through ARC. ARC retains the underlying Objective-C objects during assignment
  // to these strong members, ensuring they remain alive as long as this struct is alive.
  id<MTLDevice> metal_device;
  id<MTLCommandQueue> command_queue;
};



void UpdateRawHandle(MetalMemoryInfo* memory_info) {
  if (memory_info->metal_tensor.GetBufferHandle() != nil) {
    memory_info->raw_handle = (__bridge void*)memory_info->metal_tensor.GetBufferHandle();
  } else if (memory_info->metal_tensor.GetTextureHandle() != nil) {
    memory_info->raw_handle = (__bridge void*)memory_info->metal_tensor.GetTextureHandle();
  } else {
    memory_info->raw_handle = nullptr;
  }
}

// Function to read data from a Metal buffer.
absl::Status ReadDataFromBuffer(id<MTLBuffer> buffer, size_t buffer_offset,
                                id<MTLCommandQueue> command_queue, void* data, size_t data_size) {
  if (data_size == 0) {
    return absl::OkStatus();
  }
  if (buffer == nil || data == nullptr) {
    return absl::InvalidArgumentError("Metal buffer or destination pointer is null.");
  }
  const size_t buffer_len = static_cast<size_t>(buffer.length);
  if (buffer_offset > buffer_len || data_size > buffer_len - buffer_offset) {
    return absl::InvalidArgumentError("Read range exceeds Metal buffer length.");
  }
  @autoreleasepool {
    // If the buffer is already in shared storage mode, copy the data directly to
    // the host memory without creating an empty command buffer.
    if (buffer.storageMode == MTLStorageModeShared) {
      const uint8_t* contents = static_cast<const uint8_t*>([buffer contents]);
      if (contents == nullptr) {
        return absl::InternalError("Shared Metal buffer has null contents pointer.");
      }
      std::memcpy(data, contents + buffer_offset, data_size);
      return absl::OkStatus();
    }
    if (command_queue == nil) {
      return absl::InvalidArgumentError("Metal command queue is nil.");
    }
    // Create a temporary buffer with shared storage mode to be accessible by the
    // CPU.
    id<MTLBuffer> temp_buffer =
        [command_queue.device newBufferWithLength:data_size options:MTLResourceStorageModeShared];
    if (temp_buffer == nil || [temp_buffer contents] == nullptr) {
      return absl::ResourceExhaustedError("Failed to allocate shared staging Metal buffer.");
    }
    id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
    id<MTLBlitCommandEncoder> blitCommandEncoder = [command_buffer blitCommandEncoder];
    if (command_buffer == nil || blitCommandEncoder == nil) {
      return absl::InternalError("Failed to create Metal command buffer or blit encoder.");
    }

    // Enqueue a command to copy data from the source buffer to the temporary
    // buffer.
    [blitCommandEncoder copyFromBuffer:buffer
                          sourceOffset:buffer_offset
                              toBuffer:temp_buffer
                     destinationOffset:0
                                  size:data_size];
    [blitCommandEncoder endEncoding];

    // Commit the command buffer and wait for it to complete.
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if (command_buffer.status == MTLCommandBufferStatusError) {
      const char* err_msg =
          command_buffer.error && command_buffer.error.localizedDescription.UTF8String
              ? command_buffer.error.localizedDescription.UTF8String
              : "unknown error";
      ABSL_LOG(ERROR) << "Metal blit read command buffer failed: " << err_msg;
      return absl::InternalError("Metal blit read command buffer failed.");
    }

    // Copy the data from the temporary buffer to the host memory (data pointer).
    // The .contents property is accessible here because temp_buffer uses
    // MTLResourceStorageModeShared.
    std::memcpy(data, [temp_buffer contents], data_size);
  }
  return absl::OkStatus();
}

absl::Status WriteDataToBuffer(id<MTLBuffer> buffer, size_t buffer_offset,
                               id<MTLCommandQueue> command_queue, const void* data,
                               size_t data_size, bool wait_for_completion) {
  if (data_size == 0) {
    return absl::OkStatus();
  }
  if (buffer == nil || data == nullptr) {
    return absl::InvalidArgumentError("Metal buffer or source pointer is null.");
  }
  const size_t buffer_len = static_cast<size_t>(buffer.length);
  if (buffer_offset > buffer_len || data_size > buffer_len - buffer_offset) {
    return absl::InvalidArgumentError("Write range exceeds Metal buffer length.");
  }
  @autoreleasepool {
    // Check if CPU can access the memory directly.
    // Shared is always accessible. Managed (macOS) is also accessible.
    bool isAccessible = (buffer.storageMode == MTLStorageModeShared);

#if TARGET_OS_OSX
    if (buffer.storageMode == MTLStorageModeManaged) {
      isAccessible = true;
    }
#endif

    // Direct CPU Write
    if (isAccessible) {
      uint8_t* contents = static_cast<uint8_t*>([buffer contents]);
      if (contents == nullptr) {
        return absl::InternalError("CPU-accessible Metal buffer has null contents pointer.");
      }
      std::memcpy(contents + buffer_offset, data, data_size);

      // specific to macOS Managed buffers to inform GPU of changes
#if TARGET_OS_OSX
      if (buffer.storageMode == MTLStorageModeManaged) {
        [buffer didModifyRange:NSMakeRange(buffer_offset, data_size)];
      }
#endif
      return absl::OkStatus();
    }

    if (command_queue == nil) {
      return absl::InvalidArgumentError("Metal command queue is nil.");
    }
    // Fallback to using a temporary buffer if the buffer is not accessible.
    id<MTLBuffer> temp_buffer =
        [[command_queue device] newBufferWithBytes:data
                                            length:data_size
                                           options:MTLResourceStorageModeShared];
    if (temp_buffer == nil) {
      return absl::ResourceExhaustedError("Failed to allocate shared staging Metal buffer.");
    }

    id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
    id<MTLBlitCommandEncoder> blitCommandEncoder = [command_buffer blitCommandEncoder];
    if (command_buffer == nil || blitCommandEncoder == nil) {
      return absl::InternalError("Failed to create Metal command buffer or blit encoder.");
    }

    [blitCommandEncoder copyFromBuffer:temp_buffer
                          sourceOffset:0
                              toBuffer:buffer
                     destinationOffset:buffer_offset
                                  size:data_size];

    [blitCommandEncoder endEncoding];
    [command_buffer commit];

    if (wait_for_completion) {
      [command_buffer waitUntilCompleted];
      if (command_buffer.status == MTLCommandBufferStatusError) {
        const char* err_msg =
            command_buffer.error && command_buffer.error.localizedDescription.UTF8String
                ? command_buffer.error.localizedDescription.UTF8String
                : "unknown error";
        ABSL_LOG(ERROR) << "Metal blit write command buffer failed: " << err_msg;
        return absl::InternalError("Metal blit write command buffer failed.");
      }
    }
  }
  return absl::OkStatus();
}

// Downloads the GPU tensor contents into `memory_info->host_memory`.
absl::Status DownloadToHostMemory(MetalMemoryInfo& memory_info) {
  ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info.metal_tensor;
  id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
  if (memory_info.buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
    if (buffer == nil || static_cast<size_t>(buffer.length) < memory_info.packed_bytes) {
      return absl::InvalidArgumentError(
          "Metal buffer is missing or smaller than packed tensor size.");
    }
    return ReadDataFromBuffer(buffer, 0, memory_info.command_queue, memory_info.host_memory,
                              memory_info.packed_bytes);
  }

  // TODO: b/413431454 - Use Tensor Converter for better performance.
  const ::ml_drift::TensorStorageType storage_type = gpu_tensor.GetStorageType();
  const bool is_buffer_storage = storage_type == ::ml_drift::TensorStorageType::kBuffer ||
                                 storage_type == ::ml_drift::TensorStorageType::kImageBuffer;
  if (is_buffer_storage && buffer != nil && buffer.storageMode == MTLStorageModeShared) {
    if (!::litert::ml_drift::ConvertDataFromBuffer(
            gpu_tensor.GetBufferPointer(), static_cast<size_t>(buffer.length),
            gpu_tensor.GetDescriptor(), memory_info.host_memory, memory_info.packed_bytes,
            memory_info.tensor_type.element_type)) {
      return absl::InvalidArgumentError(
          "Failed to convert directly from shared Metal buffer (buffer may be undersized or "
          "descriptor incompatible).");
    }
    return absl::OkStatus();
  }
  ::ml_drift::TensorDescriptor descriptor_with_data = gpu_tensor.GetDescriptor();
  if (is_buffer_storage && buffer != nil) {
    if (static_cast<size_t>(buffer.length) < gpu_tensor.GetMemorySizeInBytes()) {
      return absl::InvalidArgumentError(
          "Metal buffer is smaller than tensor descriptor memory size.");
    }
    // ReadDataFromBuffer() copies shared buffers directly and blits private
    // buffers through a shared staging buffer. ToDescriptor() reads
    // `[buffer contents]`, which is nil for private buffers.
    std::vector<uint8_t> data(gpu_tensor.GetMemorySizeInBytes());
    if (absl::Status status =
            ReadDataFromBuffer(buffer, 0, memory_info.command_queue, data.data(), data.size());
        !status.ok()) {
      return status;
    }
    descriptor_with_data.SetData(std::move(data));
  } else {
    if (absl::Status status = gpu_tensor.ToDescriptor(&descriptor_with_data,
                                                      memory_info.metal_device);
        !status.ok()) {
      return status;
    }
  }
  ::litert::ml_drift::ConvertDataFromDescriptor(descriptor_with_data, memory_info.host_memory,
                                                memory_info.tensor_type.element_type);
  return absl::OkStatus();
}

}  // namespace

LiteRtStatus LiteRtCreateMetalMemory(LiteRtGpuDeviceId device_id, LiteRtGpuQueueId queue_id,
                                     const LiteRtRankedTensorType* tensor_type,
                                     LiteRtTensorBufferType buffer_type, size_t bytes,
                                     size_t packed_bytes, HwMemoryInfoPtr* metal_memory_info) {
  if (device_id == nullptr || queue_id == nullptr || tensor_type == nullptr ||
      metal_memory_info == nullptr) {
    ABSL_LOG(ERROR) << "Invalid arguments to LiteRtCreateMetalMemory";
    return kLiteRtStatusErrorInvalidArgument;
  }

  // Drain Objective-C autoreleased objects (e.g., id<MTLBuffer> returned by
  // GetBufferHandle() in UpdateRawHandle()) before returning to C++ callers
  // that may not run an NSRunLoop or outer @autoreleasepool.
  @autoreleasepool {
    absl::StatusOr<::ml_drift::TensorDescriptor> tensor_desc =
        ::litert::ml_drift::CreateTensorDescriptor(*tensor_type, buffer_type);
    if (!tensor_desc.ok()) {
      ABSL_LOG(ERROR) << "Failed to create tensor descriptor: " << tensor_desc.status();
      return kLiteRtStatusErrorUnsupported;
    }

    absl::Status absl_status = absl::OkStatus();
    id<MTLDevice> metal_device = (__bridge id<MTLDevice>)(device_id);
    id<MTLCommandQueue> command_queue = (__bridge id<MTLCommandQueue>)(queue_id);

    auto memory_info =
        std::make_unique<MetalMemoryInfo>(MetalMemoryInfo{.metal_tensor = {},
                                                          .owns_tensor = true,
                                                          .tensor_type = *tensor_type,
                                                          .buffer_type = buffer_type,
                                                          .packed_bytes = packed_bytes,
                                                          .host_memory = nullptr,
                                                          .lock_state = LockState::kUnlocked,
                                                          .is_direct_shared_lock = false,
                                                          .metal_device = metal_device,
                                                          .command_queue = command_queue});
    absl_status =
        ::ml_drift::metal::CreateTensor(metal_device, *tensor_desc, &memory_info->metal_tensor);
    if (absl_status.ok()) {
      // Returns `SpatialTensor*` as the `memory_handle`.
      memory_info->memory_handle = &memory_info->metal_tensor;
      UpdateRawHandle(memory_info.get());
      *metal_memory_info = memory_info.release();
    }
    LITERT_RETURN_IF_ERROR(absl_status);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtImportMetalMemory(LiteRtGpuDeviceId device_id, LiteRtGpuQueueId queue_id,
                                     const LiteRtRankedTensorType* tensor_type,
                                     LiteRtTensorBufferType buffer_type,
                                     HwMemoryHandle hw_buffer_handle, size_t bytes,
                                     size_t packed_bytes, HwMemoryInfoPtr* metal_memory_info) {
  if (hw_buffer_handle == nullptr || queue_id == nullptr || tensor_type == nullptr ||
      metal_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  @autoreleasepool {
    absl::StatusOr<::ml_drift::TensorDescriptor> tensor_desc =
        ::litert::ml_drift::CreateTensorDescriptor(*tensor_type, buffer_type);
    if (!tensor_desc.ok()) {
      ABSL_LOG(ERROR) << "Failed to create tensor descriptor for import: " << tensor_desc.status();
      return kLiteRtStatusErrorUnsupported;
    }

    absl::Status absl_status = absl::OkStatus();
    id<MTLDevice> metal_device = device_id ? (__bridge id<MTLDevice>)(device_id) : nil;
    id<MTLCommandQueue> command_queue = (__bridge id<MTLCommandQueue>)(queue_id);

    auto memory_info =
        std::make_unique<MetalMemoryInfo>(MetalMemoryInfo{.metal_tensor = {},
                                                          .owns_tensor = false,  // Set no ownership
                                                          .tensor_type = *tensor_type,
                                                          .buffer_type = buffer_type,
                                                          .packed_bytes = packed_bytes,
                                                          .host_memory = nullptr,
                                                          .lock_state = LockState::kUnlocked,
                                                          .is_direct_shared_lock = false,
                                                          .metal_device = metal_device,
                                                          .command_queue = command_queue});

    if (buffer_type == kLiteRtTensorBufferTypeMetalTextureFp16 ||
        buffer_type == kLiteRtTensorBufferTypeMetalTexture) {
      id<MTLTexture> metal_texture = (__bridge id<MTLTexture>)hw_buffer_handle;
      if (!metal_texture) {
        ABSL_LOG(ERROR) << "Passed-in HwMemoryHandle is not a valid MTLTexture.";
        absl_status =
            absl::InvalidArgumentError("Passed-in HwMemoryHandle is not a valid MTLTexture");
      } else {
        absl_status = ::ml_drift::metal::CreateTensorSharedTexture(metal_texture, *tensor_desc,
                                                                   &memory_info->metal_tensor);
      }
    } else if (buffer_type == kLiteRtTensorBufferTypeMetalBufferFp16 ||
               buffer_type == kLiteRtTensorBufferTypeMetalBuffer ||
               buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
      id<MTLBuffer> metal_buffer = (__bridge id<MTLBuffer>)hw_buffer_handle;
      if (metal_buffer == nil) {
        ABSL_LOG(ERROR) << "Passed-in HwMemoryHandle is not a valid MTLBuffer.";
        absl_status =
            absl::InvalidArgumentError("Passed-in HwMemoryHandle is not a valid MTLBuffer");
      } else {
        absl_status = ::ml_drift::metal::CreateTensorSharedBuffer(metal_buffer, *tensor_desc,
                                                                  &memory_info->metal_tensor);
      }
    } else {
      ABSL_LOG(ERROR) << "Unsupported buffer type for import: "
                      << litert::BufferTypeToString(buffer_type);
      absl_status = absl::UnimplementedError("Unsupported buffer type for import");
    }

    if (absl_status.ok()) {
      // Returns `SpatialTensor*` as the `memory_handle`.
      memory_info->memory_handle = &memory_info->metal_tensor;
      UpdateRawHandle(memory_info.get());
      *metal_memory_info = memory_info.release();
    }
    LITERT_RETURN_IF_ERROR(absl_status);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDestroyMetalMemory(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  @autoreleasepool {
    MetalMemoryInfo* memory_info = static_cast<MetalMemoryInfo*>(hw_memory_info);
    if (memory_info->host_memory != nullptr) {
      litert_aligned_free(memory_info->host_memory);
    }
    delete memory_info;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtUnlockMetalMemory(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  @autoreleasepool {
    MetalMemoryInfo* memory_info = static_cast<MetalMemoryInfo*>(hw_memory_info);
    LITERT_RETURN_IF_ERROR(memory_info->lock_state != LockState::kUnlocked,
                           litert::ErrorStatusBuilder(kLiteRtStatusErrorRuntimeFailure)
                               << "The Metal memory is already unlocked.");
    absl::Cleanup unlock = [&memory_info] {
      if (memory_info->host_memory != nullptr) {
        litert_aligned_free(memory_info->host_memory);
        memory_info->host_memory = nullptr;
      }
      memory_info->is_direct_shared_lock = false;
      memory_info->lock_state = LockState::kUnlocked;
    };

    // Direct zero-copy locks on shared packed buffers access the coherent
    // MTLStorageModeShared buffer directly; no staging copy is needed on unlock.
    if (memory_info->is_direct_shared_lock) {
      return kLiteRtStatusOk;
    }

    // Don't upload data if read only.
    if (memory_info->lock_state == LockState::kReadLocked) {
      return kLiteRtStatusOk;
    }

    // `command_queue` is never nil: LiteRtCreateMetalMemory() and
    // LiteRtImportMetalMemory() both reject a null `queue_id`.
    id<MTLCommandQueue> command_queue = memory_info->command_queue;
    ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info->metal_tensor;

    absl::Status absl_status = absl::OkStatus();
    if (memory_info->buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
      id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
      if (buffer == nil || static_cast<size_t>(buffer.length) < memory_info->packed_bytes) {
        absl_status = absl::InvalidArgumentError(
            "Metal buffer is missing or smaller than packed tensor size.");
      } else {
        absl_status = WriteDataToBuffer(buffer, 0, command_queue, memory_info->host_memory,
                                        memory_info->packed_bytes, false);
      }
    } else {
      id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
      const ::ml_drift::TensorStorageType storage_type = gpu_tensor.GetStorageType();
      const bool is_buffer_storage = storage_type == ::ml_drift::TensorStorageType::kBuffer ||
                                     storage_type == ::ml_drift::TensorStorageType::kImageBuffer;
      if (is_buffer_storage && buffer != nil && buffer.storageMode == MTLStorageModeShared) {
        // Convert directly into the coherent shared buffer without allocating an
        // intermediate descriptor copy.
        if (!::litert::ml_drift::ConvertDataToBuffer(
                memory_info->host_memory, memory_info->packed_bytes, gpu_tensor.GetDescriptor(),
                memory_info->tensor_type.element_type, gpu_tensor.GetBufferPointer(),
                static_cast<size_t>(buffer.length))) {
          absl_status = absl::InvalidArgumentError(
              "Failed to convert directly to shared Metal buffer (buffer may be undersized or "
              "descriptor incompatible).");
        }
      } else if (is_buffer_storage && (buffer == nil || static_cast<size_t>(buffer.length) <
                                                            gpu_tensor.GetMemorySizeInBytes())) {
        absl_status = absl::InvalidArgumentError(
            "Metal buffer is missing or smaller than tensor descriptor memory size.");
      } else {
        // TODO: b/413431454 - Use Tensor Converter for better performance.
        ::ml_drift::TensorDescriptor desc_with_data = gpu_tensor.GetDescriptor();
        ::litert::ml_drift::ConvertDataToDescriptor(memory_info->host_memory, desc_with_data,
                                                    memory_info->tensor_type.element_type);
        // Reuse the buffer's command queue instead of creating a new one per upload.
        absl_status = gpu_tensor.UploadDescriptorData(desc_with_data, command_queue,
                                                      /*wait_for_completion=*/true);
      }
    }
    LITERT_RETURN_IF_ERROR(absl_status);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtLockMetalMemory(HwMemoryInfoPtr hw_memory_info, LiteRtTensorBufferLockMode mode,
                                   void** host_memory_ptr) {
  if (hw_memory_info == nullptr || host_memory_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  @autoreleasepool {
    MetalMemoryInfo* memory_info = static_cast<MetalMemoryInfo*>(hw_memory_info);
    LITERT_RETURN_IF_ERROR(memory_info->lock_state == LockState::kUnlocked,
                           litert::ErrorStatusBuilder(kLiteRtStatusErrorRuntimeFailure)
                               << "The Metal memory is already locked.");

    LockState new_lock_state = litert::internal::ToLockState(mode);

    // Zero-copy fast path for CPU-visible packed MTLStorageModeShared buffers
    // (coherent on both Apple Silicon and discrete-GPU Macs): host layout
    // matches GPU layout 1:1, so expose the MTLBuffer contents pointer directly
    // instead of allocating a shadow copy and memcpy'ing.
    // Note: Under this path, a read lock aliases live GPU memory rather than
    // capturing an isolated snapshot; host writes made under a read lock reach
    // the GPU directly, and callers must synchronize in-flight GPU work before
    // reading.
    if (memory_info->buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked &&
        memory_info->host_memory == nullptr) {
      id<MTLBuffer> buffer = memory_info->metal_tensor.GetBufferHandle();
      void* direct_ptr = (buffer != nil && buffer.storageMode == MTLStorageModeShared)
                             ? memory_info->metal_tensor.GetBufferPointer()
                             : nullptr;
      if (direct_ptr != nullptr && memory_info->packed_bytes > 0 &&
          static_cast<size_t>(buffer.length) >= memory_info->packed_bytes &&
          (reinterpret_cast<uintptr_t>(direct_ptr) % LITERT_HOST_MEMORY_BUFFER_ALIGNMENT) == 0) {
        memory_info->is_direct_shared_lock = true;
        memory_info->lock_state = new_lock_state;
        *host_memory_ptr = direct_ptr;
        return kLiteRtStatusOk;
      }
    }

    // Fail fast before allocating a potentially large shadow buffer when the
    // backing MTLBuffer is missing or smaller than the required size.
    {
      const ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info->metal_tensor;
      id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
      if (memory_info->buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
        if (buffer == nil || static_cast<size_t>(buffer.length) < memory_info->packed_bytes) {
          return kLiteRtStatusErrorInvalidArgument;
        }
      } else {
        const ::ml_drift::TensorStorageType storage_type = gpu_tensor.GetStorageType();
        const bool is_buffer_storage = storage_type == ::ml_drift::TensorStorageType::kBuffer ||
                                       storage_type == ::ml_drift::TensorStorageType::kImageBuffer;
        if (is_buffer_storage && (buffer == nil || static_cast<size_t>(buffer.length) <
                                                       gpu_tensor.GetMemorySizeInBytes())) {
          return kLiteRtStatusErrorInvalidArgument;
        }
      }
    }

    const bool allocated_new_shadow = memory_info->host_memory == nullptr;
    if (allocated_new_shadow) {
      if (memory_info->packed_bytes == 0) {
        ABSL_LOG(ERROR) << "Packed bytes cannot be zero for host memory allocation";
        return kLiteRtStatusErrorInvalidArgument;
      }
      // Ensure the data is aligned.
      if (int rc = posix_memalign(&memory_info->host_memory, LITERT_HOST_MEMORY_BUFFER_ALIGNMENT,
                                  memory_info->packed_bytes);
          rc) {
        ABSL_LOG(ERROR) << "Failed to allocate aligned memory";
        return kLiteRtStatusErrorRuntimeFailure;
      }
    }
    auto cleanup_new_shadow = absl::MakeCleanup([&]() {
      if (allocated_new_shadow && memory_info->host_memory != nullptr) {
        litert_aligned_free(memory_info->host_memory);
        memory_info->host_memory = nullptr;
      }
    });

    // Skip the download for a write-only lock only if the host shadow already
    // holds the buffer contents. LiteRtUnlockMetalMemory() frees the shadow, so a
    // newly allocated one is uninitialized, and Unlock uploads the whole shadow.
    // Callers that update only part of the buffer under a write lock (e.g.
    // FillAttentionMask() after InitializeAttentionMask()) would otherwise
    // overwrite the rest of the GPU buffer with garbage.
    if (new_lock_state == LockState::kWriteLocked && !allocated_new_shadow) {
      std::move(cleanup_new_shadow).Cancel();
      memory_info->lock_state = new_lock_state;
      *host_memory_ptr = memory_info->host_memory;
      return kLiteRtStatusOk;
    }

    LITERT_RETURN_IF_ERROR(DownloadToHostMemory(*memory_info));

    std::move(cleanup_new_shadow).Cancel();
    memory_info->lock_state = new_lock_state;
    *host_memory_ptr = memory_info->host_memory;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtClearMetalMemory(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  MetalMemoryInfo* memory_info = static_cast<MetalMemoryInfo*>(hw_memory_info);
  absl::Status absl_status = absl::OkStatus();
  @autoreleasepool {
    id<MTLCommandQueue> command_queue = memory_info->command_queue;
    if (command_queue == nil) {
      ABSL_LOG(ERROR) << "Metal command queue is missing for clearing memory";
      return kLiteRtStatusErrorRuntimeFailure;
    }
    id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit_encoder = [command_buffer blitCommandEncoder];

    ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info->metal_tensor;
    // Temporary buffer to clear textures. Need to keep it until the queue is completed.
    ::ml_drift::metal::Buffer temp_buffer;
    if (auto buffer = gpu_tensor.GetBufferHandle(); buffer != nil) {
      [blit_encoder fillBuffer:buffer
                         range:NSMakeRange(0, gpu_tensor.GetMemorySizeInBytes())
                         value:0];
    } else if (auto texture = gpu_tensor.GetTextureHandle(); texture != nil) {
      // The zero source must cover the whole texture, which holds padded RGBA
      // texels, so size it from the pixel format and dimensions, not from
      // `packed_bytes` (the host-side size, which is smaller).
      const int pixel_size = ::ml_drift::metal::PixelFormatToSizeInBytes(texture.pixelFormat);
      if (pixel_size <= 0) {
        absl_status = absl::UnimplementedError("Unsupported texture pixel format for clearing");
      } else {
        const size_t bytes_per_row = static_cast<size_t>(pixel_size) * texture.width;
        const size_t bytes_per_image = bytes_per_row * texture.height;
        const size_t zero_bytes = bytes_per_image * texture.depth;
        absl_status = ::ml_drift::metal::CreateBuffer(zero_bytes, /*data=*/nullptr,
                                                      command_queue.device, &temp_buffer);
        if (absl_status.ok()) {
          [blit_encoder fillBuffer:temp_buffer.GetMemoryPtr()
                             range:NSMakeRange(0, zero_bytes)
                             value:0];
          // Every slice of a 2D array texture reuses the same zero image.
          for (NSUInteger slice = 0; slice < texture.arrayLength; ++slice) {
            [blit_encoder copyFromBuffer:temp_buffer.GetMemoryPtr()
                            sourceOffset:0
                       sourceBytesPerRow:bytes_per_row
                     sourceBytesPerImage:bytes_per_image
                              sourceSize:MTLSizeMake(texture.width, texture.height, texture.depth)
                               toTexture:texture
                        destinationSlice:slice
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
          }
        }
      }
    } else {
      absl_status = absl::UnimplementedError("Unsupported tensor spatial format");
    }
    // End encoding on every path: Metal requires it before the encoder is
    // released, even if the command buffer is never committed.
    [blit_encoder endEncoding];
    if (absl_status.ok()) {
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
    }
  }
  LITERT_RETURN_IF_ERROR(absl_status);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCopyKvCacheMetal(void* src_buffer_ptr, void* dst_buffer_ptr,
                                    int src_index_to_copy_on_prefill, int decode_batch_size,
                                    size_t src_buffer_size, size_t dst_buffer_size,
                                    void* command_queue_ptr) {
  if (!src_buffer_ptr || !dst_buffer_ptr || !command_queue_ptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  @autoreleasepool {
    id<MTLBuffer> src_buffer = (__bridge id<MTLBuffer>)src_buffer_ptr;
    id<MTLBuffer> dst_buffer = (__bridge id<MTLBuffer>)dst_buffer_ptr;
    id<MTLCommandQueue> command_queue = (__bridge id<MTLCommandQueue>)command_queue_ptr;

    id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit_encoder = [command_buffer blitCommandEncoder];

    if (src_index_to_copy_on_prefill >= 0) {
      // Reduce: copy only the cache content of the given index.
      size_t src_offset = src_index_to_copy_on_prefill * dst_buffer_size;
      [blit_encoder copyFromBuffer:src_buffer
                      sourceOffset:src_offset
                          toBuffer:dst_buffer
                 destinationOffset:0
                              size:dst_buffer_size];
    } else {
      // Broadcast: broadcast the KV cache contents to all the batches.
      for (int i = 0; i < decode_batch_size; ++i) {
        [blit_encoder copyFromBuffer:src_buffer
                        sourceOffset:0
                            toBuffer:dst_buffer
                   destinationOffset:i * src_buffer_size
                                size:src_buffer_size];
      }
    }

    [blit_encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCopyMetalMemory(HwMemoryInfoPtr dst_memory_info,
                                   HwMemoryInfoPtr src_memory_info) {
  if (dst_memory_info == nullptr || src_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  MetalMemoryInfo* dst_info = static_cast<MetalMemoryInfo*>(dst_memory_info);
  MetalMemoryInfo* src_info = static_cast<MetalMemoryInfo*>(src_memory_info);

  if (dst_info->lock_state != LockState::kUnlocked ||
      src_info->lock_state != LockState::kUnlocked) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  if (dst_info->buffer_type != src_info->buffer_type ||
      (dst_info->metal_device != nil && src_info->metal_device != nil &&
       dst_info->metal_device != src_info->metal_device)) {
    return kLiteRtStatusErrorUnsupported;
  }

  if (dst_info == src_info) {
    return kLiteRtStatusOk;
  }

  auto prepare_destination_and_sync_source = [&](id<MTLCommandQueue> target_queue) -> LiteRtStatus {
    if (src_info->command_queue != nil && src_info->command_queue != target_queue) {
      id<MTLCommandBuffer> src_barrier = [src_info->command_queue commandBuffer];
      if (src_barrier == nil) {
        ABSL_LOG(ERROR) << "Failed to create Metal command buffer to sync source queue.";
        return kLiteRtStatusErrorRuntimeFailure;
      }
      [src_barrier commit];
      [src_barrier waitUntilCompleted];
      if (src_barrier.status == MTLCommandBufferStatusError) {
        ABSL_LOG(ERROR) << "Failed waiting for Metal source command queue.";
        return kLiteRtStatusErrorRuntimeFailure;
      }
    }
    if (dst_info->host_memory != nullptr) {
      litert_aligned_free(dst_info->host_memory);
      dst_info->host_memory = nullptr;
    }
    return kLiteRtStatusOk;
  };

  @autoreleasepool {
    id<MTLCommandQueue> command_queue = dst_info->command_queue != nil
                                            ? dst_info->command_queue
                                            : src_info->command_queue;
    if (command_queue == nil) {
      ABSL_LOG(ERROR) << "Metal command queue is missing for copying memory";
      return kLiteRtStatusErrorRuntimeFailure;
    }

    if (id<MTLBuffer> dst_buffer = dst_info->metal_tensor.GetBufferHandle();
        dst_buffer != nil) {
      id<MTLBuffer> src_buffer = src_info->metal_tensor.GetBufferHandle();
      if (src_buffer == nil) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      if (dst_buffer.device != command_queue.device ||
          src_buffer.device != command_queue.device) {
        return kLiteRtStatusErrorUnsupported;
      }

      size_t copy_bytes = 0;
      if (dst_info->buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
        if (dst_info->packed_bytes != src_info->packed_bytes) {
          return kLiteRtStatusErrorInvalidArgument;
        }
        copy_bytes = dst_info->packed_bytes;
      } else {
        if (dst_info->metal_tensor.GetMemorySizeInBytes() !=
            src_info->metal_tensor.GetMemorySizeInBytes()) {
          return kLiteRtStatusErrorInvalidArgument;
        }
        copy_bytes = dst_info->metal_tensor.GetMemorySizeInBytes();
      }

      if (src_buffer.length < copy_bytes || dst_buffer.length < copy_bytes) {
        return kLiteRtStatusErrorInvalidArgument;
      }

      if (copy_bytes == 0 || src_buffer == dst_buffer) {
        return kLiteRtStatusOk;
      }
      if (LiteRtStatus sync_status = prepare_destination_and_sync_source(command_queue);
          sync_status != kLiteRtStatusOk) {
        return sync_status;
      }

      id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
      id<MTLBlitCommandEncoder> blit_encoder =
          [command_buffer blitCommandEncoder];
      if (command_buffer == nil || blit_encoder == nil) {
        ABSL_LOG(ERROR)
            << "Failed to create Metal command buffer or blit encoder.";
        return kLiteRtStatusErrorRuntimeFailure;
      }
      [blit_encoder copyFromBuffer:src_buffer
                      sourceOffset:0
                          toBuffer:dst_buffer
                 destinationOffset:0
                              size:copy_bytes];
#if TARGET_OS_OSX
      if (dst_buffer.storageMode == MTLStorageModeManaged) {
        [blit_encoder synchronizeResource:dst_buffer];
      }
#endif
      [blit_encoder endEncoding];
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if (command_buffer.status == MTLCommandBufferStatusError) {
        const char* err_msg =
            command_buffer.error &&
                    command_buffer.error.localizedDescription.UTF8String
                ? command_buffer.error.localizedDescription.UTF8String
                : "unknown error";
        ABSL_LOG(ERROR) << "Metal blit copy command buffer failed: " << err_msg;
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return kLiteRtStatusOk;
    }

    if (id<MTLTexture> dst_texture = dst_info->metal_tensor.GetTextureHandle();
        dst_texture != nil) {
      id<MTLTexture> src_texture = src_info->metal_tensor.GetTextureHandle();
      if (src_texture == nil) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      if (dst_texture.device != command_queue.device ||
          src_texture.device != command_queue.device) {
        return kLiteRtStatusErrorUnsupported;
      }
      if (dst_texture.textureType != src_texture.textureType ||
          dst_texture.width != src_texture.width || dst_texture.height != src_texture.height ||
          dst_texture.depth != src_texture.depth ||
          dst_texture.arrayLength != src_texture.arrayLength ||
          dst_texture.pixelFormat != src_texture.pixelFormat) {
        return kLiteRtStatusErrorInvalidArgument;
      }

      if (src_texture == dst_texture || dst_texture.width == 0 ||
          dst_texture.height == 0 || dst_texture.depth == 0 ||
          dst_texture.arrayLength == 0) {
        return kLiteRtStatusOk;
      }
      if (LiteRtStatus sync_status = prepare_destination_and_sync_source(command_queue);
          sync_status != kLiteRtStatusOk) {
        return sync_status;
      }

      id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
      id<MTLBlitCommandEncoder> blit_encoder =
          [command_buffer blitCommandEncoder];
      if (command_buffer == nil || blit_encoder == nil) {
        ABSL_LOG(ERROR)
            << "Failed to create Metal command buffer or blit encoder.";
        return kLiteRtStatusErrorRuntimeFailure;
      }
      const MTLSize copy_size =
          MTLSizeMake(dst_texture.width, dst_texture.height, dst_texture.depth);
      const MTLOrigin zero_origin = MTLOriginMake(0, 0, 0);
      for (NSUInteger slice = 0; slice < dst_texture.arrayLength; ++slice) {
        [blit_encoder copyFromTexture:src_texture
                          sourceSlice:slice
                          sourceLevel:0
                         sourceOrigin:zero_origin
                           sourceSize:copy_size
                            toTexture:dst_texture
                     destinationSlice:slice
                     destinationLevel:0
                    destinationOrigin:zero_origin];
      }
#if TARGET_OS_OSX
      if (dst_texture.storageMode == MTLStorageModeManaged) {
        [blit_encoder synchronizeResource:dst_texture];
      }
#endif
      [blit_encoder endEncoding];
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if (command_buffer.status == MTLCommandBufferStatusError) {
        const char* err_msg =
            command_buffer.error &&
                    command_buffer.error.localizedDescription.UTF8String
                ? command_buffer.error.localizedDescription.UTF8String
                : "unknown error";
        ABSL_LOG(ERROR) << "Metal blit texture copy command buffer failed: "
                        << err_msg;
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return kLiteRtStatusOk;
    }

    return kLiteRtStatusErrorUnsupported;
  }
}
