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
  bool host_memory_is_direct;
  LockState lock_state;
  // Managed through ARC. ARC retains the underlying Objective-C objects during assignment
  // to these strong members, ensuring they remain alive as long as this struct is alive.
  id<MTLDevice> metal_device;
  id<MTLCommandQueue> command_queue;
};

struct Bytes16 {
  uint64_t lo;
  uint64_t hi;
};

// Returns element size in bytes if host and GPU element representations match
// identically (no dtype conversion or sub-byte packing needed), else 0.
size_t MatchingElementSize(LiteRtElementType host_type, ::ml_drift::DataType gpu_type) {
  switch (host_type) {
    case kLiteRtElementTypeBool:
      return gpu_type == ::ml_drift::DataType::kBool ? 1 : 0;
    case kLiteRtElementTypeInt8:
      return gpu_type == ::ml_drift::DataType::kInt8 ? 1 : 0;
    case kLiteRtElementTypeUInt8:
      return gpu_type == ::ml_drift::DataType::kUint8 ? 1 : 0;
    case kLiteRtElementTypeFloat16:
      return gpu_type == ::ml_drift::DataType::kFloat16 ? 2 : 0;
    case kLiteRtElementTypeInt16:
      return gpu_type == ::ml_drift::DataType::kInt16 ? 2 : 0;
    case kLiteRtElementTypeUInt16:
      return gpu_type == ::ml_drift::DataType::kUint16 ? 2 : 0;
    case kLiteRtElementTypeFloat32:
      return gpu_type == ::ml_drift::DataType::kFloat32 ? 4 : 0;
    case kLiteRtElementTypeInt32:
      return gpu_type == ::ml_drift::DataType::kInt32 ? 4 : 0;
    case kLiteRtElementTypeUInt32:
      return gpu_type == ::ml_drift::DataType::kUint32 ? 4 : 0;
    case kLiteRtElementTypeInt64:
      return gpu_type == ::ml_drift::DataType::kInt64 ? 8 : 0;
    case kLiteRtElementTypeUInt64:
      return gpu_type == ::ml_drift::DataType::kUint64 ? 8 : 0;
    default:
      return 0;
  }
}

bool IsSharedBufferStorage(const ::ml_drift::metal::MetalSpatialTensor& gpu_tensor) {
  id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
  if (buffer == nil || buffer.storageMode != MTLStorageModeShared) {
    return false;
  }
  const ::ml_drift::TensorStorageType storage_type = gpu_tensor.GetStorageType();
  return storage_type == ::ml_drift::TensorStorageType::kBuffer ||
         storage_type == ::ml_drift::TensorStorageType::kImageBuffer;
}

// Returns true when `gpu_tensor`'s shared MTLBuffer has the exact same element
// layout as packed linear host memory and can be mapped directly without a
// shadow allocation or copy.
bool CanUseDirectSharedBuffer(const MetalMemoryInfo& memory_info) {
  if (memory_info.packed_bytes == 0) {
    return false;
  }
  const ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info.metal_tensor;
  if (gpu_tensor.GetMemorySizeInBytes() < memory_info.packed_bytes) {
    return false;
  }
  id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
  if (buffer == nil || buffer.storageMode != MTLStorageModeShared ||
      gpu_tensor.GetBufferPointer() == nullptr) {
    return false;
  }
  if (memory_info.buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
    return true;
  }
  if (!IsSharedBufferStorage(gpu_tensor)) {
    return false;
  }
  const ::ml_drift::TensorDescriptor& desc = gpu_tensor.GetDescriptor();
  if (MatchingElementSize(memory_info.tensor_type.element_type, desc.GetDataType()) == 0) {
    return false;
  }
  const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
  if (shape.b != 1 || shape.d != 1) {
    return false;
  }
  if (desc.IsCC4Layout()) {
    return shape.c % 4 == 0;
  }
  // In kDCHWBC4 (`((s * H + y) * W + x) * 4 + sub_c`), layout matches linear
  // HWC when H == 1 && W == 1 (all 1-token decode tensors) or when C == 4
  // (single channel slice S == 1, no padding).
  return (shape.h == 1 && shape.w == 1) || shape.c == 4;
}

// Cache-tiled out-of-place transpose of a [rows, cols] matrix of `Vec4` into
// [cols, rows]. Padding the stack tile by +1 column avoids L1 set conflicts on
// power-of-two strides while keeping both global reads and writes sequential.
template <typename Vec4>
void TransposeTiled(const Vec4* src, Vec4* dst, int rows, int cols) {
  constexpr int kTile = 32;
  Vec4 tile[kTile][kTile + 1];
  for (int r0 = 0; r0 < rows; r0 += kTile) {
    const int r_cnt = std::min(kTile, rows - r0);
    for (int c0 = 0; c0 < cols; c0 += kTile) {
      const int c_cnt = std::min(kTile, cols - c0);
      for (int dr = 0; dr < r_cnt; ++dr) {
        const Vec4* src_row = src + static_cast<size_t>(r0 + dr) * cols + c0;
        for (int dc = 0; dc < c_cnt; ++dc) {
          tile[dr][dc] = src_row[dc];
        }
      }
      for (int dc = 0; dc < c_cnt; ++dc) {
        Vec4* dst_row = dst + static_cast<size_t>(c0 + dc) * rows + r0;
        for (int dr = 0; dr < r_cnt; ++dr) {
          dst_row[dr] = tile[dr][dc];
        }
      }
    }
  }
}

// Fast direct tiled pack/unpack between linear host memory and a shared
// kDCHWBC4 MTLBuffer when B == 1, D == 1, C % 4 == 0, and element types match.
// Avoids allocating an intermediate TensorDescriptor buffer and eliminates
// cache/TLB-thrashing strided loops.
bool TryDirectTiledSharedTransfer(const MetalMemoryInfo& memory_info, bool host_to_gpu) {
  if (memory_info.buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
    return false;
  }
  const ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info.metal_tensor;
  if (!IsSharedBufferStorage(gpu_tensor) || gpu_tensor.GetBufferPointer() == nullptr) {
    return false;
  }
  const ::ml_drift::TensorDescriptor& desc = gpu_tensor.GetDescriptor();
  if (desc.IsCC4Layout()) {
    return false;
  }
  const size_t elem_size =
      MatchingElementSize(memory_info.tensor_type.element_type, desc.GetDataType());
  if (elem_size != 1 && elem_size != 2 && elem_size != 4) {
    return false;
  }
  const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
  if (shape.b != 1 || shape.d != 1 || shape.c <= 0 || shape.c % 4 != 0) {
    return false;
  }
  const int rows = shape.h * shape.w;
  const int slices = shape.c / 4;
  const size_t total_bytes =
      static_cast<size_t>(rows) * static_cast<size_t>(slices) * 4 * elem_size;
  if (total_bytes != memory_info.packed_bytes || total_bytes > gpu_tensor.GetMemorySizeInBytes()) {
    return false;
  }
  void* host_ptr = memory_info.host_memory;
  void* gpu_ptr = gpu_tensor.GetBufferPointer();
  if (elem_size == 1) {
    if (host_to_gpu) {
      TransposeTiled(static_cast<const uint32_t*>(host_ptr), static_cast<uint32_t*>(gpu_ptr), rows,
                     slices);
    } else {
      TransposeTiled(static_cast<const uint32_t*>(gpu_ptr), static_cast<uint32_t*>(host_ptr),
                     slices, rows);
    }
  } else if (elem_size == 2) {
    if (host_to_gpu) {
      TransposeTiled(static_cast<const uint64_t*>(host_ptr), static_cast<uint64_t*>(gpu_ptr), rows,
                     slices);
    } else {
      TransposeTiled(static_cast<const uint64_t*>(gpu_ptr), static_cast<uint64_t*>(host_ptr),
                     slices, rows);
    }
  } else {
    if (host_to_gpu) {
      TransposeTiled(static_cast<const Bytes16*>(host_ptr), static_cast<Bytes16*>(gpu_ptr), rows,
                     slices);
    } else {
      TransposeTiled(static_cast<const Bytes16*>(gpu_ptr), static_cast<Bytes16*>(host_ptr), slices,
                     rows);
    }
  }
  return true;
}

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
void ReadDataFromBuffer(id<MTLBuffer> buffer, int buffer_offset, id<MTLCommandQueue> command_queue,
                        void* data, int data_size) {
  @autoreleasepool {
    // If the buffer is already in shared storage mode, copy the data directly to
    // the host memory without creating an empty command buffer.
    if (buffer.storageMode == MTLStorageModeShared) {
      std::memcpy(data, reinterpret_cast<uint8_t*>([buffer contents]) + buffer_offset, data_size);
      return;
    }
    id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
    // Create a temporary buffer with shared storage mode to be accessible by the
    // CPU.
    id<MTLBuffer> temp_buffer =
        [command_queue.device newBufferWithLength:data_size options:MTLResourceStorageModeShared];

    id<MTLBlitCommandEncoder> blitCommandEncoder = [command_buffer blitCommandEncoder];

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

    // Copy the data from the temporary buffer to the host memory (data pointer).
    // The .contents property is accessible here because temp_buffer uses
    // MTLResourceStorageModeShared.
    std::memcpy(data, [temp_buffer contents], data_size);
  }
}

void WriteDataToBuffer(id<MTLBuffer> buffer, int buffer_offset, id<MTLCommandQueue> command_queue,
                       const void* data, int data_size, bool wait_for_completion) {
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
    uint8_t* contents = (uint8_t*)[buffer contents];
    std::memcpy(contents + buffer_offset, data, data_size);

    // specific to macOS Managed buffers to inform GPU of changes
#if TARGET_OS_OSX
    if (buffer.storageMode == MTLStorageModeManaged) {
      [buffer didModifyRange:NSMakeRange(buffer_offset, data_size)];
    }
#endif
    return;
  }

  // Fallback to using a temporary buffer if the buffer is not accessible.
  id<MTLBuffer> temp_buffer =
      [[command_queue device] newBufferWithBytes:data
                                          length:data_size
                                         options:MTLResourceStorageModeShared];

  id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
  id<MTLBlitCommandEncoder> blitCommandEncoder = [command_buffer blitCommandEncoder];

  [blitCommandEncoder copyFromBuffer:temp_buffer
                        sourceOffset:0
                            toBuffer:buffer
                   destinationOffset:buffer_offset
                                size:data_size];

  [blitCommandEncoder endEncoding];
  [command_buffer commit];

  if (wait_for_completion) {
    [command_buffer waitUntilCompleted];
  }
  }
}

// Downloads the GPU tensor contents into `memory_info->host_memory`.
absl::Status DownloadToHostMemory(MetalMemoryInfo& memory_info) {
  ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info.metal_tensor;
  id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
  if (memory_info.buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
    ReadDataFromBuffer(buffer, 0, memory_info.command_queue, memory_info.host_memory,
                       memory_info.packed_bytes);
    return absl::OkStatus();
  }
  if (TryDirectTiledSharedTransfer(memory_info, /*host_to_gpu=*/false)) {
    return absl::OkStatus();
  }

  // TODO: b/413431454 - Use Tensor Converter for better performance.
  ::ml_drift::TensorDescriptor descriptor_with_data = gpu_tensor.GetDescriptor();
  const ::ml_drift::TensorStorageType storage_type = gpu_tensor.GetStorageType();
  const bool is_buffer_storage = storage_type == ::ml_drift::TensorStorageType::kBuffer ||
                                 storage_type == ::ml_drift::TensorStorageType::kImageBuffer;
  if (is_buffer_storage && buffer != nil) {
    // ReadDataFromBuffer() copies shared buffers directly and blits private
    // buffers through a shared staging buffer. ToDescriptor() reads
    // `[buffer contents]`, which is nil for private buffers.
    std::vector<uint8_t> data(gpu_tensor.GetMemorySizeInBytes());
    ReadDataFromBuffer(buffer, 0, memory_info.command_queue, data.data(), data.size());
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
                                                          .host_memory_is_direct = false,
                                                          .lock_state = LockState::kUnlocked,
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
                                                          .host_memory_is_direct = false,
                                                          .lock_state = LockState::kUnlocked,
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
    if (memory_info->host_memory != nullptr && !memory_info->host_memory_is_direct) {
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
      if (memory_info->host_memory != nullptr && !memory_info->host_memory_is_direct) {
        litert_aligned_free(memory_info->host_memory);
      }
      memory_info->host_memory = nullptr;
      memory_info->host_memory_is_direct = false;
      memory_info->lock_state = LockState::kUnlocked;
    };

    // Don't upload data if read only.
    if (memory_info->lock_state == LockState::kReadLocked) {
      return kLiteRtStatusOk;
    }

    // Direct zero-copy mapping: writes went straight into `[buffer contents]`.
    if (memory_info->host_memory_is_direct) {
      if (memory_info->buffer_type != kLiteRtTensorBufferTypeMetalBufferPacked) {
        const ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info->metal_tensor;
        const ::ml_drift::TensorDescriptor& desc = gpu_tensor.GetDescriptor();
        const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
        const size_t elem_size =
            MatchingElementSize(memory_info->tensor_type.element_type, desc.GetDataType());
        if (shape.h == 1 && shape.w == 1 && shape.c % 4 != 0 && elem_size > 0 &&
            gpu_tensor.GetBufferPointer() != nullptr) {
          const size_t pad_bytes = (4 - (shape.c % 4)) * elem_size;
          const size_t gpu_bytes = gpu_tensor.GetMemorySizeInBytes();
          if (memory_info->packed_bytes < gpu_bytes) {
            const size_t to_zero = std::min(pad_bytes, gpu_bytes - memory_info->packed_bytes);
            std::memset(
                static_cast<uint8_t*>(gpu_tensor.GetBufferPointer()) + memory_info->packed_bytes, 0,
                to_zero);
          }
        }
      }
      return kLiteRtStatusOk;
    }

    // `command_queue` is never nil: LiteRtCreateMetalMemory() and
    // LiteRtImportMetalMemory() both reject a null `queue_id`.
    id<MTLCommandQueue> command_queue = memory_info->command_queue;
    ::ml_drift::metal::MetalSpatialTensor& gpu_tensor = memory_info->metal_tensor;

    absl::Status absl_status = absl::OkStatus();
    if (memory_info->buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked) {
      WriteDataToBuffer(gpu_tensor.GetBufferHandle(), 0, command_queue, memory_info->host_memory,
                        memory_info->packed_bytes, false);
    } else if (TryDirectTiledSharedTransfer(*memory_info, /*host_to_gpu=*/true)) {
      return kLiteRtStatusOk;
    } else {
      // TODO: b/413431454 - Use Tensor Converter for better performance.
      ::ml_drift::TensorDescriptor desc_with_data = gpu_tensor.GetDescriptor();
      ::litert::ml_drift::ConvertDataToDescriptor(memory_info->host_memory, desc_with_data,
                                                  memory_info->tensor_type.element_type);
      id<MTLBuffer> buffer = gpu_tensor.GetBufferHandle();
      const ::ml_drift::TensorStorageType storage_type = gpu_tensor.GetStorageType();
      const bool is_buffer_storage = storage_type == ::ml_drift::TensorStorageType::kBuffer ||
                                     storage_type == ::ml_drift::TensorStorageType::kImageBuffer;
      if (is_buffer_storage && buffer != nil && buffer.storageMode == MTLStorageModeShared) {
        // The buffer is CPU-visible (e.g. unified memory on Apple silicon), so
        // write the converted data in place. UploadDescriptorData() creates a new
        // command queue and a temporary buffer, then blits and waits for the GPU
        // on every unlock, which adds a GPU round trip to each input write (e.g.
        // per LLM decode step).
        const auto data = desc_with_data.GetData();
        std::memcpy(gpu_tensor.GetBufferPointer(), data.data(),
                    std::min<size_t>(data.size(), gpu_tensor.GetMemorySizeInBytes()));
      } else {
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

    if (CanUseDirectSharedBuffer(*memory_info)) {
      memory_info->host_memory = memory_info->metal_tensor.GetBufferPointer();
      memory_info->host_memory_is_direct = true;
      *host_memory_ptr = memory_info->host_memory;
      memory_info->lock_state = new_lock_state;
      return kLiteRtStatusOk;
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
    *host_memory_ptr = memory_info->host_memory;

    // Skip the download for a write-only lock only if the host shadow already
    // holds the buffer contents. LiteRtUnlockMetalMemory() frees the shadow, so a
    // newly allocated one is uninitialized, and Unlock uploads the whole shadow.
    // Callers that update only part of the buffer under a write lock (e.g.
    // FillAttentionMask() after InitializeAttentionMask()) would otherwise
    // overwrite the rest of the GPU buffer with garbage.
    if (new_lock_state == LockState::kWriteLocked && !allocated_new_shadow) {
      memory_info->lock_state = new_lock_state;
      return kLiteRtStatusOk;
    }

    LITERT_RETURN_IF_ERROR(DownloadToHostMemory(*memory_info));

    memory_info->lock_state = new_lock_state;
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
