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

#ifndef ODML_LITERT_LITERT_VENDORS_AMLOGIC_DISPATCH_AMLOGIC_TENSOR_BUFFER_H_
#define ODML_LITERT_LITERT_VENDORS_AMLOGIC_DISPATCH_AMLOGIC_TENSOR_BUFFER_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"

/// @file
/// @brief Amlogic custom tensor buffer (type 103) backed by DMA-BUF.
///
/// Vendor buffer type IDs in 100..199 (not added to LiteRtTensorBufferType):
///   100: UserCustomBuffer / OpenVINO
///   101: NVIDIA CUDA
///   102: reserved (Apple CoreAI in other trees)
///   103: Amlogic DMA

inline constexpr LiteRtTensorBufferType kAmlogicDmaTensorBufferType =
    static_cast<LiteRtTensorBufferType>(
        kLiteRtTensorBufferTypeUserCustomBuffer + 3);  // 103

inline constexpr size_t kAmlogicDmaPageSize = 4096;

inline size_t AmlogicDmaPageAlign(size_t bytes) {
  return (bytes + (kAmlogicDmaPageSize - 1)) & ~(kAmlogicDmaPageSize - 1);
}

/// DMA-BUF allocation owned or imported by the custom buffer handlers.
/// `HwMemoryInfo::memory_handle` points at this object.
struct AmlogicDmaTensorBuffer {
  HwMemoryInfo hw_memory_info;
  int fd = -1;
  void* mapped_addr = nullptr;
  size_t size = 0;
  bool owns_buffer = false;
  int lock_count = 0;
};

/// Resolves a custom tensor-buffer handle to the Amlogic DMA object.
AmlogicDmaTensorBuffer* GetAmlogicDmaTensorBuffer(HwMemoryHandle handle);

LiteRtStatus CreateAmlogicDmaTensorBuffer(
    LiteRtGpuDeviceId device_id, LiteRtGpuQueueId queue_id,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferType buffer_type, size_t bytes, size_t packed_bytes,
    HwMemoryInfoPtr* hw_memory_info);

LiteRtStatus DestroyAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info);

LiteRtStatus LockAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info,
                                        LiteRtTensorBufferLockMode mode,
                                        void** host_memory_ptr);

LiteRtStatus UnlockAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info);

LiteRtStatus ClearAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info);

/// Sync CPU caches for a DMA-BUF. No-op when `fd` is invalid.
LiteRtStatus SyncAmlogicDmaTensorBuffer(AmlogicDmaTensorBuffer* buffer,
                                        bool start, bool read, bool write);

const LiteRtCustomTensorBufferHandlersDef_V1&
GetAmlogicDmaTensorBufferHandlers();

#endif  // ODML_LITERT_LITERT_VENDORS_AMLOGIC_DISPATCH_AMLOGIC_TENSOR_BUFFER_H_
