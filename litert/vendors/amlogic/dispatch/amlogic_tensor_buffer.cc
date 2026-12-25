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

#include "litert/vendors/amlogic/dispatch/amlogic_tensor_buffer.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <new>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_environment_options.h"

namespace {

// DMA heap allocation ABI, also usable with older platform headers.
struct dma_heap_allocation_data {
  uint64_t len;
  uint32_t fd;
  uint32_t fd_flags;
  uint64_t heap_flags;
};

#define DMA_HEAP_IOCTL_BASE 'H'
#define DMA_HEAP_IOCTL_ALLOC \
  _IOWR(DMA_HEAP_IOCTL_BASE, 0, struct dma_heap_allocation_data)

struct dma_buf_sync {
  uint64_t flags;
};

#define DMA_BUF_SYNC_READ (1 << 0)
#define DMA_BUF_SYNC_WRITE (2 << 0)
#define DMA_BUF_SYNC_RW (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)
#define DMA_BUF_SYNC_START (0 << 2)
#define DMA_BUF_SYNC_END (1 << 2)
#define DMA_BUF_BASE 'b'
#define DMA_BUF_IOCTL_SYNC _IOW(DMA_BUF_BASE, 0, struct dma_buf_sync)

constexpr char kDmaHeapSystem[] = "/dev/dma_heap/system";

int AllocDmaBufFd(size_t size) {
  const int heap_fd = open(kDmaHeapSystem, O_RDWR | O_CLOEXEC);
  if (heap_fd < 0) {
    LITERT_LOG(LITERT_ERROR, "Failed to open %s: %s", kDmaHeapSystem,
               strerror(errno));
    return -1;
  }

  dma_heap_allocation_data data = {};
  data.len = size;
  data.fd_flags = O_CLOEXEC | O_RDWR;
  data.heap_flags = 0;
  if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) < 0) {
    LITERT_LOG(LITERT_ERROR, "DMA_HEAP_IOCTL_ALLOC failed size=%zu: %s", size,
               strerror(errno));
    close(heap_fd);
    return -1;
  }
  close(heap_fd);
  return static_cast<int>(data.fd);
}

void FreeOwnedBuffer(AmlogicDmaTensorBuffer* buffer) {
  if (buffer == nullptr) {
    return;
  }
  if (buffer->mapped_addr != nullptr && buffer->mapped_addr != MAP_FAILED &&
      buffer->size > 0) {
    munmap(buffer->mapped_addr, buffer->size);
  }
  buffer->mapped_addr = nullptr;
  if (buffer->owns_buffer && buffer->fd >= 0) {
    close(buffer->fd);
  }
  buffer->fd = -1;
}

uint64_t SyncRwFlags(bool read, bool write) {
  if (read && write) {
    return DMA_BUF_SYNC_RW;
  }
  if (write) {
    return DMA_BUF_SYNC_WRITE;
  }
  return DMA_BUF_SYNC_READ;
}

}  // namespace

AmlogicDmaTensorBuffer* GetAmlogicDmaTensorBuffer(HwMemoryHandle handle) {
  return static_cast<AmlogicDmaTensorBuffer*>(handle);
}

LiteRtStatus SyncAmlogicDmaTensorBuffer(AmlogicDmaTensorBuffer* buffer,
                                        bool start, bool read, bool write) {
  if (buffer == nullptr || buffer->fd < 0) {
    return kLiteRtStatusOk;
  }
  dma_buf_sync sync = {};
  sync.flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) |
               SyncRwFlags(read, write);
  if (ioctl(buffer->fd, DMA_BUF_IOCTL_SYNC, &sync) < 0) {
    LITERT_LOG(LITERT_ERROR, "DMA_BUF_IOCTL_SYNC failed fd=%d: %s", buffer->fd,
               strerror(errno));
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus CreateAmlogicDmaTensorBuffer(
    LiteRtGpuDeviceId device_id, LiteRtGpuQueueId queue_id,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferType buffer_type, size_t bytes, size_t packed_bytes,
    HwMemoryInfoPtr* hw_memory_info) {
  (void)device_id;
  (void)queue_id;
  (void)tensor_type;
  if (hw_memory_info == nullptr ||
      buffer_type != kAmlogicDmaTensorBufferType) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  const size_t alloc_bytes =
      AmlogicDmaPageAlign(bytes != 0 ? bytes : packed_bytes);
  if (alloc_bytes == 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto* buffer = new (std::nothrow) AmlogicDmaTensorBuffer();
  if (buffer == nullptr) {
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }

  const int fd = AllocDmaBufFd(alloc_bytes);
  if (fd < 0) {
    delete buffer;
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }

  void* mapped = mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                      fd, 0);
  if (mapped == MAP_FAILED) {
    LITERT_LOG(LITERT_ERROR, "mmap DMA-BUF failed fd=%d size=%zu: %s", fd,
               alloc_bytes, strerror(errno));
    close(fd);
    delete buffer;
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }

  buffer->fd = fd;
  buffer->mapped_addr = mapped;
  buffer->size = alloc_bytes;
  buffer->owns_buffer = true;
  buffer->hw_memory_info.memory_handle = buffer;
  buffer->hw_memory_info.raw_handle = mapped;
  *hw_memory_info = &buffer->hw_memory_info;
  LITERT_LOG(LITERT_DEBUG,
             "[AML] Alloc DMA TensorBuffer type=%d bytes=%zu packed=%zu "
             "alloc=%zu fd=%d mapped=%p",
             static_cast<int>(buffer_type), bytes, packed_bytes, alloc_bytes, fd,
             mapped);
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusOk;
  }
  auto* buffer = GetAmlogicDmaTensorBuffer(hw_memory_info->memory_handle);
  if (buffer == nullptr) {
    return kLiteRtStatusOk;
  }
  FreeOwnedBuffer(buffer);
  delete buffer;
  return kLiteRtStatusOk;
}

LiteRtStatus LockAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info,
                                        LiteRtTensorBufferLockMode mode,
                                        void** host_memory_ptr) {
  if (hw_memory_info == nullptr || host_memory_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* buffer = GetAmlogicDmaTensorBuffer(hw_memory_info->memory_handle);
  if (buffer == nullptr || buffer->mapped_addr == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  const bool read = mode == kLiteRtTensorBufferLockModeRead ||
                    mode == kLiteRtTensorBufferLockModeReadWrite;
  const bool write = mode == kLiteRtTensorBufferLockModeWrite ||
                     mode == kLiteRtTensorBufferLockModeReadWrite;
  if (buffer->lock_count == 0) {
    if (auto status = SyncAmlogicDmaTensorBuffer(buffer, /*start=*/true, read,
                                                 write);
        status != kLiteRtStatusOk) {
      return status;
    }
  }
  ++buffer->lock_count;
  *host_memory_ptr = buffer->mapped_addr;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* buffer = GetAmlogicDmaTensorBuffer(hw_memory_info->memory_handle);
  if (buffer == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  if (buffer->lock_count <= 0) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  --buffer->lock_count;
  if (buffer->lock_count == 0) {
    return SyncAmlogicDmaTensorBuffer(buffer, /*start=*/false, /*read=*/true,
                                      /*write=*/true);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus ClearAmlogicDmaTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* buffer = GetAmlogicDmaTensorBuffer(hw_memory_info->memory_handle);
  if (buffer == nullptr || buffer->mapped_addr == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  if (auto status = SyncAmlogicDmaTensorBuffer(buffer, /*start=*/true,
                                               /*read=*/false, /*write=*/true);
      status != kLiteRtStatusOk) {
    return status;
  }
  memset(buffer->mapped_addr, 0, buffer->size);
  return SyncAmlogicDmaTensorBuffer(buffer, /*start=*/false, /*read=*/false,
                                    /*write=*/true);
}

const LiteRtCustomTensorBufferHandlersDef_V1&
GetAmlogicDmaTensorBufferHandlers() {
  static const LiteRtCustomTensorBufferHandlersDef_V1 kHandlers = {
      /*.abi_header=*/{
          /*.struct_size=*/sizeof(LiteRtCustomTensorBufferHandlersDef_V1),
          /*.major_version=*/1,
          /*.minor_version=*/0,
          /*.reserved=*/0,
      },
      /*.create_func=*/CreateAmlogicDmaTensorBuffer,
      /*.destroy_func=*/DestroyAmlogicDmaTensorBuffer,
      /*.lock_func=*/LockAmlogicDmaTensorBuffer,
      /*.unlock_func=*/UnlockAmlogicDmaTensorBuffer,
      /*.clear_func=*/ClearAmlogicDmaTensorBuffer,
      /*.import_func=*/nullptr,
      /*.device_tag=*/kLiteRtEnvOptionTagNull,
      /*.queue_tag=*/kLiteRtEnvOptionTagNull,
      /*.num_supported_buffer_types=*/1,
      /*.supported_buffer_types=*/{kAmlogicDmaTensorBufferType},
  };
  return kHandlers;
}
