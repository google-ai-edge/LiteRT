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

#include "litert/vendors/google_tensor/dispatch/google_tensor_buffer.h"

#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif  // defined(__linux__)

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/dmabuf_buffer.h"
#include "litert/vendors/c/litert_dispatch_api.h"

namespace litert::google_tensor {
namespace {

struct MappedImport {
  void* addr = nullptr;
  bool can_write = false;
};

#if defined(__linux__)

int DupFdCloexec(int fd) { return fcntl(fd, F_DUPFD_CLOEXEC, 0); }

void CloseFd(int fd) {
  if (fd >= 0) {
    close(fd);
  }
}

void MunmapImported(void* addr, size_t bytes) {
  if (addr != nullptr && bytes > 0) {
    munmap(addr, bytes);
  }
}

// Queries the byte size of `fd`, preferring `fstat` so we avoid mutating the
// shared open file description's seek offset.
off_t QueryFdSize(int fd) {
  struct stat st{};
  if (fstat(fd, &st) == 0 && st.st_size > 0) {
    return st.st_size;
  }
  const off_t saved_offset = lseek(fd, 0, SEEK_CUR);
  const off_t actual_bytes = lseek(fd, 0, SEEK_END);
  if (actual_bytes >= 0 && saved_offset >= 0) {
    lseek(fd, saved_offset, SEEK_SET);
  }
  return actual_bytes;
}

Expected<MappedImport> MmapImportedFd(int fd, size_t bytes) {
  const int fl = fcntl(fd, F_GETFL);
  if (fl < 0) {
    LITERT_LOG(LITERT_ERROR, "Invalid DMA-BUF fd %d passed to Import: %s", fd,
               std::strerror(errno));
    return Unexpected(kLiteRtStatusErrorInvalidArgument);
  }
  const int accmode = fl & O_ACCMODE;
  if (accmode != O_RDONLY && accmode != O_RDWR) {
    // Linux `mmap(..., MAP_SHARED, fd, 0)` always requires read permission.
    LITERT_LOG(LITERT_ERROR, "Imported DMA-BUF fd %d does not have read access",
               fd);
    return Unexpected(kLiteRtStatusErrorInvalidArgument);
  }
  if (bytes > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
    LITERT_LOG(LITERT_ERROR,
               "Imported DMA-BUF size (%zu bytes) exceeds off_t limit", bytes);
    return Unexpected(kLiteRtStatusErrorInvalidArgument);
  }

  const off_t actual_bytes = QueryFdSize(fd);
  if (actual_bytes < 0 || static_cast<size_t>(actual_bytes) < bytes) {
    LITERT_LOG(LITERT_ERROR,
               "Imported DMA-BUF fd %d size (%" PRId64
               " bytes) is smaller than requested tensor buffer size "
               "(%zu bytes)",
               fd, static_cast<int64_t>(actual_bytes), bytes);
    return Unexpected(kLiteRtStatusErrorInvalidArgument);
  }

  bool can_write = (accmode == O_RDWR);
  const int prot = PROT_READ | (can_write ? PROT_WRITE : 0);
  void* addr = mmap(nullptr, bytes, prot, MAP_SHARED, fd, 0);
  if (addr == MAP_FAILED && can_write) {
    // Retry read-only in case the exporter sealed writes without changing
    // file-status flags.
    addr = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (addr != MAP_FAILED) {
      can_write = false;
    }
  }
  if (addr == MAP_FAILED || addr == nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to mmap imported DMA-BUF fd %d (%zu bytes): %s", fd,
               bytes, std::strerror(errno));
    return Unexpected(kLiteRtStatusErrorRuntimeFailure);
  }
  return MappedImport{.addr = addr, .can_write = can_write};
}

#else

int DupFdCloexec(int) { return -1; }
void CloseFd(int) {}
void MunmapImported(void*, size_t) {}

Expected<MappedImport> MmapImportedFd(int, size_t) {
  return Unexpected(kLiteRtStatusErrorUnsupported);
}

#endif  // defined(__linux__)

LiteRtStatus SyncStart(int fd, LiteRtTensorBufferLockMode mode) {
  Expected<void> status = internal::DmaBufBuffer::Lock(fd, mode);
  return status ? kLiteRtStatusOk : status.Error().Status();
}

LiteRtStatus SyncEnd(int fd, LiteRtTensorBufferLockMode mode) {
  Expected<void> status = internal::DmaBufBuffer::Unlock(fd, mode);
  return status ? kLiteRtStatusOk : status.Error().Status();
}

}  // namespace

// Per-buffer coherency and CPU lock state owned by a `kGoogleTensorBuffer`
// instance and shared with any device contexts / active executions referencing
// it.
//
// Starts conservatively as `is_coherent_ = false` (`DMA_BUF_IOCTL_SYNC` on CPU
// `Lock`/`Unlock`/`Clear`). Once bound to a coherent execution, switches to
// `is_coherent_ = true` (after invalidating stale CPU cache lines if a
// non-coherent producer may have written DRAM) and stays coherent across frames
// (for zero-CMO multi-buffered `RunAsync` and post-invoke CPU reads) until
// bound to a non-coherent execution (which flushes dirty coherent CPU writes).
class GoogleTensorBufferCoherencyState {
 public:
  GoogleTensorBufferCoherencyState(int owned_sync_fd,
                                   bool needs_invalidation_for_coherent)
      : sync_fd_(owned_sync_fd),
        needs_invalidation_for_coherent_(needs_invalidation_for_coherent) {}

  GoogleTensorBufferCoherencyState(const GoogleTensorBufferCoherencyState&) =
      delete;
  GoogleTensorBufferCoherencyState& operator=(
      const GoogleTensorBufferCoherencyState&) = delete;

  ~GoogleTensorBufferCoherencyState() { CloseFd(sync_fd_); }

  int fd() const { return sync_fd_; }

  bool IsCoherent() const {
    absl::MutexLock lock(mu_);
    return is_coherent_;
  }

  LiteRtStatus Lock(LiteRtTensorBufferLockMode mode) {
    absl::MutexLock lock(mu_);
    ReapCompletedAsyncExecutionsLocked();
    if (active_lock_.has_value()) {
      LITERT_LOG(LITERT_ERROR,
                 "GoogleTensor DMA-BUF fd %d is already CPU-locked", sync_fd_);
      return kLiteRtStatusErrorRuntimeFailure;
    }
    const bool coherent = is_coherent_;
    if (!coherent) {
      LITERT_RETURN_IF_ERROR(SyncStart(sync_fd_, mode));
    }
    active_lock_ = ActiveLock{.mode = mode, .locked_as_coherent = coherent};
    return kLiteRtStatusOk;
  }

  LiteRtStatus Unlock() {
    absl::MutexLock lock(mu_);
    if (!active_lock_.has_value()) {
      LITERT_LOG(LITERT_ERROR,
                 "Cannot unlock GoogleTensor DMA-BUF fd %d when not locked",
                 sync_fd_);
      return kLiteRtStatusErrorRuntimeFailure;
    }
    const ActiveLock lock_state = *active_lock_;
    active_lock_.reset();

    if (!lock_state.locked_as_coherent) {
      return SyncEnd(sync_fd_, lock_state.mode);
    }
    if (lock_state.mode != kLiteRtTensorBufferLockModeRead) {
      has_unflushed_coherent_cpu_write_ = true;
    }
    return kLiteRtStatusOk;
  }

  LiteRtStatus Clear(void* raw_handle, size_t bytes) {
    absl::MutexLock lock(mu_);
    ReapCompletedAsyncExecutionsLocked();
    if (active_lock_.has_value()) {
      LITERT_LOG(LITERT_ERROR,
                 "Cannot clear GoogleTensor DMA-BUF fd %d while CPU-locked",
                 sync_fd_);
      return kLiteRtStatusErrorRuntimeFailure;
    }
    if (!is_coherent_) {
      LITERT_RETURN_IF_ERROR(
          SyncStart(sync_fd_, kLiteRtTensorBufferLockModeWrite));
      std::memset(raw_handle, 0, bytes);
      return SyncEnd(sync_fd_, kLiteRtTensorBufferLockModeWrite);
    }
    std::memset(raw_handle, 0, bytes);
    has_unflushed_coherent_cpu_write_ = true;
    return kLiteRtStatusOk;
  }

  LiteRtStatus BeginExecution(bool is_coherent) {
    absl::MutexLock lock(mu_);
    ReapCompletedAsyncExecutionsLocked();
    if (active_lock_.has_value()) {
      LITERT_LOG(LITERT_ERROR,
                 "Cannot execute GoogleTensor DMA-BUF fd %d while CPU-locked",
                 sync_fd_);
      return kLiteRtStatusErrorRuntimeFailure;
    }
    if ((is_coherent && active_non_coherent_executions_ > 0) ||
        (!is_coherent && active_coherent_executions_ > 0)) {
      LITERT_LOG(LITERT_ERROR,
                 "Cannot execute GoogleTensor DMA-BUF fd %d as %s while %zu "
                 "coherent and %zu non-coherent execution(s) are active",
                 sync_fd_, is_coherent ? "coherent" : "non-coherent",
                 active_coherent_executions_, active_non_coherent_executions_);
      return kLiteRtStatusErrorInvalidArgument;
    }

    if (is_coherent) {
      if (!is_coherent_) {
        if (needs_invalidation_for_coherent_) {
          LITERT_RETURN_IF_ERROR(
              SyncStart(sync_fd_, kLiteRtTensorBufferLockModeRead));
          needs_invalidation_for_coherent_ = false;
        }
        is_coherent_ = true;
      }
      ++active_coherent_executions_;
      return kLiteRtStatusOk;
    }

    if (has_unflushed_coherent_cpu_write_) {
      LITERT_RETURN_IF_ERROR(FlushCpuWritesToDeviceLocked());
    }
    is_coherent_ = false;
    needs_invalidation_for_coherent_ = true;
    ++active_non_coherent_executions_;
    return kLiteRtStatusOk;
  }

  void EndExecution(bool was_coherent) {
    absl::MutexLock lock(mu_);
    EndExecutionLocked(was_coherent);
  }

  void DeferEndExecution(bool was_coherent,
                         std::shared_ptr<GoogleTensorCompletionFence> fence) {
    absl::MutexLock lock(mu_);
    ReapCompletedAsyncExecutionsLocked();
    if (fence == nullptr || fence->IsSignaled()) {
      EndExecutionLocked(was_coherent);
      return;
    }
    pending_async_executions_.push_back(PendingAsyncExecution{
        .was_coherent = was_coherent,
        .fence = std::move(fence),
    });
  }

  void FlushIfDirty() {
    absl::MutexLock lock(mu_);
    ReapCompletedAsyncExecutionsLocked();
    if (!has_unflushed_coherent_cpu_write_) {
      return;
    }
    if (LiteRtStatus status = FlushCpuWritesToDeviceLocked();
        status != kLiteRtStatusOk) {
      LITERT_LOG(LITERT_WARNING,
                 "Failed to flush dirty coherent CPU writes on GoogleTensor "
                 "DMA-BUF fd %d: %d",
                 sync_fd_, static_cast<int>(status));
    }
  }

 private:
  struct ActiveLock {
    LiteRtTensorBufferLockMode mode;
    bool locked_as_coherent;
  };

  struct PendingAsyncExecution {
    bool was_coherent;
    std::shared_ptr<GoogleTensorCompletionFence> fence;
  };

  void EndExecutionLocked(bool was_coherent)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    size_t& active_count = was_coherent ? active_coherent_executions_
                                        : active_non_coherent_executions_;
    if (active_count > 0) {
      --active_count;
    }
  }

  void ReapCompletedAsyncExecutionsLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    size_t write_idx = 0;
    for (size_t read_idx = 0; read_idx < pending_async_executions_.size();
         ++read_idx) {
      PendingAsyncExecution& pending = pending_async_executions_[read_idx];
      if (pending.fence == nullptr || pending.fence->IsSignaled()) {
        EndExecutionLocked(pending.was_coherent);
      } else {
        if (write_idx != read_idx) {
          pending_async_executions_[write_idx] = std::move(pending);
        }
        ++write_idx;
      }
    }
    pending_async_executions_.resize(write_idx);
  }

  // Cleans dirty CPU cache lines back to DRAM without invalidating them
  // (`DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE`).
  LiteRtStatus FlushCpuWritesToDeviceLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    LITERT_RETURN_IF_ERROR(SyncEnd(sync_fd_, kLiteRtTensorBufferLockModeWrite));
    has_unflushed_coherent_cpu_write_ = false;
    return kLiteRtStatusOk;
  }

  mutable absl::Mutex mu_;
  const int sync_fd_;
  std::optional<ActiveLock> active_lock_ ABSL_GUARDED_BY(mu_);
  size_t active_coherent_executions_ ABSL_GUARDED_BY(mu_) = 0;
  size_t active_non_coherent_executions_ ABSL_GUARDED_BY(mu_) = 0;
  std::vector<PendingAsyncExecution> pending_async_executions_
      ABSL_GUARDED_BY(mu_);
  bool is_coherent_ ABSL_GUARDED_BY(mu_) = false;
  bool has_unflushed_coherent_cpu_write_ ABSL_GUARDED_BY(mu_) = false;
  bool needs_invalidation_for_coherent_ ABSL_GUARDED_BY(mu_) = false;
};

namespace {

// Tracks live `HwMemoryHandle` pointers created by
// `kGoogleTensorCustomBufferHandlersDef` so `LookupGoogleTensorBufferState`
// validates handle identity without dereferencing unvalidated `void*` handles.
struct LiveHandleRegistry {
  absl::Mutex mu;
  absl::flat_hash_map<const void*,
                      std::weak_ptr<GoogleTensorBufferCoherencyState>>
      handles ABSL_GUARDED_BY(mu);
};

LiveHandleRegistry& GetLiveHandleRegistry() {
  static absl::NoDestructor<LiveHandleRegistry> registry;
  return *registry;
}

// Metadata stored per `kLiteRtTensorBufferTypeGoogleTensorBuffer` instance.
// `HwMemoryInfo::memory_handle` points to `public_handle`, and
// `HwMemoryInfo::raw_handle` holds the persistently `mmap`ped CPU address.
struct GoogleTensorBufferMemoryInfo : public HwMemoryInfo {
  struct Init {
    int public_fd;
    void* raw_handle;
    size_t bytes;
    bool owns_dmabuf;
    bool can_write;
    std::shared_ptr<GoogleTensorBufferCoherencyState> state;
  };

  explicit GoogleTensorBufferMemoryInfo(Init init)
      : public_handle{.fd = init.public_fd},
        bytes(init.bytes),
        owns_dmabuf(init.owns_dmabuf),
        can_write(init.can_write),
        state(std::move(init.state)) {
    memory_handle = &public_handle;
    raw_handle = init.raw_handle;
    absl::MutexLock lock(GetLiveHandleRegistry().mu);
    GetLiveHandleRegistry().handles.emplace(memory_handle, state);
  }

  ~GoogleTensorBufferMemoryInfo() {
    {
      absl::MutexLock lock(GetLiveHandleRegistry().mu);
      GetLiveHandleRegistry().handles.erase(memory_handle);
    }
    if (!owns_dmabuf && state != nullptr) {
      // External consumers may read the underlying DMA-BUF non-coherently
      // after this imported wrapper is destroyed.
      state->FlushIfDirty();
    }
    if (owns_dmabuf) {
      if (raw_handle != nullptr) {
        internal::DmaBufBuffer::Free(raw_handle);
      }
    } else {
      MunmapImported(raw_handle, bytes);
    }
  }

  LiteRtGoogleTensorBufferHandle public_handle = {.fd = -1};
  size_t bytes = 0;
  bool owns_dmabuf = false;
  bool can_write = true;
  std::shared_ptr<GoogleTensorBufferCoherencyState> state;
};

LiteRtStatus ValidateBufferArgs(const LiteRtRankedTensorType* tensor_type,
                                LiteRtTensorBufferType buffer_type,
                                size_t bytes, size_t packed_bytes,
                                const HwMemoryInfoPtr* hw_memory_info) {
  if (tensor_type == nullptr || hw_memory_info == nullptr) {
    LITERT_LOG(LITERT_ERROR, "Null argument passed to GoogleTensorBuffer");
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (buffer_type != kLiteRtTensorBufferTypeGoogleTensorBuffer) {
    LITERT_LOG(LITERT_ERROR,
               "Unsupported custom buffer type %d for Google Tensor",
               static_cast<int>(buffer_type));
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (tensor_type->layout.has_strides) {
    LITERT_LOG(LITERT_ERROR,
               "Strided tensors are not supported by GoogleTensorBuffer");
    return kLiteRtStatusErrorUnsupported;
  }
  if (bytes == 0 || (packed_bytes > 0 && bytes < packed_bytes)) {
    LITERT_LOG(LITERT_ERROR,
               "Invalid GoogleTensorBuffer size: bytes=%zu, packed_bytes=%zu",
               bytes, packed_bytes);
    return kLiteRtStatusErrorInvalidArgument;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus CreateGoogleTensorBuffer(LiteRtGpuDeviceId /*device_id*/,
                                      LiteRtGpuQueueId /*queue_id*/,
                                      const LiteRtRankedTensorType* tensor_type,
                                      LiteRtTensorBufferType buffer_type,
                                      size_t bytes, size_t packed_bytes,
                                      HwMemoryInfoPtr* hw_memory_info) {
  LITERT_RETURN_IF_ERROR(ValidateBufferArgs(tensor_type, buffer_type, bytes,
                                            packed_bytes, hw_memory_info));
  if (!internal::DmaBufBuffer::IsSupported()) {
    LITERT_LOG(LITERT_ERROR,
               "DMA-BUF system heap is not available on this platform");
    return kLiteRtStatusErrorUnsupported;
  }

  Expected<internal::DmaBufBuffer> dmabuf =
      internal::DmaBufBuffer::Alloc(bytes);
  if (!dmabuf || dmabuf->fd < 0 || dmabuf->addr == nullptr) {
    if (dmabuf && dmabuf->addr != nullptr) {
      internal::DmaBufBuffer::Free(dmabuf->addr);
    }
    LITERT_LOG(LITERT_ERROR,
               "Failed to allocate GoogleTensor DMA-BUF of %zu bytes", bytes);
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  absl::Cleanup free_dmabuf = [addr = dmabuf->addr] {
    internal::DmaBufBuffer::Free(addr);
  };

  const int sync_fd = DupFdCloexec(dmabuf->fd);
  if (sync_fd < 0) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to duplicate DMA-BUF fd %d for coherency state",
               dmabuf->fd);
    return kLiteRtStatusErrorRuntimeFailure;
  }
  auto state = std::make_shared<GoogleTensorBufferCoherencyState>(
      sync_fd, /*needs_invalidation_for_coherent=*/false);
  *hw_memory_info = new GoogleTensorBufferMemoryInfo({
      .public_fd = dmabuf->fd,
      .raw_handle = dmabuf->addr,
      .bytes = bytes,
      .owns_dmabuf = true,
      .can_write = true,
      .state = std::move(state),
  });
  std::move(free_dmabuf).Cancel();
  return kLiteRtStatusOk;
}

LiteRtStatus ImportGoogleTensorBuffer(LiteRtGpuDeviceId /*device_id*/,
                                      LiteRtGpuQueueId /*queue_id*/,
                                      const LiteRtRankedTensorType* tensor_type,
                                      LiteRtTensorBufferType buffer_type,
                                      HwMemoryHandle hw_buffer_handle,
                                      size_t bytes, size_t packed_bytes,
                                      HwMemoryInfoPtr* hw_memory_info) {
  LITERT_RETURN_IF_ERROR(ValidateBufferArgs(tensor_type, buffer_type, bytes,
                                            packed_bytes, hw_memory_info));
  const int caller_fd = GetGoogleTensorBufferFd(hw_buffer_handle);
  if (caller_fd < 0) {
    LITERT_LOG(LITERT_ERROR,
               "Invalid DMA-BUF handle (%p) passed to ImportGoogleTensorBuffer",
               hw_buffer_handle);
    return kLiteRtStatusErrorInvalidArgument;
  }

  const int dup_fd = DupFdCloexec(caller_fd);
  if (dup_fd < 0) {
    LITERT_LOG(LITERT_ERROR, "Failed to duplicate imported DMA-BUF fd %d",
               caller_fd);
    return kLiteRtStatusErrorInvalidArgument;
  }
  absl::Cleanup close_fd = [dup_fd] { CloseFd(dup_fd); };

  LITERT_ASSIGN_OR_RETURN(MappedImport mapped, MmapImportedFd(dup_fd, bytes));
  auto state = std::make_shared<GoogleTensorBufferCoherencyState>(
      dup_fd, /*needs_invalidation_for_coherent=*/true);
  std::move(close_fd).Cancel();

  *hw_memory_info = new GoogleTensorBufferMemoryInfo({
      .public_fd = state->fd(),
      .raw_handle = mapped.addr,
      .bytes = bytes,
      .owns_dmabuf = false,
      .can_write = mapped.can_write,
      .state = std::move(state),
  });
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyGoogleTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  delete static_cast<GoogleTensorBufferMemoryInfo*>(hw_memory_info);
  return kLiteRtStatusOk;
}

LiteRtStatus LockGoogleTensorBuffer(HwMemoryInfoPtr hw_memory_info,
                                    LiteRtTensorBufferLockMode mode,
                                    void** host_memory_ptr) {
  if (hw_memory_info == nullptr || host_memory_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* info = static_cast<GoogleTensorBufferMemoryInfo*>(hw_memory_info);
  if (info->raw_handle == nullptr || info->state == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  switch (mode) {
    case kLiteRtTensorBufferLockModeRead:
      break;
    case kLiteRtTensorBufferLockModeWrite:
    case kLiteRtTensorBufferLockModeReadWrite:
      if (!info->can_write) {
        LITERT_LOG(LITERT_ERROR,
                   "Cannot lock read-only GoogleTensorBuffer for CPU write");
        return kLiteRtStatusErrorInvalidArgument;
      }
      break;
    default:
      return kLiteRtStatusErrorInvalidArgument;
  }

  LITERT_RETURN_IF_ERROR(info->state->Lock(mode));
  *host_memory_ptr = info->raw_handle;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockGoogleTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* info = static_cast<GoogleTensorBufferMemoryInfo*>(hw_memory_info);
  if (info->state == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return info->state->Unlock();
}

LiteRtStatus ClearGoogleTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  if (hw_memory_info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* info = static_cast<GoogleTensorBufferMemoryInfo*>(hw_memory_info);
  if (info->raw_handle == nullptr || info->state == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  if (!info->can_write) {
    LITERT_LOG(LITERT_ERROR, "Cannot clear read-only GoogleTensorBuffer");
    return kLiteRtStatusErrorInvalidArgument;
  }
  return info->state->Clear(info->raw_handle, info->bytes);
}

}  // namespace

bool IsGoogleTensorBufferSupported() {
  return internal::DmaBufBuffer::IsSupported();
}

std::shared_ptr<GoogleTensorBufferCoherencyState> LookupGoogleTensorBufferState(
    HwMemoryHandle absl_nullable handle) {
  if (handle == nullptr) {
    return nullptr;
  }
  absl::MutexLock lock(GetLiveHandleRegistry().mu);
  const auto it = GetLiveHandleRegistry().handles.find(handle);
  return it != GetLiveHandleRegistry().handles.end() ? it->second.lock()
                                                     : nullptr;
}

int GetGoogleTensorBufferStateFd(
    const std::shared_ptr<GoogleTensorBufferCoherencyState>& state) {
  return state != nullptr ? state->fd() : -1;
}

bool IsGoogleTensorBufferCoherent(HwMemoryHandle absl_nullable handle) {
  std::shared_ptr<GoogleTensorBufferCoherencyState> state =
      LookupGoogleTensorBufferState(handle);
  return state != nullptr && state->IsCoherent();
}

GoogleTensorCompletionFence::GoogleTensorCompletionFence(
    std::vector<int> owned_fds) {
  fds_.reserve(owned_fds.size());
  for (int fd : owned_fds) {
    if (fd >= 0) {
      fds_.push_back(fd);
    }
  }
}

GoogleTensorCompletionFence::~GoogleTensorCompletionFence() {
  absl::MutexLock lock(mu_);
  for (int fd : fds_) {
    CloseFd(fd);
  }
  fds_.clear();
}

bool GoogleTensorCompletionFence::IsSignaled() {
  absl::MutexLock lock(mu_);
#if defined(__linux__)
  size_t write_idx = 0;
  for (size_t read_idx = 0; read_idx < fds_.size(); ++read_idx) {
    const int fd = fds_[read_idx];
    pollfd pfd = {.fd = fd, .events = POLLIN};
    int ret = 0;
    do {
      ret = poll(&pfd, 1, /*timeout=*/0);
    } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
    if (ret == 0) {
      fds_[write_idx++] = fd;
      continue;
    }
    if (ret < 0) {
      LITERT_LOG(LITERT_WARNING,
                 "Failed to poll GoogleTensor completion fence fd %d: %s", fd,
                 std::strerror(errno));
    }
    // Either signaled (`POLLIN`), error-signaled (`POLLERR`/`POLLHUP`/
    // `POLLNVAL`), or unpollable; close fd so we never leak or wedge.
    CloseFd(fd);
  }
  fds_.resize(write_idx);
  return fds_.empty();
#else
  fds_.clear();
  return true;
#endif  // defined(__linux__)
}

Expected<GoogleTensorExecutionGuard> GoogleTensorExecutionGuard::Acquire(
    std::shared_ptr<GoogleTensorBufferCoherencyState> state, bool is_coherent) {
  if (state == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument);
  }
  LITERT_RETURN_IF_ERROR(state->BeginExecution(is_coherent));
  return GoogleTensorExecutionGuard(std::move(state), is_coherent);
}

GoogleTensorExecutionGuard::GoogleTensorExecutionGuard(
    std::shared_ptr<GoogleTensorBufferCoherencyState> state,
    bool executed_as_coherent)
    : executed_as_coherent_(executed_as_coherent), state_(std::move(state)) {}

GoogleTensorExecutionGuard::GoogleTensorExecutionGuard(
    GoogleTensorExecutionGuard&& other) noexcept
    : executed_as_coherent_(std::exchange(other.executed_as_coherent_, false)),
      state_(std::move(other.state_)) {}

GoogleTensorExecutionGuard& GoogleTensorExecutionGuard::operator=(
    GoogleTensorExecutionGuard&& other) noexcept {
  if (this != &other) {
    Reset();
    executed_as_coherent_ = std::exchange(other.executed_as_coherent_, false);
    state_ = std::move(other.state_);
  }
  return *this;
}

GoogleTensorExecutionGuard::~GoogleTensorExecutionGuard() { Reset(); }

void GoogleTensorExecutionGuard::Reset() {
  if (auto state = std::move(state_); state != nullptr) {
    state->EndExecution(std::exchange(executed_as_coherent_, false));
  }
}

void GoogleTensorExecutionGuard::DeferReleaseUntilSignaled(
    std::shared_ptr<GoogleTensorCompletionFence> fence) {
  if (auto state = std::move(state_); state != nullptr) {
    state->DeferEndExecution(std::exchange(executed_as_coherent_, false),
                             std::move(fence));
  }
}

const LiteRtCustomTensorBufferHandlersDef_V1
    kGoogleTensorCustomBufferHandlersDef = {
        .abi_header = {
            .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef_V1),
            .major_version = LITERT_DISPATCH_ABI_VERSION_MAJOR,
            .minor_version = LITERT_DISPATCH_ABI_VERSION_MINOR,
            .reserved = 0,
        },
        .create_func = CreateGoogleTensorBuffer,
        .destroy_func = DestroyGoogleTensorBuffer,
        .lock_func = LockGoogleTensorBuffer,
        .unlock_func = UnlockGoogleTensorBuffer,
        .clear_func = ClearGoogleTensorBuffer,
        .import_func = ImportGoogleTensorBuffer,
        .device_tag = kLiteRtEnvOptionTagNull,
        .queue_tag = kLiteRtEnvOptionTagNull,
        .num_supported_buffer_types = 1,
        .supported_buffer_types = {
            kLiteRtTensorBufferTypeGoogleTensorBuffer,
        },
};

}  // namespace litert::google_tensor
