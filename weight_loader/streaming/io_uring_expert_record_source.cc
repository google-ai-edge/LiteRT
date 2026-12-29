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

#include "weight_loader/streaming/io_uring_expert_record_source.h"

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && \
    defined(__NR_io_uring_register) && defined(IORING_FEAT_SINGLE_MMAP)
#define LITERT_HAS_IO_URING 1
#endif
#endif  // __has_include(<linux/io_uring.h>)
#endif  // defined(__linux__) && defined(__has_include)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>              // NOLINT(build/c++11)
#include <condition_variable>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/direct_io_file.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/scale_validation.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {
namespace {

// Format-adaptive layout helpers: compile cleanly on v1-only ExpertRecordLayout
// and automatically pick up v2 methods once C0 adds them.
template <typename Layout, typename = void>
struct HasResidentScalesMethod : std::false_type {};
template <typename Layout>
struct HasResidentScalesMethod<
    Layout,
    std::void_t<decltype(std::declval<const Layout&>().resident_scales())>>
    : std::true_type {};

template <typename Layout, typename = void>
struct HasScaleTableBytesMethod : std::false_type {};
template <typename Layout>
struct HasScaleTableBytesMethod<
    Layout,
    std::void_t<decltype(std::declval<const Layout&>().scale_table_bytes())>>
    : std::true_type {};

template <typename Layout>
bool HasResidentScales(const Layout& layout) {
  if constexpr (HasResidentScalesMethod<Layout>::value) {
    return layout.resident_scales();
  } else {
    return false;
  }
}

template <typename Layout>
uint64_t ScaleTableBytes(const Layout& layout) {
  if constexpr (HasScaleTableBytesMethod<Layout>::value) {
    return layout.scale_table_bytes();
  } else {
    return 0;
  }
}

#if defined(LITERT_HAS_IO_URING)

constexpr uint32_t kMinRingEntries = 8;
constexpr uint32_t kMaxRingEntries = 512;
constexpr size_t kMaxRegisteredBufferBytes = size_t{1} << 30;  // 1 GiB kernel cap
constexpr auto kGetEventsSafetyNetInterval = std::chrono::microseconds(100);
constexpr auto kFallbackCqDrainTimeout = std::chrono::seconds(10);

uint32_t ClampAndRoundUpPow2(uint32_t value) {
  const uint32_t clamped = std::clamp(value, kMinRingEntries, kMaxRingEntries);
  uint32_t pow2 = kMinRingEntries;
  while (pow2 < clamped) {
    pow2 <<= 1;
  }
  return pow2;
}

int SysIoUringSetup(uint32_t entries, struct io_uring_params* params) {
  return static_cast<int>(syscall(__NR_io_uring_setup, entries, params));
}

int SysIoUringEnter(int ring_fd, uint32_t to_submit, uint32_t min_complete,
                    uint32_t flags) {
  return static_cast<int>(syscall(__NR_io_uring_enter, ring_fd, to_submit,
                                  min_complete, flags,
                                  static_cast<const void*>(nullptr),
                                  size_t{0}));
}

int SysIoUringRegister(int ring_fd, unsigned int opcode, const void* arg,
                       unsigned int nr_args) {
  return static_cast<int>(
      syscall(__NR_io_uring_register, ring_fd, opcode, arg, nr_args));
}

inline uint32_t LoadAcquire(const uint32_t* ptr) {
  return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline uint32_t LoadRelaxed(const uint32_t* ptr) {
  return __atomic_load_n(ptr, __ATOMIC_RELAXED);
}

inline void StoreRelease(uint32_t* ptr, uint32_t value) {
  __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
}

bool ValidateRecordScales(const ExpertRecordLayout& layout, const void* dst) {
  if (HasResidentScales(layout)) {
    return true;
  }
  const auto* record = static_cast<const uint8_t*>(dst);
  return ScalesAreFinite(record + layout.gate_scale_offset, layout.ffw_dim) &&
         ScalesAreFinite(record + layout.down_scale_offset, layout.latent_dim);
}

#endif  // defined(LITERT_HAS_IO_URING)

}  // namespace

#if defined(LITERT_HAS_IO_URING)

struct IoUringExpertRecordSource::Impl {
  using Clock = std::chrono::steady_clock;

  struct PendingRequest {
    uint32_t expert = 0;
    void* dst = nullptr;
    uint32_t bytes = 0;
    uint64_t file_offset = 0;
    Clock::time_point start_time;
    std::function<void(LiteRtStatus)> done;
  };

  struct RequestSlot {
    bool active = false;
    uint32_t sq_seq = 0;
    uint32_t expert = 0;
    void* dst = nullptr;
    uint32_t bytes = 0;
    uint64_t file_offset = 0;
    struct iovec iov = {};
    Clock::time_point start_time;
    std::function<void(LiteRtStatus)> done;
  };

  struct CompletedOp {
    void* dst = nullptr;
    uint32_t bytes = 0;
    uint64_t file_offset = 0;
    int32_t res = 0;
    Clock::time_point start_time;
    std::function<void(LiteRtStatus)> done;
  };

  Impl(std::unique_ptr<DirectIoFile> file, uint64_t bank_offset,
       const RecordGeometry& geometry, const ExpertRecordLayout* layout,
       const FileSourceOptions& options)
      : file_(std::move(file)),
        bank_offset_(bank_offset),
        geometry_(geometry),
        layout_(layout ? *layout : PlaceholderLayoutOf(geometry)),
        executor_(options.executor),
        validate_scales_(layout != nullptr && options.validate_scales) {}

  ~Impl() { ShutdownAndClose(); }

  LiteRtStatus InitRing(uint32_t entries,
                        const io_uring_internal::TestHooks& hooks,
                        std::string* error) {
    enter_fn_ = hooks.enter_fn;
    struct io_uring_params params = {};
    params.flags = 0;
    int setup_errno = 0;
    if (hooks.setup_fn != nullptr) {
      ring_fd_ = hooks.setup_fn(entries, &params, &setup_errno);
    } else {
      ring_fd_ = SysIoUringSetup(entries, &params);
      if (ring_fd_ < 0) {
        setup_errno = errno;
      }
    }
    if (ring_fd_ < 0) {
      if (error != nullptr) {
        *error = absl::StrCat("io_uring_setup failed: errno=", setup_errno,
                              " (", std::strerror(setup_errno), ")");
      }
      return kLiteRtStatusErrorUnsupported;
    }
    (void)fcntl(ring_fd_, F_SETFD, FD_CLOEXEC);

    const size_t sq_ring_size =
        params.sq_off.array +
        static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
    const size_t cq_ring_size =
        params.cq_off.cqes +
        static_cast<size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);
    single_mmap_ = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    sq_ring_size_ =
        single_mmap_ ? std::max(sq_ring_size, cq_ring_size) : sq_ring_size;
    cq_ring_size_ = single_mmap_ ? 0 : cq_ring_size;

    sq_ring_ptr_ = mmap(nullptr, sq_ring_size_, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, ring_fd_,
                        IORING_OFF_SQ_RING);
    if (sq_ring_ptr_ == MAP_FAILED) {
      const int err = errno;
      sq_ring_ptr_ = nullptr;
      if (error != nullptr) {
        *error = absl::StrCat("io_uring mmap(SQ) failed: errno=", err);
      }
      CleanupRingMappingsAndFd();
      return kLiteRtStatusErrorUnsupported;
    }

    if (single_mmap_) {
      cq_ring_ptr_ = sq_ring_ptr_;
    } else {
      cq_ring_ptr_ = mmap(nullptr, cq_ring_size_, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, ring_fd_,
                          IORING_OFF_CQ_RING);
      if (cq_ring_ptr_ == MAP_FAILED) {
        const int err = errno;
        cq_ring_ptr_ = nullptr;
        if (error != nullptr) {
          *error = absl::StrCat("io_uring mmap(CQ) failed: errno=", err);
        }
        CleanupRingMappingsAndFd();
        return kLiteRtStatusErrorUnsupported;
      }
    }

    sqes_size_ =
        static_cast<size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
    void* sqes_ptr = mmap(nullptr, sqes_size_, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, ring_fd_,
                          IORING_OFF_SQES);
    if (sqes_ptr == MAP_FAILED) {
      const int err = errno;
      if (error != nullptr) {
        *error = absl::StrCat("io_uring mmap(SQES) failed: errno=", err);
      }
      CleanupRingMappingsAndFd();
      return kLiteRtStatusErrorUnsupported;
    }
    sqes_ = static_cast<struct io_uring_sqe*>(sqes_ptr);

    auto* const sq_base = static_cast<uint8_t*>(sq_ring_ptr_);
    auto* const cq_base = static_cast<uint8_t*>(cq_ring_ptr_);
    sq_head_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
    sq_tail_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
    sq_ring_mask_ =
        *reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
    sq_ring_entries_ =
        *reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_entries);
    sq_array_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

    cq_head_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
    cq_tail_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
    cq_ring_mask_ =
        *reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
    cqes_ = reinterpret_cast<struct io_uring_cqe*>(cq_base + params.cq_off.cqes);

    if (sq_ring_entries_ == 0 ||
        (sq_ring_entries_ & (sq_ring_entries_ - 1)) != 0) {
      if (error != nullptr) {
        *error = "io_uring returned invalid ring_entries";
      }
      CleanupRingMappingsAndFd();
      return kLiteRtStatusErrorUnsupported;
    }

    int fd = file_->native_fd();
    if (SysIoUringRegister(ring_fd_, IORING_REGISTER_FILES, &fd, 1) != 0) {
      const int err = errno;
      if (error != nullptr) {
        *error = absl::StrCat("io_uring_register(FILES) failed: errno=", err,
                              " (", std::strerror(err), ")");
      }
      CleanupRingMappingsAndFd();
      return kLiteRtStatusErrorUnsupported;
    }
    files_registered_ = true;

    submitted_sq_tail_ = LoadRelaxed(sq_tail_);
    slots_.resize(sq_ring_entries_);
    free_slots_.reserve(sq_ring_entries_);
    for (uint32_t i = sq_ring_entries_; i > 0; --i) {
      free_slots_.push_back(i - 1);
    }
    last_cq_progress_ = Clock::now();
    return kLiteRtStatusOk;
  }

  LiteRtStatus ValidateRecordArgs(uint32_t expert, const void* dst,
                                  uint32_t bytes) const {
    if (expert >= geometry_.num_records || dst == nullptr ||
        reinterpret_cast<uintptr_t>(dst) % geometry_.record_alignment != 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (bytes < geometry_.read_bytes || bytes > geometry_.record_stride) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (file_->direct_io() && (bytes % kDirectIoBlockSize != 0)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    return kLiteRtStatusOk;
  }

  LiteRtStatus ReadRecordPrefixBlocking(uint32_t expert, void* dst,
                                        uint32_t bytes,
                                        ReadObserver* observer) {
    const LiteRtStatus arg_status = ValidateRecordArgs(expert, dst, bytes);
    if (arg_status != kLiteRtStatusOk) {
      return arg_status;
    }
    const auto start = Clock::now();
    OsReadStats stats;
    if (observer != nullptr) {
      observer->OnStorageReadBegin();
    }
    LiteRtStatus status = file_->ReadAt(
        bank_offset_ + geometry_.record_offset(expert), dst, bytes, &stats);
    if (status != kLiteRtStatusOk) {
      status = kLiteRtStatusErrorFileIO;
    }
    if (observer != nullptr) {
      observer->OnStorageReadEnd(stats, status);
    }
    if (status == kLiteRtStatusOk && validate_scales_ &&
        !HasResidentScales(layout_)) {
      if (observer != nullptr) {
        observer->OnValidateScalesBegin();
      }
      const bool finite = ValidateRecordScales(layout_, dst);
      if (observer != nullptr) {
        observer->OnValidateScalesEnd(finite);
      }
      if (!finite) {
        status = kLiteRtStatusErrorFileIO;
      }
    }
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() -
                                                              start);
    io_wait_us_.fetch_add(static_cast<uint64_t>(elapsed.count()),
                          std::memory_order_relaxed);
    os_read_syscalls_.fetch_add(stats.syscalls, std::memory_order_relaxed);
    short_reads_.fetch_add(stats.short_reads, std::memory_order_relaxed);
    if (status == kLiteRtStatusOk) {
      reads_.fetch_add(1, std::memory_order_relaxed);
      bytes_read_.fetch_add(bytes, std::memory_order_relaxed);
    } else {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    return status;
  }

  LiteRtStatus ReadRegionZeroBlocking(uint64_t offset, void* dst, size_t size,
                                      bool scale_table) {
    if (scale_table) {
      if (!HasResidentScales(layout_)) {
        return kLiteRtStatusErrorUnsupported;
      }
      if (size == 0) {
        return kLiteRtStatusOk;
      }
    }
    const uint64_t region_size = geometry_.base_offset;
    if (offset > region_size || size > region_size - offset) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (size == 0) {
      return kLiteRtStatusOk;
    }
    if (dst == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const auto start = Clock::now();
    OsReadStats stats;
    LiteRtStatus status =
        file_->ReadAt(bank_offset_ + offset, dst, size, &stats);
    if (status == kLiteRtStatusErrorInvalidArgument) {
      return status;
    }
    if (status != kLiteRtStatusOk) {
      status = kLiteRtStatusErrorFileIO;
    }
    if (status == kLiteRtStatusOk && scale_table && validate_scales_) {
      const uint64_t table_bytes = ScaleTableBytes(layout_);
      if (offset < table_bytes) {
        const uint64_t overlap_end =
            std::min<uint64_t>(offset + size, table_bytes);
        // Binary16 entries start at even byte offsets within [0, table_bytes).
        // If a buffered read starts or ends at an odd byte, check only the
        // complete 2-byte aligned entries wholly inside [offset, overlap_end).
        const uint64_t aligned_begin = (offset + 1u) & ~uint64_t{1};
        const uint64_t aligned_end = overlap_end & ~uint64_t{1};
        if (aligned_end > aligned_begin) {
          const size_t skip = static_cast<size_t>(aligned_begin - offset);
          const size_t count =
              static_cast<size_t>((aligned_end - aligned_begin) / 2);
          if (!ScalesAreFinite(static_cast<const uint8_t*>(dst) + skip,
                               count)) {
            status = kLiteRtStatusErrorFileIO;
          }
        }
      }
    }
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() -
                                                              start);
    io_wait_us_.fetch_add(static_cast<uint64_t>(elapsed.count()),
                          std::memory_order_relaxed);
    os_read_syscalls_.fetch_add(stats.syscalls, std::memory_order_relaxed);
    short_reads_.fetch_add(stats.short_reads, std::memory_order_relaxed);
    if (status == kLiteRtStatusOk) {
      bytes_read_.fetch_add(size, std::memory_order_relaxed);
    } else {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    return status;
  }

  void HintDestinationRange(void* base, size_t bytes) {
    if (base == nullptr || bytes == 0 || bytes > kMaxRegisteredBufferBytes) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || buffers_registered_ || active_in_ring_ > 0 ||
        !pending_queue_.empty()) {
      return;
    }
    struct iovec iov = {};
    iov.iov_base = base;
    iov.iov_len = bytes;
    if (SysIoUringRegister(ring_fd_, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
      buffers_registered_ = true;
      reg_buf_base_ = reinterpret_cast<uintptr_t>(base);
      reg_buf_size_ = bytes;
    }
  }

  void QueueAsyncRead(uint32_t expert, void* dst, uint32_t bytes,
                      std::function<void(LiteRtStatus)> done) {
    const LiteRtStatus arg_status = ValidateRecordArgs(expert, dst, bytes);
    if (arg_status != kLiteRtStatusOk) {
      if (done) {
        done(arg_status);
      }
      return;
    }
    PendingRequest req;
    req.expert = expert;
    req.dst = dst;
    req.bytes = bytes;
    req.file_offset = bank_offset_ + geometry_.record_offset(expert);
    req.start_time = Clock::now();
    req.done = std::move(done);

    bool cancelled = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) {
        cancelled = true;
      } else {
        if (active_in_ring_ == 0 && pending_queue_.empty()) {
          last_cq_progress_ = req.start_time;
        }
        if (pending_queue_.empty() && TryEnqueueSqeLocked(req)) {
          in_flight_count_.fetch_add(1, std::memory_order_release);
        } else {
          pending_queue_.push_back(std::move(req));
          in_flight_count_.fetch_add(1, std::memory_order_release);
        }
      }
    }
    if (cancelled && req.done) {
      req.done(kLiteRtStatusCancelled);
    }
  }

  size_t PollCompletions() {
    std::vector<CompletedOp> completed;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (ring_fd_ < 0 || stopping_) {
        return 0;
      }
      PromotePendingLocked();
      bool submit_ok =
          SubmitPendingLocked(/*min_complete=*/0, /*force_getevents=*/false);
      if (!submit_ok) {
        FailUnsubmittedLocked(&completed);
      }
      ReapCqesLocked(&completed);

      // 100 us safety net: if requests are in flight and the CQ tail has not
      // advanced for >= 100 us, enter with IORING_ENTER_GETEVENTS to drive
      // kernel task work on any kernel version.
      if (completed.empty() && active_in_ring_ > 0 && submit_ok) {
        const auto now = Clock::now();
        if (now - last_cq_progress_ >= kGetEventsSafetyNetInterval) {
          int enter_err = 0;
          (void)EnterRing(/*to_submit=*/0, /*min_complete=*/0,
                          IORING_ENTER_GETEVENTS, &enter_err);
          last_cq_progress_ = now;
          ReapCqesLocked(&completed);
        }
      }

      if (!completed.empty() && !pending_queue_.empty() && submit_ok) {
        PromotePendingLocked();
        if (!SubmitPendingLocked(/*min_complete=*/0,
                                 /*force_getevents=*/false)) {
          FailUnsubmittedLocked(&completed);
        }
      }
    }
    return DispatchCompletions(completed);
  }

  size_t in_flight() const {
    return in_flight_count_.load(std::memory_order_acquire);
  }

  StreamCounters counters() const {
    StreamCounters c;
    c.reads = reads_.load(std::memory_order_relaxed);
    c.bytes_read = bytes_read_.load(std::memory_order_relaxed);
    c.read_errors = read_errors_.load(std::memory_order_relaxed);
    c.io_wait_us = io_wait_us_.load(std::memory_order_relaxed);
    c.os_read_syscalls = os_read_syscalls_.load(std::memory_order_relaxed);
    c.short_reads = short_reads_.load(std::memory_order_relaxed);
    return c;
  }

  RecordGeometry geometry() const { return geometry_; }
  const ExpertRecordLayout& layout() const { return layout_; }
  bool direct_io() const { return file_->direct_io(); }

  // Idempotent teardown. Called from ~IoUringExpertRecordSource() while `impl_`
  // is still live so re-entrant `done` callbacks safely observe `this`.
  void ShutdownAndClose() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (shutdown_started_) {
        return;
      }
      shutdown_started_ = true;
      stopping_ = true;
    }
    if (ring_fd_ >= 0) {
      bool enter_failed = false;
      Clock::time_point fallback_deadline;
      for (;;) {
        std::vector<CompletedOp> completed;
        bool need_fallback_sleep = false;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!enter_failed) {
            PromotePendingLocked();
          }
          ReapCqesLocked(&completed);
          if (completed.empty()) {
            if (active_in_ring_ == 0 && pending_submit_ == 0 &&
                pending_queue_.empty()) {
              break;
            }
            if (!enter_failed) {
              const uint32_t min_complete = active_in_ring_ > 0 ? 1 : 0;
              if (!SubmitPendingLocked(min_complete,
                                       /*force_getevents=*/min_complete > 0)) {
                enter_failed = true;
                fallback_deadline = Clock::now() + kFallbackCqDrainTimeout;
                FailUnsubmittedLocked(&completed);
              }
              ReapCqesLocked(&completed);
            } else {
              // io_uring_enter failed permanently, but already-submitted SQEs
              // remain active in the kernel. Wait on the shared CQ tail rather
              // than invoking done() while the kernel may still write to dst.
              if (active_in_ring_ == 0) {
                break;
              }
              if (Clock::now() >= fallback_deadline) {
                for (uint32_t idx = 0; idx < slots_.size(); ++idx) {
                  RequestSlot& slot = slots_[idx];
                  if (!slot.active) {
                    continue;
                  }
                  CompletedOp op;
                  op.dst = slot.dst;
                  op.bytes = slot.bytes;
                  op.file_offset = slot.file_offset;
                  op.res = -EIO;
                  op.start_time = slot.start_time;
                  op.done = std::move(slot.done);
                  slot.active = false;
                  slot.dst = nullptr;
                  free_slots_.push_back(idx);
                  --active_in_ring_;
                  completed.push_back(std::move(op));
                }
              } else {
                need_fallback_sleep = true;
              }
            }
          }
        }
        DispatchCompletions(completed);
        if (need_fallback_sleep) {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
      }
    }

    // Wait for any executor-offloaded short-read fallbacks to finish before
    // closing the ring and file.
    {
      std::unique_lock<std::mutex> lock(fallback_mutex_);
      fallback_done_cv_.wait(lock, [this] { return fallback_in_flight_ == 0; });
    }

    CleanupRingMappingsAndFd();
    // `file_` is destroyed after ring teardown.
  }

 private:
  int EnterRing(uint32_t to_submit, uint32_t min_complete, uint32_t flags,
                int* err_out) {
    if (enter_fn_ != nullptr) {
      int err = 0;
      const int ret = enter_fn_(ring_fd_, to_submit, min_complete, flags, &err);
      if (err_out != nullptr) {
        *err_out = err;
      }
      return ret;
    }
    const int ret = SysIoUringEnter(ring_fd_, to_submit, min_complete, flags);
    if (ret < 0 && err_out != nullptr) {
      *err_out = errno;
    }
    return ret;
  }

  bool IsWithinRegisteredBufferLocked(const void* dst, uint32_t bytes) const {
    if (!buffers_registered_) {
      return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    if (addr < reg_buf_base_) {
      return false;
    }
    const size_t offset = static_cast<size_t>(addr - reg_buf_base_);
    return offset <= reg_buf_size_ && bytes <= reg_buf_size_ - offset;
  }

  bool TryEnqueueSqeLocked(PendingRequest& req) {
    if (free_slots_.empty()) {
      return false;
    }
    const uint32_t sq_head = LoadAcquire(sq_head_);
    const uint32_t sq_tail = LoadRelaxed(sq_tail_);
    if (sq_tail - sq_head >= sq_ring_entries_) {
      return false;
    }
    const uint32_t slot_idx = free_slots_.back();
    free_slots_.pop_back();

    RequestSlot& slot = slots_[slot_idx];
    slot.active = true;
    slot.sq_seq = sq_tail;
    slot.expert = req.expert;
    slot.dst = req.dst;
    slot.bytes = req.bytes;
    slot.file_offset = req.file_offset;
    slot.start_time = req.start_time;
    slot.done = std::move(req.done);

    struct io_uring_sqe& sqe = sqes_[slot_idx];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.flags = IOSQE_FIXED_FILE;
    sqe.fd = 0;  // Registered file index 0.
    sqe.off = slot.file_offset;
    sqe.user_data = static_cast<uint64_t>(slot_idx);
    if (IsWithinRegisteredBufferLocked(slot.dst, slot.bytes)) {
      sqe.opcode = IORING_OP_READ_FIXED;
      sqe.addr = reinterpret_cast<uintptr_t>(slot.dst);
      sqe.len = slot.bytes;
      sqe.buf_index = 0;
    } else {
      slot.iov.iov_base = slot.dst;
      slot.iov.iov_len = slot.bytes;
      sqe.opcode = IORING_OP_READV;
      sqe.addr = reinterpret_cast<uintptr_t>(&slot.iov);
      sqe.len = 1;
    }

    sq_array_[sq_tail & sq_ring_mask_] = slot_idx;
    StoreRelease(sq_tail_, sq_tail + 1);
    ++pending_submit_;
    ++active_in_ring_;
    return true;
  }

  void PromotePendingLocked() {
    while (!pending_queue_.empty()) {
      if (!TryEnqueueSqeLocked(pending_queue_.front())) {
        break;
      }
      pending_queue_.pop_front();
    }
  }

  // Fails every request that has NOT been submitted to the kernel (unsubmitted
  // SQEs + software pending_queue_) while leaving already-submitted kernel SQEs
  // intact so their CQEs are still waited for on the CQ tail.
  void FailUnsubmittedLocked(std::vector<CompletedOp>* completed) {
    StoreRelease(sq_tail_, submitted_sq_tail_);
    pending_submit_ = 0;
    for (uint32_t idx = 0; idx < slots_.size(); ++idx) {
      RequestSlot& slot = slots_[idx];
      if (!slot.active) {
        continue;
      }
      if (static_cast<int32_t>(slot.sq_seq - submitted_sq_tail_) < 0) {
        continue;  // Already submitted to kernel; wait for CQE.
      }
      CompletedOp op;
      op.dst = slot.dst;
      op.bytes = slot.bytes;
      op.file_offset = slot.file_offset;
      op.res = -EIO;
      op.start_time = slot.start_time;
      op.done = std::move(slot.done);
      slot.active = false;
      slot.dst = nullptr;
      free_slots_.push_back(idx);
      --active_in_ring_;
      completed->push_back(std::move(op));
    }
    while (!pending_queue_.empty()) {
      PendingRequest& req = pending_queue_.front();
      CompletedOp op;
      op.dst = req.dst;
      op.bytes = req.bytes;
      op.file_offset = req.file_offset;
      op.res = -EIO;
      op.start_time = req.start_time;
      op.done = std::move(req.done);
      pending_queue_.pop_front();
      completed->push_back(std::move(op));
    }
  }

  // Returns false only on an unrecoverable io_uring_enter error.
  bool SubmitPendingLocked(uint32_t min_complete, bool force_getevents) {
    const uint32_t flags =
        (min_complete > 0 || force_getevents) ? IORING_ENTER_GETEVENTS : 0;
    while (pending_submit_ > 0 || min_complete > 0 || force_getevents) {
      const uint32_t to_submit = pending_submit_;
      int enter_err = 0;
      const int ret = EnterRing(to_submit, min_complete, flags, &enter_err);
      if (to_submit > 0) {
        os_read_syscalls_.fetch_add(1, std::memory_order_relaxed);
      }
      if (ret >= 0) {
        const uint32_t submitted =
            std::min<uint32_t>(static_cast<uint32_t>(ret), pending_submit_);
        submitted_sq_tail_ += submitted;
        pending_submit_ -= submitted;
        if (pending_submit_ == 0 || submitted == 0) {
          return true;
        }
        // Only wait for min_complete on the first enter if we still loop.
        min_complete = 0;
        force_getevents = false;
        continue;
      }
      if (enter_err == EINTR) {
        continue;
      }
      if (enter_err == EAGAIN || enter_err == EBUSY) {
        return true;
      }
      return false;
    }
    return true;
  }

  void ReapCqesLocked(std::vector<CompletedOp>* completed) {
    uint32_t cq_head = LoadRelaxed(cq_head_);
    const uint32_t cq_tail = LoadAcquire(cq_tail_);
    if (cq_head == cq_tail) {
      return;
    }
    while (cq_head != cq_tail) {
      const struct io_uring_cqe& cqe = cqes_[cq_head & cq_ring_mask_];
      const uint64_t slot_idx = cqe.user_data;
      const int32_t res = cqe.res;
      ++cq_head;

      if (slot_idx >= slots_.size() || !slots_[slot_idx].active) {
        continue;
      }
      RequestSlot& slot = slots_[slot_idx];
      CompletedOp op;
      op.dst = slot.dst;
      op.bytes = slot.bytes;
      op.file_offset = slot.file_offset;
      op.res = res;
      op.start_time = slot.start_time;
      op.done = std::move(slot.done);
      slot.active = false;
      slot.dst = nullptr;
      free_slots_.push_back(static_cast<uint32_t>(slot_idx));
      --active_in_ring_;
      completed->push_back(std::move(op));
    }
    StoreRelease(cq_head_, cq_head);
    last_cq_progress_ = Clock::now();
  }

  void FinishWithStatus(const CompletedOp& op, LiteRtStatus status,
                        bool decrement_in_flight) {
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() -
                                                              op.start_time);
    io_wait_us_.fetch_add(static_cast<uint64_t>(elapsed.count()),
                          std::memory_order_relaxed);
    if (status == kLiteRtStatusOk) {
      reads_.fetch_add(1, std::memory_order_relaxed);
      bytes_read_.fetch_add(op.bytes, std::memory_order_relaxed);
    } else {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    if (op.done) {
      op.done(status);
    }
    if (decrement_in_flight) {
      in_flight_count_.fetch_sub(1, std::memory_order_release);
    }
  }

  LiteRtStatus FinishRemainderBlocking(const CompletedOp& op) {
    const size_t got = op.res > 0 ? static_cast<size_t>(op.res) : 0;
    short_reads_.fetch_add(1, std::memory_order_relaxed);
    if (file_->direct_io() && (got % kDirectIoBlockSize != 0)) {
      return kLiteRtStatusErrorFileIO;
    }
    OsReadStats stats;
    LiteRtStatus status = file_->ReadAt(
        op.file_offset + got, static_cast<uint8_t*>(op.dst) + got,
        op.bytes - got, &stats);
    os_read_syscalls_.fetch_add(stats.syscalls, std::memory_order_relaxed);
    short_reads_.fetch_add(stats.short_reads, std::memory_order_relaxed);
    if (status != kLiteRtStatusOk) {
      return kLiteRtStatusErrorFileIO;
    }
    if (validate_scales_ && !ValidateRecordScales(layout_, op.dst)) {
      return kLiteRtStatusErrorFileIO;
    }
    return kLiteRtStatusOk;
  }

  size_t DispatchCompletions(std::vector<CompletedOp>& completed) {
    size_t ran_inline = 0;
    for (CompletedOp& op : completed) {
      if (op.res >= 0 && static_cast<uint32_t>(op.res) == op.bytes) {
        LiteRtStatus status = kLiteRtStatusOk;
        if (validate_scales_ && !ValidateRecordScales(layout_, op.dst)) {
          status = kLiteRtStatusErrorFileIO;
        }
        FinishWithStatus(op, status, /*decrement_in_flight=*/true);
        ++ran_inline;
        continue;
      }
      const bool retryable_or_short =
          (op.res >= 0 && static_cast<uint32_t>(op.res) < op.bytes) ||
          op.res == -EAGAIN || op.res == -EINTR;
      if (retryable_or_short) {
        if (executor_ != nullptr) {
          {
            std::lock_guard<std::mutex> lock(fallback_mutex_);
            ++fallback_in_flight_;
          }
          // Capture op by value (moved into shared_ptr for std::function
          // copyability).
          auto shared_op = std::make_shared<CompletedOp>(std::move(op));
          executor_->Submit([this, shared_op](bool cancelled) {
            const LiteRtStatus status =
                cancelled ? kLiteRtStatusCancelled
                          : FinishRemainderBlocking(*shared_op);
            FinishWithStatus(*shared_op, status, /*decrement_in_flight=*/true);
            std::lock_guard<std::mutex> lock(fallback_mutex_);
            if (--fallback_in_flight_ == 0) {
              fallback_done_cv_.notify_all();
            }
          });
        } else {
          const LiteRtStatus status = FinishRemainderBlocking(op);
          FinishWithStatus(op, status, /*decrement_in_flight=*/true);
          ++ran_inline;
        }
        continue;
      }
      FinishWithStatus(op, kLiteRtStatusErrorFileIO,
                       /*decrement_in_flight=*/true);
      ++ran_inline;
    }
    return ran_inline;
  }

  void CleanupRingMappingsAndFd() {
    if (ring_fd_ >= 0) {
      if (buffers_registered_) {
        (void)SysIoUringRegister(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr,
                                 0);
        buffers_registered_ = false;
      }
      if (files_registered_) {
        (void)SysIoUringRegister(ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0);
        files_registered_ = false;
      }
    }
    if (sqes_ != nullptr) {
      munmap(sqes_, sqes_size_);
      sqes_ = nullptr;
    }
    if (!single_mmap_ && cq_ring_ptr_ != nullptr) {
      munmap(cq_ring_ptr_, cq_ring_size_);
    }
    cq_ring_ptr_ = nullptr;
    if (sq_ring_ptr_ != nullptr) {
      munmap(sq_ring_ptr_, sq_ring_size_);
      sq_ring_ptr_ = nullptr;
    }
    if (ring_fd_ >= 0) {
      close(ring_fd_);
      ring_fd_ = -1;
    }
  }

  const std::unique_ptr<DirectIoFile> file_;
  const uint64_t bank_offset_;
  const RecordGeometry geometry_;
  const ExpertRecordLayout layout_;
  IoExecutor* const executor_;
  const bool validate_scales_;
  int (*enter_fn_)(int, uint32_t, uint32_t, uint32_t, int*) = nullptr;

  int ring_fd_ = -1;
  bool single_mmap_ = false;
  bool files_registered_ = false;
  bool buffers_registered_ = false;
  uintptr_t reg_buf_base_ = 0;
  size_t reg_buf_size_ = 0;

  void* sq_ring_ptr_ = nullptr;
  size_t sq_ring_size_ = 0;
  void* cq_ring_ptr_ = nullptr;
  size_t cq_ring_size_ = 0;
  struct io_uring_sqe* sqes_ = nullptr;
  size_t sqes_size_ = 0;

  uint32_t* sq_head_ = nullptr;
  uint32_t* sq_tail_ = nullptr;
  uint32_t sq_ring_mask_ = 0;
  uint32_t sq_ring_entries_ = 0;
  uint32_t* sq_array_ = nullptr;

  uint32_t* cq_head_ = nullptr;
  uint32_t* cq_tail_ = nullptr;
  uint32_t cq_ring_mask_ = 0;
  struct io_uring_cqe* cqes_ = nullptr;

  std::mutex mutex_;
  bool shutdown_started_ = false;
  bool stopping_ = false;
  uint32_t submitted_sq_tail_ = 0;
  uint32_t pending_submit_ = 0;
  uint32_t active_in_ring_ = 0;
  Clock::time_point last_cq_progress_;
  std::vector<RequestSlot> slots_;
  std::vector<uint32_t> free_slots_;
  std::deque<PendingRequest> pending_queue_;

  std::mutex fallback_mutex_;
  std::condition_variable fallback_done_cv_;
  size_t fallback_in_flight_ = 0;

  std::atomic<size_t> in_flight_count_{0};
  std::atomic<uint64_t> reads_{0};
  std::atomic<uint64_t> bytes_read_{0};
  std::atomic<uint64_t> read_errors_{0};
  std::atomic<uint64_t> io_wait_us_{0};
  std::atomic<uint64_t> os_read_syscalls_{0};
  std::atomic<uint64_t> short_reads_{0};
};

IoUringExpertRecordSource::IoUringExpertRecordSource(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

IoUringExpertRecordSource::~IoUringExpertRecordSource() {
  if (impl_ != nullptr) {
    impl_->ShutdownAndClose();
  }
}

const ExpertRecordLayout& IoUringExpertRecordSource::layout() const {
  return impl_->layout();
}

RecordGeometry IoUringExpertRecordSource::geometry() const {
  return impl_->geometry();
}

bool IoUringExpertRecordSource::direct_io() const { return impl_->direct_io(); }

LiteRtStatus IoUringExpertRecordSource::ReadRecord(uint32_t expert, void* dst) {
  return impl_->ReadRecordPrefixBlocking(expert, dst,
                                         impl_->geometry().record_stride,
                                         /*observer=*/nullptr);
}

LiteRtStatus IoUringExpertRecordSource::ReadRecordObserved(
    uint32_t expert, void* dst, ReadObserver* observer) {
  return impl_->ReadRecordPrefixBlocking(
      expert, dst, impl_->geometry().record_stride, observer);
}

void IoUringExpertRecordSource::ReadRecordAsync(
    uint32_t expert, void* dst, std::function<void(LiteRtStatus)> done) {
  impl_->QueueAsyncRead(expert, dst, impl_->geometry().record_stride,
                        std::move(done));
}

StreamCounters IoUringExpertRecordSource::counters() const {
  return impl_->counters();
}

LiteRtStatus IoUringExpertRecordSource::ReadRecordPrefix(
    uint32_t expert, void* dst, uint32_t bytes, ReadObserver* observer) {
  return impl_->ReadRecordPrefixBlocking(expert, dst, bytes, observer);
}

void IoUringExpertRecordSource::ReadRecordPrefixAsync(
    uint32_t expert, void* dst, uint32_t bytes,
    std::function<void(LiteRtStatus)> done) {
  impl_->QueueAsyncRead(expert, dst, bytes, std::move(done));
}

LiteRtStatus IoUringExpertRecordSource::ReadScaleTable(uint64_t offset,
                                                       void* dst, size_t size) {
  return impl_->ReadRegionZeroBlocking(offset, dst, size, /*scale_table=*/true);
}

LiteRtStatus IoUringExpertRecordSource::ReadRegionZero(uint64_t offset,
                                                       void* dst, size_t size) {
  return impl_->ReadRegionZeroBlocking(offset, dst, size,
                                       /*scale_table=*/false);
}

void IoUringExpertRecordSource::HintDestinationRange(void* base, size_t bytes) {
  impl_->HintDestinationRange(base, bytes);
}

size_t IoUringExpertRecordSource::PollCompletions() {
  return impl_->PollCompletions();
}

size_t IoUringExpertRecordSource::in_flight() const {
  return impl_->in_flight();
}

namespace io_uring_internal {

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringUnsupportedStub() {
  return litert::Unexpected(
      kLiteRtStatusErrorUnsupported,
      "io_uring expert record source is only supported on Linux");
}

bool ProbeIoUringSupport(int* errno_out) {
  struct io_uring_params params = {};
  const int fd = SysIoUringSetup(kMinRingEntries, &params);
  if (fd < 0) {
    if (errno_out != nullptr) {
      *errno_out = errno;
    }
    return false;
  }
  close(fd);
  if (errno_out != nullptr) {
    *errno_out = 0;
  }
  return true;
}

// Both factories validate the bank before opening. The layout-based source
// retains its direct-only contract; geometry-based banks can use buffered
// reads for the unpinned part of a host cache.
static litert::Expected<std::unique_ptr<IoUringExpertRecordSource>> OpenRing(
    const WeightFileRange& range, const RecordGeometry& geometry,
    const ExpertRecordLayout* layout, const FileSourceOptions& options,
    uint32_t queue_depth, const TestHooks& hooks) {
  if (range.length != geometry.bank_bytes()) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("expert records: the bank has ", range.length,
                     " bytes, expected ", geometry.bank_bytes()));
  }
  if (range.offset > std::numeric_limits<uint64_t>::max() - range.length) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "expert records: the bank ends beyond 2^64");
  }
  const bool require_direct = layout && !hooks.allow_buffered_for_testing;
  if (require_direct && options.direct_io == DirectIoMode::kOff) {
    return litert::Unexpected(
        kLiteRtStatusErrorUnsupported,
        "io_uring expert record source requires direct I/O");
  }
  auto file = DirectIoFile::Open(range, options.direct_io);
  if (!file.HasValue()) {
    return file.Error();
  }
  if ((*file)->size() < range.offset + range.length) {
    return litert::Unexpected(
        kLiteRtStatusErrorFileIO,
        absl::StrCat("expert records: the file has ", (*file)->size(),
                     " bytes, the bank needs ", range.offset + range.length,
                     " (truncated bank)"));
  }
  if ((*file)->native_fd() < 0 || (require_direct && !(*file)->direct_io())) {
    return litert::Unexpected(
        kLiteRtStatusErrorUnsupported,
        "io_uring expert record source requires an O_DIRECT POSIX descriptor");
  }

  auto impl = std::make_unique<IoUringExpertRecordSource::Impl>(
      std::move(*file), range.offset, geometry, layout, options);
  std::string ring_error;
  const LiteRtStatus ring_status =
      impl->InitRing(ClampAndRoundUpPow2(queue_depth), hooks, &ring_error);
  if (ring_status != kLiteRtStatusOk) {
    return litert::Unexpected(ring_status, ring_error);
  }
  return std::make_unique<IoUringExpertRecordSource>(std::move(impl));
}

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringExpertRecordSourceForTesting(const WeightFileRange& range,
                                        const ExpertRecordLayout& layout,
                                        const FileSourceOptions& options,
                                        uint32_t queue_depth,
                                        const TestHooks& hooks) {
  std::string error;
  if (ValidateExpertRecordLayout(layout, range.length, &error) !=
      kLiteRtStatusOk) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument, error);
  }
  return OpenRing(range, RecordGeometryOf(layout), &layout, options,
                  queue_depth, hooks);
}

}  // namespace io_uring_internal

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringRecordSource(const WeightFileRange& range,
                        const RecordGeometry& geometry,
                        const FileSourceOptions& options,
                        uint32_t queue_depth) {
  std::string error;
  if (ValidateRecordGeometry(geometry, range.length, &error) !=
      kLiteRtStatusOk) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument, error);
  }
  return io_uring_internal::OpenRing(range, geometry, /*layout=*/nullptr,
                                     options, queue_depth, {});
}

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringExpertRecordSource(const WeightFileRange& range,
                              const ExpertRecordLayout& layout,
                              const FileSourceOptions& options,
                              uint32_t queue_depth) {
  return io_uring_internal::OpenIoUringExpertRecordSourceForTesting(
      range, layout, options, queue_depth, io_uring_internal::TestHooks{});
}

#else  // !defined(LITERT_HAS_IO_URING)

struct IoUringExpertRecordSource::Impl {
  ExpertRecordLayout layout;
  void ShutdownAndClose() {}
};

IoUringExpertRecordSource::IoUringExpertRecordSource(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

IoUringExpertRecordSource::~IoUringExpertRecordSource() {
  if (impl_ != nullptr) {
    impl_->ShutdownAndClose();
  }
}

const ExpertRecordLayout& IoUringExpertRecordSource::layout() const {
  return impl_->layout;
}

RecordGeometry IoUringExpertRecordSource::geometry() const { return {}; }

bool IoUringExpertRecordSource::direct_io() const { return false; }

LiteRtStatus IoUringExpertRecordSource::ReadRecord(uint32_t /*expert*/,
                                                   void* /*dst*/) {
  return kLiteRtStatusErrorUnsupported;
}

LiteRtStatus IoUringExpertRecordSource::ReadRecordObserved(
    uint32_t /*expert*/, void* /*dst*/, ReadObserver* /*observer*/) {
  return kLiteRtStatusErrorUnsupported;
}

void IoUringExpertRecordSource::ReadRecordAsync(
    uint32_t /*expert*/, void* /*dst*/,
    std::function<void(LiteRtStatus)> done) {
  if (done) {
    done(kLiteRtStatusErrorUnsupported);
  }
}

StreamCounters IoUringExpertRecordSource::counters() const {
  return StreamCounters{};
}

LiteRtStatus IoUringExpertRecordSource::ReadRecordPrefix(
    uint32_t /*expert*/, void* /*dst*/, uint32_t /*bytes*/,
    ReadObserver* /*observer*/) {
  return kLiteRtStatusErrorUnsupported;
}

void IoUringExpertRecordSource::ReadRecordPrefixAsync(
    uint32_t /*expert*/, void* /*dst*/, uint32_t /*bytes*/,
    std::function<void(LiteRtStatus)> done) {
  if (done) {
    done(kLiteRtStatusErrorUnsupported);
  }
}

LiteRtStatus IoUringExpertRecordSource::ReadScaleTable(uint64_t /*offset*/,
                                                       void* /*dst*/,
                                                       size_t /*size*/) {
  return kLiteRtStatusErrorUnsupported;
}

LiteRtStatus IoUringExpertRecordSource::ReadRegionZero(uint64_t /*offset*/,
                                                       void* /*dst*/,
                                                       size_t /*size*/) {
  return kLiteRtStatusErrorUnsupported;
}

void IoUringExpertRecordSource::HintDestinationRange(void* /*base*/,
                                                     size_t /*bytes*/) {}

size_t IoUringExpertRecordSource::PollCompletions() { return 0; }

size_t IoUringExpertRecordSource::in_flight() const { return 0; }

namespace io_uring_internal {

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringUnsupportedStub() {
  return litert::Unexpected(
      kLiteRtStatusErrorUnsupported,
      "io_uring expert record source is only supported on Linux");
}

bool ProbeIoUringSupport(int* errno_out) {
  if (errno_out != nullptr) {
    *errno_out = ENOSYS;
  }
  return false;
}

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringExpertRecordSourceForTesting(const WeightFileRange& /*range*/,
                                        const ExpertRecordLayout& /*layout*/,
                                        const FileSourceOptions& /*options*/,
                                        uint32_t /*queue_depth*/,
                                        const TestHooks& /*hooks*/) {
  return OpenIoUringUnsupportedStub();
}

}  // namespace io_uring_internal

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringExpertRecordSource(const WeightFileRange& /*range*/,
                              const ExpertRecordLayout& /*layout*/,
                              const FileSourceOptions& /*options*/,
                              uint32_t /*queue_depth*/) {
  return io_uring_internal::OpenIoUringUnsupportedStub();
}

litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringRecordSource(const WeightFileRange& /*range*/,
                        const RecordGeometry& /*geometry*/,
                        const FileSourceOptions& /*options*/,
                        uint32_t /*queue_depth*/) {
  return io_uring_internal::OpenIoUringUnsupportedStub();
}

#endif  // defined(LITERT_HAS_IO_URING)

}  // namespace weight_loader::streaming
