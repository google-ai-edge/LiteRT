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

#include "ml_drift_delegate/delegate/serialization_weight_cache/page_cache_warmer.h"

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <sys/types.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif  // defined(__APPLE__)
#endif  // !defined(_WIN32) && !defined(__EMSCRIPTEN__)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <thread>  // NOLINT(build/c++11): matches the other delegate threads.
#include <utility>
#include <vector>

#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift_delegate/delegate/serialization_weight_cache/file_util.h"

namespace ml_drift {

namespace {

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
// Reads `ranges` from `read_fd` sequentially into `chunk` using positioned
// reads until all ranges are read, `stop_requested` is set, or a read fails /
// hits EOF or an unrepresentable offset.
void ReadRanges(const FileDescriptor& read_fd,
                absl::Span<const PageCacheWarmer::Range> ranges, char* chunk,
                size_t chunk_size, const std::atomic<bool>& stop_requested,
                std::atomic<uint64_t>& bytes_read) {
  constexpr uint64_t kMaxOffset =
      static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  for (const PageCacheWarmer::Range& range : ranges) {
    uint64_t offset = range.offset;
    uint64_t remaining = range.size;
    while (remaining > 0) {
      if (stop_requested.load(std::memory_order_relaxed)) {
        return;
      }
      if (offset > kMaxOffset) {
        return;
      }
      const size_t count =
          static_cast<size_t>(std::min<uint64_t>(remaining, chunk_size));
      // A positioned read leaves alone the cursor that `read_fd` shares with
      // the descriptor it was duplicated from.
      const ssize_t bytes =
          pread(read_fd.Value(), chunk, count, static_cast<off_t>(offset));
      if (bytes < 0 && errno == EINTR) {
        continue;
      }
      if (bytes <= 0) {
        // Read error or end of file: the read is best effort, give up.
        return;
      }
      const uint64_t read_bytes = static_cast<uint64_t>(bytes);
      offset += read_bytes;
      remaining -= read_bytes;
      bytes_read.fetch_add(read_bytes, std::memory_order_relaxed);
    }
  }
}
#endif  // !defined(_WIN32) && !defined(__EMSCRIPTEN__)

}  // namespace

void PageCacheWarmer::Start(const FileDescriptor& fd,
                            std::vector<Range> ranges) {
  // Ask any active worker to stop before acquiring `mutex_` so a concurrent
  // `Wait()` unblocks promptly.
  stop_requested_.store(true, std::memory_order_relaxed);
  absl::MutexLock lock(mutex_);
  StopLocked();
  bytes_read_.store(0, std::memory_order_relaxed);
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EnqueueLocked(fd, std::move(ranges));
#else
  (void)fd;
  (void)ranges;
#endif  // !defined(_WIN32) && !defined(__EMSCRIPTEN__)
}

void PageCacheWarmer::Enqueue(const FileDescriptor& fd,
                              std::vector<Range> ranges) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  if (ranges.empty() || !fd.IsValid()) {
    return;
  }
  absl::MutexLock lock(mutex_);
  EnqueueLocked(fd, std::move(ranges));
#else
  (void)fd;
  (void)ranges;
#endif  // !defined(_WIN32) && !defined(__EMSCRIPTEN__)
}

void PageCacheWarmer::Stop() {
  if (!active_.load(std::memory_order_acquire)) {
    return;
  }
  // Wake any worker even if another thread currently holds `mutex_` in
  // `Wait()`.
  stop_requested_.store(true, std::memory_order_relaxed);
  absl::MutexLock lock(mutex_);
  StopLocked();
}

void PageCacheWarmer::Wait() {
  absl::MutexLock lock(mutex_);
  if (thread_.joinable()) {
    thread_.join();
  }
  active_.store(false, std::memory_order_release);
}

void PageCacheWarmer::StopLocked() {
  // Set again under `mutex_` in case a concurrent `Start()` cleared it before
  // we acquired the lock.
  stop_requested_.store(true, std::memory_order_relaxed);
  {
    absl::MutexLock queue_lock(queue_mutex_);
    pending_tasks_.clear();
  }
  if (thread_.joinable()) {
    thread_.join();
  }
  {
    absl::MutexLock queue_lock(queue_mutex_);
    worker_idle_ = true;
  }
  active_.store(false, std::memory_order_release);
}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
void PageCacheWarmer::EnqueueLocked(const FileDescriptor& fd,
                                    std::vector<Range> ranges) {
  if (ranges.empty()) {
    return;
  }
  FileDescriptor read_fd = fd.Duplicate();
  if (!read_fd.IsValid()) {
    return;
  }
  {
    absl::MutexLock queue_lock(queue_mutex_);
    if (!worker_idle_) {
      pending_tasks_.push_back(
          Task{.fd = std::move(read_fd), .ranges = std::move(ranges)});
      return;
    }
  }
  if (thread_.joinable()) {
    thread_.join();
  }
  {
    absl::MutexLock queue_lock(queue_mutex_);
    pending_tasks_.push_back(
        Task{.fd = std::move(read_fd), .ranges = std::move(ranges)});
    worker_idle_ = false;
  }
  stop_requested_.store(false, std::memory_order_relaxed);
  active_.store(true, std::memory_order_release);
  thread_ = std::thread([this] { RunWorker(); });
}

void PageCacheWarmer::RunWorker() {
#if defined(__APPLE__)
  // Run below the default quality of service, so that the read takes less
  // away from the threads that the caller keeps working on in the meantime.
  pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, /*relative_priority=*/0);
#endif  // defined(__APPLE__)
  // Large enough for sequential reads to run at the speed of the storage,
  // small enough for Stop() to return within a few milliseconds.
  constexpr size_t kChunkSize = 4 * 1024 * 1024;
  const std::unique_ptr<char[]> chunk(new (std::nothrow) char[kChunkSize]);
  if (chunk == nullptr) {
    absl::MutexLock queue_lock(queue_mutex_);
    pending_tasks_.clear();
    worker_idle_ = true;
    return;
  }
  while (true) {
    Task task;
    {
      absl::MutexLock queue_lock(queue_mutex_);
      if (stop_requested_.load(std::memory_order_relaxed) ||
          pending_tasks_.empty()) {
        worker_idle_ = true;
        return;
      }
      task = std::move(pending_tasks_.front());
      pending_tasks_.pop_front();
    }
    ReadRanges(task.fd, task.ranges, chunk.get(), kChunkSize, stop_requested_,
               bytes_read_);
  }
}
#endif  // !defined(_WIN32) && !defined(__EMSCRIPTEN__)

}  // namespace ml_drift
