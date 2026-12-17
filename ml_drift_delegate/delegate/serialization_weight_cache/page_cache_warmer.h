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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SERIALIZATION_WEIGHT_CACHE_PAGE_CACHE_WARMER_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SERIALIZATION_WEIGHT_CACHE_PAGE_CACHE_WARMER_H_

#include <atomic>
#include <cstdint>
#include <deque>
#include <thread>  // NOLINT(build/c++11): matches the other delegate threads.
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "ml_drift_delegate/delegate/serialization_weight_cache/file_util.h"

namespace ml_drift {

// Reads byte ranges of a file on a background thread so that the operating
// system has them in its page cache.
//
// This helps when the ranges are about to be accessed through a memory mapping
// of the file: pages that are already in the page cache don't have to be read
// from storage when the mapping is first accessed. The mapping itself is never
// touched, so the pages aren't added to the resident set of the process.
//
// The read is best effort. Read errors end the current task silently, and
// `Stop()` abandons whatever hasn't been read yet.
//
// This class is thread-safe.
class PageCacheWarmer {
 public:
  // A range of bytes in a file.
  struct Range {
    uint64_t offset = 0;
    uint64_t size = 0;
  };

  PageCacheWarmer() = default;
  PageCacheWarmer(const PageCacheWarmer&) = delete;
  PageCacheWarmer& operator=(const PageCacheWarmer&) = delete;
  ~PageCacheWarmer() { Stop(); }

  // Stops any read in progress, resets `bytes_read()` to zero, and starts
  // reading `ranges` of `fd` in order on a background thread.
  //
  // `fd` is duplicated and is only read with positioned reads: its cursor
  // doesn't move, and the caller may close it as soon as this returns.
  //
  // Does not start a read if `ranges` is empty, `fd` is invalid, or on
  // platforms without positioned reads or threads (Windows, Web).
  void Start(const FileDescriptor& fd, std::vector<Range> ranges);

  // Appends `ranges` of `fd` to be read on the background thread without
  // stopping an in-progress read, starting the background thread if idle.
  //
  // `fd` is duplicated and is only read with positioned reads: its cursor
  // doesn't move, and the caller may close it as soon as this returns.
  //
  // Does nothing if `ranges` is empty, `fd` is invalid, or on platforms
  // without positioned reads or threads (Windows, Web).
  void Enqueue(const FileDescriptor& fd, std::vector<Range> ranges);

  // Asks the background thread to stop, discards any queued ranges, and waits
  // for the thread to exit. The wait is bounded by a single chunk read. Does
  // nothing if no read is in progress.
  void Stop();

  // Waits for the background thread to finish reading all queued ranges.
  void Wait();

  // Returns the number of bytes read since construction or the last `Start()`.
  uint64_t bytes_read() const {
    return bytes_read_.load(std::memory_order_relaxed);
  }

 private:
  struct Task {
    FileDescriptor fd;
    std::vector<Range> ranges;
  };

  void StopLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  void EnqueueLocked(const FileDescriptor& fd, std::vector<Range> ranges)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void RunWorker();
#endif  // !defined(_WIN32) && !defined(__EMSCRIPTEN__)

  // Whether a background thread may need to be joined. Lets `Stop()` return
  // without locking on hot paths.
  std::atomic<bool> active_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint64_t> bytes_read_{0};
  absl::Mutex mutex_;
  // Acquired after `mutex_` by callers; the worker thread acquires only
  // `queue_mutex_` so joining `thread_` under `mutex_` cannot deadlock.
  absl::Mutex queue_mutex_ ABSL_ACQUIRED_AFTER(mutex_);
  bool worker_idle_ ABSL_GUARDED_BY(queue_mutex_) = true;
  std::deque<Task> pending_tasks_ ABSL_GUARDED_BY(queue_mutex_);
  std::thread thread_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SERIALIZATION_WEIGHT_CACHE_PAGE_CACHE_WARMER_H_
