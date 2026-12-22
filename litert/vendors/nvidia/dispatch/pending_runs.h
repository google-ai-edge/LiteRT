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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_RUNS_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_RUNS_H_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>   // NOLINT(build/c++11)
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

namespace litert::nvidia {

// The runs that returned to their caller once their work was queued on the
// device, and whose completion nobody has waited for yet: each with the device
// address ranges of its inputs and outputs, and with what completes it.
// Whoever is about to read, write or free such memory, or to queue work,
// joins them first.
//
// A run may only be left pending inside a scope, which a thread opens around
// the runs it defers and whose end joins them.
//
// Free of CUDA: the completion of a run is the run's own, so the bookkeeping
// is tested without a device.
//
// Thread-safe: a join that another thread's join has overtaken returns when
// the runs are complete. With nothing pending, no member calls a completion.
class PendingRuns {
 public:
  // The device addresses [begin, begin + bytes).
  struct Range {
    uintptr_t begin = 0;
    size_t bytes = 0;
  };

  // A run that is left pending.
  struct Run {
    // Whose run it is, e.g. the invocation context. Not owned; alive until
    // the run is completed.
    void* owner = nullptr;
    // Waits for the run and finishes its bookkeeping. Returns 0 on success.
    // Called once, under the lock of this object: it must not call back into
    // it.
    int (*complete)(void* owner) = nullptr;
    // Every input and output of the run.
    std::vector<Range> ranges;
  };

  struct Stats {
    // Scopes opened.
    uint64_t scopes = 0;
    // Runs left pending.
    uint64_t deferred_runs = 0;
    // Calls of JoinAll(), JoinIfOverlapping() and JoinOwner() while runs were
    // pending, and of EndScope().
    uint64_t joins = 0;
    // Of those, the ones that completed runs.
    uint64_t joins_that_found_runs = 0;
  };

  PendingRuns() = default;
  PendingRuns(const PendingRuns&) = delete;
  PendingRuns& operator=(const PendingRuns&) = delete;

  // Whether no run is pending or being completed. One atomic load.
  bool Empty() const { return !pending_.load(std::memory_order_acquire); }

  // Whether the calling thread has a scope open. One atomic load while no
  // thread has one.
  bool ScopeOpenOnThisThread() const {
    if (open_scopes_.load(std::memory_order_acquire) == 0) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return ScopeOpenLocked(std::this_thread::get_id());
  }

  // Opens a scope on the calling thread. Returns nonzero, and opens nothing,
  // if the thread has one open.
  int BeginScope() {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::thread::id thread = std::this_thread::get_id();
    if (ScopeOpenLocked(thread)) {
      return kNoScopeChange;
    }
    scope_threads_.push_back(thread);
    open_scopes_.store(scope_threads_.size(), std::memory_order_release);
    ++stats_.scopes;
    return 0;
  }

  // Completes every pending run, as JoinAll() does, and closes the calling
  // thread's scope. Returns the first failing completion's status; nonzero,
  // without completing anything, if the thread has no scope open.
  int EndScope() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto scope = std::find(scope_threads_.begin(), scope_threads_.end(),
                                 std::this_thread::get_id());
    if (scope == scope_threads_.end()) {
      return kNoScopeChange;
    }
    const int status = JoinLocked();
    scope_threads_.erase(scope);
    open_scopes_.store(scope_threads_.size(), std::memory_order_release);
    return status;
  }

  // Leaves `run` pending.
  void Add(Run run) {
    std::lock_guard<std::mutex> lock(mutex_);
    runs_.push_back(std::move(run));
    pending_.store(true, std::memory_order_release);
    ++stats_.deferred_runs;
  }

  // Completes every pending run, the oldest first, and forgets them, whether
  // they succeed or not. Returns the first failing completion's status.
  int JoinAll() {
    if (Empty()) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return JoinLocked();
  }

  // JoinAll() if a pending run reads or writes an address of
  // [begin, begin + bytes); nothing otherwise.
  int JoinIfOverlapping(uintptr_t begin, size_t bytes) {
    if (Empty()) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const Run& run : runs_) {
      for (const Range& range : run.ranges) {
        if (Overlap(range, Range{begin, bytes})) {
          return JoinLocked();
        }
      }
    }
    ++stats_.joins;
    return 0;
  }

  // JoinAll() if a run of `owner` is pending; nothing otherwise.
  int JoinOwner(const void* owner) {
    if (Empty()) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const Run& run : runs_) {
      if (run.owner == owner) {
        return JoinLocked();
      }
    }
    ++stats_.joins;
    return 0;
  }

  Stats stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
  }

 private:
  // What BeginScope() and EndScope() return when the thread's scope is not
  // what they need.
  static constexpr int kNoScopeChange = -1;

  // Whether the two ranges share an address. Does not overflow.
  static bool Overlap(const Range& a, const Range& b) {
    if (a.bytes == 0 || b.bytes == 0) {
      return false;
    }
    return a.begin < b.begin ? b.begin - a.begin < a.bytes
                             : a.begin - b.begin < b.bytes;
  }

  // Requires `mutex_`.
  bool ScopeOpenLocked(std::thread::id thread) const {
    return std::find(scope_threads_.begin(), scope_threads_.end(), thread) !=
           scope_threads_.end();
  }

  // Completes and forgets the pending runs, and counts the join. Requires
  // `mutex_`.
  int JoinLocked() {
    ++stats_.joins;
    if (runs_.empty()) {
      return 0;
    }
    ++stats_.joins_that_found_runs;
    std::vector<Run> runs;
    runs.swap(runs_);
    int status = 0;
    for (const Run& run : runs) {
      const int run_status = run.complete(run.owner);
      if (status == 0) {
        status = run_status;
      }
    }
    // Only now: a thread that finds nothing pending does not wait for
    // `mutex_`, so it must not find that before the runs are complete.
    pending_.store(false, std::memory_order_release);
    return status;
  }

  mutable std::mutex mutex_;
  // Whether a run is pending or being completed, for Empty(). Written under
  // `mutex_`.
  std::atomic<bool> pending_{false};
  // The size of `scope_threads_`, for ScopeOpenOnThisThread(). Written under
  // `mutex_`.
  std::atomic<size_t> open_scopes_{0};
  // The threads with a scope open. Guarded by `mutex_`.
  std::vector<std::thread::id> scope_threads_;
  // The pending runs, the oldest first. Guarded by `mutex_`.
  std::vector<Run> runs_;
  // Guarded by `mutex_`.
  Stats stats_;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_RUNS_H_
