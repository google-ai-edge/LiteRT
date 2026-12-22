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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_COPIES_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_COPIES_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>  // NOLINT(build/c++11)
#include <vector>

namespace litert::nvidia {

// The most address ranges PendingCopies remembers. Copies that would take it
// beyond that are waited for at once.
inline constexpr size_t kMaxPendingCopyRanges = 1024;

// Device copies queued on the NULL stream that nobody has waited for yet, with
// the device address ranges they read and write: whoever is about to read,
// write or free device memory, or to queue work that does, joins them first.
//
// Free of CUDA: the device calls are passed in (pending_copies_cuda.h binds
// them), so the bookkeeping is tested without a device.
//
// Thread-safe. With nothing pending, no member makes a call through Ops.
class PendingCopies {
 public:
  // The device calls. The ones that return int return 0 on success.
  struct Ops {
    // The calling thread's current device.
    int (*get_device)(int* device) = nullptr;
    int (*set_device)(int device) = nullptr;
    // Waits for the NULL stream of the current device.
    int (*synchronize_null_stream)() = nullptr;
    // Whether the NULL stream of the current device still has work to run.
    // Must leave no device error behind.
    bool (*null_stream_busy)() = nullptr;
    // Hands the work queued on the NULL stream of the current device to the
    // device (a driver may batch launches until asked). Must leave no device
    // error behind.
    void (*submit_null_stream)() = nullptr;
  };

  // The device addresses [begin, begin + bytes).
  struct Range {
    uintptr_t begin = 0;
    size_t bytes = 0;
  };

  struct Stats {
    // NoteQueued() calls, and the copies and bytes they queued.
    uint64_t queued_calls = 0;
    uint64_t queued_copies = 0;
    uint64_t queued_bytes = 0;
    // Waits for pending copies, and those of them that found the NULL stream
    // still busy.
    uint64_t joins = 0;
    uint64_t joins_that_waited = 0;
    // NoteBlockingFallback() calls.
    uint64_t blocking_fallbacks = 0;
  };

  explicit PendingCopies(const Ops& ops) : ops_(ops) {}

  PendingCopies(const PendingCopies&) = delete;
  PendingCopies& operator=(const PendingCopies&) = delete;

  // Whether nothing is pending. One atomic load.
  bool Empty() const { return !pending_.load(std::memory_order_acquire); }

  // To call after copies were launched on the NULL stream of `device`, which
  // must be the calling thread's current device: remembers their ranges and
  // submits the work. `ranges` holds the source range and then the destination
  // range of each copy, so `num_ranges` is twice the number of copies; `bytes`
  // is what they copy in total.
  //
  // Waits first for pending copies of another device. Waits for the launched
  // copies themselves when their ranges do not fit kMaxPendingCopyRanges.
  // Returns the first failing Ops status; nothing is pending after a failure.
  // Does nothing without ranges.
  int NoteQueued(int device, const Range* ranges, size_t num_ranges,
                 size_t bytes) {
    if (num_ranges == 0) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.queued_calls;
    stats_.queued_copies += num_ranges / 2;
    stats_.queued_bytes += bytes;
    int status = 0;
    if (!ranges_.empty() && device_ != device) {
      status = WaitLocked();
    }
    device_ = device;
    if (status != 0 || ranges_.size() + num_ranges > kMaxPendingCopyRanges) {
      // Too many to remember, or the wait above failed: waits for these
      // copies too, so that nothing stays pending.
      const int wait_status = WaitLocked();
      return status != 0 ? status : wait_status;
    }
    ranges_.insert(ranges_.end(), ranges, ranges + num_ranges);
    pending_.store(true, std::memory_order_release);
    ops_.submit_null_stream();
    return 0;
  }

  // Counts copies that were asked to be queued and were waited for instead.
  void NoteBlockingFallback() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.blocking_fallbacks;
  }

  // Waits for the pending copies with their device current, restores the
  // caller's device, and forgets the ranges. Returns the first failing Ops
  // status; nothing is pending after a failure either.
  int Join() {
    if (Empty()) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_.load(std::memory_order_relaxed) ? WaitLocked() : 0;
  }

  // Join() if [begin, begin + bytes) overlaps a range that a pending copy
  // reads or writes; nothing otherwise.
  int JoinIfOverlapping(uintptr_t begin, size_t bytes) {
    if (Empty()) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const Range& range : ranges_) {
      if (Overlap(range, Range{begin, bytes})) {
        return WaitLocked();
      }
    }
    return 0;
  }

  Stats stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
  }

 private:
  // Whether the two ranges share an address. Does not overflow.
  static bool Overlap(const Range& a, const Range& b) {
    if (a.bytes == 0 || b.bytes == 0) {
      return false;
    }
    return a.begin < b.begin ? b.begin - a.begin < a.bytes
                             : a.begin - b.begin < b.bytes;
  }

  // Waits for the NULL stream of `device_` and forgets the ranges, whether the
  // wait succeeds or not. Requires `mutex_`.
  int WaitLocked() {
    int caller_device = device_;
    int status = ops_.get_device(&caller_device);
    bool switched = false;
    if (status == 0 && caller_device != device_) {
      status = ops_.set_device(device_);
      switched = status == 0;
    }
    if (status == 0) {
      const bool busy = ops_.null_stream_busy();
      status = ops_.synchronize_null_stream();
      ++stats_.joins;
      if (busy) {
        ++stats_.joins_that_waited;
      }
    }
    if (switched) {
      const int restore_status = ops_.set_device(caller_device);
      if (status == 0) {
        status = restore_status;
      }
    }
    ranges_.clear();
    pending_.store(false, std::memory_order_release);
    return status;
  }

  const Ops ops_;
  mutable std::mutex mutex_;
  // Whether `ranges_` is not empty, for Empty(). Written under `mutex_`.
  std::atomic<bool> pending_{false};
  // The device of the pending copies. Guarded by `mutex_`.
  int device_ = -1;
  // What the pending copies read and write. Guarded by `mutex_`.
  std::vector<Range> ranges_;
  // Guarded by `mutex_`.
  Stats stats_;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_COPIES_H_
