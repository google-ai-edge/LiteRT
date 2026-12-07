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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MASK_FILL_KERNEL_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MASK_FILL_KERNEL_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

#if !defined(__CUDACC__)
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#endif

// Reconstructs a [rows, cols] byte attention mask on device from per-row
// half-open intervals `bounds[2 * r] = lo`, `bounds[2 * r + 1] = hi`, setting
// byte (r, c) to 1 iff lo <= c < hi and 0 otherwise.
extern "C" cudaError_t LiteRtNvidiaLaunchFillBoolIntervals(
    void* dst, const int32_t* bounds, int32_t rows, int32_t cols,
    cudaStream_t stream);

#if !defined(__CUDACC__)
namespace litert {
namespace nvidia {

// Verifies every byte in `row[0..cols)` is strictly 0x00 or 0x01 and that all
// 0x01 bytes form at most one contiguous half-open interval [lo, hi).
// An all-zero row yields `out_lo = 0, out_hi = 0`. Returns false immediately on
// any non-boolean byte or disjoint interval.
inline bool ScanBoolMaskRow(const uint8_t* row, int32_t cols, int32_t* out_lo,
                            int32_t* out_hi) {
  if (row == nullptr || cols < 0 || out_lo == nullptr || out_hi == nullptr) {
    return false;
  }
  int state = 0;
  int32_t lo = 0;
  int32_t hi = 0;
  int32_t col = 0;

  auto step_byte = [&](int32_t idx) -> bool {
    const uint8_t value = row[idx];
    if (value > 1u) {
      return false;
    }
    if (state == 0) {
      if (value == 1u) {
        lo = idx;
        state = 1;
      }
    } else if (state == 1) {
      if (value == 0u) {
        hi = idx;
        state = 2;
      }
    } else if (value != 0u) {
      return false;
    }
    return true;
  };

  while (col < cols && (reinterpret_cast<uintptr_t>(row + col) & 7u) != 0) {
    if (!step_byte(col)) {
      return false;
    }
    ++col;
  }

  constexpr uint64_t kAllOnes = 0x0101010101010101ULL;
  while (cols - col >= 32) {
    uint64_t w0;
    uint64_t w1;
    uint64_t w2;
    uint64_t w3;
    std::memcpy(&w0, row + col, sizeof(w0));
    std::memcpy(&w1, row + col + 8, sizeof(w1));
    std::memcpy(&w2, row + col + 16, sizeof(w2));
    std::memcpy(&w3, row + col + 24, sizeof(w3));
    if (state == 1) {
      if (((w0 ^ kAllOnes) | (w1 ^ kAllOnes) | (w2 ^ kAllOnes) |
           (w3 ^ kAllOnes)) == 0) {
        col += 32;
        continue;
      }
    } else {
      if ((w0 | w1 | w2 | w3) == 0) {
        col += 32;
        continue;
      }
    }
    for (int offset = 0; offset < 32; ++offset) {
      if (!step_byte(col + offset)) {
        return false;
      }
    }
    col += 32;
  }

  while (cols - col >= 8) {
    uint64_t w;
    std::memcpy(&w, row + col, sizeof(w));
    if (state == 1) {
      if (w == kAllOnes) {
        col += 8;
        continue;
      }
    } else if (w == 0) {
      col += 8;
      continue;
    }
    for (int offset = 0; offset < 8; ++offset) {
      if (!step_byte(col + offset)) {
        return false;
      }
    }
    col += 8;
  }

  while (col < cols) {
    if (!step_byte(col)) {
      return false;
    }
    ++col;
  }

  if (state == 0) {
    *out_lo = 0;
    *out_hi = 0;
  } else if (state == 1) {
    *out_lo = lo;
    *out_hi = cols;
  } else {
    *out_lo = lo;
    *out_hi = hi;
  }
  return true;
}

// Persistent CPU worker pool for parallel host-side verification and interval
// extraction of large [rows, cols] boolean attention masks. Workers are lazily
// started once when a scan meets `kParallelThresholdBytes`.
class BoolMaskScanPool {
 public:
  static constexpr size_t kParallelThresholdBytes = size_t{8} << 20;

  explicit BoolMaskScanPool(size_t worker_count = 0)
      : requested_workers_(worker_count) {}

  ~BoolMaskScanPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
      ++generation_;
    }
    work_cv_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  BoolMaskScanPool(const BoolMaskScanPool&) = delete;
  BoolMaskScanPool& operator=(const BoolMaskScanPool&) = delete;

  bool Scan(const uint8_t* data, int32_t rows, int32_t cols, int32_t* bounds) {
    if (data == nullptr || bounds == nullptr || rows <= 0 || cols <= 0) {
      return false;
    }
    if (static_cast<size_t>(cols) >
        static_cast<size_t>(-1) / static_cast<size_t>(rows)) {
      return false;
    }
    const size_t total_bytes =
        static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (rows < 2 || total_bytes < kParallelThresholdBytes) {
      return ScanRange(data, 0, rows, cols, bounds, nullptr);
    }

    std::lock_guard<std::mutex> call_lock(call_mu_);
    EnsureWorkers();
    if (workers_.empty()) {
      return ScanRange(data, 0, rows, cols, bounds, nullptr);
    }

    const int32_t participant_count = static_cast<int32_t>(workers_.size() + 1);
    const int32_t chunk_rows =
        std::clamp(rows / (participant_count * 4), 1, 16);
    {
      std::lock_guard<std::mutex> lock(mu_);
      job_data_ = data;
      job_rows_ = rows;
      job_cols_ = cols;
      job_bounds_ = bounds;
      job_chunk_rows_ = chunk_rows;
      next_row_.store(0, std::memory_order_relaxed);
      ok_.store(true, std::memory_order_relaxed);
      remaining_workers_ = workers_.size();
      ++generation_;
    }
    work_cv_.notify_all();

    RunChunks();

    {
      std::unique_lock<std::mutex> lock(mu_);
      done_cv_.wait(lock, [this] { return remaining_workers_ == 0; });
    }
    return ok_.load(std::memory_order_acquire);
  }

  size_t worker_count() const {
    std::lock_guard<std::mutex> call_lock(call_mu_);
    return workers_.size();
  }

 private:
  static bool ScanRange(const uint8_t* data, int32_t row_begin, int32_t row_end,
                        int32_t cols, int32_t* bounds, std::atomic<bool>* ok) {
    const size_t stride = static_cast<size_t>(cols);
    for (int32_t row = row_begin; row < row_end; ++row) {
      if (ok != nullptr && !ok->load(std::memory_order_relaxed)) {
        return false;
      }
      int32_t lo = 0;
      int32_t hi = 0;
      if (!ScanBoolMaskRow(data + static_cast<size_t>(row) * stride, cols, &lo,
                           &hi)) {
        if (ok != nullptr) {
          ok->store(false, std::memory_order_relaxed);
        }
        return false;
      }
      bounds[static_cast<size_t>(row) * 2] = lo;
      bounds[static_cast<size_t>(row) * 2 + 1] = hi;
    }
    return true;
  }

  void EnsureWorkers() {
    if (workers_initialized_) {
      return;
    }
    workers_initialized_ = true;
    size_t count = requested_workers_;
    if (count == 0) {
      const unsigned hw = std::thread::hardware_concurrency();
      const unsigned total = std::clamp(hw / 2u, 2u, 8u);
      count = static_cast<size_t>(total - 1u);
    }
    workers_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      workers_.emplace_back([this] { WorkerLoop(); });
    }
  }

  void RunChunks() {
    while (ok_.load(std::memory_order_relaxed)) {
      const int32_t start =
          next_row_.fetch_add(job_chunk_rows_, std::memory_order_relaxed);
      if (start >= job_rows_) {
        break;
      }
      const int32_t end = start + std::min(job_chunk_rows_, job_rows_ - start);
      if (!ScanRange(job_data_, start, end, job_cols_, job_bounds_, &ok_)) {
        break;
      }
    }
  }

  void WorkerLoop() {
    uint64_t seen_generation = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lock(mu_);
        work_cv_.wait(lock, [this, seen_generation] {
          return stopping_ || generation_ != seen_generation;
        });
        if (stopping_) {
          return;
        }
        seen_generation = generation_;
      }
      RunChunks();
      bool notify_caller = false;
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (--remaining_workers_ == 0) {
          notify_caller = true;
        }
      }
      if (notify_caller) {
        done_cv_.notify_one();
      }
    }
  }

  mutable std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  size_t requested_workers_ = 0;
  bool workers_initialized_ = false;
  std::vector<std::thread> workers_;
  bool stopping_ = false;
  uint64_t generation_ = 0;
  size_t remaining_workers_ = 0;
  const uint8_t* job_data_ = nullptr;
  int32_t job_rows_ = 0;
  int32_t job_cols_ = 0;
  int32_t* job_bounds_ = nullptr;
  int32_t job_chunk_rows_ = 1;
  std::atomic<int32_t> next_row_{0};
  std::atomic<bool> ok_{true};
};

}  // namespace nvidia
}  // namespace litert
#endif  // !defined(__CUDACC__)

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MASK_FILL_KERNEL_H_
