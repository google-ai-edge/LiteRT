/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/runners/ynnpack/runner.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>  // NOLINT(build/c++11): std::thread for OSS portability.
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && \
    (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/backends/ynnpack/graph.h"
#include "tensor/backends/ynnpack/utils.h"
#include "tensor/buffer.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {
namespace {

inline void CpuRelax() {
#if defined(_MSC_VER) && !defined(__clang__) && \
    (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

}  // namespace

YnnpackScheduler::YnnpackScheduler(int num_background_threads,
                                   absl::Duration spin_duration)
    : spin_duration_(spin_duration) {
  if (num_background_threads <= 0) return;
  workers_.reserve(static_cast<size_t>(num_background_threads));
  for (int i = 0; i < num_background_threads; ++i) {
    workers_.emplace_back([this]() { WorkerLoop(); });
  }
}

YnnpackScheduler::~YnnpackScheduler() {
  {
    absl::MutexLock lock(mutex_);
    stop_.store(true, std::memory_order_release);
  }
  cv_.SignalAll();
  for (std::thread& worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

void YnnpackScheduler::WorkerLoop() {
  while (true) {
    Task task;
    bool got_task = false;
    if (pending_tasks_.load(std::memory_order_acquire) > 0) {
      absl::MutexLock lock(mutex_);
      if (!queue_.empty()) {
        task = queue_.front();
        queue_.pop_front();
        pending_tasks_.fetch_sub(1, std::memory_order_relaxed);
        got_task = true;
      }
    }
    if (got_task) {
      task.fn(task.context);
      continue;
    }
    if (stop_.load(std::memory_order_acquire)) {
      return;
    }
    if (spin_duration_ > absl::ZeroDuration()) {
      const absl::Time spin_start = absl::Now();
      const absl::Time deadline = spin_start + spin_duration_;
      while (pending_tasks_.load(std::memory_order_acquire) == 0 &&
             !stop_.load(std::memory_order_acquire)) {
        for (int i = 0; i < 64; ++i) {
          if (pending_tasks_.load(std::memory_order_acquire) != 0 ||
              stop_.load(std::memory_order_acquire)) {
            break;
          }
          CpuRelax();
        }
        // `absl::Now()` is not monotonic: also stop spinning if the clock
        // steps backwards.
        const absl::Time now = absl::Now();
        if (now >= deadline || now < spin_start) {
          break;
        }
      }
      if (pending_tasks_.load(std::memory_order_acquire) != 0) {
        continue;
      }
      if (stop_.load(std::memory_order_acquire)) {
        return;
      }
    }
    {
      absl::MutexLock lock(mutex_);
      if (queue_.empty() && !stop_.load(std::memory_order_acquire)) {
        sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
        while (queue_.empty() && !stop_.load(std::memory_order_acquire)) {
          cv_.Wait(&mutex_);
        }
        sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
      }
      if (!queue_.empty()) {
        task = queue_.front();
        queue_.pop_front();
        pending_tasks_.fetch_sub(1, std::memory_order_relaxed);
        got_task = true;
      }
    }
    if (got_task) {
      task.fn(task.context);
    } else if (stop_.load(std::memory_order_acquire)) {
      return;
    }
  }
}

void YnnpackScheduler::Enqueue(void (*fn)(void*), void* context) {
  {
    absl::MutexLock lock(mutex_);
    queue_.push_back(Task{.fn = fn, .context = context});
    pending_tasks_.fetch_add(1, std::memory_order_release);
  }
  if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
    cv_.Signal();
  }
}

int YnnpackScheduler::NumThreads(void* self) {
  return reinterpret_cast<YnnpackScheduler*>(self)->num_background_threads();
}

void YnnpackScheduler::Schedule(void* self, void* context,
                                void (*task)(void* context)) {
  reinterpret_cast<YnnpackScheduler*>(self)->Enqueue(task, context);
}

const ynn_scheduler* YnnpackScheduler::Vtable() {
  static const ynn_scheduler kScheduler = {NumThreads, Schedule};
  return &kScheduler;
}

absl::Status YnnpackRunner::CreateRuntime() {
  // `NnpackRunner` only calls this once, and `SetNumThreads` / `SetThreadpool`
  // fail from then on, so any owned thread pool is created right before the
  // runtime that uses it, and lives as long as the runner.
  ynn_threadpool_t active_pool = external_threadpool_;
  if (active_pool == nullptr) {
    if (num_threads_ > 1 && scheduler_ == nullptr) {
      scheduler_ = std::make_unique<YnnpackScheduler>(
          static_cast<int>(num_threads_) - 1);
    }
    if (scheduler_ != nullptr && threadpool_ == nullptr) {
      ynn_threadpool_t raw_threadpool = nullptr;
      LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
          ynn_create_threadpool(YnnpackScheduler::Vtable(), scheduler_.get(),
                                /*flags=*/0, &raw_threadpool),
          "ynn_create_threadpool"));
      threadpool_.reset(raw_threadpool);
    }
    active_pool = threadpool_.get();
  }

  auto& ynn_graph = static_cast<YnnpackGraph&>(*graph_);
  ynn_subgraph_t sg = ynn_graph.GetSubgraph();
  ynn_threadpool_t optimize_pool =
      optimize_threadpool_ != nullptr
          ? optimize_threadpool_
          : (optimize_without_threadpool_ ? nullptr : active_pool);
  LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
      ynn_optimize_subgraph(sg, optimize_pool, /*flags=*/0),
      "ynn_optimize_subgraph"));

  ynn_runtime* raw_runtime = nullptr;
  LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
      ynn_create_runtime(sg, active_pool, /*flags=*/0, &raw_runtime),
      "ynn_create_runtime"));
  runtime_.reset(raw_runtime);
  // `ynn_runtime` retains a ref-counted pointer to `sg` and owns packed copies
  // of `packed_only` static filters (while still reading raw quantization
  // scale arrays at invoke time). Release the duplicate subgraph handle and
  // internal `tensor_index_` entries.
  //
  // IMPORTANT: YNNPACK's process-global `constant_cache()` keys folded
  // constants by `(ynn_type, extents, raw_ptr)` and keeps weak references
  // lockable for the lifetime of `runtime_`. Therefore we must keep backing
  // buffers pinned while `runtime_` is alive (destroyed before `graph_` in
  // `~YnnpackRunner`) so heap/anonymous-mmap virtual addresses cannot be
  // recycled and alias stale cached weights. For address-stable file-backed
  // mappings (`HasStableAddressAfterRelease()`), we can still advise
  // `ReleaseMaterializedData()` (`MADV_DONTNEED`) to evict clean physical
  // pages while keeping the virtual address range reserved.
  ynn_graph.DeleteSubgraph();
  absl::flat_hash_set<const Buffer*> released_buffers;
  for (NnpackValue& val : ynn_graph.mutable_values()) {
    if (val.packed_only && val.info.buffer != nullptr &&
        val.info.buffer->HasStableAddressAfterRelease() &&
        released_buffers.insert(val.info.buffer.get()).second) {
      val.info.buffer->ReleaseMaterializedData();
    }
  }
  const auto& values = ynn_graph.values();
  auto& tensor_index = ynn_graph.mutable_tensor_index();
  for (auto it = tensor_index.begin(); it != tensor_index.end();) {
    if (it->second >= values.size() || values[it->second].flags == 0) {
      tensor_index.erase(it++);
    } else {
      ++it;
    }
  }
  ynn_graph.mutable_external_outputs().clear();
  return absl::OkStatus();
}

absl::Status YnnpackRunner::SetExternalValueShape(
    uint32_t id, absl::Span<const size_t> dims) {
  return YnnStatusToAbsl(
      ynn_set_external_value_shape(runtime_.get(), id, dims.size(),
                                   dims.empty() ? nullptr : dims.data()),
      "ynn_set_external_value_shape");
}

absl::Status YnnpackRunner::ReshapeRuntime() {
  return YnnStatusToAbsl(ynn_reshape_runtime(runtime_.get()),
                         "ynn_reshape_runtime");
}

absl::Status YnnpackRunner::GetExternalValueShape(uint32_t id,
                                                  std::vector<size_t>& dims) {
  // `rank` is an in/out parameter: on input it is the capacity of `shape_arr`.
  size_t rank = YNN_MAX_TENSOR_RANK;
  std::array<size_t, YNN_MAX_TENSOR_RANK> shape_arr{};
  LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
      ynn_get_external_value_shape(runtime_.get(), id, &rank, shape_arr.data()),
      "ynn_get_external_value_shape"));
  dims.assign(shape_arr.begin(), shape_arr.begin() + rank);
  return absl::OkStatus();
}

absl::Status YnnpackRunner::SetupExternalValues(
    absl::Span<NnpackValue> values,
    const absl::flat_hash_map<uint32_t, std::shared_ptr<Buffer>>&
        external_buffers,
    std::vector<LockedBufferSpan<const std::byte>>& locks) {
  locks.reserve(values.size());
  for (NnpackValue& value : values) {
    if (value.flags == 0) {
      continue;
    }
    const auto it = external_buffers.find(value.id);
    if (it == external_buffers.end() || it->second == nullptr) {
      return absl::FailedPreconditionError(
          absl::StrFormat("External value %u missing host buffer", value.id));
    }
    LockedBufferSpan<const std::byte> lock = it->second->Lock();
    if (lock.data() == nullptr) {
      return absl::FailedPreconditionError(
          absl::StrFormat("External value %u could not be locked", value.id));
    }
    LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
        ynn_set_external_value_data(runtime_.get(), value.id,
                                    const_cast<std::byte*>(lock.data())),
        "ynn_set_external_value_data"));
    locks.push_back(std::move(lock));
  }
  return absl::OkStatus();
}

absl::Status YnnpackRunner::InvokeRuntime() {
  return YnnStatusToAbsl(ynn_invoke_runtime(runtime_.get()),
                         "ynn_invoke_runtime");
}

}  // namespace litert::tensor
