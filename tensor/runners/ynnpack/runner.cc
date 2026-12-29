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

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <limits.h>
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <thread>  // NOLINT(build/c++11): std::thread for OSS portability.
#include <utility>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/base/config.h"  // from @com_google_absl  // IWYU pragma: keep
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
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
#elif (defined(__x86_64__) || defined(__i386__)) && \
    ABSL_HAVE_BUILTIN(__builtin_ia32_pause)
  __builtin_ia32_pause();
#elif defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM))
  __yield();
#elif (defined(__aarch64__) || defined(__arm__)) && \
    ABSL_HAVE_BUILTIN(__builtin_arm_yield)
  __builtin_arm_yield();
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
    stop_ = true;
  }
  stopping_.store(true, std::memory_order_release);
  cv_.SignalAll();
  for (std::thread& worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

void YnnpackScheduler::WorkerLoop() {
  while (true) {
    Task task = {};
    absl::Time spin_start = absl::InfinitePast();
    absl::Time deadline = absl::InfinitePast();
    bool has_deadline = false;

    while (true) {
      if (pending_tasks_.load(std::memory_order_acquire) == 0 &&
          !stopping_.load(std::memory_order_relaxed) &&
          spin_duration_ > absl::ZeroDuration()) {
        if (!has_deadline) {
          spin_start = absl::Now();
          deadline = spin_start + spin_duration_;
          has_deadline = true;
        }
        while (pending_tasks_.load(std::memory_order_acquire) == 0 &&
               !stopping_.load(std::memory_order_relaxed)) {
          for (int i = 0; i < 64; ++i) {
            if (pending_tasks_.load(std::memory_order_acquire) != 0 ||
                stopping_.load(std::memory_order_relaxed)) {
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
      }

      {
        absl::MutexLock lock(mutex_);
        if (!queue_.empty()) {
          task = queue_.front();
          queue_.pop_front();
          pending_tasks_.store(queue_.size(), std::memory_order_relaxed);
          break;
        }
        if (stop_) {
          return;
        }
        // Preserve the idle spin deadline across failed dequeues so workers
        // that lose a task race continue spinning before blocking on `cv_`.
        if (spin_duration_ > absl::ZeroDuration()) {
          if (!has_deadline) {
            spin_start = absl::Now();
            deadline = spin_start + spin_duration_;
            has_deadline = true;
            continue;
          }
          const absl::Time now = absl::Now();
          if (now < deadline && now >= spin_start) {
            continue;
          }
        }
        while (queue_.empty() && !stop_) {
          ++sleeping_workers_;
          cv_.Wait(&mutex_);
          --sleeping_workers_;
        }
        if (queue_.empty()) {
          return;
        }
        task = queue_.front();
        queue_.pop_front();
        pending_tasks_.store(queue_.size(), std::memory_order_relaxed);
        break;
      }
    }
    task.fn(task.context);
  }
}

void YnnpackScheduler::Enqueue(void (*fn)(void* context), void* context) {
  bool wake = false;
  {
    absl::MutexLock lock(mutex_);
    queue_.push_back(Task{.fn = fn, .context = context});
    pending_tasks_.store(queue_.size(), std::memory_order_release);
    wake = sleeping_workers_ > 0;
  }
  if (wake) {
    cv_.Signal();
  }
}

namespace internal {

absl::Status RunWithStackSize(absl::FunctionRef<absl::Status()> fn,
                              [[maybe_unused]] size_t stack_bytes) {
#if defined(_WIN32) || defined(__unix__) || defined(__APPLE__)
  constexpr size_t kDefaultCompilerStackBytes =
      sizeof(void*) >= 8 ? (size_t{64} << 20) : (size_t{16} << 20);
  size_t target_stack_bytes =
      stack_bytes > 0 ? stack_bytes : kDefaultCompilerStackBytes;
  struct ThreadContext {
    absl::FunctionRef<absl::Status()> fn;
    absl::Status status;
  } ctx{fn, absl::OkStatus()};
#if defined(_WIN32)
  // The main thread of a Windows process only has a 1 MiB stack.
  const unsigned int win_stack_bytes =
      static_cast<unsigned int>(std::min<size_t>(
          target_stack_bytes, std::numeric_limits<unsigned int>::max()));
  const uintptr_t thread = _beginthreadex(
      /*security=*/nullptr, win_stack_bytes,
      [](void* raw) -> unsigned int {
        auto* c = static_cast<ThreadContext*>(raw);
        c->status = c->fn();
        return 0;
      },
      &ctx, STACK_SIZE_PARAM_IS_A_RESERVATION, /*thrdaddr=*/nullptr);
  if (thread != 0) {
    HANDLE handle = reinterpret_cast<HANDLE>(thread);
    WaitForSingleObject(handle, INFINITE);
    CloseHandle(handle);
    return ctx.status;
  }
  return fn();
#else
#ifdef PTHREAD_STACK_MIN
  const int64_t min_stack = PTHREAD_STACK_MIN;
  if (min_stack > 0) {
    target_stack_bytes =
        std::max<size_t>(target_stack_bytes, static_cast<size_t>(min_stack));
  }
#endif
  const int64_t raw_page_size = sysconf(_SC_PAGESIZE);
  const size_t page_size =
      raw_page_size > 0 ? static_cast<size_t>(raw_page_size) : 4096;
  const size_t rem = target_stack_bytes % page_size;
  if (rem != 0 && target_stack_bytes <=
                      std::numeric_limits<size_t>::max() - (page_size - rem)) {
    target_stack_bytes += page_size - rem;
  }

  struct PthreadAttrGuard {
    pthread_attr_t attr;
    bool initialized = false;
    PthreadAttrGuard() { initialized = (pthread_attr_init(&attr) == 0); }
    ~PthreadAttrGuard() {
      if (initialized) {
        pthread_attr_destroy(&attr);
      }
    }
    PthreadAttrGuard(const PthreadAttrGuard&) = delete;
    PthreadAttrGuard& operator=(const PthreadAttrGuard&) = delete;
  } attr_guard;

  if (!attr_guard.initialized) {
    return fn();
  }
  if (pthread_attr_setstacksize(&attr_guard.attr, target_stack_bytes) != 0) {
    return fn();
  }
  pthread_t thread;
  const int rc = pthread_create(
      &thread, &attr_guard.attr,
      +[](void* arg) -> void* {
        auto* c = static_cast<ThreadContext*>(arg);
        c->status = c->fn();
        return nullptr;
      },
      &ctx);
  if (rc != 0) {
    return fn();
  }
  pthread_join(thread, nullptr);
  return ctx.status;
#endif
#else
  return fn();
#endif
}

}  // namespace internal

int YnnpackScheduler::NumThreads(void* self) {
  return static_cast<YnnpackScheduler*>(self)->num_background_threads();
}

void YnnpackScheduler::Schedule(void* self, void* context,
                                void (*task)(void* context)) {
  static_cast<YnnpackScheduler*>(self)->Enqueue(task, context);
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
  // Runs `ynn_optimize_subgraph` and `ynn_create_runtime` and records their
  // durations in `compile_timing_`.
  ynn_runtime* raw_runtime = nullptr;
  CompileTiming timing;
  LRT_TENSOR_RETURN_IF_ERROR(internal::RunWithStackSize([&]() -> absl::Status {
    const absl::Time t_opt = absl::Now();
    LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
        ynn_optimize_subgraph(sg, optimize_pool, /*flags=*/0),
        "ynn_optimize_subgraph"));
    const absl::Time t_create = absl::Now();
    LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
        ynn_create_runtime(sg, active_pool, /*flags=*/0, &raw_runtime),
        "ynn_create_runtime"));
    const absl::Time t_done = absl::Now();
    timing.optimize_subgraph_us = absl::ToInt64Microseconds(t_create - t_opt);
    timing.create_runtime_us = absl::ToInt64Microseconds(t_done - t_create);
    return absl::OkStatus();
  }));
  compile_timing_ = timing;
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
