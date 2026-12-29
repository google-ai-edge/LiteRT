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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_YNNPACK_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_YNNPACK_RUNNER_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <thread>  // NOLINT(build/c++11): std::thread for OSS portability.
#include <utility>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/common_nnpack/graph.h"
#include "tensor/backends/ynnpack/conversion.h"
#include "tensor/backends/ynnpack/graph.h"
#include "tensor/buffer.h"
#include "tensor/runners/common_nnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

namespace internal {

// Runs `fn` on a worker thread with a custom stack size (`stack_bytes == 0`
// selects 64 MB on 64-bit targets and 16 MB on 32-bit targets) so recursive
// Slinky AST simplification inside `ynn_create_runtime` cannot overflow
// constrained caller stacks.
absl::Status RunWithStackSize(absl::FunctionRef<absl::Status()> fn,
                              size_t stack_bytes = 0);

}  // namespace internal

// Adapts a spin-before-sleep FIFO worker pool to the `ynn_scheduler` interface
// YNNPACK expects.
//
// YNNPACK doesn't own threads: it asks a scheduler to run tasks and joins the
// work itself from the invoking thread. As a result the scheduler only needs to
// provide `num_threads - 1` background threads.
//
// YNNPACK schedules one task per idle thread whenever it starts a parallel
// loop, and small inferences such as LLM decoding run many short loops. Waking
// a sleeping thread can take longer than such a loop, so idle threads poll for
// new tasks for `spin_duration` (1 ms by default) before they sleep.
class YnnpackScheduler {
 public:
  static constexpr absl::Duration kDefaultSpinDuration = absl::Milliseconds(1);

  explicit YnnpackScheduler(
      int num_background_threads,
      absl::Duration spin_duration = kDefaultSpinDuration);

  // Runs the remaining queued tasks before joining the threads.
  ~YnnpackScheduler();

  YnnpackScheduler(const YnnpackScheduler&) = delete;
  YnnpackScheduler& operator=(const YnnpackScheduler&) = delete;

  int num_background_threads() const {
    return static_cast<int>(workers_.size());
  }

  // Returns the singleton vtable YNNPACK dispatches through. The scheduler
  // instance itself is passed as the opaque context.
  static const ynn_scheduler* Vtable();

 private:
  struct Task {
    void (*fn)(void* context) = nullptr;
    void* context = nullptr;
  };

  void WorkerLoop();
  void Enqueue(void (*fn)(void* context), void* context);

  static int NumThreads(void* self);
  static void Schedule(void* self, void* context, void (*task)(void* context));

  const absl::Duration spin_duration_;
  absl::Mutex mutex_;
  absl::CondVar cv_;
  std::deque<Task> queue_ ABSL_GUARDED_BY(mutex_);
  int sleeping_workers_ ABSL_GUARDED_BY(mutex_) = 0;
  bool stop_ ABSL_GUARDED_BY(mutex_) = false;
  // Mirrors `queue_.size()` and `stop_` so spinning threads can poll without
  // taking `mutex_`.
  std::atomic<size_t> pending_tasks_{0};
  std::atomic<bool> stopping_{false};
  std::vector<std::thread> workers_;
};

// YnnpackRunner is a class that runs a YNNPACK graph.
class YnnpackRunner : public NnpackRunner {
 public:
  struct RuntimeDeleter {
    void operator()(::ynn_runtime* ptr) const {
      if (ptr) {
        ynn_delete_runtime(ptr);
      }
    }
  };
  using RuntimePtr = std::unique_ptr<::ynn_runtime, RuntimeDeleter>;

  struct ThreadpoolDeleter {
    void operator()(::ynn_threadpool* ptr) const {
      if (ptr) {
        ynn_delete_threadpool(ptr);
      }
    }
  };
  using ThreadpoolPtr = std::unique_ptr<::ynn_threadpool, ThreadpoolDeleter>;

  static absl::StatusOr<YnnpackRunner> Create(
      std::vector<TensorHandle> outputs,
      const YnnpackGraphOptions& options = {}) {
    LRT_TENSOR_ASSIGN_OR_RETURN(std::unique_ptr<YnnpackGraph> graph,
                                BuildYnnpackGraph(std::move(outputs), options));
    return YnnpackRunner(std::move(graph));
  }

  explicit YnnpackRunner(std::unique_ptr<YnnpackGraph> graph)
      : NnpackRunner(std::move(graph)) {}

  ~YnnpackRunner() override {
    // Destroy the runtime before releasing any owned threadpool/scheduler or
    // the base class `graph_` (YNNPACK runtimes keep a raw pointer to the
    // subgraph).
    runtime_.reset();
    threadpool_.reset();
    scheduler_.reset();
  }

  YnnpackRunner(YnnpackRunner&& other) noexcept = default;
  YnnpackRunner& operator=(YnnpackRunner&& other) noexcept {
    if (this != &other) {
      runtime_.reset();
      threadpool_.reset();
      scheduler_.reset();
      NnpackRunner::operator=(std::move(other));
      scheduler_ = std::move(other.scheduler_);
      threadpool_ = std::move(other.threadpool_);
      external_threadpool_ = std::exchange(other.external_threadpool_, nullptr);
      runtime_ = std::move(other.runtime_);
      optimize_without_threadpool_ = other.optimize_without_threadpool_;
      optimize_threadpool_ = std::exchange(other.optimize_threadpool_, nullptr);
      compile_timing_ = other.compile_timing_;
    }
    return *this;
  }

  // Sets the private worker thread count and clears any previously bound
  // external or owned threadpool so `CreateRuntime()` rebuilds it cleanly.
  absl::Status SetNumThreads(size_t num_threads) override {
    LRT_TENSOR_RETURN_IF_ERROR(NnpackRunner::SetNumThreads(num_threads));
    external_threadpool_ = nullptr;
    threadpool_.reset();
    scheduler_.reset();
    return absl::OkStatus();
  }

  // Binds an externally owned `ynn_threadpool_t` (must outlive this runner).
  // Passing `nullptr` resets to single-threaded execution (`num_threads_ = 1`).
  // Must be called before `PrepareRuntime()` / `Run()`.
  absl::Status SetThreadpool(ynn_threadpool_t threadpool) {
    if (runtime_prepared_) {
      return absl::FailedPreconditionError(
          "SetThreadpool must be called before the runtime is prepared.");
    }
    external_threadpool_ = threadpool;
    threadpool_.reset();
    scheduler_.reset();
    if (threadpool == nullptr) {
      num_threads_ = 1;
    }
    return absl::OkStatus();
  }

  // Runs `ynn_optimize_subgraph` (which folds constants on the threadpool)
  // without a threadpool, so that runners sharing a threadpool can prepare
  // their runtimes concurrently. Must be called before `PrepareRuntime()`.
  void set_optimize_without_threadpool(bool value) {
    optimize_without_threadpool_ = value;
  }

  // Runs `ynn_optimize_subgraph` (constant folding, e.g. weight packing) on
  // `threadpool` instead of the runtime's threadpool. `threadpool` must be
  // safe to enqueue to concurrently (e.g. a `slinky::thread_pool_impl`) when
  // several runners prepare their runtimes at the same time, and only needs
  // to outlive `PrepareRuntime()`. Takes precedence over
  // `set_optimize_without_threadpool`.
  void set_optimize_threadpool(ynn_threadpool_t threadpool) {
    optimize_threadpool_ = threadpool;
  }

  struct CompileTiming {
    int64_t optimize_subgraph_us = 0;
    int64_t create_runtime_us = 0;
  };

  const CompileTiming& compile_timing() const { return compile_timing_; }

  ynn_runtime_t runtime() const { return runtime_.get(); }
  ynn_threadpool_t threadpool() const {
    return external_threadpool_ != nullptr ? external_threadpool_
                                           : threadpool_.get();
  }

 protected:
  uint32_t FlagExternalInput() const override {
    return YNN_VALUE_FLAG_EXTERNAL_INPUT;
  }
  uint32_t FlagExternalOutput() const override {
    return YNN_VALUE_FLAG_EXTERNAL_OUTPUT;
  }

  absl::Status CreateRuntime() override;
  absl::Status SetExternalValueShape(uint32_t id,
                                     absl::Span<const size_t> dims) override;
  absl::Status ReshapeRuntime() override;
  absl::Status GetExternalValueShape(uint32_t id,
                                     std::vector<size_t>& dims) override;
  absl::Status SetupExternalValues(
      absl::Span<NnpackValue> values,
      const absl::flat_hash_map<uint32_t, std::shared_ptr<Buffer>>&
          external_buffers,
      std::vector<LockedBufferSpan<const std::byte>>& locks) override;
  absl::Status InvokeRuntime() override;

 private:
  std::unique_ptr<YnnpackScheduler> scheduler_;
  ThreadpoolPtr threadpool_ = nullptr;
  ynn_threadpool_t external_threadpool_ = nullptr;
  RuntimePtr runtime_ = nullptr;
  bool optimize_without_threadpool_ = false;
  ynn_threadpool_t optimize_threadpool_ = nullptr;
  CompileTiming compile_timing_;
};

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_YNNPACK_RUNNER_H_
