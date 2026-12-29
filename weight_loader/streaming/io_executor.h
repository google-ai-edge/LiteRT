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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_IO_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_IO_EXECUTOR_H_

#include <condition_variable>  // NOLINT(build/c++11)
#include <deque>
#include <functional>
#include <mutex>   // NOLINT(build/c++11)
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

namespace weight_loader::streaming {

// A fixed pool of threads that run storage reads in the order they were
// submitted. The record sources of one model share one executor, so the
// number of reads in flight is bounded by the model, not by its banks.
//
// Every submitted task runs exactly once. Thread-safe.
class IoExecutor {
 public:
  // Starts `num_threads` threads (at least one).
  explicit IoExecutor(int num_threads) {
    const int count = num_threads < 1 ? 1 : num_threads;
    threads_.reserve(count);
    for (int i = 0; i < count; ++i) {
      threads_.emplace_back([this] { Run(); });
    }
  }

  // Stops: tasks that are running finish, tasks that are still queued run with
  // `cancelled == true`, and the threads are joined. Must not be called from
  // one of the executor's tasks.
  ~IoExecutor() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_all();
    for (std::thread& thread : threads_) {
      thread.join();
    }
  }

  IoExecutor(const IoExecutor&) = delete;
  IoExecutor& operator=(const IoExecutor&) = delete;

  // Queues `task` to run on one of the threads. `cancelled` tells the task
  // that the executor is shutting down and that it should only complete its
  // bookkeeping (report a cancellation), not do its work. A task submitted
  // while the executor shuts down (by a task that it is cancelling) runs at
  // once on the calling thread, cancelled.
  void Submit(std::function<void(bool cancelled)> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!stopping_) {
        queue_.push_back(std::move(task));
        wake_.notify_one();
        return;
      }
    }
    task(/*cancelled=*/true);
  }

  int num_threads() const { return static_cast<int>(threads_.size()); }

 private:
  void Run() {
    for (;;) {
      std::function<void(bool)> task;
      bool cancelled = false;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) {
          return;  // Stopping, and nothing is left to cancel.
        }
        task = std::move(queue_.front());
        queue_.pop_front();
        cancelled = stopping_;
      }
      task(cancelled);
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<std::function<void(bool)>> queue_;  // Guarded by mutex_.
  bool stopping_ = false;                        // Guarded by mutex_.
  std::vector<std::thread> threads_;
};

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_IO_EXECUTOR_H_
