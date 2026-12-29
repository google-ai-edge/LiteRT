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

#include "weight_loader/streaming/io_executor.h"

#include <atomic>
#include <chrono>              // NOLINT(build/c++11)
#include <condition_variable>  // NOLINT(build/c++11)
#include <mutex>               // NOLINT(build/c++11)
#include <set>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace weight_loader::streaming {
namespace {

// A gate that tasks wait at until the test opens it.
class Gate {
 public:
  void Open() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      open_ = true;
    }
    changed_.notify_all();
  }
  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++waiting_;
    changed_.notify_all();
    changed_.wait(lock, [this] { return open_; });
  }
  // Waits until `count` tasks wait at the gate.
  void WaitForWaiters(int count) {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [&] { return waiting_ >= count; });
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool open_ = false;
  int waiting_ = 0;
};

TEST(IoExecutorTest, RunsEveryTaskOnce) {
  std::atomic<int> runs{0};
  std::atomic<int> cancelled_runs{0};
  std::vector<std::atomic<int>> per_task(1000);
  {
    IoExecutor executor(4);
    EXPECT_EQ(executor.num_threads(), 4);
    for (int i = 0; i < 1000; ++i) {
      executor.Submit([&, i](bool cancelled) {
        ++runs;
        ++per_task[i];
        if (cancelled) ++cancelled_runs;
      });
    }
  }
  // Whether a task ran before or during the shutdown, it ran exactly once.
  EXPECT_EQ(runs, 1000);
  for (int i = 0; i < 1000; ++i) {
    ASSERT_EQ(per_task[i], 1) << i;
  }
}

TEST(IoExecutorTest, TasksRunOnExecutorThreads) {
  std::mutex mutex;
  std::set<std::thread::id> threads;
  Gate gate;
  {
    IoExecutor executor(3);
    // Three tasks that block at once take all three threads.
    for (int i = 0; i < 3; ++i) {
      executor.Submit([&](bool) {
        {
          std::lock_guard<std::mutex> lock(mutex);
          threads.insert(std::this_thread::get_id());
        }
        gate.Wait();
      });
    }
    gate.WaitForWaiters(3);
    gate.Open();
  }
  EXPECT_EQ(threads.size(), 3);
  EXPECT_EQ(threads.count(std::this_thread::get_id()), 0);
}

TEST(IoExecutorTest, OneThreadRunsTasksInOrder) {
  std::vector<int> order;
  {
    IoExecutor executor(1);
    for (int i = 0; i < 200; ++i) {
      executor.Submit([&order, i](bool) { order.push_back(i); });
    }
  }
  ASSERT_EQ(order.size(), 200);
  for (int i = 0; i < 200; ++i) {
    ASSERT_EQ(order[i], i);
  }
}

TEST(IoExecutorTest, AtLeastOneThread) {
  std::atomic<int> runs{0};
  for (const int requested : {0, -3}) {
    IoExecutor executor(requested);
    EXPECT_EQ(executor.num_threads(), 1);
    executor.Submit([&](bool) { ++runs; });
  }
  EXPECT_EQ(runs, 2);
}

TEST(IoExecutorTest, ShutdownRunsQueuedTasksAsCancelled) {
  Gate gate;
  std::atomic<int> started{0};
  std::atomic<int> normal{0};
  std::atomic<int> cancelled{0};
  std::thread opener;
  {
    IoExecutor executor(2);
    // Two tasks occupy both threads.
    for (int i = 0; i < 2; ++i) {
      executor.Submit([&](bool was_cancelled) {
        ++started;
        gate.Wait();
        (was_cancelled ? cancelled : normal)++;
      });
    }
    gate.WaitForWaiters(2);
    // Ten more wait in the queue.
    for (int i = 0; i < 10; ++i) {
      executor.Submit(
          [&](bool was_cancelled) { (was_cancelled ? cancelled : normal)++; });
    }
    // The destructor starts while the two run: they finish normally, and the
    // ten that never started run cancelled.
    opener = std::thread([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      gate.Open();
    });
  }
  opener.join();
  EXPECT_EQ(started, 2);
  EXPECT_EQ(normal, 2);
  EXPECT_EQ(cancelled, 10);
}

TEST(IoExecutorTest, SubmitDuringShutdownRunsCancelledAtOnce) {
  Gate gate;
  std::atomic<int> inner_runs{0};
  std::atomic<bool> inner_cancelled{false};
  std::atomic<bool> inner_ran_inline{false};
  std::thread opener;
  {
    IoExecutor executor(1);
    IoExecutor* const pointer = &executor;
    executor.Submit([&](bool) { gate.Wait(); });
    gate.WaitForWaiters(1);
    // This task is cancelled by the shutdown, and submits another one from
    // its cancellation.
    executor.Submit([&, pointer](bool was_cancelled) {
      if (!was_cancelled) return;
      const std::thread::id self = std::this_thread::get_id();
      pointer->Submit([&, self](bool nested_cancelled) {
        ++inner_runs;
        inner_cancelled = nested_cancelled;
        inner_ran_inline = std::this_thread::get_id() == self;
      });
    });
    opener = std::thread([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      gate.Open();
    });
  }
  opener.join();
  EXPECT_EQ(inner_runs, 1);
  EXPECT_TRUE(inner_cancelled);
  EXPECT_TRUE(inner_ran_inline);
}

TEST(IoExecutorTest, ManySubmittersAndExecutors) {
  for (int round = 0; round < 20; ++round) {
    std::atomic<int> runs{0};
    {
      IoExecutor executor(4);
      std::vector<std::thread> submitters;
      for (int t = 0; t < 4; ++t) {
        submitters.emplace_back([&] {
          for (int i = 0; i < 250; ++i) {
            executor.Submit([&](bool) { ++runs; });
          }
        });
      }
      for (std::thread& thread : submitters) thread.join();
    }
    ASSERT_EQ(runs, 1000);
  }
}

}  // namespace
}  // namespace weight_loader::streaming
