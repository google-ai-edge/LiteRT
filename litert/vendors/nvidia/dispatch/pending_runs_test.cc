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

#include "litert/vendors/nvidia/dispatch/pending_runs.h"

#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>   // NOLINT(build/c++11)
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

// The owner of a run of the tests: what its completion answers, and how often
// it was called.
struct FakeRun {
  int id = 0;
  int status = 0;
  std::atomic<int> completions{0};
};

// The ids of the completed runs, in the order of their completions. One per
// process, cleared by the fixture.
struct Completions {
  std::mutex mutex;
  std::vector<int> ids;
};

Completions& Completed() {
  static auto* completions = new Completions;
  return *completions;
}

int Complete(void* owner) {
  auto* run = static_cast<FakeRun*>(owner);
  run->completions.fetch_add(1, std::memory_order_seq_cst);
  std::lock_guard<std::mutex> lock(Completed().mutex);
  Completed().ids.push_back(run->id);
  return run->status;
}

class PendingRunsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::lock_guard<std::mutex> lock(Completed().mutex);
    Completed().ids.clear();
  }

  // The ids completed since the last TakeCompleted().
  static std::vector<int> TakeCompleted() {
    std::lock_guard<std::mutex> lock(Completed().mutex);
    std::vector<int> ids;
    ids.swap(Completed().ids);
    return ids;
  }

  // Leaves a run of `owner` pending that reads [input, +64) and writes
  // [output, +64).
  void AddRun(FakeRun& owner, uintptr_t input, uintptr_t output) {
    pending_.Add(PendingRuns::Run{
        .owner = &owner,
        .complete = &Complete,
        .ranges = {{input, 64}, {output, 64}},
    });
  }

  PendingRuns pending_;
  FakeRun run1_{.id = 1};
  FakeRun run2_{.id = 2};
  FakeRun run3_{.id = 3};
};

TEST_F(PendingRunsTest, DefaultOffNothingPendingCallsNoCompletion) {
  EXPECT_TRUE(pending_.Empty());
  EXPECT_FALSE(pending_.ScopeOpenOnThisThread());
  EXPECT_EQ(pending_.JoinAll(), 0);
  EXPECT_EQ(pending_.JoinIfOverlapping(0, std::numeric_limits<size_t>::max()),
            0);
  EXPECT_EQ(pending_.JoinOwner(&run1_), 0);

  EXPECT_THAT(TakeCompleted(), IsEmpty());
  const PendingRuns::Stats stats = pending_.stats();
  EXPECT_EQ(stats.scopes, 0u);
  EXPECT_EQ(stats.deferred_runs, 0u);
  EXPECT_EQ(stats.joins, 0u);
  EXPECT_EQ(stats.joins_that_found_runs, 0u);
}

TEST_F(PendingRunsTest, AThreadHasOneScopeAtATime) {
  // No scope to end.
  EXPECT_NE(pending_.EndScope(), 0);
  EXPECT_FALSE(pending_.ScopeOpenOnThisThread());

  ASSERT_EQ(pending_.BeginScope(), 0);
  EXPECT_TRUE(pending_.ScopeOpenOnThisThread());
  // Not a second one, and the first one stays open.
  EXPECT_NE(pending_.BeginScope(), 0);
  EXPECT_TRUE(pending_.ScopeOpenOnThisThread());

  EXPECT_EQ(pending_.EndScope(), 0);
  EXPECT_FALSE(pending_.ScopeOpenOnThisThread());
  EXPECT_NE(pending_.EndScope(), 0);

  // A new one after the end.
  EXPECT_EQ(pending_.BeginScope(), 0);
  EXPECT_EQ(pending_.EndScope(), 0);
  EXPECT_EQ(pending_.stats().scopes, 2u);
}

TEST_F(PendingRunsTest, AScopeIsItsThreadsOwn) {
  ASSERT_EQ(pending_.BeginScope(), 0);

  std::thread other([this] {
    EXPECT_FALSE(pending_.ScopeOpenOnThisThread());
    EXPECT_NE(pending_.EndScope(), 0);
    EXPECT_EQ(pending_.BeginScope(), 0);
    EXPECT_TRUE(pending_.ScopeOpenOnThisThread());
    EXPECT_EQ(pending_.EndScope(), 0);
    EXPECT_FALSE(pending_.ScopeOpenOnThisThread());
  });
  other.join();

  // The other thread's scope came and went; this one's is still open.
  EXPECT_TRUE(pending_.ScopeOpenOnThisThread());
  EXPECT_EQ(pending_.EndScope(), 0);
}

TEST_F(PendingRunsTest, JoinAllCompletesTheRunsOldestFirstOnce) {
  ASSERT_EQ(pending_.BeginScope(), 0);
  AddRun(run2_, 0x1000, 0x2000);
  AddRun(run1_, 0x3000, 0x4000);
  AddRun(run3_, 0x5000, 0x6000);
  EXPECT_FALSE(pending_.Empty());
  EXPECT_THAT(TakeCompleted(), IsEmpty());

  EXPECT_EQ(pending_.JoinAll(), 0);

  EXPECT_THAT(TakeCompleted(), ElementsAre(2, 1, 3));
  EXPECT_TRUE(pending_.Empty());
  // Nothing is pending any more: a second join and the end of the scope
  // complete nothing.
  EXPECT_EQ(pending_.JoinAll(), 0);
  EXPECT_EQ(pending_.EndScope(), 0);
  EXPECT_THAT(TakeCompleted(), IsEmpty());
  EXPECT_EQ(run1_.completions.load(std::memory_order_seq_cst), 1);
  EXPECT_EQ(run2_.completions.load(std::memory_order_seq_cst), 1);
  EXPECT_EQ(run3_.completions.load(std::memory_order_seq_cst), 1);
}

TEST_F(PendingRunsTest, EndScopeCompletesTheRuns) {
  ASSERT_EQ(pending_.BeginScope(), 0);
  AddRun(run1_, 0x1000, 0x2000);
  AddRun(run2_, 0x3000, 0x4000);

  EXPECT_EQ(pending_.EndScope(), 0);

  EXPECT_THAT(TakeCompleted(), ElementsAre(1, 2));
  EXPECT_TRUE(pending_.Empty());
  EXPECT_FALSE(pending_.ScopeOpenOnThisThread());
}

TEST_F(PendingRunsTest, JoinIfOverlappingJoinsForInputsAndOutputs) {
  struct Case {
    const char* name;
    uintptr_t begin;
    size_t bytes;
    bool joins;
  };
  // The pending run reads [0x1000, 0x1040) and writes [0x2000, 0x2040).
  const Case cases[] = {
      {"first byte of the input", 0x1000, 1, true},
      {"last byte of the input", 0x103f, 1, true},
      {"a view inside the input", 0x1010, 16, true},
      {"an allocation around the input", 0x0f00, 0x400, true},
      {"first byte of the output", 0x2000, 1, true},
      {"last byte of the output", 0x203f, 1, true},
      {"ends right before the input", 0x0ff0, 0x10, false},
      {"starts right after the input", 0x1040, 0x100, false},
      {"between the two", 0x1800, 0x100, false},
      {"starts right after the output", 0x2040, 0x40, false},
      {"no bytes inside the input", 0x1010, 0, false},
      {"the end of the address space", std::numeric_limits<uintptr_t>::max(),
       std::numeric_limits<size_t>::max(), false},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    PendingRuns pending;
    FakeRun run{.id = 7};
    pending.Add(PendingRuns::Run{.owner = &run,
                                 .complete = &Complete,
                                 .ranges = {{0x1000, 0x40}, {0x2000, 0x40}}});

    EXPECT_EQ(pending.JoinIfOverlapping(c.begin, c.bytes), 0);

    if (c.joins) {
      EXPECT_THAT(TakeCompleted(), ElementsAre(7));
      EXPECT_TRUE(pending.Empty());
    } else {
      EXPECT_THAT(TakeCompleted(), IsEmpty());
      EXPECT_FALSE(pending.Empty());
      EXPECT_EQ(pending.JoinAll(), 0);
      EXPECT_THAT(TakeCompleted(), ElementsAre(7));
    }
  }
}

TEST_F(PendingRunsTest, AJoinForOneRunCompletesAllOfThem) {
  AddRun(run1_, 0x1000, 0x2000);
  AddRun(run2_, 0x3000, 0x4000);

  // The second run's output: the first run is completed too, and first.
  EXPECT_EQ(pending_.JoinIfOverlapping(0x4010, 4), 0);

  EXPECT_THAT(TakeCompleted(), ElementsAre(1, 2));
  EXPECT_TRUE(pending_.Empty());
}

TEST_F(PendingRunsTest, JoinOwnerJoinsForAnOwnerWithAPendingRun) {
  AddRun(run1_, 0x1000, 0x2000);
  AddRun(run2_, 0x3000, 0x4000);

  EXPECT_EQ(pending_.JoinOwner(&run3_), 0);
  EXPECT_THAT(TakeCompleted(), IsEmpty());
  EXPECT_FALSE(pending_.Empty());

  EXPECT_EQ(pending_.JoinOwner(&run2_), 0);
  EXPECT_THAT(TakeCompleted(), ElementsAre(1, 2));
  EXPECT_TRUE(pending_.Empty());
  // Its run is done: nothing to join for it now.
  EXPECT_EQ(pending_.JoinOwner(&run2_), 0);
  EXPECT_THAT(TakeCompleted(), IsEmpty());
}

TEST_F(PendingRunsTest, FailingCompletionIsReturnedAndTheRunsAreForgotten) {
  run1_.status = 0;
  run2_.status = 7;
  run3_.status = 9;
  AddRun(run1_, 0x1000, 0x2000);
  AddRun(run2_, 0x3000, 0x4000);
  AddRun(run3_, 0x5000, 0x6000);

  // The first failure; the runs after it are completed all the same.
  EXPECT_EQ(pending_.JoinAll(), 7);

  EXPECT_THAT(TakeCompleted(), ElementsAre(1, 2, 3));
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(pending_.JoinAll(), 0);
  EXPECT_EQ(pending_.JoinIfOverlapping(0x3000, 64), 0);
  EXPECT_EQ(pending_.JoinOwner(&run2_), 0);
  EXPECT_THAT(TakeCompleted(), IsEmpty());
}

TEST_F(PendingRunsTest, EndScopeReturnsAFailingCompletionAndClosesTheScope) {
  run1_.status = 5;
  ASSERT_EQ(pending_.BeginScope(), 0);
  AddRun(run1_, 0x1000, 0x2000);

  EXPECT_EQ(pending_.EndScope(), 5);

  EXPECT_FALSE(pending_.ScopeOpenOnThisThread());
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(pending_.BeginScope(), 0);
  EXPECT_EQ(pending_.EndScope(), 0);
}

TEST_F(PendingRunsTest, CountsScopesRunsAndJoins) {
  ASSERT_EQ(pending_.BeginScope(), 0);
  AddRun(run1_, 0x1000, 0x2000);
  AddRun(run2_, 0x3000, 0x4000);
  // A join that finds no run of its range, one that does, and the end of the
  // scope, which has nothing left to complete.
  ASSERT_EQ(pending_.JoinIfOverlapping(0x9000, 64), 0);
  ASSERT_EQ(pending_.JoinOwner(&run1_), 0);
  ASSERT_EQ(pending_.EndScope(), 0);
  // Joins without anything pending do not count.
  ASSERT_EQ(pending_.JoinAll(), 0);
  ASSERT_EQ(pending_.JoinOwner(&run1_), 0);
  // A scope whose end completes its run.
  ASSERT_EQ(pending_.BeginScope(), 0);
  AddRun(run3_, 0x5000, 0x6000);
  ASSERT_EQ(pending_.EndScope(), 0);

  const PendingRuns::Stats stats = pending_.stats();
  EXPECT_EQ(stats.scopes, 2u);
  EXPECT_EQ(stats.deferred_runs, 3u);
  EXPECT_EQ(stats.joins, 4u);
  EXPECT_EQ(stats.joins_that_found_runs, 2u);
}

// A run whose completion waits until the test lets it go.
struct GatedRun {
  std::atomic<bool> started{false};
  std::atomic<bool> released{false};
};

int CompleteWhenReleased(void* owner) {
  auto* run = static_cast<GatedRun*>(owner);
  run->started.store(true, std::memory_order_seq_cst);
  while (!run->released.load(std::memory_order_seq_cst)) {
    std::this_thread::yield();
  }
  return 0;
}

TEST_F(PendingRunsTest, AJoinWaitsForTheCompletionAnotherThreadIsIn) {
  GatedRun gated;
  pending_.Add(PendingRuns::Run{.owner = &gated,
                                .complete = &CompleteWhenReleased,
                                .ranges = {{0x1000, 64}, {0x2000, 64}}});
  std::thread first([this] { EXPECT_EQ(pending_.JoinAll(), 0); });
  while (!gated.started.load(std::memory_order_seq_cst)) {
    std::this_thread::yield();
  }
  // The run is being completed: not done, so not nothing.
  EXPECT_FALSE(pending_.Empty());

  std::atomic<int> returned{0};
  std::thread all([this, &returned] {
    EXPECT_EQ(pending_.JoinAll(), 0);
    returned.fetch_add(1, std::memory_order_seq_cst);
  });
  std::thread overlapping([this, &returned] {
    EXPECT_EQ(pending_.JoinIfOverlapping(0x2000, 64), 0);
    returned.fetch_add(1, std::memory_order_seq_cst);
  });
  std::thread owner([this, &gated, &returned] {
    EXPECT_EQ(pending_.JoinOwner(&gated), 0);
    returned.fetch_add(1, std::memory_order_seq_cst);
  });
  // None of them runs ahead of the completion.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(returned.load(std::memory_order_seq_cst), 0);

  gated.released.store(true, std::memory_order_seq_cst);
  first.join();
  all.join();
  overlapping.join();
  owner.join();
  EXPECT_EQ(returned.load(std::memory_order_seq_cst), 3);
  EXPECT_TRUE(pending_.Empty());
}

TEST_F(PendingRunsTest, ThreadsDeferAndJoinConcurrently) {
  constexpr int kThreads = 4;
  constexpr int kRounds = 2000;
  std::vector<FakeRun> runs(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    runs[t].id = 100 + t;
    threads.emplace_back([this, t, &runs] {
      // Every thread has a run and addresses of its own.
      const uintptr_t base = 0x100000 * static_cast<uintptr_t>(t + 1);
      for (int i = 0; i < kRounds; ++i) {
        EXPECT_EQ(pending_.BeginScope(), 0);
        EXPECT_TRUE(pending_.ScopeOpenOnThisThread());
        AddRun(runs[t], base, base + 0x1000);
        if (i % 3 == 0) {
          EXPECT_EQ(pending_.JoinIfOverlapping(base + 0x1000, 64), 0);
        } else if (i % 3 == 1) {
          EXPECT_EQ(pending_.JoinOwner(&runs[t]), 0);
        }
        EXPECT_EQ(pending_.EndScope(), 0);
        // Its run was completed by its joins or by another thread's.
        EXPECT_EQ(runs[t].completions.load(std::memory_order_seq_cst), i + 1);
        static_cast<void>(pending_.Empty());
        static_cast<void>(pending_.stats());
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  EXPECT_TRUE(pending_.Empty());
  EXPECT_FALSE(pending_.ScopeOpenOnThisThread());
  const PendingRuns::Stats stats = pending_.stats();
  EXPECT_EQ(stats.scopes, uint64_t{kThreads} * kRounds);
  EXPECT_EQ(stats.deferred_runs, uint64_t{kThreads} * kRounds);
  // Every run was completed exactly once.
  EXPECT_EQ(TakeCompleted().size(), size_t{kThreads} * kRounds);
  EXPECT_GE(stats.joins, uint64_t{kThreads} * kRounds);
  EXPECT_LE(stats.joins_that_found_runs, uint64_t{kThreads} * kRounds);
}

}  // namespace
}  // namespace litert::nvidia
