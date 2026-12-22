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

#include "litert/vendors/nvidia/dispatch/pending_copies.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>  // NOLINT(build/c++11)
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

// A device for the Ops of PendingCopies, which are plain functions: the calls
// they got, in order, and what they answer. One per process, reset by the
// fixture.
struct FakeDevice {
  std::mutex mutex;
  // E.g. "get", "set 1", "busy", "sync 1" (the device that was current),
  // "submit 1".
  std::vector<std::string> calls;
  int current_device = 0;
  bool busy = false;
  int get_status = 0;
  int set_status = 0;
  int sync_status = 0;
  std::atomic<int> syncs{0};
};

FakeDevice& Device() {
  static auto* device = new FakeDevice;
  return *device;
}

PendingCopies::Ops FakeOps() {
  PendingCopies::Ops ops;
  ops.get_device = [](int* device) -> int {
    FakeDevice& fake = Device();
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.calls.push_back("get");
    if (fake.get_status == 0) {
      *device = fake.current_device;
    }
    return fake.get_status;
  };
  ops.set_device = [](int device) -> int {
    FakeDevice& fake = Device();
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.calls.push_back("set " + std::to_string(device));
    if (fake.set_status == 0) {
      fake.current_device = device;
    }
    return fake.set_status;
  };
  ops.synchronize_null_stream = []() -> int {
    FakeDevice& fake = Device();
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.calls.push_back("sync " + std::to_string(fake.current_device));
    ++fake.syncs;
    return fake.sync_status;
  };
  ops.null_stream_busy = []() -> bool {
    FakeDevice& fake = Device();
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.calls.push_back("busy");
    return fake.busy;
  };
  ops.submit_null_stream = []() {
    FakeDevice& fake = Device();
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.calls.push_back("submit " + std::to_string(fake.current_device));
  };
  return ops;
}

// The source range and the destination range of one copy of `bytes` bytes.
std::vector<PendingCopies::Range> OneCopy(uintptr_t src, uintptr_t dst,
                                          size_t bytes) {
  return {{src, bytes}, {dst, bytes}};
}

class PendingCopiesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    FakeDevice& fake = Device();
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.calls.clear();
    fake.current_device = 0;
    fake.busy = false;
    fake.get_status = 0;
    fake.set_status = 0;
    fake.sync_status = 0;
    fake.syncs = 0;
  }

  // The calls the device got since the last TakeCalls().
  static std::vector<std::string> TakeCalls() {
    FakeDevice& fake = Device();
    std::lock_guard<std::mutex> lock(fake.mutex);
    std::vector<std::string> calls;
    calls.swap(fake.calls);
    return calls;
  }

  static int NoteCopy(PendingCopies& pending, int device, uintptr_t src,
                      uintptr_t dst, size_t bytes) {
    const std::vector<PendingCopies::Range> ranges = OneCopy(src, dst, bytes);
    return pending.NoteQueued(device, ranges.data(), ranges.size(), bytes);
  }

  PendingCopies pending_{FakeOps()};
};

TEST_F(PendingCopiesTest, DefaultOffNothingPendingMakesNoDeviceCall) {
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(pending_.Join(), 0);
  EXPECT_EQ(pending_.JoinIfOverlapping(0, std::numeric_limits<size_t>::max()),
            0);
  EXPECT_EQ(pending_.NoteQueued(0, nullptr, 0, 0), 0);
  pending_.NoteBlockingFallback();

  EXPECT_TRUE(pending_.Empty());
  EXPECT_THAT(TakeCalls(), IsEmpty());
  const PendingCopies::Stats stats = pending_.stats();
  EXPECT_EQ(stats.queued_calls, 0u);
  EXPECT_EQ(stats.queued_copies, 0u);
  EXPECT_EQ(stats.queued_bytes, 0u);
  EXPECT_EQ(stats.joins, 0u);
  EXPECT_EQ(stats.joins_that_waited, 0u);
  EXPECT_EQ(stats.blocking_fallbacks, 1u);
}

TEST_F(PendingCopiesTest, NoteQueuedSubmitsAndJoinWaitsOnce) {
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  EXPECT_FALSE(pending_.Empty());
  EXPECT_THAT(TakeCalls(), ElementsAre("submit 0"));

  EXPECT_EQ(pending_.Join(), 0);
  EXPECT_TRUE(pending_.Empty());
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "busy", "sync 0"));

  // Nothing is pending any more: a second join makes no call.
  EXPECT_EQ(pending_.Join(), 0);
  EXPECT_THAT(TakeCalls(), IsEmpty());
  EXPECT_EQ(pending_.stats().joins, 1u);
}

TEST_F(PendingCopiesTest,
       JoinMakesTheCopiesDeviceCurrentAndRestoresTheCallers) {
  Device().current_device = 1;
  ASSERT_EQ(NoteCopy(pending_, /*device=*/1, 0x1000, 0x2000, 64), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("submit 1"));

  Device().current_device = 3;
  EXPECT_EQ(pending_.Join(), 0);
  EXPECT_THAT(TakeCalls(),
              ElementsAre("get", "set 1", "busy", "sync 1", "set 3"));
  EXPECT_EQ(Device().current_device, 3);
  EXPECT_TRUE(pending_.Empty());
}

TEST_F(PendingCopiesTest, JoinIfOverlappingJoinsForSourcesAndDestinations) {
  struct Case {
    const char* name;
    uintptr_t begin;
    size_t bytes;
    bool joins;
  };
  // The pending copy reads [0x1000, 0x1040) and writes [0x2000, 0x2040).
  const Case cases[] = {
      {"first byte of the source", 0x1000, 1, true},
      {"last byte of the source", 0x103f, 1, true},
      {"a view inside the source", 0x1010, 16, true},
      {"an allocation around the source", 0x0f00, 0x400, true},
      {"ends on the first byte of the source", 0x0ff0, 0x11, true},
      {"first byte of the destination", 0x2000, 1, true},
      {"last byte of the destination", 0x203f, 1, true},
      {"a view inside the destination", 0x2020, 8, true},
      {"ends right before the source", 0x0ff0, 0x10, false},
      {"starts right after the source", 0x1040, 0x100, false},
      {"between the two", 0x1800, 0x100, false},
      {"starts right after the destination", 0x2040, 0x40, false},
      {"no bytes inside the source", 0x1010, 0, false},
      {"the end of the address space", std::numeric_limits<uintptr_t>::max(),
       std::numeric_limits<size_t>::max(), false},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    PendingCopies pending(FakeOps());
    ASSERT_EQ(NoteCopy(pending, /*device=*/0, 0x1000, 0x2000, 0x40), 0);
    TakeCalls();

    EXPECT_EQ(pending.JoinIfOverlapping(c.begin, c.bytes), 0);
    if (c.joins) {
      EXPECT_THAT(TakeCalls(), ElementsAre("get", "busy", "sync 0"));
      EXPECT_TRUE(pending.Empty());
    } else {
      EXPECT_THAT(TakeCalls(), IsEmpty());
      EXPECT_FALSE(pending.Empty());
    }
  }
}

TEST_F(PendingCopiesTest, JoinIfOverlappingSeesEveryQueuedCall) {
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x3000, 0x4000, 64), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("submit 0", "submit 0"));

  EXPECT_EQ(pending_.JoinIfOverlapping(0x5000, 64), 0);
  EXPECT_THAT(TakeCalls(), IsEmpty());
  EXPECT_EQ(pending_.JoinIfOverlapping(0x4020, 1), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "busy", "sync 0"));
  // One wait is for all of them.
  EXPECT_EQ(pending_.JoinIfOverlapping(0x1000, 64), 0);
  EXPECT_THAT(TakeCalls(), IsEmpty());
}

TEST_F(PendingCopiesTest, CopiesOfAnotherDeviceJoinThePendingOnesFirst) {
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  TakeCalls();

  // The caller launched on device 1, which is current.
  Device().current_device = 1;
  ASSERT_EQ(NoteCopy(pending_, /*device=*/1, 0x3000, 0x4000, 64), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "set 0", "busy", "sync 0",
                                       "set 1", "submit 1"));
  EXPECT_FALSE(pending_.Empty());

  // Only the copy on device 1 is pending now.
  EXPECT_EQ(pending_.JoinIfOverlapping(0x1000, 64), 0);
  EXPECT_THAT(TakeCalls(), IsEmpty());
  EXPECT_EQ(pending_.Join(), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "busy", "sync 1"));
}

TEST_F(PendingCopiesTest, RangesBeyondTheLimitAreWaitedForAtOnce) {
  // Fills the list exactly.
  std::vector<PendingCopies::Range> ranges;
  for (size_t i = 0; i < kMaxPendingCopyRanges; ++i) {
    ranges.push_back({0x10000 + i * 0x100, 0x10});
  }
  ASSERT_EQ(pending_.NoteQueued(0, ranges.data(), ranges.size(), 0x10), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("submit 0"));
  EXPECT_FALSE(pending_.Empty());

  // One more copy does not fit: it is waited for with the others, on the same
  // stream, and nothing is submitted for later.
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "busy", "sync 0"));
  EXPECT_TRUE(pending_.Empty());

  // A call that is too large by itself as well.
  ranges.push_back({0x1000, 0x10});
  ranges.push_back({0x2000, 0x10});
  ASSERT_EQ(pending_.NoteQueued(0, ranges.data(), ranges.size(), 0x10), 0);
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "busy", "sync 0"));
  EXPECT_TRUE(pending_.Empty());

  const PendingCopies::Stats stats = pending_.stats();
  EXPECT_EQ(stats.queued_calls, 3u);
  EXPECT_EQ(stats.joins, 2u);
}

TEST_F(PendingCopiesTest, FailingSynchronizeIsReturnedAndNothingStaysPending) {
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  Device().sync_status = 7;

  EXPECT_EQ(pending_.Join(), 7);
  EXPECT_TRUE(pending_.Empty());
  TakeCalls();
  EXPECT_EQ(pending_.Join(), 0);
  EXPECT_EQ(pending_.JoinIfOverlapping(0x1000, 64), 0);
  EXPECT_THAT(TakeCalls(), IsEmpty());
}

TEST_F(PendingCopiesTest, FailingDeviceCallsAreReturnedAndNothingStaysPending) {
  // The current device cannot be read: no wait is attempted.
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  TakeCalls();
  Device().get_status = 3;
  EXPECT_EQ(pending_.JoinIfOverlapping(0x1000, 1), 3);
  EXPECT_THAT(TakeCalls(), ElementsAre("get"));
  EXPECT_TRUE(pending_.Empty());
  Device().get_status = 0;

  // The copies' device cannot be made current: no wait, nothing to restore.
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  TakeCalls();
  Device().current_device = 2;
  Device().set_status = 5;
  EXPECT_EQ(pending_.Join(), 5);
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "set 0"));
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(Device().current_device, 2);
  Device().set_status = 0;

  // A failing wait still restores the caller's device.
  Device().current_device = 0;
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  TakeCalls();
  Device().current_device = 2;
  Device().sync_status = 9;
  EXPECT_EQ(pending_.Join(), 9);
  EXPECT_THAT(TakeCalls(),
              ElementsAre("get", "set 0", "busy", "sync 0", "set 2"));
  EXPECT_TRUE(pending_.Empty());
}

TEST_F(PendingCopiesTest, FailingJoinOfAnotherDeviceWaitsForTheNewCopiesToo) {
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x1000, 0x2000, 64), 0);
  TakeCalls();
  Device().current_device = 1;
  Device().sync_status = 4;

  EXPECT_EQ(NoteCopy(pending_, /*device=*/1, 0x3000, 0x4000, 64), 4);
  EXPECT_THAT(TakeCalls(), ElementsAre("get", "set 0", "busy", "sync 0",
                                       "set 1", "get", "busy", "sync 1"));
  EXPECT_TRUE(pending_.Empty());
}

TEST_F(PendingCopiesTest, CountsCallsCopiesBytesJoinsAndFallbacks) {
  // Two copies in one call, one in another.
  const std::vector<PendingCopies::Range> two = {
      {0x1000, 32}, {0x2000, 32}, {0x3000, 96}, {0x4000, 96}};
  ASSERT_EQ(pending_.NoteQueued(0, two.data(), two.size(), 128), 0);
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x5000, 0x6000, 8), 0);
  pending_.NoteBlockingFallback();
  pending_.NoteBlockingFallback();

  // The first join finds the stream busy, the second one idle.
  Device().busy = true;
  ASSERT_EQ(pending_.Join(), 0);
  Device().busy = false;
  ASSERT_EQ(NoteCopy(pending_, /*device=*/0, 0x5000, 0x6000, 8), 0);
  ASSERT_EQ(pending_.JoinIfOverlapping(0x6000, 8), 0);

  const PendingCopies::Stats stats = pending_.stats();
  EXPECT_EQ(stats.queued_calls, 3u);
  EXPECT_EQ(stats.queued_copies, 4u);
  EXPECT_EQ(stats.queued_bytes, 144u);
  EXPECT_EQ(stats.joins, 2u);
  EXPECT_EQ(stats.joins_that_waited, 1u);
  EXPECT_EQ(stats.blocking_fallbacks, 2u);
}

TEST_F(PendingCopiesTest, ThreadsQueueAndJoinConcurrently) {
  constexpr int kThreads = 4;
  constexpr int kRounds = 2000;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([this, t] {
      // Every thread has addresses of its own.
      const uintptr_t base = 0x100000 * static_cast<uintptr_t>(t + 1);
      for (int i = 0; i < kRounds; ++i) {
        EXPECT_EQ(NoteCopy(pending_, /*device=*/0, base, base + 0x1000, 64), 0);
        if (i % 3 == 0) {
          EXPECT_EQ(pending_.JoinIfOverlapping(base + 0x1000, 64), 0);
        } else if (i % 3 == 1) {
          EXPECT_EQ(pending_.Join(), 0);
        }
        static_cast<void>(pending_.Empty());
        static_cast<void>(pending_.stats());
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(pending_.Join(), 0);

  EXPECT_TRUE(pending_.Empty());
  const PendingCopies::Stats stats = pending_.stats();
  EXPECT_EQ(stats.queued_calls, uint64_t{kThreads} * kRounds);
  EXPECT_EQ(stats.queued_copies, uint64_t{kThreads} * kRounds);
  EXPECT_EQ(stats.queued_bytes, uint64_t{64} * kThreads * kRounds);
  // Every wait is one synchronization, and nothing is waited for twice.
  EXPECT_EQ(stats.joins, static_cast<uint64_t>(Device().syncs.load()));
  EXPECT_GE(stats.joins, 1u);
  EXPECT_LE(stats.joins, uint64_t{kThreads} * kRounds + 1);
}

}  // namespace
}  // namespace litert::nvidia
