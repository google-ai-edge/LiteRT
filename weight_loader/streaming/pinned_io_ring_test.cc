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

#include "weight_loader/streaming/pinned_io_ring.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gtest/gtest.h>

namespace weight_loader::streaming {
namespace {

TEST(PinnedIoRingTest, RecordTakesWholeGranules) {
  std::unique_ptr<uint8_t[]> memory(new uint8_t[64 << 20]);
  PinnedIoRing ring(memory.get());
  EXPECT_EQ(ring.capacity_bytes(), 64 << 20);
  auto first = ring.TryAcquire((2 << 20) + 1);
  auto second = ring.TryAcquire(2 << 20);
  EXPECT_EQ(first.data, memory.get());
  EXPECT_EQ(first.bytes, 4 << 20);
  EXPECT_EQ(second.data, memory.get() + (4 << 20));
  EXPECT_EQ(second.bytes, 2 << 20);
  EXPECT_EQ(ring.bytes_in_flight(), 6 << 20);
}

TEST(PinnedIoRingTest, SpanIsNotReusedBeforeItsUploadCompletes) {
  uint8_t memory[16];
  PinnedIoRing ring(memory, sizeof(memory), 8);
  auto first = ring.TryAcquire(5);
  auto second = ring.TryAcquire(8);
  EXPECT_TRUE(ring.TryAcquire(1).empty());
  ring.BeginUpload(first);
  ring.BeginUpload(second);
  EXPECT_TRUE(ring.TryAcquire(1).empty());
  ring.Release(second);  // The later upload completes first.
  auto next = ring.TryAcquire(8);
  EXPECT_EQ(next.data, memory + 8);
  ring.Release(second);  // A stale ticket cannot release the new read.
  EXPECT_TRUE(ring.TryAcquire(1).empty());
  ring.Release(first);
  EXPECT_EQ(ring.TryAcquire(1).data, memory);
  EXPECT_EQ(ring.counters().uploads, 2);
  EXPECT_EQ(ring.counters().releases, 2);
}

TEST(PinnedIoRingTest, AnotherRingCannotReleaseASpan) {
  uint8_t first[16];
  uint8_t second[8];
  PinnedIoRing a(first, sizeof(first), 4);
  PinnedIoRing b(second, sizeof(second), 4);
  auto span = a.TryAcquire(16);
  ASSERT_FALSE(b.TryAcquire(8).empty());
  b.Release(span);
  EXPECT_EQ(b.bytes_in_flight(), 8);
}

TEST(PinnedIoRingTest, AtMostRingBytesInFlight) {
  uint8_t memory[65];
  PinnedIoRing ring(memory, sizeof(memory), 2);
  EXPECT_EQ(ring.capacity_bytes(), 64);
  EXPECT_TRUE(ring.TryAcquire(0).empty());
  EXPECT_TRUE(ring.TryAcquire(std::numeric_limits<size_t>::max()).empty());
  std::vector<PinnedIoRing::Span> spans;
  for (int i = 0; i < 16; ++i) {
    spans.push_back(ring.TryAcquire(3));
    ASSERT_FALSE(spans.back().empty()) << i;
    ring.BeginUpload(spans.back());
  }
  EXPECT_TRUE(ring.TryAcquire(1).empty());
  EXPECT_EQ(ring.bytes_in_flight(), ring.capacity_bytes());
  for (const auto& span : spans) {
    ring.Release(span);
  }
  EXPECT_EQ(ring.bytes_in_flight(), 0);
  EXPECT_EQ(ring.peak_bytes_in_flight(), 64);
  EXPECT_EQ(ring.counters().acquisitions, 16);
  EXPECT_EQ(ring.counters().failed_acquisitions, 3);
}

TEST(PinnedIoRingTest, WrapNeverSplitsASpan) {
  uint8_t memory[8];
  PinnedIoRing ring(memory, sizeof(memory), 2);
  auto head = ring.TryAcquire(2);
  auto middle = ring.TryAcquire(4);
  ring.Release(head);
  EXPECT_TRUE(ring.TryAcquire(4).empty());  // Two free, not consecutive.
  ring.Release(middle);
  EXPECT_EQ(ring.TryAcquire(8).data, memory);
}

TEST(PinnedIoRingTest, FuzzNeverOverlapsLiveSpans) {
  uint8_t memory[64];
  PinnedIoRing ring(memory, sizeof(memory), 2);
  std::mt19937 rng(73);
  std::vector<PinnedIoRing::Span> live;
  for (int step = 0; step < 10000; ++step) {
    if (!live.empty() && rng() % 3 == 0) {
      const size_t index = rng() % live.size();
      ring.Release(live[index]);
      live.erase(live.begin() + index);
      continue;
    }
    const size_t bytes = 1 + rng() % 12;
    auto span = ring.TryAcquire(bytes);
    if (span.empty()) {
      continue;
    }
    SCOPED_TRACE(step);
    ASSERT_EQ(span.bytes, (bytes + 1) / 2 * 2);
    ASSERT_GE(span.data, memory);
    ASSERT_LE(span.data, memory + sizeof(memory) - span.bytes);
    for (const auto& other : live) {
      ASSERT_TRUE(span.data + span.bytes <= other.data ||
                  other.data + other.bytes <= span.data);
    }
    live.push_back(span);
    if (rng() % 2 == 0) {
      ring.BeginUpload(span);
    }
  }
}

TEST(PinnedIoRingTest, ReadersAndUploadersShareTheRing) {
  uint8_t memory[32];
  PinnedIoRing ring(memory, sizeof(memory), 8);
  std::vector<std::thread> threads;
  for (uint8_t id = 1; id <= 4; ++id) {
    threads.emplace_back([&, id] {
      for (int i = 0; i < 1000; ++i) {
        auto span = ring.TryAcquire(8);
        // Each other thread holds at most one granule.
        ASSERT_FALSE(span.empty()) << i;
        span.data[0] = id;
        ring.BeginUpload(span);
        EXPECT_EQ(span.data[0], id) << i;
        ring.Release(span);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(ring.bytes_in_flight(), 0);
  EXPECT_EQ(ring.counters().uploads, 4000);
  EXPECT_EQ(ring.counters().releases, 4000);
}

}  // namespace
}  // namespace weight_loader::streaming
