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

#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_cache {
namespace {

using ::testing::ElementsAre;

class Pool {
 public:
  Pool(int layers, int experts, int slots)
      : storage_((StorageBytes(layers, experts, slots, 1) + sizeof(Control) - 1) /
                 sizeof(Control)),
        v(MakeView(storage_.data(), layers, experts, slots, 1, 4096, decay_,
                   nullptr)),
        plan(2 * experts) {
    InitDecay(decay_);
    Init(v);
  }

  bool Step(std::initializer_list<int> ids, int layer = 0) {
    if (!Plan(v, layer, ids.begin(), 1, ids.size(), plan.data())) return false;
    Complete();
    return true;
  }

  void Complete() {
    for (int i = 0; i < v.control->fill_count; ++i) {
      const Fill& f = v.fills[i];
      v.ready[f.slot] = Published(f.ready_word);
    }
  }

 private:
  std::vector<Control> storage_;
  float decay_[kDecaySize];

 public:
  const View v;
  std::vector<int32_t> plan;
};

uint32_t Bits(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

TEST(ClassLruTest, CrfUsesFmaAndTheDecayTable) {
  Pool pool(1, 2, 1);
  View v = pool.v;
  v.crf[0] = 3.25f;
  v.clock[0] = 4;
  Use(v, 0, 0);
  EXPECT_EQ(Bits(v.crf[0]), 0x4085c581u);  // Separate operations give ...580.
  EXPECT_EQ(v.last_use[0], 4);
  v.clock[0] += kDecaySize;
  Use(v, 0, 0);
  EXPECT_EQ(Bits(v.crf[0]), 0x3f800000u);
}

TEST(ClassLruTest, HalfLifeIs128Tokens) {
  Pool pool(1, 1, 1);
  View v = pool.v;
  Use(v, 0, 0);
  v.clock[0] = 128;
  Use(v, 0, 0);
  EXPECT_EQ(v.crf[0], 1.5f);
  v.clock[0] += 256;
  Use(v, 0, 0);
  EXPECT_EQ(v.crf[0], 1.375f);
}

TEST(ClassLruTest, ClassIsExactFloorLog2) {
  EXPECT_EQ(Class(1), 0);
  for (int c = 1; c <= 8; ++c) {
    SCOPED_TRACE(c);
    const float boundary = 1 << c;
    EXPECT_EQ(Class(std::nextafter(boundary, 0.0f)), c - 1);
    EXPECT_EQ(Class(boundary), c < 8 ? c : 7);
    EXPECT_EQ(Class(std::nextafter(boundary, 512.0f)), c < 8 ? c : 7);
  }
}

TEST(ClassLruTest, VictimPrefersEmptyThenLargestAgeShiftedByClass) {
  Pool pool(1, 4, 3);
  View v = pool.v;
  ASSERT_TRUE(pool.Step({0, 1}));
  ++v.control->stamp;
  EXPECT_EQ(Victim(v), 2);
  ASSERT_TRUE(pool.Step({2}));
  ++v.control->stamp;
  Move(v, 0, 1);
  v.clock[0] = 100;
  v.last_use[0] = 41;  // 59 / 2 < 30.
  v.last_use[1] = 70;
  EXPECT_EQ(Victim(v), 1);
  v.last_use[0] = 39;  // 61 / 2 > 30.
  EXPECT_EQ(Victim(v), 0);
}

TEST(ClassLruTest, TiesGoToTheLowerClass) {
  Pool pool(1, 2, 2);
  ASSERT_TRUE(pool.Step({0, 1}));
  View v = pool.v;
  ++v.control->stamp;
  Move(v, 0, 2);
  v.clock[0] = 20;
  v.last_use[1] = 15;
  EXPECT_EQ(Victim(v), 1);
}

TEST(ClassLruTest, SelectedAndPendingSlotsAreNeverVictims) {
  Pool pool(1, 3, 2);
  View v = pool.v;
  ASSERT_TRUE(pool.Step({1}));
  const int32_t route = 0;
  ASSERT_TRUE(Plan(v, 0, &route, 1, 1, pool.plan.data()));
  ASSERT_EQ(GetState(v.ready[1]), kPending);
  ASSERT_TRUE(pool.Step({1}));
  EXPECT_EQ(Victim(v), -1);
  ASSERT_TRUE(pool.Step({0, 1}));
  EXPECT_EQ(v.control->fill_count, 0);  // No second fill for a reservation.
  EXPECT_THAT(pool.plan, ElementsAre(-1, 0, -1, 1, -1, -1));
}

TEST(ClassLruTest, HitsAreMovedBeforeMissesAreAssigned) {
  Pool pool(1, 4, 2);
  ASSERT_TRUE(pool.Step({0, 1}));
  ASSERT_TRUE(pool.Step({2, 0}));
  EXPECT_THAT(pool.plan, ElementsAre(0, -1, -1, -1, -1, -1, 1, -1));
  EXPECT_EQ(pool.v.slot_of[1], -1);
  EXPECT_EQ(pool.v.control->evictions, 1);
}

TEST(ClassLruTest, MissesAreAssignedInAscendingExpertOrder) {
  Pool pool(1, 5, 4);
  ASSERT_TRUE(pool.Step({4, 2, 4, 0}));
  EXPECT_THAT(pool.plan, ElementsAre(-1, -1, -1, -1, -1, 0, -1, 1, -1, 2));
  EXPECT_EQ(pool.v.control->fill_count, 3);
  EXPECT_EQ(pool.v.crf[4], 1);
  EXPECT_EQ(pool.v.fills[2].ready_word, ReadyWord(3, 4, kPending));
}

TEST(ClassLruTest, DetachAndAttachRange) {
  Pool pool(1, 5, 4);
  ASSERT_TRUE(pool.Step({0, 1, 2, 3}));
  View v = pool.v;
  DetachRange(v, 1, 3);
  EXPECT_EQ(v.control->n_filled, 2);
  EXPECT_EQ(v.slot_of[1], -1);
  EXPECT_EQ(v.list_of[2], -1);
  EXPECT_EQ(v.next[0], 3);
  AttachRange(v, 1, 3);
  EXPECT_EQ(v.head[0], 1);
  EXPECT_EQ(v.ready[1], 0);
  ASSERT_TRUE(pool.Step({1, 4}));
  EXPECT_EQ(v.slot_of[1], 1);
  EXPECT_EQ(v.slot_of[4], 2);
  EXPECT_GT(v.crf[1], 1);  // Frequency follows the key.
  EXPECT_EQ(v.control->evictions, 0);
}

TEST(ClassLruTest, WrapDoesNotReselectOldKeys) {
  Pool pool(2, 2, 1);
  ASSERT_TRUE(pool.Step({0}));
  pool.v.control->stamp = UINT32_MAX;
  ASSERT_TRUE(pool.Step({0}, 1));
  EXPECT_EQ(pool.v.slot_of[0], -1);
  EXPECT_EQ(pool.v.slot_of[2], 0);
}

TEST(ClassLruTest, RejectsOutOfRangeKeysAndInvalidGeometry) {
  Pool pool(1, 2, 2);
  EXPECT_FALSE(pool.Step({-1}));
  EXPECT_FALSE(pool.Step({2}));
  EXPECT_FALSE(pool.Step({0}, 1));
  EXPECT_EQ(StorageBytes(kMaxKeys, 2, 1, 1), 0);
  EXPECT_EQ(StorageBytes(1, 2, 1, 2), 0);
  EXPECT_EQ(StorageBytes(1, 2, 1, 0), 0);
}

// Traverse all lists independently, checking both directions and accounting
// also for the slots temporarily outside the cache.
bool Consistent(View v, int attached) {
  std::vector<bool> found(v.num_slots);
  int filled = 0;
  for (int c = 0; c < kClasses; ++c) {
    int last = -1;
    for (int s = v.head[c]; s != -1; s = v.next[s]) {
      if (s < 0 || s >= attached || found[s] || v.list_of[s] != c ||
          v.prev[s] != last) {
        return false;
      }
      found[s] = true;
      last = s;
    }
    if (v.tail[c] != last) return false;
  }
  for (int s = 0; s < v.num_slots; ++s) {
    if (found[s] != (s < attached)) return false;
    if (!found[s] && (v.list_of[s] != -1 || v.key_of[s] != -1)) return false;
    int k = v.key_of[s];
    if (k == -1) continue;
    if (k < 0 || k >= v.layers * v.experts || v.slot_of[k] != s ||
        GetState(v.ready[s]) != kReady || Key(v.ready[s]) != k) {
      return false;
    }
    ++filled;
  }
  for (int k = 0; k < v.layers * v.experts; ++k) {
    int s = v.slot_of[k];
    if (s != -1 && (s < 0 || s >= attached || v.key_of[s] != k)) return false;
  }
  return filled == v.control->n_filled;
}

TEST(ClassLruTest, InvariantsHoldUnderFuzz) {
  Pool pool(3, 16, 24);
  View v = pool.v;
  std::mt19937 rng(187);
  int64_t clocks[3] = {};
  int attached = 24;
  for (int i = 0; i < 100000; ++i) {
    if (i % 71 == 0) {
      DetachRange(v, 16, 24);
      attached = 16;
    } else if (i % 71 == 29) {
      AttachRange(v, 16, 24);
      attached = 24;
    }
    int32_t ids[16];
    for (auto& e : ids) e = rng() % 16;
    const int l = rng() % 3;
    const int rows = 1 + rng() % 8;
    ASSERT_TRUE(Plan(v, l, ids, rows, 2, pool.plan.data())) << i;
    pool.Complete();
    clocks[l] += rows;
    ASSERT_TRUE(Consistent(v, attached)) << i;
    ASSERT_EQ(std::memcmp(clocks, v.clock, sizeof(clocks)), 0) << i;
  }
}

TEST(ClassLruTest, GoldenTrace) {
  Pool pool(3, 4, 5);
  for (int i = 0; i < 512; ++i) {
    ASSERT_TRUE(pool.Step({(7 * i + i / 5) % 4, (3 * i + i / 7) % 4}, i % 3))
        << i;
  }
  const View v = pool.v;
  EXPECT_EQ(v.control->seq, 687);
  EXPECT_EQ(v.control->cache_hits, 202);
  EXPECT_EQ(v.control->evictions, 682);
  EXPECT_THAT(std::vector<int64_t>(v.clock, v.clock + 3),
              ElementsAre(171, 171, 170));
  EXPECT_THAT(std::vector<int32_t>(v.key_of, v.key_of + 5),
              ElementsAre(0, 7, 2, 8, 6));
  EXPECT_THAT(std::vector<int32_t>(v.next, v.next + 5),
              ElementsAre(4, -1, 0, 2, 1));
  EXPECT_THAT(std::vector<int64_t>(v.last_use, v.last_use + 12),
              ElementsAre(170, 169, 170, 167, 169, 169, 170, 170, 169, 167,
                          168, 169));
  const uint32_t golden[] = {0x427c6b50, 0x42251810, 0x4242e30b, 0x42266c1e,
                             0x427e1262, 0x42266c1e, 0x423eadc6, 0x4226b048,
                             0x427e8644, 0x42231696, 0x423c300a, 0x4228d3d2};
  for (int k = 0; k < 12; ++k) {
#if defined(_MSC_VER) && !defined(__clang__)
    // With MSVC the frequencies differ from these values in their last bits
    // (by up to 23 units after the 512 steps), while every count above is
    // the same.
    float want;
    std::memcpy(&want, &golden[k], sizeof(want));
    EXPECT_NEAR(v.crf[k], want, 1e-5f * want) << k;
#else
    EXPECT_EQ(Bits(v.crf[k]), golden[k]) << k;
#endif
  }
}

}  // namespace
}  // namespace litert::nvidia::moe_cache
