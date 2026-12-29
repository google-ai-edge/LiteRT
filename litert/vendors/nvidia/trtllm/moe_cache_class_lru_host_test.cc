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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/numeric/bits.h"  // from @com_google_absl
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_cache {
namespace {

using ::testing::ElementsAre;

class Pool {
 public:
  Pool(int layers, int experts, int slots, int bank_width = 1)
      : storage_((StorageBytes(layers, experts, slots, bank_width) +
                  sizeof(Control) - 1) /
                 sizeof(Control)),
        v(MakeView(storage_.data(), layers, experts, slots, bank_width, 4096,
                   decay_, nullptr)),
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

  // Every byte of the pool's metadata.
  const void* bytes() const { return storage_.data(); }
  size_t size() const { return storage_.size() * sizeof(Control); }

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

TEST(ClassLruTest, WavesAlternateBetweenTheHalvesOfANarrowBank) {
  // A bank as wide as the layer takes every miss at once.
  EXPECT_EQ(Waves(512, 512), 1);
  EXPECT_EQ(Waves(1, 1), 1);
  EXPECT_EQ(Waves(4, 8), 1);
  // A narrower one, half at a time.
  EXPECT_EQ(Waves(512, 510), 3);
  EXPECT_EQ(Waves(512, 256), 4);
  EXPECT_EQ(Waves(512, 64), 16);
  EXPECT_EQ(Waves(40, 32), 3);
  EXPECT_EQ(Waves(8, 3), 8);
  EXPECT_EQ(Waves(8, 2), 8);
  EXPECT_EQ(Waves(8, 1), 8);
  // The tables are the hits and one per wave.
  EXPECT_EQ(StorageBytes(1, 512, 600, 64) - StorageBytes(1, 512, 600, 512),
            15u * 512 * sizeof(int32_t));
  // A device-side Control word was added without growing the block.
  EXPECT_EQ(sizeof(Control), 256u);
  EXPECT_EQ(offsetof(Control, bank_hits), offsetof(Control, stall_ticks) + 8);
}

// The plan as a device makes it: the steps of Plan(), with the experts and
// the routes of the many-thread steps taken in another order than Plan()'s,
// and the experts that need a slot found all at once, as a bit mask, before
// any of them takes one.
bool PlanInSteps(View v, int layer, const int32_t* ids, int rows, int top_k,
                 int32_t* plan) {
  for (int e = v.experts - 1; e >= 0; --e) PlanClear(v, plan, e);
  if (!PlanRoutes(v, layer, ids, rows, top_k, plan)) return false;
  std::vector<uint32_t> missing((v.experts + 31) / 32);
  for (int e = v.experts - 1; e >= 0; --e) {
    if (PlanMisses(v, layer, e)) missing[e / 32] |= uint32_t{1} << (e % 32);
  }
  for (size_t w = 0; w < missing.size(); ++w) {
    for (uint32_t bits = missing[w]; bits; bits &= bits - 1) {
      const int e = static_cast<int>(32 * w) + absl::countr_zero(bits);
      if (!PlanMiss(v, layer, e, plan)) return false;
    }
  }
  PlanDone(v, layer, rows);
  return true;
}

// Plans, completions and region changes applied to two pools, one planned by
// Plan() and one in steps: every array of the pool and the plan stay equal
// bit for bit, through a wrap of the stamp, with duplicate routes, with fills
// still pending, and when the pool is too small and the plan fails.
TEST(ClassLruTest, PlanInStepsIsBitIdenticalToPlan) {
  // Except in the last one, three quarters of the slots hold the keys of two
  // whole plans: the pool never runs out, also with a quarter detached and
  // the fills of the plan before still pending.
  struct Geometry {
    int layers, experts, slots, top_k;
  };
  int failed_plans = 0, pending_plans = 0;
  for (const Geometry& g :
       {Geometry{1, 5, 80, 5}, Geometry{3, 16, 44, 2}, Geometry{3, 33, 88, 4},
        Geometry{3, 40, 108, 6}, Geometry{4, 100, 172, 8},
        Geometry{28, 512, 600, 10}, Geometry{2, 16, 6, 4}}) {
    SCOPED_TRACE(testing::Message() << g.layers << "x" << g.experts << " in "
                                    << g.slots << " slots, top " << g.top_k);
    Pool reference(g.layers, g.experts, g.slots);
    Pool stepped(g.layers, g.experts, g.slots);
    ASSERT_EQ(reference.size(), stepped.size());
    // Three plans before the stamp wraps.
    reference.v.control->stamp = stepped.v.control->stamp = UINT32_MAX - 3;
    std::mt19937 rng(4099 + g.experts);
    std::vector<int32_t> ids(kCacheRows * g.top_k);
    const int borrowed = g.slots / 4;
    // The fills of one earlier plan that have not arrived yet.
    std::vector<Fill> late;
    // As a device publishes: only into a slot that still waits for this fill.
    const auto publish = [](View v, const Fill& f) {
      if (v.ready[f.slot] == f.ready_word) {
        v.ready[f.slot] = Published(f.ready_word);
      }
    };
    for (int i = 0; i < 4000; ++i) {
      if (i % 97 == 40) {
        DetachRange(reference.v, g.slots - borrowed, g.slots);
        DetachRange(stepped.v, g.slots - borrowed, g.slots);
      } else if (i % 97 == 71) {
        AttachRange(reference.v, g.slots - borrowed, g.slots);
        AttachRange(stepped.v, g.slots - borrowed, g.slots);
      }
      // A hot set and a cold tail, so that plans both hit and evict.
      for (auto& e : ids) {
        e = rng() % 4 ? rng() % ((g.experts + 3) / 4) : rng() % g.experts;
      }
      const int layer = rng() % g.layers;
      const int rows = 1 + rng() % kCacheRows;
      const bool ok = Plan(reference.v, layer, ids.data(), rows, g.top_k,
                           reference.plan.data());
      ASSERT_EQ(PlanInSteps(stepped.v, layer, ids.data(), rows, g.top_k,
                            stepped.plan.data()),
                ok)
          << i;
      ASSERT_EQ(reference.plan, stepped.plan) << i;
      ASSERT_EQ(std::memcmp(reference.bytes(), stepped.bytes(),
                            reference.size()),
                0)
          << i;
      if (!ok) {
        // A pool is not used after a failed plan.
        ++failed_plans;
        break;
      }
      // Now and then a plan's fills stay pending into the next plan, where
      // they are reservations: misses without a fill, and never victims.
      const View v = reference.v;
      if (late.empty() && rng() % 8 == 0) {
        late.assign(v.fills, v.fills + v.control->fill_count);
        ++pending_plans;
        continue;
      }
      for (const Fill& f : late) {
        publish(reference.v, f);
        publish(stepped.v, f);
      }
      late.clear();
      reference.Complete();
      stepped.Complete();
    }
  }
  // The last geometry runs out of slots; the others never do.
  EXPECT_EQ(failed_plans, 1);
  EXPECT_GT(pending_plans, 1000);
}

// Step 2 of a plan as a device runs it for few routes: through the lanes, the
// lanes and the classes of each step in the reverse of the order in which
// PlanRoutesInLanes() takes them, and with nothing in the lanes that an
// earlier plan left there.
bool PlanRoutesInLanesBackwards(View v, int layer, const int32_t* ids,
                                int rows, int top_k, int32_t* plan,
                                bool* lanes_took_it) {
  RouteLanes r;
  std::memset(&r, 0x5a, sizeof(r));
  *lanes_took_it = false;
  if (!RouteBegin(v, layer, rows, top_k, &r)) {
    return PlanRoutes(v, layer, ids, rows, top_k, plan);
  }
  const int n = rows * top_k;
  for (int c = kClasses - 1; c >= 0; --c) RouteReadClass(v, c, &r);
  for (int i = n - 1; i >= 0; --i) RouteRead(v, layer, ids, i, &r);
  for (int c = kClasses - 1; c >= 0; --c) RouteLinkClass(n, c, &r);
  int agreed = 0;
  for (int i = n - 1; i >= 0; --i) {
    agreed += RouteLink(v, layer, n, i, plan, &r);
  }
  EXPECT_TRUE(agreed == 0 || agreed == n) << agreed << " of " << n;
  if (agreed != n) return PlanRoutes(v, layer, ids, rows, top_k, plan);
  RouteCommit(v, n, &r);
  *lanes_took_it = true;
  return true;
}

bool PlanInLanes(View v, int layer, const int32_t* ids, int rows, int top_k,
                 int32_t* plan, bool* lanes_took_it) {
  for (int e = v.experts - 1; e >= 0; --e) PlanClear(v, plan, e);
  if (!PlanRoutesInLanesBackwards(v, layer, ids, rows, top_k, plan,
                                  lanes_took_it)) {
    return false;
  }
  for (int e = 0; e < v.experts; ++e) {
    if (PlanMisses(v, layer, e) && !PlanMiss(v, layer, e, plan)) return false;
  }
  PlanDone(v, layer, rows);
  return true;
}

// Two pools go through the same plans, arrivals and region changes, one
// planned by Plan() and one with step 2 through the lanes: every array of
// the pool and the plan stay equal bit for bit. The plans have up to
// kRouteLanes routes and more, duplicate routes, routes that are no expert,
// records in every class, fills still pending, and a wrap of the stamp.
TEST(ClassLruTest, PlanThroughLanesIsBitIdenticalToPlan) {
  struct Geometry {
    int layers, experts, slots, top_k;
  };
  int in_lanes = 0, long_plans = 0, refused = 0, bad_routes = 0;
  int with_duplicates = 0, with_neighbours = 0, with_a_tail = 0;
  int with_pending = 0, wraps = 0;
  uint32_t classes = 0;
  for (const Geometry& g :
       {Geometry{1, 5, 80, 5}, Geometry{2, 8, 24, 1}, Geometry{3, 16, 44, 2},
        Geometry{3, 33, 88, 4}, Geometry{2, 40, 150, 8},
        Geometry{4, 100, 172, 8}, Geometry{2, 64, 200, 9},
        Geometry{28, 512, 600, 10}, Geometry{1, 512, 1024, 8}}) {
    SCOPED_TRACE(testing::Message() << g.layers << "x" << g.experts << " in "
                                    << g.slots << " slots, top " << g.top_k);
    std::mt19937 rng(7001 + g.experts + g.top_k);
    std::vector<int32_t> ids(kCacheRows * g.top_k);
    for (int round = 0; round < 12; ++round) {
      SCOPED_TRACE(round);
      Pool reference(g.layers, g.experts, g.slots);
      Pool laned(g.layers, g.experts, g.slots);
      const View v = reference.v;
      // A few plans before the stamp wraps.
      reference.v.control->stamp = laned.v.control->stamp = UINT32_MAX - 5;
      const int borrowed = g.slots / 4;
      std::vector<Fill> late;
      const auto publish = [](View pool, const Fill& f) {
        if (pool.ready[f.slot] == f.ready_word) {
          pool.ready[f.slot] = Published(f.ready_word);
        }
      };
      for (int i = 0; i < 700; ++i) {
        SCOPED_TRACE(i);
        if (i % 97 == 40) {
          DetachRange(reference.v, g.slots - borrowed, g.slots);
          DetachRange(laned.v, g.slots - borrowed, g.slots);
        } else if (i % 97 == 71) {
          AttachRange(reference.v, g.slots - borrowed, g.slots);
          AttachRange(laned.v, g.slots - borrowed, g.slots);
        }
        // A hot set, whose records climb the classes, and a cold tail.
        const int hot = 1 + (g.experts - 1) / 8;
        for (auto& e : ids) {
          e = rng() % 4 ? rng() % hot : rng() % g.experts;
        }
        int layer = rng() % g.layers;
        // Every other round decodes only: a record that every token uses
        // reaches the highest class.
        const int rows =
            round % 2 == 0 || rng() % 3 ? 1 : 1 + rng() % kCacheRows;
        const int n = rows * g.top_k;
        // Often a plan uses a record that the plan before still waits for.
        if (!late.empty() && rng() % 2) {
          const int k = late[rng() % late.size()].key;
          layer = k / g.experts;
          ids[rng() % n] = k % g.experts;
        }
        // The last plan of a round has a route that is no expert.
        const bool bad = i == 699;
        if (bad) ids[rng() % n] = rng() % 2 ? -1 : g.experts;

        // What this plan is a case of, from the pool as it finds it.
        bool duplicates = false, neighbours = false, a_tail = false;
        bool pending = false;
        for (int a = 0; a < n && !bad; ++a) {
          const int k = layer * g.experts + ids[a];
          const int s = v.slot_of[k];
          for (int b = 0; b < a; ++b) {
            duplicates |= ids[a] == ids[b];
            const int other = v.slot_of[layer * g.experts + ids[b]];
            neighbours |= s >= 0 && other >= 0 &&
                          (v.next[s] == other || v.prev[s] == other);
          }
          const int to = Class(UsedCrf(v, layer, k));
          classes |= 1u << to;
          if (s < 0) continue;
          a_tail |= v.tail[to] == s;
          pending |= GetState(v.ready[s]) == kPending;
        }
        const bool wrap = v.control->stamp == UINT32_MAX;

        const bool ok = Plan(reference.v, layer, ids.data(), rows, g.top_k,
                             reference.plan.data());
        bool lanes_took_it = false;
        ASSERT_EQ(PlanInLanes(laned.v, layer, ids.data(), rows, g.top_k,
                              laned.plan.data(), &lanes_took_it),
                  ok);
        ASSERT_EQ(reference.plan, laned.plan);
        ASSERT_EQ(
            std::memcmp(reference.bytes(), laned.bytes(), reference.size()),
            0);
        ASSERT_EQ(ok, !bad);
        // The lanes take every plan that fits them, but for these two.
        ASSERT_EQ(lanes_took_it, n <= kRouteLanes && !bad && !wrap);
        if (lanes_took_it) {
          ++in_lanes;
          with_duplicates += duplicates;
          with_neighbours += neighbours;
          with_a_tail += a_tail;
          with_pending += pending;
        } else if (n > kRouteLanes) {
          ++long_plans;
        } else {
          ++refused;
          bad_routes += bad;
          wraps += wrap;
        }
        if (!ok) break;  // A pool is not used after a failed plan.
        if (late.empty() && rng() % 8 == 0) {
          late.assign(v.fills, v.fills + v.control->fill_count);
          continue;
        }
        for (const Fill& f : late) {
          publish(reference.v, f);
          publish(laned.v, f);
        }
        late.clear();
        reference.Complete();
        laned.Complete();
      }
    }
  }
  EXPECT_GT(in_lanes, 60000);
  EXPECT_GT(long_plans, 500);
  EXPECT_EQ(refused, bad_routes + wraps);
  EXPECT_GT(bad_routes, 60);
  EXPECT_GT(wraps, 60);
  EXPECT_GT(with_duplicates, 10000);
  EXPECT_GT(with_neighbours, 10000);
  EXPECT_GT(with_a_tail, 10000);
  EXPECT_GT(with_pending, 1000);
  EXPECT_EQ(classes, (1u << kClasses) - 1);
}

// A route outside the layer fails both in the same state.
TEST(ClassLruTest, PlanInStepsFailsAsPlanDoesOnABadRoute) {
  Pool reference(2, 8, 16), stepped(2, 8, 16);
  ASSERT_TRUE(reference.Step({1, 2, 3}));
  ASSERT_TRUE(stepped.Step({1, 2, 3}));
  for (int bad : {-1, 8}) {
    const int32_t ids[] = {3, 5, bad, 6};
    EXPECT_FALSE(Plan(reference.v, 1, ids, 2, 2, reference.plan.data()));
    EXPECT_FALSE(PlanInSteps(stepped.v, 1, ids, 2, 2, stepped.plan.data()));
    EXPECT_EQ(reference.plan, stepped.plan);
    EXPECT_EQ(
        std::memcmp(reference.bytes(), stepped.bytes(), reference.size()), 0);
  }
}

// The device keeps the first `inline_max` fills whose record the host has
// mapped, even when the whole plan has more misses than `inline_max`.
TEST(ClassLruTest, SplitFillsKeepsMappedFillsOfASmallPlan) {
  Pool pool(1, 8, 8);
  View v = pool.v;
  v.t1_dir[2] = 0x1000;
  v.t1_dir[5] = 0x2000;
  Fill host[8];
  ASSERT_TRUE(Plan(v, 0, std::initializer_list<int32_t>{5, 1, 2}.begin(), 1,
                   3, pool.plan.data()));
  ASSERT_EQ(v.control->fill_count, 3);
  const Fill planned[] = {v.fills[0], v.fills[1], v.fills[2]};
  ASSERT_EQ(planned[0].key, 1);
  ASSERT_EQ(planned[1].key, 2);
  ASSERT_EQ(planned[2].key, 5);
  const auto split = [&](int inline_max) {
    for (int i = 0; i < 3; ++i) v.fills[i] = planned[i];
    for (Fill& f : host) f = {-1, -1, 0};
    return SplitFills(v, host, inline_max);
  };
  const auto same = [](const Fill& a, const Fill& b) {
    return a.key == b.key && a.slot == b.slot && a.ready_word == b.ready_word;
  };

  // Limit 0: all three go to the host, in their order.
  EXPECT_EQ(split(0), 3);
  EXPECT_EQ(v.control->inline_count, 0);
  EXPECT_EQ(v.control->inline_fills, 0);
  for (int i = 0; i < 3; ++i) EXPECT_TRUE(same(host[i], planned[i])) << i;
  // Limit 1: only the first mapped miss stays; the unmapped miss and the
  // second mapped miss go to the host, preserving order.
  EXPECT_EQ(split(1), 2);
  EXPECT_EQ(v.control->inline_count, 1);
  EXPECT_EQ(v.control->inline_fills, 1);
  EXPECT_TRUE(same(v.fills[0], planned[1]));
  EXPECT_TRUE(same(host[0], planned[0]));
  EXPECT_TRUE(same(host[1], planned[2]));
  // Limit 2 with 3 total misses (2 mapped): both mapped misses stay; the
  // unmapped miss goes to the host.
  EXPECT_EQ(split(2), 1);
  EXPECT_EQ(v.control->inline_count, 2);
  EXPECT_EQ(v.control->inline_fills, 3);
  EXPECT_TRUE(same(v.fills[0], planned[1]));
  EXPECT_TRUE(same(v.fills[1], planned[2]));
  EXPECT_TRUE(same(host[0], planned[0]));
  // Limit >= total misses: same split.
  EXPECT_EQ(split(3), 1);
  EXPECT_EQ(v.control->inline_count, 2);
  EXPECT_EQ(v.control->inline_fills, 5);
  EXPECT_TRUE(same(host[0], planned[0]));
  EXPECT_TRUE(same(v.fills[0], planned[1]));
  EXPECT_TRUE(same(v.fills[1], planned[2]));
  // A plan without fills keeps and sends none.
  ASSERT_TRUE(Plan(v, 0, std::initializer_list<int32_t>{5, 1, 2}.begin(), 1,
                   3, pool.plan.data()));
  ASSERT_EQ(v.control->fill_count, 0);
  EXPECT_EQ(SplitFills(v, host, 8), 0);
  EXPECT_EQ(v.control->inline_count, 0);
  EXPECT_EQ(v.control->inline_fills, 5);
}

// When a plan has more mapped misses than inline_max, the first inline_max
// mapped misses stay on the device and every remaining miss goes to the host.
TEST(ClassLruTest, SplitFillsCapsMappedFillsPerMissWhenPlanExceedsLimit) {
  Pool pool(1, 8, 8);
  View v = pool.v;
  for (int e : {0, 1, 3, 4, 6}) v.t1_dir[e] = 0x1000u * (e + 1);
  const int32_t route[] = {6, 4, 2, 3, 1, 0};  // Key 2 is unmapped.
  ASSERT_TRUE(Plan(v, 0, route, 1, 6, pool.plan.data()));
  ASSERT_EQ(v.control->fill_count, 6);
  Fill host[8];
  EXPECT_EQ(SplitFills(v, host, /*inline_max=*/3), 3);
  EXPECT_EQ(v.control->inline_count, 3);
  EXPECT_EQ(v.control->inline_fills, 3);
  EXPECT_EQ(v.fills[0].key, 0);
  EXPECT_EQ(v.fills[1].key, 1);
  EXPECT_EQ(v.fills[2].key, 3);
  EXPECT_EQ(host[0].key, 2);
  EXPECT_EQ(host[1].key, 4);
  EXPECT_EQ(host[2].key, 6);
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

// Empty slots come before every key at the front of class 0, and are in no
// other class: the victim search, which stops at a class's first candidate,
// then finds an empty slot before it evicts.
bool EmptiesLeadClassZero(View v) {
  bool keyed = false;
  for (int s = v.head[0]; s != -1; s = v.next[s]) {
    if (v.key_of[s] >= 0) {
      keyed = true;
    } else if (keyed) {
      return false;
    }
  }
  for (int c = 1; c < kClasses; ++c) {
    for (int s = v.head[c]; s != -1; s = v.next[s]) {
      if (v.key_of[s] < 0) return false;
    }
  }
  return true;
}

// Prefill batches and decode plans in random pools. Of a batch:
//   I1 every used expert is in exactly one table;
//   I2 a hit's slot is READY and holds its key, before and after, and is in no
//      wave;
//   I3 no frequency, last use or clock changes;
//   I4 consecutive waves share no slot, and no wave has more than the bank;
//   I5 the fills handed to the host are the wave's table, with fresh
//      sequences, still pending when they arrive;
//   I6 the pool stays consistent, with its empty slots first in class 0;
//   I8 decode plans in between stay valid.
TEST(ClassLruTest, BankPlanInvariantsHoldUnderFuzz) {
  std::mt19937 rng(20261);
  int bank_plans = 0, multi_wave_plans = 0, demoting_plans = 0, max_waves = 0;
  int64_t hits_total = 0, fills_total = 0;
  for (int config = 0; config < 400; ++config) {
    const int layers = 1 + rng() % 3;
    const int experts = 2 + rng() % 40;
    const int slots = 2 + rng() % 60;
    const int width =
        std::min<int>({2 + static_cast<int>(rng() % 40), slots, experts});
    SCOPED_TRACE(testing::Message()
                 << "config " << config << ": " << layers << "x" << experts
                 << " in " << slots << " slots, bank " << width);
    Pool pool(layers, experts, slots, width);
    const View v = pool.v;
    const int keys = layers * experts;
    const int tables = 1 + Waves(experts, width);
    std::vector<Fill> host(kMaxFills);
    for (int step = 0; step < 300; ++step) {
      SCOPED_TRACE(step);
      const int layer = rng() % layers;
      if (rng() % 2) {
        const int rows = 1 + rng() % kCacheRows;
        const int top_k = 1 + rng() % std::min(4, experts);
        if (2 * rows * top_k > slots) continue;  // Below the pool's minimum.
        std::vector<int32_t> ids(rows * top_k);
        for (auto& e : ids) e = rng() % experts;
        ASSERT_TRUE(Plan(v, layer, ids.data(), rows, top_k, pool.plan.data()));
        pool.Complete();
        ASSERT_TRUE(Consistent(v, slots));
        ASSERT_TRUE(EmptiesLeadClassZero(v));
        continue;
      }
      ++bank_plans;
      const int pairs = 1 + rng() % (3 * experts);
      std::vector<int32_t> ids(pairs);
      std::vector<bool> used(experts);
      for (auto& e : ids) used[e = rng() % experts] = true;
      std::fill_n(v.wave_tables, tables * experts, -1);
      const std::vector<float> crf(v.crf, v.crf + keys);
      const std::vector<int64_t> last_use(v.last_use, v.last_use + keys);
      const std::vector<int64_t> clock(v.clock, v.clock + layers);
      const std::vector<int32_t> slot_before(v.slot_of, v.slot_of + keys);
      const uint64_t hits_before = v.control->bank_hits;
      const uint64_t fills_before = v.control->bank_fills;
      uint32_t last_seq = v.control->seq;

      const int waves = PlanBank(v, layer, ids.data(), pairs, v.wave_tables);
      ASSERT_GE(waves, 1);
      ASSERT_LE(waves, Waves(experts, width));
      multi_wave_plans += waves > 1;
      max_waves = std::max(max_waves, waves);
      // I3.
      ASSERT_EQ(std::memcmp(crf.data(), v.crf, keys * sizeof(float)), 0);
      ASSERT_TRUE(std::equal(last_use.begin(), last_use.end(), v.last_use));
      ASSERT_TRUE(std::equal(clock.begin(), clock.end(), v.clock));

      const int32_t* t = v.wave_tables;
      const auto key_of_expert = [&](int e) { return layer * experts + e; };
      // I1, I2.
      int hits = 0, demoted = 0, missed = 0;
      std::vector<bool> hit_slot(slots);
      for (int e = 0; e < experts; ++e) {
        int count = 0, where = -1;
        for (int i = 0; i < tables; ++i) {
          if (t[i * experts + e] >= 0) {
            ++count;
            where = i;
          }
        }
        ASSERT_EQ(count, used[e] ? 1 : 0) << e;
        if (!used[e]) continue;
        const int k = key_of_expert(e);
        if (where == 0) {
          ++hits;
          ASSERT_EQ(t[e], slot_before[k]);
          ASSERT_EQ(v.slot_of[k], t[e]);
          ASSERT_EQ(v.key_of[t[e]], k);
          ASSERT_EQ(GetState(v.ready[t[e]]), kReady);
          ASSERT_FALSE(hit_slot[t[e]]);
          hit_slot[t[e]] = true;
        } else {
          ASSERT_LE(where, waves);
          ++missed;
          demoted += slot_before[k] >= 0;
        }
      }
      ASSERT_EQ(v.control->bank_hits - hits_before,
                static_cast<uint64_t>(hits));
      hits_total += hits;
      // Only a pool without bank_width slots to spare gives up a hit.
      if (demoted) {
        ++demoting_plans;
        ASSERT_EQ(hits, slots - width);
      }
      // I4.
      std::vector<std::vector<bool>> in_wave(waves, std::vector<bool>(slots));
      std::vector<int> wave_size(waves);
      for (int w = 0; w < waves; ++w) {
        for (int e = 0; e < experts; ++e) {
          const int s = t[(1 + w) * experts + e];
          if (s < 0) continue;
          ASSERT_LT(s, slots);
          ASSERT_FALSE(in_wave[w][s]);
          in_wave[w][s] = true;
          ++wave_size[w];
          ASSERT_FALSE(hit_slot[s]);
          if (w > 0) ASSERT_FALSE(in_wave[w - 1][s]);
        }
        ASSERT_TRUE(wave_size[w] > 0 || waves == 1);
        ASSERT_LE(wave_size[w], width);
      }
      for (int i = (1 + waves) * experts; i < tables * experts; ++i) {
        ASSERT_EQ(t[i], -1);
      }
      // The waves in the order of a layer: wave w arrives, wave w + 1 is
      // posted, and wave w is computed (its slots hold its keys, READY).
      int posted = 0;
      for (int w = 0; w < waves; ++w) {
        if (w > 0) PostBankWave(v, layer, w);
        // I5.
        const int count = SendBankFills(v, host.data());
        ASSERT_EQ(count, v.control->fill_count);
        ASSERT_EQ(count, wave_size[w]);
        posted += count;
        for (int i = 0; i < count; ++i) {
          const Fill& f = host[i];
          const int e = f.key - layer * experts;
          ASSERT_GE(e, 0);
          ASSERT_LT(e, experts);
          ASSERT_EQ(t[(1 + w) * experts + e], f.slot);
          ASSERT_EQ(Key(f.ready_word), f.key);
          ASSERT_EQ(GetState(f.ready_word), kPending);
          ASSERT_GT(static_cast<uint32_t>(f.ready_word >> 32), last_seq);
          last_seq = f.ready_word >> 32;
          ASSERT_EQ(v.key_of[f.slot], f.key);
          ASSERT_EQ(v.slot_of[f.key], f.slot);
          ASSERT_EQ(v.ready[f.slot], f.ready_word);
          v.ready[f.slot] = Published(f.ready_word);
        }
        for (int e = 0; e < experts; ++e) {
          for (int i : {0, 1 + w}) {
            const int s = t[i * experts + e];
            if (s < 0) continue;
            ASSERT_EQ(v.key_of[s], key_of_expert(e));
            ASSERT_EQ(GetState(v.ready[s]), kReady);
          }
        }
      }
      ASSERT_EQ(posted, missed);
      ASSERT_EQ(v.control->bank_fills - fills_before,
                static_cast<uint64_t>(posted));
      fills_total += posted;
      // I6.
      ASSERT_TRUE(Consistent(v, slots));
      ASSERT_TRUE(EmptiesLeadClassZero(v));
    }
  }
  // The fuzz saw one-wave and many-wave batches, hits, and hits given up.
  EXPECT_GT(bank_plans, 30000);
  EXPECT_GT(multi_wave_plans, 3000);
  EXPECT_GT(bank_plans - multi_wave_plans, 3000);
  EXPECT_GT(demoting_plans, 300);
  EXPECT_GT(max_waves, 10);
  EXPECT_GT(hits_total, 100000);
  EXPECT_GT(fills_total, 100000);
}

// PlanBank() as it was when each of its victims came from Victim(), which
// walks every class from its head again: the oracle of the test below.
int PlanBankWithVictim(View v, int layer, const int32_t* ids, int64_t pairs,
                       int32_t* tables) {
  Control& ctrl = *v.control;
  ctrl.fill_count = ctrl.inline_count = 0;
  if (layer < 0 || layer >= v.layers || pairs < 1) return -1;
  if (++ctrl.stamp == 0) {
    for (int k = 0; k < v.layers * v.experts; ++k) v.seen[k] = 0;
    ++ctrl.stamp;
  }
  const int start = layer * v.experts;
  for (int64_t i = 0; i < pairs; ++i) {
    const int e = ids[i];
    if (e < 0 || e >= v.experts) return -1;
    v.seen[start + e] = ctrl.stamp;
  }
  int32_t* hit = tables;
  int32_t* wave0 = tables + v.experts;
  const int cap = AttachedSlots(v) - v.bank_width;
  int hits = 0, misses = 0;
  for (int e = 0; e < v.experts; ++e) {
    const int k = start + e;
    if (v.seen[k] != ctrl.stamp) continue;
    const int s = v.slot_of[k];
    if (s >= 0) {
      if (GetState(LoadWord(v.ready + s)) != kReady) {
        wave0[e] = s;
        continue;
      }
      if (hits < cap) {
        hit[e] = s;
        ++hits;
        continue;
      }
      Unmap(v, s);
      MoveToHead(v, s, 0);
    }
    v.fills[misses++].key = k;
  }
  ctrl.bank_hits += hits;
  if (misses == 0) return 1;
  const int limit = misses <= v.bank_width ? misses : v.bank_width & ~1;
  int keyed = 0;
  for (; keyed < limit; ++keyed) {
    const int s = Victim(v);
    if (s < 0) break;
    if (v.key_of[s] < 0) {
      Move(v, s, 0);
    } else {
      MoveToHead(v, s, 0);
    }
    v.fills[keyed].slot = s;
    v.fills[keyed].ready_word = Rekey(v, s, v.fills[keyed].key);
  }
  if (keyed == misses) {
    for (int m = 0; m < misses; ++m) {
      wave0[v.fills[m].key - start] = v.fills[m].slot;
    }
    ctrl.fill_count = misses;
    return 1;
  }
  const int width = keyed / 2;
  if (width < 1) return -1;
  const int waves = (misses + width - 1) / width;
  if (waves > Waves(v.experts, v.bank_width)) return -1;
  if (keyed & 1) {
    Unmap(v, v.fills[keyed - 1].slot);
    MoveToHead(v, v.fills[keyed - 1].slot, 0);
  }
  for (int m = 0; m < misses; ++m) {
    const int wave = m / width;
    const int from = m % width + (wave & 1 ? width : 0);
    tables[static_cast<int64_t>(1 + wave) * v.experts + v.fills[m].key -
           start] = v.fills[from].slot;
  }
  ctrl.fill_count = width;
  return waves;
}

// Two pools go through the same decode plans, batches and arrivals. One
// plans its batches with the oracle, the other with PlanBank(): after every
// batch, and every wave of it, they are the same bytes. The pools are small
// and large for their keys, a fill of a decode plan may stay pending across
// later plans, and a batch that a pool cannot hold fails in both.
TEST(ClassLruTest, BankPlanTakesTheVictimsThatVictimWouldTake) {
  std::mt19937 rng(40427);
  int bank_plans = 0, multi_wave = 0, failed = 0, with_pending = 0;
  int with_hit_at_a_head = 0, evicting = 0, giving_up_hits = 0, wraps = 0;
  for (int config = 0; config < 500; ++config) {
    const int layers = 1 + rng() % 3;
    const int experts = 2 + rng() % 40;
    const int slots = 2 + rng() % (config % 4 == 0 ? 200 : 60);
    const int width =
        std::min<int>({2 + static_cast<int>(rng() % 40), slots, experts});
    SCOPED_TRACE(testing::Message()
                 << "config " << config << ": " << layers << "x" << experts
                 << " in " << slots << " slots, bank " << width);
    Pool oracle(layers, experts, slots, width);
    Pool pool(layers, experts, slots, width);
    ASSERT_EQ(oracle.size(), pool.size());
    const View a = oracle.v;
    const View b = pool.v;
    if (config % 50 == 7) {
      a.control->stamp = b.control->stamp = UINT32_MAX - 20;
      ++wraps;
    }
    const int tables = 1 + Waves(experts, width);
    // Fills that have not arrived: the same in both pools.
    std::vector<Fill> late;
    const auto arrive = [&](const Fill& f) {
      for (const View& v : {a, b}) {
        if (v.ready[f.slot] == f.ready_word) {
          v.ready[f.slot] = Published(f.ready_word);
        }
      }
    };
    const auto same = [&] {
      return std::memcmp(oracle.bytes(), pool.bytes(), pool.size()) == 0;
    };
    for (int step = 0; step < 300; ++step) {
      SCOPED_TRACE(step);
      while (!late.empty() && (late.size() > 6 || rng() % 4 == 0)) {
        arrive(late.front());
        late.erase(late.begin());
      }
      const int layer = rng() % layers;
      if (rng() % 2) {
        const int rows = 1 + rng() % kCacheRows;
        const int top_k = 1 + rng() % std::min(4, experts);
        // Below the pool's minimum, with the fills that are still pending.
        if (2 * rows * top_k + static_cast<int>(late.size()) > slots) continue;
        std::vector<int32_t> ids(rows * top_k);
        for (auto& e : ids) e = rng() % experts;
        ASSERT_TRUE(Plan(a, layer, ids.data(), rows, top_k,
                         oracle.plan.data()));
        ASSERT_TRUE(Plan(b, layer, ids.data(), rows, top_k, pool.plan.data()));
        ASSERT_TRUE(same());
        for (int i = 0; i < a.control->fill_count; ++i) {
          if (rng() % 3 == 0) {
            late.push_back(a.fills[i]);
          } else {
            arrive(a.fills[i]);
          }
        }
        continue;
      }
      ++bank_plans;
      with_pending += !late.empty();
      const int pairs = 1 + rng() % (3 * experts);
      std::vector<int32_t> ids(pairs);
      std::vector<bool> used(experts);
      for (auto& e : ids) used[e = rng() % experts] = true;
      bool hit_at_a_head = false;
      for (int c = 0; c < kClasses; ++c) {
        const int s = a.head[c];
        const int k = s < 0 ? -1 : a.key_of[s];
        hit_at_a_head |= k >= 0 && k / experts == layer && used[k % experts] &&
                         GetState(a.ready[s]) == kReady;
      }
      with_hit_at_a_head += hit_at_a_head;
      const uint64_t evictions = a.control->evictions;
      const uint64_t hits = a.control->bank_hits;
      int held = 0;
      for (int e = 0; e < experts; ++e) {
        const int s = a.slot_of[layer * experts + e];
        held += used[e] && s >= 0 && GetState(a.ready[s]) == kReady;
      }
      std::fill_n(a.wave_tables, tables * experts, -1);
      std::fill_n(b.wave_tables, tables * experts, -1);
      const int waves =
          PlanBankWithVictim(a, layer, ids.data(), pairs, a.wave_tables);
      ASSERT_EQ(PlanBank(b, layer, ids.data(), pairs, b.wave_tables), waves);
      ASSERT_TRUE(same());
      if (waves < 0) {
        ++failed;
        break;  // The pool is not used any more.
      }
      multi_wave += waves > 1;
      evicting += a.control->evictions > evictions;
      giving_up_hits +=
          a.control->bank_hits - hits < static_cast<uint64_t>(held);
      for (int w = 0; w < waves; ++w) {
        if (w > 0) {
          PostBankWave(a, layer, w);
          PostBankWave(b, layer, w);
          ASSERT_TRUE(same());
        }
        // A wave has arrived before the layer goes on.
        for (int i = 0; i < a.control->fill_count; ++i) arrive(a.fills[i]);
        a.control->bank_fills += a.control->fill_count;
        b.control->bank_fills += b.control->fill_count;
      }
      // What an earlier plan left pending and the batch waited for is here.
      for (int e = 0; e < experts; ++e) {
        const int s = a.wave_tables[experts + e];
        if (s >= 0) arrive(Fill{layer * experts + e, s, a.ready[s]});
      }
      ASSERT_TRUE(same());
    }
  }
  // The fuzz saw what makes the two searches differ if either is wrong.
  EXPECT_GT(bank_plans, 30000);
  EXPECT_GT(multi_wave, 3000);
  EXPECT_GT(with_pending, 3000);
  EXPECT_GT(with_hit_at_a_head, 3000);
  EXPECT_GT(evicting, 3000);
  EXPECT_GT(giving_up_hits, 300);
  EXPECT_GT(failed, 3);
  EXPECT_EQ(wraps, 10);
}

// I7: a record that an earlier plan is still waiting for is waited for by the
// batch too, in wave 0 and without a second fill, and no pending slot is
// taken for a miss, in a pool that is full.
TEST(ClassLruTest, BankPlanWaitsForPendingReservationsAndNeverTakesThem) {
  Pool pool(2, 8, 6, 2);
  const View v = pool.v;
  ASSERT_TRUE(pool.Step({0, 1, 2, 3}, 1));
  const int32_t first = 3, second = 4;
  ASSERT_TRUE(Plan(v, 0, &first, 1, 1, pool.plan.data()));   // Stays pending.
  ASSERT_TRUE(Plan(v, 1, &second, 1, 1, pool.plan.data()));  // Stays pending.
  ASSERT_EQ(v.control->n_filled, 6);
  const int pending0 = v.slot_of[3], pending1 = v.slot_of[8 + 4];
  const uint64_t word0 = v.ready[pending0], word1 = v.ready[pending1];
  ASSERT_EQ(GetState(word0), kPending);
  ASSERT_EQ(GetState(word1), kPending);

  const int32_t batch[] = {5, 3, 6, 5, 3, 6, 6, 5, 3};
  std::fill_n(v.wave_tables, (1 + Waves(8, 2)) * 8, -1);
  ASSERT_EQ(PlanBank(v, 0, batch, 9, v.wave_tables), 1);
  const int32_t* hits = v.wave_tables;
  const int32_t* wave0 = v.wave_tables + 8;
  for (int e = 0; e < 8; ++e) EXPECT_EQ(hits[e], -1) << e;
  // Expert 3 is waited for where it is; 5 and 6 evict the two oldest ready
  // records, never a pending one.
  EXPECT_EQ(wave0[3], pending0);
  EXPECT_EQ(v.ready[pending0], word0);
  EXPECT_EQ(v.ready[pending1], word1);
  EXPECT_EQ(v.slot_of[8 + 4], pending1);
  EXPECT_EQ(wave0[5], 0);
  EXPECT_EQ(wave0[6], 1);
  EXPECT_EQ(v.slot_of[8 + 0], -1);
  EXPECT_EQ(v.slot_of[8 + 1], -1);
  EXPECT_EQ(v.slot_of[8 + 2], 2);
  ASSERT_EQ(v.control->fill_count, 2);
  EXPECT_EQ(v.fills[0].key, 5);
  EXPECT_EQ(v.fills[1].key, 6);
  EXPECT_EQ(v.control->bank_hits, 0);
  EXPECT_EQ(v.control->evictions, 2);
  EXPECT_EQ(v.control->n_filled, 6);
}

// A batch whose experts the pool already holds takes nothing and moves
// nothing; one that misses more than the bank takes two halves of it.
TEST(ClassLruTest, BankPlanReusesHitsAndAlternatesHalves) {
  Pool pool(1, 8, 12, 4);
  const View v = pool.v;
  ASSERT_TRUE(pool.Step({1, 2, 3}));
  const std::vector<int32_t> links(v.next, v.next + 12);
  const int tables = 1 + Waves(8, 4);
  ASSERT_EQ(tables, 5);
  const auto table = [&](int i) {
    return std::vector<int32_t>(v.wave_tables + i * 8,
                                v.wave_tables + (i + 1) * 8);
  };

  // All hits: one empty wave, no fill, and no list or frequency change.
  const int32_t held[] = {3, 1, 2, 2, 1, 3, 3, 3, 1};
  std::fill_n(v.wave_tables, tables * 8, -1);
  ASSERT_EQ(PlanBank(v, 0, held, 9, v.wave_tables), 1);
  EXPECT_THAT(table(0), ElementsAre(-1, 0, 1, 2, -1, -1, -1, -1));
  for (int i = 1; i < tables; ++i) EXPECT_EQ(table(i), std::vector<int32_t>(8, -1));
  EXPECT_EQ(v.control->fill_count, 0);
  EXPECT_EQ(v.control->bank_hits, 3);
  EXPECT_EQ(v.control->bank_fills, 0);
  EXPECT_EQ(std::vector<int32_t>(v.next, v.next + 12), links);
  EXPECT_EQ(v.clock[0], 1);
  EXPECT_EQ(v.crf[1], 1);

  // Seven misses in a bank of four: waves of two, in slots 1, 2 and 3, 4 in
  // turn (empty slots, taken in order), and the hit stays out of them.
  const int32_t wide[] = {0, 1, 4, 5, 6, 7, 2, 3, 7};
  // Experts 2 and 3 leave the pool first, so that they miss.
  ASSERT_TRUE(pool.Step({1}));
  DetachRange(v, 1, 3);
  AttachRange(v, 1, 3);
  std::fill_n(v.wave_tables, tables * 8, -1);
  Fill host[8];
  ASSERT_EQ(PlanBank(v, 0, wide, 9, v.wave_tables), 4);
  EXPECT_EQ(v.control->bank_hits, 4);
  EXPECT_THAT(table(0), ElementsAre(-1, 0, -1, -1, -1, -1, -1, -1));
  const std::vector<int32_t> first = table(1), second = table(2);
  // The misses in expert order: 0, 2 | 3, 4 | 5, 6 | 7.
  EXPECT_THAT(first, ElementsAre(1, -1, 2, -1, -1, -1, -1, -1));
  EXPECT_THAT(second, ElementsAre(-1, -1, -1, 3, 4, -1, -1, -1));
  EXPECT_THAT(table(3), ElementsAre(-1, -1, -1, -1, -1, 1, 2, -1));
  EXPECT_THAT(table(4), ElementsAre(-1, -1, -1, -1, -1, -1, -1, 3));
  ASSERT_EQ(SendBankFills(v, host), 2);
  EXPECT_EQ(host[0].key, 0);
  EXPECT_EQ(host[0].slot, 1);
  EXPECT_EQ(host[1].key, 2);
  EXPECT_EQ(host[1].slot, 2);
  // Wave 1 was keyed by the plan: its post changes no key and no sequence.
  const uint32_t seq = v.control->seq;
  for (int i = 0; i < 2; ++i) v.ready[host[i].slot] = Published(host[i].ready_word);
  PostBankWave(v, 0, 1);
  EXPECT_EQ(v.control->seq, seq);
  ASSERT_EQ(SendBankFills(v, host), 2);
  EXPECT_EQ(host[0].key, 3);
  EXPECT_EQ(host[0].slot, 3);
  EXPECT_EQ(host[1].key, 4);
  EXPECT_EQ(host[1].slot, 4);
  // Wave 2 evicts wave 0 from its slots, with fresh sequences.
  for (int i = 0; i < 2; ++i) v.ready[host[i].slot] = Published(host[i].ready_word);
  PostBankWave(v, 0, 2);
  EXPECT_EQ(v.control->seq, seq + 2);
  ASSERT_EQ(SendBankFills(v, host), 2);
  EXPECT_EQ(host[0].key, 5);
  EXPECT_EQ(host[0].slot, 1);
  EXPECT_EQ(v.slot_of[0], -1);
  EXPECT_EQ(v.slot_of[2], -1);
  EXPECT_EQ(v.slot_of[5], 1);
  EXPECT_EQ(v.control->bank_fills, 6);
  // A failed pool posts nothing more and empties the wave's table.
  v.control->device_status = kProtocol;
  PostBankWave(v, 0, 3);
  EXPECT_EQ(v.control->fill_count, 0);
  EXPECT_EQ(table(4), std::vector<int32_t>(8, -1));
  EXPECT_EQ(SendBankFills(v, host), 0);
}

// Bad routes and a bank of one slot for a layer of several experts fail.
TEST(ClassLruTest, BankPlanRejectsBadRoutesAndAOneSlotBank) {
  Pool pool(1, 8, 12, 4);
  const View v = pool.v;
  std::fill_n(v.wave_tables, 5 * 8, -1);
  const int32_t bad[] = {1, 8}, negative[] = {-1}, good[] = {1, 2, 3};
  EXPECT_EQ(PlanBank(v, 0, bad, 2, v.wave_tables), -1);
  EXPECT_EQ(PlanBank(v, 0, negative, 1, v.wave_tables), -1);
  EXPECT_EQ(PlanBank(v, 1, good, 3, v.wave_tables), -1);
  EXPECT_EQ(PlanBank(v, 0, good, 0, v.wave_tables), -1);
  Pool narrow(1, 8, 12, 1);
  std::fill_n(narrow.v.wave_tables, 9 * 8, -1);
  EXPECT_EQ(PlanBank(narrow.v, 0, good, 1, narrow.v.wave_tables), 1);
  narrow.Complete();
  std::fill_n(narrow.v.wave_tables, 9 * 8, -1);
  EXPECT_EQ(PlanBank(narrow.v, 0, good, 3, narrow.v.wave_tables), -1);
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
