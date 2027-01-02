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

#include "litert/vendors/nvidia/compiler/moe_placement.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

TEST(MoePlacementTest, AllFitOnDevice) {
  const MoePlacementBudget budget{
      /*free_bytes=*/16 * kGiB,
      /*total_bytes=*/24 * kGiB,
      /*headroom_bytes=*/512 * kMiB,
      /*need_after_bytes=*/0,
  };
  const std::vector<uint64_t> arenas(4, 256 * kMiB);
  uint64_t free_after = 0;
  const std::vector<uint8_t> plan =
      PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
  EXPECT_EQ(plan, (std::vector<uint8_t>{1, 1, 1, 1}));
  EXPECT_EQ(free_after, 15 * kGiB);
}

TEST(MoePlacementTest, NoneFitOnDevice) {
  const MoePlacementBudget budget{
      /*free_bytes=*/600 * kMiB,
      /*total_bytes=*/16 * kGiB,
      /*headroom_bytes=*/512 * kMiB,
      /*need_after_bytes=*/0,
  };
  const std::vector<uint64_t> arenas(3, 100 * kMiB);
  uint64_t free_after = 0;
  const std::vector<uint8_t> plan =
      PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
  EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0, 0}));
  EXPECT_EQ(free_after, 600 * kMiB);
}

TEST(MoePlacementTest, FirstKOfNEqualArenasAtExactBoundaryAndOneByteLess) {
  constexpr uint64_t kArena = 300 * kMiB;
  constexpr uint64_t kReserve = 512 * kMiB;
  constexpr int kTotalArenas = 6;
  const std::vector<uint64_t> arenas(kTotalArenas, kArena);

  for (int k = 1; k <= kTotalArenas; ++k) {
    // Exact boundary: free == k * A + reserve -> first k on device.
    {
      const MoePlacementBudget budget{
          /*free_bytes=*/static_cast<uint64_t>(k) * kArena + kReserve,
          /*total_bytes=*/16 * kGiB,
          /*headroom_bytes=*/kReserve,
          /*need_after_bytes=*/0,
      };
      uint64_t free_after = 0;
      const std::vector<uint8_t> plan = PlanMoePlacement(
          budget, MoePlacementForce::kNone, arenas, &free_after);
      std::vector<uint8_t> expected(kTotalArenas, 0);
      for (int i = 0; i < k; ++i) expected[i] = 1;
      EXPECT_EQ(plan, expected) << "exact boundary k=" << k;
      EXPECT_EQ(free_after, kReserve) << "exact boundary k=" << k;
    }
    // One byte under: free == k * A + reserve - 1 -> first k - 1 on device.
    {
      const MoePlacementBudget budget{
          /*free_bytes=*/static_cast<uint64_t>(k) * kArena + kReserve - 1,
          /*total_bytes=*/16 * kGiB,
          /*headroom_bytes=*/kReserve,
          /*need_after_bytes=*/0,
      };
      uint64_t free_after = 0;
      const std::vector<uint8_t> plan = PlanMoePlacement(
          budget, MoePlacementForce::kNone, arenas, &free_after);
      std::vector<uint8_t> expected(kTotalArenas, 0);
      for (int i = 0; i < k - 1; ++i) expected[i] = 1;
      EXPECT_EQ(plan, expected) << "one byte under k=" << k;
      EXPECT_EQ(free_after, kArena + kReserve - 1) << "one byte under k=" << k;
    }
  }
}

TEST(MoePlacementTest, UnequalSizesFollowGreedyLoadOrder) {
  // Arena 0 (300 MiB) does not fit (250 < 300 + 100), arena 1 (100 MiB) fits
  // (250 >= 200, leaving 150), arena 2 (200 MiB) does not fit (150 < 300),
  // arena 3 (50 MiB) fits (150 >= 150, leaving 100).
  const MoePlacementBudget budget{
      /*free_bytes=*/250 * kMiB,
      /*total_bytes=*/16 * kGiB,
      /*headroom_bytes=*/100 * kMiB,
      /*need_after_bytes=*/0,
  };
  const std::vector<uint64_t> arenas = {
      300 * kMiB,
      100 * kMiB,
      200 * kMiB,
      50 * kMiB,
  };
  uint64_t free_after = 0;
  const std::vector<uint8_t> plan =
      PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
  EXPECT_EQ(plan, (std::vector<uint8_t>{0, 1, 0, 1}));
  EXPECT_EQ(free_after, 100 * kMiB);
}

TEST(MoePlacementTest, ForcedHostAndForcedDevice) {
  const std::vector<uint64_t> arenas = {256 * kMiB, 256 * kMiB, 256 * kMiB};

  // Forced host puts nothing on device even when everything fits.
  {
    const MoePlacementBudget budget{16 * kGiB, 24 * kGiB, 512 * kMiB, 0};
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kHost, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0, 0}));
    EXPECT_EQ(free_after, 16 * kGiB);
  }

  // Forced device puts everything on device and subtracts normally when free
  // covers the sum.
  {
    const MoePlacementBudget budget{1 * kGiB, 16 * kGiB, 2 * kGiB, 0};
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan = PlanMoePlacement(
        budget, MoePlacementForce::kDevice, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{1, 1, 1}));
    EXPECT_EQ(free_after, 256 * kMiB);
  }

  // Forced device saturates free_after at 0 when arenas exceed free_bytes.
  {
    const MoePlacementBudget budget{500 * kMiB, 16 * kGiB, 512 * kMiB, 0};
    uint64_t free_after = 12345;
    const std::vector<uint8_t> plan = PlanMoePlacement(
        budget, MoePlacementForce::kDevice, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{1, 1, 1}));
    EXPECT_EQ(free_after, 0u);
  }
}

TEST(MoePlacementTest, NeedAfterMovesCeilDeficitLayers) {
  constexpr uint64_t kArena = 200 * kMiB;
  constexpr uint64_t kHeadroom = 512 * kMiB;
  constexpr uint64_t kSpare = 100 * kMiB;
  constexpr int kLayers = 8;
  const std::vector<uint64_t> arenas(kLayers, kArena);
  const uint64_t free_bytes = kLayers * kArena + kHeadroom + kSpare;

  struct Case {
    uint64_t deficit;
    int expected_host;
  };
  const Case cases[] = {
      {0, 0},
      {1, 1},
      {kArena - 1, 1},
      {kArena, 1},
      {kArena + 1, 2},
      {3 * kArena, 3},
      {3 * kArena + 1, 4},
      {kLayers * kArena, kLayers},
      {kLayers * kArena + 10 * kGiB, kLayers},
  };
  for (const Case& c : cases) {
    const MoePlacementBudget budget{
        free_bytes,
        /*total_bytes=*/16 * kGiB,
        kHeadroom,
        /*need_after_bytes=*/kSpare + c.deficit,
    };
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
    const int expected_device = kLayers - c.expected_host;
    std::vector<uint8_t> expected(kLayers, 0);
    for (int i = 0; i < expected_device; ++i) expected[i] = 1;
    EXPECT_EQ(plan, expected) << "deficit=" << c.deficit;
    EXPECT_EQ(free_after,
              free_bytes - static_cast<uint64_t>(expected_device) * kArena)
        << "deficit=" << c.deficit;
  }
}

TEST(MoePlacementTest, SaturationAndOverflowGuards) {
  const std::vector<uint64_t> arenas = {100 * kMiB, 100 * kMiB};

  // Headroom = UINT64_MAX places nothing (no wrap in arena + reserve).
  {
    const MoePlacementBudget budget{16 * kGiB, 24 * kGiB, kMaxU64, 0};
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(free_after, 16 * kGiB);
    EXPECT_EQ(MoePlacementReserveBytes(budget), kMaxU64);
  }

  // Headroom + need_after exceeding UINT64_MAX rejects even a 0-byte arena
  // when free_bytes == UINT64_MAX.
  {
    const MoePlacementBudget budget{kMaxU64, kMaxU64, kMaxU64 - 10, 100};
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, {0, 1});
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(MoePlacementReserveBytes(budget), kMaxU64);
  }

  // Exact UINT64_MAX boundary: free == headroom == UINT64_MAX fits 0, not 1.
  {
    const MoePlacementBudget budget{kMaxU64, kMaxU64, kMaxU64, 0};
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, {1, 0});
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 1}));
  }

  // Huge arena size does not wrap arena + reserve.
  {
    const MoePlacementBudget budget{16 * kGiB, 24 * kGiB, 512 * kMiB, 0};
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, {kMaxU64});
    EXPECT_EQ(plan, (std::vector<uint8_t>{0}));
  }

  // Helpers: saturating add and MiB-to-bytes conversion.
  EXPECT_EQ(MoePlacementSatAdd(10, 20), 30u);
  EXPECT_EQ(MoePlacementSatAdd(kMaxU64 - 5, 5), kMaxU64);
  EXPECT_EQ(MoePlacementSatAdd(kMaxU64 - 5, 6), kMaxU64);

  EXPECT_EQ(MoePlacementMbToBytes(std::numeric_limits<int64_t>::min()), 0u);
  EXPECT_EQ(MoePlacementMbToBytes(-1), 0u);
  EXPECT_EQ(MoePlacementMbToBytes(0), 0u);
  EXPECT_EQ(MoePlacementMbToBytes(512), 512 * kMiB);
  EXPECT_EQ(MoePlacementMbToBytes(1048576), uint64_t{1} << 40);
  constexpr int64_t kMaxExactMb = static_cast<int64_t>(kMaxU64 >> 20);
  EXPECT_EQ(MoePlacementMbToBytes(kMaxExactMb),
            static_cast<uint64_t>(kMaxExactMb) << 20);
  EXPECT_EQ(MoePlacementMbToBytes(kMaxExactMb + 1), kMaxU64);
  EXPECT_EQ(MoePlacementMbToBytes(std::numeric_limits<int64_t>::max()),
            kMaxU64);

  EXPECT_EQ(ParseMoePlacementForce(nullptr), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce(""), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce("auto"), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce("HOST"), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce("host"), MoePlacementForce::kHost);
  EXPECT_EQ(ParseMoePlacementForce("device"), MoePlacementForce::kDevice);
}

TEST(MoePlacementTest, EmptyArenasAndNullFreeAfter) {
  const MoePlacementBudget budget{8 * kGiB, 16 * kGiB, 512 * kMiB, 0};
  uint64_t free_after = 0;
  EXPECT_TRUE(
      PlanMoePlacement(budget, MoePlacementForce::kNone, {}, &free_after)
          .empty());
  EXPECT_EQ(free_after, 8 * kGiB);

  EXPECT_EQ(PlanMoePlacement(budget, MoePlacementForce::kNone, {kGiB}, nullptr),
            (std::vector<uint8_t>{1}));
  EXPECT_EQ(PlanMoePlacement(budget, MoePlacementForce::kHost, {kGiB}, nullptr),
            (std::vector<uint8_t>{0}));
  EXPECT_EQ(
      PlanMoePlacement(budget, MoePlacementForce::kDevice, {kGiB}, nullptr),
      (std::vector<uint8_t>{1}));
}

// Brute-force 2^N reference oracle for PlanMoePlacementV2 (N <= 14 unpinned).
MoePlacementResult BruteForcePlanV2(const MoePlacementBudgetV2& budget,
                                    const std::vector<MoeArenaCost>& arenas) {
  const size_t n = arenas.size();
  const uint64_t reserve =
      std::max(budget.headroom_bytes, budget.post_alloc_bytes);
  std::vector<uint8_t> pinned_only(n, 0);
  std::vector<size_t> unpinned;
  for (size_t i = 0; i < n; ++i) {
    if (arenas[i].pinned_device != 0) {
      pinned_only[i] = 1;
    } else {
      unpinned.push_back(i);
    }
  }

  auto eval = [&](const std::vector<uint8_t>& mask, uint64_t* dev_out,
                  uint64_t* stage_out, uint64_t* cost_out, size_t* hosted_out) {
    uint64_t dev = 0;
    uint64_t stage = 0;
    uint64_t max_pf = 0;
    uint64_t cost = 0;
    size_t hosted = 0;
    for (size_t i = 0; i < n; ++i) {
      if (mask[i] != 0) {
        if (arenas[i].pinned_device == 0) {
          dev +=
              MoePlacementRoundUp(arenas[i].device_bytes, budget.granule_bytes);
        }
      } else {
        ++hosted;
        cost += arenas[i].host_cost;
        stage += MoePlacementRoundUp(arenas[i].host_stage_bytes,
                                     budget.granule_bytes);
        max_pf =
            std::max(max_pf, MoePlacementRoundUp(arenas[i].host_prefetch_bytes,
                                                 budget.granule_bytes));
      }
    }
    *dev_out = dev;
    *stage_out = stage + max_pf;
    *cost_out = cost;
    *hosted_out = hosted;
  };

  auto build = [&](std::vector<uint8_t> mask) {
    MoePlacementResult r;
    size_t hosted = 0;
    eval(mask, &r.device_bytes, &r.stage_bytes, &r.host_cost, &hosted);
    const uint64_t avail = budget.free_bytes + budget.slack_bytes;
    const uint64_t used = r.device_bytes + r.stage_bytes;
    r.free_after = avail >= used ? avail - used : 0;
    r.on_device = std::move(mask);
    r.exact = true;
    return r;
  };

  if (budget.free_bytes + budget.slack_bytes < reserve) {
    return build(pinned_only);
  }
  const uint64_t cap = budget.free_bytes + budget.slack_bytes - reserve;

  bool found = false;
  uint64_t best_cost = kMaxU64;
  size_t best_hosted = n + 1;
  std::vector<uint8_t> best_mask = pinned_only;

  const size_t m = unpinned.size();
  const uint64_t limit = uint64_t{1} << m;
  std::vector<uint8_t> cand(n, 0);
  for (uint64_t bits = 0; bits < limit; ++bits) {
    cand = pinned_only;
    for (size_t j = 0; j < m; ++j) {
      if ((bits & (uint64_t{1} << j)) != 0) {
        cand[unpinned[j]] = 1;
      }
    }
    uint64_t dev = 0, stage = 0, cost = 0;
    size_t hosted = 0;
    eval(cand, &dev, &stage, &cost, &hosted);
    if (dev + stage > cap) continue;
    bool better = false;
    if (!found || cost < best_cost ||
        (cost == best_cost && hosted < best_hosted)) {
      better = true;
    } else if (cost == best_cost && hosted == best_hosted) {
      for (size_t i = 0; i < n; ++i) {
        if (cand[i] != best_mask[i]) {
          better = cand[i] > best_mask[i];
          break;
        }
      }
    }
    if (better) {
      found = true;
      best_cost = cost;
      best_hosted = hosted;
      best_mask = cand;
    }
  }
  return build(best_mask);
}

TEST(MoePlacementTest, V2MatchesBruteForce) {
  std::mt19937 rng(20260410);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 1 + static_cast<int>(rng() % 14);
    const int num_classes = 1 + static_cast<int>(rng() % 5);  // <= 6 classes
    std::vector<MoeArenaCost> proto(num_classes);
    for (int c = 0; c < num_classes; ++c) {
      const uint64_t dev =
          (10 + (rng() % 60)) * kMiB + (rng() % 3) * 512 * 1024;
      const uint64_t cost = (10 + (rng() % 80)) * kMiB;
      const uint64_t stage = (rng() % 6) * kMiB + (rng() % 2) * 512 * 1024;
      const uint64_t pf = (rng() % 2 == 0) ? dev : (dev / 2);
      proto[c] = MoeArenaCost{dev, cost, stage, pf, /*pinned_device=*/0};
    }

    std::vector<MoeArenaCost> arenas(n);
    uint64_t total_dev = 0;
    for (int i = 0; i < n; ++i) {
      arenas[i] = proto[rng() % num_classes];
      if (trial % 5 == 0 && (rng() % 4 == 0)) {
        arenas[i].pinned_device = 1;
      }
      total_dev += arenas[i].device_bytes;
    }

    const uint64_t granule = (trial % 3 == 0) ? 2 * kMiB : 0;
    const uint64_t headroom = (rng() % 40) * kMiB;
    const uint64_t post_alloc = (rng() % 50) * kMiB;
    const uint64_t slack = (trial % 4 == 0) ? (rng() % 40) * kMiB : 0;
    // Sweep from below-zero capacity through partial fit to full fit.
    const uint64_t free_bytes =
        (trial % 10 == 0)
            ? (rng() % (std::max(headroom, post_alloc) + 1))
            : (rng() %
               (total_dev + std::max(headroom, post_alloc) + 32 * kMiB));

    const MoePlacementBudgetV2 budget{free_bytes, headroom, post_alloc, slack,
                                      granule};
    const MoePlacementResult got =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    const MoePlacementResult ref = BruteForcePlanV2(budget, arenas);

    ASSERT_TRUE(got.exact) << "trial=" << trial;
    EXPECT_EQ(got.on_device, ref.on_device) << "trial=" << trial;
    EXPECT_EQ(got.device_bytes, ref.device_bytes) << "trial=" << trial;
    EXPECT_EQ(got.stage_bytes, ref.stage_bytes) << "trial=" << trial;
    EXPECT_EQ(got.host_cost, ref.host_cost) << "trial=" << trial;
    EXPECT_EQ(got.free_after, ref.free_after) << "trial=" << trial;
  }
}

TEST(MoePlacementTest, V2WorkloadSweep) {
  constexpr uint64_t kGranule = 2 * kMiB;
  constexpr uint64_t kInt4Bytes = 409 * kMiB + 512 * 1024;  // 409.5 MiB
  constexpr uint64_t kInt2Bytes = 217 * kMiB + 512 * 1024;  // 217.5 MiB
  constexpr uint64_t kInt4Stage = 13 * kMiB + 128 * 1024;
  constexpr uint64_t kInt2Stage = 6 * kMiB + 900 * 1024;

  // 23 INT4 + 17 INT2 arenas (interleaved as in a mixed-precision model).
  auto build_workload = [&](bool native_int2_host) {
    std::vector<MoeArenaCost> arenas;
    arenas.reserve(40);
    int int4_left = 23;
    int int2_left = 17;
    while (int4_left > 0 || int2_left > 0) {
      if (int4_left > 0) {
        arenas.push_back(
            MoeArenaCost{kInt4Bytes, kInt4Bytes, kInt4Stage, kInt4Bytes, 0});
        --int4_left;
      }
      if (int2_left > 0) {
        if (native_int2_host) {
          arenas.push_back(
              MoeArenaCost{kInt2Bytes, kInt2Bytes, kInt2Stage, kInt2Bytes, 0});
        } else {
          // Widened INT2 on host doubles bus traffic and prefetch buffer.
          arenas.push_back(
              MoeArenaCost{kInt2Bytes, kInt4Bytes, kInt4Stage, kInt4Bytes, 0});
        }
        --int2_left;
      }
    }
    return arenas;
  };

  // Native INT2 on host: total device bytes (rounded to 2 MiB) =
  // 23 * 410 + 17 * 218 = 9430 + 3706 = 13136 MiB.
  const std::vector<MoeArenaCost> native_arenas = build_workload(true);
  uint64_t prev_cost = kMaxU64;
  for (uint64_t cap_mb = 0; cap_mb <= 14500; cap_mb += 250) {
    const MoePlacementBudgetV2 budget{cap_mb * kMiB, 0, 0, 0, kGranule};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, native_arenas);
    ASSERT_TRUE(res.exact) << "cap_mb=" << cap_mb;
    EXPECT_LE(res.host_cost, prev_cost) << "cap_mb=" << cap_mb;
    prev_cost = res.host_cost;
    if (cap_mb >= 13136) {
      EXPECT_EQ(res.host_cost, 0u) << "cap_mb=" << cap_mb;
      EXPECT_EQ(res.stage_bytes, 0u) << "cap_mb=" << cap_mb;
      EXPECT_EQ(res.device_bytes, 13136 * kMiB) << "cap_mb=" << cap_mb;
    } else if (cap_mb >= 1000) {
      EXPECT_LE(res.device_bytes + res.stage_bytes, cap_mb * kMiB)
          << "cap_mb=" << cap_mb;
    }
  }

  // Small deficit with native INT2 on host: INT2-only host set wins because
  // its shared prefetch buffer is 218 MiB instead of 410 MiB.
  {
    const MoePlacementBudgetV2 budget{12800 * kMiB, 0, 0, 0, kGranule};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, native_arenas);
    ASSERT_TRUE(res.exact);
    EXPECT_LE(res.device_bytes + res.stage_bytes, 12800 * kMiB);
    int hosted_int4 = 0;
    int hosted_int2 = 0;
    for (size_t i = 0; i < native_arenas.size(); ++i) {
      if (res.on_device[i] == 0) {
        if (native_arenas[i].device_bytes == kInt4Bytes) {
          ++hosted_int4;
        } else {
          ++hosted_int2;
        }
      }
    }
    EXPECT_EQ(hosted_int4, 0);
    EXPECT_GE(hosted_int2, 2);
  }

  // Widened INT2 on host: INT4 arenas go to host first (same 409.5 MiB bus
  // cost while freeing 410 MiB vs 218 MiB on device).
  {
    const std::vector<MoeArenaCost> widened_arenas = build_workload(false);
    const MoePlacementBudgetV2 budget{12000 * kMiB, 0, 0, 0, kGranule};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, widened_arenas);
    ASSERT_TRUE(res.exact);
    EXPECT_LE(res.device_bytes + res.stage_bytes, 12000 * kMiB);
    int hosted_int4 = 0;
    int hosted_int2 = 0;
    for (size_t i = 0; i < widened_arenas.size(); ++i) {
      if (res.on_device[i] == 0) {
        if (widened_arenas[i].device_bytes == kInt4Bytes) {
          ++hosted_int4;
        } else {
          ++hosted_int2;
        }
      }
    }
    EXPECT_GT(hosted_int4, 0);
    EXPECT_EQ(hosted_int2, 0);
  }
}

TEST(MoePlacementTest, V2CostAware) {
  // 1. Same device size, different host cost: keeps higher host_cost on device.
  {
    const std::vector<MoeArenaCost> arenas = {
        {200 * kMiB, 100 * kMiB, 0, 0, 0},
        {200 * kMiB, 500 * kMiB, 0, 0, 0},
        {200 * kMiB, 300 * kMiB, 0, 0, 0},
    };
    const MoePlacementBudgetV2 budget{400 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 1, 1}));
    EXPECT_EQ(res.host_cost, 100 * kMiB);
  }

  // 2. Tied host_cost: prefers fewer hosted arenas.
  {
    const std::vector<MoeArenaCost> arenas = {
        {100 * kMiB, 50 * kMiB, 0, 0, 0},
        {100 * kMiB, 50 * kMiB, 0, 0, 0},
        {200 * kMiB, 100 * kMiB, 0, 0, 0},
    };
    // Capacity 200 MiB: hosting {0, 1} costs 100 MiB (2 hosted); hosting {2}
    // costs 100 MiB (1 hosted) -> {0, 1} on device, {2} hosted wins.
    const MoePlacementBudgetV2 budget{200 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0}));
    EXPECT_EQ(res.host_cost, 100 * kMiB);
  }

  // 3. Tied host_cost and hosted_count within a class: earliest stay on device.
  {
    const std::vector<MoeArenaCost> arenas(5,
                                           {100 * kMiB, 100 * kMiB, 0, 0, 0});
    const MoePlacementBudgetV2 budget{300 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 0, 0}));
  }

  // 4. Greedy fallback (> 6 classes): sets exact = false and prioritizes
  // highest host_cost / device_bytes ratio.
  {
    std::vector<MoeArenaCost> arenas;
    for (int i = 0; i < 8; ++i) {
      arenas.push_back(MoeArenaCost{
          100 * kMiB, static_cast<uint64_t>(i + 1) * 50 * kMiB, 0, 0, 0});
    }
    const MoePlacementBudgetV2 budget{300 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_FALSE(res.exact);
    // Top 3 ratios are indices 7, 6, 5.
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 0, 0, 0, 0, 1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 300 * kMiB);
    EXPECT_EQ(res.host_cost, (50 + 100 + 150 + 200 + 250) * kMiB);
  }

  // 5. Greedy fallback (> 2^20 combinations with <= 6 classes): 6 classes of
  // 10 arenas each => 11^6 = 1,771,561 > 2^20.
  {
    std::vector<MoeArenaCost> arenas;
    for (int c = 0; c < 6; ++c) {
      for (int i = 0; i < 10; ++i) {
        arenas.push_back(MoeArenaCost{
            100 * kMiB, static_cast<uint64_t>(c + 1) * 100 * kMiB, 0, 0, 0});
      }
    }
    const MoePlacementBudgetV2 budget{1500 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_FALSE(res.exact);
    EXPECT_LE(res.device_bytes + res.stage_bytes, 1500 * kMiB);
    // Class 5 (all 10) and 5 arenas of Class 4 should stay on device.
    int device_count = 0;
    for (uint8_t v : res.on_device) device_count += v;
    EXPECT_EQ(device_count, 15);
  }
}

TEST(MoePlacementTest, V2SharedBuffer) {
  // Four identical 400 MiB arenas with 12 MiB decode stage and 400 MiB shared
  // prefill prefetch buffer.
  // - 0 hosted: 1600 MiB
  // - 1 hosted: 1200 + 12 + 400 = 1612 MiB (worse than 0 hosted!)
  // - 2 hosted: 800 + 24 + 400 = 1224 MiB
  // So 1 hosted arena plus a buffer of its size is never chosen.
  const std::vector<MoeArenaCost> arenas(
      4, {400 * kMiB, 400 * kMiB, 12 * kMiB, 400 * kMiB, 0});

  // Capacity 1600 MiB -> all 4 on device.
  {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{1600 * kMiB, 0, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.stage_bytes, 0u);
  }

  // Capacity 1599 MiB -> 1 hosted (1612 MiB) is infeasible; jumps straight to 2
  // hosted sharing one 400 MiB prefetch buffer (total 1224 MiB).
  {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{1599 * kMiB, 0, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 800 * kMiB);
    EXPECT_EQ(res.stage_bytes, 424 * kMiB);  // 2 * 12 + max(400, 400)
    EXPECT_EQ(res.host_cost, 800 * kMiB);
    EXPECT_EQ(res.free_after, (1599 - 1224) * kMiB);
  }

  // Mixed prefetch sizes: hosting two 200 MiB arenas (shared buffer 200 MiB)
  // beats hosting one 400 MiB arena (buffer 400 MiB, infeasible anyway) or
  // mixing one 400 + one 200 (buffer 400 MiB).
  {
    const std::vector<MoeArenaCost> mixed = {
        {400 * kMiB, 400 * kMiB, 10 * kMiB, 400 * kMiB, 0},
        {400 * kMiB, 400 * kMiB, 10 * kMiB, 400 * kMiB, 0},
        {200 * kMiB, 200 * kMiB, 5 * kMiB, 200 * kMiB, 0},
        {200 * kMiB, 200 * kMiB, 5 * kMiB, 200 * kMiB, 0},
    };
    // All on device = 1200 MiB. With C = 1050 MiB:
    // Hosting {2, 3}: dev=800, stage=10+200=210, total=1010 <= 1050, cost=400.
    // Hosting {0, 2}: dev=600, stage=15+400=415, total=1015 <= 1050, cost=600.
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{1050 * kMiB, 0, 0, 0, 0},
                           MoePlacementForce::kNone, mixed);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 800 * kMiB);
    EXPECT_EQ(res.stage_bytes, 210 * kMiB);
    EXPECT_EQ(res.host_cost, 400 * kMiB);
  }
}

TEST(MoePlacementTest, V2GranuleAndSaturation) {
  // Granule rounding: 0 stays 0; exact multiples unchanged; +1 rounds up.
  EXPECT_EQ(MoePlacementRoundUp(0, 2 * kMiB), 0u);
  EXPECT_EQ(MoePlacementRoundUp(2 * kMiB, 2 * kMiB), 2 * kMiB);
  EXPECT_EQ(MoePlacementRoundUp(2 * kMiB + 1, 2 * kMiB), 4 * kMiB);
  EXPECT_EQ(MoePlacementRoundUp(409 * kMiB + 512 * 1024, 2 * kMiB), 410 * kMiB);
  EXPECT_EQ(MoePlacementRoundUp(12345, 0), 12345u);
  EXPECT_EQ(MoePlacementRoundUp(kMaxU64, 2 * kMiB), kMaxU64);

  // Two 101 MiB arenas: exact fits in 202 MiB; with 2 MiB granule each rounds
  // to 102 MiB (sum 204 MiB), so only 1 fits in 202 MiB.
  {
    const std::vector<MoeArenaCost> arenas(2,
                                           {101 * kMiB, 101 * kMiB, 0, 0, 0});
    const MoePlacementResult exact_res = PlanMoePlacementV2(
        MoePlacementBudgetV2{202 * kMiB, 0, 0, 0, /*granule_bytes=*/0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(exact_res.on_device, (std::vector<uint8_t>{1, 1}));
    EXPECT_EQ(exact_res.device_bytes, 202 * kMiB);

    const MoePlacementResult gran_res = PlanMoePlacementV2(
        MoePlacementBudgetV2{202 * kMiB, 0, 0, 0, /*granule_bytes=*/2 * kMiB},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(gran_res.on_device, (std::vector<uint8_t>{1, 0}));
    EXPECT_EQ(gran_res.device_bytes, 102 * kMiB);
    EXPECT_EQ(gran_res.free_after, 100 * kMiB);
  }

  // Capacity uses max(headroom, post_alloc), not their sum.
  {
    const std::vector<MoeArenaCost> arenas = {
        {200 * kMiB, 200 * kMiB, 0, 0, 0}};
    // free=500, headroom=300, post_alloc=250 => C = 500 - max(300, 250) = 200.
    const MoePlacementResult r1 = PlanMoePlacementV2(
        MoePlacementBudgetV2{500 * kMiB, 300 * kMiB, 250 * kMiB, 0, 0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(r1.on_device, (std::vector<uint8_t>{1}));

    // free=500, headroom=250, post_alloc=301 => C = 500 - 301 = 199 < 200.
    const MoePlacementResult r2 = PlanMoePlacementV2(
        MoePlacementBudgetV2{500 * kMiB, 250 * kMiB, 301 * kMiB, 0, 0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(r2.on_device, (std::vector<uint8_t>{0}));
  }

  // Saturation and overflow guards:
  // 1. free < reserve (below zero) rejects even a 0-byte arena.
  {
    const std::vector<MoeArenaCost> arenas = {{0, 10, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{99, 100, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0}));
  }
  // 2. free == reserve (C == 0) fits a 0-byte arena, not a 1-byte arena.
  {
    const std::vector<MoeArenaCost> arenas = {{1, 10, 0, 0, 0},
                                              {0, 10, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{kMaxU64, kMaxU64, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 1}));
  }
  // 3. Two arenas whose sum overflows uint64_t do not both fit in UINT64_MAX.
  {
    const uint64_t over_half = (kMaxU64 / 2) + 100;
    const std::vector<MoeArenaCost> arenas = {{over_half, 100, 0, 0, 0},
                                              {over_half, 100, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{kMaxU64, 0, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 0}));
  }
  // 4. Huge free + slack with reserve == UINT64_MAX preserves slack cleanly.
  {
    const std::vector<MoeArenaCost> arenas = {{50, 100, 0, 0, 0}};
    const MoePlacementResult res = PlanMoePlacementV2(
        MoePlacementBudgetV2{kMaxU64, kMaxU64, 0, /*slack_bytes=*/50, 0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1}));
  }
  // 5. Huge arena near UINT64_MAX with granule rounding does not wrap to 0.
  {
    const std::vector<MoeArenaCost> arenas = {{kMaxU64 - 1, 100, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{kMaxU64, 0, 0, 0, 2 * kMiB},
                           MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0}));
  }
}

TEST(MoePlacementTest, V2ForcedAndEmpty) {
  // Empty arenas.
  for (MoePlacementForce force :
       {MoePlacementForce::kNone, MoePlacementForce::kHost,
        MoePlacementForce::kDevice}) {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{8 * kGiB, 512 * kMiB, 1 * kGiB,
                                                64 * kMiB, 2 * kMiB},
                           force, {});
    EXPECT_TRUE(res.on_device.empty());
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 8 * kGiB + 64 * kMiB);
    EXPECT_TRUE(res.exact);
  }

  const std::vector<MoeArenaCost> arenas = {
      {256 * kMiB, 256 * kMiB, 10 * kMiB, 256 * kMiB, 0},
      {256 * kMiB, 256 * kMiB, 10 * kMiB, 256 * kMiB, 0},
      {256 * kMiB, 256 * kMiB, 10 * kMiB, 256 * kMiB, 0},
  };

  // Forced host ignores ample VRAM.
  {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{16 * kGiB, 512 * kMiB, 0, 0, 0},
                           MoePlacementForce::kHost, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 0, 0}));
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.stage_bytes, 286 * kMiB);
    EXPECT_EQ(res.host_cost, 768 * kMiB);
    EXPECT_EQ(res.free_after, 16 * kGiB - 286 * kMiB);
  }

  // Forced device ignores insufficient VRAM and saturates free_after at 0.
  {
    const MoePlacementResult res = PlanMoePlacementV2(
        MoePlacementBudgetV2{500 * kMiB, 512 * kMiB, 1 * kGiB, 0, 0},
        MoePlacementForce::kDevice, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 768 * kMiB);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 0u);
  }

  // Pinned arenas stay on device even when capacity is strictly below zero.
  {
    std::vector<MoeArenaCost> with_pin = arenas;
    with_pin[0].pinned_device = 1;
    const MoePlacementResult res = PlanMoePlacementV2(
        MoePlacementBudgetV2{100 * kMiB, 512 * kMiB, 0, 0, 0},
        MoePlacementForce::kNone, with_pin);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.host_cost, 512 * kMiB);
  }
}

TEST(MoePlacementTest, PromotionOnlyMovesHostArenas) {
  constexpr uint64_t kGranule = 2 * kMiB;
  const std::vector<MoeArenaCost> arenas = {
      {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
       409 * kMiB + 512 * 1024, 0},
      {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
       409 * kMiB + 512 * 1024, 0},
      {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
       217 * kMiB + 512 * 1024, 0},
      {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
       217 * kMiB + 512 * 1024, 0},
  };
  // Initially arenas 0 and 2 are on device, arenas 1 and 3 are hosted.
  // Currently allocated for host arenas (rounded to 2 MiB):
  // stage(1)=14 MiB + stage(3)=8 MiB + max(prefetch(1)=410, prefetch(3)=218)
  // = 22 + 410 = 432 MiB.
  const std::vector<uint8_t> initial = {1, 0, 1, 0};

  // 1. Zero free VRAM and huge positive final_free: NEVER demotes 0 or 2.
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/0, /*final_free_bytes=*/static_cast<int64_t>(4 * kGiB),
        kGranule, initial, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, initial);
    EXPECT_EQ(res.device_bytes, 0u);
  }

  // 2. Reclaimed staging + shared prefetch buffer (432 MiB) lets BOTH hosted
  // arenas (410 + 218 = 628 MiB) promote with only 260 MiB free and +64 MiB
  // final_free (260 + 432 - 64 = 628 >= 628)!
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/260 * kMiB,
        /*final_free_bytes=*/static_cast<int64_t>(64 * kMiB), kGranule, initial,
        arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 628 * kMiB);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 64 * kMiB);
  }

  // 3. Partial promotion with 3 hosted arenas (1 INT4 + 2 INT2) + 1 pinned
  // device arena: currently allocated for host = 14 + 8 + 8 + 410 = 440 MiB.
  // Promoting all 3 needs 410 + 218 + 218 = 846 MiB; promoting only the INT4
  // drops the shared prefetch buffer from 410 to 218 MiB (needs 410 + 8 + 8 +
  // 218 = 644 MiB). With F = 270 MiB and +64 MiB final_free, capacity is
  // 270 + 440 - 64 = 646 MiB: only the INT4 promotes while the 2 INT2s stay
  // hosted and the already-on-device arena stays pinned!
  {
    const std::vector<MoeArenaCost> partial_arenas = {
        {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
         409 * kMiB + 512 * 1024, 0},
        {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
         409 * kMiB + 512 * 1024, 0},
        {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
         217 * kMiB + 512 * 1024, 0},
        {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
         217 * kMiB + 512 * 1024, 0},
    };
    const std::vector<uint8_t> partial_init = {1, 0, 0, 0};
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/270 * kMiB,
        /*final_free_bytes=*/static_cast<int64_t>(64 * kMiB), kGranule,
        partial_init, partial_arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 410 * kMiB);
    EXPECT_EQ(res.stage_bytes, 234 * kMiB);  // 8 + 8 + 218
    EXPECT_EQ(res.host_cost, 2 * (217 * kMiB + 512 * 1024));
    EXPECT_EQ(res.free_after, (270 + 440 - 644) * kMiB);
  }

  // 4. Negative final_free_bytes (-128 MiB, Windows default):
  // F = 100 MiB, released = 432 MiB, final_free = -128 MiB =>
  // capacity = 100 + 432 + 128 = 660 >= 628 -> promotes both 1 and 3!
  // Physical free_after = sat_sub(100 + 432, 628) = 0 (not inflated by 128).
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/100 * kMiB,
        /*final_free_bytes=*/-static_cast<int64_t>(128 * kMiB), kGranule,
        initial, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 628 * kMiB);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.free_after, 0u);
  }

  // 5. INT64_MIN final_free_bytes does not trigger signed overflow.
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/0, std::numeric_limits<int64_t>::min(), kGranule,
        initial, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.free_after, 0u);
  }

  // 6. All already on device and empty arenas are no-ops.
  {
    const std::vector<uint8_t> all_dev(4, 1);
    const MoePlacementResult res = PlanMoePromotion(
        512 * kMiB, static_cast<int64_t>(64 * kMiB), kGranule, all_dev, arenas);
    EXPECT_EQ(res.on_device, all_dev);
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 512 * kMiB);
  }
  {
    const MoePlacementResult res = PlanMoePromotion(
        512 * kMiB, static_cast<int64_t>(64 * kMiB), kGranule, {}, {});
    EXPECT_TRUE(res.on_device.empty());
    EXPECT_EQ(res.free_after, 512 * kMiB);
  }
}

TEST(MoePlacementTest, PrefillPassTrackerInvariants) {
  // 1. Deterministic two-pass trace: [0(dev), 1(host), 2(dev), 3(host),
  // 4(host)].
  {
    MoePrefillPassTracker tracker;
    EXPECT_FALSE(tracker.HasPending());

    // Pass 1 (learning): no prefetches, hosted arenas copy inline.
    const std::vector<std::pair<int32_t, bool>> pass = {
        {0, false}, {1, true}, {2, false}, {3, true}, {4, true},
    };
    for (const auto& [id, on_host] : pass) {
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
      EXPECT_EQ(s.arena_action, on_host ? MoePrefetchAction::kCopyInline
                                        : MoePrefetchAction::kNone);
      EXPECT_FALSE(s.join_stale);
      EXPECT_EQ(s.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());
    }

    // Pass 2 (learned): prefetches overlap device layers and join at consumers.
    {
      const MoePrefillStep s0 = tracker.OnEnqueue(0, false);
      EXPECT_EQ(s0.arena_action, MoePrefetchAction::kNone);
      EXPECT_FALSE(s0.join_stale);
      EXPECT_EQ(s0.prefetch_next, 1);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s1 = tracker.OnEnqueue(1, true);
      EXPECT_EQ(s1.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_FALSE(s1.join_stale);
      EXPECT_EQ(s1.prefetch_next, 3);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s2 = tracker.OnEnqueue(2, false);
      EXPECT_EQ(s2.arena_action, MoePrefetchAction::kNone);
      EXPECT_FALSE(s2.join_stale);
      EXPECT_EQ(s2.prefetch_next, -1);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s3 = tracker.OnEnqueue(3, true);
      EXPECT_EQ(s3.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_FALSE(s3.join_stale);
      EXPECT_EQ(s3.prefetch_next, 4);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s4 = tracker.OnEnqueue(4, true);
      EXPECT_EQ(s4.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_FALSE(s4.join_stale);
      EXPECT_EQ(s4.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());
    }

    // Pass 3 interrupted mid-pass: joins stale pending copy and relearns.
    {
      const MoePrefillStep s0 = tracker.OnEnqueue(0, false);
      EXPECT_EQ(s0.prefetch_next, 1);
      EXPECT_TRUE(tracker.HasPending());

      // Unexpected arena 3 (instead of 1): must join stale and copy inline.
      const MoePrefillStep bad = tracker.OnEnqueue(3, true);
      EXPECT_TRUE(bad.join_stale);
      EXPECT_EQ(bad.arena_action, MoePrefetchAction::kCopyInline);
      EXPECT_EQ(bad.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());

      // After a mid-pass deviation, prefetching and learning stay disabled for
      // the rest of the irregular pass until the pass-start anchor (0) arrives
      // again; one complete clean pass [0, 3, 4] then relearns the new order,
      // and the following pass resumes prefetching cleanly.
      const MoePrefillStep tail4 = tracker.OnEnqueue(4, true);
      EXPECT_FALSE(tail4.join_stale);
      EXPECT_EQ(tail4.arena_action, MoePrefetchAction::kCopyInline);
      EXPECT_EQ(tail4.prefetch_next, -1);

      // Clean relearn pass [0, 3, 4]: no prefetches issued yet.
      EXPECT_EQ(tracker.OnEnqueue(0, false).prefetch_next, -1);
      EXPECT_EQ(tracker.OnEnqueue(3, true).arena_action,
                MoePrefetchAction::kCopyInline);
      EXPECT_EQ(tracker.OnEnqueue(4, true).arena_action,
                MoePrefetchAction::kCopyInline);
      EXPECT_FALSE(tracker.HasPending());

      // Next pass [0, 3, 4] closes learning and resumes prefetching cleanly.
      const MoePrefillStep next0 = tracker.OnEnqueue(0, false);
      EXPECT_FALSE(next0.join_stale);
      EXPECT_EQ(next0.arena_action, MoePrefetchAction::kNone);
      EXPECT_EQ(next0.prefetch_next, 3);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep next3 = tracker.OnEnqueue(3, true);
      EXPECT_FALSE(next3.join_stale);
      EXPECT_EQ(next3.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_EQ(next3.prefetch_next, 4);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep next4 = tracker.OnEnqueue(4, true);
      EXPECT_FALSE(next4.join_stale);
      EXPECT_EQ(next4.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_EQ(next4.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());
    }

    // Reset clears pending state and learned order.
    EXPECT_EQ(tracker.OnEnqueue(0, false).prefetch_next, 3);
    EXPECT_TRUE(tracker.HasPending());
    tracker.Reset();
    EXPECT_FALSE(tracker.HasPending());
    const MoePrefillStep after_reset = tracker.OnEnqueue(0, false);
    EXPECT_FALSE(after_reset.join_stale);
    EXPECT_EQ(after_reset.arena_action, MoePrefetchAction::kNone);
    EXPECT_EQ(after_reset.prefetch_next, -1);
  }

  // 2. First arena hosted, single arena, all device, placement flip.
  {
    MoePrefillPassTracker tracker;
    // Pass [0(host), 1(dev), 2(host)].
    tracker.OnEnqueue(0, true);
    tracker.OnEnqueue(1, false);
    tracker.OnEnqueue(2, true);

    const MoePrefillStep s0 = tracker.OnEnqueue(0, true);
    EXPECT_EQ(s0.arena_action, MoePrefetchAction::kCopyInline);
    EXPECT_EQ(s0.prefetch_next, 2);
    const MoePrefillStep s1 = tracker.OnEnqueue(1, false);
    EXPECT_EQ(s1.arena_action, MoePrefetchAction::kNone);
    EXPECT_EQ(s1.prefetch_next, -1);
    // Placement flip at arena 2 (promoted to device): must join stale!
    const MoePrefillStep s2_flip = tracker.OnEnqueue(2, false);
    EXPECT_TRUE(s2_flip.join_stale);
    EXPECT_EQ(s2_flip.arena_action, MoePrefetchAction::kNone);
    EXPECT_EQ(s2_flip.prefetch_next, -1);
    EXPECT_FALSE(tracker.HasPending());
  }

  // 3. Randomized sequence fuzzing against all Spec 3.4 invariants:
  //    - no prefetch while one is pending;
  //    - no join of a copy not issued in the current pass;
  //    - nothing pending at the end of any pass following the learned order.
  std::mt19937 rng(987654);
  for (int trial = 0; trial < 200; ++trial) {
    MoePrefillPassTracker tracker;
    const int num_layers = 1 + static_cast<int>(rng() % 12);
    std::vector<std::pair<int32_t, bool>> nominal(num_layers);
    for (int i = 0; i < num_layers; ++i) {
      nominal[i] = {i, (rng() % 2) != 0};
    }

    int32_t shadow_pending = -1;
    int32_t pending_pass_id = -1;
    int32_t current_pass_id = 0;

    auto step_and_check = [&](int32_t id, bool on_host) {
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);

      // Mutually exclusive join modes.
      EXPECT_FALSE(s.join_stale &&
                   s.arena_action == MoePrefetchAction::kJoinPrefetched)
          << "trial=" << trial;

      if (s.join_stale) {
        ASSERT_GE(shadow_pending, 0) << "stale join with nothing pending";
        shadow_pending = -1;
        pending_pass_id = -1;
      }

      if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
        ASSERT_TRUE(on_host);
        ASSERT_EQ(shadow_pending, id) << "joined wrong or unissued arena";
        EXPECT_EQ(pending_pass_id, current_pass_id)
            << "joined copy from a previous pass";
        shadow_pending = -1;
        pending_pass_id = -1;
      } else if (on_host) {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
      } else {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kNone);
      }

      if (s.prefetch_next >= 0) {
        ASSERT_EQ(shadow_pending, -1) << "issued prefetch while one pending";
        shadow_pending = s.prefetch_next;
        pending_pass_id = current_pass_id;
      }

      EXPECT_EQ(tracker.HasPending(), shadow_pending >= 0);
    };

    for (int pass = 0; pass < 10; ++pass) {
      ++current_pass_id;
      const int mode = static_cast<int>(rng() % 10);
      if (mode < 6) {
        // Complete in-order pass.
        for (const auto& [id, on_host] : nominal) {
          step_and_check(id, on_host);
        }
        // Nothing may remain pending after a complete in-order pass.
        EXPECT_FALSE(tracker.HasPending())
            << "trial=" << trial << " pass=" << pass;
        EXPECT_EQ(shadow_pending, -1);
      } else if (mode < 8) {
        // Truncated or mid-pass-deviating pass starting from nominal[0]: any
        // lingering prefetch must be cleared via join_stale on the next
        // mismatched enqueue, never joined via kJoinPrefetched in a later pass.
        const int prefix = 1 + static_cast<int>(rng() % num_layers);
        for (int k = 0; k < prefix; ++k) {
          if (k > 0 && k + 1 == prefix && (rng() % 2 == 0)) {
            const int32_t bad_id =
                static_cast<int32_t>((nominal[k].first + 1) % (num_layers + 1));
            step_and_check(bad_id, (rng() % 2) != 0);
          } else {
            step_and_check(nominal[k].first, nominal[k].second);
          }
        }
      } else {
        // Mutate the nominal pass (placement change) and run two clean passes
        // to confirm clean relearning (anchored to nominal[0]) and empty
        // pending state.
        for (auto& entry : nominal) {
          entry.second = (rng() % 2) != 0;
        }
        for (int repeat = 0; repeat < 2; ++repeat) {
          ++current_pass_id;
          for (const auto& [id, on_host] : nominal) {
            step_and_check(id, on_host);
          }
          EXPECT_FALSE(tracker.HasPending());
          EXPECT_EQ(shadow_pending, -1);
        }
      }
    }
  }

  // 4. Purely arbitrary random enqueue streams (plus occasional Resets):
  //    verify no overlapping prefetches, no unmatched joins, accurate
  //    HasPending(), and clean recovery after Reset on ordered passes.
  for (int trial = 0; trial < 200; ++trial) {
    MoePrefillPassTracker tracker;
    int32_t shadow_pending = -1;
    const int ids = 1 + static_cast<int>(rng() % 8);
    for (int step_idx = 0; step_idx < 80; ++step_idx) {
      if (rng() % 25 == 0) {
        tracker.Reset();
        shadow_pending = -1;
        EXPECT_FALSE(tracker.HasPending());
        continue;
      }
      const int32_t id = static_cast<int32_t>(rng() % ids);
      const bool on_host = (rng() % 2) != 0;
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
      EXPECT_FALSE(s.join_stale &&
                   s.arena_action == MoePrefetchAction::kJoinPrefetched);
      if (s.join_stale) {
        ASSERT_GE(shadow_pending, 0);
        shadow_pending = -1;
      }
      if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
        ASSERT_TRUE(on_host);
        ASSERT_EQ(shadow_pending, id);
        shadow_pending = -1;
      } else if (on_host) {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
      } else {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kNone);
      }
      if (s.prefetch_next >= 0) {
        ASSERT_EQ(shadow_pending, -1);
        shadow_pending = s.prefetch_next;
      }
      EXPECT_EQ(tracker.HasPending(), shadow_pending >= 0);
    }
    // Reset and run two clean passes to confirm empty pending state.
    tracker.Reset();
    shadow_pending = -1;
    for (int repeat = 0; repeat < 2; ++repeat) {
      for (int id = 0; id < ids; ++id) {
        const bool on_host = (id % 2) == 1;
        const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
        if (s.join_stale ||
            s.arena_action == MoePrefetchAction::kJoinPrefetched) {
          shadow_pending = -1;
        }
        if (s.prefetch_next >= 0) shadow_pending = s.prefetch_next;
      }
      EXPECT_FALSE(tracker.HasPending());
      EXPECT_EQ(shadow_pending, -1);
    }
  }

  // 5. Explicit regression tests for repeats (in pass 1 and after learning),
  //    late starts, skipped first arena, and anchor repeats: must never learn
  //    a rotated cycle or leave a pending prefetch at the end of a regular
  //    pass.
  {
    const std::vector<std::pair<int32_t, bool>> kPass = {
        {0, false}, {1, true}, {2, false}, {3, true}};

    auto check_recovery = [&](const char* label, int warmup_passes,
                              const std::vector<std::pair<int32_t, bool>>& bad,
                              int trailing_passes) {
      SCOPED_TRACE(label);
      MoePrefillPassTracker tracker;
      int32_t shadow_pending = -1;
      int32_t pending_pass = -1;
      int32_t cur_pass = 0;

      auto run_step = [&](int32_t id, bool on_host, MoePrefillStep* out) {
        const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
        EXPECT_FALSE(s.join_stale &&
                     s.arena_action == MoePrefetchAction::kJoinPrefetched);
        if (s.join_stale) {
          ASSERT_GE(shadow_pending, 0);
          shadow_pending = -1;
          pending_pass = -1;
        }
        if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
          ASSERT_TRUE(on_host);
          ASSERT_EQ(shadow_pending, id);
          EXPECT_EQ(pending_pass, cur_pass)
              << "cross-pass join in pass " << cur_pass;
          shadow_pending = -1;
          pending_pass = -1;
        } else if (on_host) {
          EXPECT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
        } else {
          EXPECT_EQ(s.arena_action, MoePrefetchAction::kNone);
        }
        if (s.prefetch_next >= 0) {
          ASSERT_EQ(shadow_pending, -1);
          shadow_pending = s.prefetch_next;
          pending_pass = cur_pass;
        }
        EXPECT_EQ(tracker.HasPending(), shadow_pending >= 0);
        if (out != nullptr) *out = s;
      };

      for (int p = 0; p < warmup_passes; ++p) {
        ++cur_pass;
        for (const auto& [id, h] : kPass) run_step(id, h, nullptr);
        EXPECT_FALSE(tracker.HasPending());
      }
      ++cur_pass;
      for (const auto& [id, h] : bad) run_step(id, h, nullptr);

      int joined_on_last = 0;
      for (int p = 0; p < trailing_passes; ++p) {
        ++cur_pass;
        int joins_in_pass = 0;
        for (const auto& [id, h] : kPass) {
          MoePrefillStep s;
          run_step(id, h, &s);
          if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
            ++joins_in_pass;
          }
        }
        EXPECT_FALSE(tracker.HasPending()) << "pass=" << p;
        EXPECT_EQ(shadow_pending, -1) << "pass=" << p;
        if (p + 1 == trailing_passes) joined_on_last = joins_in_pass;
      }
      // By the final regular pass, prefetching must have recovered cleanly.
      EXPECT_EQ(joined_on_last, 2);
    };

    check_recovery("repeat_after_learning", 2,
                   {{0, false}, {1, true}, {1, true}, {2, false}, {3, true}},
                   6);
    check_recovery("repeat_first_pass", 0,
                   {{0, false}, {1, true}, {1, true}, {2, false}, {3, true}},
                   6);
    check_recovery("late_start_after_learning", 2, {{2, false}, {3, true}}, 6);
    check_recovery("first_skipped_after_learning", 2,
                   {{1, true}, {2, false}, {3, true}}, 6);
    check_recovery("repeat_anchor_mid_pass", 2,
                   {{0, false}, {1, true}, {0, false}, {2, false}, {3, true}},
                   6);
    check_recovery("repeat_anchor_first_pass", 0,
                   {{0, false}, {0, false}, {1, true}, {2, false}, {3, true}},
                   6);
  }

  // 6. 3,000-trial recovery fuzz across all irregularity kinds (repeat, late
  //    start, skipped first arena, swapped neighbors, truncated pass, placement
  //    flip) followed by 7 regular passes: zero rotated cycles, zero cross-pass
  //    joins, nothing pending at the end of any trailing regular pass.
  std::mt19937 recovery_rng(20261210);
  for (int trial = 0; trial < 3000; ++trial) {
    const int n = 3 + static_cast<int>(recovery_rng() % 8);
    std::vector<std::pair<int32_t, bool>> pass(n);
    bool any_host = false;
    for (int i = 0; i < n; ++i) {
      const bool h = (recovery_rng() % 2) != 0;
      pass[i] = {i, h};
      any_host = any_host || h;
    }
    if (!any_host) pass[n - 1].second = true;

    const int kind = trial % 6;
    // Kinds 0 (repeat), 3 (swap), 4 (truncation) can also occur in pass 1;
    // late start (1), first-skipped (2), and placement-flip (5) follow at least
    // one regular pass so the pass-start anchor is established.
    const int warmup = (kind == 1 || kind == 2 || kind == 5)
                           ? (1 + static_cast<int>(recovery_rng() % 2))
                           : static_cast<int>(recovery_rng() % 3);

    std::vector<std::pair<int32_t, bool>> irregular = pass;
    if (kind == 0) {
      // Repeat an arena (index 0..n-1).
      const int pos = static_cast<int>(recovery_rng() % n);
      irregular.insert(irregular.begin() + pos, pass[pos]);
    } else if (kind == 1) {
      // Late start: drop first 1..n-1 entries.
      const int drop = 1 + static_cast<int>(recovery_rng() % (n - 1));
      irregular.assign(pass.begin() + drop, pass.end());
    } else if (kind == 2) {
      // First arena skipped.
      irregular.assign(pass.begin() + 1, pass.end());
    } else if (kind == 3) {
      // Swap two neighbors (preserving index 0 if warmup == 0).
      const int min_pos = warmup == 0 ? 1 : 0;
      const int pos =
          min_pos + static_cast<int>(recovery_rng() % (n - 1 - min_pos));
      std::swap(irregular[pos], irregular[pos + 1]);
    } else if (kind == 4) {
      // Truncated pass (keep prefix 1..n-1).
      const int keep = 1 + static_cast<int>(recovery_rng() % (n - 1));
      irregular.resize(keep);
    } else {
      // Placement flip on one random arena in the pass.
      const int pos = static_cast<int>(recovery_rng() % n);
      irregular[pos].second = !irregular[pos].second;
    }

    MoePrefillPassTracker tracker;
    int32_t shadow_pending = -1;
    int32_t pending_pass = -1;
    int32_t cur_pass = 0;

    auto step_checked = [&](int32_t id, bool on_host) {
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
      ASSERT_FALSE(s.join_stale &&
                   s.arena_action == MoePrefetchAction::kJoinPrefetched)
          << "trial=" << trial << " kind=" << kind;
      if (s.join_stale) {
        ASSERT_GE(shadow_pending, 0) << "trial=" << trial << " kind=" << kind;
        shadow_pending = -1;
        pending_pass = -1;
      }
      if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
        ASSERT_TRUE(on_host);
        ASSERT_EQ(shadow_pending, id) << "trial=" << trial << " kind=" << kind;
        ASSERT_EQ(pending_pass, cur_pass)
            << "cross-pass join trial=" << trial << " kind=" << kind;
        shadow_pending = -1;
        pending_pass = -1;
      } else if (on_host) {
        ASSERT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
      } else {
        ASSERT_EQ(s.arena_action, MoePrefetchAction::kNone);
      }
      if (s.prefetch_next >= 0) {
        ASSERT_EQ(shadow_pending, -1) << "trial=" << trial << " kind=" << kind;
        shadow_pending = s.prefetch_next;
        pending_pass = cur_pass;
      }
      ASSERT_EQ(tracker.HasPending(), shadow_pending >= 0);
    };

    for (int p = 0; p < warmup; ++p) {
      ++cur_pass;
      for (const auto& [id, h] : pass) {
        ASSERT_NO_FATAL_FAILURE(step_checked(id, h));
      }
      ASSERT_FALSE(tracker.HasPending());
    }
    ++cur_pass;
    for (const auto& [id, h] : irregular) {
      ASSERT_NO_FATAL_FAILURE(step_checked(id, h));
    }
    for (int p = 0; p < 7; ++p) {
      ++cur_pass;
      for (const auto& [id, h] : pass) {
        ASSERT_NO_FATAL_FAILURE(step_checked(id, h));
      }
      ASSERT_FALSE(tracker.HasPending())
          << "trial=" << trial << " kind=" << kind << " pass=" << p;
      ASSERT_EQ(shadow_pending, -1);
    }
  }
}

TEST(MoePlacementTest, V2GreedyFindsFeasiblePlanWhenAllHostedInfeasible) {
  // 10 distinct classes (> 6 -> forces greedy fallback) where all-on-device
  // (180 MiB) and all-hosted (180 MiB) both exceed capacity (140 MiB), but
  // hosting the two large low-stage arenas and keeping the eight small
  // high-stage arenas on device fits exactly (80 + 10 + 50 = 140 MiB).
  const auto mib = [](int64_t mb) { return MoePlacementMbToBytes(mb); };
  std::vector<MoeArenaCost> arenas;
  for (int i = 0; i < 8; ++i) {
    arenas.push_back(MoeArenaCost{mib(10), mib(10 + i), mib(15), mib(10 + i),
                                  /*pinned_device=*/0});
  }
  arenas.push_back(MoeArenaCost{mib(50), mib(50), mib(5), mib(50), 0});
  arenas.push_back(MoeArenaCost{mib(50), mib(51), mib(5), mib(49), 0});

  const MoePlacementBudgetV2 budget = {mib(140), 0, 0, 0, 0};
  const MoePlacementResult res =
      PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
  EXPECT_FALSE(res.exact);
  EXPECT_LE(res.device_bytes + res.stage_bytes, mib(140));
  EXPECT_LT(res.host_cost, mib(160));
}

// The arena of the PlanMoeOffload reference vectors: 128 block-32 INT4
// experts of 3,168,000 bytes, a 10,238,976-byte router and dense tail, and
// stages of 8 (top_k) to 64 slots, 40 taking five rows in one wave.
constexpr uint64_t kVectorArenaBytes = 415742976;
constexpr uint64_t kVectorTailBytes = 10238976;
constexpr uint64_t kVectorExpertBytes = 3168000;
constexpr uint64_t kVectorGranule = 2 * kMiB;

MoeOffloadArena VectorArena() {
  MoeOffloadArena arena;
  arena.device_bytes = kVectorArenaBytes;
  arena.host_bytes = kVectorArenaBytes;
  arena.pinned_bytes = kVectorTailBytes;
  arena.prefetch_bytes = kVectorArenaBytes;
  arena.stage_bytes.assign(65, 0);
  for (uint64_t s = 1; s <= 64; ++s) {
    arena.stage_bytes[s] = 4096 + s * kVectorExpertBytes + (s % 2 ? 256 : 0);
  }
  arena.min_slots = 8;
  arena.pref_slots = 40;
  arena.max_slots = 64;
  return arena;
}

// `device` arenas already on the device, then `hosted` movable hosted ones.
std::vector<MoeOffloadArena> VectorArenas(int device, int hosted,
                                          int32_t pref_slots = 40) {
  std::vector<MoeOffloadArena> arenas;
  for (int i = 0; i < device + hosted; ++i) {
    MoeOffloadArena arena = VectorArena();
    arena.pref_slots = pref_slots;
    arena.on_device = i < device ? 1 : 0;
    arenas.push_back(std::move(arena));
  }
  return arenas;
}

MoeOffloadBudget VectorLoadBudget(uint64_t hint_mib, uint64_t host_budget) {
  MoeOffloadBudget budget;
  budget.free_bytes = 14013 * kMiB;
  budget.reserve_bytes =
      MoePostAllocEstimateBytes(hint_mib * kMiB, /*device_bytes=*/false, 0);
  budget.floor_reserve_bytes = 512 * kMiB;
  budget.granule_bytes = kVectorGranule;
  budget.host_budget_bytes = host_budget;
  budget.prefetch_min_hosted = 1;
  return budget;
}

MoeOffloadBudget VectorFirstRunBudget(uint64_t free_mib,
                                      uint64_t released_mib) {
  MoeOffloadBudget budget;
  budget.free_bytes = free_mib * kMiB;
  budget.reserve_bytes = 512 * kMiB;
  budget.floor_reserve_bytes = 512 * kMiB;
  budget.released_bytes = released_mib * kMiB;
  budget.granule_bytes = kVectorGranule;
  budget.prefetch_min_hosted = kMoePrefetchMinHosted;
  return budget;
}

int CountOnDevice(const MoeOffloadPlan& plan) {
  return static_cast<int>(
      std::count(plan.on_device.begin(), plan.on_device.end(), uint8_t{1}));
}

// Expects the first `device` arenas on the device and the others hosted with
// stages of `slots` slots.
void ExpectPrefixPlan(const MoeOffloadPlan& plan, int device, int32_t slots) {
  for (size_t i = 0; i < plan.on_device.size(); ++i) {
    const bool on_device = static_cast<int>(i) < device;
    EXPECT_EQ(plan.on_device[i], on_device ? 1 : 0) << "arena " << i;
    EXPECT_EQ(plan.stage_slots[i], on_device ? 0 : slots) << "arena " << i;
  }
}

TEST(MoeOffloadPlanTest, Gemma26BLoadVectors) {
  const std::vector<MoeOffloadArena> arenas = VectorArenas(0, 30);
  const uint64_t host_budget = 7096 * kMiB;
  {
    // 64k context: hint 3037 MiB, reserve 3672.625 MiB.
    const MoeOffloadBudget budget = VectorLoadBudget(3037, host_budget);
    ASSERT_EQ(budget.reserve_bytes, 3672 * kMiB + 5 * kMiB / 8);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 22);
    ExpectPrefixPlan(plan, 22, 45);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 3691 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
    EXPECT_EQ(plan.host_bytes, 8 * kVectorArenaBytes);
    EXPECT_TRUE(plan.host_budget_met);
    EXPECT_TRUE(plan.pinned_ok);
    EXPECT_TRUE(plan.exact);
  }
  {
    // 128k context: hint 5661 MiB, reserve 6624.625 MiB. Tier 3 would host
    // 19 arenas, more than the host budget takes.
    const MoeOffloadBudget budget = VectorLoadBudget(5661, host_budget);
    ASSERT_EQ(budget.reserve_bytes, 6624 * kMiB + 5 * kMiB / 8);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 16);
    ExpectPrefixPlan(plan, 16, 11);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 6631 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
    EXPECT_TRUE(plan.host_budget_met);
  }
  {
    // 128k context without a host budget.
    const MoeOffloadBudget budget = VectorLoadBudget(5661, 0);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 11);
    ExpectPrefixPlan(plan, 11, 41);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 6691 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
  }
  {
    // 256k context: hint 10909 MiB, reserve 12528.625 MiB. No tier keeps the
    // hosted arenas within the host budget at that reserve: it is lowered.
    const MoeOffloadBudget budget = VectorLoadBudget(10909, host_budget);
    ASSERT_EQ(budget.reserve_bytes, 12528 * kMiB + 5 * kMiB / 8);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(plan.reserve_used, 7828 * kMiB);
    EXPECT_EQ(CountOnDevice(plan), 13);
    ExpectPrefixPlan(plan, 13, 8);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 7829 * kMiB);
    EXPECT_EQ(plan.host_bytes, 17 * kVectorArenaBytes);
    EXPECT_LE(plan.host_bytes, host_budget);
    EXPECT_TRUE(plan.host_budget_met);
  }
  {
    // 256k context without a host budget.
    const MoeOffloadBudget budget = VectorLoadBudget(10909, 0);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 0);
    ExpectPrefixPlan(plan, 0, 8);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 12535 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
  }
}

TEST(MoeOffloadPlanTest, Gemma26B16GbRamVectors) {
  const std::vector<MoeOffloadArena> arenas = VectorArenas(0, 30);
  const uint64_t budget_16gb = 7205363712ull;
  ASSERT_EQ(MoeHostPinnedAutoBudgetBytes(16558211072ull), budget_16gb);
  const uint64_t old_budget = 3065810944ull;
  const uint64_t extra = MoePlacementMbToBytes(kMoeDefaultPostAllocExtraMb);
  const auto device_load_budget =
      [extra](uint64_t free_mib, uint64_t device_hint_mib, uint64_t host_budget,
              bool use_reserve_as_floor, uint64_t floor_mib = 512) {
        MoeOffloadBudget budget;
        budget.free_bytes = free_mib * kMiB;
        budget.reserve_bytes = MoePostAllocEstimateBytes(
            device_hint_mib * kMiB, /*device_bytes=*/true, extra);
        budget.floor_reserve_bytes =
            use_reserve_as_floor ? budget.reserve_bytes : floor_mib * kMiB;
        budget.granule_bytes = kVectorGranule;
        budget.host_budget_bytes = host_budget;
        budget.prefetch_min_hosted = 1;
        return budget;
      };
  {
    // V-64k: free 14,019 MiB, device hint 1,557 MiB -> R = 2,775.625 MiB.
    const MoeOffloadBudget budget =
        device_load_budget(14019, 1557, budget_16gb, true);
    ASSERT_EQ(budget.reserve_bytes, 2775 * kMiB + 5 * kMiB / 8);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 25);
    ExpectPrefixPlan(plan, 25, 55);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 2781 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
    EXPECT_TRUE(plan.host_budget_met);
    EXPECT_TRUE(plan.pinned_ok);
    EXPECT_TRUE(plan.exact);
  }
  {
    // V-128k: free 14,019 MiB, device hint 2,901 MiB -> R = 4,287.625 MiB.
    const MoeOffloadBudget budget =
        device_load_budget(14019, 2901, budget_16gb, true);
    ASSERT_EQ(budget.reserve_bytes, 4287 * kMiB + 5 * kMiB / 8);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 20);
    ExpectPrefixPlan(plan, 20, 41);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.host_bytes, 10 * kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 4321 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
    EXPECT_TRUE(plan.host_budget_met);
  }
  {
    // V-256k: free 14,019 MiB, device hint 5,589 MiB -> R = 7,311.625 MiB.
    const MoeOffloadBudget budget =
        device_load_budget(14019, 5589, budget_16gb, true);
    ASSERT_EQ(budget.reserve_bytes, 7311 * kMiB + 5 * kMiB / 8);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 14);
    ExpectPrefixPlan(plan, 14, 11);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.host_bytes, 16 * kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 7345 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
    EXPECT_TRUE(plan.host_budget_met);
  }
  {
    // V-256k-small-budget: same reserve and floor with the old 2.9 GiB budget;
    // the reserve is kept, the plan is staged (same as V-256k), not met.
    const MoeOffloadBudget budget =
        device_load_budget(14019, 5589, old_budget, true);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 14);
    ExpectPrefixPlan(plan, 14, 11);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.host_bytes, 16 * kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 7345 * kMiB);
    EXPECT_EQ(plan.reserve_used, budget.reserve_bytes);
    EXPECT_FALSE(plan.host_budget_met);
  }
  {
    // V-256k-drop-1.1: same old budget with the old 512 MiB floor reproduces
    // the Drop 1.1 over-aggressive reserve lowering (the floor is what
    // protects).
    const MoeOffloadBudget budget =
        device_load_budget(14019, 5589, old_budget, false, 512);
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 23);
    ExpectPrefixPlan(plan, 23, 8);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.reserve_used, 4214 * kMiB);
    EXPECT_EQ(plan.free_after, 4215 * kMiB);
    EXPECT_TRUE(plan.host_budget_met);
  }
  {
    // V1-256k: model-bytes hint 10,909 MiB at free 14,013 MiB, floor from
    // half the hint as device bytes (7,160.3125 MiB).
    MoeOffloadBudget budget = VectorLoadBudget(10909, budget_16gb);
    const uint64_t model_floor = MoePostAllocEstimateBytes(
        (10909 * kMiB) / 2, /*device_bytes=*/true, extra);
    ASSERT_EQ(model_floor, 7160 * kMiB + 5 * kMiB / 16);
    budget.floor_reserve_bytes = model_floor;
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 13);
    ExpectPrefixPlan(plan, 13, 8);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.reserve_used, 7828 * kMiB + 5 * kMiB / 16);
    EXPECT_EQ(plan.free_after, 7829 * kMiB);
    EXPECT_TRUE(plan.host_budget_met);
  }
  {
    // V1-256k-small-budget: same model-hint floor with the old 2.9 GiB budget
    // stops at the floor in tier 2 instead of collapsing the reserve.
    MoeOffloadBudget budget = VectorLoadBudget(10909, old_budget);
    const uint64_t model_floor = MoePostAllocEstimateBytes(
        (10909 * kMiB) / 2, /*device_bytes=*/true, extra);
    budget.floor_reserve_bytes = model_floor;
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 14);
    ExpectPrefixPlan(plan, 14, 14);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.reserve_used, model_floor);
    EXPECT_EQ(plan.free_after, 7179 * kMiB);
    EXPECT_FALSE(plan.host_budget_met);
  }
}

TEST(MoeOffloadPlanTest, Gemma26BFirstRunVectors) {
  const auto released_mib_for = [](int hosted, int32_t slots,
                                   bool buffer_held) -> uint64_t {
    const MoeOffloadArena a = VectorArena();
    const uint64_t per_arena =
        MoePlacementRoundUp(a.pinned_bytes, kVectorGranule) +
        MoePlacementRoundUp(a.stage_bytes[slots], kVectorGranule);
    const uint64_t total =
        static_cast<uint64_t>(hosted) * per_arena +
        (buffer_held ? MoePlacementRoundUp(a.prefetch_bytes, kVectorGranule)
                     : uint64_t{0});
    return total / kMiB;
  };
  {
    // 128k context: 14 hosted arenas, 3330 MiB free, 1014 MiB held by their
    // stages, tails and the prefetch buffer.
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(3330, 1014),
                       MoePlacementForce::kNone, VectorArenas(16, 14));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 16 + 5);
    ExpectPrefixPlan(plan, 16 + 5, 49);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 516 * kMiB);
    EXPECT_EQ(plan.reserve_used, 512 * kMiB);
    EXPECT_EQ(plan.device_bytes, 5 * 398 * kMiB);
  }
  {
    // 256k context: 17 hosted arenas.
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(1854, 1010),
                       MoePlacementForce::kNone, VectorArenas(13, 17));
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 13 + 3);
    ExpectPrefixPlan(plan, 13 + 3, 14);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 516 * kMiB);
  }
  {
    // F-64k: 8 hosted arenas @ 45 slots, buffer held, 1704 MiB free -> with
    // prefetch_min_hosted = 1, 4 promoted and 4 stay hosted @ 60 slots with
    // the prefetch buffer.
    ASSERT_EQ(released_mib_for(8, 45, true), 1566u);
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(1704, 1566),
                       MoePlacementForce::kNone, VectorArenas(22, 8));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 22 + 4);
    ExpectPrefixPlan(plan, 22 + 4, 60);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 512 * kMiB);
  }
  {
    // 128k context with stages sized for one row.
    const MoeOffloadPlan plan = PlanMoeOffload(
        VectorFirstRunBudget(3330, 1014), MoePlacementForce::kNone,
        VectorArenas(16, 14, /*pref_slots=*/8));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 16 + 8);
    ExpectPrefixPlan(plan, 16 + 8, 9);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 534 * kMiB);
  }
  {
    // Little free: no promotion and no prefetch buffer.
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(300, 1010),
                       MoePlacementForce::kNone, VectorArenas(13, 17));
    EXPECT_EQ(plan.tier, 1);
    EXPECT_EQ(CountOnDevice(plan), 13);
    ExpectPrefixPlan(plan, 13, 11);
    EXPECT_EQ(plan.prefetch_bytes, 0u);
    EXPECT_EQ(plan.free_after, 562 * kMiB);
  }
  {
    // D-64k: 5 movable @ 55 slots, buffer held, free 823 MiB.
    const uint64_t released = released_mib_for(5, 55, true);
    ASSERT_EQ(released, 1288u);
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(823, released),
                       MoePlacementForce::kNone, VectorArenas(25, 5));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 25 + 2);
    ExpectPrefixPlan(plan, 25 + 2, 41);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 515 * kMiB);

    // D-64k with prefetch_min_hosted = 3 restores the Drop 1.1 first run.
    MoeOffloadBudget min3 = VectorFirstRunBudget(823, released);
    min3.prefetch_min_hosted = 3;
    const MoeOffloadPlan drop11 =
        PlanMoeOffload(min3, MoePlacementForce::kNone, VectorArenas(25, 5));
    EXPECT_EQ(drop11.tier, 3);
    EXPECT_EQ(CountOnDevice(drop11), 25 + 3);
    ExpectPrefixPlan(drop11, 25 + 3, 63);
    EXPECT_EQ(drop11.prefetch_bytes, 0u);
    EXPECT_EQ(drop11.free_after, 513 * kMiB);

    // D-64k with all-device completion floor 96 MiB promotes all 5 movable
    // arenas and drops every buffer (121 MiB free in 2 MiB planner units).
    MoeOffloadBudget all_dev_96 = VectorFirstRunBudget(823, released);
    all_dev_96.all_device_floor_bytes =
        MoePlacementMbToBytes(kMoeDefaultAllDeviceFreeMb);
    ASSERT_EQ(all_dev_96.all_device_floor_bytes, 96 * kMiB);
    const MoeOffloadPlan complete = PlanMoeOffload(
        all_dev_96, MoePlacementForce::kNone, VectorArenas(25, 5));
    EXPECT_EQ(complete.tier, 3);
    EXPECT_EQ(CountOnDevice(complete), 30);
    ExpectPrefixPlan(complete, 30, 0);
    EXPECT_EQ(complete.prefetch_bytes, 0u);
    EXPECT_EQ(complete.buffer_bytes, 0u);
    EXPECT_EQ(complete.device_bytes, 5 * 398 * kMiB);
    EXPECT_EQ(complete.host_bytes, 0u);
    EXPECT_EQ(complete.free_after, 121 * kMiB);
    EXPECT_EQ(complete.reserve_used, 96 * kMiB);
    EXPECT_TRUE(complete.host_budget_met);
    EXPECT_TRUE(complete.pinned_ok);

    // D-64k with all-device floor 128 MiB (> 121 MiB) stays on the 512 MiB
    // ladder (2 promoted, 3 hosted @ 41, prefetch on, 515 MiB free).
    MoeOffloadBudget all_dev_128 = VectorFirstRunBudget(823, released);
    all_dev_128.all_device_floor_bytes = 128 * kMiB;
    const MoeOffloadPlan ladder = PlanMoeOffload(
        all_dev_128, MoePlacementForce::kNone, VectorArenas(25, 5));
    EXPECT_EQ(ladder.tier, 3);
    EXPECT_EQ(CountOnDevice(ladder), 25 + 2);
    ExpectPrefixPlan(ladder, 25 + 2, 41);
    EXPECT_EQ(ladder.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(ladder.free_after, 515 * kMiB);
    EXPECT_EQ(ladder.reserve_used, 512 * kMiB);

    // An unmovable hosted arena disables all-device completion (512 MiB
    // headroom holds whenever any arena stays hosted).
    std::vector<MoeOffloadArena> with_unmovable = VectorArenas(25, 5);
    with_unmovable.back().movable = 0;
    const MoeOffloadPlan blocked =
        PlanMoeOffload(all_dev_96, MoePlacementForce::kNone, with_unmovable);
    EXPECT_EQ(blocked.reserve_used, 512 * kMiB);
    EXPECT_EQ(blocked.on_device.back(), 0u);
  }
  {
    // D-128k: 10 movable @ 41 slots, buffer held, free 1,017 MiB.
    const uint64_t released = released_mib_for(10, 41, true);
    ASSERT_EQ(released, 1738u);
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(1017, released),
                       MoePlacementForce::kNone, VectorArenas(20, 10));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 20 + 1);
    ExpectPrefixPlan(plan, 20 + 1, 49);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 519 * kMiB);

    // All-device floor 96 MiB does not change D-128k.
    MoeOffloadBudget with_floor = VectorFirstRunBudget(1017, released);
    with_floor.all_device_floor_bytes = 96 * kMiB;
    const MoeOffloadPlan same = PlanMoeOffload(
        with_floor, MoePlacementForce::kNone, VectorArenas(20, 10));
    EXPECT_EQ(same.on_device, plan.on_device);
    EXPECT_EQ(same.stage_slots, plan.stage_slots);
    EXPECT_EQ(same.prefetch_bytes, plan.prefetch_bytes);
    EXPECT_EQ(same.free_after, plan.free_after);
    EXPECT_EQ(same.reserve_used, 512 * kMiB);
  }
  {
    // D-128k-drop-1.1: 7 movable @ 23 slots, no buffer, free 1,001 MiB.
    const uint64_t released = released_mib_for(7, 23, false);
    ASSERT_EQ(released, 560u);
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(1001, released),
                       MoePlacementForce::kNone, VectorArenas(23, 7));
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 23 + 1);
    ExpectPrefixPlan(plan, 23 + 1, 10);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 513 * kMiB);
  }
  {
    // D-256k: 16 movable @ 11 slots, buffer held, free 1,351 MiB.
    const uint64_t released = released_mib_for(16, 11, true);
    ASSERT_EQ(released, 1102u);
    const MoeOffloadPlan plan =
        PlanMoeOffload(VectorFirstRunBudget(1351, released),
                       MoePlacementForce::kNone, VectorArenas(14, 16));
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 14 + 2);
    ExpectPrefixPlan(plan, 14 + 2, 13);
    EXPECT_EQ(plan.prefetch_bytes, kVectorArenaBytes);
    EXPECT_EQ(plan.free_after, 559 * kMiB);

    // All-device floor 96 MiB does not change D-256k.
    MoeOffloadBudget with_floor = VectorFirstRunBudget(1351, released);
    with_floor.all_device_floor_bytes = 96 * kMiB;
    const MoeOffloadPlan same = PlanMoeOffload(
        with_floor, MoePlacementForce::kNone, VectorArenas(14, 16));
    EXPECT_EQ(same.on_device, plan.on_device);
    EXPECT_EQ(same.stage_slots, plan.stage_slots);
    EXPECT_EQ(same.prefetch_bytes, plan.prefetch_bytes);
    EXPECT_EQ(same.free_after, plan.free_after);
    EXPECT_EQ(same.reserve_used, 512 * kMiB);
  }
}

// A small arena: 100 MiB, a 4 MiB pinned piece, stages of 2 MiB a slot.
MoeOffloadArena SmallArena() {
  MoeOffloadArena arena;
  arena.device_bytes = 100 * kMiB;
  arena.host_bytes = 100 * kMiB;
  arena.pinned_bytes = 4 * kMiB;
  arena.prefetch_bytes = 100 * kMiB;
  for (uint64_t s = 0; s <= 16; ++s) arena.stage_bytes.push_back(s * 2 * kMiB);
  arena.min_slots = 2;
  arena.pref_slots = 8;
  arena.max_slots = 16;
  return arena;
}

MoeOffloadBudget SmallBudget(uint64_t free_mib, uint64_t reserve_mib) {
  MoeOffloadBudget budget;
  budget.free_bytes = free_mib * kMiB;
  budget.reserve_bytes = reserve_mib * kMiB;
  budget.floor_reserve_bytes = reserve_mib * kMiB;
  budget.granule_bytes = 2 * kMiB;
  return budget;
}

TEST(MoeOffloadPlanTest, TierLadderAndPrefetchRule) {
  const std::vector<MoeOffloadArena> arenas(4, SmallArena());
  const auto plan_for = [&arenas](const MoeOffloadBudget& budget) {
    return PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
  };
  {
    // Hosting an arena with a stage of 8 slots, its pinned piece and the
    // prefetch buffer takes more of the device (120 MiB) than the arena.
    const MoeOffloadPlan plan = plan_for(SmallBudget(500, 100));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(CountOnDevice(plan), 4);
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 0, 0, 0}));
    EXPECT_EQ(plan.prefetch_bytes, 0u);
    EXPECT_EQ(plan.device_bytes, 400 * kMiB);
    EXPECT_EQ(plan.buffer_bytes, 0u);
    EXPECT_EQ(plan.host_bytes, 0u);
    EXPECT_EQ(plan.free_after, 100 * kMiB);
  }
  {
    // Tier 3 to the byte: 2 arenas, 2 stages of 8 slots with their pinned
    // pieces (20 MiB each) and the prefetch buffer are the 340 MiB over the
    // reserve.
    const MoeOffloadPlan plan = plan_for(SmallBudget(440, 100));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 0, 8, 8}));
    EXPECT_EQ(plan.prefetch_bytes, 100 * kMiB);
    EXPECT_EQ(plan.device_bytes, 200 * kMiB);
    EXPECT_EQ(plan.buffer_bytes, 140 * kMiB);
    EXPECT_EQ(plan.host_bytes, 200 * kMiB);
    EXPECT_EQ(plan.free_after, 100 * kMiB);
  }
  {
    // A byte less: one more arena is hosted, and what is left over (79 MiB,
    // 26 MiB a stage at the granule) grows the three stages to their maximum.
    MoeOffloadBudget budget = SmallBudget(440, 100);
    budget.free_bytes -= 1;
    const MoeOffloadPlan plan = plan_for(budget);
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 0, 0, 0}));
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 16, 16, 16}));
    EXPECT_EQ(plan.buffer_bytes, (3 * (4 + 32) + 100) * kMiB);
    EXPECT_EQ(plan.free_after, 132 * kMiB - 1);
  }
  {
    // 32 MiB left over are 10 MiB a stage at the granule: 5 slots more.
    const MoeOffloadPlan plan = plan_for(SmallBudget(392, 100));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 0, 0, 0}));
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 13, 13, 13}));
    EXPECT_EQ(plan.buffer_bytes, (3 * (4 + 26) + 100) * kMiB);
    EXPECT_EQ(plan.free_after, 102 * kMiB);
  }
  {
    // Nothing left over still gives a stage the slots that cost no more at
    // the granule: stages of 8 to 16 slots that all round to 16 MiB are 16
    // slots, at the exact fit as with a byte more.
    MoeOffloadArena arena = SmallArena();
    for (uint64_t s = 1; s <= 16; ++s) {
      arena.stage_bytes[s] = 14 * kMiB + s * (kMiB / 8);
    }
    const std::vector<MoeOffloadArena> same_granule(4, arena);
    for (const uint64_t extra : {uint64_t{0}, uint64_t{1}}) {
      MoeOffloadBudget budget = SmallBudget(440, 100);
      budget.free_bytes += extra;
      const MoeOffloadPlan plan =
          PlanMoeOffload(budget, MoePlacementForce::kNone, same_granule);
      EXPECT_EQ(plan.tier, 3);
      EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
      EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 0, 16, 16}));
      EXPECT_EQ(plan.buffer_bytes, 140 * kMiB);
      EXPECT_EQ(plan.free_after, 100 * kMiB + extra);
    }
  }
  {
    // A stage table that is not monotone: 16 slots said to take less than
    // the 8 planned are not a larger stage, and the plan's sums stay those
    // of its slots (15, the most that fit the 26 MiB left over a stage).
    MoeOffloadArena arena = SmallArena();
    arena.stage_bytes[16] = 1 * kMiB;
    MoeOffloadBudget budget = SmallBudget(440, 100);
    budget.free_bytes -= 1;
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone,
                       std::vector<MoeOffloadArena>(4, arena));
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 0, 0, 0}));
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 15, 15, 15}));
    EXPECT_EQ(plan.buffer_bytes, (3 * (4 + 30) + 100) * kMiB);
    EXPECT_EQ(plan.free_after, 138 * kMiB - 1);
  }
  {
    // Tier 2: four stages of 8 slots and the prefetch buffer take 180 MiB,
    // four of 2 slots 132 MiB. The 18 MiB left over are 4 MiB a stage.
    const MoeOffloadPlan plan = plan_for(SmallBudget(250, 100));
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(CountOnDevice(plan), 0);
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{4, 4, 4, 4}));
    EXPECT_EQ(plan.prefetch_bytes, 100 * kMiB);
    EXPECT_EQ(plan.free_after, 102 * kMiB);
  }
  {
    // Tier 1: no room for the prefetch buffer.
    const MoeOffloadPlan plan = plan_for(SmallBudget(200, 100));
    EXPECT_EQ(plan.tier, 1);
    EXPECT_EQ(CountOnDevice(plan), 0);
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{10, 10, 10, 10}));
    EXPECT_EQ(plan.prefetch_bytes, 0u);
    EXPECT_EQ(plan.free_after, 104 * kMiB);
  }
  {
    // Tier 0: no room for the stages, only for the pinned pieces.
    const MoeOffloadPlan plan = plan_for(SmallBudget(120, 100));
    EXPECT_EQ(plan.tier, 0);
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 0, 0, 0}));
    EXPECT_EQ(plan.prefetch_bytes, 0u);
    EXPECT_TRUE(plan.pinned_ok);
    EXPECT_EQ(plan.free_after, 104 * kMiB);
  }
  {
    // Tier 0 without room for the pinned pieces either.
    const MoeOffloadPlan plan = plan_for(SmallBudget(110, 100));
    EXPECT_EQ(plan.tier, 0);
    EXPECT_EQ(CountOnDevice(plan), 0);
    EXPECT_FALSE(plan.pinned_ok);
    EXPECT_TRUE(plan.host_budget_met);
  }
  {
    // Two hosted arenas are fewer than prefetch_min_hosted = 3: the plan is
    // the one without the prefetch buffer.
    MoeOffloadBudget budget = SmallBudget(400, 100);
    budget.prefetch_min_hosted = 3;
    const MoeOffloadPlan plan = plan_for(budget);
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 0, 16, 16}));
    EXPECT_EQ(plan.prefetch_bytes, 0u);
    // With two enough, the buffer is planned for, and costs a third arena.
    budget.prefetch_min_hosted = 2;
    const MoeOffloadPlan with_buffer = plan_for(budget);
    EXPECT_EQ(with_buffer.tier, 3);
    EXPECT_EQ(with_buffer.on_device, (std::vector<uint8_t>{1, 0, 0, 0}));
    EXPECT_EQ(with_buffer.prefetch_bytes, 100 * kMiB);
    budget.prefetch_min_hosted = 1;
    EXPECT_EQ(plan_for(budget).on_device, with_buffer.on_device);
  }
  {
    // A shared buffer other arenas keep is free: the plan reports the need
    // and does not pay for it.
    MoeOffloadBudget budget = SmallBudget(400, 100);
    budget.prefetch_floor_bytes = 100 * kMiB;
    const MoeOffloadPlan plan = plan_for(budget);
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(plan.prefetch_bytes, 100 * kMiB);
    EXPECT_EQ(plan.buffer_bytes, 2 * (4 + 32) * kMiB);
  }
  {
    // An arena that is neither stageable nor prefetchable gets no buffer.
    MoeOffloadArena plain;
    plain.device_bytes = 100 * kMiB;
    plain.host_bytes = 100 * kMiB;
    const MoeOffloadPlan plan = PlanMoeOffload(
        SmallBudget(150, 100), MoePlacementForce::kNone, {plain});
    EXPECT_EQ(plan.tier, 3);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{0}));
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0}));
    EXPECT_EQ(plan.prefetch_bytes, 0u);
    EXPECT_EQ(plan.buffer_bytes, 0u);
    EXPECT_EQ(plan.free_after, 150 * kMiB);
  }
}

TEST(MoeOffloadPlanTest, HostBudgetRepair) {
  const std::vector<MoeOffloadArena> arenas(4, SmallArena());
  {
    // 250 MiB free, 100 MiB reserved: every tier hosts 3 or 4 arenas, over a
    // host budget of 250 MiB. Tier 2 never fits two arenas on the device
    // (316 MiB with its buffers); tier 0 does (208 MiB) with a reserve of
    // 42 MiB or less.
    MoeOffloadBudget budget = SmallBudget(250, 100);
    budget.floor_reserve_bytes = 20 * kMiB;
    budget.host_budget_bytes = 250 * kMiB;
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 0);
    EXPECT_EQ(plan.reserve_used, 42 * kMiB);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(plan.host_bytes, 200 * kMiB);
    EXPECT_TRUE(plan.host_budget_met);
    EXPECT_TRUE(plan.pinned_ok);
    EXPECT_EQ(plan.free_after, 42 * kMiB);
    // The same budget with room for it at the reserve changes nothing.
    budget.host_budget_bytes = 400 * kMiB;
    const MoeOffloadPlan unconstrained =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(unconstrained.tier, 2);
    EXPECT_EQ(unconstrained.reserve_used, 100 * kMiB);
    EXPECT_EQ(unconstrained.host_bytes, 400 * kMiB);
  }
  {
    // 430 MiB free, 200 MiB reserved, a host budget of one arena and a half:
    // tier 2 fits with a reserve of 30 MiB, every arena on the device.
    MoeOffloadBudget budget = SmallBudget(430, 200);
    budget.floor_reserve_bytes = 20 * kMiB;
    budget.host_budget_bytes = 150 * kMiB;
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_EQ(plan.reserve_used, 30 * kMiB);
    EXPECT_EQ(CountOnDevice(plan), 4);
    EXPECT_EQ(plan.host_bytes, 0u);
    EXPECT_TRUE(plan.host_budget_met);
    EXPECT_EQ(plan.free_after, 30 * kMiB);
  }
  {
    // The search for the reserve ends for any range of it: a saturated
    // reserve, no floor and no granule. A 100 MiB arena the host budget does
    // not take is on the device with 900 of 1000 MiB reserved at most.
    for (const uint64_t granule : {uint64_t{0}, uint64_t{1}, 2 * kMiB}) {
      MoeOffloadBudget budget;
      budget.free_bytes = 1000 * kMiB;
      budget.reserve_bytes = kMaxU64;
      budget.floor_reserve_bytes = 0;
      budget.granule_bytes = granule;
      budget.host_budget_bytes = 1;
      const MoeOffloadPlan plan =
          PlanMoeOffload(budget, MoePlacementForce::kNone,
                         std::vector<MoeOffloadArena>(1, SmallArena()));
      EXPECT_EQ(plan.tier, 2) << granule;
      EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1})) << granule;
      EXPECT_EQ(plan.reserve_used, 900 * kMiB) << granule;
      EXPECT_EQ(plan.host_bytes, 0u) << granule;
      EXPECT_TRUE(plan.host_budget_met) << granule;
      EXPECT_EQ(plan.free_after, 900 * kMiB) << granule;
    }
  }
  {
    // Host bytes outside the plan count: with 100 MiB of them no arena may
    // be hosted, and four do not fit the device even at the floor; the last
    // resort picks the first valid of tiers 2, 1, 0 at the floor (tier 2).
    MoeOffloadBudget budget = SmallBudget(410, 200);
    budget.floor_reserve_bytes = 20 * kMiB;
    budget.host_budget_bytes = 150 * kMiB;
    budget.host_used_bytes = 100 * kMiB;
    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    EXPECT_EQ(plan.tier, 2);
    EXPECT_FALSE(plan.host_budget_met);
    EXPECT_EQ(plan.reserve_used, 20 * kMiB);
    EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 0, 16, 16}));
    EXPECT_EQ(plan.prefetch_bytes, 100 * kMiB);
    EXPECT_EQ(plan.host_bytes, 300 * kMiB);
  }
  {
    // floor == reserve: no reserve lowering; last resort takes the first valid
    // of tiers 2, 1, 0 at the floor with host_budget_met false.
    {
      MoeOffloadBudget budget = SmallBudget(250, 100);
      budget.host_budget_bytes = 250 * kMiB;
      const MoeOffloadPlan plan =
          PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
      EXPECT_EQ(plan.tier, 2);
      EXPECT_FALSE(plan.host_budget_met);
      EXPECT_EQ(plan.reserve_used, 100 * kMiB);
      EXPECT_EQ(CountOnDevice(plan), 0);
      EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{4, 4, 4, 4}));
      EXPECT_EQ(plan.prefetch_bytes, 100 * kMiB);
      EXPECT_EQ(plan.host_bytes, 400 * kMiB);
      EXPECT_EQ(plan.free_after, 102 * kMiB);
    }
    {
      MoeOffloadBudget budget = SmallBudget(200, 100);
      budget.host_budget_bytes = 250 * kMiB;
      const MoeOffloadPlan plan =
          PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
      EXPECT_EQ(plan.tier, 1);
      EXPECT_FALSE(plan.host_budget_met);
      EXPECT_EQ(plan.reserve_used, 100 * kMiB);
      EXPECT_EQ(CountOnDevice(plan), 0);
      EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{10, 10, 10, 10}));
      EXPECT_EQ(plan.prefetch_bytes, 0u);
      EXPECT_EQ(plan.host_bytes, 400 * kMiB);
    }
    {
      MoeOffloadBudget budget = SmallBudget(120, 100);
      budget.host_budget_bytes = 250 * kMiB;
      const MoeOffloadPlan plan =
          PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
      EXPECT_EQ(plan.tier, 0);
      EXPECT_FALSE(plan.host_budget_met);
      EXPECT_EQ(plan.reserve_used, 100 * kMiB);
      EXPECT_EQ(CountOnDevice(plan), 0);
      EXPECT_EQ(plan.stage_slots, (std::vector<int32_t>{0, 0, 0, 0}));
      EXPECT_TRUE(plan.pinned_ok);
    }
  }
}

TEST(MoeOffloadPlanTest, SpreadKeepsCountsAndFirst) {
  // Arenas of one class without buffers: `on_device` of them fit.
  const auto spread = [](int count, int on_device, bool spread) {
    MoeOffloadArena arena;
    arena.device_bytes = 100 * kMiB;
    arena.host_bytes = 100 * kMiB;
    MoeOffloadBudget budget;
    budget.free_bytes = static_cast<uint64_t>(on_device) * 100 * kMiB;
    budget.spread = spread;
    return PlanMoeOffload(budget, MoePlacementForce::kNone,
                          std::vector<MoeOffloadArena>(count, arena))
        .on_device;
  };
  const auto ordinals = [](const std::vector<uint8_t>& on_device,
                           uint8_t value) {
    std::vector<int> out;
    for (size_t i = 0; i < on_device.size(); ++i) {
      if (on_device[i] == value) out.push_back(static_cast<int>(i));
    }
    return out;
  };
  EXPECT_EQ(ordinals(spread(6, 3, false), 1), (std::vector<int>{0, 1, 2}));
  EXPECT_EQ(ordinals(spread(6, 3, true), 1), (std::vector<int>{0, 2, 4}));
  EXPECT_EQ(ordinals(spread(14, 5, true), 1),
            (std::vector<int>{0, 2, 5, 8, 11}));
  EXPECT_EQ(ordinals(spread(30, 20, true), 0),
            (std::vector<int>{2, 5, 8, 11, 14, 17, 20, 23, 26, 29}));
  // Nothing to space where every arena, or none, is on the device.
  EXPECT_EQ(ordinals(spread(5, 5, true), 1), (std::vector<int>{0, 1, 2, 3, 4}));
  EXPECT_TRUE(ordinals(spread(5, 0, true), 1).empty());

  // Two classes interleaved, an arena already on the device and a hosted one
  // that may not move: each class keeps its count and its first member on
  // the device, and the other two stay.
  MoeOffloadArena large;
  large.device_bytes = 100 * kMiB;
  large.host_bytes = 100 * kMiB;
  MoeOffloadArena small;
  small.device_bytes = 10 * kMiB;
  small.host_bytes = 1 * kMiB;
  MoeOffloadArena placed = large;
  placed.on_device = 1;
  MoeOffloadArena fixed = large;
  fixed.movable = 0;
  const std::vector<MoeOffloadArena> arenas = {
      large, small, placed, large, small, fixed, large, small, large, small};
  MoeOffloadBudget budget;
  // Two large arenas and one small one: hosting a large arena costs most.
  budget.free_bytes = 210 * kMiB;
  const MoeOffloadPlan packed =
      PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
  EXPECT_EQ(packed.on_device,
            (std::vector<uint8_t>{1, 1, 1, 1, 0, 0, 0, 0, 0, 0}));
  budget.spread = true;
  const MoeOffloadPlan spaced =
      PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
  EXPECT_EQ(spaced.on_device,
            (std::vector<uint8_t>{1, 1, 1, 0, 0, 0, 1, 0, 0, 0}));
  EXPECT_EQ(spaced.device_bytes, packed.device_bytes);
  EXPECT_EQ(spaced.host_bytes, packed.host_bytes);
  EXPECT_EQ(spaced.free_after, packed.free_after);
}

TEST(MoeOffloadPlanTest, ForcedHostAndDevice) {
  std::vector<MoeOffloadArena> arenas(3, SmallArena());
  arenas[1].on_device = 1;
  MoeOffloadArena fixed = SmallArena();
  fixed.movable = 0;
  arenas.push_back(fixed);
  // Neither the reserve nor the host budget counts when forced.
  MoeOffloadBudget budget = SmallBudget(10, 100);
  budget.host_budget_bytes = 1 * kMiB;
  budget.prefetch_min_hosted = 3;
  budget.spread = true;

  const MoeOffloadPlan host =
      PlanMoeOffload(budget, MoePlacementForce::kHost, arenas);
  EXPECT_EQ(host.on_device, (std::vector<uint8_t>{0, 1, 0, 0}));
  EXPECT_EQ(host.stage_slots, (std::vector<int32_t>{8, 0, 8, 0}));
  EXPECT_EQ(host.prefetch_bytes, 100 * kMiB);
  EXPECT_EQ(host.tier, 3);
  EXPECT_EQ(host.device_bytes, 0u);
  EXPECT_EQ(host.buffer_bytes, (2 * (4 + 16) + 100) * kMiB);
  EXPECT_EQ(host.host_bytes, 200 * kMiB);
  EXPECT_EQ(host.free_after, 0u);
  EXPECT_TRUE(host.host_budget_met);

  const MoeOffloadPlan device =
      PlanMoeOffload(budget, MoePlacementForce::kDevice, arenas);
  EXPECT_EQ(device.on_device, (std::vector<uint8_t>{1, 1, 1, 0}));
  EXPECT_EQ(device.stage_slots, (std::vector<int32_t>{0, 0, 0, 0}));
  EXPECT_EQ(device.prefetch_bytes, 0u);
  EXPECT_EQ(device.device_bytes, 200 * kMiB);
  EXPECT_EQ(device.buffer_bytes, 0u);
  EXPECT_EQ(device.host_bytes, 0u);

  EXPECT_TRUE(
      PlanMoeOffload(budget, MoePlacementForce::kNone, {}).on_device.empty());
}

TEST(MoeOffloadPlanTest, InvariantsRandomSweep) {
  std::mt19937_64 rng(20261211);
  const auto pick = [&rng](uint64_t low, uint64_t high) {
    return std::uniform_int_distribution<uint64_t>(low, high)(rng);
  };
  int lowered = 0;
  int unmet = 0;
  int tiers[4] = {0, 0, 0, 0};
  for (int trial = 0; trial < 3000; ++trial) {
    SCOPED_TRACE(testing::Message() << "trial " << trial);
    const uint64_t granule = trial % 5 == 0 ? 0 : 2 * kMiB;
    const int class_count = static_cast<int>(pick(1, 3));
    std::vector<MoeOffloadArena> classes;
    for (int c = 0; c < class_count; ++c) {
      MoeOffloadArena arena;
      arena.device_bytes = pick(8, 200) * kMiB + pick(0, 4096);
      arena.host_bytes = arena.device_bytes + pick(0, 16) * kMiB;
      arena.pinned_bytes = pick(0, 2) == 0 ? 0 : pick(1, 6) * kMiB;
      arena.prefetch_bytes = pick(0, 3) == 0 ? 0 : arena.host_bytes;
      if (pick(0, 4) != 0) {
        arena.max_slots = static_cast<int32_t>(pick(2, 16));
        arena.min_slots = static_cast<int32_t>(pick(1, arena.max_slots));
        arena.pref_slots =
            static_cast<int32_t>(pick(arena.min_slots, arena.max_slots));
        const uint64_t slot_bytes = pick(1, 3) * kMiB + pick(0, 999);
        for (int32_t s = 0; s <= arena.max_slots; ++s) {
          arena.stage_bytes.push_back(s == 0 ? 0 : 4096 + s * slot_bytes);
        }
      }
      classes.push_back(std::move(arena));
    }
    const bool first_run = pick(0, 1) == 1;
    const int count = static_cast<int>(pick(1, 40));
    std::vector<MoeOffloadArena> arenas;
    uint64_t total_device = 0;
    for (int i = 0; i < count; ++i) {
      MoeOffloadArena arena = classes[pick(0, class_count - 1)];
      if (first_run) {
        arena.on_device = pick(0, 2) == 0 ? 1 : 0;
        arena.movable = pick(0, 4) == 0 ? 0 : 1;
      }
      total_device += arena.device_bytes;
      arenas.push_back(std::move(arena));
    }
    MoeOffloadBudget budget;
    budget.granule_bytes = granule;
    budget.free_bytes = pick(0, total_device + 600 * kMiB);
    budget.reserve_bytes = pick(0, 700) * kMiB + pick(0, 1) * (kMiB / 2);
    budget.floor_reserve_bytes =
        first_run
            ? budget.reserve_bytes
            : std::min<uint64_t>(budget.reserve_bytes, pick(0, 300) * kMiB);
    budget.released_bytes = first_run ? pick(0, 300) * kMiB : 0;
    budget.host_budget_bytes =
        pick(0, 1) == 0 ? 0 : pick(1, total_device + 64 * kMiB);
    budget.host_used_bytes = pick(0, 3) == 0 ? pick(0, 100) * kMiB : 0;
    budget.prefetch_floor_bytes = pick(0, 4) == 0 ? pick(0, 220) * kMiB : 0;
    budget.prefetch_min_hosted = static_cast<int32_t>(pick(1, 3));
    budget.spread = pick(0, 1) == 1;

    const MoeOffloadPlan plan =
        PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
    ASSERT_EQ(plan.on_device.size(), arenas.size());
    ASSERT_EQ(plan.stage_slots.size(), arenas.size());
    ASSERT_TRUE(plan.exact);
    ASSERT_GE(plan.tier, 0);
    ASSERT_LE(plan.tier, 3);
    ++tiers[plan.tier];
    const auto round_up = [granule](uint64_t bytes) {
      return MoePlacementRoundUp(bytes, granule);
    };

    // The plan's sums are those of its places and slots.
    uint64_t device_bytes = 0;
    uint64_t buffer_bytes = 0;
    uint64_t host_bytes = budget.host_used_bytes;
    uint64_t prefetch_need = 0;
    uint64_t prefetch_cost = 0;
    int hosted_prefetchable = 0;
    for (size_t i = 0; i < arenas.size(); ++i) {
      const MoeOffloadArena& arena = arenas[i];
      const bool movable = arena.movable != 0 && arena.on_device == 0;
      const int32_t slots = plan.stage_slots[i];
      if (!movable) {
        // P2: the plan neither demotes nor moves what it may not.
        EXPECT_EQ(plan.on_device[i], arena.on_device) << "arena " << i;
        EXPECT_EQ(slots, 0) << "arena " << i;
        continue;
      }
      if (plan.on_device[i] != 0) {
        EXPECT_EQ(slots, 0) << "arena " << i;
        device_bytes += round_up(arena.device_bytes);
        continue;
      }
      host_bytes += arena.host_bytes;
      buffer_bytes += round_up(arena.pinned_bytes);
      // P3: the slots of a hosted arena.
      if (arena.stage_bytes.empty() || plan.tier == 0) {
        EXPECT_EQ(slots, 0) << "arena " << i;
      } else {
        EXPECT_GE(slots, plan.tier == 3 ? arena.pref_slots : arena.min_slots)
            << "arena " << i;
        EXPECT_LE(slots, arena.max_slots) << "arena " << i;
        buffer_bytes += round_up(arena.stage_bytes[slots]);
      }
      if (arena.prefetch_bytes > 0) {
        ++hosted_prefetchable;
        prefetch_need = std::max(prefetch_need, arena.prefetch_bytes);
        if (arena.prefetch_bytes > budget.prefetch_floor_bytes) {
          prefetch_cost =
              std::max(prefetch_cost, round_up(arena.prefetch_bytes));
        }
      }
    }
    // P4: the prefetch buffer.
    const bool want_prefetch =
        hosted_prefetchable > 0 && plan.tier >= 2 &&
        (budget.prefetch_min_hosted <= 1 ||
         hosted_prefetchable >= budget.prefetch_min_hosted);
    EXPECT_EQ(plan.prefetch_bytes > 0, want_prefetch);
    if (plan.prefetch_bytes > 0) {
      EXPECT_EQ(plan.prefetch_bytes, prefetch_need);
      buffer_bytes += prefetch_cost;
    }
    EXPECT_EQ(plan.device_bytes, device_bytes);
    EXPECT_EQ(plan.buffer_bytes, buffer_bytes);
    EXPECT_EQ(plan.host_bytes, host_bytes);
    const uint64_t available = budget.free_bytes + budget.released_bytes;
    const uint64_t used = device_bytes + buffer_bytes;
    EXPECT_EQ(plan.free_after, available > used ? available - used : 0);

    // P1: the reserve stays free and never falls below min(floor, reserve).
    const uint64_t effective_floor =
        std::min(budget.floor_reserve_bytes, budget.reserve_bytes);
    EXPECT_LE(plan.reserve_used, budget.reserve_bytes);
    EXPECT_GE(plan.reserve_used, effective_floor);
    // Nothing is placed past what the reserve leaves.
    if (plan.tier >= 1 || plan.pinned_ok) {
      EXPECT_GE(available, used);
      if (used != 0) EXPECT_GE(plan.free_after, plan.reserve_used);
    }
    if (plan.tier >= 1) EXPECT_TRUE(plan.pinned_ok);

    // P5: the host budget.
    if (budget.host_budget_bytes != 0 && plan.host_budget_met) {
      EXPECT_LE(plan.host_bytes, budget.host_budget_bytes);
    }
    if (!plan.host_budget_met) {
      ++unmet;
      EXPECT_EQ(plan.reserve_used, effective_floor);
      // Not met implies the tier is the first valid of 2, 1, 0 at the floor.
      MoeOffloadBudget at_floor = budget;
      at_floor.reserve_bytes = effective_floor;
      at_floor.floor_reserve_bytes = effective_floor;
      at_floor.host_budget_bytes = 0;
      const MoeOffloadPlan floor_plan =
          PlanMoeOffload(at_floor, MoePlacementForce::kNone, arenas);
      EXPECT_EQ(plan.tier, std::min<int32_t>(floor_plan.tier, 2));
      if (plan.tier == floor_plan.tier) {
        EXPECT_EQ(plan.on_device, floor_plan.on_device);
        EXPECT_EQ(plan.stage_slots, floor_plan.stage_slots);
      }
    }
    MoeOffloadBudget unlimited = budget;
    unlimited.host_budget_bytes = 0;
    const MoeOffloadPlan free_plan =
        PlanMoeOffload(unlimited, MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(free_plan.host_budget_met);
    EXPECT_EQ(free_plan.reserve_used, budget.reserve_bytes);
    if (plan.reserve_used < budget.reserve_bytes) {
      ++lowered;
      // Only a budget the plan at the reserve breaks lowers the reserve.
      ASSERT_NE(budget.host_budget_bytes, 0u);
      EXPECT_GT(free_plan.host_bytes, budget.host_budget_bytes);
    }
    if (budget.host_budget_bytes == 0 ||
        free_plan.host_bytes <= budget.host_budget_bytes) {
      EXPECT_EQ(plan.on_device, free_plan.on_device);
      EXPECT_EQ(plan.stage_slots, free_plan.stage_slots);
      EXPECT_EQ(plan.tier, free_plan.tier);
    }

    // P6: more free memory never hosts more bytes in the same tier, nor,
    // among arenas of one class, fewer arenas on the device.
    MoeOffloadBudget more = unlimited;
    more.free_bytes += pick(1, 300) * kMiB;
    const MoeOffloadPlan more_plan =
        PlanMoeOffload(more, MoePlacementForce::kNone, arenas);
    EXPECT_GE(more_plan.tier, free_plan.tier);
    if (more_plan.tier == free_plan.tier &&
        (more_plan.prefetch_bytes > 0) == (free_plan.prefetch_bytes > 0)) {
      EXPECT_LE(more_plan.host_bytes, free_plan.host_bytes);
      if (class_count == 1) {
        EXPECT_GE(CountOnDevice(more_plan), CountOnDevice(free_plan));
      }
    }

    // A floor above the reserve clamps to min(floor, reserve).
    if (trial % 10 == 0 && budget.host_budget_bytes != 0) {
      MoeOffloadBudget above = budget;
      above.floor_reserve_bytes =
          MoePlacementSatAdd(budget.reserve_bytes, 64 * kMiB);
      const MoeOffloadPlan clamped =
          PlanMoeOffload(above, MoePlacementForce::kNone, arenas);
      EXPECT_EQ(clamped.reserve_used,
                std::min(above.floor_reserve_bytes, above.reserve_bytes));
      if (!clamped.host_budget_met) {
        EXPECT_EQ(clamped.tier, std::min<int32_t>(free_plan.tier, 2));
      }
    }

    // All-device completion invariant on first-run budgets.
    if (first_run && trial % 4 == 0) {
      MoeOffloadBudget all_dev = budget;
      all_dev.all_device_floor_bytes = 96 * kMiB;
      const MoeOffloadPlan completed =
          PlanMoeOffload(all_dev, MoePlacementForce::kNone, arenas);
      bool any_mov = false;
      bool has_fixed_host = false;
      uint64_t mov_dev_bytes = 0;
      for (const MoeOffloadArena& a : arenas) {
        if (a.movable != 0 && a.on_device == 0) {
          any_mov = true;
          mov_dev_bytes =
              MoePlacementSatAdd(mov_dev_bytes, round_up(a.device_bytes));
        } else if (a.on_device == 0) {
          has_fixed_host = true;
        }
      }
      const bool should_complete =
          all_dev.all_device_floor_bytes <= all_dev.reserve_bytes && any_mov &&
          !has_fixed_host && available >= mov_dev_bytes &&
          available - mov_dev_bytes >= all_dev.all_device_floor_bytes;
      if (should_complete) {
        EXPECT_EQ(CountOnDevice(completed), static_cast<int>(arenas.size()));
        EXPECT_EQ(completed.buffer_bytes, 0u);
        EXPECT_EQ(completed.prefetch_bytes, 0u);
        EXPECT_EQ(completed.reserve_used, all_dev.all_device_floor_bytes);
        EXPECT_GE(completed.free_after, all_dev.all_device_floor_bytes);
      } else {
        EXPECT_EQ(completed.on_device, plan.on_device);
        EXPECT_EQ(completed.stage_slots, plan.stage_slots);
        EXPECT_EQ(completed.reserve_used, plan.reserve_used);
      }
    }
  }
  // The sweep reaches every tier and both outcomes of the host budget.
  EXPECT_GT(tiers[0], 0);
  EXPECT_GT(tiers[1], 0);
  EXPECT_GT(tiers[2], 0);
  EXPECT_GT(tiers[3], 0);
  EXPECT_GT(lowered, 0);
  EXPECT_GT(unmet, 0);
}

TEST(MoeOffloadPlanTest, PrefetchMinHostedEnforcedAcrossClasses) {
  // Without prefetch, hosting arenas 0 and 1 keeps arena 2 on device (2 hosted
  // prefetchable >= prefetch_min_hosted = 2). Charging prefetch makes that
  // infeasible, so the planner keeps arena 0 on device instead and hosts
  // arenas 1 and 2. Arena 1 is then the only hosted prefetchable arena
  // (1 < prefetch_min_hosted = 2), so no prefetch buffer should be allocated
  // or charged.
  MoeOffloadArena a0;
  a0.device_bytes = 190 * kMiB;
  a0.host_bytes = 190 * kMiB;
  a0.prefetch_bytes = 200 * kMiB;
  MoeOffloadArena a1;
  a1.device_bytes = 20 * kMiB;
  a1.host_bytes = 10 * kMiB;
  a1.prefetch_bytes = 10 * kMiB;
  MoeOffloadArena a2;
  a2.device_bytes = 200 * kMiB;
  a2.host_bytes = 205 * kMiB;
  a2.prefetch_bytes = 0;

  MoeOffloadBudget budget;
  budget.free_bytes = 200 * kMiB;
  budget.prefetch_min_hosted = 2;

  const MoeOffloadPlan plan =
      PlanMoeOffload(budget, MoePlacementForce::kNone, {a0, a1, a2});
  EXPECT_EQ(plan.tier, 3);
  EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 0, 0}));
  EXPECT_EQ(plan.prefetch_bytes, 0u);
  EXPECT_EQ(plan.buffer_bytes, 0u);
  EXPECT_EQ(plan.host_bytes, 215 * kMiB);
}

TEST(MoeOffloadPlanTest, PrefetchMinHostedMonotoneWithFreeMemory) {
  // With prefetch_min_hosted = 2, raising free_bytes from 200 MiB to 210 MiB
  // makes placing non-prefetchable arenas {2, 3} on device feasible without
  // prefetch (leaving {0, 1} hosted, count 2 >= 2), while charging prefetch
  // makes {2, 3} infeasible. The planner must find {0, 2} on device
  // (1 hosted prefetchable < 2, no prefetch buffer, host_bytes = 240 MiB)
  // rather than regressing to {0, 1} on device (host_bytes = 290 MiB).
  MoeOffloadArena pf;
  pf.device_bytes = 100 * kMiB;
  pf.host_bytes = 100 * kMiB;
  pf.prefetch_bytes = 150 * kMiB;
  MoeOffloadArena np2;
  np2.device_bytes = 110 * kMiB;
  np2.host_bytes = 150 * kMiB;
  MoeOffloadArena np3;
  np3.device_bytes = 100 * kMiB;
  np3.host_bytes = 140 * kMiB;
  const std::vector<MoeOffloadArena> arenas = {pf, pf, np2, np3};

  MoeOffloadBudget smaller;
  smaller.free_bytes = 200 * kMiB;
  smaller.prefetch_min_hosted = 2;
  const MoeOffloadPlan smaller_plan =
      PlanMoeOffload(smaller, MoePlacementForce::kNone, arenas);

  MoeOffloadBudget larger = smaller;
  larger.free_bytes = 210 * kMiB;
  const MoeOffloadPlan larger_plan =
      PlanMoeOffload(larger, MoePlacementForce::kNone, arenas);

  EXPECT_EQ(smaller_plan.tier, 3);
  EXPECT_EQ(larger_plan.tier, 3);
  EXPECT_EQ(smaller_plan.prefetch_bytes, 0u);
  EXPECT_EQ(larger_plan.prefetch_bytes, 0u);
  EXPECT_LE(larger_plan.host_bytes, smaller_plan.host_bytes);
  EXPECT_EQ(larger_plan.host_bytes, 240 * kMiB);
}

TEST(MoeOffloadPlanTest, PrefetchFloorCountsTowardPrefetchMinHosted) {
  // An arena with 0 < prefetch_bytes <= prefetch_floor_bytes adds zero extra
  // prefetch device cost, yet still counts toward prefetch_min_hosted.
  MoeOffloadArena small_pf;
  small_pf.device_bytes = 100 * kMiB;
  small_pf.host_bytes = 100 * kMiB;
  small_pf.prefetch_bytes = 40 * kMiB;
  MoeOffloadArena large_pf;
  large_pf.device_bytes = 100 * kMiB;
  large_pf.host_bytes = 100 * kMiB;
  large_pf.prefetch_bytes = 120 * kMiB;
  MoeOffloadArena np;
  np.device_bytes = 100 * kMiB;
  np.host_bytes = 150 * kMiB;

  MoeOffloadBudget budget;
  budget.free_bytes = 100 * kMiB;
  budget.prefetch_floor_bytes = 50 * kMiB;
  budget.prefetch_min_hosted = 2;

  // Hosting both small_pf and large_pf (2 >= prefetch_min_hosted) would charge
  // 120 MiB for large_pf, exceeding free_bytes = 100 MiB, so np cannot take the
  // device slot. Putting small_pf (earliest load index) on device hosts
  // large_pf and np: one hosted prefetchable arena (1 < 2), so 0 prefetch
  // bytes, with host_bytes = 250 MiB.
  const MoeOffloadPlan plan = PlanMoeOffload(
      budget, MoePlacementForce::kNone, {small_pf, large_pf, np});
  EXPECT_EQ(plan.tier, 3);
  EXPECT_EQ(plan.on_device, (std::vector<uint8_t>{1, 0, 0}));
  EXPECT_EQ(plan.prefetch_bytes, 0u);
  EXPECT_EQ(plan.buffer_bytes, 0u);
  EXPECT_EQ(plan.host_bytes, 250 * kMiB);
}

TEST(MoeStageMathTest, SingleWaveSlotsAndWaves) {
  EXPECT_EQ(MoeStageSingleWaveSlots(1, 8, 128), 8);
  EXPECT_EQ(MoeStageSingleWaveSlots(5, 8, 128), 40);
  EXPECT_EQ(MoeStageSingleWaveSlots(8, 8, 128), 64);
  EXPECT_EQ(MoeStageSingleWaveSlots(5, 2, 16), 10);
  EXPECT_EQ(MoeStageSingleWaveSlots(5, 8, 32), 32);
  EXPECT_EQ(MoeStageSingleWaveSlots(9, 8, 128), 64);
  EXPECT_EQ(MoeStageSingleWaveSlots(5, 0, 128), 0);
  EXPECT_EQ(MoeStageSingleWaveSlots(0, 8, 128), 8);
  EXPECT_EQ(MoeStageSingleWaveSlots(1, 65, 128), 0);
  EXPECT_EQ(MoeStageSingleWaveSlots(1, 9, 8), 0);
  EXPECT_EQ(MoeStageSingleWaveSlots(kMoeDefaultStageRows, 8, 128), 40);

  // rows, top_k, experts, slots, grouped.
  EXPECT_EQ(MoeStageWaves(1, 8, 128, 8, false), 1);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 40, true), 1);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 39, true), 2);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 20, true), 2);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 19, true), 3);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 8, true), 5);
  EXPECT_EQ(MoeStageWaves(8, 8, 128, 64, true), 1);
  EXPECT_EQ(MoeStageWaves(8, 8, 128, 63, true), 2);
  EXPECT_EQ(MoeStageWaves(8, 8, 128, 8, true), 8);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 39, false), 2);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 16, false), 3);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 8, false), 5);
  EXPECT_EQ(MoeStageWaves(8, 8, 128, 24, false), 3);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 24, false), 2);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 23, false), 3);
  EXPECT_EQ(MoeStageWaves(8, 8, 32, 32, true), 1);
  EXPECT_EQ(MoeStageWaves(8, 8, 48, 40, true), 2);
  EXPECT_EQ(MoeStageWaves(5, 8, 128, 7, true), 0);
  EXPECT_EQ(MoeStageWaves(9, 8, 128, 64, true), 0);
  EXPECT_EQ(MoeStageWaves(0, 8, 128, 8, true), 0);
  EXPECT_EQ(MoeStageWaves(1, 0, 128, 8, true), 0);
  EXPECT_EQ(MoeStageWaves(1, 8, 128, 65, true), 0);
  EXPECT_EQ(MoeStageWaves(1, 8, 16, 17, false), 0);
  // The single-wave slots take their rows in one wave, grouped or not.
  for (int32_t rows = 1; rows <= kMoeStageMaxRows; ++rows) {
    for (const int32_t experts : {8, 16, 48, 128}) {
      const int32_t slots = MoeStageSingleWaveSlots(rows, 8, experts);
      EXPECT_EQ(MoeStageWaves(rows, 8, experts, slots, true),
                rows * 8 <= 64 || experts <= 64 ? 1 : 2)
          << rows << " rows, " << experts << " experts";
      EXPECT_GE(MoeStageWaves(rows, 8, experts, slots, false), 1);
    }
  }
}

TEST(MoePromotionHeadroomTest, Telemetry128kAnd256k) {
  // The hosted arenas of two first runs, without device buffers, and the
  // free bytes measured there: the promotions a margin of +512 MiB allows
  // against those of -128 MiB.
  const auto promote = [](int hosted, uint64_t free_mib, int64_t margin_mib,
                          int* promoted) {
    const std::vector<MoeArenaCost> arenas(
        hosted, MoeArenaCost{kVectorArenaBytes, kVectorArenaBytes, 0, 0, 0});
    const MoePlacementResult result = PlanMoePromotion(
        free_mib * kMiB, margin_mib * static_cast<int64_t>(kMiB),
        kVectorGranule, std::vector<uint8_t>(hosted, 0), arenas);
    *promoted = static_cast<int>(
        std::count(result.on_device.begin(), result.on_device.end(), 1));
    return result.free_after;
  };
  int promoted = 0;
  EXPECT_EQ(promote(12, 3551, kMoeDefaultPromoteHeadroomMb, &promoted),
            765 * kMiB);
  EXPECT_EQ(promoted, 7);
  EXPECT_EQ(promote(12, 3551, -128, &promoted), 0u);
  EXPECT_EQ(promoted, 9);
  EXPECT_EQ(promote(27, 6831, kMoeDefaultPromoteHeadroomMb, &promoted),
            861 * kMiB);
  EXPECT_EQ(promoted, 15);
  EXPECT_EQ(promote(27, 6831, -128, &promoted), 65 * kMiB);
  EXPECT_EQ(promoted, 17);
  EXPECT_EQ(kMoeDefaultPromoteHeadroomMb, 512);
}

TEST(MoePostAllocEstimateTest, ModelAndDeviceHints) {
  EXPECT_EQ(MoePostAllocEstimateBytes(512 * kMiB, false, 768 * kMiB),
            832 * kMiB);
  EXPECT_EQ(MoePostAllocEstimateBytes(5661 * kMiB, false, 0),
            6624 * kMiB + 5 * kMiB / 8);
  EXPECT_EQ(MoePostAllocEstimateBytes(2830 * kMiB, true, 768 * kMiB),
            4207 * kMiB + 3 * kMiB / 4);
  EXPECT_EQ(MoePostAllocEstimateBytes(2830 * kMiB, true, 0),
            MoePostAllocEstimateBytes(2830 * kMiB, false, 0));
  EXPECT_EQ(MoePostAllocEstimateBytes(0, false, 768 * kMiB), 0u);
  EXPECT_EQ(MoePostAllocEstimateBytes(0, true, 768 * kMiB), 0u);
  EXPECT_EQ(MoePostAllocEstimateBytes(kMaxU64, false, 0), kMaxU64);
  EXPECT_EQ(MoePostAllocEstimateBytes(kMaxU64 - 1, true, kMaxU64), kMaxU64);
  EXPECT_EQ(MoePostAllocEstimateBytes(8, true, kMaxU64), kMaxU64);
  EXPECT_EQ(
      MoePostAllocEstimateBytes(
          1 * kGiB, true, MoePlacementMbToBytes(kMoeDefaultPostAllocExtraMb)),
      (1024 + 128 + 256 + 768) * kMiB);
}

TEST(MoeHostBudgetTest, AutoBudget) {
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(16558211072ull), 7205363712ull);
  EXPECT_LE(17 * kVectorArenaBytes, 7205363712ull);
  EXPECT_GT(18 * kVectorArenaBytes, 7205363712ull);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(16 * kGiB), 7 * kGiB);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(32 * kGiB), 15 * kGiB);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(64 * kGiB), 31 * kGiB);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(4 * kGiB), 1 * kGiB);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(2 * kGiB), 512 * kMiB);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(2 * kGiB + 2), 1u);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(0), 0u);
  EXPECT_EQ(MoeHostPinnedAutoBudgetBytes(kMaxU64),
            kMaxU64 / 2 - kMoeHostPinnedMarginBytes);
}

// A limit of 2776 MiB over arenas of the reference vectors: seven of them
// are page-locked and the eighth is refused.
TEST(MoeHostAllocLimitTest, AdmitsTheArenasUpToTheLimit) {
  const int64_t limit = MoeHostAllocLimitBytes(2776);
  ASSERT_EQ(limit, static_cast<int64_t>(2776 * kMiB));
  uint64_t locked = 0;
  int admitted = 0;
  for (int arena = 0; arena < 10; ++arena) {
    if (MoeHostAllocOverLimit(limit, locked, kVectorArenaBytes)) break;
    locked += kVectorArenaBytes;
    ++admitted;
  }
  EXPECT_EQ(admitted, 7);
  EXPECT_EQ(locked, 7 * kVectorArenaBytes);
  // The eighth is refused, and so is every arena after it.
  EXPECT_TRUE(MoeHostAllocOverLimit(limit, 7 * kVectorArenaBytes,
                                    kVectorArenaBytes));
  EXPECT_TRUE(MoeHostAllocOverLimit(limit, 8 * kVectorArenaBytes,
                                    kVectorArenaBytes));
  // An arena that ends at the limit is admitted, a byte more is not.
  EXPECT_FALSE(MoeHostAllocOverLimit(limit, 2776 * kMiB - kVectorArenaBytes,
                                     kVectorArenaBytes));
  EXPECT_TRUE(MoeHostAllocOverLimit(limit, 2776 * kMiB - kVectorArenaBytes + 1,
                                    kVectorArenaBytes));
}

TEST(MoeHostAllocLimitTest, ANegativeLimitRefusesNothing) {
  EXPECT_FALSE(MoeHostAllocOverLimit(-1, 0, kVectorArenaBytes));
  EXPECT_FALSE(MoeHostAllocOverLimit(-1, 30 * kVectorArenaBytes,
                                     kVectorArenaBytes));
  EXPECT_FALSE(MoeHostAllocOverLimit(-1, kMaxU64, kMaxU64));
  EXPECT_FALSE(MoeHostAllocOverLimit(std::numeric_limits<int64_t>::min(),
                                     kMaxU64, kMaxU64));
}

TEST(MoeHostAllocLimitTest, ALimitOfZeroRefusesEveryArena) {
  EXPECT_TRUE(MoeHostAllocOverLimit(0, 0, 1));
  EXPECT_TRUE(MoeHostAllocOverLimit(0, 0, kVectorArenaBytes));
  EXPECT_TRUE(MoeHostAllocOverLimit(0, kVectorArenaBytes, kVectorArenaBytes));
}

TEST(MoeHostAllocLimitTest, DoesNotOverflow) {
  constexpr int64_t kMaxLimit = std::numeric_limits<int64_t>::max();
  const int64_t limit = MoeHostAllocLimitBytes(2776);
  EXPECT_TRUE(MoeHostAllocOverLimit(kMaxLimit, kMaxU64, kMaxU64));
  EXPECT_TRUE(MoeHostAllocOverLimit(kMaxLimit, 0, kMaxU64));
  EXPECT_TRUE(MoeHostAllocOverLimit(kMaxLimit, kMaxU64, 1));
  EXPECT_TRUE(MoeHostAllocOverLimit(limit, kMaxU64, kVectorArenaBytes));
  EXPECT_FALSE(MoeHostAllocOverLimit(kMaxLimit, 0, kVectorArenaBytes));
  EXPECT_TRUE(MoeHostAllocOverLimit(kMaxLimit, 0, uint64_t{1} << 63));
  EXPECT_FALSE(
      MoeHostAllocOverLimit(kMaxLimit, 0, static_cast<uint64_t>(kMaxLimit)));
}

TEST(MoeHostAllocLimitTest, LimitBytesFromMegabytes) {
  EXPECT_EQ(MoeHostAllocLimitBytes(-1), -1);
  EXPECT_EQ(MoeHostAllocLimitBytes(std::numeric_limits<int64_t>::min()), -1);
  EXPECT_EQ(MoeHostAllocLimitBytes(0), 0);
  EXPECT_EQ(MoeHostAllocLimitBytes(1), int64_t{1} << 20);
  constexpr int64_t kMaxMb = std::numeric_limits<int64_t>::max() >> 20;
  EXPECT_EQ(MoeHostAllocLimitBytes(kMaxMb), kMaxMb << 20);
  EXPECT_EQ(MoeHostAllocLimitBytes(kMaxMb + 1),
            std::numeric_limits<int64_t>::max());
  EXPECT_EQ(MoeHostAllocLimitBytes(std::numeric_limits<int64_t>::max()),
            std::numeric_limits<int64_t>::max());
}

// Three arenas that went to the device instead of host memory left 3523 MiB
// free where the plan reserved 4287.625 MiB.
TEST(MoeReserveShortfallTest, IsWhatTheFreeMemoryLacksOfTheReserve) {
  const uint64_t reserve = 4287 * kMiB + 5 * kMiB / 8;
  EXPECT_EQ(MoeReserveShortfallBytes(3523 * kMiB, reserve),
            764 * kMiB + 5 * kMiB / 8);
  EXPECT_EQ(MoeReserveShortfallBytes(reserve, reserve), 0u);
  EXPECT_EQ(MoeReserveShortfallBytes(reserve + 1, reserve), 0u);
  EXPECT_EQ(MoeReserveShortfallBytes(reserve - 1, reserve), 1u);
  EXPECT_EQ(MoeReserveShortfallBytes(0, reserve), reserve);
  EXPECT_EQ(MoeReserveShortfallBytes(kMaxU64, 0), 0u);
  EXPECT_EQ(MoeReserveShortfallBytes(0, kMaxU64), kMaxU64);
}

TEST(MoePlacementTest, ForeignPendingSaturatesWithoutUnderflow) {
  EXPECT_EQ(MoeFreeAfterPending(0, 0), 0u);
  EXPECT_EQ(MoeFreeAfterPending(1024 * kMiB, 0), 1024 * kMiB);
  EXPECT_EQ(MoeFreeAfterPending(1024 * kMiB, 300 * kMiB), 724 * kMiB);
  EXPECT_EQ(MoeFreeAfterPending(1024 * kMiB, 1024 * kMiB), 0u);
  EXPECT_EQ(MoeFreeAfterPending(1024 * kMiB, 1024 * kMiB + 1), 0u);
  EXPECT_EQ(MoeFreeAfterPending(0, 1), 0u);
  EXPECT_EQ(MoeFreeAfterPending(0, kMaxU64), 0u);
  EXPECT_EQ(MoeFreeAfterPending(1, kMaxU64), 0u);
  EXPECT_EQ(MoeFreeAfterPending(kMaxU64, 0), kMaxU64);
  EXPECT_EQ(MoeFreeAfterPending(kMaxU64, 1), kMaxU64 - 1);
  EXPECT_EQ(MoeFreeAfterPending(kMaxU64, kMaxU64), 0u);
}

TEST(MoePlacementTest, ForeignPendingReducesLoadAndPromotionCapacity) {
  constexpr uint64_t kGranule = 2 * kMiB;
  constexpr uint64_t kArena = 400 * kMiB;
  constexpr uint64_t kHeadroom = 512 * kMiB;
  const std::vector<MoeArenaCost> arenas(
      4, MoeArenaCost{kArena, kArena, /*host_stage_bytes=*/0,
                      /*host_prefetch_bytes=*/0, /*pinned_device=*/0});

  // Raw free VRAM fits all 4 arenas plus 512 MiB headroom (2112 MiB total).
  const uint64_t raw_free = 4 * kArena + kHeadroom;
  const MoePlacementResult no_pending = PlanMoePlacementV2(
      MoePlacementBudgetV2{MoeFreeAfterPending(raw_free, 0), kHeadroom, 0, 0,
                           kGranule},
      MoePlacementForce::kNone, arenas);
  EXPECT_EQ(no_pending.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));

  // 500 MiB of foreign pending activation arenas forces 2 arenas to host so
  // both the headroom and foreign arenas remain covered.
  const uint64_t foreign_pending = 500 * kMiB;
  const MoePlacementResult with_pending = PlanMoePlacementV2(
      MoePlacementBudgetV2{MoeFreeAfterPending(raw_free, foreign_pending),
                           kHeadroom, 0, 0, kGranule},
      MoePlacementForce::kNone, arenas);
  EXPECT_EQ(with_pending.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));

  // First-run promotion with the same foreign pending also stops at 2 arenas
  // instead of promoting the remaining 2 into foreign engines' budget.
  const uint64_t promo_raw_free = 2 * kArena + kHeadroom;
  const MoePlacementResult promo_no_pending = PlanMoePromotion(
      MoeFreeAfterPending(promo_raw_free, 0), static_cast<int64_t>(kHeadroom),
      kGranule, std::vector<uint8_t>{1, 1, 0, 0}, arenas);
  EXPECT_EQ(promo_no_pending.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));

  const MoePlacementResult promo_with_pending = PlanMoePromotion(
      MoeFreeAfterPending(promo_raw_free, foreign_pending),
      static_cast<int64_t>(kHeadroom), kGranule,
      std::vector<uint8_t>{1, 1, 0, 0}, arenas);
  EXPECT_EQ(promo_with_pending.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));

  // Foreign pending exceeding raw free saturates to 0 and keeps all unpinned
  // arenas hosted.
  const MoePlacementResult saturated = PlanMoePlacementV2(
      MoePlacementBudgetV2{MoeFreeAfterPending(raw_free, raw_free + kGiB),
                           kHeadroom, 0, 0, kGranule},
      MoePlacementForce::kNone, arenas);
  EXPECT_EQ(saturated.on_device, (std::vector<uint8_t>{0, 0, 0, 0}));
}

TEST(MoePlacementTest, ForeignPendingGuardsAllDeviceCompletion) {
  constexpr uint64_t kGranule = 2 * kMiB;
  constexpr uint64_t kArena = 400 * kMiB;
  std::vector<MoeOffloadArena> arenas(2);
  for (MoeOffloadArena& a : arenas) {
    a.device_bytes = kArena;
    a.host_bytes = kArena;
    a.on_device = 0;
    a.movable = 1;
  }

  // Raw free = 2 * 400 + 200 = 1000 MiB: below 512 MiB reserve, but above the
  // 96 MiB all-device floor so without foreign pending both arenas promote.
  const uint64_t raw_free = 1000 * kMiB;
  MoeOffloadBudget budget;
  budget.free_bytes = MoeFreeAfterPending(raw_free, 0);
  budget.reserve_bytes = 512 * kMiB;
  budget.floor_reserve_bytes = 512 * kMiB;
  budget.all_device_floor_bytes = 96 * kMiB;
  budget.granule_bytes = kGranule;

  const MoeOffloadPlan without_pending =
      PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
  EXPECT_EQ(without_pending.on_device, (std::vector<uint8_t>{1, 1}));

  // With 300 MiB of foreign pending arenas, effective free drops to 700 MiB,
  // blocking all-device completion so the foreign engine will not OOM.
  budget.free_bytes = MoeFreeAfterPending(raw_free, 300 * kMiB);
  const MoeOffloadPlan with_pending =
      PlanMoeOffload(budget, MoePlacementForce::kNone, arenas);
  EXPECT_EQ(with_pending.on_device, (std::vector<uint8_t>{0, 0}));
}

TEST(MoePlacementTest, ForeignPendingModeParsing) {
  EXPECT_EQ(ParseMoeForeignPendingMode(nullptr), MoeForeignPendingMode::kAuto);
  EXPECT_EQ(ParseMoeForeignPendingMode(""), MoeForeignPendingMode::kAuto);
  EXPECT_EQ(ParseMoeForeignPendingMode("auto"), MoeForeignPendingMode::kAuto);
  EXPECT_EQ(ParseMoeForeignPendingMode("0"), MoeForeignPendingMode::kOff);
  EXPECT_EQ(ParseMoeForeignPendingMode("1"), MoeForeignPendingMode::kOn);
  EXPECT_EQ(ParseMoeForeignPendingMode("true"), MoeForeignPendingMode::kOn);
  EXPECT_EQ(ParseMoeForeignPendingMode("on"), MoeForeignPendingMode::kOn);
  EXPECT_EQ(ParseMoeForeignPendingMode("AUTO"), MoeForeignPendingMode::kOn);
  EXPECT_EQ(ParseMoeForeignPendingMode("00"), MoeForeignPendingMode::kOn);
}

TEST(MoePlacementTest, ForeignPendingModeAutoRequiresSharedArenaPlans) {
  constexpr uint64_t kPending = 450 * kMiB;
  // LLM-only processes (including MTP drafters and multi-slot decode) hold no
  // share-process-arena plans, so auto mode subtracts 0.
  EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kAuto,
                                        /*shared_arena_plans=*/false,
                                        /*manual_reserve=*/false, kPending),
            0u);
  EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kAuto,
                                        /*shared_arena_plans=*/false,
                                        /*manual_reserve=*/false, kMaxU64),
            0u);

  // Omni processes with diffusion-policy aux engines carry share-process-arena
  // plans, so auto mode subtracts pending bytes.
  EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kAuto,
                                        /*shared_arena_plans=*/true,
                                        /*manual_reserve=*/false, kPending),
            kPending);
  EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kAuto,
                                        /*shared_arena_plans=*/true,
                                        /*manual_reserve=*/false, 0u),
            0u);
  EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kAuto,
                                        /*shared_arena_plans=*/true,
                                        /*manual_reserve=*/false, kMaxU64),
            kMaxU64);
}

TEST(MoePlacementTest, ForeignPendingModeOffAndManualReserveAlwaysZero) {
  constexpr uint64_t kPending = 512 * kMiB;
  for (bool shared : {false, true}) {
    for (bool manual : {false, true}) {
      EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kOff, shared,
                                            manual, kPending),
                0u);
    }
    for (MoeForeignPendingMode mode :
         {MoeForeignPendingMode::kAuto, MoeForeignPendingMode::kOff,
          MoeForeignPendingMode::kOn}) {
      EXPECT_EQ(MoeForeignPendingToSubtract(mode, shared,
                                            /*manual_reserve=*/true, kPending),
                0u);
    }
  }
}

TEST(MoePlacementTest, ForeignPendingModeOnEngagesWithoutSharedArenaPlans) {
  constexpr uint64_t kPending = 300 * kMiB;
  EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kOn,
                                        /*shared_arena_plans=*/false,
                                        /*manual_reserve=*/false, kPending),
            kPending);
  EXPECT_EQ(MoeForeignPendingToSubtract(MoeForeignPendingMode::kOn,
                                        /*shared_arena_plans=*/true,
                                        /*manual_reserve=*/false, kPending),
            kPending);
  EXPECT_EQ(MoeFreeAfterPending(1000 * kMiB,
                                MoeForeignPendingToSubtract(
                                    MoeForeignPendingMode::kOn,
                                    /*shared_arena_plans=*/false,
                                    /*manual_reserve=*/false, kPending)),
            700 * kMiB);
}

}  // namespace
}  // namespace litert::nvidia
