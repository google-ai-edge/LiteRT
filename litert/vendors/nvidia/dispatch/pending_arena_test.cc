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

#include "litert/vendors/nvidia/dispatch/pending_arena.h"

#include <cstdint>
#include <limits>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

TEST(PendingArenaLedgerTest, EmptyAndSingleOwnerExcludesSelf) {
  PendingArenaLedger ledger;
  int owner_a = 0;
  int owner_b = 0;

  EXPECT_EQ(ledger.PendingExcluding(&owner_a), 0u);
  EXPECT_EQ(ledger.PendingExcluding(nullptr), 0u);

  // Single-model process: own private and shared pending bytes are excluded.
  ledger.Update(&owner_a, 650 * kMiB, 0);
  ledger.UpdateShared(&owner_a, 475 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&owner_a), 0u);
  EXPECT_EQ(ledger.PendingExcluding(&owner_b), (650 + 475) * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(nullptr), (650 + 475) * kMiB);
}

TEST(PendingArenaLedgerTest,
     MultipleOwnersTrackWantMinusHaveAndShrinkOnAllocation) {
  PendingArenaLedger ledger;
  int vision = 0;
  int audio = 0;
  int llm = 0;

  // Two aux engines register arenas before their first run.
  ledger.Update(&vision, 200 * kMiB, 0);
  ledger.Update(&audio, 120 * kMiB, 0);
  ledger.Update(&llm, 650 * kMiB, 0);

  EXPECT_EQ(ledger.PendingExcluding(&llm), 320 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&vision), 770 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&audio), 850 * kMiB);

  // Partial growth of vision's arena shrinks its pending bytes.
  ledger.Update(&vision, 200 * kMiB, 80 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&llm), 240 * kMiB);

  // Full allocation (and over-allocation when a larger engine previously ran)
  // clamps to zero without underflow.
  ledger.Update(&vision, 200 * kMiB, 200 * kMiB);
  ledger.Update(&audio, 120 * kMiB, 250 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&llm), 0u);

  // Registering a larger engine later re-introduces only the delta above have.
  ledger.Update(&vision, 350 * kMiB, 200 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&llm), 150 * kMiB);

  // Unregistering that larger engine lowers want back below have.
  ledger.Update(&vision, 150 * kMiB, 200 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&llm), 0u);
}

TEST(PendingArenaLedgerTest,
     SharedProcessArenaTakesMaxForeignWantMinusSharedHave) {
  PendingArenaLedger ledger;
  int vision = 0;
  int audio = 0;
  int tts = 0;
  int llm = 0;

  // Vision and audio share the single process arena; TTS has a private arena.
  ledger.UpdateShared(&vision, 200 * kMiB);
  ledger.UpdateShared(&audio, 350 * kMiB);
  ledger.Update(&tts, 100 * kMiB, 0);

  // Shared demand is max(200, 350) = 350 MiB, not their sum (550 MiB).
  EXPECT_EQ(ledger.PendingExcluding(&llm), 450 * kMiB);
  // Excluding audio leaves vision's 200 MiB on the shared arena + TTS 100 MiB.
  EXPECT_EQ(ledger.PendingExcluding(&audio), 300 * kMiB);
  // Excluding vision still sees audio's 350 MiB + TTS 100 MiB.
  EXPECT_EQ(ledger.PendingExcluding(&vision), 450 * kMiB);

  // Vision runs first and grows the process arena to 200 MiB.
  ledger.SetSharedHave(200 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&llm), (150 + 100) * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&audio), 100 * kMiB);

  // Audio runs next and grows the process arena to 350 MiB.
  ledger.SetSharedHave(350 * kMiB);
  EXPECT_EQ(ledger.PendingExcluding(&llm), 100 * kMiB);

  // If the process arena is freed (have -> 0), pending reflects the max want.
  ledger.SetSharedHave(0);
  EXPECT_EQ(ledger.PendingExcluding(&llm), 450 * kMiB);

  // Audio unregisters its process-arena engine (want -> 0).
  ledger.UpdateShared(&audio, 0);
  EXPECT_EQ(ledger.PendingExcluding(&llm), 300 * kMiB);
}

TEST(PendingArenaLedgerTest, EraseClearsPrivateAndSharedAndNullOwnerIgnored) {
  PendingArenaLedger ledger;
  int owner_a = 0;
  int owner_b = 0;
  int unknown = 0;

  // Null owner operations are safe no-ops.
  ledger.Update(nullptr, 500 * kMiB, 0);
  ledger.UpdateShared(nullptr, 500 * kMiB);
  ledger.UpdateOwner(nullptr, 500 * kMiB, 0, 500 * kMiB);
  ledger.Erase(nullptr);
  EXPECT_EQ(ledger.PendingExcluding(&owner_a), 0u);
  EXPECT_EQ(ledger.PendingExcluding(nullptr), 0u);

  // Erasing an unknown owner is a safe no-op.
  ledger.Erase(&unknown);

  ledger.UpdateOwner(&owner_a, 100 * kMiB, 25 * kMiB, 300 * kMiB);
  ledger.Update(&owner_b, 50 * kMiB, 0);
  EXPECT_EQ(ledger.PendingExcluding(&owner_b), 375 * kMiB);

  // Erase removes both private and shared entries for owner_a.
  ledger.Erase(&owner_a);
  EXPECT_EQ(ledger.PendingExcluding(&owner_b), 0u);
  EXPECT_EQ(ledger.PendingExcluding(&owner_a), 50 * kMiB);
}

TEST(PendingArenaLedgerTest, SaturatesSumWithoutUint64Overflow) {
  PendingArenaLedger ledger;
  int a = 0;
  int b = 0;
  int c = 0;
  int query = 0;

  ledger.Update(&a, kMaxU64 - 10, 0);
  ledger.Update(&b, 100, 0);
  EXPECT_EQ(ledger.PendingExcluding(&query), kMaxU64);

  // Also saturates when combining private pending and shared pending.
  ledger.Erase(&b);
  ledger.UpdateShared(&c, 50);
  EXPECT_EQ(ledger.PendingExcluding(&query), kMaxU64);
}

TEST(PendingArenaLedgerTest, ConcurrentUpdatesErasesAndQueriesAreThreadSafe) {
  PendingArenaLedger ledger;
  constexpr int kNumOwners = 8;
  int owners[kNumOwners] = {};

  std::vector<std::thread> threads;
  threads.reserve(kNumOwners);
  for (int i = 0; i < kNumOwners; ++i) {
    threads.emplace_back([&, i]() {
      for (int iter = 0; iter < 500; ++iter) {
        const uint64_t want = static_cast<uint64_t>(iter + 1) * kMiB;
        const uint64_t have = static_cast<uint64_t>(iter / 2) * kMiB;
        ledger.UpdateOwner(&owners[i], want, have, want, (iter % 2) == 0);
        if (iter % 10 == 0) {
          ledger.SetSharedHave(have);
        }
        static_cast<void>(ledger.SnapshotExcluding(&owners[i]));
        if (iter % 25 == 0) {
          ledger.Erase(&owners[i]);
        }
      }
      ledger.UpdateOwner(&owners[i], 100 * kMiB, 40 * kMiB, 200 * kMiB,
                         /*has_shared_arena_plan=*/i == 1);
    });
  }
  for (std::thread& t : threads) {
    t.join();
  }
  ledger.SetSharedHave(50 * kMiB);

  // Each of the 7 foreign owners has 60 MiB private pending, plus shared
  // process arena pending = max(200) - 50 = 150 MiB.
  const auto snap = ledger.SnapshotExcluding(&owners[0]);
  EXPECT_EQ(snap.pending_bytes, (7 * 60 + 150) * kMiB);
  EXPECT_TRUE(snap.has_shared_arena_plans);
}

TEST(PendingArenaLedgerTest, TracksSharedArenaPlanOwnersIndependentlyAndErases) {
  PendingArenaLedger ledger;
  int slot_llm = 0;
  int vision = 0;
  int audio = 0;
  int main_llm = 0;

  EXPECT_FALSE(ledger.HasSharedArenaPlans());

  // Null owner is ignored.
  ledger.SetHasSharedArenaPlan(nullptr, true);
  EXPECT_FALSE(ledger.HasSharedArenaPlans());

  // A slot engine uses the shared process arena at runtime without carrying
  // the share-process-arena plan flag: HasSharedArenaPlans() stays false.
  ledger.UpdateOwner(&slot_llm, 0, 0, 475 * kMiB,
                     /*has_shared_arena_plan=*/false);
  EXPECT_FALSE(ledger.HasSharedArenaPlans());
  EXPECT_EQ(ledger.PendingExcluding(&main_llm), 475 * kMiB);
  {
    const auto snap = ledger.SnapshotExcluding(&main_llm);
    EXPECT_EQ(snap.pending_bytes, 475 * kMiB);
    EXPECT_FALSE(snap.has_shared_arena_plans);
  }

  // Registering a diffusion-policy aux engine (even with 0 arena bytes) flips
  // HasSharedArenaPlans() to true.
  ledger.UpdateOwner(&vision, 0, 0, 0, /*has_shared_arena_plan=*/true);
  EXPECT_TRUE(ledger.HasSharedArenaPlans());
  ledger.UpdateOwner(&audio, 0, 0, 300 * kMiB,
                     /*has_shared_arena_plan=*/true);
  EXPECT_TRUE(ledger.HasSharedArenaPlans());

  // Clearing vision's plan flag keeps HasSharedArenaPlans() true while audio
  // still holds one.
  ledger.UpdateOwner(&vision, 0, 0, 0, /*has_shared_arena_plan=*/false);
  EXPECT_TRUE(ledger.HasSharedArenaPlans());

  // Erasing audio clears the last share-process-arena owner cleanly.
  ledger.Erase(&audio);
  EXPECT_FALSE(ledger.HasSharedArenaPlans());

  // Direct SetHasSharedArenaPlan toggles cleanly and is cleared by Erase.
  ledger.SetHasSharedArenaPlan(&vision, true);
  EXPECT_TRUE(ledger.HasSharedArenaPlans());
  ledger.SetHasSharedArenaPlan(&vision, false);
  EXPECT_FALSE(ledger.HasSharedArenaPlans());
  ledger.SetHasSharedArenaPlan(&vision, true);
  ledger.Erase(&vision);
  EXPECT_FALSE(ledger.HasSharedArenaPlans());
}

}  // namespace
}  // namespace litert::nvidia
