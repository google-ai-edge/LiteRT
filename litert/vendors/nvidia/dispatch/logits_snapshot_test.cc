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

#include "litert/vendors/nvidia/dispatch/logits_snapshot.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_set>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(LogitsSnapshotTest, ParsesEnvDefaultOnAndZeroOff) {
  EXPECT_TRUE(ParseLazyLogitsEnv(nullptr));
  EXPECT_TRUE(ParseLazyLogitsEnv(""));
  EXPECT_TRUE(ParseLazyLogitsEnv("1"));
  EXPECT_TRUE(ParseLazyLogitsEnv("true"));
  EXPECT_FALSE(ParseLazyLogitsEnv("0"));
}

TEST(LogitsSnapshotTest, SkipsPrefetchOnlyWhenFeatureActiveAndSnapshotted) {
  EXPECT_TRUE(ShouldSkipLogitsPrefetch(/*feature_active=*/true, /*port=*/2,
                                       /*logits_port=*/2,
                                       /*snapshotted=*/true));
  EXPECT_FALSE(ShouldSkipLogitsPrefetch(/*feature_active=*/false, /*port=*/2,
                                        /*logits_port=*/2,
                                        /*snapshotted=*/true));
  EXPECT_FALSE(ShouldSkipLogitsPrefetch(/*feature_active=*/true, /*port=*/1,
                                        /*logits_port=*/2,
                                        /*snapshotted=*/true));
  EXPECT_FALSE(ShouldSkipLogitsPrefetch(/*feature_active=*/true, /*port=*/2,
                                        /*logits_port=*/2,
                                        /*snapshotted=*/false));
}

TEST(LogitsSnapshotTest, InitialStateIsLive) {
  BufferCopyState state;
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);
  EXPECT_FALSE(state.host_newer());
  EXPECT_FALSE(state.host_current());
  EXPECT_FALSE(state.has_snapshot());
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kLiveDevice);
  EXPECT_EQ(state.ResolveDiagnosticRead(/*has_host_cache=*/false, 0, 1024),
            BufferReadSource::kLiveDevice);
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/false, 1024),
            BufferRestoreAction::kNone);
}

TEST(LogitsSnapshotTest, LiveToSnapshotReadRestoreAndTakeTransition) {
  const int snap1_tag = 1;
  const int snap2_tag = 2;
  const int owner_tag = 3;
  BufferCopyState state;

  // Step N publishes snapshot 1.
  state.SetDeviceSnapshot(&snap1_tag, 1024, &owner_tag);
  EXPECT_EQ(state.location(), BufferDataLocation::kSnapshot);
  EXPECT_FALSE(state.host_newer());
  EXPECT_FALSE(state.host_current());
  EXPECT_TRUE(state.has_snapshot());
  EXPECT_EQ(state.snapshot().ptr, &snap1_tag);
  EXPECT_EQ(state.snapshot().bytes, 1024u);
  EXPECT_EQ(state.snapshot().owner, &owner_tag);

  // Read lock downloads from snapshot 1, never live device.
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kDeviceSnapshot);
  EXPECT_EQ(state.ResolveRead(512), BufferReadSource::kDeviceSnapshot);
  // Undersized snapshot falls back safely to live device.
  EXPECT_EQ(state.ResolveRead(2048), BufferReadSource::kLiveDevice);

  // Diagnostic read fetches snapshot even if an old host_cache exists.
  EXPECT_EQ(state.ResolveDiagnosticRead(/*has_host_cache=*/true, 1024, 1024),
            BufferReadSource::kDeviceSnapshot);

  // Restore before direct GPU sampling uses D2D from snapshot.
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/true, 1024),
            BufferRestoreAction::kRestoreDeviceSnapshot);
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/false, 1024),
            BufferRestoreAction::kRestoreDeviceSnapshot);
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/true, 2048),
            BufferRestoreAction::kNone);

  // Taking step N+1 replaces snapshot 1 with snapshot 2.
  state.SetDeviceSnapshot(&snap2_tag, 1024, &owner_tag);
  EXPECT_EQ(state.location(), BufferDataLocation::kSnapshot);
  EXPECT_EQ(state.snapshot().ptr, &snap2_tag);
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kDeviceSnapshot);
}

TEST(LogitsSnapshotTest, SetDeviceSnapshotClearsPriorHostCurrent) {
  const int snap_tag = 1;
  const int owner_tag = 2;
  BufferCopyState state;

  // Warmup step prefetched logits into host_cache before lazy snapshot turned
  // on.
  state.MarkHostCurrent();
  EXPECT_EQ(state.location(), BufferDataLocation::kHostCurrent);
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kHostCopy);
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/true, 1024),
            BufferRestoreAction::kUploadHostCopy);

  // Publishing a snapshot clears host_current so subsequent reads do not serve
  // stale warmup host_cache contents.
  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  EXPECT_EQ(state.location(), BufferDataLocation::kSnapshot);
  EXPECT_FALSE(state.host_current());
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kDeviceSnapshot);
  EXPECT_EQ(state.ResolveDiagnosticRead(/*has_host_cache=*/true, 1024, 1024),
            BufferReadSource::kDeviceSnapshot);
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/true, 1024),
            BufferRestoreAction::kRestoreDeviceSnapshot);
}

TEST(LogitsSnapshotTest, HostWriteSupersedesSnapshotAndHostCurrent) {
  const int snap_tag = 1;
  const int owner_tag = 2;
  BufferCopyState state;

  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  ASSERT_EQ(state.location(), BufferDataLocation::kSnapshot);

  // Host writes (e.g., constrained decoder mask) supersede the snapshot.
  state.MarkHostWrite();
  EXPECT_EQ(state.location(), BufferDataLocation::kHostNewer);
  EXPECT_TRUE(state.host_newer());
  EXPECT_FALSE(state.host_current());
  EXPECT_FALSE(state.has_snapshot());

  // Host read and diagnostic read see host_cache without D2H download.
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kHostCopy);
  EXPECT_EQ(state.ResolveDiagnosticRead(/*has_host_cache=*/true, 1024, 1024),
            BufferReadSource::kHostCopy);

  // Restore uploads host_cache (H2D), never the cleared snapshot.
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/true, 1024),
            BufferRestoreAction::kUploadHostCopy);

  // MarkHostCurrent must not clobber a pending host write.
  state.MarkHostCurrent();
  EXPECT_EQ(state.location(), BufferDataLocation::kHostNewer);

  // Completing the H2D upload transitions kHostNewer -> kLive.
  state.OnHostUploadComplete();
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kLiveDevice);
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/true, 1024),
            BufferRestoreAction::kNone);
}

TEST(LogitsSnapshotTest, NonDeferredWriteDiscardAndClearInvalidateSnapshot) {
  const int snap_tag = 1;
  const int owner_tag = 2;
  BufferCopyState state;

  // Immediate (non-deferred) host write clears snapshot and host_current.
  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.OnImmediateHostWrite();
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);
  EXPECT_FALSE(state.has_snapshot());

  // Discard (invocation output setup or ClearCudaTensorBuffer) resets all
  // states to kLive.
  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.Discard();
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);

  state.MarkHostCurrent();
  state.Discard();
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);

  state.MarkHostWrite();
  state.Discard();
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);

  // Invalid snapshot pointers transition to kLive cleanly.
  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.SetDeviceSnapshot(nullptr, 1024, &owner_tag);
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);

  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.SetDeviceSnapshot(&snap_tag, 0, &owner_tag);
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);
}

TEST(LogitsSnapshotTest, MissDropStaleAndConfirmTransitions) {
  const int snap_tag = 1;
  const int owner_tag = 2;
  BufferCopyState state;

  // Miss on a fed input marks host_cache stale -> kHostNewer so it uploads
  // before the real step.
  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.MarkHostStale(/*has_host_cache=*/true);
  EXPECT_EQ(state.location(), BufferDataLocation::kHostNewer);
  EXPECT_FALSE(state.has_snapshot());

  // Confirming a host write (step ahead matched it) clears host_dirty -> kLive.
  state.ConfirmHostWrite();
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);

  // MarkHostStale without a host_cache clears snapshot and lands in kLive.
  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.MarkHostStale(/*has_host_cache=*/false);
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);

  // Sibling alias write clears only the snapshot.
  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.ClearSnapshot();
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);
}

TEST(LogitsSnapshotTest, ClearSnapshotOwnerOnlyClearsMatchingOwner) {
  const int snap_tag = 1;
  const int owner_a = 2;
  const int owner_b = 3;
  BufferCopyState state;

  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_a);
  EXPECT_FALSE(state.ClearSnapshotOwner(&owner_b));
  EXPECT_EQ(state.location(), BufferDataLocation::kSnapshot);
  EXPECT_EQ(state.snapshot().ptr, &snap_tag);

  EXPECT_TRUE(state.ClearSnapshotOwner(&owner_a));
  EXPECT_EQ(state.location(), BufferDataLocation::kLive);
  EXPECT_FALSE(state.has_snapshot());

  // Second clear is a no-op.
  EXPECT_FALSE(state.ClearSnapshotOwner(&owner_a));

  // Owner destroy does not disturb kHostCurrent or kHostNewer.
  state.MarkHostCurrent();
  EXPECT_FALSE(state.ClearSnapshotOwner(&owner_a));
  EXPECT_EQ(state.location(), BufferDataLocation::kHostCurrent);

  state.MarkHostWrite();
  EXPECT_FALSE(state.ClearSnapshotOwner(&owner_a));
  EXPECT_EQ(state.location(), BufferDataLocation::kHostNewer);
}

TEST(LogitsSnapshotTest, MarkHostCurrentClearsSnapshot) {
  const int snap_tag = 1;
  const int owner_tag = 2;
  BufferCopyState state;

  state.SetDeviceSnapshot(&snap_tag, 1024, &owner_tag);
  state.MarkHostCurrent();
  EXPECT_EQ(state.location(), BufferDataLocation::kHostCurrent);
  EXPECT_FALSE(state.has_snapshot());
  EXPECT_EQ(state.ResolveRead(1024), BufferReadSource::kHostCopy);
  EXPECT_EQ(state.ResolveRestore(/*has_host_cache=*/true, 1024),
            BufferRestoreAction::kUploadHostCopy);
}

TEST(LogitsSnapshotTest, SnapshotRingNeverClobbersHostOrInFlightSets) {
  // Exercise both decode depth (2 -> 4 sets) and draft depth (7 -> 9 sets).
  for (int depth : {1, 2, 7}) {
    LogitsSnapshotRing ring(depth);
    EXPECT_EQ(ring.capacity(), depth + 2);
    std::deque<int> in_flight;

    // Initial host-run step.
    ring.SetHostSet(ring.AcquireSet());

    auto assert_disjoint = [&]() {
      std::unordered_set<int> live;
      if (ring.host_set() >= 0) {
        EXPECT_TRUE(live.insert(ring.host_set()).second);
      }
      for (int s : in_flight) {
        EXPECT_TRUE(live.insert(s).second)
            << "depth=" << depth << " collision on set " << s;
      }
    };

    // Simulate steady-state fill, takes, refills, budget stops, and misses.
    for (int iter = 0; iter < 40; ++iter) {
      // Fill up to depth (or partial budget on iter % 7 == 0).
      const int target = (iter % 7 == 0) ? (depth / 2) : depth;
      while (static_cast<int>(in_flight.size()) < target) {
        const int s = ring.AcquireSet();
        EXPECT_NE(s, ring.host_set());
        in_flight.push_back(s);
        assert_disjoint();
      }
      if (iter % 9 == 5) {
        // Miss: drop all in-flight, host runs a fresh step.
        in_flight.clear();
        const int s = ring.AcquireSet();
        EXPECT_NE(s, ring.host_set());
        ring.SetHostSet(s);
        assert_disjoint();
      } else if (!in_flight.empty()) {
        // Hit: promote oldest in-flight to host.
        const int taken = in_flight.front();
        in_flight.pop_front();
        ring.SetHostSet(taken);
        assert_disjoint();
      }
    }

    ring.Reset();
    EXPECT_EQ(ring.host_set(), -1);
    EXPECT_EQ(ring.next_set(), 0);
  }
}

TEST(LogitsSnapshotTest, TransferStatsSumPrefetchAndSnapshotDownloads) {
  LogitsTransferStats stats;
  EXPECT_EQ(stats.total_downloads(), 0u);
  stats.snapshot_downloads = 3;
  stats.snapshot_host_reads = 3;
  EXPECT_EQ(stats.total_downloads(), 3u);
  EXPECT_EQ(stats.total_downloads(), stats.snapshot_host_reads);

  stats.prefetch_downloads = 10;
  EXPECT_EQ(stats.total_downloads(), 13u);
}

}  // namespace
}  // namespace litert::nvidia
