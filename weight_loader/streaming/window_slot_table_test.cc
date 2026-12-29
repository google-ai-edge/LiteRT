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

#include "weight_loader/streaming/window_slot_table.h"

#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace weight_loader::streaming {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

using Action = WindowSlotTable::Action;
using State = WindowSlotTable::State;

MATCHER_P2(Read, slot, expert, "") {
  return arg.kind == Action::kRead && arg.slot == slot && arg.expert == expert;
}

MATCHER_P2(Migrate, slot, expert, "") {
  return arg.kind == Action::kMigrate && arg.slot == slot &&
         arg.expert == expert;
}

std::vector<Action> Want(WindowSlotTable& table, std::vector<int32_t> want) {
  EXPECT_EQ(static_cast<int>(want.size()), table.num_slots());
  return table.Want(want.data());
}

// Completes the read of `expert` in `slot`, and the migration that follows it
// in a table with a device tier.
void Load(WindowSlotTable& table, int slot, int32_t expert) {
  bool publish = false;
  const std::vector<Action> next =
      table.OnReadDone(slot, expert, true, &publish);
  ASSERT_TRUE(publish);
  if (table.has_device_tier()) {
    ASSERT_THAT(next, ElementsAre(Migrate(slot, expert)));
    publish = false;
    ASSERT_THAT(table.OnMigrateDone(slot, expert, true, &publish), IsEmpty());
    ASSERT_TRUE(publish);
  } else {
    ASSERT_THAT(next, IsEmpty());
  }
}

TEST(WindowSlotTableTest, StartsEmpty) {
  const WindowSlotTable table(4, /*has_device_tier=*/true);
  EXPECT_EQ(table.num_slots(), 4);
  EXPECT_TRUE(table.has_device_tier());
  for (int k = 0; k < 4; ++k) {
    EXPECT_EQ(table.state(k), State::kEmpty);
    EXPECT_EQ(table.host_id(k), -1);
    EXPECT_EQ(table.device_id(k), -1);
    EXPECT_EQ(table.want_id(k), -1);
  }
  EXPECT_FALSE(table.failed());
  EXPECT_EQ(table.reselect_hits(), 0);
  EXPECT_EQ(table.hits(), 0);
  EXPECT_EQ(table.misses(), 0);
}

TEST(WindowSlotTableTest, LoadsThroughHostThenDevice) {
  WindowSlotTable table(2, /*has_device_tier=*/true);
  EXPECT_THAT(Want(table, {10, 11}), ElementsAre(Read(0, 10), Read(1, 11)));
  EXPECT_EQ(table.state(0), State::kReading);
  // Nothing is visible while the read is in flight.
  EXPECT_EQ(table.host_id(0), -1);
  EXPECT_EQ(table.device_id(0), -1);

  bool publish_host = false;
  EXPECT_THAT(table.OnReadDone(0, 10, true, &publish_host),
              ElementsAre(Migrate(0, 10)));
  EXPECT_TRUE(publish_host);
  EXPECT_EQ(table.state(0), State::kMigrating);
  // The host copy serves before the device copy exists.
  EXPECT_EQ(table.host_id(0), 10);
  EXPECT_EQ(table.device_id(0), -1);
  EXPECT_EQ(table.host_id(1), -1);

  bool publish_device = false;
  EXPECT_THAT(table.OnMigrateDone(0, 10, true, &publish_device), IsEmpty());
  EXPECT_TRUE(publish_device);
  EXPECT_EQ(table.state(0), State::kDeviceReady);
  EXPECT_EQ(table.host_id(0), 10);
  EXPECT_EQ(table.device_id(0), 10);
  EXPECT_EQ(table.misses(), 2);
}

TEST(WindowSlotTableTest, WithoutDeviceTierHostReadyIsFinal) {
  WindowSlotTable table(2, /*has_device_tier=*/false);
  EXPECT_FALSE(table.has_device_tier());
  EXPECT_THAT(Want(table, {10, 11}), ElementsAre(Read(0, 10), Read(1, 11)));
  bool publish_host = false;
  EXPECT_THAT(table.OnReadDone(1, 11, true, &publish_host), IsEmpty());
  EXPECT_TRUE(publish_host);
  EXPECT_EQ(table.state(1), State::kHostReady);
  EXPECT_EQ(table.host_id(1), 11);
  EXPECT_EQ(table.device_id(1), -1);
}

TEST(WindowSlotTableTest, ReselectIsZeroIo) {
  for (const bool device : {false, true}) {
    SCOPED_TRACE(device);
    WindowSlotTable table(4, device);
    ASSERT_THAT(Want(table, {0, 1, 2, 3}), SizeIs(4));
    for (int k = 0; k < 4; ++k) Load(table, k, k);
    EXPECT_EQ(table.misses(), 4);
    EXPECT_EQ(table.reselect_hits(), 0);

    // The same window again, as when the router selects the expert that the
    // evicted slot already holds: nothing to do.
    EXPECT_THAT(Want(table, {0, 1, 2, 3}), IsEmpty());
    EXPECT_THAT(Want(table, {0, 1, 2, 3}), IsEmpty());
    EXPECT_EQ(table.misses(), 4);
    EXPECT_EQ(table.reselect_hits(), 2);
    EXPECT_EQ(table.hits(), 8);
    for (int k = 0; k < 4; ++k) {
      EXPECT_EQ(table.host_id(k), k);
      EXPECT_EQ(table.device_id(k), device ? k : -1);
    }

    // One slot changes: one read, for that slot only.
    EXPECT_THAT(Want(table, {0, 9, 2, 3}), ElementsAre(Read(1, 9)));
    EXPECT_EQ(table.misses(), 5);
    EXPECT_EQ(table.reselect_hits(), 2);
    EXPECT_EQ(table.hits(), 11);
    // While it is read, wanting it again starts no second read.
    EXPECT_THAT(Want(table, {0, 9, 2, 3}), IsEmpty());
    EXPECT_EQ(table.misses(), 5);
    EXPECT_EQ(table.reselect_hits(), 3);
    Load(table, 1, 9);
    EXPECT_THAT(Want(table, {0, 9, 2, 3}), IsEmpty());
    EXPECT_EQ(table.reselect_hits(), 4);
    EXPECT_EQ(table.misses(), 5);
  }
  // While a record migrates to the device, wanting it again is free as well.
  WindowSlotTable table(1, /*has_device_tier=*/true);
  ASSERT_THAT(Want(table, {5}), ElementsAre(Read(0, 5)));
  bool publish = false;
  ASSERT_THAT(table.OnReadDone(0, 5, true, &publish),
              ElementsAre(Migrate(0, 5)));
  EXPECT_THAT(Want(table, {5}), IsEmpty());
  EXPECT_EQ(table.state(0), State::kMigrating);
  EXPECT_EQ(table.misses(), 1);
}

TEST(WindowSlotTableTest, SupersededReadPublishesNothing) {
  WindowSlotTable table(2, /*has_device_tier=*/true);
  ASSERT_THAT(Want(table, {10, 11}), ElementsAre(Read(0, 10), Read(1, 11)));
  // Slot 0 wants another expert before its read completes.
  EXPECT_THAT(Want(table, {20, 11}), IsEmpty());
  EXPECT_EQ(table.state(0), State::kReading);
  EXPECT_EQ(table.want_id(0), 20);

  // The read of 10 completes: nothing is published, nothing migrates, and the
  // read of 20 starts.
  bool publish_host = true;
  EXPECT_THAT(table.OnReadDone(0, 10, true, &publish_host),
              ElementsAre(Read(0, 20)));
  EXPECT_FALSE(publish_host);
  EXPECT_EQ(table.host_id(0), -1);
  EXPECT_EQ(table.device_id(0), -1);
  EXPECT_EQ(table.state(0), State::kReading);

  publish_host = false;
  EXPECT_THAT(table.OnReadDone(0, 20, true, &publish_host),
              ElementsAre(Migrate(0, 20)));
  EXPECT_TRUE(publish_host);
  EXPECT_EQ(table.host_id(0), 20);

  // A migration can be superseded as well: the device copy is not published,
  // and the host copy stays visible until the next read starts.
  EXPECT_THAT(Want(table, {30, 11}), IsEmpty());
  EXPECT_EQ(table.state(0), State::kMigrating);
  EXPECT_EQ(table.host_id(0), 20);
  bool publish_device = true;
  EXPECT_THAT(table.OnMigrateDone(0, 20, true, &publish_device),
              ElementsAre(Read(0, 30)));
  EXPECT_FALSE(publish_device);
  EXPECT_EQ(table.host_id(0), -1);
  EXPECT_EQ(table.device_id(0), -1);
  EXPECT_EQ(table.state(0), State::kReading);

  // The other slot was not disturbed.
  bool publish = false;
  EXPECT_THAT(table.OnReadDone(1, 11, true, &publish),
              ElementsAre(Migrate(1, 11)));
  EXPECT_TRUE(publish);

  // Superseded and then wanted again before the read completes: the read in
  // flight is the one that is wanted, and it is published.
  WindowSlotTable back(1, /*has_device_tier=*/false);
  ASSERT_THAT(Want(back, {1}), ElementsAre(Read(0, 1)));
  EXPECT_THAT(Want(back, {2}), IsEmpty());
  EXPECT_THAT(Want(back, {1}), IsEmpty());
  publish = false;
  EXPECT_THAT(back.OnReadDone(0, 1, true, &publish), IsEmpty());
  EXPECT_TRUE(publish);
  EXPECT_EQ(back.host_id(0), 1);
}

TEST(WindowSlotTableTest, OneLoadPerSlotAtATime) {
  WindowSlotTable table(1, /*has_device_tier=*/true);
  ASSERT_THAT(Want(table, {1}), ElementsAre(Read(0, 1)));
  // The wanted expert changes three times while the first read is in flight:
  // no second read is started.
  EXPECT_THAT(Want(table, {2}), IsEmpty());
  EXPECT_THAT(Want(table, {3}), IsEmpty());
  EXPECT_THAT(Want(table, {4}), IsEmpty());
  EXPECT_THAT(Want(table, {4}), IsEmpty());
  EXPECT_EQ(table.misses(), 4);
  // When it completes, exactly one read starts: of the expert wanted now.
  bool publish = true;
  EXPECT_THAT(table.OnReadDone(0, 1, true, &publish), ElementsAre(Read(0, 4)));
  EXPECT_FALSE(publish);
  // And again while that one is in flight.
  EXPECT_THAT(Want(table, {5}), IsEmpty());
  EXPECT_THAT(table.OnReadDone(0, 4, true, &publish), ElementsAre(Read(0, 5)));
  EXPECT_FALSE(publish);
  EXPECT_THAT(table.OnReadDone(0, 5, true, &publish),
              ElementsAre(Migrate(0, 5)));
  EXPECT_TRUE(publish);
  // No read starts while the migration is in flight, either.
  EXPECT_THAT(Want(table, {6}), IsEmpty());
  EXPECT_THAT(Want(table, {7}), IsEmpty());
  EXPECT_THAT(table.OnMigrateDone(0, 5, true, &publish),
              ElementsAre(Read(0, 7)));
  EXPECT_FALSE(publish);

  // Random traffic: per slot, never two loads in flight.
  WindowSlotTable random_table(8, /*has_device_tier=*/true);
  std::vector<int> reads_in_flight(8, 0);
  std::vector<int> migrations_in_flight(8, 0);
  std::vector<Action> pending;
  uint64_t state = 12345;
  const auto next_random = [&state] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(state >> 33);
  };
  const auto start = [&](const std::vector<Action>& actions) {
    for (const Action& action : actions) {
      if (action.kind == Action::kRead) {
        ++reads_in_flight[action.slot];
      } else {
        ++migrations_in_flight[action.slot];
      }
      ASSERT_EQ(
          reads_in_flight[action.slot] + migrations_in_flight[action.slot], 1)
          << "slot " << action.slot;
      pending.push_back(action);
    }
  };
  for (int i = 0; i < 5000; ++i) {
    if (pending.empty() || next_random() % 3 == 0) {
      std::vector<int32_t> want(8);
      for (int32_t& id : want) id = static_cast<int32_t>(next_random() % 12);
      ASSERT_NO_FATAL_FAILURE(start(random_table.Want(want.data())));
    } else {
      const size_t index = next_random() % pending.size();
      const Action done = pending[index];
      pending.erase(pending.begin() + index);
      bool published = false;
      std::vector<Action> next;
      if (done.kind == Action::kRead) {
        --reads_in_flight[done.slot];
        next =
            random_table.OnReadDone(done.slot, done.expert, true, &published);
        if (published) {
          ASSERT_EQ(random_table.want_id(done.slot), done.expert);
          ASSERT_EQ(random_table.host_id(done.slot), done.expert);
        }
      } else {
        --migrations_in_flight[done.slot];
        next = random_table.OnMigrateDone(done.slot, done.expert, true,
                                          &published);
        if (published) {
          ASSERT_EQ(random_table.want_id(done.slot), done.expert);
          ASSERT_EQ(random_table.device_id(done.slot), done.expert);
        }
      }
      ASSERT_NO_FATAL_FAILURE(start(next));
    }
  }
  // Once everything completes, every slot holds what was wanted last.
  while (!pending.empty()) {
    const Action done = pending.back();
    pending.pop_back();
    bool published = false;
    if (done.kind == Action::kRead) {
      --reads_in_flight[done.slot];
      ASSERT_NO_FATAL_FAILURE(start(
          random_table.OnReadDone(done.slot, done.expert, true, &published)));
    } else {
      --migrations_in_flight[done.slot];
      ASSERT_NO_FATAL_FAILURE(start(random_table.OnMigrateDone(
          done.slot, done.expert, true, &published)));
    }
  }
  for (int k = 0; k < 8; ++k) {
    EXPECT_EQ(random_table.state(k), State::kDeviceReady);
    EXPECT_EQ(random_table.device_id(k), random_table.want_id(k));
    EXPECT_EQ(random_table.host_id(k), random_table.want_id(k));
  }
}

TEST(WindowSlotTableTest, ResetReconcilesAtMostKSlots) {
  const int window = 8;
  WindowSlotTable table(window, /*has_device_tier=*/true);
  // The initial window.
  std::vector<int32_t> initial(window);
  for (int k = 0; k < window; ++k) initial[k] = k;
  ASSERT_THAT(table.Want(initial.data()), SizeIs(window));
  for (int k = 0; k < window; ++k) Load(table, k, k);

  // A conversation runs: one slot changes per step, so one read per step.
  std::vector<int32_t> ids = initial;
  for (int step = 0; step < 3 * window; ++step) {
    const int slot = step % window;
    ids[slot] = 100 + step;
    const std::vector<Action> actions = table.Want(ids.data());
    ASSERT_THAT(actions, ElementsAre(Read(slot, 100 + step)));
    Load(table, slot, 100 + step);
  }

  // A reset: the model's state is zero again, so the initial window is
  // wanted. Every slot differs: K reads, one per slot, and no more.
  std::vector<Action> actions = table.Want(initial.data());
  ASSERT_THAT(actions, SizeIs(window));
  std::set<int> slots;
  for (const Action& action : actions) {
    EXPECT_EQ(action.kind, Action::kRead);
    EXPECT_EQ(action.expert, action.slot);
    slots.insert(action.slot);
    // The slot holds nothing from the moment its read is asked for.
    EXPECT_EQ(table.host_id(action.slot), -1);
    EXPECT_EQ(table.device_id(action.slot), -1);
  }
  EXPECT_THAT(slots, SizeIs(window));
  for (int k = 0; k < window; ++k) Load(table, k, k);
  EXPECT_THAT(table.Want(initial.data()), IsEmpty());

  // A rollback to a state that shares some slots with the ring: only the
  // slots that differ are read.
  ids = initial;
  ids[2] = 50;
  ids[5] = 51;
  actions = table.Want(ids.data());
  EXPECT_THAT(actions, ElementsAre(Read(2, 50), Read(5, 51)));
  Load(table, 2, 50);
  Load(table, 5, 51);
  EXPECT_THAT(table.Want(initial.data()), ElementsAre(Read(2, 2), Read(5, 5)));

  // The same expert may be wanted in a slot other than the one that holds it
  // (another conversation): slots are independent.
  WindowSlotTable other(2, /*has_device_tier=*/false);
  ASSERT_THAT(Want(other, {7, 8}), SizeIs(2));
  Load(other, 0, 7);
  Load(other, 1, 8);
  EXPECT_THAT(Want(other, {8, 7}), ElementsAre(Read(0, 8), Read(1, 7)));
}

TEST(WindowSlotTableTest, FailedReadIsSticky) {
  WindowSlotTable table(3, /*has_device_tier=*/true);
  ASSERT_THAT(Want(table, {10, 11, 12}), SizeIs(3));
  Load(table, 0, 10);
  bool publish = true;
  EXPECT_THAT(table.OnReadDone(1, 11, false, &publish), IsEmpty());
  EXPECT_FALSE(publish);
  EXPECT_TRUE(table.failed());
  EXPECT_EQ(table.state(1), State::kFailed);
  EXPECT_EQ(table.host_id(1), -1);
  EXPECT_EQ(table.device_id(1), -1);

  // The slot loads nothing any more: not the same expert, not another one.
  EXPECT_THAT(Want(table, {10, 11, 12}), IsEmpty());
  EXPECT_THAT(Want(table, {10, 99, 12}), IsEmpty());
  EXPECT_EQ(table.state(1), State::kFailed);
  EXPECT_EQ(table.host_id(1), -1);
  EXPECT_TRUE(table.failed());
  // A step that wants a failed slot is not a re-select hit.
  EXPECT_EQ(table.reselect_hits(), 0);
  // Late completions for the slot change nothing.
  publish = true;
  EXPECT_THAT(table.OnReadDone(1, 11, true, &publish), IsEmpty());
  EXPECT_FALSE(publish);
  EXPECT_EQ(table.state(1), State::kFailed);

  // The other slots keep working.
  EXPECT_EQ(table.host_id(0), 10);
  Load(table, 2, 12);
  EXPECT_THAT(Want(table, {20, 99, 12}), ElementsAre(Read(0, 20)));

  // A superseded read that fails is a failure too: the storage is broken.
  WindowSlotTable superseded(1, /*has_device_tier=*/false);
  ASSERT_THAT(Want(superseded, {1}), SizeIs(1));
  EXPECT_THAT(Want(superseded, {2}), IsEmpty());
  publish = true;
  EXPECT_THAT(superseded.OnReadDone(0, 1, false, &publish), IsEmpty());
  EXPECT_FALSE(publish);
  EXPECT_TRUE(superseded.failed());
  EXPECT_EQ(superseded.state(0), State::kFailed);

  // A failed migration is not a failure: the host copy still serves.
  WindowSlotTable migration(1, /*has_device_tier=*/true);
  ASSERT_THAT(Want(migration, {1}), SizeIs(1));
  publish = false;
  ASSERT_THAT(migration.OnReadDone(0, 1, true, &publish),
              ElementsAre(Migrate(0, 1)));
  publish = true;
  EXPECT_THAT(migration.OnMigrateDone(0, 1, false, &publish), IsEmpty());
  EXPECT_FALSE(publish);
  EXPECT_FALSE(migration.failed());
  EXPECT_EQ(migration.state(0), State::kHostReady);
  EXPECT_EQ(migration.host_id(0), 1);
  EXPECT_EQ(migration.device_id(0), -1);
  EXPECT_THAT(Want(migration, {2}), ElementsAre(Read(0, 2)));
}

TEST(WindowSlotTableTest, Window256) {
  const int window = 256;
  WindowSlotTable table(window, /*has_device_tier=*/true);
  EXPECT_EQ(table.num_slots(), 256);
  std::vector<int32_t> ids(window);
  for (int k = 0; k < window; ++k) ids[k] = 70000 + k;  // ids above 16 bits
  std::vector<Action> actions = table.Want(ids.data());
  ASSERT_THAT(actions, SizeIs(window));
  for (int k = 0; k < window; ++k) {
    EXPECT_THAT(actions[k], Read(k, 70000 + k));
    Load(table, k, 70000 + k);
  }
  EXPECT_THAT(table.Want(ids.data()), IsEmpty());
  EXPECT_EQ(table.reselect_hits(), 1);
  EXPECT_EQ(table.misses(), 256);

  // Steady state over more than two turns of the window: one read per step,
  // in the slot of the step, also for the last slot.
  for (int step = 0; step < 2 * window + 17; ++step) {
    const int slot = step % window;
    ids[slot] = 100000 + step;
    actions = table.Want(ids.data());
    ASSERT_THAT(actions, ElementsAre(Read(slot, 100000 + step)));
    Load(table, slot, 100000 + step);
    ASSERT_EQ(table.device_id(slot), 100000 + step);
  }
  EXPECT_EQ(table.misses(), 256 + 2 * 256 + 17);
  for (int k = 0; k < window; ++k) {
    EXPECT_EQ(table.host_id(k), ids[k]);
    EXPECT_EQ(table.device_id(k), ids[k]);
    EXPECT_EQ(table.state(k), State::kDeviceReady);
  }
  // A reset reads each of the 256 slots once.
  for (int k = 0; k < window; ++k) ids[k] = k;
  EXPECT_THAT(table.Want(ids.data()), SizeIs(256));
}

TEST(WindowSlotTableTest, NegativeIdsAndBadCompletionsAreIgnored) {
  WindowSlotTable table(3, /*has_device_tier=*/true);
  // A negative id means "do not care": the slot keeps what it has.
  EXPECT_THAT(Want(table, {-1, 5, -1}), ElementsAre(Read(1, 5)));
  EXPECT_EQ(table.state(0), State::kEmpty);
  EXPECT_EQ(table.want_id(0), -1);
  Load(table, 1, 5);
  EXPECT_THAT(Want(table, {-1, -1, -1}), IsEmpty());
  EXPECT_EQ(table.device_id(1), 5);
  EXPECT_EQ(table.want_id(1), 5);
  // A call that wants nothing is not a re-select hit.
  EXPECT_EQ(table.reselect_hits(), 0);

  // Completions that match nothing in flight.
  bool publish = true;
  EXPECT_THAT(table.OnReadDone(0, 5, true, &publish),
              IsEmpty());  // not reading
  EXPECT_FALSE(publish);
  publish = true;
  EXPECT_THAT(table.OnReadDone(7, 5, true, &publish), IsEmpty());  // no slot
  EXPECT_FALSE(publish);
  publish = true;
  EXPECT_THAT(table.OnReadDone(-1, 5, true, &publish), IsEmpty());
  EXPECT_FALSE(publish);
  publish = true;
  EXPECT_THAT(table.OnMigrateDone(1, 5, true, &publish), IsEmpty());  // done
  EXPECT_FALSE(publish);
  EXPECT_EQ(table.device_id(1), 5);
  ASSERT_THAT(Want(table, {8, -1, -1}), ElementsAre(Read(0, 8)));
  publish = true;
  EXPECT_THAT(table.OnReadDone(0, 9, true, &publish), IsEmpty());  // wrong id
  EXPECT_FALSE(publish);
  EXPECT_EQ(table.state(0), State::kReading);
  publish = true;
  EXPECT_THAT(table.OnMigrateDone(0, 8, true, &publish), IsEmpty());
  EXPECT_FALSE(publish);
  EXPECT_EQ(table.state(0), State::kReading);
  // Out-of-range accessors.
  EXPECT_EQ(table.host_id(3), -1);
  EXPECT_EQ(table.device_id(-1), -1);
  EXPECT_EQ(table.want_id(100), -1);
  EXPECT_EQ(table.state(100), State::kEmpty);
  // No slots at all.
  WindowSlotTable none(0, false);
  EXPECT_EQ(none.num_slots(), 0);
  EXPECT_THAT(none.Want(nullptr), IsEmpty());
  WindowSlotTable negative(-4, false);
  EXPECT_EQ(negative.num_slots(), 0);
}

}  // namespace
}  // namespace weight_loader::streaming
