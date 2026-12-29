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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOW_SLOT_TABLE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOW_SLOT_TABLE_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace weight_loader::streaming {

// The host's bookkeeping of the K slots of the window of one routed group:
// which expert each slot holds or is loading, and what to load next.
//
// The slots are a cache of the window that the model's state names, never the
// state itself. Each step the consumer (the device, a delegate) says which
// expert it wants in every slot; the table answers with the loads to start.
// So a reset, a rollback or a switch between conversations needs nothing
// special: the next Want() loads whatever differs.
//
// A slot has a host copy (a record read from storage) and, with a device
// tier, a device copy made from the host copy:
//
//   kEmpty -> kReading -> kHostReady                       (no device tier)
//   kEmpty -> kReading -> kMigrating -> kDeviceReady       (device tier)
//
// At most one read or migration per slot is in flight. If the wanted expert
// changes while one is, the load is superseded: when it completes nothing is
// published and the read of the expert wanted by then starts. A failed read
// makes the slot kFailed for good.
//
// The table does no I/O and calls no device API; its owner carries out the
// actions and reports their completion. Not thread-safe: the owner serializes
// the calls.
class WindowSlotTable {
 public:
  enum class State : uint8_t {
    kEmpty,        // holds nothing
    kReading,      // a read into the host slot is in flight
    kHostReady,    // the host copy is complete
    kMigrating,    // the host copy is complete, the device copy is in flight
    kDeviceReady,  // both copies are complete
    kFailed,       // a read failed; the slot loads nothing any more
  };

  // What the owner must start now.
  struct Action {
    enum Kind {
      // Read the record of `expert` from storage into host slot `slot`. Tell
      // consumers first that the slot holds nothing (host and device), then
      // start the read, then call OnReadDone().
      kRead,
      // Copy host slot `slot`, which holds `expert`, to the device slot, then
      // call OnMigrateDone().
      kMigrate,
    } kind;
    int slot;
    int32_t expert;
  };

  // `has_device_tier`: a host copy that completes is then migrated.
  WindowSlotTable(int num_slots, bool has_device_tier)
      : has_device_tier_(has_device_tier),
        slots_(num_slots < 0 ? 0 : static_cast<size_t>(num_slots)) {}

  // The consumer wants expert want[k] in slot k, for every slot (`want` has
  // num_slots() ids). Returns the reads to start now.
  //
  // A slot that already holds, reads or migrates want[k] yields nothing: to
  // select an expert again costs no I/O. A slot that holds another expert
  // yields a read. A slot that is busy with another expert is superseded:
  // nothing now, a read when its load completes. A negative id means that the
  // consumer does not care about the slot: it keeps what it has. A failed
  // slot yields nothing.
  std::vector<Action> Want(const int32_t* want) {
    std::vector<Action> actions;
    bool any_miss = false;
    bool any_wanted = false;
    for (size_t k = 0; k < slots_.size(); ++k) {
      Slot& slot = slots_[k];
      const int32_t expert = want[k];
      if (expert < 0) {
        continue;
      }
      any_wanted = true;
      const bool changed = expert != slot.want;
      slot.want = expert;
      if (slot.state == State::kFailed) {
        any_miss = true;  // Wanted, and never going to be there.
        continue;
      }
      if (slot.state != State::kEmpty && slot.expert == expert) {
        // Held, or on its way.
        ++hits_;
        continue;
      }
      if (changed) {
        ++misses_;
      }
      any_miss = true;
      if (slot.state == State::kReading || slot.state == State::kMigrating) {
        continue;  // Superseded: the read starts when this load completes.
      }
      StartRead(static_cast<int>(k), &actions);
    }
    if (any_wanted && !any_miss) {
      ++reselect_hits_;
    }
    return actions;
  }

  // The read of `expert` into host slot `slot` finished. `*publish_host` says
  // whether to tell consumers that the host slot now holds `expert`. Returns
  // what to start next: the migration of the record, or, if the slot wants
  // another expert by now, the read of that one (nothing is published then).
  // A read that failed (`ok == false`) makes the slot kFailed. A completion
  // that matches no read in flight is ignored.
  std::vector<Action> OnReadDone(int slot_index, int32_t expert, bool ok,
                                 bool* publish_host) {
    *publish_host = false;
    std::vector<Action> actions;
    Slot* slot = GetSlot(slot_index);
    if (slot == nullptr || slot->state != State::kReading ||
        slot->expert != expert) {
      return actions;
    }
    if (!ok) {
      slot->state = State::kFailed;
      slot->expert = -1;
      ++failures_;
      return actions;
    }
    if (slot->want != expert) {
      StartRead(slot_index, &actions);
      return actions;
    }
    *publish_host = true;
    if (has_device_tier_) {
      slot->state = State::kMigrating;
      actions.push_back({Action::kMigrate, slot_index, expert});
    } else {
      slot->state = State::kHostReady;
    }
    return actions;
  }

  // The migration of `expert` in slot `slot` to the device finished.
  // `*publish_device` says whether to tell consumers that the device slot now
  // holds `expert`. Returns the read to start if the slot wants another expert
  // by now. A migration that failed leaves the slot kHostReady: the host copy
  // still serves. A completion that matches no migration in flight is ignored.
  std::vector<Action> OnMigrateDone(int slot_index, int32_t expert, bool ok,
                                    bool* publish_device) {
    *publish_device = false;
    std::vector<Action> actions;
    Slot* slot = GetSlot(slot_index);
    if (slot == nullptr || slot->state != State::kMigrating ||
        slot->expert != expert) {
      return actions;
    }
    if (slot->want != expert) {
      StartRead(slot_index, &actions);
      return actions;
    }
    if (ok) {
      slot->state = State::kDeviceReady;
      *publish_device = true;
    } else {
      slot->state = State::kHostReady;
    }
    return actions;
  }

  int num_slots() const { return static_cast<int>(slots_.size()); }
  bool has_device_tier() const { return has_device_tier_; }

  State state(int slot_index) const {
    const Slot* slot = GetSlot(slot_index);
    return slot == nullptr ? State::kEmpty : slot->state;
  }

  // The expert that the consumer last wanted in the slot, -1 if none yet.
  int32_t want_id(int slot_index) const {
    const Slot* slot = GetSlot(slot_index);
    return slot == nullptr ? -1 : slot->want;
  }

  // The expert whose record is complete in the host slot, else -1. While a
  // superseded migration is in flight this is still the expert being
  // migrated: its bytes stay in the slot until the next read starts.
  int32_t host_id(int slot_index) const {
    const Slot* slot = GetSlot(slot_index);
    if (slot == nullptr) {
      return -1;
    }
    switch (slot->state) {
      case State::kHostReady:
      case State::kMigrating:
      case State::kDeviceReady:
        return slot->expert;
      default:
        return -1;
    }
  }

  // The expert whose record is complete in the device slot, else -1.
  int32_t device_id(int slot_index) const {
    const Slot* slot = GetSlot(slot_index);
    return slot != nullptr && slot->state == State::kDeviceReady ? slot->expert
                                                                 : -1;
  }

  // Whether a read failed in any slot.
  bool failed() const { return failures_ != 0; }

  // Want() calls that needed no load at all: every wanted slot already held,
  // read or migrated its expert. In steady state these are the steps whose
  // router selected the expert that the evicted slot already held.
  uint64_t reselect_hits() const { return reselect_hits_; }
  // Slots that Want() found holding, reading or migrating the wanted expert,
  // summed over the calls.
  uint64_t hits() const { return hits_; }
  // Loads that became necessary: the times a slot started to want an expert
  // that it neither held nor was loading.
  uint64_t misses() const { return misses_; }

 private:
  struct Slot {
    State state = State::kEmpty;
    // The expert that the slot holds or loads (per `state`), else -1.
    int32_t expert = -1;
    // The expert that the consumer wants, -1 before the first Want().
    int32_t want = -1;
  };

  Slot* GetSlot(int index) {
    return index < 0 || static_cast<size_t>(index) >= slots_.size()
               ? nullptr
               : &slots_[index];
  }
  const Slot* GetSlot(int index) const {
    return index < 0 || static_cast<size_t>(index) >= slots_.size()
               ? nullptr
               : &slots_[index];
  }

  void StartRead(int index, std::vector<Action>* actions) {
    Slot& slot = slots_[index];
    slot.state = State::kReading;
    slot.expert = slot.want;
    actions->push_back({Action::kRead, index, slot.want});
  }

  const bool has_device_tier_;
  std::vector<Slot> slots_;
  uint64_t reselect_hits_ = 0;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  uint64_t failures_ = 0;
};

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOW_SLOT_TABLE_H_
