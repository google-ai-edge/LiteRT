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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_ARENA_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_ARENA_H_

#include <cstdint>
#include <limits>
#include <mutex>  // NOLINT(build/c++11)
#include <unordered_map>

namespace litert::nvidia {

// Process-wide ledger of device activation-arena bytes that registered engines
// will lazily allocate on first run.
//
// Each device context owns a private shared activation arena (tracked via
// Update(owner, want, have)) and may also hold engines that share the single
// process-wide activation arena (tracked via UpdateShared(owner, want) and
// SetSharedHave(have)). Querying PendingExcluding(owner) returns the saturating
// sum of unallocated activation-arena bytes owed by all OTHER owners, so MoE
// placement and first-run promotion preserve VRAM for sibling models while a
// single-model process always observes 0.
//
// Thread-safe and free of CUDA dependencies.
class PendingArenaLedger {
 public:
  PendingArenaLedger() = default;
  PendingArenaLedger(const PendingArenaLedger&) = delete;
  PendingArenaLedger& operator=(const PendingArenaLedger&) = delete;

  // Records an owner's largest registered non-process-arena engine demand
  // (`want_bytes`) and currently allocated private arena size (`have_bytes`).
  // Null owners are ignored.
  void Update(const void* owner, uint64_t want_bytes, uint64_t have_bytes) {
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    UpdatePrivateLocked(owner, want_bytes, have_bytes);
  }

  // Records an owner's largest registered process-arena engine demand.
  // Null owners are ignored.
  void UpdateShared(const void* owner, uint64_t want_bytes) {
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    UpdateSharedLocked(owner, want_bytes);
  }

  // Atomically updates both the private arena state and the shared process
  // arena demand for `owner`. Null owners are ignored.
  void UpdateOwner(const void* owner, uint64_t private_want_bytes,
                   uint64_t private_have_bytes, uint64_t shared_want_bytes) {
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    UpdatePrivateLocked(owner, private_want_bytes, private_have_bytes);
    UpdateSharedLocked(owner, shared_want_bytes);
  }

  // Records the currently allocated size of the shared process-wide activation
  // arena.
  void SetSharedHave(uint64_t have_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    shared_have_ = have_bytes;
  }

  // Removes all private and shared-arena entries registered for `owner`.
  void Erase(const void* owner) {
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    private_pending_.erase(owner);
    shared_wants_.erase(owner);
  }

  // Returns the saturating sum of unallocated activation-arena bytes across
  // all owners other than `owner`:
  //   sum_{o != owner} max(0, want[o] - have[o])
  //   + max(0, max_{o != owner}(shared_want[o]) - shared_have).
  uint64_t PendingExcluding(const void* owner) const {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t total = 0;
    for (const auto& [entry_owner, pending] : private_pending_) {
      if (entry_owner == owner) continue;
      total = SatAdd(total, pending);
    }
    uint64_t max_foreign_shared_want = 0;
    for (const auto& [entry_owner, want] : shared_wants_) {
      if (entry_owner == owner) continue;
      if (want > max_foreign_shared_want) {
        max_foreign_shared_want = want;
      }
    }
    if (max_foreign_shared_want > shared_have_) {
      total = SatAdd(total, max_foreign_shared_want - shared_have_);
    }
    return total;
  }

 private:
  static constexpr uint64_t SatAdd(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b
               ? std::numeric_limits<uint64_t>::max()
               : a + b;
  }

  void UpdatePrivateLocked(const void* owner, uint64_t want_bytes,
                           uint64_t have_bytes) {
    const uint64_t pending =
        want_bytes > have_bytes ? want_bytes - have_bytes : 0;
    if (pending == 0) {
      private_pending_.erase(owner);
    } else {
      private_pending_[owner] = pending;
    }
  }

  void UpdateSharedLocked(const void* owner, uint64_t want_bytes) {
    if (want_bytes == 0) {
      shared_wants_.erase(owner);
    } else {
      shared_wants_[owner] = want_bytes;
    }
  }

  mutable std::mutex mutex_;
  std::unordered_map<const void*, uint64_t> private_pending_;
  std::unordered_map<const void*, uint64_t> shared_wants_;
  uint64_t shared_have_ = 0;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_ARENA_H_
