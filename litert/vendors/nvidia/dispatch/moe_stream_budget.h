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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_BUDGET_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_BUDGET_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "absl/numeric/int128.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_stream_budget {

// The current and next cache-mode launches must fit without borrowing.
inline constexpr int MinimumSlots(int top_k) {
  return std::max(64, 2 * moe_cache::kCacheRows * top_k);
}

inline uint64_t BorrowedSlots(uint64_t arena_bytes, uint64_t small_max,
                              uint64_t stride) {
  if (arena_bytes <= small_max || stride == 0) return 0;
  const uint64_t idle = arena_bytes - small_max;
  return (idle - idle / 4 - (idle % 4 != 0)) / stride;
}

inline uint64_t AvailableBytes(uint64_t free_bytes, uint64_t pending_bytes,
                               uint64_t reserve_bytes = 0) {
  const uint64_t reserve = std::max<uint64_t>(512ull << 20, reserve_bytes);
  if (free_bytes <= reserve || free_bytes - reserve <= pending_bytes) return 0;
  return free_bytes - reserve - pending_bytes;
}

// Resolve once, outside capture, after the engines and arena exist. An
// explicit positive budget is already a per-cache share. Zero requests the
// minimum, not a cache-less execution of a file-backed expert.
inline Expected<int> ResolveSlots(int top_k, uint64_t stride,
                                  int64_t device_cache_bytes,
                                  uint64_t free_bytes,
                                  uint64_t pending_bytes = 0,
                                  uint64_t reserve_bytes = 0) {
  if (top_k < 1 || top_k > moe_cache::kMaxFills / moe_cache::kCacheRows ||
      stride == 0 || device_cache_bytes < -1) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid top_k, stride or device cache budget");
  }
  const int minimum = MinimumSlots(top_k);
  if (device_cache_bytes == 0) return minimum;
  const uint64_t bytes = device_cache_bytes < 0
                             ? AvailableBytes(free_bytes, pending_bytes,
                                              reserve_bytes)
                             : static_cast<uint64_t>(device_cache_bytes);
  const uint64_t slots = bytes / stride;
  if (slots < static_cast<uint64_t>(minimum)) {
    return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                 "Device cache has room for " + std::to_string(slots) +
                     " slots; minimum is " + std::to_string(minimum));
  }
  return static_cast<int>(std::min<uint64_t>(slots, moe_cache::kMaxKeys));
}

struct Share {
  uint64_t bank_bytes;
  uint64_t minimum_bytes;
};

// Clamp small shares to their minima and redistribute the rest by bank
// weight. Dividing only after multiplying avoids rounding away small banks.
inline Expected<std::vector<uint64_t>> ShareBytes(
    uint64_t available, const std::vector<Share>& shares) {
  absl::uint128 weight = 0;
  uint64_t remaining = available;
  for (const auto& share : shares) {
    if (share.bank_bytes == 0) {
      return Error(kLiteRtStatusErrorInvalidArgument, "Empty cache bank");
    }
    if (share.minimum_bytes > remaining) {
      return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                   "Device cache cannot fit the minimum for every session");
    }
    remaining -= share.minimum_bytes;
    weight += share.bank_bytes;
  }
  std::vector<uint64_t> bytes(shares.size());
  bool clamped;
  do {
    clamped = false;
    for (size_t i = 0; i < shares.size(); ++i) {
      if (bytes[i] != 0) continue;
      const auto& share = shares[i];
      if (absl::uint128(available) * share.bank_bytes / weight <
          share.minimum_bytes) {
        bytes[i] = share.minimum_bytes;
        available -= bytes[i];
        weight -= share.bank_bytes;
        clamped = true;
      }
    }
  } while (clamped);
  for (size_t i = 0; i < shares.size(); ++i) {
    if (bytes[i] == 0) {
      bytes[i] = static_cast<uint64_t>(absl::uint128(available) *
                                       shares[i].bank_bytes / weight);
    }
  }
  return bytes;
}

// Coordinates Tier 0 budgets across concurrent LUT cache owners in one process
// (for example, a base model and a cloned MTP drafter).
// - Auto mode (available_bytes from cudaMemGetInfo): unallocated owners share
//   available_bytes proportionally by bank bytes, at least their minimum.
//   Already-allocated owners are skipped because cudaMemGetInfo already
//   reflects their allocations.
// - Fixed mode (explicit positive device_cache_bytes): the budget is one
//   process-wide total across all LUT owners. Bytes already committed by
//   allocated owners are subtracted first; what remains is shared among
//   registered unallocated owners, or given to a late-arriving owner, failing
//   with "cannot fit the minimum" only when what remains is below its minimum.
class ProcessBudget {
 public:
  void Update(const void* owner, uint64_t bank_bytes, uint64_t minimum_bytes) {
    Entry& entry = FindOrInsert(owner);
    entry.bank_bytes = bank_bytes;
    entry.minimum_bytes = minimum_bytes;
  }

  void MarkAllocated(const void* owner, uint64_t allocated_bytes) {
    for (Entry& entry : entries_) {
      if (entry.owner == owner) {
        entry.allocated = true;
        entry.allocated_bytes = allocated_bytes;
        return;
      }
    }
  }

  void Unregister(const void* owner) {
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].owner == owner) {
        entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
        return;
      }
    }
  }

  Expected<uint64_t> ComputeAutoShare(const void* owner,
                                      uint64_t available_bytes) const {
    std::vector<Share> shares;
    size_t owner_index = entries_.size();
    for (const Entry& entry : entries_) {
      if (entry.allocated || entry.bank_bytes == 0) continue;
      if (entry.owner == owner) owner_index = shares.size();
      shares.push_back({entry.bank_bytes, entry.minimum_bytes});
    }
    if (owner_index == entries_.size() || shares.size() == 1) {
      return available_bytes;
    }
    auto bytes = ShareBytes(available_bytes, shares);
    if (!bytes) return bytes.Error();
    return (*bytes)[owner_index];
  }

  Expected<uint64_t> ComputeFixedShare(const void* owner,
                                       uint64_t fixed_budget_bytes) const {
    uint64_t used = 0;
    std::vector<Share> shares;
    size_t owner_index = entries_.size();
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    for (const Entry& entry : entries_) {
      if (entry.allocated) {
        if (entry.owner != owner) {
          used = entry.allocated_bytes > kMax - used
                     ? kMax
                     : used + entry.allocated_bytes;
        }
        continue;
      }
      if (entry.bank_bytes == 0) continue;
      if (entry.owner == owner) owner_index = shares.size();
      shares.push_back({entry.bank_bytes, entry.minimum_bytes});
    }
    const uint64_t remaining =
        fixed_budget_bytes > used ? fixed_budget_bytes - used : 0;
    if (owner_index == entries_.size()) {
      return remaining;
    }
    auto bytes = ShareBytes(remaining, shares);
    if (!bytes) return bytes.Error();
    return (*bytes)[owner_index];
  }

 private:
  struct Entry {
    const void* owner = nullptr;
    uint64_t bank_bytes = 0;
    uint64_t minimum_bytes = 0;
    bool allocated = false;
    uint64_t allocated_bytes = 0;
  };

  Entry& FindOrInsert(const void* owner) {
    for (Entry& entry : entries_) {
      if (entry.owner == owner) return entry;
    }
    entries_.push_back(Entry{owner});
    return entries_.back();
  }

  std::vector<Entry> entries_;
};

}  // namespace litert::nvidia::moe_stream_budget

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_BUDGET_H_
