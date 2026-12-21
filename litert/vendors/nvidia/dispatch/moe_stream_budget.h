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

}  // namespace litert::nvidia::moe_stream_budget

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_BUDGET_H_
