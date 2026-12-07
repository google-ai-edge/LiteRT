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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_PLACEMENT_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_PLACEMENT_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace litert::nvidia {

// Default VRAM reserve (MiB) kept free after placing MoE expert arenas on the
// device when LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB is unset.
inline constexpr int64_t kMoeDefaultDeviceReserveMb = 512;

// Device memory inputs to PlanMoePlacement for one batch of expert arenas.
struct MoePlacementBudget {
  uint64_t free_bytes = 0;      // cudaMemGetInfo free bytes at placement
  uint64_t total_bytes = 0;     // cudaMemGetInfo total device bytes
  uint64_t headroom_bytes = 0;  // LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB or def
  uint64_t need_after_bytes =
      0;  // post-arena device memory estimate (0 if off)
};

enum class MoePlacementForce { kNone, kHost, kDevice };

// Saturating unsigned 64-bit addition (portable across MSVC/Clang/GCC).
inline constexpr uint64_t MoePlacementSatAdd(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b
             ? std::numeric_limits<uint64_t>::max()
             : a + b;
}

// Converts a MiB reserve value to bytes: negative values clamp to 0 and huge
// values saturate to UINT64_MAX instead of wrapping on shift.
inline constexpr uint64_t MoePlacementMbToBytes(int64_t megabytes) {
  if (megabytes <= 0) return 0;
  const uint64_t mb = static_cast<uint64_t>(megabytes);
  constexpr uint64_t kMaxMb = std::numeric_limits<uint64_t>::max() >> 20;
  return mb > kMaxMb ? std::numeric_limits<uint64_t>::max() : (mb << 20);
}

// Total reserve in bytes (headroom + post-arena need), saturating on overflow.
inline constexpr uint64_t MoePlacementReserveBytes(
    const MoePlacementBudget& budget) {
  return MoePlacementSatAdd(budget.headroom_bytes, budget.need_after_bytes);
}

// Exact check for `free_bytes >= arena_bytes + headroom_bytes +
// need_after_bytes` in mathematical integers without overflow or wrap.
inline constexpr bool MoeArenaFitsOnDevice(uint64_t free_bytes,
                                           uint64_t arena_bytes,
                                           uint64_t headroom_bytes,
                                           uint64_t need_after_bytes) {
  if (free_bytes < headroom_bytes) return false;
  const uint64_t after_headroom = free_bytes - headroom_bytes;
  if (after_headroom < need_after_bytes) return false;
  return after_headroom - need_after_bytes >= arena_bytes;
}

// Parses LITERT_NVIDIA_MOE_PLACEMENT ("host", "device", or anything else for
// automatic placement).
inline MoePlacementForce ParseMoePlacementForce(const char* value) {
  if (value != nullptr) {
    if (std::strcmp(value, "host") == 0) return MoePlacementForce::kHost;
    if (std::strcmp(value, "device") == 0) return MoePlacementForce::kDevice;
  }
  return MoePlacementForce::kNone;
}

// Decides device (1) vs. pinned host (0) placement for each arena in load
// order: greedy, keeping `headroom_bytes + need_after_bytes` free after every
// arena placed on the device. Writes the remaining free bytes (saturated at 0
// when `force == kDevice`) to `free_after` if non-null.
inline std::vector<uint8_t> PlanMoePlacement(
    const MoePlacementBudget& budget, MoePlacementForce force,
    const std::vector<uint64_t>& arena_bytes, uint64_t* free_after = nullptr) {
  std::vector<uint8_t> on_device(arena_bytes.size(), 0);
  uint64_t remaining = budget.free_bytes;
  if (force == MoePlacementForce::kHost) {
    if (free_after != nullptr) *free_after = remaining;
    return on_device;
  }
  if (force == MoePlacementForce::kDevice) {
    for (size_t i = 0; i < arena_bytes.size(); ++i) {
      on_device[i] = 1;
      remaining = remaining >= arena_bytes[i] ? remaining - arena_bytes[i] : 0;
    }
    if (free_after != nullptr) *free_after = remaining;
    return on_device;
  }
  for (size_t i = 0; i < arena_bytes.size(); ++i) {
    if (MoeArenaFitsOnDevice(remaining, arena_bytes[i], budget.headroom_bytes,
                             budget.need_after_bytes)) {
      on_device[i] = 1;
      remaining -= arena_bytes[i];
    }
  }
  if (free_after != nullptr) *free_after = remaining;
  return on_device;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_PLACEMENT_H_
