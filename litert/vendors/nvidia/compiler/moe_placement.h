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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <utility>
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

// Saturating subtraction of device memory that other models' engines have
// registered but not yet allocated (`pending_bytes`) from `free_bytes`.
inline constexpr uint64_t MoeFreeAfterPending(uint64_t free_bytes,
                                              uint64_t pending_bytes) {
  return free_bytes > pending_bytes ? free_bytes - pending_bytes : 0;
}

// Mode of LITERT_NVIDIA_MOE_FOREIGN_PENDING:
//   kAuto (unset / "" / "auto"): subtract only when the process holds at least
//     one engine whose plan carries the share-process-arena flag.
//   kOff ("0"): never subtract.
//   kOn ("1" or any other non-empty value): subtract unless manual reserve is
//     active.
enum class MoeForeignPendingMode { kAuto, kOff, kOn };

inline MoeForeignPendingMode ParseMoeForeignPendingMode(const char* value) {
  if (value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0) {
    return MoeForeignPendingMode::kAuto;
  }
  if (std::strcmp(value, "0") == 0) {
    return MoeForeignPendingMode::kOff;
  }
  return MoeForeignPendingMode::kOn;
}

// Bytes of foreign pending device memory to subtract from free device memory.
// Returns 0 when disabled (kOff), when an explicit manual device reserve is
// active, or in kAuto mode when no engine in the process carries a
// share-process-arena plan.
inline constexpr uint64_t MoeForeignPendingToSubtract(
    MoeForeignPendingMode mode, bool shared_arena_plans, bool manual_reserve,
    uint64_t pending_bytes) {
  if (mode == MoeForeignPendingMode::kOff || manual_reserve) {
    return 0;
  }
  if (mode == MoeForeignPendingMode::kAuto && !shared_arena_plans) {
    return 0;
  }
  return pending_bytes;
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

// Rounds `bytes` up to a multiple of `granule_bytes` (0 or 1: exact; 0 stays
// 0), saturating at UINT64_MAX instead of wrapping.
inline constexpr uint64_t MoePlacementRoundUp(uint64_t bytes,
                                              uint64_t granule_bytes) {
  if (bytes == 0 || granule_bytes <= 1) return bytes;
  const uint64_t rem = bytes % granule_bytes;
  if (rem == 0) return bytes;
  return MoePlacementSatAdd(bytes, granule_bytes - rem);
}

struct MoeArenaCost {
  uint64_t device_bytes = 0;  // on the device
  uint64_t host_cost = 0;     // bytes of its host layout (what crosses the bus)
  uint64_t host_stage_bytes =
      0;  // its decode staging on the device when hosted
  uint64_t host_prefetch_bytes =
      0;                      // its share of the prefill buffer when hosted
  uint8_t pinned_device = 0;  // already on the device (promotion pass)
};

struct MoePlacementBudgetV2 {
  uint64_t free_bytes = 0;
  uint64_t headroom_bytes = 0;  // LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB
  uint64_t post_alloc_bytes =
      0;                     // what is allocated after the arenas (0: unknown)
  uint64_t slack_bytes = 0;  // added to the capacity (promotion pass)
  uint64_t granule_bytes = 0;  // device allocation granule (2 MiB); 0: exact
};

struct MoePlacementResult {
  std::vector<uint8_t> on_device;
  uint64_t device_bytes = 0, stage_bytes = 0, host_cost = 0, free_after = 0;
  bool exact = true;
};

namespace moe_placement_internal {

inline constexpr size_t kMaxExactClasses = 6;
inline constexpr uint64_t kMaxExactCombinations = uint64_t{1} << 20;

// Portable 128-bit unsigned integer (no __uint128_t, safe on MSVC/LLP64).
struct U128 {
  uint64_t hi = 0;
  uint64_t lo = 0;

  static constexpr U128 FromU64(uint64_t v) { return U128{0, v}; }

  static constexpr U128 Add(U128 a, U128 b) {
    const uint64_t lo_sum = a.lo + b.lo;
    const uint64_t carry = lo_sum < a.lo ? 1u : 0u;
    return U128{a.hi + b.hi + carry, lo_sum};
  }

  static constexpr U128 AddU64(U128 a, uint64_t b) {
    return Add(a, FromU64(b));
  }

  static constexpr U128 Sub(U128 a, U128 b) {
    const uint64_t borrow = a.lo < b.lo ? 1u : 0u;
    return U128{a.hi - b.hi - borrow, a.lo - b.lo};
  }

  static constexpr U128 MulU64(uint64_t a, uint64_t b) {
    const uint64_t a_lo = a & 0xffffffffu;
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = b & 0xffffffffu;
    const uint64_t b_hi = b >> 32;
    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;
    const uint64_t mid1 = (p0 >> 32) + (p1 & 0xffffffffu) + (p2 & 0xffffffffu);
    const uint64_t lo_res = (p0 & 0xffffffffu) | (mid1 << 32);
    const uint64_t hi_res = p3 + (p1 >> 32) + (p2 >> 32) + (mid1 >> 32);
    return U128{hi_res, lo_res};
  }

  constexpr uint64_t SaturateU64() const {
    return hi != 0 ? std::numeric_limits<uint64_t>::max() : lo;
  }
};

inline constexpr bool operator==(U128 a, U128 b) {
  return a.hi == b.hi && a.lo == b.lo;
}

inline constexpr bool operator<(U128 a, U128 b) {
  return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

inline constexpr bool operator<=(U128 a, U128 b) { return a < b || a == b; }

inline constexpr bool operator>(U128 a, U128 b) { return b < a; }

inline constexpr U128 RoundUp128(uint64_t bytes, uint64_t granule_bytes) {
  if (bytes == 0 || granule_bytes <= 1) return U128::FromU64(bytes);
  const uint64_t rem = bytes % granule_bytes;
  if (rem == 0) return U128::FromU64(bytes);
  return U128::AddU64(U128::FromU64(bytes), granule_bytes - rem);
}

struct RoundedArena {
  U128 dev;
  uint64_t host_cost = 0;
  U128 stage;
  U128 prefetch;
  bool pinned = false;
  bool prefetchable = false;
};

struct ArenaClass {
  U128 dev;
  uint64_t host_cost = 0;
  U128 stage;
  U128 prefetch;
  bool prefetchable = false;
  std::vector<size_t> indices;  // ascending load order
};

struct EvalSummary {
  U128 dev_bytes;
  U128 stage_bytes;  // sum ceil(stage) + ceil(max prefetch) when charged
  U128 host_cost;
  size_t hosted_count = 0;
};

inline EvalSummary EvaluatePlacement(const std::vector<RoundedArena>& rounded,
                                     const std::vector<uint8_t>& on_device,
                                     int32_t prefetch_min_hosted = 1) {
  EvalSummary s;
  U128 max_prefetch;
  size_t hosted_prefetchable = 0;
  for (size_t i = 0; i < rounded.size(); ++i) {
    if (on_device[i] != 0) {
      if (!rounded[i].pinned) {
        s.dev_bytes = U128::Add(s.dev_bytes, rounded[i].dev);
      }
    } else {
      ++s.hosted_count;
      s.host_cost = U128::AddU64(s.host_cost, rounded[i].host_cost);
      s.stage_bytes = U128::Add(s.stage_bytes, rounded[i].stage);
      if (rounded[i].prefetchable) {
        ++hosted_prefetchable;
      }
      if (max_prefetch < rounded[i].prefetch) {
        max_prefetch = rounded[i].prefetch;
      }
    }
  }
  const size_t min_hosted = prefetch_min_hosted > 1
                                ? static_cast<size_t>(prefetch_min_hosted)
                                : size_t{1};
  if (hosted_prefetchable >= min_hosted) {
    s.stage_bytes = U128::Add(s.stage_bytes, max_prefetch);
  }
  return s;
}

// Lexicographic preference: earliest load-order index stays on device (1 > 0).
inline bool DeviceOrderBetter(const std::vector<uint8_t>& a,
                              const std::vector<uint8_t>& b) {
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) return a[i] > b[i];
  }
  return false;
}

inline MoePlacementResult FinalizeResult(
    const MoePlacementBudgetV2& budget,
    const std::vector<RoundedArena>& rounded, std::vector<uint8_t> on_device,
    bool exact, int32_t prefetch_min_hosted = 1) {
  const EvalSummary s =
      EvaluatePlacement(rounded, on_device, prefetch_min_hosted);
  const U128 avail =
      U128::AddU64(U128::FromU64(budget.free_bytes), budget.slack_bytes);
  const U128 used = U128::Add(s.dev_bytes, s.stage_bytes);
  const U128 free_after = avail < used ? U128{0, 0} : U128::Sub(avail, used);
  MoePlacementResult out;
  out.on_device = std::move(on_device);
  out.device_bytes = s.dev_bytes.SaturateU64();
  out.stage_bytes = s.stage_bytes.SaturateU64();
  out.host_cost = s.host_cost.SaturateU64();
  out.free_after = free_after.SaturateU64();
  out.exact = exact;
  return out;
}

// PlanMoePlacementV2 with a threshold on the shared prefetch buffer: the
// largest `host_prefetch_bytes` among the hosted arenas is charged only when
// at least `prefetch_min_hosted` (1 if lower) prefetchable arenas are hosted.
// `is_prefetchable[i]` tells whether arena i counts toward that threshold; an
// arena past the end of it counts when its `host_prefetch_bytes` is nonzero.
inline MoePlacementResult PlanMoePlacementV2Impl(
    const MoePlacementBudgetV2& budget, MoePlacementForce force,
    const std::vector<MoeArenaCost>& arenas, int32_t prefetch_min_hosted,
    const std::vector<uint8_t>& is_prefetchable) {
  const size_t n = arenas.size();
  if (n == 0) {
    MoePlacementResult out;
    out.free_after = MoePlacementSatAdd(budget.free_bytes, budget.slack_bytes);
    out.exact = true;
    return out;
  }

  const int32_t min_prefetch_hosted =
      prefetch_min_hosted > 1 ? prefetch_min_hosted : 1;

  std::vector<RoundedArena> rounded(n);
  for (size_t i = 0; i < n; ++i) {
    rounded[i].dev = RoundUp128(arenas[i].device_bytes, budget.granule_bytes);
    rounded[i].host_cost = arenas[i].host_cost;
    rounded[i].stage =
        RoundUp128(arenas[i].host_stage_bytes, budget.granule_bytes);
    rounded[i].prefetch =
        RoundUp128(arenas[i].host_prefetch_bytes, budget.granule_bytes);
    rounded[i].pinned = arenas[i].pinned_device != 0;
    rounded[i].prefetchable =
        i < is_prefetchable.size()
            ? is_prefetchable[i] != 0
            : (rounded[i].prefetch.hi != 0 || rounded[i].prefetch.lo != 0);
  }

  if (force == MoePlacementForce::kHost) {
    // Forced host places every arena on host (ignoring pinned_device).
    for (size_t i = 0; i < n; ++i) rounded[i].pinned = false;
    return FinalizeResult(budget, rounded, std::vector<uint8_t>(n, 0),
                          /*exact=*/true, min_prefetch_hosted);
  }
  if (force == MoePlacementForce::kDevice) {
    return FinalizeResult(budget, rounded, std::vector<uint8_t>(n, 1),
                          /*exact=*/true, min_prefetch_hosted);
  }

  std::vector<uint8_t> pinned_only(n, 0);
  std::vector<size_t> unpinned_indices;
  unpinned_indices.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (rounded[i].pinned) {
      pinned_only[i] = 1;
    } else {
      unpinned_indices.push_back(i);
    }
  }

  if (unpinned_indices.empty()) {
    return FinalizeResult(budget, rounded, std::move(pinned_only),
                          /*exact=*/true, min_prefetch_hosted);
  }

  const uint64_t reserve =
      std::max(budget.headroom_bytes, budget.post_alloc_bytes);
  const U128 avail =
      U128::AddU64(U128::FromU64(budget.free_bytes), budget.slack_bytes);
  const U128 reserve128 = U128::FromU64(reserve);
  if (avail < reserve128) {
    // Capacity below zero: host every unpinned arena.
    return FinalizeResult(budget, rounded, std::move(pinned_only),
                          /*exact=*/true, min_prefetch_hosted);
  }
  const U128 capacity = U128::Sub(avail, reserve128);

  // Partition unpinned arenas into identical rounded classes.
  std::vector<ArenaClass> classes;
  for (const size_t idx : unpinned_indices) {
    const RoundedArena& ra = rounded[idx];
    bool matched = false;
    for (ArenaClass& cls : classes) {
      if (cls.dev == ra.dev && cls.host_cost == ra.host_cost &&
          cls.stage == ra.stage && cls.prefetch == ra.prefetch &&
          cls.prefetchable == ra.prefetchable) {
        cls.indices.push_back(idx);
        matched = true;
        break;
      }
    }
    if (!matched) {
      ArenaClass cls;
      cls.dev = ra.dev;
      cls.host_cost = ra.host_cost;
      cls.stage = ra.stage;
      cls.prefetch = ra.prefetch;
      cls.prefetchable = ra.prefetchable;
      cls.indices.push_back(idx);
      classes.push_back(std::move(cls));
    }
  }

  bool use_exact = classes.size() <= kMaxExactClasses;
  if (use_exact) {
    uint64_t combos = 1;
    for (const ArenaClass& cls : classes) {
      const uint64_t choices = static_cast<uint64_t>(cls.indices.size()) + 1u;
      if (combos > kMaxExactCombinations / choices) {
        use_exact = false;
        break;
      }
      combos *= choices;
    }
  }

  if (use_exact) {
    const size_t num_classes = classes.size();
    std::vector<size_t> cur_dev_counts(num_classes, 0);
    std::vector<size_t> best_dev_counts(num_classes, 0);
    bool found = false;
    U128 best_host_cost;
    size_t best_hosted = n + 1;
    std::vector<uint8_t> best_vec;
    std::vector<uint8_t> tmp_vec(n, 0);

    // Recursive DFS over at most 6 classes.
    struct Searcher {
      const std::vector<ArenaClass>& classes;
      U128 capacity;
      size_t prefetch_min_hosted;
      std::vector<size_t>& cur_counts;
      std::vector<size_t>& best_counts;
      bool& found;
      U128& best_host_cost;
      size_t& best_hosted;
      std::vector<uint8_t>& best_vec;
      std::vector<uint8_t>& tmp_vec;
      const std::vector<uint8_t>& pinned_only;

      void Materialize(const std::vector<size_t>& counts,
                       std::vector<uint8_t>* out) const {
        *out = pinned_only;
        for (size_t c = 0; c < classes.size(); ++c) {
          for (size_t j = 0; j < counts[c]; ++j) {
            (*out)[classes[c].indices[j]] = 1;
          }
        }
      }

      void Dfs(size_t c, U128 cur_dev, U128 cur_stage, U128 cur_max_prefetch,
               U128 cur_host_cost, size_t cur_hosted,
               size_t cur_hosted_prefetchable) const {
        if (c == classes.size()) {
          const U128 effective_prefetch =
              cur_hosted_prefetchable >= prefetch_min_hosted ? cur_max_prefetch
                                                             : U128{0, 0};
          const U128 total_mem =
              U128::Add(U128::Add(cur_dev, cur_stage), effective_prefetch);
          if (capacity < total_mem) return;
          if (!found || cur_host_cost < best_host_cost ||
              (cur_host_cost == best_host_cost && cur_hosted < best_hosted)) {
            found = true;
            best_host_cost = cur_host_cost;
            best_hosted = cur_hosted;
            best_counts = cur_counts;
            best_vec.clear();
          } else if (cur_host_cost == best_host_cost &&
                     cur_hosted == best_hosted) {
            if (best_vec.empty()) Materialize(best_counts, &best_vec);
            Materialize(cur_counts, &tmp_vec);
            if (DeviceOrderBetter(tmp_vec, best_vec)) {
              best_counts = cur_counts;
              best_vec = tmp_vec;
            }
          }
          return;
        }
        const ArenaClass& cls = classes[c];
        const size_t count = cls.indices.size();
        // Enumerate from most on device down to 0 so best bounds tighten fast.
        for (size_t on_dev = count + 1; on_dev-- > 0;) {
          const size_t hosted = count - on_dev;
          const U128 add_dev = U128::MulU64(on_dev, cls.dev.lo);
          const U128 next_dev =
              cls.dev.hi == 0
                  ? U128::Add(cur_dev, add_dev)
                  : U128::Add(cur_dev,
                              U128{cls.dev.hi * static_cast<uint64_t>(on_dev) +
                                       add_dev.hi,
                                   add_dev.lo});
          const U128 add_stage = U128::MulU64(hosted, cls.stage.lo);
          const U128 next_stage =
              cls.stage.hi == 0
                  ? U128::Add(cur_stage, add_stage)
                  : U128::Add(
                        cur_stage,
                        U128{cls.stage.hi * static_cast<uint64_t>(hosted) +
                                 add_stage.hi,
                             add_stage.lo});
          const size_t next_hosted_prefetchable =
              cur_hosted_prefetchable + (cls.prefetchable ? hosted : 0);
          const U128 next_prefetch =
              (hosted > 0 && cur_max_prefetch < cls.prefetch)
                  ? cls.prefetch
                  : cur_max_prefetch;
          const U128 lower_prefetch =
              next_hosted_prefetchable >= prefetch_min_hosted ? next_prefetch
                                                              : U128{0, 0};
          const U128 lower_mem =
              U128::Add(U128::Add(next_dev, next_stage), lower_prefetch);
          if (capacity < lower_mem) continue;
          const U128 next_host_cost =
              U128::Add(cur_host_cost, U128::MulU64(hosted, cls.host_cost));
          const size_t next_hosted = cur_hosted + hosted;
          if (found && (best_host_cost < next_host_cost ||
                        (best_host_cost == next_host_cost &&
                         best_hosted < next_hosted))) {
            continue;
          }
          cur_counts[c] = on_dev;
          Dfs(c + 1, next_dev, next_stage, next_prefetch, next_host_cost,
              next_hosted, next_hosted_prefetchable);
        }
      }
    };

    const Searcher searcher{classes,
                            capacity,
                            static_cast<size_t>(min_prefetch_hosted),
                            cur_dev_counts,
                            best_dev_counts,
                            found,
                            best_host_cost,
                            best_hosted,
                            best_vec,
                            tmp_vec,
                            pinned_only};
    searcher.Dfs(0, U128{0, 0}, U128{0, 0}, U128{0, 0}, U128{0, 0}, 0, 0);

    if (!found) {
      return FinalizeResult(budget, rounded, std::move(pinned_only),
                            /*exact=*/true, min_prefetch_hosted);
    }
    std::vector<uint8_t> final_vec;
    searcher.Materialize(best_dev_counts, &final_vec);
    return FinalizeResult(budget, rounded, std::move(final_vec),
                          /*exact=*/true, min_prefetch_hosted);
  }

  // Greedy fallback (> 6 classes or > 2^20 combinations): sort unpinned arenas
  // by descending host_cost / device_bytes (exact 128-bit cross-product).
  std::sort(unpinned_indices.begin(), unpinned_indices.end(),
            [&](size_t a, size_t b) {
              const uint64_t a_dev = rounded[a].dev.SaturateU64();
              const uint64_t b_dev = rounded[b].dev.SaturateU64();
              const uint64_t a_cost = rounded[a].host_cost;
              const uint64_t b_cost = rounded[b].host_cost;
              if (a_dev == 0 && b_dev == 0) {
                if (a_cost != b_cost) return a_cost > b_cost;
                return a < b;
              }
              if (a_dev == 0) return true;
              if (b_dev == 0) return false;
              const U128 lhs = U128::MulU64(a_cost, b_dev);
              const U128 rhs = U128::MulU64(b_cost, a_dev);
              if (!(lhs == rhs)) return rhs < lhs;
              if (a_cost != b_cost) return a_cost > b_cost;
              if (a_dev != b_dev) return a_dev < b_dev;
              return a < b;
            });

  bool best_found = false;
  EvalSummary best_summary;
  std::vector<uint8_t> best_vec = pinned_only;

  auto consider = [&](const std::vector<uint8_t>& cand) {
    const EvalSummary s =
        EvaluatePlacement(rounded, cand, min_prefetch_hosted);
    const U128 total_mem = U128::Add(s.dev_bytes, s.stage_bytes);
    if (capacity < total_mem) return false;
    if (!best_found || s.host_cost < best_summary.host_cost ||
        (s.host_cost == best_summary.host_cost &&
         s.hosted_count < best_summary.hosted_count) ||
        (s.host_cost == best_summary.host_cost &&
         s.hosted_count == best_summary.hosted_count &&
         DeviceOrderBetter(cand, best_vec))) {
      best_found = true;
      best_summary = s;
      best_vec = cand;
    }
    return true;
  };

  // Check all-on-device first, then prefixes of the greedy order (handles
  // prefetch buffer release when the last large hosted arena moves to device),
  // and also incremental greedy additions.
  {
    std::vector<uint8_t> prefix(n, 1);
    if (consider(prefix)) {
      return FinalizeResult(budget, rounded, std::move(best_vec),
                            /*exact=*/false, min_prefetch_hosted);
    }
    for (size_t k = unpinned_indices.size(); k-- > 0;) {
      prefix[unpinned_indices[k]] = 0;
      consider(prefix);
    }
  }
  {
    std::vector<uint8_t> greedy = pinned_only;
    for (const size_t idx : unpinned_indices) {
      greedy[idx] = 1;
      const EvalSummary s =
          EvaluatePlacement(rounded, greedy, min_prefetch_hosted);
      const U128 total_mem = U128::Add(s.dev_bytes, s.stage_bytes);
      if (capacity < total_mem) {
        greedy[idx] = 0;
      } else {
        consider(greedy);
      }
    }
  }
  if (!best_found) {
    // When all-hosted itself exceeds capacity (e.g., sum(stage) + max(prefetch)
    // > capacity), also search feasibility-first demotions from all-on-device:
    // (a) by descending net VRAM freed when hosted (dev - stage), and
    // (b) by ascending prefetch size (keeping large-prefetch arenas on device).
    auto try_demotion_order = [&](const std::vector<size_t>& demote_order) {
      std::vector<uint8_t> cand(n, 1);
      for (const size_t idx : demote_order) {
        cand[idx] = 0;
        if (consider(cand)) {
          // Once feasible, try re-promoting hosted arenas in value order.
          std::vector<uint8_t> refined = cand;
          for (const size_t promote_idx : unpinned_indices) {
            if (refined[promote_idx] != 0) continue;
            refined[promote_idx] = 1;
            const EvalSummary rs =
                EvaluatePlacement(rounded, refined, min_prefetch_hosted);
            if (capacity < U128::Add(rs.dev_bytes, rs.stage_bytes)) {
              refined[promote_idx] = 0;
            } else {
              consider(refined);
            }
          }
        }
      }
    };
    std::vector<size_t> by_net_freed = unpinned_indices;
    std::sort(by_net_freed.begin(), by_net_freed.end(),
              [&](size_t a, size_t b) {
                const bool a_pos = rounded[a].stage <= rounded[a].dev;
                const bool b_pos = rounded[b].stage <= rounded[b].dev;
                if (a_pos != b_pos) return a_pos;
                if (a_pos) {
                  const U128 da = U128::Sub(rounded[a].dev, rounded[a].stage);
                  const U128 db = U128::Sub(rounded[b].dev, rounded[b].stage);
                  if (!(da == db)) return db < da;
                } else {
                  const U128 da = U128::Sub(rounded[a].stage, rounded[a].dev);
                  const U128 db = U128::Sub(rounded[b].stage, rounded[b].dev);
                  if (!(da == db)) return da < db;
                }
                return a > b;
              });
    try_demotion_order(by_net_freed);

    std::vector<size_t> by_small_prefetch = unpinned_indices;
    std::sort(by_small_prefetch.begin(), by_small_prefetch.end(),
              [&](size_t a, size_t b) {
                if (!(rounded[a].prefetch == rounded[b].prefetch)) {
                  return rounded[a].prefetch < rounded[b].prefetch;
                }
                if (!(rounded[a].dev == rounded[b].dev)) {
                  return rounded[b].dev < rounded[a].dev;
                }
                return a > b;
              });
    try_demotion_order(by_small_prefetch);
  }

  return FinalizeResult(budget, rounded, std::move(best_vec),
                        /*exact=*/false, min_prefetch_hosted);
}

}  // namespace moe_placement_internal

// Cost-aware, granule-aware MoE arena placement planner.
//
// Capacity C = free_bytes + slack_bytes - max(headroom_bytes,
// post_alloc_bytes); if below zero, every unpinned arena is hosted. A device
// set D (containing all `pinned_device` arenas, which are already allocated on
// the device) is feasible when:
//   sum_{D \ pinned} ceil(device) + sum_{not D} ceil(stage) +
//       ceil(max_{not D} prefetch) <= C.
// Lexicographic objective: minimize total `host_cost`, then fewest hosted
// arenas, then earliest in load order stay on the device. Exact over up to 6
// arena classes and 2^20 combinations; falls back to greedy by
// `host_cost / device_bytes` with `exact = false` beyond that.
inline MoePlacementResult PlanMoePlacementV2(
    const MoePlacementBudgetV2& budget, MoePlacementForce force,
    const std::vector<MoeArenaCost>& arenas) {
  return moe_placement_internal::PlanMoePlacementV2Impl(
      budget, force, arenas, /*prefetch_min_hosted=*/1,
      /*is_prefetchable=*/{});
}

// First-run promotion planner: keeps all currently-on-device arenas pinned
// (never demotes) and runs the V2 knapsack over currently-hosted arenas using
// measured free VRAM `free_bytes`, reclaimed staging/prefetch bytes from the
// hosted arenas, and signed `final_free_bytes` margin (may be negative, e.g.
// -128 MiB on Windows).
inline MoePlacementResult PlanMoePromotion(
    uint64_t free_bytes, int64_t final_free_bytes, uint64_t granule_bytes,
    const std::vector<uint8_t>& current_on_device,
    const std::vector<MoeArenaCost>& arenas) {
  namespace detail = moe_placement_internal;
  const size_t n = arenas.size();
  if (n == 0) {
    MoePlacementResult out;
    out.free_after = free_bytes;
    out.exact = true;
    return out;
  }

  std::vector<MoeArenaCost> promo_arenas = arenas;
  detail::U128 cur_stage;
  detail::U128 cur_max_prefetch;
  for (size_t i = 0; i < n; ++i) {
    const bool already_on_device =
        i < current_on_device.size() && current_on_device[i] != 0;
    if (already_on_device) {
      promo_arenas[i].pinned_device = 1;
    } else {
      promo_arenas[i].pinned_device = 0;
      cur_stage = detail::U128::Add(
          cur_stage,
          detail::RoundUp128(arenas[i].host_stage_bytes, granule_bytes));
      const detail::U128 pf =
          detail::RoundUp128(arenas[i].host_prefetch_bytes, granule_bytes);
      if (cur_max_prefetch < pf) cur_max_prefetch = pf;
    }
  }
  const uint64_t released_host_dev =
      detail::U128::Add(cur_stage, cur_max_prefetch).SaturateU64();

  MoePlacementBudgetV2 promo_budget;
  promo_budget.free_bytes = free_bytes;
  promo_budget.post_alloc_bytes = 0;
  promo_budget.granule_bytes = granule_bytes;
  if (final_free_bytes >= 0) {
    promo_budget.headroom_bytes = static_cast<uint64_t>(final_free_bytes);
    promo_budget.slack_bytes = released_host_dev;
  } else {
    // Portable magnitude of negative int64_t without signed overflow on MIN.
    const uint64_t neg_margin =
        static_cast<uint64_t>(-(final_free_bytes + 1)) + 1u;
    promo_budget.headroom_bytes = 0;
    promo_budget.slack_bytes =
        MoePlacementSatAdd(released_host_dev, neg_margin);
  }

  MoePlacementResult res =
      PlanMoePlacementV2(promo_budget, MoePlacementForce::kNone, promo_arenas);
  // Compute physical free_after without inflating by any negative margin.
  const detail::U128 physical_avail =
      detail::U128::Add(detail::U128::FromU64(free_bytes),
                        detail::U128::Add(cur_stage, cur_max_prefetch));
  const detail::U128 physical_used = detail::U128::AddU64(
      detail::U128::FromU64(res.device_bytes), res.stage_bytes);
  res.free_after =
      physical_avail < physical_used
          ? 0
          : detail::U128::Sub(physical_avail, physical_used).SaturateU64();
  return res;
}

// Limits of a decode stage (the kernels' kLiteRtNvidiaMoeStageMaxSlots and
// kLiteRtNvidiaInt4BlockGemvMaxRows) and the defaults of the offload plan.
inline constexpr int32_t kMoeStageMaxSlots = 64;
inline constexpr int32_t kMoeStageMaxRows = 8;
inline constexpr int32_t kMoeDefaultStageRows = 5;
inline constexpr int64_t kMoeDefaultPromoteHeadroomMb = 512;
inline constexpr int64_t kMoeDefaultAllDeviceFreeMb = 96;
inline constexpr int32_t kMoePrefetchMinHosted = 1;
inline constexpr int64_t kMoeDefaultPostAllocExtraMb = 768;
inline constexpr uint64_t kMoeHostPinnedMarginBytes = uint64_t{1} << 30;
inline constexpr uint64_t kMoePostAllocEstimateBiasBytes = uint64_t{256} << 20;

// The slots of a stage that takes the experts of `rows` rows in one wave:
// min(experts, 64, max(top_k, clamp(rows, 1, 8) * top_k)); 0 if top_k < 1 or
// top_k > min(experts, 64).
inline constexpr int32_t MoeStageSingleWaveSlots(int32_t rows, int32_t top_k,
                                                 int32_t experts) {
  const int32_t cap = experts < kMoeStageMaxSlots ? experts : kMoeStageMaxSlots;
  if (top_k < 1 || top_k > cap) return 0;
  const int32_t clamped =
      rows < 1 ? 1 : (rows > kMoeStageMaxRows ? kMoeStageMaxRows : rows);
  const int32_t pairs = clamped * top_k;
  return pairs < cap ? pairs : cap;
}

// The waves of a staged launch of `rows` rows over a stage of `slots` slots;
// 0 for arguments no launch takes (rows outside 1..8, top_k < 1,
// slots < top_k, slots > min(experts, 64)). With pairs = rows * top_k:
//   slots >= min(pairs, experts): 1.
//   grouped: ceil(pairs / slots), a wave being `slots` consecutive entries of
//     the group table.
//   not grouped: ceil(rows / (slots / top_k)), a wave being slots / top_k
//     consecutive rows.
inline constexpr int32_t MoeStageWaves(int32_t rows, int32_t top_k,
                                       int32_t experts, int32_t slots,
                                       bool grouped) {
  const int32_t cap = experts < kMoeStageMaxSlots ? experts : kMoeStageMaxSlots;
  if (rows < 1 || rows > kMoeStageMaxRows || top_k < 1 || slots < top_k ||
      slots > cap) {
    return 0;
  }
  const int32_t pairs = rows * top_k;
  if (slots >= (pairs < experts ? pairs : experts)) return 1;
  if (grouped) return (pairs + slots - 1) / slots;
  const int32_t rows_per_wave = slots / top_k;
  return (rows + rows_per_wave - 1) / rows_per_wave;
}

// The device memory expected to be allocated after the arenas, from a hint.
// `device_bytes` false: the hint is the bytes of the static inputs as the
// model declares them, and the estimate is hint + hint / 8 + 256 MiB. True:
// the hint is their bytes as the engine holds them on the device, and
// `extra_bytes` is added for what the static inputs do not show. 0 for a hint
// of 0. Saturating.
inline constexpr uint64_t MoePostAllocEstimateBytes(uint64_t hint_bytes,
                                                    bool device_bytes,
                                                    uint64_t extra_bytes) {
  if (hint_bytes == 0) return 0;
  const uint64_t estimate =
      MoePlacementSatAdd(MoePlacementSatAdd(hint_bytes, hint_bytes / 8u),
                         kMoePostAllocEstimateBiasBytes);
  return device_bytes ? MoePlacementSatAdd(estimate, extra_bytes) : estimate;
}

// The pinned host bytes the arenas may take by default, from the physical
// memory: half of it less 1 GiB (a quarter where half is 1 GiB or less); 0
// (unlimited) for 0.
inline constexpr uint64_t MoeHostPinnedAutoBudgetBytes(
    uint64_t physical_ram_bytes) {
  const uint64_t half = physical_ram_bytes / 2u;
  return half > kMoeHostPinnedMarginBytes ? half - kMoeHostPinnedMarginBytes
                                          : physical_ram_bytes / 4u;
}

// A simulated limit on the page-locked host bytes of the arenas
// (LITERT_NVIDIA_MOE_FAIL_HOST_ALLOC_AFTER_MB), in bytes, from megabytes:
// -1 (no limit) for negative megabytes, saturating for more megabytes than
// bytes can count.
inline constexpr int64_t MoeHostAllocLimitBytes(int64_t megabytes) {
  if (megabytes < 0) return -1;
  constexpr int64_t kMaxMb = std::numeric_limits<int64_t>::max() >> 20;
  return megabytes > kMaxMb ? std::numeric_limits<int64_t>::max()
                            : megabytes * (int64_t{1} << 20);
}

// Whether a simulated limit of `limit_bytes` refuses page-locked memory for
// an arena of `arena_bytes` when the arenas hold `locked_bytes` of it
// already: once the two together exceed the limit. A negative limit refuses
// nothing; a limit of 0 refuses every arena that has bytes.
inline constexpr bool MoeHostAllocOverLimit(int64_t limit_bytes,
                                            uint64_t locked_bytes,
                                            uint64_t arena_bytes) {
  if (limit_bytes < 0) return false;
  const uint64_t limit = static_cast<uint64_t>(limit_bytes);
  return arena_bytes > limit || locked_bytes > limit - arena_bytes;
}

// How far the free memory of the device is below what a plan reserved for
// the allocations after the arenas; 0 when it is at or above the reserve.
inline constexpr uint64_t MoeReserveShortfallBytes(uint64_t free_bytes,
                                                   uint64_t reserve_bytes) {
  return reserve_bytes > free_bytes ? reserve_bytes - free_bytes : 0;
}

// One arena of an offload plan (PlanMoeOffload).
struct MoeOffloadArena {
  uint64_t device_bytes = 0;    // the arena on the device
  uint64_t host_bytes = 0;      // its pinned host bytes when hosted
  uint64_t pinned_bytes = 0;    // device bytes of the pieces it keeps on the
                                // device when hosted (0: none)
  uint64_t prefetch_bytes = 0;  // what it needs of the shared prefill buffer
                                // when hosted (0: not prefetchable)
  // [s]: the bytes of a stage of s slots, s in [0, max_slots]; empty: the
  // arena is not stageable.
  std::vector<uint64_t> stage_bytes;
  int32_t min_slots = 0;   // top_k, or the forced count
  int32_t pref_slots = 0;  // the single-wave count, or min_slots
  int32_t max_slots = 0;   // min(experts, 64), or the forced count
  uint8_t on_device = 0;   // where it is now (first run); 0 at load
  uint8_t movable = 1;     // the plan may place it
};

struct MoeOffloadBudget {
  uint64_t free_bytes = 0;     // cudaMemGetInfo free bytes now
  uint64_t reserve_bytes = 0;  // stays free after the plan
  // How far the host budget may lower the reserve (<= reserve_bytes).
  uint64_t floor_reserve_bytes = 0;
  // First run: if every movable arena fits the device with at least this many
  // bytes free and no arena of the batch stays hosted, promote all and drop
  // every buffer (0: off; the load plan leaves it 0).
  uint64_t all_device_floor_bytes = 0;
  // First run: the granule-rounded device bytes the movable arenas hold now
  // and the plan decides again (stages, pinned pieces, the shared prefetch
  // buffer if only they use it).
  uint64_t released_bytes = 0;
  uint64_t granule_bytes = 0;      // device allocation granule; 0: exact
  uint64_t host_budget_bytes = 0;  // pinned host bytes all hosted arenas may
                                   // take; 0: unlimited
  uint64_t host_used_bytes = 0;    // pinned host bytes outside this plan
  // Bytes of the shared prefetch buffer that other arenas keep in use: free
  // to share, never released.
  uint64_t prefetch_floor_bytes = 0;
  // The hosted prefetchable arenas it takes for the plan to give them the
  // shared buffer (1: any).
  int32_t prefetch_min_hosted = 1;
  bool spread = false;  // space the hosted arenas evenly in load order
};

struct MoeOffloadPlan {
  std::vector<uint8_t> on_device;    // per arena, after the plan
  std::vector<int32_t> stage_slots;  // per arena; 0: no stage
  uint64_t prefetch_bytes = 0;  // the shared buffer the hosted movable arenas
                                // need (0: none)
  uint64_t device_bytes = 0;    // granule-rounded bytes of the movable arenas
                                // the plan puts on the device
  uint64_t buffer_bytes = 0;    // granule-rounded stages and pinned pieces of
                                // the hosted movable arenas, and the prefetch
  uint64_t host_bytes = 0;      // hosted movable arenas' and host_used_bytes
  uint64_t free_after = 0;      // free + released - device_bytes - buffer_bytes
  uint64_t reserve_used = 0;    // the reserve, or the lower one the host budget
                                // forced
  // 3: preferred slots; 2: minimum slots; 1: minimum slots without the
  // prefetch buffer; 0: unstaged.
  int32_t tier = 0;
  bool pinned_ok = true;  // the pinned pieces fit (false only in tier 0)
  bool host_budget_met = true;
  bool exact = true;  // PlanMoePlacementV2's
};

namespace moe_placement_internal {

inline bool SameOffloadClass(const MoeOffloadArena& a,
                             const MoeOffloadArena& b) {
  return a.device_bytes == b.device_bytes && a.host_bytes == b.host_bytes &&
         a.pinned_bytes == b.pinned_bytes &&
         a.prefetch_bytes == b.prefetch_bytes &&
         a.stage_bytes == b.stage_bytes && a.min_slots == b.min_slots &&
         a.pref_slots == b.pref_slots && a.max_slots == b.max_slots;
}

// Spaces the device members of every class of movable arenas evenly in load
// order, keeping their count and the first member on the device.
inline void SpreadOffload(const std::vector<MoeOffloadArena>& arenas,
                          std::vector<uint8_t>* on_device) {
  const size_t n = arenas.size();
  std::vector<uint8_t> seen(n, 0);
  for (size_t first = 0; first < n; ++first) {
    if (seen[first] != 0) continue;
    if (arenas[first].movable == 0 || arenas[first].on_device != 0) continue;
    std::vector<size_t> members;
    size_t device_count = 0;
    for (size_t i = first; i < n; ++i) {
      if (seen[i] != 0 || arenas[i].movable == 0 || arenas[i].on_device != 0 ||
          !SameOffloadClass(arenas[first], arenas[i])) {
        continue;
      }
      seen[i] = 1;
      members.push_back(i);
      if ((*on_device)[i] != 0) ++device_count;
    }
    if (device_count == 0 || device_count == members.size()) continue;
    for (const size_t i : members) (*on_device)[i] = 0;
    for (size_t j = 0; j < device_count; ++j) {
      (*on_device)[members[j * members.size() / device_count]] = 1;
    }
  }
}

}  // namespace moe_placement_internal

// Plans a batch of arenas between the device and pinned host memory together
// with the device buffers of the hosted ones: the slots of each one's decode
// stage, the pieces it keeps on the device, and the shared prefill prefetch
// buffer. Used at load (every arena movable) and at the first run (the hosted
// promotable arenas movable, `released_bytes` being what they hold now).
//
// A tier fixes the buffers of a hosted arena, and PlanMoePlacementV2 places
// the arenas for it within free + released - reserve:
//   3: stages of pref_slots, and the prefetch buffer;
//   2: stages of min_slots, and the prefetch buffer;
//   1: stages of min_slots;
//   0: no stage (always a plan; pinned_ok tells whether the pinned pieces
//      fit).
// In tiers 2 and 3, the shared prefetch buffer is allocated (and charged
// against device capacity) only when at least `prefetch_min_hosted` movable
// prefetchable arenas are hosted. The plan is the one of the highest tier
// that fits and keeps the hosted arenas within the host budget. When none does
// at `reserve_bytes`, the reserve is lowered, a granule at a time and no
// further than `floor_reserve_bytes`, to the highest one at which tier 2, else
// tier 0, does; failing that the plan is the first valid of tiers 2, 1 and 0
// at the floor with host_budget_met false. What the capacity has left is given
// to the stages as slots, evenly.
//
// `force` skips the search: kHost hosts every movable arena with stages of
// pref_slots and the prefetch buffer, kDevice places them all on the device.
// Without `force`, if `all_device_floor_bytes` is nonzero (<= reserve_bytes),
// every movable arena fits the device with at least that many bytes free, and
// no arena stays hosted, all arenas are placed on the device with no buffers
// and `reserve_used = all_device_floor_bytes`.
inline MoeOffloadPlan PlanMoeOffload(
    const MoeOffloadBudget& budget, MoePlacementForce force,
    const std::vector<MoeOffloadArena>& arenas) {
  namespace detail = moe_placement_internal;
  const size_t n = arenas.size();
  const uint64_t available =
      MoePlacementSatAdd(budget.free_bytes, budget.released_bytes);
  const auto round_up = [&budget](uint64_t bytes) {
    return MoePlacementRoundUp(bytes, budget.granule_bytes);
  };
  const auto movable = [&arenas](size_t i) {
    return arenas[i].movable != 0 && arenas[i].on_device == 0;
  };
  const auto stage = [&arenas, &round_up](size_t i, int32_t slots) {
    const std::vector<uint64_t>& bytes = arenas[i].stage_bytes;
    return slots > 0 && static_cast<size_t>(slots) < bytes.size()
               ? round_up(bytes[static_cast<size_t>(slots)])
               : uint64_t{0};
  };
  const auto tier_slots = [&arenas](size_t i, int32_t tier) {
    if (arenas[i].stage_bytes.empty()) return int32_t{0};
    return tier == 3 ? arenas[i].pref_slots
                     : (tier >= 1 ? arenas[i].min_slots : int32_t{0});
  };
  const auto prefetch_cost = [&arenas, &budget](size_t i) {
    return arenas[i].prefetch_bytes > budget.prefetch_floor_bytes
               ? arenas[i].prefetch_bytes
               : uint64_t{0};
  };
  const auto capacity = [available](uint64_t reserve) {
    return available > reserve ? available - reserve : uint64_t{0};
  };

  const int32_t prefetch_min_hosted =
      std::max<int32_t>(budget.prefetch_min_hosted, 1);
  std::vector<uint8_t> is_prefetchable(n, 0);
  for (size_t i = 0; i < n; ++i) {
    is_prefetchable[i] = arenas[i].prefetch_bytes > 0 ? uint8_t{1} : uint8_t{0};
  }
  // Tiers 0 and 1 have no prefetch buffer. Leaving every arena unprefetchable
  // there keeps arenas that differ only in prefetch_bytes in one placement
  // class.
  const std::vector<uint8_t> no_prefetchable;

  struct Candidate {
    MoePlacementResult placement;
    bool valid = false;
    bool with_prefetch = false;
    bool feasible = false;
  };
  const auto place = [&](int32_t tier, bool with_prefetch, uint64_t reserve) {
    std::vector<MoeArenaCost> costs(n);
    for (size_t i = 0; i < n; ++i) {
      costs[i].device_bytes = arenas[i].device_bytes;
      costs[i].host_cost = arenas[i].host_bytes;
      costs[i].host_stage_bytes = MoePlacementSatAdd(
          round_up(arenas[i].pinned_bytes), stage(i, tier_slots(i, tier)));
      costs[i].host_prefetch_bytes = with_prefetch ? prefetch_cost(i) : 0;
      costs[i].pinned_device = movable(i) ? uint8_t{0} : uint8_t{1};
    }
    MoePlacementBudgetV2 v2;
    v2.free_bytes = budget.free_bytes;
    v2.headroom_bytes = reserve;
    v2.post_alloc_bytes = 0;
    v2.slack_bytes = budget.released_bytes;
    v2.granule_bytes = budget.granule_bytes;
    Candidate candidate;
    candidate.placement = detail::PlanMoePlacementV2Impl(
        v2, MoePlacementForce::kNone, costs,
        with_prefetch ? prefetch_min_hosted : 1,
        with_prefetch ? is_prefetchable : no_prefetchable);
    candidate.with_prefetch = with_prefetch;
    candidate.feasible = MoePlacementSatAdd(candidate.placement.device_bytes,
                                            candidate.placement.stage_bytes) <=
                         capacity(reserve);
    return candidate;
  };
  const auto hosted_prefetchable = [&](const MoePlacementResult& placement) {
    int32_t count = 0;
    for (size_t i = 0; i < n; ++i) {
      if (movable(i) && placement.on_device[i] == 0 &&
          arenas[i].prefetch_bytes > 0) {
        ++count;
      }
    }
    return count;
  };
  const auto plan_tier = [&](int32_t tier, uint64_t reserve) {
    Candidate candidate;
    if (tier == 0) {
      candidate = place(0, /*with_prefetch=*/false, reserve);
      candidate.valid = true;
      return candidate;
    }
    if (tier == 1) {
      candidate = place(1, /*with_prefetch=*/false, reserve);
      candidate.valid = candidate.feasible;
      return candidate;
    }
    candidate = place(tier, /*with_prefetch=*/true, reserve);
    candidate.with_prefetch =
        hosted_prefetchable(candidate.placement) >= prefetch_min_hosted;
    candidate.valid = candidate.feasible;
    return candidate;
  };
  const auto host_ok = [&budget](const Candidate& candidate) {
    return budget.host_budget_bytes == 0 ||
           MoePlacementSatAdd(candidate.placement.host_cost,
                              budget.host_used_bytes) <=
               budget.host_budget_bytes;
  };

  MoeOffloadPlan plan;
  plan.on_device.assign(n, 0);
  plan.stage_slots.assign(n, 0);
  // Fills the plan from the arenas' places, their slots before the surplus
  // and whether the hosted ones get the prefetch buffer.
  const auto finish = [&](std::vector<uint8_t> on_device, int32_t tier,
                          bool with_prefetch, uint64_t reserve,
                          bool give_surplus) {
    for (size_t i = 0; i < n; ++i) {
      if (!movable(i)) on_device[i] = arenas[i].on_device;
    }
    if (budget.spread && force == MoePlacementForce::kNone) {
      detail::SpreadOffload(arenas, &on_device);
    }
    uint64_t device_bytes = 0;
    uint64_t buffer_bytes = 0;
    uint64_t host_bytes = budget.host_used_bytes;
    uint64_t prefetch_need = 0;
    uint64_t prefetch_buffer = 0;
    uint64_t staged = 0;
    for (size_t i = 0; i < n; ++i) {
      plan.stage_slots[i] = 0;
      if (!movable(i)) continue;
      if (on_device[i] != 0) {
        device_bytes =
            MoePlacementSatAdd(device_bytes, round_up(arenas[i].device_bytes));
        continue;
      }
      const int32_t slots = tier_slots(i, tier);
      plan.stage_slots[i] = stage(i, slots) != 0 ? slots : 0;
      if (plan.stage_slots[i] != 0) ++staged;
      buffer_bytes = MoePlacementSatAdd(
          buffer_bytes, MoePlacementSatAdd(round_up(arenas[i].pinned_bytes),
                                           stage(i, plan.stage_slots[i])));
      host_bytes = MoePlacementSatAdd(host_bytes, arenas[i].host_bytes);
      if (with_prefetch && arenas[i].prefetch_bytes > 0) {
        prefetch_need = std::max(prefetch_need, arenas[i].prefetch_bytes);
        prefetch_buffer = std::max(prefetch_buffer, round_up(prefetch_cost(i)));
      }
    }
    buffer_bytes = MoePlacementSatAdd(buffer_bytes, prefetch_buffer);
    const uint64_t used = MoePlacementSatAdd(device_bytes, buffer_bytes);
    // What the capacity has left, evenly: none of it still gives a stage
    // the slots that take no more of the device at the granule. A count
    // whose stage is smaller than the planned one's is not a larger stage.
    if (give_surplus && staged > 0 && capacity(reserve) >= used) {
      uint64_t each = (capacity(reserve) - used) / staged;
      if (budget.granule_bytes > 1) each -= each % budget.granule_bytes;
      for (size_t i = 0; i < n; ++i) {
        const int32_t base = plan.stage_slots[i];
        if (base == 0) continue;
        const uint64_t base_bytes = stage(i, base);
        const uint64_t limit = MoePlacementSatAdd(base_bytes, each);
        for (int32_t slots = arenas[i].max_slots; slots > base; --slots) {
          const uint64_t bytes = stage(i, slots);
          if (bytes >= base_bytes && bytes <= limit) {
            plan.stage_slots[i] = slots;
            buffer_bytes = MoePlacementSatAdd(buffer_bytes, bytes - base_bytes);
            break;
          }
        }
      }
    }
    plan.on_device = std::move(on_device);
    plan.prefetch_bytes = prefetch_need;
    plan.device_bytes = device_bytes;
    plan.buffer_bytes = buffer_bytes;
    plan.host_bytes = host_bytes;
    const uint64_t total = MoePlacementSatAdd(device_bytes, buffer_bytes);
    plan.free_after = available > total ? available - total : 0;
    plan.reserve_used = reserve;
    plan.tier = tier;
  };

  if (force != MoePlacementForce::kNone) {
    finish(
        std::vector<uint8_t>(
            n, force == MoePlacementForce::kDevice ? uint8_t{1} : uint8_t{0}),
        /*tier=*/3, /*with_prefetch=*/true, budget.reserve_bytes,
        /*give_surplus=*/false);
    return plan;
  }

  if (budget.all_device_floor_bytes > 0 &&
      budget.all_device_floor_bytes <= budget.reserve_bytes) {
    bool any_movable = false;
    bool stays_hosted = false;
    detail::U128 all_device_128{0, 0};
    for (size_t i = 0; i < n; ++i) {
      if (movable(i)) {
        any_movable = true;
        all_device_128 = detail::U128::Add(
            all_device_128,
            detail::RoundUp128(arenas[i].device_bytes, budget.granule_bytes));
      } else if (arenas[i].on_device == 0) {
        stays_hosted = true;
        break;
      }
    }
    const detail::U128 avail_128 = detail::U128::AddU64(
        detail::U128::FromU64(budget.free_bytes), budget.released_bytes);
    const detail::U128 need_128 =
        detail::U128::AddU64(all_device_128, budget.all_device_floor_bytes);
    if (any_movable && !stays_hosted && need_128 <= avail_128) {
      finish(std::vector<uint8_t>(n, uint8_t{1}), /*tier=*/3,
             /*with_prefetch=*/false, budget.all_device_floor_bytes,
             /*give_surplus=*/false);
      plan.exact = true;
      plan.pinned_ok = true;
      plan.host_budget_met = budget.host_budget_bytes == 0 ||
                             plan.host_bytes <= budget.host_budget_bytes;
      return plan;
    }
  }

  const auto finish_candidate = [&](const Candidate& candidate, int32_t tier,
                                    uint64_t reserve) {
    finish(candidate.placement.on_device, tier, candidate.with_prefetch,
           reserve, /*give_surplus=*/true);
    plan.exact = candidate.placement.exact;
    plan.pinned_ok = tier != 0 || candidate.feasible;
  };

  for (const int32_t tier : {3, 2, 1}) {
    const Candidate candidate = plan_tier(tier, budget.reserve_bytes);
    if (candidate.valid && host_ok(candidate)) {
      finish_candidate(candidate, tier, budget.reserve_bytes);
      return plan;
    }
  }
  {
    const Candidate candidate = plan_tier(0, budget.reserve_bytes);
    if (host_ok(candidate)) {
      finish_candidate(candidate, 0, budget.reserve_bytes);
      return plan;
    }
  }
  // The hosted arenas do not fit the host budget: lower the reserve. Both a
  // tier's feasibility and the host bytes are monotone in the reserve.
  if (budget.floor_reserve_bytes <= budget.reserve_bytes) {
    const uint64_t step = std::max<uint64_t>(budget.granule_bytes, 1);
    const uint64_t max_steps =
        (budget.reserve_bytes - budget.floor_reserve_bytes) / step;
    for (const int32_t tier : {2, 0}) {
      const auto fits = [&](uint64_t steps) {
        const Candidate candidate =
            plan_tier(tier, budget.floor_reserve_bytes + steps * step);
        return candidate.valid && host_ok(candidate);
      };
      if (!fits(0)) continue;
      uint64_t low = 0;
      uint64_t high = max_steps;
      while (low < high) {
        // The upper middle, without overflow where high is the largest value.
        const uint64_t middle = low + 1 + (high - low - 1) / 2;
        if (fits(middle)) {
          low = middle;
        } else {
          high = middle - 1;
        }
      }
      const uint64_t reserve = budget.floor_reserve_bytes + low * step;
      finish_candidate(plan_tier(tier, reserve), tier, reserve);
      return plan;
    }
  }
  const uint64_t floor_reserve =
      std::min(budget.floor_reserve_bytes, budget.reserve_bytes);
  for (const int32_t tier : {2, 1, 0}) {
    const Candidate candidate = plan_tier(tier, floor_reserve);
    if (candidate.valid) {
      finish_candidate(candidate, tier, floor_reserve);
      plan.host_budget_met = false;
      return plan;
    }
  }
  return plan;
}

// Pure host state machine driving asynchronous side-stream prefill prefetching
// (Spec Section 3.4). Learns the MoE enqueue order from one complete pass
// before issuing prefetches, issues at most one pending prefetch for a later
// hosted arena in the current pass, and joins/disables/relearns on any order
// or placement deviation.
enum class MoePrefetchAction { kNone, kJoinPrefetched, kCopyInline };

struct MoePrefillStep {
  MoePrefetchAction arena_action = MoePrefetchAction::kNone;
  bool join_stale = false;     // join a copy issued for another arena first
  int32_t prefetch_next = -1;  // arena to start copying after this launch
};

class MoePrefillPassTracker {
 public:
  MoePrefillStep OnEnqueue(int32_t arena_id, bool on_host) {
    MoePrefillStep step;
    if (!has_anchor_) {
      has_anchor_ = true;
      anchor_arena_id_ = arena_id;
      waiting_for_anchor_ = false;
      learning_order_.push_back(Entry{arena_id, on_host});
      step.arena_action =
          on_host ? MoePrefetchAction::kCopyInline : MoePrefetchAction::kNone;
      return step;
    }

    if (waiting_for_anchor_) {
      if (arena_id == anchor_arena_id_) {
        waiting_for_anchor_ = false;
        learning_order_.clear();
        learning_order_.push_back(Entry{arena_id, on_host});
      }
      step.arena_action =
          on_host ? MoePrefetchAction::kCopyInline : MoePrefetchAction::kNone;
      return step;
    }

    if (learned_order_.empty()) {
      if (!learning_order_.empty() && learning_order_[0].arena_id == arena_id) {
        if (learning_order_[0].on_host == on_host) {
          learned_order_ = std::move(learning_order_);
          learning_order_.clear();
          cursor_ = 0;
        } else {
          // Placement flipped on the anchor arena: restart learning from it.
          learning_order_.clear();
          learning_order_.push_back(Entry{arena_id, on_host});
          step.arena_action = on_host ? MoePrefetchAction::kCopyInline
                                      : MoePrefetchAction::kNone;
          return step;
        }
      } else {
        bool duplicate = false;
        for (const Entry& e : learning_order_) {
          if (e.arena_id == arena_id) {
            duplicate = true;
            break;
          }
        }
        if (duplicate) {
          // Mid-pass duplicate while learning: abandon this irregular pass and
          // wait for the pass-start anchor so we never learn a rotated cycle.
          learning_order_.clear();
          waiting_for_anchor_ = true;
        } else {
          learning_order_.push_back(Entry{arena_id, on_host});
        }
        step.arena_action =
            on_host ? MoePrefetchAction::kCopyInline : MoePrefetchAction::kNone;
        return step;
      }
    }

    const Entry& expected = learned_order_[cursor_];
    if (expected.arena_id != arena_id || expected.on_host != on_host) {
      if (has_pending_) {
        step.join_stale = true;
        has_pending_ = false;
        pending_arena_ = -1;
      }
      // Keep the pass start anchored on `anchor_arena_id_`. Only start a new
      // cycle immediately on the anchor, on a mid-pass placement flip of the
      // expected arena, or when extending a previously truncated cycle past
      // its end with an unseen arena; otherwise wait for `anchor_arena_id_`.
      learning_order_.clear();
      if (arena_id == anchor_arena_id_) {
        learning_order_.push_back(Entry{arena_id, on_host});
        waiting_for_anchor_ = false;
      } else if (expected.arena_id == arena_id && expected.on_host != on_host) {
        learning_order_.insert(learning_order_.end(), learned_order_.begin(),
                               learned_order_.begin() + cursor_);
        learning_order_.push_back(Entry{arena_id, on_host});
        waiting_for_anchor_ = false;
      } else if (cursor_ == 0) {
        bool in_learned = false;
        for (const Entry& e : learned_order_) {
          if (e.arena_id == arena_id) {
            in_learned = true;
            break;
          }
        }
        if (!in_learned) {
          learning_order_.insert(learning_order_.end(), learned_order_.begin(),
                                 learned_order_.end());
          learning_order_.push_back(Entry{arena_id, on_host});
          waiting_for_anchor_ = false;
        } else {
          waiting_for_anchor_ = true;
        }
      } else {
        waiting_for_anchor_ = true;
      }
      learned_order_.clear();
      cursor_ = 0;
      step.arena_action =
          on_host ? MoePrefetchAction::kCopyInline : MoePrefetchAction::kNone;
      return step;
    }

    if (on_host) {
      if (has_pending_ && pending_arena_ == arena_id) {
        step.arena_action = MoePrefetchAction::kJoinPrefetched;
        has_pending_ = false;
        pending_arena_ = -1;
      } else {
        step.arena_action = MoePrefetchAction::kCopyInline;
      }
    } else {
      step.arena_action = MoePrefetchAction::kNone;
    }

    if (!has_pending_) {
      for (size_t i = cursor_ + 1; i < learned_order_.size(); ++i) {
        if (learned_order_[i].on_host && learned_order_[i].arena_id >= 0) {
          step.prefetch_next = learned_order_[i].arena_id;
          has_pending_ = true;
          pending_arena_ = learned_order_[i].arena_id;
          break;
        }
      }
    }

    cursor_ = (cursor_ + 1) % learned_order_.size();
    return step;
  }

  bool HasPending() const { return has_pending_; }

  void Reset() {
    has_anchor_ = false;
    anchor_arena_id_ = -1;
    waiting_for_anchor_ = false;
    learning_order_.clear();
    learned_order_.clear();
    cursor_ = 0;
    has_pending_ = false;
    pending_arena_ = -1;
  }

 private:
  struct Entry {
    int32_t arena_id = -1;
    bool on_host = false;
  };

  bool has_anchor_ = false;
  int32_t anchor_arena_id_ = -1;
  bool waiting_for_anchor_ = false;
  std::vector<Entry> learning_order_;
  std::vector<Entry> learned_order_;
  size_t cursor_ = 0;
  bool has_pending_ = false;
  int32_t pending_arena_ = -1;
};

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_PLACEMENT_H_
