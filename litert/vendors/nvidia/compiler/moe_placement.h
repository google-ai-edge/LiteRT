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
};

struct ArenaClass {
  U128 dev;
  uint64_t host_cost = 0;
  U128 stage;
  U128 prefetch;
  std::vector<size_t> indices;  // ascending load order
};

struct EvalSummary {
  U128 dev_bytes;
  U128 stage_bytes;  // sum ceil(stage) + ceil(max prefetch)
  U128 host_cost;
  size_t hosted_count = 0;
};

inline EvalSummary EvaluatePlacement(const std::vector<RoundedArena>& rounded,
                                     const std::vector<uint8_t>& on_device) {
  EvalSummary s;
  U128 max_prefetch;
  for (size_t i = 0; i < rounded.size(); ++i) {
    if (on_device[i] != 0) {
      if (!rounded[i].pinned) {
        s.dev_bytes = U128::Add(s.dev_bytes, rounded[i].dev);
      }
    } else {
      ++s.hosted_count;
      s.host_cost = U128::AddU64(s.host_cost, rounded[i].host_cost);
      s.stage_bytes = U128::Add(s.stage_bytes, rounded[i].stage);
      if (max_prefetch < rounded[i].prefetch) {
        max_prefetch = rounded[i].prefetch;
      }
    }
  }
  s.stage_bytes = U128::Add(s.stage_bytes, max_prefetch);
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
    bool exact) {
  const EvalSummary s = EvaluatePlacement(rounded, on_device);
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
  namespace detail = moe_placement_internal;
  const size_t n = arenas.size();
  if (n == 0) {
    MoePlacementResult out;
    out.free_after = MoePlacementSatAdd(budget.free_bytes, budget.slack_bytes);
    out.exact = true;
    return out;
  }

  std::vector<detail::RoundedArena> rounded(n);
  for (size_t i = 0; i < n; ++i) {
    rounded[i].dev =
        detail::RoundUp128(arenas[i].device_bytes, budget.granule_bytes);
    rounded[i].host_cost = arenas[i].host_cost;
    rounded[i].stage =
        detail::RoundUp128(arenas[i].host_stage_bytes, budget.granule_bytes);
    rounded[i].prefetch =
        detail::RoundUp128(arenas[i].host_prefetch_bytes, budget.granule_bytes);
    rounded[i].pinned = arenas[i].pinned_device != 0;
  }

  if (force == MoePlacementForce::kHost) {
    // Forced host places every arena on host (ignoring pinned_device).
    for (size_t i = 0; i < n; ++i) rounded[i].pinned = false;
    return detail::FinalizeResult(budget, rounded, std::vector<uint8_t>(n, 0),
                                  /*exact=*/true);
  }
  if (force == MoePlacementForce::kDevice) {
    return detail::FinalizeResult(budget, rounded, std::vector<uint8_t>(n, 1),
                                  /*exact=*/true);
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
    return detail::FinalizeResult(budget, rounded, std::move(pinned_only),
                                  /*exact=*/true);
  }

  const uint64_t reserve =
      std::max(budget.headroom_bytes, budget.post_alloc_bytes);
  const detail::U128 avail = detail::U128::AddU64(
      detail::U128::FromU64(budget.free_bytes), budget.slack_bytes);
  const detail::U128 reserve128 = detail::U128::FromU64(reserve);
  if (avail < reserve128) {
    // Capacity below zero: host every unpinned arena.
    return detail::FinalizeResult(budget, rounded, std::move(pinned_only),
                                  /*exact=*/true);
  }
  const detail::U128 capacity = detail::U128::Sub(avail, reserve128);

  // Partition unpinned arenas into identical rounded classes.
  std::vector<detail::ArenaClass> classes;
  for (const size_t idx : unpinned_indices) {
    const detail::RoundedArena& ra = rounded[idx];
    bool matched = false;
    for (detail::ArenaClass& cls : classes) {
      if (cls.dev == ra.dev && cls.host_cost == ra.host_cost &&
          cls.stage == ra.stage && cls.prefetch == ra.prefetch) {
        cls.indices.push_back(idx);
        matched = true;
        break;
      }
    }
    if (!matched) {
      detail::ArenaClass cls;
      cls.dev = ra.dev;
      cls.host_cost = ra.host_cost;
      cls.stage = ra.stage;
      cls.prefetch = ra.prefetch;
      cls.indices.push_back(idx);
      classes.push_back(std::move(cls));
    }
  }

  bool use_exact = classes.size() <= detail::kMaxExactClasses;
  if (use_exact) {
    uint64_t combos = 1;
    for (const detail::ArenaClass& cls : classes) {
      const uint64_t choices = static_cast<uint64_t>(cls.indices.size()) + 1u;
      if (combos > detail::kMaxExactCombinations / choices) {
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
    detail::U128 best_host_cost;
    size_t best_hosted = n + 1;
    std::vector<uint8_t> best_vec;
    std::vector<uint8_t> tmp_vec(n, 0);

    // Recursive DFS over at most 6 classes.
    struct Searcher {
      const std::vector<detail::ArenaClass>& classes;
      detail::U128 capacity;
      std::vector<size_t>& cur_counts;
      std::vector<size_t>& best_counts;
      bool& found;
      detail::U128& best_host_cost;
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

      void Dfs(size_t c, detail::U128 cur_dev, detail::U128 cur_stage,
               detail::U128 cur_max_prefetch, detail::U128 cur_host_cost,
               size_t cur_hosted) const {
        if (c == classes.size()) {
          const detail::U128 total_mem = detail::U128::Add(
              detail::U128::Add(cur_dev, cur_stage), cur_max_prefetch);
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
            if (detail::DeviceOrderBetter(tmp_vec, best_vec)) {
              best_counts = cur_counts;
              best_vec = tmp_vec;
            }
          }
          return;
        }
        const detail::ArenaClass& cls = classes[c];
        const size_t count = cls.indices.size();
        // Enumerate from most on device down to 0 so best bounds tighten fast.
        for (size_t on_dev = count + 1; on_dev-- > 0;) {
          const size_t hosted = count - on_dev;
          const detail::U128 add_dev = detail::U128::MulU64(on_dev, cls.dev.lo);
          const detail::U128 next_dev =
              cls.dev.hi == 0
                  ? detail::U128::Add(cur_dev, add_dev)
                  : detail::U128::Add(
                        cur_dev,
                        detail::U128{
                            cls.dev.hi * static_cast<uint64_t>(on_dev) +
                                add_dev.hi,
                            add_dev.lo});
          const detail::U128 add_stage =
              detail::U128::MulU64(hosted, cls.stage.lo);
          const detail::U128 next_stage =
              cls.stage.hi == 0
                  ? detail::U128::Add(cur_stage, add_stage)
                  : detail::U128::Add(
                        cur_stage,
                        detail::U128{
                            cls.stage.hi * static_cast<uint64_t>(hosted) +
                                add_stage.hi,
                            add_stage.lo});
          const detail::U128 next_prefetch =
              (hosted > 0 && cur_max_prefetch < cls.prefetch)
                  ? cls.prefetch
                  : cur_max_prefetch;
          const detail::U128 lower_mem = detail::U128::Add(
              detail::U128::Add(next_dev, next_stage), next_prefetch);
          if (capacity < lower_mem) continue;
          const detail::U128 next_host_cost = detail::U128::Add(
              cur_host_cost, detail::U128::MulU64(hosted, cls.host_cost));
          const size_t next_hosted = cur_hosted + hosted;
          if (found && (best_host_cost < next_host_cost ||
                        (best_host_cost == next_host_cost &&
                         best_hosted < next_hosted))) {
            continue;
          }
          cur_counts[c] = on_dev;
          Dfs(c + 1, next_dev, next_stage, next_prefetch, next_host_cost,
              next_hosted);
        }
      }
    };

    const Searcher searcher{classes,         capacity, cur_dev_counts,
                            best_dev_counts, found,    best_host_cost,
                            best_hosted,     best_vec, tmp_vec,
                            pinned_only};
    searcher.Dfs(0, detail::U128{0, 0}, detail::U128{0, 0}, detail::U128{0, 0},
                 detail::U128{0, 0}, 0);

    if (!found) {
      return detail::FinalizeResult(budget, rounded, std::move(pinned_only),
                                    /*exact=*/true);
    }
    std::vector<uint8_t> final_vec;
    searcher.Materialize(best_dev_counts, &final_vec);
    return detail::FinalizeResult(budget, rounded, std::move(final_vec),
                                  /*exact=*/true);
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
              const detail::U128 lhs = detail::U128::MulU64(a_cost, b_dev);
              const detail::U128 rhs = detail::U128::MulU64(b_cost, a_dev);
              if (!(lhs == rhs)) return rhs < lhs;
              if (a_cost != b_cost) return a_cost > b_cost;
              if (a_dev != b_dev) return a_dev < b_dev;
              return a < b;
            });

  bool best_found = false;
  detail::EvalSummary best_summary;
  std::vector<uint8_t> best_vec = pinned_only;

  auto consider = [&](const std::vector<uint8_t>& cand) {
    const detail::EvalSummary s = detail::EvaluatePlacement(rounded, cand);
    const detail::U128 total_mem =
        detail::U128::Add(s.dev_bytes, s.stage_bytes);
    if (capacity < total_mem) return false;
    if (!best_found || s.host_cost < best_summary.host_cost ||
        (s.host_cost == best_summary.host_cost &&
         s.hosted_count < best_summary.hosted_count) ||
        (s.host_cost == best_summary.host_cost &&
         s.hosted_count == best_summary.hosted_count &&
         detail::DeviceOrderBetter(cand, best_vec))) {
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
      return detail::FinalizeResult(budget, rounded, std::move(best_vec),
                                    /*exact=*/false);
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
      const detail::EvalSummary s = detail::EvaluatePlacement(rounded, greedy);
      const detail::U128 total_mem =
          detail::U128::Add(s.dev_bytes, s.stage_bytes);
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
            const detail::EvalSummary rs =
                detail::EvaluatePlacement(rounded, refined);
            if (capacity < detail::U128::Add(rs.dev_bytes, rs.stage_bytes)) {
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
                  const detail::U128 da =
                      detail::U128::Sub(rounded[a].dev, rounded[a].stage);
                  const detail::U128 db =
                      detail::U128::Sub(rounded[b].dev, rounded[b].stage);
                  if (!(da == db)) return db < da;
                } else {
                  const detail::U128 da =
                      detail::U128::Sub(rounded[a].stage, rounded[a].dev);
                  const detail::U128 db =
                      detail::U128::Sub(rounded[b].stage, rounded[b].dev);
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

  return detail::FinalizeResult(budget, rounded, std::move(best_vec),
                                /*exact=*/false);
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
