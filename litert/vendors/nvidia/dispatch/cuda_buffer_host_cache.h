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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_CUDA_BUFFER_HOST_CACHE_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_CUDA_BUFFER_HOST_CACHE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace litert::nvidia {

// Overflow-safe overlap test for half-open byte intervals
// [a_ptr, a_ptr + a_bytes) and [b_ptr, b_ptr + b_bytes).
inline bool ByteRangesOverlap(const void* a_ptr, size_t a_bytes,
                              const void* b_ptr, size_t b_bytes) {
  if (a_ptr == nullptr || b_ptr == nullptr || a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  const uintptr_t a = reinterpret_cast<uintptr_t>(a_ptr);
  const uintptr_t b = reinterpret_cast<uintptr_t>(b_ptr);
  return a < b ? (b - a) < a_bytes : (a - b) < b_bytes;
}

template <typename Info>
struct PrefetchTarget {
  Info* info = nullptr;
  void* host_cache = nullptr;
  size_t bytes = 0;
};

// Pure host-cache state index over registered CUDA tensor buffers. Tracks
// overlapping byte ranges for invalidation/uploads and exact-size single-target
// selection for output prefetching so aliased subviews (e.g., an offset-0 view
// and an offset-N view inside a larger parent buffer) never cross-contaminate
// host_cache or host_current flags.
template <typename Info, typename CopyBytesFn>
class CudaBufferHostCacheIndex {
 public:
  explicit CudaBufferHostCacheIndex(CopyBytesFn copy_bytes)
      : copy_bytes_(copy_bytes) {}

  void Add(Info* info) {
    buffers_.emplace(info->memory_handle, info);
    active_infos_.insert(info);
    const size_t bytes = copy_bytes_(*info);
    if (info->memory_handle != nullptr && bytes > 0) {
      const uintptr_t start = reinterpret_cast<uintptr_t>(info->memory_handle);
      auto pos = std::lower_bound(
          ranges_.begin(), ranges_.end(), start,
          [](const RangeEntry& e, uintptr_t val) { return e.start < val; });
      ranges_.insert(pos, RangeEntry{start, bytes, 0, false, info});
      RebuildRangeMetadata();
    }
  }

  void Remove(Info* info) {
    auto range = buffers_.equal_range(info->memory_handle);
    bool removed = false;
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second == info) {
        buffers_.erase(it);
        removed = true;
        break;
      }
    }
    if (!removed) return;
    active_infos_.erase(info);
    auto range_it = std::find_if(
        ranges_.begin(), ranges_.end(),
        [info](const RangeEntry& e) { return e.info == info; });
    if (range_it != ranges_.end()) {
      ranges_.erase(range_it);
      RebuildRangeMetadata();
    }
  }

  bool Contains(const Info* target) const {
    return target != nullptr && active_infos_.count(target) != 0;
  }

  // Marks `info` dirty from a host write and invalidates host_current and any
  // device snapshot on overlapping aliases so subsequent reads do not serve
  // stale copies.
  void MarkHostWrite(Info* info) {
    info->copy_state.MarkHostWrite();
    InvalidateOverlappingCurrent(info);
  }

  // Invalidates host_current and any device snapshot on every other registered
  // buffer overlapping `info` (and clears snapshots on same-handle siblings).
  void InvalidateOverlappingCurrent(const Info* info) {
    const size_t bytes = copy_bytes_(*info);
    if (info->memory_handle != nullptr && bytes > 0) {
      ForEachOverlapping(info->memory_handle, bytes, [info](Info* other) {
        if (other != info) {
          other->copy_state.InvalidateCurrentAndSnapshot();
        }
      });
    }
    auto range = buffers_.equal_range(info->memory_handle);
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second != info &&
          (bytes == 0 || copy_bytes_(*it->second) == 0)) {
        it->second->copy_state.ClearSnapshot();
      }
    }
  }

  // Invalidates copy_state on every registered buffer whose
  // [memory_handle, memory_handle + CopyBytes) overlaps
  // [device_ptr, device_ptr + bytes).
  void Discard(const void* device_ptr, size_t bytes) {
    ForEachOverlapping(device_ptr, bytes,
                       [](Info* info) { info->copy_state.Discard(); });
  }

  // Finds the unique registered buffer matching (device_ptr, bytes) exactly for
  // output prefetching. Returns std::nullopt when no buffer matches that exact
  // range, when multiple buffers alias the exact same (device_ptr, bytes), or
  // when the matched buffer has no pinned, non-dirty host cache.
  std::optional<PrefetchTarget<Info>> FindPrefetchTarget(const void* device_ptr,
                                                         size_t bytes) const {
    if (device_ptr == nullptr || bytes == 0) return std::nullopt;
    Info* match = nullptr;
    auto range = buffers_.equal_range(const_cast<void*>(device_ptr));
    for (auto it = range.first; it != range.second; ++it) {
      Info* info = it->second;
      if (copy_bytes_(*info) == bytes) {
        if (match != nullptr) {
          return std::nullopt;
        }
        match = info;
      }
    }
    if (match == nullptr || match->host_cache == nullptr ||
        !match->host_cache_pinned || match->copy_state.host_newer()) {
      return std::nullopt;
    }
    return PrefetchTarget<Info>{match, match->host_cache, bytes};
  }

  // Marks ONLY `target` current if it is still registered and not host-dirty.
  // Sibling aliases sharing the same base handle are left untouched.
  bool MarkHostCurrent(Info* target) {
    if (!Contains(target) || target->copy_state.host_newer()) return false;
    target->copy_state.MarkHostCurrent();
    return true;
  }

  // Copies `bytes` from `src` into `target->host_cache` and marks ONLY `target`
  // current, provided `target` is still registered, has an exact-size host
  // cache, and is not host-dirty.
  bool CopyAndMarkHostCurrent(Info* target, const void* src, size_t bytes) {
    if (src == nullptr || !Contains(target) ||
        target->copy_state.host_newer() || target->host_cache == nullptr ||
        copy_bytes_(*target) != bytes) {
      return false;
    }
    std::memcpy(target->host_cache, src, bytes);
    target->copy_state.MarkHostCurrent();
    return true;
  }

  // Collects registered buffers with pending host writes overlapping
  // [device_ptr, device_ptr + bytes) when bytes > 0, or matching exact handle
  // when bytes == 0.
  std::vector<Info*> DirtyOverlapping(const void* device_ptr,
                                      size_t bytes) const {
    std::vector<Info*> result;
    if (device_ptr == nullptr) return result;
    if (bytes == 0) {
      auto range = buffers_.equal_range(const_cast<void*>(device_ptr));
      for (auto it = range.first; it != range.second; ++it) {
        Info* info = it->second;
        if (info->copy_state.host_newer() && info->host_cache != nullptr) {
          result.push_back(info);
        }
      }
      return result;
    }
    ForEachOverlapping(device_ptr, bytes, [&result](Info* info) {
      if (info->copy_state.host_newer() && info->host_cache != nullptr) {
        result.push_back(info);
      }
    });
    return result;
  }

  const std::unordered_multimap<void*, Info*>& buffers() const {
    return buffers_;
  }

 private:
  struct RangeEntry {
    uintptr_t start = 0;
    size_t bytes = 0;
    uintptr_t prefix_max_end = 0;
    bool prefix_saturated = false;
    Info* info = nullptr;
  };

  void RebuildRangeMetadata() {
    has_cross_base_overlap_ = false;
    if (ranges_.empty()) return;
    constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
    uintptr_t group_start = ranges_[0].start;
    uintptr_t group_max_end = 0;
    bool group_saturated = false;
    uintptr_t prev_base_max_end = 0;
    bool prev_base_saturated = false;
    for (RangeEntry& entry : ranges_) {
      if (entry.start != group_start) {
        prev_base_max_end = std::max(prev_base_max_end, group_max_end);
        prev_base_saturated = prev_base_saturated || group_saturated;
        group_start = entry.start;
        group_max_end = 0;
        group_saturated = false;
      }
      if (prev_base_saturated || entry.start < prev_base_max_end) {
        has_cross_base_overlap_ = true;
      }
      const bool saturated = entry.bytes > (kMaxAddr - entry.start);
      const uintptr_t end = saturated ? kMaxAddr : (entry.start + entry.bytes);
      group_max_end = std::max(group_max_end, end);
      group_saturated = group_saturated || saturated;
      entry.prefix_max_end = std::max(prev_base_max_end, group_max_end);
      entry.prefix_saturated = prev_base_saturated || group_saturated;
    }
  }

  // Visits every registered buffer overlapping [device_ptr, device_ptr +
  // bytes). Uses O(1) hash lookup when registered ranges with different base
  // addresses are disjoint and the query is covered by an exact-base entry,
  // and O(log N + K) sorted interval search otherwise.
  template <typename Fn>
  void ForEachOverlapping(const void* device_ptr, size_t bytes,
                          Fn&& fn) const {
    if (device_ptr == nullptr || bytes == 0) return;
    if (!has_cross_base_overlap_) {
      auto range = buffers_.equal_range(const_cast<void*>(device_ptr));
      bool covered_by_exact_base = false;
      for (auto it = range.first; it != range.second; ++it) {
        if (copy_bytes_(*it->second) >= bytes) {
          covered_by_exact_base = true;
          break;
        }
      }
      if (covered_by_exact_base) {
        for (auto it = range.first; it != range.second; ++it) {
          if (copy_bytes_(*it->second) > 0) {
            fn(it->second);
          }
        }
        return;
      }
    }
    if (ranges_.empty()) return;
    constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
    const uintptr_t q_start = reinterpret_cast<uintptr_t>(device_ptr);
    const bool q_saturated = bytes > (kMaxAddr - q_start);
    size_t idx = ranges_.size();
    if (!q_saturated) {
      const uintptr_t q_end = q_start + bytes;
      auto upper = std::lower_bound(
          ranges_.begin(), ranges_.end(), q_end,
          [](const RangeEntry& e, uintptr_t val) { return e.start < val; });
      idx = static_cast<size_t>(upper - ranges_.begin());
    }
    while (idx > 0) {
      --idx;
      const RangeEntry& entry = ranges_[idx];
      if (!entry.prefix_saturated && entry.prefix_max_end <= q_start) {
        break;
      }
      if (ByteRangesOverlap(entry.info->memory_handle, entry.bytes, device_ptr,
                            bytes)) {
        fn(entry.info);
      }
    }
  }

  CopyBytesFn copy_bytes_;
  std::unordered_multimap<void*, Info*> buffers_;
  std::unordered_set<const Info*> active_infos_;
  std::vector<RangeEntry> ranges_;
  bool has_cross_base_overlap_ = false;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_CUDA_BUFFER_HOST_CACHE_H_
