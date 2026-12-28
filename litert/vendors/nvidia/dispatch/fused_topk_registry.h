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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_FUSED_TOPK_REGISTRY_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_FUSED_TOPK_REGISTRY_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace litert::nvidia {

// Top-k candidate selection fused into the invocation that produces the
// logits: the multi-row verify step of speculative decoding, and a single-row
// decode step that no step feed serves. Once a selector context reads a logits
// buffer directly, the invocation that next writes that buffer enqueues
// candidate selection and its D2H copies on the engine stream before
// synchronizing; the next matching selection call takes those host buffers
// without launching or synchronizing its own stream.
struct FusedTopKEntry {
  void* context = nullptr;
  size_t rows = 0;
  size_t count = 0;
  int32_t k = 0;
  bool fp16 = false;
  // The context's host buffers hold the candidates of the logits' current
  // contents.
  bool fresh = false;
  // An invocation selected candidates that the context has not asked for
  // since, and the invocations in a row that began with them still unasked
  // for. Counted for single-row entries only (kMaxUntakenSingleRowRuns).
  bool untaken = false;
  uint32_t untaken_runs = 0;
};

// The invocations in a row that may find a single row's fused candidates
// unasked for before the entry is forgotten: a decode loop whose sampler stops
// calling the selector would otherwise pay for a selection at every step. The
// selector's next direct call registers the logits again.
inline constexpr uint32_t kMaxUntakenSingleRowRuns = 2;

enum class FusedTopKTakeResult {
  // No entry registered for this context on this logits buffer (e.g., first
  // call or another context's buffer).
  kMiss,
  // Fresh matching result consumed; caller may copy out directly.
  kTaken,
  // Entry belonged to this context, but could not be taken (stale, host write,
  // shape/k/dtype change, or inconsistent row flag); caller must fall back to
  // the direct path.
  kFallback,
};

// Whether a direct selection call may register `logits` for fused execution on
// subsequent invocations. A step-fed row is served by StepHandoff instead. A
// single row whose logits the host rewrote before this selection (`host_newer`:
// a constraint's mask) is left alone: its fused result would never be taken.
inline bool ShouldRegisterFusedTopK(bool fused_enabled, size_t rows, bool fed,
                                    bool host_newer) {
  if (!fused_enabled || rows == 0 || fed) {
    return false;
  }
  return rows > 1 || !host_newer;
}

// Minimum byte length required in the produced output buffer for `entry`.
// Returns 0 on invalid dimensions or overflow.
inline size_t FusedTopKRequiredBytes(const FusedTopKEntry& entry,
                                     int32_t max_k) {
  if (entry.context == nullptr || entry.rows == 0 || entry.count == 0 ||
      entry.k < 1 || entry.k > max_k ||
      static_cast<size_t>(entry.k) > entry.count) {
    return 0;
  }
  const size_t elem_bytes = entry.fp16 ? sizeof(uint16_t) : sizeof(float);
  if (entry.rows > std::numeric_limits<size_t>::max() / entry.count) {
    return 0;
  }
  const size_t elements = entry.rows * entry.count;
  if (elements > std::numeric_limits<size_t>::max() / elem_bytes) {
    return 0;
  }
  return elements * elem_bytes;
}

// Thread-safe registry of logits buffers whose top-k candidates are fused into
// the producing invocation. Keyed by the logits view's device pointer.
class FusedTopKRegistry {
 public:
  void Register(const void* logits, const FusedTopKEntry& entry) {
    if (logits == nullptr || entry.context == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (entry.fresh) {
      for (auto& kv : entries_) {
        if (kv.second.context == entry.context) {
          kv.second.fresh = false;
        }
      }
    }
    entries_[logits] = entry;
  }

  // Prepares an invocation writing `logits` (with `output_bytes` bytes) to run
  // fused top-k. Always marks any existing entry for `logits` not fresh so a
  // skipped or failed launch never leaves stale results. When returning true,
  // also marks any other entry owned by the same selector context not fresh
  // because the context shares one set of host result buffers. Forgets a
  // single-row entry, returning false, once kMaxUntakenSingleRowRuns
  // invocations in a row found the previous one's candidates unasked for.
  bool BeginEnqueue(const void* logits, size_t output_bytes,
                    bool step_feed_logits_port, int32_t max_k,
                    FusedTopKEntry* out) {
    if (logits == nullptr) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(logits);
    if (it == entries_.end()) return false;
    it->second.fresh = false;
    if (step_feed_logits_port) return false;
    const size_t required = FusedTopKRequiredBytes(it->second, max_k);
    if (required == 0 || output_bytes < required) return false;
    if (it->second.rows == 1) {
      if (!it->second.untaken) {
        it->second.untaken_runs = 0;
      } else if (++it->second.untaken_runs >= kMaxUntakenSingleRowRuns) {
        // The next selection call misses and registers the logits again.
        entries_.erase(it);
        return false;
      }
    }
    const void* owner = it->second.context;
    for (auto& kv : entries_) {
      if (kv.second.context == owner) {
        kv.second.fresh = false;
      }
    }
    if (out != nullptr) *out = it->second;
    return true;
  }

  // Marks `logits` fresh after the producing stream has synchronized, provided
  // the entry still belongs to `context`. Clears `fresh` on any other entry of
  // `context` so at most one entry per selector context is ever fresh. The
  // candidates are unasked for until the context's next TakeFresh().
  void MarkFresh(const void* logits, const void* context) {
    if (logits == nullptr || context == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(logits);
    if (it != entries_.end() && it->second.context == context) {
      for (auto& kv : entries_) {
        if (kv.second.context == context) {
          kv.second.fresh = false;
        }
      }
      it->second.fresh = true;
      it->second.untaken = true;
    }
  }

  // Marks any entry for `logits` stale without removing its registration.
  void Invalidate(const void* logits) {
    if (logits == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(logits);
    if (it != entries_.end()) {
      it->second.fresh = false;
    }
  }

  // Marks every entry owned by `context` stale without removing registrations.
  // Called before a direct selection call overwrites `context`'s host result
  // buffers for any logits buffer.
  void InvalidateContext(const void* context) {
    if (context == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& kv : entries_) {
      if (kv.second.context == context) {
        kv.second.fresh = false;
      }
    }
  }

  // Attempts to consume a fresh fused result for `context` on `logits`.
  // When an entry belongs to `context`, its `fresh` bit is always cleared so
  // the next invocation must refresh it, and the context has asked for its
  // candidates, whatever the result.
  FusedTopKTakeResult TakeFresh(const void* logits, const void* context,
                                size_t rows, size_t count, int32_t k, bool fp16,
                                bool host_newer, bool inconsistent) {
    if (logits == nullptr || context == nullptr) {
      return FusedTopKTakeResult::kMiss;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(logits);
    if (it == entries_.end() || it->second.context != context) {
      return FusedTopKTakeResult::kMiss;
    }
    const bool was_fresh = it->second.fresh;
    it->second.fresh = false;
    it->second.untaken = false;
    if (!was_fresh || host_newer || inconsistent || it->second.rows != rows ||
        it->second.count != count || it->second.k != k ||
        it->second.fp16 != fp16) {
      return FusedTopKTakeResult::kFallback;
    }
    return FusedTopKTakeResult::kTaken;
  }

  void ForgetContext(const void* context) {
    if (context == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end();) {
      if (it->second.context == context) {
        it = entries_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Removes every entry whose device pointer lies in [begin, begin + max(bytes,
  // 1)). Used on buffer destruction, clear, non-deferred unlock, and host-write
  // upload by another sampler.
  void ForgetRange(const void* begin, size_t bytes) {
    if (begin == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    const uintptr_t first = reinterpret_cast<uintptr_t>(begin);
    const size_t span = std::max<size_t>(bytes, 1);
    for (auto it = entries_.begin(); it != entries_.end();) {
      const uintptr_t address = reinterpret_cast<uintptr_t>(it->first);
      if (address >= first && address - first < span) {
        it = entries_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
  }

 private:
  std::mutex mutex_;
  std::unordered_map<const void*, FusedTopKEntry> entries_;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_FUSED_TOPK_REGISTRY_H_
