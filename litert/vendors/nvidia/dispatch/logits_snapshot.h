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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_LOGITS_SNAPSHOT_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_LOGITS_SNAPSHOT_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace litert::nvidia {

// Where a CUDA tensor buffer's host-visible contents currently live.
// The four states are mutually exclusive:
//   - kLive:        live device allocation holds the contents; host cache is
//                   absent or stale; no device snapshot is attached.
//   - kSnapshot:    a device snapshot holds the step's outputs while steps
//                   ahead may overwrite the live device allocation.
//   - kHostCurrent: the buffer's host cache mirrors the step's outputs (e.g.,
//                   from output prefetch when lazy logits are off).
//   - kHostNewer:   the host wrote to the host cache after the device copy was
//                   last current; host writes override any prior snapshot.
enum class BufferDataLocation {
  kLive,
  kSnapshot,
  kHostCurrent,
  kHostNewer,
};

// Source used when servicing a host read lock or diagnostic copy.
enum class BufferReadSource {
  kHostCopy,
  kDeviceSnapshot,
  kLiveDevice,
};

// Action taken when restoring the host-visible step's logits back into the
// live device allocation before a direct GPU sampler reads it after steps
// ahead have overwritten the live buffer.
enum class BufferRestoreAction {
  kNone,
  kUploadHostCopy,
  kRestoreDeviceSnapshot,
};

// Reference to a device-side snapshot buffer owned by an invocation context
// (StepFeed or DraftFeed).
struct DeviceSnapshotRef {
  const void* ptr = nullptr;
  size_t bytes = 0;
  const void* owner = nullptr;

  bool valid() const { return ptr != nullptr && bytes > 0; }
};

// Parses LITERT_NVIDIA_DISPATCH_LAZY_LOGITS. Default is enabled (unset, empty,
// or any value other than "0").
inline bool ParseLazyLogitsEnv(const char* value) {
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// Whether PrefetchReadOutputs should skip `port` because a device snapshot
// already captured the step's logits for this port.
inline bool ShouldSkipLogitsPrefetch(bool feature_active, size_t port,
                                     size_t logits_port, bool snapshotted) {
  return feature_active && snapshotted && port == logits_port;
}

// Per-buffer coherence state machine for host cache vs. device snapshot vs.
// live device memory. Owned by CudaTensorBufferInfo and mutated under
// CudaTensorBufferRegistry's mutex.
class BufferCopyState {
 public:
  BufferDataLocation location() const {
    if (host_dirty_) return BufferDataLocation::kHostNewer;
    if (host_current_) return BufferDataLocation::kHostCurrent;
    if (snapshot_.valid()) return BufferDataLocation::kSnapshot;
    return BufferDataLocation::kLive;
  }

  bool host_newer() const { return host_dirty_; }
  bool host_current() const { return host_current_; }
  bool has_snapshot() const { return snapshot_.valid(); }
  const DeviceSnapshotRef& snapshot() const { return snapshot_; }

  // Host wrote to host_cache (deferred upload enabled). Host writes always
  // supersede any prefetched host copy or device snapshot.
  void MarkHostWrite() {
    host_dirty_ = true;
    host_current_ = false;
    snapshot_ = DeviceSnapshotRef{};
  }

  // Output prefetch copied the live device buffer into host_cache. Preserves
  // a pending host write if one exists.
  void MarkHostCurrent() {
    if (!host_dirty_) {
      host_current_ = true;
      snapshot_ = DeviceSnapshotRef{};
    }
  }

  // Publishes a completed device snapshot of the step the host is now on.
  // Always marks host_cache not current so subsequent reads come from the new
  // snapshot rather than an older prefetched or cached host copy.
  void SetDeviceSnapshot(const void* ptr, size_t bytes, const void* owner) {
    host_dirty_ = false;
    host_current_ = false;
    if (ptr != nullptr && bytes > 0) {
      snapshot_.ptr = ptr;
      snapshot_.bytes = bytes;
      snapshot_.owner = owner;
    } else {
      snapshot_ = DeviceSnapshotRef{};
    }
  }

  // The device buffer is about to be overwritten by an invocation or cleared.
  void Discard() {
    host_dirty_ = false;
    host_current_ = false;
    snapshot_ = DeviceSnapshotRef{};
  }

  // Clears only the attached snapshot (e.g., when a sibling alias of the same
  // CUDA allocation received a host write).
  void ClearSnapshot() { snapshot_ = DeviceSnapshotRef{}; }

  // Invalidates any cached host_current copy and attached device snapshot
  // (e.g., when an overlapping alias received a host write or upload), while
  // preserving a pending host write on this buffer itself.
  void InvalidateCurrentAndSnapshot() {
    host_current_ = false;
    snapshot_ = DeviceSnapshotRef{};
  }

  // A step ahead already wrote the exact same bytes to the device that the
  // host wrote to host_cache: the deferred upload is no longer needed.
  void ConfirmHostWrite() { host_dirty_ = false; }

  // Steps ahead overwrote this input buffer on the device before a miss: if a
  // host copy exists it must be uploaded again before the real step runs.
  void MarkHostStale(bool has_host_cache) {
    snapshot_ = DeviceSnapshotRef{};
    host_current_ = false;
    if (has_host_cache) {
      host_dirty_ = true;
    }
  }

  // Deferred H2D upload of host_cache completed (enqueued in stream order).
  void OnHostUploadComplete() { host_dirty_ = false; }

  // Non-deferred unlock wrote host_cache straight to the live device buffer.
  // Any prior snapshot or host_current mark is now stale relative to the write.
  void OnImmediateHostWrite() {
    host_dirty_ = false;
    host_current_ = false;
    snapshot_ = DeviceSnapshotRef{};
  }

  // Clears the snapshot if it belongs to `owner` (called before `owner` frees
  // its snapshot buffers). Leaves kHostCurrent and kHostNewer untouched.
  bool ClearSnapshotOwner(const void* owner) {
    if (snapshot_.valid() && snapshot_.owner == owner) {
      snapshot_ = DeviceSnapshotRef{};
      return true;
    }
    return false;
  }

  // Chooses where LockCudaTensorBuffer (Read or ReadWrite) gets `copy_bytes`.
  BufferReadSource ResolveRead(size_t copy_bytes) const {
    if (host_dirty_ || host_current_) {
      return BufferReadSource::kHostCopy;
    }
    if (snapshot_.valid() && snapshot_.bytes >= copy_bytes) {
      return BufferReadSource::kDeviceSnapshot;
    }
    return BufferReadSource::kLiveDevice;
  }

  // Chooses where a diagnostic reader (e.g., DiagnoseEmbeddingsMiss) fetches
  // `wanted_bytes` of the current step's logits. Unlike ReadHostCopy, never
  // returns a stale host_cache when a newer device snapshot is active.
  BufferReadSource ResolveDiagnosticRead(bool has_host_cache,
                                         size_t host_copy_bytes,
                                         size_t wanted_bytes) const {
    if ((host_dirty_ || host_current_) && has_host_cache &&
        host_copy_bytes >= wanted_bytes) {
      return BufferReadSource::kHostCopy;
    }
    if (snapshot_.valid() && snapshot_.bytes >= wanted_bytes) {
      return BufferReadSource::kDeviceSnapshot;
    }
    return BufferReadSource::kLiveDevice;
  }

  // Chooses how UploadHostCopy restores the host-visible step's bytes into the
  // live device buffer before a direct sampler reads it.
  BufferRestoreAction ResolveRestore(bool has_host_cache,
                                     size_t copy_bytes) const {
    if ((host_dirty_ || host_current_) && has_host_cache) {
      return BufferRestoreAction::kUploadHostCopy;
    }
    if (!host_dirty_ && !host_current_ && snapshot_.valid() &&
        snapshot_.bytes >= copy_bytes) {
      return BufferRestoreAction::kRestoreDeviceSnapshot;
    }
    return BufferRestoreAction::kNone;
  }

 private:
  bool host_dirty_ = false;
  bool host_current_ = false;
  DeviceSnapshotRef snapshot_;
};

// Counters for comparing logits downloads against host reads of logits while a
// feed is active. In steady state with lazy logits enabled, prefetch_downloads
// is 0 and snapshot_downloads == snapshot_host_reads.
struct LogitsTransferStats {
  uint64_t prefetch_downloads = 0;
  uint64_t snapshot_downloads = 0;
  uint64_t snapshot_host_reads = 0;

  uint64_t total_downloads() const {
    return prefetch_downloads + snapshot_downloads;
  }
};

// Ring-set allocator for device logits snapshots and pinned handoffs.
// With `max_in_flight` steps ahead, `max_in_flight + 2` sets ensure the host's
// currently visible step set is never overwritten by in-flight steps or by the
// refill immediately after taking a step.
class LogitsSnapshotRing {
 public:
  explicit LogitsSnapshotRing(int max_in_flight)
      : max_in_flight_(max_in_flight > 0 ? max_in_flight : 1),
        capacity_(max_in_flight_ + 2) {}

  int max_in_flight() const { return max_in_flight_; }
  int capacity() const { return capacity_; }
  int host_set() const { return host_set_; }
  int next_set() const { return next_set_; }

  // Acquires the next set index for a host-run step or a step ahead.
  int AcquireSet() {
    const int set = next_set_;
    next_set_ = (next_set_ + 1) % capacity_;
    return set;
  }

  void SetHostSet(int set) { host_set_ = set; }

  void Reset() {
    next_set_ = 0;
    host_set_ = -1;
  }

 private:
  int max_in_flight_ = 1;
  int capacity_ = 3;
  int next_set_ = 0;
  int host_set_ = -1;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_LOGITS_SNAPSHOT_H_
