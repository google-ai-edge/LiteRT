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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_PINNED_IO_RING_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_PINNED_IO_RING_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl

namespace weight_loader::streaming {

// Thread-safe allocator for a ring of read destinations. The caller owns and
// pins the memory, and chooses the base and granule alignment for the reader.
// The ring never waits for space, a read, or an upload to complete.
class PinnedIoRing {
 public:
  static constexpr size_t kDefaultBytes = 64 << 20;
  static constexpr size_t kDefaultGranuleBytes = 2 << 20;

  // A copyable ticket for one reservation, valid until its first Release().
  struct Span {
    uint8_t* data = nullptr;
    size_t bytes = 0;  // Reserved size, including the last whole granule.
    bool empty() const { return data == nullptr; }

   private:
    friend class PinnedIoRing;
    const PinnedIoRing* ring = nullptr;
    size_t first = 0;
    size_t count = 0;
    uint64_t ticket = 0;
  };

  struct Counters {
    size_t bytes_in_flight = 0;  // Reading and uploading, in whole granules.
    size_t peak_bytes_in_flight = 0;
    uint64_t acquisitions = 0;
    uint64_t failed_acquisitions = 0;
    uint64_t uploads = 0;
    uint64_t releases = 0;
  };

  // A partial granule at the end is not usable. A null base or a granule
  // size of zero gives a ring with zero capacity.
  explicit PinnedIoRing(uint8_t* base, size_t bytes = kDefaultBytes,
                        size_t granule_bytes = kDefaultGranuleBytes);

  // Reserves consecutive granules for one read. Empty for a zero-byte read
  // or if there is no run long enough without crossing the end of the ring.
  Span TryAcquire(size_t bytes);

  // Mark the read complete and the span in use as an upload source.
  void BeginUpload(const Span& span);

  // Call only after the upload's completion event, or after a failed read
  // that needs no upload. An empty or already released ticket does nothing.
  void Release(const Span& span);

  size_t capacity_bytes() const { return granule_count_ * granule_bytes_; }
  Counters counters() const;
  size_t bytes_in_flight() const { return counters().bytes_in_flight; }
  size_t peak_bytes_in_flight() const {
    return counters().peak_bytes_in_flight;
  }

 private:
  enum class State { kFree, kReading, kUploading };
  struct Granule {
    State state = State::kFree;
    uint64_t ticket = 0;
  };

  bool IsLiveLocked(const Span& span) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  uint8_t* const base_;
  const size_t granule_bytes_;
  const size_t granule_count_;
  mutable absl::Mutex mutex_;
  std::vector<Granule> granules_ ABSL_GUARDED_BY(mutex_);
  size_t next_ ABSL_GUARDED_BY(mutex_) = 0;
  Counters counters_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_PINNED_IO_RING_H_
