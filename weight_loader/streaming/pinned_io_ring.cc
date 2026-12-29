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

#include "weight_loader/streaming/pinned_io_ring.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "absl/synchronization/mutex.h"  // from @com_google_absl

namespace weight_loader::streaming {

PinnedIoRing::PinnedIoRing(uint8_t* base, size_t bytes, size_t granule_bytes)
    : base_(base),
      granule_bytes_(granule_bytes),
      granule_count_(base && granule_bytes ? bytes / granule_bytes : 0),
      granules_(granule_count_) {}

PinnedIoRing::Span PinnedIoRing::TryAcquire(size_t bytes) {
  absl::MutexLock lock(mutex_);
  if (bytes == 0 || bytes > capacity_bytes() - counters_.bytes_in_flight) {
    ++counters_.failed_acquisitions;
    return {};
  }
  const size_t count = 1 + (bytes - 1) / granule_bytes_;
  // Try the tail first. On wrap, search from zero through the cursor as a
  // run starting before it may end after it. No run crosses the physical end.
  for (size_t start : {next_, size_t{0}}) {
    size_t run = 0;
    for (size_t i = start; i < granules_.size(); ++i) {
      run = granules_[i].state == State::kFree ? run + 1 : 0;
      if (run != count) {
        continue;
      }
      Span span;
      span.ring = this;
      span.first = i + 1 - count;
      span.count = count;
      span.data = base_ + span.first * granule_bytes_;
      span.bytes = count * granule_bytes_;
      span.ticket = ++counters_.acquisitions;
      std::fill_n(granules_.begin() + span.first, count,
                  Granule{State::kReading, span.ticket});
      next_ = (i + 1) % granules_.size();
      counters_.bytes_in_flight += span.bytes;
      counters_.peak_bytes_in_flight = std::max(counters_.peak_bytes_in_flight,
                                                counters_.bytes_in_flight);
      return span;
    }
  }
  ++counters_.failed_acquisitions;
  return {};
}

bool PinnedIoRing::IsLiveLocked(const Span& span) const {
  return span.ring == this && span.first < granules_.size() &&
         granules_[span.first].state != State::kFree &&
         granules_[span.first].ticket == span.ticket;
}

void PinnedIoRing::BeginUpload(const Span& span) {
  absl::MutexLock lock(mutex_);
  if (IsLiveLocked(span) && granules_[span.first].state == State::kReading) {
    ++counters_.uploads;
    std::fill_n(granules_.begin() + span.first, span.count,
                Granule{State::kUploading, span.ticket});
  }
}

void PinnedIoRing::Release(const Span& span) {
  absl::MutexLock lock(mutex_);
  if (IsLiveLocked(span)) {
    ++counters_.releases;
    std::fill_n(granules_.begin() + span.first, span.count, Granule{});
    counters_.bytes_in_flight -= span.count * granule_bytes_;
    release_epoch_.fetch_add(1, std::memory_order_release);
  }
}

PinnedIoRing::Counters PinnedIoRing::counters() const {
  absl::MutexLock lock(mutex_);
  return counters_;
}

}  // namespace weight_loader::streaming
