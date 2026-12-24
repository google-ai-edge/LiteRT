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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_ZERO_COPY_UPLOAD_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_ZERO_COPY_UPLOAD_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include "litert/vendors/nvidia/dispatch/cuda_buffer_host_cache.h"

// Which of an invocation's host-to-device uploads one kernel launch makes
// (zero_copy_scatter_kernel.h) in place of a copy each, and in what order:
// the plan, with no CUDA in it. The launch reads the host's bytes where they
// are, so only what is small and lies in host memory the device can address
// is taken; everything else stays the copy it was.

namespace litert::nvidia {

// Parses LITERT_NVIDIA_DISPATCH_ZEROCOPY_UPLOAD. On unless the value is
// exactly "0" (unset, empty and any other value are on).
inline bool ParseZeroCopyUploadEnv(const char* value) {
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// The most bytes of one upload that a launch takes (inclusive), of all the
// uploads of an invocation together, and the uploads of one launch. A decode
// step's inputs fit whole up to a context of 256k tokens, whose attention
// mask alone is the first number; past these a copy costs no more than the
// kernel would.
inline constexpr size_t kZeroCopyMaxEntryBytes = 262144;
inline constexpr size_t kZeroCopyMaxInvocationBytes = 327680;
inline constexpr size_t kZeroCopyMaxLaunchEntries = 16;

// Whether a host copy of `host_bytes` is worth allocating as memory the
// device addresses: only one that a launch can take.
inline bool ZeroCopyMappedHostEligible(size_t host_bytes) {
  return host_bytes > 0 && host_bytes <= kZeroCopyMaxEntryBytes;
}

// The most bytes of one result buffer that a kernel writes to host memory the
// device addresses in place of a device-to-host copy (inclusive): the ids of
// a sampler, the candidates of a selector. One row of the most candidates a
// selection takes is a quarter of it; above it the results are copied as
// they were.
inline constexpr size_t kZeroCopyMaxResultBytes = 16384;

// Whether a result buffer of `bytes` is written that way.
inline bool ZeroCopyResultEligible(size_t bytes) {
  return bytes > 0 && bytes <= kZeroCopyMaxResultBytes;
}

// One upload: `bytes` at `src_host`, which the device addresses as
// `src_device`, to the device memory `dst`.
struct ZeroCopyUpload {
  void* dst = nullptr;
  const void* src_device = nullptr;
  const void* src_host = nullptr;
  size_t bytes = 0;
};

// What became of the uploads given to a launch: the kernel was launched, they
// were copied one by one instead, or neither worked.
enum class ZeroCopyLaunchResult { kLaunched, kCopied, kFailed };

// The uploads of one invocation that go by kernel launch. `Launch` is
// ZeroCopyLaunchResult(const ZeroCopyUpload* uploads, size_t count): it
// enqueues the uploads on the invocation's stream.
//
// The uploads of one launch are made at the same time, where copies are made
// one after the other. So a launch never holds two uploads that touch the
// same device bytes: an upload that would is taken after the pending ones
// were launched, and what reaches the device is what the copies in the same
// order would have left there. A caller that enqueues work of its own on a
// range (a copy, another kernel) calls FlushOverlapping first for the same
// reason.
//
// An upload that was taken is on the stream only once it was launched. A
// caller that counts it as made when it is taken asks undelivered() for
// those that were not, when it gives up before the launch or the launch
// failed.
template <typename Launch>
class ZeroCopyUploadBatch {
 public:
  ZeroCopyUploadBatch(bool enabled, Launch launch)
      : enabled_(enabled), launch_(std::move(launch)) {}

  ZeroCopyUploadBatch(const ZeroCopyUploadBatch&) = delete;
  ZeroCopyUploadBatch& operator=(const ZeroCopyUploadBatch&) = delete;

  bool enabled() const { return enabled_; }

  // Whether an upload of `bytes` can still be taken: within the caps, the
  // invocation's counted over every upload taken so far, launched or not.
  bool Accepts(size_t bytes) const {
    return enabled_ && !failed_ && bytes > 0 &&
           bytes <= kZeroCopyMaxEntryBytes &&
           bytes <= kZeroCopyMaxInvocationBytes - taken_bytes_;
  }

  // Takes the upload, launching the pending ones first when there are
  // kZeroCopyMaxLaunchEntries of them or when it touches the device bytes of
  // one. False, and nothing taken, when it is not accepted, has a null
  // pointer or reads what it writes (the caller copies it), and when the
  // launch of the pending ones failed.
  bool Add(const ZeroCopyUpload& upload) {
    if (!Accepts(upload.bytes) || upload.dst == nullptr ||
        upload.src_device == nullptr || upload.src_host == nullptr ||
        ByteRangesOverlap(upload.dst, upload.bytes, upload.src_device,
                          upload.bytes)) {
      return false;
    }
    if ((pending_ == kZeroCopyMaxLaunchEntries ||
         ConflictsWithPending(upload)) &&
        !Flush()) {
      return false;
    }
    entries_[pending_++] = upload;
    taken_bytes_ += upload.bytes;
    return true;
  }

  // Launches the pending uploads when one of them writes into
  // [dst, dst + bytes). False once a launch failed.
  bool FlushOverlapping(const void* dst, size_t bytes) {
    for (size_t i = 0; i < pending_; ++i) {
      if (ByteRangesOverlap(entries_[i].dst, entries_[i].bytes, dst, bytes)) {
        return Flush();
      }
    }
    return !failed_;
  }

  // Launches the pending uploads; with none, nothing is called. False when
  // the launch failed, now or before: nothing is taken or launched after.
  bool Flush() {
    if (failed_) return false;
    if (pending_ == 0) return true;
    const size_t count = pending_;
    pending_ = 0;
    ++launch_calls_;
    switch (launch_(entries_.data(), count)) {
      case ZeroCopyLaunchResult::kLaunched:
        ++launches_;
        launched_entries_ += count;
        for (size_t i = 0; i < count; ++i) launched_bytes_ += entries_[i].bytes;
        return true;
      case ZeroCopyLaunchResult::kCopied:
        copies_ += count;
        return true;
      case ZeroCopyLaunchResult::kFailed:
        break;
    }
    failed_ = true;
    lost_ = count;
    return false;
  }

  // The caller enqueued a host-to-device copy itself.
  void CountCopy() { ++copies_; }

  bool failed() const { return failed_; }
  // The uploads taken and not launched yet.
  size_t pending() const { return pending_; }
  // The kernel launches, and the uploads and bytes that went by them.
  size_t launches() const { return launches_; }
  size_t launched_entries() const { return launched_entries_; }
  size_t launched_bytes() const { return launched_bytes_; }
  // The host-to-device copies: the caller's own, and the uploads a launch
  // copied instead.
  size_t copies() const { return copies_; }
  // The calls of the launch, whatever they answered: after any of them the
  // stream may hold work that reads the sources of uploads, the kernel or
  // the copies made instead.
  size_t launch_calls() const { return launch_calls_; }

  // The uploads that were taken and are not on the stream: the pending ones,
  // or, once a launch failed, those of that launch (all of them, whatever of
  // them the launch may have copied before it failed). None after a launch
  // that worked.
  size_t undelivered() const { return failed_ ? lost_ : pending_; }
  const ZeroCopyUpload& undelivered(size_t index) const {
    return entries_[index];
  }

 private:
  // Whether `upload` writes what a pending upload writes or reads, or reads
  // what one writes.
  bool ConflictsWithPending(const ZeroCopyUpload& upload) const {
    for (size_t i = 0; i < pending_; ++i) {
      const ZeroCopyUpload& pending = entries_[i];
      if (ByteRangesOverlap(pending.dst, pending.bytes, upload.dst,
                            upload.bytes) ||
          ByteRangesOverlap(pending.dst, pending.bytes, upload.src_device,
                            upload.bytes) ||
          ByteRangesOverlap(pending.src_device, pending.bytes, upload.dst,
                            upload.bytes)) {
        return true;
      }
    }
    return false;
  }

  const bool enabled_;
  Launch launch_;
  std::array<ZeroCopyUpload, kZeroCopyMaxLaunchEntries> entries_{};
  size_t pending_ = 0;
  size_t taken_bytes_ = 0;
  bool failed_ = false;
  // The uploads of the launch that failed: the first entries_.
  size_t lost_ = 0;
  size_t launch_calls_ = 0;
  size_t launches_ = 0;
  size_t launched_entries_ = 0;
  size_t launched_bytes_ = 0;
  size_t copies_ = 0;
};

// The slices one invocation takes of its staging allocation: host memory the
// device addresses, for the uploads whose bytes lie in memory it does not.
// The allocation is sized by what the invocation before asked for, so the
// first invocation finds none and the next ones find theirs.
class ZeroCopyStagingCursor {
 public:
  // No slice: the bytes do not fit what is left of the allocation.
  static constexpr size_t kNoSlice = std::numeric_limits<size_t>::max();

  // A new invocation, with an allocation of `capacity` bytes.
  void Begin(size_t capacity) {
    capacity_ = capacity;
    used_ = 0;
    wanted_ = 0;
  }

  // The offset of a slice of `bytes`, a multiple of 16, or kNoSlice. Asked
  // for either way: wanted() counts it.
  size_t Take(size_t bytes) {
    if (bytes > kZeroCopyMaxInvocationBytes) {
      wanted_ = kZeroCopyMaxInvocationBytes;
      return kNoSlice;
    }
    const size_t aligned = (bytes + 15) & ~size_t{15};
    wanted_ = std::min(wanted_ + aligned, kZeroCopyMaxInvocationBytes);
    if (bytes == 0 || aligned > capacity_ - used_) return kNoSlice;
    const size_t offset = used_;
    used_ += aligned;
    return offset;
  }

  // The allocation that holds every slice asked for since Begin, in whole
  // pages and no more than an invocation's uploads; 0 when none was.
  size_t wanted() const {
    if (wanted_ == 0) return 0;
    return std::min((wanted_ + 4095) & ~size_t{4095},
                    kZeroCopyMaxInvocationBytes);
  }

 private:
  size_t capacity_ = 0;
  size_t used_ = 0;
  size_t wanted_ = 0;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_ZERO_COPY_UPLOAD_H_
