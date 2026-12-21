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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_FAKE_EXPERT_RECORD_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_FAKE_EXPERT_RECORD_SOURCE_H_

#include <algorithm>
#include <chrono>              // NOLINT(build/c++11)
#include <condition_variable>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>  // NOLINT(build/c++11)
#include <set>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/scale_validation.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"

namespace weight_loader::streaming::stream_testing {

// An ExpertRecordSource for tests: records come from memory, and reads can be
// made to fail, to stop short, to take time, or to wait until the test lets
// them go. It checks its arguments as a file source does, and records what
// was read.
//
// Thread-safe.
class FakeExpertRecordSource : public ExpertRecordSource {
 public:
  // Serves the bank with `seed` of synthetic_expert_bank.h. Records are
  // generated when they are read, so the bank may have any number of experts.
  // `executor` (not owned, may be null) runs ReadRecordAsync().
  FakeExpertRecordSource(const ExpertRecordLayout& layout, uint64_t seed,
                         IoExecutor* executor = nullptr)
      : layout_(layout),
        geometry_(RecordGeometryOf(layout)),
        seed_(seed),
        executor_(executor) {}

  // Serves `bank`: `layout.bank_bytes()` bytes (v1 or v2).
  FakeExpertRecordSource(const ExpertRecordLayout& layout,
                         std::vector<uint8_t> bank,
                         IoExecutor* executor = nullptr)
      : layout_(layout),
        geometry_(RecordGeometryOf(layout)),
        bank_(std::move(bank)),
        has_bank_(true),
        executor_(executor) {}

  // Serves `bank`, `geometry.bank_bytes()` bytes of a bank that has a geometry
  // and no layout (a file source opened with OpenFileRecordSource()): records
  // are served as they are, layout() is PlaceholderLayoutOf(geometry), and
  // ReadRegionZero() serves the bytes before record 0.
  FakeExpertRecordSource(const RecordGeometry& geometry,
                         std::vector<uint8_t> bank,
                         IoExecutor* executor = nullptr)
      : layout_(PlaceholderLayoutOf(geometry)),
        geometry_(geometry),
        bank_(std::move(bank)),
        has_bank_(true),
        executor_(executor) {}

  // Releases blocked reads, so that a test that forgot to cannot hang.
  ~FakeExpertRecordSource() override { ReleaseReads(); }

  // --- Fault injection --------------------------------------------------

  // Reads of `expert` fail with kLiteRtStatusErrorFileIO and write nothing.
  void FailExpert(uint32_t expert) {
    std::lock_guard<std::mutex> lock(mutex_);
    failing_.insert(expert);
  }

  // Reads of `expert` write the first half of the record and then fail with
  // kLiteRtStatusErrorFileIO, as a file that was truncated does.
  void ShortReadExpert(uint32_t expert) {
    std::lock_guard<std::mutex> lock(mutex_);
    short_.insert(expert);
  }

  // ReadScaleTable() and ReadRegionZero() fail with kLiteRtStatusErrorFileIO.
  void FailScaleTable() {
    std::lock_guard<std::mutex> lock(mutex_);
    fail_scale_table_ = true;
  }

  // Reads succeed again.
  void ClearFaults() {
    std::lock_guard<std::mutex> lock(mutex_);
    failing_.clear();
    short_.clear();
    fail_scale_table_ = false;
  }

  // Controls whether ReadScaleTable() rejects non-finite binary16 scales.
  void set_validate_scales(bool validate) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate_scales_ = validate;
  }

  // Every read takes at least this long.
  void SetDelay(std::chrono::microseconds delay) {
    std::lock_guard<std::mutex> lock(mutex_);
    delay_ = delay;
  }

  // Reads that start from now on wait until ReleaseReads().
  void BlockReads() {
    std::lock_guard<std::mutex> lock(mutex_);
    blocked_ = true;
  }

  // Lets blocked reads go, and stops blocking.
  void ReleaseReads() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      blocked_ = false;
    }
    changed_.notify_all();
  }

  // Waits until `count` reads are blocked. Returns false after `timeout`.
  bool WaitForBlockedReads(
      int count, std::chrono::milliseconds timeout = std::chrono::seconds(30)) {
    std::unique_lock<std::mutex> lock(mutex_);
    return changed_.wait_for(lock, timeout, [&] { return waiting_ >= count; });
  }

  // What direct_io() reports.
  void set_direct_io(bool direct_io) {
    std::lock_guard<std::mutex> lock(mutex_);
    direct_io_ = direct_io;
  }

  // --- What was read ----------------------------------------------------

  // The experts of the reads that were attempted (valid arguments), in the
  // order they started.
  std::vector<uint32_t> read_log() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return read_log_;
  }

  // The bytes that each of the reads of read_log() asked for: record_stride
  // for the read of a record, less for the read of a prefix of one.
  std::vector<uint32_t> read_bytes_log() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return read_bytes_log_;
  }

  // How many reads of `expert` were attempted.
  int reads_of(uint32_t expert) const {
    std::lock_guard<std::mutex> lock(mutex_);
    int count = 0;
    for (const uint32_t e : read_log_) {
      count += e == expert ? 1 : 0;
    }
    return count;
  }

  // The bytes that a successful read of `expert` gives.
  std::vector<uint8_t> ExpectedRecord(uint32_t expert) const {
    std::vector<uint8_t> record(layout_.record_stride);
    CopyRecord(expert, record.data(), record.size());
    return record;
  }

  // --- ExpertRecordSource -----------------------------------------------

  const ExpertRecordLayout& layout() const override { return layout_; }

  RecordGeometry geometry() const override { return geometry_; }

  bool direct_io() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return direct_io_;
  }

  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override {
    return Read(expert, dst, layout_.record_stride);
  }

  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override {
    ReadRecordPrefixAsync(expert, dst, layout_.record_stride, std::move(done));
  }

  // The first `bytes` of the record, and nothing beyond them. Checks `bytes`
  // as a file source does: with direct_io() it is a multiple of 4096.
  LiteRtStatus ReadRecordPrefix(uint32_t expert, void* dst, uint32_t bytes,
                                ReadObserver* observer) override {
    static_cast<void>(observer);
    return Read(expert, dst, bytes);
  }

  void ReadRecordPrefixAsync(uint32_t expert, void* dst, uint32_t bytes,
                             std::function<void(LiteRtStatus)> done) override {
    if (executor_ == nullptr) {
      done(Read(expert, dst, bytes));
      return;
    }
    executor_->Submit(
        [this, expert, dst, bytes, done = std::move(done)](bool cancelled) {
          done(cancelled ? kLiteRtStatusCancelled : Read(expert, dst, bytes));
        });
  }

  LiteRtStatus ReadScaleTable(uint64_t offset, void* dst,
                              size_t size) override {
    if (!layout_.resident_scales()) {
      return kLiteRtStatusErrorUnsupported;
    }
    const uint64_t region_size = layout_.weights_base_offset();
    if (offset > region_size || size > region_size - offset) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (size == 0) {
      return kLiteRtStatusOk;
    }
    if (dst == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    bool fail = false;
    bool validate = true;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (direct_io_ &&
          (offset % kMinRecordAlignment != 0 ||
           size % kMinRecordAlignment != 0 ||
           reinterpret_cast<uintptr_t>(dst) % kMinRecordAlignment != 0)) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      fail = fail_scale_table_;
      validate = validate_scales_;
    }
    LiteRtStatus status = kLiteRtStatusOk;
    if (fail) {
      status = kLiteRtStatusErrorFileIO;
    } else {
      CopyScaleTable(offset, static_cast<uint8_t*>(dst), size);
      if (validate) {
        const uint64_t table_bytes = layout_.scale_table_bytes();
        if (offset < table_bytes) {
          const uint64_t overlap_end =
              std::min<uint64_t>(offset + size, table_bytes);
          const uint64_t aligned_begin = (offset + 1u) & ~uint64_t{1};
          const uint64_t aligned_end = overlap_end & ~uint64_t{1};
          if (aligned_end > aligned_begin) {
            const size_t skip = static_cast<size_t>(aligned_begin - offset);
            const size_t count =
                static_cast<size_t>((aligned_end - aligned_begin) / 2);
            if (!ScalesAreFinite(static_cast<const uint8_t*>(dst) + skip,
                                 count)) {
              status = kLiteRtStatusErrorFileIO;
            }
          }
        }
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (status == kLiteRtStatusOk) {
      counters_.bytes_read += size;
    } else {
      ++counters_.read_errors;
    }
    return status;
  }

  // Region 0 of a bank that was given as bytes, as a file source reads it;
  // a synthetic bank has none to serve.
  LiteRtStatus ReadRegionZero(uint64_t offset, void* dst,
                              size_t size) override {
    if (!has_bank_) {
      return kLiteRtStatusErrorUnsupported;
    }
    const uint64_t region_size = geometry_.base_offset;
    if (offset > region_size || size > region_size - offset) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (size == 0) {
      return kLiteRtStatusOk;
    }
    if (dst == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    bool fail = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (direct_io_ &&
          (offset % kMinRecordAlignment != 0 ||
           size % kMinRecordAlignment != 0 ||
           reinterpret_cast<uintptr_t>(dst) % kMinRecordAlignment != 0)) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      fail = fail_scale_table_;
    }
    if (!fail) {
      std::memcpy(dst, bank_.data() + offset, size);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (fail) {
      ++counters_.read_errors;
      return kLiteRtStatusErrorFileIO;
    }
    counters_.bytes_read += size;
    return kLiteRtStatusOk;
  }

  StreamCounters counters() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return counters_;
  }

 private:
  // Reads the first `bytes` of the record of `expert` into `dst`.
  LiteRtStatus Read(uint32_t expert, void* dst, uint32_t bytes) {
    if (expert >= layout_.num_experts || dst == nullptr ||
        reinterpret_cast<uintptr_t>(dst) % layout_.record_alignment != 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (bytes < geometry_.read_bytes || bytes > geometry_.record_stride) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const auto start = std::chrono::steady_clock::now();
    bool fail = false;
    bool stop_short = false;
    std::chrono::microseconds delay(0);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (direct_io_ && bytes % kMinRecordAlignment != 0) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      read_log_.push_back(expert);
      read_bytes_log_.push_back(bytes);
      if (blocked_) {
        ++waiting_;
        changed_.notify_all();
        changed_.wait(lock, [this] { return !blocked_; });
        --waiting_;
      }
      fail = failing_.count(expert) != 0;
      stop_short = short_.count(expert) != 0;
      delay = delay_;
    }
    if (delay.count() > 0) {
      std::this_thread::sleep_for(delay);
    }
    LiteRtStatus status = kLiteRtStatusOk;
    if (fail) {
      status = kLiteRtStatusErrorFileIO;
    } else if (stop_short) {
      CopyRecord(expert, static_cast<uint8_t*>(dst), bytes / 2);
      status = kLiteRtStatusErrorFileIO;
    } else {
      CopyRecord(expert, static_cast<uint8_t*>(dst), bytes);
    }
    const uint64_t elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    std::lock_guard<std::mutex> lock(mutex_);
    counters_.io_wait_us += elapsed_us;
    if (status == kLiteRtStatusOk) {
      ++counters_.reads;
      counters_.bytes_read += bytes;
    } else {
      ++counters_.read_errors;
    }
    return status;
  }

  // The first `size` bytes of the record of `expert`.
  void CopyRecord(uint32_t expert, uint8_t* dst, size_t size) const {
    if (has_bank_) {
      std::memcpy(dst, bank_.data() + geometry_.record_offset(expert), size);
      return;
    }
    if (size == layout_.record_stride) {
      FillSyntheticExpertRecord(layout_, seed_, expert, dst);
      return;
    }
    const std::vector<uint8_t> record =
        MakeSyntheticExpertRecord(layout_, seed_, expert);
    std::memcpy(dst, record.data(), size);
  }

  // Bytes [offset, offset + size) of region 0 for a format-2 layout.
  void CopyScaleTable(uint64_t offset, uint8_t* dst, size_t size) const {
    if (has_bank_) {
      std::memcpy(dst, bank_.data() + offset, size);
      return;
    }
    std::memset(dst, 0, size);
    const uint64_t table_bytes = layout_.scale_table_bytes();
    if (offset >= table_bytes) return;
    const uint64_t copy_end = std::min<uint64_t>(offset + size, table_bytes);
    const uint32_t entry_bytes = layout_.scale_entry_bytes();
    std::vector<uint8_t> entry(entry_bytes);
    uint64_t pos = offset;
    while (pos < copy_end) {
      const uint32_t expert = static_cast<uint32_t>(pos / entry_bytes);
      const size_t in_entry = static_cast<size_t>(pos % entry_bytes);
      const size_t n = static_cast<size_t>(
          std::min<uint64_t>(copy_end - pos, entry_bytes - in_entry));
      FillSyntheticExpertScaleEntry(layout_, seed_, expert, entry.data());
      std::memcpy(dst + (pos - offset), entry.data() + in_entry, n);
      pos += n;
    }
  }

  const ExpertRecordLayout layout_;
  // Where the records are: that of `layout_`, or all that the source knows of
  // a bank that has no layout.
  const RecordGeometry geometry_;
  const uint64_t seed_ = 0;
  const std::vector<uint8_t> bank_;
  const bool has_bank_ = false;
  IoExecutor* const executor_;

  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::set<uint32_t> failing_;
  std::set<uint32_t> short_;
  std::chrono::microseconds delay_{0};
  bool blocked_ = false;
  int waiting_ = 0;
  bool direct_io_ = false;
  bool fail_scale_table_ = false;
  bool validate_scales_ = true;
  std::vector<uint32_t> read_log_;
  std::vector<uint32_t> read_bytes_log_;
  StreamCounters counters_;
};

}  // namespace weight_loader::streaming::stream_testing

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_FAKE_EXPERT_RECORD_SOURCE_H_
