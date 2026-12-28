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

#include "weight_loader/streaming/async_expert_bank_reader.h"

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/direct_io_file.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/scale_validation.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {
namespace {

class FileExpertRecordSource : public ExpertRecordSource {
 public:
  FileExpertRecordSource(std::unique_ptr<DirectIoFile> file,
                         uint64_t bank_offset, const ExpertRecordLayout& layout,
                         const FileSourceOptions& options)
      : file_(std::move(file)),
        bank_offset_(bank_offset),
        layout_(layout),
        geometry_(RecordGeometryOf(layout)),
        has_layout_(true),
        executor_(options.executor),
        validate_scales_(options.validate_scales) {}

  // The source of a bank that has a geometry and no layout: its records are
  // read as they are, and nothing is checked of what they hold.
  FileExpertRecordSource(std::unique_ptr<DirectIoFile> file,
                         uint64_t bank_offset, const RecordGeometry& geometry,
                         const FileSourceOptions& options)
      : file_(std::move(file)),
        bank_offset_(bank_offset),
        layout_(PlaceholderLayoutOf(geometry)),
        geometry_(geometry),
        has_layout_(false),
        executor_(options.executor),
        validate_scales_(false) {}

  const ExpertRecordLayout& layout() const override { return layout_; }

  RecordGeometry geometry() const override { return geometry_; }

  bool direct_io() const override { return file_->direct_io(); }

  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override {
    return Read(expert, dst, layout_.record_stride, /*observer=*/nullptr);
  }

  LiteRtStatus ReadRecordObserved(uint32_t expert, void* dst,
                                  ReadObserver* observer) override {
    return Read(expert, dst, layout_.record_stride, observer);
  }

  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override {
    ReadRecordPrefixAsync(expert, dst, layout_.record_stride, std::move(done));
  }

  LiteRtStatus ReadRecordPrefix(uint32_t expert, void* dst, uint32_t bytes,
                                ReadObserver* observer) override {
    return Read(expert, dst, bytes, observer);
  }

  void ReadRecordPrefixAsync(uint32_t expert, void* dst, uint32_t bytes,
                             std::function<void(LiteRtStatus)> done) override {
    if (executor_ == nullptr) {
      done(Read(expert, dst, bytes, /*observer=*/nullptr));
      return;
    }
    executor_->Submit(
        [this, expert, dst, bytes, done = std::move(done)](bool cancelled) {
          done(cancelled ? kLiteRtStatusCancelled
                         : Read(expert, dst, bytes, /*observer=*/nullptr));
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
    const auto start = std::chrono::steady_clock::now();
    OsReadStats stats;
    LiteRtStatus status =
        file_->ReadAt(bank_offset_ + offset, dst, size, &stats);
    if (status == kLiteRtStatusErrorInvalidArgument) {
      return status;
    }
    if (status != kLiteRtStatusOk) {
      status = kLiteRtStatusErrorFileIO;
    }
    if (status == kLiteRtStatusOk && validate_scales_) {
      const uint64_t table_bytes = layout_.scale_table_bytes();
      if (offset < table_bytes) {
        const uint64_t overlap_end =
            std::min<uint64_t>(offset + size, table_bytes);
        // Binary16 entries start on even byte offsets within [0, table_bytes).
        // Under buffered reads at odd offsets, inspect only complete 2-byte
        // aligned entries wholly inside [offset, overlap_end).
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
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start);
    io_wait_us_.fetch_add(static_cast<uint64_t>(elapsed.count()),
                          std::memory_order_relaxed);
    os_read_syscalls_.fetch_add(stats.syscalls, std::memory_order_relaxed);
    short_reads_.fetch_add(stats.short_reads, std::memory_order_relaxed);
    if (status == kLiteRtStatusOk) {
      // Scale-table reads count bytes_read (not record reads_), matching
      // IoUringExpertRecordSource.
      bytes_read_.fetch_add(size, std::memory_order_relaxed);
    } else {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    return status;
  }

  LiteRtStatus ReadRegionZero(uint64_t offset, void* dst,
                              size_t size) override {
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
    const auto start = std::chrono::steady_clock::now();
    OsReadStats stats;
    LiteRtStatus status =
        file_->ReadAt(bank_offset_ + offset, dst, size, &stats);
    if (status == kLiteRtStatusErrorInvalidArgument) {
      return status;
    }
    if (status != kLiteRtStatusOk) {
      status = kLiteRtStatusErrorFileIO;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start);
    io_wait_us_.fetch_add(static_cast<uint64_t>(elapsed.count()),
                          std::memory_order_relaxed);
    os_read_syscalls_.fetch_add(stats.syscalls, std::memory_order_relaxed);
    short_reads_.fetch_add(stats.short_reads, std::memory_order_relaxed);
    if (status == kLiteRtStatusOk) {
      // As with the scale table: the bytes count, and no record was read.
      bytes_read_.fetch_add(size, std::memory_order_relaxed);
    } else {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    return status;
  }

  StreamCounters counters() const override {
    StreamCounters counters;
    counters.reads = reads_.load(std::memory_order_relaxed);
    counters.bytes_read = bytes_read_.load(std::memory_order_relaxed);
    counters.read_errors = read_errors_.load(std::memory_order_relaxed);
    counters.io_wait_us = io_wait_us_.load(std::memory_order_relaxed);
    counters.os_read_syscalls =
        os_read_syscalls_.load(std::memory_order_relaxed);
    counters.short_reads = short_reads_.load(std::memory_order_relaxed);
    return counters;
  }

 private:
  // Reads the first `bytes` of the record of `expert` into `dst`, reporting to
  // `observer` if there is one: ReadRecordPrefix(), and ReadRecord() when
  // `bytes` is the record. The scales of a record are part of its payload, so
  // a prefix has them to check.
  LiteRtStatus Read(uint32_t expert, void* dst, uint32_t bytes,
                    ReadObserver* observer) {
    if (expert >= layout_.num_experts || dst == nullptr ||
        reinterpret_cast<uintptr_t>(dst) % layout_.record_alignment != 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (bytes < geometry_.read_bytes || bytes > geometry_.record_stride ||
        (file_->direct_io() && bytes % kDirectIoBlockSize != 0)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const auto start = std::chrono::steady_clock::now();
    OsReadStats stats;
    if (observer != nullptr) {
      observer->OnStorageReadBegin();
    }
    LiteRtStatus status =
        file_->ReadAt(bank_offset_ + geometry_.record_offset(expert), dst,
                      bytes, &stats);
    if (status != kLiteRtStatusOk) {
      // Whatever the file reported, the caller has no record.
      status = kLiteRtStatusErrorFileIO;
    }
    if (observer != nullptr) {
      observer->OnStorageReadEnd(stats, status);
    }
    if (status == kLiteRtStatusOk && has_layout_ && validate_scales_ &&
        !layout_.resident_scales()) {
      if (observer != nullptr) {
        observer->OnValidateScalesBegin();
      }
      const uint8_t* record = static_cast<const uint8_t*>(dst);
      const bool finite = ScalesAreFinite(record + layout_.gate_scale_offset,
                                          layout_.ffw_dim) &&
                          ScalesAreFinite(record + layout_.down_scale_offset,
                                          layout_.latent_dim);
      if (observer != nullptr) {
        observer->OnValidateScalesEnd(finite);
      }
      if (!finite) {
        status = kLiteRtStatusErrorFileIO;
      }
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start);
    io_wait_us_.fetch_add(static_cast<uint64_t>(elapsed.count()),
                          std::memory_order_relaxed);
    os_read_syscalls_.fetch_add(stats.syscalls, std::memory_order_relaxed);
    short_reads_.fetch_add(stats.short_reads, std::memory_order_relaxed);
    if (status == kLiteRtStatusOk) {
      reads_.fetch_add(1, std::memory_order_relaxed);
      bytes_read_.fetch_add(bytes, std::memory_order_relaxed);
    } else {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    return status;
  }

  const std::unique_ptr<DirectIoFile> file_;
  const uint64_t bank_offset_;
  const ExpertRecordLayout layout_;
  // Where the records are: that of `layout_`, or all that the source knows of
  // a bank that has no layout.
  const RecordGeometry geometry_;
  const bool has_layout_;
  IoExecutor* const executor_;
  const bool validate_scales_;
  std::atomic<uint64_t> reads_{0};
  std::atomic<uint64_t> bytes_read_{0};
  std::atomic<uint64_t> read_errors_{0};
  std::atomic<uint64_t> io_wait_us_{0};
  std::atomic<uint64_t> os_read_syscalls_{0};
  std::atomic<uint64_t> short_reads_{0};
};

// Opens the file of the bank at `range`, which is known to have the bytes
// that its layout or geometry asks for.
litert::Expected<std::unique_ptr<DirectIoFile>> OpenBankFile(
    const WeightFileRange& range, DirectIoMode direct_io) {
  if (range.offset > std::numeric_limits<uint64_t>::max() - range.length) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "expert records: the bank ends beyond 2^64");
  }
  auto file = DirectIoFile::Open(range, direct_io);
  if (!file.HasValue()) {
    return file.Error();
  }
  if ((*file)->size() < range.offset + range.length) {
    return litert::Unexpected(
        kLiteRtStatusErrorFileIO,
        absl::StrCat("expert records: the file has ", (*file)->size(),
                     " bytes, the bank needs ", range.offset + range.length,
                     " (truncated bank)"));
  }
  return file;
}

}  // namespace

litert::Expected<std::unique_ptr<ExpertRecordSource>> OpenFileRecordSource(
    const WeightFileRange& range, const RecordGeometry& geometry,
    const FileSourceOptions& options) {
  std::string geometry_error;
  if (ValidateRecordGeometry(geometry, range.length, &geometry_error) !=
      kLiteRtStatusOk) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              geometry_error);
  }
  // A zero length would have skipped the length check above.
  if (range.length != geometry.bank_bytes()) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("record geometry: the bank has ", range.length,
                     " bytes, expected bank_bytes() = ",
                     geometry.bank_bytes()));
  }
  auto file = OpenBankFile(range, options.direct_io);
  if (!file.HasValue()) {
    return file.Error();
  }
  return std::unique_ptr<ExpertRecordSource>(
      std::make_unique<FileExpertRecordSource>(std::move(*file), range.offset,
                                               geometry, options));
}

litert::Expected<std::unique_ptr<ExpertRecordSource>>
OpenFileExpertRecordSource(const WeightFileRange& range,
                           const ExpertRecordLayout& layout,
                           const FileSourceOptions& options) {
  std::string layout_error;
  if (ValidateExpertRecordLayout(layout, range.length, &layout_error) !=
      kLiteRtStatusOk) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument, layout_error);
  }
  // A zero length would have skipped the length check above.
  if (range.length != layout.bank_bytes()) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("expert records: the bank has ", range.length,
                     " bytes, expected bank_bytes() = ", layout.bank_bytes()));
  }
  auto file = OpenBankFile(range, options.direct_io);
  if (!file.HasValue()) {
    return file.Error();
  }
  return std::unique_ptr<ExpertRecordSource>(
      std::make_unique<FileExpertRecordSource>(std::move(*file), range.offset,
                                               layout, options));
}

}  // namespace weight_loader::streaming
