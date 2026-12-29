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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_RECORD_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_RECORD_SOURCE_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>

#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"

namespace weight_loader::streaming {

class IoExecutor;

// What a source has read since it was created.
struct StreamCounters {
  uint64_t reads = 0;        // records read successfully
  uint64_t bytes_read = 0;   // the bytes that those reads asked for
  uint64_t read_errors = 0;  // reads that failed
  uint64_t io_wait_us = 0;   // time spent in reads, microseconds
  // Read calls made to the operating system, by every read that reached the
  // file: also by the reads that failed. 0 for a source that reads no file.
  uint64_t os_read_syscalls = 0;
  // Those of the calls that returned some bytes, but fewer than asked.
  uint64_t short_reads = 0;
};

// What one read from a file took at the level of the operating system.
struct OsReadStats {
  // Read calls (pread, ReadFile), every one of them: also a call that was
  // interrupted and repeated, that failed, or that met the end of the file.
  uint32_t syscalls = 0;
  // Calls that returned some bytes, but fewer than asked.
  uint32_t short_reads = 0;
};

// Follows one record read through its phases. The source calls it on the
// thread that reads; every Begin is followed by its End before
// ReadRecordObserved() returns.
class ReadObserver {
 public:
  virtual ~ReadObserver() = default;

  // Around the read from storage. `status` is kLiteRtStatusOk if all of the
  // record was read and kLiteRtStatusErrorFileIO if not; `stats` is filled
  // either way.
  virtual void OnStorageReadBegin() = 0;
  virtual void OnStorageReadEnd(const OsReadStats& stats,
                                LiteRtStatus status) = 0;

  // Around the check of the record's scales. Not called by a source that
  // does not check them, nor after a read from storage that failed.
  virtual void OnValidateScalesBegin() = 0;
  virtual void OnValidateScalesEnd(bool finite) = 0;
};

// Where the records of a bank are and how much of a record a read takes: all
// that a source needs to know of a bank. Every layout of records has one
// (RecordGeometryOf() for expert_record_layout.h,
// LutMoeRecordLayout::geometry() for lut_moe_record_layout.h), so one source
// reads the banks of every layout.
struct RecordGeometry {
  // The byte of the bank where record 0 starts. The bytes before it (region
  // 0) are not records: a table of scales, a header.
  uint64_t base_offset = 0;
  // Bytes from one record to the next: a multiple of `record_alignment`.
  uint32_t record_stride = 0;
  // A power-of-two multiple of 4096. Records are read into memory that is
  // aligned to it.
  uint32_t record_alignment = kMinRecordAlignment;
  uint32_t num_records = 0;
  // The bytes at the start of a record that a read has to take: the least
  // that the read of a prefix may ask for. At most `record_stride`.
  uint32_t read_bytes = 0;

  // The byte of the bank where `record` starts.
  uint64_t record_offset(uint32_t record) const {
    return base_offset + uint64_t{record} * record_stride;
  }
  // Bytes of the bank: region 0 and the records.
  uint64_t bank_bytes() const { return record_offset(num_records); }
};

// The geometry of a bank of the windowed MoE op: a read takes at least the
// payload of a record.
inline RecordGeometry RecordGeometryOf(const ExpertRecordLayout& layout) {
  RecordGeometry geometry;
  geometry.base_offset = layout.weights_base_offset();
  geometry.record_stride = layout.record_stride;
  geometry.record_alignment = layout.record_alignment;
  geometry.num_records = layout.num_experts;
  geometry.read_bytes = layout.payload_bytes();
  return geometry;
}

// Checks a geometry:
//   - num_records is positive and fits int32;
//   - record_alignment is a power-of-two multiple of 4096, record_stride a
//     positive multiple of it, and base_offset a multiple of it;
//   - read_bytes is positive and at most record_stride;
//   - bank_length, unless it is 0 (unknown), equals bank_bytes().
// Returns kLiteRtStatusErrorInvalidArgument and sets `*error` (if given) to
// what is wrong.
inline LiteRtStatus ValidateRecordGeometry(const RecordGeometry& geometry,
                                           uint64_t bank_length,
                                           std::string* error) {
  const auto fail = [error](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return kLiteRtStatusErrorInvalidArgument;
  };
  if (geometry.num_records == 0 ||
      geometry.num_records >
          static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return fail("record geometry: num_records must be positive and fit int32");
  }
  if (!IsValidRecordAlignment(geometry.record_alignment)) {
    return fail(
        "record geometry: record_alignment must be a power-of-two multiple "
        "of 4096, got " +
        std::to_string(geometry.record_alignment));
  }
  if (geometry.record_stride == 0 ||
      geometry.record_stride % geometry.record_alignment != 0) {
    return fail("record geometry: record_stride " +
                std::to_string(geometry.record_stride) +
                " must be a positive multiple of record_alignment " +
                std::to_string(geometry.record_alignment));
  }
  if (geometry.base_offset % geometry.record_alignment != 0) {
    return fail("record geometry: base_offset " +
                std::to_string(geometry.base_offset) +
                " must be a multiple of record_alignment " +
                std::to_string(geometry.record_alignment));
  }
  if (geometry.read_bytes == 0 ||
      geometry.read_bytes > geometry.record_stride) {
    return fail("record geometry: read_bytes " +
                std::to_string(geometry.read_bytes) +
                " must be positive and at most record_stride " +
                std::to_string(geometry.record_stride));
  }
  if (geometry.base_offset > std::numeric_limits<uint64_t>::max() -
                                 uint64_t{geometry.num_records} *
                                     geometry.record_stride) {
    return fail("record geometry: the bank ends beyond 2^64");
  }
  if (bank_length != 0 && bank_length != geometry.bank_bytes()) {
    return fail("record geometry: the bank has " + std::to_string(bank_length) +
                " bytes, expected base_offset " +
                std::to_string(geometry.base_offset) +
                " + num_records * record_stride = " +
                std::to_string(geometry.bank_bytes()));
  }
  return kLiteRtStatusOk;
}

// The layout that a source opened by geometry reports: the number of records,
// the stride and the alignment of the geometry, and no field of the windowed
// MoE op. It is not a valid ExpertRecordLayout, and stands for none.
inline ExpertRecordLayout PlaceholderLayoutOf(const RecordGeometry& geometry) {
  ExpertRecordLayout layout;
  layout.num_experts = geometry.num_records;
  layout.record_stride = geometry.record_stride;
  layout.record_alignment = geometry.record_alignment;
  return layout;
}

// Reads the records of one bank of experts, one record at a time. A backend
// keeps the few records it needs resident and asks the source for a record
// when the model starts to want it.
//
// Thread-safe: any number of threads may read at once.
class ExpertRecordSource {
 public:
  virtual ~ExpertRecordSource() = default;

  // The layout of the bank's records. A source that was opened by geometry
  // (a bank whose records are not those of the windowed MoE op) has none: it
  // returns PlaceholderLayoutOf(geometry()).
  virtual const ExpertRecordLayout& layout() const = 0;

  // Where the bank's records are and how much of one a read takes. Records
  // are read as layout() says for a source that has a layout, and this is
  // the same in the terms that every bank has.
  virtual RecordGeometry geometry() const { return RecordGeometryOf(layout()); }

  // Whether reads bypass the page cache of the operating system.
  virtual bool direct_io() const = 0;

  // Reads the record of `expert` into `dst`: `layout().record_stride` bytes
  // at an address that is a multiple of `layout().record_alignment`. Blocks
  // until the record is read.
  //   kLiteRtStatusOk                    all of the record is at `dst`.
  //   kLiteRtStatusErrorFileIO           a short read, an I/O error, or a
  //                                      record that is not valid. `dst` may
  //                                      have been written in part: it holds
  //                                      no usable record.
  //   kLiteRtStatusErrorInvalidArgument  `expert` is not in [0, E), or `dst`
  //                                      is null or misaligned. Nothing was
  //                                      read.
  virtual LiteRtStatus ReadRecord(uint32_t expert, void* dst) = 0;

  // ReadRecord() that reports its phases to `observer`, which may be null. A
  // source with nothing to report reads as ReadRecord() does and calls
  // nothing.
  virtual LiteRtStatus ReadRecordObserved(uint32_t expert, void* dst,
                                          ReadObserver* observer) {
    static_cast<void>(observer);
    return ReadRecord(expert, dst);
  }

  // The same read on the source's executor. `done` runs exactly once with the
  // status of the read, on an executor thread: also when the read fails, and,
  // with kLiteRtStatusCancelled, when the executor shuts down before the read
  // started. `dst` must stay valid until `done` runs. A source without an
  // executor reads at once and runs `done` on the calling thread.
  virtual void ReadRecordAsync(uint32_t expert, void* dst,
                               std::function<void(LiteRtStatus)> done) = 0;

  // ReadRecordObserved() of the first `bytes` of the record: for a consumer
  // that needs the fields of a record and not its padding. `bytes` is at least
  // layout().payload_bytes() and at most layout().record_stride, and a
  // multiple of 4096 if the source reads with direct I/O; anything else is
  // kLiteRtStatusErrorInvalidArgument, and nothing is read. On success the
  // first `bytes` of the record are at `dst`, and what `dst` holds beyond them
  // is not touched. A source that cannot read less than a record reads all of
  // it, as ReadRecordObserved() does: `dst` has room for a record either way.
  virtual LiteRtStatus ReadRecordPrefix(uint32_t expert, void* dst,
                                        uint32_t bytes,
                                        ReadObserver* observer) {
    static_cast<void>(bytes);
    return ReadRecordObserved(expert, dst, observer);
  }

  // ReadRecordPrefix() on the source's executor, as ReadRecordAsync() is
  // ReadRecord() on it.
  virtual void ReadRecordPrefixAsync(uint32_t expert, void* dst,
                                     uint32_t bytes,
                                     std::function<void(LiteRtStatus)> done) {
    static_cast<void>(bytes);
    ReadRecordAsync(expert, dst, std::move(done));
  }

  // Reads bytes [offset, offset + size) of region 0 (the resident scale table
  // and its padding, [0, layout().weights_base_offset())) of a format-2 bank
  // into `dst`. Under direct I/O, `offset`, `size`, and `dst` must be 4096-byte
  // multiples. When the source validates scales, fails with
  // kLiteRtStatusErrorFileIO if any binary16 scale inside
  // [0, layout().scale_table_bytes()) of the bytes read is not finite (padding
  // beyond scale_table_bytes() is not inspected).
  // Returns kLiteRtStatusErrorUnsupported on format-1 sources or sources
  // without a scale table.
  virtual LiteRtStatus ReadScaleTable(uint64_t offset, void* dst, size_t size) {
    static_cast<void>(offset);
    static_cast<void>(dst);
    static_cast<void>(size);
    return kLiteRtStatusErrorUnsupported;
  }

  // Reads bytes [offset, offset + size) of region 0 of the bank,
  // [0, geometry().base_offset), into `dst` as they are: nothing is checked
  // of what they hold. Under direct I/O, `offset`, `size`, and `dst` must be
  // 4096-byte multiples. Returns kLiteRtStatusErrorInvalidArgument for a
  // range that is not inside region 0 or a null `dst`,
  // kLiteRtStatusErrorFileIO if the bytes cannot be read, and
  // kLiteRtStatusErrorUnsupported from a source that cannot read region 0.
  virtual LiteRtStatus ReadRegionZero(uint64_t offset, void* dst, size_t size) {
    static_cast<void>(offset);
    static_cast<void>(dst);
    static_cast<void>(size);
    return kLiteRtStatusErrorUnsupported;
  }

  // Optional hint for a contiguous destination ring so sources supporting
  // fixed-buffer registration (e.g. io_uring) can register it once. No-op by
  // default.
  virtual void HintDestinationRange(void* base, size_t bytes) {
    static_cast<void>(base);
    static_cast<void>(bytes);
  }

  // Submits queued async requests, reaps completions, and runs their `done`
  // callbacks on the calling thread. Returns how many callbacks ran.
  virtual size_t PollCompletions() { return 0; }

  // Async requests queued or submitted and not yet completed on a polling
  // source. Executor-backed sources return 0.
  virtual size_t in_flight() const { return 0; }

  // True for sources whose ReadRecord*Async() completes via PollCompletions()
  // rather than an IoExecutor thread pool.
  virtual bool is_polling() const { return false; }

  virtual StreamCounters counters() const = 0;
};

// Whether a source that reads a file bypasses the page cache.
enum class DirectIoMode {
  // Direct I/O when the file and its offsets allow, buffered reads otherwise.
  kAuto,
  // Opening the source fails if direct I/O is not available.
  kRequired,
  // Always buffered positional reads.
  kOff,
};

// How a source that reads a file is opened (async_expert_bank_reader.h).
struct FileSourceOptions {
  DirectIoMode direct_io = DirectIoMode::kAuto;
  // Runs ReadRecordAsync(). Not owned; outlives the source. Null:
  // ReadRecordAsync() completes on the calling thread.
  IoExecutor* executor = nullptr;
  // Fail the read of a record that has a scale that is not finite.
  bool validate_scales = true;
};

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_RECORD_SOURCE_H_
