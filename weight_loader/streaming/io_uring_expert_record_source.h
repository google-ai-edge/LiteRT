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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_IO_URING_EXPERT_RECORD_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_IO_URING_EXPERT_RECORD_SOURCE_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {

// Linux io_uring record source.
//
// Unlike FileExpertRecordSource (which dispatches blocking pread calls to an
// IoExecutor thread pool), ReadRecordAsync() and ReadRecordPrefixAsync() queue
// SQEs directly onto an io_uring owned by the source, and PollCompletions()
// submits queued SQEs in a single io_uring_enter syscall, reaps CQEs, and
// invokes completion callbacks on the polling thread.
//
// Blocking methods (ReadRecord, ReadRecordObserved, ReadRecordPrefix,
// ReadScaleTable, ReadRegionZero) use synchronous positional reads.
//
// Thread-safe: an internal mutex protects the SQ tail, CQ head, and request
// table; completion callbacks always execute outside the lock.
class IoUringExpertRecordSource : public ExpertRecordSource {
 public:
  struct Impl;

  explicit IoUringExpertRecordSource(std::unique_ptr<Impl> impl);
  ~IoUringExpertRecordSource() override;

  IoUringExpertRecordSource(const IoUringExpertRecordSource&) = delete;
  IoUringExpertRecordSource& operator=(const IoUringExpertRecordSource&) =
      delete;

  const ExpertRecordLayout& layout() const override;
  RecordGeometry geometry() const override;
  bool direct_io() const override;

  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override;
  LiteRtStatus ReadRecordObserved(uint32_t expert, void* dst,
                                  ReadObserver* observer) override;
  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override;
  StreamCounters counters() const override;

  // Reads the first `bytes` of `expert`'s record synchronously on the
  // underlying descriptor. `geometry().read_bytes <= bytes <=
  // geometry().record_stride`, and with direct I/O `bytes % 4096 == 0`.
  LiteRtStatus ReadRecordPrefix(uint32_t expert, void* dst, uint32_t bytes,
                                ReadObserver* observer) override;

  // Queues one SQE to read the first `bytes` of `expert`'s record. `done` runs
  // inside PollCompletions() or the destructor (or inline on invalid arguments).
  void ReadRecordPrefixAsync(uint32_t expert, void* dst, uint32_t bytes,
                             std::function<void(LiteRtStatus)> done) override;

  // Reads bytes [offset, offset + size) of region 0 (the resident scale table)
  // for v2 banks. Returns kLiteRtStatusErrorUnsupported for v1 banks.
  LiteRtStatus ReadScaleTable(uint64_t offset, void* dst, size_t size) override;

  LiteRtStatus ReadRegionZero(uint64_t offset, void* dst, size_t size) override;

  // Optional hint for the contiguous host ring buffer so the source can
  // register it via IORING_REGISTER_BUFFERS (using IORING_OP_READ_FIXED).
  // Only the first successful registration takes effect; subsequent calls are
  // ignored. Registration failures are ignored and reads fall back to
  // IORING_OP_READV. The hinted memory range MUST remain mapped (not unmapped
  // or remapped with MAP_FIXED) for the lifetime of this source.
  void HintDestinationRange(void* base, size_t bytes) override;

  // Submits queued SQEs (in one io_uring_enter), reaps completed CQEs (with a
  // 100 us IORING_ENTER_GETEVENTS safety net when in_flight() > 0), and invokes
  // their `done` callbacks. Returns the number of `done` callbacks invoked.
  size_t PollCompletions() override;

  // Number of async requests queued or submitted and not yet completed.
  size_t in_flight() const override;

  bool is_polling() const override { return true; }

 private:
  std::unique_ptr<Impl> impl_;
};

// Opens a Linux io_uring direct-I/O record source for the bank at `range`.
//
// Returns kLiteRtStatusErrorUnsupported when io_uring cannot be used (not
// Linux, no <linux/io_uring.h>, io_uring_setup / io_uring_register failure
// such as ENOSYS/EPERM/EINVAL/ENOMEM/EMFILE, or the file has no direct I/O):
// the caller should fall back to OpenFileExpertRecordSource().
//
// `queue_depth` is a hint for the SQ ring size (clamped to [8, 512] and rounded
// up to a power of two).
litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringExpertRecordSource(const WeightFileRange& range,
                              const ExpertRecordLayout& layout,
                              const FileSourceOptions& options,
                              uint32_t queue_depth = 128);

// Opens a bank by geometry alone, as OpenFileRecordSource() does, but queues
// async reads on io_uring. Supports buffered and direct files. Record bytes
// and region zero are not interpreted; options.validate_scales is ignored.
// If io_uring is unavailable, returns kLiteRtStatusErrorUnsupported so the
// caller can fall back to OpenFileRecordSource().
litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringRecordSource(const WeightFileRange& range,
                        const RecordGeometry& geometry,
                        const FileSourceOptions& options,
                        uint32_t queue_depth = 128);

namespace io_uring_internal {

// Test hooks for verifying fallback behavior, setup/enter error handling, and
// real io_uring mechanics on filesystems without O_DIRECT (such as tmpfs).
struct TestHooks {
  // If non-null, called in place of syscall(__NR_io_uring_setup, ...). Should
  // return >= 0 on success or -1 and set `*err_out` to a positive errno.
  int (*setup_fn)(uint32_t entries, void* params, int* err_out) = nullptr;
  // If non-null, called in place of syscall(__NR_io_uring_enter, ...). Should
  // return >= 0 on success or -1 and set `*err_out` to a positive errno.
  int (*enter_fn)(int ring_fd, uint32_t to_submit, uint32_t min_complete,
                  uint32_t flags, int* err_out) = nullptr;
  // If true, permits opening even when the test filesystem lacks O_DIRECT.
  bool allow_buffered_for_testing = false;
};

// Returns the exact kLiteRtStatusErrorUnsupported result produced on non-Linux
// platforms.
litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringUnsupportedStub();

// Opens an IoUringExpertRecordSource using `hooks` (for unit tests).
litert::Expected<std::unique_ptr<IoUringExpertRecordSource>>
OpenIoUringExpertRecordSourceForTesting(const WeightFileRange& range,
                                        const ExpertRecordLayout& layout,
                                        const FileSourceOptions& options,
                                        uint32_t queue_depth,
                                        const TestHooks& hooks);

// Probes whether this kernel permits io_uring_setup(). Returns true if a
// minimal ring can be created and closed; otherwise returns false and sets
// `*errno_out` (if non-null) to the errno from io_uring_setup().
bool ProbeIoUringSupport(int* errno_out);

}  // namespace io_uring_internal

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_IO_URING_EXPERT_RECORD_SOURCE_H_
