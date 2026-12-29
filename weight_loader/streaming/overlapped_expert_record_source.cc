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

#include "weight_loader/streaming/overlapped_expert_record_source.h"

#if defined(_WIN32)
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/async_expert_bank_reader.h"
#include "weight_loader/streaming/direct_io_file.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {
#if defined(_WIN32)
namespace {

using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
using Clock = std::chrono::steady_clock;
using Callback = std::function<void(LiteRtStatus)>;

// An independent handle: neither the loader nor the blocking reader may be
// associated with this source's completion port.
HANDLE OpenHandle(const WeightFileRange& range, bool direct) {
  constexpr DWORD kShare =
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
  const DWORD flags = direct ? FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED
                             : FILE_FLAG_OVERLAPPED;
  if (range.os_file_handle != nullptr) {
    return ReOpenFile(range.os_file_handle, GENERIC_READ, kShare, flags);
  }
  const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                       range.path, -1, nullptr, 0);
  if (size <= 0) {
    return INVALID_HANDLE_VALUE;
  }
  std::wstring path(size, L'\0');
  if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, range.path, -1,
                           path.data(), size)) {
    return INVALID_HANDLE_VALUE;
  }
  return CreateFileW(path.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING,
                     FILE_ATTRIBUTE_NORMAL | flags, nullptr);
}

class OverlappedRecordSource final : public ExpertRecordSource {
 public:
  OverlappedRecordSource(Handle file, Handle port, uint64_t offset,
                         std::unique_ptr<ExpertRecordSource> blocking,
                         uint32_t depth)
      : file_(std::move(file)),
        port_(std::move(port)),
        bank_offset_(offset),
        blocking_(std::move(blocking)),
        slots_(std::clamp<uint32_t>(depth, 1, 512)) {
    free_.reserve(slots_.size());
    for (Slot& slot : slots_) {
      free_.push_back(&slot);
    }
  }

  ~OverlappedRecordSource() override {
    // A completed read can re-enter the source. Refuse new work, but finish
    // all outstanding writes into caller memory before returning.
    {
      absl::MutexLock lock(mutex_);
      stopping_ = true;
    }
    while (in_flight() != 0) {
      Poll(/*drain=*/true);
    }
  }

  const ExpertRecordLayout& layout() const override {
    return blocking_->layout();
  }
  RecordGeometry geometry() const override { return blocking_->geometry(); }
  bool direct_io() const override { return blocking_->direct_io(); }
  bool is_polling() const override { return true; }
  size_t in_flight() const override {
    return in_flight_.load(std::memory_order_acquire);
  }

  LiteRtStatus ReadRecord(uint32_t record, void* dst) override {
    return blocking_->ReadRecord(record, dst);
  }
  LiteRtStatus ReadRecordObserved(uint32_t record, void* dst,
                                  ReadObserver* observer) override {
    return blocking_->ReadRecordObserved(record, dst, observer);
  }
  LiteRtStatus ReadRecordPrefix(uint32_t record, void* dst, uint32_t bytes,
                                ReadObserver* observer) override {
    return blocking_->ReadRecordPrefix(record, dst, bytes, observer);
  }
  LiteRtStatus ReadRegionZero(uint64_t offset, void* dst,
                              size_t size) override {
    return blocking_->ReadRegionZero(offset, dst, size);
  }

  void ReadRecordAsync(uint32_t record, void* dst, Callback done) override {
    ReadRecordPrefixAsync(record, dst, geometry().record_stride,
                          std::move(done));
  }

  void ReadRecordPrefixAsync(uint32_t record, void* dst, uint32_t bytes,
                             Callback done) override {
    const RecordGeometry g = geometry();
    if (record >= g.num_records || dst == nullptr ||
        reinterpret_cast<uintptr_t>(dst) % g.record_alignment != 0 ||
        bytes < g.read_bytes || bytes > g.record_stride ||
        (direct_io() && bytes % kDirectIoBlockSize != 0)) {
      if (done) {
        done(kLiteRtStatusErrorInvalidArgument);
      }
      return;
    }
    {
      absl::MutexLock lock(mutex_);
      if (!stopping_) {
        pending_.push_back({bank_offset_ + g.record_offset(record), dst, bytes,
                            Clock::now(), std::move(done)});
        in_flight_.fetch_add(1, std::memory_order_release);
        return;
      }
    }
    if (done) {
      done(kLiteRtStatusCancelled);
    }
  }

  size_t PollCompletions() override { return Poll(/*drain=*/false); }

  StreamCounters counters() const override {
    auto total = blocking_->counters();
    absl::MutexLock lock(mutex_);
    total.reads += async_.reads;
    total.bytes_read += async_.bytes_read;
    total.read_errors += async_.read_errors;
    total.io_wait_us += async_.io_wait_us;
    total.os_read_syscalls += async_.os_read_syscalls;
    total.short_reads += async_.short_reads;
    return total;
  }

 private:
  struct Request {
    uint64_t offset;
    void* dst;
    uint32_t bytes;
    Clock::time_point start;
    Callback done;
  };

  // The port returns the exact OVERLAPPED pointer passed to ReadFile. Each
  // slot has a stable address until its completion is dequeued.
  struct Slot : OVERLAPPED {
    Request request;
  };

  struct Completion {
    Callback done;
    LiteRtStatus status;
  };

  void FinishLocked(Slot* slot, bool ok, DWORD received,
                    std::vector<Completion>* ready)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    Request& request = slot->request;
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
        Clock::now() - request.start);
    async_.io_wait_us += static_cast<uint64_t>(elapsed.count());
    if (received > 0 && received < request.bytes) {
      ++async_.short_reads;
    }
    LiteRtStatus status = kLiteRtStatusErrorFileIO;
    if (ok && received == request.bytes) {
      ++async_.reads;
      async_.bytes_read += received;
      status = kLiteRtStatusOk;
    } else {
      ++async_.read_errors;
    }
    ready->push_back({std::move(request.done), status});
    free_.push_back(slot);
  }

  size_t Poll(bool drain) {
    std::vector<Completion> ready;
    {
      absl::MutexLock lock(mutex_);
      if (stopping_ && !drain) {
        return 0;
      }
      while (!pending_.empty() && !free_.empty()) {
        Slot* slot = free_.back();
        free_.pop_back();
        slot->request = std::move(pending_.front());
        pending_.pop_front();
        const Request& request = slot->request;
        static_cast<OVERLAPPED&>(*slot) = {};
        slot->Offset = static_cast<DWORD>(request.offset);
        slot->OffsetHigh = static_cast<DWORD>(request.offset >> 32);
        ++async_.os_read_syscalls;
        // Even synchronous success posts a packet. Only an immediate error
        // other than ERROR_IO_PENDING completes without a packet.
        if (!ReadFile(file_.get(), request.dst, request.bytes, nullptr, slot) &&
            GetLastError() != ERROR_IO_PENDING) {
          FinishLocked(slot, false, 0, &ready);
        }
      }
      while (free_.size() < slots_.size()) {
        DWORD received = 0;
        ULONG_PTR key = 0;
        OVERLAPPED* op = nullptr;
        const DWORD timeout = drain && ready.empty() ? INFINITE : 0;
        const BOOL ok = GetQueuedCompletionStatus(port_.get(), &received, &key,
                                                   &op, timeout);
        if (!op) {
          break;  // No packet ready. A failed read still supplies its op.
        }
        FinishLocked(static_cast<Slot*>(op), ok != FALSE, received, &ready);
      }
    }
    size_t callbacks = 0;
    for (auto& completion : ready) {
      if (completion.done) {
        completion.done(completion.status);
        ++callbacks;
      }
      in_flight_.fetch_sub(1, std::memory_order_release);
    }
    return callbacks;
  }

  const Handle file_;
  const Handle port_;
  const uint64_t bank_offset_;
  const std::unique_ptr<ExpertRecordSource> blocking_;
  std::atomic<size_t> in_flight_{0};
  mutable absl::Mutex mutex_;
  bool stopping_ ABSL_GUARDED_BY(mutex_) = false;
  std::vector<Slot> slots_ ABSL_GUARDED_BY(mutex_);
  std::vector<Slot*> free_ ABSL_GUARDED_BY(mutex_);
  std::deque<Request> pending_ ABSL_GUARDED_BY(mutex_);
  StreamCounters async_ ABSL_GUARDED_BY(mutex_);
};

litert::Expected<std::unique_ptr<ExpertRecordSource>> OpenSource(
    WeightFileRange range, const RecordGeometry& geometry, bool direct,
    uint32_t queue_depth) {
  HANDLE raw = OpenHandle(range, direct);
  if (raw == INVALID_HANDLE_VALUE) {
    return litert::Unexpected(kLiteRtStatusErrorFileIO,
                              "Cannot open weight file for overlapped reads");
  }
  Handle file(raw, CloseHandle);
  // Reopen this very file for blocking reads and the direct I/O probe. A
  // separate handle keeps their completions off the async port.
  range.os_file_handle = file.get();
  range.path = "";
  FileSourceOptions options;
  options.direct_io = direct ? DirectIoMode::kRequired : DirectIoMode::kOff;
  auto blocking = OpenFileRecordSource(range, geometry, options);
  if (!blocking.HasValue()) {
    return blocking.Error();
  }
  Handle port(CreateIoCompletionPort(file.get(), nullptr, 0, 0), CloseHandle);
  if (!port) {
    return litert::Unexpected(kLiteRtStatusErrorFileIO,
                              "Cannot create an I/O completion port");
  }
  return std::unique_ptr<ExpertRecordSource>(
      std::make_unique<OverlappedRecordSource>(
          std::move(file), std::move(port), range.offset, std::move(*blocking),
          queue_depth));
}

}  // namespace

litert::Expected<std::unique_ptr<ExpertRecordSource>>
OpenOverlappedRecordSource(const WeightFileRange& range,
                           const RecordGeometry& geometry,
                           const FileSourceOptions& options,
                           uint32_t queue_depth) {
  std::string error;
  if (ValidateRecordGeometry(geometry, range.length, &error) !=
      kLiteRtStatusOk) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument, error);
  }
  if (range.length == 0 ||
      range.offset > std::numeric_limits<uint64_t>::max() - range.length ||
      (!range.os_file_handle && (!range.path || !range.path[0]))) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "Invalid file range for overlapped reads");
  }
  if (options.direct_io != DirectIoMode::kOff &&
      range.offset % kDirectIoBlockSize == 0) {
    auto result = OpenSource(range, geometry, /*direct=*/true, queue_depth);
    if (result.HasValue() || options.direct_io == DirectIoMode::kRequired) {
      return result;
    }
  } else if (options.direct_io == DirectIoMode::kRequired) {
    return litert::Unexpected(kLiteRtStatusErrorFileIO,
                              "Direct I/O requires an aligned bank");
  }
  return OpenSource(range, geometry, /*direct=*/false, queue_depth);
}

#else  // !defined(_WIN32)

litert::Expected<std::unique_ptr<ExpertRecordSource>>
OpenOverlappedRecordSource(const WeightFileRange& /*range*/,
                           const RecordGeometry& /*geometry*/,
                           const FileSourceOptions& /*options*/,
                           uint32_t /*queue_depth*/) {
  return litert::Unexpected(kLiteRtStatusErrorUnsupported,
                            "Overlapped record reads require Windows");
}

#endif  // defined(_WIN32)
}  // namespace weight_loader::streaming
