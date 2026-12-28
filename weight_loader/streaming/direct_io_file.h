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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_DIRECT_IO_FILE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_DIRECT_IO_FILE_H_

#include <condition_variable>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {

// The block size that direct I/O is done in: offsets in the file, sizes and
// memory addresses of a direct read are multiples of it.
inline constexpr size_t kDirectIoBlockSize = 4096;

// A file opened for positional reads, with direct I/O where it can be had.
//
// The file is named by a WeightFileRange, which a weight loader hands out
// together with a descriptor or handle that it keeps for itself. This class
// never reads through that descriptor or handle and never changes its state:
// it opens its own, by reopening the path or the file behind the descriptor,
// so that it can ask for direct I/O without touching anyone else's reads.
//
// Direct I/O bypasses the page cache of the operating system: a record that
// is read once into the memory of a device is not kept a second time in host
// memory.
//
//   Linux, Android  O_DIRECT on a file reopened by its path, or through
//                   /proc/self/fd when only a descriptor is known. One read
//                   is tried when the file is opened: file systems that
//                   accept the flag and then fail the read exist.
//   macOS, iOS      F_NOCACHE on a file reopened by its path (F_GETPATH when
//                   only a descriptor is known).
//   Windows         FILE_FLAG_NO_BUFFERING on a handle from ReOpenFile, or
//                   from CreateFileW when only a path is known.
//
// Without direct I/O the reads are buffered positional reads on a descriptor
// or handle of the same kind.
//
// Thread-safe: any number of threads may read at once.
class DirectIoFile {
 public:
  // Opens the file that `range` names. Only the file fields of `range` (path,
  // fd, os_file_handle) and its offset are used: direct I/O is tried only if
  // `range.offset` is a multiple of kDirectIoBlockSize, since the reads of a
  // bank are at multiples of the record stride from it.
  //
  //   kAuto      direct I/O if the offset, the platform and the file system
  //              allow, else buffered reads.
  //   kRequired  kLiteRtStatusErrorFileIO if direct I/O cannot be had.
  //   kOff       buffered reads.
  //
  // Returns kLiteRtStatusErrorFileIO if the file cannot be opened, and
  // kLiteRtStatusErrorInvalidArgument if `range` names no file.
  static litert::Expected<std::unique_ptr<DirectIoFile>> Open(
      const WeightFileRange& range, DirectIoMode mode);

  virtual ~DirectIoFile() = default;

  // Whether reads bypass the page cache.
  virtual bool direct_io() const = 0;

  // The size of the file when it was opened, bytes.
  virtual uint64_t size() const = 0;

  // The underlying POSIX file descriptor, or -1 on platforms without one.
  virtual int native_fd() const { return -1; }

  // Reads exactly `size` bytes at `offset` of the file into `dst`.
  //   kLiteRtStatusOk                    all `size` bytes are at `dst`.
  //   kLiteRtStatusErrorFileIO           the file ended before `size` bytes,
  //                                      or the read failed. `dst` may have
  //                                      been written in part.
  //   kLiteRtStatusErrorInvalidArgument  null `dst`; or, with direct I/O,
  //                                      `offset`, `size` or `dst` is not a
  //                                      multiple of kDirectIoBlockSize.
  // `stats`, if not null, is set to what the read took of the operating
  // system, whatever the status: zeros if nothing was read.
  virtual LiteRtStatus ReadAt(uint64_t offset, void* dst, size_t size,
                              OsReadStats* stats) = 0;

  // The same read for a caller that does not want its statistics.
  LiteRtStatus ReadAt(uint64_t offset, void* dst, size_t size) {
    return ReadAt(offset, dst, size, nullptr);
  }
};

namespace direct_io_internal {

// What one read call of the operating system returns, besides a number of
// bytes: see ReadFully().
inline constexpr int64_t kReadFailed = -1;
// The call was interrupted before it read anything (EINTR): the same request
// is made again.
inline constexpr int64_t kReadInterrupted = -2;

// Reads exactly `size` bytes at `offset` into `dst`; false if the file ends
// before that or a call fails. `read_some(offset, dst, n)` makes ONE read call
// to the operating system for `n` bytes and returns the number of bytes read
// (1 to n), 0 at the end of the file, kReadFailed or kReadInterrupted. No
// call asks for more than `max_chunk` bytes.
//
// `stats`, if not null, is set to the calls that were made, also when the
// read fails:
//
//   one read_some() returns    syscalls  short_reads  then
//   n, all that was asked      +1                     the next chunk, or done
//   fewer bytes, but some      +1        +1           the rest is asked
//   kReadInterrupted           +1                     the same is asked again
//   0 or kReadFailed           +1                     the read fails
//
// A read of no bytes succeeds without a call. Here rather than in the .cc
// file so that the accounting is tested on every platform.
template <typename ReadSome>
bool ReadFully(ReadSome&& read_some, uint64_t offset, void* dst, size_t size,
               size_t max_chunk, OsReadStats* stats) {
  OsReadStats made;
  char* out = static_cast<char*>(dst);
  bool ok = true;
  while (size > 0) {
    const size_t asked = size < max_chunk ? size : max_chunk;
    const int64_t read = read_some(offset, static_cast<void*>(out), asked);
    ++made.syscalls;
    if (read == kReadInterrupted) {
      continue;
    }
    if (read <= 0 || static_cast<uint64_t>(read) > asked) {
      // An error, the end of the file before all of the bytes, or a count
      // that no read call returns.
      ok = false;
      break;
    }
    const size_t got = static_cast<size_t>(read);
    if (got < asked) {
      ++made.short_reads;
    }
    out += got;
    offset += got;
    size -= got;
  }
  if (stats != nullptr) {
    *stats = made;
  }
  return ok;
}

// The handles of one file, for readers that each need a handle to themselves
// while they read: a platform whose handles do one read at a time (Windows)
// gives every reading thread its own. Here rather than in the .cc file so
// that it is tested on every platform.
//
// The pool starts with one handle and opens another when a thread asks while
// every handle is taken. Once no more can be opened, a thread waits for a
// handle to be returned: no two threads ever hold the same handle.
//
// Thread-safe, but for handles(), which is for the owner when no thread reads.
template <typename Handle>
class ExclusiveHandlePool {
 public:
  // Opens one more handle to the file; false if that cannot be done. Called
  // from the thread that needs the handle, without the lock of the pool, and
  // by several threads at once.
  using OpenAnother = std::function<bool(Handle* handle)>;

  ExclusiveHandlePool(Handle first, OpenAnother open_another)
      : open_another_(std::move(open_another)) {
    handles_.push_back(first);
    idle_.push_back(first);
  }
  ExclusiveHandlePool(const ExclusiveHandlePool&) = delete;
  ExclusiveHandlePool& operator=(const ExclusiveHandlePool&) = delete;

  // A handle that no other thread holds, until it is given to Release().
  Handle Acquire() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      if (!idle_.empty()) {
        const Handle handle = idle_.back();
        idle_.pop_back();
        return handle;
      }
      if (!can_open_) {
        // Every handle is with a reader, and each of them returns its own.
        released_.wait(lock);
        continue;
      }
      // Opening takes time: not under the lock.
      lock.unlock();
      Handle handle{};
      const bool opened = open_another_(&handle);
      lock.lock();
      if (opened) {
        handles_.push_back(handle);
        return handle;
      }
      can_open_ = false;
    }
  }

  void Release(Handle handle) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      idle_.push_back(handle);
    }
    released_.notify_one();
  }

  // Every handle of the pool, the first one included: for the owner to close
  // them when no thread uses the pool any more.
  const std::vector<Handle>& handles() const { return handles_; }

 private:
  const OpenAnother open_another_;
  std::mutex mutex_;
  std::condition_variable released_;
  std::vector<Handle> handles_;  // Guarded by mutex_.
  std::vector<Handle> idle_;     // Guarded by mutex_.
  bool can_open_ = true;         // Guarded by mutex_.
};

}  // namespace direct_io_internal

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_DIRECT_IO_FILE_H_
