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

#include "weight_loader/streaming/direct_io_file.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif  // defined(_WIN32)

#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {
namespace {

bool IsBlockMultiple(uint64_t value) { return value % kDirectIoBlockSize == 0; }

// Whether `offset`, `size` and `dst` are what a direct read needs.
bool IsDirectRead(uint64_t offset, const void* dst, size_t size) {
  return IsBlockMultiple(offset) && IsBlockMultiple(size) &&
         IsBlockMultiple(reinterpret_cast<uintptr_t>(dst));
}

// One block of memory aligned for a direct read, to try one when a file is
// opened.
class ProbeBlock {
 public:
  ProbeBlock()
      : data_(::operator new(kDirectIoBlockSize,
                             std::align_val_t(kDirectIoBlockSize))) {}
  ~ProbeBlock() {
    ::operator delete(data_, std::align_val_t(kDirectIoBlockSize));
  }
  ProbeBlock(const ProbeBlock&) = delete;
  ProbeBlock& operator=(const ProbeBlock&) = delete;

  void* data() { return data_; }

 private:
  void* data_;
};

bool HasPath(const WeightFileRange& range) {
  return range.path != nullptr && range.path[0] != '\0';
}

// Whether a file of `size` bytes has a whole block at `offset`.
bool HasBlockAt(uint64_t size, uint64_t offset) {
  return size >= kDirectIoBlockSize && offset <= size - kDirectIoBlockSize;
}

#if defined(_WIN32)

constexpr DWORD kShareAll =
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

// A handle of our own for the file of `range`: reopened from the loader's
// handle, so that it has its own file pointer and caching mode, or opened by
// path. INVALID_HANDLE_VALUE if neither works.
HANDLE OpenOwnHandle(const WeightFileRange& range, DWORD flags) {
  if (range.os_file_handle != nullptr) {
    const HANDLE handle = ReOpenFile(static_cast<HANDLE>(range.os_file_handle),
                                     GENERIC_READ, kShareAll, flags);
    if (handle != INVALID_HANDLE_VALUE) {
      return handle;
    }
  }
  if (HasPath(range)) {
    const int wide_size =
        MultiByteToWideChar(CP_UTF8, 0, range.path, -1, nullptr, 0);
    if (wide_size > 0) {
      std::wstring wide_path(static_cast<size_t>(wide_size), L'\0');
      MultiByteToWideChar(CP_UTF8, 0, range.path, -1, wide_path.data(),
                          wide_size);
      return CreateFileW(wide_path.c_str(), GENERIC_READ, kShareAll, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | flags, nullptr);
    }
  }
  return INVALID_HANDLE_VALUE;
}

// Reads `size` bytes at `offset` through `handle`. The offset comes with the
// read, so the file pointer of the handle does not matter. `stats` as in
// direct_io_internal::ReadFully().
bool ReadAllAt(HANDLE handle, uint64_t offset, void* dst, size_t size,
               OsReadStats* stats) {
  // A chunk that is a multiple of the block size, below the DWORD limit.
  constexpr size_t kMaxChunk = size_t{1} << 30;
  return direct_io_internal::ReadFully(
      [handle](uint64_t at, void* to, size_t n) -> int64_t {
        OVERLAPPED overlapped = {};
        overlapped.Offset = static_cast<DWORD>(at & 0xFFFFFFFFu);
        overlapped.OffsetHigh = static_cast<DWORD>(at >> 32);
        DWORD read = 0;
        if (!ReadFile(handle, to, static_cast<DWORD>(n), &read, &overlapped)) {
          return direct_io_internal::kReadFailed;
        }
        return static_cast<int64_t>(read);  // 0 at the end of the file.
      },
      offset, dst, size, kMaxChunk, stats);
}

class WindowsFile : public DirectIoFile {
 public:
  WindowsFile(HANDLE handle, DWORD flags, bool direct_io, uint64_t size)
      : direct_io_(direct_io),
        size_(size),
        // More handles are reopened from the first one, which the lambda has
        // a copy of: it reads no state of this object.
        handles_(handle, [handle, flags](HANDLE* another) {
          *another = ReOpenFile(handle, GENERIC_READ, kShareAll, flags);
          return *another != INVALID_HANDLE_VALUE;
        }) {}

  ~WindowsFile() override {
    for (const HANDLE handle : handles_.handles()) {
      CloseHandle(handle);
    }
  }

  bool direct_io() const override { return direct_io_; }
  uint64_t size() const override { return size_; }

  LiteRtStatus ReadAt(uint64_t offset, void* dst, size_t size,
                      OsReadStats* stats) override {
    if (stats != nullptr) {
      *stats = OsReadStats();
    }
    if (dst == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (direct_io_ && !IsDirectRead(offset, dst, size)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    // Reads on one synchronous handle are done one after the other, so each
    // reader thread takes a handle of its own for the time of its read. If no
    // more handles can be opened, it waits for one: two threads never read
    // through the same handle.
    const HANDLE handle = handles_.Acquire();
    const bool ok = ReadAllAt(handle, offset, dst, size, stats);
    handles_.Release(handle);
    return ok ? kLiteRtStatusOk : kLiteRtStatusErrorFileIO;
  }

 private:
  const bool direct_io_;
  const uint64_t size_;
  direct_io_internal::ExclusiveHandlePool<HANDLE> handles_;
};

litert::Expected<std::unique_ptr<DirectIoFile>> OpenFile(
    const WeightFileRange& range, DirectIoMode mode) {
  if (range.os_file_handle == nullptr && !HasPath(range)) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "The weight file range names no file");
  }
  const auto wrap = [](HANDLE handle, DWORD flags,
                       bool direct) -> std::unique_ptr<DirectIoFile> {
    LARGE_INTEGER size;
    if (!GetFileSizeEx(handle, &size) || size.QuadPart < 0) {
      CloseHandle(handle);
      return nullptr;
    }
    return std::make_unique<WindowsFile>(handle, flags, direct,
                                         static_cast<uint64_t>(size.QuadPart));
  };
  if (mode != DirectIoMode::kOff && IsBlockMultiple(range.offset)) {
    const HANDLE handle = OpenOwnHandle(range, FILE_FLAG_NO_BUFFERING);
    if (handle != INVALID_HANDLE_VALUE) {
      // Try one block: a volume with larger sectors rejects it.
      ProbeBlock probe;
      LARGE_INTEGER size;
      const bool has_block =
          GetFileSizeEx(handle, &size) && size.QuadPart >= 0 &&
          HasBlockAt(static_cast<uint64_t>(size.QuadPart), range.offset);
      if (!has_block ||
          ReadAllAt(handle, range.offset, probe.data(), kDirectIoBlockSize,
                    /*stats=*/nullptr)) {
        if (auto file = wrap(handle, FILE_FLAG_NO_BUFFERING, true)) {
          return file;
        }
      } else {
        CloseHandle(handle);
      }
    }
  }
  if (mode == DirectIoMode::kRequired) {
    return litert::Unexpected(
        kLiteRtStatusErrorFileIO,
        "Direct I/O is required but not available for the weight file");
  }
  // A handle that shares the loader's file pointer (DuplicateHandle) is not
  // used: a read would move that pointer.
  const HANDLE handle = OpenOwnHandle(range, 0);
  if (handle != INVALID_HANDLE_VALUE) {
    if (auto file = wrap(handle, 0, false)) {
      return file;
    }
  }
  return litert::Unexpected(kLiteRtStatusErrorFileIO,
                            "Cannot open the weight file");
}

#else  // !defined(_WIN32)

// A descriptor of our own for the file of `range`, opened with `extra_flags`:
// a new open file description, with its own position and status flags. By
// path, or, when only a descriptor is known, through the name that the
// operating system gives the open file. -1 if neither works.
int OpenOwnDescriptor(const WeightFileRange& range, int extra_flags) {
  if (HasPath(range)) {
    const int fd = open(range.path, O_RDONLY | O_CLOEXEC | extra_flags);
    if (fd >= 0) {
      return fd;
    }
  }
  if (range.fd >= 0) {
#if defined(__linux__)
    char name[64];
    std::snprintf(name, sizeof(name), "/proc/self/fd/%d", range.fd);
    const int fd = open(name, O_RDONLY | O_CLOEXEC | extra_flags);
    if (fd >= 0) {
      return fd;
    }
#elif defined(__APPLE__)
    char path[PATH_MAX];
    if (fcntl(range.fd, F_GETPATH, path) == 0) {
      const int fd = open(path, O_RDONLY | O_CLOEXEC | extra_flags);
      if (fd >= 0) {
        return fd;
      }
    }
#endif
  }
  return -1;
}

#if !defined(__APPLE__) && defined(O_DIRECT)
// Reads up to `size` bytes at `offset`; -1 on an error. For the read that is
// tried when a file is opened with O_DIRECT.
ssize_t ReadSomeAt(int fd, uint64_t offset, void* dst, size_t size) {
  for (;;) {
    const ssize_t read = pread(fd, dst, size, static_cast<off_t>(offset));
    if (read >= 0 || errno != EINTR) {
      return read;
    }
  }
}
#endif  // !defined(__APPLE__) && defined(O_DIRECT)

// The size of the regular file behind `fd`. A directory, a pipe or a device
// is not something to read records from at offsets.
uint64_t FileSize(int fd, bool* ok) {
  struct stat info;
  if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0) {
    *ok = false;
    return 0;
  }
  *ok = true;
  return static_cast<uint64_t>(info.st_size);
}

class PosixFile : public DirectIoFile {
 public:
  PosixFile(int fd, bool direct_io, uint64_t size)
      : fd_(fd), direct_io_(direct_io), size_(size) {}
  ~PosixFile() override { close(fd_); }

  bool direct_io() const override { return direct_io_; }
  uint64_t size() const override { return size_; }
  int native_fd() const override { return fd_; }

  LiteRtStatus ReadAt(uint64_t offset, void* dst, size_t size,
                      OsReadStats* stats) override {
    if (stats != nullptr) {
      *stats = OsReadStats();
    }
    if (dst == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (direct_io_ && !IsDirectRead(offset, dst, size)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    // Each call asks for all that is left, as many bytes as that is.
    const bool ok = direct_io_internal::ReadFully(
        [this](uint64_t at, void* to, size_t n) -> int64_t {
          const ssize_t read = pread(fd_, to, n, static_cast<off_t>(at));
          if (read >= 0) {
            return static_cast<int64_t>(read);
          }
          return errno == EINTR ? direct_io_internal::kReadInterrupted
                                : direct_io_internal::kReadFailed;
        },
        offset, dst, size, std::numeric_limits<size_t>::max(), stats);
    // False: an error, or the end of the file before all of the bytes.
    return ok ? kLiteRtStatusOk : kLiteRtStatusErrorFileIO;
  }

 private:
  const int fd_;
  const bool direct_io_;
  const uint64_t size_;
};

// A file with direct I/O, or null if the platform or the file system does not
// give it.
std::unique_ptr<DirectIoFile> OpenDirect(const WeightFileRange& range) {
#if defined(__APPLE__)
  const int fd = OpenOwnDescriptor(range, 0);
  if (fd < 0) {
    return nullptr;
  }
  bool ok = false;
  const uint64_t size = FileSize(fd, &ok);
  // The flag is on our own open file description, not on the loader's.
  if (!ok || fcntl(fd, F_NOCACHE, 1) != 0) {
    close(fd);
    return nullptr;
  }
  return std::make_unique<PosixFile>(fd, /*direct_io=*/true, size);
#elif defined(O_DIRECT)
  const int fd = OpenOwnDescriptor(range, O_DIRECT);
  if (fd < 0) {
    return nullptr;
  }
  bool ok = false;
  const uint64_t size = FileSize(fd, &ok);
  if (ok && HasBlockAt(size, range.offset)) {
    // Try one block where the reads will be: some file systems take the flag
    // and then fail every read.
    ProbeBlock probe;
    ok = ReadSomeAt(fd, range.offset, probe.data(), kDirectIoBlockSize) ==
         static_cast<ssize_t>(kDirectIoBlockSize);
  }
  if (!ok) {
    close(fd);
    return nullptr;
  }
  return std::make_unique<PosixFile>(fd, /*direct_io=*/true, size);
#else
  (void)range;
  return nullptr;
#endif
}

std::unique_ptr<DirectIoFile> OpenBuffered(const WeightFileRange& range) {
  int fd = OpenOwnDescriptor(range, 0);
  if (fd < 0 && range.fd >= 0) {
    // The last resort shares the loader's open file description. Positional
    // reads neither use nor move its position, and nothing else is changed.
    fd = fcntl(range.fd, F_DUPFD_CLOEXEC, 0);
  }
  if (fd < 0) {
    return nullptr;
  }
  bool ok = false;
  const uint64_t size = FileSize(fd, &ok);
  if (!ok) {
    close(fd);
    return nullptr;
  }
  return std::make_unique<PosixFile>(fd, /*direct_io=*/false, size);
}

litert::Expected<std::unique_ptr<DirectIoFile>> OpenFile(
    const WeightFileRange& range, DirectIoMode mode) {
  if (range.fd < 0 && !HasPath(range)) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "The weight file range names no file");
  }
  if (mode != DirectIoMode::kOff && IsBlockMultiple(range.offset)) {
    if (auto file = OpenDirect(range)) {
      return file;
    }
  }
  if (mode == DirectIoMode::kRequired) {
    return litert::Unexpected(
        kLiteRtStatusErrorFileIO,
        "Direct I/O is required but not available for the weight file");
  }
  if (auto file = OpenBuffered(range)) {
    return file;
  }
  return litert::Unexpected(kLiteRtStatusErrorFileIO,
                            "Cannot open the weight file");
}

#endif  // defined(_WIN32)

}  // namespace

litert::Expected<std::unique_ptr<DirectIoFile>> DirectIoFile::Open(
    const WeightFileRange& range, DirectIoMode mode) {
  return OpenFile(range, mode);
}

}  // namespace weight_loader::streaming
