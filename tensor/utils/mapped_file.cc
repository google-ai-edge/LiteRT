/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/utils/mapped_file.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/utils/anonymous_memory.h"

namespace litert::tensor {
namespace {

// Whether a file of `size` bytes can be mapped whole: its size must fit in
// `size_t`, which is 32 bits on 32-bit platforms.
bool FitsInAddressSpace(uint64_t size) {
  return size <= std::numeric_limits<size_t>::max();
}

// `value` rounded down / up to a multiple of `alignment`. C++ has no standard
// helper for integers (`std::align` adjusts pointers inside a buffer).
size_t AlignDown(size_t value, size_t alignment) {
  return value / alignment * alignment;
}
size_t AlignUp(size_t value, size_t alignment) {
  return AlignDown(value + alignment - 1, alignment);
}

}  // namespace

absl::StatusOr<MappedFile> MappedFile::OpenReadOnly(absl::string_view path) {
  const std::string path_str(path);
#if defined(_WIN32)
  const DWORD attributes = GetFileAttributesA(path_str.c_str());
  if (attributes != INVALID_FILE_ATTRIBUTES &&
      (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Not a regular file: ", path));
  }
  HANDLE file = CreateFileA(path_str.c_str(), GENERIC_READ, FILE_SHARE_READ,
                            /*lpSecurityAttributes=*/nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, /*hTemplateFile=*/nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    return absl::NotFoundError(absl::StrCat("Could not open file: ", path,
                                            " (error ", GetLastError(), ")"));
  }
  if (GetFileType(file) != FILE_TYPE_DISK) {
    CloseHandle(file);
    return absl::InvalidArgumentError(
        absl::StrCat("Not a regular file: ", path));
  }
  LARGE_INTEGER file_size = {};
  if (!GetFileSizeEx(file, &file_size)) {
    CloseHandle(file);
    return absl::InternalError(absl::StrCat("Could not stat file: ", path));
  }
  if (file_size.QuadPart <= 0) {
    CloseHandle(file);
    return absl::InvalidArgumentError(absl::StrCat("Empty file: ", path));
  }
  if (!FitsInAddressSpace(static_cast<uint64_t>(file_size.QuadPart))) {
    CloseHandle(file);
    return absl::InvalidArgumentError(
        absl::StrCat("File too large to map: ", path));
  }
  HANDLE mapping =
      CreateFileMappingA(file, /*lpFileMappingAttributes=*/nullptr,
                         PAGE_READONLY, /*dwMaximumSizeHigh=*/0,
                         /*dwMaximumSizeLow=*/0, /*lpName=*/nullptr);
  // The view keeps the file and the mapping object alive once mapped.
  CloseHandle(file);
  if (mapping == nullptr) {
    return absl::InternalError(absl::StrCat("Could not map file: ", path,
                                            " (error ", GetLastError(), ")"));
  }
  void* view = MapViewOfFile(mapping, FILE_MAP_READ, /*dwFileOffsetHigh=*/0,
                             /*dwFileOffsetLow=*/0,
                             /*dwNumberOfBytesToMap=*/0);
  CloseHandle(mapping);
  if (view == nullptr) {
    return absl::InternalError(absl::StrCat("Could not map file: ", path,
                                            " (error ", GetLastError(), ")"));
  }
  return MappedFile(static_cast<const uint8_t*>(view),
                    static_cast<size_t>(file_size.QuadPart));
#else
  const int fd = open(path_str.c_str(), O_RDONLY);
  if (fd == -1) {
    return absl::NotFoundError(absl::StrCat("Could not open file: ", path));
  }
  struct stat sb = {};
  if (fstat(fd, &sb) == -1) {
    close(fd);
    return absl::InternalError(absl::StrCat("Could not stat file: ", path));
  }
  if (!S_ISREG(sb.st_mode)) {
    close(fd);
    return absl::InvalidArgumentError(
        absl::StrCat("Not a regular file: ", path));
  }
  if (sb.st_size <= 0) {
    close(fd);
    return absl::InvalidArgumentError(absl::StrCat("Empty file: ", path));
  }
  if (!FitsInAddressSpace(static_cast<uint64_t>(sb.st_size))) {
    close(fd);
    return absl::InvalidArgumentError(
        absl::StrCat("File too large to map: ", path));
  }
  const size_t file_size = static_cast<size_t>(sb.st_size);
  void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (mapped == MAP_FAILED) {
    return absl::InternalError(absl::StrCat("Could not mmap file: ", path));
  }
  return MappedFile(static_cast<const uint8_t*>(mapped), file_size);
#endif
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    Reset();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}

MappedFile::~MappedFile() { Reset(); }

void MappedFile::Reset() {
  if (data_ == nullptr) return;
#if defined(_WIN32)
  UnmapViewOfFile(data_);
#else
  munmap(const_cast<uint8_t*>(data_), size_);
#endif
  data_ = nullptr;
  size_ = 0;
}

void AdviseMemoryRangeDontNeed(const std::byte* data, size_t length) {
  if (data == nullptr || length == 0) return;
  const size_t page_size = SystemPageSize();
  const uintptr_t start = reinterpret_cast<uintptr_t>(data);
  const uintptr_t end = start + length;
  if (end < start) return;
  // Only whole pages inside the range are released, so that pages shared with
  // neighboring mappings stay resident.
  const uintptr_t aligned_start =
      (start + page_size - 1) & ~(static_cast<uintptr_t>(page_size) - 1);
  const uintptr_t aligned_end = end & ~(static_cast<uintptr_t>(page_size) - 1);
  if (aligned_end <= aligned_start) return;
  void* aligned_ptr = reinterpret_cast<void*>(aligned_start);
  const size_t aligned_len = static_cast<size_t>(aligned_end - aligned_start);
#if defined(_WIN32)
  // Unlocking pages that are not locked removes them from the working set.
  (void)VirtualUnlock(aligned_ptr, aligned_len);
#else
  (void)madvise(aligned_ptr, aligned_len, MADV_DONTNEED);
#endif
}

void MappedFile::AdviseDontNeed(size_t offset, size_t length) const {
  if (data_ == nullptr || length == 0 || offset >= size_) return;
  const size_t len = std::min(length, size_ - offset);
  AdviseMemoryRangeDontNeed(reinterpret_cast<const std::byte*>(data_ + offset),
                            len);
}

void MappedFile::AdviseRandom(size_t offset, size_t length) const {
  if (data_ == nullptr || length == 0 || offset >= size_) return;
#if !defined(_WIN32)
  const size_t page_size = SystemPageSize();
  const size_t len = std::min(length, size_ - offset);
  const size_t aligned_start = AlignDown(offset, page_size);
  const size_t aligned_end = std::min(size_, AlignUp(offset + len, page_size));
  if (aligned_end <= aligned_start) return;
  void* start = const_cast<uint8_t*>(data_) + aligned_start;
  const size_t aligned_len = aligned_end - aligned_start;
  (void)madvise(start, aligned_len, MADV_RANDOM);
#else
  (void)offset;
  (void)length;
#endif
}

}  // namespace litert::tensor
