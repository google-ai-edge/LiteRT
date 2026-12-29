// Copyright 2025 Google LLC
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

#include "weight_loader/external_weight_loader_litert.h"

#include "litert/c/internal/litert_runtime_context.h"
#include "litert/cc/internal/scoped_weight_source.h"
#include "litert/core/model/flatbuffer_to_litert.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#else
#include <windows.h>
#endif  // !defined(_WIN32)

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#if !defined(_WIN32)
#include <sys/types.h>
#endif  // !defined(_WIN32)
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
#include "absl/status/status.h"  // from @com_google_absl
#endif
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/environment.h"
#include "tflite/schema/schema_generated.h"

namespace weight_loader {

WeightAccess::WeightAccess() = default;
WeightAccess::WeightAccess(WeightAccess&&) noexcept = default;
WeightAccess& WeightAccess::operator=(WeightAccess&&) noexcept = default;
WeightAccess::~WeightAccess() = default;

void WeightAccess::Reset() {
  host_tensor_buffer = nullptr;
  device_tensor_buffer = nullptr;
}

void WeightAccess::SetHostBuffer(LiteRtTensorBufferPtr buffer) {
  host_tensor_buffer = std::move(buffer);
}

void WeightAccess::SetDeviceBuffer(LiteRtTensorBufferPtr buffer) {
  device_tensor_buffer = std::move(buffer);
}

namespace {

#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
WebWeightUploadCallback g_web_weight_upload_callback = nullptr;
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT

// Information about a single external weight tensor.
struct LiteRtWeightInfo : public WeightInfo {
  // The index of the subgraph that contains the tensor.
  uint32_t subgraph_index;
  // The index of the tensor in the subgraph.
  uint32_t tensor_index;
  // The ID of the group that the tensor belongs to. Tensors in the same group
  // are typically stored together in the same external file.
  uint32_t group_id;
  // The offset of the tensor data in the external file, in bytes.
  uint64_t offset;
  // The length of the tensor data in the external file, in bytes.
  uint64_t length;
  // TODO(b/453768409): Refactor external weight loader to only use cc API.
  // The type of the tensor.
  LiteRtRankedTensorType tensor_type;
};

litert::Expected<LiteRtRankedTensorType> BuildRankedTensorType(
    const tflite::Tensor& tensor_fb) {
  LiteRtRankedTensorType type;
  // Use proper mapping instead of direct cast: TFLite has FLOAT32=0,
  // but LiteRT has None=0, Float32=1.
  type.element_type = litert::internal::MapElementType(tensor_fb.type());

  const auto* shape = tensor_fb.shape();
  if (!shape) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "Missing tensor shape metadata");
  }
  const int rank = shape->size();
  if (rank > LITERT_TENSOR_MAX_RANK) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("Tensor rank ", rank, " exceeds max rank ",
                     LITERT_TENSOR_MAX_RANK));
  }

  type.layout.rank = static_cast<unsigned int>(rank);
  type.layout.has_strides = false;
  for (int i = 0; i < rank; ++i) {
    type.layout.dimensions[i] = shape->Get(i);
    type.layout.strides[i] = 0;
  }
  for (int i = rank; i < LITERT_TENSOR_MAX_RANK; ++i) {
    type.layout.dimensions[i] = 0;
    type.layout.strides[i] = 0;
  }

  return type;
}

LiteRtTensorBufferType SelectOpenClBufferType() {
  return kLiteRtTensorBufferTypeOpenClBuffer;
}

#if LITERT_HAS_METAL_SUPPORT
LiteRtTensorBufferType SelectMetalBufferType() {
  return kLiteRtTensorBufferTypeMetalBufferPacked;
}
#endif  // LITERT_HAS_METAL_SUPPORT

bool IsAbsolutePath(absl::string_view path) {
  if (path.empty()) {
    return false;
  }
#if defined(_WIN32)
  if (path.size() >= 2 && path[1] == ':' &&
      ((path[0] >= 'A' && path[0] <= 'Z') ||
       (path[0] >= 'a' && path[0] <= 'z'))) {
    return true;
  }
  if (path.size() >= 2 && path[0] == '\\' && path[1] == '\\') {
    return true;
  }
#endif
  return path[0] == '/';
}

std::string JoinPath(absl::string_view base, absl::string_view relative) {
  if (base.empty()) {
    return std::string(relative);
  }
  if (relative.empty()) {
    return std::string(base);
  }
  std::string result(base);
  char last = result.back();
  if (last != '/' && last != '\\') {
    result.push_back('/');
  }
  result.append(relative.begin(), relative.end());
  return result;
}

struct CpuMapping {
  // Full mapped range (for owned mappings) or the backing group/host memory
  // range (for non-owned slices). Empty when unmapped.
  absl::Span<const std::byte> base;
  // Exact byte range for this tensor's data.
  absl::Span<const std::byte> data;
  // True if this entry owns the mmap/MapViewOfFile allocation in `base` and
  // must unmap it on release.
  bool owns_mapping = false;
  // True if `data` is backed by a file mmap that supports madvise().
  bool is_file_backed_mmap = false;
  // When backed by a shared per-group mmap (`!owns_mapping` and
  // `is_file_backed_mmap`), identifies the group in `group_mappings_`.
  std::optional<uint32_t> shared_group_id;
};

// Share one contiguous mmap per external weight group on 64-bit Apple
// platforms (iOS/macOS), where per-tensor VMAs disrupt XNU sequential readahead
// and inflate cold-load latency and peak RSS.
// Keep per-tensor mappings on Linux/Android: a single multi-GB VMA increases
// mmap_lock hold times during /proc/self/smaps walks on Linux 6.1 and degrades
// XNNPACK cold weight-cache initialization (b/591079533).
#if defined(__APPLE__)
constexpr bool kDefaultUseSharedGroupMmap = sizeof(void*) >= 8;
#else
constexpr bool kDefaultUseSharedGroupMmap = false;
#endif  // defined(__APPLE__)

#if !defined(_WIN32)
// Owns a single contiguous POSIX mmap covering an entire external weight group
// (a ScopedWeightSection or standalone external weight file).
struct MappedGroupRegion {
  MappedGroupRegion() = default;
  MappedGroupRegion(void* base, size_t map_length, size_t page_offset,
                    size_t data_length)
      : base(base),
        map_length(map_length),
        page_offset(page_offset),
        data_length(data_length) {}

  MappedGroupRegion(const MappedGroupRegion&) = delete;
  MappedGroupRegion& operator=(const MappedGroupRegion&) = delete;

  MappedGroupRegion(MappedGroupRegion&& other) noexcept
      : base(std::exchange(other.base, nullptr)),
        map_length(std::exchange(other.map_length, 0)),
        page_offset(std::exchange(other.page_offset, 0)),
        data_length(std::exchange(other.data_length, 0)),
        active_slices(std::exchange(other.active_slices, 0)) {}

  MappedGroupRegion& operator=(MappedGroupRegion&& other) noexcept {
    if (this != &other) {
      Reset();
      base = std::exchange(other.base, nullptr);
      map_length = std::exchange(other.map_length, 0);
      page_offset = std::exchange(other.page_offset, 0);
      data_length = std::exchange(other.data_length, 0);
      active_slices = std::exchange(other.active_slices, 0);
    }
    return *this;
  }

  ~MappedGroupRegion() { Reset(); }

  void Reset() {
    if (base != nullptr && map_length > 0) {
      munmap(base, map_length);
    }
    base = nullptr;
    map_length = 0;
    page_offset = 0;
    data_length = 0;
    active_slices = 0;
  }

  absl::Span<const std::byte> data() const {
    if (base == nullptr || data_length == 0) {
      return {};
    }
    return absl::MakeConstSpan(
        static_cast<const std::byte*>(base) + page_offset, data_length);
  }

  void* base = nullptr;
  size_t map_length = 0;
  size_t page_offset = 0;
  size_t data_length = 0;
  size_t active_slices = 0;
};
#endif  // !defined(_WIN32)

litert::Expected<void> DiscardCpuMappingPages(const CpuMapping& mapping) {
  if (!mapping.is_file_backed_mmap) {
    return {};
  }
#if !defined(_WIN32)
  if (mapping.owns_mapping) {
    if (mapping.base.empty()) {
      return {};
    }
    if (madvise(const_cast<std::byte*>(mapping.base.data()),
                mapping.base.size(), MADV_DONTNEED) != 0) {
      return litert::Unexpected(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrCat("madvise failed: ", strerror(errno)));
    }
    return {};
  }
  if (mapping.data.empty()) {
    return {};
  }
  // For a slice inside a shared group mapping, align inward to full OS pages so
  // we only advise pages exclusively covered by this tensor and leave boundary
  // pages shared with adjacent tensors untouched.
  const int64_t page_size_signed = sysconf(_SC_PAGESIZE);
  if (page_size_signed <= 0) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "Failed to determine OS page size");
  }
  const size_t page_size = static_cast<size_t>(page_size_signed);
  const uintptr_t start_addr = reinterpret_cast<uintptr_t>(mapping.data.data());
  const size_t remainder = static_cast<size_t>(start_addr % page_size);
  const size_t leading = remainder == 0 ? 0 : page_size - remainder;
  if (leading >= mapping.data.size()) {
    return {};
  }
  const size_t remaining = mapping.data.size() - leading;
  const size_t aligned_length = remaining - (remaining % page_size);
  if (aligned_length == 0) {
    return {};
  }
  if (madvise(const_cast<std::byte*>(mapping.data.data() + leading),
              aligned_length, MADV_DONTNEED) != 0) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("madvise failed: ", strerror(errno)));
  }
#else
  // Windows does not provide MADV_DONTNEED for file mappings. The view remains
  // valid and will be released by ReleaseOwnedCpuMapping().
#endif
  return {};
}

struct Entry {
  size_t info_index = 0;
  std::optional<WeightAccess> access;
  std::optional<CpuMapping> cpu_mapping;
};

struct ExternalWeightSliceKey {
  uint32_t group_id = 0;
  uint64_t offset = 0;
  uint64_t length = 0;
  std::string packing;

  bool operator==(const ExternalWeightSliceKey& other) const {
    return group_id == other.group_id && offset == other.offset &&
           length == other.length && packing == other.packing;
  }

  template <typename H>
  friend H AbslHashValue(H h, const ExternalWeightSliceKey& key) {
    return H::combine(std::move(h), key.group_id, key.offset, key.length,
                      key.packing);
  }
};

struct WeightSource {
  enum class Kind { kFilePath, kScopedFile, kHostMemory };
  Kind kind = Kind::kFilePath;
  std::string path;
  const litert::ScopedWeightSection* section = nullptr;
  litert::ScopedWeightSource* scoped_source = nullptr;
  absl::Span<const std::byte> host_memory;
};

#if defined(_WIN32)
litert::Expected<void> ReadScopedRangeWin32(HANDLE handle,
                                            uint64_t absolute_offset,
                                            size_t length, void* destination) {
  LARGE_INTEGER li;
  li.QuadPart = absolute_offset;
  if (!SetFilePointerEx(handle, li, nullptr, FILE_BEGIN)) {
    return litert::Unexpected(kLiteRtStatusErrorUnknown,
                              "Failed to seek scoped weight file");
  }
  size_t remaining = length;
  uint8_t* cursor = static_cast<uint8_t*>(destination);
  while (remaining > 0) {
    DWORD chunk = static_cast<DWORD>(
        std::min<uint64_t>(remaining, std::numeric_limits<DWORD>::max()));
    DWORD bytes_read = 0;
    if (!ReadFile(handle, cursor, chunk, &bytes_read, nullptr)) {
      return litert::Unexpected(kLiteRtStatusErrorUnknown,
                                "Failed to read scoped weight file");
    }
    if (bytes_read == 0) {
      return litert::Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          "Unexpected EOF while reading scoped weight file");
    }
    cursor += bytes_read;
    remaining -= bytes_read;
  }
  return {};
}
#endif  // defined(_WIN32)

void ReleaseOwnedCpuMapping(const CpuMapping& mapping) {
  if (!mapping.base.empty() && mapping.owns_mapping) {
#if !defined(_WIN32)
    munmap(const_cast<std::byte*>(mapping.base.data()), mapping.base.size());
#else
    UnmapViewOfFile(const_cast<std::byte*>(mapping.base.data()));
#endif
  }
}

litert::Expected<std::string> ResolveGroupPath(
    uint32_t group_id,
    const absl::flat_hash_map<uint32_t, std::string>& group_paths,
    const std::optional<std::string>& model_directory) {
  auto it = group_paths.find(group_id);
  if (it == group_paths.end()) {
    return litert::Unexpected(
        kLiteRtStatusErrorFailedPrecondition,
        absl::StrCat("Missing external buffer group ", group_id));
  }
  if (IsAbsolutePath(it->second) || !model_directory ||
      model_directory->empty()) {
    return it->second;
  }
  return JoinPath(*model_directory, it->second);
}

struct MmapParams {
  size_t page_offset;
#if !defined(_WIN32)
  off_t map_offset;
#else
  uint64_t map_offset;
#endif
  size_t map_length;
};

litert::Expected<MmapParams> GetMmapParams(uint64_t absolute_offset,
                                           uint64_t length) {
  MmapParams params;
#if !defined(_WIN32)
  const int64_t page_size_signed = sysconf(_SC_PAGESIZE);
  if (page_size_signed <= 0) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "Failed to determine OS page size");
  }
  const uint64_t page_size = static_cast<uint64_t>(page_size_signed);
  params.page_offset = static_cast<size_t>(absolute_offset % page_size);
  const uint64_t aligned_offset = absolute_offset - params.page_offset;
  if (aligned_offset >
      static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "External weight offset overflows off_t");
  }
  params.map_offset = static_cast<off_t>(aligned_offset);
#else
  SYSTEM_INFO sys_info;
  GetSystemInfo(&sys_info);
  const uint64_t alloc_granularity = sys_info.dwAllocationGranularity;
  params.page_offset = static_cast<size_t>(absolute_offset % alloc_granularity);
  params.map_offset = absolute_offset - params.page_offset;
#endif
  if (length > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) -
                   params.page_offset) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        "External weight mapping length overflows size_t");
  }
  params.map_length = params.page_offset + static_cast<size_t>(length);
  return params;
}

#if !defined(_WIN32)
litert::Expected<uint64_t> GetPosixFileSize(int fd, absl::string_view label) {
  struct stat st;
  if (fstat(fd, &st) != 0) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to stat ", label, ": ", strerror(errno)));
  }
  if (st.st_size < 0) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              absl::StrCat("Invalid file size for ", label));
  }
  return static_cast<uint64_t>(st.st_size);
}

litert::Expected<MappedGroupRegion> MapPosixRegion(
    int fd, uint64_t offset, std::optional<uint64_t> length,
    absl::string_view label) {
  LITERT_ASSIGN_OR_RETURN(const uint64_t file_size,
                          GetPosixFileSize(fd, label));
  if (offset > file_size) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("External weight range exceeds file size for ", label));
  }
  const uint64_t region_length = length.value_or(file_size - offset);
  if (region_length > file_size - offset) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("External weight range exceeds file size for ", label));
  }
  if (region_length == 0) {
    return MappedGroupRegion{};
  }
  LITERT_ASSIGN_OR_RETURN(const MmapParams params,
                          GetMmapParams(offset, region_length));
  // MAP_PRIVATE with PROT_WRITE is required for Nvidia vulkan driver to use
  // host mapped pointer for zero copy weight loading.
  void* base = mmap(nullptr, params.map_length, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE, fd, params.map_offset);
  if (base == MAP_FAILED) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("mmap failed for ", label, ": ", strerror(errno)));
  }
#if defined(__APPLE__)
  // Advise XNU not to eagerly wire/retain pages across multi-GB weight
  // mappings during initial scans (matching MemoryMappedFilePosix::Create).
  if (madvise(base, params.map_length, MADV_DONTNEED) != 0) {
    LITERT_LOG(LITERT_WARNING, "madvise(MADV_DONTNEED) failed for %.*s: %s",
               static_cast<int>(label.size()), label.data(), strerror(errno));
  }
#endif  // defined(__APPLE__)
  return MappedGroupRegion(base, params.map_length, params.page_offset,
                           static_cast<size_t>(region_length));
}

CpuMapping TakeOwnedCpuMapping(MappedGroupRegion&& region) {
  const size_t map_length = region.map_length;
  const size_t page_offset = region.page_offset;
  const size_t data_length = region.data_length;
  void* base = std::exchange(region.base, nullptr);
  region.map_length = 0;
  region.page_offset = 0;
  region.data_length = 0;
  region.active_slices = 0;
  if (base == nullptr) {
    return CpuMapping{.owns_mapping = false, .is_file_backed_mmap = false};
  }
  return CpuMapping{
      .base =
          absl::MakeConstSpan(static_cast<const std::byte*>(base), map_length),
      .data = absl::MakeConstSpan(
          static_cast<const std::byte*>(base) + page_offset, data_length),
      .owns_mapping = true,
      .is_file_backed_mmap = true};
}

litert::Expected<MappedGroupRegion> MapPosixGroupRegion(
    const WeightSource& source) {
  if (source.kind == WeightSource::Kind::kScopedFile) {
    if (!source.scoped_source || !source.scoped_source->file.IsValid()) {
      return litert::Unexpected(kLiteRtStatusErrorFailedPrecondition,
                                "Scoped weight source is not available");
    }
    return MapPosixRegion(source.scoped_source->file.file(),
                          source.section->offset, source.section->length,
                          "scoped weight file");
  }
  int fd = open(source.path.c_str(), O_RDONLY);
  if (fd < 0) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to open ", source.path, ": ", strerror(errno)));
  }
  litert::Expected<MappedGroupRegion> region =
      MapPosixRegion(fd, /*offset=*/0, /*length=*/std::nullopt, source.path);
  close(fd);
  return region;
}
#endif  // !defined(_WIN32)

litert::Expected<CpuMapping> MapFileSliceFromPath(const LiteRtWeightInfo& info,
                                                  const std::string& path) {
#if !defined(_WIN32)
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to open ", path, ": ", strerror(errno)));
  }
  litert::Expected<MappedGroupRegion> region =
      MapPosixRegion(fd, info.offset, info.length, path);
  close(fd);
  if (!region) {
    return region.Error();
  }
  return TakeOwnedCpuMapping(std::move(*region));
#else
  HANDLE file_handle =
      CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file_handle == INVALID_HANDLE_VALUE) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              absl::StrCat("Failed to open ", path));
  }

  LARGE_INTEGER file_size;
  if (!GetFileSizeEx(file_handle, &file_size) ||
      static_cast<uint64_t>(file_size.QuadPart) < info.offset + info.length) {
    CloseHandle(file_handle);
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("External weight slice out of range for ", path));
  }

  LITERT_ASSIGN_OR_RETURN(MmapParams params,
                          GetMmapParams(info.offset, info.length));

  HANDLE mapping_handle =
      CreateFileMappingA(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(file_handle);

  if (!mapping_handle) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "CreateFileMappingA failed on Windows");
  }

  DWORD offset_high = static_cast<DWORD>(params.map_offset >> 32);
  DWORD offset_low = static_cast<DWORD>(params.map_offset & 0xFFFFFFFFL);

  void* base = MapViewOfFile(mapping_handle, FILE_MAP_READ, offset_high,
                             offset_low, params.map_length);
  CloseHandle(mapping_handle);

  if (!base) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "MapViewOfFile failed on Windows");
  }
  return CpuMapping{
      .base =
          absl::MakeConstSpan(static_cast<std::byte*>(base), params.map_length),
      .data = absl::MakeConstSpan(
          static_cast<std::byte*>(base) + params.page_offset, info.length),
      .owns_mapping = true,
      .is_file_backed_mmap = true};
#endif
}

#if defined(_WIN32)
inline int FileSeek64(std::FILE* file, int64_t offset, int whence) {
  return _fseeki64(file, offset, whence);
}

inline int64_t FileTell64(std::FILE* file) { return _ftelli64(file); }
#else   // defined(_WIN32)
inline int FileSeek64(std::FILE* file, int64_t offset, int whence) {
  return fseeko(file, static_cast<off_t>(offset), whence);
}

inline int64_t FileTell64(std::FILE* file) { return ftello(file); }
#endif  // defined(_WIN32)

litert::Expected<void> ReadFileSliceFromPath(const LiteRtWeightInfo& info,
                                             const std::string& path,
                                             void* output) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (!file) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              absl::StrCat("Failed to open ", path));
  }
  if (FileSeek64(file, 0, SEEK_END) != 0) {
    std::fclose(file);
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to determine size of ", path));
  }
  const int64_t file_size = FileTell64(file);
  if (file_size < 0) {
    std::fclose(file);
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to determine size of ", path));
  }
  if (static_cast<uint64_t>(file_size) < info.offset + info.length) {
    std::fclose(file);
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("External weight slice out of range for ", path));
  }
  if (FileSeek64(file, static_cast<int64_t>(info.offset), SEEK_SET) != 0) {
    std::fclose(file);
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              absl::StrCat("Failed to seek in ", path));
  }

  const size_t read_bytes = std::fread(output, 1, info.length, file);
  std::fclose(file);
  if (read_bytes != info.length) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to read ", info.length, " bytes from ", path));
  }
  return {};
}

litert::Expected<void> ValidateScopedSlice(
    const LiteRtWeightInfo& info, const litert::ScopedWeightSection& section,
    uint64_t* absolute_offset) {
  if (section.length < info.offset) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        "External weight offset exceeds scoped section length");
  }
  const uint64_t remaining = section.length - info.offset;
  if (info.length > remaining) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        "External weight slice out of range for scoped section");
  }
  if (absolute_offset) {
    *absolute_offset = section.offset + info.offset;
  }
  return {};
}

litert::Expected<CpuMapping> MapScopedFileSlice(
    const LiteRtWeightInfo& info, const litert::ScopedWeightSection& section,
    litert::ScopedWeightSource* source) {
  if (!source || !source->file.IsValid()) {
    return litert::Unexpected(kLiteRtStatusErrorFailedPrecondition,
                              "Scoped weight source is not available");
  }
  uint64_t absolute_offset = 0;
  LITERT_RETURN_IF_ERROR(ValidateScopedSlice(info, section, &absolute_offset));
#if !defined(_WIN32)
  int fd = source->file.file();
  LITERT_ASSIGN_OR_RETURN(const uint64_t file_size,
                          GetPosixFileSize(fd, "scoped weight file"));
  if (section.offset > file_size ||
      section.length > file_size - section.offset) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "Scoped weight section exceeds file size");
  }
  LITERT_ASSIGN_OR_RETURN(
      MappedGroupRegion region,
      MapPosixRegion(fd, absolute_offset, info.length, "scoped weight file"));
  return TakeOwnedCpuMapping(std::move(region));
#else
  HANDLE handle = source->file.file();
  LITERT_ASSIGN_OR_RETURN(MmapParams params,
                          GetMmapParams(absolute_offset, info.length));

  HANDLE mapping_handle =
      CreateFileMappingA(handle, nullptr, PAGE_READONLY, 0, 0, nullptr);

  if (!mapping_handle) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "CreateFileMappingA failed on Windows");
  }

  DWORD offset_high = static_cast<DWORD>(params.map_offset >> 32);
  DWORD offset_low = static_cast<DWORD>(params.map_offset & 0xFFFFFFFFL);

  void* base = MapViewOfFile(mapping_handle, FILE_MAP_READ, offset_high,
                             offset_low, params.map_length);

  // Safe to close; view stays active until UnmapViewOfFile
  CloseHandle(mapping_handle);

  if (!base) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "MapViewOfFile failed on Windows");
  }
  return CpuMapping{
      .base =
          absl::MakeConstSpan(static_cast<std::byte*>(base), params.map_length),
      .data = absl::MakeConstSpan(
          static_cast<std::byte*>(base) + params.page_offset, info.length),
      .owns_mapping = true,
      .is_file_backed_mmap = true};
#endif
}

litert::Expected<void> ReadScopedFileSlice(
    const LiteRtWeightInfo& info, const litert::ScopedWeightSection& section,
    litert::ScopedWeightSource* source, void* output) {
  if (!source || !source->file.IsValid()) {
    return litert::Unexpected(kLiteRtStatusErrorFailedPrecondition,
                              "Scoped weight source is not available");
  }
  uint64_t absolute_offset = 0;
  LITERT_RETURN_IF_ERROR(ValidateScopedSlice(info, section, &absolute_offset));
#if !defined(_WIN32)
  int fd = source->file.file();
  size_t remaining = static_cast<size_t>(info.length);
  uint8_t* cursor = static_cast<uint8_t*>(output);
  off_t offset = static_cast<off_t>(absolute_offset);
  while (remaining > 0) {
    ssize_t read_bytes = pread(fd, cursor, remaining, offset);
    if (read_bytes < 0) {
      if (errno == EINTR) {
        continue;
      }
      return litert::Unexpected(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrCat("pread failed for scoped weight: ", strerror(errno)));
    }
    if (read_bytes == 0) {
      return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                                "Unexpected EOF while reading scoped weight");
    }
    cursor += read_bytes;
    remaining -= read_bytes;
    offset += read_bytes;
  }
#else
  HANDLE handle = source->file.file();
  LITERT_RETURN_IF_ERROR(ReadScopedRangeWin32(
      handle, absolute_offset, static_cast<size_t>(info.length), output));
#endif
  return {};
}

litert::Expected<CpuMapping> MapWeightSlice(const LiteRtWeightInfo& info,
                                            const WeightSource& source) {
  if (source.kind == WeightSource::Kind::kHostMemory) {
    if (info.offset > source.host_memory.size() ||
        info.length > source.host_memory.size() - info.offset) {
      return litert::Unexpected(
          kLiteRtStatusErrorIndexOOB,
          "Weight slice out of range for host memory group");
    }
    return CpuMapping{.base = source.host_memory,
                      .data = absl::MakeConstSpan(
                          source.host_memory.data() + info.offset, info.length),
                      .owns_mapping = false,
                      .is_file_backed_mmap = false};
  }
  if (source.kind == WeightSource::Kind::kScopedFile) {
    return MapScopedFileSlice(info, *source.section, source.scoped_source);
  }
  return MapFileSliceFromPath(info, source.path);
}

litert::Expected<void> ReadWeightSlice(const LiteRtWeightInfo& info,
                                       const WeightSource& source,
                                       void* output) {
  if (source.kind == WeightSource::Kind::kHostMemory) {
    if (info.offset > source.host_memory.size() ||
        info.length > source.host_memory.size() - info.offset) {
      return litert::Unexpected(
          kLiteRtStatusErrorIndexOOB,
          "Weight slice out of range for host memory group");
    }
    std::memcpy(output, source.host_memory.data() + info.offset, info.length);
    return {};
  }
  if (source.kind == WeightSource::Kind::kScopedFile) {
    return ReadScopedFileSlice(info, *source.section, source.scoped_source,
                               output);
  }
  return ReadFileSliceFromPath(info, source.path, output);
}

litert::Expected<void> EnsureDeviceTensorBuffer(
    LiteRtRuntimeContext* runtime_context, Entry& entry,
    const LiteRtWeightInfo& info, const WeightSource& source,
    LiteRtEnvironmentT* env, LiteRtTensorBufferType buffer_type,
    absl::string_view backend_name) {
  if (!entry.access.has_value()) {
    entry.access.emplace();
  }
  if (!env) {
    return litert::Unexpected(
        kLiteRtStatusErrorFailedPrecondition,
        absl::StrCat("LiteRtEnvironment must not be null for ", backend_name,
                     " access"));
  }

  LiteRtTensorBuffer device_buffer;
  LITERT_RETURN_IF_ERROR(runtime_context->create_managed_tensor_buffer(
      env, buffer_type, &info.tensor_type, info.length, &device_buffer));
  LiteRtTensorBufferPtr device_buffer_ptr(
      device_buffer, LiteRtTensorBufferDeleter{runtime_context});

  void* host_ptr;
  LITERT_RETURN_IF_ERROR(runtime_context->lock_tensor_buffer(
      device_buffer_ptr.get(), &host_ptr, kLiteRtTensorBufferLockModeWrite));

  LITERT_RETURN_IF_ERROR(ReadWeightSlice(info, source, host_ptr));

  LITERT_RETURN_IF_ERROR(
      runtime_context->unlock_tensor_buffer(device_buffer_ptr.get()));

  entry.access->SetDeviceBuffer(std::move(device_buffer_ptr));
  return {};
}

#if LITERT_HAS_OPENCL_SUPPORT
litert::Expected<void> EnsureOpenClTensorBuffer(
    LiteRtRuntimeContext* runtime_context, Entry& entry,
    const LiteRtWeightInfo& info, const WeightSource& source,
    LiteRtEnvironmentT* env) {
  return EnsureDeviceTensorBuffer(runtime_context, entry, info, source, env,
                                  SelectOpenClBufferType(), "OpenCL");
}
#endif  // LITERT_HAS_OPENCL_SUPPORT

#if LITERT_HAS_METAL_SUPPORT
litert::Expected<void> EnsureMetalTensorBuffer(
    LiteRtRuntimeContext* runtime_context, Entry& entry,
    const LiteRtWeightInfo& info, const WeightSource& source,
    LiteRtEnvironmentT* env) {
  return EnsureDeviceTensorBuffer(runtime_context, entry, info, source, env,
                                  SelectMetalBufferType(), "Metal");
}
#endif  // LITERT_HAS_METAL_SUPPORT

litert::Expected<void> PrepareDeviceEntryAccess(
    LiteRtRuntimeContext* runtime_context, Entry& entry,
    const LiteRtWeightInfo& info, const WeightSource& source,
    const WeightAccessRequest& request, LiteRtEnvironmentT* env) {
  if (request.opencl) {
#if LITERT_HAS_OPENCL_SUPPORT
    LITERT_RETURN_IF_ERROR(
        EnsureOpenClTensorBuffer(runtime_context, entry, info, source, env));
#else
    return litert::Unexpected(kLiteRtStatusErrorUnsupported,
                              "OpenCL support not enabled in this build");
#endif
  }
  if (request.metal) {
#if LITERT_HAS_METAL_SUPPORT
    LITERT_RETURN_IF_ERROR(
        EnsureMetalTensorBuffer(runtime_context, entry, info, source, env));
#else
    return litert::Unexpected(kLiteRtStatusErrorUnsupported,
                              "Metal support not enabled in this build");
#endif
  }
  return {};
}

void ParseFlatBuffer(const tflite::Model& model,
                     std::vector<LiteRtWeightInfo>& infos,
                     absl::flat_hash_map<uint32_t, Entry>& entries,
                     absl::flat_hash_map<uint32_t, uint32_t>& canonical_ids,
                     absl::flat_hash_map<uint32_t, std::string>& group_paths) {
  const auto* buffers = model.external_buffers();
  const auto* groups = model.external_buffer_groups();
  const auto* subgraphs = model.subgraphs();
  if (!buffers || !subgraphs) return;

  using BufferPtr = decltype(buffers->Get(0));
  using GroupPtr = decltype(groups ? groups->Get(0) : nullptr);
  absl::flat_hash_map<uint32_t, BufferPtr> buffer_lookup;
  for (int i = 0; i < buffers->size(); ++i) {
    BufferPtr buffer = buffers->Get(i);
    if (buffer) buffer_lookup.emplace(buffer->id(), buffer);
  }

  absl::flat_hash_map<uint32_t, GroupPtr> group_lookup;
  absl::flat_hash_map<ExternalWeightSliceKey, uint32_t> canonical_slice_ids;
  if (groups) {
    for (int i = 0; i < groups->size(); ++i) {
      GroupPtr group = groups->Get(i);
      if (group) {
        group_lookup.emplace(i, group);
      }
    }
  }

  for (int sg = 0; sg < subgraphs->size(); ++sg) {
    const auto* subgraph = subgraphs->Get(sg);
    if (!subgraph || !subgraph->tensors()) continue;

    for (int t = 0; t < subgraph->tensors()->size(); ++t) {
      const auto* tensor_fb = subgraph->tensors()->Get(t);
      if (!tensor_fb || tensor_fb->external_buffer() == 0) continue;

      auto buffer_it = buffer_lookup.find(tensor_fb->external_buffer());
      if (buffer_it == buffer_lookup.end()) continue;
      const BufferPtr buffer = buffer_it->second;

      LiteRtWeightInfo info;
      info.subgraph_index = static_cast<uint16_t>(sg);
      info.tensor_index = static_cast<uint16_t>(t);
      info.external_buffer_id = buffer->id();
      info.group_id = buffer->group();
      info.offset = buffer->offset();
      info.length = buffer->length();
      // FlatBuffers strings are always NUL-terminated.
      info.packing = buffer->packing() ? buffer->packing()->c_str() : "";

      litert::Expected<LiteRtRankedTensorType> ranked_type =
          BuildRankedTensorType(*tensor_fb);
      if (!ranked_type.HasValue()) {
        continue;
      }
      info.tensor_type = *ranked_type;

      auto group_it = group_lookup.find(info.group_id);
      if (group_it != group_lookup.end() && group_it->second &&
          group_it->second->name()) {
        group_paths.try_emplace(info.group_id, group_it->second->name()->str());
      }

      ExternalWeightSliceKey slice_key;
      slice_key.group_id = info.group_id;
      slice_key.offset = info.offset;
      slice_key.length = info.length;
      slice_key.packing = std::string(info.packing);
      auto [canonical_it, _] = canonical_slice_ids.emplace(
          std::move(slice_key), info.external_buffer_id);
      canonical_ids.emplace(info.external_buffer_id, canonical_it->second);
      entries.emplace(info.external_buffer_id, Entry{infos.size()});
      infos.push_back(info);
    }
  }
}

class LiteRtWeightLoader : public WeightLoader {
 public:
  LiteRtWeightLoader(
      LiteRtRuntimeContext* runtime_context, const tflite::Model* model,
      std::optional<std::string> model_directory,
      std::unique_ptr<litert::ScopedWeightSource> scoped_weight_source,
      const WeightInMemoryMap* weight_in_memory_map = nullptr,
      std::shared_ptr<WebWeightUploader> web_weight_uploader = nullptr,
      bool use_shared_group_mmap = kDefaultUseSharedGroupMmap)
      : runtime_context_(runtime_context),
        model_directory_(std::move(model_directory)),
        scoped_weight_source_(std::move(scoped_weight_source)),
        weight_in_memory_map_(weight_in_memory_map),
        use_shared_group_mmap_(use_shared_group_mmap) {
#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
    web_weight_uploader_ = std::move(web_weight_uploader);
#else
    (void)web_weight_uploader;
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
    ParseFlatBuffer(*model, infos_, entries_, canonical_external_buffer_ids_,
                    group_paths_);
    if (scoped_weight_source_) {
      for (const auto& [group_id, group_path] : group_paths_) {
        auto section_it = scoped_weight_source_->sections.find(group_path);
        if (section_it != scoped_weight_source_->sections.end()) {
          group_sections_.emplace(group_id, section_it->second);
        }
      }
    }
    // Resolved once, here, and never changed: GetExternalWeightFileRange()
    // hands out pointers into these strings, from any thread.
    for (const auto& [group_id, group_path] : group_paths_) {
      if (group_path.empty()) {
        continue;  // A group without a name is not a file.
      }
      auto file_path =
          ResolveGroupPath(group_id, group_paths_, model_directory_);
      if (file_path.HasValue()) {
        group_file_paths_.emplace(group_id, std::move(*file_path));
      }
    }
  }

  ~LiteRtWeightLoader() override {
    for (auto& [_, entry] : entries_) {
      entry.access.reset();
      if (entry.cpu_mapping.has_value()) {
        ReleaseOwnedCpuMapping(*entry.cpu_mapping);
        entry.cpu_mapping.reset();
      }
    }
#if !defined(_WIN32)
    group_mappings_.clear();
#endif  // !defined(_WIN32)
  }

  absl::Span<const WeightInfo> GetWeightInfo() const override {
    if (weight_info_cache_.empty() && !infos_.empty()) {
      weight_info_cache_.reserve(infos_.size());
      for (const auto& info : infos_) {
        // Copy only the base WeightInfo fields.
        weight_info_cache_.push_back(static_cast<const WeightInfo&>(info));
      }
    }
    return absl::MakeConstSpan(weight_info_cache_);
  }

  const WeightInfo* FindWeightInfoByBuffer(
      uint32_t external_buffer_id) const override {
    auto it = entries_.find(GetCanonicalExternalBufferId(external_buffer_id));
    if (it == entries_.end()) {
      return nullptr;
    }
    return &infos_[it->second.info_index];
  }

  uint32_t GetCanonicalExternalBufferId(
      uint32_t external_buffer_id) const override {
    auto it = canonical_external_buffer_ids_.find(external_buffer_id);
    return it == canonical_external_buffer_ids_.end() ? external_buffer_id
                                                      : it->second;
  }

  LiteRtStatus PrepareAccess(const WeightAccessRequest& request,
                             LiteRtEnvironmentT* env) override {
    return ToLiteRtStatus(PrepareAccessImpl(request, env), "PrepareAccess",
                          kPrepareAccessFailureLogSeverity);
  }

  LiteRtStatus PrepareAccessForBuffer(uint32_t external_buffer_id,
                                      const WeightAccessRequest& request,
                                      LiteRtEnvironmentT* env) override {
    return ToLiteRtStatus(
        PrepareAccessForBufferImpl(external_buffer_id, request, env),
        "PrepareAccessForBuffer", kPrepareAccessFailureLogSeverity);
  }

  LiteRtStatus SetExternalWeightByBuffer(uint32_t external_buffer_id,
                                         WeightAccess access) override {
    return ToLiteRtStatus(
        SetExternalWeightByBufferImpl(external_buffer_id, std::move(access)),
        "SetExternalWeightByBuffer");
  }

  const WeightAccess* GetExternalWeightByBuffer(
      uint32_t external_buffer_id) const override {
    auto it = entries_.find(GetCanonicalExternalBufferId(external_buffer_id));
    if (it == entries_.end() || !it->second.access) {
      return nullptr;
    }
    return &(*it->second.access);
  }

#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
  LiteRtStatus UploadWeightsOnWeb(const wgpu::Queue& queue,
                                  const absl::flat_hash_map<int, wgpu::Buffer>&
                                      tfl_id_to_wgpu_buffer) override {
    return ToLiteRtStatus(UploadWeightsOnWebImpl(queue, tfl_id_to_wgpu_buffer),
                          "UploadWeightsOnWeb");
  }
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT

  LiteRtStatus DiscardExternalWeightByBuffer(
      uint32_t external_buffer_id) override {
    return ToLiteRtStatus(DiscardExternalWeightByBufferImpl(external_buffer_id),
                          "DiscardExternalWeightByBuffer");
  }

  LiteRtStatus ReleaseExternalWeightByBuffer(
      uint32_t external_buffer_id) override {
    return ToLiteRtStatus(ReleaseExternalWeightByBufferImpl(external_buffer_id),
                          "ReleaseExternalWeightByBuffer");
  }

  // Reads only what the constructor set up and nothing that the methods above
  // change, so that it is safe on any thread. In particular it does not go
  // through ResolveWeightSource(), which maps the whole file on Windows.
  LiteRtStatus GetExternalWeightFileRange(uint32_t external_buffer_id,
                                          WeightFileRange* range) override {
    if (range == nullptr || range->struct_size < sizeof(range->struct_size)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const auto entry_it = entries_.find(external_buffer_id);
    if (entry_it == entries_.end()) {
      return kLiteRtStatusErrorNotFound;
    }
#if defined(__EMSCRIPTEN__)
    // There are no files to read from on the web.
    return kLiteRtStatusErrorUnsupported;
#else
    const LiteRtWeightInfo& info = infos_[entry_it->second.info_index];
    const auto path_it = group_paths_.find(info.group_id);
    if (path_it != group_paths_.end() && weight_in_memory_map_ != nullptr &&
        weight_in_memory_map_->find(path_it->second) !=
            weight_in_memory_map_->end()) {
      return kLiteRtStatusErrorUnsupported;  // The group is in host memory.
    }

    WeightFileRange found;
    const auto section_it = scoped_weight_source_
                                ? group_sections_.find(info.group_id)
                                : group_sections_.end();
    if (section_it != group_sections_.end()) {
      if (!scoped_weight_source_->file.IsValid()) {
        return kLiteRtStatusErrorUnsupported;
      }
      const litert::ScopedWeightSection& section = section_it->second;
      if (info.offset > section.length ||
          info.length > section.length - info.offset ||
          section.offset > std::numeric_limits<uint64_t>::max() - info.offset) {
        return kLiteRtStatusErrorInvalidArgument;
      }
#if defined(_WIN32)
      found.os_file_handle = scoped_weight_source_->file.file();
#else
      found.fd = scoped_weight_source_->file.file();
#endif  // defined(_WIN32)
      found.offset = section.offset + info.offset;
    } else {
      const auto file_path_it = group_file_paths_.find(info.group_id);
      if (file_path_it == group_file_paths_.end() ||
          file_path_it->second.empty()) {
        return kLiteRtStatusErrorUnsupported;  // The group names no file.
      }
      found.path = file_path_it->second.c_str();
      found.offset = info.offset;
    }
    found.length = info.length;
    // The end of the range is an offset in the file too: it must not wrap.
    // The offset and the length of a buffer are whatever the model says.
    if (found.offset > std::numeric_limits<uint64_t>::max() - found.length) {
      return kLiteRtStatusErrorInvalidArgument;
    }

    // Fill only what the caller's struct holds, and leave its size as it is.
    const uint32_t caller_size = range->struct_size;
    std::memcpy(static_cast<void*>(range), &found,
                std::min<size_t>(caller_size, sizeof(WeightFileRange)));
    range->struct_size = caller_size;
    return kLiteRtStatusOk;
#endif  // defined(__EMSCRIPTEN__)
  }

 private:
  // On the web, CPU access preparation is expected to fail for weights that
  // are streamed in later, and callers ignore those failures. Avoid spamming
  // the log with errors in that case.
#if defined(__EMSCRIPTEN__)
  static constexpr LiteRtLogSeverity kPrepareAccessFailureLogSeverity =
      kLiteRtLogSeverityDebug;
#else
  static constexpr LiteRtLogSeverity kPrepareAccessFailureLogSeverity =
      kLiteRtLogSeverityError;
#endif  // defined(__EMSCRIPTEN__)

  // Converts an internal `litert::Expected<void>` to the ABI-stable
  // `LiteRtStatus` that is returned across the `WeightLoader` interface.
  // The error message can't cross the interface, so it is logged here instead.
  static LiteRtStatus ToLiteRtStatus(
      const litert::Expected<void>& result, const char* method,
      LiteRtLogSeverity severity = kLiteRtLogSeverityError) {
    if (result.HasValue()) {
      return kLiteRtStatusOk;
    }
    LITERT_LOG(severity, "WeightLoader::%s failed: %s", method,
               result.Error().Message().c_str());
    return result.Error().Status();
  }

  litert::Expected<void> PrepareAccessImpl(const WeightAccessRequest& request,
                                           LiteRtEnvironmentT* env) {
    absl::flat_hash_set<uint32_t> prepared_ids;
    for (const auto& [external_buffer_id, _] : entries_) {
      const uint32_t canonical_external_buffer_id =
          GetCanonicalExternalBufferId(external_buffer_id);
      if (!prepared_ids.insert(canonical_external_buffer_id).second) {
        continue;
      }
      LITERT_RETURN_IF_ERROR(PrepareAccessForBufferImpl(
          canonical_external_buffer_id, request, env));
    }
    return {};
  }

#if !defined(_WIN32)
  litert::Expected<MappedGroupRegion*> GetOrMapGroupRegion(
      uint32_t group_id, const WeightSource& source) {
    auto it = group_mappings_.find(group_id);
    if (it != group_mappings_.end()) {
      return &it->second;
    }
    LITERT_ASSIGN_OR_RETURN(MappedGroupRegion region,
                            MapPosixGroupRegion(source));
    auto [inserted_it, _] =
        group_mappings_.emplace(group_id, std::move(region));
    return &inserted_it->second;
  }
#endif  // !defined(_WIN32)

  litert::Expected<CpuMapping> MapCpuSlice(const LiteRtWeightInfo& info,
                                           const WeightSource& source) {
#if !defined(_WIN32)
    if constexpr (sizeof(void*) >= 8) {
      if (use_shared_group_mmap_ &&
          (source.kind == WeightSource::Kind::kScopedFile ||
           source.kind == WeightSource::Kind::kFilePath)) {
        LITERT_ASSIGN_OR_RETURN(MappedGroupRegion * region,
                                GetOrMapGroupRegion(info.group_id, source));
        const absl::Span<const std::byte> group_data = region->data();
        if (info.offset > group_data.size() ||
            info.length > group_data.size() - info.offset) {
          if (region->active_slices == 0) {
            group_mappings_.erase(info.group_id);
          }
          return litert::Unexpected(
              kLiteRtStatusErrorInvalidArgument,
              "External weight slice out of range for mapped weight group");
        }
        ++region->active_slices;
        const absl::Span<const std::byte> slice_data =
            group_data.empty()
                ? absl::Span<const std::byte>{}
                : absl::MakeConstSpan(group_data.data() + info.offset,
                                      static_cast<size_t>(info.length));
        return CpuMapping{.base = group_data,
                          .data = slice_data,
                          .owns_mapping = false,
                          .is_file_backed_mmap = true,
                          .shared_group_id = info.group_id};
      }
    }
#endif  // !defined(_WIN32)
    return MapWeightSlice(info, source);
  }

  void ReleaseCpuMapping(const CpuMapping& mapping, bool discard_pages = true) {
#if !defined(_WIN32)
    if (mapping.shared_group_id.has_value()) {
      const uint32_t group_id = *mapping.shared_group_id;
      auto it = group_mappings_.find(group_id);
      if (it != group_mappings_.end()) {
        if (it->second.active_slices > 1) {
          // Other tensors still reference this shared group mapping; advise the
          // kernel that pages strictly inside this tensor are no longer needed.
          if (discard_pages) {
            (void)DiscardCpuMappingPages(mapping);
          }
          --it->second.active_slices;
        } else {
          // Last active reference to this group; unmap the entire region.
          group_mappings_.erase(it);
        }
      }
      return;
    }
#endif  // !defined(_WIN32)
    ReleaseOwnedCpuMapping(mapping);
  }

  litert::Expected<void> EnsureCpuTensorBufferForEntry(
      Entry& entry, const LiteRtWeightInfo& info, const WeightSource& source) {
    if (entry.access.has_value() && entry.access->GetHostBuffer() != nullptr) {
      LiteRtTensorBufferType buffer_type;
      if (runtime_context_->get_tensor_buffer_type(
              entry.access->GetHostBuffer(), &buffer_type) == kLiteRtStatusOk &&
          buffer_type == kLiteRtTensorBufferTypeHostMemory) {
        return {};
      }
    }

    bool mapped_in_call = false;
    if (!entry.cpu_mapping.has_value()) {
      LITERT_ASSIGN_OR_RETURN(entry.cpu_mapping, MapCpuSlice(info, source));
      mapped_in_call = true;
    }

    LiteRtTensorBuffer host_buffer = nullptr;
    const LiteRtStatus status =
        runtime_context_->create_tensor_buffer_from_host_memory(
            &info.tensor_type,
            const_cast<std::byte*>(entry.cpu_mapping->data.data()),
            entry.cpu_mapping->data.size(), /*deallocator=*/nullptr,
            &host_buffer);
    if (status != kLiteRtStatusOk) {
      if (mapped_in_call) {
        ReleaseCpuMapping(*entry.cpu_mapping, /*discard_pages=*/false);
        entry.cpu_mapping.reset();
      }
      return litert::Unexpected(status, "Failed to create host tensor buffer");
    }
    if (!entry.access.has_value()) {
      entry.access.emplace();
    }
    entry.access->SetHostBuffer(LiteRtTensorBufferPtr(
        host_buffer, LiteRtTensorBufferDeleter{runtime_context_}));
    return {};
  }

  void ReleaseEntry(Entry& entry) {
    entry.access.reset();
    if (!entry.cpu_mapping.has_value()) {
      return;
    }
    ReleaseCpuMapping(*entry.cpu_mapping);
    entry.cpu_mapping.reset();
  }

  litert::Expected<void> PrepareAccessForBufferImpl(
      uint32_t external_buffer_id, const WeightAccessRequest& request,
      LiteRtEnvironmentT* env) {
    auto it = entries_.find(GetCanonicalExternalBufferId(external_buffer_id));
    if (it == entries_.end()) {
      return litert::Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("Unknown external buffer id ", external_buffer_id));
    }
    const LiteRtWeightInfo& info = infos_[it->second.info_index];
    LITERT_ASSIGN_OR_RETURN(WeightSource source, ResolveWeightSource(info));
    if (request.cpu) {
      LITERT_RETURN_IF_ERROR(
          EnsureCpuTensorBufferForEntry(it->second, info, source));
    }
    if (request.opencl || request.metal) {
      LITERT_RETURN_IF_ERROR(PrepareDeviceEntryAccess(
          runtime_context_, it->second, info, source, request, env));
    }
    return {};
  }

  litert::Expected<void> SetExternalWeightByBufferImpl(
      uint32_t external_buffer_id, WeightAccess access) {
    auto it = entries_.find(GetCanonicalExternalBufferId(external_buffer_id));
    if (it == entries_.end()) {
      return litert::Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("Unknown external buffer id ", external_buffer_id));
    }
    ReleaseEntry(it->second);
    it->second.access = std::move(access);
    return {};
  }

#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
  litert::Expected<void> UploadWeightsOnWebImpl(
      const wgpu::Queue& queue,
      const absl::flat_hash_map<int, wgpu::Buffer>& tfl_id_to_wgpu_buffer) {
    std::vector<WebWeightUploadRequest> requests;
    requests.reserve(tfl_id_to_wgpu_buffer.size());
    for (const auto& [id, buffer] : tfl_id_to_wgpu_buffer) {
      auto entry_it = entries_.find(
          GetCanonicalExternalBufferId(static_cast<uint32_t>(id)));
      if (entry_it == entries_.end()) {
        return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                  "Could not find WeightInfo for buffer ID.");
      }
      Entry& entry = entry_it->second;
      const auto& info = infos_[entry.info_index];
      if (!entry.cpu_mapping.has_value() && weight_in_memory_map_ != nullptr) {
        if (auto path_it = group_paths_.find(info.group_id);
            path_it != group_paths_.end()) {
          if (auto mem_it = weight_in_memory_map_->find(path_it->second);
              mem_it != weight_in_memory_map_->end()) {
            LITERT_ASSIGN_OR_RETURN(
                entry.cpu_mapping,
                MapWeightSlice(
                    info, WeightSource{.kind = WeightSource::Kind::kHostMemory,
                                       .host_memory = mem_it->second}));
          }
        }
      }
      if (entry.cpu_mapping.has_value()) {
        absl::Span<const std::byte> data = entry.cpu_mapping->data;
        // WebGPU writeBuffer requires data size to be a multiple of 4 bytes.
        const size_t aligned_prefix = data.size() & ~static_cast<size_t>(3);
        if (aligned_prefix > 0) {
          queue.WriteBuffer(buffer, 0, data.data(), aligned_prefix);
        }
        if (aligned_prefix < data.size()) {
          uint8_t tail[4] = {0};
          std::memcpy(tail, data.data() + aligned_prefix,
                      data.size() - aligned_prefix);
          queue.WriteBuffer(buffer, aligned_prefix, tail, sizeof(tail));
        }
        continue;
      }
      requests.push_back(WebWeightUploadRequest{
          .tfl_id = id,
          .buffer = buffer,
          .offset = info.offset,
          .length = info.length,
      });
    }
    if (requests.empty()) {
      return {};
    }
    absl::Status s;
    if (web_weight_uploader_ != nullptr) {
      s = web_weight_uploader_->Upload(queue, requests);
    } else if (g_web_weight_upload_callback != nullptr) {
      s = g_web_weight_upload_callback(queue, requests);
    } else {
      return litert::Unexpected(
          kLiteRtStatusErrorFailedPrecondition,
          "No web weight uploader is set for the model, and no web weight "
          "upload callback is registered.");
    }
    if (!s.ok()) {
      return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                std::string(s.message()));
    }
    return {};
  }
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT

  litert::Expected<void> DiscardExternalWeightByBufferImpl(
      uint32_t external_buffer_id) {
    auto it = entries_.find(GetCanonicalExternalBufferId(external_buffer_id));
    if (it == entries_.end()) {
      return litert::Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("Unknown external buffer id ", external_buffer_id));
    }
    if (!it->second.cpu_mapping.has_value()) {
      return {};
    }
    return DiscardCpuMappingPages(*it->second.cpu_mapping);
  }

  litert::Expected<void> ReleaseExternalWeightByBufferImpl(
      uint32_t external_buffer_id) {
    auto it = entries_.find(GetCanonicalExternalBufferId(external_buffer_id));
    if (it == entries_.end()) {
      return litert::Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("Unknown external buffer id ", external_buffer_id));
    }
    ReleaseEntry(it->second);
    return {};
  }

  litert::Expected<WeightSource> ResolveWeightSource(
      const LiteRtWeightInfo& info) {
    // Check weight in memory map first.
    auto path_it = group_paths_.find(info.group_id);
    if (path_it != group_paths_.end() && weight_in_memory_map_ != nullptr) {
      auto mem_it = weight_in_memory_map_->find(path_it->second);
      if (mem_it != weight_in_memory_map_->end()) {
        return WeightSource{.kind = WeightSource::Kind::kHostMemory,
                            .host_memory = mem_it->second};
      }
    }

    auto section_it = scoped_weight_source_
                          ? group_sections_.find(info.group_id)
                          : group_sections_.end();
    if (section_it != group_sections_.end()) {
#if defined(_WIN32)
      // A zero-offset view lets the NVIDIA weight store recover file offsets
      // from pointers. Per-tensor views hide their offsets on Windows and make
      // the compiler embed separate weight copies in every engine. Keep one
      // read-only view per loader; mapping does not eagerly read the file.
      if (!scoped_file_view_) {
        if (!scoped_weight_source_->file.IsValid()) {
          return litert::Unexpected(kLiteRtStatusErrorFailedPrecondition,
                                    "Scoped weight source is not available");
        }
        HANDLE file = scoped_weight_source_->file.file();
        LARGE_INTEGER size;
        if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0 ||
            static_cast<uint64_t>(size.QuadPart) >
                std::numeric_limits<size_t>::max()) {
          return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                    "Invalid scoped weight file size");
        }
        HANDLE mapping =
            CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) {
          return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                    "CreateFileMappingA failed on Windows");
        }
        void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
        if (!view) {
          return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                    "MapViewOfFile failed on Windows");
        }
        scoped_file_view_.reset(view);
        scoped_file_size_ = static_cast<size_t>(size.QuadPart);
      }
      const auto& section = section_it->second;
      if (section.offset > scoped_file_size_ ||
          section.length > scoped_file_size_ - section.offset) {
        return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                                  "Scoped weight section exceeds file size");
      }
      return WeightSource{
          .kind = WeightSource::Kind::kHostMemory,
          .host_memory = absl::MakeConstSpan(
              static_cast<const std::byte*>(scoped_file_view_.get()) +
                  section.offset,
              static_cast<size_t>(section.length))};
#else
      return WeightSource{.kind = WeightSource::Kind::kScopedFile,
                          .section = &section_it->second,
                          .scoped_source = scoped_weight_source_.get()};
#endif
    }

    LITERT_ASSIGN_OR_RETURN(
        std::string path,
        ResolveGroupPath(info.group_id, group_paths_, model_directory_));
    return WeightSource{.kind = WeightSource::Kind::kFilePath,
                        .path = std::move(path)};
  }

  LiteRtRuntimeContext* runtime_context_;
  std::optional<std::string> model_directory_;
  std::vector<LiteRtWeightInfo> infos_;
#if !defined(_WIN32)
  // Declared before `entries_` so shared mappings outlive any tensor buffer
  // handles referencing them.
  absl::flat_hash_map<uint32_t, MappedGroupRegion> group_mappings_;
#endif  // !defined(_WIN32)
  absl::flat_hash_map<uint32_t, Entry> entries_;
  absl::flat_hash_map<uint32_t, uint32_t> canonical_external_buffer_ids_;
  absl::flat_hash_map<uint32_t, std::string> group_paths_;
  // The file of each group that is read by path: its name joined with the
  // model directory. Filled by the constructor and immutable afterwards.
  absl::flat_hash_map<uint32_t, std::string> group_file_paths_;
  std::unique_ptr<litert::ScopedWeightSource> scoped_weight_source_;
#if defined(_WIN32)
  std::unique_ptr<void, decltype(&UnmapViewOfFile)> scoped_file_view_{
      nullptr, &UnmapViewOfFile};
  size_t scoped_file_size_ = 0;
#endif
  absl::flat_hash_map<uint32_t, litert::ScopedWeightSection> group_sections_;
  const WeightInMemoryMap* weight_in_memory_map_;  // Client provided, not owned
  [[maybe_unused]] bool use_shared_group_mmap_;
#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
  // Client provided. Null to use g_web_weight_upload_callback.
  std::shared_ptr<WebWeightUploader> web_weight_uploader_;
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT

  mutable std::vector<WeightInfo> weight_info_cache_;
};

}  // namespace

#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
void RegisterWebWeightUploadCallback(WebWeightUploadCallback callback) {
  g_web_weight_upload_callback = callback;
}
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT

std::unique_ptr<WeightLoader> CreateLiteRtWeightLoader(
    LiteRtRuntimeContext* runtime_context, const tflite::Model* flatbuffer,
    std::optional<std::string> model_directory,
    std::unique_ptr<litert::ScopedWeightSource> scoped_weight_source,
    const WeightInMemoryMap* weight_in_memory_map,
    std::shared_ptr<WebWeightUploader> web_weight_uploader) {
  return std::make_unique<LiteRtWeightLoader>(
      runtime_context, flatbuffer, std::move(model_directory),
      std::move(scoped_weight_source), weight_in_memory_map,
      std::move(web_weight_uploader));
}

#if !defined(_WIN32)
std::unique_ptr<WeightLoader> CreateLiteRtWeightLoaderForTesting(
    LiteRtRuntimeContext* runtime_context, const tflite::Model* flatbuffer,
    std::optional<std::string> model_directory,
    std::unique_ptr<litert::ScopedWeightSource> scoped_weight_source,
    bool use_shared_group_mmap) {
  return std::make_unique<LiteRtWeightLoader>(
      runtime_context, flatbuffer, std::move(model_directory),
      std::move(scoped_weight_source), /*weight_in_memory_map=*/nullptr,
      /*web_weight_uploader=*/nullptr, use_shared_group_mmap);
}
#endif  // !defined(_WIN32)

}  // namespace weight_loader
