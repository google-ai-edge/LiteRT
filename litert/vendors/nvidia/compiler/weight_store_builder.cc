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

#include "litert/vendors/nvidia/compiler/weight_store_builder.h"

#include <fcntl.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>  // NOLINT(build/c++11)
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/windows_compat.h"

#ifdef _WIN32
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

#ifdef _WIN32
#define fstat NvidiaFstat
#define open NvidiaOpen
#define close _close
#define unlink NvidiaUnlink
#define fsync _commit
#define getpid _getpid
#define fdopen _fdopen
#endif

namespace litert::nvidia {
namespace {

uint64_t RoundUp(uint64_t value, uint64_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

template <typename T>
void AppendKey(std::string& key, T value) {
  key.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

// A member is probed by this many blocks of this many bytes, spread from its
// first bytes to its last; a member that is no larger is probed whole.
constexpr uint64_t kProbeBlocks = 16;
constexpr uint64_t kProbeBlockBytes = 4096;
constexpr uint64_t kProbeBytes = kProbeBlocks * kProbeBlockBytes;
// The most of a member that is read at once to digest or compare it: the
// host memory this takes does not grow with the members.
constexpr size_t kContentChunkBytes = 1 << 20;
// A chunk is digested behind the digest of the chunks before it.
constexpr size_t kDigestBytes = 2 * sizeof(uint64_t);

bool ShareIdenticalContentRequested() {
  const char* value =
      std::getenv("LITERT_NVIDIA_TENSORRT_WEIGHT_STORE_SHARE_CONTENT");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

}  // namespace

Expected<std::unique_ptr<TensorRtWeightStoreBuilder>>
TensorRtWeightStoreBuilder::Create(const std::string& model_path,
                                   uint64_t granule, uint64_t segment_bytes) {
  if (granule == 0 || (granule & (granule - 1)) != 0 ||
      granule % kEntryAlignment != 0 || segment_bytes == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT weight store granule or segment size");
  }
  char resolved[PATH_MAX];
  if (realpath(model_path.c_str(), resolved) == nullptr) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to resolve TensorRT weight source " + model_path +
                     ": " + std::strerror(errno));
  }
  NvidiaFileStat stat_buffer{};
  if (NvidiaStat(resolved, &stat_buffer) != 0 ||
      !S_ISREG(stat_buffer.st_mode) || stat_buffer.st_size <= 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "TensorRT weight source is not a readable regular file: " +
                     std::string(resolved));
  }
  std::unique_ptr<TensorRtWeightStoreBuilder> builder(
      new TensorRtWeightStoreBuilder());
  builder->source_path_ = resolved;
  builder->source_fd_ = open(resolved, O_RDONLY | O_CLOEXEC);
  if (builder->source_fd_ < 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Failed to open TensorRT weight source " +
                     std::string(resolved) + ": " + std::strerror(errno));
  }
  builder->source_size_ = static_cast<uint64_t>(stat_buffer.st_size);
  builder->source_identity_ = {
      static_cast<uint64_t>(stat_buffer.st_dev),
      static_cast<uint64_t>(stat_buffer.st_ino),
      static_cast<int64_t>(stat_buffer.st_mtim.tv_sec),
      static_cast<int64_t>(stat_buffer.st_mtim.tv_nsec),
      static_cast<int64_t>(stat_buffer.st_ctim.tv_sec),
      static_cast<int64_t>(stat_buffer.st_ctim.tv_nsec)};
  builder->granule_ = granule;
  builder->segment_bytes_ = RoundUp(segment_bytes, granule);
  builder->share_identical_content_ = ShareIdenticalContentRequested();
  builder->content_digest_ = FingerprintTensorRtArtifact;

#ifdef _WIN32
  // LiteRT maps whole model files at offset zero. Require a full-size view;
  // then verify every weight range against the source in SourceOffset. This
  // preserves COW correctness without Linux /proc/self/pagemap.
  //
  // Windows names a view after its file and all views of a file alike, but
  // not always by the path the file is opened with here. A file with several
  // names (hard links) goes by one of them, whichever it is opened with: a
  // model that `litert-lm import` linked from its download cache is named
  // after the cache. In a Windows container the name is a path on the host's
  // volume. So the views of the source are those named as a view of it that
  // is made here.
  char source_name[PATH_MAX];
  void* probe =
      mmap(nullptr, 1, PROT_READ, MAP_PRIVATE, builder->source_fd_, 0);
  const bool named =
      probe != MAP_FAILED && GetMappedFileNameA(GetCurrentProcess(), probe,
                                                source_name, PATH_MAX) != 0;
  if (probe != MAP_FAILED) {
    munmap(probe, 1);
  }
  if (!named) {
    return Error(kLiteRtStatusErrorFileIO, "Cannot resolve mapped source name");
  }
  uintptr_t cursor = 0;
  MEMORY_BASIC_INFORMATION region{};
  while (
      VirtualQuery(reinterpret_cast<void*>(cursor), &region, sizeof(region))) {
    const uintptr_t next =
        reinterpret_cast<uintptr_t>(region.BaseAddress) + region.RegionSize;
    if (region.Type == MEM_MAPPED &&
        region.BaseAddress == region.AllocationBase) {
      char name[PATH_MAX];
      if (GetMappedFileNameA(GetCurrentProcess(), region.BaseAddress, name,
                             PATH_MAX) &&
          _stricmp(name, source_name) == 0) {
        uintptr_t view_end = next;
        MEMORY_BASIC_INFORMATION tail{};
        while (VirtualQuery(reinterpret_cast<void*>(view_end), &tail,
                            sizeof(tail)) &&
               tail.AllocationBase == region.AllocationBase) {
          view_end =
              reinterpret_cast<uintptr_t>(tail.BaseAddress) + tail.RegionSize;
        }
        const uintptr_t base =
            reinterpret_cast<uintptr_t>(region.AllocationBase);
        if (view_end - base >= builder->source_size_) {
          builder->mappings_.push_back({base, base + builder->source_size_, 0});
        }
      }
    }
    if (next <= cursor) break;
    cursor = next;
  }
#else
  // The mappings of the file in this process: "begin-end perms offset
  // major:minor inode path". The device numbers of the listing can differ
  // from st_dev (overlay and btrfs mounts), so the mappings are matched by
  // path and inode.
  FILE* maps = std::fopen("/proc/self/maps", "r");
  if (maps == nullptr) {
    return Error(kLiteRtStatusErrorNotFound,
                 "The memory mappings of this process are not readable");
  }
  char line[PATH_MAX + 256];
  while (std::fgets(line, sizeof(line), maps) != nullptr) {
    unsigned long long begin = 0;
    unsigned long long end = 0;
    unsigned long long offset = 0;
    unsigned long long inode = 0;
    int path_start = 0;
    if (std::sscanf(line, "%llx-%llx %*4s %llx %*x:%*x %llu %n", &begin, &end,
                    &offset, &inode, &path_start) != 4 ||
        path_start == 0 ||
        inode != static_cast<unsigned long long>(stat_buffer.st_ino)) {
      continue;
    }
    std::string path(line + path_start);
    while (!path.empty() && (path.back() == '\n' || path.back() == ' ')) {
      path.pop_back();
    }
    if (path != builder->source_path_) {
      continue;
    }
    builder->mappings_.push_back(
        {static_cast<uintptr_t>(begin), static_cast<uintptr_t>(end), offset});
  }
  std::fclose(maps);
#endif
  if (builder->mappings_.empty()) {
    return Error(kLiteRtStatusErrorNotFound,
                 "The model file is not memory-mapped in this process: " +
                     builder->source_path_);
  }
  return builder;
}

TensorRtWeightStoreBuilder::~TensorRtWeightStoreBuilder() {
  if (source_fd_ >= 0) {
    close(source_fd_);
  }
}

bool TensorRtWeightStoreBuilder::EqualsSource(absl::Span<const uint8_t> bytes,
                                              uint64_t offset) const {
  std::vector<uint8_t> file(bytes.size());
  for (size_t read = 0; read < file.size();) {
    const ssize_t result =
        pread(source_fd_, file.data() + read, file.size() - read,
              static_cast<int64_t>(offset + read));
    if (result < 0 && errno == EINTR) {
      continue;
    }
    if (result <= 0) {
      return false;
    }
    read += static_cast<size_t>(result);
  }
  return std::memcmp(file.data(), bytes.data(), bytes.size()) == 0;
}

bool TensorRtWeightStoreBuilder::ReadSource(uint64_t offset, uint8_t* out,
                                            size_t size) {
  for (size_t read = 0; read < size;) {
    const ssize_t result = pread(source_fd_, out + read, size - read,
                                 static_cast<int64_t>(offset + read));
    if (result < 0 && errno == EINTR) {
      continue;
    }
    if (result <= 0) {
      return false;
    }
    read += static_cast<size_t>(result);
  }
  content_stats_.bytes_read += size;
  return true;
}

bool TensorRtWeightStoreBuilder::ProbeContent(
    uint64_t offset, uint64_t size, TensorRtArtifactFingerprint& probe,
    bool& whole) {
  std::vector<uint8_t>& buffer = content_buffers_[0];
  buffer.resize(kDigestBytes + kContentChunkBytes);
  whole = size <= kProbeBytes;
  if (whole) {
    if (!ReadSource(offset, buffer.data(), static_cast<size_t>(size))) {
      return false;
    }
    probe = content_digest_(buffer.data(), static_cast<size_t>(size));
    return true;
  }
  // Members of one size are probed at the same places, so that members of
  // the same content get the same probe.
  const uint64_t stride = (size - kProbeBlockBytes) / (kProbeBlocks - 1);
  for (uint64_t block = 0; block < kProbeBlocks; ++block) {
    const uint64_t at =
        block + 1 == kProbeBlocks ? size - kProbeBlockBytes : block * stride;
    if (!ReadSource(offset + at, buffer.data() + block * kProbeBlockBytes,
                    kProbeBlockBytes)) {
      return false;
    }
  }
  probe = content_digest_(buffer.data(), kProbeBytes);
  return true;
}

bool TensorRtWeightStoreBuilder::DigestContent(
    uint64_t offset, uint64_t size, TensorRtArtifactFingerprint& digest) {
  std::vector<uint8_t>& buffer = content_buffers_[0];
  buffer.resize(kDigestBytes + kContentChunkBytes);
  TensorRtArtifactFingerprint chained;
  for (uint64_t done = 0; done < size;) {
    const size_t bytes = static_cast<size_t>(
        std::min<uint64_t>(size - done, kContentChunkBytes));
    std::memcpy(buffer.data(), &chained.low, sizeof(uint64_t));
    std::memcpy(buffer.data() + sizeof(uint64_t), &chained.high,
                sizeof(uint64_t));
    if (!ReadSource(offset + done, buffer.data() + kDigestBytes, bytes)) {
      return false;
    }
    chained = content_digest_(buffer.data(), kDigestBytes + bytes);
    done += bytes;
  }
  digest = chained;
  return true;
}

bool TensorRtWeightStoreBuilder::SameContent(uint64_t first, uint64_t second,
                                             uint64_t size) {
  for (auto& buffer : content_buffers_) {
    buffer.resize(kDigestBytes + kContentChunkBytes);
  }
  for (uint64_t done = 0; done < size;) {
    const size_t bytes = static_cast<size_t>(
        std::min<uint64_t>(size - done, kContentChunkBytes));
    if (!ReadSource(first + done, content_buffers_[0].data(), bytes) ||
        !ReadSource(second + done, content_buffers_[1].data(), bytes) ||
        std::memcmp(content_buffers_[0].data(), content_buffers_[1].data(),
                    bytes) != 0) {
      return false;
    }
    done += bytes;
  }
  return true;
}

uint64_t TensorRtWeightStoreBuilder::SharedOffset(uint64_t offset,
                                                  uint64_t size) {
  const auto [seen, inserted] =
      shared_offsets_.try_emplace({offset, size}, offset);
  if (!inserted) {
    return seen->second;
  }
  ++content_stats_.members;
  const auto started = std::chrono::steady_clock::now();
  const uint64_t shared = FindSharedOffset(offset, size);
  const auto elapsed = std::chrono::steady_clock::now() - started;
  content_stats_.microseconds += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
  if (shared != offset) {
    seen->second = shared;
    ++content_stats_.shared_members;
    content_stats_.shared_bytes += size;
  }
  return shared;
}

uint64_t TensorRtWeightStoreBuilder::FindSharedOffset(uint64_t offset,
                                                      uint64_t size) {
  // A member can only repeat one of its size. Most members of a size differ
  // (the weights of the layers of a model), which a probe of a few blocks
  // tells without reading them. Members with the same probe are told apart
  // by a digest of all their bytes, computed once per member; and members
  // with the same digest are one only if their bytes compare equal. A member
  // that cannot be read is not shared.
  TensorRtArtifactFingerprint probe;
  bool whole = false;
  if (!ProbeContent(offset, size, probe, whole)) {
    return offset;
  }
  // The probe of a member that was probed whole is the digest of its bytes.
  Content added;
  added.offset = offset;
  added.has_digest = whole;
  added.digest = probe;
  std::vector<Content>& same_probe = contents_[{size, probe.low, probe.high}];
  for (Content& earlier : same_probe) {
    if (!added.has_digest) {
      if (!DigestContent(offset, size, added.digest)) {
        return offset;
      }
      added.has_digest = true;
    }
    if (!earlier.has_digest) {
      if (!DigestContent(earlier.offset, size, earlier.digest)) {
        continue;
      }
      earlier.has_digest = true;
    }
    if (!(earlier.digest == added.digest) ||
        !SameContent(earlier.offset, offset, size)) {
      continue;
    }
    return earlier.offset;
  }
  same_probe.push_back(added);
  return offset;
}

Expected<uint64_t> TensorRtWeightStoreBuilder::SharedSourceOffset(
    absl::Span<const uint8_t> bytes) {
  LITERT_ASSIGN_OR_RETURN(const uint64_t offset, SourceOffset(bytes));
  return share_identical_content_ ? SharedOffset(offset, bytes.size()) : offset;
}

Expected<uint64_t> TensorRtWeightStoreBuilder::SourceOffset(
    absl::Span<const uint8_t> bytes) const {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(bytes.data());
  const uintptr_t end = begin + bytes.size();
  const Mapping* mapping = nullptr;
  for (const Mapping& candidate : mappings_) {
    if (begin >= candidate.begin && end <= candidate.end) {
      mapping = &candidate;
      break;
    }
  }
  if (bytes.empty() || mapping == nullptr) {
    return Error(kLiteRtStatusErrorNotFound,
                 "The weights are not a view of the model file");
  }
  const uint64_t offset = mapping->file_offset + (begin - mapping->begin);
  if (bytes.size() > source_size_ || offset > source_size_ - bytes.size()) {
    return Error(kLiteRtStatusErrorNotFound,
                 "The weights lie past the end of the model file");
  }
  // A private mapping may hold pages the process wrote to. The page map
  // tells which without touching the weights: a present page of the file is
  // flagged as a file page, a written one is anonymous memory, possibly
  // swapped out. A written page can still hold what the file holds, when
  // other bytes of the page were written or the same bytes were written
  // back, so its part of the weights is compared with the file.
#ifdef _WIN32
  // A copy-on-write view may hold pages the process wrote to. The working
  // set information tells which without touching the weights: a page that
  // still is the file's is shared, resident or not, and a written one is a
  // private copy, wherever it was moved to. Pages under a page table that
  // was never made, most of a large view that nothing touched, come without
  // any information; one of them could only have been written if its page
  // table was paged out since, and a written page reads PAGE_READWRITE (or
  // whatever the view gave it, for a view mapped writable), so the
  // protection of those pages is checked instead: a page that still reads as
  // its view gave it, or read-only or copy-on-write, is the file's. LiteRT
  // makes the unwritten pages of a copy-on-write model view read-only and
  // turns the ones it writes to copy-on-write again
  // (litert/runtime/model_buffer_writes.h). A written page can still hold what
  // the file holds, when other bytes of the page were written or the same bytes
  // were written back, so its part of the weights is compared with the file.
  // Without the information every page is compared.
  const uint64_t page_size = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  const uint64_t first_page = begin / page_size;
  const uint64_t last_page = (end - 1) / page_size;
  std::vector<PSAPI_WORKING_SET_EX_INFORMATION> entries(
      std::min<uint64_t>(last_page - first_page + 1, 1 << 15));
  // The region of pages with the same protection that the last page without
  // working set information was in.
  MEMORY_BASIC_INFORMATION region{};
  uintptr_t region_end = 0;
  bool unmodified = true;
  for (uint64_t page = first_page; page <= last_page && unmodified;) {
    const uint64_t count =
        std::min<uint64_t>(last_page - page + 1, entries.size());
    for (uint64_t i = 0; i < count; ++i) {
      entries[i].VirtualAddress =
          reinterpret_cast<void*>((page + i) * page_size);
    }
    const bool queried =
        QueryWorkingSetEx(GetCurrentProcess(), entries.data(),
                          static_cast<DWORD>(count * sizeof(entries[0])));
    for (uint64_t i = 0; i < count && unmodified; ++i) {
      const uintptr_t address = (page + i) * page_size;
      const PSAPI_WORKING_SET_EX_BLOCK& attributes =
          entries[i].VirtualAttributes;
      if (queried &&
          (attributes.Valid ? attributes.Shared : attributes.Invalid.Shared)) {
        continue;
      }
      if (queried && attributes.Flags == 0) {
        if (address >= region_end &&
            VirtualQuery(reinterpret_cast<const void*>(address), &region,
                         sizeof(region)) != 0) {
          region_end = reinterpret_cast<uintptr_t>(region.BaseAddress) +
                       region.RegionSize;
        }
        if (address < region_end && region.Type == MEM_MAPPED &&
            (region.Protect == region.AllocationProtect ||
             region.Protect == PAGE_READONLY ||
             region.Protect == PAGE_WRITECOPY)) {
          continue;
        }
      }
      const uintptr_t part_begin = std::max<uintptr_t>(address, begin);
      const uintptr_t part_end = std::min<uintptr_t>(address + page_size, end);
      unmodified = EqualsSource(
          {reinterpret_cast<const uint8_t*>(part_begin), part_end - part_begin},
          offset + (part_begin - begin));
    }
    page += count;
  }
#else
  const int pagemap = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
  if (pagemap < 0) {
    return Error(kLiteRtStatusErrorNotFound,
                 "The page map of this process is not readable");
  }
  const uint64_t page_size = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  constexpr uint64_t kPresent = 1ull << 63;
  constexpr uint64_t kSwapped = 1ull << 62;
  constexpr uint64_t kFilePage = 1ull << 61;
  const uint64_t first_page = begin / page_size;
  const uint64_t last_page = (end - 1) / page_size;
  std::vector<uint64_t> entries(
      std::min<uint64_t>(last_page - first_page + 1, 1 << 15));
  bool unmodified = true;
  for (uint64_t page = first_page; page <= last_page && unmodified;) {
    const uint64_t count =
        std::min<uint64_t>(last_page - page + 1, entries.size());
    const ssize_t wanted = static_cast<ssize_t>(count * sizeof(uint64_t));
    if (pread(pagemap, entries.data(), wanted,
              static_cast<int64_t>(page * sizeof(uint64_t))) != wanted) {
      unmodified = false;
      break;
    }
    for (uint64_t i = 0; i < count; ++i) {
      if ((entries[i] & kSwapped) == 0 &&
          ((entries[i] & kPresent) == 0 || (entries[i] & kFilePage) != 0)) {
        continue;
      }
      const uintptr_t part_begin =
          std::max<uintptr_t>((page + i) * page_size, begin);
      const uintptr_t part_end =
          std::min<uintptr_t>((page + i + 1) * page_size, end);
      if (!EqualsSource({reinterpret_cast<const uint8_t*>(part_begin),
                         part_end - part_begin},
                        offset + (part_begin - begin))) {
        unmodified = false;
        break;
      }
    }
    page += count;
  }
  close(pagemap);
#endif
  if (!unmodified) {
    return Error(kLiteRtStatusErrorNotFound,
                 "The weights were modified after the model file was mapped");
  }
  return offset;
}

Expected<TensorRtWeightLocation> TensorRtWeightStoreBuilder::Add(
    absl::Span<const absl::Span<const uint8_t>> members) {
  std::vector<TensorRtWeightMember> unaligned;
  unaligned.reserve(members.size());
  for (const auto& member : members) {
    unaligned.push_back({member, 1});
  }
  LITERT_ASSIGN_OR_RETURN(const TensorRtWeightPlacement placement,
                          AddAligned(unaligned));
  return TensorRtWeightLocation{placement.segment, placement.offsets[0]};
}

Expected<TensorRtWeightPlacement> TensorRtWeightStoreBuilder::AddAligned(
    absl::Span<const TensorRtWeightMember> members) {
  if (members.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "A launch needs at least one weight buffer");
  }
  for (const auto& member : members) {
    if (member.alignment == 0 ||
        (member.alignment & (member.alignment - 1)) != 0 ||
        member.alignment > kEntryAlignment) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid alignment of a weight buffer");
    }
  }
  std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> key;
  key.reserve(members.size());
  // Of the launch, with the padding between its members.
  uint64_t bytes = 0;
  for (const auto& member : members) {
    LITERT_ASSIGN_OR_RETURN(const uint64_t offset,
                            SharedSourceOffset(member.bytes));
    bytes = RoundUp(bytes, member.alignment);
    key.emplace_back(offset, member.bytes.size(), bytes);
    bytes += member.bytes.size();
  }
  // A launch starts at a multiple of kEntryAlignment, which every alignment
  // divides: a member's place in its launch decides its alignment.
  const auto placement = [&key](const TensorRtWeightLocation& location) {
    TensorRtWeightPlacement placed;
    placed.segment = location.segment;
    placed.offsets.reserve(key.size());
    for (const auto& member : key) {
      placed.offsets.push_back(location.offset + std::get<2>(member));
    }
    return placed;
  };
  if (const auto found = locations_.find(key); found != locations_.end()) {
    return placement(found->second);
  }
  const uint64_t aligned = RoundUp(bytes, kEntryAlignment);
  if (has_open_segment_ && fill_ + aligned > segment_bytes_) {
    CloseOpenSegment();
  }
  if (!has_open_segment_) {
    segments_.emplace_back();
    has_open_segment_ = true;
    fill_ = 0;
  }
  Segment& segment = segments_.back();
  const TensorRtWeightLocation location = {
      static_cast<uint32_t>(segments_.size() - 1), fill_};
  for (const auto& [source_offset, size, in_launch] : key) {
    const uint64_t offset = fill_ + in_launch;
    // Pieces that continue each other in the file and the segment are one.
    if (!segment.pieces.empty() &&
        segment.pieces.back().source_offset + segment.pieces.back().size ==
            source_offset &&
        segment.pieces.back().segment_offset + segment.pieces.back().size ==
            offset) {
      segment.pieces.back().size += size;
    } else {
      segment.pieces.push_back({source_offset, size, offset});
    }
  }
  fill_ += aligned;
  if (fill_ >= segment_bytes_) {
    CloseOpenSegment();
  }
  TensorRtWeightPlacement placed = placement(location);
  locations_.emplace(std::move(key), location);
  return placed;
}

void TensorRtWeightStoreBuilder::EndPartition() { CloseOpenSegment(); }

void TensorRtWeightStoreBuilder::CloseOpenSegment() {
  if (!has_open_segment_) {
    return;
  }
  Segment& segment = segments_.back();
  segment.size = RoundUp(fill_, granule_);
  segment.closed = true;
  std::string description;
  description.reserve(source_path_.size() + 64 + segment.pieces.size() * 24);
  description += source_path_;
  AppendKey(description, source_size_);
  AppendKey(description, source_identity_.device);
  AppendKey(description, source_identity_.inode);
  AppendKey(description, source_identity_.mtime_seconds);
  AppendKey(description, source_identity_.mtime_nanoseconds);
  AppendKey(description, source_identity_.ctime_seconds);
  AppendKey(description, source_identity_.ctime_nanoseconds);
  AppendKey(description, segment.size);
  for (const auto& piece : segment.pieces) {
    AppendKey(description, piece.source_offset);
    AppendKey(description, piece.size);
    AppendKey(description, piece.segment_offset);
  }
  segment.key =
      FingerprintTensorRtArtifact(description.data(), description.size());
  has_open_segment_ = false;
  fill_ = 0;
}

}  // namespace litert::nvidia
