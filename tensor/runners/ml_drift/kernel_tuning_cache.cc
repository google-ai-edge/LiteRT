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

#include "tensor/runners/ml_drift/kernel_tuning_cache.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstdio>
#else
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/ml_drift_tuning_config.h"
#include "tensor/runners/ml_drift/cache_file_util.h"
#include "tensor/runners/ml_drift/persistent_weight_cache.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {
namespace {

constexpr uint32_t kCacheMagic = 0x43544B4Cu;  // "LKTC" little-endian.
constexpr size_t kHeaderPrefixBytes = 36;
constexpr size_t kHeaderBytes = 40;
constexpr size_t kRecordBytes = 52;
static_assert(
    kHeaderBytes + KernelTuningTable::kMaxEntries * kRecordBytes <=
        kKernelTuningCacheMaxFileBytes,
    "Full KernelTuningTable must fit within kKernelTuningCacheMaxFileBytes");

uint32_t ComputeCacheCrc(absl::string_view header_prefix,
                         absl::string_view payload) {
  return static_cast<uint32_t>(
      absl::ExtendCrc32c(absl::ComputeCrc32c(header_prefix), payload));
}

void AppendU8(std::string& out, uint8_t v) {
  out.push_back(static_cast<char>(v));
}

void AppendU16(std::string& out, uint16_t v) {
  out.push_back(static_cast<char>(v & 0xFFu));
  out.push_back(static_cast<char>((v >> 8) & 0xFFu));
}

void AppendU32(std::string& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<char>((v >> (i * 8)) & 0xFFu));
  }
}

void AppendU64(std::string& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<char>((v >> (i * 8)) & 0xFFu));
  }
}

uint8_t ReadU8(absl::string_view p, size_t& off) {
  return static_cast<uint8_t>(static_cast<unsigned char>(p[off++]));
}

uint16_t ReadU16(absl::string_view p, size_t& off) {
  const uint16_t lo = ReadU8(p, off);
  const uint16_t hi = ReadU8(p, off);
  return static_cast<uint16_t>(lo | (hi << 8));
}

uint32_t ReadU32(absl::string_view p, size_t& off) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<uint32_t>(ReadU8(p, off)) << (i * 8);
  }
  return v;
}

uint64_t ReadU64(absl::string_view p, size_t& off) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(ReadU8(p, off)) << (i * 8);
  }
  return v;
}

#if defined(_WIN32)
absl::Status WindowsOpenError(absl::string_view action, absl::string_view path,
                              DWORD err) {
  if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
    return absl::NotFoundError(absl::StrCat(action, " ", path, ": not found"));
  }
  if (err == ERROR_ACCESS_DENIED) {
    return absl::PermissionDeniedError(
        absl::StrCat(action, " ", path, ": error ", err));
  }
  if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) {
    return absl::AlreadyExistsError(
        absl::StrCat(action, " ", path, ": error ", err));
  }
  return absl::UnavailableError(
      absl::StrCat(action, " ", path, ": error ", err));
}
#else
absl::Status WriteAll(int fd, const char* data, size_t size) {
  size_t written = 0;
  while (written < size) {
    const ssize_t n = ::write(fd, data + written, size - written);
    if (n < 0) {
      if (errno == EINTR) continue;
      return absl::ErrnoToStatus(errno, "Failed writing kernel tuning cache");
    }
    if (n == 0) {
      return absl::UnavailableError("Zero-progress write to kernel tuning cache");
    }
    written += static_cast<size_t>(n);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::string> ReadAllBounded(int fd, size_t max_bytes) {
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    return absl::ErrnoToStatus(errno, "Failed to stat kernel tuning cache");
  }
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > max_bytes) {
    return absl::DataLossError("Kernel tuning cache exceeds maximum file size");
  }
  std::string buf(static_cast<size_t>(st.st_size), '\0');
  size_t total = 0;
  while (total < buf.size()) {
    const ssize_t n = ::read(fd, buf.data() + total, buf.size() - total);
    if (n < 0) {
      if (errno == EINTR) continue;
      return absl::ErrnoToStatus(errno, "Failed reading kernel tuning cache");
    }
    if (n == 0) break;
    total += static_cast<size_t>(n);
  }
  buf.resize(total);
  return buf;
}
#endif

absl::StatusOr<KernelTuningTable> DeserializeKernelTuningTable(
    absl::string_view raw, const TuningDeviceIdentity& expected_device) {
  if (raw.size() < kHeaderBytes) {
    return absl::DataLossError("Kernel tuning cache header is truncated");
  }
  size_t off = 0;
  const uint32_t magic = ReadU32(raw, off);
  const uint32_t format_version = ReadU32(raw, off);
  const uint32_t schema_version = ReadU32(raw, off);
  const uint32_t flags = ReadU32(raw, off);
  const uint64_t device_id = ReadU64(raw, off);
  const uint64_t driver_id = ReadU64(raw, off);
  const uint32_t entry_count = ReadU32(raw, off);
  const uint32_t expected_crc = ReadU32(raw, off);
  if (magic != kCacheMagic) {
    return absl::DataLossError("Kernel tuning cache has invalid magic");
  }
  const uint32_t actual_crc = ComputeCacheCrc(raw.substr(0, kHeaderPrefixBytes),
                                              raw.substr(kHeaderBytes));
  if (actual_crc != expected_crc) {
    return absl::DataLossError("Kernel tuning cache CRC32C mismatch");
  }
  if (format_version != kKernelTuningCacheFormatVersion || flags != 0) {
    return absl::FailedPreconditionError(
        "Kernel tuning cache format version is incompatible");
  }
  if (schema_version != kKernelTuningSchemaVersion) {
    return absl::FailedPreconditionError(
        "Kernel tuning cache schema version mismatch");
  }
  if (device_id != expected_device.device_id ||
      driver_id != expected_device.driver_id) {
    return absl::FailedPreconditionError(
        "Kernel tuning cache device or driver mismatch");
  }
  if (entry_count > KernelTuningTable::kMaxEntries) {
    return absl::DataLossError("Kernel tuning cache exceeds max entry count");
  }
  const size_t expected_bytes =
      kHeaderBytes + static_cast<size_t>(entry_count) * kRecordBytes;
  if (raw.size() != expected_bytes) {
    return absl::DataLossError("Kernel tuning cache size mismatch");
  }

  KernelTuningTable table;
  KernelTuningKey prev_key;
  for (uint32_t i = 0; i < entry_count; ++i) {
    KernelTuningKey key;
    key.op_kind = static_cast<KernelTuningOpKind>(ReadU8(raw, off));
    key.weight_dtype = ReadU8(raw, off);
    key.activation_dtype = ReadU8(raw, off);
    key.precision = ReadU8(raw, off);
    key.block_size = ReadU32(raw, off);
    key.dim0 = ReadU32(raw, off);
    key.dim1 = ReadU32(raw, off);
    key.dim2 = ReadU32(raw, off);
    key.dim3 = ReadU32(raw, off);
    key.dim4 = ReadU32(raw, off);
    key.kernel_schema_version = ReadU32(raw, off);

    KernelTuningConfig cfg;
    cfg.fc_variant = static_cast<FcKernelVariant>(ReadU8(raw, off));
    cfg.fc_tiled_preset = static_cast<FcTiledPreset>(ReadU8(raw, off));
    cfg.sdpa_prefill_family =
        static_cast<SdpaPrefillFamily>(ReadU8(raw, off));
    cfg.sdpa_flash_q_per_thread = ReadU8(raw, off);
    cfg.sdpa_flash_threads = ReadU16(raw, off);
    cfg.sdpa_flash_threads_per_row = ReadU16(raw, off);
    cfg.sdpa_flash_key_block = ReadU16(raw, off);
    cfg.sdpa_decode_family = static_cast<SdpaDecodeFamily>(ReadU8(raw, off));
    cfg.sdpa_decode_heads = ReadU8(raw, off);
    cfg.sdpa_decode_splits = ReadU16(raw, off);
    cfg.moe_mode = static_cast<MoeKernelMode>(ReadU8(raw, off));
    const uint8_t reserved = ReadU8(raw, off);
    cfg.moe_wg_size = ReadU16(raw, off);
    const uint16_t reserved16 = ReadU16(raw, off);
    if (reserved != 0 || reserved16 != 0) {
      return absl::DataLossError("Kernel tuning cache has non-zero padding");
    }
    if ((i > 0 && !(prev_key < key)) || !table.Insert(key, cfg)) {
      return absl::DataLossError(
          "Kernel tuning cache contains invalid, out-of-order, or duplicate "
          "entry");
    }
    prev_key = key;
  }
  return table;
}

std::string SerializeKernelTuningTable(const TuningDeviceIdentity& device,
                                       const KernelTuningTable& table) {
  using Entry = std::pair<KernelTuningKey, KernelTuningConfig>;
  std::vector<Entry> sorted;
  sorted.reserve(table.size());
  for (const auto& kv : table.entries()) {
    sorted.emplace_back(kv.first, kv.second);
  }
  absl::c_sort(sorted, [](const Entry& a, const Entry& b) {
    return a.first < b.first;
  });

  std::string payload;
  payload.reserve(sorted.size() * kRecordBytes);
  for (const auto& [key, cfg] : sorted) {
    // 32-byte key.
    AppendU8(payload, static_cast<uint8_t>(key.op_kind));
    AppendU8(payload, key.weight_dtype);
    AppendU8(payload, key.activation_dtype);
    AppendU8(payload, key.precision);
    AppendU32(payload, key.block_size);
    AppendU32(payload, key.dim0);
    AppendU32(payload, key.dim1);
    AppendU32(payload, key.dim2);
    AppendU32(payload, key.dim3);
    AppendU32(payload, key.dim4);
    AppendU32(payload, key.kernel_schema_version);
    // 20-byte config.
    AppendU8(payload, static_cast<uint8_t>(cfg.fc_variant));
    AppendU8(payload, static_cast<uint8_t>(cfg.fc_tiled_preset));
    AppendU8(payload, static_cast<uint8_t>(cfg.sdpa_prefill_family));
    AppendU8(payload, cfg.sdpa_flash_q_per_thread);
    AppendU16(payload, cfg.sdpa_flash_threads);
    AppendU16(payload, cfg.sdpa_flash_threads_per_row);
    AppendU16(payload, cfg.sdpa_flash_key_block);
    AppendU8(payload, static_cast<uint8_t>(cfg.sdpa_decode_family));
    AppendU8(payload, cfg.sdpa_decode_heads);
    AppendU16(payload, cfg.sdpa_decode_splits);
    AppendU8(payload, static_cast<uint8_t>(cfg.moe_mode));
    AppendU8(payload, 0);
    AppendU16(payload, cfg.moe_wg_size);
    AppendU16(payload, 0);
  }
  std::string out;
  out.reserve(kHeaderBytes + payload.size());
  AppendU32(out, kCacheMagic);
  AppendU32(out, kKernelTuningCacheFormatVersion);
  AppendU32(out, kKernelTuningSchemaVersion);
  AppendU32(out, 0);
  AppendU64(out, device.device_id);
  AppendU64(out, device.driver_id);
  AppendU32(out, static_cast<uint32_t>(sorted.size()));
  const uint32_t crc = ComputeCacheCrc(out, payload);
  AppendU32(out, crc);
  out.append(payload);
  return out;
}

}  // namespace

std::string FormatTuningDeviceKey(absl::string_view api, uint64_t device_id,
                                  uint64_t driver_id) {
  return absl::StrCat(api, ":", device_id, ":", driver_id);
}

TuningDeviceIdentity ComputeTuningDeviceIdentity(
    absl::string_view api, absl::string_view vendor_name,
    absl::string_view device_name, absl::string_view capability,
    absl::string_view driver_version, absl::string_view platform_version) {
  // `WeightCacheIdentifier` includes `PersistentWeightCache::kFormatVersion`,
  // so bumping the weight-cache format version also rotates tuning cache IDs.
  const uint64_t device_id =
      WeightCacheIdentifier(vendor_name, device_name, capability);
  const uint64_t driver_id =
      WeightCacheIdentifier(api, driver_version, platform_version);
  return TuningDeviceIdentity{
      .device_id = device_id,
      .driver_id = driver_id,
      .formatted = FormatTuningDeviceKey(api, device_id, driver_id),
  };
}

absl::StatusOr<KernelTuningTable> LoadKernelTuningCache(
    absl::string_view path, const TuningDeviceIdentity& expected_device) {
  if (path.empty()) {
    return absl::InvalidArgumentError("Kernel tuning cache path is empty");
  }
  std::string bytes;
#if defined(_WIN32)
  const std::string path_str(path);
  const HANDLE handle = ::CreateFileA(
      path_str.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
      /*lpSecurityAttributes=*/nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
      /*hTemplateFile=*/nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    return WindowsOpenError("Failed to open kernel tuning cache", path,
                            ::GetLastError());
  }
  absl::Cleanup close_handle = [handle] { ::CloseHandle(handle); };
  LARGE_INTEGER file_size{};
  if (!::GetFileSizeEx(handle, &file_size)) {
    return absl::UnavailableError(
        absl::StrCat("Failed to stat kernel tuning cache ", path, ": error ",
                     ::GetLastError()));
  }
  if (file_size.QuadPart < 0 ||
      static_cast<uint64_t>(file_size.QuadPart) >
          kKernelTuningCacheMaxFileBytes) {
    return absl::DataLossError("Kernel tuning cache exceeds maximum file size");
  }
  bytes.resize(static_cast<size_t>(file_size.QuadPart));
  size_t total = 0;
  while (total < bytes.size()) {
    DWORD got = 0;
    const DWORD to_read = static_cast<DWORD>(bytes.size() - total);
    if (!::ReadFile(handle, bytes.data() + total, to_read, &got,
                    /*lpOverlapped=*/nullptr)) {
      return absl::UnavailableError(
          absl::StrCat("Failed reading kernel tuning cache ", path, ": error ",
                       ::GetLastError()));
    }
    if (got == 0) break;
    total += got;
  }
  bytes.resize(total);
#else
  LRT_TENSOR_ASSIGN_OR_RETURN(ValidatedParentDir dir,
                              OpenValidatedParentDir(path));
  absl::Cleanup close_dir = [&] { ::close(dir.fd); };
  LRT_TENSOR_ASSIGN_OR_RETURN(
      int fd, OpenValidatedCacheFileForRead(dir.fd, dir.file_name, path));
  absl::Cleanup close_fd = [&] { ::close(fd); };
  LRT_TENSOR_ASSIGN_OR_RETURN(
      bytes, ReadAllBounded(fd, kKernelTuningCacheMaxFileBytes));
#endif
  return DeserializeKernelTuningTable(bytes, expected_device);
}

absl::Status SaveKernelTuningCache(absl::string_view path,
                                   const TuningDeviceIdentity& device,
                                   const KernelTuningTable& table) {
  if (path.empty()) {
    return absl::InvalidArgumentError("Kernel tuning cache path is empty");
  }
  if (table.size() > KernelTuningTable::kMaxEntries) {
    return absl::InvalidArgumentError(
        "Kernel tuning table exceeds max entry count");
  }

  const std::string out = SerializeKernelTuningTable(device, table);
  if (out.size() > kKernelTuningCacheMaxFileBytes) {
    return absl::ResourceExhaustedError(
        "Kernel tuning cache exceeds maximum file size");
  }

#if defined(_WIN32)
  const std::string tmp_path = absl::StrCat(path, ".tmp.", RandomTempSuffix());
  const HANDLE handle = ::CreateFileA(
      tmp_path.c_str(), GENERIC_WRITE, /*dwShareMode=*/0,
      /*lpSecurityAttributes=*/nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
      /*hTemplateFile=*/nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    return WindowsOpenError("Failed creating temp kernel tuning cache",
                            tmp_path, ::GetLastError());
  }
  bool keep_tmp = false;
  absl::Cleanup cleanup_tmp = [&] {
    if (!keep_tmp) std::remove(tmp_path.c_str());
  };
  absl::Status status = absl::OkStatus();
  size_t written = 0;
  while (written < out.size()) {
    DWORD chunk = 0;
    const DWORD to_write = static_cast<DWORD>(out.size() - written);
    if (!::WriteFile(handle, out.data() + written, to_write, &chunk,
                     /*lpOverlapped=*/nullptr)) {
      status = absl::UnavailableError(
          absl::StrCat("Failed writing temp kernel tuning cache ", tmp_path,
                       ": error ", ::GetLastError()));
      break;
    }
    if (chunk == 0) {
      status = absl::UnavailableError(absl::StrCat(
          "Zero-progress write to temp kernel tuning cache ", tmp_path));
      break;
    }
    written += chunk;
  }
  if (status.ok() && !::FlushFileBuffers(handle)) {
    status = absl::UnavailableError(
        absl::StrCat("Failed flushing temp kernel tuning cache ", tmp_path,
                     ": error ", ::GetLastError()));
  }
  if (!::CloseHandle(handle) && status.ok()) {
    status = absl::UnavailableError(
        absl::StrCat("Failed closing temp kernel tuning cache ", tmp_path,
                     ": error ", ::GetLastError()));
  }
  if (!status.ok()) return status;
  if (!::MoveFileExA(tmp_path.c_str(), std::string(path).c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    return absl::UnavailableError(
        absl::StrCat("Failed replacing kernel tuning cache ", path, ": error ",
                     ::GetLastError()));
  }
  keep_tmp = true;
  return absl::OkStatus();
#else
  LRT_TENSOR_ASSIGN_OR_RETURN(ValidatedParentDir dir,
                              OpenValidatedParentDir(path));
  absl::Cleanup close_dir = [&] { ::close(dir.fd); };
  // Validate any pre-existing target before creating or renaming a temp file
  // over it (matching `PersistentWeightCache::Open`), refusing symlinks,
  // non-regular files, and files owned or writable by other users.
  const absl::StatusOr<int> existing_fd =
      OpenValidatedCacheFileForRead(dir.fd, dir.file_name, path);
  if (existing_fd.ok()) {
    ::close(*existing_fd);
  } else if (!absl::IsNotFound(existing_fd.status())) {
    if (absl::IsPermissionDenied(existing_fd.status())) {
      return existing_fd.status();
    }
    return absl::PermissionDeniedError(existing_fd.status().message());
  }
  const std::string tmp_name =
      absl::StrCat(dir.file_name, ".tmp.", RandomTempSuffix());
  const int fd = ::openat(dir.fd, tmp_name.c_str(),
                          O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                          0600);
  if (fd < 0) {
    return absl::ErrnoToStatus(errno, "Failed creating temp kernel tuning cache");
  }
  bool keep_tmp = false;
  absl::Cleanup cleanup_tmp = [&] {
    if (!keep_tmp) ::unlinkat(dir.fd, tmp_name.c_str(), 0);
  };
  absl::Status status = WriteAll(fd, out.data(), out.size());
  if (status.ok() && ::fsync(fd) != 0) {
    status = absl::ErrnoToStatus(errno, "Failed syncing kernel tuning cache");
  }
  if (::close(fd) != 0 && status.ok()) {
    status = absl::ErrnoToStatus(errno, "Failed closing kernel tuning cache");
  }
  if (!status.ok()) return status;
  if (::renameat(dir.fd, tmp_name.c_str(), dir.fd, dir.file_name.c_str()) != 0) {
    return absl::ErrnoToStatus(errno, "Failed renaming kernel tuning cache");
  }
  keep_tmp = true;
  return absl::OkStatus();
#endif
}

}  // namespace litert::tensor
