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

#include "weight_loader/streaming/expert_bank_converter.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif  // defined(_WIN32)

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/scale_validation.h"
#include "weight_loader/streaming/stream_packing.h"

namespace weight_loader::streaming {
namespace {

constexpr int kExitOk = 0;
constexpr int kExitUsage = 1;
constexpr int kExitIo = 2;
constexpr int kExitInvalidData = 3;

LiteRtStatus Fail(std::string* error, LiteRtStatus status,
                  std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return status;
}

struct CliOptions {
  std::string input_path;
  uint64_t input_offset = 0;
  std::string output_path;
  uint64_t output_offset = 0;
  std::optional<uint32_t> num_experts;
  std::optional<uint32_t> expert_ffw_dim;
  std::optional<uint32_t> latent_dim;
  uint32_t weight_bits = 2;
  std::optional<float> weight_zero_point_offset;
  uint32_t record_alignment = kMinRecordAlignment;
  std::optional<uint32_t> record_stride;
  std::optional<uint32_t> gate_packed_offset;
  std::optional<uint32_t> down_packed_offset;
  std::optional<uint32_t> gate_scale_offset;
  std::optional<uint32_t> down_scale_offset;
  bool validate_scales = true;
  std::string manifest_path;
  bool help = false;
};

constexpr const char* kUsageText =
    "Usage: convert_expert_bank_v1_to_v2 --input=PATH [--input_offset=0]\n"
    "    --output=PATH [--output_offset=0]\n"
    "    --num_experts=E --expert_ffw_dim=F --latent_dim=L\n"
    "    [--weight_bits=2] [--weight_zero_point_offset=VAL]\n"
    "    [--record_alignment=4096] [--record_stride=STRIDE]\n"
    "    [--gate_packed_offset=OFF] [--down_packed_offset=OFF]\n"
    "    [--gate_scale_offset=OFF] [--down_scale_offset=OFF]\n"
    "    [--validate_scales=true] [--manifest=PATH]\n";

bool ParseUint32(absl::string_view text, uint32_t* out) {
  if (text.empty() || text[0] == '-' || text[0] == '+') {
    return false;
  }
  uint64_t wide = 0;
  if (!absl::SimpleAtoi(text, &wide) ||
      wide > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  *out = static_cast<uint32_t>(wide);
  return true;
}

bool ParseUint64(absl::string_view text, uint64_t* out) {
  if (text.empty() || text[0] == '-' || text[0] == '+') {
    return false;
  }
  return absl::SimpleAtoi(text, out);
}

bool ParseBool(absl::string_view text, bool* out) {
  if (text == "true" || text == "1" || text == "yes") {
    *out = true;
    return true;
  }
  if (text == "false" || text == "0" || text == "no") {
    *out = false;
    return true;
  }
  return false;
}

bool ParseArgs(int argc, const char* const* argv, CliOptions* opts,
               std::string* error) {
  for (int i = 1; i < argc; ++i) {
    absl::string_view arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      opts->help = true;
      return true;
    }
    if (arg == "--validate_scales") {
      opts->validate_scales = true;
      continue;
    }
    if (arg == "--novalidate_scales") {
      opts->validate_scales = false;
      continue;
    }
    if (arg.size() < 3 || arg.substr(0, 2) != "--") {
      *error = absl::StrCat("unexpected argument: ", arg);
      return false;
    }
    const size_t eq = arg.find('=');
    absl::string_view key;
    absl::string_view val;
    if (eq != absl::string_view::npos) {
      key = arg.substr(2, eq - 2);
      val = arg.substr(eq + 1);
    } else {
      key = arg.substr(2);
      if (i + 1 >= argc) {
        *error = absl::StrCat("missing value for --", key);
        return false;
      }
      val = argv[++i];
    }

    auto parse_u32 = [&](std::optional<uint32_t>* dst) -> bool {
      uint32_t parsed = 0;
      if (!ParseUint32(val, &parsed)) {
        *error = absl::StrCat("invalid uint32 for --", key, ": ", val);
        return false;
      }
      *dst = parsed;
      return true;
    };

    if (key == "input") {
      opts->input_path = std::string(val);
    } else if (key == "output") {
      opts->output_path = std::string(val);
    } else if (key == "manifest") {
      opts->manifest_path = std::string(val);
    } else if (key == "input_offset") {
      if (!ParseUint64(val, &opts->input_offset)) {
        *error = absl::StrCat("invalid uint64 for --input_offset: ", val);
        return false;
      }
    } else if (key == "output_offset") {
      if (!ParseUint64(val, &opts->output_offset)) {
        *error = absl::StrCat("invalid uint64 for --output_offset: ", val);
        return false;
      }
    } else if (key == "num_experts") {
      if (!parse_u32(&opts->num_experts)) return false;
    } else if (key == "expert_ffw_dim") {
      if (!parse_u32(&opts->expert_ffw_dim)) return false;
    } else if (key == "latent_dim") {
      if (!parse_u32(&opts->latent_dim)) return false;
    } else if (key == "weight_bits") {
      if (!ParseUint32(val, &opts->weight_bits)) {
        *error = absl::StrCat("invalid uint32 for --weight_bits: ", val);
        return false;
      }
    } else if (key == "weight_zero_point_offset") {
      float parsed = 0.0f;
      if (!absl::SimpleAtof(val, &parsed)) {
        *error = absl::StrCat("invalid float for --weight_zero_point_offset: ",
                              val);
        return false;
      }
      opts->weight_zero_point_offset = parsed;
    } else if (key == "record_alignment") {
      if (!ParseUint32(val, &opts->record_alignment)) {
        *error = absl::StrCat("invalid uint32 for --record_alignment: ", val);
        return false;
      }
    } else if (key == "record_stride") {
      if (!parse_u32(&opts->record_stride)) return false;
    } else if (key == "gate_packed_offset") {
      if (!parse_u32(&opts->gate_packed_offset)) return false;
    } else if (key == "down_packed_offset") {
      if (!parse_u32(&opts->down_packed_offset)) return false;
    } else if (key == "gate_scale_offset") {
      if (!parse_u32(&opts->gate_scale_offset)) return false;
    } else if (key == "down_scale_offset") {
      if (!parse_u32(&opts->down_scale_offset)) return false;
    } else if (key == "validate_scales") {
      if (!ParseBool(val, &opts->validate_scales)) {
        *error = absl::StrCat("invalid bool for --validate_scales: ", val);
        return false;
      }
    } else {
      *error = absl::StrCat("unknown flag: --", key);
      return false;
    }
  }

  if (opts->input_path.empty() || opts->output_path.empty() ||
      !opts->num_experts.has_value() || !opts->expert_ffw_dim.has_value() ||
      !opts->latent_dim.has_value()) {
    *error =
        "required flags: --input, --output, --num_experts, --expert_ffw_dim, "
        "--latent_dim";
    return false;
  }
  if (opts->input_offset % kMinRecordAlignment != 0 ||
      opts->output_offset % kMinRecordAlignment != 0) {
    *error = "--input_offset and --output_offset must be multiples of 4096";
    return false;
  }
  return true;
}

std::atomic<uint64_t> g_temp_file_counter{0};

#if defined(_WIN32)

struct FileIdentity {
  bool valid = false;
  DWORD volume_serial = 0;
  DWORD index_high = 0;
  DWORD index_low = 0;

  bool Matches(const FileIdentity& other) const {
    return valid && other.valid && volume_serial == other.volume_serial &&
           index_high == other.index_high && index_low == other.index_low;
  }
};

struct OutputPathProbe {
  bool exists = false;
  bool is_regular = false;
  bool writable = true;
  FileIdentity id;
};

bool ProbeOutputPath(const std::string& path, OutputPathProbe* out,
                     std::string* error) {
  *out = OutputPathProbe{};
  const DWORD attrs = GetFileAttributesA(path.c_str());
  if (attrs == INVALID_FILE_ATTRIBUTES) {
    const DWORD err = GetLastError();
    if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
      return true;
    }
    *error = absl::StrCat("cannot inspect output path ", path);
    return false;
  }
  out->exists = true;
  out->is_regular = (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
  out->writable = (attrs & FILE_ATTRIBUTE_READONLY) == 0;
  if (out->is_regular) {
    const HANDLE h = CreateFileA(
        path.c_str(), /*dwDesiredAccess=*/0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      BY_HANDLE_FILE_INFORMATION info = {};
      if (GetFileInformationByHandle(h, &info)) {
        out->id.valid = true;
        out->id.volume_serial = info.dwVolumeSerialNumber;
        out->id.index_high = info.nFileIndexHigh;
        out->id.index_low = info.nFileIndexLow;
      }
      CloseHandle(h);
    }
  }
  return true;
}

std::string MakeTempOutputPath(const std::string& output_path) {
  return absl::StrCat(output_path, ".tmp.", GetCurrentProcessId(), ".",
                      g_temp_file_counter.fetch_add(1, std::memory_order_relaxed));
}

bool RemoveFileQuietly(const std::string& path) {
  return DeleteFileA(path.c_str()) != 0;
}

bool RenameReplace(const std::string& src, const std::string& dst,
                   std::string* error) {
  if (!MoveFileExA(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING)) {
    *error = absl::StrCat("failed to replace output file ", dst);
    return false;
  }
  return true;
}

class PositionalFile {
 public:
  PositionalFile() = default;
  ~PositionalFile() { Close(); }

  PositionalFile(const PositionalFile&) = delete;
  PositionalFile& operator=(const PositionalFile&) = delete;

  bool OpenRead(const std::string& path, uint64_t* file_size, FileIdentity* id,
                std::string* error) {
    handle_ = CreateFileA(
        path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) {
      *error = absl::StrCat("cannot open input file ", path);
      return false;
    }
    LARGE_INTEGER size;
    if (!GetFileSizeEx(handle_, &size) || size.QuadPart < 0) {
      *error = absl::StrCat("cannot stat input file ", path);
      Close();
      return false;
    }
    *file_size = static_cast<uint64_t>(size.QuadPart);
    *id = GetIdentity();
    return true;
  }

  bool OpenWrite(const std::string& path, bool create_new_exclusive,
                 std::string* error) {
    const DWORD disposition = create_new_exclusive ? CREATE_NEW : OPEN_ALWAYS;
    handle_ = CreateFileA(
        path.c_str(), GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        disposition, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) {
      *error = absl::StrCat("cannot open output file ", path);
      return false;
    }
    return true;
  }

  FileIdentity GetIdentity() const {
    FileIdentity id;
    if (handle_ == INVALID_HANDLE_VALUE) {
      return id;
    }
    BY_HANDLE_FILE_INFORMATION info = {};
    if (GetFileInformationByHandle(handle_, &info)) {
      id.valid = true;
      id.volume_serial = info.dwVolumeSerialNumber;
      id.index_high = info.nFileIndexHigh;
      id.index_low = info.nFileIndexLow;
    }
    return id;
  }

  LiteRtStatus ReadAt(uint64_t offset, void* dst, size_t size) const {
    auto* out = static_cast<uint8_t*>(dst);
    constexpr size_t kMaxChunk = size_t{1} << 30;
    while (size > 0) {
      const DWORD ask = static_cast<DWORD>(size < kMaxChunk ? size : kMaxChunk);
      OVERLAPPED ov = {};
      ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFu);
      ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
      DWORD got = 0;
      if (!ReadFile(handle_, out, ask, &got, &ov) || got == 0) {
        return kLiteRtStatusErrorFileIO;
      }
      out += got;
      offset += got;
      size -= got;
    }
    return kLiteRtStatusOk;
  }

  LiteRtStatus WriteAt(uint64_t offset, const void* src, size_t size) const {
    const auto* in = static_cast<const uint8_t*>(src);
    constexpr size_t kMaxChunk = size_t{1} << 30;
    while (size > 0) {
      const DWORD ask = static_cast<DWORD>(size < kMaxChunk ? size : kMaxChunk);
      OVERLAPPED ov = {};
      ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFu);
      ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
      DWORD wrote = 0;
      if (!WriteFile(handle_, in, ask, &wrote, &ov) || wrote == 0) {
        return kLiteRtStatusErrorFileIO;
      }
      in += wrote;
      offset += wrote;
      size -= wrote;
    }
    return kLiteRtStatusOk;
  }

  bool Close() {
    if (handle_ == INVALID_HANDLE_VALUE) {
      return true;
    }
    const bool ok = CloseHandle(handle_) != 0;
    handle_ = INVALID_HANDLE_VALUE;
    return ok;
  }

 private:
  HANDLE handle_ = INVALID_HANDLE_VALUE;
};

#else  // !defined(_WIN32)

struct FileIdentity {
  bool valid = false;
  dev_t dev = 0;
  ino_t ino = 0;

  bool Matches(const FileIdentity& other) const {
    return valid && other.valid && dev == other.dev && ino == other.ino;
  }
};

struct OutputPathProbe {
  bool exists = false;
  bool is_regular = false;
  bool writable = true;
  FileIdentity id;
};

bool ProbeOutputPath(const std::string& path, OutputPathProbe* out,
                     std::string* error) {
  *out = OutputPathProbe{};
  struct stat st = {};
  if (stat(path.c_str(), &st) != 0) {
    if (errno == ENOENT) {
      return true;
    }
    *error = absl::StrCat("cannot inspect output path ", path, ": ",
                          std::strerror(errno));
    return false;
  }
  out->exists = true;
  out->is_regular = S_ISREG(st.st_mode);
  out->writable = access(path.c_str(), W_OK) == 0;
  out->id.valid = true;
  out->id.dev = st.st_dev;
  out->id.ino = st.st_ino;
  return true;
}

std::string MakeTempOutputPath(const std::string& output_path) {
  return absl::StrCat(output_path, ".tmp.", static_cast<long long>(getpid()),
                      ".",
                      g_temp_file_counter.fetch_add(1, std::memory_order_relaxed));
}

bool RemoveFileQuietly(const std::string& path) {
  return unlink(path.c_str()) == 0;
}

bool RenameReplace(const std::string& src, const std::string& dst,
                   std::string* error) {
  if (std::rename(src.c_str(), dst.c_str()) != 0) {
    *error = absl::StrCat("failed to replace output file ", dst, ": ",
                          std::strerror(errno));
    return false;
  }
  return true;
}

class PositionalFile {
 public:
  PositionalFile() = default;
  ~PositionalFile() { Close(); }

  PositionalFile(const PositionalFile&) = delete;
  PositionalFile& operator=(const PositionalFile&) = delete;

  bool OpenRead(const std::string& path, uint64_t* file_size, FileIdentity* id,
                std::string* error) {
    fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
      *error = absl::StrCat("cannot open input file ", path, ": ",
                            std::strerror(errno));
      return false;
    }
    struct stat st = {};
    if (fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
      *error = absl::StrCat("input path is not a regular file: ", path);
      Close();
      return false;
    }
    *file_size = static_cast<uint64_t>(st.st_size);
    id->valid = true;
    id->dev = st.st_dev;
    id->ino = st.st_ino;
    return true;
  }

  bool OpenWrite(const std::string& path, bool create_new_exclusive,
                 std::string* error) {
    const int flags = O_WRONLY | O_CREAT | O_CLOEXEC |
                      (create_new_exclusive ? O_EXCL : 0);
    fd_ = open(path.c_str(), flags, 0644);
    if (fd_ < 0) {
      *error = absl::StrCat("cannot open output file ", path, ": ",
                            std::strerror(errno));
      return false;
    }
    return true;
  }

  FileIdentity GetIdentity() const {
    FileIdentity id;
    if (fd_ < 0) {
      return id;
    }
    struct stat st = {};
    if (fstat(fd_, &st) == 0) {
      id.valid = true;
      id.dev = st.st_dev;
      id.ino = st.st_ino;
    }
    return id;
  }

  LiteRtStatus ReadAt(uint64_t offset, void* dst, size_t size) const {
    auto* out = static_cast<uint8_t*>(dst);
    while (size > 0) {
      const ssize_t got = pread(fd_, out, size, static_cast<off_t>(offset));
      if (got < 0) {
        if (errno == EINTR) continue;
        return kLiteRtStatusErrorFileIO;
      }
      if (got == 0) {
        return kLiteRtStatusErrorFileIO;
      }
      out += got;
      offset += static_cast<uint64_t>(got);
      size -= static_cast<size_t>(got);
    }
    return kLiteRtStatusOk;
  }

  LiteRtStatus WriteAt(uint64_t offset, const void* src, size_t size) const {
    const auto* in = static_cast<const uint8_t*>(src);
    while (size > 0) {
      const ssize_t wrote = pwrite(fd_, in, size, static_cast<off_t>(offset));
      if (wrote < 0) {
        if (errno == EINTR) continue;
        return kLiteRtStatusErrorFileIO;
      }
      if (wrote == 0) {
        return kLiteRtStatusErrorFileIO;
      }
      in += wrote;
      offset += static_cast<uint64_t>(wrote);
      size -= static_cast<size_t>(wrote);
    }
    return kLiteRtStatusOk;
  }

  bool Close() {
    if (fd_ < 0) {
      return true;
    }
    const bool ok = close(fd_) == 0;
    fd_ = -1;
    return ok;
  }

 private:
  int fd_ = -1;
};

#endif  // defined(_WIN32)

bool WriteWholeFile(const std::string& path, const std::string& contents,
                    std::string* error) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    *error = absl::StrCat("cannot open manifest file ", path);
    return false;
  }
  const size_t wrote = std::fwrite(contents.data(), 1, contents.size(), f);
  const bool closed = std::fclose(f) == 0;
  if (wrote != contents.size() || !closed) {
    *error = absl::StrCat("failed to write manifest file ", path);
    return false;
  }
  return true;
}

}  // namespace

ExpertRecordLayout ExpertRecordLayoutV2From(const ExpertRecordLayout& v1) {
  return ExpertRecordLayout::CanonicalV2(
      v1.num_experts, v1.ffw_dim, v1.latent_dim, v1.weight_bits,
      v1.weight_zero_point_offset, v1.record_alignment);
}

LiteRtStatus ConvertExpertBankV1ToV2(const ExpertRecordLayout& v1,
                                     const ExpertBankReadFn& read,
                                     const ExpertBankWriteFn& write,
                                     const ExpertBankConvertOptions& options,
                                     ExpertRecordLayout* v2,
                                     std::string* error) {
  if (v1.record_format != kExpertRecordFormatV1) {
    return Fail(error, kLiteRtStatusErrorInvalidArgument,
                absl::StrCat("expert bank converter: expected format 1 input "
                             "layout, got ",
                             v1.record_format));
  }
  std::string layout_error;
  if (ValidateExpertRecordLayout(v1, /*bank_length=*/0, &layout_error) !=
      kLiteRtStatusOk) {
    return Fail(error, kLiteRtStatusErrorInvalidArgument,
                std::move(layout_error));
  }
  if (!read || !write) {
    return Fail(error, kLiteRtStatusErrorInvalidArgument,
                "expert bank converter: read and write callbacks must be set");
  }

  const ExpertRecordLayout v2_layout = ExpertRecordLayoutV2From(v1);
  if (ValidateExpertRecordLayout(v2_layout, /*bank_length=*/0, &layout_error) !=
      kLiteRtStatusOk) {
    return Fail(error, kLiteRtStatusErrorInvalidArgument,
                absl::StrCat("expert bank converter: invalid derived v2 "
                             "layout: ",
                             layout_error));
  }

  const uint64_t scale_table_bytes = v2_layout.scale_table_bytes();
  const uint64_t weights_base = v2_layout.weights_base_offset();
  const uint64_t weights_total =
      uint64_t{v2_layout.num_experts} * v2_layout.record_stride;
  if (weights_base < scale_table_bytes ||
      weights_base > std::numeric_limits<uint64_t>::max() - weights_total ||
      scale_table_bytes > std::numeric_limits<size_t>::max()) {
    return Fail(error, kLiteRtStatusErrorInvalidArgument,
                "expert bank converter: v2 bank size overflows 64 bits");
  }

  std::vector<uint8_t> v1_record(v1.record_stride);
  std::vector<uint8_t> v2_record(v2_layout.record_stride, 0);
  std::vector<uint8_t> scale_table(static_cast<size_t>(scale_table_bytes), 0);

  const size_t gate_packed_bytes = v1.gate_packed_bytes();
  const size_t down_packed_bytes = v1.down_packed_bytes();
  const size_t gate_scale_bytes = v1.gate_scale_bytes();
  const size_t down_scale_bytes = v1.down_scale_bytes();
  const size_t scale_entry_bytes = v2_layout.scale_entry_bytes();

  // Single pass: read each v1 record, validate its scales, write its
  // weight-only v2 record at weights_base + e * W, and collect its scales.
  for (uint32_t e = 0; e < v1.num_experts; ++e) {
    const LiteRtStatus read_status =
        read(v1.record_offset(e), v1_record.data(), v1_record.size());
    if (read_status != kLiteRtStatusOk) {
      return Fail(error, read_status,
                  absl::StrCat("expert bank converter: failed to read expert ",
                               e));
    }

    const uint8_t* const gate_scales = v1_record.data() + v1.gate_scale_offset;
    const uint8_t* const down_scales = v1_record.data() + v1.down_scale_offset;
    if (options.validate_scales) {
      if (!ScalesAreFinite(gate_scales, v1.ffw_dim)) {
        return Fail(error, kLiteRtStatusErrorInvalidArgument,
                    absl::StrCat("expert bank converter: expert ", e,
                                 " has a non-finite gate scale"));
      }
      if (!ScalesAreFinite(down_scales, v1.latent_dim)) {
        return Fail(error, kLiteRtStatusErrorInvalidArgument,
                    absl::StrCat("expert bank converter: expert ", e,
                                 " has a non-finite down scale"));
      }
    }

    // Weight-only record; trailing padding bytes remain zero-initialized.
    std::memcpy(v2_record.data() + v2_layout.gate_packed_offset,
                v1_record.data() + v1.gate_packed_offset, gate_packed_bytes);
    std::memcpy(v2_record.data() + v2_layout.down_packed_offset,
                v1_record.data() + v1.down_packed_offset, down_packed_bytes);

    const LiteRtStatus write_status =
        write(v2_layout.record_offset(e), v2_record.data(), v2_record.size());
    if (write_status != kLiteRtStatusOk) {
      return Fail(error, write_status,
                  absl::StrCat("expert bank converter: failed to write weight "
                               "record for expert ",
                               e));
    }

    uint8_t* const entry =
        scale_table.data() + static_cast<size_t>(e) * scale_entry_bytes;
    std::memcpy(entry + v2_layout.gate_scale_offset, gate_scales,
                gate_scale_bytes);
    std::memcpy(entry + v2_layout.down_scale_offset, down_scales,
                down_scale_bytes);
  }

  // Write region 0 (scale table + zero padding to weights_base_offset) last at
  // offset 0.
  const uint64_t padding_bytes = weights_base - scale_table_bytes;
  if (padding_bytes <= 65536u &&
      weights_base <= std::numeric_limits<size_t>::max()) {
    scale_table.resize(static_cast<size_t>(weights_base), 0);
    const LiteRtStatus write_status =
        write(/*offset=*/0, scale_table.data(), scale_table.size());
    if (write_status != kLiteRtStatusOk) {
      return Fail(error, write_status,
                  "expert bank converter: failed to write scale table");
    }
  } else {
    if (!scale_table.empty()) {
      const LiteRtStatus write_status =
          write(/*offset=*/0, scale_table.data(), scale_table.size());
      if (write_status != kLiteRtStatusOk) {
        return Fail(error, write_status,
                    "expert bank converter: failed to write scale table");
      }
    }
    const std::vector<uint8_t> zeros(65536u, 0);
    uint64_t offset = scale_table_bytes;
    uint64_t remaining = padding_bytes;
    while (remaining > 0) {
      const size_t chunk =
          remaining < zeros.size() ? static_cast<size_t>(remaining)
                                   : zeros.size();
      const LiteRtStatus write_status = write(offset, zeros.data(), chunk);
      if (write_status != kLiteRtStatusOk) {
        return Fail(
            error, write_status,
            "expert bank converter: failed to write scale table padding");
      }
      offset += chunk;
      remaining -= chunk;
    }
  }

  if (v2 != nullptr) {
    *v2 = v2_layout;
  }
  return kLiteRtStatusOk;
}

void MaterializeExpertRecordV1(const ExpertRecordLayout& v2,
                               const ExpertRecordLayout& v1,
                               const uint8_t* scale_entry,
                               const uint8_t* weight_record,
                               uint8_t* v1_record) {
  std::memset(v1_record, 0, v1.record_stride);
  std::memcpy(v1_record + v1.gate_packed_offset,
              weight_record + v2.gate_packed_offset, v1.gate_packed_bytes());
  std::memcpy(v1_record + v1.down_packed_offset,
              weight_record + v2.down_packed_offset, v1.down_packed_bytes());
  std::memcpy(v1_record + v1.gate_scale_offset,
              scale_entry + v2.gate_scale_offset, v1.gate_scale_bytes());
  std::memcpy(v1_record + v1.down_scale_offset,
              scale_entry + v2.down_scale_offset, v1.down_scale_bytes());
}

std::string FormatExpertBankV2ManifestJson(const ExpertRecordLayout& v2) {
  return absl::StrCat(
      "{\n",
      "  \"packing\": \"", kExpertRecordsPackingV2, "\",\n",
      "  \"length\": ", v2.bank_bytes(), ",\n",
      "  \"record_format\": ", v2.record_format, ",\n",
      "  \"record_stride\": ", v2.record_stride, ",\n",
      "  \"record_alignment\": ", v2.record_alignment, ",\n",
      "  \"gate_packed_offset\": ", v2.gate_packed_offset, ",\n",
      "  \"down_packed_offset\": ", v2.down_packed_offset, ",\n",
      "  \"gate_scale_offset\": ", v2.gate_scale_offset, ",\n",
      "  \"down_scale_offset\": ", v2.down_scale_offset, ",\n",
      "  \"weights_base_offset\": ", v2.weights_base_offset(), ",\n",
      "  \"scale_entry_bytes\": ", v2.scale_entry_bytes(), "\n",
      "}\n");
}

int RunConvertExpertBankV1ToV2Cli(int argc, const char* const* argv,
                                  std::string* stdout_out,
                                  std::string* stderr_out) {
  auto emit_err = [&](absl::string_view msg, bool with_usage = false) {
    if (stderr_out != nullptr) {
      absl::StrAppend(stderr_out, "Error: ", msg, "\n");
      if (with_usage) {
        absl::StrAppend(stderr_out, kUsageText);
      }
    }
  };
  if (stdout_out != nullptr) {
    stdout_out->clear();
  }
  if (stderr_out != nullptr) {
    stderr_out->clear();
  }

  CliOptions opts;
  std::string error;
  if (!ParseArgs(argc, argv, &opts, &error)) {
    emit_err(error, /*with_usage=*/true);
    return kExitUsage;
  }
  if (opts.help) {
    if (stderr_out != nullptr) {
      *stderr_out = kUsageText;
    }
    return kExitOk;
  }

  ExpertRecordLayout v1;
  v1.num_experts = *opts.num_experts;
  v1.ffw_dim = *opts.expert_ffw_dim;
  v1.latent_dim = *opts.latent_dim;
  v1.weight_bits = opts.weight_bits;
  v1.weight_zero_point_offset =
      opts.weight_zero_point_offset.has_value()
          ? *opts.weight_zero_point_offset
          : DefaultWeightZeroPointOffset(opts.weight_bits);
  v1.record_alignment = opts.record_alignment;
  v1.SetCanonicalOffsets();
  if (opts.gate_packed_offset.has_value()) {
    v1.gate_packed_offset = *opts.gate_packed_offset;
  }
  if (opts.down_packed_offset.has_value()) {
    v1.down_packed_offset = *opts.down_packed_offset;
  }
  if (opts.gate_scale_offset.has_value()) {
    v1.gate_scale_offset = *opts.gate_scale_offset;
  }
  if (opts.down_scale_offset.has_value()) {
    v1.down_scale_offset = *opts.down_scale_offset;
  }
  if (opts.record_stride.has_value()) {
    v1.record_stride = *opts.record_stride;
  } else {
    const uint64_t payload = v1.payload_bytes();
    const uint64_t align = v1.record_alignment == 0 ? 1 : v1.record_alignment;
    const uint64_t stride = (payload + align - 1) / align * align;
    v1.record_stride = stride > std::numeric_limits<uint32_t>::max()
                           ? 0
                           : static_cast<uint32_t>(stride);
  }

  if (ValidateExpertRecordLayout(v1, /*bank_length=*/0, &error) !=
      kLiteRtStatusOk) {
    emit_err(error);
    return kExitInvalidData;
  }
  const ExpertRecordLayout v2_expected = ExpertRecordLayoutV2From(v1);
  if (ValidateExpertRecordLayout(v2_expected, /*bank_length=*/0, &error) !=
      kLiteRtStatusOk) {
    emit_err(error);
    return kExitInvalidData;
  }

  constexpr uint64_t kMaxFileOffset =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const uint64_t v1_bytes = v1.bank_bytes();
  const uint64_t v2_bytes = v2_expected.bank_bytes();
  if (opts.input_offset > kMaxFileOffset ||
      v1_bytes > kMaxFileOffset - opts.input_offset) {
    emit_err("--input_offset + v1 bank length exceeds maximum file offset");
    return kExitUsage;
  }
  if (opts.output_offset > kMaxFileOffset ||
      v2_bytes > kMaxFileOffset - opts.output_offset) {
    emit_err("--output_offset + v2 bank length exceeds maximum file offset");
    return kExitUsage;
  }

  PositionalFile in_file;
  uint64_t in_size = 0;
  FileIdentity in_id;
  if (!in_file.OpenRead(opts.input_path, &in_size, &in_id, &error)) {
    emit_err(error);
    return kExitIo;
  }
  if (opts.input_offset > in_size || v1_bytes > in_size - opts.input_offset) {
    emit_err(absl::StrCat("input file has ", in_size, " bytes, need ", v1_bytes,
                          " bytes at offset ", opts.input_offset));
    return kExitIo;
  }

  OutputPathProbe out_probe;
  if (!ProbeOutputPath(opts.output_path, &out_probe, &error)) {
    emit_err(error);
    return kExitIo;
  }

  const uint64_t in_end = opts.input_offset + v1_bytes;
  const uint64_t out_end = opts.output_offset + v2_bytes;
  const bool windows_disjoint =
      (out_end <= opts.input_offset) || (in_end <= opts.output_offset);
  const bool same_file = out_probe.exists && in_id.Matches(out_probe.id);
  if (same_file && !windows_disjoint) {
    emit_err(
        "input and output refer to the same file with overlapping byte "
        "ranges");
    return kExitUsage;
  }

  // If the output path is an existing regular file that is not writable, fail
  // before writing any temp file (rename would otherwise bypass read-only mode
  // on POSIX).
  if (out_probe.exists && out_probe.is_regular && !out_probe.writable) {
    emit_err(absl::StrCat("output file is not writable: ", opts.output_path));
    return kExitIo;
  }

  // For standalone whole-file output to a regular file (different from input),
  // write to a sibling temporary file and atomically rename on success so
  // errors never leave a truncated output or destroy an existing file.
  const bool use_temp_file =
      opts.output_offset == 0 && !same_file &&
      (!out_probe.exists || out_probe.is_regular);
  const std::string write_path =
      use_temp_file ? MakeTempOutputPath(opts.output_path) : opts.output_path;

  PositionalFile out_file;
  if (!out_file.OpenWrite(write_path, /*create_new_exclusive=*/use_temp_file,
                          &error)) {
    emit_err(error);
    return kExitIo;
  }

  // Re-check file identity on the open output descriptor/handle (TOCTOU guard)
  // before writing any bytes.
  if (!use_temp_file) {
    const FileIdentity open_out_id = out_file.GetIdentity();
    if (in_id.Matches(open_out_id) && !windows_disjoint) {
      out_file.Close();
      emit_err(
          "input and output refer to the same file with overlapping byte "
          "ranges");
      return kExitUsage;
    }
  }

  ExpertBankConvertOptions convert_opts;
  convert_opts.validate_scales = opts.validate_scales;
  ExpertRecordLayout v2;
  const LiteRtStatus status = ConvertExpertBankV1ToV2(
      v1,
      [&](uint64_t offset, void* dst, size_t size) {
        return in_file.ReadAt(opts.input_offset + offset, dst, size);
      },
      [&](uint64_t offset, const void* src, size_t size) {
        return out_file.WriteAt(opts.output_offset + offset, src, size);
      },
      convert_opts, &v2, &error);

  auto cleanup_failed_output = [&]() {
    out_file.Close();
    if (use_temp_file || !out_probe.exists) {
      RemoveFileQuietly(write_path);
    }
  };

  if (status != kLiteRtStatusOk) {
    cleanup_failed_output();
    emit_err(error);
    return status == kLiteRtStatusErrorFileIO ? kExitIo : kExitInvalidData;
  }
  if (!out_file.Close()) {
    if (use_temp_file || !out_probe.exists) {
      RemoveFileQuietly(write_path);
    }
    emit_err(absl::StrCat("failed to close output file ", write_path));
    return kExitIo;
  }
  if (use_temp_file) {
    if (!RenameReplace(write_path, opts.output_path, &error)) {
      RemoveFileQuietly(write_path);
      emit_err(error);
      return kExitIo;
    }
  }

  const std::string manifest = FormatExpertBankV2ManifestJson(v2);
  if (!opts.manifest_path.empty()) {
    if (!WriteWholeFile(opts.manifest_path, manifest, &error)) {
      emit_err(error);
      return kExitIo;
    }
  }
  if (stdout_out != nullptr) {
    *stdout_out = manifest;
  }
  return kExitOk;
}

}  // namespace weight_loader::streaming
