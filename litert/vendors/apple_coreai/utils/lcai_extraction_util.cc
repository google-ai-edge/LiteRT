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

#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>  // NOLINT
#include <limits>
#include <optional>
#include <string>
#include <system_error>  // NOLINT
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/util.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "litert/c/internal/litert_logging.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

namespace litert::apple_coreai {
namespace {

// Size, in bytes, of the size prefix that precedes the manifest FlatBuffer.
constexpr size_t kSizePrefixLength = sizeof(flatbuffers::uoffset_t);

// Byte offset of the file identifier within the container: it follows the
// size prefix and the root table offset.
constexpr size_t kFileIdentifierOffset =
    kSizePrefixLength + sizeof(flatbuffers::uoffset_t);

// Smallest number of bytes a container can have while still holding a size
// prefix, a root offset and a file identifier. Shorter inputs are rejected
// before any of those fields is read.
constexpr size_t kMinContainerSize =
    kFileIdentifierOffset + flatbuffers::kFileIdentifierLength;

// Permission bits of every directory an extraction creates: owner only.
constexpr mode_t kDirectoryMode = S_IRWXU;

// Permission bits of every file an extraction creates: owner read/write.
constexpr mode_t kFileMode = S_IRUSR | S_IWUSR;

// Largest number of bytes handed to a single write(2) call. POSIX leaves the
// result of a write of more than SSIZE_MAX bytes implementation-defined and
// Linux caps a single transfer at 0x7ffff000 bytes; staying well below both
// means a short write only ever signals partial progress.
constexpr size_t kMaxWriteChunkBytes = size_t{1} << 30;

// Most tables a manifest within the caps holds: the root, one per file, one per
// function and one per port. Passed to the FlatBuffers verifier as its table
// budget, so that it never accepts more work than the caps allow.
constexpr size_t kMaxManifestTables =
    1 + kLcaiMaxFileEntries + kLcaiMaxFunctionEntries + kLcaiMaxTotalPorts;
static_assert(kMaxManifestTables <=
              std::numeric_limits<flatbuffers::uoffset_t>::max());

Error InvalidPayload(absl::string_view reason) {
  return Error(Status::kErrorInvalidArgument,
               absl::StrCat("Invalid LCAI payload: ", reason));
}

Error FileIoError(absl::string_view operation,
                  const std::filesystem::path& path, int error_number) {
  return Error(Status::kErrorFileIO,
               absl::StrCat("Cannot ", operation, " ", path.native(), ": ",
                            std::generic_category().message(error_number)));
}

// Largest power of two that divides `address` (the address' alignment).
uintptr_t AlignmentOf(uintptr_t address) {
  return address == 0 ? 0 : address & (~address + 1);
}

// Returns true if `text`, which must not contain NUL bytes, is well-formed
// UTF-8: no overlong encodings, no surrogates, nothing above U+10FFFF.
bool IsWellFormedUtf8(const std::string& text) {
  const char* cursor = text.c_str();
  while (*cursor != '\0') {
    if (flatbuffers::FromUTF8(&cursor) < 0) {
      return false;
    }
  }
  return true;
}

// Checks that `path` follows the path grammar of the format (see the schema):
// a normalized, relative, UTF-8 POSIX path whose components are non-empty,
// are neither "." nor "..", fit in `kLcaiMaxPathComponentLength` bytes and
// contain neither '\\' nor NUL.
Expected<void> ValidatePath(const std::string& path) {
  const auto invalid = [&path](absl::string_view reason) {
    return InvalidPayload(
        absl::StrCat("file path \"", absl::CHexEscape(path), "\" ", reason));
  };
  if (path.empty()) {
    return invalid("is empty");
  }
  if (absl::StrContains(path, '\0')) {
    return invalid("contains a NUL byte");
  }
  if (absl::StrContains(path, '\\')) {
    return invalid("contains a backslash");
  }
  if (!IsWellFormedUtf8(path)) {
    return invalid("is not well-formed UTF-8");
  }
  for (absl::string_view component : absl::StrSplit(path, '/')) {
    if (component.empty()) {
      return invalid(
          "has an empty component (leading, trailing or doubled '/')");
    }
    if (component == "." || component == "..") {
      return invalid("contains a '.' or '..' component");
    }
    if (component.size() > kLcaiMaxPathComponentLength) {
      return invalid(absl::StrFormat(
          "has a %d-byte component; components are limited to %d bytes",
          component.size(), kLcaiMaxPathComponentLength));
    }
  }
  return {};
}

// Checks that no two paths are equal and that no path names a directory that
// another path uses as a file (for example "a" together with "a/b").
Expected<void> CheckPathsDistinct(absl::Span<const LcaiFileRange> files) {
  absl::flat_hash_set<absl::string_view> paths;
  paths.reserve(files.size());
  for (const LcaiFileRange& file : files) {
    if (!paths.insert(file.path).second) {
      return InvalidPayload(absl::StrCat("duplicate file path \"",
                                         absl::CHexEscape(file.path), "\""));
    }
  }
  for (const LcaiFileRange& file : files) {
    for (size_t slash = file.path.find('/'); slash != std::string::npos;
         slash = file.path.find('/', slash + 1)) {
      const absl::string_view directory(file.path.data(), slash);
      if (paths.contains(directory)) {
        return InvalidPayload(
            absl::StrCat("path \"", absl::CHexEscape(directory),
                         "\" is used both as a file and as a directory of \"",
                         absl::CHexEscape(file.path), "\""));
      }
    }
  }
  return {};
}

// Checks that no two file ranges share a byte. Empty files may share their
// offset with another file, which is how the writer lays them out.
Expected<void> CheckRangesDisjoint(absl::Span<const LcaiFileRange> files) {
  std::vector<const LcaiFileRange*> by_offset;
  by_offset.reserve(files.size());
  for (const LcaiFileRange& file : files) {
    by_offset.push_back(&file);
  }
  absl::c_sort(by_offset, [](const LcaiFileRange* a, const LcaiFileRange* b) {
    return std::tie(a->offset, a->size) < std::tie(b->offset, b->size);
  });
  for (size_t i = 1; i < by_offset.size(); ++i) {
    const LcaiFileRange& previous = *by_offset[i - 1];
    const LcaiFileRange& current = *by_offset[i];
    // Both ranges were checked to lie inside the payload, so this cannot
    // overflow.
    if (previous.offset + previous.size > current.offset) {
      return InvalidPayload(absl::StrFormat(
          "file \"%s\" at [%d, %d) overlaps file \"%s\" at [%d, %d)",
          absl::CHexEscape(current.path), current.offset,
          current.offset + current.size, absl::CHexEscape(previous.path),
          previous.offset, previous.offset + previous.size));
    }
  }
  return {};
}

// Returns the name of the directory that the bundle packed as `files` is
// extracted to ("Bundle directory name" in the schema README): "main.aimodelc"
// for a compiled bundle, which holds exactly one root `main-<soc>.mlirb` and
// no root `main.mlirb` and which Core AI loads only under a `.aimodelc` name,
// and `kLcaiAiModelDirectoryName` otherwise. A bundle with both, or with
// several root `main-<soc>.mlirb`, is invalid.
Expected<absl::string_view> ExtractedBundleName(
    absl::Span<const LcaiFileRange> files) {
  constexpr absl::string_view kPortableModel = "main.mlirb";
  constexpr absl::string_view kCompiledPrefix = "main-";
  constexpr absl::string_view kCompiledSuffix = ".mlirb";
  bool portable = false;
  absl::string_view first_compiled;
  absl::string_view second_compiled;
  for (const LcaiFileRange& file : files) {
    const absl::string_view path = file.path;
    if (path == kPortableModel) {
      portable = true;
    } else if (path.size() > kCompiledPrefix.size() + kCompiledSuffix.size() &&
               absl::StartsWith(path, kCompiledPrefix) &&
               absl::EndsWith(path, kCompiledSuffix) &&
               !absl::StrContains(path, '/')) {
      if (first_compiled.empty()) {
        first_compiled = path;
      } else if (second_compiled.empty()) {
        second_compiled = path;
      }
    }
  }
  if (!second_compiled.empty() || (portable && !first_compiled.empty())) {
    std::string detail = portable ? "\"main.mlirb\", " : "";
    absl::StrAppend(&detail, "\"", absl::CHexEscape(first_compiled), "\"");
    if (!second_compiled.empty()) {
      absl::StrAppend(&detail, ", \"", absl::CHexEscape(second_compiled), "\"");
    }
    return InvalidPayload(absl::StrCat(
        "bundle holds ", detail,
        "; a compiled bundle holds one main-<soc>.mlirb and no main.mlirb"));
  }
  return first_compiled.empty() ? kLcaiAiModelDirectoryName
                                : absl::string_view("main.aimodelc");
}

// Returns why a function or port name violates the grammar of the format
// (non-empty, well-formed UTF-8 without NUL bytes, at most
// `kLcaiMaxNameLength` bytes), or `std::nullopt` if it is valid.
std::optional<std::string> NameProblem(const std::string& name) {
  if (name.empty()) {
    return "is empty";
  }
  if (absl::StrContains(name, '\0')) {
    return "contains a NUL byte";
  }
  if (!IsWellFormedUtf8(name)) {
    return "is not well-formed UTF-8";
  }
  if (name.size() > kLcaiMaxNameLength) {
    return absl::StrFormat("is %d bytes long; names are limited to %d bytes",
                           name.size(), kLcaiMaxNameLength);
  }
  return std::nullopt;
}

// Returns true if `value` is one of the schema's element type enumerators.
bool IsKnownElementType(schema::LcaiElementType value) {
  for (const schema::LcaiElementType known :
       schema::EnumValuesLcaiElementType()) {
    if (known == value) {
      return true;
    }
  }
  return false;
}

// Validates and converts the ports of one direction of `function`, adding
// their number to `total_ports`.
Expected<std::vector<LcaiPortSpec>> ParsePorts(
    const flatbuffers::Vector<flatbuffers::Offset<schema::LcaiPort>>* ports,
    absl::string_view function_name, absl::string_view direction,
    size_t& total_ports) {
  const auto describe = [&](absl::string_view detail) {
    return InvalidPayload(absl::StrCat(
        "function \"", absl::CHexEscape(function_name), "\" ", detail));
  };
  if (ports == nullptr) {
    return describe(absl::StrCat("has no ", direction, " vector"));
  }
  if (ports->size() > kLcaiMaxPortEntries) {
    return describe(absl::StrFormat("declares %d %ss; at most %d are allowed",
                                    ports->size(), direction,
                                    kLcaiMaxPortEntries));
  }
  total_ports += ports->size();
  if (total_ports > kLcaiMaxTotalPorts) {
    return InvalidPayload(absl::StrFormat(
        "manifest declares more than %d ports in total", kLcaiMaxTotalPorts));
  }
  std::vector<LcaiPortSpec> result;
  result.reserve(ports->size());
  // Owning copies: the specs are moved into `result` while names accumulate.
  absl::flat_hash_set<std::string> names;
  names.reserve(ports->size());
  for (const schema::LcaiPort* port : *ports) {
    LcaiPortSpec spec;
    spec.name = port->name()->str();
    if (const std::optional<std::string> problem = NameProblem(spec.name)) {
      return describe(absl::StrCat(
          direction, " name \"", absl::CHexEscape(spec.name), "\" ", *problem));
    }
    if (!names.insert(spec.name).second) {
      return describe(absl::StrCat("declares the ", direction, " name \"",
                                   absl::CHexEscape(spec.name), "\" twice"));
    }
    if (port->shape() == nullptr) {
      return describe(absl::StrCat(
          direction, " \"", absl::CHexEscape(spec.name), "\" has no shape"));
    }
    if (port->shape()->size() > kLcaiMaxPortRank) {
      return describe(
          absl::StrFormat("%s \"%s\" has rank %d; at most %d is allowed",
                          direction, absl::CHexEscape(spec.name),
                          port->shape()->size(), kLcaiMaxPortRank));
    }
    spec.shape.reserve(port->shape()->size());
    for (const int64_t dimension : *port->shape()) {
      if (dimension < 0) {
        return describe(absl::StrFormat(
            "%s \"%s\" has a negative dimension %d; shapes must be static",
            direction, absl::CHexEscape(spec.name), dimension));
      }
      spec.shape.push_back(dimension);
    }
    spec.element_type = port->element_type();
    if (!IsKnownElementType(spec.element_type)) {
      return describe(absl::StrFormat("%s \"%s\" has unknown element type %d",
                                      direction, absl::CHexEscape(spec.name),
                                      static_cast<int>(spec.element_type)));
    }
    result.push_back(std::move(spec));
  }
  return result;
}

// Validates and converts the port contract of `manifest`. A manifest without
// a `functions` field declares no functions.
Expected<std::vector<LcaiFunctionSpec>> ParseFunctions(
    const schema::LcaiManifest& manifest) {
  std::vector<LcaiFunctionSpec> result;
  const auto* functions = manifest.functions();
  if (functions == nullptr) {
    return result;
  }
  if (functions->size() > kLcaiMaxFunctionEntries) {
    return InvalidPayload(absl::StrFormat(
        "manifest declares %d functions; at most %d are allowed",
        functions->size(), kLcaiMaxFunctionEntries));
  }
  result.reserve(functions->size());
  absl::flat_hash_set<std::string> names;
  names.reserve(functions->size());
  size_t total_ports = 0;
  for (const schema::LcaiFunction* function : *functions) {
    LcaiFunctionSpec spec;
    spec.name = function->name()->str();
    if (const std::optional<std::string> problem = NameProblem(spec.name)) {
      return InvalidPayload(absl::StrCat(
          "function name \"", absl::CHexEscape(spec.name), "\" ", *problem));
    }
    if (!names.insert(spec.name).second) {
      return InvalidPayload(absl::StrCat("duplicate function name \"",
                                         absl::CHexEscape(spec.name), "\""));
    }
    LITERT_ASSIGN_OR_RETURN(
        spec.inputs,
        ParsePorts(function->inputs(), spec.name, "input", total_ports));
    LITERT_ASSIGN_OR_RETURN(
        spec.outputs,
        ParsePorts(function->outputs(), spec.name, "output", total_ports));
    result.push_back(std::move(spec));
  }
  return result;
}

// Creates `directory` with owner-only permissions. Fails if anything,
// including a dangling symlink, already exists at that path.
Expected<void> CreateDirectoryExclusive(
    const std::filesystem::path& directory) {
  if (mkdir(directory.c_str(), kDirectoryMode) == 0) {
    return {};
  }
  const int error_number = errno;
  if (error_number == EEXIST) {
    return Error(Status::kErrorAlreadyExists,
                 absl::StrCat("Cannot create directory ", directory.native(),
                              ": it already exists"));
  }
  return FileIoError("create directory", directory, error_number);
}

// Creates, below `root`, the directories named by all but the last component
// of `relative_path`. Directories that an earlier entry already created are
// reused; `ParseLcaiPayload` guarantees that no entry uses a directory name as
// a file name, so an existing entry is always one of those directories.
Expected<void> CreateParentDirectories(const std::filesystem::path& root,
                                       absl::string_view relative_path) {
  const std::vector<absl::string_view> components =
      absl::StrSplit(relative_path, '/');
  std::filesystem::path current = root;
  for (size_t i = 0; i + 1 < components.size(); ++i) {
    current /= std::string(components[i]);
    if (mkdir(current.c_str(), kDirectoryMode) != 0 && errno != EEXIST) {
      return FileIoError("create directory", current, errno);
    }
  }
  return {};
}

// Creates `path` as a new regular file holding `contents`. `O_EXCL` makes a
// pre-existing entry an error and `O_NOFOLLOW` keeps a symlink planted at
// `path` from being followed.
Expected<void> WriteNewFile(const std::filesystem::path& path,
                            absl::Span<const uint8_t> contents) {
  const int fd =
      open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
           kFileMode);
  if (fd < 0) {
    return FileIoError("create file", path, errno);
  }
  absl::Cleanup close_on_failure = [fd] { close(fd); };
  while (!contents.empty()) {
    const size_t chunk = std::min(contents.size(), kMaxWriteChunkBytes);
    const ssize_t written = write(fd, contents.data(), chunk);
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return FileIoError("write file", path, errno);
    }
    if (written == 0) {
      return Error(Status::kErrorFileIO,
                   absl::StrCat("Cannot write file ", path.native(),
                                ": write(2) made no progress"));
    }
    contents.remove_prefix(static_cast<size_t>(written));
  }
  std::move(close_on_failure).Cancel();
  if (close(fd) != 0) {
    return FileIoError("close file", path, errno);
  }
  return {};
}

// Removes `root` and everything below it. Failures are logged because every
// caller is either a destructor or already propagating another error.
void RemoveTree(const std::filesystem::path& root) {
  std::error_code error;
  std::filesystem::remove_all(root, error);
  if (error) {
    LITERT_LOG(LITERT_WARNING, "Cannot remove LCAI extraction directory %s: %s",
               root.c_str(), error.message().c_str());
  }
}

// Writes `files`, which must have been produced by `ParseLcaiPayload` for
// `payload`, below the already created directory `aimodel_directory`.
Expected<void> WriteFiles(absl::Span<const uint8_t> payload,
                          absl::Span<const LcaiFileRange> files,
                          const std::filesystem::path& aimodel_directory) {
  for (const LcaiFileRange& file : files) {
    LITERT_RETURN_IF_ERROR(
        CreateParentDirectories(aimodel_directory, file.path));
    LITERT_RETURN_IF_ERROR(
        WriteNewFile(aimodel_directory / file.path,
                     payload.subspan(file.offset, file.size)));
  }
  return {};
}

#if defined(__APPLE__)
// The kept extraction cache is Apple-only, like the CoreAI runtime: it relies
// on CommonCrypto and on `renameatx_np(RENAME_EXCL)` to publish a cache
// directory atomically. Elsewhere (tests with the fake runtime, tools) every
// model runs from a private extraction.

// Name of the kept cache directory of `payload`. The SHA-256 content address
// keeps a payload from ever adopting a directory extracted from another one.
std::string CacheDirectoryName(absl::Span<const uint8_t> payload) {
  uint8_t digest[32];
  // `CC_SHA256_Update` takes a 32-bit length, so large payloads go in chunks.
  constexpr size_t kMaxChunkBytes = size_t{1} << 30;
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  for (size_t i = 0; i < payload.size(); i += kMaxChunkBytes) {
    const size_t chunk = std::min(payload.size() - i, kMaxChunkBytes);
    CC_SHA256_Update(&context, payload.data() + i, static_cast<CC_LONG>(chunk));
  }
  CC_SHA256_Final(digest, &context);
  return absl::StrCat(
      kLcaiExtractionDirectoryPrefix, "cache_",
      absl::BytesToHexString(absl::string_view(
          reinterpret_cast<const char*>(digest), sizeof(digest))));
}

bool IsTrustedDirectory(const std::filesystem::path& path, uid_t uid) {
  struct stat info;
  return lstat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode) &&
         info.st_uid == uid && (info.st_mode & 077) == 0;
}

// Atomically renames `src` to `dst` only if `dst` does not exist (never
// replacing an existing empty directory). Returns 0 on success or `errno`.
int RenameNoReplace(const std::filesystem::path& src,
                    const std::filesystem::path& dst) {
  return renameatx_np(AT_FDCWD, src.c_str(), AT_FDCWD, dst.c_str(),
                      RENAME_EXCL) == 0
             ? 0
             : errno;
}

// Returns true if `root`, `aimodel`, and every intermediate directory below
// `aimodel` are real directories owned by the current user with no group/other
// access bits, and every entry of `files` is a matching regular file.
bool IsCompleteTrustedCache(const std::filesystem::path& root,
                            const std::filesystem::path& aimodel,
                            absl::Span<const LcaiFileRange> files) {
  const uid_t uid = geteuid();
  if (!IsTrustedDirectory(root, uid) || !IsTrustedDirectory(aimodel, uid)) {
    return false;
  }
  return absl::c_all_of(files, [&aimodel, uid](const LcaiFileRange& file) {
    const std::vector<absl::string_view> components =
        absl::StrSplit(file.path, '/');
    std::filesystem::path dir = aimodel;
    for (size_t i = 0; i + 1 < components.size(); ++i) {
      dir /= std::string(components[i]);
      if (!IsTrustedDirectory(dir, uid)) {
        return false;
      }
    }
    struct stat file_info;
    return lstat((aimodel / file.path).c_str(), &file_info) == 0 &&
           S_ISREG(file_info.st_mode) && file_info.st_uid == uid &&
           (file_info.st_mode & 077) == 0 &&
           static_cast<uint64_t>(file_info.st_size) == file.size;
  });
}
#endif  // defined(__APPLE__)

}  // namespace

Expected<LcaiContainer> ParseLcaiContainer(absl::Span<const uint8_t> payload) {
  if (payload.data() == nullptr) {
    return InvalidPayload("payload is null");
  }
  if (payload.size() < kMinContainerSize) {
    return InvalidPayload(absl::StrFormat(
        "payload of %d bytes is shorter than the %d-byte container header",
        payload.size(), kMinContainerSize));
  }
  const auto address = reinterpret_cast<uintptr_t>(payload.data());
  if (address % kLcaiAlignment != 0) {
    return InvalidPayload(absl::StrFormat(
        "payload base address is only %d-byte aligned; the format requires "
        "%d-byte alignment",
        AlignmentOf(address), kLcaiAlignment));
  }
  if (!schema::SizePrefixedLcaiManifestBufferHasIdentifier(payload.data())) {
    const absl::string_view found(
        reinterpret_cast<const char*>(payload.data() + kFileIdentifierOffset),
        flatbuffers::kFileIdentifierLength);
    return InvalidPayload(absl::StrFormat(
        "expected file identifier \"%s\" at byte %d, found \"%s\"",
        schema::LcaiManifestIdentifier(), kFileIdentifierOffset,
        absl::CHexEscape(found)));
  }

  const uint64_t payload_size = payload.size();
  // The prefix counts the manifest bytes that follow it.
  const uint64_t manifest_size =
      uint64_t{
          flatbuffers::ReadScalar<flatbuffers::uoffset_t>(payload.data())} +
      kSizePrefixLength;
  if (manifest_size > payload_size) {
    return InvalidPayload(
        absl::StrFormat("manifest of %d bytes exceeds the %d-byte payload",
                        manifest_size, payload_size));
  }
  if (manifest_size >= FLATBUFFERS_MAX_BUFFER_SIZE) {
    return InvalidPayload(absl::StrFormat(
        "manifest of %d bytes exceeds the FlatBuffers size limit of %d bytes",
        manifest_size, FLATBUFFERS_MAX_BUFFER_SIZE));
  }
  // Only the manifest is verified: file contents are never FlatBuffer data
  // and may be far larger than what the 32-bit verifier accepts.
  flatbuffers::Verifier::Options verifier_options;
  verifier_options.max_tables =
      static_cast<flatbuffers::uoffset_t>(kMaxManifestTables);
  flatbuffers::Verifier verifier(
      payload.data(), static_cast<size_t>(manifest_size), verifier_options);
  if (!schema::VerifySizePrefixedLcaiManifestBuffer(verifier)) {
    return InvalidPayload("manifest is not a valid LcaiManifest FlatBuffer");
  }
  const schema::LcaiManifest& manifest =
      *schema::GetSizePrefixedLcaiManifest(payload.data());
  if (manifest.version() != kLcaiContainerVersion) {
    return Error(Status::kErrorIncompatibleByteCodeVersion,
                 absl::StrFormat("Unsupported LCAI container version %d; this "
                                 "runtime supports version %d",
                                 manifest.version(), kLcaiContainerVersion));
  }

  const uint64_t data_offset = manifest.data_offset();
  if (data_offset % kLcaiAlignment != 0) {
    return InvalidPayload(absl::StrFormat(
        "data_offset %d is not a multiple of %d", data_offset, kLcaiAlignment));
  }
  if (data_offset < manifest_size) {
    return InvalidPayload(
        absl::StrFormat("data_offset %d lies inside the %d-byte manifest",
                        data_offset, manifest_size));
  }
  if (data_offset > payload_size) {
    return InvalidPayload(
        absl::StrFormat("data_offset %d exceeds the %d-byte payload",
                        data_offset, payload_size));
  }
  const uint64_t data_size = payload_size - data_offset;

  const flatbuffers::Vector<flatbuffers::Offset<schema::LcaiFileEntry>>&
      entries = *manifest.files();
  if (entries.size() > kLcaiMaxFileEntries) {
    return InvalidPayload(
        absl::StrFormat("manifest lists %d files; at most %d are allowed",
                        entries.size(), kLcaiMaxFileEntries));
  }
  std::vector<LcaiFileRange> files;
  files.reserve(entries.size());
  for (const schema::LcaiFileEntry* entry : entries) {
    LcaiFileRange file;
    file.path = entry->path()->str();
    LITERT_RETURN_IF_ERROR(ValidatePath(file.path));
    const uint64_t offset = entry->offset();
    const uint64_t size = entry->size();
    if (offset % kLcaiAlignment != 0) {
      return InvalidPayload(
          absl::StrFormat("file \"%s\" offset %d is not a multiple of %d",
                          absl::CHexEscape(file.path), offset, kLcaiAlignment));
    }
    // Subtractions keep every comparison free of overflow.
    if (offset > data_size || size > data_size - offset) {
      return InvalidPayload(absl::StrFormat(
          "file \"%s\" range [%d, +%d) exceeds the %d-byte data region",
          absl::CHexEscape(file.path), offset, size, data_size));
    }
    // Both values are bounded by the payload size, so they fit in size_t.
    file.offset = static_cast<size_t>(data_offset + offset);
    file.size = static_cast<size_t>(size);
    files.push_back(std::move(file));
  }
  LITERT_RETURN_IF_ERROR(CheckPathsDistinct(files));
  LITERT_RETURN_IF_ERROR(CheckRangesDisjoint(files));
  LITERT_RETURN_IF_ERROR(ExtractedBundleName(files));
  LITERT_ASSIGN_OR_RETURN(std::vector<LcaiFunctionSpec> functions,
                          ParseFunctions(manifest));
  return LcaiContainer{std::move(files), std::move(functions)};
}

Expected<std::vector<LcaiFileRange>> ParseLcaiPayload(
    absl::Span<const uint8_t> payload) {
  LITERT_ASSIGN_OR_RETURN(LcaiContainer container, ParseLcaiContainer(payload));
  return std::move(container.files);
}

Expected<void> ExtractLcaiPayload(absl::Span<const uint8_t> payload,
                                  absl::string_view aimodel_directory) {
  LITERT_ASSIGN_OR_RETURN(std::vector<LcaiFileRange> files,
                          ParseLcaiPayload(payload));
  if (aimodel_directory.empty()) {
    return Error(Status::kErrorInvalidArgument,
                 "LCAI extraction directory must not be empty");
  }
  const std::filesystem::path root{std::string(aimodel_directory)};
  LITERT_RETURN_IF_ERROR(CreateDirectoryExclusive(root));
  absl::Cleanup remove_on_failure = [&root] { RemoveTree(root); };
  LITERT_RETURN_IF_ERROR(WriteFiles(payload, files, root));
  std::move(remove_on_failure).Cancel();
  return {};
}

Expected<ExtractedAiModel> ExtractedAiModel::Create(
    absl::Span<const uint8_t> payload, absl::string_view parent_directory,
    [[maybe_unused]] bool keep_directory) {
  // Validate before touching the filesystem so that a malformed payload never
  // leaves a directory behind.
  LITERT_ASSIGN_OR_RETURN(LcaiContainer container, ParseLcaiContainer(payload));

  std::error_code error;
  std::filesystem::path parent;
  if (parent_directory.empty()) {
    parent = std::filesystem::temp_directory_path(error);
    if (error) {
      return Error(Status::kErrorFileIO,
                   absl::StrCat("Cannot determine the temporary directory: ",
                                error.message()));
    }
  } else {
    // Absolute paths stay valid for the whole lifetime of the object even if
    // the working directory changes.
    parent = std::filesystem::absolute(std::string(parent_directory), error);
    if (error) {
      return FileIoError("resolve directory", std::string(parent_directory),
                         error.value());
    }
    parent = parent.lexically_normal();
  }

  LITERT_ASSIGN_OR_RETURN(const absl::string_view bundle_name,
                          ExtractedBundleName(container.files));
#if defined(__APPLE__)
  const std::filesystem::path cached_root =
      parent / CacheDirectoryName(payload);
  const std::filesystem::path cached_aimodel =
      cached_root / std::string(bundle_name);
  if (IsCompleteTrustedCache(cached_root, cached_aimodel, container.files)) {
    return ExtractedAiModel(cached_root.native(), cached_aimodel.native(),
                            std::move(container.functions), keep_directory);
  }
#endif  // defined(__APPLE__)

  // mkdtemp(3) replaces the trailing "XXXXXX" in place.
  std::string root =
      (parent / absl::StrCat(kLcaiExtractionDirectoryPrefix, "XXXXXX"))
          .native();
  if (mkdtemp(root.data()) == nullptr) {
    // After a failure the template's contents are unspecified; report the
    // directory the attempt was made in.
    return FileIoError("create extraction directory in", parent, errno);
  }
  absl::Cleanup remove_on_failure = [&root] { RemoveTree(root); };

  const std::filesystem::path aimodel_path =
      std::filesystem::path(root) / std::string(bundle_name);
  LITERT_RETURN_IF_ERROR(CreateDirectoryExclusive(aimodel_path));
  LITERT_RETURN_IF_ERROR(WriteFiles(payload, container.files, aimodel_path));

#if defined(__APPLE__)
  if (keep_directory) {
    const int rename_errno = RenameNoReplace(root, cached_root);
    if (rename_errno == 0) {
      std::move(remove_on_failure).Cancel();
      return ExtractedAiModel(cached_root.native(), cached_aimodel.native(),
                              std::move(container.functions),
                              /*keep_directory=*/true);
    }
    if (IsCompleteTrustedCache(cached_root, cached_aimodel, container.files)) {
      // Another creation of the same cache won the race.
      return ExtractedAiModel(cached_root.native(), cached_aimodel.native(),
                              std::move(container.functions),
                              /*keep_directory=*/true);
    }
    // An untrusted entry holds the cache name (or the rename failed otherwise):
    // leave it alone and run from the private extraction instead.
    LITERT_LOG(LITERT_WARNING, "Not using LCAI extraction cache %s: %s",
               cached_root.c_str(),
               std::generic_category().message(rename_errno).c_str());
  }
#endif  // defined(__APPLE__)

  std::move(remove_on_failure).Cancel();
  return ExtractedAiModel(std::move(root), aimodel_path.native(),
                          std::move(container.functions),
                          /*keep_directory=*/false);
}

ExtractedAiModel& ExtractedAiModel::operator=(
    ExtractedAiModel&& other) noexcept {
  if (this != &other) {
    Reset();
    root_directory_ = std::exchange(other.root_directory_, {});
    aimodel_path_ = std::exchange(other.aimodel_path_, {});
    functions_ = std::exchange(other.functions_, {});
    keep_directory_ = std::exchange(other.keep_directory_, false);
  }
  return *this;
}

ExtractedAiModel::~ExtractedAiModel() { Reset(); }

void ExtractedAiModel::Reset() {
  if (!root_directory_.empty() && !keep_directory_) {
    RemoveTree(root_directory_);
  }
  root_directory_.clear();
  aimodel_path_.clear();
  functions_.clear();
  keep_directory_ = false;
}

}  // namespace litert::apple_coreai
