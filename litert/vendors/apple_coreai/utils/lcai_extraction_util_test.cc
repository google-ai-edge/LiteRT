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

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/test/matchers.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"

namespace litert::apple_coreai {
namespace {

using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::MatchesRegex;
using ::testing::Optional;
using ::testing::StartsWith;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;
using ::testing::litert::IsOkAndHolds;

// Byte offset of the size prefix and of the root offset in a container.
constexpr size_t kSizePrefixOffset = 0;
constexpr size_t kRootOffsetOffset = sizeof(flatbuffers::uoffset_t);
// Byte offset of the "LCAI" identifier in a container.
constexpr size_t kIdentifierOffset = 2 * sizeof(flatbuffers::uoffset_t);
// Smallest container the parser accepts for the header checks.
constexpr size_t kMinContainerSize =
    kIdentifierOffset + flatbuffers::kFileIdentifierLength;

// Number of raw data bytes that `BuildPayload` appends after the manifest.
constexpr size_t kDataRegionSize = 16;
// Contents that `BuildPayload` places at the start of the data region.
constexpr absl::string_view kDataRegionPrefix = "abc";

// Permission bits the extraction must give to directories and files.
constexpr mode_t kPrivateDirectoryMode = 0700;
constexpr mode_t kPrivateFileMode = 0600;

struct EntrySpec {
  std::string path;
  uint64_t offset = 0;
  uint64_t size = kDataRegionPrefix.size();
};

// Port and function specs as the tests want them serialized; no validation.
struct PortSpec {
  std::string name;
  std::vector<int64_t> shape = {1};
  int32_t element_type = schema::LcaiElementType_FLOAT32;
};

struct FunctionSpec {
  std::string name;
  std::vector<PortSpec> inputs = {{"x"}};
  std::vector<PortSpec> outputs = {{"y"}};
};

uint64_t AlignUp(uint64_t value) {
  return (value + kLcaiAlignment - 1) / kLcaiAlignment * kLcaiAlignment;
}

std::vector<flatbuffers::Offset<schema::LcaiPort>> BuildPorts(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<PortSpec>& ports) {
  std::vector<flatbuffers::Offset<schema::LcaiPort>> offsets;
  offsets.reserve(ports.size());
  for (const PortSpec& port : ports) {
    offsets.push_back(schema::CreateLcaiPort(
        builder, builder.CreateString(port.name),
        builder.CreateVector(port.shape),
        static_cast<schema::LcaiElementType>(port.element_type)));
  }
  return offsets;
}

// Builds a size-prefixed manifest exactly like the AOT writer does, with
// defaults forced so that `version` is always serialized. `functions` is
// `std::nullopt` for a manifest without a `functions` field, as written before
// the field existed.
std::vector<uint8_t> BuildManifest(
    absl::Span<const EntrySpec> entries, uint64_t data_offset,
    uint32_t version = kLcaiContainerVersion,
    const std::optional<std::vector<FunctionSpec>>& functions = std::nullopt) {
  flatbuffers::FlatBufferBuilder builder;
  builder.ForceDefaults(true);
  std::vector<flatbuffers::Offset<schema::LcaiFileEntry>> file_offsets;
  file_offsets.reserve(entries.size());
  for (const EntrySpec& entry : entries) {
    file_offsets.push_back(schema::CreateLcaiFileEntry(
        builder, builder.CreateString(entry.path), entry.offset, entry.size));
  }
  flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<schema::LcaiFunction>>>
      function_vector = 0;
  if (functions.has_value()) {
    std::vector<flatbuffers::Offset<schema::LcaiFunction>> function_offsets;
    function_offsets.reserve(functions->size());
    for (const FunctionSpec& function : *functions) {
      function_offsets.push_back(schema::CreateLcaiFunction(
          builder, builder.CreateString(function.name),
          builder.CreateVector(BuildPorts(builder, function.inputs)),
          builder.CreateVector(BuildPorts(builder, function.outputs))));
    }
    function_vector = builder.CreateVector(function_offsets);
  }
  const flatbuffers::Offset<schema::LcaiManifest> root =
      schema::CreateLcaiManifest(builder, version, data_offset,
                                 builder.CreateVector(file_offsets),
                                 function_vector);
  schema::FinishSizePrefixedLcaiManifestBuffer(builder, root);
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

// Builds a complete container: manifest, zero padding, then a
// `kDataRegionSize`-byte data region that starts with `kDataRegionPrefix`.
std::vector<uint8_t> BuildPayload(
    const std::vector<EntrySpec>& entries = {{"main.mlirb"}},
    uint32_t version = kLcaiContainerVersion,
    const std::optional<std::vector<FunctionSpec>>& functions = std::nullopt) {
  const uint64_t data_offset =
      AlignUp(BuildManifest(entries, 0, version, functions).size());
  std::vector<uint8_t> payload =
      BuildManifest(entries, data_offset, version, functions);
  payload.resize(data_offset + kDataRegionSize, 0);
  absl::c_copy(kDataRegionPrefix, payload.begin() + data_offset);
  return payload;
}

// Builds a container that declares `functions` and packs one file.
std::vector<uint8_t> BuildPayloadWithFunctions(
    const std::vector<FunctionSpec>& functions) {
  return BuildPayload({{"main.mlirb"}}, kLcaiContainerVersion, functions);
}

// Builds a container whose data region holds `contents` back to back, each
// one aligned, and returns it with the matching entry specs.
std::pair<std::vector<uint8_t>, std::vector<EntrySpec>> BuildPayloadWithFiles(
    const std::vector<std::pair<std::string, std::string>>& contents) {
  std::vector<EntrySpec> entries;
  uint64_t cursor = 0;
  for (const auto& [path, data] : contents) {
    cursor = AlignUp(cursor);
    entries.push_back({path, cursor, data.size()});
    cursor += data.size();
  }
  const uint64_t data_offset = AlignUp(BuildManifest(entries, 0).size());
  std::vector<uint8_t> payload = BuildManifest(entries, data_offset);
  payload.resize(data_offset + cursor, 0);
  for (size_t i = 0; i < contents.size(); ++i) {
    const std::string& data = contents[i].second;
    absl::c_copy(data, payload.begin() + data_offset + entries[i].offset);
  }
  return {std::move(payload), std::move(entries)};
}

absl::Span<const uint8_t> AsSpan(const std::vector<uint8_t>& bytes) {
  return absl::MakeConstSpan(bytes);
}

void WriteUint32(std::vector<uint8_t>& payload, size_t offset, uint32_t value) {
  flatbuffers::WriteScalar<uint32_t>(payload.data() + offset, value);
}

uint32_t ReadUint32(const std::vector<uint8_t>& payload, size_t offset) {
  return flatbuffers::ReadScalar<uint32_t>(payload.data() + offset);
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream), {});
}

std::optional<mode_t> PermissionsOf(const std::filesystem::path& path) {
  struct stat info;
  if (lstat(path.c_str(), &info) != 0) {
    return std::nullopt;
  }
  return info.st_mode & 0777;
}

// A fresh, uniquely named directory below the test's temporary directory that
// is removed again when the test ends.
class ScopedTestDirectory {
 public:
  ScopedTestDirectory() {
    std::string pattern =
        (std::filesystem::path(testing::TempDir()) / "lcai_test_XXXXXX")
            .native();
    ABSL_CHECK(mkdtemp(pattern.data()) != nullptr) << pattern;
    path_ = pattern;
  }
  ~ScopedTestDirectory() {
    // Undo any permission restriction a test may have applied.
    chmod(path_.c_str(), kPrivateDirectoryMode);
    std::filesystem::remove_all(path_);
  }
  ScopedTestDirectory(const ScopedTestDirectory&) = delete;
  ScopedTestDirectory& operator=(const ScopedTestDirectory&) = delete;

  const std::filesystem::path& path() const { return path_; }
  std::filesystem::path operator/(absl::string_view name) const {
    return path_ / std::string(name);
  }

 private:
  std::filesystem::path path_;
};

// Temporarily overrides `TMPDIR`, which `std::filesystem::temp_directory_path`
// honors, so that default-location extractions stay inside the test sandbox.
class ScopedTmpdir {
 public:
  explicit ScopedTmpdir(const std::filesystem::path& directory) {
    const char* previous = std::getenv("TMPDIR");
    if (previous != nullptr) {
      previous_ = previous;
    }
    setenv("TMPDIR", directory.c_str(), /*overwrite=*/1);
  }
  ~ScopedTmpdir() {
    if (previous_.has_value()) {
      setenv("TMPDIR", previous_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv("TMPDIR");
    }
  }
  ScopedTmpdir(const ScopedTmpdir&) = delete;
  ScopedTmpdir& operator=(const ScopedTmpdir&) = delete;

 private:
  std::optional<std::string> previous_;
};

// Temporarily changes the working directory and restores it afterwards.
class ScopedWorkingDirectory {
 public:
  explicit ScopedWorkingDirectory(const std::filesystem::path& directory)
      : previous_(std::filesystem::current_path()) {
    std::filesystem::current_path(directory);
  }
  ~ScopedWorkingDirectory() { std::filesystem::current_path(previous_); }
  ScopedWorkingDirectory(const ScopedWorkingDirectory&) = delete;
  ScopedWorkingDirectory& operator=(const ScopedWorkingDirectory&) = delete;

 private:
  std::filesystem::path previous_;
};

// A relative path with more bytes than any PATH_MAX, made of components that
// each respect `kLcaiMaxPathComponentLength`. Creating it fails with
// ENAMETOOLONG part-way through, after earlier entries were already written.
std::string PathLongerThanPathMax() {
  constexpr size_t kComponents = 20;
  constexpr size_t kComponentLength = 250;
  std::string path;
  for (size_t i = 0; i < kComponents; ++i) {
    absl::StrAppend(&path, i == 0 ? "" : "/",
                    std::string(kComponentLength, 'd'));
  }
  return path;
}

// ---------------------------------------------------------------------------
// ParseLcaiPayload: well-formed containers.

TEST(ParseLcaiPayloadTest, ReturnsAbsoluteRangesForTwoFileContainer) {
  const auto [payload, entries] = BuildPayloadWithFiles(
      {{"meta/ports.json", "{\"inputs\":[]}"}, {"weights/main.mlirb", "abc"}});
  ASSERT_EQ(entries.size(), 2);

  LITERT_ASSERT_OK_AND_ASSIGN(std::vector<LcaiFileRange> files,
                              ParseLcaiPayload(AsSpan(payload)));
  ASSERT_EQ(files.size(), 2);
  for (size_t i = 0; i < files.size(); ++i) {
    EXPECT_EQ(files[i].path, entries[i].path);
    EXPECT_EQ(files[i].size, entries[i].size);
    EXPECT_GE(files[i].offset, entries[i].offset);
    EXPECT_EQ(files[i].offset % kLcaiAlignment, 0);
    EXPECT_LE(files[i].offset + files[i].size, payload.size());
  }
  EXPECT_EQ(absl::string_view(
                reinterpret_cast<const char*>(payload.data() + files[0].offset),
                files[0].size),
            "{\"inputs\":[]}");
  EXPECT_EQ(absl::string_view(
                reinterpret_cast<const char*>(payload.data() + files[1].offset),
                files[1].size),
            "abc");
}

TEST(ParseLcaiPayloadTest, AcceptsEmptyFileSharingOffsetWithNextFile) {
  EXPECT_THAT(
      ParseLcaiPayload(AsSpan(BuildPayload(
          {{"a", 0, 3}, {"empty", 8, 0}, {"also_empty", 8, 0}, {"b", 8, 4}}))),
      IsOkAndHolds(ElementsAre(Field(&LcaiFileRange::path, "a"),
                               Field(&LcaiFileRange::path, "empty"),
                               Field(&LcaiFileRange::path, "also_empty"),
                               Field(&LcaiFileRange::path, "b"))));
}

TEST(ParseLcaiPayloadTest, AcceptsContainerWithoutFiles) {
  EXPECT_THAT(ParseLcaiPayload(AsSpan(BuildPayload({}))),
              IsOkAndHolds(IsEmpty()));
}

TEST(ParseLcaiPayloadTest, AcceptsTrailingBytesAfterLastFile) {
  // `BuildPayload` leaves 13 unused bytes after the 3-byte file.
  EXPECT_THAT(ParseLcaiPayload(AsSpan(BuildPayload())), IsOk());
}

TEST(ParseLcaiPayloadTest, AcceptsValidPaths) {
  for (const std::string& path :
       {std::string("weights/sub/dir/file.bin"), std::string("a.b"),
        std::string("...three_dots"), std::string("модель.bin"),
        std::string(kLcaiMaxPathComponentLength, 'x'),
        absl::StrCat("dir/", std::string(kLcaiMaxPathComponentLength, 'y'))}) {
    EXPECT_THAT(ParseLcaiPayload(AsSpan(BuildPayload({{path}}))), IsOk())
        << path;
  }
}

TEST(ParseLcaiPayloadTest, AcceptsMaximumNumberOfFiles) {
  std::vector<EntrySpec> entries;
  entries.reserve(kLcaiMaxFileEntries);
  for (size_t i = 0; i < kLcaiMaxFileEntries; ++i) {
    entries.push_back({absl::StrCat("f", i), 0, 0});
  }
  EXPECT_THAT(ParseLcaiPayload(AsSpan(BuildPayload(entries))), IsOk());
}

// ---------------------------------------------------------------------------
// ParseLcaiPayload: header problems.

TEST(ParseLcaiPayloadTest, RejectsNullAndShortPayloads) {
  EXPECT_THAT(ParseLcaiPayload(absl::Span<const uint8_t>()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  const std::vector<uint8_t> payload = BuildPayload();
  for (size_t size = 0; size < kMinContainerSize; ++size) {
    EXPECT_THAT(ParseLcaiPayload(absl::MakeConstSpan(payload).first(size)),
                IsError(kLiteRtStatusErrorInvalidArgument))
        << size;
  }
}

TEST(ParseLcaiPayloadTest, RejectsMisalignedBaseAddressNamingBothAlignments) {
  const std::vector<uint8_t> payload = BuildPayload();
  // Heap allocations are at least 8-byte aligned, so shifting by 4 yields a
  // base address whose alignment is exactly 4.
  constexpr size_t kShift = 4;
  std::vector<uint8_t> shifted(payload.size() + kShift);
  absl::c_copy(payload, shifted.begin() + kShift);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(shifted.data()) % kLcaiAlignment, 0);

  const Expected<std::vector<LcaiFileRange>> result = ParseLcaiPayload(
      absl::MakeConstSpan(shifted).subspan(kShift, payload.size()));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(),
              AllOf(HasSubstr("only 4-byte aligned"),
                    HasSubstr("requires 8-byte alignment")));
}

TEST(ParseLcaiPayloadTest, RejectsWrongFileIdentifier) {
  std::vector<uint8_t> payload = BuildPayload();
  payload[kIdentifierOffset] = 'X';
  const Expected<std::vector<LcaiFileRange>> result =
      ParseLcaiPayload(AsSpan(payload));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(),
              AllOf(HasSubstr("expected file identifier \"LCAI\""),
                    HasSubstr("found \"XCAI\"")));

  // A legacy ZIP archive is reported with its escaped magic bytes.
  const std::string zip = absl::StrCat("PK\x03\x04", std::string(60, '\0'));
  std::vector<uint8_t> zip_bytes(zip.begin(), zip.end());
  const Expected<std::vector<LcaiFileRange>> zip_result =
      ParseLcaiPayload(AsSpan(zip_bytes));
  ASSERT_THAT(zip_result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(zip_result.Error().Message(), HasSubstr("file identifier"));
}

TEST(ParseLcaiPayloadTest, RejectsUnsupportedVersions) {
  for (const uint32_t version :
       {0u, 2u, std::numeric_limits<uint32_t>::max()}) {
    const Expected<std::vector<LcaiFileRange>> result =
        ParseLcaiPayload(AsSpan(BuildPayload({{"main.mlirb"}}, version)));
    ASSERT_THAT(result, IsError(kLiteRtStatusErrorIncompatibleByteCodeVersion))
        << version;
    EXPECT_THAT(result.Error().Message(),
                HasSubstr(absl::StrCat("version ", version)));
  }
}

TEST(ParseLcaiPayloadTest, RejectsSizePrefixBeyondPayload) {
  std::vector<uint8_t> payload = BuildPayload();
  WriteUint32(payload, kSizePrefixOffset, std::numeric_limits<uint32_t>::max());
  EXPECT_THAT(ParseLcaiPayload(AsSpan(payload)),
              IsError(kLiteRtStatusErrorInvalidArgument));

  payload = BuildPayload();
  WriteUint32(payload, kSizePrefixOffset,
              static_cast<uint32_t>(payload.size() - sizeof(uint32_t) + 1));
  EXPECT_THAT(ParseLcaiPayload(AsSpan(payload)),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(ParseLcaiPayloadTest, RejectsManifestThatDoesNotVerify) {
  // Root offset pointing far outside the manifest.
  std::vector<uint8_t> payload = BuildPayload();
  WriteUint32(payload, kRootOffsetOffset, 0xfffffff0);
  EXPECT_THAT(ParseLcaiPayload(AsSpan(payload)),
              IsError(kLiteRtStatusErrorInvalidArgument));

  // Root offset pointing at the identifier instead of a table.
  payload = BuildPayload();
  WriteUint32(payload, kRootOffsetOffset, 4);
  EXPECT_THAT(ParseLcaiPayload(AsSpan(payload)),
              IsError(kLiteRtStatusErrorInvalidArgument));

  // A size prefix that cuts the manifest short truncates the vectors and
  // strings that the builder placed at its end.
  payload = BuildPayload({{"weights/main.mlirb"}, {"meta/ports.json", 8, 1}});
  WriteUint32(payload, kSizePrefixOffset,
              ReadUint32(payload, kSizePrefixOffset) - 8);
  const Expected<std::vector<LcaiFileRange>> truncated =
      ParseLcaiPayload(AsSpan(payload));
  ASSERT_THAT(truncated, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(truncated.Error().Message(),
              HasSubstr("not a valid LcaiManifest FlatBuffer"));

  // A bare manifest with no data region at all.
  const std::vector<uint8_t> manifest = BuildManifest({{"file"}}, 0);
  EXPECT_THAT(ParseLcaiPayload(AsSpan(manifest)),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(ParseLcaiPayloadTest, RejectsBadDataOffset) {
  const std::vector<EntrySpec> entries = {{"main.mlirb"}};
  const size_t manifest_size = BuildManifest(entries, 0).size();
  const uint64_t aligned = AlignUp(manifest_size);

  const auto payload_with_data_offset = [&](uint64_t data_offset) {
    std::vector<uint8_t> payload = BuildManifest(entries, data_offset);
    payload.resize(aligned + kDataRegionSize, 0);
    return payload;
  };

  // Not a multiple of the alignment.
  Expected<std::vector<LcaiFileRange>> result =
      ParseLcaiPayload(AsSpan(payload_with_data_offset(aligned + 4)));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(), HasSubstr("not a multiple of 8"));

  // Inside the manifest.
  result = ParseLcaiPayload(AsSpan(payload_with_data_offset(0)));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(), HasSubstr("inside"));

  // Beyond the payload.
  result = ParseLcaiPayload(
      AsSpan(payload_with_data_offset(aligned + kDataRegionSize + 8)));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(), HasSubstr("exceeds"));

  // Exactly at the end is fine when no file needs data.
  const std::vector<EntrySpec> empty_file = {{"empty", 0, 0}};
  const uint64_t end = AlignUp(BuildManifest(empty_file, 0).size());
  std::vector<uint8_t> payload = BuildManifest(empty_file, end);
  payload.resize(end, 0);
  EXPECT_THAT(ParseLcaiPayload(AsSpan(payload)), IsOk());
}

// ---------------------------------------------------------------------------
// ParseLcaiPayload: file table problems.

TEST(ParseLcaiPayloadTest, RejectsFileRangesOutsideTheDataRegion) {
  for (const EntrySpec& entry : std::vector<EntrySpec>{
           // One byte past the 16-byte data region.
           {"file", 8, kDataRegionSize - 8 + 1},
           // Offset itself past the data region, even for an empty file.
           {"file", kDataRegionSize + 8, 0},
           // Additions that would wrap around.
           {"file", std::numeric_limits<uint64_t>::max() - 7, 16},
           {"file", 0, std::numeric_limits<uint64_t>::max()},
           {"file", 8, std::numeric_limits<uint64_t>::max() - 4},
       }) {
    const Expected<std::vector<LcaiFileRange>> result =
        ParseLcaiPayload(AsSpan(BuildPayload({entry})));
    ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument))
        << entry.offset << " " << entry.size;
    EXPECT_THAT(result.Error().Message(), HasSubstr("exceeds the"));
  }
  // The last byte of the data region is still reachable.
  EXPECT_THAT(ParseLcaiPayload(AsSpan(BuildPayload({{"file", 8, 8}}))), IsOk());
}

TEST(ParseLcaiPayloadTest, RejectsMisalignedFileOffsets) {
  for (const EntrySpec& entry :
       std::vector<EntrySpec>{{"file", 1, 1}, {"file", 4, 0}, {"file", 7, 3}}) {
    const Expected<std::vector<LcaiFileRange>> result =
        ParseLcaiPayload(AsSpan(BuildPayload({entry})));
    ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument))
        << entry.offset;
    EXPECT_THAT(result.Error().Message(), HasSubstr("not a multiple of 8"));
  }
}

TEST(ParseLcaiPayloadTest, RejectsOverlappingFileRanges) {
  for (const std::vector<EntrySpec>& entries :
       std::vector<std::vector<EntrySpec>>{
           {{"a", 0, 9}, {"b", 8, 1}},
           {{"b", 8, 1}, {"a", 0, 9}},
           {{"a", 0, 1}, {"b", 0, 1}},
           {{"a", 0, 16}, {"b", 8, 0}},
       }) {
    const Expected<std::vector<LcaiFileRange>> result =
        ParseLcaiPayload(AsSpan(BuildPayload(entries)));
    ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
    EXPECT_THAT(result.Error().Message(), HasSubstr("overlaps"));
  }
}

TEST(ParseLcaiPayloadTest, RejectsInvalidPaths) {
  const std::string overlong(kLcaiMaxPathComponentLength + 1, 'x');
  for (const std::string& path : std::vector<std::string>{
           "/abs", "../escape", "a/../b", "a/./b", ".", "..", "a//b", "a/", "",
           "a\\b", std::string("a\0b", 3),
           // Invalid, overlong and surrogate UTF-8 sequences.
           "\xff", "\xc0\xaf", "\xed\xa0\x80", "ok/\xe2\x82",
           // Components longer than NAME_MAX.
           overlong, absl::StrCat("dir/", overlong),
           absl::StrCat(overlong, "/file")}) {
    EXPECT_THAT(ParseLcaiPayload(AsSpan(BuildPayload({{path}}))),
                IsError(kLiteRtStatusErrorInvalidArgument))
        << path;
  }
}

TEST(ParseLcaiPayloadTest, ReportsComponentLengthLimit) {
  const Expected<std::vector<LcaiFileRange>> result = ParseLcaiPayload(AsSpan(
      BuildPayload({{std::string(kLcaiMaxPathComponentLength + 45, 'x')}})));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(),
              AllOf(HasSubstr("300-byte component"),
                    HasSubstr("limited to 255 bytes")));
}

TEST(ParseLcaiPayloadTest, RejectsDuplicateAndCollidingPaths) {
  for (const std::vector<EntrySpec>& entries :
       std::vector<std::vector<EntrySpec>>{
           {{"same", 0, 0}, {"same", 0, 0}},
           {{"file", 0, 0}, {"file/child", 0, 0}},
           {{"a/b", 0, 0}, {"a", 0, 0}},
           {{"a/b/c", 0, 0}, {"x", 0, 0}, {"a/b", 0, 0}},
       }) {
    EXPECT_THAT(ParseLcaiPayload(AsSpan(BuildPayload(entries))),
                IsError(kLiteRtStatusErrorInvalidArgument))
        << entries.front().path;
  }
  // Sharing a directory is of course fine.
  EXPECT_THAT(ParseLcaiPayload(AsSpan(
                  BuildPayload({{"a/b", 0, 0}, {"a/c", 0, 0}, {"ab", 0, 0}}))),
              IsOk());
}

TEST(ParseLcaiPayloadTest, RejectsTooManyFiles) {
  std::vector<EntrySpec> entries;
  entries.reserve(kLcaiMaxFileEntries + 1);
  for (size_t i = 0; i <= kLcaiMaxFileEntries; ++i) {
    entries.push_back({absl::StrCat("f", i), 0, 0});
  }
  const Expected<std::vector<LcaiFileRange>> result =
      ParseLcaiPayload(AsSpan(BuildPayload(entries)));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(), HasSubstr("at most 65536"));
}

TEST(ParseLcaiPayloadTest, VerifiesOnlyTheManifestOfHugePayloads) {
  // A file located 4 GiB into the payload: far beyond what the 32-bit
  // FlatBuffers verifier could inspect if it were handed the whole payload.
  constexpr uint64_t kFileOffset = uint64_t{1} << 32;
  constexpr uint64_t kDataOffset = 256;
  const std::vector<uint8_t> manifest =
      BuildManifest({{"large", kFileOffset, 8}}, kDataOffset);
  ASSERT_LE(manifest.size(), kDataOffset);
  const size_t size = kDataOffset + kFileOffset + 8;
  void* mapping = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (mapping == MAP_FAILED) {
    GTEST_SKIP() << "Cannot reserve " << size << " bytes of address space";
  }
  std::memcpy(mapping, manifest.data(), manifest.size());

  EXPECT_THAT(ParseLcaiPayload(absl::MakeConstSpan(
                  static_cast<const uint8_t*>(mapping), size)),
              IsOkAndHolds(ElementsAre(AllOf(
                  Field(&LcaiFileRange::path, "large"),
                  Field(&LcaiFileRange::offset, kDataOffset + kFileOffset),
                  Field(&LcaiFileRange::size, 8)))));
  munmap(mapping, size);
}

// ---------------------------------------------------------------------------
// ParseLcaiContainer: port contract.

TEST(ParseLcaiContainerTest, ContainerWithoutFunctionsFieldHasNoFunctions) {
  LITERT_ASSERT_OK_AND_ASSIGN(LcaiContainer container,
                              ParseLcaiContainer(AsSpan(BuildPayload())));
  EXPECT_THAT(container.files,
              ElementsAre(Field(&LcaiFileRange::path, "main.mlirb")));
  EXPECT_THAT(container.functions, IsEmpty());

  // An empty `functions` vector is just as acceptable.
  LITERT_ASSERT_OK_AND_ASSIGN(
      container, ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions({}))));
  EXPECT_THAT(container.functions, IsEmpty());
}

TEST(ParseLcaiContainerTest, ReturnsFunctionsInManifestOrder) {
  const std::vector<FunctionSpec> functions = {
      {"serving_default",
       {{"x", {1, 8}, schema::LcaiElementType_FLOAT32},
        {"mask", {1, 8}, schema::LcaiElementType_BOOL}},
       {{"logits", {1, 8, 32}, schema::LcaiElementType_FLOAT16},
        {"scalar", {}, schema::LcaiElementType_INT32}}},
      {"decode", {}, {{"out", {4}, schema::LcaiElementType_INT8}}},
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      LcaiContainer container,
      ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions(functions))));

  ASSERT_EQ(container.functions.size(), 2);
  const LcaiFunctionSpec& first = container.functions[0];
  EXPECT_EQ(first.name, "serving_default");
  ASSERT_EQ(first.inputs.size(), 2);
  EXPECT_EQ(first.inputs[0].name, "x");
  EXPECT_THAT(first.inputs[0].shape, ElementsAre(1, 8));
  EXPECT_EQ(first.inputs[0].element_type, schema::LcaiElementType_FLOAT32);
  EXPECT_EQ(first.inputs[1].name, "mask");
  EXPECT_EQ(first.inputs[1].element_type, schema::LcaiElementType_BOOL);
  ASSERT_EQ(first.outputs.size(), 2);
  EXPECT_EQ(first.outputs[0].name, "logits");
  EXPECT_THAT(first.outputs[0].shape, ElementsAre(1, 8, 32));
  EXPECT_EQ(first.outputs[0].element_type, schema::LcaiElementType_FLOAT16);
  EXPECT_EQ(first.outputs[1].name, "scalar");
  EXPECT_THAT(first.outputs[1].shape, IsEmpty());
  const LcaiFunctionSpec& second = container.functions[1];
  EXPECT_EQ(second.name, "decode");
  EXPECT_THAT(second.inputs, IsEmpty());
  ASSERT_EQ(second.outputs.size(), 1);
  EXPECT_EQ(second.outputs[0].element_type, schema::LcaiElementType_INT8);
}

TEST(ParseLcaiContainerTest, AcceptsEveryElementTypeAndLongestNames) {
  std::vector<PortSpec> inputs;
  for (const schema::LcaiElementType type :
       schema::EnumValuesLcaiElementType()) {
    inputs.push_back({absl::StrCat("in_", static_cast<int>(type)), {2}, type});
  }
  const std::string longest(kLcaiMaxNameLength, 'n');
  EXPECT_THAT(ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions(
                  {{longest, inputs, {{longest, {0, 3}}}}}))),
              IsOk());
  // A name may repeat across directions and across functions' ports.
  EXPECT_THAT(ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions(
                  {{"f", {{"x"}}, {{"x"}}}, {"g", {{"x"}}, {{"x"}}}}))),
              IsOk());
}

TEST(ParseLcaiContainerTest, RejectsBadFunctionNames) {
  const std::string overlong(kLcaiMaxNameLength + 1, 'n');
  for (const std::string& name :
       std::vector<std::string>{"", std::string("a\0b", 3), "\xff", overlong}) {
    const Expected<LcaiContainer> result =
        ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions({{name}})));
    ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument))
        << absl::CHexEscape(name);
    EXPECT_THAT(result.Error().Message(), HasSubstr("function name"));
  }
}

TEST(ParseLcaiContainerTest, RejectsDuplicateFunctionNames) {
  const Expected<LcaiContainer> result = ParseLcaiContainer(
      AsSpan(BuildPayloadWithFunctions({{"main"}, {"other"}, {"main"}})));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(),
              HasSubstr("duplicate function name \"main\""));
}

TEST(ParseLcaiContainerTest, RejectsBadPorts) {
  const std::string overlong(kLcaiMaxNameLength + 1, 'p');
  struct Case {
    std::vector<PortSpec> inputs;
    std::vector<PortSpec> outputs;
    std::string message;
  };
  for (const Case& bad : std::vector<Case>{
           {{{""}}, {{"y"}}, "input name \"\" is empty"},
           {{{"x"}}, {{std::string("y\0", 2)}}, "contains a NUL byte"},
           {{{"\xc0\xaf"}}, {{"y"}}, "not well-formed UTF-8"},
           {{{overlong}}, {{"y"}}, "names are limited to 255"},
           {{{"x"}, {"x"}}, {{"y"}}, "declares the input name \"x\" twice"},
           {{{"x"}}, {{"y"}, {"y"}}, "declares the output name \"y\" twice"},
           {{{"x", {1, -1}}}, {{"y"}}, "negative dimension -1"},
           {{{"x", std::vector<int64_t>(kLcaiMaxPortRank + 1, 1)}},
            {{"y"}},
            "input \"x\" has rank 9; at most 8 is allowed"},
           {{{"x"}}, {{"y", {2, 3}, 5}}, "unknown element type 5"},
           {{{"x"}}, {{"y", {2}, 42}}, "unknown element type 42"},
           {{{"x"}}, {{"y", {2}, -1}}, "unknown element type -1"},
       }) {
    const Expected<LcaiContainer> result = ParseLcaiContainer(
        AsSpan(BuildPayloadWithFunctions({{"f", bad.inputs, bad.outputs}})));
    ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument))
        << bad.message;
    EXPECT_THAT(result.Error().Message(),
                AllOf(HasSubstr("function \"f\""), HasSubstr(bad.message)));
  }
  const std::vector<int64_t> max_rank(kLcaiMaxPortRank, 1);
  EXPECT_THAT(ParseLcaiContainer(AsSpan(
                  BuildPayloadWithFunctions({{"f", {{"x", max_rank}}}}))),
              IsOk());
}

TEST(ParseLcaiContainerTest, EnforcesFunctionAndPortLimits) {
  std::vector<FunctionSpec> functions;
  functions.reserve(kLcaiMaxFunctionEntries + 1);
  for (size_t i = 0; i <= kLcaiMaxFunctionEntries; ++i) {
    functions.push_back({absl::StrCat("f", i), {}, {}});
  }
  Expected<LcaiContainer> result =
      ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions(functions)));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(),
              HasSubstr(absl::StrCat("at most ", kLcaiMaxFunctionEntries)));
  functions.pop_back();
  EXPECT_THAT(ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions(functions))),
              IsOk());

  std::vector<PortSpec> ports;
  ports.reserve(kLcaiMaxPortEntries + 1);
  for (size_t i = 0; i <= kLcaiMaxPortEntries; ++i) {
    ports.push_back({absl::StrCat("p", i), {}});
  }
  result = ParseLcaiContainer(
      AsSpan(BuildPayloadWithFunctions({{"f", ports, {{"y"}}}})));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(),
              HasSubstr(absl::StrCat("at most ", kLcaiMaxPortEntries)));
  ports.pop_back();
  EXPECT_THAT(ParseLcaiContainer(
                  AsSpan(BuildPayloadWithFunctions({{"f", ports, {{"y"}}}}))),
              IsOk());
  EXPECT_THAT(ParseLcaiContainer(
                  AsSpan(BuildPayloadWithFunctions({{"f", {{"x"}}, ports}}))),
              IsOk());

  // The total over all functions is capped even when each one is within the
  // per-function cap.
  std::vector<FunctionSpec> many(kLcaiMaxTotalPorts / kLcaiMaxPortEntries);
  for (size_t i = 0; i < many.size(); ++i) {
    many[i] = {absl::StrCat("f", i), ports, {}};
  }
  EXPECT_THAT(ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions(many))),
              IsOk());
  many.push_back({"extra", {{"x"}}, {}});
  result = ParseLcaiContainer(AsSpan(BuildPayloadWithFunctions(many)));
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(result.Error().Message(),
              HasSubstr(absl::StrCat("more than ", kLcaiMaxTotalPorts)));
}

// The FlatBuffers verifier's table budget admits a manifest at every cap.
TEST(ParseLcaiContainerTest, AcceptsManifestAtEveryCapAtOnce) {
  std::vector<EntrySpec> entries;
  for (size_t i = 0; i < kLcaiMaxFileEntries; ++i) {
    entries.push_back({absl::StrCat("f", i), 0, 0});
  }
  const size_t ports_per_direction =
      kLcaiMaxTotalPorts / kLcaiMaxFunctionEntries / 2;
  FunctionSpec function;
  function.inputs.resize(ports_per_direction);
  function.outputs.resize(ports_per_direction);
  for (size_t i = 0; i < ports_per_direction; ++i) {
    function.inputs[i].name = absl::StrCat("i", i);
    function.outputs[i].name = absl::StrCat("o", i);
  }
  std::vector<FunctionSpec> functions(kLcaiMaxFunctionEntries, function);
  for (size_t i = 0; i < functions.size(); ++i) {
    functions[i].name = absl::StrCat("fn", i);
  }
  LITERT_ASSERT_OK_AND_ASSIGN(const LcaiContainer container,
                              ParseLcaiContainer(AsSpan(BuildPayload(
                                  entries, kLcaiContainerVersion, functions))));
  EXPECT_EQ(container.files.size(), kLcaiMaxFileEntries);
  EXPECT_EQ(container.functions.size(), kLcaiMaxFunctionEntries);
}

TEST(ParseLcaiContainerTest, MalformedPortContractFailsEveryReader) {
  const ScopedTestDirectory test_directory;
  const std::vector<uint8_t> payload =
      BuildPayloadWithFunctions({{"main"}, {"main"}});
  EXPECT_THAT(ParseLcaiPayload(AsSpan(payload)),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ExtractLcaiPayload(AsSpan(payload),
                                 (test_directory / "main.aimodel").native()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ExtractedAiModel::Create(AsSpan(payload), test_directory.path().native()),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));
}

TEST(ParseLcaiContainerTest, ExtractedAiModelCarriesTheFunctions) {
  const ScopedTestDirectory test_directory;
  const std::vector<uint8_t> payload = BuildPayloadWithFunctions(
      {{"main", {{"a", {2, 2}}, {"b", {2, 2}}}, {{"p", {2, 2}}}}});

  LITERT_ASSERT_OK_AND_ASSIGN(
      ExtractedAiModel model,
      ExtractedAiModel::Create(AsSpan(payload),
                               test_directory.path().native()));
  ASSERT_EQ(model.functions().size(), 1);
  EXPECT_EQ(model.functions()[0].name, "main");
  EXPECT_EQ(model.functions()[0].inputs.size(), 2);
  EXPECT_EQ(model.functions()[0].outputs.size(), 1);

  // Moves carry the contract along with the directory.
  ExtractedAiModel moved(std::move(model));
  // NOLINTNEXTLINE(bugprone-use-after-move): the moved-from state is the API.
  EXPECT_THAT(model.functions(), IsEmpty());
  ASSERT_EQ(moved.functions().size(), 1);
  LITERT_ASSERT_OK_AND_ASSIGN(
      ExtractedAiModel other,
      ExtractedAiModel::Create(AsSpan(BuildPayload()),
                               test_directory.path().native()));
  EXPECT_THAT(other.functions(), IsEmpty());
  other = std::move(moved);
  ASSERT_EQ(other.functions().size(), 1);
  EXPECT_EQ(other.functions()[0].inputs[1].name, "b");
}

// ---------------------------------------------------------------------------
// ExtractLcaiPayload.

TEST(ExtractLcaiPayloadTest, WritesFilesBelowNewDirectory) {
  const ScopedTestDirectory test_directory;
  const auto [payload, entries] = BuildPayloadWithFiles(
      {{"weights/main.mlirb", "abc"}, {"empty", ""}, {"a/b/c.json", "{}"}});
  const std::filesystem::path aimodel = test_directory / "main.aimodel";

  LITERT_ASSERT_OK(ExtractLcaiPayload(AsSpan(payload), aimodel.native()));

  EXPECT_EQ(ReadFile(aimodel / "weights/main.mlirb"), "abc");
  EXPECT_EQ(ReadFile(aimodel / "a/b/c.json"), "{}");
  EXPECT_TRUE(std::filesystem::is_regular_file(aimodel / "empty"));
  EXPECT_EQ(std::filesystem::file_size(aimodel / "empty"), 0);
  // Everything is private to the owner.
  EXPECT_THAT(PermissionsOf(aimodel), Optional(kPrivateDirectoryMode));
  EXPECT_THAT(PermissionsOf(aimodel / "weights"),
              Optional(kPrivateDirectoryMode));
  EXPECT_THAT(PermissionsOf(aimodel / "a/b"), Optional(kPrivateDirectoryMode));
  EXPECT_THAT(PermissionsOf(aimodel / "weights/main.mlirb"),
              Optional(kPrivateFileMode));
  EXPECT_THAT(PermissionsOf(aimodel / "empty"), Optional(kPrivateFileMode));
}

TEST(ExtractLcaiPayloadTest, RejectsEmptyDirectoryArgument) {
  EXPECT_THAT(ExtractLcaiPayload(AsSpan(BuildPayload()), ""),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(ExtractLcaiPayloadTest, RejectsExistingDirectoryAndKeepsItsContents) {
  const ScopedTestDirectory test_directory;
  const std::filesystem::path aimodel = test_directory / "main.aimodel";
  ASSERT_TRUE(std::filesystem::create_directory(aimodel));
  const std::filesystem::path sentinel = aimodel / "keep_me";
  std::ofstream(sentinel) << "precious";

  EXPECT_THAT(ExtractLcaiPayload(AsSpan(BuildPayload()), aimodel.native()),
              IsError(kLiteRtStatusErrorAlreadyExists));
  EXPECT_EQ(ReadFile(sentinel), "precious");
}

TEST(ExtractLcaiPayloadTest, RejectsExistingFileAndSymlink) {
  const ScopedTestDirectory test_directory;
  const std::filesystem::path file = test_directory / "a_file";
  std::ofstream(file) << "x";
  EXPECT_THAT(ExtractLcaiPayload(AsSpan(BuildPayload()), file.native()),
              IsError(kLiteRtStatusErrorAlreadyExists));
  EXPECT_EQ(ReadFile(file), "x");

  // A dangling symlink is not followed either.
  const std::filesystem::path link = test_directory / "dangling";
  std::filesystem::create_symlink(test_directory / "missing", link);
  EXPECT_THAT(ExtractLcaiPayload(AsSpan(BuildPayload()), link.native()),
              IsError(kLiteRtStatusErrorAlreadyExists));
  EXPECT_FALSE(std::filesystem::exists(test_directory / "missing"));
}

TEST(ExtractLcaiPayloadTest, FailsWhenParentDirectoryIsNotWritable) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "root bypasses directory permissions";
  }
  const ScopedTestDirectory test_directory;
  ASSERT_EQ(chmod(test_directory.path().c_str(), 0500), 0);

  EXPECT_THAT(ExtractLcaiPayload(AsSpan(BuildPayload()),
                                 (test_directory / "main.aimodel").native()),
              IsError(kLiteRtStatusErrorFileIO));
  EXPECT_FALSE(std::filesystem::exists(test_directory / "main.aimodel"));
}

TEST(ExtractLcaiPayloadTest, FailsWhenParentDirectoryIsMissing) {
  const ScopedTestDirectory test_directory;
  EXPECT_THAT(ExtractLcaiPayload(
                  AsSpan(BuildPayload()),
                  (test_directory / "missing" / "main.aimodel").native()),
              IsError(kLiteRtStatusErrorFileIO));
}

TEST(ExtractLcaiPayloadTest, DoesNotCreateDirectoryForMalformedPayload) {
  const ScopedTestDirectory test_directory;
  std::vector<uint8_t> payload = BuildPayload();
  payload[kIdentifierOffset] = 'X';
  EXPECT_THAT(ExtractLcaiPayload(AsSpan(payload),
                                 (test_directory / "main.aimodel").native()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));
}

TEST(ExtractLcaiPayloadTest, RemovesEverythingOnPartialFailure) {
  const ScopedTestDirectory test_directory;
  // The first file is written, then creating the second one's directories
  // fails with ENAMETOOLONG.
  const std::vector<uint8_t> payload =
      BuildPayload({{"valid", 0, 3}, {PathLongerThanPathMax(), 8, 1}});
  const std::filesystem::path aimodel = test_directory / "main.aimodel";

  const Expected<void> result =
      ExtractLcaiPayload(AsSpan(payload), aimodel.native());
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorFileIO));
  EXPECT_THAT(result.Error().Message(), HasSubstr("Cannot create directory"));
  EXPECT_FALSE(std::filesystem::exists(aimodel));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));
}

// ---------------------------------------------------------------------------
// ExtractedAiModel.

TEST(ExtractedAiModelTest, CreatesPrivateDirectoryAndRemovesItOnDestruction) {
  const ScopedTestDirectory test_directory;
  const auto [payload, entries] =
      BuildPayloadWithFiles({{"weights/main.mlirb", "abc"}, {"empty", ""}});

  std::string root;
  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        ExtractedAiModel model,
        ExtractedAiModel::Create(AsSpan(payload),
                                 test_directory.path().native()));
    root = model.root_directory();
    EXPECT_THAT(
        root,
        StartsWith((test_directory / kLcaiExtractionDirectoryPrefix).native()));
    EXPECT_EQ(model.aimodel_path(), (std::filesystem::path(root) /
                                     std::string(kLcaiAiModelDirectoryName))
                                        .native());
    EXPECT_TRUE(std::filesystem::path(root).is_absolute());
    EXPECT_THAT(PermissionsOf(root), Optional(kPrivateDirectoryMode));
    EXPECT_THAT(PermissionsOf(model.aimodel_path()),
                Optional(kPrivateDirectoryMode));
    EXPECT_EQ(ReadFile(std::filesystem::path(model.aimodel_path()) /
                       "weights/main.mlirb"),
              "abc");
    EXPECT_EQ(std::filesystem::file_size(
                  std::filesystem::path(model.aimodel_path()) / "empty"),
              0);
  }
  EXPECT_FALSE(std::filesystem::exists(root));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));
}

TEST(ExtractedAiModelTest, CreatesDistinctDirectoriesForEachExtraction) {
  const ScopedTestDirectory test_directory;
  const std::vector<uint8_t> payload = BuildPayload();

  LITERT_ASSERT_OK_AND_ASSIGN(
      ExtractedAiModel first,
      ExtractedAiModel::Create(AsSpan(payload),
                               test_directory.path().native()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      ExtractedAiModel second,
      ExtractedAiModel::Create(AsSpan(payload),
                               test_directory.path().native()));
  EXPECT_NE(first.root_directory(), second.root_directory());
  EXPECT_TRUE(std::filesystem::exists(first.aimodel_path()));
  EXPECT_TRUE(std::filesystem::exists(second.aimodel_path()));
}

TEST(ExtractedAiModelTest, ResolvesRelativeParentDirectoryToAbsolutePath) {
  const ScopedTestDirectory test_directory;
  std::string root;
  {
    const ScopedWorkingDirectory working_directory(test_directory.path());
    const std::filesystem::path cwd = std::filesystem::current_path();
    LITERT_ASSERT_OK_AND_ASSIGN(
        ExtractedAiModel model,
        ExtractedAiModel::Create(AsSpan(BuildPayload()), "."));
    root = model.root_directory();
    EXPECT_TRUE(std::filesystem::path(root).is_absolute());
    EXPECT_THAT(
        root,
        StartsWith(
            (cwd / std::string(kLcaiExtractionDirectoryPrefix)).native()));
    EXPECT_TRUE(std::filesystem::exists(model.aimodel_path()));
  }
  EXPECT_FALSE(std::filesystem::exists(root));
}

TEST(ExtractedAiModelTest, UsesSystemTemporaryDirectoryByDefault) {
  const ScopedTestDirectory test_directory;
  const ScopedTmpdir tmpdir(test_directory.path());

  LITERT_ASSERT_OK_AND_ASSIGN(ExtractedAiModel model,
                              ExtractedAiModel::Create(AsSpan(BuildPayload())));
  EXPECT_THAT(
      model.root_directory(),
      StartsWith((test_directory / kLcaiExtractionDirectoryPrefix).native()));
  EXPECT_TRUE(std::filesystem::exists(model.aimodel_path()));
}

TEST(ExtractedAiModelTest, MoveTransfersOwnership) {
  const ScopedTestDirectory test_directory;
  LITERT_ASSERT_OK_AND_ASSIGN(
      ExtractedAiModel source,
      ExtractedAiModel::Create(AsSpan(BuildPayload()),
                               test_directory.path().native()));
  const std::string root = source.root_directory();
  const std::string aimodel = source.aimodel_path();

  ExtractedAiModel moved(std::move(source));
  // NOLINTNEXTLINE(bugprone-use-after-move): the moved-from state is the API.
  EXPECT_THAT(source.root_directory(), IsEmpty());
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_THAT(source.aimodel_path(), IsEmpty());
  EXPECT_EQ(moved.root_directory(), root);
  EXPECT_EQ(moved.aimodel_path(), aimodel);
  EXPECT_TRUE(std::filesystem::exists(aimodel));

  // Move-assigning over an owner releases what it held.
  LITERT_ASSERT_OK_AND_ASSIGN(
      ExtractedAiModel other,
      ExtractedAiModel::Create(AsSpan(BuildPayload()),
                               test_directory.path().native()));
  const std::string other_root = other.root_directory();
  other = std::move(moved);
  EXPECT_FALSE(std::filesystem::exists(other_root));
  EXPECT_TRUE(std::filesystem::exists(aimodel));
  EXPECT_EQ(other.root_directory(), root);

  // Self-move keeps the directory alive.
  ExtractedAiModel& same = other;
  other = std::move(same);
  EXPECT_EQ(other.root_directory(), root);
  EXPECT_TRUE(std::filesystem::exists(aimodel));
}

TEST(ExtractedAiModelTest, LeavesNothingBehindWhenCreationFails) {
  const ScopedTestDirectory test_directory;

  // Malformed payload: rejected before any directory is created.
  std::vector<uint8_t> malformed = BuildPayload();
  malformed[kIdentifierOffset] = 'X';
  EXPECT_THAT(ExtractedAiModel::Create(AsSpan(malformed),
                                       test_directory.path().native()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));

  // Partial extraction failure: the extraction directory is removed again.
  const std::vector<uint8_t> partial =
      BuildPayload({{"valid", 0, 3}, {PathLongerThanPathMax(), 8, 1}});
  EXPECT_THAT(
      ExtractedAiModel::Create(AsSpan(partial), test_directory.path().native()),
      IsError(kLiteRtStatusErrorFileIO));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));

  // Missing parent directory.
  EXPECT_THAT(ExtractedAiModel::Create(AsSpan(BuildPayload()),
                                       (test_directory / "missing").native()),
              IsError(kLiteRtStatusErrorFileIO));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));
}

TEST(ExtractedAiModelTest, FailsWhenParentDirectoryIsNotWritable) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "root bypasses directory permissions";
  }
  const ScopedTestDirectory test_directory;
  ASSERT_EQ(chmod(test_directory.path().c_str(), 0500), 0);

  const Expected<ExtractedAiModel> result = ExtractedAiModel::Create(
      AsSpan(BuildPayload()), test_directory.path().native());
  ASSERT_THAT(result, IsError(kLiteRtStatusErrorFileIO));
  EXPECT_THAT(result.Error().Message(),
              AllOf(HasSubstr("Cannot create extraction directory in"),
                    HasSubstr(test_directory.path().native())));
}

// The kept cache directory is Apple-only; elsewhere `keep_directory` extracts
// privately.
#if defined(__APPLE__)
constexpr bool kHasKeptCache = true;
#else
constexpr bool kHasKeptCache = false;
#endif
constexpr absl::string_view kNoKeptCache = "the kept cache is Apple-only";

TEST(ExtractedAiModelTest,
     KeepDirectoryRetainsOnDestructionAndSubsequentNonKeepAdoptsAndRemoves) {
  if (!kHasKeptCache) {
    GTEST_SKIP() << kNoKeptCache;
  }
  const ScopedTestDirectory test_directory;
  const std::vector<uint8_t> payload = BuildPayload();

  std::string cached_root;
  std::string cached_aimodel;
  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        ExtractedAiModel cold,
        ExtractedAiModel::Create(AsSpan(payload),
                                 test_directory.path().native(),
                                 /*keep_directory=*/true));
    EXPECT_TRUE(cold.keep_directory());
    cached_root = cold.root_directory();
    cached_aimodel = cold.aimodel_path();
    EXPECT_TRUE(std::filesystem::exists(cached_aimodel));
  }
  // Preserved after `cold` is destroyed.
  EXPECT_TRUE(std::filesystem::exists(cached_aimodel));

  // A second `keep_directory = true` reuses the same deterministic path.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        ExtractedAiModel warm_keep,
        ExtractedAiModel::Create(AsSpan(payload),
                                 test_directory.path().native(),
                                 /*keep_directory=*/true));
    EXPECT_TRUE(warm_keep.keep_directory());
    EXPECT_EQ(warm_keep.root_directory(), cached_root);
    EXPECT_EQ(warm_keep.aimodel_path(), cached_aimodel);
  }
  EXPECT_TRUE(std::filesystem::exists(cached_aimodel));

  // A subsequent `keep_directory = false` adopts the existing cached directory
  // (preserving `aimodel_path()` for cache lookup) and removes it on exit.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        ExtractedAiModel warm_evict,
        ExtractedAiModel::Create(AsSpan(payload),
                                 test_directory.path().native(),
                                 /*keep_directory=*/false));
    EXPECT_FALSE(warm_evict.keep_directory());
    EXPECT_EQ(warm_evict.root_directory(), cached_root);
    EXPECT_EQ(warm_evict.aimodel_path(), cached_aimodel);
  }
  EXPECT_FALSE(std::filesystem::exists(cached_root));
  EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));
}

// Name of the kept cache that `Create` uses for `payload` in `directory`.
std::string KeptCacheName(const std::vector<uint8_t>& payload,
                          const std::filesystem::path& directory) {
  Expected<ExtractedAiModel> model = ExtractedAiModel::Create(
      AsSpan(payload), directory.native(), /*keep_directory=*/true);
  ABSL_CHECK(model.HasValue() && model->keep_directory());
  return std::filesystem::path(model->root_directory()).filename().string();
}

TEST(ExtractedAiModelTest, KeptCacheIsNamedBySha256OfThePayload) {
  if (!kHasKeptCache) {
    GTEST_SKIP() << kNoKeptCache;
  }
  const ScopedTestDirectory test_directory;
  const std::string name = KeptCacheName(BuildPayload(), test_directory.path());
  EXPECT_THAT(name, MatchesRegex("litert_coreai_cache_[0-9a-f]{64}"));
  EXPECT_EQ(KeptCacheName(BuildPayload(), test_directory.path()), name);
  EXPECT_NE(KeptCacheName(BuildPayload({{"x.mlirb"}}), test_directory.path()),
            name);
}

// Every entry below `directory` with its type, permissions and size.
std::string DescribeTree(const std::filesystem::path& directory) {
  std::vector<std::string> entries;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(directory)) {
    struct stat info;
    ABSL_CHECK_EQ(lstat(entry.path().c_str(), &info), 0);
    entries.push_back(absl::StrCat(entry.path().native(), " ", info.st_mode,
                                   " ", info.st_size, "\n"));
  }
  absl::c_sort(entries);
  return absl::StrJoin(entries, "");
}

TEST(ExtractedAiModelTest, UntrustedKeptCacheIsNeitherAdoptedNorTouched) {
  if (!kHasKeptCache) {
    GTEST_SKIP() << kNoKeptCache;
  }
  using Spoil = void (*)(const std::filesystem::path& cache);
  const Spoil group_writable = [](const std::filesystem::path& cache) {
    ABSL_CHECK_EQ(chmod(cache.c_str(), 0770), 0);
  };
  const Spoil symlink = [](const std::filesystem::path& cache) {
    std::filesystem::rename(cache, cache.native() + "_target");
    std::filesystem::create_directory_symlink(cache.native() + "_target",
                                              cache);
  };
  const Spoil truncated = [](const std::filesystem::path& cache) {
    std::filesystem::resize_file(cache / "main.aimodel/main.mlirb", 1);
  };
  const Spoil missing_file = [](const std::filesystem::path& cache) {
    std::filesystem::remove(cache / "main.aimodel/main.mlirb");
  };
  const std::vector<uint8_t> payload = BuildPayload();
  for (const Spoil spoil : {group_writable, symlink, truncated, missing_file}) {
    for (const bool keep_directory : {false, true}) {
      const ScopedTestDirectory test_directory;
      const std::filesystem::path cache =
          test_directory / KeptCacheName(payload, test_directory.path());
      spoil(cache);
      const std::string before = DescribeTree(test_directory.path());
      {
        LITERT_ASSERT_OK_AND_ASSIGN(
            ExtractedAiModel model,
            ExtractedAiModel::Create(AsSpan(payload),
                                     test_directory.path().native(),
                                     keep_directory));
        EXPECT_NE(model.root_directory(), cache.native());
        EXPECT_FALSE(model.keep_directory());
        EXPECT_EQ(ReadFile(model.aimodel_path() + "/main.mlirb"),
                  kDataRegionPrefix);
      }
      // The private extraction is gone and the untrusted cache is unchanged.
      EXPECT_EQ(DescribeTree(test_directory.path()), before);
    }
  }
}

TEST(ExtractedAiModelTest, ConcurrentKeptCreationsConvergeOnOneCache) {
  if (!kHasKeptCache) {
    GTEST_SKIP() << kNoKeptCache;
  }
  const ScopedTestDirectory test_directory;
  const std::vector<uint8_t> payload = BuildPayload();
  std::vector<std::string> roots(8);
  std::vector<std::thread> threads;
  for (std::string& root : roots) {
    threads.emplace_back([&] {
      LITERT_ASSERT_OK_AND_ASSIGN(
          ExtractedAiModel model,
          ExtractedAiModel::Create(AsSpan(payload),
                                   test_directory.path().native(),
                                   /*keep_directory=*/true));
      EXPECT_TRUE(model.keep_directory());
      root = model.root_directory();
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_THAT(roots, Each(roots[0]));
  // The losers of the race removed their staging directories.
  EXPECT_EQ(
      std::distance(std::filesystem::directory_iterator(test_directory.path()),
                    std::filesystem::directory_iterator()),
      1);
}

TEST(ExtractedAiModelTest, CompiledBundleIsExtractedAsAimodelc) {
  const ScopedTestDirectory test_directory;
  // Only a root `main-<soc>.mlirb` makes a bundle compiled.
  const std::vector<uint8_t> portable =
      BuildPayload({{"main.mlirb"}, {"weights/main-h17c.mlirb", 8, 3}});
  const std::vector<uint8_t> compiled =
      BuildPayload({{"main-h17c.mlirb"}, {"weights/w.bin", 8, 3}});
  for (const bool keep_directory : {false, true}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        ExtractedAiModel model,
        ExtractedAiModel::Create(
            AsSpan(compiled), test_directory.path().native(), keep_directory));
    EXPECT_EQ(std::filesystem::path(model.aimodel_path()).filename().string(),
              "main.aimodelc");
    EXPECT_EQ(ReadFile(model.aimodel_path() + "/main-h17c.mlirb"),
              kDataRegionPrefix);
    if (keep_directory && kHasKeptCache) {
      LITERT_ASSERT_OK_AND_ASSIGN(
          ExtractedAiModel reused,
          ExtractedAiModel::Create(AsSpan(compiled),
                                   test_directory.path().native(),
                                   /*keep_directory=*/true));
      EXPECT_EQ(reused.aimodel_path(), model.aimodel_path());
      EXPECT_TRUE(reused.keep_directory());
    }
  }
  LITERT_ASSERT_OK_AND_ASSIGN(
      ExtractedAiModel model,
      ExtractedAiModel::Create(AsSpan(portable),
                               test_directory.path().native()));
  EXPECT_EQ(std::filesystem::path(model.aimodel_path()).filename().string(),
            kLcaiAiModelDirectoryName);
}

TEST(ExtractedAiModelTest, RejectsMixedBundleWithoutTouchingDisk) {
  const ScopedTestDirectory test_directory;
  for (const std::vector<EntrySpec>& entries :
       std::vector<std::vector<EntrySpec>>{
           {{"main.mlirb"}, {"main-h17c.mlirb", 8, 3}},
           {{"main-h17c.mlirb"}, {"main-h18p.mlirb", 8, 3}},
       }) {
    const Expected<ExtractedAiModel> result = ExtractedAiModel::Create(
        AsSpan(BuildPayload(entries)), test_directory.path().native(),
        /*keep_directory=*/true);
    ASSERT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
    EXPECT_THAT(result.Error().Message(),
                HasSubstr("a compiled bundle holds one main-<soc>.mlirb"));
    EXPECT_TRUE(std::filesystem::is_empty(test_directory.path()));
  }
}

}  // namespace
}  // namespace litert::apple_coreai
