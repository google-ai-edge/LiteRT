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

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAreArray;

std::string WriteTempFile(absl::string_view name, absl::string_view contents) {
  const std::string path = absl::StrCat(testing::TempDir(), "/", name);
  std::ofstream out(path, std::ios::binary);
  out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  return path;
}

TEST(MappedFileTest, MapsWholeFile) {
  const std::string contents = "GGUF mapped bytes";
  const std::string path = WriteTempFile("mapped.bin", contents);

  absl::StatusOr<MappedFile> mapped = MappedFile::OpenReadOnly(path);
  ASSERT_THAT(mapped, IsOk());
  EXPECT_TRUE(mapped->is_mapped());
  ASSERT_EQ(mapped->size(), contents.size());
  EXPECT_THAT(mapped->span(), ElementsAreArray(contents));
}

TEST(MappedFileTest, MoveTransfersOwnershipAndResetUnmaps) {
  const std::string path = WriteTempFile("moved.bin", "abc");
  absl::StatusOr<MappedFile> mapped = MappedFile::OpenReadOnly(path);
  ASSERT_THAT(mapped, IsOk());
  const uint8_t* data = mapped->data();

  MappedFile moved = *std::move(mapped);
  EXPECT_EQ(moved.data(), data);
  EXPECT_EQ(moved.size(), 3);

  moved.Reset();
  EXPECT_FALSE(moved.is_mapped());
  EXPECT_EQ(moved.size(), 0);
}

TEST(MappedFileTest, AdviseDontNeedKeepsMappingReadable) {
  const std::string contents(1 << 16, 'x');
  const std::string path = WriteTempFile("advise.bin", contents);
  absl::StatusOr<MappedFile> mapped = MappedFile::OpenReadOnly(path);
  ASSERT_THAT(mapped, IsOk());

  mapped->AdviseDontNeed(/*offset=*/1, /*length=*/contents.size());
  mapped->AdviseDontNeed(/*offset=*/contents.size() + 1, /*length=*/1);
  size_t count = 0;
  for (uint8_t byte : mapped->span()) count += byte == 'x';
  EXPECT_EQ(count, contents.size());
}

TEST(MappedFileTest, AdviseRandomKeepsMappingReadable) {
  const std::string contents(128 * 1024, 'r');
  const std::string path = WriteTempFile("advise_random.bin", contents);
  absl::StatusOr<MappedFile> mapped = MappedFile::OpenReadOnly(path);
  ASSERT_THAT(mapped, IsOk());

  mapped->AdviseRandom(/*offset=*/0, /*length=*/contents.size());
  mapped->AdviseRandom(/*offset=*/4096, /*length=*/16384);
  mapped->AdviseRandom(/*offset=*/0, /*length=*/0);
  mapped->AdviseRandom(/*offset=*/contents.size(), /*length=*/16);
  mapped->AdviseRandom(/*offset=*/contents.size() + 1, /*length=*/1);
  size_t count = 0;
  for (uint8_t byte : mapped->span()) count += byte == 'r';
  EXPECT_EQ(count, contents.size());
}

TEST(MappedFileTest, OpenReadOnlyWithOptionsMapsAndStaysReadable) {
  const std::string contents(128 * 1024, 'o');
  const std::string path = WriteTempFile("options.bin", contents);

  absl::StatusOr<MappedFile> mapped = MappedFile::OpenReadOnly(
      path, MappedFileOptions{.random_access = true,
                              .bypass_os_cache = true,
                              .min_bytes_for_cache_bypass = 1024});
  ASSERT_THAT(mapped, IsOk());
  EXPECT_TRUE(mapped->is_mapped());
  ASSERT_EQ(mapped->size(), contents.size());
  size_t count = 0;
  for (uint8_t byte : mapped->span()) count += byte == 'o';
  EXPECT_EQ(count, contents.size());
}

TEST(MappedFileTest, AdviseWillNeedKeepsMappingReadable) {
  const std::string contents(128 * 1024, 'w');
  const std::string path = WriteTempFile("advise_willneed.bin", contents);
  absl::StatusOr<MappedFile> mapped = MappedFile::OpenReadOnly(path);
  ASSERT_THAT(mapped, IsOk());

  mapped->AdviseWillNeed(/*offset=*/0, /*length=*/contents.size());
  mapped->AdviseWillNeed(/*offset=*/4096, /*length=*/16384);
  mapped->AdviseWillNeed(/*offset=*/0, /*length=*/0);
  mapped->AdviseWillNeed(/*offset=*/contents.size(), /*length=*/16);
  mapped->AdviseWillNeed(/*offset=*/contents.size() + 1, /*length=*/1);
  size_t count = 0;
  for (uint8_t byte : mapped->span()) count += byte == 'w';
  EXPECT_EQ(count, contents.size());
}

TEST(MappedFileTest, PrefetchMappedRangeKeepsMappingReadable) {
  const std::string contents(128 * 1024, 'p');
  const std::string path = WriteTempFile("prefetch_range.bin", contents);
  absl::StatusOr<MappedFile> mapped = MappedFile::OpenReadOnly(path);
  ASSERT_THAT(mapped, IsOk());

  // Unaligned and empty ranges are accepted.
  PrefetchMappedRange(mapped->data(), contents.size());
  PrefetchMappedRange(mapped->data() + 1000, 5000);
  PrefetchMappedRange(mapped->data(), 0);
  PrefetchMappedRange(nullptr, 16);
  size_t count = 0;
  for (uint8_t byte : mapped->span()) count += byte == 'p';
  EXPECT_EQ(count, contents.size());
}

TEST(MappedFileTest, MissingFileIsNotFound) {
  EXPECT_THAT(MappedFile::OpenReadOnly(
                  absl::StrCat(testing::TempDir(), "/missing.bin")),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(MappedFileTest, EmptyFileIsInvalidArgument) {
  const std::string path = WriteTempFile("empty.bin", "");
  EXPECT_THAT(MappedFile::OpenReadOnly(path),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MappedFileTest, DirectoryIsInvalidArgument) {
  EXPECT_THAT(MappedFile::OpenReadOnly(testing::TempDir()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::tensor
