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
#ifdef _WIN32
#include <io.h>
#include <windows.h>
// psapi.h needs the declarations of windows.h.
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

#include "litert/vendors/nvidia/windows_compat.h"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "litert/c/litert_common.h"

namespace litert::nvidia {
namespace {

constexpr uint64_t kGranule = 1 << 16;
constexpr uint64_t kFileBytes = 1 << 20;
#ifdef _WIN32
// The builder takes the views LiteRT makes there, of whole files (a view
// starts at a multiple of the 64 KiB allocation granularity in any case).
constexpr uint64_t kMapOffset = 0;
#else
// The file is mapped from this offset, as a model inside a container is.
constexpr uint64_t kMapOffset = 1 << 14;
#endif

// A file of known bytes with a private writable mapping of part of it.
class WeightStoreBuilderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    path_ = ::testing::TempDir() + "/weight_store_builder_test.XXXXXX";
    const int fd = mkstemp(path_.data());
    ASSERT_GE(fd, 0);
    std::vector<uint8_t> bytes(kFileBytes);
    for (size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<uint8_t>(i * 7 + (i >> 9));
    }
    ASSERT_EQ(write(fd, bytes.data(), bytes.size()),
              static_cast<ssize_t>(bytes.size()));
    mapping_ = static_cast<uint8_t*>(mmap(nullptr, kFileBytes - kMapOffset,
                                          PROT_READ | PROT_WRITE, MAP_PRIVATE,
                                          fd, kMapOffset));
    close(fd);
    ASSERT_NE(mapping_, MAP_FAILED);
  }
  void TearDown() override {
    munmap(mapping_, kFileBytes - kMapOffset);
    unlink(path_.c_str());
    if (!second_path_.empty()) {
      EXPECT_EQ(unlink(second_path_.c_str()), 0);
    }
  }

  // The bytes [offset, offset + size) of the file, through the mapping.
  absl::Span<const uint8_t> View(uint64_t offset, uint64_t size) const {
    return {mapping_ + (offset - kMapOffset), size};
  }

  std::string path_;
  // A second name of the file that a test made. It is removed after the
  // mapping: Windows may refuse to remove a name of a file that has a view.
  std::string second_path_;
  uint8_t* mapping_ = nullptr;
};

TEST_F(WeightStoreBuilderTest, PlacesLaunchesAndSharesEqualOnes) {
  auto builder = TensorRtWeightStoreBuilder::Create(path_, kGranule, kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  EXPECT_EQ(store.granule(), kGranule);
  EXPECT_EQ(store.source_size(), kFileBytes);

  // A launch of two buffers that are apart in the file, then one buffer.
  const absl::Span<const uint8_t> first[] = {View(100000, 1000),
                                             View(200000, 3000)};
  auto a = store.Add(first);
  ASSERT_TRUE(a.HasValue()) << a.Error().Message();
  EXPECT_EQ(a->segment, 0u);
  EXPECT_EQ(a->offset, 0u);
  const absl::Span<const uint8_t> second[] = {View(300000, 500)};
  auto b = store.Add(second);
  ASSERT_TRUE(b.HasValue()) << b.Error().Message();
  EXPECT_EQ(b->segment, 0u);
  // The next multiple of the entry alignment after 4000 bytes.
  EXPECT_EQ(b->offset, 4096u);
  // The same members again, in this or a later partition: the same place.
  auto again = store.Add(first);
  ASSERT_TRUE(again.HasValue());
  EXPECT_EQ(again->segment, a->segment);
  EXPECT_EQ(again->offset, a->offset);
  // The same bytes in another grouping are another launch.
  const absl::Span<const uint8_t> regrouped[] = {View(100000, 1000)};
  auto c = store.Add(regrouped);
  ASSERT_TRUE(c.HasValue());
  EXPECT_EQ(c->offset, 4096u + 512u);

  EXPECT_FALSE(store.segments()[0].closed);
  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 1u);
  const auto& segment = store.segments()[0];
  EXPECT_TRUE(segment.closed);
  EXPECT_EQ(segment.size, kGranule);
  ASSERT_EQ(segment.pieces.size(), 4u);
  EXPECT_EQ(segment.pieces[0].source_offset, 100000u);
  EXPECT_EQ(segment.pieces[0].size, 1000u);
  EXPECT_EQ(segment.pieces[0].segment_offset, 0u);
  EXPECT_EQ(segment.pieces[1].source_offset, 200000u);
  EXPECT_EQ(segment.pieces[1].segment_offset, 1000u);
  EXPECT_EQ(segment.pieces[2].source_offset, 300000u);
  EXPECT_EQ(segment.pieces[2].segment_offset, 4096u);
  EXPECT_EQ(segment.pieces[3].segment_offset, 4096u + 512u);

  // A later partition finds the launch where the first one put it, and its
  // own launches start a new segment.
  auto later = store.Add(second);
  ASSERT_TRUE(later.HasValue());
  EXPECT_EQ(later->segment, 0u);
  EXPECT_EQ(later->offset, 4096u);
  const absl::Span<const uint8_t> fresh[] = {View(400000, 128)};
  auto d = store.Add(fresh);
  ASSERT_TRUE(d.HasValue());
  EXPECT_EQ(d->segment, 1u);
  EXPECT_EQ(d->offset, 0u);
}

TEST_F(WeightStoreBuilderTest,
       ClosesFullSegmentsAndGivesLargeLaunchesTheirOwn) {
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 2 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  // 1.5 granules, then one granule does not fit any more.
  const absl::Span<const uint8_t> first[] = {
      View(kMapOffset, 3 * kGranule / 2)};
  const absl::Span<const uint8_t> second[] = {View(200000, kGranule)};
  // Larger than a segment.
  const absl::Span<const uint8_t> large[] = {View(300000, 5 * kGranule / 2)};
  const absl::Span<const uint8_t> small[] = {View(600000, 256)};
  auto a = store.Add(first);
  auto b = store.Add(second);
  auto c = store.Add(large);
  auto d = store.Add(small);
  ASSERT_TRUE(a.HasValue() && b.HasValue() && c.HasValue() && d.HasValue());
  EXPECT_EQ(a->segment, 0u);
  EXPECT_EQ(b->segment, 1u);
  EXPECT_EQ(b->offset, 0u);
  EXPECT_EQ(c->segment, 2u);
  EXPECT_EQ(c->offset, 0u);
  EXPECT_EQ(d->segment, 3u);
  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 4u);
  EXPECT_EQ(store.segments()[0].size, 2 * kGranule);
  EXPECT_EQ(store.segments()[1].size, kGranule);
  EXPECT_EQ(store.segments()[2].size, 3 * kGranule);
  EXPECT_EQ(store.segments()[3].size, kGranule);
  // Segments of different pieces have different keys.
  EXPECT_FALSE(store.segments()[0].key == store.segments()[1].key);
}

TEST_F(WeightStoreBuilderTest, MergesPiecesThatContinueEachOther) {
  auto builder = TensorRtWeightStoreBuilder::Create(path_, kGranule, kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  const absl::Span<const uint8_t> members[] = {View(100000, 1024),
                                               View(101024, 1024)};
  ASSERT_TRUE(store.Add(members).HasValue());
  store.EndPartition();
  ASSERT_EQ(store.segments()[0].pieces.size(), 1u);
  EXPECT_EQ(store.segments()[0].pieces[0].source_offset, 100000u);
  EXPECT_EQ(store.segments()[0].pieces[0].size, 2048u);
}

TEST_F(WeightStoreBuilderTest, RejectsBuffersThatAreNotTheFile) {
  auto builder = TensorRtWeightStoreBuilder::Create(path_, kGranule, kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  // Heap memory.
  const std::vector<uint8_t> copy(4096, 1);
  const absl::Span<const uint8_t> heap[] = {copy};
  auto not_mapped = store.Add(heap);
  ASSERT_FALSE(not_mapped.HasValue());
  EXPECT_EQ(not_mapped.Error().Status(), kLiteRtStatusErrorNotFound);
  // Weights that were written to no longer are the file's.
  mapping_[200000 - kMapOffset] ^= 1;
  const absl::Span<const uint8_t> modified[] = {View(199000, 2000)};
  auto changed = store.Add(modified);
  ASSERT_FALSE(changed.HasValue());
  EXPECT_EQ(changed.Error().Status(), kLiteRtStatusErrorNotFound);
  // Other pages still are, read or not.
  const absl::Span<const uint8_t> untouched[] = {View(400000, 2000)};
  EXPECT_TRUE(store.Add(untouched).HasValue());
  volatile uint8_t read = mapping_[500000 - kMapOffset];
  static_cast<void>(read);
  const absl::Span<const uint8_t> read_before[] = {View(499000, 2000)};
  EXPECT_TRUE(store.Add(read_before).HasValue());
  EXPECT_FALSE(store.Add({}).HasValue());
}

TEST_F(WeightStoreBuilderTest, TakesWeightsOnWrittenPagesThatMatchTheFile) {
  auto builder = TensorRtWeightStoreBuilder::Create(path_, kGranule, kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  // Another byte of the first page of the weights is written: the page
  // becomes a private copy, and the weights on it still are the file's.
  mapping_[299500 - kMapOffset] ^= 1;
  const absl::Span<const uint8_t> beside[] = {View(300000, 20000)};
  auto kept = store.Add(beside);
  ASSERT_TRUE(kept.HasValue()) << kept.Error().Message();
  // A byte of the weights is written back as it was.
  volatile uint8_t* byte = mapping_ + (600000 - kMapOffset);
  *byte = *byte;
  const absl::Span<const uint8_t> rewritten[] = {View(599000, 2000)};
  auto same = store.Add(rewritten);
  ASSERT_TRUE(same.HasValue()) << same.Error().Message();
  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 1u);
  ASSERT_EQ(store.segments()[0].pieces.size(), 2u);
  EXPECT_EQ(store.segments()[0].pieces[0].source_offset, 300000u);
  EXPECT_EQ(store.segments()[0].pieces[1].source_offset, 599000u);
}

TEST_F(WeightStoreBuilderTest, NeedsAMappedFileAndAValidGranule) {
  EXPECT_FALSE(
      TensorRtWeightStoreBuilder::Create(path_, 3 << 16, kGranule).HasValue());
  EXPECT_FALSE(
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 0).HasValue());
  EXPECT_FALSE(
      TensorRtWeightStoreBuilder::Create(path_ + ".missing", kGranule, kGranule)
          .HasValue());
  // A file that exists but is not mapped.
  std::string other = ::testing::TempDir() + "/weight_store_other.XXXXXX";
  const int fd = mkstemp(other.data());
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "weights", 7), 7);
  close(fd);
  auto unmapped = TensorRtWeightStoreBuilder::Create(other, kGranule, kGranule);
  ASSERT_FALSE(unmapped.HasValue());
  EXPECT_EQ(unmapped.Error().Status(), kLiteRtStatusErrorNotFound);
  unlink(other.c_str());
}

// A model file can have a second name (a hard link): `litert-lm import` gives
// the file of its download cache one in its model folder, and the model then
// loads through that one. The file here was written and first mapped through
// its first name, which is the name Windows gives every view of it.
TEST_F(WeightStoreBuilderTest, FindsTheMappingOfAFileGivenByItsSecondName) {
  const std::string second = path_ + ".second";
  ASSERT_EQ(link(path_.c_str(), second.c_str()), 0);
  second_path_ = second;
  const int fd = open(second.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  auto* view = static_cast<uint8_t*>(mmap(nullptr, kFileBytes - kMapOffset,
                                          PROT_READ | PROT_WRITE, MAP_PRIVATE,
                                          fd, kMapOffset));
  close(fd);
  ASSERT_NE(view, MAP_FAILED);
  {
    auto builder =
        TensorRtWeightStoreBuilder::Create(second, kGranule, kGranule);
    ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
    auto offset =
        (*builder)->SourceOffset({view + (100000 - kMapOffset), 1000});
    ASSERT_TRUE(offset.HasValue()) << offset.Error().Message();
    EXPECT_EQ(*offset, 100000u);
  }
  ASSERT_EQ(munmap(view, kFileBytes - kMapOffset), 0);
}

#ifdef _WIN32
// Most pages of a large view that nothing touched are under page tables that
// were never made, and come without working set information: they are taken
// without being read, and a written page among them is still found.
TEST(WeightStoreWindowsTest, TakesPagesThatHaveNoPageTableWithoutReadingThem) {
  constexpr uint64_t kBytes = 16 << 20;
  // What one page table maps, on x64 and ARM64 alike.
  constexpr uintptr_t kTableSpan = 2 << 20;
  std::string path = ::testing::TempDir() + "/weight_store_untouched.XXXXXX";
  const int fd = mkstemp(path.data());
  ASSERT_GE(fd, 0);
  std::vector<uint8_t> bytes(kBytes);
  for (size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<uint8_t>(i * 13 + (i >> 12));
  }
  ASSERT_EQ(_write(fd, bytes.data(), static_cast<unsigned>(bytes.size())),
            static_cast<int>(bytes.size()));
  auto* view = static_cast<uint8_t*>(
      mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0));
  _close(fd);
  ASSERT_NE(view, MAP_FAILED);
  auto builder = TensorRtWeightStoreBuilder::Create(path, kGranule, kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  const auto flags = [](const uint8_t* address) {
    PSAPI_WORKING_SET_EX_INFORMATION page{};
    page.VirtualAddress = const_cast<uint8_t*>(address);
    EXPECT_TRUE(QueryWorkingSetEx(GetCurrentProcess(), &page, sizeof(page)));
    return static_cast<uint64_t>(page.VirtualAttributes.Flags);
  };
  // The middle of the second page table span that lies wholly in the view.
  const uintptr_t span =
      (reinterpret_cast<uintptr_t>(view) + 2 * kTableSpan - 1) / kTableSpan *
      kTableSpan;
  const auto* untouched =
      reinterpret_cast<const uint8_t*>(span + kTableSpan / 2);
  // Such a page comes without any information, or (Windows 11 24H2) as a page
  // of the file that is not in the working set: not resident (bit 0) either
  // way, and it must stay so.
  ASSERT_EQ(flags(untouched) & 1, 0u) << "the page is resident already";
  auto offset = (*builder)->SourceOffset({untouched, 64 << 10});
  ASSERT_TRUE(offset.HasValue()) << offset.Error().Message();
  EXPECT_EQ(*offset, static_cast<uint64_t>(untouched - view));
  for (uint64_t at = 0; at < (64 << 10); at += 4096) {
    EXPECT_EQ(flags(untouched + at) & 1, 0u) << "read at " << at;
  }
  // A page written in another span, then moved out of the working set.
  volatile uint8_t* written =
      reinterpret_cast<uint8_t*>(span + 2 * kTableSpan + 12345);
  *written ^= 1;
  ASSERT_TRUE(EmptyWorkingSet(GetCurrentProcess()));
  EXPECT_FALSE((*builder)
                   ->SourceOffset({const_cast<uint8_t*>(written) - 100, 200})
                   .HasValue());
  EXPECT_TRUE((*builder)->SourceOffset({untouched, 64 << 10}).HasValue());
  // The unwritten pages made read-only, as LiteRT does to a model view before
  // it writes to one: still taken without being read, and the written page
  // still found.
  DWORD previous;
  ASSERT_TRUE(VirtualProtect(reinterpret_cast<void*>(span), kTableSpan,
                             PAGE_READONLY, &previous));
  auto lowered = (*builder)->SourceOffset({untouched, 64 << 10});
  ASSERT_TRUE(lowered.HasValue()) << lowered.Error().Message();
  EXPECT_EQ(*lowered, static_cast<uint64_t>(untouched - view));
  for (uint64_t at = 0; at < (64 << 10); at += 4096) {
    EXPECT_EQ(flags(untouched + at) & 1, 0u) << "read at " << at;
  }
  EXPECT_FALSE((*builder)
                   ->SourceOffset({const_cast<uint8_t*>(written) - 100, 200})
                   .HasValue());
  ASSERT_EQ(munmap(view, kBytes), 0);
  builder = Unexpected(kLiteRtStatusErrorNotFound);
  NvidiaUnlink(path.c_str());
}
#endif  // _WIN32

}  // namespace
}  // namespace litert::nvidia
