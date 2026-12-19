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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/vendors/nvidia/bytecode.h"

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

uint64_t RoundUpToGranule(uint64_t bytes) {
  return (bytes + kGranule - 1) / kGranule * kGranule;
}

// The launch after one of `bytes` starts this far behind it.
uint64_t RoundUpToEntry(uint64_t bytes) {
  constexpr uint64_t kAlignment = TensorRtWeightStoreBuilder::kEntryAlignment;
  return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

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

// A file of bytes that repeat nowhere but where a test repeats them, before
// the file is written and mapped.
class WeightStoreContentTest : public ::testing::Test {
 protected:
  static constexpr uint64_t kBytes = 4 << 20;
  // What a member that is not probed whole is read for its probe.
  static constexpr uint64_t kProbeBytes = 16 * 4096;

  void SetUp() override {
    bytes_.resize(kBytes);
    uint64_t state = 0;
    for (size_t i = 0; i < bytes_.size(); i += sizeof(uint64_t)) {
      state += 0x9e3779b97f4a7c15ull;
      uint64_t value = state;
      value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
      value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
      value ^= value >> 31;
      std::memcpy(bytes_.data() + i, &value, sizeof(value));
    }
  }
  void TearDown() override {
    if (mapping_ != nullptr) {
      munmap(mapping_, kBytes - kMapOffset);
    }
    if (!path_.empty()) {
      unlink(path_.c_str());
    }
  }

  // Makes the file hold at `to` what it holds at `from`.
  void Repeat(uint64_t from, uint64_t to, uint64_t size) {
    std::memcpy(bytes_.data() + to, bytes_.data() + from, size);
  }
  void Flip(uint64_t at) { bytes_[at] ^= 1; }

  // Writes the file and maps it.
  void Map() {
    path_ = ::testing::TempDir() + "/weight_store_content_test.XXXXXX";
    const int fd = mkstemp(path_.data());
    ASSERT_GE(fd, 0);
    ASSERT_EQ(write(fd, bytes_.data(), bytes_.size()),
              static_cast<ssize_t>(bytes_.size()));
    void* mapping = mmap(nullptr, kBytes - kMapOffset, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE, fd, kMapOffset);
    close(fd);
    ASSERT_NE(mapping, MAP_FAILED);
    mapping_ = static_cast<uint8_t*>(mapping);
  }

  // The bytes [offset, offset + size) of the file, through the mapping.
  absl::Span<const uint8_t> View(uint64_t offset, uint64_t size) const {
    return {mapping_ + (offset - kMapOffset), size};
  }

  // Where a launch of the one member `view` goes.
  static TensorRtWeightLocation Place(TensorRtWeightStoreBuilder& store,
                                      absl::Span<const uint8_t> view) {
    const absl::Span<const uint8_t> members[] = {view};
    auto added = store.Add(members);
    EXPECT_TRUE(added.HasValue());
    return added.HasValue() ? *added : TensorRtWeightLocation{~0u, 0};
  }

  std::vector<uint8_t> bytes_;
  std::string path_;
  uint8_t* mapping_ = nullptr;
};

// Two signatures read the same blockwise weights, and each carries a copy of
// their scales and of their zero points at a place of its own in the file.
TEST_F(WeightStoreContentTest, SharesMembersOfIdenticalContent) {
  constexpr uint64_t kWeights = 100000;
  constexpr uint64_t kWeightBytes = 600000;
  // Probed by blocks.
  constexpr uint64_t kScales[] = {1000000, 2000000, 3000000};
  constexpr uint64_t kScaleBytes = 300000;
  // Probed whole.
  constexpr uint64_t kZeroPoints[] = {1400000, 2400000, 3400000};
  constexpr uint64_t kZeroPointBytes = 5000;
  for (int copy = 1; copy < 3; ++copy) {
    Repeat(kScales[0], kScales[copy], kScaleBytes);
    Repeat(kZeroPoints[0], kZeroPoints[copy], kZeroPointBytes);
  }
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  EXPECT_TRUE(store.share_identical_content());

  const absl::Span<const uint8_t> decode[] = {
      View(kWeights, kWeightBytes), View(kScales[0], kScaleBytes),
      View(kZeroPoints[0], kZeroPointBytes)};
  auto first = store.Add(decode);
  ASSERT_TRUE(first.HasValue()) << first.Error().Message();
  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 1u);
  const TensorRtArtifactFingerprint key = store.segments()[0].key;

  // The launches of the later partitions are the first one's: no segment is
  // added, and the first one's is as it was.
  for (int copy = 1; copy < 3; ++copy) {
    const absl::Span<const uint8_t> prefill[] = {
        View(kWeights, kWeightBytes), View(kScales[copy], kScaleBytes),
        View(kZeroPoints[copy], kZeroPointBytes)};
    auto later = store.Add(prefill);
    ASSERT_TRUE(later.HasValue()) << later.Error().Message();
    EXPECT_EQ(later->segment, first->segment);
    EXPECT_EQ(later->offset, first->offset);
    store.EndPartition();
  }
  ASSERT_EQ(store.segments().size(), 1u);
  const auto& segment = store.segments()[0];
  EXPECT_TRUE(segment.key == key);
  EXPECT_EQ(segment.size,
            RoundUpToGranule(kWeightBytes + kScaleBytes + kZeroPointBytes));
  ASSERT_EQ(segment.pieces.size(), 3u);
  EXPECT_EQ(segment.pieces[0].source_offset, kWeights);
  EXPECT_EQ(segment.pieces[1].source_offset, kScales[0]);
  EXPECT_EQ(segment.pieces[1].size, kScaleBytes);
  EXPECT_EQ(segment.pieces[1].segment_offset, kWeightBytes);
  EXPECT_EQ(segment.pieces[2].source_offset, kZeroPoints[0]);
  EXPECT_EQ(segment.pieces[2].size, kZeroPointBytes);
  EXPECT_EQ(segment.pieces[2].segment_offset, kWeightBytes + kScaleBytes);

  // Every copy is read from the place of the first.
  for (int copy = 0; copy < 3; ++copy) {
    auto scales = store.SharedSourceOffset(View(kScales[copy], kScaleBytes));
    ASSERT_TRUE(scales.HasValue());
    EXPECT_EQ(*scales, kScales[0]);
    auto zero_points =
        store.SharedSourceOffset(View(kZeroPoints[copy], kZeroPointBytes));
    ASSERT_TRUE(zero_points.HasValue());
    EXPECT_EQ(*zero_points, kZeroPoints[0]);
    // SourceOffset() still tells where the bytes are.
    auto place = store.SourceOffset(View(kScales[copy], kScaleBytes));
    ASSERT_TRUE(place.HasValue());
    EXPECT_EQ(*place, kScales[copy]);
  }
  EXPECT_EQ(store.content_stats().members, 7u);
  EXPECT_EQ(store.content_stats().shared_members, 4u);
  EXPECT_EQ(store.content_stats().shared_bytes,
            2 * (kScaleBytes + kZeroPointBytes));

  // A copy alone is one launch with the first alone, in a segment of the
  // partition that asks first.
  const TensorRtWeightLocation alone =
      Place(store, View(kScales[1], kScaleBytes));
  EXPECT_EQ(alone.segment, 1u);
  const TensorRtWeightLocation again =
      Place(store, View(kScales[0], kScaleBytes));
  EXPECT_EQ(again.segment, alone.segment);
  EXPECT_EQ(again.offset, alone.offset);
  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 2u);
  ASSERT_EQ(store.segments()[1].pieces.size(), 1u);
  EXPECT_EQ(store.segments()[1].pieces[0].source_offset, kScales[0]);
}

TEST_F(WeightStoreContentTest, KeepsMembersThatDifferInOneByte) {
  constexpr uint64_t kLarge = 300000;  // probed by blocks
  constexpr uint64_t kSmall = 5000;    // probed whole
  struct Pair {
    uint64_t first;
    uint64_t second;
    uint64_t size;
    uint64_t flipped;  // the byte of the second that differs
    // Whether a probe of the members reads that byte.
    bool probed;
  };
  const Pair pairs[] = {
      {100000, 500000, kLarge, 0, true},
      {900000, 1300000, kLarge, kLarge - 1, true},
      // Between the first block of the probe and the second.
      {1700000, 2100000, kLarge, 10000, false},
      {2500000, 2600000, kSmall, 2500, true},
      // The largest member that is probed whole, and the smallest that is
      // probed by blocks.
      {2700000, 2800000, kProbeBytes, 40000, true},
      {2900000, 3000000, kProbeBytes + 1, kProbeBytes, true},
  };
  for (const Pair& pair : pairs) {
    Repeat(pair.first, pair.second, pair.size);
    Flip(pair.second + pair.flipped);
  }
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  for (const Pair& pair : pairs) {
    SCOPED_TRACE(pair.first);
    const uint64_t read_before = store.content_stats().bytes_read;
    const TensorRtWeightLocation first =
        Place(store, View(pair.first, pair.size));
    const TensorRtWeightLocation second =
        Place(store, View(pair.second, pair.size));
    EXPECT_FALSE(first.segment == second.segment &&
                 first.offset == second.offset);
    auto shared = store.SharedSourceOffset(View(pair.second, pair.size));
    ASSERT_TRUE(shared.HasValue());
    EXPECT_EQ(*shared, pair.second);
    // The probes tell the members apart where they read the byte, and the
    // digests of all their bytes where they do not.
    const uint64_t probe = std::min<uint64_t>(pair.size, kProbeBytes);
    EXPECT_EQ(store.content_stats().bytes_read - read_before,
              2 * probe + (pair.probed ? 0 : 2 * pair.size));
  }
  EXPECT_EQ(store.content_stats().members, 12u);
  EXPECT_EQ(store.content_stats().shared_members, 0u);
  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 1u);
  ASSERT_EQ(store.segments()[0].pieces.size(), 12u);
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(store.segments()[0].pieces[2 * i].source_offset, pairs[i].first);
    EXPECT_EQ(store.segments()[0].pieces[2 * i + 1].source_offset,
              pairs[i].second);
  }
}

// The same bytes are another member when more bytes follow them.
TEST_F(WeightStoreContentTest, KeepsMembersOfDifferentSizes) {
  Repeat(100000, 500000, 200000);
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  const TensorRtWeightLocation whole = Place(store, View(100000, 200000));
  const TensorRtWeightLocation start = Place(store, View(500000, 150000));
  EXPECT_NE(start.offset, whole.offset);
  EXPECT_EQ(store.content_stats().shared_members, 0u);
  const TensorRtWeightLocation copy = Place(store, View(500000, 200000));
  EXPECT_EQ(copy.offset, whole.offset);
  EXPECT_EQ(store.content_stats().shared_members, 1u);
}

// With digests that collide, of the probes and of all the bytes alike, only
// the comparison of the bytes tells members apart.
TEST_F(WeightStoreContentTest, ComparesTheBytesOfMembersWhoseDigestsCollide) {
  constexpr uint64_t kLarge = 300000;
  constexpr uint64_t kSmall = 5000;
  constexpr uint64_t kFirst = 100000;
  constexpr uint64_t kOther = 500000;    // other bytes all over
  constexpr uint64_t kCopy = 900000;     // the first's bytes
  constexpr uint64_t kNearly = 1300000;  // the first's but for one byte
  constexpr uint64_t kLast = 1700000;    // the first's but for the last byte
  constexpr uint64_t kSmallFirst = 2500000;
  constexpr uint64_t kSmallOther = 2600000;
  constexpr uint64_t kSmallCopy = 2700000;
  constexpr uint64_t kSmallNearly = 2800000;
  Repeat(kFirst, kCopy, kLarge);
  Repeat(kFirst, kNearly, kLarge);
  Flip(kNearly + 123457);
  Repeat(kFirst, kLast, kLarge);
  Flip(kLast + kLarge - 1);
  Repeat(kSmallFirst, kSmallCopy, kSmall);
  Repeat(kSmallFirst, kSmallNearly, kSmall);
  Flip(kSmallNearly + 4999);
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  int digests = 0;
  store.SetContentDigestForTesting([&digests](const void*, size_t) {
    ++digests;
    return TensorRtArtifactFingerprint{1, 2};
  });

  const TensorRtWeightLocation first = Place(store, View(kFirst, kLarge));
  const TensorRtWeightLocation other = Place(store, View(kOther, kLarge));
  const TensorRtWeightLocation nearly = Place(store, View(kNearly, kLarge));
  const TensorRtWeightLocation last = Place(store, View(kLast, kLarge));
  const TensorRtWeightLocation copy = Place(store, View(kCopy, kLarge));
  EXPECT_GT(digests, 0);
  EXPECT_EQ(first.offset, 0u);
  EXPECT_EQ(other.offset, RoundUpToEntry(kLarge));
  EXPECT_EQ(nearly.offset, 2 * RoundUpToEntry(kLarge));
  EXPECT_EQ(last.offset, 3 * RoundUpToEntry(kLarge));
  EXPECT_EQ(copy.offset, first.offset);
  EXPECT_EQ(copy.segment, first.segment);

  const TensorRtWeightLocation small_first =
      Place(store, View(kSmallFirst, kSmall));
  const TensorRtWeightLocation small_other =
      Place(store, View(kSmallOther, kSmall));
  const TensorRtWeightLocation small_nearly =
      Place(store, View(kSmallNearly, kSmall));
  const TensorRtWeightLocation small_copy =
      Place(store, View(kSmallCopy, kSmall));
  EXPECT_EQ(small_first.offset, 4 * RoundUpToEntry(kLarge));
  EXPECT_EQ(small_other.offset, small_first.offset + RoundUpToEntry(kSmall));
  EXPECT_EQ(small_nearly.offset,
            small_first.offset + 2 * RoundUpToEntry(kSmall));
  EXPECT_EQ(small_copy.offset, small_first.offset);

  EXPECT_EQ(store.content_stats().members, 9u);
  EXPECT_EQ(store.content_stats().shared_members, 2u);
  EXPECT_EQ(store.content_stats().shared_bytes, kLarge + kSmall);
  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 1u);
  // Seven members of distinct content, each read from its own place.
  const uint64_t places[] = {kFirst,      kOther,      kNearly,     kLast,
                             kSmallFirst, kSmallOther, kSmallNearly};
  ASSERT_EQ(store.segments()[0].pieces.size(), 7u);
  for (size_t i = 0; i < 7; ++i) {
    EXPECT_EQ(store.segments()[0].pieces[i].source_offset, places[i]);
  }
}

// The weights of a model do not repeat each other: telling so takes a probe
// of each, however large they are, and nothing when they are added again.
TEST_F(WeightStoreContentTest, ReadsAFewBlocksOfMembersThatDoNotRepeat) {
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  constexpr uint64_t kMemberBytes = 400000;
  constexpr uint64_t kMembers = 8;
  for (int round = 0; round < 2; ++round) {
    for (uint64_t i = 0; i < kMembers; ++i) {
      const TensorRtWeightLocation location =
          Place(store, View(100000 + i * kMemberBytes, kMemberBytes));
      EXPECT_EQ(location.segment, 0u);
      EXPECT_EQ(location.offset, i * RoundUpToEntry(kMemberBytes));
    }
    EXPECT_EQ(store.content_stats().members, kMembers);
    EXPECT_EQ(store.content_stats().shared_members, 0u);
    EXPECT_EQ(store.content_stats().bytes_read, kMembers * kProbeBytes);
  }
}

TEST_F(WeightStoreContentTest, KeepsCopiesApartWhenSharingIsOff) {
  Repeat(100000, 500000, 200000);
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  store.set_share_identical_content(false);
  const TensorRtWeightLocation first = Place(store, View(100000, 200000));
  const TensorRtWeightLocation copy = Place(store, View(500000, 200000));
  EXPECT_EQ(first.offset, 0u);
  EXPECT_EQ(copy.offset, RoundUpToEntry(200000));
  auto shared = store.SharedSourceOffset(View(500000, 200000));
  ASSERT_TRUE(shared.HasValue());
  EXPECT_EQ(*shared, 500000u);
  EXPECT_EQ(store.content_stats().members, 0u);
  EXPECT_EQ(store.content_stats().bytes_read, 0u);

  // The variable turns it off for the stores made while it is set.
  constexpr char kVariable[] =
      "LITERT_NVIDIA_TENSORRT_WEIGHT_STORE_SHARE_CONTENT";
  ASSERT_EQ(setenv(kVariable, "0", /*overwrite=*/1), 0);
  auto off = TensorRtWeightStoreBuilder::Create(path_, kGranule, kGranule);
  ASSERT_EQ(setenv(kVariable, "1", /*overwrite=*/1), 0);
  auto on = TensorRtWeightStoreBuilder::Create(path_, kGranule, kGranule);
  ASSERT_EQ(unsetenv(kVariable), 0);
  ASSERT_TRUE(off.HasValue() && on.HasValue());
  EXPECT_FALSE((*off)->share_identical_content());
  EXPECT_TRUE((*on)->share_identical_content());
}

// The store as it was laid out before members were told apart by their
// content: launches by the places of their members in the file.
class StoreByPlace {
 public:
  using Segment = TensorRtWeightStoreBuilder::Segment;

  StoreByPlace(const TensorRtWeightStoreBuilder& like, uint64_t segment_bytes)
      : like_(like), segment_bytes_(RoundUp(segment_bytes, like.granule())) {}

  TensorRtWeightLocation Add(
      const std::vector<std::pair<uint64_t, uint64_t>>& members) {
    for (const auto& [key, location] : locations_) {
      if (key == members) {
        return location;
      }
    }
    uint64_t bytes = 0;
    for (const auto& member : members) {
      bytes += member.second;
    }
    const uint64_t aligned =
        RoundUp(bytes, TensorRtWeightStoreBuilder::kEntryAlignment);
    if (open_ && fill_ + aligned > segment_bytes_) {
      Close();
    }
    if (!open_) {
      segments_.emplace_back();
      open_ = true;
      fill_ = 0;
    }
    Segment& segment = segments_.back();
    const TensorRtWeightLocation location = {
        static_cast<uint32_t>(segments_.size() - 1), fill_};
    uint64_t offset = fill_;
    for (const auto& [source_offset, size] : members) {
      if (!segment.pieces.empty() &&
          segment.pieces.back().source_offset + segment.pieces.back().size ==
              source_offset &&
          segment.pieces.back().segment_offset + segment.pieces.back().size ==
              offset) {
        segment.pieces.back().size += size;
      } else {
        segment.pieces.push_back({source_offset, size, offset});
      }
      offset += size;
    }
    fill_ += aligned;
    if (fill_ >= segment_bytes_) {
      Close();
    }
    locations_.emplace_back(members, location);
    return location;
  }

  void EndPartition() { Close(); }

  const std::vector<Segment>& segments() const { return segments_; }

 private:
  static uint64_t RoundUp(uint64_t value, uint64_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
  }

  template <typename T>
  static void Append(std::string& key, T value) {
    key.append(reinterpret_cast<const char*>(&value), sizeof(T));
  }

  void Close() {
    if (!open_) {
      return;
    }
    Segment& segment = segments_.back();
    segment.size = RoundUp(fill_, like_.granule());
    segment.closed = true;
    std::string description = like_.source_path();
    Append(description, like_.source_size());
    Append(description, like_.source_identity().device);
    Append(description, like_.source_identity().inode);
    Append(description, like_.source_identity().mtime_seconds);
    Append(description, like_.source_identity().mtime_nanoseconds);
    Append(description, like_.source_identity().ctime_seconds);
    Append(description, like_.source_identity().ctime_nanoseconds);
    Append(description, segment.size);
    for (const auto& piece : segment.pieces) {
      Append(description, piece.source_offset);
      Append(description, piece.size);
      Append(description, piece.segment_offset);
    }
    segment.key =
        FingerprintTensorRtArtifact(description.data(), description.size());
    open_ = false;
    fill_ = 0;
  }

  const TensorRtWeightStoreBuilder& like_;
  const uint64_t segment_bytes_;
  std::vector<Segment> segments_;
  bool open_ = false;
  uint64_t fill_ = 0;
  std::vector<std::pair<std::vector<std::pair<uint64_t, uint64_t>>,
                        TensorRtWeightLocation>>
      locations_;
};

// A model whose members do not repeat each other, which is every model whose
// constants are in the file once, gets the store it got: the same locations,
// the same pieces and the same segment keys, with the sharing on or off.
TEST_F(WeightStoreContentTest, LeavesAStoreWithoutRepeatedContentAsItWas) {
  ASSERT_NO_FATAL_FAILURE(Map());
  constexpr uint64_t kSegmentBytes = 6 * kGranule;
  auto shares =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, kSegmentBytes);
  auto keeps =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, kSegmentBytes);
  // Through AddAligned(), with members that need no alignment.
  auto aligns =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, kSegmentBytes);
  ASSERT_TRUE(shares.HasValue() && keeps.HasValue() && aligns.HasValue());
  (*keeps)->set_share_identical_content(false);
  StoreByPlace before(**shares, kSegmentBytes);

  uint64_t state = 12345;
  const auto random = [&state](uint64_t below) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (state >> 33) % below;
  };
  // Launches of one to three members of 64 bytes to several granules (a
  // member of fewer bytes could repeat another by chance), every fifth one
  // a launch that was added before, in partitions of about twenty launches.
  std::vector<std::vector<std::pair<uint64_t, uint64_t>>> launches;
  for (int i = 0; i < 300; ++i) {
    if (i % 5 == 4) {
      launches.push_back(launches[random(launches.size())]);
    } else {
      std::vector<std::pair<uint64_t, uint64_t>> members(1 + random(3));
      for (auto& member : members) {
        member.second = 64 + random(i % 7 == 0 ? 3 * kGranule : 40000);
        member.first = kMapOffset + random(kBytes - kMapOffset - member.second);
      }
      // Now and then a member that continues the one before it in the file.
      if (members.size() > 1 && i % 3 == 0 &&
          members[0].first + members[0].second + members[1].second <= kBytes) {
        members[1].first = members[0].first + members[0].second;
      }
      launches.push_back(std::move(members));
    }
    std::vector<absl::Span<const uint8_t>> views;
    std::vector<TensorRtWeightMember> unaligned;
    for (const auto& [offset, size] : launches.back()) {
      views.push_back(View(offset, size));
      unaligned.push_back({View(offset, size), 1});
    }
    const TensorRtWeightLocation expected = before.Add(launches.back());
    auto shared = (*shares)->Add(views);
    auto kept = (*keeps)->Add(views);
    auto aligned = (*aligns)->AddAligned(unaligned);
    ASSERT_TRUE(shared.HasValue() && kept.HasValue() && aligned.HasValue())
        << "launch " << i;
    ASSERT_EQ(shared->segment, expected.segment) << "launch " << i;
    ASSERT_EQ(shared->offset, expected.offset) << "launch " << i;
    ASSERT_EQ(kept->segment, expected.segment) << "launch " << i;
    ASSERT_EQ(kept->offset, expected.offset) << "launch " << i;
    ASSERT_EQ(aligned->segment, expected.segment) << "launch " << i;
    ASSERT_EQ(aligned->offsets.size(), views.size());
    uint64_t member_offset = expected.offset;
    for (size_t m = 0; m < views.size(); ++m) {
      ASSERT_EQ(aligned->offsets[m], member_offset) << "launch " << i;
      member_offset += views[m].size();
    }
    if (random(20) == 0) {
      before.EndPartition();
      (*shares)->EndPartition();
      (*keeps)->EndPartition();
      (*aligns)->EndPartition();
    }
  }
  before.EndPartition();
  (*shares)->EndPartition();
  (*keeps)->EndPartition();
  (*aligns)->EndPartition();
  EXPECT_EQ((*shares)->content_stats().shared_members, 0u);
  EXPECT_GT((*shares)->content_stats().members, 300u);

  ASSERT_GT(before.segments().size(), 10u);
  for (const auto* store : {shares->get(), keeps->get(), aligns->get()}) {
    ASSERT_EQ(store->segments().size(), before.segments().size());
    for (size_t s = 0; s < before.segments().size(); ++s) {
      SCOPED_TRACE(s);
      const auto& expected = before.segments()[s];
      const auto& segment = store->segments()[s];
      EXPECT_TRUE(segment.closed);
      EXPECT_EQ(segment.size, expected.size);
      EXPECT_TRUE(segment.key == expected.key);
      ASSERT_EQ(segment.pieces.size(), expected.pieces.size());
      for (size_t p = 0; p < expected.pieces.size(); ++p) {
        EXPECT_EQ(segment.pieces[p].source_offset,
                  expected.pieces[p].source_offset);
        EXPECT_EQ(segment.pieces[p].size, expected.pieces[p].size);
        EXPECT_EQ(segment.pieces[p].segment_offset,
                  expected.pieces[p].segment_offset);
      }
    }
  }
}

// Blockwise weights with zero points: packed weights that are read as bytes,
// and an FP16 scale and an FP32 zero point for each block of each row. Five
// rows of one block have an odd count of scales, behind which the zero points
// would not start at a multiple of four bytes.
TEST_F(WeightStoreContentTest, PlacesMembersAtMultiplesOfTheirAlignment) {
  constexpr uint64_t kWeights = 100000;
  constexpr uint64_t kWeightBytes = 640;
  // Each signature's copy, at odd places in the file: the alignment is of
  // the place in the segment.
  constexpr uint64_t kScales[] = {200001, 300003};
  constexpr uint64_t kScaleBytes = 10;
  constexpr uint64_t kZeroPoints[] = {400003, 500001};
  constexpr uint64_t kZeroPointBytes = 20;
  Repeat(kScales[0], kScales[1], kScaleBytes);
  Repeat(kZeroPoints[0], kZeroPoints[1], kZeroPointBytes);
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;

  const TensorRtWeightMember decode[] = {
      {View(kWeights, kWeightBytes), 1},
      {View(kScales[0], kScaleBytes), 2},
      {View(kZeroPoints[0], kZeroPointBytes), 4}};
  auto first = store.AddAligned(decode);
  ASSERT_TRUE(first.HasValue()) << first.Error().Message();
  EXPECT_EQ(first->segment, 0u);
  ASSERT_EQ(first->offsets.size(), 3u);
  EXPECT_EQ(first->offsets[0], 0u);
  EXPECT_EQ(first->offsets[1], 640u);
  EXPECT_EQ(first->offsets[2], 652u);  // two bytes behind the scales' end

  // Weights of an odd count of bytes: the scales start a byte behind them.
  const TensorRtWeightMember odd[] = {
      {View(600000, 3), 1},
      {View(kScales[0], kScaleBytes), 2},
      {View(kZeroPoints[0], kZeroPointBytes), 4}};
  auto second = store.AddAligned(odd);
  ASSERT_TRUE(second.HasValue()) << second.Error().Message();
  ASSERT_EQ(second->offsets.size(), 3u);
  EXPECT_EQ(second->offsets[0], 768u);  // the launch behind 672 bytes
  EXPECT_EQ(second->offsets[1], 772u);
  EXPECT_EQ(second->offsets[2], 784u);

  // The other signature's copies are the same launch.
  const TensorRtWeightMember prefill[] = {
      {View(kWeights, kWeightBytes), 1},
      {View(kScales[1], kScaleBytes), 2},
      {View(kZeroPoints[1], kZeroPointBytes), 4}};
  auto copy = store.AddAligned(prefill);
  ASSERT_TRUE(copy.HasValue()) << copy.Error().Message();
  EXPECT_EQ(copy->segment, first->segment);
  EXPECT_EQ(copy->offsets, first->offsets);

  // The same members without their alignment follow each other, which is
  // another launch.
  const absl::Span<const uint8_t> packed[] = {
      View(kWeights, kWeightBytes), View(kScales[0], kScaleBytes),
      View(kZeroPoints[0], kZeroPointBytes)};
  auto third = store.Add(packed);
  ASSERT_TRUE(third.HasValue()) << third.Error().Message();
  EXPECT_EQ(third->offset, 896u);

  store.EndPartition();
  ASSERT_EQ(store.segments().size(), 1u);
  const auto& pieces = store.segments()[0].pieces;
  const TensorRtWeightPiece expected[] = {
      {kWeights, kWeightBytes, 0},
      {kScales[0], kScaleBytes, 640},
      {kZeroPoints[0], kZeroPointBytes, 652},
      {600000, 3, 768},
      {kScales[0], kScaleBytes, 772},
      {kZeroPoints[0], kZeroPointBytes, 784},
      {kWeights, kWeightBytes, 896},
      {kScales[0], kScaleBytes, 1536},
      {kZeroPoints[0], kZeroPointBytes, 1546}};
  ASSERT_EQ(pieces.size(), 9u);
  for (size_t i = 0; i < 9; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(pieces[i].source_offset, expected[i].source_offset);
    EXPECT_EQ(pieces[i].size, expected[i].size);
    EXPECT_EQ(pieces[i].segment_offset, expected[i].segment_offset);
  }
}

// Members that need no padding are the launch that Add() makes of them, and
// the members of a group of projections follow each other kind by kind.
TEST_F(WeightStoreContentTest, AlignedMembersWithoutPaddingAreAsAdded) {
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  // Six rows: twelve bytes of scales, behind which the zero points start at
  // a multiple of four.
  const TensorRtWeightMember aligned[] = {
      {View(100000, 768), 1}, {View(200000, 12), 2}, {View(300000, 24), 4}};
  auto first = store.AddAligned(aligned);
  ASSERT_TRUE(first.HasValue()) << first.Error().Message();
  ASSERT_EQ(first->offsets.size(), 3u);
  EXPECT_EQ(first->offsets[1], first->offsets[0] + 768);
  EXPECT_EQ(first->offsets[2], first->offsets[1] + 12);
  const absl::Span<const uint8_t> packed[] = {
      View(100000, 768), View(200000, 12), View(300000, 24)};
  auto same = store.Add(packed);
  ASSERT_TRUE(same.HasValue()) << same.Error().Message();
  EXPECT_EQ(same->segment, first->segment);
  EXPECT_EQ(same->offset, first->offsets[0]);

  // Two projections of five and ten rows that one launch computes: their
  // weights, then their scales, then their zero points, each kind as one
  // array.
  const TensorRtWeightMember group[] = {
      {View(400000, 640), 1}, {View(500000, 1280), 1}, {View(600000, 10), 2},
      {View(700000, 20), 2},  {View(800000, 20), 4},   {View(900000, 40), 4}};
  auto grouped = store.AddAligned(group);
  ASSERT_TRUE(grouped.HasValue()) << grouped.Error().Message();
  ASSERT_EQ(grouped->offsets.size(), 6u);
  const uint64_t start = grouped->offsets[0];
  EXPECT_EQ(start, 896u);
  EXPECT_EQ(grouped->offsets[1], start + 640);
  EXPECT_EQ(grouped->offsets[2], start + 1920);
  EXPECT_EQ(grouped->offsets[3], start + 1930);
  EXPECT_EQ(grouped->offsets[4], start + 1952);  // behind 30 bytes of scales
  EXPECT_EQ(grouped->offsets[5], start + 1972);
}

TEST_F(WeightStoreContentTest, RejectsAlignmentsThatAreNotPowersOfTwo) {
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, kGranule, 64 * kGranule);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  for (const uint32_t alignment : {0u, 3u, 6u, 256u}) {
    const TensorRtWeightMember members[] = {{View(100000, 640), 1},
                                            {View(200000, 16), alignment}};
    auto added = store.AddAligned(members);
    ASSERT_FALSE(added.HasValue()) << alignment;
    EXPECT_EQ(added.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  }
  // A member that is not the file's is told as by Add(), whatever the
  // alignment of the others.
  const std::vector<uint8_t> heap(16, 1);
  const TensorRtWeightMember not_mapped[] = {{View(100000, 640), 1}, {heap, 4}};
  auto added = store.AddAligned(not_mapped);
  ASSERT_FALSE(added.HasValue());
  EXPECT_EQ(added.Error().Status(), kLiteRtStatusErrorNotFound);
  EXPECT_FALSE(store.AddAligned({}).HasValue());
  EXPECT_TRUE(store.segments().empty());
  // The largest alignment is that of a launch.
  const TensorRtWeightMember widest[] = {
      {View(100000, 640), 1},
      {View(200000, 16),
       static_cast<uint32_t>(TensorRtWeightStoreBuilder::kEntryAlignment)}};
  auto placed = store.AddAligned(widest);
  ASSERT_TRUE(placed.HasValue()) << placed.Error().Message();
  EXPECT_EQ(placed->offsets[1], 640u);
}

}  // namespace
}  // namespace litert::nvidia
