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

// The segments that the weight store builder lays out, filled on the device
// by the dispatch library's weight memory, without an engine.

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>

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
#include <vector>

#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/cuda_vmm.h"
#include "litert/vendors/nvidia/dispatch/weight_store.h"

namespace litert::nvidia {
namespace {

// A file of bytes that repeat nowhere but where a test repeats them, mapped
// whole, and the stores of engines that hold segments of a builder for it.
class WeightStoreBuilderGpuTest : public ::testing::Test {
 protected:
  static constexpr uint64_t kBytes = 8 << 20;

  void SetUp() override {
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
    auto granule = CudaVmmGranule();
    ASSERT_TRUE(granule.HasValue()) << granule.Error().Message();
    granule_ = *granule;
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
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
    if (mapping_ != nullptr) {
      munmap(mapping_, kBytes);
    }
    if (!path_.empty()) {
      unlink(path_.c_str());
    }
  }

  // Makes the file hold at `to` what it holds at `from`.
  void Repeat(uint64_t from, uint64_t to, uint64_t size) {
    std::memcpy(bytes_.data() + to, bytes_.data() + from, size);
  }

  // Writes the file and maps it.
  void Map() {
    path_ = ::testing::TempDir() + "/weight_store_builder_gpu_test.XXXXXX";
    const int fd = mkstemp(path_.data());
    ASSERT_GE(fd, 0);
    ASSERT_EQ(write(fd, bytes_.data(), bytes_.size()),
              static_cast<ssize_t>(bytes_.size()));
    void* mapping =
        mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    ASSERT_NE(mapping, MAP_FAILED);
    mapping_ = static_cast<uint8_t*>(mapping);
  }

  // The bytes [offset, offset + size) of the file, through the mapping.
  absl::Span<const uint8_t> View(uint64_t offset, uint64_t size) const {
    return {mapping_ + offset, size};
  }

  // The store of an engine that holds `segments` of the builder, as the
  // compiler plugin describes it, with a granule of the engine's own weight
  // data before each segment and behind the last.
  TensorRtWeightStore Describe(const TensorRtWeightStoreBuilder& builder,
                               const std::vector<uint32_t>& segments) const {
    TensorRtWeightStore store;
    store.source_path = builder.source_path();
    store.source_size = builder.source_size();
    store.source_identity = builder.source_identity();
    store.granule = builder.granule();
    uint64_t offset = 0;
    for (const uint32_t index : segments) {
      const auto& built = builder.segments()[index];
      TensorRtWeightSegment segment;
      segment.holder_name = "litert_weight_holder_" + std::to_string(index);
      segment.size = built.size;
      offset += granule_;
      segment.payload_offset = offset;
      segment.key = built.key;
      segment.pieces = built.pieces;
      offset += built.size;
      store.segments.push_back(std::move(segment));
    }
    store.weight_data_size = offset + granule_;
    return store;
  }

  // The range of `memory` that holds the segment at `payload_offset`.
  static const EngineWeightMemory::Range* SegmentRange(
      const EngineWeightMemory& memory, uint64_t payload_offset) {
    for (const auto& range : memory.ranges()) {
      if (range.offset == payload_offset) {
        return &range;
      }
    }
    return nullptr;
  }

  std::vector<uint8_t> Read(const EngineWeightMemory::Range& range) {
    std::vector<uint8_t> bytes(range.size);
    EXPECT_EQ(cudaMemcpyAsync(bytes.data(), range.block->address(), range.size,
                              cudaMemcpyDeviceToHost, stream_),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
    return bytes;
  }

  // Whether the device holds at `segment_offset` of `segment` the `size`
  // bytes the file holds at `file_offset`.
  bool Holds(const std::vector<uint8_t>& segment, uint64_t segment_offset,
             uint64_t file_offset, uint64_t size) const {
    return segment_offset + size <= segment.size() &&
           std::equal(segment.begin() + segment_offset,
                      segment.begin() + segment_offset + size,
                      bytes_.begin() + file_offset);
  }

  cudaStream_t stream_ = nullptr;
  uint64_t granule_ = 0;
  std::vector<uint8_t> bytes_;
  std::string path_;
  uint8_t* mapping_ = nullptr;
};

// The decode and the prefill partition of a model read the same blockwise
// weights, and each carries a copy of their FP16 scales and FP32 zero points
// (an odd count of them) and of a table. The launches of the second partition
// are the first one's: one segment, uploaded once and held by both engines,
// with every member at its offset.
TEST_F(WeightStoreBuilderGpuTest, EnginesHoldOneCopyOfMembersOfTheSameContent) {
  constexpr uint64_t kWeights = 100000;
  constexpr uint64_t kWeightBytes = 3000000;
  constexpr uint64_t kScales[] = {3200001, 4200001};
  constexpr uint64_t kScaleBytes = 2 * 4687;  // an odd count
  constexpr uint64_t kZeroPoints[] = {3300003, 4300003};
  constexpr uint64_t kZeroPointBytes = 4 * 4687;
  constexpr uint64_t kTable[] = {5100000, 5400000};
  constexpr uint64_t kTableBytes = 200000;
  constexpr uint64_t kOwn = 6000000;
  constexpr uint64_t kOwnBytes = 1000;
  Repeat(kScales[0], kScales[1], kScaleBytes);
  Repeat(kZeroPoints[0], kZeroPoints[1], kZeroPointBytes);
  Repeat(kTable[0], kTable[1], kTableBytes);
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, granule_, 64 * granule_);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;

  TensorRtWeightPlacement placed[2];
  TensorRtWeightLocation table[2];
  for (int partition = 0; partition < 2; ++partition) {
    const TensorRtWeightMember members[] = {
        {View(kWeights, kWeightBytes), 1},
        {View(kScales[partition], kScaleBytes), 2},
        {View(kZeroPoints[partition], kZeroPointBytes), 4}};
    auto added = store.AddAligned(members);
    ASSERT_TRUE(added.HasValue()) << added.Error().Message();
    placed[partition] = *added;
    const absl::Span<const uint8_t> alone[] = {
        View(kTable[partition], kTableBytes)};
    auto added_table = store.Add(alone);
    ASSERT_TRUE(added_table.HasValue()) << added_table.Error().Message();
    table[partition] = *added_table;
    if (partition == 0) {
      store.EndPartition();
    }
  }
  // A launch of the second partition alone.
  const absl::Span<const uint8_t> own_members[] = {View(kOwn, kOwnBytes)};
  auto own = store.Add(own_members);
  ASSERT_TRUE(own.HasValue()) << own.Error().Message();
  store.EndPartition();

  ASSERT_EQ(store.segments().size(), 2u);
  EXPECT_EQ(placed[1].segment, 0u);
  EXPECT_EQ(placed[1].offsets, placed[0].offsets);
  EXPECT_EQ(table[1].segment, 0u);
  EXPECT_EQ(table[1].offset, table[0].offset);
  EXPECT_EQ(own->segment, 1u);
  ASSERT_EQ(placed[0].offsets.size(), 3u);
  EXPECT_EQ(placed[0].offsets[1] % 2, 0u);
  EXPECT_EQ(placed[0].offsets[2] % 4, 0u);
  // Two bytes of padding behind the odd count of scales.
  EXPECT_EQ(placed[0].offsets[2], placed[0].offsets[1] + kScaleBytes + 2);

  const TensorRtWeightStore decode_store = Describe(store, {0});
  const TensorRtWeightStore prefill_store = Describe(store, {0, 1});
  const uint64_t shared_bytes = store.segments()[0].size;

  auto decode = EngineWeightMemory::Create(decode_store, stream_);
  ASSERT_TRUE(decode.HasValue()) << decode.Error().Message();
  EXPECT_EQ((*decode)->segment_bytes(), shared_bytes);
  EXPECT_EQ((*decode)->shared_segment_bytes(), 0u);
  const auto* decode_range =
      SegmentRange(**decode, decode_store.segments[0].payload_offset);
  ASSERT_NE(decode_range, nullptr);
  ASSERT_EQ(decode_range->size, shared_bytes);
  const std::vector<uint8_t> shared = Read(*decode_range);
  EXPECT_TRUE(Holds(shared, placed[0].offsets[0], kWeights, kWeightBytes));
  // What each partition's own copy holds, at the one place both read.
  for (int partition = 0; partition < 2; ++partition) {
    EXPECT_TRUE(Holds(shared, placed[partition].offsets[1], kScales[partition],
                      kScaleBytes));
    EXPECT_TRUE(Holds(shared, placed[partition].offsets[2],
                      kZeroPoints[partition], kZeroPointBytes));
    EXPECT_TRUE(
        Holds(shared, table[partition].offset, kTable[partition], kTableBytes));
  }

  // The second engine finds the segment on the device: no second upload, the
  // same block.
  auto prefill = EngineWeightMemory::Create(prefill_store, stream_);
  ASSERT_TRUE(prefill.HasValue()) << prefill.Error().Message();
  EXPECT_EQ((*prefill)->segment_bytes(),
            shared_bytes + store.segments()[1].size);
  EXPECT_EQ((*prefill)->shared_segment_bytes(), shared_bytes);
  const auto* prefill_range =
      SegmentRange(**prefill, prefill_store.segments[0].payload_offset);
  ASSERT_NE(prefill_range, nullptr);
  EXPECT_EQ(prefill_range->block.get(), decode_range->block.get());
  const auto* own_range =
      SegmentRange(**prefill, prefill_store.segments[1].payload_offset);
  ASSERT_NE(own_range, nullptr);
  EXPECT_TRUE(Holds(Read(*own_range), own->offset, kOwn, kOwnBytes));
}

// Without the sharing each partition's copies are launches of their own: the
// second engine uploads a second segment with the same weights.
TEST_F(WeightStoreBuilderGpuTest, EnginesHoldACopyEachWhenSharingIsOff) {
  constexpr uint64_t kWeights = 100000;
  constexpr uint64_t kWeightBytes = 3000000;
  constexpr uint64_t kScales[] = {3200001, 4200001};
  constexpr uint64_t kScaleBytes = 2 * 4687;
  Repeat(kScales[0], kScales[1], kScaleBytes);
  ASSERT_NO_FATAL_FAILURE(Map());
  auto builder =
      TensorRtWeightStoreBuilder::Create(path_, granule_, 64 * granule_);
  ASSERT_TRUE(builder.HasValue()) << builder.Error().Message();
  auto& store = **builder;
  store.set_share_identical_content(false);
  TensorRtWeightLocation placed[2];
  for (int partition = 0; partition < 2; ++partition) {
    const absl::Span<const uint8_t> members[] = {
        View(kWeights, kWeightBytes), View(kScales[partition], kScaleBytes)};
    auto added = store.Add(members);
    ASSERT_TRUE(added.HasValue()) << added.Error().Message();
    placed[partition] = *added;
    store.EndPartition();
  }
  ASSERT_EQ(store.segments().size(), 2u);
  EXPECT_EQ(placed[1].segment, 1u);

  const TensorRtWeightStore decode_store = Describe(store, {0});
  const TensorRtWeightStore prefill_store = Describe(store, {1});
  auto decode = EngineWeightMemory::Create(decode_store, stream_);
  ASSERT_TRUE(decode.HasValue()) << decode.Error().Message();
  auto prefill = EngineWeightMemory::Create(prefill_store, stream_);
  ASSERT_TRUE(prefill.HasValue()) << prefill.Error().Message();
  EXPECT_EQ((*prefill)->shared_segment_bytes(), 0u);
  const auto* decode_range =
      SegmentRange(**decode, decode_store.segments[0].payload_offset);
  const auto* prefill_range =
      SegmentRange(**prefill, prefill_store.segments[0].payload_offset);
  ASSERT_NE(decode_range, nullptr);
  ASSERT_NE(prefill_range, nullptr);
  EXPECT_NE(prefill_range->block.get(), decode_range->block.get());
  const std::vector<uint8_t> second = Read(*prefill_range);
  EXPECT_TRUE(Holds(second, placed[1].offset, kWeights, kWeightBytes));
  EXPECT_TRUE(
      Holds(second, placed[1].offset + kWeightBytes, kScales[1], kScaleBytes));
}

}  // namespace
}  // namespace litert::nvidia
