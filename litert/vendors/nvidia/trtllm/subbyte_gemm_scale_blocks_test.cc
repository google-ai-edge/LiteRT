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

#include "litert/vendors/nvidia/trtllm/subbyte_gemm_scale_blocks.h"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia::subbyte_gemm {
namespace {

TEST(SubbyteGemmScaleBlocksTest, BlocksAreWholeSegmentsThatDivideTheRow) {
  // Weights [7168, 6144], [6144, 4096], [36864, 6144] and [6144, 18432] with
  // scales per 256 input dims.
  EXPECT_TRUE(ScaleBlocksFit(256, 6144));
  EXPECT_TRUE(ScaleBlocksFit(256, 4096));
  EXPECT_TRUE(ScaleBlocksFit(256, 18432));
  EXPECT_EQ(ScaleBlocks(256, 6144), 24);
  EXPECT_EQ(ScaleBlocks(256, 4096), 16);
  EXPECT_EQ(ScaleBlocks(256, 18432), 72);
  // The blocks of 32 the GEMM always took, and the whole row as one block.
  EXPECT_TRUE(ScaleBlocksFit(32, 2816));
  EXPECT_TRUE(ScaleBlocksFit(32, 704));
  EXPECT_TRUE(ScaleBlocksFit(2816, 2816));
  // Segment counts that are no power of two.
  EXPECT_TRUE(ScaleBlocksFit(96, 2112));
  EXPECT_TRUE(ScaleBlocksFit(352, 704));
  // No block, parts of a segment, and blocks that leave a part of the row.
  EXPECT_FALSE(ScaleBlocksFit(0, 2816));
  EXPECT_FALSE(ScaleBlocksFit(-32, 2816));
  EXPECT_FALSE(ScaleBlocksFit(16, 2816));
  EXPECT_FALSE(ScaleBlocksFit(48, 2880));
  EXPECT_FALSE(ScaleBlocksFit(100, 6400));
  EXPECT_FALSE(ScaleBlocksFit(256, 2112));
  EXPECT_FALSE(ScaleBlocksFit(5632, 2816));
  EXPECT_FALSE(ScaleBlocksFit(256, 0));
}

TEST(SubbyteGemmScaleBlocksTest, ShiftsForPowersOfTwoOnly) {
  EXPECT_EQ(ScaleBlockSegments(32), 1);
  EXPECT_EQ(ScaleBlockSegments(256), 8);
  EXPECT_EQ(ScaleBlockSegments(96), 3);
  EXPECT_EQ(ScaleBlockShift(32), 0);
  EXPECT_EQ(ScaleBlockShift(64), 1);
  EXPECT_EQ(ScaleBlockShift(128), 2);
  EXPECT_EQ(ScaleBlockShift(256), 3);
  EXPECT_EQ(ScaleBlockShift(32768), 10);
  EXPECT_EQ(ScaleBlockShift(96), -1);
  EXPECT_EQ(ScaleBlockShift(160), -1);
  EXPECT_EQ(ScaleBlockShift(352), -1);
  EXPECT_EQ(ScaleBlockShift(0), -1);
  EXPECT_EQ(ScaleBlockShift(16), -1);
}

// The block the kernel reads for a segment is the block of each of the
// segment's input dims, for shifted and divided block sizes alike.
TEST(SubbyteGemmScaleBlocksTest, ASegmentsBlockIsTheBlockOfItsInputDims) {
  struct Layout {
    int32_t scale_block;
    int32_t input_size;
  };
  const Layout layouts[] = {
      {32, 2816},   {64, 2816},   {256, 6144},  {256, 4096},
      {256, 18432}, {96, 2112},   {352, 704},   {160, 3840},
      {1024, 4096}, {2816, 2816}, {4608, 18432},
  };
  for (const Layout& layout : layouts) {
    SCOPED_TRACE(::testing::Message() << "scale_block=" << layout.scale_block
                                      << " input_size=" << layout.input_size);
    ASSERT_TRUE(ScaleBlocksFit(layout.scale_block, layout.input_size));
    const int32_t shift = ScaleBlockShift(layout.scale_block);
    const uint32_t segments =
        static_cast<uint32_t>(ScaleBlockSegments(layout.scale_block));
    const int32_t blocks = ScaleBlocks(layout.scale_block, layout.input_size);
    for (int32_t dim = 0; dim < layout.input_size; ++dim) {
      const uint32_t block = ScaleBlockOfSegment(
          static_cast<uint32_t>(dim / kScaleSegment), shift, segments);
      ASSERT_EQ(block, static_cast<uint32_t>(dim / layout.scale_block))
          << "dim=" << dim;
      ASSERT_LT(block, static_cast<uint32_t>(blocks));
    }
  }
}

// Reading the scales of a row through the segment's block gives the scales
// repeated per 32 input dims: what the GEMM read when a row with scale blocks
// of 256 came to it as eight scales of 32 per block.
TEST(SubbyteGemmScaleBlocksTest, ReadsWhatRepeatedBlockScalesHold) {
  struct Layout {
    int32_t scale_block;
    int32_t input_size;
  };
  const Layout layouts[] = {{64, 6144}, {256, 6144}, {768, 6144}, {96, 2112}};
  for (const Layout& layout : layouts) {
    const int32_t scale_block = layout.scale_block;
    const int32_t input_size = layout.input_size;
    ASSERT_TRUE(ScaleBlocksFit(scale_block, input_size));
    const int32_t blocks = ScaleBlocks(scale_block, input_size);
    std::vector<uint16_t> scales(blocks);
    for (int32_t b = 0; b < blocks; ++b) {
      scales[b] = static_cast<uint16_t>(0x1000 + 37 * b);
    }
    std::vector<uint16_t> repeated;
    for (int32_t b = 0; b < blocks; ++b) {
      repeated.insert(repeated.end(), scale_block / kScaleSegment, scales[b]);
    }
    ASSERT_EQ(repeated.size(),
              static_cast<size_t>(input_size / kScaleSegment));
    for (uint32_t segment = 0; segment < repeated.size(); ++segment) {
      EXPECT_EQ(scales[ScaleBlockOfSegment(
                    segment, ScaleBlockShift(scale_block),
                    static_cast<uint32_t>(ScaleBlockSegments(scale_block)))],
                repeated[segment])
          << "scale_block=" << scale_block << " segment=" << segment;
    }
  }
}

}  // namespace
}  // namespace litert::nvidia::subbyte_gemm
