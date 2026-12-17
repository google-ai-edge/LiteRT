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

#include "litert/vendors/nvidia/compiler/moe_scale_blocks.h"

#include <cstdint>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// The bytes of the scales of `rows` rows of `columns` values, one scale of
// `width` bytes per `block` columns.
uint64_t ScaleBytes(uint64_t rows, uint64_t columns, uint64_t block,
                    uint64_t width) {
  return rows * (columns / block) * width;
}

TEST(MoeScaleBlocksTest, AScalePerKernelBlockIsNotRepeated) {
  for (const uint64_t width : {2, 4}) {
    EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 96, 32, width), width, 24, 96), 1u);
    EXPECT_EQ(MoeScaleRepeat(ScaleBytes(1, 32, 32, width), width, 1, 32), 1u);
  }
}

TEST(MoeScaleBlocksTest, AScaleOfAWiderBlockCoversSeveralKernelBlocks) {
  for (const uint64_t width : {2, 4}) {
    EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 384, 64, width), width, 24, 384),
              2u);
    EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 384, 96, width), width, 24, 384),
              3u);
    EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 384, 128, width), width, 24, 384),
              4u);
    // One scale for the whole row.
    EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 384, 384, width), width, 24, 384),
              12u);
  }
}

TEST(MoeScaleBlocksTest, RowsAndBytesBeyondFourGigabytes) {
  // The products are 64 bits wide.
  const uint64_t rows = uint64_t{1} << 31;
  EXPECT_EQ(MoeScaleRepeat(ScaleBytes(rows, 256, 64, 4), 4, rows, 256), 2u);
}

TEST(MoeScaleBlocksTest, RejectsBlocksTheKernelsCannotRead) {
  // Narrower than the kernels' blocks: a scale per 16 columns.
  EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 96, 16, 2), 2, 24, 96), 0u);
  // Blocks that do not divide the row: 96 columns in blocks of 64 would be
  // one block and a half, which these bytes are for an even number of rows.
  EXPECT_EQ(MoeScaleRepeat(24 * 3 / 2 * 2, 2, 24, 96), 0u);
  // Five kernel blocks do not split into two equal blocks.
  EXPECT_EQ(MoeScaleRepeat(24 * 2 * 2, 2, 24, 160), 0u);
  // Bytes that are no whole number of scales per row.
  EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 96, 32, 2) + 2, 2, 24, 96), 0u);
  EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 96, 32, 4) + 2, 4, 24, 96), 0u);
  // The scales of another element width.
  EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 96, 32, 4), 2, 24, 96), 0u);
  // Columns that are no multiple of the kernels' block.
  EXPECT_EQ(MoeScaleRepeat(ScaleBytes(24, 48, 16, 2), 2, 24, 48), 0u);
  EXPECT_EQ(MoeScaleRepeat(24 * 2, 2, 24, 48), 0u);
}

TEST(MoeScaleBlocksTest, RejectsEmptyPieces) {
  EXPECT_EQ(MoeScaleRepeat(0, 2, 24, 96), 0u);
  EXPECT_EQ(MoeScaleRepeat(144, 0, 24, 96), 0u);
  EXPECT_EQ(MoeScaleRepeat(144, 2, 0, 96), 0u);
  EXPECT_EQ(MoeScaleRepeat(144, 2, 24, 0), 0u);
}

}  // namespace
}  // namespace litert::nvidia
