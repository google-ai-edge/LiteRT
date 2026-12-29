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

#include "litert/vendors/nvidia/trtllm/lpt_block_order.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// The grids below mirror the launches and the kernels' reading of blockIdx
// (tiled_attention.cu, bias_attention.cu, qsa_sparse_attention.cu); the tests
// walk each grid in the order a device starts its blocks.
struct Grid {
  int32_t x;
  int32_t y;
  int32_t z;
};

struct Index {
  int32_t x;
  int32_t y;
  int32_t z;
};

// The blocks of a grid in dispatch order: x fastest, then y, then z.
std::vector<Index> Dispatch(const Grid& grid) {
  std::vector<Index> order;
  for (int32_t z = 0; z < grid.z; ++z) {
    for (int32_t y = 0; y < grid.y; ++y) {
      for (int32_t x = 0; x < grid.x; ++x) {
        order.push_back({x, y, z});
      }
    }
  }
  return order;
}

// (head, first row, split, partial): what a block computes and where its
// partial sums go.
using Block = std::tuple<int32_t, int32_t, int32_t, int64_t>;

// --- The tiled kernel: grid (splits, heads * strips, period). ---

Grid TiledGrid(int32_t heads, int32_t rows, int32_t mask_rows,
               int32_t block_rows, int32_t splits, bool enabled) {
  const int32_t row_tiles = rows / block_rows;
  const int32_t period = LptPeriod(rows, mask_rows, block_rows, enabled);
  return {splits, heads * (row_tiles / period), period};
}

Block TiledBlock(const Index& index, const Grid& grid, int32_t rows,
                 int32_t block_rows) {
  const int32_t splits = grid.x;
  const int32_t row_tiles = rows / block_rows;
  const int32_t period = grid.z;
  const int32_t head_strips = row_tiles / period;
  const int32_t head = index.y / head_strips;
  const int32_t r0 =
      LptBlock(index.y % head_strips, index.z, period) * block_rows;
  const int64_t partial =
      (int64_t{head} * row_tiles + r0 / block_rows) * splits + index.x;
  return {head, r0, index.x, partial};
}

// The ascending launch this change replaces: grid (splits, heads * blocks).
Block TiledAscendingBlock(const Index& index, int32_t rows, int32_t block_rows,
                          int32_t splits) {
  const int32_t row_tiles = rows / block_rows;
  return {index.y / row_tiles, (index.y % row_tiles) * block_rows, index.x,
          int64_t{index.y} * splits + index.x};
}

TEST(LptBlockOrderTest, PeriodIsTheBlocksOfAWholeMaskPeriod) {
  EXPECT_EQ(LptPeriod(8192, 1024, 64, true), 16);
  EXPECT_EQ(LptPeriod(1024, 1024, 128, true), 8);
  EXPECT_EQ(LptPeriod(64, 64, 64, true), 1);
  // Disabled.
  EXPECT_EQ(LptPeriod(8192, 1024, 64, false), 1);
  // A period that is not whole blocks, or shorter than one.
  EXPECT_EQ(LptPeriod(200, 100, 64, true), 1);
  EXPECT_EQ(LptPeriod(64, 1, 64, true), 1);
  EXPECT_EQ(LptPeriod(64, 32, 64, true), 1);
  // Rows that are not whole periods.
  EXPECT_EQ(LptPeriod(1024 + 64, 1024, 64, true), 1);
  EXPECT_EQ(LptPeriod(512, 1024, 64, true), 1);
  // Degenerate shapes keep one block per step and never divide by zero.
  EXPECT_EQ(LptPeriod(0, 0, 64, true), 1);
  EXPECT_EQ(LptPeriod(1024, 0, 64, true), 1);
  EXPECT_EQ(LptPeriod(1024, 1024, 0, true), 1);
  EXPECT_EQ(LptPeriod(-1024, -1024, 64, true), 1);
  EXPECT_EQ(LptPeriod(0, 1024, 64, true), 1);
  // A period has to fit gridDim.z.
  EXPECT_EQ(LptPeriod(kMaxGridAxis * 64, kMaxGridAxis * 64, 64, true),
            kMaxGridAxis);
  EXPECT_EQ(
      LptPeriod((kMaxGridAxis + 1) * 64, (kMaxGridAxis + 1) * 64, 64, true), 1);
}

TEST(LptBlockOrderTest, BlockWalksAStripFromItsLastBlockDown) {
  for (int32_t strip = 0; strip < 100; ++strip) {
    EXPECT_EQ(LptBlock(strip, 0, 1), strip);
  }
  // Three strips of four blocks: 3, 7, 11, then 2, 6, 10, ...
  EXPECT_EQ(LptBlock(0, 0, 4), 3);
  EXPECT_EQ(LptBlock(1, 0, 4), 7);
  EXPECT_EQ(LptBlock(2, 0, 4), 11);
  EXPECT_EQ(LptBlock(0, 1, 4), 2);
  EXPECT_EQ(LptBlock(2, 3, 4), 8);
  static_assert(LptBlock(5, 2, 8) == 45);
}

TEST(LptBlockOrderTest, TiledGridRunsEveryAscendingBlockOnceLongestFirst) {
  int grids = 0;
  for (const int32_t depth : {256, 512}) {
    const int32_t block_rows = 32768 / depth;
    for (const int32_t heads : {1, 2, 3, 8}) {
      for (const int32_t groups : {1, 2, 3, 8, 16}) {
        for (const int32_t mask_tiles : {1, 2, 5, 16}) {
          for (const int32_t splits : {1, 2, 3, 8}) {
            const int32_t mask_rows = mask_tiles * block_rows;
            const int32_t rows = groups * mask_rows;
            SCOPED_TRACE(::testing::Message()
                         << "depth=" << depth << " heads=" << heads
                         << " rows=" << rows << " mask_rows=" << mask_rows
                         << " splits=" << splits);
            const Grid ascending = {splits, heads * (rows / block_rows), 1};
            std::set<Block> want;
            for (const Index& index : Dispatch(ascending)) {
              want.insert(TiledAscendingBlock(index, rows, block_rows, splits));
            }
            ASSERT_EQ(want.size(),
                      static_cast<size_t>(ascending.x) * ascending.y);

            // Switched off: the ascending grid and its blocks, in its order.
            const Grid off =
                TiledGrid(heads, rows, mask_rows, block_rows, splits, false);
            ASSERT_EQ(off.x, ascending.x);
            ASSERT_EQ(off.y, ascending.y);
            ASSERT_EQ(off.z, 1);
            for (const Index& index : Dispatch(off)) {
              ASSERT_EQ(TiledBlock(index, off, rows, block_rows),
                        TiledAscendingBlock(index, rows, block_rows, splits));
            }

            const Grid grid =
                TiledGrid(heads, rows, mask_rows, block_rows, splits, true);
            ASSERT_EQ(grid.x, splits);
            ASSERT_EQ(grid.y, heads * groups);
            ASSERT_EQ(grid.z, mask_tiles);
            ASSERT_LE(grid.y, ascending.y);
            ASSERT_LE(grid.z, kMaxGridAxis);
            std::set<Block> got;
            int32_t last_mask_row = mask_rows;
            for (const Index& index : Dispatch(grid)) {
              const Block block = TiledBlock(index, grid, rows, block_rows);
              const int32_t head = std::get<0>(block);
              const int32_t r0 = std::get<1>(block);
              ASSERT_GE(head, 0);
              ASSERT_LT(head, heads);
              ASSERT_GE(r0, 0);
              ASSERT_LT(r0, rows);
              ASSERT_EQ(r0 % block_rows, 0);
              // The first mask row of a block never grows along the launch,
              // across heads, strips and splits, though r0 itself does.
              ASSERT_LE(r0 % mask_rows, last_mask_row);
              last_mask_row = r0 % mask_rows;
              ASSERT_TRUE(got.insert(block).second);
            }
            // The same (head, rows, split) with the same partial index, so
            // the merge of the splits reads what it read before.
            ASSERT_EQ(got, want);
            ++grids;
          }
        }
      }
    }
  }
  EXPECT_EQ(grids, 2 * 4 * 5 * 4 * 4);
}

TEST(LptBlockOrderTest, TiledGridStartsTheLastBlocksOfEveryStripFirst) {
  // Two heads of eight strips of sixteen blocks: 256 blocks.
  const int32_t heads = 2, rows = 8192, mask_rows = 1024, block_rows = 64;
  const Grid grid = TiledGrid(heads, rows, mask_rows, block_rows, 1, true);
  EXPECT_EQ(grid.x, 1);
  EXPECT_EQ(grid.y, 16);
  EXPECT_EQ(grid.z, 16);
  const std::vector<Index> order = Dispatch(grid);
  ASSERT_EQ(order.size(), 256u);
  for (size_t i = 0; i < order.size(); ++i) {
    const Block block = TiledBlock(order[i], grid, rows, block_rows);
    const int32_t step = static_cast<int32_t>(i / 16);
    const int32_t strip = static_cast<int32_t>(i % 16);
    EXPECT_EQ(std::get<0>(block), strip / 8) << i;
    EXPECT_EQ(std::get<1>(block) % mask_rows, (15 - step) * block_rows) << i;
    EXPECT_EQ(std::get<1>(block) / mask_rows, strip % 8) << i;
  }
}

// --- The depth-128 kernel without Split-K: grid (strips, heads, period). ---

Grid BiasGrid(int32_t heads, int32_t rows, int32_t mask_rows,
              int32_t block_rows, bool enabled) {
  const int32_t num_blocks = (rows + block_rows - 1) / block_rows;
  const int32_t period = LptPeriod(rows, mask_rows, block_rows, enabled);
  return {num_blocks / period, heads, period};
}

// (head, first row).
std::pair<int32_t, int32_t> BiasBlock(const Index& index, const Grid& grid,
                                      int32_t block_rows) {
  return {index.y, LptBlock(index.x, index.z, grid.z) * block_rows};
}

TEST(LptBlockOrderTest, BiasGridRunsEveryAscendingBlockOnceLongestFirst) {
  int grids = 0;
  for (const int32_t block_rows : {64, 128}) {
    for (const int32_t heads : {1, 2, 5}) {
      for (const int32_t groups : {1, 2, 4, 16}) {
        for (const int32_t mask_rows : {1, 7, 64, 100, 128, 192, 256, 1024}) {
          const int32_t rows = groups * mask_rows;
          SCOPED_TRACE(::testing::Message()
                       << "block_rows=" << block_rows << " heads=" << heads
                       << " rows=" << rows << " mask_rows=" << mask_rows);
          const Grid ascending = {(rows + block_rows - 1) / block_rows, heads,
                                  1};
          std::set<std::pair<int32_t, int32_t>> want;
          for (const Index& index : Dispatch(ascending)) {
            want.insert({index.y, index.x * block_rows});
          }
          const Grid off = BiasGrid(heads, rows, mask_rows, block_rows, false);
          ASSERT_EQ(off.x, ascending.x);
          ASSERT_EQ(off.y, ascending.y);
          ASSERT_EQ(off.z, 1);
          for (const Index& index : Dispatch(off)) {
            ASSERT_EQ(BiasBlock(index, off, block_rows),
                      std::make_pair(index.y, index.x * block_rows));
          }

          const Grid grid = BiasGrid(heads, rows, mask_rows, block_rows, true);
          const bool aligned = mask_rows % block_rows == 0;
          if (!aligned) {
            // A partial last block of a period keeps the ascending grid.
            ASSERT_EQ(grid.x, ascending.x);
            ASSERT_EQ(grid.z, 1);
          } else {
            ASSERT_EQ(grid.x, groups);
            ASSERT_EQ(grid.z, mask_rows / block_rows);
          }
          ASSERT_EQ(grid.y, heads);
          ASSERT_LE(grid.x, ascending.x);
          ASSERT_LE(grid.z, kMaxGridAxis);
          std::set<std::pair<int32_t, int32_t>> got;
          int32_t last_mask_row = mask_rows;
          for (const Index& index : Dispatch(grid)) {
            const auto block = BiasBlock(index, grid, block_rows);
            if (aligned) {
              ASSERT_LE(block.second % mask_rows, last_mask_row);
              last_mask_row = block.second % mask_rows;
            }
            ASSERT_TRUE(got.insert(block).second);
          }
          ASSERT_EQ(got, want);
          ++grids;
        }
      }
    }
  }
  EXPECT_EQ(grids, 2 * 3 * 4 * 8);
}

// --- The QSA tile kernel: one split runs its tiles on z, from the last. ---

Grid QsaGrid(int32_t kv_heads, int32_t tiles, int32_t splits, bool enabled) {
  if (enabled && splits == 1 && tiles <= kMaxGridAxis) {
    return {kv_heads, 1, tiles};
  }
  return {kv_heads, tiles, splits};
}

// (head of keys, tile, split).
std::tuple<int32_t, int32_t, int32_t> QsaBlock(const Index& index,
                                               const Grid& grid,
                                               int32_t splits) {
  const int32_t tile =
      splits == 1 ? LptBlock(index.y, index.z, grid.z) : index.y;
  const int32_t split = splits == 1 ? 0 : index.z;
  return {index.x, tile, split};
}

TEST(LptBlockOrderTest, QsaGridRunsEveryTileOnceLastTileFirst) {
  int grids = 0;
  for (const int32_t kv_heads : {1, 2, 4}) {
    for (const int32_t tiles : {1, 2, 7, 103, 128}) {
      for (const int32_t splits : {1, 2, 5}) {
        SCOPED_TRACE(::testing::Message()
                     << "kv_heads=" << kv_heads << " tiles=" << tiles
                     << " splits=" << splits);
        const Grid ascending = {kv_heads, tiles, splits};
        std::set<std::tuple<int32_t, int32_t, int32_t>> want;
        for (const Index& index : Dispatch(ascending)) {
          want.insert({index.x, index.y, index.z});
        }
        const Grid off = QsaGrid(kv_heads, tiles, splits, false);
        ASSERT_EQ(off.x, ascending.x);
        ASSERT_EQ(off.y, ascending.y);
        ASSERT_EQ(off.z, ascending.z);
        for (const Index& index : Dispatch(off)) {
          ASSERT_EQ(QsaBlock(index, off, splits),
                    std::make_tuple(index.x, index.y, index.z));
        }

        const Grid grid = QsaGrid(kv_heads, tiles, splits, true);
        if (splits == 1) {
          ASSERT_EQ(grid.y, 1);
          ASSERT_EQ(grid.z, tiles);
        } else {
          // Several splits (steps of a few rows) keep their grid.
          ASSERT_EQ(grid.y, tiles);
          ASSERT_EQ(grid.z, splits);
        }
        std::set<std::tuple<int32_t, int32_t, int32_t>> got;
        int32_t last_tile = tiles;
        for (const Index& index : Dispatch(grid)) {
          const auto block = QsaBlock(index, grid, splits);
          if (splits == 1) {
            ASSERT_LE(std::get<1>(block), last_tile);
            last_tile = std::get<1>(block);
          }
          ASSERT_TRUE(got.insert(block).second);
        }
        ASSERT_EQ(got, want);
        ++grids;
      }
    }
  }
  EXPECT_EQ(grids, 3 * 5 * 3);
  // More tiles than gridDim.z holds stay on y.
  const Grid wide = QsaGrid(2, kMaxGridAxis + 1, 1, true);
  EXPECT_EQ(wide.y, kMaxGridAxis + 1);
  EXPECT_EQ(wide.z, 1);
}

}  // namespace
}  // namespace litert::nvidia
