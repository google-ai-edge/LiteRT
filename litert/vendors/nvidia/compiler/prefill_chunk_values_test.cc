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

#include "litert/vendors/nvidia/compiler/prefill_chunk_values.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

constexpr int32_t kHeads = 16;
constexpr int32_t kTokens = 1024;
constexpr int32_t kDepth = 256;

// The tensors of a block, compared by address only.
struct Tensors {
  int rows = 0;          // v [1, H, n, D]
  int cache_layout = 0;  // transpose(v) [1, H, D, n]
  int update_rows = 0;   // transpose(transpose(v)) [1, H, n, D]
  int other = 0;
};

// The product and the update both read the rows.
PrefillChunkValuesDesc MakeRowsDesc(const Tensors& tensors) {
  PrefillChunkValuesDesc desc;
  desc.product_values = &tensors.rows;
  desc.update_values = &tensors.rows;
  desc.heads = kHeads;
  desc.tokens = kTokens;
  desc.depth = kDepth;
  return desc;
}

// The product reads the rows transposed to the value cache's layout, with
// adj_y, and the update reads them transposed back.
PrefillChunkValuesDesc MakeCacheLayoutDesc(const Tensors& tensors) {
  PrefillChunkValuesDesc desc;
  desc.adj_y = true;
  desc.product_values = &tensors.cache_layout;
  desc.product_transpose = PrefillChunkTranspose{
      .input = &tensors.rows,
      .input_dims = {1, kHeads, kTokens, kDepth},
      .permutation = {0, 1, 3, 2},
  };
  desc.update_values = &tensors.update_rows;
  desc.update_transpose = PrefillChunkTranspose{
      .input = &tensors.cache_layout,
      .input_dims = {1, kHeads, kDepth, kTokens},
      .permutation = {0, 1, 3, 2},
  };
  desc.heads = kHeads;
  desc.tokens = kTokens;
  desc.depth = kDepth;
  return desc;
}

TEST(PrefillChunkValuesTest, RowsFormReadsTheUpdateValues) {
  const Tensors tensors;
  EXPECT_EQ(MatchPrefillChunkValues(MakeRowsDesc(tensors)),
            PrefillChunkValuesRows::kUpdateValues);
}

TEST(PrefillChunkValuesTest, RowsFormIgnoresProducersOfTheValues) {
  // The rows may themselves come from a TRANSPOSE; the form does not look.
  const Tensors tensors;
  PrefillChunkValuesDesc desc = MakeRowsDesc(tensors);
  const PrefillChunkTranspose producer{
      .input = &tensors.other,
      .input_dims = {1, kHeads, kDepth, kTokens},
      .permutation = {0, 1, 3, 2},
  };
  desc.product_transpose = producer;
  desc.update_transpose = producer;
  EXPECT_EQ(MatchPrefillChunkValues(desc),
            PrefillChunkValuesRows::kUpdateValues);
}

TEST(PrefillChunkValuesTest, RowsFormRejectsAnUpdateOfAnotherTensor) {
  const Tensors tensors;
  PrefillChunkValuesDesc desc = MakeRowsDesc(tensors);
  desc.update_values = &tensors.other;
  EXPECT_EQ(MatchPrefillChunkValues(desc), std::nullopt);
}

TEST(PrefillChunkValuesTest, RowsFormRejectsAdjoints) {
  const Tensors tensors;
  for (const auto [adj_x, adj_y] :
       {std::pair<bool, bool>{true, false}, {false, true}, {true, true}}) {
    SCOPED_TRACE(testing::Message() << "adj_x=" << adj_x << " adj_y=" << adj_y);
    PrefillChunkValuesDesc desc = MakeRowsDesc(tensors);
    desc.adj_x = adj_x;
    desc.adj_y = adj_y;
    EXPECT_EQ(MatchPrefillChunkValues(desc), std::nullopt);
  }
}

TEST(PrefillChunkValuesTest, CacheLayoutFormReadsTheTransposedRows) {
  const Tensors tensors;
  EXPECT_EQ(MatchPrefillChunkValues(MakeCacheLayoutDesc(tensors)),
            PrefillChunkValuesRows::kProductTransposeInput);
}

TEST(PrefillChunkValuesTest, CacheLayoutFormTakesAnyBlockShape) {
  const Tensors tensors;
  PrefillChunkValuesDesc desc = MakeCacheLayoutDesc(tensors);
  desc.heads = 2;
  desc.tokens = 128;
  desc.depth = 512;
  desc.product_transpose->input_dims = {1, 2, 128, 512};
  EXPECT_EQ(MatchPrefillChunkValues(desc),
            PrefillChunkValuesRows::kProductTransposeInput);
}

TEST(PrefillChunkValuesTest, CacheLayoutFormRequiresAdjYOnly) {
  const Tensors tensors;
  for (const auto [adj_x, adj_y] :
       {std::pair<bool, bool>{false, false}, {true, false}, {true, true}}) {
    SCOPED_TRACE(testing::Message() << "adj_x=" << adj_x << " adj_y=" << adj_y);
    PrefillChunkValuesDesc desc = MakeCacheLayoutDesc(tensors);
    desc.adj_x = adj_x;
    desc.adj_y = adj_y;
    EXPECT_EQ(MatchPrefillChunkValues(desc), std::nullopt);
  }
}

TEST(PrefillChunkValuesTest, CacheLayoutFormRejectsOtherPermutations) {
  const Tensors tensors;
  const std::vector<std::vector<int32_t>> permutations = {
      {0, 1, 2, 3}, {0, 2, 1, 3}, {1, 0, 3, 2}, {0, 2, 1}, {}};
  for (const auto& permutation : permutations) {
    SCOPED_TRACE(testing::Message()
                 << "permutation=" << testing::PrintToString(permutation));
    PrefillChunkValuesDesc product = MakeCacheLayoutDesc(tensors);
    product.product_transpose->permutation = permutation;
    EXPECT_EQ(MatchPrefillChunkValues(product), std::nullopt);
    PrefillChunkValuesDesc update = MakeCacheLayoutDesc(tensors);
    update.update_transpose->permutation = permutation;
    EXPECT_EQ(MatchPrefillChunkValues(update), std::nullopt);
  }
}

TEST(PrefillChunkValuesTest, CacheLayoutFormRejectsMismatchedShapes) {
  const Tensors tensors;
  const std::vector<std::vector<int32_t>> shapes = {
      {1, kHeads / 2, kTokens, kDepth},  // other heads
      {1, kHeads, kTokens / 2, kDepth},  // other chunk length
      {1, kHeads, kTokens, kDepth / 2},  // other depth
      {1, kHeads, kDepth, kTokens},      // already in the cache's layout
      {2, kHeads, kTokens, kDepth},      // a batch
      {kHeads, kTokens, kDepth},         // rank 3
      {}};
  for (const auto& shape : shapes) {
    SCOPED_TRACE(testing::Message()
                 << "shape=" << testing::PrintToString(shape));
    PrefillChunkValuesDesc desc = MakeCacheLayoutDesc(tensors);
    desc.product_transpose->input_dims = shape;
    EXPECT_EQ(MatchPrefillChunkValues(desc), std::nullopt);
  }
}

TEST(PrefillChunkValuesTest, CacheLayoutFormRejectsUnknownBlockShape) {
  const Tensors tensors;
  PrefillChunkValuesDesc desc = MakeCacheLayoutDesc(tensors);
  desc.heads = 0;
  desc.product_transpose->input_dims = {1, 0, kTokens, kDepth};
  EXPECT_EQ(MatchPrefillChunkValues(desc), std::nullopt);
}

TEST(PrefillChunkValuesTest, CacheLayoutFormRejectsAnUpdateOfAnotherTensor) {
  const Tensors tensors;
  // The update transposes another tensor back.
  PrefillChunkValuesDesc other_source = MakeCacheLayoutDesc(tensors);
  other_source.update_transpose->input = &tensors.other;
  EXPECT_EQ(MatchPrefillChunkValues(other_source), std::nullopt);
  // The update's values come from no TRANSPOSE.
  PrefillChunkValuesDesc no_transpose = MakeCacheLayoutDesc(tensors);
  no_transpose.update_transpose.reset();
  EXPECT_EQ(MatchPrefillChunkValues(no_transpose), std::nullopt);
  // The update reads the cache-layout tensor itself.
  PrefillChunkValuesDesc same_tensor = MakeCacheLayoutDesc(tensors);
  same_tensor.update_values = &tensors.cache_layout;
  same_tensor.update_transpose = same_tensor.product_transpose;
  EXPECT_EQ(MatchPrefillChunkValues(same_tensor), std::nullopt);
}

TEST(PrefillChunkValuesTest, CacheLayoutFormRejectsAProductOfUntransposedRows) {
  const Tensors tensors;
  // The product's right operand comes from no TRANSPOSE.
  PrefillChunkValuesDesc no_transpose = MakeCacheLayoutDesc(tensors);
  no_transpose.product_transpose.reset();
  EXPECT_EQ(MatchPrefillChunkValues(no_transpose), std::nullopt);
  // The product's TRANSPOSE has no known input.
  PrefillChunkValuesDesc no_input = MakeCacheLayoutDesc(tensors);
  no_input.product_transpose->input = nullptr;
  EXPECT_EQ(MatchPrefillChunkValues(no_input), std::nullopt);
}

TEST(PrefillChunkValuesTest, RejectsMissingTensors) {
  const Tensors tensors;
  for (const bool cache_layout : {false, true}) {
    SCOPED_TRACE(testing::Message() << "cache_layout=" << cache_layout);
    const PrefillChunkValuesDesc valid =
        cache_layout ? MakeCacheLayoutDesc(tensors) : MakeRowsDesc(tensors);
    PrefillChunkValuesDesc no_product = valid;
    no_product.product_values = nullptr;
    EXPECT_EQ(MatchPrefillChunkValues(no_product), std::nullopt);
    PrefillChunkValuesDesc no_update = valid;
    no_update.update_values = nullptr;
    EXPECT_EQ(MatchPrefillChunkValues(no_update), std::nullopt);
  }
}

}  // namespace
}  // namespace litert::nvidia
