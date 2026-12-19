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

#include "litert/vendors/nvidia/compiler/grouped_prefill_attention.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

GroupedPrefillAttentionDesc MakeValidDesc(int32_t heads, int32_t group,
                                          int32_t tokens, int32_t mask_rows,
                                          int32_t depth, int32_t seq) {
  GroupedPrefillAttentionDesc desc;
  desc.q_dims = {1, heads * group, tokens, depth};
  desc.k_dims = {1, heads, seq, depth};
  desc.v_dims = {1, heads, depth, seq};
  desc.mask_dims = {1, 1, mask_rows, seq};
  desc.out_dims = desc.q_dims;
  desc.q_type = GroupedPrefillValueType::kFloat16;
  desc.k_type = GroupedPrefillValueType::kFloat16;
  desc.v_type = GroupedPrefillValueType::kFloat16;
  desc.mask_type = GroupedPrefillValueType::kBool;
  desc.out_type = GroupedPrefillValueType::kFloat16;
  desc.caches_quantized = false;
  desc.fp16_cache_storage = true;
  return desc;
}

TEST(GroupedPrefillAttentionTest, AcceptsGroupedPrefillAtDepth128) {
  const GroupedPrefillAttentionDesc desc =
      MakeValidDesc(/*heads=*/2, /*group=*/16, /*tokens=*/1024,
                    /*mask_rows=*/1024, /*depth=*/128, /*seq=*/2048);
  const std::optional<GroupedPrefillAttentionMatch> match =
      MatchGroupedPrefillAttention(desc);
  ASSERT_TRUE(match.has_value());
  EXPECT_EQ(match->heads, 2);
  EXPECT_EQ(match->group, 16);
  EXPECT_EQ(match->tokens, 1024);
  EXPECT_EQ(match->rows, 16384);
  EXPECT_EQ(match->mask_rows, 1024);
  EXPECT_EQ(match->depth, 128);
  EXPECT_EQ(match->seq, 2048);
}

TEST(GroupedPrefillAttentionTest, AcceptsGroupOne) {
  const GroupedPrefillAttentionDesc desc =
      MakeValidDesc(/*heads=*/2, /*group=*/1, /*tokens=*/32, /*mask_rows=*/32,
                    /*depth=*/128, /*seq=*/128);
  const std::optional<GroupedPrefillAttentionMatch> match =
      MatchGroupedPrefillAttention(desc);
  ASSERT_TRUE(match.has_value());
  EXPECT_EQ(match->heads, 2);
  EXPECT_EQ(match->group, 1);
  EXPECT_EQ(match->rows, 32);
  EXPECT_EQ(match->mask_rows, 32);
}

TEST(GroupedPrefillAttentionTest, AcceptsMaskRowsOne) {
  const GroupedPrefillAttentionDesc desc =
      MakeValidDesc(/*heads=*/2, /*group=*/4, /*tokens=*/16, /*mask_rows=*/1,
                    /*depth=*/128, /*seq=*/64);
  const std::optional<GroupedPrefillAttentionMatch> match =
      MatchGroupedPrefillAttention(desc);
  ASSERT_TRUE(match.has_value());
  EXPECT_EQ(match->rows, 64);
  EXPECT_EQ(match->mask_rows, 1);
}

TEST(GroupedPrefillAttentionTest, AcceptsFp16StoredFloat32CachesAndBf16Query) {
  GroupedPrefillAttentionDesc desc =
      MakeValidDesc(/*heads=*/2, /*group=*/2, /*tokens=*/32, /*mask_rows=*/32,
                    /*depth=*/128, /*seq=*/128);
  desc.q_type = GroupedPrefillValueType::kBFloat16;
  desc.out_type = GroupedPrefillValueType::kFloat32;
  desc.k_type = GroupedPrefillValueType::kFloat32;
  desc.v_type = GroupedPrefillValueType::kFloat32;
  desc.fp16_cache_storage = true;
  EXPECT_TRUE(MatchGroupedPrefillAttention(desc).has_value());

  desc.fp16_cache_storage = false;
  EXPECT_FALSE(MatchGroupedPrefillAttention(desc).has_value());
}

TEST(GroupedPrefillAttentionTest, RejectsOtherDepths) {
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 4, 32, 32, /*depth=*/64, 128))
                   .has_value());
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 4, 32, 32, /*depth=*/256, 128))
                   .has_value());
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 4, 32, 32, /*depth=*/512, 128))
                   .has_value());
}

TEST(GroupedPrefillAttentionTest, RejectsSixteenOrFewerRowsPerKvHead) {
  // Boundary: exactly 16 rows per KV head stays on the decode path.
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 16, /*tokens=*/1, /*mask_rows=*/1, 128, 64))
                   .has_value());
  EXPECT_FALSE(
      MatchGroupedPrefillAttention(
          MakeValidDesc(2, 1, /*tokens=*/16, /*mask_rows=*/16, 128, 64))
          .has_value());
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 4, /*tokens=*/4, /*mask_rows=*/4, 128, 64))
                   .has_value());
  // Just above boundary: 17 rows per KV head is accepted.
  EXPECT_TRUE(MatchGroupedPrefillAttention(
                  MakeValidDesc(2, 1, /*tokens=*/17, /*mask_rows=*/17, 128, 64))
                  .has_value());
}

TEST(GroupedPrefillAttentionTest, RejectsRowsNotMultipleOfMaskRows) {
  // Pre-grouped (group == 1) with rows not divisible by mask_rows.
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 1, /*tokens=*/32, /*mask_rows=*/6, 128, 64))
                   .has_value());
  // Ungrouped (group > 1) with mask_rows neither 1 nor tokens.
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 4, /*tokens=*/10, /*mask_rows=*/4, 128, 64))
                   .has_value());
  EXPECT_FALSE(MatchGroupedPrefillAttention(
                   MakeValidDesc(2, 4, /*tokens=*/10, /*mask_rows=*/3, 128, 64))
                   .has_value());
}

TEST(GroupedPrefillAttentionTest, RejectsQuantizedCachesAndNonBoolMask) {
  GroupedPrefillAttentionDesc quant_flag =
      MakeValidDesc(2, 4, 32, 32, 128, 128);
  quant_flag.caches_quantized = true;
  EXPECT_FALSE(MatchGroupedPrefillAttention(quant_flag).has_value());

  GroupedPrefillAttentionDesc other_k = MakeValidDesc(2, 4, 32, 32, 128, 128);
  other_k.k_type = GroupedPrefillValueType::kOther;
  EXPECT_FALSE(MatchGroupedPrefillAttention(other_k).has_value());

  GroupedPrefillAttentionDesc other_v = MakeValidDesc(2, 4, 32, 32, 128, 128);
  other_v.v_type = GroupedPrefillValueType::kOther;
  EXPECT_FALSE(MatchGroupedPrefillAttention(other_v).has_value());

  GroupedPrefillAttentionDesc float_mask =
      MakeValidDesc(2, 4, 32, 32, 128, 128);
  float_mask.mask_type = GroupedPrefillValueType::kFloat16;
  EXPECT_FALSE(MatchGroupedPrefillAttention(float_mask).has_value());
}

TEST(GroupedPrefillAttentionTest, RejectsShapeMismatches) {
  {
    GroupedPrefillAttentionDesc desc = MakeValidDesc(2, 4, 32, 32, 128, 128);
    desc.q_dims[0] = 2;
    desc.out_dims[0] = 2;
    EXPECT_FALSE(MatchGroupedPrefillAttention(desc).has_value());
  }
  {
    // Query heads not divisible by KV heads.
    GroupedPrefillAttentionDesc desc = MakeValidDesc(2, 4, 32, 32, 128, 128);
    desc.q_dims[1] = 7;
    desc.out_dims[1] = 7;
    EXPECT_FALSE(MatchGroupedPrefillAttention(desc).has_value());
  }
  {
    // Value cache not transposed ([1, H, S, D] instead of [1, H, D, S]).
    GroupedPrefillAttentionDesc desc = MakeValidDesc(2, 4, 32, 32, 128, 256);
    desc.v_dims = {1, 2, 256, 128};
    EXPECT_FALSE(MatchGroupedPrefillAttention(desc).has_value());
  }
  {
    // Mask sequence length does not match cache length.
    GroupedPrefillAttentionDesc desc = MakeValidDesc(2, 4, 32, 32, 128, 128);
    desc.mask_dims[3] = 64;
    EXPECT_FALSE(MatchGroupedPrefillAttention(desc).has_value());
  }
  {
    // Output shape differs from query shape.
    GroupedPrefillAttentionDesc desc = MakeValidDesc(2, 4, 32, 32, 128, 128);
    desc.out_dims[2] = 16;
    EXPECT_FALSE(MatchGroupedPrefillAttention(desc).has_value());
  }
  {
    // Non-positive dimension.
    GroupedPrefillAttentionDesc desc = MakeValidDesc(2, 4, 32, 32, 128, 128);
    desc.k_dims[2] = 0;
    desc.v_dims[3] = 0;
    desc.mask_dims[3] = 0;
    EXPECT_FALSE(MatchGroupedPrefillAttention(desc).has_value());
  }
}

TEST(GroupedPrefillAttentionTest, ShouldBoundKeysAcceptsLinearAndRejectsRing) {
  GroupedPrefillKeyBoundDesc desc;
  desc.has_grouped_prefill_match = true;
  desc.has_linear_cache_update = true;
  desc.has_int32_params = true;
  desc.mask_rows = 1024;
  desc.seq = 65536;
  EXPECT_TRUE(ShouldBoundGroupedPrefillKeys(desc));

  {
    auto ring = desc;
    ring.has_linear_cache_update = false;
    EXPECT_FALSE(ShouldBoundGroupedPrefillKeys(ring));
  }
  {
    auto no_params = desc;
    no_params.has_int32_params = false;
    EXPECT_FALSE(ShouldBoundGroupedPrefillKeys(no_params));
  }
  {
    auto not_grouped = desc;
    not_grouped.has_grouped_prefill_match = false;
    EXPECT_FALSE(ShouldBoundGroupedPrefillKeys(not_grouped));
  }
  {
    auto bad_rows = desc;
    bad_rows.mask_rows = 0;
    EXPECT_FALSE(ShouldBoundGroupedPrefillKeys(bad_rows));
  }
  {
    auto bad_seq = desc;
    bad_seq.seq = 0;
    EXPECT_FALSE(ShouldBoundGroupedPrefillKeys(bad_seq));
  }
}

TEST(GroupedPrefillAttentionTest, BoundedPositionsFullAndPartialChunks) {
  // Full chunk at context start, mid-context, and exact 64k capacity.
  EXPECT_EQ(ComputeBoundedPrefillPositions({0, 1024, 1024, 1024, 0, 0, 0},
                                           /*mask_rows=*/1024, /*seq=*/65536),
            std::vector<int32_t>(1024, 1023));
  EXPECT_EQ(ComputeBoundedPrefillPositions({32768, 33792, 33792, 1024, 0, 0, 0},
                                           /*mask_rows=*/1024, /*seq=*/65536),
            std::vector<int32_t>(1024, 33791));
  EXPECT_EQ(ComputeBoundedPrefillPositions({64512, 65536, 65536, 1024, 0, 0, 0},
                                           /*mask_rows=*/1024, /*seq=*/65536),
            std::vector<int32_t>(1024, 65535));

  // Partial chunk: active rows get active - 1, padded rows get -1.
  {
    const auto pos = ComputeBoundedPrefillPositions(
        {4096, 4296, 4296, 200, 0, 0, 0}, /*mask_rows=*/1024, /*seq=*/65536);
    ASSERT_EQ(pos.size(), 1024u);
    for (int32_t t = 0; t < 200; ++t) {
      EXPECT_EQ(pos[t], 4295) << "t=" << t;
    }
    for (int32_t t = 200; t < 1024; ++t) {
      EXPECT_EQ(pos[t], -1) << "t=" << t;
    }
  }
  // Single valid token in a 128-row chunk.
  {
    const auto pos = ComputeBoundedPrefillPositions(
        {0, 1, 1, 1, 0, 0, 0}, /*mask_rows=*/128, /*seq=*/32768);
    ASSERT_EQ(pos.size(), 128u);
    EXPECT_EQ(pos[0], 0);
    for (int32_t t = 1; t < 128; ++t) {
      EXPECT_EQ(pos[t], -1) << "t=" << t;
    }
  }
  // Valid count greater than mask_rows leaves every row active.
  EXPECT_EQ(ComputeBoundedPrefillPositions({0, 2048, 2048, 2048, 0, 0, 0},
                                           /*mask_rows=*/1024, /*seq=*/8192),
            std::vector<int32_t>(1024, 2047));
  // Broadcast mask (mask_rows == 1) always receives bound_pos.
  EXPECT_EQ(ComputeBoundedPrefillPositions({100, 120, 120, 20, 0, 0, 0},
                                           /*mask_rows=*/1, /*seq=*/4096),
            std::vector<int32_t>({119}));
}

TEST(GroupedPrefillAttentionTest, BoundedPositionsFallbackCases) {
  constexpr int32_t kRows = 64;
  constexpr int32_t kSeq = 4096;
  const std::vector<int32_t> all_seq(kRows, kSeq - 1);

  // Zero / negative / out-of-range active count falls back to full capacity
  // and disables padding skips.
  EXPECT_EQ(ComputeBoundedPrefillPositions({0, 0, 0, 0, 0, 0, 0}, kRows, kSeq),
            all_seq);
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({0, 10, -5, 10, 0, 0, 0}, kRows, kSeq),
      all_seq);
  EXPECT_EQ(ComputeBoundedPrefillPositions({4000, kSeq + 1, kSeq + 1, 0, 0, 0,
                                            0},
                                           kRows, kSeq),
            all_seq);
  EXPECT_EQ(ComputeBoundedPrefillPositions(
                {std::numeric_limits<int32_t>::min(),
                 std::numeric_limits<int32_t>::max(),
                 std::numeric_limits<int32_t>::max(), 0, 0, 0, 0},
                kRows, kSeq),
            all_seq);

  // Valid params[2] with missing or inconsistent params[0]/params[1] keeps the
  // key bound `active - 1` but disables the `-1` padding skip.
  const std::vector<int32_t> all_499(kRows, 499);
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({0, 0, 500, 0, 0, 0, 0}, kRows, kSeq),
      all_499);
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({-1, 500, 500, 0, 0, 0, 0}, kRows, kSeq),
      all_499);
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({-5, 10, 10, 0, 0, 0, 0}, kRows, kSeq),
      std::vector<int32_t>(kRows, 9));
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({500, 500, 500, 0, 0, 0, 0}, kRows, kSeq),
      all_499);
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({600, 500, 500, 0, 0, 0, 0}, kRows, kSeq),
      all_499);
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({100, 120, 500, 0, 0, 0, 0}, kRows, kSeq),
      all_499);
  EXPECT_EQ(
      ComputeBoundedPrefillPositions({100, 200, 500, 0, 0, 0, 0}, kRows, kSeq),
      all_499);
  EXPECT_EQ(ComputeBoundedPrefillPositions(
                {std::numeric_limits<int32_t>::min(), 500, 500, 0, 0, 0, 0},
                kRows, kSeq),
            all_499);

  // Non-positive dimensions return empty.
  EXPECT_TRUE(
      ComputeBoundedPrefillPositions({0, 10, 10, 10, 0, 0, 0}, 0, kSeq)
          .empty());
  EXPECT_TRUE(
      ComputeBoundedPrefillPositions({0, 10, 10, 10, 0, 0, 0}, kRows, 0)
          .empty());
}

TEST(GroupedPrefillAttentionTest, ShouldUseBoundsMaskInputPredicates) {
  BoundsMaskInputDesc base;
  base.enabled = true;
  base.is_bool = true;
  base.is_excluded = false;
  base.rank = 4;
  base.dims = {1, 1, 1024, 65536};
  base.live_prefill_bias_consumers = 4;
  base.other_live_consumers = 0;

  EXPECT_TRUE(ShouldUseBoundsMaskInput(base));

  // Exact 4 MiB boundary (128 x 32768) and long-context mask (1024 x 737280).
  {
    auto exact_min = base;
    exact_min.dims = {1, 1, 128, 32768};
    EXPECT_TRUE(ShouldUseBoundsMaskInput(exact_min));
  }
  {
    auto long_ctx = base;
    long_ctx.dims = {1, 1, 1024, 737280};
    EXPECT_TRUE(ShouldUseBoundsMaskInput(long_ctx));
  }

  // Disabled or non-bool or excluded or wrong rank / outer dims.
  {
    auto disabled = base;
    disabled.enabled = false;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(disabled));
  }
  {
    auto non_bool = base;
    non_bool.is_bool = false;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(non_bool));
  }
  {
    auto excluded = base;
    excluded.is_excluded = true;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(excluded));
  }
  {
    auto bad_rank = base;
    bad_rank.rank = 2;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(bad_rank));
  }
  {
    auto bad_batch = base;
    bad_batch.dims[0] = 2;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(bad_batch));
  }
  {
    auto bad_heads = base;
    bad_heads.dims[1] = 2;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(bad_heads));
  }

  // Decode masks (rows == 1), sliding-window local masks (cols < 4096 or
  // < 4 MiB), and mixed/zero consumers stay untouched.
  {
    auto decode_mask = base;
    decode_mask.dims = {1, 1, 1, 4194304};
    EXPECT_FALSE(ShouldUseBoundsMaskInput(decode_mask));
  }
  {
    auto local_mask = base;
    local_mask.dims = {1, 1, 1024, 3072};
    EXPECT_FALSE(ShouldUseBoundsMaskInput(local_mask));
  }
  {
    auto narrow_cols = base;
    narrow_cols.dims = {1, 1, 2048, 2048};
    EXPECT_FALSE(ShouldUseBoundsMaskInput(narrow_cols));
  }
  {
    auto under_bytes = base;
    under_bytes.dims = {1, 1, 512, 4096};
    EXPECT_FALSE(ShouldUseBoundsMaskInput(under_bytes));
  }
  {
    auto no_consumers = base;
    no_consumers.live_prefill_bias_consumers = 0;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(no_consumers));
  }
  {
    auto mixed_consumers = base;
    mixed_consumers.other_live_consumers = 1;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(mixed_consumers));
  }

  // Rejects rows == INT32_MAX (rows + 1 would overflow int32) and huge cols.
  {
    auto overflow_rows = base;
    overflow_rows.dims[2] = std::numeric_limits<int32_t>::max();
    EXPECT_FALSE(ShouldUseBoundsMaskInput(overflow_rows));
  }
  {
    auto overflow_cols = base;
    overflow_cols.dims[3] =
        static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    EXPECT_FALSE(ShouldUseBoundsMaskInput(overflow_cols));
  }
}

}  // namespace
}  // namespace litert::nvidia
