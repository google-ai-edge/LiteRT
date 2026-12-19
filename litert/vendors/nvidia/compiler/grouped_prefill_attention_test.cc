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

#include <cstdint>
#include <optional>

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

}  // namespace
}  // namespace litert::nvidia
