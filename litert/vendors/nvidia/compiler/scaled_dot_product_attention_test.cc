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

#include "litert/vendors/nvidia/compiler/scaled_dot_product_attention.h"

#include <cmath>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

ScaledDotProductAttentionFacts MakeFacts(int64_t batch, int64_t q_tokens,
                                         int64_t kv_tokens, int64_t q_heads,
                                         int64_t kv_heads, int64_t depth) {
  ScaledDotProductAttentionFacts facts;
  facts.num_inputs = 3;
  facts.num_outputs = 1;
  facts.q_float = true;
  facts.k_float = true;
  facts.v_float = true;
  facts.out_float = true;
  facts.q_dims = {batch, q_tokens, q_heads, depth};
  facts.k_dims = {batch, kv_tokens, kv_heads, depth};
  facts.v_dims = {batch, kv_tokens, kv_heads, depth};
  facts.out_dims = {batch, q_tokens, q_heads, depth};
  facts.has_scale = true;
  facts.scale = 1.0f / std::sqrt(static_cast<float>(depth));
  facts.has_unsupported_attrs = false;
  return facts;
}

TEST(ScaledDotProductAttentionTest, AcceptsBatchedMhaAndGqaShapes) {
  // Multi-batch MHA (e.g. windowed spatial attention).
  const ScaledDotProductAttentionMatch windowed =
      MatchScaledDotProductAttention(MakeFacts(4, 256, 256, 8, 8, 96));
  EXPECT_TRUE(windowed.matched);
  EXPECT_EQ(windowed.batch, 4);
  EXPECT_EQ(windowed.q_tokens, 256);
  EXPECT_EQ(windowed.kv_tokens, 256);
  EXPECT_EQ(windowed.q_heads, 8);
  EXPECT_EQ(windowed.kv_heads, 8);
  EXPECT_EQ(windowed.group, 1);
  EXPECT_EQ(windowed.depth, 96);
  EXPECT_EQ(windowed.merged_kv_heads, 32);
  EXPECT_EQ(windowed.merged_q_rows, 256);
  EXPECT_GT(windowed.scale, 0.0f);

  // Single-batch full-sequence MHA.
  const ScaledDotProductAttentionMatch global =
      MatchScaledDotProductAttention(MakeFacts(1, 512, 512, 8, 8, 96));
  EXPECT_TRUE(global.matched);
  EXPECT_EQ(global.merged_kv_heads, 8);
  EXPECT_EQ(global.merged_q_rows, 512);

  // Cross-attention GQA (T != S, N_q = 4 * N_kv).
  const ScaledDotProductAttentionMatch gqa =
      MatchScaledDotProductAttention(MakeFacts(2, 64, 128, 12, 3, 64));
  EXPECT_TRUE(gqa.matched);
  EXPECT_EQ(gqa.group, 4);
  EXPECT_EQ(gqa.merged_kv_heads, 6);
  EXPECT_EQ(gqa.merged_q_rows, 256);

  // Boundary head depths: 8 and 512.
  EXPECT_TRUE(
      MatchScaledDotProductAttention(MakeFacts(1, 16, 16, 2, 2, 8)).matched);
  EXPECT_TRUE(
      MatchScaledDotProductAttention(MakeFacts(1, 16, 16, 2, 2, 512)).matched);
}

TEST(ScaledDotProductAttentionTest, RejectsMaskedAndWrongArityComposites) {
  // 4-input masked form must stay rejected.
  ScaledDotProductAttentionFacts masked = MakeFacts(1, 64, 64, 4, 4, 64);
  masked.num_inputs = 4;
  EXPECT_FALSE(MatchScaledDotProductAttention(masked).matched);

  ScaledDotProductAttentionFacts two_in = MakeFacts(1, 64, 64, 4, 4, 64);
  two_in.num_inputs = 2;
  EXPECT_FALSE(MatchScaledDotProductAttention(two_in).matched);

  ScaledDotProductAttentionFacts two_out = MakeFacts(1, 64, 64, 4, 4, 64);
  two_out.num_outputs = 2;
  EXPECT_FALSE(MatchScaledDotProductAttention(two_out).matched);
}

TEST(ScaledDotProductAttentionTest, RejectsUnsupportedAttrsAndBadScales) {
  ScaledDotProductAttentionFacts extra = MakeFacts(1, 64, 64, 4, 4, 64);
  extra.has_unsupported_attrs = true;
  EXPECT_FALSE(MatchScaledDotProductAttention(extra).matched);

  ScaledDotProductAttentionFacts no_scale = MakeFacts(1, 64, 64, 4, 4, 64);
  no_scale.has_scale = false;
  EXPECT_FALSE(MatchScaledDotProductAttention(no_scale).matched);

  for (const float bad_scale :
       {0.0f, -0.1f, std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()}) {
    ScaledDotProductAttentionFacts f = MakeFacts(1, 64, 64, 4, 4, 64);
    f.scale = bad_scale;
    EXPECT_FALSE(MatchScaledDotProductAttention(f).matched);
  }
}

TEST(ScaledDotProductAttentionTest, RejectsNonFloatBadRanksAndMismatchedShapes) {
  for (int i = 0; i < 4; ++i) {
    ScaledDotProductAttentionFacts f = MakeFacts(1, 32, 32, 4, 4, 64);
    if (i == 0) f.q_float = false;
    if (i == 1) f.k_float = false;
    if (i == 2) f.v_float = false;
    if (i == 3) f.out_float = false;
    EXPECT_FALSE(MatchScaledDotProductAttention(f).matched) << i;
  }

  ScaledDotProductAttentionFacts rank3 = MakeFacts(1, 32, 32, 4, 4, 64);
  rank3.q_dims = {32, 4, 64};
  EXPECT_FALSE(MatchScaledDotProductAttention(rank3).matched);

  ScaledDotProductAttentionFacts batch_mismatch =
      MakeFacts(2, 32, 32, 4, 4, 64);
  batch_mismatch.k_dims[0] = 1;
  batch_mismatch.v_dims[0] = 1;
  EXPECT_FALSE(MatchScaledDotProductAttention(batch_mismatch).matched);

  ScaledDotProductAttentionFacts v_mismatch = MakeFacts(1, 32, 32, 4, 4, 64);
  v_mismatch.v_dims[1] = 16;
  EXPECT_FALSE(MatchScaledDotProductAttention(v_mismatch).matched);

  ScaledDotProductAttentionFacts out_mismatch = MakeFacts(1, 32, 32, 4, 4, 64);
  out_mismatch.out_dims[2] = 2;
  EXPECT_FALSE(MatchScaledDotProductAttention(out_mismatch).matched);

  // Non-divisible GQA heads and q_heads < kv_heads.
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 32, 32, 6, 4, 64)).matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 32, 32, 2, 4, 64)).matched);

  // Zero and negative dims.
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(0, 32, 32, 4, 4, 64)).matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 0, 32, 4, 4, 64)).matched);
}

TEST(ScaledDotProductAttentionTest, RejectsUnsupportedDepthAndGridBounds) {
  // Depth < 8, > 512, or not a multiple of 8.
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 32, 32, 4, 4, 4)).matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 32, 32, 4, 4, 12)).matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 32, 32, 4, 4, 92)).matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 32, 32, 4, 4, 520)).matched);

  // Key sequence past kernel cap (2^22).
  EXPECT_TRUE(MatchScaledDotProductAttention(
                  MakeFacts(1, 16, kSdpaMaxKeys, 1, 1, 64))
                  .matched);
  EXPECT_FALSE(MatchScaledDotProductAttention(
                   MakeFacts(1, 16, kSdpaMaxKeys + 1, 1, 1, 64))
                   .matched);

  // gridDim.y = batch * kv_heads > 65535.
  EXPECT_TRUE(MatchScaledDotProductAttention(
                  MakeFacts(1, 16, 16, kSdpaMaxGridDim, kSdpaMaxGridDim, 64))
                  .matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(
          MakeFacts(1, 16, 16, kSdpaMaxGridDim + 1, kSdpaMaxGridDim + 1, 64))
          .matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(256, 16, 16, 256, 256, 64))
          .matched);

  // gridDim.z = ceil(group * q_tokens / 16) > 65535.
  constexpr int64_t kMaxRows = kSdpaMaxGridDim * kSdpaRowBlock;
  EXPECT_TRUE(
      MatchScaledDotProductAttention(MakeFacts(1, kMaxRows, 16, 1, 1, 64))
          .matched);
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, kMaxRows + 1, 16, 1, 1, 64))
          .matched);

  // Total query rows (merged_kv_heads * merged_q_rows) overflowing int32_t.
  EXPECT_FALSE(
      MatchScaledDotProductAttention(MakeFacts(1, 65536, 16, 32768, 32768, 64))
          .matched);
}

}  // namespace
}  // namespace litert::nvidia
