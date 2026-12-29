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

// Hand-worked examples use small dimensions in the scalar references. The
// launch policy tests below them exercise the actual supported shapes.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/dsa_attention.h"
#include "litert/vendors/nvidia/trtllm/dsa_reference.h"

namespace {

namespace ref = litert::nvidia::dsa_reference;
using litert::nvidia::dsa_internal::PackKey;
using IndexerParams = LiteRtNvidiaDsaIndexerParams;
using AttentionParams = LiteRtNvidiaDsaAttentionParams;

constexpr int kF32 = kLiteRtNvidiaDsaFloat32;
constexpr int kF16 = kLiteRtNvidiaDsaFloat16;
constexpr int kBf16 = kLiteRtNvidiaDsaBFloat16;
constexpr int kI8 = kLiteRtNvidiaDsaInt8Rows;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

TEST(DsaCacheTest, FloatPreservesNonfiniteAndLargeValues) {
  const float values[] = {kNan, kInf, -kInf, 70000, -70000, -0.0f};
  float row[6] = {};
  ref::StoreRow(kF32, 6, values, row);

  EXPECT_TRUE(std::isnan(row[0]));
  EXPECT_EQ(row[1], kInf);
  EXPECT_EQ(row[2], -kInf);
  EXPECT_EQ(row[3], 70000);
  EXPECT_EQ(row[4], -70000);
  EXPECT_TRUE(std::signbit(row[5]));
}

TEST(DsaCacheTest, HalfCanonicalizesNanSaturatesAndRoundsTiesToEven) {
  const float values[] = {-kNan, kInf, -kInf, 70000, -70000, 65500, -65500,
                          -0.0f, 1 + 0x1p-11f, 1 + 0x3p-11f, 0x1p-25f,
                          0x1p-24f};
  std::array<uint16_t, 12> row = {};
  ref::StoreRow(kF16, 12, values, row.data());

  const std::array<uint16_t, 12> expected = {
      0x7e00, 0x7bff, 0xfbff, 0x7bff, 0xfbff, 0x7bff,
      0xfbff, 0x8000, 0x3c00, 0x3c02, 0,      1};
  EXPECT_EQ(row, expected);
  EXPECT_EQ(ref::Load(kF16, 12, row.data(), 2), -65504);
  EXPECT_EQ(ref::Load(kF16, 12, row.data(), 11), 0x1p-24f);
}

TEST(DsaCacheTest, Int8SanitizesBeforeMeasuringThePeak) {
  const float values[] = {kNan, kInf, -kInf, 70000, -70000, 65500, -65500, 0};
  std::array<uint8_t, 12> row = {};
  ref::StoreRow(kI8, 8, values, row.data());

  // +/-127 as bytes, then the FP32 encoding of 65500/127, little-endian.
  const std::array<uint8_t, 12> expected = {
      0, 127, 129, 127, 129, 127, 129, 0, 0xe0, 0xef, 0x00, 0x44};
  EXPECT_EQ(row, expected);
  EXPECT_FLOAT_EQ(ref::Load(kI8, 8, row.data(), 2), -65500.0f);
}

TEST(DsaCacheTest, Int8RoundsHalfWayCodesToEven) {
  const float values[] = {0.5f, 1.5f, 2.5f, 3.5f, -0.5f, -1.5f, -2.5f, -127};
  std::array<uint8_t, 12> row = {};
  ref::StoreRow(kI8, 8, values, row.data());

  // The last element sets scale = 1.
  const std::array<uint8_t, 12> expected = {
      0, 2, 2, 4, 0, 254, 254, 129, 0x00, 0x00, 0x80, 0x3f};
  EXPECT_EQ(row, expected);
}

TEST(DsaCacheTest, ZeroAndTinyRowsClearBothInt8CodesAndScale) {
  for (float peak : {0.0f, 1e-12f}) {
    const float values[] = {0, peak, -peak, 0};
    std::array<uint8_t, 8> row;
    row.fill(0xff);
    ref::StoreRow(kI8, 4, values, row.data());

    const std::array<uint8_t, 8> zeros = {};
    EXPECT_EQ(row, zeros) << peak;
  }
}

TEST(DsaIndexerTest, DenseRowsWriteAffinePopulationLayerNormAndAscendingIds) {
  const IndexerParams p = {1, 2, 1, 4, 4, 2, 2, kF32, kF32, 3.0f, 1.0f};
  const float keys[] = {1, 1, 3, 3, 7, 7, 7, 7};
  const float weight[] = {2, 4, 6, 8};
  const float bias[] = {5, 6, 7, 8};
  std::array<float, 8> cache = {};
  std::array<int32_t, 4> ids = {};

  // A negative start is zero. Neither row may read the scoring inputs.
  ref::Indexer(p, nullptr, keys, nullptr, nullptr, weight, bias, cache.data(),
               /*start_pos=*/-3, ids.data());

  // Row 0: mean 2, variance 1, inverse stddev 1/2. Row 1: just the bias.
  const std::array<float, 8> normalized = {4, 4, 10, 12, 5, 6, 7, 8};
  const std::array<int32_t, 4> expected = {0, -1, 0, 1};
  EXPECT_EQ(cache, normalized);
  EXPECT_EQ(ids, expected);
}

TEST(DsaIndexerTest, UsesRawProjectionAndRectifiesBeforeHeadWeighting) {
  const IndexerParams p = {1, 1, 2, 2, 2, 4, 2, kF32, kF32, 1e-6f, 0.5f};
  const float q[] = {1, 0, 0, 1};
  const float x[] = {4, 2};
  const float proj[] = {1, 0, 0, -1};
  const float key[] = {1, 1};
  const float weight[] = {1, 1};
  const float bias[] = {4, 1};
  float cache[] = {1, -0.5f, -6, 4, 2, 3, 0, 0};
  std::array<int32_t, 2> ids = {};

  ref::Indexer(p, q, key, x, proj, weight, bias, cache, 3, ids.data());

  // Score = 2 * relu(key[0]) - relu(key[1]). The new key wins immediately.
  const std::vector<double> scores = {2, -4, 1, 7};
  EXPECT_EQ(ref::Scores(p, q, x, proj, cache, 3, 0, 0), scores);
  const std::array<int32_t, 2> expected = {3, 0};
  EXPECT_EQ(ids, expected);
}

TEST(DsaIndexerTest, EqualScoresSelectLowestIndicesInOrder) {
  const IndexerParams p = {1, 1, 1, 1, 1, 5, 3, kF32, kF32, 1e-6f, 1};
  const float one = 1;
  const float bias = 3;
  float cache[] = {3, 3, 3, 3, 99};
  std::array<int32_t, 3> ids = {};
  ref::Indexer(p, &one, &one, &one, &one, &one, &bias, cache, 4, ids.data());

  const std::array<int32_t, 3> expected = {0, 1, 2};
  EXPECT_EQ(ids, expected);
  EXPECT_EQ(cache[4], 3);
}

TEST(DsaIndexerTest, NanDotProductsRankAfterAllNumbersEvenZero) {
  const IndexerParams p = {1, 1, 1, 1, 1, 5, 4, kF32, kF32, 1e-6f, 1};
  const float one = 1;
  float cache[] = {kNan, -1, 0, kNan, 2};
  std::array<int32_t, 4> ids = {};

  // Past the end of the cache, skip the write and score the full prefix.
  ref::Indexer(p, &one, nullptr, &one, &one, nullptr, nullptr, cache,
               std::numeric_limits<int32_t>::max(), ids.data());

  const std::array<int32_t, 4> expected = {4, 1, 2, 0};
  EXPECT_EQ(ids, expected);
}

TEST(DsaIndexerTest, PackedKeyHasTheReferenceOrderIncludingInvalidSlots) {
  struct Candidate {
    float score;
    int32_t index;
  };
  const Candidate candidates[] = {
      {kInf, 4}, {3, 8},     {3, 1},     {+0.0f, 1}, {-0.0f, 1}, {-0.0f, 0},
      {-1, 2},   {-kInf, 3}, {kNan, 0},  {-kNan, 1}, {kInf, -1}, {kNan, -9}};
  EXPECT_EQ(PackKey(kInf, -1), 0u);
  for (auto [a, i] : candidates) {
    for (auto [b, j] : candidates) {
      EXPECT_EQ(PackKey(a, i) > PackKey(b, j), ref::Better(a, i, b, j))
          << "(" << a << ", " << i << ") and (" << b << ", " << j << ")";
    }
  }
}

TEST(DsaAttentionTest, TwoSelectedKeysGiveTheSoftmaxOfZeroAndOne) {
  const AttentionParams p = {1, 1, 1, 1, 2, 3, 2, kF32, kF32, 0, 0.5f};
  const float q[] = {2, 0};
  float keys[] = {0, 0, 99, 99, 1, 0};
  float values[] = {0, 1, 99, 99, 1, 0};
  const int32_t ids[] = {2, 0};
  double out[2] = {};
  ref::SparseAttention(p, q, keys, values, ids, 2, nullptr, nullptr, out);

  // The unselected middle key would otherwise dominate the softmax.
  EXPECT_NEAR(out[0], 0.73105858, 1e-7);  // e / (1 + e)
  EXPECT_NEAR(out[1], 0.26894142, 1e-7);  // 1 / (1 + e)
}

TEST(DsaAttentionTest, ReadingNarrowCachesMatchesWideningToFloat) {
  AttentionParams p = {1, 1, 1, 1, 2, 3, 2, kF32, kF32, 0, 0.5f};
  const float q[] = {1, -2};
  const int32_t ids[] = {2, 0};
  // These values are exactly representable in both FP16 and BF16. The
  // skipped middle row distinguishes the two cache strides.
  float keys[] = {1.5f, -0.5f, 10, 0, 1, 0.25f};
  float values[] = {-4, 1, 10, 10, 0.5f, -2};
  double wide[2];
  ref::SparseAttention(p, q, keys, values, ids, 2, nullptr, nullptr, wide);
  for (int type : {kF16, kBf16}) {
    SCOPED_TRACE(type);
    uint16_t k[6], v[6];
    ref::StoreRow(type, 6, keys, k);
    ref::StoreRow(type, 6, values, v);
    p.cache_type = type;
    double direct[2];
    ref::SparseAttention(p, q, k, v, ids, 2, nullptr, nullptr, direct);
    EXPECT_EQ(ref::Read<uint64_t>(direct), ref::Read<uint64_t>(wide));
    EXPECT_EQ(ref::Read<uint64_t>(direct + 1), ref::Read<uint64_t>(wide + 1));
  }
}

TEST(DsaAttentionTest, DenseOverrideIncludesCurrentWriteAndGroupsQueryHeads) {
  const AttentionParams p = {1, 2, 4, 2, 1, 2, 2, kF32, kI8, 1, 1};
  const float q[8] = {};
  const float k_new[] = {127, -254, 127, -254};
  const float v_new[] = {127, 254, -127, 508};
  uint8_t keys[4 * (1 + 4)] = {};
  uint8_t values[4 * (1 + 4)] = {};
  const int32_t ids[] = {1, 1, -1, -1};
  std::array<double, 8> out = {};
  ref::SparseAttention(p, q, keys, values, ids, 0, k_new, v_new, out.data());

  // Both rows are dense despite the supplied slots. The second row averages
  // the two values of each KV head with independent per-row scales.
  const std::array<double, 8> expected = {127, 127, 254, 254, 0, 0, 381, 381};
  EXPECT_EQ(out, expected);
  EXPECT_EQ(ref::Load(kI8, 1, keys + 10, 0), -254);
}

TEST(DsaAttentionTest, SkipsInvalidAndFutureSlotsButCountsRepeats) {
  const AttentionParams p = {1, 2, 1, 1, 1, 9, 6, kF32, kF32, 0, 1};
  const float q[2] = {};
  float keys[9] = {};
  float values[] = {40, 1, 4, 0, 0, 0, 0, 20, 30};
  const int32_t ids[] = {-1, 9, 7, 2, 2, 1, 8, 9, -1, -3, 8, 8};
  double out[] = {-1, -1};
  ref::SparseAttention(p, q, keys, values, ids, 6, nullptr, nullptr, out);

  EXPECT_EQ(out[0], 3);  // (4 + 4 + 1) / 3
  EXPECT_EQ(out[1], 0);  // No valid slots, even after advancing a token.
}

TEST(DsaLaunchPolicyTest, SplitCountsAtBothEndsOfEachRange) {
  struct Case {
    int rows, indexer, attention;
  };
  const Case cases[] = {{1, 32, 16}, {2, 16, 8}, {3, 8, 4}, {4, 8, 4},
                        {5, 4, 2},   {8, 4, 2},  {9, 2, 1}, {16, 2, 1},
                        {17, 1, 1},  {1024, 1, 1}};
  for (auto [rows, indexer, attention] : cases) {
    EXPECT_EQ(LiteRtNvidiaDsaIndexerSplits(rows), indexer) << rows;
    EXPECT_EQ(LiteRtNvidiaDsaAttentionSplits(rows), attention) << rows;
  }
}

TEST(DsaLaunchPolicyTest, IndexerWorkspaceRoundsWeightsBeforeSplitLists) {
  struct Case {
    IndexerParams params;
    size_t bytes;
  };
  // Rows 8 and 9 straddle the 256-byte boundary for the weight buffer.
  const Case cases[] = {
      {{1, 1, 4, 128, 3072, 131072, 2048, kF32, kF16, 1e-6f, 1}, 524544},
      {{2, 8, 4, 64, 4, 128, 16, kF16, kF32, 1e-6f, 1}, 8448},
      {{2, 9, 4, 64, 4, 128, 16, kF16, kF32, 1e-6f, 1}, 8704},
      {{2, 128, 4, 128, 3072, 1 << 24, 2048, kBf16, kI8, 1e-6f, 1}, 1052672},
      {{1, 1024, 8, 256, 65536, 1, 1, kF32, kF16, 1e-6f, 1}, 33024}};
  for (const auto& [p, bytes] : cases) {
    SCOPED_TRACE(p.rows);
    EXPECT_TRUE(LiteRtNvidiaDsaIndexerSupports(&p));
    EXPECT_EQ(LiteRtNvidiaDsaIndexerWorkspaceBytes(&p), bytes);
  }
}

TEST(DsaLaunchPolicyTest, AttentionWorkspaceReservesSixteenSplitsPerBatch) {
  struct Case {
    AttentionParams params;
    size_t bytes;
  };
  const Case cases[] = {
      {{1, 1, 16, 1, 256, 131072, 2048, kF32, kF16, 0, 0.0625f}, 264192},
      {{2, 128, 8, 2, 128, 1 << 24, 4096, kBf16, kI8, 1, 1}, 133120},
      {{1, 1024, 1, 1, 64, 1, 1, kF16, kF32, 0, 1}, 4224},
      {{1, 2, 64, 1, 256, 128, 16, kF32, kF32, 1, 1}, 1056768}};
  for (const auto& [p, bytes] : cases) {
    SCOPED_TRACE(p.rows);
    EXPECT_TRUE(LiteRtNvidiaDsaAttentionSupports(&p));
    EXPECT_EQ(LiteRtNvidiaDsaAttentionWorkspaceBytes(&p), bytes);
  }
}

TEST(DsaLaunchPolicyTest, IndexerRejectsInvalidShapesTypesAndScalars) {
  EXPECT_FALSE(LiteRtNvidiaDsaIndexerSupports(nullptr));
  EXPECT_EQ(LiteRtNvidiaDsaIndexerWorkspaceBytes(nullptr), 0u);
  const IndexerParams valid = {1, 1, 1, 64, 4, 128, 16, kF32, kF16, 1e-6f, 1};
  ASSERT_TRUE(LiteRtNvidiaDsaIndexerSupports(&valid));
  struct Invalid {
    int32_t IndexerParams::*field;
    int32_t value;
  };
  const Invalid cases[] = {
      {&IndexerParams::batch, 0},         {&IndexerParams::rows, 0},
      {&IndexerParams::index_heads, 0},   {&IndexerParams::index_heads, 9},
      {&IndexerParams::index_dim, 96},    {&IndexerParams::model_dim, 0},
      {&IndexerParams::model_dim, 6},     {&IndexerParams::model_dim, 65540},
      {&IndexerParams::cache_len, 0},
      {&IndexerParams::cache_len, (1 << 24) + 1},
      {&IndexerParams::topk, 0},          {&IndexerParams::topk, 2049},
      {&IndexerParams::act_type, kI8},    {&IndexerParams::cache_type, kBf16},
      {&IndexerParams::cache_type, 4}};
  for (size_t i = 0; i < std::size(cases); ++i) {
    SCOPED_TRACE(i);
    IndexerParams p = valid;
    p.*cases[i].field = cases[i].value;
    EXPECT_FALSE(LiteRtNvidiaDsaIndexerSupports(&p));
    EXPECT_EQ(LiteRtNvidiaDsaIndexerWorkspaceBytes(&p), 0u);
  }
  IndexerParams p = valid;
  p.norm_eps = -1;
  EXPECT_FALSE(LiteRtNvidiaDsaIndexerSupports(&p));
  p = valid;
  p.weight_scale = kNan;
  EXPECT_FALSE(LiteRtNvidiaDsaIndexerSupports(&p));
}

TEST(DsaLaunchPolicyTest, Bfloat16CacheOnlySupportsReadOnlyAttention) {
  AttentionParams p = {1, 1, 8, 2, 256, 128, 16, kF32, kBf16, 0, 1};
  EXPECT_TRUE(LiteRtNvidiaDsaAttentionSupports(&p));
  p.write = 1;
  EXPECT_FALSE(LiteRtNvidiaDsaAttentionSupports(&p));
  EXPECT_EQ(LiteRtNvidiaDsaAttentionWorkspaceBytes(&p), 0u);
}

TEST(DsaLaunchPolicyTest, AttentionRejectsInvalidGroupsShapesTypesAndScale) {
  EXPECT_FALSE(LiteRtNvidiaDsaAttentionSupports(nullptr));
  EXPECT_EQ(LiteRtNvidiaDsaAttentionWorkspaceBytes(nullptr), 0u);
  const AttentionParams valid = {1, 1, 8, 2, 256, 128, 16, kF32, kF16, 0, 1};
  ASSERT_TRUE(LiteRtNvidiaDsaAttentionSupports(&valid));
  struct Invalid {
    int32_t AttentionParams::*field;
    int32_t value;
  };
  const Invalid cases[] = {
      {&AttentionParams::batch, 0},        {&AttentionParams::rows, 0},
      {&AttentionParams::q_heads, 0},      {&AttentionParams::kv_heads, 0},
      {&AttentionParams::q_heads, 7},      {&AttentionParams::q_heads, 130},
      {&AttentionParams::head_dim, 96},    {&AttentionParams::cache_len, 0},
      {&AttentionParams::cache_len, (1 << 24) + 1},
      {&AttentionParams::topk, 0},         {&AttentionParams::topk, 4097},
      {&AttentionParams::act_type, kI8},   {&AttentionParams::cache_type, -1},
      {&AttentionParams::cache_type, 4},   {&AttentionParams::write, 2}};
  for (size_t i = 0; i < std::size(cases); ++i) {
    SCOPED_TRACE(i);
    AttentionParams p = valid;
    p.*cases[i].field = cases[i].value;
    EXPECT_FALSE(LiteRtNvidiaDsaAttentionSupports(&p));
    EXPECT_EQ(LiteRtNvidiaDsaAttentionWorkspaceBytes(&p), 0u);
  }
  AttentionParams p = valid;
  p.scale = kInf;
  EXPECT_FALSE(LiteRtNvidiaDsaAttentionSupports(&p));
}

}  // namespace
