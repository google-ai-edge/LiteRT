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

#include "litert/vendors/nvidia/trtllm/lut_moe_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

namespace litert::nvidia::lut {
namespace {

constexpr int kModel = 64;
constexpr int kHidden = 128;
constexpr size_t kCodes = kModel * kHidden / 2;
constexpr size_t kScales = kModel * kHidden / 32;
constexpr size_t kStride = 2 * (kCodes + kScales);
constexpr float kPoison = std::numeric_limits<float>::quiet_NaN();

LutMoeReference Reference(int rows, int top_k, int experts) {
  return {rows, top_k, experts, kModel, kHidden, /*code_bits=*/4,
          /*block=*/32, /*up_codes=*/0, /*up_scales=*/2 * kCodes,
          /*down_codes=*/kCodes, /*down_scales=*/2 * kCodes + kScales,
          /*relu_square=*/true, /*activation_limit=*/2.0f};
}

TEST(LutMoeHostTest, ReferenceMatchesDoublePrecision) {
  const auto tables =
      MakeLutTables(LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0);
  auto ref = Reference(/*rows=*/1, /*top_k=*/1, /*experts=*/1);
  const float up = 0.5f, down = 0.125f;
  ref.up_tensor_scale = &up;
  ref.down_tensor_scale = &down;
  std::vector<uint8_t> record(kStride);
  std::fill_n(record.data() + ref.up_codes, kCodes, 0x32);    // 1, 1.5
  std::fill_n(record.data() + ref.down_codes, kCodes, 0xa4);  // 2, -1
  for (size_t i = 0; i < kScales; ++i) {
    record[ref.up_scales + i] = 127 + i % 2;    // 1, 2
    record[ref.down_scales + i] = 127 - i % 2;  // 1, 0.5
  }
  const uint8_t* records[] = {record.data()};
  std::vector<float> x(kModel, -0.125f);
  for (int i = 0; i < kModel; i += 2) x[i] = 0.25f;
  const int32_t index = 0;
  const float weight = 0.25f;
  std::vector<float> partial(kModel), output(kModel);

  ref.Pass(tables, x.data(), &index, &weight, records, nullptr, partial.data());
  ref.Combine(&index, nullptr, 0, partial.data(), output.data());

  // Each up block: 16 * (0.25 - 1.5 * 0.125) = 1, so the two blocks
  // after scaling give 1.5. Each down block sums 16 copies of (2 - 1)
  // times the hidden value; the four block scales sum to 3.
  const double clamped = 2.0 * std::tanh(1.5 / 2.0);
  const double expected = clamped * clamped * 16 * 3 * 0.125 * 0.25;
  for (int i = 0; i < kModel; ++i) {
    EXPECT_NEAR(output[i], expected, 1e-5 * expected) << i;
  }
}

TEST(LutMoeHostTest, AnySplitIntoPassesGivesTheSameBits) {
  constexpr int kExperts = 16;
  constexpr int kRows = 9;
  constexpr int kTopK = 4;
  const auto tables =
      MakeLutTables(LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0);
  auto ref = Reference(kRows, kTopK, kExperts);
  std::mt19937 rng(107);
  std::vector<uint8_t> bank(kStride * kExperts);
  std::vector<const uint8_t*> records(kExperts);
  std::vector<float> scale(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    uint8_t* record = bank.data() + e * kStride;
    records[e] = record;
    for (size_t i = 0; i < 2 * kCodes; ++i) record[i] = rng() & 255;
    for (size_t i = 2 * kCodes; i < kStride; ++i) record[i] = 122 + rng() % 4;
    scale[e] = 0.125f + e * 0.01f;
  }
  ref.up_tensor_scale = scale.data();
  ref.down_tensor_scale = scale.data();
  std::vector<float> x(kRows * kModel), weights(kRows * kTopK);
  std::vector<int32_t> ids(weights.size());
  for (float& v : x) v = static_cast<int>(rng() % 31) / 15.0f - 1;
  for (size_t p = 0; p < ids.size(); ++p) {
    ids[p] = (7 * p + 3) % kExperts;
    weights[p] = (1 + rng() % 100) / 100.0f;
  }
  std::vector<float> partial(ids.size() * kModel, kPoison);
  std::vector<float> single(x.size()), split(x.size());
  ref.Pass(tables, x.data(), ids.data(), weights.data(), records.data(),
           nullptr, partial.data());
  ref.Combine(ids.data(), nullptr, 0, partial.data(), single.data());
  ASSERT_TRUE(std::all_of(single.begin(), single.end(),
                          [](float v) { return std::isfinite(v); }));
  ASSERT_TRUE(std::any_of(single.begin(), single.end(),
                          [](float v) { return v != 0; }));

  std::vector<int> order(kExperts);
  std::iota(order.begin(), order.end(), 0);
  for (int trial = 0; trial < 64; ++trial) {
    SCOPED_TRACE(trial);
    std::shuffle(order.begin(), order.end(), rng);
    const bool two_pass = trial % 2 == 0;
    const int width = 1 + rng() % kExperts;
    const int passes = two_pass ? 2 : (kExperts + width - 1) / width;
    std::vector<int32_t> plan(passes * kExperts, -1);
    std::vector<std::vector<const uint8_t*>> slots(passes);
    for (int i = 0; i < kExperts; ++i) {
      const int e = order[i];
      const int t = two_pass ? rng() % 2 : i / width;
      plan[t * kExperts + e] = static_cast<int32_t>(slots[t].size());
      slots[t].push_back(records[e]);
    }
    std::fill(partial.begin(), partial.end(), kPoison);
    for (int t = 0; t < passes; ++t) {
      ref.Pass(tables, x.data(), ids.data(), weights.data(), slots[t].data(),
               plan.data() + t * kExperts, partial.data());
    }
    ref.Combine(ids.data(), plan.data(), passes, partial.data(), split.data());
    EXPECT_EQ(
        std::memcmp(single.data(), split.data(), x.size() * sizeof(float)), 0);
  }
}

TEST(LutMoeHostTest, SkippedExpertsContributeExactZeros) {
  auto ref = Reference(/*rows=*/2, /*top_k=*/3, /*experts=*/3);
  ref.activation_limit = 0;
  const auto tables =
      MakeLutTables(LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0);
  std::vector<uint8_t> record(kStride, 127);
  std::fill_n(record.data(), 2 * kCodes, 0x22);  // Unit weights.
  const uint8_t* records[] = {record.data()};
  const int32_t ids[] = {0, 1, 2, 1, -1, 3};
  const int32_t slots[] = {0, -1, -1};
  const float weights[] = {0.25f, kPoison, kPoison, kPoison, kPoison, kPoison};
  std::vector<float> x(2 * kModel, 1), output(x.size(), kPoison);
  std::vector<float> partial(6 * kModel, kPoison);

  ref.Pass(tables, x.data(), ids, weights, records, slots, partial.data());
  ref.Combine(ids, slots, 1, partial.data(), output.data());

  std::vector<float> expected(2 * kModel, 0.0f);
  std::fill_n(expected.data(), kModel, 131072.0f);  // 0.25 * 128 * 64^2
  EXPECT_EQ(
      std::memcmp(output.data(), expected.data(), x.size() * sizeof(float)), 0);
}

TEST(LutMoeHostTest, ClampedReluSquareLimitZeroIsReluSquare) {
  auto ref = Reference(1, 1, 1);
  for (float limit : {0.0f, -1.0f}) {
    SCOPED_TRACE(limit);
    ref.activation_limit = limit;
    EXPECT_EQ(ref.Activate(-3.25f), 0.0f);
    EXPECT_EQ(ref.Activate(0.0f), 0.0f);
    EXPECT_EQ(ref.Activate(3.25f), 10.5625f);
    EXPECT_EQ(ref.Activate(32.0f), 1024.0f);
  }
}

TEST(LutMoeHostTest, ClampedReluSquareSaturatesAtLimitSquared) {
  auto ref = Reference(1, 1, 1);
  ref.activation_limit = 16.0f;
  EXPECT_EQ(ref.Activate(1e6f), 256.0f);
  EXPECT_EQ(ref.Activate(-1e6f), 0.0f);
}

}  // namespace
}  // namespace litert::nvidia::lut
