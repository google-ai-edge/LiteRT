/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/gpu_logits.h"

#include <cstddef>
#include <limits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tensor/models/common/decoder_forward_pass.h"

namespace litert::tensor::models::common {
namespace {

using ::testing::ElementsAre;
using ::testing::Optional;

// Logits of 2 rows x 6 channels; row r, channel c holds 10 * r + c, except
// that channel 4 of the last row is the largest value.
constexpr int kRows = 2;
constexpr int kChannels = 6;

float Logit(int r, int c) {
  return r == kRows - 1 && c == 4 ? 100.0f : 10.0f * r + c;
}

std::vector<float> RowMajorLogits() {
  std::vector<float> values;
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kChannels; ++c) values.push_back(Logit(r, c));
  }
  return values;
}

// ML Drift's 4-channel slices: element (r, c) at ((c / 4) * rows + r) * 4 +
// c % 4, with the padding channels of the last slice set to a large value
// that must never be read.
std::vector<float> ChannelSliceLogits() {
  const int slices = (kChannels + 3) / 4;
  std::vector<float> values(static_cast<size_t>(slices) * kRows * 4, 1e9f);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kChannels; ++c) {
      values[((c / 4) * kRows + r) * 4 + c % 4] = Logit(r, c);
    }
  }
  return values;
}

class GpuLogitsTest : public ::testing::TestWithParam<GpuLogitsLayout> {
 protected:
  std::vector<float> Logits() const {
    return GetParam() == GpuLogitsLayout::kRowMajor ? RowMajorLogits()
                                                    : ChannelSliceLogits();
  }
};

TEST_P(GpuLogitsTest, ReturnsEveryRowRowMajor) {
  const std::vector<float> src = Logits();
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GetParam(), kRows, kChannels,
                  /*last_token_logits_only=*/false,
                  /*sample_argmax_only=*/false, &outputs);
  EXPECT_EQ(outputs.logits, RowMajorLogits());
  EXPECT_FALSE(outputs.sampled_token.has_value());
}

TEST_P(GpuLogitsTest, ReturnsLastRow) {
  const std::vector<float> src = Logits();
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GetParam(), kRows, kChannels,
                  /*last_token_logits_only=*/true,
                  /*sample_argmax_only=*/false, &outputs);
  EXPECT_THAT(outputs.logits, ElementsAre(10, 11, 12, 13, 100, 15));
}

TEST_P(GpuLogitsTest, ReturnsArgMaxOfLastRow) {
  const std::vector<float> src = Logits();
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GetParam(), kRows, kChannels,
                  /*last_token_logits_only=*/true,
                  /*sample_argmax_only=*/true, &outputs);
  EXPECT_THAT(outputs.sampled_token, Optional(4));
  EXPECT_TRUE(outputs.sampled_tokens.empty());
  EXPECT_TRUE(outputs.logits.empty());
}

TEST_P(GpuLogitsTest, ReturnsArgMaxPerRowWhenNotLastTokenOnly) {
  const std::vector<float> src = Logits();
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GetParam(), kRows, kChannels,
                  /*last_token_logits_only=*/false,
                  /*sample_argmax_only=*/true, &outputs);
  EXPECT_THAT(outputs.sampled_tokens, ElementsAre(5, 4));
  EXPECT_THAT(outputs.sampled_token, Optional(4));
  EXPECT_TRUE(outputs.logits.empty());
}

INSTANTIATE_TEST_SUITE_P(Layouts, GpuLogitsTest,
                         ::testing::Values(GpuLogitsLayout::kRowMajor,
                                           GpuLogitsLayout::kChannelSlices));

TEST(GpuLogitsSingleRowTest, ChannelSlicesOfOneRowAreRowMajor) {
  const std::vector<float> src = {3, 1, 4, 1, 5, 9, 2, 6};
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GpuLogitsLayout::kChannelSlices, /*rows=*/1,
                  /*channels=*/7, /*last_token_logits_only=*/true,
                  /*sample_argmax_only=*/false, &outputs);
  EXPECT_THAT(outputs.logits, ElementsAre(3, 1, 4, 1, 5, 9, 2));
}

TEST(GpuLogitsSingleRowTest, ArgMaxTakesTheFirstIndexOnTies) {
  const std::vector<float> src = {1, 7, 3, 7};
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GpuLogitsLayout::kRowMajor, /*rows=*/1,
                  /*channels=*/4, /*last_token_logits_only=*/false,
                  /*sample_argmax_only=*/true, &outputs);
  EXPECT_THAT(outputs.sampled_token, Optional(1));
  EXPECT_THAT(outputs.sampled_tokens, ElementsAre(1));
}

TEST(GpuLogitsSingleRowTest, MultiRowArgMaxTakesFirstIndexOnTies) {
  const std::vector<float> src = {5, 2, 5, 1, 9, 9};
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GpuLogitsLayout::kRowMajor, /*rows=*/2,
                  /*channels=*/3, /*last_token_logits_only=*/false,
                  /*sample_argmax_only=*/true, &outputs);
  EXPECT_THAT(outputs.sampled_tokens, ElementsAre(0, 1));
  EXPECT_THAT(outputs.sampled_token, Optional(1));
}

TEST(GpuLogitsSingleRowTest, ArgMaxSkipsLeadingNaNAndHandlesAllNaN) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> src = {nan, -5.0f, -2.0f, nan, nan, nan};
  ForwardOutputs outputs;
  SelectGpuLogits(src.data(), GpuLogitsLayout::kRowMajor, /*rows=*/2,
                  /*channels=*/3, /*last_token_logits_only=*/false,
                  /*sample_argmax_only=*/true, &outputs);
  EXPECT_THAT(outputs.sampled_tokens, ElementsAre(2, 0));
  EXPECT_THAT(outputs.sampled_token, Optional(0));
}

}  // namespace
}  // namespace litert::tensor::models::common
