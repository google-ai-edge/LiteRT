/* Copyright 2025 Google LLC.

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

#include "tensor/backends/ml_drift/ml_drift_helpers.h"

#include <stdlib.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "tensor/internal/graph.h"

namespace litert::tensor {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::FloatEq;
using ::testing::Optional;

TEST(AdditiveZeroPointsTest, UsesIntegerZeroPoints) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f, 2.0f}, /*zero_points=*/std::vector<int64_t>{3, -1},
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, 2),
              IsOkAndHolds(ElementsAre(FloatEq(-1.5f), FloatEq(2.0f))));
}

TEST(AdditiveZeroPointsTest, UsesFloatZeroPoints) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f, 2.0f},
      /*zero_points=*/graph::ZeroPoints::Float({-0.5f, 1.25f}),
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, 2),
              IsOkAndHolds(ElementsAre(FloatEq(0.25f), FloatEq(-2.5f))));
}

TEST(AdditiveZeroPointsTest, BroadcastsPerTensorScaleAndZeroPoint) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f}, /*zero_points=*/std::vector<int64_t>{4},
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, 3),
              IsOkAndHolds(
                  ElementsAre(FloatEq(-2.0f), FloatEq(-2.0f), FloatEq(-2.0f))));
}

TEST(AdditiveZeroPointsTest, NoZeroPoints) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f, 2.0f}, /*zero_points=*/std::vector<int64_t>{},
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, 2),
              IsOkAndHolds(ElementsAre(FloatEq(0.0f), FloatEq(0.0f))));
}

TEST(AdditiveZeroPointsTest, RejectsNegativeChannelCount) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f}, /*zero_points=*/std::vector<int64_t>{},
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, -1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AdditiveZeroPointsTest, RejectsMismatchedScaleCount) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f, 2.0f}, /*zero_points=*/std::vector<int64_t>{},
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, 3),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AdditiveZeroPointsTest, RejectsMismatchedZeroPointCount) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f, 2.0f, 1.0f},
      /*zero_points=*/std::vector<int64_t>{1, 2},
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, 3),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AdditiveZeroPointsTest, RejectsMismatchedFloatZeroPointCount) {
  const graph::PerChannelAffineQuantization pcq(
      /*scales=*/{0.5f, 2.0f, 1.0f},
      /*zero_points=*/graph::ZeroPoints::Float({0.5f, -0.5f}),
      /*quantized_dimension=*/0);
  EXPECT_THAT(AdditiveZeroPoints(pcq, 3),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoolFromEnvTest, ParsesBooleanValues) {
  constexpr char kName[] = "LRT_BOOL_FROM_ENV_TEST";
  unsetenv(kName);
  EXPECT_EQ(BoolFromEnv(kName), std::nullopt);
  EXPECT_EQ(BoolFromEnv(nullptr), std::nullopt);
  for (const char* value : {"1", "true", "yes"}) {
    setenv(kName, value, /*overwrite=*/1);
    EXPECT_THAT(BoolFromEnv(kName), Optional(true)) << value;
  }
  for (const char* value : {"0", "false", "no"}) {
    setenv(kName, value, /*overwrite=*/1);
    EXPECT_THAT(BoolFromEnv(kName), Optional(false)) << value;
  }
  for (const char* value : {"", "maybe"}) {
    setenv(kName, value, /*overwrite=*/1);
    EXPECT_EQ(BoolFromEnv(kName), std::nullopt) << value;
  }
  unsetenv(kName);
}

// `LRT_ALLOW_8BIT_CONVS` overrides the default either way.
TEST(BoolFromEnvTest, Allow8BitConvsFromEnvOverridesDefault) {
  constexpr char kName[] = "LRT_ALLOW_8BIT_CONVS";
  const char* prior = getenv(kName);
  const std::optional<std::string> prior_value =
      prior != nullptr ? std::optional<std::string>(prior) : std::nullopt;
  unsetenv(kName);
  EXPECT_FALSE(Allow8BitConvsFromEnv());
  EXPECT_TRUE(Allow8BitConvsFromEnv(/*default_value=*/true));
  setenv(kName, "0", /*overwrite=*/1);
  EXPECT_FALSE(Allow8BitConvsFromEnv(/*default_value=*/true));
  setenv(kName, "1", /*overwrite=*/1);
  EXPECT_TRUE(Allow8BitConvsFromEnv(/*default_value=*/false));
  if (prior_value.has_value()) {
    setenv(kName, prior_value->c_str(), /*overwrite=*/1);
  } else {
    unsetenv(kName);
  }
}

TEST(MlDriftBuildContextTest, AddWeightPackStatAccumulatesByKind) {
  MlDriftBuildContext ctx;
  ctx.AddWeightPackStat("fp", absl::Milliseconds(10), 1024);
  ctx.AddWeightPackStat("fp", absl::Milliseconds(25), 2048);
  ctx.AddWeightPackStat("int4", absl::Milliseconds(5), 512);
  ctx.AddWeightPackStat("gpu_convert", absl::Milliseconds(7), 4096,
                        /*count=*/3);

  ASSERT_TRUE(ctx.weight_pack_stats.contains("fp"));
  EXPECT_EQ(ctx.weight_pack_stats.at("fp").count, 2);
  EXPECT_EQ(ctx.weight_pack_stats.at("fp").bytes, 3072u);
  EXPECT_EQ(ctx.weight_pack_stats.at("fp").time, absl::Milliseconds(35));

  ASSERT_TRUE(ctx.weight_pack_stats.contains("int4"));
  EXPECT_EQ(ctx.weight_pack_stats.at("int4").count, 1);
  EXPECT_EQ(ctx.weight_pack_stats.at("int4").bytes, 512u);
  EXPECT_EQ(ctx.weight_pack_stats.at("int4").time, absl::Milliseconds(5));

  ASSERT_TRUE(ctx.weight_pack_stats.contains("gpu_convert"));
  EXPECT_EQ(ctx.weight_pack_stats.at("gpu_convert").count, 3);
  EXPECT_EQ(ctx.weight_pack_stats.at("gpu_convert").bytes, 4096u);
}

TEST(ComputeWeightsSumITest, PackedInt2SumsSignedValuesPerOutputChannel) {
  // 2-bit crumbs 0, 1, 2, 3 encode 0, 1, -2, -1.
  // Byte-aligned rows of 4: [0, 1, -2, -1] and [1, 1, 1, 1].
  const std::vector<uint8_t> aligned = {0b11100100, 0b01010101};
  EXPECT_THAT(ComputePackedInt2WeightsSumI(aligned, ml_drift::OHWI(2, 1, 1, 4)),
              IsOkAndHolds(ElementsAre(-2, 4)));
  // Unaligned rows of 3 packed back to back: [0, 1, -2] and [-1, 1, 1].
  const std::vector<uint8_t> unaligned = {0b11100100, 0b00000101};
  EXPECT_THAT(
      ComputePackedInt2WeightsSumI(unaligned, ml_drift::OHWI(2, 1, 1, 3)),
      IsOkAndHolds(ElementsAre(-1, 1)));
  // Large enough to sum the rows in parallel.
  const std::vector<uint8_t> ones(64 * 8192 / 4, 0b01010101);
  absl::StatusOr<std::vector<int32_t>> parallel_sums =
      ComputePackedInt2WeightsSumI(ones, ml_drift::OHWI(64, 1, 1, 8192));
  ASSERT_THAT(parallel_sums, IsOk());
  EXPECT_THAT(*parallel_sums, Each(8192));

  EXPECT_THAT(ComputePackedInt2WeightsSumI(aligned, ml_drift::OHWI(0, 1, 1, 4)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputePackedInt2WeightsSumI(aligned, ml_drift::OHWI(3, 1, 1, 4)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ComputeWeightsSumITest, Int8SumsSignedValuesPerOutputChannel) {
  const std::vector<int8_t> weights = {1, -2, 3, 4, 5, -6};
  EXPECT_THAT(ComputeInt8WeightsSumI(weights, ml_drift::OHWI(2, 1, 1, 3)),
              IsOkAndHolds(ElementsAre(2, 3)));
  const std::vector<int8_t> large(64 * 8192, -1);
  absl::StatusOr<std::vector<int32_t>> parallel_sums =
      ComputeInt8WeightsSumI(large, ml_drift::OHWI(64, 1, 1, 8192));
  ASSERT_THAT(parallel_sums, IsOk());
  EXPECT_THAT(*parallel_sums, Each(-8192));

  EXPECT_THAT(ComputeInt8WeightsSumI(weights, ml_drift::OHWI(2, 1, 1, -1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ComputeInt8WeightsSumI(weights, ml_drift::OHWI(3, 1, 1, 3)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::tensor
