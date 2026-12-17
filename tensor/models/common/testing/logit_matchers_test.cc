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

#include "tensor/models/common/testing/logit_matchers.h"

#include <limits>
#include <vector>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

namespace litert::tensor::models::common::testing {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

TEST(CompareAllCloseTest, CountsElementsOutsideTheTolerance) {
  const std::vector<float> expected = {1.0f, -2.0f, 100.0f};
  // 1e-3 over atol on [0]; within rtol * 100 on [2].
  const std::vector<float> actual = {1.0011f, -2.0f, 100.009f};
  const AllCloseReport report =
      CompareAllClose(actual, expected, {.atol = 1e-4f, .rtol = 1e-4f});
  EXPECT_EQ(report.num_bad, 1u);
  EXPECT_EQ(report.worst, 0u);
  EXPECT_FLOAT_EQ(report.max_expected, 100.0f);
  EXPECT_NEAR(report.max_err, 0.009f, 1e-4f);
}

TEST(CompareAllCloseTest, NaNFailsAndIsTheWorstOffender) {
  const std::vector<float> expected = {1.0f, 2.0f, 3.0f};
  const std::vector<float> actual = {1.5f, kNaN, 3.0f};
  const AllCloseReport report =
      CompareAllClose(actual, expected, {.atol = 1e-4f, .rtol = 1e-4f});
  EXPECT_EQ(report.num_bad, 2u);
  EXPECT_EQ(report.worst, 1u);
}

TEST(CompareAllCloseTest, ComparesThePrefixOfMismatchedLengths) {
  const std::vector<float> expected = {1.0f, 2.0f, 3.0f};
  const std::vector<float> actual = {1.0f, 2.0f};
  const AllCloseReport report =
      CompareAllClose(actual, expected, {.atol = 1e-4f, .rtol = 1e-4f});
  EXPECT_EQ(report.num_bad, 0u);
  EXPECT_FLOAT_EQ(report.max_expected, 2.0f);
}

TEST(ExpectAllCloseTest, PassesWithinToleranceAndFailsOutside) {
  const std::vector<float> expected = {1.0f, 2.0f};
  ExpectAllClose({1.00005f, 2.0f}, expected, /*atol=*/1e-4f, /*rtol=*/0.0f);
  EXPECT_NONFATAL_FAILURE(ExpectAllClose({1.01f, 2.0f}, expected,
                                         /*atol=*/1e-4f, /*rtol=*/0.0f, "unit"),
                          "unit: 1 of 2 values differ");
  EXPECT_FATAL_FAILURE(
      ExpectAllClose({1.0f}, {1.0f, 2.0f}, /*atol=*/1e-4f, /*rtol=*/0.0f), "");
}

}  // namespace
}  // namespace litert::tensor::models::common::testing
