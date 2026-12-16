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

#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Optional;

// Sets a variable for the duration of a test and restores it.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name); old != nullptr) {
      had_value_ = true;
      old_value_ = old;
    }
    Set(value);
  }
  ~ScopedEnv() { Set(had_value_ ? old_value_.c_str() : nullptr); }

 private:
  void Set(const char* value) {
    if (value == nullptr) {
#ifdef _WIN32
      _putenv_s(name_, "");
#else
      unsetenv(name_);
#endif
    } else {
#ifdef _WIN32
      _putenv_s(name_, value);
#else
      setenv(name_, value, /*overwrite=*/1);
#endif
    }
  }
  const char* name_;
  bool had_value_ = false;
  std::string old_value_;
};

TEST(DiffusionPolicyTest, OnlyTheExactValueIsTheDiffusionPolicy) {
  EXPECT_TRUE(IsDiffusionPartitionPolicy("diffusion"));
  for (const char* other : {"", "all", "safe", "gemma4", "qwen3_5", "compute",
                            "Diffusion", "diffusion ", "diffusion,all"}) {
    EXPECT_FALSE(IsDiffusionPartitionPolicy(other)) << other;
  }
  EXPECT_FALSE(IsDiffusionPartitionPolicy(nullptr));
}

TEST(DiffusionPolicyTest, RequestedReadsThePartitionPolicyVariable) {
  EXPECT_STREQ(kPartitionPolicyEnv, "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY");
  {
    ScopedEnv policy(kPartitionPolicyEnv, nullptr);
    EXPECT_FALSE(DiffusionPolicyRequested());
  }
  {
    ScopedEnv policy(kPartitionPolicyEnv, "all");
    EXPECT_FALSE(DiffusionPolicyRequested());
  }
  {
    ScopedEnv policy(kPartitionPolicyEnv, "diffusion");
    EXPECT_TRUE(DiffusionPolicyRequested());
  }
}

// Every other policy keeps the model file it had: the named variable, else
// the older one.
TEST(DiffusionPolicyTest, OtherPoliciesKeepTheAotSourceModel) {
  for (const char* policy : {static_cast<const char*>(nullptr), "", "all",
                             "safe", "gemma4", "qwen3_5", "compute"}) {
    EXPECT_EQ(AotSourceModelPath(policy, "/m/a.litertlm", "/m/b.litertlm"),
              "/m/a.litertlm");
    EXPECT_EQ(AotSourceModelPath(policy, "/m/a.litertlm", nullptr),
              "/m/a.litertlm");
    EXPECT_EQ(AotSourceModelPath(policy, nullptr, "/m/b.litertlm"),
              "/m/b.litertlm");
    EXPECT_EQ(AotSourceModelPath(policy, "", "/m/b.litertlm"), "/m/b.litertlm");
    EXPECT_THAT(AotSourceModelPath(policy, nullptr, nullptr), IsEmpty());
    EXPECT_THAT(AotSourceModelPath(policy, "", ""), IsEmpty());
  }
}

// The direct AOT lookup keys on the model file and the structure of the
// partitions, so graphs of one file that differ only in their weights would
// share an entry: under the diffusion policy there is no model file.
TEST(DiffusionPolicyTest, DiffusionHasNoAotSourceModel) {
  EXPECT_THAT(AotSourceModelPath("diffusion", "/m/a.litertlm", "/m/b.litertlm"),
              IsEmpty());
  EXPECT_THAT(AotSourceModelPath("diffusion", "/m/a.litertlm", nullptr),
              IsEmpty());
  EXPECT_THAT(AotSourceModelPath("diffusion", nullptr, "/m/b.litertlm"),
              IsEmpty());
  EXPECT_THAT(AotSourceModelPath("diffusion", nullptr, nullptr), IsEmpty());
}

TEST(DiffusionPolicyTest, AotSourceModelOfTheEnvironment) {
  ScopedEnv model(kAotModelPathEnv, "/m/a.litertlm");
  ScopedEnv older(kAotModelPathFallbackEnv, "/m/b.litertlm");
  {
    ScopedEnv policy(kPartitionPolicyEnv, nullptr);
    EXPECT_EQ(AotSourceModelPath(), "/m/a.litertlm");
  }
  {
    ScopedEnv policy(kPartitionPolicyEnv, "all");
    EXPECT_EQ(AotSourceModelPath(), "/m/a.litertlm");
  }
  {
    ScopedEnv policy(kPartitionPolicyEnv, "diffusion");
    EXPECT_THAT(AotSourceModelPath(), IsEmpty());
  }
  {
    ScopedEnv policy(kPartitionPolicyEnv, nullptr);
    ScopedEnv no_model(kAotModelPathEnv, nullptr);
    EXPECT_EQ(AotSourceModelPath(), "/m/b.litertlm");
  }
}

TEST(DiffusionPolicyTest, OnlyDiffusionForbidsSharedWeightPlans) {
  EXPECT_FALSE(SharedWeightPlansAllowed("diffusion"));
  for (const char* policy : {static_cast<const char*>(nullptr), "", "all",
                             "safe", "gemma4", "qwen3_5", "compute"}) {
    EXPECT_TRUE(SharedWeightPlansAllowed(policy));
  }
}

// A static FLOAT32 operand computed at run time, and variations of it.
constexpr int kFloat32 = 1;
constexpr int kFloat16 = 10;
constexpr DiffusionOperand kRuntime = {true, kFloat32, false};
constexpr DiffusionOperand kConstant = {true, kFloat32, true};

TEST(SquaredDifferenceTest, TakenUnderDiffusionForStaticFloats) {
  EXPECT_TRUE(AcceptsSquaredDifference(true, kRuntime, kRuntime, kRuntime));
  // One constant operand: x - mean with a baked mean, in either position.
  EXPECT_TRUE(AcceptsSquaredDifference(true, kRuntime, kConstant, kRuntime));
  EXPECT_TRUE(AcceptsSquaredDifference(true, kConstant, kRuntime, kRuntime));
  // Any one float type.
  const DiffusionOperand half = {true, kFloat16, false};
  EXPECT_TRUE(AcceptsSquaredDifference(true, half, half, half));
}

TEST(SquaredDifferenceTest, DeclinedWithoutTheDiffusionPolicy) {
  EXPECT_FALSE(AcceptsSquaredDifference(false, kRuntime, kRuntime, kRuntime));
  EXPECT_FALSE(AcceptsSquaredDifference(false, kRuntime, kConstant, kRuntime));
}

TEST(SquaredDifferenceTest, DeclinedOutsideTheStaticFloatCase) {
  const DiffusionOperand dynamic_or_integer = {false, kFloat32, false};
  const DiffusionOperand half = {true, kFloat16, false};
  // An operand or the result that is not a static float tensor.
  EXPECT_FALSE(
      AcceptsSquaredDifference(true, dynamic_or_integer, kRuntime, kRuntime));
  EXPECT_FALSE(
      AcceptsSquaredDifference(true, kRuntime, dynamic_or_integer, kRuntime));
  EXPECT_FALSE(
      AcceptsSquaredDifference(true, kRuntime, kRuntime, dynamic_or_integer));
  // Mixed element types, between the operands or against the result.
  EXPECT_FALSE(AcceptsSquaredDifference(true, kRuntime, half, kRuntime));
  EXPECT_FALSE(AcceptsSquaredDifference(true, half, kRuntime, kRuntime));
  EXPECT_FALSE(AcceptsSquaredDifference(true, kRuntime, kRuntime, half));
  // Two constants.
  EXPECT_FALSE(AcceptsSquaredDifference(true, kConstant, kConstant, kRuntime));
}

// The 2x upsampling of an image decoder: [1, 32, 32, 512] -> [1, 64, 64, 512].
NearestResizeFacts Upsample2x() {
  NearestResizeFacts facts;
  facts.static_float = true;
  facts.input_dims = {1, 32, 32, 512};
  facts.output_dims = {1, 64, 64, 512};
  facts.constant_size = true;
  facts.size_height = 64;
  facts.size_width = 64;
  return facts;
}

constexpr NearestResizePlan kAsymmetricFloor = {ResizeCoordinates::kAsymmetric,
                                                ResizeRounding::kFloor};
constexpr NearestResizePlan kHalfPixelHalfUp = {ResizeCoordinates::kHalfPixel,
                                                ResizeRounding::kHalfUp};
constexpr NearestResizePlan kAlignCornersHalfUp = {
    ResizeCoordinates::kAlignCorners, ResizeRounding::kHalfUp};

TEST(NearestResizeTest, OptionsChooseCoordinatesAndRounding) {
  NearestResizeFacts facts = Upsample2x();
  EXPECT_THAT(PlanNearestResize(true, facts), Optional(kAsymmetricFloor));
  facts.half_pixel_centers = true;
  EXPECT_THAT(PlanNearestResize(true, facts), Optional(kHalfPixelHalfUp));
  facts.half_pixel_centers = false;
  facts.align_corners = true;
  EXPECT_THAT(PlanNearestResize(true, facts), Optional(kAlignCornersHalfUp));
  // Both options have no TensorRT equivalent.
  facts.half_pixel_centers = true;
  EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
}

TEST(NearestResizeTest, DeclinedWithoutTheDiffusionPolicy) {
  NearestResizeFacts facts = Upsample2x();
  EXPECT_EQ(PlanNearestResize(false, facts), std::nullopt);
  facts.half_pixel_centers = true;
  EXPECT_EQ(PlanNearestResize(false, facts), std::nullopt);
}

TEST(NearestResizeTest, TakesOtherSizesOfTheSameForm) {
  NearestResizeFacts facts = Upsample2x();
  // Not square, not a whole factor, smaller.
  facts.input_dims = {2, 5, 7, 3};
  facts.output_dims = {2, 8, 3, 3};
  facts.size_height = 8;
  facts.size_width = 3;
  EXPECT_THAT(PlanNearestResize(true, facts), Optional(kAsymmetricFloor));
}

TEST(NearestResizeTest, DeclinedOutsideTheStaticNhwcCase) {
  {
    NearestResizeFacts facts = Upsample2x();
    facts.static_float = false;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
  }
  {
    NearestResizeFacts facts = Upsample2x();
    facts.constant_size = false;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
  }
  {
    // The size operand disagrees with the result's shape.
    NearestResizeFacts facts = Upsample2x();
    facts.size_height = 63;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
    facts.size_height = 64;
    facts.size_width = 128;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
  }
  {
    // Batch or channels change.
    NearestResizeFacts facts = Upsample2x();
    facts.output_dims[0] = 2;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
    facts.output_dims[0] = 1;
    facts.output_dims[3] = 256;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
  }
  {
    // Not rank 4.
    NearestResizeFacts facts = Upsample2x();
    facts.input_dims = {32, 32, 512};
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
    facts = Upsample2x();
    facts.output_dims = {1, 1, 64, 64, 512};
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
  }
  {
    // An empty or unknown dimension.
    NearestResizeFacts facts = Upsample2x();
    facts.input_dims[1] = 0;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
    facts = Upsample2x();
    facts.output_dims[2] = -1;
    facts.size_width = -1;
    EXPECT_EQ(PlanNearestResize(true, facts), std::nullopt);
  }
}

std::vector<int64_t> SourceIndices(const NearestResizePlan& plan,
                                   int64_t in_size, int64_t out_size) {
  std::vector<int64_t> indices;
  for (int64_t out = 0; out < out_size; ++out) {
    indices.push_back(NearestResizeSourceIndex(plan, out, in_size, out_size));
  }
  return indices;
}

// Worked by hand from the formulas of the TFLite kernel.
TEST(NearestResizeTest, SourceIndicesByHand) {
  // 4 -> 8: every mapping doubles each input.
  for (const auto& plan :
       {kAsymmetricFloor, kHalfPixelHalfUp, kAlignCornersHalfUp}) {
    EXPECT_THAT(SourceIndices(plan, 4, 8), ElementsAre(0, 0, 1, 1, 2, 2, 3, 3));
  }
  // 8 -> 4: floor(2 out); floor(2 out + 1); round(out * 7 / 3).
  EXPECT_THAT(SourceIndices(kAsymmetricFloor, 8, 4), ElementsAre(0, 2, 4, 6));
  EXPECT_THAT(SourceIndices(kHalfPixelHalfUp, 8, 4), ElementsAre(1, 3, 5, 7));
  EXPECT_THAT(SourceIndices(kAlignCornersHalfUp, 8, 4),
              ElementsAre(0, 2, 5, 7));
  // 3 -> 5: floor(0.6 out); floor(0.6 out + 0.3); round(out / 2), ties up.
  EXPECT_THAT(SourceIndices(kAsymmetricFloor, 3, 5),
              ElementsAre(0, 0, 1, 1, 2));
  EXPECT_THAT(SourceIndices(kHalfPixelHalfUp, 3, 5),
              ElementsAre(0, 0, 1, 2, 2));
  EXPECT_THAT(SourceIndices(kAlignCornersHalfUp, 3, 5),
              ElementsAre(0, 1, 1, 2, 2));
  // An output of one element reads the first input.
  for (const auto& plan : {kAsymmetricFloor, kAlignCornersHalfUp}) {
    EXPECT_THAT(SourceIndices(plan, 5, 1), ElementsAre(0));
  }
  // Half-pixel centers read the middle: floor(0.5 * 5) = 2.
  EXPECT_THAT(SourceIndices(kHalfPixelHalfUp, 5, 1), ElementsAre(2));
}

// The TFLite kernel's index (reference_ops::GetNearestNeighbor), in exact
// arithmetic: min(in_size - 1, rounding((out + offset) * scale)), not below 0.
int64_t TfLiteSourceIndex(int64_t out, int64_t in_size, int64_t out_size,
                          bool align_corners, bool half_pixel_centers) {
  // (out + offset) * scale = numerator / denominator.
  const bool aligned = align_corners && out_size > 1;
  const int64_t numerator = (2 * out + (half_pixel_centers ? 1 : 0)) *
                            (aligned ? in_size - 1 : in_size);
  const int64_t denominator = 2 * (aligned ? out_size - 1 : out_size);
  // round() of a value that is not negative is floor(value + 1/2).
  const int64_t index = align_corners
                            ? (2 * numerator + denominator) / (2 * denominator)
                            : numerator / denominator;
  return std::max<int64_t>(0, std::min(in_size - 1, index));
}

// For every pair of sizes up to 12 and every output index, the planned
// TensorRT mapping reads the input the TFLite kernel reads.
TEST(NearestResizeTest, PlannedMappingReadsWhatTheTfLiteKernelReads) {
  struct Options {
    bool align_corners;
    bool half_pixel_centers;
  };
  for (const Options& options :
       {Options{false, false}, Options{false, true}, Options{true, false}}) {
    for (int64_t in_size = 1; in_size <= 12; ++in_size) {
      for (int64_t out_size = 1; out_size <= 12; ++out_size) {
        NearestResizeFacts facts;
        facts.static_float = true;
        facts.input_dims = {1, in_size, in_size, 3};
        facts.output_dims = {1, out_size, out_size, 3};
        facts.constant_size = true;
        facts.size_height = out_size;
        facts.size_width = out_size;
        facts.align_corners = options.align_corners;
        facts.half_pixel_centers = options.half_pixel_centers;
        const auto plan = PlanNearestResize(true, facts);
        ASSERT_TRUE(plan.has_value());
        for (int64_t out = 0; out < out_size; ++out) {
          EXPECT_EQ(
              NearestResizeSourceIndex(*plan, out, in_size, out_size),
              TfLiteSourceIndex(out, in_size, out_size, options.align_corners,
                                options.half_pixel_centers))
              << "in " << in_size << " out " << out_size << " index " << out
              << " align_corners " << options.align_corners
              << " half_pixel_centers " << options.half_pixel_centers;
        }
      }
    }
  }
}

}  // namespace
}  // namespace litert::nvidia
