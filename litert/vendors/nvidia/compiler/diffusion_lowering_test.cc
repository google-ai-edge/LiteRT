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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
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
TEST(DiffusionPolicyTest, SdkVersionEndsWithTheLoweringVersionUnderDiffusion) {
  EXPECT_GE(kDiffusionLoweringVersion, 1);
  EXPECT_EQ(SdkVersionForPolicy("sdk 1.2.3 cache-schema=7", "diffusion"),
            "sdk 1.2.3 cache-schema=7 diffusion-schema=" +
                std::to_string(kDiffusionLoweringVersion));
  EXPECT_EQ(SdkVersionForPolicy("", "diffusion"),
            " diffusion-schema=" + std::to_string(kDiffusionLoweringVersion));
}

TEST(DiffusionPolicyTest, OtherPoliciesKeepTheSdkVersion) {
  for (const char* other : {"", "all", "safe", "gemma4", "qwen3_5", "compute",
                            "Diffusion", "diffusion ", "unknown"}) {
    EXPECT_EQ(SdkVersionForPolicy("sdk 1.2.3 cache-schema=7", other),
              "sdk 1.2.3 cache-schema=7")
        << other;
  }
  EXPECT_EQ(SdkVersionForPolicy("sdk 1.2.3 cache-schema=7", nullptr),
            "sdk 1.2.3 cache-schema=7");
}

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

TEST(DiffusionPolicyTest, UnsetActivationsAreFloat32UnderDiffusionOnly) {
  EXPECT_TRUE(ActivationsDefaultToFloat32("diffusion", nullptr));
  EXPECT_TRUE(ActivationsDefaultToFloat32("diffusion", ""));
  // A value that is set decides, under diffusion too.
  for (const char* value : {"0", "1", "bf16", "fp16"}) {
    EXPECT_FALSE(ActivationsDefaultToFloat32("diffusion", value)) << value;
  }
  // Every other policy keeps its default.
  for (const char* policy : {static_cast<const char*>(nullptr), "", "all",
                             "safe", "gemma4", "qwen3_5", "compute"}) {
    EXPECT_FALSE(ActivationsDefaultToFloat32(policy, nullptr));
    EXPECT_FALSE(ActivationsDefaultToFloat32(policy, ""));
    EXPECT_FALSE(ActivationsDefaultToFloat32(policy, "0"));
  }
}

// The policy is read where it is used, never remembered: one process that
// compiles a language model, an image model and a language model again gets
// each one's decisions.
TEST(DiffusionPolicyTest, DecisionsFollowThePolicyOfTheMoment) {
  const DiffusionOperand runtime = {true, /*element_type=*/1, false};
  const auto squared_difference = [&] {
    return AcceptsSquaredDifference(DiffusionPolicyRequested(), runtime,
                                    runtime, runtime);
  };
  const auto block_128 = [] {
    BlockwiseInt4Facts facts;
    facts.int4_constant = true;
    facts.blockwise = true;
    facts.block_size = 128;
    facts.dims = {1024, 2560};
    facts.scales_constant_float = true;
    facts.scales_dims = {1024, 20};
    return MatchNativeBlockwiseInt4(DiffusionPolicyRequested(), facts)
        .has_value();
  };
  const auto fp32_activations = [] {
    return ActivationsDefaultToFloat32(std::getenv(kPartitionPolicyEnv),
                                       nullptr);
  };
  ScopedEnv model(kAotModelPathEnv, "/m/a.litertlm");
  for (const char* before : {static_cast<const char*>(nullptr), "all"}) {
    ScopedEnv policy(kPartitionPolicyEnv, before);
    EXPECT_FALSE(squared_difference());
    EXPECT_FALSE(block_128());
    EXPECT_FALSE(fp32_activations());
    EXPECT_EQ(AotSourceModelPath(), "/m/a.litertlm");
    EXPECT_TRUE(SharedWeightPlansAllowed(std::getenv(kPartitionPolicyEnv)));
    {
      ScopedEnv diffusion(kPartitionPolicyEnv, "diffusion");
      EXPECT_TRUE(squared_difference());
      EXPECT_TRUE(block_128());
      EXPECT_TRUE(fp32_activations());
      EXPECT_THAT(AotSourceModelPath(), IsEmpty());
      EXPECT_FALSE(SharedWeightPlansAllowed(std::getenv(kPartitionPolicyEnv)));
    }
    EXPECT_FALSE(squared_difference());
    EXPECT_FALSE(block_128());
    EXPECT_FALSE(fp32_activations());
    EXPECT_EQ(AotSourceModelPath(), "/m/a.litertlm");
    EXPECT_TRUE(SharedWeightPlansAllowed(std::getenv(kPartitionPolicyEnv)));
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

TEST(DiffusionGemmTypeTest, ParsesTheVariable) {
  EXPECT_STREQ(kDiffusionGemmTypeEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE");
  for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
    const auto choice = ParseDiffusionGemmType(unset);
    EXPECT_EQ(choice.type, DiffusionGemmType::kFp16);
    EXPECT_FALSE(choice.is_set);
    EXPECT_TRUE(choice.recognized);
  }
  {
    const auto choice = ParseDiffusionGemmType("fp16");
    EXPECT_EQ(choice.type, DiffusionGemmType::kFp16);
    EXPECT_TRUE(choice.is_set);
    EXPECT_TRUE(choice.recognized);
  }
  {
    const auto choice = ParseDiffusionGemmType("bf16");
    EXPECT_EQ(choice.type, DiffusionGemmType::kBf16);
    EXPECT_TRUE(choice.is_set);
    EXPECT_TRUE(choice.recognized);
  }
  // Anything else is not a type: the default, and the caller warns.
  for (const char* other : {"FP16", "bf16 ", "fp32", "half", "1", "0"}) {
    const auto choice = ParseDiffusionGemmType(other);
    EXPECT_EQ(choice.type, DiffusionGemmType::kFp16) << other;
    EXPECT_FALSE(choice.is_set) << other;
    EXPECT_FALSE(choice.recognized) << other;
  }
}

TEST(DiffusionGemmTypeTest, VariableDecidesElseTheActivations) {
  const auto unset = ParseDiffusionGemmType(nullptr);
  EXPECT_EQ(ResolveDiffusionGemmType(unset, DiffusionActivations::kFloat32),
            DiffusionGemmType::kFp16);
  EXPECT_EQ(ResolveDiffusionGemmType(unset, DiffusionActivations::kFp16),
            DiffusionGemmType::kFp16);
  EXPECT_EQ(ResolveDiffusionGemmType(unset, DiffusionActivations::kBf16),
            DiffusionGemmType::kBf16);
  // An unrecognized value behaves as unset.
  const auto other = ParseDiffusionGemmType("fp32");
  EXPECT_EQ(ResolveDiffusionGemmType(other, DiffusionActivations::kFloat32),
            DiffusionGemmType::kFp16);
  EXPECT_EQ(ResolveDiffusionGemmType(other, DiffusionActivations::kBf16),
            DiffusionGemmType::kBf16);
  for (const auto activations :
       {DiffusionActivations::kFloat32, DiffusionActivations::kFp16,
        DiffusionActivations::kBf16}) {
    EXPECT_EQ(
        ResolveDiffusionGemmType(ParseDiffusionGemmType("bf16"), activations),
        DiffusionGemmType::kBf16);
    EXPECT_EQ(
        ResolveDiffusionGemmType(ParseDiffusionGemmType("fp16"), activations),
        DiffusionGemmType::kFp16);
  }
}

TEST(DiffusionGemmShiftTest, ParsesTheVariable) {
  EXPECT_STREQ(kDiffusionGemmShiftEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_SHIFT");
  EXPECT_EQ(kDefaultDiffusionGemmShift, 4);
  EXPECT_EQ(kMaxDiffusionGemmShift, 8);
  for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
    const auto choice = ParseDiffusionGemmShift(unset);
    EXPECT_EQ(choice.shift, kDefaultDiffusionGemmShift);
    EXPECT_FALSE(choice.is_set);
    EXPECT_TRUE(choice.recognized);
  }
  for (int k = 0; k <= kMaxDiffusionGemmShift; ++k) {
    const std::string text = std::to_string(k);
    const auto choice = ParseDiffusionGemmShift(text.c_str());
    EXPECT_EQ(choice.shift, k) << text;
    EXPECT_TRUE(choice.is_set) << text;
    EXPECT_TRUE(choice.recognized) << text;
  }
  for (const char* bad :
       {"-1", "9", "10", "4.0", " 4", "4 ", "+4", "04", "four", "0x4"}) {
    const auto choice = ParseDiffusionGemmShift(bad);
    EXPECT_EQ(choice.shift, kDefaultDiffusionGemmShift) << bad;
    EXPECT_FALSE(choice.is_set) << bad;
    EXPECT_FALSE(choice.recognized) << bad;
  }
}

TEST(DiffusionGemmShiftTest, AppliesOnlyToFp16ProductsWithFp32Activations) {
  const auto unset = ParseDiffusionGemmShift(nullptr);
  EXPECT_EQ(ResolveDiffusionGemmShift(unset, DiffusionGemmType::kFp16,
                                      DiffusionActivations::kFloat32),
            4);
  for (int k : {0, 1, 4, 8}) {
    const auto set = ParseDiffusionGemmShift(std::to_string(k).c_str());
    EXPECT_EQ(ResolveDiffusionGemmShift(set, DiffusionGemmType::kFp16,
                                        DiffusionActivations::kFloat32),
              k);
    // BF16 products and 16-bit activation modes ignore k.
    EXPECT_EQ(ResolveDiffusionGemmShift(set, DiffusionGemmType::kBf16,
                                        DiffusionActivations::kFloat32),
              0);
    EXPECT_EQ(ResolveDiffusionGemmShift(set, DiffusionGemmType::kFp16,
                                        DiffusionActivations::kFp16),
              0);
    EXPECT_EQ(ResolveDiffusionGemmShift(set, DiffusionGemmType::kFp16,
                                        DiffusionActivations::kBf16),
              0);
    EXPECT_EQ(ResolveDiffusionGemmShift(set, DiffusionGemmType::kBf16,
                                        DiffusionActivations::kBf16),
              0);
  }
  // An unrecognized value resolves as default for FP16+FP32 and 0 otherwise.
  const auto bad = ParseDiffusionGemmShift("9");
  EXPECT_EQ(ResolveDiffusionGemmShift(bad, DiffusionGemmType::kFp16,
                                      DiffusionActivations::kFloat32),
            4);
  EXPECT_EQ(ResolveDiffusionGemmShift(bad, DiffusionGemmType::kBf16,
                                      DiffusionActivations::kFloat32),
            0);
}

// Blockwise INT4 weights [rows, columns] with a stated block and scales
// [rows, columns / block].
BlockwiseInt4Facts Blockwise(int64_t rows, int64_t columns, int64_t block) {
  BlockwiseInt4Facts facts;
  facts.int4_constant = true;
  facts.blockwise = true;
  facts.block_size = block;
  facts.dims = {rows, columns};
  facts.scales_constant_float = true;
  facts.scales_dims = {rows, columns / block};
  return facts;
}

TEST(NativeBlockwiseInt4Test, TakesTheWeightsOfTheFluxExport) {
  // Text encoder shards: blocks of 128.
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, Blockwise(9728, 2560, 128)),
              Optional(NativeBlockwiseInt4{9728, 2560, 128}));
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, Blockwise(2560, 9728, 128)),
              Optional(NativeBlockwiseInt4{2560, 9728, 128}));
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, Blockwise(1024, 2560, 128)),
              Optional(NativeBlockwiseInt4{1024, 2560, 128}));
  // Transformer chunks: blocks of 32.
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, Blockwise(27648, 3072, 32)),
              Optional(NativeBlockwiseInt4{27648, 3072, 32}));
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, Blockwise(3072, 12288, 32)),
              Optional(NativeBlockwiseInt4{3072, 12288, 32}));
}

TEST(NativeBlockwiseInt4Test, DeclinedWithoutTheDiffusionPolicy) {
  EXPECT_EQ(MatchNativeBlockwiseInt4(false, Blockwise(9728, 2560, 128)),
            std::nullopt);
  EXPECT_EQ(MatchNativeBlockwiseInt4(false, Blockwise(3072, 3072, 32)),
            std::nullopt);
}

TEST(NativeBlockwiseInt4Test, BlockFromTheShapeOfTheScales) {
  BlockwiseInt4Facts facts = Blockwise(8, 96, 32);
  facts.block_size = 0;
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, facts),
              Optional(NativeBlockwiseInt4{8, 96, 32}));
  // Scales that do not divide the columns imply no block.
  facts.scales_dims = {8, 5};
  EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  // One scale per row would be a block of all the columns.
  facts.scales_dims = {8, 1};
  EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
}

TEST(NativeBlockwiseInt4Test, SmallestAndLargestBlocks) {
  // A scale for each weight.
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, Blockwise(4, 64, 1)),
              Optional(NativeBlockwiseInt4{4, 64, 1}));
  // Two blocks to a row.
  EXPECT_THAT(MatchNativeBlockwiseInt4(true, Blockwise(4, 64, 32)),
              Optional(NativeBlockwiseInt4{4, 64, 32}));
  // The block must be smaller than the columns.
  EXPECT_EQ(MatchNativeBlockwiseInt4(true, Blockwise(4, 64, 64)), std::nullopt);
}

TEST(NativeBlockwiseInt4Test, DeclinedOutsideTheBlockScaledForm) {
  const BlockwiseInt4Facts good = Blockwise(16, 256, 32);
  ASSERT_TRUE(MatchNativeBlockwiseInt4(true, good).has_value());
  {
    BlockwiseInt4Facts facts = good;
    facts.int4_constant = false;
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    BlockwiseInt4Facts facts = good;
    facts.blockwise = false;
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    BlockwiseInt4Facts facts = good;
    facts.has_zero_points = true;
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    BlockwiseInt4Facts facts = good;
    facts.scales_constant_float = false;
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    // Weights that are not a matrix.
    BlockwiseInt4Facts facts = good;
    facts.dims = {16, 16, 16};
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
    facts.dims = {256};
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    // A block that does not divide the columns.
    BlockwiseInt4Facts facts = good;
    facts.block_size = 48;
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    // Scales of another shape than [rows, columns / block]: a block across
    // rows ([rows / 2, columns / 16] has as many scales), a flat list, a
    // stated block the scales disagree with.
    BlockwiseInt4Facts facts = good;
    facts.scales_dims = {8, 16};
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
    facts.scales_dims = {128};
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
    facts.scales_dims = {16, 4};
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    BlockwiseInt4Facts facts = good;
    facts.block_size = -32;
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
  {
    BlockwiseInt4Facts facts = good;
    facts.dims = {0, 256};
    facts.scales_dims = {0, 8};
    EXPECT_EQ(MatchNativeBlockwiseInt4(true, facts), std::nullopt);
  }
}

TEST(HalfBitsToFloatTest, KnownEncodings) {
  EXPECT_EQ(HalfBitsToFloat(0x0000), 0.0f);
  EXPECT_TRUE(std::signbit(HalfBitsToFloat(0x8000)));
  EXPECT_EQ(HalfBitsToFloat(0x8000), 0.0f);
  EXPECT_EQ(HalfBitsToFloat(0x3C00), 1.0f);
  EXPECT_EQ(HalfBitsToFloat(0xC000), -2.0f);
  EXPECT_EQ(HalfBitsToFloat(0x3800), 0.5f);
  EXPECT_EQ(HalfBitsToFloat(0x3555), 0.333251953125f);
  EXPECT_EQ(HalfBitsToFloat(0x7BFF), 65504.0f);          // Largest.
  EXPECT_EQ(HalfBitsToFloat(0x0400), 6.103515625e-05f);  // Smallest normal.
  EXPECT_EQ(HalfBitsToFloat(0x0001), 5.9604644775390625e-08f);  // 2^-24.
  EXPECT_EQ(HalfBitsToFloat(0x03FF), 6.097555160522461e-05f);
  EXPECT_TRUE(std::isinf(HalfBitsToFloat(0x7C00)));
  EXPECT_TRUE(std::isinf(HalfBitsToFloat(0xFC00)));
  EXPECT_LT(HalfBitsToFloat(0xFC00), 0.0f);
  EXPECT_TRUE(std::isnan(HalfBitsToFloat(0x7E00)));
}

// Every FLOAT16 that is not a NaN is the value 2^(e - 15) * (1 + m / 1024),
// or 2^-14 * m / 1024 for e = 0: computed here with ldexp.
TEST(HalfBitsToFloatTest, EveryFiniteEncoding) {
  for (uint32_t bits = 0; bits < 0x10000; ++bits) {
    const int exponent = (bits >> 10) & 0x1F;
    if (exponent == 0x1F) {
      continue;
    }
    const int mantissa = bits & 0x3FF;
    const float magnitude =
        exponent == 0
            ? std::ldexp(static_cast<float>(mantissa), -24)
            : std::ldexp(static_cast<float>(1024 + mantissa), exponent - 25);
    const float expected = (bits & 0x8000) != 0 ? -magnitude : magnitude;
    ASSERT_EQ(HalfBitsToFloat(static_cast<uint16_t>(bits)), expected) << bits;
  }
}

TEST(BlockScalesTest, UsableWhenFiniteAndPositive) {
  EXPECT_TRUE(BlockScalesAreUsable({1.0f}));
  EXPECT_TRUE(BlockScalesAreUsable({0.01f, 3.5f, 6.1e-5f}));
  EXPECT_FALSE(BlockScalesAreUsable({}));
  EXPECT_FALSE(BlockScalesAreUsable({0.01f, 0.0f}));
  EXPECT_FALSE(BlockScalesAreUsable({0.01f, -0.5f}));
  EXPECT_FALSE(
      BlockScalesAreUsable({0.01f, std::numeric_limits<float>::infinity()}));
  EXPECT_FALSE(
      BlockScalesAreUsable({std::numeric_limits<float>::quiet_NaN(), 1.0f}));
}

Float16ConstantDequantizeFacts Fp16ConstDequant(std::vector<int64_t> dims = {
                                                    9728, 2560}) {
  Float16ConstantDequantizeFacts facts;
  facts.input_constant = true;
  facts.input_float16 = true;
  facts.input_unquantized = true;
  facts.output_float32 = true;
  facts.output_unquantized = true;
  facts.input_dims = dims;
  facts.output_dims = std::move(dims);
  return facts;
}

TEST(Float16ConstantDequantizeTest, TakenUnderDiffusionForStaticFp16Const) {
  EXPECT_TRUE(AcceptsFloat16ConstantDequantize(true, Fp16ConstDequant()));
  EXPECT_TRUE(
      AcceptsFloat16ConstantDequantize(true, Fp16ConstDequant({2560, 9728})));
  EXPECT_TRUE(AcceptsFloat16ConstantDequantize(true, Fp16ConstDequant({2560})));
  EXPECT_TRUE(
      AcceptsFloat16ConstantDequantize(true, Fp16ConstDequant({1, 16, 32})));
}

TEST(Float16ConstantDequantizeTest, DeclinedOutsideDiffusionOrValidForm) {
  // Other policies.
  EXPECT_FALSE(AcceptsFloat16ConstantDequantize(false, Fp16ConstDequant()));
  {
    auto f = Fp16ConstDequant();
    f.input_constant = false;
    EXPECT_FALSE(AcceptsFloat16ConstantDequantize(true, f));
  }
  {
    auto f = Fp16ConstDequant();
    f.input_float16 = false;
    EXPECT_FALSE(AcceptsFloat16ConstantDequantize(true, f));
  }
  {
    auto f = Fp16ConstDequant();
    f.input_unquantized = false;
    EXPECT_FALSE(AcceptsFloat16ConstantDequantize(true, f));
  }
  {
    auto f = Fp16ConstDequant();
    f.output_float32 = false;
    EXPECT_FALSE(AcceptsFloat16ConstantDequantize(true, f));
  }
  {
    auto f = Fp16ConstDequant();
    f.output_unquantized = false;
    EXPECT_FALSE(AcceptsFloat16ConstantDequantize(true, f));
  }
  {
    auto f = Fp16ConstDequant({9728, 2560});
    f.output_dims = {2560, 9728};
    EXPECT_FALSE(AcceptsFloat16ConstantDequantize(true, f));
  }
  EXPECT_FALSE(AcceptsFloat16ConstantDequantize(true, Fp16ConstDequant({})));
  EXPECT_FALSE(
      AcceptsFloat16ConstantDequantize(true, Fp16ConstDequant({-1, 2560})));
  EXPECT_FALSE(
      AcceptsFloat16ConstantDequantize(true, Fp16ConstDequant({0, 2560})));
}

DirectFp8FcFacts Fp8PerTensor(int64_t rows = 3072, int64_t cols = 3072) {
  DirectFp8FcFacts facts;
  facts.fp8_constant = true;
  facts.dims = {rows, cols};
  facts.quant_kind = Fp8QuantKind::kPerTensor;
  facts.scales = {0.001f};
  facts.zero_points = {0};
  facts.input_float32 = true;
  facts.output_float32 = true;
  facts.bias_ok = true;
  return facts;
}

DirectFp8FcFacts Fp8PerChannel(int64_t rows = 4, int64_t cols = 3072) {
  DirectFp8FcFacts facts;
  facts.fp8_constant = true;
  facts.dims = {rows, cols};
  facts.quant_kind = Fp8QuantKind::kPerChannel;
  facts.quantized_dimension = 0;
  facts.scales.assign(static_cast<size_t>(rows), 0.001f);
  facts.zero_points.assign(static_cast<size_t>(rows), 0);
  facts.input_float32 = true;
  facts.output_float32 = true;
  facts.bias_ok = true;
  return facts;
}

TEST(DirectFp8FcTest, TakenUnderDiffusionForSymmetricPerTensorAndPerChannel) {
  EXPECT_TRUE(AcceptsDirectFp8FullyConnected(true, Fp8PerTensor(3072, 3072)));
  EXPECT_TRUE(AcceptsDirectFp8FullyConnected(true, Fp8PerTensor(9216, 3072)));
  EXPECT_TRUE(AcceptsDirectFp8FullyConnected(true, Fp8PerChannel(4, 3072)));
}

TEST(DirectFp8FcTest, DeclinedOutsideDiffusionOrValidForm) {
  // Other policies.
  EXPECT_FALSE(AcceptsDirectFp8FullyConnected(false, Fp8PerTensor()));
  EXPECT_FALSE(AcceptsDirectFp8FullyConnected(false, Fp8PerChannel()));
  // Non-constant.
  {
    auto f = Fp8PerTensor();
    f.fp8_constant = false;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  // Zero point != 0.
  {
    auto f = Fp8PerTensor();
    f.zero_points = {1};
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  {
    auto f = Fp8PerChannel();
    f.zero_points[2] = -1;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  // Scale <= 0 or non-finite.
  for (float bad_scale : {0.0f, -0.001f, std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    auto pt = Fp8PerTensor();
    pt.scales = {bad_scale};
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, pt)) << bad_scale;
    auto pc = Fp8PerChannel();
    pc.scales[1] = bad_scale;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, pc)) << bad_scale;
  }
  // Per-channel on dimension 1.
  {
    auto f = Fp8PerChannel();
    f.quantized_dimension = 1;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  // Scale count mismatch.
  {
    auto f = Fp8PerChannel(4, 3072);
    f.scales.pop_back();
    f.zero_points.pop_back();
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  // Rank != 2 or non-positive dims.
  {
    auto f = Fp8PerTensor();
    f.dims = {3072};
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  {
    auto f = Fp8PerTensor();
    f.dims = {1, 3072, 3072};
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  {
    auto f = Fp8PerTensor();
    f.dims = {0, 3072};
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  // Input/output/bias/no-quant checks.
  {
    auto f = Fp8PerTensor();
    f.input_float32 = false;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  {
    auto f = Fp8PerTensor();
    f.output_float32 = false;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  {
    auto f = Fp8PerTensor();
    f.bias_ok = false;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
  {
    auto f = Fp8PerTensor();
    f.quant_kind = Fp8QuantKind::kNone;
    EXPECT_FALSE(AcceptsDirectFp8FullyConnected(true, f));
  }
}

TEST(Fp8E4M3FnTest, DetectsNaNCodesAndDecodesAllValues) {
  std::vector<uint8_t> finite;
  for (uint32_t b = 0; b < 256; ++b) {
    if (b != 0x7F && b != 0xFF) finite.push_back(static_cast<uint8_t>(b));
  }
  EXPECT_EQ(FindFp8E4M3FnNaNIndex(finite.data(), finite.size()), std::nullopt);
  const uint8_t with_pos_nan[] = {0x00, 0x38, 0x7F, 0x40};
  EXPECT_THAT(FindFp8E4M3FnNaNIndex(with_pos_nan, sizeof(with_pos_nan)),
              Optional(2u));
  const uint8_t with_neg_nan[] = {0x00, 0xFF};
  EXPECT_THAT(FindFp8E4M3FnNaNIndex(with_neg_nan, sizeof(with_neg_nan)),
              Optional(1u));

  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0x00), 0.0f);
  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0x80), 0.0f);
  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0x01), std::ldexp(1.0f, -9));
  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0x08), std::ldexp(1.0f, -6));
  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0x38), 1.0f);
  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0xB8), -1.0f);
  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0x7E), 448.0f);
  EXPECT_EQ(Fp8E4M3FnBitsToFloat(0xFE), -448.0f);
  EXPECT_TRUE(std::isnan(Fp8E4M3FnBitsToFloat(0x7F)));
  EXPECT_TRUE(std::isnan(Fp8E4M3FnBitsToFloat(0xFF)));
  for (uint8_t b : finite) {
    EXPECT_TRUE(std::isfinite(Fp8E4M3FnBitsToFloat(b))) << int{b};
  }
}

TEST(DenseWeightsTest, EnabledOnlyUnderDiffusionFp32ActivationsWhenOne) {
  EXPECT_STREQ(kDiffusionDenseWeightsEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_DENSE_WEIGHTS");
  EXPECT_TRUE(UseDiffusionDenseWeights("diffusion", false, "1"));
  for (const char* off :
       {static_cast<const char*>(nullptr), "", "0", "true", "2", "1 "}) {
    EXPECT_FALSE(UseDiffusionDenseWeights("diffusion", false, off))
        << (off == nullptr ? "<null>" : off);
  }
  EXPECT_FALSE(UseDiffusionDenseWeights("diffusion", true, "1"));
  for (const char* pol :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(UseDiffusionDenseWeights(pol, false, "1"));
  }
}

TEST(DenseWeightsTest, FloatToHalfBitsRoundTripsAndTiesToEven) {
  // Every non-NaN FP16 value round-trips bit-for-bit (including -0.0 and
  // subnormals).
  for (uint32_t bits = 0; bits < 0x10000; ++bits) {
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t man = bits & 0x3FFu;
    if (exp == 0x1Fu && man != 0) continue;
    ASSERT_EQ(FloatToHalfBits(HalfBitsToFloat(static_cast<uint16_t>(bits))),
              static_cast<uint16_t>(bits))
        << bits;
  }
  // Normal ties to even: ULP at 1.0 is 2^-10; half ULP is 2^-11.
  // 1.0 + 2^-11 is equidistant between 0x3C00 (even) and 0x3C01 (odd) -> even.
  EXPECT_EQ(FloatToHalfBits(1.0f + std::ldexp(1.0f, -11)), 0x3C00u);
  // 1.0 + 3*2^-11 is equidistant between 0x3C01 (odd) and 0x3C02 (even) ->
  // even.
  EXPECT_EQ(FloatToHalfBits(1.0f + std::ldexp(3.0f, -11)), 0x3C02u);
  EXPECT_EQ(FloatToHalfBits(-(1.0f + std::ldexp(1.0f, -11))), 0xBC00u);
  EXPECT_EQ(FloatToHalfBits(-(1.0f + std::ldexp(3.0f, -11))), 0xBC02u);
  // Subnormal ties to even: min subnormal is 2^-24; half is 2^-25.
  EXPECT_EQ(FloatToHalfBits(std::ldexp(1.0f, -25)), 0x0000u);
  EXPECT_EQ(FloatToHalfBits(std::ldexp(1.0f, -25) + std::ldexp(1.0f, -48)),
            0x0001u);
  EXPECT_EQ(FloatToHalfBits(std::ldexp(3.0f, -25)), 0x0002u);
  // Overflow boundary: max finite FP16 is 65504 (0x7BFF), tie at 65520 -> Inf.
  EXPECT_EQ(FloatToHalfBits(65519.0f), 0x7BFFu);
  EXPECT_EQ(FloatToHalfBits(65520.0f), 0x7C00u);
  EXPECT_EQ(FloatToHalfBits(-65520.0f), 0xFC00u);
  EXPECT_TRUE(std::isnan(HalfBitsToFloat(
      FloatToHalfBits(std::numeric_limits<float>::quiet_NaN()))));
}

TEST(DenseWeightsTest, DequantizesBlock32AndBlock128HandValues) {
  auto pack = [](const std::vector<int8_t>& vals) {
    std::vector<uint8_t> packed((vals.size() + 1) / 2, 0);
    for (size_t i = 0; i < vals.size(); ++i) {
      const uint8_t nib = static_cast<uint8_t>(vals[i]) & 0x0Fu;
      packed[i / 2] |= (i % 2 == 0) ? nib : static_cast<uint8_t>(nib << 4);
    }
    return packed;
  };
  // Block 32, 2 rows x 64 cols (2 blocks per row): checks ties, negatives,
  // and exact block boundary at k = 31 -> 32.
  {
    constexpr int64_t kRows = 2;
    constexpr int64_t kCols = 64;
    constexpr int64_t kBlock = 32;
    std::vector<int8_t> q(kRows * kCols, 0);
    q[0] = 1;   // row 0, blk 0: tie 1.0 + 2^-11 -> 0x3C00
    q[1] = -8;  // row 0, blk 0: negative extreme
    q[31] = 7;  // last element of blk 0
    q[32] = 7;  // first element of blk 1 (different scale!)
    q[kCols + 0] = -1;
    q[kCols + 31] = 3;
    q[kCols + 32] = -4;
    const float tie_scale = 1.0f + std::ldexp(1.0f, -11);
    const std::vector<float> scales = {tie_scale, 0.25f, 0.5f, 2.0f};
    const auto packed = pack(q);
    std::vector<uint16_t> out(kRows * kCols);
    DequantizeBlockwiseInt4ToFp16(packed.data(), kRows, kCols, kBlock, scales,
                                  out.data());
    EXPECT_EQ(out[0], 0x3C00u);  // 1.0 + 2^-11 ties to even 1.0
    EXPECT_EQ(out[1], FloatToHalfBits(-8.0f * tie_scale));
    EXPECT_EQ(out[31], FloatToHalfBits(7.0f * tie_scale));
    EXPECT_EQ(out[32], FloatToHalfBits(7.0f * 0.25f));
    EXPECT_EQ(out[kCols + 0], FloatToHalfBits(-0.5f));
    EXPECT_EQ(out[kCols + 31], FloatToHalfBits(1.5f));
    EXPECT_EQ(out[kCols + 32], FloatToHalfBits(-8.0f));
  }
  // Block 128, 1 row x 256 cols: boundary at k = 127 -> 128.
  {
    constexpr int64_t kCols = 256;
    constexpr int64_t kBlock = 128;
    std::vector<int8_t> q(kCols, 0);
    q[0] = -8;
    q[127] = 5;
    q[128] = 5;
    q[255] = -3;
    const std::vector<float> scales = {0.125f, 0.5f};
    const auto packed = pack(q);
    std::vector<uint16_t> out(kCols);
    DequantizeBlockwiseInt4ToFp16(packed.data(), 1, kCols, kBlock, scales,
                                  out.data());
    EXPECT_EQ(out[0], FloatToHalfBits(-1.0f));
    EXPECT_EQ(out[127], FloatToHalfBits(0.625f));
    EXPECT_EQ(out[128], FloatToHalfBits(2.5f));
    EXPECT_EQ(out[255], FloatToHalfBits(-1.5f));
  }
}

TEST(Fp16AttentionTest, DefaultOnForRuntimeFp32BmmUnderDiffusionWithZeroOff) {
  EXPECT_STREQ(kDiffusionFp16AttentionEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION");
  Fp16AttentionBatchMatmulFacts valid;
  valid.lhs_runtime_float32 = true;
  valid.rhs_runtime_float32 = true;
  valid.output_float32 = true;

  for (const char* on :
       {static_cast<const char*>(nullptr), "", "1", "true"}) {
    EXPECT_TRUE(
        UseDiffusionFp16AttentionBatchMatmul("diffusion", false, on, valid))
        << (on == nullptr ? "<null>" : on);
  }
  EXPECT_FALSE(
      UseDiffusionFp16AttentionBatchMatmul("diffusion", false, "0", valid));
  // Other policies.
  for (const char* pol :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(
        UseDiffusionFp16AttentionBatchMatmul(pol, false, nullptr, valid));
    EXPECT_FALSE(UseDiffusionFp16AttentionBatchMatmul(pol, false, "1", valid));
  }
  // 16-bit activations.
  EXPECT_FALSE(
      UseDiffusionFp16AttentionBatchMatmul("diffusion", true, nullptr, valid));
  EXPECT_FALSE(
      UseDiffusionFp16AttentionBatchMatmul("diffusion", true, "1", valid));
  // Constant or non-FP32 operands/output.
  {
    auto f = valid;
    f.lhs_runtime_float32 = false;
    EXPECT_FALSE(
        UseDiffusionFp16AttentionBatchMatmul("diffusion", false, nullptr, f));
  }
  {
    auto f = valid;
    f.rhs_runtime_float32 = false;
    EXPECT_FALSE(
        UseDiffusionFp16AttentionBatchMatmul("diffusion", false, nullptr, f));
  }
  {
    auto f = valid;
    f.output_float32 = false;
    EXPECT_FALSE(
        UseDiffusionFp16AttentionBatchMatmul("diffusion", false, nullptr, f));
  }
}

TEST(HybridInputsTest, EnabledOnlyUnderDiffusionFp32ActivationsWhenOne) {
  EXPECT_STREQ(kDiffusionHybridInputsEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS");
  EXPECT_TRUE(UseDiffusionHybridInputs("diffusion", false, "1"));
  for (const char* off :
       {static_cast<const char*>(nullptr), "", "0", "true", "2", "1 "}) {
    EXPECT_FALSE(UseDiffusionHybridInputs("diffusion", false, off))
        << (off == nullptr ? "<null>" : off);
  }
  for (const char* pol :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(UseDiffusionHybridInputs(pol, false, "1"));
  }
  EXPECT_FALSE(UseDiffusionHybridInputs("diffusion", true, "1"));
  // Policy toggle: unset -> diffusion -> unset.
  EXPECT_FALSE(UseDiffusionHybridInputs(nullptr, false, "1"));
  EXPECT_TRUE(UseDiffusionHybridInputs("diffusion", false, "1"));
  EXPECT_FALSE(UseDiffusionHybridInputs(nullptr, false, "1"));
}

TEST(HybridInputsTest, QuantizeHybridInputRowHandlesEdgeCases) {
  // All-zero row: rmin == rmax == 0 -> inv = 1, zp = 127, k = 0.
  {
    const std::vector<float> row = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> k(row.size());
    const auto p = QuantizeHybridInputRow(row.data(), row.size(), k.data());
    EXPECT_FLOAT_EQ(p.inv_scale, 1.0f);
    EXPECT_FLOAT_EQ(p.scale, 1.0f);
    EXPECT_FLOAT_EQ(p.zero_point, 127.0f);
    for (float v : k) EXPECT_FLOAT_EQ(v, 0.0f);
  }

  // All-positive row: rmin = 0, rmax = 4 -> inv = 63.75, zp = -128.
  {
    const std::vector<float> row = {1.0f, 2.0f, 4.0f};
    std::vector<float> k(row.size());
    const auto p = QuantizeHybridInputRow(row.data(), row.size(), k.data());
    EXPECT_FLOAT_EQ(p.inv_scale, 255.0f / 4.0f);
    EXPECT_FLOAT_EQ(p.zero_point, -128.0f);
    EXPECT_FLOAT_EQ(k[0], 64.0f);
    EXPECT_FLOAT_EQ(k[1], 128.0f);
    EXPECT_FLOAT_EQ(k[2], 255.0f);
  }

  // All-negative row: rmin = -4, rmax = 0 -> inv = 63.75, zp = 127.
  {
    const std::vector<float> row = {-4.0f, -2.0f, -1.0f};
    std::vector<float> k(row.size());
    const auto p = QuantizeHybridInputRow(row.data(), row.size(), k.data());
    EXPECT_FLOAT_EQ(p.inv_scale, 255.0f / 4.0f);
    EXPECT_FLOAT_EQ(p.zero_point, 127.0f);
    EXPECT_FLOAT_EQ(k[0], -255.0f);
    EXPECT_FLOAT_EQ(k[1], -128.0f);
    EXPECT_FLOAT_EQ(k[2], -64.0f);
  }

  // Outlier row: one 1e4 among 0.02 values -> step ~39.2, all 0.02 round to 0.
  {
    std::vector<float> row(64, 0.02f);
    row[7] = 1.0e4f;
    std::vector<float> k(row.size());
    const auto p = QuantizeHybridInputRow(row.data(), row.size(), k.data());
    EXPECT_NEAR(p.scale, 1.0e4f / 255.0f, 1e-3f);
    int zeros = 0;
    for (size_t i = 0; i < row.size(); ++i) {
      if (i == 7) {
        EXPECT_FLOAT_EQ(k[i], 255.0f);
      } else {
        EXPECT_FLOAT_EQ(k[i], 0.0f);
        ++zeros;
      }
    }
    EXPECT_EQ(zeros, 63);
  }

  // Ties at .5 use round-half-to-even.
  {
    // Range [-128, 127] => inv = 1, zp = 0, exact integer steps.
    const std::vector<float> row = {-128.0f, 127.0f, -2.5f, -1.5f,
                                    -0.5f,   0.5f,   1.5f,  2.5f};
    std::vector<float> k(row.size());
    const auto p = QuantizeHybridInputRow(row.data(), row.size(), k.data());
    EXPECT_FLOAT_EQ(p.inv_scale, 1.0f);
    EXPECT_FLOAT_EQ(p.zero_point, 0.0f);
    EXPECT_FLOAT_EQ(k[2], -2.0f);
    EXPECT_FLOAT_EQ(k[3], -2.0f);
    EXPECT_FLOAT_EQ(k[4], 0.0f);
    EXPECT_FLOAT_EQ(k[5], 0.0f);
    EXPECT_FLOAT_EQ(k[6], 2.0f);
    EXPECT_FLOAT_EQ(k[7], 2.0f);
  }

  // Rows where the two zero_point branches differ after rounding:
  // (a) err_min + err_max > 0 picks (-128 - rmin*inv) -> -102 (else -103).
  {
    const std::vector<float> row = {-0.01f, 0.09f};
    std::vector<float> k(row.size());
    const auto p = QuantizeHybridInputRow(row.data(), row.size(), k.data());
    EXPECT_FLOAT_EQ(p.zero_point, -102.0f);
    EXPECT_FLOAT_EQ(k[0], -26.0f);
    EXPECT_FLOAT_EQ(k[1], 229.0f);
  }
  // (b) err_min + err_max <= 0 picks (127 - rmax*inv) -> 34 (else 33).
  {
    const std::vector<float> row = {-0.19f, 0.11f};
    std::vector<float> k(row.size());
    const auto p = QuantizeHybridInputRow(row.data(), row.size(), k.data());
    EXPECT_FLOAT_EQ(p.zero_point, 34.0f);
  }
}

TEST(FoldInt8WeightsTest, DefaultOnUnderDiffusionFp32ActivationsWithZeroOff) {
  EXPECT_STREQ(kDiffusionFoldInt8WeightsEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS");
  for (const char* on :
       {static_cast<const char*>(nullptr), "", "1", "true"}) {
    EXPECT_TRUE(UseDiffusionFoldInt8Weights("diffusion", false, on))
        << (on == nullptr ? "<null>" : on);
  }
  EXPECT_FALSE(UseDiffusionFoldInt8Weights("diffusion", false, "0"));
  for (const char* pol :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(UseDiffusionFoldInt8Weights(pol, false, nullptr));
    EXPECT_FALSE(UseDiffusionFoldInt8Weights(pol, false, "1"));
  }
  EXPECT_FALSE(UseDiffusionFoldInt8Weights("diffusion", true, nullptr));
  EXPECT_FALSE(UseDiffusionFoldInt8Weights("diffusion", true, "1"));
}

TEST(FoldInt8WeightsTest, DequantizePerChannelInt8ToFp32MatchesExactFormula) {
  const std::vector<int8_t> q = {-128, -1, 0, 127, 64, -32, 15, -7};
  const std::vector<float> scales = {0.25f, 0.125f};
  std::vector<float> out(q.size(), 0.0f);
  DequantizePerChannelInt8ToFp32(q.data(), /*rows=*/2, /*columns=*/4,
                                 scales.data(), out.data());
  EXPECT_FLOAT_EQ(out[0], -32.0f);
  EXPECT_FLOAT_EQ(out[1], -0.25f);
  EXPECT_FLOAT_EQ(out[2], 0.0f);
  EXPECT_FLOAT_EQ(out[3], 31.75f);
  EXPECT_FLOAT_EQ(out[4], 8.0f);
  EXPECT_FLOAT_EQ(out[5], -4.0f);
  EXPECT_FLOAT_EQ(out[6], 1.875f);
  EXPECT_FLOAT_EQ(out[7], -0.875f);
}

TEST(Fp8QdqTest, FloatToFp8E4M3FnRoundTripsClampsAndTiesToEven) {
  // Every non-NaN E4M3FN byte round-trips bit-for-bit (including -0.0).
  for (uint32_t b = 0; b < 256; ++b) {
    if ((b & 0x7Fu) == 0x7Fu) continue;
    const float v = Fp8E4M3FnBitsToFloat(static_cast<uint8_t>(b));
    ASSERT_EQ(FloatToFp8E4M3FnBits(v), static_cast<uint8_t>(b)) << b;
  }
  // Exact values from ka_fc_fp8_qdq_static (scale = 0.25):
  EXPECT_EQ(FloatToFp8E4M3FnBits(1.0f / 0.25f), 0x48u);
  EXPECT_EQ(FloatToFp8E4M3FnBits(0.5f / 0.25f), 0x40u);
  // 0.265625 / 0.25 = 1.0625 (midpoint between 1.0 [even] and 1.125 [odd]).
  EXPECT_EQ(FloatToFp8E4M3FnBits(0.265625f / 0.25f), 0x38u);
  // 0.2734375 / 0.25 = 1.09375 -> 1.125.
  EXPECT_EQ(FloatToFp8E4M3FnBits(0.2734375f / 0.25f), 0x39u);
  // Midpoint between 1.125 (odd, 0x39) and 1.25 (even, 0x3A) -> 0x3A.
  EXPECT_EQ(FloatToFp8E4M3FnBits(1.1875f), 0x3Au);
  // Saturation clamp at +/-448 and -0.0 preservation.
  EXPECT_EQ(FloatToFp8E4M3FnBits(300.0f / 0.25f), 0x7Eu);
  EXPECT_EQ(FloatToFp8E4M3FnBits(-1000.0f), 0xFEu);
  EXPECT_EQ(FloatToFp8E4M3FnBits(-0.0f), 0x80u);
  // Subnormal ties to even: min subnormal is 2^-9, half is 2^-10.
  EXPECT_EQ(FloatToFp8E4M3FnBits(std::ldexp(1.0f, -10)), 0x00u);
  EXPECT_EQ(FloatToFp8E4M3FnBits(std::ldexp(1.0f, -10) + std::ldexp(1.0f, -20)),
            0x01u);
  EXPECT_EQ(FloatToFp8E4M3FnBits(std::ldexp(3.0f, -10)), 0x02u);
  // Subnormal carry into normal 0x08 (2^-6).
  EXPECT_EQ(FloatToFp8E4M3FnBits(7.5f * std::ldexp(1.0f, -9)), 0x08u);
  // NaN maps to E4M3FN NaN encoding.
  EXPECT_EQ(
      FloatToFp8E4M3FnBits(std::numeric_limits<float>::quiet_NaN()) & 0x7Fu,
      0x7Fu);
}

TEST(Fp8QdqTest, EnabledAndMatchedOnlyUnderValidSingleConsumerDiffusionChain) {
  EXPECT_STREQ(kDiffusionFp8QdqEnv, "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ");
  Fp8QdqActivationFacts valid;
  valid.input_runtime_float32 = true;
  valid.input_unquantized = true;
  valid.quant_is_fp8 = true;
  valid.quant_is_constant = false;
  valid.quant_per_tensor = true;
  valid.scale = 0.25f;
  valid.zero_point = 0;
  valid.dequant_output_float32 = true;
  valid.dequant_output_unquantized = true;
  valid.quant_uses = 1;
  valid.dequant_uses = 1;
  valid.quant_is_subgraph_output = false;
  valid.dequant_is_subgraph_output = false;

  EXPECT_TRUE(AcceptsFp8QdqActivation("diffusion", false, "1", valid));

  // Switch off / other policies / 16-bit activations.
  for (const char* off :
       {static_cast<const char*>(nullptr), "", "0", "true", "2"}) {
    EXPECT_FALSE(AcceptsFp8QdqActivation("diffusion", false, off, valid));
  }
  for (const char* pol :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(AcceptsFp8QdqActivation(pol, false, "1", valid));
  }
  EXPECT_FALSE(AcceptsFp8QdqActivation("diffusion", true, "1", valid));

  // Invalid facts individually rejected.
  auto reject = [&](auto mutate) {
    auto f = valid;
    mutate(f);
    EXPECT_FALSE(AcceptsFp8QdqActivation("diffusion", false, "1", f));
  };
  reject([](auto& f) { f.input_runtime_float32 = false; });
  reject([](auto& f) { f.input_unquantized = false; });
  reject([](auto& f) { f.quant_is_fp8 = false; });
  reject([](auto& f) { f.quant_is_constant = true; });
  reject([](auto& f) { f.quant_per_tensor = false; });
  reject([](auto& f) { f.scale = 0.0f; });
  reject([](auto& f) { f.scale = -0.25f; });
  reject([](auto& f) { f.scale = std::numeric_limits<float>::infinity(); });
  reject([](auto& f) { f.scale = std::numeric_limits<float>::quiet_NaN(); });
  reject([](auto& f) { f.zero_point = 1; });
  reject([](auto& f) { f.dequant_output_float32 = false; });
  reject([](auto& f) { f.dequant_output_unquantized = false; });
  reject([](auto& f) { f.quant_uses = 2; });
  reject([](auto& f) { f.dequant_uses = 2; });
  reject([](auto& f) { f.quant_is_subgraph_output = true; });
  reject([](auto& f) { f.dequant_is_subgraph_output = true; });
}

TEST(Fp16ConvTest, EnabledOnlyUnderDiffusionFp32ActivationsWhenOne) {
  EXPECT_STREQ(kDiffusionFp16ConvEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV");
  EXPECT_TRUE(UseDiffusionFp16Conv("diffusion", false, "1"));
  for (const char* off :
       {static_cast<const char*>(nullptr), "", "0", "true", "2", "1 "}) {
    EXPECT_FALSE(UseDiffusionFp16Conv("diffusion", false, off))
        << (off == nullptr ? "<null>" : off);
  }
  for (const char* pol :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(UseDiffusionFp16Conv(pol, false, "1"));
  }
  EXPECT_FALSE(UseDiffusionFp16Conv("diffusion", true, "1"));
}

TEST(Fp16ConvTest, ConvertFloat32ToFp16BitsMatchesFloatToHalfBits) {
  const std::vector<float> src = {0.0f, -0.0f, 1.0f, -2.5f,
                                  1.0f + std::ldexp(1.0f, -11), 65504.0f};
  std::vector<uint16_t> dst(src.size(), 0);
  ConvertFloat32ToFp16Bits(src.data(), src.size(), dst.data());
  for (size_t i = 0; i < src.size(); ++i) {
    EXPECT_EQ(dst[i], FloatToHalfBits(src[i])) << i;
  }
}

}  // namespace
}  // namespace litert::nvidia
