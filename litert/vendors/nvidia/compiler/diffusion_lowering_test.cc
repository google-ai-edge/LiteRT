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
  {
    const auto choice = ParseDiffusionGemmType("fp32");
    EXPECT_EQ(choice.type, DiffusionGemmType::kFp32);
    EXPECT_TRUE(choice.is_set);
    EXPECT_TRUE(choice.recognized);
  }
  // Anything else is not a type: the default, and the caller warns.
  for (const char* other : {"FP16", "bf16 ", "fp64", "half", "1", "0"}) {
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
  const auto other = ParseDiffusionGemmType("fp64");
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
    EXPECT_EQ(
        ResolveDiffusionGemmType(ParseDiffusionGemmType("fp32"), activations),
        DiffusionGemmType::kFp32);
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
    // BF16/FP32 products and 16-bit activation modes ignore k.
    EXPECT_EQ(ResolveDiffusionGemmShift(set, DiffusionGemmType::kBf16,
                                        DiffusionActivations::kFloat32),
              0);
    EXPECT_EQ(ResolveDiffusionGemmShift(set, DiffusionGemmType::kFp32,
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

TEST(FloatToHalfBitsTest, RoundTripsAndTiesToEven) {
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

TEST(FoldInt8WeightsTest,
     DefaultOnUnderDiffusionFp32OrBf16ActivationsWithZeroOff) {
  EXPECT_STREQ(kDiffusionFoldInt8WeightsEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS");
  for (const DiffusionActivations act :
       {DiffusionActivations::kFloat32, DiffusionActivations::kBf16}) {
    for (const char* on :
         {static_cast<const char*>(nullptr), "", "1", "true"}) {
      EXPECT_TRUE(UseDiffusionFoldInt8Weights("diffusion", act, on))
          << (on == nullptr ? "<null>" : on);
    }
    EXPECT_FALSE(UseDiffusionFoldInt8Weights("diffusion", act, "0"));
    for (const char* pol :
         {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
      EXPECT_FALSE(UseDiffusionFoldInt8Weights(pol, act, nullptr));
      EXPECT_FALSE(UseDiffusionFoldInt8Weights(pol, act, "1"));
    }
  }
  EXPECT_FALSE(UseDiffusionFoldInt8Weights("diffusion",
                                           DiffusionActivations::kFp16,
                                           nullptr));
  EXPECT_FALSE(
      UseDiffusionFoldInt8Weights("diffusion", DiffusionActivations::kFp16,
                                  "1"));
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

  // Default ON (unset / "" / "1" / non-zero) under diffusion + FP32 or BF16;
  // "=0" rolls back; other policies and FP16 activations stay off.
  for (const DiffusionActivations act :
       {DiffusionActivations::kFloat32, DiffusionActivations::kBf16}) {
    for (const char* on :
         {static_cast<const char*>(nullptr), "", "1", "true"}) {
      EXPECT_TRUE(AcceptsFp8QdqActivation("diffusion", act, on, valid))
          << (on == nullptr ? "<null>" : on);
    }
    EXPECT_FALSE(AcceptsFp8QdqActivation("diffusion", act, "0", valid));
    for (const char* pol :
         {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
      EXPECT_FALSE(AcceptsFp8QdqActivation(pol, act, nullptr, valid));
      EXPECT_FALSE(AcceptsFp8QdqActivation(pol, act, "1", valid));
    }
  }
  EXPECT_FALSE(AcceptsFp8QdqActivation(
      "diffusion", DiffusionActivations::kFp16, nullptr, valid));
  EXPECT_FALSE(AcceptsFp8QdqActivation("diffusion", DiffusionActivations::kFp16,
                                       "1", valid));

  // Invalid facts individually rejected.
  auto reject = [&](auto mutate) {
    auto f = valid;
    mutate(f);
    EXPECT_FALSE(AcceptsFp8QdqActivation(
        "diffusion", DiffusionActivations::kFloat32, nullptr, f));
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

// LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED: a candidate, off unless "1"
// or "2", and only where FP8_QDQ itself is on.
TEST(Fp8QdqTest, SharedIsOffUnlessOneOrTwoWhereFp8QdqIsOn) {
  EXPECT_STREQ(kDiffusionFp8QdqSharedEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED");
  using Shared = DiffusionFp8QdqShared;
  struct Case {
    const char* policy;
    DiffusionActivations activations;
    const char* qdq;
    const char* shared;
    Shared expected;
  };
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;
  const DiffusionActivations bf16 = DiffusionActivations::kBf16;
  const DiffusionActivations fp16 = DiffusionActivations::kFp16;
  const Case cases[] = {
      {"diffusion", fp32, nullptr, nullptr, Shared::kOff},
      {"diffusion", fp32, nullptr, "", Shared::kOff},
      {"diffusion", fp32, nullptr, "0", Shared::kOff},
      {"diffusion", fp32, nullptr, "1", Shared::kOneQuantize},
      {"diffusion", fp32, nullptr, "2", Shared::kQuantizePerProduct},
      {"diffusion", fp32, "1", "1", Shared::kOneQuantize},
      {"diffusion", bf16, nullptr, "1", Shared::kOneQuantize},
      {"diffusion", bf16, nullptr, "2", Shared::kQuantizePerProduct},
      // Any other value is off.
      {"diffusion", fp32, nullptr, "3", Shared::kOff},
      {"diffusion", fp32, nullptr, "true", Shared::kOff},
      {"diffusion", fp32, nullptr, "12", Shared::kOff},
      {"diffusion", fp32, nullptr, " 1", Shared::kOff},
      // FP8_QDQ rolled back, 16-bit activations, other policies.
      {"diffusion", fp32, "0", "1", Shared::kOff},
      {"diffusion", fp32, "0", "2", Shared::kOff},
      {"diffusion", fp16, nullptr, "1", Shared::kOff},
      {"diffusion", fp16, nullptr, "2", Shared::kOff},
      {nullptr, fp32, nullptr, "1", Shared::kOff},
      {"", fp32, nullptr, "1", Shared::kOff},
      {"all", fp32, nullptr, "1", Shared::kOff},
      {"safe", fp32, nullptr, "2", Shared::kOff},
      {"gemma4", fp32, nullptr, "1", Shared::kOff},
  };
  for (const Case& c : cases) {
    EXPECT_EQ(
        PlanDiffusionFp8QdqShared(c.policy, c.activations, c.qdq, c.shared),
        c.expected)
        << (c.policy == nullptr ? "<null>" : c.policy)
        << " qdq=" << (c.qdq == nullptr ? "<null>" : c.qdq)
        << " shared=" << (c.shared == nullptr ? "<null>" : c.shared);
  }
}

// A chain whose DEQUANTIZE feeds several products is fused only under the
// shared switch, and only when the products are its every use.
TEST(Fp8QdqTest, SharedChainNeedsEveryDequantizeUseToBeAProduct) {
  Fp8QdqActivationFacts chain;
  chain.input_runtime_float32 = true;
  chain.input_unquantized = true;
  chain.quant_is_fp8 = true;
  chain.quant_is_constant = false;
  chain.quant_per_tensor = true;
  chain.scale = 0.25f;
  chain.zero_point = 0;
  chain.dequant_output_float32 = true;
  chain.dequant_output_unquantized = true;
  chain.quant_uses = 1;
  chain.dequant_uses = 3;
  chain.dequant_fc_uses = 3;
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;
  auto accepts = [&](const Fp8QdqActivationFacts& facts, const char* shared,
                     const char* policy = "diffusion",
                     DiffusionActivations activations =
                         DiffusionActivations::kFloat32,
                     const char* qdq = nullptr) {
    return AcceptsFp8QdqActivation(policy, activations, qdq, facts, shared);
  };

  // Shared off: three uses are not fused, whatever they are.
  EXPECT_FALSE(AcceptsFp8QdqActivation("diffusion", fp32, nullptr, chain));
  for (const char* off :
       {static_cast<const char*>(nullptr), "", "0", "3", "true"}) {
    EXPECT_FALSE(accepts(chain, off)) << (off == nullptr ? "<null>" : off);
  }
  // Shared on, three uses, three products.
  EXPECT_TRUE(accepts(chain, "1"));
  EXPECT_TRUE(accepts(chain, "2"));
  EXPECT_TRUE(accepts(chain, "1", "diffusion", DiffusionActivations::kBf16));
  EXPECT_TRUE(accepts(chain, "1", "diffusion", fp32, "1"));

  // Two products of three uses: the whole chain stays as it is.
  {
    Fp8QdqActivationFacts f = chain;
    f.dequant_fc_uses = 2;
    EXPECT_FALSE(accepts(f, "1"));
    EXPECT_FALSE(accepts(f, "2"));
    f.dequant_fc_uses = 0;
    EXPECT_FALSE(accepts(f, "1"));
  }
  // The QUANTIZE output still has one reader, and neither tensor leaves the
  // subgraph.
  {
    Fp8QdqActivationFacts f = chain;
    f.quant_uses = 2;
    EXPECT_FALSE(accepts(f, "1"));
    EXPECT_FALSE(accepts(f, "2"));
  }
  {
    Fp8QdqActivationFacts f = chain;
    f.dequant_is_subgraph_output = true;
    EXPECT_FALSE(accepts(f, "1"));
    f = chain;
    f.quant_is_subgraph_output = true;
    EXPECT_FALSE(accepts(f, "1"));
  }
  // A DEQUANTIZE nothing reads is no chain.
  {
    Fp8QdqActivationFacts f = chain;
    f.dequant_uses = 0;
    f.dequant_fc_uses = 0;
    EXPECT_FALSE(accepts(f, "1"));
  }
  // The facts of the chain itself still hold under the switch.
  {
    Fp8QdqActivationFacts f = chain;
    f.quant_per_tensor = false;
    EXPECT_FALSE(accepts(f, "1"));
    f = chain;
    f.zero_point = 1;
    EXPECT_FALSE(accepts(f, "1"));
    f = chain;
    f.scale = 0.0f;
    EXPECT_FALSE(accepts(f, "2"));
  }
  // FP8_QDQ rolled back, 16-bit activations, other policies.
  for (const char* on : {"1", "2"}) {
    EXPECT_FALSE(accepts(chain, on, "diffusion", fp32, "0"));
    EXPECT_FALSE(accepts(chain, on, "diffusion", DiffusionActivations::kFp16));
    for (const char* policy :
         {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
      EXPECT_FALSE(accepts(chain, on, policy))
          << (policy == nullptr ? "<null>" : policy);
    }
  }

  // The single-consumer chain is what it was, with the switch or without.
  Fp8QdqActivationFacts single = chain;
  single.dequant_uses = 1;
  single.dequant_fc_uses = 1;
  for (const char* any :
       {static_cast<const char*>(nullptr), "0", "1", "2", "3"}) {
    EXPECT_TRUE(accepts(single, any)) << (any == nullptr ? "<null>" : any);
  }
  // One use that is not a product is for the caller to tell (it starts from
  // a product): the predicate takes a single use as it always did.
  single.dequant_fc_uses = 0;
  EXPECT_TRUE(accepts(single, nullptr));
  EXPECT_TRUE(accepts(single, "1"));
}

TEST(Fp8QdqTest, NarrowModePlansAndAcceptsOnlyPrivateNarrowProducts) {
  using Mode = DiffusionFp8QdqMode;
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;
  const DiffusionActivations bf16 = DiffusionActivations::kBf16;
  const DiffusionActivations fp16 = DiffusionActivations::kFp16;

  EXPECT_EQ(PlanDiffusionFp8Qdq("diffusion", fp32, nullptr), Mode::kAll);
  EXPECT_EQ(PlanDiffusionFp8Qdq("diffusion", fp32, ""), Mode::kAll);
  EXPECT_EQ(PlanDiffusionFp8Qdq("diffusion", fp32, "1"), Mode::kAll);
  EXPECT_EQ(PlanDiffusionFp8Qdq("diffusion", fp32, "0"), Mode::kOff);
  EXPECT_EQ(PlanDiffusionFp8Qdq("diffusion", fp32, "narrow"),
            Mode::kNarrowOnly);
  EXPECT_EQ(PlanDiffusionFp8Qdq("diffusion", bf16, "narrow"),
            Mode::kNarrowOnly);
  EXPECT_EQ(PlanDiffusionFp8Qdq("diffusion", fp16, "narrow"), Mode::kOff);
  EXPECT_EQ(PlanDiffusionFp8Qdq("all", fp32, "narrow"), Mode::kOff);
  EXPECT_EQ(PlanDiffusionFp8Qdq(nullptr, fp32, "narrow"), Mode::kOff);
  EXPECT_TRUE(UseDiffusionFp8Qdq("diffusion", fp32, "narrow"));
  EXPECT_FALSE(UseDiffusionFp8Qdq("diffusion", fp16, "narrow"));
  EXPECT_EQ(PlanDiffusionFp8QdqShared("diffusion", fp32, "narrow", "1"),
            DiffusionFp8QdqShared::kOff);
  EXPECT_EQ(PlanDiffusionFp8QdqShared("diffusion", fp32, "narrow", "2"),
            DiffusionFp8QdqShared::kOff);

  Fp8QdqActivationFacts facts;
  facts.input_runtime_float32 = true;
  facts.input_unquantized = true;
  facts.quant_is_fp8 = true;
  facts.quant_is_constant = false;
  facts.quant_per_tensor = true;
  facts.scale = 0.25f;
  facts.zero_point = 0;
  facts.dequant_output_float32 = true;
  facts.dequant_output_unquantized = true;
  facts.quant_uses = 1;
  facts.dequant_uses = 1;
  facts.dequant_fc_uses = 1;
  facts.fc_is_narrow = true;

  EXPECT_TRUE(AcceptsFp8QdqActivation("diffusion", fp32, "narrow", facts));
  EXPECT_TRUE(AcceptsFp8QdqActivation("diffusion", bf16, "narrow", facts));

  // Wide product is rejected under narrow, accepted under default/all.
  Fp8QdqActivationFacts wide = facts;
  wide.fc_is_narrow = false;
  EXPECT_FALSE(AcceptsFp8QdqActivation("diffusion", fp32, "narrow", wide));
  EXPECT_TRUE(AcceptsFp8QdqActivation("diffusion", fp32, nullptr, wide));
  EXPECT_TRUE(AcceptsFp8QdqActivation("diffusion", fp32, "1", wide));

  // Shared chain is rejected under narrow even with FP8_QDQ_SHARED=1 or 2.
  Fp8QdqActivationFacts shared = facts;
  shared.dequant_uses = 3;
  shared.dequant_fc_uses = 3;
  EXPECT_FALSE(
      AcceptsFp8QdqActivation("diffusion", fp32, "narrow", shared, "1"));
  EXPECT_FALSE(
      AcceptsFp8QdqActivation("diffusion", fp32, "narrow", shared, "2"));
}

// LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS: default "1" under
// diffusion + FP32/BF16 activations; "0" rolls back; "2" unchanged; FP16
// activations and other policies decline.
TEST(Fp8DynamicInputsTest, DefaultOneUnderDiffusionFullRangeWithZeroOff) {
  EXPECT_STREQ(kDiffusionFp8DynamicInputsEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS");
  using Mode = DiffusionFp8DynamicInputs;
  struct Case {
    const char* policy;
    DiffusionActivations activations;
    const char* env;
    Mode expected;
  };
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;
  const DiffusionActivations bf16 = DiffusionActivations::kBf16;
  const DiffusionActivations fp16 = DiffusionActivations::kFp16;
  const Case cases[] = {
      {"diffusion", fp32, nullptr, Mode::kOneQuantize},
      {"diffusion", fp32, "", Mode::kOneQuantize},
      {"diffusion", fp32, "1", Mode::kOneQuantize},
      {"diffusion", fp32, "2", Mode::kQuantizePerProduct},
      {"diffusion", fp32, "0", Mode::kOff},
      {"diffusion", fp32, "true", Mode::kOneQuantize},
      {"diffusion", bf16, nullptr, Mode::kOneQuantize},
      {"diffusion", bf16, "1", Mode::kOneQuantize},
      {"diffusion", bf16, "2", Mode::kQuantizePerProduct},
      {"diffusion", bf16, "0", Mode::kOff},
      {"diffusion", fp16, nullptr, Mode::kOff},
      {"diffusion", fp16, "1", Mode::kOff},
      {"diffusion", fp16, "2", Mode::kOff},
      {nullptr, fp32, nullptr, Mode::kOff},
      {nullptr, fp32, "1", Mode::kOff},
      {"", fp32, nullptr, Mode::kOff},
      {"all", fp32, nullptr, Mode::kOff},
      {"all", fp32, "1", Mode::kOff},
      {"safe", fp32, "2", Mode::kOff},
      {"gemma4", fp32, nullptr, Mode::kOff},
  };
  for (const Case& c : cases) {
    EXPECT_EQ(PlanDiffusionFp8DynamicInputs(c.policy, c.activations, c.env),
              c.expected)
        << (c.policy == nullptr ? "<null>" : c.policy)
        << " env=" << (c.env == nullptr ? "<null>" : c.env);
  }
}

TEST(Fp8DynamicInputsTest, AcceptsOnlyRuntimeUnquantizedFloatWithoutStaticQdq) {
  Fp8DynamicInputFacts valid;
  valid.input_runtime_float32 = true;
  valid.input_unquantized = true;
  valid.has_static_qdq_chain = false;
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;
  for (const char* on :
       {static_cast<const char*>(nullptr), "", "1", "2", "true"}) {
    EXPECT_TRUE(AcceptsFp8DynamicInputs("diffusion", fp32, on, valid));
  }
  EXPECT_TRUE(AcceptsFp8DynamicInputs("diffusion", DiffusionActivations::kBf16,
                                      nullptr, valid));
  EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", fp32, "0", valid));
  EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", DiffusionActivations::kBf16,
                                       "0", valid));
  EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", DiffusionActivations::kFp16,
                                       nullptr, valid));
  EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", DiffusionActivations::kFp16,
                                       "1", valid));
  for (const char* pol :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(AcceptsFp8DynamicInputs(pol, fp32, nullptr, valid));
    EXPECT_FALSE(AcceptsFp8DynamicInputs(pol, fp32, "1", valid));
  }
  {
    Fp8DynamicInputFacts f = valid;
    f.input_runtime_float32 = false;
    EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", fp32, "1", f));
  }
  {
    Fp8DynamicInputFacts f = valid;
    f.input_unquantized = false;
    EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", fp32, "1", f));
  }
  {
    Fp8DynamicInputFacts f = valid;
    f.has_static_qdq_chain = true;
    EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", fp32, "1", f));
    EXPECT_FALSE(AcceptsFp8DynamicInputs("diffusion", fp32, "2", f));
  }
}

TEST(Fp8DynamicInputsTest, RowScaleAndReferenceHandleZeroOutlierAndWideRange) {
  // Empty and zero rows clamp to kFp8DynamicMinScale (1e-12).
  EXPECT_FLOAT_EQ(ComputeFp8DynamicRowScale(nullptr, 0), kFp8DynamicMinScale);
  const std::vector<float> zero_row = {0.0f, 0.0f, 0.0f, 0.0f};
  EXPECT_FLOAT_EQ(ComputeFp8DynamicRowScale(zero_row.data(), zero_row.size()),
                  kFp8DynamicMinScale);
  // Tiny row below 448 * 1e-12 also clamps to 1e-12.
  const std::vector<float> tiny_row = {1e-15f, -2e-15f, 0.0f, 5e-16f};
  EXPECT_FLOAT_EQ(ComputeFp8DynamicRowScale(tiny_row.data(), tiny_row.size()),
                  kFp8DynamicMinScale);
  // Exact 448 maximum gives unit scale and exact representable round-trip.
  const std::vector<float> unit_row = {-448.0f, 224.0f, 1.5f, 0.0f};
  EXPECT_FLOAT_EQ(ComputeFp8DynamicRowScale(unit_row.data(), unit_row.size()),
                  1.0f);

  // Four rows: zero, small (1e-3), large (1e3, 1e6x ratio), and outlier (1e6).
  const std::vector<float> input = {
      0.0f,      0.0f,     0.0f,     0.0f,  // row 0: zero
      -4.48e-4f, 2.24e-4f, 1.12e-4f, 0.0f,  // row 1: max 4.48e-4 -> s = 1e-6
      4.48e2f,   -2.24e2f, 1.12e2f,  0.0f,  // row 2: max 448     -> s = 1.0
      1.0e6f,    -1.0f,    0.0f,     2.0f,  // row 3: large outlier
  };
  std::vector<float> out(input.size(), -1.0f);
  std::vector<float> scales(4, 0.0f);
  QuantizeDequantizeFp8DynamicRows(input.data(), /*rows=*/4, /*columns=*/4,
                                   out.data(), scales.data());
  EXPECT_FLOAT_EQ(scales[0], 1e-12f);
  EXPECT_NEAR(scales[1], 1e-6f, 1e-11f);
  EXPECT_FLOAT_EQ(scales[2], 1.0f);
  EXPECT_NEAR(scales[3], 1.0e6f / 448.0f, 1e-1f);
  for (int k = 0; k < 4; ++k) {
    EXPECT_FLOAT_EQ(out[k], 0.0f);
  }
  // Row 1 and row 2 differ by 1e6 yet both round-trip accurately.
  EXPECT_NEAR(out[4], -4.48e-4f, 1e-8f);
  EXPECT_NEAR(out[5], 2.24e-4f, 1e-8f);
  EXPECT_FLOAT_EQ(out[8], 448.0f);
  EXPECT_FLOAT_EQ(out[9], -224.0f);
  // Row 3 outlier is preserved without clipping.
  EXPECT_NEAR(out[12], 1.0e6f, 1.0f);
}

// LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS: candidate, off unless
// "1" or "2", under diffusion + FP32 activations only.
TEST(Int8ProductsTest, PlannedOnlyUnderDiffusionFp32WithOneOrTwo) {
  EXPECT_STREQ(kDiffusionInt8ProductsEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS");
  using Mode = DiffusionInt8Products;
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;
  const DiffusionActivations bf16 = DiffusionActivations::kBf16;
  const DiffusionActivations fp16 = DiffusionActivations::kFp16;
  struct Case {
    const char* policy;
    DiffusionActivations activations;
    const char* env;
    Mode expected;
  };
  const Case cases[] = {
      {"diffusion", fp32, nullptr, Mode::kOff},
      {"diffusion", fp32, "", Mode::kOff},
      {"diffusion", fp32, "0", Mode::kOff},
      {"diffusion", fp32, "1", Mode::kAll},
      {"diffusion", fp32, "2", Mode::kSharedInputOnly},
      {"diffusion", fp32, "4", Mode::kAllHalfDequant},
      {"diffusion", fp32, "3", Mode::kOff},
      {"diffusion", fp32, "true", Mode::kOff},
      {"diffusion", fp32, " 1", Mode::kOff},
      // 16-bit activation modes decline.
      {"diffusion", fp16, "1", Mode::kOff},
      {"diffusion", fp16, "2", Mode::kOff},
      {"diffusion", fp16, "4", Mode::kOff},
      {"diffusion", bf16, "1", Mode::kOff},
      {"diffusion", bf16, "2", Mode::kOff},
      {"diffusion", bf16, "4", Mode::kOff},
      // Other policies decline.
      {nullptr, fp32, "1", Mode::kOff},
      {"", fp32, "1", Mode::kOff},
      {"all", fp32, "1", Mode::kOff},
      {"all", fp32, "4", Mode::kOff},
      {"safe", fp32, "2", Mode::kOff},
      {"gemma4", fp32, "1", Mode::kOff},
  };
  for (const Case& c : cases) {
    EXPECT_EQ(PlanDiffusionInt8Products(c.policy, c.activations, c.env),
              c.expected);
  }
}

TEST(Int8ProductsTest, EligibilitySharedInputAndPairBypassPredicates) {
  Int8ProductFacts valid;
  valid.input_runtime_float32 = true;
  valid.input_unquantized = true;
  valid.output_float32 = true;
  valid.output_unquantized = true;
  valid.weight_kind = Int8ProductWeightKind::kDirectFp8;
  valid.weight_rows = 256;
  valid.weight_cols = 256;  // 65536 == 2^16
  valid.shared_input_eligible_fcs = 1;
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;

  // Value "1" and "4" take single-consumer and shared-input eligible ops;
  // value "2" requires shared_input_eligible_fcs >= 2.
  EXPECT_TRUE(AcceptsInt8Product("diffusion", fp32, "1", valid));
  EXPECT_TRUE(AcceptsInt8Product("diffusion", fp32, "4", valid));
  EXPECT_FALSE(AcceptsInt8Product("diffusion", fp32, "2", valid));
  {
    Int8ProductFacts shared = valid;
    shared.shared_input_eligible_fcs = 2;
    EXPECT_TRUE(AcceptsInt8Product("diffusion", fp32, "1", shared));
    EXPECT_TRUE(AcceptsInt8Product("diffusion", fp32, "2", shared));
    EXPECT_TRUE(AcceptsInt8Product("diffusion", fp32, "4", shared));
  }
  // FLOAT16 behind DEQUANTIZE is also eligible.
  {
    Int8ProductFacts fp16_w = valid;
    fp16_w.weight_kind = Int8ProductWeightKind::kFloat16Dequant;
    EXPECT_TRUE(AcceptsInt8Product("diffusion", fp32, "1", fp16_w));
  }
  // Below 2^16 weight elements is declined; exactly 2^16 is accepted.
  {
    Int8ProductFacts small = valid;
    small.weight_rows = 255;
    small.weight_cols = 256;
    EXPECT_FALSE(AcceptsInt8Product("diffusion", fp32, "1", small));
    small.weight_rows = 65535;
    small.weight_cols = 1;
    EXPECT_FALSE(AcceptsInt8Product("diffusion", fp32, "1", small));
    small.weight_rows = 65536;
    small.weight_cols = 1;
    EXPECT_TRUE(AcceptsInt8Product("diffusion", fp32, "1", small));
  }
  // Invalid individual facts declined.
  auto reject = [&](auto mutate) {
    Int8ProductFacts f = valid;
    mutate(f);
    EXPECT_FALSE(AcceptsInt8Product("diffusion", fp32, "1", f));
  };
  reject([](auto& f) { f.input_runtime_float32 = false; });
  reject([](auto& f) { f.input_unquantized = false; });
  reject([](auto& f) { f.output_float32 = false; });
  reject([](auto& f) { f.output_unquantized = false; });
  reject([](auto& f) { f.weight_kind = Int8ProductWeightKind::kNone; });
  reject([](auto& f) { f.weight_rows = 0; });
  reject([](auto& f) { f.weight_cols = -256; });

  // Static Q/DQ pair bypass predicate: bypassed only when every consumer of
  // DEQUANTIZE is taken and neither intermediate tensor is exposed.
  Int8BypassPairFacts pair;
  pair.pair_valid = true;
  pair.quant_uses = 1;
  pair.dequant_uses = 3;
  pair.dequant_taken_fcs = 3;
  EXPECT_TRUE(BypassStaticFp8QdqPairForInt8(pair));
  {
    Int8BypassPairFacts f = pair;
    f.dequant_taken_fcs = 2;
    EXPECT_FALSE(BypassStaticFp8QdqPairForInt8(f));
  }
  {
    Int8BypassPairFacts f = pair;
    f.quant_uses = 2;
    EXPECT_FALSE(BypassStaticFp8QdqPairForInt8(f));
  }
  {
    Int8BypassPairFacts f = pair;
    f.pair_valid = false;
    EXPECT_FALSE(BypassStaticFp8QdqPairForInt8(f));
  }
  {
    Int8BypassPairFacts f = pair;
    f.quant_is_subgraph_output = true;
    EXPECT_FALSE(BypassStaticFp8QdqPairForInt8(f));
  }
  {
    Int8BypassPairFacts f = pair;
    f.dequant_is_subgraph_output = true;
    EXPECT_FALSE(BypassStaticFp8QdqPairForInt8(f));
  }
  {
    Int8BypassPairFacts f = pair;
    f.dequant_uses = 0;
    f.dequant_taken_fcs = 0;
    EXPECT_FALSE(BypassStaticFp8QdqPairForInt8(f));
  }
}

TEST(Int8ProductsTest, RowRequantizationAndReference) {
  // All-zero row returns scale 1.0f and all-zero quantized weights.
  {
    const std::vector<float> zeros = {0.0f, -0.0f, 0.0f, 0.0f};
    std::vector<int8_t> q(zeros.size(), 99);
    EXPECT_FLOAT_EQ(
        RequantizeRowToSymmetricInt8(zeros.data(), zeros.size(), q.data()),
        1.0f);
    for (int8_t v : q) {
      EXPECT_EQ(v, 0);
    }
  }
  // Exact +/-127 steps and round-to-nearest-even ties (0.5->0, 1.5->2,
  // -2.5->-2, -3.5->-4).
  {
    const std::vector<float> row = {127.0f, -127.0f, 0.5f,  1.5f,
                                    2.5f,   -0.5f,   -1.5f, -2.5f};
    std::vector<int8_t> q(row.size());
    EXPECT_FLOAT_EQ(
        RequantizeRowToSymmetricInt8(row.data(), row.size(), q.data()), 1.0f);
    EXPECT_EQ(q[0], 127);
    EXPECT_EQ(q[1], -127);
    EXPECT_EQ(q[2], 0);
    EXPECT_EQ(q[3], 2);
    EXPECT_EQ(q[4], 2);
    EXPECT_EQ(q[5], 0);
    EXPECT_EQ(q[6], -2);
    EXPECT_EQ(q[7], -2);
  }
  // Single large outlier maps to +/-127 with scale = outlier / 127.
  {
    const std::vector<float> row = {-254.0f, 0.0f, 2.0f, 1.0f};
    std::vector<int8_t> q(row.size());
    EXPECT_FLOAT_EQ(
        RequantizeRowToSymmetricInt8(row.data(), row.size(), q.data()), 2.0f);
    EXPECT_EQ(q[0], -127);
    EXPECT_EQ(q[1], 0);
    EXPECT_EQ(q[2], 1);
    EXPECT_EQ(q[3], 0);  // 1.0 / 2.0 = 0.5 -> ties to even 0
  }
  // Dynamic row scale clamps zero/tiny rows to 1e-12 and computes reference
  // product exactly for integer inputs/weights.
  EXPECT_FLOAT_EQ(ComputeInt8DynamicRowScale(nullptr, 0), kInt8DynamicMinScale);
  const std::vector<float> zero_row = {0.0f, 0.0f, 0.0f};
  EXPECT_FLOAT_EQ(ComputeInt8DynamicRowScale(zero_row.data(), zero_row.size()),
                  kInt8DynamicMinScale);
  const std::vector<float> x = {
      0.0f,   0.0f,   0.0f,   // row 0: zero
      127.0f, -64.0f, 32.0f,  // row 1: scale 1.0
  };
  const std::vector<int8_t> w_q = {
      1,  2, 3,   // out 0
      -2, 1, -1,  // out 1
  };
  const std::vector<float> w_s = {0.5f, 2.0f};
  const std::vector<float> bias = {0.25f, -1.0f};
  const std::vector<float> out = Int8DynamicProductReference(
      x.data(), /*tokens=*/2, /*rows=*/2, /*columns=*/3, w_q.data(), w_s.data(),
      bias.data());
  ASSERT_EQ(out.size(), 4u);
  EXPECT_FLOAT_EQ(out[0], 0.25f);
  EXPECT_FLOAT_EQ(out[1], -1.0f);
  // row 1, out 0: (127*1 + (-64)*2 + 32*3) * 0.5 + 0.25 = 95 * 0.5 + 0.25
  // = 47.75
  EXPECT_FLOAT_EQ(out[2], 47.75f);
  // row 1, out 1: (127*(-2) + (-64)*1 + 32*(-1)) * 2.0 - 1.0 = -350 * 2 - 1 =
  // -701
  EXPECT_FLOAT_EQ(out[3], -701.0f);
}

TEST(Fp16ConvTest, DefaultOnUnderDiffusionFp32OrBf16ActivationsWithZeroOff) {
  EXPECT_STREQ(kDiffusionFp16ConvEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV");
  for (const DiffusionActivations act :
       {DiffusionActivations::kFloat32, DiffusionActivations::kBf16}) {
    for (const char* on :
         {static_cast<const char*>(nullptr), "", "1", "true"}) {
      EXPECT_TRUE(UseDiffusionFp16Conv("diffusion", act, on))
          << (on == nullptr ? "<null>" : on);
    }
    EXPECT_FALSE(UseDiffusionFp16Conv("diffusion", act, "0"));
    for (const char* pol :
         {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
      EXPECT_FALSE(UseDiffusionFp16Conv(pol, act, nullptr));
      EXPECT_FALSE(UseDiffusionFp16Conv(pol, act, "1"));
    }
  }
  EXPECT_FALSE(
      UseDiffusionFp16Conv("diffusion", DiffusionActivations::kFp16, nullptr));
  EXPECT_FALSE(
      UseDiffusionFp16Conv("diffusion", DiffusionActivations::kFp16, "1"));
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

// The number diffusion.md and the plugin's version string state: a change of
// the default plan of a graph under the policy moves all three.
TEST(DiffusionPolicyTest, LoweringVersionIsTheDocumentedOne) {
  EXPECT_EQ(kDiffusionLoweringVersion, 15);
  EXPECT_EQ(SdkVersionForPolicy("sdk", "diffusion"), "sdk diffusion-schema=15");
}

// An EMBEDDING_LOOKUP of the form PlanDiffusionEmbeddingLookup takes: INT32
// ids [ids] computed at run time, a constant table [rows, columns] of `kind`,
// a FLOAT32 result [ids, columns].
DiffusionEmbeddingLookupFacts EmbeddingFacts(EmbeddingTableKind kind,
                                             int64_t rows = 4096,
                                             int64_t columns = 2560,
                                             int64_t ids = 256) {
  DiffusionEmbeddingLookupFacts facts;
  facts.ids_int32 = true;
  facts.ids_static = true;
  facts.ids_dims = {ids};
  facts.table_constant = true;
  facts.table_static = true;
  facts.table_dims = {rows, columns};
  facts.output_float32 = true;
  facts.output_unquantized = true;
  facts.output_static = true;
  facts.output_dims = {ids, columns};
  switch (kind) {
    case EmbeddingTableKind::kFloat32:
      facts.table_element = EmbeddingTableElement::kFloat32;
      facts.table_bytes = rows * columns * 4;
      break;
    case EmbeddingTableKind::kInt8PerTensor:
      facts.table_element = EmbeddingTableElement::kInt8;
      facts.table_bytes = rows * columns;
      facts.quantization = EmbeddingTableQuantization::kPerTensor;
      facts.scales = {0.01f};
      facts.zero_points = {0};
      break;
    case EmbeddingTableKind::kInt8PerRow:
      facts.table_element = EmbeddingTableElement::kInt8;
      facts.table_bytes = rows * columns;
      facts.quantization = EmbeddingTableQuantization::kPerChannel;
      facts.quantized_dimension = 0;
      facts.scales.assign(static_cast<size_t>(rows), 0.01f);
      facts.zero_points.assign(static_cast<size_t>(rows), 0);
      break;
  }
  return facts;
}

constexpr EmbeddingTableKind kEmbeddingTableKinds[] = {
    EmbeddingTableKind::kFloat32, EmbeddingTableKind::kInt8PerTensor,
    EmbeddingTableKind::kInt8PerRow};

TEST(EmbeddingLookupTest, TakesTheThreeFormsOfTableUnderDiffusion) {
  for (const EmbeddingTableKind kind : kEmbeddingTableKinds) {
    SCOPED_TRACE(EmbeddingTableKindName(kind));
    EXPECT_THAT(PlanDiffusionEmbeddingLookup(true, EmbeddingFacts(kind)),
                Optional(kind));
    // One id, one row, one column.
    EXPECT_THAT(
        PlanDiffusionEmbeddingLookup(true, EmbeddingFacts(kind, 1, 1, 1)),
        Optional(kind));
    // More ids than rows: ids repeat.
    EXPECT_THAT(
        PlanDiffusionEmbeddingLookup(true, EmbeddingFacts(kind, 8, 16, 64)),
        Optional(kind));
  }
  EXPECT_STREQ(EmbeddingTableKindName(EmbeddingTableKind::kFloat32), "float32");
  EXPECT_STREQ(EmbeddingTableKindName(EmbeddingTableKind::kInt8PerTensor),
               "int8_per_tensor");
  EXPECT_STREQ(EmbeddingTableKindName(EmbeddingTableKind::kInt8PerRow),
               "int8_per_row");
}

// A scale is multiplied by, not dequantized with: zero (a row of zeros) and a
// negative one are taken.
TEST(EmbeddingLookupTest, TakesZeroAndNegativeScales) {
  for (const float scale : {0.0f, -0.0f, -0.01f, 1e-30f, 1e30f}) {
    SCOPED_TRACE(scale);
    auto per_tensor = EmbeddingFacts(EmbeddingTableKind::kInt8PerTensor);
    per_tensor.scales = {scale};
    EXPECT_THAT(PlanDiffusionEmbeddingLookup(true, per_tensor),
                Optional(EmbeddingTableKind::kInt8PerTensor));
    auto per_row = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
    per_row.scales.front() = scale;
    per_row.scales.back() = scale;
    EXPECT_THAT(PlanDiffusionEmbeddingLookup(true, per_row),
                Optional(EmbeddingTableKind::kInt8PerRow));
  }
}

// The largest table is 2^30 elements, whatever its shape.
TEST(EmbeddingLookupTest, TableSizeLimit) {
  const int64_t limit = kMaxDiffusionEmbeddingTableElements;
  EXPECT_EQ(limit, int64_t{1} << 30);
  for (const EmbeddingTableKind kind :
       {EmbeddingTableKind::kFloat32, EmbeddingTableKind::kInt8PerTensor}) {
    SCOPED_TRACE(EmbeddingTableKindName(kind));
    EXPECT_THAT(PlanDiffusionEmbeddingLookup(
                    true, EmbeddingFacts(kind, int64_t{1} << 20, 1024)),
                Optional(kind));
    EXPECT_THAT(
        PlanDiffusionEmbeddingLookup(true, EmbeddingFacts(kind, limit, 1)),
        Optional(kind));
    EXPECT_THAT(
        PlanDiffusionEmbeddingLookup(true, EmbeddingFacts(kind, 1, limit)),
        Optional(kind));
    EXPECT_EQ(
        PlanDiffusionEmbeddingLookup(true, EmbeddingFacts(kind, limit + 1, 1)),
        std::nullopt);
    EXPECT_EQ(
        PlanDiffusionEmbeddingLookup(true, EmbeddingFacts(kind, 1, limit + 1)),
        std::nullopt);
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(
                  true, EmbeddingFacts(kind, (int64_t{1} << 20) + 1, 1024)),
              std::nullopt);
    // A product that overflows 64 bits is not below the limit.
    auto huge = EmbeddingFacts(kind);
    huge.table_dims = {int64_t{1} << 40, int64_t{1} << 40};
    huge.output_dims[1] = int64_t{1} << 40;
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, huge), std::nullopt);
  }
}

TEST(EmbeddingLookupTest, DeclinedWithoutTheDiffusionPolicy) {
  for (const EmbeddingTableKind kind : kEmbeddingTableKinds) {
    SCOPED_TRACE(EmbeddingTableKindName(kind));
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(false, EmbeddingFacts(kind)),
              std::nullopt);
    for (const char* policy :
         {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4",
          "qwen3_5", "compute", "Diffusion", "diffusion ", "diffusio"}) {
      SCOPED_TRACE(policy == nullptr ? "<unset>" : policy);
      EXPECT_EQ(PlanDiffusionEmbeddingLookup(IsDiffusionPartitionPolicy(policy),
                                             EmbeddingFacts(kind)),
                std::nullopt);
    }
    EXPECT_THAT(
        PlanDiffusionEmbeddingLookup(IsDiffusionPartitionPolicy("diffusion"),
                                     EmbeddingFacts(kind)),
        Optional(kind));
  }
}

// One fact changed at a time, for each form of table.
TEST(EmbeddingLookupTest, DeclinedOutsideTheForm) {
  using Facts = DiffusionEmbeddingLookupFacts;
  using Change = void (*)(Facts&);
  struct Case {
    const char* name;
    Change change;
  };
  const Case cases[] = {
      {"constant ids", [](Facts& f) { f.ids_constant = true; }},
      {"ids not INT32", [](Facts& f) { f.ids_int32 = false; }},
      {"ids of dynamic shape", [](Facts& f) { f.ids_static = false; }},
      {"ids of rank 0", [](Facts& f) { f.ids_dims = {}; }},
      {"ids of rank 2", [](Facts& f) { f.ids_dims = {1, f.ids_dims[0]}; }},
      {"no ids",
       [](Facts& f) {
         f.ids_dims = {0};
         f.output_dims[0] = 0;
       }},
      {"table not constant", [](Facts& f) { f.table_constant = false; }},
      {"table of dynamic shape", [](Facts& f) { f.table_static = false; }},
      {"table of rank 1",
       [](Facts& f) { f.table_dims = {f.table_dims[0] * f.table_dims[1]}; }},
      {"table of rank 3",
       [](Facts& f) { f.table_dims = {1, f.table_dims[0], f.table_dims[1]}; }},
      {"table without rows",
       [](Facts& f) {
         f.table_dims[0] = 0;
         f.table_bytes = 0;
         if (f.quantization == EmbeddingTableQuantization::kPerChannel) {
           f.scales.clear();
           f.zero_points.clear();
         }
       }},
      {"table without columns",
       [](Facts& f) {
         f.table_dims[1] = 0;
         f.output_dims[1] = 0;
         f.table_bytes = 0;
       }},
      {"table of another element type (INT4, UINT8, FLOAT16)",
       [](Facts& f) { f.table_element = EmbeddingTableElement::kOther; }},
      {"table bytes short of its elements", [](Facts& f) { --f.table_bytes; }},
      {"table bytes beyond its elements", [](Facts& f) { ++f.table_bytes; }},
      {"blockwise quantization",
       [](Facts& f) { f.quantization = EmbeddingTableQuantization::kOther; }},
      {"result not FLOAT32", [](Facts& f) { f.output_float32 = false; }},
      {"quantized result", [](Facts& f) { f.output_unquantized = false; }},
      {"result of dynamic shape", [](Facts& f) { f.output_static = false; }},
      {"result with another column count",
       [](Facts& f) { ++f.output_dims[1]; }},
      {"result with another row count", [](Facts& f) { ++f.output_dims[0]; }},
      {"result of rank 1",
       [](Facts& f) { f.output_dims = {f.output_dims[0] * f.output_dims[1]}; }},
      {"result of rank 3",
       [](Facts& f) {
         f.output_dims = {1, f.output_dims[0], f.output_dims[1]};
       }},
  };
  for (const EmbeddingTableKind kind : kEmbeddingTableKinds) {
    for (const Case& c : cases) {
      SCOPED_TRACE(std::string(EmbeddingTableKindName(kind)) + ": " + c.name);
      Facts facts = EmbeddingFacts(kind);
      ASSERT_THAT(PlanDiffusionEmbeddingLookup(true, facts), Optional(kind));
      c.change(facts);
      EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, facts), std::nullopt);
    }
  }
}

// What is particular to one form of table.
TEST(EmbeddingLookupTest, DeclinedQuantizationForms) {
  // A FLOAT32 table with quantization parameters, of either sort.
  {
    auto f = EmbeddingFacts(EmbeddingTableKind::kFloat32);
    f.quantization = EmbeddingTableQuantization::kPerTensor;
    f.scales = {0.01f};
    f.zero_points = {0};
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
    f.quantization = EmbeddingTableQuantization::kPerChannel;
    f.scales.assign(4096, 0.01f);
    f.zero_points.assign(4096, 0);
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
  }
  // An INT8 table without quantization parameters.
  {
    auto f = EmbeddingFacts(EmbeddingTableKind::kInt8PerTensor);
    f.quantization = EmbeddingTableQuantization::kNone;
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
    f.scales.clear();
    f.zero_points.clear();
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
  }
  // An INT8 table of the bytes of a FLOAT32 one, and the reverse.
  {
    auto f = EmbeddingFacts(EmbeddingTableKind::kInt8PerTensor);
    f.table_bytes *= 4;
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
    auto g = EmbeddingFacts(EmbeddingTableKind::kFloat32);
    g.table_bytes /= 4;
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, g), std::nullopt);
  }
  // Scales along the columns (quantized dimension 1), with a scale per
  // column or per row.
  {
    auto f = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
    f.quantized_dimension = 1;
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
    f.scales.assign(2560, 0.01f);
    f.zero_points.assign(2560, 0);
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
    auto square = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow, 64, 64);
    square.quantized_dimension = 1;
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, square), std::nullopt);
    square.quantized_dimension = -1;
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, square), std::nullopt);
  }
  // Not one scale and one zero point per row.
  {
    auto f = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
    f.scales.pop_back();
    f.zero_points.pop_back();
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, f), std::nullopt);
    auto more = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
    more.scales.push_back(0.01f);
    more.zero_points.push_back(0);
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, more), std::nullopt);
    auto one = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
    one.scales = {0.01f};
    one.zero_points = {0};
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, one), std::nullopt);
    auto fewer_zero_points = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
    fewer_zero_points.zero_points = {0};
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, fewer_zero_points),
              std::nullopt);
    auto two = EmbeddingFacts(EmbeddingTableKind::kInt8PerTensor);
    two.scales = {0.01f, 0.01f};
    two.zero_points = {0, 0};
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, two), std::nullopt);
    auto none = EmbeddingFacts(EmbeddingTableKind::kInt8PerTensor);
    none.scales.clear();
    none.zero_points.clear();
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, none), std::nullopt);
  }
  // A scale that is not finite, anywhere.
  for (const float bad_scale : {std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(bad_scale);
    auto per_tensor = EmbeddingFacts(EmbeddingTableKind::kInt8PerTensor);
    per_tensor.scales = {bad_scale};
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, per_tensor), std::nullopt);
    for (const size_t index : {size_t{0}, size_t{1777}, size_t{4095}}) {
      auto per_row = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
      per_row.scales[index] = bad_scale;
      EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, per_row), std::nullopt)
          << index;
    }
  }
  // A zero point that is not 0, anywhere.
  for (const int64_t zero_point : {int64_t{1}, int64_t{-1}, int64_t{-128}}) {
    SCOPED_TRACE(zero_point);
    auto per_tensor = EmbeddingFacts(EmbeddingTableKind::kInt8PerTensor);
    per_tensor.zero_points = {zero_point};
    EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, per_tensor), std::nullopt);
    for (const size_t index : {size_t{0}, size_t{1777}, size_t{4095}}) {
      auto per_row = EmbeddingFacts(EmbeddingTableKind::kInt8PerRow);
      per_row.zero_points[index] = zero_point;
      EXPECT_EQ(PlanDiffusionEmbeddingLookup(true, per_row), std::nullopt)
          << index;
    }
  }
}

// Every INT8 value becomes the FLOAT16 of that integer, exactly.
TEST(EmbeddingLookupTest, ConvertInt8ToFp16IntegerBitsIsExact) {
  std::vector<int8_t> src;
  for (int q = -128; q <= 127; ++q) {
    src.push_back(static_cast<int8_t>(q));
  }
  // Twice over, the second time in reverse: the result depends on the value
  // alone.
  for (int q = 127; q >= -128; --q) {
    src.push_back(static_cast<int8_t>(q));
  }
  std::vector<uint16_t> dst(src.size() + 1, 0xBEEF);
  ConvertInt8ToFp16IntegerBits(src.data(), src.size(), dst.data());
  for (size_t i = 0; i < src.size(); ++i) {
    EXPECT_EQ(HalfBitsToFloat(dst[i]), static_cast<float>(src[i])) << i;
    EXPECT_EQ(dst[i], FloatToHalfBits(static_cast<float>(src[i]))) << i;
  }
  // Zero is the positive one, and nothing is written past `count`.
  EXPECT_EQ(dst[128], 0u);
  EXPECT_EQ(dst[src.size()], 0xBEEF);
  ConvertInt8ToFp16IntegerBits(src.data(), 0, dst.data() + src.size());
  EXPECT_EQ(dst[src.size()], 0xBEEF);
}

// FP16 islands: default ON under diffusion + FP32 activations with FP16
// convolutions on; =0 rolls back; 16-bit activations, FP16_CONV=0, and other
// policies stay off.
TEST(Fp16IslandsTest, DefaultOnUnderDiffusionFp32ActivationsAndFp16Conv) {
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;
  for (const char* on : {static_cast<const char*>(nullptr), "", "1", "true"}) {
    SCOPED_TRACE(on == nullptr ? "<unset>" : on);
    EXPECT_TRUE(UseDiffusionFp16Islands("diffusion", fp32, nullptr, on));
    EXPECT_TRUE(UseDiffusionFp16Islands("diffusion", fp32, "", on));
    EXPECT_TRUE(UseDiffusionFp16Islands("diffusion", fp32, "1", on));
    EXPECT_FALSE(UseDiffusionFp16Islands("diffusion", fp32, "0", on));
  }
  // =0 rolls back.
  EXPECT_FALSE(UseDiffusionFp16Islands("diffusion", fp32, nullptr, "0"));
  EXPECT_FALSE(UseDiffusionFp16Islands("diffusion", fp32, "1", "0"));
  // 16-bit activations: every value already is 16-bit.
  for (const DiffusionActivations activations :
       {DiffusionActivations::kFp16, DiffusionActivations::kBf16}) {
    EXPECT_FALSE(
        UseDiffusionFp16Islands("diffusion", activations, nullptr, nullptr));
    EXPECT_FALSE(
        UseDiffusionFp16Islands("diffusion", activations, nullptr, "1"));
    EXPECT_FALSE(UseDiffusionFp16Islands("diffusion", activations, "1", "1"));
  }
  // Every other policy.
  for (const char* policy :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4",
        "qwen3_5", "compute", "Diffusion", "diffusion "}) {
    SCOPED_TRACE(policy == nullptr ? "<unset>" : policy);
    for (const DiffusionActivations activations :
         {DiffusionActivations::kFloat32, DiffusionActivations::kFp16,
          DiffusionActivations::kBf16}) {
      EXPECT_FALSE(
          UseDiffusionFp16Islands(policy, activations, nullptr, nullptr));
      EXPECT_FALSE(UseDiffusionFp16Islands(policy, activations, nullptr, "1"));
      EXPECT_FALSE(UseDiffusionFp16Islands(policy, activations, "1", "1"));
    }
  }
}

bool FitsFp16(const std::vector<float>& values) {
  return Float32ConstantFitsFp16(values.data(), values.size());
}

// The test is on the largest magnitude: finite, at most 65504, and 0 or at
// least 2^-14.
TEST(Fp16IslandsTest, ConstantFitsFp16ByItsLargestMagnitude) {
  const float tiny = std::ldexp(1.0f, -14);
  EXPECT_TRUE(FitsFp16({0.0f}));
  EXPECT_TRUE(FitsFp16({0.0f, -0.0f, 0.0f}));
  EXPECT_TRUE(FitsFp16({1.0f}));
  EXPECT_TRUE(FitsFp16({-1.0f}));
  // A few tiny elements next to a normal one.
  EXPECT_TRUE(FitsFp16({1.0f, 1e-7f}));
  EXPECT_TRUE(FitsFp16({1e-30f, -0.5f, 0.0f}));
  // Tiny throughout.
  EXPECT_FALSE(FitsFp16({1e-6f}));
  EXPECT_FALSE(FitsFp16({1e-6f, -1e-7f, 0.0f}));
  // The smallest normal FP16 and the next float below it.
  EXPECT_TRUE(FitsFp16({tiny}));
  EXPECT_TRUE(FitsFp16({-tiny}));
  EXPECT_FALSE(FitsFp16({std::nextafter(tiny, 0.0f)}));
  // The largest finite FP16 and what lies above it.
  EXPECT_TRUE(FitsFp16({65504.0f}));
  EXPECT_TRUE(FitsFp16({-65504.0f, 1.0f}));
  EXPECT_FALSE(FitsFp16({std::nextafter(65504.0f, 1e9f)}));
  EXPECT_FALSE(FitsFp16({65520.0f}));
  EXPECT_FALSE(FitsFp16({1.0f, -65520.0f}));
  EXPECT_FALSE(FitsFp16({1e9f}));
  // Not finite, anywhere.
  EXPECT_FALSE(FitsFp16({std::numeric_limits<float>::quiet_NaN()}));
  EXPECT_FALSE(FitsFp16({1.0f, std::numeric_limits<float>::quiet_NaN()}));
  EXPECT_FALSE(FitsFp16({std::numeric_limits<float>::infinity(), 1.0f}));
  EXPECT_FALSE(FitsFp16({1.0f, -std::numeric_limits<float>::infinity()}));
  // No elements.
  EXPECT_FALSE(Float32ConstantFitsFp16(nullptr, 0));

  const std::vector<float> values = {0.5f, -3.0f, 2.0f};
  EXPECT_EQ(Float32MaxMagnitude(values.data(), values.size()), 3.0f);
  EXPECT_EQ(Float32MaxMagnitude(nullptr, 0), 0.0f);
}

IslandElementwiseOperand IslandValue() {
  IslandElementwiseOperand operand;
  operand.island_value = true;
  return operand;
}

IslandElementwiseOperand BoundedIslandValue(float bound) {
  IslandElementwiseOperand operand = IslandValue();
  operand.has_bound = true;
  operand.bound = bound;
  return operand;
}

IslandElementwiseOperand Fp32Constant(float max_magnitude, bool fits = true) {
  IslandElementwiseOperand operand;
  operand.float32_constant = true;
  operand.constant_fits_fp16 = fits;
  operand.constant_max_magnitude = max_magnitude;
  return operand;
}

IslandElementwisePlan Fp32Plan() { return IslandElementwisePlan(); }

IslandElementwisePlan Fp16Plan() {
  IslandElementwisePlan plan;
  plan.fp16 = true;
  return plan;
}

IslandElementwisePlan Fp16Plan(float bound) {
  IslandElementwisePlan plan = Fp16Plan();
  plan.has_bound = true;
  plan.bound = bound;
  return plan;
}

constexpr IslandElementwiseOp kIslandElementwiseOps[] = {
    IslandElementwiseOp::kAdd,     IslandElementwiseOp::kSub,
    IslandElementwiseOp::kMul,     IslandElementwiseOp::kDiv,
    IslandElementwiseOp::kMaximum, IslandElementwiseOp::kMinimum};

// An op without an island value among its operands is not the island's: an
// FP32 value computed at run time (a default operand) or a constant.
TEST(Fp16IslandsTest, ElementwiseWithoutAnIslandValueIsNotFp16) {
  const IslandElementwiseOperand fp32_value;
  for (const IslandElementwiseOp op : kIslandElementwiseOps) {
    SCOPED_TRACE(static_cast<int>(op));
    EXPECT_EQ(PlanIslandElementwise(op, fp32_value, fp32_value), Fp32Plan());
    EXPECT_EQ(PlanIslandElementwise(op, fp32_value, Fp32Constant(1.0f)),
              Fp32Plan());
    EXPECT_EQ(PlanIslandElementwise(op, Fp32Constant(1.0f), fp32_value),
              Fp32Plan());
    // A bound without an island value means nothing.
    IslandElementwiseOperand stray = fp32_value;
    stray.has_bound = true;
    stray.bound = 1.0f;
    EXPECT_EQ(PlanIslandElementwise(op, stray, stray), Fp32Plan());
  }
}

// An island value next to an FP32 value computed at run time: FP32, whatever
// the op and the bound.
TEST(Fp16IslandsTest, ElementwiseWithARunTimeFp32OperandIsNotFp16) {
  const IslandElementwiseOperand fp32_value;
  for (const IslandElementwiseOp op : kIslandElementwiseOps) {
    SCOPED_TRACE(static_cast<int>(op));
    EXPECT_EQ(PlanIslandElementwise(op, IslandValue(), fp32_value), Fp32Plan());
    EXPECT_EQ(PlanIslandElementwise(op, fp32_value, IslandValue()), Fp32Plan());
    EXPECT_EQ(PlanIslandElementwise(op, BoundedIslandValue(1.0f), fp32_value),
              Fp32Plan());
    EXPECT_EQ(PlanIslandElementwise(op, fp32_value, BoundedIslandValue(1.0f)),
              Fp32Plan());
  }
}

// Two island values: FP16 for ADD, SUB, MAXIMUM, MINIMUM; for MUL only next
// to a value bounded by 1; never for DIV.
TEST(Fp16IslandsTest, ElementwiseOfTwoIslandValues) {
  for (const IslandElementwiseOp op :
       {IslandElementwiseOp::kAdd, IslandElementwiseOp::kSub,
        IslandElementwiseOp::kMaximum, IslandElementwiseOp::kMinimum}) {
    SCOPED_TRACE(static_cast<int>(op));
    EXPECT_EQ(PlanIslandElementwise(op, IslandValue(), IslandValue()),
              Fp16Plan());
    // No bound is derived for these, whatever the operands carry.
    EXPECT_EQ(PlanIslandElementwise(op, BoundedIslandValue(1.0f),
                                    BoundedIslandValue(2.0f)),
              Fp16Plan());
  }
  const IslandElementwiseOp mul = IslandElementwiseOp::kMul;
  // A square, or the product of two convolution results: unbounded.
  EXPECT_EQ(PlanIslandElementwise(mul, IslandValue(), IslandValue()),
            Fp32Plan());
  // Bounds above 1 do not help.
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(2.0f),
                                  BoundedIslandValue(1.5f)),
            Fp32Plan());
  EXPECT_EQ(PlanIslandElementwise(mul, IslandValue(), BoundedIslandValue(1.5f)),
            Fp32Plan());
  // SiLU: x * sigmoid(x), in either order; the product has the bound of x
  // when x has one.
  EXPECT_EQ(PlanIslandElementwise(mul, IslandValue(), BoundedIslandValue(1.0f)),
            Fp16Plan());
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(1.0f), IslandValue()),
            Fp16Plan());
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(300.0f),
                                  BoundedIslandValue(1.0f)),
            Fp16Plan(300.0f));
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(1.0f),
                                  BoundedIslandValue(300.0f)),
            Fp16Plan(300.0f));
  // Both bounded by 1: the smaller bound.
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(1.0f),
                                  BoundedIslandValue(0.5f)),
            Fp16Plan(0.5f));
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(0.25f),
                                  BoundedIslandValue(1.0f)),
            Fp16Plan(0.25f));
  // DIV, even by a value bounded by 1.
  const IslandElementwiseOp div = IslandElementwiseOp::kDiv;
  EXPECT_EQ(PlanIslandElementwise(div, IslandValue(), IslandValue()),
            Fp32Plan());
  EXPECT_EQ(PlanIslandElementwise(div, BoundedIslandValue(1.0f),
                                  BoundedIslandValue(1.0f)),
            Fp32Plan());
}

// An island value and a FLOAT32 constant.
TEST(Fp16IslandsTest, ElementwiseOfAnIslandValueAndAConstant) {
  for (const IslandElementwiseOp op :
       {IslandElementwiseOp::kAdd, IslandElementwiseOp::kSub}) {
    SCOPED_TRACE(static_cast<int>(op));
    // The bias of a norm, with and without a bound on the value, in either
    // order.
    EXPECT_EQ(PlanIslandElementwise(op, IslandValue(), Fp32Constant(3.0f)),
              Fp16Plan());
    EXPECT_EQ(PlanIslandElementwise(op, Fp32Constant(3.0f), IslandValue()),
              Fp16Plan());
    EXPECT_EQ(PlanIslandElementwise(op, BoundedIslandValue(100.0f),
                                    Fp32Constant(3.0f)),
              Fp16Plan(103.0f));
    EXPECT_EQ(PlanIslandElementwise(op, Fp32Constant(3.0f),
                                    BoundedIslandValue(100.0f)),
              Fp16Plan(103.0f));
    // A constant that does not convert to FP16.
    EXPECT_EQ(PlanIslandElementwise(op, IslandValue(),
                                    Fp32Constant(1e-6f, /*fits=*/false)),
              Fp32Plan());
    EXPECT_EQ(PlanIslandElementwise(op, BoundedIslandValue(1.0f),
                                    Fp32Constant(1e9f, /*fits=*/false)),
              Fp32Plan());
  }
  const IslandElementwiseOp mul = IslandElementwiseOp::kMul;
  // The affine weight of a norm over the result of its core (bound 2048):
  // FP16 while bound * max|c| is at most 65504.
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(2048.0f),
                                  Fp32Constant(4.0f)),
            Fp16Plan(8192.0f));
  EXPECT_EQ(PlanIslandElementwise(mul, Fp32Constant(4.0f),
                                  BoundedIslandValue(2048.0f)),
            Fp16Plan(8192.0f));
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(1.0f),
                                  Fp32Constant(65504.0f)),
            Fp16Plan(65504.0f));
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(2048.0f),
                                  Fp32Constant(31.984375f)),
            Fp16Plan(65504.0f));
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(2048.0f),
                                  Fp32Constant(32.0f)),
            Fp32Plan());
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(2.0f),
                                  Fp32Constant(65504.0f)),
            Fp32Plan());
  EXPECT_EQ(
      PlanIslandElementwise(mul, BoundedIslandValue(0.0f), Fp32Constant(4.0f)),
      Fp16Plan(0.0f));
  // A product with a constant needs a bound on the value: the result of a
  // convolution has none.
  EXPECT_EQ(PlanIslandElementwise(mul, IslandValue(), Fp32Constant(0.5f)),
            Fp32Plan());
  EXPECT_EQ(PlanIslandElementwise(mul, Fp32Constant(0.0f), IslandValue()),
            Fp32Plan());
  // A constant that does not fit, whatever the bound.
  EXPECT_EQ(PlanIslandElementwise(mul, BoundedIslandValue(1.0f),
                                  Fp32Constant(1e-6f, /*fits=*/false)),
            Fp32Plan());
  // A bound that is not a number never passes.
  EXPECT_EQ(
      PlanIslandElementwise(
          mul, BoundedIslandValue(std::numeric_limits<float>::quiet_NaN()),
          Fp32Constant(1.0f)),
      Fp32Plan());
  EXPECT_EQ(PlanIslandElementwise(
                mul, BoundedIslandValue(std::numeric_limits<float>::infinity()),
                Fp32Constant(1.0f)),
            Fp32Plan());
  // DIV, MAXIMUM and MINIMUM with a constant: FP32.
  for (const IslandElementwiseOp op :
       {IslandElementwiseOp::kDiv, IslandElementwiseOp::kMaximum,
        IslandElementwiseOp::kMinimum}) {
    SCOPED_TRACE(static_cast<int>(op));
    EXPECT_EQ(
        PlanIslandElementwise(op, BoundedIslandValue(1.0f), Fp32Constant(2.0f)),
        Fp32Plan());
    EXPECT_EQ(
        PlanIslandElementwise(op, Fp32Constant(2.0f), BoundedIslandValue(1.0f)),
        Fp32Plan());
  }
}

// The norm core of a group norm as an image decoder export writes it:
// a [1, 32, 16, 1024], m = MEAN(a, {2, 3}, keep_dims), d = SUB(a, m),
// sq = MUL(d, d), v = MEAN(sq, {2, 3}) without keep_dims, ADD(v, 1e-6),
// RESHAPE to [1, 32, 1, 1], RSQRT, MUL(d, r).
DiffusionNormCoreFacts NormCoreFacts() {
  DiffusionNormCoreFacts facts;
  facts.ops_in_order = true;
  facts.static_float32 = true;
  facts.input_runtime = true;
  facts.input_dims = {1, 32, 16, 1024};
  facts.mean_dims = {1, 32, 1, 1};
  facts.rsqrt_input_dims = {1, 32, 1, 1};
  facts.mean_of_input = true;
  facts.mean_axes = {2, 3};
  facts.mean_keep_dims = true;
  facts.difference_of_input_and_mean = true;
  facts.square = NormCoreSquare::kProductOfDifference;
  facts.variance_is_mean_of_square = true;
  facts.variance_axes = {2, 3};
  facts.epsilon_added = true;
  facts.epsilon = 1e-6f;
  facts.tail_reshapes = 1;
  facts.apply_is_product_of_difference_and_rsqrt = true;
  facts.mean_uses = 1;
  facts.difference_uses = 3;
  facts.square_uses = 1;
  facts.variance_uses = 1;
  facts.tail_uses = 1;
  facts.rsqrt_uses = 1;
  facts.no_fused_activation = true;
  return facts;
}

TEST(NormCoreTest, AcceptsTheFormsOfAnOpByOpNorm) {
  EXPECT_TRUE(AcceptsDiffusionNormCore(NormCoreFacts()));
  // The second MEAN keeps its dims: no RESHAPE in the tail.
  {
    auto f = NormCoreFacts();
    f.tail_reshapes = 0;
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
  }
  // SQUARED_DIFFERENCE(a, m) for the square: m has two readers, d one.
  {
    auto f = NormCoreFacts();
    f.square = NormCoreSquare::kSquaredDifference;
    f.mean_uses = 2;
    f.difference_uses = 1;
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
  }
  // The axes in another order, the two statistics in different orders.
  {
    auto f = NormCoreFacts();
    f.mean_axes = {3, 2};
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
    f.variance_axes = {3, 2};
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
  }
  // A layer norm over the last axis of [1, 256, 3072].
  {
    auto f = NormCoreFacts();
    f.input_dims = {1, 256, 3072};
    f.mean_dims = {1, 256, 1};
    f.rsqrt_input_dims = {1, 256, 1};
    f.mean_axes = {2};
    f.variance_axes = {2};
    f.tail_reshapes = 0;
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
  }
  // Statistics over three axes, frames included: [5, 32, 16, 1024].
  {
    auto f = NormCoreFacts();
    f.input_dims = {5, 32, 16, 1024};
    f.mean_dims = {1, 32, 1, 1};
    f.rsqrt_input_dims = {1, 32, 1, 1};
    f.mean_axes = {0, 2, 3};
    f.variance_axes = {0, 2, 3};
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
  }
  // An epsilon of 0, and the largest count a statistic may reduce.
  {
    auto f = NormCoreFacts();
    f.epsilon = 0.0f;
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
    f.input_dims = {1, 2, 1 << 15, 1 << 15};
    f.mean_dims = {1, 2, 1, 1};
    f.rsqrt_input_dims = {1, 2, 1, 1};
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
  }
}

// One requirement dropped at a time.
TEST(NormCoreTest, DeclinedOutsideTheForm) {
  using Facts = DiffusionNormCoreFacts;
  using Change = void (*)(Facts&);
  struct Case {
    const char* name;
    Change change;
  };
  const Case cases[] = {
      {"an op claimed by another lowering, or out of order",
       [](Facts& f) { f.ops_in_order = false; }},
      {"a tensor that is not static FLOAT32",
       [](Facts& f) { f.static_float32 = false; }},
      {"a constant input", [](Facts& f) { f.input_runtime = false; }},
      {"m is not MEAN(a)", [](Facts& f) { f.mean_of_input = false; }},
      {"the first MEAN does not keep its dims",
       [](Facts& f) { f.mean_keep_dims = false; }},
      {"d is not SUB(a, m)",
       [](Facts& f) { f.difference_of_input_and_mean = false; }},
      {"no square", [](Facts& f) { f.square = NormCoreSquare::kNone; }},
      {"v is not the MEAN of the square",
       [](Facts& f) { f.variance_is_mean_of_square = false; }},
      {"no epsilon", [](Facts& f) { f.epsilon_added = false; }},
      {"a negative epsilon", [](Facts& f) { f.epsilon = -1e-6f; }},
      {"an epsilon that is not a number",
       [](Facts& f) { f.epsilon = std::numeric_limits<float>::quiet_NaN(); }},
      {"an infinite epsilon",
       [](Facts& f) { f.epsilon = std::numeric_limits<float>::infinity(); }},
      {"two RESHAPE ops in the tail", [](Facts& f) { f.tail_reshapes = 2; }},
      {"the apply is not MUL(d, r)",
       [](Facts& f) { f.apply_is_product_of_difference_and_rsqrt = false; }},
      {"an intermediate tensor is an output of the subgraph",
       [](Facts& f) { f.intermediate_is_output = true; }},
      {"an op of the chain has a fused activation",
       [](Facts& f) { f.no_fused_activation = false; }},
      {"m has a second reader", [](Facts& f) { f.mean_uses = 2; }},
      {"m has no reader", [](Facts& f) { f.mean_uses = 0; }},
      {"d has a fourth reader", [](Facts& f) { f.difference_uses = 4; }},
      {"d is read by the square once", [](Facts& f) { f.difference_uses = 2; }},
      {"sq has a second reader", [](Facts& f) { f.square_uses = 2; }},
      {"v has a second reader", [](Facts& f) { f.variance_uses = 2; }},
      {"a tail tensor has a second reader", [](Facts& f) { f.tail_uses = 2; }},
      {"no tail tensor", [](Facts& f) { f.tail_uses = 0; }},
      {"r has a second reader", [](Facts& f) { f.rsqrt_uses = 2; }},
      {"no axes",
       [](Facts& f) {
         f.mean_axes.clear();
         f.variance_axes.clear();
       }},
      {"the variance over other axes", [](Facts& f) { f.variance_axes = {3}; }},
      {"the variance over more axes",
       [](Facts& f) { f.variance_axes = {1, 2, 3}; }},
      {"an axis twice", [](Facts& f) { f.mean_axes = {2, 2, 3}; }},
      {"an axis twice in the variance",
       [](Facts& f) { f.variance_axes = {2, 3, 3}; }},
      {"an axis beyond the rank",
       [](Facts& f) {
         f.mean_axes = {2, 4};
         f.variance_axes = {2, 4};
       }},
      {"a negative axis",
       [](Facts& f) {
         f.mean_axes = {-1, 2};
         f.variance_axes = {-1, 2};
       }},
      {"m of another shape", [](Facts& f) { f.mean_dims = {1, 32, 16, 1}; }},
      {"m of another rank", [](Facts& f) { f.mean_dims = {1, 32}; }},
      {"the operand of the RSQRT is not of the shape of m",
       [](Facts& f) { f.rsqrt_input_dims = {1, 32}; }},
      {"the operand of the RSQRT has other sizes",
       [](Facts& f) { f.rsqrt_input_dims = {1, 1, 32, 1}; }},
      {"an empty input",
       [](Facts& f) {
         f.input_dims = {1, 0, 16, 1024};
         f.mean_dims = {1, 0, 1, 1};
         f.rsqrt_input_dims = {1, 0, 1, 1};
       }},
      {"a scalar input",
       [](Facts& f) {
         f.input_dims = {};
         f.mean_dims = {};
         f.rsqrt_input_dims = {};
       }},
      {"a statistic over more than 2^30 elements",
       [](Facts& f) {
         f.input_dims = {1, 2, (1 << 15) + 1, 1 << 15};
         f.mean_dims = {1, 2, 1, 1};
         f.rsqrt_input_dims = {1, 2, 1, 1};
       }},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    Facts facts = NormCoreFacts();
    ASSERT_TRUE(AcceptsDiffusionNormCore(facts));
    c.change(facts);
    EXPECT_FALSE(AcceptsDiffusionNormCore(facts));
  }
  // The readers of the SQUARED_DIFFERENCE form are not those of the product
  // form, and the reverse.
  {
    Facts f = NormCoreFacts();
    f.square = NormCoreSquare::kSquaredDifference;
    EXPECT_FALSE(AcceptsDiffusionNormCore(f));
    f.mean_uses = 2;
    EXPECT_FALSE(AcceptsDiffusionNormCore(f));
    f.difference_uses = 1;
    EXPECT_TRUE(AcceptsDiffusionNormCore(f));
    f.square = NormCoreSquare::kProductOfDifference;
    EXPECT_FALSE(AcceptsDiffusionNormCore(f));
  }
  // Nothing matched: the default facts.
  EXPECT_FALSE(AcceptsDiffusionNormCore(Facts()));
}

// NCHW twins: default ON in schema v14 for FP16-CONV_2D subgraphs without
// axis-0 rank-4 float frame re-indexing; "1" forces on for any CONV_2D
// subgraph, "0" forces off, unknown warns and uses auto.
TEST(NchwTwinsTest, OnOnlyForOneUnderDiffusionWithFp32Activations) {
  using Setting = DiffusionNchwTwinsSetting;
  const DiffusionActivations fp32 = DiffusionActivations::kFloat32;

  // ParseDiffusionNchwTwins table.
  for (const char* def : {static_cast<const char*>(nullptr), ""}) {
    const auto c = ParseDiffusionNchwTwins(def);
    EXPECT_EQ(c.setting, Setting::kAuto);
    EXPECT_TRUE(c.recognized);
  }
  {
    const auto c = ParseDiffusionNchwTwins("1");
    EXPECT_EQ(c.setting, Setting::kOn);
    EXPECT_TRUE(c.recognized);
  }
  {
    const auto c = ParseDiffusionNchwTwins("0");
    EXPECT_EQ(c.setting, Setting::kOff);
    EXPECT_TRUE(c.recognized);
  }
  for (const char* bad : {"2", "11", "true", " 1", "1 "}) {
    const auto c = ParseDiffusionNchwTwins(bad);
    EXPECT_EQ(c.setting, Setting::kAuto) << bad;
    EXPECT_FALSE(c.recognized) << bad;
  }

  // Frame-reindexing SLICE and CONCATENATION predicates.
  EXPECT_TRUE(IsFrameReindexingSlice(true, {5, 32, 32, 16}, {4, 32, 32, 16}));
  EXPECT_TRUE(
      IsFrameReindexingSlice(true, {5, 32, 32, 16}, {1, 32, 32, 16}, 4));
  EXPECT_FALSE(IsFrameReindexingSlice(true, {1, 32, 32, 16}, {1, 32, 32, 8}));
  EXPECT_FALSE(IsFrameReindexingSlice(true, {4, 32, 32, 16}, {4, 32, 32, 8}));
  EXPECT_FALSE(IsFrameReindexingSlice(false, {5, 32, 32, 16}, {4, 32, 32, 16}));
  EXPECT_FALSE(IsFrameReindexingSlice(true, {5, 32, 16}, {4, 32, 16}));

  EXPECT_TRUE(IsFrameReindexingConcat(true, 0, {5, 32, 32, 16}));
  EXPECT_TRUE(IsFrameReindexingConcat(true, -4, {2, 32, 32, 16}));
  EXPECT_TRUE(IsFrameReindexingConcat(true, 0, {1, 32, 32, 16}, true));
  EXPECT_FALSE(IsFrameReindexingConcat(true, 0, {1, 32, 32, 16}, false));
  EXPECT_FALSE(IsFrameReindexingConcat(true, 3, {5, 32, 32, 32}, true));
  EXPECT_FALSE(IsFrameReindexingConcat(true, -1, {5, 32, 32, 32}, true));
  EXPECT_FALSE(IsFrameReindexingConcat(true, 1, {5, 32, 32, 16}, true));
  EXPECT_FALSE(IsFrameReindexingConcat(false, 0, {5, 32, 32, 16}));
  EXPECT_FALSE(IsFrameReindexingConcat(true, 0, {5, 32, 16}));

  // UseDiffusionNchwTwins truth table over subgraph facts.
  const DiffusionNchwTwinsFacts image_dec{/*has_conv2d=*/true,
                                          /*has_fp16_conv2d=*/true,
                                          /*has_frame_reindexing=*/false};
  const DiffusionNchwTwinsFacts video_dec{/*has_conv2d=*/true,
                                          /*has_fp16_conv2d=*/true,
                                          /*has_frame_reindexing=*/true};
  const DiffusionNchwTwinsFacts fp32_conv{/*has_conv2d=*/true,
                                          /*has_fp16_conv2d=*/false,
                                          /*has_frame_reindexing=*/false};
  const DiffusionNchwTwinsFacts no_conv{/*has_conv2d=*/false,
                                        /*has_fp16_conv2d=*/false,
                                        /*has_frame_reindexing=*/false};

  EXPECT_TRUE(UseDiffusionNchwTwins("diffusion", fp32, nullptr, image_dec));
  EXPECT_TRUE(UseDiffusionNchwTwins("diffusion", fp32, "", image_dec));
  EXPECT_TRUE(UseDiffusionNchwTwins("diffusion", fp32, "1", image_dec));
  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", fp32, "0", image_dec));
  EXPECT_TRUE(UseDiffusionNchwTwins("diffusion", fp32, "unknown", image_dec));

  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", fp32, nullptr, video_dec));
  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", fp32, "0", video_dec));
  EXPECT_TRUE(UseDiffusionNchwTwins("diffusion", fp32, "1", video_dec));

  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", fp32, nullptr, fp32_conv));
  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", fp32, "0", fp32_conv));
  EXPECT_TRUE(UseDiffusionNchwTwins("diffusion", fp32, "1", fp32_conv));

  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", fp32, nullptr, no_conv));
  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", fp32, "1", no_conv));

  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", DiffusionActivations::kFp16,
                                     nullptr, image_dec));
  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", DiffusionActivations::kFp16,
                                     "1", image_dec));
  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", DiffusionActivations::kBf16,
                                     nullptr, image_dec));
  EXPECT_FALSE(UseDiffusionNchwTwins("diffusion", DiffusionActivations::kBf16,
                                     "1", image_dec));
  for (const char* policy :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4",
        "qwen3_5", "compute", "Diffusion", "diffusion "}) {
    SCOPED_TRACE(policy == nullptr ? "<unset>" : policy);
    for (const DiffusionActivations activations :
         {DiffusionActivations::kFloat32, DiffusionActivations::kFp16,
          DiffusionActivations::kBf16}) {
      EXPECT_FALSE(
          UseDiffusionNchwTwins(policy, activations, nullptr, image_dec));
      EXPECT_FALSE(UseDiffusionNchwTwins(policy, activations, "1", image_dec));
    }
  }
}

// Only the two permutations between NHWC and NCHW concern twins.
TEST(NchwTwinsTest, ClassifiesTheTransposesBetweenTheLayouts) {
  EXPECT_EQ(ClassifyTwinTranspose({0, 3, 1, 2}), TwinTranspose::kToNchw);
  EXPECT_EQ(ClassifyTwinTranspose({0, 2, 3, 1}), TwinTranspose::kToNhwc);
  // Every other permutation of four axes.
  std::vector<int32_t> permutation = {0, 1, 2, 3};
  int others = 0;
  do {
    if (permutation == std::vector<int32_t>{0, 3, 1, 2} ||
        permutation == std::vector<int32_t>{0, 2, 3, 1}) {
      continue;
    }
    ++others;
    EXPECT_EQ(ClassifyTwinTranspose(permutation), TwinTranspose::kOther);
  } while (std::next_permutation(permutation.begin(), permutation.end()));
  EXPECT_EQ(others, 22);
  // Other ranks, and what is not a permutation.
  EXPECT_EQ(ClassifyTwinTranspose({}), TwinTranspose::kOther);
  EXPECT_EQ(ClassifyTwinTranspose({0, 2, 1}), TwinTranspose::kOther);
  EXPECT_EQ(ClassifyTwinTranspose({0, 3, 1, 2, 4}), TwinTranspose::kOther);
  EXPECT_EQ(ClassifyTwinTranspose({0, 1, 4, 2, 3}), TwinTranspose::kOther);
  EXPECT_EQ(ClassifyTwinTranspose({0, 3, 1, 1}), TwinTranspose::kOther);
}

// The two mappings are those of the permutation {0, 3, 1, 2}: axis `a` of the
// NHWC tensor is axis NhwcAxisInNchw(a) of the twin.
TEST(NchwTwinsTest, AxesAndShapesOfATwin) {
  EXPECT_EQ(NhwcAxisInNchw(0), 0);
  EXPECT_EQ(NhwcAxisInNchw(1), 2);
  EXPECT_EQ(NhwcAxisInNchw(2), 3);
  EXPECT_EQ(NhwcAxisInNchw(3), 1);
  EXPECT_EQ(NhwcAxisInNchw(4), -1);
  EXPECT_EQ(NhwcAxisInNchw(-1), -1);
  EXPECT_THAT(NhwcToNchw({1, 64, 32, 128}), ElementsAre(1, 128, 64, 32));
  EXPECT_THAT(NhwcToNchw({0, 0, 16, 0}), ElementsAre(0, 0, 0, 16));
  EXPECT_THAT(NhwcToNchw({1, 64, 128}), IsEmpty());
  EXPECT_THAT(NhwcToNchw({1, 2, 3, 4, 5}), IsEmpty());
  EXPECT_THAT(NhwcToNchw({}), IsEmpty());
  // One describes the other: the size of axis a moves to NhwcAxisInNchw(a).
  const std::vector<int64_t> nhwc = {5, 7, 11, 13};
  const std::vector<int64_t> nchw = NhwcToNchw(nhwc);
  for (int axis = 0; axis < 4; ++axis) {
    EXPECT_EQ(nchw[NhwcAxisInNchw(axis)], nhwc[axis]) << axis;
  }
}

TwinElementwiseOperand TwinnedOperand(std::vector<int64_t> dims) {
  TwinElementwiseOperand operand;
  operand.twinned = true;
  operand.dims = std::move(dims);
  return operand;
}

TwinElementwiseOperand OneElementConstant(std::vector<int64_t> dims = {}) {
  TwinElementwiseOperand operand;
  operand.one_element_constant = true;
  operand.dims = std::move(dims);
  return operand;
}

TwinElementwiseOperand NhwcOperand(std::vector<int64_t> dims) {
  TwinElementwiseOperand operand;
  operand.dims = std::move(dims);
  return operand;
}

TEST(NchwTwinsTest, ElementwiseOnTwinsOfOneShapeOrWithAOneElementConstant) {
  const std::vector<int64_t> dims = {1, 64, 64, 128};
  // The residual add and the SiLU product.
  EXPECT_TRUE(
      TwinElementwiseOnTwins(TwinnedOperand(dims), TwinnedOperand(dims)));
  // A constant of one element of rank at most 4, on either side.
  for (const std::vector<int64_t>& scalar_dims :
       {std::vector<int64_t>{}, {1}, {1, 1}, {1, 1, 1}, {1, 1, 1, 1}}) {
    EXPECT_TRUE(TwinElementwiseOnTwins(TwinnedOperand(dims),
                                       OneElementConstant(scalar_dims)))
        << scalar_dims.size();
    EXPECT_TRUE(TwinElementwiseOnTwins(OneElementConstant(scalar_dims),
                                       TwinnedOperand(dims)))
        << scalar_dims.size();
  }
  // A one-element constant of rank above 4 would raise the result's rank past
  // 4, so it cannot stay an NCHW twin.
  for (const std::vector<int64_t>& high_rank_dims :
       {std::vector<int64_t>{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}}) {
    EXPECT_FALSE(TwinElementwiseOnTwins(TwinnedOperand(dims),
                                        OneElementConstant(high_rank_dims)))
        << high_rank_dims.size();
    EXPECT_FALSE(TwinElementwiseOnTwins(OneElementConstant(high_rank_dims),
                                        TwinnedOperand(dims)))
        << high_rank_dims.size();
  }
  // A broadcast between twins would read the axes of the other layout.
  EXPECT_FALSE(TwinElementwiseOnTwins(TwinnedOperand(dims),
                                      TwinnedOperand({1, 1, 1, 128})));
  EXPECT_FALSE(TwinElementwiseOnTwins(TwinnedOperand({1, 64, 64, 1}),
                                      TwinnedOperand(dims)));
  // An operand without a twin: computed at run time in NHWC, or a constant of
  // more than one element (the bias of a channel).
  EXPECT_FALSE(TwinElementwiseOnTwins(TwinnedOperand(dims), NhwcOperand(dims)));
  EXPECT_FALSE(TwinElementwiseOnTwins(NhwcOperand(dims), TwinnedOperand(dims)));
  EXPECT_FALSE(TwinElementwiseOnTwins(TwinnedOperand(dims),
                                      NhwcOperand({1, 1, 1, 128})));
  // No twin at all.
  EXPECT_FALSE(TwinElementwiseOnTwins(NhwcOperand(dims), NhwcOperand(dims)));
  EXPECT_FALSE(
      TwinElementwiseOnTwins(OneElementConstant(), OneElementConstant()));
  EXPECT_FALSE(TwinElementwiseOnTwins(NhwcOperand(dims), OneElementConstant()));
  // A twin is of rank 4.
  EXPECT_FALSE(TwinElementwiseOnTwins(TwinnedOperand({1, 64, 128}),
                                      TwinnedOperand({1, 64, 128})));
  EXPECT_FALSE(TwinElementwiseOnTwins(TwinnedOperand({1, 64, 128}),
                                      OneElementConstant()));
}

TEST(Fp16RuntimeFcTest, PredicateRequiresDiffusionFp32AttnSwitchAndFacts) {
  const Fp16RuntimeFcFacts valid{/*input_runtime_float32=*/true,
                                 /*weights_runtime_float32_rank2=*/true,
                                 /*output_float32=*/true,
                                 /*no_bias=*/true,
                                 /*no_fused_activation=*/true};

  // Switch is default ON; "0" rolls back.
  for (const char* on :
       {static_cast<const char*>(nullptr), "", "1", "2", "true"}) {
    EXPECT_TRUE(
        UseDiffusionFp16RuntimeFc("diffusion", false, nullptr, on, valid))
        << (on == nullptr ? "<unset>" : on);
  }
  EXPECT_FALSE(
      UseDiffusionFp16RuntimeFc("diffusion", false, nullptr, "0", valid));

  // Enabled when FP16_ATTENTION is unset, empty, or non-zero.
  for (const char* attn :
       {static_cast<const char*>(nullptr), "", "1", "true"}) {
    EXPECT_TRUE(
        UseDiffusionFp16RuntimeFc("diffusion", false, attn, nullptr, valid))
        << (attn == nullptr ? "<unset>" : attn);
  }
  // Disabled when FP16_ATTENTION=0.
  EXPECT_FALSE(
      UseDiffusionFp16RuntimeFc("diffusion", false, "0", nullptr, valid));
  EXPECT_FALSE(UseDiffusionFp16RuntimeFc("diffusion", false, "0", "1", valid));

  // Disabled under 16-bit activations or any other policy.
  EXPECT_FALSE(
      UseDiffusionFp16RuntimeFc("diffusion", true, nullptr, nullptr, valid));
  EXPECT_FALSE(
      UseDiffusionFp16RuntimeFc("diffusion", true, nullptr, "1", valid));
  for (const char* policy :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(
        UseDiffusionFp16RuntimeFc(policy, false, nullptr, nullptr, valid))
        << (policy == nullptr ? "<unset>" : policy);
  }

  // Each fact is required.
  {
    Fp16RuntimeFcFacts f = valid;
    f.input_runtime_float32 = false;
    EXPECT_FALSE(
        UseDiffusionFp16RuntimeFc("diffusion", false, nullptr, nullptr, f));
  }
  {
    Fp16RuntimeFcFacts f = valid;
    f.weights_runtime_float32_rank2 = false;
    EXPECT_FALSE(
        UseDiffusionFp16RuntimeFc("diffusion", false, nullptr, nullptr, f));
  }
  {
    Fp16RuntimeFcFacts f = valid;
    f.output_float32 = false;
    EXPECT_FALSE(
        UseDiffusionFp16RuntimeFc("diffusion", false, nullptr, nullptr, f));
  }
  {
    Fp16RuntimeFcFacts f = valid;
    f.no_bias = false;
    EXPECT_FALSE(
        UseDiffusionFp16RuntimeFc("diffusion", false, nullptr, nullptr, f));
  }
  {
    Fp16RuntimeFcFacts f = valid;
    f.no_fused_activation = false;
    EXPECT_FALSE(
        UseDiffusionFp16RuntimeFc("diffusion", false, nullptr, nullptr, f));
  }
}

TEST(DiffusionGroupNormTest, PlanModeFollowsSwitchAndIslandsGate) {
  using Mode = DiffusionGroupNormMode;
  const auto fp32 = DiffusionActivations::kFloat32;

  // Recognized values: unset, empty, and "native" -> kNative; "core" -> kCore;
  // "native32" -> kNative32.
  for (const char* def : {static_cast<const char*>(nullptr), "", "native"}) {
    const auto choice = ParseDiffusionGroupNorm(def);
    EXPECT_EQ(choice.mode, Mode::kNative) << (def == nullptr ? "<unset>" : def);
    EXPECT_TRUE(choice.recognized) << (def == nullptr ? "<unset>" : def);
    EXPECT_EQ(PlanDiffusionGroupNorm("diffusion", fp32, nullptr, nullptr, def),
              Mode::kNative)
        << (def == nullptr ? "<unset>" : def);
  }
  {
    const auto choice = ParseDiffusionGroupNorm("core");
    EXPECT_EQ(choice.mode, Mode::kCore);
    EXPECT_TRUE(choice.recognized);
    EXPECT_EQ(
        PlanDiffusionGroupNorm("diffusion", fp32, nullptr, nullptr, "core"),
        Mode::kCore);
  }
  {
    const auto choice = ParseDiffusionGroupNorm("native32");
    EXPECT_EQ(choice.mode, Mode::kNative32);
    EXPECT_TRUE(choice.recognized);
    EXPECT_EQ(
        PlanDiffusionGroupNorm("diffusion", fp32, nullptr, nullptr, "native32"),
        Mode::kNative32);
  }

  // Unrecognized values (including removed stats/stats1) report
  // recognized=false and fall back to the default (kNative).
  for (const char* unknown : {"stats", "stats1", "0", "1", "unknown"}) {
    const auto choice = ParseDiffusionGroupNorm(unknown);
    EXPECT_EQ(choice.mode, Mode::kNative) << unknown;
    EXPECT_FALSE(choice.recognized) << unknown;
    EXPECT_EQ(
        PlanDiffusionGroupNorm("diffusion", fp32, nullptr, nullptr, unknown),
        Mode::kNative)
        << unknown;
  }

  // Disabled (returns kCore) when FP16_ISLANDS=0, FP16_CONV=0, 16-bit
  // activations, or other policies.
  for (const char* mode :
       {static_cast<const char*>(nullptr), "native", "native32"}) {
    const char* label = mode == nullptr ? "<unset>" : mode;
    EXPECT_EQ(PlanDiffusionGroupNorm("diffusion", fp32, nullptr, "0", mode),
              Mode::kCore)
        << label;
    EXPECT_EQ(PlanDiffusionGroupNorm("diffusion", fp32, "0", nullptr, mode),
              Mode::kCore)
        << label;
    EXPECT_EQ(PlanDiffusionGroupNorm("diffusion", DiffusionActivations::kFp16,
                                     nullptr, nullptr, mode),
              Mode::kCore)
        << label;
    EXPECT_EQ(PlanDiffusionGroupNorm("diffusion", DiffusionActivations::kBf16,
                                     nullptr, nullptr, mode),
              Mode::kCore)
        << label;
    for (const char* policy :
         {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
      EXPECT_EQ(PlanDiffusionGroupNorm(policy, fp32, nullptr, nullptr, mode),
                Mode::kCore)
          << label;
    }
  }
}

DiffusionSpatialGroupNormFacts ValidSpatialGroupNormFacts() {
  DiffusionSpatialGroupNormFacts facts;
  facts.ops_in_order = true;
  facts.static_float32 = true;
  facts.input_runtime = true;
  facts.x_dims = {1, 512, 32, 32};
  facts.a_dims = {1, 32, 16, 1024};
  facts.out_dims = {1, 512, 32, 32};
  facts.core_axes_mask = (uint32_t{1} << 2) | (uint32_t{1} << 3);
  facts.lead_output_uses = 2;
  facts.core_input_uses = 2;
  facts.apply_output_uses = 1;
  return facts;
}

TEST(DiffusionGroupNormTest, SpatialPredicateAcceptsValidShapesAndGroups) {
  // Standard 32-group GroupNorm.
  EXPECT_THAT(AcceptsDiffusionSpatialGroupNorm(ValidSpatialGroupNormFacts()),
              Optional(DiffusionSpatialGroupNormPlan{32, 16}));

  // Single group (G = 1), instance norm (G = C), batch N > 1, non-square HxW,
  // and SQUARED_DIFFERENCE core (3 input uses).
  {
    auto f = ValidSpatialGroupNormFacts();
    f.x_dims = {2, 64, 16, 24};
    f.a_dims = {2, 1, 64, 384};
    f.out_dims = f.x_dims;
    f.lead_output_uses = 3;
    f.core_input_uses = 3;
    EXPECT_THAT(AcceptsDiffusionSpatialGroupNorm(f),
                Optional(DiffusionSpatialGroupNormPlan{1, 64}));
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.x_dims = {1, 128, 8, 8};
    f.a_dims = {1, 128, 1, 64};
    f.out_dims = f.x_dims;
    EXPECT_THAT(AcceptsDiffusionSpatialGroupNorm(f),
                Optional(DiffusionSpatialGroupNormPlan{128, 1}));
  }
}

TEST(DiffusionGroupNormTest, SpatialPredicateRejectsMismatchesAndExtraUses) {
  // Wrong axes.
  for (const uint32_t bad_axes :
       {uint32_t{0}, uint32_t{1} << 2, uint32_t{1} << 3,
        (uint32_t{1} << 1) | (uint32_t{1} << 2) | (uint32_t{1} << 3)}) {
    auto f = ValidSpatialGroupNormFacts();
    f.core_axes_mask = bad_axes;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt) << bad_axes;
  }

  // Shape mismatches: N, G*(C/G) != C, H*W != a[3], trailing RESHAPE != x,
  // non-4D tensors, non-positive dims, and H*W overflow.
  {
    auto f = ValidSpatialGroupNormFacts();
    f.a_dims = {2, 32, 16, 1024};
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.a_dims = {1, 16, 16, 1024};
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.a_dims = {1, 32, 16, 512};
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.out_dims = {1, 32, 32, 512};
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.out_dims = {1, 512, 1024};
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.x_dims = {1, 512, 1024};
    f.out_dims = f.x_dims;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.x_dims = {1, 512, 0, 32};
    f.a_dims = {1, 32, 16, 0};
    f.out_dims = f.x_dims;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.x_dims = {1, 4, int64_t{1} << 40, int64_t{1} << 40};
    f.a_dims = {1, 2, 2, 1};
    f.out_dims = f.x_dims;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }

  // Second consumer of the core's output, or core output is a subgraph output.
  {
    auto f = ValidSpatialGroupNormFacts();
    f.apply_output_uses = 2;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.apply_output_is_subgraph_output = true;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }

  // Extra consumer of the leading RESHAPE's output, or it is a subgraph output.
  {
    auto f = ValidSpatialGroupNormFacts();
    f.lead_output_uses = 3;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.lead_output_is_subgraph_output = true;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }

  // Ordering, dtype, runtime flags.
  {
    auto f = ValidSpatialGroupNormFacts();
    f.ops_in_order = false;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.static_float32 = false;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
  {
    auto f = ValidSpatialGroupNormFacts();
    f.input_runtime = false;
    EXPECT_EQ(AcceptsDiffusionSpatialGroupNorm(f), std::nullopt);
  }
}

TEST(DiffusionHalfScoresTest, SwitchGateRequiresDiffusionFp32AttnAndOne) {
  // Default ON under diffusion + FP32 activations + FP16_ATTENTION; "0" rolls
  // back.
  for (const char* on :
       {static_cast<const char*>(nullptr), "", "1", "2", "true"}) {
    EXPECT_TRUE(UseDiffusionHalfScores("diffusion", false, nullptr, on))
        << (on == nullptr ? "<unset>" : on);
  }
  EXPECT_FALSE(UseDiffusionHalfScores("diffusion", false, nullptr, "0"));
  for (const char* attn : {static_cast<const char*>(nullptr), "", "1"}) {
    EXPECT_TRUE(UseDiffusionHalfScores("diffusion", false, attn, nullptr));
  }
  EXPECT_FALSE(UseDiffusionHalfScores("diffusion", false, "0", nullptr));
  EXPECT_FALSE(UseDiffusionHalfScores("diffusion", false, "0", "1"));
  EXPECT_FALSE(UseDiffusionHalfScores("diffusion", true, nullptr, nullptr));
  EXPECT_FALSE(UseDiffusionHalfScores("diffusion", true, nullptr, "1"));
  for (const char* policy :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(UseDiffusionHalfScores(policy, false, nullptr, nullptr));
    EXPECT_FALSE(UseDiffusionHalfScores(policy, false, nullptr, "1"));
  }
}

TEST(DiffusionHalfScoresTest, ChainPredicateAndMaskConversion) {
  auto valid = []() {
    DiffusionHalfScoresFacts f;
    f.ops_in_order = true;
    f.p1_fp16_attention = true;
    f.p2_fp16_attention = true;
    f.static_float32_chain = true;
    f.softmax_beta_one = true;
    f.single_consumer_chain = true;
    return f;
  };

  // Absent, constant, and runtime masks all accepted when valid.
  for (const HalfScoresMaskKind kind :
       {HalfScoresMaskKind::kNone, HalfScoresMaskKind::kConstant,
        HalfScoresMaskKind::kRuntime}) {
    auto f = valid();
    f.mask_kind = kind;
    f.mask_valid = true;
    EXPECT_TRUE(AcceptsDiffusionHalfScores(f));
  }
  // Optional scale mul accepted when scale fits FP16, rejected otherwise.
  {
    auto f = valid();
    f.has_scale_mul = true;
    f.scale_fits_fp16 = true;
    EXPECT_TRUE(AcceptsDiffusionHalfScores(f));
    f.scale_fits_fp16 = false;
    EXPECT_FALSE(AcceptsDiffusionHalfScores(f));
  }
  // Invalid mask rejects when mask is present, ignored when kNone.
  {
    auto f = valid();
    f.mask_kind = HalfScoresMaskKind::kConstant;
    f.mask_valid = false;
    EXPECT_FALSE(AcceptsDiffusionHalfScores(f));
    f.mask_kind = HalfScoresMaskKind::kRuntime;
    EXPECT_FALSE(AcceptsDiffusionHalfScores(f));
    f.mask_kind = HalfScoresMaskKind::kNone;
    EXPECT_TRUE(AcceptsDiffusionHalfScores(f));
  }
  // Every required boolean rejects when false (second consumer / subgraph
  // output on path -> single_consumer_chain=false, etc.).
  for (int i = 0; i < 6; ++i) {
    auto f = valid();
    switch (i) {
      case 0:
        f.ops_in_order = false;
        break;
      case 1:
        f.p1_fp16_attention = false;
        break;
      case 2:
        f.p2_fp16_attention = false;
        break;
      case 3:
        f.static_float32_chain = false;
        break;
      case 4:
        f.softmax_beta_one = false;
        break;
      case 5:
        f.single_consumer_chain = false;
        break;
    }
    EXPECT_FALSE(AcceptsDiffusionHalfScores(f)) << "case=" << i;
  }

  // Host constant mask conversion clamps below -65504 and rejects NaN / >
  // 65504.
  const float src[] = {0.0f, -10.0f, -65504.0f, -1e9f, -1e30f};
  uint16_t dst[5] = {};
  ASSERT_TRUE(ConvertMaskFloat32ToHalfBits(src, 5, dst));
  EXPECT_EQ(HalfBitsToFloat(dst[0]), 0.0f);
  EXPECT_EQ(HalfBitsToFloat(dst[1]), -10.0f);
  EXPECT_EQ(HalfBitsToFloat(dst[2]), -65504.0f);
  EXPECT_EQ(HalfBitsToFloat(dst[3]), -65504.0f);
  EXPECT_EQ(HalfBitsToFloat(dst[4]), -65504.0f);

  const float bad_pos[] = {0.0f, 70000.0f};
  EXPECT_FALSE(ConvertMaskFloat32ToHalfBits(bad_pos, 2, dst));
  const float bad_nan[] = {std::numeric_limits<float>::quiet_NaN()};
  EXPECT_FALSE(ConvertMaskFloat32ToHalfBits(bad_nan, 1, dst));
  const float bad_inf[] = {-std::numeric_limits<float>::infinity()};
  EXPECT_FALSE(ConvertMaskFloat32ToHalfBits(bad_inf, 1, dst));
}

TEST(DiffusionNarrowProductsTest, PlanNarrowPredicateAndFp8RowRequantize) {
  const auto fp32 = DiffusionActivations::kFloat32;
  for (const char* off :
       {static_cast<const char*>(nullptr), "", "0", "1", "fp16", "INT8"}) {
    EXPECT_EQ(PlanDiffusionNarrowProducts("diffusion", fp32, off),
              DiffusionNarrowProducts::kOff);
  }
  EXPECT_EQ(PlanDiffusionNarrowProducts("diffusion", fp32, "int8"),
            DiffusionNarrowProducts::kInt8);
  EXPECT_EQ(PlanDiffusionNarrowProducts("diffusion", fp32, "fp8"),
            DiffusionNarrowProducts::kFp8);
  EXPECT_EQ(PlanDiffusionNarrowProducts("diffusion",
                                        DiffusionActivations::kFp16, "int8"),
            DiffusionNarrowProducts::kOff);
  EXPECT_EQ(PlanDiffusionNarrowProducts("diffusion",
                                        DiffusionActivations::kBf16, "fp8"),
            DiffusionNarrowProducts::kOff);
  EXPECT_EQ(PlanDiffusionNarrowProducts("all", fp32, "int8"),
            DiffusionNarrowProducts::kOff);

  // Narrow predicate: rows <= cols and input_fc_consumers == 1.
  EXPECT_TRUE(IsNarrowDiffusionProduct(3072, 3072, 1));
  EXPECT_TRUE(IsNarrowDiffusionProduct(3072, 9216, 1));
  EXPECT_FALSE(IsNarrowDiffusionProduct(9216, 3072, 1));
  EXPECT_FALSE(IsNarrowDiffusionProduct(3072, 3072, 2));
  EXPECT_FALSE(IsNarrowDiffusionProduct(3072, 9216, 0));
  EXPECT_FALSE(IsNarrowDiffusionProduct(0, 3072, 1));

  NarrowProductFacts facts;
  facts.input_runtime_float32 = true;
  facts.input_unquantized = true;
  facts.output_float32 = true;
  facts.output_unquantized = true;
  facts.weight_kind = Int8ProductWeightKind::kFloat16Dequant;
  facts.weight_rows = 256;
  facts.weight_cols = 512;
  facts.input_fc_consumers = 1;
  EXPECT_TRUE(AcceptsNarrowProduct("diffusion", fp32, "int8", facts));
  EXPECT_TRUE(AcceptsNarrowProduct("diffusion", fp32, "fp8", facts));
  EXPECT_FALSE(AcceptsNarrowProduct("diffusion", fp32, nullptr, facts));

  // Wide or shared-input or tiny (< 2^16) FCs reject.
  {
    auto f = facts;
    f.weight_rows = 512;
    f.weight_cols = 256;
    EXPECT_FALSE(AcceptsNarrowProduct("diffusion", fp32, "int8", f));
  }
  {
    auto f = facts;
    f.input_fc_consumers = 2;
    EXPECT_FALSE(AcceptsNarrowProduct("diffusion", fp32, "fp8", f));
  }
  {
    auto f = facts;
    f.weight_rows = 128;
    f.weight_cols = 256;
    EXPECT_FALSE(AcceptsNarrowProduct("diffusion", fp32, "int8", f));
  }

  // Host per-row FP8 weight conversion.
  const float row[] = {0.0f, -2.0f, 4.0f, 1.0f};
  uint8_t q[4] = {};
  const float scale = RequantizeRowToFp8E4M3Fn(row, 4, q);
  EXPECT_NEAR(scale, 4.0f / 448.0f, 1e-7f);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(Fp8E4M3FnBitsToFloat(q[i]) * scale, row[i], 0.08f * 4.0f);
  }
  const float zero_row[] = {0.0f, -0.0f, 0.0f};
  uint8_t zq[3] = {1, 2, 3};
  EXPECT_EQ(RequantizeRowToFp8E4M3Fn(zero_row, 3, zq), 1.0f);
  EXPECT_EQ(zq[0], 0);
  EXPECT_EQ(zq[1], 0);
  EXPECT_EQ(zq[2], 0);
}

TEST(FoldInt4WeightsTest, PredicateRequiresDiffusionAndExactOne) {
  EXPECT_STREQ(kDiffusionFoldInt4WeightsEnv,
               "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT4_WEIGHTS");
  EXPECT_TRUE(UseDiffusionFoldInt4Weights("diffusion", "1"));
  for (const char* off :
       {static_cast<const char*>(nullptr), "", "0", "2", "true", " 1"}) {
    EXPECT_FALSE(UseDiffusionFoldInt4Weights("diffusion", off))
        << (off == nullptr ? "<unset>" : off);
  }
  for (const char* policy :
       {static_cast<const char*>(nullptr), "", "all", "safe", "gemma4"}) {
    EXPECT_FALSE(UseDiffusionFoldInt4Weights(policy, "1"))
        << (policy == nullptr ? "<unset>" : policy);
  }
}

TEST(FoldInt4WeightsTest, HostFoldMatchesScalarReferenceAndHandlesEdges) {
  // 2 rows x 6 columns, block size 3 (exercises odd-column block edges,
  // odd/even nibble boundaries, zero scale, and extreme codes -8 and +7).
  const int8_t q_vals[12] = {
      -8, 7, -1,
      0,  7, -8,  // row 0: blk 0=[-8,7,-1], blk 1=[0,7,-8]
      7,  0, -8,
      -5, 3, 7,  // row 1: blk 0=[7,0,-8] (zero scale), blk 1=[-5,3,7]
  };
  std::vector<uint8_t> packed(6, 0);
  for (size_t i = 0; i < 12; ++i) {
    const uint8_t nib = static_cast<uint8_t>(q_vals[i]) & 0x0Fu;
    if (i % 2 == 0) {
      packed[i / 2] = nib;
    } else {
      packed[i / 2] |= static_cast<uint8_t>(nib << 4);
    }
  }
  const float scales[4] = {0.25f, 1.5f, 0.0f, 0.125f};
  std::vector<uint16_t> out(12, 0xFFFFu);
  ASSERT_TRUE(FoldBlockwiseInt4ToFp16Bits(packed.data(), /*rows=*/2,
                                          /*columns=*/6, /*block=*/3, scales,
                                          out.data()));
  for (int r = 0; r < 2; ++r) {
    for (int k = 0; k < 6; ++k) {
      const float expected =
          static_cast<float>(q_vals[r * 6 + k]) * scales[r * 2 + (k / 3)];
      EXPECT_EQ(out[r * 6 + k], FloatToHalfBits(expected))
          << "r=" << r << " k=" << k;
      if (scales[r * 2 + (k / 3)] == 0.0f) {
        EXPECT_FLOAT_EQ(HalfBitsToFloat(out[r * 6 + k]), 0.0f);
      }
    }
  }

  // Overflow past FP16 max (65504) or non-finite scale returns false.
  const float overflow_scales[4] = {0.25f, 9000.0f, 0.25f, 0.25f};  // -8*9000
  EXPECT_FALSE(FoldBlockwiseInt4ToFp16Bits(packed.data(), 2, 6, 3,
                                           overflow_scales, out.data()));
  const float nan_scales[4] = {0.25f, std::numeric_limits<float>::quiet_NaN(),
                               0.25f, 0.25f};
  EXPECT_FALSE(FoldBlockwiseInt4ToFp16Bits(packed.data(), 2, 6, 3, nan_scales,
                                           out.data()));
  // Invalid shapes return false.
  EXPECT_FALSE(
      FoldBlockwiseInt4ToFp16Bits(packed.data(), 2, 6, 4, scales, out.data()));
  EXPECT_FALSE(
      FoldBlockwiseInt4ToFp16Bits(packed.data(), 0, 6, 3, scales, out.data()));
}

}  // namespace
}  // namespace litert::nvidia
