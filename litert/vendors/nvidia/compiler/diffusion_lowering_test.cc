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

#include <cstdlib>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::IsEmpty;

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

}  // namespace
}  // namespace litert::nvidia
