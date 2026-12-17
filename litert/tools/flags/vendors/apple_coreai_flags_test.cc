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

#include "litert/tools/flags/vendors/apple_coreai_flags.h"

#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/marshalling.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_apple_coreai_options.h"
#include "litert/test/matchers.h"
#include "litert/tools/flags/options_parser_registry.h"

namespace litert::apple_coreai {
namespace {

using ::testing::HasSubstr;
using ::testing::litert::IsOkAndHolds;

using ComputeUnit = AppleCoreAiOptions::ComputeUnit;

constexpr absl::string_view kCacheDirectory = "/var/tmp/litert-coreai";

// Restores every Apple CoreAI flag to its default so tests stay independent.
class AppleCoreAiFlagsTest : public ::testing::Test {
 protected:
  void TearDown() override {
    absl::SetFlag(&FLAGS_apple_coreai_compute_unit, std::nullopt);
    absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory, "");
    absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, std::nullopt);
  }
};

TEST_F(AppleCoreAiFlagsTest, ComputeUnitFlagRejectsMalformedValues) {
  std::string error;
  ComputeUnit value = ComputeUnit::kAuto;

  EXPECT_FALSE(absl::ParseFlag("ane", &value, &error));
  EXPECT_THAT(error, HasSubstr("neural_engine"));
  EXPECT_FALSE(absl::ParseFlag("CPU", &value, &error));
  EXPECT_FALSE(absl::ParseFlag("", &value, &error));
  EXPECT_FALSE(absl::ParseFlag("+", &value, &error));
  // A failed parse leaves the output untouched.
  EXPECT_EQ(value, ComputeUnit::kAuto);
}

TEST_F(AppleCoreAiFlagsTest, ComputeUnitFlagRoundTrips) {
  struct Case {
    absl::string_view text;
    ComputeUnit value;
  };
  constexpr Case kCases[] = {
      {"auto", ComputeUnit::kAuto},
      {"cpu", ComputeUnit::kCpu},
      {"gpu", ComputeUnit::kGpu},
      {"neural_engine", ComputeUnit::kNeuralEngine},
  };
  for (const Case& c : kCases) {
    std::string error;
    ComputeUnit value;
    EXPECT_TRUE(absl::ParseFlag(c.text, &value, &error)) << c.text;
    EXPECT_EQ(value, c.value) << c.text;
    EXPECT_EQ(absl::UnparseFlag(value), c.text);
  }
}

TEST_F(AppleCoreAiFlagsTest, EmptyComputeUnitFlagIsUnset) {
  std::string error;
  std::optional<ComputeUnit> value = ComputeUnit::kGpu;
  EXPECT_TRUE(absl::ParseFlag("", &value, &error));
  EXPECT_EQ(value, std::nullopt);
  EXPECT_TRUE(absl::ParseFlag("cpu", &value, &error));
  EXPECT_EQ(value, ComputeUnit::kCpu);
}

TEST_F(AppleCoreAiFlagsTest, FlagDefaults) {
  EXPECT_EQ(absl::GetFlag(FLAGS_apple_coreai_compute_unit), std::nullopt);
  EXPECT_EQ(absl::GetFlag(FLAGS_apple_coreai_model_cache_directory), "");
  EXPECT_EQ(absl::GetFlag(FLAGS_apple_coreai_keep_model_cache), std::nullopt);
}

TEST_F(AppleCoreAiFlagsTest, UpdateFromFlagsAppliesDefaults) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetComputeUnit(), IsOkAndHolds(ComputeUnit::kAuto));
  EXPECT_THAT(options.GetModelCacheDirectory(), IsOkAndHolds(""));
  EXPECT_THAT(options.GetKeepModelCache(), IsOkAndHolds(false));
}

TEST_F(AppleCoreAiFlagsTest, UpdateFromFlagsAppliesComputeUnit) {
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, ComputeUnit::kNeuralEngine);
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetComputeUnit(),
              IsOkAndHolds(ComputeUnit::kNeuralEngine));
}

TEST_F(AppleCoreAiFlagsTest, UpdateFromFlagsAppliesModelCacheDirectory) {
  absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory,
                std::string(kCacheDirectory));
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetModelCacheDirectory(), IsOkAndHolds(kCacheDirectory));
  EXPECT_THAT(options.GetKeepModelCache(), IsOkAndHolds(true));
}

TEST_F(AppleCoreAiFlagsTest,
       UpdateFromFlagsExplicitKeepModelCacheOverridesDirectoryDefault) {
  absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory,
                std::string(kCacheDirectory));
  absl::SetFlag(&FLAGS_apple_coreai_keep_model_cache, false);
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetModelCacheDirectory(), IsOkAndHolds(kCacheDirectory));
  EXPECT_THAT(options.GetKeepModelCache(), IsOkAndHolds(false));
}

TEST_F(AppleCoreAiFlagsTest,
       UpdateFromFlagsLeavesExistingKeepModelCacheWhenUnset) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(options.SetKeepModelCache(true));
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetKeepModelCache(), IsOkAndHolds(true));
}

TEST_F(AppleCoreAiFlagsTest, UpdateFromFlagsLeavesExistingDirectoryWhenUnset) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(options.SetModelCacheDirectory(kCacheDirectory));
  // The flag is empty (default): programmatic configuration must survive.
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetModelCacheDirectory(), IsOkAndHolds(kCacheDirectory));
}

TEST_F(AppleCoreAiFlagsTest,
       UpdateFromFlagsLeavesExistingComputeUnitWhenUnset) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(options.SetComputeUnit(ComputeUnit::kNeuralEngine));
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetComputeUnit(),
              IsOkAndHolds(ComputeUnit::kNeuralEngine));
}

TEST_F(AppleCoreAiFlagsTest, UpdateFromFlagsOverridesComputeUnitWithAuto) {
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, ComputeUnit::kAuto);
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(options.SetComputeUnit(ComputeUnit::kNeuralEngine));
  LITERT_ASSERT_OK(UpdateAppleCoreAiOptionsFromFlags(options));
  EXPECT_THAT(options.GetComputeUnit(), IsOkAndHolds(ComputeUnit::kAuto));
}

TEST_F(AppleCoreAiFlagsTest, ParserIsRegisteredWithTheRegistry) {
  absl::SetFlag(&FLAGS_apple_coreai_compute_unit, ComputeUnit::kGpu);
  absl::SetFlag(&FLAGS_apple_coreai_model_cache_directory,
                std::string(kCacheDirectory));

  LITERT_ASSERT_OK_AND_ASSIGN(Options options, Options::Create());
  LITERT_ASSERT_OK(
      tools::OptionsParserRegistry::GetInstance().RunAllParsers(options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto& apple_coreai_options,
                              options.GetOptions<AppleCoreAiOptions>());
  EXPECT_THAT(apple_coreai_options.GetComputeUnit(),
              IsOkAndHolds(ComputeUnit::kGpu));
  EXPECT_THAT(apple_coreai_options.GetModelCacheDirectory(),
              IsOkAndHolds(kCacheDirectory));
}

}  // namespace
}  // namespace litert::apple_coreai
