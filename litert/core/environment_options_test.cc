// Copyright 2025 Google LLC.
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

#include "litert/core/environment_options.h"

#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/test/matchers.h"

namespace {

using testing::Eq;
using testing::Ne;
using testing::litert::IsError;

TEST(EnvironmentOptionsTest, SetGetStringOptionWorks) {
  LiteRtEnvironmentOptionsT options;
  constexpr const char* kStrValue = "string_value";
  LiteRtEnvOption env_option{/*tag=*/kLiteRtEnvOptionTagDispatchLibraryDir,
                             /*value=*/{/*type=*/kLiteRtAnyTypeString}};
  env_option.value.str_value = kStrValue;
  options.SetOption(env_option);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny stored_option,
      options.GetOption(kLiteRtEnvOptionTagDispatchLibraryDir));

  EXPECT_THAT(stored_option.type, Eq(kLiteRtAnyTypeString));
  EXPECT_THAT(stored_option.str_value, Ne(nullptr));
  EXPECT_THAT(stored_option.str_value, Ne(kStrValue));
}

TEST(EnvironmentOptionsTest, SetGetIntOptionWorks) {
  constexpr int kIntValue = 3;
  LiteRtEnvironmentOptionsT options;
  LiteRtEnvOption env_option{/*tag=*/kLiteRtEnvOptionTagOpenClDeviceId,
                             /*value=*/{/*type=*/kLiteRtAnyTypeInt}};
  env_option.value.int_value = kIntValue;
  options.SetOption(env_option);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny stored_option,
      options.GetOption(kLiteRtEnvOptionTagOpenClDeviceId));

  EXPECT_THAT(stored_option.type, Eq(kLiteRtAnyTypeInt));
  EXPECT_THAT(stored_option.int_value, Eq(kIntValue));
}

TEST(EnvironmentOptionsTest, SetGetMaxConfigsOptionWorks) {
  constexpr int kIntValue = 5;
  LiteRtEnvironmentOptionsT options;
  LiteRtEnvOption env_option{
      /*tag=*/kLiteRtEnvOptionTagCompilerCacheMaxConfigsPerModel,
      /*value=*/{/*type=*/kLiteRtAnyTypeInt}};
  env_option.value.int_value = kIntValue;
  options.SetOption(env_option);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny stored_option,
      options.GetOption(kLiteRtEnvOptionTagCompilerCacheMaxConfigsPerModel));

  EXPECT_THAT(stored_option.type, Eq(kLiteRtAnyTypeInt));
  EXPECT_THAT(stored_option.int_value, Eq(kIntValue));
}

TEST(EnvironmentOptionsTest, SetGetMaxTotalSizeOptionWorks) {
  constexpr int kIntValue = 1024;
  LiteRtEnvironmentOptionsT options;
  LiteRtEnvOption env_option{
      /*tag=*/kLiteRtEnvOptionTagCompilerCacheMaxTotalSize,
      /*value=*/{/*type=*/kLiteRtAnyTypeInt}};
  env_option.value.int_value = kIntValue;
  options.SetOption(env_option);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny stored_option,
      options.GetOption(kLiteRtEnvOptionTagCompilerCacheMaxTotalSize));

  EXPECT_THAT(stored_option.type, Eq(kLiteRtAnyTypeInt));
  EXPECT_THAT(stored_option.int_value, Eq(kIntValue));
}

TEST(EnvironmentOptionsTest, GetNotSetReturnsNotFound) {
  LiteRtEnvironmentOptionsT options;

  // Add a non related option.
  constexpr const char* kStrValue = "string_value";
  LiteRtEnvOption env_option{/*tag=*/kLiteRtEnvOptionTagDispatchLibraryDir,
                             /*value=*/{/*type=*/kLiteRtAnyTypeString}};
  env_option.value.str_value = kStrValue;
  options.SetOption(env_option);

  // Request an option that wasn't added.
  EXPECT_THAT(options.GetOption(kLiteRtEnvOptionTagOpenClDeviceId),
              IsError(kLiteRtStatusErrorNotFound));
}

TEST(EnvironmentOptionsTest, FindOptionReturnsValueWhenSetAndNulloptWhenUnset) {
  LiteRtEnvironmentOptionsT options;
  constexpr int kIntValue = 7;
  LiteRtEnvOption env_option{/*tag=*/kLiteRtEnvOptionTagOpenClDeviceId,
                             /*value=*/{/*type=*/kLiteRtAnyTypeInt}};
  env_option.value.int_value = kIntValue;
  options.SetOption(env_option);

  std::optional<LiteRtAny> found =
      options.FindOption(kLiteRtEnvOptionTagOpenClDeviceId);
  ASSERT_TRUE(found.has_value());
  EXPECT_THAT(found->type, Eq(kLiteRtAnyTypeInt));
  EXPECT_THAT(found->int_value, Eq(kIntValue));

  EXPECT_FALSE(
      options.FindOption(kLiteRtEnvOptionTagOpenClPlatformId).has_value());
}

TEST(EnvironmentOptionsTest, GetOptionDoesNotChainStaleNotFoundError) {
  LiteRtEnvironmentOptionsT options;
  litert::internal::expected_detail::SaveLastError(kLiteRtStatusErrorNotFound,
                                                   "stale error");
  absl::Cleanup clear_last_error = [] {
    litert::internal::expected_detail::ClearLastError();
  };

  litert::Expected<LiteRtAny> result =
      options.GetOption(kLiteRtEnvOptionTagOpenClDeviceId);
  ASSERT_FALSE(result.HasValue());
  EXPECT_THAT(result.Error().StatusValue(), Eq(litert::Status::kErrorNotFound));
  EXPECT_THAT(result.Error().Message(),
              Eq("Option 2 was not set for this environment."));
}

}  // namespace
