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

#include "litert/c/litert_environment_options.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/environment_options.h"
#include "litert/test/matchers.h"

namespace {

using testing::AnyOf;
using testing::Eq;
using testing::IsEmpty;
using testing::Not;
using testing::StrEq;
using testing::litert::IsError;

class LiteRtEnvironmentOptionsTest : public testing::Test {
 public:
  void SetUp() override {
    constexpr const char* kStrValue = "string_value";
    dispatch_option_.tag = kLiteRtEnvOptionTagDispatchLibraryDir;
    dispatch_option_.value.type = kLiteRtAnyTypeString;
    dispatch_option_.value.str_value = kStrValue;
    options_.SetOption(dispatch_option_);

    compiler_plugin_option_.tag = kLiteRtEnvOptionTagCompilerPluginLibraryDir;
    compiler_plugin_option_.value.type = kLiteRtAnyTypeString;
    compiler_plugin_option_.value.str_value = kStrValue;
    options_.SetOption(compiler_plugin_option_);

    constexpr int kIntValue = 3;
    cl_device_id_option_.tag = kLiteRtEnvOptionTagOpenClDeviceId;
    cl_device_id_option_.value.type = kLiteRtAnyTypeInt;
    cl_device_id_option_.value.int_value = kIntValue;
    options_.SetOption(cl_device_id_option_);

    ASSERT_THAT(NotInsertedOptionTag(),
                Not(AnyOf(dispatch_option_.tag, cl_device_id_option_.tag,
                          compiler_plugin_option_.tag)));
  }

  LiteRtEnvironmentOptions Options() { return &options_; }
  const LiteRtEnvOption& DispatchOption() const { return dispatch_option_; }
  const LiteRtEnvOption& CompilerPluginOption() const {
    return compiler_plugin_option_;
  }
  const LiteRtEnvOption& ClDeviceIdOption() const {
    return cl_device_id_option_;
  }

  static constexpr LiteRtEnvOptionTag NotInsertedOptionTag() {
    return kLiteRtEnvOptionTagOpenClPlatformId;
  }

 private:
  LiteRtEnvironmentOptionsT options_;
  LiteRtEnvOption dispatch_option_;
  LiteRtEnvOption cl_device_id_option_;
  LiteRtEnvOption compiler_plugin_option_;
};

TEST_F(LiteRtEnvironmentOptionsTest,
       LiteRtGetEnvironmentOptionsValueReturnsAnErrorForInvalidArguments) {
  LiteRtAny option_value;
  EXPECT_THAT(
      LiteRtGetEnvironmentOptionsValue(
          /*options=*/nullptr, kLiteRtEnvOptionTagOpenClContext, &option_value),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      LiteRtGetEnvironmentOptionsValue(
          Options(), kLiteRtEnvOptionTagOpenClContext, /*value=*/nullptr),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(LiteRtEnvironmentOptionsTest, LiteRtGetEnvironmentOptionsValueWorks) {
  LiteRtAny option_value;
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptionsValue(
      Options(), ClDeviceIdOption().tag, &option_value));
  EXPECT_THAT(option_value.type, Eq(ClDeviceIdOption().value.type));
  EXPECT_THAT(option_value.int_value, Eq(ClDeviceIdOption().value.int_value));

  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptionsValue(
      Options(), DispatchOption().tag, &option_value));
  EXPECT_THAT(option_value.type, Eq(DispatchOption().value.type));
  EXPECT_THAT(option_value.str_value, StrEq(DispatchOption().value.str_value));

  EXPECT_THAT(LiteRtGetEnvironmentOptionsValue(
                  Options(), NotInsertedOptionTag(), &option_value),
              IsError(kLiteRtStatusErrorNotFound));
}

TEST_F(LiteRtEnvironmentOptionsTest,
       LiteRtGetEnvironmentOptionsValueMissDoesNotLogOrPolluteLastError) {
  litert::internal::expected_detail::ClearLastError();
  testing::internal::CaptureStderr();

  LiteRtAny option_value;
  for (LiteRtEnvOptionTag tag :
       {NotInsertedOptionTag(), kLiteRtEnvOptionTagOpenClContext,
        kLiteRtEnvOptionTagOpenClCommandQueue}) {
    EXPECT_THAT(LiteRtGetEnvironmentOptionsValue(Options(), tag, &option_value),
                IsError(kLiteRtStatusErrorNotFound));
  }

  const std::string stderr_output = testing::internal::GetCapturedStderr();
  EXPECT_THAT(stderr_output, IsEmpty());
  EXPECT_THAT(
      litert::Error(litert::Status::kErrorNotFound, "unrelated").Message(),
      StrEq("unrelated"));
}

TEST_F(LiteRtEnvironmentOptionsTest, AddInvalidEnvironmentOption) {
  LiteRtEnvironment environment;
  const LiteRtEnvOption options[] = {DispatchOption()};
  LITERT_EXPECT_OK(LiteRtCreateEnvironment(1, options, &environment));

  EXPECT_THAT(LiteRtAddEnvironmentOptions(/*environment=*/nullptr, 1, options,
                                          /*overwrite=*/true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LiteRtAddEnvironmentOptions(environment, 0, /*options=*/nullptr,
                                          /*overwrite=*/true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LiteRtAddEnvironmentOptions(environment, -1, options,
                                          /*overwrite=*/true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LiteRtAddEnvironmentOptions(environment, 1, /*options=*/nullptr,
                                          /*overwrite=*/true),
              IsError(kLiteRtStatusErrorInvalidArgument));

  LiteRtDestroyEnvironment(environment);
}

TEST_F(LiteRtEnvironmentOptionsTest, CreateInvalidEnvironmentOptions) {
  LiteRtEnvironment environment;
  const LiteRtEnvOption options[] = {DispatchOption()};

  EXPECT_THAT(LiteRtCreateEnvironment(-1, options, &environment),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LiteRtCreateEnvironment(1, /*options=*/nullptr, &environment),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(LiteRtEnvironmentOptionsTest, EnvironmentSupportRejectsNullOutput) {
  LiteRtEnvironment environment;
  LITERT_EXPECT_OK(LiteRtCreateEnvironment(/*num_options=*/0,
                                           /*options=*/nullptr, &environment));

  EXPECT_THAT(LiteRtEnvironmentSupportsClGlInterop(environment, nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LiteRtEnvironmentSupportsAhwbClInterop(environment, nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LiteRtEnvironmentSupportsAhwbGlInterop(environment, nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LiteRtEnvironmentSupportsFP16(environment, nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));

  LiteRtEnvironmentHasGpuEnvironment(environment, nullptr);

  LiteRtDestroyEnvironment(environment);
}

TEST_F(LiteRtEnvironmentOptionsTest, AddValidEnvironmentOption) {
  LiteRtEnvironment environment;
  const LiteRtEnvOption initial_options[] = {CompilerPluginOption()};
  LITERT_EXPECT_OK(LiteRtCreateEnvironment(1, initial_options, &environment));

  // Add a new option.
  const LiteRtEnvOption new_options[] = {DispatchOption()};
  LITERT_EXPECT_OK(LiteRtAddEnvironmentOptions(environment, 1, new_options,
                                               /*overwrite=*/true));

  // Verify both old and new options are present.
  LiteRtEnvironmentOptions options;
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptions(environment, &options));
  LiteRtAny option_value;

  // Check original option.
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptionsValue(
      options, CompilerPluginOption().tag, &option_value));
  EXPECT_THAT(option_value.str_value,
              StrEq(CompilerPluginOption().value.str_value));

  // Check newly added option.
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptionsValue(
      options, DispatchOption().tag, &option_value));
  EXPECT_THAT(option_value.str_value, StrEq(DispatchOption().value.str_value));

  LiteRtDestroyEnvironment(environment);
}

TEST_F(LiteRtEnvironmentOptionsTest, OverwriteFalse) {
  LiteRtEnvironment environment;
  const LiteRtEnvOption initial_options[] = {DispatchOption()};
  LITERT_EXPECT_OK(LiteRtCreateEnvironment(1, initial_options, &environment));

  // Create a new option with the same tag but a different value.
  LiteRtEnvOption new_dispatch_option = DispatchOption();
  new_dispatch_option.value.str_value = "a_different_string_value";
  const LiteRtEnvOption new_options[] = {new_dispatch_option};

  // Expect a failure since the option already exists and overwrite is false.
  EXPECT_THAT(LiteRtAddEnvironmentOptions(environment, 1, new_options,
                                          /*overwrite=*/false),
              IsError(kLiteRtStatusErrorAlreadyExists));

  // Verify the original value is unchanged.
  LiteRtEnvironmentOptions options;
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptions(environment, &options));
  LiteRtAny option_value;
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptionsValue(
      options, DispatchOption().tag, &option_value));
  EXPECT_THAT(option_value.str_value, StrEq(DispatchOption().value.str_value));

  LiteRtDestroyEnvironment(environment);
}

TEST_F(LiteRtEnvironmentOptionsTest, OverwriteTrue) {
  LiteRtEnvironment environment;
  const LiteRtEnvOption initial_options[] = {DispatchOption()};
  LITERT_EXPECT_OK(LiteRtCreateEnvironment(1, initial_options, &environment));

  // Create a new option with the same tag but a different value.
  LiteRtEnvOption new_dispatch_option = DispatchOption();
  const char* kNewValue = "a_different_string_value";
  new_dispatch_option.value.str_value = kNewValue;
  const LiteRtEnvOption new_options[] = {new_dispatch_option};

  // Add the option again with overwrite enabled.
  LITERT_EXPECT_OK(LiteRtAddEnvironmentOptions(environment, 1, new_options,
                                               /*overwrite=*/true));

  // Verify the value has been updated.
  LiteRtEnvironmentOptions options;
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptions(environment, &options));
  LiteRtAny option_value;
  LITERT_EXPECT_OK(LiteRtGetEnvironmentOptionsValue(
      options, DispatchOption().tag, &option_value));
  EXPECT_THAT(option_value.str_value, StrEq(kNewValue));

  LiteRtDestroyEnvironment(environment);
}

TEST_F(LiteRtEnvironmentOptionsTest,
       CreateEnvironmentPopulatesRuntimeAbiVersion) {
  const char* expected_abi_version = nullptr;
  LITERT_ASSERT_OK(LiteRtGetRuntimeAbiVersion(&expected_abi_version));
  ASSERT_NE(expected_abi_version, nullptr);

  LiteRtEnvironment environment = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateEnvironment(/*num_options=*/0,
                                           /*options=*/nullptr, &environment));
  LiteRtEnvironmentOptions options = nullptr;
  LITERT_ASSERT_OK(LiteRtGetEnvironmentOptions(environment, &options));
  LiteRtAny option_value{};
  LITERT_ASSERT_OK(LiteRtGetEnvironmentOptionsValue(
      options, kLiteRtEnvOptionTagRuntimeAbiVersion, &option_value));
  EXPECT_THAT(option_value.type, Eq(kLiteRtAnyTypeString));
  EXPECT_THAT(option_value.str_value, StrEq(expected_abi_version));
  LiteRtDestroyEnvironment(environment);
}

TEST_F(LiteRtEnvironmentOptionsTest,
       CreateEnvironmentOverwritesCallerRuntimeAbiVersion) {
  const char* expected_abi_version = nullptr;
  LITERT_ASSERT_OK(LiteRtGetRuntimeAbiVersion(&expected_abi_version));
  ASSERT_NE(expected_abi_version, nullptr);

  LiteRtEnvOption spoofed_option{};
  spoofed_option.tag = kLiteRtEnvOptionTagRuntimeAbiVersion;
  spoofed_option.value.type = kLiteRtAnyTypeString;
  spoofed_option.value.str_value = "99.99.99";
  const LiteRtEnvOption initial_options[] = {spoofed_option};

  LiteRtEnvironment environment = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateEnvironment(1, initial_options, &environment));
  LiteRtEnvironmentOptions options = nullptr;
  LITERT_ASSERT_OK(LiteRtGetEnvironmentOptions(environment, &options));
  LiteRtAny option_value{};
  LITERT_ASSERT_OK(LiteRtGetEnvironmentOptionsValue(
      options, kLiteRtEnvOptionTagRuntimeAbiVersion, &option_value));
  EXPECT_THAT(option_value.type, Eq(kLiteRtAnyTypeString));
  EXPECT_THAT(option_value.str_value, StrEq(expected_abi_version));
  LiteRtDestroyEnvironment(environment);
}

}  // namespace
