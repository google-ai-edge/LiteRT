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

#include "litert/python/litert_wrapper/compiled_model_wrapper/apple_coreai_compilation_options.h"

#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/options/litert_apple_coreai_options.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/test/matchers.h"

namespace litert::compiled_model_wrapper {
namespace {

using ::testing::HasSubstr;
using ::testing::StrEq;

using ParsedOptions =
    std::unique_ptr<LrtAppleCoreAiOptionsT, void (*)(LrtAppleCoreAiOptions)>;

// The TOML payload the Apple CoreAI item of the built `LiteRtOptions` carries,
// or the status of the lookup.
struct BuiltPayload {
  LiteRtStatus status;
  std::string toml;
};

// Builds `options` exactly as `CompiledModel::Create` does and returns the
// payload of its Apple CoreAI opaque options item.
BuiltPayload BuildAndFindPayload(const Options& options) {
  auto env = Environment::Create({});
  EXPECT_TRUE(env);
  auto built =
      internal::LiteRtOptionsPtrBuilder::Build(options, env->GetHolder());
  EXPECT_TRUE(built);
  LiteRtOpaqueOptions opaque = nullptr;
  EXPECT_EQ(LiteRtGetOpaqueOptions(built->get(), &opaque), kLiteRtStatusOk);
  if (opaque == nullptr) {
    // No opaque options item at all.
    return {kLiteRtStatusErrorNotFound, ""};
  }
  void* payload = nullptr;
  const LiteRtStatus status = LiteRtFindOpaqueOptionsData(
      opaque, LrtAppleCoreAiOptionsGetIdentifier(), &payload);
  if (status != kLiteRtStatusOk) {
    return {status, ""};
  }
  return {status, std::string(static_cast<const char*>(payload))};
}

// Parses a payload with the reader the Apple CoreAI runtime uses.
ParsedOptions Parse(const std::string& toml) {
  LrtAppleCoreAiOptions parsed = nullptr;
  EXPECT_EQ(LrtCreateAppleCoreAiOptionsFromToml(toml.c_str(), &parsed),
            kLiteRtStatusOk);
  return ParsedOptions(parsed, LrtDestroyAppleCoreAiOptions);
}

TEST(AppleCoreAiCompilationOptionsTest, UnsetOptionsAddNoItem) {
  EXPECT_FALSE(HasAppleCoreAiOptions({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK(PopulateAppleCoreAiOptions(options, {}));
  EXPECT_EQ(BuildAndFindPayload(options).status, kLiteRtStatusErrorNotFound);
}

TEST(AppleCoreAiCompilationOptionsTest, AllFieldsReachTheRuntimeReader) {
  const AppleCoreAiCompilationOptions apple_options{
      .compute_unit = kLiteRtAppleCoreAiComputeUnitNeuralEngine,
      .model_cache_directory = "/tmp/coreai cache/models",
      .keep_model_cache = 1,
  };
  EXPECT_TRUE(HasAppleCoreAiOptions(apple_options));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK(PopulateAppleCoreAiOptions(options, apple_options));

  const BuiltPayload payload = BuildAndFindPayload(options);
  ASSERT_EQ(payload.status, kLiteRtStatusOk);
  ParsedOptions parsed = Parse(payload.toml);
  LiteRtAppleCoreAiComputeUnit compute_unit;
  ASSERT_EQ(LrtAppleCoreAiOptionsGetComputeUnit(parsed.get(), &compute_unit),
            kLiteRtStatusOk);
  EXPECT_EQ(compute_unit, kLiteRtAppleCoreAiComputeUnitNeuralEngine);
  const char* directory = nullptr;
  ASSERT_EQ(
      LrtAppleCoreAiOptionsGetModelCacheDirectory(parsed.get(), &directory),
      kLiteRtStatusOk);
  EXPECT_THAT(directory, StrEq("/tmp/coreai cache/models"));
  bool keep_model_cache = false;
  ASSERT_EQ(
      LrtAppleCoreAiOptionsGetKeepModelCache(parsed.get(), &keep_model_cache),
      kLiteRtStatusOk);
  EXPECT_TRUE(keep_model_cache);
}

TEST(AppleCoreAiCompilationOptionsTest, OnlySetFieldsAreSerialized) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK(PopulateAppleCoreAiOptions(
      options, {.compute_unit = kLiteRtAppleCoreAiComputeUnitCpu}));

  const BuiltPayload payload = BuildAndFindPayload(options);
  ASSERT_EQ(payload.status, kLiteRtStatusOk);
  EXPECT_THAT(payload.toml, HasSubstr("compute_unit"));
  EXPECT_THAT(payload.toml, ::testing::Not(HasSubstr("model_cache_directory")));
  ParsedOptions parsed = Parse(payload.toml);
  LiteRtAppleCoreAiComputeUnit compute_unit;
  ASSERT_EQ(LrtAppleCoreAiOptionsGetComputeUnit(parsed.get(), &compute_unit),
            kLiteRtStatusOk);
  EXPECT_EQ(compute_unit, kLiteRtAppleCoreAiComputeUnitCpu);
  const char* directory = nullptr;
  ASSERT_EQ(
      LrtAppleCoreAiOptionsGetModelCacheDirectory(parsed.get(), &directory),
      kLiteRtStatusOk);
  EXPECT_THAT(directory, StrEq(""));
}

TEST(AppleCoreAiCompilationOptionsTest, DirectoryOnly) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK(PopulateAppleCoreAiOptions(
      options, {.model_cache_directory = "relative/cache"}));
  const BuiltPayload payload = BuildAndFindPayload(options);
  ASSERT_EQ(payload.status, kLiteRtStatusOk);
  ParsedOptions parsed = Parse(payload.toml);
  LiteRtAppleCoreAiComputeUnit compute_unit;
  ASSERT_EQ(LrtAppleCoreAiOptionsGetComputeUnit(parsed.get(), &compute_unit),
            kLiteRtStatusOk);
  EXPECT_EQ(compute_unit, kLiteRtAppleCoreAiComputeUnitAuto);
  const char* directory = nullptr;
  ASSERT_EQ(
      LrtAppleCoreAiOptionsGetModelCacheDirectory(parsed.get(), &directory),
      kLiteRtStatusOk);
  EXPECT_THAT(directory, StrEq("relative/cache"));
}

TEST(AppleCoreAiCompilationOptionsTest, RejectsUnknownComputeUnit) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  auto status = PopulateAppleCoreAiOptions(options, {.compute_unit = 7});
  ASSERT_FALSE(status);
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

TEST(AppleCoreAiCompilationOptionsTest, RejectsDirectoryWithLineBreak) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  auto status = PopulateAppleCoreAiOptions(
      options, {.model_cache_directory = "line\nbreak"});
  ASSERT_FALSE(status);
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

}  // namespace
}  // namespace litert::compiled_model_wrapper
