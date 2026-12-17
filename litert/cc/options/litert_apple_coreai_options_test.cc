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

#include "litert/cc/options/litert_apple_coreai_options.h"

#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_apple_coreai_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_concrete_options_base.h"
#include "litert/test/matchers.h"

namespace litert::apple_coreai {
namespace {

using ::testing::litert::IsError;
using ::testing::litert::IsOkAndHolds;

constexpr absl::string_view kCacheDirectory = "/var/tmp/litert-coreai";

// Serializes `options` through the polymorphic `ConcreteOptionsBase` interface
// (the path `litert::Options::Build` takes) and returns the TOML payload.
std::string SerializeThroughBase(const ConcreteOptionsBase& options) {
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_EXPECT_OK(
      options.GetOpaqueOptionsData(&identifier, &payload, &payload_deleter));
  EXPECT_STREQ(identifier, AppleCoreAiOptions::Discriminator());
  std::string toml(static_cast<const char*>(payload));
  payload_deleter(payload);
  return toml;
}

// Parses a TOML payload back through the C API into a wrapper instance.
AppleCoreAiOptions ParseFromToml(const std::string& toml) {
  LrtAppleCoreAiOptions parsed = nullptr;
  LITERT_EXPECT_OK(LrtCreateAppleCoreAiOptionsFromToml(toml.c_str(), &parsed));
  return AppleCoreAiOptions(parsed);
}

TEST(AppleCoreAiOptionsTest, DiscriminatorMatchesCIdentifier) {
  EXPECT_STREQ(AppleCoreAiOptions::Discriminator(), "apple_coreai");
  EXPECT_STREQ(AppleCoreAiOptions::Discriminator(),
               LrtAppleCoreAiOptionsGetIdentifier());
}

TEST(AppleCoreAiOptionsTest, DefaultValues) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  EXPECT_THAT(options.GetComputeUnit(),
              IsOkAndHolds(AppleCoreAiOptions::ComputeUnit::kAuto));
  EXPECT_THAT(options.GetModelCacheDirectory(), IsOkAndHolds(""));
  EXPECT_THAT(options.GetUseRuntimeOwnedBuffers(), IsOkAndHolds(true));
  EXPECT_THAT(options.GetUseBorrowedIo(), IsOkAndHolds(true));
  EXPECT_THAT(options.GetKeepModelCache(), IsOkAndHolds(false));
  EXPECT_EQ(SerializeThroughBase(options), "");
}

TEST(AppleCoreAiOptionsTest, ComputeUnitEnumMirrorsCEnum) {
  EXPECT_EQ(static_cast<int>(AppleCoreAiOptions::ComputeUnit::kAuto),
            kLiteRtAppleCoreAiComputeUnitAuto);
  EXPECT_EQ(static_cast<int>(AppleCoreAiOptions::ComputeUnit::kCpu),
            kLiteRtAppleCoreAiComputeUnitCpu);
  EXPECT_EQ(static_cast<int>(AppleCoreAiOptions::ComputeUnit::kGpu),
            kLiteRtAppleCoreAiComputeUnitGpu);
  EXPECT_EQ(static_cast<int>(AppleCoreAiOptions::ComputeUnit::kNeuralEngine),
            kLiteRtAppleCoreAiComputeUnitNeuralEngine);
}

TEST(AppleCoreAiOptionsTest, SetAndGetComputeUnit) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(
      options.SetComputeUnit(AppleCoreAiOptions::ComputeUnit::kNeuralEngine));
  EXPECT_THAT(options.GetComputeUnit(),
              IsOkAndHolds(AppleCoreAiOptions::ComputeUnit::kNeuralEngine));

  // The value is visible to the C API, which is what the runtime reads.
  LiteRtAppleCoreAiComputeUnit raw_compute_unit;
  LITERT_ASSERT_OK(
      LrtAppleCoreAiOptionsGetComputeUnit(options.Get(), &raw_compute_unit));
  EXPECT_EQ(raw_compute_unit, kLiteRtAppleCoreAiComputeUnitNeuralEngine);
}

TEST(AppleCoreAiOptionsTest, SetComputeUnitRejectsOutOfRangeValues) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  const auto past_the_end = static_cast<AppleCoreAiOptions::ComputeUnit>(
      kLiteRtAppleCoreAiComputeUnitNeuralEngine + 1);
  EXPECT_THAT(options.SetComputeUnit(past_the_end),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(options.GetComputeUnit(),
              IsOkAndHolds(AppleCoreAiOptions::ComputeUnit::kAuto));
}

TEST(AppleCoreAiOptionsTest, SetAndGetModelCacheDirectory) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  // Pass a non NUL-terminated view to make sure the wrapper copies it.
  const std::string padded = std::string(kCacheDirectory) + "/ignored";
  LITERT_ASSERT_OK(options.SetModelCacheDirectory(
      absl::string_view(padded).substr(0, kCacheDirectory.size())));
  EXPECT_THAT(options.GetModelCacheDirectory(), IsOkAndHolds(kCacheDirectory));

  LITERT_ASSERT_OK(options.SetModelCacheDirectory(""));
  EXPECT_THAT(options.GetModelCacheDirectory(), IsOkAndHolds(""));

  EXPECT_THAT(options.SetModelCacheDirectory("/tmp/a\nb"),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(AppleCoreAiOptionsTest, SetAndGetBufferFlags) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(options.SetUseRuntimeOwnedBuffers(true));
  LITERT_ASSERT_OK(options.SetUseBorrowedIo(false));
  LITERT_ASSERT_OK(options.SetKeepModelCache(true));
  EXPECT_THAT(options.GetUseRuntimeOwnedBuffers(), IsOkAndHolds(true));
  EXPECT_THAT(options.GetUseBorrowedIo(), IsOkAndHolds(false));
  EXPECT_THAT(options.GetKeepModelCache(), IsOkAndHolds(true));

  bool raw_owned = false;
  bool raw_borrowed = true;
  bool raw_keep_cache = false;
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(options.Get(),
                                                                  &raw_owned));
  LITERT_ASSERT_OK(
      LrtAppleCoreAiOptionsGetUseBorrowedIo(options.Get(), &raw_borrowed));
  LITERT_ASSERT_OK(
      LrtAppleCoreAiOptionsGetKeepModelCache(options.Get(), &raw_keep_cache));
  EXPECT_TRUE(raw_owned);
  EXPECT_FALSE(raw_borrowed);
  EXPECT_TRUE(raw_keep_cache);
}

TEST(AppleCoreAiOptionsTest, RoundTripsThroughOpaqueOptionsData) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(
      options.SetComputeUnit(AppleCoreAiOptions::ComputeUnit::kGpu));
  LITERT_ASSERT_OK(options.SetModelCacheDirectory(kCacheDirectory));
  LITERT_ASSERT_OK(options.SetUseRuntimeOwnedBuffers(true));
  LITERT_ASSERT_OK(options.SetUseBorrowedIo(false));
  LITERT_ASSERT_OK(options.SetKeepModelCache(true));

  AppleCoreAiOptions parsed = ParseFromToml(SerializeThroughBase(options));
  ASSERT_NE(parsed.Get(), nullptr);
  EXPECT_THAT(parsed.GetComputeUnit(),
              IsOkAndHolds(AppleCoreAiOptions::ComputeUnit::kGpu));
  EXPECT_THAT(parsed.GetModelCacheDirectory(), IsOkAndHolds(kCacheDirectory));
  EXPECT_THAT(parsed.GetUseRuntimeOwnedBuffers(), IsOkAndHolds(true));
  EXPECT_THAT(parsed.GetUseBorrowedIo(), IsOkAndHolds(false));
  EXPECT_THAT(parsed.GetKeepModelCache(), IsOkAndHolds(true));
}

TEST(AppleCoreAiOptionsTest, MoveTransfersOwnership) {
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions options,
                              AppleCoreAiOptions::Create());
  LrtAppleCoreAiOptions handle = options.Get();
  ASSERT_NE(handle, nullptr);

  AppleCoreAiOptions moved(std::move(options));
  EXPECT_EQ(moved.Get(), handle);
  EXPECT_EQ(options.Get(), nullptr);  // NOLINT(bugprone-use-after-move)

  // Release hands the handle back to the caller, who must destroy it.
  EXPECT_EQ(moved.Release(), handle);
  EXPECT_EQ(moved.Get(), nullptr);
  LrtDestroyAppleCoreAiOptions(handle);
}

TEST(AppleCoreAiOptionsTest, IsReachableThroughOptionsGetOptions) {
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, Options::Create());

  LITERT_ASSERT_OK_AND_ASSIGN(auto& apple_options,
                              options.GetOptions<AppleCoreAiOptions>());
  LITERT_ASSERT_OK(
      apple_options.SetComputeUnit(AppleCoreAiOptions::ComputeUnit::kCpu));

  // The slot is lazily created once and then reused, so the configured value
  // is visible through a second lookup.
  LITERT_ASSERT_OK_AND_ASSIGN(auto& same_options,
                              options.GetOptions<AppleCoreAiOptions>());
  EXPECT_EQ(&same_options, &apple_options);
  EXPECT_THAT(same_options.GetComputeUnit(),
              IsOkAndHolds(AppleCoreAiOptions::ComputeUnit::kCpu));
}

}  // namespace
}  // namespace litert::apple_coreai
