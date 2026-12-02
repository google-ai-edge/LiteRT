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

#include "litert/c/options/litert_apple_coreai_options.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/test/matchers.h"

namespace litert::apple_coreai {
namespace {

using ::testing::litert::IsError;

constexpr char kIdentifier[] = "apple_coreai";
constexpr char kCacheDirectory[] = "/var/tmp/litert coreai cache";

// RAII wrapper so that tests cannot leak the handle on assertion failure.
class ScopedOptions {
 public:
  ScopedOptions() { LITERT_EXPECT_OK(LrtCreateAppleCoreAiOptions(&options_)); }
  explicit ScopedOptions(LrtAppleCoreAiOptions options) : options_(options) {}
  ~ScopedOptions() { LrtDestroyAppleCoreAiOptions(options_); }
  ScopedOptions(const ScopedOptions&) = delete;
  ScopedOptions& operator=(const ScopedOptions&) = delete;

  LrtAppleCoreAiOptions get() const { return options_; }

 private:
  LrtAppleCoreAiOptions options_ = nullptr;
};

// Serializes `options` to its TOML payload and returns it as a string.
std::string Serialize(LrtAppleCoreAiOptions options) {
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_EXPECT_OK(LrtGetOpaqueAppleCoreAiOptionsData(
      options, &identifier, &payload, &payload_deleter));
  EXPECT_STREQ(identifier, kIdentifier);
  std::string toml(static_cast<const char*>(payload));
  payload_deleter(payload);
  return toml;
}

// Serializes `options` and parses the payload back into a new object.
LrtAppleCoreAiOptions SerializeAndParse(LrtAppleCoreAiOptions options) {
  LrtAppleCoreAiOptions parsed = nullptr;
  LITERT_EXPECT_OK(
      LrtCreateAppleCoreAiOptionsFromToml(Serialize(options).c_str(), &parsed));
  return parsed;
}

LiteRtAppleCoreAiComputeUnit GetComputeUnit(LrtAppleCoreAiOptions options) {
  LiteRtAppleCoreAiComputeUnit compute_unit = kLiteRtAppleCoreAiComputeUnitAuto;
  LITERT_EXPECT_OK(LrtAppleCoreAiOptionsGetComputeUnit(options, &compute_unit));
  return compute_unit;
}

std::string GetModelCacheDirectory(LrtAppleCoreAiOptions options) {
  const char* directory = nullptr;
  LITERT_EXPECT_OK(
      LrtAppleCoreAiOptionsGetModelCacheDirectory(options, &directory));
  return directory;
}

bool GetUseRuntimeOwnedBuffers(LrtAppleCoreAiOptions options) {
  bool use_runtime_owned_buffers = false;
  LITERT_EXPECT_OK(LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(
      options, &use_runtime_owned_buffers));
  return use_runtime_owned_buffers;
}

bool GetUseBorrowedIo(LrtAppleCoreAiOptions options) {
  bool use_borrowed_io = false;
  LITERT_EXPECT_OK(
      LrtAppleCoreAiOptionsGetUseBorrowedIo(options, &use_borrowed_io));
  return use_borrowed_io;
}

bool GetKeepModelCache(LrtAppleCoreAiOptions options) {
  bool keep_model_cache = false;
  LITERT_EXPECT_OK(
      LrtAppleCoreAiOptionsGetKeepModelCache(options, &keep_model_cache));
  return keep_model_cache;
}

TEST(LrtAppleCoreAiOptionsTest, IdentifierIsStable) {
  EXPECT_STREQ(LrtAppleCoreAiOptionsGetIdentifier(), kIdentifier);
}

TEST(LrtAppleCoreAiOptionsTest, CreateRejectsNullOut) {
  EXPECT_THAT(LrtCreateAppleCoreAiOptions(nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtCreateAppleCoreAiOptionsFromToml("", nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LrtAppleCoreAiOptionsTest, DestroyNullIsNoOp) {
  LrtDestroyAppleCoreAiOptions(nullptr);
}

TEST(LrtAppleCoreAiOptionsTest, DefaultsAreAutoAndEmptyDirectory) {
  ScopedOptions options;
  EXPECT_EQ(GetComputeUnit(options.get()), kLiteRtAppleCoreAiComputeUnitAuto);
  EXPECT_EQ(GetModelCacheDirectory(options.get()), "");
  EXPECT_TRUE(GetUseRuntimeOwnedBuffers(options.get()));
  EXPECT_TRUE(GetUseBorrowedIo(options.get()));
  EXPECT_FALSE(GetKeepModelCache(options.get()));
}

TEST(LrtAppleCoreAiOptionsTest, GetOpaqueDataEmptyWhenNothingIsSet) {
  ScopedOptions options;
  EXPECT_EQ(Serialize(options.get()), "");
}

TEST(LrtAppleCoreAiOptionsTest, GetOpaqueDataRejectsNullArguments) {
  ScopedOptions options;
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  EXPECT_THAT(LrtGetOpaqueAppleCoreAiOptionsData(nullptr, &identifier, &payload,
                                                 &payload_deleter),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtGetOpaqueAppleCoreAiOptionsData(options.get(), nullptr,
                                                 &payload, &payload_deleter),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtGetOpaqueAppleCoreAiOptionsData(options.get(), &identifier,
                                                 nullptr, &payload_deleter),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtGetOpaqueAppleCoreAiOptionsData(options.get(), &identifier,
                                                 &payload, nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LrtAppleCoreAiOptionsTest, SerializedPayloadMatchesDocumentedFormat) {
  ScopedOptions options;
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetComputeUnit(
      options.get(), kLiteRtAppleCoreAiComputeUnitNeuralEngine));
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetModelCacheDirectory(
      options.get(), kCacheDirectory));
  LITERT_ASSERT_OK(
      LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(options.get(), true));
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetUseBorrowedIo(options.get(), false));
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetKeepModelCache(options.get(), true));

  EXPECT_EQ(Serialize(options.get()),
            "compute_unit = 3\n"
            "model_cache_directory = \"/var/tmp/litert coreai cache\"\n"
            "keep_model_cache = true\n"
            "use_runtime_owned_buffers = true\n"
            "use_borrowed_io = false\n");
}

TEST(LrtAppleCoreAiOptionsTest, BufferFlagsRoundTripThroughOpaqueData) {
  for (const bool value : {false, true}) {
    ScopedOptions options;
    LITERT_ASSERT_OK(
        LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(options.get(), value));
    LITERT_ASSERT_OK(
        LrtAppleCoreAiOptionsSetUseBorrowedIo(options.get(), value));
    LITERT_ASSERT_OK(
        LrtAppleCoreAiOptionsSetKeepModelCache(options.get(), value));
    EXPECT_EQ(GetUseRuntimeOwnedBuffers(options.get()), value);
    EXPECT_EQ(GetUseBorrowedIo(options.get()), value);
    EXPECT_EQ(GetKeepModelCache(options.get()), value);

    ScopedOptions parsed(SerializeAndParse(options.get()));
    ASSERT_NE(parsed.get(), nullptr);
    EXPECT_EQ(GetUseRuntimeOwnedBuffers(parsed.get()), value);
    EXPECT_EQ(GetUseBorrowedIo(parsed.get()), value);
    EXPECT_EQ(GetKeepModelCache(parsed.get()), value);
  }
}

TEST(LrtAppleCoreAiOptionsTest, BufferFlagAccessorsRejectNullArguments) {
  ScopedOptions options;
  bool value = false;
  EXPECT_THAT(LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(nullptr, true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(nullptr, &value),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(options.get(), nullptr),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsSetUseBorrowedIo(nullptr, true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsGetUseBorrowedIo(nullptr, &value),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsGetUseBorrowedIo(options.get(), nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsSetKeepModelCache(nullptr, true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsGetKeepModelCache(nullptr, &value),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsGetKeepModelCache(options.get(), nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LrtAppleCoreAiOptionsTest, ComputeUnitRoundTripsThroughOpaqueData) {
  ScopedOptions options;
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetComputeUnit(
      options.get(), kLiteRtAppleCoreAiComputeUnitGpu));
  EXPECT_EQ(GetComputeUnit(options.get()), kLiteRtAppleCoreAiComputeUnitGpu);

  ScopedOptions parsed(SerializeAndParse(options.get()));
  ASSERT_NE(parsed.get(), nullptr);
  EXPECT_EQ(GetComputeUnit(parsed.get()), kLiteRtAppleCoreAiComputeUnitGpu);
}

// Out-of-range enum values cannot be materialized from C++ without undefined
// behaviour (the C enum has no fixed underlying type), so the range check of
// the setter is exercised through the TOML path in
// `CreateFromTomlReturnsParseError` instead.
TEST(LrtAppleCoreAiOptionsTest, SetComputeUnitRejectsNullOptions) {
  EXPECT_THAT(LrtAppleCoreAiOptionsSetComputeUnit(
                  nullptr, kLiteRtAppleCoreAiComputeUnitCpu),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LrtAppleCoreAiOptionsTest, GetComputeUnitRejectsNullArguments) {
  ScopedOptions options;
  LiteRtAppleCoreAiComputeUnit compute_unit;
  EXPECT_THAT(LrtAppleCoreAiOptionsGetComputeUnit(nullptr, &compute_unit),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtAppleCoreAiOptionsGetComputeUnit(options.get(), nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LrtAppleCoreAiOptionsTest,
     ModelCacheDirectoryRoundTripsThroughOpaqueData) {
  ScopedOptions options;
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetModelCacheDirectory(
      options.get(), kCacheDirectory));
  EXPECT_EQ(GetModelCacheDirectory(options.get()), kCacheDirectory);

  ScopedOptions parsed(SerializeAndParse(options.get()));
  ASSERT_NE(parsed.get(), nullptr);
  EXPECT_EQ(GetModelCacheDirectory(parsed.get()), kCacheDirectory);
}

TEST(LrtAppleCoreAiOptionsTest, EmptyModelCacheDirectoryRestoresDefault) {
  ScopedOptions options;
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetModelCacheDirectory(
      options.get(), kCacheDirectory));
  LITERT_ASSERT_OK(
      LrtAppleCoreAiOptionsSetModelCacheDirectory(options.get(), ""));
  EXPECT_EQ(GetModelCacheDirectory(options.get()), "");
  EXPECT_EQ(Serialize(options.get()), "");
}

TEST(LrtAppleCoreAiOptionsTest, NullModelCacheDirectoryLeavesValueUnchanged) {
  ScopedOptions options;
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetModelCacheDirectory(
      options.get(), kCacheDirectory));
  LITERT_ASSERT_OK(
      LrtAppleCoreAiOptionsSetModelCacheDirectory(options.get(), nullptr));
  EXPECT_EQ(GetModelCacheDirectory(options.get()), kCacheDirectory);
}

TEST(LrtAppleCoreAiOptionsTest, SetModelCacheDirectoryRejectsLineBreaks) {
  ScopedOptions options;
  EXPECT_THAT(LrtAppleCoreAiOptionsSetModelCacheDirectory(options.get(),
                                                          "/tmp/a\nb = 1"),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      LrtAppleCoreAiOptionsSetModelCacheDirectory(options.get(), "/tmp/a\r"),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      LrtAppleCoreAiOptionsSetModelCacheDirectory(nullptr, kCacheDirectory),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_EQ(GetModelCacheDirectory(options.get()), "");
}

TEST(LrtAppleCoreAiOptionsTest, GetModelCacheDirectoryRejectsNullArguments) {
  ScopedOptions options;
  const char* directory = nullptr;
  EXPECT_THAT(LrtAppleCoreAiOptionsGetModelCacheDirectory(nullptr, &directory),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      LrtAppleCoreAiOptionsGetModelCacheDirectory(options.get(), nullptr),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LrtAppleCoreAiOptionsTest, CreateFromTomlParsesAllKeysAndIgnoresUnknown) {
  constexpr char kToml[] =
      "# comment\n"
      "compute_unit = 1\n"
      "future_knob = true\n"
      "model_cache_directory = '/tmp/single quoted'\n"
      "use_runtime_owned_buffers = true\n"
      "use_borrowed_io = false\n"
      "keep_model_cache = true\n";
  LrtAppleCoreAiOptions raw = nullptr;
  LITERT_ASSERT_OK(LrtCreateAppleCoreAiOptionsFromToml(kToml, &raw));
  ScopedOptions options(raw);

  EXPECT_EQ(GetComputeUnit(options.get()), kLiteRtAppleCoreAiComputeUnitCpu);
  EXPECT_EQ(GetModelCacheDirectory(options.get()), "/tmp/single quoted");
  EXPECT_TRUE(GetUseRuntimeOwnedBuffers(options.get()));
  EXPECT_FALSE(GetUseBorrowedIo(options.get()));
  EXPECT_TRUE(GetKeepModelCache(options.get()));
}

TEST(LrtAppleCoreAiOptionsTest,
     CreateFromTomlNullOrEmptyPayloadYieldsDefaults) {
  for (const char* payload : {static_cast<const char*>(nullptr), ""}) {
    LrtAppleCoreAiOptions raw = nullptr;
    LITERT_ASSERT_OK(LrtCreateAppleCoreAiOptionsFromToml(payload, &raw));
    ScopedOptions options(raw);
    EXPECT_EQ(GetComputeUnit(options.get()), kLiteRtAppleCoreAiComputeUnitAuto);
    EXPECT_EQ(GetModelCacheDirectory(options.get()), "");
    EXPECT_FALSE(GetKeepModelCache(options.get()));
  }
}

TEST(LrtAppleCoreAiOptionsTest, CreateFromTomlReturnsParseError) {
  for (const char* payload :
       {"compute_unit = neural_engine\n", "compute_unit = 42\n",
        "compute_unit = -1\n", "use_runtime_owned_buffers = 1\n",
        "use_borrowed_io = maybe\n", "keep_model_cache = 0\n"}) {
    LrtAppleCoreAiOptions options = nullptr;
    EXPECT_THAT(LrtCreateAppleCoreAiOptionsFromToml(payload, &options),
                IsError(kLiteRtStatusErrorInvalidArgument))
        << payload;
    EXPECT_EQ(options, nullptr) << payload;
  }
}

TEST(LrtAppleCoreAiOptionsTest, PayloadIsFoundInOpaqueOptionsChain) {
  ScopedOptions options;
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetComputeUnit(
      options.get(), kLiteRtAppleCoreAiComputeUnitNeuralEngine));
  LITERT_ASSERT_OK(LrtAppleCoreAiOptionsSetModelCacheDirectory(
      options.get(), kCacheDirectory));

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueAppleCoreAiOptionsData(
      options.get(), &identifier, &payload, &payload_deleter));

  // Build a chain [other vendor, apple_coreai] like `LiteRtOptions` does.
  LiteRtOpaqueOptions chain = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(
      "other_vendor", new int(0), [](void* p) { delete static_cast<int*>(p); },
      &chain));
  LiteRtOpaqueOptions apple_item = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &apple_item));
  LITERT_ASSERT_OK(LiteRtAppendOpaqueOptions(&chain, apple_item));

  void* found = nullptr;
  LITERT_ASSERT_OK(LiteRtFindOpaqueOptionsData(chain, kIdentifier, &found));
  LrtAppleCoreAiOptions raw = nullptr;
  LITERT_ASSERT_OK(LrtCreateAppleCoreAiOptionsFromToml(
      static_cast<const char*>(found), &raw));
  ScopedOptions parsed(raw);
  EXPECT_EQ(GetComputeUnit(parsed.get()),
            kLiteRtAppleCoreAiComputeUnitNeuralEngine);
  EXPECT_EQ(GetModelCacheDirectory(parsed.get()), kCacheDirectory);

  // The chain owns both payloads now.
  LiteRtDestroyOpaqueOptions(chain);
}

// Guards the tensor buffer type claimed by the Apple CoreAI runtime: it must
// stay inside the user custom range and must not collide with the values
// claimed by other vendors (100: generic / OpenVINO, 101: NVIDIA).
TEST(LiteRtAppleCoreAiTensorBufferTypeTest, IsDistinctUserCustomBuffer) {
  EXPECT_TRUE(
      IsUserCustomBuffer(kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer));
  EXPECT_NE(kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer,
            kLiteRtTensorBufferTypeUserCustomBuffer);
  EXPECT_NE(kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer,
            kLiteRtTensorBufferTypeOpenVINOTensorBuffer);
  // NVIDIA's value is defined in vendors/nvidia/cache_layout.h as
  // `kLiteRtTensorBufferTypeUserCustomBuffer + 1`.
  EXPECT_NE(static_cast<int>(kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer),
            kLiteRtTensorBufferTypeUserCustomBuffer + 1);
  EXPECT_NE(kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer,
            kLiteRtTensorBufferTypeUserCustomBufferEnd);
  // Pinned: litert_tensor_buffer_types.h lists 102 as reserved.
  EXPECT_EQ(static_cast<int>(kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer),
            102);
}

}  // namespace
}  // namespace litert::apple_coreai
