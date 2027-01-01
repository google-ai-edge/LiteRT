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

#include "litert/c/options/litert_cpu_options.h"

#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/test/matchers.h"

using testing::IsNull;
using testing::litert::IsError;

namespace {

auto CleanupOptionsOnScopeExit(LrtCpuOptions* options) {
  return absl::Cleanup([options] { LrtDestroyCpuOptions(options); });
}

TEST(LiteRtCpuOptionsTest, CreateErrorsOutWithNullptrParam) {
  EXPECT_THAT(LrtCreateCpuOptions(nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LiteRtCpuOptionsTest, CreateWorks) {
  LrtCpuOptions* options = nullptr;
  LITERT_ASSERT_OK(LrtCreateCpuOptions(&options));
  const auto _ = CleanupOptionsOnScopeExit(options);
  EXPECT_THAT(options, Not(IsNull()));
}

TEST(LiteRtCpuOptionsTest, GetOpaqueCpuOptionsDataWorks) {
  LrtCpuOptions* options = nullptr;
  LITERT_ASSERT_OK(LrtCreateCpuOptions(&options));
  const auto _ = CleanupOptionsOnScopeExit(options);

  const char* identifier;
  void* payload;
  void (*payload_deleter)(void*);
  LITERT_ASSERT_OK(LrtGetOpaqueCpuOptionsData(options, &identifier, &payload,
                                              &payload_deleter));
  EXPECT_STREQ(identifier, LrtGetCpuOptionsIdentifier());

  LiteRtOpaqueOptions opaque_options;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_options));
  LiteRtDestroyOpaqueOptions(opaque_options);
}

class LiteRtCpuOptionsFieldsTest : public testing::Test {
  void SetUp() override {
    LITERT_ASSERT_OK(LrtCreateCpuOptions(&cpu_options_));
  }

  void TearDown() override { LrtDestroyCpuOptions(cpu_options_); }

 protected:
  LrtCpuOptions* cpu_options_;
};

TEST_F(LiteRtCpuOptionsFieldsTest, GetOpaqueCpuOptionsDataFailsWithNullArgs) {
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;

  EXPECT_THAT(LrtGetOpaqueCpuOptionsData(nullptr, &identifier, &payload,
                                         &payload_deleter),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtGetOpaqueCpuOptionsData(cpu_options_, nullptr, &payload,
                                         &payload_deleter),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LrtGetOpaqueCpuOptionsData(cpu_options_, &identifier, nullptr,
                                         &payload_deleter),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      LrtGetOpaqueCpuOptionsData(cpu_options_, &identifier, &payload, nullptr),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(LiteRtCpuOptionsFieldsTest, GetOpaqueCpuOptionsDataSerializesSetFields) {
  LITERT_EXPECT_OK(
      LrtSetCpuOptionsKernelMode(cpu_options_, kLiteRtCpuKernelModeDelegate));
  LITERT_EXPECT_OK(LrtSetCpuOptionsEnableYNNPack(cpu_options_, true));
  LITERT_EXPECT_OK(LrtSetCpuOptionsYNNPackAllowedOps(cpu_options_, "op1,op2"));
  LITERT_EXPECT_OK(LrtSetCpuOptionsNumThread(cpu_options_, 4));
  LITERT_EXPECT_OK(LrtSetCpuOptionsXNNPackFlags(cpu_options_, 7));
  LITERT_EXPECT_OK(
      LrtSetCpuOptionsHintFullyDelegatedToSingleDelegate(cpu_options_, true));
  LITERT_EXPECT_OK(LrtSetCpuOptionsXnnPackWeightCachePath(
      cpu_options_, "a/path/to/the/cache"));

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCpuOptionsData(cpu_options_, &identifier,
                                              &payload, &payload_deleter));

  EXPECT_STREQ(identifier, LrtGetCpuOptionsIdentifier());
  EXPECT_STREQ(static_cast<const char*>(payload),
               "kernel_mode = \"delegate\"\n"
               "enable_ynnpack = true\n"
               "ynnpack_allowed_ops = \"op1,op2\"\n"
               "num_threads = 4\n"
               "flags = 7\n"
               "hint_fully_delegated_to_single_delegate = true\n"
               "weight_cache_file_path = \"a/path/to/the/cache\"\n");

  payload_deleter(payload);
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetAndGetNumThreads) {
  const int expected_num_threads = 4;
  int num_threads = -1;

  // Initial state should be NotFound (or default if we decided to set defaults,
  // but struct has optional) Actually the struct has optional, so Get should
  // return NotFound if not set.
  EXPECT_THAT(LrtGetCpuOptionsNumThread(cpu_options_, &num_threads),
              IsError(kLiteRtStatusErrorNotFound));

  // Actual test.
  LITERT_EXPECT_OK(
      LrtSetCpuOptionsNumThread(cpu_options_, expected_num_threads));
  LITERT_EXPECT_OK(LrtGetCpuOptionsNumThread(cpu_options_, &num_threads));
  ASSERT_EQ(num_threads, expected_num_threads);
}

TEST_F(LiteRtCpuOptionsFieldsTest, XnnpackModeIsDelegateModeAlias) {
  EXPECT_EQ(kLiteRtCpuKernelModeXnnpack, kLiteRtCpuKernelModeDelegate);
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetAndGetKernelMode) {
  LiteRtCpuKernelMode kernel_mode = kLiteRtCpuKernelModeDelegate;

  EXPECT_THAT(LrtGetCpuOptionsKernelMode(cpu_options_, &kernel_mode),
              IsError(kLiteRtStatusErrorNotFound));

  LITERT_EXPECT_OK(
      LrtSetCpuOptionsKernelMode(cpu_options_, kLiteRtCpuKernelModeBuiltin));
  LITERT_EXPECT_OK(LrtGetCpuOptionsKernelMode(cpu_options_, &kernel_mode));
  ASSERT_EQ(kernel_mode, kLiteRtCpuKernelModeBuiltin);
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetAndGetEnableYNNPack) {
  bool enable_ynnpack = false;

  EXPECT_THAT(LrtGetCpuOptionsEnableYNNPack(cpu_options_, &enable_ynnpack),
              IsError(kLiteRtStatusErrorNotFound));

  LITERT_EXPECT_OK(LrtSetCpuOptionsEnableYNNPack(cpu_options_, true));
  LITERT_EXPECT_OK(
      LrtGetCpuOptionsEnableYNNPack(cpu_options_, &enable_ynnpack));
  EXPECT_TRUE(enable_ynnpack);
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetAndGetYNNPackAllowedOps) {
  const char* allowed_ops = nullptr;

  EXPECT_THAT(LrtGetCpuOptionsYNNPackAllowedOps(cpu_options_, &allowed_ops),
              IsError(kLiteRtStatusErrorNotFound));

  LITERT_EXPECT_OK(LrtSetCpuOptionsYNNPackAllowedOps(cpu_options_, "op1,op2"));
  LITERT_EXPECT_OK(
      LrtGetCpuOptionsYNNPackAllowedOps(cpu_options_, &allowed_ops));
  EXPECT_STREQ(allowed_ops, "op1,op2");
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetAndGetXNNPackFlags) {
  const uint32_t expected_flags = 4;
  uint32_t flags = 0;

  EXPECT_THAT(LrtGetCpuOptionsXNNPackFlags(cpu_options_, &flags),
              IsError(kLiteRtStatusErrorNotFound));

  LITERT_EXPECT_OK(LrtSetCpuOptionsXNNPackFlags(cpu_options_, expected_flags));
  LITERT_EXPECT_OK(LrtGetCpuOptionsXNNPackFlags(cpu_options_, &flags));
  ASSERT_EQ(flags, expected_flags);
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetAndGetXNNPackWeightCachePath) {
  const absl::string_view expected_path = "a/path/to/the/cache";
  const char* path = nullptr;

  EXPECT_THAT(LrtGetCpuOptionsXnnPackWeightCachePath(cpu_options_, &path),
              IsError(kLiteRtStatusErrorNotFound));

  LITERT_EXPECT_OK(LrtSetCpuOptionsXnnPackWeightCachePath(
      cpu_options_, expected_path.data()));
  LITERT_EXPECT_OK(LrtGetCpuOptionsXnnPackWeightCachePath(cpu_options_, &path));
  ASSERT_EQ(path, expected_path);
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetXNNPackWeightCachePathFailsWithNullPath) {
  EXPECT_THAT(LrtSetCpuOptionsXnnPackWeightCachePath(cpu_options_, nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(LiteRtCpuOptionsFieldsTest, SetAndGetXNNPackWeightCacheDescriptor) {
  const int expected_fd = 1234;
  int fd;

  EXPECT_THAT(
      LrtGetCpuOptionsXnnPackWeightCacheFileDescriptor(cpu_options_, &fd),
      IsError(kLiteRtStatusErrorNotFound));

  LITERT_EXPECT_OK(LrtSetCpuOptionsXnnPackWeightCacheFileDescriptor(
      cpu_options_, expected_fd));
  LITERT_EXPECT_OK(
      LrtGetCpuOptionsXnnPackWeightCacheFileDescriptor(cpu_options_, &fd));
  ASSERT_EQ(fd, expected_fd);
}

TEST_F(LiteRtCpuOptionsFieldsTest,
       SetXNNPackWeightCacheFailsIfBothPathAndDescriptorAreSet) {
  const absl::string_view path = "a/path/to/the/cache";
  const int fd = 1234;

  LITERT_EXPECT_OK(
      LrtSetCpuOptionsXnnPackWeightCachePath(cpu_options_, path.data()));
  EXPECT_THAT(
      LrtSetCpuOptionsXnnPackWeightCacheFileDescriptor(cpu_options_, fd),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

// Opaque option identifiers are a wire contract between the client-side API
// and the LiteRT runtime, which can come from different LiteRT versions (e.g.
// LiteRT in Google Play services, or a dynamically loaded libLiteRt.so).
// Renaming one makes the options silently ignored on a version mismatch, so
// this value must never change.
TEST(LiteRtCpuOptionsTest, IdentifierIsStable) {
  EXPECT_STREQ(LrtGetCpuOptionsIdentifier(), "xnnpack");
}

}  // namespace
