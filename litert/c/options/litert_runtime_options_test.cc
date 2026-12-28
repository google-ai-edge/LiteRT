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

#include "litert/c/options/litert_runtime_options.h"

#include <stdlib.h>

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/runtime/litert_runtime_options.h"
#include "litert/test/matchers.h"
#include "toml.hpp"  // from @tomlplusplus

namespace {

using ::testing::StrEq;
using ::testing::litert::IsError;

TEST(LiteRtRuntimeOptionsTest, CreateErrorsOutWithNullptrParam) {
  EXPECT_THAT(LrtCreateRuntimeOptions(nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(LiteRtRuntimeOptionsTest, CreateWorks) {
  LrtRuntimeOptions* options = nullptr;
  LITERT_ASSERT_OK(LrtCreateRuntimeOptions(&options));
  EXPECT_NE(options, nullptr);

  // Verify defaults
  bool enable_profiling;
  EXPECT_EQ(LrtGetRuntimeOptionsEnableProfiling(options, &enable_profiling),
            kLiteRtStatusErrorNotFound);

  LiteRtErrorReporterMode error_reporter_mode;
  EXPECT_EQ(
      LrtGetRuntimeOptionsErrorReporterMode(options, &error_reporter_mode),
      kLiteRtStatusErrorNotFound);

  bool compress_quantization_zero_points;
  EXPECT_EQ(LrtGetRuntimeOptionsCompressQuantizationZeroPoints(
                options, &compress_quantization_zero_points),
            kLiteRtStatusErrorNotFound);

  bool disable_delegate_clustering;
  EXPECT_EQ(LrtGetRuntimeOptionsDisableDelegateClustering(
                options, &disable_delegate_clustering),
            kLiteRtStatusErrorNotFound);

  bool fail_on_compiler_plugin_error;
  EXPECT_EQ(LrtGetRuntimeOptionsFailOnCompilerPluginError(
                options, &fail_on_compiler_plugin_error),
            kLiteRtStatusErrorNotFound);

  LrtDestroyRuntimeOptions(options);
}

TEST(LiteRtRuntimeOptionsTest, FailOnCompilerPluginErrorRoundTrips) {
  LrtRuntimeOptions* options = nullptr;
  LITERT_ASSERT_OK(LrtCreateRuntimeOptions(&options));

  EXPECT_EQ(LrtSetRuntimeOptionsFailOnCompilerPluginError(nullptr, true),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetRuntimeOptionsFailOnCompilerPluginError(options, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LITERT_ASSERT_OK(
      LrtSetRuntimeOptionsFailOnCompilerPluginError(options, true));
  bool fail_on_compiler_plugin_error = false;
  LITERT_ASSERT_OK(LrtGetRuntimeOptionsFailOnCompilerPluginError(
      options, &fail_on_compiler_plugin_error));
  EXPECT_TRUE(fail_on_compiler_plugin_error);

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueRuntimeOptionsData(options, &identifier,
                                                  &payload, &payload_deleter));
  absl::string_view payload_str(static_cast<char*>(payload));

  auto toml_tbl = toml::parse(payload_str);
  ASSERT_TRUE(toml_tbl["fail_on_compiler_plugin_error"]);
  EXPECT_TRUE(toml_tbl["fail_on_compiler_plugin_error"].value<bool>().value());

  // The runtime reads it back from the payload.
  LiteRtRuntimeOptionsT runtime_options;
  EXPECT_EQ(litert::internal::ParseLiteRtRuntimeOptions(
                payload_str.data(), payload_str.size(), &runtime_options),
            kLiteRtStatusOk);
  EXPECT_TRUE(runtime_options.fail_on_compiler_plugin_error);

  payload_deleter(payload);
  LrtDestroyRuntimeOptions(options);
}

TEST(LiteRtRuntimeOptionsTest, OpaqueOptionsSerialization) {
  LrtRuntimeOptions* options = nullptr;
  LITERT_ASSERT_OK(LrtCreateRuntimeOptions(&options));

  const bool kEnableProfiling = true;
  const auto kErrorReporterMode = kLiteRtErrorReporterModeStderr;
  const bool kCompressZeroPoints = true;
  const bool kDisableDelegateClustering = true;
  const std::vector<std::string> kSelectedSignatures = {"decode", "prefill"};

  LITERT_ASSERT_OK(
      LrtSetRuntimeOptionsEnableProfiling(options, kEnableProfiling));
  LITERT_ASSERT_OK(
      LrtSetRuntimeOptionsErrorReporterMode(options, kErrorReporterMode));
  LITERT_ASSERT_OK(LrtSetRuntimeOptionsCompressQuantizationZeroPoints(
      options, kCompressZeroPoints));
  LITERT_ASSERT_OK(LrtSetRuntimeOptionsDisableDelegateClustering(
      options, kDisableDelegateClustering));
  LITERT_ASSERT_OK(
      LrtSetRuntimeOptionsSelectedSignatures(options, kSelectedSignatures));

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueRuntimeOptionsData(options, &identifier,
                                                  &payload, &payload_deleter));

  LiteRtOpaqueOptions opaque_options = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_options));

  // Verify identifier
  const char* id = nullptr;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsIdentifier(opaque_options, &id));
  EXPECT_THAT(id, StrEq(LrtGetRuntimeOptionsIdentifier()));

  // Verify payload with Toml parser
  void* payload_void = nullptr;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsData(opaque_options, &payload_void));
  absl::string_view payload_str(static_cast<char*>(payload_void));

  auto toml_tbl = toml::parse(payload_str);
  EXPECT_EQ(toml_tbl["enable_profiling"].value<bool>().value(),
            kEnableProfiling);
  EXPECT_EQ(toml_tbl["error_reporter_mode"].value<int>().value(),
            static_cast<int>(kErrorReporterMode));
  EXPECT_EQ(toml_tbl["compress_quantization_zero_points"].value<bool>().value(),
            kCompressZeroPoints);
  EXPECT_EQ(toml_tbl["disable_delegate_clustering"].value<bool>().value(),
            kDisableDelegateClustering);

  // Verify payload with our parser
  LiteRtRuntimeOptionsT runtime_options;
  EXPECT_EQ(litert::internal::ParseLiteRtRuntimeOptions(
                payload_str.data(), payload_str.size(), &runtime_options),
            kLiteRtStatusOk);
  EXPECT_EQ(runtime_options.enable_profiling, kEnableProfiling);
  EXPECT_EQ(runtime_options.error_reporter_mode, kErrorReporterMode);
  EXPECT_EQ(runtime_options.compress_quantization_zero_points,
            kCompressZeroPoints);
  EXPECT_EQ(runtime_options.disable_delegate_clustering,
            kDisableDelegateClustering);
  EXPECT_THAT(runtime_options.selected_signature_keys,
              ::testing::ElementsAre("decode", "prefill"));

  LiteRtDestroyOpaqueOptions(opaque_options);
  LrtDestroyRuntimeOptions(options);
}

TEST(LiteRtRuntimeOptionsTest, OpaqueOptionsSerializationOptionality) {
  LrtRuntimeOptions* options = nullptr;
  LITERT_ASSERT_OK(LrtCreateRuntimeOptions(&options));

  // Only set enable_profiling
  const bool kEnableProfiling = true;
  LITERT_ASSERT_OK(
      LrtSetRuntimeOptionsEnableProfiling(options, kEnableProfiling));

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueRuntimeOptionsData(options, &identifier,
                                                  &payload, &payload_deleter));

  LiteRtOpaqueOptions opaque_options = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_options));

  // Verify payload
  void* payload_void = nullptr;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsData(opaque_options, &payload_void));
  absl::string_view payload_str(static_cast<char*>(payload_void));

  auto toml_tbl = toml::parse(payload_str);
  EXPECT_TRUE(toml_tbl["enable_profiling"]);
  EXPECT_EQ(toml_tbl["enable_profiling"].value<bool>().value(),
            kEnableProfiling);

  // Verify other options are NOT present
  EXPECT_FALSE(toml_tbl["error_reporter_mode"]);
  EXPECT_FALSE(toml_tbl["compress_quantization_zero_points"]);
  EXPECT_FALSE(toml_tbl["disable_delegate_clustering"]);
  EXPECT_FALSE(toml_tbl["selected_signature_keys"]);
  EXPECT_FALSE(toml_tbl["fail_on_compiler_plugin_error"]);

  LiteRtDestroyOpaqueOptions(opaque_options);
  LrtDestroyRuntimeOptions(options);
}

TEST(LiteRtRuntimeOptionsTest, SelectedSignaturesValidatesInput) {
  LrtRuntimeOptions* options = nullptr;
  LITERT_ASSERT_OK(LrtCreateRuntimeOptions(&options));

  const std::vector<std::string> keys = {"decode", "prefill"};
  EXPECT_EQ(LrtSetRuntimeOptionsSelectedSignatures(options, keys),
            kLiteRtStatusOk);

  EXPECT_EQ(LrtSetRuntimeOptionsSelectedSignatures(nullptr, keys),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtSetRuntimeOptionsSelectedSignatures(options, {}),
            kLiteRtStatusErrorInvalidArgument);

  EXPECT_EQ(LrtSetRuntimeOptionsSelectedSignatures(options, {""}),
            kLiteRtStatusErrorInvalidArgument);

  EXPECT_EQ(
      LrtSetRuntimeOptionsSelectedSignatures(options, {"decode", "decode"}),
      kLiteRtStatusErrorInvalidArgument);

  LrtDestroyRuntimeOptions(options);
}

// Opaque option identifiers are a wire contract between the client-side API
// and the LiteRT runtime, which can come from different LiteRT versions (e.g.
// LiteRT in Google Play services, or a dynamically loaded libLiteRt.so).
// Renaming one makes the options silently ignored on a version mismatch, so
// this value must never change.
TEST(LiteRtRuntimeOptionsTest, IdentifierIsStable) {
  EXPECT_STREQ(LrtGetRuntimeOptionsIdentifier(), "runtime_options_string");
}

}  // namespace
