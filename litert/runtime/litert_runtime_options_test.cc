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

#include "litert/runtime/litert_runtime_options.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "toml.hpp"  // from @tomlplusplus

namespace {

using litert::internal::ParseLiteRtRuntimeOptions;

TEST(LiteRtRuntimeOptionsTest, ParseWorks) {
  std::string toml_str = R"(
    enable_profiling = true
    compress_quantization_zero_points = false
    error_reporter_mode = 1
    disable_delegate_clustering = false
    selected_signature_keys = ["decode", "prefill"]
  )";

  LiteRtRuntimeOptionsT options;
  EXPECT_EQ(
      ParseLiteRtRuntimeOptions(toml_str.data(), toml_str.size(), &options),
      kLiteRtStatusOk);

  // Verify against expected values
  EXPECT_TRUE(options.enable_profiling);
  EXPECT_FALSE(options.compress_quantization_zero_points);
  EXPECT_EQ(options.error_reporter_mode,
            static_cast<LiteRtErrorReporterMode>(1));
  EXPECT_FALSE(options.disable_delegate_clustering);
  EXPECT_THAT(options.selected_signature_keys,
              ::testing::ElementsAre("decode", "prefill"));

  // Verify against tomlplusplus
  auto toml_tbl = toml::parse(toml_str);
  EXPECT_EQ(options.enable_profiling,
            toml_tbl["enable_profiling"].value<bool>().value());
  EXPECT_EQ(
      options.compress_quantization_zero_points,
      toml_tbl["compress_quantization_zero_points"].value<bool>().value());
  EXPECT_EQ(static_cast<int>(options.error_reporter_mode),
            toml_tbl["error_reporter_mode"].value<int>().value());
  EXPECT_EQ(options.disable_delegate_clustering,
            toml_tbl["disable_delegate_clustering"].value<bool>().value());
}

TEST(LiteRtRuntimeOptionsTest, ParseWorksWithCommentsAndWhitespace) {
  std::string toml_str = R"(
    # This is a comment
    enable_profiling = true
    compress_quantization_zero_points = true
    error_reporter_mode = 0
    disable_delegate_clustering = true
  )";

  LiteRtRuntimeOptionsT options;
  EXPECT_EQ(
      ParseLiteRtRuntimeOptions(toml_str.data(), toml_str.size(), &options),
      kLiteRtStatusOk);

  EXPECT_TRUE(options.enable_profiling);
  EXPECT_TRUE(options.compress_quantization_zero_points);
  EXPECT_EQ(options.error_reporter_mode,
            static_cast<LiteRtErrorReporterMode>(0));
  EXPECT_TRUE(options.disable_delegate_clustering);
}

TEST(LiteRtRuntimeOptionsTest, ParseInvalidBool) {
  std::string toml_str = "enable_profiling = not_a_bool";
  LiteRtRuntimeOptionsT options;

  EXPECT_EQ(
      ParseLiteRtRuntimeOptions(toml_str.data(), toml_str.size(), &options),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_FALSE(options.enable_profiling);  // Default is unset (false)
}

TEST(LiteRtRuntimeOptionsTest, ParseFailOnCompilerPluginError) {
  // Unset by default, also when other options are given.
  std::string without_key = "enable_profiling = true";
  LiteRtRuntimeOptionsT defaults;
  EXPECT_EQ(ParseLiteRtRuntimeOptions(without_key.data(), without_key.size(),
                                      &defaults),
            kLiteRtStatusOk);
  EXPECT_FALSE(defaults.fail_on_compiler_plugin_error);

  std::string with_key = "fail_on_compiler_plugin_error = true";
  LiteRtRuntimeOptionsT options;
  EXPECT_EQ(
      ParseLiteRtRuntimeOptions(with_key.data(), with_key.size(), &options),
      kLiteRtStatusOk);
  EXPECT_TRUE(options.fail_on_compiler_plugin_error);
  // The other options keep their defaults.
  EXPECT_FALSE(options.enable_profiling);
  EXPECT_THAT(options.selected_signature_keys, ::testing::IsEmpty());
}

// Opaque option identifiers are a wire contract between the client-side API
// and the LiteRT runtime, which can come from different LiteRT versions (e.g.
// LiteRT in Google Play services, or a dynamically loaded libLiteRt.so).
// Renaming one makes the options silently ignored on a version mismatch, so
// this value must never change.
TEST(LiteRtRuntimeOptionsTest, IdentifierIsStable) {
  EXPECT_STREQ(LiteRtRuntimeOptionsT::Identifier(), "runtime_options_string");
}

}  // namespace
