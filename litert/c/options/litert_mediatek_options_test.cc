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
#include "litert/c/options/litert_mediatek_options.h"

#include <cstdint>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/options/litert_mediatek_options.h"
#include "litert/test/matchers.h"

namespace litert::mediatek {
namespace {

void SerializeAndParse(LrtMediatekOptions* payload,
                       LrtMediatekOptions** parsed) {
  const char* identifier;
  void* raw_payload = nullptr;
  void (*payload_deleter)(void*);
  LITERT_ASSERT_OK(LrtGetOpaqueMediatekOptionsData(
      payload, &identifier, &raw_payload, &payload_deleter));
  EXPECT_STREQ(identifier, "mediatek");
  const char* toml_str = static_cast<const char*>(raw_payload);

  LITERT_ASSERT_OK(LrtCreateMediatekOptionsFromToml(toml_str, parsed));

  payload_deleter(raw_payload);
}

TEST(LrtMediatekOptionsTest, GetOpaqueDataEmpty) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*);
  LITERT_ASSERT_OK(LrtGetOpaqueMediatekOptionsData(options, &identifier,
                                                   &payload, &payload_deleter));

  EXPECT_STREQ(identifier, "mediatek");
  const char* toml_str = static_cast<const char*>(payload);
  EXPECT_STREQ(toml_str, "");

  payload_deleter(payload);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, NeronSDKVersionType) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  LiteRtMediatekOptionsNeronSDKVersionType sdk_version_type;
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsNeronSDKVersionType(options, &sdk_version_type));
  EXPECT_EQ(sdk_version_type,
            kLiteRtMediatekOptionsNeronSDKVersionTypeVersion8);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsNeronSDKVersionType(
      options, kLiteRtMediatekOptionsNeronSDKVersionTypeVersion10));
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsNeronSDKVersionType(options, &sdk_version_type));
  EXPECT_EQ(sdk_version_type,
            kLiteRtMediatekOptionsNeronSDKVersionTypeVersion10);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsNeronSDKVersionType(
      options, kLiteRtMediatekOptionsNeronSDKVersionTypeVersion7));
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsNeronSDKVersionType(options, &sdk_version_type));
  EXPECT_EQ(sdk_version_type,
            kLiteRtMediatekOptionsNeronSDKVersionTypeVersion7);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  LiteRtMediatekOptionsNeronSDKVersionType parsed_ver;
  LrtGetMediatekOptionsNeronSDKVersionType(parsed, &parsed_ver);
  EXPECT_EQ(parsed_ver, kLiteRtMediatekOptionsNeronSDKVersionTypeVersion7);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, GemmaCompilerOptimizations) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  bool gemma_optimizations;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsGemmaCompilerOptimizations(
      options, &gemma_optimizations));
  EXPECT_FALSE(gemma_optimizations);

  LITERT_ASSERT_OK(
      LrtSetMediatekOptionsGemmaCompilerOptimizations(options, true));
  LITERT_ASSERT_OK(LrtGetMediatekOptionsGemmaCompilerOptimizations(
      options, &gemma_optimizations));
  EXPECT_TRUE(gemma_optimizations);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  bool parsed_gemma;
  LrtGetMediatekOptionsGemmaCompilerOptimizations(parsed, &parsed_gemma);
  EXPECT_TRUE(parsed_gemma);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, PerformanceMode) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  bool has_performance_mode = true;
  EXPECT_EQ(
      LrtHasMediatekOptionsPerformanceMode(nullptr, &has_performance_mode),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtHasMediatekOptionsPerformanceMode(options, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LITERT_ASSERT_OK(
      LrtHasMediatekOptionsPerformanceMode(options, &has_performance_mode));
  EXPECT_FALSE(has_performance_mode);

  LiteRtMediatekNeuronAdapterPerformanceMode performance_mode;
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsPerformanceMode(options, &performance_mode));
  EXPECT_EQ(
      performance_mode,
      kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferSustainedSpeed);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsPerformanceMode(
      options,
      kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferLowPower));
  LITERT_ASSERT_OK(
      LrtHasMediatekOptionsPerformanceMode(options, &has_performance_mode));
  EXPECT_TRUE(has_performance_mode);
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsPerformanceMode(options, &performance_mode));
  EXPECT_EQ(performance_mode,
            kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferLowPower);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  bool parsed_has_perf = false;
  LITERT_ASSERT_OK(
      LrtHasMediatekOptionsPerformanceMode(parsed, &parsed_has_perf));
  EXPECT_TRUE(parsed_has_perf);
  LiteRtMediatekNeuronAdapterPerformanceMode parsed_perf;
  LrtGetMediatekOptionsPerformanceMode(parsed, &parsed_perf);
  EXPECT_EQ(parsed_perf,
            kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferLowPower);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, L1CacheOptimizations) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  bool l1_cache_optimizations;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsL1CacheOptimizations(
      options, &l1_cache_optimizations));
  EXPECT_FALSE(l1_cache_optimizations);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsL1CacheOptimizations(options, true));
  LITERT_ASSERT_OK(LrtGetMediatekOptionsL1CacheOptimizations(
      options, &l1_cache_optimizations));
  EXPECT_TRUE(l1_cache_optimizations);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  bool parsed_l1;
  LrtGetMediatekOptionsL1CacheOptimizations(parsed, &parsed_l1);
  EXPECT_TRUE(parsed_l1);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, OptimizationHint) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  LiteRtMediatekNeuronAdapterOptimizationHint optimization_hint;
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsOptimizationHint(options, &optimization_hint));
  EXPECT_EQ(optimization_hint,
            kLiteRtMediatekNeuronAdapterOptimizationHintNormal);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsOptimizationHint(
      options, kLiteRtMediatekNeuronAdapterOptimizationHintLowLatency));
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsOptimizationHint(options, &optimization_hint));
  EXPECT_EQ(optimization_hint,
            kLiteRtMediatekNeuronAdapterOptimizationHintLowLatency);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  LiteRtMediatekNeuronAdapterOptimizationHint parsed_hint;
  LrtGetMediatekOptionsOptimizationHint(parsed, &parsed_hint);
  EXPECT_EQ(parsed_hint,
            kLiteRtMediatekNeuronAdapterOptimizationHintLowLatency);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, DisableDlaDirRemoval) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  bool disable_dla_dir_removal;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsDisableDlaDirRemoval(
      options, &disable_dla_dir_removal));
  EXPECT_FALSE(disable_dla_dir_removal);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsDisableDlaDirRemoval(options, true));
  LITERT_ASSERT_OK(LrtGetMediatekOptionsDisableDlaDirRemoval(
      options, &disable_dla_dir_removal));
  EXPECT_TRUE(disable_dla_dir_removal);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  bool parsed_disable;
  LrtGetMediatekOptionsDisableDlaDirRemoval(parsed, &parsed_disable);
  EXPECT_TRUE(parsed_disable);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, UseGetSupportedOperations) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  bool use_get_supported_operations;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsUseGetSupportedOperations(
      options, &use_get_supported_operations));
  EXPECT_TRUE(use_get_supported_operations);

  LITERT_ASSERT_OK(
      LrtSetMediatekOptionsUseGetSupportedOperations(options, false));
  LITERT_ASSERT_OK(LrtGetMediatekOptionsUseGetSupportedOperations(
      options, &use_get_supported_operations));
  EXPECT_FALSE(use_get_supported_operations);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  bool parsed_use;
  LrtGetMediatekOptionsUseGetSupportedOperations(parsed, &parsed_use);
  EXPECT_FALSE(parsed_use);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, MediatekDlaDir) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  const char* mediatek_dla_dir;
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsMediatekDlaDir(options, &mediatek_dla_dir));
  EXPECT_STREQ(mediatek_dla_dir, "");

  const char* test_dir = "/test/dir";
  LITERT_ASSERT_OK(LrtSetMediatekOptionsMediatekDlaDir(options, test_dir));
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsMediatekDlaDir(options, &mediatek_dla_dir));
  EXPECT_STREQ(mediatek_dla_dir, test_dir);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  const char* parsed_dla_dir;
  LrtGetMediatekOptionsMediatekDlaDir(parsed, &parsed_dla_dir);
  EXPECT_STREQ(parsed_dla_dir, test_dir);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, AotCompilationOptions) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  const char* aot_compilation_options;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsAotCompilationOptions(
      options, &aot_compilation_options));
  EXPECT_STREQ(aot_compilation_options, "");

  const char* test_options = "--test_flag=value --another_flag";
  LITERT_ASSERT_OK(
      LrtSetMediatekOptionsAotCompilationOptions(options, test_options));
  LITERT_ASSERT_OK(LrtGetMediatekOptionsAotCompilationOptions(
      options, &aot_compilation_options));
  EXPECT_STREQ(aot_compilation_options, test_options);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  const char* parsed_aot;
  LrtGetMediatekOptionsAotCompilationOptions(parsed, &parsed_aot);
  EXPECT_STREQ(parsed_aot, test_options);

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, OptionBundleDefaults) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  const char* option_bundle;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsOptionBundle(options, &option_bundle));
  EXPECT_STREQ(option_bundle, "");

  const char* option_bundle_decode;
  LITERT_ASSERT_OK(
      LrtGetMediatekOptionsOptionBundleDecode(options, &option_bundle_decode));
  EXPECT_STREQ(option_bundle_decode, "gemma-decode-accuracy");

  const char* option_bundle_prefill;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsOptionBundlePrefill(
      options, &option_bundle_prefill));
  EXPECT_STREQ(option_bundle_prefill, "gemma-prefill-accuracy");

  // The defaults must survive a trip through the opaque payload.
  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  const char* parsed_decode;
  LrtGetMediatekOptionsOptionBundleDecode(parsed, &parsed_decode);
  EXPECT_STREQ(parsed_decode, "gemma-decode-accuracy");
  const char* parsed_prefill;
  LrtGetMediatekOptionsOptionBundlePrefill(parsed, &parsed_prefill);
  EXPECT_STREQ(parsed_prefill, "gemma-prefill-accuracy");

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, OptionBundleOverrides) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  LITERT_ASSERT_OK(LrtSetMediatekOptionsOptionBundle(options, "all-bundle"));
  LITERT_ASSERT_OK(
      LrtSetMediatekOptionsOptionBundleDecode(options, "decode-bundle"));
  LITERT_ASSERT_OK(
      LrtSetMediatekOptionsOptionBundlePrefill(options, "prefill-bundle"));

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);

  const char* parsed_bundle;
  LrtGetMediatekOptionsOptionBundle(parsed, &parsed_bundle);
  EXPECT_STREQ(parsed_bundle, "all-bundle");
  const char* parsed_decode;
  LrtGetMediatekOptionsOptionBundleDecode(parsed, &parsed_decode);
  EXPECT_STREQ(parsed_decode, "decode-bundle");
  const char* parsed_prefill;
  LrtGetMediatekOptionsOptionBundlePrefill(parsed, &parsed_prefill);
  EXPECT_STREQ(parsed_prefill, "prefill-bundle");

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, BoostHint) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  int32_t boost_hint;
  EXPECT_EQ(LrtSetMediatekOptionsBoostHint(nullptr, 50),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetMediatekOptionsBoostHint(nullptr, &boost_hint),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetMediatekOptionsBoostHint(options, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  EXPECT_EQ(LrtGetMediatekOptionsBoostHint(options, &boost_hint),
            kLiteRtStatusErrorNotFound);

  // Unset boost_hint must be omitted from the serialized TOML payload and
  // remain unset after round-tripping through TOML.
  {
    const char* identifier;
    void* payload = nullptr;
    void (*payload_deleter)(void*);
    LITERT_ASSERT_OK(LrtGetOpaqueMediatekOptionsData(
        options, &identifier, &payload, &payload_deleter));
    EXPECT_FALSE(absl::StrContains(static_cast<const char*>(payload),
                                   "boost_hint"));
    payload_deleter(payload);

    LrtMediatekOptions* empty_parsed = nullptr;
    SerializeAndParse(options, &empty_parsed);
    EXPECT_EQ(LrtGetMediatekOptionsBoostHint(empty_parsed, &boost_hint),
              kLiteRtStatusErrorNotFound);
    bool empty_has_perf = true;
    LITERT_ASSERT_OK(
        LrtHasMediatekOptionsPerformanceMode(empty_parsed, &empty_has_perf));
    EXPECT_FALSE(empty_has_perf);
    LrtDestroyMediatekOptions(empty_parsed);
  }

  EXPECT_EQ(LrtSetMediatekOptionsBoostHint(options, -1),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtSetMediatekOptionsBoostHint(options, 101),
            kLiteRtStatusErrorInvalidArgument);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsBoostHint(options, 0));
  LITERT_ASSERT_OK(LrtGetMediatekOptionsBoostHint(options, &boost_hint));
  EXPECT_EQ(boost_hint, 0);

  LITERT_ASSERT_OK(LrtSetMediatekOptionsBoostHint(options, 50));
  LITERT_ASSERT_OK(LrtGetMediatekOptionsBoostHint(options, &boost_hint));
  EXPECT_EQ(boost_hint, 50);

  LrtMediatekOptions* parsed;
  SerializeAndParse(options, &parsed);
  int32_t parsed_boost_hint;
  LITERT_ASSERT_OK(LrtGetMediatekOptionsBoostHint(parsed, &parsed_boost_hint));
  EXPECT_EQ(parsed_boost_hint, 50);

  // Invalid TOML values (out-of-range, negative, 64-bit truncation, non-int)
  // must fail parsing.
  for (const char* bad_toml : {"boost_hint = 150\n", "boost_hint = -1\n",
                               "boost_hint = 4294967346\n",
                               "boost_hint = \"abc\"\n"}) {
    LrtMediatekOptions* invalid_parsed = nullptr;
    EXPECT_NE(LrtCreateMediatekOptionsFromToml(bad_toml, &invalid_parsed),
              kLiteRtStatusOk)
        << bad_toml;
    EXPECT_EQ(invalid_parsed, nullptr);
  }

  LrtDestroyMediatekOptions(parsed);
  LrtDestroyMediatekOptions(options);
}

TEST(LrtMediatekOptionsTest, GetOpaqueDataPopulated) {
  LrtMediatekOptions* options;
  LITERT_ASSERT_OK(LrtCreateMediatekOptions(&options));

  LITERT_ASSERT_OK(LrtSetMediatekOptionsPerformanceMode(
      options,
      kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferFastSingleAnswer));
  LITERT_ASSERT_OK(LrtSetMediatekOptionsAotCompilationOptions(
      options, "--test_compilation"));

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*);
  LITERT_ASSERT_OK(LrtGetOpaqueMediatekOptionsData(options, &identifier,
                                                   &payload, &payload_deleter));

  EXPECT_STREQ(identifier, "mediatek");
  const char* toml_str = static_cast<const char*>(payload);
  EXPECT_TRUE(absl::StrContains(toml_str, "performance_mode = 1"));
  EXPECT_TRUE(absl::StrContains(
      toml_str, "aot_compilation_options = \"--test_compilation\""));

  payload_deleter(payload);
  LrtDestroyMediatekOptions(options);
}

TEST(MediatekOptionsTest, CppWrapper) {
  auto options_or = MediatekOptions::Create();
  ASSERT_TRUE(options_or.HasValue());
  auto options = std::move(options_or.Value());

  // Test default values
  EXPECT_EQ(options.GetNeronSDKVersionType(),
            MediatekOptions::NeronSDKVersion::kVersion8);
  EXPECT_EQ(options.GetPerformanceMode(),
            MediatekOptions::PerformanceMode::kSustainedSpeed);
  EXPECT_EQ(options.GetOptimizationHint(),
            MediatekOptions::OptimizationHint::kNormal);

  // Test setting values
  options.SetNeronSDKVersionType(MediatekOptions::NeronSDKVersion::kVersion7);
  EXPECT_EQ(options.GetNeronSDKVersionType(),
            MediatekOptions::NeronSDKVersion::kVersion7);

  options.SetPerformanceMode(MediatekOptions::PerformanceMode::kLowPower);
  EXPECT_EQ(options.GetPerformanceMode(),
            MediatekOptions::PerformanceMode::kLowPower);

  options.SetOptimizationHint(MediatekOptions::OptimizationHint::kLowLatency);
  EXPECT_EQ(options.GetOptimizationHint(),
            MediatekOptions::OptimizationHint::kLowLatency);

  EXPECT_EQ(options.GetOptionBundle(), "");
  EXPECT_EQ(options.GetOptionBundleDecode(), "gemma-decode-accuracy");
  EXPECT_EQ(options.GetOptionBundlePrefill(), "gemma-prefill-accuracy");

  options.SetOptionBundle("all-bundle");
  EXPECT_EQ(options.GetOptionBundle(), "all-bundle");
  options.SetOptionBundleDecode("decode-bundle");
  EXPECT_EQ(options.GetOptionBundleDecode(), "decode-bundle");
  options.SetOptionBundlePrefill("prefill-bundle");
  EXPECT_EQ(options.GetOptionBundlePrefill(), "prefill-bundle");

  EXPECT_EQ(options.GetBoostHint(), 100);
  LITERT_ASSERT_OK(options.SetBoostHint(25));
  EXPECT_EQ(options.GetBoostHint(), 25);
  EXPECT_FALSE(options.SetBoostHint(101).HasValue());
  EXPECT_EQ(options.GetBoostHint(), 25);
}

}  // namespace
}  // namespace litert::mediatek
