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

#include "litert/c/options/litert_google_tensor_options.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/options/litert_google_tensor_options_type.h"
#include "litert/cc/options/litert_google_tensor_options.h"
#include "litert/test/matchers.h"

namespace litert::google_tensor {
namespace {

void SerializeAndParse(LrtGoogleTensorOptions payload,
                       LrtGoogleTensorOptions* parsed) {
  const char* identifier;
  void* raw_payload = nullptr;
  void (*payload_deleter)(void*);
  LITERT_ASSERT_OK(LrtGetOpaqueGoogleTensorOptionsData(
      payload, &identifier, &raw_payload, &payload_deleter));
  EXPECT_STREQ(identifier, "google_tensor");
  const char* toml_str = static_cast<const char*>(raw_payload);

  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptionsFromToml(toml_str, parsed));

  payload_deleter(raw_payload);
}

TEST(LrtGoogleTensorOptionsTest, CreateAndGet) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  const char* identifier;
  void* payload;
  void (*payload_deleter)(void*);
  LITERT_ASSERT_OK(LrtGetOpaqueGoogleTensorOptionsData(
      options, &identifier, &payload, &payload_deleter));

  ASSERT_STREQ(identifier, "google_tensor");
  ASSERT_NE(payload, nullptr);

  payload_deleter(payload);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, OpaqueDataSerializesAndParsesSetFields) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetFloatTruncationType(
      options, kLiteRtGoogleTensorFloatTruncationTypeHalf));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetInt64ToInt32Truncation(options, true));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetOutputDir(options, "/tmp/test_dir"));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetDumpOpTimings(options, true));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetEnableLargeModelSupport(options, true));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetEnable4BitCompilation(options, true));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetShardingIntensity(
      options, kLiteRtGoogleTensorShardingIntensityExtensive));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetEnableDynamicRangeQuantization(options, true));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetPerformanceMode(
      options, kLiteRtGoogleTensorOptionsPerformanceModeBurst));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetOpFiltersProto(options, "proto"));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetExtraOptionsPath(
      options, "/tmp/extra_options.bin"));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetExtraOptions(options, "extra_opts"));

  const char* identifier;
  void* payload;
  void (*payload_deleter)(void*);
  LITERT_ASSERT_OK(LrtGetOpaqueGoogleTensorOptionsData(
      options, &identifier, &payload, &payload_deleter));

  ASSERT_STREQ(identifier, "google_tensor");
  EXPECT_STREQ(static_cast<const char*>(payload),
               "float_truncation_type = 3\n"
               "int64_to_int32_truncation = true\n"
               "output_dir = \"/tmp/test_dir\"\n"
               "dump_op_timings = true\n"
               "enable_large_model_support = true\n"
               "enable_four_bit_compilation = true\n"
               "sharding_intensity = 2\n"
               "enable_dynamic_range_quantization = true\n"
               "performance_mode = 5\n"
               "op_filters_proto = \"cHJvdG8=\"\n"
               "extra_options_path = \"/tmp/extra_options.bin\"\n"
               "extra_options = \"ZXh0cmFfb3B0cw==\"\n");

  LrtGoogleTensorOptions parsed;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptionsFromToml(
      static_cast<const char*>(payload), &parsed));

  LrtGoogleTensorOptionsTruncationType truncation_type;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetFloatTruncationType(parsed, &truncation_type));
  EXPECT_EQ(truncation_type, kLiteRtGoogleTensorFloatTruncationTypeHalf);

  bool int64_to_int32_truncation;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInt64ToInt32Truncation(
      parsed, &int64_to_int32_truncation));
  EXPECT_TRUE(int64_to_int32_truncation);

  const char* output_dir;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetOutputDir(parsed, &output_dir));
  EXPECT_STREQ(output_dir, "/tmp/test_dir");

  bool dump_op_timings;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetDumpOpTimings(parsed, &dump_op_timings));
  EXPECT_TRUE(dump_op_timings);

  bool enable_large_model_support;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetEnableLargeModelSupport(
      parsed, &enable_large_model_support));
  EXPECT_TRUE(enable_large_model_support);

  bool enable_4bit_compilation;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetEnable4BitCompilation(
      parsed, &enable_4bit_compilation));
  EXPECT_TRUE(enable_4bit_compilation);

  LrtGoogleTensorOptionsShardingIntensity sharding_intensity;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetShardingIntensity(parsed, &sharding_intensity));
  EXPECT_EQ(sharding_intensity, kLiteRtGoogleTensorShardingIntensityExtensive);

  bool enable_dynamic_range_quantization;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetEnableDynamicRangeQuantization(
      parsed, &enable_dynamic_range_quantization));
  EXPECT_TRUE(enable_dynamic_range_quantization);

  LiteRtGoogleTensorOptionsPerformanceMode performance_mode;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetPerformanceMode(parsed, &performance_mode));
  EXPECT_EQ(performance_mode, kLiteRtGoogleTensorOptionsPerformanceModeBurst);

  const char* op_filters_proto;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetOpFiltersProto(parsed, &op_filters_proto));
  EXPECT_STREQ(op_filters_proto, "proto");

  const char* extra_options_path;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetExtraOptionsPath(parsed, &extra_options_path));
  EXPECT_STREQ(extra_options_path, "/tmp/extra_options.bin");

  const char* extra_options;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetExtraOptions(parsed, &extra_options));
  EXPECT_STREQ(extra_options, "extra_opts");

  payload_deleter(payload);
  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, Int64ToInt32Truncation) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  bool int64_to_int32_truncation;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInt64ToInt32Truncation(
      options, &int64_to_int32_truncation));
  ASSERT_FALSE(int64_to_int32_truncation);

  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetInt64ToInt32Truncation(options, true));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInt64ToInt32Truncation(
      options, &int64_to_int32_truncation));
  ASSERT_TRUE(int64_to_int32_truncation);

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  bool parsed_truncation;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInt64ToInt32Truncation(
      parsed, &parsed_truncation));
  EXPECT_TRUE(parsed_truncation);

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, OutputDir) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  const char* output_dir;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetOutputDir(options, &output_dir));
  ASSERT_STREQ(output_dir, "");

  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetOutputDir(options, "/tmp/test_dir"));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetOutputDir(options, &output_dir));
  ASSERT_STREQ(output_dir, "/tmp/test_dir");

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  const char* parsed_output_dir;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetOutputDir(parsed, &parsed_output_dir));
  EXPECT_STREQ(parsed_output_dir, "/tmp/test_dir");

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, NullOutputDirClearsValue) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetOutputDir(options, "/tmp/test_dir"));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetOutputDir(options, nullptr));

  const char* output_dir;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetOutputDir(options, &output_dir));
  EXPECT_STREQ(output_dir, "");

  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, DumpOpTimings) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  bool dump_op_timings;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetDumpOpTimings(options, &dump_op_timings));
  ASSERT_FALSE(dump_op_timings);

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetDumpOpTimings(options, true));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetDumpOpTimings(options, &dump_op_timings));
  ASSERT_TRUE(dump_op_timings);

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  bool parsed_dump;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetDumpOpTimings(parsed, &parsed_dump));
  EXPECT_TRUE(parsed_dump);

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, FloatTruncationType) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  LrtGoogleTensorOptionsTruncationType truncation_type;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetFloatTruncationType(options, &truncation_type));
  ASSERT_EQ(truncation_type, kLiteRtGoogleTensorFloatTruncationTypeAuto);

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetFloatTruncationType(
      options, kLiteRtGoogleTensorFloatTruncationTypeBfloat16));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetFloatTruncationType(options, &truncation_type));
  ASSERT_EQ(truncation_type, kLiteRtGoogleTensorFloatTruncationTypeBfloat16);

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  LrtGoogleTensorOptionsTruncationType parsed_trunc;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetFloatTruncationType(parsed, &parsed_trunc));
  EXPECT_EQ(parsed_trunc, kLiteRtGoogleTensorFloatTruncationTypeBfloat16);

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(GoogleTensorOptionsTest, CppApi) {
  auto options = GoogleTensorOptions::Create();
  ASSERT_TRUE(options);

  EXPECT_FALSE(options->GetInt64ToInt32Truncation());
  options->SetInt64ToInt32Truncation(true);
  EXPECT_TRUE(options->GetInt64ToInt32Truncation());

  EXPECT_EQ(options->GetFloatTruncationType(),
            kLiteRtGoogleTensorFloatTruncationTypeAuto);
  options->SetFloatTruncationType(
      kLiteRtGoogleTensorFloatTruncationTypeBfloat16);
  EXPECT_EQ(options->GetFloatTruncationType(),
            kLiteRtGoogleTensorFloatTruncationTypeBfloat16);

  EXPECT_EQ(options->GetOutputDir(), "");
  options->SetOutputDir("/tmp/test_dir");
  EXPECT_EQ(options->GetOutputDir(), "/tmp/test_dir");

  EXPECT_FALSE(options->GetDumpOpTimings());
  options->SetDumpOpTimings(true);
  EXPECT_TRUE(options->GetDumpOpTimings());

  EXPECT_EQ(options->GetOpFiltersProto(), "");
  options->SetOpFiltersProto("test_proto_string");
  EXPECT_EQ(options->GetOpFiltersProto(), "test_proto_string");

  EXPECT_EQ(options->GetExtraOptionsPath(), "");
  options->SetExtraOptionsPath("/tmp/extra_options.bin");
  EXPECT_EQ(options->GetExtraOptionsPath(), "/tmp/extra_options.bin");

  EXPECT_FALSE(options->GetInputCoherency("serving_default", "input_0"));
  options->SetInputCoherency("serving_default", "input_0", true);
  EXPECT_TRUE(options->GetInputCoherency("serving_default", "input_0"));

  EXPECT_FALSE(options->GetOutputCoherency("serving_default", "output_0"));
  options->SetOutputCoherency("serving_default", "output_0", true);
  EXPECT_TRUE(options->GetOutputCoherency("serving_default", "output_0"));
}

TEST(LrtGoogleTensorOptionsTest, OpFiltersProto) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  const char* op_filters_proto;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetOpFiltersProto(options, &op_filters_proto));
  ASSERT_STREQ(op_filters_proto, "");

  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetOpFiltersProto(options, "some_\"proto\"path\\"));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetOpFiltersProto(options, &op_filters_proto));
  ASSERT_STREQ(op_filters_proto, "some_\"proto\"path\\");

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  const char* parsed_op_filters_proto;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetOpFiltersProto(
      parsed, &parsed_op_filters_proto));
  EXPECT_STREQ(parsed_op_filters_proto, "some_\"proto\"path\\");

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, ExtraOptionsPath) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  const char* extra_options_path;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetExtraOptionsPath(options, &extra_options_path));
  ASSERT_STREQ(extra_options_path, "");

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetExtraOptionsPath(
      options, "/tmp/extra_options.bin"));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetExtraOptionsPath(options, &extra_options_path));
  ASSERT_STREQ(extra_options_path, "/tmp/extra_options.bin");

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  const char* parsed_extra_options_path;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetExtraOptionsPath(
      parsed, &parsed_extra_options_path));
  EXPECT_STREQ(parsed_extra_options_path, "/tmp/extra_options.bin");

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, Enable4BitCompilationCAPI) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  // Check default value
  bool enable_4bit = true;  // Initialize to non-default to ensure it's set
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetEnable4BitCompilation(options, &enable_4bit));
  EXPECT_FALSE(enable_4bit);

  // Set to true
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetEnable4BitCompilation(options, true));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetEnable4BitCompilation(options, &enable_4bit));
  EXPECT_TRUE(enable_4bit);

  // Set to false
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsSetEnable4BitCompilation(options, false));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetEnable4BitCompilation(options, &enable_4bit));
  EXPECT_FALSE(enable_4bit);

  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, Enable4BitCompilationCAPINullArgs) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  bool enable_4bit;
  EXPECT_EQ(LrtGoogleTensorOptionsSetEnable4BitCompilation(nullptr, true),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LrtGoogleTensorOptionsGetEnable4BitCompilation(nullptr, &enable_4bit),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGoogleTensorOptionsGetEnable4BitCompilation(options, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, PerformanceMode) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  LiteRtGoogleTensorOptionsPerformanceMode performance_mode;
  EXPECT_EQ(
      LrtGoogleTensorOptionsGetPerformanceMode(options, &performance_mode),
      kLiteRtStatusErrorNotFound);

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetPerformanceMode(
      options, kLiteRtGoogleTensorOptionsPerformanceModeHighPerformance));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetPerformanceMode(options, &performance_mode));
  EXPECT_EQ(performance_mode,
            kLiteRtGoogleTensorOptionsPerformanceModeHighPerformance);

  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, InvalidPerformanceModeFromToml) {
  for (const char* invalid_toml : {
           "performance_mode = -1\n",
           "performance_mode = 6\n",
           "performance_mode = 8\n",
           // (1LL << 32) + 5: must not truncate to kBurst (5).
           "performance_mode = 4294967301\n",
       }) {
    LrtGoogleTensorOptions parsed = nullptr;
    EXPECT_EQ(LrtCreateGoogleTensorOptionsFromToml(invalid_toml, &parsed),
              kLiteRtStatusErrorInvalidArgument)
        << "TOML: " << invalid_toml;
    EXPECT_EQ(parsed, nullptr);
  }

  LrtGoogleTensorOptions parsed = nullptr;
  LITERT_ASSERT_OK(
      LrtCreateGoogleTensorOptionsFromToml("performance_mode = 0\n", &parsed));
  LiteRtGoogleTensorOptionsPerformanceMode mode;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetPerformanceMode(parsed, &mode));
  EXPECT_EQ(mode, kLiteRtGoogleTensorOptionsPerformanceModeExtremePowerSaver);
  LrtDestroyGoogleTensorOptions(parsed);
}

TEST(LrtGoogleTensorOptionsTest, Coherency) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  bool prefer_coherent = true;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInputCoherency(
      options, "serving_default", "input_0", &prefer_coherent));
  EXPECT_FALSE(prefer_coherent);

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetInputCoherency(
      options, "serving_default", "input_0", true));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetInputCoherency(
      options, "serving_default", "input_1", false));
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetOutputCoherency(
      options, "serving_default", "output_0", true));

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInputCoherency(
      options, "serving_default", "input_0", &prefer_coherent));
  EXPECT_TRUE(prefer_coherent);
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInputCoherency(
      options, "serving_default", "input_1", &prefer_coherent));
  EXPECT_FALSE(prefer_coherent);
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetOutputCoherency(
      options, "serving_default", "output_0", &prefer_coherent));
  EXPECT_TRUE(prefer_coherent);

  int num_entries = 0;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetNumInputCoherencyEntries(options, &num_entries));
  EXPECT_EQ(num_entries, 2);

  const char* sig_name = nullptr;
  const char* tensor_name = nullptr;
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInputCoherencyEntry(
      options, 0, &sig_name, &tensor_name, &prefer_coherent));
  EXPECT_STREQ(sig_name, "serving_default");
  EXPECT_STREQ(tensor_name, "input_0");
  EXPECT_TRUE(prefer_coherent);

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetInputCoherency(
      parsed, "serving_default", "input_0", &prefer_coherent));
  EXPECT_TRUE(prefer_coherent);
  LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetOutputCoherency(
      parsed, "serving_default", "output_0", &prefer_coherent));
  EXPECT_TRUE(prefer_coherent);

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

TEST(LrtGoogleTensorOptionsTest, ExtraOptions) {
  LrtGoogleTensorOptions options;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));

  const char* extra_options;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetExtraOptions(options, &extra_options));
  ASSERT_STREQ(extra_options, "");

  LITERT_ASSERT_OK(LrtGoogleTensorOptionsSetExtraOptions(
      options,
      "compiler_options { tpu_compiler_options { "
      "use_native_subbyte_conversion: true } }"));
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetExtraOptions(options, &extra_options));
  ASSERT_STREQ(extra_options,
               "compiler_options { tpu_compiler_options { "
               "use_native_subbyte_conversion: true } }");

  LrtGoogleTensorOptions parsed;
  SerializeAndParse(options, &parsed);
  const char* parsed_extra_options;
  LITERT_ASSERT_OK(
      LrtGoogleTensorOptionsGetExtraOptions(parsed, &parsed_extra_options));
  EXPECT_STREQ(parsed_extra_options,
               "compiler_options { tpu_compiler_options { "
               "use_native_subbyte_conversion: true } }");

  LrtDestroyGoogleTensorOptions(parsed);
  LrtDestroyGoogleTensorOptions(options);
}

// copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
// TEST(LrtGoogleTensorOptionsTest, ExperimentalEnableInputValidator) {
//   LrtGoogleTensorOptions options;
//   LITERT_ASSERT_OK(LrtCreateGoogleTensorOptions(&options));
// 
//   bool experimental_enable_input_validator;
//   LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetExperimentalEnableInputValidator(
//       options, &experimental_enable_input_validator));
//   ASSERT_FALSE(experimental_enable_input_validator);
// 
//   LITERT_ASSERT_OK(
//       LrtGoogleTensorOptionsSetExperimentalEnableInputValidator(options, true));
//   LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetExperimentalEnableInputValidator(
//       options, &experimental_enable_input_validator));
//   ASSERT_TRUE(experimental_enable_input_validator);
// 
//   LrtGoogleTensorOptions parsed;
//   SerializeAndParse(options, &parsed);
//   bool parsed_validator;
//   LITERT_ASSERT_OK(LrtGoogleTensorOptionsGetExperimentalEnableInputValidator(
//       parsed, &parsed_validator));
//   EXPECT_TRUE(parsed_validator);
// 
//   LrtDestroyGoogleTensorOptions(parsed);
//   LrtDestroyGoogleTensorOptions(options);
// }
// #endif  // !BUILD_FOR_3P
// copybara:uncomment_end

}  // namespace
}  // namespace litert::google_tensor
