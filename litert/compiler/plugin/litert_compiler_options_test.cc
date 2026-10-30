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

#include "litert/compiler/plugin/litert_compiler_options.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_compiler_options.h"

namespace litert {
namespace internal {
namespace {

TEST(LiteRtCompilerOptionsTest, ParseLiteRtCompilerOptions) {
  auto toml_string = R"(
    partition_strategy = 1
    dummy_option = true
    max_partitions = 3
    reject_partial_compilation = true
  )";

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(
                toml_string, std::string(toml_string).size(), &options),
            kLiteRtStatusOk);

  EXPECT_EQ(options.partition_strategy,
            kLiteRtCompilerOptionsPartitionStrategyWeaklyConnected);
  EXPECT_TRUE(options.dummy_option);
  EXPECT_EQ(options.max_partitions, 3);
  EXPECT_TRUE(options.reject_partial_compilation);
}

TEST(LiteRtCompilerOptionsTest, ParseAcyclicPartitionStrategy) {
  constexpr absl::string_view kToml = R"(
    partition_strategy = 2
  )";

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(kToml.data(), kToml.size(), &options),
            kLiteRtStatusOk);

  EXPECT_EQ(options.partition_strategy,
            kLiteRtCompilerOptionsPartitionStrategyAcyclic);
}

TEST(LiteRtCompilerOptionsTest, ParseRejectsUnknownPartitionStrategy) {
  for (absl::string_view toml : {
           absl::string_view(R"(partition_strategy = -1)"),
           absl::string_view(R"(partition_strategy = 3)"),
           absl::string_view(R"(partition_strategy = 99)"),
           absl::string_view(R"(partition_strategy = "acyclic")"),
       }) {
    LiteRtCompilerOptionsT options;
    EXPECT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
              kLiteRtStatusErrorInvalidArgument)
        << "toml: " << toml;
  }
}

TEST(LiteRtCompilerOptionsTest, ParseLiteRtCompilerOptionsDefaults) {
  auto toml_string = "";
  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(toml_string, 0, &options),
            kLiteRtStatusOk);
  EXPECT_EQ(options.partition_strategy,
            kLiteRtCompilerOptionsPartitionStrategyDefault);
  EXPECT_FALSE(options.dummy_option);
  EXPECT_EQ(options.max_partitions, 0);
  EXPECT_FALSE(options.reject_partial_compilation);
  EXPECT_EQ(options.split_cache_attention,
            kLiteRtCompilerOptionsSplitCacheAttentionStandard);
  EXPECT_FALSE(options.HasInputShapes());
}

TEST(LiteRtCompilerOptionsTest, ParseRejectsInvalidRejectPartialCompilation) {
  for (absl::string_view toml : {
           absl::string_view(R"(reject_partial_compilation = 1)"),
           absl::string_view(R"(reject_partial_compilation = "yes")"),
       }) {
    LiteRtCompilerOptionsT options;
    EXPECT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
              kLiteRtStatusErrorInvalidArgument)
        << "toml: " << toml;
  }

  constexpr absl::string_view kFalseToml = "reject_partial_compilation = false";
  LiteRtCompilerOptionsT options;
  options.reject_partial_compilation = true;
  ASSERT_EQ(ParseLiteRtCompilerOptions(kFalseToml.data(), kFalseToml.size(),
                                       &options),
            kLiteRtStatusOk);
  EXPECT_FALSE(options.reject_partial_compilation);
}

TEST(LiteRtCompilerOptionsTest, ParseSplitCacheAttention) {
  for (auto mode : {kLiteRtCompilerOptionsSplitCacheAttentionStandard,
                    kLiteRtCompilerOptionsSplitCacheAttentionTransposed,
                    kLiteRtCompilerOptionsSplitCacheAttentionAdaptive}) {
    const std::string toml =
        absl::StrCat("split_cache_attention = ", static_cast<int>(mode));
    LiteRtCompilerOptionsT options;
    ASSERT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
              kLiteRtStatusOk);
    EXPECT_EQ(options.split_cache_attention, mode);
  }
}

TEST(LiteRtCompilerOptionsTest, ParseRejectsUnknownSplitCacheAttention) {
  const std::string toml = "split_cache_attention = 42";
  LiteRtCompilerOptionsT options;
  EXPECT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(LiteRtCompilerOptionsTest, ParseInputShapesFromToml) {
  auto toml_string = R"(
    positional_input_shapes = ["serving_default@1:224:224:3", "@1:10"]
    tensor_input_shapes = ["serving_default@arg0@1:224:224:3"]
    signature_input_shapes = ["serving_default@image@1:224:224:3"]
  )";

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(
                toml_string, std::string(toml_string).size(), &options),
            kLiteRtStatusOk);

  EXPECT_TRUE(options.HasInputShapes());

  ASSERT_EQ(options.positional_input_shapes.size(), 2);
  EXPECT_EQ(options.positional_input_shapes[0].signature_key,
            "serving_default");
  EXPECT_EQ(options.positional_input_shapes[0].dims,
            (std::vector<int32_t>{1, 224, 224, 3}));
  EXPECT_EQ(options.positional_input_shapes[1].signature_key, "");
  EXPECT_EQ(options.positional_input_shapes[1].dims,
            (std::vector<int32_t>{1, 10}));

  ASSERT_EQ(options.tensor_input_shapes.size(), 1);
  EXPECT_EQ(options.tensor_input_shapes[0].signature_key, "serving_default");
  EXPECT_EQ(options.tensor_input_shapes[0].name, "arg0");
  EXPECT_EQ(options.tensor_input_shapes[0].dims,
            (std::vector<int32_t>{1, 224, 224, 3}));

  ASSERT_EQ(options.signature_input_shapes.size(), 1);
  EXPECT_EQ(options.signature_input_shapes[0].signature_key, "serving_default");
  EXPECT_EQ(options.signature_input_shapes[0].name, "image");
  EXPECT_EQ(options.signature_input_shapes[0].dims,
            (std::vector<int32_t>{1, 224, 224, 3}));
}

TEST(LiteRtCompilerOptionsTest, ParseMultiSignatureInputShapes) {
  auto toml_string = R"(
    signature_input_shapes = ["prefill@tokens@1:512", "decode@tokens@1:1"]
  )";

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(
                toml_string, std::string(toml_string).size(), &options),
            kLiteRtStatusOk);

  EXPECT_TRUE(options.HasInputShapes());
  ASSERT_EQ(options.signature_input_shapes.size(), 2);

  EXPECT_EQ(options.signature_input_shapes[0].signature_key, "prefill");
  EXPECT_EQ(options.signature_input_shapes[0].name, "tokens");
  EXPECT_EQ(options.signature_input_shapes[0].dims,
            (std::vector<int32_t>{1, 512}));

  EXPECT_EQ(options.signature_input_shapes[1].signature_key, "decode");
  EXPECT_EQ(options.signature_input_shapes[1].name, "tokens");
  EXPECT_EQ(options.signature_input_shapes[1].dims,
            (std::vector<int32_t>{1, 1}));
}

TEST(LiteRtCompilerOptionsTest, ParseShapeSpecializations) {
  auto toml_string = R"(
    shape_specializations = ["prefill@prefill_128@tokens@1:128", "prefill@prefill_128@func@0/arg0@1:128", "@main_1@step@"]
  )";

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(
                toml_string, std::string(toml_string).size(), &options),
            kLiteRtStatusOk);

  EXPECT_FALSE(options.HasInputShapes());
  EXPECT_TRUE(options.HasShapeSpecializations());
  ASSERT_EQ(options.shape_specializations.size(), 3);

  EXPECT_EQ(options.shape_specializations[0].source_signature_key, "prefill");
  EXPECT_EQ(options.shape_specializations[0].new_signature_key, "prefill_128");
  EXPECT_EQ(options.shape_specializations[0].input_name, "tokens");
  EXPECT_EQ(options.shape_specializations[0].dims,
            (std::vector<int32_t>{1, 128}));

  // '@' inside the input name is preserved.
  EXPECT_EQ(options.shape_specializations[1].input_name, "func@0/arg0");
  EXPECT_EQ(options.shape_specializations[1].dims,
            (std::vector<int32_t>{1, 128}));

  // Default source signature and 0-D scalar.
  EXPECT_EQ(options.shape_specializations[2].source_signature_key, "");
  EXPECT_EQ(options.shape_specializations[2].new_signature_key, "main_1");
  EXPECT_EQ(options.shape_specializations[2].input_name, "step");
  EXPECT_TRUE(options.shape_specializations[2].dims.empty());
}

TEST(LiteRtCompilerOptionsTest, ParseRejectsMalformedShapeSpecializations) {
  for (const char* toml : {
           R"(shape_specializations = [""])",
           R"(shape_specializations = ["prefill@tokens@1:128"])",
           R"(shape_specializations = ["prefill@@tokens@1:128"])",
           R"(shape_specializations = ["prefill@p128@@1:128"])",
           R"(shape_specializations = ["prefill@p128@tokens@1:-1"])",
           R"(shape_specializations = ["prefill@p128@tokens@0:128"])",
           R"(shape_specializations = ["prefill@p128@tokens@1:x"])",
       }) {
    LiteRtCompilerOptionsT options;
    EXPECT_NE(
        ParseLiteRtCompilerOptions(toml, std::string(toml).size(), &options),
        kLiteRtStatusOk)
        << "toml: " << toml;
  }
}

TEST(LiteRtCompilerOptionsTest, ShapeSpecializationRoundTripsThroughCApi) {
  LrtCompilerOptions* c_options = nullptr;
  ASSERT_EQ(LrtCreateCompilerOptions(&c_options), kLiteRtStatusOk);
  const int32_t dims[] = {1, 512};
  ASSERT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                c_options, "prefill", "prefill_512", "tokens", dims, 2),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                c_options, "prefill", "prefill_512", "step", nullptr, 0),
            kLiteRtStatusOk);

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueCompilerOptionsData(c_options, &identifier, &payload,
                                            &payload_deleter),
            kLiteRtStatusOk);
  const std::string toml = static_cast<const char*>(payload);
  payload_deleter(payload);
  LrtDestroyCompilerOptions(c_options);

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
            kLiteRtStatusOk);
  ASSERT_EQ(options.shape_specializations.size(), 2);
  EXPECT_EQ(options.shape_specializations[0].source_signature_key, "prefill");
  EXPECT_EQ(options.shape_specializations[0].new_signature_key, "prefill_512");
  EXPECT_EQ(options.shape_specializations[0].input_name, "tokens");
  EXPECT_EQ(options.shape_specializations[0].dims,
            (std::vector<int32_t>{1, 512}));
  EXPECT_EQ(options.shape_specializations[1].input_name, "step");
  EXPECT_TRUE(options.shape_specializations[1].dims.empty());
}

TEST(LiteRtCompilerOptionsTest, ParseRejectsMalformedInputShapeEntries) {
  for (const char* toml : {
           R"(positional_input_shapes = [""])",
           R"(positional_input_shapes = ["sig@1:x"])",
           R"(tensor_input_shapes = ["sig@@1:2"])",
           R"(tensor_input_shapes = ["1:2"])",
           R"(signature_input_shapes = ["sig@name@1:-2:x"])",
       }) {
    LiteRtCompilerOptionsT options;
    EXPECT_NE(
        ParseLiteRtCompilerOptions(toml, std::string(toml).size(), &options),
        kLiteRtStatusOk)
        << "toml: " << toml;
  }
}

TEST(LiteRtCompilerOptionsTest, RoundTripsRankZeroScalarInputShapes) {
  LrtCompilerOptions* c_options = nullptr;
  ASSERT_EQ(LrtCreateCompilerOptions(&c_options), kLiteRtStatusOk);
  ASSERT_EQ(LrtAddCompilerOptionsPositionalInputShape(c_options, "decode",
                                                      nullptr, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtAddCompilerOptionsTensorInputShape(c_options, "decode", "step",
                                                  nullptr, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtAddCompilerOptionsSignatureInputShape(c_options, "decode",
                                                     "step", nullptr, 0),
            kLiteRtStatusOk);

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueCompilerOptionsData(c_options, &identifier, &payload,
                                            &payload_deleter),
            kLiteRtStatusOk);
  const std::string toml = static_cast<const char*>(payload);
  payload_deleter(payload);
  LrtDestroyCompilerOptions(c_options);

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
            kLiteRtStatusOk);
  ASSERT_EQ(options.positional_input_shapes.size(), 1);
  EXPECT_EQ(options.positional_input_shapes[0].signature_key, "decode");
  EXPECT_TRUE(options.positional_input_shapes[0].dims.empty());
  ASSERT_EQ(options.tensor_input_shapes.size(), 1);
  EXPECT_EQ(options.tensor_input_shapes[0].signature_key, "decode");
  EXPECT_EQ(options.tensor_input_shapes[0].name, "step");
  EXPECT_TRUE(options.tensor_input_shapes[0].dims.empty());
  ASSERT_EQ(options.signature_input_shapes.size(), 1);
  EXPECT_EQ(options.signature_input_shapes[0].signature_key, "decode");
  EXPECT_EQ(options.signature_input_shapes[0].name, "step");
  EXPECT_TRUE(options.signature_input_shapes[0].dims.empty());
}

TEST(LiteRtCompilerOptionsTest, RoundTripsThroughCApi) {
  LrtCompilerOptions* c_options = nullptr;
  ASSERT_EQ(LrtCreateCompilerOptions(&c_options), kLiteRtStatusOk);
  const int32_t dims[] = {1, -1, 768};
  ASSERT_EQ(LrtAddCompilerOptionsSignatureInputShape(c_options, "decode",
                                                     "tokens", dims, 3),
            kLiteRtStatusOk);
  ASSERT_EQ(
      LrtAddCompilerOptionsPositionalInputShape(c_options, nullptr, dims, 3),
      kLiteRtStatusOk);
  ASSERT_EQ(LrtSetCompilerOptionsRejectPartialCompilation(c_options, true),
            kLiteRtStatusOk);

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueCompilerOptionsData(c_options, &identifier, &payload,
                                            &payload_deleter),
            kLiteRtStatusOk);
  const std::string toml = static_cast<const char*>(payload);
  payload_deleter(payload);
  LrtDestroyCompilerOptions(c_options);

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
            kLiteRtStatusOk);
  EXPECT_TRUE(options.reject_partial_compilation);
  ASSERT_EQ(options.positional_input_shapes.size(), 1);
  EXPECT_EQ(options.positional_input_shapes[0].signature_key, "");
  EXPECT_EQ(options.positional_input_shapes[0].dims,
            (std::vector<int32_t>{1, -1, 768}));
  ASSERT_EQ(options.signature_input_shapes.size(), 1);
  EXPECT_EQ(options.signature_input_shapes[0].signature_key, "decode");
  EXPECT_EQ(options.signature_input_shapes[0].name, "tokens");
  EXPECT_EQ(options.signature_input_shapes[0].dims,
            (std::vector<int32_t>{1, -1, 768}));
}

TEST(LiteRtCompilerOptionsTest, PreservesAtSignInTensorName) {
  LrtCompilerOptions* c_options = nullptr;
  ASSERT_EQ(LrtCreateCompilerOptions(&c_options), kLiteRtStatusOk);
  const int32_t dims[] = {1, 16};
  ASSERT_EQ(LrtAddCompilerOptionsTensorInputShape(c_options, "serving_default",
                                                  "func@call/arg0:0", dims, 2),
            kLiteRtStatusOk);
  // Quotes in signature/tensor names are rejected to preserve TOML framing.
  EXPECT_EQ(LrtAddCompilerOptionsTensorInputShape(c_options, "serving_default",
                                                  "bad\"name", dims, 2),
            kLiteRtStatusErrorInvalidArgument);

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueCompilerOptionsData(c_options, &identifier, &payload,
                                            &payload_deleter),
            kLiteRtStatusOk);
  const std::string toml = static_cast<const char*>(payload);
  payload_deleter(payload);
  LrtDestroyCompilerOptions(c_options);

  LiteRtCompilerOptionsT options;
  ASSERT_EQ(ParseLiteRtCompilerOptions(toml.data(), toml.size(), &options),
            kLiteRtStatusOk);
  ASSERT_EQ(options.tensor_input_shapes.size(), 1);
  EXPECT_EQ(options.tensor_input_shapes[0].signature_key, "serving_default");
  EXPECT_EQ(options.tensor_input_shapes[0].name, "func@call/arg0:0");
  EXPECT_EQ(options.tensor_input_shapes[0].dims, (std::vector<int32_t>{1, 16}));
}

// Opaque option identifiers are a wire contract between the client-side API
// and the LiteRT runtime, which can come from different LiteRT versions (e.g.
// LiteRT in Google Play services, or a dynamically loaded libLiteRt.so).
// Renaming one makes the options silently ignored on a version mismatch, so
// this value must never change.
TEST(LiteRtCompilerOptionsTest, IdentifierIsStable) {
  EXPECT_STREQ(LiteRtCompilerOptionsT::Identifier(), "compiler_options_string");
}

}  // namespace
}  // namespace internal
}  // namespace litert
