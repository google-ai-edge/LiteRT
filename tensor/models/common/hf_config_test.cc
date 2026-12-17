/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/hf_config.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

constexpr char kNested[] = R"json({
  "model_type": "qwen3_5",
  "tie_word_embeddings": true,
  "full_attn_idxs": [2, 5],
  "text_config": {
    "model_type": "qwen3_5_text",
    "hidden_size": 1024,
    "rms_norm_eps": 1e-6,
    "attn_output_gate": false,
    "layer_types": ["linear_attention", "full_attention"],
    "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
  }
})json";

constexpr char kFlat[] = R"json({
  "model_type": "gemma3_text",
  "hidden_size": 640,
  "rope_theta": 1000000.0
})json";

TEST(HfConfigReaderTest, ResolvesTextConfigAndTypedReads) {
  ASSERT_OK_AND_ASSIGN(HfConfigReader reader, HfConfigReader::Parse(kNested));
  const HfConfigReader text = reader.text();

  int hidden = 0;
  EXPECT_THAT(text.Read("hidden_size", &hidden), IsOk());
  EXPECT_EQ(hidden, 1024);
  float eps = 0.0f;
  EXPECT_THAT(text.Read("rms_norm_eps", &eps), IsOk());
  EXPECT_FLOAT_EQ(eps, 1e-6f);
  bool gate = true;
  EXPECT_THAT(text.Read("attn_output_gate", &gate), IsOk());
  EXPECT_FALSE(gate);
  std::vector<std::string> layer_types;
  EXPECT_THAT(text.Read("layer_types", &layer_types), IsOk());
  EXPECT_THAT(layer_types, ElementsAre("linear_attention", "full_attention"));
  std::vector<int> idxs;
  EXPECT_THAT(reader.root().Read("full_attn_idxs", &idxs), IsOk());
  EXPECT_THAT(idxs, ElementsAre(2, 5));
  EXPECT_THAT(reader.root().Read("hidden_size", &idxs), IsOk());  // absent
  EXPECT_THAT(text.Read("layer_types", &idxs),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Root-only keys are not visible on the text config, and vice versa.
  bool tie = false;
  EXPECT_THAT(reader.root().Read("tie_word_embeddings", &tie), IsOk());
  EXPECT_TRUE(tie);
  EXPECT_FALSE(text.Has("tie_word_embeddings"));
  EXPECT_FALSE(reader.root().Has("hidden_size"));
}

TEST(HfConfigReaderTest, AbsentKeysLeaveDefaultsAndWrongTypesFail) {
  ASSERT_OK_AND_ASSIGN(
      HfConfigReader reader,
      HfConfigReader::Parse(
          R"json({"hidden_size": 1024, "layer_types": ["a"], "opt": null})json"));
  const HfConfigReader text = reader.text();
  int untouched = 42;
  EXPECT_THAT(text.Read("no_such_key", &untouched), IsOk());
  EXPECT_EQ(untouched, 42);
  EXPECT_THAT(text.Read("opt", &untouched), IsOk());
  EXPECT_EQ(untouched, 42);
  EXPECT_FALSE(text.Has("opt"));
  int wrong = 0;
  EXPECT_THAT(text.Read("layer_types", &wrong),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("'layer_types' is not a number")));
  bool wrong_bool = false;
  EXPECT_THAT(text.Read("hidden_size", &wrong_bool),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(HfConfigReaderTest, RopeParametersNestedOrFlat) {
  ASSERT_OK_AND_ASSIGN(HfConfigReader nested, HfConfigReader::Parse(kNested));
  float theta = 0.0f, factor = 1.0f;
  EXPECT_THAT(nested.text().ReadRopeParameters(&theta, &factor), IsOk());
  EXPECT_FLOAT_EQ(theta, 1e7f);
  EXPECT_FLOAT_EQ(factor, 0.25f);

  ASSERT_OK_AND_ASSIGN(HfConfigReader flat, HfConfigReader::Parse(kFlat));
  theta = 0.0f;
  factor = 1.0f;
  EXPECT_THAT(flat.text().ReadRopeParameters(&theta, &factor), IsOk());
  EXPECT_FLOAT_EQ(theta, 1e6f);
  EXPECT_FLOAT_EQ(factor, 1.0f);  // untouched
}

TEST(HfConfigReaderTest, ModelTypeChecksRootAndTextConfig) {
  ASSERT_OK_AND_ASSIGN(HfConfigReader nested, HfConfigReader::Parse(kNested));
  EXPECT_THAT(nested.ExpectModelType({"qwen3_5", "qwen3_5_text"}), IsOk());
  EXPECT_THAT(nested.ExpectModelType({"qwen3_5"}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported model_type 'qwen3_5_text'")));

  ASSERT_OK_AND_ASSIGN(HfConfigReader flat, HfConfigReader::Parse(kFlat));
  EXPECT_THAT(flat.ExpectModelType({"gemma3_text"}), IsOk());

  ASSERT_OK_AND_ASSIGN(HfConfigReader none,
                       HfConfigReader::Parse(R"({"hidden_size": 8})"));
  EXPECT_THAT(none.ExpectModelType({"x"}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("missing required field 'model_type'")));
  EXPECT_THAT(none.ExpectModelType({"x"}, /*required=*/false), IsOk());
}

TEST(HfConfigReaderTest, RequireKeysAndParseErrors) {
  ASSERT_OK_AND_ASSIGN(HfConfigReader flat, HfConfigReader::Parse(kFlat));
  EXPECT_THAT(flat.text().RequireKeys({"hidden_size", "rope_theta"}), IsOk());
  EXPECT_THAT(
      flat.text().RequireKeys({"hidden_size", "vocab_size"}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("'vocab_size'")));
  EXPECT_THAT(HfConfigReader::Parse("not json"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(HfConfigReader::Parse("[1, 2]"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("root is not an object")));
  EXPECT_THAT(
      flat.Object("hidden_size"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an object")));
}

}  // namespace
}  // namespace litert::tensor::models::common
