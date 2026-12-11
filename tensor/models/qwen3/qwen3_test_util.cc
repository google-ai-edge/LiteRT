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

#include "tensor/models/qwen3/qwen3_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/minijson.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/qwen3/qwen3_runtime.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3::testing {
namespace {

absl::StatusOr<minijson::value> Field(const minijson::object& object,
                                      absl::string_view key) {
  minijson::value value;
  if (!object.at(std::string(key), &value)) {
    return absl::NotFoundError(absl::StrCat("missing golden field ", key));
  }
  return value;
}

template <class T>
absl::StatusOr<std::vector<T>> NumberArray(const minijson::value& value) {
  const minijson::array* array = value.as<minijson::array>();
  if (array == nullptr) return absl::InvalidArgumentError("not an array");
  std::vector<T> out;
  out.reserve(array->size());
  for (const minijson::value& v : *array) {
    const minijson::number* number = v.as<minijson::number>();
    if (number == nullptr) return absl::InvalidArgumentError("not a number");
    out.push_back(static_cast<T>(*number));
  }
  return out;
}

absl::StatusOr<std::vector<std::vector<float>>> NumberMatrix(
    const minijson::value& value) {
  const minijson::array* array = value.as<minijson::array>();
  if (array == nullptr) return absl::InvalidArgumentError("not an array");
  std::vector<std::vector<float>> out;
  out.reserve(array->size());
  for (const minijson::value& row : *array) {
    LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<float> values,
                                NumberArray<float>(row));
    out.push_back(std::move(values));
  }
  return out;
}

}  // namespace

absl::StatusOr<std::vector<HfGoldenCase>> LoadHfGoldens() {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const std::string contents,
      common::testing::ReadFileContents(common::testing::TestSrcPath(
          "qwen3/testdata/qwen3_synthetic_hf_goldens.json")));
  minijson::value root;
  const char* cursor = contents.c_str();
  if (minijson::parse(cursor, root) != minijson::no_error) {
    return absl::InvalidArgumentError("goldens are not valid JSON");
  }
  const minijson::object* object = root.as<minijson::object>();
  if (object == nullptr) {
    return absl::InvalidArgumentError("goldens root is not an object");
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value models,
                              Field(*object, "models"));
  const minijson::array* model_array = models.as<minijson::array>();
  if (model_array == nullptr) {
    return absl::InvalidArgumentError("goldens 'models' is not an array");
  }
  std::vector<HfGoldenCase> cases;
  for (const minijson::value& entry : *model_array) {
    const minijson::object* c = entry.as<minijson::object>();
    if (c == nullptr) return absl::InvalidArgumentError("bad golden case");
    HfGoldenCase golden;
    LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value name, Field(*c, "name"));
    LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value config_json,
                                Field(*c, "config_json"));
    if (name.as<minijson::string>() == nullptr ||
        config_json.as<minijson::string>() == nullptr) {
      return absl::InvalidArgumentError("golden name / config_json");
    }
    golden.name = *name.as<minijson::string>();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        golden.config,
        Qwen3RuntimeTraits::ParseConfig(*config_json.as<minijson::string>()));
    LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value prompt_ids,
                                Field(*c, "prompt_ids"));
    LRT_TENSOR_ASSIGN_OR_RETURN(golden.prompt_ids,
                                NumberArray<int>(prompt_ids));
    LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value prefill_logits,
                                Field(*c, "prefill_logits"));
    LRT_TENSOR_ASSIGN_OR_RETURN(golden.prefill_logits,
                                NumberMatrix(prefill_logits));
    LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value greedy_ids,
                                Field(*c, "greedy_ids"));
    LRT_TENSOR_ASSIGN_OR_RETURN(golden.greedy_ids,
                                NumberArray<int>(greedy_ids));
    LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value decode_logits,
                                Field(*c, "decode_logits"));
    LRT_TENSOR_ASSIGN_OR_RETURN(golden.decode_logits,
                                NumberMatrix(decode_logits));
    LRT_TENSOR_ASSIGN_OR_RETURN(const minijson::value greedy_margins,
                                Field(*c, "greedy_margins"));
    LRT_TENSOR_ASSIGN_OR_RETURN(golden.greedy_margins,
                                NumberArray<float>(greedy_margins));
    cases.push_back(std::move(golden));
  }
  return cases;
}

void ExpectAllClose(absl::Span<const float> actual,
                    absl::Span<const float> expected, float atol, float rtol) {
  ASSERT_EQ(actual.size(), expected.size());
  size_t num_bad = 0;
  size_t worst = 0;
  float worst_excess = -1.0f;
  float max_err = 0.0f;
  for (size_t i = 0; i < actual.size(); ++i) {
    const float tol = atol + rtol * std::abs(expected[i]);
    const float err = std::abs(actual[i] - expected[i]);
    max_err = std::max(max_err, err);
    if (!(err <= tol)) {
      ++num_bad;
      const float excess =
          std::isnan(err) ? std::numeric_limits<float>::infinity() : err - tol;
      if (excess > worst_excess) {
        worst_excess = excess;
        worst = i;
      }
    }
  }
  EXPECT_EQ(num_bad, 0u) << num_bad << " of " << actual.size()
                         << " values differ (atol=" << atol << ", rtol=" << rtol
                         << ", max |err|=" << max_err << "); worst at " << worst
                         << ": " << actual[worst] << " vs " << expected[worst];
}

void ExpectMatchesHfGolden(Qwen3Runtime& runtime, const HfGoldenCase& golden,
                           float atol, float rtol) {
  SCOPED_TRACE(golden.name);
  const int vocab = golden.config.vocab_size;
  absl::StatusOr<std::vector<float>> prefill =
      runtime.Prefill(golden.prompt_ids);
  ASSERT_TRUE(prefill.ok()) << prefill.status();
  ASSERT_EQ(prefill->size(), golden.prompt_ids.size() * vocab);
  for (size_t t = 0; t < golden.prompt_ids.size(); ++t) {
    SCOPED_TRACE(absl::StrCat("prefill position ", t));
    ExpectAllClose(absl::MakeConstSpan(*prefill).subspan(t * vocab, vocab),
                   golden.prefill_logits[t], atol, rtol);
  }
  if (golden.greedy_margins[0] > 4 * atol) {
    EXPECT_EQ(ArgMax(absl::MakeConstSpan(*prefill).last(vocab)),
              golden.greedy_ids[0]);
  }
  for (size_t i = 0; i < golden.decode_logits.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("decode step ", i));
    absl::StatusOr<std::vector<float>> logits =
        runtime.Decode(golden.greedy_ids[i]);
    ASSERT_TRUE(logits.ok()) << logits.status();
    ExpectAllClose(*logits, golden.decode_logits[i], atol, rtol);
    if (golden.greedy_margins[i + 1] > 4 * atol) {
      EXPECT_EQ(ArgMax(*logits), golden.greedy_ids[i + 1]);
    }
  }
}

}  // namespace litert::tensor::models::qwen3::testing
