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

#include "tensor/models/gemma4/mobile_quality.h"

#include <sstream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/gemma4/gemma4_runtime.h"

namespace litert::tensor::models::gemma4 {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

TEST(MobileQualityTest, TeacherForcesOnlyPromptTokensIncludingFinalToken) {
  for (int length : {2, 32, 33, 40}) {
    SCOPED_TRACE(length);
    std::vector<int> tokens = {kBosToken};
    for (int i = 1; i < length; ++i) tokens.push_back(i + 10);
    std::vector<int> observed;
    int prefix_length = 0;
    const auto prefill =
        [&](absl::Span<const int> prefix) -> absl::StatusOr<int> {
      prefix_length = static_cast<int>(prefix.size());
      observed.assign(prefix.begin(), prefix.end());
      return 99;
    };
    const auto decode = [&](int token) -> absl::StatusOr<int> {
      observed.push_back(token);
      return token + 100;
    };
    EXPECT_THAT(PredictMobileToken(tokens, length, prefill, decode),
                IsOkAndHolds(tokens.back() + 100));
    EXPECT_EQ(prefix_length, length > 32 ? 32 : length - 1);
    EXPECT_EQ(observed, tokens);
  }
}

TEST(MobileQualityTest, RejectsInvalidTokensBeforePrefill) {
  const auto prefill = [](absl::Span<const int>) -> absl::StatusOr<int> {
    ADD_FAILURE() << "Unexpected prefill";
    return 0;
  };
  const auto decode = [](int) -> absl::StatusOr<int> {
    ADD_FAILURE() << "Unexpected decode";
    return 0;
  };
  const int valid[] = {kBosToken, 5};
  EXPECT_THAT(PredictMobileToken(valid, 1, prefill, decode),
              StatusIs(absl::StatusCode::kInvalidArgument));
  for (const std::vector<int>& tokens : std::vector<std::vector<int>>{
           {}, {kBosToken}, {1, 5}, {kBosToken, 4, 5}}) {
    SCOPED_TRACE(tokens.size());
    EXPECT_THAT(PredictMobileToken(tokens, 2, prefill, decode),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(MobileQualityTest, PropagatesPrefillAndDecodeErrors) {
  const int tokens[] = {kBosToken, 5};
  const auto fail_prefill = [](absl::Span<const int>) -> absl::StatusOr<int> {
    return absl::InternalError("prefill");
  };
  const auto fail_decode = [](int) -> absl::StatusOr<int> {
    return absl::InternalError("decode");
  };
  EXPECT_THAT(PredictMobileToken(tokens, 2, fail_prefill, fail_decode),
              StatusIs(absl::StatusCode::kInternal, "prefill"));
  const auto prefill = [](absl::Span<const int>) -> absl::StatusOr<int> {
    return 42;
  };
  EXPECT_THAT(PredictMobileToken(tokens, 2, prefill, fail_decode),
              StatusIs(absl::StatusCode::kInternal, "decode"));
}

std::string Tasks() {
  std::string rows;
  for (int i = 0; i < 24; ++i) {
    rows.push_back("ABCD"[i % 4]);
    absl::StrAppend(&rows, "\tQuestion ", i, "\n");
  }
  return rows;
}

TEST(MobileQualityTest, ReturnsCorrectnessOnlyInInputOrder) {
  std::istringstream input(Tasks());
  const absl::StatusOr<std::string> result = ScoreMobileTasks(
      input, [](absl::string_view prompt) -> absl::StatusOr<std::string> {
        if (prompt == "Question 1") return "B and C";
        return " B";
      });
  EXPECT_THAT(result, IsOkAndHolds("000001000100010001000100"));
}

TEST(MobileQualityTest, RejectsBadRowsBeforePrediction) {
  const auto predict = [](absl::string_view) -> absl::StatusOr<std::string> {
    ADD_FAILURE() << "Malformed suite reached the model";
    return "A";
  };
  const std::string tasks = Tasks();
  const std::string rest = tasks.substr(tasks.find('\n') + 1);
  std::istringstream missing(rest);
  EXPECT_THAT(ScoreMobileTasks(missing, predict),
              StatusIs(absl::StatusCode::kInvalidArgument));
  std::istringstream unterminated(tasks.substr(0, tasks.size() - 1));
  EXPECT_THAT(ScoreMobileTasks(unterminated, predict),
              StatusIs(absl::StatusCode::kInvalidArgument));
  for (const std::string& bad :
       {std::string("A\tQuestion 1\n"), std::string("B\tUnbalanced\n"),
        std::string("A\t<bos>\n"), std::string("X\tBad label\n"),
        std::string("A\tOne\vTwo\n"), std::string("A\t leading\n"),
        std::string("A\ttrailing \n"), std::string("A\t\xFF\n"),
        std::string("A\t\x80\n"), std::string("A\t\xC3\n"),
        std::string("A\t\xC0\xAF\n"), std::string("A\t\xE0\x80\xAF\n"),
        std::string("A\t\xED\xA0\x80\n"), std::string("A\t\xF4\x90\x80\x80\n"),
        std::string("A\t\xF0\x9F\x98\n"),
        absl::StrCat("A\t", std::string(461, 'a'), "\n")}) {
    SCOPED_TRACE(bad);
    std::istringstream input(absl::StrCat(bad, rest));
    EXPECT_THAT(ScoreMobileTasks(input, predict),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  std::istringstream extra(absl::StrCat(Tasks(), "A\tExtra\n"));
  EXPECT_THAT(ScoreMobileTasks(extra, predict),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MobileQualityTest, AcceptsValidMultibyteUtf8Prompts) {
  const std::string tasks = Tasks();
  const std::string rest = tasks.substr(tasks.find('\n') + 1);
  // 2-byte (U+00E9), 3-byte (U+4E2D), and 4-byte (U+1F680) UTF-8 sequences.
  const std::string utf8_row = "A\tcaf\xC3\xA9 \xE4\xB8\xAD \xF0\x9F\x9A\x80\n";
  std::istringstream input(absl::StrCat(utf8_row, rest));
  const absl::StatusOr<std::string> result = ScoreMobileTasks(
      input, [](absl::string_view) -> absl::StatusOr<std::string> {
        return "A";
      });
  EXPECT_THAT(result, IsOkAndHolds("100010001000100010001000"));
}

TEST(MobileQualityTest, PredictionErrorDoesNotExposeContentOrPartialScores) {
  for (const absl::Status& err :
       {absl::InternalError("private"),
        absl::InvalidArgumentError("prompt overflow"),
        absl::ResourceExhaustedError("oom")}) {
    SCOPED_TRACE(err.code());
    std::istringstream input(Tasks());
    const absl::StatusOr<std::string> result = ScoreMobileTasks(
        input, [&](absl::string_view prompt) -> absl::StatusOr<std::string> {
          if (prompt == "Question 3") return err;
          return "A";
        });
    EXPECT_THAT(result, StatusIs(err.code(), "Task prediction failed"));
  }
}

}  // namespace
}  // namespace litert::tensor::models::gemma4
