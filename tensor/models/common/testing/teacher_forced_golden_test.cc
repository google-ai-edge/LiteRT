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

#include "tensor/models/common/testing/teacher_forced_golden.h"

#include <limits>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "tensor/models/common/testing/teacher_forced_golden.pb.h"
#include "tensor/models/common/testing/test_file_util.h"

namespace litert::tensor::models::common::testing {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// A minimal valid file: vocab 4, a 2-token prompt, a 1-token continuation, and
// one case with full logit rows.
TeacherForcedGoldens ValidGoldens() {
  TeacherForcedGoldens goldens;
  goldens.set_generator("unit test");
  goldens.set_vocab_size(4);
  goldens.set_num_weight_tensors(3);
  goldens.set_max_seq_len(8);
  goldens.add_prompt_ids(1);
  goldens.add_prompt_ids(2);
  goldens.add_continuation_ids(3);
  TeacherForcedCase* c = goldens.add_cases();
  c->set_weight_quantization("none");
  for (int row = 0; row < 2; ++row) {
    LogitRow* r = c->add_prefill_logits();
    for (int i = 0; i < 4; ++i) r->add_logits(0.25f * i);
  }
  LogitRow* r = c->add_decode_logits();
  for (int i = 0; i < 4; ++i) r->add_logits(-0.5f * i);
  return goldens;
}

TEST(ValidateTeacherForcedGoldensTest, AcceptsAValidFile) {
  EXPECT_THAT(ValidateTeacherForcedGoldens(ValidGoldens()), IsOk());
}

TEST(ValidateTeacherForcedGoldensTest, RejectsANonPositiveVocab) {
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.set_vocab_size(0);
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("vocab_size")));
}

TEST(ValidateTeacherForcedGoldensTest, RejectsAnOutOfRangeMaxSeqLen) {
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.set_max_seq_len(0);
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("max_seq_len")));
  goldens.set_max_seq_len(1 << 20);
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("max_seq_len")));
}

TEST(ValidateTeacherForcedGoldensTest, RejectsAnEmptyPrompt) {
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.clear_prompt_ids();
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("prompt_ids")));
}

TEST(ValidateTeacherForcedGoldensTest, RejectsASequenceLongerThanMaxSeqLen) {
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.set_max_seq_len(2);  // prompt (2) + continuation (1) = 3
  EXPECT_THAT(ValidateTeacherForcedGoldens(goldens),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceed max_seq_len")));
}

TEST(ValidateTeacherForcedGoldensTest, RejectsTokenIdsOutsideTheVocabulary) {
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.set_prompt_ids(0, 4);
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("token ID 4")));
  goldens = ValidGoldens();
  goldens.set_continuation_ids(0, -1);
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("token ID -1")));
}

TEST(ValidateTeacherForcedGoldensTest, RejectsARowOfTheWrongWidth) {
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.mutable_cases(0)->mutable_decode_logits(0)->add_logits(1.0f);
  EXPECT_THAT(ValidateTeacherForcedGoldens(goldens),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected vocab_size 4")));
}

TEST(ValidateTeacherForcedGoldensTest, RejectsNonFiniteLogits) {
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.mutable_cases(0)->mutable_prefill_logits(1)->set_logits(
      2, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-finite")));
  goldens.mutable_cases(0)->mutable_prefill_logits(1)->set_logits(
      2, std::numeric_limits<float>::infinity());
  EXPECT_THAT(
      ValidateTeacherForcedGoldens(goldens),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-finite")));
}

TEST(TeacherForcedGoldenIoTest, WriteThenLoadRoundTrips) {
  const std::string path = JoinPath(::testing::TempDir(), "goldens.textproto");
  const TeacherForcedGoldens goldens = ValidGoldens();
  ASSERT_THAT(WriteTeacherForcedGoldens(path, goldens), IsOk());
  const absl::StatusOr<TeacherForcedGoldens> loaded =
      LoadTeacherForcedGoldens(path);
  ASSERT_THAT(loaded, IsOk());
  EXPECT_EQ(loaded->DebugString(), goldens.DebugString());
}

TEST(TeacherForcedGoldenIoTest, WriteRefusesAnInvalidFile) {
  const std::string path =
      JoinPath(::testing::TempDir(), "bad_goldens.textproto");
  TeacherForcedGoldens goldens = ValidGoldens();
  goldens.mutable_cases(0)->mutable_decode_logits(0)->set_logits(
      0, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THAT(WriteTeacherForcedGoldens(path, goldens),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TeacherForcedGoldenIoTest, LoadRejectsAMissingOrMalformedFile) {
  EXPECT_THAT(LoadTeacherForcedGoldens(
                  JoinPath(::testing::TempDir(), "missing.textproto")),
              StatusIs(absl::StatusCode::kNotFound));
}

}  // namespace
}  // namespace litert::tensor::models::common::testing
