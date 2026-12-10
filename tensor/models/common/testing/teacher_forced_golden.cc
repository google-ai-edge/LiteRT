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

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/testing/teacher_forced_golden.pb.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/utils/macros.h"
#include "google/protobuf/repeated_ptr_field.h"  // from @com_google_protobuf
#include "google/protobuf/text_format.h"  // from @com_google_protobuf

ABSL_FLAG(std::string, teacher_forced_golden_output, "",
          "When set, TextDecoderGoldenTest writes the teacher-forced logits "
          "it computed to this textproto path instead of comparing them with "
          "the checked-in goldens.");

namespace litert::tensor::models::common::testing {
namespace {

constexpr absl::string_view kTextprotoHeader =
    "# proto-file: third_party/odml/litert/tensor/models/common/testing/"
    "teacher_forced_golden.proto\n"
    "# proto-message: litert.tensor.models.common.testing."
    "TeacherForcedGoldens\n";

// Top-1 minus top-2 value of `values` (0 when fewer than two).
float TopMargin(absl::Span<const float> values) {
  if (values.size() < 2) return 0.0f;
  float best = values[0];
  float second = -INFINITY;
  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] > best) {
      second = best;
      best = values[i];
    } else if (values[i] > second) {
      second = values[i];
    }
  }
  return best - second;
}

}  // namespace

absl::Status ValidateTeacherForcedGoldens(const TeacherForcedGoldens& goldens) {
  // The goldens drive synthetic tiny models: cap `max_seq_len` so a corrupt
  // file cannot request a multi-GB KV cache, and keep every ID in range.
  constexpr int kMaxGoldenSeqLen = 1 << 16;
  if (goldens.vocab_size() <= 0) {
    return absl::InvalidArgumentError("goldens: vocab_size must be positive");
  }
  if (goldens.max_seq_len() <= 0 || goldens.max_seq_len() > kMaxGoldenSeqLen) {
    return absl::InvalidArgumentError(
        absl::StrCat("goldens: max_seq_len must be in [1, ", kMaxGoldenSeqLen,
                     "], got ", goldens.max_seq_len()));
  }
  if (goldens.prompt_ids().empty()) {
    return absl::InvalidArgumentError("goldens: prompt_ids must not be empty");
  }
  if (goldens.prompt_ids_size() + goldens.continuation_ids_size() >
      goldens.max_seq_len()) {
    return absl::InvalidArgumentError(
        "goldens: prompt + continuation exceed max_seq_len");
  }
  for (const auto* ids : {&goldens.prompt_ids(), &goldens.continuation_ids()}) {
    for (const int id : *ids) {
      if (id < 0 || id >= goldens.vocab_size()) {
        return absl::InvalidArgumentError(
            absl::StrCat("goldens: token ID ", id, " outside [0, ",
                         goldens.vocab_size(), ")"));
      }
    }
  }
  const size_t vocab = static_cast<size_t>(goldens.vocab_size());
  for (const TeacherForcedCase& c : goldens.cases()) {
    for (const auto* rows : {&c.prefill_logits(), &c.decode_logits()}) {
      for (const LogitRow& row : *rows) {
        if (static_cast<size_t>(row.logits_size()) != vocab) {
          return absl::InvalidArgumentError(absl::StrCat(
              "goldens (", c.weight_quantization(), "): a logit row has ",
              row.logits_size(), " values, expected vocab_size ", vocab));
        }
        for (const float v : row.logits()) {
          if (!std::isfinite(v)) {
            return absl::InvalidArgumentError(absl::StrCat(
                "goldens (", c.weight_quantization(), "): non-finite logit"));
          }
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<TeacherForcedGoldens> LoadTeacherForcedGoldens(
    absl::string_view path) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::string contents,
                              ReadFileContents(path));
  TeacherForcedGoldens goldens;
  if (!google::protobuf::TextFormat::ParseFromString(contents, &goldens)) {
    return absl::InvalidArgumentError(
        absl::StrCat("goldens at ", path, " are not a valid textproto"));
  }
  LRT_TENSOR_RETURN_IF_ERROR(ValidateTeacherForcedGoldens(goldens));
  return goldens;
}

absl::Status WriteTeacherForcedGoldens(absl::string_view path,
                                       const TeacherForcedGoldens& goldens) {
  // Never check in a file the loader would reject (e.g. a NaN logit from a
  // broken kernel).
  LRT_TENSOR_RETURN_IF_ERROR(ValidateTeacherForcedGoldens(goldens));
  google::protobuf::TextFormat::Printer printer;
  // `logits: [a, b, ...]` on one line per row instead of one line per value.
  printer.SetUseShortRepeatedPrimitives(true);
  std::string text;
  if (!printer.PrintToString(goldens, &text)) {
    return absl::InternalError("could not print goldens");
  }
  return WriteFileContents(path, absl::StrCat(kTextprotoHeader, text));
}

const TeacherForcedCase* FindCase(const TeacherForcedGoldens& goldens,
                                  absl::string_view weight_quantization) {
  for (const TeacherForcedCase& c : goldens.cases()) {
    if (c.weight_quantization() == weight_quantization) return &c;
  }
  return nullptr;
}

std::vector<std::vector<float>> RowsOf(
    const google::protobuf::RepeatedPtrField<LogitRow>& rows) {
  std::vector<std::vector<float>> out;
  out.reserve(rows.size());
  for (const LogitRow& row : rows) {
    out.emplace_back(row.logits().begin(), row.logits().end());
  }
  return out;
}

void SetRows(absl::Span<const std::vector<float>> rows,
             google::protobuf::RepeatedPtrField<LogitRow>* out) {
  out->Clear();
  out->Reserve(rows.size());
  for (const std::vector<float>& row : rows) {
    LogitRow* logit_row = out->Add();
    logit_row->mutable_logits()->Assign(row.begin(), row.end());
  }
}

std::vector<std::vector<float>> SplitLogitRows(absl::Span<const float> logits,
                                               size_t vocab) {
  std::vector<std::vector<float>> rows;
  if (vocab == 0) return rows;
  rows.reserve(logits.size() / vocab);
  for (size_t offset = 0; offset + vocab <= logits.size(); offset += vocab) {
    const absl::Span<const float> row = logits.subspan(offset, vocab);
    rows.emplace_back(row.begin(), row.end());
  }
  return rows;
}

void ExpectLogitRowsClose(absl::string_view label,
                          absl::Span<const std::vector<float>> actual,
                          absl::Span<const std::vector<float>> expected,
                          LogitTolerance tolerance) {
  ASSERT_EQ(actual.size(), expected.size())
      << label << ": expected " << expected.size() << " rows";
  for (size_t row = 0; row < expected.size(); ++row) {
    const absl::Span<const float> got = actual[row];
    const absl::Span<const float> want = expected[row];
    ASSERT_EQ(got.size(), want.size()) << label << " row " << row;
    size_t worst = 0;
    float worst_excess = -INFINITY;
    for (size_t i = 0; i < want.size(); ++i) {
      const float tol = tolerance.atol + tolerance.rtol * std::fabs(want[i]);
      const float excess = std::fabs(got[i] - want[i]) - tol;
      if (std::isnan(got[i]) || excess > worst_excess) {
        worst = i;
        worst_excess = std::isnan(got[i]) ? INFINITY : excess;
      }
    }
    EXPECT_LE(worst_excess, 0.0f)
        << label << " row " << row << ": logit[" << worst
        << "] = " << got[worst] << ", golden " << want[worst]
        << " (|diff| = " << std::fabs(got[worst] - want[worst]) << " > atol "
        << tolerance.atol << " + rtol " << tolerance.rtol
        << " * |golden|). If this change "
        << "intentionally alters numerics, regenerate the goldens with "
        << "--teacher_forced_golden_output and explain it in the CL.";
    const float argmax_min_margin = tolerance.argmax_min_margin < 0.0f
                                        ? 2 * tolerance.atol
                                        : tolerance.argmax_min_margin;
    if (TopMargin(want) > argmax_min_margin) {
      EXPECT_EQ(ArgMax(got), ArgMax(want))
          << label << " row " << row << ": greedy token differs";
    }
  }
}

}  // namespace litert::tensor::models::common::testing
