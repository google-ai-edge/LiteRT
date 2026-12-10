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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEACHER_FORCED_GOLDEN_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEACHER_FORCED_GOLDEN_H_

// Checked-in teacher-forced logit goldens for the text decoders under
// `tensor/models/` (`teacher_forced_golden.proto`, stored as textproto).
//
// "Teacher-forced" means the continuation tokens fed to `Decode()` are a fixed
// list from the golden file rather than the model's own argmax, so a small
// numerical change cannot flip a near-tie token and send later steps down a
// different sequence; the only thing that can differ from the golden is the
// arithmetic.
//
// The shared `TextDecoderRuntimeTest` suite only checks a decoder against
// itself (decode against prefill, chunked against unchunked, ...). A change
// that moves every path by the same amount (a wrong fused op, a weight
// conversion that drops a bit, a quantization rounding change) passes all of
// it. These goldens pin the full logit row of every prefill position and of
// every teacher-forced decode step of a tiny synthetic model, per load-time
// weight quantization mode, so that such a drift fails loudly and has to be
// acknowledged by regenerating the file (see
// `text_decoder_golden_test_suite.h` and `--teacher_forced_golden_output`).

#include <cstddef>
#include <string>
#include <vector>

#include "absl/flags/declare.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/testing/teacher_forced_golden.pb.h"
#include "google/protobuf/repeated_ptr_field.h"  // from @com_google_protobuf

// When non-empty, `TextDecoderGoldenTest` writes the logits it computed to
// this path (one textproto file per test binary) instead of comparing them
// with the checked-in goldens.
ABSL_DECLARE_FLAG(std::string, teacher_forced_golden_output);

namespace litert::tensor::models::common::testing {

using TeacherForcedCase = TeacherForcedGoldens::TeacherForcedCase;
using LogitRow = TeacherForcedGoldens::LogitRow;

// Reads / writes the textproto golden file. The writer prints one logit row
// per line (`logits: [...]`) so regenerated goldens diff row by row. Both
// check `ValidateTeacherForcedGoldens` first.
absl::StatusOr<TeacherForcedGoldens> LoadTeacherForcedGoldens(
    absl::string_view path);
absl::Status WriteTeacherForcedGoldens(absl::string_view path,
                                       const TeacherForcedGoldens& goldens);
// Structural checks on a golden file: positive `vocab_size`, `max_seq_len` in
// [1, 65536], a non-empty prompt that fits `max_seq_len` together with the
// continuation, token IDs within the vocabulary, and finite logit rows of
// exactly `vocab_size` values.
absl::Status ValidateTeacherForcedGoldens(const TeacherForcedGoldens& goldens);

// The case of `weight_quantization` in `goldens`, or `nullptr`.
const TeacherForcedCase* FindCase(const TeacherForcedGoldens& goldens,
                                  absl::string_view weight_quantization);

// Copies logit rows between the proto and plain vectors.
std::vector<std::vector<float>> RowsOf(
    const google::protobuf::RepeatedPtrField<LogitRow>& rows);
void SetRows(absl::Span<const std::vector<float>> rows,
             google::protobuf::RepeatedPtrField<LogitRow>* out);

// Element-wise |actual - expected| <= atol + rtol * |expected|.
struct LogitTolerance {
  float atol = 1e-4f;
  float rtol = 1e-4f;
  // Rows whose golden top-1 minus top-2 logit margin exceeds this also have to
  // agree on the greedy token. Negative: `2 * atol`, where the element-wise
  // check already implies agreement, so the argmax check adds nothing; set it
  // lower than `2 * atol` for fixtures with a wide `atol` (quantized GPU
  // modes) to pin greedy decoding independently of the logit tolerance.
  float argmax_min_margin = -1.0f;
};

// Expects every row of `actual` to be within `tolerance` of the same row of
// `expected` and, where the expected top-1 margin over the top-2 logit exceeds
// `tolerance.argmax_min_margin`, to share its argmax. Reports the worst
// element per failing row. `label` prefixes the failure messages. Fatal on a
// row-count or row-width mismatch: call it under `ASSERT_NO_FATAL_FAILURE`.
void ExpectLogitRowsClose(absl::string_view label,
                          absl::Span<const std::vector<float>> actual,
                          absl::Span<const std::vector<float>> expected,
                          LogitTolerance tolerance);

// Splits a flat `[rows * vocab]` logits vector into rows.
std::vector<std::vector<float>> SplitLogitRows(absl::Span<const float> logits,
                                               size_t vocab);

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEACHER_FORCED_GOLDEN_H_
