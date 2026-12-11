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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_GOLDEN_TEST_SUITE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_GOLDEN_TEST_SUITE_H_

// Model-agnostic regression gate on checked-in teacher-forced logit goldens
// (`teacher_forced_golden.h`): on `Fixture::TinyQuantizableConfig()` with
// synthetic weights, the full logit row of every prompt position and of every
// teacher-forced continuation step must match the golden file per load-time
// weight quantization mode. The sequence is long enough to cross the sliding
// window and ring-buffer wrap of the tiny configurations (24 positions).
//
// It extends the fixture contract of `text_decoder_runtime_test_suite.h` with
// the golden path and optional per-mode tolerances:
//
//   struct Gemma4RuntimeFixture {
//     using Traits = Gemma4RuntimeTraits;
//     static Traits::Config TinyQuantizableConfig();
//     static std::unique_ptr<RuntimeBackend<Traits::Config>> MakeBackend(
//         int num_threads);
//     // Runfiles path of the golden textproto relative to `tensor/models/`.
//     static constexpr absl::string_view kGoldenPath =
//         "gemma4/testdata/gemma4_teacher_forced_goldens.textproto";
//     // Optional: tolerance per mode, or nullopt to skip the mode (default:
//     // `kDefaultGoldenTolerance` for every mode).
//     static std::optional<LogitTolerance> GoldenTolerance(
//         WeightQuantization scheme);
//     // Optional: skip the test (e.g. no GPU) when not OK.
//     static absl::Status CheckAvailable();
//   };
//   namespace litert::tensor::models::common::testing {
//   INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderGoldenTest,
//                                  gemma4::Gemma4RuntimeFixture);
//   }
//
// Regenerating goldens (after an intentional numerical change, from the
// XNNPACK instantiation; say so in the CL description):
//
//   bazel run \
//     //third_party/odml/litert/tensor/models/gemma4:gemma4_runtime_test -- \
//     --gunit_filter='*TextDecoderGoldenTest*' \
//     --teacher_forced_golden_output=/tmp/gemma4_goldens.textproto
//
// then copy the file over `testdata/` and re-run the other instantiations
// (e.g. the ML Drift GPU one) against it.

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/testing/teacher_forced_golden.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common::testing {

inline constexpr LogitTolerance kDefaultGoldenTolerance = {.atol = 1e-4f,
                                                           .rtol = 1e-4f};

// Default prompt / continuation of regenerated goldens: 14 prompt tokens and
// 10 continuation tokens over a 24-slot cache, so the tiny configurations with
// `sliding_window = 16` cross their window and ring-buffer wrap during
// decode.
inline constexpr int kGoldenMaxSeqLen = 24;
inline std::vector<int> DefaultGoldenPromptIds(int vocab_size) {
  std::vector<int> ids(14);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = (7 * i + 3) % vocab_size;
  return ids;
}
inline std::vector<int> DefaultGoldenContinuationIds(int vocab_size) {
  std::vector<int> ids(10);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = (11 * i + 5) % vocab_size;
  return ids;
}

template <class Fixture>
class TextDecoderGoldenTest : public ::testing::Test {
 protected:
  using Traits = typename Fixture::Traits;
  using Config = typename Traits::Config;
  using Runtime = TextDecoderRuntime<Traits>;

  static std::optional<LogitTolerance> Tolerance(WeightQuantization scheme) {
    if constexpr (requires { Fixture::GoldenTolerance(scheme); }) {
      return Fixture::GoldenTolerance(scheme);
    } else {
      return kDefaultGoldenTolerance;
    }
  }

  static std::string GoldenPath() { return TestSrcPath(Fixture::kGoldenPath); }

  // The logit rows of a teacher-forced run.
  struct Rows {
    std::vector<std::vector<float>> prefill_logits;
    std::vector<std::vector<float>> decode_logits;
  };

  // Prefills `prompt_ids` and steps through `continuation_ids`, returning the
  // logit rows of both phases.
  static absl::StatusOr<Rows> RunTeacherForced(
      Runtime& runtime, absl::Span<const int> prompt_ids,
      absl::Span<const int> continuation_ids, int vocab_size) {
    Rows out;
    LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> prefill,
                                runtime.Prefill(prompt_ids));
    out.prefill_logits = SplitLogitRows(prefill, vocab_size);
    for (const int token : continuation_ids) {
      LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<float> logits,
                                  runtime.Decode(token));
      out.decode_logits.push_back(std::move(logits));
    }
    return out;
  }
};

TYPED_TEST_SUITE_P(TextDecoderGoldenTest);

TYPED_TEST_P(TextDecoderGoldenTest, MatchesTeacherForcedGoldens) {
  using Traits = typename TypeParam::Traits;
  using Config = typename Traits::Config;
  using Runtime = typename TestFixture::Runtime;
  using Rows = typename TestFixture::Rows;
  if constexpr (requires { TypeParam::CheckAvailable(); }) {
    if (absl::Status s = TypeParam::CheckAvailable(); !s.ok()) {
      GTEST_SKIP() << s.message();
    }
  }
  const Config config = TypeParam::TinyQuantizableConfig();
  const int vocab = Traits::Layout(config).vocab_size;
  const int num_weight_tensors =
      static_cast<int>(Traits::DeclareWeights(config).size());
  const std::string output = absl::GetFlag(FLAGS_teacher_forced_golden_output);

  TeacherForcedGoldens goldens;
  if (output.empty()) {
    ASSERT_OK_AND_ASSIGN(goldens, LoadTeacherForcedGoldens(this->GoldenPath()));
    ASSERT_EQ(goldens.vocab_size(), vocab)
        << "golden file was generated for another configuration";
    ASSERT_EQ(goldens.num_weight_tensors(), num_weight_tensors)
        << "golden file was generated for another configuration";
  } else {
    goldens.set_generator(absl::StrCat("TextDecoderGoldenTest (",
                                       ::testing::UnitTest::GetInstance()
                                           ->current_test_info()
                                           ->test_suite_name(),
                                       ") --teacher_forced_golden_output"));
    goldens.set_vocab_size(vocab);
    goldens.set_num_weight_tensors(num_weight_tensors);
    goldens.set_max_seq_len(kGoldenMaxSeqLen);
    for (const int id : DefaultGoldenPromptIds(vocab)) {
      goldens.add_prompt_ids(id);
    }
    for (const int id : DefaultGoldenContinuationIds(vocab)) {
      goldens.add_continuation_ids(id);
    }
  }
  const std::vector<int> prompt_ids(goldens.prompt_ids().begin(),
                                    goldens.prompt_ids().end());
  const std::vector<int> continuation_ids(goldens.continuation_ids().begin(),
                                          goldens.continuation_ids().end());
  ASSERT_LE(prompt_ids.size() + continuation_ids.size(),
            static_cast<size_t>(goldens.max_seq_len()));

  TeacherForcedGoldens computed = goldens;
  computed.clear_cases();
  for (const WeightQuantization scheme :
       {WeightQuantization::kNone, WeightQuantization::kInt8Channel,
        WeightQuantization::kQ4_0}) {
    const absl::string_view mode = WeightQuantizationName(scheme);
    SCOPED_TRACE(mode);
    const std::optional<LogitTolerance> tolerance = this->Tolerance(scheme);
    if (!tolerance.has_value()) continue;

    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Runtime> runtime,
        TextDecoderRuntime<Traits>::CreateSynthetic(
            config,
            {.max_seq_len = goldens.max_seq_len(),
             .weight_quantization = scheme,
             .quantize_tied_head = scheme != WeightQuantization::kNone},
            TypeParam::MakeBackend(/*num_threads=*/1)));
    ASSERT_OK_AND_ASSIGN(
        const Rows actual,
        this->RunTeacherForced(*runtime, prompt_ids, continuation_ids, vocab));
    ASSERT_EQ(actual.prefill_logits.size(), prompt_ids.size());
    ASSERT_EQ(actual.decode_logits.size(), continuation_ids.size());

    if (!output.empty()) {
      TeacherForcedCase* c = computed.add_cases();
      c->set_weight_quantization(mode);
      SetRows(actual.prefill_logits, c->mutable_prefill_logits());
      SetRows(actual.decode_logits, c->mutable_decode_logits());
      continue;
    }
    const TeacherForcedCase* expected = FindCase(goldens, mode);
    ASSERT_NE(expected, nullptr) << "no golden case for " << mode;
    ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose(
        absl::StrCat(mode, " prefill"), actual.prefill_logits,
        RowsOf(expected->prefill_logits()), *tolerance));
    ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose(
        absl::StrCat(mode, " decode"), actual.decode_logits,
        RowsOf(expected->decode_logits()), *tolerance));
  }

  if (!output.empty()) {
    ASSERT_OK(WriteTeacherForcedGoldens(output, computed));
    GTEST_SKIP() << "wrote " << computed.cases_size() << " golden cases to "
                 << output;
  }
}

REGISTER_TYPED_TEST_SUITE_P(TextDecoderGoldenTest, MatchesTeacherForcedGoldens);

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_GOLDEN_TEST_SUITE_H_
