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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/testing/logit_matchers.h"
#include "tensor/models/common/testing/teacher_forced_golden.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/traits_based_decoder.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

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

namespace golden_internal {

template <class T, class = void>
struct HasGoldenTolerance : std::false_type {};
template <class T>
struct HasGoldenTolerance<
    T, std::void_t<decltype(T::GoldenTolerance(
           std::declval<WeightQuantization>()))>> : std::true_type {};

template <class T, class = void>
struct HasCheckAvailable : std::false_type {};
template <class T>
struct HasCheckAvailable<T, std::void_t<decltype(T::CheckAvailable())>>
    : std::true_type {};

}  // namespace golden_internal

template <class Fixture>
class TextDecoderGoldenTest : public ::testing::Test {
 protected:
  using Traits = typename Fixture::Traits;
  using Config = typename Traits::Config;
  using Runtime = TextDecoderRuntime<Traits>;

  static std::optional<LogitTolerance> Tolerance(WeightQuantization scheme) {
    if constexpr (golden_internal::HasGoldenTolerance<Fixture>::value) {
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
  if constexpr (golden_internal::HasCheckAvailable<TypeParam>::value) {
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

// The prefill scheduling paths reproduce the same FP32 goldens as the single
// exact-length prefill pass: fixed-size chunked prefill (whose tail tokens step
// through the decode pass) and bucketed `Append` (which runs the largest
// fitting bucket passes and then decode steps), followed by the teacher-forced
// continuation.
TYPED_TEST_P(TextDecoderGoldenTest, SchedulingPathsMatchTeacherForcedGoldens) {
  using Traits = typename TypeParam::Traits;
  using Config = typename Traits::Config;
  using Runtime = typename TestFixture::Runtime;
  using Rows = typename TestFixture::Rows;
  if constexpr (golden_internal::HasCheckAvailable<TypeParam>::value) {
    if (absl::Status s = TypeParam::CheckAvailable(); !s.ok()) {
      GTEST_SKIP() << s.message();
    }
  }
  if (!absl::GetFlag(FLAGS_teacher_forced_golden_output).empty()) {
    GTEST_SKIP() << "goldens are generated by MatchesTeacherForcedGoldens";
  }
  const std::optional<LogitTolerance> tolerance =
      this->Tolerance(WeightQuantization::kNone);
  if (!tolerance.has_value()) GTEST_SKIP() << "fp32 mode disabled";
  const Config config = TypeParam::TinyQuantizableConfig();
  const int vocab = Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(const TeacherForcedGoldens goldens,
                       LoadTeacherForcedGoldens(this->GoldenPath()));
  ASSERT_EQ(goldens.vocab_size(), vocab);
  const TeacherForcedCase* expected =
      FindCase(goldens, WeightQuantizationName(WeightQuantization::kNone));
  ASSERT_NE(expected, nullptr);
  const std::vector<std::vector<float>> expected_prefill =
      RowsOf(expected->prefill_logits());
  const std::vector<std::vector<float>> expected_decode =
      RowsOf(expected->decode_logits());
  const std::vector<int> prompt(goldens.prompt_ids().begin(),
                                goldens.prompt_ids().end());
  const std::vector<int> continuation(goldens.continuation_ids().begin(),
                                      goldens.continuation_ids().end());
  // `> 6`: the second `Append` piece below (`prompt.size() - 6`) must not be
  // empty.
  ASSERT_GT(prompt.size(), 6u);
  ASSERT_GE(continuation.size(), 4u);

  {
    SCOPED_TRACE("prefill_chunk_size = 4");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Runtime> runtime,
        TextDecoderRuntime<Traits>::CreateSynthetic(
            config,
            {.max_seq_len = goldens.max_seq_len(), .prefill_chunk_size = 4},
            TypeParam::MakeBackend(/*num_threads=*/1)));
    ASSERT_OK_AND_ASSIGN(
        const Rows actual,
        this->RunTeacherForced(*runtime, prompt, continuation, vocab));
    ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose("chunked prefill",
                                                 actual.prefill_logits,
                                                 expected_prefill, *tolerance));
    ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose("decode after chunked prefill",
                                                 actual.decode_logits,
                                                 expected_decode, *tolerance));
  }

  {
    SCOPED_TRACE("Append with prefill_buckets = {8, 2}");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Runtime> runtime,
        TextDecoderRuntime<Traits>::CreateSynthetic(
            config,
            {.max_seq_len = goldens.max_seq_len(), .prefill_buckets = {8, 2}},
            TypeParam::MakeBackend(/*num_threads=*/1)));
    // The prompt in two pieces (bucket passes plus decode steps for the
    // remainder), then the continuation one token at a time (decode pass) and
    // finally in one piece (bucket passes), checking the last-position logits
    // of every call against the golden row at that position.
    size_t end = 0;
    for (const size_t piece : {size_t{6}, prompt.size() - 6}) {
      ASSERT_OK_AND_ASSIGN(
          const std::vector<float> logits,
          runtime->Append(absl::MakeConstSpan(prompt).subspan(end, piece)));
      end += piece;
      ASSERT_EQ(logits.size(), static_cast<size_t>(vocab));
      ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose(
          absl::StrCat("Append prompt through ", end), {logits},
          absl::MakeConstSpan(expected_prefill).subspan(end - 1, 1),
          *tolerance));
    }
    const size_t single = continuation.size() - 4;
    for (size_t i = 0; i < single; ++i) {
      ASSERT_OK_AND_ASSIGN(
          const std::vector<float> logits,
          runtime->Append(absl::MakeConstSpan(continuation).subspan(i, 1)));
      ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose(
          absl::StrCat("Append continuation step ", i), {logits},
          absl::MakeConstSpan(expected_decode).subspan(i, 1), *tolerance));
    }
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> logits,
        runtime->Append(absl::MakeConstSpan(continuation).subspan(single)));
    ASSERT_NO_FATAL_FAILURE(
        ExpectLogitRowsClose("Append last 4 continuation tokens", {logits},
                             absl::MakeConstSpan(expected_decode)
                                 .subspan(continuation.size() - 1, 1),
                             *tolerance));
    EXPECT_EQ(runtime->position(),
              static_cast<int>(prompt.size() + continuation.size()));
  }
}

// The type-erased `TensorApiDecoder` that LiteRT-LM drives (`Warmup`, `Append`
// through the model's default buckets, on-device `AppendNextToken`, and
// `Truncate(0)` for a new sequence) reproduces the FP32 goldens.
TYPED_TEST_P(TextDecoderGoldenTest,
             TensorApiDecoderMatchesTeacherForcedGoldens) {
  using Traits = typename TypeParam::Traits;
  using Config = typename Traits::Config;
  if constexpr (golden_internal::HasCheckAvailable<TypeParam>::value) {
    if (absl::Status s = TypeParam::CheckAvailable(); !s.ok()) {
      GTEST_SKIP() << s.message();
    }
  }
  if (!absl::GetFlag(FLAGS_teacher_forced_golden_output).empty()) {
    GTEST_SKIP() << "goldens are generated by MatchesTeacherForcedGoldens";
  }
  const std::optional<LogitTolerance> tolerance =
      this->Tolerance(WeightQuantization::kNone);
  if (!tolerance.has_value()) GTEST_SKIP() << "fp32 mode disabled";
  const Config config = TypeParam::TinyQuantizableConfig();
  const int vocab = Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(const TeacherForcedGoldens goldens,
                       LoadTeacherForcedGoldens(this->GoldenPath()));
  ASSERT_EQ(goldens.vocab_size(), vocab);
  const TeacherForcedCase* expected =
      FindCase(goldens, WeightQuantizationName(WeightQuantization::kNone));
  ASSERT_NE(expected, nullptr);
  const std::vector<std::vector<float>> expected_prefill =
      RowsOf(expected->prefill_logits());
  const std::vector<std::vector<float>> expected_decode =
      RowsOf(expected->decode_logits());
  const std::vector<int> prompt(goldens.prompt_ids().begin(),
                                goldens.prompt_ids().end());
  const std::vector<int> continuation(goldens.continuation_ids().begin(),
                                      goldens.continuation_ids().end());
  ASSERT_EQ(expected_prefill.size(), prompt.size());
  ASSERT_EQ(expected_decode.size(), continuation.size());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TextDecoderRuntime<Traits>> runtime,
                       TextDecoderRuntime<Traits>::CreateSynthetic(
                           config, {.max_seq_len = goldens.max_seq_len()},
                           TypeParam::MakeBackend(/*num_threads=*/1)));
  TraitsBasedDecoder<Traits> decoder("golden", std::move(runtime));
  EXPECT_EQ(decoder.info().vocab_size, vocab);
  EXPECT_EQ(decoder.info().max_seq_len, goldens.max_seq_len());
  ASSERT_OK(decoder.Warmup());

  // Two sequences: the second after `Truncate(0)` must match the first.
  for (int sequence = 0; sequence < 2; ++sequence) {
    SCOPED_TRACE(absl::StrCat("sequence ", sequence));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> prompt_logits,
                         decoder.Append(absl::MakeConstSpan(prompt)));
    EXPECT_EQ(decoder.position(), static_cast<int>(prompt.size()));
    ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose(
        "Append prompt", {prompt_logits},
        absl::MakeConstSpan(expected_prefill).last(1), *tolerance));
    for (size_t i = 0; i < continuation.size(); ++i) {
      const absl::Span<const float> want = expected_decode[i];
      // Alternate the logits and the on-device greedy token paths.
      if (i % 2 == 0) {
        ASSERT_OK_AND_ASSIGN(
            const std::vector<float> logits,
            decoder.Append(absl::MakeConstSpan(continuation).subspan(i, 1)));
        ASSERT_NO_FATAL_FAILURE(ExpectLogitRowsClose(
            absl::StrCat("Append continuation step ", i), {logits},
            absl::MakeConstSpan(expected_decode).subspan(i, 1), *tolerance));
      } else {
        ASSERT_OK_AND_ASSIGN(
            const int next,
            decoder.AppendNextToken(
                absl::MakeConstSpan(continuation).subspan(i, 1)));
        // Only where the golden's top-1 margin is clear of the tolerance.
        if (want.size() >= 2) {
          const int argmax =
              static_cast<int>(absl::c_max_element(want) - want.begin());
          std::vector<float> sorted(want.begin(), want.end());
          absl::c_nth_element(sorted, sorted.begin() + 1,
                              std::greater<float>());
          if (sorted[0] - sorted[1] > 4 * tolerance->atol) {
            EXPECT_EQ(next, argmax)
                << "AppendNextToken at continuation step " << i;
          }
        }
      }
    }
    EXPECT_EQ(decoder.position(),
              static_cast<int>(prompt.size() + continuation.size()));
    ASSERT_OK(decoder.Truncate(0));
    EXPECT_EQ(decoder.position(), 0);
  }
}

REGISTER_TYPED_TEST_SUITE_P(TextDecoderGoldenTest, MatchesTeacherForcedGoldens,
                            SchedulingPathsMatchTeacherForcedGoldens,
                            TensorApiDecoderMatchesTeacherForcedGoldens);

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_GOLDEN_TEST_SUITE_H_
