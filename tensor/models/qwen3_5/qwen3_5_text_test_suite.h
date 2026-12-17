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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_TEXT_TEST_SUITE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_TEXT_TEST_SUITE_H_

// Text-in / text-out tests of the Qwen3.5 runtime on released Qwen3.5-0.8B
// checkpoints, against Hugging Face goldens produced by
// reference/text_reference.py:
//
//   * chat template and tokenizer: the formatted prompt and its token ids;
//   * prefill logits: top-1 token and top-k logit values at every position;
//   * decode logits along HF's greedy path (teacher forced, so a divergence
//     doesn't cascade): top-1 and top-k values at every step;
//   * greedy generation: token ids and decoded text.
//
// The suite is parametrized by a *variant*: a backend plus a checkpoint, its
// goldens and the tolerances that checkpoint earns (fp32 reproduces HF
// exactly; quantized ones get an agreement rate and a looser logit bound):
//
//   struct XnnpackFp32 {
//     static constexpr char kName[] = "Fp32";
//     static std::unique_ptr<RuntimeBackend> MakeBackend();
//     static std::string ModelDir();      // "" -> the tests skip
//     static constexpr absl::string_view kGoldens = kFp32Goldens;
//     static constexpr bool kQuantizeTiedHead = false;
//     static constexpr Tolerances kTolerances = kFp32Tolerances;
//   };
//   INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, Qwen3_5TextTest,
//                                  ::testing::Types<XnnpackFp32, ...>,
//                                  VariantNames);
//
// The checkpoints are not checked in: pass `--model_dir` (bf16 original) and
// `--w8a8_model_dir` (compressed-tensors INT8), or stage them for remote runs
// (see `staged_*_checkpoint` in BUILD).

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/declare.h"  // from @com_google_absl
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/minijson.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_runtime.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

// Checkpoint directories; defined in qwen3_5_text_test_suite.cc. A variant
// whose directory is empty and not staged skips its tests.
ABSL_DECLARE_FLAG(std::string, model_dir);
ABSL_DECLARE_FLAG(std::string, w8a8_model_dir);
ABSL_DECLARE_FLAG(std::string, gguf_q4_0_path);
ABSL_DECLARE_FLAG(std::string, gguf_q4_k_m_path);

namespace litert::tensor::models::qwen3_5 {
namespace text_test_internal {

inline constexpr absl::string_view kTestdataDir = "qwen3_5/testdata";
// HF fp32 goldens of the bf16 checkpoint.
inline constexpr absl::string_view kFp32Goldens =
    "qwen3_5_0_8b_text_goldens.json";
// HF goldens of the W8A8 checkpoint's INT8 weights dequantized into the fp32
// model, with the tied head replaced by its per-row INT8 round-trip
// (`--quantized_model_dir ... --int8_tied_head`).
inline constexpr absl::string_view kW8A8Int8HeadGoldens =
    "qwen3_5_0_8b_w8a8_int8head_text_goldens.json";
// HF goldens of the bf16 checkpoint with LiteRT-LM (`dynamic_wi8_afp32`,
// per-row INT8) load-time quantization of all 186 Linear weights + tied head
// (`--weight_quantization=int8_channel`).
inline constexpr absl::string_view kInt8ChannelGoldens =
    "qwen3_5_0_8b_int8_text_goldens.json";
// HF goldens of the bf16 checkpoint with GGML `Q4_0` (block-32 symmetric INT4
// with FP16 scales) load-time quantization of all 186 Linear weights + per-row
// INT8 tied head (`--weight_quantization=q4_0`).
inline constexpr absl::string_view kQ4_0Goldens =
    "qwen3_5_0_8b_q4_0_text_goldens.json";
// HF goldens of `ggml-org/Qwen3.5-0.8B-GGUF` `Qwen3.5-0.8B-Q4_0.gguf`
// (`--gguf_path=.../Qwen3.5-0.8B-Q4_0.gguf`).
inline constexpr absl::string_view kGgufQ4_0Goldens =
    "qwen3_5_0_8b_gguf_q4_0_text_goldens.json";
// HF goldens of `unsloth/Qwen3.5-0.8B-GGUF` `Qwen3.5-0.8B-Q4_K_M.gguf`
// (`--gguf_path=.../Qwen3.5-0.8B-Q4_K_M.gguf`).
inline constexpr absl::string_view kGgufQ4_K_MGoldens =
    "qwen3_5_0_8b_gguf_q4_k_m_text_goldens.json";

// Checkpoints staged as runfiles by the `staged_*_checkpoint` genrules (for
// remote GPU runs).
inline constexpr absl::string_view kStagedFp32Dir = "qwen3_5_0_8b";
inline constexpr absl::string_view kStagedW8A8Dir = "qwen3_5_0_8b_w8a8";
inline constexpr absl::string_view kStagedGgufQ4_0File =
    "qwen3_5_0_8b_gguf/Qwen3.5-0.8B-Q4_0.gguf";
inline constexpr absl::string_view kStagedGgufQ4_K_MFile =
    "qwen3_5_0_8b_gguf/Qwen3.5-0.8B-Q4_K_M.gguf";

struct Tolerances {
  // Largest |logit - HF logit| accepted over the recorded top-k entries.
  float logit_tolerance;
  // Smallest accepted fraction of positions / steps whose argmax is HF's.
  float min_top1_agreement;
  // Smallest accepted number of leading greedy tokens equal to HF's; -1
  // requires the whole continuation (ids and text).
  int min_greedy_match;
};

// fp32 runs reproduce HF: XNNPACK and ML Drift measured <= 9.6e-5 over the
// three prompts (prefill and decode), see README.md.
inline constexpr Tolerances kFp32Tolerances = {.logit_tolerance = 1e-3f,
                                               .min_top1_agreement = 1.0f,
                                               .min_greedy_match = -1};
// XNNPACK dynamically quantizes FP32 activations per token (`qd8`) against
// INT8 weights: measured prefill max |diff| <= 3.33, decode <= 2.01, top-1
// agreement >= 0.947, and greedy match >= 6 tokens (prompts 1 & 2 match all
// 32 / 17 tokens; prompt 3 flips a 0.03-logit tie at token 6).
inline constexpr Tolerances kW8A8XnnpackTolerances = {
    .logit_tolerance = 3.5f,
    .min_top1_agreement = 0.94f,
    .min_greedy_match = 6};
// ML Drift dequantizes INT8/INT4 weights to FP32 in the GPU shader without
// quantizing activations, so it matches the dequantized-weight FP32 reference
// to <= 8.8e-5 (prefill) and <= 3.6e-5 (decode), with 100% greedy match.
inline constexpr Tolerances kW8A8MlDriftTolerances = {
    .logit_tolerance = 1e-3f,
    .min_top1_agreement = 1.0f,
    .min_greedy_match = -1};
// LiteRT-LM `int8_channel` (`dynamic_wi8_afp32`) on XNNPACK (`qd8` dynamic
// activation quantization): measured prefill max |diff| <= 2.96, decode
// <= 1.85, top-1 agreement >= 0.824 (14/17), and greedy match >= 2 tokens
// (prompt 1 matches all 32 tokens; prompt 2 flips a 0.066-logit tie at token 2;
// prompt 3 flips a 0.042-logit tie at token 5).
inline constexpr Tolerances kInt8ChannelXnnpackTolerances = {
    .logit_tolerance = 3.5f,
    .min_top1_agreement = 0.80f,
    .min_greedy_match = 2};
// GGML `q4_0` (block-32 INT4) on XNNPACK (`qd8_f32_qb4w` dynamic activation
// quantization): measured prefill max |diff| <= 3.40, decode <= 1.03, prefill
// top-1 agreement >= 0.842 (16/19), decode top-1 agreement 1.0, and 100%
// greedy match on all three prompts!
inline constexpr Tolerances kQ4_0XnnpackTolerances = {
    .logit_tolerance = 3.5f,
    .min_top1_agreement = 0.84f,
    .min_greedy_match = -1};
// ML Drift `Int8Channel` dequantizes INT8 weights to FP32 in the GPU shader,
// matching the dequantized-weight FP32 reference to <= 9.5e-5 (prefill) and
// <= 5.0e-5 (decode), with 100% top-1 and greedy match.
inline constexpr Tolerances kInt8ChannelMlDriftTolerances = {
    .logit_tolerance = 1e-3f,
    .min_top1_agreement = 1.0f,
    .min_greedy_match = -1};
// ML Drift `Q4_0` dequantizes block-32 INT4 weights in the GPU shader (with
// blockwise scale accumulation): measured prefill max |diff| <= 0.217, decode
// <= 0.102, with 100% top-1 agreement and 100% greedy match on all prompts.
inline constexpr Tolerances kQ4_0MlDriftTolerances = {
    .logit_tolerance = 0.25f,
    .min_top1_agreement = 1.0f,
    .min_greedy_match = -1};
// GGUF `Q4_0` (`Qwen3.5-0.8B-Q4_0.gguf`) and `Q4_K_M`
// (`Qwen3.5-0.8B-Q4_K_M.gguf`) on XNNPACK (`qd8` dynamic activation
// quantization against block-32 INT4 and per-channel INT8 weights): measured
// prefill max |diff| <= 3.72, decode <= 1.8, top-1 agreement >= 0.84, and
// greedy match >= 2 tokens ("Write a haiku about silicon." has a near-tie at
// token 2 after "Silicon", just as in `kInt8ChannelXnnpackTolerances`).
inline constexpr Tolerances kGgufXnnpackTolerances = {
    .logit_tolerance = 3.8f,
    .min_top1_agreement = 0.80f,
    .min_greedy_match = 2};
// GGUF `Q4_0` and `Q4_K_M` on ML Drift (FP32 activation shader dequantization).
inline constexpr Tolerances kGgufMlDriftTolerances = {
    .logit_tolerance = 0.25f,
    .min_top1_agreement = 1.0f,
    .min_greedy_match = -1};

struct TextGolden {
  std::string prompt;
  std::string formatted_prompt;
  std::vector<int> prompt_ids;
  std::vector<std::vector<int>> prefill_top_ids;       // [T][k]
  std::vector<std::vector<float>> prefill_top_logits;  // [T][k]
  std::vector<int> generated_ids;                      // [N]
  std::vector<std::vector<int>> step_top_ids;          // [N][k]
  std::vector<std::vector<float>> step_top_logits;     // [N][k]
  std::string generated_text;
};

struct TextGoldens {
  int top_k = 0;
  int max_new_tokens = 0;
  std::vector<TextGolden> cases;
};

template <class T>
std::vector<T> NumberArray(const minijson::value& value) {
  const minijson::array* array = value.as<minijson::array>();
  ABSL_CHECK(array != nullptr) << "golden field is not an array";
  std::vector<T> out;
  out.reserve(array->size());
  for (const minijson::value& v : *array) {
    const minijson::number* number = v.as<minijson::number>();
    ABSL_CHECK(number != nullptr) << "golden array holds a non-number";
    out.push_back(static_cast<T>(*number));
  }
  return out;
}

template <class T>
std::vector<std::vector<T>> NumberMatrix(const minijson::value& value) {
  const minijson::array* array = value.as<minijson::array>();
  ABSL_CHECK(array != nullptr) << "golden field is not an array";
  std::vector<std::vector<T>> out;
  out.reserve(array->size());
  for (const minijson::value& row : *array) out.push_back(NumberArray<T>(row));
  return out;
}

inline minijson::value Field(const minijson::object& object,
                             absl::string_view key) {
  minijson::value value;
  ABSL_CHECK(object.at(std::string(key), &value))
      << "golden field missing: " << key;
  return value;
}

inline std::string StringField(const minijson::object& object,
                               absl::string_view key) {
  const minijson::value value = Field(object, key);
  const minijson::string* s = value.as<minijson::string>();
  ABSL_CHECK(s != nullptr) << "golden field is not a string: " << key;
  return *s;
}

inline TextGoldens ReadTextGoldens(absl::string_view file_name) {
  const absl::StatusOr<std::string> contents =
      common::testing::ReadFileContents(common::testing::TestSrcPath(
          common::testing::JoinPath(kTestdataDir, file_name)));
  ABSL_CHECK_OK(contents.status());
  minijson::value root;
  const char* cursor = contents->c_str();
  ABSL_CHECK_EQ(minijson::parse(cursor, root), minijson::no_error)
      << "goldens are not valid JSON: " << file_name;
  const minijson::object* object = root.as<minijson::object>();
  ABSL_CHECK(object != nullptr);

  TextGoldens goldens;
  goldens.top_k =
      static_cast<int>(*Field(*object, "top_k").as<minijson::number>());
  goldens.max_new_tokens = static_cast<int>(
      *Field(*object, "max_new_tokens").as<minijson::number>());
  const minijson::value cases = Field(*object, "cases");
  goldens.cases.reserve(cases.as<minijson::array>()->size());
  for (const minijson::value& entry : *cases.as<minijson::array>()) {
    const minijson::object* c = entry.as<minijson::object>();
    ABSL_CHECK(c != nullptr);
    TextGolden golden;
    golden.prompt = StringField(*c, "prompt");
    golden.formatted_prompt = StringField(*c, "formatted_prompt");
    golden.prompt_ids = NumberArray<int>(Field(*c, "prompt_ids"));
    golden.prefill_top_ids = NumberMatrix<int>(Field(*c, "prefill_top_ids"));
    golden.prefill_top_logits =
        NumberMatrix<float>(Field(*c, "prefill_top_logits"));
    golden.generated_ids = NumberArray<int>(Field(*c, "generated_ids"));
    golden.step_top_ids = NumberMatrix<int>(Field(*c, "step_top_ids"));
    golden.step_top_logits = NumberMatrix<float>(Field(*c, "step_top_logits"));
    golden.generated_text = StringField(*c, "generated_text");
    ABSL_CHECK_EQ(golden.prefill_top_ids.size(), golden.prompt_ids.size());
    ABSL_CHECK_EQ(golden.step_top_ids.size(), golden.generated_ids.size());
    goldens.cases.push_back(std::move(golden));
  }
  ABSL_CHECK(!goldens.cases.empty());
  return goldens;
}

// `flag_value`, else the staged runfiles copy `staged_dir` when present,
// else "".
inline std::string ResolveModelDir(const std::string& flag_value,
                                   absl::string_view staged_dir) {
  if (!flag_value.empty()) return flag_value;
  const std::string staged = common::testing::TestSrcPath(
      common::testing::JoinPath("qwen3_5", staged_dir));
  const absl::StatusOr<std::string> contents =
      common::testing::ReadFileContents(
          common::testing::JoinPath(staged, "config.json"));
  if (contents.ok() && !contents->empty()) {
    return staged;
  }
  return "";
}

// `flag_value`, else the staged runfiles copy `staged_file` when present,
// else "".
inline std::string ResolveGgufPath(const std::string& flag_value,
                                   absl::string_view staged_file) {
  if (!flag_value.empty()) return flag_value;
  const std::string staged = common::testing::TestSrcPath(
      common::testing::JoinPath("qwen3_5", staged_file));
  struct stat st;
  if (::stat(staged.c_str(), &st) == 0 && st.st_size > 0) {
    return staged;
  }
  return "";
}

// Comparison of one position's logits with the recorded top-k, accumulated
// over positions / steps.
struct TopKStats {
  int positions = 0;
  int top1_mismatches = 0;
  float max_diff = 0.0f;  // over the recorded top-k entries

  float Agreement() const {
    return positions == 0 ? 1.0f
                          : 1.0f - static_cast<float>(top1_mismatches) /
                                       static_cast<float>(positions);
  }
};

// Compares `logits` with HF's recorded top-k at one position: logs a
// mismatching argmax, records the largest |difference| over the recorded ids.
inline void AccumulateTopK(absl::string_view what,
                           absl::Span<const float> logits,
                           const std::vector<int>& top_ids,
                           const std::vector<float>& top_logits,
                           TopKStats& stats) {
  ++stats.positions;
  const int argmax = ArgMax(logits);
  if (argmax != top_ids[0]) {
    ++stats.top1_mismatches;
    ABSL_LOG(INFO) << what << ": argmax " << argmax << " (logit "
                   << logits[argmax] << "), HF top-1 " << top_ids[0]
                   << " (HF logit " << top_logits[0] << ", ours "
                   << logits[top_ids[0]] << ")";
  }
  for (size_t k = 0; k < top_ids.size(); ++k) {
    stats.max_diff =
        std::max(stats.max_diff, std::abs(logits[top_ids[k]] - top_logits[k]));
  }
}

template <class Variant>
class Qwen3_5TextTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const std::string model_dir = Variant::ModelDir();
    const std::string gguf_path = Variant::GgufPath();
    if (model_dir.empty() || (Variant::kRequiresGguf && gguf_path.empty())) {
      return;
    }
    goldens_ = new TextGoldens(ReadTextGoldens(Variant::kGoldens));
    absl::StatusOr<std::unique_ptr<Qwen3_5Runtime>> runtime =
        Qwen3_5Runtime::Create(
            RuntimeOptions{.model_dir = model_dir,
                           .gguf_path = gguf_path,
                           .max_seq_len = kMaxSeqLen,
                           .release_prefill_pass_after_run = true,
                           .weight_quantization = Variant::kWeightQuantization,
                           .quantize_tied_head = Variant::kQuantizeTiedHead},
            Variant::MakeBackend());
    ABSL_CHECK_OK(runtime.status());
    runtime_ = runtime->release();
  }

  static void TearDownTestSuite() {
    delete runtime_;
    runtime_ = nullptr;
    delete goldens_;
    goldens_ = nullptr;
  }

  void SetUp() override {
    if (runtime_ == nullptr) {
      GTEST_SKIP() << "Checkpoint of variant " << Variant::kName
                   << " not found: pass --model_dir / --w8a8_model_dir or "
                      "stage it (see staged_*_checkpoint in BUILD).";
    }
  }

  // Prompt plus continuation of every golden case fits comfortably.
  static constexpr int kMaxSeqLen = 128;

  static Qwen3_5Runtime& runtime() { return *runtime_; }
  static const TextGoldens& goldens() { return *goldens_; }
  static const Tolerances& tolerances() { return Variant::kTolerances; }

  std::string Describe(const TextGolden& golden) const {
    return absl::StrCat("'", golden.prompt, "' [", Variant::kName, " on ",
                        runtime().backend_name(), "]");
  }

  void ExpectWithinTolerances(absl::string_view what, const TopKStats& stats) {
    ABSL_LOG(INFO) << what << ": " << stats.positions
                   << " positions, top-1 agreement " << stats.Agreement()
                   << ", max |logit - HF| over the top-" << goldens().top_k
                   << " = " << stats.max_diff;
    EXPECT_GE(stats.Agreement(), tolerances().min_top1_agreement) << what;
    EXPECT_LE(stats.max_diff, tolerances().logit_tolerance) << what;
  }

 private:
  static Qwen3_5Runtime* runtime_;
  static TextGoldens* goldens_;
};

template <class Variant>
Qwen3_5Runtime* Qwen3_5TextTest<Variant>::runtime_ = nullptr;
template <class Variant>
TextGoldens* Qwen3_5TextTest<Variant>::goldens_ = nullptr;

// Names the instantiations after the variant ("Xnnpack/…/Fp32").
struct VariantNames {
  template <class Variant>
  static std::string GetName(int /*index*/) {
    return Variant::kName;
  }
};

TYPED_TEST_SUITE_P(Qwen3_5TextTest);

TYPED_TEST_P(Qwen3_5TextTest, ChatTemplateAndTokenizerMatchHf) {
  for (const TextGolden& golden : this->goldens().cases) {
    EXPECT_EQ(Qwen3_5Runtime::FormatUserTurn(golden.prompt),
              golden.formatted_prompt);
    ASSERT_OK_AND_ASSIGN(const std::vector<int> ids,
                         this->runtime().Tokenize(golden.formatted_prompt));
    EXPECT_EQ(ids, golden.prompt_ids) << golden.prompt;
    ASSERT_OK_AND_ASSIGN(const std::string text,
                         this->runtime().Detokenize(golden.generated_ids));
    EXPECT_EQ(text, golden.generated_text) << golden.prompt;
  }
}

TYPED_TEST_P(Qwen3_5TextTest, PrefillLogitsMatchHf) {
  const int vocab = this->runtime().config().vocab_size;
  for (const TextGolden& golden : this->goldens().cases) {
    ASSERT_OK_AND_ASSIGN(const std::vector<float> logits,
                         this->runtime().Prefill(golden.prompt_ids));
    ASSERT_EQ(logits.size(), golden.prompt_ids.size() * vocab);
    TopKStats stats;
    for (size_t pos = 0; pos < golden.prompt_ids.size(); ++pos) {
      AccumulateTopK(
          absl::StrCat(this->Describe(golden), " prefill position ", pos),
          absl::MakeConstSpan(logits).subspan(pos * vocab, vocab),
          golden.prefill_top_ids[pos], golden.prefill_top_logits[pos], stats);
    }
    this->ExpectWithinTolerances(
        absl::StrCat("Prefill ", this->Describe(golden)), stats);
  }
}

TYPED_TEST_P(Qwen3_5TextTest, DecodeLogitsMatchHfAlongTheGreedyPath) {
  const int vocab = this->runtime().config().vocab_size;
  for (const TextGolden& golden : this->goldens().cases) {
    ASSERT_OK_AND_ASSIGN(const std::vector<float> prefill,
                         this->runtime().Prefill(golden.prompt_ids));
    TopKStats stats;
    AccumulateTopK(absl::StrCat(this->Describe(golden), " step 0"),
                   absl::MakeConstSpan(prefill).last(vocab),
                   golden.step_top_ids[0], golden.step_top_logits[0], stats);
    // Feed HF's tokens, compare the logits of every step.
    absl::Duration step1_dur;
    absl::Duration steady_dur;
    int steady_steps = 0;
    for (size_t step = 1; step < golden.generated_ids.size(); ++step) {
      const absl::Time step_start = absl::Now();
      ASSERT_OK_AND_ASSIGN(
          const std::vector<float> logits,
          this->runtime().Decode(golden.generated_ids[step - 1]));
      const absl::Duration dur = absl::Now() - step_start;
      if (step == 1) {
        step1_dur = dur;
      } else {
        steady_dur += dur;
        ++steady_steps;
      }
      ASSERT_EQ(logits.size(), vocab);
      AccumulateTopK(absl::StrCat(this->Describe(golden), " step ", step),
                     logits, golden.step_top_ids[step],
                     golden.step_top_logits[step], stats);
    }
    if (steady_steps > 0) {
      const double steady_s = absl::ToDoubleSeconds(steady_dur);
      LOG(INFO) << "Decode timing " << this->Describe(golden)
                << ": step 1 (incl. compile if first) = " << step1_dur
                << ", steady (" << steady_steps << " steps) = " << steady_dur
                << " (" << (steady_s > 0.0 ? steady_steps / steady_s : 0.0)
                << " tok/s, "
                << absl::ToDoubleMilliseconds(steady_dur) / steady_steps
                << " ms/token)";
    }
    this->ExpectWithinTolerances(
        absl::StrCat("Decode ", this->Describe(golden)), stats);
  }
}

TYPED_TEST_P(Qwen3_5TextTest, GreedyGenerationMatchesHf) {
  for (const TextGolden& golden : this->goldens().cases) {
    ASSERT_OK_AND_ASSIGN(
        const Qwen3_5Runtime::Generation generation,
        this->runtime().Generate(golden.prompt_ids,
                                 this->goldens().max_new_tokens));
    size_t matching = 0;
    while (matching < generation.tokens.size() &&
           matching < golden.generated_ids.size() &&
           generation.tokens[matching] == golden.generated_ids[matching]) {
      ++matching;
    }
    const bool identical = generation.tokens == golden.generated_ids;
    ABSL_LOG(INFO) << "Greedy " << this->Describe(golden) << ": "
                   << (identical
                           ? "identical to HF"
                           : absl::StrCat("diverges from HF after ", matching,
                                          " of ", golden.generated_ids.size(),
                                          " tokens"))
                   << "\n ours: " << generation.text
                   << "\n HF:   " << golden.generated_text;
    const int min_match = this->tolerances().min_greedy_match;
    if (min_match < 0) {
      EXPECT_EQ(generation.tokens, golden.generated_ids)
          << this->Describe(golden) << ": first divergence at token "
          << matching << "\n ours: " << absl::StrJoin(generation.tokens, " ")
          << "\n HF:   " << absl::StrJoin(golden.generated_ids, " ");
      EXPECT_EQ(generation.text, golden.generated_text);
      EXPECT_EQ(generation.ended,
                Qwen3_5Runtime::IsEndOfTurn(golden.generated_ids.back()));
    } else {
      EXPECT_GE(static_cast<int>(matching),
                std::min<int>(min_match, golden.generated_ids.size()))
          << this->Describe(golden)
          << "\n ours: " << absl::StrJoin(generation.tokens, " ")
          << "\n HF:   " << absl::StrJoin(golden.generated_ids, " ");
    }
  }
}

REGISTER_TYPED_TEST_SUITE_P(Qwen3_5TextTest, ChatTemplateAndTokenizerMatchHf,
                            PrefillLogitsMatchHf,
                            DecodeLogitsMatchHfAlongTheGreedyPath,
                            GreedyGenerationMatchesHf);

}  // namespace text_test_internal
}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_TEXT_TEST_SUITE_H_
