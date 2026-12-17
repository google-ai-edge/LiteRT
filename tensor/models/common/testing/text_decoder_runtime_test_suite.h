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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_RUNTIME_TEST_SUITE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_RUNTIME_TEST_SUITE_H_

// Model-agnostic test suite for a `TextDecoderRuntime<ModelTraits>` on
// synthetic weights: the "decode from carried state" gate (a decode step must
// reproduce the logits of a full prefill at that position), the load-time
// quantization modes and argument validation.
//
// A model instantiates them with a fixture describing a tiny configuration
// and the backend under test:
//
//   struct Qwen3_5RuntimeFixture {
//     using Traits = Qwen3_5RuntimeTraits;
//     // A small hermetic config (2 layers, small vocab) exercising every
//     // layer kind of the model.
//     static Traits::Config TinyConfig();
//     // Like `TinyConfig` but with the 2-D linear weight inner dimensions
//     // multiples of 32 (`Q4_0` block size) and a vocab >= 64.
//     static Traits::Config TinyQuantizableConfig();
//     // The backend under test (e.g. `XnnpackRuntimeBackend<Traits>`).
//     static std::unique_ptr<RuntimeBackend<Traits::Config>> MakeBackend(
//         int num_threads);
//   };
//   // Instantiations must be in the suite's namespace:
//   namespace litert::tensor::models::common::testing {
//   INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderRuntimeTest,
//                                  qwen3_5::Qwen3_5RuntimeFixture);
//   }
//
// `text_decoder_perf_smoke_test_suite.h` provides the benchmark-protocol
// suite (`TextDecoderPerfSmokeTest`) over the same fixture contract.

#include <cstddef>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/sampler.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common::testing {

template <class Fixture>
class TextDecoderRuntimeTest : public ::testing::Test {
 protected:
  using Traits = typename Fixture::Traits;
  using Config = typename Traits::Config;
  using Runtime = TextDecoderRuntime<Traits>;

  static absl::StatusOr<std::unique_ptr<Runtime>> MakeRuntime(
      const Config& config, RuntimeOptions options) {
    return Runtime::CreateSynthetic(config, options,
                                    Fixture::MakeBackend(/*num_threads=*/1));
  }
};

TYPED_TEST_SUITE_P(TextDecoderRuntimeTest);

// A decode step over the state carried from a shorter prefill reproduces the
// logits of a full prefill at that position, and a shorter prefill reproduces
// the prefix of a longer one.
TYPED_TEST_P(TextDecoderRuntimeTest, PrefillThenDecodeMatchesFullPrefill) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  using ::testing::SizeIs;
  const auto config = TypeParam::TinyConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(auto runtime,
                       this->MakeRuntime(config, {.max_seq_len = 8}));

  const std::vector<int> full_tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill(full_tokens));
  ASSERT_THAT(full_logits, SizeIs(full_tokens.size() * vocab));
  EXPECT_EQ(runtime->position(), 4);

  const std::vector<int> prefix_tokens = {1, 3, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       runtime->Prefill(prefix_tokens));
  ASSERT_THAT(prefix_logits, SizeIs(prefix_tokens.size() * vocab));
  EXPECT_EQ(runtime->position(), 3);
  EXPECT_THAT(
      prefix_logits,
      Pointwise(FloatNear(1e-5f), absl::MakeConstSpan(full_logits)
                                      .first(prefix_tokens.size() * vocab)));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       runtime->Decode(full_tokens.back()));
  ASSERT_THAT(decode_logits, SizeIs(vocab));
  EXPECT_EQ(runtime->position(), 4);
  EXPECT_THAT(decode_logits,
              Pointwise(FloatNear(1e-5f),
                        absl::MakeConstSpan(full_logits).last(vocab)));

  // `PrefillNextToken` / `DecodeNextToken` agree with the host argmax.
  ASSERT_OK_AND_ASSIGN(const int next,
                       runtime->PrefillNextToken(prefix_tokens));
  EXPECT_EQ(next, ArgMax(absl::MakeConstSpan(prefix_logits).last(vocab)));
  ASSERT_OK_AND_ASSIGN(const int next2,
                       runtime->DecodeNextToken(full_tokens.back()));
  EXPECT_EQ(next2, ArgMax(decode_logits));
}

// Several decode steps in a row (with the low-memory mode releasing the
// prefill pass) track the incremental prefill logits position by position.
TYPED_TEST_P(TextDecoderRuntimeTest, MultiStepDecodeMatchesIncrementalPrefill) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  const auto config = TypeParam::TinyConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(
      auto runtime,
      this->MakeRuntime(
          config, {.max_seq_len = 8, .release_prefill_pass_after_run = true}));

  const std::vector<int> tokens = {2, 4, 1, 7, 3};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(std::vector<float> step_logits,
                       runtime->Prefill(absl::MakeConstSpan(tokens).first(2)));
  for (size_t i = 2; i < tokens.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(step_logits, runtime->Decode(tokens[i]));
    EXPECT_THAT(
        step_logits,
        Pointwise(FloatNear(1e-5f),
                  absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab)))
        << "step " << i;
  }

  // Greedy generation runs to `max_new_tokens` on a model without an
  // end-of-turn token in its tiny vocabulary (or stops earlier on one).
  ASSERT_OK_AND_ASSIGN(auto generation, runtime->Generate({2, 4}, 3));
  EXPECT_LE(generation.tokens.size(), 3u);
  EXPECT_FALSE(generation.tokens.empty());
}

TYPED_TEST_P(TextDecoderRuntimeTest, RejectsInvalidCallsAndOutOfRangeTokens) {
  using ::absl_testing::StatusIs;
  const auto config = TypeParam::TinyConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(auto runtime,
                       this->MakeRuntime(config, {.max_seq_len = 3}));

  EXPECT_THAT(runtime->Prefill({}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(runtime->Prefill({1, 2, 3, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(runtime->Decode(1),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(runtime->Prefill({-1}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(runtime->Prefill({vocab}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(runtime->Generate({1}, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(std::vector<float> logits, runtime->Prefill({1, 2}));
  ASSERT_OK_AND_ASSIGN(logits, runtime->Decode(3 % vocab));
  EXPECT_THAT(runtime->Decode(1),
              StatusIs(absl::StatusCode::kResourceExhausted));

  // Creation argument checks.
  EXPECT_THAT(this->MakeRuntime(config, {.max_seq_len = 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TypeParam::Traits::ValidateConfig(config),
              ::absl_testing::IsOk());
}

// Load-time INT8 per-channel / Q4_0 quantization (with the INT8 tied head)
// keeps decode consistent with prefill.
TYPED_TEST_P(TextDecoderRuntimeTest, LoadTimeQuantizationModesMatchDecode) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  const auto config = TypeParam::TinyQuantizableConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;
  const std::vector<int> full_tokens = {1, 3, 5, 2};
  const std::vector<int> prefix_tokens = {1, 3, 5};

  for (const WeightQuantization scheme :
       {WeightQuantization::kInt8Channel, WeightQuantization::kQ4_0}) {
    SCOPED_TRACE(WeightQuantizationName(scheme));
    ASSERT_OK_AND_ASSIGN(
        auto runtime, this->MakeRuntime(config, {.max_seq_len = 8,
                                                 .weight_quantization = scheme,
                                                 .quantize_tied_head = true}));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                         runtime->Prefill(full_tokens));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                         runtime->Prefill(prefix_tokens));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                         runtime->Decode(full_tokens.back()));
    EXPECT_THAT(decode_logits,
                Pointwise(FloatNear(2e-2f),
                          absl::MakeConstSpan(full_logits).last(vocab)));
  }
}

// Compiling prefill and decode passes on the same `RuntimeBackend` reuses
// packed weights in O(1) via the shared weight cache without inserting
// duplicate weight buffers on the second pass.
TYPED_TEST_P(TextDecoderRuntimeTest,
             SharesPackedWeightsAndWorkspaceAcrossPrefillAndDecodePasses) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  const auto config = TypeParam::TinyQuantizableConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;

  for (const WeightQuantization scheme :
       {WeightQuantization::kNone, WeightQuantization::kInt8Channel,
        WeightQuantization::kQ4_0}) {
    SCOPED_TRACE(WeightQuantizationName(scheme));
    ASSERT_OK_AND_ASSIGN(
        auto runtime,
        this->MakeRuntime(config, {.max_seq_len = 8,
                                   .weight_quantization = scheme,
                                   .quantize_tied_head =
                                       (scheme != WeightQuantization::kNone)}));

    const bool expects_weights_cache = runtime->backend().Name() != "ynnpack";
    EXPECT_EQ(runtime->backend().weights_cache_inserts(), 0u);
    EXPECT_EQ(runtime->backend().weights_cache_look_up_hits(), 0u);

    const std::vector<int> full_tokens = {1, 3, 5, 2};
    const std::vector<int> prefix_tokens = {1, 3, 5};
    ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                         runtime->Prefill(full_tokens));
    const size_t prefill_inserts = runtime->backend().weights_cache_inserts();
    if (expects_weights_cache) {
      EXPECT_GT(prefill_inserts, 0u);
    }

    // Compiling prefill for a different sequence length and then compiling
    // decode must hit the weight cache for every linear weight without
    // inserting any new packed weight copies.
    const size_t hits_before = runtime->backend().weights_cache_look_up_hits();
    ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                         runtime->Prefill(prefix_tokens));
    (void)prefix_logits;
    if (expects_weights_cache) {
      EXPECT_EQ(runtime->backend().weights_cache_inserts(), prefill_inserts);
      EXPECT_EQ(runtime->backend().weights_cache_look_up_hits() - hits_before,
                prefill_inserts);
    }

    const size_t hits_before_decode =
        runtime->backend().weights_cache_look_up_hits();
    ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                         runtime->Decode(full_tokens.back()));
    if (expects_weights_cache) {
      EXPECT_EQ(runtime->backend().weights_cache_inserts(), prefill_inserts);
      EXPECT_EQ(
          runtime->backend().weights_cache_look_up_hits() - hits_before_decode,
          prefill_inserts);
    }
    EXPECT_THAT(decode_logits,
                Pointwise(FloatNear(2e-2f),
                          absl::MakeConstSpan(full_logits).last(vocab)));
  }
}

// Fixed-size chunked prefill (`prefill_chunk_size > 0`) reproduces the exact
// logits and carried state of an unchunked prefill at every token position, and
// non-greedy `SamplingOptions` produce deterministic generations.
TYPED_TEST_P(TextDecoderRuntimeTest,
             ChunkedPrefillAndSamplingMatchFullPrefill) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  const auto config = TypeParam::TinyConfig();

  ASSERT_OK_AND_ASSIGN(auto ref_runtime,
                       this->MakeRuntime(config, {.max_seq_len = 8}));
  ASSERT_OK_AND_ASSIGN(
      auto chunk_runtime,
      this->MakeRuntime(config, {.max_seq_len = 8, .prefill_chunk_size = 2}));

  // 5 tokens -> 2 full chunks of 2 tokens + 1 tail token, followed by 1 decode
  // step.
  const std::vector<int> prompt = {2, 4, 1, 7, 3};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_prefill,
                       ref_runtime->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> chunk_prefill,
                       chunk_runtime->Prefill(prompt));
  EXPECT_THAT(chunk_prefill, Pointwise(FloatNear(1e-5f), ref_prefill));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_decode,
                       ref_runtime->Decode(5));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> chunk_decode,
                       chunk_runtime->Decode(5));
  EXPECT_THAT(chunk_decode, Pointwise(FloatNear(1e-5f), ref_decode));

  // A prompt shorter than `prefill_chunk_size` uses the single-shot uncached
  // prefill pass rather than falling back to 1-token decode steps.
  ASSERT_OK_AND_ASSIGN(
      auto large_chunk_runtime,
      this->MakeRuntime(config, {.max_seq_len = 8, .prefill_chunk_size = 8}));
  const std::vector<int> short_prompt = {2, 4, 1};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> short_ref,
                       ref_runtime->Prefill(short_prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> short_chunk,
                       large_chunk_runtime->Prefill(short_prompt));
  EXPECT_THAT(short_chunk, Pointwise(FloatNear(1e-5f), short_ref));

  // Non-greedy sampling with fixed seed is reproducible across runs.
  const SamplingOptions sampling{.temperature = 0.8f,
                                 .top_k = 4,
                                 .top_p = 0.9f,
                                 .min_p = 0.05f,
                                 .repetition_penalty = 1.2f,
                                 .seed = 42};
  ASSERT_OK_AND_ASSIGN(auto gen1,
                       chunk_runtime->Generate({2, 4, 1}, 3, sampling));
  ASSERT_OK_AND_ASSIGN(auto gen2,
                       ref_runtime->Generate({2, 4, 1}, 3, sampling));
  EXPECT_EQ(gen1.tokens, gen2.tokens);
}

// `Append` continues the sequence: appending it in pieces (through the bucket
// passes and the decode pass) reproduces the logits of a full prefill at the
// end of every piece, and a decode step after the appends matches a decode
// step after the full prefill.
TYPED_TEST_P(TextDecoderRuntimeTest, AppendContinuesTheSequence) {
  using ::testing::ElementsAre;
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  using ::testing::SizeIs;
  const auto config = TypeParam::TinyConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(auto ref_runtime,
                       this->MakeRuntime(config, {.max_seq_len = 16}));
  ASSERT_OK_AND_ASSIGN(
      auto runtime, this->MakeRuntime(config, {.max_seq_len = 16,
                                               .prefill_buckets = {2, 4, 2}}));
  EXPECT_THAT(runtime->prefill_buckets(), ElementsAre(4, 2));

  const std::vector<int> tokens = {1, 3, 5, 2, 4, 1, 7, 3, 6, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       ref_runtime->Prefill(tokens));
  // 3 tokens: a 2-token bucket and a decode step; then 7 tokens: a 4-token
  // bucket, a 2-token bucket and a decode step.
  size_t end = 0;
  for (const size_t piece : {size_t{3}, size_t{7}}) {
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> logits,
        runtime->Append(absl::MakeConstSpan(tokens).subspan(end, piece)));
    end += piece;
    ASSERT_THAT(logits, SizeIs(vocab));
    EXPECT_EQ(runtime->position(), static_cast<int>(end));
    EXPECT_THAT(
        logits,
        Pointwise(
            FloatNear(1e-5f),
            absl::MakeConstSpan(full_logits).subspan((end - 1) * vocab, vocab)))
        << "after " << end << " tokens";
  }

  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_decode,
                       ref_runtime->Decode(5));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode, runtime->Decode(5));
  EXPECT_THAT(decode, Pointwise(FloatNear(1e-5f), ref_decode));
}

// Without buckets, `Append` prefills at the start of a sequence and steps the
// tokens after it through the decode pass.
TYPED_TEST_P(TextDecoderRuntimeTest, AppendWithoutBucketsPrefillsThenDecodes) {
  using ::absl_testing::StatusIs;
  using ::testing::FloatNear;
  using ::testing::IsEmpty;
  using ::testing::Pointwise;
  const auto config = TypeParam::TinyConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(auto ref_runtime,
                       this->MakeRuntime(config, {.max_seq_len = 8}));
  ASSERT_OK_AND_ASSIGN(auto runtime,
                       this->MakeRuntime(config, {.max_seq_len = 8}));
  EXPECT_THAT(runtime->prefill_buckets(), IsEmpty());

  const std::vector<int> tokens = {2, 4, 1, 7, 3};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       ref_runtime->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> first,
                       runtime->Append(absl::MakeConstSpan(tokens).first(3)));
  EXPECT_THAT(
      first,
      Pointwise(FloatNear(1e-5f),
                absl::MakeConstSpan(full_logits).subspan(2 * vocab, vocab)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> second,
                       runtime->Append(absl::MakeConstSpan(tokens).last(2)));
  EXPECT_THAT(second, Pointwise(FloatNear(1e-5f),
                                absl::MakeConstSpan(full_logits).last(vocab)));
  EXPECT_EQ(runtime->position(), 5);

  EXPECT_THAT(runtime->Append({}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(runtime->Append({1, vocab}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(runtime->Append({1, 2, 3, 4}),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_EQ(runtime->position(), 5);
}

// With `prefill_chunk_size`, a first `Append` (position 0) steps through the
// chunk and decode passes like later ones instead of compiling a prefill pass
// of the prompt length.
TYPED_TEST_P(TextDecoderRuntimeTest, ChunkedAppendUsesTheChunkPasses) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  const auto config = TypeParam::TinyConfig();
  const int vocab = TypeParam::Traits::Layout(config).vocab_size;
  ASSERT_OK_AND_ASSIGN(auto ref_runtime,
                       this->MakeRuntime(config, {.max_seq_len = 16}));
  const std::vector<int> tokens = {1, 3, 5, 2, 4};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       ref_runtime->Prefill(tokens));
  for (const size_t length : {tokens.size(), size_t{1}}) {
    ASSERT_OK_AND_ASSIGN(auto runtime,
                         this->MakeRuntime(config, {.max_seq_len = 16,
                                                    .prefill_chunk_size = 2}));
    ASSERT_OK(runtime->Warmup());
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> logits,
        runtime->Append(absl::MakeConstSpan(tokens).first(length)));
    EXPECT_EQ(runtime->last_prefill_compile_duration(), absl::ZeroDuration())
        << length << " tokens";
    EXPECT_THAT(logits, Pointwise(FloatNear(1e-5f),
                                  absl::MakeConstSpan(full_logits)
                                      .subspan((length - 1) * vocab, vocab)))
        << length << " tokens";
  }
}

// `Warmup` compiles every pass that `Append` and `Decode` use.
TYPED_TEST_P(TextDecoderRuntimeTest, WarmupCompilesTheAppendAndDecodePasses) {
  const auto config = TypeParam::TinyConfig();
  ASSERT_OK_AND_ASSIGN(auto runtime,
                       this->MakeRuntime(config, {.max_seq_len = 16,
                                                  .prefill_buckets = {4, 2}}));
  ASSERT_OK(runtime->Warmup());

  // 4-token bucket, 2-token bucket and a decode step.
  ASSERT_OK_AND_ASSIGN(std::vector<float> logits,
                       runtime->Append({1, 3, 5, 2, 4, 1, 7}));
  EXPECT_EQ(runtime->last_prefill_compile_duration(), absl::ZeroDuration());
  ASSERT_OK_AND_ASSIGN(logits, runtime->Decode(3));
  EXPECT_EQ(runtime->last_decode_compile_duration(), absl::ZeroDuration());

  ASSERT_OK(runtime->Warmup());
  EXPECT_EQ(runtime->last_prefill_compile_duration(), absl::ZeroDuration());
  EXPECT_EQ(runtime->last_decode_compile_duration(), absl::ZeroDuration());
}

// `Truncate` validates its argument, resets the sequence when truncating to
// zero tokens and rewinds in place only when the model keeps nothing but KV
// caches.
TYPED_TEST_P(TextDecoderRuntimeTest, TruncateFollowsTheSequenceStateKinds) {
  using ::absl_testing::StatusIs;
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  const auto config = TypeParam::TinyConfig();
  ASSERT_OK_AND_ASSIGN(
      auto runtime,
      this->MakeRuntime(config, {.max_seq_len = 8, .prefill_buckets = {2}}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> logits,
                       runtime->Append({1, 3, 5}));

  EXPECT_THAT(runtime->Truncate(4),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(runtime->Truncate(-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_OK(runtime->Truncate(3));
  EXPECT_EQ(runtime->position(), 3);
  if (runtime->SupportsTruncate()) {
    ASSERT_OK(runtime->Truncate(2));
    EXPECT_EQ(runtime->position(), 2);
    ASSERT_OK_AND_ASSIGN(const std::vector<float> again, runtime->Append({5}));
    EXPECT_THAT(again, Pointwise(FloatNear(1e-5f), logits));
  } else {
    EXPECT_THAT(runtime->Truncate(2),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    EXPECT_EQ(runtime->position(), 3);
  }

  ASSERT_OK(runtime->Truncate(0));
  EXPECT_EQ(runtime->position(), 0);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> restart,
                       runtime->Append({1, 3, 5}));
  EXPECT_THAT(restart, Pointwise(FloatNear(1e-5f), logits));
}

REGISTER_TYPED_TEST_SUITE_P(
    TextDecoderRuntimeTest, PrefillThenDecodeMatchesFullPrefill,
    MultiStepDecodeMatchesIncrementalPrefill,
    RejectsInvalidCallsAndOutOfRangeTokens,
    LoadTimeQuantizationModesMatchDecode,
    SharesPackedWeightsAndWorkspaceAcrossPrefillAndDecodePasses,
    ChunkedPrefillAndSamplingMatchFullPrefill, AppendContinuesTheSequence,
    AppendWithoutBucketsPrefillsThenDecodes, ChunkedAppendUsesTheChunkPasses,
    WarmupCompilesTheAppendAndDecodePasses,
    TruncateFollowsTheSequenceStateKinds);

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_RUNTIME_TEST_SUITE_H_
