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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_GRAPH_TEST_SUITE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_GRAPH_TEST_SUITE_H_

// Backend-parametrized tests of the Qwen3.5 graph: Hugging Face goldens at
// tiny and real sizes for attention-only and hybrid (Gated DeltaNet +
// attention) models, causal masking, and the decode step from carried state. A
// test binary instantiates the suite for one backend adapter (see
// qwen3_5_graph_xnnpack_test.cc and qwen3_5_graph_ml_drift_test.cc):
//
//   namespace litert::tensor::models::qwen3_5::graph_test_internal {
//   INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, Qwen3_5GraphTest,
//                                  ::testing::Types<XnnpackBackend>,
//                                  TestBackendNames);
//   }

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_graph.h"
#include "tensor/models/qwen3_5/test_backends.h"
#include "tensor/models/qwen3_5/test_model.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3_5 {
namespace graph_test_internal {

inline constexpr absl::string_view kTestdataDir = "qwen3_5/testdata";

// Reads an HF golden written by reference/attention_reference.py.
inline std::vector<float> ReadGolden(absl::string_view file_name) {
  const absl::StatusOr<std::string> contents =
      common::testing::ReadFileContents(common::testing::TestSrcPath(
          common::testing::JoinPath(kTestdataDir, file_name)));
  ABSL_CHECK_OK(contents.status());
  std::vector<float> values;
  for (absl::string_view line : absl::StrSplit(*contents, '\n')) {
    line = absl::StripAsciiWhitespace(line);
    if (line.empty() || line[0] == '#') continue;
    float v = 0.0f;
    ABSL_CHECK(absl::SimpleAtof(line, &v)) << "bad golden line: " << line;
    values.push_back(v);
  }
  return values;
}

// Largest |a - b| / (atol + rtol * |b|) over the vectors (<= 1 means "within
// tolerance"); logs the worst element so a failure names the position.
inline float MaxNormalizedDiff(absl::string_view what,
                               const std::vector<float>& a,
                               const std::vector<float>& b, float atol,
                               float rtol) {
  ABSL_CHECK_EQ(a.size(), b.size()) << what;
  float worst = 0.0f;
  size_t worst_i = 0;
  float max_abs = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float abs_diff = std::abs(a[i] - b[i]);
    max_abs = std::max(max_abs, abs_diff);
    const float ratio = abs_diff / (atol + rtol * std::abs(b[i]));
    if (ratio > worst) {
      worst = ratio;
      worst_i = i;
    }
  }
  ABSL_LOG(INFO) << what << ": " << a.size()
                 << " values, max_abs_diff=" << max_abs << ", worst at "
                 << worst_i << " (got " << a[worst_i] << ", expected "
                 << b[worst_i] << ")";
  return worst;
}

template <class Backend>
class Qwen3_5GraphTest : public ::testing::Test {};
TYPED_TEST_SUITE_P(Qwen3_5GraphTest);

using ::litert::tensor::examples::LazyTensorMapping;

// Per-layer state produced by a run: keys/values for full_attention layers
// ([num_key_value_heads, seq_len, head_dim] of the run's tokens), conv and
// recurrent states for linear_attention layers.
struct LayerState {
  std::vector<float> key;
  std::vector<float> value;
  std::vector<float> conv_state;
  std::vector<float> recurrent_state;
};

struct PrefillResult {
  std::vector<float> logits;  // [seq_len, vocab]
  std::vector<LayerState> layers;
};

inline PrefillResult ToPrefillResult(const Config& config,
                                     std::vector<std::vector<float>> results) {
  PrefillResult result;
  result.logits = std::move(results[0]);
  result.layers.resize(config.num_hidden_layers);
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    LayerState& state = result.layers[l];
    if (config.GetLayerType(l) == LayerType::kFullAttention) {
      state.key = std::move(results[1 + 2 * l]);
      state.value = std::move(results[2 + 2 * l]);
    } else {
      state.conv_state = std::move(results[1 + 2 * l]);
      state.recurrent_state = std::move(results[2 + 2 * l]);
    }
  }
  return result;
}

// Runs one prefill of `embedded` ([1, seq_len, hidden]) from the start of a
// sequence (no caches, zero states).
template <class Backend>
absl::StatusOr<PrefillResult> RunPrefill(const TestModel& model,
                                         const std::vector<float>& embedded,
                                         int seq_len) {
  using Tag = typename Backend::Tag;
  const Config& config = model.config;

  LazyTensorMapping weights(ToGraphConvention(CreateWeights(model)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardGraph<Tag> graph,
      BuildForwardGraph<Tag>(config, weights, seq_len, /*cache_len=*/0));

  const std::vector<float> mask = CausalMask(seq_len, seq_len);
  std::vector<float> cos, sin;
  RopeTables(/*start_pos=*/0, seq_len, config.RotaryDim(), config.rope_theta,
             cos, sin);
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::vector<std::vector<float>> results,
      Backend::RunAll({{graph.inputs.embedded_input, embedded},
                       {graph.inputs.attention_mask, mask},
                       {graph.inputs.rope_cos, cos},
                       {graph.inputs.rope_sin, sin}},
                      graph.output_handles));
  return ToPrefillResult(config, std::move(results));
}

// Runs one decode step for the token embedded in `embedded` ([1, 1, hidden])
// at position `cache_len`, continuing from the per-layer state of a previous
// run of `cache_len` tokens.
template <class Backend>
absl::StatusOr<std::vector<float>> RunDecodeStep(
    const TestModel& model, const std::vector<float>& embedded, int cache_len,
    const std::vector<LayerState>& previous) {
  using Tag = typename Backend::Tag;
  const Config& config = model.config;
  const int kv_len = cache_len + 1;

  LazyTensorMapping weights(ToGraphConvention(CreateWeights(model)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardGraph<Tag> graph,
      BuildForwardGraph<Tag>(config, weights, /*seq_len=*/1, cache_len));

  const std::vector<float> mask = CausalMask(/*q_len=*/1, kv_len);
  std::vector<float> cos, sin;
  RopeTables(/*start_pos=*/cache_len, /*seq_len=*/1, config.RotaryDim(),
             config.rope_theta, cos, sin);
  std::vector<FedInput> fed = {{graph.inputs.embedded_input, embedded},
                               {graph.inputs.attention_mask, mask},
                               {graph.inputs.rope_cos, cos},
                               {graph.inputs.rope_sin, sin}};
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    if (config.GetLayerType(l) == LayerType::kFullAttention) {
      fed.push_back({graph.inputs.key_caches[l], previous[l].key});
      fed.push_back({graph.inputs.value_caches[l], previous[l].value});
    } else {
      fed.push_back({graph.inputs.conv_states[l], previous[l].conv_state});
      fed.push_back(
          {graph.inputs.recurrent_states[l], previous[l].recurrent_state});
    }
  }
  return Backend::Run(fed, graph.outputs.logits);
}

// Logits of `transformers.Qwen3_5ForCausalLM` (eager attention, fp32) for
// TinyAttentionModel(); produced by reference/attention_reference.py
// (transformers 5.16.1, torch 2.15.0a0).
//
// Input A: EmbeddedInput(tiny, 3).
inline constexpr float kExpectedLogitsA[] = {
    0.106468f,  0.259997f,  -0.219403f, -0.027266f, -0.317129f, -0.242151f,
    0.335739f,  -0.170768f, -0.247137f, 0.421559f,  0.316763f,  -0.280080f,
    -0.296187f, -0.386093f, 0.006462f,  -0.134375f, 0.001865f,  0.343359f,
    0.370437f,  -0.380309f, 0.052704f,  -0.123121f, 0.000908f,  -0.540663f,
    0.419635f,  0.052153f,  -0.172959f, -0.252272f, 0.134043f,  -0.367351f};
// Input B: A with the third token embedding shifted by +1.
inline constexpr float kExpectedLogitsB[] = {
    0.106468f,  0.259997f,  -0.219403f, -0.027266f, -0.317129f, -0.242151f,
    0.335739f,  -0.170768f, -0.247137f, 0.421559f,  0.316763f,  -0.280080f,
    -0.296187f, -0.386093f, 0.006462f,  -0.134375f, 0.001865f,  0.343359f,
    0.370437f,  -0.380309f, 0.677591f,  0.149340f,  -0.734786f, 0.510639f,
    0.253939f,  0.252223f,  1.126393f,  0.724654f,  -0.677473f, 0.104939f};
// Input: EmbeddedInput(tiny, 4); its first three tokens are input A.
inline constexpr float kExpectedLogits4Tokens[] = {
    0.106468f,  0.259997f,  -0.219402f, -0.027266f, -0.317129f, -0.242151f,
    0.335739f,  -0.170768f, -0.247137f, 0.421559f,  0.316763f,  -0.280080f,
    -0.296187f, -0.386093f, 0.006462f,  -0.134375f, 0.001865f,  0.343359f,
    0.370437f,  -0.380309f, 0.052704f,  -0.123121f, 0.000908f,  -0.540663f,
    0.419635f,  0.052153f,  -0.172959f, -0.252272f, 0.134043f,  -0.367351f,
    -0.258165f, 0.608073f,  -0.215521f, -0.280934f, -0.189091f, -0.224218f,
    -0.315168f, -0.199798f, 0.171010f,  0.302837f};
// TinyHybridModel() ([linear_attention, full_attention]), 4 tokens of
// EmbeddedInput(). HF runs the chunked delta rule for this prefill.
inline std::vector<float> ExpectedHybridLogits4Tokens() {
  return {-1.016930f, -0.097022f, 0.240622f,  -0.089472f, 0.730618f,
          -0.170782f, 0.341110f,  -0.233013f, -0.178272f, -0.313942f,
          -0.662448f, 0.024075f,  0.408309f,  0.421802f,  0.473507f,
          0.082464f,  -0.192929f, 0.839000f,  -0.358144f, 0.118790f,
          -0.035440f, 0.398069f,  0.205038f,  0.210612f,  0.175012f,
          0.304301f,  -1.014571f, 0.336100f,  -0.259427f, -0.056801f,
          -0.671516f, -0.039002f, 0.500862f,  0.074967f,  0.229262f,
          -0.443092f, -0.199799f, 0.086534f,  -0.079172f, -0.504973f};
}
// Tiny27BRegimeHybridModel() (untied lm_head, 6:1 GQA, 1:3 GDN value heads),
// 4 tokens of EmbeddedInput().
inline std::vector<float> Expected27BRegimeHybridLogits4Tokens() {
  return {
      0.094983f,  -0.158523f, 0.009168f,  -0.111028f, -0.124526f, 0.740152f,
      0.824693f,  0.056637f,  0.557537f,  -0.219688f, -0.189260f, 0.461258f,
      0.327509f,  0.440900f,  0.132737f,  -0.299325f, -0.163479f, 0.706946f,
      -0.151785f, -0.871547f, -0.653378f, 0.860992f,  0.344045f,  -0.023278f,
      -1.038473f, -0.286831f, -0.320468f, -0.249865f, -0.001844f, -0.140335f,
      0.371605f,  0.103312f,  -0.069072f, 0.262699f,  -0.083499f, -0.367590f,
      0.066787f,  0.220722f,  0.065962f,  0.372138f,  0.166681f,  -0.167392f,
      -0.229714f, -0.380472f, 0.328270f,  0.274317f,  0.202693f,  0.983534f};
}

// prefill(T-1) + decode(1 token from the carried state) must reproduce the
// last row of prefill(T): exercises the KV-cache concatenation path, the
// Gated DeltaNet conv/recurrent state handoff, the per-position RoPE tables
// and the multi-output readback on each backend.
template <class Backend>
void ExpectDecodeStepMatchesPrefill(const TestModel& model, float atol,
                                    float rtol, int total_tokens = 4) {
  using ::testing::SizeIs;
  SCOPED_TRACE(absl::StrCat(model.name, " total_tokens=", total_tokens));
  const int hidden = model.config.hidden_size;
  const int vocab = model.config.vocab_size;
  const std::vector<float> embedded = EmbeddedInput(model, total_tokens);

  ASSERT_OK_AND_ASSIGN(PrefillResult full,
                       RunPrefill<Backend>(model, embedded, total_tokens));
  const std::vector<float> prefix(
      embedded.begin(), embedded.begin() + (total_tokens - 1) * hidden);
  ASSERT_OK_AND_ASSIGN(PrefillResult partial,
                       RunPrefill<Backend>(model, prefix, total_tokens - 1));
  const std::vector<float> last_token(
      embedded.begin() + (total_tokens - 1) * hidden, embedded.end());
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> decoded,
      RunDecodeStep<Backend>(model, last_token, total_tokens - 1,
                             partial.layers));

  ASSERT_THAT(decoded, SizeIs(vocab));
  const std::vector<float> expected(
      full.logits.begin() + (total_tokens - 1) * vocab, full.logits.end());
  EXPECT_LE(MaxNormalizedDiff("decode step vs prefill last row", decoded,
                              expected, atol, rtol),
            1.0f);
  // The earlier rows do not depend on the extra token either.
  const std::vector<float> full_prefix(
      full.logits.begin(), full.logits.begin() + (total_tokens - 1) * vocab);
  EXPECT_LE(MaxNormalizedDiff("prefill(T-1) vs prefill(T) rows", partial.logits,
                              full_prefix, atol, rtol),
            1.0f);
}

TYPED_TEST_P(Qwen3_5GraphTest, TinyPrefillMatchesHuggingFace) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  using ::testing::SizeIs;
  const TestModel model = TinyAttentionModel();
  constexpr int kSeqLen = 3;
  ASSERT_OK_AND_ASSIGN(
      PrefillResult result,
      RunPrefill<TypeParam>(model, EmbeddedInput(model, kSeqLen), kSeqLen));
  ASSERT_THAT(result.logits, SizeIs(kSeqLen * model.config.vocab_size));
  EXPECT_THAT(result.logits, Pointwise(FloatNear(1e-4f), kExpectedLogitsA));
}

// With a causal mask, the logits of a position must not depend on later
// tokens: changing the last token leaves the earlier rows untouched.
TYPED_TEST_P(Qwen3_5GraphTest, CausalMaskPreventsFutureLeakage) {
  using ::testing::FloatNear;
  using ::testing::Not;
  using ::testing::Pointwise;
  const TestModel model = TinyAttentionModel();
  constexpr int kSeqLen = 3;
  const int row = model.config.hidden_size;
  const std::vector<float> embedded_a = EmbeddedInput(model, kSeqLen);
  std::vector<float> embedded_b = embedded_a;
  for (int i = 0; i < row; ++i) embedded_b[2 * row + i] += 1.0f;

  ASSERT_OK_AND_ASSIGN(PrefillResult a,
                       RunPrefill<TypeParam>(model, embedded_a, kSeqLen));
  ASSERT_OK_AND_ASSIGN(PrefillResult b,
                       RunPrefill<TypeParam>(model, embedded_b, kSeqLen));
  EXPECT_THAT(b.logits, Pointwise(FloatNear(1e-4f), kExpectedLogitsB));

  const int vocab = model.config.vocab_size;
  const std::vector<float> first_two_a(a.logits.begin(),
                                       a.logits.begin() + 2 * vocab);
  const std::vector<float> first_two_b(b.logits.begin(),
                                       b.logits.begin() + 2 * vocab);
  EXPECT_THAT(first_two_b, Pointwise(FloatNear(1e-5f), first_two_a));
  const std::vector<float> last_a(a.logits.begin() + 2 * vocab, a.logits.end());
  const std::vector<float> last_b(b.logits.begin() + 2 * vocab, b.logits.end());
  EXPECT_THAT(last_b, Not(Pointwise(FloatNear(1e-5f), last_a)));
}

TYPED_TEST_P(Qwen3_5GraphTest, TinyFourTokenPrefillMatchesHuggingFace) {
  using ::testing::FloatNear;
  using ::testing::Pointwise;
  using ::testing::SizeIs;
  const TestModel model = TinyAttentionModel();
  constexpr int kSeqLen = 4;
  ASSERT_OK_AND_ASSIGN(
      PrefillResult result,
      RunPrefill<TypeParam>(model, EmbeddedInput(model, kSeqLen), kSeqLen));
  ASSERT_THAT(result.logits, SizeIs(kSeqLen * model.config.vocab_size));
  EXPECT_THAT(result.logits,
              Pointwise(FloatNear(1e-4f), kExpectedLogits4Tokens));
  // The LCG input stream is a prefix: rows 0-2 are input A's rows.
  const std::vector<float> first_three(
      result.logits.begin(),
      result.logits.begin() + 3 * model.config.vocab_size);
  EXPECT_THAT(first_three, Pointwise(FloatNear(1e-4f), kExpectedLogitsA));
}

// Qwen3.5-0.8B attention sizes (hidden 1024, 8/2 heads, head_dim 256, partial
// RoPE 64/256, intermediate 3584) against the HF golden in testdata/.
TYPED_TEST_P(Qwen3_5GraphTest, RealSizePrefillMatchesHuggingFace) {
  using ::testing::SizeIs;
  const TestModel model = RealSizeAttentionModel();
  constexpr int kSeqLen = 4;
  const std::vector<float> expected =
      ReadGolden("real_size_attention_logits.txt");
  ASSERT_THAT(expected, SizeIs(kSeqLen * model.config.vocab_size));

  ASSERT_OK_AND_ASSIGN(
      PrefillResult result,
      RunPrefill<TypeParam>(model, EmbeddedInput(model, kSeqLen), kSeqLen));
  ASSERT_THAT(result.logits, SizeIs(expected.size()));
  // 1024/3584-wide fp32 reductions: allow summation-order differences
  // (observed: 5e-6 on XNNPACK, 3e-6 on ML Drift).
  EXPECT_LE(MaxNormalizedDiff("real-size logits vs HF", result.logits, expected,
                              /*atol=*/1e-4f, /*rtol=*/1e-4f),
            1.0f);
}

// Gated DeltaNet + attention, tiny sizes, against the HF golden (HF computes
// the prefill with the chunked delta rule; the graph unrolls the recurrence).
TYPED_TEST_P(Qwen3_5GraphTest, TinyHybridPrefillMatchesHuggingFace) {
  using ::testing::SizeIs;
  const TestModel model = TinyHybridModel();
  constexpr int kSeqLen = 4;
  ASSERT_OK_AND_ASSIGN(
      PrefillResult result,
      RunPrefill<TypeParam>(model, EmbeddedInput(model, kSeqLen), kSeqLen));
  ASSERT_THAT(result.logits, SizeIs(kSeqLen * model.config.vocab_size));
  EXPECT_LE(MaxNormalizedDiff("tiny hybrid logits vs HF", result.logits,
                              ExpectedHybridLogits4Tokens(), /*atol=*/1e-4f,
                              /*rtol=*/1e-4f),
            1.0f);
}

// Qwen3.5-27B regime (untied lm_head, 6:1 GQA, 1:3 Gated DeltaNet head
// broadcast) against the HF golden.
TYPED_TEST_P(Qwen3_5GraphTest, Tiny27BRegimeHybridPrefillMatchesHuggingFace) {
  using ::testing::SizeIs;
  const TestModel model = Tiny27BRegimeHybridModel();
  constexpr int kSeqLen = 4;
  ASSERT_OK_AND_ASSIGN(
      PrefillResult result,
      RunPrefill<TypeParam>(model, EmbeddedInput(model, kSeqLen), kSeqLen));
  ASSERT_THAT(result.logits, SizeIs(kSeqLen * model.config.vocab_size));
  EXPECT_LE(
      MaxNormalizedDiff("tiny 27b-regime hybrid logits vs HF", result.logits,
                        Expected27BRegimeHybridLogits4Tokens(),
                        /*atol=*/1e-4f, /*rtol=*/1e-4f),
      1.0f);
}

// Gated DeltaNet at the Qwen3.5-0.8B sizes (conv_dim 6144, 16 heads x 128,
// state [1, 16, 128, 128]) + attention, against the HF golden in testdata/.
TYPED_TEST_P(Qwen3_5GraphTest, RealSizeHybridPrefillMatchesHuggingFace) {
  using ::testing::SizeIs;
  const TestModel model = RealSizeHybridModel();
  constexpr int kSeqLen = 4;
  const std::vector<float> expected = ReadGolden("real_size_hybrid_logits.txt");
  ASSERT_THAT(expected, SizeIs(kSeqLen * model.config.vocab_size));

  ASSERT_OK_AND_ASSIGN(
      PrefillResult result,
      RunPrefill<TypeParam>(model, EmbeddedInput(model, kSeqLen), kSeqLen));
  ASSERT_THAT(result.logits, SizeIs(expected.size()));
  EXPECT_LE(MaxNormalizedDiff("real-size hybrid logits vs HF", result.logits,
                              expected, /*atol=*/1e-4f, /*rtol=*/1e-4f),
            1.0f);
}

TYPED_TEST_P(Qwen3_5GraphTest, TinyDecodeStepMatchesPrefill) {
  ExpectDecodeStepMatchesPrefill<TypeParam>(TinyAttentionModel(),
                                            /*atol=*/1e-5f, /*rtol=*/1e-5f);
}

TYPED_TEST_P(Qwen3_5GraphTest, RealSizeDecodeStepMatchesPrefill) {
  ExpectDecodeStepMatchesPrefill<TypeParam>(RealSizeAttentionModel(),
                                            /*atol=*/1e-4f, /*rtol=*/1e-4f);
}

TYPED_TEST_P(Qwen3_5GraphTest, TinyHybridDecodeStepMatchesPrefill) {
  ExpectDecodeStepMatchesPrefill<TypeParam>(TinyHybridModel(), /*atol=*/1e-5f,
                                            /*rtol=*/1e-5f);
  // Partial convolution state fills (prefill_len < linear_conv_kernel_dim = 4,
  // e.g. prefill(1)+decode(1)==prefill(2) & prefill(2)+decode(1)==prefill(3)).
  ExpectDecodeStepMatchesPrefill<TypeParam>(TinyHybridModel(), /*atol=*/1e-5f,
                                            /*rtol=*/1e-5f, /*total_tokens=*/2);
  ExpectDecodeStepMatchesPrefill<TypeParam>(TinyHybridModel(), /*atol=*/1e-5f,
                                            /*rtol=*/1e-5f, /*total_tokens=*/3);
  // Gated DeltaNet head broadcast (Hv = 2 * Hk).
  ExpectDecodeStepMatchesPrefill<TypeParam>(TinyGroupedHybridModel(),
                                            /*atol=*/1e-5f, /*rtol=*/1e-5f);
  // Qwen3.5-27B regime (untied lm_head, 6:1 GQA, Hv = 3 * Hk).
  ExpectDecodeStepMatchesPrefill<TypeParam>(Tiny27BRegimeHybridModel(),
                                            /*atol=*/1e-5f, /*rtol=*/1e-5f);
}

TYPED_TEST_P(Qwen3_5GraphTest, RealSizeHybridDecodeStepMatchesPrefill) {
  ExpectDecodeStepMatchesPrefill<TypeParam>(RealSizeHybridModel(),
                                            /*atol=*/1e-4f, /*rtol=*/1e-4f);
}

// A prefill longer than the unrolled recurrence supports is rejected at graph
// construction, naming the layer and the missing chunked form.
TYPED_TEST_P(Qwen3_5GraphTest, LongPrefillReportsTheChunkedDeltaRuleGap) {
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::HasSubstr;
  using Tag = typename TypeParam::Tag;

  const TestModel model = TinyHybridModel();
  const int seq_len = kMaxRecurrentPrefillTokens + 1;
  Qwen3_5Inputs<Tag> inputs;
  inputs.embedded_input.Set({.name = "embedded_input",
                             .type = Type::kFP32,
                             .shape = {1, seq_len, model.config.hidden_size}});
  inputs.attention_mask.Set({.name = "attention_mask",
                             .type = Type::kFP32,
                             .shape = {1, 1, seq_len, seq_len}});
  inputs.rope_cos.Set({.name = "rope_cos",
                       .type = Type::kFP32,
                       .shape = {1, 1, seq_len, model.config.RotaryDim()}});
  inputs.rope_sin.Set({.name = "rope_sin",
                       .type = Type::kFP32,
                       .shape = {1, 1, seq_len, model.config.RotaryDim()}});
  LazyTensorMapping weights(ToGraphConvention(CreateWeights(model)));

  EXPECT_THAT(BuildQwen3_5Graph(inputs, weights, model.config).status(),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("layer 0"), HasSubstr("Gated DeltaNet"),
                             HasSubstr("chunked delta rule"))));
}

REGISTER_TYPED_TEST_SUITE_P(
    Qwen3_5GraphTest, TinyPrefillMatchesHuggingFace,
    CausalMaskPreventsFutureLeakage, TinyFourTokenPrefillMatchesHuggingFace,
    RealSizePrefillMatchesHuggingFace, TinyHybridPrefillMatchesHuggingFace,
    Tiny27BRegimeHybridPrefillMatchesHuggingFace,
    RealSizeHybridPrefillMatchesHuggingFace, TinyDecodeStepMatchesPrefill,
    RealSizeDecodeStepMatchesPrefill, TinyHybridDecodeStepMatchesPrefill,
    RealSizeHybridDecodeStepMatchesPrefill,
    LongPrefillReportsTheChunkedDeltaRuleGap);

}  // namespace graph_test_internal
}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_GRAPH_TEST_SUITE_H_
