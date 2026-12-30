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

// GPU (ML Drift / OpenCL) runtime tests of a decoder mixing local
// sliding-window and global attention layers through the local attention
// inputs of `DecoderLayout` (`testing/local_global_test_model.h`) on
// `MlDriftRuntimeBackend`: the host-built local masks and RoPE tables are
// uploaded every pass, and decode steps over the GPU-resident (ring-buffer)
// KV caches reproduce a full prefill and the XNNPACK logits.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/sampler.h"
#include "tensor/models/common/testing/local_global_test_model.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep
#if !defined(__APPLE__)
#include <sys/stat.h>
#include <unistd.h>

#include <array>

#include "absl/algorithm/container.h"  // from @com_google_absl
#else
#include <algorithm>
#endif

namespace litert::tensor::models::common::testing {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::Optional;
using ::testing::Pointwise;
using Runtime = TextDecoderRuntime<LocalGlobalTestTraits>;
using MlDriftBackend = MlDriftRuntimeBackend<LocalGlobalTestTraits>;

TEST(LocalGlobalAttentionMlDriftTest, ReportsPassesWithoutAdvancingDecode) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const LocalGlobalTestConfig config;
  ASSERT_OK_AND_ASSIGN(
      auto runtime,
      Runtime::CreateSynthetic(
          config, {.max_seq_len = 8, .enable_performance_reporting = true},
          std::make_unique<MlDriftBackend>()));
  ASSERT_OK(runtime->Prefill({1, 4}).status());
  ASSERT_OK(runtime->Decode(2).status());
  const auto reports = runtime->PerformancePasses();
  ASSERT_EQ(reports.size(), 2);
  EXPECT_EQ(reports[0].phase, PassPerformanceReport::Phase::kPrefill);
  EXPECT_EQ(reports[1].phase, PassPerformanceReport::Phase::kDecode);
  EXPECT_THAT(reports[0].json, ::testing::HasSubstr(R"("sdpa":{)"));
  EXPECT_THAT(reports[1].json, ::testing::HasSubstr(R"("decode_)"));
  EXPECT_THAT(reports[1].json, ::testing::HasSubstr(R"("execution":null)"));
  EXPECT_EQ(runtime->position(), 3);
  ASSERT_OK_AND_ASSIGN(const auto next, runtime->Decode(7));
  ASSERT_OK_AND_ASSIGN(const auto full, runtime->Prefill({1, 4, 2, 7}));
  EXPECT_THAT(next, Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(full).last(
                                                    config.vocab_size)));
}

TEST(LocalGlobalAttentionMlDriftTest, DecodePastTheLocalWindowMatchesPrefill) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const LocalGlobalTestConfig config;  // Local KV caches of 2 tokens.
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 4, 2, 7, 3, 5, 6};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> runtime,
      Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                               std::make_unique<MlDriftBackend>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill(tokens));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> cpu_runtime,
      Runtime::CreateSynthetic(
          config, {.max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend<LocalGlobalTestTraits>>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_full_logits,
                       cpu_runtime->Prefill(tokens));
  EXPECT_THAT(full_logits, Pointwise(FloatNear(1e-4f), cpu_full_logits));

  // One token at a time from position 2: every step wraps the local ring
  // buffer on the GPU and drops a token out of the local window.
  ASSERT_OK_AND_ASSIGN(std::vector<float> logits,
                       runtime->Prefill(absl::MakeConstSpan(tokens).first(2)));
  for (size_t i = 2; i < tokens.size(); ++i) {
    ASSERT_OK_AND_ASSIGN(logits, runtime->Decode(tokens[i]));
    EXPECT_THAT(
        logits,
        Pointwise(FloatNear(1e-4f),
                  absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab)))
        << "position " << i;
  }
}

struct SpareSlotLocalGlobalTraits : LocalGlobalTestTraits {
  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout = LocalGlobalTestTraits::Layout(c);
    for (LayerStateSpec& spec : layout.layers) {
      if (spec.IsKvCache() && spec.sliding_window > 0) {
        spec.ring_buffer_spare_slot = true;
      }
    }
    return layout;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(c), seq_len, cache_len, [&](const DecoderInputs<Tag>& in) {
          return BuildLocalGlobalTestGraph(in, weights, c);
        });
  }
};

TEST(LocalGlobalAttentionMlDriftTest,
     PipelinedDecodeGreedyAndSampledMatchSequential) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using SpareRuntime = TextDecoderRuntime<SpareSlotLocalGlobalTraits>;
  using SpareBackend = MlDriftRuntimeBackend<SpareSlotLocalGlobalTraits>;
  const LocalGlobalTestConfig config;
  const std::vector<int> prompt = {1, 4};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SpareRuntime> rt,
      SpareRuntime::CreateSynthetic(config, {.max_seq_len = 12},
                                    std::make_unique<SpareBackend>()));

  // Compare pipelined `DecodeGreedy` against sequential `DecodeNextToken`.
  ASSERT_OK_AND_ASSIGN(const int first_seq, rt->PrefillNextToken(prompt));
  std::vector<int> seq_greedy;
  int tok = first_seq;
  for (int i = 0; i < 5; ++i) {
    ASSERT_OK_AND_ASSIGN(tok, rt->DecodeNextToken(tok));
    seq_greedy.push_back(tok);
  }

  ASSERT_OK_AND_ASSIGN(const int first_pipe, rt->PrefillNextToken(prompt));
  ASSERT_EQ(first_pipe, first_seq);
  ASSERT_OK_AND_ASSIGN(const std::vector<int> pipe_greedy,
                       rt->DecodeGreedy(first_pipe, 5));
  EXPECT_EQ(pipe_greedy, seq_greedy);
#if !defined(__APPLE__)
  EXPECT_TRUE(rt->last_decode_pipelined());
#endif

  // Compare pipelined `DecodeSampled` (top-k) against sequential `Decode`.
  const SamplingOptions opts{.temperature = 0.8f, .top_k = 4, .seed = 19};
  Sampler seq_sampler(opts);
  ASSERT_OK_AND_ASSIGN(const int first_samp, rt->PrefillNextToken(prompt));
  std::vector<int> seq_sampled;
  tok = first_samp;
  for (int i = 0; i < 5; ++i) {
    ASSERT_OK_AND_ASSIGN(const std::vector<float> logits, rt->Decode(tok));
    tok = seq_sampler.Sample(logits);
    seq_sampled.push_back(tok);
  }

  Sampler pipe_sampler(opts);
  ASSERT_OK_AND_ASSIGN(const int first_samp_pipe, rt->PrefillNextToken(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> pipe_sampled,
                       rt->DecodeSampled(first_samp_pipe, 5, pipe_sampler));
  EXPECT_EQ(pipe_sampled, seq_sampled);
#if !defined(__APPLE__)
  EXPECT_TRUE(rt->last_decode_pipelined());
#endif
}

#if !defined(__APPLE__)
TEST(LocalGlobalAttentionMlDriftTest, OpenClGpuTopKMatchesPartialSort) {
  // OpenCL-only: skip when OpenCL is unavailable, even if WebGPU is selected.
  if (absl::Status s = internal::CheckMlDriftAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  std::shared_ptr<MlDriftDeviceState> state =
      internal::CreateMlDriftDeviceState(MlDriftBackendOptions{});

  struct Case {
    int channels;
    int k;
    bool fp16;
  };
  for (const Case& tc : {
           Case{.channels = 13, .k = 1, .fp16 = false},
           Case{.channels = 13, .k = 5, .fp16 = false},
           Case{.channels = 13, .k = 5, .fp16 = true},
           Case{.channels = 2501, .k = 1, .fp16 = false},
           Case{.channels = 2501, .k = 256, .fp16 = false},
           Case{.channels = 2501, .k = 256, .fp16 = true},
       }) {
    std::mt19937 rng(tc.channels * 31 + tc.k + (tc.fp16 ? 7 : 0));
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    std::vector<float> logits(tc.channels);
    for (float& v : logits) {
      // Quarter-step values ensure exact FP16 representation and ties.
      v = std::round(dist(rng) * 4.0f) / 4.0f;
    }
    // Inject explicit ties and NaNs (ranked last).
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    logits[tc.channels - 1] = std::numeric_limits<float>::quiet_NaN();
    logits[2] = 12.5f;
    logits[tc.channels / 2] = 12.5f;

    std::vector<float> gpu_vals;
    std::vector<int> gpu_toks;
    const absl::Status s = internal::RunGpuTopKForTesting(
        state.get(), logits, tc.k, tc.fp16, &gpu_vals, &gpu_toks);
    if (tc.fp16 && absl::IsFailedPrecondition(s)) continue;
    ASSERT_OK(s) << "channels=" << tc.channels << " k=" << tc.k
                 << " fp16=" << tc.fp16;

    std::vector<int> order(tc.channels);
    absl::c_iota(order, 0);
    absl::c_stable_sort(order, [&](int a, int b) {
      const float va = logits[a];
      const float vb = logits[b];
      if (std::isnan(va)) return false;
      if (std::isnan(vb)) return true;
      return va > vb;
    });
    order.resize(tc.k);
    std::vector<float> expected_vals;
    expected_vals.reserve(tc.k);
    for (const int tok : order) expected_vals.push_back(logits[tok]);

    EXPECT_EQ(gpu_toks, order)
        << "channels=" << tc.channels << " k=" << tc.k << " fp16=" << tc.fp16;
    EXPECT_THAT(gpu_vals, Pointwise(FloatNear(1e-3f), expected_vals))
        << "channels=" << tc.channels << " k=" << tc.k << " fp16=" << tc.fp16;
  }
}
#endif  // !defined(__APPLE__)

TEST(LocalGlobalAttentionMlDriftTest,
     PersistentWeightCachePersistsAcrossRunsAndAbortsCleanly) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const LocalGlobalTestConfig config;
  const std::string cache_path =
      testing::JoinPath(::testing::TempDir(), "local_global_weights.cache");

  // First run compiles prefill + decode passes, writing the persistent cache.
  MlDriftBackendOptions opts;
  opts.weight_cache_path = cache_path;
  opts.weight_cache_model_token = "local_global_test_v1";
  std::vector<float> prefill_logits1;
  std::vector<float> decode_logits1;
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Runtime> rt1,
        Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                 std::make_unique<MlDriftBackend>(opts)));
    ASSERT_OK_AND_ASSIGN(prefill_logits1, rt1->Prefill({1, 2}));
    ASSERT_OK_AND_ASSIGN(decode_logits1, rt1->Decode(3));
  }
  {
    std::ifstream in(cache_path, std::ios::binary | std::ios::ate);
    ASSERT_TRUE(in.good());
    EXPECT_GT(in.tellg(), 0);
  }

  // Second run loads from the persistent cache and reproduces the logits.
  {
    auto backend2 = std::make_unique<MlDriftBackend>(opts);
    const MlDriftBackend* raw_backend2 = backend2.get();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> rt2,
                         Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                  std::move(backend2)));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> prefill_logits2,
                         rt2->Prefill({1, 2}));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits2,
                         rt2->Decode(3));
    EXPECT_THAT(prefill_logits2, Pointwise(FloatNear(1e-5f), prefill_logits1));
    EXPECT_THAT(decode_logits2, Pointwise(FloatNear(1e-5f), decode_logits1));
    EXPECT_GT(raw_backend2->weights_cache_look_up_hits(), 0);
  }

  // Failed compile triggers `AbortWeightCache()` without publishing a file.
  const std::string abort_path =
      testing::JoinPath(::testing::TempDir(), "aborted_weights.cache");
  MlDriftBackendOptions abort_opts;
  abort_opts.weight_cache_path = abort_path;
  abort_opts.weight_cache_model_token = "abort_test";
  ForwardGraph<MlDriftMixinTag> invalid_graph;
  invalid_graph.seq_len = 2;
  invalid_graph.cache_len = 0;
  // Trigger early error (`has_kv_writes` without bound decode pass).
  invalid_graph.kv_write_pos = TensorHandle(TensorInit{
      .name = "kv_write_pos",
      .type = Type::kI32,
      .shape = {1, 1, 1, 4},
      .buffer = std::vector<int32_t>{0, 0, 0, 0},
  });
  // Abort on the GPU API that `MlDriftBackend` selected above.
  if (internal::UseMlDriftWebGpu(abort_opts)) {
    std::shared_ptr<MlDriftWebGpuDeviceState> state =
        internal::CreateMlDriftWebGpuDeviceState(abort_opts);
    EXPECT_THAT(internal::CompileMlDriftWebGpuLayoutPass(
                    LocalGlobalTestTraits::Layout(config),
                    std::move(invalid_graph), state),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  } else {
    std::shared_ptr<MlDriftDeviceState> state =
        internal::CreateMlDriftDeviceState(abort_opts);
    EXPECT_THAT(internal::CompileMlDriftLayoutPass(
                    LocalGlobalTestTraits::Layout(config),
                    std::move(invalid_graph), state),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // The cache only renames its temporary file over `abort_path` when it
  // finishes: an aborted one leaves no file there.
  EXPECT_FALSE(std::ifstream(abort_path).good());
}
#if !defined(__APPLE__)
TEST(LocalGlobalAttentionMlDriftTest,
     ProgramCacheIgnoresSymlinkAndReplacesAtomically) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const std::string target_path =
      testing::JoinPath(::testing::TempDir(), "program_cache_target.bin");
  const std::string cache_path =
      testing::JoinPath(::testing::TempDir(), "program_cache_symlink.bin");
  (void)unlink(cache_path.c_str());
  {
    std::ofstream out(target_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.good());
    out << "sentinel";
  }
  ASSERT_EQ(symlink(target_path.c_str(), cache_path.c_str()), 0);

  MlDriftBackendOptions opts;
  opts.program_cache_path = cache_path;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic(LocalGlobalTestConfig{}, {.max_seq_len = 8},
                               std::make_unique<MlDriftBackend>(opts)));
  ASSERT_OK(rt->Prefill({1, 2}).status());

  std::ifstream target_in(target_path, std::ios::binary);
  ASSERT_TRUE(target_in.good());
  std::string target_contents;
  std::getline(target_in, target_contents);
  EXPECT_EQ(target_contents, "sentinel");

  struct stat st{};
  ASSERT_EQ(lstat(cache_path.c_str(), &st), 0);
  // OpenCL rejects pre-existing symlinks and leaves them intact; WebGPU still
  // replaces the symlink atomically.
  const bool expect_reg = internal::UseMlDriftWebGpu(opts);
  EXPECT_EQ(S_ISLNK(st.st_mode) != 0, !expect_reg);
  EXPECT_EQ(S_ISREG(st.st_mode) != 0, expect_reg);
}
#endif  // !defined(__APPLE__)

// Checks that the on-device argmax of every token (`sample_argmax_only`) and of
// the last token matches the argmax of the logits, for a `vocab_size` model.
void ExpectGpuArgMaxMatchesLogitsArgMax(int vocab_size) {
  LocalGlobalTestConfig config;
  config.vocab_size = vocab_size;
  constexpr int kSeqLen = 4;
  constexpr int kMaxSeqLen = 8;
  const int vocab = config.vocab_size;

  ::litert::tensor::examples::LazyTensorMapping weights =
      LocalGlobalTestTraits::DeclareWeights(config).SyntheticWeights();
  MlDriftBackend backend;
  ASSERT_OK(backend.ResetState(config, kMaxSeqLen));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ForwardPass> pass,
                       backend.Compile(config, weights, kSeqLen, kMaxSeqLen,
                                       /*last_token_logits_only=*/false));

  const DecoderLayout layout = LocalGlobalTestTraits::Layout(config);
  const MaskAndRopeTables tables =
      MakeMaskAndRopeTables(layout, /*start_pos=*/0, kSeqLen, kMaxSeqLen);
  const std::vector<float> embedded =
      SyntheticRandom(static_cast<int64_t>(kSeqLen) * config.hidden_size,
                      /*seed=*/9, 0.25f);

  ForwardInputs inputs;
  inputs.embedded_input = embedded;
  inputs.attention_mask = tables.attention_mask;
  inputs.rope_cos = tables.rope_cos;
  inputs.rope_sin = tables.rope_sin;
  inputs.local_attention_mask = tables.local_attention_mask;
  inputs.local_rope_cos = tables.local_rope_cos;
  inputs.local_rope_sin = tables.local_rope_sin;
  inputs.start_pos = 0;

  inputs.last_token_logits_only = false;
  inputs.sample_argmax_only = false;
  ASSERT_OK_AND_ASSIGN(const ForwardOutputs logits_out, pass->Run(inputs));
  ASSERT_EQ(logits_out.logits.size(), static_cast<size_t>(kSeqLen) * vocab);
  std::vector<int> expected(kSeqLen);
  for (int t = 0; t < kSeqLen; ++t) {
    expected[t] = ArgMax(
        absl::MakeConstSpan(logits_out.logits).subspan(t * vocab, vocab));
  }

  ASSERT_OK(backend.ResetState(config, kMaxSeqLen));
  inputs.sample_argmax_only = true;
  inputs.last_token_logits_only = false;
  ASSERT_OK_AND_ASSIGN(const ForwardOutputs multi_out, pass->Run(inputs));
  EXPECT_TRUE(multi_out.logits.empty());
  EXPECT_THAT(multi_out.sampled_tokens, ElementsAreArray(expected));
  EXPECT_THAT(multi_out.sampled_token, Optional(expected.back()));

  ASSERT_OK(backend.ResetState(config, kMaxSeqLen));
  inputs.last_token_logits_only = true;
  ASSERT_OK_AND_ASSIGN(const ForwardOutputs last_out, pass->Run(inputs));
  EXPECT_TRUE(last_out.logits.empty());
  EXPECT_TRUE(last_out.sampled_tokens.empty());
  EXPECT_THAT(last_out.sampled_token, Optional(expected.back()));
}

TEST(LocalGlobalAttentionMlDriftTest, MultiTokenGpuArgMaxMatchesLogitsArgMax) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  ExpectGpuArgMaxMatchesLogitsArgMax(LocalGlobalTestConfig().vocab_size);
}

// A vocabulary of at least 16384 entries that isn't a multiple of 4 takes the
// two-stage (per-group partial, then final) ArgMax on Metal.
TEST(LocalGlobalAttentionMlDriftTest,
     LargeVocabMultiTokenGpuArgMaxMatchesLogitsArgMax) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  ExpectGpuArgMaxMatchesLogitsArgMax(/*vocab_size=*/16384 + 5);
}

#if !defined(__APPLE__)
TEST(LocalGlobalAttentionMlDriftTest,
     OpenClTexture2DAndCc4MultiTokenGpuArgMaxMatchesExpected) {
  // OpenCL-only: skip when OpenCL is unavailable, even if WebGPU is selected.
  if (absl::Status s = internal::CheckMlDriftAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  std::shared_ptr<MlDriftDeviceState> state =
      internal::CreateMlDriftDeviceState(MlDriftBackendOptions{});

  constexpr int kRows = 5;
  constexpr int kChannels = 13;  // Not divisible by 4.
  // Row 0: extreme finite negative values (< -1e38f), tie breaks to index 0.
  std::vector<float> logits(static_cast<size_t>(kRows) * kChannels, -3.4e38f);
  // Row 1: tie on peak value at indices 2 and 9 -> picks first index (2).
  logits[1 * kChannels + 2] = 7.5f;
  logits[1 * kChannels + 9] = 7.5f;
  // Row 2: peak in partial trailing slice (channel 12).
  logits[2 * kChannels + 12] = 12.25f;
  // Row 3: negative values, peak in slice 1 (channel 5).
  for (int c = 0; c < kChannels; ++c) {
    logits[3 * kChannels + c] = -10.0f - static_cast<float>(c);
  }
  logits[3 * kChannels + 5] = -1.5f;
  // Row 4: peak in slice 2 (channel 11).
  logits[4 * kChannels + 11] = 3.0f;

  struct LayoutCase {
    bool texture2d;
    bool cc4_layout;
    bool fp16;
  };
  for (const LayoutCase& tc : {
           LayoutCase{.texture2d = false, .cc4_layout = false, .fp16 = false},
           LayoutCase{.texture2d = false, .cc4_layout = true, .fp16 = false},
           LayoutCase{.texture2d = true, .cc4_layout = false, .fp16 = false},
           LayoutCase{.texture2d = true, .cc4_layout = true, .fp16 = false},
           LayoutCase{.texture2d = false, .cc4_layout = false, .fp16 = true},
           LayoutCase{.texture2d = false, .cc4_layout = true, .fp16 = true},
           LayoutCase{.texture2d = true, .cc4_layout = false, .fp16 = true},
           LayoutCase{.texture2d = true, .cc4_layout = true, .fp16 = true},
       }) {
    std::vector<float> case_logits = logits;
    if (tc.fp16) {
      // Avoid out-of-range half overflow on row 0 in the FP16 test case.
      for (int c = 0; c < kChannels; ++c) case_logits[c] = -60000.0f;
    }
    auto multi_or = internal::RunGpuArgMaxForTesting(
        state.get(), case_logits, kRows, kChannels, tc.texture2d, tc.cc4_layout,
        tc.fp16, /*last_token_logits_only=*/false);
    if (tc.fp16 && absl::IsFailedPrecondition(multi_or.status())) {
      continue;
    }
    ASSERT_OK(multi_or.status())
        << "texture2d=" << tc.texture2d << " cc4=" << tc.cc4_layout
        << " fp16=" << tc.fp16;
    EXPECT_THAT(multi_or->sampled_tokens, ElementsAre(0, 2, 12, 5, 11))
        << "texture2d=" << tc.texture2d << " cc4=" << tc.cc4_layout
        << " fp16=" << tc.fp16;
    EXPECT_THAT(multi_or->sampled_token, Optional(11));

    ASSERT_OK_AND_ASSIGN(const ForwardOutputs last_out,
                         internal::RunGpuArgMaxForTesting(
                             state.get(), case_logits, kRows, kChannels,
                             tc.texture2d, tc.cc4_layout, tc.fp16,
                             /*last_token_logits_only=*/true));
    EXPECT_TRUE(last_out.sampled_tokens.empty());
    EXPECT_THAT(last_out.sampled_token, Optional(11));
  }

  // Exercise dynamic reallocation beyond `kDefaultArgMaxRows` (64 rows).
  constexpr int kLargeRows = 70;
  std::vector<float> large_logits(static_cast<size_t>(kLargeRows) * kChannels,
                                  -1.0f);
  std::vector<int> large_expected(kLargeRows);
  for (int r = 0; r < kLargeRows; ++r) {
    const int peak = (r * 5 + 3) % kChannels;
    large_logits[static_cast<size_t>(r) * kChannels + peak] = 4.0f;
    large_expected[r] = peak;
  }
  ASSERT_OK_AND_ASSIGN(
      const ForwardOutputs large_out,
      internal::RunGpuArgMaxForTesting(
          state.get(), large_logits, kLargeRows, kChannels,
          /*texture2d=*/true, /*cc4_layout=*/true, /*fp16=*/false,
          /*last_token_logits_only=*/false));
  EXPECT_THAT(large_out.sampled_tokens, ElementsAreArray(large_expected));
  EXPECT_THAT(large_out.sampled_token, Optional(large_expected.back()));
}

TEST(LocalGlobalAttentionMlDriftTest,
     OpenClCopyGpuTensorFullAndImageBufferColumns) {
  // OpenCL-only: skip when OpenCL is unavailable, even if WebGPU is selected.
  if (absl::Status s = internal::CheckMlDriftAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  std::shared_ptr<MlDriftDeviceState> state =
      internal::CreateMlDriftDeviceState(MlDriftBackendOptions{});

  // `Height() == 1` with `Slices() > 1` (`kBuffer` <-> `kTexture2D`).
  {
    constexpr int kH = 1;
    constexpr int kW = 3;
    constexpr int kC = 8;
    std::vector<float> values(kH * kW * kC);
    absl::c_iota(values, 1.0f);
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> buf_to_img,
        internal::CopyGpuTensorFullForTesting(state.get(), values, kH, kW, kC,
                                              /*src_texture2d=*/false, kH, kW,
                                              kC, /*dst_texture2d=*/true));
    EXPECT_EQ(buf_to_img, values);

    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> img_to_buf,
        internal::CopyGpuTensorFullForTesting(state.get(), values, kH, kW, kC,
                                              /*src_texture2d=*/true, kH, kW,
                                              kC, /*dst_texture2d=*/false));
    EXPECT_EQ(img_to_buf, values);
  }

  // `Slices() == 1` with `Height() > 1` (`kBuffer` <-> `kTexture2D`).
  {
    constexpr int kH = 3;
    constexpr int kW = 2;
    constexpr int kC = 4;
    std::vector<float> values(kH * kW * kC);
    absl::c_iota(values, 10.0f);
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> buf_to_img,
        internal::CopyGpuTensorFullForTesting(state.get(), values, kH, kW, kC,
                                              /*src_texture2d=*/false, kH, kW,
                                              kC, /*dst_texture2d=*/true));
    EXPECT_EQ(buf_to_img, values);

    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> img_to_buf,
        internal::CopyGpuTensorFullForTesting(state.get(), values, kH, kW, kC,
                                              /*src_texture2d=*/true, kH, kW,
                                              kC, /*dst_texture2d=*/false));
    EXPECT_EQ(img_to_buf, values);
  }

  // `Height() > 1` with `Slices() > 1` (`kBuffer` <-> `kTexture2D`).
  {
    constexpr int kH = 2;
    constexpr int kW = 3;
    constexpr int kC = 8;
    std::vector<float> values(kH * kW * kC);
    absl::c_iota(values, 20.0f);
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> buf_to_img,
        internal::CopyGpuTensorFullForTesting(state.get(), values, kH, kW, kC,
                                              /*src_texture2d=*/false, kH, kW,
                                              kC, /*dst_texture2d=*/true));
    EXPECT_EQ(buf_to_img, values);

    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> img_to_buf,
        internal::CopyGpuTensorFullForTesting(state.get(), values, kH, kW, kC,
                                              /*src_texture2d=*/true, kH, kW,
                                              kC, /*dst_texture2d=*/false));
    EXPECT_EQ(img_to_buf, values);
  }

  // Mismatched widths in `CopyGpuTensorFull` fail validation.
  EXPECT_THAT(
      internal::CopyGpuTensorFullForTesting(
          state.get(), {1.0f, 2.0f, 3.0f, 4.0f}, 1, 1, 4, false, 1, 2, 4, true),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // `CopyImageBufferColumns` rejects out-of-range offsets/widths and accepts
  // valid sub-ranges.
  EXPECT_OK(internal::CopyImageBufferColumnsForTesting(
      state.get(), /*image_h=*/2, /*image_w=*/4, /*image_c=*/8,
      /*buffer_h=*/2, /*buffer_w=*/6, /*buffer_c=*/8,
      /*image_to_buffer=*/true, /*image_x=*/1, /*buffer_x=*/2, /*width=*/3));
  for (const auto& [img_x, buf_x, w] : std::vector<std::array<int, 3>>{
           {-1, 0, 1}, {0, -1, 1}, {0, 0, 0}, {2, 0, 3}, {0, 4, 3}}) {
    EXPECT_THAT(internal::CopyImageBufferColumnsForTesting(
                    state.get(), /*image_h=*/2, /*image_w=*/4, /*image_c=*/8,
                    /*buffer_h=*/2, /*buffer_w=*/6, /*buffer_c=*/8,
                    /*image_to_buffer=*/true, img_x, buf_x, w),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(LocalGlobalAttentionMlDriftTest, OpenClUploadFloatInputValidAndMismatch) {
  // OpenCL-only: skip when OpenCL is unavailable, even if WebGPU is selected.
  if (absl::Status s = internal::CheckMlDriftAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  std::shared_ptr<MlDriftDeviceState> state =
      internal::CreateMlDriftDeviceState(MlDriftBackendOptions{});

  struct UploadCase {
    int b;
    int w;
    int c;
    bool fp16;
    bool texture2d;
  };
  for (const UploadCase& tc : {
           UploadCase{
               .b = 1, .w = 1, .c = 4, .fp16 = false, .texture2d = false},
           UploadCase{
               .b = 1, .w = 1, .c = 5, .fp16 = false, .texture2d = false},
           UploadCase{
               .b = 1, .w = 3, .c = 8, .fp16 = false, .texture2d = false},
           UploadCase{
               .b = 1, .w = 3, .c = 5, .fp16 = false, .texture2d = false},
           UploadCase{.b = 1, .w = 3, .c = 5, .fp16 = false, .texture2d = true},
           UploadCase{.b = 1, .w = 1, .c = 5, .fp16 = true, .texture2d = false},
           UploadCase{.b = 1, .w = 3, .c = 5, .fp16 = true, .texture2d = false},
           UploadCase{.b = 1, .w = 3, .c = 5, .fp16 = true, .texture2d = true},
           UploadCase{
               .b = 2, .w = 2, .c = 5, .fp16 = false, .texture2d = false},
           // Large shapes exceeding total_elems >= 65536 && num_s_tiles >= 4
           // to exercise the ParallelFor tile-packing branches.
           UploadCase{
               .b = 1, .w = 160, .c = 512, .fp16 = false, .texture2d = false},
           UploadCase{
               .b = 1, .w = 160, .c = 512, .fp16 = true, .texture2d = false},
       }) {
    std::vector<float> src(static_cast<size_t>(tc.b) * tc.w * tc.c);
    for (size_t i = 0; i < src.size(); ++i) {
      src[i] = static_cast<float>((i % 64) + 1) * 0.25f;
    }
    auto got = internal::UploadFloatInputForTesting(
        state.get(), src, tc.b, /*h=*/1, tc.w, tc.c, tc.fp16, tc.texture2d);
    if (tc.fp16 && absl::IsFailedPrecondition(got.status())) continue;
    ASSERT_OK(got.status());
    EXPECT_THAT(*got, Pointwise(FloatNear(tc.fp16 ? 1e-2f : 1e-5f), src));
  }

  // Size mismatches (both underflow and overflow) return InvalidArgumentError.
  EXPECT_THAT(internal::UploadFloatInputForTesting(
                  state.get(), {1.0f, 2.0f}, /*b=*/1, /*h=*/1, /*w=*/1,
                  /*c=*/5, /*fp16=*/false, /*texture2d=*/false),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(internal::UploadFloatInputForTesting(
                  state.get(), std::vector<float>(9, 1.0f), /*b=*/1, /*h=*/1,
                  /*w=*/1, /*c=*/5, /*fp16=*/false, /*texture2d=*/false),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(internal::UploadFloatInputForTesting(
                  state.get(), {1.0f, 2.0f, 3.0f}, /*b=*/2, /*h=*/1, /*w=*/1,
                  /*c=*/4, /*fp16=*/false, /*texture2d=*/false),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}
#else
TEST(LocalGlobalAttentionMlDriftTest, MetalPackRowFloat32AndFloat16EdgeCases) {
  constexpr float kMaxHalf = 65504.0f;
  auto is_half_nan = [](uint16_t bits) {
    return (bits & 0x7C00u) == 0x7C00u && (bits & 0x03FFu) != 0u;
  };
  auto half_bits_to_float = [](uint16_t bits) {
    fp16_t h{};
    std::memcpy(&h, &bits, sizeof(h));
    return Conversion<Type::kFP32, Type::kFP16>::Call(h);
  };

  struct Case {
    int w;
    int c;
  };
  // Covers W=1 with C%4!=0 (NEON + scalar tail), W>1 with C%4!=0, multi-tile
  // s/w loops (C>=132, W>32), and the GCD parallel path (total_elems>=65536
  // && num_s_tiles>=4 with C%4!=0).
  for (const Case tc :
       {Case{1, 13}, Case{5, 13}, Case{37, 135}, Case{140, 515}}) {
    const int slices = (tc.c + 3) / 4;
    const size_t total_elems =
        static_cast<size_t>(slices) * static_cast<size_t>(tc.w) * 4;
    std::vector<float> src(static_cast<size_t>(tc.w) * tc.c);
    for (int w = 0; w < tc.w; ++w) {
      for (int c = 0; c < tc.c; ++c) {
        src[static_cast<size_t>(w) * tc.c + c] =
            static_cast<float>(((w * 31 + c * 7) % 101) - 50) * 0.25f;
      }
    }
    // Inject extreme clamping values and NaN in both vectorized (`c < 12`) and
    // scalar tail (`c == tc.c - 1`) lanes on row 0.
    src[0] = 100000.0f;
    src[1] = -100000.0f;
    src[2] = std::numeric_limits<float>::infinity();
    src[3] = std::numeric_limits<float>::quiet_NaN();
    src[4] = -std::numeric_limits<float>::infinity();
    src[tc.c - 1] = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> dst_f32(total_elems, -999.0f);
    internal::PackMetalRowFloat32ForTesting(src, tc.w, tc.c,
                                            absl::MakeSpan(dst_f32));
    std::vector<uint16_t> dst_f16(total_elems, 0xFFFFu);
    internal::PackMetalRowFloat16ForTesting(src, tc.w, tc.c,
                                            absl::MakeSpan(dst_f16));

    for (int s = 0; s < slices; ++s) {
      for (int w = 0; w < tc.w; ++w) {
        for (int k = 0; k < 4; ++k) {
          const int c = s * 4 + k;
          const size_t dst_idx = (static_cast<size_t>(s) * tc.w + w) * 4 + k;
          if (c >= tc.c) {
            EXPECT_EQ(dst_f32[dst_idx], 0.0f);
            EXPECT_EQ(dst_f16[dst_idx], 0u);
            continue;
          }
          const float expected = src[static_cast<size_t>(w) * tc.c + c];
          if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(dst_f32[dst_idx]))
                << "w=" << tc.w << " c=" << tc.c << " at (" << w << "," << c
                << ")";
            EXPECT_TRUE(is_half_nan(dst_f16[dst_idx]))
                << "w=" << tc.w << " c=" << tc.c << " at (" << w << "," << c
                << ") bits=" << dst_f16[dst_idx];
          } else {
            EXPECT_EQ(dst_f32[dst_idx], expected);
            const float clamped = std::clamp(expected, -kMaxHalf, kMaxHalf);
            EXPECT_NEAR(half_bits_to_float(dst_f16[dst_idx]), clamped,
                        std::max(1e-2f, std::abs(clamped) * 2e-3f));
          }
        }
      }
    }
  }
}
#endif  // !defined(__APPLE__)

}  // namespace
}  // namespace litert::tensor::models::common::testing
