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

#include "tensor/models/common/xnnpack_runtime_backend.h"

#if defined(__linux__) || defined(__APPLE__)
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <ios>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xnnpack.h"  // from @XNNPACK
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep
#include "pthreadpool.h"  // from @pthreadpool

namespace litert::tensor::models::common::xnnpack_internal {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

// Keys / values of `seq_len` tokens of 2 heads of head_dim 2, [head, token,
// dim], with value 100 * head + 10 * (first_token + token) + dim (+ 1000 for
// values).
std::vector<float> Tokens(int first_token, int seq_len, float base) {
  std::vector<float> kv;
  for (int h = 0; h < 2; ++h) {
    for (int t = 0; t < seq_len; ++t) {
      for (int d = 0; d < 2; ++d) {
        kv.push_back(base + 100 * h + 10 * (first_token + t) + d);
      }
    }
  }
  return kv;
}

// The contiguous active-prefix KV layout stores every head's tokens with a
// head stride of the sequence length; truncating moves the kept tokens to the
// shorter stride, so that the next pass reads (and appends after) them.
TEST(SharedXnnpackStateTest, TruncateKvTokensKeepsTheActivePrefixLayout) {
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                           /*head_dim=*/2)};
  const LayerStateSpec& spec = layout.layers[0];
  SharedXnnpackState state(/*weight_cache_path=*/"",
                           /*kv_stride_alignment=*/1);
  ASSERT_OK(state.ResetState(layout, /*target_max_seq_len=*/8));
  EXPECT_EQ(state.kv_sequence_len(), 0);

  state.AppendKvTokens(0, spec, /*start_pos=*/0, /*seq_len=*/3,
                       Tokens(0, 3, 0.0f), Tokens(0, 3, 1000.0f),
                       /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 3);
  EXPECT_THAT(state.key_cache_span(0, 12), ElementsAreArray(Tokens(0, 3, 0)));

  // Truncating to 2 tokens: head stride 3 -> 2.
  state.TruncateKvTokens(layout, 2, /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 2);
  EXPECT_THAT(state.key_cache_span(0, 8),
              ElementsAre(0, 1, 10, 11, 100, 101, 110, 111));
  EXPECT_THAT(state.value_cache_span(0, 8),
              ElementsAre(1000, 1001, 1010, 1011, 1100, 1101, 1110, 1111));
  // A no-op when nothing is dropped.
  state.TruncateKvTokens(layout, 2, /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 2);

  // Appending after the kept tokens.
  state.AppendKvTokens(0, spec, /*start_pos=*/2, /*seq_len=*/1,
                       Tokens(5, 1, 0.0f), Tokens(5, 1, 1000.0f),
                       /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 3);
  EXPECT_THAT(state.key_cache_span(0, 12),
              ElementsAre(0, 1, 10, 11, 50, 51, 100, 101, 110, 111, 150, 151));
}

// `AppendKvTokensPrefix` commits only the first `commit_len` source tokens,
// and ignores negative start positions and too-short source buffers.
TEST(SharedXnnpackStateTest, AppendKvTokensPrefixCommitsOnlyThePrefix) {
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                           /*head_dim=*/2)};
  const LayerStateSpec& spec = layout.layers[0];
  SharedXnnpackState state(/*weight_cache_path=*/"",
                           /*kv_stride_alignment=*/1);
  ASSERT_OK(state.ResetState(layout, /*target_max_seq_len=*/8));

  state.AppendKvTokensPrefix(0, spec, /*start_pos=*/0, /*src_seq_len=*/3,
                             /*commit_len=*/2, Tokens(0, 3, 0.0f),
                             Tokens(0, 3, 1000.0f),
                             /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 2);
  EXPECT_THAT(state.key_cache_span(0, 8),
              ElementsAre(0, 1, 10, 11, 100, 101, 110, 111));
  EXPECT_THAT(state.value_cache_span(0, 8),
              ElementsAre(1000, 1001, 1010, 1011, 1100, 1101, 1110, 1111));

  state.AppendKvTokensPrefix(0, spec, /*start_pos=*/-1, /*src_seq_len=*/1,
                             /*commit_len=*/1, Tokens(5, 1, 0.0f),
                             Tokens(5, 1, 1000.0f),
                             /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 2);
  state.AppendKvTokensPrefix(0, spec, /*start_pos=*/2, /*src_seq_len=*/3,
                             /*commit_len=*/1, Tokens(5, 1, 0.0f),
                             Tokens(5, 1, 1000.0f),
                             /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 2);
}

// KV head strides are padded to the stride alignment, up to the capacity.
TEST(SharedXnnpackStateTest, KvStrideAlignsUpToTheCapacity) {
  const SharedXnnpackState state;
  EXPECT_EQ(state.KvStride(/*len=*/0, /*cap=*/256), 1);
  EXPECT_EQ(state.KvStride(/*len=*/1, /*cap=*/256), 64);
  EXPECT_EQ(state.KvStride(/*len=*/64, /*cap=*/256), 64);
  EXPECT_EQ(state.KvStride(/*len=*/65, /*cap=*/256), 128);
  EXPECT_EQ(state.KvStride(/*len=*/65, /*cap=*/100), 100);
  const SharedXnnpackState unaligned(/*weight_cache_path=*/"",
                                     /*kv_stride_alignment=*/1);
  EXPECT_EQ(unaligned.KvStride(/*len=*/65, /*cap=*/256), 65);
}

// With a fixed head stride (`contiguous_active_prefix` false) the stored
// tokens stay where they are.
TEST(SharedXnnpackStateTest, TruncateKvTokensWithFixedStrideKeepsTheTokens) {
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                           /*head_dim=*/2)};
  const LayerStateSpec& spec = layout.layers[0];
  SharedXnnpackState state;
  ASSERT_OK(state.ResetState(layout, /*target_max_seq_len=*/4));
  state.AppendKvTokens(0, spec, /*start_pos=*/0, /*seq_len=*/3,
                       Tokens(0, 3, 0.0f), Tokens(0, 3, 1000.0f),
                       /*contiguous_active_prefix=*/false);
  const std::vector<float> before(state.key_cache_span(0, 16).begin(),
                                  state.key_cache_span(0, 16).end());
  state.TruncateKvTokens(layout, 1, /*contiguous_active_prefix=*/false);
  EXPECT_EQ(state.kv_sequence_len(), 1);
  EXPECT_THAT(state.key_cache_span(0, 16), ElementsAreArray(before));
}

TEST(SharedXnnpackStateTest,
     ParallelPrepackPreservesTopologicalDiskCacheOrderAndDetachesProducers) {
  constexpr int kDim = 64;
  constexpr int kNumLayers = 6;
  std::vector<TensorHandle> weights;
  weights.reserve(kNumLayers);
  for (int i = 0; i < kNumLayers; ++i) {
    std::vector<float> vals(kDim * kDim);
    for (int j = 0; j < kDim * kDim; ++j) {
      vals[j] = 0.01f * static_cast<float>(((i + 1) * 17 + j * 13) % 29 - 14);
    }
    TensorHandle fp32({.name = absl::StrCat("w_", i),
                       .type = Type::kFP32,
                       .shape = {kDim, kDim},
                       .buffer = vals});
    if (i % 2 == 0) {
      ASSERT_OK_AND_ASSIGN(TensorHandle q4,
                           QuantizeTensorToQ4_0(absl::StrCat("w_", i), fp32));
      weights.push_back(q4);
    } else {
      ASSERT_OK_AND_ASSIGN(TensorHandle i8, QuantizeTensorToInt8Channel(
                                                absl::StrCat("w_", i), fp32));
      weights.push_back(i8);
    }
  }

  auto build_chain = [&]() {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    Tensor<XnnpackMixinTag> cur = x;
    for (int i = 0; i < kNumLayers; ++i) {
      cur = FullyConnected(cur, Tensor<XnnpackMixinTag>(weights[i]));
    }
    return std::make_pair(TensorHandle(x), TensorHandle(cur));
  };

  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/prepack_order_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  std::vector<float> input(2 * kDim);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = 0.05f * static_cast<float>(static_cast<int>(i % 19) - 9);
  }

  // Cold compile with parallel prepacking (`num_threads = 4`) + disk save.
  std::vector<float> cold_out;
  {
    auto [in_h, out_h] = build_chain();
    SharedXnnpackState state(cache_path);
    ASSERT_OK(state.EnsureInitialized());
    const uint64_t hash = ComputeModelCompatibilityHash(layout, {out_h});
    state.PrepareWeightCacheForModel(hash);
    ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/4, &state));
    EXPECT_EQ(state.inserts(), static_cast<size_t>(kNumLayers));

    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
    DetachCompiledGraphProducers({out_h});
    EXPECT_EQ(out_h.GetRaw().group->producer, nullptr);
    for (const TensorHandle& w : weights) {
      EXPECT_TRUE(w.GetRaw().group->tensor_infos[0].consumers.empty());
    }

    ASSERT_OK(runner.SetNumThreads(4));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    state.SetRecordingPassOrder(true);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetRecordingPassOrder(false);
    state.SetFinalized(true);
    EXPECT_GE(state.look_up_hits(), static_cast<size_t>(kNumLayers));
    state.SaveWeightCacheIfNeeded();

    ASSERT_OK(runner.SetInput(in_h, input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(auto span, runner.ReadOutputAs<float>(out_h));
    cold_out.assign(span.begin(), span.end());
  }

  // Warm reload from disk must hit all `kNumLayers` entries sequentially with
  // zero fresh inserts and produce identical outputs.
  {
    auto [in_h, out_h] = build_chain();
    SharedXnnpackState warm_state(cache_path);
    ASSERT_OK(warm_state.EnsureInitialized());
    const uint64_t hash = ComputeModelCompatibilityHash(layout, {out_h});
    warm_state.PrepareWeightCacheForModel(hash);
    EXPECT_TRUE(warm_state.HasPreloadedDiskCache());
    ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/4, &warm_state));
    EXPECT_EQ(warm_state.inserts(), 0u);

    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
    DetachCompiledGraphProducers({out_h});
    runner.SetWeightsCache(warm_state.weights_cache());
    runner.SetWorkspace(warm_state.workspace());
    warm_state.SetFinalized(false);
    warm_state.SetRecordingPassOrder(true);
    ASSERT_OK(runner.PrepareRuntime());
    warm_state.SetRecordingPassOrder(false);
    warm_state.SetFinalized(true);
    EXPECT_EQ(warm_state.inserts(), 0u);
    EXPECT_EQ(warm_state.look_up_hits(), static_cast<size_t>(kNumLayers));

    ASSERT_OK(runner.SetInput(in_h, input));
    ASSERT_OK(runner.Run());
    EXPECT_THAT(runner.ReadOutputAs<float>(out_h),
                IsOkAndHolds(ElementsAreArray(cold_out)));
  }
}

TEST(SharedXnnpackStateTest,
     LowMemoryEvictsPackedWeightsPreservesEmbeddingsAndEvictsBf16Scales) {
  constexpr int kInDim = 512;
  constexpr int kOutDim = 512;  // 262,144 elems -> 128 KiB I4, 32 KiB scales.
  auto make_fp32 = [](absl::string_view name, int seed) {
    std::vector<float> vals(kOutDim * kInDim);
    for (int i = 0; i < kOutDim * kInDim; ++i) {
      vals[i] = 0.01f * static_cast<float>(((i * 17 + seed * 31) % 37) - 18);
    }
    return TensorHandle({.name = std::string(name),
                         .type = Type::kFP32,
                         .shape = {kOutDim, kInDim},
                         .buffer = std::move(vals)});
  };

  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_q4_ref,
      QuantizeTensorToQ4_0("model.layers.0.mlp.gate_proj.weight",
                           make_fp32("w0", 1)));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_i8_ref,
      QuantizeTensorToInt8Channel("model.layers.0.mlp.down_proj.weight",
                                  make_fp32("w1", 2)));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle embed_ref,
      QuantizeTensorToQ4_0("model.language_model.embed_tokens.weight",
                           make_fp32("emb", 3)));

  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_q4_low,
      QuantizeTensorToQ4_0("model.layers.0.mlp.gate_proj.weight",
                           make_fp32("w0", 1)));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_i8_low,
      QuantizeTensorToInt8Channel("model.layers.0.mlp.down_proj.weight",
                                  make_fp32("w1", 2)));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle embed_low,
      QuantizeTensorToQ4_0("model.language_model.embed_tokens.weight",
                           make_fp32("emb", 3)));

  // Snapshot the original embedding bytes & scales to verify they are NOT
  // evicted even when used as a tied `lm_head` `FullyConnected` weight.
  ASSERT_OK_AND_ASSIGN(Buffer & emb_buf_before, embed_ref.GetBuffer());
  auto emb_lock_before = emb_buf_before.Lock();
  const std::vector<std::byte> expected_emb_bytes(emb_lock_before.begin(),
                                                  emb_lock_before.end());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& emb_bwq_ref,
      embed_ref.GetQuantization()->As<BlockwiseQuantization>());
  const std::vector<float> expected_emb_scales = emb_bwq_ref.scales;

  auto build_pass = [](int seq_len, const TensorHandle& w0,
                       const TensorHandle& w1, const TensorHandle& emb) {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {seq_len, kInDim}});
    Tensor<XnnpackMixinTag> h = FullyConnected(x, Tensor<XnnpackMixinTag>(w0));
    h = FullyConnected(h, Tensor<XnnpackMixinTag>(w1));
    Tensor<XnnpackMixinTag> logits =
        FullyConnected(h, Tensor<XnnpackMixinTag>(emb));
    return std::make_pair(TensorHandle(x), TensorHandle(logits));
  };

  auto compile_and_run = [&](int seq_len, const TensorHandle& w0,
                             const TensorHandle& w1, const TensorHandle& emb,
                             SharedXnnpackState* state, bool low_memory,
                             absl::Span<const float> in_vals)
      -> absl::StatusOr<std::vector<float>> {
    auto [in_h, out_h] = build_pass(seq_len, w0, w1, emb);
    LRT_TENSOR_RETURN_IF_ERROR(
        PrepackGraphWeights({out_h}, /*num_threads=*/4, state));
    LRT_TENSOR_ASSIGN_OR_RETURN(XnnpackRunner runner,
                                XnnpackRunner::Create({out_h}));
    runner.SetWeightsCache(state->weights_cache());
    runner.SetWorkspace(state->workspace());
    state->SetFinalized(false);
    absl::Status st = runner.PrepareRuntime();
    state->SetFinalized(true);
    LRT_TENSOR_RETURN_IF_ERROR(st);
    if (low_memory) {
      EvictPackedGraphWeights({out_h}, state);
    }
    DetachCompiledGraphProducers({out_h});
    LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(in_h, in_vals));
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
    LRT_TENSOR_ASSIGN_OR_RETURN(auto span, runner.ReadOutputAs<float>(out_h));
    return std::vector<float>(span.begin(), span.end());
  };

  std::vector<float> prefill_in(4 * kInDim);
  for (size_t i = 0; i < prefill_in.size(); ++i) {
    prefill_in[i] = 0.02f * static_cast<float>(static_cast<int>(i % 23) - 11);
  }
  std::vector<float> decode_in(prefill_in.begin(), prefill_in.begin() + kInDim);

  SharedXnnpackState ref_state;
  ASSERT_OK(ref_state.EnsureInitialized());
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> ref_prefill,
      compile_and_run(4, w_q4_ref, w_i8_ref, embed_ref, &ref_state,
                      /*low_memory=*/false, prefill_in));
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> ref_decode,
      compile_and_run(1, w_q4_ref, w_i8_ref, embed_ref, &ref_state,
                      /*low_memory=*/false, decode_in));

  SharedXnnpackState low_state;
  ASSERT_OK(low_state.EnsureInitialized());
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> low_prefill,
      compile_and_run(4, w_q4_low, w_i8_low, embed_low, &low_state,
                      /*low_memory=*/true, prefill_in));
  ASSERT_OK_AND_ASSIGN(const BlockwiseQuantization& q4_bwq_low,
                       w_q4_low.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_FALSE(q4_bwq_low.HasCachedBf16Scales());

  // Second pass (`seq_len = 1` decode) re-populates `bf16_scales` during
  // `XnnpackRunner::Create` and `EvictPackedGraphWeights` must evict it again
  // at the end of Pass 2 so it does not remain resident for runtime lifetime.
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> low_decode,
      compile_and_run(1, w_q4_low, w_i8_low, embed_low, &low_state,
                      /*low_memory=*/true, decode_in));
  EXPECT_FALSE(q4_bwq_low.HasCachedBf16Scales());
  EXPECT_EQ(low_prefill, ref_prefill);
  EXPECT_EQ(low_decode, ref_decode);

  // Verify the protected embedding table's bytes and FP32 scales remain 100%
  // intact for host token lookup.
  ASSERT_OK_AND_ASSIGN(Buffer & emb_buf_after, embed_low.GetBuffer());
  auto emb_lock_after = emb_buf_after.Lock();
  EXPECT_THAT(absl::MakeConstSpan(emb_lock_after.data(), emb_lock_after.size()),
              ElementsAreArray(expected_emb_bytes));
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& emb_bwq_low,
      embed_low.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(emb_bwq_low.scales, expected_emb_scales);
}

TEST(SharedXnnpackStateTest, SharedThreadpoolAcrossMultiplePasses) {
  constexpr int kInDim = 64;
  constexpr int kOutDim = 48;
  std::vector<float> w_vals(kOutDim * kInDim);
  for (size_t i = 0; i < w_vals.size(); ++i) {
    w_vals[i] = 0.01f * static_cast<float>(static_cast<int>(i % 19) - 9);
  }
  TensorHandle w_fp32({.name = "blk.0.attn_q.weight",
                       .type = Type::kFP32,
                       .shape = {kOutDim, kInDim},
                       .buffer = w_vals});
  ASSERT_OK_AND_ASSIGN(TensorHandle w_q4,
                       QuantizeTensorToQ4_0("blk.0.attn_q.weight", w_fp32));

  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  pthreadpool_t shared_pool = state.EnsureThreadpool(/*num_threads=*/4);
  ASSERT_NE(shared_pool, nullptr);
  EXPECT_EQ(state.EnsureThreadpool(/*num_threads=*/4), shared_pool);

  std::vector<float> prefill_in(8 * kInDim, 0.25f);
  std::vector<float> decode_in(kInDim, 0.25f);
  std::vector<float> prefill_out;
  std::vector<float> decode_out;

  {
    Tensor<XnnpackMixinTag> x_prefill(
        {.name = "x", .type = Type::kFP32, .shape = {8, kInDim}});
    Tensor<XnnpackMixinTag> y_prefill =
        FullyConnected(x_prefill, Tensor<XnnpackMixinTag>(w_q4));
    TensorHandle out_prefill(y_prefill);
    ASSERT_OK(PrepackGraphWeights({out_prefill}, /*num_threads=*/4, &state));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner prefill_runner,
                         XnnpackRunner::Create({out_prefill}));
    ASSERT_OK(prefill_runner.SetThreadpool(shared_pool));
    EXPECT_EQ(prefill_runner.threadpool(), shared_pool);
    prefill_runner.SetWeightsCache(state.weights_cache());
    prefill_runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(prefill_runner.PrepareRuntime());
    state.SetFinalized(true);

    Tensor<XnnpackMixinTag> x_decode(
        {.name = "x", .type = Type::kFP32, .shape = {1, kInDim}});
    Tensor<XnnpackMixinTag> y_decode =
        FullyConnected(x_decode, Tensor<XnnpackMixinTag>(w_q4));
    TensorHandle out_decode(y_decode);
    ASSERT_OK_AND_ASSIGN(XnnpackRunner decode_runner,
                         XnnpackRunner::Create({out_decode}));
    ASSERT_OK(decode_runner.SetThreadpool(shared_pool));
    EXPECT_EQ(decode_runner.threadpool(), shared_pool);
    decode_runner.SetWeightsCache(state.weights_cache());
    decode_runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(decode_runner.PrepareRuntime());
    state.SetFinalized(true);

    ASSERT_OK(prefill_runner.SetInput(TensorHandle(x_prefill), prefill_in));
    ASSERT_OK(prefill_runner.Run());
    ASSERT_OK_AND_ASSIGN(auto p_span,
                         prefill_runner.ReadOutputAs<float>(out_prefill));
    prefill_out.assign(p_span.begin(), p_span.begin() + kOutDim);

    ASSERT_OK(decode_runner.SetInput(TensorHandle(x_decode), decode_in));
    ASSERT_OK(decode_runner.Run());
    ASSERT_OK_AND_ASSIGN(auto d_span,
                         decode_runner.ReadOutputAs<float>(out_decode));
    decode_out.assign(d_span.begin(), d_span.end());
  }
  // Runners destroyed without destroying `shared_pool`; `state` still owns it.
  EXPECT_EQ(prefill_out, decode_out);
}

TEST(SharedXnnpackStateTest,
     DiskWeightCacheHitsAcrossDifferentPromptLengthsAndTopologies) {
  constexpr int kDim = 64;
  std::vector<float> vals0(kDim * kDim);
  std::vector<float> vals1(kDim * kDim);
  for (int i = 0; i < kDim * kDim; ++i) {
    vals0[i] = 0.01f * static_cast<float>((i * 11) % 23 - 11);
    vals1[i] = 0.01f * static_cast<float>((i * 19 + 5) % 29 - 14);
  }
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w0,
      QuantizeTensorToQ4_0("blk.0.ffn_gate.weight",
                           TensorHandle({.name = "blk.0.ffn_gate.weight",
                                         .type = Type::kFP32,
                                         .shape = {kDim, kDim},
                                         .buffer = vals0})));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w1,
      QuantizeTensorToInt8Channel("blk.0.ssn_a.weight",
                                  TensorHandle({.name = "blk.0.ssn_a.weight",
                                                .type = Type::kFP32,
                                                .shape = {kDim, kDim},
                                                .buffer = vals1})));

  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/cross_seq_len_cache_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  // Pass 1: save cache at `seq_len = 2`.
  uint64_t hash_seq2 = 0;
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    Tensor<XnnpackMixinTag> y =
        FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(w0)),
                       Tensor<XnnpackMixinTag>(w1));
    TensorHandle out_h(y);
    hash_seq2 = ComputeModelCompatibilityHash(layout, {out_h});
    SharedXnnpackState state(cache_path);
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(hash_seq2);
    ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/2, &state));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    state.SetRecordingPassOrder(true);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetRecordingPassOrder(false);
    state.SetFinalized(true);
    state.SaveWeightCacheIfNeeded();
  }

  // Pass 2: reload at `seq_len = 5` with extra non-weight intermediate ops
  // (`Add`, `Logistic`) — compatibility hash must match, preloaded mmap
  // pointers must be 64-byte aligned, all FC weights must hit with zero fresh
  // inserts, and rewriting an mmap-backed cache with a new entry must succeed.
  std::vector<float> input5(5 * kDim, 0.1f);
  std::vector<float> warm_out5;
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {5, kDim}});
    Tensor<XnnpackMixinTag> h =
        Logistic(FullyConnected(x, Tensor<XnnpackMixinTag>(w0)));
    h = Add(h, x);
    Tensor<XnnpackMixinTag> y = FullyConnected(h, Tensor<XnnpackMixinTag>(w1));
    TensorHandle out_h(y);
    const uint64_t hash_seq5 = ComputeModelCompatibilityHash(layout, {out_h});
    EXPECT_EQ(hash_seq5, hash_seq2);

    SharedXnnpackState warm_state(cache_path);
    ASSERT_OK(warm_state.EnsureInitialized());
    warm_state.PrepareWeightCacheForModel(hash_seq5);
    EXPECT_TRUE(warm_state.HasPreloadedDiskCache());
    for (size_t off = 0; off < 2; ++off) {
      void* addr = warm_state.weights_cache()->offset_to_addr(
          warm_state.weights_cache()->context, off);
      ASSERT_NE(addr, nullptr);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(addr) % 64u, 0u);
    }
    ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/2, &warm_state));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
    runner.SetWeightsCache(warm_state.weights_cache());
    runner.SetWorkspace(warm_state.workspace());
    warm_state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    warm_state.SetFinalized(true);
    EXPECT_EQ(warm_state.inserts(), 0u);
    EXPECT_EQ(warm_state.look_up_hits(), 2u);
    ASSERT_OK(runner.SetInput(TensorHandle(x), input5));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(auto span5, runner.ReadOutputAs<float>(out_h));
    warm_out5.assign(span5.begin(), span5.end());

    // Compile a second pass with a new weight (`w2`) in the same `warm_state`
    // to exercise atomically rewriting an mmap-backed `.xnwc` file.
    ASSERT_OK_AND_ASSIGN(
        TensorHandle w2,
        QuantizeTensorToInt8Channel("blk.1.ssn_a.weight",
                                    TensorHandle({.name = "blk.1.ssn_a.weight",
                                                  .type = Type::kFP32,
                                                  .shape = {kDim, kDim},
                                                  .buffer = vals0})));
    Tensor<XnnpackMixinTag> x_extra(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> y_extra =
        FullyConnected(x_extra, Tensor<XnnpackMixinTag>(w2));
    TensorHandle out_extra(y_extra);
    ASSERT_OK_AND_ASSIGN(XnnpackRunner extra_runner,
                         XnnpackRunner::Create({out_extra}));
    extra_runner.SetWeightsCache(warm_state.weights_cache());
    extra_runner.SetWorkspace(warm_state.workspace());
    warm_state.SetFinalized(false);
    ASSERT_OK(extra_runner.PrepareRuntime());
    warm_state.SetFinalized(true);
    EXPECT_EQ(warm_state.inserts(), 1u);
    warm_state.SaveWeightCacheIfNeeded();
  }

  // Pass 3: reload the updated cache and verify all 3 entries hit with 64-byte
  // alignment and bit-identical `seq_len = 5` output.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {5, kDim}});
    Tensor<XnnpackMixinTag> h =
        Logistic(FullyConnected(x, Tensor<XnnpackMixinTag>(w0)));
    h = Add(h, x);
    Tensor<XnnpackMixinTag> y = FullyConnected(h, Tensor<XnnpackMixinTag>(w1));
    TensorHandle out_h(y);
    SharedXnnpackState state3(cache_path);
    ASSERT_OK(state3.EnsureInitialized());
    state3.PrepareWeightCacheForModel(hash_seq2);
    EXPECT_TRUE(state3.HasPreloadedDiskCache());
    for (size_t off = 0; off < 3; ++off) {
      void* addr = state3.weights_cache()->offset_to_addr(
          state3.weights_cache()->context, off);
      ASSERT_NE(addr, nullptr);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(addr) % 64u, 0u);
    }
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
    runner.SetWeightsCache(state3.weights_cache());
    runner.SetWorkspace(state3.workspace());
    state3.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    state3.SetFinalized(true);
    EXPECT_EQ(state3.inserts(), 0u);
    EXPECT_EQ(state3.look_up_hits(), 2u);
    ASSERT_OK(runner.SetInput(TensorHandle(x), input5));
    ASSERT_OK(runner.Run());
    EXPECT_THAT(runner.ReadOutputAs<float>(out_h),
                IsOkAndHolds(ElementsAreArray(warm_out5)));
  }
}

TEST(SharedXnnpackStateTest,
     DiskWeightCacheMatchesByWeightIdentityAcrossReversedOrder) {
  constexpr int kDim = 64;
  std::vector<float> vals_a(kDim * kDim);
  std::vector<float> vals_b(kDim * kDim);
  std::vector<float> vals_small(32 * kDim);
  std::vector<float> vals_large(128 * kDim);
  for (size_t i = 0; i < vals_a.size(); ++i) {
    vals_a[i] = 0.02f * static_cast<float>(static_cast<int>(i % 17) - 8);
    vals_b[i] = 0.03f * static_cast<float>(static_cast<int>((i * 7) % 19) - 9);
  }
  for (size_t i = 0; i < vals_small.size(); ++i) {
    vals_small[i] = 0.01f * static_cast<float>(static_cast<int>(i % 13) - 6);
  }
  for (size_t i = 0; i < vals_large.size(); ++i) {
    vals_large[i] = 0.01f * static_cast<float>(static_cast<int>(i % 23) - 11);
  }
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_a,
      QuantizeTensorToQ4_0("blk.0.w_a.weight",
                           TensorHandle({.name = "blk.0.w_a.weight",
                                         .type = Type::kFP32,
                                         .shape = {kDim, kDim},
                                         .buffer = vals_a})));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_b,
      QuantizeTensorToQ4_0("blk.0.w_b.weight",
                           TensorHandle({.name = "blk.0.w_b.weight",
                                         .type = Type::kFP32,
                                         .shape = {kDim, kDim},
                                         .buffer = vals_b})));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_small,
      QuantizeTensorToQ4_0("blk.0.w_small.weight",
                           TensorHandle({.name = "blk.0.w_small.weight",
                                         .type = Type::kFP32,
                                         .shape = {32, kDim},
                                         .buffer = vals_small})));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_large,
      QuantizeTensorToQ4_0("blk.0.w_large.weight",
                           TensorHandle({.name = "blk.0.w_large.weight",
                                         .type = Type::kFP32,
                                         .shape = {128, kDim},
                                         .buffer = vals_large})));

  const std::string cache_path =
      absl::StrCat(testing::TempDir(), "/reversed_order_cache_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  constexpr uint64_t kSharedHash = 0x123456789ABCDEF0ULL;

  // Cold save: compile `[w_a, w_b]` (identical `(seed, fingerprint_id)`) and
  // `[w_small, w_large]` in forward order.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    Tensor<XnnpackMixinTag> ab =
        FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(w_a)),
                       Tensor<XnnpackMixinTag>(w_b));
    Tensor<XnnpackMixinTag> sl =
        Add(Slice(FullyConnected(x, Tensor<XnnpackMixinTag>(w_large)), {0, 0},
                  {2, 32}),
            FullyConnected(x, Tensor<XnnpackMixinTag>(w_small)));
    SharedXnnpackState state(cache_path);
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(kSharedHash);
    ASSERT_OK_AND_ASSIGN(
        XnnpackRunner runner,
        XnnpackRunner::Create({TensorHandle(ab), TensorHandle(sl)}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    state.SetRecordingPassOrder(true);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetRecordingPassOrder(false);
    state.SetFinalized(true);
    state.SaveWeightCacheIfNeeded();
  }

  // Reference output without any disk cache in reversed `[w_b, w_a]` order and
  // `[w_large]` alone (which would previously read `w_small`'s mmap slice if
  // matched by cursor).
  std::vector<float> input(2 * kDim, 0.25f);
  std::vector<float> ref_ba;
  std::vector<float> ref_large;
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    Tensor<XnnpackMixinTag> ba =
        FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(w_b)),
                       Tensor<XnnpackMixinTag>(w_a));
    Tensor<XnnpackMixinTag> large_only =
        FullyConnected(x, Tensor<XnnpackMixinTag>(w_large));
    ASSERT_OK_AND_ASSIGN(
        XnnpackRunner runner,
        XnnpackRunner::Create({TensorHandle(ba), TensorHandle(large_only)}));
    ASSERT_OK(runner.PrepareRuntime());
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(auto s_ba,
                         runner.ReadOutputAs<float>(TensorHandle(ba)));
    ASSERT_OK_AND_ASSIGN(auto s_lg,
                         runner.ReadOutputAs<float>(TensorHandle(large_only)));
    ref_ba.assign(s_ba.begin(), s_ba.end());
    ref_large.assign(s_lg.begin(), s_lg.end());
  }

  // Warm reload in reversed order: `w_b` before `w_a` and `w_large` without
  // `w_small` must hit their exact entries by content hash with zero swaps.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    Tensor<XnnpackMixinTag> ba =
        FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(w_b)),
                       Tensor<XnnpackMixinTag>(w_a));
    Tensor<XnnpackMixinTag> large_only =
        FullyConnected(x, Tensor<XnnpackMixinTag>(w_large));
    SharedXnnpackState warm_state(cache_path);
    ASSERT_OK(warm_state.EnsureInitialized());
    warm_state.PrepareWeightCacheForModel(kSharedHash);
    EXPECT_TRUE(warm_state.HasPreloadedDiskCache());
    ASSERT_OK_AND_ASSIGN(
        XnnpackRunner runner,
        XnnpackRunner::Create({TensorHandle(ba), TensorHandle(large_only)}));
    runner.SetWeightsCache(warm_state.weights_cache());
    runner.SetWorkspace(warm_state.workspace());
    warm_state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    warm_state.SetFinalized(true);
    EXPECT_EQ(warm_state.inserts(), 0u);
    EXPECT_EQ(warm_state.look_up_hits(), 3u);
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    EXPECT_THAT(runner.ReadOutputAs<float>(TensorHandle(ba)),
                IsOkAndHolds(ElementsAreArray(ref_ba)));
    EXPECT_THAT(runner.ReadOutputAs<float>(TensorHandle(large_only)),
                IsOkAndHolds(ElementsAreArray(ref_large)));
  }
}

TEST(SharedXnnpackStateTest,
     CompatibilityHashIncludesUnnamedConstantBiasesAndWeightOrder) {
  constexpr int kDim = 32;
  std::vector<float> vals0(kDim * kDim, 0.1f);
  std::vector<float> vals1(kDim * kDim, -0.2f);
  TensorHandle w0({.name = "w0",
                   .type = Type::kFP32,
                   .shape = {kDim, kDim},
                   .buffer = vals0});
  TensorHandle w1({.name = "w1",
                   .type = Type::kFP32,
                   .shape = {kDim, kDim},
                   .buffer = vals1});
  Tensor<XnnpackMixinTag> unnamed_b0(
      TensorInit{.type = Type::kFP32,
                 .shape = {kDim},
                 .buffer = std::vector<float>(kDim, 0.25f)});
  Tensor<XnnpackMixinTag> unnamed_b1(
      TensorInit{.type = Type::kFP32,
                 .shape = {kDim},
                 .buffer = std::vector<float>(kDim, 0.75f)});
  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
  TensorHandle out_b0(FullyConnected(
      FullyConnected(x, Tensor<XnnpackMixinTag>(w0),
                     std::optional<Tensor<XnnpackMixinTag>>(unnamed_b0)),
      Tensor<XnnpackMixinTag>(w1)));
  TensorHandle out_b1(FullyConnected(
      FullyConnected(x, Tensor<XnnpackMixinTag>(w0),
                     std::optional<Tensor<XnnpackMixinTag>>(unnamed_b1)),
      Tensor<XnnpackMixinTag>(w1)));
  TensorHandle out_swapped(FullyConnected(
      FullyConnected(x, Tensor<XnnpackMixinTag>(w1),
                     std::optional<Tensor<XnnpackMixinTag>>(unnamed_b0)),
      Tensor<XnnpackMixinTag>(w0)));

  const uint64_t h_b0 = ComputeModelCompatibilityHash(layout, {out_b0});
  const uint64_t h_b1 = ComputeModelCompatibilityHash(layout, {out_b1});
  const uint64_t h_swapped =
      ComputeModelCompatibilityHash(layout, {out_swapped});
  EXPECT_NE(h_b0, h_b1);
  EXPECT_NE(h_b0, h_swapped);
}

TEST(SharedXnnpackStateTest,
     LowMemoryCompileDoesNotZeroCallerOwnedHeapWeightsOnCacheMiss) {
  // `[256, 512]` Q4_0 = 64 KiB packed nibbles + 16 KiB FP32 scales, spanning
  // multiple 4 KiB OS pages in both `OwningCpuBuffer` and `bwq->scales`.
  constexpr int kRows = 256;
  constexpr int kCols = 512;
  std::vector<float> fp32_vals(kRows * kCols);
  for (size_t i = 0; i < fp32_vals.size(); ++i) {
    fp32_vals[i] = 0.05f * static_cast<float>(static_cast<int>(i % 29) - 14);
  }
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w_q4,
      QuantizeTensorToQ4_0("blk.0.ffn_gate.weight",
                           TensorHandle({.name = "blk.0.ffn_gate.weight",
                                         .type = Type::kFP32,
                                         .shape = {kRows, kCols},
                                         .buffer = fp32_vals})));
  ASSERT_OK_AND_ASSIGN(Buffer & raw_buf, w_q4.GetBuffer());
  const auto before_lock = raw_buf.Lock();
  const std::vector<std::byte> expected_bytes(
      before_lock.data(), before_lock.data() + before_lock.size());
  ASSERT_OK_AND_ASSIGN(const auto& bwq,
                       w_q4.GetQuantization()->As<BlockwiseQuantization>());
  const std::vector<float> expected_scales = bwq.scales;

  // Compile with `PrepackGraphWeights` + `EvictPackedGraphWeights` (matching
  // `XnnpackRuntimeBackend` with `low_memory = true`).
  std::vector<float> input(2 * kCols, 0.1f);
  std::vector<float> out_first;
  {
    SharedXnnpackState state;
    ASSERT_OK(state.EnsureInitialized());
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kCols}});
    Tensor<XnnpackMixinTag> y =
        FullyConnected(x, Tensor<XnnpackMixinTag>(w_q4));
    TensorHandle out_h(y);
    ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/2, &state));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetFinalized(true);
    EvictPackedGraphWeights({out_h}, &state);
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(auto span, runner.ReadOutputAs<float>(out_h));
    out_first.assign(span.begin(), span.end());
  }

  // Caller-owned `OwningCpuBuffer` and `bwq.scales` must remain bit-for-bit
  // intact, and a fresh runner (cache miss) sharing `w_q4` must produce
  // identical outputs.
  const auto after_lock = raw_buf.Lock();
  EXPECT_EQ(std::vector<std::byte>(after_lock.data(),
                                   after_lock.data() + after_lock.size()),
            expected_bytes);
  EXPECT_EQ(bwq.scales, expected_scales);

  Tensor<XnnpackMixinTag> x2(
      {.name = "x", .type = Type::kFP32, .shape = {2, kCols}});
  Tensor<XnnpackMixinTag> y2 =
      FullyConnected(x2, Tensor<XnnpackMixinTag>(w_q4));
  TensorHandle out2_h(y2);
  ASSERT_OK_AND_ASSIGN(XnnpackRunner fresh_runner,
                       XnnpackRunner::Create({out2_h}));
  ASSERT_OK(fresh_runner.PrepareRuntime());
  ASSERT_OK(fresh_runner.SetInput(TensorHandle(x2), input));
  ASSERT_OK(fresh_runner.Run());
  EXPECT_THAT(fresh_runner.ReadOutputAs<float>(out2_h),
              IsOkAndHolds(ElementsAreArray(out_first)));
}

TEST(SharedXnnpackStateTest,
     DistinctLiveTensorsDifferingOutsideSampledBytesDoNotCollide) {
  // `[64, 128]` FP32 = 32,768 bytes (> 4,096 bytes). `FnvMixSampledBytes`
  // samples bytes `[0, 128)`, `[16320, 16448)`, `[32640, 32768)`, and
  // `[i * 1024, i * 1024 + 8)` for `i in 0..31`. Float index `128` (row 1,
  // col 0 -> bytes `[512, 516)`) lies outside all 35 sample windows.
  constexpr int kRows = 64;
  constexpr int kCols = 128;
  std::vector<float> vals_a(kRows * kCols, 0.0f);
  std::vector<float> vals_b(kRows * kCols, 0.0f);
  vals_a[1 * kCols + 0] = 2.0f;
  vals_b[1 * kCols + 0] = -5.0f;

  TensorHandle w_a({.name = "",
                    .type = Type::kFP32,
                    .shape = {kRows, kCols},
                    .buffer = vals_a});
  TensorHandle w_b({.name = "",
                    .type = Type::kFP32,
                    .shape = {kRows, kCols},
                    .buffer = vals_b});

  std::vector<float> input(kCols, 0.0f);
  input[0] = 3.0f;

  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
  Tensor<XnnpackMixinTag> y_a = FullyConnected(x, Tensor<XnnpackMixinTag>(w_a));
  Tensor<XnnpackMixinTag> y_b = FullyConnected(x, Tensor<XnnpackMixinTag>(w_b));
  ASSERT_OK(PrepackGraphWeights({TensorHandle(y_a), TensorHandle(y_b)},
                                /*num_threads=*/2, &state));
  EXPECT_EQ(state.inserts(), 2u);

  ASSERT_OK_AND_ASSIGN(
      XnnpackRunner runner,
      XnnpackRunner::Create({TensorHandle(y_a), TensorHandle(y_b)}));
  runner.SetWeightsCache(state.weights_cache());
  runner.SetWorkspace(state.workspace());
  state.SetFinalized(false);
  ASSERT_OK(runner.PrepareRuntime());
  state.SetFinalized(true);
  ASSERT_OK(runner.SetInput(TensorHandle(x), input));
  ASSERT_OK(runner.Run());

  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> out_a,
                       runner.ReadOutputAs<float>(TensorHandle(y_a)));
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> out_b,
                       runner.ReadOutputAs<float>(TensorHandle(y_b)));
  EXPECT_FLOAT_EQ(out_a.data()[1], 6.0f);
  EXPECT_FLOAT_EQ(out_b.data()[1], -15.0f);
}

TEST(SharedXnnpackStateTest,
     DiskCacheDisambiguatesNamedWeightsWithMatchingSampledBytes) {
  constexpr int kRows = 64;
  constexpr int kCols = 128;
  const std::string cache_path = absl::StrCat(
      testing::TempDir(), "/named_sampled_bytes_disambiguation.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  auto make_weights = []() {
    std::vector<float> vals_0(kRows * kCols, 0.0f);
    std::vector<float> vals_1(kRows * kCols, 0.0f);
    // Float index 128 (bytes [512, 516) of 32,768) is outside all sampled byte
    // windows, so only `include_name = true` distinguishes the two `.xnwc`
    // entries.
    vals_0[1 * kCols + 0] = 4.0f;
    vals_1[1 * kCols + 0] = -7.0f;
    TensorHandle w0({.name = "blk.0.attn_q.weight",
                     .type = Type::kFP32,
                     .shape = {kRows, kCols},
                     .buffer = std::move(vals_0)});
    TensorHandle w1({.name = "blk.1.attn_q.weight",
                     .type = Type::kFP32,
                     .shape = {kRows, kCols},
                     .buffer = std::move(vals_1)});
    return std::make_pair(std::move(w0), std::move(w1));
  };

  DecoderLayout layout;
  layout.hidden_size = kCols;
  layout.vocab_size = kRows;
  std::vector<float> input(kCols, 0.0f);
  input[0] = 2.0f;

  {
    auto [w0, w1] = make_weights();
    SharedXnnpackState cold_state(cache_path);
    ASSERT_OK(cold_state.EnsureInitialized());
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
    TensorHandle out0(FullyConnected(x, Tensor<XnnpackMixinTag>(w0)));
    TensorHandle out1(FullyConnected(x, Tensor<XnnpackMixinTag>(w1)));
    cold_state.PrepareWeightCacheForModel(
        ComputeModelCompatibilityHash(layout, {out0, out1}));
    ASSERT_OK(
        PrepackGraphWeights({out0, out1}, /*num_threads=*/2, &cold_state));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                         XnnpackRunner::Create({out0, out1}));
    runner.SetWeightsCache(cold_state.weights_cache());
    runner.SetWorkspace(cold_state.workspace());
    cold_state.SetFinalized(false);
    cold_state.SetRecordingPassOrder(true);
    ASSERT_OK(runner.PrepareRuntime());
    cold_state.SetRecordingPassOrder(false);
    cold_state.SetFinalized(true);
    cold_state.SaveWeightCacheIfNeeded();
    EXPECT_EQ(cold_state.inserts(), 2u);
  }

  {
    auto [w0, w1] = make_weights();
    SharedXnnpackState warm_state(cache_path);
    ASSERT_OK(warm_state.EnsureInitialized());
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
    TensorHandle out0(FullyConnected(x, Tensor<XnnpackMixinTag>(w0)));
    TensorHandle out1(FullyConnected(x, Tensor<XnnpackMixinTag>(w1)));
    warm_state.PrepareWeightCacheForModel(
        ComputeModelCompatibilityHash(layout, {out0, out1}));
    EXPECT_TRUE(warm_state.HasPreloadedDiskCache());
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                         XnnpackRunner::Create({out0, out1}));
    runner.SetWeightsCache(warm_state.weights_cache());
    runner.SetWorkspace(warm_state.workspace());
    warm_state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    warm_state.SetFinalized(true);
    EXPECT_EQ(warm_state.inserts(), 0u);
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());

    ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> y0,
                         runner.ReadOutputAs<float>(out0));
    ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> y1,
                         runner.ReadOutputAs<float>(out1));
    EXPECT_FLOAT_EQ(y0.data()[1], 8.0f);
    EXPECT_FLOAT_EQ(y1.data()[1], -14.0f);
  }
}

// Lazy `Buffer` fake that allocates a fresh backing block on every
// re-materialization (retaining retired blocks until destruction so the
// allocator cannot reuse an old `data()` address).
class RelocatingLazyBuffer final : public Buffer {
 public:
  explicit RelocatingLazyBuffer(std::vector<float> source)
      : source_(std::move(source)) {}

  internal::TypeId GetTypeId() const override {
    return internal::TypeId::Get<RelocatingLazyBuffer>();
  }
  bool IsA(internal::TypeId id) const override {
    return id == GetTypeId() || id == internal::TypeId::Get<Buffer>();
  }
  absl::StatusOr<size_t> ByteSize() const override {
    return source_.size() * sizeof(float);
  }
  LockedBufferSpan<const std::byte> Lock() override {
    if (!current_) {
      ++materialize_count_;
      current_ = std::make_unique<std::byte[]>(source_.size() * sizeof(float));
      std::memcpy(current_.get(), source_.data(),
                  source_.size() * sizeof(float));
    }
    return LockedBufferSpan<const std::byte>(
        current_.get(), [](const std::byte*) {},
        source_.size() * sizeof(float));
  }
  void ReleaseMaterializedData() override {
    if (current_) {
      retired_.push_back(std::move(current_));
    }
  }
  int materialize_count() const { return materialize_count_; }

 private:
  std::vector<float> source_;
  std::unique_ptr<std::byte[]> current_;
  std::vector<std::unique_ptr<std::byte[]>> retired_;
  int materialize_count_ = 0;
};

TEST(SharedXnnpackStateTest,
     SecondPassPrepackSkipsEvictedLazyBufferWithoutRematerializing) {
  constexpr int kRows = 16;
  constexpr int kCols = 32;
  std::vector<float> vals(kRows * kCols, 0.0f);
  vals[0] = 3.5f;
  auto lazy_buf = std::make_shared<RelocatingLazyBuffer>(vals);
  TensorHandle w({.name = "blk.0.ffn_up.weight",
                  .type = Type::kFP32,
                  .shape = {kRows, kCols},
                  .buffer = lazy_buf});

  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());

  // Pass 1 (`seq_len = 2`): materializes once, packs once, then evicts.
  {
    Tensor<XnnpackMixinTag> x1(
        {.name = "x", .type = Type::kFP32, .shape = {2, kCols}});
    TensorHandle out1(FullyConnected(x1, Tensor<XnnpackMixinTag>(w)));
    ASSERT_OK(PrepackGraphWeights({out1}, /*num_threads=*/2, &state));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r1, XnnpackRunner::Create({out1}));
    r1.SetWeightsCache(state.weights_cache());
    r1.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(r1.PrepareRuntime());
    state.SetFinalized(true);
    EvictPackedGraphWeights({out1}, &state);
  }
  EXPECT_EQ(lazy_buf->materialize_count(), 1);
  EXPECT_EQ(state.inserts(), 1u);

  // Pass 2 (`seq_len = 1`): `PrepackGraphWeights` must recognize
  // `source_buffer` before calling `Lock()`, keeping `materialize_count() ==
  // 1`. When `XnnpackRunner::Create` subsequently re-materializes at a new
  // address, `SourceCacheKey` must hit `source_key_to_offset_` without
  // inserting again.
  Tensor<XnnpackMixinTag> x2(
      {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
  TensorHandle out2(FullyConnected(x2, Tensor<XnnpackMixinTag>(w)));
  state.RegisterSubgraphWeightAliases({out2});
  ASSERT_OK(PrepackGraphWeights({out2}, /*num_threads=*/2, &state));
  EXPECT_EQ(lazy_buf->materialize_count(), 1);

  ASSERT_OK_AND_ASSIGN(XnnpackRunner r2, XnnpackRunner::Create({out2}));
  r2.SetWeightsCache(state.weights_cache());
  r2.SetWorkspace(state.workspace());
  state.SetFinalized(false);
  ASSERT_OK(r2.PrepareRuntime());
  state.SetFinalized(true);
  EXPECT_EQ(state.inserts(), 1u);

  std::vector<float> input(kCols, 0.0f);
  input[0] = 2.0f;
  ASSERT_OK(r2.SetInput(TensorHandle(x2), input));
  ASSERT_OK(r2.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> y2,
                       r2.ReadOutputAs<float>(out2));
  EXPECT_FLOAT_EQ(y2.data()[0], 7.0f);
}

TEST(SharedXnnpackStateTest,
     SourceCacheKeyRejectsReusedBufferAddressWithDifferentContent) {
  constexpr int kRows = 16;
  constexpr int kCols = 32;
  alignas(SpanCpuBuffer) std::byte kernel_slot[sizeof(SpanCpuBuffer)];
  alignas(SpanCpuBuffer) std::byte bias_slot[sizeof(SpanCpuBuffer)];
  std::vector<float> kernel_storage(kRows * kCols, 0.0f);
  std::vector<float> bias_storage(kRows, 0.0f);

  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  std::vector<float> input(kCols, 0.0f);
  input[0] = 2.0f;

  struct PassResult {
    size_t inserts = 0;
    float y0 = 0.0f;
  };
  auto run_pass = [&](float w0, float b0) -> absl::StatusOr<PassResult> {
    kernel_storage[0] = w0;
    bias_storage[0] = b0;
    auto* placed_kernel =
        ::new (static_cast<void*>(kernel_slot)) SpanCpuBuffer(kernel_storage);
    auto* placed_bias =
        ::new (static_cast<void*>(bias_slot)) SpanCpuBuffer(bias_storage);
    std::shared_ptr<Buffer> kernel_buf(placed_kernel,
                                       [](Buffer* p) { p->~Buffer(); });
    std::shared_ptr<Buffer> bias_buf(placed_bias,
                                     [](Buffer* p) { p->~Buffer(); });
    TensorHandle weights({.name = "transient.weight",
                          .type = Type::kFP32,
                          .shape = {kRows, kCols},
                          .buffer = kernel_buf});
    TensorHandle bias({.name = "transient.bias",
                       .type = Type::kFP32,
                       .shape = {kRows},
                       .buffer = bias_buf});
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(weights),
                                    Tensor<XnnpackMixinTag>(bias)));
    LRT_TENSOR_RETURN_IF_ERROR(
        PrepackGraphWeights({out}, /*num_threads=*/2, &state));
    LRT_TENSOR_ASSIGN_OR_RETURN(XnnpackRunner runner,
                                XnnpackRunner::Create({out}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    const absl::Status prepare_status = runner.PrepareRuntime();
    state.SetFinalized(true);
    LRT_TENSOR_RETURN_IF_ERROR(prepare_status);
    LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(TensorHandle(x), input));
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
    LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> y,
                                runner.ReadOutputAs<float>(out));
    return PassResult{.inserts = state.inserts(), .y0 = y.data()[0]};
  };

  // Pass 1 (`w[0] = 3`, `b[0] = 1`): `y[0] = 2 * 3 + 1 = 7`.
  ASSERT_OK_AND_ASSIGN(const PassResult pass1, run_pass(/*w0=*/3.0f,
                                                        /*b0=*/1.0f));
  EXPECT_EQ(pass1.inserts, 1u);
  EXPECT_FLOAT_EQ(pass1.y0, 7.0f);

  // Pass 2 reuses both `bias_slot` (`source_buffer`) and `bias_storage.data()`
  // (`data_ptr`) with `b[0] = 10`, exercising `bias_content_hash` and bias
  // `key_to_offset_` invalidation: `y[0] = 2 * 3 + 10 = 16`.
  ASSERT_OK_AND_ASSIGN(const PassResult pass2, run_pass(/*w0=*/3.0f,
                                                        /*b0=*/10.0f));
  EXPECT_EQ(pass2.inserts, 2u);
  EXPECT_FLOAT_EQ(pass2.y0, 16.0f);

  // Pass 3 reuses both `kernel_slot` (`source_buffer`) and
  // `kernel_storage.data()` (`data_ptr`) with `w[0] = -5`, exercising
  // `kernel_content_hash` and kernel `key_to_offset_` invalidation:
  // `y[0] = 2 * (-5) + 10 = 0`.
  ASSERT_OK_AND_ASSIGN(const PassResult pass3, run_pass(/*w0=*/-5.0f,
                                                        /*b0=*/10.0f));
  EXPECT_EQ(pass3.inserts, 3u);
  EXPECT_FLOAT_EQ(pass3.y0, 0.0f);

  // Also exercise `MakeSourceKeyLocked` when the bias fingerprint has
  // `source_buffer_id == 0` (e.g. `DefineConstantTensor` constants) while
  // the kernel buffer relocates to a new `data_ptr`.
  xnn_weights_cache_t cache = state.weights_cache();
  state.SetFinalized(false);
  constexpr uint64_t kKernelBufferId = 42;
  const std::byte kernel_ptr1 = std::byte{2};
  const std::byte kernel_ptr2 = std::byte{3};
  const std::byte bias_raw = std::byte{4};
  const XnnConstantFingerprint fps1[] = {
      {.data_ptr = &kernel_ptr1,
       .source_buffer_id = kKernelBufferId,
       .content_hash = 0x1111ULL,
       .min_packed_bytes = 16},
      {.data_ptr = &bias_raw,
       .source_buffer_id = 0,
       .content_hash = 0x2222ULL,
       .min_packed_bytes = 4},
  };
  NotifyXnnWeightsCacheConstantFingerprints(cache, fps1);
  const xnn_weights_cache_look_up_key key1{.seed = 7,
                                           .kernel = &kernel_ptr1,
                                           .bias = &bias_raw,
                                           .fingerprint_id = 9};
  void* reserved = cache->reserve_space(cache->context, 16);
  ASSERT_NE(reserved, nullptr);
  const size_t off1 =
      cache->look_up_or_insert(cache->context, &key1, reserved, 16);

  // Relocated kernel `kernel_ptr2` with the same `(kKernelBufferId, bias_raw,
  // 0x2222)` hits.
  const XnnConstantFingerprint fps2[] = {{.data_ptr = &kernel_ptr2,
                                          .source_buffer_id = kKernelBufferId,
                                          .content_hash = 0x1111ULL,
                                          .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fps2);
  const xnn_weights_cache_look_up_key key2{.seed = 7,
                                           .kernel = &kernel_ptr2,
                                           .bias = &bias_raw,
                                           .fingerprint_id = 9};
  EXPECT_EQ(cache->look_up(cache->context, &key2), off1);

  // Reusing `&bias_raw` (`source_buffer_id == 0`) with a different
  // `content_hash` must miss both `key_to_offset_` and `source_key_to_offset_`.
  const XnnConstantFingerprint fps3[] = {{.data_ptr = &bias_raw,
                                          .source_buffer_id = 0,
                                          .content_hash = 0x9999ULL,
                                          .min_packed_bytes = 4}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fps3);
  EXPECT_EQ(cache->look_up(cache->context, &key2), SIZE_MAX);
  state.SetFinalized(true);
}

TEST(SharedXnnpackStateTest,
     CorruptTruncatedAndHashMismatchedDiskCacheFallsBackToColdPacking) {
  constexpr int kDim = 32;
  std::vector<float> w_vals(kDim * kDim, 0.0f);
  w_vals[0] = 2.5f;
  TensorHandle w({.name = "blk.0.attn_q.weight",
                  .type = Type::kFP32,
                  .shape = {kDim, kDim},
                  .buffer = w_vals});
  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;

  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/corrupt_fallback_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  uint64_t valid_hash = 0;
  std::vector<char> valid_bytes;
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    valid_hash = ComputeModelCompatibilityHash(layout, {out});
    SharedXnnpackState state(cache_path);
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(valid_hash);
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetFinalized(true);
    state.SaveWeightCacheIfNeeded();

    std::ifstream in(cache_path, std::ios::binary | std::ios::ate);
    ASSERT_TRUE(in.good());
    const std::streamoff size = in.tellg();
    ASSERT_GT(size, 64);
    in.seekg(0, std::ios::beg);
    valid_bytes.resize(static_cast<size_t>(size));
    ASSERT_TRUE(in.read(valid_bytes.data(), size));
  }

  auto verify_cold_fallback = [&](absl::Span<const char> raw_bytes,
                                  uint64_t expected_hash) {
    {
      std::ofstream out(cache_path, std::ios::binary | std::ios::trunc);
      ASSERT_TRUE(out.good());
      out.write(raw_bytes.data(),
                static_cast<std::streamsize>(raw_bytes.size()));
      ASSERT_TRUE(out.good());
    }
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    SharedXnnpackState state(cache_path);
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(expected_hash);
    EXPECT_FALSE(state.HasPreloadedDiskCache());

    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetFinalized(true);
    EXPECT_EQ(state.inserts(), 1u);

    std::vector<float> input(kDim, 0.0f);
    input[0] = 4.0f;
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> y,
                         runner.ReadOutputAs<float>(out));
    EXPECT_FLOAT_EQ(y.data()[0], 10.0f);
  };

  // 1. Hash-mismatched cache file.
  verify_cold_fallback(valid_bytes, valid_hash ^ 0x1ULL);

  // 2. Truncated mid-payload cache file.
  verify_cold_fallback(
      absl::MakeConstSpan(valid_bytes.data(), valid_bytes.size() - 16),
      valid_hash);

  // 3. Corrupt header with huge entry count in a tiny file (must not OOM on
  // reserve).
  std::vector<char> huge_count(valid_bytes.begin(), valid_bytes.begin() + 64);
  const uint64_t bogus_count = 999999ULL;
  std::memcpy(huge_count.data() + 16, &bogus_count, sizeof(bogus_count));
  verify_cold_fallback(huge_count, valid_hash);

  // 4. Corrupt magic bytes.
  std::vector<char> bad_magic = valid_bytes;
  bad_magic[0] ^= 0xFF;
  verify_cold_fallback(bad_magic, valid_hash);
}

#if defined(__linux__) || defined(__APPLE__)
TEST(SharedXnnpackStateTest, ColdDiskCacheStreamLifecycleAndModelHash) {
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/cold_stream_lifecycle_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  // Without a cache path, cold streaming is never available.
  {
    SharedXnnpackState no_path_state;
    ASSERT_OK(no_path_state.EnsureInitialized());
    no_path_state.PrepareWeightCacheForModel(42);
    EXPECT_FALSE(no_path_state.CanStreamColdDiskCache());
    EXPECT_FALSE(no_path_state.BeginColdDiskCacheStream());
    EXPECT_TRUE(no_path_state.FinishColdDiskCacheStream());
  }

  SharedXnnpackState state(cache_path,
                           SharedXnnpackState::kDefaultKvStrideAlignment,
                           /*weight_cache_model_token=*/"cold_stream_tok");
  ASSERT_OK(state.EnsureInitialized());
  // A token preload of a missing cache still needs a model hash, and cannot
  // stream without one.
  state.PreloadWeightCache();
  EXPECT_FALSE(state.HasPreloadedDiskCache());
  EXPECT_TRUE(state.NeedsModelHash());
  EXPECT_FALSE(state.BeginColdDiskCacheStream());
  // A zero model hash is normalized so the streamed header stays valid.
  state.PrepareWeightCacheForModel(0);
  EXPECT_FALSE(state.NeedsModelHash());
  EXPECT_TRUE(state.CanStreamColdDiskCache());

  ASSERT_TRUE(state.BeginColdDiskCacheStream());
  // Only one stream can be open at a time.
  EXPECT_FALSE(state.BeginColdDiskCacheStream());
  // Unknown entries are rejected without being written.
  const std::byte payload[1] = {};
  EXPECT_FALSE(state.FlushColdStreamEntry(/*offset=*/0, payload));
  // Aborting discards the temporary file and installs no cache.
  state.AbortColdDiskCacheStream();
  EXPECT_FALSE(std::ifstream(cache_path).good());

  // Finishing an empty stream succeeds without installing a cache file, and a
  // new stream can be started afterwards.
  ASSERT_TRUE(state.BeginColdDiskCacheStream());
  EXPECT_TRUE(state.FinishColdDiskCacheStream());
  EXPECT_FALSE(std::ifstream(cache_path).good());
  EXPECT_FALSE(state.HasPreloadedDiskCache());
  EXPECT_TRUE(state.CanStreamColdDiskCache());
}

// Counts the entries of `dir` whose name starts with `prefix`.
int CountDirEntriesWithPrefix(const std::string& dir,
                              absl::string_view prefix) {
  DIR* d = opendir(dir.c_str());
  if (d == nullptr) return -1;
  int count = 0;
  while (const dirent* entry = readdir(d)) {
    if (absl::string_view(entry->d_name).substr(0, prefix.size()) == prefix) {
      ++count;
    }
  }
  closedir(d);
  return count;
}

TEST(SharedXnnpackStateTest, ColdDiskCacheStreamFlushClaimsEntryAndTeardown) {
  const std::string dir =
      absl::StrCat(::testing::TempDir(), "/cold_stream_flush_claim_test");
  ASSERT_TRUE(mkdir(dir.c_str(), 0700) == 0 || errno == EEXIST);
  const std::string cache_path = absl::StrCat(dir, "/cache.xnwc");
  constexpr absl::string_view kTmpPrefix = "cache.xnwc.tmp.";
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  {
    SharedXnnpackState state(cache_path,
                             SharedXnnpackState::kDefaultKvStrideAlignment,
                             /*weight_cache_model_token=*/"flush_claim_tok");
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(42);
    ASSERT_TRUE(state.BeginColdDiskCacheStream());
    EXPECT_EQ(CountDirEntriesWithPrefix(dir, kTmpPrefix), 1);

    xnn_weights_cache_t cache = state.weights_cache();
    const std::byte kernel = std::byte{1};
    const XnnConstantFingerprint fps[] = {{.data_ptr = &kernel,
                                           .source_buffer_id = 11,
                                           .content_hash = 0x1234ULL,
                                           .min_packed_bytes = 16}};
    NotifyXnnWeightsCacheConstantFingerprints(cache, fps);
    const xnn_weights_cache_look_up_key key{
        .seed = 3, .kernel = &kernel, .bias = nullptr, .fingerprint_id = 5};
    void* reserved = cache->reserve_space(cache->context, 64);
    ASSERT_NE(reserved, nullptr);
    std::memset(reserved, 0x5a, 64);
    const size_t offset =
        cache->look_up_or_insert(cache->context, &key, reserved, 64);
    ASSERT_NE(offset, SIZE_MAX);
    ASSERT_EQ(cache->look_up(cache->context, &key), offset);

    const auto* payload = static_cast<const std::byte*>(reserved);
    // A payload that does not match the entry is rejected.
    EXPECT_FALSE(state.FlushColdStreamEntry(offset, payload + 1));
    EXPECT_TRUE(state.FlushColdStreamEntry(offset, payload));
    // Flushing the same entry again is rejected instead of writing a duplicate
    // record.
    EXPECT_FALSE(state.FlushColdStreamEntry(offset, payload));
    // The streamed entry no longer resolves, so XNNPACK repacks instead of
    // reading a null address.
    EXPECT_EQ(cache->look_up(cache->context, &key), SIZE_MAX);
    EXPECT_EQ(cache->offset_to_addr(cache->context, offset), nullptr);
    // Presence queries and saving agree with lookups while streaming.
    EXPECT_FALSE(state.ContainsKernel(&kernel));
    state.SaveWeightCacheIfNeeded();
    EXPECT_FALSE(std::ifstream(cache_path).good());
  }
  // Destroying the state with an open stream unlinks its temp file and
  // installs no cache.
  EXPECT_EQ(CountDirEntriesWithPrefix(dir, kTmpPrefix), 0);
  EXPECT_FALSE(std::ifstream(cache_path).good());

  // `delete_cache` also discards an open stream, and later flushes fail.
  SharedXnnpackState state(cache_path,
                           SharedXnnpackState::kDefaultKvStrideAlignment,
                           /*weight_cache_model_token=*/"flush_claim_tok");
  ASSERT_OK(state.EnsureInitialized());
  state.PrepareWeightCacheForModel(42);
  ASSERT_TRUE(state.BeginColdDiskCacheStream());
  EXPECT_EQ(CountDirEntriesWithPrefix(dir, kTmpPrefix), 1);
  xnn_weights_cache_t cache = state.weights_cache();
  EXPECT_EQ(cache->delete_cache(cache->context), xnn_status_success);
  EXPECT_EQ(CountDirEntriesWithPrefix(dir, kTmpPrefix), 0);
  const std::byte payload[1] = {};
  EXPECT_FALSE(state.FlushColdStreamEntry(/*offset=*/0, payload));
  EXPECT_TRUE(state.FinishColdDiskCacheStream());
  EXPECT_FALSE(std::ifstream(cache_path).good());
}

// Inserts `num_entries` fingerprinted 64-byte entries into an open cold stream
// of `state`; returns their offsets and payloads.
std::vector<std::pair<size_t, const std::byte*>> InsertColdStreamEntries(
    SharedXnnpackState& state, std::vector<std::byte>& kernels) {
  std::vector<std::pair<size_t, const std::byte*>> entries;
  xnn_weights_cache_t cache = state.weights_cache();
  for (size_t i = 0; i < kernels.size(); ++i) {
    const XnnConstantFingerprint fps[] = {{.data_ptr = &kernels[i],
                                           .source_buffer_id = 100 + i,
                                           .content_hash = 0x1000ULL + i,
                                           .min_packed_bytes = 16}};
    NotifyXnnWeightsCacheConstantFingerprints(cache, fps);
    // No XNNPACK fingerprint, so reloading doesn't validate one.
    const xnn_weights_cache_look_up_key key{
        .seed = 3, .kernel = &kernels[i], .bias = nullptr, .fingerprint_id = 0};
    void* reserved = cache->reserve_space(cache->context, 64);
    if (reserved == nullptr) return {};
    std::memset(reserved, static_cast<int>(i + 1), 64);
    const size_t offset =
        cache->look_up_or_insert(cache->context, &key, reserved, 64);
    if (offset == SIZE_MAX) return {};
    entries.emplace_back(offset, static_cast<const std::byte*>(reserved));
  }
  return entries;
}

TEST(SharedXnnpackStateTest, ColdDiskCacheStreamFinishInstallsFlushedEntries) {
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/cold_stream_finish_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  std::vector<std::byte> kernels(8);
  {
    SharedXnnpackState state(cache_path,
                             SharedXnnpackState::kDefaultKvStrideAlignment,
                             /*weight_cache_model_token=*/"finish_tok");
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(42);
    ASSERT_TRUE(state.BeginColdDiskCacheStream());
    const std::vector<std::pair<size_t, const std::byte*>> entries =
        InsertColdStreamEntries(state, kernels);
    ASSERT_EQ(entries.size(), kernels.size());
    std::atomic<int> flushed{0};
    std::vector<std::thread> threads;
    for (const auto& [offset, payload] : entries) {
      threads.emplace_back([&state, &flushed, offset, payload] {
        if (state.FlushColdStreamEntry(offset, payload)) {
          flushed.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (std::thread& t : threads) t.join();
    EXPECT_EQ(flushed.load(std::memory_order_relaxed),
              static_cast<int>(kernels.size()));
    // Patches the entry count, installs the cache file and reloads it.
    EXPECT_TRUE(state.FinishColdDiskCacheStream());
  }
  EXPECT_TRUE(std::ifstream(cache_path).good());
  SharedXnnpackState warm_state(cache_path,
                                SharedXnnpackState::kDefaultKvStrideAlignment,
                                /*weight_cache_model_token=*/"finish_tok");
  ASSERT_OK(warm_state.EnsureInitialized());
  warm_state.PrepareWeightCacheForModel(42);
  EXPECT_TRUE(warm_state.HasPreloadedDiskCache());
}

TEST(SharedXnnpackStateTest, ColdDiskCacheStreamFinishWaitsForClaimedFlushes) {
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/cold_stream_finish_race_test.xnwc");
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  for (int iter = 0; iter < 20; ++iter) {
    std::remove(cache_path.c_str());
    std::vector<std::byte> kernels(16);
    std::atomic<int> flushed{0};
    {
      SharedXnnpackState state(cache_path,
                               SharedXnnpackState::kDefaultKvStrideAlignment,
                               /*weight_cache_model_token=*/"finish_race_tok");
      ASSERT_OK(state.EnsureInitialized());
      state.PrepareWeightCacheForModel(42);
      ASSERT_TRUE(state.BeginColdDiskCacheStream());
      const std::vector<std::pair<size_t, const std::byte*>> entries =
          InsertColdStreamEntries(state, kernels);
      ASSERT_EQ(entries.size(), kernels.size());
      std::vector<std::thread> threads;
      for (const auto& [offset, payload] : entries) {
        threads.emplace_back([&state, &flushed, offset, payload] {
          if (state.FlushColdStreamEntry(offset, payload)) {
            flushed.fetch_add(1, std::memory_order_relaxed);
          }
        });
      }
      // Racing flushes either land in the installed cache (`Finish` waits for
      // every claimed entry) or fail because the stream is already finished.
      const bool finished = state.FinishColdDiskCacheStream();
      for (std::thread& t : threads) t.join();
      EXPECT_TRUE(finished);
      EXPECT_FALSE(
          state.FlushColdStreamEntry(entries[0].first, entries[0].second));
    }
    // The cache file is complete once the state is destroyed.
    EXPECT_EQ(std::ifstream(cache_path).good(),
              flushed.load(std::memory_order_relaxed) > 0);
  }
}
#endif

TEST(SharedXnnpackStateTest,
     SaveWeightCacheSkipsUnfingerprintedZeroKernelHashEntries) {
  constexpr int kDim = 32;
  std::vector<float> w_vals(kDim * kDim, 0.0f);
  w_vals[0] = 1.5f;
  TensorHandle w({.name = "blk.0.attn_q.weight",
                  .type = Type::kFP32,
                  .shape = {kDim, kDim},
                  .buffer = w_vals});
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/skip_unfingerprinted_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  constexpr uint64_t kModelHash = 0xCAFE0001ULL;

  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    SharedXnnpackState state(cache_path);
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(kModelHash);
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());

    // Inject an un-fingerprinted cache entry (`kernel_hash == 0`).
    xnn_weights_cache_t cache = state.weights_cache();
    const std::byte unknown_kernel = std::byte{7};
    const xnn_weights_cache_look_up_key key{.seed = 1,
                                            .kernel = &unknown_kernel,
                                            .bias = nullptr,
                                            .fingerprint_id = 1};
    void* buf = cache->reserve_space(cache->context, 64);
    ASSERT_NE(buf, nullptr);
    EXPECT_NE(cache->look_up_or_insert(cache->context, &key, buf, 64),
              SIZE_MAX);
    state.SetFinalized(true);
    state.SaveWeightCacheIfNeeded();
  }

  // Reloading must succeed (ignoring the un-fingerprinted entry that was
  // skipped on write) and hit the fingerprinted weight entry.
  SharedXnnpackState warm_state(cache_path);
  ASSERT_OK(warm_state.EnsureInitialized());
  warm_state.PrepareWeightCacheForModel(kModelHash);
  EXPECT_TRUE(warm_state.HasPreloadedDiskCache());
}

TEST(SharedXnnpackStateTest,
     LowMemoryAndDiskCacheSupportBlockwiseQ8_0AndAffineInt4) {
  constexpr int kDim = 512;  // 512 * 512 >= kMinBytesToRelease (64 KiB)
  constexpr int kBlockSize = 32;
  constexpr int kBlocksPerRow = kDim / kBlockSize;

  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = 64;
  layout.layers = {LayerStateSpec::None()};

  auto make_q8_0 = [&](absl::string_view name) {
    std::vector<int8_t> data(kDim * kDim);
    for (int i = 0; i < kDim * kDim; ++i) {
      data[i] = static_cast<int8_t>((i * 7 + 3) % 31 - 15);
    }
    std::vector<float> scales(kDim * kBlocksPerRow);
    for (size_t b = 0; b < scales.size(); ++b) {
      scales[b] = 0.01f * static_cast<float>((b % 7) + 1);
    }
    return TensorHandle(
        {.name = std::string(name),
         .type = Type::kI8,
         .shape = {kDim, kDim},
         .buffer = std::move(data),
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::move(scales), std::vector<int64_t>{}, kBlockSize,
             /*quantized_dimension=*/0)});
  };

  auto make_q4_k = [&](absl::string_view name, int rows, float zp_bias) {
    auto buf = OwningCpuBuffer::Allocate<Type::kI4>(rows * kDim);
    int4_t* packed = buf->Span<int4_t>().data();
    for (int idx = 0; idx < (rows * kDim) / 2; ++idx) {
      packed[idx].a = static_cast<int8_t>((idx % 15) - 7);
      packed[idx].b = static_cast<int8_t>(((idx * 3 + 2) % 15) - 7);
    }
    std::vector<float> scales(rows * kBlocksPerRow);
    std::vector<float> zps(rows * kBlocksPerRow);
    for (size_t b = 0; b < scales.size(); ++b) {
      scales[b] = 0.02f * static_cast<float>((b % 5) + 1);
      zps[b] = zp_bias + ((b % 2 == 0) ? -1.5f : 1.0f);
    }
    return TensorHandle(
        {.name = std::string(name),
         .type = Type::kI4,
         .shape = {rows, kDim},
         .buffer = std::move(buf),
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::move(scales), ZeroPoints::Float(std::move(zps)), kBlockSize,
             /*quantized_dimension=*/0)});
  };

  // Compatibility hash must incorporate `float_zero_points`.
  {
    TensorHandle w_zp_a = make_q4_k("blk.0.ffn_gate.weight", kDim, -1.0f);
    TensorHandle w_zp_b = make_q4_k("blk.0.ffn_gate.weight", kDim, +2.0f);
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out_a(FullyConnected(x, Tensor<XnnpackMixinTag>(w_zp_a)));
    TensorHandle out_b(FullyConnected(x, Tensor<XnnpackMixinTag>(w_zp_b)));
    EXPECT_NE(ComputeModelCompatibilityHash(layout, {out_a}),
              ComputeModelCompatibilityHash(layout, {out_b}));
  }

  std::vector<float> input2(2 * kDim, 0.05f);
  std::vector<float> input1(kDim, 0.05f);

  // Reference (`low_memory = false`) outputs.
  TensorHandle ref_w_q8 = make_q8_0("blk.0.attn_q.weight");
  TensorHandle ref_w_q4k = make_q4_k("blk.0.ffn_up.weight", kDim, -0.5f);
  TensorHandle ref_emb = make_q4_k("token_embd.weight", /*rows=*/128, -0.5f);
  std::vector<float> ref_prefill;
  std::vector<float> ref_decode;
  {
    SharedXnnpackState ref_state;
    ASSERT_OK(ref_state.EnsureInitialized());
    Tensor<XnnpackMixinTag> xp(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    TensorHandle out_p(FullyConnected(
        FullyConnected(FullyConnected(xp, Tensor<XnnpackMixinTag>(ref_w_q8)),
                       Tensor<XnnpackMixinTag>(ref_w_q4k)),
        Tensor<XnnpackMixinTag>(ref_emb)));
    ASSERT_OK(PrepackGraphWeights({out_p}, /*num_threads=*/2, &ref_state));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner rp, XnnpackRunner::Create({out_p}));
    rp.SetWeightsCache(ref_state.weights_cache());
    rp.SetWorkspace(ref_state.workspace());
    ref_state.SetFinalized(false);
    ASSERT_OK(rp.PrepareRuntime());
    ref_state.SetFinalized(true);
    ASSERT_OK(rp.SetInput(TensorHandle(xp), input2));
    ASSERT_OK(rp.Run());
    ASSERT_OK_AND_ASSIGN(auto sp, rp.ReadOutputAs<float>(out_p));
    ref_prefill.assign(sp.begin(), sp.end());

    Tensor<XnnpackMixinTag> xd(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out_d(FullyConnected(
        FullyConnected(FullyConnected(xd, Tensor<XnnpackMixinTag>(ref_w_q8)),
                       Tensor<XnnpackMixinTag>(ref_w_q4k)),
        Tensor<XnnpackMixinTag>(ref_emb)));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner rd, XnnpackRunner::Create({out_d}));
    rd.SetWeightsCache(ref_state.weights_cache());
    rd.SetWorkspace(ref_state.workspace());
    ref_state.SetFinalized(false);
    ASSERT_OK(rd.PrepareRuntime());
    ref_state.SetFinalized(true);
    ASSERT_OK(rd.SetInput(TensorHandle(xd), input1));
    ASSERT_OK(rd.Run());
    ASSERT_OK_AND_ASSIGN(auto sd, rd.ReadOutputAs<float>(out_d));
    ref_decode.assign(sd.begin(), sd.end());
  }

  // `low_memory = true`: raw buffers + CPU symmetric fallback caches for
  // linear weights are released after prepack while `token_embd.weight` stays
  // intact, and decode hits the weights cache with zero fresh inserts.
  TensorHandle lm_w_q8 = make_q8_0("blk.0.attn_q.weight");
  TensorHandle lm_w_q4k = make_q4_k("blk.0.ffn_up.weight", kDim, -0.5f);
  TensorHandle lm_emb = make_q4_k("token_embd.weight", /*rows=*/128, -0.5f);
  {
    SharedXnnpackState lm_state;
    ASSERT_OK(lm_state.EnsureInitialized());
    Tensor<XnnpackMixinTag> xp(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    TensorHandle out_p(FullyConnected(
        FullyConnected(FullyConnected(xp, Tensor<XnnpackMixinTag>(lm_w_q8)),
                       Tensor<XnnpackMixinTag>(lm_w_q4k)),
        Tensor<XnnpackMixinTag>(lm_emb)));
    ASSERT_OK(PrepackGraphWeights({out_p}, /*num_threads=*/2, &lm_state));
    const size_t post_prepack_inserts = lm_state.inserts();
    EXPECT_EQ(post_prepack_inserts, 3u);

    ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& q8_bwq,
        lm_w_q8.GetQuantization()->As<BlockwiseQuantization>());
    ASSERT_OK_AND_ASSIGN(Buffer & q8_buf, lm_w_q8.GetBuffer());
    LockedBufferSpan<const std::byte> q8_lock = q8_buf.Lock();
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<const BlockwiseQuantization::CpuSymmetricFallback>
            fb_before,
        q8_bwq.GetOrCreateCpuSymmetricFallback(Type::kI8, kDim, kDim,
                                               q8_lock.data(), q8_lock.size()));
    std::weak_ptr<const BlockwiseQuantization::CpuSymmetricFallback> weak_fb =
        fb_before;
    fb_before.reset();
    q8_lock = LockedBufferSpan<const std::byte>::Empty();

    ASSERT_OK_AND_ASSIGN(XnnpackRunner rp, XnnpackRunner::Create({out_p}));
    rp.SetWeightsCache(lm_state.weights_cache());
    rp.SetWorkspace(lm_state.workspace());
    lm_state.SetFinalized(false);
    ASSERT_OK(rp.PrepareRuntime());
    lm_state.SetFinalized(true);
    EXPECT_EQ(lm_state.inserts(), post_prepack_inserts);
    EvictPackedGraphWeights({out_p}, &lm_state, "token_embd.weight");
    DetachCompiledGraphProducers({out_p});
    // `PrepareRuntime()` must clear `xnn_graph.cpu_fallback_refs()` and
    // `EvictPackedGraphWeights` must clear `bf16_cache_.cpu_fallback`, leaving
    // zero live owners of `CpuSymmetricFallback` while `rp` stays runnable.
    EXPECT_TRUE(weak_fb.expired());

    // `token_embd.weight` must remain intact for host embedding lookup.
    ASSERT_OK_AND_ASSIGN(const auto& emb_info, graph::GetInfo(lm_emb.GetRaw()));
    ASSERT_NE(emb_info.buffer, nullptr);
    EXPECT_EQ(emb_info.buffer->Lock().size(),
              static_cast<size_t>(128 * kDim / 2));

    ASSERT_OK(rp.SetInput(TensorHandle(xp), input2));
    ASSERT_OK(rp.Run());
    ASSERT_OK_AND_ASSIGN(auto sp, rp.ReadOutputAs<float>(out_p));
    EXPECT_EQ(std::vector<float>(sp.begin(), sp.end()), ref_prefill);

    Tensor<XnnpackMixinTag> xd(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out_d(FullyConnected(
        FullyConnected(FullyConnected(xd, Tensor<XnnpackMixinTag>(lm_w_q8)),
                       Tensor<XnnpackMixinTag>(lm_w_q4k)),
        Tensor<XnnpackMixinTag>(lm_emb)));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner rd, XnnpackRunner::Create({out_d}));
    rd.SetWeightsCache(lm_state.weights_cache());
    rd.SetWorkspace(lm_state.workspace());
    lm_state.SetFinalized(false);
    ASSERT_OK(rd.PrepareRuntime());
    lm_state.SetFinalized(true);
    EXPECT_EQ(lm_state.inserts(), post_prepack_inserts);
    ASSERT_OK(rd.SetInput(TensorHandle(xd), input1));
    ASSERT_OK(rd.Run());
    ASSERT_OK_AND_ASSIGN(auto sd, rd.ReadOutputAs<float>(out_d));
    EXPECT_EQ(std::vector<float>(sd.begin(), sd.end()), ref_decode);
  }
}

class CountingLazyTestBuffer final : public Buffer {
 public:
  CountingLazyTestBuffer(std::vector<std::byte> raw,
                         std::atomic<int>* mat_count)
      : raw_(std::move(raw)), mat_count_(mat_count) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<CountingLazyTestBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }
  absl::StatusOr<size_t> ByteSize() const override { return raw_.size(); }
  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }
  bool HasDeterministicRawHash() const override { return true; }
  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    mix_fn(state, raw_.data(), raw_.size());
  }
  LockedBufferSpan<const std::byte> Lock() override {
    absl::MutexLock lock(mu_);
    if (!materialized_.load(std::memory_order_relaxed)) {
      live_ = raw_;
      materialized_.store(true, std::memory_order_release);
      mat_count_->fetch_add(1, std::memory_order_relaxed);
    }
    return LockedBufferSpan<const std::byte>(
        live_.data(), [](const std::byte*) {}, live_.size());
  }
  void ReleaseMaterializedData() override {
    absl::MutexLock lock(mu_);
    materialized_.store(false, std::memory_order_release);
    live_.clear();
    live_.shrink_to_fit();
  }

 private:
  std::vector<std::byte> raw_;
  std::atomic<int>* mat_count_ = nullptr;
  mutable absl::Mutex mu_;
  std::vector<std::byte> live_;
  std::atomic<bool> materialized_{false};
};

TEST(SharedXnnpackStateTest,
     LowMemoryStreamsPrepackEvictionWithoutRematerialization) {
  constexpr int kDim = 64;
  constexpr int kBlocks = kDim / 32;

  auto make_lazy_i8 = [&](absl::string_view name, std::atomic<int>* mat_count) {
    std::vector<std::byte> raw(kDim * kDim);
    for (int i = 0; i < kDim * kDim; ++i) {
      raw[i] = static_cast<std::byte>(static_cast<int8_t>((i * 7) % 101 - 50));
    }
    std::vector<float> scales(kDim * kBlocks, 0.02f);
    auto bq = BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, kDim * kBlocks,
        [scales]() {
          return BlockwiseQuantization::MaterializedBlockwiseParams{.scales =
                                                                        scales};
        });
    auto buf = std::make_shared<CountingLazyTestBuffer>(raw, mat_count);
    return TensorHandle(TensorInit{.name = std::string(name),
                                   .type = Type::kI8,
                                   .shape = {kDim, kDim},
                                   .buffer = std::move(buf),
                                   .quantization = std::move(bq)});
  };

  auto make_lazy_q4k = [&](absl::string_view name,
                           std::atomic<int>* mat_count) {
    std::vector<std::byte> raw(kDim * kDim / 2);
    for (size_t i = 0; i < raw.size(); ++i) {
      int4_t pair{};
      pair.a = static_cast<int8_t>((static_cast<int>(i * 3) % 15) - 7);
      pair.b = static_cast<int8_t>((static_cast<int>(i * 5 + 1) % 15) - 7);
      std::memcpy(&raw[i], &pair, 1);
    }
    std::vector<float> scales(kDim * kBlocks, 0.03f);
    std::vector<float> fzps(kDim * kBlocks, -0.5f);
    auto bq = BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, kDim * kBlocks,
        [scales, fzps]() {
          return BlockwiseQuantization::MaterializedBlockwiseParams{
              .scales = scales, .float_zero_points = fzps};
        },
        BlockwiseQuantization::LazyOptions{
            .zero_points =
                BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat,
            .pre_sanitized = true});
    auto buf = std::make_shared<CountingLazyTestBuffer>(raw, mat_count);
    return TensorHandle(TensorInit{.name = std::string(name),
                                   .type = Type::kI4,
                                   .shape = {kDim, kDim},
                                   .buffer = std::move(buf),
                                   .quantization = std::move(bq)});
  };

  auto make_lazy_q4_0 = [&](absl::string_view name,
                            std::atomic<int>* mat_count) {
    std::vector<std::byte> raw(kDim * kDim / 2);
    for (size_t i = 0; i < raw.size(); ++i) {
      int4_t pair{};
      pair.a = static_cast<int8_t>((static_cast<int>(i * 11) % 15) - 7);
      pair.b = static_cast<int8_t>((static_cast<int>(i * 13 + 2) % 15) - 7);
      std::memcpy(&raw[i], &pair, 1);
    }
    std::vector<float> scales(kDim * kBlocks, 0.025f);
    auto bq = BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, kDim * kBlocks,
        [scales]() {
          return BlockwiseQuantization::MaterializedBlockwiseParams{.scales =
                                                                        scales};
        },
        BlockwiseQuantization::LazyOptions{
            .zero_points = BlockwiseQuantization::ZeroPointPresence::kNone,
            .pre_sanitized = true});
    auto buf = std::make_shared<CountingLazyTestBuffer>(raw, mat_count);
    return TensorHandle(TensorInit{.name = std::string(name),
                                   .type = Type::kI4,
                                   .shape = {kDim, kDim},
                                   .buffer = std::move(buf),
                                   .quantization = std::move(bq)});
  };

  std::vector<float> input2(2 * kDim, 0.25f);
  std::vector<float> input1(kDim, -0.5f);

  // Reference (`low_memory = false`).
  std::atomic<int> ref_m0{0}, ref_m1{0}, ref_m2{0};
  TensorHandle rw0 = make_lazy_i8("blk.0.attn_q.weight", &ref_m0);
  TensorHandle rw1 = make_lazy_q4k("blk.0.ffn_gate.weight+up.weight", &ref_m1);
  TensorHandle rw2 = make_lazy_q4_0("blk.0.ffn_down.weight", &ref_m2);
  std::vector<float> ref_p, ref_d;
  {
    SharedXnnpackState st;
    ASSERT_OK(st.EnsureInitialized());
    auto run_ref = [&](int seq_len, absl::Span<const float> in,
                       std::vector<float>* result) {
      Tensor<XnnpackMixinTag> x(
          {.name = "x", .type = Type::kFP32, .shape = {seq_len, kDim}});
      TensorHandle out(FullyConnected(
          FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(rw0)),
                         Tensor<XnnpackMixinTag>(rw1)),
          Tensor<XnnpackMixinTag>(rw2)));
      ASSERT_OK_AND_ASSIGN(XnnpackRunner r, XnnpackRunner::Create({out}));
      r.SetWeightsCache(st.weights_cache());
      r.SetWorkspace(st.workspace());
      st.SetFinalized(false);
      ASSERT_OK(r.PrepareRuntime());
      st.SetFinalized(true);
      ASSERT_OK(r.SetInput(TensorHandle(x), in));
      ASSERT_OK(r.Run());
      ASSERT_OK_AND_ASSIGN(auto sp, r.ReadOutputAs<float>(out));
      result->assign(sp.begin(), sp.end());
    };
    run_ref(2, input2, &ref_p);
    run_ref(1, input1, &ref_d);
  }

  // Streaming `--low_memory` across Pass 1 (prefill) and Pass 2 (decode):
  // each lazy weight (including `+`-named fused weights) is materialized
  // exactly once during `PrepackGraphWeights`, immediately evicted (along with
  // its lazy `BlockwiseQuantization` scales), and never re-materialized during
  // `XnnpackRunner::Create` or Pass 2.
  std::atomic<int> lm_m0{0}, lm_m1{0}, lm_m2{0};
  TensorHandle lw0 = make_lazy_i8("blk.0.attn_q.weight", &lm_m0);
  TensorHandle lw1 = make_lazy_q4k("blk.0.ffn_gate.weight+up.weight", &lm_m1);
  TensorHandle lw2 = make_lazy_q4_0("blk.0.ffn_down.weight", &lm_m2);
  {
    SharedXnnpackState st;
    ASSERT_OK(st.EnsureInitialized());
    auto run_low_mem = [&](int seq_len, absl::Span<const float> in,
                           std::vector<float>* result) {
      Tensor<XnnpackMixinTag> x(
          {.name = "x", .type = Type::kFP32, .shape = {seq_len, kDim}});
      TensorHandle out(FullyConnected(
          FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(lw0)),
                         Tensor<XnnpackMixinTag>(lw1)),
          Tensor<XnnpackMixinTag>(lw2)));
      st.RegisterSubgraphWeightAliases({out}, /*skip_unmaterialized=*/true);
      ASSERT_OK(PrepackGraphWeights({out}, /*num_threads=*/2, &st,
                                    /*low_memory=*/true));
      // All 3 weights must already be evicted right after PrepackGraphWeights.
      EXPECT_FALSE(lw0.GetBufferPtr()->IsMaterialized());
      EXPECT_FALSE(lw1.GetBufferPtr()->IsMaterialized());
      EXPECT_FALSE(lw2.GetBufferPtr()->IsMaterialized());
      XnnpackBuildOptions build_opts;
      build_opts.prepacked_weight_lookup =
          [&st](const XnnPrepackedWeightQuery& q) {
            return st.LookupPrepackedWeight(q);
          };
      ASSERT_OK_AND_ASSIGN(XnnpackRunner r,
                           XnnpackRunner::Create({out}, std::move(build_opts)));
      r.SetWeightsCache(st.weights_cache());
      r.SetWorkspace(st.workspace());
      st.SetFinalized(false);
      ASSERT_OK(r.PrepareRuntime());
      st.SetFinalized(true);
      EvictPackedGraphWeights({out}, &st);
      DetachCompiledGraphProducers({out});
      ASSERT_OK(r.SetInput(TensorHandle(x), in));
      ASSERT_OK(r.Run());
      ASSERT_OK_AND_ASSIGN(auto sp, r.ReadOutputAs<float>(out));
      result->assign(sp.begin(), sp.end());
    };
    std::vector<float> lm_p, lm_d;
    run_low_mem(2, input2, &lm_p);
    EXPECT_EQ(lm_p, ref_p);
    EXPECT_EQ(lm_m0.load(std::memory_order_acquire), 1);
    EXPECT_EQ(lm_m1.load(std::memory_order_acquire), 1);
    EXPECT_EQ(lm_m2.load(std::memory_order_acquire), 1);

    // Pass 2 (decode): zero re-materializations and bit-exact output.
    run_low_mem(1, input1, &lm_d);
    EXPECT_EQ(lm_d, ref_d);
    EXPECT_EQ(lm_m0.load(std::memory_order_acquire), 1);
    EXPECT_EQ(lm_m1.load(std::memory_order_acquire), 1);
    EXPECT_EQ(lm_m2.load(std::memory_order_acquire), 1);
  }
}

TEST(SharedXnnpackStateTest, PrepackedSentinelIsNeverUsedForNonFcConsumers) {
  constexpr int kDim = 8;
  std::vector<float> w_vals(kDim * kDim);
  for (int i = 0; i < kDim * kDim; ++i) {
    w_vals[i] = static_cast<float>(i + 1) * 0.125f;
  }
  std::vector<std::byte> raw(w_vals.size() * sizeof(float));
  std::memcpy(raw.data(), w_vals.data(), raw.size());

  std::atomic<int> mat_count{0};
  auto buf = std::make_shared<CountingLazyTestBuffer>(raw, &mat_count);
  TensorHandle w(TensorInit{.name = "blk.0.shared_fp32.weight",
                            .type = Type::kFP32,
                            .shape = {kDim, kDim},
                            .buffer = std::move(buf)});

  SharedXnnpackState st;
  ASSERT_OK(st.EnsureInitialized());
  // Pass 1: prepack & evict `w` as an FC weight.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle fc_out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    ASSERT_OK(PrepackGraphWeights({fc_out}, /*num_threads=*/1, &st,
                                  /*low_memory=*/true));
    EXPECT_FALSE(w.GetBufferPtr()->IsMaterialized());
    EXPECT_EQ(mat_count.load(std::memory_order_acquire), 1);
  }

  // Pass 2: a single graph where `FullyConnected` is lowered BEFORE a non-FC
  // consumer (`Add`) sharing the exact same `graph::Tensor` `w`. Because
  // `DefineFullyConnectedWeights` must not cache sentinel IDs in
  // `tensor_index_`, `Add` must still re-materialize `w` and compute exact
  // `FC(x, w) + w`.
  Tensor<XnnpackMixinTag> x_same(
      {.name = "x_same", .type = Type::kFP32, .shape = {kDim, kDim}});
  Tensor<XnnpackMixinTag> w_t(w);
  TensorHandle same_graph_out(Add(FullyConnected(x_same, w_t), w_t));
  XnnpackBuildOptions build_opts;
  build_opts.prepacked_weight_lookup = [&st](const XnnPrepackedWeightQuery& q) {
    return st.LookupPrepackedWeight(q);
  };
  ASSERT_OK_AND_ASSIGN(
      XnnpackRunner r,
      XnnpackRunner::Create({same_graph_out}, std::move(build_opts)));
  r.SetWeightsCache(st.weights_cache());
  r.SetWorkspace(st.workspace());
  st.SetFinalized(false);
  ASSERT_OK(r.PrepareRuntime());
  st.SetFinalized(true);

  EXPECT_EQ(mat_count.load(std::memory_order_acquire), 2);
  // Identity matrix input `x_same = I` => `FC(I, w) = w^T`, so output is
  // `w^T + w`.
  std::vector<float> eye(kDim * kDim, 0.0f);
  for (int i = 0; i < kDim; ++i) {
    eye[i * kDim + i] = 1.0f;
  }
  ASSERT_OK(r.SetInput(TensorHandle(x_same), eye));
  ASSERT_OK(r.Run());
  ASSERT_OK_AND_ASSIGN(auto sp, r.ReadOutputAs<float>(same_graph_out));
  ASSERT_EQ(sp.size(), w_vals.size());
  for (int r_idx = 0; r_idx < kDim; ++r_idx) {
    for (int c_idx = 0; c_idx < kDim; ++c_idx) {
      const float expected =
          w_vals[c_idx * kDim + r_idx] + w_vals[r_idx * kDim + c_idx];
      EXPECT_NEAR(sp.data()[r_idx * kDim + c_idx], expected, 1e-4f);
    }
  }
}

TEST(SharedXnnpackStateTest, PrepackedSentinelExcludesScalarAndFp16Weights) {
  // 1. `[1, 1]` FP32 scalar weights must not use the sentinel fast path
  // because `xnn_subgraph_optimize_common_subgraphs` reads static scalar
  // `value.data` via `get_scalar_value_as_float` before `weights_cache`.
  {
    const float w_val = 3.5f;
    std::vector<std::byte> raw(sizeof(float));
    std::memcpy(raw.data(), &w_val, sizeof(float));
    std::atomic<int> mat_count{0};
    auto buf = std::make_shared<CountingLazyTestBuffer>(raw, &mat_count);
    TensorHandle w(TensorInit{.name = "blk.0.scalar.weight",
                              .type = Type::kFP32,
                              .shape = {1, 1},
                              .buffer = std::move(buf)});

    SharedXnnpackState st;
    ASSERT_OK(st.EnsureInitialized());
    {
      Tensor<XnnpackMixinTag> x(
          {.name = "x", .type = Type::kFP32, .shape = {1, 1}});
      TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
      ASSERT_OK(PrepackGraphWeights({out}, /*num_threads=*/1, &st,
                                    /*low_memory=*/true));
      EXPECT_EQ(mat_count.load(std::memory_order_acquire), 1);
      w.GetBufferPtr()->ReleaseMaterializedData();
    }

    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, 1}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    XnnpackBuildOptions build_opts;
    build_opts.prepacked_weight_lookup =
        [&st](const XnnPrepackedWeightQuery& q) {
          return st.LookupPrepackedWeight(q);
        };
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r,
                         XnnpackRunner::Create({out}, std::move(build_opts)));
    r.SetWeightsCache(st.weights_cache());
    r.SetWorkspace(st.workspace());
    st.SetFinalized(false);
    ASSERT_OK(r.PrepareRuntime());
    st.SetFinalized(true);

    // Must re-materialize instead of passing a sentinel pointer.
    EXPECT_EQ(mat_count.load(std::memory_order_acquire), 2);
    const std::vector<float> x_in = {2.0f};
    ASSERT_OK(r.SetInput(TensorHandle(x), x_in));
    ASSERT_OK(r.Run());
    ASSERT_OK_AND_ASSIGN(auto sp, r.ReadOutputAs<float>(out));
    ASSERT_EQ(sp.size(), 1u);
    EXPECT_FLOAT_EQ(sp.data()[0], 7.0f);
  }

  // 2. `FP16` weights must not use the sentinel fast path because
  // `xnn_subgraph_fallback_from_fp16_to_fp32` reads `value.data` on CPUs
  // without native FP16 GEMM before `weights_cache->look_up`.
  {
    constexpr int kDim = 8;
    std::vector<fp16_t> w_vals(kDim * kDim, fp16_t(0.0f));
    for (int i = 0; i < kDim; ++i) {
      w_vals[i * kDim + i] = fp16_t(2.0f);
    }
    std::vector<std::byte> raw(w_vals.size() * sizeof(fp16_t));
    std::memcpy(raw.data(), w_vals.data(), raw.size());
    std::atomic<int> mat_count{0};
    auto buf = std::make_shared<CountingLazyTestBuffer>(raw, &mat_count);
    TensorHandle w(TensorInit{.name = "blk.0.fp16.weight",
                              .type = Type::kFP16,
                              .shape = {kDim, kDim},
                              .buffer = std::move(buf)});

    SharedXnnpackState st;
    ASSERT_OK(st.EnsureInitialized());
    {
      Tensor<XnnpackMixinTag> x(
          {.name = "x", .type = Type::kFP16, .shape = {1, kDim}});
      TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
      ASSERT_OK(PrepackGraphWeights({out}, /*num_threads=*/1, &st,
                                    /*low_memory=*/true));
      EXPECT_EQ(mat_count.load(std::memory_order_acquire), 1);
      w.GetBufferPtr()->ReleaseMaterializedData();
    }

    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP16, .shape = {1, kDim}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    XnnpackBuildOptions build_opts;
    build_opts.prepacked_weight_lookup =
        [&st](const XnnPrepackedWeightQuery& q) {
          return st.LookupPrepackedWeight(q);
        };
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r,
                         XnnpackRunner::Create({out}, std::move(build_opts)));
    r.SetWeightsCache(st.weights_cache());
    r.SetWorkspace(st.workspace());
    st.SetFinalized(false);
    ASSERT_OK(r.PrepareRuntime());
    st.SetFinalized(true);

    // Must re-materialize instead of passing a sentinel pointer.
    EXPECT_EQ(mat_count.load(std::memory_order_acquire), 2);
    std::vector<fp16_t> x_in(kDim);
    for (int i = 0; i < kDim; ++i) {
      x_in[i] = fp16_t(static_cast<float>(i + 1));
    }
    ASSERT_OK(r.SetInput(TensorHandle(x), x_in));
    ASSERT_OK(r.Run());
    ASSERT_OK_AND_ASSIGN(auto sp, r.ReadOutputAs<fp16_t>(out));
    ASSERT_EQ(sp.size(), static_cast<size_t>(kDim));
    for (int i = 0; i < kDim; ++i) {
      EXPECT_NEAR(static_cast<float>(sp.data()[i]),
                  2.0f * static_cast<float>(i + 1), 1e-2f);
    }
  }
}

TEST(SharedXnnpackStateTest, PrepackedSentinelSkipsDynamicAndMismatchedBias) {
  constexpr int kDim = 8;
  std::vector<float> w_vals(kDim * kDim, 0.0f);
  for (int i = 0; i < kDim; ++i) {
    w_vals[i * kDim + i] = 2.0f;
  }
  std::vector<std::byte> raw(w_vals.size() * sizeof(float));
  std::memcpy(raw.data(), w_vals.data(), raw.size());

  std::atomic<int> mat_count{0};
  auto buf = std::make_shared<CountingLazyTestBuffer>(raw, &mat_count);
  TensorHandle w(TensorInit{.name = "blk.0.bias_test.weight",
                            .type = Type::kFP32,
                            .shape = {kDim, kDim},
                            .buffer = std::move(buf)});

  // 0. `PrepackGraphWeights` on a dynamic-bias FC must NOT prepack a spurious
  // no-bias entry or evict `w`.
  {
    SharedXnnpackState dyn_st;
    ASSERT_OK(dyn_st.EnsureInitialized());
    std::atomic<int> dyn_mat{0};
    auto dyn_buf = std::make_shared<CountingLazyTestBuffer>(raw, &dyn_mat);
    TensorHandle dyn_w(TensorInit{.name = "blk.0.dyn_bias_only.weight",
                                  .type = Type::kFP32,
                                  .shape = {kDim, kDim},
                                  .buffer = dyn_buf});
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> dyn_bias(
        {.name = "dyn_bias", .type = Type::kFP32, .shape = {kDim}});
    TensorHandle out(
        FullyConnected(x, Tensor<XnnpackMixinTag>(dyn_w), dyn_bias));
    ASSERT_OK(PrepackGraphWeights({out}, /*num_threads=*/1, &dyn_st,
                                  /*low_memory=*/true));
    EXPECT_EQ(dyn_mat.load(std::memory_order_acquire), 0);
    EXPECT_EQ(dyn_st.inserts(), 0u);
    ASSERT_OK_AND_ASSIGN(const auto& dyn_w_info,
                         graph::GetInfo(dyn_w.GetRaw()));
    EXPECT_FALSE(dyn_st.ContainsSourceWeight(
        SharedXnnpackState::MakeWeightIdentity(dyn_w_info)));
  }

  SharedXnnpackState st;
  ASSERT_OK(st.EnsureInitialized());
  // Prepack & evict `w` with NO bias.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    ASSERT_OK(PrepackGraphWeights({out}, /*num_threads=*/1, &st,
                                  /*low_memory=*/true));
    EXPECT_FALSE(w.GetBufferPtr()->IsMaterialized());
    EXPECT_EQ(mat_count.load(std::memory_order_acquire), 1);
  }

  // 1. Dynamic bias (external input): must NOT use a sentinel (XNNPACK's
  // dynamic-bias FC path bypasses `weights_cache->look_up`), must materialize
  // `w`, and compute exact `2 * x + dynamic_bias`.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> dyn_bias(
        {.name = "dyn_bias", .type = Type::kFP32, .shape = {kDim}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w), dyn_bias));
    XnnpackBuildOptions build_opts;
    build_opts.prepacked_weight_lookup =
        [&st](const XnnPrepackedWeightQuery& q) {
          return st.LookupPrepackedWeight(q);
        };
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r,
                         XnnpackRunner::Create({out}, std::move(build_opts)));
    r.SetWeightsCache(st.weights_cache());
    r.SetWorkspace(st.workspace());
    st.SetFinalized(false);
    ASSERT_OK(r.PrepareRuntime());
    st.SetFinalized(true);

    // Dynamic-bias FC reads `w`'s host buffer live during `Run()`; eviction
    // must keep `w` materialized even when `w` is cached from an earlier pass.
    EvictPackedGraphWeights({out}, &st);
    EXPECT_TRUE(w.GetBufferPtr()->IsMaterialized());

    EXPECT_EQ(mat_count.load(std::memory_order_acquire), 2);
    std::vector<float> x_in(kDim, 3.0f);
    std::vector<float> b_in(kDim, 0.5f);
    ASSERT_OK(r.SetInput(TensorHandle(x), x_in));
    ASSERT_OK(r.SetInput(TensorHandle(dyn_bias), b_in));
    ASSERT_OK(r.Run());
    ASSERT_OK_AND_ASSIGN(auto sp, r.ReadOutputAs<float>(out));
    for (int i = 0; i < kDim; ++i) {
      EXPECT_FLOAT_EQ(sp.data()[i], 6.5f);
    }
    w.GetBufferPtr()->ReleaseMaterializedData();
  }

  // 2. Different constant bias (`const_bias` vs `nullptr`): must miss
  // `LookupPrepackedWeight` instead of emitting a sentinel that would abort on
  // `SourceCacheKey` miss, re-materialize `w`, and produce `2 * x + 1`.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> const_bias(
        {.name = "blk.0.bias_test.bias",
         .type = Type::kFP32,
         .shape = {kDim},
         .buffer = std::vector<float>(kDim, 1.0f)});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w), const_bias));
    XnnpackBuildOptions build_opts;
    build_opts.prepacked_weight_lookup =
        [&st](const XnnPrepackedWeightQuery& q) {
          return st.LookupPrepackedWeight(q);
        };
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r,
                         XnnpackRunner::Create({out}, std::move(build_opts)));
    r.SetWeightsCache(st.weights_cache());
    r.SetWorkspace(st.workspace());
    st.SetFinalized(false);
    ASSERT_OK(r.PrepareRuntime());
    st.SetFinalized(true);

    EXPECT_EQ(mat_count.load(std::memory_order_acquire), 3);
    std::vector<float> x_in(kDim, 3.0f);
    ASSERT_OK(r.SetInput(TensorHandle(x), x_in));
    ASSERT_OK(r.Run());
    ASSERT_OK_AND_ASSIGN(auto sp, r.ReadOutputAs<float>(out));
    for (int i = 0; i < kDim; ++i) {
      EXPECT_FLOAT_EQ(sp.data()[i], 7.0f);
    }
  }
}

TEST(SharedXnnpackStateTest,
     LowMemoryReloadsAndWarmDiskCacheAvoidRematerialization) {
  constexpr int kDim = 64;
  std::vector<float> w_vals(kDim * kDim, 0.0f);
  for (int i = 0; i < kDim; ++i) {
    w_vals[i * kDim + i] = 1.5f;
  }
  std::vector<std::byte> raw(w_vals.size() * sizeof(float));
  std::memcpy(raw.data(), w_vals.data(), raw.size());

  auto make_w = [&](std::atomic<int>* mat_count) {
    auto buf = std::make_shared<CountingLazyTestBuffer>(raw, mat_count);
    return TensorHandle(TensorInit{.name = "blk.0.reload_fp32.weight",
                                   .type = Type::kFP32,
                                   .shape = {kDim, kDim},
                                   .buffer = std::move(buf)});
  };

  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;
  layout.layers = {LayerStateSpec::None()};

  const std::string cache_path =
      absl::StrCat(testing::TempDir(), "/low_mem_warm_cache_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  // 1. Cold compile: `ComputeModelCompatibilityHash` must NOT materialize the
  // lazy buffer (`HasDeterministicRawHash() == true`), and a freshly reloaded
  // `Buffer` (simulating `ReleaseLoadedWeightsIfCached()`) must hit the
  // prepacked cache with zero re-materialization and zero duplicate inserts.
  {
    SharedXnnpackState st(cache_path);
    ASSERT_OK(st.EnsureInitialized());
    std::atomic<int> mat1{0};
    TensorHandle w1 = make_w(&mat1);
    Tensor<XnnpackMixinTag> x1(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    TensorHandle out1(FullyConnected(x1, Tensor<XnnpackMixinTag>(w1)));

    // `EvictPackedGraphWeights` on an unmaterialized, uncached buffer must not
    // lock/materialize it.
    EvictPackedGraphWeights({out1}, &st);
    EXPECT_EQ(mat1.load(std::memory_order_acquire), 0);

    const uint64_t model_hash = ComputeModelCompatibilityHash(layout, {out1});
    EXPECT_EQ(mat1.load(std::memory_order_acquire), 0);
    st.PrepareWeightCacheForModel(model_hash);

    ASSERT_OK(PrepackGraphWeights({out1}, /*num_threads=*/1, &st,
                                  /*low_memory=*/true));
    EXPECT_EQ(mat1.load(std::memory_order_acquire), 1);
    EXPECT_FALSE(w1.GetBufferPtr()->IsMaterialized());
    const size_t inserts_after_prepack = st.inserts();
    EXPECT_EQ(inserts_after_prepack, 1u);

    XnnpackBuildOptions build_opts1;
    build_opts1.prepacked_weight_lookup =
        [&st](const XnnPrepackedWeightQuery& q) {
          return st.LookupPrepackedWeight(q);
        };
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r1,
                         XnnpackRunner::Create({out1}, std::move(build_opts1)));
    r1.SetWeightsCache(st.weights_cache());
    r1.SetWorkspace(st.workspace());
    st.SetFinalized(false);
    st.SetRecordingPassOrder(true);
    ASSERT_OK(r1.PrepareRuntime());
    st.SetRecordingPassOrder(false);
    st.SetFinalized(true);
    st.SaveWeightCacheIfNeeded();

    // Simulate `ReleaseLoadedWeightsIfCached()` followed by a fresh reload
    // allocating a brand-new unmaterialized `Buffer` for the same weight.
    std::atomic<int> mat2{0};
    TensorHandle w2 = make_w(&mat2);
    Tensor<XnnpackMixinTag> x2(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out2(FullyConnected(x2, Tensor<XnnpackMixinTag>(w2)));
    ASSERT_OK(PrepackGraphWeights({out2}, /*num_threads=*/1, &st,
                                  /*low_memory=*/true));
    EXPECT_EQ(mat2.load(std::memory_order_acquire), 0);
    XnnpackBuildOptions build_opts2;
    build_opts2.prepacked_weight_lookup =
        [&st](const XnnPrepackedWeightQuery& q) {
          return st.LookupPrepackedWeight(q);
        };
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r2,
                         XnnpackRunner::Create({out2}, std::move(build_opts2)));
    r2.SetWeightsCache(st.weights_cache());
    r2.SetWorkspace(st.workspace());
    st.SetFinalized(false);
    ASSERT_OK(r2.PrepareRuntime());
    st.SetFinalized(true);
    EXPECT_EQ(mat2.load(std::memory_order_acquire), 0);
    EXPECT_EQ(st.inserts(), inserts_after_prepack);
    std::vector<float> in2(kDim, 2.0f);
    ASSERT_OK(r2.SetInput(TensorHandle(x2), in2));
    ASSERT_OK(r2.Run());
    ASSERT_OK_AND_ASSIGN(auto sp2, r2.ReadOutputAs<float>(out2));
    for (int i = 0; i < kDim; ++i) {
      EXPECT_FLOAT_EQ(sp2.data()[i], 3.0f);
    }
  }

  // 2. Warm `.xnwc` reload under `--low_memory`: `PrepackGraphWeights` streams
  // single-FC disk-cache activation (0 fresh packing inserts) + immediate
  // eviction so `XnnpackRunner::Create` hits sentinels with O(1 layer) peak
  // RAM and zero re-materialization during full-graph build or subsequent runs.
  {
    SharedXnnpackState warm_st(cache_path);
    ASSERT_OK(warm_st.EnsureInitialized());
    std::atomic<int> mat3{0};
    TensorHandle w3 = make_w(&mat3);
    Tensor<XnnpackMixinTag> x3(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out3(FullyConnected(x3, Tensor<XnnpackMixinTag>(w3)));

    const uint64_t model_hash = ComputeModelCompatibilityHash(layout, {out3});
    EXPECT_EQ(mat3.load(std::memory_order_acquire), 0);
    warm_st.PrepareWeightCacheForModel(model_hash);
    ASSERT_TRUE(warm_st.HasPreloadedDiskCache());

    ASSERT_OK(PrepackGraphWeights({out3}, /*num_threads=*/1, &warm_st,
                                  /*low_memory=*/true));
    EXPECT_EQ(mat3.load(std::memory_order_acquire), 1);
    EXPECT_FALSE(w3.GetBufferPtr()->IsMaterialized());
    EXPECT_EQ(warm_st.inserts(), 0u);

    XnnpackBuildOptions build_opts3;
    build_opts3.prepacked_weight_lookup =
        [&warm_st](const XnnPrepackedWeightQuery& q) {
          return warm_st.LookupPrepackedWeight(q);
        };
    ASSERT_OK_AND_ASSIGN(XnnpackRunner r3,
                         XnnpackRunner::Create({out3}, std::move(build_opts3)));
    r3.SetWeightsCache(warm_st.weights_cache());
    r3.SetWorkspace(warm_st.workspace());
    warm_st.SetFinalized(false);
    ASSERT_OK(r3.PrepareRuntime());
    warm_st.SetFinalized(true);

    // Full-graph build + PrepareRuntime must hit sentinels and mmap disk cache
    // with zero additional materialization and zero fresh packing inserts.
    EXPECT_EQ(mat3.load(std::memory_order_acquire), 1);
    EXPECT_EQ(warm_st.inserts(), 0u);
    std::vector<float> in3(kDim, 2.0f);
    ASSERT_OK(r3.SetInput(TensorHandle(x3), in3));
    ASSERT_OK(r3.Run());
    ASSERT_OK_AND_ASSIGN(auto sp3, r3.ReadOutputAs<float>(out3));
    for (int i = 0; i < kDim; ++i) {
      EXPECT_FLOAT_EQ(sp3.data()[i], 3.0f);
    }
  }
}

TEST(SharedXnnpackStateTest, BufferAndQuantizationAssignmentRotatesId) {
  std::vector<std::byte> a_bytes(16, std::byte{1});
  std::vector<std::byte> b_bytes(16, std::byte{2});
  SpanCpuBuffer buf_a(a_bytes.data(), a_bytes.size());
  SpanCpuBuffer buf_b(b_bytes.data(), b_bytes.size());
  const uint64_t a_id_0 = buf_a.id();
  EXPECT_NE(a_id_0, buf_b.id());
  buf_a = buf_b;
  EXPECT_NE(buf_a.id(), a_id_0);
  EXPECT_NE(buf_a.id(), buf_b.id());
  const uint64_t a_id_1 = buf_a.id();
  buf_a = std::move(buf_b);
  EXPECT_NE(buf_a.id(), a_id_1);

  std::shared_ptr<OwningCpuBuffer> own_a =
      OwningCpuBuffer::Allocate<Type::kU8>(16);
  std::shared_ptr<OwningCpuBuffer> own_b =
      OwningCpuBuffer::Allocate<Type::kU8>(32);
  const uint64_t own_a_id_0 = own_a->id();
  EXPECT_NE(own_a_id_0, own_b->id());
  *own_a = std::move(*own_b);
  EXPECT_NE(own_a->id(), own_a_id_0);
  EXPECT_EQ(own_a->size(), 32u);
  const uint64_t own_a_id_1 = own_a->id();
  // Self-move must preserve both storage and id.
  OwningCpuBuffer& own_a_ref = *own_a;
  *own_a = std::move(own_a_ref);
  EXPECT_EQ(own_a->id(), own_a_id_1);
  EXPECT_EQ(own_a->size(), 32u);

  PerChannelAffineQuantization q_a({1.0f}, ZeroPoints::Int({0}), 0);
  PerChannelAffineQuantization q_b({2.0f}, ZeroPoints::Int({0}), 0);
  const uint64_t qa_id_0 = q_a.id();
  EXPECT_NE(qa_id_0, q_b.id());
  q_a = q_b;
  EXPECT_NE(q_a.id(), qa_id_0);
  EXPECT_NE(q_a.id(), q_b.id());
  const uint64_t qa_id_1 = q_a.id();
  q_a = std::move(q_b);
  EXPECT_NE(q_a.id(), qa_id_1);
}

TEST(SharedXnnpackStateTest,
     LowMemoryDoesNotEvictCompositeBufferWithSharedConstituent) {
  class CompositeTestBuffer final : public Buffer {
   public:
    CompositeTestBuffer(std::vector<std::byte> raw,
                        std::shared_ptr<Buffer> part,
                        std::atomic<int>* mat_count)
        : inner_(std::move(raw), mat_count), part_(std::move(part)) {}
    static internal::TypeId TypeId() {
      return internal::TypeId::Get<CompositeTestBuffer>();
    }
    internal::TypeId GetTypeId() const override { return TypeId(); }
    bool IsA(internal::TypeId id) const override { return id == TypeId(); }
    absl::StatusOr<size_t> ByteSize() const override {
      return inner_.ByteSize();
    }
    bool IsMaterialized() const override { return inner_.IsMaterialized(); }
    bool HasDeterministicRawHash() const override { return true; }
    void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                                 size_t),
                                  uint64_t* state) const override {
      inner_.HashDeterministicContent(mix_fn, state);
    }
    LockedBufferSpan<const std::byte> Lock() override { return inner_.Lock(); }
    void ReleaseMaterializedData() override {
      inner_.ReleaseMaterializedData();
      if (part_ != nullptr) {
        part_->ReleaseMaterializedData();
      }
    }
    void AppendConstituentBuffers(
        std::vector<const Buffer*>* out) const override {
      if (out != nullptr && part_ != nullptr) {
        out->push_back(part_.get());
      }
    }

   private:
    CountingLazyTestBuffer inner_;
    std::shared_ptr<Buffer> part_;
  };

  constexpr int kDim = 8;
  std::vector<float> vals(kDim * kDim, 1.0f);
  std::vector<std::byte> raw(vals.size() * sizeof(float));
  std::memcpy(raw.data(), vals.data(), raw.size());

  std::atomic<int> part_mat{0};
  std::atomic<int> comp_mat{0};
  auto shared_part = std::make_shared<CountingLazyTestBuffer>(raw, &part_mat);
  (void)shared_part->Lock();
  ASSERT_TRUE(shared_part->IsMaterialized());

  auto composite =
      std::make_shared<CompositeTestBuffer>(raw, shared_part, &comp_mat);
  TensorHandle w_comp(TensorInit{.name = "blk.0.part_a+part_b.weight",
                                 .type = Type::kFP32,
                                 .shape = {kDim, kDim},
                                 .buffer = composite});
  TensorHandle w_part(TensorInit{.name = "blk.0.part_a.weight",
                                 .type = Type::kFP32,
                                 .shape = {kDim, kDim},
                                 .buffer = shared_part});

  SharedXnnpackState st;
  ASSERT_OK(st.EnsureInitialized());
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {kDim, kDim}});
  Tensor<XnnpackMixinTag> fc_out =
      FullyConnected(x, Tensor<XnnpackMixinTag>(w_comp));
  TensorHandle add_out(Add(fc_out, Tensor<XnnpackMixinTag>(w_part)));

  // Because `shared_part` is also consumed by `Add`, `PrepackGraphWeights`
  // must NOT evict `w_comp` (which would concurrently evict `shared_part`).
  ASSERT_OK(PrepackGraphWeights({add_out}, /*num_threads=*/2, &st,
                                /*low_memory=*/true));
  EXPECT_TRUE(composite->IsMaterialized());
  EXPECT_TRUE(shared_part->IsMaterialized());
}

TEST(SharedXnnpackStateTest,
     SharedWeightWithBatchMatMulDoesNotPromotePrepackedFc) {
  constexpr int kDim = 8;
  std::vector<float> w_vals(kDim * kDim, 0.0f);
  for (int i = 0; i < kDim; ++i) {
    w_vals[i * kDim + i] = 2.0f;
  }
  std::vector<std::byte> raw(w_vals.size() * sizeof(float));
  std::memcpy(raw.data(), w_vals.data(), raw.size());
  std::atomic<int> mat_count{0};
  auto buf = std::make_shared<CountingLazyTestBuffer>(raw, &mat_count);
  TensorHandle w(TensorInit{.name = "blk.0.shared_bmm.weight",
                            .type = Type::kFP32,
                            .shape = {kDim, kDim},
                            .buffer = std::move(buf)});

  SharedXnnpackState st;
  ASSERT_OK(st.EnsureInitialized());
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
  // Share `w` between a non-lowered `BatchMatMul` (`adj_y = false`) and an
  // eligible `FullyConnected` in the same graph.
  Tensor<XnnpackMixinTag> bmm_out = BatchMatMul(
      x, Tensor<XnnpackMixinTag>(w), /*adj_x=*/false, /*adj_y=*/false);
  Tensor<XnnpackMixinTag> fc_out =
      FullyConnected(x, Tensor<XnnpackMixinTag>(w));
  TensorHandle combined(Add(bmm_out, fc_out));

  ASSERT_OK_AND_ASSIGN(XnnpackRunner r1, XnnpackRunner::Create({combined}));
  r1.SetWeightsCache(st.weights_cache());
  r1.SetWorkspace(st.workspace());
  st.SetFinalized(false);
  ASSERT_OK(r1.PrepareRuntime());
  st.SetFinalized(true);

  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& w_info,
                       graph::GetInfo(w.GetRaw()));
  const SharedXnnpackState::PrepackedFcKey fc_key{
      .weight = SharedXnnpackState::MakeWeightIdentity(w_info),
      .input_type = Type::kFP32,
      .output_type = Type::kFP32,
      .rows = kDim,
      .cols = kDim,
  };
  // `BatchMatMul` marks `w` ambiguous, so `PrepareRuntime` must not promote
  // `fc_key` into `prepacked_weight_meta_`.
  EXPECT_FALSE(st.ContainsPrepackedFc(fc_key));
}

TEST(SharedXnnpackStateTest, AttachSentinelsRejectsNonFcWeightUses) {
  constexpr int kDim = 32;
  std::vector<float> w_vals(kDim * kDim, 0.25f);
  TensorHandle w({.name = "blk.0.shared.weight",
                  .type = Type::kFP32,
                  .shape = {kDim, kDim},
                  .buffer = w_vals});
  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    state.RegisterSubgraphWeightAliases({out});
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetFinalized(true);
  }
  ASSERT_TRUE(state.HasCachedWeightExact("blk.0.shared.weight"));

  // Pure FC weight use: sentinel attachment succeeds.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> stub({.name = "blk.0.shared.weight",
                                  .type = Type::kFP32,
                                  .shape = {kDim, kDim}});
    TensorHandle out(FullyConnected(x, stub));
    EXPECT_TRUE(state.AttachSentinelsForCachedWeights(
        {out}, {TensorHandle(x)}, /*allow_sentinels=*/true));
  }

  // Same stub also consumed by a non-FC op (`Add`): must reject sentinels.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {kDim, kDim}});
    Tensor<XnnpackMixinTag> stub({.name = "blk.0.shared.weight",
                                  .type = Type::kFP32,
                                  .shape = {kDim, kDim}});
    TensorHandle out(Add(FullyConnected(x, stub), stub));
    EXPECT_FALSE(state.AttachSentinelsForCachedWeights(
        {out}, {TensorHandle(x)}, /*allow_sentinels=*/true));
  }

  // Stub used in FC with a non-static (external input) bias: XNNPACK lowers
  // this to `dynamic_fully_connected` bypassing `weights_cache`, so sentinels
  // must be rejected and rolled back.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> dynamic_bias(
        {.name = "dyn_bias", .type = Type::kFP32, .shape = {kDim}});
    Tensor<XnnpackMixinTag> stub({.name = "blk.0.shared.weight",
                                  .type = Type::kFP32,
                                  .shape = {kDim, kDim}});
    TensorHandle out(FullyConnected(
        x, stub, std::optional<Tensor<XnnpackMixinTag>>(dynamic_bias)));
    EXPECT_FALSE(state.AttachSentinelsForCachedWeights(
        {out}, {TensorHandle(x), TensorHandle(dynamic_bias)},
        /*allow_sentinels=*/true));
    ASSERT_OK_AND_ASSIGN(const auto& stub_info,
                         graph::GetInfo(TensorHandle(stub).GetRaw()));
    EXPECT_EQ(stub_info.buffer, nullptr);
  }

  // Stub used in FC with a static constant bias: sentinel attachment succeeds.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> static_bias(
        {.name = "blk.0.shared.bias",
         .type = Type::kFP32,
         .shape = {kDim},
         .buffer = std::vector<float>(kDim, 0.5f)});
    Tensor<XnnpackMixinTag> stub({.name = "blk.0.shared.weight",
                                  .type = Type::kFP32,
                                  .shape = {kDim, kDim}});
    TensorHandle out(FullyConnected(
        x, stub, std::optional<Tensor<XnnpackMixinTag>>(static_bias)));
    EXPECT_TRUE(state.AttachSentinelsForCachedWeights(
        {out}, {TensorHandle(x)}, /*allow_sentinels=*/true));
  }

  // Stub exposed directly as an external output: must reject sentinels.
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> stub({.name = "blk.0.shared.weight",
                                  .type = Type::kFP32,
                                  .shape = {kDim, kDim}});
    TensorHandle fc_out(FullyConnected(x, stub));
    EXPECT_FALSE(state.AttachSentinelsForCachedWeights(
        {fc_out, TensorHandle(stub)}, {TensorHandle(x)},
        /*allow_sentinels=*/true));
  }
}

struct StubFallbackConfig {
  int hidden_size = 256;
  mutable int build_calls = 0;
  mutable int bufferless_weight_calls = 0;
};

struct StubFallbackTraits {
  using Config = StubFallbackConfig;

  static DecoderLayout Layout(const Config& config) {
    DecoderLayout layout;
    layout.hidden_size = config.hidden_size;
    layout.vocab_size = config.hidden_size;
    layout.rotary_dim = 4;
    layout.layers = {LayerStateSpec::None()};
    return layout;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool /*last_token_logits_only*/,
      bool /*kv_only_prefix*/) {
    ++config.build_calls;
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle w, weights.Get("fc.weight"));
    if (auto info = graph::GetInfo(w.GetRaw());
        info.ok() && info->buffer == nullptr) {
      ++config.bufferless_weight_calls;
    }
    return BuildDecoderForwardGraph<Tag>(
        Layout(config), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          DecoderOutputs<Tag> out;
          out.key_caches.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          out.value_caches.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          out.conv_states.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          out.recurrent_states.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          if (seq_len == 2) {
            // Adding a bias changes the packed cache key for `fc.weight`,
            // causing a sentinel miss when `fc.weight` was served as a stub.
            Tensor<Tag> bias(TensorInit{
                .name = "fc.bias",
                .type = Type::kFP32,
                .shape = {config.hidden_size},
                .buffer = std::vector<float>(config.hidden_size, 0.5f)});
            out.logits = FullyConnected(in.embedded_input, Tensor<Tag>(w),
                                        std::optional<Tensor<Tag>>(bias));
          } else {
            out.logits = FullyConnected(in.embedded_input, Tensor<Tag>(w));
          }
          return out;
        });
  }
};

TEST(XnnpackRuntimeBackendTest,
     SentinelMissFallbackPermanentlyDisablesWeightStubs) {
  StubFallbackConfig cfg;
  // 256x256 FP32 = 256 KiB (> kMaxRetainedTinyBufferBytes), so the weight is
  // stubbed as bufferless on pass 2.
  std::vector<float> w_vals(cfg.hidden_size * cfg.hidden_size, 0.01f);
  ::litert::tensor::examples::LazyTensorMapping weights;
  ASSERT_OK(weights.Set(
      "fc.weight", TensorHandle({.name = "fc.weight",
                                 .type = Type::kFP32,
                                 .shape = {cfg.hidden_size, cfg.hidden_size},
                                 .buffer = w_vals})));

  XnnpackRuntimeBackend<StubFallbackTraits> backend(
      XnnpackBackendOptions{.num_threads = 1});

  // Pass 1 (`seq_len = 1`): cold compile packs `fc.weight` (without bias) and
  // records its bufferless stub.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> pass1,
      backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                      /*last_token_logits_only=*/false));
  EXPECT_NE(pass1, nullptr);
  EXPECT_EQ(cfg.build_calls, 1);
  EXPECT_EQ(cfg.bufferless_weight_calls, 0);

  // Pass 2 (`seq_len = 2`): receives bufferless stub for `fc.weight`, hits a
  // sentinel miss due to the bias key mismatch, disables weight stubs, and
  // retries cleanly with real weights.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> pass2,
      backend.Compile(cfg, weights, /*seq_len=*/2, /*cache_len=*/0,
                      /*last_token_logits_only=*/false));
  EXPECT_NE(pass2, nullptr);
  EXPECT_EQ(cfg.build_calls, 3);
  EXPECT_EQ(cfg.bufferless_weight_calls, 1);

  // Pass 3 (`seq_len = 3`): stubs remain permanently disabled, so `Compile`
  // builds only once with real weights and never serves bufferless stubs again.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> pass3,
      backend.Compile(cfg, weights, /*seq_len=*/3, /*cache_len=*/0,
                      /*last_token_logits_only=*/false));
  EXPECT_NE(pass3, nullptr);
  EXPECT_EQ(cfg.build_calls, 4);
  EXPECT_EQ(cfg.bufferless_weight_calls, 1);
}

TEST(XnnpackRuntimeBackendTest,
     CachedBufferlessLazyStubSurvivesSentinelMissAndRetriesWithRealWeights) {
  StubFallbackConfig cfg;
  cfg.hidden_size = 32;
  std::vector<float> w_vals(cfg.hidden_size * cfg.hidden_size, 0.25f);
  const std::string cache_path = absl::StrCat(
      ::testing::TempDir(), "/cached_lazy_stub_miss_retry_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  constexpr absl::string_view kToken = "lazy-stub-miss-token";

  // Cold run: populate v6 disk cache with `fc.weight` (no bias).
  {
    ::litert::tensor::examples::LazyTensorMapping cold_weights;
    ASSERT_OK(cold_weights.Set(
        "fc.weight", TensorHandle({.name = "fc.weight",
                                   .type = Type::kFP32,
                                   .shape = {cfg.hidden_size, cfg.hidden_size},
                                   .buffer = w_vals})));
    XnnpackRuntimeBackend<StubFallbackTraits> cold_backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> pass,
        cold_backend.Compile(cfg, cold_weights, /*seq_len=*/1, /*cache_len=*/0,
                             /*last_token_logits_only=*/false));
    ASSERT_NE(pass, nullptr);
  }

  // Verify `PreloadWeightCache()` initializes XNNPACK before validating v6
  // fingerprints on a fresh `SharedXnnpackState`.
  {
    SharedXnnpackState fresh_state(
        cache_path, SharedXnnpackState::kDefaultKvStrideAlignment,
        std::string(kToken));
    ASSERT_EQ(fresh_state.workspace(), nullptr);
    fresh_state.PreloadWeightCache();
    EXPECT_NE(fresh_state.workspace(), nullptr);
    EXPECT_TRUE(fresh_state.HasPreloadedDiskCache());
    EXPECT_TRUE(fresh_state.HasPreloadedWeight("fc.weight"));
  }

  // First verify that a pinned (non-reloadable) bufferless handle is rolled
  // back and rejected cleanly on retry instead of allowing a 1-byte sentinel
  // into `PrepareRuntime()` (run before `warm_backend` updates `cache_path`
  // with the biased entry).
  {
    XnnpackRuntimeBackend<StubFallbackTraits> pinned_backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    pinned_backend.PreloadWeightCache();
    ASSERT_TRUE(pinned_backend.HasPreloadedWeight("fc.weight"));
    ::litert::tensor::examples::LazyTensorMapping pinned_weights;
    TensorHandle pinned_stub({.name = "fc.weight",
                              .type = Type::kFP32,
                              .shape = {cfg.hidden_size, cfg.hidden_size}});
    ASSERT_OK(pinned_weights.Set("fc.weight", pinned_stub));
    StubFallbackConfig pinned_cfg;
    pinned_cfg.hidden_size = cfg.hidden_size;
    EXPECT_FALSE(pinned_backend
                     .Compile(pinned_cfg, pinned_weights, /*seq_len=*/2,
                              /*cache_len=*/0, /*last_token_logits_only=*/false)
                     .ok());
    ASSERT_OK_AND_ASSIGN(const auto& pinned_info,
                         graph::GetInfo(pinned_stub.GetRaw()));
    EXPECT_EQ(pinned_info.buffer, nullptr);
  }

  // Warm run: preload cache before `Compile()`, pre-cache a bufferless stub
  // directly into `LazyTensorMapping` (simulating an early lookup like
  // `embedding_name`), then compile `seq_len = 2` (which adds a bias and
  // triggers a sentinel miss). The retry must roll back the mutated sentinel,
  // evict the reloadable stub, reload real weights, and produce exact outputs.
  XnnpackRuntimeBackend<StubFallbackTraits> warm_backend(
      XnnpackBackendOptions{.num_threads = 1,
                            .weight_cache_path = cache_path,
                            .weight_cache_model_token = std::string(kToken)});
  warm_backend.PreloadWeightCache();
  ASSERT_TRUE(warm_backend.HasPreloadedWeight("fc.weight"));

  int real_loads = 0;
  ::litert::tensor::examples::LazyTensorMapping warm_weights(
      {{"fc.weight", "fc.weight"}},
      [&](absl::string_view /*ckpt_name*/) -> absl::StatusOr<TensorHandle> {
        if (warm_backend.HasPreloadedWeight("fc.weight")) {
          return TensorHandle({.name = "fc.weight",
                               .type = Type::kFP32,
                               .shape = {cfg.hidden_size, cfg.hidden_size}});
        }
        ++real_loads;
        return TensorHandle({.name = "fc.weight",
                             .type = Type::kFP32,
                             .shape = {cfg.hidden_size, cfg.hidden_size},
                             .buffer = w_vals});
      });
  // Pre-populate `LazyTensorMapping::tensors_` with the bufferless stub before
  // `Compile()`.
  ASSERT_OK_AND_ASSIGN(TensorHandle pre_cached, warm_weights.Get("fc.weight"));
  ASSERT_OK_AND_ASSIGN(const auto& pre_info,
                       graph::GetInfo(pre_cached.GetRaw()));
  ASSERT_EQ(pre_info.buffer, nullptr);

  StubFallbackConfig warm_cfg;
  warm_cfg.hidden_size = cfg.hidden_size;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> warm_pass,
      warm_backend.Compile(warm_cfg, warm_weights, /*seq_len=*/2,
                           /*cache_len=*/0, /*last_token_logits_only=*/false));
  EXPECT_EQ(real_loads, 1);
  // The pre-cached handle's buffer must have been rolled back to `nullptr`
  // rather than left holding a 1-byte sentinel.
  EXPECT_EQ(pre_info.buffer, nullptr);

  std::vector<float> embedded_in(2 * cfg.hidden_size, 1.0f);
  std::vector<float> mask_in(4, 0.0f);
  std::vector<float> cos_in(8, 1.0f);
  std::vector<float> sin_in(8, 0.0f);
  ForwardInputs inputs;
  inputs.embedded_input = embedded_in;
  inputs.attention_mask = mask_in;
  inputs.rope_cos = cos_in;
  inputs.rope_sin = sin_in;
  ASSERT_OK_AND_ASSIGN(ForwardOutputs out, warm_pass->Run(inputs));
  // Each output = 32 * (1.0 * 0.25) + 0.5 bias = 8.5.
  ASSERT_EQ(out.logits.size(), static_cast<size_t>(2 * cfg.hidden_size));
  for (float v : out.logits) {
    EXPECT_NEAR(v, 8.5f, 1e-4f);
  }
}

struct BiasAndShapeTestConfig {
  int hidden_size = 32;
  bool with_bias = false;
  bool unnamed_bias = false;
  float bias_value = 0.0f;
};

struct BiasAndShapeTestTraits {
  using Config = BiasAndShapeTestConfig;

  static DecoderLayout Layout(const Config& config) {
    DecoderLayout layout;
    layout.hidden_size = config.hidden_size;
    layout.vocab_size = config.hidden_size;
    layout.rotary_dim = 4;
    layout.layers = {LayerStateSpec::None()};
    return layout;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool /*last_token_logits_only*/,
      bool /*kv_only_prefix*/) {
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle w, weights.Get("fc.weight"));
    return BuildDecoderForwardGraph<Tag>(
        Layout(config), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          DecoderOutputs<Tag> out;
          out.key_caches.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          out.value_caches.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          out.conv_states.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          out.recurrent_states.push_back(Tensor<Tag>(TensorHandle::Invalid()));
          if (config.with_bias) {
            Tensor<Tag> bias(TensorInit{
                .name = config.unnamed_bias ? "" : "fc.bias",
                .type = Type::kFP32,
                .shape = {config.hidden_size},
                .buffer =
                    std::vector<float>(config.hidden_size, config.bias_value)});
            out.logits = FullyConnected(in.embedded_input, Tensor<Tag>(w),
                                        std::optional<Tensor<Tag>>(bias));
          } else {
            out.logits = FullyConnected(in.embedded_input, Tensor<Tag>(w));
          }
          return out;
        });
  }
};

TEST(XnnpackRuntimeBackendTest,
     NamedDiskCacheDoesNotCollideUnnamedBiasWithAbsentBias) {
  constexpr int kDim = 32;
  std::vector<float> w_vals(kDim * kDim, 0.25f);
  const std::string cache_path = absl::StrCat(
      ::testing::TempDir(), "/unnamed_bias_no_collision_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  constexpr absl::string_view kToken = "unnamed-bias-token";

  // 1. Save a disk cache entry with an unnamed bias (`bias_hash != 0`,
  //    `bias_name == ""`). On preload, it must NOT be advertised as a
  //    stub-resolvable entry (would collide with no-bias `DiskNameKey`).
  {
    BiasAndShapeTestConfig cfg{.hidden_size = kDim,
                               .with_bias = true,
                               .unnamed_bias = true,
                               .bias_value = 3.0f};
    ::litert::tensor::examples::LazyTensorMapping weights;
    ASSERT_OK(weights.Set("fc.weight", TensorHandle({.name = "fc.weight",
                                                     .type = Type::kFP32,
                                                     .shape = {kDim, kDim},
                                                     .buffer = w_vals})));
    XnnpackRuntimeBackend<BiasAndShapeTestTraits> backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> pass,
        backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                        /*last_token_logits_only=*/false));
    ASSERT_NE(pass, nullptr);
  }
  {
    XnnpackRuntimeBackend<BiasAndShapeTestTraits> warm_backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    warm_backend.PreloadWeightCache();
    EXPECT_FALSE(warm_backend.HasPreloadedWeight("fc.weight"));
  }

  // 2. Save a no-bias disk cache entry, then warm-compile an FC op that has an
  //    unnamed bias: the sentinel lookup must miss instead of reusing the
  //    no-bias entry, fall back to real weights, and apply the bias.
  std::remove(cache_path.c_str());
  {
    BiasAndShapeTestConfig cfg{.hidden_size = kDim, .with_bias = false};
    ::litert::tensor::examples::LazyTensorMapping weights;
    ASSERT_OK(weights.Set("fc.weight", TensorHandle({.name = "fc.weight",
                                                     .type = Type::kFP32,
                                                     .shape = {kDim, kDim},
                                                     .buffer = w_vals})));
    XnnpackRuntimeBackend<BiasAndShapeTestTraits> backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> pass,
        backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                        /*last_token_logits_only=*/false));
    ASSERT_NE(pass, nullptr);
  }
  {
    XnnpackRuntimeBackend<BiasAndShapeTestTraits> warm_backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    warm_backend.PreloadWeightCache();
    ASSERT_TRUE(warm_backend.HasPreloadedWeight("fc.weight"));
    int real_loads = 0;
    ::litert::tensor::examples::LazyTensorMapping weights(
        {{"fc.weight", "fc.weight"}},
        [&](absl::string_view) -> absl::StatusOr<TensorHandle> {
          if (warm_backend.HasPreloadedWeight("fc.weight")) {
            return TensorHandle({.name = "fc.weight",
                                 .type = Type::kFP32,
                                 .shape = {kDim, kDim}});
          }
          ++real_loads;
          return TensorHandle({.name = "fc.weight",
                               .type = Type::kFP32,
                               .shape = {kDim, kDim},
                               .buffer = w_vals});
        });
    BiasAndShapeTestConfig cfg{.hidden_size = kDim,
                               .with_bias = true,
                               .unnamed_bias = true,
                               .bias_value = 3.0f};
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> pass,
        warm_backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                             /*last_token_logits_only=*/false));
    EXPECT_EQ(real_loads, 1);
    std::vector<float> embedded_in(kDim, 1.0f);
    std::vector<float> mask_in(1, 0.0f);
    std::vector<float> cos_in(4, 1.0f);
    std::vector<float> sin_in(4, 0.0f);
    ForwardInputs inputs;
    inputs.embedded_input = embedded_in;
    inputs.attention_mask = mask_in;
    inputs.rope_cos = cos_in;
    inputs.rope_sin = sin_in;
    ASSERT_OK_AND_ASSIGN(ForwardOutputs out, pass->Run(inputs));
    // Expected = 32 * 0.25 + 3.0 bias = 11.0 (not 8.0 from the no-bias cache).
    ASSERT_EQ(out.logits.size(), static_cast<size_t>(kDim));
    for (float v : out.logits) {
      EXPECT_NEAR(v, 11.0f, 1e-4f);
    }
  }
}

TEST(XnnpackRuntimeBackendTest,
     NamedDiskCacheRejectsUndersizedShapeMismatchedEntry) {
  const std::string cache_path = absl::StrCat(
      ::testing::TempDir(), "/undersized_named_disk_entry_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  constexpr absl::string_view kToken = "shape-mismatch-token";

  // Cold run: save a 32x32 FP32 weight (`min_packed_bytes = 4096`).
  {
    constexpr int kSmallDim = 32;
    BiasAndShapeTestConfig cfg{.hidden_size = kSmallDim};
    ::litert::tensor::examples::LazyTensorMapping weights;
    ASSERT_OK(weights.Set("fc.weight",
                          TensorHandle({.name = "fc.weight",
                                        .type = Type::kFP32,
                                        .shape = {kSmallDim, kSmallDim},
                                        .buffer = std::vector<float>(
                                            kSmallDim * kSmallDim, 0.25f)})));
    XnnpackRuntimeBackend<BiasAndShapeTestTraits> backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> pass,
        backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                        /*last_token_logits_only=*/false));
    ASSERT_NE(pass, nullptr);
  }

  // Warm run with the same model token but a larger 64x64 FP32 weight
  // (`min_packed_bytes = 16384`): `FindOrActivateNamedDiskEntryLocked` must
  // reject the undersized cached entry and fall back to packing real weights.
  constexpr int kLargeDim = 64;
  std::vector<float> large_w(kLargeDim * kLargeDim, 0.5f);
  XnnpackRuntimeBackend<BiasAndShapeTestTraits> warm_backend(
      XnnpackBackendOptions{.num_threads = 1,
                            .weight_cache_path = cache_path,
                            .weight_cache_model_token = std::string(kToken)});
  warm_backend.PreloadWeightCache();
  ASSERT_TRUE(warm_backend.HasPreloadedWeight("fc.weight"));
  int real_loads = 0;
  ::litert::tensor::examples::LazyTensorMapping weights(
      {{"fc.weight", "fc.weight"}},
      [&](absl::string_view) -> absl::StatusOr<TensorHandle> {
        if (warm_backend.HasPreloadedWeight("fc.weight")) {
          return TensorHandle({.name = "fc.weight",
                               .type = Type::kFP32,
                               .shape = {kLargeDim, kLargeDim}});
        }
        ++real_loads;
        return TensorHandle({.name = "fc.weight",
                             .type = Type::kFP32,
                             .shape = {kLargeDim, kLargeDim},
                             .buffer = large_w});
      });
  BiasAndShapeTestConfig large_cfg{.hidden_size = kLargeDim};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> pass,
      warm_backend.Compile(large_cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                           /*last_token_logits_only=*/false));
  EXPECT_EQ(real_loads, 1);
  std::vector<float> embedded_in(kLargeDim, 1.0f);
  std::vector<float> mask_in(1, 0.0f);
  std::vector<float> cos_in(4, 1.0f);
  std::vector<float> sin_in(4, 0.0f);
  ForwardInputs inputs;
  inputs.embedded_input = embedded_in;
  inputs.attention_mask = mask_in;
  inputs.rope_cos = cos_in;
  inputs.rope_sin = sin_in;
  ASSERT_OK_AND_ASSIGN(ForwardOutputs out, pass->Run(inputs));
  // Expected = 64 * 0.5 = 32.0.
  ASSERT_EQ(out.logits.size(), static_cast<size_t>(kLargeDim));
  for (float v : out.logits) {
    EXPECT_NEAR(v, 32.0f, 1e-4f);
  }
}

// A blockwise INT8 (`Q8_0`/`Q6_K`) weight packed through the per-channel CPU
// symmetric fallback is cached under its tensor name, so warm starts serve it
// as a bufferless stub without unpacking it or rebuilding the fallback.
TEST(SharedXnnpackStateTest,
     BlockwiseInt8FallbackWeightIsServedAsBufferlessStubFromNamedCache) {
  constexpr int kRows = 64;
  constexpr int kCols = 128;
  constexpr int kBlockSize = 32;
  constexpr absl::string_view kName = "token_embd.weight";
  std::vector<int8_t> data(kRows * kCols);
  for (int i = 0; i < kRows * kCols; ++i) {
    data[i] = static_cast<int8_t>((i * 7 + 3) % 31 - 15);
  }
  std::vector<float> scales(kRows * kCols / kBlockSize);
  for (size_t b = 0; b < scales.size(); ++b) {
    scales[b] = 0.01f * static_cast<float>((b % 7) + 1);
  }
  std::vector<float> input(kCols);
  for (int i = 0; i < kCols; ++i) {
    input[i] = 0.05f * static_cast<float>(i % 19 - 9);
  }
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/q8_fallback_stub_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  auto compile_and_run =
      [&](SharedXnnpackState& state,
          const TensorHandle& w) -> absl::StatusOr<std::vector<float>> {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    if (!state.AttachSentinelsForCachedWeights({out}, {TensorHandle(x)},
                                               /*allow_sentinels=*/true)) {
      return absl::FailedPreconditionError("stub missed the cache");
    }
    state.RegisterSubgraphWeightAliases({out});
    LRT_TENSOR_ASSIGN_OR_RETURN(XnnpackRunner runner,
                                XnnpackRunner::Create({out}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    const absl::Status prepare_status = runner.PrepareRuntime();
    state.SetFinalized(true);
    if (state.ConsumeSentinelMiss()) {
      return absl::InternalError("stub missed the cache");
    }
    LRT_TENSOR_RETURN_IF_ERROR(prepare_status);
    LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(TensorHandle(x), input));
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
    LRT_TENSOR_ASSIGN_OR_RETURN(auto y, runner.ReadOutputAs<float>(out));
    return std::vector<float>(y.begin(), y.end());
  };

  std::vector<float> cold_out;
  {
    SharedXnnpackState state(cache_path,
                             SharedXnnpackState::kDefaultKvStrideAlignment,
                             /*weight_cache_model_token=*/"q8_model");
    ASSERT_OK(state.EnsureInitialized());
    state.PreloadWeightCache();
    TensorHandle w({.name = std::string(kName),
                    .type = Type::kI8,
                    .shape = {kRows, kCols},
                    .buffer = data,
                    .quantization = std::make_shared<BlockwiseQuantization>(
                        scales, std::vector<int64_t>{}, kBlockSize,
                        /*quantized_dimension=*/0)});
    ASSERT_OK_AND_ASSIGN(cold_out, compile_and_run(state, w));
    EXPECT_EQ(state.inserts(), 1u);
    EXPECT_TRUE(state.HasCachedWeightExact(kName));
    state.SaveWeightCacheIfNeeded();
  }

  SharedXnnpackState warm_state(cache_path,
                                SharedXnnpackState::kDefaultKvStrideAlignment,
                                /*weight_cache_model_token=*/"q8_model");
  ASSERT_OK(warm_state.EnsureInitialized());
  warm_state.PreloadWeightCache();
  EXPECT_TRUE(warm_state.HasPreloadedWeight(kName));
  // Bufferless metadata-only stub with empty block scales, as served by
  // `GgufLoader::LoadTensorMetadataOnly` for preloaded weights.
  TensorHandle stub({.name = std::string(kName),
                     .type = Type::kI8,
                     .shape = {kRows, kCols},
                     .quantization = std::make_shared<BlockwiseQuantization>(
                         std::vector<float>{}, std::vector<int64_t>{},
                         kBlockSize, /*quantized_dimension=*/0)});
  EXPECT_THAT(compile_and_run(warm_state, stub),
              IsOkAndHolds(ElementsAreArray(cold_out)));
  EXPECT_EQ(warm_state.inserts(), 0u);
}

TEST(XnnpackBackendOptionsTest, DynamicKvReshapeDefaultThreshold) {
  XnnpackBackendOptions defaults;
  EXPECT_GE(defaults.max_values_for_dynamic_kv_reshape, 16384);
}

TEST(SharedXnnpackStateTest, ScopedPerfCorePinAcceptsAnyThreadCount) {
  SharedXnnpackState state(/*weight_cache_path=*/"",
                           /*kv_stride_alignment=*/2);
  ASSERT_OK(state.EnsureInitialized());
  {
    const SharedXnnpackState::ScopedPerfCorePin pin(nullptr, 4);
  }
  {
    const SharedXnnpackState::ScopedPerfCorePin pin(&state, 0);
  }
  {
    const SharedXnnpackState::ScopedPerfCorePin pin(&state, 1);
  }
  {
    const SharedXnnpackState::ScopedPerfCorePin pin(&state, 4);
  }
}

TEST(SharedXnnpackStateTest, BucketedKvPrefixMatchesRingBufferOnceWrapped) {
  SharedXnnpackState state(/*weight_cache_path=*/"",
                           /*kv_stride_alignment=*/2);
  ASSERT_OK(state.EnsureInitialized());

  // Hybrid sliding-window (cap 5) + global (cap 12) layout: transitioning a
  // bucketed contiguous prefix across the sliding-window capacity must match
  // the fixed-stride ring-buffer slots once wrapped.
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2, /*head_dim=*/2,
                                           /*sliding_window=*/6),
                   LayerStateSpec::KvCache(/*num_kv_heads=*/2, /*head_dim=*/2,
                                           /*sliding_window=*/0)};
  SharedXnnpackState fixed_state(/*weight_cache_path=*/"",
                                 /*kv_stride_alignment=*/2);
  ASSERT_OK(state.ResetState(layout, /*target_max_seq_len=*/12));
  ASSERT_OK(fixed_state.ResetState(layout, /*target_max_seq_len=*/12));
  for (int pos = 0; pos < 8; ++pos) {
    const std::vector<float> k = Tokens(pos, 1, 0.0f);
    const std::vector<float> v = Tokens(pos, 1, 1000.0f);
    for (int l = 0; l < 2; ++l) {
      state.AppendKvTokens(l, layout.layers[l], pos, 1, k, v,
                           /*contiguous_active_prefix=*/true);
      fixed_state.AppendKvTokens(l, layout.layers[l], pos, 1, k, v,
                                 /*contiguous_active_prefix=*/false);
    }
  }
  // Local sliding-window layer (cap 5) has wrapped and must match fixed layout.
  const size_t local_floats =
      static_cast<size_t>(layout.layers[0].KvCacheSize(5));
  EXPECT_THAT(state.key_cache_span(0, local_floats),
              ElementsAreArray(fixed_state.key_cache_span(0, local_floats)));
  EXPECT_THAT(state.value_cache_span(0, local_floats),
              ElementsAreArray(fixed_state.value_cache_span(0, local_floats)));
}

TEST(SharedXnnpackStateTest,
     DiskCacheLargeMappingJoinsAsyncPrefetchOnTeardown) {
  // Exceed the 16 MiB async MADV_WILLNEED threshold (2048 x 2048 FP32 = 16 MiB
  // packed) and verify warm preload + immediate teardown joins cleanly.
  constexpr int kRows = 2048;
  constexpr int kCols = 2048;
  constexpr absl::string_view kName = "large.weight";
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/large_async_prefetch.xnwc");

  std::vector<float> weights(static_cast<size_t>(kRows) * kCols, 0.0f);
  weights[0] = 3.0f;
  auto buf = std::make_shared<SpanCpuBuffer>(weights);
  std::vector<float> input(kCols, 0.0f);
  input[0] = 2.0f;

  {
    SharedXnnpackState cold_state(cache_path,
                                  SharedXnnpackState::kDefaultKvStrideAlignment,
                                  /*weight_cache_model_token=*/"large_tok");
    ASSERT_OK(cold_state.EnsureInitialized());
    cold_state.PreloadWeightCache();
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
    TensorHandle w({.name = std::string(kName),
                    .type = Type::kFP32,
                    .shape = {kRows, kCols},
                    .buffer = buf});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
    cold_state.RegisterSubgraphWeightAliases({out});
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out}));
    runner.SetWeightsCache(cold_state.weights_cache());
    runner.SetWorkspace(cold_state.workspace());
    cold_state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    cold_state.SetFinalized(true);
    cold_state.SaveWeightCacheIfNeeded();
  }

  // Warm preload + immediate destruction without running inference.
  {
    SharedXnnpackState immediate_teardown(
        cache_path, SharedXnnpackState::kDefaultKvStrideAlignment,
        /*weight_cache_model_token=*/"large_tok");
    ASSERT_OK(immediate_teardown.EnsureInitialized());
    immediate_teardown.PreloadWeightCache();
    EXPECT_TRUE(immediate_teardown.HasPreloadedDiskCache());
    EXPECT_TRUE(immediate_teardown.HasPreloadedWeight(kName));
  }

  // Warm preload + stub inference verifying packed data reads accurately.
  {
    SharedXnnpackState warm_state(cache_path,
                                  SharedXnnpackState::kDefaultKvStrideAlignment,
                                  /*weight_cache_model_token=*/"large_tok");
    ASSERT_OK(warm_state.EnsureInitialized());
    warm_state.PreloadWeightCache();
    ASSERT_TRUE(warm_state.HasPreloadedDiskCache());
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
    TensorHandle stub({.name = std::string(kName),
                       .type = Type::kFP32,
                       .shape = {kRows, kCols}});
    TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(stub)));
    ASSERT_TRUE(
        warm_state.AttachSentinelsForCachedWeights({out}, {TensorHandle(x)},
                                                   /*allow_sentinels=*/true));
    warm_state.RegisterSubgraphWeightAliases({out});
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out}));
    runner.SetWeightsCache(warm_state.weights_cache());
    runner.SetWorkspace(warm_state.workspace());
    warm_state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    warm_state.SetFinalized(true);
    EXPECT_EQ(warm_state.inserts(), 0u);
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> y,
                         runner.ReadOutputAs<float>(out));
    EXPECT_FLOAT_EQ(y.data()[0], 6.0f);
  }
}

#if defined(__linux__) || defined(__APPLE__)
TEST(XnnpackRuntimeBackendTest, PrepacksAndDetachesDeepGraphOn512KbStack) {
  constexpr int kDim = 32;
  constexpr int kDepth = 4000;
  std::vector<int4_t> packed_w(kDim * (kDim / 2), int4_t{0});
  TensorHandle w1(TensorInit{
      .name = "deep_w1",
      .type = Type::kI4,
      .shape = {kDim, kDim},
      .buffer = OwningCpuBuffer::Copy<Type::kI4>(packed_w),
      .quantization = std::make_shared<BlockwiseQuantization>(
          std::vector<float>(kDim, 1.0f), std::vector<int64_t>{}, 32, 0)});
  TensorHandle w2(TensorInit{
      .name = "deep_w2",
      .type = Type::kI4,
      .shape = {kDim, kDim},
      .buffer = OwningCpuBuffer::Copy<Type::kI4>(packed_w),
      .quantization = std::make_shared<BlockwiseQuantization>(
          std::vector<float>(kDim, 1.0f), std::vector<int64_t>{}, 32, 0)});
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
  Tensor<XnnpackMixinTag> bias({.name = "c",
                                .type = Type::kFP32,
                                .shape = {1, kDim},
                                .buffer = std::vector<float>(kDim, 0.0f)});
  Tensor<XnnpackMixinTag> h = x;
  for (int i = 0; i < kDepth; ++i) {
    h = Add(h, bias);
  }
  Tensor<XnnpackMixinTag> fc1 = FullyConnected(h, Tensor<XnnpackMixinTag>(w1));
  TensorHandle out(FullyConnected(fc1, Tensor<XnnpackMixinTag>(w2)));

  struct ThreadArg {
    TensorHandle x_handle;
    TensorHandle out;
    uint64_t compat_hash = 0;
    bool sentinels_ok = false;
    absl::Status status;
  } arg{.x_handle = TensorHandle(x), .out = std::move(out)};

  pthread_attr_t attr;
  ASSERT_EQ(pthread_attr_init(&attr), 0);
  const absl::Cleanup destroy_attr = [&attr] { pthread_attr_destroy(&attr); };
  ASSERT_EQ(pthread_attr_setstacksize(&attr, 512 * 1024), 0);
  pthread_t tid;
  ASSERT_EQ(pthread_create(
                &tid, &attr,
                +[](void* raw) -> void* {
                  auto* a = static_cast<ThreadArg*>(raw);
                  SharedXnnpackState state;
                  a->status = state.EnsureInitialized();
                  if (!a->status.ok()) {
                    return nullptr;
                  }
                  DecoderLayout layout;
                  a->compat_hash =
                      ComputeModelCompatibilityHash(layout, {a->out});
                  state.RegisterSubgraphWeightAliases({a->out});
                  a->sentinels_ok = state.AttachSentinelsForCachedWeights(
                      {a->out}, {a->x_handle}, /*allow_sentinels=*/true);
                  a->status = PrepackGraphWeights({a->out}, 2, &state);
                  if (a->status.ok()) {
                    EvictPackedGraphWeights({a->out}, &state);
                    DetachCompiledGraphProducers({a->out});
                  }
                  return nullptr;
                },
                &arg),
            0);
  ASSERT_EQ(pthread_join(tid, nullptr), 0);
  EXPECT_OK(arg.status);
  EXPECT_NE(arg.compat_hash, 0u);
  EXPECT_TRUE(arg.sentinels_ok);
  EXPECT_EQ(arg.out.GetRaw().group->producer, nullptr);
  EXPECT_EQ(h.GetRaw().group->producer, nullptr);
}

#endif  // defined(__linux__) || defined(__APPLE__)

// The cold disk cache streaming tests also run on Windows
// (`BufferedWin32Writer`).
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
TEST(SharedXnnpackStateTest, StreamsColdCacheToDiskAndFreesSingleUseFcSources) {
  constexpr int kDim = 64;
  std::vector<float> vals0(kDim * kDim);
  std::vector<float> vals1(kDim * kDim);
  for (int i = 0; i < kDim * kDim; ++i) {
    vals0[i] = 0.01f * static_cast<float>((i * 11) % 23 - 11);
    vals1[i] = 0.01f * static_cast<float>((i * 19 + 5) % 29 - 14);
  }
  std::vector<float> input(2 * kDim, 0.25f);

  std::vector<float> expected_out;
  {
    ASSERT_OK_AND_ASSIGN(
        TensorHandle w0_ref,
        QuantizeTensorToQ4_0("blk.0.ffn_gate.weight",
                             TensorHandle({.name = "blk.0.ffn_gate.weight",
                                           .type = Type::kFP32,
                                           .shape = {kDim, kDim},
                                           .buffer = vals0})));
    ASSERT_OK_AND_ASSIGN(TensorHandle w1_ref,
                         QuantizeTensorToInt8Channel(
                             "blk.0.attn_q+k+v.weight",
                             TensorHandle({.name = "blk.0.attn_q+k+v.weight",
                                           .type = Type::kFP32,
                                           .shape = {kDim, kDim},
                                           .buffer = vals1})));
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    TensorHandle out_ref(
        FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(w0_ref)),
                       Tensor<XnnpackMixinTag>(w1_ref)));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                         XnnpackRunner::Create({out_ref}));
    ASSERT_OK(runner.PrepareRuntime());
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(auto span, runner.ReadOutputAs<float>(out_ref));
    expected_out.assign(span.begin(), span.end());
  }

  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/stream_cold_cache_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  {
    std::weak_ptr<Buffer> w0_weak;
    std::weak_ptr<Buffer> w1_weak;
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    TensorHandle out_h;
    {
      ASSERT_OK_AND_ASSIGN(
          TensorHandle w0,
          QuantizeTensorToQ4_0("blk.0.ffn_gate.weight",
                               TensorHandle({.name = "blk.0.ffn_gate.weight",
                                             .type = Type::kFP32,
                                             .shape = {kDim, kDim},
                                             .buffer = vals0})));
      ASSERT_OK_AND_ASSIGN(TensorHandle w1,
                           QuantizeTensorToInt8Channel(
                               "blk.0.attn_q+k+v.weight",
                               TensorHandle({.name = "blk.0.attn_q+k+v.weight",
                                             .type = Type::kFP32,
                                             .shape = {kDim, kDim},
                                             .buffer = vals1})));
      w0_weak = w0.GetRaw().group->tensor_infos[0].buffer;
      w1_weak = w1.GetRaw().group->tensor_infos[0].buffer;
      out_h = TensorHandle(FullyConnected(
          FullyConnected(x, Tensor<XnnpackMixinTag>(std::move(w0))),
          Tensor<XnnpackMixinTag>(std::move(w1))));
    }

    SharedXnnpackState state(cache_path,
                             SharedXnnpackState::kDefaultKvStrideAlignment,
                             /*weight_cache_model_token=*/"cold_stream_token");
    ASSERT_OK(state.EnsureInitialized());
    state.PreloadWeightCache();
    ASSERT_TRUE(state.NeedsModelHash());
    state.PrepareWeightCacheForModel(
        ComputeModelCompatibilityHash(layout, {out_h}));
    ASSERT_TRUE(state.CanStreamColdDiskCache());
    ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/2, &state,
                                  /*low_memory=*/false,
                                  /*protected_tensor_name=*/"",
                                  /*release_streamed_fc_sources=*/true));
    EXPECT_TRUE(state.HasPreloadedDiskCache());
    EXPECT_EQ(state.inserts(), 2u);
    EXPECT_TRUE(w0_weak.expired());
    EXPECT_TRUE(w1_weak.expired());

    state.RegisterSubgraphWeightAliases({out_h});
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetFinalized(true);
    EXPECT_GE(state.look_up_hits(), 2u);
    EXPECT_EQ(state.inserts(), 2u);
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    EXPECT_THAT(runner.ReadOutputAs<float>(out_h),
                IsOkAndHolds(ElementsAreArray(expected_out)));
  }

  {
    ASSERT_OK_AND_ASSIGN(
        TensorHandle w0_warm,
        QuantizeTensorToQ4_0("blk.0.ffn_gate.weight",
                             TensorHandle({.name = "blk.0.ffn_gate.weight",
                                           .type = Type::kFP32,
                                           .shape = {kDim, kDim},
                                           .buffer = vals0})));
    ASSERT_OK_AND_ASSIGN(TensorHandle w1_warm,
                         QuantizeTensorToInt8Channel(
                             "blk.0.attn_q+k+v.weight",
                             TensorHandle({.name = "blk.0.attn_q+k+v.weight",
                                           .type = Type::kFP32,
                                           .shape = {kDim, kDim},
                                           .buffer = vals1})));
    Tensor<XnnpackMixinTag> x_warm(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    TensorHandle out_warm(
        FullyConnected(FullyConnected(x_warm, Tensor<XnnpackMixinTag>(w0_warm)),
                       Tensor<XnnpackMixinTag>(w1_warm)));
    SharedXnnpackState warm_state(
        cache_path, SharedXnnpackState::kDefaultKvStrideAlignment,
        /*weight_cache_model_token=*/"cold_stream_token");
    ASSERT_OK(warm_state.EnsureInitialized());
    warm_state.PreloadWeightCache();
    EXPECT_FALSE(warm_state.NeedsModelHash());
    ASSERT_TRUE(warm_state.HasPreloadedDiskCache());
    ASSERT_OK_AND_ASSIGN(XnnpackRunner warm_runner,
                         XnnpackRunner::Create({out_warm}));
    warm_runner.SetWeightsCache(warm_state.weights_cache());
    warm_runner.SetWorkspace(warm_state.workspace());
    warm_state.SetFinalized(false);
    ASSERT_OK(warm_runner.PrepareRuntime());
    warm_state.SetFinalized(true);
    EXPECT_EQ(warm_state.inserts(), 0u);
    EXPECT_EQ(warm_state.look_up_hits(), 2u);
    ASSERT_OK(warm_runner.SetInput(TensorHandle(x_warm), input));
    ASSERT_OK(warm_runner.Run());
    EXPECT_THAT(warm_runner.ReadOutputAs<float>(out_warm),
                IsOkAndHolds(ElementsAreArray(expected_out)));
  }
}

TEST(SharedXnnpackStateTest,
     ColdStreamingSwapsProtectedTiedInt8HeadWithoutMutatingHostEmbedding) {
  constexpr int kRows = 64;
  constexpr int kCols = 128;
  constexpr int kBlockSize = 32;
  constexpr absl::string_view kEmbName = "token_embd.weight";
  std::vector<int8_t> raw_emb(kRows * kCols);
  for (int i = 0; i < kRows * kCols; ++i) {
    raw_emb[i] = static_cast<int8_t>((i * 7 + 3) % 31 - 15);
  }
  std::vector<float> emb_scales(kRows * kCols / kBlockSize);
  for (size_t b = 0; b < emb_scales.size(); ++b) {
    emb_scales[b] = 0.01f * static_cast<float>((b % 7) + 1);
  }
  std::vector<float> layer_vals(kCols * kCols);
  for (int i = 0; i < kCols * kCols; ++i) {
    layer_vals[i] = 0.01f * static_cast<float>((i * 13 + 1) % 19 - 9);
  }
  std::vector<float> input(kCols);
  for (int i = 0; i < kCols; ++i) {
    input[i] = 0.05f * static_cast<float>(i % 17 - 8);
  }

  auto emb_bwq = std::make_shared<BlockwiseQuantization>(
      emb_scales, std::vector<int64_t>{}, kBlockSize,
      /*quantized_dimension=*/0);
  TensorHandle host_emb({.name = std::string(kEmbName),
                         .type = Type::kI8,
                         .shape = {kRows, kCols},
                         .buffer = raw_emb,
                         .quantization = emb_bwq});
  ASSERT_OK_AND_ASSIGN(
      TensorHandle layer_w,
      QuantizeTensorToQ4_0("blk.0.attn_q.weight",
                           TensorHandle({.name = "blk.0.attn_q.weight",
                                         .type = Type::kFP32,
                                         .shape = {kCols, kCols},
                                         .buffer = layer_vals})));

  std::vector<float> expected_out;
  {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
    TensorHandle out_ref(
        FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(layer_w)),
                       Tensor<XnnpackMixinTag>(host_emb)));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                         XnnpackRunner::Create({out_ref}));
    ASSERT_OK(runner.PrepareRuntime());
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(auto span, runner.ReadOutputAs<float>(out_ref));
    expected_out.assign(span.begin(), span.end());
  }

  const std::string cache_path = absl::StrCat(
      ::testing::TempDir(), "/stream_protected_tied_int8_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  DecoderLayout layout;
  layout.hidden_size = kCols;
  layout.vocab_size = kRows;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kCols}});
  TensorHandle out_h(
      FullyConnected(FullyConnected(x, Tensor<XnnpackMixinTag>(layer_w)),
                     Tensor<XnnpackMixinTag>(host_emb)));

  SharedXnnpackState state(cache_path,
                           SharedXnnpackState::kDefaultKvStrideAlignment,
                           /*weight_cache_model_token=*/"tied_int8_tok");
  ASSERT_OK(state.EnsureInitialized());
  state.PreloadWeightCache();
  state.PrepareWeightCacheForModel(
      ComputeModelCompatibilityHash(layout, {out_h}));
  ASSERT_TRUE(state.CanStreamColdDiskCache());
  ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/2, &state,
                                /*low_memory=*/false,
                                /*protected_tensor_name=*/kEmbName,
                                /*release_streamed_fc_sources=*/true));
  EXPECT_TRUE(state.HasPreloadedDiskCache());
  // Host embedding handle must stay intact (not overwritten with a 1B sentinel)
  // while the transient CPU symmetric fallback cache was cleared.
  ASSERT_OK_AND_ASSIGN(const auto& host_info,
                       graph::GetInfo(host_emb.GetRaw()));
  ASSERT_NE(host_info.buffer, nullptr);
  EXPECT_EQ(host_info.buffer->Lock().size(), raw_emb.size());
  EXPECT_FALSE(emb_bwq->HasCachedCpuSymmetricFallback());

  // `XnnpackRunner::Create()` must see the fresh sentinel stub on `lm_head`'s
  // FC input and never rebuild `CpuSymmetricFallback`.
  state.RegisterSubgraphWeightAliases({out_h});
  ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
  EXPECT_FALSE(emb_bwq->HasCachedCpuSymmetricFallback());
  runner.SetWeightsCache(state.weights_cache());
  runner.SetWorkspace(state.workspace());
  state.SetFinalized(false);
  ASSERT_OK(runner.PrepareRuntime());
  state.SetFinalized(true);
  EXPECT_EQ(state.inserts(), 2u);
  EXPECT_GE(state.look_up_hits(), 2u);
  ASSERT_OK(runner.SetInput(TensorHandle(x), input));
  ASSERT_OK(runner.Run());
  EXPECT_THAT(runner.ReadOutputAs<float>(out_h),
              IsOkAndHolds(ElementsAreArray(expected_out)));
}
#endif  // defined(__linux__) || defined(__APPLE__) || defined(_WIN32)

TEST(SharedXnnpackStateTest, AliasDataReferenceCountsOverlappingRegistrations) {
  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  xnn_weights_cache_t cache = state.weights_cache();
  ASSERT_NE(cache, nullptr);

  int original_storage = 1;
  int alias_storage = 2;
  const xnn_weights_cache_look_up_key original_key{
      .seed = 42,
      .kernel = &original_storage,
      .bias = nullptr,
      .fingerprint_id = 7,
  };
  void* ptr = cache->reserve_space(cache->context, /*n=*/64);
  ASSERT_NE(ptr, nullptr);
  const size_t offset =
      cache->look_up_or_insert(cache->context, &original_key, ptr, /*size=*/64);
  ASSERT_NE(offset, SIZE_MAX);

  // XNNPACK's internal `alias_data` (e.g. `cvt_to_fp32` fallback buffers that
  // never call `ReleaseAliases`) must not leak a refcount into
  // `alias_ref_counts_`.
  EXPECT_EQ(
      cache->alias_data(cache->context, &alias_storage, &original_storage),
      xnn_status_success);

  // Two overlapping refcounted acquire registrations for the same pointer.
  EXPECT_EQ(NotifyXnnWeightsCacheAcquireAlias(cache, &alias_storage,
                                              &original_storage),
            xnn_status_success);
  EXPECT_EQ(NotifyXnnWeightsCacheAcquireAlias(cache, &alias_storage,
                                              &original_storage),
            xnn_status_success);

  const xnn_weights_cache_look_up_key alias_key{
      .seed = 42,
      .kernel = &alias_storage,
      .bias = nullptr,
      .fingerprint_id = 7,
  };
  const void* release_ptrs[] = {&alias_storage};

  // First release decrements the refcount from 2 to 1; alias stays live.
  NotifyXnnWeightsCacheReleaseAliases(cache, release_ptrs);
  EXPECT_EQ(cache->look_up(cache->context, &alias_key), offset);

  // Second release drops the refcount to 0 and erases the alias (even though
  // the earlier internal `cache->alias_data` call never released).
  NotifyXnnWeightsCacheReleaseAliases(cache, release_ptrs);
  EXPECT_EQ(cache->look_up(cache->context, &alias_key), SIZE_MAX);
}

TEST(SharedXnnpackStateTest,
     StreamsColdCachePreservesUnnamedBiasFcSourceBuffer) {
  constexpr int kDim = 64;
  std::vector<float> vals(kDim * kDim);
  std::vector<float> bias_vals(kDim);
  for (int i = 0; i < kDim * kDim; ++i) {
    vals[i] = 0.01f * static_cast<float>((i * 13) % 23 - 11);
  }
  for (int i = 0; i < kDim; ++i) {
    bias_vals[i] = 0.25f + 0.01f * static_cast<float>(i);
  }
  std::vector<float> input(2 * kDim, 0.25f);

  std::vector<float> expected_out;
  {
    ASSERT_OK_AND_ASSIGN(
        TensorHandle w_ref,
        QuantizeTensorToQ4_0("blk.0.unnamed_bias.weight",
                             TensorHandle({.name = "blk.0.unnamed_bias.weight",
                                           .type = Type::kFP32,
                                           .shape = {kDim, kDim},
                                           .buffer = vals})));
    Tensor<XnnpackMixinTag> b_ref(
        TensorInit{.type = Type::kFP32, .shape = {kDim}, .buffer = bias_vals});
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
    TensorHandle out_ref(
        FullyConnected(x, Tensor<XnnpackMixinTag>(w_ref),
                       std::optional<Tensor<XnnpackMixinTag>>(b_ref)));
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                         XnnpackRunner::Create({out_ref}));
    ASSERT_OK(runner.PrepareRuntime());
    ASSERT_OK(runner.SetInput(TensorHandle(x), input));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(auto span, runner.ReadOutputAs<float>(out_ref));
    expected_out.assign(span.begin(), span.end());
  }

  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/stream_cold_unnamed_bias_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  std::weak_ptr<Buffer> w_weak;
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {2, kDim}});
  TensorHandle out_h;
  {
    ASSERT_OK_AND_ASSIGN(
        TensorHandle w,
        QuantizeTensorToQ4_0("blk.0.unnamed_bias.weight",
                             TensorHandle({.name = "blk.0.unnamed_bias.weight",
                                           .type = Type::kFP32,
                                           .shape = {kDim, kDim},
                                           .buffer = vals})));
    Tensor<XnnpackMixinTag> b(
        TensorInit{.type = Type::kFP32, .shape = {kDim}, .buffer = bias_vals});
    w_weak = w.GetRaw().group->tensor_infos[0].buffer;
    out_h = TensorHandle(
        FullyConnected(x, Tensor<XnnpackMixinTag>(std::move(w)),
                       std::optional<Tensor<XnnpackMixinTag>>(std::move(b))));
  }

  SharedXnnpackState state(cache_path,
                           SharedXnnpackState::kDefaultKvStrideAlignment,
                           /*weight_cache_model_token=*/"unnamed_bias_token");
  ASSERT_OK(state.EnsureInitialized());
  state.PreloadWeightCache();
  ASSERT_TRUE(state.NeedsModelHash());
  state.PrepareWeightCacheForModel(
      ComputeModelCompatibilityHash(layout, {out_h}));
  ASSERT_TRUE(state.CanStreamColdDiskCache());
  ASSERT_OK(PrepackGraphWeights({out_h}, /*num_threads=*/2, &state,
                                /*low_memory=*/false,
                                /*protected_tensor_name=*/"",
                                /*release_streamed_fc_sources=*/true));
  EXPECT_TRUE(state.HasPreloadedDiskCache());
  // Unnamed-bias FC weights must keep their host buffer rather than swapping
  // to a sentinel so CreateRuntime resolves via content hash without missing.
  EXPECT_FALSE(w_weak.expired());

  state.RegisterSubgraphWeightAliases({out_h});
  ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out_h}));
  runner.SetWeightsCache(state.weights_cache());
  runner.SetWorkspace(state.workspace());
  state.SetFinalized(false);
  ASSERT_OK(runner.PrepareRuntime());
  state.SetFinalized(true);
  EXPECT_GE(state.look_up_hits(), 1u);
  EXPECT_EQ(state.inserts(), 1u);
  ASSERT_OK(runner.SetInput(TensorHandle(x), input));
  ASSERT_OK(runner.Run());
  EXPECT_THAT(runner.ReadOutputAs<float>(out_h),
              IsOkAndHolds(ElementsAreArray(expected_out)));
}

TEST(SharedXnnpackStateTest,
     StreamOpenFailureFallbackRegistersAliasesAndSentinelRejectsInvalid) {
  constexpr int kDim = 64;
  std::vector<float> vals(kDim * kDim, 0.25f);
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w1,
      QuantizeTensorToQ4_0("blk.0.fallback_w1.weight",
                           TensorHandle({.name = "blk.0.fallback_w1.weight",
                                         .type = Type::kFP32,
                                         .shape = {kDim, kDim},
                                         .buffer = vals})));
  ASSERT_OK_AND_ASSIGN(
      TensorHandle w2,
      QuantizeTensorToQ4_0("blk.0.fallback_w2.weight",
                           TensorHandle({.name = "blk.0.fallback_w2.weight",
                                         .type = Type::kFP32,
                                         .shape = {kDim, kDim},
                                         .buffer = vals})));
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
  Tensor<XnnpackMixinTag> h1 =
      FullyConnected(x, Tensor<XnnpackMixinTag>(std::move(w1)));
  TensorHandle out(FullyConnected(h1, Tensor<XnnpackMixinTag>(std::move(w2))));

  const std::string bad_cache_path = absl::StrCat(
      testing::TempDir(), "/nonexistent_xnnpack_stream_dir/cache.xnwc");
  SharedXnnpackState state(bad_cache_path,
                           SharedXnnpackState::kDefaultKvStrideAlignment,
                           /*weight_cache_model_token=*/"fallback_token");
  ASSERT_OK(state.EnsureInitialized());
  EXPECT_EQ(state.GetOrCreateSentinelBuffer("", 64), nullptr);
  EXPECT_EQ(state.GetOrCreateSentinelBuffer("blk.0.fallback_w1.weight", 0),
            nullptr);

  DecoderLayout layout;
  state.PrepareWeightCacheForModel(
      ComputeModelCompatibilityHash(layout, {out}));
  ASSERT_TRUE(state.CanStreamColdDiskCache());
  // `BeginColdDiskCacheStream()` fails due to the missing directory; the
  // fallback must register subgraph weight aliases before non-streaming
  // prepacking so weights are recorded with their names.
  ASSERT_OK(PrepackGraphWeights({out}, /*num_threads=*/2, &state,
                                /*low_memory=*/false,
                                /*protected_tensor_name=*/"",
                                /*release_streamed_fc_sources=*/true));
  EXPECT_TRUE(state.HasCachedWeightExact("blk.0.fallback_w1.weight"));
  EXPECT_TRUE(state.HasCachedWeightExact("blk.0.fallback_w2.weight"));
}

#if defined(__linux__) || defined(__APPLE__)
TEST(SharedXnnpackStateTest,
     StreamsColdCacheKeepsFp16AndScalarFcSourceBuffers) {
  // XNNPACK reads `value.data` for FP16 (FP32 fallback) and `[1, 1]` scalar
  // (`get_scalar_value_as_float`) weights before `weights_cache->look_up`, so
  // streaming must never swap them to 1-byte sentinels.
  constexpr int kDim = 64;
  std::vector<fp16_t> fp16_vals(kDim * kDim, fp16_t(0.0f));
  for (int i = 0; i < kDim; ++i) {
    fp16_vals[i * kDim + i] = fp16_t(2.0f);
  }
  std::vector<std::byte> fp16_raw(fp16_vals.size() * sizeof(fp16_t));
  std::memcpy(fp16_raw.data(), fp16_vals.data(), fp16_raw.size());

  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/stream_cold_fp16_scalar_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };

  std::atomic<int> mat_count{0};
  std::weak_ptr<Buffer> fp16_weak;
  std::weak_ptr<Buffer> scalar_weak;
  TensorHandle fp16_out;
  TensorHandle scalar_out;
  {
    TensorHandle w_fp16(TensorInit{
        .name = "blk.0.fp16_stream.weight",
        .type = Type::kFP16,
        .shape = {kDim, kDim},
        .buffer =
            std::make_shared<CountingLazyTestBuffer>(fp16_raw, &mat_count)});
    TensorHandle w_scalar(TensorInit{.name = "blk.0.scalar_stream.weight",
                                     .type = Type::kFP32,
                                     .shape = {1, 1},
                                     .buffer = std::vector<float>{3.0f}});
    fp16_weak = w_fp16.GetRaw().group->tensor_infos[0].buffer;
    scalar_weak = w_scalar.GetRaw().group->tensor_infos[0].buffer;
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP16, .shape = {1, kDim}});
    Tensor<XnnpackMixinTag> y(
        {.name = "y", .type = Type::kFP32, .shape = {1, 1}});
    fp16_out = TensorHandle(
        FullyConnected(x, Tensor<XnnpackMixinTag>(std::move(w_fp16))));
    scalar_out = TensorHandle(
        FullyConnected(y, Tensor<XnnpackMixinTag>(std::move(w_scalar))));
  }
  const graph::TensorInformation& fp16_info =
      fp16_out.GetRaw().group->producer->inputs[1].group->tensor_infos[0];
  const graph::TensorInformation& scalar_info =
      scalar_out.GetRaw().group->producer->inputs[1].group->tensor_infos[0];

  DecoderLayout layout;
  SharedXnnpackState state(cache_path,
                           SharedXnnpackState::kDefaultKvStrideAlignment,
                           /*weight_cache_model_token=*/"fp16_scalar_token");
  ASSERT_OK(state.EnsureInitialized());
  state.PrepareWeightCacheForModel(
      ComputeModelCompatibilityHash(layout, {fp16_out, scalar_out}));
  ASSERT_TRUE(state.CanStreamColdDiskCache());
  ASSERT_OK(PrepackGraphWeights({fp16_out, scalar_out}, /*num_threads=*/2,
                                &state, /*low_memory=*/false,
                                /*protected_tensor_name=*/"",
                                /*release_streamed_fc_sources=*/true));
  // Both source buffers stay attached to the graph instead of being replaced
  // by sentinels (which would release them).
  EXPECT_FALSE(fp16_weak.expired());
  EXPECT_FALSE(scalar_weak.expired());
  EXPECT_EQ(fp16_info.buffer, fp16_weak.lock());
  EXPECT_EQ(scalar_info.buffer, scalar_weak.lock());
}
#endif

struct MiniBatchTraits {
  struct Config {
    int hidden_size = 32;
    int vocab_size = 16;
  };
  static DecoderLayout Layout(const Config& cfg) {
    DecoderLayout layout;
    layout.hidden_size = cfg.hidden_size;
    layout.vocab_size = cfg.vocab_size;
    return layout;
  }
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& cfg, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool /*last_token_logits_only*/,
      bool kv_only_prefix = false) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(cfg), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle w,
                                      weights.Get("proj.weight"));
          DecoderOutputs<Tag> out;
          if (!kv_only_prefix) {
            if (auto aux = weights.Get("aux.weight"); aux.ok()) {
              out.logits = FullyConnected(
                  FullyConnected(in.embedded_input, Tensor<Tag>(*aux)),
                  Tensor<Tag>(w));
              return out;
            }
          }
          out.logits = FullyConnected(in.embedded_input, Tensor<Tag>(w));
          return out;
        });
  }
};

class MapWeightMapping : public ::litert::tensor::examples::TensorMapping {
 public:
  explicit MapWeightMapping(
      absl::flat_hash_map<std::string, TensorHandle> weights)
      : weights_(std::move(weights)) {}

  absl::StatusOr<TensorHandle> Get(absl::string_view name) override {
    if (auto it = weights_.find(name); it != weights_.end()) return it->second;
    return absl::NotFoundError(absl::StrCat("missing weight ", name));
  }
  absl::Status Set(absl::string_view name, TensorHandle tensor) override {
    weights_.insert_or_assign(std::string(name), std::move(tensor));
    return absl::OkStatus();
  }

 private:
  absl::flat_hash_map<std::string, TensorHandle> weights_;
};

TEST(XnnpackRuntimeBackendTest,
     CompileBatchParallelWarmBuildsMultiplePassesBitExact) {
  constexpr int kRows = 16;
  constexpr int kCols = 32;
  constexpr int kBlockSize = 32;
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/compile_batch_parallel.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  const MiniBatchTraits::Config cfg{.hidden_size = kCols, .vocab_size = kRows};

  // Blockwise INT4 weights (`q4_0`-style), exercising concurrent `qb4w` stub
  // tensor definition, scale validation, and mixed per-pass weight sets
  // (`kv_only_prefix` omitting `aux.weight`) in `CompileBatch()`.
  std::vector<uint8_t> packed(kRows * kCols / 2);
  for (size_t i = 0; i < packed.size(); ++i) {
    packed[i] =
        static_cast<uint8_t>(((i * 3) & 0x0F) | (((i * 5) & 0x0F) << 4));
  }
  std::vector<uint8_t> aux_packed(kCols * kCols / 2);
  for (size_t i = 0; i < aux_packed.size(); ++i) {
    aux_packed[i] =
        static_cast<uint8_t>(((i * 7 + 1) & 0x0F) | (((i * 11) & 0x0F) << 4));
  }
  std::vector<float> scales(kRows * kCols / kBlockSize, 0.25f);
  std::vector<float> aux_scales(kCols * kCols / kBlockSize, 0.125f);
  auto real_buf = OwningCpuBuffer::Allocate<Type::kI4>(kRows * kCols);
  auto aux_buf = OwningCpuBuffer::Allocate<Type::kI4>(kCols * kCols);
  ASSERT_NE(real_buf, nullptr);
  ASSERT_NE(aux_buf, nullptr);
  {
    auto dst = real_buf->LockMutable();
    std::memcpy(dst.data(), packed.data(), packed.size());
    auto aux_dst = aux_buf->LockMutable();
    std::memcpy(aux_dst.data(), aux_packed.data(), aux_packed.size());
  }
  TensorHandle real_w({.name = "proj.weight",
                       .type = Type::kI4,
                       .shape = {kRows, kCols},
                       .buffer = real_buf,
                       .quantization = std::make_shared<BlockwiseQuantization>(
                           scales, std::vector<int64_t>{}, kBlockSize,
                           /*quantized_dimension=*/0)});
  TensorHandle aux_w({.name = "aux.weight",
                      .type = Type::kI4,
                      .shape = {kCols, kCols},
                      .buffer = aux_buf,
                      .quantization = std::make_shared<BlockwiseQuantization>(
                          aux_scales, std::vector<int64_t>{}, kBlockSize,
                          /*quantized_dimension=*/0)});

  using Spec = RuntimeBackend<MiniBatchTraits::Config>::CompilePassSpec;
  const std::vector<Spec> specs = {
      {.seq_len = 1,
       .cache_len = 8,
       .last_token_logits_only = false,
       .kv_only_prefix = false},
      {.seq_len = 4,
       .cache_len = 0,
       .last_token_logits_only = true,
       .kv_only_prefix = true},
      {.seq_len = 4,
       .cache_len = 8,
       .last_token_logits_only = true,
       .kv_only_prefix = true},
  };

  auto run_all = [&](const std::vector<std::unique_ptr<ForwardPass>>& passes)
      -> absl::StatusOr<std::vector<std::vector<float>>> {
    std::vector<std::vector<float>> outputs;
    for (size_t i = 0; i < passes.size(); ++i) {
      const int seq = specs[i].seq_len;
      const int mask_cols = specs[i].cache_len + seq;
      std::vector<float> emb(static_cast<size_t>(seq) * kCols, 0.5f);
      std::vector<float> mask(static_cast<size_t>(seq) * mask_cols, 0.0f);
      ForwardInputs in;
      in.embedded_input = emb;
      in.attention_mask = mask;
      LRT_TENSOR_ASSIGN_OR_RETURN(ForwardOutputs out, passes[i]->Run(in));
      outputs.push_back(std::move(out.logits));
    }
    return outputs;
  };

  // Cold compile populates `.xnwc` with both `proj.weight` and `aux.weight`.
  std::vector<std::vector<float>> cold_logits;
  {
    XnnpackRuntimeBackend<MiniBatchTraits> cold_backend(
        {.num_threads = 4,
         .weight_cache_path = cache_path,
         .weight_cache_model_token = "batch_tok"});
    cold_backend.PreloadWeightCache();
    MapWeightMapping mapping({{"proj.weight", real_w}, {"aux.weight", aux_w}});
    ASSERT_OK_AND_ASSIGN(auto passes,
                         cold_backend.CompileBatch(cfg, mapping, specs));
    ASSERT_EQ(passes.size(), specs.size());
    ASSERT_OK_AND_ASSIGN(cold_logits, run_all(passes));
    EXPECT_EQ(cold_backend.weights_cache_inserts(), 2u);
  }

  // Warm compile with bufferless stubs (empty block scales) across both
  // normal and `low_memory` + bounded-thread (`num_threads = 2 < specs.size()`)
  // modes: pass 0 uses `aux.weight` while later `kv_only_prefix` passes omit
  // it, verifying per-batch alias accumulation and zero sentinel misses.
  for (const bool low_memory : {false, true}) {
    XnnpackRuntimeBackend<MiniBatchTraits> warm_backend(
        {.num_threads = low_memory ? 2 : 4,
         .weight_cache_path = cache_path,
         .weight_cache_model_token = "batch_tok",
         .low_memory = low_memory});
    warm_backend.PreloadWeightCache();
    ASSERT_TRUE(warm_backend.HasPreloadedWeight("proj.weight"));
    ASSERT_TRUE(warm_backend.HasPreloadedWeight("aux.weight"));
    TensorHandle stub_w(
        {.name = "proj.weight",
         .type = Type::kI4,
         .shape = {kRows, kCols},
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::vector<float>{}, std::vector<int64_t>{}, kBlockSize,
             /*quantized_dimension=*/0)});
    TensorHandle aux_stub(
        {.name = "aux.weight",
         .type = Type::kI4,
         .shape = {kCols, kCols},
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::vector<float>{}, std::vector<int64_t>{}, kBlockSize,
             /*quantized_dimension=*/0)});
    MapWeightMapping stub_mapping(
        {{"proj.weight", stub_w}, {"aux.weight", aux_stub}});
    ASSERT_OK_AND_ASSIGN(auto passes,
                         warm_backend.CompileBatch(cfg, stub_mapping, specs));
    ASSERT_EQ(passes.size(), specs.size());
    EXPECT_EQ(warm_backend.weights_cache_inserts(), 0u);
    EXPECT_GE(warm_backend.weights_cache_look_up_hits(), specs.size() + 1);
    // Caller-owned bufferless handles must not be mutated in place to 1-byte
    // sentinel buffers.
    ASSERT_OK_AND_ASSIGN(const auto stub_info, graph::GetInfo(stub_w.GetRaw()));
    EXPECT_EQ(stub_info.buffer, nullptr);
    ASSERT_OK_AND_ASSIGN(const auto aux_stub_info,
                         graph::GetInfo(aux_stub.GetRaw()));
    EXPECT_EQ(aux_stub_info.buffer, nullptr);
    ASSERT_OK_AND_ASSIGN(auto warm_logits, run_all(passes));
    EXPECT_EQ(warm_logits, cold_logits);
  }

  // Stub-miss fallback: serve a cached bufferless `proj.weight` alongside an
  // uncached bufferless weight while preloaded stubs are enabled, then serve
  // real weights once `CompileBatch()` calls `DisableWeightStubs()`. Verifies
  // that `stub_w` is never mutated in place, stubs are actually disabled, and
  // subsequent batches do not re-enter the parallel stub path.
  {
    XnnpackRuntimeBackend<MiniBatchTraits> fallback_backend(
        {.num_threads = 4,
         .weight_cache_path = cache_path,
         .weight_cache_model_token = "batch_tok"});
    fallback_backend.PreloadWeightCache();
    ASSERT_TRUE(fallback_backend.HasPreloadedWeight("proj.weight"));
    TensorHandle stub_w(
        {.name = "proj.weight",
         .type = Type::kI4,
         .shape = {kRows, kCols},
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::vector<float>{}, std::vector<int64_t>{}, kBlockSize,
             /*quantized_dimension=*/0)});
    TensorHandle uncached_stub(
        {.name = "uncached.weight",
         .type = Type::kI4,
         .shape = {kCols, kCols},
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::vector<float>{}, std::vector<int64_t>{}, kBlockSize,
             /*quantized_dimension=*/0)});
    class AdaptiveFallbackMapping : public examples::TensorMapping {
     public:
      AdaptiveFallbackMapping(
          const XnnpackRuntimeBackend<MiniBatchTraits>* backend,
          TensorHandle stub_proj, TensorHandle stub_uncached,
          TensorHandle real_proj, TensorHandle real_aux)
          : backend_(backend),
            stub_proj_(std::move(stub_proj)),
            stub_uncached_(std::move(stub_uncached)),
            real_proj_(std::move(real_proj)),
            real_aux_(std::move(real_aux)) {}
      absl::StatusOr<TensorHandle> Get(absl::string_view name) override {
        if (name == "proj.weight") {
          return backend_->HasPreloadedWeight("proj.weight") ? stub_proj_
                                                             : real_proj_;
        }
        if (name == "aux.weight") {
          return backend_->HasPreloadedWeight("proj.weight") ? stub_uncached_
                                                             : real_aux_;
        }
        return absl::NotFoundError(absl::StrCat("Missing: ", name));
      }
      absl::Status Set(absl::string_view, TensorHandle) override {
        return absl::OkStatus();
      }

     private:
      const XnnpackRuntimeBackend<MiniBatchTraits>* backend_;
      TensorHandle stub_proj_;
      TensorHandle stub_uncached_;
      TensorHandle real_proj_;
      TensorHandle real_aux_;
    };
    AdaptiveFallbackMapping fallback_mapping(&fallback_backend, stub_w,
                                             uncached_stub, real_w, aux_w);
    ASSERT_OK_AND_ASSIGN(auto passes, fallback_backend.CompileBatch(
                                          cfg, fallback_mapping, specs));
    ASSERT_EQ(passes.size(), specs.size());
    EXPECT_FALSE(fallback_backend.HasPreloadedWeight("proj.weight"));
    ASSERT_OK_AND_ASSIGN(const auto stub_info, graph::GetInfo(stub_w.GetRaw()));
    EXPECT_EQ(stub_info.buffer, nullptr);
    ASSERT_OK_AND_ASSIGN(auto fallback_logits, run_all(passes));
    EXPECT_EQ(fallback_logits, cold_logits);
    // A second `CompileBatch()` after stubs were disabled must not re-enter
    // parallel stub compilation or insert duplicate weights.
    const size_t inserts_after_first = fallback_backend.weights_cache_inserts();
    ASSERT_OK_AND_ASSIGN(auto second_passes, fallback_backend.CompileBatch(
                                                 cfg, fallback_mapping, specs));
    ASSERT_EQ(second_passes.size(), specs.size());
    EXPECT_EQ(fallback_backend.weights_cache_inserts(), inserts_after_first);
    ASSERT_OK_AND_ASSIGN(auto second_logits, run_all(second_passes));
    EXPECT_EQ(second_logits, cold_logits);
  }

  // Partial-cache uncached real weight shared across all passes: Phase 2
  // rejects concurrent slab allocation and falls back sequentially so the
  // uncached weight is packed exactly once without disabling stubs for cached
  // weights.
  {
    std::vector<uint8_t> alt_packed(kRows * kCols / 2);
    for (size_t i = 0; i < alt_packed.size(); ++i) {
      alt_packed[i] = static_cast<uint8_t>((((i * 7 + 5) & 0x0F) << 4) |
                                           ((i * 11 + 2) & 0x0F));
    }
    auto alt_buf = OwningCpuBuffer::Allocate<Type::kI4>(kRows * kCols);
    {
      auto locked = alt_buf->LockMutable();
      std::memcpy(locked.data(), alt_packed.data(), alt_packed.size());
    }
    TensorHandle alt_w({.name = "alt.weight",
                        .type = Type::kI4,
                        .shape = {kRows, kCols},
                        .buffer = alt_buf,
                        .quantization = std::make_shared<BlockwiseQuantization>(
                            scales, std::vector<int64_t>{}, kBlockSize,
                            /*quantized_dimension=*/0)});
    TensorHandle aux_stub(
        {.name = "aux.weight",
         .type = Type::kI4,
         .shape = {kCols, kCols},
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::vector<float>{}, std::vector<int64_t>{}, kBlockSize,
             /*quantized_dimension=*/0)});

    // Single-threaded reference logits for `alt_w` + `aux_w`.
    XnnpackRuntimeBackend<MiniBatchTraits> ref_backend({.num_threads = 1});
    MapWeightMapping ref_mapping(
        {{"proj.weight", alt_w}, {"aux.weight", aux_w}});
    ASSERT_OK_AND_ASSIGN(auto ref_passes,
                         ref_backend.CompileBatch(cfg, ref_mapping, specs));
    ASSERT_OK_AND_ASSIGN(auto ref_logits, run_all(ref_passes));

    XnnpackRuntimeBackend<MiniBatchTraits> partial_backend(
        {.num_threads = 4,
         .weight_cache_path = cache_path,
         .weight_cache_model_token = "batch_tok"});
    partial_backend.PreloadWeightCache();
    MapWeightMapping partial_mapping(
        {{"proj.weight", alt_w}, {"aux.weight", aux_stub}});
    ASSERT_OK_AND_ASSIGN(
        auto passes, partial_backend.CompileBatch(cfg, partial_mapping, specs));
    ASSERT_EQ(passes.size(), specs.size());
    EXPECT_EQ(partial_backend.weights_cache_inserts(), 1u);
    EXPECT_TRUE(partial_backend.HasPreloadedWeight("proj.weight"));
    ASSERT_OK_AND_ASSIGN(auto partial_logits, run_all(passes));
    EXPECT_EQ(partial_logits, ref_logits);
  }
}

class CountingLazyXnnBuffer final : public Buffer {
 public:
  CountingLazyXnnBuffer(std::vector<std::byte> raw_tag,
                        std::vector<std::byte> unpacked_bytes,
                        std::vector<float> scales, std::vector<float> float_zps)
      : raw_tag_(std::move(raw_tag)),
        unpacked_bytes_(std::move(unpacked_bytes)),
        scales_(std::move(scales)),
        float_zps_(std::move(float_zps)) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<CountingLazyXnnBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override {
    return unpacked_bytes_.size();
  }

  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }

  bool HasDeterministicRawHash() const override { return true; }

  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    if (mix_fn != nullptr && state != nullptr && !raw_tag_.empty()) {
      mix_fn(state, raw_tag_.data(), raw_tag_.size());
    }
  }

  bool TryUnpackQuantizedInto(absl::Span<std::byte> dst,
                              absl::Span<float> scales_dst,
                              absl::Span<float> float_zps_dst) const override {
    if (dst.size() != unpacked_bytes_.size() ||
        scales_dst.size() != scales_.size()) {
      return false;
    }
    direct_unpack_count_.fetch_add(1, std::memory_order_relaxed);
    std::memcpy(dst.data(), unpacked_bytes_.data(), unpacked_bytes_.size());
    std::copy_n(scales_.begin(), scales_.size(), scales_dst.begin());
    if (!float_zps_.empty()) {
      if (float_zps_dst.size() != float_zps_.size()) return false;
      std::copy_n(float_zps_.begin(), float_zps_.size(), float_zps_dst.begin());
    }
    return true;
  }

  LockedBufferSpan<const std::byte> Lock() override {
    lock_count_.fetch_add(1, std::memory_order_relaxed);
    materialized_.store(true, std::memory_order_release);
    return {unpacked_bytes_.data(), [](const std::byte*) {},
            unpacked_bytes_.size()};
  }

  void ReleaseMaterializedData() override {
    materialized_.store(false, std::memory_order_release);
  }

  bool SupportsConcatMemoization() const override { return true; }

  int lock_count() const { return lock_count_.load(std::memory_order_relaxed); }
  int direct_unpack_count() const {
    return direct_unpack_count_.load(std::memory_order_relaxed);
  }

  const std::vector<float>& scales() const { return scales_; }
  const std::vector<float>& float_zps() const { return float_zps_; }

 private:
  std::vector<std::byte> raw_tag_;
  std::vector<std::byte> unpacked_bytes_;
  std::vector<float> scales_;
  std::vector<float> float_zps_;
  mutable std::atomic<int> lock_count_{0};
  mutable std::atomic<int> direct_unpack_count_{0};
  std::atomic<bool> materialized_{false};
};

struct LazyXnnWeightBundle {
  ::litert::tensor::examples::LazyTensorMapping mapping;
  std::vector<std::shared_ptr<CountingLazyXnnBuffer>> buffers;
  std::vector<std::shared_ptr<BlockwiseQuantization>> quantizations;
  std::shared_ptr<CountingLazyXnnBuffer> extra_buffer;
};

LazyXnnWeightBundle MakeLazyXnnWeightBundle(int dim, bool include_extra) {
  constexpr int kBlockSize = 32;
  LazyXnnWeightBundle bundle;

  auto add_lazy_weight = [&](absl::string_view name, Type type, int rows,
                             bool affine_zp, uint8_t seed,
                             bool track_as_extra = false) {
    const int blocks = rows * (dim / kBlockSize);
    std::vector<std::byte> unpacked_bytes;
    if (type == Type::kI4) {
      auto tmp = OwningCpuBuffer::Allocate<Type::kI4>(rows * dim);
      int4_t* p = tmp->Span<int4_t>().data();
      for (int i = 0; i < (rows * dim) / 2; ++i) {
        p[i].a = static_cast<int8_t>(((i + seed) % 15) - 7);
        p[i].b = static_cast<int8_t>(((i * 3 + seed) % 15) - 7);
      }
      unpacked_bytes.assign(tmp->data(), tmp->data() + tmp->size());
    } else {
      unpacked_bytes.resize(static_cast<size_t>(rows * dim));
      for (int i = 0; i < rows * dim; ++i) {
        const int8_t q = static_cast<int8_t>(((i * 5 + seed) % 31) - 15);
        unpacked_bytes[i] = static_cast<std::byte>(static_cast<uint8_t>(q));
      }
    }
    std::vector<float> scales(blocks);
    std::vector<float> float_zps;
    if (affine_zp) float_zps.resize(blocks);
    for (int b = 0; b < blocks; ++b) {
      scales[b] = 0.02f * static_cast<float>((b % 5) + 1);
      if (affine_zp) {
        float_zps[b] = (b % 2 == 0) ? -1.0f : 0.75f;
      }
    }
    std::vector<std::byte> raw_tag = {
        static_cast<std::byte>(seed), static_cast<std::byte>(type),
        static_cast<std::byte>(rows), static_cast<std::byte>(dim),
        static_cast<std::byte>(affine_zp ? 1 : 0)};
    auto buf = std::make_shared<CountingLazyXnnBuffer>(
        std::move(raw_tag), std::move(unpacked_bytes), scales, float_zps);
    auto bq = BlockwiseQuantization::CreateLazily(
        kBlockSize, /*quantized_dimension=*/0, static_cast<size_t>(blocks),
        [buf]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
          (void)buf->Lock();
          return {.scales = buf->scales(),
                  .float_zero_points = buf->float_zps()};
        },
        BlockwiseQuantization::LazyOptions{
            .zero_points =
                affine_zp
                    ? BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat
                    : BlockwiseQuantization::ZeroPointPresence::kNone,
            .pre_sanitized = true,
        });
    TensorHandle h({.name = std::string(name),
                    .type = type,
                    .shape = {rows, dim},
                    .buffer = buf,
                    .quantization = bq});
    ABSL_CHECK_OK(bundle.mapping.Set(name, std::move(h)));
    if (track_as_extra) {
      bundle.extra_buffer = std::move(buf);
    } else {
      bundle.buffers.push_back(std::move(buf));
      bundle.quantizations.push_back(std::move(bq));
    }
  };

  add_lazy_weight("blk.0.q4_0.weight", Type::kI4, dim, /*affine_zp=*/false, 11);
  add_lazy_weight("blk.0.q8_0.weight", Type::kI8, dim, /*affine_zp=*/false, 23);
  add_lazy_weight("blk.0.q4_k_a.weight", Type::kI4, dim / 2,
                  /*affine_zp=*/true, 37);
  add_lazy_weight("blk.0.q4_k_b.weight", Type::kI4, dim / 2,
                  /*affine_zp=*/true, 41);
  add_lazy_weight("token_embd.weight", Type::kI4, dim, /*affine_zp=*/false, 53);
  if (include_extra) {
    add_lazy_weight("blk.0.extra.weight", Type::kI4, dim, /*affine_zp=*/false,
                    67, /*track_as_extra=*/true);
  }
  return bundle;
}

struct WarmCacheTestTraits {
  struct Config {
    int dim = 64;
    bool include_extra_layer = false;
  };

  static DecoderLayout Layout(const Config& cfg) {
    DecoderLayout layout;
    layout.hidden_size = cfg.dim;
    layout.vocab_size = cfg.dim;
    layout.rotary_dim = 2;
    layout.layers = {LayerStateSpec::None()};
    return layout;
  }

  static absl::string_view EmbeddingTensorName() { return "token_embd.weight"; }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& cfg, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len) {
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle q4_0,
                                weights.Get("blk.0.q4_0.weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle q8_0,
                                weights.Get("blk.0.q8_0.weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle q4_k_a,
                                weights.Get("blk.0.q4_k_a.weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle q4_k_b,
                                weights.Get("blk.0.q4_k_b.weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle emb,
                                weights.Get("token_embd.weight"));
    const Tensor<Tag> parts[] = {Tensor<Tag>(q4_k_a), Tensor<Tag>(q4_k_b)};
    std::optional<Tensor<Tag>> fused_q4_k =
        TryConcatConstantFcWeights(absl::MakeConstSpan(parts));
    if (!fused_q4_k.has_value()) {
      return absl::InternalError("Failed to fuse lazy Q4_K weights");
    }
    TensorHandle extra = TensorHandle::Invalid();
    if (cfg.include_extra_layer) {
      LRT_TENSOR_ASSIGN_OR_RETURN(extra, weights.Get("blk.0.extra.weight"));
    }

    return BuildDecoderForwardGraph<Tag>(
        Layout(cfg), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          Tensor<Tag> h = FullyConnected(in.embedded_input, Tensor<Tag>(q4_0));
          h = FullyConnected(h, Tensor<Tag>(q8_0));
          h = FullyConnected(h, *fused_q4_k);
          if (cfg.include_extra_layer) {
            h = FullyConnected(h, Tensor<Tag>(extra));
          }
          Tensor<Tag> logits = FullyConnected(h, Tensor<Tag>(emb));
          Tensor<Tag> mask_col0 = Reshape(
              Slice(in.attention_mask, {0, 0, 0, 0}, {1, 1, seq_len, 1}),
              {1, seq_len, 1});
          Tensor<Tag> rope_cos0 =
              Reshape(Slice(in.rope_cos, {0, 0, 0, 0}, {1, 1, seq_len, 1}),
                      {1, seq_len, 1});
          Tensor<Tag> rope_sin0 =
              Reshape(Slice(in.rope_sin, {0, 0, 0, 0}, {1, 1, seq_len, 1}),
                      {1, seq_len, 1});
          logits = Add(logits, Add(mask_col0, Add(rope_cos0, rope_sin0)));
          const Tensor<Tag> invalid(TensorHandle::Invalid());
          return DecoderOutputs<Tag>{
              .logits = std::move(logits),
              .key_caches = {invalid},
              .value_caches = {invalid},
              .conv_states = {invalid},
              .recurrent_states = {invalid},
          };
        });
  }
};

TEST(SharedXnnpackStateTest,
     WarmDiskCacheSkipsLazyWeightMaterializationAndFallsBackOnMiss) {
  constexpr int kDim = 64;
  const std::string cache_path = absl::StrCat(
      testing::TempDir(), "/warm_lazy_skip_materialization_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup cleanup_cache = [&] { std::remove(cache_path.c_str()); };

  std::vector<float> prefill_emb(2 * kDim);
  for (size_t i = 0; i < prefill_emb.size(); ++i) {
    prefill_emb[i] = 0.03f * static_cast<float>(static_cast<int>(i % 17) - 8);
  }
  const std::vector<float> decode_emb(prefill_emb.begin(),
                                      prefill_emb.begin() + kDim);
  const std::vector<float> prefill_mask = CausalMask(/*q_len=*/2, /*kv_len=*/2);
  const std::vector<float> decode_mask = CausalMask(/*q_len=*/1, /*kv_len=*/5);
  const std::vector<float> prefill_rope(2 * 2, 0.0f);
  const std::vector<float> decode_rope(1 * 2, 0.0f);
  const ForwardInputs prefill_inputs{.embedded_input = prefill_emb,
                                     .attention_mask = prefill_mask,
                                     .rope_cos = prefill_rope,
                                     .rope_sin = prefill_rope};
  const ForwardInputs decode_inputs{.embedded_input = decode_emb,
                                    .attention_mask = decode_mask,
                                    .rope_cos = decode_rope,
                                    .rope_sin = decode_rope};

  const WarmCacheTestTraits::Config base_cfg{.dim = kDim,
                                             .include_extra_layer = false};

  // 1. Cold compile + save `.xnwc` cache.
  std::vector<float> ref_prefill;
  std::vector<float> ref_decode;
  {
    LazyXnnWeightBundle cold_bundle =
        MakeLazyXnnWeightBundle(kDim, /*include_extra=*/false);
    XnnpackRuntimeBackend<WarmCacheTestTraits> cold_backend(
        XnnpackBackendOptions{.num_threads = 2,
                              .weight_cache_path = cache_path,
                              .low_memory = false});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> prefill_pass,
        cold_backend.Compile(base_cfg, cold_bundle.mapping, /*seq_len=*/2,
                             /*cache_len=*/0));
    const size_t cold_inserts_after_prefill =
        cold_backend.weights_cache_inserts();
    std::vector<int> locks_after_prefill;
    std::vector<int> unpacks_after_prefill;
    for (const std::shared_ptr<CountingLazyXnnBuffer>& b :
         cold_bundle.buffers) {
      locks_after_prefill.push_back(b->lock_count());
      unpacks_after_prefill.push_back(b->direct_unpack_count());
    }
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> decode_pass,
        cold_backend.Compile(base_cfg, cold_bundle.mapping, /*seq_len=*/1,
                             /*cache_len=*/4));
    EXPECT_GT(cold_inserts_after_prefill, 0u);
    EXPECT_EQ(cold_backend.weights_cache_inserts(), cold_inserts_after_prefill);
    for (size_t i = 0; i < cold_bundle.buffers.size(); ++i) {
      EXPECT_EQ(cold_bundle.buffers[i]->lock_count(), locks_after_prefill[i])
          << "buf=" << i;
      EXPECT_EQ(cold_bundle.buffers[i]->direct_unpack_count(),
                unpacks_after_prefill[i])
          << "buf=" << i;
    }

    ASSERT_OK_AND_ASSIGN(ForwardOutputs out_p,
                         prefill_pass->Run(prefill_inputs));
    ASSERT_OK_AND_ASSIGN(ForwardOutputs out_d, decode_pass->Run(decode_inputs));
    ref_prefill = std::move(out_p.logits);
    ref_decode = std::move(out_d.logits);
  }

  // 2. Warm compile (`low_memory = false` and `low_memory = true`) on fresh
  // unmaterialized lazy tensors must perform ZERO Lock/unpack/materialization
  // calls and ZERO fresh inserts while matching cold outputs bit-for-bit.
  for (bool low_memory : {false, true}) {
    SCOPED_TRACE(absl::StrCat("low_memory=", low_memory));
    LazyXnnWeightBundle warm_bundle =
        MakeLazyXnnWeightBundle(kDim, /*include_extra=*/false);
    XnnpackRuntimeBackend<WarmCacheTestTraits> warm_backend(
        XnnpackBackendOptions{.num_threads = 2,
                              .weight_cache_path = cache_path,
                              .low_memory = low_memory});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> prefill_pass,
        warm_backend.Compile(base_cfg, warm_bundle.mapping, /*seq_len=*/2,
                             /*cache_len=*/0));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> decode_pass,
        warm_backend.Compile(base_cfg, warm_bundle.mapping, /*seq_len=*/1,
                             /*cache_len=*/4));
    EXPECT_EQ(warm_backend.weights_cache_inserts(), 0u);
    EXPECT_GT(warm_backend.weights_cache_look_up_hits(), 0u);

    for (size_t i = 0; i < warm_bundle.buffers.size(); ++i) {
      EXPECT_EQ(warm_bundle.buffers[i]->lock_count(), 0) << "buf=" << i;
      EXPECT_EQ(warm_bundle.buffers[i]->direct_unpack_count(), 0)
          << "buf=" << i;
      EXPECT_FALSE(warm_bundle.buffers[i]->IsMaterialized()) << "buf=" << i;
      EXPECT_FALSE(warm_bundle.quantizations[i]->IsMaterialized())
          << "bq=" << i;
    }

    ASSERT_OK_AND_ASSIGN(ForwardOutputs out_p,
                         prefill_pass->Run(prefill_inputs));
    ASSERT_OK_AND_ASSIGN(ForwardOutputs out_d, decode_pass->Run(decode_inputs));
    EXPECT_EQ(out_p.logits, ref_prefill);
    EXPECT_EQ(out_d.logits, ref_decode);
  }

  // 3. Simulated warm cache miss: first pass loads `.xnwc` cleanly; second pass
  // adds an uncached `FullyConnected` weight (`include_extra_layer = true`).
  // `Compile` must fall back to cold packing cleanly and match a pure-cold
  // reference.
  const WarmCacheTestTraits::Config extra_cfg{.dim = kDim,
                                              .include_extra_layer = true};
  std::vector<float> expected_extra_decode;
  {
    LazyXnnWeightBundle ref_extra_bundle =
        MakeLazyXnnWeightBundle(kDim, /*include_extra=*/true);
    XnnpackRuntimeBackend<WarmCacheTestTraits> cold_extra_backend(
        XnnpackBackendOptions{.num_threads = 2, .low_memory = false});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> decode_pass,
        cold_extra_backend.Compile(extra_cfg, ref_extra_bundle.mapping,
                                   /*seq_len=*/1, /*cache_len=*/4));
    ASSERT_OK_AND_ASSIGN(ForwardOutputs out_d, decode_pass->Run(decode_inputs));
    expected_extra_decode = std::move(out_d.logits);
  }
  {
    LazyXnnWeightBundle miss_bundle =
        MakeLazyXnnWeightBundle(kDim, /*include_extra=*/true);
    XnnpackRuntimeBackend<WarmCacheTestTraits> miss_backend(
        XnnpackBackendOptions{.num_threads = 2,
                              .weight_cache_path = cache_path,
                              .low_memory = false});
    // First pass (`base_cfg`) hits `.xnwc` with zero materializations.
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> warm_prefill,
        miss_backend.Compile(base_cfg, miss_bundle.mapping, /*seq_len=*/2,
                             /*cache_len=*/0));
    EXPECT_EQ(miss_backend.weights_cache_inserts(), 0u);
    EXPECT_EQ(miss_bundle.extra_buffer->lock_count(), 0);

    // Second pass (`extra_cfg`) misses `.xnwc` on the uncached weight and falls
    // back to cold packing cleanly.
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> fallback_decode,
        miss_backend.Compile(extra_cfg, miss_bundle.mapping, /*seq_len=*/1,
                             /*cache_len=*/4));
    EXPECT_GT(miss_backend.weights_cache_inserts(), 0u);
    EXPECT_GT(miss_bundle.extra_buffer->lock_count(), 0);

    ASSERT_OK_AND_ASSIGN(ForwardOutputs out_p,
                         warm_prefill->Run(prefill_inputs));
    ASSERT_OK_AND_ASSIGN(ForwardOutputs out_d,
                         fallback_decode->Run(decode_inputs));
    EXPECT_EQ(out_p.logits, ref_prefill);
    EXPECT_EQ(out_d.logits, expected_extra_decode);
  }
}

// Keys / values of `seq_len` tokens of `num_heads` heads of head_dim 2,
// [head, token, dim], with value
// base + 100 * head + 10 * (first_token + token) + dim.
std::vector<float> HeadTokens(int num_heads, int first_token, int seq_len,
                              float base) {
  std::vector<float> kv;
  for (int h = 0; h < num_heads; ++h) {
    for (int t = 0; t < seq_len; ++t) {
      for (int d = 0; d < 2; ++d) {
        kv.push_back(base + 100 * h + 10 * (first_token + t) + d);
      }
    }
  }
  return kv;
}

// With fewer value heads than key heads (`value_num_kv_heads`), appending and
// truncating move each cache with its own head count.
TEST(SharedXnnpackStateTest, AsymmetricValueKvHeadsAppendAndTruncate) {
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                           /*head_dim=*/2)};
  layout.layers[0].value_num_kv_heads = 1;
  const LayerStateSpec& spec = layout.layers[0];
  SharedXnnpackState state(/*weight_cache_path=*/"",
                           /*kv_stride_alignment=*/1);
  ASSERT_OK(state.ResetState(layout, /*target_max_seq_len=*/8));

  state.AppendKvTokens(0, spec, /*start_pos=*/0, /*seq_len=*/3,
                       HeadTokens(2, 0, 3, 0.0f), HeadTokens(1, 0, 3, 1000.0f),
                       /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 3);
  EXPECT_THAT(state.key_cache_span(0, 12),
              ElementsAreArray(HeadTokens(2, 0, 3, 0.0f)));
  EXPECT_THAT(state.value_cache_span(0, 6),
              ElementsAreArray(HeadTokens(1, 0, 3, 1000.0f)));
  // Too-short value buffers (sized for one token) are ignored.
  state.AppendKvTokens(0, spec, /*start_pos=*/3, /*seq_len=*/2,
                       HeadTokens(2, 3, 2, 0.0f), HeadTokens(1, 3, 1, 1000.0f),
                       /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 3);

  // Truncating to 2 tokens: key head stride 3 -> 2; the single value head
  // stays in place.
  state.TruncateKvTokens(layout, 2, /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 2);
  EXPECT_THAT(state.key_cache_span(0, 8),
              ElementsAre(0, 1, 10, 11, 100, 101, 110, 111));
  EXPECT_THAT(state.value_cache_span(0, 4),
              ElementsAre(1000, 1001, 1010, 1011));

  state.AppendKvTokens(0, spec, /*start_pos=*/2, /*seq_len=*/1,
                       HeadTokens(2, 5, 1, 0.0f), HeadTokens(1, 5, 1, 1000.0f),
                       /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 3);
  EXPECT_THAT(state.key_cache_span(0, 12),
              ElementsAre(0, 1, 10, 11, 50, 51, 100, 101, 110, 111, 150, 151));
  EXPECT_THAT(state.value_cache_span(0, 6),
              ElementsAre(1000, 1001, 1010, 1011, 1050, 1051));
}

TEST(SharedXnnpackStateTest,
     RecycledPointerAfterAliasLifecycleDoesNotHitStaleEntry) {
  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  xnn_weights_cache_t cache = state.weights_cache();
  ASSERT_NE(cache, nullptr);

  std::byte shared_addr = std::byte{1};
  std::byte other_addr = std::byte{2};
  std::byte relocated_a = std::byte{3};

  // Weight A is packed at `shared_addr`.
  const XnnConstantFingerprint fp_a[] = {{.data_ptr = &shared_addr,
                                          .source_buffer_id = 101,
                                          .content_hash = 0x1111ULL,
                                          .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_a);
  const xnn_weights_cache_look_up_key shared_key{
      .seed = 7, .kernel = &shared_addr, .bias = nullptr, .fingerprint_id = 9};
  void* buf_a = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(buf_a, nullptr);
  const size_t offset_a =
      cache->look_up_or_insert(cache->context, &shared_key, buf_a, /*size=*/16);
  ASSERT_NE(offset_a, SIZE_MAX);

  // Weight A's buffer is freed and a derived buffer (e.g. CPU symmetric
  // fallback) recycles `shared_addr` through AcquireAlias + ReleaseAliases.
  ASSERT_EQ(NotifyXnnWeightsCacheAcquireAlias(cache, &shared_addr, &other_addr),
            xnn_status_success);
  const void* released[] = {&shared_addr};
  NotifyXnnWeightsCacheReleaseAliases(cache, released);

  // Weight C recycles `shared_addr` with a distinct identity/content hash.
  // LookUp must miss instead of returning Weight A's stale packed entry.
  const XnnConstantFingerprint fp_c[] = {{.data_ptr = &shared_addr,
                                          .source_buffer_id = 202,
                                          .content_hash = 0x2222ULL,
                                          .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_c);
  EXPECT_EQ(cache->look_up(cache->context, &shared_key), SIZE_MAX);

  void* buf_c = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(buf_c, nullptr);
  const size_t offset_c =
      cache->look_up_or_insert(cache->context, &shared_key, buf_c, /*size=*/16);
  ASSERT_NE(offset_c, SIZE_MAX);
  EXPECT_NE(offset_c, offset_a);

  // Weight A's packed entry remains retrievable by source identity.
  const XnnConstantFingerprint fp_a_relocated[] = {{.data_ptr = &relocated_a,
                                                    .source_buffer_id = 101,
                                                    .content_hash = 0x1111ULL,
                                                    .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_a_relocated);
  const xnn_weights_cache_look_up_key relocated_key{
      .seed = 7, .kernel = &relocated_a, .bias = nullptr, .fingerprint_id = 9};
  EXPECT_EQ(cache->look_up(cache->context, &relocated_key), offset_a);
}

TEST(SharedXnnpackStateTest,
     UncountedAliasDataAndEvictedPointerInvalidationDoNotCollide) {
  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  xnn_weights_cache_t cache = state.weights_cache();
  ASSERT_NE(cache, nullptr);

  std::byte weight_a = std::byte{1};
  std::byte recycled_tmp = std::byte{2};
  std::byte evicted_addr = std::byte{3};
  std::byte sentinel_c = std::byte{4};

  // Pack Weight A and register an uncounted internal XNNPACK `alias_data`
  // buffer (`cvt_to_fp32`) at `recycled_tmp`.
  const XnnConstantFingerprint fp_a[] = {{.data_ptr = &weight_a,
                                          .source_buffer_id = 301,
                                          .content_hash = 0xAAAAULL,
                                          .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_a);
  const xnn_weights_cache_look_up_key key_a{
      .seed = 11, .kernel = &weight_a, .bias = nullptr, .fingerprint_id = 5};
  void* buf_a = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(buf_a, nullptr);
  const size_t offset_a =
      cache->look_up_or_insert(cache->context, &key_a, buf_a, /*size=*/16);
  ASSERT_NE(offset_a, SIZE_MAX);

  ASSERT_EQ(cache->alias_data(cache->context, &recycled_tmp, &weight_a),
            xnn_status_success);
  const xnn_weights_cache_look_up_key key_tmp{.seed = 11,
                                              .kernel = &recycled_tmp,
                                              .bias = nullptr,
                                              .fingerprint_id = 5};
  EXPECT_EQ(cache->look_up(cache->context, &key_tmp), offset_a);

  // When a later weight allocates at `recycled_tmp` and registers its
  // fingerprint, the stale uncounted alias must be cleared.
  const XnnConstantFingerprint fp_b[] = {{.data_ptr = &recycled_tmp,
                                          .source_buffer_id = 302,
                                          .content_hash = 0xBBBBULL,
                                          .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_b);
  EXPECT_EQ(cache->look_up(cache->context, &key_tmp), SIZE_MAX);

  // Evicting a materialized buffer clears its raw-pointer lookup entry while
  // preserving source-identity lookup for later passes.
  const XnnConstantFingerprint fp_c[] = {{.data_ptr = &evicted_addr,
                                          .source_buffer_id = 303,
                                          .content_hash = 0xCCCCULL,
                                          .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_c);
  const xnn_weights_cache_look_up_key key_c{.seed = 11,
                                            .kernel = &evicted_addr,
                                            .bias = nullptr,
                                            .fingerprint_id = 5};
  void* buf_c = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(buf_c, nullptr);
  const size_t offset_c =
      cache->look_up_or_insert(cache->context, &key_c, buf_c, /*size=*/16);
  ASSERT_NE(offset_c, SIZE_MAX);
  EXPECT_TRUE(state.ContainsKernel(&evicted_addr));

  state.InvalidateEvictedPointer(&evicted_addr);
  EXPECT_FALSE(state.ContainsKernel(&evicted_addr));
  EXPECT_EQ(cache->look_up(cache->context, &key_c), SIZE_MAX);

  const XnnConstantFingerprint fp_c_sentinel[] = {{.data_ptr = &sentinel_c,
                                                   .source_buffer_id = 303,
                                                   .content_hash = 0xCCCCULL,
                                                   .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_c_sentinel);
  const xnn_weights_cache_look_up_key key_c_sentinel{
      .seed = 11, .kernel = &sentinel_c, .bias = nullptr, .fingerprint_id = 5};
  EXPECT_EQ(cache->look_up(cache->context, &key_c_sentinel), offset_c);

  // An unfingerprinted entry (`meta.kernel_hash == 0`) at a raw address must
  // fail closed when a later fingerprinted weight recycles that address.
  std::byte unfingerprinted_addr = std::byte{5};
  const xnn_weights_cache_look_up_key unfingerprinted_key{
      .seed = 11,
      .kernel = &unfingerprinted_addr,
      .bias = nullptr,
      .fingerprint_id = 5};
  void* buf_u = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(buf_u, nullptr);
  const size_t offset_u = cache->look_up_or_insert(
      cache->context, &unfingerprinted_key, buf_u, /*size=*/16);
  ASSERT_NE(offset_u, SIZE_MAX);

  const XnnConstantFingerprint fp_reused[] = {{.data_ptr = &unfingerprinted_addr,
                                               .source_buffer_id = 304,
                                               .content_hash = 0xDDDDULL,
                                               .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_reused);
  EXPECT_FALSE(state.ContainsKernel(&unfingerprinted_addr));
  EXPECT_EQ(cache->look_up(cache->context, &unfingerprinted_key), SIZE_MAX);

  // Recycling an unfingerprinted address for a `DefineConstantTensor`-style
  // constant (`source_buffer_id == 0`, so `MakeSourceKeyLocked` returns
  // `std::nullopt`) must also invalidate both `key_to_offset_` and
  // `known_kernels_`, and `LookUpOrInsert` must allocate a new entry.
  std::byte const_addr = std::byte{6};
  const xnn_weights_cache_look_up_key const_key{
      .seed = 11, .kernel = &const_addr, .bias = nullptr, .fingerprint_id = 5};
  void* buf_u2 = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(buf_u2, nullptr);
  const size_t offset_u2 =
      cache->look_up_or_insert(cache->context, &const_key, buf_u2, /*size=*/16);
  ASSERT_NE(offset_u2, SIZE_MAX);
  EXPECT_TRUE(state.ContainsKernel(&const_addr));

  const XnnConstantFingerprint fp_const[] = {{.data_ptr = &const_addr,
                                              .source_buffer_id = 0,
                                              .content_hash = 0xEEEEULL,
                                              .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_const);
  EXPECT_FALSE(state.ContainsKernel(&const_addr));
  EXPECT_EQ(cache->look_up(cache->context, &const_key), SIZE_MAX);
  void* buf_u3 = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(buf_u3, nullptr);
  const size_t offset_u3 =
      cache->look_up_or_insert(cache->context, &const_key, buf_u3, /*size=*/16);
  ASSERT_NE(offset_u3, SIZE_MAX);
  EXPECT_NE(offset_u3, offset_u2);
}

TEST(SharedXnnpackStateTest,
     CanonicalAliasReuseBiasRecyclingAndSentinelLookUpOrInsert) {
  SharedXnnpackState state;
  ASSERT_OK(state.EnsureInitialized());
  xnn_weights_cache_t cache = state.weights_cache();
  ASSERT_NE(cache, nullptr);

  // 1. Canonical-name pointer reuse: new `source_buffer_id` with identical
  // `content_hash` keeps the cache hit; changed `content_hash` invalidates.
  std::shared_ptr<Buffer> canon_buf1 = OwningCpuBuffer::Allocate<Type::kI8>(16);
  std::shared_ptr<Buffer> canon_buf2 = OwningCpuBuffer::Allocate<Type::kI8>(16);
  std::shared_ptr<Buffer> canon_buf3 = OwningCpuBuffer::Allocate<Type::kI8>(16);
  const void* canon_ptr1 =
      state.RegisterWeightAlias("layer0.q_proj", canon_buf1);
  ASSERT_NE(canon_ptr1, nullptr);
  const XnnConstantFingerprint fp_canon1[] = {{.data_ptr = canon_ptr1,
                                               .source_buffer_id = 401,
                                               .content_hash = 0x1234ULL,
                                               .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_canon1);
  const xnn_weights_cache_look_up_key key_canon1{
      .seed = 3, .kernel = canon_ptr1, .bias = nullptr, .fingerprint_id = 7};
  void* packed1 = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed1, nullptr);
  const size_t offset_canon1 = cache->look_up_or_insert(
      cache->context, &key_canon1, packed1, /*size=*/16);
  ASSERT_NE(offset_canon1, SIZE_MAX);

  // Overlapping `AcquireAlias` for the exact same resolved canonical target
  // must not clobber the active fingerprint or cached entry.
  ASSERT_EQ(
      NotifyXnnWeightsCacheAcquireAlias(cache, const_cast<void*>(canon_ptr1),
                                        const_cast<void*>(canon_ptr1)),
      xnn_status_success);
  EXPECT_EQ(cache->look_up(cache->context, &key_canon1), offset_canon1);
  const void* rel_canon1[] = {canon_ptr1};
  NotifyXnnWeightsCacheReleaseAliases(cache, rel_canon1);

  const void* canon_ptr2 =
      state.RegisterWeightAlias("layer0.q_proj", canon_buf2);
  ASSERT_NE(canon_ptr2, nullptr);
  const XnnConstantFingerprint fp_canon2[] = {{.data_ptr = canon_ptr2,
                                               .source_buffer_id = 402,
                                               .content_hash = 0x1234ULL,
                                               .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_canon2);
  const xnn_weights_cache_look_up_key key_canon2{
      .seed = 3, .kernel = canon_ptr2, .bias = nullptr, .fingerprint_id = 7};
  EXPECT_EQ(cache->look_up(cache->context, &key_canon2), offset_canon1);

  const void* canon_ptr3 =
      state.RegisterWeightAlias("layer0.q_proj", canon_buf3);
  ASSERT_NE(canon_ptr3, nullptr);
  const XnnConstantFingerprint fp_canon3[] = {{.data_ptr = canon_ptr3,
                                               .source_buffer_id = 403,
                                               .content_hash = 0x5678ULL,
                                               .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_canon3);
  const xnn_weights_cache_look_up_key key_canon3{
      .seed = 3, .kernel = canon_ptr3, .bias = nullptr, .fingerprint_id = 7};
  EXPECT_EQ(cache->look_up(cache->context, &key_canon3), SIZE_MAX);

  // 2. Bias pointer recycling: invalidating a bias pointer clears the entry
  // from both `key_to_offset_` and `known_kernels_`, and changing a bias
  // fingerprint causes `LookUp` / `LookUpOrInsert` to miss.
  std::byte kernel_b = std::byte{10};
  std::byte bias_b = std::byte{11};
  const XnnConstantFingerprint fp_kb1[] = {
      {.data_ptr = &kernel_b,
       .source_buffer_id = 410,
       .content_hash = 0x2001ULL,
       .min_packed_bytes = 16},
      {.data_ptr = &bias_b,
       .source_buffer_id = 411,
       .content_hash = 0x3001ULL,
       .min_packed_bytes = 4},
  };
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_kb1);
  const xnn_weights_cache_look_up_key key_kb{
      .seed = 3, .kernel = &kernel_b, .bias = &bias_b, .fingerprint_id = 7};
  void* packed_kb1 = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed_kb1, nullptr);
  const size_t offset_kb1 = cache->look_up_or_insert(cache->context, &key_kb,
                                                     packed_kb1, /*size=*/16);
  ASSERT_NE(offset_kb1, SIZE_MAX);
  EXPECT_TRUE(state.ContainsKernel(&kernel_b));

  state.InvalidateEvictedPointer(&bias_b);
  EXPECT_FALSE(state.ContainsKernel(&kernel_b));
  EXPECT_EQ(cache->look_up(cache->context, &key_kb), SIZE_MAX);

  // Re-insert with bias_hash 0x3001, then recycle bias with 0x3002.
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_kb1);
  void* packed_kb2 = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed_kb2, nullptr);
  const size_t offset_kb2 = cache->look_up_or_insert(cache->context, &key_kb,
                                                     packed_kb2, /*size=*/16);
  ASSERT_NE(offset_kb2, SIZE_MAX);

  const XnnConstantFingerprint fp_bias_changed[] = {{.data_ptr = &bias_b,
                                                     .source_buffer_id = 412,
                                                     .content_hash = 0x3002ULL,
                                                     .min_packed_bytes = 4}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_bias_changed);
  EXPECT_EQ(cache->look_up(cache->context, &key_kb), SIZE_MAX);
  void* packed_kb3 = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed_kb3, nullptr);
  const size_t offset_kb3 = cache->look_up_or_insert(cache->context, &key_kb,
                                                     packed_kb3, /*size=*/16);
  ASSERT_NE(offset_kb3, SIZE_MAX);
  EXPECT_NE(offset_kb3, offset_kb2);

  // Also exercise `EntryMatchesSourceKeyLocked` directly on a `meta.bias_hash`
  // mismatch when `key_to_offset_` hits through a canonical bias alias.
  std::shared_ptr<Buffer> bias_canon1 = OwningCpuBuffer::Allocate<Type::kI8>(4);
  std::shared_ptr<Buffer> bias_canon2 = OwningCpuBuffer::Allocate<Type::kI8>(4);
  const void* bias_c1_ptr =
      state.RegisterWeightAlias("layer0.bias", bias_canon1);
  ASSERT_NE(bias_c1_ptr, nullptr);
  const XnnConstantFingerprint fp_bias_c1[] = {
      {.data_ptr = &kernel_b,
       .source_buffer_id = 410,
       .content_hash = 0x2001ULL,
       .min_packed_bytes = 16},
      {.data_ptr = bias_c1_ptr,
       .source_buffer_id = 413,
       .content_hash = 0x3010ULL,
       .min_packed_bytes = 4},
  };
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_bias_c1);
  const xnn_weights_cache_look_up_key key_kbc1{
      .seed = 3, .kernel = &kernel_b, .bias = bias_c1_ptr, .fingerprint_id = 7};
  void* packed_kbc1 = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed_kbc1, nullptr);
  const size_t offset_kbc1 = cache->look_up_or_insert(cache->context, &key_kbc1,
                                                      packed_kbc1, /*size=*/16);
  ASSERT_NE(offset_kbc1, SIZE_MAX);

  auto locked_bias_c2 = bias_canon2->Lock();
  const void* bias_c2_ptr = locked_bias_c2.data();
  const XnnConstantFingerprint fp_bias_c2[] = {{.data_ptr = bias_c2_ptr,
                                                .source_buffer_id = 414,
                                                .content_hash = 0x3020ULL,
                                                .min_packed_bytes = 4}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_bias_c2);
  TensorHandle bias_c2_tensor(TensorInit{.name = "layer0.bias",
                                         .type = Type::kI8,
                                         .shape = {4},
                                         .buffer = bias_canon2});
  ASSERT_OK(bias_c2_tensor.GetStatus());
  state.RegisterSubgraphWeightAliases({bias_c2_tensor},
                                      /*skip_unmaterialized=*/false,
                                      /*clear_existing=*/false);
  const xnn_weights_cache_look_up_key key_kbc2{
      .seed = 3, .kernel = &kernel_b, .bias = bias_c2_ptr, .fingerprint_id = 7};
  EXPECT_EQ(cache->look_up(cache->context, &key_kbc2), SIZE_MAX);

  // 3. `InvalidateEvictedPointer` clears an uncounted `alias_data` pointer
  // targeting the evicted buffer, and `AcquireAlias` clears a stale uncounted
  // alias on `original`.
  std::byte evicted_target = std::byte{20};
  std::byte uncounted_alias = std::byte{21};
  const XnnConstantFingerprint fp_ev[] = {{.data_ptr = &evicted_target,
                                           .source_buffer_id = 420,
                                           .content_hash = 0x4001ULL,
                                           .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_ev);
  const xnn_weights_cache_look_up_key key_ev{.seed = 3,
                                             .kernel = &evicted_target,
                                             .bias = nullptr,
                                             .fingerprint_id = 7};
  void* packed_ev = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed_ev, nullptr);
  const size_t offset_ev =
      cache->look_up_or_insert(cache->context, &key_ev, packed_ev, /*size=*/16);
  ASSERT_NE(offset_ev, SIZE_MAX);

  ASSERT_EQ(
      cache->alias_data(cache->context, &uncounted_alias, &evicted_target),
      xnn_status_success);
  const xnn_weights_cache_look_up_key key_uncounted{.seed = 3,
                                                    .kernel = &uncounted_alias,
                                                    .bias = nullptr,
                                                    .fingerprint_id = 7};
  EXPECT_EQ(cache->look_up(cache->context, &key_uncounted), offset_ev);

  state.InvalidateEvictedPointer(&evicted_target);
  EXPECT_EQ(cache->look_up(cache->context, &key_uncounted), SIZE_MAX);

  std::byte live_target = std::byte{22};
  std::byte recycled_orig = std::byte{23};
  std::byte derived_alias = std::byte{24};
  const XnnConstantFingerprint fp_live[] = {{.data_ptr = &live_target,
                                             .source_buffer_id = 421,
                                             .content_hash = 0x4002ULL,
                                             .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_live);
  const xnn_weights_cache_look_up_key key_live{
      .seed = 3, .kernel = &live_target, .bias = nullptr, .fingerprint_id = 7};
  void* packed_live = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed_live, nullptr);
  const size_t offset_live = cache->look_up_or_insert(cache->context, &key_live,
                                                      packed_live, /*size=*/16);
  ASSERT_NE(offset_live, SIZE_MAX);

  ASSERT_EQ(cache->alias_data(cache->context, &recycled_orig, &live_target),
            xnn_status_success);
  ASSERT_EQ(
      NotifyXnnWeightsCacheAcquireAlias(cache, &derived_alias, &recycled_orig),
      xnn_status_success);
  const xnn_weights_cache_look_up_key key_derived{.seed = 3,
                                                  .kernel = &derived_alias,
                                                  .bias = nullptr,
                                                  .fingerprint_id = 7};
  EXPECT_EQ(cache->look_up(cache->context, &key_derived), SIZE_MAX);
  const void* rel_derived[] = {&derived_alias};
  NotifyXnnWeightsCacheReleaseAliases(cache, rel_derived);

  // 4. `LookUpOrInsert` preserves a valid sentinel hit even if the sentinel
  // buffer address carries a stale `constant_fingerprints_` entry.
  std::shared_ptr<Buffer> real_w = OwningCpuBuffer::Allocate<Type::kI8>(16);
  const void* real_w_ptr = state.RegisterWeightAlias("layer0.sentinel", real_w);
  ASSERT_NE(real_w_ptr, nullptr);
  const XnnConstantFingerprint fp_real_w[] = {{.data_ptr = real_w_ptr,
                                               .source_buffer_id = 430,
                                               .content_hash = 0x5001ULL,
                                               .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_real_w);
  const xnn_weights_cache_look_up_key key_real_w{
      .seed = 3, .kernel = real_w_ptr, .bias = nullptr, .fingerprint_id = 7};
  void* packed_real_w = cache->reserve_space(cache->context, /*n=*/16);
  ASSERT_NE(packed_real_w, nullptr);
  const size_t offset_real_w = cache->look_up_or_insert(
      cache->context, &key_real_w, packed_real_w, /*size=*/16);
  ASSERT_NE(offset_real_w, SIZE_MAX);

  std::shared_ptr<Buffer> sentinel_buf =
      state.GetOrCreateSentinelBuffer("layer0.sentinel",
                                      /*min_packed_bytes=*/16);
  ASSERT_NE(sentinel_buf, nullptr);
  auto locked_sentinel = sentinel_buf->Lock();
  const void* sentinel_ptr = locked_sentinel.data();
  ASSERT_NE(sentinel_ptr, nullptr);
  // Seed a stale raw-address fingerprint at `sentinel_ptr` before registering
  // the sentinel's canonical alias via `RegisterSubgraphWeightAliases`.
  const XnnConstantFingerprint fp_stale_sentinel[] = {
      {.data_ptr = sentinel_ptr,
       .source_buffer_id = 999,
       .content_hash = 0xBAD1ULL,
       .min_packed_bytes = 16}};
  NotifyXnnWeightsCacheConstantFingerprints(cache, fp_stale_sentinel);
  TensorHandle sentinel_tensor(TensorInit{.name = "layer0.sentinel",
                                          .type = Type::kI8,
                                          .shape = {4, 4},
                                          .buffer = sentinel_buf});
  ASSERT_OK(sentinel_tensor.GetStatus());
  state.RegisterSubgraphWeightAliases({sentinel_tensor},
                                      /*skip_unmaterialized=*/false,
                                      /*clear_existing=*/false);
  const xnn_weights_cache_look_up_key key_sentinel{
      .seed = 3, .kernel = sentinel_ptr, .bias = nullptr, .fingerprint_id = 7};
  EXPECT_EQ(cache->look_up_or_insert(cache->context, &key_sentinel,
                                     /*ptr=*/nullptr, /*size=*/0),
            offset_real_w);
  EXPECT_FALSE(state.ConsumeSentinelMiss());
}

TEST(XnnpackRuntimeBackendTest, PerformanceReportIsOptInAndOmitsWeightNames) {
  StubFallbackConfig cfg;
  cfg.hidden_size = 16;
  std::vector<float> w_vals(cfg.hidden_size * cfg.hidden_size, 0.01f);
  ::litert::tensor::examples::LazyTensorMapping weights;
  ASSERT_OK(weights.Set(
      "fc.weight", TensorHandle({.name = "secret_fc_tensor_name",
                                 .type = Type::kFP32,
                                 .shape = {cfg.hidden_size, cfg.hidden_size},
                                 .buffer = w_vals})));

  XnnpackRuntimeBackend<StubFallbackTraits> off_backend(
      XnnpackBackendOptions{.num_threads = 1});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> off_pass,
      off_backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                          /*last_token_logits_only=*/false));
  EXPECT_THAT(off_pass->PerformanceReportJson(), IsEmpty());

  XnnpackRuntimeBackend<StubFallbackTraits> on_backend(
      XnnpackBackendOptions{.num_threads = 2});
  on_backend.SetPerformanceReporting(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> on_pass,
      on_backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                         /*last_token_logits_only=*/false));
  const std::string json = on_pass->PerformanceReportJson();
  EXPECT_THAT(json, HasSubstr(R"("schema_version":1)"));
  EXPECT_THAT(json, HasSubstr(R"("backend":"xnnpack")"));
  EXPECT_THAT(json, HasSubstr(R"("compile":{)"));
  EXPECT_THAT(json, HasSubstr(R"("batch":false)"));
  EXPECT_THAT(json, HasSubstr(R"("prepack":{)"));
  EXPECT_THAT(json, HasSubstr(R"("weight_cache":{)"));
  EXPECT_THAT(json, HasSubstr(R"("preloaded":false)"));
  EXPECT_THAT(json, HasSubstr(R"("disk_sync_flush_us":null)"));
  EXPECT_THAT(json, HasSubstr(R"("disk_sync_succeeded":null)"));
  EXPECT_THAT(json, Not(HasSubstr("secret_fc_tensor_name")));
  EXPECT_THAT(json, Not(HasSubstr("fc.weight")));

  // Cold save followed by warm PreloadWeightCache sets `preloaded` to true.
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/perf_report_preload_test.xnwc");
  std::remove(cache_path.c_str());
  const absl::Cleanup remove_cache = [&cache_path]() {
    std::remove(cache_path.c_str());
  };
  constexpr absl::string_view kToken = "perf-report-preload-token";
  {
    XnnpackRuntimeBackend<StubFallbackTraits> cold_backend(
        XnnpackBackendOptions{.num_threads = 1,
                              .weight_cache_path = cache_path,
                              .weight_cache_model_token = std::string(kToken)});
    ASSERT_OK(cold_backend
                  .Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                           /*last_token_logits_only=*/false)
                  .status());
  }
  XnnpackRuntimeBackend<StubFallbackTraits> warm_backend(
      XnnpackBackendOptions{.num_threads = 1,
                            .weight_cache_path = cache_path,
                            .weight_cache_model_token = std::string(kToken)});
  warm_backend.SetPerformanceReporting(true);
  warm_backend.PreloadWeightCache();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> warm_pass,
      warm_backend.Compile(cfg, weights, /*seq_len=*/1, /*cache_len=*/0,
                           /*last_token_logits_only=*/false));
  const std::string warm_json = warm_pass->PerformanceReportJson();
  EXPECT_THAT(warm_json, HasSubstr(R"("preloaded":true)"));
  EXPECT_THAT(warm_json, HasSubstr(R"("disk_sync_flush_us":null)"));
  EXPECT_THAT(warm_json, HasSubstr(R"("disk_sync_succeeded":null)"));
}

TEST(SharedXnnpackStateTest, PrepackGraphWeightsRecordsStatsOnSingleWorker) {
  constexpr int kDim = 8;
  std::vector<float> w0_vals(kDim * kDim, 0.25f);
  std::vector<float> w1_vals(kDim * kDim, -0.5f);
  TensorHandle w0({.name = "w0",
                   .type = Type::kFP32,
                   .shape = {kDim, kDim},
                   .buffer = w0_vals});
  TensorHandle w1({.name = "w1",
                   .type = Type::kFP32,
                   .shape = {kDim, kDim},
                   .buffer = w1_vals});
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
  TensorHandle out0(FullyConnected(x, Tensor<XnnpackMixinTag>(w0)));
  TensorHandle out1(FullyConnected(x, Tensor<XnnpackMixinTag>(w1)));

  // Two identical-config FCs: one runs in the warmup loop and one runs in the
  // sequential single-worker branch.
  SharedXnnpackState st;
  ASSERT_OK(st.EnsureInitialized());
  XnnpackPrepackStats stats;
  ASSERT_OK(PrepackGraphWeights(
      {out0, out1}, /*num_threads=*/1, &st, /*low_memory=*/true,
      /*protected_tensor_name=*/"", /*release_streamed_fc_sources=*/false,
      &stats));
  EXPECT_EQ(stats.tasks, 2u);
  EXPECT_EQ(stats.workers, 1u);
  EXPECT_FALSE(stats.streamed_to_disk);
  EXPECT_GE(stats.wall_us, 0);
  EXPECT_GE(stats.sum_us, stats.max_task_us);
  EXPECT_GE(stats.max_task_us, 0);

  // Single FC under num_threads=1: skips warmup and takes the sequential path.
  SharedXnnpackState single_st;
  ASSERT_OK(single_st.EnsureInitialized());
  XnnpackPrepackStats single_stats;
  ASSERT_OK(PrepackGraphWeights(
      {out0}, /*num_threads=*/1, &single_st, /*low_memory=*/true,
      /*protected_tensor_name=*/"", /*release_streamed_fc_sources=*/false,
      &single_stats));
  EXPECT_EQ(single_stats.tasks, 1u);
  EXPECT_EQ(single_stats.workers, 1u);
  EXPECT_EQ(single_stats.sum_us, single_stats.max_task_us);
}

#if defined(__linux__) || defined(__APPLE__)
TEST(SharedXnnpackStateTest, RejectsWritableParentDirAndUnsafeTargetsOnPosix) {
  constexpr int kDim = 32;
  constexpr absl::string_view kModelToken = "posix_cache_tok";
  std::vector<float> w_vals(kDim * kDim, 0.0f);
  w_vals[0] = 1.5f;
  TensorHandle w({.name = "blk.0.attn_q.weight",
                  .type = Type::kFP32,
                  .shape = {kDim, kDim},
                  .buffer = w_vals});
  DecoderLayout layout;
  layout.hidden_size = kDim;
  layout.vocab_size = kDim;
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
  TensorHandle out(FullyConnected(x, Tensor<XnnpackMixinTag>(w)));
  const uint64_t model_hash = ComputeModelCompatibilityHash(layout, {out});

  auto make_dir = [](absl::string_view name, mode_t mode) {
    const std::string dir = absl::StrCat(::testing::TempDir(), "/", name);
    mkdir(dir.c_str(), 0700);
    chmod(dir.c_str(), mode);
    return dir;
  };
  auto read_bytes = [](const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    EXPECT_TRUE(in.good());
    const std::streamoff sz = in.tellg();
    std::string data(sz > 0 ? static_cast<size_t>(sz) : 0, '\0');
    in.seekg(0, std::ios::beg);
    if (!data.empty()) in.read(data.data(), static_cast<std::streamsize>(sz));
    return data;
  };
  auto write_bytes = [](const std::string& path, const std::string& data) {
    std::ofstream out_file(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out_file.good());
    out_file.write(data.data(), static_cast<std::streamsize>(data.size()));
    ASSERT_TRUE(out_file.good());
  };
  auto expect_no_tmp_files = [](const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    ASSERT_NE(d, nullptr);
    const absl::Cleanup close_d = [d] { closedir(d); };
    while (dirent* ent = readdir(d)) {
      EXPECT_EQ(std::strstr(ent->d_name, ".tmp."), nullptr)
          << "Unexpected leftover temp file: " << ent->d_name;
    }
  };
  auto save_once = [&](const std::string& path) {
    SharedXnnpackState state(path, SharedXnnpackState::kDefaultKvStrideAlignment,
                             std::string(kModelToken));
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(model_hash);
    ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, XnnpackRunner::Create({out}));
    runner.SetWeightsCache(state.weights_cache());
    runner.SetWorkspace(state.workspace());
    state.SetFinalized(false);
    ASSERT_OK(runner.PrepareRuntime());
    state.SetFinalized(true);
    state.SaveWeightCacheIfNeeded();
  };
  auto has_preloaded = [&](const std::string& path) {
    SharedXnnpackState state(path, SharedXnnpackState::kDefaultKvStrideAlignment,
                             std::string(kModelToken));
    EXPECT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(model_hash);
    return state.HasPreloadedDiskCache();
  };
  auto can_begin_stream = [&](const std::string& path) {
    SharedXnnpackState state(path, SharedXnnpackState::kDefaultKvStrideAlignment,
                             std::string(kModelToken));
    EXPECT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(model_hash);
    return state.BeginColdDiskCacheStream();
  };

  // Positive baseline: save and preload a valid cache in a private directory.
  const std::string priv_dir = make_dir("xnwc_private", 0700);
  const std::string valid_path = absl::StrCat(priv_dir, "/valid.xnwc");
  save_once(valid_path);
  ASSERT_TRUE(has_preloaded(valid_path));
  const std::string valid_bytes = read_bytes(valid_path);
  ASSERT_FALSE(valid_bytes.empty());

  // World-writable (0777) and group-writable (0770) parent directories are
  // rejected for load, save, and streaming.
  const std::string writable_dir = make_dir("xnwc_writable", 0700);
  const std::string group_writable_dir = make_dir("xnwc_group_writable", 0700);
  const std::string writable_existing =
      absl::StrCat(writable_dir, "/existing.xnwc");
  const std::string group_existing =
      absl::StrCat(group_writable_dir, "/existing.xnwc");
  write_bytes(writable_existing, valid_bytes);
  write_bytes(group_existing, valid_bytes);
  chmod(writable_dir.c_str(), 0777);
  chmod(group_writable_dir.c_str(), 0770);
  for (const auto& [dir, existing] :
       std::vector<std::pair<std::string, std::string>>{
           {writable_dir, writable_existing},
           {group_writable_dir, group_existing}}) {
    EXPECT_FALSE(has_preloaded(existing));
    const std::string new_path = absl::StrCat(dir, "/cache.xnwc");
    save_once(new_path);
    struct stat st{};
    EXPECT_NE(lstat(new_path.c_str(), &st), 0);
    EXPECT_FALSE(can_begin_stream(new_path));
  }

  // Symlink (to a valid cache), FIFO, group-writable (0660), and world-writable
  // (0602) existing targets are rejected without loading, blocking, or
  // clobbering.
  const std::string link = absl::StrCat(priv_dir, "/link.xnwc");
  ASSERT_EQ(symlink(valid_path.c_str(), link.c_str()), 0);
  const std::string fifo = absl::StrCat(priv_dir, "/fifo.xnwc");
  ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
  const std::string group_file = absl::StrCat(priv_dir, "/group.xnwc");
  const std::string world_file = absl::StrCat(priv_dir, "/world.xnwc");
  write_bytes(group_file, valid_bytes);
  write_bytes(world_file, valid_bytes);
  chmod(group_file.c_str(), 0660);
  chmod(world_file.c_str(), 0602);

  for (const std::string& bad : {link, fifo, group_file, world_file}) {
    EXPECT_FALSE(has_preloaded(bad));
    save_once(bad);
    EXPECT_FALSE(can_begin_stream(bad));
  }
  struct stat st{};
  ASSERT_EQ(lstat(link.c_str(), &st), 0);
  EXPECT_TRUE(S_ISLNK(st.st_mode));
  ASSERT_EQ(lstat(fifo.c_str(), &st), 0);
  EXPECT_TRUE(S_ISFIFO(st.st_mode));
  ASSERT_EQ(lstat(group_file.c_str(), &st), 0);
  EXPECT_TRUE(S_ISREG(st.st_mode));
  EXPECT_EQ(st.st_mode & 0777, 0660);
  EXPECT_EQ(read_bytes(group_file), valid_bytes);
  ASSERT_EQ(lstat(world_file.c_str(), &st), 0);
  EXPECT_TRUE(S_ISREG(st.st_mode));
  EXPECT_EQ(st.st_mode & 0777, 0602);
  EXPECT_EQ(read_bytes(world_file), valid_bytes);

  // Embedded NUL bytes in cache paths are rejected before creating/truncating
  // the prefix.
  const std::string nul_prefix = absl::StrCat(priv_dir, "/nul_cache.xnwc");
  const std::string nul_path =
      absl::StrCat(nul_prefix, absl::string_view("\0extra", 6));
  EXPECT_FALSE(has_preloaded(nul_path));
  save_once(nul_path);
  EXPECT_FALSE(can_begin_stream(nul_path));
  EXPECT_NE(lstat(nul_prefix.c_str(), &st), 0);

  // Cold-stream finish rejects replacing a symlink planted after begin.
  const std::string planted_path = absl::StrCat(priv_dir, "/planted.xnwc");
  std::vector<std::byte> kernels(4);
  {
    SharedXnnpackState state(planted_path,
                             SharedXnnpackState::kDefaultKvStrideAlignment,
                             std::string(kModelToken));
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(42);
    ASSERT_TRUE(state.BeginColdDiskCacheStream());
    for (const auto& [offset, payload] :
         InsertColdStreamEntries(state, kernels)) {
      ASSERT_TRUE(state.FlushColdStreamEntry(offset, payload));
    }
    ASSERT_EQ(symlink(valid_path.c_str(), planted_path.c_str()), 0);
    EXPECT_TRUE(state.FinishColdDiskCacheStream());
  }
  ASSERT_EQ(lstat(planted_path.c_str(), &st), 0);
  EXPECT_TRUE(S_ISLNK(st.st_mode));

  // Cold-stream finish stays pinned to the original dir_fd and pending_fd even
  // if a parent symlink is repointed mid-stream.
  const std::string dir_a = make_dir("xnwc_pin_a", 0700);
  const std::string dir_b = make_dir("xnwc_pin_b", 0700);
  const std::string sym_parent = absl::StrCat(priv_dir, "/pin_parent");
  ASSERT_EQ(symlink(dir_a.c_str(), sym_parent.c_str()), 0);
  const std::string pinned_path = absl::StrCat(sym_parent, "/pinned.xnwc");
  {
    SharedXnnpackState state(pinned_path,
                             SharedXnnpackState::kDefaultKvStrideAlignment,
                             std::string(kModelToken));
    ASSERT_OK(state.EnsureInitialized());
    state.PrepareWeightCacheForModel(42);
    ASSERT_TRUE(state.BeginColdDiskCacheStream());
    for (const auto& [offset, payload] :
         InsertColdStreamEntries(state, kernels)) {
      ASSERT_TRUE(state.FlushColdStreamEntry(offset, payload));
    }
    ASSERT_EQ(unlink(sym_parent.c_str()), 0);
    ASSERT_EQ(symlink(dir_b.c_str(), sym_parent.c_str()), 0);
    EXPECT_TRUE(state.FinishColdDiskCacheStream());
  }
  const std::string expected_in_a = absl::StrCat(dir_a, "/pinned.xnwc");
  const std::string unexpected_in_b = absl::StrCat(dir_b, "/pinned.xnwc");
  ASSERT_EQ(lstat(expected_in_a.c_str(), &st), 0);
  EXPECT_TRUE(S_ISREG(st.st_mode));
  EXPECT_NE(lstat(unexpected_in_b.c_str(), &st), 0);

  for (const std::string& dir :
       {priv_dir, writable_dir, group_writable_dir, dir_a, dir_b}) {
    expect_no_tmp_files(dir);
  }
}
#endif  // defined(__linux__) || defined(__APPLE__)

}  // namespace
}  // namespace litert::tensor::models::common::xnnpack_internal
