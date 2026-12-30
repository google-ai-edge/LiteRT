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

#include "tensor/models/common/transformer_blocks.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/xnnpack/arithmetic.h"  // IWYU pragma: keep
#include "tensor/backends/ynnpack/arithmetic.h"  // IWYU pragma: keep
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/examples/ops/transformer/transformer_ops_xnnpack.h"  // IWYU pragma: keep
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/transformer_ops_graph.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/runners/ynnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::litert::tensor::examples::LazyTensorMapping;
using ::litert::tensor::examples::TensorMapping;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Pointwise;

// Synthetic 2-layer model built using `GqaAttention` and `GatedMlp`:
// - Layer 0: GQA (`num_heads=2, num_kv_heads=1, head_dim=4, rotary_dim=2`
//   partial RoPE, `gated_q_proj=true`, `attn_logit_softcapping=30.0f`, per-head
//   `q_norm` & `k_norm`) + SwiGLU `GatedMlp`.
// - Layer 1: KV-sharing GQA (`LayerStateKind::kNone`, reusing Layer 0's
//   `key_all` / `value_all`) + GeGLU `GatedMlp`.
struct BlocksTestConfig {
  int vocab_size = 16;
  int hidden_size = 8;
  int intermediate_size = 16;
  int num_heads = 2;
  int num_kv_heads = 1;
  int head_dim = 4;
  int rotary_dim = 2;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-6f;
};

struct BlocksTestTraits {
  static constexpr absl::string_view kName = "BlocksTestModel";
  using Config = BlocksTestConfig;

  static absl::StatusOr<Config> ParseConfig(absl::string_view) {
    return Config{};
  }
  static absl::Status ValidateConfig(const Config&) { return absl::OkStatus(); }
  static absl::string_view EmbeddingTensorName() { return "embed"; }
  static bool HasTiedLmHead(const Config&) { return true; }
  static absl::flat_hash_map<std::string, std::string> CheckpointNameMapping(
      absl::Span<const std::string> names) {
    absl::flat_hash_map<std::string, std::string> m;
    for (const auto& n : names) m[n] = n;
    return m;
  }
  static absl::flat_hash_map<std::string, std::string> GgufNameMapping(
      absl::Span<const std::string> names) {
    return CheckpointNameMapping(names);
  }
  static void RegisterCheckpointHooks(LazyTensorMapping&, WeightQuantization) {}
  static void RegisterGgufCheckpointHooks(LazyTensorMapping&, const Config&) {}
  static std::string FormatUserTurn(absl::string_view msg) {
    return std::string(msg);
  }
  static bool IsEndOfTurn(int) { return false; }

  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = c.rotary_dim;
    layout.rope_theta = c.rope_theta;
    layout.layers = {
        LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim),
        LayerStateSpec::None(),
    };
    return layout;
  }

  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map;
    const int q_dim = c.num_heads * c.head_dim;
    const int kv_dim = c.num_kv_heads * c.head_dim;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    // Layer 0 (gated_q_proj = true -> 2 * q_dim).
    map.Add("l0.q", {2 * q_dim, c.hidden_size});
    map.Add("l0.k", {kv_dim, c.hidden_size});
    map.Add("l0.v", {kv_dim, c.hidden_size});
    map.Add("l0.o", {c.hidden_size, q_dim});
    map.Add("l0.q_norm", {c.head_dim});
    map.Add("l0.k_norm", {c.head_dim});
    map.Add("l0.gate", {c.intermediate_size, c.hidden_size});
    map.Add("l0.up", {c.intermediate_size, c.hidden_size});
    map.Add("l0.down", {c.hidden_size, c.intermediate_size});
    // Layer 1 (KV sharing -> only q and o).
    map.Add("l1.q", {q_dim, c.hidden_size});
    map.Add("l1.o", {c.hidden_size, q_dim});
    map.Add("l1.gate", {c.intermediate_size, c.hidden_size});
    map.Add("l1.up", {c.intermediate_size, c.hidden_size});
    map.Add("l1.down", {c.hidden_size, c.intermediate_size});
    return map;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(c), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          Tensor<Tag> eps(
              {.type = Type::kFP32, .shape = {1}, .buffer = c.norm_eps});
          Tensor<Tag> x = in.embedded_input;

          // Layer 0: Gated GQA with partial RoPE, Q/K norm, and logit
          // softcapping, followed by SwiGLU MLP.
          GqaAttentionWeights<Tag> w0;
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.q_proj, weights.Get("l0.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.k_proj, weights.Get("l0.k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.v_proj, weights.Get("l0.v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.o_proj, weights.Get("l0.o"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.q_norm, weights.Get("l0.q_norm"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.k_norm, weights.Get("l0.k_norm"));
          const Tensor<Tag> k_cache0 =
              !in.key_caches.empty() ? in.key_caches[0]
                                     : Tensor<Tag>(TensorHandle::Invalid());
          const Tensor<Tag> v_cache0 =
              !in.value_caches.empty() ? in.value_caches[0]
                                       : Tensor<Tag>(TensorHandle::Invalid());
          LRT_TENSOR_ASSIGN_OR_RETURN(
              GqaAttentionOutput<Tag> attn0,
              GqaAttention(x, in.attention_mask, in.rope_cos, in.rope_sin,
                           k_cache0, v_cache0,
                           GqaAttentionConfig{
                               .num_attention_heads = c.num_heads,
                               .num_key_value_heads = c.num_kv_heads,
                               .head_dim = c.head_dim,
                               .rotary_dim = c.rotary_dim,
                               .attn_logit_softcapping = 30.0f,
                               .gated_q_proj = true,
                           },
                           w0, eps));
          x = Add(x, attn0.output);

          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> g0, weights.Get("l0.gate"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> u0, weights.Get("l0.up"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> d0, weights.Get("l0.down"));
          x = Add(x, GatedMlp(x, g0, u0, d0, FFNActivation::kSwish));

          // Layer 1: KV-sharing GQA (`shared_key_all = attn0.key_all`),
          // followed by GeGLU MLP.
          GqaAttentionWeights<Tag> w1;
          LRT_TENSOR_ASSIGN_OR_RETURN(w1.q_proj, weights.Get("l1.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w1.o_proj, weights.Get("l1.o"));
          LRT_TENSOR_ASSIGN_OR_RETURN(
              GqaAttentionOutput<Tag> attn1,
              GqaAttention(x, in.attention_mask, in.rope_cos, in.rope_sin,
                           Tensor<Tag>(TensorHandle::Invalid()),
                           Tensor<Tag>(TensorHandle::Invalid()),
                           GqaAttentionConfig{
                               .num_attention_heads = c.num_heads,
                               .num_key_value_heads = c.num_kv_heads,
                               .head_dim = c.head_dim,
                               .rotary_dim = c.rotary_dim,
                           },
                           w1, eps, attn0.key_all, attn0.value_all));
          x = Add(x, attn1.output);

          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> g1, weights.Get("l1.gate"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> u1, weights.Get("l1.up"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> d1, weights.Get("l1.down"));
          x = Add(x, GatedMlp(x, g1, u1, d1, FFNActivation::kGeluApproximate));

          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));
          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(x, embed);
          out.key_caches.resize(2, TensorHandle::Invalid());
          out.value_caches.resize(2, TensorHandle::Invalid());
          out.conv_states.resize(2, TensorHandle::Invalid());
          out.recurrent_states.resize(2, TensorHandle::Invalid());
          out.key_caches[0] = attn0.key;
          out.value_caches[0] = attn0.value;
          return out;
        });
  }
};

TEST(TransformerBlocksTest,
     GqaAttentionAndGatedMlpPrefillMatchesDecodeAndSavesWeightCacheToDisk) {
  using Runtime = TextDecoderRuntime<BlocksTestTraits>;
  const BlocksTestConfig config;
  const int vocab = config.vocab_size;
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/blocks_test_weight_cache.xnn");
  std::remove(cache_path.c_str());

  // 1. Run 1: compiles from scratch (`inserts > 0`) and writes packed weights
  //    to `cache_path`.
  auto backend1 = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1, .weight_cache_path = cache_path});
  ASSERT_OK_AND_ASSIGN(auto runtime1,
                       Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                std::move(backend1)));

  const std::vector<int> tokens = {1, 3, 2, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime1->Prefill(tokens));
  const size_t first_run_inserts = runtime1->backend().weights_cache_inserts();
  EXPECT_GT(first_run_inserts, 0u);

  ASSERT_OK_AND_ASSIGN(std::vector<float> prefix_logits,
                       runtime1->Prefill(absl::MakeConstSpan(tokens).first(3)));
  (void)prefix_logits;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       runtime1->Decode(tokens.back()));
  EXPECT_THAT(decode_logits,
              Pointwise(FloatNear(1e-5f),
                        absl::MakeConstSpan(full_logits).last(vocab)));
  // Destroy `runtime1` so its background `disk_sync_thread_` finishes fsync +
  // rename of `cache_path` before Run 2 opens it.
  runtime1.reset();

  // 2. Run 2: a brand-new `XnnpackRuntimeBackend` with freshly synthesized
  //    weight tensors (at distinct memory addresses) loads packed weights from
  //    `cache_path` on its very first `Compile`, achieving 0 new inserts!
  auto backend2 = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1, .weight_cache_path = cache_path});
  ASSERT_OK_AND_ASSIGN(auto runtime2,
                       Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                std::move(backend2)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cached_logits,
                       runtime2->Prefill(tokens));
  EXPECT_EQ(runtime2->backend().weights_cache_inserts(), 0u);
  EXPECT_EQ(runtime2->backend().weights_cache_look_up_hits(),
            first_run_inserts);
  EXPECT_THAT(cached_logits, Pointwise(FloatNear(1e-6f), full_logits));
  runtime2.reset();

  // 3. Run 3: a different model configuration (or different weight values)
  //    pointing at the same `cache_path` rejects the mismatched `model_hash` in
  //    the disk cache header and packs all weights fresh (on POSIX, cold
  //    streaming writes and reloads the fresh Run 3 `.xnwc` before
  //    `PrepareRuntime()`, so `weights_cache_inserts()` still equals
  //    `first_run_inserts`).
  BlocksTestConfig different_config = config;
  different_config.intermediate_size = 24;
  auto backend3 = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1, .weight_cache_path = cache_path});
  ASSERT_OK_AND_ASSIGN(auto runtime3, Runtime::CreateSynthetic(
                                          different_config, {.max_seq_len = 8},
                                          std::move(backend3)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> different_logits,
                       runtime3->Prefill(tokens));
  EXPECT_EQ(runtime3->backend().weights_cache_inserts(), first_run_inserts);
  EXPECT_EQ(different_logits.size(), tokens.size() * vocab);
  // Join `runtime3`'s background `disk_sync_thread_` before Run 4 reloads.
  runtime3.reset();

  // 4. Run 4: a warm reload of `different_config` reuses Run 3's cache.
  auto backend4 = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1, .weight_cache_path = cache_path});
  ASSERT_OK_AND_ASSIGN(auto runtime4, Runtime::CreateSynthetic(
                                          different_config, {.max_seq_len = 8},
                                          std::move(backend4)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> different_warm_logits,
                       runtime4->Prefill(tokens));
  EXPECT_EQ(runtime4->backend().weights_cache_inserts(), 0u);
  EXPECT_GE(runtime4->backend().weights_cache_look_up_hits(),
            first_run_inserts);
  ASSERT_EQ(different_warm_logits.size(), different_logits.size());
  for (size_t i = 0; i < different_logits.size(); ++i) {
    EXPECT_NEAR(different_warm_logits[i], different_logits[i], 1e-4f);
  }
  runtime4.reset();

  std::remove(cache_path.c_str());
}

TEST(TransformerBlocksTest,
     XnnpackPreloadWeightCacheWithModelTokenSkipsRepackingAndMatchesLogits) {
  using Runtime = TextDecoderRuntime<BlocksTestTraits>;
  const BlocksTestConfig config;
  const int vocab = config.vocab_size;
  const std::string cache_path =
      absl::StrCat(::testing::TempDir(), "/blocks_test_token_cache.xnwc");
  std::remove(cache_path.c_str());

  // 1. Cold run with a model token: packs Pass 1, compiles Pass 2 using
  //    bufferless stubs with 0 new inserts, and saves v3 named cache to disk.
  auto backend1 = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1,
                            .weight_cache_path = cache_path,
                            .weight_cache_model_token = "model_v1"});
  ASSERT_OK_AND_ASSIGN(auto runtime1,
                       Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                std::move(backend1)));
  const std::vector<int> tokens = {1, 3, 2, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cold_prefill,
                       runtime1->Prefill(tokens));
  const size_t first_inserts = runtime1->backend().weights_cache_inserts();
  EXPECT_GT(first_inserts, 0u);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cold_decode,
                       runtime1->Decode(4));
  EXPECT_EQ(runtime1->backend().weights_cache_inserts(), first_inserts);
  EXPECT_GE(runtime1->backend().weights_cache_look_up_hits(), first_inserts);
  // Join `runtime1`'s background `disk_sync_thread_` before Run 2 reloads.
  runtime1.reset();

  // 2. Warm run with the same model token: PreloadWeightCache loads named
  //    entries before Pass 1, exposing HasPreloadedWeight() and achieving 0
  //    new inserts across both prefill and decode passes.
  auto backend2 = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1,
                            .weight_cache_path = cache_path,
                            .weight_cache_model_token = "model_v1"});
  ASSERT_OK_AND_ASSIGN(auto runtime2,
                       Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                std::move(backend2)));
  EXPECT_TRUE(runtime2->backend().HasPreloadedWeight("l0.o"));
  EXPECT_TRUE(runtime2->backend().HasPreloadedWeight("l0.q"));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> warm_prefill,
                       runtime2->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> warm_decode,
                       runtime2->Decode(4));
  EXPECT_EQ(runtime2->backend().weights_cache_inserts(), 0u);
  EXPECT_GE(runtime2->backend().weights_cache_look_up_hits(),
            2 * first_inserts);
  EXPECT_THAT(warm_prefill, Pointwise(FloatNear(1e-6f), cold_prefill));
  EXPECT_THAT(warm_decode, Pointwise(FloatNear(1e-6f), cold_decode));
  runtime2.reset();

  // 3. Mismatched model token ignores disk cache and packs cleanly.
  auto backend3 = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1,
                            .weight_cache_path = cache_path,
                            .weight_cache_model_token = "model_v2"});
  ASSERT_OK_AND_ASSIGN(auto runtime3,
                       Runtime::CreateSynthetic(config, {.max_seq_len = 8},
                                                std::move(backend3)));
  EXPECT_FALSE(runtime3->backend().HasPreloadedWeight("l0.o"));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> token_mismatch_prefill,
                       runtime3->Prefill(tokens));
  EXPECT_EQ(runtime3->backend().weights_cache_inserts(), first_inserts);
  EXPECT_EQ(token_mismatch_prefill.size(), tokens.size() * vocab);
  runtime3.reset();

  std::remove(cache_path.c_str());
}

using XnnTensor = Tensor<XnnpackMixinTag>;

// An FP32 constant of `shape` holding `values`.
XnnTensor Constant(absl::string_view name, std::vector<int> shape,
                   std::vector<float> values) {
  return XnnTensor(TensorInit{.name = std::string(name),
                              .type = Type::kFP32,
                              .shape = std::move(shape),
                              .buffer = std::move(values)});
}

// Multi-head attention (as many KV heads as query heads) over 3 tokens of
// width 4, without RoPE, Q/K norms or a KV cache.
constexpr int kSeqLen = 3;
constexpr int kNumHeads = 2;
constexpr int kHeadDim = 2;
constexpr int kHidden = kNumHeads * kHeadDim;
constexpr float kNormEps = 1e-6f;

struct AttentionTestWeights {
  std::vector<float> q = SyntheticRandom(kHidden * kHidden, /*seed=*/11, 1.0f);
  std::vector<float> k = SyntheticRandom(kHidden * kHidden, /*seed=*/12, 1.0f);
  std::vector<float> v = SyntheticRandom(kHidden * kHidden, /*seed=*/13, 1.0f);
  std::vector<float> o = SyntheticRandom(kHidden * kHidden, /*seed=*/14, 1.0f);
};

// The current tokens' values ([num_heads, seq_len, head_dim]) and the output
// ([seq_len, hidden]) of an attention block.
struct AttentionResult {
  std::vector<float> value;
  std::vector<float> output;
};

// The attention of `GqaAttention` computed directly: causal softmax attention
// per head with scale 1 / sqrt(head_dim), over values that are, when
// `value_rms_norm`, RMS-normalized over `head_dim` per token and head and
// scaled by `v_scale` (unless empty).
AttentionResult ManualAttention(const AttentionTestWeights& w,
                                absl::Span<const float> x, bool value_rms_norm,
                                absl::Span<const float> v_scale) {
  std::vector<float> q(kSeqLen * kHidden), k(kSeqLen * kHidden),
      v(kSeqLen * kHidden);
  for (int t = 0; t < kSeqLen; ++t) {
    for (int o = 0; o < kHidden; ++o) {
      for (int i = 0; i < kHidden; ++i) {
        q[t * kHidden + o] += w.q[o * kHidden + i] * x[t * kHidden + i];
        k[t * kHidden + o] += w.k[o * kHidden + i] * x[t * kHidden + i];
        v[t * kHidden + o] += w.v[o * kHidden + i] * x[t * kHidden + i];
      }
    }
    if (!value_rms_norm) continue;
    for (int h = 0; h < kNumHeads; ++h) {
      float* head = &v[t * kHidden + h * kHeadDim];
      float mean_square = 0.0f;
      for (int d = 0; d < kHeadDim; ++d) {
        mean_square += head[d] * head[d] / kHeadDim;
      }
      const float inv_rms = 1.0f / std::sqrt(mean_square + kNormEps);
      for (int d = 0; d < kHeadDim; ++d) {
        head[d] *= inv_rms * (v_scale.empty() ? 1.0f : v_scale[d]);
      }
    }
  }

  AttentionResult result;
  result.value.resize(kNumHeads * kSeqLen * kHeadDim);
  std::vector<float> context(kSeqLen * kHidden);
  for (int h = 0; h < kNumHeads; ++h) {
    for (int t = 0; t < kSeqLen; ++t) {
      for (int d = 0; d < kHeadDim; ++d) {
        result.value[(h * kSeqLen + t) * kHeadDim + d] =
            v[t * kHidden + h * kHeadDim + d];
      }
      std::vector<float> weights(t + 1);
      float max_score = -1e30f;
      for (int s = 0; s <= t; ++s) {
        for (int d = 0; d < kHeadDim; ++d) {
          weights[s] += q[t * kHidden + h * kHeadDim + d] *
                        k[s * kHidden + h * kHeadDim + d];
        }
        weights[s] /= std::sqrt(static_cast<float>(kHeadDim));
        max_score = std::max(max_score, weights[s]);
      }
      float sum = 0.0f;
      for (float& weight : weights) {
        weight = std::exp(weight - max_score);
        sum += weight;
      }
      for (int s = 0; s <= t; ++s) {
        for (int d = 0; d < kHeadDim; ++d) {
          context[t * kHidden + h * kHeadDim + d] +=
              weights[s] / sum * v[s * kHidden + h * kHeadDim + d];
        }
      }
    }
  }
  result.output.resize(kSeqLen * kHidden);
  for (int t = 0; t < kSeqLen; ++t) {
    for (int o = 0; o < kHidden; ++o) {
      for (int j = 0; j < kHidden; ++j) {
        result.output[t * kHidden + o] +=
            w.o[o * kHidden + j] * context[t * kHidden + j];
      }
    }
  }
  return result;
}

XnnTensor AttentionInput() {
  return XnnTensor(TensorInit{.name = "attention_input",
                              .type = Type::kFP32,
                              .shape = {1, kSeqLen, kHidden}});
}

GqaAttentionWeights<XnnpackMixinTag> AttentionWeights(
    const AttentionTestWeights& w) {
  GqaAttentionWeights<XnnpackMixinTag> weights;
  weights.q_proj = Constant("q_proj", {kHidden, kHidden}, w.q);
  weights.k_proj = Constant("k_proj", {kHidden, kHidden}, w.k);
  weights.v_proj = Constant("v_proj", {kHidden, kHidden}, w.v);
  weights.o_proj = Constant("o_proj", {kHidden, kHidden}, w.o);
  return weights;
}

GqaAttentionConfig AttentionConfig(bool value_rms_norm) {
  return {.num_attention_heads = kNumHeads,
          .num_key_value_heads = kNumHeads,
          .head_dim = kHeadDim,
          .value_rms_norm = value_rms_norm};
}

// Runs `GqaAttention` with a causal mask on XNNPACK; `v_scale` (unless empty)
// is the value RMSNorm scale.
absl::StatusOr<AttentionResult> RunGqaAttention(
    const AttentionTestWeights& w, absl::Span<const float> x,
    bool value_rms_norm, absl::Span<const float> v_scale) {
  const XnnTensor input = AttentionInput();
  GqaAttentionWeights<XnnpackMixinTag> weights = AttentionWeights(w);
  if (!v_scale.empty()) {
    weights.v_norm =
        Constant("v_norm", {kHeadDim},
                 std::vector<float>(v_scale.begin(), v_scale.end()));
  }
  const XnnTensor none = TensorHandle::Invalid();
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const GqaAttentionOutput<XnnpackMixinTag> attention,
      GqaAttention(input,
                   Constant("mask", {1, 1, kSeqLen, kSeqLen},
                            CausalMask(kSeqLen, kSeqLen)),
                   none, none, none, none, AttentionConfig(value_rms_norm),
                   weights, Constant("eps", {1}, {kNormEps})));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      XnnpackRunner runner,
      XnnpackRunner::Create({attention.value, attention.output}));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(input, x));
  LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  AttentionResult result;
  LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> value,
                              runner.ReadOutputAs<float>(attention.value));
  result.value.assign(value.begin(), value.end());
  LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> output,
                              runner.ReadOutputAs<float>(attention.output));
  result.output.assign(output.begin(), output.end());
  return result;
}

TEST(GqaAttentionTest, ValueRmsNormNormalizesEachValueHeadBeforeAttention) {
  const AttentionTestWeights w;
  const std::vector<float> x =
      SyntheticRandom(kSeqLen * kHidden, /*seed=*/7, /*scale=*/4.0f);
  const std::vector<float> v_scale = {0.5f, 2.0f};

  ASSERT_OK_AND_ASSIGN(const AttentionResult scaled,
                       RunGqaAttention(w, x, /*value_rms_norm=*/true, v_scale));
  const AttentionResult expected_scaled =
      ManualAttention(w, x, /*value_rms_norm=*/true, v_scale);
  EXPECT_THAT(scaled.value, Pointwise(FloatNear(1e-5f), expected_scaled.value));
  EXPECT_THAT(scaled.output,
              Pointwise(FloatNear(1e-5f), expected_scaled.output));

  // Without `v_norm` the values are normalized scale-free.
  ASSERT_OK_AND_ASSIGN(
      const AttentionResult scale_free,
      RunGqaAttention(w, x, /*value_rms_norm=*/true, /*v_scale=*/{}));
  const AttentionResult expected_scale_free =
      ManualAttention(w, x, /*value_rms_norm=*/true, /*v_scale=*/{});
  EXPECT_THAT(scale_free.value,
              Pointwise(FloatNear(1e-5f), expected_scale_free.value));
  EXPECT_THAT(scale_free.output,
              Pointwise(FloatNear(1e-5f), expected_scale_free.output));

  // Disabled by default.
  ASSERT_OK_AND_ASSIGN(
      const AttentionResult plain,
      RunGqaAttention(w, x, /*value_rms_norm=*/false, /*v_scale=*/{}));
  const AttentionResult expected_plain =
      ManualAttention(w, x, /*value_rms_norm=*/false, /*v_scale=*/{});
  EXPECT_THAT(plain.value, Pointwise(FloatNear(1e-5f), expected_plain.value));
  EXPECT_THAT(plain.output, Pointwise(FloatNear(1e-5f), expected_plain.output));
}

TEST(GqaAttentionTest, LastTokenOutputOnlyMatchesFullAttentionAndKeepsFullKv) {
  const AttentionTestWeights w;
  const std::vector<float> x =
      SyntheticRandom(kSeqLen * kHidden, /*seed=*/11, /*scale=*/2.0f);
  std::vector<float> cos_vals(kSeqLen * kHeadDim);
  std::vector<float> sin_vals(kSeqLen * kHeadDim);
  for (int t = 0; t < kSeqLen; ++t) {
    for (int d = 0; d < kHeadDim; ++d) {
      const float angle = 0.25f * static_cast<float>(t + 1) *
                          static_cast<float>((d % (kHeadDim / 2)) + 1);
      cos_vals[t * kHeadDim + d] = std::cos(angle);
      sin_vals[t * kHeadDim + d] = std::sin(angle);
    }
  }
  constexpr int kCacheLen = 2;
  const std::vector<float> k_cache_vals = SyntheticRandom(
      kNumHeads * kCacheLen * kHeadDim, /*seed=*/23, /*scale=*/0.5f);
  const std::vector<float> v_cache_vals = SyntheticRandom(
      kNumHeads * kCacheLen * kHeadDim, /*seed=*/29, /*scale=*/0.5f);

  struct RunOut {
    std::vector<float> key;
    std::vector<float> value;
    std::vector<float> output;
    Shape output_shape;
  };
  for (const bool with_cache : {false, true}) {
    const int total_kv = with_cache ? (kCacheLen + kSeqLen) : kSeqLen;
    auto run = [&](bool last_token_only) -> absl::StatusOr<RunOut> {
      const XnnTensor input = AttentionInput();
      GqaAttentionWeights<XnnpackMixinTag> weights = AttentionWeights(w);
      GqaAttentionConfig cfg = AttentionConfig(/*value_rms_norm=*/true);
      cfg.is_causal = true;
      cfg.last_token_output_only = last_token_only;
      const XnnTensor mask = Constant("mask", {1, 1, kSeqLen, total_kv},
                                      CausalMask(kSeqLen, total_kv));
      const XnnTensor cos_t = Constant("cos", {kSeqLen, kHeadDim}, cos_vals);
      const XnnTensor sin_t = Constant("sin", {kSeqLen, kHeadDim}, sin_vals);
      const XnnTensor k_cache =
          with_cache ? Constant("k_cache", {1, kNumHeads, kCacheLen, kHeadDim},
                                k_cache_vals)
                     : XnnTensor(TensorHandle::Invalid());
      const XnnTensor v_cache =
          with_cache ? Constant("v_cache", {1, kNumHeads, kCacheLen, kHeadDim},
                                v_cache_vals)
                     : XnnTensor(TensorHandle::Invalid());
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const GqaAttentionOutput<XnnpackMixinTag> attn,
          GqaAttention(input, mask, cos_t, sin_t, k_cache, v_cache, cfg,
                       weights, Constant("eps", {1}, {kNormEps})));
      LRT_TENSOR_ASSIGN_OR_RETURN(
          XnnpackRunner runner,
          XnnpackRunner::Create({attn.key, attn.value, attn.output}));
      LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(input, x));
      LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
      LRT_TENSOR_ASSIGN_OR_RETURN(auto k_out,
                                  runner.ReadOutputAs<float>(attn.key));
      LRT_TENSOR_ASSIGN_OR_RETURN(auto v_out,
                                  runner.ReadOutputAs<float>(attn.value));
      LRT_TENSOR_ASSIGN_OR_RETURN(auto y_out,
                                  runner.ReadOutputAs<float>(attn.output));
      return RunOut{
          .key = std::vector<float>(k_out.begin(), k_out.end()),
          .value = std::vector<float>(v_out.begin(), v_out.end()),
          .output = std::vector<float>(y_out.begin(), y_out.end()),
          .output_shape = attn.output.GetShape(),
      };
    };

    ASSERT_OK_AND_ASSIGN(const RunOut full, run(/*last_token_only=*/false));
    ASSERT_OK_AND_ASSIGN(const RunOut last, run(/*last_token_only=*/true));
    EXPECT_EQ(last.output_shape, (Shape{1, 1, kHidden}));
    EXPECT_THAT(last.key, Pointwise(FloatNear(1e-5f), full.key));
    EXPECT_THAT(last.value, Pointwise(FloatNear(1e-5f), full.value));
    const absl::Span<const float> expected_last =
        absl::MakeConstSpan(full.output).last(kHidden);
    EXPECT_THAT(last.output, Pointwise(FloatNear(1e-5f), expected_last));
  }
}

TEST(GqaAttentionTest, ValueRmsNormNeedsEpsAndRejectsAnUnusedScale) {
  const AttentionTestWeights w;
  const XnnTensor none = TensorHandle::Invalid();
  EXPECT_THAT(GqaAttention(AttentionInput(), none, none, none, none, none,
                           AttentionConfig(/*value_rms_norm=*/true),
                           AttentionWeights(w)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  GqaAttentionWeights<XnnpackMixinTag> weights = AttentionWeights(w);
  weights.v_norm = Constant("v_norm", {kHeadDim}, {1.0f, 1.0f});
  EXPECT_THAT(GqaAttention(AttentionInput(), none, none, none, none, none,
                           AttentionConfig(/*value_rms_norm=*/false), weights,
                           Constant("eps", {1}, {kNormEps})),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(GqaAttentionTest, KvSharingLayersSkipTheValueRmsNorm) {
  const AttentionTestWeights w;
  const XnnTensor input = AttentionInput();
  const XnnTensor none = TensorHandle::Invalid();
  const XnnTensor eps = Constant("eps", {1}, {kNormEps});
  ASSERT_OK_AND_ASSIGN(const GqaAttentionOutput<XnnpackMixinTag> producer,
                       GqaAttention(input, none, none, none, none, none,
                                    AttentionConfig(/*value_rms_norm=*/true),
                                    AttentionWeights(w), eps));

  GqaAttentionWeights<XnnpackMixinTag> shared_weights;
  shared_weights.q_proj = Constant("shared_q_proj", {kHidden, kHidden}, w.q);
  shared_weights.o_proj = Constant("shared_o_proj", {kHidden, kHidden}, w.o);
  ASSERT_OK_AND_ASSIGN(
      const GqaAttentionOutput<XnnpackMixinTag> shared,
      GqaAttention(input, none, none, none, none, none,
                   AttentionConfig(/*value_rms_norm=*/true), shared_weights,
                   eps, producer.key_all, producer.value_all));
  // The producer's (already normalized) values are attended to as they are.
  EXPECT_TRUE(shared.value_all == producer.value_all);
  EXPECT_FALSE(shared.value.GetStatus().ok());
}

TEST(GqaAttentionTest, ScaleFreeValueRmsNormOmitsScaleTensor) {
  const AttentionTestWeights w;
  const XnnTensor input = AttentionInput();
  const XnnTensor none = TensorHandle::Invalid();
  const XnnTensor eps = Constant("eps", {1}, {kNormEps});
  ASSERT_OK_AND_ASSIGN(const GqaAttentionOutput<XnnpackMixinTag> out,
                       GqaAttention(input, none, none, none, none, none,
                                    AttentionConfig(/*value_rms_norm=*/true),
                                    AttentionWeights(w), eps));
  const graph::Operation* transpose_op =
      out.value.GetRaw().group->producer.get();
  ASSERT_NE(transpose_op, nullptr);
  ASSERT_EQ(transpose_op->GetName(), "Transpose");
  ASSERT_FALSE(transpose_op->inputs.empty());
  const graph::Operation* rmsnorm_op =
      transpose_op->inputs[0].group->producer.get();
  ASSERT_NE(rmsnorm_op, nullptr);
  EXPECT_EQ(rmsnorm_op->GetName(), "RmsNorm");
  ASSERT_GE(rmsnorm_op->inputs.size(), 2u);
  EXPECT_EQ(rmsnorm_op->inputs[1].group, nullptr);
}

// Runs `ApplyPartialOrFullRoPE` on XNNPACK over `[1, kHeads, kSeq, kDim]`
// inputs with `[1, 1, kSeq, rotary_dim]` tables.
absl::StatusOr<std::vector<float>> RunPartialOrFullRoPE(
    absl::Span<const float> x_data, absl::Span<const float> cos_data,
    absl::Span<const float> sin_data, int heads, int seq_len, int head_dim,
    int rotary_dim, float rope_proportion) {
  const int table_dim = rotary_dim > 0 ? rotary_dim : head_dim;
  XnnTensor x = Constant("x", {1, heads, seq_len, head_dim},
                         std::vector<float>(x_data.begin(), x_data.end()));
  XnnTensor c = Constant("cos", {1, 1, seq_len, table_dim},
                         std::vector<float>(cos_data.begin(), cos_data.end()));
  XnnTensor s = Constant("sin", {1, 1, seq_len, table_dim},
                         std::vector<float>(sin_data.begin(), sin_data.end()));
  XnnTensor y = ApplyPartialOrFullRoPE(x, c, s, rotary_dim, rope_proportion);
  LRT_TENSOR_RETURN_IF_ERROR(y.GetStatus());
  LRT_TENSOR_ASSIGN_OR_RETURN(XnnpackRunner runner, XnnpackRunner::Create({y}));
  LRT_TENSOR_RETURN_IF_ERROR(runner.PrepareRuntime());
  LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> out,
                              runner.ReadOutputAs<float>(y));
  return std::vector<float>(out.begin(), out.end());
}

TEST(GqaAttentionTest, ProportionalRoPEMatchesFullTableAndSkipsStationary) {
  constexpr int kHeads = 2;
  constexpr int kSeq = 3;
  constexpr int kDim = 32;
  constexpr float kProportion = 0.25f;

  const std::vector<float> x_data =
      SyntheticRandom(kHeads * kSeq * kDim, /*seed=*/11, /*scale=*/2.0f);
  std::vector<float> cos_data;
  std::vector<float> sin_data;
  RopeTables(/*start_pos=*/5, kSeq, kDim, /*theta=*/1000000.0f, cos_data,
             sin_data, kProportion);

  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> ref,
      RunPartialOrFullRoPE(x_data, cos_data, sin_data, kHeads, kSeq, kDim, kDim,
                           /*rope_proportion=*/1.0f));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> fast,
                       RunPartialOrFullRoPE(x_data, cos_data, sin_data, kHeads,
                                            kSeq, kDim, kDim, kProportion));
  EXPECT_THAT(fast, Pointwise(FloatNear(1e-6f), ref));

  // The proportional path must never read the stationary table slots: poison
  // them (instead of `cos = 1, sin = 0`) and expect the same output.
  const int half = kDim / 2;
  const int rope_angles = static_cast<int>(kProportion * half);
  std::vector<float> poisoned_cos = cos_data;
  std::vector<float> poisoned_sin = sin_data;
  for (int t = 0; t < kSeq; ++t) {
    for (int i = rope_angles; i < half; ++i) {
      for (int j : {i, half + i}) {
        poisoned_cos[t * kDim + j] = 3.0f + i;
        poisoned_sin[t * kDim + j] = -7.0f - i;
      }
    }
  }
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> poisoned,
      RunPartialOrFullRoPE(x_data, poisoned_cos, poisoned_sin, kHeads, kSeq,
                           kDim, kDim, kProportion));
  EXPECT_THAT(poisoned, Pointwise(FloatNear(1e-6f), ref));

  // With no rotating pair, the tables (all `cos = 1, sin = 0`) still feed the
  // graph and the output equals the input.
  std::vector<float> id_cos;
  std::vector<float> id_sin;
  RopeTables(/*start_pos=*/5, kSeq, kDim, /*theta=*/1000000.0f, id_cos, id_sin,
             /*proportion=*/0.0f);
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> identity,
      RunPartialOrFullRoPE(x_data, id_cos, id_sin, kHeads, kSeq, kDim, kDim,
                           /*rope_proportion=*/0.0f));
  EXPECT_THAT(identity, Pointwise(FloatNear(1e-6f), x_data));
}

TEST(GqaAttentionTest, ProportionalRoPEWithPartialRotaryDim) {
  constexpr int kHeads = 2;
  constexpr int kSeq = 3;
  constexpr int kDim = 16;
  constexpr int kRotaryDim = 8;
  constexpr float kProportion = 0.5f;

  const std::vector<float> x_data =
      SyntheticRandom(kHeads * kSeq * kDim, /*seed=*/21, /*scale=*/2.0f);
  std::vector<float> cos_data;
  std::vector<float> sin_data;
  RopeTables(/*start_pos=*/2, kSeq, kRotaryDim, /*theta=*/10000.0f, cos_data,
             sin_data, kProportion);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref,
                       RunPartialOrFullRoPE(x_data, cos_data, sin_data, kHeads,
                                            kSeq, kDim, kRotaryDim,
                                            /*rope_proportion=*/1.0f));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> fast,
      RunPartialOrFullRoPE(x_data, cos_data, sin_data, kHeads, kSeq, kDim,
                           kRotaryDim, kProportion));
  EXPECT_THAT(fast, Pointwise(FloatNear(1e-6f), ref));
}

TEST(GqaAttentionTest, PartialOrFullRoPERejectsInvalidInputs) {
  const XnnTensor x = Constant("x", {1, 2, 3, 8}, std::vector<float>(48));
  const XnnTensor c = Constant("cos", {1, 1, 3, 8}, std::vector<float>(24));
  const XnnTensor s = Constant("sin", {1, 1, 3, 8}, std::vector<float>(24));
  for (const float bad : {std::nanf(""), -0.25f, 1.5f}) {
    EXPECT_THAT(ApplyPartialOrFullRoPE(x, c, s, 8, bad).GetStatus(),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << bad;
  }
  // Rank-3 input.
  const XnnTensor x3 = Constant("x3", {2, 3, 8}, std::vector<float>(48));
  EXPECT_THAT(ApplyPartialOrFullRoPE(x3, c, s).GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Tables too narrow for the rotating pairs or not broadcastable to `x`.
  const XnnTensor narrow_c =
      Constant("narrow_cos", {1, 1, 3, 1}, std::vector<float>(3));
  EXPECT_THAT(ApplyPartialOrFullRoPE(x, narrow_c, s, 8, 0.5f).GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  const XnnTensor bad_seq_c =
      Constant("bad_seq_cos", {1, 1, 2, 8}, std::vector<float>(16));
  EXPECT_THAT(ApplyPartialOrFullRoPE(x, bad_seq_c, s, 8, 0.5f).GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Error tensors propagate instead of being dereferenced.
  const XnnTensor error = TensorHandle(absl::InternalError("upstream"));
  EXPECT_THAT(ApplyPartialOrFullRoPE(error, c, s, 8, 0.5f).GetStatus(),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(ApplyPartialOrFullRoPE(x, c, error, 8, 0.5f).GetStatus(),
              StatusIs(absl::StatusCode::kInternal));

  GqaAttentionConfig config = {.num_attention_heads = 2,
                               .num_key_value_heads = 2,
                               .head_dim = 8,
                               .rope_proportion = std::nanf("")};
  const XnnTensor none = TensorHandle::Invalid();
  EXPECT_THAT(GqaAttention(AttentionInput(), none, none, none, none, none,
                           config, GqaAttentionWeights<XnnpackMixinTag>()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  config.rope_proportion = 1.25f;
  EXPECT_THAT(GqaAttention(AttentionInput(), none, none, none, none, none,
                           config, GqaAttentionWeights<XnnpackMixinTag>()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Inline Q prep (`q_norm`, `rope_cos`, and `rope_sin`) is ML Drift-only: the
// Tier-1 fallback returns an error instead of treating the raw `q` as prepared.
TEST(GqaSdpaGateTest, InlineQPrepIsUnimplementedOnTier1Fallback) {
  const XnnTensor q_raw = Constant("q_raw", {1, 1, 16}, std::vector<float>(16));
  const XnnTensor k = Constant("k", {1, 1, 1, 8}, std::vector<float>(8));
  const XnnTensor v = Constant("v", {1, 1, 1, 8}, std::vector<float>(8));
  const XnnTensor mask = Constant("mask", {1, 1, 1, 1}, {0.0f});
  const XnnTensor q_norm = Constant("q_norm", {8}, std::vector<float>(8, 1.0f));
  const XnnTensor cos = Constant("cos", {1, 1, 1, 8}, std::vector<float>(8));
  const XnnTensor sin = Constant("sin", {1, 1, 1, 8}, std::vector<float>(8));
  const XnnTensor none = TensorHandle::Invalid();
  EXPECT_THAT(GqaSdpaGate(q_raw, k, v, none, none, mask, none, /*batch=*/1,
                          /*seq_len=*/1, /*num_heads=*/2, /*num_kv_heads=*/1,
                          /*head_dim=*/8, /*scale=*/1.0f, /*sliding_window=*/0,
                          q_norm, cos, sin)
                  .GetStatus(),
              StatusIs(absl::StatusCode::kUnimplemented));
}

// `GqaAttention` with proportional RoPE (on its own and with a partial
// `rotary_dim`) matches full-table RoPE over the same proportional tables.
TEST(GqaAttentionTest, ProportionalRoPEThroughGqaAttentionMatchesFullTable) {
  constexpr int kHeads = 2;
  constexpr int kDim = 16;
  constexpr int kModel = kHeads * kDim;
  constexpr int kSeq = 3;
  const std::vector<float> q = SyntheticRandom(kModel * kModel, 31, 0.5f);
  const std::vector<float> k = SyntheticRandom(kModel * kModel, 32, 0.5f);
  const std::vector<float> v = SyntheticRandom(kModel * kModel, 33, 0.5f);
  const std::vector<float> o = SyntheticRandom(kModel * kModel, 34, 0.5f);
  const std::vector<float> x_data = SyntheticRandom(kSeq * kModel, 35, 1.0f);

  const auto run =
      [&](int rotary_dim, float table_proportion,
          float rope_proportion) -> absl::StatusOr<std::vector<float>> {
    std::vector<float> cos_data;
    std::vector<float> sin_data;
    RopeTables(/*start_pos=*/4, kSeq, rotary_dim, /*theta=*/10000.0f, cos_data,
               sin_data, table_proportion);
    const XnnTensor input = XnnTensor(TensorInit{
        .name = "x", .type = Type::kFP32, .shape = {1, kSeq, kModel}});
    GqaAttentionWeights<XnnpackMixinTag> weights;
    weights.q_proj = Constant("q_proj", {kModel, kModel}, q);
    weights.k_proj = Constant("k_proj", {kModel, kModel}, k);
    weights.v_proj = Constant("v_proj", {kModel, kModel}, v);
    weights.o_proj = Constant("o_proj", {kModel, kModel}, o);
    const XnnTensor none = TensorHandle::Invalid();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const GqaAttentionOutput<XnnpackMixinTag> attention,
        GqaAttention(
            input, Constant("mask", {1, 1, kSeq, kSeq}, CausalMask(kSeq, kSeq)),
            Constant("cos", {1, 1, kSeq, rotary_dim}, cos_data),
            Constant("sin", {1, 1, kSeq, rotary_dim}, sin_data), none, none,
            GqaAttentionConfig{.num_attention_heads = kHeads,
                               .num_key_value_heads = kHeads,
                               .head_dim = kDim,
                               .rotary_dim = rotary_dim,
                               .rope_proportion = rope_proportion},
            weights));
    LRT_TENSOR_ASSIGN_OR_RETURN(XnnpackRunner runner,
                                XnnpackRunner::Create({attention.output}));
    LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(input, x_data));
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
    LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> out,
                                runner.ReadOutputAs<float>(attention.output));
    return std::vector<float>(out.begin(), out.end());
  };

  for (const int rotary_dim : {kDim, kDim / 2}) {
    ASSERT_OK_AND_ASSIGN(const std::vector<float> ref,
                         run(rotary_dim, 0.25f, /*rope_proportion=*/1.0f));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> fast,
                         run(rotary_dim, 0.25f, /*rope_proportion=*/0.25f));
    EXPECT_THAT(fast, Pointwise(FloatNear(1e-5f), ref)) << rotary_dim;
  }
}

// `down(act(up(x)))` for `tokens` rows of `x`, computed directly.
std::vector<float> ManualMlp(absl::Span<const float> x,
                             absl::Span<const float> up,
                             absl::Span<const float> down, int hidden,
                             int intermediate, float (*activation)(float)) {
  const int tokens = static_cast<int>(x.size()) / hidden;
  std::vector<float> out(tokens * hidden);
  for (int t = 0; t < tokens; ++t) {
    std::vector<float> h(intermediate);
    for (int j = 0; j < intermediate; ++j) {
      for (int i = 0; i < hidden; ++i) {
        h[j] += up[j * hidden + i] * x[t * hidden + i];
      }
      h[j] = activation(h[j]);
    }
    for (int o = 0; o < hidden; ++o) {
      for (int j = 0; j < intermediate; ++j) {
        out[t * hidden + o] += down[o * intermediate + j] * h[j];
      }
    }
  }
  return out;
}

float SwishReference(float v) { return v / (1.0f + std::exp(-v)); }

float TanhGeluReference(float v) {
  constexpr float kSqrt2OverPi = 0.7978845608f;
  return 0.5f * v *
         (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
}

TEST(MlpTest, MatchesManualComputation) {
  constexpr int kTokens = 2;
  constexpr int kHiddenSize = 4;
  constexpr int kIntermediateSize = 6;
  const std::vector<float> x =
      SyntheticRandom(kTokens * kHiddenSize, /*seed=*/21, /*scale=*/4.0f);
  const std::vector<float> up =
      SyntheticRandom(kIntermediateSize * kHiddenSize, /*seed=*/22, 1.0f);
  const std::vector<float> down =
      SyntheticRandom(kHiddenSize * kIntermediateSize, /*seed=*/23, 1.0f);
  const XnnTensor input(TensorInit{.name = "mlp_input",
                                   .type = Type::kFP32,
                                   .shape = {1, kTokens, kHiddenSize}});
  const XnnTensor up_proj =
      Constant("up_proj", {kIntermediateSize, kHiddenSize}, up);
  const XnnTensor down_proj =
      Constant("down_proj", {kHiddenSize, kIntermediateSize}, down);
  const XnnTensor swish = Mlp(input, up_proj, down_proj);
  const XnnTensor gelu =
      Mlp(input, up_proj, down_proj, FFNActivation::kGeluApproximate);

  ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                       XnnpackRunner::Create({swish, gelu}));
  ASSERT_OK(runner.SetInput(input, x));
  ASSERT_OK(runner.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> swish_out,
                       runner.ReadOutputAs<float>(swish));
  EXPECT_THAT(std::vector<float>(swish_out.begin(), swish_out.end()),
              Pointwise(FloatNear(1e-5f),
                        ManualMlp(x, up, down, kHiddenSize, kIntermediateSize,
                                  &SwishReference)));
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> gelu_out,
                       runner.ReadOutputAs<float>(gelu));
  EXPECT_THAT(std::vector<float>(gelu_out.begin(), gelu_out.end()),
              Pointwise(FloatNear(1e-5f),
                        ManualMlp(x, up, down, kHiddenSize, kIntermediateSize,
                                  &TanhGeluReference)));
}

// `SwiGluMlpGateUp` falls back to Tier-1 ops off ML Drift for both the SwiGLU
// and the GeGLU activation: `act(x * gate^T) * (x * up^T)`.
TEST(PerLayerInputPrepTest, RejectsInvalidOrOverflowingDimensions) {
  const XnnTensor x = Constant("ple_x", {1, 1, 4}, std::vector<float>(4));
  const XnnTensor norm_w = Constant("ple_norm_w", {2}, std::vector<float>(2));
  const XnnTensor eps = Constant("ple_eps", {1}, {kNormEps});
  constexpr int kBig = 1 << 16;
  EXPECT_THAT(PerLayerInputPrep(x, x, norm_w, eps, /*batch=*/1, /*seq_len=*/1,
                                /*num_layers=*/2, /*ple_dim=*/2,
                                /*hidden_size=*/0, kNormEps)
                  .GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PerLayerInputPrep(x, x, norm_w, eps, /*batch=*/1, /*seq_len=*/1,
                                /*num_layers=*/kBig, /*ple_dim=*/kBig,
                                /*hidden_size=*/4, kNormEps)
                  .GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PerLayerInputPrep(x, x, norm_w, eps, /*batch=*/1,
                                /*seq_len=*/kBig, /*num_layers=*/kBig,
                                /*ple_dim=*/2, /*hidden_size=*/4, kNormEps)
                  .GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PleGateSliceMul(x, x, /*layer_idx=*/-1, /*ple_dim=*/2,
                              /*batch=*/1, /*seq_len=*/1)
                  .GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PleGateSliceMul(x, x, /*layer_idx=*/kBig, /*ple_dim=*/kBig,
                              /*batch=*/1, /*seq_len=*/1)
                  .GetStatus(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SwiGluMlpGateUpTest, TierOneFallbackMatchesManualSwiGluAndGeGlu) {
  constexpr int kTokens = 3;
  constexpr int kHiddenSize = 4;
  constexpr int kIntermediateSize = 8;
  const std::vector<float> x =
      SyntheticRandom(kTokens * kHiddenSize, /*seed=*/41, /*scale=*/4.0f);
  const std::vector<float> gate =
      SyntheticRandom(kIntermediateSize * kHiddenSize, /*seed=*/42, 1.0f);
  const std::vector<float> up =
      SyntheticRandom(kIntermediateSize * kHiddenSize, /*seed=*/43, 1.0f);
  const XnnTensor input(TensorInit{.name = "gate_up_input",
                                   .type = Type::kFP32,
                                   .shape = {1, kTokens, kHiddenSize}});
  const XnnTensor gate_proj =
      Constant("gate_proj", {kIntermediateSize, kHiddenSize}, gate);
  const XnnTensor up_proj =
      Constant("up_proj", {kIntermediateSize, kHiddenSize}, up);
  const XnnTensor swiglu = SwiGluMlpGateUp(input, gate_proj, up_proj);
  const XnnTensor geglu = SwiGluMlpGateUp(input, gate_proj, up_proj,
                                          FFNActivation::kGeluApproximate);
  const auto manual = [&](float (*act)(float)) {
    std::vector<float> out(kTokens * kIntermediateSize);
    for (int t = 0; t < kTokens; ++t) {
      for (int o = 0; o < kIntermediateSize; ++o) {
        float g = 0.0f;
        float u = 0.0f;
        for (int i = 0; i < kHiddenSize; ++i) {
          g += x[t * kHiddenSize + i] * gate[o * kHiddenSize + i];
          u += x[t * kHiddenSize + i] * up[o * kHiddenSize + i];
        }
        out[t * kIntermediateSize + o] = act(g) * u;
      }
    }
    return out;
  };

  ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                       XnnpackRunner::Create({swiglu, geglu}));
  ASSERT_OK(runner.SetInput(input, x));
  ASSERT_OK(runner.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> swiglu_out,
                       runner.ReadOutputAs<float>(swiglu));
  EXPECT_THAT(std::vector<float>(swiglu_out.begin(), swiglu_out.end()),
              Pointwise(FloatNear(1e-4f), manual(&SwishReference)));
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> geglu_out,
                       runner.ReadOutputAs<float>(geglu));
  EXPECT_THAT(std::vector<float>(geglu_out.begin(), geglu_out.end()),
              Pointwise(FloatNear(1e-4f), manual(&TanhGeluReference)));
}

// A [4, 4] INT8 weight filled with `value` with per-channel scales `scale`
// along `quantized_dimension`.
Tensor<> PerChannelInt8Weight(absl::string_view name, int8_t value, float scale,
                              int quantized_dimension) {
  return Tensor<>(
      TensorInit{.name = std::string(name),
                 .type = Type::kI8,
                 .shape = {4, 4},
                 .buffer = std::vector<int8_t>(16, value),
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::vector<float>(4, scale), std::vector<int64_t>{},
                     quantized_dimension)});
}

TEST(TryConcatConstantFcWeightsTest, ConcatenatesAlongOutputChannels) {
  const Tensor<> weights[] = {
      PerChannelInt8Weight("a", 1, 0.5f, /*quantized_dimension=*/0),
      PerChannelInt8Weight("b", 2, 0.25f, /*quantized_dimension=*/0)};
  const std::optional<Tensor<>> fused =
      TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
  ASSERT_TRUE(fused.has_value());
  EXPECT_EQ(fused->GetName(), "a+b");
  EXPECT_THAT(fused->GetShape(), ElementsAre(8, 4));
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info,
                       graph::GetInfo(fused->GetRaw()));
  ASSERT_NE(info.quantization, nullptr);
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& quantization,
      info.quantization->As<const PerChannelAffineQuantization>());
  EXPECT_THAT(quantization.scales,
              ElementsAre(0.5f, 0.5f, 0.5f, 0.5f, 0.25f, 0.25f, 0.25f, 0.25f));
  EXPECT_EQ(quantization.quantized_dimension, 0);
}

// Per-channel I8 `[4, 4]` weight with the integer or float zero points
// `zero_points`.
Tensor<> PerChannelInt8WeightWithZeroPoints(absl::string_view name,
                                            ZeroPoints zero_points) {
  return Tensor<>(
      TensorInit{.name = std::string(name),
                 .type = Type::kI8,
                 .shape = {4, 4},
                 .buffer = std::vector<int8_t>(16, 1),
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::vector<float>(4, 0.5f), std::move(zero_points),
                     /*quantized_dimension=*/0)});
}

TEST(TryConcatConstantFcWeightsTest, ExpandsFloatZeroPoints) {
  const Tensor<> weights[] = {
      PerChannelInt8WeightWithZeroPoints("a", ZeroPoints::Float({-0.5f})),
      PerChannelInt8WeightWithZeroPoints("b",
                                         ZeroPoints::Float({-1, -2, -3, -4}))};
  const std::optional<Tensor<>> fused =
      TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
  ASSERT_TRUE(fused.has_value());
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info,
                       graph::GetInfo(fused->GetRaw()));
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& quantization,
      info.quantization->As<const PerChannelAffineQuantization>());
  EXPECT_THAT(quantization.zero_points.Data<float>(),
              ::absl_testing::IsOkAndHolds(
                  ElementsAre(-0.5f, -0.5f, -0.5f, -0.5f, -1, -2, -3, -4)));
}

TEST(TryConcatConstantFcWeightsTest, RejectsMixedIntegerAndFloatZeroPoints) {
  // One weight has non-zero integer zero points, the other non-zero float
  // ones: no single zero-point vector represents both.
  const Tensor<> weights[] = {
      PerChannelInt8WeightWithZeroPoints("a", ZeroPoints::Int({3})),
      PerChannelInt8WeightWithZeroPoints("b", ZeroPoints::Float({-0.5f}))};
  EXPECT_FALSE(
      TryConcatConstantFcWeights(absl::MakeConstSpan(weights)).has_value());
}

TEST(TryConcatConstantFcWeightsTest, RejectsScalesAlongInputChannels) {
  // A square weight has as many scales per input channel as per output
  // channel, so only `quantized_dimension` tells the two apart.
  const Tensor<> weights[] = {
      PerChannelInt8Weight("a", 1, 0.5f, /*quantized_dimension=*/1),
      PerChannelInt8Weight("b", 2, 0.25f, /*quantized_dimension=*/1)};
  EXPECT_FALSE(
      TryConcatConstantFcWeights(absl::MakeConstSpan(weights)).has_value());
}

TEST(TryConcatConstantFcWeightsTest, RejectsBlocksAlongOutputChannels) {
  auto weight = [](absl::string_view name) {
    return Tensor<>(
        TensorInit{.name = std::string(name),
                   .type = Type::kI8,
                   .shape = {4, 4},
                   .buffer = std::vector<int8_t>(16, 1),
                   .quantization = std::make_shared<BlockwiseQuantization>(
                       std::vector<float>(4, 0.5f), std::vector<int64_t>{},
                       /*block_size=*/4, /*quantized_dimension=*/1)});
  };
  const Tensor<> weights[] = {weight("a"), weight("b")};
  EXPECT_FALSE(
      TryConcatConstantFcWeights(absl::MakeConstSpan(weights)).has_value());
}

TEST(SliceLeadingRowsConstantFcWeightTest, SlicesPerChannelRowsAndScales) {
  std::vector<int8_t> data(16);
  for (int i = 0; i < 16; ++i) data[i] = static_cast<int8_t>(i - 8);
  const Tensor<> weight(TensorInit{
      .name = "w",
      .type = Type::kI8,
      .shape = {4, 4},
      .buffer = data,
      .quantization = std::make_shared<PerChannelAffineQuantization>(
          std::vector<float>{0.5f, 0.25f, 2.0f, 4.0f}, ZeroPoints::Int({}),
          /*quantized_dimension=*/0)});
  const std::optional<Tensor<>> sliced =
      SliceLeadingRowsConstantFcWeight(weight, /*num_rows=*/2);
  ASSERT_TRUE(sliced.has_value());
  EXPECT_EQ(sliced->GetName(), "w#rows_2");
  EXPECT_THAT(sliced->GetShape(), ElementsAre(2, 4));
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info,
                       graph::GetInfo(sliced->GetRaw()));
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& quantization,
      info.quantization->As<const PerChannelAffineQuantization>());
  EXPECT_THAT(quantization.scales, ElementsAre(0.5f, 0.25f));
  LockedBufferSpan<const std::byte> lock = info.buffer->Lock();
  const absl::Span<const int8_t> values = lock.As<const int8_t>();
  EXPECT_THAT(std::vector<int8_t>(values.begin(), values.end()),
              ::testing::ElementsAreArray(data.data(), 8));

  // All rows return the weight itself.
  const std::optional<Tensor<>> all =
      SliceLeadingRowsConstantFcWeight(weight, /*num_rows=*/4);
  ASSERT_TRUE(all.has_value());
  EXPECT_EQ(all->GetRaw(), weight.GetRaw());
  // Out-of-range row counts.
  EXPECT_FALSE(SliceLeadingRowsConstantFcWeight(weight, 0).has_value());
  EXPECT_FALSE(SliceLeadingRowsConstantFcWeight(weight, 5).has_value());
}

TEST(SliceLeadingRowsConstantFcWeightTest, SlicesBlockwiseScales) {
  auto quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, std::vector<int64_t>{},
      /*block_size=*/4, /*quantized_dimension=*/0);
  quantization->SetPreSanitized(true);
  const Tensor<> weight(TensorInit{.name = "bw",
                                   .type = Type::kI8,
                                   .shape = {4, 8},
                                   .buffer = std::vector<int8_t>(32, 3),
                                   .quantization = quantization});
  const std::optional<Tensor<>> sliced =
      SliceLeadingRowsConstantFcWeight(weight, /*num_rows=*/3);
  ASSERT_TRUE(sliced.has_value());
  EXPECT_THAT(sliced->GetShape(), ElementsAre(3, 8));
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info,
                       graph::GetInfo(sliced->GetRaw()));
  ASSERT_OK_AND_ASSIGN(const BlockwiseQuantization& sliced_quantization,
                       info.quantization->As<const BlockwiseQuantization>());
  EXPECT_THAT(sliced_quantization.scales, ElementsAre(1, 2, 3, 4, 5, 6));
  EXPECT_EQ(sliced_quantization.block_size, 4);
  EXPECT_TRUE(sliced_quantization.IsPreSanitized());
}

TEST(SliceLeadingRowsConstantFcWeightTest, RejectsUnsupportedWeights) {
  // An odd number of packed INT4 elements can't be sliced on a byte boundary.
  const Tensor<> odd_i4(TensorInit{.name = "odd",
                                   .type = Type::kI4,
                                   .shape = {3, 3},
                                   .buffer = std::vector<int8_t>(5, 0)});
  EXPECT_FALSE(SliceLeadingRowsConstantFcWeight(odd_i4, 1).has_value());
  // Unsupported type.
  const Tensor<> i32(TensorInit{.name = "i32",
                                .type = Type::kI32,
                                .shape = {2, 2},
                                .buffer = std::vector<int32_t>(4, 0)});
  EXPECT_FALSE(SliceLeadingRowsConstantFcWeight(i32, 1).has_value());
  // Non-constant (bufferless) tensors.
  const Tensor<> input(
      TensorInit{.name = "input", .type = Type::kFP32, .shape = {4, 4}});
  EXPECT_FALSE(SliceLeadingRowsConstantFcWeight(input, 2).has_value());
}

TEST(SliceZeroPointsTest, HandlesFloatSymmetricBroadcastAndMismatch) {
  const std::optional<ZeroPoints> sliced_float =
      transformer_blocks_internal::SliceZeroPoints(
          ZeroPoints::Float({0.5f, -0.25f, 1.5f, -1.0f}), /*total=*/4,
          /*starts=*/{2, 0}, /*count=*/1);
  ASSERT_TRUE(sliced_float.has_value());
  EXPECT_THAT(sliced_float->Data<float>(),
              IsOkAndHolds(ElementsAre(1.5f, 0.5f)));

  const std::optional<ZeroPoints> symmetric =
      transformer_blocks_internal::SliceZeroPoints(ZeroPoints{}, /*total=*/4,
                                                   /*starts=*/{1}, /*count=*/2);
  ASSERT_TRUE(symmetric.has_value());
  EXPECT_TRUE(symmetric->IsSymmetric());

  const std::optional<ZeroPoints> broadcast_int =
      transformer_blocks_internal::SliceZeroPoints(ZeroPoints::Int({7}),
                                                   /*total=*/4,
                                                   /*starts=*/{0, 2},
                                                   /*count=*/2);
  ASSERT_TRUE(broadcast_int.has_value());
  EXPECT_EQ(*broadcast_int, ZeroPoints::Int({7}));

  const std::optional<ZeroPoints> broadcast_float =
      transformer_blocks_internal::SliceZeroPoints(
          ZeroPoints::Float({-0.5f}), /*total=*/4, /*starts=*/{0, 2},
          /*count=*/1);
  ASSERT_TRUE(broadcast_float.has_value());
  EXPECT_EQ(*broadcast_float, ZeroPoints::Float({-0.5f}));

  EXPECT_FALSE(transformer_blocks_internal::SliceZeroPoints(
                   ZeroPoints::Int({1, 2}), /*total=*/4,
                   /*starts=*/{0}, /*count=*/2)
                   .has_value());
  EXPECT_FALSE(transformer_blocks_internal::SliceZeroPoints(
                   ZeroPoints::Int({1, 2, 3, 4}), /*total=*/4,
                   /*starts=*/{3}, /*count=*/2)
                   .has_value());
}

TEST(RowShardedFullyConnectedTest, MatchesSingleFullyConnectedOnXnnpack) {
  using XTensor = Tensor<XnnpackMixinTag>;
  constexpr int kRows = 1000;
  constexpr int kCols = 16;
  std::vector<int8_t> raw(static_cast<size_t>(kRows) * kCols);
  std::vector<float> scales(kRows);
  std::vector<int64_t> zps(kRows);
  for (int r = 0; r < kRows; ++r) {
    scales[r] = 0.01f + 0.001f * (r % 7);
    zps[r] = (r % 3) - 1;
    for (int c = 0; c < kCols; ++c) {
      raw[static_cast<size_t>(r) * kCols + c] =
          static_cast<int8_t>(((r * 31 + c * 17) % 255) - 127);
    }
  }
  std::shared_ptr<OwningCpuBuffer> buf = OwningCpuBuffer::Copy<Type::kI8>(raw);
  auto quant = std::make_shared<PerChannelAffineQuantization>(
      scales, ZeroPoints::Int(zps), /*quantized_dimension=*/0);
  const TensorInit weight_init{.name = "w",
                               .type = Type::kI8,
                               .shape = {kRows, kCols},
                               .buffer = buf,
                               .quantization = quant};

  // Metadata of the zero-copy row blocks.
  const XTensor weight(weight_init);
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info,
                       graph::GetInfo(weight.GetRaw()));
  const std::vector<TensorInit> shards =
      transformer_blocks_internal::SplitConstantFcWeightRows(
          info, /*num_shards=*/4, /*row_alignment=*/64);
  ASSERT_EQ(shards.size(), 4);
  EXPECT_THAT(shards[0].shape, ElementsAre(256, kCols));
  EXPECT_THAT(shards[3].shape, ElementsAre(kRows - 3 * 256, kCols));
  EXPECT_EQ(shards[1].name, "w#rowblock1");
  LockedBufferSpan<const std::byte> shard1 =
      std::get<std::shared_ptr<Buffer>>(shards[1].buffer)->Lock();
  EXPECT_EQ(shard1.size(), 256u * kCols);
  EXPECT_EQ(std::memcmp(shard1.data(), raw.data() + 256 * kCols, shard1.size()),
            0);
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& q1,
      shards[1].quantization->As<const PerChannelAffineQuantization>());
  EXPECT_EQ(q1.scales.front(), scales[256]);
  EXPECT_THAT(q1.zero_points.Data<int64_t>(),
              IsOkAndHolds(::testing::SizeIs(256)));

  // Non-multiple row counts must never exceed `num_shards` (e.g. 2049 rows
  // with 8 shards and alignment 256 -> ceil(2049/8)=257 -> aligned=512 -> 5
  // shards, not 9).
  {
    constexpr int kEdgeRows = 2049;
    std::vector<int8_t> edge_raw(kEdgeRows * kCols, 1);
    const TensorInit edge_init{
        .name = "w_edge",
        .type = Type::kI8,
        .shape = {kEdgeRows, kCols},
        .buffer = OwningCpuBuffer::Copy<Type::kI8>(edge_raw)};
    const XTensor edge_weight(edge_init);
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& edge_info,
                         graph::GetInfo(edge_weight.GetRaw()));
    const std::vector<TensorInit> edge_shards =
        transformer_blocks_internal::SplitConstantFcWeightRows(
            edge_info, /*num_shards=*/8, /*row_alignment=*/256);
    EXPECT_LE(edge_shards.size(), 8);
    EXPECT_EQ(edge_shards.size(), 5);
  }

  // Bufferless weights aren't split.
  graph::TensorInformation no_buffer = info;
  no_buffer.buffer = nullptr;
  EXPECT_TRUE(transformer_blocks_internal::SplitConstantFcWeightRows(
                  no_buffer, 4, 64)
                  .empty());

  const auto run = [&](int num_shards) -> std::vector<float> {
    XTensor x({.name = "x", .type = Type::kFP32, .shape = {1, 2, kCols}});
    XTensor y = RowShardedFullyConnected(x, XTensor(weight_init), num_shards,
                                         /*row_alignment=*/64);
    ABSL_CHECK_OK(y.GetStatus());
    absl::StatusOr<XnnpackRunner> runner = XnnpackRunner::Create({y});
    ABSL_CHECK_OK(runner.status());
    std::vector<float> input(2 * kCols);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = 0.1f * static_cast<float>(static_cast<int>(i % 9) - 4);
    }
    ABSL_CHECK_OK(runner->SetInput(x, input));
    ABSL_CHECK_OK(runner->Run());
    absl::StatusOr<LockedBufferSpan<const float>> out =
        runner->ReadOutputAs<float>(y);
    ABSL_CHECK_OK(out.status());
    return std::vector<float>(out->begin(), out->end());
  };
  const std::vector<float> expected = run(1);
  ASSERT_EQ(expected.size(), 2u * kRows);
  EXPECT_THAT(run(4), Pointwise(FloatNear(1e-5f), expected));
  // More blocks than XNNPACK concatenates per node (tree concatenation).
  EXPECT_THAT(run(15), Pointwise(FloatNear(1e-5f), expected));
}

TEST(TryConcatConstantFcWeightsTest, MixesSymmetricAndAsymmetricZeroPoints) {
  auto make_pc_i8 = [](absl::string_view name, ZeroPoints zps) {
    return Tensor<>(TensorInit{
        .name = std::string(name),
        .type = Type::kI8,
        .shape = {4, 4},
        .buffer = std::vector<int8_t>(16, 1),
        .quantization = std::make_shared<PerChannelAffineQuantization>(
            std::vector<float>(4, 0.5f), std::move(zps),
            /*quantized_dimension=*/0)});
  };

  const Tensor<> mixed_sym_asym[] = {
      make_pc_i8("sym", ZeroPoints{}),
      make_pc_i8("asym", ZeroPoints::Int({2, -1, 3, 0}))};
  const std::optional<Tensor<>> fused =
      TryConcatConstantFcWeights(absl::MakeConstSpan(mixed_sym_asym));
  ASSERT_TRUE(fused.has_value());
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info,
                       graph::GetInfo(fused->GetRaw()));
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& pcq,
      info.quantization->As<const PerChannelAffineQuantization>());
  EXPECT_THAT(pcq.zero_points.Data<int64_t>(),
              IsOkAndHolds(ElementsAre(0, 0, 0, 0, 2, -1, 3, 0)));

  const Tensor<> mixed_sym_float[] = {
      make_pc_i8("sym", ZeroPoints{}),
      make_pc_i8("frac", ZeroPoints::Float({-0.5f}))};
  const std::optional<Tensor<>> fused_float =
      TryConcatConstantFcWeights(absl::MakeConstSpan(mixed_sym_float));
  ASSERT_TRUE(fused_float.has_value());
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& float_info,
                       graph::GetInfo(fused_float->GetRaw()));
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& float_pcq,
      float_info.quantization->As<const PerChannelAffineQuantization>());
  EXPECT_THAT(float_pcq.zero_points.Data<float>(),
              ::absl_testing::IsOkAndHolds(ElementsAre(
                  0.0f, 0.0f, 0.0f, 0.0f, -0.5f, -0.5f, -0.5f, -0.5f)));
}

TEST(TransformerBlocksTest,
     UncachedInitialPrefillBucketMatchesPrefillAndAppendNextToken) {
  using Runtime = TextDecoderRuntime<BlocksTestTraits>;
  const BlocksTestConfig config;
  auto backend = std::make_unique<XnnpackRuntimeBackend<BlocksTestTraits>>(
      XnnpackBackendOptions{.num_threads = 1});
  const std::vector<int> buckets = {256, 4};
  ASSERT_OK_AND_ASSIGN(
      auto runtime,
      Runtime::CreateSynthetic(config,
                               {.max_seq_len = 320, .prefill_buckets = buckets},
                               std::move(backend)));

  std::vector<int> prompt(260);
  for (size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<int>(i % config.vocab_size);
  }
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       runtime->Prefill(prompt));
  const auto last_ref_logits =
      absl::MakeConstSpan(ref_logits).last(config.vocab_size);

  // `Append` from `position == 0` with `prefill_buckets = {256, 4}` uses the
  // uncached (`cache_len = 0`) initial pass for the 256-token chunk, followed
  // by the cached (`cache_len = 320 - 4`) pass for the remaining 4 tokens.
  ASSERT_OK(runtime->Warmup());
  ASSERT_OK(runtime->Truncate(0));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> append_logits,
                       runtime->Append(prompt));
  EXPECT_EQ(runtime->position(), 260);
  EXPECT_THAT(append_logits, Pointwise(FloatNear(1e-5f), last_ref_logits));

  // `AppendNextToken` on an exact 256-token initial bucket returns the same
  // greedy argmax token as `Prefill` while advancing `position()` to 256.
  const auto prompt_256 = absl::MakeConstSpan(prompt).first(256);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_256_logits,
                       runtime->Prefill(prompt_256));
  const auto last_ref_256 =
      absl::MakeConstSpan(ref_256_logits).last(config.vocab_size);
  int expected_argmax = 0;
  for (int i = 1; i < config.vocab_size; ++i) {
    if (last_ref_256[i] > last_ref_256[expected_argmax]) {
      expected_argmax = i;
    }
  }
  ASSERT_OK(runtime->Truncate(0));
  ASSERT_OK_AND_ASSIGN(const int next_token,
                       runtime->AppendNextToken(prompt_256));
  EXPECT_EQ(next_token, expected_argmax);
  EXPECT_EQ(runtime->position(), 256);
}

struct CompositeOpsTestTraits : BlocksTestTraits {
  static constexpr int kConvKernel = 4;

  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = c.rotary_dim;
    layout.rope_theta = c.rope_theta;
    layout.layers = {
        LayerStateSpec::Conv({kConvKernel - 1, c.hidden_size}),
        LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim),
    };
    return layout;
  }

  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map;
    const int q_dim = c.num_heads * c.head_dim;
    const int kv_dim = c.num_kv_heads * c.head_dim;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    map.Add("l0.conv1d", {1, 1, kConvKernel, c.hidden_size});
    map.Add("l0.q", {2 * q_dim, c.hidden_size});
    map.Add("l0.k", {kv_dim, c.hidden_size});
    map.Add("l0.v", {kv_dim, c.hidden_size});
    map.Add("l0.o", {c.hidden_size, q_dim});
    map.Add("l0.q_norm", {c.head_dim});
    map.Add("l0.k_norm", {c.head_dim});
    map.Add("l0.gate", {c.intermediate_size, c.hidden_size});
    map.Add("l0.up", {c.intermediate_size, c.hidden_size});
    map.Add("l0.down", {c.hidden_size, c.intermediate_size});
    return map;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(c), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> conv_w,
                                      weights.Get("l0.conv1d"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> q_proj, weights.Get("l0.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> k_proj, weights.Get("l0.k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> v_proj, weights.Get("l0.v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> o_proj, weights.Get("l0.o"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> q_norm,
                                      weights.Get("l0.q_norm"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> k_norm,
                                      weights.Get("l0.k_norm"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> g0, weights.Get("l0.gate"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> u0, weights.Get("l0.up"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> d0, weights.Get("l0.down"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));

          Tensor<Tag> eps(
              {.type = Type::kFP32, .shape = {1}, .buffer = c.norm_eps});
          Tensor<Tag> x = in.embedded_input;
          const Tensor<Tag> conv_state_in0 =
              !in.conv_states.empty() ? in.conv_states[0]
                                      : Tensor<Tag>(TensorHandle::Invalid());
          auto [conv_y, conv_state_out0] =
              CausalConv1dSiLU(x, conv_state_in0, conv_w, /*batch=*/1, seq_len,
                               c.hidden_size, kConvKernel);
          x = Add(x, conv_y);

          Tensor<Tag> q_raw = FullyConnected(x, q_proj);
          Tensor<Tag> k_raw = FullyConnected(x, k_proj);
          Tensor<Tag> v_raw = FullyConnected(x, v_proj);
          GqaQkvPrepResult<Tag> qkv = GqaQkvPrep(
              q_raw, k_raw, v_raw, q_norm, k_norm, in.rope_cos, in.rope_sin,
              eps, /*batch=*/1, seq_len, c.num_heads, c.num_kv_heads,
              c.head_dim, c.rotary_dim, /*gated_q_proj=*/true, c.norm_eps);
          const Tensor<Tag> k_cache1 =
              in.key_caches.size() > 1 ? in.key_caches[1]
                                       : Tensor<Tag>(TensorHandle::Invalid());
          const Tensor<Tag> v_cache1 =
              in.value_caches.size() > 1 ? in.value_caches[1]
                                         : Tensor<Tag>(TensorHandle::Invalid());
          Tensor<Tag> attn_gated = GqaSdpaGate(
              qkv.q, qkv.k, qkv.v, k_cache1, v_cache1, in.attention_mask,
              qkv.gate, /*batch=*/1, seq_len, c.num_heads, c.num_kv_heads,
              c.head_dim, 1.0f / std::sqrt(static_cast<float>(c.head_dim)));
          x = Add(x, FullyConnected(attn_gated, o_proj));
          x = Add(x, FullyConnected(SwiGluMlpGateUp(x, g0, u0), d0));

          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(x, embed);
          out.key_caches = {TensorHandle::Invalid(), qkv.k};
          out.value_caches = {TensorHandle::Invalid(), qkv.v};
          out.conv_states = {conv_state_out0, TensorHandle::Invalid()};
          out.recurrent_states = {TensorHandle::Invalid(),
                                  TensorHandle::Invalid()};
          return out;
        });
  }
};

struct DecomposedOpsTestTraits : CompositeOpsTestTraits {
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(c), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          Tensor<Tag> eps(
              {.type = Type::kFP32, .shape = {1}, .buffer = c.norm_eps});
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> conv_w,
                                      weights.Get("l0.conv1d"));
          GqaAttentionWeights<Tag> w0;
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.q_proj, weights.Get("l0.q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.k_proj, weights.Get("l0.k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.v_proj, weights.Get("l0.v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.o_proj, weights.Get("l0.o"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.q_norm, weights.Get("l0.q_norm"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w0.k_norm, weights.Get("l0.k_norm"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> g0, weights.Get("l0.gate"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> u0, weights.Get("l0.up"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> d0, weights.Get("l0.down"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));

          Tensor<Tag> x = in.embedded_input;
          const int state_len = kConvKernel - 1;
          Tensor<Tag> conv_state =
              !in.conv_states.empty() && in.conv_states[0].GetStatus().ok()
                  ? in.conv_states[0]
                  : Tensor<Tag>({.type = Type::kFP32,
                                 .shape = {1, state_len, c.hidden_size},
                                 .buffer = std::vector<float>(
                                     state_len * c.hidden_size, 0.0f)});
          Tensor<Tag> conv_in = Concatenation({conv_state, x}, /*axis=*/1);
          Tensor<Tag> conv_state_out0 =
              Slice(conv_in, {0, seq_len, 0}, {1, state_len, c.hidden_size});
          Tensor<Tag> conv_out = DepthwiseConv2D(
              Reshape(conv_in, {1, 1, seq_len + state_len, c.hidden_size}),
              conv_w, /*stride_h=*/1, /*stride_w=*/1, kPaddingValid);
          x = Add(x, Swish(Reshape(conv_out, {1, seq_len, c.hidden_size})));

          const Tensor<Tag> k_cache1 =
              in.key_caches.size() > 1 ? in.key_caches[1]
                                       : Tensor<Tag>(TensorHandle::Invalid());
          const Tensor<Tag> v_cache1 =
              in.value_caches.size() > 1 ? in.value_caches[1]
                                         : Tensor<Tag>(TensorHandle::Invalid());
          LRT_TENSOR_ASSIGN_OR_RETURN(
              GqaAttentionOutput<Tag> attn0,
              GqaAttention(x, in.attention_mask, in.rope_cos, in.rope_sin,
                           k_cache1, v_cache1,
                           GqaAttentionConfig{
                               .num_attention_heads = c.num_heads,
                               .num_key_value_heads = c.num_kv_heads,
                               .head_dim = c.head_dim,
                               .rotary_dim = c.rotary_dim,
                               .rms_norm_eps = c.norm_eps,
                               .gated_q_proj = true,
                           },
                           w0, eps));
          x = Add(x, attn0.output);
          x = Add(x, GatedMlp(x, g0, u0, d0, FFNActivation::kSwish));

          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(x, embed);
          out.key_caches = {TensorHandle::Invalid(), attn0.key};
          out.value_caches = {TensorHandle::Invalid(), attn0.value};
          out.conv_states = {conv_state_out0, TensorHandle::Invalid()};
          out.recurrent_states = {TensorHandle::Invalid(),
                                  TensorHandle::Invalid()};
          return out;
        });
  }
};

TEST(TransformerBlocksTest,
     CompositeOpsMatchDecomposedGqaAttentionAndGatedMlp) {
  const BlocksTestConfig config;
  const int vocab = config.vocab_size;
  ASSERT_OK_AND_ASSIGN(
      auto composite_rt,
      TextDecoderRuntime<CompositeOpsTestTraits>::CreateSynthetic(
          config, {.max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend<CompositeOpsTestTraits>>(
              XnnpackBackendOptions{.num_threads = 1})));
  ASSERT_OK_AND_ASSIGN(
      auto decomposed_rt,
      TextDecoderRuntime<DecomposedOpsTestTraits>::CreateSynthetic(
          config, {.max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend<DecomposedOpsTestTraits>>(
              XnnpackBackendOptions{.num_threads = 1})));

  const std::vector<int> tokens = {1, 3, 2, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> composite_prefill,
                       composite_rt->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decomposed_prefill,
                       decomposed_rt->Prefill(tokens));
  EXPECT_THAT(composite_prefill,
              Pointwise(FloatNear(1e-5f), decomposed_prefill));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> composite_decode,
                       composite_rt->Decode(4));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decomposed_decode,
                       decomposed_rt->Decode(4));
  EXPECT_THAT(composite_decode, Pointwise(FloatNear(1e-5f), decomposed_decode));

  // Verify prefill(3) + decode(1) == prefill(4) across both the
  // CausalConv1dSiLU state and the GqaAttention KV cache.
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> prefix_logits,
      composite_rt->Prefill(absl::MakeConstSpan(tokens).first(3)));
  (void)prefix_logits;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> step4_logits,
                       composite_rt->Decode(tokens.back()));
  EXPECT_THAT(step4_logits,
              Pointwise(FloatNear(1e-5f),
                        absl::MakeConstSpan(composite_prefill).last(vocab)));
}

TensorHandle FcWeight(absl::string_view name, int rows, int cols,
                      float offset) {
  std::vector<float> values(static_cast<size_t>(rows) * cols);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = offset + 0.01f * static_cast<float>(i % 13);
  }
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kFP32,
                                 .shape = {rows, cols},
                                 .buffer = std::move(values)});
}

std::vector<std::byte> BufferBytes(const TensorHandle& tensor) {
  auto info = graph::GetInfo(tensor.GetRaw());
  ABSL_CHECK_OK(info.status());
  LockedBufferSpan<const std::byte> lock = info->buffer->Lock();
  return std::vector<std::byte>(lock.data(), lock.data() + lock.size());
}

TEST(TransformerBlocksTest, TryConcatConstantFcWeightsPadsOutputChannels) {
  constexpr int kInDim = 32;
  const Tensor<> fp32[] = {Tensor<>(FcWeight("a", 8, kInDim, 0.5f)),
                           Tensor<>(FcWeight("b", 4, kInDim, -0.5f))};

  // 12 rows padded to 16: the weights, then zero rows.
  std::optional<Tensor<>> padded =
      TryConcatConstantFcWeights(absl::MakeConstSpan(fp32),
                                 /*out_dim_multiple=*/16);
  ASSERT_TRUE(padded.has_value());
  EXPECT_EQ(padded->GetShape(), (Shape{16, kInDim}));
  EXPECT_EQ(padded->GetName(), "a+b+zeros4");
  const std::vector<std::byte> a_bytes = BufferBytes(fp32[0]);
  const std::vector<std::byte> b_bytes = BufferBytes(fp32[1]);
  std::vector<std::byte> expected = a_bytes;
  expected.insert(expected.end(), b_bytes.begin(), b_bytes.end());
  expected.resize(16 * kInDim * sizeof(float), std::byte{0});
  EXPECT_EQ(BufferBytes(*padded), expected);

  // Already a multiple: no padding.
  std::optional<Tensor<>> unpadded =
      TryConcatConstantFcWeights(absl::MakeConstSpan(fp32),
                                 /*out_dim_multiple=*/4);
  ASSERT_TRUE(unpadded.has_value());
  EXPECT_EQ(unpadded->GetShape(), (Shape{12, kInDim}));
  EXPECT_EQ(unpadded->GetName(), "a+b");

  // Default out_dim_multiple = 1 leaves the already 4-aligned sum unpadded,
  // while non-positive or non-4-aligned multiples (> 1) are rejected.
  std::optional<Tensor<>> default_multiple =
      TryConcatConstantFcWeights(absl::MakeConstSpan(fp32));
  ASSERT_TRUE(default_multiple.has_value());
  EXPECT_EQ(default_multiple->GetShape(), (Shape{12, kInDim}));
  EXPECT_FALSE(TryConcatConstantFcWeights(absl::MakeConstSpan(fp32),
                                          /*out_dim_multiple=*/0)
                   .has_value());
  EXPECT_FALSE(TryConcatConstantFcWeights(absl::MakeConstSpan(fp32),
                                          /*out_dim_multiple=*/2)
                   .has_value());
  EXPECT_FALSE(TryConcatConstantFcWeights(absl::MakeConstSpan(fp32),
                                          /*out_dim_multiple=*/6)
                   .has_value());

  // Q4_0 (block-32 INT4): zero nibbles and unit block scales for the padding.
  ASSERT_OK_AND_ASSIGN(TensorHandle a_q4, QuantizeTensorToQ4_0("a", fp32[0]));
  ASSERT_OK_AND_ASSIGN(TensorHandle b_q4, QuantizeTensorToQ4_0("b", fp32[1]));
  const Tensor<> q4[] = {Tensor<>(a_q4), Tensor<>(b_q4)};
  std::optional<Tensor<>> padded_q4 =
      TryConcatConstantFcWeights(absl::MakeConstSpan(q4),
                                 /*out_dim_multiple=*/16);
  ASSERT_TRUE(padded_q4.has_value());
  EXPECT_EQ(padded_q4->GetShape(), (Shape{16, kInDim}));
  const std::vector<std::byte> q4_bytes = BufferBytes(*padded_q4);
  ASSERT_EQ(q4_bytes.size(), 16 * kInDim / 2);
  for (size_t i = 12 * kInDim / 2; i < q4_bytes.size(); ++i) {
    EXPECT_EQ(q4_bytes[i], std::byte{0}) << i;
  }
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& quantization,
      padded_q4->GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_EQ(quantization.scales.size(), 16u);
  for (int row = 12; row < 16; ++row) {
    EXPECT_EQ(quantization.scales[row], 1.0f) << row;
  }
}

class CountingLazyBlockwiseBuffer final : public Buffer {
 public:
  CountingLazyBlockwiseBuffer(std::vector<std::byte> raw_tag,
                              std::vector<std::byte> unpacked_bytes,
                              std::vector<float> scales,
                              std::vector<float> float_zps)
      : raw_tag_(std::move(raw_tag)),
        unpacked_bytes_(std::move(unpacked_bytes)),
        scales_(std::move(scales)),
        float_zps_(std::move(float_zps)) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<CountingLazyBlockwiseBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override {
    return unpacked_bytes_.size();
  }

  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }

  bool SupportsConcatMemoization() const override { return true; }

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

  int lock_count() const { return lock_count_.load(std::memory_order_relaxed); }
  int direct_unpack_count() const {
    return direct_unpack_count_.load(std::memory_order_relaxed);
  }

  const std::vector<std::byte>& unpacked_bytes() const {
    return unpacked_bytes_;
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

struct LazyWeightPair {
  Tensor<> lazy_tensor;
  Tensor<> eager_tensor;
  std::shared_ptr<CountingLazyBlockwiseBuffer> lazy_buf;
};

LazyWeightPair MakeAffineLazyI4Weight(absl::string_view name, int rows,
                                      int cols, uint8_t seed_tag,
                                      float zp_bias) {
  constexpr int kBlockSize = 32;
  const int blocks = rows * (cols / kBlockSize);
  auto eager_buf = OwningCpuBuffer::Allocate<Type::kI4>(rows * cols);
  int4_t* packed = eager_buf->Span<int4_t>().data();
  for (int i = 0; i < (rows * cols) / 2; ++i) {
    packed[i].a = static_cast<int8_t>(((i + seed_tag) % 15) - 7);
    packed[i].b = static_cast<int8_t>(((i * 3 + seed_tag) % 15) - 7);
  }
  std::vector<std::byte> unpacked_bytes(eager_buf->data(),
                                        eager_buf->data() + eager_buf->size());
  std::vector<float> scales(blocks);
  std::vector<float> float_zps(blocks);
  for (int b = 0; b < blocks; ++b) {
    scales[b] = 0.025f * static_cast<float>((b % 5) + 1);
    float_zps[b] = zp_bias + ((b % 2 == 0) ? -1.25f : 0.75f);
  }
  std::vector<std::byte> raw_tag = {static_cast<std::byte>(seed_tag),
                                    static_cast<std::byte>(rows),
                                    static_cast<std::byte>(cols)};
  auto lazy_buf = std::make_shared<CountingLazyBlockwiseBuffer>(
      std::move(raw_tag), unpacked_bytes, scales, float_zps);
  std::weak_ptr<CountingLazyBlockwiseBuffer> weak_buf = lazy_buf;
  auto lazy_bq = BlockwiseQuantization::CreateLazily(
      kBlockSize, /*quantized_dimension=*/0, static_cast<size_t>(blocks),
      [weak_buf]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
        if (auto buf = weak_buf.lock()) {
          (void)buf->Lock();
          return {.scales = buf->scales(),
                  .float_zero_points = buf->float_zps()};
        }
        return {};
      },
      BlockwiseQuantization::LazyOptions{
          .zero_points =
              BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat,
          .pre_sanitized = true,
      });
  auto eager_bq = std::make_shared<BlockwiseQuantization>(
      scales, ZeroPoints::Float(float_zps), kBlockSize,
      /*quantized_dimension=*/0);
  eager_bq->SetPreSanitized(true);

  return LazyWeightPair{
      .lazy_tensor = Tensor<>(TensorHandle({.name = std::string(name),
                                            .type = Type::kI4,
                                            .shape = {rows, cols},
                                            .buffer = lazy_buf,
                                            .quantization = lazy_bq})),
      .eager_tensor =
          Tensor<>(TensorHandle({.name = absl::StrCat(name, "_eager"),
                                 .type = Type::kI4,
                                 .shape = {rows, cols},
                                 .buffer = std::move(eager_buf),
                                 .quantization = std::move(eager_bq)})),
      .lazy_buf = std::move(lazy_buf),
  };
}

uint64_t HashBufferDeterministic(const Buffer& buf) {
  uint64_t state = 14695981039346656037ULL;
  buf.HashDeterministicContent(
      +[](uint64_t* s, const std::byte* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
          *s ^= static_cast<uint64_t>(data[i]);
          *s *= 1099511628211ULL;
        }
      },
      &state);
  return state;
}

TEST(TransformerBlocksTest,
     LazyBlockwiseConcatDefersMaterializationAndMemoizesAcrossCalls) {
  constexpr int kInDim = 32;
  LazyWeightPair part_a = MakeAffineLazyI4Weight("a_lazy", /*rows=*/8, kInDim,
                                                 /*seed_tag=*/11, -0.5f);
  LazyWeightPair part_b = MakeAffineLazyI4Weight("b_lazy", /*rows=*/4, kInDim,
                                                 /*seed_tag=*/29, +0.5f);
  const Tensor<> lazy_parts[] = {part_a.lazy_tensor, part_b.lazy_tensor};
  const Tensor<> eager_parts[] = {part_a.eager_tensor, part_b.eager_tensor};

  std::optional<Tensor<>> fused_lazy_1 = TryConcatConstantFcWeights(
      absl::MakeConstSpan(lazy_parts), /*out_dim_multiple=*/16);
  ASSERT_TRUE(fused_lazy_1.has_value());
  EXPECT_EQ(fused_lazy_1->GetShape(), (Shape{16, kInDim}));
  EXPECT_EQ(fused_lazy_1->GetName(), "a_lazy+b_lazy+zeros4");

  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info_1,
                       graph::GetInfo(fused_lazy_1->GetRaw()));
  ASSERT_NE(info_1.buffer, nullptr);
  ASSERT_NE(info_1.quantization, nullptr);
  EXPECT_FALSE(info_1.buffer->IsMaterialized());
  EXPECT_TRUE(info_1.buffer->HasDeterministicRawHash());
  ASSERT_OK_AND_ASSIGN(const BlockwiseQuantization& fused_bq_1,
                       info_1.quantization->As<const BlockwiseQuantization>());
  EXPECT_FALSE(fused_bq_1.IsMaterialized());
  EXPECT_EQ(fused_bq_1.NumBlocks(), 16u);
  EXPECT_TRUE(fused_bq_1.MayHaveFloatZeroPoints());
  EXPECT_EQ(part_a.lazy_buf->lock_count(), 0);
  EXPECT_EQ(part_a.lazy_buf->direct_unpack_count(), 0);
  EXPECT_EQ(part_b.lazy_buf->lock_count(), 0);
  EXPECT_EQ(part_b.lazy_buf->direct_unpack_count(), 0);

  const uint64_t hash_before_materialize =
      HashBufferDeterministic(*info_1.buffer);

  // Repeat fusion on the same parts: memoizes and reuses exact Buffer &
  // BlockwiseQuantization pointers without unpacking.
  std::optional<Tensor<>> fused_lazy_2 = TryConcatConstantFcWeights(
      absl::MakeConstSpan(lazy_parts), /*out_dim_multiple=*/16);
  ASSERT_TRUE(fused_lazy_2.has_value());
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info_2,
                       graph::GetInfo(fused_lazy_2->GetRaw()));
  EXPECT_EQ(info_2.buffer.get(), info_1.buffer.get());
  EXPECT_EQ(info_2.quantization.get(), info_1.quantization.get());
  EXPECT_FALSE(info_2.buffer->IsMaterialized());

  // Materialize fused buffer: unpacks directly via `TryUnpackQuantizedInto`
  // without calling `Lock()` on the parts, and matches eager fusion + padding.
  const std::vector<std::byte> lazy_bytes = BufferBytes(*fused_lazy_1);
  EXPECT_TRUE(info_1.buffer->IsMaterialized());
  EXPECT_TRUE(fused_bq_1.IsMaterialized());
  EXPECT_EQ(HashBufferDeterministic(*info_1.buffer), hash_before_materialize);
  EXPECT_EQ(part_a.lazy_buf->direct_unpack_count(), 1);
  EXPECT_EQ(part_b.lazy_buf->direct_unpack_count(), 1);
  EXPECT_EQ(part_a.lazy_buf->lock_count(), 0);
  EXPECT_EQ(part_b.lazy_buf->lock_count(), 0);
  EXPECT_FALSE(part_a.lazy_buf->IsMaterialized());
  EXPECT_FALSE(part_b.lazy_buf->IsMaterialized());

  std::optional<Tensor<>> fused_eager = TryConcatConstantFcWeights(
      absl::MakeConstSpan(eager_parts), /*out_dim_multiple=*/16);
  ASSERT_TRUE(fused_eager.has_value());
  EXPECT_EQ(lazy_bytes, BufferBytes(*fused_eager));
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& eager_bq,
      fused_eager->GetQuantization()->As<const BlockwiseQuantization>());
  EXPECT_EQ(fused_bq_1.scales, eager_bq.scales);
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& fused_fzps,
                       fused_bq_1.zero_points.Data<float>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& eager_fzps,
                       eager_bq.zero_points.Data<float>());
  EXPECT_EQ(fused_fzps, eager_fzps);
  for (int row = 12; row < 16; ++row) {
    EXPECT_EQ(fused_bq_1.scales[row], 1.0f) << "row=" << row;
    EXPECT_EQ(fused_fzps[row], 0.0f) << "row=" << row;
  }

  // Releasing materialized data drops both the fused buffer and quantization,
  // and subsequent re-materialization reproduces identical bytes and scales.
  info_1.buffer->ReleaseMaterializedData();
  EXPECT_FALSE(info_1.buffer->IsMaterialized());
  EXPECT_FALSE(fused_bq_1.IsMaterialized());
  EXPECT_EQ(BufferBytes(*fused_lazy_1), lazy_bytes);
  EXPECT_TRUE(info_1.buffer->IsMaterialized());
  EXPECT_TRUE(fused_bq_1.IsMaterialized());
  EXPECT_EQ(fused_bq_1.scales, eager_bq.scales);
}

TEST(TransformerBlocksTest,
     FusedFcWeightCacheRespectsSupportsMemoizationExpiryAndRetention) {
  constexpr int kInDim = 32;

  // 1. Non-owning `SpanCpuBuffer` (`SupportsConcatMemoization() == false`) must
  // NOT be memoized even across identical calls.
  std::vector<float> span_data_a(4 * kInDim, 1.0f);
  std::vector<float> span_data_b(4 * kInDim, 2.0f);
  auto span_buf_a = std::make_shared<SpanCpuBuffer>(span_data_a);
  auto span_buf_b = std::make_shared<SpanCpuBuffer>(span_data_b);
  const Tensor<> span_parts[] = {
      Tensor<>(TensorHandle({.name = "span_a",
                             .type = Type::kFP32,
                             .shape = {4, kInDim},
                             .buffer = span_buf_a})),
      Tensor<>(TensorHandle({.name = "span_b",
                             .type = Type::kFP32,
                             .shape = {4, kInDim},
                             .buffer = span_buf_b})),
  };
  std::optional<Tensor<>> span_fused_1 =
      TryConcatConstantFcWeights(absl::MakeConstSpan(span_parts), 4);
  std::optional<Tensor<>> span_fused_2 =
      TryConcatConstantFcWeights(absl::MakeConstSpan(span_parts), 4);
  ASSERT_TRUE(span_fused_1.has_value());
  ASSERT_TRUE(span_fused_2.has_value());
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& sinfo_1,
                       graph::GetInfo(span_fused_1->GetRaw()));
  ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& sinfo_2,
                       graph::GetInfo(span_fused_2->GetRaw()));
  EXPECT_NE(sinfo_1.buffer.get(), sinfo_2.buffer.get());

  // 2. Expiry: dropping the fused tensor allows the cache entry to expire and
  // be reclaimed cleanly on the next fusion call.
  const Tensor<> owned_parts[] = {
      Tensor<>(FcWeight("exp_a", 4, kInDim, 0.1f)),
      Tensor<>(FcWeight("exp_b", 4, kInDim, 0.2f)),
  };
  std::weak_ptr<Buffer> weak_first;
  {
    std::optional<Tensor<>> first =
        TryConcatConstantFcWeights(absl::MakeConstSpan(owned_parts), 4);
    ASSERT_TRUE(first.has_value());
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& first_info,
                         graph::GetInfo(first->GetRaw()));
    weak_first = first_info.buffer;
    EXPECT_FALSE(weak_first.expired());
  }
  EXPECT_TRUE(weak_first.expired());
  std::optional<Tensor<>> second =
      TryConcatConstantFcWeights(absl::MakeConstSpan(owned_parts), 4);
  ASSERT_TRUE(second.has_value());

  // 3. Retention beyond 512 entries: inserting >512 distinct live pairs retains
  // earlier live entries (no fixed cap eviction) while still sweeping expired
  // entries on insert.
  std::vector<Tensor<>> kept_a;
  std::vector<Tensor<>> kept_b;
  std::vector<Tensor<>> kept_fused;
  constexpr int kTotalPairs = 520;
  kept_a.reserve(kTotalPairs);
  kept_b.reserve(kTotalPairs);
  kept_fused.reserve(kTotalPairs);
  for (int i = 0; i < kTotalPairs; ++i) {
    kept_a.push_back(Tensor<>(
        FcWeight(absl::StrCat("ev_a_", i), 4, kInDim, 0.01f * (i + 1))));
    kept_b.push_back(Tensor<>(
        FcWeight(absl::StrCat("ev_b_", i), 4, kInDim, 0.02f * (i + 1))));
    const Tensor<> pair[] = {kept_a.back(), kept_b.back()};
    std::optional<Tensor<>> fused =
        TryConcatConstantFcWeights(absl::MakeConstSpan(pair), 4);
    ASSERT_TRUE(fused.has_value());
    kept_fused.push_back(std::move(*fused));
  }
  // Most recent pair is still cached.
  {
    const Tensor<> last_pair[] = {kept_a.back(), kept_b.back()};
    std::optional<Tensor<>> hit =
        TryConcatConstantFcWeights(absl::MakeConstSpan(last_pair), 4);
    ASSERT_TRUE(hit.has_value());
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& orig_info,
                         graph::GetInfo(kept_fused.back().GetRaw()));
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& hit_info,
                         graph::GetInfo(hit->GetRaw()));
    EXPECT_EQ(hit_info.buffer.get(), orig_info.buffer.get());
  }
  // Earliest live pair is still cached (520 > 512).
  {
    const Tensor<> first_pair[] = {kept_a.front(), kept_b.front()};
    std::optional<Tensor<>> hit =
        TryConcatConstantFcWeights(absl::MakeConstSpan(first_pair), 4);
    ASSERT_TRUE(hit.has_value());
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& orig_info,
                         graph::GetInfo(kept_fused.front().GetRaw()));
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& hit_info,
                         graph::GetInfo(hit->GetRaw()));
    EXPECT_EQ(hit_info.buffer.get(), orig_info.buffer.get());
  }

  // 4. Bucket disambiguation: two distinct live buffer pairs sharing the same
  // `fused_name` stay cached independently without colliding.
  {
    const Tensor<> pair_1[] = {
        Tensor<>(FcWeight("dup_a", 4, kInDim, 1.0f)),
        Tensor<>(FcWeight("dup_b", 4, kInDim, 2.0f)),
    };
    const Tensor<> pair_2[] = {
        Tensor<>(FcWeight("dup_a", 4, kInDim, 3.0f)),
        Tensor<>(FcWeight("dup_b", 4, kInDim, 4.0f)),
    };
    std::optional<Tensor<>> fused_1 =
        TryConcatConstantFcWeights(absl::MakeConstSpan(pair_1), 4);
    std::optional<Tensor<>> fused_2 =
        TryConcatConstantFcWeights(absl::MakeConstSpan(pair_2), 4);
    ASSERT_TRUE(fused_1.has_value());
    ASSERT_TRUE(fused_2.has_value());
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info_1,
                         graph::GetInfo(fused_1->GetRaw()));
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info_2,
                         graph::GetInfo(fused_2->GetRaw()));
    EXPECT_NE(info_1.buffer.get(), info_2.buffer.get());
    std::optional<Tensor<>> hit_1 =
        TryConcatConstantFcWeights(absl::MakeConstSpan(pair_1), 4);
    std::optional<Tensor<>> hit_2 =
        TryConcatConstantFcWeights(absl::MakeConstSpan(pair_2), 4);
    ASSERT_TRUE(hit_1.has_value());
    ASSERT_TRUE(hit_2.has_value());
    EXPECT_EQ(hit_1->GetBufferPtr().get(), info_1.buffer.get());
    EXPECT_EQ(hit_2->GetBufferPtr().get(), info_2.buffer.get());
  }
}

// Custom buffer exercising `weight_hooks.cc`'s `TryReadRowAsFp32` direct path
// and mid-pass fallback to `Lock()`.
class DirectRowReadTestBuffer final : public Buffer {
 public:
  DirectRowReadTestBuffer(std::vector<float> data, int rows, int cols,
                          int fail_row)
      : backing_(OwningCpuBuffer::Copy<Type::kFP32>(data)),
        data_(std::move(data)),
        rows_(rows),
        cols_(cols),
        fail_row_(fail_row) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<DirectRowReadTestBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }
  absl::StatusOr<size_t> ByteSize() const override { return backing_->size(); }
  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (row < 0 || row >= rows_ || out.size() != static_cast<size_t>(cols_) ||
        row == fail_row_) {
      return false;
    }
    direct_reads_.fetch_add(1, std::memory_order_relaxed);
    std::copy_n(data_.data() + static_cast<size_t>(row) * cols_, cols_,
                out.data());
    return true;
  }
  LockedBufferSpan<const std::byte> Lock() override {
    lock_calls_.fetch_add(1, std::memory_order_relaxed);
    return backing_->Lock();
  }

  int direct_reads() const {
    return direct_reads_.load(std::memory_order_relaxed);
  }
  int lock_calls() const { return lock_calls_.load(std::memory_order_relaxed); }

 private:
  std::shared_ptr<OwningCpuBuffer> backing_;
  std::vector<float> data_;
  int rows_;
  int cols_;
  int fail_row_;
  mutable std::atomic<int> direct_reads_{0};
  mutable std::atomic<int> lock_calls_{0};
};

TEST(WeightHooksTest, DirectRowReadFallbackAndParallelQuantization) {
  // Large matrix (`256 x 1024 = 262144` elements) exercises
  // `ParallelQuantizeRows` as well as direct `TryReadRowAsFp32` and fallback.
  constexpr int kRows = 256;
  constexpr int kCols = 1024;
  std::vector<float> vals(static_cast<size_t>(kRows) * kCols);
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = std::sin(static_cast<float>(i) * 0.013f) * 2.5f;
  }

  TensorHandle eager_fp32(
      TensorInit{.name = "w",
                 .type = Type::kFP32,
                 .shape = {kRows, kCols},
                 .buffer = OwningCpuBuffer::Copy<Type::kFP32>(vals)});
  ASSERT_OK_AND_ASSIGN(TensorHandle ref_i8,
                       QuantizeTensorToInt8Channel("w", eager_fp32));
  ASSERT_OK_AND_ASSIGN(TensorHandle ref_q4,
                       QuantizeTensorToQ4_0("w", eager_fp32));

  // 1. Direct `TryReadRowAsFp32` succeeds without calling `Lock()`.
  auto direct_buf = std::make_shared<DirectRowReadTestBuffer>(
      vals, kRows, kCols, /*fail_row=*/-1);
  TensorHandle direct_fp32(TensorInit{.name = "w",
                                      .type = Type::kFP32,
                                      .shape = {kRows, kCols},
                                      .buffer = direct_buf});
  ASSERT_OK_AND_ASSIGN(TensorHandle direct_i8,
                       QuantizeTensorToInt8Channel("w", direct_fp32));
  ASSERT_OK_AND_ASSIGN(TensorHandle direct_q4,
                       QuantizeTensorToQ4_0("w", direct_fp32));
  EXPECT_EQ(direct_buf->lock_calls(), 0);
  EXPECT_GT(direct_buf->direct_reads(), 0);
  EXPECT_EQ(BufferBytes(Tensor<>(direct_i8)), BufferBytes(Tensor<>(ref_i8)));
  EXPECT_EQ(BufferBytes(Tensor<>(direct_q4)), BufferBytes(Tensor<>(ref_q4)));

  // 2. Mid-way `TryReadRowAsFp32` failure falls back cleanly to `Lock()`.
  auto fallback_buf = std::make_shared<DirectRowReadTestBuffer>(
      vals, kRows, kCols, /*fail_row=*/129);
  TensorHandle fallback_fp32(TensorInit{.name = "w",
                                        .type = Type::kFP32,
                                        .shape = {kRows, kCols},
                                        .buffer = fallback_buf});
  ASSERT_OK_AND_ASSIGN(TensorHandle fb_i8,
                       QuantizeTensorToInt8Channel("w", fallback_fp32));
  ASSERT_OK_AND_ASSIGN(TensorHandle fb_q4,
                       QuantizeTensorToQ4_0("w", fallback_fp32));
  EXPECT_EQ(fallback_buf->lock_calls(), 2);
  EXPECT_EQ(BufferBytes(Tensor<>(fb_i8)), BufferBytes(Tensor<>(ref_i8)));
  EXPECT_EQ(BufferBytes(Tensor<>(fb_q4)), BufferBytes(Tensor<>(ref_q4)));
}

TEST(WeightHooksTest, LowBitChannelAndBlockQuantization) {
  constexpr int kRows = 4;
  constexpr int kCols = 256;
  std::vector<float> vals(static_cast<size_t>(kRows) * kCols);
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = std::sin(static_cast<float>(i) * 0.037f);
  }
  const auto make_weight = [&] {
    return TensorHandle(
        TensorInit{.name = "w",
                   .type = Type::kFP32,
                   .shape = {kRows, kCols},
                   .buffer = OwningCpuBuffer::Copy<Type::kFP32>(vals)});
  };

  ASSERT_OK_AND_ASSIGN(TensorHandle i4,
                       QuantizeTensorToInt4Channel("w", make_weight()));
  EXPECT_EQ(i4.GetType(), Type::kI4);
  EXPECT_EQ(i4.GetShape(), (Shape{kRows, kCols}));
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& i4_pcq,
      i4.GetQuantization()->As<const PerChannelAffineQuantization>());
  EXPECT_EQ(i4_pcq.scales.size(), size_t{kRows});

  ASSERT_OK_AND_ASSIGN(TensorHandle i2,
                       QuantizeTensorToInt2Channel("w", make_weight()));
  EXPECT_EQ(i2.GetType(), Type::kI2);
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& i2_pcq,
      i2.GetQuantization()->As<const PerChannelAffineQuantization>());
  EXPECT_EQ(i2_pcq.scales.size(), size_t{kRows});

  ASSERT_OK_AND_ASSIGN(TensorHandle i2_block,
                       QuantizeTensorToInt2Block32("w", make_weight()));
  EXPECT_EQ(i2_block.GetType(), Type::kI2);
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& i2_bq,
      i2_block.GetQuantization()->As<const BlockwiseQuantization>());
  EXPECT_EQ(i2_bq.block_size, 32);
  EXPECT_EQ(i2_bq.scales.size(), size_t{kRows * kCols / 32});

  // `kMixedQ2Q4Channel` keeps Per-Layer Input weights in INT8 and quantizes
  // attention projections to per-channel INT4.
  LinearWeightQuantizationHooks hooks(WeightQuantization::kMixedQ2Q4Channel,
                                      [](absl::string_view) { return true; });
  TensorHandle ple = make_weight();
  ASSERT_OK(hooks.OnLoaded("model.per_layer_projection.weight", ple));
  EXPECT_EQ(ple.GetType(), Type::kI8);
  TensorHandle q_proj = make_weight();
  ASSERT_OK(hooks.OnLoaded("model.layers.0.self_attn.q_proj.weight", q_proj));
  EXPECT_EQ(q_proj.GetType(), Type::kI4);
}

// Re-quantizing INT4 / INT2 weights to INT8 decodes them with
// `ReadRowAsFp32`, so the INT8 values approximate the original weights.
TEST(WeightHooksTest, LowBitWeightsRoundTripThroughInt8Requantization) {
  constexpr int kRows = 4;
  constexpr int kCols = 256;
  std::vector<float> vals(static_cast<size_t>(kRows) * kCols);
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = std::sin(static_cast<float>(i) * 0.037f);
  }
  const TensorHandle weight(
      TensorInit{.name = "w",
                 .type = Type::kFP32,
                 .shape = {kRows, kCols},
                 .buffer = OwningCpuBuffer::Copy<Type::kFP32>(vals)});
  // The mean absolute error of always decoding 0.
  float zero_error = 0.0f;
  for (float v : vals) zero_error += std::abs(v);
  zero_error /= vals.size();

  struct Case {
    absl::string_view name;
    absl::StatusOr<TensorHandle> (*quantize)(absl::string_view,
                                             const TensorHandle&);
    // Bound on the mean absolute round-trip error.
    float max_mean_error;
  };
  for (const Case& c : {
           // Symmetric INT4 per row: at most half a step of `amax / 7`.
           Case{"int4_channel", &QuantizeTensorToInt4Channel, 1.0f / 14},
           // 2-bit: well below the error of decoding zeros.
           Case{"int2_channel", &QuantizeTensorToInt2Channel,
                0.5f * zero_error},
           Case{"int2_block32", &QuantizeTensorToInt2Block32,
                0.5f * zero_error},
       }) {
    ASSERT_OK_AND_ASSIGN(TensorHandle low_bit, c.quantize("w", weight));
    ASSERT_OK_AND_ASSIGN(TensorHandle i8,
                         QuantizeTensorToInt8Channel("w", low_bit));
    ASSERT_EQ(i8.GetType(), Type::kI8) << c.name;
    ASSERT_OK_AND_ASSIGN(const graph::TensorInformation& info,
                         graph::GetInfo(i8.GetRaw()));
    ASSERT_OK_AND_ASSIGN(
        const PerChannelAffineQuantization& pcq,
        info.quantization->As<const PerChannelAffineQuantization>());
    LockedBufferSpan<const std::byte> lock = info.buffer->Lock();
    const absl::Span<const int8_t> q = lock.As<const int8_t>();
    ASSERT_EQ(q.size(), vals.size()) << c.name;
    float error = 0.0f;
    for (int r = 0; r < kRows; ++r) {
      for (int col = 0; col < kCols; ++col) {
        const size_t i = static_cast<size_t>(r) * kCols + col;
        error += std::abs(q[i] * pcq.scales[r] - vals[i]);
      }
    }
    EXPECT_LT(error / vals.size(), c.max_mean_error) << c.name;
  }
}

// The low-bit quantizers reject columns they can't pack and keep single-row
// weights in INT8.
TEST(WeightHooksTest, LowBitQuantizersValidateShapes) {
  const auto make_weight = [](int rows, int cols) {
    return TensorHandle(TensorInit{
        .name = "w",
        .type = Type::kFP32,
        .shape = {rows, cols},
        .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
            std::vector<float>(static_cast<size_t>(rows) * cols, 0.5f))});
  };
  EXPECT_THAT(QuantizeTensorToInt4Channel("w", make_weight(4, 255)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(QuantizeTensorToInt2Channel("w", make_weight(4, 254)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(QuantizeTensorToInt2Block32("w", make_weight(4, 48)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  for (const auto quantize :
       {&QuantizeTensorToInt4Channel, &QuantizeTensorToInt2Channel,
        &QuantizeTensorToInt2Block32}) {
    ASSERT_OK_AND_ASSIGN(TensorHandle one_row,
                         quantize("w", make_weight(1, 256)));
    EXPECT_EQ(one_row.GetType(), Type::kI8);
  }
}

TEST(WeightHooksTest, QuantizeBlockwiseInt2WeightAndRejectInvalidLayout) {
  constexpr int kRows = 2;
  constexpr int kCols = 32;
  constexpr int kBlock = 16;
  std::shared_ptr<OwningCpuBuffer> buf =
      OwningCpuBuffer::Allocate<Type::kI2>(kRows * kCols);
  absl::Span<int2_t> packed = buf->Span<int2_t>();
  for (size_t i = 0; i < packed.size(); ++i) {
    packed[i] = int2_t{.a = -2, .b = -1, .c = 0, .d = 1};
  }
  const std::vector<float> scales = {0.5f, 1.0f, 0.25f, 0.75f};
  const std::vector<float> fzps = {-0.5f, 0.25f, 0.0f, -1.0f};
  TensorHandle w_i2(TensorInit{
      .name = "w_i2",
      .type = Type::kI2,
      .shape = {kRows, kCols},
      .buffer = buf,
      .quantization = std::make_shared<BlockwiseQuantization>(
          scales, ZeroPoints::Float(fzps), kBlock, /*quantized_dimension=*/0)});
  ASSERT_OK_AND_ASSIGN(TensorHandle q8,
                       QuantizeTensorToInt8Channel("w_i2", w_i2));
  EXPECT_EQ(q8.GetType(), Type::kI8);
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& pcq,
      q8.GetQuantization()->As<PerChannelAffineQuantization>());
  EXPECT_EQ(pcq.quantized_dimension, 0);
  ASSERT_EQ(pcq.scales.size(), kRows);
  ASSERT_OK_AND_ASSIGN(Buffer & q8_buf, q8.GetBuffer());
  auto q8_lock = q8_buf.Lock();
  const absl::Span<const int8_t> q8_vals = q8_lock.As<const int8_t>();
  ASSERT_EQ(q8_vals.size(), static_cast<size_t>(kRows * kCols));
  constexpr int8_t kI2Pattern[4] = {-2, -1, 0, 1};
  for (int r = 0; r < kRows; ++r) {
    float max_abs = 0.0f;
    std::vector<float> expected_row(kCols);
    for (int c = 0; c < kCols; ++c) {
      const int blk = r * (kCols / kBlock) + (c / kBlock);
      const float v =
          (static_cast<float>(kI2Pattern[c % 4]) - fzps[blk]) * scales[blk];
      expected_row[c] = v;
      max_abs = std::max(max_abs, std::abs(v));
    }
    const float expected_scale = max_abs / 127.0f;
    EXPECT_NEAR(pcq.scales[r], expected_scale, 1e-6f) << "row=" << r;
    for (int c = 0; c < kCols; ++c) {
      const float deq =
          static_cast<float>(q8_vals[r * kCols + c]) * pcq.scales[r];
      EXPECT_NEAR(deq, expected_row[c], 0.55f * pcq.scales[r] + 1e-6f)
          << "row=" << r << " col=" << c;
    }
  }

  // Invalid `quantized_dimension != 0` and truncated scales must be rejected.
  TensorHandle bad_qdim(TensorInit{
      .name = "w_i2_bad_qdim",
      .type = Type::kI2,
      .shape = {kRows, kCols},
      .buffer = buf,
      .quantization = std::make_shared<BlockwiseQuantization>(
          scales, ZeroPoints::Float(fzps), kBlock, /*quantized_dimension=*/1)});
  EXPECT_THAT(QuantizeTensorToInt8Channel("w_i2_bad_qdim", bad_qdim),
              StatusIs(absl::StatusCode::kInvalidArgument));

  TensorHandle short_scales(
      TensorInit{.name = "w_i2_short",
                 .type = Type::kI2,
                 .shape = {kRows, kCols},
                 .buffer = buf,
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>{0.5f}, ZeroPoints{}, kBlock,
                     /*quantized_dimension=*/0)});
  EXPECT_THAT(QuantizeTensorToInt8Channel("w_i2_short", short_scales),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

struct MoeTestConfig {
  int vocab_size = 16;
  int hidden_size = 32;
  int moe_intermediate_size = 32;
  int num_experts = 4;
  int num_experts_per_tok = 2;
  bool use_sigmoid_gating = true;
  bool use_expert_bias = true;
  bool use_per_expert_scale = false;
  bool use_separate_router_input = false;
  bool use_gelu = false;
  bool norm_topk_prob = true;
  float norm_eps = 1e-6f;
  float routed_scaling_factor = 1.25f;
  bool has_shared_expert = false;
};

struct MoeTestTraits : BlocksTestTraits {
  using Config = MoeTestConfig;
  static absl::StatusOr<Config> ParseConfig(absl::string_view) {
    return Config{};
  }
  static absl::Status ValidateConfig(const Config&) { return absl::OkStatus(); }
  static bool HasTiedLmHead(const Config&) { return true; }
  static void RegisterGgufCheckpointHooks(LazyTensorMapping&, const Config&) {}

  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = 8;
    layout.rope_theta = 10000.0f;
    layout.layers = {LayerStateSpec::None()};
    return layout;
  }

  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    map.Add("router_gate", {c.num_experts, c.hidden_size});
    if (c.use_expert_bias) {
      map.Add("expert_bias", {c.num_experts});
    }
    if (c.use_per_expert_scale) {
      map.Add("per_expert_scale", {c.num_experts});
    }
    if (c.use_separate_router_input) {
      map.Add("router_norm", {c.hidden_size});
    }
    map.Add("gate_exps",
            {c.num_experts * c.moe_intermediate_size, c.hidden_size});
    map.Add("up_exps",
            {c.num_experts * c.moe_intermediate_size, c.hidden_size});
    map.Add("down_exps",
            {c.num_experts * c.hidden_size, c.moe_intermediate_size});
    if (c.has_shared_expert) {
      map.Add("shared_gate", {c.moe_intermediate_size, c.hidden_size});
      map.Add("shared_up", {c.moe_intermediate_size, c.hidden_size});
      map.Add("shared_down", {c.hidden_size, c.moe_intermediate_size});
      map.Add("shared_expert_gate", {1, c.hidden_size});
    }
    return map;
  }

  static absl::Status LoadWeights(const Config& /*c*/,
                                  absl::string_view /*checkpoint_dir*/,
                                  WeightQuantization /*quantization*/,
                                  WeightMap& /*weights*/) {
    return absl::UnimplementedError("Synthetic-only test traits");
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, TensorMapping& weights, int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(c), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          SparseMoeGatedMlpWeights<Tag> w;
          LRT_TENSOR_ASSIGN_OR_RETURN(w.router_gate,
                                      weights.Get("router_gate"));
          if (c.use_expert_bias) {
            LRT_TENSOR_ASSIGN_OR_RETURN(w.expert_bias,
                                        weights.Get("expert_bias"));
          }
          if (c.use_per_expert_scale) {
            LRT_TENSOR_ASSIGN_OR_RETURN(w.per_expert_scale,
                                        weights.Get("per_expert_scale"));
          }
          if (c.use_separate_router_input) {
            LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> rn,
                                        weights.Get("router_norm"));
            w.router_input =
                Mul(in.embedded_input, Reshape(rn, {1, 1, c.hidden_size}));
          }
          LRT_TENSOR_ASSIGN_OR_RETURN(w.gate_exps, weights.Get("gate_exps"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w.up_exps, weights.Get("up_exps"));
          LRT_TENSOR_ASSIGN_OR_RETURN(w.down_exps, weights.Get("down_exps"));
          if (c.has_shared_expert) {
            LRT_TENSOR_ASSIGN_OR_RETURN(w.shared_gate,
                                        weights.Get("shared_gate"));
            LRT_TENSOR_ASSIGN_OR_RETURN(w.shared_up, weights.Get("shared_up"));
            LRT_TENSOR_ASSIGN_OR_RETURN(w.shared_down,
                                        weights.Get("shared_down"));
            LRT_TENSOR_ASSIGN_OR_RETURN(w.shared_expert_gate,
                                        weights.Get("shared_expert_gate"));
          }
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));

          SparseMoeGatedMlpConfig moe_cfg{
              .num_experts = c.num_experts,
              .num_experts_per_tok = c.num_experts_per_tok,
              .hidden_size = c.hidden_size,
              .moe_intermediate_size = c.moe_intermediate_size,
              .use_sigmoid_gating = c.use_sigmoid_gating,
              .norm_topk_prob = c.norm_topk_prob,
              .norm_eps = c.norm_eps,
              .routed_scaling_factor = c.routed_scaling_factor,
              .activation = c.use_gelu ? FFNActivation::kGeluApproximate
                                       : FFNActivation::kSwish,
          };
          Tensor<Tag> y = Add(in.embedded_input,
                              SparseMoeGatedMlp(in.embedded_input, moe_cfg, w));
          // Connect the standard decoder head inputs (`attention_mask`,
          // `rope_cos`, `rope_sin`) with a zero multiplier so XNNPACK subgraph
          // validation sees every declared input handle.
          Tensor<Tag> zero_const(TensorInit{
              .type = Type::kFP32,
              .shape = {1, 1, 1},
              .buffer = std::vector<float>{0.0f},
          });
          Tensor<Tag> head_touch =
              Add(Reshape(Mean(in.attention_mask, {2, 3}, /*keep_dims=*/true),
                          {1, 1, 1}),
                  Reshape(Mean(Add(in.rope_cos, in.rope_sin), {2, 3},
                               /*keep_dims=*/true),
                          {1, 1, 1}));
          y = Add(y, Mul(zero_const, head_touch));
          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(y, embed);
          out.key_caches = {TensorHandle::Invalid()};
          out.value_caches = {TensorHandle::Invalid()};
          out.conv_states = {TensorHandle::Invalid()};
          out.recurrent_states = {TensorHandle::Invalid()};
          return out;
        });
  }
};

std::vector<float> HostReferenceSparseMoeLogits(const MoeTestConfig& c,
                                                LazyTensorMapping& weights,
                                                absl::Span<const int> tokens) {
  auto get_fp32 = [&](absl::string_view name) -> std::vector<float> {
    const auto tensor = weights.Get(name);
    ABSL_CHECK_OK(tensor.status());
    auto info = graph::GetInfo(tensor->GetRaw());
    ABSL_CHECK_OK(info.status());
    LockedBufferSpan<const std::byte> lock = info->buffer->Lock();
    const absl::Span<const float> values = lock.As<const float>();
    return std::vector<float>(values.begin(), values.end());
  };
  const std::vector<float> embed = get_fp32("embed");
  const std::vector<float> router_gate = get_fp32("router_gate");
  const std::vector<float> expert_bias =
      c.use_expert_bias ? get_fp32("expert_bias")
                        : std::vector<float>(c.num_experts, 0.0f);
  const std::vector<float> per_expert_scale =
      c.use_per_expert_scale ? get_fp32("per_expert_scale")
                             : std::vector<float>(c.num_experts, 1.0f);
  const std::vector<float> router_norm =
      c.use_separate_router_input ? get_fp32("router_norm")
                                  : std::vector<float>(c.hidden_size, 1.0f);
  const std::vector<float> gate_exps = get_fp32("gate_exps");
  const std::vector<float> up_exps = get_fp32("up_exps");
  const std::vector<float> down_exps = get_fp32("down_exps");

  const int D = c.hidden_size;
  const int E = c.num_experts;
  const int K = c.num_experts_per_tok;
  const int I = c.moe_intermediate_size;
  const int V = c.vocab_size;

  std::vector<float> all_logits(tokens.size() * V, 0.0f);
  for (size_t t = 0; t < tokens.size(); ++t) {
    const float* x = embed.data() + tokens[t] * D;
    std::vector<float> probs(E, 0.0f);
    std::vector<float> scores(E, 0.0f);
    for (int e = 0; e < E; ++e) {
      float dot_val = 0.0f;
      for (int d = 0; d < D; ++d) {
        dot_val += (x[d] * router_norm[d]) * router_gate[e * D + d];
      }
      probs[e] = dot_val;
    }
    if (c.use_sigmoid_gating) {
      for (int e = 0; e < E; ++e) {
        probs[e] = 1.0f / (1.0f + std::exp(-probs[e]));
      }
    } else {
      float max_l = *std::max_element(probs.begin(), probs.end());
      float sum_exp = 0.0f;
      for (int e = 0; e < E; ++e) {
        probs[e] = std::exp(probs[e] - max_l);
        sum_exp += probs[e];
      }
      for (int e = 0; e < E; ++e) probs[e] /= sum_exp;
    }
    for (int e = 0; e < E; ++e) {
      scores[e] = probs[e] + expert_bias[e];
    }

    std::vector<int> sel_e(K, 0);
    std::vector<float> sel_w(K, 0.0f);
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
      int best_e = 0;
      float best_s = scores[0];
      for (int e = 1; e < E; ++e) {
        if (scores[e] > best_s) {
          best_s = scores[e];
          best_e = e;
        }
      }
      sel_e[k] = best_e;
      sel_w[k] = probs[best_e];
      sum_w += sel_w[k];
      scores[best_e] = -1e30f;
    }
    const float scale = c.norm_topk_prob
                            ? (c.routed_scaling_factor / (sum_w + c.norm_eps))
                            : c.routed_scaling_factor;
    for (int k = 0; k < K; ++k) {
      sel_w[k] *= scale * per_expert_scale[sel_e[k]];
    }

    std::vector<float> y(x, x + D);
    for (int k = 0; k < K; ++k) {
      const int e = sel_e[k];
      const float wk = sel_w[k];
      std::vector<float> h(I, 0.0f);
      for (int i = 0; i < I; ++i) {
        float g = 0.0f;
        float u = 0.0f;
        for (int d = 0; d < D; ++d) {
          g += x[d] * gate_exps[(e * I + i) * D + d];
          u += x[d] * up_exps[(e * I + i) * D + d];
        }
        const float act =
            c.use_gelu ? (0.5f * g *
                          (1.0f + std::tanh(0.7978845608f *
                                            (g + 0.044715f * g * g * g))))
                       : (g / (1.0f + std::exp(-g)));
        h[i] = act * u;
      }
      for (int d = 0; d < D; ++d) {
        float down_val = 0.0f;
        for (int i = 0; i < I; ++i) {
          down_val += h[i] * down_exps[(e * D + d) * I + i];
        }
        y[d] += wk * down_val;
      }
    }

    if (c.has_shared_expert) {
      const std::vector<float> sg = get_fp32("shared_gate");
      const std::vector<float> su = get_fp32("shared_up");
      const std::vector<float> sd = get_fp32("shared_down");
      const std::vector<float> seg = get_fp32("shared_expert_gate");
      float seg_dot = 0.0f;
      for (int d = 0; d < D; ++d) seg_dot += x[d] * seg[d];
      const float seg_prob = 1.0f / (1.0f + std::exp(-seg_dot));
      std::vector<float> sh(I, 0.0f);
      for (int i = 0; i < I; ++i) {
        float g = 0.0f;
        float u = 0.0f;
        for (int d = 0; d < D; ++d) {
          g += x[d] * sg[i * D + d];
          u += x[d] * su[i * D + d];
        }
        const float act =
            c.use_gelu ? (0.5f * g *
                          (1.0f + std::tanh(0.7978845608f *
                                            (g + 0.044715f * g * g * g))))
                       : (g / (1.0f + std::exp(-g)));
        sh[i] = act * u;
      }
      for (int d = 0; d < D; ++d) {
        float down_val = 0.0f;
        for (int i = 0; i < I; ++i) {
          down_val += sh[i] * sd[d * I + i];
        }
        y[d] += seg_prob * down_val;
      }
    }

    for (int v = 0; v < V; ++v) {
      float l = 0.0f;
      for (int d = 0; d < D; ++d) l += y[d] * embed[v * D + d];
      all_logits[t * V + v] = l;
    }
  }
  return all_logits;
}

TEST(TransformerBlocksTest,
     SparseMoeGatedMlpMatchesHostReferenceAndPrefillDecodeParity) {
  for (bool use_sigmoid : {true, false}) {
    for (bool has_shared : {false, true}) {
      MoeTestConfig config;
      config.use_sigmoid_gating = use_sigmoid;
      config.use_expert_bias = use_sigmoid;
      config.use_per_expert_scale = !use_sigmoid;
      config.use_separate_router_input = !use_sigmoid;
      config.use_gelu = !use_sigmoid;
      config.has_shared_expert = has_shared;

      LazyTensorMapping weights =
          MoeTestTraits::DeclareWeights(config).SyntheticWeights();
      const std::vector<int> tokens = {1, 4, 2, 7};
      const std::vector<float> ref_logits =
          HostReferenceSparseMoeLogits(config, weights, tokens);

      auto backend = std::make_unique<XnnpackRuntimeBackend<MoeTestTraits>>(
          XnnpackBackendOptions{.num_threads = 1});
      ASSERT_OK_AND_ASSIGN(auto rt,
                           TextDecoderRuntime<MoeTestTraits>::CreateSynthetic(
                               config, {.max_seq_len = 8}, std::move(backend)));
      ASSERT_OK_AND_ASSIGN(const std::vector<float> prefill_logits,
                           rt->Prefill(tokens));
      EXPECT_THAT(prefill_logits, Pointwise(FloatNear(1e-4f), ref_logits));

      ASSERT_OK_AND_ASSIGN(std::vector<float> prefix_logits,
                           rt->Prefill(absl::MakeConstSpan(tokens).first(3)));
      (void)prefix_logits;
      ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                           rt->Decode(tokens.back()));
      EXPECT_THAT(
          decode_logits,
          Pointwise(
              FloatNear(1e-4f),
              absl::MakeConstSpan(prefill_logits).last(config.vocab_size)));
    }
  }
}

TEST(TransformerBlocksTest,
     SliceAndSplitConstantFcWeightsPreserveQuantization) {
  constexpr int kExperts = 3;
  constexpr int kInter = 8;
  constexpr int kHidden = 32;
  Tensor<> fused_fp32(
      FcWeight("gate_up", kExperts * 2 * kInter, kHidden, -0.3f));

  // FP32 split + slice.
  auto split_fp32 = SplitFusedGateUpConstantFcWeights(fused_fp32, kExperts);
  ASSERT_TRUE(split_fp32.has_value());
  EXPECT_EQ(split_fp32->first.GetShape(), (Shape{kExperts * kInter, kHidden}));
  EXPECT_EQ(split_fp32->second.GetShape(), (Shape{kExperts * kInter, kHidden}));

  // Q4_0 split + slice.
  ASSERT_OK_AND_ASSIGN(TensorHandle fused_q4_th,
                       QuantizeTensorToQ4_0("gate_up_q4", fused_fp32));
  Tensor<> fused_q4(fused_q4_th);
  auto split_q4 = SplitFusedGateUpConstantFcWeights(fused_q4, kExperts);
  ASSERT_TRUE(split_q4.has_value());
  EXPECT_EQ(split_q4->first.GetType(), Type::kI4);
  EXPECT_EQ(split_q4->first.GetShape(), (Shape{kExperts * kInter, kHidden}));
  EXPECT_EQ(split_q4->second.GetShape(), (Shape{kExperts * kInter, kHidden}));

  // INT8 per-channel slice.
  ASSERT_OK_AND_ASSIGN(TensorHandle fused_i8_th,
                       QuantizeTensorToInt8Channel("gate_up_i8", fused_fp32));
  Tensor<> fused_i8(fused_i8_th);
  auto sliced_i8 = SliceConstantFcWeights(fused_i8, kExperts);
  ASSERT_TRUE(sliced_i8.has_value());
  ASSERT_EQ(sliced_i8->size(), static_cast<size_t>(kExperts));
  for (int e = 0; e < kExperts; ++e) {
    EXPECT_EQ((*sliced_i8)[e].GetShape(), (Shape{2 * kInter, kHidden}));
    EXPECT_EQ((*sliced_i8)[e].GetType(), Type::kI8);
  }
}

TensorHandle MakeAffineBlockwiseInt4Weight(absl::string_view name, int rows,
                                           int cols, float zp_offset) {
  constexpr int kBlockSize = 32;
  const int blocks_per_row = cols / kBlockSize;
  auto buf = OwningCpuBuffer::Allocate<Type::kI4>(rows * cols);
  int4_t* packed = buf->Span<int4_t>().data();
  std::vector<float> scales(rows * blocks_per_row);
  std::vector<float> float_zps(rows * blocks_per_row);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < blocks_per_row; ++b) {
      const int blk = r * blocks_per_row + b;
      scales[blk] = 0.005f * static_cast<float>((blk % 5) + 1);
      float_zps[blk] = zp_offset + ((blk % 2 == 0) ? -1.5f : 2.0f);
      for (int j = 0; j < kBlockSize; j += 2) {
        const int idx = r * cols + b * kBlockSize + j;
        packed[idx / 2].a = static_cast<int8_t>((idx * 3 + 1) % 15 - 7);
        packed[idx / 2].b = static_cast<int8_t>((idx * 5 + 4) % 15 - 7);
      }
    }
  }
  return TensorHandle(
      TensorInit{.name = std::string(name),
                 .type = Type::kI4,
                 .shape = {rows, cols},
                 .buffer = std::move(buf),
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::move(scales), ZeroPoints::Float(std::move(float_zps)),
                     kBlockSize, /*quantized_dimension=*/0)});
}

TensorHandle MakeBlockwiseQ8_0Weight(absl::string_view name, int rows,
                                     int cols) {
  constexpr int kBlockSize = 32;
  const int blocks_per_row = cols / kBlockSize;
  std::vector<int8_t> data(rows * cols);
  std::vector<float> scales(rows * blocks_per_row);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < blocks_per_row; ++b) {
      const int blk = r * blocks_per_row + b;
      scales[blk] = 0.003f * static_cast<float>((blk % 6) + 1);
      for (int j = 0; j < kBlockSize; ++j) {
        const int idx = r * cols + b * kBlockSize + j;
        data[idx] = static_cast<int8_t>((idx * 7 + 2) % 41 - 20);
      }
    }
  }
  return TensorHandle(
      TensorInit{.name = std::string(name),
                 .type = Type::kI8,
                 .shape = {rows, cols},
                 .buffer = std::move(data),
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::move(scales), std::vector<int64_t>{}, kBlockSize,
                     /*quantized_dimension=*/0)});
}

TEST(TransformerBlocksTest,
     TryConcatSliceAndSplitConstantFcWeightsPreserveFloatZeroPoints) {
  constexpr int kInDim = 64;
  Tensor<> a_q4k(MakeAffineBlockwiseInt4Weight("a_q4k", 8, kInDim, -0.5f));
  Tensor<> b_q4k(MakeAffineBlockwiseInt4Weight("b_q4k", 4, kInDim, +1.25f));
  const Tensor<> affine_pair[] = {a_q4k, b_q4k};

  // 1. Fuse two affine Q4_K weights and pad from 12 to 16 rows.
  std::optional<Tensor<>> padded =
      TryConcatConstantFcWeights(absl::MakeConstSpan(affine_pair),
                                 /*out_dim_multiple=*/16);
  ASSERT_TRUE(padded.has_value());
  EXPECT_EQ(padded->GetShape(), (Shape{16, kInDim}));
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& padded_bq,
      padded->GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_EQ(padded_bq.scales.size(), 32u);
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& padded_fzps,
                       padded_bq.zero_points.Data<float>());
  ASSERT_EQ(padded_fzps.size(), 32u);
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& a_bq,
      a_q4k.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& b_bq,
      b_q4k.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& a_fzps,
                       a_bq.zero_points.Data<float>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& b_fzps,
                       b_bq.zero_points.Data<float>());
  for (size_t i = 0; i < 16; ++i) {
    EXPECT_FLOAT_EQ(padded_fzps[i], a_fzps[i]);
  }
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(padded_fzps[16 + i], b_fzps[i]);
  }
  for (size_t i = 24; i < 32; ++i) {
    EXPECT_FLOAT_EQ(padded_bq.scales[i], 1.0f);
    EXPECT_FLOAT_EQ(padded_fzps[i], 0.0f);
  }

  // 2. Fuse a symmetric Q4_0 weight with an affine Q4_K weight.
  ASSERT_OK_AND_ASSIGN(
      TensorHandle sym_q4_th,
      QuantizeTensorToQ4_0("sym_q4", FcWeight("sym_fp32", 4, kInDim, 0.2f)));
  const Tensor<> mixed_pair[] = {Tensor<>(sym_q4_th), b_q4k};
  std::optional<Tensor<>> mixed =
      TryConcatConstantFcWeights(absl::MakeConstSpan(mixed_pair));
  ASSERT_TRUE(mixed.has_value());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& mixed_bq,
      mixed->GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& mixed_fzps,
                       mixed_bq.zero_points.Data<float>());
  ASSERT_EQ(mixed_fzps.size(), 16u);
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(mixed_fzps[i], 0.0f);
  }
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(mixed_fzps[8 + i], b_fzps[i]);
  }

  // 3. `SplitFusedGateUpConstantFcWeights` and `SliceConstantFcWeights`
  // preserve float zero points for Q4_K and blockwise scales for Q8_0.
  constexpr int kExperts = 3;
  constexpr int kInter = 8;
  Tensor<> fused_q4k(MakeAffineBlockwiseInt4Weight(
      "gate_up_q4k", kExperts * 2 * kInter, kInDim, -0.75f));
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& fused_bq,
      fused_q4k.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& fused_fzps,
                       fused_bq.zero_points.Data<float>());
  auto split_q4k = SplitFusedGateUpConstantFcWeights(fused_q4k, kExperts);
  ASSERT_TRUE(split_q4k.has_value());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& gate_bq,
      split_q4k->first.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& up_bq,
      split_q4k->second.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& gate_fzps,
                       gate_bq.zero_points.Data<float>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& up_fzps,
                       up_bq.zero_points.Data<float>());
  EXPECT_EQ(gate_fzps.size(),
            static_cast<size_t>(kExperts * kInter * (kInDim / 32)));
  EXPECT_EQ(up_fzps.size(),
            static_cast<size_t>(kExperts * kInter * (kInDim / 32)));
  // Expert 1's gate rows come from `[2 * kInter, 3 * kInter)` in `fused_q4k`.
  const int blocks_per_inter = kInter * (kInDim / 32);
  for (int b = 0; b < blocks_per_inter; ++b) {
    EXPECT_FLOAT_EQ(gate_fzps[blocks_per_inter + b],
                    fused_fzps[2 * blocks_per_inter + b]);
    EXPECT_FLOAT_EQ(up_fzps[blocks_per_inter + b],
                    fused_fzps[3 * blocks_per_inter + b]);
  }

  Tensor<> fused_q8(
      MakeBlockwiseQ8_0Weight("gate_up_q8", kExperts * 2 * kInter, kInDim));
  auto sliced_q8 = SliceConstantFcWeights(fused_q8, kExperts);
  ASSERT_TRUE(sliced_q8.has_value());
  ASSERT_EQ(sliced_q8->size(), static_cast<size_t>(kExperts));
  for (int e = 0; e < kExperts; ++e) {
    EXPECT_EQ((*sliced_q8)[e].GetType(), Type::kI8);
    EXPECT_EQ((*sliced_q8)[e].GetShape(), (Shape{2 * kInter, kInDim}));
  }
}

TEST(TransformerBlocksTest,
     SparseMoeGatedMlpSupportsBlockwiseQ8_0AndAffineInt4Weights) {
  MoeTestConfig config;
  config.use_sigmoid_gating = true;
  config.use_expert_bias = true;
  config.has_shared_expert = true;
  const std::vector<int> tokens = {1, 4, 2, 7};

  for (bool is_q4_affine : {false, true}) {
    LazyTensorMapping weights =
        MoeTestTraits::DeclareWeights(config).SyntheticWeights();
    LazyTensorMapping ref_fp32_weights =
        MoeTestTraits::DeclareWeights(config).SyntheticWeights();

    auto install_quant = [&](absl::string_view name, int rows, int cols) {
      TensorHandle q_th =
          is_q4_affine ? MakeAffineBlockwiseInt4Weight(name, rows, cols, -0.5f)
                       : MakeBlockwiseQ8_0Weight(name, rows, cols);
      ABSL_CHECK_OK(weights.Set(name, q_th));

      // Populate exact dequantized FP32 values in `ref_fp32_weights` so we can
      // compare XNNPACK execution against `HostReferenceSparseMoeLogits`.
      auto bq = q_th.GetQuantization()->As<const BlockwiseQuantization>();
      ABSL_CHECK_OK(bq.status());
      const int blocks_per_row = cols / bq->block_size;
      std::vector<float> deq(rows * cols);
      auto buf = q_th.GetBuffer();
      ABSL_CHECK_OK(buf.status());
      auto locked = buf->Lock();
      if (is_q4_affine) {
        const auto packed_lock = locked.As<const int4_t>();
        const int4_t* packed = packed_lock.data();
        for (int r = 0; r < rows; ++r) {
          for (int b = 0; b < blocks_per_row; ++b) {
            const int blk = r * blocks_per_row + b;
            const absl::StatusOr<float> zp = bq->zero_points.At<float>(blk);
            ABSL_CHECK_OK(zp.status());
            for (int j = 0; j < bq->block_size; j += 2) {
              const int idx = r * cols + b * bq->block_size + j;
              deq[idx] =
                  bq->scales[blk] *
                  (static_cast<float>(static_cast<int>(packed[idx / 2].a)) -
                   *zp);
              deq[idx + 1] =
                  bq->scales[blk] *
                  (static_cast<float>(static_cast<int>(packed[idx / 2].b)) -
                   *zp);
            }
          }
        }
      } else {
        const auto i8_lock = locked.As<const int8_t>();
        const int8_t* i8_span = i8_lock.data();
        for (int r = 0; r < rows; ++r) {
          for (int b = 0; b < blocks_per_row; ++b) {
            const int blk = r * blocks_per_row + b;
            for (int j = 0; j < bq->block_size; ++j) {
              const int idx = r * cols + b * bq->block_size + j;
              deq[idx] = bq->scales[blk] * static_cast<float>(i8_span[idx]);
            }
          }
        }
      }
      ABSL_CHECK_OK(
          ref_fp32_weights.Set(name, TensorHandle({.name = std::string(name),
                                                   .type = Type::kFP32,
                                                   .shape = {rows, cols},
                                                   .buffer = std::move(deq)})));
    };

    install_quant("embed", config.vocab_size, config.hidden_size);
    install_quant("gate_exps",
                  config.num_experts * config.moe_intermediate_size,
                  config.hidden_size);
    install_quant("up_exps", config.num_experts * config.moe_intermediate_size,
                  config.hidden_size);
    install_quant("down_exps", config.num_experts * config.hidden_size,
                  config.moe_intermediate_size);
    install_quant("shared_gate", config.moe_intermediate_size,
                  config.hidden_size);
    install_quant("shared_up", config.moe_intermediate_size,
                  config.hidden_size);
    install_quant("shared_down", config.hidden_size,
                  config.moe_intermediate_size);

    const std::vector<float> ref_logits =
        HostReferenceSparseMoeLogits(config, ref_fp32_weights, tokens);

    auto backend = std::make_unique<XnnpackRuntimeBackend<MoeTestTraits>>(
        XnnpackBackendOptions{.num_threads = 1});
    ASSERT_OK_AND_ASSIGN(auto rt,
                         TextDecoderRuntime<MoeTestTraits>::CreateFromWeights(
                             config, std::move(weights), {.max_seq_len = 8},
                             std::move(backend)));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> prefill_logits,
                         rt->Prefill(tokens));
    const float tol = is_q4_affine ? 0.8f : 0.25f;
    EXPECT_THAT(prefill_logits, Pointwise(FloatNear(tol), ref_logits));

    ASSERT_OK_AND_ASSIGN(std::vector<float> prefix_logits,
                         rt->Prefill(absl::MakeConstSpan(tokens).first(3)));
    (void)prefix_logits;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                         rt->Decode(tokens.back()));
    EXPECT_THAT(
        decode_logits,
        Pointwise(FloatNear(1e-4f),
                  absl::MakeConstSpan(prefill_logits).last(config.vocab_size)));
  }
}

TEST(TransformerBlocksTest,
     LookupEmbeddingRowHandlesPerChannelFloatZeroPointsAndValidatesBlockwise) {
  // 1. Centered INT2 (`float_zero_points = {-0.5f}`) per-row embedding table.
  auto i2_buf = OwningCpuBuffer::Allocate<Type::kI2>(2 * 4);
  int2_t* quads = i2_buf->Span<int2_t>().data();
  quads[0] = int2_t{-2, -1, 0, 1};
  quads[1] = int2_t{1, 0, -1, -2};
  auto pcq_i2 = std::make_shared<PerChannelAffineQuantization>();
  pcq_i2->scales = {0.5f, 2.0f};
  pcq_i2->zero_points = ZeroPoints::Float({-0.5f});
  pcq_i2->quantized_dimension = 0;
  TensorHandle i2_table({.name = "emb_i2",
                         .type = Type::kI2,
                         .shape = {2, 4},
                         .buffer = i2_buf,
                         .quantization = pcq_i2});
  std::vector<float> row0(4, 0.0f);
  std::vector<float> row1(4, 0.0f);
  ASSERT_OK(
      runtime_internal::LookupEmbeddingRow(i2_table, 0, absl::MakeSpan(row0)));
  ASSERT_OK(
      runtime_internal::LookupEmbeddingRow(i2_table, 1, absl::MakeSpan(row1)));
  // w = scale * (q - (-0.5)) = scale * (q + 0.5).
  EXPECT_THAT(row0, ElementsAre(-0.75f, -0.25f, 0.25f, 0.75f));
  EXPECT_THAT(row1, ElementsAre(3.0f, 1.0f, -1.0f, -3.0f));

  // 2. Non-broadcast `zero_points` (`size() == 2` for 3 rows) must fail
  // validation rather than wrapping out-of-range row index 2 back to `0`.
  std::vector<int8_t> i8_vals = {2, 2, 2, 2, 2, 2};
  auto pcq_i8 = std::make_shared<PerChannelAffineQuantization>();
  pcq_i8->scales = {1.0f, 1.0f, 1.0f};
  pcq_i8->zero_points = ZeroPoints::Float({10.0f, 20.0f});
  pcq_i8->quantized_dimension = 0;
  TensorHandle i8_table({.name = "emb_i8",
                         .type = Type::kI8,
                         .shape = {3, 2},
                         .buffer = i8_vals,
                         .quantization = pcq_i8});
  std::vector<float> row2(2, 0.0f);
  EXPECT_THAT(
      runtime_internal::LookupEmbeddingRow(i8_table, 2, absl::MakeSpan(row2)),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // 3. Blockwise embedding table with truncated `zero_points` (2 entries for 4
  // blocks across 2 rows) must fail validation on row 1.
  std::vector<int8_t> bw_vals(2 * 64, 1);
  auto bad_fzp_bq = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f},
      ZeroPoints::Float({0.5f, -0.5f}), /*block_size=*/32,
      /*quantized_dimension=*/0);
  TensorHandle bad_fzp_table({.name = "bad_fzp",
                              .type = Type::kI8,
                              .shape = {2, 64},
                              .buffer = bw_vals,
                              .quantization = bad_fzp_bq});
  std::vector<float> bw_out(64, 0.0f);
  EXPECT_THAT(runtime_internal::LookupEmbeddingRow(bad_fzp_table, 1,
                                                   absl::MakeSpan(bw_out)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TransformerBlocksTest,
     GqaQkvPrepSupportsTwoWayFusedQkWithSeparateBlockwiseInt8VProj) {
  // Simulates GGUF `Q4_K_M` full-attention layers where `q_proj` and `k_proj`
  // are 4-bit `Q4_K` (`Type::kI4` blockwise affine) while `v_proj` is 6-bit
  // `Q6_K` (`Type::kI8` blockwise symmetric), so Q+K concatenate 2-way and V
  // runs separately.
  constexpr int kBatch = 1;
  constexpr int kSeq = 3;
  constexpr int kHidden = 32;
  constexpr int kHeads = 2;
  constexpr int kKvHeads = 1;
  constexpr int kHeadDim = 8;
  constexpr int kRotaryDim = 4;
  constexpr float kEps = 1e-6f;
  const int q_dim = 2 * kHeads * kHeadDim;  // gated_q_proj = true -> 32
  const int kv_dim = kKvHeads * kHeadDim;   // 8

  const TensorHandle q_w =
      MakeAffineBlockwiseInt4Weight("q_proj", q_dim, kHidden, -0.35f);
  const TensorHandle k_w =
      MakeAffineBlockwiseInt4Weight("k_proj", kv_dim, kHidden, 0.25f);
  const TensorHandle v_w = MakeBlockwiseQ8_0Weight("v_proj", kv_dim, kHidden);

  const Tensor<XnnpackMixinTag> qkv_arr[] = {Tensor<XnnpackMixinTag>(q_w),
                                             Tensor<XnnpackMixinTag>(k_w),
                                             Tensor<XnnpackMixinTag>(v_w)};
  const Tensor<XnnpackMixinTag> qk_arr[] = {Tensor<XnnpackMixinTag>(q_w),
                                            Tensor<XnnpackMixinTag>(k_w)};
  EXPECT_FALSE(
      TryConcatConstantFcWeights(absl::MakeConstSpan(qkv_arr)).has_value());
  const std::optional<Tensor<XnnpackMixinTag>> qk_fused =
      TryConcatConstantFcWeights(absl::MakeConstSpan(qk_arr));
  ASSERT_TRUE(qk_fused.has_value());
  EXPECT_EQ(qk_fused->GetName(), "q_proj+k_proj");
  EXPECT_THAT(qk_fused->GetShape(), ElementsAre(q_dim + kv_dim, kHidden));

  auto run_prep =
      [&](bool use_two_way_qk) -> absl::StatusOr<std::vector<float>> {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {kBatch, kSeq, kHidden}});
    Tensor<XnnpackMixinTag> cos(
        {.name = "cos",
         .type = Type::kFP32,
         .shape = {1, 1, kSeq, kRotaryDim},
         .buffer = std::vector<float>(kSeq * kRotaryDim, 0.8f)});
    Tensor<XnnpackMixinTag> sin(
        {.name = "sin",
         .type = Type::kFP32,
         .shape = {1, 1, kSeq, kRotaryDim},
         .buffer = std::vector<float>(kSeq * kRotaryDim, 0.6f)});
    Tensor<XnnpackMixinTag> q_norm(
        {.name = "q_norm",
         .type = Type::kFP32,
         .shape = {kHeadDim},
         .buffer = std::vector<float>(kHeadDim, 1.1f)});
    Tensor<XnnpackMixinTag> k_norm(
        {.name = "k_norm",
         .type = Type::kFP32,
         .shape = {kHeadDim},
         .buffer = std::vector<float>(kHeadDim, 0.9f)});
    Tensor<XnnpackMixinTag> eps(
        {.name = "eps", .type = Type::kFP32, .shape = {1}, .buffer = kEps});

    Tensor<XnnpackMixinTag> q_raw;
    Tensor<XnnpackMixinTag> k_raw;
    Tensor<XnnpackMixinTag> v_raw =
        FullyConnected(x, Tensor<XnnpackMixinTag>(v_w));
    if (use_two_way_qk) {
      Tensor<XnnpackMixinTag> qk_raw = FullyConnected(x, *qk_fused);
      q_raw = qk_raw;
      k_raw = qk_raw;
    } else {
      q_raw = FullyConnected(x, Tensor<XnnpackMixinTag>(q_w));
      k_raw = FullyConnected(x, Tensor<XnnpackMixinTag>(k_w));
    }
    GqaQkvPrepResult<XnnpackMixinTag> res = GqaQkvPrep(
        q_raw, k_raw, v_raw, q_norm, k_norm, cos, sin, eps, kBatch, kSeq,
        kHeads, kKvHeads, kHeadDim, kRotaryDim, /*gated_q_proj=*/true, kEps);
    Tensor<XnnpackMixinTag> g4d =
        Reshape(res.gate, {kBatch, kHeads, kSeq, kHeadDim});
    Tensor<XnnpackMixinTag> combined =
        Concatenation({res.q, g4d, res.k, res.v}, /*axis=*/1);

    LRT_TENSOR_ASSIGN_OR_RETURN(XnnpackRunner runner,
                                XnnpackRunner::Create({combined}));
    std::vector<float> x_data(kBatch * kSeq * kHidden);
    for (size_t i = 0; i < x_data.size(); ++i) {
      x_data[i] = std::sin(static_cast<float>(i + 1) * 0.37f);
    }
    std::vector<float> out_data(
        kBatch * (2 * kHeads + 2 * kKvHeads) * kSeq * kHeadDim, 0.0f);
    LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(x, x_data));
    LRT_TENSOR_RETURN_IF_ERROR(runner.SetOutput(
        combined, absl::MakeSpan(reinterpret_cast<std::byte*>(out_data.data()),
                                 out_data.size() * sizeof(float))));
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
    return out_data;
  };

  ASSERT_OK_AND_ASSIGN(const std::vector<float> unfused_out, run_prep(false));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> fused_qk_out, run_prep(true));
  EXPECT_THAT(fused_qk_out, Pointwise(FloatNear(1e-5f), unfused_out));

  // Also verify `GqaAttention` end-to-end when `q_proj` and `k_proj` are
  // affine `Type::kI4` and `v_proj` is symmetric `Type::kI8`: `GqaAttention`
  // exercises its 2-way Q+K concatenation fallback + separate V projection and
  // matches unfused `CompositeOpsTestTraits` byte-for-byte within FP32 tol.
  BlocksTestConfig cfg;
  cfg.hidden_size = 32;
  cfg.intermediate_size = 32;
  cfg.num_heads = 2;
  cfg.num_kv_heads = 1;
  cfg.head_dim = 8;
  cfg.rotary_dim = 4;
  LazyTensorMapping w_composite =
      CompositeOpsTestTraits::DeclareWeights(cfg).SyntheticWeights();
  LazyTensorMapping w_decomposed =
      DecomposedOpsTestTraits::DeclareWeights(cfg).SyntheticWeights();
  const TensorHandle l0_q = MakeAffineBlockwiseInt4Weight(
      "l0.q", 2 * cfg.num_heads * cfg.head_dim, cfg.hidden_size, -0.35f);
  const TensorHandle l0_k = MakeAffineBlockwiseInt4Weight(
      "l0.k", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, 0.25f);
  const TensorHandle l0_v = MakeBlockwiseQ8_0Weight(
      "l0.v", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size);
  for (LazyTensorMapping* m : {&w_composite, &w_decomposed}) {
    ABSL_CHECK_OK(m->Set("l0.q", l0_q));
    ABSL_CHECK_OK(m->Set("l0.k", l0_k));
    ABSL_CHECK_OK(m->Set("l0.v", l0_v));
  }
  ASSERT_OK_AND_ASSIGN(
      auto composite_rt,
      TextDecoderRuntime<CompositeOpsTestTraits>::CreateFromWeights(
          cfg, std::move(w_composite), {.max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend<CompositeOpsTestTraits>>(
              XnnpackBackendOptions{.num_threads = 1})));
  ASSERT_OK_AND_ASSIGN(
      auto decomposed_rt,
      TextDecoderRuntime<DecomposedOpsTestTraits>::CreateFromWeights(
          cfg, std::move(w_decomposed), {.max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend<DecomposedOpsTestTraits>>(
              XnnpackBackendOptions{.num_threads = 1})));
  const std::vector<int> tokens = {1, 3, 2, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> comp_logits,
                       composite_rt->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> dec_logits,
                       decomposed_rt->Prefill(tokens));
  EXPECT_THAT(dec_logits, Pointwise(FloatNear(1e-5f), comp_logits));
}

TEST(TransformerBlocksTest, TryConcatConstantFcWeightsSupportsBufferlessStubs) {
  constexpr int kInDim = 32;
  auto q_a = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(8, 0.25f), ZeroPoints{}, /*block_size=*/32,
      /*quantized_dimension=*/0);
  auto q_b = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(4, 0.5f), ZeroPoints{}, /*block_size=*/32,
      /*quantized_dimension=*/0);
  Tensor<> stub_a(TensorInit{.name = "a",
                             .type = Type::kI4,
                             .shape = {8, kInDim},
                             .buffer = nullptr,
                             .quantization = q_a});
  Tensor<> stub_b(TensorInit{.name = "b",
                             .type = Type::kI4,
                             .shape = {4, kInDim},
                             .buffer = nullptr,
                             .quantization = q_b});
  const Tensor<> stubs[] = {stub_a, stub_b};

  std::optional<Tensor<>> fused =
      TryConcatConstantFcWeights(absl::MakeConstSpan(stubs),
                                 /*out_dim_multiple=*/16);
  ASSERT_TRUE(fused.has_value());
  EXPECT_EQ(fused->GetName(), "a+b+zeros4");
  EXPECT_EQ(fused->GetType(), Type::kI4);
  EXPECT_EQ(fused->GetShape(), (Shape{16, kInDim}));
  EXPECT_EQ(fused->GetBufferPtr(), nullptr);
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& fused_q,
      fused->GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_EQ(fused_q.scales.size(), 16u);
  EXPECT_FLOAT_EQ(fused_q.scales[0], 0.25f);
  EXPECT_FLOAT_EQ(fused_q.scales[8], 0.5f);
  EXPECT_FLOAT_EQ(fused_q.scales[12], 1.0f);

  // Rejects unnamed bufferless inputs and mixed buffered/bufferless inputs.
  Tensor<> unnamed_stub(TensorInit{.name = "",
                                   .type = Type::kI4,
                                   .shape = {4, kInDim},
                                   .buffer = nullptr,
                                   .quantization = q_b});
  const Tensor<> unnamed_pair[] = {stub_a, unnamed_stub};
  EXPECT_FALSE(TryConcatConstantFcWeights(absl::MakeConstSpan(unnamed_pair))
                   .has_value());
  ASSERT_OK_AND_ASSIGN(
      TensorHandle real_b_q4,
      QuantizeTensorToQ4_0("b", FcWeight("b", 4, kInDim, 1.f)));
  const Tensor<> mixed_pair[] = {stub_a, Tensor<>(real_b_q4)};
  EXPECT_FALSE(
      TryConcatConstantFcWeights(absl::MakeConstSpan(mixed_pair)).has_value());

  // Bufferless blockwise stubs with empty scales (warm-cache fast path) fuse
  // without allocating dummy scale/zero-point vectors while preserving
  // non-symmetric float zero-point markers.
  auto empty_i2_q = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, ZeroPoints::Float(std::vector<float>{1.0f}),
      /*block_size=*/32, /*quantized_dimension=*/0);
  Tensor<> empty_a(TensorInit{.name = "gate",
                              .type = Type::kI2,
                              .shape = {8, kInDim},
                              .buffer = nullptr,
                              .quantization = empty_i2_q});
  Tensor<> empty_b(TensorInit{.name = "up",
                              .type = Type::kI2,
                              .shape = {4, kInDim},
                              .buffer = nullptr,
                              .quantization = empty_i2_q});
  const Tensor<> empty_stubs[] = {empty_a, empty_b};
  std::optional<Tensor<>> fused_empty =
      TryConcatConstantFcWeights(absl::MakeConstSpan(empty_stubs),
                                 /*out_dim_multiple=*/16);
  ASSERT_TRUE(fused_empty.has_value());
  EXPECT_EQ(fused_empty->GetName(), "gate+up+zeros4");
  EXPECT_EQ(fused_empty->GetBufferPtr(), nullptr);
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& fused_empty_q,
      fused_empty->GetQuantization()->As<const BlockwiseQuantization>());
  EXPECT_TRUE(fused_empty_q.scales.empty());
  EXPECT_FALSE(fused_empty_q.zero_points.IsSymmetric());
  EXPECT_TRUE(fused_empty_q.zero_points.Data<float>().ok());

  // Unmaterialized lazy quantizations also report empty `scales` but are not
  // warm-cache stubs: they must still match the expected block count, and
  // rejecting them must not materialize them.
  int num_materializations = 0;
  auto lazy_wrong_blocks = BlockwiseQuantization::CreateLazily(
      /*block_size=*/32, /*quantized_dimension=*/0, /*num_blocks=*/1,
      [&num_materializations]() {
        ++num_materializations;
        return BlockwiseQuantization::MaterializedBlockwiseParams{
            .scales = std::vector<float>(1, 1.0f)};
      });
  Tensor<> lazy_a(TensorInit{.name = "lazy_a",
                             .type = Type::kI4,
                             .shape = {8, kInDim},
                             .buffer = nullptr,
                             .quantization = lazy_wrong_blocks});
  Tensor<> lazy_b(TensorInit{.name = "lazy_b",
                             .type = Type::kI4,
                             .shape = {4, kInDim},
                             .buffer = nullptr,
                             .quantization = lazy_wrong_blocks});
  const Tensor<> lazy_stubs[] = {lazy_a, lazy_b};
  EXPECT_FALSE(TryConcatConstantFcWeights(absl::MakeConstSpan(lazy_stubs),
                                          /*out_dim_multiple=*/16)
                   .has_value());
  EXPECT_EQ(num_materializations, 0);
}

TEST(TransformerBlocksTest,
     TryConcatConstantFcWeightsFusesBufferlessStubsOnlyIfFilterAllows) {
  constexpr int kInDim = 32;
  auto quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(4, 0.25f), ZeroPoints{}, /*block_size=*/32,
      /*quantized_dimension=*/0);
  Tensor<> stub_a(TensorInit{.name = "a",
                             .type = Type::kI4,
                             .shape = {4, kInDim},
                             .buffer = nullptr,
                             .quantization = quantization});
  Tensor<> stub_b(TensorInit{.name = "b",
                             .type = Type::kI4,
                             .shape = {4, kInDim},
                             .buffer = nullptr,
                             .quantization = quantization});
  const Tensor<> stubs[] = {stub_a, stub_b};

  std::vector<std::string> queried_names;
  {
    BufferlessFcFusionFilter filter([&](absl::string_view fused_name) {
      queried_names.emplace_back(fused_name);
      return false;
    });
    EXPECT_FALSE(
        TryConcatConstantFcWeights(absl::MakeConstSpan(stubs)).has_value());
    {
      BufferlessFcFusionFilter inner(
          [](absl::string_view fused_name) { return fused_name == "a+b"; });
      std::optional<Tensor<>> fused =
          TryConcatConstantFcWeights(absl::MakeConstSpan(stubs));
      ASSERT_TRUE(fused.has_value());
      EXPECT_EQ(fused->GetName(), "a+b");
    }
    EXPECT_FALSE(
        TryConcatConstantFcWeights(absl::MakeConstSpan(stubs)).has_value());
  }
  EXPECT_THAT(queried_names, ElementsAre("a+b", "a+b"));
  // Without a filter, bufferless stubs fuse as before.
  EXPECT_TRUE(
      TryConcatConstantFcWeights(absl::MakeConstSpan(stubs)).has_value());
}

TEST(RmsNormResidualRmsNormTest, OptionalNorm2AndOutputClampMatchFormula) {
  constexpr int kTokens = 2;
  constexpr int kHidden = 8;
  constexpr float kEps = 1e-6f;
  const std::vector<float> x =
      SyntheticRandom(kTokens * kHidden, /*seed=*/31, /*scale=*/2.5f);
  const std::vector<float> res =
      SyntheticRandom(kTokens * kHidden, /*seed=*/32, /*scale=*/2.0f);
  const std::vector<float> g1 =
      SyntheticRandom(kHidden, /*seed=*/33, /*scale=*/1.5f);
  const std::vector<float> g2 =
      SyntheticRandom(kHidden, /*seed=*/34, /*scale=*/1.5f);
  constexpr float kResScale = 0.75f;
  const ActivationClampRange kClamp{-0.4f, 0.55f};

  auto rms_vec = [&](absl::Span<const float> row, absl::Span<const float> g) {
    float sq = 0.0f;
    for (float v : row) sq += v * v;
    const float inv = 1.0f / std::sqrt(sq / kHidden + kEps);
    std::vector<float> out(kHidden);
    for (int i = 0; i < kHidden; ++i) out[i] = row[i] * inv * g[i];
    return out;
  };
  std::vector<float> expected_raw(kTokens * kHidden);
  std::vector<float> expected_norm2_clamped(kTokens * kHidden);
  std::vector<float> expected_norm1_clamped(kTokens * kHidden);
  for (int t = 0; t < kTokens; ++t) {
    const auto n1 =
        rms_vec(absl::MakeConstSpan(x).subspan(t * kHidden, kHidden), g1);
    std::vector<float> h(kHidden);
    for (int i = 0; i < kHidden; ++i) {
      h[i] = (n1[i] + res[t * kHidden + i]) * kResScale;
      expected_raw[t * kHidden + i] = h[i];
      expected_norm1_clamped[t * kHidden + i] =
          std::clamp(h[i], kClamp.min, kClamp.max);
    }
    const auto n2 = rms_vec(h, g2);
    for (int i = 0; i < kHidden; ++i) {
      expected_norm2_clamped[t * kHidden + i] =
          std::clamp(n2[i], kClamp.min, kClamp.max);
    }
  }

  const XnnTensor x_t(TensorInit{
      .name = "x", .type = Type::kFP32, .shape = {1, kTokens, kHidden}});
  const XnnTensor res_t(TensorInit{
      .name = "res", .type = Type::kFP32, .shape = {1, kTokens, kHidden}});
  const XnnTensor g1_t = Constant("g1", {kHidden}, g1);
  const XnnTensor g2_t = Constant("g2", {kHidden}, g2);
  const XnnTensor eps_t = Constant("eps", {1}, {kEps});
  const XnnTensor res_scale_t = Constant("res_scale", {1}, {kResScale});

  auto [clamped_norm2, raw_norm2] =
      RmsNormResidualRmsNorm(x_t, res_t, g1_t, g2_t, eps_t, kEps, res_scale_t,
                             /*emit_residual=*/true, kClamp);
  auto [clamped_no_norm2, raw_no_norm2] = RmsNormResidualRmsNorm(
      x_t, res_t, g1_t, XnnTensor(TensorHandle::Invalid()), eps_t, kEps,
      res_scale_t, /*emit_residual=*/true, kClamp);
  auto [clamped_only, unused_res] =
      RmsNormResidualRmsNorm(x_t, res_t, g1_t, g2_t, eps_t, kEps, res_scale_t,
                             /*emit_residual=*/false, kClamp);
  EXPECT_FALSE(unused_res.GetStatus().ok());

  auto [bad_out, bad_res] = RmsNormResidualRmsNorm(
      x_t, res_t, g1_t, g2_t, eps_t, kEps, XnnTensor(TensorHandle::Invalid()),
      /*emit_residual=*/true, ActivationClampRange{1.0f, -1.0f});
  EXPECT_FALSE(bad_out.GetStatus().ok());
  EXPECT_FALSE(bad_res.GetStatus().ok());

  ASSERT_OK_AND_ASSIGN(
      XnnpackRunner runner,
      XnnpackRunner::Create({clamped_norm2, raw_norm2, clamped_no_norm2,
                             raw_no_norm2, clamped_only}));
  ASSERT_OK(runner.SetInput(x_t, x));
  ASSERT_OK(runner.SetInput(res_t, res));
  ASSERT_OK(runner.Run());

  for (const auto& [tensor, expected] :
       std::vector<std::pair<XnnTensor, std::vector<float>>>{
           {clamped_norm2, expected_norm2_clamped},
           {raw_norm2, expected_raw},
           {clamped_no_norm2, expected_norm1_clamped},
           {raw_no_norm2, expected_raw},
           {clamped_only, expected_norm2_clamped}}) {
    ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> span,
                         runner.ReadOutputAs<float>(tensor));
    EXPECT_THAT(std::vector<float>(span.begin(), span.end()),
                Pointwise(FloatNear(1e-5f), expected));
  }
}

TEST(RmsNormResidualRmsNormTest, CpuResidualScaleKeepsShapeOfX) {
  constexpr int kTokens = 2;
  constexpr int kHidden = 8;
  constexpr float kEps = 1e-6f;
  const std::vector<float> x =
      SyntheticRandom(kTokens * kHidden, /*seed=*/41, /*scale=*/2.0f);
  const std::vector<float> res =
      SyntheticRandom(kTokens * kHidden, /*seed=*/42, /*scale=*/1.5f);
  const std::vector<float> g1 =
      SyntheticRandom(kHidden, /*seed=*/43, /*scale=*/1.5f);
  const std::vector<float> channel_scale =
      SyntheticRandom(kHidden, /*seed=*/44, /*scale=*/1.0f);
  constexpr float kResScale = 0.5f;

  std::vector<float> expected_scalar(kTokens * kHidden);
  std::vector<float> expected_channel(kTokens * kHidden);
  for (int t = 0; t < kTokens; ++t) {
    float sq = 0.0f;
    for (int i = 0; i < kHidden; ++i) {
      sq += x[t * kHidden + i] * x[t * kHidden + i];
    }
    const float inv = 1.0f / std::sqrt(sq / kHidden + kEps);
    for (int i = 0; i < kHidden; ++i) {
      const float h = x[t * kHidden + i] * inv * g1[i] + res[t * kHidden + i];
      expected_scalar[t * kHidden + i] = h * kResScale;
      expected_channel[t * kHidden + i] = h * channel_scale[i];
    }
  }

  // 2-D `x` with a `{1}` scalar and a per-channel `{kHidden}` `residual_scale`.
  const XnnTensor x_t(TensorInit{
      .name = "x", .type = Type::kFP32, .shape = {kTokens, kHidden}});
  const XnnTensor res_t(TensorInit{
      .name = "res", .type = Type::kFP32, .shape = {kTokens, kHidden}});
  const XnnTensor g1_t = Constant("g1", {kHidden}, g1);
  const XnnTensor eps_t = Constant("eps", {1}, {kEps});
  const XnnTensor scalar_t = Constant("scalar_scale", {1}, {kResScale});
  const XnnTensor channel_t =
      Constant("channel_scale", {kHidden}, channel_scale);
  const XnnTensor no_norm2(TensorHandle::Invalid());

  auto [scalar_out, unused_scalar_res] =
      RmsNormResidualRmsNorm(x_t, res_t, g1_t, no_norm2, eps_t, kEps, scalar_t,
                             /*emit_residual=*/false);
  auto [channel_out, unused_channel_res] =
      RmsNormResidualRmsNorm(x_t, res_t, g1_t, no_norm2, eps_t, kEps, channel_t,
                             /*emit_residual=*/false);
  ASSERT_OK(scalar_out.GetStatus());
  ASSERT_OK(channel_out.GetStatus());
  EXPECT_THAT(scalar_out.GetShape(), ElementsAre(kTokens, kHidden));
  EXPECT_THAT(channel_out.GetShape(), ElementsAre(kTokens, kHidden));

  ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                       XnnpackRunner::Create({scalar_out, channel_out}));
  ASSERT_OK(runner.SetInput(x_t, x));
  ASSERT_OK(runner.SetInput(res_t, res));
  ASSERT_OK(runner.Run());
  for (const auto& [tensor, expected] :
       std::vector<std::pair<XnnTensor, std::vector<float>>>{
           {scalar_out, expected_scalar}, {channel_out, expected_channel}}) {
    ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> span,
                         runner.ReadOutputAs<float>(tensor));
    EXPECT_THAT(std::vector<float>(span.begin(), span.end()),
                Pointwise(FloatNear(1e-5f), expected));
  }
}

TEST(RmsNormResidualRmsNormTest, OutputClampKeepsFp16Type) {
  constexpr int kTokens = 2;
  constexpr int kHidden = 8;
  constexpr float kEps = 1e-6f;
  const XnnTensor x_t(TensorInit{
      .name = "x", .type = Type::kFP16, .shape = {1, kTokens, kHidden}});
  const XnnTensor res_t(TensorInit{
      .name = "res", .type = Type::kFP16, .shape = {1, kTokens, kHidden}});
  const XnnTensor g1_t(TensorInit{.name = "g1",
                                  .type = Type::kFP16,
                                  .shape = {kHidden},
                                  .buffer = std::vector<float>(kHidden, 1.0f)});
  const XnnTensor eps_t = Constant("eps", {1}, {kEps});

  auto [clamped, unused_res] = RmsNormResidualRmsNorm(
      x_t, res_t, g1_t, XnnTensor(TensorHandle::Invalid()), eps_t, kEps,
      XnnTensor(TensorHandle::Invalid()), /*emit_residual=*/false,
      ActivationClampRange{-0.4f, 0.55f});
  ASSERT_OK(clamped.GetStatus());
  EXPECT_EQ(clamped.GetType(), Type::kFP16);
  EXPECT_THAT(clamped.GetShape(), ElementsAre(1, kTokens, kHidden));
}

TEST(RmsNormResidualRmsNormTest, PropagatesErrorInputs) {
  constexpr int kHidden = 8;
  constexpr float kEps = 1e-6f;
  const XnnTensor x_t(TensorInit{
      .name = "x", .type = Type::kFP32, .shape = {1, 2, kHidden}});
  const XnnTensor res_t(TensorInit{
      .name = "res", .type = Type::kFP32, .shape = {1, 2, kHidden}});
  const XnnTensor g1_t =
      Constant("g1", {kHidden}, std::vector<float>(kHidden, 1.0f));
  const XnnTensor eps_t = Constant("eps", {1}, {kEps});
  const XnnTensor err_t(TensorHandle(absl::DataLossError("upstream error")));

  auto [bad_x_out, bad_x_res] = RmsNormResidualRmsNorm(
      err_t, res_t, g1_t, XnnTensor(TensorHandle::Invalid()), eps_t, kEps);
  EXPECT_THAT(bad_x_out.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_THAT(bad_x_res.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));

  auto [inv_x_out, inv_x_res] = RmsNormResidualRmsNorm(
      XnnTensor(TensorHandle::Invalid()), res_t, g1_t,
      XnnTensor(TensorHandle::Invalid()), eps_t, kEps);
  EXPECT_FALSE(inv_x_out.GetStatus().ok());
  EXPECT_FALSE(inv_x_res.GetStatus().ok());

  auto [bad_n2_out, bad_n2_res] =
      RmsNormResidualRmsNorm(x_t, res_t, g1_t, err_t, eps_t, kEps);
  EXPECT_THAT(bad_n2_out.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_THAT(bad_n2_res.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));

  auto [bad_rs_out, bad_rs_res] = RmsNormResidualRmsNorm(
      x_t, res_t, g1_t, XnnTensor(TensorHandle::Invalid()), eps_t, kEps, err_t);
  EXPECT_THAT(bad_rs_out.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_THAT(bad_rs_res.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));
  auto [bad_eps_out, bad_eps_res] = RmsNormResidualRmsNorm(
      x_t, res_t, g1_t, XnnTensor(TensorHandle::Invalid()), err_t, kEps);
  EXPECT_THAT(bad_eps_out.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_THAT(bad_eps_res.GetStatus(), StatusIs(absl::StatusCode::kDataLoss));
}

TEST(SliceLeadingRowsConstantFcWeightTest,
     MaterializesLazyBlockwiseQuantization) {
  auto bwq = BlockwiseQuantization::CreateLazily(
      /*block_size=*/32, /*quantized_dimension=*/0, /*num_blocks=*/4,
      []() -> BlockwiseQuantization::MaterializedBlockwiseParams {
        return {.scales = std::vector<float>{0.25f, 0.5f, 0.75f, 1.0f}};
      });
  Tensor<> w(TensorInit{.name = "ple.weight",
                        .type = Type::kI4,
                        .shape = {4, 32},
                        .buffer = std::vector<int4_t>(4 * 16, int4_t{0}),
                        .quantization = bwq});
  std::optional<Tensor<>> sliced =
      SliceLeadingRowsConstantFcWeight(w, /*num_rows=*/2);
  ASSERT_TRUE(sliced.has_value());
  EXPECT_TRUE(bwq->IsMaterialized());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& sliced_q,
      sliced->GetQuantization()->As<const BlockwiseQuantization>());
  EXPECT_THAT(sliced_q.scales, ElementsAre(0.25f, 0.5f));
}

TEST(TransformerBlocksTest,
     GqaAttentionAndGatedMlpApplyStaticActivationClamps) {
  using XnnTensor = Tensor<XnnpackMixinTag>;
  constexpr int kHidden = 4;
  constexpr int kInter = 8;
  constexpr int kHeads = 2;
  constexpr int kKvHeads = 1;
  constexpr int kHeadDim = 2;
  constexpr int kSeq = 2;
  const std::vector<float> x_data = {1.5f,   -2.0f, 0.25f, 3.0f,
                                     -1.25f, 0.75f, 2.5f,  -0.5f};
  const std::vector<float> gate_w(kInter * kHidden, 0.4f);
  const std::vector<float> up_w(kInter * kHidden, -0.3f);
  const std::vector<float> down_w(kHidden * kInter, 0.25f);
  const ActivationClampRange gate_up_clamp{-0.5f, 0.75f};
  const ActivationClampRange down_clamp{-0.2f, 0.35f};

  auto clamp_val = [](float v, ActivationClampRange r) {
    return std::clamp(v, r.min, r.max);
  };
  std::vector<float> expected_mlp(kSeq * kHidden, 0.0f);
  for (int t = 0; t < kSeq; ++t) {
    std::vector<float> hidden(kInter, 0.0f);
    for (int j = 0; j < kInter; ++j) {
      float g = 0.0f;
      float u = 0.0f;
      for (int i = 0; i < kHidden; ++i) {
        const float xi = clamp_val(x_data[t * kHidden + i], gate_up_clamp);
        g += gate_w[j * kHidden + i] * xi;
        u += up_w[j * kHidden + i] * xi;
      }
      hidden[j] = clamp_val(TanhGeluReference(g) * u, down_clamp);
    }
    for (int o = 0; o < kHidden; ++o) {
      for (int j = 0; j < kInter; ++j) {
        expected_mlp[t * kHidden + o] += down_w[o * kInter + j] * hidden[j];
      }
    }
  }

  XnnTensor x_in(TensorInit{.name = "x",
                            .type = Type::kFP32,
                            .shape = {1, kSeq, kHidden},
                            .buffer = x_data});
  XnnTensor g_t(TensorInit{.name = "g",
                           .type = Type::kFP32,
                           .shape = {kInter, kHidden},
                           .buffer = gate_w});
  XnnTensor u_t(TensorInit{.name = "u",
                           .type = Type::kFP32,
                           .shape = {kInter, kHidden},
                           .buffer = up_w});
  XnnTensor d_t(TensorInit{.name = "d",
                           .type = Type::kFP32,
                           .shape = {kHidden, kInter},
                           .buffer = down_w});
  XnnTensor mlp_out = GatedMlp(
      x_in, g_t, u_t, d_t, FFNActivation::kGeluApproximate,
      GatedMlpClamps{.gate_up_input = gate_up_clamp, .down_input = down_clamp});
  ASSERT_OK_AND_ASSIGN(XnnpackRunner mlp_runner,
                       XnnpackRunner::Create({mlp_out}));
  ASSERT_OK(mlp_runner.PrepareRuntime());
  ASSERT_OK(mlp_runner.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> got_mlp,
                       mlp_runner.ReadOutputAs<float>(mlp_out));
  EXPECT_THAT(std::vector<float>(got_mlp.begin(), got_mlp.end()),
              Pointwise(FloatNear(1e-5f), expected_mlp));

  // Verify GqaAttention applies both `qkv_input_clamp` and `o_input_clamp`.
  const std::vector<float> q_w(kHeads * kHeadDim * kHidden, 0.5f);
  const std::vector<float> kv_w(kKvHeads * kHeadDim * kHidden, 0.3f);
  const std::vector<float> o_w(kHidden * kHeads * kHeadDim, 0.4f);
  GqaAttentionWeights<XnnpackMixinTag> attn_w{
      .q_proj = XnnTensor(TensorInit{.name = "q",
                                     .type = Type::kFP32,
                                     .shape = {kHeads * kHeadDim, kHidden},
                                     .buffer = q_w}),
      .k_proj = XnnTensor(TensorInit{.name = "k",
                                     .type = Type::kFP32,
                                     .shape = {kKvHeads * kHeadDim, kHidden},
                                     .buffer = kv_w}),
      .v_proj = XnnTensor(TensorInit{.name = "v",
                                     .type = Type::kFP32,
                                     .shape = {kKvHeads * kHeadDim, kHidden},
                                     .buffer = kv_w}),
      .o_proj = XnnTensor(TensorInit{.name = "o",
                                     .type = Type::kFP32,
                                     .shape = {kHidden, kHeads * kHeadDim},
                                     .buffer = o_w}),
  };
  XnnTensor mask(TensorInit{.name = "mask",
                            .type = Type::kFP32,
                            .shape = {1, 1, kSeq, kSeq},
                            .buffer = std::vector<float>(kSeq * kSeq, 0.0f)});
  XnnTensor rope_cos(
      TensorInit{.type = Type::kFP32,
                 .shape = {1, 1, kSeq, kHeadDim},
                 .buffer = std::vector<float>(kSeq * kHeadDim, 1.0f)});
  XnnTensor rope_sin(
      TensorInit{.type = Type::kFP32,
                 .shape = {1, 1, kSeq, kHeadDim},
                 .buffer = std::vector<float>(kSeq * kHeadDim, 0.0f)});
  XnnTensor k_cache(TensorHandle::Invalid());
  XnnTensor v_cache(TensorHandle::Invalid());
  const ActivationClampRange qkv_clamp{-0.4f, 0.6f};
  const ActivationClampRange o_clamp{-0.1f, 0.15f};
  ASSERT_OK_AND_ASSIGN(
      auto clamped_attn,
      GqaAttention(x_in, mask, rope_cos, rope_sin, k_cache, v_cache,
                   GqaAttentionConfig{.num_attention_heads = kHeads,
                                      .num_key_value_heads = kKvHeads,
                                      .head_dim = kHeadDim,
                                      .qkv_input_clamp = qkv_clamp,
                                      .o_input_clamp = o_clamp},
                   attn_w));
  ASSERT_OK_AND_ASSIGN(
      auto manual_qkv_attn,
      GqaAttention(Clamp(x_in, qkv_clamp.min, qkv_clamp.max), mask, rope_cos,
                   rope_sin, k_cache, v_cache,
                   GqaAttentionConfig{.num_attention_heads = kHeads,
                                      .num_key_value_heads = kKvHeads,
                                      .head_dim = kHeadDim},
                   attn_w));
  ASSERT_OK_AND_ASSIGN(
      XnnpackRunner attn_runner,
      XnnpackRunner::Create({clamped_attn.output, manual_qkv_attn.output}));
  ASSERT_OK(attn_runner.PrepareRuntime());
  ASSERT_OK(attn_runner.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> got_clamped,
                       attn_runner.ReadOutputAs<float>(clamped_attn.output));
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> got_manual_qkv,
                       attn_runner.ReadOutputAs<float>(manual_qkv_attn.output));
  // Each channel of `o_proj` input is clamped to `[-0.1, 0.15]` with 4 inputs
  // weighted by 0.4, so every output element stays within `4 * 0.4 * [-0.1,
  // 0.15]`, strictly tighter than the unclamped `o_proj` output.
  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < got_clamped.size(); ++i) {
    EXPECT_GE(got_clamped.data()[i], 4 * 0.4f * o_clamp.min - 1e-5f);
    EXPECT_LE(got_clamped.data()[i], 4 * 0.4f * o_clamp.max + 1e-5f);
    max_abs_diff = std::max(max_abs_diff, std::abs(got_clamped.data()[i] -
                                                   got_manual_qkv.data()[i]));
  }
  EXPECT_GT(max_abs_diff, 1e-2f);

  EXPECT_THAT(
      GqaAttention(x_in, mask, rope_cos, rope_sin, k_cache, v_cache,
                   GqaAttentionConfig{
                       .num_attention_heads = kHeads,
                       .num_key_value_heads = kKvHeads,
                       .head_dim = kHeadDim,
                       .qkv_input_clamp = ActivationClampRange{1.0f, -1.0f}},
                   attn_w),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      GqaAttention(x_in, mask, rope_cos, rope_sin, k_cache, v_cache,
                   GqaAttentionConfig{
                       .num_attention_heads = kHeads,
                       .num_key_value_heads = kKvHeads,
                       .head_dim = kHeadDim,
                       .o_input_clamp = ActivationClampRange{1.0f, -1.0f}},
                   attn_w),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TransformerBlocksTest,
     SlicesAndSplitsInt2SubblockExpertWeightsWithYnnpackParity) {
  constexpr int kExperts = 3;
  constexpr int kInter = 4;
  constexpr int kHidden = 32;
  constexpr int kBlockSize = 16;
  constexpr int kTotalRows = kExperts * 2 * kInter;
  constexpr int kBlocksPerRow = kHidden / kBlockSize;

  std::vector<int8_t> q_vals(kTotalRows * kHidden);
  for (int i = 0; i < kTotalRows * kHidden; ++i) {
    q_vals[i] = static_cast<int8_t>(((i * 5 + 3) % 4) - 2);
  }
  std::vector<int2_t> packed((q_vals.size() + 3) / 4);
  for (size_t i = 0; i < q_vals.size(); ++i) {
    switch (i & 3) {
      case 0:
        packed[i >> 2].a = q_vals[i];
        break;
      case 1:
        packed[i >> 2].b = q_vals[i];
        break;
      case 2:
        packed[i >> 2].c = q_vals[i];
        break;
      case 3:
        packed[i >> 2].d = q_vals[i];
        break;
    }
  }
  std::vector<float> scales(kTotalRows * kBlocksPerRow);
  std::vector<float> float_zps(kTotalRows * kBlocksPerRow);
  for (int b = 0; b < kTotalRows * kBlocksPerRow; ++b) {
    scales[b] = 0.025f * static_cast<float>((b % 5) + 1);
    float_zps[b] = -0.6f + 0.3f * static_cast<float>(b % 4);
  }
  TensorHandle fused_i2_th(
      TensorInit{.name = "fused_gate_up_i2",
                 .type = Type::kI2,
                 .shape = {kTotalRows, kHidden},
                 .buffer = OwningCpuBuffer::Copy<Type::kI2>(packed),
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     scales, ZeroPoints::Float(float_zps), kBlockSize,
                     /*quantized_dimension=*/0)});

  Tensor<YnnpackMixinTag> fused_i2(fused_i2_th);
  auto split = SplitFusedGateUpConstantFcWeights(fused_i2, kExperts);
  ASSERT_TRUE(split.has_value());
  auto gate_exps = SliceConstantFcWeights(split->first, kExperts);
  auto up_exps = SliceConstantFcWeights(split->second, kExperts);
  ASSERT_TRUE(gate_exps.has_value());
  ASSERT_TRUE(up_exps.has_value());
  ASSERT_EQ(gate_exps->size(), static_cast<size_t>(kExperts));
  ASSERT_EQ(up_exps->size(), static_cast<size_t>(kExperts));

  std::vector<float> x_vals(2 * kHidden);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = 0.1f * static_cast<float>(static_cast<int>(i % 9) - 4);
  }
  Tensor<YnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {2, kHidden}});
  Tensor<YnnpackMixinTag> y =
      GatedMlp(x, (*gate_exps)[1], (*up_exps)[1],
               Tensor<YnnpackMixinTag>(TensorInit{
                   .name = "down",
                   .type = Type::kFP32,
                   .shape = {kHidden, kInter},
                   .buffer = std::vector<float>(kHidden * kInter, 0.125f)}));
  TensorHandle out_h(y);
  ASSERT_OK_AND_ASSIGN(YnnpackRunner runner, YnnpackRunner::Create({out_h}));
  ASSERT_OK(runner.SetInput(TensorHandle(x), x_vals));
  ASSERT_OK(runner.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> ynn_out,
                       runner.ReadOutputAs<float>(out_h));

  // Compare against an exact FP32 dequantized reference for expert 1.
  auto deq_exp = [&](int exp_row_start) {
    std::vector<float> w(kInter * kHidden);
    for (int r = 0; r < kInter; ++r) {
      const int src_r = exp_row_start + r;
      for (int c = 0; c < kHidden; ++c) {
        const int blk = src_r * kBlocksPerRow + (c / kBlockSize);
        w[r * kHidden + c] =
            scales[blk] *
            (static_cast<float>(q_vals[src_r * kHidden + c]) - float_zps[blk]);
      }
    }
    return w;
  };
  const std::vector<float> gate_ref = deq_exp(1 * 2 * kInter);
  const std::vector<float> up_ref = deq_exp(1 * 2 * kInter + kInter);
  std::vector<float> expected(2 * kHidden, 0.0f);
  for (int m = 0; m < 2; ++m) {
    float hidden_sum = 0.0f;
    for (int j = 0; j < kInter; ++j) {
      float g = 0.0f;
      float u = 0.0f;
      for (int c = 0; c < kHidden; ++c) {
        g += x_vals[m * kHidden + c] * gate_ref[j * kHidden + c];
        u += x_vals[m * kHidden + c] * up_ref[j * kHidden + c];
      }
      const float silu_g = g / (1.0f + std::exp(-g));
      hidden_sum += silu_g * u * 0.125f;
    }
    for (int d = 0; d < kHidden; ++d) {
      expected[m * kHidden + d] = hidden_sum;
    }
  }
  EXPECT_THAT(ynn_out, Pointwise(FloatNear(1e-5f), expected));

  // Reject sub-byte `Type::kI2` slices whose element count per expert is not a
  // multiple of 4 (`elems_per_exp = 1 * 2 = 2`).
  Tensor<> unaligned_i2(
      TensorInit{.name = "unaligned_i2",
                 .type = Type::kI2,
                 .shape = {2, 2},
                 .buffer = OwningCpuBuffer::Allocate<Type::kI2>(4)});
  EXPECT_FALSE(
      SliceConstantFcWeights(unaligned_i2, /*num_experts=*/2).has_value());
}

TEST(TransformerBlocksTest,
     ScopedEmitFusedSparseMoeOpEmitsFusedOpAndRestoresFlag) {
  constexpr int kExperts = 2;
  constexpr int kTopK = 1;
  constexpr int kHidden = 4;
  constexpr int kInter = 4;

  auto make_inputs = [&]() {
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, 2, kHidden}});
    SparseMoeGatedMlpWeights<XnnpackMixinTag> w;
    w.router_gate = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "router",
                   .type = Type::kFP32,
                   .shape = {kExperts, kHidden},
                   .buffer = std::vector<float>(kExperts * kHidden, 0.1f)});
    w.gate_exps = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "gate_up",
                   .type = Type::kFP32,
                   .shape = {kExperts * 2 * kInter, kHidden},
                   .buffer = std::vector<float>(kExperts * 2 * kInter * kHidden,
                                                0.1f)});
    w.down_exps = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "down",
                   .type = Type::kFP32,
                   .shape = {kExperts * kHidden, kInter},
                   .buffer = std::vector<float>(kExperts * kHidden * kInter,
                                                0.1f)});
    SparseMoeGatedMlpConfig cfg{
        .num_experts = kExperts,
        .num_experts_per_tok = kTopK,
        .hidden_size = kHidden,
        .moe_intermediate_size = kInter,
        .use_sigmoid_gating = false,
        .activation = FFNActivation::kGeluApproximate,
    };
    return std::make_tuple(std::move(x), std::move(w), cfg);
  };

  auto count_fused_moe = [&](const TensorHandle& out) {
    std::vector<graph::Tensor> stack = {out.GetRaw()};
    std::vector<const graph::Operation*> visited;
    int count = 0;
    const graph::SparseMoeGatedMlpOperation* found = nullptr;
    while (!stack.empty()) {
      graph::Tensor cur = stack.back();
      stack.pop_back();
      auto prod_or = graph::GetProducer(cur);
      if (!prod_or.ok() || *prod_or == nullptr) continue;
      const graph::Operation* op = prod_or->get();
      if (std::find(visited.begin(), visited.end(), op) != visited.end()) {
        continue;
      }
      visited.push_back(op);
      if (const auto* moe_op =
              dynamic_cast<const graph::SparseMoeGatedMlpOperation*>(op);
          moe_op != nullptr) {
        ++count;
        found = moe_op;
      }
      for (const graph::Tensor& in : op->inputs) {
        stack.push_back(in);
      }
    }
    return std::make_pair(count, found);
  };

  EXPECT_FALSE(ScopedEmitFusedSparseMoeOp::IsEnabled());
  {
    ScopedEmitFusedSparseMoeOp scope(true);
    EXPECT_TRUE(ScopedEmitFusedSparseMoeOp::IsEnabled());
    {
      ScopedEmitFusedSparseMoeOp nested_off(false);
      EXPECT_FALSE(ScopedEmitFusedSparseMoeOp::IsEnabled());
    }
    EXPECT_TRUE(ScopedEmitFusedSparseMoeOp::IsEnabled());

    auto [x, w, cfg] = make_inputs();
    TensorHandle out(SparseMoeGatedMlp(x, cfg, w));
    auto [count, moe_op] = count_fused_moe(out);
    EXPECT_EQ(count, 1);
    ASSERT_NE(moe_op, nullptr);
    EXPECT_TRUE(moe_op->use_gelu);
    ASSERT_GE(moe_op->inputs.size(), 5);
    EXPECT_EQ(moe_op->inputs[2], moe_op->inputs[3]);
    ASSERT_NE(moe_op->scope, nullptr);
    EXPECT_EQ(moe_op->scope->GetIntAttr("fused_gate_up"), 1);

    // Non-Invalid error tensors on `up_exps` must propagate instead of falling
    // back to fused mode.
    auto [x_err, w_err, cfg_err] = make_inputs();
    w_err.up_exps =
        Tensor<XnnpackMixinTag>(absl::DataLossError("missing up_exps"));
    EXPECT_THAT(SparseMoeGatedMlp(x_err, cfg_err, w_err).GetStatus(),
                StatusIs(absl::StatusCode::kDataLoss));

    // Error tensors on `gate_exps` must propagate in fused mode.
    auto [x_gate_err, w_gate_err, cfg_gate_err] = make_inputs();
    w_gate_err.gate_exps =
        Tensor<XnnpackMixinTag>(absl::DataLossError("bad gate_exps"));
    EXPECT_THAT(
        SparseMoeGatedMlp(x_gate_err, cfg_gate_err, w_gate_err).GetStatus(),
        StatusIs(absl::StatusCode::kDataLoss));

    // Separate `gate_exps` + `up_exps` while `ScopedEmitFusedSparseMoeOp` is
    // active must set `fused_gate_up == 0`, bind `up_exps`, keep
    // `inputs[2] != inputs[3]`, and populate all MoE scope attributes.
    auto [x_sep, w_sep, cfg_sep] = make_inputs();
    w_sep.gate_exps = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "sep_gate",
                   .type = Type::kFP32,
                   .shape = {kExperts * kInter, kHidden},
                   .buffer = std::vector<float>(kExperts * kInter * kHidden,
                                                0.1f)});
    w_sep.up_exps = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "sep_up",
                   .type = Type::kFP32,
                   .shape = {kExperts * kInter, kHidden},
                   .buffer = std::vector<float>(kExperts * kInter * kHidden,
                                                0.2f)});
    cfg_sep.use_sigmoid_gating = true;
    cfg_sep.norm_topk_prob = false;
    cfg_sep.norm_eps = 1e-5f;
    cfg_sep.routed_scaling_factor = 0.5f;
    TensorHandle out_sep(SparseMoeGatedMlp(x_sep, cfg_sep, w_sep));
    auto [sep_count, sep_op] = count_fused_moe(out_sep);
    EXPECT_EQ(sep_count, 1);
    ASSERT_NE(sep_op, nullptr);
    EXPECT_EQ(sep_op->inputs[2], w_sep.gate_exps.GetRaw());
    EXPECT_EQ(sep_op->inputs[3], w_sep.up_exps.GetRaw());
    EXPECT_NE(sep_op->inputs[2], sep_op->inputs[3]);
    ASSERT_NE(sep_op->scope, nullptr);
    EXPECT_EQ(sep_op->scope->GetIntAttr("fused_gate_up"), 0);
    EXPECT_EQ(sep_op->scope->GetIntAttr("num_experts"), kExperts);
    EXPECT_EQ(sep_op->scope->GetIntAttr("num_experts_per_tok"), kTopK);
    EXPECT_EQ(sep_op->scope->GetIntAttr("hidden_size"), kHidden);
    EXPECT_EQ(sep_op->scope->GetIntAttr("moe_intermediate_size"), kInter);
    EXPECT_EQ(sep_op->scope->GetIntAttr("use_sigmoid_gating"), 1);
    EXPECT_EQ(sep_op->scope->GetIntAttr("norm_topk_prob"), 0);
    EXPECT_EQ(sep_op->scope->GetIntAttr("use_gelu"), 1);
    EXPECT_THAT(sep_op->scope->GetFloatAttr("norm_eps"),
                ::testing::Optional(::testing::DoubleEq(1e-5f)));
    EXPECT_THAT(sep_op->scope->GetFloatAttr("routed_scaling_factor"),
                ::testing::Optional(::testing::DoubleEq(0.5)));
    EXPECT_EQ(sep_op->scope->GetBoundaryTensor("up_exps"),
              w_sep.up_exps.GetRaw());

    // Shared experts live outside `sparse_moe_gated_mlp` so single-op scope
    // lowerers see only `SparseMoeGatedMlpOperation` with `output` bound to the
    // routed output.
    auto [x_shared, w_shared, cfg_shared] = make_inputs();
    w_shared.shared_gate = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "shared_gate",
                   .type = Type::kFP32,
                   .shape = {kInter, kHidden},
                   .buffer = std::vector<float>(kInter * kHidden, 0.1f)});
    w_shared.shared_up = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "shared_up",
                   .type = Type::kFP32,
                   .shape = {kInter, kHidden},
                   .buffer = std::vector<float>(kInter * kHidden, 0.1f)});
    w_shared.shared_down = Tensor<XnnpackMixinTag>(
        TensorInit{.name = "shared_down",
                   .type = Type::kFP32,
                   .shape = {kHidden, kInter},
                   .buffer = std::vector<float>(kHidden * kInter, 0.1f)});
    TensorHandle out_shared(SparseMoeGatedMlp(x_shared, cfg_shared, w_shared));
    auto [shared_count, shared_op] = count_fused_moe(out_shared);
    EXPECT_EQ(shared_count, 1);
    ASSERT_NE(shared_op, nullptr);
    ASSERT_NE(shared_op->scope, nullptr);
    ASSERT_OK_AND_ASSIGN(const std::vector<graph::Tensor> shared_op_outs,
                         graph::GetOutputs(*shared_op));
    ASSERT_EQ(shared_op_outs.size(), 1);
    EXPECT_NE(shared_op->scope->GetBoundaryTensor("output"),
              out_shared.GetRaw());
    EXPECT_EQ(shared_op->scope->GetBoundaryTensor("output"),
              shared_op_outs[0]);

    // Fused gate_exps must have `[2 * num_experts * moe_inter, hidden_size]`.
    auto [x_bad_shape, w_bad_shape, cfg_bad_shape] = make_inputs();
    w_bad_shape.gate_exps = Tensor<XnnpackMixinTag>(TensorInit{
        .name = "unsplit_gate",
        .type = Type::kFP32,
        .shape = {kExperts * kInter, kHidden},
        .buffer = std::vector<float>(kExperts * kInter * kHidden, 0.1f)});
    EXPECT_THAT(
        SparseMoeGatedMlp(x_bad_shape, cfg_bad_shape, w_bad_shape).GetStatus(),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }
  EXPECT_FALSE(ScopedEmitFusedSparseMoeOp::IsEnabled());

  // Omitting `up_exps` when fused lowering is disabled must return an error.
  {
    auto [x_missing, w_missing, cfg_missing] = make_inputs();
    EXPECT_THAT(
        SparseMoeGatedMlp(x_missing, cfg_missing, w_missing).GetStatus(),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Default decomposed path requires separate `gate_exps` and `up_exps`.
  auto [x2, w2, cfg2] = make_inputs();
  w2.gate_exps = Tensor<XnnpackMixinTag>(
      TensorInit{.name = "gate",
                 .type = Type::kFP32,
                 .shape = {kExperts * kInter, kHidden},
                 .buffer = std::vector<float>(kExperts * kInter * kHidden,
                                              0.1f)});
  w2.up_exps = Tensor<XnnpackMixinTag>(
      TensorInit{.name = "up",
                 .type = Type::kFP32,
                 .shape = {kExperts * kInter, kHidden},
                 .buffer = std::vector<float>(kExperts * kInter * kHidden,
                                              0.1f)});
  TensorHandle out2(SparseMoeGatedMlp(x2, cfg2, w2));
  EXPECT_EQ(count_fused_moe(out2).first, 0);
}
// A host buffer over caller-owned bytes that counts
// `ReleaseMaterializedData()` calls.
class ReleaseCountingBuffer final : public SpanCpuBuffer {
 public:
  explicit ReleaseCountingBuffer(const std::vector<std::byte>& bytes)
      : SpanCpuBuffer(bytes.data(), bytes.size()) {}
  void ReleaseMaterializedData() override { ++releases_; }
  int releases() const { return releases_; }

 private:
  int releases_ = 0;
};

TEST(TransformerBlocksTest, Flatten3dConstantFcWeightOnlyFlattensLeaves) {
  constexpr int kExperts = 2;
  constexpr int kRows = 4;
  constexpr int kCols = 32;
  // Constant leaf with a buffer: flattened, keeping its buffer.
  Tensor<> weight_2d(FcWeight("w", kExperts * kRows, kCols, 0.5f));
  Tensor<> weight_3d(TensorInit{
      .name = "w",
      .type = Type::kFP32,
      .shape = {kExperts, kRows, kCols},
      .buffer = weight_2d.GetBufferPtr(),
  });
  const Tensor<> flat = Flatten3dConstantFcWeight(weight_3d);
  EXPECT_EQ(flat.GetShape(), (Shape{kExperts * kRows, kCols}));
  EXPECT_EQ(flat.GetBufferPtr(), weight_2d.GetBufferPtr());
  // 2D weights are returned unchanged.
  EXPECT_TRUE(Flatten3dConstantFcWeight(weight_2d) == weight_2d);

  // Named bufferless leaf (cached weight stub): flattened.
  Tensor<> stub_3d(TensorInit{.name = "stub",
                              .type = Type::kI4,
                              .shape = {kExperts, kRows, kCols},
                              .buffer = nullptr});
  const Tensor<> flat_stub = Flatten3dConstantFcWeight(stub_3d);
  EXPECT_EQ(flat_stub.GetShape(), (Shape{kExperts * kRows, kCols}));
  EXPECT_EQ(flat_stub.GetName(), "stub");
  EXPECT_EQ(flat_stub.GetBufferPtr(), nullptr);

  // Unnamed bufferless tensors and produced tensors are kept as is.
  Tensor<> unnamed_3d(TensorInit{.type = Type::kFP32,
                                 .shape = {kExperts, kRows, kCols},
                                 .buffer = nullptr});
  EXPECT_TRUE(Flatten3dConstantFcWeight(unnamed_3d) == unnamed_3d);
  Tensor<> produced = Reshape(weight_2d, {kExperts, kRows, kCols});
  EXPECT_TRUE(Flatten3dConstantFcWeight(produced) == produced);
}

TEST(TransformerBlocksTest, SplitFusedGateUpSplitsBufferlessStubs) {
  constexpr int kExperts = 2;
  constexpr int kInter = 4;
  constexpr int kHidden = 64;
  constexpr int kRows = kExperts * 2 * kInter;

  // Per-channel stub with asymmetric integer zero points.
  auto pcq = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>(kRows, 0.5f),
      ZeroPoints::Int(std::vector<int64_t>(kRows, 3)),
      /*quantized_dimension=*/0);
  Tensor<> pc_stub(TensorInit{.name = "gu",
                              .type = Type::kI8,
                              .shape = {kExperts, 2 * kInter, kHidden},
                              .buffer = nullptr,
                              .quantization = pcq});
  auto split = SplitFusedGateUpConstantFcWeights(pc_stub, kExperts);
  ASSERT_TRUE(split.has_value());
  EXPECT_EQ(split->first.GetName(), "gu.gate");
  EXPECT_EQ(split->second.GetName(), "gu.up");
  EXPECT_EQ(split->first.GetShape(), (Shape{kExperts * kInter, kHidden}));
  EXPECT_EQ(split->first.GetBufferPtr(), nullptr);
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& gate_pcq,
      split->first.GetQuantization()->As<const PerChannelAffineQuantization>());
  EXPECT_EQ(gate_pcq.scales.size(), static_cast<size_t>(kExperts * kInter));
  EXPECT_FALSE(gate_pcq.zero_points.IsSymmetric());

  // Blockwise stub keeps `block_size` and the pre-sanitized flag, without
  // allocating scales.
  auto bwq = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(kRows * (kHidden / 32), 0.25f), ZeroPoints{},
      /*block_size=*/32, /*quantized_dimension=*/0);
  bwq->SetPreSanitized(true);
  Tensor<> bw_stub(TensorInit{.name = "gu_bw",
                              .type = Type::kI4,
                              .shape = {kRows, kHidden},
                              .buffer = nullptr,
                              .quantization = bwq});
  auto bw_split = SplitFusedGateUpConstantFcWeights(bw_stub, kExperts);
  ASSERT_TRUE(bw_split.has_value());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& up_bwq,
      bw_split->second.GetQuantization()->As<const BlockwiseQuantization>());
  EXPECT_EQ(up_bwq.block_size, 32);
  EXPECT_TRUE(up_bwq.scales.empty());
  EXPECT_TRUE(up_bwq.IsPreSanitized());

  // `BufferlessFcFusionFilter` must allow both halves.
  {
    BufferlessFcFusionFilter deny_up(
        [](absl::string_view name) { return name == "gu_bw.gate"; });
    EXPECT_FALSE(
        SplitFusedGateUpConstantFcWeights(bw_stub, kExperts).has_value());
  }
  {
    BufferlessFcFusionFilter allow_both([](absl::string_view name) {
      return name == "gu_bw.gate" || name == "gu_bw.up";
    });
    EXPECT_TRUE(
        SplitFusedGateUpConstantFcWeights(bw_stub, kExperts).has_value());
  }

  // Unnamed or produced bufferless tensors can't become stubs.
  Tensor<> unnamed(TensorInit{.type = Type::kI4,
                              .shape = {kRows, kHidden},
                              .buffer = nullptr,
                              .quantization = bwq});
  EXPECT_FALSE(
      SplitFusedGateUpConstantFcWeights(unnamed, kExperts).has_value());
  Tensor<> produced = Reshape(Tensor<>(FcWeight("x", kRows, kHidden, 1.f)),
                              {kRows, kHidden});
  EXPECT_FALSE(
      SplitFusedGateUpConstantFcWeights(produced, kExperts).has_value());
}

TEST(TransformerBlocksTest, SplitFusedGateUpCopiesAndOptionallyEvictsSource) {
  constexpr int kExperts = 2;
  constexpr int kInter = 2;
  constexpr int kHidden = 64;
  constexpr int kBlock = 32;
  constexpr int kRows = kExperts * 2 * kInter;
  constexpr int kBlocksPerRow = kHidden / kBlock;
  constexpr int kBlocksPerHalf = kInter * kBlocksPerRow;

  auto make_weight = [&](const std::string& name,
                         const std::vector<std::byte>& bytes,
                         std::shared_ptr<ReleaseCountingBuffer>* buffer) {
    std::vector<float> scales(kRows * kBlocksPerRow);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = 0.01f * (i + 1);
    auto quant = std::make_shared<BlockwiseQuantization>(
        std::move(scales), ZeroPoints{}, kBlock, /*quantized_dimension=*/0);
    quant->SetPreSanitized(true);
    *buffer = std::make_shared<ReleaseCountingBuffer>(bytes);
    return Tensor<>(TensorInit{.name = name,
                               .type = Type::kI8,
                               .shape = {kRows, kHidden},
                               .buffer = *buffer,
                               .quantization = quant});
  };
  std::vector<std::byte> bytes(kRows * kHidden);
  for (size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::byte>(i % 251);
  }

  // Without `release_source`, the source keeps its materialized data.
  std::shared_ptr<ReleaseCountingBuffer> kept_buffer;
  Tensor<> kept = make_weight("gu_kept", bytes, &kept_buffer);
  auto split = SplitFusedGateUpConstantFcWeights(kept, kExperts);
  ASSERT_TRUE(split.has_value());
  EXPECT_EQ(kept_buffer->releases(), 0);
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& gate_q,
      split->first.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& up_q,
      split->second.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_EQ(gate_q.scales.size(), static_cast<size_t>(kExperts) *
                                      kBlocksPerHalf);
  EXPECT_TRUE(gate_q.IsPreSanitized());
  EXPECT_TRUE(up_q.IsPreSanitized());
  // Expert 0's up rows follow its gate rows in the fused layout.
  EXPECT_FLOAT_EQ(gate_q.scales[0], 0.01f);
  EXPECT_FLOAT_EQ(up_q.scales[0], 0.01f * (kBlocksPerHalf + 1));
  {
    LockedBufferSpan<const std::byte> up_bytes =
        split->second.GetBufferPtr()->Lock();
    EXPECT_EQ(up_bytes.data()[0], bytes[kInter * kHidden]);
  }

  // With `release_source`, the source is evicted; repeated splits of the
  // same source (from any mixin type) reuse the cached halves and still honor
  // `release_source`.
  std::shared_ptr<ReleaseCountingBuffer> evicted_buffer;
  Tensor<> evicted = make_weight("gu_evicted", bytes, &evicted_buffer);
  std::weak_ptr<Buffer> gate_buffer;
  {
    auto first = SplitFusedGateUpConstantFcWeights(evicted, kExperts,
                                                   /*release_source=*/true);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(evicted_buffer->releases(), 1);
    gate_buffer = first->first.GetBufferPtr();
    auto again = SplitFusedGateUpConstantFcWeights(
        XnnTensor(evicted), kExperts, /*release_source=*/true);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(evicted_buffer->releases(), 2);
    EXPECT_TRUE(static_cast<const TensorHandle&>(again->first) ==
                first->first);
    EXPECT_TRUE(static_cast<const TensorHandle&>(again->second) ==
                first->second);
  }
  // The cache only holds weak references: once callers drop the halves, their
  // buffers are freed even though the source is still alive.
  EXPECT_TRUE(gate_buffer.expired());
  auto rebuilt = SplitFusedGateUpConstantFcWeights(evicted, kExperts);
  ASSERT_TRUE(rebuilt.has_value());
  EXPECT_NE(rebuilt->first.GetBufferPtr(), nullptr);

  // `release_source` also releases lazy blockwise parameters even when the
  // source buffer doesn't own them (e.g. safetensors mmap views).
  auto lazy_quant = BlockwiseQuantization::CreateLazily(
      kBlock, /*quantized_dimension=*/0, kRows * kBlocksPerRow, [&] {
        return BlockwiseQuantization::MaterializedBlockwiseParams{
            .scales = std::vector<float>(kRows * kBlocksPerRow, 0.5f)};
      });
  auto lazy_buffer = std::make_shared<ReleaseCountingBuffer>(bytes);
  Tensor<> lazy(TensorInit{.name = "gu_lazy",
                           .type = Type::kI8,
                           .shape = {kRows, kHidden},
                           .buffer = lazy_buffer,
                           .quantization = lazy_quant});
  auto lazy_split = SplitFusedGateUpConstantFcWeights(lazy, kExperts,
                                                      /*release_source=*/true);
  ASSERT_TRUE(lazy_split.has_value());
  EXPECT_EQ(lazy_buffer->releases(), 1);
  EXPECT_FALSE(lazy_quant->IsMaterialized());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& lazy_gate_q,
      lazy_split->first.GetQuantization()->As<const BlockwiseQuantization>());
  EXPECT_FLOAT_EQ(lazy_gate_q.scales[0], 0.5f);
}

TEST(TryConcatConstantFcWeightsTest, LazyConcatHashIncludesZeroPointTypeAndCount) {
  constexpr int kRows = 4;
  constexpr int kCols = 32;
  constexpr int kBlock = 32;
  std::vector<std::byte> bytes(kRows * kCols, std::byte{0x11});
  auto make_lazy = [&](absl::string_view name, std::vector<float> fzps) {
    auto buf = std::make_shared<ReleaseCountingBuffer>(bytes);
    auto quant = BlockwiseQuantization::CreateLazily(
        kBlock, /*quantized_dimension=*/0, kRows,
        [fzps = std::move(fzps)]() {
          return BlockwiseQuantization::MaterializedBlockwiseParams{
              .scales = std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f},
              .float_zero_points = fzps};
        },
        BlockwiseQuantization::LazyOptions{
            .zero_points = BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat});
    return Tensor<>(TensorInit{.name = std::string(name),
                               .type = Type::kI8,
                               .shape = {kRows, kCols},
                               .buffer = std::move(buf),
                               .quantization = std::move(quant)});
  };
  auto hash_bytes = [](const Buffer& buf) {
    uint64_t state = 0xcbf29ce484222325ULL;
    buf.HashDeterministicContent(
        [](uint64_t* st, const std::byte* data, size_t n) {
          for (size_t i = 0; i < n; ++i) {
            *st ^= static_cast<uint64_t>(data[i]);
            *st *= 0x100000001b3ULL;
          }
        },
        &state);
    return state;
  };
  auto hash_stream_len = [](const Buffer& buf) {
    uint64_t total = 0;
    buf.HashDeterministicContent(
        [](uint64_t* st, const std::byte*, size_t n) { *st += n; }, &total);
    return total;
  };
  const Tensor<> f_pair[] = {make_lazy("fa", {0.0f, 0.0f, 0.0f, 0.0f}),
                             make_lazy("fb", {0.0f, 0.0f, 0.0f, 0.0f})};
  const Tensor<> s_pair[] = {make_lazy("fa", {}), make_lazy("fb", {})};
  std::optional<Tensor<>> fused_f =
      TryConcatConstantFcWeights(absl::MakeConstSpan(f_pair));
  std::optional<Tensor<>> fused_s =
      TryConcatConstantFcWeights(absl::MakeConstSpan(s_pair));
  ASSERT_TRUE(fused_f.has_value());
  ASSERT_TRUE(fused_s.has_value());
  EXPECT_NE(hash_bytes(*fused_f->GetBufferPtr()),
            hash_bytes(*fused_s->GetBufferPtr()));
  // Verify exact framed byte counts: 32-byte header + per-part (part_out, raw,
  // scale_count, scales, zp_tag, zp_count, zero-point bytes).
  constexpr uint64_t kHeaderBytes = 6 * sizeof(int32_t) + sizeof(uint64_t);
  constexpr uint64_t kPartBaseBytes =
      sizeof(int32_t) + kRows * kCols + sizeof(uint64_t) +
      kRows * sizeof(float) + sizeof(uint8_t) + sizeof(uint64_t);
  EXPECT_EQ(hash_stream_len(*fused_s->GetBufferPtr()),
            kHeaderBytes + 2 * kPartBaseBytes);
  EXPECT_EQ(hash_stream_len(*fused_f->GetBufferPtr()),
            kHeaderBytes + 2 * (kPartBaseBytes + kRows * sizeof(float)));

  // Eager `ZeroPoints::Int({0})` (symmetric uniform `int64_t`) paired with a
  // lazy sibling exercises the `int64_t` `zp_tag` / `zp_count` framing branch
  // (`ConcatConstantFcWeights` requires `out_dim % 4 == 0`, so `kRows = 4`
  // blocks are used).
  auto make_eager_four = [&](absl::string_view name, ZeroPoints zp) {
    auto buf = std::make_shared<ReleaseCountingBuffer>(bytes);
    auto quant = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f}, std::move(zp), kBlock,
        /*quantized_dimension=*/0);
    return Tensor<>(TensorInit{.name = std::string(name),
                               .type = Type::kI8,
                               .shape = {kRows, kCols},
                               .buffer = std::move(buf),
                               .quantization = std::move(quant)});
  };
  const Tensor<> int_pair[] = {make_eager_four("ea", ZeroPoints::Int({0})),
                               make_lazy("eb", {})};
  const Tensor<> flt_pair[] = {
      make_eager_four("ea", ZeroPoints::Float({0.0f, 0.0f, 0.0f, 0.0f})),
      make_lazy("eb", {})};
  std::optional<Tensor<>> fused_int =
      TryConcatConstantFcWeights(absl::MakeConstSpan(int_pair));
  std::optional<Tensor<>> fused_flt =
      TryConcatConstantFcWeights(absl::MakeConstSpan(flt_pair));
  ASSERT_TRUE(fused_int.has_value());
  ASSERT_TRUE(fused_flt.has_value());
  EXPECT_EQ(hash_stream_len(*fused_int->GetBufferPtr()),
            kHeaderBytes + (kPartBaseBytes + sizeof(int64_t)) + kPartBaseBytes);
  EXPECT_NE(hash_bytes(*fused_int->GetBufferPtr()),
            hash_bytes(*fused_flt->GetBufferPtr()));
}

TEST(TryConcatConstantFcWeightsTest,
     IsZeroPaddingComponentRequiresDigitsAndScopedMultipleWorks) {
  using transformer_blocks_internal::IsZeroPaddingComponent;
  EXPECT_TRUE(IsZeroPaddingComponent("zeros4"));
  EXPECT_TRUE(IsZeroPaddingComponent("zeros128"));
  EXPECT_FALSE(IsZeroPaddingComponent("zeros"));
  EXPECT_FALSE(IsZeroPaddingComponent("zeros_bias"));
  EXPECT_FALSE(IsZeroPaddingComponent("zeros4x"));
  EXPECT_FALSE(IsZeroPaddingComponent("zero4"));

  const Tensor<> weights[] = {PerChannelInt8Weight("a", 1, 0.5f, 0),
                              PerChannelInt8Weight("b", 2, 0.25f, 0)};
  {
    ScopedDefaultFcOutDimMultiple guard(12);
    auto padded = TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
    ASSERT_TRUE(padded.has_value());
    EXPECT_THAT(padded->GetShape(), ElementsAre(12, 4));
    EXPECT_EQ(padded->GetName(), "a+b+zeros4");

    // Explicit `out_dim_multiple = 1` overrides the scoped hint.
    auto unpadded = TryConcatConstantFcWeights(absl::MakeConstSpan(weights), 1);
    ASSERT_TRUE(unpadded.has_value());
    EXPECT_THAT(unpadded->GetShape(), ElementsAre(8, 4));

    // Invalid multiples normalize to 1 rather than disabling FC fusion, and
    // exiting each inner scope restores the outer 12.
    {
      ScopedDefaultFcOutDimMultiple invalid_zero(0);
      auto from_zero = TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
      ASSERT_TRUE(from_zero.has_value());
      EXPECT_THAT(from_zero->GetShape(), ElementsAre(8, 4));
    }
    auto restored_after_zero =
        TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
    ASSERT_TRUE(restored_after_zero.has_value());
    EXPECT_THAT(restored_after_zero->GetShape(), ElementsAre(12, 4));

    {
      ScopedDefaultFcOutDimMultiple invalid_three(3);
      auto from_three =
          TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
      ASSERT_TRUE(from_three.has_value());
      EXPECT_THAT(from_three->GetShape(), ElementsAre(8, 4));
    }
    auto restored_after_three =
        TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
    ASSERT_TRUE(restored_after_three.has_value());
    EXPECT_THAT(restored_after_three->GetShape(), ElementsAre(12, 4));

    {
      ScopedDefaultFcOutDimMultiple invalid_neg_four(-4);
      auto from_neg_four =
          TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
      ASSERT_TRUE(from_neg_four.has_value());
      EXPECT_THAT(from_neg_four->GetShape(), ElementsAre(8, 4));
    }
    auto restored_after_neg_four =
        TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
    ASSERT_TRUE(restored_after_neg_four.has_value());
    EXPECT_THAT(restored_after_neg_four->GetShape(), ElementsAre(12, 4));
  }
  // Restored to 1 after guard exits.
  auto after = TryConcatConstantFcWeights(absl::MakeConstSpan(weights));
  ASSERT_TRUE(after.has_value());
  EXPECT_THAT(after->GetShape(), ElementsAre(8, 4));
}

}  // namespace
}  // namespace litert::tensor::models::common
