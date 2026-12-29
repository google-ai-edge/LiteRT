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

#include "tensor/models/common/ynnpack_runtime_backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common::ynnpack_internal {
namespace {

using ::absl_testing::StatusIs;
using ::litert::tensor::examples::LazyTensorMapping;
using ::litert::tensor::examples::TensorMapping;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pointwise;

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

TEST(SharedYnnpackStateTest, CreatesSharedThreadpoolWhenMultiThreaded) {
  SharedYnnpackState single_threaded(/*num_threads=*/1);
  ASSERT_OK(single_threaded.EnsureInitialized());
  EXPECT_EQ(single_threaded.threadpool(), nullptr);
  EXPECT_EQ(single_threaded.CreateCompilePool().get(), nullptr);
  EXPECT_EQ(single_threaded.threadpool_for_pass(/*seq_len=*/1), nullptr);

  SharedYnnpackState multi_threaded(/*num_threads=*/4);
  ASSERT_OK(multi_threaded.EnsureInitialized());
  EXPECT_NE(multi_threaded.threadpool(), nullptr);
  {
    SharedYnnpackState::ScopedCompilePool compile_pool =
        multi_threaded.CreateCompilePool();
    EXPECT_NE(compile_pool.get(), nullptr);
    EXPECT_NE(compile_pool.get(), multi_threaded.threadpool());
  }
  EXPECT_EQ(multi_threaded.threadpool_for_pass(/*seq_len=*/1),
            multi_threaded.threadpool());
  EXPECT_EQ(multi_threaded.threadpool_for_pass(/*seq_len=*/64),
            multi_threaded.threadpool());

  SharedYnnpackState split_decode(/*num_threads=*/4, /*decode_num_threads=*/2);
  ASSERT_OK(split_decode.EnsureInitialized());
  EXPECT_NE(split_decode.threadpool(), nullptr);
  EXPECT_NE(split_decode.threadpool_for_pass(/*seq_len=*/1), nullptr);
  EXPECT_NE(split_decode.threadpool_for_pass(/*seq_len=*/1),
            split_decode.threadpool());
  EXPECT_EQ(split_decode.threadpool_for_pass(/*seq_len=*/64),
            split_decode.threadpool());

  SharedYnnpackState single_decode(/*num_threads=*/4, /*decode_num_threads=*/1);
  ASSERT_OK(single_decode.EnsureInitialized());
  EXPECT_NE(single_decode.threadpool(), nullptr);
  EXPECT_EQ(single_decode.threadpool_for_pass(/*seq_len=*/1), nullptr);
  EXPECT_EQ(single_decode.threadpool_for_pass(/*seq_len=*/64),
            single_decode.threadpool());
}

TEST(SharedYnnpackStateTest, TruncateKvTokensKeepsActivePrefixLayout) {
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                           /*head_dim=*/2)};
  const LayerStateSpec& spec = layout.layers[0];
  SharedYnnpackState state;
  ASSERT_OK(state.ResetState(layout, /*target_max_seq_len=*/8));
  ASSERT_OK(state.AppendKvTokens(0, spec, /*start_pos=*/0, /*seq_len=*/3,
                                 Tokens(0, 3, 0.0f), Tokens(0, 3, 1000.0f),
                                 /*contiguous_active_prefix=*/true));
  EXPECT_THAT(state.key_cache_span(0, 12), ElementsAreArray(Tokens(0, 3, 0)));

  state.TruncateKvTokens(layout, 2, /*contiguous_active_prefix=*/true);
  EXPECT_EQ(state.kv_sequence_len(), 2);
  EXPECT_THAT(state.key_cache_span(0, 8),
              ElementsAre(0, 1, 10, 11, 100, 101, 110, 111));
  EXPECT_THAT(state.value_cache_span(0, 8),
              ElementsAre(1000, 1001, 1010, 1011, 1100, 1101, 1110, 1111));
}

TEST(SharedYnnpackStateTest, AppendKvTokensRejectsInvalidInputs) {
  DecoderLayout layout;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                           /*head_dim=*/2)};
  const LayerStateSpec& spec = layout.layers[0];
  SharedYnnpackState state;
  EXPECT_THAT(state.AppendKvTokens(0, spec, /*start_pos=*/0, /*seq_len=*/1,
                                   Tokens(0, 1, 0.0f), Tokens(0, 1, 1000.0f),
                                   /*contiguous_active_prefix=*/true),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  ASSERT_OK(state.ResetState(layout, /*target_max_seq_len=*/8));
  EXPECT_THAT(state.AppendKvTokens(0, spec, /*start_pos=*/-1, /*seq_len=*/1,
                                   Tokens(0, 1, 0.0f), Tokens(0, 1, 1000.0f),
                                   /*contiguous_active_prefix=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(state.AppendKvTokens(0, spec, /*start_pos=*/0, /*seq_len=*/3,
                                   Tokens(0, 2, 0.0f), Tokens(0, 3, 1000.0f),
                                   /*contiguous_active_prefix=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(state.kv_sequence_len(), 0);
  EXPECT_THAT(state.key_cache_span(0, 32), Each(0.0f));
  EXPECT_THAT(state.value_cache_span(0, 32), Each(0.0f));
}

struct TinyConvRecurrentConfig {};

struct TinyConvRecurrentTraits {
  using Config = TinyConvRecurrentConfig;

  static DecoderLayout Layout(const Config&) {
    DecoderLayout layout;
    layout.hidden_size = 2;
    layout.vocab_size = 2;
    layout.rotary_dim = 2;
    layout.layers = {LayerStateSpec::ConvRecurrent({2}, {2})};
    return layout;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping&,
      int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(config), seq_len, cache_len,
        [](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          Tensor<Tag> x = Reshape(in.embedded_input, {1, 2});
          Tensor<Tag> conv_out = Add(in.conv_states[0], x);
          Tensor<Tag> rec_out = Add(in.recurrent_states[0], x);
          Tensor<Tag> logits = Reshape(Add(conv_out, rec_out), {1, 1, 2});
          DecoderOutputs<Tag> out;
          out.logits = logits;
          out.key_caches.resize(1);
          out.value_caches.resize(1);
          out.conv_states = {conv_out};
          out.recurrent_states = {rec_out};
          return out;
        });
  }
};

TEST(YnnpackRuntimeBackendTest, StatelessRunDoesNotOverwriteDeviceState) {
  YnnpackRuntimeBackend<TinyConvRecurrentTraits> backend;
  TinyConvRecurrentConfig config;
  ::litert::tensor::examples::LazyTensorMapping weights;
  ASSERT_OK(backend.ResetState(config, /*max_seq_len=*/4));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> pass,
      backend.Compile(config, weights, /*seq_len=*/1, /*cache_len=*/1,
                      /*last_token_logits_only=*/true));

  const std::vector<float> mask = {0.0f, 0.0f};
  const std::vector<float> rope = {1.0f, 0.0f};

  // Device-state run 1 populates `SharedYnnpackState` conv/recurrent buffers
  // with `{1, 2}` and `{1, 2}`.
  const std::vector<float> emb1 = {1.0f, 2.0f};
  ForwardInputs dev1;
  dev1.embedded_input = emb1;
  dev1.attention_mask = mask;
  dev1.rope_cos = rope;
  dev1.rope_sin = rope;
  dev1.start_pos = 0;
  ASSERT_OK_AND_ASSIGN(ForwardOutputs dev_out1, pass->Run(dev1));
  EXPECT_THAT(dev_out1.logits, ElementsAre(2.0f, 4.0f));

  // A subsequent stateless run on the same `Pass` must clear non-owning state
  // output bindings so `SharedYnnpackState` is not mutated.
  const std::vector<float> emb_stateless = {10.0f, 20.0f};
  const std::vector<float> conv_host = {100.0f, 200.0f};
  const std::vector<float> rec_host = {1000.0f, 2000.0f};
  ForwardInputs stateless;
  stateless.embedded_input = emb_stateless;
  stateless.attention_mask = mask;
  stateless.rope_cos = rope;
  stateless.rope_sin = rope;
  stateless.key_caches = {{}};
  stateless.value_caches = {{}};
  stateless.conv_states = {conv_host};
  stateless.recurrent_states = {rec_host};
  ASSERT_OK_AND_ASSIGN(ForwardOutputs stateless_out, pass->Run(stateless));
  EXPECT_THAT(stateless_out.conv_states[0], ElementsAre(110.0f, 220.0f));
  EXPECT_THAT(stateless_out.recurrent_states[0], ElementsAre(1010.0f, 2020.0f));
  EXPECT_THAT(stateless_out.logits, ElementsAre(1120.0f, 2240.0f));

  // Device-state run 2 must still see `{1, 2}` from device-state run 1.
  const std::vector<float> emb2 = {3.0f, 4.0f};
  ForwardInputs dev2;
  dev2.embedded_input = emb2;
  dev2.attention_mask = mask;
  dev2.rope_cos = rope;
  dev2.rope_sin = rope;
  dev2.start_pos = 1;
  ASSERT_OK_AND_ASSIGN(ForwardOutputs dev_out2, pass->Run(dev2));
  EXPECT_THAT(dev_out2.logits, ElementsAre(8.0f, 12.0f));
}

struct MiniDecoderConfig {
  int hidden_size = 32;
  int vocab_size = 16;
  int num_heads = 4;
  int num_kv_heads = 2;
  int head_dim = 8;
  int rotary_dim = 4;
};

struct MiniDecoderTraits {
  using Config = MiniDecoderConfig;

  static DecoderLayout Layout(const Config& cfg) {
    DecoderLayout layout;
    layout.hidden_size = cfg.hidden_size;
    layout.vocab_size = cfg.vocab_size;
    layout.rotary_dim = cfg.rotary_dim;
    layout.layers = {
        LayerStateSpec::KvCache(cfg.num_kv_heads, cfg.head_dim),
        LayerStateSpec::Conv(/*conv_state_shape=*/{2, cfg.hidden_size}),
    };
    return layout;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& cfg, TensorMapping& weights, int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(cfg), seq_len, cache_len,
        [&](const DecoderInputs<Tag>& in)
            -> absl::StatusOr<DecoderOutputs<Tag>> {
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> q_proj, weights.Get("q"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> k_proj, weights.Get("k"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> v_proj, weights.Get("v"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> o_proj, weights.Get("o"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> conv_w,
                                      weights.Get("conv_w"));
          LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> lm_head,
                                      weights.Get("lm_head"));

          GqaAttentionConfig attn_cfg{
              .num_attention_heads = cfg.num_heads,
              .num_key_value_heads = cfg.num_kv_heads,
              .head_dim = cfg.head_dim,
              .rotary_dim = cfg.rotary_dim,
          };
          GqaAttentionWeights<Tag> attn_weights{
              .q_proj = q_proj,
              .k_proj = k_proj,
              .v_proj = v_proj,
              .o_proj = o_proj,
          };
          const Tensor<Tag> key_cache =
              in.key_caches.empty() ? Tensor<Tag>(TensorHandle::Invalid())
                                    : in.key_caches[0];
          const Tensor<Tag> value_cache =
              in.value_caches.empty() ? Tensor<Tag>(TensorHandle::Invalid())
                                      : in.value_caches[0];
          const Tensor<Tag> conv_state_in =
              in.conv_states.empty() ? Tensor<Tag>(TensorHandle::Invalid())
                                     : in.conv_states[1];
          LRT_TENSOR_ASSIGN_OR_RETURN(
              GqaAttentionOutput<Tag> attn,
              GqaAttention(in.embedded_input, in.attention_mask, in.rope_cos,
                           in.rope_sin, key_cache, value_cache, attn_cfg,
                           attn_weights));
          Tensor<Tag> h = Add(in.embedded_input, attn.output);
          auto [conv_y, conv_state_out] =
              CausalConv1dSiLU(h, conv_state_in, conv_w, /*batch=*/1, seq_len,
                               cfg.hidden_size, /*kernel=*/3);
          h = Add(h, conv_y);

          DecoderOutputs<Tag> out;
          out.logits = FullyConnected(h, lm_head);
          out.key_caches = {attn.key, Tensor<Tag>(TensorHandle::Invalid())};
          out.value_caches = {attn.value, Tensor<Tag>(TensorHandle::Invalid())};
          out.conv_states = {Tensor<Tag>(TensorHandle::Invalid()),
                             conv_state_out};
          out.recurrent_states = {Tensor<Tag>(TensorHandle::Invalid()),
                                  Tensor<Tag>(TensorHandle::Invalid())};
          return out;
        });
  }
};

TEST(YnnpackRuntimeBackendTest,
     StaticExternalInputsSupportDynamicKvReshapeAndStatelessRestore) {
  const MiniDecoderConfig cfg;
  const int hidden_size = cfg.hidden_size;
  auto make_fp32 = [](absl::string_view name, int rows, int cols, int seed) {
    std::vector<float> vals(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < vals.size(); ++i) {
      vals[i] = 0.02f * static_cast<float>(
                            static_cast<int>((i * 7 + seed * 5) % 13) - 6);
    }
    return TensorHandle(TensorInit{.name = std::string(name),
                                   .type = Type::kFP32,
                                   .shape = {rows, cols},
                                   .buffer = std::move(vals)});
  };
  TensorHandle q_w = make_fp32("q", hidden_size, hidden_size, 1);
  TensorHandle k_w = make_fp32("k", 16, hidden_size, 2);
  TensorHandle v_w = make_fp32("v", 16, hidden_size, 3);
  TensorHandle o_w = make_fp32("o", hidden_size, hidden_size, 4);
  TensorHandle head_w = make_fp32("lm_head", cfg.vocab_size, hidden_size, 5);
  std::vector<float> conv_vals(3 * hidden_size, 0.02f);
  TensorHandle conv_w(TensorInit{.name = "conv_w",
                                 .type = Type::kFP32,
                                 .shape = {1, 1, 3, hidden_size},
                                 .buffer = std::move(conv_vals)});

  const absl::flat_hash_map<std::string, TensorHandle> weight_map = {
      {"q", q_w}, {"k", k_w},         {"v", v_w},
      {"o", o_w}, {"conv_w", conv_w}, {"lm_head", head_w},
  };
  LazyTensorMapping weights_a(weight_map);
  LazyTensorMapping weights_b(weight_map);

  YnnpackRuntimeBackend<MiniDecoderTraits> full_backend;
  YnnpackRuntimeBackend<MiniDecoderTraits> step_backend;
  ASSERT_OK(full_backend.ResetState(cfg, /*max_seq_len=*/8));
  ASSERT_OK(step_backend.ResetState(cfg, /*max_seq_len=*/8));

  constexpr int kTotalTokens = 5;
  std::vector<float> emb(kTotalTokens * hidden_size);
  for (size_t i = 0; i < emb.size(); ++i) {
    emb[i] = 0.08f * static_cast<float>(static_cast<int>((i * 5) % 11) - 5);
  }
  const std::vector<float> mask_all = CausalRingBufferMask(0, kTotalTokens, 0);
  std::vector<float> cos_all;
  std::vector<float> sin_all;
  RopeTables(0, kTotalTokens, cfg.rotary_dim, 10000.0f, cos_all, sin_all);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> full_pass,
      full_backend.Compile(cfg, weights_a, /*seq_len=*/kTotalTokens,
                           /*cache_len=*/0));
  ASSERT_OK_AND_ASSIGN(const ForwardOutputs full_out,
                       full_pass->Run(ForwardInputs{.embedded_input = emb,
                                                    .attention_mask = mask_all,
                                                    .rope_cos = cos_all,
                                                    .rope_sin = sin_all,
                                                    .start_pos = 0}));

  // Prefill 2 tokens, then decode 3 tokens one-by-one (exercising dynamic KV
  // axis-2 and attention-mask axis-3 reshapes at active lengths 2, 3, and 4
  // while all non-cache axes remain static), and finally run a stateless host
  // invocation on the same compiled decode pass to verify
  // `RestoreStaticInputShapes()`.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> prefill_pass,
      step_backend.Compile(cfg, weights_b, /*seq_len=*/2, /*cache_len=*/0));
  const std::vector<float> mask2 = CausalRingBufferMask(0, 2, 0);
  std::vector<float> cos2;
  std::vector<float> sin2;
  RopeTables(0, 2, cfg.rotary_dim, 10000.0f, cos2, sin2);
  ASSERT_OK_AND_ASSIGN(
      const ForwardOutputs pref_out,
      prefill_pass->Run(ForwardInputs{
          .embedded_input = absl::MakeConstSpan(emb).first(2 * hidden_size),
          .attention_mask = mask2,
          .rope_cos = cos2,
          .rope_sin = sin2,
          .start_pos = 0}));
  EXPECT_THAT(
      pref_out.logits,
      Pointwise(
          FloatNear(1e-5f),
          absl::MakeConstSpan(full_out.logits).first(2 * cfg.vocab_size)));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ForwardPass> decode_pass,
      step_backend.Compile(cfg, weights_b, /*seq_len=*/1, /*cache_len=*/8));
  for (int pos = 2; pos < kTotalTokens; ++pos) {
    const std::vector<float> mask_step = CausalRingBufferMask(pos, 1, 8);
    std::vector<float> cos_step;
    std::vector<float> sin_step;
    RopeTables(pos, 1, cfg.rotary_dim, 10000.0f, cos_step, sin_step);
    ASSERT_OK_AND_ASSIGN(const ForwardOutputs step_out,
                         decode_pass->Run(ForwardInputs{
                             .embedded_input = absl::MakeConstSpan(emb).subspan(
                                 pos * hidden_size, hidden_size),
                             .attention_mask = mask_step,
                             .rope_cos = cos_step,
                             .rope_sin = sin_step,
                             .start_pos = pos}));
    EXPECT_THAT(step_out.logits,
                Pointwise(FloatNear(1e-5f),
                          absl::MakeConstSpan(full_out.logits)
                              .subspan(pos * cfg.vocab_size, cfg.vocab_size)))
        << "at decode pos=" << pos;
  }

  // Stateless host-cache run on `decode_pass` after dynamic KV reshapes:
  std::vector<float> host_kv(
      static_cast<size_t>(cfg.num_kv_heads) * 8 * cfg.head_dim, 0.0f);
  std::vector<float> host_conv(2 * hidden_size, 0.0f);
  const std::vector<float> mask_stateless = CausalRingBufferMask(0, 1, 8);
  std::vector<float> cos0;
  std::vector<float> sin0;
  RopeTables(0, 1, cfg.rotary_dim, 10000.0f, cos0, sin0);
  ASSERT_OK_AND_ASSIGN(
      const ForwardOutputs stateless_out,
      decode_pass->Run(ForwardInputs{
          .embedded_input = absl::MakeConstSpan(emb).first(hidden_size),
          .attention_mask = mask_stateless,
          .rope_cos = cos0,
          .rope_sin = sin0,
          .start_pos = 0,
          .key_caches = {host_kv, {}},
          .value_caches = {host_kv, {}},
          .conv_states = {{}, host_conv},
          .recurrent_states = {{}, {}}}));
  EXPECT_THAT(
      stateless_out.logits,
      Pointwise(FloatNear(1e-5f),
                absl::MakeConstSpan(full_out.logits).first(cfg.vocab_size)));
}

std::optional<int64_t> ExtractJsonInt64(absl::string_view json,
                                        absl::string_view key) {
  std::string needle = "\"";
  needle.append(key.data(), key.size());
  needle.append("\":");
  const size_t pos = json.find(needle);
  if (pos == absl::string_view::npos) return std::nullopt;
  size_t i = pos + needle.size();
  if (i >= json.size()) return std::nullopt;
  bool negative = false;
  if (json[i] == '-') {
    negative = true;
    ++i;
  }
  if (i >= json.size() || json[i] < '0' || json[i] > '9') return std::nullopt;
  int64_t value = 0;
  while (i < json.size() && json[i] >= '0' && json[i] <= '9') {
    value = value * 10 + (json[i] - '0');
    ++i;
  }
  return negative ? -value : value;
}

TEST(YnnpackRuntimeBackendTest, PerformanceReportIsOptInForSingleAndMultiChunk) {
  const MiniDecoderConfig cfg;
  const int hidden_size = cfg.hidden_size;
  auto make_fp32 = [](absl::string_view name, int rows, int cols) {
    return TensorHandle(
        TensorInit{.name = std::string(name),
                   .type = Type::kFP32,
                   .shape = {rows, cols},
                   .buffer = std::vector<float>(rows * cols, 0.01f)});
  };
  const absl::flat_hash_map<std::string, TensorHandle> weight_map = {
      {"q", make_fp32("q", hidden_size, hidden_size)},
      {"k", make_fp32("k", 16, hidden_size)},
      {"v", make_fp32("v", 16, hidden_size)},
      {"o", make_fp32("o", hidden_size, hidden_size)},
      {"conv_w",
       TensorHandle(TensorInit{
           .name = "conv_w",
           .type = Type::kFP32,
           .shape = {1, 1, 3, hidden_size},
           .buffer = std::vector<float>(3 * hidden_size, 0.01f)})},
      {"lm_head", make_fp32("lm_head", cfg.vocab_size, hidden_size)},
  };

  {
    LazyTensorMapping weights(weight_map);
    YnnpackRuntimeBackend<MiniDecoderTraits> backend(
        YnnpackBackendOptions{.num_threads = 1, .partition_chunks = 1});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> pass,
        backend.Compile(cfg, weights, /*seq_len=*/2, /*cache_len=*/0));
    EXPECT_THAT(pass->PerformanceReportJson(), IsEmpty());
  }

  for (int chunks : {1, 2}) {
    LazyTensorMapping weights(weight_map);
    YnnpackRuntimeBackend<MiniDecoderTraits> backend(
        YnnpackBackendOptions{.num_threads = 1, .partition_chunks = chunks});
    backend.SetPerformanceReporting(true);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ForwardPass> pass,
        backend.Compile(cfg, weights, /*seq_len=*/2, /*cache_len=*/0));
    const std::string json = pass->PerformanceReportJson();
    EXPECT_THAT(json, HasSubstr(R"("schema_version":1)"));
    EXPECT_THAT(json, HasSubstr(R"("backend":"ynnpack")"));
    EXPECT_THAT(json, HasSubstr(R"("build_us":)"));
    EXPECT_THAT(json, HasSubstr(R"("create_us":)"));
    EXPECT_THAT(json, HasSubstr(R"("prepare_wall_us":)"));
    EXPECT_THAT(json, HasSubstr(R"("optimize_subgraph_sum_us":)"));
    EXPECT_THAT(json, HasSubstr(R"("create_runtime_sum_us":)"));
    EXPECT_EQ(ExtractJsonInt64(json, "chunks"), chunks);
    const std::optional<int64_t> opt_us =
        ExtractJsonInt64(json, "optimize_subgraph_sum_us");
    const std::optional<int64_t> create_us =
        ExtractJsonInt64(json, "create_runtime_sum_us");
    ASSERT_TRUE(opt_us.has_value()) << json;
    ASSERT_TRUE(create_us.has_value()) << json;
    EXPECT_GE(*opt_us, 0) << json;
    EXPECT_GE(*create_us, 0) << json;
    EXPECT_GT(*opt_us + *create_us, 0) << json;
  }
}

}  // namespace
}  // namespace litert::tensor::models::common::ynnpack_internal
