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

#include "tensor/examples/gemma4/gemma4_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <limits>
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
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/xnnpack/arithmetic.h"  // IWYU pragma: keep
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/gemma3/util.h"
#include "tensor/examples/gemma4/gemma4_config.h"
#include "tensor/examples/gemma4/gemma4_graph.h"
#include "tensor/examples/gemma4/gemma4_sampler.h"
#include "tensor/examples/gemma4/gemma4_tokenizer.h"
#include "tensor/examples/gemma4/gemma4_weights.h"
#include "tensor/examples/gemma4/helpers/quantized_embedding.h"
#include "tensor/examples/gemma4/host_kv_cache.h"
#include "tensor/examples/gemma4/test_backends.h"
#include "tensor/examples/ops/transformer/transformer_ops_xnnpack.h"  // IWYU pragma: keep
#include "tensor/examples/utils/safetensor_loader.h"
#include "tensor/examples/utils/safetensor_test_util.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"
#include "sentencepiece_model.pb.h"  // from @sentencepiece

namespace litert::tensor::examples::gemma4 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Not;
using ::testing::Pointwise;

// A tiny Gemma 4 that exercises the sliding window KV caches:
// - layers 0 and 2 are local sliding window layers, 1 and 3 are global;
// - layers 2 and 3 reuse the K/V of layers 0 and 1;
// - local layers keep `sliding_window_size - 1 = 3` cached tokens;
// - 2 KV heads, so the multi-head window update is used.
Config TinyConfig() {
  Config config = Config::E4B();
  config.vocab_size = 16;
  config.embed_dim = 8;
  config.hidden_dim = 16;
  config.head_dim = 4;
  config.global_key_size = 8;
  config.num_heads = 2;
  config.num_kv_heads = 2;
  config.num_layers = 4;
  config.per_layer_input_dim = 4;
  config.sliding_window_size = 4;
  config.attention_pattern_size = 2;
  config.frac_shared_layers = 0.5f;
  return config;
}

// A tiny Gemma 4 31B: the global layers use their K projection as V and have
// fewer KV heads, and there are no per-layer inputs and no KV sharing.
Config TinyDense31BConfig() {
  Config config = TinyConfig();
  config.num_global_kv_heads = 1;
  config.attention_k_eq_v = true;
  config.per_layer_input_dim = 0;
  config.frac_shared_layers = 0.0f;
  return config;
}

// Returns deterministic pseudo-random values in [offset - scale,
// offset + scale].
std::vector<float> PseudoRandomValues(size_t size, uint32_t seed, float scale,
                                      float offset) {
  std::vector<float> values(size);
  uint32_t state = seed * 2654435761u + 12345u;
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    const float unit = static_cast<float>(state >> 8) / (1 << 24);  // [0, 1)
    value = offset + scale * (2.0f * unit - 1.0f);
  }
  return values;
}

// Creates every weight of `config` with pseudo-random values.
absl::flat_hash_map<std::string, TensorHandle> CreateWeights(
    const Config& config) {
  absl::flat_hash_map<std::string, TensorHandle> weights;
  uint32_t seed = 0;
  auto add = [&](const std::string& name, Shape shape, float scale = 0.3f,
                 float offset = 0.0f) {
    size_t size = 1;
    for (int dim : shape) {
      size *= dim;
    }
    weights.emplace(name, TensorInit{.name = name,
                                     .type = Type::kFP32,
                                     .shape = std::move(shape),
                                     .buffer = PseudoRandomValues(
                                         size, ++seed, scale, offset)});
  };
  const int embed = config.embed_dim;
  const int ple = config.per_layer_input_dim;
  for (int l = 0; l < config.num_layers; ++l) {
    const std::string prefix = absl::StrCat("model.layers.", l);
    const int head_dim = config.LayerHeadDim(l);
    const int q_dim = config.num_heads * head_dim;
    const int kv_dim = config.LayerNumKvHeads(l) * head_dim;
    const int ffn_dim = config.LayerHiddenDim(l);
    add(absl::StrCat(prefix, ".input_layernorm.weight"), {embed}, 0.1f, 1.0f);
    add(absl::StrCat(prefix, ".self_attn.q_proj.weight"), {q_dim, embed});
    add(absl::StrCat(prefix, ".self_attn.k_proj.weight"), {kv_dim, embed});
    if (!config.LayerUsesKAsV(l)) {
      add(absl::StrCat(prefix, ".self_attn.v_proj.weight"), {kv_dim, embed});
    }
    add(absl::StrCat(prefix, ".self_attn.o_proj.weight"), {embed, q_dim});
    add(absl::StrCat(prefix, ".self_attn.q_norm.weight"), {head_dim}, 0.1f,
        1.0f);
    add(absl::StrCat(prefix, ".self_attn.k_norm.weight"), {head_dim}, 0.1f,
        1.0f);
    add(absl::StrCat(prefix, ".post_attention_layernorm.weight"), {embed}, 0.1f,
        1.0f);
    add(absl::StrCat(prefix, ".pre_feedforward_layernorm.weight"), {embed},
        0.1f, 1.0f);
    add(absl::StrCat(prefix, ".post_feedforward_layernorm.weight"), {embed},
        0.1f, 1.0f);
    add(absl::StrCat(prefix, ".mlp.gate_proj.weight"), {ffn_dim, embed});
    add(absl::StrCat(prefix, ".mlp.up_proj.weight"), {ffn_dim, embed});
    add(absl::StrCat(prefix, ".mlp.down_proj.weight"), {embed, ffn_dim});
    if (ple > 0) {
      add(absl::StrCat(prefix, ".per_layer_input_gate.weight"), {ple, embed});
      add(absl::StrCat(prefix, ".per_layer_projection.weight"), {embed, ple});
      add(absl::StrCat(prefix, ".post_per_layer_input_norm.weight"), {embed},
          0.1f, 1.0f);
    }
    add(absl::StrCat(prefix, ".layer_scalar"), {1}, 0.1f, 1.0f);
  }
  if (ple > 0) {
    add("model.per_layer_model_projection.weight",
        {config.num_layers * ple, embed});
    add("model.per_layer_projection_norm.weight", {ple}, 0.1f, 1.0f);
    add("model.embed_tokens_per_layer.weight",
        {config.vocab_size, config.num_layers * ple}, 1.0f);
  }
  add("model.norm.weight", {embed}, 0.1f, 1.0f);
  add("model.embed_tokens.weight", {config.vocab_size, embed}, 1.0f);
  return weights;
}

struct TinyModel {
  LazyTensorMapping weights;
  std::unique_ptr<GemmaEmbeddingTable> token_embedding;
  std::unique_ptr<GemmaEmbeddingTable> per_layer_embedding;
};

absl::StatusOr<TinyModel> CreateTinyModel(
    const Config& config,
    absl::flat_hash_map<std::string, TensorHandle> weight_map) {
  LazyTensorMapping weights =
      LazyTensorMapping(std::move(weight_map)).Register<Gemma4WeightHooks>();
  LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle embed_tokens,
                              weights.Get("model.embed_tokens.weight"));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::unique_ptr<GemmaEmbeddingTable> token_embedding,
      GemmaEmbeddingTable::Create(embed_tokens, config.embed_dim));
  std::unique_ptr<GemmaEmbeddingTable> per_layer_embedding;
  if (config.per_layer_input_dim > 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        TensorHandle embed_tokens_per_layer,
        weights.Get("model.embed_tokens_per_layer.weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        per_layer_embedding,
        GemmaEmbeddingTable::Create(
            embed_tokens_per_layer,
            config.num_layers * config.per_layer_input_dim));
  }
  return TinyModel{std::move(weights), std::move(token_embedding),
                   std::move(per_layer_embedding)};
}

absl::StatusOr<TinyModel> CreateTinyModel(const Config& config) {
  return CreateTinyModel(config, CreateWeights(config));
}

// Runs the prefill graph over `tokens` and returns the logits of the last
// token. The prefill applies the sliding window with its [S, S] attention
// mask, independently of the decode KV caches.
template <class Tag, class Runner>
absl::StatusOr<std::vector<float>> LastTokenLogits(
    const Config& config, const std::vector<int32_t>& tokens,
    TinyModel& model) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      BuiltGraphs graphs,
      BuildModelGraphs<Tag>(config, static_cast<int>(tokens.size()),
                            model.weights));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Runner runner, Runner::Create(graphs.prefill_outputs.GetAllHandles()));
  PrefillTiming timing;
  LRT_TENSOR_RETURN_IF_ERROR(
      ExecutePrefillPass(runner, graphs.prefill_inputs, graphs.prefill_outputs,
                         config, tokens, *model.token_embedding,
                         model.per_layer_embedding.get(), timing)
          .status());
  LRT_TENSOR_ASSIGN_OR_RETURN(
      LockedBufferSpan<const float> logits,
      runner.template ReadOutputAs<float>(graphs.prefill_outputs.logits));
  return std::vector<float>(logits.begin(), logits.end());
}

// Returns `rows` x `cols` BF16 values where row `r` holds `(r + 1) * scale`,
// which BF16 represents exactly for the tiny test vocabulary.
std::vector<bf16_t> RowValues(const int rows, const int cols,
                              const float scale) {
  std::vector<bf16_t> values;
  values.reserve(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      values.push_back(bf16_t((r + 1) * scale));
    }
  }
  return values;
}

// Writes a BF16 checkpoint with the embedding tables of `config`, plus a BF16
// LM head if `untied_lm_head`. Row `r` of the token embeddings holds
// `(r + 1) * 0.5` and of the LM head `(r + 1) * 2`.
SafetensorFileGuard CreateBf16EmbeddingCheckpoint(const Config& config,
                                                  const bool untied_lm_head) {
  const int per_layer_dim = config.num_layers * config.per_layer_input_dim;
  std::vector<TensorInit> tensors = {
      {.name = "model.language_model.embed_tokens.weight",
       .type = Type::kBF16,
       .shape = {config.vocab_size, config.embed_dim},
       .buffer = RowValues(config.vocab_size, config.embed_dim, 0.5f)},
      {.name = "model.language_model.embed_tokens_per_layer.weight",
       .type = Type::kBF16,
       .shape = {config.vocab_size, per_layer_dim},
       .buffer =
           std::vector<bf16_t>(config.vocab_size * per_layer_dim, -0.25f)},
  };
  if (untied_lm_head) {
    tensors.push_back(
        {.name = "lm_head.weight",
         .type = Type::kBF16,
         .shape = {config.vocab_size, config.embed_dim},
         .buffer = RowValues(config.vocab_size, config.embed_dim, 2.0f)});
  }
  return CreateTempSafetensor(tensors, /*quant_config_json=*/"");
}

// Returns row `row` of the FP32 `weight`.
std::vector<float> Fp32Row(const TensorHandle& weight, const int row) {
  const int cols = weight.GetShape()[1];
  const LockedBufferSpan<const float> values =
      weight.GetBufferPtr()->Lock().As<const float>();
  return std::vector<float>(values.data() + static_cast<size_t>(row) * cols,
                            values.data() + static_cast<size_t>(row + 1) * cols);
}

TEST(LoadWeightsAndPrepareTensorsTest, KeepsBf16EmbeddingsOnTheHost) {
  const Config config = TinyConfig();
  SafetensorFileGuard file =
      CreateBf16EmbeddingCheckpoint(config, /*untied_lm_head=*/false);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                  SafetensorLoader::Load(file.GetPath()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      LoadedTensors loaded,
      LoadWeightsAndPrepareTensors(std::move(loader), config,
                                   [](LazyTensorMapping&) {}));

  // The embedding tables are only read on the host, straight from the memory
  // mapped checkpoint.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle per_layer,
      loaded.weights.Get("model.embed_tokens_per_layer.weight"));
  EXPECT_TRUE(per_layer.GetBufferPtr()->As<SpanCpuBuffer>().ok());
  EXPECT_EQ(per_layer.GetType(), Type::kBF16);
  std::vector<float> per_layer_row(config.num_layers *
                                   config.per_layer_input_dim);
  ASSERT_THAT(loaded.emb_per_layer_table->LookupInto(
                  /*token_id=*/3, absl::MakeSpan(per_layer_row)),
              IsOk());
  EXPECT_THAT(per_layer_row, Each(-0.25f));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle embed_tokens,
      loaded.weights.Get("model.embed_tokens.weight"));
  EXPECT_EQ(embed_tokens.GetType(), Type::kBF16);
  EXPECT_TRUE(embed_tokens.GetBufferPtr()->As<SpanCpuBuffer>().ok());
  const std::vector<float> expected_row(config.embed_dim, 3.0f);
  EXPECT_THAT(loaded.token_embedding->Lookup(/*token_id=*/5),
              IsOkAndHolds(Pointwise(FloatNear(0.0f), expected_row)));

  // The tied LM head, which the graph uses, is converted to FP32 on its own.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lm_head,
                                  loaded.weights.Get("lm_head.weight"));
  EXPECT_NE(lm_head, embed_tokens);
  EXPECT_EQ(lm_head.GetName(), "lm_head.weight");
  EXPECT_EQ(lm_head.GetType(), Type::kFP32);
  EXPECT_NE(lm_head.GetBufferPtr(), embed_tokens.GetBufferPtr());
  EXPECT_THAT(Fp32Row(lm_head, /*row=*/5),
              Pointwise(FloatNear(0.0f), expected_row));
  // Converting the LM head left the embedding table untouched.
  EXPECT_EQ(embed_tokens.GetType(), Type::kBF16);
  EXPECT_THAT(loaded.token_embedding->Lookup(/*token_id=*/5),
              IsOkAndHolds(Pointwise(FloatNear(0.0f), expected_row)));
}

TEST(LoadWeightsAndPrepareTensorsTest,
     KeepsBf16TokenEmbeddingsOnTheHostWithUntiedLmHead) {
  const Config config = TinyConfig();
  SafetensorFileGuard file =
      CreateBf16EmbeddingCheckpoint(config, /*untied_lm_head=*/true);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                  SafetensorLoader::Load(file.GetPath()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      LoadedTensors loaded,
      LoadWeightsAndPrepareTensors(std::move(loader), config,
                                   [](LazyTensorMapping&) {}));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle embed_tokens,
      loaded.weights.Get("model.embed_tokens.weight"));
  EXPECT_EQ(embed_tokens.GetType(), Type::kBF16);
  EXPECT_TRUE(embed_tokens.GetBufferPtr()->As<SpanCpuBuffer>().ok());
  const std::vector<float> expected_row(config.embed_dim, 3.0f);
  EXPECT_THAT(loaded.token_embedding->Lookup(/*token_id=*/5),
              IsOkAndHolds(Pointwise(FloatNear(0.0f), expected_row)));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lm_head,
                                  loaded.weights.Get("lm_head.weight"));
  EXPECT_EQ(lm_head.GetType(), Type::kFP32);
  EXPECT_THAT(Fp32Row(lm_head, /*row=*/5),
              Pointwise(FloatNear(0.0f),
                        std::vector<float>(config.embed_dim, 12.0f)));
}

TEST(ExecuteDecodeStepTest, RejectsEmbeddingTablesOfOtherWidths) {
  const Config config = TinyConfig();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs,
      BuildModelGraphs<XnnpackMixinTag>(config, /*input_seq_len=*/1,
                                        model.weights));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      XnnpackRunner decode_runner,
      XnnpackRunner::Create(graphs.decode_outputs.GetAllHandles()));

  // Both scratch buffers fit the wider per-layer table (16 values), which then
  // stands for the 8 wide token embedding table.
  const int scratch_size = config.num_layers * config.per_layer_input_dim;
  std::vector<float> token_embedding(scratch_size);
  std::vector<float> per_layer_embedding(scratch_size);
  std::vector<float> global_cos(config.global_key_size);
  std::vector<float> global_sin(config.global_key_size);
  std::vector<float> local_cos(config.head_dim);
  std::vector<float> local_sin(config.head_dim);
  DecodeTiming decode_timing;
  EXPECT_THAT(
      ExecuteDecodeStep(decode_runner, graphs.decode_inputs,
                        graphs.decode_outputs, config, /*current_token=*/3,
                        /*cache_len=*/0, *model.per_layer_embedding,
                        model.per_layer_embedding.get(),
                        absl::MakeSpan(token_embedding),
                        absl::MakeSpan(per_layer_embedding), global_cos,
                        global_sin, local_cos, local_sin, decode_timing),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LoadWeightsAndPrepareTensorsTest, UntiedConfigDoesNotFallBackToEmbeddings) {
  Config config = TinyConfig();
  config.tie_word_embeddings = false;
  SafetensorFileGuard file =
      CreateBf16EmbeddingCheckpoint(config, /*untied_lm_head=*/false);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                  SafetensorLoader::Load(file.GetPath()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      LoadedTensors loaded,
      LoadWeightsAndPrepareTensors(std::move(loader), config,
                                   [](LazyTensorMapping&) {}));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle embed_tokens,
      loaded.weights.Get("model.embed_tokens.weight"));
  EXPECT_EQ(embed_tokens.GetType(), Type::kBF16);
  EXPECT_THAT(loaded.weights.Get("lm_head.weight"),
              StatusIs(absl::StatusCode::kNotFound));
}

template <class Backend>
class Gemma4RuntimeTest : public ::testing::Test {};
TYPED_TEST_SUITE(Gemma4RuntimeTest, TestBackends, TestBackendNames);

TYPED_TEST(Gemma4RuntimeTest, PrefillRejectsEmbeddingTablesOfOtherWidths) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;

  const Config config = TinyConfig();
  const std::vector<int32_t> prompt = {2, 5, 7};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs,
      BuildModelGraphs<Tag>(config, static_cast<int>(prompt.size()),
                            model.weights));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner runner, Runner::Create(graphs.prefill_outputs.GetAllHandles()));

  // The token embedding table (8 wide) is narrower than the per-layer
  // embeddings (16 wide) and the other way around.
  PrefillTiming timing;
  EXPECT_THAT(ExecutePrefillPass(runner, graphs.prefill_inputs,
                                 graphs.prefill_outputs, config, prompt,
                                 *model.token_embedding,
                                 model.token_embedding.get(), timing),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ExecutePrefillPass(runner, graphs.prefill_inputs,
                                 graphs.prefill_outputs, config, prompt,
                                 *model.per_layer_embedding,
                                 model.per_layer_embedding.get(), timing),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TYPED_TEST(Gemma4RuntimeTest, SlidingWindowDecodeMatchesFullSequencePrefill) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;

  const Config config = TinyConfig();
  constexpr int kWindow = 3;  // `sliding_window_size - 1`.
  // - The short prompt fits in the window: the decode steps fill it, then
  //   slide it.
  // - The long prompt doesn't: the KV caches of the local layers only keep its
  //   last tokens and every decode step slides the window.
  const std::vector<std::vector<int32_t>> prompts = {{2, 5},
                                                     {2, 5, 7, 1, 9, 3}};
  const std::vector<int32_t> decoded = {4, 8, 6, 10, 11, 12, 13};

  for (const std::vector<int32_t>& prompt : prompts) {
    const int prompt_len = static_cast<int>(prompt.size());
    const int max_cache_len = prompt_len + static_cast<int>(decoded.size());
    SCOPED_TRACE(absl::StrCat("prompt of ", prompt_len, " tokens"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        BuiltGraphs graphs,
        BuildModelGraphs<Tag>(config, prompt_len, model.weights));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        Runner prefill_runner,
        Runner::Create(graphs.prefill_outputs.GetAllHandles()));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        Runner decode_runner,
        Runner::Create(graphs.decode_outputs.GetAllHandles()));

    PrefillTiming prefill_timing;
    ASSERT_THAT(ExecutePrefillPass(prefill_runner, graphs.prefill_inputs,
                                   graphs.prefill_outputs, config, prompt,
                                   *model.token_embedding,
                                   model.per_layer_embedding.get(),
                                   prefill_timing),
                IsOk());

    const std::vector<int> sharing_patterns = GetKvCacheSharingPatterns(config);
    std::vector<std::optional<HostKvCache>> host_key_caches(config.num_layers);
    std::vector<std::optional<HostKvCache>> host_value_caches(
        config.num_layers);
    ASSERT_THAT(InitKvCacheFromPrefill(prefill_runner, graphs.prefill_outputs,
                                       decode_runner, graphs.decode_inputs,
                                       config, prompt_len, max_cache_len,
                                       /*batch_size=*/1, sharing_patterns,
                                       host_key_caches, host_value_caches),
                IsOk());
    // Local layer 0 only keeps the last tokens of the prompt.
    EXPECT_EQ(host_key_caches[0]->len(), std::min(prompt_len, kWindow));
    EXPECT_EQ(host_key_caches[1]->len(), prompt_len);

    std::vector<float> token_embedding(config.embed_dim);
    std::vector<float> per_layer_embedding(config.num_layers *
                                           config.per_layer_input_dim);
    std::vector<float> global_cos(config.global_key_size);
    std::vector<float> global_sin(config.global_key_size);
    std::vector<float> local_cos(config.head_dim);
    std::vector<float> local_sin(config.head_dim);
    DecodeTiming decode_timing;
    std::vector<int32_t> sequence = prompt;
    int cache_len = prompt_len;
    for (const int32_t token : decoded) {
      SCOPED_TRACE(absl::StrCat("position ", cache_len));
      ASSERT_THAT(
          ExecuteDecodeStep(
              decode_runner, graphs.decode_inputs, graphs.decode_outputs,
              config, token, cache_len, *model.token_embedding,
              model.per_layer_embedding.get(), absl::MakeSpan(token_embedding),
              absl::MakeSpan(per_layer_embedding), global_cos, global_sin,
              local_cos, local_sin, decode_timing),
          IsOk());
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          LockedBufferSpan<const float> decode_logits,
          decode_runner.template ReadOutputAs<float>(
              graphs.decode_outputs.logits));
      const std::vector<float> actual(decode_logits.begin(),
                                      decode_logits.end());

      sequence.push_back(token);
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          std::vector<float> expected,
          (LastTokenLogits<Tag, Runner>(config, sequence, model)));
      EXPECT_THAT(actual, Pointwise(FloatNear(1e-4f), expected));

      ASSERT_THAT(
          UpdateKvCache(decode_runner, graphs.decode_inputs,
                        graphs.decode_outputs, config, cache_len,
                        /*batch_size=*/1, sharing_patterns, host_key_caches,
                        host_value_caches, decode_timing),
          IsOk());
      ++cache_len;
      EXPECT_EQ(host_key_caches[0]->len(), std::min(cache_len, kWindow));
      EXPECT_EQ(host_key_caches[1]->len(), cache_len);
    }
  }
}

TEST(CreateGemma4InputsTest, RejectsInvalidOrOverflowingPerLayerDim) {
  Config config = TinyConfig();
  config.num_layers = 100000;
  config.per_layer_input_dim = 100000;
  EXPECT_THAT(CreateGemma4Inputs(config, /*input_seq_len=*/1,
                                 /*kv_cache_len=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  config = TinyConfig();
  config.per_layer_input_dim = -1;
  EXPECT_THAT(CreateGemma4Inputs(config, /*input_seq_len=*/1,
                                 /*kv_cache_len=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  config = TinyConfig();
  config.num_layers = -1;
  EXPECT_THAT(CreateGemma4Inputs(config, /*input_seq_len=*/1,
                                 /*kv_cache_len=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CheckSlidingWindowSizeTest, RejectsASlidingWindowOfOneToken) {
  Config config = TinyConfig();
  config.sliding_window_size = 1;
  EXPECT_THAT(CheckSlidingWindowSize(config),
              StatusIs(absl::StatusCode::kInvalidArgument));
  config.sliding_window_size = 0;
  EXPECT_THAT(CheckSlidingWindowSize(config), IsOk());
  EXPECT_THAT(CheckSlidingWindowSize(TinyConfig()), IsOk());
}

TYPED_TEST(Gemma4RuntimeTest, OneTokenPromptPrefillsAndDecodes) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;

  const Config config = TinyConfig();
  // Only BOS: the prefill pass sees a single token.
  const std::vector<int32_t> prompt = {2};
  const std::vector<int32_t> decoded = {5, 7};
  const int max_cache_len = 1 + static_cast<int>(decoded.size());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs, BuildModelGraphs<Tag>(config, /*seq_len=*/1,
                                                model.weights));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner prefill_runner,
      Runner::Create(graphs.prefill_outputs.GetAllHandles()));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner decode_runner,
      Runner::Create(graphs.decode_outputs.GetAllHandles()));

  PrefillTiming prefill_timing;
  EXPECT_THAT(
      ExecutePrefillPass(prefill_runner, graphs.prefill_inputs,
                         graphs.prefill_outputs, config, /*input_tokens=*/{},
                         *model.token_embedding,
                         model.per_layer_embedding.get(), prefill_timing),
      StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_THAT(ExecutePrefillPass(prefill_runner, graphs.prefill_inputs,
                                 graphs.prefill_outputs, config, prompt,
                                 *model.token_embedding,
                                 model.per_layer_embedding.get(),
                                 prefill_timing),
              IsOk());

  const std::vector<int> sharing_patterns = GetKvCacheSharingPatterns(config);
  std::vector<std::optional<HostKvCache>> host_key_caches(config.num_layers);
  std::vector<std::optional<HostKvCache>> host_value_caches(config.num_layers);
  ASSERT_THAT(InitKvCacheFromPrefill(
                  prefill_runner, graphs.prefill_outputs, decode_runner,
                  graphs.decode_inputs, config, /*cache_len=*/1, max_cache_len,
                  /*batch_size=*/1, sharing_patterns, host_key_caches,
                  host_value_caches),
              IsOk());
  EXPECT_EQ(host_key_caches[0]->len(), 1);
  EXPECT_EQ(host_key_caches[1]->len(), 1);

  std::vector<float> token_embedding(config.embed_dim);
  std::vector<float> per_layer_embedding(config.num_layers *
                                         config.per_layer_input_dim);
  std::vector<float> global_cos(config.global_key_size);
  std::vector<float> global_sin(config.global_key_size);
  std::vector<float> local_cos(config.head_dim);
  std::vector<float> local_sin(config.head_dim);
  DecodeTiming decode_timing;
  std::vector<int32_t> sequence = prompt;
  int cache_len = 1;
  for (const int32_t token : decoded) {
    SCOPED_TRACE(absl::StrCat("position ", cache_len));
    ASSERT_THAT(
        ExecuteDecodeStep(decode_runner, graphs.decode_inputs,
                          graphs.decode_outputs, config, token, cache_len,
                          *model.token_embedding,
                          model.per_layer_embedding.get(),
                          absl::MakeSpan(token_embedding),
                          absl::MakeSpan(per_layer_embedding), global_cos,
                          global_sin, local_cos, local_sin, decode_timing),
        IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        LockedBufferSpan<const float> decode_logits,
        decode_runner.template ReadOutputAs<float>(
            graphs.decode_outputs.logits));
    const std::vector<float> actual(decode_logits.begin(), decode_logits.end());

    sequence.push_back(token);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        std::vector<float> expected,
        (LastTokenLogits<Tag, Runner>(config, sequence, model)));
    EXPECT_THAT(actual, Pointwise(FloatNear(1e-4f), expected));

    ASSERT_THAT(UpdateKvCache(decode_runner, graphs.decode_inputs,
                              graphs.decode_outputs, config, cache_len,
                              /*batch_size=*/1, sharing_patterns,
                              host_key_caches, host_value_caches,
                              decode_timing),
                IsOk());
    ++cache_len;
  }
}

// Decodes `decoded` after prefilling `prompt` and checks the logits of every
// step against a prefill of the whole sequence.
template <class Tag, class Runner>
void ExpectDecodeMatchesPrefill(const Config& config,
                                const std::vector<int32_t>& prompt,
                                const std::vector<int32_t>& decoded) {
  const int prompt_len = static_cast<int>(prompt.size());
  const int max_cache_len = prompt_len + static_cast<int>(decoded.size());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs,
      BuildModelGraphs<Tag>(config, prompt_len, model.weights));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner prefill_runner,
      Runner::Create(graphs.prefill_outputs.GetAllHandles()));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner decode_runner,
      Runner::Create(graphs.decode_outputs.GetAllHandles()));

  PrefillTiming prefill_timing;
  ASSERT_THAT(ExecutePrefillPass(prefill_runner, graphs.prefill_inputs,
                                 graphs.prefill_outputs, config, prompt,
                                 *model.token_embedding,
                                 model.per_layer_embedding.get(),
                                 prefill_timing),
              IsOk());

  const std::vector<int> sharing_patterns = GetKvCacheSharingPatterns(config);
  std::vector<std::optional<HostKvCache>> host_key_caches(config.num_layers);
  std::vector<std::optional<HostKvCache>> host_value_caches(config.num_layers);
  ASSERT_THAT(InitKvCacheFromPrefill(prefill_runner, graphs.prefill_outputs,
                                     decode_runner, graphs.decode_inputs,
                                     config, prompt_len, max_cache_len,
                                     /*batch_size=*/1, sharing_patterns,
                                     host_key_caches, host_value_caches),
              IsOk());

  std::vector<float> token_embedding(config.embed_dim);
  std::vector<float> per_layer_embedding(config.num_layers *
                                         config.per_layer_input_dim);
  std::vector<float> global_cos(config.global_key_size);
  std::vector<float> global_sin(config.global_key_size);
  std::vector<float> local_cos(config.head_dim);
  std::vector<float> local_sin(config.head_dim);
  DecodeTiming decode_timing;
  std::vector<int32_t> sequence = prompt;
  int cache_len = prompt_len;
  for (const int32_t token : decoded) {
    SCOPED_TRACE(absl::StrCat("position ", cache_len));
    ASSERT_THAT(
        ExecuteDecodeStep(decode_runner, graphs.decode_inputs,
                          graphs.decode_outputs, config, token, cache_len,
                          *model.token_embedding,
                          model.per_layer_embedding.get(),
                          absl::MakeSpan(token_embedding),
                          absl::MakeSpan(per_layer_embedding), global_cos,
                          global_sin, local_cos, local_sin, decode_timing),
        IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        LockedBufferSpan<const float> decode_logits,
        decode_runner.template ReadOutputAs<float>(
            graphs.decode_outputs.logits));
    const std::vector<float> actual(decode_logits.begin(), decode_logits.end());

    sequence.push_back(token);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        std::vector<float> expected,
        (LastTokenLogits<Tag, Runner>(config, sequence, model)));
    EXPECT_THAT(actual, Pointwise(FloatNear(1e-4f), expected));

    ASSERT_THAT(UpdateKvCache(decode_runner, graphs.decode_inputs,
                              graphs.decode_outputs, config, cache_len,
                              /*batch_size=*/1, sharing_patterns,
                              host_key_caches, host_value_caches,
                              decode_timing),
                IsOk());
    ++cache_len;
  }
}

TYPED_TEST(Gemma4RuntimeTest, Dense31BDecodeMatchesFullSequencePrefill) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;
  ExpectDecodeMatchesPrefill<Tag, Runner>(TinyDense31BConfig(),
                                          /*prompt=*/{2, 5, 7, 1, 9, 3},
                                          /*decoded=*/{4, 8, 6, 10});
}

TYPED_TEST(Gemma4RuntimeTest, TokensPastThePerLayerVocabUseTokenZero) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;
  Config config = TinyConfig();
  config.vocab_size_per_layer_input = 8;
  // The per-layer embeddings of the tokens past the per-layer vocabulary are
  // never read: making them NaN would poison the logits otherwise.
  absl::flat_hash_map<std::string, TensorHandle> weights =
      CreateWeights(config);
  const int row_size = config.num_layers * config.per_layer_input_dim;
  std::vector<float> per_layer_table(config.vocab_size * row_size, 0.5f);
  std::fill(per_layer_table.begin() + 8 * row_size, per_layer_table.end(),
            std::numeric_limits<float>::quiet_NaN());
  weights.insert_or_assign(
      "model.embed_tokens_per_layer.weight",
      TensorHandle({.name = "model.embed_tokens_per_layer.weight",
                    .type = Type::kFP32,
                    .shape = {config.vocab_size, row_size},
                    .buffer = per_layer_table}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model,
                                  CreateTinyModel(config, std::move(weights)));

  const std::vector<int32_t> prompt = {2, 12, 9};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::vector<float> logits,
      (LastTokenLogits<Tag, Runner>(config, prompt, model)));
  for (const float logit : logits) {
    ASSERT_TRUE(std::isfinite(logit));
  }
}

TYPED_TEST(Gemma4RuntimeTest, PrefillAndDecodeDrawTheirTokensWithTheSampler) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;

  const Config config = TinyConfig();
  const std::vector<int32_t> prompt = {2, 5, 7};
  const int prompt_len = static_cast<int>(prompt.size());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs,
      BuildModelGraphs<Tag>(config, prompt_len, model.weights));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner prefill_runner,
      Runner::Create(graphs.prefill_outputs.GetAllHandles()));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner decode_runner,
      Runner::Create(graphs.decode_outputs.GetAllHandles()));
  // `top_k = 1` always picks the most likely token, like no sampler.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler greedy,
      Gemma4Sampler::Create({.temperature = 1.0f, .top_k = 1}));
  const SamplerOptions stochastic_options = {.temperature = 2.0f, .seed = 11};

  PrefillTiming prefill_timing;
  auto prefill = [&](Gemma4Sampler* sampler) {
    return ExecutePrefillPass(
        prefill_runner, graphs.prefill_inputs, graphs.prefill_outputs, config,
        prompt, *model.token_embedding, model.per_layer_embedding.get(),
        prefill_timing, sampler);
  };
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const int32_t most_likely, prefill(nullptr));
  EXPECT_THAT(prefill(&greedy), IsOkAndHolds(most_likely));
  // Samplers with the same seed draw the same tokens.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler sampler_a,
                                  Gemma4Sampler::Create(stochastic_options));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler sampler_b,
                                  Gemma4Sampler::Create(stochastic_options));
  for (int i = 0; i < 8; ++i) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const int32_t token, prefill(&sampler_a));
    EXPECT_THAT(prefill(&sampler_b), IsOkAndHolds(token));
    EXPECT_GE(token, 0);
    EXPECT_LT(token, config.vocab_size);
  }

  const std::vector<int> sharing_patterns = GetKvCacheSharingPatterns(config);
  std::vector<std::optional<HostKvCache>> host_key_caches(config.num_layers);
  std::vector<std::optional<HostKvCache>> host_value_caches(config.num_layers);
  ASSERT_THAT(InitKvCacheFromPrefill(prefill_runner, graphs.prefill_outputs,
                                     decode_runner, graphs.decode_inputs,
                                     config, prompt_len, prompt_len + 1,
                                     /*batch_size=*/1, sharing_patterns,
                                     host_key_caches, host_value_caches),
              IsOk());
  std::vector<float> token_embedding(config.embed_dim);
  std::vector<float> per_layer_embedding(config.num_layers *
                                         config.per_layer_input_dim);
  std::vector<float> global_cos(config.global_key_size);
  std::vector<float> global_sin(config.global_key_size);
  std::vector<float> local_cos(config.head_dim);
  std::vector<float> local_sin(config.head_dim);
  DecodeTiming decode_timing;
  // Decodes the same position again at each call.
  auto decode = [&](Gemma4Sampler* sampler) {
    return ExecuteDecodeStep(
        decode_runner, graphs.decode_inputs, graphs.decode_outputs, config,
        most_likely, prompt_len, *model.token_embedding,
        model.per_layer_embedding.get(), absl::MakeSpan(token_embedding),
        absl::MakeSpan(per_layer_embedding), global_cos, global_sin, local_cos,
        local_sin, decode_timing, sampler);
  };
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const int32_t next_most_likely,
                                  decode(nullptr));
  EXPECT_THAT(decode(&greedy), IsOkAndHolds(next_most_likely));
  for (int i = 0; i < 8; ++i) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const int32_t token, decode(&sampler_a));
    EXPECT_THAT(decode(&sampler_b), IsOkAndHolds(token));
    EXPECT_GE(token, 0);
    EXPECT_LT(token, config.vocab_size);
  }
}

// Writes `contents` to `path`.
void WriteFile(const std::filesystem::path& path, absl::string_view contents) {
  std::ofstream file(path);
  ASSERT_TRUE(file.is_open()) << path;
  file << contents;
}

TEST(ResolveConfigTest, PrefersTheConfigJsonNextToTheWeights) {
  SafetensorFileGuard file =
      CreateTempSafetensor({{.name = "model.language_model.norm.weight",
                             .type = Type::kFP32,
                             .shape = {1536},
                             .buffer = std::vector<float>(1536, 1.0f)}},
                           /*quant_config_json=*/"");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                  SafetensorLoader::Load(file.GetPath()));
  const std::filesystem::path weights_path(file.GetPath());

  // Without config.json: the variant, else the one of the weights.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Config config,
      ResolveConfig(weights_path.string(), std::nullopt, loader));
  EXPECT_EQ(config.embed_dim, 1536);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      config, ResolveConfig(weights_path.string(), ModelVariant::k31B, loader));
  EXPECT_EQ(config.embed_dim, 5376);

  // With config.json, for the weights file or their directory.
  WriteFile(weights_path.parent_path() / "config.json", R"json({
    "vocab_size": 16, "hidden_size": 1536, "intermediate_size": 16,
    "num_hidden_layers": 4, "num_attention_heads": 2,
    "num_key_value_heads": 2, "head_dim": 4, "global_head_dim": 8,
    "sliding_window_pattern": 2})json");
  for (const std::filesystem::path& path :
       {weights_path, weights_path.parent_path()}) {
    SCOPED_TRACE(path.string());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        config, ResolveConfig(path.string(), std::nullopt, loader));
    EXPECT_EQ(config.num_layers, 4);
    EXPECT_EQ(config.attention_pattern_size, 2);
  }
  // An explicit variant wins over config.json.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      config, ResolveConfig(weights_path.string(), ModelVariant::kE2B, loader));
  EXPECT_EQ(config.num_layers, 35);

  // A config.json of other weights (another hidden size) is rejected.
  WriteFile(weights_path.parent_path() / "config.json", R"json({
    "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
    "num_hidden_layers": 4, "num_attention_heads": 2,
    "num_key_value_heads": 2, "head_dim": 4})json");
  EXPECT_THAT(ResolveConfig(weights_path.string(), std::nullopt, loader),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr("--variant")));

  // A broken config.json isn't silently ignored.
  WriteFile(weights_path.parent_path() / "config.json", "{");
  EXPECT_THAT(ResolveConfig(weights_path.string(), std::nullopt, loader),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(DeduceModelVariantTest, ReadsTheNormOfEveryTextModelPrefix) {
  for (const absl::string_view name :
       {"model.norm.weight", "model.language_model.norm.weight",
        "language_model.model.norm.weight",
        "language_model.model.layers.0.input_layernorm.weight"}) {
    SCOPED_TRACE(name);
    SafetensorFileGuard file = CreateTempSafetensor(
        {{.name = std::string(name),
          .type = Type::kFP32,
          .shape = {2560},
          .buffer = std::vector<float>(2560, 1.0f)}},
        /*quant_config_json=*/"");
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                    SafetensorLoader::Load(file.GetPath()));
    EXPECT_THAT(DeduceModelVariant(loader), IsOkAndHolds(ModelVariant::kE4B));
  }
}

TEST(DeduceModelVariantTest, UsesTheHiddenSizeOfTheWeights) {
  for (const auto& [hidden_size, variant] :
       {std::pair{1536, ModelVariant::kE2B},
        std::pair{2560, ModelVariant::kE4B},
        std::pair{5376, ModelVariant::k31B}}) {
    SafetensorFileGuard file = CreateTempSafetensor(
        {{.name = "model.norm.weight",
          .type = Type::kFP32,
          .shape = {hidden_size},
          .buffer = std::vector<float>(hidden_size, 1.0f)}},
        /*quant_config_json=*/"");
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                    SafetensorLoader::Load(file.GetPath()));
    EXPECT_THAT(DeduceModelVariant(loader), IsOkAndHolds(variant))
        << hidden_size;
  }

  SafetensorFileGuard file =
      CreateTempSafetensor({{.name = "model.norm.weight",
                             .type = Type::kFP32,
                             .shape = {8},
                             .buffer = std::vector<float>(8, 1.0f)}},
                           /*quant_config_json=*/"");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(SafetensorLoader loader,
                                  SafetensorLoader::Load(file.GetPath()));
  EXPECT_THAT(DeduceModelVariant(loader),
              StatusIs(absl::StatusCode::kInvalidArgument));

  SafetensorFileGuard missing_norm =
      CreateTempSafetensor({{.name = "unrelated.weight",
                             .type = Type::kFP32,
                             .shape = {8},
                             .buffer = std::vector<float>(8, 1.0f)}},
                           /*quant_config_json=*/"");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      SafetensorLoader missing_loader,
      SafetensorLoader::Load(missing_norm.GetPath()));
  EXPECT_THAT(DeduceModelVariant(missing_loader),
              StatusIs(absl::StatusCode::kNotFound));
}

TYPED_TEST(Gemma4RuntimeTest, RejectsAMissingPerLayerEmbeddingTable) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;
  const Config config = TinyConfig();
  ASSERT_GT(config.per_layer_input_dim, 0);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs,
      BuildModelGraphs<Tag>(config, /*seq_len=*/1, model.weights));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner prefill_runner,
      Runner::Create(graphs.prefill_outputs.GetAllHandles()));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner decode_runner,
      Runner::Create(graphs.decode_outputs.GetAllHandles()));

  PrefillTiming prefill_timing;
  EXPECT_THAT(
      ExecutePrefillPass(prefill_runner, graphs.prefill_inputs,
                         graphs.prefill_outputs, config,
                         /*input_tokens=*/{2}, *model.token_embedding,
                         /*emb_per_layer_table=*/nullptr, prefill_timing),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("per-layer embedding table")));

  std::vector<float> token_embedding(config.embed_dim);
  std::vector<float> per_layer_embedding(config.num_layers *
                                         config.per_layer_input_dim);
  std::vector<float> global_cos(config.global_key_size);
  std::vector<float> global_sin(config.global_key_size);
  std::vector<float> local_cos(config.head_dim);
  std::vector<float> local_sin(config.head_dim);
  DecodeTiming decode_timing;
  EXPECT_THAT(
      ExecuteDecodeStep(decode_runner, graphs.decode_inputs,
                        graphs.decode_outputs, config, /*current_token=*/5,
                        /*cache_len=*/1, *model.token_embedding,
                        /*emb_per_layer_table=*/nullptr,
                        absl::MakeSpan(token_embedding),
                        absl::MakeSpan(per_layer_embedding), global_cos,
                        global_sin, local_cos, local_sin, decode_timing),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("per-layer embedding table")));
}

// Writes a SentencePiece model whose user defined pieces at
// `kStartOfChannelToken`, `kEndOfChannelToken`, `kStartOfTurnToken` and
// `kEndOfTurnToken` are the Gemma 4 chat template markers.
void WriteChatTemplateTokenizer(const std::filesystem::path& path) {
  using ::sentencepiece::ModelProto;
  ModelProto model;
  const auto add_piece = [&model](const std::string& piece,
                                  const ModelProto::SentencePiece::Type type) {
    ModelProto::SentencePiece* sentence_piece = model.add_pieces();
    sentence_piece->set_piece(piece);
    sentence_piece->set_type(type);
    sentence_piece->set_score(type == ModelProto::SentencePiece::NORMAL ? -1.0f
                                                                        : 0.0f);
  };
  add_piece("<pad>", ModelProto::SentencePiece::CONTROL);
  add_piece("<eos>", ModelProto::SentencePiece::CONTROL);
  add_piece("<bos>", ModelProto::SentencePiece::CONTROL);
  add_piece("<unk>", ModelProto::SentencePiece::UNKNOWN);
  for (int id = 4; id <= kEndOfTurnToken; ++id) {
    switch (id) {
      case kStartOfChannelToken:
        add_piece("<|channel>", ModelProto::SentencePiece::USER_DEFINED);
        break;
      case kEndOfChannelToken:
        add_piece("<channel|>", ModelProto::SentencePiece::USER_DEFINED);
        break;
      case kStartOfTurnToken:
        add_piece("<|turn>", ModelProto::SentencePiece::USER_DEFINED);
        break;
      case kEndOfTurnToken:
        add_piece("<turn|>", ModelProto::SentencePiece::USER_DEFINED);
        break;
      default:
        add_piece(absl::StrCat("<unused", id, ">"),
                  ModelProto::SentencePiece::NORMAL);
    }
  }
  using ::sentencepiece::TrainerSpec;
  TrainerSpec& trainer_spec = *model.mutable_trainer_spec();
  trainer_spec.set_model_type(TrainerSpec::UNIGRAM);
  trainer_spec.set_vocab_size(model.pieces_size());
  trainer_spec.set_pad_id(Gemma4Tokenizer::kPadToken);
  trainer_spec.set_eos_id(Gemma4Tokenizer::kEosToken);
  trainer_spec.set_bos_id(Gemma4Tokenizer::kBosToken);
  trainer_spec.set_unk_id(3);
  model.mutable_normalizer_spec()->set_name("identity");
  model.mutable_normalizer_spec()->set_add_dummy_prefix(false);
  WriteFile(path, model.SerializeAsString());
}

TEST(FormatPromptTest, WrapsInstructionTunedPromptsInTheChatTemplate) {
  const std::filesystem::path path =
      std::filesystem::path(::testing::TempDir()) / "chat_template.model";
  WriteChatTemplateTokenizer(path);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Gemma4Tokenizer tokenizer,
                                  Gemma4Tokenizer::Load(path.string()));

  EXPECT_EQ(FormatPrompt(tokenizer, "hi", /*instruction_tuned=*/true,
                         /*empty_thought_channel=*/false),
            "<|turn>user\nhi<turn|>\n<|turn>model\n");
  EXPECT_EQ(FormatPrompt(tokenizer, "hi", /*instruction_tuned=*/true,
                         /*empty_thought_channel=*/true),
            "<|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n"
            "<channel|>");
  // Pretrained models and prompts that already follow the template are kept.
  EXPECT_EQ(FormatPrompt(tokenizer, "hi", /*instruction_tuned=*/false,
                         /*empty_thought_channel=*/true),
            "hi");
  EXPECT_EQ(FormatPrompt(tokenizer, "<|turn>user\nhi",
                         /*instruction_tuned=*/true,
                         /*empty_thought_channel=*/true),
            "<|turn>user\nhi");
}

TEST(IsStopTokenTest, StopsOnTheGenerationConfigEosTokens) {
  // `eos_token_id` of Gemma 4's generation_config.json.
  EXPECT_TRUE(IsStopToken(1));    // <eos>
  EXPECT_TRUE(IsStopToken(106));  // <turn|>
  EXPECT_TRUE(IsStopToken(50));   // <|tool_response>

  EXPECT_FALSE(IsStopToken(0));    // <pad>
  EXPECT_FALSE(IsStopToken(2));    // <bos>
  EXPECT_FALSE(IsStopToken(105));  // <|turn>
  EXPECT_FALSE(IsStopToken(51));   // <tool_response|>
}

TEST(CreateGemma4InputsTest, OneTokenPrefillHasConstantRopeTablesAndMasks) {
  const Config config = TinyConfig();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Inputs<> inputs,
      CreateGemma4Inputs(config, /*input_seq_len=*/1, /*kv_cache_len=*/0));

  for (const Tensor<>* constant :
       {&inputs.rope_global_cos, &inputs.rope_global_sin,
        &inputs.rope_local_cos, &inputs.rope_local_sin}) {
    SCOPED_TRACE(constant->GetName());
    EXPECT_THAT(constant->GetBuffer(), IsOk());
  }
  // Position 0: cos = 1 and sin = 0.
  for (const auto& [table, value] :
       std::vector<std::pair<const Tensor<>*, float>>{
           {&inputs.rope_global_cos, 1.0f},
           {&inputs.rope_global_sin, 0.0f},
           {&inputs.rope_local_cos, 1.0f},
           {&inputs.rope_local_sin, 0.0f}}) {
    SCOPED_TRACE(table->GetName());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & buffer, table->GetBuffer());
    EXPECT_THAT(buffer.Lock().As<const float>(), Each(value));
  }
  EXPECT_THAT(inputs.rope_global_cos.GetShape(), ElementsAre(1, 1, 1, 8));
  EXPECT_THAT(inputs.rope_global_sin.GetShape(), ElementsAre(1, 1, 1, 8));
  EXPECT_THAT(inputs.rope_local_cos.GetShape(), ElementsAre(1, 1, 1, 4));
  EXPECT_THAT(inputs.rope_local_sin.GetShape(), ElementsAre(1, 1, 1, 4));
  // The KV caches don't hold any past token.
  for (int i = 0; i < config.num_layers; ++i) {
    SCOPED_TRACE(absl::StrCat("layer ", i));
    EXPECT_EQ(inputs.key_caches[i].GetShape()[2], 0);
    EXPECT_EQ(inputs.value_caches[i].GetShape()[2], 0);
  }
  // A single token attends to itself.
  for (const Tensor<>* mask :
       {&inputs.global_attention_mask, &inputs.sliding_attention_mask}) {
    SCOPED_TRACE(mask->GetName());
    EXPECT_THAT(mask->GetShape(), ElementsAre(1, 1, 1, 1));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & buffer, mask->GetBuffer());
    EXPECT_THAT(buffer.Lock().As<const float>(), ElementsAre(0.0f));
  }
}

TYPED_TEST(Gemma4RuntimeTest, OneTokenPrefillMatchesAllTokensLogits) {
  using Tag = typename TypeParam::Tag;
  using Runner = typename TypeParam::Runner;

  const Config config = TinyConfig();
  const std::vector<int32_t> prompt = {2};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel model, CreateTinyModel(config));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs,
      BuildModelGraphs<Tag>(config, /*seq_len=*/1, model.weights));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Runner runner, Runner::Create(graphs.prefill_outputs.GetAllHandles()));

  // An empty prompt is rejected before timing anything.
  PrefillTiming timing;
  EXPECT_THAT(
      ExecutePrefillPass(runner, graphs.prefill_inputs, graphs.prefill_outputs,
                         config, /*input_tokens=*/{}, *model.token_embedding,
                         model.per_layer_embedding.get(), timing),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(timing.prefill.Laps().empty());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const int32_t token,
      ExecutePrefillPass(runner, graphs.prefill_inputs, graphs.prefill_outputs,
                         config, prompt, *model.token_embedding,
                         model.per_layer_embedding.get(), timing));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      LockedBufferSpan<const float> logits,
      runner.template ReadOutputAs<float>(graphs.prefill_outputs.logits));
  const std::vector<float> last_token_logits(logits.begin(), logits.end());
  ASSERT_EQ(last_token_logits.size(), static_cast<size_t>(config.vocab_size));
  int32_t argmax = 0;
  for (int32_t i = 1; i < config.vocab_size; ++i) {
    if (last_token_logits[i] > last_token_logits[argmax]) {
      argmax = i;
    }
  }
  EXPECT_EQ(token, argmax);

  // The `LogitsMode::kLastTokenOnly` prefill graph computes the logits of the
  // only token like a graph computing the logits of every token.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Inputs<> all_inputs,
      CreateGemma4Inputs(config, /*input_seq_len=*/1, /*kv_cache_len=*/0));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Outputs<Tag> tagged_all_outputs,
      BuildGemma4Graph(ChangeMixinsTo<Tag>(all_inputs), model.weights, config,
                       LogitsMode::kAllTokens));
  Gemma4Outputs<> all_outputs = ChangeMixinsTo(tagged_all_outputs);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Runner all_runner,
                                  Runner::Create(all_outputs.GetAllHandles()));
  PrefillTiming all_timing;
  EXPECT_THAT(ExecutePrefillPass(all_runner, all_inputs, all_outputs, config,
                                 prompt, *model.token_embedding,
                                 model.per_layer_embedding.get(), all_timing),
              IsOkAndHolds(token));
  EXPECT_THAT(all_runner.template ReadOutputAs<float>(all_outputs.logits),
              IsOkAndHolds(Pointwise(FloatNear(1e-6f), last_token_logits)));
}

TEST(CreateGemma4InputsTest, DecodeStepRopeTablesAndMasksAreSetPerStep) {
  const Config config = TinyConfig();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Inputs<> inputs,
      CreateGemma4Inputs(config, /*input_seq_len=*/1, /*kv_cache_len=*/1));

  EXPECT_THAT(inputs.rope_global_cos.GetBuffer(), Not(IsOk()));
  EXPECT_THAT(inputs.global_attention_mask.GetBuffer(), Not(IsOk()));
  EXPECT_THAT(inputs.global_attention_mask.GetShape(), ElementsAre(1, 1, 1, 2));
  for (const Tensor<>* per_step :
       {&inputs.rope_global_sin, &inputs.rope_local_cos, &inputs.rope_local_sin,
        &inputs.sliding_attention_mask}) {
    SCOPED_TRACE(per_step->GetName());
    EXPECT_THAT(per_step->GetBuffer(), Not(IsOk()));
  }
  // The local layers attend to the past token and the current one.
  EXPECT_THAT(inputs.sliding_attention_mask.GetShape(),
              ElementsAre(1, 1, 1, 2));
}

TEST(CreateGemma4InputsTest, Dense31BKvCachesHaveTheKvHeadsOfTheirLayer) {
  const Config config = TinyDense31BConfig();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Inputs<> inputs,
      CreateGemma4Inputs(config, /*input_seq_len=*/1, /*kv_cache_len=*/2));
  // Layer 0 is local, layer 1 global.
  EXPECT_THAT(inputs.key_caches[0].GetShape(), ElementsAre(1, 2, 2, 4));
  EXPECT_THAT(inputs.value_caches[1].GetShape(), ElementsAre(1, 1, 2, 8));
  // No per-layer inputs.
  EXPECT_EQ(inputs.per_layer_token_embeddings, TensorHandle::Invalid());
}

TEST(CreateGemma4InputsTest, RejectsInvalidLengths) {
  const Config config = TinyConfig();
  EXPECT_THAT(CreateGemma4Inputs(config, /*input_seq_len=*/0,
                                 /*kv_cache_len=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CreateGemma4Inputs(config, /*input_seq_len=*/-1,
                                 /*kv_cache_len=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CreateGemma4Inputs(config, /*input_seq_len=*/1,
                                 /*kv_cache_len=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CreateGemma4Inputs(config, /*input_seq_len=*/2,
                                 /*kv_cache_len=*/3),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(Gemma4XnnpackEvictionTest,
     ReleasesPackedWeightBuffersAndPrefillRunnerBeforeDecode) {
  const Config config = TinyConfig();
  const std::vector<int32_t> prompt = {2, 5, 7, 1, 9};
  const std::vector<int32_t> decoded = {4, 8, 6};
  const int prompt_len = static_cast<int>(prompt.size());
  const int max_cache_len = prompt_len + static_cast<int>(decoded.size());

  // Build a reference model for expected logits and a separate loader-backed
  // mapping so `ReleaseTensorsNotPinned()` drops cached weights.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TinyModel ref_model, CreateTinyModel(config));

  absl::flat_hash_map<std::string, TensorHandle> source_weights =
      CreateWeights(config);
  absl::flat_hash_map<std::string, std::string> name_mapping;
  for (const auto& [name, _] : source_weights) {
    name_mapping.emplace(name, name);
  }
  std::weak_ptr<Buffer> weak_fc_weight;
  std::weak_ptr<Buffer> weak_norm_weight;

  // Return fresh buffers on each load so the test's source map does not keep
  // the loaded buffers alive after eviction.
  auto loader_fn =
      [&, source = std::move(source_weights)](
          absl::string_view name) -> absl::StatusOr<TensorHandle> {
    auto it = source.find(name);
    if (it == source.end()) {
      return absl::NotFoundError(absl::StrCat("Missing weight ", name));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & src_buf, it->second.GetBuffer());
    LockedBufferSpan<const std::byte> locked = src_buf.Lock();
    std::shared_ptr<Buffer> copy = OwningCpuBuffer::Copy(
        reinterpret_cast<const char*>(locked.data()), locked.size());
    if (name == "model.layers.0.mlp.gate_proj.weight") {
      weak_fc_weight = copy;
    } else if (name == "model.layers.0.input_layernorm.weight") {
      weak_norm_weight = copy;
    }
    return TensorHandle(TensorInit{.name = std::string(name),
                                   .type = it->second.GetType(),
                                   .shape = it->second.GetShape(),
                                   .buffer = std::move(copy)});
  };

  LazyTensorMapping weights(name_mapping, std::move(loader_fn));
  weights.Register<Gemma4WeightHooks>();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle embed_tokens,
                                  weights.Get("model.embed_tokens.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GemmaEmbeddingTable> token_embedding,
      GemmaEmbeddingTable::Create(embed_tokens, config.embed_dim));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle embed_per_layer,
      weights.Get("model.embed_tokens_per_layer.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GemmaEmbeddingTable> per_layer_embedding,
      GemmaEmbeddingTable::Create(
          embed_per_layer, config.num_layers * config.per_layer_input_dim));
  embed_tokens = TensorHandle::Invalid();
  embed_per_layer = TensorHandle::Invalid();

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BuiltGraphs graphs,
      BuildModelGraphs<XnnpackMixinTag>(config, prompt_len, weights));
  // The loader ran for both tracked weights, so the expiry checks below can't
  // pass vacuously.
  ASSERT_FALSE(weak_fc_weight.expired());
  ASSERT_FALSE(weak_norm_weight.expired());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      XnnpackRunner prefill_runner,
      XnnpackRunner::Create(graphs.prefill_outputs.GetAllHandles()));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      XnnpackRunner decode_runner,
      XnnpackRunner::Create(graphs.decode_outputs.GetAllHandles()));
  ASSERT_THAT(prefill_runner.PrepareRuntime(), IsOk());
  ASSERT_THAT(decode_runner.PrepareRuntime(), IsOk());

  CompiledRunners<XnnpackRunner> runners{std::move(prefill_runner),
                                         std::move(decode_runner)};
  DetachOutputHandles(graphs.prefill_outputs);
  DetachOutputHandles(graphs.decode_outputs);
  EXPECT_GT(weights.ReleaseTensorsNotPinned(), 0u);

  // Packed linear weights are evicted right after compilation; runtime-read
  // norm weights stay pinned.
  EXPECT_TRUE(weak_fc_weight.expired());
  EXPECT_FALSE(weak_norm_weight.expired());

  PrefillTiming prefill_timing;
  ASSERT_THAT(ExecutePrefillPass(*runners.prefill_runner, graphs.prefill_inputs,
                                 graphs.prefill_outputs, config, prompt,
                                 *token_embedding, per_layer_embedding.get(),
                                 prefill_timing),
              IsOk());

  const std::vector<int> sharing_patterns = GetKvCacheSharingPatterns(config);
  std::vector<std::optional<HostKvCache>> host_key_caches(config.num_layers);
  std::vector<std::optional<HostKvCache>> host_value_caches(config.num_layers);
  ASSERT_THAT(InitKvCacheFromPrefill(*runners.prefill_runner,
                                     graphs.prefill_outputs,
                                     runners.decode_runner,
                                     graphs.decode_inputs, config, prompt_len,
                                     max_cache_len, /*batch_size=*/1,
                                     sharing_patterns, host_key_caches,
                                     host_value_caches),
              IsOk());

  // Release the prefill runner and prefill graphs before decode.
  runners.prefill_runner.reset();
  graphs.prefill_inputs = {};
  graphs.prefill_outputs = {};
  EXPECT_FALSE(runners.prefill_runner.has_value());

  std::vector<float> tok_emb(config.embed_dim);
  std::vector<float> ple_emb(config.num_layers * config.per_layer_input_dim);
  std::vector<float> global_cos(config.global_key_size);
  std::vector<float> global_sin(config.global_key_size);
  std::vector<float> local_cos(config.head_dim);
  std::vector<float> local_sin(config.head_dim);
  DecodeTiming decode_timing;
  std::vector<int32_t> sequence = prompt;
  int cache_len = prompt_len;
  for (const int32_t token : decoded) {
    ASSERT_THAT(
        ExecuteDecodeStep(runners.decode_runner, graphs.decode_inputs,
                          graphs.decode_outputs, config, token, cache_len,
                          *token_embedding, per_layer_embedding.get(),
                          absl::MakeSpan(tok_emb), absl::MakeSpan(ple_emb),
                          global_cos, global_sin, local_cos, local_sin,
                          decode_timing),
        IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        LockedBufferSpan<const float> decode_logits,
        runners.decode_runner.ReadOutputAs<float>(graphs.decode_outputs.logits));
    const std::vector<float> actual(decode_logits.begin(), decode_logits.end());
    sequence.push_back(token);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        std::vector<float> expected,
        (LastTokenLogits<XnnpackMixinTag, XnnpackRunner>(config, sequence,
                                                         ref_model)));
    EXPECT_THAT(actual, Pointwise(FloatNear(1e-4f), expected));
    ASSERT_THAT(UpdateKvCache(runners.decode_runner, graphs.decode_inputs,
                              graphs.decode_outputs, config, cache_len,
                              /*batch_size=*/1, sharing_patterns,
                              host_key_caches, host_value_caches,
                              decode_timing),
                IsOk());
    ++cache_len;
  }
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4
