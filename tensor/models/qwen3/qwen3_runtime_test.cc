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

// Hermetic runtime gates of the Qwen3 decoder on XNNPACK: the shared
// `TextDecoderRuntimeTest` suite on a tiny config, the Hugging Face goldens of
// reference/qwen3_reference.py (synthetic weights, tiny / untied / Qwen3-0.6B
// layer sizes), and the checkpoint conventions (weight classes, chat
// template, GGUF names, tied vs. separate lm_head).

#include "tensor/models/qwen3/qwen3_runtime.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/testing/text_decoder_golden_test_suite.h"
#include "tensor/models/common/testing/text_decoder_runtime_test_suite.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_forward_pass.h"
#include "tensor/models/qwen3/qwen3_test_fixture.h"
#include "tensor/models/qwen3/qwen3_test_util.h"
#include "tensor/models/qwen3/qwen3_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3 {

struct Qwen3YnnpackRuntimeFixture : Qwen3RuntimeFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::YnnpackRuntimeBackend<Qwen3ModelTraits>>(
        common::YnnpackBackendOptions{.num_threads = num_threads});
  }
};

namespace {

using ::litert::tensor::examples::LazyTensorMapping;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

std::unique_ptr<RuntimeBackend> Xnnpack() {
  return Qwen3RuntimeFixture::MakeBackend(/*num_threads=*/1);
}

std::unique_ptr<RuntimeBackend> Ynnpack() {
  return Qwen3YnnpackRuntimeFixture::MakeBackend(/*num_threads=*/1);
}

// V1 / V2: prefill and teacher-forced decode logits match `Qwen3ForCausalLM`
// (transformers `modeling_qwen3`, fp32) on the same synthetic weights.
TEST(Qwen3HfGoldenTest, XnnpackMatchesTransformers) {
  ASSERT_OK_AND_ASSIGN(const std::vector<testing::HfGoldenCase> goldens,
                       testing::LoadHfGoldens());
  ASSERT_THAT(goldens, SizeIs(3));
  for (const testing::HfGoldenCase& golden : goldens) {
    ASSERT_OK_AND_ASSIGN(auto runtime,
                         Qwen3Runtime::CreateSynthetic(
                             golden.config, {.max_seq_len = 16}, Xnnpack()));
    testing::ExpectMatchesHfGolden(*runtime, golden, /*atol=*/1e-4f,
                                   /*rtol=*/1e-4f);
  }
}

TEST(Qwen3HfGoldenTest, YnnpackMatchesTransformers) {
  ASSERT_OK_AND_ASSIGN(const std::vector<testing::HfGoldenCase> goldens,
                       testing::LoadHfGoldens());
  ASSERT_THAT(goldens, SizeIs(3));
  for (const testing::HfGoldenCase& golden : goldens) {
    ASSERT_OK_AND_ASSIGN(auto runtime,
                         Qwen3Runtime::CreateSynthetic(
                             golden.config, {.max_seq_len = 16}, Ynnpack()));
    testing::ExpectMatchesHfGolden(*runtime, golden, /*atol=*/1e-4f,
                                   /*rtol=*/1e-4f);
  }
}

TEST(Qwen3WeightsTest, ClassifiesWeightsAndFormatsChatPrompt) {
  EXPECT_TRUE(weights::IsLinearWeight(weights::AttnQProj(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::AttnOProj(3)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MlpDownProj(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::kEmbedTokens));
  EXPECT_TRUE(weights::IsLinearWeight(weights::kLmHead));
  EXPECT_FALSE(weights::IsLinearWeight(weights::InputLayerNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::PostAttentionLayerNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::AttnQNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::AttnKNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::kFinalNorm));
  EXPECT_FALSE(weights::IsLinearWeight("visual.blocks.0.attn.qkv.weight"));

  // Qwen3-0.6B: 28 x 11 layer tensors, the final norm and the embedding.
  EXPECT_EQ(weights::DeclareWeights(Config::Qwen3_0_6B()).size(), 28 * 11 + 2);
  EXPECT_EQ(weights::DeclareWeights(Config::Qwen3_0_6B()).NumParameters(),
            int64_t{596049920});
  // Qwen3-8B adds its separate lm_head.
  EXPECT_NE(weights::DeclareWeights(Config::Qwen3_8B()).Find(weights::kLmHead),
            nullptr);
  EXPECT_EQ(weights::DeclareWeights(Config::Qwen3_4B()).Find(weights::kLmHead),
            nullptr);

  // The safetensors of the tied sizes also store `lm_head.weight`; it is a
  // decoder tensor (identity-mapped) that the tied graph never reads.
  const std::vector<std::string> names = {
      "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
      "model.layers.0.self_attn.q_proj.weight", "visual.patch_embed.weight"};
  const auto mapping = weights::TextDecoderNameMapping(names);
  EXPECT_EQ(mapping.size(), 4u);
  EXPECT_FALSE(mapping.contains("visual.patch_embed.weight"));

  EXPECT_EQ(Qwen3Runtime::FormatUserTurn("What is the capital of France?"),
            "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n");
  EXPECT_TRUE(Qwen3Runtime::IsEndOfTurn(kImEndToken));
  EXPECT_TRUE(Qwen3Runtime::IsEndOfTurn(kEndOfTextToken));
  EXPECT_FALSE(Qwen3Runtime::IsEndOfTurn(kImStartToken));
  EXPECT_FALSE(Qwen3Runtime::IsEndOfTurn(kThinkEndToken));
}

TEST(Qwen3WeightsTest, MapsGgufTensorNames) {
  const std::vector<std::string> gguf_names = {
      "token_embd.weight",
      "output_norm.weight",
      "output.weight",
      "blk.0.attn_norm.weight",
      "blk.0.ffn_norm.weight",
      "blk.0.attn_q.weight",
      "blk.0.attn_k.weight",
      "blk.0.attn_v.weight",
      "blk.0.attn_output.weight",
      "blk.0.attn_q_norm.weight",
      "blk.0.attn_k_norm.weight",
      "blk.27.ffn_gate.weight",
      "blk.27.ffn_up.weight",
      "blk.27.ffn_down.weight",
      "rope_freqs.weight",
      "blk.x.attn_q.weight",
  };
  const absl::flat_hash_map<std::string, std::string> mapping =
      weights::GgufTextDecoderNameMapping(gguf_names);
  EXPECT_EQ(mapping.size(), gguf_names.size() - 2);
  EXPECT_EQ(mapping.at("token_embd.weight"), weights::kEmbedTokens);
  EXPECT_EQ(mapping.at("output_norm.weight"), weights::kFinalNorm);
  EXPECT_EQ(mapping.at("output.weight"), weights::kLmHead);
  EXPECT_EQ(mapping.at("blk.0.attn_norm.weight"), weights::InputLayerNorm(0));
  EXPECT_EQ(mapping.at("blk.0.ffn_norm.weight"),
            weights::PostAttentionLayerNorm(0));
  EXPECT_EQ(mapping.at("blk.0.attn_output.weight"), weights::AttnOProj(0));
  EXPECT_EQ(mapping.at("blk.0.attn_k_norm.weight"), weights::AttnKNorm(0));
  EXPECT_EQ(mapping.at("blk.27.ffn_down.weight"), weights::MlpDownProj(27));
}

// A runtime over GGUF-named tensors (with the GGUF hooks) reproduces the
// synthetic runtime, for a tied and an untied (`output.weight`) head.
TEST(Qwen3RuntimeTest, GgufNamesAndHooksMatchSyntheticRuntime) {
  for (const bool tied : {true, false}) {
    SCOPED_TRACE(tied ? "tied" : "untied");
    Config config = testing::TinyConfig();
    config.tie_word_embeddings = tied;

    std::vector<std::string> gguf_names = {"token_embd.weight",
                                           "output_norm.weight"};
    if (!tied) gguf_names.push_back("output.weight");
    for (int l = 0; l < config.num_hidden_layers; ++l) {
      for (absl::string_view suffix :
           {"attn_norm", "ffn_norm", "attn_q", "attn_k", "attn_v",
            "attn_output", "attn_q_norm", "attn_k_norm", "ffn_gate", "ffn_up",
            "ffn_down"}) {
        gguf_names.push_back(absl::StrCat("blk.", l, ".", suffix, ".weight"));
      }
    }
    const absl::flat_hash_map<std::string, std::string> name_mapping =
        weights::GgufTextDecoderNameMapping(gguf_names);
    ASSERT_EQ(name_mapping.size(), gguf_names.size());
    EXPECT_THAT(weights::DeclareWeights(config).Missing(name_mapping),
                ::testing::IsEmpty());

    LazyTensorMapping synthetic =
        weights::DeclareWeights(config).SyntheticWeights();
    absl::flat_hash_map<std::string, TensorHandle> gguf_tensors;
    for (const auto& [gguf_name, model_name] : name_mapping) {
      ASSERT_OK_AND_ASSIGN(TensorHandle tensor, synthetic.Get(model_name));
      gguf_tensors.emplace(gguf_name, std::move(tensor));
    }
    LazyTensorMapping gguf_weights(
        name_mapping,
        [gguf_tensors = std::move(gguf_tensors)](
            absl::string_view gguf_name) -> absl::StatusOr<TensorHandle> {
          auto it = gguf_tensors.find(gguf_name);
          if (it == gguf_tensors.end()) {
            return absl::NotFoundError(absl::StrCat("Missing ", gguf_name));
          }
          return it->second;
        });

    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Qwen3Runtime> gguf_runtime,
        Qwen3Runtime::CreateFromWeights(
            config, std::move(gguf_weights),
            RuntimeOptions{.gguf_path = "synthetic.gguf", .max_seq_len = 8},
            Xnnpack()));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Qwen3Runtime> ref_runtime,
        Qwen3Runtime::CreateSynthetic(config, {.max_seq_len = 8}, Xnnpack()));

    ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_prefill,
                         gguf_runtime->Prefill({1, 3, 5}));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_prefill,
                         ref_runtime->Prefill({1, 3, 5}));
    EXPECT_THAT(gguf_prefill, Pointwise(FloatNear(1e-6f), ref_prefill));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_decode,
                         gguf_runtime->Decode(2));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_decode,
                         ref_runtime->Decode(2));
    EXPECT_THAT(gguf_decode, Pointwise(FloatNear(1e-6f), ref_decode));
  }
}

// The separate lm_head (Qwen3-8B and larger) is read instead of the
// embedding table, and load-time quantization keeps decode consistent with
// prefill.
TEST(Qwen3RuntimeTest, SeparateLmHeadIsUsedAndQuantizes) {
  Config tied = testing::TinyQuantizableConfig();
  Config untied = tied;
  untied.tie_word_embeddings = false;
  ASSERT_OK_AND_ASSIGN(
      auto tied_runtime,
      Qwen3Runtime::CreateSynthetic(tied, {.max_seq_len = 8}, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(
      auto untied_runtime,
      Qwen3Runtime::CreateSynthetic(untied, {.max_seq_len = 8}, Xnnpack()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> tied_logits,
                       tied_runtime->Prefill({1, 3, 5, 2}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> untied_logits,
                       untied_runtime->Prefill({1, 3, 5, 2}));
  // Same body weights (the lm_head is declared last), different heads.
  ASSERT_EQ(tied_logits.size(), untied_logits.size());
  EXPECT_THAT(untied_logits,
              ::testing::Not(Pointwise(FloatNear(1e-3f), tied_logits)));

  for (const common::WeightQuantization scheme :
       {common::WeightQuantization::kInt8Channel,
        common::WeightQuantization::kQ4_0}) {
    SCOPED_TRACE(common::WeightQuantizationName(scheme));
    ASSERT_OK_AND_ASSIGN(
        auto runtime,
        Qwen3Runtime::CreateSynthetic(
            untied, {.max_seq_len = 8, .weight_quantization = scheme},
            Xnnpack()));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> full,
                         runtime->Prefill({1, 3, 5, 2}));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix,
                         runtime->Prefill({1, 3, 5}));
    (void)prefix;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> decode, runtime->Decode(2));
    EXPECT_THAT(decode,
                Pointwise(FloatNear(2e-2f),
                          absl::MakeConstSpan(full).last(untied.vocab_size)));
  }
}

}  // namespace
}  // namespace litert::tensor::models::qwen3

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderRuntimeTest,
                               qwen3::Qwen3RuntimeFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderGoldenTest,
                               qwen3::Qwen3RuntimeFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(Ynnpack, TextDecoderRuntimeTest,
                               qwen3::Qwen3YnnpackRuntimeFixture);
}  // namespace litert::tensor::models::common::testing
