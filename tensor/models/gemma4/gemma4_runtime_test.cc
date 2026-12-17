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

// Hermetic runtime gates of the Gemma 4 decoder:
//   - the shared `TextDecoderRuntimeTest` suite on an E2B-style 4-layer hybrid
//     (sliding + full attention, PLE, KV cache sharing, double-wide MLP)
//     configuration;
//   - Hugging Face (`model.language_model.*`) and GGUF (`blk.<i>.*`) tensor
//     name mappings and hooks;
//   - 26B-A4B-style parallel Sparse MoE + `attention_k_eq_v` prefill/decode
//     parity across FP32, INT8 per-channel, Q4_0, and fused 3-D HF
//     `experts.gate_up_proj` weights.

#include "tensor/models/gemma4/gemma4_runtime.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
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
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/testing/text_decoder_golden_test_suite.h"
#include "tensor/models/common/testing/text_decoder_runtime_test_suite.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/transformer_ops_graph.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_test_fixture.h"
#include "tensor/models/gemma4/gemma4_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::gemma4 {

namespace {

using ::litert::tensor::examples::LazyTensorMapping;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

TEST(Gemma4WeightsTest,
     ClassifiesWeightsNormalizesMultimodalPrefixesAndFormatsChatPrompt) {
  EXPECT_TRUE(weights::IsLinearWeight(weights::kEmbedTokens));
  EXPECT_FALSE(weights::IsLinearWeight(weights::kEmbedTokensPerLayer));
  EXPECT_TRUE(weights::IsLinearWeight(weights::kPerLayerModelProjection));
  EXPECT_TRUE(weights::IsLinearWeight(weights::AttnQProj(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MlpGateProj(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::PerLayerInputGate(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::PerLayerProjection(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MoeGateExps(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MoeUpExps(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MoeDownExps(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MoeFusedGateUpExps(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MoeFusedDownExps(0)));

  EXPECT_FALSE(weights::IsLinearWeight(weights::kFinalNorm));
  EXPECT_FALSE(weights::IsLinearWeight(weights::kPerLayerProjectionNorm));
  EXPECT_FALSE(weights::IsLinearWeight(weights::InputLayerNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::AttnQNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::PostPerLayerInputNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::LayerScalar(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::MoeRouterGate(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::MoeRouterScale(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::MoePerExpertScale(0)));

  EXPECT_TRUE(weights::IsTextDecoderTensor(
      "model.language_model.layers.0.self_attn.q_proj.weight"));
  EXPECT_TRUE(
      weights::IsTextDecoderTensor("model.layers.0.self_attn.q_proj.weight"));
  EXPECT_FALSE(weights::IsTextDecoderTensor(
      "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight"));
  EXPECT_FALSE(weights::IsTextDecoderTensor(
      "model.audio_tower.layers.0.self_attn.q_proj.weight"));
  EXPECT_FALSE(weights::IsTextDecoderTensor(
      "model.embed_vision.embedding_projection.weight"));
  EXPECT_FALSE(weights::IsTextDecoderTensor(
      "model.embed_audio.embedding_projection.weight"));

  const std::vector<std::string> ckpt_names = {
      "model.language_model.embed_tokens.weight",
      "model.language_model.layers.0.layer_scalar",
      "model.vision_tower.encoder.layers.0.mlp.fc1.weight",
  };
  const auto mapped = weights::TextDecoderNameMapping(ckpt_names);
  EXPECT_EQ(mapped.size(), 2u);
  EXPECT_EQ(mapped.at("model.language_model.embed_tokens.weight"),
            weights::kEmbedTokens);
  EXPECT_EQ(mapped.at("model.language_model.layers.0.layer_scalar"),
            weights::LayerScalar(0));

  EXPECT_EQ(Gemma4Runtime::FormatUserTurn("Hello"),
            "<bos><|turn>user\nHello<turn|>\n<|turn>model\n");
  EXPECT_TRUE(Gemma4Runtime::IsEndOfTurn(kTurnEndToken));
  EXPECT_TRUE(Gemma4Runtime::IsEndOfTurn(kEosToken));
  EXPECT_FALSE(Gemma4Runtime::IsEndOfTurn(kBosToken));
}

TEST(Gemma4RuntimeTest, GgufE2bLoaderAndHooksMatchSyntheticRuntimeDecode) {
  const Config config = Gemma4RuntimeFixture::TinyConfig();
  const int vocab = config.vocab_size;

  // Layers 0 (sliding) and 1 (full) own KV caches; layers 2 (sliding) and 3
  // (full) are KV-shared (`IsKvSharedLayer(l) == true`) and therefore omit K/V
  // projections and K-norm.
  const std::vector<std::string> gguf_names = {
      "token_embd.weight",
      "per_layer_token_embd.weight",
      "per_layer_model_proj.weight",
      "per_layer_proj_norm.weight",
      "output_norm.weight",
      // Layer 0 (sliding attention, owns KV cache).
      "blk.0.attn_norm.weight",
      "blk.0.post_attention_norm.weight",
      "blk.0.ffn_norm.weight",
      "blk.0.post_ffw_norm.weight",
      "blk.0.layer_output_scale.weight",
      "blk.0.attn_q.weight",
      "blk.0.attn_q_norm.weight",
      "blk.0.attn_k.weight",
      "blk.0.attn_k_norm.weight",
      "blk.0.attn_v.weight",
      "blk.0.attn_output.weight",
      "blk.0.ffn_gate.weight",
      "blk.0.ffn_up.weight",
      "blk.0.ffn_down.weight",
      "blk.0.inp_gate.weight",
      "blk.0.proj.weight",
      "blk.0.post_norm.weight",
      // Layer 1 (full attention, owns KV cache).
      "blk.1.attn_norm.weight",
      "blk.1.post_attention_norm.weight",
      "blk.1.ffn_norm.weight",
      "blk.1.post_ffw_norm.weight",
      "blk.1.layer_output_scale.weight",
      "blk.1.attn_q.weight",
      "blk.1.attn_q_norm.weight",
      "blk.1.attn_k.weight",
      "blk.1.attn_k_norm.weight",
      "blk.1.attn_v.weight",
      "blk.1.attn_output.weight",
      "blk.1.ffn_gate.weight",
      "blk.1.ffn_up.weight",
      "blk.1.ffn_down.weight",
      "blk.1.inp_gate.weight",
      "blk.1.proj.weight",
      "blk.1.post_norm.weight",
      // Layer 2 (KV-shared from layer 0, double-wide MLP).
      "blk.2.attn_norm.weight",
      "blk.2.post_attention_norm.weight",
      "blk.2.ffn_norm.weight",
      "blk.2.post_ffw_norm.weight",
      "blk.2.layer_output_scale.weight",
      "blk.2.attn_q.weight",
      "blk.2.attn_q_norm.weight",
      "blk.2.attn_output.weight",
      "blk.2.ffn_gate.weight",
      "blk.2.ffn_up.weight",
      "blk.2.ffn_down.weight",
      "blk.2.inp_gate.weight",
      "blk.2.proj.weight",
      "blk.2.post_norm.weight",
      // Layer 3 (KV-shared from layer 1, double-wide MLP).
      "blk.3.attn_norm.weight",
      "blk.3.post_attention_norm.weight",
      "blk.3.ffn_norm.weight",
      "blk.3.post_ffw_norm.weight",
      "blk.3.layer_output_scale.weight",
      "blk.3.attn_q.weight",
      "blk.3.attn_q_norm.weight",
      "blk.3.attn_output.weight",
      "blk.3.ffn_gate.weight",
      "blk.3.ffn_up.weight",
      "blk.3.ffn_down.weight",
      "blk.3.inp_gate.weight",
      "blk.3.proj.weight",
      "blk.3.post_norm.weight",
  };
  const absl::flat_hash_map<std::string, std::string> name_mapping =
      weights::GgufTextDecoderNameMapping(gguf_names);
  ASSERT_EQ(name_mapping.size(), gguf_names.size());

  LazyTensorMapping hf_weights =
      weights::DeclareWeights(config).SyntheticWeights();
  absl::flat_hash_map<std::string, TensorHandle> gguf_tensors;
  for (const auto& [gguf_name, model_name] : name_mapping) {
    ASSERT_OK_AND_ASSIGN(TensorHandle tensor, hf_weights.Get(model_name));
    gguf_tensors.emplace(gguf_name, std::move(tensor));
  }

  LazyTensorMapping mapped_weights(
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
      std::unique_ptr<Gemma4Runtime> gguf_runtime,
      Gemma4Runtime::CreateFromWeights(
          config, std::move(mapped_weights),
          RuntimeOptions{.gguf_path = "synthetic.gguf", .max_seq_len = 8},
          Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Gemma4Runtime> ref_runtime,
      Gemma4Runtime::CreateSynthetic(
          config, {.max_seq_len = 8},
          Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));

  const std::vector<int> prefix_tokens = {1, 3, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_prefix,
                       gguf_runtime->Prefill(prefix_tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_prefix,
                       ref_runtime->Prefill(prefix_tokens));
  EXPECT_THAT(gguf_prefix, Pointwise(FloatNear(1e-5f), ref_prefix));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_decode,
                       gguf_runtime->Decode(2));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_decode,
                       ref_runtime->Decode(2));
  ASSERT_THAT(gguf_decode, SizeIs(vocab));
  EXPECT_THAT(gguf_decode, Pointwise(FloatNear(1e-5f), ref_decode));
}

TEST(Gemma4RuntimeTest,
     MoeAndKEqVPrefillAndDecodeAgreeAndSupportFusedAndGgufWeights) {
  Config config;
  config.vocab_size = 64;
  config.hidden_size = 32;
  config.intermediate_size = 64;
  config.num_hidden_layers = 2;
  config.num_attention_heads = 4;
  config.num_key_value_heads = 2;
  config.num_global_key_value_heads = 1;
  config.head_dim = 32;
  config.global_head_dim = 32;
  config.sliding_window = 16;
  config.attention_k_eq_v = true;
  config.num_kv_shared_layers = 0;
  config.hidden_size_per_layer_input = 0;
  config.use_double_wide_mlp = false;
  config.enable_moe_block = true;
  config.num_experts = 4;
  config.top_k_experts = 2;
  config.moe_intermediate_size = 32;
  config.layer_types = {LayerType::kLocalAttention,
                        LayerType::kFullAttention};

  const std::vector<int> tokens = {1, 3, 5, 2};
  std::vector<float> fp32_full_logits;
  for (common::WeightQuantization q_scheme :
       {common::WeightQuantization::kNone,
        common::WeightQuantization::kInt8Channel,
        common::WeightQuantization::kQ4_0,
        common::WeightQuantization::kMixedQ2ChannelQ4}) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Gemma4Runtime> rt,
        Gemma4Runtime::CreateSynthetic(
            config, {.max_seq_len = 8, .weight_quantization = q_scheme},
            Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                         rt->Prefill(tokens));
    if (q_scheme == common::WeightQuantization::kNone) {
      fp32_full_logits = full_logits;
    }
    ASSERT_OK_AND_ASSIGN(std::vector<float> prefix_logits,
                         rt->Prefill({1, 3, 5}));
    (void)prefix_logits;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> dec_logits, rt->Decode(2));
    EXPECT_THAT(
        dec_logits,
        Pointwise(FloatNear(1e-4f),
                  absl::MakeConstSpan(full_logits).last(config.vocab_size)));
  }

  // Verify that Hugging Face checkpoints storing fused 3-D
  // `experts.gate_up_proj [E, 2 * moe_inter, hidden]` and `experts.down_proj`
  // produce the exact same logits as split `experts.gate_proj.weight` +
  // `experts.up_proj.weight` + `experts.down_proj.weight`.
  const common::WeightMap weight_map = weights::DeclareWeights(config);
  LazyTensorMapping split_weights = weight_map.SyntheticWeights();
  absl::flat_hash_map<std::string, TensorHandle> fused_tensors;
  absl::flat_hash_map<std::string, std::string> identity_mapping;
  for (const auto& spec : weight_map.decls()) {
    ASSERT_OK_AND_ASSIGN(TensorHandle t, split_weights.Get(spec.name));
    fused_tensors.emplace(spec.name, std::move(t));
    identity_mapping.emplace(spec.name, spec.name);
  }
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    const std::string gate_name = weights::MoeGateExps(l);
    const std::string up_name = weights::MoeUpExps(l);
    const std::string down_name = weights::MoeDownExps(l);
    TensorHandle gate_t = fused_tensors.at(gate_name);
    TensorHandle up_t = fused_tensors.at(up_name);
    TensorHandle down_t = fused_tensors.at(down_name);
    fused_tensors.erase(gate_name);
    fused_tensors.erase(up_name);
    fused_tensors.erase(down_name);
    identity_mapping.erase(gate_name);
    identity_mapping.erase(up_name);
    identity_mapping.erase(down_name);

    const int num_e = config.num_experts;
    const int moe_inter = config.moe_intermediate_size;
    const int hidden = config.hidden_size;
    const size_t expert_elems = static_cast<size_t>(moe_inter) * hidden;
    std::vector<float> gate_up_buf(static_cast<size_t>(num_e) * 2 *
                                   expert_elems);
    ASSERT_OK_AND_ASSIGN(Buffer& gate_b, gate_t.GetBuffer());
    ASSERT_OK_AND_ASSIGN(Buffer& up_b, up_t.GetBuffer());
    auto gate_lock = gate_b.Lock();
    auto up_lock = up_b.Lock();
    const absl::Span<const float> gate_span = gate_lock.As<const float>();
    const absl::Span<const float> up_span = up_lock.As<const float>();
    const float* gate_ptr = gate_span.data();
    const float* up_ptr = up_span.data();
    for (int e = 0; e < num_e; ++e) {
      std::memcpy(
          gate_up_buf.data() + static_cast<size_t>(e) * 2 * expert_elems,
          gate_ptr + static_cast<size_t>(e) * expert_elems,
          expert_elems * sizeof(float));
      std::memcpy(gate_up_buf.data() +
                      (static_cast<size_t>(e) * 2 + 1) * expert_elems,
                  up_ptr + static_cast<size_t>(e) * expert_elems,
                  expert_elems * sizeof(float));
    }
    const std::string fused_gu_name = weights::MoeFusedGateUpExps(l);
    const std::string fused_down_name = weights::MoeFusedDownExps(l);
    fused_tensors.emplace(
        fused_gu_name,
        TensorHandle(TensorInit{.name = fused_gu_name,
                                .type = Type::kFP32,
                                .shape = {num_e, 2 * moe_inter, hidden},
                                .buffer = std::move(gate_up_buf)}));
    down_t.SetShape({num_e, hidden, moe_inter});
    fused_tensors.emplace(fused_down_name, std::move(down_t));
    identity_mapping.emplace(fused_gu_name, fused_gu_name);
    identity_mapping.emplace(fused_down_name, fused_down_name);
  }
  LazyTensorMapping fused_mapping(
      identity_mapping,
      [fused_tensors = std::move(fused_tensors)](
          absl::string_view name) -> absl::StatusOr<TensorHandle> {
        auto it = fused_tensors.find(name);
        if (it == fused_tensors.end()) {
          return absl::NotFoundError(absl::StrCat("Missing ", name));
        }
        return it->second;
      });
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Gemma4Runtime> fused_rt,
      Gemma4Runtime::CreateFromWeights(
          config, std::move(fused_mapping), {.max_seq_len = 8},
          Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> fused_logits,
                       fused_rt->Prefill(tokens));
  EXPECT_THAT(fused_logits, Pointwise(FloatNear(1e-5f), fp32_full_logits));

  // Verify GGUF MoE tensor name mapping for layer 1.
  const std::vector<std::string> gguf_moe_names = {
      "blk.1.ffn_gate_inp.weight",   "blk.1.ffn_gate_inp.scale",
      "blk.1.ffn_down_exps.scale",   "blk.1.ffn_gate_exps.weight",
      "blk.1.ffn_up_exps.weight",    "blk.1.ffn_down_exps.weight",
      "blk.1.pre_ffw_norm_2.weight", "blk.1.post_ffw_norm_1.weight",
      "blk.1.post_ffw_norm_2.weight",
  };
  const auto mapped = weights::GgufTextDecoderNameMapping(gguf_moe_names);
  EXPECT_EQ(mapped.size(), gguf_moe_names.size());
  EXPECT_EQ(mapped.at("blk.1.ffn_gate_inp.weight"), weights::MoeRouterGate(1));
  EXPECT_EQ(mapped.at("blk.1.ffn_gate_inp.scale"), weights::MoeRouterScale(1));
  EXPECT_EQ(mapped.at("blk.1.ffn_down_exps.scale"),
            weights::MoePerExpertScale(1));
  EXPECT_EQ(mapped.at("blk.1.ffn_gate_exps.weight"), weights::MoeGateExps(1));
  EXPECT_EQ(mapped.at("blk.1.ffn_up_exps.weight"), weights::MoeUpExps(1));
  EXPECT_EQ(mapped.at("blk.1.ffn_down_exps.weight"), weights::MoeDownExps(1));
  EXPECT_EQ(mapped.at("blk.1.pre_ffw_norm_2.weight"),
            weights::PreFeedforwardLayerNorm2(1));
  EXPECT_EQ(mapped.at("blk.1.post_ffw_norm_1.weight"),
            weights::PostFeedforwardLayerNorm1(1));
  EXPECT_EQ(mapped.at("blk.1.post_ffw_norm_2.weight"),
            weights::PostFeedforwardLayerNorm2(1));
}

TEST(Gemma4RuntimeTest,
     Bf16PerLayerEmbeddingStaysBf16WithoutWideningOrQuantization) {
  const Config config = Gemma4RuntimeFixture::TinyQuantizableConfig();
  // The synthetic weights with the PLE table converted to BF16, plus a handle
  // sharing that table so the test can inspect its type after loading.
  struct Bf16PleWeights {
    LazyTensorMapping mapping;
    TensorHandle ple = TensorHandle::Invalid();
  };
  const auto make_bf16_ple_weights = [&]() -> absl::StatusOr<Bf16PleWeights> {
    const common::WeightMap declared = weights::DeclareWeights(config);
    LazyTensorMapping base = declared.SyntheticWeights();
    absl::flat_hash_map<std::string, std::string> name_map;
    absl::flat_hash_map<std::string, TensorHandle> tensors;
    TensorHandle ple = TensorHandle::Invalid();
    for (const auto& decl : declared.decls()) {
      const std::string& name = decl.name;
      name_map.emplace(name, name);
      absl::StatusOr<TensorHandle> base_tensor = base.Get(name);
      if (!base_tensor.ok()) return base_tensor.status();
      TensorHandle t = *std::move(base_tensor);
      if (name == weights::kEmbedTokensPerLayer) {
        absl::StatusOr<Buffer&> buffer = t.GetBuffer();
        if (!buffer.ok()) return buffer.status();
        LockedBufferSpan<const std::byte> lock = buffer->Lock();
        const absl::Span<const float> src = lock.As<const float>();
        std::vector<bf16_t> bf16_data(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
          bf16_data[i] = bf16_t(src[i]);
        }
        t = TensorHandle(TensorInit{
            .name = name,
            .type = Type::kBF16,
            .shape = t.GetShape(),
            .buffer = OwningCpuBuffer::Copy<Type::kBF16>(bf16_data)});
        ple = t;
      }
      tensors.emplace(name, std::move(t));
    }
    return Bf16PleWeights{
        .mapping = LazyTensorMapping(
            name_map,
            [tensors = std::move(tensors)](
                absl::string_view name) -> absl::StatusOr<TensorHandle> {
              auto it = tensors.find(name);
              if (it == tensors.end()) {
                return absl::NotFoundError(absl::StrCat("Missing ", name));
              }
              return it->second;
            }),
        .ple = std::move(ple)};
  };

  for (common::WeightQuantization scheme :
       {common::WeightQuantization::kNone,
        common::WeightQuantization::kInt8Channel,
        common::WeightQuantization::kQ4_0}) {
    ASSERT_OK_AND_ASSIGN(Bf16PleWeights bf16_weights, make_bf16_ple_weights());
    const TensorHandle ple_handle = bf16_weights.ple;
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Gemma4Runtime> rt,
        Gemma4Runtime::CreateFromWeights(
            config, std::move(bf16_weights.mapping),
            RuntimeOptions{.max_seq_len = 8, .weight_quantization = scheme},
            Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
    // The BF16 PLE table must stay BF16 (neither widened to FP32 nor quantized)
    // because LookupEmbeddingRow decodes rows on demand.
    EXPECT_EQ(ple_handle.GetType(), Type::kBF16);

    ASSERT_OK_AND_ASSIGN(const std::vector<float> logits,
                         rt->Prefill({1, 3, 5}));
    ASSERT_THAT(logits, SizeIs(3u * static_cast<size_t>(config.vocab_size)));
  }
}

TEST(Gemma4RuntimeTest, KvOnlyPrefixPrefillMatchesFullPrefillAcrossModes) {
  const Config config = Gemma4RuntimeFixture::TinyQuantizableConfig();
  const std::vector<int> tokens = {1, 3, 5, 2, 7};
  const int vocab = config.vocab_size;

  for (common::WeightQuantization scheme :
       {common::WeightQuantization::kNone, common::WeightQuantization::kQ4_0}) {
    const float tol =
        scheme == common::WeightQuantization::kNone ? 1e-4f : 1e-3f;
    ASSERT_OK_AND_ASSIGN(
        auto ref_rt,
        Gemma4Runtime::CreateSynthetic(
            config, {.max_seq_len = 12, .weight_quantization = scheme},
            Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> full_logits,
        ref_rt->Prefill(tokens, /*last_token_logits_only=*/false));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_dec, ref_rt->Decode(4));
    const absl::Span<const float> expected_last =
        absl::MakeConstSpan(full_logits).last(vocab);

    // 1. Single-shot KV-only prefix (tokens[0..S-2]) + final decode token.
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> kv_only_last,
        ref_rt->Prefill(tokens, /*last_token_logits_only=*/true));
    ASSERT_THAT(kv_only_last, SizeIs(vocab));
    EXPECT_THAT(kv_only_last, Pointwise(FloatNear(tol), expected_last));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> kv_only_dec,
                         ref_rt->Decode(4));
    EXPECT_THAT(kv_only_dec, Pointwise(FloatNear(tol), ref_dec));

    // 2. Single-token prompt edge case (S = 1).
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> s1_full,
        ref_rt->Prefill({5}, /*last_token_logits_only=*/false));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> s1_last,
                         ref_rt->Prefill({5}, /*last_token_logits_only=*/true));
    EXPECT_THAT(s1_last, Pointwise(FloatNear(tol), s1_full));

    // 3. Chunked KV-only prefix prefill (`prefill_chunk_size = 2`).
    ASSERT_OK_AND_ASSIGN(
        auto chunk_rt,
        Gemma4Runtime::CreateSynthetic(
            config,
            {.max_seq_len = 12,
             .prefill_chunk_size = 2,
             .weight_quantization = scheme},
            Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> chunk_last,
        chunk_rt->Prefill(tokens, /*last_token_logits_only=*/true));
    ASSERT_THAT(chunk_last, SizeIs(vocab));
    EXPECT_THAT(chunk_last, Pointwise(FloatNear(tol), expected_last));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> chunk_dec,
                         chunk_rt->Decode(4));
    EXPECT_THAT(chunk_dec, Pointwise(FloatNear(tol), ref_dec));

    // 4. Bucketed Append (`prefill_buckets = {2}`).
    ASSERT_OK_AND_ASSIGN(
        auto append_rt,
        Gemma4Runtime::CreateSynthetic(
            config,
            {.max_seq_len = 12,
             .prefill_buckets = {2},
             .weight_quantization = scheme},
            Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> append_last,
                         append_rt->Append(tokens));
    ASSERT_THAT(append_last, SizeIs(vocab));
    EXPECT_THAT(append_last, Pointwise(FloatNear(tol), expected_last));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> append_dec,
                         append_rt->Decode(4));
    EXPECT_THAT(append_dec, Pointwise(FloatNear(tol), ref_dec));
  }
}

TEST(Gemma4RuntimeTest, YnnpackMatchesXnnpackPrefillAndDecode) {
  const Config config = Gemma4RuntimeFixture::TinyQuantizableConfig();
  const std::vector<int> tokens = {1, 3, 5, 2, 7};

  for (common::WeightQuantization scheme :
       {common::WeightQuantization::kNone, common::WeightQuantization::kQ4_0}) {
    // FP32 matches tightly; Q4_0 differs slightly between XNNPACK (FP16
    // blockwise scales) and YNNPACK (FP32 blockwise scales + dynamic int8
    // rounding), while preserving exact greedy token parity.
    const float tol =
        scheme == common::WeightQuantization::kNone ? 1e-3f : 0.15f;
    ASSERT_OK_AND_ASSIGN(
        auto xnn_rt,
        Gemma4Runtime::CreateSynthetic(
            config,
            {.max_seq_len = 12,
             .prefill_buckets = {4},
             .weight_quantization = scheme},
            std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
                common::XnnpackBackendOptions{.num_threads = 2})));
    ASSERT_OK_AND_ASSIGN(
        auto ynn_rt,
        Gemma4Runtime::CreateSynthetic(
            config,
            {.max_seq_len = 12,
             .prefill_buckets = {4},
             .weight_quantization = scheme},
            std::make_unique<common::YnnpackRuntimeBackend<Gemma4ModelTraits>>(
                common::YnnpackBackendOptions{.num_threads = 2})));
    ASSERT_OK(xnn_rt->Warmup());
    ASSERT_OK(ynn_rt->Warmup());

    ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_prefill,
                         xnn_rt->Append(tokens));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> ynn_prefill,
                         ynn_rt->Append(tokens));
    EXPECT_THAT(ynn_prefill, Pointwise(FloatNear(tol), xnn_prefill));

    ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_dec, xnn_rt->Decode(4));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> ynn_dec, ynn_rt->Decode(4));
    EXPECT_THAT(ynn_dec, Pointwise(FloatNear(tol), xnn_dec));

    ASSERT_OK_AND_ASSIGN(const int xnn_tok, xnn_rt->DecodeNextToken(6));
    ASSERT_OK_AND_ASSIGN(const int ynn_tok, ynn_rt->DecodeNextToken(6));
    EXPECT_EQ(ynn_tok, xnn_tok);
  }
}

TEST(Gemma4RuntimeTest, EarlySliceExactBucketAppendMatchesFullPrefill) {
  const Config config = Gemma4RuntimeFixture::TinyQuantizableConfig();
  const std::vector<int> tokens = {1, 3, 5, 2};
  const int vocab = config.vocab_size;

  ASSERT_OK_AND_ASSIGN(
      auto ref_rt, Gemma4Runtime::CreateSynthetic(
                       config, {.max_seq_len = 12},
                       Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> full_logits,
      ref_rt->Prefill(tokens, /*last_token_logits_only=*/false));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_dec, ref_rt->Decode(7));

  ASSERT_OK_AND_ASSIGN(
      auto bucket_rt,
      Gemma4Runtime::CreateSynthetic(
          config, {.max_seq_len = 12, .prefill_buckets = {4, 2}},
          Gemma4RuntimeFixture::MakeBackend(/*num_threads=*/1)));
  ASSERT_OK(bucket_rt->Warmup());
  ASSERT_OK_AND_ASSIGN(const std::vector<float> bucket_logits,
                       bucket_rt->Append(tokens));
  EXPECT_THAT(bucket_logits,
              Pointwise(FloatNear(1e-4f),
                        absl::MakeConstSpan(full_logits).last(vocab)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> bucket_dec,
                       bucket_rt->Decode(7));
  EXPECT_THAT(bucket_dec, Pointwise(FloatNear(1e-4f), ref_dec));
}

TEST(Gemma4ForwardPassTest, OmitsKvWritePosWhenNoLayerWritesKvCacheInGraph) {
  // `head_dim % 4 != 0` on every layer: `GqaAttention` skips the fused path,
  // so no layer consumes `kv_write_pos`.
  Config config = Gemma4RuntimeFixture::TinyConfig();
  config.head_dim = 6;
  config.global_head_dim = 10;
  config.global_partial_rotary_factor = 1.0f;

  LazyTensorMapping weight_map =
      weights::DeclareWeights(config).SyntheticWeights();

  ASSERT_OK_AND_ASSIGN(
      auto graph, Gemma4ModelTraits::BuildForwardGraph<MlDriftMixinTag>(
                      config, weight_map, /*seq_len=*/1, /*cache_len=*/32,
                      common::ForwardGraphOptions{.kv_cache_writes = true}));
  EXPECT_FALSE(graph.kv_write_pos.GetStatus().ok());
  for (const TensorHandle& t : graph.key_cache_writes) {
    EXPECT_FALSE(t.GetStatus().ok());
  }
  for (const TensorHandle& t : graph.value_cache_writes) {
    EXPECT_FALSE(t.GetStatus().ok());
  }
}

TEST(Gemma4ForwardPassTest,
     EnablesRingBufferSpareSlotAndPopulatesMlDriftKvCacheWrites) {
  const Config config = Gemma4RuntimeFixture::TinyConfig();
  const common::DecoderLayout layout = Gemma4ModelTraits::Layout(config);
  ASSERT_EQ(layout.layers.size(), 4u);
  // Layer 0: sliding KV owner -> spare slot enabled (capacity ==
  // sliding_window).
  EXPECT_TRUE(layout.layers[0].IsKvCache());
  EXPECT_EQ(layout.layers[0].sliding_window, config.sliding_window);
  EXPECT_TRUE(layout.layers[0].ring_buffer_spare_slot);
  EXPECT_EQ(layout.layers[0].EffectiveCacheLen(64), config.sliding_window);
  // Layer 1: full-attention KV owner -> no spare slot.
  EXPECT_TRUE(layout.layers[1].IsKvCache());
  EXPECT_EQ(layout.layers[1].sliding_window, 0);
  EXPECT_FALSE(layout.layers[1].ring_buffer_spare_slot);
  // Layers 2, 3: KV-shared -> LayerStateSpec::None().
  EXPECT_TRUE(layout.layers[2].IsNone());
  EXPECT_TRUE(layout.layers[3].IsNone());

  LazyTensorMapping weight_map =
      weights::DeclareWeights(config).SyntheticWeights();

  ASSERT_OK_AND_ASSIGN(
      auto graph, Gemma4ModelTraits::BuildForwardGraph<MlDriftMixinTag>(
                      config, weight_map, /*seq_len=*/1, /*cache_len=*/32,
                      common::ForwardGraphOptions{.kv_cache_writes = true}));
  EXPECT_TRUE(graph.kv_write_pos.GetStatus().ok());
  ASSERT_EQ(graph.key_cache_writes.size(), 4u);
  ASSERT_EQ(graph.value_cache_writes.size(), 4u);
  EXPECT_TRUE(graph.key_cache_writes[0].GetStatus().ok());
  EXPECT_TRUE(graph.value_cache_writes[0].GetStatus().ok());
  EXPECT_TRUE(graph.key_cache_writes[1].GetStatus().ok());
  EXPECT_TRUE(graph.value_cache_writes[1].GetStatus().ok());
  EXPECT_FALSE(graph.key_cache_writes[2].GetStatus().ok());
  EXPECT_FALSE(graph.value_cache_writes[2].GetStatus().ok());
  EXPECT_FALSE(graph.key_cache_writes[3].GetStatus().ok());
  EXPECT_FALSE(graph.value_cache_writes[3].GetStatus().ok());
}

TEST(Gemma4ForwardPassTest, SupportsDecodeSdpaHead128RejectsAdreno7xxAnd840) {
  ml_drift::GpuInfo info;
  info.gpu_api = ml_drift::GpuApi::kOpenCl;
  info.vendor = ml_drift::GpuVendor::kQualcomm;
  info.adreno_info.adreno_gpu = ml_drift::AdrenoGpu::kAdreno750;
  info.adreno_info.generation = ml_drift::AdrenoInfo::Generation::kGen7;
  EXPECT_FALSE(graph::SupportsDecodeSdpaHead128(info));

  info.adreno_info.adreno_gpu = ml_drift::AdrenoGpu::kAdreno840;
  info.adreno_info.generation = ml_drift::AdrenoInfo::Generation::kGen8;
  EXPECT_FALSE(graph::SupportsDecodeSdpaHead128(info));

  info.adreno_info.adreno_gpu = ml_drift::AdrenoGpu::kAdreno830;
  EXPECT_TRUE(graph::SupportsDecodeSdpaHead128(info));

  ml_drift::GpuInfo mali;
  mali.gpu_api = ml_drift::GpuApi::kOpenCl;
  mali.vendor = ml_drift::GpuVendor::kMali;
  EXPECT_TRUE(graph::SupportsDecodeSdpaHead128(mali));
}

TEST(Gemma4RuntimeTest, DynamicKvReshapeMatchesStaticKvAcrossSlidingWindow) {
  Config config = Gemma4RuntimeFixture::TinyQuantizableConfig();
  config.sliding_window = 6;  // Local ring-buffer capacity = 5.
  // `max_seq_len = 128` exceeds the default 64-token KV stride alignment so
  // global layers bind a sub-capacity 64-token prefix and transition across the
  // 64 -> 128 bucket boundary during decode.
  auto make_rt = [&](int max_values_for_dynamic_kv_reshape) {
    return Gemma4Runtime::CreateSynthetic(
        config, {.max_seq_len = 128},
        std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
            common::XnnpackBackendOptions{
                .num_threads = 1,
                .max_values_for_dynamic_kv_reshape =
                    max_values_for_dynamic_kv_reshape}));
  };
  ASSERT_OK_AND_ASSIGN(auto static_rt, make_rt(0));
  ASSERT_OK_AND_ASSIGN(auto dynamic_rt, make_rt(16384));

  // 1. Short prefill (3 tokens) followed by 8 decode steps crossing
  //    `sliding_window = 6` (positions 3..10, global active bucket = 64 < 128).
  const std::vector<int> short_prompt = {1, 3, 5};
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> s_prefill,
      static_rt->Prefill(short_prompt, /*last_token_logits_only=*/true));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> d_prefill,
      dynamic_rt->Prefill(short_prompt, /*last_token_logits_only=*/true));
  EXPECT_THAT(d_prefill, Pointwise(FloatNear(1e-4f), s_prefill));
  for (int step = 0; step < 8; ++step) {
    const int tok = (step % 7) + 1;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> s_dec,
                         static_rt->Decode(tok));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> d_dec,
                         dynamic_rt->Decode(tok));
    EXPECT_THAT(d_dec, Pointwise(FloatNear(1e-4f), s_dec));
  }

  // 2. Long prefill (62 tokens > `sliding_window = 6`, within the 64-token
  //    bucket) followed by 6 decode steps crossing the 64 -> 128 bucket
  //    boundary (`xnn_reshape_runtime` transition).
  std::vector<int> long_prompt(62);
  for (int i = 0; i < 62; ++i) {
    long_prompt[i] = (i % 7) + 1;
  }
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> s_long,
      static_rt->Prefill(long_prompt, /*last_token_logits_only=*/true));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> d_long,
      dynamic_rt->Prefill(long_prompt, /*last_token_logits_only=*/true));
  EXPECT_THAT(d_long, Pointwise(FloatNear(1e-4f), s_long));
  for (int step = 0; step < 6; ++step) {
    const int tok = (step % 5) + 2;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> s_dec,
                         static_rt->Decode(tok));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> d_dec,
                         dynamic_rt->Decode(tok));
    EXPECT_THAT(d_dec, Pointwise(FloatNear(1e-4f), s_dec));
  }
}

TEST(Gemma4GraphTest, ScopedEmitFusedSparseMoeOpSkipsHostSplitForNonMlDrift) {
  Config config = Gemma4RuntimeFixture::TinyQuantizableConfig();
  config.num_hidden_layers = 2;
  config.attention_k_eq_v = true;
  config.num_kv_shared_layers = 0;
  config.hidden_size_per_layer_input = 0;
  config.use_double_wide_mlp = false;
  config.enable_moe_block = true;
  config.num_experts = 2;
  config.top_k_experts = 1;
  config.moe_intermediate_size = 16;
  config.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention};

  const common::WeightMap weight_map = weights::DeclareWeights(config);
  LazyTensorMapping split_weights = weight_map.SyntheticWeights();
  absl::flat_hash_map<std::string, TensorHandle> fused_tensors;
  absl::flat_hash_map<std::string, std::string> identity_mapping;
  for (const auto& spec : weight_map.decls()) {
    ASSERT_OK_AND_ASSIGN(TensorHandle t, split_weights.Get(spec.name));
    fused_tensors.emplace(spec.name, std::move(t));
    identity_mapping.emplace(spec.name, spec.name);
  }
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    const std::string gate_name = weights::MoeGateExps(l);
    const std::string up_name = weights::MoeUpExps(l);
    const std::string down_name = weights::MoeDownExps(l);
    TensorHandle gate_t = fused_tensors.at(gate_name);
    TensorHandle up_t = fused_tensors.at(up_name);
    TensorHandle down_t = fused_tensors.at(down_name);
    fused_tensors.erase(gate_name);
    fused_tensors.erase(up_name);
    fused_tensors.erase(down_name);
    identity_mapping.erase(gate_name);
    identity_mapping.erase(up_name);
    identity_mapping.erase(down_name);

    const int num_e = config.num_experts;
    const int moe_inter = config.moe_intermediate_size;
    const int hidden = config.hidden_size;
    const size_t expert_elems = static_cast<size_t>(moe_inter) * hidden;
    std::vector<float> gate_up_buf(static_cast<size_t>(num_e) * 2 *
                                   expert_elems);
    ASSERT_OK_AND_ASSIGN(Buffer& gate_b, gate_t.GetBuffer());
    ASSERT_OK_AND_ASSIGN(Buffer& up_b, up_t.GetBuffer());
    auto gate_lock = gate_b.Lock();
    auto up_lock = up_b.Lock();
    const absl::Span<const float> gate_span = gate_lock.As<const float>();
    const absl::Span<const float> up_span = up_lock.As<const float>();
    const float* gate_ptr = gate_span.data();
    const float* up_ptr = up_span.data();
    for (int e = 0; e < num_e; ++e) {
      std::memcpy(
          gate_up_buf.data() + static_cast<size_t>(e) * 2 * expert_elems,
          gate_ptr + static_cast<size_t>(e) * expert_elems,
          expert_elems * sizeof(float));
      std::memcpy(gate_up_buf.data() +
                      (static_cast<size_t>(e) * 2 + 1) * expert_elems,
                  up_ptr + static_cast<size_t>(e) * expert_elems,
                  expert_elems * sizeof(float));
    }
    const std::string fused_gu_name = weights::MoeFusedGateUpExps(l);
    const std::string fused_down_name = weights::MoeFusedDownExps(l);
    fused_tensors.emplace(
        fused_gu_name,
        TensorHandle(TensorInit{.name = fused_gu_name,
                                .type = Type::kFP32,
                                .shape = {num_e, 2 * moe_inter, hidden},
                                .buffer = std::move(gate_up_buf)}));
    down_t.SetShape({num_e, hidden, moe_inter});
    fused_tensors.emplace(fused_down_name, std::move(down_t));
    identity_mapping.emplace(fused_gu_name, fused_gu_name);
    identity_mapping.emplace(fused_down_name, fused_down_name);
  }
  LazyTensorMapping fused_mapping(
      identity_mapping,
      [fused_tensors = std::move(fused_tensors)](
          absl::string_view name) -> absl::StatusOr<TensorHandle> {
        auto it = fused_tensors.find(name);
        if (it == fused_tensors.end()) {
          return absl::NotFoundError(absl::StrCat("Missing ", name));
        }
        return it->second;
      });

  auto collect_moe_ops = [](const TensorHandle& root) {
    std::vector<graph::Tensor> stack = {root.GetRaw()};
    std::vector<const graph::Operation*> visited;
    std::vector<const graph::SparseMoeGatedMlpOperation*> moe_ops;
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
        moe_ops.push_back(moe_op);
      }
      for (const graph::Tensor& in : op->inputs) {
        stack.push_back(in);
      }
    }
    return moe_ops;
  };

  common::ScopedEmitFusedSparseMoeOp fused_scope(true);
  ASSERT_OK_AND_ASSIGN(
      auto xnn_graph,
      Gemma4ModelTraits::BuildForwardGraph<XnnpackMixinTag>(
          config, fused_mapping, /*seq_len=*/1, /*cache_len=*/8,
          common::ForwardGraphOptions{}));
  std::vector<const graph::SparseMoeGatedMlpOperation*> xnn_moe_ops =
      collect_moe_ops(xnn_graph.outputs.logits);
  ASSERT_EQ(xnn_moe_ops.size(), config.num_hidden_layers);
  for (const graph::SparseMoeGatedMlpOperation* moe_op : xnn_moe_ops) {
    ASSERT_NE(moe_op->scope, nullptr);
    EXPECT_EQ(moe_op->scope->GetIntAttr("fused_gate_up"), 1);
    EXPECT_EQ(moe_op->inputs[2], moe_op->inputs[3]);
    ASSERT_OK_AND_ASSIGN(const auto& gate_info,
                         graph::GetInfo(moe_op->inputs[2]));
    EXPECT_EQ(gate_info.shape[0],
              2 * config.num_experts * config.moe_intermediate_size);
  }

  ASSERT_OK_AND_ASSIGN(
      auto mld_graph,
      Gemma4ModelTraits::BuildForwardGraph<MlDriftMixinTag>(
          config, fused_mapping, /*seq_len=*/1, /*cache_len=*/8,
          common::ForwardGraphOptions{}));
  std::vector<const graph::SparseMoeGatedMlpOperation*> mld_moe_ops =
      collect_moe_ops(mld_graph.outputs.logits);
  ASSERT_EQ(mld_moe_ops.size(), config.num_hidden_layers);
  for (const graph::SparseMoeGatedMlpOperation* moe_op : mld_moe_ops) {
    ASSERT_NE(moe_op->scope, nullptr);
    EXPECT_EQ(moe_op->scope->GetIntAttr("fused_gate_up"), 0);
    EXPECT_NE(moe_op->inputs[2], moe_op->inputs[3]);
    ASSERT_OK_AND_ASSIGN(const auto& gate_info,
                         graph::GetInfo(moe_op->inputs[2]));
    ASSERT_OK_AND_ASSIGN(const auto& up_info,
                         graph::GetInfo(moe_op->inputs[3]));
    EXPECT_EQ(gate_info.shape[0],
              config.num_experts * config.moe_intermediate_size);
    EXPECT_EQ(up_info.shape[0],
              config.num_experts * config.moe_intermediate_size);
  }
}

}  // namespace
}  // namespace litert::tensor::models::gemma4

namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderRuntimeTest,
                               gemma4::Gemma4RuntimeFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderGoldenTest,
                               gemma4::Gemma4RuntimeFixture);
}  // namespace litert::tensor::models::common::testing
