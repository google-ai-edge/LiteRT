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

#include "tensor/models/qwen3_5/qwen3_5_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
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
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/type_id.h"
#include "tensor/models/common/testing/text_decoder_golden_test_suite.h"
#include "tensor/models/common/testing/text_decoder_runtime_test_suite.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_test_fixture.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/models/qwen3_5/test_model.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3_5 {
namespace {

using XnnpackRuntimeBackend = common::XnnpackRuntimeBackend<Qwen3_5ModelTraits>;

using ::litert::tensor::examples::LazyTensorMapping;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

absl::StatusOr<std::unique_ptr<Qwen3_5Runtime>> CreateSyntheticRuntime(
    const TestModel& model, int max_seq_len = 8,
    bool release_prefill_pass_after_run = false) {
  LazyTensorMapping weights(ToGraphConvention(CreateWeights(model)));
  return Qwen3_5Runtime::CreateFromWeights(
      model.config, std::move(weights),
      RuntimeOptions{
          .max_seq_len = max_seq_len,
          .release_prefill_pass_after_run = release_prefill_pass_after_run},
      std::make_unique<XnnpackRuntimeBackend>());
}

// The backend-neutral runtime gates (decode from carried state, load-time
// quantization modes, argument validation) come from the shared suite in
// `models/common/testing`; the tests below cover the Qwen3.5-specific
// checkpoint conventions (pre-quantized `compressed-tensors` weights, GGUF
// hooks).
struct Qwen3_5YnnpackRuntimeFixture : Qwen3_5RuntimeFixture {
  static std::unique_ptr<RuntimeBackend> MakeBackend(int num_threads) {
    return std::make_unique<common::YnnpackRuntimeBackend<Qwen3_5ModelTraits>>(
        common::YnnpackBackendOptions{.num_threads = num_threads});
  }
};

TEST(Qwen3_5RuntimeTest, Int8PerChannelWeightsAndQuantizedTiedHeadMatchDecode) {
  const TestModel model = TinyHybridModel();
  const int vocab = model.config.vocab_size;
  auto raw_weights = ToGraphConvention(CreateWeights(model));
  for (auto& [name, tensor] : raw_weights) {
    if (name == weights::kEmbedTokens || tensor.GetShape().size() != 2 ||
        tensor.GetType() != Type::kFP32) {
      continue;
    }
    ASSERT_OK_AND_ASSIGN(tensor,
                         weights::QuantizeTensorToInt8Channel(name, tensor));
  }
  LazyTensorMapping weights(std::move(raw_weights));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> runtime,
      Qwen3_5Runtime::CreateFromWeights(
          model.config, std::move(weights),
          RuntimeOptions{.max_seq_len = 8, .quantize_tied_head = true},
          std::make_unique<XnnpackRuntimeBackend>()));

  const std::vector<int> full_tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill(full_tokens));
  ASSERT_THAT(full_logits, SizeIs(full_tokens.size() * vocab));

  const std::vector<int> prefix_tokens = {1, 3, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       runtime->Prefill(prefix_tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       runtime->Decode(full_tokens.back()));
  const absl::Span<const float> expected_last =
      absl::MakeConstSpan(full_logits).last(vocab);
  EXPECT_THAT(decode_logits, Pointwise(FloatNear(1e-2f), expected_last));
}

TEST(Qwen3_5RuntimeTest, GgufLoaderAndHooksMatchSyntheticRuntimeDecode) {
  const TestModel model = TinyHybridModel();
  const int vocab = model.config.vocab_size;

  // Build a list of GGUF tensor names for our 2-layer hybrid model (layer 0 =
  // linear_attention, layer 1 = full_attention) and map them via
  // `GgufTextDecoderNameMapping`.
  const std::vector<std::string> gguf_names = {
      "token_embd.weight",
      "output_norm.weight",
      "blk.0.attn_norm.weight",
      "blk.0.post_attention_norm.weight",
      "blk.0.ffn_gate.weight",
      "blk.0.ffn_up.weight",
      "blk.0.ffn_down.weight",
      "blk.0.attn_qkv.weight",
      "blk.0.attn_gate.weight",
      "blk.0.ssm_beta.weight",
      "blk.0.ssm_alpha.weight",
      "blk.0.ssm_conv1d.weight",
      "blk.0.ssm_a",
      "blk.0.ssm_dt.bias",
      "blk.0.ssm_norm.weight",
      "blk.0.ssm_out.weight",
      "blk.1.attn_norm.weight",
      "blk.1.post_attention_norm.weight",
      "blk.1.ffn_gate.weight",
      "blk.1.ffn_up.weight",
      "blk.1.ffn_down.weight",
      "blk.1.attn_q.weight",
      "blk.1.attn_k.weight",
      "blk.1.attn_v.weight",
      "blk.1.attn_output.weight",
      "blk.1.attn_q_norm.weight",
      "blk.1.attn_k_norm.weight",
  };
  const absl::flat_hash_map<std::string, std::string> name_mapping =
      weights::GgufTextDecoderNameMapping(gguf_names);
  ASSERT_EQ(name_mapping.size(), gguf_names.size());

  // Prepare raw checkpoint tensors in GGUF convention:
  //   - Zero-centered RMSNorms already have +1.0 folded in.
  //   - `blk.0.ssm_a` stores `-exp(A_log)`.
  //   - `blk.0.ssm_conv1d.weight` stores `[conv_dim, kernel]`.
  absl::flat_hash_map<std::string, TensorHandle> hf_weights =
      CreateWeights(model);
  absl::flat_hash_map<std::string, TensorHandle> gguf_tensors;
  for (const auto& [gguf_name, model_name] : name_mapping) {
    auto it = hf_weights.find(model_name);
    ASSERT_NE(it, hf_weights.end()) << model_name;
    TensorHandle tensor = it->second;
    if (weights::IsZeroCenteredNorm(model_name)) {
      ASSERT_OK(weights::NormOffsetHooks().OnLoaded(model_name, tensor));
    } else if (weights::IsLinearAttnALog(model_name)) {
      ASSERT_OK_AND_ASSIGN(Buffer & buf, tensor.GetBuffer());
      auto locked = buf.Lock();
      const absl::Span<const float> src = locked.As<const float>();
      std::vector<float> ssm_a(src.size());
      for (size_t i = 0; i < src.size(); ++i) {
        ssm_a[i] = -std::exp(src[i]);
      }
      tensor.SetBuffer(OwningCpuBuffer::Copy<Type::kFP32>(ssm_a));
    }
    gguf_tensors.emplace(gguf_name, std::move(tensor));
  }

  LazyTensorMapping weights(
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
      std::unique_ptr<Qwen3_5Runtime> gguf_runtime,
      Qwen3_5Runtime::CreateFromWeights(
          model.config, std::move(weights),
          RuntimeOptions{.gguf_path = "synthetic.gguf", .max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend>()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Qwen3_5Runtime> ref_runtime,
                       CreateSyntheticRuntime(model));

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

// With only full-attention layers the sequence state is a KV cache per layer,
// so `Truncate` rewinds in place: re-appending different tokens after a
// truncation reproduces a fresh prefill of the edited sequence.
TEST(Qwen3_5RuntimeTest, TruncateRewindsAllAttentionModelsInPlace) {
  Config config = TinyHybridModel().config;
  config.layer_types.assign(config.num_hidden_layers,
                            LayerType::kFullAttention);
  const int vocab = Qwen3_5RuntimeTraits::Layout(config).vocab_size;
  const RuntimeOptions options{.max_seq_len = 8, .prefill_buckets = {2}};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> runtime,
      Qwen3_5Runtime::CreateSynthetic(
          config, options, std::make_unique<XnnpackRuntimeBackend>()));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> ref_runtime,
      Qwen3_5Runtime::CreateSynthetic(
          config, options, std::make_unique<XnnpackRuntimeBackend>()));
  ASSERT_TRUE(runtime->SupportsTruncate());

  ASSERT_OK_AND_ASSIGN(std::vector<float> logits,
                       runtime->Append({1, 3, 5, 2, 4}));
  ASSERT_OK(runtime->Truncate(2));
  EXPECT_EQ(runtime->position(), 2);
  ASSERT_OK_AND_ASSIGN(logits, runtime->Append({6, 7, 1}));
  EXPECT_EQ(runtime->position(), 5);

  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       ref_runtime->Prefill({1, 3, 6, 7, 1}));
  EXPECT_THAT(logits, Pointwise(FloatNear(1e-5f),
                                absl::MakeConstSpan(ref_logits).last(vocab)));
}

TEST(Qwen3_5RuntimeTest, Untied27BRegimeModelSupportsQuantizationAndGgufHead) {
  const TestModel model = Tiny27BRegimeHybridModel();
  ASSERT_FALSE(model.config.tie_word_embeddings);
  const int vocab = model.config.vocab_size;

  // Synthetic Q4_0 runtime on the untied 27B-regime config: `DeclareWeights`
  // includes `lm_head.weight`, and `PrepareEmbeddingTable` keeps the host
  // embedding table un-aliased to the head.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Qwen3_5Runtime> q4_runtime,
                       Qwen3_5Runtime::CreateSynthetic(
                           model.config,
                           RuntimeOptions{.max_seq_len = 8,
                                          .weight_quantization =
                                              common::WeightQuantization::kQ4_0,
                                          .quantize_tied_head = true},
                           std::make_unique<XnnpackRuntimeBackend>()));
  const std::vector<int> full_tokens = {1, 4, 7, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> q4_full,
                       q4_runtime->Prefill(full_tokens));
  ASSERT_THAT(q4_full, SizeIs(full_tokens.size() * vocab));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> q4_prefix,
                       q4_runtime->Prefill({1, 4, 7}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> q4_decode,
                       q4_runtime->Decode(2));
  EXPECT_THAT(q4_decode, Pointwise(FloatNear(1e-2f),
                                   absl::MakeConstSpan(q4_full).last(vocab)));

  // GGUF name mapping maps `output.weight` -> `lm_head.weight` and matches the
  // FP32 synthetic runtime when `tie_word_embeddings` is false (including
  // reversing `convert_hf_to_gguf.py`'s `_LinearAttentionVReorderBase` V-head
  // tiling when `linear_num_value_heads != linear_num_key_heads`).
  const std::vector<std::string> gguf_names = {
      "token_embd.weight",
      "output_norm.weight",
      "output.weight",
      "blk.0.attn_norm.weight",
      "blk.0.post_attention_norm.weight",
      "blk.0.ffn_gate.weight",
      "blk.0.ffn_up.weight",
      "blk.0.ffn_down.weight",
      "blk.0.attn_qkv.weight",
      "blk.0.attn_gate.weight",
      "blk.0.ssm_beta.weight",
      "blk.0.ssm_alpha.weight",
      "blk.0.ssm_conv1d.weight",
      "blk.0.ssm_a",
      "blk.0.ssm_dt.bias",
      "blk.0.ssm_norm.weight",
      "blk.0.ssm_out.weight",
      "blk.1.attn_norm.weight",
      "blk.1.post_attention_norm.weight",
      "blk.1.ffn_gate.weight",
      "blk.1.ffn_up.weight",
      "blk.1.ffn_down.weight",
      "blk.1.attn_q.weight",
      "blk.1.attn_k.weight",
      "blk.1.attn_v.weight",
      "blk.1.attn_output.weight",
      "blk.1.attn_q_norm.weight",
      "blk.1.attn_k_norm.weight",
  };
  const absl::flat_hash_map<std::string, std::string> name_mapping =
      weights::GgufTextDecoderNameMapping(gguf_names);
  ASSERT_EQ(name_mapping.size(), gguf_names.size());
  EXPECT_EQ(name_mapping.at("output.weight"), weights::kLmHead);

  auto tile_v_head_rows = [&](TensorHandle& t, int row_offset, int group_rows) {
    const int num_k = model.config.linear_num_key_heads;
    const int num_v = model.config.linear_num_value_heads;
    const int v_per_k = num_v / num_k;
    const Shape orig_shape = t.GetShape();
    const int cols = orig_shape.size() == 1 ? 1 : orig_shape.back();
    ASSERT_OK_AND_ASSIGN(Buffer & buf, t.GetBuffer());
    auto locked = buf.Lock();
    const absl::Span<const float> src = locked.As<const float>();
    std::vector<float> dst(src.begin(), src.end());
    for (int k = 0; k < num_k; ++k) {
      for (int r = 0; r < v_per_k; ++r) {
        const int hf_head = k * v_per_k + r;
        const int gguf_head = r * num_k + k;
        std::copy_n(src.data() + (row_offset + hf_head * group_rows) * cols,
                    group_rows * cols,
                    dst.data() + (row_offset + gguf_head * group_rows) * cols);
      }
    }
    t.SetBuffer(OwningCpuBuffer::Copy<Type::kFP32>(dst));
  };
  auto tile_v_head_cols = [&](TensorHandle& t) {
    const int num_k = model.config.linear_num_key_heads;
    const int num_v = model.config.linear_num_value_heads;
    const int v_per_k = num_v / num_k;
    const int head_v = model.config.linear_value_head_dim;
    const int rows = t.GetShape()[0];
    const int cols = t.GetShape()[1];
    ASSERT_OK_AND_ASSIGN(Buffer & buf, t.GetBuffer());
    auto locked = buf.Lock();
    const absl::Span<const float> src = locked.As<const float>();
    std::vector<float> dst(src.size());
    for (int row = 0; row < rows; ++row) {
      for (int k = 0; k < num_k; ++k) {
        for (int r = 0; r < v_per_k; ++r) {
          const int hf_head = k * v_per_k + r;
          const int gguf_head = r * num_k + k;
          std::copy_n(src.data() + row * cols + hf_head * head_v, head_v,
                      dst.data() + row * cols + gguf_head * head_v);
        }
      }
    }
    t.SetBuffer(OwningCpuBuffer::Copy<Type::kFP32>(dst));
  };

  const int qk_dim =
      2 * model.config.linear_num_key_heads * model.config.linear_key_head_dim;
  absl::flat_hash_map<std::string, TensorHandle> hf_weights =
      CreateWeights(model);
  absl::flat_hash_map<std::string, TensorHandle> gguf_tensors;
  for (const auto& [gguf_name, model_name] : name_mapping) {
    auto it = hf_weights.find(model_name);
    ASSERT_NE(it, hf_weights.end()) << model_name;
    TensorHandle tensor = it->second.ShallowClone();
    if (weights::IsZeroCenteredNorm(model_name)) {
      ASSERT_OK(weights::NormOffsetHooks().OnLoaded(model_name, tensor));
    } else if (weights::IsLinearAttnALog(model_name)) {
      ASSERT_OK_AND_ASSIGN(Buffer & buf, tensor.GetBuffer());
      auto locked = buf.Lock();
      const absl::Span<const float> src = locked.As<const float>();
      std::vector<float> ssm_a(src.size());
      for (size_t i = 0; i < src.size(); ++i) {
        ssm_a[i] = -std::exp(src[i]);
      }
      tensor.SetBuffer(OwningCpuBuffer::Copy<Type::kFP32>(ssm_a));
    }
    if (model_name == weights::LinearAttnInProjQkv(0)) {
      tile_v_head_rows(tensor, qk_dim, model.config.linear_value_head_dim);
    } else if (model_name == weights::LinearAttnConv1d(0)) {
      tensor.SetShape(
          {model.config.LinearConvDim(), model.config.linear_conv_kernel_dim});
      tile_v_head_rows(tensor, qk_dim, model.config.linear_value_head_dim);
    } else if (model_name == weights::LinearAttnInProjZ(0)) {
      tile_v_head_rows(tensor, 0, model.config.linear_value_head_dim);
    } else if (model_name == weights::LinearAttnInProjB(0) ||
               model_name == weights::LinearAttnInProjA(0) ||
               model_name == weights::LinearAttnALog(0) ||
               model_name == weights::LinearAttnDtBias(0)) {
      tile_v_head_rows(tensor, 0, 1);
    } else if (model_name == weights::LinearAttnOutProj(0)) {
      tile_v_head_cols(tensor);
    }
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
      std::unique_ptr<Qwen3_5Runtime> gguf_runtime,
      Qwen3_5Runtime::CreateFromWeights(
          model.config, std::move(gguf_weights),
          RuntimeOptions{.gguf_path = "synthetic_27b.gguf", .max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend>()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Qwen3_5Runtime> ref_runtime,
                       CreateSyntheticRuntime(model));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_logits,
                       gguf_runtime->Prefill({1, 4, 7}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       ref_runtime->Prefill({1, 4, 7}));
  EXPECT_THAT(gguf_logits, Pointwise(FloatNear(1e-5f), ref_logits));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_decode,
                       gguf_runtime->Decode(2));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_decode,
                       ref_runtime->Decode(2));
  EXPECT_THAT(gguf_decode, Pointwise(FloatNear(1e-5f), ref_decode));
}

TEST(Qwen3_5RuntimeTest,
     GgufLinearAttnVHeadOrderHooksLosslesslyMatchesQ4_0Block32Runtime) {
  // 1:3 GDN head ratio (`2` K heads, `6` V heads) with `head_v_dim = 32`
  // (`== kQ4_0BlockSize`), exercising the zero-requantization Q4_0 blockwise
  // column-group + scale permutation on `linear_attn.out_proj.weight` used by
  // Qwen3.5-4B, 9B, and 27B (`head_v_dim = 128 = 4 * 32`).
  Config config = Tiny27BRegimeHybridModel().config;
  config.hidden_size = 64;
  config.intermediate_size = 128;
  config.num_attention_heads = 2;
  config.num_key_value_heads = 1;
  config.head_dim = 32;
  config.linear_num_key_heads = 2;
  config.linear_key_head_dim = 32;
  config.linear_num_value_heads = 6;
  config.linear_value_head_dim = 32;
  ASSERT_OK(config.Validate());

  TestModel block32_model = Tiny27BRegimeHybridModel();
  block32_model.config = config;
  const absl::flat_hash_map<std::string, TensorHandle> hf_raw =
      CreateWeights(block32_model);

  // Build K-grouped HF Q4_0 weights (`RegisterCheckpointHooks(..., kQ4_0)`).
  absl::flat_hash_map<std::string, TensorHandle> hf_for_ref;
  for (const auto& [name, t] : hf_raw) {
    hf_for_ref.emplace(name, t.ShallowClone());
  }
  LazyTensorMapping ref_mapping(
      weights::TextDecoderNameMapping(weights::DeclareWeights(config).Names()),
      [hf_for_ref = std::move(hf_for_ref)](
          absl::string_view name) -> absl::StatusOr<TensorHandle> {
        auto it = hf_for_ref.find(name);
        if (it == hf_for_ref.end()) {
          return absl::NotFoundError(absl::StrCat("Missing ", name));
        }
        return it->second.ShallowClone();
      });
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> hf_q4_runtime,
      Qwen3_5Runtime::CreateFromWeights(
          config, std::move(ref_mapping),
          RuntimeOptions{
              .max_seq_len = 8,
              .weight_quantization = common::WeightQuantization::kQ4_0},
          std::make_unique<XnnpackRuntimeBackend>()));

  // Build GGUF-tiled Q4_0 weights (`_LinearAttentionVReorderBase` applied
  // before `Q4_0` block-32 quantization, matching `Qwen3.5-27B-Q4_0.gguf`).
  const std::vector<std::string> gguf_names = {
      "token_embd.weight",
      "output_norm.weight",
      "output.weight",
      "blk.0.attn_norm.weight",
      "blk.0.post_attention_norm.weight",
      "blk.0.ffn_gate.weight",
      "blk.0.ffn_up.weight",
      "blk.0.ffn_down.weight",
      "blk.0.attn_qkv.weight",
      "blk.0.attn_gate.weight",
      "blk.0.ssm_beta.weight",
      "blk.0.ssm_alpha.weight",
      "blk.0.ssm_conv1d.weight",
      "blk.0.ssm_a",
      "blk.0.ssm_dt.bias",
      "blk.0.ssm_norm.weight",
      "blk.0.ssm_out.weight",
      "blk.1.attn_norm.weight",
      "blk.1.post_attention_norm.weight",
      "blk.1.ffn_gate.weight",
      "blk.1.ffn_up.weight",
      "blk.1.ffn_down.weight",
      "blk.1.attn_q.weight",
      "blk.1.attn_k.weight",
      "blk.1.attn_v.weight",
      "blk.1.attn_output.weight",
      "blk.1.attn_q_norm.weight",
      "blk.1.attn_k_norm.weight",
  };
  const absl::flat_hash_map<std::string, std::string> name_mapping =
      weights::GgufTextDecoderNameMapping(gguf_names);

  const int num_k = config.linear_num_key_heads;
  const int num_v = config.linear_num_value_heads;
  const int v_per_k = num_v / num_k;
  const int qk_dim = 2 * num_k * config.linear_key_head_dim;

  auto tile_rows = [&](TensorHandle& t, int row_offset, int group_rows) {
    const Shape s = t.GetShape();
    const int cols = s.size() == 1 ? 1 : s.back();
    ASSERT_OK_AND_ASSIGN(Buffer & buf, t.GetBuffer());
    auto locked = buf.Lock();
    const absl::Span<const float> src = locked.As<const float>();
    std::vector<float> dst(src.begin(), src.end());
    for (int k = 0; k < num_k; ++k) {
      for (int r = 0; r < v_per_k; ++r) {
        std::copy_n(
            src.data() + (row_offset + (k * v_per_k + r) * group_rows) * cols,
            group_rows * cols,
            dst.data() + (row_offset + (r * num_k + k) * group_rows) * cols);
      }
    }
    t.SetBuffer(OwningCpuBuffer::Copy<Type::kFP32>(dst));
  };
  auto tile_cols = [&](TensorHandle& t) {
    const int rows = t.GetShape()[0];
    const int cols = t.GetShape()[1];
    const int hv = config.linear_value_head_dim;
    ASSERT_OK_AND_ASSIGN(Buffer & buf, t.GetBuffer());
    auto locked = buf.Lock();
    const absl::Span<const float> src = locked.As<const float>();
    std::vector<float> dst(src.size());
    for (int row = 0; row < rows; ++row) {
      for (int k = 0; k < num_k; ++k) {
        for (int r = 0; r < v_per_k; ++r) {
          std::copy_n(src.data() + row * cols + (k * v_per_k + r) * hv, hv,
                      dst.data() + row * cols + (r * num_k + k) * hv);
        }
      }
    }
    t.SetBuffer(OwningCpuBuffer::Copy<Type::kFP32>(dst));
  };

  absl::flat_hash_map<std::string, TensorHandle> gguf_q4_tensors;
  absl::flat_hash_map<std::string, TensorHandle> unfixed_tiled_hf;
  for (const auto& [gguf_name, model_name] : name_mapping) {
    TensorHandle tensor = hf_raw.at(model_name).ShallowClone();
    if (model_name == weights::LinearAttnInProjQkv(0)) {
      tile_rows(tensor, qk_dim, config.linear_value_head_dim);
    } else if (model_name == weights::LinearAttnConv1d(0)) {
      tensor.SetShape({config.LinearConvDim(), config.linear_conv_kernel_dim});
      tile_rows(tensor, qk_dim, config.linear_value_head_dim);
    } else if (model_name == weights::LinearAttnInProjZ(0)) {
      tile_rows(tensor, 0, config.linear_value_head_dim);
    } else if (model_name == weights::LinearAttnInProjB(0) ||
               model_name == weights::LinearAttnInProjA(0) ||
               model_name == weights::LinearAttnALog(0) ||
               model_name == weights::LinearAttnDtBias(0)) {
      tile_rows(tensor, 0, 1);
    } else if (model_name == weights::LinearAttnOutProj(0)) {
      tile_cols(tensor);
    }

    TensorHandle tiled_for_sanity = tensor.ShallowClone();
    if (model_name == weights::LinearAttnConv1d(0)) {
      tiled_for_sanity.SetShape(
          {config.LinearConvDim(), 1, config.linear_conv_kernel_dim});
    }
    unfixed_tiled_hf.emplace(model_name, std::move(tiled_for_sanity));

    if (weights::IsZeroCenteredNorm(model_name)) {
      ASSERT_OK(weights::NormOffsetHooks().OnLoaded(model_name, tensor));
    } else if (weights::IsLinearAttnALog(model_name)) {
      ASSERT_OK_AND_ASSIGN(Buffer & buf, tensor.GetBuffer());
      auto locked = buf.Lock();
      const absl::Span<const float> src = locked.As<const float>();
      std::vector<float> ssm_a(src.size());
      for (size_t i = 0; i < src.size(); ++i) {
        ssm_a[i] = -std::exp(src[i]);
      }
      tensor.SetBuffer(OwningCpuBuffer::Copy<Type::kFP32>(ssm_a));
    } else if (weights::IsLinearWeight(model_name) &&
               model_name != weights::kEmbedTokens) {
      ASSERT_OK_AND_ASSIGN(tensor,
                           weights::QuantizeTensorToQ4_0(model_name, tensor));
    }
    gguf_q4_tensors.emplace(gguf_name, std::move(tensor));
  }

  // Sanity check: leaving tiled V heads un-reordered diverges significantly.
  LazyTensorMapping unfixed_mapping(
      weights::TextDecoderNameMapping(weights::DeclareWeights(config).Names()),
      [unfixed_tiled_hf = std::move(unfixed_tiled_hf)](
          absl::string_view name) -> absl::StatusOr<TensorHandle> {
        return unfixed_tiled_hf.at(name).ShallowClone();
      });
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> unfixed_runtime,
      Qwen3_5Runtime::CreateFromWeights(
          config, std::move(unfixed_mapping),
          RuntimeOptions{
              .max_seq_len = 8,
              .weight_quantization = common::WeightQuantization::kQ4_0},
          std::make_unique<XnnpackRuntimeBackend>()));

  LazyTensorMapping gguf_q4_mapping(
      name_mapping,
      [gguf_q4_tensors = std::move(gguf_q4_tensors)](
          absl::string_view gguf_name) -> absl::StatusOr<TensorHandle> {
        return gguf_q4_tensors.at(gguf_name).ShallowClone();
      });
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> gguf_q4_runtime,
      Qwen3_5Runtime::CreateFromWeights(
          config, std::move(gguf_q4_mapping),
          RuntimeOptions{.gguf_path = "synthetic_27b_q4_0.gguf",
                         .max_seq_len = 8},
          std::make_unique<XnnpackRuntimeBackend>()));

  const std::vector<int> prompt = {1, 4, 7};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_prefill,
                       hf_q4_runtime->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_prefill,
                       gguf_q4_runtime->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> unfixed_prefill,
                       unfixed_runtime->Prefill(prompt));
  EXPECT_THAT(gguf_prefill, Pointwise(FloatNear(1e-6f), ref_prefill));

  float max_unfixed_diff = 0.0f;
  for (size_t i = 0; i < ref_prefill.size(); ++i) {
    max_unfixed_diff = std::max(max_unfixed_diff,
                                std::abs(unfixed_prefill[i] - ref_prefill[i]));
  }
  EXPECT_GT(max_unfixed_diff, 1e-2f);

  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_decode,
                       hf_q4_runtime->Decode(2));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gguf_decode,
                       gguf_q4_runtime->Decode(2));
  EXPECT_THAT(gguf_decode, Pointwise(FloatNear(1e-6f), ref_decode));
}

class CountingLazyBlockwiseBuffer final : public Buffer {
 public:
  CountingLazyBlockwiseBuffer(std::shared_ptr<OwningCpuBuffer> backing,
                              Type type, int rows, int cols,
                              std::vector<float> scales,
                              std::vector<float> float_zps, std::string raw_tag,
                              int* lock_count, int* unpack_count)
      : backing_(std::move(backing)),
        type_(type),
        rows_(rows),
        cols_(cols),
        scales_(std::move(scales)),
        float_zps_(std::move(float_zps)),
        raw_tag_(std::move(raw_tag)),
        lock_count_(lock_count),
        unpack_count_(unpack_count) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<CountingLazyBlockwiseBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }
  absl::StatusOr<size_t> ByteSize() const override { return backing_->size(); }
  bool IsMaterialized() const override { return materialized_; }
  bool SupportsConcatMemoization() const override { return true; }
  bool HasDeterministicRawHash() const override { return true; }
  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    mix_fn(state, reinterpret_cast<const std::byte*>(raw_tag_.data()),
           raw_tag_.size());
  }
  LockedBufferSpan<const std::byte> Lock() override {
    materialized_ = true;
    ++(*lock_count_);
    return backing_->Lock();
  }
  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (row < 0 || row >= rows_ || out.size() != static_cast<size_t>(cols_)) {
      return false;
    }
    const int blocks_per_row = cols_ / 32;
    const size_t blk_base = static_cast<size_t>(row) * blocks_per_row;
    if (type_ == Type::kI8) {
      const int8_t* src = backing_->Span<const int8_t>().data() +
                          static_cast<size_t>(row) * cols_;
      for (int b = 0; b < blocks_per_row; ++b) {
        const float s = scales_[blk_base + b];
        const float zp = float_zps_.empty() ? 0.0f : float_zps_[blk_base + b];
        for (int j = 0; j < 32; ++j) {
          out[b * 32 + j] = (static_cast<float>(src[b * 32 + j]) - zp) * s;
        }
      }
      return true;
    }
    if (type_ == Type::kI4) {
      const int4_t* src = backing_->Span<const int4_t>().data() +
                          static_cast<size_t>(row) * (cols_ / 2);
      for (int b = 0; b < blocks_per_row; ++b) {
        const float s = scales_[blk_base + b];
        const float zp = float_zps_.empty() ? 0.0f : float_zps_[blk_base + b];
        const int4_t* blk = src + b * 16;
        for (int j = 0; j < 32; j += 2) {
          out[b * 32 + j] = (static_cast<float>(blk[j / 2].a) - zp) * s;
          out[b * 32 + j + 1] = (static_cast<float>(blk[j / 2].b) - zp) * s;
        }
      }
      return true;
    }
    return false;
  }
  bool TryUnpackQuantizedInto(absl::Span<std::byte> dst,
                              absl::Span<float> scales_dst,
                              absl::Span<float> float_zps_dst) const override {
    if (dst.size() != backing_->size() || scales_dst.size() != scales_.size()) {
      return false;
    }
    if (!float_zps_.empty() && float_zps_dst.size() != float_zps_.size()) {
      return false;
    }
    ++(*unpack_count_);
    std::memcpy(dst.data(), backing_->data(), backing_->size());
    std::copy_n(scales_.begin(), scales_.size(), scales_dst.begin());
    if (!float_zps_dst.empty()) {
      if (!float_zps_.empty()) {
        std::copy_n(float_zps_.begin(), float_zps_.size(),
                    float_zps_dst.begin());
      } else {
        std::fill(float_zps_dst.begin(), float_zps_dst.end(), 0.0f);
      }
    }
    return true;
  }
  void ReleaseMaterializedData() override { materialized_ = false; }

  const std::vector<float>& scales() const { return scales_; }
  const std::vector<float>& float_zps() const { return float_zps_; }

 private:
  std::shared_ptr<OwningCpuBuffer> backing_;
  Type type_;
  int rows_;
  int cols_;
  std::vector<float> scales_;
  std::vector<float> float_zps_;
  std::string raw_tag_;
  int* lock_count_;
  int* unpack_count_;
  bool materialized_ = false;
};

TEST(Qwen3_5RuntimeTest,
     LazyGgufLinearAttnVHeadOrderHooksDefersUnpackingUntilLocked) {
  Config config = Tiny27BRegimeHybridModel().config;
  config.hidden_size = 64;
  config.intermediate_size = 128;
  config.num_attention_heads = 2;
  config.num_key_value_heads = 1;
  config.head_dim = 32;
  config.linear_num_key_heads = 2;
  config.linear_key_head_dim = 32;
  config.linear_num_value_heads = 6;
  config.linear_value_head_dim = 32;
  ASSERT_OK(config.Validate());

  weights::GgufLinearAttnVHeadOrderHooks hooks(config);

  auto make_lazy_blockwise = [](const std::string& name, Type type,
                                bool with_fzp, int rows, int cols,
                                int* lock_cnt, int* unpack_cnt,
                                TensorHandle* eager_out) -> TensorHandle {
    const size_t total_elems = static_cast<size_t>(rows) * cols;
    const size_t num_blocks = static_cast<size_t>(rows) * (cols / 32);
    std::vector<float> scales(num_blocks);
    std::vector<float> fzps;
    if (with_fzp) fzps.resize(num_blocks);
    for (size_t b = 0; b < num_blocks; ++b) {
      scales[b] = 0.01f * static_cast<float>((b % 13) + 1);
      if (with_fzp) {
        fzps[b] = (b % 2 == 0) ? -1.25f : 0.75f;
      }
    }
    std::shared_ptr<OwningCpuBuffer> backing;
    std::shared_ptr<OwningCpuBuffer> eager_buf;
    if (type == Type::kI8) {
      std::vector<int8_t> vals(total_elems);
      for (size_t i = 0; i < total_elems; ++i) {
        vals[i] = static_cast<int8_t>((i * 17 + 5) % 121 - 60);
      }
      backing = OwningCpuBuffer::Copy<Type::kI8>(vals);
      eager_buf = OwningCpuBuffer::Copy<Type::kI8>(vals);
    } else {
      backing = OwningCpuBuffer::Allocate<Type::kI4>(total_elems);
      eager_buf = OwningCpuBuffer::Allocate<Type::kI4>(total_elems);
      int4_t* dst_b = backing->Span<int4_t>().data();
      int4_t* dst_e = eager_buf->Span<int4_t>().data();
      for (size_t i = 0; i < total_elems / 2; ++i) {
        dst_b[i].a = static_cast<int8_t>((i * 5 + 1) % 15 - 7);
        dst_b[i].b = static_cast<int8_t>((i * 7 + 3) % 15 - 7);
        dst_e[i] = dst_b[i];
      }
    }
    auto eager_bq = std::make_shared<BlockwiseQuantization>(
        scales, with_fzp ? ZeroPoints::Float(fzps) : ZeroPoints::Int({}), 32,
        0);
    *eager_out = TensorHandle(TensorInit{.name = name,
                                         .type = type,
                                         .shape = {rows, cols},
                                         .buffer = std::move(eager_buf),
                                         .quantization = std::move(eager_bq)});
    auto lazy_buf = std::make_shared<CountingLazyBlockwiseBuffer>(
        std::move(backing), type, rows, cols, scales, fzps, name, lock_cnt,
        unpack_cnt);
    std::weak_ptr<CountingLazyBlockwiseBuffer> weak_buf = lazy_buf;
    auto lazy_bq = BlockwiseQuantization::CreateLazily(
        32, 0, num_blocks,
        [weak_buf]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
          if (auto buf = weak_buf.lock()) {
            return {.scales = buf->scales(),
                    .float_zero_points = buf->float_zps()};
          }
          return {};
        },
        BlockwiseQuantization::LazyOptions{
            .zero_points =
                with_fzp
                    ? BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat
                    : BlockwiseQuantization::ZeroPointPresence::kNone,
        });
    return TensorHandle(TensorInit{.name = name,
                                   .type = type,
                                   .shape = {rows, cols},
                                   .buffer = std::move(lazy_buf),
                                   .quantization = std::move(lazy_bq)});
  };

  auto dequantize_row = [](const TensorHandle& t,
                           int row) -> absl::StatusOr<std::vector<float>> {
    const int cols = t.GetShape()[1];
    const int blocks_per_row = cols / 32;
    const size_t blk_base = static_cast<size_t>(row) * blocks_per_row;
    if (t.GetQuantization() == nullptr) {
      return absl::InvalidArgumentError("Expected blockwise quantization");
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const BlockwiseQuantization& bq,
        t.GetQuantization()->As<BlockwiseQuantization>());
    LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buf, t.GetBuffer());
    auto locked = buf.Lock();
    std::vector<float> out(cols);
    if (t.GetType() == Type::kI8) {
      const int8_t* src = reinterpret_cast<const int8_t*>(locked.data()) +
                          static_cast<size_t>(row) * cols;
      for (int b = 0; b < blocks_per_row; ++b) {
        const float s = bq.scales[blk_base + b];
        const float zp = bq.zero_points.At<float>(blk_base + b).value_or(0.0f);
        for (int j = 0; j < 32; ++j) {
          out[b * 32 + j] = (static_cast<float>(src[b * 32 + j]) - zp) * s;
        }
      }
    } else {
      const int4_t* src = reinterpret_cast<const int4_t*>(locked.data()) +
                          static_cast<size_t>(row) * (cols / 2);
      for (int b = 0; b < blocks_per_row; ++b) {
        const float s = bq.scales[blk_base + b];
        const float zp = bq.zero_points.At<float>(blk_base + b).value_or(0.0f);
        const int4_t* blk = src + b * 16;
        for (int j = 0; j < 32; j += 2) {
          out[b * 32 + j] = (static_cast<float>(blk[j / 2].a) - zp) * s;
          out[b * 32 + j + 1] = (static_cast<float>(blk[j / 2].b) - zp) * s;
        }
      }
    }
    return out;
  };

  for (const auto& [type, with_fzp] : std::vector<std::pair<Type, bool>>{
           {Type::kI8, false}, {Type::kI4, true}}) {
    auto verify_hooked_pair = [&](const std::string& name, int rows, int cols) {
      int locks = 0;
      int unpacks = 0;
      TensorHandle eager_t;
      TensorHandle lazy_t = make_lazy_blockwise(
          name, type, with_fzp, rows, cols, &locks, &unpacks, &eager_t);
      ASSERT_OK(hooks.OnLoaded(name, eager_t));
      ASSERT_OK(hooks.OnLoaded(name, lazy_t));
      EXPECT_EQ(locks, 0);
      EXPECT_EQ(unpacks, 0);
      ASSERT_OK_AND_ASSIGN(Buffer & lazy_buf, lazy_t.GetBuffer());
      ASSERT_OK_AND_ASSIGN(Buffer & eager_buf, eager_t.GetBuffer());
      EXPECT_FALSE(lazy_buf.IsMaterialized());
      EXPECT_TRUE(lazy_buf.HasDeterministicRawHash());

      // `TryReadRowAsFp32` before materialization matches eager.
      for (int r : {0, rows / 2, rows - 1}) {
        std::vector<float> row_out(cols);
        ASSERT_TRUE(lazy_buf.TryReadRowAsFp32(r, absl::MakeSpan(row_out)));
        EXPECT_FALSE(lazy_buf.IsMaterialized());
        ASSERT_OK_AND_ASSIGN(const std::vector<float> expected_row,
                             dequantize_row(eager_t, r));
        EXPECT_THAT(row_out, Pointwise(FloatNear(1e-6f), expected_row));
      }

      // `TryUnpackQuantizedInto` before materialization matches eager.
      ASSERT_OK_AND_ASSIGN(const size_t nbytes, lazy_buf.ByteSize());
      const size_t nblocks = static_cast<size_t>(rows) * (cols / 32);
      std::vector<std::byte> direct_bytes(nbytes);
      std::vector<float> direct_scales(nblocks);
      std::vector<float> direct_fzps(with_fzp ? nblocks : 0);
      ASSERT_TRUE(lazy_buf.TryUnpackQuantizedInto(absl::MakeSpan(direct_bytes),
                                                  absl::MakeSpan(direct_scales),
                                                  absl::MakeSpan(direct_fzps)));
      EXPECT_FALSE(lazy_buf.IsMaterialized());
      EXPECT_EQ(locks, 0);
      EXPECT_EQ(unpacks, 1);

      ASSERT_OK_AND_ASSIGN(
          const BlockwiseQuantization& e_bq,
          eager_t.GetQuantization()->As<BlockwiseQuantization>());
      ASSERT_OK_AND_ASSIGN(
          const BlockwiseQuantization& l_bq,
          lazy_t.GetQuantization()->As<BlockwiseQuantization>());
      {
        auto e_lock = eager_buf.Lock();
        EXPECT_EQ(absl::MakeConstSpan(direct_bytes),
                  absl::MakeConstSpan(e_lock.data(), e_lock.size()));
        EXPECT_EQ(direct_scales, e_bq.scales);
        if (with_fzp) {
          ASSERT_OK_AND_ASSIGN(const std::vector<float>& e_fzps,
                               e_bq.zero_points.Data<float>());
          EXPECT_EQ(direct_fzps, e_fzps);
        }
      }

      // Locking materializes and matches eager bit-for-bit.
      {
        auto e_lock = eager_buf.Lock();
        auto l_lock = lazy_buf.Lock();
        EXPECT_TRUE(lazy_buf.IsMaterialized());
        EXPECT_EQ(locks, 0);
        EXPECT_EQ(unpacks, 2);
        EXPECT_EQ(absl::MakeConstSpan(l_lock.data(), l_lock.size()),
                  absl::MakeConstSpan(e_lock.data(), e_lock.size()));
        l_bq.EnsureMaterialized();
        EXPECT_EQ(l_bq.scales, e_bq.scales);
        if (with_fzp) {
          ASSERT_OK_AND_ASSIGN(const std::vector<float>& l_fzps,
                               l_bq.zero_points.Data<float>());
          ASSERT_OK_AND_ASSIGN(const std::vector<float>& e_fzps,
                               e_bq.zero_points.Data<float>());
          EXPECT_EQ(l_fzps, e_fzps);
        }
      }

      // `TryUnpackQuantizedInto` after materialization uses cached buffer
      // without re-unpacking `src_buf_`.
      std::vector<std::byte> post_bytes(nbytes);
      std::vector<float> post_scales(nblocks);
      std::vector<float> post_fzps(with_fzp ? nblocks : 0);
      ASSERT_TRUE(lazy_buf.TryUnpackQuantizedInto(absl::MakeSpan(post_bytes),
                                                  absl::MakeSpan(post_scales),
                                                  absl::MakeSpan(post_fzps)));
      EXPECT_EQ(unpacks, 2);
      EXPECT_EQ(post_bytes, direct_bytes);
      EXPECT_EQ(post_scales, direct_scales);
      EXPECT_EQ(post_fzps, direct_fzps);

      // `ReleaseMaterializedData` drops materialized data and allows clean
      // re-materialization.
      lazy_buf.ReleaseMaterializedData();
      EXPECT_FALSE(lazy_buf.IsMaterialized());
      EXPECT_FALSE(l_bq.IsMaterialized());
      auto remat_lock = lazy_buf.Lock();
      EXPECT_TRUE(lazy_buf.IsMaterialized());
      EXPECT_EQ(absl::MakeConstSpan(remat_lock.data(), remat_lock.size()),
                absl::MakeConstSpan(direct_bytes));
    };

    verify_hooked_pair(weights::LinearAttnInProjQkv(0), config.LinearConvDim(),
                       config.hidden_size);
    verify_hooked_pair(weights::LinearAttnOutProj(0), config.hidden_size,
                       config.LinearValueDim());
  }
}

TEST(Qwen3_5RuntimeTest,
     YnnpackSupportsNativeSubblockInt2AndInt8HybridWeights) {
  TestModel model = TinyHybridModel();
  model.config.hidden_size = 32;
  model.config.intermediate_size = 64;
  model.config.head_dim = 16;
  model.config.linear_key_head_dim = 16;
  model.config.linear_value_head_dim = 16;
  const int vocab = model.config.vocab_size;

  auto quant_map = ToGraphConvention(CreateWeights(model));
  auto ref_map = quant_map;
  std::vector<std::string> sorted_names;
  sorted_names.reserve(quant_map.size());
  for (const auto& [name, _] : quant_map) {
    sorted_names.push_back(name);
  }
  std::sort(sorted_names.begin(), sorted_names.end());
  int linear_idx = 0;
  for (const std::string& name : sorted_names) {
    TensorHandle& tensor = quant_map.at(name);
    if (name == weights::kEmbedTokens || tensor.GetShape().size() != 2 ||
        tensor.GetType() != Type::kFP32) {
      continue;
    }
    const int rows = tensor.GetShape()[0];
    const int cols = tensor.GetShape()[1];
    if (cols % 16 != 0) continue;
    if (linear_idx % 2 == 0) {
      constexpr int kBlockSize = 16;
      const int blocks_per_row = cols / kBlockSize;
      std::vector<int8_t> q_vals(rows * cols);
      for (int i = 0; i < rows * cols; ++i) {
        q_vals[i] = static_cast<int8_t>(((i * 5 + linear_idx * 3) % 4) - 2);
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
      std::vector<float> scales(rows * blocks_per_row);
      std::vector<float> float_zps(rows * blocks_per_row);
      for (int b = 0; b < rows * blocks_per_row; ++b) {
        scales[b] = 0.01f * static_cast<float>((b % 5) + 1);
        float_zps[b] = -0.5f + 0.25f * static_cast<float>(b % 4);
      }
      std::vector<float> deq(rows * cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          const int blk = r * blocks_per_row + (c / kBlockSize);
          deq[r * cols + c] =
              scales[blk] *
              (static_cast<float>(q_vals[r * cols + c]) - float_zps[blk]);
        }
      }
      tensor = TensorHandle(TensorInit{
          .name = name,
          .type = Type::kI2,
          .shape = {rows, cols},
          .buffer = OwningCpuBuffer::Copy<Type::kI2>(packed),
          .quantization = std::make_shared<BlockwiseQuantization>(
              std::move(scales), ZeroPoints::Float(std::move(float_zps)),
              kBlockSize, /*quantized_dimension=*/0)});
      ref_map[name] = TensorHandle(TensorInit{.name = name,
                                              .type = Type::kFP32,
                                              .shape = {rows, cols},
                                              .buffer = std::move(deq)});
    } else {
      ASSERT_OK_AND_ASSIGN(TensorHandle i8,
                           common::QuantizeTensorToInt8Channel(name, tensor));
      ASSERT_OK_AND_ASSIGN(
          const PerChannelAffineQuantization& pcq,
          i8.GetQuantization()->As<PerChannelAffineQuantization>());
      ASSERT_OK_AND_ASSIGN(Buffer & buf, i8.GetBuffer());
      auto locked = buf.Lock();
      const auto src = locked.As<const int8_t>();
      std::vector<float> deq(rows * cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          deq[r * cols + c] =
              pcq.scales[r] * static_cast<float>(src.data()[r * cols + c]);
        }
      }
      tensor = std::move(i8);
      ref_map[name] = TensorHandle(TensorInit{.name = name,
                                              .type = Type::kFP32,
                                              .shape = {rows, cols},
                                              .buffer = std::move(deq)});
    }
    ++linear_idx;
  }
  EXPECT_GT(linear_idx, 4);

  ASSERT_OK_AND_ASSIGN(
      auto quant_rt,
      Qwen3_5Runtime::CreateFromWeights(
          model.config, LazyTensorMapping(std::move(quant_map)),
          RuntimeOptions{.max_seq_len = 8},
          std::make_unique<common::YnnpackRuntimeBackend<Qwen3_5ModelTraits>>(
              common::YnnpackBackendOptions{.num_threads = 2})));
  ASSERT_OK_AND_ASSIGN(
      auto ref_rt,
      Qwen3_5Runtime::CreateFromWeights(
          model.config, LazyTensorMapping(std::move(ref_map)),
          RuntimeOptions{.max_seq_len = 8},
          std::make_unique<common::YnnpackRuntimeBackend<Qwen3_5ModelTraits>>(
              common::YnnpackBackendOptions{.num_threads = 1})));
  EXPECT_TRUE(quant_rt->backend().SupportsNativeSubblockQuantization());

  const std::vector<int> tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> quant_full,
                       quant_rt->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_full,
                       ref_rt->Prefill(tokens));
  // Quantized `FullyConnected` dynamically quantizes activations to int8
  // (`qd8`) per row while `ref_rt` runs pure FP32 dot products.
  EXPECT_THAT(quant_full, Pointwise(FloatNear(3e-2f), ref_full));

  ASSERT_OK_AND_ASSIGN(std::vector<float> prefix_logits,
                       quant_rt->Prefill({1, 3, 5}));
  (void)prefix_logits;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> quant_dec, quant_rt->Decode(2));
  EXPECT_THAT(
      quant_dec,
      Pointwise(FloatNear(1e-3f), absl::MakeConstSpan(quant_full).last(vocab)));
}

TEST(Qwen3_5RuntimeTest,
     YnnpackMatchesXnnpackAcrossMultiChunkWyPrefillTailAndDecode) {
  TestModel model = TinyHybridModel();
  model.config.hidden_size = 32;
  model.config.intermediate_size = 64;
  model.config.head_dim = 16;
  model.config.linear_key_head_dim = 16;
  model.config.linear_value_head_dim = 16;

  // 36-token prompt exercises two 16-token chunks in the WY recurrence (so
  // chunk-to-chunk state carry yields non-zero `o_inter` through YNNPACK's
  // `o_c` reshape path, alongside the static upper-triangular prefix sum and
  // unpacked state dots) plus the 4-token sequential tail and zero-copy GQA
  // (`num_heads > num_kv_heads`), followed by 3 stateful decode steps.
  std::vector<int> prompt(36);
  for (int i = 0; i < 36; ++i) {
    prompt[i] = (i * 3 + 1) % model.config.vocab_size;
  }

  auto make_weights = [&]() {
    return LazyTensorMapping(ToGraphConvention(CreateWeights(model)));
  };
  const RuntimeOptions fp32_opts{.max_seq_len = 48};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> xnn_fp32,
      Qwen3_5Runtime::CreateFromWeights(
          model.config, make_weights(), fp32_opts,
          std::make_unique<XnnpackRuntimeBackend>(
              common::XnnpackBackendOptions{.num_threads = 2})));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Qwen3_5Runtime> ynn_fp32,
      Qwen3_5Runtime::CreateFromWeights(
          model.config, make_weights(), fp32_opts,
          std::make_unique<common::YnnpackRuntimeBackend<Qwen3_5ModelTraits>>(
              common::YnnpackBackendOptions{.num_threads = 2})));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_prefill,
                       xnn_fp32->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ynn_prefill,
                       ynn_fp32->Prefill(prompt));
  EXPECT_THAT(ynn_prefill, Pointwise(FloatNear(1e-4f), xnn_prefill));

  for (int step_tok : {2, 5, 1}) {
    ASSERT_OK_AND_ASSIGN(const std::vector<float> xnn_step,
                         xnn_fp32->Decode(step_tok));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> ynn_step,
                         ynn_fp32->Decode(step_tok));
    EXPECT_THAT(ynn_step, Pointwise(FloatNear(1e-4f), xnn_step))
        << "at decode token " << step_tok;
  }
}

}  // namespace
}  // namespace litert::tensor::models::qwen3_5

// Typed-suite instantiations live in the suite's namespace.
namespace litert::tensor::models::common::testing {
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderRuntimeTest,
                               qwen3_5::Qwen3_5RuntimeFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, TextDecoderGoldenTest,
                               qwen3_5::Qwen3_5RuntimeFixture);
INSTANTIATE_TYPED_TEST_SUITE_P(Ynnpack, TextDecoderRuntimeTest,
                               qwen3_5::Qwen3_5YnnpackRuntimeFixture);
}  // namespace litert::tensor::models::common::testing
