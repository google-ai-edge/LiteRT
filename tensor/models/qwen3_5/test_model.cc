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

#include "tensor/models/qwen3_5/test_model.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::qwen3_5 {

TestModel TinyAttentionModel() {
  Config config;
  config.vocab_size = 10;
  config.hidden_size = 8;
  config.intermediate_size = 12;
  config.num_hidden_layers = 2;
  config.rms_norm_eps = 1e-6f;
  config.tie_word_embeddings = true;
  config.num_attention_heads = 2;
  config.num_key_value_heads = 1;
  config.head_dim = 8;
  config.attn_output_gate = true;
  config.rope_theta = 10000.0f;
  config.partial_rotary_factor = 0.5f;  // Rotates 4 of the 8 head dims.
  config.layer_types = {LayerType::kFullAttention, LayerType::kFullAttention};
  return TestModel{.name = "tiny",
                   .config = config,
                   .proj_scale = 0.5f,
                   .out_scale = 0.5f,
                   .norm_scale = 0.25f,
                   .embed_scale = 0.5f,
                   .input_scale = 2.0f};
}

TestModel RealSizeAttentionModel() {
  Config config = Config::Qwen3_5_0_8B();
  config.vocab_size = 64;
  config.num_hidden_layers = 1;
  config.layer_types = {LayerType::kFullAttention};
  // Scales close to 1/sqrt(fan_in) keep the activations O(1) through the
  // 1024- and 3584-wide projections; powers of two keep the Python port
  // bit-exact.
  return TestModel{.name = "real_size",
                   .config = config,
                   .proj_scale = 0.125f,
                   .out_scale = 0.0625f,
                   .norm_scale = 0.25f,
                   .embed_scale = 0.125f,
                   .input_scale = 2.0f};
}

TestModel TinyHybridModel() {
  TestModel model = TinyAttentionModel();
  model.name = "tiny_hybrid";
  model.config.layer_types = {LayerType::kLinearAttention,
                              LayerType::kFullAttention};
  model.config.linear_num_key_heads = 2;
  model.config.linear_num_value_heads = 2;
  model.config.linear_key_head_dim = 4;
  model.config.linear_value_head_dim = 4;
  model.config.linear_conv_kernel_dim = 4;
  return model;
}

TestModel TinyGroupedHybridModel() {
  TestModel model = TinyHybridModel();
  model.name = "tiny_grouped_hybrid";
  model.config.linear_num_key_heads = 2;
  model.config.linear_num_value_heads = 4;
  return model;
}

TestModel Tiny27BRegimeHybridModel() {
  Config config;
  config.vocab_size = 12;
  config.hidden_size = 32;
  config.intermediate_size = 64;
  config.num_hidden_layers = 2;
  config.rms_norm_eps = 1e-6f;
  config.tie_word_embeddings = false;
  config.num_attention_heads = 12;
  config.num_key_value_heads = 2;  // 6:1 GQA (like 24:4 in 27B).
  config.head_dim = 16;
  config.attn_output_gate = true;
  config.rope_theta = 10000000.0f;
  config.partial_rotary_factor = 0.25f;  // Rotates 4 of the 16 head dims.
  config.layer_types = {LayerType::kLinearAttention, LayerType::kFullAttention};
  config.linear_num_key_heads = 4;
  config.linear_num_value_heads = 12;  // 1:3 GDN head broadcast (like 16:48).
  config.linear_key_head_dim = 8;
  config.linear_value_head_dim = 8;
  config.linear_conv_kernel_dim = 4;
  return TestModel{.name = "tiny_27b_regime_hybrid",
                   .config = config,
                   .proj_scale = 0.25f,
                   .out_scale = 0.25f,
                   .norm_scale = 0.25f,
                   .embed_scale = 0.25f,
                   .input_scale = 2.0f};
}

TestModel RealSizeHybridModel() {
  TestModel model = RealSizeAttentionModel();
  model.name = "real_size_hybrid";
  model.config.num_hidden_layers = 2;
  model.config.layer_types = {LayerType::kLinearAttention,
                              LayerType::kFullAttention};
  return model;
}

std::vector<float> Random(int64_t count, uint32_t seed, float scale) {
  std::vector<float> values(count);
  uint32_t state = seed * 2654435761u + 12345u;
  for (float& v : values) {
    state = state * 1664525u + 1013904223u;
    v = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * scale;
  }
  return values;
}

namespace {

TensorHandle Weight(absl::string_view name, std::vector<int> shape,
                    uint32_t seed, float scale, float offset = 0.0f) {
  int64_t count = 1;
  for (int d : shape) count *= d;
  std::vector<float> values = Random(count, seed, scale);
  if (offset != 0.0f) {
    for (float& v : values) v += offset;
  }
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kFP32,
                                 .shape = shape,
                                 .buffer = std::move(values)});
}

}  // namespace

absl::flat_hash_map<std::string, TensorHandle> CreateWeights(
    const TestModel& m) {
  const Config& c = m.config;
  absl::flat_hash_map<std::string, TensorHandle> w;
  uint32_t seed = 1;
  // Weight names are unique so backends that key constants by name (ML Drift)
  // never alias two layers.
  auto add = [&](absl::string_view name, std::vector<int> shape, float scale,
                 float offset = 0.0f) {
    w.emplace(std::string(name),
              Weight(name, std::move(shape), seed++, scale, offset));
  };
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    add(weights::InputLayerNorm(l), {c.hidden_size}, m.norm_scale);
    add(weights::PostAttentionLayerNorm(l), {c.hidden_size}, m.norm_scale);
    if (c.GetLayerType(l) == LayerType::kFullAttention) {
      add(weights::AttnQProj(l), {c.QueryProjectionDim(), c.hidden_size},
          m.proj_scale);
      add(weights::AttnKProj(l), {c.KvProjectionDim(), c.hidden_size},
          m.proj_scale);
      add(weights::AttnVProj(l), {c.KvProjectionDim(), c.hidden_size},
          m.proj_scale);
      add(weights::AttnOProj(l),
          {c.hidden_size, c.num_attention_heads * c.head_dim}, m.out_scale);
      add(weights::AttnQNorm(l), {c.head_dim}, m.norm_scale);
      add(weights::AttnKNorm(l), {c.head_dim}, m.norm_scale);
    } else {
      // Same order as `Qwen3_5GatedDeltaNet` lists its parameters in the
      // Python reference. The conv weight is in HF layout [conv_dim, 1, K];
      // ToGraphConvention() relayouts it.
      add(weights::LinearAttnInProjQkv(l), {c.LinearConvDim(), c.hidden_size},
          m.proj_scale);
      add(weights::LinearAttnInProjZ(l), {c.LinearValueDim(), c.hidden_size},
          m.proj_scale);
      add(weights::LinearAttnInProjB(l),
          {c.linear_num_value_heads, c.hidden_size}, m.proj_scale);
      add(weights::LinearAttnInProjA(l),
          {c.linear_num_value_heads, c.hidden_size}, m.proj_scale);
      add(weights::LinearAttnConv1d(l),
          {c.LinearConvDim(), 1, c.linear_conv_kernel_dim}, m.conv_scale);
      add(weights::LinearAttnALog(l), {c.linear_num_value_heads},
          m.a_log_scale);
      add(weights::LinearAttnDtBias(l), {c.linear_num_value_heads},
          m.dt_bias_scale);
      add(weights::LinearAttnNorm(l), {c.linear_value_head_dim},
          m.gated_norm_scale, /*offset=*/1.0f);
      add(weights::LinearAttnOutProj(l), {c.hidden_size, c.LinearValueDim()},
          m.out_scale);
    }
    add(weights::MlpGateProj(l), {c.intermediate_size, c.hidden_size},
        m.proj_scale);
    add(weights::MlpUpProj(l), {c.intermediate_size, c.hidden_size},
        m.proj_scale);
    add(weights::MlpDownProj(l), {c.hidden_size, c.intermediate_size},
        m.out_scale);
  }
  add(weights::kFinalNorm, {c.hidden_size}, m.norm_scale);
  add(weights::kEmbedTokens, {c.vocab_size, c.hidden_size}, m.embed_scale);
  if (!c.tie_word_embeddings) {
    add(weights::kLmHead, {c.vocab_size, c.hidden_size}, m.embed_scale);
  }
  return w;
}

absl::flat_hash_map<std::string, TensorHandle> ToGraphConvention(
    absl::flat_hash_map<std::string, TensorHandle> w) {
  weights::NormOffsetHooks norm_hooks;
  weights::Conv1dLayoutHooks conv_hooks;
  for (auto& [name, tensor] : w) {
    ABSL_CHECK_OK(norm_hooks.OnLoaded(name, tensor));
    ABSL_CHECK_OK(conv_hooks.OnLoaded(name, tensor));
  }
  return w;
}

std::vector<float> EmbeddedInput(const TestModel& model, int seq_len) {
  return Random(static_cast<int64_t>(seq_len) * model.config.hidden_size,
                /*seed=*/99, model.input_scale);
}

}  // namespace litert::tensor::models::qwen3_5
