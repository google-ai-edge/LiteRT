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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_MODEL_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_MODEL_H_

// Synthetic attention-only Qwen3.5 models for the numerical tests.
//
// A `TestModel` is a configuration plus the scales of the pseudo-random
// weights. Weights and inputs come from an integer LCG (`Random`) that
// `reference/attention_reference.py` reproduces bit for bit, so the Hugging
// Face goldens in the tests are computed from exactly the same numbers. Keep
// `CreateWeights()` (order, seeds, scales) in sync with that script.

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::qwen3_5 {

struct TestModel {
  std::string name;
  // Layer schedule and sizes.
  Config config;
  // Scale of the uniform [-0.5, 0.5) * scale weights, by weight family.
  float proj_scale;   // q/k/v, gate/up, GDN in_proj_* (fan-in hidden_size).
  float out_scale;    // o_proj, down_proj, GDN out_proj.
  float norm_scale;   // RMSNorm weights (stored zero-centered, as HF does).
  float embed_scale;  // Embedding table (also the tied lm_head).
  float input_scale;  // Embedded input tokens fed to the graph.
  // Gated DeltaNet extras: conv taps, A_log, dt_bias (HF-style ranges); the
  // gated norm weight is 1 + uniform * gated_norm_scale (not zero-centered).
  float conv_scale = 1.0f;
  float a_log_scale = 2.0f;
  float dt_bias_scale = 4.0f;
  float gated_norm_scale = 0.5f;
};

// Two layers, all full_attention; hidden 8, 2 heads / 1 KV head, head_dim 8,
// partial RoPE 4/8, intermediate 12, vocab 10. Runs in milliseconds.
TestModel TinyAttentionModel();

// One full_attention layer at the Qwen3.5-0.8B attention sizes: hidden 1024,
// 8 heads / 2 KV heads, head_dim 256, partial RoPE 64/256 (theta 1e7),
// intermediate 3584; vocab 64 keeps the goldens small. Exercises the
// production shapes and the backends' large-tensor layouts.
TestModel RealSizeAttentionModel();

// Two layers, [linear_attention, full_attention], at the tiny sizes; the
// Gated DeltaNet has 2 key heads x 4, 2 value heads x 4, conv kernel 4
// (conv_dim 24).
TestModel TinyHybridModel();

// Two layers, [linear_attention, full_attention], at the tiny sizes, with
// 2 key heads x 4 and 4 value heads x 4 (Hv = 2 * Hk) to exercise Gated
// DeltaNet key/query head broadcasting.
TestModel TinyGroupedHybridModel();

// Two layers, [linear_attention, full_attention], exercising Qwen3.5-27B's
// structural regime with Q4_0-compatible multiples of 32: untied
// `lm_head.weight` (`tie_word_embeddings = false`), 6:1 GQA (`12` attention
// heads / `2` KV heads, `head_dim = 16`, `partial_rotary_factor = 0.25`), and
// 1:3 Gated DeltaNet value head broadcast (`4` key heads x 8, `12` value heads
// x 8; `ssm_value_dim = 96` != `q_dim = 192`).
TestModel Tiny27BRegimeHybridModel();

// Two layers, [linear_attention, full_attention], at the Qwen3.5-0.8B sizes:
// the Gated DeltaNet has 16 key heads x 128, 16 value heads x 128, conv
// kernel 4 (conv_dim 6144, recurrent state [1, 16, 128, 128]).
TestModel RealSizeHybridModel();

// Deterministic pseudo-random values in [-0.5, 0.5) * scale (integer LCG).
std::vector<float> Random(int64_t count, uint32_t seed, float scale);

// Weights in checkpoint convention (norms zero-centered), keyed by the
// checkpoint tensor names of `qwen3_5_weights.h`.
absl::flat_hash_map<std::string, TensorHandle> CreateWeights(
    const TestModel& model);

// Applies `weights::NormOffsetHooks` to a pre-populated weight map (such maps
// bypass the `OnLoaded` hooks of `LazyTensorMapping`).
absl::flat_hash_map<std::string, TensorHandle> ToGraphConvention(
    absl::flat_hash_map<std::string, TensorHandle> weights);

// Embedded input tokens [1, seq_len, hidden] for the model (seed 99).
std::vector<float> EmbeddedInput(const TestModel& model, int seq_len);

// The attention mask and RoPE table helpers (`CausalMask`, `RopeTables`) live
// in qwen3_5_forward_pass.h, shared with the runtime.

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_MODEL_H_
