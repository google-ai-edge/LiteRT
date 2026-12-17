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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_TEST_UTIL_H_

// Test helpers shared by the Qwen3 CPU and GPU runtime tests: synthetic
// configurations and the Hugging Face goldens of reference/qwen3_reference.py
// (`testdata/qwen3_synthetic_hf_goldens.json`), which run `Qwen3ForCausalLM`
// on the weights of `WeightMap::SyntheticWeights()` for
// `weights::DeclareWeights(config)`.

#include <string>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/testing/logit_matchers.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_runtime.h"

namespace litert::tensor::models::qwen3::testing {

// Two layers, GQA 4:2, head_dim 16, a 64-token vocabulary and a tied head.
inline Config TinyConfig() {
  Config c;
  c.vocab_size = 64;
  c.hidden_size = 32;
  c.intermediate_size = 64;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 16;
  c.rope_theta = 10000.0f;
  return c;
}

// Like `TinyConfig`, with every 2-D linear inner dimension a multiple of 32
// (the `Q4_0` block size).
inline Config TinyQuantizableConfig() {
  Config c = TinyConfig();
  c.hidden_size = 64;
  c.intermediate_size = 96;
  c.num_attention_heads = 2;
  c.num_key_value_heads = 1;
  c.head_dim = 32;
  return c;
}

// The Qwen3-0.6B layer sizes (hidden 1024, 16 / 8 heads of 128, MLP 3072,
// theta 1e6) with two layers and a small vocabulary.
inline Config RealSize2LayerConfig(int vocab_size = 256) {
  Config c = Config::Qwen3_0_6B();
  c.vocab_size = vocab_size;
  c.num_hidden_layers = 2;
  return c;
}

// The Qwen3-4B / 8B attention layout (32 query and 8 KV heads of 128, GQA
// 4:1) with a narrow residual stream and MLP, two layers and a small
// vocabulary.
inline Config Gqa4Head128Config(int vocab_size = 256) {
  Config c = Config::Qwen3_4B();
  c.vocab_size = vocab_size;
  c.hidden_size = 512;
  c.intermediate_size = 1024;
  c.num_hidden_layers = 2;
  return c;
}

// One model of the synthetic Hugging Face goldens.
struct HfGoldenCase {
  std::string name;
  Config config;
  std::vector<int> prompt_ids;
  // [prompt length][vocab]: the logits of every prompt position.
  std::vector<std::vector<float>> prefill_logits;
  // The reference greedy continuation: greedy_ids[i + 1] is the argmax of
  // decode_logits[i], the logits after appending greedy_ids[i].
  std::vector<int> greedy_ids;
  std::vector<std::vector<float>> decode_logits;
  // Top-1 minus top-2 logit of every greedy step.
  std::vector<float> greedy_margins;
};

// Reads `testdata/qwen3_synthetic_hf_goldens.json`.
absl::StatusOr<std::vector<HfGoldenCase>> LoadHfGoldens();

// Expects |actual - expected| <= atol + rtol * |expected| element-wise (NaNs
// fail) and reports the worst offender (`common/testing/logit_matchers.h`).
using ::litert::tensor::models::common::testing::ExpectAllClose;

// Runs `runtime` (created for `golden.config` on synthetic weights) on the
// golden prompt and greedy continuation and compares every logit row with the
// Hugging Face reference: the prefill of the prompt, then one teacher-forced
// decode step per greedy token. Also checks the greedy argmax where the
// reference margin is clear of `atol`.
void ExpectMatchesHfGolden(Qwen3Runtime& runtime, const HfGoldenCase& golden,
                           float atol, float rtol);

}  // namespace litert::tensor::models::qwen3::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_TEST_UTIL_H_
