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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_RUNTIME_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_RUNTIME_H_

// Text-in / text-out runtime for a released Qwen3.5 checkpoint on the Tensor
// API graph (qwen3_5_graph.h).
//
// The runtime itself is the model-agnostic
// `common::TextDecoderRuntime` (models/common/text_decoder_runtime.h); this
// header binds it to Qwen3.5 through `Qwen3_5RuntimeTraits`: the `config.json`
// parser, the checkpoint name mappings and load-time hooks (safetensors and
// GGUF), the synthetic-weight generator, and the chat template / end-of-turn
// tokens. `Prefill` runs the prompt from the start of a sequence (Gated
// DeltaNet currently caps prefills at `kMaxRecurrentPrefillTokens`), `Decode`
// appends one token, `Generate` runs greedy decoding.
//
// The execution backend is injected as a `RuntimeBackend`
// (qwen3_5_xnnpack_backend.h, qwen3_5_ml_drift_backend.h).

#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"

namespace litert::tensor::models::qwen3_5 {

// Special tokens of the Qwen3.5 tokenizer.
inline constexpr int kEndOfTextToken = 248044;  // <|endoftext|>
inline constexpr int kImStartToken = 248045;    // <|im_start|>
inline constexpr int kImEndToken = 248046;      // <|im_end|>

using common::ArgMax;
using common::BenchmarkMetrics;
using common::BenchmarkOptions;
using common::QuantizeRowsToInt8;
using common::RuntimeOptions;

// `ModelTraits` of `common::TextDecoderRuntime` for Qwen3.5.
struct Qwen3_5RuntimeTraits : Qwen3_5ModelTraits {
  static constexpr absl::string_view kName = "Qwen3.5";

  static absl::StatusOr<Config> ParseConfig(absl::string_view config_json);
  static absl::Status ValidateConfig(const Config& config) {
    return config.Validate();
  }
  static absl::string_view EmbeddingTensorName() {
    return weights::kEmbedTokens;
  }
  static bool HasTiedLmHead(const Config& config) {
    return config.tie_word_embeddings;
  }
  static absl::flat_hash_map<std::string, std::string> CheckpointNameMapping(
      absl::Span<const std::string> names) {
    return weights::TextDecoderNameMapping(names);
  }
  static absl::flat_hash_map<std::string, std::string> GgufNameMapping(
      absl::Span<const std::string> names) {
    return weights::GgufTextDecoderNameMapping(names);
  }
  static void RegisterCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& weights,
      weights::WeightQuantization scheme) {
    weights::RegisterCheckpointHooks(weights, scheme);
  }
  static void RegisterGgufCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& weights,
      const Config& config) {
    weights::RegisterGgufCheckpointHooks(weights, config);
  }
  static common::WeightMap DeclareWeights(const Config& config) {
    return weights::DeclareWeights(config);
  }
  // The model's chat template for a single user turn with thinking disabled,
  // i.e. transformers' `apply_chat_template([{"role": "user", "content":
  // message}], add_generation_prompt=True, enable_thinking=False)`.
  static std::string FormatUserTurn(absl::string_view message);
  // True for the tokens that end an assistant turn (<|im_end|>) or the text
  // (<|endoftext|>).
  static bool IsEndOfTurn(int token) {
    return token == kImEndToken || token == kEndOfTextToken;
  }
};

using Qwen3_5Runtime = common::TextDecoderRuntime<Qwen3_5RuntimeTraits>;

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_RUNTIME_H_
