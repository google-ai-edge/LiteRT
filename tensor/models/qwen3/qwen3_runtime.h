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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_RUNTIME_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_RUNTIME_H_

// Text-in / text-out runtime for a released dense Qwen3 checkpoint
// (safetensors or GGUF) on the Tensor API graph (qwen3_graph.h): the
// model-agnostic `common::TextDecoderRuntime` bound to Qwen3 through
// `Qwen3RuntimeTraits`.

#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_forward_pass.h"
#include "tensor/models/qwen3/qwen3_weights.h"

namespace litert::tensor::models::qwen3 {

// Special tokens of the Qwen3 tokenizer.
inline constexpr int kEndOfTextToken = 151643;   // <|endoftext|> (BOS / pad)
inline constexpr int kImStartToken = 151644;     // <|im_start|>
inline constexpr int kImEndToken = 151645;       // <|im_end|> (EOS)
inline constexpr int kThinkStartToken = 151667;  // <think>
inline constexpr int kThinkEndToken = 151668;    // </think>

using common::ArgMax;
using common::BenchmarkMetrics;
using common::BenchmarkOptions;
using common::RuntimeOptions;

// `ModelTraits` of `common::TextDecoderRuntime` for Qwen3.
struct Qwen3RuntimeTraits : Qwen3ModelTraits {
  static constexpr absl::string_view kName = "Qwen3";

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
      common::WeightQuantization scheme) {
    weights::RegisterCheckpointHooks(weights, scheme);
  }
  static void RegisterGgufCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& weights,
      const Config& /*config*/) {
    weights::RegisterGgufCheckpointHooks(weights);
  }
  static common::WeightMap DeclareWeights(const Config& config) {
    return weights::DeclareWeights(config);
  }
  // The model's chat template for a single user turn with thinking disabled,
  // i.e. transformers' `apply_chat_template([{"role": "user", "content":
  // message}], add_generation_prompt=True, enable_thinking=False)`:
  //   <|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n
  //   <think>\n\n</think>\n\n
  // (pass `--raw` to the CLI for the thinking mode or other templates).
  static std::string FormatUserTurn(absl::string_view message);
  // True for the tokens that end an assistant turn (<|im_end|>) or the text
  // (<|endoftext|>), the `eos_token_id`s of `generation_config.json`.
  static bool IsEndOfTurn(int token) {
    return token == kImEndToken || token == kEndOfTextToken;
  }
};

using Qwen3Runtime = common::TextDecoderRuntime<Qwen3RuntimeTraits>;

}  // namespace litert::tensor::models::qwen3

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_RUNTIME_H_
