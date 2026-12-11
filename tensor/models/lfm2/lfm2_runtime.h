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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_RUNTIME_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_RUNTIME_H_

// Text-in / text-out runtime for a released LFM2 / LFM2.5 checkpoint on the
// Tensor API graph (lfm2_graph.h): the model-agnostic
// `common::TextDecoderRuntime` bound to LFM2 through `Lfm2RuntimeTraits`.

#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/lfm2/lfm2_config.h"
#include "tensor/models/lfm2/lfm2_forward_pass.h"
#include "tensor/models/lfm2/lfm2_weights.h"

namespace litert::tensor::models::lfm2 {

// Special tokens of the LFM2 tokenizer.
inline constexpr int kPadToken = 0;          // <|pad|>
inline constexpr int kStartOfTextToken = 1;  // <|startoftext|> (BOS)
inline constexpr int kEndOfTextToken = 2;    // <|endoftext|>
inline constexpr int kImStartToken = 6;      // <|im_start|>
inline constexpr int kImEndToken = 7;        // <|im_end|> (EOS)

using common::ArgMax;
using common::BenchmarkMetrics;
using common::BenchmarkOptions;
using common::RuntimeOptions;

// `ModelTraits` of `common::TextDecoderRuntime` for LFM2.
struct Lfm2RuntimeTraits : Lfm2ModelTraits {
  static constexpr absl::string_view kName = "LFM2";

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
  // `kQ4_0` load-time quantization re-quantizes the 2-D GGUF Linear
  // projections except:
  //   - `*.conv.conv.weight`: 1-D depthwise short-convolution filter
  //     (`[hidden_size, kernel_size]` with `kernel_size = 3`), not a 2-D
  //     `FullyConnected` matrix (and its 3-element kernel axis is not a
  //     multiple of 32 for `Q4_0`).
  //   - `*.feed_forward.gate.weight`: the small `[num_experts, hidden_size]`
  //     MoE router gate, which GGUF checkpoints store in FP32 and
  //     `SparseMoeGatedMlp` keeps in FP32 for accurate top-k expert routing.
  static bool IsGgufLinearWeight(absl::string_view name) {
    return common::runtime_internal::IsGgufLinearWeight(name) &&
           !absl::EndsWith(name, ".conv.conv.weight") &&
           !absl::EndsWith(name, ".feed_forward.gate.weight");
  }
  static common::WeightMap DeclareWeights(const Config& config) {
    return weights::DeclareWeights(config);
  }
  // chat_template.jinja for a single user turn with
  // `add_generation_prompt=True`:
  //   <|startoftext|><|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n
  static std::string FormatUserTurn(absl::string_view message);
  // True for the tokens that end an assistant turn (<|im_end|>) or the text
  // (<|endoftext|>).
  static bool IsEndOfTurn(int token) {
    return token == kImEndToken || token == kEndOfTextToken;
  }
};

using Lfm2Runtime = common::TextDecoderRuntime<Lfm2RuntimeTraits>;

}  // namespace litert::tensor::models::lfm2

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_LFM2_LFM2_RUNTIME_H_
