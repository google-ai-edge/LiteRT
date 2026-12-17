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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_RUNTIME_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_RUNTIME_H_

// Text-in / text-out runtime for Gemma 4 (`E2B`, `E4B`, `26B-A4B`, `31B`) on
// the Tensor API (`common::TextDecoderRuntime<Gemma4RuntimeTraits>`).

#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/tflite_weight_source.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_tflite.h"
#include "tensor/models/gemma4/gemma4_weights.h"

namespace litert::tensor::models::gemma4 {

// Special tokens of the Gemma 4 SentencePiece / HF tokenizer.
inline constexpr int kPadToken = 0;      // <pad>
inline constexpr int kEosToken = 1;      // <eos>
inline constexpr int kBosToken = 2;      // <bos>
inline constexpr int kTurnStartToken = 105;  // <|turn>
inline constexpr int kTurnEndToken = 106;    // <turn|>

using common::ArgMax;
using common::BenchmarkMetrics;
using common::BenchmarkOptions;
using common::RuntimeOptions;

struct Gemma4RuntimeTraits : Gemma4ModelTraits {
  static constexpr absl::string_view kName = "Gemma4";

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
  static absl::string_view PerLayerEmbeddingTensorName() {
    return weights::kEmbedTokensPerLayer;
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
      common::WeightQuantization scheme, bool use_blockwise_int2 = false) {
    weights::RegisterCheckpointHooks(weights, scheme, use_blockwise_int2);
  }
  static void RegisterGgufCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& weights,
      const Config& /*config*/) {
    weights::RegisterGgufCheckpointHooks(weights);
  }
  static absl::StatusOr<Config> InferConfigFromTflite(
      const common::TfliteWeightSource& source) {
    return InferGemma4ConfigFromTflite(source);
  }
  static absl::StatusOr<common::TfliteWeightMapping> MapTfliteWeights(
      const Config& config, const common::TfliteWeightSource& source) {
    return MapGemma4TfliteWeights(config, source);
  }
  static absl::StatusOr<std::pair<Config, common::TfliteWeightMapping>>
  InferConfigAndMapTfliteWeights(const common::TfliteWeightSource& source) {
    return InferGemma4ConfigAndMapWeights(source);
  }
  static std::string EncodeConfigForCache(const Config& config) {
    return EncodeGemma4ConfigForCache(config);
  }
  static absl::StatusOr<Config> DecodeConfigFromCache(absl::string_view blob) {
    return DecodeGemma4ConfigFromCache(blob);
  }
  static void RegisterTfliteCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& weights,
      const Config& config) {
    RegisterGemma4TfliteCheckpointHooks(weights, config);
  }
  static bool IsGgufLinearWeight(absl::string_view name) {
    return weights::IsLinearWeight(name) && name != weights::kEmbedTokens &&
           name != weights::kEmbedTokensPerLayer;
  }
  static common::WeightMap DeclareWeights(const Config& config) {
    return weights::DeclareWeights(config);
  }
  // Gemma 4 chat template for a single user turn with
  // `add_generation_prompt=True`:
  //   <bos><|turn>user\n{message}<turn|>\n<|turn>model\n
  static std::string FormatUserTurn(absl::string_view message);
  static bool IsEndOfTurn(int token) {
    return token == kTurnEndToken || token == kEosToken;
  }
};

using Gemma4Runtime = common::TextDecoderRuntime<Gemma4RuntimeTraits>;

}  // namespace litert::tensor::models::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_RUNTIME_H_
