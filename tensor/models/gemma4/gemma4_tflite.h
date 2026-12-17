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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_TFLITE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_TFLITE_H_

// Native QAT `.litertlm` / TFLite FlatBuffer config inference and strict
// consumer-op weight mapping for Gemma 4 text decoders.

#include <string>
#include <utility>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/tflite_weight_source.h"
#include "tensor/models/gemma4/gemma4_config.h"

namespace litert::tensor::models::gemma4 {

// Infers `Config` from the `decode` subgraph and optional `per_layer_embedder`
// model in `source`. Fails with an explicit error on incomplete or
// inconsistent graphs.
absl::StatusOr<Config> InferGemma4ConfigFromTflite(
    const common::TfliteWeightSource& source);

// Strictly maps every Gemma 4 text-decoder weight tensor in `source` by
// inspecting consumer operators and output paths, verifying zero unmapped or
// ambiguous non-structural constants, and logging dtype/scale summaries.
absl::StatusOr<common::TfliteWeightMapping> MapGemma4TfliteWeights(
    const Config& config, const common::TfliteWeightSource& source);

// Infers `Config`, validates it, and maps all weights in a single FlatBuffer
// inspection pass over `kPrefillDecode` and `kPerLayerEmbedder`.
absl::StatusOr<std::pair<Config, common::TfliteWeightMapping>>
InferGemma4ConfigAndMapWeights(const common::TfliteWeightSource& source);

// Serializes and deserializes an inferred Gemma 4 `Config` (including static
// activation clamp bounds) for persistent `.tflmeta` weight-cache sidecars.
std::string EncodeGemma4ConfigForCache(const Config& config);
absl::StatusOr<Config> DecodeGemma4ConfigFromCache(absl::string_view blob);

// Registers TFLite checkpoint hooks: rescales `kPerLayerModelProjection` by
// `sqrt(hidden_size)` to undo the `1 / sqrt(hidden_size)` factor folded into
// exported TFLite weights (matching `PreparePerLayerInputs`), followed by
// `QuantizedScaleHooks` for scale sanitization.
void RegisterGemma4TfliteCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    const Config& config);

}  // namespace litert::tensor::models::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_TFLITE_H_
