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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_WEIGHTS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_WEIGHTS_H_

#include <optional>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"

namespace litert::tensor::examples::gemma4 {

// Returns the graph name of the HuggingFace checkpoint tensor
// `checkpoint_name`, or `std::nullopt` if the graph doesn't use it.
//
// - The text model of multimodal checkpoints ("model.language_model.*" or
//   "language_model.model.*") and of text-only ones ("model.*") map to
//   "model.*". The vision and audio towers aren't used.
// - The `compressed-tensors` `<module>.weight_packed` maps to the graph name
//   of `<module>.weight`, which the loader reads with its scales and zero
//   points; those don't map to anything.
std::optional<std::string> GetGemma4ModelName(
    absl::string_view checkpoint_name);

// Returns the mapping from the names of the tensors of a HuggingFace Gemma 4
// checkpoint (e.g. `SafetensorLoader::GetTensorNames()`) to the tensor names
// used by the Gemma 4 graph. See `GetGemma4ModelName`.
absl::flat_hash_map<std::string, std::string> GetGemma4WeightMapping(
    absl::Span<const std::string> checkpoint_names);

// Mapping hooks that provide the Gemma 4 weights that checkpoints may omit.
//
// - "lm_head.weight" falls back to a shallow clone of the embedding weights
//   ("model.embed_tokens.weight") if `tie_word_embeddings`. It shares their
//   buffer until a hook replaces it, e.g. to convert the LM head while the host
//   keeps reading the embedding table in its original format.
class Gemma4WeightHooks : public TensorMappingHooks {
 public:
  explicit Gemma4WeightHooks(bool tie_word_embeddings = true)
      : tie_word_embeddings_(tie_word_embeddings) {}

  Gemma4WeightHooks(const Gemma4WeightHooks&) = delete;
  Gemma4WeightHooks& operator=(const Gemma4WeightHooks&) = delete;

  absl::StatusOr<TensorHandle> OnNotFound(
      TensorMapping& mapping, absl::string_view model_name) override;

 private:
  bool tie_word_embeddings_;
};

// Mapping hooks that make the scales of quantized weights acceptable to the
// backends: QAT checkpoints have dead (all zero) channels or blocks whose
// scale is 0, which XNNPACK rejects.
//
// - Per-channel scales are clamped to the normal float range: non-finite
//   scales and the ones below the smallest normal float are raised to it.
// - If `clamp_blockwise_to_fp16` (XNNPACK, which stores blockwise scales as
//   FP16), blockwise scales are clamped to the normal FP16 range
//   [2^-14, 65504] and non-finite ones are raised to 2^-14.
// - Otherwise (e.g. YNNPACK, which keeps them in FP32), and always for the
//   weights named in `host_only_weights` (the host dequantizes them in FP32,
//   see `GemmaEmbeddingTable`), only the non-finite blockwise scales are
//   replaced, by 0. Zero, negative and small scales are kept as is.
class SanitizeQuantizedScalesHooks : public TensorMappingHooks {
 public:
  explicit SanitizeQuantizedScalesHooks(
      bool clamp_blockwise_to_fp16 = true,
      absl::flat_hash_set<std::string> host_only_weights = {})
      : clamp_blockwise_to_fp16_(clamp_blockwise_to_fp16),
        host_only_weights_(std::move(host_only_weights)) {}

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;

 private:
  bool clamp_blockwise_to_fp16_;
  absl::flat_hash_set<std::string> host_only_weights_;
};

// Mapping hooks that convert BF16 weights to FP32.
//
// The weights named in `host_only_weights` stay BF16: only the host reads them
// (e.g. the embedding tables, see `GemmaEmbeddingTable`), and it converts the
// few values it reads. This keeps them in the memory mapped checkpoint instead
// of holding an FP32 copy twice their size on the heap. The names are model
// tensor names (e.g. "model.embed_tokens_per_layer.weight"), not checkpoint
// names.
class FallbackBF16ToFp32Hooks : public TensorMappingHooks {
 public:
  explicit FallbackBF16ToFp32Hooks(
      absl::flat_hash_set<std::string> host_only_weights = {})
      : host_only_weights_(std::move(host_only_weights)) {}

  FallbackBF16ToFp32Hooks(const FallbackBF16ToFp32Hooks&) = delete;
  FallbackBF16ToFp32Hooks& operator=(const FallbackBF16ToFp32Hooks&) = delete;

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;

 private:
  absl::flat_hash_set<std::string> host_only_weights_;
};

}  // namespace litert::tensor::examples::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_WEIGHTS_H_
