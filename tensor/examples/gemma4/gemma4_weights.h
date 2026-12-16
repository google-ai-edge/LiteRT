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

#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"

namespace litert::tensor::examples::gemma4 {

// Returns the mapping from HuggingFace Gemma 4 safetensor tensor names
// to model tensor names used by the Gemma 4 computation graph.
absl::flat_hash_map<std::string, std::string> GetGemma4WeightMapping(
    int n_layers);

// Mapping hooks that provide the Gemma 4 weights that checkpoints may omit.
//
// - "lm_head.weight" falls back to a shallow clone of the tied embedding
//   weights ("model.embed_tokens.weight"). It shares their buffer until a hook
//   replaces it, e.g. to convert the LM head while the host keeps reading the
//   embedding table in its original format.
class Gemma4WeightHooks : public TensorMappingHooks {
 public:
  absl::StatusOr<TensorHandle> OnNotFound(
      TensorMapping& mapping, absl::string_view model_name) override;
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
