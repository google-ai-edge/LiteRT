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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_MAP_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_MAP_H_

// Declarative weight map of a text decoder: the graph-convention name and
// shape of every tensor the model reads, derived from its config.
//
// A model declares its weights once (`WeightMap DeclareWeights(const Config&)`)
// and the common code derives from it:
//   * deterministic synthetic weights for hermetic tests and `--synthetic`
//     runs (`SyntheticWeights`), with per-tensor LCG seeds and scales;
//   * checkpoint completeness checks (`Missing`), so a new model's first
//     `Create` fails with the list of unmapped tensors instead of a lazy
//     "tensor not found" deep inside graph construction.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"

namespace litert::tensor::models::common {

struct WeightDecl {
  // Graph-convention name (e.g.
  // `model.language_model.layers.0.mlp.up_proj.weight`).
  std::string name;
  std::vector<int> shape;
  // Synthetic initialisation: uniform noise in [-0.5, 0.5] * scale + offset.
  float init_scale = 1.0f;
  float init_offset = 0.0f;
  // Optional alternative checkpoint graph names (or groups of names) that
  // satisfy this declaration during `Missing()` completeness checks (e.g.
  // Hugging Face `.safetensors` fused `experts.gate_up_proj` / `down_proj` or
  // per-expert `experts.{e}.w1/w3/w2.weight` layouts).
  std::vector<std::vector<std::string>> alt_name_groups;

  int64_t NumElements() const;
};

class WeightMap {
 public:
  WeightMap() = default;

  // Declares a tensor. Names must be unique.
  WeightMap& Add(std::string name, std::vector<int> shape,
                 float init_scale = 1.0f, float init_offset = 0.0f,
                 std::vector<std::vector<std::string>> alt_name_groups = {});

  size_t size() const { return decls_.size(); }
  bool empty() const { return decls_.empty(); }
  const std::vector<WeightDecl>& decls() const { return decls_; }
  // Declaration of `name`, or null.
  const WeightDecl* Find(absl::string_view name) const;
  std::vector<std::string> Names() const;
  // Total number of parameters declared.
  int64_t NumParameters() const;

  // Declared names that are not keys of `available` (a checkpoint's graph
  // names, e.g. the values of a `LazyTensorMapping` name mapping).
  std::vector<std::string> Missing(
      absl::Span<const std::string> available) const;
  std::vector<std::string> Missing(
      const absl::flat_hash_map<std::string, std::string>& name_mapping) const;

  // Lazily materialised FP32 tensors with deterministic LCG noise per
  // declaration (seeded by declaration order from `seed`), in checkpoint
  // convention, i.e. the model's checkpoint hooks still apply. When
  // `skip_weight_data` is set and returns true for a declared name, returns a
  // bufferless metadata-only `TensorHandle` for warm weight-cache hits. The
  // predicate is held in a shared cell so callers (e.g.
  // `TextDecoderRuntime::CreateSynthetic`) can construct the lazy mapping
  // before building the graph and populate the filter once the cache probe
  // completes.
  ::litert::tensor::examples::LazyTensorMapping SyntheticWeights(
      uint32_t seed = 1,
      std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data =
          nullptr) const;

 private:
  std::vector<WeightDecl> decls_;
  absl::flat_hash_map<std::string, size_t> index_;
};

// `count` values of uniform noise in [-0.5, 0.5] * scale + offset from a
// 32-bit LCG seeded with `seed` (the generator behind `SyntheticWeights`).
std::vector<float> SyntheticRandom(int64_t count, uint32_t seed, float scale,
                                   float offset = 0.0f);

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_MAP_H_
