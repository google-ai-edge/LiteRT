// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_MAGIC_NUMBER_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_MAGIC_NUMBER_UTILS_H_

#include <cstdint>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/environment.h"
#include "litert/core/model/model.h"

namespace litert::internal {

// Replaces magic numbers in the model if any.
//
// Magic numbers are prime numbers to identify the placeholders of the
// dimensions in some input tensors in the model that are supposed to be
// replaced with actual dimensions. It is to support dynamic shapes on runtime
// backends that do not support dynamic shapes including GPUs.
//
// What magic numbers are replaced with what real dimensions is defined in
// LiteRtMagicNumberConfigs in `env`. See litert/c/litert_environment_options.h
// for more details.
//
// Returns the number of nodes has been changed.
Expected<int> ReplaceMagicNumbersIfAny(const LiteRtEnvironmentT& env,
                                       LiteRtModelT& model);

// One magic number and the real dimension that replaces it. A magic number
// must be greater than 10 and its target positive.
struct MagicNumberReplacement {
  int64_t magic_number = 0;
  int64_t target_number = 0;
  // True if ReplaceMagicNumbersIfAny() makes the same replacement in the
  // model, like one taken from the magic number configs. False for one whose
  // target only holds for one instance of a subgraph.
  bool applied_to_model = false;
};

// Returns the replacements that `magic_number_configs` asks for in signature
// `signature_key`, in the order of the configs. They are `applied_to_model`.
std::vector<MagicNumberReplacement> GetMagicNumberReplacements(
    const LiteRtMagicNumberConfigs& magic_number_configs,
    absl::string_view signature_key);

// What replacing magic numbers would change in one subgraph, returned as data
// instead of edits to the model. Tensor indices are those of the subgraph.
struct MagicNumberOverrides {
  // New dims of the tensors whose shape changes.
  std::vector<std::pair<int, std::vector<int>>> tensor_dims;
  // New contents of the constants that change.
  std::vector<std::pair<int, std::vector<uint8_t>>> constant_overrides;
  // True if a replacement that is not applied to the model would also change a
  // constant inside the decomposition of a composite op. Decompositions cannot
  // be overridden, so the overrides are only valid if the decompositions are
  // never executed (e.g. the subgraph is fully delegated to a GPU that
  // implements the composite ops).
  bool composite_decompositions_have_magic_numbers = false;
};

// Computes what ReplaceMagicNumbersIfAny() would change in `subgraph` for
// `replacements` without modifying `model`, so that one subgraph can be
// instantiated for several target dimensions. `model` must not have had the
// magic numbers replaced yet. The overrides are applied to an instance of the
// subgraph with tflite::InterpreterBuilder::SetSubgraphSpecializations().
//
// The attributes and the decomposition of a composite op are shared by all
// instances of the subgraph. A replacement that is `applied_to_model` is
// ignored there, as the model gets it for all instances. Any other fails with
// kLiteRtStatusErrorUnsupported if it is used by an attribute.
//
// Not covered: a tensor that also has a dynamic dimension gets no new dims
// (its shape follows from the input shapes when the subgraph is prepared), and
// a shape parameter in an external buffer that is not loaded is not seen. A
// magic number in the shape of such a constant fails.
Expected<MagicNumberOverrides> ComputeMagicNumberOverrides(
    const LiteRtModelT& model, const LiteRtSubgraphT& subgraph,
    absl::Span<const MagicNumberReplacement> replacements);

}  // namespace litert::internal

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_MAGIC_NUMBER_UTILS_H_
