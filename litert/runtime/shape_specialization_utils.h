// Copyright 2026 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_SHAPE_SPECIALIZATION_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_SHAPE_SPECIALIZATION_UTILS_H_

#include <cstdint>
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/core/model/model.h"
#include "tflite/core/interpreter_builder.h"

namespace litert::internal {

// The "Add" mode shape specialization that makes one new signature.
struct SubgraphWithSpecializedShapes {
  // In the form the interpreter builder takes.
  tflite::InterpreterBuilder::SubgraphSpecialization subgraph;
  // Whether the new signature is only correct when fully delegated: a magic
  // number is used inside the decomposition of a composite op, which cannot be
  // specialized and so must never be executed.
  bool fully_delegated_only = false;
};

// Resolves `input_shape_entries`, each the new shape of one input of one new
// signature (see LiteRtCompilerOptionsT::shape_specializations), against
// `model`, which must not have had its magic numbers replaced yet.
//
// An input dimension can be specialized if it is dynamic, or if it is a
// multiple of a magic number registered in `magic_number_configs` (may be null)
// for the source signature; the new signature then uses its own target for that
// magic number instead of the configured one. The new signature must be
// static: every input with a dynamic dimension must be listed. An empty source
// signature key names the first signature of the model.
//
// Returns one entry per new signature, in the order the signatures are added.
Expected<std::vector<SubgraphWithSpecializedShapes>>
BuildSubgraphsWithSpecializedShapes(
    const LiteRtModelT& model,
    const LiteRtMagicNumberConfigs* magic_number_configs,
    absl::Span<const LiteRtCompilerOptionsShapeSpecializationEntry>
        input_shape_entries);

// Returns the shape that the input (or output) `name` of the new signature
// `signature_key` has where it is executed.
using SpecializedShapeFn = absl::FunctionRef<Expected<std::vector<int32_t>>(
    absl::string_view signature_key, absl::string_view name, bool is_input)>;

// Makes the new signatures visible to users of `model`: appends, for each
// specialization, a signature with the new key and the input/output names of
// its source signature. The subgraph of the source is instantiated by the
// interpreter only, so each new signature gets a subgraph of its own in
// `model` that has no ops, only the input and output tensors: copies of those
// of the source with the shapes that `shape_of` returns. Shapes queried
// through `model` are therefore those of the specialization.
Expected<void> AppendSignaturesWithSpecializedShapes(
    LiteRtModelT& model,
    const std::vector<SubgraphWithSpecializedShapes>& specializations,
    SpecializedShapeFn shape_of);

}  // namespace litert::internal

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_SHAPE_SPECIALIZATION_UTILS_H_
