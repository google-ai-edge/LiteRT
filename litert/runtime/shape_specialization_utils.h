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

#include <vector>

#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/core/model/model.h"
#include "tflite/core/interpreter_builder.h"

namespace litert::internal {

// The "Add" mode shape specialization that makes one new signature.
struct SignatureSpecialization {
  // In the form the interpreter builder takes.
  tflite::InterpreterBuilder::SubgraphSpecialization subgraph;
  // Whether the new signature is only correct when fully delegated: a magic
  // number is used inside the decomposition of a composite op, which cannot be
  // specialized and so must never be executed.
  bool fully_delegated_only = false;
};

// One entry per new signature, in the order the signatures are added.
using ShapeSpecializations = std::vector<SignatureSpecialization>;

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
Expected<ShapeSpecializations> BuildShapeSpecializations(
    const LiteRtModelT& model,
    const LiteRtMagicNumberConfigs* magic_number_configs,
    absl::Span<const LiteRtCompilerOptionsShapeSpecializationEntry>
        input_shape_entries);

}  // namespace litert::internal

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_SHAPE_SPECIALIZATION_UTILS_H_
