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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PLUGIN_TRANSFORMATIONS_NATIVE_TRANSFORMATIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PLUGIN_TRANSFORMATIONS_NATIVE_TRANSFORMATIONS_H_

#include <vector>

#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/vendors/c/litert_compiler_plugin.h"

namespace litert::internal {

// Returns the vendor-agnostic transformations that the LiteRT compiler applies
// during the transformation phase, alongside any transformations registered by
// the vendor compiler plugin. Which transformations are returned is controlled
// by `options`; the default options return none.
std::vector<LiteRtTransformation> GetNativeTransformations(
    const LiteRtCompilerOptionsT& options);

}  // namespace litert::internal

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PLUGIN_TRANSFORMATIONS_NATIVE_TRANSFORMATIONS_H_
