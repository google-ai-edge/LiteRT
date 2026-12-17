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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TOOLS_FLAGS_VENDORS_APPLE_COREAI_FLAGS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TOOLS_FLAGS_VENDORS_APPLE_COREAI_FLAGS_H_

#include <optional>
#include <string>

#include "absl/flags/declare.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_apple_coreai_options.h"

// Command-line flags that configure the Apple CoreAI runtime options
// (`litert::apple_coreai::AppleCoreAiOptions`) in the LiteRT tools.
//
// Linking this library registers a parser with `OptionsParserRegistry`, so any
// tool that runs `OptionsParserRegistry::RunAllParsers` picks these flags up
// without further changes.

// RUNTIME OPTIONS /////////////////////////////////////////////////////////////

// One of: auto, cpu, gpu, neural_engine. Unset (the default) leaves the
// compute unit of the options untouched.
ABSL_DECLARE_FLAG(
    std::optional<litert::apple_coreai::AppleCoreAiOptions::ComputeUnit>,
    apple_coreai_compute_unit);

ABSL_DECLARE_FLAG(std::string, apple_coreai_model_cache_directory);

// Whether to retain the extracted `.aimodel` bundle and the CoreAI
// `AIModelCache` specialization entry after the model is destroyed. Unset (the
// default) enables cache retention when `--apple_coreai_model_cache_directory`
// is non-empty and leaves the option untouched otherwise.
ABSL_DECLARE_FLAG(std::optional<bool>, apple_coreai_keep_model_cache);

namespace litert::apple_coreai {

// Flag (un)marshalling for the compute unit enum. Accepted spellings are
// listed in `kComputeUnitFlagValues` in the .cc file.
bool AbslParseFlag(absl::string_view text,
                   AppleCoreAiOptions::ComputeUnit* compute_unit,
                   std::string* error);

std::string AbslUnparseFlag(AppleCoreAiOptions::ComputeUnit compute_unit);

}  // namespace litert::apple_coreai

// PARSERS (internal) //////////////////////////////////////////////////////////

namespace litert::apple_coreai {

// Updates the provided AppleCoreAiOptions based on the values of the Apple
// CoreAI-specific command-line flags defined in this file.
Expected<void> UpdateAppleCoreAiOptionsFromFlags(AppleCoreAiOptions& options);

}  // namespace litert::apple_coreai

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TOOLS_FLAGS_VENDORS_APPLE_COREAI_FLAGS_H_
