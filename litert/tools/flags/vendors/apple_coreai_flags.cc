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

#include "litert/tools/flags/vendors/apple_coreai_flags.h"

#include <optional>
#include <string>
#include <utility>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_apple_coreai_options.h"
#include "litert/tools/flags/options_parser_registry.h"

// NOLINTBEGIN(*alien-types*)
// The absl (un)parse hooks have to live in the namespace of the flag type so
// that ADL finds them, which is `litert::apple_coreai`.

ABSL_FLAG(std::optional<litert::apple_coreai::AppleCoreAiOptions::ComputeUnit>,
          apple_coreai_compute_unit, std::nullopt,
          "Compute unit the Apple CoreAI runtime should prefer when it "
          "specializes a model. One of: auto, cpu, gpu, neural_engine. "
          "`auto` leaves the choice to the runtime. Unset keeps the compute "
          "unit already configured in the options.");

ABSL_FLAG(std::string, apple_coreai_model_cache_directory, "",
          "Directory under which the Apple CoreAI runtime extracts and caches "
          "compiled models. Empty uses the system temporary directory.");

ABSL_FLAG(std::optional<bool>, apple_coreai_keep_model_cache, std::nullopt,
          "Whether the Apple CoreAI runtime retains the extracted .aimodel "
          "bundle and the AIModelCache specialization entry after the model "
          "is destroyed. When unset, defaults to true if "
          "--apple_coreai_model_cache_directory is non-empty and leaves the "
          "option untouched otherwise.");

namespace litert::apple_coreai {

namespace {

// Spelling of every compute unit on the command line, in enum order.
constexpr std::pair<absl::string_view, AppleCoreAiOptions::ComputeUnit>
    kComputeUnitFlagValues[] = {
        {"auto", AppleCoreAiOptions::ComputeUnit::kAuto},
        {"cpu", AppleCoreAiOptions::ComputeUnit::kCpu},
        {"gpu", AppleCoreAiOptions::ComputeUnit::kGpu},
        {"neural_engine", AppleCoreAiOptions::ComputeUnit::kNeuralEngine},
    };

}  // namespace

bool AbslParseFlag(absl::string_view text,
                   AppleCoreAiOptions::ComputeUnit* compute_unit,
                   std::string* error) {
  for (const auto& [name, value] : kComputeUnitFlagValues) {
    if (text == name) {
      *compute_unit = value;
      return true;
    }
  }
  *error = absl::StrCat("Unknown Apple CoreAI compute unit '", text,
                        "'. Expected one of: ",
                        absl::StrJoin(kComputeUnitFlagValues, ", ",
                                      [](std::string* out, const auto& entry) {
                                        absl::StrAppend(out, entry.first);
                                      }));
  return false;
}

std::string AbslUnparseFlag(AppleCoreAiOptions::ComputeUnit compute_unit) {
  for (const auto& [name, value] : kComputeUnitFlagValues) {
    if (compute_unit == value) {
      return std::string(name);
    }
  }
  // Unreachable for values produced by `AbslParseFlag`; fall back to the
  // numeric value so that the output is still informative.
  return absl::StrCat(static_cast<int>(compute_unit));
}

}  // namespace litert::apple_coreai

// NOLINTEND(*alien-types*)

namespace litert::apple_coreai {

Expected<void> UpdateAppleCoreAiOptionsFromFlags(AppleCoreAiOptions& options) {
  const std::optional<AppleCoreAiOptions::ComputeUnit> compute_unit =
      absl::GetFlag(FLAGS_apple_coreai_compute_unit);
  if (compute_unit.has_value()) {
    LITERT_RETURN_IF_ERROR(options.SetComputeUnit(*compute_unit));
  }

  const std::string model_cache_directory =
      absl::GetFlag(FLAGS_apple_coreai_model_cache_directory);
  if (!model_cache_directory.empty()) {
    LITERT_RETURN_IF_ERROR(
        options.SetModelCacheDirectory(model_cache_directory));
  }

  const std::optional<bool> keep_model_cache =
      absl::GetFlag(FLAGS_apple_coreai_keep_model_cache);
  if (keep_model_cache.has_value()) {
    LITERT_RETURN_IF_ERROR(options.SetKeepModelCache(*keep_model_cache));
  } else if (!model_cache_directory.empty()) {
    LITERT_RETURN_IF_ERROR(options.SetKeepModelCache(true));
  }
  return {};
}

LITERT_REGISTER_OPTIONS_PARSER([](Options& options) -> Expected<void> {
  LITERT_ASSIGN_OR_RETURN(auto& apple_coreai_options,
                          options.GetOptions<AppleCoreAiOptions>());
  return UpdateAppleCoreAiOptionsFromFlags(apple_coreai_options);
});

}  // namespace litert::apple_coreai
