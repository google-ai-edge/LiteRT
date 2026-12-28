// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/tools/flags/input_shape_flags.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_compiler_options.h"

ABSL_FLAG(std::vector<std::string>, input_shape, {},
          "Positional input shapes in subgraph input index order (0, 1, ...), "
          "comma-separated with one shape per subgraph input, e.g. "
          "--input_shape=1:224:224:3,1:10.");
ABSL_FLAG(std::vector<std::string>, input_shape_by_tensor, {},
          "Input shapes matched by internal subgraph tensor name, e.g. "
          "--input_shape_by_tensor=arg0@1:224:224:3.");
ABSL_FLAG(std::vector<std::string>, input_shape_by_sig, {},
          "Input shapes matched by SignatureDef input argument alias, e.g. "
          "--input_shape_by_sig=image@1:224:224:3.");
ABSL_FLAG(std::string, input_shape_sig_key, "",
          "Target signature key selecting which signature the --input_shape* "
          "overrides apply to. Defaults to the first signature if empty.");

namespace litert {
namespace {

// Parses "<d0>:<d1>:..." into a list of dims. "-1" keeps a dim dynamic.
Expected<InputShapeOverrides::Dims> ParseShapeSpec(
    absl::string_view shape_spec) {
  if (shape_spec.empty()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Shape specification cannot be empty");
  }
  InputShapeOverrides::Dims dims;
  for (absl::string_view dim_str : absl::StrSplit(shape_spec, ':')) {
    int32_t dim = 0;
    if (!absl::SimpleAtoi(dim_str, &dim)) {
      return Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("Invalid shape specification: ", shape_spec));
    }
    dims.push_back(dim);
  }
  return dims;
}

// Parses "<name>@<d0>:<d1>:..." into (name, dims).
// Splits on the last '@' so tensor/input names containing '@' are preserved.
Expected<std::pair<std::string, InputShapeOverrides::Dims>> ParseNamedShapeSpec(
    absl::string_view spec) {
  const size_t last_at = spec.rfind('@');
  if (last_at == absl::string_view::npos || last_at == 0 ||
      last_at + 1 >= spec.size()) {
    return Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("Expected <name>@<d0>:<d1>:..., got: ", spec));
  }
  LITERT_ASSIGN_OR_RETURN(auto dims, ParseShapeSpec(spec.substr(last_at + 1)));
  return std::make_pair(std::string(spec.substr(0, last_at)), std::move(dims));
}

}  // namespace

Expected<InputShapeOverrides> GetInputShapeOverridesFromFlags() {
  InputShapeOverrides overrides;
  overrides.signature_key = absl::GetFlag(FLAGS_input_shape_sig_key);
  for (const std::string& spec : absl::GetFlag(FLAGS_input_shape)) {
    LITERT_ASSIGN_OR_RETURN(auto dims, ParseShapeSpec(spec));
    overrides.positional.push_back(std::move(dims));
  }
  for (const std::string& spec : absl::GetFlag(FLAGS_input_shape_by_tensor)) {
    LITERT_ASSIGN_OR_RETURN(auto named, ParseNamedShapeSpec(spec));
    overrides.by_tensor.push_back(std::move(named));
  }
  for (const std::string& spec : absl::GetFlag(FLAGS_input_shape_by_sig)) {
    LITERT_ASSIGN_OR_RETURN(auto named, ParseNamedShapeSpec(spec));
    overrides.by_signature.push_back(std::move(named));
  }
  return overrides;
}

Expected<void> AddInputShapeOverrides(const InputShapeOverrides& overrides,
                                      CompilerOptions& options) {
  const std::string& signature_key = overrides.signature_key;
  for (const auto& dims : overrides.positional) {
    LITERT_RETURN_IF_ERROR(options.AddPositionalInputShape(
        signature_key, absl::MakeConstSpan(dims)));
  }
  for (const auto& [name, dims] : overrides.by_tensor) {
    LITERT_RETURN_IF_ERROR(options.AddTensorInputShape(
        signature_key, name, absl::MakeConstSpan(dims)));
  }
  for (const auto& [name, dims] : overrides.by_signature) {
    LITERT_RETURN_IF_ERROR(options.AddSignatureInputShape(
        signature_key, name, absl::MakeConstSpan(dims)));
  }
  return {};
}

Expected<void> UpdateCompilerOptionsInputShapesFromFlags(
    CompilerOptions& options) {
  LITERT_ASSIGN_OR_RETURN(auto overrides, GetInputShapeOverridesFromFlags());
  return AddInputShapeOverrides(overrides, options);
}

}  // namespace litert
