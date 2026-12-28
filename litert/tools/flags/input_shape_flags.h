// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TOOLS_FLAGS_INPUT_SHAPE_FLAGS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TOOLS_FLAGS_INPUT_SHAPE_FLAGS_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/declare.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_compiler_options.h"

// Input shape overrides for compiler options.
// The three shape-specification modes are mutually exclusive:
//   --input_shape: Positional shapes in subgraph input index order (0, 1, ...),
//     formatted as "<d0>:<d1>:...". Comma-separated, one per subgraph input.
//   --input_shape_by_tensor: Shapes matched by internal subgraph tensor name,
//     formatted as "<tensor_name>@<d0>:<d1>:...".
//   --input_shape_by_sig: Shapes matched by SignatureDef input argument alias,
//     formatted as "<sig_input_name>@<d0>:<d1>:...".
//   --input_shape_sig_key: Target signature key selecting which signature the
//     above shape overrides apply to (defaults to "", the first signature).
ABSL_DECLARE_FLAG(std::vector<std::string>, input_shape);
ABSL_DECLARE_FLAG(std::vector<std::string>, input_shape_by_tensor);
ABSL_DECLARE_FLAG(std::vector<std::string>, input_shape_by_sig);
ABSL_DECLARE_FLAG(std::string, input_shape_sig_key);

namespace litert {

struct InputShapeOverrides {
  using Dims = std::vector<int32_t>;

  std::string signature_key;
  std::vector<Dims> positional;
  std::vector<std::pair<std::string, Dims>> by_tensor;
  std::vector<std::pair<std::string, Dims>> by_signature;

  bool empty() const {
    return positional.empty() && by_tensor.empty() && by_signature.empty();
  }
};

Expected<InputShapeOverrides> GetInputShapeOverridesFromFlags();

Expected<void> AddInputShapeOverrides(const InputShapeOverrides& overrides,
                                      CompilerOptions& options);

Expected<void> UpdateCompilerOptionsInputShapesFromFlags(
    CompilerOptions& options);

}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TOOLS_FLAGS_INPUT_SHAPE_FLAGS_H_
