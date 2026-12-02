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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_TOOLS_LCAI_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_TOOLS_LCAI_TEST_UTIL_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

namespace litert::apple_coreai::lcai_testing {

// One file of a test bundle.
struct LcaiTestFile {
  std::string path;
  std::string contents;
};

// Builds an LCAI container holding `files` (laid out in the given order, each
// at an 8-byte-aligned offset, the container ending right after the last file)
// and, unless `functions` is `std::nullopt`, the port contract `functions`. No
// validation is performed, so tests can build malformed contracts.
std::vector<uint8_t> BuildLcaiContainer(
    absl::Span<const LcaiTestFile> files,
    const std::optional<std::vector<LcaiFunctionSpec>>& functions);

// Shorthand for a `float32` port.
LcaiPortSpec Float32Port(std::string name, std::vector<int64_t> shape);

}  // namespace litert::apple_coreai::lcai_testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_TOOLS_LCAI_TEST_UTIL_H_
