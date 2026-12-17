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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_TOOLS_LCAI_DISPATCH_MODEL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_TOOLS_LCAI_DISPATCH_MODEL_H_

#include <cstdint>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"

namespace litert::apple_coreai {

// SoC manufacturer recorded in the build stamp of Apple CoreAI dispatch models.
inline constexpr absl::string_view kAppleCoreAiSocManufacturer = "Apple";

// SoC model recorded in the build stamp of Apple CoreAI dispatch models. CoreAI
// bundles are not specialized for a particular chip at compile time.
inline constexpr absl::string_view kAppleCoreAiSocModel = "APPLE_SILICON";

// Builds a LiteRT model that runs every function of the LCAI container `lcai`
// through the Apple CoreAI dispatch library.
//
// The result has the layout that `ApplyPlugin` gives a model compiled by the
// CoreAI compiler plugin. For each function of the container's port contract,
// in manifest order:
//
//   * one subgraph, named after the function, whose inputs and outputs are
//     tensors named, typed and shaped after the function's ports (port order
//     preserved);
//   * one dispatch op (`MakeDispatchOp`: custom code "DISPATCH_OP") that
//     consumes every input and produces every output, with dispatch options
//     `{name = function name, bytecode_offset, bytecode_size}`;
//   * one signature whose key is the function name and whose input and output
//     names are the port names.
//
// The container bytes are stored once, appended after the flatbuffer at an
// offset aligned to `kLcaiAlignment`, and every dispatch op references them.
// The model carries the build stamp `kAppleCoreAiSocManufacturer` /
// `kAppleCoreAiSocModel`. The output is deterministic: identical containers
// produce byte-identical models (alignment padding is zeroed).
//
// `lcai` need not be aligned; it is copied. Returns
// `kLiteRtStatusErrorInvalidArgument` if `lcai` is not a valid container (see
// `ParseLcaiContainer`), declares no functions, has a function without outputs,
// or has a port that a TFLite tensor cannot represent (rank above
// `LITERT_TENSOR_MAX_RANK` or a dimension above `INT32_MAX`), and
// `kLiteRtStatusErrorIncompatibleByteCodeVersion` for an unsupported container
// version.
Expected<OwningBufferRef<uint8_t>> BuildDispatchModelFromLcai(
    absl::Span<const uint8_t> lcai);

}  // namespace litert::apple_coreai

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_TOOLS_LCAI_DISPATCH_MODEL_H_
