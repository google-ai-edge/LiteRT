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

#ifndef LITERT_VENDORS_AMD_AMD_COMMON_H_
#define LITERT_VENDORS_AMD_AMD_COMMON_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_model_types.h"
#include "litert/vendors/amd/amd_bytecode.h"

// Errors go through the LiteRT logger, so they follow the host's minimum log
// severity (and logcat on Android), as in the other vendors.
#define AMD_LOG(...) LITERT_LOG(LITERT_ERROR, "[amd-litert] " __VA_ARGS__)

namespace amd {

inline constexpr char kVendorId[] = "AMD";
inline constexpr char kSocModelGpu[] =
    "AmdGpu";  // MIGraphX "gpu" target (ROCm)
inline constexpr char kSocModelRef[] =
    "AmdRef";  // MIGraphX "ref" target (CPU reference)
inline constexpr char kOptionsPayloadId[] = "amd_options";

// bionic has no secure_getenv.
inline const char* GetEnv(const char* name) {
#ifdef __ANDROID__
  return std::getenv(name);
#else
  return secure_getenv(name);
#endif
}

// Target used when the host passes no SoC model (a JIT compile):
// $LITERT_AMD_MIGRAPHX_TARGET = "gpu" or "ref" (CPU reference, for machines
// without a GPU), default "gpu".
inline const char* DefaultMigraphxTarget() {
  const char* env = GetEnv("LITERT_AMD_MIGRAPHX_TARGET");
  return env && std::strcmp(env, "ref") == 0 ? "ref" : "gpu";
}

// Returns the MIGraphX target name for a LiteRT SoC model, or nullptr if
// unknown.
inline const char* MigraphxTarget(std::string_view soc_model) {
  if (soc_model == kSocModelGpu) return "gpu";
  if (soc_model == kSocModelRef) return "ref";
  return nullptr;
}

// Returns 0 for element types this backend does not support, and for the
// sub-byte types.
inline size_t ElementByteSize(LiteRtElementType type) {
  switch (type) {
    case kLiteRtElementTypeBool:
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
    case kLiteRtElementTypeFloat8E4M3FN:
    case kLiteRtElementTypeFloat8E5M2:
      return 1;
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeBFloat16:
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
      return 2;
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
    case kLiteRtElementTypeFloat32:
      return 4;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeUInt64:
    case kLiteRtElementTypeFloat64:
      return 8;
    default:
      return 0;
  }
}

// int4 and uint4 are packed two to a byte, the first element in the low nibble
// (TFLite's layout, and what MIGraphX's unpack_int4 reads).
inline bool IsSubByteType(LiteRtElementType type) {
  return type == kLiteRtElementTypeInt4 || type == kLiteRtElementTypeUInt4;
}

// Number of elements of a statically shaped tensor; false if rank is dynamic or
// too large.
inline bool NumElements(const LiteRtRankedTensorType& type, size_t* out) {
  const int rank = static_cast<int>(type.layout.rank);
  if (rank > LITERT_TENSOR_MAX_RANK) return false;
  size_t n = 1;
  for (int i = 0; i < rank; ++i) {
    if (type.layout.dimensions[i] < 0) return false;
    n *= static_cast<size_t>(type.layout.dimensions[i]);
  }
  *out = n;
  return true;
}

inline bool PackedByteSize(const LiteRtRankedTensorType& type, size_t* out) {
  size_t n = 0;
  if (IsSubByteType(type.element_type)) {
    if (!NumElements(type, &n)) return false;
    *out = (n + 1) / 2;
    return true;
  }
  const size_t elem = ElementByteSize(type.element_type);
  if (elem == 0 || !NumElements(type, &n)) return false;
  *out = n * elem;
  return true;
}

// Handle passed from the compiler plugin to Dispatch for
// kLiteRtDispatchExecutableTypeJitHandle. Both libraries are built from this
// tree, so they share this layout. The plugin owns it.
inline constexpr uint32_t kJitMagic = 0x314A4D41;  // "AMJ1"
struct JitProgram {
  uint32_t magic = kJitMagic;
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  void* program = nullptr;  // compiled migraphx_program_t
  std::string target;
  std::vector<uint32_t>
      weights;  // module weight indices bound to parameters "w<i>"
  const DecodedModule* module =
      nullptr;           // owned by the compiled result; holds the weight bytes
  std::mutex run_mutex;  // a MIGraphX program is not safe to run concurrently
};

}  // namespace amd

#endif  // LITERT_VENDORS_AMD_AMD_COMMON_H_
