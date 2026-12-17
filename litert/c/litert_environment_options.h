// Copyright 2025 Google LLC.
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

#ifndef ODML_LITERT_LITERT_C_LITERT_ENVIRONMENT_OPTIONS_H_
#define ODML_LITERT_LITERT_C_LITERT_ENVIRONMENT_OPTIONS_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Tags for LiteRtEnvironment options.
//
// NOTE: Enum values are part of the ABI-stable public C API. Do not renumber or
// reorder existing entries; append new tags in contiguous ascending order
// before `kLiteRtEnvOptionTagNull`.
// LINT.IfChange(LiteRtEnvOptionTag)
typedef enum {
  kLiteRtEnvOptionTagCompilerPluginLibraryDir = 0,
  kLiteRtEnvOptionTagDispatchLibraryDir = 1,
  kLiteRtEnvOptionTagOpenClDeviceId = 2,
  kLiteRtEnvOptionTagOpenClPlatformId = 3,
  kLiteRtEnvOptionTagOpenClContext = 4,
  kLiteRtEnvOptionTagOpenClCommandQueue = 5,
  kLiteRtEnvOptionTagEglDisplay = 6,
  kLiteRtEnvOptionTagEglContext = 7,
  kLiteRtEnvOptionTagWebGpuDevice = 8,
  kLiteRtEnvOptionTagWebGpuQueue = 9,
  kLiteRtEnvOptionTagMetalDevice = 10,
  kLiteRtEnvOptionTagMetalCommandQueue = 11,
  // WARNING: Vulkan support is experimental. See also external Vulkan handle
  // tags (kLiteRtEnvOptionTagVulkanInstance, etc.) appended below.
  kLiteRtEnvOptionTagVulkanEnvironment = 12,
  // kLiteRtEnvOptionTagVulkanCommandPool = 13,  // Deprecated.
  kLiteRtEnvOptionTagCallbackOnGpuEnvDestroy = 14,
  kLiteRtEnvOptionTagCallbackUserDataOnGpuEnvDestroy = 15,
  kLiteRtEnvOptionTagMagicNumberConfigs = 16,
  kLiteRtEnvOptionTagMagicNumberVerifications = 17,
  kLiteRtEnvOptionTagCompilerCacheDir = 18,
  // Singleton ML Drift WebGPU/Dawn instance required for shared libraries not
  // to create their own instances.
  kLiteRtEnvOptionTagWebGpuInstance = 19,
  // Dawn procedure table pointer for shared libraries to populate their tables
  // with the shared procedures instead of their own procedures.
  kLiteRtEnvOptionTagWebGpuProcs = 20,                            // Deprecated.
  kLiteRtEnvOptionTagCustomTensorBufferHandlers_deprecated = 21,  // Deprecated.
  kLiteRtEnvOptionTagRuntimeLibraryDir = 22,
  /// \internal This is for internal use only, for a custom runtime.
  kLiteRtEnvOptionTagSystemRuntimeHandle = 23,
  // Bitmask of LiteRtHwAccelerators to auto-register when the environment is
  // created. If unset, LiteRT auto-registers all supported accelerators.
  kLiteRtEnvOptionTagAutoRegisterAccelerators = 24,
  // Minimum logger severity for the environment.
  kLiteRtEnvOptionTagMinLoggerSeverity = 25,
  // Maximum number of configurations to store per model in the compiler cache.
  kLiteRtEnvOptionTagCompilerCacheMaxConfigsPerModel = 26,
  kLiteRtEnvOptionTagCompilerCacheMaxTotalSize = 27,
  /// \internal This is for internal use only. Reserved for use by LiteRT in
  /// Play services.
  kLiteRtEnvOptionTagContext = 28,
  // An optional custom callback (`void (*)()`) invoked during synchronous
  // WebGPU buffer readback (e.g., with Dawn Wire handler) to flush outbound
  // wire commands and pump inbound events on the thread message loop.
  kLiteRtEnvOptionTagWebGpuFlushCallback = 29,
  /// \internal This is for internal use only, for a custom GPU accelerator
  /// handle.
  kLiteRtEnvOptionTagSystemGpuAcceleratorHandle = 30,
  /// \internal This is for internal use only. Populated by
  /// LiteRtCreateEnvironment with the runtime's LITERT_RUNTIME_ABI_VERSION.
  kLiteRtEnvOptionTagRuntimeAbiVersion = 31,
  // External Vulkan handles for sharing a caller-managed Vulkan device/queue
  // (WARNING: Vulkan support is experimental).
  kLiteRtEnvOptionTagVulkanInstance = 32,
  kLiteRtEnvOptionTagVulkanPhysicalDevice = 33,
  kLiteRtEnvOptionTagVulkanDevice = 34,
  kLiteRtEnvOptionTagVulkanQueue = 35,
  kLiteRtEnvOptionTagVulkanQueueFamilyIndex = 36,
  // Pointer to a litert::ml_drift::MlDriftCustomOpRegistry that adds custom
  // operators to the GPU accelerator (WARNING: experimental). The registry is
  // a C++ object, so the application and the GPU accelerator must be built
  // together from source. It must outlive the environment and every model
  // created from it.
  kLiteRtEnvOptionTagMlDriftCustomOpRegistry = 37,
  // Internal use only. Virtual null tag for option that is not defined.
  kLiteRtEnvOptionTagNull = 255,
} LiteRtEnvOptionTag;
// LINT.ThenChange(../kotlin/src/main/kotlin/com/google/ai/edge/litert/Environment.kt)

/// An object that holds option data for the LiteRtEnvironment.
///
/// @note This concrete type is part of the public API and is ABI stable.
typedef struct {
  LiteRtEnvOptionTag tag;
  LiteRtAny value;
} LiteRtEnvOption;

#if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && \
    __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtEnvOption) == 24, "LiteRtEnvOption size mismatch");
static_assert(offsetof(LiteRtEnvOption, value) == 8,
              "LiteRtEnvOption value offset mismatch");
#endif  // __cplusplus

// Arbitrary size of array following the pattern in TfLiteIntArray.
#if defined(_MSC_VER) && !defined(__clang__)
#define _LITERT_ARBITRARY_ARRAY_SIZE 1
#elif (!defined(__clang__) && defined(__GNUC__) && __GNUC__ == 6 && \
       __GNUC_MINOR__ >= 1) ||                                      \
    defined(HEXAGON) ||                                             \
    (defined(__clang__) && __clang_major__ == 7 && __clang_minor__ == 1)
#define _LITERT_ARBITRARY_ARRAY_SIZE 0
#else
#define _LITERT_ARBITRARY_ARRAY_SIZE
#endif

typedef struct {
  int64_t magic_number;
  int64_t target_number;
  // Prefix of signatures to update magic numbers. If null or empty, all
  // signatures will be updated.
  // This C string is owned by the user of LiteRT runtime and must outlive until
  // model is initialized.
  const char* signature_prefix;
} LiteRtMagicNumberConfig;

// Magic number replacement configs set as an option with a pointer to this
// structure.
typedef struct {
  int64_t num_configs;
  LiteRtMagicNumberConfig configs[_LITERT_ARBITRARY_ARRAY_SIZE];
} LiteRtMagicNumberConfigs;

typedef struct {
  // Signature with magic numbers replaced.
  // This C string is owned by the user of LiteRT runtime and must outlive until
  // model is initialized.
  const char* signature;
  // Signature to test against for verification.
  // This C string is owned by the user of LiteRT runtime and must outlive until
  // model is initialized.
  const char* test_signature;
  // Whether the ops of signature is a superset of the ops of test_signature.
  // If true, it verifies only if all ops in test_signature exists in the
  // signature in the same order and their operands are of the same shape
  // assuming that the extra ops manipulate the input/output tensors of larger
  // dimensions, but not to change the semantics of the graph.
  // If false, the test signature must be exactly the same to the signature in
  // all aspects including # of tensors, # of ops, and their shapes.
  bool is_superset;
} LiteRtMagicNumberVerification;

typedef struct {
  int64_t num_verifications;
  LiteRtMagicNumberVerification verifications[_LITERT_ARBITRARY_ARRAY_SIZE];
} LiteRtMagicNumberVerifications;

// Retrieves the value corresponding to the given tag.
//
// Returns kLiteRtStatusErrorNotFound if the option tag is not found.
LiteRtStatus LiteRtGetEnvironmentOptionsValue(LiteRtEnvironmentOptions options,
                                              LiteRtEnvOptionTag tag,
                                              LiteRtAny* value);

#ifdef __cplusplus
}
#endif  // __cplusplus

#endif  // ODML_LITERT_LITERT_C_LITERT_ENVIRONMENT_OPTIONS_H_
