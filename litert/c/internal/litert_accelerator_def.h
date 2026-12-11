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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_ACCELERATOR_DEF_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_ACCELERATOR_DEF_H_

#include <stddef.h>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// The version of the LiteRT accelerator definition.
// This version is used to ensure the ABI compatibility of the accelerator
// definition. Any changes to the LiteRtAcceleratorDef struct and HwMemoryInfo
// struct should be accompanied by an update to this version.
#define LITERT_ACCELERATOR_DEF_CURRENT_VERSION 1

// A struct that contains the data and functions that are used to define an
// accelerator. Refer litert_accelerator_registration.h for more details.
//
// Note: This struct is shared with LiteRT runtime and Accelerators. So it must
// be ABI stable.
typedef struct {
  LiteRtAbiHeader abi_header;

  LiteRtStatus (*get_name)(LiteRtAcceleratorConst accelerator,
                           const char** name);
  LiteRtStatus (*get_version)(LiteRtAcceleratorConst accelerator,
                              LiteRtApiVersion* version);
  LiteRtStatus (*get_hardware_support)(
      LiteRtAcceleratorConst accelerator,
      LiteRtHwAcceleratorSet* supported_hardware);
  LiteRtStatus (*is_tflite_delegate_responsible_for_jit_compilation)(
      LiteRtAcceleratorConst accelerator, bool* does_jit_compilation);
  LiteRtStatus (*create_delegate)(LiteRtRuntimeContext* runtime_context,
                                  LiteRtEnvironment env,
                                  LiteRtAcceleratorConst accelerator,
                                  LiteRtOptions options,
                                  LiteRtDelegateWrapper* delegate_wrapper);

  LiteRtStatus (*start_metrics_collection)(
      LiteRtRuntimeContext* runtime_context, LiteRtDelegateWrapper delegate,
      int detail_level);
  LiteRtStatus (*stop_metrics_collection)(LiteRtRuntimeContext* runtime_context,
                                          LiteRtDelegateWrapper delegate,
                                          LiteRtMetrics metrics);

  // Embedded by value; keep as the last field so appending fields to
  // LiteRtCustomTensorBufferHandlersDef_V1 preserves earlier field offsets.
  LiteRtCustomTensorBufferHandlersDef buffer_handlers;
} LiteRtAcceleratorDefV1;

// ABI compatibility check for LiteRtAcceleratorDefV1.
//
// Note: Please get review from the LiteRT ABI compatibility team when you make
// changes to this struct.
#if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && \
    __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtAcceleratorDefV1) == 208,
              "LiteRtAcceleratorDefV1 size mismatch");
static_assert(offsetof(LiteRtAcceleratorDefV1, abi_header) == 0,
              "LiteRtAcceleratorDefV1 abi_header offset mismatch");
static_assert(offsetof(LiteRtAcceleratorDefV1, get_name) == 8,
              "LiteRtAcceleratorDefV1 get_name offset mismatch");
static_assert(offsetof(LiteRtAcceleratorDefV1, get_version) == 16,
              "LiteRtAcceleratorDefV1 get_version offset mismatch");
static_assert(offsetof(LiteRtAcceleratorDefV1, get_hardware_support) == 24,
              "LiteRtAcceleratorDefV1 get_hardware_support offset mismatch");
static_assert(
    offsetof(LiteRtAcceleratorDefV1,
             is_tflite_delegate_responsible_for_jit_compilation) == 32,
    "LiteRtAcceleratorDefV1 is_tflite_delegate_responsible_for_jit_compilation "
    "offset mismatch");
static_assert(offsetof(LiteRtAcceleratorDefV1, create_delegate) == 40,
              "LiteRtAcceleratorDefV1 create_delegate offset mismatch");
static_assert(
    offsetof(LiteRtAcceleratorDefV1, start_metrics_collection) == 48,
    "LiteRtAcceleratorDefV1 start_metrics_collection offset mismatch");
static_assert(offsetof(LiteRtAcceleratorDefV1, stop_metrics_collection) == 56,
              "LiteRtAcceleratorDefV1 stop_metrics_collection offset mismatch");
static_assert(offsetof(LiteRtAcceleratorDefV1, buffer_handlers) == 64,
              "LiteRtAcceleratorDefV1 buffer_handlers offset mismatch");
#endif  // __cplusplus

typedef LiteRtAcceleratorDefV1 LiteRtAcceleratorDef;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_ACCELERATOR_DEF_H_
