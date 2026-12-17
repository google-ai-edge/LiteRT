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

#include "litert/runtime/accelerators/registration_helper.h"

#include <cstddef>
#include <utility>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_accelerator_def.h"
#include "litert/c/internal/litert_accelerator_registration.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_tensor_buffer_registry.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/internal/litert_shared_library.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/environment.h"
#include "litert/runtime/accelerators/accelerator_implementation_helper.h"

namespace litert::internal {

LiteRtStatus RegisterAcceleratorFromDef(
    LiteRtEnvironment env, const LiteRtAcceleratorDef* accelerator_def) {
  if (!LITERT_ABI_IS_COMPATIBLE(accelerator_def, /*req_major=*/1,
                                /*req_minor=*/0)) {
    return kLiteRtStatusErrorWrongVersion;
  }

  if (accelerator_def->get_name == nullptr ||
      accelerator_def->get_version == nullptr ||
      accelerator_def->get_hardware_support == nullptr ||
      accelerator_def->is_tflite_delegate_responsible_for_jit_compilation ==
          nullptr ||
      accelerator_def->create_delegate == nullptr ||
      accelerator_def->buffer_handlers.num_supported_buffer_types >=
          LITERT_CUSTOM_BUFFER_HANDLERS_DEF_MAX_SUPPORTED_BUFFER_TYPES) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  LiteRtAccelerator accelerator_handle;
  LITERT_RETURN_IF_ERROR(LiteRtCreateAccelerator(&accelerator_handle));
  AcceleratorGuard accelerator(accelerator_handle);

  // If a system runtime handle is provided (e.g. Google Play services), the
  // accelerator's hardware compatibility allowlist is not applied.
  if (env == nullptr ||
      !env->GetOption(kLiteRtEnvOptionTagSystemRuntimeHandle).has_value()) {
    LiteRtHwAcceleratorSet supported_hardware = kLiteRtHwAcceleratorNone;
    if (LiteRtStatus status = accelerator_def->get_hardware_support(
            accelerator.get(), &supported_hardware);
        status != kLiteRtStatusOk ||
        supported_hardware == kLiteRtHwAcceleratorNone) {
      return status != kLiteRtStatusOk ? status : kLiteRtStatusErrorUnsupported;
    }
  }

  LITERT_RETURN_IF_ERROR(LiteRtSetAcceleratorGetName(
      accelerator.get(), accelerator_def->get_name));
  LITERT_RETURN_IF_ERROR(LiteRtSetAcceleratorGetVersion(
      accelerator.get(), accelerator_def->get_version));
  LITERT_RETURN_IF_ERROR(LiteRtSetAcceleratorGetHardwareSupport(
      accelerator.get(), accelerator_def->get_hardware_support));
  LITERT_RETURN_IF_ERROR(LiteRtSetDelegateFunction(
      accelerator.get(), accelerator_def->create_delegate));
  LITERT_RETURN_IF_ERROR(
      LiteRtSetIsAcceleratorDelegateResponsibleForJitCompilation(
          accelerator.get(),
          accelerator_def->is_tflite_delegate_responsible_for_jit_compilation));

  if (accelerator_def->start_metrics_collection != nullptr) {
    LITERT_RETURN_IF_ERROR(LiteRtSetAcceleratorStartMetricsCollection(
        accelerator.get(), accelerator_def->start_metrics_collection));
  }
  if (accelerator_def->stop_metrics_collection != nullptr) {
    LITERT_RETURN_IF_ERROR(LiteRtSetAcceleratorStopMetricsCollection(
        accelerator.get(), accelerator_def->stop_metrics_collection));
  }

  LITERT_RETURN_IF_ERROR(
      LiteRtRegisterAccelerator(env, accelerator.release(), nullptr, nullptr));

  // Populate a local versioned handlers def gated by the outer
  // `accelerator_def->abi_header` so pre-existing 200-byte accelerator
  // prebuilts (which leave `buffer_handlers.abi_header` zero-initialized)
  // neither fail version checks nor read past `struct_size`.
  LiteRtCustomTensorBufferHandlersDef handlers_def = {};
  handlers_def.abi_header = {
      .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef),
      .major_version = 1,
      .minor_version = 1,
      .reserved = 0,
  };
  handlers_def.create_func =
      LITERT_ABI_HAS_API(accelerator_def, /*req_major=*/1,
                         buffer_handlers.create_func)
          ? accelerator_def->buffer_handlers.create_func
          : nullptr;
  handlers_def.destroy_func =
      LITERT_ABI_HAS_API(accelerator_def, /*req_major=*/1,
                         buffer_handlers.destroy_func)
          ? accelerator_def->buffer_handlers.destroy_func
          : nullptr;
  handlers_def.lock_func = LITERT_ABI_HAS_API(accelerator_def, /*req_major=*/1,
                                              buffer_handlers.lock_func)
                               ? accelerator_def->buffer_handlers.lock_func
                               : nullptr;
  handlers_def.unlock_func =
      LITERT_ABI_HAS_API(accelerator_def, /*req_major=*/1,
                         buffer_handlers.unlock_func)
          ? accelerator_def->buffer_handlers.unlock_func
          : nullptr;
  handlers_def.clear_func = LITERT_ABI_HAS_API(accelerator_def, /*req_major=*/1,
                                               buffer_handlers.clear_func)
                                ? accelerator_def->buffer_handlers.clear_func
                                : nullptr;
  handlers_def.import_func =
      LITERT_ABI_HAS_API(accelerator_def, /*req_major=*/1,
                         buffer_handlers.import_func)
          ? accelerator_def->buffer_handlers.import_func
          : nullptr;
  handlers_def.copy_func = LITERT_ABI_HAS_API(accelerator_def, /*req_major=*/1,
                                              buffer_handlers.copy_func)
                               ? accelerator_def->buffer_handlers.copy_func
                               : nullptr;
  for (size_t i = 0;
       i < accelerator_def->buffer_handlers.num_supported_buffer_types; ++i) {
    const LiteRtTensorBufferType buffer_type =
        accelerator_def->buffer_handlers.supported_buffer_types[i];
    LiteRtEnvOptionTag device_tag = accelerator_def->buffer_handlers.device_tag;
    LiteRtEnvOptionTag queue_tag = accelerator_def->buffer_handlers.queue_tag;
    // Hybrid GPU accelerators register both OpenCL and WebGPU buffer types
    // under one LiteRtCustomTensorBufferHandlersDef whose device_tag/queue_tag
    // can only name a single backend. Map each GPU buffer family to its own
    // environment tags so CustomBuffer resolves resources from the owning
    // LiteRtEnvironment.
    if (IsOpenClMemory(buffer_type)) {
      device_tag = kLiteRtEnvOptionTagOpenClContext;
      queue_tag = kLiteRtEnvOptionTagOpenClCommandQueue;
    } else if (IsWebGpuMemory(buffer_type)) {
      device_tag = kLiteRtEnvOptionTagWebGpuDevice;
      queue_tag = kLiteRtEnvOptionTagWebGpuQueue;
    }
    LITERT_RETURN_IF_ERROR(LiteRtRegisterTensorBufferHandlersFromDef(
        env, buffer_type, device_tag, queue_tag, &handlers_def));
  }

  return kLiteRtStatusOk;
}

Expected<SharedLibrary> LoadSharedLibrary(absl::string_view shlib_path,
                                          bool try_default_on_failure) {
  auto result = SharedLibrary::Load(shlib_path, RtldFlags::Lazy().Local());
  if (result || !try_default_on_failure) {
    return result;
  }
  return SharedLibrary::Load(RtldFlags::kDefault);
}

Expected<void> RegisterSharedObjectAcceleratorViaFunctionPointer(
    LiteRtEnvironmentT& environment, absl::string_view shlib_path,
    absl::string_view registration_function_name, bool try_default_on_failure) {
  LITERT_ASSIGN_OR_RETURN(
      auto shlib, LoadSharedLibrary(shlib_path, try_default_on_failure));
  LITERT_ASSIGN_OR_RETURN(
      auto registration_function,
      shlib.LookupSymbol<LiteRtStatus (*)(LiteRtEnvironment)>(
          registration_function_name.data()));
  LITERT_RETURN_IF_ERROR(registration_function(&environment));
  environment.GetAcceleratorRegistry().TakeOwnershipOfSharedLibrary(
      std::move(shlib));
  return {};
}

Expected<void> RegisterSharedObjectAcceleratorViaAcceleratorDef(
    LiteRtEnvironmentT& environment, absl::string_view shlib_path,
    absl::string_view accelerator_def_name, bool try_default_on_failure) {
  LITERT_ASSIGN_OR_RETURN(
      auto shlib, LoadSharedLibrary(shlib_path, try_default_on_failure));
  LITERT_ASSIGN_OR_RETURN(auto accelerator_def,
                          shlib.LookupSymbol<const LiteRtAcceleratorDef*>(
                              accelerator_def_name.data()));

  LITERT_RETURN_IF_ERROR(
      RegisterAcceleratorFromDef(&environment, accelerator_def));

  environment.GetAcceleratorRegistry().TakeOwnershipOfSharedLibrary(
      std::move(shlib));
  return {};
}

}  // namespace litert::internal
