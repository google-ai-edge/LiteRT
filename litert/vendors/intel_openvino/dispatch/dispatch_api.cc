// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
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

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>  // NOLINT

#include "openvino/core/except.hpp"
#include "openvino/runtime/core.hpp"  // NOLINT
#include "openvino/runtime/tensor.hpp"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/options/litert_intel_openvino_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_intel_openvino_options.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/intel_openvino/dispatch/device_context.h"
#include "litert/vendors/intel_openvino/dispatch/invocation_context.h"
#include "litert/vendors/intel_openvino/dispatch/npudsl_dispatch.h"
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "litert/vendors/intel_openvino/dispatch/openvino_tensor_buffer.h"
#include "litert/vendors/intel_openvino/openvino_version_info.h"

namespace litert {
namespace openvino {

using IntelOpenVinoOptions = ::litert::intel_openvino::IntelOpenVinoOptions;
namespace {

std::unique_ptr<IntelOpenVinoOptions> ParseIntelOpenVinoOptions(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options) {
  if (!options) return nullptr;
  litert::internal::OptionsWrapper internal_options(
      litert::internal::ContextWrapper(runtime_context), options);
  auto opaque_options_result = internal_options.GetOpaqueOptions();
  if (opaque_options_result) {
    auto payload_data_result = opaque_options_result->FindOpaqueOptions(
        LrtGetIntelOpenVinoOptionsIdentifier());
    if (payload_data_result && payload_data_result.Value() != nullptr) {
      LrtIntelOpenVinoOptions raw_options = nullptr;
      if (LrtCreateIntelOpenVinoOptionsFromToml(
              static_cast<const char*>(payload_data_result.Value()),
              &raw_options) == kLiteRtStatusOk) {
        return std::make_unique<IntelOpenVinoOptions>(
            IntelOpenVinoOptions::CreateFromOwnedHandle(raw_options));
      }
    }
  }
  return nullptr;
}

}  // namespace

LiteRtStatus CreateOpenVinoTensorBuffer(
    LiteRtGpuDeviceId device_id, LiteRtGpuQueueId queue_id,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferType buffer_type, size_t bytes, size_t packed_bytes,
    HwMemoryInfoPtr* hw_memory_info) {
  auto memory_info = std::make_unique<HwMemoryInfo>();
  auto custom_tensor_buffer = std::make_unique<OpenVinoTensorBuffer>();
  litert::Expected<void> result =
      custom_tensor_buffer->Alloc(*tensor_type, bytes);
  if (!result) {
    LITERT_LOG(LITERT_ERROR, "Failed to alloc OpenVino tensor buffer %d.",
               bytes);
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  memory_info->memory_handle = custom_tensor_buffer.release();
  *hw_memory_info = memory_info.release();
  return kLiteRtStatusOk;
}

// import_func: `hw_buffer_handle` is the custom handle of an existing OpenVINO
// tensor buffer, i.e. the `OpenVinoTensorBuffer*` returned by
// LiteRtGetTensorBufferCustomTensorBufferHandle (for the NPU and GPU devices,
// a host tensor allocated by the device's remote context). The result is a
// non-owning ov::Tensor view of `tensor_type` onto the source's memory; the
// source must outlive it.
LiteRtStatus ImportOpenVinoTensorBuffer(
    LiteRtGpuDeviceId device_id, LiteRtGpuQueueId queue_id,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferType buffer_type, HwMemoryHandle hw_buffer_handle,
    size_t bytes, size_t packed_bytes, HwMemoryInfoPtr* hw_memory_info) {
  if (hw_buffer_handle == nullptr) {
    LITERT_LOG(LITERT_ERROR, "Cannot import a null OpenVino tensor buffer.");
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* source = static_cast<OpenVinoTensorBuffer*>(hw_buffer_handle);
  litert::Expected<ov::Tensor> source_tensor = source->GetOVTensor();
  if (!source_tensor) {
    LITERT_LOG(LITERT_ERROR, "Source OpenVino tensor buffer has no data: %s",
               source_tensor.Error().Message().c_str());
    return kLiteRtStatusErrorInvalidArgument;
  }
  // The view must stay within the source's memory; Wrap() only checks that
  // the view's tensor fits in `bytes`.
  if (bytes > source_tensor->get_byte_size()) {
    LITERT_LOG(LITERT_ERROR,
               "Cannot import %zu bytes from an OpenVino tensor buffer of %zu "
               "bytes.",
               bytes, source_tensor->get_byte_size());
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto memory_info = std::make_unique<HwMemoryInfo>();
  auto custom_tensor_buffer = std::make_unique<OpenVinoTensorBuffer>();
  litert::Expected<void> result =
      custom_tensor_buffer->Wrap(*tensor_type, source_tensor->data(), bytes);
  if (!result) {
    LITERT_LOG(LITERT_ERROR, "Failed to wrap OpenVino tensor buffer: %s",
               result.Error().Message().c_str());
    return kLiteRtStatusErrorInvalidArgument;
  }
  memory_info->memory_handle = custom_tensor_buffer.release();
  *hw_memory_info = memory_info.release();
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyOpenVinoTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  // Always delete: the buffer may never have been touched (see
  // OpenVinoTensorBuffer), and asking for its data here would create it.
  delete reinterpret_cast<OpenVinoTensorBuffer*>(hw_memory_info->memory_handle);
  delete hw_memory_info;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockOpenVinoTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  return kLiteRtStatusOk;
}

LiteRtStatus ClearOpenVinoTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  auto result = reinterpret_cast<OpenVinoTensorBuffer*>(
                    hw_memory_info->memory_handle)
                    ->Clear();
  if (!result) {
    LITERT_LOG(LITERT_ERROR, "Failed to clear tensor buffer: %s",
               result.Error().Message().c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LockOpenVinoTensorBuffer(HwMemoryInfoPtr hw_memory_info,
                                      LiteRtTensorBufferLockMode mode,
                                      void** host_memory_ptr) {
  OpenVinoTensorBuffer* custom_tensor_buffer =
      reinterpret_cast<OpenVinoTensorBuffer*>(hw_memory_info->memory_handle);
  auto result = custom_tensor_buffer->GetTensorData();
  if (!result) {
    LITERT_LOG(LITERT_ERROR, "Failed to lock tensor buffer: %s",
               result.Error().Message().c_str());
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  *host_memory_ptr = result.Value();
  return kLiteRtStatusOk;
}

// Initialize the Dispatch API runtime.
// This function should be called before calling any other Dispatch API
// functions.
LiteRtStatus DispatchInitialize(const LiteRtRuntimeContext* runtime_context,
                                LiteRtEnvironment env, LiteRtOptions options) {
  LITERT_LOG(LITERT_INFO,
             "DispatchInitialize called; options argument is %s.",
             options ? "present" : "null");
  LiteRtEnvironmentOptions environment_options;
  if (runtime_context->get_environment_options(env, &environment_options) ==
      kLiteRtStatusOk) {
    LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                       environment_options);
  }
  return kLiteRtStatusOk;
}

// Return the vendor id of the Dispatch API runtime.
// This function returns a pointer to a statically allocated string that is the
// ID of vendor providing the Dispatch API runtime.
LiteRtStatus DispatchGetVendorId(const char** vendor_id) {
  *vendor_id = "Intel_Openvino";
  return kLiteRtStatusOk;
}

// Return the build ID of the Dispatch API runtime.
// This function returns a pointer to a statically allocated string that is the
// ID of the Dispatch API runtime build.
LiteRtStatus DispatchGetBuildId(const char** build_id) {
  if (build_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  static const auto* const build_id_str = new std::string([] {
    const std::string openvino_ver_str =
        litert::openvino::GetOpenVINOVersionString();
    return absl::StrFormat("Intel OpenVINO Dispatch API version %d.%d.%d, %s",
                           LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
                           LITERT_API_VERSION_PATCH, openvino_ver_str);
  }());
  *build_id = build_id_str->c_str();
  return kLiteRtStatusOk;
}

// Return the capabilities supported by the Dispatch API runtime as a set of the
// values specified in LiteRtDispatchCapabilities.
LiteRtStatus DispatchGetCapabilities(int* capabilities) {
  // TODO: add support for async later
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

// Create a `LiteRtDispatchDeviceContext` object.
// The returned object is used to talk with the underlying HW. The caller owns
// the memory associated with the context and should call
// LiteRtDispatchDeviceContextDestroy() to release it. Return NULL in case of
// error.
LiteRtStatus DispatchDeviceContextCreate(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    LiteRtDispatchDeviceContext* device_context) {
  LITERT_LOG(LITERT_INFO,
             "DispatchDeviceContextCreate called; parsing per-context "
             "options (argument is %s).",
             options ? "present" : "null");
  try {
    auto intel_openvino_options =
        ParseIntelOpenVinoOptions(runtime_context, options);
    if (auto context = LiteRtDispatchDeviceContextT::Create(
            runtime_context, std::move(intel_openvino_options));
        context) {
      *device_context = context->release();
      return kLiteRtStatusOk;
    } else {
      LITERT_LOG(LITERT_ERROR, "Failed to create device context: %s",
                 context.Error().Message().c_str());
      return context.Error().Status();
    }
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR, "Exception in Dispatch device_context_create: %s",
               e.what());
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

// Release a `LiteRtDispatchDeviceContext` object.
// The given context should be release only after releasing all associated
// objects.
LiteRtStatus DispatchDeviceContextDestroy(
    LiteRtDispatchDeviceContext device_context) {
  npudsl::OnDeviceContextDestroyed(device_context);
  delete device_context;
  return kLiteRtStatusOk;
}

// Given a tensor type for an invocation context input, obtain the attributes
// the HW requires for the associated tensor buffer. The returned
// `tensor_buffer_requirements` object is owned by the caller.
LiteRtStatus DispatchGetInputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int input_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::GetRequirements(invocation_context, tensor_type,
                                   tensor_buffer_requirements);
  }
  if (auto result =
          invocation_context->GetInputRequirements(input_index, *tensor_type);
      result) {
    *tensor_buffer_requirements = *result;
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to get input requirements: %s",
               result.Error().Message().c_str());
    return result.Error().Status();
  }
}

// Given a tensor type for an invocation context output, obtain the attributes
// the HW requires for the associated tensor buffer. The returned
// `tensor_buffer_requirements` object is owned by the caller.
LiteRtStatus DispatchGetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::GetRequirements(invocation_context, tensor_type,
                                   tensor_buffer_requirements);
  }
  if (auto result =
          invocation_context->GetOutputRequirements(output_index, *tensor_type);
      result) {
    *tensor_buffer_requirements = *result;
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to get output requirements: %s",
               result.Error().Message().c_str());
    return result.Error().Status();
  }
}

// Registers a buffer with the given device context.
// Note: The memory backing the buffer should be valid until
// `LiteRtDispatchUnregisterTensorBuffer` is called.
LiteRtStatus DispatchRegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBuffer tensor_buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle) {
  try {
    if (auto status = device_context->RegisterTensorBuffer(tensor_buffer);
        !status) {
      LITERT_LOG(LITERT_ERROR, "Failed to register buffer: %s",
                 status.Error().Message().c_str());
      return status.Error().Status();
    } else {
      *tensor_buffer_handle = *status;
      npudsl::OnTensorBufferRegistered(device_context, tensor_buffer,
                                       *tensor_buffer_handle);
      return kLiteRtStatusOk;
    }
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR, "Exception in Dispatch register_tensor_buffer: %s",
               e.what());
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

// Unregisters the registered buffer associated with the given
// `LiteRtTensorBufferHandle`.
// Note: The registered `LiteRtTensorBufferHandle` is supposed to be
// unregistered with this function before the associated `ThrContext` is deleted
// by calling `LiteRtDispatchDeviceContextDestroy`.
LiteRtStatus DispatchUnregisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  npudsl::OnTensorBufferUnregistered(device_context, tensor_buffer_handle);
  try {
    if (auto status =
            device_context->UnregisterTensorBuffer(tensor_buffer_handle);
        !status) {
      LITERT_LOG(LITERT_ERROR, "Failed to unregister buffer: %s",
                 status.Error().Message().c_str());
      return status.Error().Status();
    } else {
      return kLiteRtStatusOk;
    }
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR,
               "Exception in Dispatch unregister_tensor_buffer: %s", e.what());
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

// Create an invocation context to run a given function from a given
// executable. Parameter `function_name` is required if the provided executable
// includes multiple functions.
LiteRtStatus DispatchInvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  // NPU DSL packages run on the NPU DSL library, before anything of OpenVINO
  if (npudsl::IsNpuDslBytecode(exec_bytecode_buffer)) {
    return npudsl::InvocationContextCreate(
        runtime_context, device_context, exec_bytecode_buffer, function_name,
        num_inputs, num_outputs, invocation_context);
  }
  try {
    auto context = LiteRtDispatchInvocationContextT::Create(
        *device_context, exec_type, exec_bytecode_buffer, function_name,
        num_inputs, num_outputs, device_context->intel_openvino_options());
    if (!context) {
      LITERT_LOG(LITERT_ERROR,
                 "Failed to create context from context binary: %s",
                 context.Error().Message().c_str());
      return context.Error().Status();
    }
    *invocation_context = context->release();
    return kLiteRtStatusOk;
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR,
               "Exception in Dispatch invocation_context_create: %s", e.what());
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

LiteRtStatus DispatchInvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::InvocationContextDestroy(invocation_context);
  }
  delete invocation_context;
  return kLiteRtStatusOk;
}

LiteRtStatus DispatchInvocationContextSetSchedulingInfo(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtSchedulingInfo* scheduling_info) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (npudsl::Owns(invocation_context)) {
    return kLiteRtStatusOk;   // one NPU DSL launch at a time: nothing to schedule
  }
  invocation_context->SetSchedulingInfo(scheduling_info);
  return kLiteRtStatusOk;
}

LiteRtStatus DispatchAttachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::AttachInput(invocation_context, graph_input_index,
                               tensor_buffer_handle);
  }
  try {
    if (auto status = invocation_context->AttachInput(graph_input_index,
                                                      tensor_buffer_handle);
        !status) {
      LITERT_LOG(LITERT_ERROR, "Failed to attach input: %s",
                 status.Error().Message().c_str());
      return status.Error().Status();
    }
    return kLiteRtStatusOk;
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR, "Exception in Dispatch attach_input: %s",
               e.what());
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

LiteRtStatus DispatchAttachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::AttachOutput(invocation_context, graph_output_index,
                                tensor_buffer_handle);
  }
  try {
    if (auto status = invocation_context->AttachOutput(graph_output_index,
                                                       tensor_buffer_handle);
        !status) {
      LITERT_LOG(LITERT_ERROR, "Failed to attach output: %s",
                 status.Error().Message().c_str());
      return status.Error().Status();
    }
    return kLiteRtStatusOk;
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR, "Exception in Dispatch attach_output: %s",
               e.what());
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

LiteRtStatus DispatchDetachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::DetachInput(invocation_context, graph_input_index,
                               tensor_buffer_handle);
  }
  if (auto status = invocation_context->DetachInput(graph_input_index,
                                                    tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to detach input: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus DispatchDetachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::DetachOutput(invocation_context, graph_output_index,
                                tensor_buffer_handle);
  }
  if (auto status = invocation_context->DetachOutput(graph_output_index,
                                                     tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to detach output: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus DispatchInvoke(
    LiteRtDispatchInvocationContext invocation_context) {
  if (npudsl::Owns(invocation_context)) {
    return npudsl::Invoke(invocation_context);
  }
  try {
    if (auto status = invocation_context->Invoke(); !status) {
      LITERT_LOG(LITERT_ERROR, "Failed to invoke context: %s",
                 status.Error().Message().c_str());
      return status.Error().Status();
    }
    return kLiteRtStatusOk;
  } catch (const ov::Exception& e) {
    LITERT_LOG(LITERT_ERROR, "Exception in Dispatch invoke: %s", e.what());
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  return kLiteRtStatusOk;
}

}  // namespace openvino
}  // namespace litert

namespace {

static const LiteRtDispatchInterface_V1 TheInterface = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtDispatchInterface_V1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .initialize = litert::openvino::DispatchInitialize,
    .get_vendor_id = litert::openvino::DispatchGetVendorId,
    .get_build_id = litert::openvino::DispatchGetBuildId,
    .get_capabilities = litert::openvino::DispatchGetCapabilities,
    .device_context_create = litert::openvino::DispatchDeviceContextCreate,
    .device_context_destroy = litert::openvino::DispatchDeviceContextDestroy,
    .get_input_requirements = litert::openvino::DispatchGetInputRequirements,
    .get_output_requirements = litert::openvino::DispatchGetOutputRequirements,
    .register_tensor_buffer = litert::openvino::DispatchRegisterTensorBuffer,
    .unregister_tensor_buffer =
        litert::openvino::DispatchUnregisterTensorBuffer,
    .invocation_context_create =
        litert::openvino::DispatchInvocationContextCreate,
    .invocation_context_destroy =
        litert::openvino::DispatchInvocationContextDestroy,
    .invocation_context_set_scheduling_info =
        litert::openvino::DispatchInvocationContextSetSchedulingInfo,
    .attach_input = litert::openvino::DispatchAttachInput,
    .attach_output = litert::openvino::DispatchAttachOutput,
    .detach_input = litert::openvino::DispatchDetachInput,
    .detach_output = litert::openvino::DispatchDetachOutput,
    .invoke = litert::openvino::DispatchInvoke,
    .start_metrics_collection = nullptr,
    .stop_metrics_collection = nullptr,
    .get_num_metrics = nullptr,
    .get_metric = nullptr,
    .destroy_metrics = nullptr,
    .check_runtime_compatibility = litert::openvino::CheckRuntimeCompatibility,
};

static const LiteRtCustomTensorBufferHandlersDef_V1 TheTensorBufferHandlers = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef_V1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .create_func = litert::openvino::CreateOpenVinoTensorBuffer,
    .destroy_func = litert::openvino::DestroyOpenVinoTensorBuffer,
    .lock_func = litert::openvino::LockOpenVinoTensorBuffer,
    .unlock_func = litert::openvino::UnlockOpenVinoTensorBuffer,
    .clear_func = litert::openvino::ClearOpenVinoTensorBuffer,
    .import_func = litert::openvino::ImportOpenVinoTensorBuffer,
    .device_tag = kLiteRtEnvOptionTagNull,
    .queue_tag = kLiteRtEnvOptionTagNull,
    .num_supported_buffer_types = 1,
    .supported_buffer_types = {kLiteRtTensorBufferTypeOpenVINOTensorBuffer},
};

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchQueryInterface(
    LiteRtDispatchInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1) {
    if (interface_id == kLiteRtInterfaceBasic) {
      *out_interface = &TheInterface;
      return kLiteRtStatusOk;
    } else if (interface_id == kLiteRtInterfaceCustomTensorBufferHandlers) {
      *out_interface = &TheTensorBufferHandlers;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
