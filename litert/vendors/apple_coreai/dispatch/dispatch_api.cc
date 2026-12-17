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

#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_tensor_buffer.h"
#include "litert/vendors/apple_coreai/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/apple_coreai/dispatch/litert_dispatch_invocation_context.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

namespace {

LiteRtOptions static_options = nullptr;

}  // namespace

namespace litert::apple_coreai {

LiteRtStatus LiteRtInitialize(const LiteRtRuntimeContext* runtime_context,
                              LiteRtEnvironment environment,
                              LiteRtOptions options) {
  if (runtime_context != nullptr && environment != nullptr) {
    LiteRtEnvironmentOptions environment_options = nullptr;
    if (runtime_context->get_environment_options(
            environment, &environment_options) == kLiteRtStatusOk) {
      LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                         environment_options);
    }
  }
  static_options = options;
  LITERT_LOG(LITERT_INFO, "Initializing Apple CoreAI Dispatch backend");
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetVendorId(const char** vendor_id) {
  if (vendor_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *vendor_id = "Apple";
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetBuildId(const char** build_id) {
  if (build_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *build_id = "Apple CoreAI Dispatch API v1.0";
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCapabilities(int* capabilities) {
  if (capabilities == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDeviceContextCreate(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    LiteRtDispatchDeviceContext* device_context) {
  if (device_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const LiteRtOptions effective_options =
      options != nullptr ? options : static_options;
  auto context =
      LiteRtDispatchDeviceContextT::Create(runtime_context, effective_options);
  if (!context) {
    LITERT_LOG(LITERT_ERROR, "Failed to create device context: %s",
               context.Error().Message().c_str());
    return context.Error().Status();
  }
  *device_context = context->release();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDeviceContextDestroy(
    LiteRtDispatchDeviceContext device_context) {
  delete device_context;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetInputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int input_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (invocation_context == nullptr || tensor_type == nullptr ||
      tensor_buffer_requirements == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto reqs =
      invocation_context->GetInputRequirements(input_index, *tensor_type);
  if (!reqs) {
    LITERT_LOG(LITERT_ERROR, "Failed to get input buffer requirements: %s",
               reqs.Error().Message().c_str());
    return reqs.Error().Status();
  }
  *tensor_buffer_requirements = *reqs;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (invocation_context == nullptr || tensor_type == nullptr ||
      tensor_buffer_requirements == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto reqs =
      invocation_context->GetOutputRequirements(output_index, *tensor_type);
  if (!reqs) {
    LITERT_LOG(LITERT_ERROR, "Failed to get output buffer requirements: %s",
               reqs.Error().Message().c_str());
    return reqs.Error().Status();
  }
  *tensor_buffer_requirements = *reqs;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtRegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBuffer tensor_buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle) {
  if (device_context == nullptr || tensor_buffer_handle == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto handle = device_context->RegisterTensorBuffer(tensor_buffer);
  if (!handle) {
    LITERT_LOG(LITERT_ERROR, "Failed to register tensor buffer: %s",
               handle.Error().Message().c_str());
    return handle.Error().Status();
  }
  *tensor_buffer_handle = *handle;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtUnregisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (device_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto status = device_context->UnregisterTensorBuffer(tensor_buffer_handle);
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "Failed to unregister tensor buffer: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtInvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto context = LiteRtDispatchInvocationContextT::Create(
      runtime_context, device_context, exec_type, exec_bytecode_buffer,
      function_name, num_inputs, num_outputs);
  if (!context) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to create invocation context from bytecode: %s",
               context.Error().Message().c_str());
    return context.Error().Status();
  }
  *invocation_context = context->release();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtInvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  delete invocation_context;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtInvocationContextSetSchedulingInfo(
    LiteRtDispatchInvocationContext /*invocation_context*/,
    const LiteRtSchedulingInfo* /*scheduling_info*/) {
  return kLiteRtStatusErrorUnsupported;
}

LiteRtStatus LiteRtAttachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto status =
      invocation_context->AttachInput(graph_input_index, tensor_buffer_handle);
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "Failed to attach input: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtAttachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto status = invocation_context->AttachOutput(graph_output_index,
                                                 tensor_buffer_handle);
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "Failed to attach output: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDetachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto status =
      invocation_context->DetachInput(graph_input_index, tensor_buffer_handle);
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "Failed to detach input: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDetachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto status = invocation_context->DetachOutput(graph_output_index,
                                                 tensor_buffer_handle);
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "Failed to detach output: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtInvoke(LiteRtDispatchInvocationContext invocation_context) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto status = invocation_context->Invoke();
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "Failed to invoke context: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions /*env*/,
                                       LiteRtOptions /*options*/) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  if (LiteRtCompareApiVersion(api_version, kApiVersion) > 0) {
    LITERT_LOG(LITERT_ERROR,
               "LiteRT API version too new for dispatch runtime. Caller "
               "version %d.%d.%d requires runtime version <= %d.%d.%d.",
               api_version.major, api_version.minor, api_version.patch,
               kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
    return kLiteRtStatusErrorUnsupportedRuntimeVersion;
  }
  return kLiteRtStatusOk;
}

}  // namespace litert::apple_coreai

namespace {

static const LiteRtDispatchInterface_V1 TheInterface = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtDispatchInterface_V1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .initialize = litert::apple_coreai::LiteRtInitialize,
    .get_vendor_id = litert::apple_coreai::LiteRtGetVendorId,
    .get_build_id = litert::apple_coreai::LiteRtGetBuildId,
    .get_capabilities = litert::apple_coreai::LiteRtGetCapabilities,
    .device_context_create = litert::apple_coreai::LiteRtDeviceContextCreate,
    .device_context_destroy = litert::apple_coreai::LiteRtDeviceContextDestroy,
    .get_input_requirements = litert::apple_coreai::LiteRtGetInputRequirements,
    .get_output_requirements =
        litert::apple_coreai::LiteRtGetOutputRequirements,
    .register_tensor_buffer = litert::apple_coreai::LiteRtRegisterTensorBuffer,
    .unregister_tensor_buffer =
        litert::apple_coreai::LiteRtUnregisterTensorBuffer,
    .invocation_context_create =
        litert::apple_coreai::LiteRtInvocationContextCreate,
    .invocation_context_destroy =
        litert::apple_coreai::LiteRtInvocationContextDestroy,
    .invocation_context_set_scheduling_info =
        litert::apple_coreai::LiteRtInvocationContextSetSchedulingInfo,
    .attach_input = litert::apple_coreai::LiteRtAttachInput,
    .attach_output = litert::apple_coreai::LiteRtAttachOutput,
    .detach_input = litert::apple_coreai::LiteRtDetachInput,
    .detach_output = litert::apple_coreai::LiteRtDetachOutput,
    .invoke = litert::apple_coreai::LiteRtInvoke,
    .start_metrics_collection = nullptr,
    .stop_metrics_collection = nullptr,
    .get_num_metrics = nullptr,
    .get_metric = nullptr,
    .destroy_metrics = nullptr,
    .check_runtime_compatibility =
        litert::apple_coreai::CheckRuntimeCompatibility,
    .invocation_context_set_options = nullptr,
    .get_hooks = nullptr,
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
      *out_interface = &litert::apple_coreai::coreai_tensor_buffer_handlers;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
