// Copyright 2024 Google LLC.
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

#include <cstdio>
#include <optional>
#include <string>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_any.h"

#if LITERT_HAS_AHWB_SUPPORT
#include <android/hardware_buffer.h>
#endif

#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_opaque_options_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/mediatek/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/mediatek/dispatch/litert_dispatch_invocation_context.h"
#include "litert/vendors/mediatek/neuron_adapter_api.h"
#include "litert/vendors/mediatek/schema/schema_resolver.h"

namespace {

litert::mediatek::NeuronAdapterApi* static_neuron_adapter;
char BuildId[256];

LiteRtEnvironmentOptions static_environment_options;

LiteRtOptions static_options;

}  // namespace

namespace litert {
namespace mediatek {

// /////////////////////////////////////////////////////////////////////////////
// Basic Execution API
// /////////////////////////////////////////////////////////////////////////////

std::optional<std::string> GetSharedLibraryDir(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtEnvironmentOptions environment_options) {
  LiteRtAny dispatch_lib_dir_any;
  auto status = runtime_context->get_environment_options_value(
      environment_options, kLiteRtEnvOptionTagDispatchLibraryDir,
      &dispatch_lib_dir_any);
  if (status != kLiteRtStatusOk) {
    LITERT_LOG(LITERT_INFO, "Failed to get dispatch library dir option: %s",
               LiteRtGetStatusString(status));
    return std::nullopt;
  }
  return std::string(dispatch_lib_dir_any.str_value);
}

LiteRtStatus LiteRtInitialize(const LiteRtRuntimeContext* runtime_context,
                              LiteRtEnvironment environment,
                              LiteRtOptions options) {
  LiteRtEnvironmentOptions environment_options;
  if (runtime_context->get_environment_options(
          environment, &environment_options) == kLiteRtStatusOk) {
    LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                       environment_options);
  }
  static_environment_options = environment_options;
  static_options = options;

  LrtMediatekOptions* mediatek_opts = nullptr;
  const char* mt_payload = "";
  if (options) {
    litert::internal::OptionsWrapper internal_options(
        litert::internal::ContextWrapper(runtime_context), options);
    auto opaque_options_result = internal_options.GetOpaqueOptions();
    if (opaque_options_result) {
      auto payload_data_result =
          opaque_options_result->FindOpaqueOptions("mediatek");
      if (payload_data_result && payload_data_result.Value() != nullptr) {
        mt_payload = reinterpret_cast<const char*>(payload_data_result.Value());
      }
    }
  }

  auto create_status =
      LrtCreateMediatekOptionsFromToml(mt_payload, &mediatek_opts);
  if (create_status != kLiteRtStatusOk) {
    LITERT_LOG(LITERT_ERROR, "Failed to parse Mediatek options: %d",
               create_status);
    return create_status;
  }

  auto shared_library_dir_opt =
      GetSharedLibraryDir(runtime_context, environment_options);

  if (auto neuron_adapter_api = litert::mediatek::NeuronAdapterApi::Create(
          shared_library_dir_opt, mediatek_opts);
      neuron_adapter_api) {
    static_neuron_adapter = neuron_adapter_api->release();
  } else {
    LrtDestroyMediatekOptions(mediatek_opts);
    LITERT_LOG(LITERT_INFO, "Initialization failure: %s",
               neuron_adapter_api.Error().Message().c_str());
    return neuron_adapter_api.Error().Status();
  }

  LrtDestroyMediatekOptions(mediatek_opts);

  // Get cached Neuron SDK version (populated during Create)
  const auto& version = static_neuron_adapter->RuntimeVersion();
  LITERT_LOG(LITERT_INFO, "Neuron SDK version: %d.%d.%d", version.major,
             version.minor, version.patch);

  snprintf(BuildId, sizeof(BuildId),
           "MediaTek Dispatch API version %d.%d.%d, NeuronAdaptor API version "
           "%d.%d.%d",
           LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
           LITERT_API_VERSION_PATCH, version.major, version.minor,
           version.patch);
  BuildId[sizeof(BuildId) - 1] = 0;

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetVendorId(const char** vendor_id) {
  *vendor_id = "MediaTek";
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetBuildId(const char** build_id) {
  *build_id = BuildId;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCapabilities(int* capabilities) {
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDeviceContextCreate(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    LiteRtDispatchDeviceContext* device_context) {
  if (auto context = LiteRtDispatchDeviceContextT::Create(
          runtime_context, *static_neuron_adapter);
      context) {
    *device_context = context->release();
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to create device context: %s",
               context.Error().Message().c_str());
    return context.Error().Status();
  }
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
  if (auto requirements =
          invocation_context->GetInputRequirements(input_index, *tensor_type);
      requirements) {
    *tensor_buffer_requirements = *requirements;
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to get tensor buffer requirements: %s",
               requirements.Error().Message().c_str());
    return requirements.Error().Status();
  }
}

LiteRtStatus LiteRtGetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (auto requirements =
          invocation_context->GetOutputRequirements(output_index, *tensor_type);
      requirements) {
    *tensor_buffer_requirements = *requirements;
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to get tensor buffer requirements: %s",
               requirements.Error().Message().c_str());
    return requirements.Error().Status();
  }
}

LiteRtStatus LiteRtRegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBuffer tensor_buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle) {
  if (auto result = device_context->RegisterTensorBuffer(tensor_buffer);
      result) {
    *tensor_buffer_handle = *result;
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to register tensor buffer: %s",
               result.Error().Message().c_str());
    return result.Error().Status();
  }
}

LiteRtStatus LiteRtUnregisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status =
          device_context->UnregisterTensorBuffer(tensor_buffer_handle);
      !status) {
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
  // Neuron SDK version compatibility check is performed during context
  // creation. Returns kLiteRtStatusErrorIncompatibleByteCodeVersion if major
  // version mismatch.
  auto context = LiteRtDispatchInvocationContextT::Create(
      *static_neuron_adapter, device_context, exec_type, exec_bytecode_buffer,
      function_name, num_inputs, num_outputs);
  if (!context) {
    LITERT_LOG(LITERT_ERROR, "Failed to create context from context binary: %s",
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
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtSchedulingInfo* scheduling_info) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (auto status = invocation_context->SetSchedulingInfo(scheduling_info);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to set Scheduling Info: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtInvocationContextSetOptions(
    LiteRtDispatchInvocationContext invocation_context, LiteRtOptions options) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (auto status = invocation_context->SetOptions(options); !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to set invocation context options: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtAttachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status = invocation_context->AttachInput(graph_input_index,
                                                    tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to attach input: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtAttachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status = invocation_context->AttachOutput(graph_output_index,
                                                     tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to attach output: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDetachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status = invocation_context->DetachInput(graph_input_index,
                                                    tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to detach input: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDetachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status = invocation_context->DetachOutput(graph_output_index,
                                                     tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to detach output: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtInvoke(LiteRtDispatchInvocationContext invocation_context) {
  if (auto status = invocation_context->Invoke(); !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to invoke context: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  if (LiteRtCompareApiVersion(api_version, kApiVersion) > 0) {
    LITERT_LOG(LITERT_ERROR,
               "LiteRT API version too new for dispatch runtime. Caller "
               "version %d.%d.%d "
               "requires runtime version <= %d.%d.%d.",
               api_version.major, api_version.minor, api_version.patch,
               kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
    return kLiteRtStatusErrorUnsupportedRuntimeVersion;
  }

  // Log Neuron SDK version for diagnostic purposes.
  if (static_neuron_adapter != nullptr) {
    const auto& version = static_neuron_adapter->RuntimeVersion();
    LITERT_LOG(LITERT_INFO,
               "Runtime compatibility check: Neuron SDK version %u.%u.%u",
               version.major, version.minor, version.patch);
  }

  return kLiteRtStatusOk;
}

}  // namespace mediatek
}  // namespace litert

// /////////////////////////////////////////////////////////////////////////////

namespace {

static const LiteRtDispatchInterface_V1 TheInterface = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtDispatchInterface_V1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .initialize = litert::mediatek::LiteRtInitialize,
    .get_vendor_id = litert::mediatek::LiteRtGetVendorId,
    .get_build_id = litert::mediatek::LiteRtGetBuildId,
    .get_capabilities = litert::mediatek::LiteRtGetCapabilities,
    .device_context_create = litert::mediatek::LiteRtDeviceContextCreate,
    .device_context_destroy = litert::mediatek::LiteRtDeviceContextDestroy,
    .get_input_requirements = litert::mediatek::LiteRtGetInputRequirements,
    .get_output_requirements = litert::mediatek::LiteRtGetOutputRequirements,
    .register_tensor_buffer = litert::mediatek::LiteRtRegisterTensorBuffer,
    .unregister_tensor_buffer = litert::mediatek::LiteRtUnregisterTensorBuffer,
    .invocation_context_create =
        litert::mediatek::LiteRtInvocationContextCreate,
    .invocation_context_destroy =
        litert::mediatek::LiteRtInvocationContextDestroy,
    .invocation_context_set_scheduling_info =
        litert::mediatek::LiteRtInvocationContextSetSchedulingInfo,
    .attach_input = litert::mediatek::LiteRtAttachInput,
    .attach_output = litert::mediatek::LiteRtAttachOutput,
    .detach_input = litert::mediatek::LiteRtDetachInput,
    .detach_output = litert::mediatek::LiteRtDetachOutput,
    .invoke = litert::mediatek::LiteRtInvoke,
    .start_metrics_collection = nullptr,
    .stop_metrics_collection = nullptr,
    .get_num_metrics = nullptr,
    .get_metric = nullptr,
    .destroy_metrics = nullptr,
    .check_runtime_compatibility = litert::mediatek::CheckRuntimeCompatibility,
    .invocation_context_set_options =
        litert::mediatek::LiteRtInvocationContextSetOptions,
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
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
