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
//
// Copyright (C) 2026 Samsung Electronics Co. LTD.
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <optional>
#include <string>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/samsung/dispatch/enn_manager.h"
#include "litert/vendors/samsung/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/samsung/dispatch/litert_dispatch_invocation_context.h"

namespace {

static std::unique_ptr<::litert::samsung::EnnManager> static_enn_manager;

char BuildId[256];

}  // namespace

// Initialize the Dispatch API runtime.
//
// This function should be called before calling any other Dispatch API
// functions.
LiteRtStatus LiteRtSamsungInitialize(
    const LiteRtRuntimeContext* runtime_context, LiteRtEnvironment environment,
    LiteRtOptions options) {
  LiteRtEnvironmentOptions environment_options;
  if (runtime_context->get_environment_options(environment, &environment_options) ==
      kLiteRtStatusOk) {
    LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                       environment_options);
  }
  const char* dispatch_lib_dir = nullptr;
  if (environment_options) {
    LiteRtAny dispatch_lib_dir_any;
    auto status = runtime_context->get_environment_options_value(
        environment_options, kLiteRtEnvOptionTagDispatchLibraryDir,
        &dispatch_lib_dir_any);
    if (status == kLiteRtStatusOk && dispatch_lib_dir_any.str_value) {
      dispatch_lib_dir = dispatch_lib_dir_any.str_value;
    }
  }

  std::optional<std::string> shared_library_dir_opt =
      dispatch_lib_dir != nullptr
          ? std::make_optional(std::string(dispatch_lib_dir))
          : std::nullopt;

  if (auto enn_manager = ::litert::samsung::EnnManager::Create(); enn_manager) {
    static_enn_manager.reset(enn_manager->release());
    SetGenAiPerfConfigFromSoc(static_enn_manager->Api());
  } else {
    LITERT_LOG(LITERT_INFO, "Failed to initialize: %s",
               enn_manager.Error().Message().c_str());
    return enn_manager.Error().Status();
  }

  snprintf(BuildId, sizeof(BuildId),
           "Samsung Dispatch API version %d.%d.%d, ENN API version %d.%d.%d",
           LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
           LITERT_API_VERSION_PATCH, 0, 1, 0);
  BuildId[sizeof(BuildId) - 1] = 0;

  return kLiteRtStatusOk;
}

// Return the version of the Dispatch API runtime.
LiteRtStatus LiteRtSamsungGetApiVersion(LiteRtApiVersion* api_version) {
  return kLiteRtStatusErrorUnsupported;
}

// Return the vendor id, the Samsung Dispatch runtime.
LiteRtStatus LiteRtSamsungGetVendorId(const char** vendor_id) {
  *vendor_id = "Samsung";
  return kLiteRtStatusOk;
}

// Return the build ID of the Dispatch API runtime.
LiteRtStatus LiteRtSamsungGetBuildId(const char** build_id) {
  *build_id = BuildId;
  return kLiteRtStatusOk;
}

// Return the capabilities supported by Samsung dispatch API runtime.
// Only Support basic now.
LiteRtStatus LiteRtSamsungGetCapabilities(int* capabilities) {
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungDeviceContextCreate(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    LiteRtDispatchDeviceContext* device_context) {
  if (auto context =
          LiteRtDispatchDeviceContextT::Create(runtime_context, static_enn_manager.get());
      context) {
    *device_context = context->release();
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to create device context: %s",
               context.Error().Message().c_str());
    return context.Error().Status();
  }
}

LiteRtStatus LiteRtSamsungDeviceContextDestroy(
    LiteRtDispatchDeviceContext device_context) {
  delete device_context;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungGetInputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int input_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (auto requirements =
          invocation_context->GetInputRequirements(input_index, *tensor_type);
      requirements) {
    *tensor_buffer_requirements = *requirements;
    return kLiteRtStatusOk;
  } else {
    return requirements.Error().Status();
  }
}

LiteRtStatus LiteRtSamsungGetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (auto requirements =
          invocation_context->GetOutputRequirements(output_index, *tensor_type);
      requirements) {
    *tensor_buffer_requirements = *requirements;
    return kLiteRtStatusOk;
  } else {
    return requirements.Error().Status();
  }
}

// Registers a buffer with the given device context.
LiteRtStatus LiteRtSamsungRegisterTensorBuffer(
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

LiteRtStatus LiteRtSamsungUnregisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status =
          device_context->UnregisterTensorBuffer(tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to unregister tensor buffer %ll",
               tensor_buffer_handle);
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

// Create an invocation context to run a given function from a given
// executable. Parameter `function_name` is required if the provided executable
// includes multiple functions.
LiteRtStatus LiteRtSamsungInvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  auto context = LiteRtDispatchInvocationContextT::Create(
      static_enn_manager.get(), device_context, exec_type, exec_bytecode_buffer,
      function_name, num_inputs, num_outputs);

  if (!context) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to create context from context binary: %s for function "
               "%s, base address: %p, size: %zu",
               context.Error().Message().c_str(), function_name,
               exec_bytecode_buffer->base_addr, exec_bytecode_buffer->size);
    return context.Error().Status();
  }
  *invocation_context = context->release();

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungInvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  delete invocation_context;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungAttachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status = invocation_context->AttachInput(graph_input_index,
                                                    tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to attach input buffer: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungAttachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (auto status = invocation_context->AttachOutput(graph_output_index,
                                                     tensor_buffer_handle);
      !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to attach output buffer: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungDetachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_RETURN_IF_ERROR(
      invocation_context->DetachInput(graph_input_index, tensor_buffer_handle));
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungDetachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_RETURN_IF_ERROR(invocation_context->DetachOutput(
      graph_output_index, tensor_buffer_handle));
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungInvoke(
    LiteRtDispatchInvocationContext invocation_context) {
  if (auto status = invocation_context->Invoke(); !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to execute invocation context: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

// The Samsung dispatch does not report HW metrics yet. Hand out an empty (but
// non-null) metrics object so the runtime's start/stop/get/destroy sequence
// completes quietly instead of logging "<function> not found" errors.
class LiteRtDispatchMetricsT {};

namespace {
LiteRtDispatchMetricsT kEmptyMetrics;
}  // namespace

LiteRtStatus LiteRtSamsungStartMetricsCollection(
    LiteRtDispatchInvocationContext invocation_context, int detail_level) {
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungStopMetricsCollection(
    LiteRtDispatchInvocationContext invocation_context,
    LiteRtDispatchMetrics* metrics) {
  if (metrics == nullptr) return kLiteRtStatusErrorInvalidArgument;
  *metrics = &kEmptyMetrics;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungGetNumMetrics(LiteRtDispatchMetrics metrics,
                                        int* num_metrics) {
  if (num_metrics == nullptr) return kLiteRtStatusErrorInvalidArgument;
  *num_metrics = 0;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtSamsungGetMetric(LiteRtDispatchMetrics metrics,
                                    int metric_index, LiteRtMetric* metric) {
  return kLiteRtStatusErrorNotFound;  // GetNumMetrics() always reports 0.
}

LiteRtStatus LiteRtSamsungDestroyMetrics(LiteRtDispatchMetrics metrics) {
  return kLiteRtStatusOk;  // kEmptyMetrics is static; nothing to free.
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  return kLiteRtStatusOk;
}

namespace {

static const LiteRtDispatchInterface_V1 TheInterface = {
    /*.abi_header=*/{
        .struct_size = sizeof(LiteRtDispatchInterface_V1),
        .major_version = 1,
        .minor_version = 0,
        .reserved = 0,
    },
    /*.initialize=*/LiteRtSamsungInitialize,
    /*.get_vendor_id=*/LiteRtSamsungGetVendorId,
    /*.get_build_id=*/LiteRtSamsungGetBuildId,
    /*.get_capabilities=*/LiteRtSamsungGetCapabilities,
    /*.device_context_create=*/LiteRtSamsungDeviceContextCreate,
    /*.device_context_destroy=*/LiteRtSamsungDeviceContextDestroy,
    /*.get_input_requirements=*/LiteRtSamsungGetInputRequirements,
    /*.get_output_requirements=*/LiteRtSamsungGetOutputRequirements,
    /*.register_tensor_buffer=*/LiteRtSamsungRegisterTensorBuffer,
    /*.unregister_tensor_buffer=*/LiteRtSamsungUnregisterTensorBuffer,
    /*.invocation_context_create=*/LiteRtSamsungInvocationContextCreate,
    /*.invocation_context_destroy=*/LiteRtSamsungInvocationContextDestroy,
    /*.invocation_context_set_scheduling_info=*/nullptr,
    /*.attach_input=*/LiteRtSamsungAttachInput,
    /*.attach_output=*/LiteRtSamsungAttachOutput,
    /*.detach_input=*/LiteRtSamsungDetachInput,
    /*.detach_output=*/LiteRtSamsungDetachOutput,
    /*.invoke=*/LiteRtSamsungInvoke,
    /*.start_metrics_collection=*/LiteRtSamsungStartMetricsCollection,
    /*.stop_metrics_collection=*/LiteRtSamsungStopMetricsCollection,
    /*.get_num_metrics=*/LiteRtSamsungGetNumMetrics,
    /*.get_metric=*/LiteRtSamsungGetMetric,
    /*.destroy_metrics=*/LiteRtSamsungDestroyMetrics,
    /*.check_runtime_compatibility=*/CheckRuntimeCompatibility,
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
