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

#if defined(__ANDROID__)
#include <malloc.h>

extern "C" int mallopt(int param, int value) __attribute__((weak));
#endif

#include <cstdio>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <optional>
#include <string>
#include <utility>

#include "QnnCommon.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/options/litert_qualcomm_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/qualcomm/common.h"
#include "litert/vendors/qualcomm/core/backends/backend_factory.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/qualcomm/dispatch/litert_dispatch_invocation_context.h"
#include "litert/vendors/qualcomm/qnn_manager.h"

namespace {

using ::litert::qnn::QnnManager;

void PurgeNativeHeap() {
#if defined(__ANDROID__)
  // Check runtime Android API availability so builds with default NDK minSdk
  // (__ANDROID_API__ == 24) still purge Scudo arenas on Android 28+ devices.
#ifndef M_PURGE
#define M_PURGE (-101)
#endif
#ifndef M_PURGE_ALL
#define M_PURGE_ALL (-104)
#endif
  if (__builtin_available(android 34, *)) {
    if (mallopt(M_PURGE_ALL, 0) == 0) {
      mallopt(M_PURGE, 0);
    }
  } else if (__builtin_available(android 28, *)) {
    mallopt(M_PURGE, 0);
  }
#endif
}

std::unique_ptr<QnnManager>& QnnManagerStorage() {
  static absl::NoDestructor<std::unique_ptr<QnnManager>> storage;
  return *storage;
}

QnnManager& Qnn() { return *QnnManagerStorage(); }

std::unique_ptr<::qnn::QnnBackend>& QnnBackendStorage() {
  static absl::NoDestructor<std::unique_ptr<::qnn::QnnBackend>> storage;
  return *storage;
}

::qnn::QnnBackend& QnnBackend() { return *QnnBackendStorage(); }

std::mutex& InitMutex() {  // NOLINT(build/c++11)
  static absl::NoDestructor<std::mutex> mutex;  // NOLINT(build/c++11)
  return *mutex;
}

LiteRtEnvironmentOptions TheEnvironmentOptions = nullptr;

char BuildId[256];

// /////////////////////////////////////////////////////////////////////////////
// Basic Execution API
// /////////////////////////////////////////////////////////////////////////////

litert::Expected<litert::qualcomm::QualcommOptions> ParseQualcommOptions(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options) {
  if (!options) {
    return litert::Error(kLiteRtStatusErrorNotFound, "Null Qualcomm options");
  }
  litert::internal::OptionsWrapper internal_options(
      litert::internal::ContextWrapper(runtime_context), options);
  auto opaque_options_result = internal_options.GetOpaqueOptions();
  if (!opaque_options_result) {
    return litert::Error(opaque_options_result.Error().Status(),
                         opaque_options_result.Error().Message());
  }
  auto payload_data_result = opaque_options_result->FindOpaqueOptions(
      LrtQualcommOptionsGetIdentifier());
  if (!payload_data_result || payload_data_result.Value() == nullptr) {
    return litert::Error(kLiteRtStatusErrorNotFound,
                         "Failed to find Qualcomm options in LiteRtOptions");
  }
  LrtQualcommOptions options_handle = nullptr;
  if (LrtCreateQualcommOptionsFromToml(
          reinterpret_cast<const char*>(payload_data_result.Value()),
          &options_handle) != kLiteRtStatusOk) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Failed to parse Qualcomm options from TOML payload");
  }
  return litert::qualcomm::QualcommOptions(options_handle);
}

litert::qnn::RuntimePerformanceOptions ExtractRuntimePerformanceOptions(
    litert::qualcomm::QualcommOptions& qualcomm_options) {
  litert::qnn::RuntimePerformanceOptions perf_options;
  perf_options.htp_performance_mode = static_cast<::qnn::HtpPerformanceMode>(
      qualcomm_options.GetHtpPerformanceMode());
  perf_options.htp_perf_ctrl_mode = static_cast<::qnn::HtpPerfCtrlMode>(
      qualcomm_options.GetHtpPerfCtrlMode());
  perf_options.dsp_performance_mode = static_cast<::qnn::DspPerformanceMode>(
      qualcomm_options.GetDspPerformanceMode());
  perf_options.dsp_perf_ctrl_mode = static_cast<::qnn::DspPerfCtrlMode>(
      qualcomm_options.GetDspPerfCtrlMode());
  return perf_options;
}

bool HasActiveBackendPerfChange(
    ::qnn::BackendType backend_type,
    const litert::qnn::RuntimePerformanceOptions& before,
    const litert::qnn::RuntimePerformanceOptions& after) {
  switch (backend_type) {
    case ::qnn::BackendType::kHtpBackend:
      return before.htp_performance_mode != after.htp_performance_mode ||
             before.htp_perf_ctrl_mode != after.htp_perf_ctrl_mode;
    case ::qnn::BackendType::kDspBackend:
      return before.dsp_performance_mode != after.dsp_performance_mode ||
             before.dsp_perf_ctrl_mode != after.dsp_perf_ctrl_mode;
    default:
      return false;
  }
}

LiteRtStatus Initialize(const LiteRtRuntimeContext* runtime_context,
                        LiteRtEnvironment environment, LiteRtOptions options) {
  std::lock_guard<std::mutex> lock(InitMutex());  // NOLINT(build/c++11)
  auto qnn_opts = ParseQualcommOptions(runtime_context, options);

  if (QnnManagerStorage() != nullptr && QnnBackendStorage() != nullptr) {
    // Keep the process-wide QnnManager/QnnBackend alive for existing callers,
    // but apply upgraded Qualcomm runtime performance options (such as
    // HtpPerformanceMode::kBurst) when a later caller supplies explicit
    // options. Callers passing lower-tier or default options do not downgrade
    // an active higher-tier mode.
    if (qnn_opts) {
      const litert::qnn::RuntimePerformanceOptions current_perf_options =
          Qnn().GetRuntimePerformanceOptions();
      const litert::qnn::RuntimePerformanceOptions requested_perf_options =
          ExtractRuntimePerformanceOptions(qnn_opts.Value());
      const litert::qnn::RuntimePerformanceOptions merged_perf_options =
          litert::qnn::MergeRuntimePerformanceOptions(current_perf_options,
                                                      requested_perf_options);
      if (!HasActiveBackendPerfChange(Qnn().GetOptions().GetBackendType(),
                                      current_perf_options,
                                      merged_perf_options)) {
        return kLiteRtStatusOk;
      }

      ::qnn::Options updated_options;
      litert::qnn::ApplyRuntimePerformanceOptions(merged_perf_options,
                                                  updated_options);
      if (QnnBackend().SetPerformanceMode(updated_options)) {
        Qnn().SetRuntimePerformanceOptions(merged_perf_options);
      } else {
        LITERT_LOG(LITERT_WARNING,
                   "Failed to update QNN performance mode on re-init.");
      }
    }
    return kLiteRtStatusOk;
  }

  LiteRtEnvironmentOptions environment_options = nullptr;
  if (runtime_context->get_environment_options(
          environment, &environment_options) == kLiteRtStatusOk) {
    LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                       environment_options);
  }
  TheEnvironmentOptions = environment_options;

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

  // TODO(Alen): initialize qnn_options from LiteRtOptions
  ::qnn::Options qnn_options;
  if (qnn_opts) {
    InitQnnOptions(qnn_options, qnn_opts.Value());
  } else {
    LITERT_LOG(LITERT_ERROR,
               "Failed to parse qnn options, using default settings. %s",
               qnn_opts.Error().Message().c_str());
  }
#if defined(_WIN32)
  // Graph I/O defaults to kMemHandle, which makes GetTensorBufferRequirements()
  // advertise FastRPC and DMA-BUF tensor buffers. Both are Android
  // shared-memory types that do not exist on Windows, so buffer allocation
  // fails with "FastRPC buffer is not supported". Plain host memory is the only
  // option here.
  qnn_options.SetGraphIOTensorMemType(::qnn::GraphIOTensorMemType::kRaw);
#endif  // defined(_WIN32)

  if (auto qnn_manager = QnnManager::Create(
          /*options=*/qnn_options,
          /*shared_library_dir=*/shared_library_dir_opt);
      !qnn_manager) {
    LITERT_LOG(LITERT_ERROR, "%s", qnn_manager.Error().Message().c_str());
    return qnn_manager.Error().Status();
  } else {
    auto qnn_backend = ::qnn::CreateBackend((*qnn_manager)->Api(), qnn_options,
                                            std::nullopt, false);
    if (!qnn_backend) {
      LITERT_LOG(LITERT_ERROR, "Failed to initialize QNN backend");
      return kLiteRtStatusErrorRuntimeFailure;
    }

    std::swap(QnnManagerStorage(), *qnn_manager);
    std::swap(QnnBackendStorage(), qnn_backend);
  }

  Qnn_ApiVersion_t qnn_api_version;
  if (auto status = Qnn().Api()->backendGetApiVersion(&qnn_api_version);
      status != QNN_SUCCESS) {
    LITERT_LOG(LITERT_ERROR, "Failed to get QNN API version: %d", status);
    return kLiteRtStatusErrorRuntimeFailure;
  }

  const char* build_id;
  if (auto status = Qnn().Api()->backendGetBuildId(&build_id);
      status != QNN_SUCCESS) {
    LITERT_LOG(LITERT_ERROR, "Failed to get QNN build ID: %d", status);
    return kLiteRtStatusErrorRuntimeFailure;
  }

  snprintf(BuildId, sizeof(BuildId),
           "Qualcomm Dispatch API version %d.%d.%d, QNN API version %d.%d.%d, "
           "build id: %s",
           LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
           LITERT_API_VERSION_PATCH, qnn_api_version.coreApiVersion.major,
           qnn_api_version.coreApiVersion.minor,
           qnn_api_version.coreApiVersion.patch, build_id);
  BuildId[sizeof(BuildId) - 1] = 0;

  return kLiteRtStatusOk;
}

LiteRtStatus GetVendorId(const char** vendor_id) {
  *vendor_id = "Qualcomm";
  return kLiteRtStatusOk;
}

LiteRtStatus GetBuildId(const char** build_id) {
  *build_id = BuildId;
  return kLiteRtStatusOk;
}

LiteRtStatus GetCapabilities(int* capabilities) {
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextCreate(const LiteRtRuntimeContext* runtime_context,
                                 LiteRtOptions options,
                                 LiteRtDispatchDeviceContext* device_context) {
  if (auto context = LiteRtDispatchDeviceContextT::Create(runtime_context,
                                                          Qnn(), QnnBackend());
      context) {
    *device_context = context->release();
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to create device context: %s",
               context.Error().Message().c_str());
    return context.Error().Status();
  }
}

LiteRtStatus DeviceContextDestroy(LiteRtDispatchDeviceContext device_context) {
  delete device_context;
  PurgeNativeHeap();
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextSetExpectedFunctions(
    LiteRtDispatchDeviceContext device_context,
    const char* const* function_names, int num_function_names) {
  if (!device_context || num_function_names < 0 ||
      (num_function_names > 0 && !function_names)) {
    LITERT_LOG(LITERT_ERROR,
               "Invalid argument in DeviceContextSetExpectedFunctions");
    return kLiteRtStatusErrorInvalidArgument;
  }
  absl::flat_hash_set<std::string> expected_functions;
  for (int i = 0; i < num_function_names; ++i) {
    if (function_names[i] != nullptr) {
      expected_functions.emplace(function_names[i]);
    }
  }
  LITERT_LOG(LITERT_INFO, "Expected dispatch functions: %zu",
             expected_functions.size());
  if (auto status =
          device_context->SetExpectedFunctions(std::move(expected_functions));
      !status) {
    LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus GetInputRequirements(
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

LiteRtStatus GetOutputRequirements(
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

LiteRtStatus RegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context, LiteRtTensorBuffer buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle) {
  if (auto status = device_context->RegisterTensorBuffer(buffer); !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to register buffer: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  } else {
    *tensor_buffer_handle = *status;
    return kLiteRtStatusOk;
  }
}

LiteRtStatus UnregisterTensorBuffer(LiteRtDispatchDeviceContext device_context,
                                    LiteRtTensorBufferHandle handle) {
  if (auto status = device_context->UnregisterTensorBuffer(handle); !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to unregister buffer: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  } else {
    return kLiteRtStatusOk;
  }
}

LiteRtStatus InvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  auto context = LiteRtDispatchInvocationContextT::Create(
      Qnn(), QnnBackend(), *device_context, exec_type, exec_bytecode_buffer,
      function_name);
  PurgeNativeHeap();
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

LiteRtStatus InvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  delete invocation_context;
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextSetSchedulingInfo(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtSchedulingInfo* scheduling_info) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  invocation_context->SetSchedulingInfo(scheduling_info);
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextSetOptions(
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

LiteRtStatus AttachInput(LiteRtDispatchInvocationContext invocation_context,
                         int graph_input_index,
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

LiteRtStatus AttachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int graph_output_index,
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

LiteRtStatus DetachInput(LiteRtDispatchInvocationContext invocation_context,
                         int graph_input_index,
                         LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_RETURN_IF_ERROR(
      invocation_context->DetachInput(graph_input_index, tensor_buffer_handle));
  return kLiteRtStatusOk;
}

LiteRtStatus DetachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int graph_output_index,
                          LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_RETURN_IF_ERROR(invocation_context->DetachOutput(
      graph_output_index, tensor_buffer_handle));
  return kLiteRtStatusOk;
}

LiteRtStatus Invoke(LiteRtDispatchInvocationContext invocation_context) {
  if (auto status = invocation_context->Execute(); !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to execute invocation context: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  // Check LiteRt API version for backward compatibility.
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  if (LiteRtCompareApiVersion(api_version, kApiVersion) > 0) {
    LITERT_LOG(
        LITERT_ERROR,
        "Incompatible dispatch version. Found LiteRT API version %d.%d.%d, "
        "but version <= %d.%d.%d is required.",
        api_version.major, api_version.minor, api_version.patch,
        kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
    return kLiteRtStatusErrorUnsupportedCompilerVersion;
  } else if (LiteRtCompareApiVersion(api_version, kApiVersion) < 0) {
    LITERT_LOG(LITERT_WARNING,
               "LiteRT API version (%d.%d.%d) is older than the "
               "dispatch api version (%d.%d.%d). An update is recommended.",
               api_version.major, api_version.minor, api_version.patch,
               kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
  }
  return kLiteRtStatusOk;
}

// /////////////////////////////////////////////////////////////////////////////

const LiteRtDispatchInterface_V1 TheInterface = {
    /*.abi_header=*/{
        .struct_size = sizeof(LiteRtDispatchInterface_V1),
        .major_version = 1,
        .minor_version = 0,
        .reserved = 0,
    },
    /*.initialize=*/Initialize,
    /*.get_vendor_id=*/GetVendorId,
    /*.get_build_id=*/GetBuildId,
    /*.get_capabilities=*/GetCapabilities,
    /*.device_context_create=*/DeviceContextCreate,
    /*.device_context_destroy=*/DeviceContextDestroy,
    /*.get_input_requirements=*/GetInputRequirements,
    /*.get_output_requirements=*/GetOutputRequirements,
    /*.register_tensor_buffer=*/RegisterTensorBuffer,
    /*.unregister_tensor_buffer=*/UnregisterTensorBuffer,
    /*.invocation_context_create=*/InvocationContextCreate,
    /*.invocation_context_destroy=*/InvocationContextDestroy,
    /*.invocation_context_set_scheduling_info=*/
    InvocationContextSetSchedulingInfo,
    /*.attach_input=*/AttachInput,
    /*.attach_output=*/AttachOutput,
    /*.detach_input=*/DetachInput,
    /*.detach_output=*/DetachOutput,
    /*.invoke=*/Invoke,
    /*.start_metrics_collection=*/nullptr,
    /*.stop_metrics_collection=*/nullptr,
    /*.get_num_metrics=*/nullptr,
    /*.get_metric=*/nullptr,
    /*.destroy_metrics=*/nullptr,
    /*.check_runtime_compatibility=*/CheckRuntimeCompatibility,
    /*.invocation_context_set_options=*/InvocationContextSetOptions,
    /*.get_hooks=*/nullptr,
    /*.attach_edge_buffer=*/nullptr,
    /*.detach_edge_buffer=*/nullptr,
    /*.device_context_set_expected_functions=*/
    DeviceContextSetExpectedFunctions,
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
