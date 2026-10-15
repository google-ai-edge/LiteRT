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

#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>  // _get_osfhandle

#include <cstdint>
#endif  // defined(_WIN32)

#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_dispatch_delegate.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_profiler_types.h"
#include "litert/cc/internal/litert_dispatch_delegate.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/core/build_stamp.h"
#include "litert/core/options.h"
#include "litert/runtime/dispatch/dispatch_kernel_facade.h"
#include "litert/runtime/dispatch/dispatch_opaque_options.h"
#include "litert/runtime/dispatch/shared_kernel_resources.h"
#include "litert/runtime/external_litert_buffer_context.h"
#include "litert/runtime/metrics.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "tflite/c/c_api_opaque.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/delegates/utils/simple_opaque_delegate.h"

namespace {

using ::litert::Unexpected;

// A TFL Delegate that can recognize subgraphs that run on Dispatch API capable
// accelerators, e.g. TPU, DSP, ... It replaces such subgraphs and offloads
// their work through the Dispatch API.
class DispatchDelegate : public tflite::SimpleOpaqueDelegateInterface {
 public:
  ~DispatchDelegate() override {
    kernel_resources_.reset();
    if (device_context_) {
      (void)LiteRtDispatchDeviceContextDestroy(device_context_);
    }
  }

  static TfLiteOpaqueDelegate* Create(LiteRtEnvironment env,
                                      LiteRtOptions options) {
    LiteRtEnvironmentOptions environment_options;
    LiteRtGetEnvironmentOptions(env, &environment_options);
    std::unique_ptr<DispatchDelegate> managed_dispatch_delegate(
        new DispatchDelegate(env, environment_options, options));
    return tflite::TfLiteOpaqueDelegateFactory::CreateSimpleDelegate(
        std::move(managed_dispatch_delegate),
        kTfLiteDelegateFlagsAllowDynamicTensors);
  }

  bool IsNodeSupportedByDelegate(const TfLiteOperator* op,
                                 const TfLiteOpaqueNode* node,
                                 TfLiteOpaqueContext* context) const override;

  TfLiteStatus Initialize(TfLiteOpaqueContext* context) override;

  const char* Name() const override;

  std::unique_ptr<tflite::SimpleOpaqueDelegateKernelInterface>
  CreateDelegateKernelInterface() override;

  litert::Expected<void> StartMetricsCollection(int detail_level);

  litert::Expected<LiteRtMetricsT> StopMetricsCollection();

  LiteRtStatus GetHooks(LiteRtHook* hook, void** user_data);

 private:
  static constexpr absl::string_view kDelegateName = "DispatchDelegate";

  explicit DispatchDelegate(LiteRtEnvironment env,
                            LiteRtEnvironmentOptions environment_options,
                            LiteRtOptions options)
      : env_(env),
        environment_options_(environment_options),
        options_(options),
        kernel_resources_(
            std::make_shared<litert::internal::DispatchKernelResources>()) {
    LITERT_LOG(LITERT_INFO, "DispatchDelegate::DispatchDelegate");
  }

  litert::Expected<void> InitializeDispatchApi();

  LiteRtEnvironment env_;
  LiteRtEnvironmentOptions environment_options_;
  LiteRtOptions options_;
  bool has_dispatch_runtime_ = false;
  bool model_allocation_type_set_ = false;
  int dispatch_graph_name_id_ = 0;
  std::vector<litert::internal::DispatchKernelFacade*> kernels_;
  LiteRtDispatchDeviceContext device_context_ = nullptr;
  // We use std::shared_ptr to manage DispatchKernelResources because TFLite
  // destroys the delegate object while individual kernels
  // remain active. Using shared ownership ensures that resources stay alive
  // until all kernels are destroyed.
  std::shared_ptr<litert::internal::DispatchKernelResources> kernel_resources_;
};

bool DispatchDelegate::IsNodeSupportedByDelegate(
    const TfLiteOperator* op, const TfLiteOpaqueNode* node,
    TfLiteOpaqueContext* context) const {
  const char* custom_name = TfLiteOperatorGetCustomName(op);
  return custom_name &&
         absl::StrContains(custom_name,
                           ::litert::internal::kLiteRtDispatchOpCustomName);
}

TfLiteStatus DispatchDelegate::Initialize(TfLiteOpaqueContext* context) {
  LITERT_LOG(LITERT_INFO, "DispatchDelegate::Initialize %s",
             TfLiteOpaqueContextGetName(context));
  if (auto status = InitializeDispatchApi(); !status) {
    LITERT_LOG(LITERT_ERROR, "Failed to initialize Dispatch API: %s",
               status.Error().Message().c_str());
    has_dispatch_runtime_ = false;
  } else {
    has_dispatch_runtime_ = true;
    if (!model_allocation_type_set_) {
      if (auto buffer_context =
              LiteRtExternalLiteRtBufferContextT::GetInstance(context)) {
        const LiteRtModelAllocationType allocation_type =
            (*buffer_context)->GetModelAllocationType();
        if (auto status = LiteRtDispatchDeviceContextSetModelAllocationType(
                device_context_, allocation_type);
            status != kLiteRtStatusOk) {
          LITERT_LOG(LITERT_WARNING,
                     "Failed to set model allocation type on Dispatch API: %d",
                     status);
        }
      }
      model_allocation_type_set_ = true;
    }
  }
  return kTfLiteOk;
}

const char* DispatchDelegate::Name() const { return kDelegateName.data(); }

std::unique_ptr<tflite::SimpleOpaqueDelegateKernelInterface>
DispatchDelegate::CreateDelegateKernelInterface() {
  if (!has_dispatch_runtime_) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to create a dispatch delegate kernel: No usable "
               "Dispatch runtime found");
    return nullptr;
  }

  std::string dispatch_graph_name =
      absl::StrCat("DispatchGraph_", dispatch_graph_name_id_++);
  auto kernel = litert::internal::DispatchKernelFacade::Create(
      std::move(dispatch_graph_name), environment_options_, options_,
      device_context_, kernel_resources_);
  if (!kernel) {
    LITERT_LOG(LITERT_ERROR,
               "Failed to create a dispatch delegate kernel facade");
    return nullptr;
  }
  kernels_.push_back(kernel.get());
  return kernel;
}

litert::Expected<void> DispatchDelegate::StartMetricsCollection(
    int detail_level) {
  for (auto* kernel : kernels_) {
    LITERT_RETURN_IF_ERROR(kernel->StartMetricsCollection(detail_level));
  }
  return {};
}

litert::Expected<LiteRtMetricsT> DispatchDelegate::StopMetricsCollection() {
  // TODO: b/406154325 - Combine metrics of same type from different kernels.
  std::vector<LiteRtMetricsT::Metric> metrics;
  for (auto* kernel : kernels_) {
    LITERT_ASSIGN_OR_RETURN(auto kernel_metrics,
                            kernel->StopMetricsCollection());
    metrics.insert(metrics.end(),
                   std::make_move_iterator(kernel_metrics.metrics.begin()),
                   std::make_move_iterator(kernel_metrics.metrics.end()));
  }
  return LiteRtMetricsT{.metrics = std::move(metrics)};
}

LiteRtStatus DispatchDelegate::GetHooks(LiteRtHook* hook, void** user_data) {
  if (device_context_ == nullptr) {
    LITERT_LOG(LITERT_INFO, "Lazy initializing Dispatch API for GetHooks.");
    if (auto status = InitializeDispatchApi(); !status) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
  }
  return LiteRtDispatchGetHooks(device_context_, hook, user_data);
}

#if defined(_WIN32)
// Tells the Dispatch library which file backs the model, as an OS file HANDLE.
// The model's C runtime file descriptor is only valid in the modules that
// share this module's C runtime, so it can't be handed to a Dispatch DLL; the
// HANDLE can. Not file-backed models (no descriptor) are skipped.
litert::Expected<void> SetModelFile(
    LiteRtDispatchDeviceContext device_context,
    litert::internal::DispatchDelegateOptions& dispatch_options) {
  LITERT_ASSIGN_OR_RETURN(const int fd, dispatch_options.GetAllocBaseFd());
  if (fd < 0) return {};
  // The descriptor belongs to the model allocation created in this module, so
  // it is valid in this module's C runtime and _get_osfhandle may use it.
  const intptr_t handle = _get_osfhandle(fd);
  // -1: no handle; -2: a standard stream not attached to one.
  if (handle == -1 || handle == -2) return {};
  LITERT_ASSIGN_OR_RETURN(const size_t file_offset,
                          dispatch_options.GetAllocBaseFileOffset());
  LITERT_ASSIGN_OR_RETURN(const size_t size,
                          dispatch_options.GetAllocBaseSize());
  LiteRtDispatchModelFile model_file = {};
  model_file.abi_header.struct_size = sizeof(model_file);
  model_file.abi_header.major_version = 1;
  model_file.abi_header.minor_version = 0;
  model_file.os_file_handle = reinterpret_cast<void*>(handle);
  model_file.file_offset = file_offset;
  model_file.size = size;
  LITERT_RETURN_IF_ERROR(
      LiteRtDispatchDeviceContextSetModelFile(device_context, &model_file));
  return {};
}
#endif  // defined(_WIN32)

litert::Expected<void> DispatchDelegate::InitializeDispatchApi() {
  if (device_context_ != nullptr) {
    LITERT_LOG(LITERT_DEBUG, "Dispatch API is already initialized.");
    return {};
  }
  LITERT_RETURN_IF_ERROR(
      LiteRtDispatchInitialize(LrtGetRuntimeContext(), env_, options_));
  // Check if Library needed by dispatch api is compatible.
  LITERT_RETURN_IF_ERROR(LiteRtDispatchCheckRuntimeCompatibility(
      LiteRtApiVersion{LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
                       LITERT_API_VERSION_PATCH},
      environment_options_, options_));

  const char* vendor_id = nullptr;
  LITERT_RETURN_IF_ERROR(LiteRtDispatchGetVendorId(&vendor_id));
  LITERT_LOG(LITERT_DEBUG, "Dispatch API vendor ID: %s",
             vendor_id != nullptr ? vendor_id : "(null)");

  const char* build_id = nullptr;
  LITERT_RETURN_IF_ERROR(LiteRtDispatchGetBuildId(&build_id));
  LITERT_LOG(LITERT_DEBUG, "Dispatch API build ID: %s",
             build_id != nullptr ? build_id : "(null)");

  LiteRtApiVersion api_version = {};
  LITERT_RETURN_IF_ERROR(LiteRtDispatchGetApiVersion(&api_version));
  LITERT_LOG(LITERT_DEBUG, "Dispatch API version: %d.%d.%d", api_version.major,
             api_version.minor, api_version.patch);

  // Check if the negotiated Dispatch ABI major version matches the expected
  // major version.
  if (api_version.major != LITERT_DISPATCH_ABI_VERSION_MAJOR) {
    return Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Found Dispatch API with an unsupported ABI version: "
                     "expected major version ",
                     LITERT_DISPATCH_ABI_VERSION_MAJOR, ", got ",
                     api_version.major, ".", api_version.minor, ".",
                     api_version.patch));
  }

  int capabilities = 0;
  LITERT_RETURN_IF_ERROR(LiteRtDispatchGetCapabilities(&capabilities));
  LITERT_LOG(LITERT_DEBUG, "Dispatch API capabilities: %d", capabilities);

  if (!(capabilities & kLiteRtDispatchCapabilitiesBasic)) {
    return Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Dispatch API has insufficient capabilities: ",
                     capabilities));
  }

  LiteRtDispatchDeviceContext device_context = nullptr;
  LITERT_RETURN_IF_ERROR(LiteRtDispatchDeviceContextCreate(
      LrtGetRuntimeContext(), options_, &device_context));
  device_context_ = device_context;

  // Pass the model file (Windows) and, if CompiledModel selected a subset of
  // signatures, the functions that will be used. Both must happen before any
  // invocation context is created.
  if (options_) {
    auto opaque_options = litert::OpaqueOptions::WrapCObject(
        options_->options, litert::OwnHandle::kNo);
    if (auto dispatch_options = litert::FindOpaqueOptions<
            litert::internal::DispatchDelegateOptions>(opaque_options)) {
#if defined(_WIN32)
      // Optional: a Dispatch library that can't use the file falls back to
      // the model buffer, so a failure here is not fatal.
      if (auto status = SetModelFile(device_context_, *dispatch_options);
          !status) {
        LITERT_LOG(LITERT_WARNING,
                   "Failed to pass the model file to the Dispatch API: %s",
                   status.Error().Message().c_str());
      }
#endif  // defined(_WIN32)
      LITERT_ASSIGN_OR_RETURN(auto expected_functions,
                              dispatch_options->GetExpectedFunctionNames());
      if (!expected_functions.empty()) {
        std::vector<const char*> names;
        names.reserve(expected_functions.size());
        for (const auto& name : expected_functions) {
          names.push_back(name.c_str());
        }
        LITERT_RETURN_IF_ERROR(LiteRtDispatchDeviceContextSetExpectedFunctions(
            device_context_, names.data(), static_cast<int>(names.size())));
      }
    }
  }

  return {};
}

}  // namespace

TfLiteOpaqueDelegate* LiteRtCreateDispatchDelegate(LiteRtEnvironment env,
                                                   LiteRtOptions options) {
  return DispatchDelegate::Create(env, options);
}

void LiteRtDestroyDispatchDelegate(TfLiteOpaqueDelegate* delegate) {
  tflite::TfLiteOpaqueDelegateFactory::DeleteSimpleDelegate(delegate);
}

LiteRtStatus LiteRtDispatchDelegateStartMetricsCollection(
    TfLiteOpaqueDelegate* delegate, int detail_level) {
  if (!delegate) return kLiteRtStatusErrorInvalidArgument;
  auto* dispatch_delegate = reinterpret_cast<DispatchDelegate*>(
      TfLiteOpaqueDelegateGetData(delegate));
  LITERT_RETURN_IF_ERROR(
      dispatch_delegate->StartMetricsCollection(detail_level));
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchDelegateStopMetricsCollection(
    TfLiteOpaqueDelegate* delegate, LiteRtMetrics metrics) {
  if (!delegate) return kLiteRtStatusErrorInvalidArgument;
  auto* dispatch_delegate = reinterpret_cast<DispatchDelegate*>(
      TfLiteOpaqueDelegateGetData(delegate));
  LITERT_ASSIGN_OR_RETURN(auto liter_metrics,
                          dispatch_delegate->StopMetricsCollection());
  *metrics = std::move(liter_metrics);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchDelegateGetHooks(TfLiteOpaqueDelegate* delegate,
                                            LiteRtHook* hook,
                                            void** user_data) {
  if (!delegate) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* dispatch_delegate = reinterpret_cast<DispatchDelegate*>(
      TfLiteOpaqueDelegateGetData(delegate));
  return dispatch_delegate->GetHooks(hook, user_data);
}

namespace litert {

DispatchDelegatePtr CreateDispatchDelegatePtr(LiteRtEnvironment env,
                                              LiteRtOptions options) {
  return DispatchDelegatePtr(LiteRtCreateDispatchDelegate(env, options),
                             LiteRtDestroyDispatchDelegate);
}

}  // namespace litert
