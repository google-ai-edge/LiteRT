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

#include "litert/runtime/dispatch/dispatch_kernel_facade.h"

#include <memory>
#include <string>
#include <utility>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/runtime/dispatch/dispatch_delegate_kernel.h"
#include "litert/runtime/dispatch/dispatch_kernel_interface.h"
#include "litert/runtime/dispatch/shared_kernel_resources.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"

// copybara:uncomment_begin(internal)
// #ifndef BUILD_FOR_3P
// #include "litert/runtime/dispatch/fabric/fabric_kernel.h"
// #endif  // !BUILD_FOR_3P
// copybara:uncomment_end

namespace litert::internal {

namespace {

std::unique_ptr<DispatchKernelInterface> CreateKernel(
    std::string graph_name, LiteRtEnvironmentOptions environment_options,
    LiteRtOptions options, LiteRtDispatchDeviceContext device_context,
    [[maybe_unused]] const std::shared_ptr<DispatchKernelResources>&
        kernel_resources,
    [[maybe_unused]] TfLiteOpaqueContext* context,
    [[maybe_unused]] const TfLiteOpaqueDelegateParams* params) {
  // copybara:uncomment_begin(internal)
// #ifndef BUILD_FOR_3P
  // if (IsFabricBytecode(context, params, options)) {
    // LITERT_LOG(LITERT_INFO,
               // "Fabric bytecode detected, attempting to instantiate fabric "
               // "dispatch kernel.");
    // auto res =
        // fabric::FabricKernel::Create(std::move(graph_name), environment_options,
                                     // options, device_context, kernel_resources);
    // if (res) {
      // return std::unique_ptr<DispatchKernelInterface>(res->release());
    // }
    // LITERT_LOG(LITERT_ERROR, "%s", res.Error().Message().c_str());
    // return nullptr;
  // }
  // // Fallback to standard dispatch delegate kernel if not instantiated.
// #endif  // !BUILD_FOR_3P
  // copybara:uncomment_end
  auto kernel_res = DispatchDelegateKernel::Create(
      std::move(graph_name), environment_options, options, device_context);
  if (kernel_res) {
    return std::unique_ptr<DispatchKernelInterface>(kernel_res->release());
  }

  LITERT_LOG(LITERT_ERROR, "%s", kernel_res.Error().Message().c_str());
  return nullptr;
}

}  // namespace

TfLiteStatus DispatchKernelFacade::Init(
    TfLiteOpaqueContext* context, const TfLiteOpaqueDelegateParams* params) {
  kernel_ = CreateKernel(graph_name_, environment_options_, options_,
                         device_context_, kernel_resources_, context, params);
  if (!kernel_) {
    return kTfLiteError;
  }

  return kernel_->Init(context, params);
}

}  // namespace litert::internal
