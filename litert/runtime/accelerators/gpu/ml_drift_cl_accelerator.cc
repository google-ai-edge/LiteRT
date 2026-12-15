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

#include <memory>
#include <utility>

#include "litert/c/internal/litert_accelerator_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/options.h"
#include "litert/runtime/accelerators/gpu/ml_drift_delegate_create.h"
#include "ml_drift_delegate/delegate/buffer_handler_opencl.h"
#if defined(LITERT_USE_STATIC_LINKED_GPU_ACCELERATOR)
#include "litert/runtime/accelerators/gpu_static_registry.h"
#endif  // defined(LITERT_USE_STATIC_LINKED_GPU_ACCELERATOR)
#include "ml_drift_delegate/delegate/delegate_opencl.h"
#include "ml_drift_delegate/delegate/delegate_types.h"
#include "tflite/c/c_api_types.h"

// Accelerator implementation for the LiteRT GPU OpenCL accelerator.
class GpuOpenClAccelerator {
 public:
  static std::unique_ptr<GpuOpenClAccelerator> Create() {
    auto accelerator = std::make_unique<GpuOpenClAccelerator>();
    accelerator->hardware_support_ = kLiteRtHwAcceleratorGpu;
    return accelerator;
  }

  static void Destroy(void* accelerator) {
    delete reinterpret_cast<GpuOpenClAccelerator*>(accelerator);
  }

  static LiteRtStatus GetName(LiteRtAcceleratorConst accelerator,
                              const char** name) {
    static const char* lrt_name = "GPU OpenCL";
    *name = lrt_name;
    return kLiteRtStatusOk;
  }

  static LiteRtStatus GetVersion(LiteRtAcceleratorConst accelerator,
                                 LiteRtApiVersion* version) {
    static constexpr LiteRtApiVersion lrt_version = {
        /*major=*/1,
        /*minor=*/0,
        /*patch=*/0,
    };
    *version = lrt_version;
    return kLiteRtStatusOk;
  }

  static LiteRtStatus GetHardwareSupport(
      LiteRtAcceleratorConst accelerator,
      LiteRtHwAcceleratorSet* supported_hardware) {
    return litert::ml_drift::GetHardwareSupport(accelerator,
                                                supported_hardware);
  }

  static LiteRtStatus IsTfLiteDelegateResponsibleForJitCompilation(
      LiteRtAcceleratorConst accelerator, bool* does_jit_compilation) {
    LITERT_RETURN_IF_ERROR(does_jit_compilation,
                           litert::ErrorStatusBuilder::InvalidArgument())
        << "`does_jit_compilation` pointer is null.";
    *does_jit_compilation = true;
    return kLiteRtStatusOk;
  }

  static LiteRtStatus CreateDelegate(LiteRtRuntimeContext* runtime_context,
                                     LiteRtEnvironment env,
                                     LiteRtAcceleratorConst accelerator,
                                     LiteRtOptions options,
                                     LiteRtDelegateWrapper* delegate_wrapper) {
    litert::TfLiteDelegatePtr delegate_ptr{nullptr, nullptr};
    auto delegate_options =
        litert::ml_drift::MlDriftClDelegateDefaultOptionsPtr();
    if (delegate_options && options) {
      delegate_options->weight_loader =
          reinterpret_cast<LiteRtOptionsT*>(options)->weight_loader;
    }
    if (delegate_options->weight_loader != nullptr) {
      delegate_options->enable_constant_tensors_sharing = true;
    }
    LITERT_RETURN_IF_ERROR(litert::ml_drift::CreateDelegate(
        runtime_context, env, accelerator,
        litert::ml_drift::GetGpuOptionsPayload(runtime_context, options),
        std::move(delegate_options), litert::ml_drift::CreateMlDriftClDelegate,
        delegate_ptr));
    auto deleter = delegate_ptr.get_deleter();
    runtime_context->wrap_delegate(
        reinterpret_cast<TfLiteOpaqueDelegate*>(delegate_ptr.release()),
        reinterpret_cast<void (*)(TfLiteOpaqueDelegate*)>(deleter),
        delegate_wrapper);
    return kLiteRtStatusOk;
  }

 private:
  LiteRtHwAcceleratorSet hardware_support_;
};

// Discovery C object for the GPU OpenCL accelerator by LiteRT.
// This object is used by the LiteRT environment constructor and the
// object name is looked up by dlsym().
extern "C" const LiteRtAcceleratorDef LiteRtAcceleratorImpl = {
    .abi_header = {
        .struct_size = sizeof(LiteRtAcceleratorDefV1),
        .major_version = 1,
        .minor_version = 1,
        .reserved = 0,
    },
    .get_name = GpuOpenClAccelerator::GetName,
    .get_version = GpuOpenClAccelerator::GetVersion,
    .get_hardware_support = GpuOpenClAccelerator::GetHardwareSupport,
    .is_tflite_delegate_responsible_for_jit_compilation =
        GpuOpenClAccelerator::IsTfLiteDelegateResponsibleForJitCompilation,
    .create_delegate = GpuOpenClAccelerator::CreateDelegate,
    .start_metrics_collection = litert::ml_drift::StartMetricsCollection,
    .stop_metrics_collection = litert::ml_drift::StopMetricsCollection,
    .buffer_handlers = {
        .abi_header = {
            .struct_size = sizeof(LiteRtAcceleratorDefV1::buffer_handlers),
            .major_version = 1,
            .minor_version = 1,
            .reserved = 0,
        },
        .create_func = LiteRtCreateOpenClMemory,
        .destroy_func = LiteRtDestroyOpenClMemory,
        .lock_func = LiteRtLockOpenClMemory,
        .unlock_func = LiteRtUnlockOpenClMemory,
        .clear_func = LiteRtClearOpenClMemory,
        .import_func = LiteRtImportOpenClMemory,
        .device_tag = kLiteRtEnvOptionTagOpenClContext,
        .queue_tag = kLiteRtEnvOptionTagOpenClCommandQueue,
        .num_supported_buffer_types = 7,
        .supported_buffer_types = {
            kLiteRtTensorBufferTypeOpenClBuffer,
            kLiteRtTensorBufferTypeOpenClBufferFp16,
            kLiteRtTensorBufferTypeOpenClTexture,
            kLiteRtTensorBufferTypeOpenClTextureFp16,
            kLiteRtTensorBufferTypeOpenClBufferPacked,
            kLiteRtTensorBufferTypeOpenClImageBuffer,
            kLiteRtTensorBufferTypeOpenClImageBufferFp16,
        },
        .copy_func = LiteRtCopyOpenClMemory,
    },
};

#if defined(LITERT_USE_STATIC_LINKED_GPU_ACCELERATOR)

namespace {

class StaticGpuAcceleratorInitializer {
 public:
  StaticGpuAcceleratorInitializer() {
    LiteRtStaticLinkedAcceleratorGpuDef = &LiteRtAcceleratorImpl;
  }
};

// TODO: b/440648257 - Prevent multiple initializations of the GPU accelerator.
StaticGpuAcceleratorInitializer g_initializer;

}  // namespace

#endif  // defined(LITERT_USE_STATIC_LINKED_GPU_ACCELERATOR)
