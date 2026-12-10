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

#include "litert/runtime/accelerators/gpu/ml_drift_delegate_create.h"

#include <cstdint>
#include <memory>
#include <utility>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_metrics.h"
#include "litert/c/options/litert_gpu_options.h"
#include "litert/cc/litert_macros.h"
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/delegate_types.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/precision.h"
#include "tflite/c/c_api_opaque.h"

// Set in BUILD together with the ml_drift_compatibility dep (Android with GPU
// enabled). Builds without it (e.g. CMake) skip the check.
#if defined(LITERT_HAS_MLDRIFT_COMPATIBILITY_CHECK)
#include "litert/runtime/accelerator.h"
#include "litert/runtime/accelerators/gpu/compatibility/ml_drift_compatibility.h"
#endif  // defined(LITERT_HAS_MLDRIFT_COMPATIBILITY_CHECK)

namespace litert::ml_drift {
namespace {

MlDriftDelegatePrecision GetMlDriftPrecision(
    LiteRtDelegatePrecision precision) {
  switch (precision) {
    case kLiteRtDelegatePrecisionDefault:
      return kDefault;
    case kLiteRtDelegatePrecisionFp16:
      return kFp16;
    case kLiteRtDelegatePrecisionFp32:
      return kFp32;
    case kLiteRtDelegatePrecisionFp16WithFp32Accum:
      return kFp16;
  }
}

}  // namespace

LrtGpuOptions* GetGpuOptionsPayload(LiteRtRuntimeContext* runtime_context,
                                    LiteRtOptions options) {
  LiteRtOpaqueOptions opaque_options;
  auto status = runtime_context->get_opaque_options(options, &opaque_options);
  if (status != kLiteRtStatusOk) return nullptr;

  void* options_data = nullptr;
  auto found_status = runtime_context->find_opaque_options_data(
      opaque_options, LrtGetGpuOptionsIdentifier(), &options_data);
  if (found_status != kLiteRtStatusOk) {
    return nullptr;
  }

  LrtGpuOptions* gpu_options_payload = nullptr;
  if (LrtCreateGpuOptionsFromToml(reinterpret_cast<const char*>(options_data),
                                  &gpu_options_payload) != kLiteRtStatusOk) {
    LITERT_LOG(LITERT_ERROR, "Failed to parse GPU options TOML payload");
    return nullptr;
  }
  return gpu_options_payload;
}

LiteRtStatus CreateDelegate(
    LiteRtRuntimeContext* runtime_context, LiteRtEnvironment env,
    LiteRtAcceleratorConst accelerator, LrtGpuOptions* gpu_options_payload,
    std::unique_ptr<MlDriftDelegateOptions> gpu_delegate_options,
    DelegateCreator delegate_creator, TfLiteDelegatePtr& delegate) {
  if (delegate_creator == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  // Propagate the min logger severity from the environment to the delegate.
  LiteRtEnvironmentOptions env_options;
  auto env_options_status =
      runtime_context->get_environment_options(env, &env_options);
  if (env_options_status == kLiteRtStatusOk) {
    LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                       env_options);
  }

  if (gpu_delegate_options != nullptr && gpu_options_payload != nullptr) {
    LITERT_LOG(LITERT_VERBOSE, "User provided gpu options found.");

    LrtGetGpuOptionsConstantTensorsSharing(
        &gpu_delegate_options->enable_constant_tensors_sharing,
        gpu_options_payload);

    LrtGetGpuOptionsInfiniteFloatCapping(
        &gpu_delegate_options->enable_infinite_float_capping,
        gpu_options_payload);

    LrtGetGpuOptionsBenchmarkMode(&gpu_delegate_options->litert_benchmark_mode,
                                  gpu_options_payload);

    LrtGetGpuOptionsExternalTensorsMode(
        &gpu_delegate_options->litert_external_tensors_mode,
        gpu_options_payload);

    LrtGetGpuOptionsUseIrModel(&gpu_delegate_options->use_ir_model,
                               gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsAllowSrcQuantizedFcConvOps(
        &gpu_delegate_options->allow_src_quantized_fc_conv_ops,
        gpu_options_payload);

    LrtGetGpuAcceleratorRuntimeOptionsHintWaitingForCompletion(
        &gpu_delegate_options->hint_waiting_for_completion,
        gpu_options_payload);

    LrtGetGpuAcceleratorRuntimeOptionsKernelBatchSize(
        &gpu_delegate_options->kernel_batch_size, gpu_options_payload);

    LiteRtDelegatePrecision litert_delegate_precision =
        kLiteRtDelegatePrecisionDefault;

    LrtGetGpuAcceleratorCompilationOptionsPrecision(&litert_delegate_precision,
                                                    gpu_options_payload);

    gpu_delegate_options->precision =
        ::litert::ml_drift::GetMlDriftPrecision(litert_delegate_precision);
    gpu_delegate_options->use_f32_accum_for_fp16 =
        litert_delegate_precision == kLiteRtDelegatePrecisionFp16WithFp32Accum;

    LiteRtDelegateBufferStorageType litert_delegate_buffer_storage_type =
        kLiteRtDelegateBufferStorageTypeDefault;

    LrtGetGpuAcceleratorCompilationOptionsBufferStorageType(
        &litert_delegate_buffer_storage_type, gpu_options_payload);

    gpu_delegate_options->use_buffer_storage_type =
        litert_delegate_buffer_storage_type ==
        kLiteRtDelegateBufferStorageTypeBuffer;

    LrtGetGpuAcceleratorCompilationOptionsPreferTextureWeights(
        &gpu_delegate_options->prefer_texture_weights, gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsSerializationDir(
        &gpu_delegate_options->serialization_dir, gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsModelCacheKey(
        &gpu_delegate_options->model_token, gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsProgramCacheFd(
        &gpu_delegate_options->program_cache_fd, gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsWeightCacheFd(
        &gpu_delegate_options->weight_cache_fd, gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsSerializeProgramCache(
        &gpu_delegate_options->serialize_program_cache, gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsCacheCompiledProgramsOnly(
        &gpu_delegate_options->cache_compiled_programs_only,
        gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsSerializeExternalTensors(
        &gpu_delegate_options->serialize_external_tensors, gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsDisableShaderOptimization(
        &gpu_delegate_options->disable_shader_optimization,
        gpu_options_payload);

    LrtGetGpuAcceleratorRuntimeOptionsNumThreadsToUpload(
        &gpu_delegate_options->num_threads_to_upload, gpu_options_payload);

    LrtGetGpuAcceleratorRuntimeOptionsNumThreadsToCompile(
        &gpu_delegate_options->num_threads_to_compile, gpu_options_payload);

    LrtGetGpuAcceleratorRuntimeOptionsConvertWeightsOnGpu(
        &gpu_delegate_options->convert_weights_on_gpu, gpu_options_payload);

    LrtGetGpuAcceleratorRuntimeOptionsWaitForWeightsConversionComplete(
        &gpu_delegate_options->wait_for_weights_conversion_complete,
        gpu_options_payload);

    LrtGetGpuOptionsHintFullyDelegatedToSingleDelegate(
        &gpu_delegate_options->hint_fully_delegated_to_single_delegate,
        gpu_options_payload);

    LrtGetGpuOptionsEnableFastTuning(&gpu_delegate_options->enable_fast_tuning,
                                     gpu_options_payload);

    LrtGetGpuOptionsEnableOpProfiling(
        &gpu_delegate_options->enable_op_profiling, gpu_options_payload);

    LrtGetGpuOptionsEnableOpProfilingDetailedReport(
        &gpu_delegate_options->enable_op_profiling_detailed_report,
        gpu_options_payload);

    LrtGetGpuOptionsDebugDelegatePartition(
        &gpu_delegate_options->debug_delegate_partition, gpu_options_payload);

    LrtGetGpuOptionsDebugFirstDelegateNodeIndex(
        &gpu_delegate_options->debug_first_delegate_node_index,
        gpu_options_payload);

    LrtGetGpuOptionsDebugLastDelegateNodeIndex(
        &gpu_delegate_options->debug_last_delegate_node_index,
        gpu_options_payload);

    LrtGetGpuOptionsPartitionOnly(&gpu_delegate_options->partition_only,
                                  gpu_options_payload);

#ifdef __APPLE__
    LrtGetGpuOptionsUseMetalArgumentBuffers(
        &gpu_delegate_options->use_metal_argument_buffers, gpu_options_payload);
#endif  // __APPLE__

    int num_patterns;
    auto status =
        LrtGetNumGpuAcceleratorCompilationOptionsExternalTensorPatterns(
            &num_patterns, gpu_options_payload);
    for (int i = 0; status == kLiteRtStatusOk && i < num_patterns; ++i) {
      const char* pattern;
      status = LrtGetGpuAcceleratorCompilationOptionsExternalTensorPattern(
          &pattern, i, gpu_options_payload);
      if (status == kLiteRtStatusOk) {
        gpu_delegate_options->litert_external_tensor_patterns.insert(pattern);
      } else {
        LITERT_LOG(LITERT_ERROR,
                   "Failed to get external tensor pattern at index %d", i);
      }
    }

    int num_buffer_patterns;
    status =
        LrtGetNumGpuAcceleratorCompilationOptionsBufferStorageTensorPatterns(
            &num_buffer_patterns, gpu_options_payload);
    for (int i = 0; status == kLiteRtStatusOk && i < num_buffer_patterns; ++i) {
      const char* pattern;
      status = LrtGetGpuAcceleratorCompilationOptionsBufferStorageTensorPattern(
          &pattern, i, gpu_options_payload);
      if (status == kLiteRtStatusOk) {
        gpu_delegate_options->litert_buffer_storage_tensor_patterns.insert(
            pattern);
      } else {
        LITERT_LOG(LITERT_ERROR,
                   "Failed to get buffer storage tensor pattern at index %d",
                   i);
      }
    }

    LiteRtGpuPriority gpu_priority = kLiteRtGpuPriorityDefault;
    LrtGetGpuOptionsGpuPriority(&gpu_priority, gpu_options_payload);
    if (gpu_priority == kLiteRtGpuPriorityLow) {
      gpu_delegate_options->gpu_priority = kGpuLowPriority;
    } else if (gpu_priority == kLiteRtGpuPriorityHigh) {
      gpu_delegate_options->gpu_priority = kGpuHighPriority;
    } else {
      gpu_delegate_options->gpu_priority = kGpuNormalPriority;
    }

    LrtGetGpuAcceleratorCompilationOptionsMadviseOriginalSharedTensors(
        &gpu_delegate_options->madvise_original_shared_tensors,
        gpu_options_payload);

    LrtGetGpuAcceleratorCompilationOptionsSharedTensorMaps(
        &gpu_delegate_options->shared_tensor_maps_from_client,
        gpu_options_payload);

    LrtGetGpuAcceleratorRuntimeOptionsNumStepsOfCommandBufferPreparations(
        &gpu_delegate_options->num_steps_of_command_buffer_preparations,
        gpu_options_payload);

    LiteRtGpuWaitType wait_type = kLiteRtGpuWaitTypeDefault;
    LrtGetGpuAcceleratorRuntimeOptionsWaitType(&wait_type, gpu_options_payload);
    switch (wait_type) {
      case kLiteRtGpuWaitTypeDefault:
        // Don't update delegate options.
        break;
      case kLiteRtGpuWaitTypePassive:
        gpu_delegate_options->wait_type = kGpuDelegateWaitTypePassive;
        break;
      case kLiteRtGpuWaitTypeActive:
        gpu_delegate_options->wait_type = kGpuDelegateWaitTypeActive;
        break;
      case kLiteRtGpuWaitTypeDoNotWait:
        gpu_delegate_options->wait_type = kGpuDelegateWaitTypeDoNotWait;
        break;
      default:
        LITERT_LOG(LITERT_ERROR, "Unknown wait type: %d", wait_type);
        break;
    }

    const char* preferred_device_substr = "";
    LrtGetGpuAcceleratorRuntimeOptionsPreferredDeviceSubstr(
        &preferred_device_substr, gpu_options_payload);
    gpu_delegate_options->preferred_device_substr = preferred_device_substr;
  } else if (gpu_delegate_options != nullptr) {
    LrtGpuOptions* default_gpu_options = nullptr;
    if (LrtCreateGpuOptions(&default_gpu_options) == kLiteRtStatusOk) {
      LrtGetGpuOptionsUseIrModel(&gpu_delegate_options->use_ir_model,
                                 default_gpu_options);
      LrtDestroyGpuOptions(default_gpu_options);
    }
  }

  if (gpu_delegate_options != nullptr) {
    gpu_delegate_options->runtime_context = runtime_context;
  }

  // Custom operators that the application registered through the environment.
  // This runs after the GPU options are applied, so it overrides them.
  if (env_options_status == kLiteRtStatusOk) {
    LiteRtAny registry_value;
    const bool has_registry_option =
        runtime_context->get_environment_options_value(
            env_options, kLiteRtEnvOptionTagMlDriftCustomOpRegistry,
            &registry_value) == kLiteRtStatusOk;
    if (has_registry_option && registry_value.type != kLiteRtAnyTypeVoidPtr) {
      LITERT_LOG(LITERT_WARNING,
                 "Ignoring the GPU custom op registry because its option has "
                 "type %d instead of a pointer.",
                 registry_value.type);
    } else if (has_registry_option && registry_value.ptr_value != nullptr) {
      if (gpu_delegate_options == nullptr) {
        LITERT_LOG(LITERT_WARNING,
                   "Ignoring the GPU custom op registry because the delegate "
                   "has no options to carry it.");
      } else {
        gpu_delegate_options->custom_op_registry =
            static_cast<const MlDriftCustomOpRegistry*>(
                registry_value.ptr_value);
        // The runtime does not know the registered operators. Without this
        // hint it fails on them before the delegate gets to claim them.
        gpu_delegate_options->hint_fully_delegated_to_single_delegate = true;
        // The registry is only wired into the IrModel pipeline.
        gpu_delegate_options->use_ir_model = true;
        LITERT_LOG(LITERT_INFO,
                   "GPU custom op registry found. Enabling the IrModel "
                   "pipeline and the fully-delegated-to-single-delegate "
                   "hint.");
      }
    }
  }

  delegate = delegate_creator(std::move(gpu_delegate_options), env);

  if (gpu_options_payload != nullptr) {
    LrtDestroyGpuOptions(gpu_options_payload);
  }

  if (delegate == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  return kLiteRtStatusOk;
}

LiteRtStatus GetHardwareSupport(LiteRtAcceleratorConst accelerator,
                                LiteRtHwAcceleratorSet* supported_hardware) {
  LITERT_RETURN_IF_ERROR(supported_hardware != nullptr,
                         ErrorStatusBuilder::InvalidArgument())
      << "`supported_hardware` pointer is null.";
#if defined(LITERT_HAS_MLDRIFT_COMPATIBILITY_CHECK)
  if ((accelerator == nullptr || accelerator->env == nullptr) &&
      !GpuCompatibilityChecker::Instance().IsSupportedOnThisDevice()) {
    LITERT_LOG(LITERT_INFO,
               "GPU accelerator is not supported on this device according to "
               "the ML Drift compatibility list.");
    *supported_hardware = kLiteRtHwAcceleratorNone;
    return kLiteRtStatusErrorUnsupported;
  }
#endif  // defined(LITERT_HAS_MLDRIFT_COMPATIBILITY_CHECK)
  *supported_hardware = kLiteRtHwAcceleratorGpu;
  return kLiteRtStatusOk;
}

LiteRtStatus StartMetricsCollection(LiteRtRuntimeContext* runtime_context,
                                    LiteRtDelegateWrapper delegate_wrapper,
                                    int detail_level) {
  return kLiteRtStatusOk;
}

LiteRtStatus StopMetricsCollection(LiteRtRuntimeContext* runtime_context,
                                   LiteRtDelegateWrapper delegate_wrapper,
                                   LiteRtMetrics metrics) {
  if (delegate_wrapper == nullptr || metrics == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  TfLiteOpaqueDelegate* opaque_delegate = nullptr;
  LITERT_RETURN_IF_ERROR(
      runtime_context->unwrap_delegate(delegate_wrapper, &opaque_delegate));
  auto* delegate_data =
      reinterpret_cast<litert::ml_drift::MlDriftDelegateData*>(
          TfLiteOpaqueDelegateGetData(opaque_delegate));
  if (!delegate_data) return kLiteRtStatusOk;

  auto* backend = delegate_data->shared_backend
                      ? delegate_data->shared_backend.get()
                      : delegate_data->backend.get();
  if (!backend) return kLiteRtStatusOk;

  if (!LITERT_ABI_HAS_API(runtime_context, /*req_major=*/1, append_metric)) {
    LITERT_LOG(LITERT_DEBUG,
               "Runtime does not provide append_metric; skipping GPU memory "
               "metrics.");
    return kLiteRtStatusOk;
  }

  auto intermediate_memory =
      backend->GetSizeOfMemoryAllocatedForIntermediateTensors();
  if (intermediate_memory.ok()) {
    LiteRtMetric metric = {
        .name = "gpu_intermediate_memory_bytes",
        .value =
            LiteRtAny{
                .type = kLiteRtAnyTypeInt,
                .int_value = static_cast<int64_t>(*intermediate_memory),
            },
    };
    LITERT_RETURN_IF_ERROR(runtime_context->append_metric(metrics, &metric));
  }

  auto constant_memory = backend->GetSizeOfMemoryAllocatedForConstantTensors();
  if (constant_memory.ok()) {
    LiteRtMetric metric = {
        .name = "gpu_constant_memory_bytes",
        .value =
            LiteRtAny{
                .type = kLiteRtAnyTypeInt,
                .int_value = static_cast<int64_t>(*constant_memory),
            },
    };
    LITERT_RETURN_IF_ERROR(runtime_context->append_metric(metrics, &metric));
  }
  return kLiteRtStatusOk;
}

}  // namespace litert::ml_drift
