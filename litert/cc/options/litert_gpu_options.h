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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_GPU_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_GPU_OPTIONS_H_

#include "litert/c/litert_common.h"
#include "litert/c/options/litert_gpu_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_concrete_options_base.h"

namespace mediapipe {
class InferenceRunnerLiteRt;
}  // namespace mediapipe

namespace litert {

namespace benchmark {
class BenchmarkLiteRtModel;
}  // namespace benchmark

namespace test {
class GpuOptionsTestPeer;
}  // namespace test

namespace tools {
class GpuNumericsCheck;
}  // namespace tools

/// @brief Defines the C++ wrapper for LiteRT GPU options.
class GpuOptions : public ConcreteOptionsBase {
 public:
  friend class benchmark::BenchmarkLiteRtModel;
  friend class test::GpuOptionsTestPeer;
  friend class tools::GpuNumericsCheck;
  friend class mediapipe::InferenceRunnerLiteRt;

  GpuOptions() : options_(nullptr) {}
  explicit GpuOptions(LrtGpuOptions* options) : options_(options) {}
  ~GpuOptions() override {
    if (options_) {
      LrtDestroyGpuOptions(options_);
    }
  }

  GpuOptions(GpuOptions&& other) noexcept : options_(other.options_) {
    other.options_ = nullptr;
  }
  GpuOptions& operator=(GpuOptions&& other) noexcept {
    if (this != &other) {
      if (options_) LrtDestroyGpuOptions(options_);
      options_ = other.options_;
      other.options_ = nullptr;
    }
    return *this;
  }

  // Delete copy constructor and assignment
  GpuOptions(const GpuOptions&) = delete;
  GpuOptions& operator=(const GpuOptions&) = delete;

  LrtGpuOptions* Get() const { return options_; }
  LrtGpuOptions* Release() {
    auto* res = options_;
    options_ = nullptr;
    return res;
  }

  static Expected<GpuOptions> Create() {
    LrtGpuOptions* options;
    LITERT_RETURN_IF_ERROR(LrtCreateGpuOptions(&options));
    return GpuOptions(options);
  }
  static const char* GetPayloadIdentifier() {
    return LrtGetGpuOptionsIdentifier();
  }

  LiteRtStatus GetOpaqueOptionsData(
      const char** identifier, void** payload,
      void (**payload_deleter)(void*)) const override {
    return LrtGetOpaqueGpuOptionsData(Get(), identifier, payload,
                                      payload_deleter);
  }

  /// @brief Sets whether to enable constant tensor sharing.
  /// This feature enables sharing of constant tensors (weights) between
  /// subgraphs for supported operations (e.g., FullyConnected and
  /// EmbeddingLookup), which is typical for LLMs. Internally, it manages
  /// constant tensors separately with SharedMemoryManager.
  /// @note This feature has the following trade-offs:
  /// The benefit is reducing application memory footprint (RAM)
  /// by preventing the duplication of constant tensors across subgraphs.
  /// The downside is increased warm startup time (initialization with shader
  /// cache) because external weights are not serialized into the standard
  /// program cache. This also results in smaller disk cache sizes. To avoid
  /// the warm startup overhead, enable `SetSerializeExternalTensors`.
  LiteRtStatus EnableConstantTensorSharing(bool enabled) {
    return LrtSetGpuOptionsConstantTensorsSharing(options_, enabled);
  }

  /// @brief Sets whether to madvise original shared tensors.
  /// When the above constant tensor sharing is enabled, this option controls
  /// whether to madvise the original shared tensors. By default, the madvising
  /// behavior is enabled but you can disable it with this option.
  LiteRtStatus SetMadviseOriginalSharedTensors(
      bool madvise_original_shared_tensors) {
    return LrtSetGpuAcceleratorCompilationOptionsMadviseOriginalSharedTensors(
        options_, madvise_original_shared_tensors);
  }

  /// @brief Sets whether to convert weights on the GPU.
  /// LiteRT GPU Accelerator uses a different memory layout for constant tensors
  /// (weights). So there is a step to convert weights to the GPU-specific
  /// layout. By default, the conversion is done on the CPU. Enabling this
  /// option will convert weights on the GPU, which is typically faster and
  /// reduces CPU memory usage (at the cost of increased GPU memory usage).
  /// @note When combined with `EnableConstantTensorSharing`, converting weights
  /// on the GPU accelerates the dynamic weight rearrangement performed during
  /// initialization.
  LiteRtStatus SetConvertWeightsOnGpu(bool convert_weights_on_gpu) {
    return LrtSetGpuAcceleratorRuntimeOptionsConvertWeightsOnGpu(
        options_, convert_weights_on_gpu);
  }

  /// @brief Wait for weights conversion on GPU complete.
  /// When the above `SetConvertWeightsOnGpu` is enabled, this option controls
  /// whether to wait for weights conversion on GPU complete. By default, the
  /// conversion is done asynchronously and the control is returned immediately.
  /// Enabling this option will block the execution until all the weights
  /// conversion on GPU is complete.
  /// @note This is an experimental feature and should only be used when
  /// converting weights on GPU.
  LiteRtStatus WaitForWeightsConversionComplete(bool wait) {
    return LrtSetGpuAcceleratorRuntimeOptionsWaitForWeightsConversionComplete(
        options_, wait);
  }

  LiteRtStatus EnableInfiniteFloatCapping(bool enabled) {
    return LrtSetGpuOptionsInfiniteFloatCapping(options_, enabled);
  }
  LiteRtStatus EnableBenchmarkMode(bool enabled) {
    return LrtSetGpuOptionsBenchmarkMode(options_, enabled);
  }
  LiteRtStatus EnableAllowSrcQuantizedFcConvOps(bool enabled) {
    return LrtSetGpuAcceleratorCompilationOptionsAllowSrcQuantizedFcConvOps(
        options_, enabled);
  }
  LiteRtStatus HintWaitingForCompletion(bool wait) {
    return LrtSetGpuAcceleratorRuntimeOptionsHintWaitingForCompletion(options_,
                                                                      wait);
  }

  enum class Precision : int {
    kDefault = kLiteRtDelegatePrecisionDefault,
    kFp16 = kLiteRtDelegatePrecisionFp16,
    kFp32 = kLiteRtDelegatePrecisionFp32,
    kFp16WithFp32Accum = kLiteRtDelegatePrecisionFp16WithFp32Accum,
  };

  /// @brief Sets the calculation precision of the GPU Accelerator.
  ///
  /// By default, the GPU accelerator will use fp16 precision for calculations
  /// and weights and activations are stored in fp16 if fp16 issupported by the
  /// GPU. This is to improve performance and reduce memory usage. But it
  /// may cause some precision loss. If you need fp32 precision as CPU, you can
  /// set it to fp32.
  ///
  /// @param precision The precision to use.
  /// @return An error if the precision is not supported.
  Expected<void> SetPrecision(Precision precision) {
    LITERT_RETURN_IF_ERROR(LrtSetGpuAcceleratorCompilationOptionsPrecision(
        options_, static_cast<LiteRtDelegatePrecision>(precision)));
    return {};
  }

  enum class BufferStorageType : int {
    kDefault = kLiteRtDelegateBufferStorageTypeDefault,
    kBuffer = kLiteRtDelegateBufferStorageTypeBuffer,
    kTexture2D = kLiteRtDelegateBufferStorageTypeTexture2D,
  };
  Expected<void> SetBufferStorageType(BufferStorageType type) {
    LITERT_RETURN_IF_ERROR(
        LrtSetGpuAcceleratorCompilationOptionsUseBufferStorageType(
            options_, static_cast<LiteRtDelegateBufferStorageType>(type)));
    return {};
  }

  LiteRtStatus SetPreferTextureWeights(bool prefer_texture_weights) {
    return LrtSetGpuAcceleratorCompilationOptionsPreferTextureWeights(
        options_, prefer_texture_weights);
  }
  LiteRtStatus SetSerializationDir(const char* serialization_dir) {
    return LrtSetGpuAcceleratorCompilationOptionsSerializationDir(
        options_, serialization_dir);
  }
  LiteRtStatus SetModelCacheKey(const char* model_cache_key) {
    return LrtSetGpuAcceleratorCompilationOptionsModelCacheKey(options_,
                                                               model_cache_key);
  }
  LiteRtStatus SetWeightCacheFd(int weight_cache_fd) {
    return LrtSetGpuAcceleratorCompilationOptionsWeightCacheFd(options_,
                                                               weight_cache_fd);
  }
  LiteRtStatus SetProgramCacheFd(int program_cache_fd) {
    return LrtSetGpuAcceleratorCompilationOptionsProgramCacheFd(
        options_, program_cache_fd);
  }
  LiteRtStatus SetSerializeProgramCache(bool serialize_program_cache) {
    return LrtSetGpuAcceleratorCompilationOptionsSerializeProgramCache(
        options_, serialize_program_cache);
  }
  /// @brief Sets whether to serialize external tensors.
  /// When `EnableConstantTensorSharing` is enabled, setting this to true caches
  /// all rearranged weights of the external tensors into the serialization
  /// cache. This eliminates dynamic weight rearrangement during initialization,
  /// significantly reducing warm startup times.
  LiteRtStatus SetSerializeExternalTensors(bool serialize_external_tensors) {
    return LrtSetGpuAcceleratorCompilationOptionsSerializeExternalTensors(
        options_, serialize_external_tensors);
  }
  LiteRtStatus EnableExternalTensorsMode(bool enabled) {
    return LrtSetGpuOptionsExternalTensorsMode(options_, enabled);
  }
  LiteRtStatus AddExternalTensorPattern(const char* pattern) {
    return LrtAddGpuOptionsExternalTensorPattern(options_, pattern);
  }
  LiteRtStatus AddBufferStorageTensorPattern(const char* pattern) {
    return LrtAddGpuOptionsBufferStorageTensorPattern(options_, pattern);
  }

  /// @internal
  /// WARNING: This API is not ABI-stable and only for internal usage. It works
  /// only when the client is built together with the LiteRT and ML Drift
  /// delegate. Unless you know what you are doing, do not use this API.
  ///
  /// @brief Sets the pointer to the shared tensor maps.
  /// It should be used only to share the tensor maps among the GPU delegates of
  /// separate models.
  ///
  /// @note The caller is responsible for maintaining the lifetime of the struct
  /// until the model is destroyed.
  ///
  /// @param shared_tensor_maps pointer of litert::ml_drift::SharedTensorMaps
  /// struct.
  LiteRtStatus SetSharedTensorMaps(void* shared_tensor_maps) {
    return LrtSetGpuAcceleratorCompilationOptionsSharedTensorMaps(
        options_, shared_tensor_maps);
  }

  enum class Backend : int {
    kAutomatic = kLiteRtGpuBackendAutomatic,
    kOpenCl = kLiteRtGpuBackendOpenCl,
    kWebGpu = kLiteRtGpuBackendWebGpu,
    kOpenGl = kLiteRtGpuBackendOpenGl,
  };
  Expected<void> SetBackend(Backend backend) {
    LITERT_RETURN_IF_ERROR(LrtSetGpuOptionsGpuBackend(
        options_, static_cast<LiteRtGpuBackend>(backend)));
    return {};
  }

  enum class Priority : int {
    kDefault = kLiteRtGpuPriorityDefault,
    kLow = kLiteRtGpuPriorityLow,
    kNormal = kLiteRtGpuPriorityNormal,
    kHigh = kLiteRtGpuPriorityHigh,
  };
  Expected<void> SetPriority(Priority priority) {
    LITERT_RETURN_IF_ERROR(LrtSetGpuOptionsGpuPriority(
        options_, static_cast<LiteRtGpuPriority>(priority)));
    return {};
  }

  /// @brief Sets the number of steps to prepare WebGPU, Vulkan or Metal command
  /// buffers in advance.
  ///
  /// - `0` (default): No command buffer preparation in advance. On WebGPU and
  ///   Vulkan, this must be used when any GPU resource bindings are changed
  ///   during inference.
  /// - `1`: Prepare one step ahead, assuming all GPU resource bindings are the
  ///   same as the previous step.
  /// - `2`: Prepare two steps ahead. This can be used when GPU resource
  ///   bindings are the same as two steps prior (e.g., LLM inferences that
  ///   swap input and output KV caches).
  ///
  /// On Metal, the buffers can change: with a value above `0`, each graph that
  /// runs is also encoded for a later run, if the command queue has room. The
  /// prepared run is used only if the graph runs again with the same buffers
  /// within this number of graph runs (at most 4) of the compiled model. Use
  /// `0` if the buffers rarely repeat, because every run then encodes its graph
  /// twice. Metal prepares command buffers only on macOS, with the wait type
  /// `kActive` (its default, also checked in asynchronous execution mode),
  /// without argument buffers, and on a command queue that the Metal delegate
  /// created. An environment that was created with GPU handles, such as a Metal
  /// device or command queue, does not use such a queue.
  LiteRtStatus SetNumStepsOfCommandBufferPreparations(
      int num_steps_of_command_buffer_preparations) {
    return LrtSetGpuAcceleratorRuntimeOptionsNumStepsOfCommandBufferPreparations(
        options_, num_steps_of_command_buffer_preparations);
  }

#ifdef __APPLE__
  /// @brief Sets whether to use Metal argument buffers.
  /// @warning This is only applicable to the Metal backend.
  LiteRtStatus SetUseMetalArgumentBuffers(bool use_metal_argument_buffers) {
    return LrtSetGpuOptionsUseMetalArgumentBuffers(options_,
                                                   use_metal_argument_buffers);
  }

  /// @brief Sets whether to use MTLResidencySet to prevent memory swapping.
  /// @warning This is only applicable to the Metal backend.
  LiteRtStatus EnableMetalResidencySet(bool enabled) {
    return LrtSetGpuOptionsMetalResidencySet(options_, enabled);
  }
#endif  // __APPLE__

  /// @brief Sets the wait type for synchronous execution mode.
  ///
  /// Asynchronous execution mode skips the wait on the host, but Metal still
  /// checks for `kActive` to decide whether to prepare command buffers, see
  /// SetNumStepsOfCommandBufferPreparations().
  enum class SyncExecutionModeWaitType : int {
    /// Wait type will be automatically determined by the delegate.
    kDefault = kLiteRtGpuWaitTypeDefault,
    /// Blocked waiting for the GPU to finish.
    kPassive = kLiteRtGpuWaitTypePassive,
    /// Active busy-waiting for the GPU to finish.
    kActive = kLiteRtGpuWaitTypeActive,
    /// Do not wait for the GPU to finish. Relies on other synchronization
    /// methods like barriers or in-order queues. Not recommended for new use
    /// cases; use asynchronous execution mode instead.
    kDoNotWait = kLiteRtGpuWaitTypeDoNotWait,
  };
  LiteRtStatus SetSyncExecutionModeWaitType(
      SyncExecutionModeWaitType wait_type) {
    return LrtSetGpuAcceleratorRuntimeOptionsWaitType(
        options_, static_cast<LiteRtGpuWaitType>(wait_type));
  }

  /// @brief Sets the preferred WebGPU device substring.
  LiteRtStatus SetPreferredDeviceSubstr(const char* preferred_device_substr) {
    return LrtSetGpuAcceleratorRuntimeOptionsPreferredDeviceSubstr(
        options_, preferred_device_substr);
  }

  /// @brief Sets the number of threads for WebGPU upload.
  LiteRtStatus SetNumThreadsToUpload(int num_threads_to_upload) {
    return LrtSetGpuAcceleratorRuntimeOptionsNumThreadsToUpload(
        options_, num_threads_to_upload);
  }

  /// @brief Sets the number of threads for WebGPU kernel shader compilation.
  LiteRtStatus SetNumThreadsToCompile(int num_threads_to_compile) {
    return LrtSetGpuAcceleratorRuntimeOptionsNumThreadsToCompile(
        options_, num_threads_to_compile);
  }

  /// @brief Sets a hint that the graph will be fully delegated to a single
  /// delegate.
  LiteRtStatus SetHintFullyDelegatedToSingleDelegate(
      bool hint_fully_delegated_to_single_delegate) {
    return LrtSetGpuOptionsHintFullyDelegatedToSingleDelegate(
        options_, hint_fully_delegated_to_single_delegate);
  }

  /// @brief Sets whether to disable Vulkan kernel shader optimization.
  LiteRtStatus DisableShaderOptimization(bool disable) {
    return LrtSetGpuAcceleratorCompilationOptionsDisableShaderOptimization(
        options_, disable);
  }

  /// @brief Cache only the compiled programs. If true, only the compiled
  /// programs will be cached. If false, gpu graph info including work group
  /// sizes (and all compiled programs depending on backend) will be cached.
  LiteRtStatus CacheCompiledProgramsOnly(bool only) {
    return LrtSetGpuAcceleratorCompilationOptionsCacheCompiledProgramsOnly(
        options_, only);
  }

  /// @brief Sets the kernel (op) batch size, for a flush.
  /// @note Only for OpenCL backend.
  LiteRtStatus SetKernelBatchSize(int kernel_batch_size) {
    return LrtSetGpuAcceleratorRuntimeOptionsKernelBatchSize(options_,
                                                             kernel_batch_size);
  }

  /// @brief Speeds up tuning at the cost of potentially slower inference.
  /// This trades steady-state performance for initialization time.
  LiteRtStatus EnableFastTuning(bool enabled) {
    return LrtSetGpuOptionsEnableFastTuning(options_, enabled);
  }

  /// @brief Enables per-op profiling.
  LiteRtStatus EnableOpProfiling(bool enabled) {
    return LrtSetGpuOptionsEnableOpProfiling(options_, enabled);
  }

  /// @brief Enables the detailed report of the per-op profiling.
  LiteRtStatus EnableOpProfilingDetailedReport(bool enabled) {
    return LrtSetGpuOptionsEnableOpProfilingDetailedReport(options_, enabled);
  }

  /// @brief Restricts delegation to the node range set with
  /// `SetDebugFirstDelegateNodeIndex` and `SetDebugLastDelegateNodeIndex`.
  /// @note For debugging purposes only, e.g. to bisect which node breaks
  /// delegation.
  LiteRtStatus SetDebugDelegatePartition(bool enabled) {
    return LrtSetGpuOptionsDebugDelegatePartition(options_, enabled);
  }

  /// @brief Sets the index of the first node that could be delegated.
  /// @note Only used when `SetDebugDelegatePartition` is enabled.
  LiteRtStatus SetDebugFirstDelegateNodeIndex(int node_index) {
    return LrtSetGpuOptionsDebugFirstDelegateNodeIndex(options_, node_index);
  }

  /// @brief Sets the index of the last node that could be delegated.
  /// @note Only used when `SetDebugDelegatePartition` is enabled.
  LiteRtStatus SetDebugLastDelegateNodeIndex(int node_index) {
    return LrtSetGpuOptionsDebugLastDelegateNodeIndex(options_, node_index);
  }

  /// @brief Only partitions the graph: the nodes the accelerator supports are
  /// replaced with delegate nodes as usual, but nothing is initialized on the
  /// GPU. Use it on a host without a GPU (driver) to tell whether a model can
  /// be fully delegated, e.g. with
  /// `CompiledModel::IsNonCpuFullyAccelerated()`. The compiled model can't be
  /// run.
  /// @note Only supported by the WebGPU backend.
  LiteRtStatus SetPartitionOnly(bool enabled) {
    return LrtSetGpuOptionsPartitionOnly(options_, enabled);
  }

  /// @brief Selects the IrModel initialization pipeline instead of the legacy
  /// GraphFloat32 pipeline. Both pipelines are always compiled and linked, the
  /// selection happens at runtime.
  /// If LITERT_GPU_USE_IR_MODEL is defined, the set value is ignored and the
  /// flag is forced to the value of LITERT_GPU_USE_IR_MODEL.
  LiteRtStatus SetUseIrModel(bool use_ir_model) {
    return LrtSetGpuOptionsUseIrModel(options_, use_ir_model);
  }

 private:
  LrtGpuOptions* options_;
};

}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_GPU_OPTIONS_H_
