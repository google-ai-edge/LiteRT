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

#ifndef ODML_LITERT_LITERT_RUNTIME_COMPILED_MODEL_H_
#define ODML_LITERT_LITERT_RUNTIME_COMPILED_MODEL_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
#include "litert/runtime/weight_stream_sources.h"
#include "weight_loader/external_weight_loader_litert.h"
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
#if !defined(LITERT_DISABLE_NPU)
#include "litert/core/cache/compilation_cache.h"
#endif  // !defined(LITERT_DISABLE_NPU)
#include "litert/core/environment.h"
#include "litert/core/model/model.h"
#include "litert/core/model/subgraph_call_graph.h"
#include "litert/runtime/accelerator.h"
#include "litert/runtime/custom_op_dispatcher.h"
#include "litert/runtime/external_litert_buffer_context.h"
#include "litert/runtime/metrics.h"
#include "litert/runtime/profiler.h"
#include "litert/runtime/tensor_identifier.h"
#include "litert/runtime/tfl_utils.h"
#include "tflite/converter/allocation.h"
#include "tflite/core/api/error_reporter.h"
#include "tflite/interpreter.h"
#include "tflite/model_builder.h"

using TfLiteTensorIdentifier = litert::internal::TfLiteTensorIdentifier;

class LiteRtAcceleratorDelegationMetricsT {
 public:
  const char* accelerator_name = nullptr;
  LiteRtHwAcceleratorSet hardware_type = kLiteRtHwAcceleratorNone;
  int delegated_node_count = 0;
  int partition_count = 0;
};

class LiteRtDelegationMetricsT {
 public:
  int total_node_count = 0;
  std::vector<LiteRtAcceleratorDelegationMetricsT> accelerators;
};

namespace litert::internal {

struct SubgraphWithSpecializedShapes;

// `roots` plus, if one of their transitive callees in `call_graph` is in
// `dispatch_subgraphs`, all of those callees. Falls back to `roots` if there
// is no `call_graph` or it does not have `num_subgraphs` entries. Sorted.
std::vector<int> ActiveSubgraphIndices(
    const std::optional<SubgraphCallGraph>& call_graph,
    const absl::flat_hash_set<int>& roots,
    const absl::flat_hash_set<int>& dispatch_subgraphs, int num_subgraphs);

}  // namespace litert::internal

// The LiteRtCompiledModelT is internal implementation of CompiledModel C++ API.
class LiteRtCompiledModelT {
 public:
  using Ptr = std::unique_ptr<LiteRtCompiledModelT>;

  explicit LiteRtCompiledModelT(LiteRtEnvironmentT* env);
  ~LiteRtCompiledModelT();

  // Creates a LiteRtCompiledModelT from a LiteRtModel object.
  // The model is loaded into memory and the caller takes ownership of the
  // returned object.
  static litert::Expected<Ptr> Create(
      LiteRtEnvironmentT* env, LiteRtModel model,
      LiteRtOptions jit_compilation_options = nullptr);

  // Returns the buffer requirements for the n-th input tensor. The returned
  // LiteRtTensorBufferRequirements is used to create the input tensor
  // buffer.
  litert::Expected<const LiteRtTensorBufferRequirementsT*>
  GetInputBufferRequirements(absl::string_view signature_key,
                             size_t input_index);

  // Returns the buffer requirements for the n-th input tensor using sigature
  // index. The returned LiteRtTensorBufferRequirements is used to create the
  // input tensor buffer.
  litert::Expected<const LiteRtTensorBufferRequirementsT*>
  GetInputBufferRequirements(size_t signature_index, size_t input_index) {
    if (signature_index >= signature_keys_.size()) {
      return litert::Unexpected(
          kLiteRtStatusErrorIndexOOB,
          "Signature index is out of range of signature keys");
    }
    return GetInputBufferRequirements(*signature_keys_[signature_index],
                                      input_index);
  }

  // Returns the buffer requirements for the n-th output tensor. The returned
  // LiteRtTensorBufferRequirements is used to create the output tensor
  // buffer.
  litert::Expected<const LiteRtTensorBufferRequirementsT*>
  GetOutputBufferRequirements(absl::string_view signature_key,
                              size_t output_index);

  // The same as GetOutputBufferRequirements() for C API.
  litert::Expected<LiteRtTensorBufferRequirements>
  GetOutputBufferRequirementsCApi(size_t signature_index, size_t output_index) {
    if (signature_index >= signature_keys_.size()) {
      return litert::Unexpected(
          kLiteRtStatusErrorIndexOOB,
          "Signature index is out of range of signature keys");
    }
    LITERT_ASSIGN_OR_RETURN(
        const LiteRtTensorBufferRequirementsT* requirements,
        GetOutputBufferRequirements(*signature_keys_[signature_index],
                                    output_index));
    return const_cast<LiteRtTensorBufferRequirements>(requirements);
  }

  // Returns the shapes of all output tensors for the given signature key.
  litert::Expected<void> GetOutputTensorShapes(
      absl::string_view signature_key, absl::Span<LiteRtLayout>& output_layouts,
      bool update_allocation = false);

  // Returns the shapes of all output tensors for the given signature index.
  litert::Expected<void> GetOutputTensorShapes(
      size_t signature_index, absl::Span<LiteRtLayout>& output_layouts,
      bool update_allocation = false) {
    if (signature_index >= signature_keys_.size()) {
      return litert::Unexpected(
          kLiteRtStatusErrorIndexOOB,
          "Signature index is out of range of signature keys");
    }
    return GetOutputTensorShapes(*signature_keys_[signature_index],
                                 output_layouts, update_allocation);
  }



  // Returns the layout for an input tensor identified by signature and index.
  litert::Expected<LiteRtLayout> GetInputTensorLayout(size_t signature_index,
                                                      size_t input_index);

  // Runs the model of the given signature with the provided input/output
  // litert::TensorBuffers. If parameter `async` is true, then the model is run
  // asynchronously, if possible. Upon returning, the function sets parameter
  // `async` to true if asynchronous execution was requested and possible,
  // otherwise it sets it to false.
  litert::Expected<void> Run(
      absl::string_view signature_key,
      const std::vector<LiteRtTensorBuffer>& input_buffers,
      const std::vector<LiteRtTensorBuffer>& output_buffers, bool& async,
      LiteRtOptions run_options = nullptr,
      const LiteRtSchedulingInfo* scheduling_info = nullptr);

  // Sets model-level default scheduling info. If `scheduling_info` is null, the
  // compiled model resets to default scheduling behavior.
  litert::Expected<void> SetSchedulingInfo(
      const LiteRtSchedulingInfo* scheduling_info);

  // The same as Run() for C API.
  litert::Expected<void> RunCApi(size_t signature_index,
                                 size_t num_input_buffers,
                                 const LiteRtTensorBuffer* input_buffers,
                                 size_t num_output_buffers,
                                 const LiteRtTensorBuffer* output_buffers,
                                 bool* async,
                                 LiteRtOptions run_options = nullptr);

  // The same as RunCApi() but with per-request scheduling info.
  litert::Expected<void> RunCApi(size_t signature_index,
                                 size_t num_input_buffers,
                                 const LiteRtTensorBuffer* input_buffers,
                                 size_t num_output_buffers,
                                 const LiteRtTensorBuffer* output_buffers,
                                 bool* async,
                                 const LiteRtSchedulingInfo* scheduling_info);

  litert::Expected<void> RunCApi(size_t signature_index,
                                 size_t num_input_buffers,
                                 const LiteRtTensorBuffer* input_buffers,
                                 size_t num_output_buffers,
                                 const LiteRtTensorBuffer* output_buffers,
                                 bool* async, LiteRtOptions run_options,
                                 const LiteRtSchedulingInfo* scheduling_info);

  litert::Expected<void> StartMetricsCollection(int detail_level) const;

  litert::Expected<LiteRtMetricsT> StopMetricsCollection() const;

  // Returns true if a non delegated operation is found in the interpreter.
  bool HasNonDelegatedOps() const;

  // Returns true if the model was fully delegated on non-CPU accelerators.
  bool IsNonCpuFullyDelegated() const { return non_cpu_fully_delegated_; }

  // Returns true if the model contains NPU operations (dispatch ops).
  bool HasNpuOps() const;

  // Counts total number of operations across active subgraphs before
  // delegation.
  int CountTotalNodes() const;

  struct GraphCounts {
    int undelegated_nodes = 0;
    int partitions = 0;
  };

  // Counts undelegated nodes and partitions across active subgraphs in a single
  // pass.
  GraphCounts GetGraphCounts() const;

  using AcceleratorDelegationMetrics = LiteRtAcceleratorDelegationMetricsT;
  using DelegationMetrics = LiteRtDelegationMetricsT;

  // Returns delegation metrics for the compiled model.
  const DelegationMetrics& GetDelegationMetrics() const {
    return delegation_metrics_;
  }

  // Returns the environment associated with the compiled model.
  litert::Expected<LiteRtEnvironmentT*> GetEnvironment() { return env_; }

  // Returns the profiler used by the compiled model.
  litert::Expected<LiteRtProfilerT*> GetProfiler() { return profiler_; }

  // Returns or lazily creates the profiler used by the compiled model.
  LiteRtProfilerT* GetOrCreateProfiler();

  // Resizes the specified input tensor to support dynamic shapes.
  litert::Expected<void> ResizeInputTensor(size_t signature_index,
                                           size_t input_index,
                                           absl::Span<const int> dims);

  // Resizes the specified input tensor without strict validation. This mirrors
  // TFLite's non-strict resize API and allows resizing tensors that do not have
  // dynamic dimensions in their signature.
  litert::Expected<void> ResizeInputTensorNonStrict(size_t signature_index,
                                                    size_t input_index,
                                                    absl::Span<const int> dims);

  // Returns the external buffer context which contains dispatch annotations.
  LiteRtExternalLiteRtBufferContextT* GetBufferContext() {
    return buffer_context_.get();
  }

  // The runs that registered their tensor buffers, rather than reuse the
  // registrations of an earlier run of the same buffers. For tests.
  uint64_t buffer_registration_passes() const {
    return buffer_registration_passes_;
  }

  // Returns the number of signatures in the model.
  size_t GetNumSignatures() const { return signature_keys_.size(); }

  // Returns the duration of the last native inference in nanoseconds (-1 if
  // none or failed).
  int64_t GetLastInferenceDurationNanoseconds() const {
    return last_inference_duration_nanos_.load(std::memory_order_relaxed);
  }

  // Error reporter APIs

  // Reports an error. Thread-safe.
  void ReportError(const char* format, ...);

  // Clears all errors (only available in buffer mode)
  litert::Expected<void> ClearErrors() const;

  // Gets all error messages (only available in buffer mode)
  litert::Expected<std::string> GetErrorMessages() const;

  // Returns the TFLite interpreter associated with the compiled model.
  friend litert::Expected<::tflite::Interpreter*> GetInterpreter(
      LiteRtCompiledModelT* compiled_model);

  // Cancellation APIs

  // Enables cancellation for the compiled model. Once enabled, model execution
  // can be cancelled from any thread using Cancel().
  litert::Expected<void> EnableCancellation();

  // Sets a callback function for checking cancellation during execution.
  // The callback will be called periodically during model execution.
  void SetCancellationFunction(void* data, bool (*check_cancelled_func)(void*));

  // Sets a callback function for checking cancellation during execution.
  // The callback will be called periodically during model execution. This is a
  // C++-friendly version of SetCancellationFunction.
  void SetCancellationFunction(absl::AnyInvocable<bool()> check_cancelled_func);

  // Cancels an ongoing model execution. Can be called from any thread.
  // Returns an error if cancellation is not enabled.
  litert::Expected<void> Cancel();

 private:
  static bool CheckCancelledWrapper(void* data);
  // Helper function to automatically resize input tensor based on shape change
  static litert::Expected<bool> InputTensorNeedsResize(
      const TfLiteTensor* tensor, absl::Span<const int> new_shape);

  // Friend function to test InputTensorNeedsResize.
  friend litert::Expected<bool> InputTensorNeedsResize(
      LiteRtCompiledModelT* compiled_model, const TfLiteTensor* tensor,
      absl::Span<const int> new_shape);

  // A opaque delegate and its metrics collection functions.
  struct Delegate {
    std::unique_ptr<LiteRtDelegateWrapperT,
                    void (*)(LiteRtDelegateWrapper)>
        delegate;
    // NOLINTBEGIN(*-readability-class-member-naming)
    // Starts collection of HW-specific metrics at a specific level of detail.
    LiteRtStatus (*StartMetricsCollection)(
        LiteRtRuntimeContext* runtime_context, LiteRtDelegateWrapper delegate,
        int detail_level);

    // Stops collection of HW-specific metrics and report the collected metrics.
    LiteRtStatus (*StopMetricsCollection)(LiteRtRuntimeContext* runtime_context,
                                          LiteRtDelegateWrapper delegate,
                                          LiteRtMetricsT* metrics);
    // NOLINTEND(*-readability-class-member-naming)
  };

  // Initializes the internal TFLite interpreter and related objects.
  // This is called in the public Create*() methods.
  // The flatbuffer_model_ must be set before calling this method.
  litert::Expected<void> InitializeRuntime(
      LiteRtEnvironmentT* env, LiteRtHwAcceleratorSet hardware_accelerators,
      LiteRtOptions jit_compilation_options);

  // Handles any JIT compilation and initializes the flatbuffer_model_ and
  // related field within the compiled model.
  //
  // If no JIT compilation is requested, the compiled model will point to the
  // underlying tflite::Model* owned by the input litert model. The compiled
  // models alloc_ and model_buf_ will be nullptr as these are only relevant
  // when compiled model owns a flatbuffer.
  //
  // If JIT compilation is requested and compilation caching is enabled, the
  // compiled model will first check the cache for the compiled model. If the
  // model is found in the cache, the compiled model will load the model from
  // the cache and the JIT compilation will not occur. The alloc_ and
  // model_buf_ will be initialized based on the cached model.
  //
  // If JIT compilation does occur (either because compilation caching is
  // disabled or the model is not found in the cache), a new flatbuffer owned by
  // the compiled model will be serialized from the result of compilation. The
  // alloc_ and model_buf_ will be set for storage of the new flatbuffer.
  //
  // NOTE: JIT compilation invalidates the input litert model.
  // TODO: Design a better abstraction for optional ownership for flatbuffer,
  // consider caching JIT result.
  litert::Expected<void> InitializeModel(LiteRtModelT& model,
                                         LiteRtHwAcceleratorSet hw_accelerators,
                                         LiteRtOptions options,
                                         LiteRtEnvironmentT& env);

  // Returns the base address of the flatbuffer memory.
  //
  // If no JIT compilation has taken place, this points to flatbuffer memory
  // owned by the incoming litert model (litert models always owns their
  // flatbuffer memory until serialization).
  //
  // If JIT compilation has taken place, this points to the base address of the
  // a newly serialized flatbuffer which is owned by the compiled model (in
  // model_buf_);
  //
  // NOTE: This should never be nullptr after initialization.
  const char* GetModelBase() {
    if (fb_model_ == nullptr) {
      return nullptr;
    }

    // fb_model_->allocation is only null when the flatbuffer is built with
    // BuildFlatBufferFromModel, which is not currently in use in either
    // litert::LoadModel or LiteRtCompiledModelT::Create.
    const auto* alloc = fb_model_->allocation();
    if (alloc) {
      // NOTE: During JIT, alloc->base() == model_buf_.Data(), which is owned
      // by the compiled model. Otherwise, model_buf_.Data() is nullptr and
      // alloc->base() points a buffer owned by the incoming litert model.
      return reinterpret_cast<const char*>(alloc->base());
    }

    return nullptr;
  }

  // Returns the buffer requirements for the given tensor.
  litert::Expected<const LiteRtTensorBufferRequirementsT*>
  GetTensorBufferRequirements(const TfLiteTensor* tensor);

  // Returns the SignatureRunner for the given signature key.
  // If the signature key is not found, returns nullptr.
  tflite::SignatureRunner* GetSignatureRunner(absl::string_view signature_key);

  // Resolves selected signatures to their deduplicated root subgraphs. When
  // NPU is requested and a subgraph the roots reference (e.g. a WHILE body)
  // holds a dispatch op, every subgraph the roots transitively reference is
  // added so that the dispatch delegate reaches it. CPU- and GPU-only
  // inference keeps the root set.
  litert::Expected<void> InitializeActiveSubgraphs(LiteRtOptions options);

  // If `record_call_graph_`, records the subgraph call graph of `model`, the
  // LiteRt model `fb_model_` is (or is about to be) built from. Subgraph
  // indices in the flatbuffer match `model`'s.
  void RecordSubgraphCallGraph(const LiteRtModelT& model);

  // Marks signature subgraph input and output tensors as kTfLiteNonCpu to
  // prevent TFLite's ArenaPlanner from allocating host heap buffers for them.
  void MarkSignatureIoTensorsNonCpu();

  // Returns the buffer to bind to an input tensor for which the caller passed
  // nullptr in Run(). Since signature I/O tensors are not allocated by TFLite's
  // ArenaPlanner (see MarkSignatureIoTensorsNonCpu), such tensors would
  // otherwise have no backing memory if consumed by CPU ops, so the runtime
  // binds a zero-filled host buffer it owns, exactly as if the caller had
  // provided one. Returns nullptr if the tensor is not consumed by CPU ops
  // (accelerator nodes manage their own buffers) or already has backing memory
  // (e.g. an external tensor binding) and must be left untouched.
  litert::Expected<LiteRtTensorBuffer> GetBufferForUnboundInput(
      TfLiteTensor* tensor);

  // Returns NotFound when an explicitly unselected signature is used.
  litert::Expected<void> ValidateSignatureIsActive(
      absl::string_view signature_key) const;

  // Structure to track constant output tensors and their locked buffer
  // addresses
  struct ConstantOutputInfo {
    LiteRtTensorBuffer buffer;
    void* locked_address;
    int tensor_index;
    const char* tensor_name;
    size_t data_size;
  };

  struct PendingCopy {
    LiteRtTensorBuffer buffer;
    TfLiteTensor* tensor;
  };

  // How RegisterBuffer() bound a buffer, for Run() to tell whether a later run
  // of the same buffers may reuse the binding.
  struct BufferBinding {
    // The buffer is registered with the backend for `tensor_id`, as it is:
    // nothing was resized for it, locked, or left to copy after the run.
    bool registered_with_backend = false;
    TfLiteTensorIdentifier tensor_id = {-1, -1};
  };

  // Registers the TensorBuffer for the given tensor with the SignatureRunner.
  // The `tensor_index` is the index of the tensor in the interpreter. It is
  // used when the `runner` is not available.
  // If the TensorBuffer can be directly consumed as CPU Tensors, they'll be
  // locked and use it with CustomAllocation. The locked buffer is kept in the
  // `locked_buffers`. Caller is responsible for unlocking of these buffers.
  // If the TensorBuffer can be consumed by the delegate, then `tensor` will be
  // marked as non-CPU to avoid TFLite from allocating it.
  // `binding` is set to how the buffer was bound.
  litert::Expected<void> RegisterBuffer(
      tflite::SignatureRunner* runner, TfLiteTensor* tensor, int tensor_index,
      const char* tensor_name, LiteRtTensorBufferT* buffer, bool is_input,
      absl::flat_hash_map<LiteRtTensorBuffer, void*>& locked_buffers,
      std::vector<ConstantOutputInfo>& constant_outputs,
      std::vector<PendingCopy>& pending_string_output_copies,
      BufferBinding& binding);

  void RegisterDelegate(Delegate&& delegate) {
    delegates_.push_back(std::move(delegate));
  }

  // Checks the CPU Tensors and stores them in the `cpu_tensors_` set.
  void CheckCpuTensors();

  // Checks, once the delegates are applied, that the new signatures of
  // `shape_specializations_` that must be fully delegated are.
  litert::Expected<void> CheckSpecializationsFullyDelegated();

  // Adds the new signatures of `shape_specializations_` to `model` with the
  // shapes they have in the interpreter, which must have its delegates applied.
  // Resets `shape_specializations_`.
  litert::Expected<void> AppendSignaturesWithSpecializedShapes(
      LiteRtModelT& model);

  // Returns the shape that the input (or the output) `name` of the signature
  // `signature_key` has in the interpreter.
  litert::Expected<std::vector<int32_t>> GetInterpreterTensorShape(
      absl::string_view signature_key, absl::string_view name, bool is_input);

  litert::Expected<void> ResizeInputTensorImpl(size_t signature_index,
                                               size_t input_index,
                                               absl::Span<const int> dims,
                                               bool strict_mode);



  // Marks that the given signature needs tensor allocation.
  litert::Expected<void> MarkSignatureNeedsAllocation(
      const tflite::SignatureRunner* runner);

  // Marks that the given signature's tensor allocation is up to date.
  litert::Expected<void> MarkSignatureAllocationUpToDate(
      const tflite::SignatureRunner* runner);

  // Returns true if the given signature needs tensor allocation.
  litert::Expected<bool> SignatureNeedsAllocation(
      const tflite::SignatureRunner* runner) const;

  // Forgets every bound run (see `bound_runs_`): what Run() registers for a
  // signature's tensors may no longer hold, for this signature or for another
  // one of the same subgraph.
  void InvalidateBoundRuns() { bound_runs_.clear(); }

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // Restores external weights into tensor for CPU execution.
  // This is called before delegates are applied so that XNNPack and other
  // CPU delegates can see the weight data in the tensors.
  litert::Expected<void> RestoreExternalWeightsForCpu();

  // Gives the external constants of the litert model their bytes before the
  // compiler plugins see it: creates the weight loader from the original
  // flatbuffer, maps every external slice for host access and points each
  // constant's weights at its mapping. Compiler plugins read weights through
  // the model, so without this an external constant compiles as an empty
  // tensor. No-op when the model has no external constants.
  litert::Expected<void> ResolveExternalWeightsForCompilation(
      LiteRtModelT& model, LiteRtOptions jit_compilation_options,
      LiteRtEnvironmentT& env);

  // Locates the streamed external buffers of `model` (expert banks, which
  // are read from storage a record at a time and never mapped for a compiled
  // model) in files, and attaches the resulting weight stream source table to
  // `options` as an opaque node, for the compiler plugins and the dispatch
  // library. Create() removes the node before it returns. Fails with
  // kLiteRtStatusErrorFileIO if a streamed buffer is in no file or its file
  // is truncated. Also keeps the weight streaming nodes out of what the
  // compilation cache key depends on. No-op for a model without streamed
  // buffers.
  litert::Expected<void> PublishWeightStreamSources(LiteRtModelT& model,
                                                    LiteRtOptions options);

  // Whether `external_buffer_id` is a streamed buffer that this model does
  // not map up front.
  bool IsUnmappedStreamedBuffer(uint32_t external_buffer_id) const;
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

#if !defined(LITERT_DISABLE_NPU)
  // Applies the plugins to the model and caches the compiled model if
  // compilation caching is enabled. Returns true if the compiled model is
  // initialized from the plugins, false otherwise. Returns the error of the
  // plugins when they failed and the model is not to be run without them
  // (litert::internal::CheckFallbackAfterPluginFailure).
  litert::Expected<bool> ApplyPluginsWithCaching(
      LiteRtModelT& model, LiteRtHwAcceleratorSet hw_accelerators,
      LiteRtOptionsT& options, LiteRtEnvironmentT& env);

  // Takes ownership of `serialized` and builds the FlatBuffer model from it.
  litert::Expected<void> SetSerializedModel(
      litert::OwningBufferRef<uint8_t> serialized);

  // Initializes the compiled model after a compiler plugin failed and left
  // `model`, which was pruned to `selected_signature_keys`, modified: a fresh
  // copy of the original FlatBuffer of `model` is pruned the same way and
  // serialized.
  litert::Expected<void> InitializeFromPrunedOriginalModel(
      LiteRtModelT& model,
      const std::vector<std::string>& selected_signature_keys);

  // Tries to load the model from the cache. Returns true if the model is loaded
  // from the cache, false otherwise.
  bool TryLoadingFromCache(
      litert::internal::CompilationCache::CacheKey cache_key,
      absl::string_view model_name = "");
#endif  // !defined(LITERT_DISABLE_NPU)

  // The environment associated with the compiled model.
  LiteRtEnvironmentT* env_;

  // NOTE: Any fields that must be destroyed after the TFL interpreter
  // is destroyed must be listed before field interp_.

  // File system hints about the originating model location.
  std::optional<std::string> model_directory_;

  litert::OwningBufferRef<uint8_t> model_buf_;
#if !defined(LITERT_DISABLE_NPU)
  std::optional<LiteRtModelT::Ptr> cached_model_;
  // Set when a compiler plugin failed after mutating the incoming model and
  // we fell back to the original FlatBuffer.
  bool jit_model_invalidated_ = false;
  // From the runtime options: a failure of the compiler plugins fails the
  // creation of the compiled model instead of running the model without them.
  bool fail_on_compiler_plugin_error_ = false;
#endif  // !defined(LITERT_DISABLE_NPU)
  // Flatbuffer model should outlive the interp_.
  std::unique_ptr<::tflite::FlatBufferModel> fb_model_;
  // Subgraph call graph of the model `fb_model_` was built from, if known.
  // Recorded only if `record_call_graph_` (NPU with selected signatures).
  std::optional<litert::internal::SubgraphCallGraph> fb_call_graph_;
  bool record_call_graph_ = false;
  // "Add" mode shape specializations, only set while the model is created.
  std::shared_ptr<
      const std::vector<litert::internal::SubgraphWithSpecializedShapes>>
      shape_specializations_;

  // If JIT compilation hasn't happened, the flatbuffer fd belongs to the
  // incoming literal model. If JIT compilation has happened, the fd belongs to
  // a newly serialized flatbuffer owned by the compiled model. If the model is
  // loaded from the cache, the fd belongs to the cached flatbuffer.
  int fb_model_fd_ = -1;
  size_t fb_model_file_offset_ = 0;
  // Size of the flatbuffer model. Note that this is only available when
  // fb_model_fd_ refers to a file.
  size_t fb_model_size_ = 0;
  // How the memory backing fb_model_ was allocated (file-backed mmap vs. host
  // memory). Forwarded to delegates through the ExternalLiteRtBufferContext.
  LiteRtModelAllocationType fb_model_allocation_type_ =
      kLiteRtModelAllocationTypeUnknown;

#if !defined(LITERT_DISABLE_NPU)
  // The compilation cache used to store the compiled model. If the model is
  // found in the cache, the compiled model will be loaded from the cache.
  // Otherwise, the compiled model will be compiled and saved to the cache.
  std::optional<litert::internal::CompilationCache> compilation_cache_;
  std::vector<litert::internal::CompilerPlugin> maybe_compiled_plugins_;
  std::optional<litert::internal::ApplyPluginsResult> apply_plugins_result_;
#endif  // !defined(LITERT_DISABLE_NPU)

  std::vector<Delegate> delegates_;
#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
  // The loader that manages external weight metadata and bindings.
  std::unique_ptr<weight_loader::WeightLoader> weight_loader_owned_;
  // It may point to weight_loader_owned_ or the weight loader owned by the
  // client. If there are no external weights to use, this will be nullptr.
  weight_loader::WeightLoader* weight_loader_ = nullptr;
  // Where the streamed external buffers of the model are in files. Null if
  // the model has none, or runs on the CPU only (which maps them). Owns the
  // payload of the opaque node that Create() attaches for its duration.
  std::unique_ptr<litert::internal::WeightStreamSources> weight_stream_sources_;
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

  std::vector<std::unique_ptr<litert::internal::CustomOpDispatcher>>
      custom_op_dispatchers_;

  // The ExternalLiteRtBufferContext used to register tensor buffers with
  // Delegates.
  // Note: The ExternalLiteRtBufferContext must be destroyed after the
  // Interpreter.
  std::unique_ptr<LiteRtExternalLiteRtBufferContextT> buffer_context_;

  // Zero-filled host buffers the runtime binds to input tensors for which the
  // caller passed nullptr in Run(). See GetBufferForUnboundInput().
  // Note: These buffers must be destroyed after the Interpreter.
  absl::flat_hash_map<TfLiteTensorIdentifier, LiteRtTensorBufferPtr>
      unbound_input_buffers_;

  // The TFL interpreter.
  std::unique_ptr<::tflite::Interpreter> interp_;

  // NOTE: List below TFL interpreter related objects used to run the
  // model. Note that these fields will be destroyed before the TFL interpreter
  // is destroyed.

  std::vector<const std::string*> signature_keys_;
  // All subgraphs when no signature selection is configured; otherwise the
  // deduplicated signature root set. Transitive expansion is a follow-up.
  std::vector<int> active_subgraph_indices_;
  // Empty means every signature is active.
  absl::flat_hash_set<std::string> selected_signature_keys_;

  // The buffer requirement maps for CPU buffers. For delegates with CPU
  // buffers, they don't register TensorBufferRequirements. Instead, the
  // CompiledModel creates the TensorBufferRequirements and stores them
  // in this map.
  absl::flat_hash_map<TfLiteTensorIdentifier, LiteRtTensorBufferRequirementsPtr>
      cpu_buffer_requirements_;

  // Map from signature key to SignatureRunner. This is used to lazy calling
  // GetSignatureRunner() which is expensive.
  absl::flat_hash_map<std::string, tflite::SignatureRunner*> signature_runners_;

  // Map to track which signature needs allocation.
  absl::flat_hash_map<const tflite::SignatureRunner*, bool>
      signature_needs_allocation_;

  // The tensor buffers of a signature's last run, kept when another run of
  // the same buffers needs none of Run()'s buffer registration: every buffer
  // is registered with the backend in `buffer_context_`, which holds a
  // reference to it, as the only buffer of its tensor, and the run succeeded.
  struct BoundRun {
    std::vector<LiteRtTensorBuffer> inputs;
    std::vector<LiteRtTensorBuffer> outputs;
    // The registration epoch of `buffer_context_` when the run registered
    // them, which no later registration has changed while the record holds.
    uint64_t registration_epoch = 0;
  };
  absl::flat_hash_map<const tflite::SignatureRunner*, BoundRun> bound_runs_;

  // See buffer_registration_passes().
  uint64_t buffer_registration_passes_ = 0;

  // Model-level scheduling info overrides (bitmask in `fields_mask` indicates
  // which fields are set).
  LiteRtSchedulingInfo model_scheduling_info_{};

  // Owns model-level debug feature id storage when configured through
  // `SetSchedulingInfo`.
  std::string model_debug_feature_id_;



  // The set of CPU Tensors. This is used to manage TensorBufferRequirements
  // for shared CPU Tensors.
  absl::flat_hash_set<TfLiteTensorIdentifier> cpu_tensors_;

  // The set of tensors that currently have a caller-supplied TensorBuffer
  // registered in `buffer_context_` via `RegisterBuffer()`.
  absl::flat_hash_set<TfLiteTensorIdentifier> user_registered_buffers_;

  // The profiler used by the compiled model. This is used to forward the
  // profiler events to the TFLite interpreter.
  LiteRtProfilerT* profiler_ = nullptr;

  // The error reporter used by the compiled model
  std::unique_ptr<tflite::ErrorReporter> error_reporter_;

  // Cancellation support
  bool (*check_cancelled_func_)(void*) = nullptr;
  absl::AnyInvocable<bool()> check_cancelled_func_cpp_;

  // Indicates whether the model is fully delegated on GPU or NPU.
  bool non_cpu_fully_delegated_ = false;

  // Delegation metrics for the compiled model.
  DelegationMetrics delegation_metrics_ = {};

  // Owns dynamically created TfLiteRegistration objects for TfLiteOperator.
  std::vector<std::unique_ptr<TfLiteRegistration>> owned_tflite_registrations_;

  // Duration of the last native inference in nanoseconds (-1 if none or
  // failed).
  std::atomic<int64_t> last_inference_duration_nanos_{-1};
};

#endif  // ODML_LITERT_LITERT_RUNTIME_COMPILED_MODEL_H_
