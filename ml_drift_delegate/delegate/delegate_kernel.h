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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DELEGATE_KERNEL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DELEGATE_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/blocking_counter.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/graph_adapter.h"
#include "ml_drift_delegate/delegate/subgraph_constant_info.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/core/c/common.h"
#include "tflite/delegates/serialization.h"

namespace litert::ml_drift {

class DelegateKernel {
 public:
  virtual ~DelegateKernel();

  virtual absl::Status Dispatch(TfLiteContext* context);

  const std::vector<int64_t>& GetInputIndices() const { return input_indices_; }

  const std::vector<int64_t>& GetOutputIndices() const {
    return output_indices_;
  }

  // Returns true if there are any quantized tensors in the model.
  bool HasQuantizedTensors() const { return !quant_conversion_map_.empty(); }

  // Calls the delegate to get the list of tensors that need to be temporarily
  // storage. It's usually needed for quantized tensors. And it's eventually
  // stored in TfLiteNode::temporaries.
  absl::Status GetRequiredTemporaries(TfLiteContext* context, TfLiteNode* node,
                                      TfLiteIntArray** temporaries_array_ptr);

  // Dequantizes the input tensors using `quant_conversion_map_`.
  absl::Status DequantizeInputs(TfLiteContext* context);

  // Quantizes the output tensors using `quant_conversion_map_`.
  absl::Status QuantizeOutputs(TfLiteContext* context);

  // Initializes the delegate kernel. This method is called by the Create()
  // method of the derived classes.
  absl::Status Initialize(TfLiteContext* context,
                          const TfLiteDelegateParams* delegate_params);

  // Returns true if the delegate is running in benchmark mode.
  bool IsBenchmarkMode() const {
    return delegate_data_->options->litert_benchmark_mode;
  }

  // Returns true if the delegate is hinting waiting for completion.
  bool IsWaitingForCompletionHinted() const {
    return delegate_data_->options->hint_waiting_for_completion;
  }

  GpuBackend* backend() const { return backend_; }

 protected:
  // Updates create_info with the delegate's external I/O tensors.
  // For the GraphFloat32 path, the canonical BHWC shape/dtype for each I/O
  // tensor is supplied via input_tensor_refs/output_tensor_refs (aligned
  // element-wise with input_indices_/output_indices_), taken from the graph's
  // inferred Value shapes. The IrModel path has no GraphFloat32 Value objects
  // and passes empty vectors, in which case shapes are derived from the
  // TfLiteTensor. Used external tensors are added to external_tensor_ids_.
  virtual absl::Status UpdateCreateInfoWithExternalTensors(
      TfLiteContext* context, ::ml_drift::CreateGpuModelInfo& create_info,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&
          input_tensor_refs,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&
          output_tensor_refs,
      const absl::flat_hash_set<::ml_drift::ValueId>&
          preserved_fp32_values) = 0;

  // Returns true if the given id is an external shared constant tensor.
  bool IsExternalSharedConstantTensor(::ml_drift::ValueId id) {
    return (external_shared_constant_tensor_ids_.find(id) !=
            external_shared_constant_tensor_ids_.end());
  }

  // Returns storage type for GraphFloat32 creation.
  ::ml_drift::TensorStorageType GetStorageType() const {
    if (delegate_data_ != nullptr &&
        delegate_data_->options->use_buffer_storage_type) {
      return ::ml_drift::TensorStorageType::kBuffer;
    }
    auto type = backend_->GetFastestStorageType();
    return type.ok() ? *type : ::ml_drift::TensorStorageType::kBuffer;
  }

  // Returns the effective storage type that will be used for `tensor`.
  // Checks registered external GPU tensors via `tensor.buffer_handle` (used by
  // TfLite delegate subclasses); subclasses may override for per-tensor name
  // pattern rules.
  virtual ::ml_drift::TensorStorageType GetEffectiveStorageType(
      const TfLiteTensor& tensor) const {
    if (delegate_data_ != nullptr &&
        tensor.buffer_handle != kTfLiteNullBufferHandle &&
        tensor.buffer_handle >= 0) {
      const auto handle = static_cast<size_t>(tensor.buffer_handle);
      if (handle < delegate_data_->external_mutable_tensors.size() &&
          delegate_data_->external_mutable_tensors[handle] != nullptr) {
        return delegate_data_->external_mutable_tensors[handle]
            ->GetDescriptor()
            .GetStorageType();
      }
      if (handle < delegate_data_->external_immutable_tensors.size() &&
          delegate_data_->external_immutable_tensors[handle] != nullptr) {
        return delegate_data_->external_immutable_tensors[handle]
            ->GetDescriptor()
            .GetStorageType();
      }
    }
    return GetStorageType();
  }

  // Checks that an inference context just restored from a program-cache entry
  // actually describes the model that was parsed in this process.
  //
  // The cache key cannot cover everything that determines how tensor ids are
  // assigned, so a lookup can hit an entry that was written by a run whose
  // model differed. Such an entry deserializes cleanly but allocates its GPU
  // tensors under the *writing* run's ids, and every later lookup of an id the
  // reading run expects silently misses. Subclasses override this to fail the
  // restore in that case so the caller can fall back to compiling the graph.
  //
  // Returns OkStatus by default; the base class dereferences no tensors.
  virtual absl::Status ValidateRestoredInferenceContext() {
    return absl::OkStatus();
  }

 private:
  // Initializes the delegate kernel using the legacy GraphFloat32 pipeline
  // (the default, non-IrModel path). Called by Initialize().
  absl::Status InitializeGraphFloat32(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params);

  // Returns true iff `tflite_tensor_idx` is a valid tensor in `context` whose
  // effective GPU storage type is `kBuffer`.
  bool IsBufferStorageTensor(const TfLiteContext* context,
                             int tflite_tensor_idx) const;

  // Initializes external shared constant tensors.
  // Note: This is only called when `enable_constant_tensors_sharing` is true.
  absl::Status InitializeExternalSharedConstantTensors(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      const SharedConstTensorsMap& shared_tensors,
      std::unique_ptr<::ml_drift::GraphAdapter> graph_adapter,
      ::ml_drift::CreateGpuModelInfo& create_info);

  // Returns false if serialization prerequisites are not initialized. Otherwise
  // initializes the serialization params and returns true.
  bool ReadFromSerializedData();

  // Builds the GPU model, while preparing weights on GPU. This will be used
  // when convert_weights_on_gpu is enabled.
  absl::Status GraphToGpuModelWithGpuConverters(
      const ::ml_drift::GraphFloat32& graph,
      ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::GpuModel* gpu_model, LiteRtOpSelector& op_selector);

  // Computes the program-cache fingerprint contribution of the delegate
  // options. Every option that can change the structure of the resulting
  // GpuModel -- its node set, its tensor set, or its tensor storage classes --
  // must be included here, otherwise a cache entry built with one
  // configuration can be restored for another. The restored context would then
  // be missing tensor ids that the freshly parsed model still lists in
  // `output_ids_`, and `GetSpatialTensor()` would fail to find them.
  //
  // Shared by both the GraphFloat32 and the IrModel initialization paths so
  // that the two cannot disagree on what identifies a cache entry.
  std::string ComputeOptionsFingerprint() const;

  // Computes the 64-bit program-cache key for a delegated subgraph partition.
  // Subgraph 0 preserves the existing key format unchanged (no cache churn for
  // single-subgraph models); subgraphs with index > 0 incorporate subgraph
  // index and name so distinct subgraphs with identical topology and tensor
  // sizes never collide. Shared by both GraphFloat32 and IrModel paths.
  //
  // Note: Callers pruning a multi-subgraph model to a subset of signatures
  // (e.g., `PruneModelToSignatures`, which compacts the retained subgraph down
  // to index 0) must scope `model_token` per pruned signature set; otherwise a
  // pruned peer subgraph at index 0 bypasses the `|sg:...` suffix and can
  // collide with the original subgraph 0 entry.
  //
  // Fails if `context` has a subgraph that cannot be read; a null `context` or
  // one without a subgraph gets the key without a suffix.
  absl::StatusOr<uint64_t> ComputeProgramCacheFingerprint(
      TfLiteContext* context,
      const TfLiteDelegateParams* delegate_params) const;

  friend class DelegateKernelTestPeer;

  // Fills `subgraph_constants_` for the subgraph behind `context`.
  //
  // If the source is SubgraphConstantInfoSource::kNone it reads nothing: it
  // fails with FailedPrecondition when a weight loader is set, and otherwise
  // turns off constant tensor sharing and the program cache. If the read
  // itself fails, it fails with Internal when constant tensor sharing is on or
  // a weight loader is set, and otherwise turns off the program cache. It logs
  // a warning when it turns off something that was in use.
  absl::Status ReadSubgraphConstants(TfLiteContext* context);

  // Restores inference context from the serialized data.
  absl::Status InitInferenceContextFromSerializedData(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::GraphFloat32* graph, LiteRtOpSelector& op_selector);

  // Builds inference context from the graph.
  absl::Status InitInferenceContextFromGraph(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::GraphFloat32* graph, LiteRtOpSelector& op_selector,
      std::vector<uint8_t>* serialized_model);

  // Initializes the inference context `ctx_`. If the model has been serialized,
  // restores the inference context from the serialized data. Otherwise,
  // initializes the inference context from the graph.
  absl::Status InitInferenceContext(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::GraphFloat32* graph);

  // ---- IrModel path (selected at runtime via options->use_ir_model). ----
  // These mirror the GraphFloat32 helpers above but operate on an IrModel and
  // the IrModel-specific op selector.
  absl::Status InitializeIrModel(TfLiteContext* context,
                                 const TfLiteDelegateParams* delegate_params);

  absl::Status IrModelToGpuModelWithGpuConverters(
      ::ml_drift::ir::IrModel* model,
      ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::GpuModel* gpu_model, ir::LiteRtOpSelector* op_selector);

  absl::Status InitInferenceContextFromSerializedData(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::ir::IrModel* model, ir::LiteRtOpSelector* op_selector);

  absl::Status InitInferenceContextFromGraph(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::ir::IrModel* model, ir::LiteRtOpSelector* op_selector,
      std::vector<uint8_t>* serialized_model);

  absl::Status InitInferenceContext(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::ir::IrModel* model);

  // Computes the 64-bit external weight-cache identifier for a delegated
  // subgraph partition, incorporating constant/external buffer IDs across all
  // subgraph tensors so peer subgraphs with identical topology and tensor
  // sizes but distinct weights do not collide. Fails if `context` has a
  // subgraph that cannot be read.
  absl::StatusOr<uint64_t> ComputeExternalWeightCacheIdentifier(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      bool prepare_weights_in_batches) const;

  // Creates a new SerializationWeightCache and returns it. If the serialization
  // is disabled, it will return a nullptr. If there is an error, it will return
  // the error status.
  absl::StatusOr<::ml_drift::SerializationWeightCache*>
  TryInitializingExternalTensorsSerialization(
      TfLiteContext* context, const TfLiteDelegateParams* delegate_params,
      bool prepare_weights_in_batches);

  // Cleans up the external tensors serialization cache. If the cache was never
  // initialized, this is a no-op.
  absl::Status CleanupExternalTensorsSerialization(
      ::ml_drift::SerializationWeightCache* shared_memory_serialization_cache);

  // Profiles the current dispatch and records per-op timings, static dispatch
  // metadata, and GPU tensor memory totals in `context`'s profiler.
  absl::Status ProfileDispatch(TfLiteContext* context);

 protected:
  // MlDriftDelegateData referenced by delegate->data_.
  MlDriftDelegateData* delegate_data_;

  std::vector<int64_t> input_indices_;
  std::vector<int64_t> output_indices_;
  std::vector<::ml_drift::ValueId> output_ids_;
  std::vector<::ml_drift::ValueId> input_ids_;

  GpuBackend* backend_ = nullptr;
  bool is_opencl_backend_ = false;
  std::unique_ptr<GpuInferenceContext> ctx_;

  // Set of external tensor ids. It's updated by
  // InitializeExternalSharedConstantTensors().
  absl::flat_hash_set<::ml_drift::ValueId> external_tensor_ids_;

 private:
  // Ordered set of external shared constant tensor ids.
  std::set<::ml_drift::ValueId> external_shared_constant_tensor_ids_;
  // Conversion context holds converted weights Tensors.
  std::unique_ptr<GpuInferenceContext> conversion_context_;
  // # of weights being converted on GPU. Dispatch must be called after all
  // weights are converted.
  std::unique_ptr<absl::BlockingCounter> weights_converting_;
  // Object needed for the model serialization. It is initialized in
  // InitInferenceContext().
  std::unique_ptr<tflite::delegates::Serialization> serialization_;
  // Map the tensor index of each originally quantized (8-bit) tensor to its
  // float version added in model_builder.
  absl::flat_hash_map<int, int> quant_conversion_map_;
  // Lazily allocated process-unique ID tagging this kernel's profiler events.
  std::optional<int64_t> kernel_id_;
  // Constant buffer ids, external buffer ids, index and name of the delegated
  // subgraph, read in Initialize(). Backends and the external weight reader
  // keep pointers into it, so it lives as long as the kernel. The two cache key
  // functions read the context they are given again instead.
  std::optional<SubgraphConstantInfo> subgraph_constants_;
};

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DELEGATE_KERNEL_H_
