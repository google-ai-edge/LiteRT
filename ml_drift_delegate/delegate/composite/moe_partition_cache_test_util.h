// Copyright 2026 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_PARTITION_CACHE_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_PARTITION_CACHE_TEST_UTIL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"
#include "ml_drift_delegate/delegate/delegate_kernel.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/graph_adapter.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

// Exercise the real partition cache with a modeled Metal device on any host.
// Forward initialization through the delegate's normal cache entry points.
class DelegateKernelTestPeer : public DelegateKernel {
 public:
  DelegateKernelTestPeer(MlDriftDelegateData* data, GpuBackend* backend) {
    delegate_data_ = data;
    backend_ = backend;
  }
  void SetSharedConstantIds(const std::set<::ml_drift::ValueId>& ids) {
    external_shared_constant_tensor_ids_ = ids;
  }
  using DelegateKernel::ComputeOptionsFingerprint;
  using DelegateKernel::InitInferenceContext;

 private:
  absl::Status UpdateCreateInfoWithExternalTensors(
      TfLiteContext*, ::ml_drift::CreateGpuModelInfo&,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&,
      const absl::flat_hash_set<::ml_drift::ValueId>&) override {
    return absl::UnimplementedError("unused");
  }
};

namespace testing {
class CacheTestBackend final : public GpuBackend {
 public:
  explicit CacheTestBackend(::ml_drift::GpuInfo gpu) : gpu_(std::move(gpu)) {}
  absl::string_view GetBackendName() override {
    return gpu_.IsApiMetal()    ? "Metal"
           : gpu_.IsApiWebGpu() ? "WebGPU"
                                : "OpenCL";
  }
  absl::StatusOr<::ml_drift::GpuInfo> GetInfo() override {
    ++info_reads;
    return gpu_;
  }
  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> RestoreInferenceContext(
      const ::ml_drift::CreateGpuModelInfo&,
      absl::Span<const uint8_t> bytes) override {
    if (expect_serialized) {
      outputs.clear();
      if (bytes.size() % sizeof(::ml_drift::ValueId) != 0) {
        return absl::DataLossError("Incomplete output ID");
      }
      for (size_t i = 0; i < bytes.size(); i += sizeof(::ml_drift::ValueId)) {
        ::ml_drift::ValueId id;
        std::memcpy(&id, bytes.data() + i, sizeof(id));
        outputs.insert(id);
      }
    } else {
      EXPECT_EQ(std::string(bytes.begin(), bytes.end()), "main entry");
    }
    ++restores;
    return std::unique_ptr<GpuInferenceContext>();
  }
  absl::StatusOr<std::unique_ptr<GpuInferenceContext>>
  CreateMoeDecodeInferenceContext(const ::ml_drift::CreateGpuModelInfo& info,
                                  ::ml_drift::GpuModel& model) override {
    ++selected_contexts;
    return GpuBackend::CreateMoeDecodeInferenceContext(info, model);
  }
  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> CreateInferenceContext(
      const ::ml_drift::CreateGpuModelInfo&, ::ml_drift::GpuModel& model,
      std::vector<uint8_t>* serialized, bool may_share) override {
    EXPECT_EQ(
        expect_decode,
        std::any_of(model.nodes.begin(), model.nodes.end(), [](const auto& n) {
          return n.name == "moe_decode_gate_up";
        }));
    const bool folded =
        std::any_of(model.nodes.begin(), model.nodes.end(), [](const auto& n) {
          return n.name == "moe_decode_gate_up" && n.outputs.size() == 3;
        });
    EXPECT_EQ(folded, expect_fold);
    EXPECT_EQ(may_share, !expect_decode);
    EXPECT_EQ(serialized != nullptr, expect_serialized);
    if (pipeline_limit > 0 && expect_decode) {
      EXPECT_FALSE(model.const_tensors.empty());
      ++fresh;
      expect_decode = false;
      expect_fold = false;
      return WithMoeDecodeTuningStatus([&] {
        for (const auto& node : model.nodes) {
          if (node.name != "moe_decode_gate_up") continue;
          std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
          node.gpu_operation->GetPossibleDispatches(
              ::ml_drift::TuningType::kFast, gpu_, {0, pipeline_limit},
              &dispatches);
          EXPECT_TRUE(dispatches.empty());
        }
        return absl::NotFoundError("No dispatch parameters");
      });
    }
    outputs.clear();
    for (const auto& entry : model.output_ids_and_refs)
      outputs.insert(entry.first);
    ++fresh;
    if (serialized) {
      for (const ::ml_drift::ValueId id : outputs) {
        const auto* begin = reinterpret_cast<const uint8_t*>(&id);
        serialized->insert(serialized->end(), begin, begin + sizeof(id));
      }
    }
    program = std::move(model);
    return std::unique_ptr<GpuInferenceContext>();
  }
  ::ml_drift::GpuModel program;
  std::set<::ml_drift::ValueId> outputs;
  bool expect_serialized = false;
  bool expect_decode = true;
  bool expect_fold = false;
  int info_reads = 0;
  int fresh = 0;
  int selected_contexts = 0;
  int pipeline_limit = 0;
  int restores = 0;

 private:
  ::ml_drift::GpuInfo gpu_;

  absl::string_view GetSerializedDataPrefix() override { return {}; }
  absl::StatusOr<::ml_drift::TensorStorageType> GetFastestStorageType()
      override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<GpuMemoryHandle> GetGpuMemoryAllocated(
      const GpuTensorBufferPtr& tensor_buffer) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<GpuEventHandle> GetGpuEventAssociated(
      const GpuTensorBufferPtr& tensor_buffer) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status AssociateGpuEvent(GpuEventHandle event, LiteRtEnvironment env,
                                 GpuTensorBufferPtr& tensor_buffer) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status WaitForCompletion() override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<GpuBufferRequirements> GetGpuBufferRequirements(
      ::ml_drift::TensorStorageType used_storage_type,
      ::ml_drift::DataType data_type) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<GpuBufferRequirements>
  GetGpuBufferRequirementsForNonExternalTensors() override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<::ml_drift::SharedMemoryManager>>
  CreateSharedMemoryManager(
      const ::ml_drift::CreateGpuModelInfo& create_info,
      std::unique_ptr<::ml_drift::GraphAdapter> graph_adapter,
      TfLiteContext* context, MlDriftDelegateData& delegate_data,
      ::ml_drift::SerializationWeightCache* serialization_cache) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::vector<
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>>>
  GetBatchesForWeightsPreparation(::ml_drift::WeightsManager* weights_manager,
                                  size_t total_shared_tensor_size) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatch(
      ::ml_drift::WeightsManager* weights_manager,
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>&
          op_infos) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatches(::ml_drift::WeightsManager* weights_manager,
                          size_t total_shared_tensor_size) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<GpuTensorWrapper>> CreateTensorWrapper(
      const ::ml_drift::TensorDescriptor& desc,
      GpuMemoryHandle gpu_memory) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status ReadSpatialTensorToDescriptor(
      ::ml_drift::GpuSpatialTensor& tensor,
      ::ml_drift::TensorDescriptor& desc) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status ReadSpatialTensorData(::ml_drift::GpuSpatialTensor& tensor,
                                     absl::Span<uint8_t> dst) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status UpdateSpatialTensor(
      ::ml_drift::GpuSpatialTensor* tensor,
      const ::ml_drift::TensorDescriptor& desc, size_t page_adjusted_offset,
      ReleaseDataCallback release_data_callback) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status ReleaseSpatialTensorMemory(
      ::ml_drift::GpuSpatialTensor* tensor) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBuffer(
      GpuMemoryHandle gpu_memory) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBufferWithSize(
      ::ml_drift::DataType data_type, size_t size, bool input) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<Tensor2BufferConverter>>
  CreateTensor2BufferConverter(
      const ::ml_drift::TensorDescriptor& src_desc,
      const ::ml_drift::BufferDescriptor& dst_desc) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<Buffer2TensorConverter>>
  CreateBuffer2TensorConverter(
      const ::ml_drift::BufferDescriptor& src_desc,
      const ::ml_drift::TensorDescriptor& dst_desc) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForIntermediateTensors()
      const override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForConstantTensors()
      const override {
    return absl::UnimplementedError("unused");
  }
};

}  // namespace testing
}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_MOE_PARTITION_CACHE_TEST_UTIL_H_
