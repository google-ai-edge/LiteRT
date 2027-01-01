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

#include "ml_drift_delegate/delegate/delegate_kernel.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17)
#include <memory>
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <unordered_map>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_generated.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_tflite_context_info.h"
#include "litert/c/litert_common.h"
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/delegate_utils.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/precision.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/graph_adapter.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"
#include "ml_drift_delegate/delegate/tflite_profile.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "weight_loader/external_weight_loader_litert.h"
#include "tflite/c/c_api_types.h"
#include "tflite/core/api/profiler.h"
#include "tflite/core/c/common.h"
#include "tflite/core/subgraph.h"
#include "tflite/delegates/serialization.h"
#include "tflite/interpreter.h"
#include "tflite/interpreter_builder.h"
#include "tflite/kernels/register.h"
#include "tflite/model_builder.h"
#include "tflite/schema/schema_generated.h"
#include "tflite/version.h"

namespace litert::ml_drift {

class DelegateKernelTestPeer {
 public:
  static std::string ComputeOptionsFingerprint(const DelegateKernel& kernel) {
    return kernel.ComputeOptionsFingerprint();
  }
  static uint64_t ComputeProgramCacheFingerprint(
      const DelegateKernel& kernel, TfLiteContext* context,
      const TfLiteDelegateParams* delegate_params) {
    return kernel.ComputeProgramCacheFingerprint(context, delegate_params)
        .value();
  }
  static uint64_t ComputeExternalWeightCacheIdentifier(
      const DelegateKernel& kernel, TfLiteContext* context,
      const TfLiteDelegateParams* delegate_params) {
    return kernel
        .ComputeExternalWeightCacheIdentifier(
            context, delegate_params, /*prepare_weights_in_batches=*/false)
        .value();
  }
  static absl::StatusOr<uint64_t> TryComputeProgramCacheFingerprint(
      const DelegateKernel& kernel, TfLiteContext* context,
      const TfLiteDelegateParams* delegate_params) {
    return kernel.ComputeProgramCacheFingerprint(context, delegate_params);
  }
  static absl::StatusOr<uint64_t> TryComputeExternalWeightCacheIdentifier(
      const DelegateKernel& kernel, TfLiteContext* context,
      const TfLiteDelegateParams* delegate_params) {
    return kernel.ComputeExternalWeightCacheIdentifier(
        context, delegate_params, /*prepare_weights_in_batches=*/false);
  }
  static absl::Status ProfileDispatch(DelegateKernel& kernel,
                                      TfLiteContext* context) {
    return kernel.ProfileDispatch(context);
  }
};

namespace {

using ::testing::_;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Ne;
using ::testing::Not;

class ScopedTempDir {
 public:
  explicit ScopedTempDir(absl::string_view prefix) {
    static std::atomic<int> counter{0};
    path_ = std::filesystem::path(::testing::TempDir()) /
            absl::StrCat(prefix, "_",
                         counter.fetch_add(1, std::memory_order_relaxed));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    EXPECT_TRUE(std::filesystem::create_directories(path_, ec))
        << "Failed to create temp dir " << path_ << ": " << ec.message();
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  std::string path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

class FakeWeightLoader : public weight_loader::WeightLoader {
 public:
  explicit FakeWeightLoader(absl::flat_hash_map<uint32_t, uint32_t> canonical)
      : canonical_ids_(std::move(canonical)) {}

  absl::Span<const weight_loader::WeightInfo> GetWeightInfo() const override {
    return {};
  }
  LiteRtStatus PrepareAccess(const weight_loader::WeightAccessRequest&,
                             LiteRtEnvironmentT*) override {
    return kLiteRtStatusErrorUnsupported;
  }
  LiteRtStatus PrepareAccessForBuffer(uint32_t,
                                      const weight_loader::WeightAccessRequest&,
                                      LiteRtEnvironmentT*) override {
    return kLiteRtStatusErrorUnsupported;
  }
  const weight_loader::WeightInfo* FindWeightInfoByBuffer(
      uint32_t) const override {
    return nullptr;
  }
  uint32_t GetCanonicalExternalBufferId(
      uint32_t external_buffer_id) const override {
    if (const auto it = canonical_ids_.find(external_buffer_id);
        it != canonical_ids_.end()) {
      return it->second;
    }
    return external_buffer_id;
  }
  LiteRtStatus SetExternalWeightByBuffer(uint32_t,
                                         weight_loader::WeightAccess) override {
    return kLiteRtStatusErrorUnsupported;
  }
  const weight_loader::WeightAccess* GetExternalWeightByBuffer(
      uint32_t) const override {
    return nullptr;
  }
  LiteRtStatus DiscardExternalWeightByBuffer(uint32_t) override {
    return kLiteRtStatusErrorUnsupported;
  }
  LiteRtStatus ReleaseExternalWeightByBuffer(uint32_t) override {
    return kLiteRtStatusErrorUnsupported;
  }

 private:
  absl::flat_hash_map<uint32_t, uint32_t> canonical_ids_;
};

class FakeGpuSpatialTensor : public ::ml_drift::GpuSpatialTensor {
 public:
  explicit FakeGpuSpatialTensor(const ::ml_drift::TensorDescriptor& desc)
      : desc_(desc) {}

  int Width() const override { return desc_.GetBHWDCShape().w; }
  int Height() const override { return desc_.GetBHWDCShape().h; }
  int Depth() const override { return desc_.GetBHWDCShape().d; }
  int Channels() const override { return desc_.GetBHWDCShape().c; }
  int Slices() const override { return (Channels() + 3) / 4; }
  int Batch() const override { return desc_.GetBHWDCShape().b; }
  ::ml_drift::TensorDescriptor GetDescriptor() const override { return desc_; }

 private:
  ::ml_drift::TensorDescriptor desc_;
};

// Captures the GpuModel (both baked const_tensors / op args and bound external
// immutable tensors) produced by CreateInferenceContext or restored by
// RestoreInferenceContext so tests can assert exact cache hit/miss behavior
// and non-contamination across subgraphs without real GPU hardware.
class FakeGpuInferenceContext : public GpuInferenceContext {
 public:
  FakeGpuInferenceContext(
      std::vector<uint8_t> encoded_gpu_model,
      absl::flat_hash_map<::ml_drift::ValueId, ::ml_drift::GpuSpatialTensor*>
          external_immutable_tensors)
      : encoded_gpu_model_(std::move(encoded_gpu_model)),
        external_immutable_tensors_(std::move(external_immutable_tensors)) {}

  const std::vector<uint8_t>& encoded_gpu_model() const {
    return encoded_gpu_model_;
  }
  const absl::flat_hash_map<::ml_drift::ValueId, ::ml_drift::GpuSpatialTensor*>&
  external_immutable_tensors() const {
    return external_immutable_tensors_;
  }

  absl::StatusOr<::ml_drift::GpuSpatialTensor*> GetSpatialTensor(
      ::ml_drift::ValueId) override {
    return absl::UnimplementedError("");
  }
  absl::Status BindSpatialTensor(::ml_drift::ValueId,
                                 ::ml_drift::GpuSpatialTensor*) override {
    return absl::OkStatus();
  }
  absl::Status UploadWeightsOnWeb(
      weight_loader::WeightLoader*, const ::ml_drift::GpuModel&,
      const absl::flat_hash_map<::ml_drift::ValueId, ::ml_drift::ValueId>&,
      const absl::flat_hash_map<::ml_drift::ValueId, uint32_t>&,
      std::vector<::ml_drift::WeightsManager::UploadWeightsInfo>&) override {
    return absl::UnimplementedError("");
  }
  absl::Status WriteDataToWeightTensor(::ml_drift::ValueId,
                                       absl::Span<const uint8_t>) override {
    return absl::UnimplementedError("");
  }
  absl::Status ReadWeightTensorToDescriptor(
      ::ml_drift::ValueId, ::ml_drift::TensorDescriptor&) override {
    return absl::UnimplementedError("");
  }
  absl::Status Dispatch() override { return absl::OkStatus(); }
  absl::StatusOr<GpuEventHandle> GetPreDispatchEvent() override {
    return absl::NotFoundError("");
  }
  absl::StatusOr<GpuEventHandle> GetPostDispatchEvent(bool) override {
    return absl::NotFoundError("");
  }
  absl::Status WaitForEventsCompleted(absl::Span<GpuEventHandle>,
                                      bool) override {
    return absl::OkStatus();
  }
  absl::Status PreConvert(bool) override { return absl::OkStatus(); }
  absl::Status PostConvert(bool) override { return absl::OkStatus(); }
  absl::Status Profile(::ml_drift::ProfilingInfo& info) override {
    if (!profile_result_.ok()) {
      return profile_result_.status();
    }
    info = *profile_result_;
    return absl::OkStatus();
  }
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForIntermediateTensors()
      const override {
    return intermediate_bytes_;
  }
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForConstantTensors()
      const override {
    return constant_bytes_;
  }
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForExternalTensors()
      const override {
    return external_bytes_;
  }
  absl::Status ReportMemoryBenchmarkIfEnabled(
      const ::ml_drift::CreateGpuModelInfo&) override {
    return absl::OkStatus();
  }
  absl::Status SetCommandBufferHint(int) override { return absl::OkStatus(); }

  void SetProfileResult(absl::StatusOr<::ml_drift::ProfilingInfo> result) {
    profile_result_ = std::move(result);
  }
  void SetMemoryAllocated(absl::StatusOr<size_t> intermediate,
                          absl::StatusOr<size_t> constant,
                          absl::StatusOr<size_t> external) {
    intermediate_bytes_ = std::move(intermediate);
    constant_bytes_ = std::move(constant);
    external_bytes_ = std::move(external);
  }

 private:
  std::vector<uint8_t> encoded_gpu_model_;
  absl::flat_hash_map<::ml_drift::ValueId, ::ml_drift::GpuSpatialTensor*>
      external_immutable_tensors_;
  absl::StatusOr<::ml_drift::ProfilingInfo> profile_result_ =
      ::ml_drift::ProfilingInfo{};
  absl::StatusOr<size_t> intermediate_bytes_ = 0;
  absl::StatusOr<size_t> constant_bytes_ = 0;
  absl::StatusOr<size_t> external_bytes_ = 0;
};

class FakeGpuBackend : public GpuBackend {
 public:
  FakeGpuBackend() {
    gpu_info_.gpu_api = ::ml_drift::GpuApi::kOpenCl;
    gpu_info_.vendor = ::ml_drift::GpuVendor::kNvidia;
    gpu_info_.opencl_info.extensions.push_back("cl_khr_integer_dot_product");
    gpu_info_.opencl_info.supports_fp16 = true;
    gpu_info_.opencl_info.max_allocation_size = 256 * 1024 * 1024;
    gpu_info_.opencl_info.buffer_max_size = 256 * 1024 * 1024;
    gpu_info_.opencl_info.image2d_max_width = 16384;
    gpu_info_.opencl_info.image2d_max_height = 16384;
    gpu_info_.opencl_info.image_buffer_max_size = 65536;
    gpu_info_.opencl_info.max_work_group_size_x = 1024;
    gpu_info_.opencl_info.max_work_group_size_y = 1024;
    gpu_info_.opencl_info.max_work_group_size_z = 1024;
    gpu_info_.opencl_info.max_work_group_total_size = 1024;
  }

  absl::string_view GetBackendName() override { return "FakeGpu"; }
  absl::string_view GetSerializedDataPrefix() override { return "fake_gpu_"; }

  absl::StatusOr<::ml_drift::GpuInfo> GetInfo() override { return gpu_info_; }

  absl::StatusOr<::ml_drift::TensorStorageType> GetFastestStorageType()
      override {
    return ::ml_drift::TensorStorageType::kBuffer;
  }

  absl::StatusOr<GpuMemoryHandle> GetGpuMemoryAllocated(
      const GpuTensorBufferPtr&) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<GpuEventHandle> GetGpuEventAssociated(
      const GpuTensorBufferPtr&) override {
    return absl::UnimplementedError("");
  }
  absl::Status AssociateGpuEvent(GpuEventHandle, LiteRtEnvironment,
                                 GpuTensorBufferPtr&) override {
    return absl::UnimplementedError("");
  }
  absl::Status WaitForCompletion() override { return absl::OkStatus(); }
  absl::StatusOr<GpuBufferRequirements> GetGpuBufferRequirements(
      ::ml_drift::TensorStorageType, ::ml_drift::DataType) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<GpuBufferRequirements>
  GetGpuBufferRequirementsForNonExternalTensors() override {
    return absl::UnimplementedError("");
  }

  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> CreateInferenceContext(
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::GpuModel& gpu_model, std::vector<uint8_t>* serialized_model,
      bool /*may_share_memory_manager*/) override {
    ++create_count_;
    flatbuffers::FlatBufferBuilder builder;
    auto encoded = ::ml_drift::Encode(gpu_model, &builder);
    builder.Finish(encoded);
    std::vector<uint8_t> bytes(builder.GetBufferPointer(),
                               builder.GetBufferPointer() + builder.GetSize());
    if (serialized_model != nullptr) {
      *serialized_model = bytes;
    }
    return std::make_unique<FakeGpuInferenceContext>(
        std::move(bytes), create_info.external_immutable_tensors);
  }

  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> RestoreInferenceContext(
      const ::ml_drift::CreateGpuModelInfo& create_info,
      absl::Span<const uint8_t> serialized_model) override {
    flatbuffers::Verifier verifier(serialized_model.data(),
                                   serialized_model.size());
    if (!verifier.VerifyBuffer<::ml_drift::data::GpuModel>()) {
      return absl::DataLossError("Failed to verify serialized GpuModel.");
    }
    ::ml_drift::GpuModel decoded;
    auto status =
        ::ml_drift::Decode(flatbuffers::GetRoot<::ml_drift::data::GpuModel>(
                               serialized_model.data()),
                           &decoded);
    if (!status.ok()) {
      return status;
    }
    ++restore_count_;
    std::vector<uint8_t> bytes(serialized_model.begin(),
                               serialized_model.end());
    return std::make_unique<FakeGpuInferenceContext>(
        std::move(bytes), create_info.external_immutable_tensors);
  }

  absl::StatusOr<std::unique_ptr<::ml_drift::SharedMemoryManager>>
  CreateSharedMemoryManager(
      const ::ml_drift::CreateGpuModelInfo& create_info,
      std::unique_ptr<::ml_drift::GraphAdapter> graph_adapter,
      TfLiteContext* context,
      const std::unordered_map<size_t, size_t>* external_buffer_ids,
      MlDriftDelegateData& delegate_data,
      ::ml_drift::SerializationWeightCache* serialization_cache) override {
    ++shared_memory_manager_count_;
    has_external_buffer_ids_ = external_buffer_ids != nullptr;
    if (external_buffer_ids != nullptr) {
      external_buffer_ids_ = *external_buffer_ids;
    }
    return std::make_unique<::ml_drift::SharedMemoryManager>(
        gpu_info_, create_info, std::move(graph_adapter),
        [](::ml_drift::TensorDescriptor& td, size_t /*page_adjusted_offset*/,
           ReleaseDataCallback,
           std::unique_ptr<::ml_drift::GpuSpatialTensor>& out) {
          out = std::make_unique<FakeGpuSpatialTensor>(td);
          return absl::OkStatus();
        },
        context, GetBufferIdToSpatialTensorMap(delegate_data),
        GetQuantParamIdToSpatialTensorMap(delegate_data),
        /*has_prepacked_tflite_tensors=*/false, serialization_cache,
        /*madvise_original_tensors=*/false);
  }

  absl::StatusOr<std::vector<
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>>>
  GetBatchesForWeightsPreparation(::ml_drift::WeightsManager*,
                                  size_t) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatch(
      ::ml_drift::WeightsManager*,
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>&)
      override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatches(::ml_drift::WeightsManager*, size_t) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<std::unique_ptr<GpuTensorWrapper>> CreateTensorWrapper(
      const ::ml_drift::TensorDescriptor&, GpuMemoryHandle) override {
    return absl::UnimplementedError("");
  }
  absl::Status ReadSpatialTensorToDescriptor(
      ::ml_drift::GpuSpatialTensor&, ::ml_drift::TensorDescriptor&) override {
    return absl::UnimplementedError("");
  }
  absl::Status ReadSpatialTensorData(::ml_drift::GpuSpatialTensor&,
                                     absl::Span<uint8_t>) override {
    return absl::UnimplementedError("");
  }
  absl::Status UpdateSpatialTensor(::ml_drift::GpuSpatialTensor*,
                                   const ::ml_drift::TensorDescriptor&, size_t,
                                   ReleaseDataCallback) override {
    return absl::UnimplementedError("");
  }
  absl::Status ReleaseSpatialTensorMemory(
      ::ml_drift::GpuSpatialTensor*) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBuffer(
      GpuMemoryHandle) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBufferWithSize(
      ::ml_drift::DataType, size_t, bool) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<std::unique_ptr<Tensor2BufferConverter>>
  CreateTensor2BufferConverter(const ::ml_drift::TensorDescriptor&,
                               const ::ml_drift::BufferDescriptor&) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<std::unique_ptr<Buffer2TensorConverter>>
  CreateBuffer2TensorConverter(const ::ml_drift::BufferDescriptor&,
                               const ::ml_drift::TensorDescriptor&) override {
    return absl::UnimplementedError("");
  }
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForIntermediateTensors()
      const override {
    return 0;
  }
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForConstantTensors()
      const override {
    return 0;
  }

  int create_count() const { return create_count_; }
  int restore_count() const { return restore_count_; }
  // What the last CreateSharedMemoryManager() call was given.
  int shared_memory_manager_count() const {
    return shared_memory_manager_count_;
  }
  bool has_external_buffer_ids() const { return has_external_buffer_ids_; }
  const std::unordered_map<size_t, size_t>& external_buffer_ids() const {
    return external_buffer_ids_;
  }

 private:
  ::ml_drift::GpuInfo gpu_info_;
  int create_count_ = 0;
  int restore_count_ = 0;
  int shared_memory_manager_count_ = 0;
  bool has_external_buffer_ids_ = false;
  std::unordered_map<size_t, size_t> external_buffer_ids_;
};

class TestDelegateKernel : public DelegateKernel {
 public:
  const FakeGpuInferenceContext* fake_ctx() const {
    return static_cast<const FakeGpuInferenceContext*>(ctx_.get());
  }
  FakeGpuInferenceContext* mutable_fake_ctx() {
    return static_cast<FakeGpuInferenceContext*>(ctx_.get());
  }

 protected:
  absl::Status UpdateCreateInfoWithExternalTensors(
      TfLiteContext*, ::ml_drift::CreateGpuModelInfo&,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&,
      const absl::flat_hash_set<::ml_drift::ValueId>&) override {
    return absl::OkStatus();
  }
};

struct SubgraphSession {
  struct DelegateHolder {
    SubgraphSession* session = nullptr;
  };

  std::unique_ptr<MlDriftDelegateData> delegate_data;
  FakeGpuBackend* backend = nullptr;
  std::vector<TestDelegateKernel*> kernels;
  std::vector<std::unique_ptr<DelegateHolder>> holders;
  std::vector<std::unique_ptr<TfLiteDelegate>> delegates;

  // Stores the last kernel init status reported inside
  // `ModifyGraphWithDelegate`.
  absl::Status last_init_status = absl::OkStatus();

  absl::Status InitializeSubgraph(tflite::Interpreter& interpreter,
                                  int subgraph_index) {
    last_init_status = absl::OkStatus();
    auto holder =
        std::make_unique<DelegateHolder>(DelegateHolder{.session = this});
    auto delegate = std::make_unique<TfLiteDelegate>(TfLiteDelegateCreate());
    delegate->data_ = holder.get();
    delegate->Prepare = [](TfLiteContext* context,
                           TfLiteDelegate* d) -> TfLiteStatus {
      TfLiteIntArray* plan = nullptr;
      if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
        return kTfLiteError;
      }
      TfLiteIntArray* nodes_to_replace = TfLiteIntArrayCopy(plan);

      TfLiteRegistration reg = {};
      reg.init = [](TfLiteContext* ctx, const char* buffer,
                    size_t /*length*/) -> void* {
        const auto* params =
            reinterpret_cast<const TfLiteDelegateParams*>(buffer);
        auto* h_inner = static_cast<DelegateHolder*>(params->delegate->data_);
        // Temporarily swap delegate->data_ to MlDriftDelegateData* so
        // DelegateKernel::Initialize sees the real delegate data struct.
        TfLiteDelegateParams adjusted = *params;
        TfLiteDelegate adjusted_delegate = *params->delegate;
        adjusted_delegate.data_ = h_inner->session->delegate_data.get();
        adjusted.delegate = &adjusted_delegate;

        auto* kernel = new TestDelegateKernel();
        absl::Status status = kernel->Initialize(ctx, &adjusted);
        h_inner->session->last_init_status = status;
        if (!status.ok()) {
          delete kernel;
          return nullptr;
        }
        h_inner->session->kernels.push_back(kernel);
        return kernel;
      };
      reg.free = [](TfLiteContext*, void* buffer) {
        delete static_cast<TestDelegateKernel*>(buffer);
      };
      reg.prepare = [](TfLiteContext*, TfLiteNode*) { return kTfLiteOk; };
      reg.invoke = [](TfLiteContext*, TfLiteNode*) { return kTfLiteOk; };
      reg.custom_name = "TestMlDriftDelegate";

      TfLiteStatus status = context->ReplaceNodeSubsetsWithDelegateKernels(
          context, reg, nodes_to_replace, d);
      TfLiteIntArrayFree(nodes_to_replace);
      return status;
    };

    TfLiteDelegate* raw_delegate = delegate.get();
    holders.push_back(std::move(holder));
    delegates.push_back(std::move(delegate));

    TfLiteStatus status =
        interpreter.ModifyGraphWithDelegate(raw_delegate, {subgraph_index});
    if (!last_init_status.ok()) {
      return last_init_status;
    }
    if (status != kTfLiteOk) {
      return absl::InternalError(
          absl::StrCat("ModifyGraphWithDelegate failed: ", status));
    }
    return absl::OkStatus();
  }
};

SubgraphSession CreateSession(const std::string& cache_dir,
                              const std::string& model_token, bool use_ir_model,
                              bool enable_constant_tensors_sharing,
                              bool serialize_external_tensors) {
  SubgraphSession session;
  session.delegate_data = std::make_unique<MlDriftDelegateData>();
  session.delegate_data->options = std::make_unique<MlDriftDelegateOptions>();
  session.delegate_data->options->precision = MlDriftDelegatePrecision::kFp32;
  session.delegate_data->options->use_ir_model = use_ir_model;
  session.delegate_data->options->serialize_program_cache = true;
  session.delegate_data->options->allow_src_quantized_fc_conv_ops =
      enable_constant_tensors_sharing;
  session.delegate_data->options->enable_constant_tensors_sharing =
      enable_constant_tensors_sharing;
  session.delegate_data->options->serialize_external_tensors =
      serialize_external_tensors;
  session.delegate_data->serialization_dir = cache_dir;
  session.delegate_data->model_token = model_token;
  session.delegate_data->calculation_precision =
      ::ml_drift::CalculationsPrecision::kF32;
  auto backend = std::make_unique<FakeGpuBackend>();
  session.backend = backend.get();
  session.delegate_data->backend = std::move(backend);
  return session;
}

struct AddSubgraphSpec {
  std::string name;
  uint32_t const_buffer_idx;
};

// Builds a multi-subgraph FlatBuffer model where every subgraph computes
// `y = x + c` with identical `[1, 1, 1, N]` shapes and the configured constant
// buffer index and subgraph name.
std::vector<uint8_t> BuildMultiSubgraphAddModel(
    const std::vector<std::vector<float>>& const_buffers,
    const std::vector<AddSubgraphSpec>& specs) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes;
  opcodes.push_back(tflite::CreateOperatorCode(
      builder, /*deprecated_builtin_code=*/tflite::BuiltinOperator_ADD,
      /*custom_code=*/0, /*version=*/1, tflite::BuiltinOperator_ADD));

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));  // buffer 0: empty
  for (const auto& buf : const_buffers) {
    buffers.push_back(tflite::CreateBuffer(
        builder,
        builder.CreateVector(reinterpret_cast<const uint8_t*>(buf.data()),
                             buf.size() * sizeof(float))));
  }

  const int32_t num_elems =
      const_buffers.empty() ? 0 : static_cast<int32_t>(const_buffers[0].size());
  const std::vector<int32_t> shape = {1, 1, 1, num_elems};

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  for (const auto& spec : specs) {
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(shape), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString("x")));
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(shape), tflite::TensorType_FLOAT32,
        /*buffer=*/spec.const_buffer_idx, builder.CreateString("c")));
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(shape), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString("y")));

    auto add_opts =
        tflite::CreateAddOptions(builder, tflite::ActivationFunctionType_NONE)
            .Union();
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;
    ops.push_back(
        tflite::CreateOperator(builder, /*opcode_index=*/0,
                               builder.CreateVector(std::vector<int32_t>{0, 1}),
                               builder.CreateVector(std::vector<int32_t>{2}),
                               tflite::BuiltinOptions_AddOptions, add_opts));

    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors),
        builder.CreateVector(std::vector<int32_t>{0}),
        builder.CreateVector(std::vector<int32_t>{2}),
        builder.CreateVector(ops), builder.CreateString(spec.name)));
  }

  auto model = tflite::CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(opcodes),
      builder.CreateVector(subgraphs), builder.CreateString("multi_stage_add"),
      builder.CreateVector(buffers));
  builder.Finish(model, tflite::ModelIdentifier());
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// Builds a 2-subgraph FlatBuffer model where both subgraphs compute `y = x + c`
// with identical `[1, 1, 1, 4]` shapes and distinct constant buffers `c0`/`c1`.
std::vector<uint8_t> BuildTwoSubgraphAddModel(absl::Span<const float> c0,
                                              absl::Span<const float> c1) {
  return BuildMultiSubgraphAddModel(
      {std::vector<float>(c0.begin(), c0.end()),
       std::vector<float>(c1.begin(), c1.end())},
      {{.name = "stage_0", .const_buffer_idx = 1},
       {.name = "stage_1", .const_buffer_idx = 2}});
}

struct FcSubgraphSpec {
  std::string name;
  int seq_len;
  uint32_t weight_buffer_idx;
  uint32_t bias_buffer_idx;
};

// Builds a multi-subgraph quantized INT8 FULLY_CONNECTED FlatBuffer model.
// Each subgraph takes `[1, seq_len, kInChannels]` float32, multiplies by an
// INT8 per-channel affine-quantized `[kOutChannels, kInChannels]` weight matrix
// referenced by `weight_buffer_idx`, and adds a float32 `[kOutChannels]` bias
// referenced by `bias_buffer_idx`.
std::vector<uint8_t> BuildMultiSubgraphQuantFcModel(
    const std::vector<std::vector<uint8_t>>& raw_buffers,
    const std::vector<FcSubgraphSpec>& specs, int in_channels,
    int out_channels) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes;
  opcodes.push_back(tflite::CreateOperatorCode(
      builder,
      /*deprecated_builtin_code=*/tflite::BuiltinOperator_FULLY_CONNECTED,
      /*custom_code=*/0, /*version=*/1,
      tflite::BuiltinOperator_FULLY_CONNECTED));

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));  // buffer 0: empty
  for (const auto& raw : raw_buffers) {
    buffers.push_back(tflite::CreateBuffer(
        builder, builder.CreateVector(raw.data(), raw.size())));
  }

  std::vector<float> scales(out_channels, 0.25f);
  std::vector<int64_t> zero_points(out_channels, 0);

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  for (const auto& spec : specs) {
    const std::vector<int32_t> x_shape = {1, spec.seq_len, in_channels};
    const std::vector<int32_t> w_shape = {out_channels, in_channels};
    const std::vector<int32_t> b_shape = {out_channels};
    const std::vector<int32_t> y_shape = {1, spec.seq_len, out_channels};

    auto quant = tflite::CreateQuantizationParameters(
        builder, /*min=*/0, /*max=*/0, builder.CreateVector(scales),
        builder.CreateVector(zero_points), tflite::QuantizationDetails_NONE,
        /*details=*/0,
        /*quantized_dimension=*/0);

    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(x_shape), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString("x")));
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(w_shape), tflite::TensorType_INT8,
        /*buffer=*/spec.weight_buffer_idx, builder.CreateString("w"), quant));
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(b_shape), tflite::TensorType_FLOAT32,
        /*buffer=*/spec.bias_buffer_idx, builder.CreateString("b")));
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(y_shape), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString("y")));

    auto fc_opts = tflite::CreateFullyConnectedOptions(
                       builder, tflite::ActivationFunctionType_NONE,
                       tflite::FullyConnectedOptionsWeightsFormat_DEFAULT,
                       /*keep_num_dims=*/true)
                       .Union();
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;
    ops.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/0,
        builder.CreateVector(std::vector<int32_t>{0, 1, 2}),
        builder.CreateVector(std::vector<int32_t>{3}),
        tflite::BuiltinOptions_FullyConnectedOptions, fc_opts));

    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors),
        builder.CreateVector(std::vector<int32_t>{0}),
        builder.CreateVector(std::vector<int32_t>{3}),
        builder.CreateVector(ops), builder.CreateString(spec.name)));
  }

  auto model = tflite::CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(opcodes),
      builder.CreateVector(subgraphs), builder.CreateString("multi_stage_fc"),
      builder.CreateVector(buffers));
  builder.Finish(model, tflite::ModelIdentifier());
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

struct LoadedModel {
  std::unique_ptr<tflite::FlatBufferModel> model;
  std::unique_ptr<tflite::Interpreter> interpreter;
};

LoadedModel BuildInterpreter(const std::vector<uint8_t>& model_bytes) {
  LoadedModel loaded;
  loaded.model = tflite::FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());
  EXPECT_NE(loaded.model, nullptr);
  EXPECT_EQ(tflite::InterpreterBuilder(
                *loaded.model,
                tflite::ops::builtin::BuiltinOpResolver())(&loaded.interpreter),
            kTfLiteOk);
  EXPECT_NE(loaded.interpreter, nullptr);
  return loaded;
}

std::vector<uint8_t> ToBytes(absl::Span<const float> values) {
  const auto* bytes = reinterpret_cast<const uint8_t*>(values.data());
  return std::vector<uint8_t>(bytes, bytes + values.size() * sizeof(float));
}

std::vector<uint8_t> CopySpatialTensorBytes(
    const ::ml_drift::GpuSpatialTensor* tensor) {
  if (tensor == nullptr) return {};
  const ::ml_drift::TensorDescriptor desc = tensor->GetDescriptor();
  const auto& data = desc.GetData();
  return std::vector<uint8_t>(data.begin(), data.end());
}

class DelegateKernelCacheCollisionTest : public ::testing::TestWithParam<bool> {
 protected:
  bool UseIrModel() const { return GetParam(); }
};

TEST_P(DelegateKernelCacheCollisionTest,
       IdenticalTopologyDistinctAddConstantsDoNotCollideInProgramCache) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);

  ScopedTempDir temp_dir("add_collision");
  const std::string cache_dir = temp_dir.path();
  const std::string model_token =
      absl::StrCat("add_collision_ir_", UseIrModel());

  // Cold run: both subgraphs must compile independently (no cache hit on
  // stage_1) and encode distinct GpuModel blobs.
  std::vector<uint8_t> cold_stage0_blob;
  std::vector<uint8_t> cold_stage1_blob;
  {
    SubgraphSession session =
        CreateSession(cache_dir, model_token, UseIrModel(),
                      /*enable_constant_tensors_sharing=*/false,
                      /*serialize_external_tensors=*/false);
    LoadedModel loaded = BuildInterpreter(model_bytes);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));

    EXPECT_EQ(session.backend->create_count(), 2);
    EXPECT_EQ(session.backend->restore_count(), 0);
    cold_stage0_blob = session.kernels[0]->fake_ctx()->encoded_gpu_model();
    cold_stage1_blob = session.kernels[1]->fake_ctx()->encoded_gpu_model();
    EXPECT_THAT(cold_stage0_blob, Ne(cold_stage1_blob));
  }

  // Warm run: both subgraphs must restore their own distinct cached program.
  {
    SubgraphSession session =
        CreateSession(cache_dir, model_token, UseIrModel(),
                      /*enable_constant_tensors_sharing=*/false,
                      /*serialize_external_tensors=*/false);
    LoadedModel loaded = BuildInterpreter(model_bytes);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));

    EXPECT_EQ(session.backend->create_count(), 0);
    EXPECT_EQ(session.backend->restore_count(), 2);
    EXPECT_THAT(session.kernels[0]->fake_ctx()->encoded_gpu_model(),
                ElementsAreArray(cold_stage0_blob));
    EXPECT_THAT(session.kernels[1]->fake_ctx()->encoded_gpu_model(),
                ElementsAreArray(cold_stage1_blob));
  }
}

TEST_P(DelegateKernelCacheCollisionTest,
       IdenticalTopologyDistinctFcWeightsDoNotCollideInProgramOrWeightCache) {
  constexpr int kInChannels = 8;
  constexpr int kOutChannels = 8;
  const std::vector<uint8_t> w0(kInChannels * kOutChannels, 11);
  const std::vector<uint8_t> b0 =
      ToBytes({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
  const std::vector<uint8_t> w1(kInChannels * kOutChannels, 22);
  const std::vector<uint8_t> b1 =
      ToBytes({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f});

  const std::vector<FcSubgraphSpec> specs = {
      {.name = "stage_0",
       .seq_len = 1,
       .weight_buffer_idx = 1,
       .bias_buffer_idx = 2},
      {.name = "stage_1",
       .seq_len = 1,
       .weight_buffer_idx = 3,
       .bias_buffer_idx = 4},
  };
  const std::vector<uint8_t> model_bytes = BuildMultiSubgraphQuantFcModel(
      {w0, b0, w1, b1}, specs, kInChannels, kOutChannels);

  // Build an otherwise identical model whose raw weight buffers are zeroed out.
  // On a warm run, restoring packed weights from SerializationWeightCache
  // yields the real cold-run bytes, whereas a weight-cache miss repacks zeros.
  const std::vector<uint8_t> zero_w(kInChannels * kOutChannels, 0);
  const std::vector<uint8_t> zeroed_weights_model_bytes =
      BuildMultiSubgraphQuantFcModel({zero_w, b0, zero_w, b1}, specs,
                                     kInChannels, kOutChannels);

  ScopedTempDir temp_dir("fc_peer_stages");
  const std::string cache_dir = temp_dir.path();
  const std::string model_token =
      absl::StrCat("fc_peer_stages_ir_", UseIrModel());

  std::vector<uint8_t> cold_w0_packed;
  std::vector<uint8_t> cold_w1_packed;
  std::vector<uint8_t> cold_prog0;
  std::vector<uint8_t> cold_prog1;

  // Cold run: both peer stages compile and cache their own program + weights.
  {
    SubgraphSession session =
        CreateSession(cache_dir, model_token, UseIrModel(),
                      /*enable_constant_tensors_sharing=*/true,
                      /*serialize_external_tensors=*/true);
    LoadedModel loaded = BuildInterpreter(model_bytes);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));

    EXPECT_EQ(session.backend->create_count(), 2);
    EXPECT_EQ(session.backend->restore_count(), 0);
    cold_prog0 = session.kernels[0]->fake_ctx()->encoded_gpu_model();
    cold_prog1 = session.kernels[1]->fake_ctx()->encoded_gpu_model();

    auto& buf_map = session.delegate_data->buffer_id_to_spatial_tensor;
    ASSERT_TRUE(buf_map.contains(1));
    ASSERT_TRUE(buf_map.contains(3));
    cold_w0_packed = CopySpatialTensorBytes(buf_map.at(1).GetWeights());
    cold_w1_packed = CopySpatialTensorBytes(buf_map.at(3).GetWeights());
    EXPECT_FALSE(cold_w0_packed.empty());
    EXPECT_THAT(cold_w0_packed, Ne(cold_w1_packed));
  }

  // Warm run (forward order) with zeroed raw weight buffers: both subgraphs
  // must hit the program cache AND restore their own distinct packed weights
  // from disk.
  {
    SubgraphSession session =
        CreateSession(cache_dir, model_token, UseIrModel(),
                      /*enable_constant_tensors_sharing=*/true,
                      /*serialize_external_tensors=*/true);
    LoadedModel loaded = BuildInterpreter(zeroed_weights_model_bytes);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));

    EXPECT_EQ(session.backend->create_count(), 0);
    EXPECT_EQ(session.backend->restore_count(), 2);
    EXPECT_THAT(session.kernels[0]->fake_ctx()->encoded_gpu_model(),
                ElementsAreArray(cold_prog0));
    EXPECT_THAT(session.kernels[1]->fake_ctx()->encoded_gpu_model(),
                ElementsAreArray(cold_prog1));

    auto& buf_map = session.delegate_data->buffer_id_to_spatial_tensor;
    ASSERT_TRUE(buf_map.contains(1));
    ASSERT_TRUE(buf_map.contains(3));
    EXPECT_THAT(CopySpatialTensorBytes(buf_map.at(1).GetWeights()),
                ElementsAreArray(cold_w0_packed));
    EXPECT_THAT(CopySpatialTensorBytes(buf_map.at(3).GetWeights()),
                ElementsAreArray(cold_w1_packed));
  }

  // Warm run in reversed order (stage 1 before stage 0): verifies stage 1's
  // cached entry is self-contained and never collides with stage 0.
  {
    SubgraphSession session =
        CreateSession(cache_dir, model_token, UseIrModel(),
                      /*enable_constant_tensors_sharing=*/true,
                      /*serialize_external_tensors=*/true);
    LoadedModel loaded = BuildInterpreter(zeroed_weights_model_bytes);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));

    EXPECT_EQ(session.backend->create_count(), 0);
    EXPECT_EQ(session.backend->restore_count(), 2);
    EXPECT_THAT(session.kernels[0]->fake_ctx()->encoded_gpu_model(),
                ElementsAreArray(cold_prog1));
    EXPECT_THAT(session.kernels[1]->fake_ctx()->encoded_gpu_model(),
                ElementsAreArray(cold_prog0));

    auto& buf_map = session.delegate_data->buffer_id_to_spatial_tensor;
    ASSERT_TRUE(buf_map.contains(1));
    ASSERT_TRUE(buf_map.contains(3));
    EXPECT_THAT(CopySpatialTensorBytes(buf_map.at(1).GetWeights()),
                ElementsAreArray(cold_w0_packed));
    EXPECT_THAT(CopySpatialTensorBytes(buf_map.at(3).GetWeights()),
                ElementsAreArray(cold_w1_packed));
  }
}

TEST_P(DelegateKernelCacheCollisionTest,
       IdenticalShapeSharedWeightsShareOnDiskWeightCache) {
  constexpr int kInChannels = 8;
  constexpr int kOutChannels = 8;
  const std::vector<uint8_t> shared_w(kInChannels * kOutChannels, 33);
  const std::vector<uint8_t> shared_b =
      ToBytes({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});

  // Two subgraphs with identical topology, shapes, and shared weight/bias
  // buffer IDs.
  const std::vector<FcSubgraphSpec> specs = {
      {.name = "stage_a",
       .seq_len = 64,
       .weight_buffer_idx = 1,
       .bias_buffer_idx = 2},
      {.name = "stage_b",
       .seq_len = 64,
       .weight_buffer_idx = 1,
       .bias_buffer_idx = 2},
  };
  const std::vector<uint8_t> model_bytes = BuildMultiSubgraphQuantFcModel(
      {shared_w, shared_b}, specs, kInChannels, kOutChannels);
  const std::vector<uint8_t> zero_w(kInChannels * kOutChannels, 0);
  const std::vector<uint8_t> zeroed_weights_model_bytes =
      BuildMultiSubgraphQuantFcModel({zero_w, shared_b}, specs, kInChannels,
                                     kOutChannels);

  ScopedTempDir temp_dir("shared_weight_same_shape");
  const std::string cache_dir = temp_dir.path();
  const std::string model_token =
      absl::StrCat("shared_weight_same_shape_ir_", UseIrModel());

  std::vector<uint8_t> cold_packed_w;

  // Cold run initializes ONLY stage_a into the cache.
  {
    SubgraphSession session =
        CreateSession(cache_dir, model_token, UseIrModel(),
                      /*enable_constant_tensors_sharing=*/true,
                      /*serialize_external_tensors=*/true);
    LoadedModel loaded = BuildInterpreter(model_bytes);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
    EXPECT_EQ(session.backend->create_count(), 1);
    EXPECT_EQ(session.backend->restore_count(), 0);
    auto& buf_map = session.delegate_data->buffer_id_to_spatial_tensor;
    ASSERT_TRUE(buf_map.contains(1));
    cold_packed_w = CopySpatialTensorBytes(buf_map.at(1).GetWeights());
    EXPECT_FALSE(cold_packed_w.empty());
  }

  // Warm run initializes ONLY stage_b against the same cache with zeroed raw
  // weights: it compiles its own program (distinct subgraph identity) while
  // hitting stage_a's on-disk weight cache entry.
  {
    SubgraphSession session =
        CreateSession(cache_dir, model_token, UseIrModel(),
                      /*enable_constant_tensors_sharing=*/true,
                      /*serialize_external_tensors=*/true);
    LoadedModel loaded = BuildInterpreter(zeroed_weights_model_bytes);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));
    EXPECT_EQ(session.backend->create_count(), 1);
    EXPECT_EQ(session.backend->restore_count(), 0);
    auto& buf_map = session.delegate_data->buffer_id_to_spatial_tensor;
    ASSERT_TRUE(buf_map.contains(1));
    EXPECT_THAT(CopySpatialTensorBytes(buf_map.at(1).GetWeights()),
                ElementsAreArray(cold_packed_w));
  }
}

TEST_P(DelegateKernelCacheCollisionTest,
       DifferentActivationShapesProduceDistinctWeightCacheIdentifiers) {
  constexpr int kInChannels = 8;
  constexpr int kOutChannels = 8;
  const std::vector<uint8_t> shared_w(kInChannels * kOutChannels, 33);
  const std::vector<uint8_t> shared_b =
      ToBytes({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});

  // Two subgraphs sharing identical weight/bias buffer IDs but differing in
  // activation sequence length (64 vs 128) must NOT share weight-cache entries.
  const std::vector<FcSubgraphSpec> specs = {
      {.name = "prefill_64",
       .seq_len = 64,
       .weight_buffer_idx = 1,
       .bias_buffer_idx = 2},
      {.name = "prefill_128",
       .seq_len = 128,
       .weight_buffer_idx = 1,
       .bias_buffer_idx = 2},
  };
  const std::vector<uint8_t> model_bytes = BuildMultiSubgraphQuantFcModel(
      {shared_w, shared_b}, specs, kInChannels, kOutChannels);

  ScopedTempDir temp_dir("diff_act_shape_weight_id");
  const std::string model_token =
      absl::StrCat("diff_act_shape_weight_id_ir_", UseIrModel());
  SubgraphSession session =
      CreateSession(temp_dir.path(), model_token, UseIrModel(),
                    /*enable_constant_tensors_sharing=*/true,
                    /*serialize_external_tensors=*/true);
  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));

  const DelegateKernel& kernel = *session.kernels[0];
  const uint64_t id_64 =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, loaded.interpreter->subgraph(0)->context(),
          /*delegate_params=*/nullptr);
  const uint64_t id_128 =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, loaded.interpreter->subgraph(1)->context(),
          /*delegate_params=*/nullptr);
  EXPECT_NE(id_64, id_128);
}

TEST_P(DelegateKernelCacheCollisionTest,
       SubgraphZeroPreservesLegacyProgramCacheFingerprint) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);

  ScopedTempDir temp_dir("legacy_sg0_key");
  const std::string cache_dir = temp_dir.path();
  const std::string model_token =
      absl::StrCat("legacy_sg0_key_ir_", UseIrModel());

  SubgraphSession session =
      CreateSession(cache_dir, model_token, UseIrModel(),
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));

  const std::string legacy_options_fp =
      DelegateKernelTestPeer::ComputeOptionsFingerprint(*session.kernels[0]);
  TfLiteContext* sg0_ctx = loaded.interpreter->subgraph(0)->context();
  TfLiteContext* sg1_ctx = loaded.interpreter->subgraph(1)->context();

  // Single-subgraph models (and subgraph 0 of any model) must compute the exact
  // pre-existing TFLite Serialization::GetFingerprint key so existing on-disk
  // program caches remain valid with zero cache churn.
  const uint64_t expected_legacy_sg0_key =
      tflite::delegates::Serialization::GetFingerprint(
          model_token, legacy_options_fp, sg0_ctx, /*delegate_params=*/nullptr);
  const uint64_t actual_sg0_key =
      DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
          *session.kernels[0], sg0_ctx, /*delegate_params=*/nullptr);
  const uint64_t actual_sg1_key =
      DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
          *session.kernels[1], sg1_ctx, /*delegate_params=*/nullptr);

  EXPECT_EQ(actual_sg0_key, expected_legacy_sg0_key);
  EXPECT_NE(actual_sg1_key, actual_sg0_key);
}

TEST(DelegateKernelFingerprintTest,
     ProgramCacheFingerprintHandlesNullContextAndUnnamedSubgraphs) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<float> c2 = {100.0f, 200.0f, 300.0f, 400.0f};
  const std::vector<uint8_t> model_bytes = BuildMultiSubgraphAddModel(
      {c0, c1, c2}, {{.name = "stage_0", .const_buffer_idx = 1},
                     {.name = "", .const_buffer_idx = 2},
                     {.name = "", .const_buffer_idx = 3}});

  ScopedTempDir temp_dir("null_ctx_and_unnamed_sg");
  const std::string model_token = "null_ctx_unnamed_sg_token";
  SubgraphSession session =
      CreateSession(temp_dir.path(), model_token, /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));

  const DelegateKernel& kernel = *session.kernels[0];
  const std::string legacy_options_fp =
      DelegateKernelTestPeer::ComputeOptionsFingerprint(kernel);

  // Null context and context with null `impl_` must not dereference null and
  // must match the legacy Serialization::GetFingerprint key.
  EXPECT_EQ(DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
                kernel, /*context=*/nullptr, /*delegate_params=*/nullptr),
            tflite::delegates::Serialization::GetFingerprint(
                model_token, legacy_options_fp, /*context=*/nullptr,
                /*delegate_params=*/nullptr));

  TfLiteContext null_impl_ctx = {};
  EXPECT_EQ(DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
                kernel, &null_impl_ctx, /*delegate_params=*/nullptr),
            tflite::delegates::Serialization::GetFingerprint(
                model_token, legacy_options_fp, &null_impl_ctx,
                /*delegate_params=*/nullptr));

  // Two unnamed non-zero subgraphs with identical topology still get distinct
  // program-cache keys via their subgraph index (`|sg:1:` vs `|sg:2:`).
  const uint64_t sg0_key =
      DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
          kernel, loaded.interpreter->subgraph(0)->context(),
          /*delegate_params=*/nullptr);
  const uint64_t sg1_key =
      DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
          kernel, loaded.interpreter->subgraph(1)->context(),
          /*delegate_params=*/nullptr);
  const uint64_t sg2_key =
      DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
          kernel, loaded.interpreter->subgraph(2)->context(),
          /*delegate_params=*/nullptr);

  EXPECT_NE(sg1_key, sg0_key);
  EXPECT_NE(sg2_key, sg0_key);
  EXPECT_NE(sg1_key, sg2_key);
}

TEST(DelegateKernelFingerprintTest,
     ExternalWeightCanonicalizationAndNullSubgraphWeightCacheId) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);

  ScopedTempDir temp_dir("ext_weight_canonical");
  const std::string model_token = "ext_weight_canonical_token";
  SubgraphSession session =
      CreateSession(temp_dir.path(), model_token, /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/true);
  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));

  DelegateKernel& kernel = *session.kernels[0];
  tflite::Subgraph* sg0 = loaded.interpreter->subgraph(0);
  tflite::Subgraph* sg1 = loaded.interpreter->subgraph(1);

  // Baseline inline buffer IDs (buffer 1 vs buffer 2) produce distinct IDs.
  const uint64_t inline_sg0_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, sg0->context(), /*delegate_params=*/nullptr);
  const uint64_t inline_sg1_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, sg1->context(), /*delegate_params=*/nullptr);
  EXPECT_NE(inline_sg0_id, inline_sg1_id);

  // Null `context->impl_` (subgraph == nullptr) falls back cleanly without
  // crashing and produces a valid identifier.
  TfLiteTensor raw_tensor = {};
  raw_tensor.type = kTfLiteFloat32;
  raw_tensor.allocation_type = kTfLiteMmapRo;
  raw_tensor.bytes = c0.size() * sizeof(float);
  TfLiteContext null_impl_ctx = {};
  null_impl_ctx.tensors = &raw_tensor;
  null_impl_ctx.tensors_size = 1;
  const uint64_t null_subgraph_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, &null_impl_ctx, /*delegate_params=*/nullptr);
  EXPECT_NE(null_subgraph_id, 0);

  // Bind external buffer IDs on tensor 1 (same numeric ID 1 on sg0 as its
  // inline buffer ID, distinct ID 200 on sg1). Without a WeightLoader, raw
  // external buffer IDs disambiguate both from inline buffer 1 and from each
  // other.
  sg0->SetTensorExternalBufferId(/*tensor_index=*/1, /*external_buffer_id=*/1);
  sg1->SetTensorExternalBufferId(/*tensor_index=*/1,
                                 /*external_buffer_id=*/200);
  const uint64_t ext_sg0_no_loader_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, sg0->context(), /*delegate_params=*/nullptr);
  const uint64_t ext_sg1_no_loader_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, sg1->context(), /*delegate_params=*/nullptr);
  EXPECT_NE(ext_sg0_no_loader_id, inline_sg0_id);
  EXPECT_NE(ext_sg0_no_loader_id, ext_sg1_no_loader_id);

  // With a WeightLoader that canonicalizes external buffer 200 -> 1, both
  // subgraphs share the exact same weight-cache identifier despite distinct
  // raw external and inline buffer IDs.
  FakeWeightLoader aliasing_loader({{200, 1}});
  session.delegate_data->weight_loader = &aliasing_loader;
  const uint64_t ext_sg0_canonical_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, sg0->context(), /*delegate_params=*/nullptr);
  const uint64_t ext_sg1_canonical_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, sg1->context(), /*delegate_params=*/nullptr);
  EXPECT_EQ(ext_sg0_canonical_id, ext_sg0_no_loader_id);
  EXPECT_EQ(ext_sg0_canonical_id, ext_sg1_canonical_id);

  // Distinct canonical external buffer IDs remain distinct.
  FakeWeightLoader distinct_loader({{200, 300}});
  session.delegate_data->weight_loader = &distinct_loader;
  const uint64_t ext_sg1_distinct_id =
      DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
          kernel, sg1->context(), /*delegate_params=*/nullptr);
  EXPECT_NE(ext_sg0_canonical_id, ext_sg1_distinct_id);
  session.delegate_data->weight_loader = nullptr;
}

// A runtime context table with only the two subgraph accessors filled in,
// wired to the runtime's implementation of them.
LiteRtRuntimeContext SubgraphAccessorsOnly() {
  LiteRtRuntimeContext runtime_context;
  std::memset(&runtime_context, 0, sizeof(runtime_context));
  runtime_context.abi_header.struct_size = sizeof(LiteRtRuntimeContext);
  runtime_context.abi_header.major_version = 1;
  runtime_context.abi_header.minor_version = 4;
  runtime_context.get_tensor_constant_buffer_ids =
      LrtGetTensorConstantBufferIds;
  runtime_context.get_subgraph_index_and_name = LrtGetSubgraphIndexAndName;
  return runtime_context;
}

// The table as a runtime from before the accessors hands it out.
LiteRtRuntimeContext RuntimeContextBeforeAccessors() {
  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  runtime_context.abi_header.minor_version = 3;
  runtime_context.abi_header.struct_size = static_cast<uint16_t>(
      offsetof(LiteRtRuntimeContext, get_tensor_constant_buffer_ids));
  return runtime_context;
}

// Accessors that report ids no subgraph in these tests records, a subgraph
// index of 3 and the name "fake".
LiteRtStatus FakeBufferIds(const TfLiteContext*, int tensor_index,
                           size_t* buffer_id, size_t* external_buffer_id) {
  *buffer_id = tensor_index == 1 ? 42 : kTfLiteNoBufferIdentifier;
  *external_buffer_id = tensor_index == 2 ? 8 : kTfLiteNoBufferIdentifier;
  return kLiteRtStatusOk;
}

LiteRtStatus NoBufferIds(const TfLiteContext*, int, size_t* buffer_id,
                         size_t* external_buffer_id) {
  *buffer_id = kTfLiteNoBufferIdentifier;
  *external_buffer_id = kTfLiteNoBufferIdentifier;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeIndexAndName(const TfLiteContext*, int* subgraph_index,
                              const char** name) {
  *subgraph_index = 3;
  *name = "fake";
  return kLiteRtStatusOk;
}

LiteRtStatus FailingBufferIds(const TfLiteContext*, int, size_t*, size_t*) {
  return kLiteRtStatusErrorInvalidArgument;
}

// Whether a runtime context without the accessors leaves the delegate without
// a way to read the subgraph (SubgraphConstantInfoSource::kNone). This test is
// built with the same C++ standard library as the delegate.
#if defined(_LIBCPP_VERSION) && !defined(__APPLE__) && !defined(__ANDROID__)
constexpr bool kOlderRuntimeIsNotRead = true;
#else
constexpr bool kOlderRuntimeIsNotRead = false;
#endif

TEST(DelegateKernelRuntimeContextTest, AccessorKeepsTheCacheKeys) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<float> c2 = {100.0f, 200.0f, 300.0f, 400.0f};
  const std::vector<uint8_t> model_bytes = BuildMultiSubgraphAddModel(
      {c0, c1, c2}, {{.name = "stage_0", .const_buffer_idx = 1},
                     {.name = "decode", .const_buffer_idx = 2},
                     {.name = "", .const_buffer_idx = 3}});
  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  ScopedTempDir temp_dir("accessor_cache_keys");
  const std::string model_token = "accessor_cache_keys";
  SubgraphSession session =
      CreateSession(temp_dir.path(), model_token, /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/true);
  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
  loaded.interpreter->subgraph(1)->SetTensorExternalBufferId(
      /*tensor_index=*/1, /*external_buffer_id=*/200);
  const DelegateKernel& kernel = *session.kernels[0];

  // Keys from reading tflite::Subgraph directly (no runtime context) and from
  // the runtime context's accessors must be the same.
  for (int i = 0; i < 3; ++i) {
    TfLiteContext* context = loaded.interpreter->subgraph(i)->context();
    session.delegate_data->options->runtime_context = nullptr;
    const uint64_t direct_program_key =
        DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
            kernel, context, /*delegate_params=*/nullptr);
    const uint64_t direct_weight_key =
        DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
            kernel, context, /*delegate_params=*/nullptr);
    session.delegate_data->options->runtime_context = &runtime_context;
    EXPECT_EQ(DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
                  kernel, context, /*delegate_params=*/nullptr),
              direct_program_key)
        << "subgraph " << i;
    EXPECT_EQ(DelegateKernelTestPeer::ComputeExternalWeightCacheIdentifier(
                  kernel, context, /*delegate_params=*/nullptr),
              direct_weight_key)
        << "subgraph " << i;
  }

  // The program cache key is the one the delegate wrote before it read the
  // subgraph through the runtime context: no suffix for subgraph 0 and
  // "|sg:<index>:<name>" for the others. A program cache on disk stays valid.
  const std::string options_fingerprint =
      DelegateKernelTestPeer::ComputeOptionsFingerprint(kernel);
  const std::vector<std::string> suffixes = {"", "|sg:1:decode", "|sg:2:"};
  for (int i = 0; i < 3; ++i) {
    TfLiteContext* context = loaded.interpreter->subgraph(i)->context();
    EXPECT_EQ(DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
                  kernel, context, /*delegate_params=*/nullptr),
              tflite::delegates::Serialization::GetFingerprint(
                  model_token, options_fingerprint + suffixes[i], context,
                  /*delegate_params=*/nullptr))
        << "subgraph " << i;
  }
  session.delegate_data->options->runtime_context = nullptr;
}

// The crash this change fixes is the delegate reading tflite::Subgraph through
// another C++ standard library's layout. Here `impl_` points at bytes that are
// no Subgraph at all, so a key computed from a direct read of it would differ
// from the expected one, if the read returned at all.
TEST(DelegateKernelRuntimeContextTest, CacheKeysNeverTouchTheSubgraph) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  ScopedTempDir temp_dir("keys_without_subgraph");
  const std::string model_token = "keys_without_subgraph";
  SubgraphSession session =
      CreateSession(temp_dir.path(), model_token, /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/true);
  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
  const DelegateKernel& kernel = *session.kernels[0];

  alignas(tflite::Subgraph) unsigned char fake_impl[sizeof(tflite::Subgraph)];
  std::memset(fake_impl, 0xA5, sizeof(fake_impl));
  TfLiteTensor tensors[3] = {};
  for (TfLiteTensor& tensor : tensors) {
    tensor.type = kTfLiteFloat32;
    tensor.allocation_type = kTfLiteMmapRo;
    tensor.bytes = c0.size() * sizeof(float);
  }
  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 3;
  context.impl_ = fake_impl;

  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  runtime_context.get_tensor_constant_buffer_ids = FakeBufferIds;
  runtime_context.get_subgraph_index_and_name = FakeIndexAndName;
  session.delegate_data->options->runtime_context = &runtime_context;
  EXPECT_EQ(DelegateKernelTestPeer::ComputeProgramCacheFingerprint(
                kernel, &context, /*delegate_params=*/nullptr),
            tflite::delegates::Serialization::GetFingerprint(
                model_token,
                DelegateKernelTestPeer::ComputeOptionsFingerprint(kernel) +
                    "|sg:3:fake",
                &context, /*delegate_params=*/nullptr));
  const absl::StatusOr<uint64_t> weight_key =
      DelegateKernelTestPeer::TryComputeExternalWeightCacheIdentifier(
          kernel, &context, /*delegate_params=*/nullptr);
  ASSERT_OK(weight_key.status());

  // The identifier depends on the buffer ids the accessor reports.
  runtime_context.get_tensor_constant_buffer_ids = NoBufferIds;
  const absl::StatusOr<uint64_t> weight_key_without_ids =
      DelegateKernelTestPeer::TryComputeExternalWeightCacheIdentifier(
          kernel, &context, /*delegate_params=*/nullptr);
  ASSERT_OK(weight_key_without_ids.status());
  EXPECT_NE(*weight_key, *weight_key_without_ids);
  session.delegate_data->options->runtime_context = nullptr;
}

class DelegateKernelRuntimeContextPipelineTest
    : public ::testing::TestWithParam<bool> {
 protected:
  bool UseIrModel() const { return GetParam(); }
};

TEST_P(DelegateKernelRuntimeContextPipelineTest, NewRuntimeKeepsSharing) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  ScopedTempDir temp_dir("new_runtime_sharing");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "new_runtime_sharing", UseIrModel(),
                    /*enable_constant_tensors_sharing=*/true,
                    /*serialize_external_tensors=*/true);
  session.delegate_data->options->runtime_context = &runtime_context;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kWarning, _, HasSubstr("turning off")))
      .Times(0);
  log.StartCapturingLogs();
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
  log.StopCapturingLogs();
  EXPECT_TRUE(session.delegate_data->options->enable_constant_tensors_sharing);
  EXPECT_TRUE(session.delegate_data->options->serialize_program_cache);
  EXPECT_EQ(session.backend->shared_memory_manager_count(), 1);
}

// The backends resolve external weights through the map of external buffer
// ids they are handed, so it has to be the delegated subgraph's.
TEST_P(DelegateKernelRuntimeContextPipelineTest,
       BackendGetsTheSubgraphsExternalBufferIds) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  // Once reading tflite::Subgraph directly and once through the accessors.
  for (LiteRtRuntimeContext* runtime :
       {static_cast<LiteRtRuntimeContext*>(nullptr), &runtime_context}) {
    ScopedTempDir temp_dir("backend_external_ids");
    SubgraphSession session =
        CreateSession(temp_dir.path(), "backend_external_ids", UseIrModel(),
                      /*enable_constant_tensors_sharing=*/true,
                      /*serialize_external_tensors=*/false);
    session.delegate_data->options->runtime_context = runtime;
    LoadedModel loaded = BuildInterpreter(model_bytes);
    tflite::Subgraph* subgraph = loaded.interpreter->subgraph(1);
    subgraph->SetTensorExternalBufferId(/*tensor_index=*/1,
                                        /*external_buffer_id=*/200);
    ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));
    ASSERT_EQ(session.backend->shared_memory_manager_count(), 1);
    ASSERT_TRUE(session.backend->has_external_buffer_ids());
    EXPECT_EQ(session.backend->external_buffer_ids(),
              (std::unordered_map<size_t, size_t>{{1, 200}}));
    EXPECT_EQ(session.backend->external_buffer_ids(),
              subgraph->GetExternalTensorBufferIdentifiers());
  }
}

INSTANTIATE_TEST_SUITE_P(GraphAndIrPipelines,
                         DelegateKernelRuntimeContextPipelineTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "IrModel" : "GraphFloat32";
                         });

TEST(DelegateKernelRuntimeContextTest, OlderRuntimeTurnsOffSharing) {
  if (!kOlderRuntimeIsNotRead) {
    GTEST_SKIP() << "This build reads tflite::Subgraph directly next to a "
                    "runtime context without the accessors.";
  }
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = RuntimeContextBeforeAccessors();
  ScopedTempDir temp_dir("older_runtime_sharing");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "older_runtime_sharing",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/true,
                    /*serialize_external_tensors=*/true);
  session.delegate_data->options->runtime_context = &runtime_context;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  // One warning names everything that goes off and the version it found.
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       AllOf(HasSubstr("constant tensor sharing"),
                             HasSubstr("the weight cache"),
                             HasSubstr("the program cache"),
                             HasSubstr("(version 1.3)"))))
      .Times(1);
  log.StartCapturingLogs();
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
  log.StopCapturingLogs();
  EXPECT_FALSE(session.delegate_data->options->enable_constant_tensors_sharing);
  EXPECT_FALSE(session.delegate_data->options->serialize_program_cache);
  EXPECT_EQ(session.backend->shared_memory_manager_count(), 0);
}

TEST(DelegateKernelRuntimeContextTest, OlderRuntimeTurnsOffTheProgramCache) {
  if (!kOlderRuntimeIsNotRead) {
    GTEST_SKIP() << "This build reads tflite::Subgraph directly next to a "
                    "runtime context without the accessors.";
  }
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = RuntimeContextBeforeAccessors();
  ScopedTempDir temp_dir("older_runtime_program_cache");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "older_runtime_program_cache",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->runtime_context = &runtime_context;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  // Sharing was off already, so the warning names the program cache alone.
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       AllOf(HasSubstr("turning off the program cache"),
                             Not(HasSubstr("constant tensor sharing")),
                             Not(HasSubstr("the weight cache")))))
      .Times(1);
  log.StartCapturingLogs();
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));
  log.StopCapturingLogs();
  EXPECT_FALSE(session.delegate_data->options->serialize_program_cache);
  // Nothing was written under a key that lacks the subgraph's index.
  EXPECT_TRUE(std::filesystem::is_empty(temp_dir.path()));
}

TEST(DelegateKernelRuntimeContextTest, OlderRuntimeIsQuietWhenNothingIsLost) {
  if (!kOlderRuntimeIsNotRead) {
    GTEST_SKIP() << "This build reads tflite::Subgraph directly next to a "
                    "runtime context without the accessors.";
  }
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = RuntimeContextBeforeAccessors();
  // No sharing and nowhere to keep a program cache: nothing is in use.
  SubgraphSession session =
      CreateSession(/*cache_dir=*/"", "older_runtime_quiet",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->runtime_context = &runtime_context;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kWarning, _, HasSubstr("turning off")))
      .Times(0);
  log.StartCapturingLogs();
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));
  log.StopCapturingLogs();
  EXPECT_FALSE(session.delegate_data->options->serialize_program_cache);
}

TEST(DelegateKernelRuntimeContextTest, OlderRuntimeWithExternalWeightsFails) {
  if (!kOlderRuntimeIsNotRead) {
    GTEST_SKIP() << "This build reads tflite::Subgraph directly next to a "
                    "runtime context without the accessors.";
  }
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = RuntimeContextBeforeAccessors();
  FakeWeightLoader weight_loader({});
  ScopedTempDir temp_dir("older_runtime_weights");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "older_runtime_weights",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->runtime_context = &runtime_context;
  session.delegate_data->weight_loader = &weight_loader;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  const absl::Status status =
      session.InitializeSubgraph(*loaded.interpreter, 0);
  EXPECT_EQ(status.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(std::string(status.message()), HasSubstr("(version 1.3)"));
  session.delegate_data->weight_loader = nullptr;
}

TEST(DelegateKernelRuntimeContextTest, OlderRuntimeIsReadDirectlyOtherwise) {
  if (kOlderRuntimeIsNotRead) {
    GTEST_SKIP() << "This build does not read tflite::Subgraph next to a "
                    "runtime context without the accessors.";
  }
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = RuntimeContextBeforeAccessors();
  ScopedTempDir temp_dir("older_runtime_direct");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "older_runtime_direct",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/true,
                    /*serialize_external_tensors=*/true);
  session.delegate_data->options->runtime_context = &runtime_context;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
  EXPECT_TRUE(session.delegate_data->options->enable_constant_tensors_sharing);
  EXPECT_TRUE(session.delegate_data->options->serialize_program_cache);
  EXPECT_EQ(session.backend->shared_memory_manager_count(), 1);
}

// A runtime context that has the accessors but fails the read.
TEST(DelegateKernelRuntimeContextTest, FailedReadWithSharingFails) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  runtime_context.get_tensor_constant_buffer_ids = FailingBufferIds;
  ScopedTempDir temp_dir("failed_read_sharing");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "failed_read_sharing",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/true,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->runtime_context = &runtime_context;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  EXPECT_EQ(session.InitializeSubgraph(*loaded.interpreter, 0).code(),
            absl::StatusCode::kInternal);
  EXPECT_EQ(session.backend->shared_memory_manager_count(), 0);
}

TEST(DelegateKernelRuntimeContextTest, FailedReadWithExternalWeightsFails) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  runtime_context.get_tensor_constant_buffer_ids = FailingBufferIds;
  FakeWeightLoader weight_loader({});
  ScopedTempDir temp_dir("failed_read_weights");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "failed_read_weights",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->runtime_context = &runtime_context;
  session.delegate_data->weight_loader = &weight_loader;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  EXPECT_EQ(session.InitializeSubgraph(*loaded.interpreter, 0).code(),
            absl::StatusCode::kInternal);
  session.delegate_data->weight_loader = nullptr;
}

TEST(DelegateKernelRuntimeContextTest, FailedReadTurnsOffTheProgramCache) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);
  LiteRtRuntimeContext runtime_context = SubgraphAccessorsOnly();
  runtime_context.get_tensor_constant_buffer_ids = FailingBufferIds;
  ScopedTempDir temp_dir("failed_read_program_cache");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "failed_read_program_cache",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->runtime_context = &runtime_context;
  LoadedModel loaded = BuildInterpreter(model_bytes);
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kWarning, _,
                  AllOf(HasSubstr("turning off the program cache"),
                        HasSubstr("get_tensor_constant_buffer_ids failed"))))
      .Times(1);
  log.StartCapturingLogs();
  // Subgraph 1: its key would need the "|sg:1:stage_1" suffix.
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));
  log.StopCapturingLogs();
  EXPECT_FALSE(session.delegate_data->options->serialize_program_cache);
  EXPECT_TRUE(std::filesystem::is_empty(temp_dir.path()));

  // The key functions report the failed read; they never give a key that
  // lacks the subgraph's index or the buffer ids.
  const DelegateKernel& kernel = *session.kernels[0];
  TfLiteContext* context = loaded.interpreter->subgraph(1)->context();
  EXPECT_EQ(DelegateKernelTestPeer::TryComputeProgramCacheFingerprint(
                kernel, context, /*delegate_params=*/nullptr)
                .status()
                .code(),
            absl::StatusCode::kInternal);
  EXPECT_EQ(DelegateKernelTestPeer::TryComputeExternalWeightCacheIdentifier(
                kernel, context, /*delegate_params=*/nullptr)
                .status()
                .code(),
            absl::StatusCode::kInternal);
  session.delegate_data->options->runtime_context = nullptr;
}

struct RecordedProfilerEvent {
  std::string tag;
  tflite::Profiler::EventType type;
  uint64_t metric;
  int64_t metadata1;
  int64_t metadata2;
};

class RecordingProfiler : public tflite::Profiler {
 public:
  uint32_t BeginEvent(const char*, EventType, int64_t, int64_t) override {
    return 0;
  }
  void EndEvent(uint32_t) override {}
  void AddEvent(const char* tag, EventType event_type, uint64_t metric,
                int64_t event_metadata1, int64_t event_metadata2) override {
    events_.push_back(RecordedProfilerEvent{
        .tag = tag != nullptr ? tag : "",
        .type = event_type,
        .metric = metric,
        .metadata1 = event_metadata1,
        .metadata2 = event_metadata2,
    });
  }

  const std::vector<RecordedProfilerEvent>& events() const { return events_; }
  void Clear() { events_.clear(); }

 private:
  std::vector<RecordedProfilerEvent> events_;
};

::ml_drift::ProfilingInfo MakeSampleProfilingInfo() {
  ::ml_drift::ProfilingInfo info;
  info.dispatches.push_back(::ml_drift::ProfilingInfo::DispatchInfo{
      .label = "add",
      .duration = absl::Microseconds(42),
      .read_mem_size = 512,
      .write_mem_size = 256,
      .flops = 128,
      .inshape = {::ml_drift::BHWC(1, 1, 1, 4).ToShape()},
      .outshape = {::ml_drift::BHWC(1, 1, 1, 4).ToShape()},
      .work_group_size = ::ml_drift::int3(32, 1, 1),
  });
  return info;
}

TEST(DelegateKernelProfileDispatchTest,
     DisabledEmitsDefaultEventShapeWithoutTelemetry) {
  const std::vector<uint8_t> model_bytes =
      BuildTwoSubgraphAddModel({1.0f, 2.0f, 3.0f, 4.0f},
                               {5.0f, 6.0f, 7.0f, 8.0f});
  ScopedTempDir temp_dir("profile_dispatch_disabled");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "profile_dispatch_disabled",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->enable_op_profiling = false;

  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));

  TestDelegateKernel* kernel = session.kernels[0];
  kernel->mutable_fake_ctx()->SetProfileResult(MakeSampleProfilingInfo());
  kernel->mutable_fake_ctx()->SetMemoryAllocated(1000, 2000, 3000);

  RecordingProfiler profiler;
  TfLiteContext context = {};
  context.profiler = &profiler;

  ASSERT_OK(DelegateKernelTestPeer::ProfileDispatch(*kernel, &context));
  EXPECT_THAT(
      profiler.events(),
      ElementsAre(FieldsAre(
          "add",
          tflite::Profiler::EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
          42, 0, 0)));

  // Null options should also preserve the default event shape.
  profiler.Clear();
  session.delegate_data->options.reset();
  ASSERT_OK(DelegateKernelTestPeer::ProfileDispatch(*kernel, &context));
  EXPECT_THAT(
      profiler.events(),
      ElementsAre(FieldsAre(
          "add",
          tflite::Profiler::EventType::DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
          42, 0, 0)));
}

TEST(DelegateKernelProfileDispatchTest,
     EnabledReusesKernelIdAcrossRepeatedDispatchesAndSeparatesKernels) {
  const std::vector<uint8_t> model_bytes =
      BuildTwoSubgraphAddModel({1.0f, 2.0f, 3.0f, 4.0f},
                               {5.0f, 6.0f, 7.0f, 8.0f});
  ScopedTempDir temp_dir("profile_dispatch_enabled");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "profile_dispatch_enabled",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->enable_op_profiling = true;

  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 1));

  TestDelegateKernel* kernel0 = session.kernels[0];
  TestDelegateKernel* kernel1 = session.kernels[1];
  kernel0->mutable_fake_ctx()->SetProfileResult(MakeSampleProfilingInfo());
  kernel0->mutable_fake_ctx()->SetMemoryAllocated(1000, 2000, 3000);
  kernel1->mutable_fake_ctx()->SetProfileResult(MakeSampleProfilingInfo());
  kernel1->mutable_fake_ctx()->SetMemoryAllocated(4000, 5000, 6000);

  RecordingProfiler profiler;
  TfLiteContext context = {};
  context.profiler = &profiler;

  ASSERT_OK(DelegateKernelTestPeer::ProfileDispatch(*kernel0, &context));
  ASSERT_EQ(profiler.events().size(), 3);
  const int64_t kernel0_id = profiler.events()[0].metadata2;
  EXPECT_GE(kernel0_id, ::ml_drift::kMinTfLiteProfilerKernelId);
  const std::string expected_meta0 = absl::StrCat(
      "ml_drift_dispatch_meta|", kernel0_id,
      "|0|512|256|128|32,1,1|{bhwc, {1, 1, 1, 4}}|{bhwc, {1, 1, 1, 4}}|add");
  const std::string expected_mem0 =
      absl::StrCat("ml_drift_gpu_mem|", kernel0_id, "|1000|2000|3000");
  EXPECT_THAT(
      profiler.events(),
      ElementsAre(
          FieldsAre("add",
                    tflite::Profiler::EventType::
                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                    42, 0, kernel0_id),
          FieldsAre(expected_meta0,
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0, 0,
                    kernel0_id),
          FieldsAre(expected_mem0,
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0,
                    -1, kernel0_id)));

  // A repeated dispatch after a profiler reset reuses the same `kernel_id_`
  // and still re-emits the metadata and memory telemetry events.
  profiler.Clear();
  ASSERT_OK(DelegateKernelTestPeer::ProfileDispatch(*kernel0, &context));
  EXPECT_THAT(
      profiler.events(),
      ElementsAre(
          FieldsAre("add",
                    tflite::Profiler::EventType::
                        DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT,
                    42, 0, kernel0_id),
          FieldsAre(expected_meta0,
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0, 0,
                    kernel0_id),
          FieldsAre(expected_mem0,
                    tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0,
                    -1, kernel0_id)));

  // A second kernel instance receives a distinct kernel ID.
  profiler.Clear();
  ASSERT_OK(DelegateKernelTestPeer::ProfileDispatch(*kernel1, &context));
  ASSERT_EQ(profiler.events().size(), 3);
  const int64_t kernel1_id = profiler.events()[0].metadata2;
  EXPECT_GE(kernel1_id, ::ml_drift::kMinTfLiteProfilerKernelId);
  EXPECT_NE(kernel1_id, kernel0_id);
  EXPECT_EQ(profiler.events()[2].tag,
            absl::StrCat("ml_drift_gpu_mem|", kernel1_id, "|4000|5000|6000"));
}

TEST(DelegateKernelProfileDispatchTest,
     MemoryQueryErrorsMapToNegativeOneAndProfileErrorsPropagate) {
  const std::vector<uint8_t> model_bytes =
      BuildTwoSubgraphAddModel({1.0f, 2.0f, 3.0f, 4.0f},
                               {5.0f, 6.0f, 7.0f, 8.0f});
  ScopedTempDir temp_dir("profile_dispatch_errors");
  SubgraphSession session =
      CreateSession(temp_dir.path(), "profile_dispatch_errors",
                    /*use_ir_model=*/false,
                    /*enable_constant_tensors_sharing=*/false,
                    /*serialize_external_tensors=*/false);
  session.delegate_data->options->enable_op_profiling = true;

  LoadedModel loaded = BuildInterpreter(model_bytes);
  ASSERT_OK(session.InitializeSubgraph(*loaded.interpreter, 0));

  TestDelegateKernel* kernel = session.kernels[0];
  kernel->mutable_fake_ctx()->SetProfileResult(MakeSampleProfilingInfo());
  kernel->mutable_fake_ctx()->SetMemoryAllocated(
      absl::UnimplementedError("intermediate unsupported"), 4096,
      absl::InternalError("external failed"));

  RecordingProfiler profiler;
  TfLiteContext context = {};
  context.profiler = &profiler;

  ASSERT_OK(DelegateKernelTestPeer::ProfileDispatch(*kernel, &context));
  ASSERT_EQ(profiler.events().size(), 3);
  const int64_t kernel_id = profiler.events()[0].metadata2;
  EXPECT_THAT(
      profiler.events()[2],
      FieldsAre(absl::StrCat("ml_drift_gpu_mem|", kernel_id, "|-1|4096|-1"),
                tflite::Profiler::EventType::TELEMETRY_DELEGATE_EVENT, 0, -1,
                kernel_id));

  // Errors from `ctx_->Profile` propagate without emitting profiler events.
  profiler.Clear();
  kernel->mutable_fake_ctx()->SetProfileResult(
      absl::UnavailableError("gpu timing unavailable"));
  EXPECT_EQ(DelegateKernelTestPeer::ProfileDispatch(*kernel, &context).code(),
            absl::StatusCode::kUnavailable);
  EXPECT_THAT(profiler.events(), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(GraphAndIrPipelines, DelegateKernelCacheCollisionTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "IrModel" : "GraphFloat32";
                         });

}  // namespace
}  // namespace litert::ml_drift
