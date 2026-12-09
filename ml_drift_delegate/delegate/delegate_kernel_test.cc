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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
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
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/delegate_utils.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/precision.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/graph_adapter.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "tflite/c/c_api_types.h"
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
    return kernel.ComputeProgramCacheFingerprint(context, delegate_params);
  }
};

namespace {

using ::testing::ElementsAreArray;
using ::testing::Ne;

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
  absl::Status Profile(::ml_drift::ProfilingInfo&) override {
    return absl::OkStatus();
  }
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForIntermediateTensors()
      const override {
    return 0;
  }
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForConstantTensors()
      const override {
    return 0;
  }
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForExternalTensors()
      const override {
    return 0;
  }
  absl::Status ReportMemoryBenchmarkIfEnabled(
      const ::ml_drift::CreateGpuModelInfo&) override {
    return absl::OkStatus();
  }
  absl::Status SetCommandBufferHint(int) override { return absl::OkStatus(); }

 private:
  std::vector<uint8_t> encoded_gpu_model_;
  absl::flat_hash_map<::ml_drift::ValueId, ::ml_drift::GpuSpatialTensor*>
      external_immutable_tensors_;
};

class FakeGpuBackend : public GpuBackend {
 public:
  absl::string_view GetBackendName() override { return "FakeGpu"; }
  absl::string_view GetSerializedDataPrefix() override { return "fake_gpu_"; }

  absl::StatusOr<::ml_drift::GpuInfo> GetInfo() override {
    ::ml_drift::GpuInfo gpu_info;
    gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
    gpu_info.vendor = ::ml_drift::GpuVendor::kNvidia;
    gpu_info.opencl_info.extensions.push_back("cl_khr_integer_dot_product");
    gpu_info.opencl_info.supports_fp16 = true;
    gpu_info.opencl_info.max_allocation_size = 256 * 1024 * 1024;
    gpu_info.opencl_info.buffer_max_size = 256 * 1024 * 1024;
    gpu_info.opencl_info.image2d_max_width = 16384;
    gpu_info.opencl_info.image2d_max_height = 16384;
    gpu_info.opencl_info.image_buffer_max_size = 65536;
    gpu_info.opencl_info.max_work_group_size_x = 1024;
    gpu_info.opencl_info.max_work_group_size_y = 1024;
    gpu_info.opencl_info.max_work_group_size_z = 1024;
    gpu_info.opencl_info.max_work_group_total_size = 1024;
    return gpu_info;
  }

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
    auto status = ::ml_drift::Decode(
        flatbuffers::GetRoot<::ml_drift::data::GpuModel>(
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
      TfLiteContext* context, MlDriftDelegateData& delegate_data,
      ::ml_drift::SerializationWeightCache* serialization_cache) override {
    auto gpu_info = GetInfo();
    if (!gpu_info.ok()) return gpu_info.status();
    return std::make_unique<::ml_drift::SharedMemoryManager>(
        *gpu_info, create_info, std::move(graph_adapter),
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

 private:
  int create_count_ = 0;
  int restore_count_ = 0;
};

class TestDelegateKernel : public DelegateKernel {
 public:
  const FakeGpuInferenceContext* fake_ctx() const {
    return static_cast<const FakeGpuInferenceContext*>(ctx_.get());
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
                              const std::string& model_token,
                              bool use_ir_model,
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

// Builds a 2-subgraph FlatBuffer model where both subgraphs compute `y = x + c`
// with identical `[1, 1, 1, 4]` shapes and distinct constant buffers `c0`/`c1`.
std::vector<uint8_t> BuildTwoSubgraphAddModel(
    absl::Span<const float> c0, absl::Span<const float> c1) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes;
  opcodes.push_back(tflite::CreateOperatorCode(
      builder, /*deprecated_builtin_code=*/tflite::BuiltinOperator_ADD,
      /*custom_code=*/0, /*version=*/1, tflite::BuiltinOperator_ADD));

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));  // buffer 0: empty
  buffers.push_back(tflite::CreateBuffer(
      builder,
      builder.CreateVector(reinterpret_cast<const uint8_t*>(c0.data()),
                           c0.size() * sizeof(float))));  // buffer 1: c0
  buffers.push_back(tflite::CreateBuffer(
      builder,
      builder.CreateVector(reinterpret_cast<const uint8_t*>(c1.data()),
                           c1.size() * sizeof(float))));  // buffer 2: c1

  auto make_add_subgraph = [&](uint32_t const_buffer_idx,
                               const char* subgraph_name) {
    const std::vector<int32_t> shape = {1, 1, 1,
                                        static_cast<int32_t>(c0.size())};
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(shape), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString("x")));
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(shape), tflite::TensorType_FLOAT32,
        /*buffer=*/const_buffer_idx, builder.CreateString("c")));
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(shape), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString("y")));

    auto add_opts =
        tflite::CreateAddOptions(builder, tflite::ActivationFunctionType_NONE)
            .Union();
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;
    ops.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/0,
        builder.CreateVector(std::vector<int32_t>{0, 1}),
        builder.CreateVector(std::vector<int32_t>{2}),
        tflite::BuiltinOptions_AddOptions, add_opts));

    return tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors),
        builder.CreateVector(std::vector<int32_t>{0}),
        builder.CreateVector(std::vector<int32_t>{2}),
        builder.CreateVector(ops), builder.CreateString(subgraph_name));
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  subgraphs.push_back(make_add_subgraph(/*const_buffer_idx=*/1, "stage_0"));
  subgraphs.push_back(make_add_subgraph(/*const_buffer_idx=*/2, "stage_1"));

  auto model = tflite::CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(opcodes),
      builder.CreateVector(subgraphs), builder.CreateString("two_stage_add"),
      builder.CreateVector(buffers));
  builder.Finish(model, tflite::ModelIdentifier());
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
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
        builder.CreateVector(zero_points),
        tflite::QuantizationDetails_NONE, /*details=*/0,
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

  const std::string cache_dir = ::testing::TempDir();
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

  const std::string cache_dir = ::testing::TempDir();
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
       IdenticalWeightMultiLengthPrefillSharesOnDiskWeightCache) {
  constexpr int kInChannels = 8;
  constexpr int kOutChannels = 8;
  const std::vector<uint8_t> shared_w(kInChannels * kOutChannels, 33);
  const std::vector<uint8_t> shared_b =
      ToBytes({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});

  // Two subgraphs with identical topology and the SAME weight/bias buffer IDs,
  // differing only in activation sequence length (64 vs 128).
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
  const std::vector<uint8_t> zero_w(kInChannels * kOutChannels, 0);
  const std::vector<uint8_t> zeroed_weights_model_bytes =
      BuildMultiSubgraphQuantFcModel({zero_w, shared_b}, specs, kInChannels,
                                     kOutChannels);

  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token =
      absl::StrCat("multi_prefill_share_ir_", UseIrModel());

  std::vector<uint8_t> cold_packed_w;

  // Cold run initializes ONLY prefill_64 into the cache.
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

  // Warm run initializes ONLY prefill_128 against the same cache with zeroed
  // raw weights: it must compile its own program (different seq_len) while
  // hitting prefill_64's on-disk weight cache entry.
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
       SubgraphZeroPreservesLegacyProgramCacheFingerprint) {
  const std::vector<float> c0 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> c1 = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<uint8_t> model_bytes = BuildTwoSubgraphAddModel(c0, c1);

  const std::string cache_dir = ::testing::TempDir();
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

INSTANTIATE_TEST_SUITE_P(
    GraphAndIrPipelines, DelegateKernelCacheCollisionTest, ::testing::Bool(),
    [](const ::testing::TestParamInfo<bool>& info) {
      return info.param ? "IrModel" : "GraphFloat32";
    });

}  // namespace
}  // namespace litert::ml_drift
