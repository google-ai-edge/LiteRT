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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/graph_adapter.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "ml_drift_delegate/tflite/model_builder.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/interpreter.h"
#include "tflite/kernels/register.h"
#include "tflite/schema/schema_generated.h"

namespace litert::ml_drift {
namespace {

using ::absl_testing::IsOk;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

class FakeGpuInferenceContext final : public GpuInferenceContext {
 public:
  absl::StatusOr<::ml_drift::GpuSpatialTensor*> GetSpatialTensor(
      ::ml_drift::ValueId) override {
    return absl::UnimplementedError("unused");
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
    return absl::UnimplementedError("unused");
  }
  absl::Status WriteDataToWeightTensor(::ml_drift::ValueId,
                                       absl::Span<const uint8_t>) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status ReadWeightTensorToDescriptor(
      ::ml_drift::ValueId, ::ml_drift::TensorDescriptor&) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status Dispatch() override { return absl::OkStatus(); }
  absl::StatusOr<GpuEventHandle> GetPreDispatchEvent() override {
    return absl::NotFoundError("none");
  }
  absl::StatusOr<GpuEventHandle> GetPostDispatchEvent(bool) override {
    return absl::NotFoundError("none");
  }
  absl::Status WaitForEventsCompleted(absl::Span<GpuEventHandle>,
                                      bool) override {
    return absl::OkStatus();
  }
  absl::Status PreConvert(bool) override { return absl::OkStatus(); }
  absl::Status PostConvert(bool) override { return absl::OkStatus(); }
  absl::Status Profile(::ml_drift::ProfilingInfo&) override {
    return absl::UnimplementedError("unused");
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
};

class FakeGpuBackend final : public GpuBackend {
 public:
  absl::string_view GetBackendName() override { return "FakeGpu"; }
  absl::string_view GetSerializedDataPrefix() override { return "fake"; }
  absl::StatusOr<::ml_drift::GpuInfo> GetInfo() override {
    ::ml_drift::GpuInfo gpu_info;
    gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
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
    gpu_info.vendor = ::ml_drift::GpuVendor::kQualcomm;
    gpu_info.adreno_info.generation = ::ml_drift::AdrenoInfo::Generation::kGen7;
    return gpu_info;
  }
  absl::StatusOr<::ml_drift::TensorStorageType> GetFastestStorageType()
      override {
    return ::ml_drift::TensorStorageType::kBuffer;
  }
  absl::StatusOr<GpuMemoryHandle> GetGpuMemoryAllocated(
      const GpuTensorBufferPtr&) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<GpuEventHandle> GetGpuEventAssociated(
      const GpuTensorBufferPtr&) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status AssociateGpuEvent(GpuEventHandle, LiteRtEnvironment,
                                 GpuTensorBufferPtr&) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status WaitForCompletion() override { return absl::OkStatus(); }
  absl::StatusOr<GpuBufferRequirements> GetGpuBufferRequirements(
      ::ml_drift::TensorStorageType, ::ml_drift::DataType) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<GpuBufferRequirements>
  GetGpuBufferRequirementsForNonExternalTensors() override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> CreateInferenceContext(
      const ::ml_drift::CreateGpuModelInfo&, ::ml_drift::GpuModel&,
      std::vector<uint8_t>*, bool) override {
    return std::make_unique<FakeGpuInferenceContext>();
  }
  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> RestoreInferenceContext(
      const ::ml_drift::CreateGpuModelInfo&,
      absl::Span<const uint8_t>) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<::ml_drift::SharedMemoryManager>>
  CreateSharedMemoryManager(const ::ml_drift::CreateGpuModelInfo&,
                            std::unique_ptr<::ml_drift::GraphAdapter>,
                            TfLiteContext*, MlDriftDelegateData&,
                            ::ml_drift::SerializationWeightCache*) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::vector<
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>>>
  GetBatchesForWeightsPreparation(::ml_drift::WeightsManager*,
                                  size_t) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatch(
      ::ml_drift::WeightsManager*,
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>&)
      override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatches(::ml_drift::WeightsManager*, size_t) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<GpuTensorWrapper>> CreateTensorWrapper(
      const ::ml_drift::TensorDescriptor&, GpuMemoryHandle) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status ReadSpatialTensorToDescriptor(
      ::ml_drift::GpuSpatialTensor&, ::ml_drift::TensorDescriptor&) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status ReadSpatialTensorData(::ml_drift::GpuSpatialTensor&,
                                     absl::Span<uint8_t>) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status UpdateSpatialTensor(::ml_drift::GpuSpatialTensor*,
                                   const ::ml_drift::TensorDescriptor&, size_t,
                                   ReleaseDataCallback) override {
    return absl::UnimplementedError("unused");
  }
  absl::Status ReleaseSpatialTensorMemory(
      ::ml_drift::GpuSpatialTensor*) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBuffer(
      GpuMemoryHandle) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBufferWithSize(
      ::ml_drift::DataType, size_t, bool) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<Tensor2BufferConverter>>
  CreateTensor2BufferConverter(const ::ml_drift::TensorDescriptor&,
                               const ::ml_drift::BufferDescriptor&) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<std::unique_ptr<Buffer2TensorConverter>>
  CreateBuffer2TensorConverter(const ::ml_drift::BufferDescriptor&,
                               const ::ml_drift::TensorDescriptor&) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForIntermediateTensors()
      const override {
    return 0;
  }
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForConstantTensors()
      const override {
    return 0;
  }
};

class TestDelegateKernel final : public DelegateKernel {
 protected:
  absl::Status UpdateCreateInfoWithExternalTensors(
      TfLiteContext*, ::ml_drift::CreateGpuModelInfo&,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&,
      const std::vector<::ml_drift::TensorRef<::ml_drift::BHWC>>&,
      const absl::flat_hash_set<::ml_drift::ValueId>&) override {
    return absl::OkStatus();
  }
};

struct TestDelegateHarness {
  MlDriftDelegateData data;
  TfLiteDelegate delegate = TfLiteDelegateCreate();
  TestDelegateKernel* kernel = nullptr;

  TestDelegateHarness() {
    data.options = std::make_unique<MlDriftDelegateOptions>();
    data.options->use_buffer_storage_type = true;
    data.backend = std::make_unique<FakeGpuBackend>();
    data.calculation_precision = ::ml_drift::CalculationsPrecision::kF32;

    delegate.data_ = this;
    delegate.flags = kTfLiteDelegateFlagsNone;
    delegate.Prepare = &PrepareDelegate;
  }

  static TfLiteStatus PrepareDelegate(TfLiteContext* context,
                                      TfLiteDelegate* delegate) {
    // Temporarily point delegate->data_ at MlDriftDelegateData for
    // DelegateKernel::Initialize().
    TfLiteRegistration registration{};
    registration.init = [](TfLiteContext* ctx, const char* buffer,
                           size_t) -> void* {
      const auto* params =
          reinterpret_cast<const TfLiteDelegateParams*>(buffer);
      auto* h = reinterpret_cast<TestDelegateHarness*>(params->delegate->data_);
      TfLiteDelegate kernel_delegate = *params->delegate;
      kernel_delegate.data_ = &h->data;
      TfLiteDelegateParams kernel_params = *params;
      kernel_params.delegate = &kernel_delegate;

      auto kernel = std::make_unique<TestDelegateKernel>();
      if (!kernel->Initialize(ctx, &kernel_params).ok()) {
        return nullptr;
      }
      h->kernel = kernel.get();
      return kernel.release();
    };
    registration.free = [](TfLiteContext*, void* buffer) {
      delete reinterpret_cast<TestDelegateKernel*>(buffer);
    };
    registration.prepare = [](TfLiteContext* ctx,
                              TfLiteNode* node) -> TfLiteStatus {
      auto* k = reinterpret_cast<TestDelegateKernel*>(node->user_data);
      if (k == nullptr) return kTfLiteError;
      if (!k->GetRequiredTemporaries(ctx, node, &node->temporaries).ok()) {
        return kTfLiteError;
      }
      return kTfLiteOk;
    };
    registration.invoke = [](TfLiteContext* ctx,
                             TfLiteNode* node) -> TfLiteStatus {
      auto* k = reinterpret_cast<TestDelegateKernel*>(node->user_data);
      if (k == nullptr) return kTfLiteError;
      if (k->HasQuantizedTensors() && !k->DequantizeInputs(ctx).ok()) {
        return kTfLiteError;
      }
      if (!k->Dispatch(ctx).ok()) {
        return kTfLiteError;
      }
      if (k->HasQuantizedTensors() && !k->QuantizeOutputs(ctx).ok()) {
        return kTfLiteError;
      }
      return kTfLiteOk;
    };

    TfLiteIntArray* ops_to_replace = GetOpsToReplace(
        context, /*allow_quant_ops=*/true, /*max_delegated_partitions=*/1);
    TfLiteStatus status = context->ReplaceNodeSubsetsWithDelegateKernels(
        context, registration, ops_to_replace, delegate);
    TfLiteIntArrayFree(ops_to_replace);
    return status;
  }

  std::vector<int> GetDelegatedTemporaries(
      const tflite::Interpreter& interpreter) const {
    for (int node_idx : interpreter.execution_plan()) {
      const auto* pair = interpreter.node_and_registration(node_idx);
      if (pair != nullptr && pair->first.user_data == kernel &&
          pair->first.temporaries != nullptr) {
        return std::vector<int>(
            pair->first.temporaries->data,
            pair->first.temporaries->data + pair->first.temporaries->size);
      }
    }
    return {};
  }
};

constexpr TfLiteQuantization kNoQuantization = {kTfLiteNoQuantization, nullptr};

TfLiteQuantization MakeAffineQuantization(float scale, int32_t zero_point) {
  auto* params = static_cast<TfLiteAffineQuantization*>(
      std::malloc(sizeof(TfLiteAffineQuantization)));
  params->scale = TfLiteFloatArrayCreate(1);
  params->scale->data[0] = scale;
  params->zero_point = TfLiteIntArrayCreate(1);
  params->zero_point->data[0] = zero_point;
  params->quantized_dimension = 0;
  return TfLiteQuantization{kTfLiteAffineQuantization, params};
}

// An unconsumed quantized op inside the delegated partition leaves an
// affine-quantized intermediate tensor with no consumers and no arena
// allocation (`data.raw == nullptr`). `DelegateKernel` must exclude it from
// `output_indices_` and `temporaries` so `QuantizeOutputs()` does not
// dereference a null buffer.
TEST(DelegateKernelTest, ExcludesUnconsumedQuantizedIntermediateFromOutputs) {
  TestDelegateHarness harness;
  tflite::Interpreter interpreter;
  tflite::ops::builtin::BuiltinOpResolver resolver;

  // Tensors:
  //   0: input (f32 [1, 2, 2, 2])
  //   1: dead_int8 (int8 [1, 2, 2, 2], affine) -- produced by dead QUANTIZE
  //   2: live_int8 (int8 [1, 2, 2, 2], affine) -- consumed by DEQUANTIZE
  //   3: output (f32 [1, 2, 2, 2])             -- graph output
  ASSERT_EQ(interpreter.AddTensors(4), kTfLiteOk);
  ASSERT_EQ(interpreter.SetInputs({0}), kTfLiteOk);
  ASSERT_EQ(interpreter.SetOutputs({3}), kTfLiteOk);

  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                0, kTfLiteFloat32, "in", {1, 2, 2, 2}, kNoQuantization),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                1, kTfLiteInt8, "dead_int8", {1, 2, 2, 2},
                MakeAffineQuantization(0.5f, 0)),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                2, kTfLiteInt8, "live_int8", {1, 2, 2, 2},
                MakeAffineQuantization(0.5f, 0)),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                3, kTfLiteFloat32, "out", {1, 2, 2, 2}, kNoQuantization),
            kTfLiteOk);

  const TfLiteRegistration* quantize_reg =
      resolver.FindOp(tflite::BuiltinOperator_QUANTIZE, /*version=*/2);
  const TfLiteRegistration* dequantize_reg =
      resolver.FindOp(tflite::BuiltinOperator_DEQUANTIZE, /*version=*/2);
  ASSERT_NE(quantize_reg, nullptr);
  ASSERT_NE(dequantize_reg, nullptr);

  ASSERT_EQ(interpreter.AddNodeWithParameters({0}, {1}, nullptr, 0, nullptr,
                                              quantize_reg),
            kTfLiteOk);
  ASSERT_EQ(interpreter.AddNodeWithParameters({0}, {2}, nullptr, 0, nullptr,
                                              quantize_reg),
            kTfLiteOk);
  ASSERT_EQ(interpreter.AddNodeWithParameters({2}, {3}, nullptr, 0, nullptr,
                                              dequantize_reg),
            kTfLiteOk);

  ASSERT_EQ(interpreter.ModifyGraphWithDelegate(&harness.delegate), kTfLiteOk);
  ASSERT_NE(harness.kernel, nullptr);
  ASSERT_EQ(interpreter.AllocateTensors(), kTfLiteOk);

  // Confirm TFLite's ArenaPlanner did not allocate `dead_int8` (tensor 1).
  EXPECT_EQ(interpreter.tensor(1)->data.raw, nullptr);
  // Only the actual delegate output (tensor 3) should be tracked.
  EXPECT_THAT(harness.kernel->GetOutputIndices(), ElementsAre(3));
  // No dequantized temporary should be requested for `dead_int8`.
  EXPECT_THAT(harness.GetDelegatedTemporaries(interpreter), IsEmpty());

  // Invoke (including QuantizeOutputs) must succeed without null-dereference.
  ASSERT_EQ(interpreter.Invoke(), kTfLiteOk);
}

// Verify that an actual quantized delegate output (present in
// `delegate_params->output_tensors`) is still tracked, allocated a dequantized
// temporary, and quantized during Invoke().
TEST(DelegateKernelTest, PreservesQuantizedDelegateOutput) {
  TestDelegateHarness harness;
  tflite::Interpreter interpreter;
  tflite::ops::builtin::BuiltinOpResolver resolver;

  // Tensors:
  //   0: input (f32 [1, 1, 2, 2])
  //   1: output_int8 (int8 [1, 1, 2, 2], affine) -- graph output
  ASSERT_EQ(interpreter.AddTensors(2), kTfLiteOk);
  ASSERT_EQ(interpreter.SetInputs({0}), kTfLiteOk);
  ASSERT_EQ(interpreter.SetOutputs({1}), kTfLiteOk);

  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                0, kTfLiteFloat32, "in", {1, 1, 2, 2}, kNoQuantization),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                1, kTfLiteInt8, "out_int8", {1, 1, 2, 2},
                MakeAffineQuantization(0.5f, 0)),
            kTfLiteOk);

  const TfLiteRegistration* quantize_reg =
      resolver.FindOp(tflite::BuiltinOperator_QUANTIZE, /*version=*/2);
  ASSERT_NE(quantize_reg, nullptr);
  ASSERT_EQ(interpreter.AddNodeWithParameters({0}, {1}, nullptr, 0, nullptr,
                                              quantize_reg),
            kTfLiteOk);

  ASSERT_EQ(interpreter.ModifyGraphWithDelegate(&harness.delegate), kTfLiteOk);
  ASSERT_NE(harness.kernel, nullptr);
  ASSERT_EQ(interpreter.AllocateTensors(), kTfLiteOk);

  // The output index should be the newly created fp32 twin of tensor 1.
  ASSERT_EQ(harness.kernel->GetOutputIndices().size(), 1);
  const int fp_out_idx =
      static_cast<int>(harness.kernel->GetOutputIndices()[0]);
  EXPECT_NE(fp_out_idx, 1);
  EXPECT_EQ(interpreter.tensor(fp_out_idx)->type, kTfLiteFloat32);
  EXPECT_NE(interpreter.tensor(1)->data.int8, nullptr);
  EXPECT_NE(interpreter.tensor(fp_out_idx)->data.f, nullptr);
  EXPECT_THAT(harness.GetDelegatedTemporaries(interpreter),
              ElementsAre(fp_out_idx));

  // Populate the fp32 temporary and verify QuantizeOutputs quantizes into
  // tensor 1.
  float* fp_out = interpreter.tensor(fp_out_idx)->data.f;
  fp_out[0] = -1.0f;
  fp_out[1] = -0.5f;
  fp_out[2] = 0.0f;
  fp_out[3] = 1.0f;
  ASSERT_THAT(
      harness.kernel->QuantizeOutputs(interpreter.primary_subgraph().context()),
      IsOk());
  const int8_t* q_out = interpreter.tensor(1)->data.int8;
  EXPECT_THAT(std::vector<int8_t>(q_out, q_out + 4), ElementsAre(-2, -1, 0, 2));
}

// Verify that when a multi-output op (SPLIT_V) has an unused output, only the
// output in `delegate_params->output_tensors` is tracked in `output_indices_`.
TEST(DelegateKernelTest, ExcludesUnusedOutputOfMultiOutputOp) {
  TestDelegateHarness harness;
  tflite::Interpreter interpreter;
  tflite::ops::builtin::BuiltinOpResolver resolver;

  // Tensors:
  //   0: input (f32 [1, 1, 2, 4])
  //   1: split_sizes (const i32 [2] = {2, 2})
  //   2: axis (const i32 [] = 3)
  //   3: live_out (f32 [1, 1, 2, 2]) -- graph output
  //   4: unused_out (f32 [1, 1, 2, 2]) -- unused sibling output
  ASSERT_EQ(interpreter.AddTensors(5), kTfLiteOk);
  ASSERT_EQ(interpreter.SetInputs({0}), kTfLiteOk);
  ASSERT_EQ(interpreter.SetOutputs({3}), kTfLiteOk);

  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                0, kTfLiteFloat32, "in", {1, 1, 2, 4}, kNoQuantization),
            kTfLiteOk);
  static const int32_t kSplitSizes[2] = {2, 2};
  ASSERT_EQ(
      interpreter.SetTensorParametersReadOnly(
          1, kTfLiteInt32, "sizes", {2}, kNoQuantization,
          reinterpret_cast<const char*>(kSplitSizes), sizeof(kSplitSizes)),
      kTfLiteOk);
  static const int32_t kAxis = 3;
  ASSERT_EQ(interpreter.SetTensorParametersReadOnly(
                2, kTfLiteInt32, "axis", {}, kNoQuantization,
                reinterpret_cast<const char*>(&kAxis), sizeof(kAxis)),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                3, kTfLiteFloat32, "live_out", {1, 1, 2, 2}, kNoQuantization),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                4, kTfLiteFloat32, "unused_out", {1, 1, 2, 2}, kNoQuantization),
            kTfLiteOk);

  const TfLiteRegistration* split_v_reg =
      resolver.FindOp(tflite::BuiltinOperator_SPLIT_V, /*version=*/1);
  ASSERT_NE(split_v_reg, nullptr);
  auto* split_v_params =
      static_cast<TfLiteSplitVParams*>(std::malloc(sizeof(TfLiteSplitVParams)));
  split_v_params->num_splits = 2;
  ASSERT_EQ(interpreter.AddNodeWithParameters({0, 1, 2}, {3, 4}, nullptr, 0,
                                              split_v_params, split_v_reg),
            kTfLiteOk);

  ASSERT_EQ(interpreter.ModifyGraphWithDelegate(&harness.delegate), kTfLiteOk);
  ASSERT_NE(harness.kernel, nullptr);
  ASSERT_EQ(interpreter.AllocateTensors(), kTfLiteOk);

  EXPECT_THAT(harness.kernel->GetOutputIndices(), ElementsAre(3));
  ASSERT_EQ(interpreter.Invoke(), kTfLiteOk);
}

}  // namespace
}  // namespace litert::ml_drift
