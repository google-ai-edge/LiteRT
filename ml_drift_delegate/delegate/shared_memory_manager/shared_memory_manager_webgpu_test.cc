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

#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager_webgpu.h"

#include <utility>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif  // !defined(_WIN32)

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift
#include "ml_drift/webgpu/inference_context.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/testing/webgpu_test.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_api_util.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/shared_memory_manager/gf32_graph_adapter.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/ir_graph_adapter.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager_webgpu_common.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"

namespace ml_drift {

using ::testing::status::StatusIs;

class SharedMemoryManagerTest : public webgpu::WebGpuOperationTest {};

TEST_F(SharedMemoryManagerTest, GetNonExistingExternalTensor) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap quant_param_tensors;
  CreateGpuModelInfo create_info;
  GraphFloat32 graph;

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, quant_param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);
  SharedMemoryManager::GlobalId non_existing_global_id =
      SharedMemoryManager::GlobalId::BuildSourceId(0);
  EXPECT_THAT(manager->GetExternalConstantTensor(non_existing_global_id),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(SharedMemoryManagerTest, CreateExternalFloatTensorF16FromF32) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  Value* input = graph.NewValue();
  Value* output = graph.NewValue();
  graph.AddConsumer(node->id, input->id);
  graph.SetProducer(node->id, output->id);
  input->tensor.shape = BHWC(1, 1, 1, 10);

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);
  int global_tensor_id = 0;
  TfLiteTensor tflite_tensor;
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  std::vector<float> dummy(10);
  tflite_tensor.type = TfLiteType::kTfLiteFloat32;
  tflite_tensor.dims = TfLiteIntArrayCreate(1);
  tflite_tensor.dims->data[0] = 10;
  tflite_tensor.data.f = dummy.data();
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  context.tensors_size = 1;
  context.tensors = &tflite_tensor;
  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = global_tensor_id;

  // Check that the non-existing global id is not found.
  SharedMemoryManager::GlobalId non_existing_global_id =
      SharedMemoryManager::GlobalId::BuildSourceId(1234);
  EXPECT_THAT(manager->GetExternalConstantTensor(non_existing_global_id),
              StatusIs(absl::StatusCode::kInternal));

  // `buffer_id_to_spatial_tensor` stores the Gpu tensors that are shared
  // between different signatures of the same tflite model.
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 0);
  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);
  // Emulate the call from the second signature
  local_to_global_id_map.clear();
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  // For running the second signature, the Gpu tensors should be reused, so the
  // number of the shared Gpu tensors should remain the same.
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);

  ASSERT_EQ(local_to_global_id_map.size(), 1);
  for (auto& [_, global_id] : local_to_global_id_map) {
    ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                         manager->GetExternalConstantTensor(global_id));
    EXPECT_NE(external_tensor, nullptr);
    EXPECT_EQ(external_tensor->GetDescriptor().GetDataType(),
              DataType::kFloat16);
  }
  TfLiteIntArrayFree(tflite_tensor.dims);
}

TEST_F(SharedMemoryManagerTest, CreateExternalFloatTensorF16FromF16) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  Value* input = graph.NewValue();
  Value* output = graph.NewValue();
  graph.AddConsumer(node->id, input->id);
  graph.SetProducer(node->id, output->id);
  input->tensor.shape = BHWC(1, 1, 1, 10);

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);
  int global_tensor_id = 0;
  TfLiteTensor tflite_tensor;
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  std::vector<TfLiteFloat16> dummy(10);
  tflite_tensor.type = TfLiteType::kTfLiteFloat16;
  tflite_tensor.dims = TfLiteIntArrayCreate(1);
  tflite_tensor.dims->data[0] = 10;
  tflite_tensor.data.f16 = dummy.data();
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  context.tensors_size = 1;
  context.tensors = &tflite_tensor;
  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = global_tensor_id;

  // `buffer_id_to_spatial_tensor` stores the Gpu tensors that are shared
  // between different signatures of the same tflite model.
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 0);
  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);

  ASSERT_EQ(local_to_global_id_map.size(), 1);
  for (auto& [_, global_id] : local_to_global_id_map) {
    ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                         manager->GetExternalConstantTensor(global_id));
    EXPECT_NE(external_tensor, nullptr);
    EXPECT_EQ(external_tensor->GetDescriptor().GetDataType(),
              DataType::kFloat16);
  }
  TfLiteIntArrayFree(tflite_tensor.dims);
}

TEST_F(SharedMemoryManagerTest, CreateExternalFloatTensorF32FromF16) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  Value* input = graph.NewValue();
  Value* output = graph.NewValue();
  graph.AddConsumer(node->id, input->id);
  graph.SetProducer(node->id, output->id);
  input->tensor.shape = BHWC(1, 1, 1, 10);
  input->tensor.type = DataType::kFloat16;

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);
  int global_tensor_id = 0;
  TfLiteTensor tflite_tensor;
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  std::vector<TfLiteFloat16> dummy(10);
  tflite_tensor.type = TfLiteType::kTfLiteFloat16;
  tflite_tensor.dims = TfLiteIntArrayCreate(1);
  tflite_tensor.dims->data[0] = 10;
  tflite_tensor.data.f16 = dummy.data();
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  context.tensors_size = 1;
  context.tensors = &tflite_tensor;
  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = global_tensor_id;

  // `buffer_id_to_spatial_tensor` stores the Gpu tensors that are shared
  // between different signatures of the same tflite model.
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 0);
  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);

  ASSERT_EQ(local_to_global_id_map.size(), 1);
  for (auto& [_, global_id] : local_to_global_id_map) {
    ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                         manager->GetExternalConstantTensor(global_id));
    EXPECT_NE(external_tensor, nullptr);
    EXPECT_EQ(external_tensor->GetDescriptor().GetDataType(),
              DataType::kFloat16);
  }
  TfLiteIntArrayFree(tflite_tensor.dims);
}

TEST_F(SharedMemoryManagerTest, CreateExternalFloatTensorF32FromF32) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  Value* input = graph.NewValue();
  Value* output = graph.NewValue();
  graph.AddConsumer(node->id, input->id);
  graph.SetProducer(node->id, output->id);
  input->tensor.shape = BHWC(1, 1, 1, 10);
  input->tensor.type = DataType::kFloat32;

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);
  int global_tensor_id = 0;
  TfLiteTensor tflite_tensor;
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  std::vector<float> dummy(10);
  tflite_tensor.type = TfLiteType::kTfLiteFloat32;
  tflite_tensor.dims = TfLiteIntArrayCreate(1);
  tflite_tensor.dims->data[0] = 10;
  tflite_tensor.data.f = dummy.data();
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  context.tensors_size = 1;
  context.tensors = &tflite_tensor;
  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = global_tensor_id;

  // `buffer_id_to_spatial_tensor` stores the Gpu tensors that are shared
  // between different signatures of the same tflite model.
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 0);
  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);

  ASSERT_EQ(local_to_global_id_map.size(), 1);
  for (auto& [_, global_id] : local_to_global_id_map) {
    ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                         manager->GetExternalConstantTensor(global_id));
    EXPECT_NE(external_tensor, nullptr);
    EXPECT_EQ(external_tensor->GetDescriptor().GetDataType(),
              DataType::kFloat32);
  }
  TfLiteIntArrayFree(tflite_tensor.dims);
}

TEST_F(SharedMemoryManagerTest, CreateExternalQuantizedTensor) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap quant_param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  Value* input = graph.NewValue();
  Value* output = graph.NewValue();
  graph.AddConsumer(node->id, input->id);
  graph.SetProducer(node->id, output->id);
  input->tensor.shape = BHWC(1, 1, 1, 10);

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, quant_param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);
  int global_tensor_id = 0;
  TfLiteTensor tflite_tensor;
  tflite_tensor.quantization.type = kTfLiteAffineQuantization;
  tflite_tensor.type = TfLiteType::kTfLiteInt8;
  std::vector<int8_t> dummy(10);
  tflite_tensor.data.int8 = dummy.data();
  tflite_tensor.dims = TfLiteIntArrayCreate(1);
  tflite_tensor.dims->data[0] = 10;

  tflite_tensor.quantization.params = new TfLiteAffineQuantization();
  TfLiteAffineQuantization* quant_params =
      static_cast<TfLiteAffineQuantization*>(tflite_tensor.quantization.params);
  quant_params->quantized_dimension = 0;
  quant_params->scale = TfLiteFloatArrayCreate(1);
  quant_params->scale->data[0] = 1.0;
  quant_params->zero_point = TfLiteIntArrayCreate(1);
  quant_params->zero_point->data[0] = 0;
  context.tensors_size = 1;
  context.tensors = &tflite_tensor;
  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = global_tensor_id;

  // Check that the non-existing global id is not found.
  SharedMemoryManager::GlobalId non_existing_global_id =
      SharedMemoryManager::GlobalId::BuildSourceId(1234);
  EXPECT_THAT(manager->GetExternalConstantTensor(non_existing_global_id),
              StatusIs(absl::StatusCode::kInternal));

  // `buffer_id_to_spatial_tensor` and `quant_param_tensors` store the Gpu
  // tensors that are shared between different signatures of the same tflite
  // model.
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 0);
  EXPECT_EQ(quant_param_tensors.size(), 0);
  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);
  EXPECT_EQ(quant_param_tensors.size(), 2);
  // Emulate the call from the second signature
  local_to_global_id_map.clear();
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  // For running the second signature, the Gpu tensors should be reused, so the
  // number of the shared Gpu tensors should remain the same.
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);
  EXPECT_EQ(quant_param_tensors.size(), 2);

  ASSERT_EQ(local_to_global_id_map.size(), 3);
  for (auto& [_, global_id] : local_to_global_id_map) {
    ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                         manager->GetExternalConstantTensor(global_id));
    EXPECT_NE(external_tensor, nullptr);
  }
  TfLiteIntArrayFree(quant_params->zero_point);
  TfLiteFloatArrayFree(quant_params->scale);
  delete quant_params;
  TfLiteIntArrayFree(tflite_tensor.dims);
}

TEST_F(SharedMemoryManagerTest, CreateQuantizedTensorMixedPrecision) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap quant_param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  Value* input = graph.NewValue();
  Value* output = graph.NewValue();
  graph.AddConsumer(node->id, input->id);
  graph.SetProducer(node->id, output->id);
  input->tensor.shape = BHWC(1, 1, 1, 10);
  input->tensor.type = DataType::kFloat16;

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, quant_param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);
  int global_tensor_id = 0;
  TfLiteTensor tflite_tensor;
  tflite_tensor.quantization.type = kTfLiteAffineQuantization;
  tflite_tensor.type = TfLiteType::kTfLiteInt8;
  std::vector<int8_t> dummy(10);
  tflite_tensor.data.int8 = dummy.data();
  tflite_tensor.dims = TfLiteIntArrayCreate(1);
  tflite_tensor.dims->data[0] = 10;

  tflite_tensor.quantization.params = new TfLiteAffineQuantization();
  TfLiteAffineQuantization* quant_params =
      static_cast<TfLiteAffineQuantization*>(tflite_tensor.quantization.params);
  quant_params->quantized_dimension = 0;
  quant_params->scale = TfLiteFloatArrayCreate(1);
  quant_params->scale->data[0] = 1.0;
  quant_params->zero_point = TfLiteIntArrayCreate(1);
  quant_params->zero_point->data[0] = 0;
  context.tensors_size = 1;
  context.tensors = &tflite_tensor;
  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = global_tensor_id;

  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      input->id, shared_tflite_tensor, local_to_global_id_map));
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);
  EXPECT_EQ(quant_param_tensors.size(), 2);

  bool scale_zp_found = false;
  for (auto& [_, global_id] : local_to_global_id_map) {
    if (global_id.IsParamId()) {
      scale_zp_found = true;
      ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                           manager->GetExternalConstantTensor(global_id));
      EXPECT_NE(external_tensor, nullptr);
      EXPECT_EQ(external_tensor->GetDescriptor().GetDataType(),
                DataType::kFloat16);
    }
  }
  EXPECT_TRUE(scale_zp_found);

  TfLiteIntArrayFree(quant_params->zero_point);
  TfLiteFloatArrayFree(quant_params->scale);
  delete quant_params;
  TfLiteIntArrayFree(tflite_tensor.dims);
}

void RunBlockwiseQuantizationTest(
    const webgpu::ExecutionEnvironment& env, TfLiteType zp_type, int zp_size,
    const std::vector<int>& expected_zp_values, bool use_invalid_zp = false,
    bool expect_failure = false, absl::Span<const float> custom_scales = {},
    bool verify_denormals_clamped_on_gpu = false) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap quant_param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  node->operation.type = "fully_connected";
  Value* weights_val = graph.NewValue();
  graph.AddConsumer(node->id, weights_val->id);
  weights_val->tensor.shape = BHWC(100, 1, 1, 64);

  TfLiteContext context;
  std::vector<TfLiteTensor> tensors(3);
  context.tensors = tensors.data();
  context.tensors_size = 3;

  // 0: weights (INT8)
  tensors[0].type = TfLiteType::kTfLiteInt8;
  tensors[0].dims = TfLiteIntArrayCreate(2);
  tensors[0].dims->data[0] = 100;
  tensors[0].dims->data[1] = 64;
  std::vector<int8_t> weights_data(100 * 64, 1);
  tensors[0].data.int8 = weights_data.data();

  TfLiteBlockwiseQuantization* quant_params = new TfLiteBlockwiseQuantization();
  quant_params->scale = 1;
  quant_params->zero_point = use_invalid_zp ? -1 : 2;
  quant_params->blocksize = 32;
  tensors[0].quantization.type = kTfLiteBlockwiseQuantization;
  tensors[0].quantization.params = quant_params;

  // 1: scale (FP32)
  tensors[1].type = TfLiteType::kTfLiteFloat32;
  tensors[1].dims = TfLiteIntArrayCreate(2);
  tensors[1].dims->data[0] = 100;
  tensors[1].dims->data[1] = 2;
  std::vector<float> scale_data(100 * 2, 0.5f);
  if (!custom_scales.empty()) {
    ASSERT_EQ(custom_scales.size(), scale_data.size());
    scale_data.assign(custom_scales.begin(), custom_scales.end());
  }
  const std::vector<float> expected_scales = scale_data;
  tensors[1].data.f = scale_data.data();

  // 2: zero point
  std::vector<int32_t> zp_data_i32;
  std::vector<int64_t> zp_data_i64;
  std::vector<int8_t> zp_data_i8;

  tensors[2].type = zp_type;
  tensors[2].dims = TfLiteIntArrayCreate(zp_size == 1 ? 1 : 2);
  if (zp_size == 1) {
    tensors[2].dims->data[0] = 1;
  } else {
    tensors[2].dims->data[0] = 100;
    tensors[2].dims->data[1] = 2;
  }

  if (zp_type == kTfLiteInt32) {
    zp_data_i32.resize(zp_size, expected_zp_values[0]);
    if (zp_size > 1) {
      for (size_t i = 0; i < expected_zp_values.size(); ++i) {
        zp_data_i32[i] = expected_zp_values[i];
      }
    }
    tensors[2].data.i32 = zp_data_i32.data();
    tensors[2].bytes = zp_size * sizeof(int32_t);
  } else if (zp_type == kTfLiteInt64) {
    zp_data_i64.resize(zp_size, expected_zp_values[0]);
    if (zp_size > 1) {
      for (size_t i = 0; i < expected_zp_values.size(); ++i) {
        zp_data_i64[i] = expected_zp_values[i];
      }
    }
    tensors[2].data.i64 = zp_data_i64.data();
    tensors[2].bytes = zp_size * sizeof(int64_t);
  } else if (zp_type == kTfLiteInt8) {
    zp_data_i8.resize(zp_size, expected_zp_values[0]);
    if (zp_size > 1) {
      for (size_t i = 0; i < expected_zp_values.size(); ++i) {
        zp_data_i8[i] = expected_zp_values[i];
      }
    }
    tensors[2].data.int8 = zp_data_i8.data();
    tensors[2].bytes = zp_size * sizeof(int8_t);
  }

  auto manager = MakeSharedMemoryManagerWebgpu(
      env, create_info, std::make_unique<GraphFloat32Adapter>(graph), &context,
      buffer_id_to_spatial_tensor, quant_param_tensors,
      /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr,
      /*madvise_original_tensors=*/false);

  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = 0;

  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  absl::Status status = manager->RegisterExternalConstantTensors(
      weights_val->id, shared_tflite_tensor, local_to_global_id_map);

  if (expect_failure) {
    EXPECT_FALSE(status.ok());
    TfLiteIntArrayFree(tensors[0].dims);
    delete quant_params;
    TfLiteIntArrayFree(tensors[1].dims);
    TfLiteIntArrayFree(tensors[2].dims);
    return;
  }

  ASSERT_OK(status);

  const size_t expected_params = use_invalid_zp ? 1 : 2;
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);
  EXPECT_EQ(quant_param_tensors.size(), expected_params);
  // The original TFLite scale buffer must remain untouched even when fp16
  // denormal rewriting runs (e.g. if the model view is read-only).
  EXPECT_THAT(scale_data, ::testing::ElementsAreArray(expected_scales));

  int params_found = 0;
  for (auto& [_, global_id] : local_to_global_id_map) {
    if (global_id.IsParamId()) {
      params_found++;
      ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                           manager->GetExternalConstantTensor(global_id));
      EXPECT_NE(external_tensor, nullptr);
      EXPECT_EQ(external_tensor->GetDescriptor().GetDataType(),
                DataType::kFloat16);
      EXPECT_EQ(external_tensor->GetDescriptor().GetBHWCShape(),
                BHWC(1, 1, 25, 8));
      if (verify_denormals_clamped_on_gpu && params_found == 1) {
        TensorDescriptor readback;
        ASSERT_OK(static_cast<webgpu::SpatialTensor*>(external_tensor)
                      ->ToDescriptor(env.device(), &readback));
        std::vector<float> gpu_scales(
            readback.GetBHWCShape().DimensionsProduct());
        readback.DownloadData(gpu_scales.data());
        int clamped_pos = 0;
        int clamped_neg = 0;
        int zeros = 0;
        int normal_half = 0;
        for (float val : gpu_scales) {
          if (val > 5.0e-5f && val < 1.0e-4f) {
            ++clamped_pos;
          } else if (val < -5.0e-5f && val > -1.0e-4f) {
            ++clamped_neg;
          } else if (val == 0.0f) {
            ++zeros;
          } else if (val == 0.5f) {
            ++normal_half;
          }
        }
        EXPECT_EQ(clamped_pos, 50);
        EXPECT_EQ(clamped_neg, 50);
        EXPECT_EQ(zeros, 50);
        EXPECT_EQ(normal_half, 50);
      }
    }
  }
  EXPECT_EQ(params_found, static_cast<int>(expected_params));

  TfLiteIntArrayFree(tensors[0].dims);
  delete quant_params;
  TfLiteIntArrayFree(tensors[1].dims);
  TfLiteIntArrayFree(tensors[2].dims);
}

TEST_F(SharedMemoryManagerTest,
       CreateBlockwiseQuantizedTensorWithInt32ZeroPoints) {
  std::vector<int> expected_zp(200, 5);
  RunBlockwiseQuantizationTest(exec_env_.GetEnv(), kTfLiteInt32, 200,
                               expected_zp);
}

TEST_F(SharedMemoryManagerTest,
       CreateBlockwiseQuantizedTensorFailsWithInt64ZeroPoints) {
  std::vector<int> expected_zp(200, 5);
  RunBlockwiseQuantizationTest(exec_env_.GetEnv(), kTfLiteInt64, 200,
                               expected_zp,
                               /*use_invalid_zp=*/false,
                               /*expect_failure=*/true);
}

TEST_F(SharedMemoryManagerTest,
       CreateBlockwiseQuantizedTensorFailsWithInt8ZeroPoints) {
  std::vector<int> expected_zp(200, 5);
  RunBlockwiseQuantizationTest(exec_env_.GetEnv(), kTfLiteInt8, 200,
                               expected_zp,
                               /*use_invalid_zp=*/false,
                               /*expect_failure=*/true);
}

TEST_F(SharedMemoryManagerTest,
       CreateBlockwiseQuantizedTensorWithBroadcastZeroPoints) {
  std::vector<int> expected_zp(1, 5);
  RunBlockwiseQuantizationTest(exec_env_.GetEnv(), kTfLiteInt32, 1,
                               expected_zp);
}

TEST_F(SharedMemoryManagerTest, CreateBlockwiseQuantizedTensorSymmetric) {
  std::vector<int> expected_zp(200, 0);
  RunBlockwiseQuantizationTest(exec_env_.GetEnv(), kTfLiteInt32, 200,
                               expected_zp, /*use_invalid_zp=*/true);
}

TEST_F(SharedMemoryManagerTest,
       CreateBlockwiseQuantizedTensorDoesNotMutateDenormalFp32Scales) {
  std::vector<int> expected_zp(200, 0);
  std::vector<float> custom_scales(200);
  for (int i = 0; i < 200; ++i) {
    switch (i % 4) {
      case 0:
        custom_scales[i] = 1.0e-6f;
        break;
      case 1:
        custom_scales[i] = -2.0e-6f;
        break;
      case 2:
        custom_scales[i] = 0.0f;
        break;
      default:
        custom_scales[i] = 0.5f;
        break;
    }
  }
  RunBlockwiseQuantizationTest(exec_env_.GetEnv(), kTfLiteInt32, 200,
                               expected_zp, /*use_invalid_zp=*/true,
                               /*expect_failure=*/false, custom_scales,
                               /*verify_denormals_clamped_on_gpu=*/true);
}

// Integration coverage for the IR path: build an ir::IrModel, drive the unified
// SharedMemoryManager over it via IrModelAdapter, and assert the shared
// constant is mutated in place while its id stays stable. This mirrors the
// GraphFloat32 coverage above so IR support is not silently dropped when the
// GF32 path is updated. (The exhaustive IR-adapter logic lives in the
// host-runnable ir_graph_adapter_test.)
TEST_F(SharedMemoryManagerTest, IrSharedConstantIsMutatedInPlaceWithStableId) {
  ValueIdToSharedTensorMap buffer_id_to_spatial_tensor;
  ValueIdToSharedTensorMap quant_param_tensors;

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  ir::IrModel graph;
  ir::IrOp* op = graph.add_op();
  const uint32_t op_id = static_cast<uint32_t>(op->id);
  const uint32_t weights =
      static_cast<uint32_t>(graph.add_tensor(TensorDescriptor{})->id);
  const uint32_t output =
      static_cast<uint32_t>(graph.add_tensor(TensorDescriptor{})->id);
  // IrModel's AddConsumer/SetProducer take (tensor_id, op_id).
  graph.AddConsumer(weights, op_id);
  graph.SetProducer(output, op_id);
  graph.GetMutableTensor(weights)->desc.SetBHWCShape(BHWC(1, 1, 1, 10));
  graph.GetMutableTensor(weights)->desc.SetDataType(DataType::kFloat32);
  const uint32_t original_weights_id = weights;

  TfLiteContext context;
  auto manager = MakeSharedMemoryManagerWebgpu(
      exec_env_.GetEnv(), create_info, std::make_unique<IrModelAdapter>(graph),
      &context, buffer_id_to_spatial_tensor, quant_param_tensors,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*upload_executor=*/nullptr, /*madvise_original_tensors=*/false);

  TfLiteTensor tflite_tensor;
  tflite_tensor.quantization.type = kTfLiteNoQuantization;
  tflite_tensor.type = TfLiteType::kTfLiteFloat32;
  std::vector<float> dummy(10);
  tflite_tensor.dims = TfLiteIntArrayCreate(1);
  tflite_tensor.dims->data[0] = 10;
  tflite_tensor.data.f = dummy.data();
  context.tensors_size = 1;
  context.tensors = &tflite_tensor;
  ::litert::ml_drift::SharedTfliteTensor shared_tflite_tensor;
  shared_tflite_tensor.tflite_tensor_id = 0;
  shared_tflite_tensor.global_id = 0;

  absl::flat_hash_map<ml_drift::ValueId,
                      ml_drift::SharedMemoryManager::GlobalId>
      local_to_global_id_map;
  ASSERT_OK(manager->RegisterExternalConstantTensors(
      original_weights_id, shared_tflite_tensor, local_to_global_id_map));

  // Mutated in place: the consumer op still references the same id, the tensor
  // still exists, and its descriptor was updated to FLOAT16.
  ASSERT_EQ(graph.op(op_id)->inputs.size(), 1);
  EXPECT_EQ(static_cast<uint32_t>(graph.op(op_id)->inputs[0]),
            original_weights_id);
  ASSERT_NE(graph.tensor(original_weights_id), nullptr);
  EXPECT_EQ(graph.tensor(original_weights_id)->desc.GetDataType(),
            DataType::kFloat16);

  // The id map is keyed on the stable id.
  ASSERT_EQ(local_to_global_id_map.size(), 1);
  ASSERT_TRUE(local_to_global_id_map.contains(original_weights_id));
  ASSERT_OK_AND_ASSIGN(ml_drift::GpuSpatialTensor * external_tensor,
                       manager->GetExternalConstantTensor(
                           local_to_global_id_map.at(original_weights_id)));
  EXPECT_NE(external_tensor, nullptr);
  EXPECT_EQ(buffer_id_to_spatial_tensor.size(), 1);

  TfLiteIntArrayFree(tflite_tensor.dims);
}

#if !defined(_WIN32)
// Page-aligned anonymous mapping that stands in for tensor data restored from
// the weight cache, which is mmap'd and released through the
// ReleaseDataCallback. 16 KiB covers the largest page size (Apple silicon).
class MmapRegion {
 public:
  explicit MmapRegion(size_t size)
      : size_(AlignByN(size, 16384)),
        data_(static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0))) {
  }
  MmapRegion(const MmapRegion&) = delete;
  MmapRegion& operator=(const MmapRegion&) = delete;
  ~MmapRegion() {
    if (data_ != MAP_FAILED) munmap(data_, size_);
  }
  uint8_t* data() const { return data_; }

 private:
  size_t size_;
  uint8_t* data_;
};

class CreateSharedWebGpuTensorTest
    : public webgpu::WebGpuOperationTest,
      public ::testing::WithParamInterface<DataType> {};

TEST_P(CreateSharedWebGpuTensorTest, MmapedFloatBufferWithReleaseCallback) {
  TensorDescriptor desc(GetParam(), TensorStorageType::kBuffer, Layout::kHWC);
  desc.SetBHWCShape(BHWC(1, 2, 3, 8));
  const size_t size = desc.GetMemorySizeInBytes();
  std::vector<uint8_t> expected(size);
  for (size_t i = 0; i < size; ++i) {
    expected[i] = static_cast<uint8_t>(i * 7 + 3);
  }
  auto region = std::make_shared<MmapRegion>(size);
  ASSERT_NE(region->data(), MAP_FAILED);
  std::memcpy(region->data(), expected.data(), size);
  std::weak_ptr<MmapRegion> weak_region = region;
  ::litert::ml_drift::UnownedDataTensorDescriptor unowned_desc(
      desc, absl::MakeConstSpan(region->data(), size));
  // The callback owns the mapping, like the weight cache's mmap handle.
  auto release_data_callback = std::make_unique<std::function<void()>>(
      [region = std::move(region)]() mutable { region.reset(); });

  const webgpu::ExecutionEnvironment& env = exec_env_.GetEnv();
  std::unique_ptr<GpuSpatialTensor> tensor;
  ASSERT_OK(webgpu_internal::CreateSharedWebGpuTensor(
      env, unowned_desc, /*page_adjusted_offset=*/0,
      std::move(release_data_callback),
      /*has_prepacked_tflite_tensors=*/false, /*upload_executor=*/nullptr,
      webgpu_internal::UploadScheduling::kAllowInline, tensor));
  ASSERT_NE(tensor, nullptr);
  EXPECT_EQ(tensor->GetDescriptor().GetDataType(), GetParam());

#if defined(__APPLE__)
  // On Apple integrated GPUs the mmap'd data is wrapped without a copy, so the
  // mapping must stay alive while the tensor uses it.
  if (env.device().HasFeature(wgpu::FeatureName::HostMappedPointer) &&
      env.GetInfo().webgpu_info.is_integrated_gpu) {
    EXPECT_FALSE(weak_region.expired());
  }
#else
  // Elsewhere float data is copied, and the mapping is released right away.
  EXPECT_TRUE(weak_region.expired());
#endif  // defined(__APPLE__)

  TensorDescriptor readback;
  ASSERT_OK(static_cast<webgpu::SpatialTensor*>(tensor.get())
                ->ToDescriptor(env.device(), &readback));
  EXPECT_THAT(readback.GetData(), ::testing::ElementsAreArray(expected));
}

INSTANTIATE_TEST_SUITE_P(FloatTypes, CreateSharedWebGpuTensorTest,
                         ::testing::Values(DataType::kFloat16,
                                           DataType::kFloat32));
#endif  // !defined(_WIN32)

// Weights restored from the weight cache are tightly packed. Uploading them to
// a texture whose row size is not a multiple of 256 bytes must still produce
// the same texels when HostMappedPointer is enabled (falling back to
// CreateFromDescriptor() / queue.WriteTexture instead of CopyBufferToTexture).
// The parameter is the texture width in texels; kUint16 x 4 channels = 8 bytes
// per texel.
class TightlyPackedTextureUploadTest : public ::testing::TestWithParam<int> {};

TEST_P(TightlyPackedTextureUploadTest,
       CreateSharedWebGpuTensorUploadsTextureRows) {
  // The shared fixture does not request HostMappedPointer, which the upload
  // path under test needs. Request it like the delegate does.
  webgpu::ExecutionEnvironment env;
  ASSERT_OK(env.Initialize({.enable_host_mapped_pointer = true}));
  if (!env.device().HasFeature(wgpu::FeatureName::HostMappedPointer)) {
    GTEST_SKIP() << "The upload path under test needs HostMappedPointer.";
  }

  TensorDescriptor desc(DataType::kUint16, TensorStorageType::kTexture2D,
                        Layout::kHWC);
  desc.SetBHWCShape(BHWC(1, 7, GetParam(), 4));
  const size_t size = desc.GetMemorySizeInBytes();
  std::vector<uint8_t> expected(size);
  for (size_t i = 0; i < size; ++i) {
    expected[i] = static_cast<uint8_t>(i * 7 + 3);
  }
  desc.SetData(std::vector<uint8_t>(expected));

  std::unique_ptr<GpuSpatialTensor> tensor;
  ASSERT_OK(webgpu_internal::CreateSharedWebGpuTensor(
      env, desc, /*page_adjusted_offset=*/0,
      /*release_data_callback=*/nullptr,
      /*has_prepacked_tflite_tensors=*/false, /*upload_executor=*/nullptr,
      webgpu_internal::UploadScheduling::kAllowInline, tensor));
  ASSERT_NE(tensor, nullptr);

  TensorDescriptor readback;
  ASSERT_OK(static_cast<webgpu::SpatialTensor*>(tensor.get())
                ->ToDescriptor(env.device(), &readback));
  EXPECT_THAT(readback.GetData(), ::testing::ElementsAreArray(expected));
}

// Rows of 8, 40 and 96 bytes (not a multiple of 256), and of 256 and 2560
// bytes (already aligned).
INSTANTIATE_TEST_SUITE_P(Widths, TightlyPackedTextureUploadTest,
                         ::testing::Values(1, 5, 12, 32, 320));

class DeferredExternalFloatConversionTest
    : public webgpu::WebGpuOperationTest,
      public ::testing::WithParamInterface<CalculationsPrecision> {};

TEST_P(DeferredExternalFloatConversionTest, ConvertsBhwcHwcAndLinearOnGpu) {
  const CalculationsPrecision precision = GetParam();
  const DataType expected_dst_type =
      precision == CalculationsPrecision::kF16 ? DataType::kFloat16
                                               : DataType::kFloat32;
  const webgpu::ExecutionEnvironment& env = exec_env_.GetEnv();
  if (expected_dst_type == DataType::kFloat16 &&
      !env.GetInfo().SupportsFP16()) {
    GTEST_SKIP() << "WebGPU device does not support f16.";
  }

  CreateGpuModelInfo create_info;
  create_info.precision = precision;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* consumer = graph.NewNode();
  Value* out = graph.NewValue();
  graph.SetProducer(consumer->id, out->id);

  // 0: FLOAT32 [4, 6] -> BHWC(4, 1, 1, 6) (unaligned C, 2D weight)
  // 1: FLOAT32 [1, 2, 3, 5] -> HWC(1, 2, 3, 5)
  // 2: FLOAT32 [7] -> Linear(1, 1, 1, 7)
  // 3: FLOAT16 [4, 6] -> BHWC(4, 1, 1, 6)
  Value* v_bhwc_f32 = graph.NewValue();
  v_bhwc_f32->tensor.shape = BHWC(4, 1, 1, 6);
  v_bhwc_f32->tensor.type = DataType::kFloat32;
  graph.AddConsumer(consumer->id, v_bhwc_f32->id);

  Value* v_hwc_f32 = graph.NewValue();
  v_hwc_f32->tensor.shape = BHWC(1, 2, 3, 5);
  v_hwc_f32->tensor.type = DataType::kFloat32;
  graph.AddConsumer(consumer->id, v_hwc_f32->id);

  Value* v_linear_f32 = graph.NewValue();
  v_linear_f32->tensor.shape = BHWC(1, 1, 1, 7);
  v_linear_f32->tensor.type = DataType::kFloat32;
  graph.AddConsumer(consumer->id, v_linear_f32->id);

  Value* v_bhwc_f16 = graph.NewValue();
  v_bhwc_f16->tensor.shape = BHWC(4, 1, 1, 6);
  v_bhwc_f16->tensor.type = DataType::kFloat16;
  graph.AddConsumer(consumer->id, v_bhwc_f16->id);

  std::vector<float> bhwc_f32_data(24);
  for (int i = 0; i < 24; ++i) bhwc_f32_data[i] = (i - 12) * 0.25f;
  std::vector<float> hwc_f32_data(30);
  for (int i = 0; i < 30; ++i) hwc_f32_data[i] = (i - 15) * 0.5f;
  std::vector<float> linear_f32_data(7);
  for (int i = 0; i < 7; ++i) linear_f32_data[i] = (i + 1) * 0.125f;
  std::vector<half> bhwc_f16_data(24);
  for (int i = 0; i < 24; ++i) bhwc_f16_data[i] = half((i - 10) * 0.25f);

  std::vector<TfLiteTensor> tflite_tensors(4);
  std::vector<std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>>
      dims_guards;
  auto init_tensor = [&](TfLiteTensor& t, TfLiteType type,
                         std::initializer_list<int> shape, size_t bytes,
                         uint32_t dummy_id) {
    t = {};
    t.type = type;
    t.quantization.type = kTfLiteNoQuantization;
    t.bytes = bytes;
    dims_guards.emplace_back(TfLiteIntArrayCreate(shape.size()),
                             &TfLiteIntArrayFree);
    t.dims = dims_guards.back().get();
    int idx = 0;
    for (int d : shape) t.dims->data[idx++] = d;
    // Use an intentionally invalid pointer to verify CPU upload is never used.
    t.data.raw = reinterpret_cast<char*>(static_cast<uintptr_t>(dummy_id));
    t.data.raw_const = t.data.raw;
  };
  init_tensor(tflite_tensors[0], kTfLiteFloat32, {4, 6}, 24 * sizeof(float),
              101);
  init_tensor(tflite_tensors[1], kTfLiteFloat32, {1, 2, 3, 5},
              30 * sizeof(float), 102);
  init_tensor(tflite_tensors[2], kTfLiteFloat32, {7}, 7 * sizeof(float), 103);
  init_tensor(tflite_tensors[3], kTfLiteFloat16, {4, 6}, 24 * sizeof(half),
              104);

  TfLiteContext context = {};
  context.tensors = tflite_tensors.data();
  context.tensors_size = tflite_tensors.size();

  ValueIdToSharedTensorMap buffer_map;
  ValueIdToSharedTensorMap param_map;
  SharedMemoryManager manager(
      env.GetInfo(), create_info, std::make_unique<GraphFloat32Adapter>(graph),
      [&env](TensorDescriptor& tensor_desc, size_t page_adjusted_offset,
             ::litert::ml_drift::ReleaseDataCallback release_data_callback,
             std::unique_ptr<GpuSpatialTensor>& tensor) {
        return webgpu_internal::CreateSharedWebGpuTensor(
            env, tensor_desc, page_adjusted_offset,
            std::move(release_data_callback),
            /*has_prepacked_tflite_tensors=*/false, /*upload_executor=*/nullptr,
            webgpu_internal::UploadScheduling::kAllowInline, tensor);
      },
      &context, buffer_map, param_map, /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr, /*madvise_original_tensors=*/false,
      /*experimental_int4_unpacking=*/false,
      /*experimental_int2_unpacking=*/false,
      /*create_tensor_from_device_buffer_func=*/nullptr,
      /*maybe_bind_tensor_data_func=*/nullptr,
      /*packing_lookup_func=*/nullptr,
      /*maybe_get_external_buffer_id_func=*/
      [](int tflite_tensor_id) -> absl::StatusOr<uint32_t> {
        return static_cast<uint32_t>(101 + tflite_tensor_id);
      });
  manager.SetWeightsManager(std::make_shared<WeightsManager>());
  manager.EnableDeferredExternalFloatTensors();

  auto make_shared = [](int tflite_id, uint32_t global_id,
                        std::optional<Layout> layout = std::nullopt) {
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = tflite_id;
    info.global_id = global_id;
    info.layout = layout;
    return info;
  };

  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> local_to_global;
  ASSERT_OK(manager.RegisterExternalConstantTensors(
      v_bhwc_f32->id, make_shared(0, 101), local_to_global));
  ASSERT_OK(manager.RegisterExternalConstantTensors(
      v_hwc_f32->id, make_shared(1, 102), local_to_global));
  ASSERT_OK(manager.RegisterExternalConstantTensors(
      v_linear_f32->id, make_shared(2, 103, Layout::kLinear), local_to_global));
  ASSERT_OK(manager.RegisterExternalConstantTensors(
      v_bhwc_f16->id, make_shared(3, 104), local_to_global));

  GpuModel conversion_model;
  absl::flat_hash_map<ValueId, ValueId> io_mapping;
  std::vector<WeightsManager::UploadWeightsInfo> upload_infos;
  ASSERT_OK(manager.GetWeightsManager()->CreateConversionGpuModel(
      env.GetInfo(), &conversion_model, &io_mapping, &upload_infos));
  ASSERT_OK(manager.AppendDeferredFloatTensorConversions(
      &conversion_model, &io_mapping, &upload_infos));
  ASSERT_EQ(upload_infos.size(), 4);

  webgpu::InferenceContext conversion_ctx;
  ASSERT_OK(conversion_ctx.InitFromGpuModel(env, create_info,
                                            &conversion_model));

  // Upload raw external buffer bytes directly into each input wgpu::Buffer,
  // matching UploadWeightsOnWeb's queue.WriteBuffer behavior.
  const std::vector<absl::Span<const uint8_t>> raw_buffers = {
      absl::MakeConstSpan(
          reinterpret_cast<const uint8_t*>(bhwc_f32_data.data()),
          bhwc_f32_data.size() * sizeof(float)),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>(hwc_f32_data.data()),
                          hwc_f32_data.size() * sizeof(float)),
      absl::MakeConstSpan(
          reinterpret_cast<const uint8_t*>(linear_f32_data.data()),
          linear_f32_data.size() * sizeof(float)),
      absl::MakeConstSpan(
          reinterpret_cast<const uint8_t*>(bhwc_f16_data.data()),
          bhwc_f16_data.size() * sizeof(half)),
  };
  for (size_t i = 0; i < upload_infos.size(); ++i) {
    webgpu::SpatialTensor* src_tensor =
        conversion_ctx.GetTensor(upload_infos[i].input_id);
    ASSERT_NE(src_tensor, nullptr);
    const size_t aligned_size = (raw_buffers[i].size() + 3) & ~size_t{3};
    std::vector<uint8_t> aligned_bytes(aligned_size, 0);
    std::memcpy(aligned_bytes.data(), raw_buffers[i].data(),
                raw_buffers[i].size());
    env.queue().WriteBuffer(src_tensor->GetBufferHandle(), 0,
                            aligned_bytes.data(), aligned_bytes.size());
  }

  ASSERT_OK(conversion_ctx.AddToQueue(env));
  ASSERT_OK(webgpu::WaitUntilCompleted(env.queue(), env.device(),
                                       absl::Seconds(10)));

  auto verify_output = [&](ValueId main_model_id,
                           const TensorDescriptor& expected) {
    ValueId converted_id = 0;
    bool found = false;
    for (const auto& [dst_id, mapped_main_id] : io_mapping) {
      if (mapped_main_id == main_model_id) {
        converted_id = dst_id;
        found = true;
        break;
      }
    }
    ASSERT_TRUE(found);
    webgpu::SpatialTensor* gpu_out = conversion_ctx.GetTensor(converted_id);
    ASSERT_NE(gpu_out, nullptr);
    TensorDescriptor actual;
    ASSERT_OK(gpu_out->ToDescriptor(env.device(), &actual));
    EXPECT_EQ(actual.GetDataType(), expected.GetDataType());
    EXPECT_EQ(actual.GetLayout(), expected.GetLayout());
    EXPECT_EQ(actual.GetBHWCShape(), expected.GetBHWCShape());
    EXPECT_THAT(actual.GetData(),
                ::testing::ElementsAreArray(expected.GetData()));
  };

  auto build_expected_from_f32 = [&](const BHWC& shape, Layout layout,
                                     const std::vector<float>& src) {
    TensorDescriptor desc(expected_dst_type, TensorStorageType::kBuffer,
                          layout);
    desc.SetBHWCShape(shape);
    if (expected_dst_type == DataType::kFloat16) {
      std::vector<half> h(src.size());
      for (size_t i = 0; i < src.size(); ++i) h[i] = half(src[i]);
      desc.UploadData<half>(h.data());
    } else {
      desc.UploadData<float>(src.data());
    }
    return desc;
  };
  auto build_expected_from_f16 = [&](const BHWC& shape, Layout layout,
                                     const std::vector<half>& src) {
    TensorDescriptor desc(expected_dst_type, TensorStorageType::kBuffer,
                          layout);
    desc.SetBHWCShape(shape);
    if (expected_dst_type == DataType::kFloat16) {
      desc.UploadData<half>(src.data());
    } else {
      std::vector<float> f(src.size());
      for (size_t i = 0; i < src.size(); ++i) f[i] = static_cast<float>(src[i]);
      desc.UploadData<float>(f.data());
    }
    return desc;
  };

  verify_output(v_bhwc_f32->id,
                build_expected_from_f32(BHWC(4, 1, 1, 6), Layout::kBHWC,
                                        bhwc_f32_data));
  verify_output(v_hwc_f32->id,
                build_expected_from_f32(BHWC(1, 2, 3, 5), Layout::kHWC,
                                        hwc_f32_data));
  verify_output(v_linear_f32->id,
                build_expected_from_f32(BHWC(1, 1, 1, 7), Layout::kLinear,
                                        linear_f32_data));
  verify_output(v_bhwc_f16->id,
                build_expected_from_f16(BHWC(4, 1, 1, 6), Layout::kBHWC,
                                        bhwc_f16_data));
}

INSTANTIATE_TEST_SUITE_P(Precisions, DeferredExternalFloatConversionTest,
                         ::testing::Values(CalculationsPrecision::kF16,
                                           CalculationsPrecision::kF32));

}  // namespace ml_drift
