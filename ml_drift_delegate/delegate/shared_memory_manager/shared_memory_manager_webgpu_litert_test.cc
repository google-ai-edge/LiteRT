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

#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager_webgpu_litert.h"

#include <memory>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/shared_memory_manager/gf32_graph_adapter.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"

namespace ml_drift {
namespace {

using ::absl_testing::StatusIs;

TEST(SharedMemoryManagerWebgpuLitertTest,
     ExternalWeightWithoutWeightLoaderReturnsFailedPrecondition) {
  webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({.enable_host_mapped_pointer = false}));

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* fc = graph.NewNode();
  fc->operation.type = ToString(OperationType::kFullyConnectedInt8);
  Value* input = graph.NewValue();
  input->tensor.shape = BHWC(1, 1, 64, 4);
  input->tensor.type = DataType::kFloat32;
  Value* weights = graph.NewValue();
  weights->tensor.shape = BHWC(4, 1, 1, 4);
  weights->tensor.type = DataType::kInt8;
  Value* output = graph.NewValue();
  output->tensor.shape = BHWC(1, 1, 64, 4);
  output->tensor.type = DataType::kFloat32;
  graph.AddConsumer(fc->id, input->id);
  graph.AddConsumer(fc->id, weights->id);
  graph.SetProducer(fc->id, output->id);

  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> dims(
      TfLiteIntArrayCreate(2), &TfLiteIntArrayFree);
  dims->data[0] = 4;
  dims->data[1] = 4;
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)> scales(
      TfLiteFloatArrayCreate(4), &TfLiteFloatArrayFree);
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zps(
      TfLiteIntArrayCreate(4), &TfLiteIntArrayFree);
  for (int i = 0; i < 4; ++i) {
    scales->data[i] = 0.5f;
    zps->data[i] = 0;
  }
  TfLiteAffineQuantization quant = {};
  quant.scale = scales.get();
  quant.zero_point = zps.get();
  quant.quantized_dimension = 0;

  TfLiteTensor tensors[1] = {};
  tensors[0].type = kTfLiteInt8;
  tensors[0].dims = dims.get();
  tensors[0].data.raw_const = nullptr;
  tensors[0].bytes = 16;
  tensors[0].allocation_type = kTfLiteCustom;
  tensors[0].quantization = {kTfLiteAffineQuantization, &quant};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  const TensorIndexToExternalBufferIdMap external_buffer_id_map = {{0, 42}};

  auto mgr = MakeSharedMemoryManagerWebgpuLitert(
      env, /*runtime_context=*/nullptr, create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context, weights_map,
      params_map, /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr, /*upload_executor=*/nullptr,
      /*madvise_original_tensors=*/false, /*weight_loader=*/nullptr,
      &external_buffer_id_map);

  ::litert::ml_drift::SharedTfliteTensor shared_info;
  shared_info.tflite_tensor_id = 0;
  shared_info.global_id = 1;
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  EXPECT_THAT(
      mgr->RegisterExternalConstantTensors(weights->id, shared_info, ext),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(SharedMemoryManagerWebgpuLitertTest,
     ExternalFloatWeightWithoutWeightLoaderReturnsFailedPrecondition) {
  webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({.enable_host_mapped_pointer = false}));

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GraphFloat32 graph;
  Node* op = graph.NewNode();
  Value* weights = graph.NewValue();
  weights->tensor.shape = BHWC(1, 1, 1, 4);
  weights->tensor.type = DataType::kFloat32;
  Value* output = graph.NewValue();
  output->tensor.shape = BHWC(1, 1, 1, 4);
  output->tensor.type = DataType::kFloat32;
  graph.AddConsumer(op->id, weights->id);
  graph.SetProducer(op->id, output->id);

  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> dims(
      TfLiteIntArrayCreate(1), &TfLiteIntArrayFree);
  dims->data[0] = 4;

  TfLiteTensor tensors[1] = {};
  tensors[0].type = kTfLiteFloat32;
  tensors[0].dims = dims.get();
  tensors[0].data.raw_const = nullptr;
  tensors[0].bytes = 16;
  tensors[0].allocation_type = kTfLiteCustom;
  tensors[0].quantization.type = kTfLiteNoQuantization;

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  const TensorIndexToExternalBufferIdMap external_buffer_id_map = {{0, 42}};

  auto mgr = MakeSharedMemoryManagerWebgpuLitert(
      env, /*runtime_context=*/nullptr, create_info,
      std::make_unique<GraphFloat32Adapter>(graph), &context, weights_map,
      params_map, /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr, /*upload_executor=*/nullptr,
      /*madvise_original_tensors=*/false, /*weight_loader=*/nullptr,
      &external_buffer_id_map);

  ::litert::ml_drift::SharedTfliteTensor shared_info;
  shared_info.tflite_tensor_id = 0;
  shared_info.global_id = 2;
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  EXPECT_THAT(
      mgr->RegisterExternalConstantTensors(weights->id, shared_info, ext),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace ml_drift
