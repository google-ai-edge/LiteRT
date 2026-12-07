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

#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/gf32_graph_adapter.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"

namespace ml_drift {
namespace {

using ::absl_testing::StatusIs;

class FakeGpuSpatialTensor : public GpuSpatialTensor {
 public:
  explicit FakeGpuSpatialTensor(const TensorDescriptor& desc) : desc_(desc) {}

  int Width() const override { return desc_.GetBHWDCShape().w; }
  int Height() const override { return desc_.GetBHWDCShape().h; }
  int Depth() const override { return desc_.GetBHWDCShape().d; }
  int Channels() const override { return desc_.GetBHWDCShape().c; }
  int Slices() const override { return (Channels() + 3) / 4; }
  int Batch() const override { return desc_.GetBHWDCShape().b; }
  TensorDescriptor GetDescriptor() const override { return desc_; }

 private:
  TensorDescriptor desc_;
};

struct IntArrayGuard {
  IntArrayGuard(std::initializer_list<int> dims) {
    array = TfLiteIntArrayCreate(dims.size());
    int i = 0;
    for (int d : dims) array->data[i++] = d;
  }
  ~IntArrayGuard() { TfLiteIntArrayFree(array); }
  TfLiteIntArray* array;
};

TfLiteTensor MakeConstTensor(TfLiteType type, TfLiteIntArray* dims,
                             const void* data, size_t bytes) {
  TfLiteTensor tensor = {};
  tensor.type = type;
  tensor.dims = dims;
  tensor.data.raw_const = static_cast<const char*>(data);
  tensor.bytes = bytes;
  tensor.allocation_type = kTfLiteMmapRo;
  return tensor;
}

GpuInfo MakeDefaultGpuInfo() {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;
  gpu_info.vendor = GpuVendor::kNvidia;
  return gpu_info;
}

CreateGpuModelInfo MakeCreateInfo() {
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  return create_info;
}

struct BatchedFcGraph {
  GraphFloat32 graph;
  Value* input = nullptr;
  Value* weights = nullptr;
  Value* output = nullptr;
  Node* fc_node = nullptr;
};

BatchedFcGraph BuildBatchedFcGraph(const OHWI& weights_shape,
                                   OperationType fc_type) {
  BatchedFcGraph g;
  g.fc_node = g.graph.NewNode();
  g.fc_node->operation.type = ToString(fc_type);
  g.input = g.graph.NewValue();
  g.input->tensor.shape = BHWC(1, 1, 1, weights_shape.i);
  g.input->tensor.type = DataType::kFloat32;
  g.weights = g.graph.NewValue();
  g.weights->tensor.shape =
      BHWC(weights_shape.o, weights_shape.h, weights_shape.w, weights_shape.i);
  g.weights->tensor.type = DataType::kInt8;
  g.output = g.graph.NewValue();
  g.output->tensor.shape = BHWC(1, 1, 1, weights_shape.o);
  g.output->tensor.type = DataType::kFloat32;
  g.graph.AddConsumer(g.fc_node->id, g.input->id);
  g.graph.AddConsumer(g.fc_node->id, g.weights->id);
  g.graph.SetProducer(g.fc_node->id, g.output->id);
  return g;
}

std::vector<uint8_t> CopyTensorData(const GpuSpatialTensor& tensor) {
  const TensorDescriptor desc = tensor.GetDescriptor();
  const absl::Span<const uint8_t> data = desc.GetData();
  return std::vector<uint8_t>(data.begin(), data.end());
}

TEST(SharedMemoryManagerHostTest,
     BlockwiseV2BatchedWeightsHioAndHoiProduceMatchingDescriptors) {
  // Logical weights in (O=3, H=2, 1, I=4).
  // For each (o, h, i), value = (o * 8 + h * 4 + i) - 12.
  int8_t hio_data[24];
  int8_t hoi_data[24];
  for (int h = 0; h < 2; ++h) {
    for (int o = 0; o < 3; ++o) {
      for (int i = 0; i < 4; ++i) {
        const int8_t val = static_cast<int8_t>(o * 8 + h * 4 + i - 12);
        hio_data[(h * 4 + i) * 3 + o] = val;
        hoi_data[(h * 3 + o) * 4 + i] = val;
      }
    }
  }
  // Scales for (o, h) = (o + 1) + 10 * h.
  float scales_hio[6];
  float scales_hoi[6];
  for (int h = 0; h < 2; ++h) {
    for (int o = 0; o < 3; ++o) {
      const float s = static_cast<float>((o + 1) + 10 * h);
      scales_hio[h * 3 + o] = s;
      scales_hoi[h * 3 + o] = s;
    }
  }
  float zp_scalar[1] = {-0.5f};

  auto run_case = [&](bool oi_transposed, const int8_t* w_data,
                      const float* s_data, std::vector<uint8_t>* out_weights,
                      std::vector<uint8_t>* out_scales,
                      std::vector<uint8_t>* out_zps) {
    IntArrayGuard w_dims =
        oi_transposed ? IntArrayGuard{2, 4, 3} : IntArrayGuard{2, 3, 4};
    IntArrayGuard s_dims =
        oi_transposed ? IntArrayGuard{2, 1, 3} : IntArrayGuard{2, 3, 1};
    IntArrayGuard zp_dims{1, 1, 1};
    IntArrayGuard bshape =
        oi_transposed ? IntArrayGuard{1, 4, 1} : IntArrayGuard{1, 1, 4};
    TfLiteBlockwiseQuantizationV2 quant = {
        .scale = 1, .zero_point = 2, .block_shape = bshape.array};
    TfLiteTensor tensors[3] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, w_data, 24),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, s_data,
                        sizeof(float) * 6),
        MakeConstTensor(kTfLiteFloat32, zp_dims.array, zp_scalar,
                        sizeof(zp_scalar)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};

    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 3;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(3, 2, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    auto create_fn = [](TensorDescriptor& td, size_t,
                        ::litert::ml_drift::ReleaseDataCallback,
                        std::unique_ptr<GpuSpatialTensor>& out) {
      out = std::make_unique<FakeGpuSpatialTensor>(td);
      return absl::OkStatus();
    };
    const GpuInfo gpu_info = MakeDefaultGpuInfo();
    const CreateGpuModelInfo create_info = MakeCreateInfo();
    SharedMemoryManager manager(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false,
        /*serialization_cache=*/nullptr, /*madvise_original_tensors=*/false);

    ::litert::ml_drift::SharedTfliteTensor shared_info;
    shared_info.tflite_tensor_id = 0;
    shared_info.global_id = 42;
    shared_info.oi_transposed = oi_transposed;

    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> external_map;
    ASSERT_OK(manager.RegisterExternalConstantTensors(
        g.weights->id, shared_info, external_map));

    // Weights + scale + zero_point registered.
    ASSERT_EQ(external_map.size(), 3);
    ASSERT_EQ(g.graph.FindInputs(g.fc_node->id).size(), 4);

    const SharedConstTensor& entry = weights_map.at(42);
    ASSERT_NE(entry.weights, nullptr);
    ASSERT_TRUE(entry.scale_global_tensor_id.has_value());
    ASSERT_TRUE(entry.zero_point_global_tensor_id.has_value());

    *out_weights = CopyTensorData(*entry.weights);
    *out_scales =
        CopyTensorData(*params_map.at(*entry.scale_global_tensor_id).weights);
    *out_zps = CopyTensorData(
        *params_map.at(*entry.zero_point_global_tensor_id).weights);
  };

  std::vector<uint8_t> hio_weights, hio_scales, hio_zps;
  std::vector<uint8_t> hoi_weights, hoi_scales, hoi_zps;
  run_case(/*oi_transposed=*/true, hio_data, scales_hio, &hio_weights,
           &hio_scales, &hio_zps);
  run_case(/*oi_transposed=*/false, hoi_data, scales_hoi, &hoi_weights,
           &hoi_scales, &hoi_zps);

  EXPECT_FALSE(hio_weights.empty());
  EXPECT_EQ(hio_weights, hoi_weights);
  EXPECT_EQ(hio_scales, hoi_scales);
  EXPECT_EQ(hio_zps, hoi_zps);
}

TEST(SharedMemoryManagerHostTest,
     BlockwiseV2BatchedWeightsSharedAcrossSignatures) {
  int8_t packed_int2[6] = {0x4E, 0x4E, 0x4E, 0x4E, 0x4E, 0x4E};
  float scales[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  float zp[1] = {-0.5f};

  IntArrayGuard w_dims{2, 3, 4};
  IntArrayGuard s_dims{2, 3, 1};
  IntArrayGuard zp_dims{1, 1, 1};
  IntArrayGuard bshape{1, 1, 4};
  TfLiteBlockwiseQuantizationV2 quant = {
      .scale = 1, .zero_point = 2, .block_shape = bshape.array};
  TfLiteTensor tensors[3] = {
      MakeConstTensor(kTfLiteInt2, w_dims.array, packed_int2,
                      sizeof(packed_int2)),
      MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
      MakeConstTensor(kTfLiteFloat32, zp_dims.array, zp, sizeof(zp)),
  };
  tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 3;

  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  int create_count = 0;
  auto create_fn = [&](TensorDescriptor& td, size_t,
                       ::litert::ml_drift::ReleaseDataCallback,
                       std::unique_ptr<GpuSpatialTensor>& out) {
    ++create_count;
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  ::litert::ml_drift::SharedTfliteTensor shared_info;
  shared_info.tflite_tensor_id = 0;
  shared_info.global_id = 77;
  shared_info.oi_transposed = false;

  const GpuInfo gpu_info = MakeDefaultGpuInfo();
  const CreateGpuModelInfo create_info = MakeCreateInfo();

  // Signature 1: creates weights, scale, and zero_point.
  BatchedFcGraph g1 =
      BuildBatchedFcGraph(OHWI(3, 2, 1, 4), OperationType::kFullyConnectedInt2);
  SharedMemoryManager mgr1(
      gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g1.graph),
      create_fn, &context, weights_map, params_map,
      /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr, /*madvise_original_tensors=*/false);
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext1;
  ASSERT_OK(
      mgr1.RegisterExternalConstantTensors(g1.weights->id, shared_info, ext1));
  EXPECT_EQ(create_count, 3);
  ASSERT_EQ(ext1.size(), 3);

  // Signature 2: reuses the cached weights, scale, and zero_point without
  // creating new GPU tensors.
  BatchedFcGraph g2 =
      BuildBatchedFcGraph(OHWI(3, 2, 1, 4), OperationType::kFullyConnectedInt2);
  SharedMemoryManager mgr2(
      gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g2.graph),
      create_fn, &context, weights_map, params_map,
      /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr, /*madvise_original_tensors=*/false);
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext2;
  ASSERT_OK(
      mgr2.RegisterExternalConstantTensors(g2.weights->id, shared_info, ext2));
  EXPECT_EQ(create_count, 3);
  ASSERT_EQ(ext2.size(), 3);
  EXPECT_EQ(ext2.at(g2.weights->id).value, 77);
  EXPECT_TRUE(ext2.at(g2.weights->id).IsSourceId());
  ASSERT_EQ(g2.graph.FindInputs(g2.fc_node->id).size(), 4);
}

TEST(SharedMemoryManagerHostTest, BlockwiseV2ErrorGuards) {
  int8_t weights_data[24] = {};
  float scales[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  IntArrayGuard w_dims{2, 4, 3};
  IntArrayGuard s_dims{2, 1, 3};
  IntArrayGuard bshape{1, 4, 1};
  TfLiteBlockwiseQuantizationV2 quant = {.scale = 1,
                                         .zero_point = kTfLiteOptionalTensor,
                                         .block_shape = bshape.array};

  const GpuInfo gpu_info = MakeDefaultGpuInfo();
  const CreateGpuModelInfo create_info = MakeCreateInfo();
  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  // 1. dequant_forced = true on kTfLiteBlockwiseQuantizationV2 ->
  // Unimplemented.
  {
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data, 24),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 2;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(3, 2, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map, params_map;
    SharedMemoryManager mgr(gpu_info, create_info,
                            std::make_unique<GraphFloat32Adapter>(g.graph),
                            create_fn, &context, weights_map, params_map, false,
                            nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor shared_info;
    shared_info.tflite_tensor_id = 0;
    shared_info.global_id = 1;
    shared_info.dequant_forced = true;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    EXPECT_THAT(
        mgr.RegisterExternalConstantTensors(g.weights->id, shared_info, ext),
        StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 2. Null host data without external buffer -> FailedPrecondition.
  {
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, nullptr, 24),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 2;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(3, 2, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map, params_map;
    SharedMemoryManager mgr(gpu_info, create_info,
                            std::make_unique<GraphFloat32Adapter>(g.graph),
                            create_fn, &context, weights_map, params_map, false,
                            nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor shared_info;
    shared_info.tflite_tensor_id = 0;
    shared_info.global_id = 2;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    EXPECT_THAT(
        mgr.RegisterExternalConstantTensors(g.weights->id, shared_info, ext),
        StatusIs(absl::StatusCode::kFailedPrecondition));
  }

  // 3. Externalized batched weights -> Unimplemented.
  {
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, nullptr, 24),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 2;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(3, 2, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map, params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map, false, nullptr, false,
        /*experimental_int4_unpacking=*/false,
        /*experimental_int2_unpacking=*/false,
        /*create_tensor_from_device_buffer_func=*/nullptr,
        /*maybe_bind_tensor_data_func=*/nullptr,
        /*packing_lookup_func=*/nullptr,
        /*maybe_get_external_buffer_id_func=*/
        [](int) -> absl::StatusOr<uint32_t> { return 99U; });
    ::litert::ml_drift::SharedTfliteTensor shared_info;
    shared_info.tflite_tensor_id = 0;
    shared_info.global_id = 3;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    EXPECT_THAT(
        mgr.RegisterExternalConstantTensors(g.weights->id, shared_info, ext),
        StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 4. Undersized weights buffer -> InvalidArgument.
  {
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data, 12),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 2;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(3, 2, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map, params_map;
    SharedMemoryManager mgr(gpu_info, create_info,
                            std::make_unique<GraphFloat32Adapter>(g.graph),
                            create_fn, &context, weights_map, params_map, false,
                            nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor shared_info;
    shared_info.tflite_tensor_id = 0;
    shared_info.global_id = 4;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    EXPECT_THAT(
        mgr.RegisterExternalConstantTensors(g.weights->id, shared_info, ext),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 5. Non-positive weights shape dimension -> InvalidArgument.
  {
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data, 24),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 2;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(3, 0, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map, params_map;
    SharedMemoryManager mgr(gpu_info, create_info,
                            std::make_unique<GraphFloat32Adapter>(g.graph),
                            create_fn, &context, weights_map, params_map, false,
                            nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor shared_info;
    shared_info.tflite_tensor_id = 0;
    shared_info.global_id = 5;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    EXPECT_THAT(
        mgr.RegisterExternalConstantTensors(g.weights->id, shared_info, ext),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 6. Overflowing weights shape element count -> InvalidArgument.
  {
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data, 24),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 2;

    BatchedFcGraph g =
        BuildBatchedFcGraph(OHWI(1 << 20, 1 << 20, 1 << 20, 1 << 20),
                            OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map, params_map;
    SharedMemoryManager mgr(gpu_info, create_info,
                            std::make_unique<GraphFloat32Adapter>(g.graph),
                            create_fn, &context, weights_map, params_map, false,
                            nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor shared_info;
    shared_info.tflite_tensor_id = 0;
    shared_info.global_id = 6;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    EXPECT_THAT(
        mgr.RegisterExternalConstantTensors(g.weights->id, shared_info, ext),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(SharedMemoryManagerHostTest,
     BlockwiseV2MultiConsumerSharedWeightsWiresAllConsumers) {
  int8_t weights_data[24];
  for (int i = 0; i < 24; ++i) weights_data[i] = static_cast<int8_t>(i - 12);
  float scales[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  float zp[1] = {-0.5f};

  IntArrayGuard w_dims{2, 4, 3};
  IntArrayGuard s_dims{2, 1, 3};
  IntArrayGuard zp_dims{1, 1, 1};
  IntArrayGuard bshape{1, 4, 1};
  TfLiteBlockwiseQuantizationV2 quant = {
      .scale = 1, .zero_point = 2, .block_shape = bshape.array};
  TfLiteTensor tensors[3] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data, 24),
      MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
      MakeConstTensor(kTfLiteFloat32, zp_dims.array, zp, sizeof(zp)),
  };
  tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 3;

  // Build one graph where two kFullyConnectedInt8 ops share the same weight
  // Value (mirroring repeated passes of a looped layer in one subgraph).
  GraphFloat32 graph;
  Value* shared_weights = graph.NewValue();
  shared_weights->tensor.shape = BHWC(3, 2, 1, 4);
  shared_weights->tensor.type = DataType::kInt8;

  Node* fc_nodes[2];
  for (int i = 0; i < 2; ++i) {
    fc_nodes[i] = graph.NewNode();
    fc_nodes[i]->operation.type = ToString(OperationType::kFullyConnectedInt8);
    Value* in = graph.NewValue();
    in->tensor.shape = BHWC(1, 1, 1, 4);
    in->tensor.type = DataType::kFloat32;
    Value* out = graph.NewValue();
    out->tensor.shape = BHWC(1, 1, 1, 3);
    out->tensor.type = DataType::kFloat32;
    graph.AddConsumer(fc_nodes[i]->id, in->id);
    graph.AddConsumer(fc_nodes[i]->id, shared_weights->id);
    graph.SetProducer(fc_nodes[i]->id, out->id);
  }

  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  int create_count = 0;
  auto create_fn = [&](TensorDescriptor& td, size_t,
                       ::litert::ml_drift::ReleaseDataCallback,
                       std::unique_ptr<GpuSpatialTensor>& out) {
    ++create_count;
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  const GpuInfo gpu_info = MakeDefaultGpuInfo();
  const CreateGpuModelInfo create_info = MakeCreateInfo();
  SharedMemoryManager mgr(gpu_info, create_info,
                          std::make_unique<GraphFloat32Adapter>(graph),
                          create_fn, &context, weights_map, params_map,
                          /*has_prepacked_tflite_tensors=*/false,
                          /*serialization_cache=*/nullptr,
                          /*madvise_original_tensors=*/false);

  ::litert::ml_drift::SharedTfliteTensor shared_info;
  shared_info.tflite_tensor_id = 0;
  shared_info.global_id = 88;
  shared_info.oi_transposed = true;

  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  ASSERT_OK(mgr.RegisterExternalConstantTensors(shared_weights->id, shared_info,
                                                ext));

  // Weights, scale, and zero_point are each created once on GPU.
  EXPECT_EQ(create_count, 3);
  // Both FC consumers receive input + weights + scale + zero_point (4 inputs).
  EXPECT_EQ(graph.FindInputs(fc_nodes[0]->id).size(), 4);
  EXPECT_EQ(graph.FindInputs(fc_nodes[1]->id).size(), 4);
  // Both consumers' scale and zero_point ValueIds map to the same param IDs.
  const SharedConstTensor& entry = weights_map.at(88);
  ASSERT_TRUE(entry.scale_global_tensor_id.has_value());
  ASSERT_TRUE(entry.zero_point_global_tensor_id.has_value());
  EXPECT_EQ(ext.at(graph.FindInputs(fc_nodes[0]->id)[2]->id).value,
            *entry.scale_global_tensor_id);
  EXPECT_EQ(ext.at(graph.FindInputs(fc_nodes[1]->id)[2]->id).value,
            *entry.scale_global_tensor_id);
  EXPECT_EQ(ext.at(graph.FindInputs(fc_nodes[0]->id)[3]->id).value,
            *entry.zero_point_global_tensor_id);
  EXPECT_EQ(ext.at(graph.FindInputs(fc_nodes[1]->id)[3]->id).value,
            *entry.zero_point_global_tensor_id);
}

TEST(SharedMemoryManagerHostTest, IncompatibleDequantForcedModesDoNotAlias) {
  int8_t weights_data[8] = {1, -2, 3, -4, 5, -6, 7, -8};
  IntArrayGuard w_dims{2, 4};
  TfLiteAffineQuantization quant = {};
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)>
      scale_guard(TfLiteFloatArrayCreate(2), &TfLiteFloatArrayFree);
  scale_guard->data[0] = 0.5f;
  scale_guard->data[1] = 0.25f;
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zp_guard(
      TfLiteIntArrayCreate(2), &TfLiteIntArrayFree);
  zp_guard->data[0] = 0;
  zp_guard->data[1] = 0;
  quant.scale = scale_guard.get();
  quant.zero_point = zp_guard.get();
  quant.quantized_dimension = 0;

  TfLiteTensor tensors[1] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data, 8),
  };
  tensors[0].quantization = {kTfLiteAffineQuantization, &quant};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  auto make_fc_graph = [&]() {
    return BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                               OperationType::kFullyConnectedInt8);
  };

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();

  // Order 1: dequant_forced=false followed by dequant_forced=true, then a
  // second dequant_forced=true (which must reuse the dequantized tensor).
  {
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    int create_count = 0;
    auto create_fn = [&](TensorDescriptor& td, size_t,
                         ::litert::ml_drift::ReleaseDataCallback,
                         std::unique_ptr<GpuSpatialTensor>& out) {
      ++create_count;
      out = std::make_unique<FakeGpuSpatialTensor>(td);
      return absl::OkStatus();
    };

    BatchedFcGraph g_quant = make_fc_graph();
    SharedMemoryManager mgr_quant(
        gpu_info, create_info,
        std::make_unique<GraphFloat32Adapter>(g_quant.graph), create_fn,
        &context, weights_map, params_map, false, nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor quant_info;
    quant_info.tflite_tensor_id = 0;
    quant_info.global_id = 101;
    quant_info.dequant_forced = false;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext_quant;
    ASSERT_OK(mgr_quant.RegisterExternalConstantTensors(g_quant.weights->id,
                                                        quant_info, ext_quant));
    EXPECT_EQ(ext_quant.at(g_quant.weights->id).value, 101u);

    BatchedFcGraph g_dequant1 = make_fc_graph();
    SharedMemoryManager mgr_dequant1(
        gpu_info, create_info,
        std::make_unique<GraphFloat32Adapter>(g_dequant1.graph), create_fn,
        &context, weights_map, params_map, false, nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor dequant_info;
    dequant_info.tflite_tensor_id = 0;
    dequant_info.global_id = 101;
    dequant_info.dequant_forced = true;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext_dequant1;
    ASSERT_OK(mgr_dequant1.RegisterExternalConstantTensors(
        g_dequant1.weights->id, dequant_info, ext_dequant1));
    const uint32_t dequant_global_id =
        ext_dequant1.at(g_dequant1.weights->id).value;
    EXPECT_NE(dequant_global_id, 101u);
    EXPECT_EQ(g_dequant1.weights->tensor.type, DataType::kFloat32);
    const int creates_after_first_dequant = create_count;

    // A second dequant_forced=true consumer reuses the dequantized GPU tensor.
    BatchedFcGraph g_dequant2 = make_fc_graph();
    SharedMemoryManager mgr_dequant2(
        gpu_info, create_info,
        std::make_unique<GraphFloat32Adapter>(g_dequant2.graph), create_fn,
        &context, weights_map, params_map, false, nullptr, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext_dequant2;
    ASSERT_OK(mgr_dequant2.RegisterExternalConstantTensors(
        g_dequant2.weights->id, dequant_info, ext_dequant2));
    EXPECT_EQ(ext_dequant2.at(g_dequant2.weights->id).value, dequant_global_id);
    EXPECT_EQ(create_count, creates_after_first_dequant);
  }

  // Order 2: dequant_forced=true followed by dequant_forced=false.
  {
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    auto create_fn = [](TensorDescriptor& td, size_t,
                        ::litert::ml_drift::ReleaseDataCallback,
                        std::unique_ptr<GpuSpatialTensor>& out) {
      out = std::make_unique<FakeGpuSpatialTensor>(td);
      return absl::OkStatus();
    };

    BatchedFcGraph g_dequant = make_fc_graph();
    SharedMemoryManager mgr_dequant(
        gpu_info, create_info,
        std::make_unique<GraphFloat32Adapter>(g_dequant.graph), create_fn,
        &context, weights_map, params_map, false, nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor dequant_info;
    dequant_info.tflite_tensor_id = 0;
    dequant_info.global_id = 101;
    dequant_info.dequant_forced = true;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext_dequant;
    ASSERT_OK(mgr_dequant.RegisterExternalConstantTensors(
        g_dequant.weights->id, dequant_info, ext_dequant));

    BatchedFcGraph g_quant = make_fc_graph();
    SharedMemoryManager mgr_quant(
        gpu_info, create_info,
        std::make_unique<GraphFloat32Adapter>(g_quant.graph), create_fn,
        &context, weights_map, params_map, false, nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor quant_info;
    quant_info.tflite_tensor_id = 0;
    quant_info.global_id = 101;
    quant_info.dequant_forced = false;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext_quant;
    ASSERT_OK(mgr_quant.RegisterExternalConstantTensors(g_quant.weights->id,
                                                        quant_info, ext_quant));
    EXPECT_EQ(ext_quant.at(g_quant.weights->id).value, 101u);
    EXPECT_NE(ext_dequant.at(g_dequant.weights->id).value, 101u);
    EXPECT_TRUE(weights_map.at(101u).scale_global_tensor_id.has_value());
  }
}

TEST(SharedMemoryManagerHostTest, IncompatibleLayoutsDoNotAlias) {
  float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  IntArrayGuard dims{4};
  TfLiteTensor tensors[1] = {
      MakeConstTensor(kTfLiteFloat32, dims.array, data, sizeof(data)),
  };
  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  int create_count = 0;
  auto create_fn = [&](TensorDescriptor& td, size_t,
                       ::litert::ml_drift::ReleaseDataCallback,
                       std::unique_ptr<GpuSpatialTensor>& out) {
    ++create_count;
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  auto register_with_layout =
      [&](std::optional<Layout> layout) -> SharedMemoryManager::GlobalId {
    GraphFloat32 graph;
    Value* v = graph.NewValue();
    v->tensor.shape = BHWC(1, 1, 1, 4);
    v->tensor.type = DataType::kFloat32;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context, weights_map, params_map, false, nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = 55;
    info.layout = layout;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    EXPECT_OK(mgr.RegisterExternalConstantTensors(v->id, info, ext));
    return ext.at(v->id);
  };

  const auto id_linear1 = register_with_layout(Layout::kLinear);
  const auto id_hwc = register_with_layout(std::nullopt);
  const auto id_linear2 = register_with_layout(Layout::kLinear);

  EXPECT_EQ(id_hwc.value, 55u);
  EXPECT_NE(id_linear1.value, id_hwc.value);
  EXPECT_EQ(id_linear1.value, id_linear2.value);
  EXPECT_EQ(create_count, 2);
  ASSERT_NE(weights_map.at(id_linear1.value).weights, nullptr);
  ASSERT_NE(weights_map.at(id_hwc.value).weights, nullptr);
  EXPECT_EQ(
      weights_map.at(id_linear1.value).weights->GetDescriptor().GetLayout(),
      Layout::kLinear);
  EXPECT_EQ(weights_map.at(id_hwc.value).weights->GetDescriptor().GetLayout(),
            Layout::kHWC);
}

TEST(SharedMemoryManagerHostTest,
     SerializationCacheCrossShapeReuseCachesWeightsSumIWithoutIdShift) {
  int8_t w1_data[8] = {1, 2, 3, 4, -1, -2, -3, -4};
  int8_t w2_data[8] = {5, 5, 5, 5, 2, -1, 3, 0};
  IntArrayGuard w_dims{2, 4};

  auto make_quant =
      [](TfLiteAffineQuantization& quant,
         std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)>&
             scales,
         std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>& zps) {
        scales->data[0] = 0.5f;
        scales->data[1] = 0.25f;
        zps->data[0] = 0;
        zps->data[1] = 0;
        quant.scale = scales.get();
        quant.zero_point = zps.get();
        quant.quantized_dimension = 0;
      };
  TfLiteAffineQuantization quant1 = {};
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)> scales1(
      TfLiteFloatArrayCreate(2), &TfLiteFloatArrayFree);
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zps1(
      TfLiteIntArrayCreate(2), &TfLiteIntArrayFree);
  make_quant(quant1, scales1, zps1);

  TfLiteAffineQuantization quant2 = {};
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)> scales2(
      TfLiteFloatArrayCreate(2), &TfLiteFloatArrayFree);
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zps2(
      TfLiteIntArrayCreate(2), &TfLiteIntArrayFree);
  make_quant(quant2, scales2, zps2);

  TfLiteTensor tensors[2] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, w1_data, sizeof(w1_data)),
      MakeConstTensor(kTfLiteInt8, w_dims.array, w2_data, sizeof(w2_data)),
  };
  tensors[0].quantization = {kTfLiteAffineQuantization, &quant1};
  tensors[1].quantization = {kTfLiteAffineQuantization, &quant2};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 2;

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.extensions.push_back("cl_khr_integer_dot_product");
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();

  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  auto build_two_fc_graph = [](int input_width) {
    GraphFloat32 graph;
    std::vector<Value*> weight_vals;
    for (int i = 0; i < 2; ++i) {
      Node* fc = graph.NewNode();
      fc->operation.type = ToString(OperationType::kFullyConnectedInt8);
      Value* in = graph.NewValue();
      in->tensor.shape = BHWC(1, 1, input_width, 4);
      in->tensor.type = DataType::kFloat32;
      Value* w = graph.NewValue();
      w->tensor.shape = BHWC(2, 1, 1, 4);
      w->tensor.type = DataType::kInt8;
      Value* out = graph.NewValue();
      out->tensor.shape = BHWC(1, 1, input_width, 2);
      out->tensor.type = DataType::kFloat32;
      graph.AddConsumer(fc->id, in->id);
      graph.AddConsumer(fc->id, w->id);
      graph.SetProducer(fc->id, out->id);
      weight_vals.push_back(w);
    }
    return std::make_pair(std::move(graph), std::move(weight_vals));
  };

  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "cross_shape_weights_sum_i_cache";
  constexpr uint64_t kModelId = 0x12345678ULL;

  // Cold build with small input width=1 (where ConvInt8 wouldn't be
  // recommended without caching).
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    auto [graph, weight_vals] = build_two_fc_graph(/*input_width=*/1);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    for (int i = 0; i < 2; ++i) {
      ::litert::ml_drift::SharedTfliteTensor info;
      info.tflite_tensor_id = i;
      info.global_id = 10 + i;
      ASSERT_OK(
          mgr.RegisterExternalConstantTensors(weight_vals[i]->id, info, ext));
    }
    ASSERT_OK(cache.StopBuild());
  }

  // Warm load with larger input width=32 and nulled raw weight pointers: both
  // packed weights and `weights_sum_i` must restore cleanly from cache without
  // touching raw data or shifting param IDs across layers.
  tensors[0].data.int8 = nullptr;
  tensors[1].data.int8 = nullptr;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    auto [graph, weight_vals] = build_two_fc_graph(/*input_width=*/32);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    for (int i = 0; i < 2; ++i) {
      ::litert::ml_drift::SharedTfliteTensor info;
      info.tflite_tensor_id = i;
      info.global_id = 10 + i;
      ASSERT_OK(
          mgr.RegisterExternalConstantTensors(weight_vals[i]->id, info, ext));
    }

    auto read_sum_i = [&](uint32_t weight_global_id) -> std::vector<int32_t> {
      const auto& shared = weights_map.at(weight_global_id);
      EXPECT_TRUE(shared.weights_sum_i_global_tensor_id.has_value());
      const uint32_t sum_id = *shared.weights_sum_i_global_tensor_id;
      const auto& param_tensor = params_map.at(sum_id).weights;
      EXPECT_NE(param_tensor, nullptr);
      EXPECT_EQ(param_tensor->GetDescriptor().GetDataType(), DataType::kInt32);
      std::vector<int32_t> values(2, 0);
      param_tensor->GetDescriptor().DownloadData(values.data());
      return values;
    };
    EXPECT_THAT(read_sum_i(10), ::testing::ElementsAre(10, -10));
    EXPECT_THAT(read_sum_i(11), ::testing::ElementsAre(20, 4));
  }
}

TEST(SharedMemoryManagerHostTest,
     ReadOnlyCacheMissingWeightsSumIComputesOnDemandAndSkipsCleanly) {
  int8_t w_data[8] = {1, 2, 3, 4, -1, -2, -3, -4};
  IntArrayGuard w_dims{2, 4};

  TfLiteAffineQuantization quant = {};
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)> scales(
      TfLiteFloatArrayCreate(2), &TfLiteFloatArrayFree);
  scales->data[0] = 0.5f;
  scales->data[1] = 0.25f;
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zps(
      TfLiteIntArrayCreate(2), &TfLiteIntArrayFree);
  zps->data[0] = 0;
  zps->data[1] = 0;
  quant.scale = scales.get();
  quant.zero_point = zps.get();
  quant.quantized_dimension = 0;

  TfLiteTensor tensors[1] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, w_data, sizeof(w_data)),
  };
  tensors[0].quantization = {kTfLiteAffineQuantization, &quant};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.extensions.push_back("cl_khr_integer_dot_product");
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();

  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  // Pre-populate a read-only cache containing ONLY the packed weight tensor
  // (no `weights_sum_i` entry).
  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "readonly_cache_missing_weights_sum_i";
  constexpr uint64_t kModelId = 0x87654321ULL;
  constexpr uint32_t kWeightGlobalId = 77;
  {
    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(gpu_info, create_info,
                            std::make_unique<GraphFloat32Adapter>(g.graph),
                            create_fn, &context, weights_map, params_map,
                            /*has_prepacked_tflite_tensors=*/false,
                            /*serialization_cache=*/nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    ASSERT_OK(
        cache.Insert(kWeightGlobalId,
                     /*is_quantization_param_tensor=*/false,
                     weights_map.at(kWeightGlobalId).weights->GetDescriptor()));
    ASSERT_OK(cache.StopBuild());
  }

  // Case A: raw weights are available — `weights_sum_i` must be computed on
  // demand, registered in `external_tensors`, and reusable by a second
  // subgraph consumer via `RetrieveTensorWithScaleAndZeroPoint`.
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;

    BatchedFcGraph g1 = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                            OperationType::kFullyConnectedInt8);
    g1.input->tensor.shape = BHWC(1, 1, 32, 4);
    g1.output->tensor.shape = BHWC(1, 1, 32, 2);
    SharedMemoryManager mgr1(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g1.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext1;
    ASSERT_OK(mgr1.RegisterExternalConstantTensors(g1.weights->id, info, ext1));

    ASSERT_TRUE(weights_map.at(kWeightGlobalId)
                    .weights_sum_i_global_tensor_id.has_value());
    const uint32_t sum_id =
        *weights_map.at(kWeightGlobalId).weights_sum_i_global_tensor_id;
    ASSERT_OK_AND_ASSIGN(
        GpuSpatialTensor * sum_tensor,
        mgr1.GetExternalConstantTensor(
            SharedMemoryManager::GlobalId::BuildParamId(sum_id)));
    ASSERT_NE(sum_tensor, nullptr);
    EXPECT_EQ(sum_tensor->GetDescriptor().GetDataType(), DataType::kInt32);
    std::vector<int32_t> values(2, 0);
    sum_tensor->GetDescriptor().DownloadData(values.data());
    EXPECT_THAT(values, ::testing::ElementsAre(10, -10));
    EXPECT_EQ(g1.graph.FindInputs(g1.fc_node->id).size(), 5);
    const ValueId sum_val_id = g1.graph.FindInputs(g1.fc_node->id)[4]->id;
    ASSERT_TRUE(ext1.contains(sum_val_id));
    EXPECT_EQ(ext1.at(sum_val_id).value, sum_id);

    // Second consumer subgraph reuses the shared weight and `weights_sum_i`.
    BatchedFcGraph g2 = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                            OperationType::kFullyConnectedInt8);
    g2.input->tensor.shape = BHWC(1, 1, 32, 4);
    g2.output->tensor.shape = BHWC(1, 1, 32, 2);
    SharedMemoryManager mgr2(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g2.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext2;
    ASSERT_OK(mgr2.RegisterExternalConstantTensors(g2.weights->id, info, ext2));
    ASSERT_OK_AND_ASSIGN(
        GpuSpatialTensor * sum_tensor2,
        mgr2.GetExternalConstantTensor(
            SharedMemoryManager::GlobalId::BuildParamId(sum_id)));
    EXPECT_EQ(sum_tensor2, sum_tensor);
    EXPECT_EQ(g2.graph.FindInputs(g2.fc_node->id).size(), 5);
  }

  // Case B: raw weights are unavailable (`data.int8 == nullptr`) and cache has
  // no `weights_sum_i` — must skip cleanly without leaving a null entry in
  // `params_map` or attaching a dangling kInt32 input to the FC node.
  tensors[0].data.int8 = nullptr;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    g.input->tensor.shape = BHWC(1, 1, 32, 4);
    g.output->tensor.shape = BHWC(1, 1, 32, 2);
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    EXPECT_FALSE(weights_map.at(kWeightGlobalId)
                     .weights_sum_i_global_tensor_id.has_value());
    EXPECT_EQ(params_map.size(), 2);
    for (const auto& [_, shared_param] : params_map) {
      EXPECT_NE(shared_param.weights, nullptr);
    }
    EXPECT_EQ(g.graph.FindInputs(g.fc_node->id).size(), 4);
  }
}

TEST(SharedMemoryManagerHostTest,
     StreamedWeightSkipsSumIInRetrieveAndShapeMismatchRecomputes) {
  int8_t w_data[8] = {1, 2, 3, 4, -1, -2, -3, -4};
  IntArrayGuard w_dims{2, 4};

  TfLiteAffineQuantization quant = {};
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)> scales(
      TfLiteFloatArrayCreate(2), &TfLiteFloatArrayFree);
  scales->data[0] = 0.5f;
  scales->data[1] = 0.25f;
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zps(
      TfLiteIntArrayCreate(2), &TfLiteIntArrayFree);
  zps->data[0] = 0;
  zps->data[1] = 0;
  quant.scale = scales.get();
  quant.zero_point = zps.get();
  quant.quantized_dimension = 0;

  TfLiteTensor tensors[1] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, w_data, sizeof(w_data)),
  };
  tensors[0].quantization = {kTfLiteAffineQuantization, &quant};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.extensions.push_back("cl_khr_integer_dot_product");
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();

  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  // Build a cache containing the packed weight tensor plus a mismatched-shape
  // kInt32 entry at `sum_i_global_id = 3` (length 4 instead of 2).
  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "streamed_and_shape_mismatch_sum_i";
  constexpr uint64_t kModelId = 0xCAFEBABEULL;
  constexpr uint32_t kWeightGlobalId = 88;
  {
    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(gpu_info, create_info,
                            std::make_unique<GraphFloat32Adapter>(g.graph),
                            create_fn, &context, weights_map, params_map,
                            /*has_prepacked_tflite_tensors=*/false,
                            /*serialization_cache=*/nullptr, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    TensorDescriptor wrong_shape_sum_i(
        DataType::kInt32, TensorStorageType::kBuffer, Layout::kLinear);
    wrong_shape_sum_i.SetBHWCShape(BHWC(1, 1, 1, 4));
    const int32_t bogus_data[4] = {99, 99, 99, 99};
    wrong_shape_sum_i.UploadData(bogus_data);

    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    ASSERT_OK(
        cache.Insert(kWeightGlobalId, /*is_quantization_param_tensor=*/false,
                     weights_map.at(kWeightGlobalId).weights->GetDescriptor()));
    ASSERT_OK(cache.Insert(/*global_tensor_id=*/3,
                           /*is_quantization_param_tensor=*/true,
                           wrong_shape_sum_i));
    ASSERT_OK(cache.StopBuild());
  }

  // Case 1: Cached `weights_sum_i` has matching kInt32 dtype but wrong shape —
  // must reject the cached entry and recompute `weights_sum_i` on demand.
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;

    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    g.input->tensor.shape = BHWC(1, 1, 32, 4);
    g.output->tensor.shape = BHWC(1, 1, 32, 2);
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    ASSERT_TRUE(weights_map.at(kWeightGlobalId)
                    .weights_sum_i_global_tensor_id.has_value());
    const uint32_t sum_id =
        *weights_map.at(kWeightGlobalId).weights_sum_i_global_tensor_id;
    ASSERT_OK_AND_ASSIGN(
        GpuSpatialTensor * sum_tensor,
        mgr.GetExternalConstantTensor(
            SharedMemoryManager::GlobalId::BuildParamId(sum_id)));
    ASSERT_NE(sum_tensor, nullptr);
    EXPECT_EQ(sum_tensor->GetDescriptor().GetBHWCShape(), BHWC(1, 1, 1, 2));
    std::vector<int32_t> values(2, 0);
    sum_tensor->GetDescriptor().DownloadData(values.data());
    EXPECT_THAT(values, ::testing::ElementsAre(10, -10));
  }

  // Case 2: Streamed external weight with a non-dereferenceable sentinel data
  // pointer shared across two subgraphs with `serialization_cache_ != nullptr`
  // must NOT attempt to compute `weights_sum_i` in
  // `RetrieveTensorWithScaleAndZeroPoint`.
  tensors[0].data.raw = reinterpret_cast<char*>(static_cast<uintptr_t>(42));
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    auto get_external_id = [](int) -> absl::StatusOr<uint32_t> { return 42u; };

    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;

    BatchedFcGraph g1 = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                            OperationType::kFullyConnectedInt8);
    SharedMemoryManager mgr1(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g1.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false, false, false,
        nullptr, nullptr, nullptr, get_external_id);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext1;
    ASSERT_OK(mgr1.RegisterExternalConstantTensors(g1.weights->id, info, ext1));
    EXPECT_FALSE(weights_map.at(kWeightGlobalId)
                     .weights_sum_i_global_tensor_id.has_value());

    // Second subgraph enters `RetrieveTensorWithScaleAndZeroPoint`.
    BatchedFcGraph g2 = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                            OperationType::kFullyConnectedInt8);
    g2.input->tensor.shape = BHWC(1, 1, 32, 4);
    g2.output->tensor.shape = BHWC(1, 1, 32, 2);
    SharedMemoryManager mgr2(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g2.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false, false, false,
        nullptr, nullptr, nullptr, get_external_id);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext2;
    ASSERT_OK(mgr2.RegisterExternalConstantTensors(g2.weights->id, info, ext2));
    EXPECT_FALSE(weights_map.at(kWeightGlobalId)
                     .weights_sum_i_global_tensor_id.has_value());
    EXPECT_EQ(g2.graph.FindInputs(g2.fc_node->id).size(), 4);
  }
}

TEST(SharedMemoryManagerHostTest,
     PerTensorAffineQuantizationUsesOutputChannelsForWeightsSumI) {
  int8_t w_data[8] = {1, 2, 3, 4, -1, -2, -3, -4};
  IntArrayGuard w_dims{2, 4};

  // Per-tensor affine quantization (`scale->size == 1`, `weights_shape.o ==
  // 2`).
  TfLiteAffineQuantization quant = {};
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)> scales(
      TfLiteFloatArrayCreate(1), &TfLiteFloatArrayFree);
  scales->data[0] = 0.5f;
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zps(
      TfLiteIntArrayCreate(1), &TfLiteIntArrayFree);
  zps->data[0] = 0;
  quant.scale = scales.get();
  quant.zero_point = zps.get();
  quant.quantized_dimension = 0;

  TfLiteTensor tensors[1] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, w_data, sizeof(w_data)),
  };
  tensors[0].quantization = {kTfLiteAffineQuantization, &quant};

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.extensions.push_back("cl_khr_integer_dot_product");
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();

  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "per_tensor_affine_weights_sum_i";
  constexpr uint64_t kModelId = 0x55AA1234ULL;
  constexpr uint32_t kWeightGlobalId = 91;

  // Cold build: `weights_sum_i` must have `weights_shape.o == 2` elements (not
  // `scales->size == 1`).
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    g.input->tensor.shape = BHWC(1, 1, 32, 4);
    g.output->tensor.shape = BHWC(1, 1, 32, 2);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    ASSERT_TRUE(weights_map.at(kWeightGlobalId)
                    .weights_sum_i_global_tensor_id.has_value());
    const uint32_t sum_id =
        *weights_map.at(kWeightGlobalId).weights_sum_i_global_tensor_id;
    ASSERT_OK_AND_ASSIGN(
        GpuSpatialTensor * sum_tensor,
        mgr.GetExternalConstantTensor(
            SharedMemoryManager::GlobalId::BuildParamId(sum_id)));
    ASSERT_NE(sum_tensor, nullptr);
    EXPECT_EQ(sum_tensor->GetDescriptor().GetBHWCShape(), BHWC(1, 1, 1, 2));
    std::vector<int32_t> values(2, 0);
    sum_tensor->GetDescriptor().DownloadData(values.data());
    EXPECT_THAT(values, ::testing::ElementsAre(10, -10));
    ASSERT_OK(cache.StopBuild());
  }

  // Warm load with nulled raw weights: cached 2-element `weights_sum_i` must
  // match the shape check and restore cleanly.
  tensors[0].data.int8 = nullptr;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    g.input->tensor.shape = BHWC(1, 1, 32, 4);
    g.output->tensor.shape = BHWC(1, 1, 32, 2);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = kWeightGlobalId;
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    ASSERT_TRUE(weights_map.at(kWeightGlobalId)
                    .weights_sum_i_global_tensor_id.has_value());
    const uint32_t sum_id =
        *weights_map.at(kWeightGlobalId).weights_sum_i_global_tensor_id;
    ASSERT_OK_AND_ASSIGN(
        GpuSpatialTensor * sum_tensor,
        mgr.GetExternalConstantTensor(
            SharedMemoryManager::GlobalId::BuildParamId(sum_id)));
    ASSERT_NE(sum_tensor, nullptr);
    EXPECT_EQ(sum_tensor->GetDescriptor().GetBHWCShape(), BHWC(1, 1, 1, 2));
    std::vector<int32_t> values(2, 0);
    sum_tensor->GetDescriptor().DownloadData(values.data());
    EXPECT_THAT(values, ::testing::ElementsAre(10, -10));
  }
}

TEST(SharedMemoryManagerHostTest, SerializesAndRestoresFloatSharedTensor) {
  float data[4] = {1.5f, -2.25f, 3.75f, 4.0f};
  IntArrayGuard dims{4};
  TfLiteTensor tensors[1] = {
      MakeConstTensor(kTfLiteFloat32, dims.array, data, sizeof(data)),
  };
  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();
  const std::string cache_dir = ::testing::TempDir();
  constexpr char kToken[] = "float_shared_tensor_cache";
  constexpr uint64_t kModelId = 1001;

  int mmap_callback_count = 0;
  auto create_fn = [&](TensorDescriptor& td, size_t,
                       ::litert::ml_drift::ReleaseDataCallback release_cb,
                       std::unique_ptr<GpuSpatialTensor>& out) {
    TensorDescriptor owned_desc;
    td.CopyWithoutData(&owned_desc);
    const absl::Span<const uint8_t> bytes = td.GetData();
    owned_desc.SetData(std::vector<uint8_t>(bytes.begin(), bytes.end()));
    if (release_cb) {
      ++mmap_callback_count;
      (*release_cb)();
    }
    out = std::make_unique<FakeGpuSpatialTensor>(owned_desc);
    return absl::OkStatus();
  };

  ::litert::ml_drift::SharedTfliteTensor info;
  info.tflite_tensor_id = 0;
  info.global_id = 61;

  std::vector<uint8_t> cold_bytes;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, kToken, kModelId));
    GraphFloat32 graph;
    Value* v = graph.NewValue();
    v->tensor.shape = BHWC(1, 1, 1, 4);
    v->tensor.type = DataType::kFloat32;
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context, weights_map, params_map, false, &cache, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(v->id, info, ext));
    EXPECT_THAT(mgr.GetStoredSerializedSourceTensorIds(),
                ::testing::ElementsAre(61u));
    cold_bytes = CopyTensorData(*weights_map.at(61u).weights);
    ASSERT_OK(cache.StopBuild());
  }

  // Null out source data to prove warm load restores strictly from the cache.
  tensors[0].data.f = nullptr;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, kToken, kModelId));
    GraphFloat32 graph;
    Value* v = graph.NewValue();
    v->tensor.shape = BHWC(1, 1, 1, 4);
    v->tensor.type = DataType::kFloat32;
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context, weights_map, params_map, false, &cache, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(v->id, info, ext));
    EXPECT_EQ(CopyTensorData(*weights_map.at(61u).weights), cold_bytes);
    EXPECT_EQ(v->tensor.type, DataType::kFloat32);
#if defined(__APPLE__)
    EXPECT_EQ(mmap_callback_count, 1);
#endif
  }
}

TEST(SharedMemoryManagerHostTest,
     SerializesAndRestoresAffineParamsWithWeightsManager) {
  int8_t weights_data[8] = {1, -2, 3, -4, 5, -6, 7, -8};
  IntArrayGuard w_dims{2, 4};
  TfLiteAffineQuantization quant = {};
  std::unique_ptr<TfLiteFloatArray, decltype(&TfLiteFloatArrayFree)>
      scale_guard(TfLiteFloatArrayCreate(2), &TfLiteFloatArrayFree);
  scale_guard->data[0] = 0.5f;
  scale_guard->data[1] = 0.25f;
  std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)> zp_guard(
      TfLiteIntArrayCreate(2), &TfLiteIntArrayFree);
  zp_guard->data[0] = 1;
  zp_guard->data[1] = -2;
  quant.scale = scale_guard.get();
  quant.zero_point = zp_guard.get();
  quant.quantized_dimension = 0;

  TfLiteTensor tensors[1] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data, 8),
  };
  tensors[0].quantization = {kTfLiteAffineQuantization, &quant};
  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 1;

  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();
  const std::string cache_dir = ::testing::TempDir();
  constexpr char kToken[] = "affine_params_cache";
  constexpr uint64_t kModelId = 1002;

  int mmap_callback_count = 0;
  auto create_fn = [&](TensorDescriptor& td, size_t,
                       ::litert::ml_drift::ReleaseDataCallback release_cb,
                       std::unique_ptr<GpuSpatialTensor>& out) {
    TensorDescriptor owned_desc;
    td.CopyWithoutData(&owned_desc);
    const absl::Span<const uint8_t> bytes = td.GetData();
    owned_desc.SetData(std::vector<uint8_t>(bytes.begin(), bytes.end()));
    if (release_cb) {
      ++mmap_callback_count;
      (*release_cb)();
    }
    out = std::make_unique<FakeGpuSpatialTensor>(owned_desc);
    return absl::OkStatus();
  };

  ::litert::ml_drift::SharedTfliteTensor info;
  info.tflite_tensor_id = 0;
  info.global_id = 71;

  std::vector<uint8_t> cold_scale_bytes;
  std::vector<uint8_t> cold_zp_bytes;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, kToken, kModelId));
    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map, false, &cache, false);
    mgr.SetWeightsManager(std::make_shared<WeightsManager>());
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    const SharedConstTensor& entry = weights_map.at(71u);
    ASSERT_TRUE(entry.scale_global_tensor_id.has_value());
    ASSERT_TRUE(entry.zero_point_global_tensor_id.has_value());
    EXPECT_THAT(mgr.GetStoredSerializedParamTensorIds(),
                ::testing::ElementsAre(*entry.scale_global_tensor_id,
                                       *entry.zero_point_global_tensor_id));
    cold_scale_bytes =
        CopyTensorData(*params_map.at(*entry.scale_global_tensor_id).weights);
    cold_zp_bytes = CopyTensorData(
        *params_map.at(*entry.zero_point_global_tensor_id).weights);
    ASSERT_OK(cache.StopBuild());
  }

  // Overwrite source scales/ZPs to prove warm load uses cached values.
  scale_guard->data[0] = 99.0f;
  scale_guard->data[1] = 88.0f;
  zp_guard->data[0] = 77;
  zp_guard->data[1] = 66;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, kToken, kModelId));
    BatchedFcGraph g = BuildBatchedFcGraph(OHWI(2, 1, 1, 4),
                                           OperationType::kFullyConnectedInt8);
    ValueIdToSharedTensorMap weights_map;
    ValueIdToSharedTensorMap params_map;
    SharedMemoryManager mgr(
        gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(g.graph),
        create_fn, &context, weights_map, params_map, false, &cache, false);
    mgr.SetWeightsManager(std::make_shared<WeightsManager>());
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));

    const SharedConstTensor& entry = weights_map.at(71u);
    EXPECT_EQ(
        CopyTensorData(*params_map.at(*entry.scale_global_tensor_id).weights),
        cold_scale_bytes);
    EXPECT_EQ(CopyTensorData(
                  *params_map.at(*entry.zero_point_global_tensor_id).weights),
              cold_zp_bytes);
#if defined(__APPLE__)
    EXPECT_EQ(mmap_callback_count, 2);
#endif
  }
}

TEST(SharedMemoryManagerHostTest,
     SerializesAndRestoresBlockwiseV1AndV2QuantizationParams) {
  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.max_allocation_size = 1 << 20;
  gpu_info.opencl_info.buffer_max_size = 1 << 20;
  const CreateGpuModelInfo create_info = MakeCreateInfo();
  const std::string cache_dir = ::testing::TempDir();

  auto make_create_fn = [](int* mmap_count) {
    return [mmap_count](TensorDescriptor& td, size_t,
                        ::litert::ml_drift::ReleaseDataCallback release_cb,
                        std::unique_ptr<GpuSpatialTensor>& out) {
      TensorDescriptor owned_desc;
      td.CopyWithoutData(&owned_desc);
      const absl::Span<const uint8_t> bytes = td.GetData();
      owned_desc.SetData(std::vector<uint8_t>(bytes.begin(), bytes.end()));
      if (release_cb) {
        ++(*mmap_count);
        (*release_cb)();
      }
      out = std::make_unique<FakeGpuSpatialTensor>(owned_desc);
      return absl::OkStatus();
    };
  };

  // Blockwise v1 scale + zero point.
  {
    constexpr char kToken[] = "blockwise_v1_params_cache";
    constexpr uint64_t kModelId = 1003;
    int8_t weights_data[16] = {1,  2,  3,  4,  5,  6,  7,  8,
                               -1, -2, -3, -4, -5, -6, -7, -8};
    float scale_data[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    int32_t zp_data[4] = {1, -1, 2, -2};
    IntArrayGuard w_dims{2, 8};
    IntArrayGuard s_dims{2, 2};
    TfLiteBlockwiseQuantization quant = {
        .scale = 1, .zero_point = 2, .blocksize = 4};
    TfLiteTensor tensors[3] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data,
                        sizeof(weights_data)),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scale_data,
                        sizeof(scale_data)),
        MakeConstTensor(kTfLiteInt32, s_dims.array, zp_data, sizeof(zp_data)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantization, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 3;

    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = 81;
    int mmap_count = 0;
    std::vector<uint8_t> cold_scales;
    std::vector<uint8_t> cold_zps;
    {
      SerializationWeightCache cache;
      ASSERT_OK(cache.StartBuild(cache_dir, kToken, kModelId));
      BatchedFcGraph g = BuildBatchedFcGraph(
          OHWI(2, 1, 1, 8), OperationType::kFullyConnectedInt8);
      ValueIdToSharedTensorMap weights_map;
      ValueIdToSharedTensorMap params_map;
      SharedMemoryManager mgr(gpu_info, create_info,
                              std::make_unique<GraphFloat32Adapter>(g.graph),
                              make_create_fn(&mmap_count), &context,
                              weights_map, params_map, false, &cache, false);
      absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
      ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));
      const SharedConstTensor& entry = weights_map.at(81u);
      EXPECT_THAT(mgr.GetStoredSerializedParamTensorIds(),
                  ::testing::ElementsAre(*entry.scale_global_tensor_id,
                                         *entry.zero_point_global_tensor_id));
      cold_scales =
          CopyTensorData(*params_map.at(*entry.scale_global_tensor_id).weights);
      cold_zps = CopyTensorData(
          *params_map.at(*entry.zero_point_global_tensor_id).weights);
      ASSERT_OK(cache.StopBuild());
    }

    tensors[0].data.int8 = nullptr;
    tensors[1].data.f = nullptr;
    tensors[2].data.i32 = nullptr;
    {
      SerializationWeightCache cache;
      ASSERT_OK(cache.Load(cache_dir, kToken, kModelId));
      BatchedFcGraph g = BuildBatchedFcGraph(
          OHWI(2, 1, 1, 8), OperationType::kFullyConnectedInt8);
      ValueIdToSharedTensorMap weights_map;
      ValueIdToSharedTensorMap params_map;
      SharedMemoryManager mgr(gpu_info, create_info,
                              std::make_unique<GraphFloat32Adapter>(g.graph),
                              make_create_fn(&mmap_count), &context,
                              weights_map, params_map, false, &cache, false);
      absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
      ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));
      const SharedConstTensor& entry = weights_map.at(81u);
      EXPECT_EQ(
          CopyTensorData(*params_map.at(*entry.scale_global_tensor_id).weights),
          cold_scales);
      EXPECT_EQ(CopyTensorData(
                    *params_map.at(*entry.zero_point_global_tensor_id).weights),
                cold_zps);
#if defined(__APPLE__)
      EXPECT_EQ(mmap_count, 3);
#endif
    }
  }

  // Blockwise v2 scale + zero point.
  {
    constexpr char kToken[] = "blockwise_v2_params_cache";
    constexpr uint64_t kModelId = 1004;
    int8_t weights_data[24];
    for (int i = 0; i < 24; ++i) weights_data[i] = static_cast<int8_t>(i - 12);
    float scales[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float zp[1] = {-0.5f};
    IntArrayGuard w_dims{2, 3, 4};
    IntArrayGuard s_dims{2, 3, 1};
    IntArrayGuard zp_dims{1, 1, 1};
    IntArrayGuard bshape{1, 1, 4};
    TfLiteBlockwiseQuantizationV2 quant = {
        .scale = 1, .zero_point = 2, .block_shape = bshape.array};
    TfLiteTensor tensors[3] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights_data,
                        sizeof(weights_data)),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
        MakeConstTensor(kTfLiteFloat32, zp_dims.array, zp, sizeof(zp)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 3;

    ::litert::ml_drift::SharedTfliteTensor info;
    info.tflite_tensor_id = 0;
    info.global_id = 91;
    info.oi_transposed = false;
    int mmap_count = 0;
    std::vector<uint8_t> cold_scales;
    std::vector<uint8_t> cold_zps;
    {
      SerializationWeightCache cache;
      ASSERT_OK(cache.StartBuild(cache_dir, kToken, kModelId));
      BatchedFcGraph g = BuildBatchedFcGraph(
          OHWI(3, 2, 1, 4), OperationType::kFullyConnectedInt8);
      ValueIdToSharedTensorMap weights_map;
      ValueIdToSharedTensorMap params_map;
      SharedMemoryManager mgr(gpu_info, create_info,
                              std::make_unique<GraphFloat32Adapter>(g.graph),
                              make_create_fn(&mmap_count), &context,
                              weights_map, params_map, false, &cache, false);
      absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
      ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));
      const SharedConstTensor& entry = weights_map.at(91u);
      EXPECT_THAT(mgr.GetStoredSerializedParamTensorIds(),
                  ::testing::ElementsAre(*entry.scale_global_tensor_id,
                                         *entry.zero_point_global_tensor_id));
      cold_scales =
          CopyTensorData(*params_map.at(*entry.scale_global_tensor_id).weights);
      cold_zps = CopyTensorData(
          *params_map.at(*entry.zero_point_global_tensor_id).weights);
      ASSERT_OK(cache.StopBuild());
    }

    tensors[0].data.int8 = nullptr;
    // Overwrite source values (keeping non-null pointers for metadata
    // validation) to prove warm load restores strictly from the cache.
    for (float& s : scales) s = 99.0f;
    zp[0] = 77.0f;
    {
      SerializationWeightCache cache;
      ASSERT_OK(cache.Load(cache_dir, kToken, kModelId));
      BatchedFcGraph g = BuildBatchedFcGraph(
          OHWI(3, 2, 1, 4), OperationType::kFullyConnectedInt8);
      ValueIdToSharedTensorMap weights_map;
      ValueIdToSharedTensorMap params_map;
      SharedMemoryManager mgr(gpu_info, create_info,
                              std::make_unique<GraphFloat32Adapter>(g.graph),
                              make_create_fn(&mmap_count), &context,
                              weights_map, params_map, false, &cache, false);
      absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
      ASSERT_OK(mgr.RegisterExternalConstantTensors(g.weights->id, info, ext));
      const SharedConstTensor& entry = weights_map.at(91u);
      EXPECT_EQ(
          CopyTensorData(*params_map.at(*entry.scale_global_tensor_id).weights),
          cold_scales);
      EXPECT_EQ(CopyTensorData(
                    *params_map.at(*entry.zero_point_global_tensor_id).weights),
                cold_zps);
#if defined(__APPLE__)
      EXPECT_EQ(mmap_count, 3);
#endif
    }
  }
}

}  // namespace
}  // namespace ml_drift
