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

TEST(SharedMemoryManagerTest, DefersExternalFloatTensorWithoutDereferencing) {
  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.gpu_api = GpuApi::kWebGpu;
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  int create_tensor_calls = 0;
  auto create_fn =
      [&](TensorDescriptor& desc, size_t,
          ::litert::ml_drift::ReleaseDataCallback,
          std::unique_ptr<GpuSpatialTensor>& out) -> absl::Status {
    ++create_tensor_calls;
    out = std::make_unique<FakeGpuSpatialTensor>(desc);
    return absl::OkStatus();
  };

  constexpr uint32_t kExternalBufferId = 0x8000010EU;
  IntArrayGuard dims({4, 6});
  // Intentionally invalid pointer derived from external_buffer_id, mirroring
  // maybe_bind_data for streamed WebGPU weights. Dereferencing it would fault.
  void* dummy_ptr = reinterpret_cast<void*>(
      static_cast<uintptr_t>(kExternalBufferId));
  TfLiteTensor tflite_tensor =
      MakeConstTensor(kTfLiteFloat32, dims.array, dummy_ptr, 4 * 6 * 4);
  TfLiteContext context = {};
  context.tensors = &tflite_tensor;
  context.tensors_size = 1;

  GraphFloat32 graph;
  Node* fc = graph.NewNode();
  fc->operation.type = ToString(OperationType::kFullyConnected);
  Value* src = graph.NewValue();
  src->tensor.shape = BHWC(1, 1, 1, 6);
  src->tensor.type = DataType::kFloat16;
  Value* weights = graph.NewValue();
  weights->tensor.shape = BHWC(4, 1, 1, 6);
  weights->tensor.type = DataType::kFloat32;
  Value* dst = graph.NewValue();
  dst->tensor.shape = BHWC(1, 1, 1, 4);
  graph.AddConsumer(fc->id, src->id);
  graph.AddConsumer(fc->id, weights->id);
  graph.SetProducer(fc->id, dst->id);

  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  SharedMemoryManager mgr(
      gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(graph),
      create_fn, &context, weights_map, params_map,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*madvise_original_tensors=*/false,
      /*experimental_int4_unpacking=*/false,
      /*experimental_int2_unpacking=*/false,
      /*create_tensor_from_device_buffer_func=*/nullptr,
      /*maybe_bind_tensor_data_func=*/nullptr,
      /*packing_lookup_func=*/nullptr,
      /*maybe_get_external_buffer_id_func=*/
      [kExternalBufferId](int) -> absl::StatusOr<uint32_t> {
        return kExternalBufferId;
      });
  mgr.SetWeightsManager(std::make_shared<WeightsManager>());
  mgr.EnableDeferredExternalFloatTensors();

  ::litert::ml_drift::SharedTfliteTensor shared_info;
  shared_info.tflite_tensor_id = 0;
  shared_info.global_id = kExternalBufferId;

  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> local_to_global;
  ASSERT_OK(mgr.RegisterExternalConstantTensors(weights->id, shared_info,
                                                local_to_global));

  EXPECT_EQ(create_tensor_calls, 0);
  EXPECT_EQ(weights->tensor.type, DataType::kFloat16);
  ASSERT_EQ(mgr.GetDeferredFloatTensorConversions().size(), 1);
  EXPECT_EQ(mgr.GetWeightIdToExternalBufferIdMap().at(weights->id),
            kExternalBufferId);

  // Seed gpu_model with an existing tensor id 5 to verify appended ids do not
  // collide.
  GpuModel gpu_model;
  gpu_model.tensors.emplace(
      5, TensorDescriptor(DataType::kFloat32, TensorStorageType::kBuffer,
                          Layout::kLinear));
  absl::flat_hash_map<ValueId, ValueId> io_mapping;
  std::vector<WeightsManager::UploadWeightsInfo> upload_infos;
  ASSERT_OK(mgr.AppendDeferredFloatTensorConversions(&gpu_model, &io_mapping,
                                                     &upload_infos));

  ASSERT_EQ(gpu_model.nodes.size(), 1);
  ASSERT_EQ(upload_infos.size(), 1);
  EXPECT_EQ(upload_infos[0].input_id, 6);
  EXPECT_EQ(upload_infos[0].data, dummy_ptr);
  EXPECT_EQ(upload_infos[0].size, 4 * 6 * sizeof(float));
  EXPECT_EQ(io_mapping.at(7), weights->id);
  EXPECT_EQ(gpu_model.tensors.at(6).GetDataType(), DataType::kFloat32);
  EXPECT_EQ(gpu_model.tensors.at(6).GetLayout(), Layout::kLinear);
  EXPECT_EQ(gpu_model.tensors.at(7).GetDataType(), DataType::kFloat16);
  EXPECT_EQ(gpu_model.tensors.at(7).GetLayout(), Layout::kBHWC);
  EXPECT_EQ(gpu_model.tensors.at(7).GetBHWCShape(), BHWC(4, 1, 1, 6));
}

TEST(SharedMemoryManagerTest, DeferredExternalFloatWithoutWeightsManagerFails) {
  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.gpu_api = GpuApi::kWebGpu;
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  auto create_fn =
      [](TensorDescriptor& desc, size_t,
         ::litert::ml_drift::ReleaseDataCallback,
         std::unique_ptr<GpuSpatialTensor>& out) -> absl::Status {
    out = std::make_unique<FakeGpuSpatialTensor>(desc);
    return absl::OkStatus();
  };

  IntArrayGuard dims({2, 4});
  TfLiteTensor tflite_tensor =
      MakeConstTensor(kTfLiteFloat32, dims.array, nullptr, 2 * 4 * 4);
  TfLiteContext context = {};
  context.tensors = &tflite_tensor;
  context.tensors_size = 1;

  GraphFloat32 graph;
  Value* weights = graph.NewValue();
  weights->tensor.shape = BHWC(2, 1, 1, 4);
  weights->tensor.type = DataType::kFloat32;

  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  SharedMemoryManager mgr(
      gpu_info, create_info, std::make_unique<GraphFloat32Adapter>(graph),
      create_fn, &context, weights_map, params_map,
      /*has_prepacked_tflite_tensors=*/false, /*serialization_cache=*/nullptr,
      /*madvise_original_tensors=*/false,
      /*experimental_int4_unpacking=*/false,
      /*experimental_int2_unpacking=*/false,
      /*create_tensor_from_device_buffer_func=*/nullptr,
      /*maybe_bind_tensor_data_func=*/nullptr,
      /*packing_lookup_func=*/nullptr,
      /*maybe_get_external_buffer_id_func=*/
      [](int) -> absl::StatusOr<uint32_t> { return 42U; });
  mgr.EnableDeferredExternalFloatTensors();

  ::litert::ml_drift::SharedTfliteTensor shared_info;
  shared_info.tflite_tensor_id = 0;
  shared_info.global_id = 42;
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> local_to_global;
  EXPECT_THAT(mgr.RegisterExternalConstantTensors(weights->id, shared_info,
                                                  local_to_global),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace ml_drift
