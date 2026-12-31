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

#include <algorithm>
#include <any>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "fp16.h"  // from @FP16
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/gf32_graph_adapter.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"

namespace ml_drift {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AnyOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::StartsWith;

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

// Shares 2-D blockwise v2 INT2 weights `[O = 4, I = 8]` with one scale per
// output channel and a centered grid (zero point -0.5). Every value of row `o`
// is the same (0, 1, -2 and -1), so the rows sum to {0, 8, -16, -8}.
class BlockwiseV2Int2WeightsTest : public testing::Test {
 protected:
  BlockwiseV2Int2WeightsTest() {
    tensors_[0] = MakeConstTensor(kTfLiteInt2, weights_dims_.array, weights_,
                                  sizeof(weights_));
    tensors_[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant_};
    tensors_[1] = MakeConstTensor(kTfLiteFloat32, scale_dims_.array, scales_,
                                  sizeof(scales_));
    tensors_[2] = MakeConstTensor(kTfLiteFloat32, zero_point_dims_.array,
                                  zero_point_, sizeof(zero_point_));
    context_.tensors = tensors_;
    context_.tensors_size = 3;
    shared_info_.tflite_tensor_id = 0;
    shared_info_.global_id = 7;
    shared_info_.oi_transposed = false;
    gpu_info_.opencl_info.max_allocation_size = 1 << 20;
    gpu_info_.opencl_info.buffer_max_size = 1 << 20;
    gpu_info_.opencl_info.max_work_group_size_x = 1024;
    gpu_info_.opencl_info.max_work_group_size_y = 1024;
    gpu_info_.opencl_info.max_work_group_size_z = 1024;
    gpu_info_.opencl_info.max_work_group_total_size = 1024;
    gpu_info_.opencl_info.extensions.push_back("cl_khr_integer_dot_product");
  }

  Value* AddWeights(GraphFloat32* graph) {
    Value* weights = graph->NewValue();
    weights->tensor.shape = BHWC(4, 1, 1, 8);
    weights->tensor.type = DataType::kInt8;
    return weights;
  }

  // Adds a quantized FullyConnected node that runs `weights` over `tokens`
  // tokens.
  Node* AddFullyConnected(GraphFloat32* graph, Value* weights, int tokens,
                          DataType type = DataType::kFloat32) {
    Node* node = graph->NewNode();
    node->operation.type = ToString(OperationType::kFullyConnectedInt2);
    Value* input = graph->NewValue();
    input->tensor.shape = BHWC(1, 1, tokens, 8);
    input->tensor.type = type;
    Value* output = graph->NewValue();
    output->tensor.shape = BHWC(1, 1, tokens, 4);
    output->tensor.type = type;
    graph->AddConsumer(node->id, input->id);
    graph->AddConsumer(node->id, weights->id);
    graph->SetProducer(node->id, output->id);
    return node;
  }

  // Registers `weights` for the model signature `graph`.
  absl::Status Register(
      GraphFloat32* graph, Value* weights,
      absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId>* ext) {
    auto create_fn = [this](TensorDescriptor& td, size_t,
                            ::litert::ml_drift::ReleaseDataCallback,
                            std::unique_ptr<GpuSpatialTensor>& out) {
      ++create_count_;
      out = std::make_unique<FakeGpuSpatialTensor>(td);
      return absl::OkStatus();
    };
    SharedMemoryManager manager(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(*graph),
        create_fn, &context_, weights_map_, params_map_,
        /*has_prepacked_tflite_tensors=*/false,
        /*serialization_cache=*/nullptr, /*madvise_original_tensors=*/false);
    return manager.RegisterExternalConstantTensors(weights->id, shared_info_,
                                                   *ext);
  }

  template <typename T>
  std::vector<T> ReadParam(uint32_t param_global_id) {
    const std::vector<uint8_t> bytes =
        CopyTensorData(*params_map_.at(param_global_id).weights);
    std::vector<T> values(bytes.size() / sizeof(T));
    std::copy_n(bytes.begin(), values.size() * sizeof(T),
                reinterpret_cast<uint8_t*>(values.data()));
    return values;
  }

  int8_t weights_[8] = {0x00,
                        0x00,
                        0x55,
                        0x55,
                        static_cast<int8_t>(0xAA),
                        static_cast<int8_t>(0xAA),
                        static_cast<int8_t>(0xFF),
                        static_cast<int8_t>(0xFF)};
  float scales_[4] = {1.0f, 2.0f, 4.0f, 8.0f};
  float zero_point_[1] = {-0.5f};
  IntArrayGuard weights_dims_{4, 8};
  IntArrayGuard scale_dims_{4, 1};
  IntArrayGuard zero_point_dims_{1, 1};
  IntArrayGuard block_shape_{1, 8};
  TfLiteBlockwiseQuantizationV2 quant_ = {
      .scale = 1, .zero_point = 2, .block_shape = block_shape_.array};
  TfLiteTensor tensors_[3];
  TfLiteContext context_ = {};
  ::litert::ml_drift::SharedTfliteTensor shared_info_;
  GpuInfo gpu_info_ = MakeDefaultGpuInfo();
  CreateGpuModelInfo create_info_ = MakeCreateInfo();
  ValueIdToSharedTensorMap weights_map_;
  ValueIdToSharedTensorMap params_map_;
  int create_count_ = 0;
};

TEST_F(BlockwiseV2Int2WeightsTest, MultiTokenConsumerRunsAsInt8Convolution) {
  GraphFloat32 graph;
  Value* weights = AddWeights(&graph);
  const Node* decode = AddFullyConnected(&graph, weights, /*tokens=*/1);
  const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);

  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  ASSERT_OK(Register(&graph, weights, &ext));

  const SharedConstTensor& entry = weights_map_.at(7);
  ASSERT_TRUE(entry.zero_point_global_tensor_id.has_value());
  ASSERT_TRUE(entry.conv_zero_point_global_tensor_id.has_value());
  ASSERT_TRUE(entry.weights_sum_i_global_tensor_id.has_value());
  // The single-token consumer keeps the FullyConnected kernel and its params.
  const std::vector<Value*> decode_inputs = graph.FindInputs(decode->id);
  ASSERT_THAT(decode_inputs, SizeIs(4));
  EXPECT_EQ(ext.at(decode_inputs[2]->id).value, *entry.scale_global_tensor_id);
  EXPECT_EQ(ext.at(decode_inputs[3]->id).value,
            *entry.zero_point_global_tensor_id);
  // The multi-token consumer gets the zero points as the additive offsets
  // `-scale * zero_point`, followed by weights_sum_i.
  const std::vector<Value*> prefill_inputs = graph.FindInputs(prefill->id);
  ASSERT_THAT(prefill_inputs, SizeIs(5));
  EXPECT_EQ(ext.at(prefill_inputs[2]->id).value, *entry.scale_global_tensor_id);
  EXPECT_EQ(ext.at(prefill_inputs[3]->id).value,
            *entry.conv_zero_point_global_tensor_id);
  EXPECT_EQ(ext.at(prefill_inputs[4]->id).value,
            *entry.weights_sum_i_global_tensor_id);
  EXPECT_EQ(prefill_inputs[4]->tensor.type, DataType::kInt32);
  EXPECT_THAT(ReadParam<float>(*entry.scale_global_tensor_id),
              ElementsAre(1.0f, 2.0f, 4.0f, 8.0f));
  EXPECT_THAT(ReadParam<float>(*entry.zero_point_global_tensor_id),
              ElementsAre(-0.5f, -0.5f, -0.5f, -0.5f));
  EXPECT_THAT(ReadParam<float>(*entry.conv_zero_point_global_tensor_id),
              ElementsAre(0.5f, 1.0f, 2.0f, 4.0f));
  EXPECT_THAT(ReadParam<int32_t>(*entry.weights_sum_i_global_tensor_id),
              ElementsAre(0, 8, -16, -8));
}

TEST_F(BlockwiseV2Int2WeightsTest, DenormalFp16ScalesBecomeSmallestNormal) {
  // Hardware that flushes FP16 denormals to zero would zero these scales.
  gpu_info_.opencl_info.is_fp16_ftz_hardware_forced = true;
  create_info_.precision = CalculationsPrecision::kF16;
  scales_[0] = 1e-6f;
  scales_[1] = -1e-6f;
  GraphFloat32 graph;
  Value* weights = AddWeights(&graph);
  AddFullyConnected(&graph, weights, /*tokens=*/1, DataType::kFloat16);
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  ASSERT_OK(Register(&graph, weights, &ext));

  std::vector<float> scales;
  for (uint16_t half :
       ReadParam<uint16_t>(*weights_map_.at(7).scale_global_tensor_id)) {
    scales.push_back(fp16_ieee_to_fp32_value(half));
  }
  const float min_normal_fp16 = 6.1035e-5f;
  EXPECT_THAT(scales, ElementsAre(FloatNear(min_normal_fp16, 1e-7f),
                                  FloatNear(-min_normal_fp16, 1e-7f), 4.0f,
                                  8.0f));
}

TEST_F(BlockwiseV2Int2WeightsTest, LaterSignatureAddsInt8ConvolutionParams) {
  // The first signature only decodes: weights, scales and zero points.
  GraphFloat32 decode_graph;
  Value* decode_weights = AddWeights(&decode_graph);
  AddFullyConnected(&decode_graph, decode_weights, /*tokens=*/1);
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> decode_ext;
  ASSERT_OK(Register(&decode_graph, decode_weights, &decode_ext));
  EXPECT_EQ(create_count_, 3);
  EXPECT_FALSE(weights_map_.at(7).conv_zero_point_global_tensor_id.has_value());

  // The first multi-token signature adds the offsets and weights_sum_i, which
  // the next one reuses.
  for (int i = 0; i < 2; ++i) {
    GraphFloat32 prefill_graph;
    Value* prefill_weights = AddWeights(&prefill_graph);
    const Node* prefill =
        AddFullyConnected(&prefill_graph, prefill_weights, /*tokens=*/64);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> prefill_ext;
    ASSERT_OK(Register(&prefill_graph, prefill_weights, &prefill_ext));
    EXPECT_EQ(create_count_, 5);
    const SharedConstTensor& entry = weights_map_.at(7);
    const std::vector<Value*> inputs = prefill_graph.FindInputs(prefill->id);
    ASSERT_THAT(inputs, SizeIs(5));
    EXPECT_EQ(prefill_ext.at(inputs[3]->id).value,
              *entry.conv_zero_point_global_tensor_id);
    EXPECT_EQ(prefill_ext.at(inputs[4]->id).value,
              *entry.weights_sum_i_global_tensor_id);
  }
}

TEST_F(BlockwiseV2Int2WeightsTest,
       MultiTokenConsumerKeepsParamsWithoutInt8Convolution) {
  gpu_info_.opencl_info.extensions.clear();
  GraphFloat32 graph;
  Value* weights = AddWeights(&graph);
  const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);

  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  ASSERT_OK(Register(&graph, weights, &ext));

  const SharedConstTensor& entry = weights_map_.at(7);
  const std::vector<Value*> inputs = graph.FindInputs(prefill->id);
  ASSERT_THAT(inputs, SizeIs(4));
  EXPECT_EQ(ext.at(inputs[3]->id).value, *entry.zero_point_global_tensor_id);
  EXPECT_FALSE(entry.conv_zero_point_global_tensor_id.has_value());
  EXPECT_FALSE(entry.weights_sum_i_global_tensor_id.has_value());
}

// The additive zero point offsets are only valid for ML Drift's int8
// convolution, so the consumers that get them must be exactly the ones that
// GpuModelBuilder lowers to that convolution.
TEST_F(BlockwiseV2Int2WeightsTest, Int8ConvolutionParamsMatchMlDriftLowering) {
  GpuInfo adreno_info = gpu_info_;
  adreno_info.vendor = GpuVendor::kQualcomm;
  adreno_info.adreno_info.generation = AdrenoInfo::Generation::kGen8;
  adreno_info.opencl_info.extensions = {"cl_qcom_dot_product8"};
  GpuInfo mali_info = gpu_info_;
  mali_info.vendor = GpuVendor::kMali;
  mali_info.opencl_info.extensions = {
      "cl_arm_integer_dot_product_accumulate_int8"};
  GpuInfo no_int8_info = gpu_info_;
  no_int8_info.opencl_info.extensions.clear();

  int int8_convolutions = 0;
  int fully_connected_kernels = 0;
  for (const GpuInfo& gpu_info :
       {gpu_info_, adreno_info, mali_info, no_int8_info}) {
    for (CalculationsPrecision precision :
         {CalculationsPrecision::kF32, CalculationsPrecision::kF16,
          CalculationsPrecision::kF32F16}) {
      for (int tokens : {1, 4, 5, 8, 9, 16, 17, 64}) {
        SCOPED_TRACE(testing::Message()
                     << "vendor=" << static_cast<int>(gpu_info.vendor)
                     << " int8=" << !gpu_info.opencl_info.extensions.empty()
                     << " precision=" << static_cast<int>(precision)
                     << " tokens=" << tokens);
        gpu_info_ = gpu_info;
        create_info_.precision = precision;
        weights_map_.clear();
        params_map_.clear();
        const DataType type = precision == CalculationsPrecision::kF32
                                  ? DataType::kFloat32
                                  : DataType::kFloat16;
        GraphFloat32 graph;
        Value* weights = AddWeights(&graph);
        const Node* node = AddFullyConnected(&graph, weights, tokens, type);
        absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
        ASSERT_OK(Register(&graph, weights, &ext));
        const std::vector<Value*> inputs = graph.FindInputs(node->id);
        ASSERT_THAT(inputs, AnyOf(SizeIs(4), SizeIs(5)));

        // Lowers the node as ML Drift does, with the params it was given.
        GpuModelBuilder builder(gpu_info, ModelHints(), precision,
                                TensorStorageType::kBuffer);
        auto add_param = [&](const Value* input) {
          return builder.AddConstantTensor(
              params_map_.at(ext.at(input->id).value).weights->GetDescriptor());
        };
        const GpuModelBuilder::TensorHandle src =
            builder.AddTensor(inputs[0]->tensor.shape, type);
        const GpuModelBuilder::TensorHandle weights_handle =
            builder.AddConstantTensor(
                weights_map_.at(7).weights->GetDescriptor());
        const GpuModelBuilder::TensorHandle scale = add_param(inputs[2]);
        const GpuModelBuilder::TensorHandle zero_point = add_param(inputs[3]);
        std::optional<GpuModelBuilder::TensorHandle> weights_sum_i;
        if (inputs.size() == 5) {
          weights_sum_i = add_param(inputs[4]);
        }
        const OHWI weights_shape(4, 1, 1, 8);
        const GpuModelBuilder::TensorHandle dst =
            builder.FullyConnectedInt2ExternalWeights(
                src,
                CreateExternalWeights(
                    weights_handle,
                    GetFullyConnectedInt2WeightsDesc(gpu_info, weights_shape),
                    weights_shape, OHWI(4, 1, 1, 1), &scale, &zero_point,
                    weights_sum_i.has_value() ? &*weights_sum_i : nullptr),
                /*biases=*/nullptr);
        GpuModel gpu_model;
        ASSERT_OK(builder.GetGpuModel(std::vector<ValueId>{src.id},
                                      std::vector<ValueId>{dst.id},
                                      &gpu_model));
        std::vector<std::string> node_names;
        for (const GpuNode& gpu_node : gpu_model.nodes) {
          node_names.push_back(gpu_node.name);
        }

        if (inputs.size() == 5) {
          EXPECT_THAT(node_names, Contains(StartsWith("convolution_int8")));
          ++int8_convolutions;
        } else {
          EXPECT_THAT(node_names, Not(Contains(StartsWith("convolution_int"))));
          fully_connected_kernels += std::count(
              node_names.begin(), node_names.end(), "fc1x1_int2_weights");
        }
      }
    }
  }
  // Both lowerings are covered.
  EXPECT_GT(int8_convolutions, 0);
  EXPECT_GT(fully_connected_kernels, 0);
}

TEST_F(BlockwiseV2Int2WeightsTest, TruncatedInt2WeightsBufferReturnsError) {
  // First create the weights tensor normally into a serialization cache so the
  // weight-repacking path succeeds from cache, then truncate
  // `tensors_[0].bytes` so `CalculateWeightsSumI` rejects the short INT2 buffer
  // instead of reading out of bounds.
  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "blockwise_v2_int2_truncated_buffer";
  constexpr uint64_t kModelId = 0x20260001ULL;
  {
    GraphFloat32 g;
    Value* w = AddWeights(&g);
    AddFullyConnected(&g, w, /*tokens=*/1);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(Register(&g, w, &ext));

    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    ASSERT_OK(cache.Insert(shared_info_.global_id,
                           /*is_quantization_param_tensor=*/false,
                           weights_map_.at(shared_info_.global_id)
                               .weights->GetDescriptor()));
    ASSERT_OK(cache.StopBuild());
  }

  weights_map_.clear();
  params_map_.clear();
  tensors_[0].bytes = sizeof(weights_) - 1;

  SerializationWeightCache cache;
  ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
  GraphFloat32 graph;
  Value* weights = AddWeights(&graph);
  AddFullyConnected(&graph, weights, /*tokens=*/64);
  auto create_fn = [this](TensorDescriptor& td, size_t,
                          ::litert::ml_drift::ReleaseDataCallback,
                          std::unique_ptr<GpuSpatialTensor>& out) {
    ++create_count_;
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };
  SharedMemoryManager manager(
      gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
      create_fn, &context_, weights_map_, params_map_,
      /*has_prepacked_tflite_tensors=*/false, &cache,
      /*madvise_original_tensors=*/false);
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  EXPECT_THAT(
      manager.RegisterExternalConstantTensors(weights->id, shared_info_, ext),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(BlockwiseV2Int2WeightsTest, StreamedExternalWeightSkipsInt8Convolution) {
  // Emscripten WebGPU stores a non-zero external buffer ID sentinel in
  // `raw_const`; dereferencing it would segfault.
  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "blockwise_v2_int2_streamed_weight";
  constexpr uint64_t kModelId = 0x20260002ULL;
  {
    GraphFloat32 g;
    Value* w = AddWeights(&g);
    AddFullyConnected(&g, w, /*tokens=*/1);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(Register(&g, w, &ext));

    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    ASSERT_OK(cache.Insert(shared_info_.global_id,
                           /*is_quantization_param_tensor=*/false,
                           weights_map_.at(shared_info_.global_id)
                               .weights->GetDescriptor()));
    ASSERT_OK(cache.StopBuild());
  }

  weights_map_.clear();
  params_map_.clear();
  tensors_[0].data.raw = reinterpret_cast<char*>(static_cast<uintptr_t>(42));
  auto get_external_id = [](int) -> absl::StatusOr<uint32_t> { return 42u; };
  auto create_fn = [this](TensorDescriptor& td, size_t,
                          ::litert::ml_drift::ReleaseDataCallback,
                          std::unique_ptr<GpuSpatialTensor>& out) {
    ++create_count_;
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  SerializationWeightCache cache;
  ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));

  // First signature (CreateBlockwiseV2QuantizationParams).
  {
    GraphFloat32 graph;
    Value* weights = AddWeights(&graph);
    const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);
    SharedMemoryManager manager(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context_, weights_map_, params_map_,
        /*has_prepacked_tflite_tensors=*/false, &cache, false, false, false,
        nullptr, nullptr, nullptr, get_external_id);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(manager.RegisterExternalConstantTensors(weights->id, shared_info_,
                                                      ext));
    EXPECT_THAT(graph.FindInputs(prefill->id), SizeIs(4));
    EXPECT_FALSE(
        weights_map_.at(7).conv_zero_point_global_tensor_id.has_value());
    EXPECT_FALSE(weights_map_.at(7).weights_sum_i_global_tensor_id.has_value());
  }

  // Second signature (RetrieveTensorWithScaleAndZeroPoint).
  {
    GraphFloat32 graph;
    Value* weights = AddWeights(&graph);
    const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);
    SharedMemoryManager manager(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context_, weights_map_, params_map_,
        /*has_prepacked_tflite_tensors=*/false, &cache, false, false, false,
        nullptr, nullptr, nullptr, get_external_id);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(manager.RegisterExternalConstantTensors(weights->id, shared_info_,
                                                      ext));
    EXPECT_THAT(graph.FindInputs(prefill->id), SizeIs(4));
    EXPECT_FALSE(
        weights_map_.at(7).conv_zero_point_global_tensor_id.has_value());
    EXPECT_FALSE(weights_map_.at(7).weights_sum_i_global_tensor_id.has_value());
  }
}

TEST_F(BlockwiseV2Int2WeightsTest,
       SerializationCacheCrossTokenCountReusePreservesParamIds) {
  // Two independent 2-D blockwise v2 INT2 weights: row values for layer 1 are
  // {1, -1, 0, -2}, so its row sums are {8, -8, 0, -16}.
  int8_t weights2[8] = {0x55,
                        0x55,
                        static_cast<int8_t>(0xFF),
                        static_cast<int8_t>(0xFF),
                        0x00,
                        0x00,
                        static_cast<int8_t>(0xAA),
                        static_cast<int8_t>(0xAA)};
  TfLiteBlockwiseQuantizationV2 quant2 = {
      .scale = 1, .zero_point = 2, .block_shape = block_shape_.array};
  TfLiteTensor all_tensors[4] = {
      tensors_[0],
      tensors_[1],
      tensors_[2],
      MakeConstTensor(kTfLiteInt2, weights_dims_.array, weights2,
                      sizeof(weights2)),
  };
  all_tensors[3].quantization = {kTfLiteBlockwiseQuantizationV2, &quant2};
  TfLiteContext ctx = {};
  ctx.tensors = all_tensors;
  ctx.tensors_size = 4;

  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "blockwise_v2_int2_cross_token_cache";
  constexpr uint64_t kModelId = 0x20260003ULL;
  uint32_t cold_sum_id_0 = 0;
  uint32_t cold_sum_id_1 = 0;

  // Cold build with decode-only (tokens = 1): decode consumers still bind only
  // 4 inputs, while `conv_zero_point` and `weights_sum_i` are allocated and
  // cached with spatial-size-invariant IDs.
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    GraphFloat32 graph;
    Value* w0 = AddWeights(&graph);
    Value* w1 = AddWeights(&graph);
    const Node* fc0 = AddFullyConnected(&graph, w0, /*tokens=*/1);
    const Node* fc1 = AddFullyConnected(&graph, w1, /*tokens=*/1);
    ValueIdToSharedTensorMap w_map;
    ValueIdToSharedTensorMap p_map;
    SharedMemoryManager mgr(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &ctx, w_map, p_map, /*has_prepacked_tflite_tensors=*/false,
        &cache, /*madvise_original_tensors=*/false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ::litert::ml_drift::SharedTfliteTensor info0 = shared_info_;
    info0.tflite_tensor_id = 0;
    info0.global_id = 10;
    ::litert::ml_drift::SharedTfliteTensor info1 = shared_info_;
    info1.tflite_tensor_id = 3;
    info1.global_id = 11;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(w0->id, info0, ext));
    ASSERT_OK(mgr.RegisterExternalConstantTensors(w1->id, info1, ext));

    EXPECT_THAT(graph.FindInputs(fc0->id), SizeIs(4));
    EXPECT_THAT(graph.FindInputs(fc1->id), SizeIs(4));
    ASSERT_TRUE(w_map.at(10).weights_sum_i_global_tensor_id.has_value());
    ASSERT_TRUE(w_map.at(11).weights_sum_i_global_tensor_id.has_value());
    cold_sum_id_0 = *w_map.at(10).weights_sum_i_global_tensor_id;
    cold_sum_id_1 = *w_map.at(11).weights_sum_i_global_tensor_id;
    ASSERT_OK(cache.StopBuild());
  }

  // Warm load with multi-token prefill (tokens = 64) and nulled raw weights:
  // both layers must hit the cache with identical param IDs and bind 5 inputs.
  all_tensors[0].data.raw = nullptr;
  all_tensors[3].data.raw = nullptr;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    GraphFloat32 graph;
    Value* w0 = AddWeights(&graph);
    Value* w1 = AddWeights(&graph);
    const Node* fc0 = AddFullyConnected(&graph, w0, /*tokens=*/64);
    const Node* fc1 = AddFullyConnected(&graph, w1, /*tokens=*/64);
    ValueIdToSharedTensorMap w_map;
    ValueIdToSharedTensorMap p_map;
    SharedMemoryManager mgr(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &ctx, w_map, p_map, /*has_prepacked_tflite_tensors=*/false,
        &cache, /*madvise_original_tensors=*/false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ::litert::ml_drift::SharedTfliteTensor info0 = shared_info_;
    info0.tflite_tensor_id = 0;
    info0.global_id = 10;
    ::litert::ml_drift::SharedTfliteTensor info1 = shared_info_;
    info1.tflite_tensor_id = 3;
    info1.global_id = 11;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(w0->id, info0, ext));
    ASSERT_OK(mgr.RegisterExternalConstantTensors(w1->id, info1, ext));

    EXPECT_THAT(graph.FindInputs(fc0->id), SizeIs(5));
    EXPECT_THAT(graph.FindInputs(fc1->id), SizeIs(5));
    ASSERT_TRUE(w_map.at(10).weights_sum_i_global_tensor_id.has_value());
    ASSERT_TRUE(w_map.at(11).weights_sum_i_global_tensor_id.has_value());
    EXPECT_EQ(*w_map.at(10).weights_sum_i_global_tensor_id, cold_sum_id_0);
    EXPECT_EQ(*w_map.at(11).weights_sum_i_global_tensor_id, cold_sum_id_1);

    auto read_sum = [&](uint32_t sum_id) {
      std::vector<int32_t> vals(4, 0);
      p_map.at(sum_id).weights->GetDescriptor().DownloadData(vals.data());
      return vals;
    };
    EXPECT_THAT(read_sum(cold_sum_id_0), ElementsAre(0, 8, -16, -8));
    EXPECT_THAT(read_sum(cold_sum_id_1), ElementsAre(8, -8, 0, -16));
  }
}

TEST_F(BlockwiseV2Int2WeightsTest,
       SerializationCacheMismatchedWeightsSumIRecomputesOrFallsBack) {
  // Pre-populate a cache containing the packed weights plus a mismatched-shape
  // kInt32 entry (8 elements instead of 4) at `weights_sum_i` param ID 4.
  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "blockwise_v2_int2_mismatched_sum_i";
  constexpr uint64_t kModelId = 0x20260004ULL;
  {
    GraphFloat32 g;
    Value* w = AddWeights(&g);
    AddFullyConnected(&g, w, /*tokens=*/1);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(Register(&g, w, &ext));

    TensorDescriptor wrong_shape_sum_i(
        DataType::kInt32, TensorStorageType::kBuffer, Layout::kLinear);
    wrong_shape_sum_i.SetBHWCShape(BHWC(1, 1, 1, 8));
    const int32_t bogus[8] = {99, 99, 99, 99, 99, 99, 99, 99};
    wrong_shape_sum_i.UploadData(bogus);

    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    ASSERT_OK(cache.Insert(shared_info_.global_id,
                           /*is_quantization_param_tensor=*/false,
                           weights_map_.at(shared_info_.global_id)
                               .weights->GetDescriptor()));
    ASSERT_OK(cache.Insert(/*global_tensor_id=*/4,
                           /*is_quantization_param_tensor=*/true,
                           wrong_shape_sum_i));
    ASSERT_OK(cache.StopBuild());
  }

  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  // Case 1: Host weights are available — rejects mismatched cache entry and
  // recomputes the true 4-element `weights_sum_i`.
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    weights_map_.clear();
    params_map_.clear();
    GraphFloat32 graph;
    Value* weights = AddWeights(&graph);
    const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);
    SharedMemoryManager mgr(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context_, weights_map_, params_map_,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(weights->id, shared_info_,
                                                  ext));
    EXPECT_THAT(graph.FindInputs(prefill->id), SizeIs(5));
    ASSERT_TRUE(weights_map_.at(7).weights_sum_i_global_tensor_id.has_value());
    EXPECT_THAT(ReadParam<int32_t>(
                    *weights_map_.at(7).weights_sum_i_global_tensor_id),
                ElementsAre(0, 8, -16, -8));
  }

  // Case 2: Host weights are unavailable (`data.raw == nullptr`) — rejects
  // mismatched cache entry and falls back cleanly to 4 inputs.
  tensors_[0].data.raw = nullptr;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    weights_map_.clear();
    params_map_.clear();
    GraphFloat32 graph;
    Value* weights = AddWeights(&graph);
    const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);
    SharedMemoryManager mgr(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context_, weights_map_, params_map_,
        /*has_prepacked_tflite_tensors=*/false, &cache, false);
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(mgr.RegisterExternalConstantTensors(weights->id, shared_info_,
                                                  ext));
    EXPECT_THAT(graph.FindInputs(prefill->id), SizeIs(4));
    EXPECT_FALSE(
        weights_map_.at(7).conv_zero_point_global_tensor_id.has_value());
    EXPECT_FALSE(weights_map_.at(7).weights_sum_i_global_tensor_id.has_value());
  }
}

TEST_F(BlockwiseV2Int2WeightsTest, GpuWeightsConversionStillCachesWeightsSumI) {
  // With a weights manager the INT2 weights are converted on the GPU later,
  // but weights_sum_i is computed on the host, so it must still be cached.
  const std::string cache_dir = ::testing::TempDir();
  const std::string model_token = "blockwise_v2_int2_weights_manager_sum_i";
  constexpr uint64_t kModelId = 0x20260005ULL;
  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };

  uint32_t cold_sum_id = 0;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.StartBuild(cache_dir, model_token, kModelId));
    GraphFloat32 graph;
    Value* weights = AddWeights(&graph);
    const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);
    SharedMemoryManager manager(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context_, weights_map_, params_map_,
        /*has_prepacked_tflite_tensors=*/false, &cache,
        /*madvise_original_tensors=*/false);
    manager.SetWeightsManager(std::make_shared<WeightsManager>());
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(manager.RegisterExternalConstantTensors(weights->id, shared_info_,
                                                      ext));
    EXPECT_THAT(graph.FindInputs(prefill->id), SizeIs(5));
    ASSERT_TRUE(weights_map_.at(7).weights_sum_i_global_tensor_id.has_value());
    cold_sum_id = *weights_map_.at(7).weights_sum_i_global_tensor_id;
    ASSERT_OK(cache.StopBuild());
  }

  // A warm load without host weights restores weights_sum_i from the cache, so
  // the multi-token consumer still runs as an int8 convolution.
  weights_map_.clear();
  params_map_.clear();
  tensors_[0].data.raw = nullptr;
  {
    SerializationWeightCache cache;
    ASSERT_OK(cache.Load(cache_dir, model_token, kModelId));
    GraphFloat32 graph;
    Value* weights = AddWeights(&graph);
    const Node* prefill = AddFullyConnected(&graph, weights, /*tokens=*/64);
    SharedMemoryManager manager(
        gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
        create_fn, &context_, weights_map_, params_map_,
        /*has_prepacked_tflite_tensors=*/false, &cache,
        /*madvise_original_tensors=*/false);
    manager.SetWeightsManager(std::make_shared<WeightsManager>());
    absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
    ASSERT_OK(manager.RegisterExternalConstantTensors(weights->id, shared_info_,
                                                      ext));
    EXPECT_THAT(graph.FindInputs(prefill->id), SizeIs(5));
    ASSERT_TRUE(weights_map_.at(7).weights_sum_i_global_tensor_id.has_value());
    EXPECT_EQ(*weights_map_.at(7).weights_sum_i_global_tensor_id, cold_sum_id);
    EXPECT_THAT(ReadParam<int32_t>(cold_sum_id), ElementsAre(0, 8, -16, -8));
  }
}

TEST_F(BlockwiseV2Int2WeightsTest, RowsNotAlignedToBytesSumUnpackedWeights) {
  // The rows of `[O = 4, I = 6]` weights cover 1.5 bytes each, so they are
  // unpacked before they are summed. The rows hold six times 1, six times -2,
  // six times -1 and {0, 1, -2, -1, 1, 1}.
  int8_t weights[6] = {0x55,
                       static_cast<int8_t>(0xA5),
                       static_cast<int8_t>(0xAA),
                       static_cast<int8_t>(0xFF),
                       0x4F,
                       0x5E};
  IntArrayGuard weights_dims{4, 6};
  IntArrayGuard block_shape{1, 6};
  TfLiteBlockwiseQuantizationV2 quant = {
      .scale = 1, .zero_point = 2, .block_shape = block_shape.array};
  TfLiteTensor tensors[3] = {
      MakeConstTensor(kTfLiteInt2, weights_dims.array, weights,
                      sizeof(weights)),
      tensors_[1],
      tensors_[2],
  };
  tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};
  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 3;

  GraphFloat32 graph;
  Value* weights_value = graph.NewValue();
  weights_value->tensor.shape = BHWC(4, 1, 1, 6);
  weights_value->tensor.type = DataType::kInt8;
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kFullyConnectedInt2);
  Value* input = graph.NewValue();
  input->tensor.shape = BHWC(1, 1, 64, 6);
  input->tensor.type = DataType::kFloat32;
  Value* output = graph.NewValue();
  output->tensor.shape = BHWC(1, 1, 64, 4);
  output->tensor.type = DataType::kFloat32;
  graph.AddConsumer(node->id, input->id);
  graph.AddConsumer(node->id, weights_value->id);
  graph.SetProducer(node->id, output->id);

  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };
  SharedMemoryManager manager(
      gpu_info_, create_info_, std::make_unique<GraphFloat32Adapter>(graph),
      create_fn, &context, weights_map_, params_map_,
      /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr, /*madvise_original_tensors=*/false);
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> ext;
  ASSERT_OK(manager.RegisterExternalConstantTensors(weights_value->id,
                                                    shared_info_, ext));

  ASSERT_THAT(graph.FindInputs(node->id), SizeIs(5));
  const SharedConstTensor& entry = weights_map_.at(7);
  ASSERT_TRUE(entry.weights_sum_i_global_tensor_id.has_value());
  EXPECT_THAT(ReadParam<int32_t>(*entry.weights_sum_i_global_tensor_id),
              ElementsAre(6, -12, -6, 0));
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

// A model with int8 FullyConnected weights of shape [output_channels,
// input_channels] that are quantized with `scales`: one scale for each output
// channel, or a single scale for all of them.
class AffineInt8WeightsModel {
 public:
  AffineInt8WeightsModel(const std::vector<float>& scales, int input_channels)
      : AffineInt8WeightsModel(scales, scales.size(), input_channels) {}
  AffineInt8WeightsModel(const std::vector<float>& scales, int output_channels,
                         int input_channels)
      : weights_data_(output_channels * input_channels, 1),
        dims_{output_channels, input_channels} {
    quantization_.scale = TfLiteFloatArrayCreate(scales.size());
    absl::c_copy(scales, &quantization_.scale->data[0]);
    quantization_.zero_point = TfLiteIntArrayCreate(scales.size());
    std::fill_n(quantization_.zero_point->data, scales.size(), 0);
    quantization_.quantized_dimension = 0;
    tensor_ = MakeConstTensor(kTfLiteInt8, dims_.array, weights_data_.data(),
                              weights_data_.size());
    tensor_.quantization = {kTfLiteAffineQuantization, &quantization_};
    context_.tensors = &tensor_;
    context_.tensors_size = 1;
  }
  AffineInt8WeightsModel(const AffineInt8WeightsModel&) = delete;
  AffineInt8WeightsModel& operator=(const AffineInt8WeightsModel&) = delete;
  ~AffineInt8WeightsModel() {
    TfLiteFloatArrayFree(quantization_.scale);
    TfLiteIntArrayFree(quantization_.zero_point);
  }

  TfLiteContext* context() { return &context_; }

 private:
  std::vector<int8_t> weights_data_;
  IntArrayGuard dims_;
  TfLiteAffineQuantization quantization_ = {};
  TfLiteTensor tensor_ = {};
  TfLiteContext context_ = {};
};

// Returns a GpuInfo of an OpenCL device that flushes FLOAT16 denormals to zero
// (the default of GpuInfo), and can allocate the tensors of the tests.
GpuInfo MakeOpenClGpuInfo() {
  GpuInfo gpu_info = MakeDefaultGpuInfo();
  gpu_info.opencl_info.buffer_max_size = 1024 * 1024;
  gpu_info.opencl_info.max_allocation_size = 1024 * 1024;
  return gpu_info;
}

// Returns the first `count` values of a FLOAT16 tensor.
std::vector<float> ReadFp16Values(const GpuSpatialTensor& tensor, int count) {
  const std::vector<uint8_t> data = CopyTensorData(tensor);
  std::vector<float> values(count);
  for (int i = 0; i < count; ++i) {
    half value;
    std::memcpy(&value, data.data() + i * sizeof(half), sizeof(half));
    values[i] = static_cast<float>(value);
  }
  return values;
}

float RoundToFp16(float value) { return static_cast<float>(half(value)); }

// Builds a graph with an int8 FullyConnected op with 4 input and 4 output
// channels.
BatchedFcGraph BuildAffineFcGraph() {
  BatchedFcGraph fc_graph =
      BuildBatchedFcGraph(OHWI(4, 1, 1, 4), OperationType::kFullyConnectedInt8);
  fc_graph.fc_node->operation.attributes = FullyConnectedInt8Attributes{};
  return fc_graph;
}

// Returns the multipliers of the MUL op that follows `fc_node` and produces
// `output`, which `fc_node` produced before. Returns an empty vector if
// `fc_node` still produces `output`.
std::vector<float> GetOutputMultipliers(const GraphFloat32& graph,
                                        const Node& fc_node,
                                        const Value& output) {
  const Node* producer = graph.FindProducer(output.id);
  if (producer == &fc_node) {
    return {};
  }
  if (producer == nullptr ||
      producer->operation.type != ToString(OperationType::kMul) ||
      graph.FindInputs(producer->id) != graph.FindOutputs(fc_node.id)) {
    ADD_FAILURE() << "The output is not produced by a MUL op after the op.";
    return {};
  }
  const auto* attributes =
      std::any_cast<ElementwiseAttributes>(&producer->operation.attributes);
  const auto* multipliers =
      attributes == nullptr
          ? nullptr
          : std::get_if<Tensor<Linear, DataType::kFloat32>>(&attributes->param);
  if (multipliers == nullptr) {
    ADD_FAILURE() << "The MUL op has no multiplier for each channel.";
    return {};
  }
  return multipliers->data;
}

// Registers the weights of `model` for the ops of `fc_graph` that consume them
// and returns the values of their scales. `scale_input_index` is the index of
// the scales in the inputs of the FullyConnected op of `fc_graph`. Sets
// `has_normalized_weight_scales`, if not null, to what the manager reports for
// `fc_graph`.
absl::StatusOr<std::vector<float>> RegisterWeightsAndReadScales(
    const GpuInfo& gpu_info, AffineInt8WeightsModel& model,
    BatchedFcGraph& fc_graph, int scale_input_index,
    ValueIdToSharedTensorMap& weights_map, ValueIdToSharedTensorMap& params_map,
    bool* has_normalized_weight_scales = nullptr) {
  auto create_fn = [](TensorDescriptor& td, size_t,
                      ::litert::ml_drift::ReleaseDataCallback,
                      std::unique_ptr<GpuSpatialTensor>& out) {
    out = std::make_unique<FakeGpuSpatialTensor>(td);
    return absl::OkStatus();
  };
  ::litert::ml_drift::SharedTfliteTensor shared_info;
  shared_info.tflite_tensor_id = 0;
  shared_info.global_id = 77;
  shared_info.oi_transposed = false;
  CreateGpuModelInfo create_info = MakeCreateInfo();
  create_info.precision = CalculationsPrecision::kF16;

  SharedMemoryManager manager(
      gpu_info, create_info,
      std::make_unique<GraphFloat32Adapter>(fc_graph.graph), create_fn,
      model.context(), weights_map, params_map,
      /*has_prepacked_tflite_tensors=*/false,
      /*serialization_cache=*/nullptr, /*madvise_original_tensors=*/false);
  absl::flat_hash_map<ValueId, SharedMemoryManager::GlobalId> external_tensors;
  const absl::Status status = manager.RegisterExternalConstantTensors(
      fc_graph.weights->id, shared_info, external_tensors);
  if (!status.ok()) {
    return status;
  }
  if (has_normalized_weight_scales != nullptr) {
    *has_normalized_weight_scales = manager.HasNormalizedWeightScales();
  }

  const std::vector<Value*> fc_inputs =
      fc_graph.graph.FindInputs(fc_graph.fc_node->id);
  if (scale_input_index >= fc_inputs.size()) {
    return absl::InternalError("The op has too few inputs.");
  }
  const uint32_t scale_global_id =
      external_tensors.at(fc_inputs[scale_input_index]->id).value;
  const GpuSpatialTensor& scales = *params_map.at(scale_global_id).weights;
  return ReadFp16Values(scales, scales.GetDescriptor().GetBHWCShape().c);
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesAreNormalizedWithOutputMultipliers) {
  // The first two scales are denormal in FLOAT16: 2^-17 <= 1e-5 < 2^-16 and
  // 2^-15 <= 5e-5 < 2^-14.
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;

  // The first signature creates the scales, the second one reuses them.
  for (int signature = 0; signature < 2; ++signature) {
    SCOPED_TRACE(signature);
    BatchedFcGraph fc_graph = BuildAffineFcGraph();
    bool has_normalized_weight_scales = false;
    const absl::StatusOr<std::vector<float>> scales =
        RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                     /*scale_input_index=*/2, weights_map,
                                     params_map, &has_normalized_weight_scales);

    ASSERT_OK(scales);
    EXPECT_THAT(*scales,
                testing::ElementsAre(RoundToFp16(8.0e-5f), RoundToFp16(1.0e-4f),
                                     RoundToFp16(1.0e-3f), 0.5f));
    EXPECT_THAT(GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node,
                                     *fc_graph.output),
                testing::ElementsAre(0.125f, 0.5f, 1.0f, 1.0f));
    EXPECT_TRUE(has_normalized_weight_scales);
  }
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesMultiplyOutputsOfAllConsumers) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();
  // A second op of the graph consumes the same weights.
  Node* second_fc_node = fc_graph.graph.NewNode();
  second_fc_node->operation.type = ToString(OperationType::kFullyConnectedInt8);
  second_fc_node->operation.attributes = FullyConnectedInt8Attributes{};
  Value* second_input = fc_graph.graph.NewValue();
  second_input->tensor.shape = fc_graph.input->tensor.shape;
  second_input->tensor.type = DataType::kFloat32;
  Value* second_output = fc_graph.graph.NewValue();
  second_output->tensor.shape = fc_graph.output->tensor.shape;
  second_output->tensor.type = DataType::kFloat32;
  fc_graph.graph.AddConsumer(second_fc_node->id, second_input->id);
  fc_graph.graph.AddConsumer(second_fc_node->id, fc_graph.weights->id);
  fc_graph.graph.SetProducer(second_fc_node->id, second_output->id);

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map);

  ASSERT_OK(scales);
  EXPECT_THAT(*scales,
              testing::ElementsAre(RoundToFp16(8.0e-5f), RoundToFp16(1.0e-4f),
                                   RoundToFp16(1.0e-3f), 0.5f));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::ElementsAre(0.125f, 0.5f, 1.0f, 1.0f));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *second_fc_node, *second_output),
      testing::ElementsAre(0.125f, 0.5f, 1.0f, 1.0f));
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScaleOfAllChannelsIsNormalized) {
  // All 4 output channels share a single scale, which is denormal in FLOAT16.
  AffineInt8WeightsModel model({1.0e-5f}, /*output_channels=*/4,
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map);

  // The MUL op still has a multiplier for each output channel.
  ASSERT_OK(scales);
  EXPECT_THAT(*scales, testing::ElementsAre(RoundToFp16(8.0e-5f)));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::ElementsAre(0.125f, 0.125f, 0.125f, 0.125f));
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesAreRewrittenForOpWithBias) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();
  Value* bias = fc_graph.graph.NewValue();
  bias->tensor.shape = BHWC(1, 1, 1, 4);
  bias->tensor.type = DataType::kFloat32;
  fc_graph.graph.AddConsumer(fc_graph.fc_node->id, bias->id);
  bool has_normalized_weight_scales = true;

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                   /*scale_input_index=*/3, weights_map,
                                   params_map, &has_normalized_weight_scales);

  // The bias would be added before the MUL op, so the denormal scales are the
  // smallest normal FLOAT16 value instead.
  ASSERT_OK(scales);
  EXPECT_THAT(*scales, testing::ElementsAre(RoundToFp16(6.1035e-5f),
                                            RoundToFp16(6.1035e-5f),
                                            RoundToFp16(1.0e-3f), 0.5f));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::IsEmpty());
  EXPECT_FALSE(has_normalized_weight_scales);
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesAreRewrittenForOpWithConstantBias) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();
  // The bias is a constant in the attributes of the op.
  FullyConnectedInt8Attributes attributes;
  attributes.bias.shape = Linear(4);
  attributes.bias.data = {1.0f, 2.0f, 3.0f, 4.0f};
  fc_graph.fc_node->operation.attributes = attributes;

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map);

  ASSERT_OK(scales);
  EXPECT_THAT(*scales, testing::ElementsAre(RoundToFp16(6.1035e-5f),
                                            RoundToFp16(6.1035e-5f),
                                            RoundToFp16(1.0e-3f), 0.5f));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::IsEmpty());
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesAreRewrittenForOtherApis) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();
  // Only OpenCL normalizes the scales.
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kVulkan;
  gpu_info.vulkan_info.max_storage_buffer_range = 1024 * 1024;
  bool has_normalized_weight_scales = true;

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(gpu_info, model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map, &has_normalized_weight_scales);

  // The denormal scales are the smallest normal FLOAT16 value instead.
  ASSERT_OK(scales);
  EXPECT_THAT(*scales, testing::ElementsAre(RoundToFp16(6.1035e-5f),
                                            RoundToFp16(6.1035e-5f),
                                            RoundToFp16(1.0e-3f), 0.5f));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::IsEmpty());
  EXPECT_FALSE(has_normalized_weight_scales);
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesAreRewrittenForOtherConsumers) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  // The op that consumes the weights is not a quantized FullyConnected op.
  BatchedFcGraph fc_graph =
      BuildBatchedFcGraph(OHWI(4, 1, 1, 4), OperationType::kBatchedMatmul);

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map);

  // The denormal scales are the smallest normal FLOAT16 value instead.
  ASSERT_OK(scales);
  EXPECT_THAT(*scales, testing::ElementsAre(RoundToFp16(6.1035e-5f),
                                            RoundToFp16(6.1035e-5f),
                                            RoundToFp16(1.0e-3f), 0.5f));
}

TEST(SharedMemoryManagerHostTest,
     NormalizedScalesCannotBeSharedWithOtherConsumers) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();
  ASSERT_OK(RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                         /*scale_input_index=*/2, weights_map,
                                         params_map));

  // An op of a later signature whose output can't be multiplied can't use the
  // normalized scales.
  BatchedFcGraph other_graph =
      BuildBatchedFcGraph(OHWI(4, 1, 1, 4), OperationType::kBatchedMatmul);
  EXPECT_THAT(RegisterWeightsAndReadScales(
                  MakeOpenClGpuInfo(), model, other_graph,
                  /*scale_input_index=*/2, weights_map, params_map),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesAreKeptIfDenormalsAreSupported) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();
  GpuInfo gpu_info = MakeOpenClGpuInfo();
  gpu_info.opencl_info.is_fp16_ftz_hardware_forced = false;

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(gpu_info, model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map);

  ASSERT_OK(scales);
  EXPECT_THAT(*scales,
              testing::ElementsAre(RoundToFp16(1.0e-5f), RoundToFp16(5.0e-5f),
                                   RoundToFp16(1.0e-3f), 0.5f));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::IsEmpty());
}

TEST(SharedMemoryManagerHostTest, AffineDenormalFp16ScalesSkipNonFiniteValues) {
  AffineInt8WeightsModel model(
      {1.0e-5f, std::numeric_limits<float>::quiet_NaN(),
       std::numeric_limits<float>::infinity(), 0.5f},
      /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map);

  ASSERT_OK(scales);
  EXPECT_THAT(*scales, testing::ElementsAre(
                           RoundToFp16(8.0e-5f), testing::IsNan(),
                           std::numeric_limits<float>::infinity(), 0.5f));
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::ElementsAre(0.125f, 1.0f, 1.0f, 1.0f));
}

TEST(SharedMemoryManagerHostTest,
     AffineDenormalFp16ScalesPreserveDownstreamConsumers) {
  AffineInt8WeightsModel model({1.0e-5f, 5.0e-5f, 1.0e-3f, 0.5f},
                               /*input_channels=*/4);
  ValueIdToSharedTensorMap weights_map;
  ValueIdToSharedTensorMap params_map;
  BatchedFcGraph fc_graph = BuildAffineFcGraph();

  // Add a downstream consumer after the FullyConnected output.
  Node* downstream_node = fc_graph.graph.NewNode();
  downstream_node->operation.type = ToString(OperationType::kRelu);
  Value* final_output = fc_graph.graph.NewValue();
  final_output->tensor.shape = fc_graph.output->tensor.shape;
  final_output->tensor.type = DataType::kFloat32;
  fc_graph.graph.AddConsumer(downstream_node->id, fc_graph.output->id);
  fc_graph.graph.SetProducer(downstream_node->id, final_output->id);

  const absl::StatusOr<std::vector<float>> scales =
      RegisterWeightsAndReadScales(MakeOpenClGpuInfo(), model, fc_graph,
                                   /*scale_input_index=*/2, weights_map,
                                   params_map);

  ASSERT_OK(scales);
  EXPECT_THAT(
      GetOutputMultipliers(fc_graph.graph, *fc_graph.fc_node, *fc_graph.output),
      testing::ElementsAre(0.125f, 0.5f, 1.0f, 1.0f));
  Node* mul_node = fc_graph.graph.FindProducer(fc_graph.output->id);
  ASSERT_NE(mul_node, nullptr);
  EXPECT_THAT(fc_graph.graph.FindConsumers(fc_graph.output->id),
              testing::ElementsAre(downstream_node));
  EXPECT_THAT(
      fc_graph.graph.nodes(),
      testing::ElementsAre(fc_graph.fc_node, mul_node, downstream_node));
}

}  // namespace
}  // namespace ml_drift
