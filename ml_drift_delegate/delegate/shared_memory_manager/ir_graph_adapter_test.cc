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

#include "ml_drift_delegate/delegate/shared_memory_manager/ir_graph_adapter.h"

#include <any>
#include <cstdint>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "tflite/core/c/common.h"

namespace ml_drift {
namespace {

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

// Host-runnable unit test for IrModelAdapter: exercises each of the nine
// GraphAdapter methods against a hand-built ir::IrModel. No GPU /
// cl::Environment is required, so this runs directly on the host. The on-device
// SMM-drives-adapter path is covered separately by the single IR integration
// test in shared_memory_manager_cl_test.cc.

// Builds a minimal graph: an op named "fully_connected" that consumes `weights`
// (BHWC(1,1,1,10), FLOAT32) and produces `output`.
struct TestGraph {
  ir::IrModel model;
  uint32_t op_id = 0;
  uint32_t weights_id = 0;
  uint32_t output_id = 0;

  TestGraph() {
    ir::IrOp* op = model.add_op();
    op->name = "fully_connected";
    op_id = static_cast<uint32_t>(op->id);

    ir::IrTensor* weights = model.add_tensor(TensorDescriptor{});
    weights->desc.SetBHWCShape(BHWC(1, 1, 1, 10));
    weights->desc.SetDataType(DataType::kFloat32);
    weights_id = static_cast<uint32_t>(weights->id);

    ir::IrTensor* output = model.add_tensor(TensorDescriptor{});
    output_id = static_cast<uint32_t>(output->id);

    // IrModel takes (tensor_id, op_id).
    model.AddConsumer(weights_id, op_id);
    model.SetProducer(output_id, op_id);
  }
};

TEST(IrModelAdapterTest, GetValueShape) {
  TestGraph g;
  IrModelAdapter adapter(g.model);
  EXPECT_EQ(adapter.GetValueShape(g.weights_id), BHWC(1, 1, 1, 10));
}

TEST(IrModelAdapterTest, GetOpInputCount) {
  TestGraph g;
  IrModelAdapter adapter(g.model);
  EXPECT_EQ(adapter.GetOpInputCount(g.op_id), 1);
}

TEST(IrModelAdapterTest, GetOpAttributes) {
  TestGraph g;
  IrModelAdapter adapter(g.model);
  EXPECT_FALSE(adapter.GetOpAttributes(g.op_id).has_value());

  g.model.ops()[g.op_id]->attr = 7;
  const int* attributes = std::any_cast<int>(&adapter.GetOpAttributes(g.op_id));
  ASSERT_NE(attributes, nullptr);
  EXPECT_EQ(*attributes, 7);
}

TEST(IrModelAdapterTest, MultiplyOpOutputChannelsLeavesGraphUnchanged) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  // Not supported for ir::IrModel.
  EXPECT_FALSE(adapter.MultiplyOpOutputChannels(g.op_id, {0.5f, 1.0f}));

  EXPECT_EQ(g.model.ops().size(), 1);
  EXPECT_THAT(g.model.op(g.op_id)->outputs, ElementsAre(g.output_id));
}

TEST(IrModelAdapterTest, SetValueTypeChangesTypeAndPreservesShape) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  adapter.SetValueType(g.weights_id, DataType::kFloat16);

  EXPECT_EQ(g.model.tensor(g.weights_id)->desc.GetDataType(),
            DataType::kFloat16);
  // Shape is untouched.
  EXPECT_EQ(g.model.tensor(g.weights_id)->desc.GetBHWCShape(),
            BHWC(1, 1, 1, 10));
}

TEST(IrModelAdapterTest, SetValueShapeAndTypeMutatesInPlaceWithStableId) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  // Capture the underlying object + id before mutating.
  const ir::IrTensor* before = g.model.tensor(g.weights_id);
  const ir::IrTensorId id_before = before->id;

  adapter.SetValueShapeAndType(g.weights_id, BHWC(1, 1, 25, 8),
                               DataType::kFloat16);

  const ir::IrTensor* after = g.model.tensor(g.weights_id);
  // Same object, same id: the descriptor was mutated in place (not replaced).
  EXPECT_EQ(after, before);
  EXPECT_EQ(after->id, id_before);
  EXPECT_EQ(after->desc.GetBHWCShape(), BHWC(1, 1, 25, 8));
  EXPECT_EQ(after->desc.GetDataType(), DataType::kFloat16);
  // The consumer wiring still references the same stable id.
  EXPECT_THAT(adapter.FindConsumerOps(g.weights_id), ElementsAre(g.op_id));
}

TEST(IrModelAdapterTest, FindConsumerOps) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  EXPECT_THAT(adapter.FindConsumerOps(g.weights_id), ElementsAre(g.op_id));
  // `output` is produced (not consumed) by the op, so it has no consumers.
  EXPECT_THAT(adapter.FindConsumerOps(g.output_id), IsEmpty());
}

TEST(IrModelAdapterTest, GetOpTypeName) {
  TestGraph g;
  IrModelAdapter adapter(g.model);
  EXPECT_EQ(adapter.GetOpTypeName(g.op_id), "fully_connected");
}

TEST(IrModelAdapterTest, OpHasInputs) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  EXPECT_TRUE(adapter.OpHasInputs(g.op_id));

  // A freshly added op has no inputs.
  ir::IrOp* lonely = g.model.add_op();
  EXPECT_FALSE(adapter.OpHasInputs(static_cast<uint32_t>(lonely->id)));
}

TEST(IrModelAdapterTest, GetOpFirstInputShapeAndType) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  EXPECT_EQ(adapter.GetOpFirstInputShape(g.op_id), BHWC(1, 1, 1, 10));
  EXPECT_EQ(adapter.GetOpFirstInputType(g.op_id), DataType::kFloat32);
}

TEST(IrModelAdapterTest, AddConstantInputWiresNewValueToConsumerOp) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  const uint32_t new_id = adapter.AddConstantInput(
      /*global_tensor_id=*/123, BHWC(1, 1, 1, 4), DataType::kFloat16, g.op_id);

  // A distinct new value was created with the requested shape/type.
  EXPECT_NE(new_id, g.weights_id);
  EXPECT_NE(new_id, g.output_id);
  ASSERT_NE(g.model.tensor(new_id), nullptr);
  EXPECT_EQ(g.model.tensor(new_id)->desc.GetBHWCShape(), BHWC(1, 1, 1, 4));
  EXPECT_EQ(g.model.tensor(new_id)->desc.GetDataType(), DataType::kFloat16);

  // The global tensor id is recorded as a shared buffer source.
  EXPECT_TRUE(g.model.tensor(new_id)->buffer_source.is_shared);
  EXPECT_EQ(g.model.tensor(new_id)->buffer_source.global_id, 123);

  // It is wired as an input of the consumer op...
  EXPECT_THAT(g.model.op(g.op_id)->inputs,
              Contains(static_cast<ir::IrTensorId>(new_id)));
  // ...and the reverse lookup resolves back to that op.
  EXPECT_THAT(adapter.FindConsumerOps(new_id), ElementsAre(g.op_id));
}

TEST(IrModelAdapterTest, ResolveSharedTensorType) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  // Default FLOAT32 with FLOAT32 graph tensor and FLOAT32 input -> FLOAT32.
  EXPECT_EQ(adapter.ResolveSharedTensorType(g.weights_id, DataType::kFloat32),
            DataType::kFloat32);

  // Default FLOAT16 with FLOAT32 graph tensor -> FLOAT16.
  EXPECT_EQ(adapter.ResolveSharedTensorType(g.weights_id, DataType::kFloat16),
            DataType::kFloat16);

  // Non-float graph tensor preserves its native type.
  adapter.SetValueType(g.weights_id, DataType::kInt32);
  EXPECT_EQ(adapter.ResolveSharedTensorType(g.weights_id, DataType::kFloat32),
            DataType::kInt32);
  EXPECT_EQ(adapter.ResolveSharedTensorType(g.weights_id, DataType::kFloat16),
            DataType::kInt32);

  adapter.SetValueType(g.weights_id, DataType::kInt8);
  EXPECT_EQ(adapter.ResolveSharedTensorType(g.weights_id, DataType::kFloat16),
            DataType::kInt8);

  adapter.SetValueType(g.weights_id, DataType::kUint8);
  EXPECT_EQ(adapter.ResolveSharedTensorType(g.weights_id, DataType::kFloat16),
            DataType::kUint8);
}

TEST(IrModelAdapterTest, UploadTensorData) {
  TestGraph g;
  IrModelAdapter adapter(g.model);

  // Upload int8 data.
  int8_t int8_val = -7;
  TfLiteTensor int8_tensor{};
  int8_tensor.type = kTfLiteInt8;
  int8_tensor.data.int8 = &int8_val;
  TensorDescriptor int8_desc(DataType::kInt8, TensorStorageType::kBuffer,
                             Layout::kHWC);
  int8_desc.SetBHWCShape(BHWC(1, 1, 1, 1));
  adapter.UploadTensorData(int8_tensor, nullptr, int8_desc);
  EXPECT_EQ(reinterpret_cast<const int8_t*>(int8_desc.GetData().data())[0], -7);

  // Upload uint8 data.
  uint8_t uint8_val = 200;
  TfLiteTensor uint8_tensor{};
  uint8_tensor.type = kTfLiteUInt8;
  uint8_tensor.data.uint8 = &uint8_val;
  TensorDescriptor uint8_desc(DataType::kUint8, TensorStorageType::kBuffer,
                              Layout::kHWC);
  uint8_desc.SetBHWCShape(BHWC(1, 1, 1, 1));
  adapter.UploadTensorData(uint8_tensor, nullptr, uint8_desc);
  EXPECT_EQ(reinterpret_cast<const uint8_t*>(uint8_desc.GetData().data())[0],
            200);

  // Upload int32 data.
  int32_t int_val = 42;
  TfLiteTensor int_tensor{};
  int_tensor.type = kTfLiteInt32;
  int_tensor.data.i32 = &int_val;
  TensorDescriptor int_desc(DataType::kInt32, TensorStorageType::kBuffer,
                            Layout::kHWC);
  int_desc.SetBHWCShape(BHWC(1, 1, 1, 1));
  adapter.UploadTensorData(int_tensor, nullptr, int_desc);
  EXPECT_EQ(reinterpret_cast<const int32_t*>(int_desc.GetData().data())[0], 42);

  // Upload float32 data.
  float float_val = 3.14f;
  TfLiteTensor float_tensor{};
  float_tensor.type = kTfLiteFloat32;
  float_tensor.data.f = &float_val;
  TensorDescriptor float_desc(DataType::kFloat32, TensorStorageType::kBuffer,
                              Layout::kHWC);
  float_desc.SetBHWCShape(BHWC(1, 1, 1, 1));
  adapter.UploadTensorData(float_tensor, &float_val, float_desc);
  EXPECT_FLOAT_EQ(
      reinterpret_cast<const float*>(float_desc.GetData().data())[0], 3.14f);
}

}  // namespace
}  // namespace ml_drift
