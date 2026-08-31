// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/tflite/object_reader.h"


#include <any>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "ml_drift_delegate/tflite/stub_tflite_context.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/common.h"
#include "tflite/testing/matchers.h"
#include "tflite/util.h"

using ::testing::Not;
using ::testing::tflite::SimpleConstTensor;

namespace litert::ml_drift {

template <typename Sink>
void AbslStringify(Sink& sink,
                   const ObjectReader::ConstantInputSharingInfo& i) {
  if (i.IsShared()) {
    std::string external_repr = i.HasExternalBufferId()
                                    ? absl::StrCat(i.external_buffer_id)
                                    : std::string("none");
    absl::Format(&sink, "{Shared buffer: %zu, external: %s}", i.buffer_id,
                 external_repr.c_str());
  } else {
    absl::Format(&sink, "{Not shared}");
  }
}

namespace {

MATCHER(IsShared, (negation ? "isn't shared" : "is shared")) {
  return arg.IsShared();
}

TEST(IsSharedMatcherTest, Works) {
  EXPECT_THAT(ObjectReader::ConstantInputSharingInfo::BuildNotShared(),
              Not(IsShared()));
  EXPECT_THAT(ObjectReader::ConstantInputSharingInfo{.buffer_id = 0},
              IsShared());
  EXPECT_THAT(ObjectReader::ConstantInputSharingInfo{.external_buffer_id = 0},
              IsShared());
}

TEST(ObjectBuilderBasicTest, Construction) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAdd, /*op_version=*/3, /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;

  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*tensor_to_external_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
}

class ObjectBuilderSharingTest : public testing::Test {
 public:
  enum { kPrivateTensorIdx = 1, kSharedTensorIdx = 2, kInvalidTensorIdx = 100 };
  enum { kPrivateInputPos = 0, kSharedInputPos = 1, kInvalidInputPos = 101 };
  enum { kGlobalBufferId = 4 };

 protected:
  std::unique_ptr<StubTfLiteContext> context_ =
      std::make_unique<StubTfLiteContext>(
          kTfLiteBuiltinAdd, /*op_version=*/3,
          /*num_inputs=*/2,
          /*shape=*/std::vector<int>({1, 1, 1, 1}));
  ::ml_drift::GraphFloat32 graph_;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value_;
  TensorIndexToBufferIdMap tensor_to_buffer_id_map_ = {
      {kSharedTensorIdx, kGlobalBufferId}};
  SharedConstTensorsMap shared_tensor_map_;
  ObjectReader reader_ = ObjectReader(
      &graph_, context_.get(), context_->node(), &tensor_to_value_,
      /*quant_conversion_map=*/nullptr, &tensor_to_buffer_id_map_,
      /*tensor_to_external_buffer_id_map=*/nullptr, &shared_tensor_map_);
};

TEST_F(ObjectBuilderSharingTest,
       SharingEnabledWhenBuiltWithBufferMapAndSharedTensorsMap) {
  EXPECT_TRUE(reader_.SharingEnabled());
  reader_.AllowSharingInput(kSharedInputPos);
  EXPECT_THAT(ObjectReader::ConstantInputSharingInfo::BuildNotShared(),
              Not(IsShared()));
}

TEST_F(ObjectBuilderSharingTest, SharingDisabledIfSharedTensorsMapIsNull) {
  reader_ =
      ObjectReader(&graph_, context_.get(), context_->node(), &tensor_to_value_,
                   /*quant_conversion_map=*/nullptr, &tensor_to_buffer_id_map_,
                   /*tensor_to_external_buffer_id_map=*/nullptr,
                   /*shared_tensor_map=*/nullptr);
  EXPECT_FALSE(reader_.SharingEnabled());
}

TEST_F(ObjectBuilderSharingTest, SharingDisabledIfBufferMapIsNull) {
  reader_ = ObjectReader(
      &graph_, context_.get(), context_->node(), &tensor_to_value_,
      /*quant_conversion_map=*/nullptr,
      /*tensor_to_buffer_id_map=*/nullptr,
      /*tensor_to_external_buffer_id_map=*/nullptr, &shared_tensor_map_);
  EXPECT_FALSE(reader_.SharingEnabled());
}

TEST_F(ObjectBuilderSharingTest, SharingDisabledByTensorIndexReturnsNotShared) {
  reader_ =
      ObjectReader(&graph_, context_.get(), context_->node(), &tensor_to_value_,
                   /*quant_conversion_map=*/nullptr,
                   /*tensor_to_buffer_id_map=*/nullptr,
                   /*tensor_to_external_buffer_id_map=*/nullptr,
                   /*shared_tensor_map=*/nullptr);
  reader_.AllowSharingInput(kSharedInputPos);
  EXPECT_THAT(reader_.GetSharingInfoByTensorIndex(kSharedTensorIdx),
              Not(IsShared()));
}

TEST_F(ObjectBuilderSharingTest, SharedTensorByTensorIndexReturnsShared) {
  reader_.AllowSharingInput(kSharedInputPos);
  EXPECT_THAT(reader_.GetSharingInfoByTensorIndex(kSharedTensorIdx),
              IsShared());
}

TEST_F(ObjectBuilderSharingTest,
       NotAllowedSharedTensorByTensorIndexReturnsNotShared) {
  // kSharedTensor has not been explicitely marked shared.
  EXPECT_THAT(reader_.GetSharingInfoByTensorIndex(kSharedTensorIdx),
              Not(IsShared()));
}

TEST_F(ObjectBuilderSharingTest,
       AllowedPrivateTensorByTensorIndexReturnsNotShared) {
  reader_.AllowSharingInput(kPrivateInputPos);
  EXPECT_THAT(reader_.GetSharingInfoByTensorIndex(kPrivateTensorIdx),
              Not(IsShared()));
}

TEST_F(ObjectBuilderSharingTest, SharingDisabledByInputPosReturnsNotShared) {
  reader_ =
      ObjectReader(&graph_, context_.get(), context_->node(), &tensor_to_value_,
                   /*quant_conversion_map=*/nullptr,
                   /*tensor_to_buffer_id_map=*/nullptr,
                   /*tensor_to_external_buffer_id_map=*/nullptr,
                   /*shared_tensor_map=*/nullptr);
  reader_.AllowSharingInput(kSharedInputPos);
  EXPECT_THAT(reader_.GetSharingInfoByNodeInputIndex(kSharedInputPos),
              Not(IsShared()));
}

TEST_F(ObjectBuilderSharingTest, SharedTensorByInputPosReturnsShared) {
  reader_.AllowSharingInput(kSharedInputPos);
  EXPECT_THAT(reader_.GetSharingInfoByNodeInputIndex(kSharedInputPos),
              IsShared());
}

TEST_F(ObjectBuilderSharingTest,
       NotAllowedSharedTensorByInputPosReturnsNotShared) {
  // kSharedTensor has not been explicitely marked shared.
  EXPECT_THAT(reader_.GetSharingInfoByNodeInputIndex(kSharedInputPos),
              Not(IsShared()));
}

TEST_F(ObjectBuilderSharingTest,
       AllowedPrivateTensorByInputPosReturnsNotShared) {
  reader_.AllowSharingInput(kPrivateInputPos);
  EXPECT_THAT(reader_.GetSharingInfoByNodeInputIndex(kPrivateInputPos),
              Not(IsShared()));
}

TEST_F(ObjectBuilderSharingTest, SetSharedTensorWorks) {
  reader_.AllowSharingInput(kSharedInputPos);
  constexpr ::ml_drift::ValueId kFakeGraphNodeId = 5;
  reader_.SetSharedTensor(kFakeGraphNodeId, kGlobalBufferId, kSharedTensorIdx,
                          /*dequant_forced=*/false, /*layout=*/std::nullopt);
  ASSERT_EQ(shared_tensor_map_.size(), 1);
  ASSERT_TRUE(shared_tensor_map_.contains(kFakeGraphNodeId));

  const SharedTfliteTensor kExpected{.tflite_tensor_id = kSharedTensorIdx,
                                     .global_id = kGlobalBufferId,
                                     .dequant_forced = false};
  EXPECT_EQ(shared_tensor_map_.at(kFakeGraphNodeId), kExpected);
}

TEST_F(ObjectBuilderSharingTest, SetSharedTensorPreservesOiTransposedFalse) {
  reader_.AllowSharingInput(kSharedInputPos);
  constexpr ::ml_drift::ValueId kFakeGraphNodeId = 6;
  reader_.SetSharedTensor(kFakeGraphNodeId, kGlobalBufferId, kSharedTensorIdx,
                          /*dequant_forced=*/false, /*layout=*/std::nullopt,
                          /*oi_transposed=*/false);
  ASSERT_EQ(shared_tensor_map_.size(), 1);
  ASSERT_TRUE(shared_tensor_map_.contains(kFakeGraphNodeId));

  const SharedTfliteTensor kExpected{.tflite_tensor_id = kSharedTensorIdx,
                                     .global_id = kGlobalBufferId,
                                     .dequant_forced = false,
                                     .oi_transposed = false};
  EXPECT_EQ(shared_tensor_map_.at(kFakeGraphNodeId), kExpected);
  EXPECT_FALSE(shared_tensor_map_.at(kFakeGraphNodeId).oi_transposed);
}

// Tests for AddConstInput(). The layout requested by the caller must reach both
// the Value and the constant data held by the CONSTANT node's attributes:
// ml-drift's ReserveGraphTensors() cross-checks the two shapes and rejects the
// model if they disagree.
class AddConstInputTest : public testing::Test {
 public:
  // StubTfLiteContext wires tensors {1, 2} as the inputs of the node under
  // test.
  enum { kConstTensorIdx = 2, kConstInputPos = 1 };

 protected:
  // Turns the constant input into an INT32 tensor of shape `dims` holding
  // `data`.
  void SetUpConstInt32Tensor(const std::vector<int>& dims,
                             const std::vector<int32_t>& data) {
    context_->ChangeTensorShape(kConstTensorIdx, dims);
    TfLiteTensor* tensor = context_->tensor(kConstTensorIdx);
    tensor->type = kTfLiteInt32;
    tensor->allocation_type = kTfLiteMmapRo;
    ASSERT_EQ(tensor->bytes, data.size() * sizeof(int32_t));
    std::memcpy(tensor->data.raw, data.data(), tensor->bytes);
  }

  // Returns the constant tensor stored in the attributes of the CONSTANT node
  // producing `value`.
  const ::ml_drift::TensorInt32* GetConstAttrTensor(
      const ::ml_drift::Value* value) {
    ::ml_drift::Node* producer = graph_.FindProducer(value->id);
    if (producer == nullptr) return nullptr;
    const auto* attr = std::any_cast<::ml_drift::ConstTensorAttributes>(
        &producer->operation.attributes);
    if (attr == nullptr) return nullptr;
    return std::get_if<::ml_drift::TensorInt32>(&attr->tensor);
  }

  std::unique_ptr<StubTfLiteContext> context_ =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinMinimum,
                                          /*op_version=*/1,
                                          /*num_inputs=*/2,
                                          /*shape=*/std::vector<int>({1, 3}));
  ::ml_drift::GraphFloat32 graph_;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value_;
  ObjectReader reader_ = ObjectReader(
      &graph_, context_.get(), context_->node(), &tensor_to_value_,
      /*quant_conversion_map=*/nullptr, /*tensor_to_buffer_id_map=*/nullptr,
      /*tensor_to_external_buffer_id_map=*/nullptr,
      /*shared_tensor_map=*/nullptr);
};

TEST_F(AddConstInputTest, DefaultLayoutPutsFirstDimensionInBatch) {
  SetUpConstInt32Tensor(/*dims=*/{3}, /*data=*/{0, 7, 126});

  const ::ml_drift::Value* value =
      reader_.AddConstInput(kConstInputPos, /*layout=*/{});

  ASSERT_NE(value, nullptr);
  EXPECT_EQ(value->tensor.shape, ::ml_drift::BHWC(3, 1, 1, 1));
  const ::ml_drift::TensorInt32* t = GetConstAttrTensor(value);
  ASSERT_NE(t, nullptr);
  EXPECT_EQ(t->shape, value->tensor.shape);
  EXPECT_THAT(t->data, testing::ElementsAre(0, 7, 126));
}

TEST_F(AddConstInputTest, Layout1dScalarMovesLengthToChannelsInValueAndAttr) {
  SetUpConstInt32Tensor(/*dims=*/{3}, /*data=*/{0, 7, 126});

  SizedLayout layout;
  layout.layout_1d = ::ml_drift::Layout::SCALAR;
  const ::ml_drift::Value* value =
      reader_.AddConstInput(kConstInputPos, layout);

  ASSERT_NE(value, nullptr);
  EXPECT_EQ(value->tensor.shape, ::ml_drift::BHWC(1, 1, 1, 3));
  const ::ml_drift::TensorInt32* t = GetConstAttrTensor(value);
  ASSERT_NE(t, nullptr);
  // The attributes must carry the very same shape, and relabeling axes of
  // extent 1 must not reorder the data.
  EXPECT_EQ(t->shape, value->tensor.shape);
  EXPECT_THAT(t->data, testing::ElementsAre(0, 7, 126));
}

TEST_F(AddConstInputTest, Layout2dHwMovesDimensionsToWidthAndChannels) {
  SetUpConstInt32Tensor(/*dims=*/{2, 3}, /*data=*/{0, 1, 2, 3, 4, 5});

  SizedLayout layout;
  layout.layout_2d = ::ml_drift::Layout::HW;
  const ::ml_drift::Value* value =
      reader_.AddConstInput(kConstInputPos, layout);

  ASSERT_NE(value, nullptr);
  EXPECT_EQ(value->tensor.shape, ::ml_drift::BHWC(1, 1, 2, 3));
  const ::ml_drift::TensorInt32* t = GetConstAttrTensor(value);
  ASSERT_NE(t, nullptr);
  EXPECT_EQ(t->shape, value->tensor.shape);
  EXPECT_THAT(t->data, testing::ElementsAre(0, 1, 2, 3, 4, 5));
}

TEST(TfLiteTensorToTensorTest, Float2D) {
  float data[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  SimpleConstTensor tfl_tensor(TfLiteType::kTfLiteFloat32, {1, 5},
                               absl::MakeSpan(data));
  ::ml_drift::TensorFloat32 t;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes);
  EXPECT_EQ(t.shape, ::ml_drift::BHWC(1, 1, 1, 5));
}

TEST(TfLiteTensorToTensorTest, FloatScalar) {
  float data[1] = {1.0};
  SimpleConstTensor tfl_tensor(TfLiteType::kTfLiteFloat32, {},
                               absl::MakeSpan(data));
  ::ml_drift::TensorFloat32 t;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes);
  EXPECT_EQ(t.shape, ::ml_drift::BHWC(1, 1, 1, 1));
}

TEST(TfLiteTensorToTensorTest, Float162D) {
  ::ml_drift::half data[5] = {::ml_drift::half(1.0f), ::ml_drift::half(2.0f),
                              ::ml_drift::half(3.0f), ::ml_drift::half(4.0f),
                              ::ml_drift::half(5.0f)};
  TfLiteTensor tfl_tensor{};
  tfl_tensor.type = kTfLiteFloat16;
  tfl_tensor.dims = tflite::ConvertVectorToTfLiteIntArray({1, 5});
  tfl_tensor.data.raw_const = reinterpret_cast<const char*>(data);
  tfl_tensor.bytes = sizeof(data);
  tfl_tensor.allocation_type = kTfLiteMmapRo;

  ::ml_drift::TensorFloat16 t;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes);
  EXPECT_EQ(t.shape, ::ml_drift::BHWC(1, 1, 1, 5));
  EXPECT_EQ(t.data.size(), 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(static_cast<float>(t.data[i]), static_cast<float>(data[i]));
  }
  TfLiteIntArrayFree(tfl_tensor.dims);
}

TEST(TfLiteTensorToTensorTest, Float16Scalar) {
  ::ml_drift::half data[1] = {::ml_drift::half(1.0f)};
  TfLiteTensor tfl_tensor{};
  tfl_tensor.type = kTfLiteFloat16;
  tfl_tensor.dims = tflite::ConvertVectorToTfLiteIntArray({});
  tfl_tensor.data.raw_const = reinterpret_cast<const char*>(data);
  tfl_tensor.bytes = sizeof(data);
  tfl_tensor.allocation_type = kTfLiteMmapRo;

  ::ml_drift::TensorFloat16 t;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes);
  EXPECT_EQ(t.shape, ::ml_drift::BHWC(1, 1, 1, 1));
  EXPECT_EQ(t.data.size(), 1);
  EXPECT_EQ(static_cast<float>(t.data[0]), static_cast<float>(data[0]));
  TfLiteIntArrayFree(tfl_tensor.dims);
}

TEST(TfLiteTensorToTensorTest, Int8QuantizedPerTensor) {
  int8_t data[4] = {10, 20, 30, 40};
  TfLiteTensor tfl_tensor{};
  tfl_tensor.type = kTfLiteInt8;
  tfl_tensor.dims = tflite::ConvertVectorToTfLiteIntArray({1, 1, 1, 4});
  tfl_tensor.data.int8 = data;
  tfl_tensor.bytes = sizeof(data);
  tfl_tensor.allocation_type = kTfLiteArenaRw;

  tfl_tensor.quantization.type = kTfLiteAffineQuantization;
  auto* quant_params = static_cast<TfLiteAffineQuantization*>(
      malloc(sizeof(TfLiteAffineQuantization)));
  quant_params->scale = TfLiteFloatArrayCreate(1);
  quant_params->scale->data[0] = 0.5f;
  quant_params->zero_point = TfLiteIntArrayCreate(1);
  quant_params->zero_point->data[0] = 5;
  quant_params->quantized_dimension = 0;
  tfl_tensor.quantization.params = quant_params;
  tfl_tensor.params.scale = 0.5f;
  tfl_tensor.params.zero_point = 5;

  // Test deep copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8> t;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32> scale;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32> zero_point;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes,
                               &scale, &zero_point);
  EXPECT_EQ(t.shape, ::ml_drift::OHWI(1, 1, 1, 4));
  EXPECT_THAT(t.data, testing::ElementsAreArray(data));
  EXPECT_EQ(scale.data.size(), 1);
  EXPECT_EQ(scale.data[0], 0.5f);
  EXPECT_EQ(zero_point.data.size(), 1);
  EXPECT_EQ(zero_point.data[0], 5);

  // Test zero copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8> t_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>
      scale_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32>
      zero_point_view;
  TfLiteTensorToTensorZeroCopy(&tfl_tensor, &t_view, &scale_view,
                               &zero_point_view);
  EXPECT_EQ(t_view.shape, ::ml_drift::OHWI(1, 1, 1, 4));
  EXPECT_THAT(t_view.spanned_data, testing::ElementsAreArray(data));
  EXPECT_EQ(scale_view.data.size(), 1);
  EXPECT_EQ(scale_view.data[0], 0.5f);
  EXPECT_EQ(zero_point_view.data.size(), 1);
  EXPECT_EQ(zero_point_view.data[0], 5);

  TfLiteIntArrayFree(tfl_tensor.dims);
  TfLiteFloatArrayFree(quant_params->scale);
  TfLiteIntArrayFree(quant_params->zero_point);
  free(quant_params);
}

TEST(TfLiteTensorToTensorTest, Int8QuantizedPerChannel) {
  int8_t data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  TfLiteTensor tfl_tensor{};
  tfl_tensor.type = kTfLiteInt8;
  tfl_tensor.dims = tflite::ConvertVectorToTfLiteIntArray({2, 1, 1, 4});
  tfl_tensor.data.int8 = data;
  tfl_tensor.bytes = sizeof(data);
  tfl_tensor.allocation_type = kTfLiteArenaRw;

  tfl_tensor.quantization.type = kTfLiteAffineQuantization;
  auto* quant_params = static_cast<TfLiteAffineQuantization*>(
      malloc(sizeof(TfLiteAffineQuantization)));
  float scales_data[] = {0.5f, 1.5f};
  int zero_points_data[] = {1, 2};
  quant_params->scale = TfLiteFloatArrayCreate(2);
  quant_params->scale->data[0] = scales_data[0];
  quant_params->scale->data[1] = scales_data[1];
  quant_params->zero_point = TfLiteIntArrayCreate(2);
  quant_params->zero_point->data[0] = zero_points_data[0];
  quant_params->zero_point->data[1] = zero_points_data[1];
  quant_params->quantized_dimension = 0;
  tfl_tensor.quantization.params = quant_params;

  // Test deep copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8> t;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32> scale;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32> zero_point;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes,
                               &scale, &zero_point);
  EXPECT_EQ(t.shape, ::ml_drift::OHWI(2, 1, 1, 4));
  EXPECT_THAT(t.data, testing::ElementsAreArray(data));
  EXPECT_EQ(scale.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(scale.data, testing::ElementsAreArray(scales_data));
  EXPECT_EQ(zero_point.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(zero_point.data, testing::ElementsAreArray(zero_points_data));

  // Test zero copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8> t_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>
      scale_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32>
      zero_point_view;
  TfLiteTensorToTensorZeroCopy(&tfl_tensor, &t_view, &scale_view,
                               &zero_point_view);

  EXPECT_EQ(t_view.shape, ::ml_drift::OHWI(2, 1, 1, 4));
  EXPECT_THAT(t_view.spanned_data, testing::ElementsAreArray(data));
  EXPECT_EQ(scale_view.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(scale_view.spanned_data, testing::ElementsAreArray(scales_data));
  EXPECT_EQ(zero_point_view.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(zero_point_view.spanned_data,
              testing::ElementsAreArray(zero_points_data));

  TfLiteIntArrayFree(tfl_tensor.dims);
  TfLiteFloatArrayFree(quant_params->scale);
  TfLiteIntArrayFree(quant_params->zero_point);
  free(quant_params);
}

TEST(TfLiteTensorToTensorTest, Int4QuantizedPerTensor) {
  int8_t data[2] = {0x21, 0x43};  // Packed int4 data. {1, 2} -> 0x21, {3, 4}
  TfLiteTensor tfl_tensor{};
  tfl_tensor.type = kTfLiteInt4;
  tfl_tensor.dims = tflite::ConvertVectorToTfLiteIntArray({1, 1, 1, 4});
  tfl_tensor.data.int8 = data;
  tfl_tensor.bytes = sizeof(data);
  tfl_tensor.allocation_type = kTfLiteArenaRw;

  tfl_tensor.quantization.type = kTfLiteAffineQuantization;
  auto* quant_params = static_cast<TfLiteAffineQuantization*>(
      malloc(sizeof(TfLiteAffineQuantization)));
  quant_params->scale = TfLiteFloatArrayCreate(1);
  quant_params->scale->data[0] = 0.5f;
  quant_params->zero_point = TfLiteIntArrayCreate(1);
  quant_params->zero_point->data[0] = -8;
  quant_params->quantized_dimension = 0;
  tfl_tensor.quantization.params = quant_params;
  tfl_tensor.params.scale = 0.5f;
  tfl_tensor.params.zero_point = -8;

  // Test deep copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4> t;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32> scale;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32> zero_point;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes,
                               &scale, &zero_point);
  EXPECT_EQ(t.shape, ::ml_drift::OHWI(1, 1, 1, 4));
  EXPECT_EQ(t.data.size(), 2);
  EXPECT_EQ(t.data[0], data[0]);
  EXPECT_EQ(t.data[1], data[1]);

  EXPECT_EQ(scale.data.size(), 1);
  EXPECT_EQ(scale.data[0], 0.5f);
  EXPECT_EQ(zero_point.data.size(), 1);
  EXPECT_EQ(zero_point.data[0], -8);

  // Test zero copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4> t_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>
      scale_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32>
      zero_point_view;
  TfLiteTensorToTensorZeroCopy(&tfl_tensor, &t_view, &scale_view,
                               &zero_point_view);

  EXPECT_EQ(t_view.shape, ::ml_drift::OHWI(1, 1, 1, 4));
  EXPECT_EQ(t_view.spanned_data.size(), 2);
  EXPECT_EQ(t_view.spanned_data[0], data[0]);
  EXPECT_EQ(t_view.spanned_data[1], data[1]);

  EXPECT_EQ(scale_view.data.size(), 1);
  EXPECT_EQ(scale_view.data[0], 0.5f);
  EXPECT_EQ(zero_point_view.data.size(), 1);
  EXPECT_EQ(zero_point_view.data[0], -8);

  TfLiteIntArrayFree(tfl_tensor.dims);
  TfLiteFloatArrayFree(quant_params->scale);
  TfLiteIntArrayFree(quant_params->zero_point);
  free(quant_params);
}

TEST(TfLiteTensorToTensorTest, Int4QuantizedPerChannel) {
  int8_t data[4] = {0x21, 0x43, 0x65, 0x78};
  TfLiteTensor tfl_tensor{};
  tfl_tensor.type = kTfLiteInt4;
  tfl_tensor.dims = tflite::ConvertVectorToTfLiteIntArray({2, 1, 1, 4});
  tfl_tensor.data.int8 = data;
  tfl_tensor.bytes = sizeof(data);
  tfl_tensor.allocation_type = kTfLiteArenaRw;

  tfl_tensor.quantization.type = kTfLiteAffineQuantization;
  auto* quant_params = static_cast<TfLiteAffineQuantization*>(
      malloc(sizeof(TfLiteAffineQuantization)));
  float scales_data[] = {0.5f, 1.5f};
  int zero_points_data[] = {-8, 0};
  quant_params->scale = TfLiteFloatArrayCreate(2);
  quant_params->scale->data[0] = scales_data[0];
  quant_params->scale->data[1] = scales_data[1];
  quant_params->zero_point = TfLiteIntArrayCreate(2);
  quant_params->zero_point->data[0] = zero_points_data[0];
  quant_params->zero_point->data[1] = zero_points_data[1];
  quant_params->quantized_dimension = 0;
  tfl_tensor.quantization.params = quant_params;

  // Test deep copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4> t;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32> scale;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32> zero_point;
  TfLiteTensorToTensorCopyData(&tfl_tensor, &t, ReadTensorFlags::kNoExtraBytes,
                               &scale, &zero_point);
  EXPECT_EQ(t.shape, ::ml_drift::OHWI(2, 1, 1, 4));
  EXPECT_THAT(t.data, testing::ElementsAreArray(data));
  EXPECT_EQ(scale.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(scale.data, testing::ElementsAreArray(scales_data));
  EXPECT_EQ(zero_point.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(zero_point.data, testing::ElementsAreArray(zero_points_data));

  // Test zero copy approach.
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4> t_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>
      scale_view;
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt32>
      zero_point_view;
  TfLiteTensorToTensorZeroCopy(&tfl_tensor, &t_view, &scale_view,
                               &zero_point_view);

  EXPECT_EQ(t_view.shape, ::ml_drift::OHWI(2, 1, 1, 4));
  EXPECT_THAT(t_view.spanned_data, testing::ElementsAreArray(data));
  EXPECT_EQ(scale_view.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(scale_view.spanned_data, testing::ElementsAreArray(scales_data));
  EXPECT_EQ(zero_point_view.shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_THAT(zero_point_view.spanned_data,
              testing::ElementsAreArray(zero_points_data));

  TfLiteIntArrayFree(tfl_tensor.dims);
  TfLiteFloatArrayFree(quant_params->scale);
  TfLiteIntArrayFree(quant_params->zero_point);
  free(quant_params);
}

TEST(ObjectReaderQuantizedDtypeTest, UsesFp16WhenTensorIsInFp16Set) {
  struct QuantReaderHarness {
    std::unique_ptr<StubTfLiteContext> stub;
    std::vector<TfLiteTensor> tensors;
    size_t initial_count = 0;
    TfLiteContext ctx = {};

    explicit QuantReaderHarness(TfLiteType t0_type, TfLiteType t1_type) {
      stub = std::make_unique<StubTfLiteContext>(
          kTfLiteBuiltinAdd, /*op_version=*/3, /*num_inputs=*/2,
          /*shape=*/std::vector<int>({1, 1, 1, 4}));
      stub->QuantizeTensor(/*tensor_id=*/0, t0_type);
      stub->QuantizeTensor(/*tensor_id=*/1, t1_type);
      initial_count = stub->tensors_size;
      tensors.assign(stub->tensors, stub->tensors + stub->tensors_size);

      ctx = *static_cast<TfLiteContext*>(stub.get());
      ctx.impl_ = this;
      ctx.tensors = tensors.data();
      ctx.tensors_size = tensors.size();
      ctx.AddTensors = [](TfLiteContext* c, int tensors_to_add,
                          int* first_new_tensor_index) -> TfLiteStatus {
        auto* self = static_cast<QuantReaderHarness*>(c->impl_);
        *first_new_tensor_index = static_cast<int>(self->tensors.size());
        self->tensors.resize(self->tensors.size() + tensors_to_add,
                             TfLiteTensor{});
        c->tensors = self->tensors.data();
        c->tensors_size = self->tensors.size();
        return kTfLiteOk;
      };
      ctx.ResizeTensor = [](TfLiteContext*, TfLiteTensor* tensor,
                            TfLiteIntArray* new_size) -> TfLiteStatus {
        tensor->dims = new_size;
        return kTfLiteOk;
      };
    }

    ~QuantReaderHarness() {
      // Only free dims allocated for appended dequantized tensors (indices >=
      // initial_count); StubTfLiteContext frees its own tensors.
      for (size_t i = initial_count; i < tensors.size(); ++i) {
        TfLiteIntArrayFree(tensors[i].dims);
      }
    }
  };

  // INT8 and UINT8 promote to FP16 when present in fp16_ids and FP32 otherwise.
  for (const TfLiteType quant_type : {kTfLiteInt8, kTfLiteUInt8}) {
    QuantReaderHarness h(quant_type, quant_type);
    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    absl::flat_hash_map<int, int> quant_conversion_map;
    const absl::flat_hash_set<int> fp16_ids = {0};

    ObjectReader reader(&graph, &h.ctx, h.stub->node(), &tensor_to_value,
                        &quant_conversion_map,
                        /*tensor_to_buffer_id_map=*/nullptr,
                        /*tensor_to_external_buffer_id_map=*/nullptr,
                        /*shared_tensor_map=*/nullptr, &fp16_ids);

    const ::ml_drift::Value* v0 = reader.ReadValueByTensorIdx(0);
    const ::ml_drift::Value* v1 = reader.ReadValueByTensorIdx(1);
    ASSERT_NE(v0, nullptr);
    ASSERT_NE(v1, nullptr);
    EXPECT_EQ(v0->tensor.type, ::ml_drift::DataType::kFloat16);
    EXPECT_EQ(v1->tensor.type, ::ml_drift::DataType::kFloat32);
    EXPECT_TRUE(v0->quant_params.has_value());
    EXPECT_TRUE(v1->quant_params.has_value());
  }

  // Null fp16_quantized_tensor_ids defaults to FP32.
  {
    QuantReaderHarness h(kTfLiteInt8, kTfLiteUInt8);
    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    absl::flat_hash_map<int, int> quant_conversion_map;

    ObjectReader reader(&graph, &h.ctx, h.stub->node(), &tensor_to_value,
                        &quant_conversion_map);
    const ::ml_drift::Value* v0 = reader.ReadValueByTensorIdx(0);
    const ::ml_drift::Value* v1 = reader.ReadValueByTensorIdx(1);
    ASSERT_NE(v0, nullptr);
    ASSERT_NE(v1, nullptr);
    EXPECT_EQ(v0->tensor.type, ::ml_drift::DataType::kFloat32);
    EXPECT_EQ(v1->tensor.type, ::ml_drift::DataType::kFloat32);
  }

  // Null quant_conversion_map preserves the raw quantized dtype without
  // promotion even when present in fp16_ids.
  {
    QuantReaderHarness h(kTfLiteInt8, kTfLiteUInt8);
    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    const absl::flat_hash_set<int> fp16_ids = {0, 1};

    ObjectReader reader(&graph, &h.ctx, h.stub->node(), &tensor_to_value,
                        /*quant_conversion_map=*/nullptr,
                        /*tensor_to_buffer_id_map=*/nullptr,
                        /*tensor_to_external_buffer_id_map=*/nullptr,
                        /*shared_tensor_map=*/nullptr, &fp16_ids);
    const ::ml_drift::Value* v0 = reader.ReadValueByTensorIdx(0);
    const ::ml_drift::Value* v1 = reader.ReadValueByTensorIdx(1);
    ASSERT_NE(v0, nullptr);
    ASSERT_NE(v1, nullptr);
    EXPECT_EQ(v0->tensor.type, ::ml_drift::DataType::kInt8);
    EXPECT_EQ(v1->tensor.type, ::ml_drift::DataType::kUint8);
    EXPECT_FALSE(v0->quant_params.has_value());
    EXPECT_FALSE(v1->quant_params.has_value());
  }

  // Shared tensors skip dequantized float promotion even when listed in
  // fp16_ids. Note: in StubTfLiteContext, node input 0 is tensor index 1.
  {
    QuantReaderHarness h(kTfLiteInt8, kTfLiteInt8);
    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    absl::flat_hash_map<int, int> quant_conversion_map;
    TensorIndexToBufferIdMap buffer_map = {{1, 42}};
    SharedConstTensorsMap shared_map;
    const absl::flat_hash_set<int> fp16_ids = {0, 1};

    ObjectReader reader(&graph, &h.ctx, h.stub->node(), &tensor_to_value,
                        &quant_conversion_map, &buffer_map,
                        /*tensor_to_external_buffer_id_map=*/nullptr,
                        &shared_map, &fp16_ids);
    reader.AllowSharingInput(0);

    const ::ml_drift::Value* v0 = reader.ReadValueByTensorIdx(0);
    const ::ml_drift::Value* v1 = reader.ReadValueByTensorIdx(1);
    ASSERT_NE(v0, nullptr);
    ASSERT_NE(v1, nullptr);
    EXPECT_EQ(v0->tensor.type, ::ml_drift::DataType::kFloat16);
    EXPECT_TRUE(v0->quant_params.has_value());
    EXPECT_EQ(v1->tensor.type, ::ml_drift::DataType::kInt8);
    EXPECT_FALSE(v1->quant_params.has_value());
  }
}

}  // namespace
}  // namespace litert::ml_drift
