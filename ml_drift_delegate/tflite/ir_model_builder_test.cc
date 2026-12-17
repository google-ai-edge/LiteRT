// Copyright 2026 Google LLC.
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

#include "ml_drift_delegate/tflite/ir_model_builder.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/convert/convert_testing_utils.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"

namespace litert::ml_drift::ir {
namespace {

struct TestDelegateData {
  IrModelBuilderOptions options;
  CustomIrOpMap custom_parsers;
  TensorIndexToExternalBufferIdMap external_buffer_map;
  TensorIndexToBufferIdMap internal_buffer_map;
  SharedConstTensorsMap shared_tensors;
  ::ml_drift::ir::IrModel ir_model;
  absl::Status status;
};

TfLiteStatus TestPrepare(TfLiteContext* context, TfLiteDelegate* delegate) {
  auto* test_data = static_cast<TestDelegateData*>(delegate->data_);

  TfLiteIntArray* execution_plan;
  if (context->GetExecutionPlan(context, &execution_plan) != kTfLiteOk) {
    return kTfLiteError;
  }

  TfLiteIntArray* nodes_to_replace = TfLiteIntArrayCreate(execution_plan->size);
  for (int i = 0; i < execution_plan->size; ++i) {
    nodes_to_replace->data[i] = execution_plan->data[i];
  }

  std::vector<int> inputs;
  std::vector<int> outputs;
  for (int i = 0; i < nodes_to_replace->size; ++i) {
    TfLiteNode* node;
    TfLiteRegistration* reg;
    context->GetNodeAndRegistration(context, nodes_to_replace->data[i], &node,
                                    &reg);
    for (int j = 0; j < node->inputs->size; ++j) {
      if (node->inputs->data[j] != kTfLiteOptionalTensor) {
        inputs.push_back(node->inputs->data[j]);
      }
    }
    for (int j = 0; j < node->outputs->size; ++j) {
      outputs.push_back(node->outputs->data[j]);
    }
  }

  TfLiteIntArray* inputs_array = TfLiteIntArrayCreate(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    inputs_array->data[i] = inputs[i];
  }

  TfLiteIntArray* outputs_array = TfLiteIntArrayCreate(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    outputs_array->data[i] = outputs[i];
  }

  TfLiteDelegateParams delegate_params = {};
  delegate_params.delegate = delegate;
  delegate_params.nodes_to_replace = nodes_to_replace;
  delegate_params.input_tensors = inputs_array;
  delegate_params.output_tensors = outputs_array;

  ::ml_drift::ir::IrModel* model = BuildIrModel(
      *context, delegate_params, test_data->options,
      test_data->custom_parsers.empty() ? nullptr : &test_data->custom_parsers,
      &test_data->shared_tensors, &test_data->internal_buffer_map,
      &test_data->external_buffer_map);
  if (model) {
    test_data->ir_model = std::move(*model);
    delete model;
    test_data->status = absl::OkStatus();
  } else {
    test_data->status = absl::InternalError("Failed to build model");
  }

  TfLiteIntArrayFree(nodes_to_replace);
  TfLiteIntArrayFree(inputs_array);
  TfLiteIntArrayFree(outputs_array);

  return kTfLiteOk;
}

class IrModelBuilderTest : public ::testing::Test {
 protected:
  // Builds a single Conv2D interpreter whose constant weights use the given
  // dtype. int8 weights carry affine quantization (see GetQuantization).
  void BuildInterpreter(TfLiteType weights_type,
                        const std::vector<uint8_t>& weights_data,
                        bool add_bias = false) {
    model_ = std::make_unique<SingleOpInterpreterBuilder>(kTfLiteBuiltinConv2d);
    model_->AddInput(kTfLiteFloat32, {1, 2, 3, 4});
    // AddConstInput stores a pointer to the data rather than copying it, so the
    // buffers must outlive the interpreter. Hold them in fixture members.
    weights_data_ = weights_data;
    model_->AddConstInput(weights_type, {8, 1, 1, 4}, weights_data_);
    if (add_bias) {
      bias_data_.assign(8 * sizeof(float), 0);
      model_->AddConstInput(kTfLiteFloat32, {8}, bias_data_);
    }
    model_->AddOutput(kTfLiteFloat32, {1, 2, 3, 8});

    auto* params = reinterpret_cast<TfLiteConvParams*>(
        calloc(1, sizeof(TfLiteConvParams)));
    params->padding = kTfLitePaddingSame;
    params->stride_height = 1;
    params->stride_width = 1;
    params->activation = kTfLiteActNone;
    params->dilation_height_factor = 1;
    params->dilation_width_factor = 1;
    model_->SetParameters(params);

    interpreter_ = model_->Build();
    ASSERT_NE(interpreter_, nullptr);
  }

  // Builds a single FullyConnected interpreter whose constant weights use the
  // given dtype (int8 weights carry affine quantization) plus a constant fp32
  // bias.
  void BuildFullyConnectedInterpreter(
      TfLiteType weights_type = kTfLiteFloat32,
      std::vector<uint8_t> weights_data =
          std::vector<uint8_t>(8 * 4 * sizeof(float), 0),
      const std::vector<int>& input_shape = {1, 1, 1, 4},
      const std::vector<int>& weights_shape = {8, 4}) {
    model_ = std::make_unique<SingleOpInterpreterBuilder>(
        kTfLiteBuiltinFullyConnected);
    model_->AddInput(kTfLiteFloat32, input_shape);
    // AddConstInput stores a pointer to the data rather than copying it, so the
    // buffers must outlive the interpreter. Hold them in fixture members.
    weights_data_ = std::move(weights_data);
    model_->AddConstInput(weights_type, weights_shape, weights_data_);
    bias_data_.assign(8 * sizeof(float), 0);
    model_->AddConstInput(kTfLiteFloat32, {8}, bias_data_);
    model_->AddOutput(kTfLiteFloat32, {1, 8});

    auto* params = reinterpret_cast<TfLiteFullyConnectedParams*>(
        calloc(1, sizeof(TfLiteFullyConnectedParams)));
    params->activation = kTfLiteActNone;
    model_->SetParameters(params);

    interpreter_ = model_->Build();
    ASSERT_NE(interpreter_, nullptr);
  }

  // Builds a single EmbeddingLookup interpreter: int32 lookup indices plus
  // constant weights of the given dtype (vocab=5, embedding_dim=4).
  void BuildEmbeddingLookupInterpreter(
      TfLiteType weights_type, const std::vector<uint8_t>& weights_data) {
    model_ = std::make_unique<SingleOpInterpreterBuilder>(
        kTfLiteBuiltinEmbeddingLookup);
    model_->AddInput(kTfLiteInt32, {3});  // lookup indices
    model_->AddConstInput(weights_type, {5, 4}, weights_data);  // weights
    model_->AddOutput(kTfLiteFloat32, {3, 4});                  // output

    interpreter_ = model_->Build();
    ASSERT_NE(interpreter_, nullptr);
  }

  // Builds a pointwise (1x1) Conv2D over a 1x1 spatial input, which is
  // equivalent to a fully-connected op and is reduced to one.
  void BuildPointwiseConvInterpreter(TfLiteType weights_type,
                                     const std::vector<uint8_t>& weights_data) {
    model_ = std::make_unique<SingleOpInterpreterBuilder>(kTfLiteBuiltinConv2d);
    model_->AddInput(kTfLiteFloat32, {1, 1, 1, 4});
    model_->AddConstInput(weights_type, {8, 1, 1, 4}, weights_data);
    model_->AddOutput(kTfLiteFloat32, {1, 1, 1, 8});

    auto* params = reinterpret_cast<TfLiteConvParams*>(
        calloc(1, sizeof(TfLiteConvParams)));
    params->padding = kTfLitePaddingValid;
    params->stride_height = 1;
    params->stride_width = 1;
    params->activation = kTfLiteActNone;
    params->dilation_height_factor = 1;
    params->dilation_width_factor = 1;
    model_->SetParameters(params);

    interpreter_ = model_->Build();
    ASSERT_NE(interpreter_, nullptr);
  }

  void SetUp() override {
    BuildInterpreter(kTfLiteFloat32,
                     std::vector<uint8_t>(8 * 4 * sizeof(float), 0));

    delegate_.data_ = &test_data_;
    delegate_.Prepare = TestPrepare;
    delegate_.CopyFromBufferHandle = nullptr;
    delegate_.CopyToBufferHandle = nullptr;
    delegate_.FreeBufferHandle = nullptr;
    delegate_.flags = kTfLiteDelegateFlagsNone;
  }

  void VerifySharedWeightsTensor(int weights_tensor_index,
                                 int expected_global_id) {
    ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
    EXPECT_TRUE(test_data_.status.ok());
    EXPECT_EQ(test_data_.shared_tensors.size(), 1);

    bool found_shared_tensor = false;
    for (const auto& tensor : test_data_.ir_model.tensors()) {
      if (tensor->buffer_source.is_shared) {
        found_shared_tensor = true;
        EXPECT_TRUE(test_data_.shared_tensors.contains(tensor->id));
        EXPECT_EQ(test_data_.shared_tensors.at(tensor->id).global_id,
                  expected_global_id);
        EXPECT_EQ(test_data_.shared_tensors.at(tensor->id).tflite_tensor_id,
                  weights_tensor_index);
        // fp32 weights are not affine-quantized, so no forced dequantization.
        EXPECT_FALSE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
      }
    }
    EXPECT_TRUE(found_shared_tensor);

    bool found_conv = false;
    for (const auto& op : test_data_.ir_model.ops()) {
      if (op->name == ToString(::ml_drift::OperationType::kConvolution2D)) {
        found_conv = true;
        int num_inputs_to_conv = 0;
        for (const auto& tensor : test_data_.ir_model.tensors()) {
          if (tensor->consumers.contains(op->id)) {
            num_inputs_to_conv++;
          }
        }
        // Explicitly verifies the tensor was not fused.
        EXPECT_EQ(num_inputs_to_conv, 2);
      }
    }
    EXPECT_TRUE(found_conv);
  }

  std::unique_ptr<SingleOpInterpreterBuilder> model_;
  // Backing storage for const-tensor data. The interpreter's read-only tensors
  // reference these buffers by pointer, so they must outlive interpreter_.
  // Declared before interpreter_ so they are destroyed after it.
  std::vector<uint8_t> weights_data_;
  std::vector<uint8_t> bias_data_;
  std::unique_ptr<::tflite::Interpreter> interpreter_;
  TestDelegateData test_data_;
  TfLiteDelegate delegate_;
  static constexpr int kWeightsTensorIndex = 1;
};

TEST_F(IrModelBuilderTest, PopulatesSharedConstTensorsMapForExternalBuffer) {
  constexpr int kGlobalId = 42;
  test_data_.external_buffer_map[kWeightsTensorIndex] = kGlobalId;

  VerifySharedWeightsTensor(kWeightsTensorIndex, kGlobalId);
}

TEST_F(IrModelBuilderTest, PopulatesSharedConstTensorsMapForInternalBuffer) {
  constexpr int kGlobalId = 42;
  test_data_.internal_buffer_map[kWeightsTensorIndex] = kGlobalId;

  VerifySharedWeightsTensor(kWeightsTensorIndex, kGlobalId);
}

TEST_F(IrModelBuilderTest, PrefersExternalWhenTensorInBothMaps) {
  constexpr int kInternalGlobalId = 42;
  constexpr int kExternalGlobalId = 99;
  test_data_.internal_buffer_map[kWeightsTensorIndex] = kInternalGlobalId;
  test_data_.external_buffer_map[kWeightsTensorIndex] = kExternalGlobalId;

  // The external map takes precedence (matching GF32's
  // ConstantInputSharingInfo::PreferredId()), so the tensor is treated as an
  // external shared constant using the external global id.
  VerifySharedWeightsTensor(kWeightsTensorIndex, kExternalGlobalId);
}

TEST_F(IrModelBuilderTest, DoesNotShareUnmappedConstant) {
  // Neither buffer map is seeded, so the constant weights tensor must not be
  // treated as a shared constant.
  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  EXPECT_TRUE(test_data_.shared_tensors.empty());

  for (const auto& tensor : test_data_.ir_model.tensors()) {
    EXPECT_FALSE(tensor->buffer_source.is_shared);
  }
}

TEST_F(IrModelBuilderTest, DoesNotShareConstantsWithNoConsumers) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 42;
  // Build a model where constant weights are embedded directly into op
  // attributes and have no consumers in the graph (e.g. depthwise conv with
  // inline weights).
  model_ = std::make_unique<SingleOpInterpreterBuilder>(
      kTfLiteBuiltinDepthwiseConv2d);
  model_->AddInput(kTfLiteFloat32, {1, 2, 2, 2});
  std::vector<float> weights_data = {1.0f, 2.0f};
  const uint8_t* p = reinterpret_cast<const uint8_t*>(weights_data.data());
  weights_data_.assign(p, p + weights_data.size() * sizeof(float));
  model_->AddConstInput(kTfLiteFloat32, {1, 1, 1, 2}, weights_data_);
  model_->AddOutput(kTfLiteFloat32, {1, 2, 2, 2});
  auto* params = reinterpret_cast<TfLiteDepthwiseConvParams*>(
      calloc(1, sizeof(TfLiteDepthwiseConvParams)));
  params->depth_multiplier = 1;
  params->padding = kTfLitePaddingValid;
  params->stride_height = 1;
  params->stride_width = 1;
  params->activation = kTfLiteActNone;
  model_->SetParameters(params);

  interpreter_ = model_->Build();
  ASSERT_NE(interpreter_, nullptr);

  // Even if internal_buffer_map is seeded with the weights tensor id, because
  // the op converter embeds the weights into op attributes and does not add it
  // as a graph consumer, it must not be added to shared_tensors.
  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  EXPECT_TRUE(test_data_.shared_tensors.empty());
}

TEST_F(IrModelBuilderTest, ForcesDequantForQuantizedSharedWeights) {
  constexpr int kGlobalId = 42;
  // Rebuild the model with int8 (affine-quantized) weights, which Conv2D
  // cannot consume when shared, so dequantization must be forced.
  BuildInterpreter(kTfLiteInt8, std::vector<uint8_t>(8 * 4, 0));
  test_data_.internal_buffer_map[kWeightsTensorIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  bool found_shared_tensor = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      found_shared_tensor = true;
      EXPECT_TRUE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
    }
  }
  EXPECT_TRUE(found_shared_tensor);
}

TEST_F(IrModelBuilderTest, ForcesLinearLayoutForSharedBias) {
  constexpr int kBiasTensorIndex = 2;
  constexpr int kGlobalId = 7;
  // Only the bias is shared; a shared bias must be materialized with LINEAR
  // layout.
  BuildInterpreter(kTfLiteFloat32,
                   std::vector<uint8_t>(8 * 4 * sizeof(float), 0),
                   /*add_bias=*/true);
  test_data_.internal_buffer_map[kBiasTensorIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  bool found_bias = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      const auto& info = test_data_.shared_tensors.at(tensor->id);
      EXPECT_EQ(info.tflite_tensor_id, kBiasTensorIndex);
      found_bias = true;
      ASSERT_TRUE(info.layout.has_value());
      EXPECT_EQ(info.layout.value(), ::ml_drift::Layout::kLinear);
      // The 1-D bias's 8 channels must live in the channel dim, not batch, so
      // the LINEAR reshape to (1,1,1,c) preserves them.
      EXPECT_EQ(tensor->desc.GetBHWCShape().b, 1);
      EXPECT_EQ(tensor->desc.GetBHWCShape().c, 8);
    }
  }
  EXPECT_TRUE(found_bias);
}

TEST_F(IrModelBuilderTest, ForcesLinearLayoutForSharedFullyConnectedBias) {
  constexpr int kBiasTensorIndex = 2;
  constexpr int kGlobalId = 9;
  // Only the bias is shared; a shared FullyConnected bias must be materialized
  // with LINEAR layout, just like a shared Conv2D bias.
  BuildFullyConnectedInterpreter();
  test_data_.internal_buffer_map[kBiasTensorIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  bool found_bias = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      const auto& info = test_data_.shared_tensors.at(tensor->id);
      EXPECT_EQ(info.tflite_tensor_id, kBiasTensorIndex);
      found_bias = true;
      ASSERT_TRUE(info.layout.has_value());
      EXPECT_EQ(info.layout.value(), ::ml_drift::Layout::kLinear);
      EXPECT_EQ(tensor->desc.GetBHWCShape().b, 1);
      EXPECT_EQ(tensor->desc.GetBHWCShape().c, 8);
    }
  }
  EXPECT_TRUE(found_bias);
}

TEST_F(IrModelBuilderTest,
       ReducesSharedQuantizedPointwiseConvToFullyConnected) {
  constexpr int kGlobalId = 11;
  // A shared 1x1 int8 conv over a 1x1 input is reduced to a fully-connected op,
  // which (unlike Convolution2D) consumes the quantized weights directly, so
  // dequantization must NOT be forced.
  BuildPointwiseConvInterpreter(kTfLiteInt8, std::vector<uint8_t>(8 * 4, 0));
  test_data_.internal_buffer_map[kWeightsTensorIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  bool found_fc = false;
  bool found_conv = false;
  const ::ml_drift::ir::IrOp* fc_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnectedInt8)) {
      found_fc = true;
      fc_op = op.get();
    }
    if (op->name == ToString(::ml_drift::OperationType::kConvolution2D)) {
      found_conv = true;
    }
  }
  EXPECT_TRUE(found_fc);
  EXPECT_FALSE(found_conv);
  ASSERT_NE(fc_op, nullptr);

  // The reduced op carries proper quantized attributes (weights + per-channel
  // scale shapes), mirroring GraphFloat32's
  // ConfigSharedWeightFullyConnectedNode.
  const auto& fc_attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt8Attributes&>(
          fc_op->attr);
  EXPECT_EQ(fc_attr.weights.shape.o, 8);
  EXPECT_EQ(fc_attr.weights.shape.i, 4);
  EXPECT_EQ(fc_attr.scale.shape.o, 8);
  EXPECT_EQ(fc_attr.scale.shape.i, 1);

  bool found_shared_weights = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      found_shared_weights = true;
      // Quantized weights are kept quantized for the fully-connected kernel.
      EXPECT_FALSE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
      // The shared weights are consumed as a runtime input of the FC op.
      EXPECT_TRUE(tensor->consumers.contains(fc_op->id));
    }
  }
  EXPECT_TRUE(found_shared_weights);
}

TEST_F(IrModelBuilderTest, ConfiguresSharedQuantizedFullyConnected) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 13;
  // A shared int8 fully-connected weight is consumed quantized (no forced
  // dequantization) and emitted as FULLY_CONNECTED_INT8 with the weights and
  // per-channel scale shapes (parity with GraphFloat32).
  BuildFullyConnectedInterpreter(kTfLiteInt8, std::vector<uint8_t>(8 * 4, 0));
  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  const ::ml_drift::ir::IrOp* fc_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnectedInt8)) {
      fc_op = op.get();
    }
  }
  ASSERT_NE(fc_op, nullptr);

  const auto& fc_attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt8Attributes&>(
          fc_op->attr);
  EXPECT_EQ(fc_attr.weights.shape.o, 8);
  EXPECT_EQ(fc_attr.weights.shape.i, 4);
  EXPECT_EQ(fc_attr.scale.shape.o, 8);
  EXPECT_EQ(fc_attr.scale.shape.i, 1);

  bool weights_kept_quantized = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      weights_kept_quantized = true;
      EXPECT_FALSE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
      EXPECT_TRUE(tensor->consumers.contains(fc_op->id));
    }
  }
  EXPECT_TRUE(weights_kept_quantized);
}

TEST_F(IrModelBuilderTest,
       SharedQuantizedFullyConnectedShapesComeFromWeightsTensor) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 17;
  // FULLY_CONNECTED flattens the [1, 2, 2, 4] input into 16 features, so the
  // input channel count (4) differs from the input dimension of the [8, 16]
  // weights. The weights and scale shapes must follow the weights tensor
  // (parity with GraphFloat32).
  BuildFullyConnectedInterpreter(kTfLiteInt8, std::vector<uint8_t>(8 * 16, 0),
                                 /*input_shape=*/{1, 2, 2, 4},
                                 /*weights_shape=*/{8, 16});
  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());

  const ::ml_drift::ir::IrOp* fc_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnectedInt8)) {
      fc_op = op.get();
    }
  }
  ASSERT_NE(fc_op, nullptr);

  const auto& fc_attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt8Attributes&>(
          fc_op->attr);
  EXPECT_EQ(fc_attr.weights.shape.o, 8);
  EXPECT_EQ(fc_attr.weights.shape.i, 16);
  EXPECT_EQ(fc_attr.scale.shape.o, 8);
  EXPECT_EQ(fc_attr.scale.shape.i, 1);
}

TEST_F(IrModelBuilderTest, ConfiguresSharedQuantizedEmbeddingLookup) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 31;
  // A shared int8 embedding weight is passed as a runtime input; the op records
  // its type and per-row scale/zero-point shapes (parity with GraphFloat32's
  // shared EMBEDDING_LOOKUP branch), and does not embed the weight data.
  BuildEmbeddingLookupInterpreter(kTfLiteInt8, std::vector<uint8_t>(5 * 4, 0));
  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  const ::ml_drift::ir::IrOp* el_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kEmbeddingLookup)) {
      el_op = op.get();
    }
  }
  ASSERT_NE(el_op, nullptr);

  const auto& attr =
      std::any_cast<const ::ml_drift::EmbeddingLookupAttributes&>(el_op->attr);
  EXPECT_EQ(attr.weights_type,
            ::ml_drift::EmbeddingLookupAttributes::WeightsType::kInt8);
  EXPECT_EQ(attr.original_weights_shape, ::ml_drift::OHWI(5, 1, 1, 4));
  EXPECT_EQ(attr.scale_zp_shape, ::ml_drift::OHWI(5, 1, 1, 1));
  EXPECT_TRUE(
      (std::holds_alternative<
          ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>>(
          attr.weights)));

  bool found_shared_weights = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      found_shared_weights = true;
      // Shared weights are consumed as a runtime input of the embedding op.
      EXPECT_TRUE(tensor->consumers.contains(el_op->id));
    }
  }
  EXPECT_TRUE(found_shared_weights);
}

TEST_F(IrModelBuilderTest, ConfiguresSharedBlockwiseEmbeddingLookup) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 41;
  constexpr int kBlockSize = 2;
  constexpr int kEmbeddingDim = 4;
  // A shared, blockwise-quantized int4 embedding weight is passed as a runtime
  // input. Blockwise quantization splits the embedding dim into blocks, so the
  // recorded per-block scale/zero-point shape has i = embedding_dim / blocksize
  // (parity with GraphFloat32's shared EMBEDDING_LOOKUP blockwise branch).
  // int4 weights pack two elements per byte: 5*4 = 20 elements -> 10 bytes.
  BuildEmbeddingLookupInterpreter(
      kTfLiteInt4, std::vector<uint8_t>(5 * kEmbeddingDim / 2, 0));

  // Replace the affine quantization applied by AddConstInput with blockwise
  // quantization. Only the blocksize is read on the shared path; the scale and
  // zero-point tensor indices are not dereferenced.
  TfLiteTensor* weights = interpreter_->tensor(kWeightsIndex);
  TfLiteQuantizationFree(&weights->quantization);
  auto* blockwise_params = static_cast<TfLiteBlockwiseQuantization*>(
      malloc(sizeof(TfLiteBlockwiseQuantization)));
  blockwise_params->scale = 0;
  blockwise_params->zero_point = -1;
  blockwise_params->blocksize = kBlockSize;
  weights->quantization.type = kTfLiteBlockwiseQuantization;
  weights->quantization.params = blockwise_params;

  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  const ::ml_drift::ir::IrOp* el_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kEmbeddingLookup)) {
      el_op = op.get();
    }
  }
  ASSERT_NE(el_op, nullptr);

  const auto& attr =
      std::any_cast<const ::ml_drift::EmbeddingLookupAttributes&>(el_op->attr);
  EXPECT_EQ(attr.weights_type,
            ::ml_drift::EmbeddingLookupAttributes::WeightsType::kInt4);
  EXPECT_EQ(attr.original_weights_shape,
            ::ml_drift::OHWI(5, 1, 1, kEmbeddingDim));
  // Blockwise splits the embedding dim (4) into 4 / blocksize(2) = 2 blocks.
  EXPECT_EQ(attr.scale_zp_shape,
            ::ml_drift::OHWI(5, 1, 1, kEmbeddingDim / kBlockSize));
  EXPECT_TRUE(
      (std::holds_alternative<
          ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kUint8>>(
          attr.weights)));

  bool found_shared_weights = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      found_shared_weights = true;
      // Shared weights are consumed as a runtime input of the embedding op.
      EXPECT_TRUE(tensor->consumers.contains(el_op->id));
    }
  }
  EXPECT_TRUE(found_shared_weights);
}

TEST_F(IrModelBuilderTest, ReducesSharedInt4PointwiseConvToFullyConnected) {
  constexpr int kGlobalId = 21;
  // int4 weights pack two elements per byte: 8*1*1*4 = 32 elements -> 16 bytes.
  BuildPointwiseConvInterpreter(kTfLiteInt4,
                                std::vector<uint8_t>(8 * 4 / 2, 0));
  test_data_.internal_buffer_map[kWeightsTensorIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  const ::ml_drift::ir::IrOp* fc_op = nullptr;
  bool found_conv = false;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnectedInt4)) {
      fc_op = op.get();
    }
    if (op->name == ToString(::ml_drift::OperationType::kConvolution2D)) {
      found_conv = true;
    }
  }
  EXPECT_FALSE(found_conv);
  ASSERT_NE(fc_op, nullptr);

  const auto& fc_attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt4Attributes&>(
          fc_op->attr);
  const ::ml_drift::OHWI weights_shape =
      std::visit([](const auto& w) { return w.shape; }, fc_attr.weights);
  EXPECT_EQ(weights_shape.o, 8);
  EXPECT_EQ(weights_shape.i, 4);
  EXPECT_EQ(fc_attr.scale.shape.o, 8);

  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      EXPECT_FALSE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
      EXPECT_TRUE(tensor->consumers.contains(fc_op->id));
    }
  }
}

TEST_F(IrModelBuilderTest, DoesNotReduceSharedInt2PointwiseConv) {
  constexpr int kGlobalId = 22;
  // GraphFloat32's IsConvertibleToFC only reduces int4/int8 shared convs, so an
  // int2 shared pointwise conv stays a convolution (with forced
  // dequantization). int2 weights pack four elements per byte: 8*1*1*4 = 32
  // elements -> 8 bytes.
  BuildPointwiseConvInterpreter(kTfLiteInt2,
                                std::vector<uint8_t>(8 * 4 / 4, 0));
  test_data_.internal_buffer_map[kWeightsTensorIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  bool found_conv = false;
  bool found_fc = false;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kConvolution2D)) {
      found_conv = true;
    }
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnectedInt2) ||
        op->name == ToString(::ml_drift::OperationType::kFullyConnected)) {
      found_fc = true;
    }
  }
  EXPECT_TRUE(found_conv);
  EXPECT_FALSE(found_fc);

  // The un-reduced convolution can't consume quantized shared weights, so they
  // are forced to dequantize (parity with GraphFloat32).
  bool found_shared_weights = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      found_shared_weights = true;
      EXPECT_TRUE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
    }
  }
  EXPECT_TRUE(found_shared_weights);
}

TEST_F(IrModelBuilderTest,
       ConfiguresSharedExternalWeightsWithNonConstantTensor) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 42;
  // External weights (e.g. from LiteRT-LM) are allocated dynamically or with
  // custom allocation (IsConstantTensor returns false), but are mapped via
  // external_buffer_map. Verify that IrModelBuilder correctly recognizes them
  // as shared tensors.
  model_ = std::make_unique<SingleOpInterpreterBuilder>(
      kTfLiteBuiltinFullyConnected);
  model_->AddInput(kTfLiteFloat32, {1, 1, 1, 4});
  model_->AddInput(kTfLiteInt8, {8, 4});  // Dynamic/custom non-const input
  bias_data_.assign(8 * sizeof(float), 0);
  model_->AddConstInput(kTfLiteFloat32, {8}, bias_data_);
  model_->AddOutput(kTfLiteFloat32, {1, 8});

  auto* params = reinterpret_cast<TfLiteFullyConnectedParams*>(
      calloc(1, sizeof(TfLiteFullyConnectedParams)));
  params->activation = kTfLiteActNone;
  model_->SetParameters(params);

  interpreter_ = model_->Build();
  ASSERT_NE(interpreter_, nullptr);

  test_data_.external_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  const ::ml_drift::ir::IrOp* fc_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnectedInt8)) {
      fc_op = op.get();
    }
  }
  ASSERT_NE(fc_op, nullptr);

  bool found_shared = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      found_shared = true;
      EXPECT_EQ(tensor->buffer_source.global_id, kGlobalId);
      EXPECT_FALSE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
      EXPECT_TRUE(tensor->consumers.contains(fc_op->id));
    }
  }
  EXPECT_TRUE(found_shared);
}

std::vector<uint8_t> FloatsToBytes(const std::vector<float>& values) {
  const auto* raw = reinterpret_cast<const uint8_t*>(values.data());
  return std::vector<uint8_t>(raw, raw + values.size() * sizeof(float));
}

TEST_F(IrModelBuilderTest, ConfiguresSharedBlockwiseV2CenteredInt2FC) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 55;
  constexpr int kOutputChannels = 8;
  constexpr int kInputChannels = 4;

  std::vector<uint8_t> scale_bytes =
      FloatsToBytes(std::vector<float>(kOutputChannels, 0.5f));
  std::vector<uint8_t> zp_bytes =
      FloatsToBytes(std::vector<float>(kOutputChannels, -0.5f));
  weights_data_.assign(kOutputChannels * kInputChannels / 4, 0x4E);

  model_ = std::make_unique<SingleOpInterpreterBuilder>(
      kTfLiteBuiltinFullyConnected, /*version=*/17);
  model_->AddInput(kTfLiteFloat32, {1, 1, 1, kInputChannels});  // id 0
  model_->AddConstInput(kTfLiteInt2, {kOutputChannels, kInputChannels},
                        weights_data_);  // id 1
  model_->AddConstInput(kTfLiteFloat32, {kOutputChannels, 1},
                        scale_bytes);                                     // 2
  model_->AddConstInput(kTfLiteFloat32, {kOutputChannels, 1}, zp_bytes);  // 3
  model_->AddOutput(kTfLiteFloat32, {1, kOutputChannels});                // 4

  auto* params = reinterpret_cast<TfLiteFullyConnectedParams*>(
      calloc(1, sizeof(TfLiteFullyConnectedParams)));
  params->activation = kTfLiteActNone;
  model_->SetParameters(params);

  interpreter_ = model_->Build({0, 1});
  ASSERT_NE(interpreter_, nullptr);

  TfLiteTensor* weights = interpreter_->tensor(kWeightsIndex);
  TfLiteQuantizationFree(&weights->quantization);
  auto* bw_params = static_cast<TfLiteBlockwiseQuantizationV2*>(
      malloc(sizeof(TfLiteBlockwiseQuantizationV2)));
  bw_params->scale = 2;
  bw_params->zero_point = 3;
  bw_params->block_shape = TfLiteIntArrayCreate(2);
  bw_params->block_shape->data[0] = 1;
  bw_params->block_shape->data[1] = kInputChannels;
  weights->quantization.type = kTfLiteBlockwiseQuantizationV2;
  weights->quantization.params = bw_params;

  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  const ::ml_drift::ir::IrOp* fc_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnectedInt2)) {
      fc_op = op.get();
    }
  }
  ASSERT_NE(fc_op, nullptr);
  const auto& fc_attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt2Attributes&>(
          fc_op->attr);
  EXPECT_EQ(fc_attr.scale.shape, ::ml_drift::OHWI(kOutputChannels, 1, 1, 1));
  EXPECT_TRUE(fc_attr.scale.data.empty());
  EXPECT_EQ(fc_attr.zero_point.shape,
            ::ml_drift::OHWI(kOutputChannels, 1, 1, 1));
  EXPECT_TRUE(fc_attr.zero_point.data.empty());

  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      EXPECT_FALSE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
      EXPECT_TRUE(tensor->consumers.contains(fc_op->id));
    }
  }
}

TEST_F(IrModelBuilderTest, ConfiguresSharedBlockwiseV2EmbeddingLookup) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 42;
  constexpr int kVocabSize = 5;
  constexpr int kEmbeddingDim = 8;
  constexpr int kBlockCols = 4;
  constexpr int kNumBlocks = kEmbeddingDim / kBlockCols;

  std::vector<uint8_t> scale_bytes =
      FloatsToBytes(std::vector<float>(kVocabSize * kNumBlocks, 0.5f));
  std::vector<uint8_t> zp_bytes =
      FloatsToBytes(std::vector<float>(kVocabSize * kNumBlocks, -0.5f));
  // int2 packs four elements per byte: 5 * 8 = 40 elements -> 10 bytes.
  weights_data_.assign(kVocabSize * kEmbeddingDim / 4, 0x4E);

  model_ = std::make_unique<SingleOpInterpreterBuilder>(
      kTfLiteBuiltinEmbeddingLookup, /*version=*/6);
  model_->AddInput(kTfLiteInt32, {3});                                // id 0
  model_->AddConstInput(kTfLiteInt2, {kVocabSize, kEmbeddingDim},
                        weights_data_);                               // id 1
  model_->AddConstInput(kTfLiteFloat32, {kVocabSize, kNumBlocks},
                        scale_bytes);                                 // id 2
  model_->AddConstInput(kTfLiteFloat32, {kVocabSize, kNumBlocks},
                        zp_bytes);                                    // id 3
  model_->AddOutput(kTfLiteFloat32, {3, kEmbeddingDim});              // id 4

  interpreter_ = model_->Build({0, 1});
  ASSERT_NE(interpreter_, nullptr);

  TfLiteTensor* weights = interpreter_->tensor(kWeightsIndex);
  TfLiteQuantizationFree(&weights->quantization);
  auto* bw_params = static_cast<TfLiteBlockwiseQuantizationV2*>(
      std::calloc(1, sizeof(TfLiteBlockwiseQuantizationV2)));
  bw_params->scale = 2;
  bw_params->zero_point = 3;
  bw_params->block_shape = TfLiteIntArrayCreate(2);
  bw_params->block_shape->data[0] = 1;
  bw_params->block_shape->data[1] = kBlockCols;
  weights->quantization.type = kTfLiteBlockwiseQuantizationV2;
  weights->quantization.params = bw_params;

  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);

  const ::ml_drift::ir::IrOp* el_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kEmbeddingLookup)) {
      el_op = op.get();
    }
  }
  ASSERT_NE(el_op, nullptr);

  const auto& attr =
      std::any_cast<const ::ml_drift::EmbeddingLookupAttributes&>(el_op->attr);
  EXPECT_EQ(attr.weights_type,
            ::ml_drift::EmbeddingLookupAttributes::WeightsType::kInt2);
  EXPECT_EQ(attr.original_weights_shape,
            ::ml_drift::OHWI(kVocabSize, 1, 1, kEmbeddingDim));
  EXPECT_EQ(attr.scale_zp_shape,
            ::ml_drift::OHWI(kVocabSize, 1, 1, kNumBlocks));
  EXPECT_TRUE(
      (std::holds_alternative<
          ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kUint8>>(
          attr.weights)));

  bool found_shared_weights = false;
  for (const auto& tensor : test_data_.ir_model.tensors()) {
    if (tensor->buffer_source.is_shared) {
      found_shared_weights = true;
      EXPECT_FALSE(test_data_.shared_tensors.at(tensor->id).dequant_forced);
      EXPECT_TRUE(tensor->consumers.contains(el_op->id));
    }
  }
  EXPECT_TRUE(found_shared_weights);
}

TEST_F(IrModelBuilderTest,
       FallsBackToHostDequantForSharedBlockwiseV2UnevenBlocks) {
  constexpr int kWeightsIndex = 1;
  constexpr int kGlobalId = 56;
  constexpr int kOutputChannels = 2;
  constexpr int kInputChannels = 5;

  std::vector<uint8_t> scale_bytes =
      FloatsToBytes(std::vector<float>(kOutputChannels * 2, 0.5f));
  // 2 * 5 = 10 int2 values -> 3 bytes.
  weights_data_.assign(3, 0x4E);

  model_ = std::make_unique<SingleOpInterpreterBuilder>(
      kTfLiteBuiltinFullyConnected, /*version=*/17);
  model_->AddInput(kTfLiteFloat32, {1, 1, 1, kInputChannels});  // id 0
  model_->AddConstInput(kTfLiteInt2, {kOutputChannels, kInputChannels},
                        weights_data_);  // id 1
  model_->AddConstInput(kTfLiteFloat32, {kOutputChannels, 2},
                        scale_bytes);                       // 2
  model_->AddOutput(kTfLiteFloat32, {1, kOutputChannels});  // 3

  auto* params = reinterpret_cast<TfLiteFullyConnectedParams*>(
      calloc(1, sizeof(TfLiteFullyConnectedParams)));
  params->activation = kTfLiteActNone;
  model_->SetParameters(params);

  interpreter_ = model_->Build({0, 1});
  ASSERT_NE(interpreter_, nullptr);

  TfLiteTensor* weights = interpreter_->tensor(kWeightsIndex);
  TfLiteQuantizationFree(&weights->quantization);
  auto* bw_params = static_cast<TfLiteBlockwiseQuantizationV2*>(
      malloc(sizeof(TfLiteBlockwiseQuantizationV2)));
  bw_params->scale = 2;
  bw_params->zero_point = kTfLiteOptionalTensor;
  bw_params->block_shape = TfLiteIntArrayCreate(2);
  bw_params->block_shape->data[0] = 1;
  bw_params->block_shape->data[1] = 4;  // 5 % 4 != 0 -> uneven blocks.
  weights->quantization.type = kTfLiteBlockwiseQuantizationV2;
  weights->quantization.params = bw_params;

  test_data_.internal_buffer_map[kWeightsIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok());
  // Uneven-block weights are dequantized on host and not shared.
  EXPECT_TRUE(test_data_.shared_tensors.empty());

  const ::ml_drift::ir::IrOp* fc_op = nullptr;
  for (const auto& op : test_data_.ir_model.ops()) {
    if (op->name == ToString(::ml_drift::OperationType::kFullyConnected)) {
      fc_op = op.get();
    }
  }
  ASSERT_NE(fc_op, nullptr);
  const auto& fc_attr =
      std::any_cast<const ::ml_drift::FullyConnectedAttributes&>(fc_op->attr);
  EXPECT_EQ(fc_attr.weights.shape,
            ::ml_drift::OHWI(kOutputChannels, 1, 1, kInputChannels));
}

TEST_F(IrModelBuilderTest, InfersOiTransposedForSharedBlockwiseV2) {
  auto run_case = [&](std::vector<int> weight_dims, std::vector<int> scale_dims,
                      std::vector<int> block_shape_dims,
                      ::ml_drift::BHWC ir_weight_shape,
                      bool expected_oi_transposed) {
    TestDelegateData data;
    TfLiteDelegate del = {};
    del.data_ = &data;
    del.Prepare = TestPrepare;
    del.flags = kTfLiteDelegateFlagsNone;

    data.custom_parsers["test_batched_fc"] = {
        .is_supported =
            [](const TfLiteContext*, const TfLiteNode*,
               const TfLiteRegistration*) { return absl::OkStatus(); },
        .convert =
            [ir_weight_shape](
                const TfLiteContext&, const TfLiteNode& node,
                const TfLiteRegistration&,
                absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId>&
                    tensor_map,
                const IrModelBuilderOptions&,
                ::ml_drift::ir::IrModel& ir_model) {
              const auto w_id = tensor_map[node.inputs->data[1]];
              ir_model.GetMutableTensor(w_id)->desc.SetBHWCShape(
                  ir_weight_shape);
              auto* op = ir_model.add_op();
              op->name =
                  ToString(::ml_drift::OperationType::kFullyConnectedInt2);
              ir_model.AddConsumer(tensor_map[node.inputs->data[0]], op->id);
              ir_model.AddConsumer(w_id, op->id);
              ir_model.SetProducer(tensor_map[node.outputs->data[0]], op->id);
            },
    };

    int num_elems = 1;
    for (int d : weight_dims) num_elems *= d;
    std::vector<uint8_t> w_bytes(num_elems / 4, 0x4E);
    int num_scales = 1;
    for (int d : scale_dims) num_scales *= d;
    std::vector<uint8_t> scale_bytes =
        FloatsToBytes(std::vector<float>(num_scales, 0.5f));

    SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
    builder.SetCustomName("test_batched_fc");
    builder.AddInput(kTfLiteFloat32, {1, 2, 1, 4});
    builder.AddConstInput(kTfLiteInt2, weight_dims, w_bytes);
    builder.AddConstInput(kTfLiteFloat32, scale_dims, scale_bytes);
    builder.AddOutput(kTfLiteFloat32, {1, 2, 1, 8});

    auto interp = builder.Build({0, 1});
    ASSERT_NE(interp, nullptr);
    TfLiteTensor* weights = interp->tensor(1);
    TfLiteQuantizationFree(&weights->quantization);
    auto* bw_params = static_cast<TfLiteBlockwiseQuantizationV2*>(
        malloc(sizeof(TfLiteBlockwiseQuantizationV2)));
    bw_params->scale = 2;
    bw_params->zero_point = kTfLiteOptionalTensor;
    bw_params->block_shape = TfLiteIntArrayCreate(block_shape_dims.size());
    for (size_t d = 0; d < block_shape_dims.size(); ++d) {
      bw_params->block_shape->data[d] = block_shape_dims[d];
    }
    weights->quantization.type = kTfLiteBlockwiseQuantizationV2;
    weights->quantization.params = bw_params;

    data.internal_buffer_map[1] = 77;
    ASSERT_EQ(interp->ModifyGraphWithDelegate(&del), kTfLiteOk);
    ASSERT_EQ(data.shared_tensors.size(), 1);
    EXPECT_EQ(data.shared_tensors.begin()->second.oi_transposed,
              expected_oi_transposed);
  };

  // Non-square [H=2, I=4, O=8] -> OHWI(O=8, H=2, W=1, I=4): true.
  run_case({2, 4, 8}, {2, 1, 8}, {1, 4, 1}, ::ml_drift::BHWC(8, 2, 1, 4),
           /*expected_oi_transposed=*/true);
  // Non-square [H=2, O=8, I=4] -> OHWI(O=8, H=2, W=1, I=4): false.
  run_case({2, 8, 4}, {2, 8, 1}, {1, 1, 4}, ::ml_drift::BHWC(8, 2, 1, 4),
           /*expected_oi_transposed=*/false);
  // 4-D [1, H=2, O=8, I=4] -> OHWI(O=8, H=2, W=1, I=4): false.
  run_case({1, 2, 8, 4}, {1, 2, 8, 1}, {1, 1, 1, 4},
           ::ml_drift::BHWC(8, 2, 1, 4), /*expected_oi_transposed=*/false);
  // Square [H=2, 4, 4] with block_shape [1, 1, 4] -> [H, O, I]: false.
  run_case({2, 4, 4}, {2, 4, 1}, {1, 1, 4}, ::ml_drift::BHWC(4, 2, 1, 4),
           /*expected_oi_transposed=*/false);
  // Square [H=2, 4, 4] with block_shape [1, 4, 1] -> [H, I, O]: true.
  run_case({2, 4, 4}, {2, 1, 4}, {1, 4, 1}, ::ml_drift::BHWC(4, 2, 1, 4),
           /*expected_oi_transposed=*/true);
  // Square [H=2, 4, 4] with uniform block_shape [1, 1, 1] disambiguated via
  // per-channel scale extents: [2, 4, 1] -> [H, O, I] (false),
  // [2, 1, 4] -> [H, I, O] (true).
  run_case({2, 4, 4}, {2, 4, 1}, {1, 1, 1}, ::ml_drift::BHWC(4, 2, 1, 4),
           /*expected_oi_transposed=*/false);
  run_case({2, 4, 4}, {2, 1, 4}, {1, 1, 1}, ::ml_drift::BHWC(4, 2, 1, 4),
           /*expected_oi_transposed=*/true);
  // Ambiguous square [H=2, 4, 4] with block_shape [1, 1, 1] and [2, 4, 4]
  // scales -> default true.
  run_case({2, 4, 4}, {2, 4, 4}, {1, 1, 1}, ::ml_drift::BHWC(4, 2, 1, 4),
           /*expected_oi_transposed=*/true);
  // 2-D [O=8, I=4] (non-batched) -> keeps SharedTfliteTensor default true.
  run_case({8, 4}, {8, 1}, {1, 4}, ::ml_drift::BHWC(8, 1, 1, 4),
           /*expected_oi_transposed=*/true);
}

TEST_F(IrModelBuilderTest, ForcesDequantForSharedQuantizedConstReduceInput) {
  constexpr int kInputIndex = 0;
  constexpr int kGlobalId = 55;
  model_ = std::make_unique<SingleOpInterpreterBuilder>(kTfLiteBuiltinReduceMax,
                                                        /*version=*/1);
  weights_data_.assign(1 * 4 * 1 * 32, 1);
  model_->AddConstInput(kTfLiteInt8, {1, 4, 1, 32}, weights_data_);
  const int32_t axis = 2;
  bias_data_.assign(reinterpret_cast<const uint8_t*>(&axis),
                    reinterpret_cast<const uint8_t*>(&axis + 1));
  model_->AddConstInput(kTfLiteInt32, {1}, bias_data_);
  model_->AddOutput(kTfLiteInt8, {1, 4, 32});

  auto* params = reinterpret_cast<TfLiteReducerParams*>(
      calloc(1, sizeof(TfLiteReducerParams)));
  params->keep_dims = false;
  model_->SetParameters(params);

  interpreter_ = model_->Build();
  ASSERT_NE(interpreter_, nullptr);
  test_data_.options.apply_model_transformations = false;
  test_data_.internal_buffer_map[kInputIndex] = kGlobalId;

  ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);
  EXPECT_TRUE(test_data_.status.ok()) << test_data_.status;
  ASSERT_EQ(test_data_.shared_tensors.size(), 1);
  EXPECT_TRUE(test_data_.shared_tensors.begin()->second.dequant_forced);

  ASSERT_EQ(test_data_.ir_model.ops().size(), 2);
  const ::ml_drift::ir::IrOp* reduce_op = test_data_.ir_model.op(0);
  const ::ml_drift::ir::IrOp* reshape_op = test_data_.ir_model.op(1);
  EXPECT_EQ(reduce_op->name,
            ToString(::ml_drift::OperationType::kReduceMaximum));
  EXPECT_EQ(reshape_op->name, ToString(::ml_drift::OperationType::kReshape));
  ASSERT_EQ(reduce_op->outputs.size(), 1);
  EXPECT_EQ(
      test_data_.ir_model.tensor(reduce_op->outputs[0])->desc.GetDataType(),
      ::ml_drift::DataType::kFloat32);
}

TEST(IrModelBuilderFp16QuantizedTest,
     KeepsFp16ForInternalAffineQuantizedActivationBetweenFp16Boundaries) {
  // Build a 3-op subgraph: QUANTIZE(fp16 -> int8) -> RESHAPE(int8 -> int8)
  // -> DEQUANTIZE(int8 -> fp16), with only the outer fp16 tensors as partition
  // inputs/outputs.
  struct RaiiSubgraph {
    struct NodePair {
      TfLiteNode node = {};
      TfLiteRegistration reg = {};
    };
    std::vector<TfLiteIntArray*> int_arrays;
    std::vector<TfLiteFloatArray*> float_arrays;
    std::vector<TfLiteAffineQuantization*> quants;
    TfLiteTensor tensors[4] = {};
    NodePair nodes[3];

    ~RaiiSubgraph() {
      for (TfLiteIntArray* arr : int_arrays) TfLiteIntArrayFree(arr);
      for (TfLiteFloatArray* arr : float_arrays) TfLiteFloatArrayFree(arr);
      for (TfLiteAffineQuantization* q : quants) std::free(q);
    }

    TfLiteIntArray* MakeIntArray(std::initializer_list<int> values) {
      TfLiteIntArray* arr = TfLiteIntArrayCreate(values.size());
      int i = 0;
      for (int v : values) arr->data[i++] = v;
      int_arrays.push_back(arr);
      return arr;
    }

    TfLiteAffineQuantization* MakeQuant(float scale) {
      auto* q = static_cast<TfLiteAffineQuantization*>(
          std::calloc(1, sizeof(TfLiteAffineQuantization)));
      q->scale = TfLiteFloatArrayCreate(1);
      q->scale->data[0] = scale;
      float_arrays.push_back(q->scale);
      q->zero_point = MakeIntArray({0});
      quants.push_back(q);
      return q;
    }
  };

  RaiiSubgraph g;
  TfLiteIntArray* dims_in = g.MakeIntArray({1, 1, 2, 4});
  TfLiteIntArray* dims_mid = g.MakeIntArray({1, 2, 1, 4});

  g.tensors[0].type = kTfLiteFloat16;
  g.tensors[0].dims = dims_in;
  g.tensors[0].allocation_type = kTfLiteArenaRw;

  g.tensors[1].type = kTfLiteInt8;
  g.tensors[1].dims = dims_in;
  g.tensors[1].allocation_type = kTfLiteArenaRw;
  g.tensors[1].quantization = {kTfLiteAffineQuantization, g.MakeQuant(0.05f)};

  g.tensors[2].type = kTfLiteInt8;
  g.tensors[2].dims = dims_mid;
  g.tensors[2].allocation_type = kTfLiteArenaRw;
  g.tensors[2].quantization = {kTfLiteAffineQuantization, g.MakeQuant(0.05f)};

  g.tensors[3].type = kTfLiteFloat16;
  g.tensors[3].dims = dims_mid;
  g.tensors[3].allocation_type = kTfLiteArenaRw;

  g.nodes[0].node.inputs = g.MakeIntArray({0});
  g.nodes[0].node.outputs = g.MakeIntArray({1});
  g.nodes[0].reg.builtin_code = kTfLiteBuiltinQuantize;

  TfLiteReshapeParams reshape_params = {};
  reshape_params.num_dimensions = 4;
  reshape_params.shape[0] = 1;
  reshape_params.shape[1] = 2;
  reshape_params.shape[2] = 1;
  reshape_params.shape[3] = 4;
  g.nodes[1].node.inputs = g.MakeIntArray({1});
  g.nodes[1].node.outputs = g.MakeIntArray({2});
  g.nodes[1].node.builtin_data = &reshape_params;
  g.nodes[1].reg.builtin_code = kTfLiteBuiltinReshape;

  g.nodes[2].node.inputs = g.MakeIntArray({2});
  g.nodes[2].node.outputs = g.MakeIntArray({3});
  g.nodes[2].reg.builtin_code = kTfLiteBuiltinDequantize;

  TfLiteContext context = {};
  context.tensors = g.tensors;
  context.tensors_size = 4;
  context.impl_ = g.nodes;
  context.GetNodeAndRegistration = [](TfLiteContext* ctx, int node_index,
                                      TfLiteNode** node,
                                      TfLiteRegistration** reg) {
    auto* arr = static_cast<RaiiSubgraph::NodePair*>(ctx->impl_);
    *node = &arr[node_index].node;
    *reg = &arr[node_index].reg;
    return kTfLiteOk;
  };

  TfLiteDelegateParams delegate_params = {};
  delegate_params.nodes_to_replace = g.MakeIntArray({0, 1, 2});
  delegate_params.input_tensors = g.MakeIntArray({0});
  delegate_params.output_tensors = g.MakeIntArray({3});

  IrModelBuilderOptions options;
  options.apply_model_transformations = false;
  std::unique_ptr<::ml_drift::ir::IrModel> model(
      BuildIrModel(context, delegate_params, options));
  ASSERT_NE(model, nullptr);

  // No redundant CAST ops should be emitted between FP16 and the internal
  // affine-quantized tensors, and every tensor in the chain should be FP16.
  int op_count = 0;
  for (const auto& op : model->ops()) {
    if (!op) continue;
    ++op_count;
    EXPECT_NE(op->name, ToString(::ml_drift::OperationType::kCast));
  }
  EXPECT_EQ(op_count, 3);
  int tensor_count = 0;
  for (const auto& tensor : model->tensors()) {
    if (!tensor) continue;
    ++tensor_count;
    EXPECT_EQ(tensor->desc.GetDataType(), ::ml_drift::DataType::kFloat16);
  }
  EXPECT_EQ(tensor_count, 4);
}

TEST(IrModelBuilderFp16QuantizedTest,
     FallsBackToFloat32AndHandlesSharedAndExternalBufferMaps) {
  struct FcSubgraph {
    struct NodePair {
      TfLiteNode node = {};
      TfLiteRegistration reg = {};
    };
    std::vector<TfLiteIntArray*> int_arrays;
    std::vector<TfLiteFloatArray*> float_arrays;
    std::vector<TfLiteAffineQuantization*> quants;
    TfLiteTensor tensors[5] = {};
    NodePair nodes[3];
    TfLiteFullyConnectedParams fc_params = {};

    ~FcSubgraph() {
      for (TfLiteIntArray* arr : int_arrays) TfLiteIntArrayFree(arr);
      for (TfLiteFloatArray* arr : float_arrays) TfLiteFloatArrayFree(arr);
      for (TfLiteAffineQuantization* q : quants) std::free(q);
    }

    TfLiteIntArray* MakeIntArray(std::initializer_list<int> values) {
      TfLiteIntArray* arr = TfLiteIntArrayCreate(values.size());
      int i = 0;
      for (int v : values) arr->data[i++] = v;
      int_arrays.push_back(arr);
      return arr;
    }

    TfLiteAffineQuantization* MakeQuant(float scale) {
      auto* q = static_cast<TfLiteAffineQuantization*>(
          std::calloc(1, sizeof(TfLiteAffineQuantization)));
      q->scale = TfLiteFloatArrayCreate(1);
      q->scale->data[0] = scale;
      float_arrays.push_back(q->scale);
      q->zero_point = MakeIntArray({0});
      quants.push_back(q);
      return q;
    }

    std::unique_ptr<::ml_drift::ir::IrModel> Run(
        TfLiteType boundary_type, float act_scale,
        const TensorIndexToBufferIdMap* shared_map,
        const TensorIndexToExternalBufferIdMap* external_map) {
      TfLiteIntArray* act_dims = MakeIntArray({1, 4});
      TfLiteIntArray* weight_dims = MakeIntArray({4, 4});

      tensors[0].type = boundary_type;
      tensors[0].dims = act_dims;
      tensors[0].allocation_type = kTfLiteArenaRw;

      tensors[1].type = kTfLiteInt8;
      tensors[1].dims = act_dims;
      tensors[1].allocation_type = kTfLiteArenaRw;
      tensors[1].quantization = {kTfLiteAffineQuantization,
                                 MakeQuant(act_scale)};

      // Non-const INT8 weight with sub-FP16 scale: if not recognized as shared
      // via either buffer map, it taints the FC activations to FP32.
      tensors[2].type = kTfLiteInt8;
      tensors[2].dims = weight_dims;
      tensors[2].allocation_type = kTfLiteArenaRw;
      tensors[2].quantization = {kTfLiteAffineQuantization,
                                 MakeQuant(0.00001f)};

      tensors[3].type = kTfLiteInt8;
      tensors[3].dims = act_dims;
      tensors[3].allocation_type = kTfLiteArenaRw;
      tensors[3].quantization = {kTfLiteAffineQuantization,
                                 MakeQuant(act_scale)};

      tensors[4].type = boundary_type;
      tensors[4].dims = act_dims;
      tensors[4].allocation_type = kTfLiteArenaRw;

      nodes[0].node.inputs = MakeIntArray({0});
      nodes[0].node.outputs = MakeIntArray({1});
      nodes[0].reg.builtin_code = kTfLiteBuiltinQuantize;

      nodes[1].node.inputs = MakeIntArray({1, 2});
      nodes[1].node.outputs = MakeIntArray({3});
      nodes[1].node.builtin_data = &fc_params;
      nodes[1].reg.builtin_code = kTfLiteBuiltinFullyConnected;

      nodes[2].node.inputs = MakeIntArray({3});
      nodes[2].node.outputs = MakeIntArray({4});
      nodes[2].reg.builtin_code = kTfLiteBuiltinDequantize;

      TfLiteContext context = {};
      context.tensors = tensors;
      context.tensors_size = 5;
      context.impl_ = nodes;
      context.GetNodeAndRegistration = [](TfLiteContext* ctx, int node_index,
                                          TfLiteNode** node,
                                          TfLiteRegistration** reg) {
        auto* arr = static_cast<FcSubgraph::NodePair*>(ctx->impl_);
        *node = &arr[node_index].node;
        *reg = &arr[node_index].reg;
        return kTfLiteOk;
      };

      TfLiteDelegateParams delegate_params = {};
      delegate_params.nodes_to_replace = MakeIntArray({0, 1, 2});
      delegate_params.input_tensors = MakeIntArray({0});
      delegate_params.output_tensors = MakeIntArray({4});

      IrModelBuilderOptions options;
      options.apply_model_transformations = false;
      SharedConstTensorsMap shared_tensors;
      return std::unique_ptr<::ml_drift::ir::IrModel>(
          BuildIrModel(context, delegate_params, options,
                       /*custom_parsers=*/nullptr, &shared_tensors, shared_map,
                       external_map));
    }
  };

  // Fallback to FP32 when weight is neither shared nor constant (tiny scale
  // taints the component).
  {
    FcSubgraph g;
    auto model = g.Run(kTfLiteFloat16, /*act_scale=*/0.05f,
                       /*shared_map=*/nullptr, /*external_map=*/nullptr);
    ASSERT_NE(model, nullptr);
    int fp32_quant_tensors = 0;
    for (const auto& tensor : model->tensors()) {
      if (tensor && tensor->quant_params.has_value() &&
          tensor->desc.GetDataType() == ::ml_drift::DataType::kFloat32) {
        ++fp32_quant_tensors;
      }
    }
    EXPECT_EQ(fp32_quant_tensors, 3);
  }

  // Shared buffer map only: non-const INT8 weight is recognized as shared, so
  // both internal quantized activations stay FP16 without casts.
  {
    FcSubgraph g;
    TensorIndexToBufferIdMap shared_map = {{2, 100}};
    auto model = g.Run(kTfLiteFloat16, /*act_scale=*/0.05f, &shared_map,
                       /*external_map=*/nullptr);
    ASSERT_NE(model, nullptr);
    int fp16_quant_tensors = 0;
    for (const auto& op : model->ops()) {
      if (op) {
        EXPECT_NE(op->name, ToString(::ml_drift::OperationType::kCast));
      }
    }
    for (const auto& tensor : model->tensors()) {
      if (tensor && tensor->quant_params.has_value()) {
        EXPECT_EQ(tensor->desc.GetDataType(), ::ml_drift::DataType::kFloat16);
        ++fp16_quant_tensors;
      }
    }
    EXPECT_EQ(fp16_quant_tensors, 2);
  }

  // External buffer map only: non-const INT8 weight is recognized as shared, so
  // both internal quantized activations stay FP16 without casts.
  {
    FcSubgraph g;
    TensorIndexToExternalBufferIdMap external_map = {{2, 200}};
    auto model = g.Run(kTfLiteFloat16, /*act_scale=*/0.05f,
                       /*shared_map=*/nullptr, &external_map);
    ASSERT_NE(model, nullptr);
    int fp16_quant_tensors = 0;
    for (const auto& op : model->ops()) {
      if (op) {
        EXPECT_NE(op->name, ToString(::ml_drift::OperationType::kCast));
      }
    }
    for (const auto& tensor : model->tensors()) {
      if (tensor && tensor->quant_params.has_value()) {
        EXPECT_EQ(tensor->desc.GetDataType(), ::ml_drift::DataType::kFloat16);
        ++fp16_quant_tensors;
      }
    }
    EXPECT_EQ(fp16_quant_tensors, 2);
  }
}

}  // namespace
}  // namespace litert::ml_drift::ir
