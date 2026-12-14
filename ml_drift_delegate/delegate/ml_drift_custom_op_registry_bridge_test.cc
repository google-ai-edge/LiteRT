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

#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry_bridge.h"

#include <any>
#include <cstdint>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/op_api.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {
namespace {

constexpr char kOpName[] = "my_op";

class NoAttrsOp : public ::ml_drift::OpBase<NoAttrsOp> {
 public:
  absl::Status Build(::ml_drift::GpuModelBuilder& graph,
                     const std::vector<::ml_drift::TensorHandle>& inputs,
                     Attrs& attrs,
                     std::vector<::ml_drift::TensorHandle>& outputs) const {
    return absl::OkStatus();
  }
};

// A node with one input and one output over three tensors. Tensors 0 and 1
// are runtime tensors and tensor 2 is constant.
class BridgeTest : public ::testing::Test {
 protected:
  BridgeTest() : tensors_(3) {
    for (TfLiteTensor& tensor : tensors_) {
      tensor = {};
      tensor.allocation_type = kTfLiteArenaRw;
    }
    tensors_[2].allocation_type = kTfLiteMmapRo;
    context_.tensors = tensors_.data();
    context_.tensors_size = tensors_.size();
    node_.inputs = TfLiteIntArrayCreate(1);
    node_.outputs = TfLiteIntArrayCreate(1);
    node_.inputs->data[0] = 0;
    node_.outputs->data[0] = 1;
  }

  ~BridgeTest() override {
    TfLiteIntArrayFree(node_.inputs);
    TfLiteIntArrayFree(node_.outputs);
  }

  // Returns the parser that the bridge adds for `kOpName`.
  ir::CustomIrOpParser& AddParser(
      MlDriftCustomOpRegistry::OpOptions options = {}) {
    EXPECT_TRUE(registry_.Register<NoAttrsOp>(kOpName, options).ok());
    AddMlDriftCustomOpParsers(&registry_, &parsers_);
    return parsers_.at(kOpName);
  }

  MlDriftCustomOpRegistry registry_;
  ir::CustomIrOpMap parsers_;
  std::vector<TfLiteTensor> tensors_;
  TfLiteContext context_ = {};
  TfLiteNode node_ = {};
  TfLiteRegistration registration_ = {};
};

TEST_F(BridgeTest, NullRegistryAddsNothing) {
  AddMlDriftCustomOpParsers(nullptr, &parsers_);
  EXPECT_TRUE(parsers_.empty());
}

TEST_F(BridgeTest, AcceptsNodeWithRuntimeTensors) {
  EXPECT_TRUE(AddParser().is_supported(&context_, &node_, &registration_).ok());
}

TEST_F(BridgeTest, RejectsConstantInput) {
  node_.inputs->data[0] = 2;
  EXPECT_EQ(AddParser().is_supported(&context_, &node_, &registration_).code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(BridgeTest, RejectsOmittedInput) {
  node_.inputs->data[0] = kTfLiteOptionalTensor;
  EXPECT_EQ(AddParser().is_supported(&context_, &node_, &registration_).code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(BridgeTest, RejectsOmittedOutput) {
  node_.outputs->data[0] = kTfLiteOptionalTensor;
  EXPECT_EQ(AddParser().is_supported(&context_, &node_, &registration_).code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(BridgeTest, RejectsNodeWhenAttrReaderFails) {
  ir::CustomIrOpParser& parser =
      AddParser({.read_attrs = [](absl::Span<const uint8_t>)
                     -> absl::StatusOr<::ml_drift::OpAttrs> {
        return absl::InvalidArgumentError("Rejected by the test.");
      }});
  EXPECT_EQ(parser.is_supported(&context_, &node_, &registration_).code(),
            absl::StatusCode::kInvalidArgument);
}

TEST_F(BridgeTest, ReplacesExistingParserOnNameCollision) {
  bool existing_called = false;
  parsers_[kOpName] = ir::CustomIrOpParser{
      .is_supported =
          [&existing_called](const TfLiteContext*, const TfLiteNode*,
                             const TfLiteRegistration*) {
            existing_called = true;
            return absl::UnimplementedError("The existing parser.");
          },
  };
  ASSERT_TRUE(registry_.Register<NoAttrsOp>(kOpName).ok());
  AddMlDriftCustomOpParsers(&registry_, &parsers_);

  // The parser of the registered operator accepts the node. The existing
  // parser, which rejects it, is no longer consulted.
  EXPECT_TRUE(parsers_.at(kOpName)
                  .is_supported(&context_, &node_, &registration_)
                  .ok());
  EXPECT_FALSE(existing_called);
}

TEST_F(BridgeTest, ConvertsNodeToPrefixedOpWithRegistryEntry) {
  ir::CustomIrOpParser& parser = AddParser();

  ::ml_drift::ir::IrModel ir_model;
  const ::ml_drift::BHWC shape(1, 2, 3, 5);
  absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId> tensor_map;
  tensor_map[0] =
      ir_model.add_tensor(::ml_drift::DataType::kFloat32, shape)->id;
  tensor_map[1] =
      ir_model.add_tensor(::ml_drift::DataType::kFloat32, shape)->id;

  parser.convert(context_, node_, registration_, tensor_map,
                 ir::IrModelBuilderOptions{}, ir_model);

  ASSERT_EQ(ir_model.ops().size(), 1);
  const ::ml_drift::ir::IrOp* op = ir_model.ops()[0].get();
  ASSERT_NE(op, nullptr);
  // The registered name must not be used as it is, because graph passes match
  // built-in IR operations by name.
  EXPECT_EQ(op->name, "registered_custom_op.my_op");
  const auto* custom_op = std::any_cast<RegisteredMlDriftCustomOp>(&op->attr);
  ASSERT_NE(custom_op, nullptr);
  EXPECT_EQ(custom_op->entry, registry_.Find(kOpName));
  EXPECT_EQ(ir_model.tensor(tensor_map[1])->producer, op->id);
  EXPECT_TRUE(ir_model.tensor(tensor_map[0])->consumers.contains(op->id));
}

}  // namespace
}  // namespace litert::ml_drift
