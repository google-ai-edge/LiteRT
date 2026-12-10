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

#include "ml_drift_delegate/delegate/composite/rms_norm_flatten.h"

#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::Value;

Value* NewValue(GraphFloat32& graph, const BHWC& shape) {
  Value* v = graph.NewValue();
  v->tensor.type = DataType::kFloat32;
  v->tensor.shape = shape;
  return v;
}

Node* AddRmsNorm(GraphFloat32& graph, Value* in, Value* out, int scale_size) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kRmsNorm);
  RmsNormAttributes attr;
  attr.epsilon = 1e-6f;
  Tensor<Linear, DataType::kFloat32> scale;
  scale.shape = Linear(scale_size);
  scale.data.assign(scale_size, 1.0f);
  attr.scale = scale;
  node->operation.attributes = attr;
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

Node* AddReshape(GraphFloat32& graph, Value* in, Value* out) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kReshape);
  ReshapeAttributes attr;
  attr.new_shape = out->tensor.shape;
  node->operation.attributes = attr;
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

Node* AddAbs(GraphFloat32& graph, Value* in, Value* out) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kAbs);
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

Node* AddConsumerNode(GraphFloat32& graph, Value* in) {
  return AddAbs(graph, in, NewValue(graph, in->tensor.shape));
}

// The Qwen4 hyper-connection norm: [T, 4, 2048] -> RMS_NORM -> RESHAPE to
// [T, 8192], read by one op.
struct Pattern {
  GraphFloat32 graph;
  Value* x;
  Value* m;
  Value* out;
  Node* norm;
};

void BuildPattern(Pattern& p, BHWC x_shape = BHWC(64, 1, 4, 2048),
                  BHWC out_shape = BHWC(64, 1, 1, 8192),
                  int scale_size = 2048) {
  Value* in = NewValue(p.graph, x_shape);
  p.x = NewValue(p.graph, x_shape);
  p.m = NewValue(p.graph, x_shape);
  p.out = NewValue(p.graph, out_shape);
  AddAbs(p.graph, in, p.x);
  p.norm = AddRmsNorm(p.graph, p.x, p.m, scale_size);
  AddReshape(p.graph, p.m, p.out);
  AddConsumerNode(p.graph, p.out);
}

void ExpectFused(Pattern& p) {
  const auto m_id = p.m->id;
  ASSERT_TRUE(FuseRmsNormFlatten(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), 3u);
  EXPECT_EQ(p.norm->operation.type, kRmsNormFlattenType);
  EXPECT_EQ(p.graph.GetValue(m_id), nullptr);
  const auto inputs = p.graph.FindInputs(p.norm->id);
  ASSERT_EQ(inputs.size(), 1u);
  EXPECT_EQ(inputs[0]->id, p.x->id);
  const auto outputs = p.graph.FindOutputs(p.norm->id);
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(outputs[0]->id, p.out->id);
}

void ExpectUnchanged(Pattern& p) {
  const auto nodes = p.graph.nodes().size();
  ASSERT_TRUE(FuseRmsNormFlatten(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes);
  EXPECT_EQ(p.norm->operation.type, ToString(OperationType::kRmsNorm));
}

TEST(FuseRmsNormFlattenTest, FusesNormAndReshape) {
  Pattern p;
  BuildPattern(p);
  ExpectFused(p);
}

TEST(FuseRmsNormFlattenTest, FusesReshapeToOneRowOfTokens) {
  // [T, 4, 2048] -> [1, T, 8192]: the tokens move from the batch to the width.
  Pattern p;
  BuildPattern(p, BHWC(64, 1, 4, 2048), BHWC(1, 1, 64, 8192));
  ExpectFused(p);
}

TEST(FuseRmsNormFlattenTest, SkipsReshapeThatKeepsTheChannels) {
  // [T, 4, 2048] -> [4 T, 2048] does not merge the groups into the channels.
  Pattern p;
  BuildPattern(p, BHWC(64, 1, 4, 2048), BHWC(256, 1, 1, 2048));
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsWhenChannelsAreNotWholeSlices) {
  Pattern p;
  BuildPattern(p, BHWC(64, 1, 4, 6), BHWC(64, 1, 1, 24), /*scale_size=*/6);
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsZeroChannels) {
  Pattern p;
  BuildPattern(p, BHWC(1, 1, 4, 0), BHWC(1, 1, 1, 0), /*scale_size=*/0);
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsWhenScaleDoesNotMatchChannels) {
  Pattern p;
  BuildPattern(p, BHWC(64, 1, 4, 2048), BHWC(64, 1, 1, 8192),
               /*scale_size=*/8192);
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsWhenNormOutputIsShared) {
  Pattern p;
  BuildPattern(p);
  AddConsumerNode(p.graph, p.m);
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsExportedValues) {
  for (int which = 0; which < 4; ++which) {
    Pattern p;
    BuildPattern(p);
    switch (which) {
      case 0:
        p.m->tensor.is_variable_input = true;
        break;
      case 1:
        p.graph.AddKnownGraphOutput(p.m);
        break;
      case 2:
        p.out->tensor.is_variable_input = true;
        break;
      case 3:
        p.graph.AddKnownGraphOutput(p.out);
        break;
    }
    ExpectUnchanged(p);
  }
}

TEST(FuseRmsNormFlattenTest, SkipsReshapeWhoseAttributeDiffersFromItsOutput) {
  Pattern p;
  BuildPattern(p);
  Node* reshape = p.graph.FindProducer(p.out->id);
  ReshapeAttributes attr;
  attr.new_shape = BHWC(1, 1, 64, 8192);
  reshape->operation.attributes = attr;
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsReshapeThatSplitsRowsUnevenly) {
  // 6 rows cannot become 4 rows of one token each, though 6 / 4 == 1.
  Pattern p;
  BuildPattern(p, BHWC(6, 1, 4, 8), BHWC(4, 1, 1, 32), /*scale_size=*/8);
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsNormWithoutRmsNormAttributes) {
  Pattern p;
  BuildPattern(p);
  p.norm->operation.attributes = ReshapeAttributes();
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsReshapeWithoutReshapeAttributes) {
  Pattern p;
  BuildPattern(p);
  p.graph.FindProducer(p.out->id)->operation.attributes = RmsNormAttributes();
  ExpectUnchanged(p);
}

TEST(FuseRmsNormFlattenTest, SkipsReshapeWithTwoInputs) {
  Pattern p;
  BuildPattern(p);
  Value* shape = NewValue(p.graph, BHWC(1, 1, 1, 4));
  p.graph.AddConsumer(p.graph.FindProducer(p.out->id)->id, shape->id);
  ExpectUnchanged(p);
}

TEST(CreateRmsNormFlattenFromNodeTest, RejectsNullModelBuilder) {
  Pattern p;
  BuildPattern(p);
  ExpectFused(p);
  EXPECT_EQ(CreateRmsNormFlattenFromNode(p.graph.FindInputs(p.norm->id),
                                         p.graph.FindOutputs(p.norm->id),
                                         *p.norm, /*model_builder=*/nullptr)
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(CreateRmsNormFlattenFromNodeTest, RejectsNullValues) {
  Pattern p;
  BuildPattern(p);
  ExpectFused(p);
  GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  GpuModelBuilder builder(gpu_info, {});
  EXPECT_EQ(CreateRmsNormFlattenFromNode({nullptr},
                                         p.graph.FindOutputs(p.norm->id),
                                         *p.norm, &builder)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(CreateRmsNormFlattenFromNode(p.graph.FindInputs(p.norm->id),
                                         {nullptr}, *p.norm, &builder)
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(CreateRmsNormFlattenFromNodeTest, RejectsOutputOfAnotherType) {
  Pattern p;
  BuildPattern(p);
  ExpectFused(p);
  p.out->tensor.type = DataType::kFloat16;
  GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  GpuModelBuilder builder(gpu_info, {});
  EXPECT_EQ(CreateRmsNormFlattenFromNode(p.graph.FindInputs(p.norm->id),
                                         p.graph.FindOutputs(p.norm->id),
                                         *p.norm, &builder)
                .code(),
            absl::StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace litert::ml_drift
