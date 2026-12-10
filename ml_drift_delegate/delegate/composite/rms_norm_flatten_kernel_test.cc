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

#include <cmath>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/rms_norm_flatten.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorStorageType;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using ::testing::Combine;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

struct Case {
  BHWC x_shape;
  BHWC out_shape;
  bool with_scale;
  bool with_bias;
};

Value* AddGraphValue(GraphFloat32* graph, DataType dtype, const BHWC& shape) {
  Value* v = graph->NewValue();
  v->tensor.type = dtype;
  v->tensor.shape = shape;
  return v;
}

// Builds x -> RMS_NORM -> RESHAPE -> out, fuses it, lowers it through
// LiteRtOpSelector into a GPU model, runs the model and compares the output
// with RMS normalization of each group of C channels computed on the CPU,
// followed by the scale and bias of each channel.
absl::Status RunRmsNormFlattenTest(::ml_drift::TestExecutionEnvironment& env,
                                   CalculationsPrecision precision,
                                   TensorStorageType storage, const Case& c) {
  const DataType dtype = precision == CalculationsPrecision::kF16
                             ? DataType::kFloat16
                             : DataType::kFloat32;
  const BHWC& xs = c.x_shape;
  const int groups = xs.w;
  const int channels = xs.c;
  const int tokens = xs.b * xs.h;
  const float epsilon = 1e-6f;

  std::vector<float> x_data(xs.DimensionsProduct());
  for (int i = 0; i < static_cast<int>(x_data.size()); ++i) {
    x_data[i] = 0.125f * static_cast<float>((i * 37) % 17 - 8) +
                0.25f * static_cast<float>((i / channels) % 3);
  }
  ::ml_drift::Tensor<Linear, DataType::kFloat32> scale;
  scale.shape = Linear(channels);
  ::ml_drift::Tensor<Linear, DataType::kFloat32> bias;
  bias.shape = Linear(channels);
  for (int i = 0; i < channels; ++i) {
    scale.data.push_back(0.5f + 0.0625f * static_cast<float>(i % 11));
    bias.data.push_back(0.03125f * static_cast<float>(i % 5 - 2));
  }

  GraphFloat32 graph;
  Value* x = AddGraphValue(&graph, dtype, xs);
  Value* m = AddGraphValue(&graph, dtype, xs);
  Value* out = AddGraphValue(&graph, dtype, c.out_shape);
  Node* norm = graph.NewNode();
  norm->operation.type = ToString(OperationType::kRmsNorm);
  RmsNormAttributes norm_attr;
  norm_attr.epsilon = epsilon;
  if (c.with_scale) norm_attr.scale = scale;
  if (c.with_bias) norm_attr.bias = bias;
  norm->operation.attributes = norm_attr;
  graph.AddConsumer(norm->id, x->id);
  graph.SetProducer(norm->id, m->id);
  Node* reshape = graph.NewNode();
  reshape->operation.type = ToString(OperationType::kReshape);
  ReshapeAttributes reshape_attr;
  reshape_attr.new_shape = c.out_shape;
  reshape->operation.attributes = reshape_attr;
  graph.AddConsumer(reshape->id, m->id);
  graph.SetProducer(reshape->id, out->id);

  // The pass does not fuse a graph output, so out has a consumer while the
  // pass runs and becomes the model's output after it.
  Value* consumer_out = AddGraphValue(&graph, dtype, c.out_shape);
  Node* consumer = graph.NewNode();
  consumer->operation.type = ToString(OperationType::kAbs);
  graph.AddConsumer(consumer->id, out->id);
  graph.SetProducer(consumer->id, consumer_out->id);
  ABSL_RETURN_IF_ERROR(FuseRmsNormFlatten(&graph));
  EXPECT_EQ(norm->operation.type, kRmsNormFlattenType);
  ABSL_RETURN_IF_ERROR(graph.DeleteNode(consumer->id));
  ABSL_RETURN_IF_ERROR(graph.DeleteValue(consumer_out->id));
  EXPECT_EQ(graph.nodes().size(), 1u);

  const GpuInfo& gpu_info = env.GetGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = precision;
  create_info.storage_type = storage;
  absl::flat_hash_map<ValueId, TensorDescriptor> runtime_tensors;
  for (const Value* v : graph.values()) {
    TensorDescriptor desc(v->tensor.type, storage,
                          v->tensor.shape.b == 1 ? ::ml_drift::Layout::kHWC
                                                 : ::ml_drift::Layout::kBHWC);
    ABSL_RETURN_IF_ERROR(
        desc.UpdateToSupportedStorageType(gpu_info, v->tensor.shape));
    desc.SetBHWCShape(v->tensor.shape);
    runtime_tensors[v->id] = std::move(desc);
  }
  GpuModelBuilder builder(gpu_info, {.storage = storage},
                          std::move(runtime_tensors),
                          absl::flat_hash_map<ValueId, TensorDescriptor>());
  LiteRtOpSelector selector(&create_info, &gpu_info);
  const std::vector<Value*> ins = graph.FindInputs(norm->id);
  const std::vector<Value*> outs = graph.FindOutputs(norm->id);
  ::ml_drift::OperationDef op_def;
  for (const Value* in : ins) {
    ABSL_ASSIGN_OR_RETURN(auto th, builder.GetTensor(in->id));
    op_def.src_tensors.push_back(th.tensor_desc);
  }
  for (const Value* o : outs) {
    ABSL_ASSIGN_OR_RETURN(auto th, builder.GetTensor(o->id));
    op_def.dst_tensors.push_back(th.tensor_desc);
  }
  ABSL_RETURN_IF_ERROR(
      selector.GPUOperationFromNode(op_def, ins, outs, *norm, &builder));

  GpuModel gpu_model;
  ABSL_RETURN_IF_ERROR(builder.GetGpuModel(std::vector<ValueId>{x->id},
                                           std::vector<ValueId>{out->id},
                                           &gpu_model));

  ::ml_drift::TensorFloat32 src_cpu;
  src_cpu.shape = xs;
  src_cpu.data = x_data;
  ::ml_drift::TensorFloat32 dst_cpu;
  dst_cpu.shape = c.out_shape;
  dst_cpu.data.resize(c.out_shape.DimensionsProduct());
  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(
      {src_cpu}, std::vector<::ml_drift::TensorFloat32*>{&dst_cpu},
      &gpu_model));

  // Group g of token t is row t * G + g of x and channels g * C .. g * C + C
  // - 1 of row t of out.
  std::vector<float> expected(dst_cpu.data.size());
  for (int t = 0; t < tokens; ++t) {
    for (int g = 0; g < groups; ++g) {
      const int row = (t * groups + g) * channels;
      double sum_sq = 0.0;
      for (int i = 0; i < channels; ++i) {
        sum_sq += double{x_data[row + i]} * x_data[row + i];
      }
      const double inv = 1.0 / std::sqrt(sum_sq / channels + epsilon);
      for (int i = 0; i < channels; ++i) {
        double y = x_data[row + i] * inv;
        if (c.with_scale) y *= scale.data[i];
        if (c.with_bias) y += bias.data[i];
        expected[(t * groups + g) * channels + i] = static_cast<float>(y);
      }
    }
  }
  const float tol = precision == CalculationsPrecision::kF32 ? 1e-4f : 2e-2f;
  EXPECT_THAT(dst_cpu.data, Pointwise(FloatNear(tol), expected));
  return absl::OkStatus();
}

class RmsNormFlattenKernelTest : public ::ml_drift::FloatTest {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type)) {
      GTEST_SKIP() << "Unsupported data type: "
                   << ::ml_drift::ToString(data_type)
                   << " storage type: " << ::ml_drift::ToString(storage());
    }
  }
};

TEST_P(RmsNormFlattenKernelTest, TokensInHeightWithScaleAndBias) {
  ASSERT_OK(RunRmsNormFlattenTest(
      *exec_env, precision(), storage(),
      {BHWC(1, 3, 4, 8), BHWC(1, 3, 1, 32), /*with_scale=*/true,
       /*with_bias=*/true}));
}

TEST_P(RmsNormFlattenKernelTest, TokensMoveToWidthWithScale) {
  ASSERT_OK(RunRmsNormFlattenTest(
      *exec_env, precision(), storage(),
      {BHWC(1, 2, 2, 64), BHWC(1, 1, 2, 128), /*with_scale=*/true,
       /*with_bias=*/false}));
}

TEST_P(RmsNormFlattenKernelTest, BatchedInputAndOutputWithBias) {
  ASSERT_OK(RunRmsNormFlattenTest(
      *exec_env, precision(), storage(),
      {BHWC(3, 1, 2, 16), BHWC(3, 1, 1, 32), /*with_scale=*/false,
       /*with_bias=*/true}));
}

// Wide groups, for which ML Drift's RMS normalization reduces each row with
// several threads.
TEST_P(RmsNormFlattenKernelTest, WideGroupsReducedByAWorkGroup) {
  ASSERT_OK(RunRmsNormFlattenTest(
      *exec_env, precision(), storage(),
      {BHWC(2, 1, 4, 2048), BHWC(2, 1, 1, 8192), /*with_scale=*/true,
       /*with_bias=*/false}));
}

INSTANTIATE_TEST_SUITE_P(
    RmsNormFlattenKernelTestSuite, RmsNormFlattenKernelTest,
    Combine(
        ValuesIn({CalculationsPrecision::kF32, CalculationsPrecision::kF16}),
        ValuesIn({TensorStorageType::kBuffer, TensorStorageType::kTexture2D})),
    [](const TestParamInfo<RmsNormFlattenKernelTest::ParamType>& info) {
      return ::ml_drift::ToString(info.param);
    });

}  // namespace
}  // namespace litert::ml_drift
