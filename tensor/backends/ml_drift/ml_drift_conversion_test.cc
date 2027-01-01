/* Copyright 2025 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/backends/ml_drift/ml_drift_conversion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/cl/cl_test.h"  // from @ml_drift
#include "ml_drift/cl/inference_context.h"  // from @ml_drift
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/selectors/convolution_selector.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/quant_params_conversion.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_conversion.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "tensor/arithmetic.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_buffer.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/runners/ml_drift/ml_drift_dummy_weight_creator.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"

#define XNN_EXTRA_BYTES 16

namespace litert::tensor {

namespace {

using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::SizeIs;

using TensorMLD = Tensor<MlDriftMixinTag>;

ml_drift::TensorDescriptor CreateDummyFCWeight(
    ml_drift::GpuModelBuilder& model_builder, TensorHandle& t,
    ml_drift::DataType mld_float_data_type) {
  LRT_TENSOR_ASSIGN_OR_ABORT(const graph::TensorInformation& info,
                             graph::GetInfo(t.GetRaw()));
  auto t_shape = info.shape;
  auto desc = model_builder.GetFullyConnectedWeightsDesc(
      mld_float_data_type, ml_drift::OHWI(t_shape[0], 1, 1, t_shape[1]));

  ml_drift::TensorDescriptor weights_td(desc.type,
                                        ml_drift::TensorStorageType::kBuffer,
                                        ml_drift::Layout::kLinear);

  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> weights;
  weights.shape = ml_drift::OHWI(t_shape[0], 1, 1, t_shape[1]);
  weights.data.resize(weights.shape.DimensionsProduct() +
                      XNN_EXTRA_BYTES / sizeof(float));
  for (int i = 0; i < weights.data.size(); ++i) {
    weights.data[i] = std::sin(i);
  }
  const int elements_count =
      ml_drift::GetTotalElementsCountForLayout(desc, weights.shape);
  std::vector<uint8_t> data(elements_count * ml_drift::SizeOf(desc.type));
  RearrangeWeights(weights, desc, absl::MakeSpan(data));

  weights_td.SetBHWDCShape(
      ml_drift::BHWDC(1, 1, 1, 1, t_shape[0] * t_shape[1]));

  std::string value_str;
  for (int i = 0; i < data.size(); ++i) {
    absl::StrAppend(&value_str, static_cast<int>(data[i]), ", ");
  }

  weights_td.UploadDataRaw(absl::MakeConstSpan(data));
  return weights_td;
}
}  // namespace

class MlDriftConversionTest : public ml_drift::cl::OpenCLTest {
 public:
  MlDriftBuildContext context_;
  ml_drift::GpuModelBuilder* model_builder_;

  void SetUp() override {
    ml_drift::cl::OpenCLTest::SetUp();
    model_builder_ = new ml_drift::GpuModelBuilder(
        env_.device().GetInfo(), {}, ml_drift::CalculationsPrecision::kF32,
        ml_drift::TensorStorageType::kBuffer);
    context_.gpu_model_builder = model_builder_;
    context_.default_float_type = ml_drift::DataType::kFloat32;
  }

  void TearDown() override { delete model_builder_; }
};

TEST_F(MlDriftConversionTest, AddOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Add(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "add";
              })));
}

TEST_F(MlDriftConversionTest, GeluOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Gelu(input, false);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "gelu";
              })));
}

TEST_F(MlDriftConversionTest, ReluOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Relu(input);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "relu";
              })));
}

TEST_F(MlDriftConversionTest, Relu6Op) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Relu6(input);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "relu";
              })));
}

TEST_F(MlDriftConversionTest, LeakyReluOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = LeakyRelu(input, 0.2f);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "relu";
              })));
}

TEST_F(MlDriftConversionTest, EluOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Elu(input);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "elu";
              })));
}

TEST_F(MlDriftConversionTest, HardSwishOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = HardSwish(input);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "hardswish";
              })));
}

TEST_F(MlDriftConversionTest, PReluOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD alpha(
      {.type = Type::kFP32, .shape = {1}, .buffer = std::vector<float>{0.2f}});
  TensorMLD output = PRelu(input, alpha);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "prelu";
              })));
}

TEST_F(MlDriftConversionTest, L2NormalizationReturnsUnimplemented) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = L2Normalization(input);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  EXPECT_EQ(tensor_to_handle_or.status().code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(MlDriftConversionTest, ClampOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Clamp(input, -1.0f, 2.0f);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto tensor_to_handle, AppendGpuModelBuilder(context_, {output}));

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids = {
      tensor_to_handle.at(input.GetRaw()).id};
  std::vector<ml_drift::ValueId> output_ids = {
      tensor_to_handle.at(output.GetRaw()).id};
  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "relu";
              })));
}

TEST_F(MlDriftConversionTest, ClampWithInfiniteMaxLowersToUnboundedRelu) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output =
      Clamp(input, -1.0f, std::numeric_limits<float>::infinity());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto tensor_to_handle, AppendGpuModelBuilder(context_, {output}));

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids = {
      tensor_to_handle.at(input.GetRaw()).id};
  std::vector<ml_drift::ValueId> output_ids = {
      tensor_to_handle.at(output.GetRaw()).id};
  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));
  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "relu";
              })));
}

// ML Drift's ReLU treats `activation_max <= 0` as unset and cannot safely pass
// non-finite min uniforms under fast-math, so `Clamp` rejects such ranges.
TEST_F(MlDriftConversionTest, ClampWithNonPositiveMaxReturnsUnimplemented) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  for (const auto& [min, max] :
       {std::pair{-2.0f, 0.0f}, std::pair{-3.0f, -1.0f},
        std::pair{-kInf, 2.0f}, std::pair{-kInf, kInf}}) {
    TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
    TensorMLD output = Clamp(input, min, max);
    EXPECT_EQ(AppendGpuModelBuilder(context_, {output}).status().code(),
              absl::StatusCode::kUnimplemented)
        << "[" << min << ", " << max << "]";
  }
}

TEST_F(MlDriftConversionTest, LogisticOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Logistic(input);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "sigmoid";
              })));
}

TEST_F(MlDriftConversionTest, TanhOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Tanh(input);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "tanh";
              })));
}

TEST_F(MlDriftConversionTest, AveragePool2DOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 5, 5, 1}});
  TensorMLD output = AveragePool2D(input, 2, 2, 2, 2, kPaddingSame);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "pooling";
              })));
}

TEST_F(MlDriftConversionTest, MaxPool2DOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 5, 5, 1}});
  TensorMLD output = MaxPool2D(input, 2, 2, 2, 2, kPaddingSame);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "pooling";
              })));
}

TEST_F(MlDriftConversionTest, GatherOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD indices({.type = Type::kI32, .shape = {1}});
  TensorMLD output = Gather(input, indices, 1, 0);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input, indices}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "gather";
              })));
}

TEST_F(MlDriftConversionTest, OneHotOp) {
  TensorMLD indices({.type = Type::kI32, .shape = {4}});
  TensorMLD depth({.type = Type::kI32,
                   .shape = {},
                   .buffer = OwningCpuBuffer::Copy<Type::kI32>({3})});
  TensorMLD on_value({.type = Type::kFP32,
                      .shape = {},
                      .buffer = OwningCpuBuffer::Copy<Type::kFP32>({1.0f})});
  TensorMLD off_value({.type = Type::kFP32,
                       .shape = {},
                       .buffer = OwningCpuBuffer::Copy<Type::kFP32>({0.0f})});
  TensorMLD output = OneHot(indices, depth, on_value, off_value, -1);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {indices}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                            return node.name == "reshape";
                          }),
                          testing::Truly([](const ml_drift::GpuNode& node) {
                            return node.name == "one_hot";
                          }),
                          testing::Truly([](const ml_drift::GpuNode& node) {
                            return node.name == "reshape";
                          })));
}

TEST_F(MlDriftConversionTest, FullyConnectedOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 4}});
  TensorMLD weights({.type = Type::kFP32, .shape = {4, 4}});
  TensorMLD bias({.type = Type::kFP32, .shape = {1, 4}});
  TensorMLD output = FullyConnected(input, weights, bias);

  for (auto t : {weights}) {
    auto tensor_desc =
        CreateDummyFCWeight(*model_builder_, t, context_.default_float_type);
    context_.graph_tensor_to_handle[t.GetRaw()] =
        model_builder_->AddConstantTensor(std::move(tensor_desc));
  }

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input, weights, bias}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "fully_connected");
              })));
}

TEST_F(MlDriftConversionTest, BufferlessWeightStubTakesZeroPointsFromCache) {
  // The `:scale:` descriptor a cold start persisted for "stub.weight".
  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> scales;
  scales.shape = ml_drift::OHWI(4, 1, 1, 2);
  scales.data.assign(8, 0.25f);
  ml_drift::TensorDescriptor scale_desc;
  ml_drift::ScaleOrZeroPointToTensorDesc(model_builder_->gpu_info(), scales,
                                         ml_drift::DataType::kFloat32)
      .CopyWithoutData(&scale_desc);
  const int dt = static_cast<int>(ml_drift::DataType::kFloat32);
  const std::string scale_key = absl::StrCat("stub.weight:scale:", dt);
  const std::string zp_key = absl::StrCat("stub.weight:zp:", dt);
  {
    absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared;
    // The packed weight: bufferless stubs are only bound when it is cached.
    shared.emplace("stub.weight", ml_drift::TensorDescriptor());
    shared.emplace(scale_key, scale_desc);
    ml_drift::GpuModelBuilder builder(model_builder_->gpu_info(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    MlDriftBuildContext ctx;
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat32;
    ctx.shared_weight_descriptors = &shared;
    // A warm-cache stub of an affine (e.g. `Q4_K`) weight whose float zero
    // points were all 0 on cold start, so that no `:zp:` was cached: no
    // buffer, placeholder scales and non-zero placeholder zero points.
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 64}});
    TensorMLD w({.name = "stub.weight",
                 .type = Type::kI4,
                 .shape = {4, 64},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(8, 1.0f),
                     ZeroPoints::Float(std::vector<float>(8, 1.0f)),
                     /*block_size=*/32, /*quantized_dimension=*/0)});
    ctx.graph_tensor_to_handle[w.GetRaw()] = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, 128), ml_drift::DataType::kUint8);
    TensorMLD out = FullyConnected(x, w);
    // The cached `:scale:` is bound and, since no `:zp:` was cached, the
    // placeholder zero points don't make the kernel affine.
    ASSERT_OK(AppendGpuModelBuilder(ctx, {out}));
    EXPECT_TRUE(ctx.weight_name_to_handle.contains(scale_key));
    EXPECT_FALSE(ctx.weight_name_to_handle.contains(zp_key));
  }
}

TEST_F(MlDriftConversionTest, ReshapeOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Reshape(input, {1, 4});

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "reshape";
              })));
}

TEST_F(MlDriftConversionTest, ExpandDimsOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = ExpandDims(input, 1);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "reshape";
              })));
}

TEST_F(MlDriftConversionTest, SubOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Sub(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "subtract";
              })));
}

TEST_F(MlDriftConversionTest, PowOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Pow(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "pow";
              })));
}

TEST_F(MlDriftConversionTest, MulOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Mul(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "mul";
              })));
}

TEST_F(MlDriftConversionTest, MulConstantScalarFusesWithProducer) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 4}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 4}});
  auto scalar_buf = OwningCpuBuffer::Copy<Type::kFP32>({0.5f});
  TensorMLD scalar(
      {.type = Type::kFP32, .shape = {1}, .buffer = std::move(scalar_buf)});
  TensorMLD output = Mul(Add(input1, input2), scalar);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto tensor_to_handle,
                                  AppendGpuModelBuilder(context_, {output}));

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids = {
      tensor_to_handle.at(input1.GetRaw()).id,
      tensor_to_handle.at(input2.GetRaw()).id};
  std::vector<ml_drift::ValueId> output_ids = {
      tensor_to_handle.at(output.GetRaw()).id};

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  // Scalar constant Mul lowers as a linkable elementwise op and fuses into Add,
  // without a third (constant) input.
  ASSERT_EQ(model.nodes.size(), 1);
  EXPECT_THAT(model.nodes[0].name, HasSubstr("mul"));
  EXPECT_EQ(model.nodes[0].inputs.size(), 2);
}

TEST_F(MlDriftConversionTest, PowConstantLhsScalarUsesTwoInputPath) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 4}});
  auto base_buf = OwningCpuBuffer::Copy<Type::kFP32>({2.0f});
  TensorMLD base(
      {.type = Type::kFP32, .shape = {1}, .buffer = std::move(base_buf)});
  TensorMLD output = Pow(base, input);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto tensor_to_handle,
                                  AppendGpuModelBuilder(context_, {output}));

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids = {
      tensor_to_handle.at(input.GetRaw()).id};
  std::vector<ml_drift::ValueId> output_ids = {
      tensor_to_handle.at(output.GetRaw()).id};

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));
  ASSERT_EQ(model.nodes.size(), 1);
  // Two-input path keeps both constant LHS base and runtime RHS inputs.
  EXPECT_EQ(model.nodes[0].inputs.size(), 2);
}

// Lowers `output` (computed from the single runtime `input`) and returns the
// nodes of the resulting model.
absl::StatusOr<std::vector<ml_drift::GpuNode>> LowerSingleInputModel(
    MlDriftBuildContext& ctx, const TensorMLD& input, const TensorMLD& output) {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto tensor_to_handle,
                              AppendGpuModelBuilder(ctx, {output}));
  ml_drift::GpuModel model;
  LRT_TENSOR_RETURN_IF_ERROR(ctx.gpu_model_builder->GetGpuModel(
      {tensor_to_handle.at(input.GetRaw()).id},
      {tensor_to_handle.at(output.GetRaw()).id}, &model));
  return std::move(model.nodes);
}

TEST_F(MlDriftConversionTest, SubConstantLhsScalarLowersAsSingleInputOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 4}});
  TensorMLD scalar({.type = Type::kFP32,
                    .shape = {1},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP32>({3.0f})});
  TensorMLD output = Sub(scalar, input);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::vector<ml_drift::GpuNode> nodes,
      LowerSingleInputModel(context_, input, output));
  ASSERT_THAT(nodes, SizeIs(1));
  EXPECT_THAT(nodes[0].inputs, SizeIs(1));
}

TEST_F(MlDriftConversionTest, MulFp16ConstantScalarLowersAsSingleInputOp) {
  TensorMLD input({.type = Type::kFP16, .shape = {1, 2, 2, 4}});
  TensorMLD scalar(
      {.type = Type::kFP16,
       .shape = {1},
       .buffer = OwningCpuBuffer::Copy<Type::kFP16>({fp16_t(0.5f)})});
  TensorMLD output = Mul(input, scalar);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::vector<ml_drift::GpuNode> nodes,
      LowerSingleInputModel(context_, input, output));
  ASSERT_THAT(nodes, SizeIs(1));
  EXPECT_THAT(nodes[0].inputs, SizeIs(1));
}

TEST_F(MlDriftConversionTest, DivOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Div(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "div";
              })));
}

TEST_F(MlDriftConversionTest, FloorDivOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = FloorDiv(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "floor_div";
              })));
}

TEST_F(MlDriftConversionTest, FloorModOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = FloorMod(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "floor_mod";
              })));
}

TEST_F(MlDriftConversionTest, SinOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Sin(input1);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "sin";
              })));
}

TEST_F(MlDriftConversionTest, CosOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Cos(input1);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "cos";
              })));
}

TEST_F(MlDriftConversionTest, RsqrtOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Rsqrt(input);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "rsqrt";
              })));
}

TEST_F(MlDriftConversionTest, QuantizeOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Quantize(input, Type::kI8, {0.5}, {0});
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "quantize";
              })));
}

TEST_F(MlDriftConversionTest, DequantizeOp) {
  TensorMLD quant_input({.type = Type::kI8, .shape = {1, 2, 2, 1}});
  auto quant_params = std::make_shared<PerChannelAffineQuantization>();
  quant_params->scales = {0.25f};
  quant_params->zero_points = ZeroPoints::Int({0});
  quant_input.SetQuantization(quant_params);
  TensorMLD output = Dequantize(quant_input);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {quant_input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "dequantize";
              })));
}

// Per-channel dequantizations are computed in fp32, like per-tensor ones, so
// fp16 models don't round the scales.
TEST_F(MlDriftConversionTest, DequantizePerChannelOpComputesInFp32) {
  context_.default_float_type = ml_drift::DataType::kFloat16;
  TensorMLD quant_input({.type = Type::kI8, .shape = {2, 3}});
  quant_input.SetQuantization(std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.1f, 0.3f}, std::vector<int64_t>{1, -1},
      /*quantized_dimension=*/0));
  TensorMLD output = Dequantize(quant_input);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);
  const ml_drift::ValueId output_id =
      tensor_to_handle_or->at(output.GetRaw()).id;

  ml_drift::GpuModel model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel(
      {tensor_to_handle_or->at(quant_input.GetRaw()).id}, {output_id}, &model));

  ASSERT_THAT(model.const_tensors, testing::SizeIs(2));
  for (const auto& [id, desc] : model.const_tensors) {
    EXPECT_EQ(desc.GetDataType(), ml_drift::DataType::kFloat32);
  }
  ASSERT_TRUE(model.tensors.contains(output_id));
  EXPECT_EQ(model.tensors.at(output_id).GetDataType(),
            ml_drift::DataType::kFloat16);
}

TEST_F(MlDriftConversionTest, CumsumOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD axis({.type = Type::kI32,
                  .shape = {},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({-1})});
  TensorMLD output = Cumsum(input, axis);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "cumsum";
              })));
}

TEST_F(MlDriftConversionTest, ReverseOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD axes({.type = Type::kI32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({-1})});
  TensorMLD output = Reverse(input, axes);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "reverse";
              })));
}

TEST_F(MlDriftConversionTest, DepthToSpaceOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 4}});
  TensorMLD output = DepthToSpace(input, 2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "depth_to_space";
              })));
}

TEST_F(MlDriftConversionTest, SumOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD axis({.type = Type::kI32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({0})});
  TensorMLD output = Sum(input, axis, true);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "reduce_sum");
              })));
}

TEST_F(MlDriftConversionTest, ReduceMaxOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD axis({.type = Type::kI32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({0})});
  TensorMLD output = ReduceMax(input, axis, true);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "reduce_max");
              })));
}

TEST_F(MlDriftConversionTest, ArgMaxOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 3, 4}});
  TensorMLD axis({.type = Type::kI32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({2})});
  TensorMLD output = ArgMax(input, axis);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              Contains(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "reduce_maximum_index");
              })));
}

TEST_F(MlDriftConversionTest, MeanOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD axis({.type = Type::kI32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({0})});
  TensorMLD output = Mean(input, axis, true);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "reduce_mean");
              })));
}

TEST_F(MlDriftConversionTest, SelectOp) {
  TensorMLD condition({.type = Type::kBOOL, .shape = {1, 2, 2, 1}});
  condition.SetName("condition");
  TensorMLD t({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  t.SetName("t");
  TensorMLD e({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  e.SetName("e");
  TensorMLD output = Select(condition, t, e);
  output.SetName("output");
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {condition, t, e}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "selectv2";
              })));
}

TEST_F(MlDriftConversionTest, SelectV2Op) {
  TensorMLD condition({.type = Type::kBOOL, .shape = {1, 2, 2, 1}});
  condition.SetName("condition");
  TensorMLD t({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  t.SetName("t");
  TensorMLD e({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  e.SetName("e");
  TensorMLD output = SelectV2(condition, t, e);
  output.SetName("output");
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {condition, t, e}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "selectv2";
              })));
}

TEST_F(MlDriftConversionTest, SliceOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 4, 4, 1}});
  TensorMLD output = Slice(input, {0, 1, 1, 0}, {1, 2, 2, 1});
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "strided_slice";
              })));
}

TEST_F(MlDriftConversionTest, ConcatenationOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Concatenation({input1, input2}, 3);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "concat_");
              })));
}

TEST_F(MlDriftConversionTest, PackOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {2, 2, 1}});
  TensorMLD output = Pack({input1, input2}, 0);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              (ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                             return node.name == "reshape";
                           }),
                           testing::Truly([](const ml_drift::GpuNode& node) {
                             return node.name == "reshape";
                           }),
                           testing::Truly([](const ml_drift::GpuNode& node) {
                             return absl::StartsWith(node.name, "concat_");
                           }))));
}

TEST_F(MlDriftConversionTest, UnpackOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {2, 2, 2, 1}});
  std::vector<TensorMLD> outputs = Unpack(input, 2, 0);
  auto tensor_to_handle_or =
      AppendGpuModelBuilder(context_, absl::MakeConstSpan(outputs));
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : outputs) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              (ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "split");
              }))));
}

TEST_F(MlDriftConversionTest, SplitOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {2, 4, 1, 1}});
  std::vector<TensorMLD> outputs = Split(input, 1, 2);
  auto tensor_to_handle_or =
      AppendGpuModelBuilder(context_, absl::MakeConstSpan(outputs));
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : outputs) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              (ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "split");
              }))));
}

TEST_F(MlDriftConversionTest, BatchMatmulOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 3, 4}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 4, 5}});
  TensorMLD output = BatchMatMul(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(
      model.nodes,
      testing::Contains(testing::Truly([](const ml_drift::GpuNode& node) {
        return absl::StartsWith(node.name, "bhwc_as_");
      })));
}

TEST_F(MlDriftConversionTest, TransposeOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 3, 4}});
  TensorMLD perm({.type = Type::kI32,
                  .shape = {4},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({0, 2, 1, 3})});
  TensorMLD output = Transpose(input, perm);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "transpose";
              })));
}

TEST_F(MlDriftConversionTest, DynamicUpdateSliceOp) {
  TensorMLD operand({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD update({.type = Type::kFP32, .shape = {1, 1, 1, 1}});
  TensorMLD start_indices(
      {.type = Type::kI32,
       .shape = {4},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({1, 1, 1, 1})});
  TensorMLD output = DynamicUpdateSlice(operand, update, start_indices);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {operand, update, start_indices}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "dynamic_update_slice";
              })));
}

TEST_F(MlDriftConversionTest, DynamicUpdateSliceOpBatch) {
  TensorMLD operand({.type = Type::kFP32, .shape = {2, 2, 2, 1}});
  TensorMLD update({.type = Type::kFP32, .shape = {2, 1, 1, 1}});
  TensorMLD start_indices(
      {.type = Type::kI32,
       .shape = {4},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({1, 1, 1, 1})});
  TensorMLD output = DynamicUpdateSlice(operand, update, start_indices);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {operand, update, start_indices}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "dynamic_update_slice";
              })));
}

TEST_F(MlDriftConversionTest, SoftmaxOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 4}});
  TensorMLD output = Softmax(input);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(
      model.nodes,
      testing::Contains(testing::Truly([](const ml_drift::GpuNode& node) {
        return absl::StartsWith(node.name, "softmax");
      })));
}

TEST_F(MlDriftConversionTest, EqualOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Equal(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "equal";
              })));
}

TEST_F(MlDriftConversionTest, GreaterEqualOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = GreaterEqual(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "greater_equal";
              })));
}

TEST_F(MlDriftConversionTest, NotEqualOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = NotEqual(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "not_equal";
              })));
}

TEST_F(MlDriftConversionTest, CastOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Cast(input, Type::kI32);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "cast";
              })));
}

TEST_F(MlDriftConversionTest, LessOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Less(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "less";
              })));
}

TEST_F(MlDriftConversionTest, LogicalAndOp) {
  TensorMLD input1({.type = Type::kBOOL, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kBOOL, .shape = {1, 2, 2, 1}});
  TensorMLD output = LogicalAnd(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "logical_and";
              })));
}

TEST_F(MlDriftConversionTest, LogicalNotOp) {
  TensorMLD input1({.type = Type::kBOOL, .shape = {1, 2, 2, 1}});
  TensorMLD output = LogicalNot(input1);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "logical_not";
              })));
}

TEST_F(MlDriftConversionTest, SqrtOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Sqrt(input);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "sqrt";
              })));
}

TEST_F(MlDriftConversionTest, MaximumOp) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Maximum(input1, input2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input1, input2}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "maximum";
              })));
}

// ML Drift has no float zero point support outside the FullyConnected
// weights, so it rejects them instead of silently dropping them.
TEST_F(MlDriftConversionTest, DequantizeRejectsFloatZeroPoints) {
  TensorMLD quant_input({.type = Type::kI8, .shape = {1, 2, 2, 1}});
  auto quant_params = std::make_shared<PerChannelAffineQuantization>();
  quant_params->scales = {0.25f};
  quant_params->zero_points = ZeroPoints::Float({-0.5f});
  quant_input.SetQuantization(quant_params);
  TensorMLD output = Dequantize(quant_input);
  EXPECT_EQ(AppendGpuModelBuilder(context_, {output}).status().code(),
            absl::StatusCode::kUnimplemented);
}

TEST_F(MlDriftConversionTest, EmbeddingLookupOp) {
  TensorMLD ids({.type = Type::kI32, .shape = {1, 4}});
  TensorMLD weights({.type = Type::kFP32, .shape = {8, 4}});
  TensorMLD output = EmbeddingLookup(ids, weights);
  MlDriftDummyWeightCreator dummy_weight_creator(context_.gpu_model_builder);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto tensor_handle,
      dummy_weight_creator.CreateFcWeights<float>(
          weights, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f,
                    11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f}));
  context_.graph_tensor_to_handle[weights.GetRaw()] = tensor_handle;
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {ids, weights}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(
      model.nodes,
      testing::Contains(testing::Truly([](const ml_drift::GpuNode& node) {
        return absl::StartsWith(node.name, "embedding_lookup");
      })));
}
TEST_F(MlDriftConversionTest, ResizeBilinearOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 10, 10, 3}});
  TensorMLD size({.type = Type::kI32,
                  .shape = {2},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({20, 20})});
  TensorMLD output = ResizeBilinear(input, size);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "resize_bilinear";
              })));
}

TEST_F(MlDriftConversionTest, ResizeNearestNeighborOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 10, 10, 3}});
  TensorMLD size({.type = Type::kI32,
                  .shape = {2},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({20, 20})});
  TensorMLD output = ResizeNearestNeighbor(input, size);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "resize";
              })));
}

TEST_F(MlDriftConversionTest, LstmOp) {
  TensorMLD intermediate({.type = Type::kFP32, .shape = {1, 1, 1, 8}});
  TensorMLD prev_state({.type = Type::kFP32, .shape = {1, 1, 1, 2}});
  std::vector<TensorMLD> outputs = Lstm(intermediate, prev_state);
  auto tensor_to_handle_or =
      AppendGpuModelBuilder(context_, {outputs[0], outputs[1]});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {intermediate, prev_state}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {outputs[0], outputs[1]}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return node.name == "lstm";
              })));
}

TEST_F(MlDriftConversionTest, DepthwiseConv2DOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  std::vector<float> filter_data = {1.0f, 2.0f, 3.0f, 4.0f};
  TensorMLD filter({.type = Type::kFP32,
                    .shape = {1, 2, 2, 1},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP32>(filter_data)});
  std::vector<float> bias_data = {1.0f};
  TensorMLD bias({.type = Type::kFP32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kFP32>(bias_data)});

  TensorMLD output = DepthwiseConv2D(input, filter, bias, /*stride_h=*/1,
                                     /*stride_w=*/1, kPaddingValid);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "depthwise_conv");
              })));
}

TEST_F(MlDriftConversionTest, Conv2DOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  std::vector<float> filter_data = {1.0f, 2.0f, 3.0f, 4.0f};
  TensorMLD filter({.type = Type::kFP32,
                    .shape = {1, 2, 2, 1},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP32>(filter_data)});
  std::vector<float> bias_data = {1.0f};
  TensorMLD bias({.type = Type::kFP32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kFP32>(bias_data)});

  TensorMLD output = Conv2D(input, filter, bias, /*stride_h=*/1, /*stride_w=*/1,
                            kPaddingValid);

  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(model.nodes,
              ElementsAre(testing::Truly([](const ml_drift::GpuNode& node) {
                return absl::StartsWith(node.name, "convolution");
              })));
}

TEST_F(MlDriftConversionTest, TransposeConvOp) {
  std::vector<float> input_data(10 * 10 * 3, 1.0f);
  std::vector<float> filter_data(3 * 2 * 2 * 3, 1.0f);
  TensorMLD input({.type = Type::kFP32, .shape = {1, 10, 10, 3}});
  TensorMLD filter({.type = Type::kFP32,
                    .shape = {3, 2, 2, 3},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP32>(filter_data)});
  std::vector<float> bias_data(3, 0.0f);
  TensorMLD bias({.type = Type::kFP32,
                  .shape = {3},
                  .buffer = OwningCpuBuffer::Copy<Type::kFP32>(bias_data)});

  std::vector<int> output_shape = {1, 20, 20, 3};
  TensorMLD output =
      TransposeConv(filter, input, bias, output_shape, kPaddingSame, 2, 2);
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, {output});
  ASSERT_OK(tensor_to_handle_or);

  ml_drift::GpuModel model;
  std::vector<ml_drift::ValueId> input_ids, output_ids;

  for (auto t : {input}) {
    input_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }
  for (auto t : {output}) {
    output_ids.push_back(tensor_to_handle_or->at(t.GetRaw()).id);
  }

  ASSERT_OK(
      context_.gpu_model_builder->GetGpuModel(input_ids, output_ids, &model));

  EXPECT_THAT(
      model.nodes,
      testing::Contains(testing::Truly([](const ml_drift::GpuNode& node) {
        return absl::StartsWith(node.name, "conv_transposed2x2");
      })));
}

TEST_F(MlDriftConversionTest, GetTensorHandleWithMlDriftBuffer) {
  ml_drift::CreateGpuModelInfo create_info;
  create_info.precision = ml_drift::CalculationsPrecision::kF32;
  create_info.storage_type = ml_drift::TensorStorageType::kBuffer;
  create_info.hints.Add(ml_drift::ModelHints::kAllowSpecialKernels);

  auto handle = context_.gpu_model_builder->AddTensor(
      ml_drift::BHWC(1, 2, 3, 4), context_.default_float_type);
  ml_drift::GpuModel gpu_model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel({handle.id}, {handle.id},
                                                    &gpu_model));

  ml_drift::cl::InferenceContext inference_context;
  ASSERT_OK(inference_context.InitFromGpuModel(create_info, &gpu_model, &env_));

  Tensor<MlDriftMixinTag> tensor_with_buffer(
      {.name = "foo", .type = Type::kFP32, .shape = {1, 2, 3, 4}});
  context_.default_float_type = ml_drift::DataType::kFloat32;
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const graph::TensorInformation& const_tensor_info,
      graph::GetInfo(tensor_with_buffer.GetRaw()));
  auto* tensor_info = const_cast<graph::TensorInformation*>(&const_tensor_info);

  size_t buffer_size = 1 * 2 * 3 * 4 * sizeof(float);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      tensor_info->buffer, MlDriftBuffer::Create(handle.id, inference_context,
                                                 *env_.queue(), buffer_size));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto tensor_handle,
      GetTensorHandle(context_, tensor_with_buffer.GetRaw()));
  EXPECT_EQ(tensor_handle.id, handle.id);
}

TEST_F(MlDriftConversionTest, BatchMatMulRejectsBroadcastBatchDimensions) {
  // Mismatched head/batch dimension: [1, 4, 3, 8] x [1, 1, 8, 5].
  {
    TensorMLD lhs({.type = Type::kFP32, .shape = {1, 4, 3, 8}});
    TensorMLD rhs({.type = Type::kFP32, .shape = {1, 1, 8, 5}});
    TensorMLD out = BatchMatMul(lhs, rhs);
    auto status_or = AppendGpuModelBuilder(context_, {out});
    EXPECT_THAT(status_or.status(),
                absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                       testing::HasSubstr("broadcast")));
  }
  // Mismatched batch rank with implicit leading broadcast: [2, 4, 3, 8] x
  // [4, 8, 5].
  {
    TensorMLD lhs({.type = Type::kFP32, .shape = {2, 4, 3, 8}});
    TensorMLD rhs({.type = Type::kFP32, .shape = {4, 8, 5}});
    TensorMLD out = BatchMatMul(lhs, rhs);
    auto status_or = AppendGpuModelBuilder(context_, {out});
    EXPECT_THAT(status_or.status(),
                absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                       testing::HasSubstr("broadcast")));
  }
}

TEST_F(MlDriftConversionTest, DequantizeSymmetricPerChannelOpSkipsZeroPoints) {
  TensorMLD input(
      {.type = Type::kI8,
       .shape = {2, 3},
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           /*scales=*/std::vector<float>{0.1f, 0.3f},
           /*zero_points=*/ZeroPoints::Int({0, 0}),
           /*quantized_dimension=*/0)});
  TensorMLD output = Dequantize(input);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto tensor_to_handle_map,
                                  AppendGpuModelBuilder(context_, {output}));
  ml_drift::GpuModel model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel(
      {tensor_to_handle_map.at(input.GetRaw()).id},
      {tensor_to_handle_map.at(output.GetRaw()).id}, &model));

  for (const ml_drift::GpuNode& node : model.nodes) {
    EXPECT_NE(node.name, "dequantize_sub");
  }
  EXPECT_THAT(model.const_tensors, SizeIs(1));
}

TEST_F(MlDriftConversionTest, BufferlessWeightStubBindsSharedDescriptor) {
  // Bufferless leaf stubs named like a cached weight bind its descriptor.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const ml_drift::BHWC shape,
                                  ShapeToBHWC({1, 2, 4}));
  ml_drift::TensorDescriptor cached(ml_drift::DataType::kFloat32,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kHWC);
  cached.SetBHWCShape(shape);
  absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared = {
      {"w", cached}, {"v", cached}};
  context_.shared_weight_descriptors = &shared;

  TensorMLD w({.name = "w", .type = Type::kFP32, .shape = {1, 2, 4}});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModelBuilder::TensorHandle w_handle,
      GetTensorHandle(context_, w.GetRaw()));
  EXPECT_EQ(w_handle.tensor_desc.GetBHWCShape(), shape);
  ASSERT_TRUE(context_.weight_name_to_handle.contains("w"));
  EXPECT_EQ(context_.weight_name_to_handle.at("w").id, w_handle.id);

  // Other stubs of the same weight reuse the handle bound to its name.
  TensorMLD w_again({.name = "w", .type = Type::kFP32, .shape = {1, 2, 4}});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModelBuilder::TensorHandle w_again_handle,
      GetTensorHandle(context_, w_again.GetRaw()));
  EXPECT_EQ(w_again_handle.id, w_handle.id);
  TensorMLD w_layout({.name = "w", .type = Type::kFP32, .shape = {1, 2, 4}});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModelBuilder::TensorHandle w_layout_handle,
      GetConstantTensorHandleInTensorLayout(context_, w_layout.GetRaw()));
  EXPECT_EQ(w_layout_handle.id, w_handle.id);

  // Stubs whose type, shape or layout differ from the cached descriptor fail.
  TensorMLD wrong_type({.name = "w", .type = Type::kI32, .shape = {1, 2, 4}});
  EXPECT_THAT(GetTensorHandle(context_, wrong_type.GetRaw()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  TensorMLD wrong_shape({.name = "w", .type = Type::kFP32, .shape = {1, 4, 2}});
  EXPECT_THAT(GetTensorHandle(context_, wrong_shape.GetRaw()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  TensorMLD wrong_layout({.name = "w", .type = Type::kFP32, .shape = {8}});
  EXPECT_THAT(GetTensorHandle(context_, wrong_layout.GetRaw(),
                              /*create_if_not_found=*/true,
                              /*create_linear_tensor=*/true),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // A weight already bound in a linear layout can't serve a [B]HWC use.
  ml_drift::TensorDescriptor linear(ml_drift::DataType::kFloat32,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
  linear.SetBHWCShape(ml_drift::BHWC(1, 1, 1, 8));
  context_.weight_name_to_handle["v"] = model_builder_->AddTensor(linear);
  TensorMLD v({.name = "v", .type = Type::kFP32, .shape = {1, 2, 4}});
  EXPECT_THAT(GetConstantTensorHandleInTensorLayout(context_, v.GetRaw()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  context_.shared_weight_descriptors = nullptr;
}

TEST_F(MlDriftConversionTest,
       BlockwiseQuantizationValidationAndAffineZeroPointLowering) {
  auto add_dummy_weight_handle = [&](TensorMLD& w) {
    context_.graph_tensor_to_handle[w.GetRaw()] = model_builder_->AddTensor(
        ml_drift::BHWC(1, 1, 1, 64), ml_drift::DataType::kUint8);
  };

  // 1. Valid affine blockwise INT4 (`Q4_1` / `Q4_K`) creates scale + zero-point
  // constant tensors.
  {
    MlDriftBuildContext local_ctx;
    ml_drift::GpuModelBuilder builder(env_.device().GetInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    local_ctx.gpu_model_builder = &builder;
    local_ctx.default_float_type = ml_drift::DataType::kFloat32;

    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 32}});
    TensorMLD w({.name = "q4_k.weight",
                 .type = Type::kI4,
                 .shape = {4, 32},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f},
                     ZeroPoints::Float({-2.0f, 1.5f, 0.0f, -3.25f}),
                     /*block_size=*/32, /*quantized_dimension=*/0)});
    local_ctx.graph_tensor_to_handle[w.GetRaw()] = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, 64), ml_drift::DataType::kUint8);
    TensorMLD out = FullyConnected(x, w);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto map,
                                    AppendGpuModelBuilder(local_ctx, {out}));
    ml_drift::GpuModel model;
    ASSERT_OK(
        builder.GetGpuModel({map.at(x.GetRaw()).id,
                             local_ctx.graph_tensor_to_handle[w.GetRaw()].id},
                            {map.at(out.GetRaw()).id}, &model));
    EXPECT_THAT(model.const_tensors, SizeIs(2));
  }

  // 2. Single output channel (`ohwi.o == 1`) returns UnimplementedError.
  {
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 32}});
    TensorMLD w({.name = "single_out.weight",
                 .type = Type::kI4,
                 .shape = {1, 32},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>{0.25f}, std::vector<int64_t>{},
                     /*block_size=*/32)});
    add_dummy_weight_handle(w);
    TensorMLD out = FullyConnected(x, w);
    EXPECT_THAT(AppendGpuModelBuilder(context_, {out}).status(),
                absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 3. Input dimension not divisible by `block_size` returns InvalidArgument.
  {
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 48}});
    TensorMLD w({.name = "bad_block.weight",
                 .type = Type::kI8,
                 .shape = {4, 48},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(4, 0.25f), std::vector<int64_t>{},
                     /*block_size=*/32)});
    add_dummy_weight_handle(w);
    TensorMLD out = FullyConnected(x, w);
    EXPECT_THAT(AppendGpuModelBuilder(context_, {out}).status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 4. Mismatched `zero_points.size()` returns InvalidArgument.
  {
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 32}});
    TensorMLD w({.name = "bad_zp_count.weight",
                 .type = Type::kI4,
                 .shape = {4, 32},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(4, 0.25f),
                     ZeroPoints::Float({-1.0f, 1.0f}), /*block_size=*/32,
                     /*quantized_dimension=*/0)});
    add_dummy_weight_handle(w);
    TensorMLD out = FullyConnected(x, w);
    EXPECT_THAT(AppendGpuModelBuilder(context_, {out}).status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 5. Mismatched blockwise `scales.size()` returns InvalidArgument.
  {
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 32}});
    TensorMLD w({.name = "bad_scales.weight",
                 .type = Type::kI8,
                 .shape = {4, 32},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(3, 0.25f), std::vector<int64_t>{},
                     /*block_size=*/32)});
    add_dummy_weight_handle(w);
    TensorMLD out = FullyConnected(x, w);
    EXPECT_THAT(AppendGpuModelBuilder(context_, {out}).status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 6. Non-zero `quantized_dimension` returns InvalidArgument.
  {
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 32}});
    TensorMLD w({.name = "bad_qdim.weight",
                 .type = Type::kI8,
                 .shape = {4, 32},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(4, 0.25f), std::vector<int64_t>{},
                     /*block_size=*/32, /*quantized_dimension=*/1)});
    add_dummy_weight_handle(w);
    TensorMLD out = FullyConnected(x, w);
    EXPECT_THAT(AppendGpuModelBuilder(context_, {out}).status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 7. `block_size % 4 != 0` when `num_blocks > 1` returns InvalidArgument.
  {
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 12}});
    TensorMLD w({.name = "bad_block_align.weight",
                 .type = Type::kI8,
                 .shape = {4, 12},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(8, 0.25f), std::vector<int64_t>{},
                     /*block_size=*/6, /*quantized_dimension=*/0)});
    add_dummy_weight_handle(w);
    TensorMLD out = FullyConnected(x, w);
    EXPECT_THAT(AppendGpuModelBuilder(context_, {out}).status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

namespace {

using FcReason = MlDriftFcActivationDecision::Reason;
struct ActivationCase {
  const char* name;
  FcReason expected;
  bool enabled = true;
  bool has_sums = true;
  int zero_point = 0;
  bool dot_product = true;
  int weight_height = 1;
  bool amd = false;
  int batch = 1;
  int height = 128;
  int channels = 64;
};

class FcActivationTest : public ml_drift::cl::OpenCLTest,
                         public testing::WithParamInterface<ActivationCase> {};

TEST_P(FcActivationTest, ExplainsInt8ActivationEligibility) {
  const ActivationCase& test = GetParam();
  // Keep valid workgroup limits for weight conversion but control INT8
  // capabilities independently of the OpenCL device running this test.
  ml_drift::GpuInfo gpu = env_.device().GetInfo();
  ml_drift::GetGpuInfoFromDeviceDescription(
      test.amd ? "AMD Radeon" : "Adreno (TM) 750", ml_drift::GpuApi::kOpenCl,
      &gpu);
  gpu.opencl_info.extensions.clear();
  gpu.wave_mat_mul_ops.clear();
  if (test.dot_product) {
    gpu.opencl_info.extensions.push_back(
        test.amd ? "cl_khr_integer_dot_product" : "cl_qcom_dot_product8");
  }
  ml_drift::GpuModelBuilder builder(gpu, {},
                                    ml_drift::CalculationsPrecision::kF16,
                                    ml_drift::TensorStorageType::kBuffer);
  std::vector<FcReason> reasons;
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat16;
  ctx.allow_8bit_convs = test.enabled;
  ctx.on_fc_activation_decision = [&](const MlDriftFcActivationDecision& d) {
    reasons.push_back(d.reason);
  };
  TensorMLD x({.type = Type::kFP32,
               .shape = {test.batch, test.height, 1, test.channels}});
  TensorMLD w({.name = "fc.weight",
               .type = Type::kI8,
               .shape = {8, test.weight_height, 1, test.channels},
               .quantization = std::make_shared<PerChannelAffineQuantization>(
                   std::vector<float>(8, 0.25f),
                   std::vector<int64_t>(8, test.zero_point),
                   /*quantized_dimension=*/0)});
  ctx.graph_tensor_to_handle[w.GetRaw()] = builder.AddTensor(
      ml_drift::BHWC(1, 1, 1, 8 * test.weight_height * test.channels),
      ml_drift::DataType::kUint8);
  if (test.has_sums) {
    ctx.weight_sum_i[w.GetRaw()] = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, 8), ml_drift::DataType::kInt32);
  }
  TensorMLD out = FullyConnected(x, w);
  ASSERT_OK(AppendGpuModelBuilder(ctx, {out}));
  EXPECT_THAT(reasons, ElementsAre(test.expected));
}

INSTANTIATE_TEST_SUITE_P(
    OpenCl, FcActivationTest,
    testing::Values(
        ActivationCase{.name = "Disabled",
                       .expected = FcReason::kDisabled,
                       .enabled = false},
        ActivationCase{.name = "PerChannelWithoutSums",
                       .expected = FcReason::kMissingWeightSums,
                       .has_sums = false},
        ActivationCase{.name = "BufferlessAffine",
                       .expected = FcReason::kMissingAdditiveZeroPoint,
                       .zero_point = 1},
        ActivationCase{.name = "NoDotProduct",
                       .expected = FcReason::kUnsupportedInt8Convolution,
                       .dot_product = false},
        // Spatial weights count B * W positions instead of B * H * W.
        ActivationCase{.name = "Spatial",
                       .expected = FcReason::kPreferDirectFc,
                       .weight_height = 128},
        ActivationCase{.name = "Pointwise", .expected = FcReason::kSelected},
        // AMD extends the FP16 direct FC limit from 16 to 640 positions
        // only for multiple batches with at least 64 input channels.
        ActivationCase{.name = "AmdAtLimit",
                       .expected = FcReason::kPreferDirectFc,
                       .amd = true,
                       .batch = 5},
        ActivationCase{.name = "AmdAboveLimit",
                       .expected = FcReason::kSelected,
                       .amd = true,
                       .batch = 5,
                       .height = 129},
        ActivationCase{.name = "AmdSingleBatch",
                       .expected = FcReason::kSelected,
                       .amd = true},
        ActivationCase{.name = "AmdNarrow",
                       .expected = FcReason::kSelected,
                       .amd = true,
                       .batch = 5,
                       .channels = 32},
        ActivationCase{.name = "AdrenoBatched",
                       .expected = FcReason::kSelected,
                       .batch = 5}),
    [](const testing::TestParamInfo<ActivationCase>& info) {
      return info.param.name;
    });

}  // namespace

TEST_F(MlDriftConversionTest, Int8ActivationFcMinTokensThresholdForIntel) {
  using Reason = MlDriftFcActivationDecision::Reason;
  std::vector<MlDriftFcActivationDecision> decisions;
  auto build_int4_fc_model =
      [&](const ml_drift::GpuInfo& gpu_info, int num_tokens,
          bool expect_int8) -> absl::StatusOr<ml_drift::GpuModel> {
    MlDriftBuildContext local_ctx;
    ml_drift::GpuModelBuilder builder(gpu_info, {},
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    local_ctx.gpu_model_builder = &builder;
    local_ctx.default_float_type = ml_drift::DataType::kFloat16;
    local_ctx.allow_8bit_convs = true;
    local_ctx.on_fc_activation_decision =
        [&](const MlDriftFcActivationDecision& d) { decisions.push_back(d); };

    TensorMLD x({.type = Type::kFP32, .shape = {1, num_tokens, 32}});
    TensorMLD w({.name = "int4_prefill.weight",
                 .type = Type::kI4,
                 .shape = {8, 32},
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::vector<float>(8, 0.25f), std::vector<int64_t>(8, 0),
                     /*quantized_dimension=*/0)});
    const auto w_handle = builder.AddTensor(ml_drift::BHWC(1, 1, 1, 8 * 32 / 2),
                                            ml_drift::DataType::kUint8);
    const auto sum_i_handle = builder.AddTensor(ml_drift::BHWC(1, 1, 1, 8),
                                                ml_drift::DataType::kInt32);
    local_ctx.graph_tensor_to_handle[w.GetRaw()] = w_handle;
    local_ctx.weight_sum_i[w.GetRaw()] = sum_i_handle;

    TensorMLD out = FullyConnected(x, w);
    LRT_TENSOR_ASSIGN_OR_RETURN(auto map,
                                AppendGpuModelBuilder(local_ctx, {out}));
    std::vector<ml_drift::ValueId> inputs = {map.at(x.GetRaw()).id,
                                             w_handle.id};
    if (expect_int8) {
      inputs.push_back(sum_i_handle.id);
    }
    ml_drift::GpuModel model;
    LRT_TENSOR_RETURN_IF_ERROR(
        builder.GetGpuModel(inputs, {map.at(out.GetRaw()).id}, &model));
    return model;
  };
  const auto has_quantize_node =
      Contains(Field(&ml_drift::GpuNode::name, HasSubstr("quantize")));

  ml_drift::GpuInfo intel_gpu = env_.device().GetInfo();
  ml_drift::GetGpuInfoFromDeviceDescription(
      "intel xe-3lpg Intel(R) Arc(TM) B390 GPU", ml_drift::GpuApi::kOpenCl,
      &intel_gpu);
  intel_gpu.wave_mat_mul_ops.push_back(ml_drift::WaveMatMulOpDescriptor{
      /*m_size=*/8,
      /*n_size=*/16,
      /*k_size=*/32,
      /*left_type=*/ml_drift::DataType::kInt8,
      /*right_type=*/ml_drift::DataType::kInt8,
      /*result_type=*/ml_drift::DataType::kInt32});
  ASSERT_TRUE(intel_gpu.IsIntel());
  ASSERT_TRUE(ml_drift::SupportsConvolutionInt8(
      intel_gpu, ml_drift::BHWC(1, 1, 1024, 32)));

  // Through 1024 tokens, Intel skips dynamically INT8-quantized activations
  // to avoid the cold dynamic-INT8 OpenCL compile overhead.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel intel_1024,
      build_int4_fc_model(intel_gpu, /*num_tokens=*/1024,
                          /*expect_int8=*/false));
  EXPECT_FALSE(intel_1024.nodes.empty());
  EXPECT_THAT(intel_1024.nodes, Not(has_quantize_node));

  // At 2048 tokens, Intel crosses over to dynamically INT8-quantized
  // activations.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel intel_2048,
      build_int4_fc_model(intel_gpu, /*num_tokens=*/2048,
                          /*expect_int8=*/true));
  EXPECT_THAT(intel_2048.nodes, has_quantize_node);

  // Non-Intel OpenCL GPUs retain the 128-token threshold.
  ml_drift::GpuInfo adreno_gpu = env_.device().GetInfo();
  ml_drift::GetGpuInfoFromDeviceDescription(
      "Adreno (TM) 750", ml_drift::GpuApi::kOpenCl, &adreno_gpu);
  adreno_gpu.opencl_info.extensions.push_back("cl_qcom_dot_product8");
  ASSERT_FALSE(adreno_gpu.IsIntel());
  ASSERT_TRUE(ml_drift::SupportsConvolutionInt8(adreno_gpu,
                                                ml_drift::BHWC(1, 1, 128, 32)));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel adreno_127,
      build_int4_fc_model(adreno_gpu, /*num_tokens=*/127,
                          /*expect_int8=*/false));
  EXPECT_THAT(adreno_127.nodes, Not(has_quantize_node));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel adreno_128,
      build_int4_fc_model(adreno_gpu, /*num_tokens=*/128,
                          /*expect_int8=*/true));
  EXPECT_THAT(adreno_128.nodes, has_quantize_node);

  ASSERT_THAT(decisions, SizeIs(4));
  EXPECT_EQ(decisions[0].reason, Reason::kBelowMinTokens);
  EXPECT_EQ(decisions[0].min_tokens, 2048);
  EXPECT_EQ(decisions[0].weight_type, Type::kI4);
  EXPECT_EQ(decisions[0].weight_shape, ml_drift::OHWI(8, 1, 1, 32));
  EXPECT_EQ(decisions[1].reason, Reason::kSelected);
  EXPECT_EQ(decisions[1].min_tokens, 2048);
  EXPECT_EQ(decisions[2].reason, Reason::kBelowMinTokens);
  EXPECT_EQ(decisions[2].min_tokens, 128);
  EXPECT_EQ(decisions[3].reason, Reason::kSelected);
  EXPECT_EQ(decisions[3].min_tokens, 128);
}

TEST_F(MlDriftConversionTest,
       LazyBlockwiseQuantizationUsesCacheWithoutMaterializing) {
  auto make_desc = [&](std::vector<float> vals) {
    ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> t;
    t.shape = ml_drift::OHWI(4, 1, 1, 2);
    t.data = std::move(vals);
    ml_drift::TensorDescriptor td = ml_drift::ScaleOrZeroPointToTensorDesc(
        context_.gpu_model_builder->gpu_info(), t,
        ml_drift::DataType::kFloat32);
    ml_drift::TensorDescriptor dataless;
    td.CopyWithoutData(&dataless);
    return dataless;
  };

  // 1. Cached `:scale:` and `:zp:` are reused without materializing `bwq`.
  {
    absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared;
    const int dt = static_cast<int>(ml_drift::DataType::kFloat32);
    shared.emplace(absl::StrCat("lazy_cached.weight:scale:", dt),
                   make_desc(std::vector<float>(8, 0.25f)));
    shared.emplace(absl::StrCat("lazy_cached.weight:zp:", dt),
                   make_desc(std::vector<float>(8, -1.0f)));

    MlDriftBuildContext local_ctx;
    ml_drift::GpuModelBuilder builder(context_.gpu_model_builder->gpu_info(),
                                      ml_drift::ModelHints{},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    local_ctx.gpu_model_builder = &builder;
    local_ctx.default_float_type = ml_drift::DataType::kFloat32;
    local_ctx.shared_weight_descriptors = &shared;

    int materialize_calls = 0;
    using ZeroPointPresence = BlockwiseQuantization::ZeroPointPresence;
    BlockwiseQuantization::LazyOptions lazy_options{
        .zero_points = ZeroPointPresence::kMayHaveFloat,
    };
    auto bwq = BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, /*num_blocks=*/8,
        [&]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
          ++materialize_calls;
          return {.scales = std::vector<float>(8, 0.5f),
                  .float_zero_points = std::vector<float>(8, -2.0f)};
        },
        lazy_options);
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 64}});
    TensorMLD w({.name = "lazy_cached.weight",
                 .type = Type::kI4,
                 .shape = {4, 64},
                 .buffer = std::vector<int4_t>(4 * 32, int4_t{0}),
                 .quantization = bwq});
    local_ctx.graph_tensor_to_handle[w.GetRaw()] = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, 128), ml_drift::DataType::kUint8);
    TensorMLD out = FullyConnected(x, w);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto map,
                                    AppendGpuModelBuilder(local_ctx, {out}));
    EXPECT_EQ(materialize_calls, 0);
    EXPECT_FALSE(bwq->IsMaterialized());
    ml_drift::GpuModel model;
    ASSERT_OK(
        builder.GetGpuModel({map.at(x.GetRaw()).id,
                             local_ctx.graph_tensor_to_handle[w.GetRaw()].id},
                            {map.at(out.GetRaw()).id}, &model));
    EXPECT_THAT(model.const_tensors, SizeIs(2));
  }

  // 2. Without cached descriptors, lazy `bwq` materializes on demand.
  {
    MlDriftBuildContext local_ctx;
    ml_drift::GpuModelBuilder builder(context_.gpu_model_builder->gpu_info(),
                                      ml_drift::ModelHints{},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    local_ctx.gpu_model_builder = &builder;
    local_ctx.default_float_type = ml_drift::DataType::kFloat32;

    int materialize_calls = 0;
    using ZeroPointPresence = BlockwiseQuantization::ZeroPointPresence;
    BlockwiseQuantization::LazyOptions lazy_options{
        .zero_points = ZeroPointPresence::kMayHaveFloat,
    };
    auto bwq = BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, /*num_blocks=*/8,
        [&]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
          ++materialize_calls;
          return {.scales = std::vector<float>(8, 0.5f),
                  .float_zero_points = std::vector<float>(8, -2.0f)};
        },
        lazy_options);
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 64}});
    TensorMLD w({.name = "lazy_uncached.weight",
                 .type = Type::kI4,
                 .shape = {4, 64},
                 .buffer = std::vector<int4_t>(4 * 32, int4_t{0}),
                 .quantization = bwq});
    local_ctx.graph_tensor_to_handle[w.GetRaw()] = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, 128), ml_drift::DataType::kUint8);
    TensorMLD out = FullyConnected(x, w);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto map,
                                    AppendGpuModelBuilder(local_ctx, {out}));
    EXPECT_EQ(materialize_calls, 1);
    EXPECT_TRUE(bwq->IsMaterialized());
    ml_drift::GpuModel model;
    ASSERT_OK(
        builder.GetGpuModel({map.at(x.GetRaw()).id,
                             local_ctx.graph_tensor_to_handle[w.GetRaw()].id},
                            {map.at(out.GetRaw()).id}, &model));
    EXPECT_THAT(model.const_tensors, SizeIs(2));
  }

  // 3. Cached `:scale:` without `:zp:` for a float-ZP lazy weight falls
  // through to materialize instead of dropping zero points.
  {
    absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared;
    const int dt = static_cast<int>(ml_drift::DataType::kFloat32);
    shared.emplace(absl::StrCat("lazy_partial.weight:scale:", dt),
                   make_desc(std::vector<float>(8, 0.25f)));

    MlDriftBuildContext local_ctx;
    ml_drift::GpuModelBuilder builder(context_.gpu_model_builder->gpu_info(),
                                      ml_drift::ModelHints{},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    local_ctx.gpu_model_builder = &builder;
    local_ctx.default_float_type = ml_drift::DataType::kFloat32;
    local_ctx.shared_weight_descriptors = &shared;

    int materialize_calls = 0;
    using ZeroPointPresence = BlockwiseQuantization::ZeroPointPresence;
    BlockwiseQuantization::LazyOptions lazy_options{
        .zero_points = ZeroPointPresence::kMayHaveFloat,
    };
    auto bwq = BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, /*num_blocks=*/8,
        [&]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
          ++materialize_calls;
          return {.scales = std::vector<float>(8, 0.5f),
                  .float_zero_points = std::vector<float>(8, -2.0f)};
        },
        lazy_options);
    TensorMLD x({.type = Type::kFP32, .shape = {1, 2, 64}});
    TensorMLD w({.name = "lazy_partial.weight",
                 .type = Type::kI4,
                 .shape = {4, 64},
                 .buffer = std::vector<int4_t>(4 * 32, int4_t{0}),
                 .quantization = bwq});
    local_ctx.graph_tensor_to_handle[w.GetRaw()] = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, 128), ml_drift::DataType::kUint8);
    TensorMLD out = FullyConnected(x, w);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto map,
                                    AppendGpuModelBuilder(local_ctx, {out}));
    EXPECT_EQ(materialize_calls, 1);
    EXPECT_TRUE(bwq->IsMaterialized());
    EXPECT_TRUE(local_ctx.weight_name_to_handle.contains(
        absl::StrCat("lazy_partial.weight:zp:", dt)));
    ml_drift::GpuModel model;
    ASSERT_OK(
        builder.GetGpuModel({map.at(x.GetRaw()).id,
                             local_ctx.graph_tensor_to_handle[w.GetRaw()].id},
                            {map.at(out.GetRaw()).id}, &model));
    EXPECT_THAT(model.const_tensors, SizeIs(2));
  }
}

TEST_F(MlDriftConversionTest, AppleInlineQuantizedMppForNarrowPrefillFc) {
  ml_drift::GpuInfo m5_gpu = env_.device().GetInfo();
  ml_drift::GetGpuInfoFromDeviceDescription("Apple M5 Max",
                                            ml_drift::GpuApi::kMetal, &m5_gpu);
  m5_gpu.apple_info.SetComputeUnits(40);
  m5_gpu.supported_wave_sizes = {32};
  m5_gpu.metal_info.language_version =
      ml_drift::MetalLanguageVersion::kMetal4_0;
  m5_gpu.metal_info.max_work_group_size_x = 1024;
  m5_gpu.metal_info.max_work_group_size_y = 1024;
  m5_gpu.metal_info.max_work_group_size_z = 1024;
  m5_gpu.metal_info.buffer_max_size = uint64_t{1} << 32;
  m5_gpu.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  m5_gpu.metal_info.has_bugs_with_mpp = false;
  ASSERT_TRUE(m5_gpu.SupportsAppleWaveMatrix16x16x16());

  auto build_blockwise_int4_fc =
      [&](int num_tokens, int out_channels, int in_channels, int block_size,
          bool with_zp = false, bool with_bias = false,
          float scale_val = 0.25f) -> absl::StatusOr<ml_drift::GpuModel> {
    MlDriftBuildContext local_ctx;
    ml_drift::GpuModelBuilder builder(m5_gpu, {},
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    local_ctx.gpu_model_builder = &builder;
    local_ctx.default_float_type = ml_drift::DataType::kFloat16;

    const int num_blocks = out_channels * (in_channels / block_size);
    TensorMLD x({.type = Type::kFP32, .shape = {1, num_tokens, in_channels}});
    TensorMLD w(
        {.name = absl::StrCat("narrow_int4_", out_channels, "_b", block_size,
                              ".weight"),
         .type = Type::kI4,
         .shape = {out_channels, in_channels},
         .buffer = std::vector<int4_t>(
             static_cast<size_t>(out_channels) * (in_channels / 2), int4_t{0}),
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::vector<float>(num_blocks, scale_val),
             /*zero_points=*/
                 with_zp ? std::vector<int64_t>(num_blocks, 2)
                         : std::vector<int64_t>{},
             block_size, /*quantized_dimension=*/0)});
    const auto w_handle = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, out_channels * in_channels / 2),
        ml_drift::DataType::kUint8);
    local_ctx.graph_tensor_to_handle[w.GetRaw()] = w_handle;

    TensorMLD out = [&]() {
      if (with_bias) {
        TensorMLD bias({.type = Type::kFP32,
                        .shape = {out_channels},
                        .buffer = std::vector<float>(out_channels, 0.5f)});
        return FullyConnected(x, w, bias);
      }
      return FullyConnected(x, w);
    }();
    LRT_TENSOR_ASSIGN_OR_RETURN(auto map,
                                AppendGpuModelBuilder(local_ctx, {out}));
    ml_drift::GpuModel model;
    LRT_TENSOR_RETURN_IF_ERROR(
        builder.GetGpuModel({map.at(x.GetRaw()).id, w_handle.id},
                            {map.at(out.GetRaw()).id}, &model));
    return model;
  };

  const auto has_weights_conv =
      Contains(Field(&ml_drift::GpuNode::name, HasSubstr("weights_conv")));
  const auto has_inline_mpp =
      Contains(Field(&ml_drift::GpuNode::name,
                     HasSubstr("convolution_wave_matrix_apple_inline")));

  // Narrow GDN `ba` shape (N=64, K=256) at M=1024 and M=2048 uses
  // single-dispatch inline-INT4 ConvWaveMatrixApple with zero
  // WeightsConversion overhead.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel gdn_ba_1024,
      build_blockwise_int4_fc(/*num_tokens=*/1024, /*out_channels=*/64,
                              /*in_channels=*/256, /*block_size=*/32));
  EXPECT_THAT(gdn_ba_1024.nodes, has_inline_mpp);
  EXPECT_THAT(gdn_ba_1024.nodes, Not(has_weights_conv));
  EXPECT_EQ(gdn_ba_1024.nodes.size(), 1);

  // Coarse-block k256 narrow shared-expert shape (N=512, K=512) at M=2048 also
  // lowers directly to inline ConvWaveMatrixApple.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel shared_k256_2048,
      build_blockwise_int4_fc(/*num_tokens=*/2048, /*out_channels=*/512,
                              /*in_channels=*/512, /*block_size=*/256));
  EXPECT_THAT(shared_k256_2048.nodes, has_inline_mpp);
  EXPECT_THAT(shared_k256_2048.nodes, Not(has_weights_conv));
  EXPECT_EQ(shared_k256_2048.nodes.size(), 1);

  // Affine non-zero zero-point + bias on unaligned N=260 also lowers inline.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel zp_bias_260,
      build_blockwise_int4_fc(/*num_tokens=*/1024, /*out_channels=*/260,
                              /*in_channels=*/256, /*block_size=*/32,
                              /*with_zp=*/true, /*with_bias=*/true));
  EXPECT_THAT(zp_bias_260.nodes, has_inline_mpp);
  EXPECT_THAT(zp_bias_260.nodes, Not(has_weights_conv));
  EXPECT_EQ(zp_bias_260.nodes.size(), 1);

  // Small spatial (M=16) stays on FullyConnected
  // (`IsFullyConnectedRecommended`).
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel small_m_16,
      build_blockwise_int4_fc(/*num_tokens=*/16, /*out_channels=*/64,
                              /*in_channels=*/256, /*block_size=*/32));
  EXPECT_THAT(small_m_16.nodes, Not(has_inline_mpp));

  // Wide dense projection (N=2048 > default max_n=512) stays on standard
  // GpuModelBuilder cost model at M=1024.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel wide_1024,
      build_blockwise_int4_fc(/*num_tokens=*/1024, /*out_channels=*/2048,
                              /*in_channels=*/256, /*block_size=*/32));
  EXPECT_THAT(wide_1024.nodes, Not(has_inline_mpp));
  EXPECT_GT(wide_1024.nodes.size(), 1);

#ifndef _WIN32
  // Explicit opt-out (`LRT_APPLE_INLINE_MPP_MAX_N=0`) restores standard path.
  const char* prev_env = std::getenv("LRT_APPLE_INLINE_MPP_MAX_N");
  const std::string saved_env = prev_env != nullptr ? prev_env : "";
  const bool had_env = prev_env != nullptr;
  ASSERT_EQ(setenv("LRT_APPLE_INLINE_MPP_MAX_N", "0", 1), 0);
  auto opt_out_or =
      build_blockwise_int4_fc(/*num_tokens=*/1024, /*out_channels=*/64,
                              /*in_channels=*/256, /*block_size=*/32);
  if (had_env) {
    setenv("LRT_APPLE_INLINE_MPP_MAX_N", saved_env.c_str(), 1);
  } else {
    unsetenv("LRT_APPLE_INLINE_MPP_MAX_N");
  }
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const ml_drift::GpuModel opt_out,
                                  std::move(opt_out_or));
  EXPECT_THAT(opt_out.nodes, Not(has_inline_mpp));
  EXPECT_GT(opt_out.nodes.size(), 1);
#endif
}

TEST_F(MlDriftConversionTest, AppleInlineInt8MppForNarrowPerChannelPrefillFc) {
  ml_drift::GpuInfo m5_gpu = env_.device().GetInfo();
  ml_drift::GetGpuInfoFromDeviceDescription("Apple M5 Max",
                                            ml_drift::GpuApi::kMetal, &m5_gpu);
  m5_gpu.apple_info.SetComputeUnits(40);
  m5_gpu.supported_wave_sizes = {32};
  m5_gpu.metal_info.language_version =
      ml_drift::MetalLanguageVersion::kMetal4_0;
  m5_gpu.metal_info.max_work_group_size_x = 1024;
  m5_gpu.metal_info.max_work_group_size_y = 1024;
  m5_gpu.metal_info.max_work_group_size_z = 1024;
  m5_gpu.metal_info.buffer_max_size = uint64_t{1} << 32;
  m5_gpu.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  m5_gpu.metal_info.has_bugs_with_mpp = false;
  ASSERT_TRUE(m5_gpu.SupportsAppleWaveMatrix16x16x16());

  auto build_per_channel_fc =
      [&](Type w_type, int num_tokens, int out_channels,
          int in_channels) -> absl::StatusOr<ml_drift::GpuModel> {
    MlDriftBuildContext local_ctx;
    ml_drift::GpuModelBuilder builder(m5_gpu, {},
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    local_ctx.gpu_model_builder = &builder;
    local_ctx.default_float_type = ml_drift::DataType::kFloat16;
    local_ctx.allow_8bit_convs = true;

    TensorMLD x({.type = Type::kFP32, .shape = {1, num_tokens, in_channels}});
    TensorMLD w({.name = absl::StrCat("pc_narrow_", out_channels, ".weight"),
                 .type = w_type,
                 .shape = {out_channels, in_channels},
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     std::vector<float>(out_channels, 0.25f),
                     std::vector<int64_t>(out_channels, 0),
                     /*quantized_dimension=*/0)});
    const int weight_bytes = w_type == Type::kI4
                                 ? out_channels * in_channels / 2
                                 : out_channels * in_channels;
    const auto w_handle = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, weight_bytes), ml_drift::DataType::kUint8);
    const auto sum_i_handle = builder.AddTensor(
        ml_drift::BHWC(1, 1, 1, out_channels), ml_drift::DataType::kInt32);
    local_ctx.graph_tensor_to_handle[w.GetRaw()] = w_handle;
    local_ctx.weight_sum_i[w.GetRaw()] = sum_i_handle;

    TensorMLD out = FullyConnected(x, w);
    LRT_TENSOR_ASSIGN_OR_RETURN(auto map,
                                AppendGpuModelBuilder(local_ctx, {out}));
    ml_drift::GpuModel model;
    LRT_TENSOR_RETURN_IF_ERROR(builder.GetGpuModel(
        {map.at(x.GetRaw()).id, w_handle.id, sum_i_handle.id},
        {map.at(out.GetRaw()).id}, &model));
    return model;
  };

  const auto has_inline_i8 =
      Contains(Field(&ml_drift::GpuNode::name,
                     HasSubstr("convolution_int8_wave_matrix_apple_inline")));

  // Narrow per-channel INT8 (N=64) and INT4 (N=256) at M=1024 lower to
  // `quantize` + inline `convolution_int8_wave_matrix_apple_inline` (2 nodes,
  // zero WeightsConversion).
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel i8_narrow,
      build_per_channel_fc(Type::kI8, /*num_tokens=*/1024, /*out_channels=*/64,
                           /*in_channels=*/256));
  EXPECT_THAT(i8_narrow.nodes, has_inline_i8);
  EXPECT_EQ(i8_narrow.nodes.size(), 2);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel i4_narrow,
      build_per_channel_fc(Type::kI4, /*num_tokens=*/1024, /*out_channels=*/256,
                           /*in_channels=*/256));
  EXPECT_THAT(i4_narrow.nodes, has_inline_i8);
  EXPECT_EQ(i4_narrow.nodes.size(), 2);

  // Wide per-channel INT8 (N=2048 > default max_n=512) stays on standard path.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel i8_wide,
      build_per_channel_fc(Type::kI8, /*num_tokens=*/1024,
                           /*out_channels=*/2048, /*in_channels=*/256));
  EXPECT_THAT(i8_wide.nodes, Not(has_inline_i8));
  EXPECT_GT(i8_wide.nodes.size(), 2);

  // Unaligned narrow N=260 lowers to inline INT8 MPP.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const ml_drift::GpuModel i8_260,
      build_per_channel_fc(Type::kI8, /*num_tokens=*/1024, /*out_channels=*/260,
                           /*in_channels=*/256));
  EXPECT_THAT(i8_260.nodes, has_inline_i8);
  EXPECT_EQ(i8_260.nodes.size(), 2);

#ifndef _WIN32
  // Explicit opt-out (`LRT_APPLE_INLINE_MPP_MAX_N=0`) disables inline INT8 MPP.
  const char* prev_env = std::getenv("LRT_APPLE_INLINE_MPP_MAX_N");
  const std::string saved_env = prev_env != nullptr ? prev_env : "";
  const bool had_env = prev_env != nullptr;
  ASSERT_EQ(setenv("LRT_APPLE_INLINE_MPP_MAX_N", "0", 1), 0);
  auto i8_opt_out_or =
      build_per_channel_fc(Type::kI8, /*num_tokens=*/1024, /*out_channels=*/64,
                           /*in_channels=*/256);
  if (had_env) {
    setenv("LRT_APPLE_INLINE_MPP_MAX_N", saved_env.c_str(), 1);
  } else {
    unsetenv("LRT_APPLE_INLINE_MPP_MAX_N");
  }
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const ml_drift::GpuModel i8_opt_out,
                                  std::move(i8_opt_out_or));
  EXPECT_THAT(i8_opt_out.nodes, Not(has_inline_i8));
#endif
}

TEST_F(MlDriftConversionTest, BroadcastMulAndResidualAddLinkIntoProducer) {
  // Models gated shared-expert MoE epilogue: `routed + Mul(shared_down, gate)`
  // where `gate` (`[1, 1, 1]`) and `routed` (`[1, 1, 64]`) are ready before
  // `shared_down` (`[1, 1, 64]`). Both broadcast `Mul` and residual `Add` must
  // fuse into the producer kernel (`1` total node).
  TensorMLD routed({.type = Type::kFP32, .shape = {1, 1, 64}});
  TensorMLD gate({.type = Type::kFP32, .shape = {1, 1, 1}});
  TensorMLD x({.type = Type::kFP32, .shape = {1, 1, 32}});
  TensorMLD w(
      {.name = "shared_down.weight", .type = Type::kFP32, .shape = {64, 32}});
  context_.graph_tensor_to_handle[w.GetRaw()] =
      model_builder_->AddConstantTensor(
          CreateDummyFCWeight(*model_builder_, w, context_.default_float_type));
  TensorMLD shared_down = FullyConnected(x, w);
  TensorMLD scaled = Mul(shared_down, gate);
  TensorMLD out = Add(routed, scaled);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto map,
                                  AppendGpuModelBuilder(context_, {out}));

  ml_drift::GpuModel model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel(
      {map.at(routed.GetRaw()).id, map.at(gate.GetRaw()).id,
       map.at(x.GetRaw()).id},
      {map.at(out.GetRaw()).id}, &model));
  ASSERT_EQ(model.nodes.size(), 1);
  EXPECT_THAT(model.nodes[0].name, HasSubstr("mul"));
  EXPECT_THAT(model.nodes[0].name, HasSubstr("add"));

  // Swapped broadcast operand order `Mul(gate, shared_down)` also links.
  {
    MlDriftBuildContext ctx;
    ml_drift::GpuModelBuilder builder(env_.device().GetInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat32;
    TensorMLD g({.type = Type::kFP32, .shape = {1, 1, 1}});
    TensorMLD inp({.type = Type::kFP32, .shape = {1, 1, 32}});
    TensorMLD wt(
        {.name = "swap.weight", .type = Type::kFP32, .shape = {64, 32}});
    ctx.graph_tensor_to_handle[wt.GetRaw()] = builder.AddConstantTensor(
        CreateDummyFCWeight(builder, wt, ctx.default_float_type));
    TensorMLD prod = Mul(g, FullyConnected(inp, wt));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto m, AppendGpuModelBuilder(ctx, {prod}));
    ml_drift::GpuModel gm;
    ASSERT_OK(builder.GetGpuModel({m.at(g.GetRaw()).id, m.at(inp.GetRaw()).id},
                                  {m.at(prod.GetRaw()).id}, &gm));
    EXPECT_EQ(gm.nodes.size(), 1);
  }

  // Non-commutative `Sub(shared_down, gate)` links into FC (1 node), while
  // `Sub(gate, shared_down)` does NOT swap operands and stays on the broadcast
  // fallback (2 nodes), preserving operand order.
  for (bool gate_first : {false, true}) {
    MlDriftBuildContext ctx;
    ml_drift::GpuModelBuilder builder(env_.device().GetInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat32;
    TensorMLD g({.type = Type::kFP32, .shape = {1, 1, 1}});
    TensorMLD inp({.type = Type::kFP32, .shape = {1, 1, 32}});
    TensorMLD wt(
        {.name = "sub.weight", .type = Type::kFP32, .shape = {64, 32}});
    ctx.graph_tensor_to_handle[wt.GetRaw()] = builder.AddConstantTensor(
        CreateDummyFCWeight(builder, wt, ctx.default_float_type));
    TensorMLD fc = FullyConnected(inp, wt);
    TensorMLD diff = gate_first ? Sub(g, fc) : Sub(fc, g);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto m, AppendGpuModelBuilder(ctx, {diff}));
    ml_drift::GpuModel gm;
    ASSERT_OK(builder.GetGpuModel({m.at(g.GetRaw()).id, m.at(inp.GetRaw()).id},
                                  {m.at(diff.GetRaw()).id}, &gm));
    if (gate_first) {
      EXPECT_EQ(gm.nodes.size(), 2);
    } else {
      ASSERT_EQ(gm.nodes.size(), 1);
      EXPECT_THAT(gm.nodes[0].name, HasSubstr("sub"));
    }
  }

  // Multi-consumer fan-out on `scaled` prevents `Add` from merging into FC.
  {
    MlDriftBuildContext ctx;
    ml_drift::GpuModelBuilder builder(env_.device().GetInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat32;
    TensorMLD r({.type = Type::kFP32, .shape = {1, 1, 64}});
    TensorMLD g({.type = Type::kFP32, .shape = {1, 1, 1}});
    TensorMLD inp({.type = Type::kFP32, .shape = {1, 1, 32}});
    TensorMLD wt(
        {.name = "fanout.weight", .type = Type::kFP32, .shape = {64, 32}});
    ctx.graph_tensor_to_handle[wt.GetRaw()] = builder.AddConstantTensor(
        CreateDummyFCWeight(builder, wt, ctx.default_float_type));
    TensorMLD sc = Mul(FullyConnected(inp, wt), g);
    TensorMLD sum = Add(r, sc);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto m,
                                    AppendGpuModelBuilder(ctx, {sc, sum}));
    ml_drift::GpuModel gm;
    ASSERT_OK(builder.GetGpuModel(
        {m.at(r.GetRaw()).id, m.at(g.GetRaw()).id, m.at(inp.GetRaw()).id},
        {m.at(sc.GetRaw()).id, m.at(sum.GetRaw()).id}, &gm));
    EXPECT_GT(gm.nodes.size(), 1);
  }

  // Two-sided broadcast (`[1, 4, 1]` with `[1, 1, 64]`) stays on fallback.
  {
    MlDriftBuildContext ctx;
    ml_drift::GpuModelBuilder builder(env_.device().GetInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat32;
    TensorMLD a({.type = Type::kFP32, .shape = {1, 4, 1}});
    TensorMLD inp({.type = Type::kFP32, .shape = {1, 1, 32}});
    TensorMLD wt(
        {.name = "twoside.weight", .type = Type::kFP32, .shape = {64, 32}});
    ctx.graph_tensor_to_handle[wt.GetRaw()] = builder.AddConstantTensor(
        CreateDummyFCWeight(builder, wt, ctx.default_float_type));
    TensorMLD prod = Mul(FullyConnected(inp, wt), a);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto m, AppendGpuModelBuilder(ctx, {prod}));
    ml_drift::GpuModel gm;
    ASSERT_OK(builder.GetGpuModel({m.at(a.GetRaw()).id, m.at(inp.GetRaw()).id},
                                  {m.at(prod.GetRaw()).id}, &gm));
    EXPECT_GT(gm.nodes.size(), 1);
  }
}

#ifndef _WIN32
TEST(MlDriftDesktopOpenClHoistedFcTest, RoutesSmallBatchVerifyAndNarrowDecode) {
  struct ScopedEnv {
    const char* key;
    std::string prev;
    bool had_prev = false;
    explicit ScopedEnv(const char* k, const char* val) : key(k) {
      if (const char* old = std::getenv(key); old != nullptr) {
        had_prev = true;
        prev = old;
      }
      if (val != nullptr) {
        setenv(key, val, 1);
      } else {
        unsetenv(key);
      }
    }
    ~ScopedEnv() {
      if (had_prev) {
        setenv(key, prev.c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  };

  auto has_hoisted_node = [](const std::string& device_desc, int seq_len,
                             int out_ch, int in_ch,
                             bool use_fp16) -> absl::StatusOr<bool> {
    ml_drift::GpuInfo gpu_info;
    ml_drift::GetGpuInfoFromDeviceDescription(
        device_desc, ml_drift::GpuApi::kOpenCl, &gpu_info);
    gpu_info.opencl_info.compute_units_count = 16;
    if (use_fp16) {
      gpu_info.opencl_info.extensions.push_back("cl_khr_fp16");
      gpu_info.opencl_info.supports_fp16 = true;
    }
    ml_drift::GpuModelBuilder builder(
        gpu_info, ml_drift::ModelHints(),
        use_fp16 ? ml_drift::CalculationsPrecision::kF16
                 : ml_drift::CalculationsPrecision::kF32,
        ml_drift::TensorStorageType::kBuffer);
    MlDriftBuildContext ctx;
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type =
        use_fp16 ? ml_drift::DataType::kFloat16 : ml_drift::DataType::kFloat32;
    MlDriftDummyWeightCreator weight_creator(&builder);

    const int num_blocks = out_ch * (in_ch / 32);
    auto bwq = std::make_shared<BlockwiseQuantization>(
        std::vector<float>(num_blocks, 0.05f), ZeroPoints(),
        /*block_size=*/32, /*quantized_dimension=*/0);
    std::vector<int8_t> q_vals(static_cast<size_t>(out_ch) * in_ch, int8_t{1});
    TensorMLD x(
        {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, in_ch}});
    TensorMLD w({.name = "w",
                 .type = Type::kI8,
                 .shape = {out_ch, in_ch},
                 .buffer = OwningCpuBuffer::Copy<Type::kI8>(q_vals),
                 .quantization = bwq});
    TensorMLD out = FullyConnected(x, w);
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ctx.graph_tensor_to_handle[TensorHandle(w).GetRaw()],
        weight_creator.CreateFcWeights<int8_t>(w, absl::MakeConstSpan(q_vals),
                                               ctx.default_float_type));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto map, AppendGpuModelBuilder(ctx, {out}));
    ml_drift::GpuModel model;
    LRT_TENSOR_RETURN_IF_ERROR(builder.GetGpuModel(
        {map.at(x.GetRaw()).id}, {map.at(out.GetRaw()).id}, &model));
    for (const auto& node : model.nodes) {
      if (absl::StrContains(node.name, "_hoisted")) return true;
    }
    return false;
  };

  {
    ScopedEnv unset_env("LRT_OPENCL_HOISTED_FC", nullptr);
    // Desktop OpenCL small-batch verify (`W=4, 5`) routes to hoisted FC.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_w4, has_hoisted_node("NVIDIA H100", /*seq_len=*/4,
                                    /*out_ch=*/2048, /*in_ch=*/256,
                                    /*use_fp16=*/false));
    EXPECT_TRUE(h_w4);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_w5, has_hoisted_node("NVIDIA H100", /*seq_len=*/5,
                                    /*out_ch=*/2048, /*in_ch=*/256,
                                    /*use_fp16=*/false));
    EXPECT_TRUE(h_w5);
    // Narrow `W=1` (`dst_slices = 65 <= 128`) routes to hoisted FC, while wide
    // `W=1` (`dst_slices = 512 > 128`) stays on native `FullyConnected`.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_w1_narrow, has_hoisted_node("NVIDIA H100", /*seq_len=*/1,
                                           /*out_ch=*/260, /*in_ch=*/256,
                                           /*use_fp16=*/false));
    EXPECT_TRUE(h_w1_narrow);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_w1_wide, has_hoisted_node("NVIDIA H100", /*seq_len=*/1,
                                         /*out_ch=*/2048, /*in_ch=*/256,
                                         /*use_fp16=*/false));
    EXPECT_FALSE(h_w1_wide);
    // Prefill (`W=16 > 8`) and mobile Adreno (`W=4`, normal scales) stay off.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_prefill, has_hoisted_node("NVIDIA H100", /*seq_len=*/16,
                                         /*out_ch=*/2048, /*in_ch=*/256,
                                         /*use_fp16=*/false));
    EXPECT_FALSE(h_prefill);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_adreno,
        has_hoisted_node("QUALCOMM Adreno(TM) 750", /*seq_len=*/4,
                         /*out_ch=*/2048, /*in_ch=*/256, /*use_fp16=*/true));
    EXPECT_FALSE(h_adreno);
  }
  {
    // Explicit `LRT_OPENCL_HOISTED_FC=0` opts out even on desktop verify.
    ScopedEnv opt_out("LRT_OPENCL_HOISTED_FC", "0");
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_w4, has_hoisted_node("NVIDIA H100", /*seq_len=*/4,
                                    /*out_ch=*/2048, /*in_ch=*/256,
                                    /*use_fp16=*/false));
    EXPECT_FALSE(h_w4);
  }
  {
    // Explicit `LRT_OPENCL_HOISTED_FC=1` opts in on wide `W=1`.
    ScopedEnv opt_in("LRT_OPENCL_HOISTED_FC", "1");
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        bool h_w1_wide, has_hoisted_node("NVIDIA H100", /*seq_len=*/1,
                                         /*out_ch=*/2048, /*in_ch=*/256,
                                         /*use_fp16=*/false));
    EXPECT_TRUE(h_w1_wide);
  }
}

TEST_F(MlDriftConversionTest,
       EvictedLazyBlockwiseWeightsInFp16ProbePromotedScaleAndZeroPoint) {
  ml_drift::GpuInfo gpu_info;
  ml_drift::GetGpuInfoFromDeviceDescription(
      "QUALCOMM Adreno(TM) 750", ml_drift::GpuApi::kOpenCl, &gpu_info);
  gpu_info.opencl_info.compute_units_count = 16;
  gpu_info.opencl_info.extensions.push_back("cl_khr_fp16");
  gpu_info.opencl_info.supports_fp16 = true;
  ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                    ml_drift::CalculationsPrecision::kF16,
                                    ml_drift::TensorStorageType::kBuffer);

  constexpr int kOut = 4;
  constexpr int kIn = 64;
  constexpr int kBlockSize = 32;
  constexpr int kBlocks = kOut * (kIn / kBlockSize);
  const ml_drift::OHWI scale_shape(kOut, 1, 1, kIn / kBlockSize);

  absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared_descs;
  std::vector<float> dummy_vals(kBlocks, 0.0f);
  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> dummy_tensor;
  dummy_tensor.shape = scale_shape;
  dummy_tensor.spanned_data = absl::MakeSpan(dummy_vals);

  ml_drift::TensorDescriptor f32_scale_td =
      ml_drift::ScaleOrZeroPointToTensorDesc(gpu_info, dummy_tensor,
                                             ml_drift::DataType::kFloat32);
  f32_scale_td
      .UpdateToSupportedStorageType(gpu_info, f32_scale_td.GetBHWDCShape())
      .IgnoreError();
  ml_drift::TensorDescriptor f32_zp_td = f32_scale_td;

  const std::string weight_name = "evicted_lazy_fp16.weight";
  shared_descs.emplace(
      WeightParamKey(weight_name, "scale", ml_drift::DataType::kFloat32),
      f32_scale_td);
  shared_descs.emplace(
      WeightParamKey(weight_name, "zp", ml_drift::DataType::kFloat32),
      f32_zp_td);

  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat16;
  ctx.shared_weight_descriptors = &shared_descs;

  // Lazy BlockwiseQuantization stays unmaterialized (`scales` empty) and the
  // raw buffer is null (evicted after `Prepare()`). Both `FullyConnected` and
  // `EmbeddingLookup` must resolve `:scale:<kFloat32>` and `:zp:<kFloat32>`.
  auto evicted_bq = BlockwiseQuantization::CreateLazily(
      kBlockSize, /*quantized_dimension=*/0, kBlocks,
      []() -> BlockwiseQuantization::MaterializedBlockwiseParams { return {}; },
      BlockwiseQuantization::LazyOptions{
          .zero_points =
              BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat,
      });
  ASSERT_TRUE(evicted_bq->scales.empty());
  ASSERT_FALSE(evicted_bq->IsMaterialized());

  TensorMLD ids({.name = "ids", .type = Type::kI32, .shape = {1, 2}});
  TensorMLD w({.name = weight_name,
               .type = Type::kI4,
               .shape = {kOut, kIn},
               .quantization = evicted_bq});
  ml_drift::TensorDescriptor w_gpu_desc(ml_drift::DataType::kUint4,
                                        ml_drift::TensorStorageType::kBuffer,
                                        ml_drift::Layout::kLinear);
  w_gpu_desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, kOut * kIn));
  ml_drift::GpuModelBuilder::TensorHandle w_handle =
      builder.AddConstantTensor(std::move(w_gpu_desc));
  shared_descs.emplace(weight_name,
                       CopyDescriptorWithoutData(w_handle.tensor_desc));
  ctx.graph_tensor_to_handle[TensorHandle(w).GetRaw()] = w_handle;

  TensorMLD emb = EmbeddingLookup(ids, w);
  TensorMLD out = FullyConnected(emb, w);

  ASSERT_THAT(AppendGpuModelBuilder(ctx, {emb, out}), IsOk());
  EXPECT_FALSE(evicted_bq->IsMaterialized());

  const auto scale_handle_it = ctx.weight_name_to_handle.find(
      WeightParamKey(weight_name, "scale", ml_drift::DataType::kFloat32));
  ASSERT_NE(scale_handle_it, ctx.weight_name_to_handle.end());
  EXPECT_EQ(scale_handle_it->second.tensor_desc.GetDataType(),
            ml_drift::DataType::kFloat32);

  const auto zp_handle_it = ctx.weight_name_to_handle.find(
      WeightParamKey(weight_name, "zp", ml_drift::DataType::kFloat32));
  ASSERT_NE(zp_handle_it, ctx.weight_name_to_handle.end());
  EXPECT_EQ(zp_handle_it->second.tensor_desc.GetDataType(),
            ml_drift::DataType::kFloat32);
}

TEST_F(MlDriftConversionTest, SpatialFcWeightsInFp16DoNotProbeFp32CachedScale) {
  ml_drift::GpuInfo gpu_info;
  ml_drift::GetGpuInfoFromDeviceDescription(
      "QUALCOMM Adreno(TM) 750", ml_drift::GpuApi::kOpenCl, &gpu_info);
  gpu_info.opencl_info.compute_units_count = 16;
  gpu_info.opencl_info.extensions.push_back("cl_khr_fp16");
  gpu_info.opencl_info.supports_fp16 = true;
  ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                    ml_drift::CalculationsPrecision::kF16,
                                    ml_drift::TensorStorageType::kBuffer);

  constexpr int kOut = 4;
  constexpr int kH = 2;
  constexpr int kW = 1;
  constexpr int kIn = 4;
  const ml_drift::OHWI scale_shape(kOut, 1, 1, 1);

  auto make_scale_desc = [&](ml_drift::DataType dt) {
    std::vector<float> vals(kOut, 0.25f);
    ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> tensor;
    tensor.shape = scale_shape;
    tensor.spanned_data = absl::MakeSpan(vals);
    ml_drift::TensorDescriptor td =
        ml_drift::ScaleOrZeroPointToTensorDesc(gpu_info, tensor, dt);
    td.UpdateToSupportedStorageType(gpu_info, td.GetBHWDCShape()).IgnoreError();
    return td;
  };

  const std::string weight_name = "spatial_fc_fp16.weight";
  absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared_descs;
  shared_descs.emplace(
      WeightParamKey(weight_name, "scale", ml_drift::DataType::kFloat32),
      make_scale_desc(ml_drift::DataType::kFloat32));
  shared_descs.emplace(
      WeightParamKey(weight_name, "scale", ml_drift::DataType::kFloat16),
      make_scale_desc(ml_drift::DataType::kFloat16));

  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat16;
  ctx.shared_weight_descriptors = &shared_descs;

  // Spatial (`h > 1`) FC weights pass `allow_f32_scale_promotion = false`, so
  // FP16 lowering must resolve `:scale:<kFloat16>` rather than probing
  // `:scale:<kFloat32>` first.
  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, kH * kW * kIn}});
  TensorMLD w(
      {.name = weight_name,
       .type = Type::kI8,
       .shape = {kOut, kH, kW, kIn},
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>(kOut, 0.25f), std::vector<int64_t>(kOut, 0),
           /*quantized_dimension=*/0)});
  ml_drift::TensorDescriptor w_gpu_desc(ml_drift::DataType::kInt8,
                                        ml_drift::TensorStorageType::kBuffer,
                                        ml_drift::Layout::kLinear);
  w_gpu_desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, kOut * kH * kW * kIn));
  ml_drift::GpuModelBuilder::TensorHandle w_handle =
      builder.AddConstantTensor(std::move(w_gpu_desc));
  ctx.graph_tensor_to_handle[TensorHandle(w).GetRaw()] = w_handle;

  TensorMLD out = FullyConnected(x, w);
  ASSERT_THAT(AppendGpuModelBuilder(ctx, {out}), IsOk());

  const auto f16_scale_it = ctx.weight_name_to_handle.find(
      WeightParamKey(weight_name, "scale", ml_drift::DataType::kFloat16));
  ASSERT_NE(f16_scale_it, ctx.weight_name_to_handle.end());
  EXPECT_EQ(f16_scale_it->second.tensor_desc.GetDataType(),
            ml_drift::DataType::kFloat16);
  EXPECT_FALSE(ctx.weight_name_to_handle.contains(
      WeightParamKey(weight_name, "scale", ml_drift::DataType::kFloat32)));

  // Unmaterialized lazy BlockwiseQuantization with spatial (`h > 1`) FC
  // weights must also resolve `:scale:<kFloat16>` / `:zp:<kFloat16>` without
  // probing `:scale:<kFloat32>` / `:zp:<kFloat32>`.
  {
    constexpr int kBwqIn = 64;
    constexpr int kBlockSize = 32;
    constexpr int kBlocks = kOut * (kBwqIn / kBlockSize);
    const ml_drift::OHWI bwq_scale_shape(kOut, 1, 1, kBwqIn / kBlockSize);
    auto make_bwq_param_desc = [&](ml_drift::DataType dt) {
      std::vector<float> vals(kBlocks, 0.25f);
      ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> tensor;
      tensor.shape = bwq_scale_shape;
      tensor.spanned_data = absl::MakeSpan(vals);
      ml_drift::TensorDescriptor td =
          ml_drift::ScaleOrZeroPointToTensorDesc(gpu_info, tensor, dt);
      td.UpdateToSupportedStorageType(gpu_info, td.GetBHWDCShape())
          .IgnoreError();
      return td;
    };

    const std::string bwq_name = "spatial_lazy_bwq_fp16.weight";
    shared_descs.emplace(
        WeightParamKey(bwq_name, "scale", ml_drift::DataType::kFloat32),
        make_bwq_param_desc(ml_drift::DataType::kFloat32));
    shared_descs.emplace(
        WeightParamKey(bwq_name, "scale", ml_drift::DataType::kFloat16),
        make_bwq_param_desc(ml_drift::DataType::kFloat16));
    shared_descs.emplace(
        WeightParamKey(bwq_name, "zp", ml_drift::DataType::kFloat32),
        make_bwq_param_desc(ml_drift::DataType::kFloat32));
    shared_descs.emplace(
        WeightParamKey(bwq_name, "zp", ml_drift::DataType::kFloat16),
        make_bwq_param_desc(ml_drift::DataType::kFloat16));

    auto lazy_bq = BlockwiseQuantization::CreateLazily(
        kBlockSize, /*quantized_dimension=*/0, kBlocks,
        []() -> BlockwiseQuantization::MaterializedBlockwiseParams {
          return {};
        },
        BlockwiseQuantization::LazyOptions{
            .zero_points =
                BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat,
        });
    TensorMLD x_bwq(
        {.name = "x_bwq", .type = Type::kFP32, .shape = {1, kH * kW * kBwqIn}});
    TensorMLD w_bwq({.name = bwq_name,
                     .type = Type::kI4,
                     .shape = {kOut, kH, kW, kBwqIn},
                     .quantization = lazy_bq});
    ml_drift::TensorDescriptor bwq_gpu_desc(
        ml_drift::DataType::kUint4, ml_drift::TensorStorageType::kBuffer,
        ml_drift::Layout::kLinear);
    bwq_gpu_desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, kOut * kH * kW * kBwqIn));
    ml_drift::GpuModelBuilder::TensorHandle bwq_handle =
        builder.AddConstantTensor(std::move(bwq_gpu_desc));
    shared_descs.emplace(bwq_name,
                         CopyDescriptorWithoutData(bwq_handle.tensor_desc));
    ctx.graph_tensor_to_handle[TensorHandle(w_bwq).GetRaw()] = bwq_handle;

    TensorMLD out_bwq = FullyConnected(x_bwq, w_bwq);
    ASSERT_THAT(AppendGpuModelBuilder(ctx, {out_bwq}), IsOk());
    EXPECT_FALSE(lazy_bq->IsMaterialized());

    const auto bwq_f16_scale_it = ctx.weight_name_to_handle.find(
        WeightParamKey(bwq_name, "scale", ml_drift::DataType::kFloat16));
    ASSERT_NE(bwq_f16_scale_it, ctx.weight_name_to_handle.end());
    EXPECT_EQ(bwq_f16_scale_it->second.tensor_desc.GetDataType(),
              ml_drift::DataType::kFloat16);
    EXPECT_FALSE(ctx.weight_name_to_handle.contains(
        WeightParamKey(bwq_name, "scale", ml_drift::DataType::kFloat32)));
    const auto bwq_f16_zp_it = ctx.weight_name_to_handle.find(
        WeightParamKey(bwq_name, "zp", ml_drift::DataType::kFloat16));
    ASSERT_NE(bwq_f16_zp_it, ctx.weight_name_to_handle.end());
    EXPECT_EQ(bwq_f16_zp_it->second.tensor_desc.GetDataType(),
              ml_drift::DataType::kFloat16);
    EXPECT_FALSE(ctx.weight_name_to_handle.contains(
        WeightParamKey(bwq_name, "zp", ml_drift::DataType::kFloat32)));
  }
}
#endif  // _WIN32

TEST_F(MlDriftConversionTest,
       CommutativeMulBroadcastInput0VisitsBroadcastBeforeFullProducer) {
  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 1, 2, 4}});
  TensorMLD g({.name = "g", .type = Type::kFP32, .shape = {1, 1, 1, 4}});
  TensorMLD w({.name = "w",
               .type = Type::kFP32,
               .shape = {4, 4},
               .buffer = std::vector<float>(16, 0.25f)});
  TensorMLD broadcast_prod = Relu(g);
  TensorMLD fc_prod = FullyConnected(x, w);
  // Broadcast operand is on input 0; full-shape FC is on input 1.
  TensorMLD out = Mul(broadcast_prod, fc_prod);

  ASSERT_OK_AND_ASSIGN(auto map, AppendGpuModelBuilder(context_, {out}));
  const ml_drift::ValueId b_id = map.at(broadcast_prod.GetRaw()).id;
  const ml_drift::ValueId fc_id = map.at(fc_prod.GetRaw()).id;
  // Broadcast producer must be emitted strictly before FC producer so swapping
  // `fc_prod` to input 0 lets `LinkNodes` fuse `Mul` into `fc_prod`.
  EXPECT_LT(context_.producer_order.at(b_id),
            context_.producer_order.at(fc_id));
  ml_drift::GpuModel model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel(
      {map.at(x.GetRaw()).id, map.at(g.GetRaw()).id},
      {map.at(out.GetRaw()).id}, &model));
  ASSERT_EQ(model.nodes.size(), 2u);
  bool found_mul = false;
  for (const ml_drift::GpuNode& node : model.nodes) {
    EXPECT_THAT(node.outputs, Not(Contains(fc_id)));
    if (absl::StrContains(node.name, "mul")) {
      found_mul = true;
      EXPECT_THAT(node.inputs, Contains(b_id));
      ASSERT_GE(node.inputs.size(), 2u);
      EXPECT_NE(node.inputs[0], b_id);
    }
  }
  EXPECT_TRUE(found_mul);
}

TEST_F(MlDriftConversionTest,
       CommutativeMulMixedRankBroadcastMatchesBhwcShape) {
  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 2, 4}});
  TensorMLD g({.name = "g", .type = Type::kFP32, .shape = {1, 1, 1, 4}});
  TensorMLD w({.name = "w",
               .type = Type::kFP32,
               .shape = {4, 4},
               .buffer = std::vector<float>(16, 0.25f)});
  TensorMLD broadcast_prod = Relu(g);
  TensorMLD fc_prod = FullyConnected(x, w);
  // 4D broadcast input 0 + 3D full-shape input 1 produce 4D output {1,1,2,4}.
  TensorMLD out = Mul(broadcast_prod, fc_prod);

  ASSERT_OK_AND_ASSIGN(auto map, AppendGpuModelBuilder(context_, {out}));
  const ml_drift::ValueId b_id = map.at(broadcast_prod.GetRaw()).id;
  const ml_drift::ValueId fc_id = map.at(fc_prod.GetRaw()).id;
  EXPECT_LT(context_.producer_order.at(b_id),
            context_.producer_order.at(fc_id));
  ml_drift::GpuModel model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel(
      {map.at(x.GetRaw()).id, map.at(g.GetRaw()).id},
      {map.at(out.GetRaw()).id}, &model));
  ASSERT_EQ(model.nodes.size(), 2u);
  bool found_mul = false;
  for (const ml_drift::GpuNode& node : model.nodes) {
    EXPECT_THAT(node.outputs, Not(Contains(fc_id)));
    if (absl::StrContains(node.name, "mul")) {
      found_mul = true;
      EXPECT_THAT(node.inputs, Contains(b_id));
      ASSERT_GE(node.inputs.size(), 2u);
      EXPECT_NE(node.inputs[0], b_id);
    }
  }
  EXPECT_TRUE(found_mul);
}

TEST_F(MlDriftConversionTest, AliasingNoOpDoesNotOverwriteProducerOrder) {
  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 1, 2, 4}});
  TensorMLD y({.name = "y", .type = Type::kFP32, .shape = {1, 1, 2, 4}});
  // Float pass-through `Dequantize` aliases its input handle without emitting
  // a new GPU node, so it must neither record an order for unproduced `x` nor
  // bump `first_prod` above `second_prod`.
  TensorMLD aliased_input = Dequantize(x);
  TensorMLD first_prod = Relu(aliased_input);
  TensorMLD second_prod = Relu(y);
  TensorMLD aliased_first = Dequantize(first_prod);
  // Request `first_prod`, `second_prod`, then `aliased_first` in order so
  // `aliased_first` lowers strictly after `second_prod`.
  ASSERT_OK_AND_ASSIGN(
      auto map,
      AppendGpuModelBuilder(context_, {first_prod, second_prod, aliased_first}));
  const ml_drift::ValueId x_id = map.at(x.GetRaw()).id;
  const ml_drift::ValueId first_id = map.at(first_prod.GetRaw()).id;
  const ml_drift::ValueId second_id = map.at(second_prod.GetRaw()).id;
  EXPECT_EQ(map.at(aliased_input.GetRaw()).id, x_id);
  EXPECT_EQ(map.at(aliased_first.GetRaw()).id, first_id);
  EXPECT_EQ(context_.producer_order.count(x_id), 0u);
  EXPECT_LT(context_.producer_order.at(first_id),
            context_.producer_order.at(second_id));
}

TEST_F(MlDriftConversionTest,
       CommutativeAddPrefersProducedOverPreRegisteredHighIdInput) {
  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 1, 2, 4}});
  TensorMLD high_input(
      {.name = "high_input", .type = Type::kFP32, .shape = {1, 1, 2, 4}});
  // `Sub` runs before `Add` and registers `sub_prod` (its output) before
  // `high_input` (its input 0), so by the time `Add` lowers, both operands are
  // already in `graph_tensor_to_handle` with `high_input.id > sub_prod.id`.
  TensorMLD sub_prod = Sub(high_input, x);
  TensorMLD out = Add(high_input, sub_prod);

  ASSERT_OK_AND_ASSIGN(auto map, AppendGpuModelBuilder(context_, {out}));
  const ml_drift::ValueId in_id = map.at(high_input.GetRaw()).id;
  const ml_drift::ValueId sub_id = map.at(sub_prod.GetRaw()).id;
  EXPECT_GT(in_id, sub_id);
  EXPECT_EQ(context_.producer_order.count(in_id), 0u);
  EXPECT_GT(context_.producer_order.at(sub_id), 0u);
  ml_drift::GpuModel model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel(
      {map.at(x.GetRaw()).id, in_id}, {map.at(out.GetRaw()).id}, &model));
  ASSERT_EQ(model.nodes.size(), 1u);
  EXPECT_THAT(model.nodes[0].name, HasSubstr("add"));
}

TEST_F(MlDriftConversionTest,
       CommutativeAddMixedDtypeCastsBeforeChoosingSwapOrder) {
  TensorMLD x({.name = "x", .type = Type::kFP32, .shape = {1, 1, 2, 4}});
  TensorMLD w({.name = "w",
               .type = Type::kFP32,
               .shape = {4, 4},
               .buffer = std::vector<float>(16, 0.25f)});
  TensorMLD fc_f16 = FullyConnected(x, w);
  TensorMLD residual_f32(
      {.name = "residual_f32", .type = Type::kFP32, .shape = {1, 1, 2, 4}});
  // `fc_f16` lowers to FP16 under `default_float_type = kFloat16` while
  // `residual_f32` stays FP32 (pre-registered). The FP32 -> FP16 `Cast` is
  // emitted after `fc_f16` and should be placed at input 0 of `Add`.
  TensorMLD out = Add(fc_f16, residual_f32);

  context_.default_float_type = ml_drift::DataType::kFloat16;
  context_.graph_tensor_to_handle[residual_f32.GetRaw()] =
      context_.gpu_model_builder->AddTensor(ml_drift::BHWC(1, 1, 2, 4),
                                            ml_drift::DataType::kFloat32);
  ASSERT_OK_AND_ASSIGN(auto map, AppendGpuModelBuilder(context_, {out}));
  // `Add` swapped the newly-emitted `Cast` (higher `producer_order` than
  // `fc_f16`) into input 0 so `LinkNodes` can fuse `Add` into `Cast` without an
  // extra standalone dispatch.
  ml_drift::GpuModel model;
  ASSERT_OK(context_.gpu_model_builder->GetGpuModel(
      {map.at(x.GetRaw()).id, map.at(residual_f32.GetRaw()).id},
      {map.at(out.GetRaw()).id}, &model));
  const ml_drift::ValueId fc_id = map.at(fc_f16.GetRaw()).id;
  bool found_add = false;
  for (const ml_drift::GpuNode& node : model.nodes) {
    if (absl::StrContains(node.name, "add")) {
      found_add = true;
      EXPECT_THAT(node.name, HasSubstr("cast"));
      EXPECT_THAT(node.inputs, Contains(fc_id));
      ASSERT_GE(node.inputs.size(), 2u);
      EXPECT_NE(node.inputs[0], fc_id);
    }
  }
  EXPECT_TRUE(found_add);
}

}  // namespace litert::tensor
