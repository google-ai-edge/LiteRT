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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/any.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/cl/cl_command_queue.h"  // from @ml_drift
#include "ml_drift/cl/environment.h"  // from @ml_drift
#include "ml_drift/cl/inference_context.h"  // from @ml_drift
#include "ml_drift/cl/opencl_wrapper.h"  // from @ml_drift
#include "ml_drift/cl/tensor.h"  // from @ml_drift
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/compiler_options.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "tensor/arithmetic.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/metal_decode_quantized_fc.h"
#include "tensor/backends/ml_drift/ml_drift_buffer.h"
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/backends/testing/numerical_test_bridge.h"
#include "tensor/backends/testing/numerical_test_suite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/graph_traversal.h"
#include "tensor/internal/type_id.h"
#include "tensor/runners/ml_drift/ml_drift_dummy_weight_creator.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"

#define XNN_EXTRA_BYTES 16

namespace litert::tensor {
namespace {

// Uploads the int8 values `data` to the input tensor `id` of `ic`, which has no
// `SetInputTensor` overload for int8 tensors.
absl::Status UploadInt8Tensor(ml_drift::cl::InferenceContext& ic,
                              ml_drift::ValueId id,
                              absl::Span<const std::byte> data,
                              ml_drift::cl::CLCommandQueue* queue) {
  ml_drift::cl::Tensor* gpu_tensor = ic.GetTensor(id);
  if (gpu_tensor == nullptr) {
    return absl::NotFoundError(absl::StrCat("Tensor ", id, " not found."));
  }
  ml_drift::TensorDescriptor descriptor = gpu_tensor->GetDescriptor();
  descriptor.UploadData(reinterpret_cast<const int8_t*>(data.data()));
  return gpu_tensor->UploadDescriptorData(descriptor, queue);
}

class MlDriftTestBackendBridge : public TestBackendBridge {
 public:
  explicit MlDriftTestBackendBridge(ml_drift::CalculationsPrecision precision =
                                        ml_drift::CalculationsPrecision::kF32)
      : precision_(precision) {}

  ~MlDriftTestBackendBridge() override {
    if (env_.queue()) {
      (void)env_.queue()->WaitForCompletion();
    }
  }

  const std::vector<std::string>& last_node_names() const {
    return last_node_names_;
  }
  const std::vector<std::string>& node_names() const {
    return last_node_names_;
  }

  absl::Status Initialize() override {
    LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::LoadOpenCL());
    LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateEnvironment(&env_));
    if (precision_ == ml_drift::CalculationsPrecision::kF16 &&
        !env_.device().GetInfo().SupportsFP16()) {
      precision_ = ml_drift::CalculationsPrecision::kF32;
    }
    ml_drift::CreateGpuModelInfo ci = {
        .precision = precision_,
        .storage_type =
            ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
    };
    model_builder_ = std::make_unique<ml_drift::GpuModelBuilder>(
        env_.device().GetInfo(), ci.hints, ci.precision, ci.storage_type);
    context_.gpu_model_builder = model_builder_.get();
    context_.default_float_type =
        precision_ == ml_drift::CalculationsPrecision::kF16
            ? ml_drift::DataType::kFloat16
            : ml_drift::DataType::kFloat32;
    dummy_weight_creator_ =
        std::make_unique<MlDriftDummyWeightCreator>(model_builder_.get());
    return absl::OkStatus();
  }

  absl::Status BuildGraph(absl::Span<const TensorHandle> inputs,
                          absl::Span<const TensorHandle> outputs) override {
    // 1. Process and pack constant FullyConnected weights automatically.
    LRT_TENSOR_ASSIGN_OR_RETURN(auto execution_plan, GetExecutionPlan(outputs));
    for (const auto* op : execution_plan) {
      if (op->GetTypeId() ==
              internal::TypeId::Get<graph::FullyConnectedOperation>() ||
          op->GetTypeId() ==
              internal::TypeId::Get<graph::EmbeddingLookupOperation>()) {
        const auto& weights_tensor = op->inputs[1];
        LRT_TENSOR_ASSIGN_OR_RETURN(auto info, graph::GetInfo(weights_tensor));
        if (info.buffer != nullptr &&
            !context_.graph_tensor_to_handle.contains(weights_tensor)) {
          auto locked_weights = info.buffer->Lock();
          ml_drift::GpuModelBuilder::TensorHandle tensor_handle;
          Tensor<MlDriftMixinTag> weights_tensor_wrapper(weights_tensor);
          if (info.type == Type::kFP32) {
            absl::Span<const float> weights_span(
                reinterpret_cast<const float*>(locked_weights.data()),
                locked_weights.size() / sizeof(float));
            LRT_TENSOR_ASSIGN_OR_RETURN(
                tensor_handle, dummy_weight_creator_->CreateFcWeights<float>(
                                   weights_tensor_wrapper, weights_span,
                                   context_.default_float_type));
          } else if (info.type == Type::kI8 || info.type == Type::kI4 ||
                     info.type == Type::kI2) {
            absl::Span<const int8_t> weights_span(
                reinterpret_cast<const int8_t*>(locked_weights.data()),
                locked_weights.size() / sizeof(int8_t));
            LRT_TENSOR_ASSIGN_OR_RETURN(
                tensor_handle, dummy_weight_creator_->CreateFcWeights<int8_t>(
                                   weights_tensor_wrapper, weights_span,
                                   context_.default_float_type));
          } else {
            return absl::UnimplementedError(
                "Unsupported weights type for FC rearrangement");
          }
          context_.graph_tensor_to_handle[weights_tensor] = tensor_handle;
        }
      }
    }

    // 2. Build the GPU model
    std::vector<TensorHandle> output_handles(outputs.begin(), outputs.end());
    auto status_or = AppendGpuModelBuilder(context_, output_handles);
    if (!status_or.ok()) {
      absl::Status s = status_or.status();
      if (s.code() == absl::StatusCode::kInvalidArgument &&
          absl::StrContains(s.message(), "does not implement")) {
        return absl::UnimplementedError(s.message());
      }
      return s;
    }
    tensor_to_handle_ = std::move(*status_or);

    std::vector<ml_drift::ValueId> graph_input_ids;
    for (const auto& input : inputs) {
      graph_input_ids.push_back(tensor_to_handle_.at(input.GetRaw()).id);
    }

    std::vector<ml_drift::ValueId> graph_output_ids;
    for (const auto& output : outputs) {
      graph_output_ids.push_back(tensor_to_handle_.at(output.GetRaw()).id);
    }

    ml_drift::GpuModel gpu_model;
    LRT_TENSOR_RETURN_IF_ERROR(model_builder_->GetGpuModel(
        graph_input_ids, graph_output_ids, &gpu_model));
    last_node_names_.clear();
    for (const auto& node : gpu_model.nodes) {
      last_node_names_.push_back(node.name);
    }

    ml_drift::CreateGpuModelInfo ci = {
        .precision = precision_,
        .storage_type =
            ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
    };
    LRT_TENSOR_RETURN_IF_ERROR(ic_.InitFromGpuModel(ci, &gpu_model, &env_));
    return absl::OkStatus();
  }

  absl::Status SetInput(const TensorHandle& tensor,
                        absl::Span<const std::byte> data) override {
    const auto& th = tensor_to_handle_.at(tensor.GetRaw());
    if (th.tensor_desc.GetDataType() == ml_drift::DataType::kFloat32 ||
        th.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16) {
      ml_drift::TensorFloat32 t;
      t.id = th.id;
      t.shape = th.tensor_desc.GetBHWCShape();
      t.data.assign(reinterpret_cast<const float*>(data.data()),
                    reinterpret_cast<const float*>(data.data() + data.size()));
      return ic_.SetInputTensor(t.id, t, env_.queue());
    } else if (th.tensor_desc.GetDataType() == ml_drift::DataType::kBool) {
      ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kBool> t;
      t.id = th.id;
      t.shape = th.tensor_desc.GetBHWCShape();
      t.data.assign(reinterpret_cast<const bool*>(data.data()),
                    reinterpret_cast<const bool*>(data.data() + data.size()));
      return ic_.SetInputTensor(t.id, t, env_.queue());
    } else if (th.tensor_desc.GetDataType() == ml_drift::DataType::kInt32) {
      ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32> t;
      t.id = th.id;
      t.shape = th.tensor_desc.GetBHWCShape();
      t.data.assign(
          reinterpret_cast<const int32_t*>(data.data()),
          reinterpret_cast<const int32_t*>(data.data() + data.size()));
      return ic_.SetInputTensor(t.id, t, env_.queue());
    } else if (th.tensor_desc.GetDataType() == ml_drift::DataType::kInt8) {
      return UploadInt8Tensor(ic_, th.id, data, env_.queue());
    }
    return absl::UnimplementedError(
        "Unsupported input type for ML Drift bridge");
  }

  absl::Status Execute() override {
    LRT_TENSOR_RETURN_IF_ERROR(ic_.AddToQueue(env_.queue()));
    return env_.queue()->WaitForCompletion();
  }

  absl::Status GetOutput(const TensorHandle& tensor,
                         absl::Span<std::byte> data) override {
    const auto& output_handle = tensor_to_handle_.at(tensor.GetRaw());
    if (output_handle.tensor_desc.GetDataType() == ml_drift::DataType::kBool) {
      ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kBool>
          output_tensor_bool;
      LRT_TENSOR_RETURN_IF_ERROR(ic_.GetOutputTensor(
          output_handle.id, env_.queue(), &output_tensor_bool));
      bool* dst = reinterpret_cast<bool*>(data.data());
      for (size_t i = 0; i < output_tensor_bool.data.size(); ++i) {
        dst[i] = output_tensor_bool.data[i];
      }
    } else if (output_handle.tensor_desc.GetDataType() ==
               ml_drift::DataType::kInt32) {
      ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32>
          output_tensor_int32;
      LRT_TENSOR_RETURN_IF_ERROR(ic_.GetOutputTensor(
          output_handle.id, env_.queue(), &output_tensor_int32));
      std::memcpy(data.data(), output_tensor_int32.data.data(), data.size());
    } else {
      ml_drift::TensorFloat32 output_tensor_float;
      LRT_TENSOR_RETURN_IF_ERROR(ic_.GetOutputTensor(
          output_handle.id, env_.queue(), &output_tensor_float));
      std::memcpy(data.data(), output_tensor_float.data.data(), data.size());
    }
    return absl::OkStatus();
  }

 private:
  ml_drift::CalculationsPrecision precision_ =
      ml_drift::CalculationsPrecision::kF32;
  std::vector<std::string> last_node_names_;
  ml_drift::cl::Environment env_;
  std::unique_ptr<ml_drift::GpuModelBuilder> model_builder_;
  MlDriftBuildContext context_;
  std::unique_ptr<MlDriftDummyWeightCreator> dummy_weight_creator_;

  absl::flat_hash_map<graph::Tensor, ml_drift::GpuModelBuilder::TensorHandle>
      tensor_to_handle_;
  ml_drift::cl::InferenceContext ic_;
};

struct MlDriftTraits {
  using Tag = MlDriftMixinTag;
  static std::unique_ptr<TestBackendBridge> CreateBridge() {
    return std::make_unique<MlDriftTestBackendBridge>();
  }
};

INSTANTIATE_TYPED_TEST_SUITE_P(MlDrift, NumericalTestSuite, MlDriftTraits);

using ::litert::tensor::IsOk;
using ::testing::FloatNear;
using ::testing::Not;
using ::testing::Pointwise;

using TensorMLD = Tensor<MlDriftMixinTag>;

class MlDriftConversionNumericalTest : public ::testing::Test {
 protected:
  struct TestTensor {
    TensorMLD tensor;
    std::any data;
  };

  void SetUp() override {
    ASSERT_OK(ml_drift::cl::LoadOpenCL());
    ASSERT_OK(ml_drift::cl::CreateEnvironment(&env_));
    ml_drift::CreateGpuModelInfo ci = {
        .precision = ml_drift::CalculationsPrecision::kF32,
        .storage_type =
            ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
    };
    model_builder_ = std::make_unique<ml_drift::GpuModelBuilder>(
        env_.device().GetInfo(), ci.hints, ci.precision, ci.storage_type);
    context_.gpu_model_builder = model_builder_.get();
    context_.default_float_type = ml_drift::DataType::kFloat32;
    dummy_weight_creator_ =
        std::make_unique<MlDriftDummyWeightCreator>(model_builder_.get());
  }

  void RunTest(TensorMLD output, const std::vector<TestTensor>& inputs,
               const std::vector<float>& expected_output);

  void RunTest(std::vector<TensorMLD> outputs,
               const std::vector<TestTensor>& inputs,
               const std::vector<std::vector<float>>& expected_outputs);

  ml_drift::cl::Environment env_;
  std::unique_ptr<ml_drift::GpuModelBuilder> model_builder_;
  MlDriftBuildContext context_;
  std::unique_ptr<MlDriftDummyWeightCreator> dummy_weight_creator_;
};

void MlDriftConversionNumericalTest::RunTest(
    TensorMLD output, const std::vector<TestTensor>& inputs,
    const std::vector<float>& expected_output) {
  RunTest(std::vector<TensorMLD>({output}), inputs, {expected_output});
}

void MlDriftConversionNumericalTest::RunTest(
    std::vector<TensorMLD> outputs, const std::vector<TestTensor>& inputs,
    const std::vector<std::vector<float>>& expected_outputs) {
  std::vector<TensorHandle> output_handles;
  for (const auto& output : outputs) {
    output_handles.push_back(output);
  }
  auto tensor_to_handle_or = AppendGpuModelBuilder(context_, output_handles);
  ASSERT_OK(tensor_to_handle_or);
  auto& tensor_to_handle = *tensor_to_handle_or;

  std::vector<ml_drift::ValueId> graph_input_ids;
  for (const auto& input : inputs) {
    graph_input_ids.push_back(tensor_to_handle.at(input.tensor.GetRaw()).id);
  }

  std::vector<ml_drift::ValueId> graph_output_ids;
  for (const auto& output : outputs) {
    graph_output_ids.push_back(tensor_to_handle.at(output.GetRaw()).id);
  }
  ml_drift::GpuModel gpu_model;
  ASSERT_OK(model_builder_->GetGpuModel(graph_input_ids, graph_output_ids,
                                        &gpu_model));

  ml_drift::cl::InferenceContext ic;
  ml_drift::CreateGpuModelInfo ci = {
      .precision = ml_drift::CalculationsPrecision::kF32,
      .storage_type =
          ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
  };
  ASSERT_OK(ic.InitFromGpuModel(ci, &gpu_model, &env_));

  for (const auto& input : inputs) {
    const auto& th = tensor_to_handle.at(input.tensor.GetRaw());
    if (const auto* float_data =
            std::any_cast<std::vector<float>>(&input.data)) {
      ml_drift::TensorFloat32 t;
      t.id = th.id;
      t.shape = th.tensor_desc.GetBHWCShape();
      t.data = *float_data;
      ASSERT_OK(ic.SetInputTensor(t.id, t, env_.queue()));
    } else if (const auto* bool_data =
                   std::any_cast<std::vector<bool>>(&input.data)) {
      ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kBool> t;
      t.id = th.id;
      t.shape = th.tensor_desc.GetBHWCShape();
      t.data.assign(bool_data->begin(), bool_data->end());
      ASSERT_OK(ic.SetInputTensor(t.id, t, env_.queue()));
    } else if (const auto* int8_data =
                   std::any_cast<std::vector<int8_t>>(&input.data)) {
      ASSERT_OK(UploadInt8Tensor(
          ic, th.id,
          absl::MakeConstSpan(
              reinterpret_cast<const std::byte*>(int8_data->data()),
              int8_data->size()),
          env_.queue()));
    } else if (const auto* int32_data =
                   std::any_cast<std::vector<int32_t>>(&input.data)) {
      ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32> t;
      t.id = th.id;
      t.shape = th.tensor_desc.GetBHWCShape();
      t.data.assign(int32_data->begin(), int32_data->end());
      ASSERT_OK(ic.SetInputTensor(t.id, t, env_.queue()));
    }
  }

  ASSERT_OK(ic.AddToQueue(env_.queue()));
  ASSERT_OK(env_.queue()->WaitForCompletion());

  ml_drift::TensorFloat32 output_tensor_float;
  ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kBool>
      output_tensor_bool;
  ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32>
      output_tensor_int32;
  for (int i = 0; i < outputs.size(); ++i) {
    const auto& output_handle = tensor_to_handle.at(outputs[i].GetRaw());
    if (output_handle.tensor_desc.GetDataType() == ml_drift::DataType::kBool) {
      ASSERT_OK(ic.GetOutputTensor(output_handle.id, env_.queue(),
                                   &output_tensor_bool));
      std::vector<float> actual_output_float;
      actual_output_float.reserve(output_tensor_bool.data.size());
      for (bool val : output_tensor_bool.data) {
        actual_output_float.push_back(val ? 1.0f : 0.0f);
      }
      EXPECT_THAT(actual_output_float,
                  Pointwise(FloatNear(1e-6), expected_outputs[i]));
    } else if (output_handle.tensor_desc.GetDataType() ==
               ml_drift::DataType::kInt32) {
      ASSERT_OK(ic.GetOutputTensor(output_handle.id, env_.queue(),
                                   &output_tensor_int32));
      std::vector<float> actual_output_float;
      actual_output_float.reserve(output_tensor_int32.data.size());
      for (int val : output_tensor_int32.data) {
        actual_output_float.push_back(static_cast<float>(val));
      }
      EXPECT_THAT(actual_output_float,
                  Pointwise(FloatNear(1e-6), expected_outputs[i]));
    } else {
      ASSERT_OK(ic.GetOutputTensor(output_handle.id, env_.queue(),
                                   &output_tensor_float));
      EXPECT_THAT(output_tensor_float.data,
                  Pointwise(FloatNear(1e-6), expected_outputs[i]));
    }
  }
}

TEST_F(MlDriftConversionNumericalTest, QuantizeThenDequantizeOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Dequantize(Quantize(input, Type::kI8, {0.5}, {0}));
  RunTest(output, {{input, std::vector<float>{0.6f, 0.8f, 1.2f, 1.6f}}},
          {0.5f, 1.0f, 1.0f, 1.5f});
}

TEST_F(MlDriftConversionNumericalTest, DequantizeOp) {
  TensorMLD quant_input({.type = Type::kI8, .shape = {1, 2, 2, 1}});
  auto quant_params = std::make_shared<PerChannelAffineQuantization>();
  quant_params->scales = {0.25f};
  quant_params->zero_points = ZeroPoints::Int({0});
  quant_input.SetQuantization(quant_params);
  TensorMLD output = Dequantize(quant_input);
  RunTest(output, {{quant_input, std::vector<int8_t>{1, 2, -1, -2}}},
          {0.25f, 0.5f, -0.25f, -0.5f});
}

TEST_F(MlDriftConversionNumericalTest, DequantizeConstantOp) {
  // [[1, 3, 5], [-7, 9, 11]] quantized along their first dimension.
  TensorMLD weights(
      {.type = Type::kI8,
       .shape = {2, 3},
       .buffer = OwningCpuBuffer::Copy<Type::kI8>({1, 3, 5, -7, 9, 11}),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{0.5f, 2.0f}, std::vector<int64_t>{1, -1})});
  TensorMLD input({.type = Type::kFP32, .shape = {2, 3}});
  TensorMLD output = Add(Dequantize(weights), input);
  RunTest(output, {{input, std::vector<float>{1, 1, 1, 1, 1, 1}}},
          {1, 2, 3, -11, 21, 25});
}

TEST_F(MlDriftConversionNumericalTest, GetTensorHandleWithMlDriftBuffer) {
  // 1. Create a graph and inference context to get a valid tensor ID.
  TensorMLD input({.type = Type::kFP32, .shape = {1, 1, 1, 1}});
  TensorMLD output = Add(input, input);
  std::vector<TensorHandle> output_handles = {output};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto tensor_to_handle, AppendGpuModelBuilder(context_, output_handles));
  ml_drift::GpuModel gpu_model;
  ASSERT_OK(model_builder_->GetGpuModel(
      {tensor_to_handle.at(input.GetRaw()).id},
      {tensor_to_handle.at(output.GetRaw()).id}, &gpu_model));
  ml_drift::cl::InferenceContext ic;
  ml_drift::CreateGpuModelInfo ci = {
      .precision = ml_drift::CalculationsPrecision::kF32,
      .storage_type =
          ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
  };
  ASSERT_OK(ic.InitFromGpuModel(ci, &gpu_model, &env_));

  // 2. Create an MlDriftBuffer associated with an ID from the context.
  const auto& tensor_id = tensor_to_handle.at(input.GetRaw()).id;
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Buffer> ml_drift_buffer,
      MlDriftBuffer::Create(tensor_id, ic, *env_.queue(), 1 * 4));
  input.SetBuffer(ml_drift_buffer);
  context_.graph_tensor_to_handle.clear();
  context_.graph_tensor_to_handle[input.GetRaw()] =
      tensor_to_handle.at(input.GetRaw());

  // 3. Call GetTensorHandle and verify the ID.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto handle,
                                  GetTensorHandle(context_, input.GetRaw()));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto& mld_buffer,
                                  ml_drift_buffer->As<MlDriftBuffer>());
  EXPECT_EQ(handle.id, mld_buffer.value_id());
  EXPECT_EQ(handle.id, tensor_id);
}

class MlDriftBufferTypeIdTest : public MlDriftConversionNumericalTest {
 protected:
  void SetUp() override {
    MlDriftConversionNumericalTest::SetUp();
    TensorMLD input({.type = Type::kFP32, .shape = {1, 1, 1, 1}});
    TensorMLD output = Add(input, input);
    std::vector<TensorHandle> output_handles = {output};
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        auto tensor_to_handle, AppendGpuModelBuilder(context_, output_handles));
    ASSERT_OK(model_builder_->GetGpuModel(
        {tensor_to_handle.at(input.GetRaw()).id},
        {tensor_to_handle.at(output.GetRaw()).id}, &gpu_model_));
    ml_drift::CreateGpuModelInfo ci = {
        .precision = ml_drift::CalculationsPrecision::kF32,
        .storage_type =
            ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
    };
    ASSERT_OK(ic_.InitFromGpuModel(ci, &gpu_model_, &env_));

    const auto& tensor_id = tensor_to_handle.at(input.GetRaw()).id;
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        ml_drift_buffer_,
        MlDriftBuffer::Create(tensor_id, ic_, *env_.queue(), 1 * 4));
  }

  ml_drift::GpuModel gpu_model_;
  ml_drift::cl::InferenceContext ic_;
  std::shared_ptr<Buffer> ml_drift_buffer_;
};

TEST_F(MlDriftBufferTypeIdTest, GetTypeId) {
  EXPECT_EQ(ml_drift_buffer_->GetTypeId(),
            internal::TypeId::Get<MlDriftBuffer>());
}

TEST_F(MlDriftBufferTypeIdTest, IsA) {
  EXPECT_TRUE(ml_drift_buffer_->IsA(internal::TypeId::Get<MlDriftBuffer>()));
  EXPECT_FALSE(ml_drift_buffer_->IsA(internal::TypeId::Get<SpanCpuBuffer>()));
}

TEST_F(MlDriftBufferTypeIdTest, As) {
  Buffer& buffer_ref = *ml_drift_buffer_;
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(MlDriftBuffer & buffer_as,
                                  buffer_ref.As<MlDriftBuffer>());
  EXPECT_EQ(&buffer_as, ml_drift_buffer_.get());
  EXPECT_THAT(buffer_ref.As<SpanCpuBuffer>(), Not(IsOk()));

  const Buffer& const_buffer_ref = *ml_drift_buffer_;
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const MlDriftBuffer& const_buffer_as,
                                  const_buffer_ref.As<MlDriftBuffer>());
  EXPECT_EQ(&const_buffer_as, ml_drift_buffer_.get());
  EXPECT_THAT(const_buffer_ref.As<SpanCpuBuffer>(), Not(IsOk()));
}

TEST_F(MlDriftConversionNumericalTest, SumAndMulOp) {
  TensorMLD input({.type = Type::kFP32, .shape = {1, 1, 4}});
  TensorMLD mul_input({.type = Type::kFP32, .shape = {1, 1, 1}});
  TensorMLD axis({.type = Type::kI32,
                  .shape = {1},
                  .buffer = OwningCpuBuffer::Copy<Type::kI32>({2})});
  TensorMLD sum_output = Sum(input, axis, false);
  TensorMLD mul_output = Mul(sum_output, mul_input);

  RunTest(mul_output,
          {{input, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}},
           {mul_input, std::vector<float>{5.0f}}},
          {50.0f});
}

TEST_F(MlDriftConversionNumericalTest, BufferExecutionTest) {
  TensorMLD input1({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD input2({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Add(input1, input2);

  std::vector<TensorHandle> output_handles = {output};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto tensor_to_handle, AppendGpuModelBuilder(context_, output_handles));

  std::vector<ml_drift::ValueId> graph_input_ids;
  graph_input_ids.push_back(tensor_to_handle.at(input1.GetRaw()).id);
  graph_input_ids.push_back(tensor_to_handle.at(input2.GetRaw()).id);

  std::vector<ml_drift::ValueId> graph_output_ids;
  graph_output_ids.push_back(tensor_to_handle.at(output.GetRaw()).id);

  ml_drift::GpuModel gpu_model;
  ASSERT_OK(model_builder_->GetGpuModel(graph_input_ids, graph_output_ids,
                                        &gpu_model));

  ml_drift::cl::InferenceContext ic;
  ml_drift::CreateGpuModelInfo ci = {
      .precision = ml_drift::CalculationsPrecision::kF32,
      .storage_type =
          ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
  };
  ASSERT_OK(ic.InitFromGpuModel(ci, &gpu_model, &env_));

  auto& th1 = tensor_to_handle.at(input1.GetRaw());
  auto& th2 = tensor_to_handle.at(input2.GetRaw());
  auto& th_out = tensor_to_handle.at(output.GetRaw());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto buffer1, MlDriftBuffer::Create(th1.id, ic, *env_.queue(), 4 * 4));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto buffer2, MlDriftBuffer::Create(th2.id, ic, *env_.queue(), 4 * 4));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto buffer_out,
      MlDriftBuffer::Create(th_out.id, ic, *env_.queue(), 4 * 4));

  {
    auto locked_data_1 = buffer1->LockMutable().As<float>();
    absl::c_iota(locked_data_1, 1);
    auto locked_data_2 = buffer2->LockMutable().As<float>();
    absl::c_iota(locked_data_2, 2);
  }  // Locked data is synced at then end of the scope.

  ASSERT_OK(ic.AddToQueue(env_.queue()));
  ASSERT_OK(env_.queue()->WaitForCompletion());

  EXPECT_THAT(buffer_out->Lock().As<const float>(),
              Pointwise(FloatNear(1e-6), {3.0f, 5.0f, 7.0f, 9.0f}));
}

TEST_F(MlDriftConversionNumericalTest, PersistentWeightsTest) {
  // Simulate LLM weight use case: Weights are inputs, uploaded once, reused.
  // Graph: Weights (Input 0) + Activations (Input 1) -> Output
  TensorMLD weights({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD activations({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorMLD output = Add(weights, activations);

  std::vector<TensorHandle> output_handles = {output};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto tensor_to_handle, AppendGpuModelBuilder(context_, output_handles));

  std::vector<ml_drift::ValueId> graph_input_ids;
  graph_input_ids.push_back(tensor_to_handle.at(weights.GetRaw()).id);
  graph_input_ids.push_back(tensor_to_handle.at(activations.GetRaw()).id);

  std::vector<ml_drift::ValueId> graph_output_ids;
  graph_output_ids.push_back(tensor_to_handle.at(output.GetRaw()).id);

  ml_drift::GpuModel gpu_model;
  ASSERT_OK(model_builder_->GetGpuModel(graph_input_ids, graph_output_ids,
                                        &gpu_model));

  ml_drift::cl::InferenceContext ic;
  ml_drift::CreateGpuModelInfo ci = {
      .precision = ml_drift::CalculationsPrecision::kF32,
      .storage_type =
          ml_drift::cl::GetFastestStorageType(env_.device().GetInfo()),
  };
  ASSERT_OK(ic.InitFromGpuModel(ci, &gpu_model, &env_));

  auto& th_weights = tensor_to_handle.at(weights.GetRaw());
  auto& th_act = tensor_to_handle.at(activations.GetRaw());
  auto& th_out = tensor_to_handle.at(output.GetRaw());

  // 1. Pre-allocate and Upload Weights (Once)
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto weight_buffer,
      MlDriftBuffer::Create(th_weights.id, ic, *env_.queue(), 4 * 4));

  {
    auto data = weight_buffer->LockMutable().As<float>();
    // Weights: 10, 10, 10, 10
    absl::c_fill(data, 10.0f);
  }  // Upload happens here via SetInputTensor

  // 2. Execution Loop (Simulated)
  for (int step = 0; step < 3; ++step) {
    // Create per-step input/output buffers
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        auto act_buffer,
        MlDriftBuffer::Create(th_act.id, ic, *env_.queue(), 4 * 4));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        auto out_buffer,
        MlDriftBuffer::Create(th_out.id, ic, *env_.queue(), 4 * 4));

    // Fill activations: step, step, step, step
    {
      auto data = act_buffer->LockMutable().As<float>();
      absl::c_fill(data, static_cast<float>(step));
    }

    // Execute (Manual logic similar to BackendModule::Execute)
    // For Weights: buffer matches context tensor -> Zero Copy (Expected)
    // For Act: buffer matches context tensor -> Zero Copy
    // For Out: buffer matches context tensor -> Zero Copy

    // Since we are manually using the buffer logic, we just ensure they are
    // attached. In a real scenario, BackendModule::Execute does this check.
    // Here we implicitly test that the buffer content persists on GPU.

    ASSERT_OK(ic.AddToQueue(env_.queue()));
    ASSERT_OK(env_.queue()->WaitForCompletion());

    // Verify Output
    // Expected: 10 + step
    EXPECT_THAT(
        out_buffer->Lock().As<const float>(),
        Pointwise(FloatNear(1e-6), std::vector<float>(4, 10.0f + step)));
  }
}

TEST(MlDriftBlockwiseQuantizedNumericalTest,
     BlockwiseQ8_0AndAffineInt4FullyConnectedAcrossDecodeTiledAndBulkRegimes) {
  constexpr int kOut = 8;
  constexpr int kIn = 64;
  constexpr int kBlockSize = 32;
  constexpr int kBlocksPerRow = kIn / kBlockSize;

  // 1. Blockwise INT8 (`Q8_0`) constant weights.
  std::vector<int8_t> q8_data(kOut * kIn);
  std::vector<float> q8_scales(kOut * kBlocksPerRow);
  std::vector<float> q8_ref(kOut * kIn);
  for (int r = 0; r < kOut; ++r) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
      const int blk = r * kBlocksPerRow + b;
      q8_scales[blk] = 0.015625f * static_cast<float>((blk % 7) + 1);
      for (int j = 0; j < kBlockSize; ++j) {
        const int idx = r * kIn + b * kBlockSize + j;
        q8_data[idx] = static_cast<int8_t>((idx * 11 + 3) % 81 - 40);
        q8_ref[idx] = q8_scales[blk] * static_cast<float>(q8_data[idx]);
      }
    }
  }

  // 2. Affine blockwise INT4 (`Q4_1` / `Q4_K`) constant weights with positive
  // and negative floating-point zero-points.
  auto q4_buf = OwningCpuBuffer::Allocate<Type::kI4>(kOut * kIn);
  int4_t* q4_packed = q4_buf->Span<int4_t>().data();
  std::vector<float> q4_scales(kOut * kBlocksPerRow);
  std::vector<float> q4_zps(kOut * kBlocksPerRow);
  std::vector<float> q4_ref(kOut * kIn);
  for (int r = 0; r < kOut; ++r) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
      const int blk = r * kBlocksPerRow + b;
      q4_scales[blk] = 0.03125f * static_cast<float>((blk % 5) + 1);
      q4_zps[blk] = (blk % 3 == 0) ? -3.25f : ((blk % 3 == 1) ? 2.5f : 0.0f);
      for (int j = 0; j < kBlockSize; j += 2) {
        const int elem = r * kIn + b * kBlockSize + j;
        const int qa = ((elem * 3 + 2) % 16) - 8;
        const int qb = ((elem * 7 + 5) % 16) - 8;
        q4_packed[elem / 2].a = static_cast<int8_t>(qa);
        q4_packed[elem / 2].b = static_cast<int8_t>(qb);
        q4_ref[elem] = q4_scales[blk] * (static_cast<float>(qa) - q4_zps[blk]);
        q4_ref[elem + 1] =
            q4_scales[blk] * (static_cast<float>(qb) - q4_zps[blk]);
      }
    }
  }

  // Exercise T = 1 (decode `fc1x1_int{4,8}`), T = 8 (`TiledQuantizedFC`), and
  // T = 128 (`WeightsConverter + Conv`).
  for (int seq_len : {1, 8, 128}) {
    std::vector<float> x_vals(seq_len * kIn);
    for (int i = 0; i < seq_len * kIn; ++i) {
      x_vals[i] = 0.05f * static_cast<float>((i * 13 + 7) % 19 - 9);
    }

    for (bool is_q4_affine : {false, true}) {
      MlDriftTestBackendBridge bridge;
      ASSERT_THAT(bridge.Initialize(), IsOk());

      Tensor<MlDriftMixinTag> x(
          {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, kIn}});
      Tensor<MlDriftMixinTag> w =
          is_q4_affine
              ? Tensor<MlDriftMixinTag>(
                    {.name = "w_q4_k",
                     .type = Type::kI4,
                     .shape = {kOut, kIn},
                     .buffer = q4_buf,
                     .quantization = std::make_shared<BlockwiseQuantization>(
                         q4_scales, ZeroPoints::Float(q4_zps), kBlockSize,
                         /*quantized_dimension=*/0)})
              : Tensor<MlDriftMixinTag>(
                    {.name = "w_q8_0",
                     .type = Type::kI8,
                     .shape = {kOut, kIn},
                     .buffer = q8_data,
                     .quantization = std::make_shared<BlockwiseQuantization>(
                         q8_scales, std::vector<int64_t>{}, kBlockSize,
                         /*quantized_dimension=*/0)});
      Tensor<MlDriftMixinTag> y = FullyConnected(x, w);

      ASSERT_THAT(bridge.BuildGraph({TensorHandle(x)}, {TensorHandle(y)}),
                  IsOk());
      ASSERT_THAT(
          bridge.SetInput(TensorHandle(x),
                          absl::MakeConstSpan(
                              reinterpret_cast<const std::byte*>(x_vals.data()),
                              x_vals.size() * sizeof(float))),
          IsOk());
      ASSERT_THAT(bridge.Execute(), IsOk());

      std::vector<float> actual(seq_len * kOut, 0.0f);
      ASSERT_THAT(
          bridge.GetOutput(
              TensorHandle(y),
              absl::MakeSpan(reinterpret_cast<std::byte*>(actual.data()),
                             actual.size() * sizeof(float))),
          IsOk());

      const std::vector<float>& w_ref = is_q4_affine ? q4_ref : q8_ref;
      std::vector<float> expected(seq_len * kOut, 0.0f);
      for (int t = 0; t < seq_len; ++t) {
        for (int o = 0; o < kOut; ++o) {
          for (int i = 0; i < kIn; ++i) {
            expected[t * kOut + o] += x_vals[t * kIn + i] * w_ref[o * kIn + i];
          }
        }
      }
      // ML Drift stores blockwise scale/zero-point tensors in FP16 on some GPU
      // paths (`WeightsConverter` to float16 or fp16 scale textures), while our
      // chosen scales (`0.015625`, `0.03125`) and zero-points (`-3.25`, `2.5`)
      // are exact in FP16; allow 2e-3 for FP16 weight conversion at T = 128.
      EXPECT_THAT(actual,
                  testing::Pointwise(testing::FloatNear(2e-3f), expected))
          << "seq_len=" << seq_len << " is_q4_affine=" << is_q4_affine;
    }
  }
}

TEST(MlDriftBlockwiseQuantizedNumericalTest,
     SubblockQuantizedFullyConnectedAcrossDecodeTiledAndBulkRegimes) {
  constexpr int kOut = 8;
  constexpr int kIn = 64;

  struct SubblockCase {
    const char* name;
    Type wtype;
    int block_size;
    bool affine_zp;
    float scale_base;
  };
  const SubblockCase kCases[] = {
      {"q2_k_i2_b16_affine", Type::kI2, 16, true, 0.03125f},
      {"q3_k_i4_b16_sym", Type::kI4, 16, false, 0.03125f},
      {"q6_k_i8_b16_sym", Type::kI8, 16, false, 0.015625f},
      {"q5_1_i8_b32_affine", Type::kI8, 32, true, 0.015625f},
  };

  for (const SubblockCase& c : kCases) {
    const int num_blocks = kIn / c.block_size;
    std::vector<float> scales(kOut * num_blocks);
    std::vector<float> zps(kOut * num_blocks, 0.0f);
    for (int blk = 0; blk < kOut * num_blocks; ++blk) {
      scales[blk] = c.scale_base * static_cast<float>((blk % 5) + 1);
      if (c.affine_zp) {
        zps[blk] = (blk % 3 == 0) ? -1.25f : ((blk % 3 == 1) ? 0.75f : 0.0f);
      }
    }

    std::vector<float> w_ref(kOut * kIn);
    std::shared_ptr<Buffer> w_buf;
    if (c.wtype == Type::kI2) {
      auto buf = OwningCpuBuffer::Allocate<Type::kI2>(kOut * kIn);
      uint8_t* bytes = reinterpret_cast<uint8_t*>(buf->Span<int2_t>().data());
      std::memset(bytes, 0, (kOut * kIn + 3) / 4);
      for (int r = 0; r < kOut; ++r) {
        for (int col = 0; col < kIn; ++col) {
          const int idx = r * kIn + col;
          const int q = ((idx * 5 + 1) % 4) - 2;
          bytes[idx / 4] |= static_cast<uint8_t>((q & 0x3) << ((idx % 4) * 2));
          const int blk = r * num_blocks + (col / c.block_size);
          w_ref[idx] = scales[blk] * (static_cast<float>(q) - zps[blk]);
        }
      }
      w_buf = std::move(buf);
    } else if (c.wtype == Type::kI4) {
      auto buf = OwningCpuBuffer::Allocate<Type::kI4>(kOut * kIn);
      int4_t* packed = buf->Span<int4_t>().data();
      for (int r = 0; r < kOut; ++r) {
        for (int col = 0; col < kIn; col += 2) {
          const int idx = r * kIn + col;
          const int qa = ((idx * 3 + 2) % 16) - 8;
          const int qb = (((idx + 1) * 7 + 5) % 16) - 8;
          packed[idx / 2].a = static_cast<int8_t>(qa);
          packed[idx / 2].b = static_cast<int8_t>(qb);
          const int blk0 = r * num_blocks + (col / c.block_size);
          const int blk1 = r * num_blocks + ((col + 1) / c.block_size);
          w_ref[idx] = scales[blk0] * (static_cast<float>(qa) - zps[blk0]);
          w_ref[idx + 1] = scales[blk1] * (static_cast<float>(qb) - zps[blk1]);
        }
      }
      w_buf = std::move(buf);
    } else {
      auto buf = OwningCpuBuffer::Allocate<Type::kI8>(kOut * kIn);
      int8_t* raw = buf->Span<int8_t>().data();
      for (int r = 0; r < kOut; ++r) {
        for (int col = 0; col < kIn; ++col) {
          const int idx = r * kIn + col;
          const int q = ((idx * 11 + 3) % 63) - 31;
          raw[idx] = static_cast<int8_t>(q);
          const int blk = r * num_blocks + (col / c.block_size);
          w_ref[idx] = scales[blk] * (static_cast<float>(q) - zps[blk]);
        }
      }
      w_buf = std::move(buf);
    }

    auto quant = std::make_shared<BlockwiseQuantization>(
        scales, c.affine_zp ? ZeroPoints::Float(zps) : ZeroPoints(),
        c.block_size, /*quantized_dimension=*/0);
    for (int seq_len : {1, 8, 128}) {
      std::vector<float> x_vals(seq_len * kIn);
      for (int i = 0; i < seq_len * kIn; ++i) {
        x_vals[i] = 0.05f * static_cast<float>((i * 13 + 7) % 19 - 9);
      }
      for (ml_drift::CalculationsPrecision precision :
           {ml_drift::CalculationsPrecision::kF32,
            ml_drift::CalculationsPrecision::kF32F16}) {
        MlDriftTestBackendBridge bridge(precision);
        ASSERT_THAT(bridge.Initialize(), IsOk());

        Tensor<MlDriftMixinTag> x(
            {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, kIn}});
        Tensor<MlDriftMixinTag> w({.name = c.name,
                                   .type = c.wtype,
                                   .shape = {kOut, kIn},
                                   .buffer = w_buf,
                                   .quantization = quant});
        Tensor<MlDriftMixinTag> y = FullyConnected(x, w);

        ASSERT_THAT(bridge.BuildGraph({TensorHandle(x)}, {TensorHandle(y)}),
                    IsOk())
            << c.name << " seq_len=" << seq_len;
        ASSERT_THAT(bridge.SetInput(
                        TensorHandle(x),
                        absl::MakeConstSpan(
                            reinterpret_cast<const std::byte*>(x_vals.data()),
                            x_vals.size() * sizeof(float))),
                    IsOk());
        ASSERT_THAT(bridge.Execute(), IsOk());

        std::vector<float> actual(seq_len * kOut, 0.0f);
        ASSERT_THAT(
            bridge.GetOutput(
                TensorHandle(y),
                absl::MakeSpan(reinterpret_cast<std::byte*>(actual.data()),
                               actual.size() * sizeof(float))),
            IsOk());

        std::vector<float> expected(seq_len * kOut, 0.0f);
        for (int t = 0; t < seq_len; ++t) {
          for (int o = 0; o < kOut; ++o) {
            for (int i = 0; i < kIn; ++i) {
              expected[t * kOut + o] +=
                  x_vals[t * kIn + i] * w_ref[o * kIn + i];
            }
          }
        }
        const float tol =
            precision == ml_drift::CalculationsPrecision::kF32 ? 2e-3f : 2e-2f;
        EXPECT_THAT(actual,
                    testing::Pointwise(testing::FloatNear(tol), expected))
            << c.name << " seq_len=" << seq_len
            << " precision=" << static_cast<int>(precision);
      }
    }
  }
}

TEST(MlDriftBlockwiseQuantizedNumericalTest,
     SubblockInt2PromotesOverflowZeroPointAndSubnormalScaleInFp16) {
  constexpr int kOut = 32;
  constexpr int kIn = 64;
  constexpr int kBlockSize = 16;
  constexpr int kBlocksPerRow = kIn / kBlockSize;

  std::vector<float> scales(kOut * kBlocksPerRow);
  std::vector<float> zps(kOut * kBlocksPerRow);
  for (int b = 0; b < kOut * kBlocksPerRow; ++b) {
    // Mix normal scales, FP16 subnormal scales, and large affine zero points
    // (> 65504 FP16 max) that would overflow to Inf/NaN without F32 promotion.
    if (b % 3 == 0) {
      scales[b] = 1e-6f * static_cast<float>((b % 5) + 1);
      zps[b] = (b % 2 == 0 ? 1.0f : -1.0f) * 70000.0f;
    } else if (b % 3 == 1) {
      scales[b] = 1e-5f;
      zps[b] = 68000.0f + static_cast<float>(b % 17);
    } else {
      scales[b] = 0.02f;
      zps[b] = -0.5f;
    }
  }

  auto buf = OwningCpuBuffer::Allocate<Type::kI2>(kOut * kIn);
  int2_t* raw = buf->Span<int2_t>().data();
  std::vector<float> w_ref(kOut * kIn, 0.0f);
  for (int r = 0; r < kOut; ++r) {
    for (int col = 0; col < kIn; ++col) {
      const int idx = r * kIn + col;
      const int q = ((idx * 7 + r * 3) % 4) - 2;
      switch (idx & 3) {
        case 0:
          raw[idx >> 2].a = q;
          break;
        case 1:
          raw[idx >> 2].b = q;
          break;
        case 2:
          raw[idx >> 2].c = q;
          break;
        case 3:
          raw[idx >> 2].d = q;
          break;
      }
      const int blk = r * kBlocksPerRow + (col / kBlockSize);
      w_ref[idx] = scales[blk] * (static_cast<float>(q) - zps[blk]);
    }
  }

  auto quant = std::make_shared<BlockwiseQuantization>(
      scales, ZeroPoints::Float(zps), kBlockSize, /*quantized_dimension=*/0);
  for (int seq_len : {1, 8, 128}) {
    std::vector<float> x_vals(seq_len * kIn);
    for (int i = 0; i < seq_len * kIn; ++i) {
      x_vals[i] = 0.05f * static_cast<float>((i * 11 + 5) % 17 - 8);
    }
    MlDriftTestBackendBridge bridge(ml_drift::CalculationsPrecision::kF32F16);
    ASSERT_THAT(bridge.Initialize(), IsOk());

    Tensor<MlDriftMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, kIn}});
    Tensor<MlDriftMixinTag> w({.name = "w_i2_overflow_zp",
                               .type = Type::kI2,
                               .shape = {kOut, kIn},
                               .buffer = buf,
                               .quantization = quant});
    Tensor<MlDriftMixinTag> y = FullyConnected(x, w);

    ASSERT_THAT(bridge.BuildGraph({TensorHandle(x)}, {TensorHandle(y)}), IsOk())
        << "seq_len=" << seq_len;
    ASSERT_THAT(
        bridge.SetInput(TensorHandle(x),
                        absl::MakeConstSpan(
                            reinterpret_cast<const std::byte*>(x_vals.data()),
                            x_vals.size() * sizeof(float))),
        IsOk());
    ASSERT_THAT(bridge.Execute(), IsOk());

    std::vector<float> actual(seq_len * kOut, 0.0f);
    ASSERT_THAT(bridge.GetOutput(
                    TensorHandle(y),
                    absl::MakeSpan(reinterpret_cast<std::byte*>(actual.data()),
                                   actual.size() * sizeof(float))),
                IsOk());

    std::vector<float> expected(seq_len * kOut, 0.0f);
    for (int t = 0; t < seq_len; ++t) {
      for (int o = 0; o < kOut; ++o) {
        for (int i = 0; i < kIn; ++i) {
          expected[t * kOut + o] += x_vals[t * kIn + i] * w_ref[o * kIn + i];
        }
      }
    }
    EXPECT_THAT(actual, testing::Pointwise(testing::FloatNear(2e-2f), expected))
        << "seq_len=" << seq_len;
  }
}

TEST(MlDriftBlockwiseQuantizedNumericalTest,
     NormalFp16ScaleWithLargeZeroPointAndTiedInt2EmbeddingWorkInFp16) {
  // 1. Normal FP16 scales paired with large zero points (`65400.0f` for INT8,
  //    where `128 + zp > 65504`, and `70000.0f` for INT2) must promote `zp` to
  //    FP32 even when `scale` stays in FP16 across decode (`seq_len = 1`) and
  //    prefill (`seq_len = 8, 128`).
  constexpr int kOut = 32;
  constexpr int kIn = 64;
  constexpr int kBlockSize = 32;
  constexpr int kBlocksPerRow = kIn / kBlockSize;

  std::vector<float> i8_scales(kOut * kBlocksPerRow, 2e-4f);
  std::vector<float> i8_zps(kOut * kBlocksPerRow);
  for (int b = 0; b < kOut * kBlocksPerRow; ++b) {
    i8_zps[b] = (b % 2 == 0 ? 1.0f : -1.0f) * 65400.0f;
  }
  auto i8_buf = OwningCpuBuffer::Allocate<Type::kI8>(kOut * kIn);
  int8_t* i8_raw = i8_buf->Span<int8_t>().data();
  std::vector<float> i8_ref(kOut * kIn, 0.0f);
  for (int r = 0; r < kOut; ++r) {
    for (int col = 0; col < kIn; ++col) {
      const int idx = r * kIn + col;
      const int q = ((idx * 13 + r) % 31) - 15;
      i8_raw[idx] = static_cast<int8_t>(q);
      const int blk = r * kBlocksPerRow + (col / kBlockSize);
      i8_ref[idx] = i8_scales[blk] * (static_cast<float>(q) - i8_zps[blk]);
    }
  }
  auto i8_quant = std::make_shared<BlockwiseQuantization>(
      i8_scales, ZeroPoints::Float(i8_zps), kBlockSize,
      /*quantized_dimension=*/0);

  for (int seq_len : {1, 8, 128}) {
    std::vector<float> x_vals(seq_len * kIn);
    for (int i = 0; i < seq_len * kIn; ++i) {
      x_vals[i] = 0.02f * static_cast<float>((i * 7 + 3) % 15 - 7);
    }
    MlDriftTestBackendBridge bridge(ml_drift::CalculationsPrecision::kF32F16);
    ASSERT_THAT(bridge.Initialize(), IsOk());

    Tensor<MlDriftMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, kIn}});
    Tensor<MlDriftMixinTag> w({.name = "w_i8_large_zp_normal_scale",
                               .type = Type::kI8,
                               .shape = {kOut, kIn},
                               .buffer = i8_buf,
                               .quantization = i8_quant});
    Tensor<MlDriftMixinTag> y = FullyConnected(x, w);

    ASSERT_THAT(bridge.BuildGraph({TensorHandle(x)}, {TensorHandle(y)}), IsOk())
        << "seq_len=" << seq_len;
    ASSERT_THAT(
        bridge.SetInput(TensorHandle(x),
                        absl::MakeConstSpan(
                            reinterpret_cast<const std::byte*>(x_vals.data()),
                            x_vals.size() * sizeof(float))),
        IsOk());
    ASSERT_THAT(bridge.Execute(), IsOk());

    std::vector<float> actual(seq_len * kOut, 0.0f);
    ASSERT_THAT(bridge.GetOutput(
                    TensorHandle(y),
                    absl::MakeSpan(reinterpret_cast<std::byte*>(actual.data()),
                                   actual.size() * sizeof(float))),
                IsOk());

    std::vector<float> expected(seq_len * kOut, 0.0f);
    for (int t = 0; t < seq_len; ++t) {
      for (int o = 0; o < kOut; ++o) {
        for (int i = 0; i < kIn; ++i) {
          expected[t * kOut + o] += x_vals[t * kIn + i] * i8_ref[o * kIn + i];
        }
      }
    }
    EXPECT_THAT(actual, testing::Pointwise(testing::FloatNear(5e-2f), expected))
        << "seq_len=" << seq_len;
  }

  // 2. EmbeddingLookup sharing a Type::kI2 b16 weight with subnormal FP16
  //    scales and overflow zero points (> 65504) with tied FullyConnected must
  //    enable FP32 scale/ZP promotion consistently across both ops in FP16
  //    mode.
  constexpr int kVocab = 12;
  constexpr int kDim = 64;
  constexpr int kI2BlockSize = 16;
  constexpr int kI2BlocksPerRow = kDim / kI2BlockSize;
  constexpr int kSeqLen = 3;

  auto i2_buf = OwningCpuBuffer::Allocate<Type::kI2>(kVocab * kDim);
  int2_t* i2_raw = i2_buf->Span<int2_t>().data();
  std::vector<float> i2_scales(kVocab * kI2BlocksPerRow);
  std::vector<float> i2_zps(kVocab * kI2BlocksPerRow);
  std::vector<float> i2_ref(kVocab * kDim);
  for (int v = 0; v < kVocab; ++v) {
    for (int b = 0; b < kI2BlocksPerRow; ++b) {
      const int blk = v * kI2BlocksPerRow + b;
      i2_scales[blk] = (blk % 2 == 0) ? 1e-6f : 2e-4f;
      i2_zps[blk] = (blk % 2 == 0) ? 70000.0f : -66000.0f;
      for (int j = 0; j < kI2BlockSize; ++j) {
        const int idx = v * kDim + b * kI2BlockSize + j;
        const int q = ((idx * 5 + v) % 4) - 2;
        switch (idx & 3) {
          case 0:
            i2_raw[idx >> 2].a = q;
            break;
          case 1:
            i2_raw[idx >> 2].b = q;
            break;
          case 2:
            i2_raw[idx >> 2].c = q;
            break;
          case 3:
            i2_raw[idx >> 2].d = q;
            break;
        }
        i2_ref[idx] = i2_scales[blk] * (static_cast<float>(q) - i2_zps[blk]);
      }
    }
  }

  const std::vector<int32_t> token_ids = {1, 7, 4};
  MlDriftTestBackendBridge bridge(ml_drift::CalculationsPrecision::kF32F16);
  ASSERT_THAT(bridge.Initialize(), IsOk());

  Tensor<MlDriftMixinTag> ids(
      {.name = "ids", .type = Type::kI32, .shape = {1, kSeqLen}});
  Tensor<MlDriftMixinTag> emb_w(
      {.name = "token_embd.weight",
       .type = Type::kI2,
       .shape = {kVocab, kDim},
       .buffer = i2_buf,
       .quantization = std::make_shared<BlockwiseQuantization>(
           i2_scales, ZeroPoints::Float(i2_zps), kI2BlockSize,
           /*quantized_dimension=*/0)});
  Tensor<MlDriftMixinTag> embedded = EmbeddingLookup(ids, emb_w);
  Tensor<MlDriftMixinTag> logits = FullyConnected(embedded, emb_w);

  ASSERT_THAT(bridge.BuildGraph({TensorHandle(ids)},
                                {TensorHandle(embedded), TensorHandle(logits)}),
              IsOk());
  ASSERT_THAT(
      bridge.SetInput(TensorHandle(ids),
                      absl::MakeConstSpan(
                          reinterpret_cast<const std::byte*>(token_ids.data()),
                          token_ids.size() * sizeof(int32_t))),
      IsOk());
  ASSERT_THAT(bridge.Execute(), IsOk());

  std::vector<float> actual_emb(kSeqLen * kDim, 0.0f);
  std::vector<float> actual_logits(kSeqLen * kVocab, 0.0f);
  ASSERT_THAT(
      bridge.GetOutput(
          TensorHandle(embedded),
          absl::MakeSpan(reinterpret_cast<std::byte*>(actual_emb.data()),
                         actual_emb.size() * sizeof(float))),
      IsOk());
  ASSERT_THAT(
      bridge.GetOutput(
          TensorHandle(logits),
          absl::MakeSpan(reinterpret_cast<std::byte*>(actual_logits.data()),
                         actual_logits.size() * sizeof(float))),
      IsOk());

  std::vector<float> expected_emb(kSeqLen * kDim, 0.0f);
  std::vector<float> expected_logits(kSeqLen * kVocab, 0.0f);
  for (int t = 0; t < kSeqLen; ++t) {
    const int tok = token_ids[t];
    for (int d = 0; d < kDim; ++d) {
      expected_emb[t * kDim + d] = i2_ref[tok * kDim + d];
    }
    for (int v = 0; v < kVocab; ++v) {
      for (int d = 0; d < kDim; ++d) {
        expected_logits[t * kVocab + v] +=
            expected_emb[t * kDim + d] * i2_ref[v * kDim + d];
      }
    }
  }
  EXPECT_THAT(actual_emb,
              testing::Pointwise(testing::FloatNear(5e-2f), expected_emb));
  EXPECT_THAT(actual_logits,
              testing::Pointwise(testing::FloatNear(1e-1f), expected_logits));
}

TEST(MlDriftBlockwiseQuantizedNumericalTest,
     QuantizedEmbeddingLookupAndTiedFullyConnectedShareWeights) {
  constexpr int kVocab = 12;
  constexpr int kDim = 64;
  constexpr int kBlockSize = 32;
  constexpr int kBlocksPerRow = kDim / kBlockSize;
  constexpr int kSeqLen = 3;

  std::vector<int8_t> q8_data(kVocab * kDim);
  std::vector<float> q8_scales(kVocab * kBlocksPerRow);
  std::vector<float> q8_ref(kVocab * kDim);
  auto q4_buf = OwningCpuBuffer::Allocate<Type::kI4>(kVocab * kDim);
  int4_t* q4_packed = q4_buf->Span<int4_t>().data();
  std::vector<float> q4_scales(kVocab * kBlocksPerRow);
  std::vector<float> q4_zps(kVocab * kBlocksPerRow);
  std::vector<float> q4_ref(kVocab * kDim);

  for (int v = 0; v < kVocab; ++v) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
      const int blk = v * kBlocksPerRow + b;
      q8_scales[blk] = 0.015625f * static_cast<float>((blk % 6) + 1);
      q4_scales[blk] = 0.03125f * static_cast<float>((blk % 4) + 1);
      q4_zps[blk] = (blk % 2 == 0) ? -2.5f : 1.75f;
      for (int j = 0; j < kBlockSize; ++j) {
        const int idx = v * kDim + b * kBlockSize + j;
        q8_data[idx] = static_cast<int8_t>((idx * 9 + 5) % 61 - 30);
        q8_ref[idx] = q8_scales[blk] * static_cast<float>(q8_data[idx]);
      }
      for (int j = 0; j < kBlockSize; j += 2) {
        const int idx = v * kDim + b * kBlockSize + j;
        const int qa = ((idx * 5 + 1) % 16) - 8;
        const int qb = ((idx * 3 + 7) % 16) - 8;
        q4_packed[idx / 2].a = static_cast<int8_t>(qa);
        q4_packed[idx / 2].b = static_cast<int8_t>(qb);
        q4_ref[idx] = q4_scales[blk] * (static_cast<float>(qa) - q4_zps[blk]);
        q4_ref[idx + 1] =
            q4_scales[blk] * (static_cast<float>(qb) - q4_zps[blk]);
      }
    }
  }

  const std::vector<int32_t> token_ids = {2, 9, 5};
  for (const char* weight_name : {"token_embd.weight", "custom_emb.weight"}) {
    for (bool is_q4_affine : {false, true}) {
      MlDriftTestBackendBridge bridge;
      ASSERT_THAT(bridge.Initialize(), IsOk());

      Tensor<MlDriftMixinTag> ids(
          {.name = "ids", .type = Type::kI32, .shape = {1, kSeqLen}});
      Tensor<MlDriftMixinTag> emb_w =
          is_q4_affine
              ? Tensor<MlDriftMixinTag>(
                    {.name = weight_name,
                     .type = Type::kI4,
                     .shape = {kVocab, kDim},
                     .buffer = q4_buf,
                     .quantization = std::make_shared<BlockwiseQuantization>(
                         q4_scales, ZeroPoints::Float(q4_zps), kBlockSize,
                         /*quantized_dimension=*/0)})
              : Tensor<MlDriftMixinTag>(
                    {.name = weight_name,
                     .type = Type::kI8,
                     .shape = {kVocab, kDim},
                     .buffer = q8_data,
                     .quantization = std::make_shared<BlockwiseQuantization>(
                         q8_scales, std::vector<int64_t>{}, kBlockSize,
                         /*quantized_dimension=*/0)});
      Tensor<MlDriftMixinTag> embedded = EmbeddingLookup(ids, emb_w);
      Tensor<MlDriftMixinTag> logits = FullyConnected(embedded, emb_w);

      ASSERT_THAT(
          bridge.BuildGraph({TensorHandle(ids)},
                            {TensorHandle(embedded), TensorHandle(logits)}),
          IsOk());
      ASSERT_THAT(bridge.SetInput(
                      TensorHandle(ids),
                      absl::MakeConstSpan(
                          reinterpret_cast<const std::byte*>(token_ids.data()),
                          token_ids.size() * sizeof(int32_t))),
                  IsOk());
      ASSERT_THAT(bridge.Execute(), IsOk());

      std::vector<float> actual_emb(kSeqLen * kDim, 0.0f);
      std::vector<float> actual_logits(kSeqLen * kVocab, 0.0f);
      ASSERT_THAT(
          bridge.GetOutput(
              TensorHandle(embedded),
              absl::MakeSpan(reinterpret_cast<std::byte*>(actual_emb.data()),
                             actual_emb.size() * sizeof(float))),
          IsOk());
      ASSERT_THAT(
          bridge.GetOutput(
              TensorHandle(logits),
              absl::MakeSpan(reinterpret_cast<std::byte*>(actual_logits.data()),
                             actual_logits.size() * sizeof(float))),
          IsOk());

      const std::vector<float>& w_ref = is_q4_affine ? q4_ref : q8_ref;
      std::vector<float> expected_emb(kSeqLen * kDim, 0.0f);
      std::vector<float> expected_logits(kSeqLen * kVocab, 0.0f);
      for (int t = 0; t < kSeqLen; ++t) {
        const int tok = token_ids[t];
        for (int d = 0; d < kDim; ++d) {
          expected_emb[t * kDim + d] = w_ref[tok * kDim + d];
        }
        for (int v = 0; v < kVocab; ++v) {
          for (int d = 0; d < kDim; ++d) {
            expected_logits[t * kVocab + v] +=
                expected_emb[t * kDim + d] * w_ref[v * kDim + d];
          }
        }
      }
      EXPECT_THAT(actual_emb,
                  testing::Pointwise(testing::FloatNear(1e-4f), expected_emb));
      EXPECT_THAT(actual_logits, testing::Pointwise(testing::FloatNear(1e-3f),
                                                    expected_logits));
    }
  }
}

// Sets an environment variable for the lifetime of the object, then restores
// its previous value (or unsets it).
class ScopedEnvOverride {
 public:
  ScopedEnvOverride(const char* env_name, const char* value)
      : name_(env_name) {
    if (const char* old = std::getenv(env_name); old != nullptr) {
      had_prev_ = true;
      prev_value_ = old;
    }
    setenv(env_name, value, /*overwrite=*/1);
  }
  ScopedEnvOverride(const ScopedEnvOverride&) = delete;
  ScopedEnvOverride& operator=(const ScopedEnvOverride&) = delete;

  ~ScopedEnvOverride() {
    if (had_prev_) {
      setenv(name_.c_str(), prev_value_.c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_prev_ = false;
  std::string prev_value_;
};

std::shared_ptr<OwningCpuBuffer> PackSignedInt2(absl::Span<const int8_t> vals) {
  auto buf = OwningCpuBuffer::Allocate<Type::kI2>(vals.size());
  absl::Span<uint8_t> dst = buf->Span<uint8_t>();
  std::fill(dst.begin(), dst.end(), 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint8_t q = static_cast<uint8_t>(vals[i]) & 0x03u;
    dst[i / 4] |= static_cast<uint8_t>(q << ((i % 4) * 2));
  }
  return buf;
}

std::shared_ptr<OwningCpuBuffer> PackSignedInt4(absl::Span<const int8_t> vals) {
  auto buf = OwningCpuBuffer::Allocate<Type::kI4>(vals.size());
  absl::Span<uint8_t> dst = buf->Span<uint8_t>();
  std::fill(dst.begin(), dst.end(), 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint8_t q = static_cast<uint8_t>(vals[i]) & 0x0Fu;
    dst[i / 2] |= static_cast<uint8_t>(q << ((i % 2) * 4));
  }
  return buf;
}

std::shared_ptr<OwningCpuBuffer> PackSignedInt8(absl::Span<const int8_t> vals) {
  auto buf = OwningCpuBuffer::Allocate<Type::kI8>(vals.size());
  auto span = buf->Span<int8_t>();
  absl::c_copy(vals, span.data());
  return buf;
}

// Verifies `HoistedQuantizedFullyConnected` and FP32 promotion of
// FP16-subnormal scales across INT8 (including exact Gemma 4 E2B PLE
// subnormal scales ~1.2e-5..4.0e-5 at seq_len=1 and seq_len=10), INT4
// (per-channel + block-32 + bias), and INT2 (per-channel + lm_head softcap
// epilogue fusion + block-32 affine).
TEST(MlDriftHoistedQuantizedFcTest, Int2Int4Int8AndSubnormalScalesMatchRef) {
  struct Case {
    const char* name;
    Type weight_type;
    int seq_len;
    int out_ch;
    int in_ch;
    bool blockwise;
    bool symmetric;
    bool subnormal_scale;
    bool with_bias;
    bool with_softcap;
    bool with_mul_add = false;
  };
  const Case kCases[] = {
      {"int8_subnormal_decode", Type::kI8, 1, 256, 1536, false, true, true,
       false, false},
      {"int8_subnormal_prefill", Type::kI8, 10, 256, 1536, false, true, true,
       false, false},
      {"int8_subnormal_long_prefill", Type::kI8, 256, 256, 1536, false, true,
       true, false, false},
      {"int4_block32_subnormal_long_prefill", Type::kI4, 256, 512, 256, true,
       true, true, false, false},
      {"int8_asymmetric_decode", Type::kI8, 1, 128, 64, false, false, false,
       false, false},
      {"int4_per_channel_decode_bias", Type::kI4, 1, 128, 64, false, true,
       false, true, false},
      {"int4_block32_decode", Type::kI4, 1, 128, 128, true, true, false, false,
       false},
      {"int2_per_channel_decode_wgy", Type::kI2, 1, 128, 64, false, false,
       false, false, false},
      {"int2_lm_head_softcap", Type::kI2, 1, 32768, 64, false, false, false,
       false, true},
      {"int2_block32_decode", Type::kI2, 1, 128, 128, true, false, false, false,
       false},
      {"int4_block32_verify_stream", Type::kI4, 4, 128, 128, true, true, false,
       false, false},
      {"int8_block32_verify_xor", Type::kI8, 5, 128, 128, true, true, false,
       false, false},
      {"int2_block32_verify_affine_bias", Type::kI2, 4, 128, 128, true, false,
       false, true, false},
      {"int4_verify_batched_tree_wgy16", Type::kI4, 4, 64, 1024, true, true,
       false, false, false},
      {"int4_verify_linked_mul_add", Type::kI4, 4, 128, 128, true, true, false,
       false, false, /*with_mul_add=*/true},
  };

  for (const Case& tc : kCases) {
    SCOPED_TRACE(tc.name);
    // Subnormal scales must route to the hoisted FP32 kernel by default;
    // normal-scale cases opt in via `LRT_OPENCL_HOISTED_FC=1` to exercise the
    // INT2/INT4/INT8 hoisted kernel variants.
    std::optional<ScopedEnvOverride> enable_hoisted;
    if (!tc.subnormal_scale) {
      enable_hoisted.emplace("LRT_OPENCL_HOISTED_FC", "1");
    }
    ml_drift::cl::Environment probe_env;
    ASSERT_THAT(ml_drift::cl::LoadOpenCL(), IsOk());
    ASSERT_THAT(ml_drift::cl::CreateEnvironment(&probe_env), IsOk());
    const ml_drift::CalculationsPrecision precision =
        probe_env.IsSupported(ml_drift::CalculationsPrecision::kF16)
            ? ml_drift::CalculationsPrecision::kF16
            : ml_drift::CalculationsPrecision::kF32;
    MlDriftTestBackendBridge bridge(precision);
    ASSERT_THAT(bridge.Initialize(), IsOk());

    std::vector<int8_t> q_vals(static_cast<size_t>(tc.out_ch) * tc.in_ch);
    for (size_t idx = 0; idx < q_vals.size(); ++idx) {
      if (tc.weight_type == Type::kI2) {
        q_vals[idx] =
            static_cast<int8_t>((static_cast<int>(idx * 7 + 3) % 4) - 2);
      } else if (tc.weight_type == Type::kI4) {
        q_vals[idx] =
            static_cast<int8_t>((static_cast<int>(idx * 11 + 5) % 15) - 7);
      } else {
        q_vals[idx] =
            static_cast<int8_t>((static_cast<int>(idx * 17 + 9) % 255) - 127);
      }
    }
    std::shared_ptr<OwningCpuBuffer> packed_buf =
        tc.weight_type == Type::kI2
            ? PackSignedInt2(q_vals)
            : (tc.weight_type == Type::kI4 ? PackSignedInt4(q_vals)
                                           : PackSignedInt8(q_vals));

    std::vector<float> x_data(static_cast<size_t>(tc.seq_len) * tc.in_ch);
    for (size_t idx = 0; idx < x_data.size(); ++idx) {
      const float step = tc.subnormal_scale ? 1.5f : 0.08f;
      x_data[idx] =
          step * static_cast<float>(static_cast<int>((idx * 5 + 1) % 13) - 6);
    }

    std::vector<float> bias_data;
    if (tc.with_bias) {
      bias_data.resize(tc.out_ch);
      for (int o = 0; o < tc.out_ch; ++o) {
        bias_data[o] = 0.05f * static_cast<float>((o % 9) - 4);
      }
    }

    constexpr int kBlockSize = 32;
    const int num_blocks = tc.blockwise ? (tc.in_ch / kBlockSize) : 1;
    std::vector<float> scales(static_cast<size_t>(tc.out_ch) * num_blocks);
    std::vector<float> zps(static_cast<size_t>(tc.out_ch) * num_blocks, 0.0f);
    for (int o = 0; o < tc.out_ch; ++o) {
      for (int b = 0; b < num_blocks; ++b) {
        const size_t sb = static_cast<size_t>(o) * num_blocks + b;
        if (tc.subnormal_scale) {
          // Strictly below FP16 smallest normal (2^-14 = 6.1035e-5).
          scales[sb] = 1.2e-5f + 4.0e-6f * static_cast<float>(o % 7);
        } else {
          scales[sb] = 0.02f + 0.005f * static_cast<float>((o + b * 3) % 7);
        }
        if (!tc.symmetric) {
          zps[sb] = tc.blockwise
                        ? (-0.75f + 0.25f * static_cast<float>((o + b) % 5))
                        : -0.5f;
        }
      }
    }

    ZeroPoints zero_points =
        tc.symmetric ? ZeroPoints() : ZeroPoints::Float(zps);
    std::shared_ptr<Quantization> quant =
        tc.blockwise ? std::static_pointer_cast<Quantization>(
                           std::make_shared<BlockwiseQuantization>(
                               scales, std::move(zero_points), kBlockSize,
                               /*quantized_dimension=*/0))
                     : std::static_pointer_cast<Quantization>(
                           std::make_shared<PerChannelAffineQuantization>(
                               scales, std::move(zero_points),
                               /*quantized_dimension=*/0));

    Tensor<MlDriftMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, tc.seq_len, tc.in_ch}});
    Tensor<MlDriftMixinTag> w({.name = "w",
                               .type = tc.weight_type,
                               .shape = {tc.out_ch, tc.in_ch},
                               .buffer = packed_buf,
                               .quantization = std::move(quant)});
    Tensor<MlDriftMixinTag> out =
        tc.with_bias
            ? FullyConnected(x, w,
                             Tensor<MlDriftMixinTag>({.name = "b",
                                                      .type = Type::kFP32,
                                                      .shape = {tc.out_ch},
                                                      .buffer = bias_data}))
            : FullyConnected(x, w);
    if (tc.with_softcap) {
      out = Mul(Tanh(Mul(out, 1.0f / 30.0f)), 30.0f);
    }
    if (tc.with_mul_add) {
      out = Add(Mul(out, 0.75f), 0.25f);
    }

    ASSERT_THAT(bridge.BuildGraph({TensorHandle(x)}, {TensorHandle(out)}),
                IsOk());
    ASSERT_FALSE(bridge.last_node_names().empty());
    if (precision == ml_drift::CalculationsPrecision::kF16) {
      // Single-token decode and normal-scale small-batch verify (`seq_len <= 8`
      // under `LRT_OPENCL_HOISTED_FC=1`) route to the hoisted kernel; larger
      // subnormal-scale prefills run ML Drift's FC / convolution kernels on
      // power-of-two rescaled FP16 scales instead.
      const bool any_hoisted =
          absl::c_any_of(bridge.last_node_names(), [](const std::string& name) {
            return absl::StrContains(name, "_hoisted");
          });
      const bool expect_hoisted =
          tc.seq_len == 1 || (!tc.subnormal_scale && tc.seq_len <= 8);
      EXPECT_EQ(any_hoisted, expect_hoisted)
          << "Got node: " << bridge.last_node_names().front();
    }

    ASSERT_THAT(
        bridge.SetInput(TensorHandle(x),
                        absl::MakeConstSpan(
                            reinterpret_cast<const std::byte*>(x_data.data()),
                            x_data.size() * sizeof(float))),
        IsOk());
    ASSERT_THAT(bridge.Execute(), IsOk());

    std::vector<float> actual(static_cast<size_t>(tc.seq_len) * tc.out_ch,
                              0.0f);
    ASSERT_THAT(bridge.GetOutput(
                    TensorHandle(out),
                    absl::MakeSpan(reinterpret_cast<std::byte*>(actual.data()),
                                   actual.size() * sizeof(float))),
                IsOk());

    std::vector<float> expected(actual.size(), 0.0f);
    for (int t = 0; t < tc.seq_len; ++t) {
      for (int o = 0; o < tc.out_ch; ++o) {
        float acc = tc.with_bias ? bias_data[o] : 0.0f;
        for (int i = 0; i < tc.in_ch; ++i) {
          const int b = tc.blockwise ? (i / kBlockSize) : 0;
          const size_t sb = static_cast<size_t>(o) * num_blocks + b;
          const float w_f =
              scales[sb] * (static_cast<float>(
                                q_vals[static_cast<size_t>(o) * tc.in_ch + i]) -
                            zps[sb]);
          acc += x_data[static_cast<size_t>(t) * tc.in_ch + i] * w_f;
        }
        if (tc.with_softcap) {
          acc = std::tanh(acc / 30.0f) * 30.0f;
        }
        if (tc.with_mul_add) {
          acc = acc * 0.75f + 0.25f;
        }
        expected[static_cast<size_t>(t) * tc.out_ch + o] = acc;
      }
    }
    const float tol = tc.subnormal_scale ? 2e-2f : 1e-2f;
    EXPECT_THAT(actual, Pointwise(FloatNear(tol), expected));
  }
}

TEST(MlDriftHoistedQuantizedFcTest, SubnormalScalePromotesToFp32AndRoutes) {
  auto build_model =
      [](const std::string& desc, ml_drift::GpuApi api, Type weight_type,
         int seq_len, float scale_val, bool bufferless_stub,
         absl::flat_hash_map<std::string, ml_drift::TensorDescriptor>*
             shared_weights,
         ml_drift::GpuModel* out_model,
         float second_channel_scale = 0.0f) -> absl::Status {
    ml_drift::GpuInfo gpu_info;
    ml_drift::GetGpuInfoFromDeviceDescription(desc, api, &gpu_info);
    if (api == ml_drift::GpuApi::kOpenCl) {
      gpu_info.opencl_info.extensions.push_back("cl_khr_fp16");
      gpu_info.opencl_info.supports_fp16 = true;
      gpu_info.opencl_info.compute_units_count = 6;
    }
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    MlDriftBuildContext ctx;
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat16;
    ctx.shared_weight_descriptors = shared_weights;
    MlDriftDummyWeightCreator weight_creator(&builder);

    constexpr int kOut = 128;
    constexpr int kIn = 64;
    std::vector<int8_t> q_vals(kOut * kIn, 1);
    std::shared_ptr<OwningCpuBuffer> packed_buf = weight_type == Type::kI2
                                                      ? PackSignedInt2(q_vals)
                                                      : PackSignedInt8(q_vals);
    std::vector<float> scales(kOut, scale_val);
    if (second_channel_scale > 0.0f) {
      scales[1] = second_channel_scale;
    }
    Tensor<MlDriftMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, kIn}});
    Tensor<MlDriftMixinTag> w(
        {.name = "w",
         .type = weight_type,
         .shape = {kOut, kIn},
         .buffer = bufferless_stub ? nullptr : packed_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             scales, ZeroPoints(), /*quantized_dimension=*/0)});
    Tensor<MlDriftMixinTag> out = Tanh(FullyConnected(x, w));

    const absl::Span<const int8_t> w_span = packed_buf->Span<const int8_t>();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ctx.graph_tensor_to_handle[TensorHandle(w).GetRaw()],
        weight_creator.CreateFcWeights<int8_t>(w, w_span,
                                               ctx.default_float_type));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto handles, AppendGpuModelBuilder(ctx, {TensorHandle(out)}));
    return builder.GetGpuModel({handles.at(TensorHandle(x).GetRaw()).id},
                               {handles.at(TensorHandle(out).GetRaw()).id},
                               out_model);
  };

  // Subnormal INT8 scale (`1.5e-5 < 2^-13`) promotes the scale tensor to FP32.
  // Multi-token prefills (seq_len=10) run ML Drift's FC kernels on an FP16
  // scale rescaled by 2^4 (`w:scale_p2_4:<kFloat16>`, then a `2^-4` multiply),
  // and single-token decode routes to the hoisted FP32-math kernel. Both keep
  // working across warm-cache bufferless per-channel stubs carrying dummy
  // `1.0f` scales.
  absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared_weights;
  const std::string pow2_key = absl::StrCat(
      "w:scale_p2_4:", static_cast<int>(ml_drift::DataType::kFloat16));
  {
    ml_drift::GpuModel prefill_model;
    ASSERT_THAT(
        build_model("QUALCOMM Adreno(TM) 750", ml_drift::GpuApi::kOpenCl,
                    Type::kI8,
                    /*seq_len=*/10, /*scale_val=*/1.5e-5f,
                    /*bufferless_stub=*/false, &shared_weights, &prefill_model),
        IsOk());
    for (const auto& node : prefill_model.nodes) {
      EXPECT_FALSE(absl::StrContains(node.name, "_hoisted")) << node.name;
    }
    ASSERT_TRUE(shared_weights.contains(pow2_key));
    EXPECT_EQ(shared_weights.at(pow2_key).GetDataType(),
              ml_drift::DataType::kFloat16);
  }
  {
    ml_drift::GpuModel decode_model;
    ASSERT_THAT(
        build_model("QUALCOMM Adreno(TM) 750", ml_drift::GpuApi::kOpenCl,
                    Type::kI8,
                    /*seq_len=*/1, /*scale_val=*/1.5e-5f,
                    /*bufferless_stub=*/false, &shared_weights, &decode_model),
        IsOk());
    ASSERT_EQ(decode_model.nodes.size(), 1u);
    const auto& node = decode_model.nodes.front();
    EXPECT_TRUE(absl::StrContains(node.name, "fc1x1_int8_weights_hoisted"))
        << node.name;
    EXPECT_FALSE(
        absl::c_linear_search(node.gpu_operation->compiler_options_,
                              ml_drift::CompilerOptions::kClFastRelaxedMath));
    ASSERT_GE(node.inputs.size(), 3u);
    const ml_drift::ValueId scale_id = node.inputs[2];
    ASSERT_TRUE(decode_model.const_tensors.contains(scale_id));
    EXPECT_EQ(decode_model.const_tensors.at(scale_id).GetDataType(),
              ml_drift::DataType::kFloat32);
  }
  {
    ml_drift::GpuModel warm_stub_prefill;
    ASSERT_THAT(build_model("QUALCOMM Adreno(TM) 750",
                            ml_drift::GpuApi::kOpenCl, Type::kI8,
                            /*seq_len=*/10, /*scale_val=*/1.0f,
                            /*bufferless_stub=*/true, &shared_weights,
                            &warm_stub_prefill),
                IsOk());
    for (const auto& node : warm_stub_prefill.nodes) {
      EXPECT_FALSE(absl::StrContains(node.name, "_hoisted")) << node.name;
    }
  }
  // The runners lower the decode signature first and may release the weights'
  // host data before lowering prefill: promoting the scale on decode publishes
  // the rescaled FP16 scale, so a later dataless prefill still avoids the
  // hoisted kernel.
  {
    absl::flat_hash_map<std::string, ml_drift::TensorDescriptor>
        decode_first_weights;
    ml_drift::GpuModel decode_model;
    ASSERT_THAT(build_model("QUALCOMM Adreno(TM) 750",
                            ml_drift::GpuApi::kOpenCl, Type::kI8,
                            /*seq_len=*/1, /*scale_val=*/1.5e-5f,
                            /*bufferless_stub=*/false, &decode_first_weights,
                            &decode_model),
                IsOk());
    EXPECT_TRUE(decode_first_weights.contains(pow2_key));
    ml_drift::GpuModel stub_prefill;
    ASSERT_THAT(build_model("QUALCOMM Adreno(TM) 750",
                            ml_drift::GpuApi::kOpenCl, Type::kI8,
                            /*seq_len=*/10, /*scale_val=*/1.0f,
                            /*bufferless_stub=*/true, &decode_first_weights,
                            &stub_prefill),
                IsOk());
    for (const auto& node : stub_prefill.nodes) {
      EXPECT_FALSE(absl::StrContains(node.name, "_hoisted")) << node.name;
    }
  }
  {
    ml_drift::GpuModel warm_stub_decode;
    ASSERT_THAT(build_model("QUALCOMM Adreno(TM) 750",
                            ml_drift::GpuApi::kOpenCl, Type::kI8,
                            /*seq_len=*/1, /*scale_val=*/1.0f,
                            /*bufferless_stub=*/true, &shared_weights,
                            &warm_stub_decode),
                IsOk());
    ASSERT_EQ(warm_stub_decode.nodes.size(), 1u);
    const auto& node = warm_stub_decode.nodes.front();
    EXPECT_TRUE(absl::StrContains(node.name, "fc1x1_int8_weights_hoisted"))
        << node.name;
    ASSERT_GE(node.inputs.size(), 3u);
    const ml_drift::ValueId scale_id = node.inputs[2];
    ASSERT_TRUE(warm_stub_decode.const_tensors.contains(scale_id));
    EXPECT_EQ(warm_stub_decode.const_tensors.at(scale_id).GetDataType(),
              ml_drift::DataType::kFloat32);
  }

  // Wide dynamic range or shifts > 4 fall back to the hoisted FP32 kernel even
  // on multi-token inputs so rescaled FP16 accumulation cannot overflow.
  {
    absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> wide_weights;
    ml_drift::GpuModel wide_prefill;
    ASSERT_THAT(build_model("QUALCOMM Adreno(TM) 750",
                            ml_drift::GpuApi::kOpenCl, Type::kI8,
                            /*seq_len=*/10, /*scale_val=*/1.5e-5f,
                            /*bufferless_stub=*/false, &wide_weights,
                            &wide_prefill, /*second_channel_scale=*/3e-3f),
                IsOk());
    ASSERT_EQ(wide_prefill.nodes.size(), 1u);
    EXPECT_TRUE(
        absl::StrContains(wide_prefill.nodes.front().name, "_hoisted"))
        << wide_prefill.nodes.front().name;
    for (const auto& [key, _] : wide_weights) {
      EXPECT_FALSE(absl::StrContains(key, ":scale_p2_")) << key;
    }
  }
  {
    absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> deep_weights;
    ml_drift::GpuModel deep_prefill;
    ASSERT_THAT(build_model("QUALCOMM Adreno(TM) 750",
                            ml_drift::GpuApi::kOpenCl, Type::kI8,
                            /*seq_len=*/10, /*scale_val=*/5e-7f,
                            /*bufferless_stub=*/false, &deep_weights,
                            &deep_prefill),
                IsOk());
    ASSERT_EQ(deep_prefill.nodes.size(), 1u);
    EXPECT_TRUE(
        absl::StrContains(deep_prefill.nodes.front().name, "_hoisted"))
        << deep_prefill.nodes.front().name;
    for (const auto& [key, _] : deep_weights) {
      EXPECT_FALSE(absl::StrContains(key, ":scale_p2_")) << key;
    }
  }

  // Normal INT2 scale (`0.05f`) stays FP16 and keeps ML Drift's default
  // `fc1x1_int2_weights` kernel (no regression on normal scales), and opts
  // into `fc1x1_int2_weights_hoisted` when `LRT_OPENCL_HOISTED_FC=1`.
  {
    ml_drift::GpuModel adreno840_default;
    ASSERT_THAT(
        build_model("QUALCOMM Adreno(TM) 840", ml_drift::GpuApi::kOpenCl,
                    Type::kI2,
                    /*seq_len=*/1, /*scale_val=*/0.05f,
                    /*bufferless_stub=*/false, nullptr, &adreno840_default),
        IsOk());
    ASSERT_EQ(adreno840_default.nodes.size(), 1u);
    const auto& node = adreno840_default.nodes.front();
    EXPECT_FALSE(absl::StrContains(node.name, "_hoisted")) << node.name;
    ASSERT_GE(node.inputs.size(), 3u);
    const ml_drift::ValueId scale_id = node.inputs[2];
    ASSERT_TRUE(adreno840_default.const_tensors.contains(scale_id));
    EXPECT_EQ(adreno840_default.const_tensors.at(scale_id).GetDataType(),
              ml_drift::DataType::kFloat16);
  }
  {
    ScopedEnvOverride enable_hoisted("LRT_OPENCL_HOISTED_FC", "1");
    ml_drift::GpuModel adreno840_optin;
    ASSERT_THAT(
        build_model("QUALCOMM Adreno(TM) 840", ml_drift::GpuApi::kOpenCl,
                    Type::kI2,
                    /*seq_len=*/1, /*scale_val=*/0.05f,
                    /*bufferless_stub=*/false, nullptr, &adreno840_optin),
        IsOk());
    ASSERT_EQ(adreno840_optin.nodes.size(), 1u);
    const auto& node840 = adreno840_optin.nodes.front();
    EXPECT_TRUE(absl::StrContains(node840.name, "fc1x1_int2_weights_hoisted"))
        << node840.name;
    EXPECT_FALSE(
        absl::c_linear_search(node840.gpu_operation->compiler_options_,
                              ml_drift::CompilerOptions::kClFastRelaxedMath));
    ASSERT_GE(node840.inputs.size(), 3u);
    const ml_drift::ValueId scale840_id = node840.inputs[2];
    ASSERT_TRUE(adreno840_optin.const_tensors.contains(scale840_id));
    EXPECT_EQ(adreno840_optin.const_tensors.at(scale840_id).GetDataType(),
              ml_drift::DataType::kFloat16);
  }
}

TEST(MetalDecodeQuantizedFcNumericalTest,
     MatchesReferenceAcrossInt2Int4Int8AndReductionModes) {
  ScopedEnvOverride force_on("LRT_METAL_DECODE_FC", "1");

  struct Case {
    Type wtype;
    int o;
    int i;
    int block_size;  // 0 = per-channel
    bool affine_zp;
    bool has_bias;
    int outs;
    int wg_x;
    int wg_y;
    ml_drift::CalculationsPrecision precision;
    int int2_mode = 0;
    bool fuse_residual_add = false;
    float x_scale = 0.0625f;
    float w_scale_base = 0.015625f;
    int num_tokens = 1;
    int k_unroll = 1;
  };
  const std::vector<Case> cases = {
      // INT2 per-channel: floor (mode=0) & bitmask (mode=1), outs=1/2/4,
      // wg_y=1/2/4, FP32 & FP16, sym & affine, plus residual epilogue fusion.
      {Type::kI2, 64, 128, 0, false, false, 4, 4, 1,
       ml_drift::CalculationsPrecision::kF16, 0, false},
      {Type::kI2, 64, 128, 0, true, true, 4, 4, 2,
       ml_drift::CalculationsPrecision::kF16, 0, true},
      {Type::kI2, 64, 128, 0, false, false, 4, 4, 1,
       ml_drift::CalculationsPrecision::kF16, 1, false},
      {Type::kI2, 48, 96, 0, false, true, 2, 4, 4,
       ml_drift::CalculationsPrecision::kF32, 0, false},
      {Type::kI2, 20, 64, 0, true, false, 1, 4, 1,
       ml_drift::CalculationsPrecision::kF16, 1, false},
      // Large-K / large-activation per-channel INT2/INT4/INT8 + large-block
      // INT4 (`block_size = 128 > 32`) exercising chunked scale flushing.
      {Type::kI2, 32, 4096, 0, false, false, 2, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.5f},
      {Type::kI4, 32, 4096, 0, false, false, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.5f},
      {Type::kI4, 32, 512, 128, true, false, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.5f},
      {Type::kI8, 32, 4096, 0, false, false, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.5f},
      // Subnormal FP32 scales across INT8 (including `< 2^-18`), INT4, and
      // INT2 (`acc_r_in_fp32 = true`).
      {Type::kI8, 64, 256, 0, false, false, 1, 4, 2,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.25f, 1.2e-5f},
      {Type::kI8, 64, 256, 0, false, false, 1, 4, 2,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.25f, 1.0e-6f},
      {Type::kI4, 64, 256, 32, true, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.25f, 1.2e-5f},
      {Type::kI2, 64, 256, 0, false, false, 1, 4, 2,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.25f, 1.2e-5f},
      // Batched speculative verify (`w` in 2..5) across INT2/INT4/INT8,
      // `wg_y` reduction modes, bias, FP32-promoted scales, and residual Add.
      {Type::kI2, 48, 128, 0, true, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, true, 0.0625f, 0.015625f, 2},
      {Type::kI4, 64, 256, 32, true, true, 1, 4, 8,
       ml_drift::CalculationsPrecision::kF16, 0, true, 0.0625f, 0.015625f, 3},
      {Type::kI4, 48, 128, 0, false, true, 1, 4, 1,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.0625f, 0.015625f, 4},
      {Type::kI8, 32, 128, 32, false, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, true, 0.0625f, 0.015625f, 4},
      {Type::kI4, 64, 256, 32, true, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, true, 0.0625f, 0.015625f, 5},
      {Type::kI8, 64, 256, 0, false, true, 1, 4, 2,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.25f, 1.2e-5f, 5},
      // `k_unroll = 2` and `k_unroll = 4` software-prefetch paths.
      {Type::kI4, 64, 512, 32, true, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.0625f, 0.015625f, 1,
       2},
      {Type::kI4, 64, 512, 32, false, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, true, 0.0625f, 0.015625f, 1,
       4},
      {Type::kI4, 48, 256, 0, true, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.0625f, 0.015625f, 1,
       2},
      {Type::kI4, 48, 256, 0, false, false, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false, 0.0625f, 0.015625f, 1,
       4},
      // INT4 blockwise (Q4_0 / Q4_1) and per-channel: wg_y=1/4/8/16,
      // plus residual epilogue fusion (`dst_tensor.Write(res_value, ...)`).
      {Type::kI4, 64, 512, 32, false, false, 1, 4, 8,
       ml_drift::CalculationsPrecision::kF16, 0, true},
      {Type::kI4, 64, 512, 32, true, true, 1, 4, 16,
       ml_drift::CalculationsPrecision::kF16, 0, false},
      {Type::kI4, 128, 1024, 32, false, false, 2, 8, 32,
       ml_drift::CalculationsPrecision::kF16, 0, false},
      {Type::kI4, 64, 512, 32, true, true, 2, 8, 16,
       ml_drift::CalculationsPrecision::kF16, 0, true},
      {Type::kI4, 32, 128, 32, false, false, 1, 8, 1,
       ml_drift::CalculationsPrecision::kF32, 0, false},
      {Type::kI4, 48, 128, 0, true, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false},
      // INT8 blockwise Q8_0 & per-channel, including `outs = 2`
      // (`split_group_outs`) and non-multiple-of-4 shapes.
      {Type::kI8, 64, 128, 0, false, true, 2, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, false},
      {Type::kI8, 64, 128, 32, true, true, 2, 4, 2,
       ml_drift::CalculationsPrecision::kF16, 0, true, 0.0625f, 0.015625f, 2},
      {Type::kI8, 32, 128, 32, false, true, 1, 4, 4,
       ml_drift::CalculationsPrecision::kF16, 0, true},
      {Type::kI8, 37, 69, 0, true, true, 1, 4, 2,
       ml_drift::CalculationsPrecision::kF32, 0, false},
      {Type::kI8, 37, 69, 0, false, false, 1, 8, 1,
       ml_drift::CalculationsPrecision::kF16, 0, false},
  };

  for (const Case& c : cases) {
    const std::string outs_s = absl::StrCat(c.outs);
    const std::string wgx_s = absl::StrCat(c.wg_x);
    const std::string wgy_s = absl::StrCat(c.wg_y);
    const std::string int2_s = absl::StrCat(c.int2_mode);
    const std::string kunroll_s = absl::StrCat(c.k_unroll);
    ScopedEnvOverride env_outs("LRT_METAL_DECODE_FC_OUTS", outs_s.c_str());
    ScopedEnvOverride env_wgx("LRT_METAL_DECODE_FC_WG_X", wgx_s.c_str());
    ScopedEnvOverride env_wgy("LRT_METAL_DECODE_FC_WG_Y", wgy_s.c_str());
    ScopedEnvOverride env_int2("LRT_METAL_DECODE_FC_INT2", int2_s.c_str());
    ScopedEnvOverride env_kunroll("LRT_METAL_DECODE_FC_K_UNROLL",
                                  kunroll_s.c_str());

    MlDriftTestBackendBridge bridge(c.precision);
    ASSERT_THAT(bridge.Initialize(), IsOk());

    std::vector<float> x_vals(static_cast<size_t>(c.num_tokens) * c.i);
    for (int t = 0; t < c.num_tokens; ++t) {
      for (int k = 0; k < c.i; ++k) {
        x_vals[static_cast<size_t>(t) * c.i + k] =
            c.x_scale * static_cast<float>(((k + t * 7) * 13 + 5) % 19 - 9);
      }
    }
    const int num_blocks = c.block_size > 0 ? c.i / c.block_size : 1;
    std::vector<float> scales(static_cast<size_t>(c.o) * num_blocks);
    std::vector<float> zps(static_cast<size_t>(c.o) * num_blocks, 0.0f);
    for (size_t k = 0; k < scales.size(); ++k) {
      scales[k] = c.w_scale_base * static_cast<float>((k % 7) + 1);
      if (c.affine_zp) {
        zps[k] = (k % 3 == 0) ? -1.25f : ((k % 3 == 1) ? 1.5f : 0.0f);
      }
    }

    std::vector<float> w_ref(static_cast<size_t>(c.o) * c.i);
    std::shared_ptr<Buffer> w_buf;
    if (c.wtype == Type::kI2) {
      auto buf = OwningCpuBuffer::Allocate<Type::kI2>(c.o * c.i);
      uint8_t* bytes = reinterpret_cast<uint8_t*>(buf->Span<int2_t>().data());
      std::memset(bytes, 0, (static_cast<size_t>(c.o) * c.i + 3) / 4);
      for (int r = 0; r < c.o; ++r) {
        for (int col = 0; col < c.i; ++col) {
          const int idx = r * c.i + col;
          const int q = ((idx * 5 + 1) % 4) - 2;  // [-2, 1]
          const uint8_t bits = static_cast<uint8_t>(q & 0x3);
          bytes[idx / 4] |= static_cast<uint8_t>(bits << ((idx % 4) * 2));
          const int blk =
              c.block_size > 0 ? r * num_blocks + (col / c.block_size) : r;
          w_ref[idx] = scales[blk] * (static_cast<float>(q) - zps[blk]);
        }
      }
      w_buf = std::move(buf);
    } else if (c.wtype == Type::kI4) {
      auto buf = OwningCpuBuffer::Allocate<Type::kI4>(c.o * c.i);
      int4_t* packed = buf->Span<int4_t>().data();
      for (int r = 0; r < c.o; ++r) {
        for (int col = 0; col < c.i; col += 2) {
          const int idx = r * c.i + col;
          const int qa = ((idx * 3 + 2) % 16) - 8;
          const int qb = (((idx + 1) * 7 + 5) % 16) - 8;
          packed[idx / 2].a = static_cast<int8_t>(qa);
          packed[idx / 2].b = static_cast<int8_t>(qb);
          const int blk0 =
              c.block_size > 0 ? r * num_blocks + (col / c.block_size) : r;
          const int blk1 = c.block_size > 0
                               ? r * num_blocks + ((col + 1) / c.block_size)
                               : r;
          w_ref[idx] = scales[blk0] * (static_cast<float>(qa) - zps[blk0]);
          w_ref[idx + 1] = scales[blk1] * (static_cast<float>(qb) - zps[blk1]);
        }
      }
      w_buf = std::move(buf);
    } else {
      auto buf = OwningCpuBuffer::Allocate<Type::kI8>(c.o * c.i);
      int8_t* raw = buf->Span<int8_t>().data();
      for (int r = 0; r < c.o; ++r) {
        for (int col = 0; col < c.i; ++col) {
          const int idx = r * c.i + col;
          const int q = ((idx * 11 + 3) % 81) - 40;
          raw[idx] = static_cast<int8_t>(q);
          const int blk =
              c.block_size > 0 ? r * num_blocks + (col / c.block_size) : r;
          w_ref[idx] = scales[blk] * (static_cast<float>(q) - zps[blk]);
        }
      }
      w_buf = std::move(buf);
    }

    std::shared_ptr<Quantization> quant;
    if (c.block_size > 0) {
      quant = std::make_shared<BlockwiseQuantization>(
          scales, c.affine_zp ? ZeroPoints::Float(zps) : ZeroPoints(),
          c.block_size, /*quantized_dimension=*/0);
    } else {
      quant = std::make_shared<PerChannelAffineQuantization>(
          scales, c.affine_zp ? ZeroPoints::Float(zps) : ZeroPoints(),
          /*quantized_dimension=*/0);
    }

    Tensor<MlDriftMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, c.num_tokens, c.i}});
    Tensor<MlDriftMixinTag> w({.name = "w",
                               .type = c.wtype,
                               .shape = {c.o, c.i},
                               .buffer = w_buf,
                               .quantization = quant});
    std::vector<float> bias_vals(c.o, 0.0f);
    std::vector<float> residual_vals(static_cast<size_t>(c.num_tokens) * c.o,
                                     0.0f);
    Tensor<MlDriftMixinTag> res(
        {.name = "res", .type = Type::kFP32, .shape = {1, c.num_tokens, c.o}});
    Tensor<MlDriftMixinTag> y = [&]() {
      Tensor<MlDriftMixinTag> fc = [&]() {
        if (!c.has_bias) return FullyConnected(x, w);
        for (int r = 0; r < c.o; ++r) {
          bias_vals[r] = 0.125f * static_cast<float>((r % 9) - 4);
        }
        Tensor<MlDriftMixinTag> b({.name = "b",
                                   .type = Type::kFP32,
                                   .shape = {c.o},
                                   .buffer = bias_vals});
        return FullyConnected(x, w, b);
      }();
      if (!c.fuse_residual_add) return fc;
      for (size_t idx = 0; idx < residual_vals.size(); ++idx) {
        residual_vals[idx] = 0.25f * static_cast<float>((idx % 7) - 3);
      }
      return Add(fc, res);
    }();

    std::vector<TensorHandle> inputs = {TensorHandle(x)};
    if (c.fuse_residual_add) {
      inputs.push_back(TensorHandle(res));
    }
    ASSERT_THAT(bridge.BuildGraph(inputs, {TensorHandle(y)}), IsOk());
    EXPECT_THAT(bridge.node_names(),
                testing::Contains(testing::HasSubstr("_metal_decode")));
    ASSERT_THAT(
        bridge.SetInput(TensorHandle(x),
                        absl::MakeConstSpan(
                            reinterpret_cast<const std::byte*>(x_vals.data()),
                            x_vals.size() * sizeof(float))),
        IsOk());
    if (c.fuse_residual_add) {
      ASSERT_THAT(
          bridge.SetInput(
              TensorHandle(res),
              absl::MakeConstSpan(
                  reinterpret_cast<const std::byte*>(residual_vals.data()),
                  residual_vals.size() * sizeof(float))),
          IsOk());
    }
    ASSERT_THAT(bridge.Execute(), IsOk());

    std::vector<float> actual(static_cast<size_t>(c.num_tokens) * c.o, 0.0f);
    ASSERT_THAT(bridge.GetOutput(
                    TensorHandle(y),
                    absl::MakeSpan(reinterpret_cast<std::byte*>(actual.data()),
                                   actual.size() * sizeof(float))),
                IsOk());

    std::vector<float> expected(static_cast<size_t>(c.num_tokens) * c.o, 0.0f);
    float max_abs_expected = 0.0f;
    for (int t = 0; t < c.num_tokens; ++t) {
      for (int r = 0; r < c.o; ++r) {
        const size_t out_idx = static_cast<size_t>(t) * c.o + r;
        float sum = bias_vals[r] + residual_vals[out_idx];
        for (int col = 0; col < c.i; ++col) {
          sum += x_vals[static_cast<size_t>(t) * c.i + col] *
                 w_ref[static_cast<size_t>(r) * c.i + col];
        }
        expected[out_idx] = sum;
        max_abs_expected = std::max(max_abs_expected, std::fabs(sum));
      }
    }
    // FP16-subnormal weight scales give outputs far below the absolute
    // tolerances, so those cases use 2% of the largest output instead: a kernel
    // that flushes the scales (or only the smallest per-channel scales) to zero
    // then fails. With `x_scale = 0.25` the FP16 products and chunk sums stay
    // exact, so this is well above the expected rounding error.
    const bool subnormal_scales = c.w_scale_base < 1e-4f;
    const bool fp16 = c.precision == ml_drift::CalculationsPrecision::kF16;
    const float tol = subnormal_scales ? 2e-2f * max_abs_expected + 1e-6f
                      : c.i >= 1024    ? 0.25f
                      : fp16           ? 2e-2f
                                       : 1e-3f;
    if (subnormal_scales) {
      ASSERT_GT(max_abs_expected, 4.0f * tol) << "case cannot detect flushing";
    }
    EXPECT_THAT(actual, testing::Pointwise(testing::FloatNear(tol), expected))
        << "o=" << c.o << " i=" << c.i << " w=" << c.num_tokens
        << " blk=" << c.block_size << " outs=" << c.outs << " wg=" << c.wg_x
        << "x" << c.wg_y;
  }
}

TEST(MetalDecodeQuantizedFcNumericalTest,
     RejectsInvalidPreconditionsAndF32F16) {
  ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ml_drift::GpuApi::kMetal;
  gpu_info.vendor = ml_drift::GpuVendor::kApple;
  gpu_info.apple_info = ml_drift::AppleInfo("Apple A17 Pro");

  auto make_valid = [](ml_drift::GpuModelBuilder* builder,
                       ml_drift::TensorStorageType w_storage,
                       ml_drift::WeightsLayout w_layout, int src_c, int w_i,
                       ml_drift::DataType w_type = ml_drift::DataType::kUint4,
                       ml_drift::DataType scale_type =
                           ml_drift::DataType::kFloat16,
                       int src_b = 1, int src_w = 1) {
    auto src = builder->AddTensor(ml_drift::BHWC(src_b, 1, src_w, src_c),
                                  ml_drift::DataType::kFloat16);
    const int w_elems =
        w_type == ml_drift::DataType::kUint8
            ? 32 * w_i
            : (w_type == ml_drift::DataType::kUint4 ? 32 * w_i / 2
                                                    : 32 * w_i / 4);
    ml_drift::TensorDescriptor w_td(w_type, w_storage,
                                    ml_drift::Layout::kLinear);
    w_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, w_elems));
    auto w_handle = builder->AddConstantTensor(std::move(w_td));
    ml_drift::TensorDescriptor s_td(scale_type,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    s_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, 32));
    auto s_handle = builder->AddConstantTensor(std::move(s_td));
    ml_drift::WeightsDescription desc;
    desc.type = w_type;
    desc.layout = w_layout;
    desc.output_group_size = 8;  // 32 / 4
    ml_drift::GpuModelBuilder::Weights weights;
    weights.weights = w_handle;
    weights.desc = desc;
    weights.shape = ml_drift::OHWI(32, 1, 1, w_i);
    weights.scale_zp_shape = ml_drift::OHWI(32, 1, 1, 1);
    weights.scale = s_handle;
    return TryAddMetalDecodeQuantizedFullyConnected(builder, src, weights,
                                                    nullptr, "test_fc");
  };

  // Valid Metal FP16 config lowers cleanly.
  {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_TRUE(make_valid(&builder, ml_drift::TensorStorageType::kBuffer,
                           ml_drift::WeightsLayout::kOSpatialIOGroupI4O4, 64,
                           64)
                    .has_value());
  }
  // Rejects kF32F16 so FP32 accumulation is honored.
  {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF32F16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_FALSE(make_valid(&builder, ml_drift::TensorStorageType::kBuffer,
                            ml_drift::WeightsLayout::kOSpatialIOGroupI4O4, 64,
                            64)
                     .has_value());
  }
  // Rejects non-I4O4 linear layout (kOSpatialIOGroupO4I4).
  {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_FALSE(make_valid(&builder, ml_drift::TensorStorageType::kBuffer,
                            ml_drift::WeightsLayout::kOSpatialIOGroupO4I4, 64,
                            64)
                     .has_value());
  }
  // Rejects non-buffer storage.
  {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_FALSE(make_valid(&builder, ml_drift::TensorStorageType::kTexture2D,
                            ml_drift::WeightsLayout::kOSpatialIOGroupI4O4, 64,
                            64)
                     .has_value());
  }
  // Rejects mismatched input channel count.
  {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_FALSE(make_valid(&builder, ml_drift::TensorStorageType::kBuffer,
                            ml_drift::WeightsLayout::kOSpatialIOGroupI4O4, 128,
                            64)
                     .has_value());
  }
  // Accepts kFloat32 scales with kFloat16 src across kUint8, kUint4, and
  // kUint2 (all keep the outer accumulator in FP32 so subnormal scales never
  // underflow).
  for (const auto w_type :
       {ml_drift::DataType::kUint4, ml_drift::DataType::kUint2,
        ml_drift::DataType::kUint8}) {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_TRUE(make_valid(&builder, ml_drift::TensorStorageType::kBuffer,
                           ml_drift::WeightsLayout::kOSpatialIOGroupI4O4, 64,
                           64, w_type, ml_drift::DataType::kFloat32)
                    .has_value());
  }
  // Accepts batched speculative verify inputs (`b == 1, w in [2..5]`), while
  // rejecting `b != 1` or `w > 5`.
  for (const int src_w : {2, 3, 4, 5}) {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_TRUE(make_valid(&builder, ml_drift::TensorStorageType::kBuffer,
                           ml_drift::WeightsLayout::kOSpatialIOGroupI4O4, 64,
                           64, ml_drift::DataType::kUint4,
                           ml_drift::DataType::kFloat16, /*src_b=*/1, src_w)
                    .has_value());
  }
  for (const auto [src_b, src_w] : {std::pair{2, 1}, std::pair{1, 6}}) {
    ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    EXPECT_FALSE(make_valid(&builder, ml_drift::TensorStorageType::kBuffer,
                            ml_drift::WeightsLayout::kOSpatialIOGroupI4O4, 64,
                            64, ml_drift::DataType::kUint4,
                            ml_drift::DataType::kFloat16, src_b, src_w)
                     .has_value());
  }

  // Verify Metal wave32 `simd_shuffle_xor` reduction codegen and its
  // Apple6+ / MSL 2.2+ / non-simulator guard.
  auto lower_code = [&](const ml_drift::GpuInfo& info,
                        const char* wg_y = "8",
                        ml_drift::DataType w_type = ml_drift::DataType::kUint4,
                        ml_drift::DataType scale_type =
                            ml_drift::DataType::kFloat16) -> std::string {
    ScopedEnvOverride env_wgx("LRT_METAL_DECODE_FC_WG_X", "4");
    ScopedEnvOverride env_wgy("LRT_METAL_DECODE_FC_WG_Y", wg_y);
    ml_drift::GpuModelBuilder builder(info, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 2, 64),
                                 ml_drift::DataType::kFloat16);
    const int w_bits = w_type == ml_drift::DataType::kUint8   ? 8
                       : w_type == ml_drift::DataType::kUint2 ? 2
                                                              : 4;
    ml_drift::TensorDescriptor w_td(w_type,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    w_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, 32 * 64 * w_bits / 8));
    auto w_handle = builder.AddConstantTensor(std::move(w_td));
    ml_drift::TensorDescriptor s_td(scale_type,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    s_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, 32));
    auto s_handle = builder.AddConstantTensor(std::move(s_td));
    ml_drift::GpuModelBuilder::Weights weights;
    weights.weights = w_handle;
    weights.desc.type = w_type;
    weights.desc.layout = ml_drift::WeightsLayout::kOSpatialIOGroupI4O4;
    weights.desc.output_group_size = 8;
    weights.shape = ml_drift::OHWI(32, 1, 1, 64);
    weights.scale_zp_shape = ml_drift::OHWI(32, 1, 1, 1);
    weights.scale = s_handle;
    auto out = TryAddMetalDecodeQuantizedFullyConnected(&builder, src, weights,
                                                        nullptr, "test_fc");
    EXPECT_TRUE(out.has_value());
    if (!out.has_value()) return "";
    ml_drift::GpuModel model;
    const absl::Status status =
        builder.GetGpuModel({src.id}, {out->id}, &model);
    EXPECT_THAT(status, IsOk());
    if (!status.ok()) return "";
    std::string code;
    for (const ml_drift::GpuNode& node : model.nodes) {
      if (node.gpu_operation != nullptr) {
        absl::StrAppend(&code, node.gpu_operation->code_);
      }
    }
    return code;
  };
  {
    ml_drift::GpuInfo apple_msl22 = gpu_info;
    // `AppleInfo` matches lowercase device descriptions.
    apple_msl22.apple_info = ml_drift::AppleInfo("apple a17 pro");
    apple_msl22.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal2_2;
    const std::string code = lower_code(apple_msl22);
    EXPECT_THAT(code, testing::HasSubstr("simd_shuffle_xor"));
    // `wg = (4, 16, 1)` spans two SIMD groups along y, so the per-group
    // `simd_shuffle_xor` results are combined through `shared_red`.
    const std::string multi_sg_code = lower_code(apple_msl22, "16");
    EXPECT_THAT(multi_sg_code, testing::HasSubstr("simd_shuffle_xor"));
    EXPECT_THAT(multi_sg_code, testing::HasSubstr("shared_red"));
    // FP32 scales with FP16 inputs keep the outer accumulator in FP32
    // (`acc_r_in_fp32`) for every weight type.
    for (const auto w_type :
         {ml_drift::DataType::kUint8, ml_drift::DataType::kUint4,
          ml_drift::DataType::kUint2}) {
      SCOPED_TRACE(static_cast<int>(w_type));
      EXPECT_THAT(
          lower_code(apple_msl22, "8", w_type, ml_drift::DataType::kFloat16),
          testing::HasSubstr("half4 r0 = "));
      const std::string fp32_code =
          lower_code(apple_msl22, "8", w_type, ml_drift::DataType::kFloat32);
      EXPECT_THAT(fp32_code, testing::HasSubstr("float4 r0 = "));
      EXPECT_THAT(fp32_code, testing::HasSubstr("r0 += float4("));
    }
    // `LRT_METAL_DECODE_FC_NO_WAVE_RED=1` disables Wave32 shuffle reduction.
    {
      ScopedEnvOverride no_wave("LRT_METAL_DECODE_FC_NO_WAVE_RED", "1");
      const std::string no_wave_code = lower_code(apple_msl22);
      EXPECT_THAT(no_wave_code,
                  testing::Not(testing::HasSubstr("simd_shuffle_xor")));
      EXPECT_THAT(no_wave_code, testing::HasSubstr("shared_red"));
    }
  }
  {
    ml_drift::GpuInfo apple5 = gpu_info;
    apple5.apple_info = ml_drift::AppleInfo("apple a12");
    apple5.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal2_2;
    const std::string code = lower_code(apple5);
    EXPECT_THAT(code, testing::Not(testing::HasSubstr("simd_shuffle_xor")));
    EXPECT_THAT(code, testing::HasSubstr("shared_red"));
  }
  {
    ml_drift::GpuInfo apple6 = gpu_info;
    apple6.apple_info = ml_drift::AppleInfo("apple a13");
    apple6.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal2_2;
    const std::string code = lower_code(apple6);
    EXPECT_THAT(code, testing::Not(testing::HasSubstr("simd_shuffle_xor")));
    EXPECT_THAT(code, testing::HasSubstr("shared_red"));
  }
  {
    ml_drift::GpuInfo wave64 = gpu_info;
    wave64.apple_info = ml_drift::AppleInfo("apple a17 pro");
    wave64.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal2_2;
    wave64.supported_wave_sizes = {64};
    const std::string code = lower_code(wave64);
    EXPECT_THAT(code, testing::Not(testing::HasSubstr("simd_shuffle_xor")));
    EXPECT_THAT(code, testing::HasSubstr("shared_red"));
  }
  {
    ml_drift::GpuInfo msl21 = gpu_info;
    msl21.apple_info = ml_drift::AppleInfo("apple a17 pro");
    msl21.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal2_1;
    const std::string code = lower_code(msl21);
    EXPECT_THAT(code, testing::Not(testing::HasSubstr("simd_shuffle_xor")));
    EXPECT_THAT(code, testing::HasSubstr("shared_red"));
  }
  {
    ml_drift::GpuInfo sim = gpu_info;
    sim.apple_info = ml_drift::AppleInfo("apple a17 pro");
    sim.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal2_2;
    sim.metal_info.is_simulator = true;
    const std::string code = lower_code(sim);
    EXPECT_THAT(code, testing::Not(testing::HasSubstr("simd_shuffle_xor")));
    EXPECT_THAT(code, testing::HasSubstr("shared_red"));
  }
  // Verify `sync_needs_uniform_tail` (`dst_slices >= 16384`, non-multiple of
  // 64) guards partial-workgroup tail loads while keeping workgroup lockstep
  // sync uniform.
  {
    ml_drift::GpuInfo desktop = gpu_info;
    desktop.apple_info = ml_drift::AppleInfo("apple m3 max");
    desktop.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal3_1;
    constexpr int kWideDstSlices = 16385;
    constexpr int kWideO = kWideDstSlices * 4;
    constexpr int kWideI = 64;
    ml_drift::GpuModelBuilder builder(desktop, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1, kWideI),
                                 ml_drift::DataType::kFloat16);
    ml_drift::TensorDescriptor w_td(ml_drift::DataType::kUint4,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    w_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, kWideO * kWideI / 2));
    auto w_handle = builder.AddConstantTensor(std::move(w_td));
    ml_drift::TensorDescriptor s_td(ml_drift::DataType::kFloat16,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    s_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, kWideO));
    auto s_handle = builder.AddConstantTensor(std::move(s_td));
    ml_drift::GpuModelBuilder::Weights weights;
    weights.weights = w_handle;
    weights.desc.type = ml_drift::DataType::kUint4;
    weights.desc.layout = ml_drift::WeightsLayout::kOSpatialIOGroupI4O4;
    weights.desc.output_group_size = kWideDstSlices;
    weights.shape = ml_drift::OHWI(kWideO, 1, 1, kWideI);
    weights.scale_zp_shape = ml_drift::OHWI(kWideO, 1, 1, 1);
    weights.scale = s_handle;
    auto out = TryAddMetalDecodeQuantizedFullyConnected(&builder, src, weights,
                                                        nullptr, "wide_tail");
    ASSERT_TRUE(out.has_value());
    ml_drift::GpuModel model;
    ASSERT_THAT(builder.GetGpuModel({src.id}, {out->id}, &model), IsOk());
    std::string wide_code;
    for (const ml_drift::GpuNode& node : model.nodes) {
      if (node.gpu_operation != nullptr) {
        absl::StrAppend(&wide_code, node.gpu_operation->code_);
      }
    }
    EXPECT_THAT(wide_code, testing::HasSubstr("if (base_task < args.x_tasks)"));
    EXPECT_THAT(wide_code,
                testing::HasSubstr("threadgroup_barrier(mem_flags::mem_none)"));
  }
  // Desktop Apple GPU (`cu >= 16`) with non-power-of-two `x_tasks == 3` keeps
  // `wg_x` and `wg_y` powers of two so split-K tree/Wave32 reduction never
  // drops partial sums.
  {
    ml_drift::GpuInfo desktop = gpu_info;
    desktop.apple_info = ml_drift::AppleInfo("apple m3 max");
    desktop.metal_info.language_version =
        ml_drift::MetalLanguageVersion::kMetal3_1;
    ml_drift::GpuModelBuilder builder(desktop, ml_drift::ModelHints(),
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    constexpr int kO = 12;  // x_tasks = 3
    constexpr int kI = 2048;
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1, kI),
                                 ml_drift::DataType::kFloat16);
    ml_drift::TensorDescriptor w_td(ml_drift::DataType::kUint4,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    w_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, kO * kI / 2));
    auto w_handle = builder.AddConstantTensor(std::move(w_td));
    ml_drift::TensorDescriptor s_td(ml_drift::DataType::kFloat16,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    s_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, kO));
    auto s_handle = builder.AddConstantTensor(std::move(s_td));
    ml_drift::GpuModelBuilder::Weights weights;
    weights.weights = w_handle;
    weights.desc.type = ml_drift::DataType::kUint4;
    weights.desc.layout = ml_drift::WeightsLayout::kOSpatialIOGroupI4O4;
    weights.desc.output_group_size = 3;
    weights.shape = ml_drift::OHWI(kO, 1, 1, kI);
    weights.scale_zp_shape = ml_drift::OHWI(kO, 1, 1, 1);
    weights.scale = s_handle;
    auto out = TryAddMetalDecodeQuantizedFullyConnected(&builder, src, weights,
                                                        nullptr, "xtasks3");
    ASSERT_TRUE(out.has_value());
    ml_drift::GpuModel model;
    ASSERT_THAT(builder.GetGpuModel({src.id}, {out->id}, &model), IsOk());
    ASSERT_FALSE(model.nodes.empty());
    const ml_drift::int3 wg = model.nodes[0].gpu_operation->work_group_size_;
    EXPECT_EQ(wg.x & (wg.x - 1), 0) << "wg.x=" << wg.x;
    EXPECT_EQ(wg.y & (wg.y - 1), 0) << "wg.y=" << wg.y;
    EXPECT_THAT(model.nodes[0].gpu_operation->code_,
                testing::HasSubstr("simd_shuffle_xor"));
  }
}

TEST(MetalDecodeQuantizedFcNumericalTest,
     AppleM5MaxNarrowShapesOccupancyAndSubSplitsLowering) {
  ml_drift::GpuInfo m5_max;
  m5_max.gpu_api = ml_drift::GpuApi::kMetal;
  m5_max.vendor = ml_drift::GpuVendor::kApple;
  m5_max.apple_info = ml_drift::AppleInfo("apple m5 max");
  m5_max.metal_info.language_version =
      ml_drift::MetalLanguageVersion::kMetal4_0;
  m5_max.metal_info.is_simulator = false;
  ASSERT_GE(m5_max.GetComputeUnitsCount(), 32);

  auto inspect_shape =
      [&](int out_ch, int in_ch, int block_size, int num_tokens,
          const ml_drift::GpuInfo* custom_gpu =
              nullptr) -> std::pair<ml_drift::int3, std::string> {
    ml_drift::GpuModelBuilder builder(
        custom_gpu != nullptr ? *custom_gpu : m5_max, ml_drift::ModelHints(),
        ml_drift::CalculationsPrecision::kF16,
        ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, num_tokens, in_ch),
                                 ml_drift::DataType::kFloat16);
    const int dst_slices = ml_drift::DivideRoundUp(out_ch, 4);
    const int src_groups = in_ch / block_size;
    ml_drift::TensorDescriptor w_td(ml_drift::DataType::kUint4,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
    w_td.SetBHWDCShape(ml_drift::BHWDC(1, 1, 1, 1, dst_slices * 4 * in_ch / 2));
    auto w_handle = builder.AddConstantTensor(std::move(w_td));
    ml_drift::TensorDescriptor s_td(ml_drift::DataType::kFloat16,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kHWC);
    s_td.SetBHWCShape(ml_drift::BHWC(1, 1, src_groups, out_ch));
    auto s_handle = builder.AddConstantTensor(std::move(s_td));
    ml_drift::GpuModelBuilder::Weights weights;
    weights.weights = w_handle;
    weights.desc.type = ml_drift::DataType::kUint4;
    weights.desc.layout = ml_drift::WeightsLayout::kOSpatialIOGroupI4O4;
    weights.desc.output_group_size = dst_slices;
    weights.shape = ml_drift::OHWI(out_ch, 1, 1, in_ch);
    weights.scale_zp_shape = ml_drift::OHWI(out_ch, 1, 1, src_groups);
    weights.scale = s_handle;
    auto out = TryAddMetalDecodeQuantizedFullyConnected(&builder, src, weights,
                                                        nullptr, "narrow_fc");
    EXPECT_TRUE(out.has_value());
    if (!out.has_value()) return {ml_drift::int3(0, 0, 0), ""};
    ml_drift::GpuModel model;
    EXPECT_THAT(builder.GetGpuModel({src.id}, {out->id}, &model), IsOk());
    EXPECT_EQ(model.nodes.size(), 1);
    if (model.nodes.empty() || model.nodes[0].gpu_operation == nullptr) {
      return {ml_drift::int3(0, 0, 0), ""};
    }
    return {model.nodes[0].gpu_operation->work_group_size_,
            model.nodes[0].gpu_operation->code_};
  };

  // Shared_down [2048, 512] b32 (`x_tasks=512, src_groups=16`): intra-group
  // sub-splitting fills all 256 threads/WG (`wg_y = 32`).
  {
    auto [wg, code] = inspect_shape(2048, 512, 32, /*num_tokens=*/1);
    EXPECT_EQ(wg.x * wg.y, 256);
    EXPECT_GE(wg.y, 32);
    EXPECT_THAT(code, testing::HasSubstr("total_y_tasks"));
  }
  // HC_mix_up [8192, 256] b32 (`x_tasks=2048, src_groups=8`): intra-group
  // sub-splitting doubles occupancy to 256 threads/WG (`wg = 16x16`).
  {
    auto [wg, code] = inspect_shape(8192, 256, 32, /*num_tokens=*/1);
    EXPECT_EQ(wg.x, 16);
    EXPECT_EQ(wg.y, 16);
    EXPECT_THAT(code, testing::HasSubstr("total_y_tasks"));
  }
  // HC_down [260, 8192] b32 (`x_tasks=65, src_groups=256`): narrows `wg_x` to
  // 1 so all 40 CUs are saturated (65 WGs instead of 17-33) with Wave32.
  {
    auto [wg, code] = inspect_shape(260, 8192, 32, /*num_tokens=*/1);
    EXPECT_EQ(wg.x, 1);
    EXPECT_EQ(wg.y, 256);
    EXPECT_THAT(code, testing::HasSubstr("simd_shuffle_xor"));
  }
  // Unstacked Shared_gate_up [512, 2048] b32 (`x_tasks=128, src_groups=64`):
  // sub-splits to saturate >= 40 CUs (`wg_x <= 2`, `>= 64` WGs).
  {
    auto [wg, code] = inspect_shape(512, 2048, 32, /*num_tokens=*/1);
    EXPECT_LE(wg.x, 2);
    EXPECT_EQ(wg.x * wg.y, 256);
    EXPECT_GE(ml_drift::DivideRoundUp(128, wg.x), 64);
  }
  // DFlash 2 W=5 batched verify lowers directly into MetalDecodeQuantizedFc
  // with `wg.y <= 128`.
  {
    auto [wg, code] = inspect_shape(2048, 512, 32, /*num_tokens=*/5);
    EXPECT_GT(wg.x * wg.y, 0);
    EXPECT_LE(wg.y, 128);
    EXPECT_THAT(code, testing::HasSubstr("_t4"));
  }
  // Mobile Apple GPU (`cu < 16`) narrow-N case exercises `wg_x` halving.
  {
    ml_drift::GpuInfo mobile_apple = m5_max;
    mobile_apple.apple_info.SetComputeUnits(6);
    auto [wg, code] =
        inspect_shape(32, 2048, 32, /*num_tokens=*/1, &mobile_apple);
    EXPECT_LE(wg.x, 4);
    EXPECT_GT(wg.y, 0);
  }
  // iOS Simulator disables Wave32 shuffle reduction.
  {
    ml_drift::GpuInfo apple_sim = m5_max;
    apple_sim.metal_info.is_simulator = true;
    auto [wg, code] =
        inspect_shape(260, 8192, 32, /*num_tokens=*/1, &apple_sim);
    EXPECT_GT(wg.x * wg.y, 0);
    EXPECT_THAT(code, testing::Not(testing::HasSubstr("simd_shuffle_xor")));
  }
}

TEST(MetalDecodeQuantizedFcNumericalTest,
     SubSplitsNarrowW5AndBroadcastMulAddEpilogueMatchReference) {
  ScopedEnvOverride force_on("LRT_METAL_DECODE_FC", "1");

  struct ShapeCase {
    int num_tokens;
    int out_ch;
    int in_ch;
    int block_size;
    const char* sub_splits;
    const char* wg_x;
    const char* wg_y;
    bool fuse_gate_and_residual;
    bool with_zp;
  };
  const ShapeCase kCases[] = {
      // Shared_down-style blockwise INT4 with sub_splits=2 + fused broadcast
      // Mul(gate) + residual Add(routed).
      {1, 128, 128, 32, "2", "4", "8", /*fuse_gate_and_residual=*/true,
       /*with_zp=*/false},
      // HC_mix_up-style short-K blockwise INT4 with sub_splits=4.
      {1, 128, 64, 32, "4", "4", "8", /*fuse_gate_and_residual=*/false,
       /*with_zp=*/false},
      // HC_down-style narrow N (`x_tasks=17`, `wg_x=1`).
      {1, 68, 256, 32, "1", "1", "8", /*fuse_gate_and_residual=*/false,
       /*with_zp=*/false},
      // DFlash 2 W=5 batched verify (`seq_len=5`) with fused epilogue.
      {5, 64, 128, 32, "1", "4", "4", /*fuse_gate_and_residual=*/true,
       /*with_zp=*/false},
      // Coarse block (`block_size=128`, `sub_slices > chunk_slices`) with
      // `sub_splits=2` and non-zero affine zero-points.
      {1, 64, 256, 128, "2", "4", "4", /*fuse_gate_and_residual=*/false,
       /*with_zp=*/true},
  };

  for (const ShapeCase& c : kCases) {
    SCOPED_TRACE(absl::StrCat("T=", c.num_tokens, " N=", c.out_ch,
                              " K=", c.in_ch, " sub=", c.sub_splits,
                              " fused=", c.fuse_gate_and_residual));
    ScopedEnvOverride env_sub("LRT_METAL_DECODE_FC_SUBSPLITS", c.sub_splits);
    ScopedEnvOverride env_wgx("LRT_METAL_DECODE_FC_WG_X", c.wg_x);
    ScopedEnvOverride env_wgy("LRT_METAL_DECODE_FC_WG_Y", c.wg_y);

    MlDriftTestBackendBridge bridge(ml_drift::CalculationsPrecision::kF16);
    ASSERT_THAT(bridge.Initialize(), IsOk());

    std::vector<float> x_vals(c.num_tokens * c.in_ch);
    for (int i = 0; i < static_cast<int>(x_vals.size()); ++i) {
      x_vals[i] = 0.25f * std::sin(0.17f * static_cast<float>(i + 1));
    }
    const int num_blocks = c.in_ch / c.block_size;
    std::vector<float> scales(c.out_ch * num_blocks);
    for (int i = 0; i < static_cast<int>(scales.size()); ++i) {
      scales[i] = 0.02f + 0.01f * static_cast<float>(i % 7);
    }
    std::vector<int8_t> q_signed(c.out_ch * c.in_ch);
    for (int i = 0; i < static_cast<int>(q_signed.size()); ++i) {
      q_signed[i] = static_cast<int8_t>((i * 11 + 3) % 15 - 7);
    }
    std::vector<int4_t> packed(c.out_ch * c.in_ch / 2);
    for (size_t i = 0; i < packed.size(); ++i) {
      packed[i] = int4_t{q_signed[2 * i], q_signed[2 * i + 1]};
    }
    std::vector<int64_t> zps;
    if (c.with_zp) {
      zps.resize(c.out_ch * num_blocks);
      for (int i = 0; i < static_cast<int>(zps.size()); ++i) {
        zps[i] = (i % 5) - 2;
      }
    }
    auto quant = std::make_shared<BlockwiseQuantization>(
        scales, c.with_zp ? ZeroPoints(zps) : ZeroPoints{}, c.block_size,
        /*quantized_dimension=*/0);
    TensorMLD x({.name = "x",
                 .type = Type::kFP32,
                 .shape = {1, c.num_tokens, c.in_ch}});
    TensorMLD w({.name = "w_i4",
                 .type = Type::kI4,
                 .shape = {c.out_ch, c.in_ch},
                 .buffer = packed,
                 .quantization = quant});
    TensorMLD routed({.name = "routed",
                      .type = Type::kFP32,
                      .shape = {1, c.num_tokens, c.out_ch}});
    TensorMLD gate(
        {.name = "gate", .type = Type::kFP32, .shape = {1, c.num_tokens, 1}});
    TensorMLD y = FullyConnected(x, w);
    std::vector<TensorHandle> inputs = {TensorHandle(x)};
    std::vector<float> routed_vals(c.num_tokens * c.out_ch);
    std::vector<float> gate_vals(c.num_tokens);
    if (c.fuse_gate_and_residual) {
      for (int i = 0; i < static_cast<int>(routed_vals.size()); ++i) {
        routed_vals[i] = 0.5f * std::cos(0.13f * static_cast<float>(i + 1));
      }
      for (int t = 0; t < c.num_tokens; ++t) {
        gate_vals[t] = 0.35f + 0.1f * static_cast<float>(t);
      }
      y = Add(routed, Mul(y, gate));
      inputs = {TensorHandle(routed), TensorHandle(gate), TensorHandle(x)};
    }
    ASSERT_THAT(bridge.BuildGraph(inputs, {TensorHandle(y)}), IsOk());
    EXPECT_THAT(bridge.node_names(),
                testing::Contains(testing::HasSubstr("_metal_decode")));
    if (c.fuse_gate_and_residual) {
      EXPECT_EQ(bridge.node_names().size(), 1);
    }
    ASSERT_THAT(
        bridge.SetInput(TensorHandle(x),
                        absl::MakeConstSpan(
                            reinterpret_cast<const std::byte*>(x_vals.data()),
                            x_vals.size() * sizeof(float))),
        IsOk());
    if (c.fuse_gate_and_residual) {
      ASSERT_THAT(bridge.SetInput(
                      TensorHandle(routed),
                      absl::MakeConstSpan(reinterpret_cast<const std::byte*>(
                                              routed_vals.data()),
                                          routed_vals.size() * sizeof(float))),
                  IsOk());
      ASSERT_THAT(bridge.SetInput(
                      TensorHandle(gate),
                      absl::MakeConstSpan(
                          reinterpret_cast<const std::byte*>(gate_vals.data()),
                          gate_vals.size() * sizeof(float))),
                  IsOk());
    }
    ASSERT_THAT(bridge.Execute(), IsOk());
    std::vector<float> got(c.num_tokens * c.out_ch);
    ASSERT_THAT(bridge.GetOutput(
                    TensorHandle(y),
                    absl::MakeSpan(reinterpret_cast<std::byte*>(got.data()),
                                   got.size() * sizeof(float))),
                IsOk());
    for (int t = 0; t < c.num_tokens; ++t) {
      for (int o = 0; o < c.out_ch; ++o) {
        double ref = 0.0;
        for (int k = 0; k < c.in_ch; ++k) {
          const int b = k / c.block_size;
          const int zp =
              c.with_zp ? static_cast<int>(zps[o * num_blocks + b]) : 0;
          ref += static_cast<double>(x_vals[t * c.in_ch + k]) *
                 static_cast<double>(q_signed[o * c.in_ch + k] - zp) *
                 static_cast<double>(scales[o * num_blocks + b]);
        }
        if (c.fuse_gate_and_residual) {
          ref = ref * static_cast<double>(gate_vals[t]) +
                static_cast<double>(routed_vals[t * c.out_ch + o]);
        }
        EXPECT_NEAR(got[t * c.out_ch + o], static_cast<float>(ref), 2e-2f)
            << "t=" << t << " o=" << o;
      }
    }
  }
}

// ML Drift's BatchedMatMul multiplies the (W, C) matrices of a [1, H, W, C]
// tensor. A rank 4 [B, H, M, K] operand with B > 1 used to give every batch the
// same result; the lowering folds B into H.
TEST(MlDriftBatchMatMulNumericalTest, BatchGreaterThanOneMatchesReference) {
  constexpr int kB = 2, kH = 3, kM = 4, kK = 8, kN = 4;
  MlDriftTestBackendBridge bridge(ml_drift::CalculationsPrecision::kF32);
  ASSERT_THAT(bridge.Initialize(), IsOk());
  Tensor<MlDriftMixinTag> lhs(
      {.name = "lhs", .type = Type::kFP32, .shape = {kB, kH, kM, kK}});
  Tensor<MlDriftMixinTag> rhs(
      {.name = "rhs", .type = Type::kFP32, .shape = {kB, kH, kK, kN}});
  Tensor<MlDriftMixinTag> out = BatchMatMul(lhs, rhs);
  ASSERT_THAT(bridge.BuildGraph({TensorHandle(lhs), TensorHandle(rhs)},
                                {TensorHandle(out)}),
              IsOk());

  std::vector<float> lhs_data(kB * kH * kM * kK);
  std::vector<float> rhs_data(kB * kH * kK * kN);
  for (size_t i = 0; i < lhs_data.size(); ++i) {
    lhs_data[i] = 0.1f * static_cast<float>((i * 7 + 3) % 11) - 0.5f;
  }
  for (size_t i = 0; i < rhs_data.size(); ++i) {
    rhs_data[i] = 0.1f * static_cast<float>((i * 5 + 1) % 13) - 0.6f;
  }
  for (auto [t, data] : {std::pair{&lhs, &lhs_data}, std::pair{&rhs, &rhs_data}}) {
    ASSERT_THAT(bridge.SetInput(TensorHandle(*t),
                                absl::MakeConstSpan(
                                    reinterpret_cast<const std::byte*>(data->data()),
                                    data->size() * sizeof(float))),
                IsOk());
  }
  ASSERT_THAT(bridge.Execute(), IsOk());
  std::vector<float> actual(kB * kH * kM * kN, 0.0f);
  ASSERT_THAT(
      bridge.GetOutput(TensorHandle(out),
                       absl::MakeSpan(reinterpret_cast<std::byte*>(actual.data()),
                                      actual.size() * sizeof(float))),
      IsOk());

  std::vector<float> expected(actual.size(), 0.0f);
  for (int bh = 0; bh < kB * kH; ++bh) {
    for (int m = 0; m < kM; ++m) {
      for (int n = 0; n < kN; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < kK; ++k) {
          acc += lhs_data[(bh * kM + m) * kK + k] * rhs_data[(bh * kK + k) * kN + n];
        }
        expected[(bh * kM + m) * kN + n] = acc;
      }
    }
  }
  EXPECT_THAT(actual, Pointwise(FloatNear(1e-4), expected));
}

}  // namespace
}  // namespace litert::tensor
