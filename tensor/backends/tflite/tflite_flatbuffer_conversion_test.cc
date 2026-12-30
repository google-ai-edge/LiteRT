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

#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
// clang-format off
// Define MaybeClamp before declaring the backend overload to exercise ADL.
#include "tensor/models/common/transformer_blocks.h"
// clang-format on

#include "tensor/arithmetic.h"
#include "tensor/backends/testing/numerical_test_bridge.h"
#include "tensor/backends/testing/numerical_test_suite.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/graph_traversal.h"
#include "tensor/internal/matchers.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/core/interpreter_builder.h"
#include "tflite/core/kernels/register.h"
#include "tflite/core/subgraph.h"
#include "tflite/interpreter.h"
#include "tflite/model_builder.h"
#include "tflite/schema/mutable/schema_generated.h"
#include "tflite/test_util.h"

namespace litert::tensor {
namespace {

using ::litert::tensor::IsOk;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsNull;
using ::testing::Lt;
using ::testing::Not;
using ::testing::Pointee;
using ::testing::SizeIs;
using ::testing::StrEq;
using ::testing::UnorderedElementsAre;
using ::testing::litert::AlignmentIs;
using ::tflite::TfLiteArrayIs;

using TensorTf = Tensor<TfLiteMixinTag>;

// Retrieves the tensor with the given `name`.
//
// `tensors` must be the list of tensor indices to search in
// `interpreter.tensors()`. Usually this is either `interpreter.inputs()` or
// `interpreter.outputs()`.
absl::StatusOr<TfLiteTensor&> GetTensor(const absl::string_view name,
                                        tflite::Interpreter& interpreter,
                                        const std::vector<int>& tensors) {
  if (name.empty()) {
    return absl::InvalidArgumentError("No name to look up.");
  }
  for (int t : tensors) {
    TfLiteTensor* tensor = interpreter.tensor(t);
    if (tensor && tensor->name == name) {
      return *tensor;
    }
  }
  return absl::NotFoundError("Named input tensor not found");
}

// Retrieves the input tensor with the given `name` in the `interpreter`.
absl::StatusOr<TfLiteTensor&> GetInputTensor(const absl::string_view name,
                                             tflite::Interpreter& interpreter) {
  return GetTensor(name, interpreter, interpreter.inputs());
}

// Retrieves the output tensor with the given `name` in the `interpreter`.
absl::StatusOr<TfLiteTensor&> GetOutputTensor(
    const absl::string_view name, tflite::Interpreter& interpreter) {
  return GetTensor(name, interpreter, interpreter.outputs());
}

// Limits of TFLite's builtin kernels. The converter writes valid flatbuffers
// for these graphs, which other TFLite runtimes (e.g. delegates) may run, but
// the builtin interpreter used by these tests rejects them when it prepares
// the ops. Each check returns Unimplemented for its limit, so that the tests
// skip these cases and still fail on any other interpreter error.

// Returns the information of the `index`-th input of `op`.
absl::StatusOr<const graph::TensorInformation&> GetInputInfo(
    const graph::Operation& op, size_t index) {
  if (op.inputs.size() <= index) {
    return absl::InvalidArgumentError("Missing operation input.");
  }
  return graph::GetInfo(op.inputs[index]);
}

bool IsBlockwise(const graph::TensorInformation& info) {
  return info.quantization != nullptr &&
         info.quantization->As<const graph::BlockwiseQuantization>().ok();
}

template <class Operation>
bool Is(const graph::Operation& op) {
  return op.GetTypeId() == internal::TypeId::Get<Operation>();
}

absl::Status CheckBatchMatMulRhsIsNotSubByte(const graph::Operation& op) {
  if (!Is<graph::BatchMatMulOperation>(op)) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& rhs,
                              GetInputInfo(op, 1));
  if (BitSize(rhs.type) < 8) {
    return absl::UnimplementedError(
        "TFLite's builtin BatchMatMul kernel doesn't support int4 and int2 "
        "right-hand sides.");
  }
  return absl::OkStatus();
}

// The builtin FullyConnected kernel only runs blockwise int4 weights.
absl::Status CheckFullyConnectedBlockwiseWeightsAreInt4(
    const graph::Operation& op) {
  if (!Is<graph::FullyConnectedOperation>(op)) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& weights,
                              GetInputInfo(op, 1));
  if (IsBlockwise(weights) && weights.type != Type::kI4) {
    return absl::UnimplementedError(
        "TFLite's builtin FullyConnected kernel only supports blockwise int4 "
        "weights.");
  }
  return absl::OkStatus();
}

// The builtin BatchMatMul kernel doesn't support blockwise quantization.
absl::Status CheckBatchMatMulRhsIsNotBlockwise(const graph::Operation& op) {
  if (!Is<graph::BatchMatMulOperation>(op)) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& rhs,
                              GetInputInfo(op, 1));
  if (IsBlockwise(rhs)) {
    return absl::UnimplementedError(
        "TFLite's builtin BatchMatMul kernel doesn't support blockwise "
        "quantization.");
  }
  return absl::OkStatus();
}

// Returns whether `info` has zero points that aren't 0.
bool HasNonZeroZeroPoints(const graph::TensorInformation& info) {
  if (info.quantization == nullptr) {
    return false;
  }
  if (auto pcq =
          info.quantization->As<const graph::PerChannelAffineQuantization>();
      pcq.ok()) {
    return !pcq->zero_points.IsSymmetric();
  }
  if (auto bwq = info.quantization->As<const graph::BlockwiseQuantization>();
      bwq.ok()) {
    return !bwq->zero_points.IsSymmetric();
  }
  return false;
}

// The builtin FullyConnected kernels don't support non-zero zero points of
// blockwise weights.
absl::Status CheckFullyConnectedBlockwiseWeightsAreSymmetric(
    const graph::Operation& op) {
  if (!Is<graph::FullyConnectedOperation>(op)) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& weights,
                              GetInputInfo(op, 1));
  if (IsBlockwise(weights) && HasNonZeroZeroPoints(weights)) {
    return absl::UnimplementedError(
        "TFLite's builtin FullyConnected kernels don't support non-zero zero "
        "points of blockwise weights.");
  }
  return absl::OkStatus();
}

// The builtin hybrid FullyConnected kernels (float input, int8, uint8, int4 or
// int2 weights) and the int4 and int2 kernels don't apply the zero points of
// the weights.
absl::Status CheckFullyConnectedZeroPointsAreApplied(
    const graph::Operation& op) {
  if (!Is<graph::FullyConnectedOperation>(op)) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& input,
                              GetInputInfo(op, 0));
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& weights,
                              GetInputInfo(op, 1));
  const bool is_sub_byte = BitSize(weights.type) < 8;
  const bool is_hybrid =
      input.type == Type::kFP32 &&
      (weights.type == Type::kI8 || weights.type == Type::kU8 || is_sub_byte);
  if ((is_hybrid || is_sub_byte) && HasNonZeroZeroPoints(weights)) {
    return absl::UnimplementedError(
        "TFLite's builtin hybrid, int4 and int2 FullyConnected kernels don't "
        "support non-zero zero points of the weights.");
  }
  return absl::OkStatus();
}

// The builtin hybrid BatchMatMul kernel (float left-hand side, int8 right-hand
// side) doesn't support non-zero zero points.
absl::Status CheckHybridBatchMatMulRhsIsSymmetric(const graph::Operation& op) {
  if (!Is<graph::BatchMatMulOperation>(op)) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& lhs,
                              GetInputInfo(op, 0));
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& rhs,
                              GetInputInfo(op, 1));
  if (lhs.type == Type::kFP32 && rhs.type == Type::kI8 &&
      HasNonZeroZeroPoints(rhs)) {
    return absl::UnimplementedError(
        "TFLite's builtin hybrid BatchMatMul kernel doesn't support non-zero "
        "zero points.");
  }
  return absl::OkStatus();
}

// The builtin Dequantize kernel doesn't support blockwise quantization.
absl::Status CheckDequantizeInputIsNotBlockwise(const graph::Operation& op) {
  if (!Is<graph::DequantizeOperation>(op)) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& input,
                              GetInputInfo(op, 0));
  if (IsBlockwise(input)) {
    return absl::UnimplementedError(
        "TFLite's builtin Dequantize kernel doesn't support blockwise "
        "quantization.");
  }
  return absl::OkStatus();
}

// Returns Unimplemented if the builtin interpreter can't run `op`.
absl::Status CheckBuiltinInterpreterLimits(const graph::Operation& op) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckFullyConnectedBlockwiseWeightsAreInt4(op));
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckFullyConnectedBlockwiseWeightsAreSymmetric(op));
  LRT_TENSOR_RETURN_IF_ERROR(CheckFullyConnectedZeroPointsAreApplied(op));
  LRT_TENSOR_RETURN_IF_ERROR(CheckBatchMatMulRhsIsNotSubByte(op));
  LRT_TENSOR_RETURN_IF_ERROR(CheckBatchMatMulRhsIsNotBlockwise(op));
  LRT_TENSOR_RETURN_IF_ERROR(CheckHybridBatchMatMulRhsIsSymmetric(op));
  LRT_TENSOR_RETURN_IF_ERROR(CheckDequantizeInputIsNotBlockwise(op));
  return absl::OkStatus();
}

class TfLiteTestBackendBridge : public TestBackendBridge {
 public:
  ~TfLiteTestBackendBridge() override = default;

  absl::Status Initialize() override { return absl::OkStatus(); }

  absl::Status BuildGraph(absl::Span<const TensorHandle> inputs,
                          absl::Span<const TensorHandle> outputs) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto execution_plan, GetExecutionPlan(outputs));
    for (const auto* op : execution_plan) {
      LRT_TENSOR_RETURN_IF_ERROR(CheckBuiltinInterpreterLimits(*op));
    }

    std::vector<TensorHandle> output_handles(outputs.begin(), outputs.end());
    if (auto subgraph = model_builder_.AddSubgraph(output_handles);
        !subgraph.ok()) {
      const absl::Status& s = subgraph.status();
      if (s.code() == absl::StatusCode::kInvalidArgument &&
          absl::StrContains(s.message(), "does not implement")) {
        return absl::UnimplementedError(s.message());
      }
      return s;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(model_data_, model_builder_.CreateFlatbuffer());
    model_ = tflite::FlatBufferModel::BuildFromBuffer(model_data_.data(),
                                                      model_data_.size());
    if (model_ == nullptr) {
      return absl::InternalError("Failed to build TfLite model from buffer");
    }
    tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
    auto builder_status =
        tflite::InterpreterBuilder(*model_, resolver)(&interpreter_);
    if (builder_status == kTfLiteUnresolvedOps) {
      return absl::UnimplementedError(
          "Failed to build TfLite interpreter due to unresolved ops");
    } else if (builder_status != kTfLiteOk) {
      return absl::InternalError("Failed to build TfLite interpreter");
    }
    auto allocate_status = interpreter_->AllocateTensors();
    if (allocate_status == kTfLiteUnresolvedOps) {
      return absl::UnimplementedError(
          "Failed to allocate TfLite interpreter tensors due to unresolved "
          "ops");
    } else if (allocate_status != kTfLiteOk) {
      return absl::InternalError(
          "Failed to allocate TfLite interpreter tensors");
    }
    return absl::OkStatus();
  }

  absl::Status SetInput(const TensorHandle& tensor,
                        absl::Span<const std::byte> data) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        TfLiteTensor & t, GetInputTensor(tensor.GetName(), *interpreter_));
    if (t.bytes != data.size()) {
      return absl::InvalidArgumentError("Input size mismatch");
    }
    std::memcpy(t.data.data, data.data(), data.size());
    return absl::OkStatus();
  }

  absl::Status Execute() override {
    if (interpreter_->Invoke() != kTfLiteOk) {
      return absl::InternalError("Failed to execute TfLite interpreter");
    }
    return absl::OkStatus();
  }

  absl::Status GetOutput(const TensorHandle& tensor,
                         absl::Span<std::byte> data) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        TfLiteTensor & t, GetOutputTensor(tensor.GetName(), *interpreter_));
    if (t.bytes != data.size()) {
      return absl::InvalidArgumentError("Output size mismatch");
    }
    std::memcpy(data.data(), t.data.data, data.size());
    return absl::OkStatus();
  }

 private:
  ModelFactory model_builder_;
  std::vector<char> model_data_;
  std::unique_ptr<tflite::FlatBufferModel> model_;
  std::unique_ptr<tflite::Interpreter> interpreter_;
};

struct TfLiteTraits {
  using Tag = TfLiteMixinTag;
  static std::unique_ptr<TestBackendBridge> CreateBridge() {
    return std::make_unique<TfLiteTestBackendBridge>();
  }
};

INSTANTIATE_TYPED_TEST_SUITE_P(TfLite, NumericalTestSuite, TfLiteTraits);

TEST(SerializationTest, BuildOneSubgraphAndRunIt) {
  {
    TensorTf a({.name = "a", .type = Type::kI32, .shape = {3, 3}});
    TensorTf b({.name = "b", .type = Type::kI32, .shape = {3, 3}});
    TensorTf c({.name = "c", .type = Type::kI32, .shape = {3, 3}});
    TensorTf d = Mul(a, b);
    TensorTf e = Add(c, d);
    d.SetName("d");
    e.SetName("e");
    ASSERT_THAT(Save({e, d}, "/tmp/fma.tflite"), IsOk());
  }

  auto model = tflite::FlatBufferModel::BuildFromFile("/tmp/fma.tflite");
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->inputs().size(), 3);
  ASSERT_EQ(interpreter->outputs().size(), 2);

  {  // We are scoping these tests because these references may go stale when
    // calling `Invoke`.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TfLiteTensor & a,
                                    GetInputTensor("a", *interpreter));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TfLiteTensor & b,
                                    GetInputTensor("b", *interpreter));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TfLiteTensor & c,
                                    GetInputTensor("c", *interpreter));

    EXPECT_EQ(a.type, kTfLiteInt32);
    EXPECT_THAT(a.dims, TfLiteArrayIs({3, 3}));

    EXPECT_EQ(b.type, kTfLiteInt32);
    EXPECT_THAT(b.dims, TfLiteArrayIs({3, 3}));

    EXPECT_EQ(c.type, kTfLiteInt32);
    EXPECT_THAT(c.dims, TfLiteArrayIs({3, 3}));

    {  // Setting input 0.
      const int32_t input_data_ref[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
      std::memcpy(reinterpret_cast<int32_t*>(a.data.data), input_data_ref,
                  sizeof(input_data_ref));
    }
    {  // Setting input 1.
      const int32_t input_data_ref[9] = {9, 8, 7, 6, 5, 4, 3, 2, 1};
      std::memcpy(reinterpret_cast<int32_t*>(b.data.data), input_data_ref,
                  sizeof(input_data_ref));
    }
    {  // Setting input 2.
      const int32_t input_data_ref[9] = {2, 2, 2, 2, 2, 2, 2, 2, 2};
      std::memcpy(reinterpret_cast<int32_t*>(c.data.data), input_data_ref,
                  sizeof(input_data_ref));
    }
  }

  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TfLiteTensor & d,
                                    GetOutputTensor("d", *interpreter));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TfLiteTensor & e,
                                    GetOutputTensor("e", *interpreter));

    EXPECT_EQ(d.type, kTfLiteInt32);
    EXPECT_THAT(d.dims, TfLiteArrayIs({3, 3}));

    EXPECT_EQ(e.type, kTfLiteInt32);
    EXPECT_THAT(e.dims, TfLiteArrayIs({3, 3}));

    {  // Checking output 0.
      absl::Span<const int32_t> output_data(
          reinterpret_cast<int32_t*>(d.data.data), 9);
      EXPECT_THAT(output_data, ElementsAre(9, 16, 21, 24, 25, 24, 21, 16, 9));
    }
    {  // Checking output 1.
      absl::Span<const int32_t> output_data(
          reinterpret_cast<int32_t*>(e.data.data), 9);
      EXPECT_THAT(output_data, ElementsAre(11, 18, 23, 26, 27, 26, 23, 18, 11));
    }
  }
}

TEST(SerializationTest, BuildTwoSubgraphs) {
  const std::string model_path =
      testing::TempDir() + "/" +
      testing::UnitTest::GetInstance()->current_test_info()->name() + ".tflite";
  ModelFactory model_builder;
  {
    TensorTf a({.name = "a", .type = Type::kI32, .shape = {3, 3}});
    TensorTf b({.name = "b", .type = Type::kI32, .shape = {3, 3}});
    TensorTf c({.name = "c", .type = Type::kI32, .shape = {3, 3}});
    TensorTf d = Mul(a, b).SetName("d");
    TensorTf e = Add(c, d).SetName("e");
    EXPECT_THAT(model_builder.AddSubgraph({e, d}), IsOk());
  }
  {
    TensorTf f({.name = "f", .type = Type::kI32, .shape = {3, 3}});
    TensorTf g({.name = "g", .type = Type::kI32, .shape = {3, 3}});
    TensorTf h = Add(f, g).SetName("h");
    EXPECT_THAT(model_builder.AddSubgraph({h}), IsOk());
  }
  EXPECT_THAT(model_builder.Save(model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->subgraphs_size(), 2);
  EXPECT_THAT(interpreter->subgraph(0)->inputs(), SizeIs(3));
  EXPECT_THAT(interpreter->subgraph(0)->outputs(), SizeIs(2));
  EXPECT_THAT(interpreter->subgraph(1)->inputs(), SizeIs(2));
  EXPECT_THAT(interpreter->subgraph(1)->outputs(), SizeIs(1));
}

TEST(SerializationTest, BuildTwoSignatures) {
  const std::string model_path =
      testing::TempDir() + "/" +
      testing::UnitTest::GetInstance()->current_test_info()->name() + ".tflite";
  const char kSignature1[] = "signature1";
  const char kSignature2[] = "signature2";
  ModelFactory model_builder;
  {
    TensorTf a({.name = "a", .type = Type::kI32, .shape = {3, 3}});
    TensorTf b({.name = "b", .type = Type::kI32, .shape = {3, 3}});
    TensorTf c({.name = "c", .type = Type::kI32, .shape = {3, 3}});
    TensorTf d = Mul(a, b).SetName("d");
    TensorTf e = Add(c, d).SetName("e");
    EXPECT_THAT(model_builder.AddSignature({e, d}, /*name=*/kSignature1),
                IsOk());
  }
  {
    TensorTf f({.name = "f", .type = Type::kI32, .shape = {3, 3}});
    TensorTf g({.name = "g", .type = Type::kI32, .shape = {3, 3}});
    TensorTf h = Add(f, g).SetName("h");
    EXPECT_THAT(model_builder.AddSignature({h}, /*name=*/kSignature2), IsOk());
  }
  EXPECT_THAT(model_builder.Save(model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_THAT(interpreter->signature_keys(),
              UnorderedElementsAre(Pointee(StrEq(kSignature1)),
                                   Pointee(StrEq(kSignature2))));
  EXPECT_THAT(interpreter->signature_inputs(kSignature1), SizeIs(3));
  EXPECT_THAT(interpreter->signature_outputs(kSignature1), SizeIs(2));
  EXPECT_THAT(interpreter->input_tensor_by_signature("a", kSignature1),
              Not(nullptr));
  EXPECT_THAT(interpreter->input_tensor_by_signature("b", kSignature1),
              Not(nullptr));
  EXPECT_THAT(interpreter->input_tensor_by_signature("c", kSignature1),
              Not(nullptr));
  EXPECT_THAT(interpreter->output_tensor_by_signature("d", kSignature1),
              Not(nullptr));
  EXPECT_THAT(interpreter->output_tensor_by_signature("e", kSignature1),
              Not(nullptr));

  EXPECT_THAT(interpreter->signature_inputs(kSignature2), SizeIs(2));
  EXPECT_THAT(interpreter->signature_outputs(kSignature2), SizeIs(1));
  EXPECT_THAT(interpreter->input_tensor_by_signature("f", kSignature2),
              Not(nullptr));
  EXPECT_THAT(interpreter->input_tensor_by_signature("g", kSignature2),
              Not(nullptr));
  EXPECT_THAT(interpreter->output_tensor_by_signature("h", kSignature2),
              Not(nullptr));
}

TEST(SerializationTest, SignatureRetainsDisconnectedExplicitInput) {
  const std::string model_path =
      testing::TempDir() + "/" +
      testing::UnitTest::GetInstance()->current_test_info()->name() + ".tflite";
  ModelFactory model_builder;
  TensorTf x({.name = "x", .type = Type::kFP32, .shape = {1}});
  TensorTf control({.name = "control", .type = Type::kI32, .shape = {1}});
  TensorTf y = Add(x, 1.0f).SetName("y");
  ASSERT_THAT(model_builder.AddSignature({x, control}, {y}, "main"), IsOk());
  ASSERT_THAT(model_builder.Save(model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  EXPECT_THAT(interpreter->signature_inputs("main"), SizeIs(2));
  EXPECT_THAT(interpreter->signature_outputs("main"), SizeIs(1));
  EXPECT_THAT(interpreter->input_tensor_by_signature("control", "main"),
              Not(nullptr));
  EXPECT_THAT(interpreter->input_tensor_by_signature("x", "main"),
              Not(nullptr));
  EXPECT_THAT(interpreter->output_tensor_by_signature("y", "main"),
              Not(nullptr));
}

TEST(SerializationTest, ExplicitSignatureOmitsUnusedMultiOutputSiblings) {
  ModelFactory model_builder;
  TensorTf scores({.name = "scores", .type = Type::kFP32, .shape = {4}});
  TensorTf control({.name = "control", .type = Type::kI32, .shape = {1}});
  std::vector<TensorTf> topk = TopK(scores, 2);
  // Leave `topk[0]` (values) unused and expose only a consumer of `topk[1]`.
  TensorTf one({.type = Type::kI32,
                .shape = {1},
                .buffer = OwningCpuBuffer::Copy<Type::kI32>({1})});
  TensorTf out = Add(topk[1], one).SetName("out");
  ASSERT_THAT(model_builder.AddSignature({scores, control}, {out}, "decode"),
              IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());

  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());
  ASSERT_NE(model, nullptr);
  ASSERT_THAT(model->GetModel()->subgraphs(), Pointee(SizeIs(1)));
  const auto* subgraph = model->GetModel()->subgraphs()->Get(0);
  ASSERT_THAT(subgraph->outputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(model->GetModel()->signature_defs(), Pointee(SizeIs(1)));
  const auto* sig = model->GetModel()->signature_defs()->Get(0);
  std::vector<std::string> sig_inputs;
  for (const auto* entry : *sig->inputs()) {
    sig_inputs.push_back(entry->name()->str());
  }
  std::vector<std::string> sig_outputs;
  for (const auto* entry : *sig->outputs()) {
    sig_outputs.push_back(entry->name()->str());
  }
  EXPECT_THAT(sig_inputs, ElementsAre("scores", "control"));
  EXPECT_THAT(sig_outputs, ElementsAre("out"));

  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  TfLiteTensor* scores_tensor =
      interpreter->input_tensor_by_signature("scores", "decode");
  ASSERT_NE(scores_tensor, nullptr);
  const float input_values[] = {1.0f, 5.0f, 3.0f, 4.0f};
  std::memcpy(scores_tensor->data.f, input_values, sizeof(input_values));
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
  const TfLiteTensor* out_tensor =
      interpreter->output_tensor_by_signature("out", "decode");
  ASSERT_NE(out_tensor, nullptr);
  EXPECT_THAT(absl::MakeConstSpan(out_tensor->data.i32, 2), ElementsAre(2, 4));
}

TEST(SerializationTest, ExplicitSignaturePreservesRequestedOutputsInOrder) {
  ModelFactory model_builder;
  TensorTf scores({.name = "scores", .type = Type::kFP32, .shape = {4}});
  std::vector<TensorTf> topk = TopK(scores, 2);
  topk[0].SetName("values");
  topk[1].SetName("indices");
  ASSERT_THAT(
      model_builder.AddSignature({scores}, {topk[1], scores, topk[0]}, "main"),
      IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());

  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());
  ASSERT_NE(model, nullptr);
  const auto* subgraph = model->GetModel()->subgraphs()->Get(0);
  ASSERT_THAT(subgraph->outputs(), Pointee(SizeIs(3)));
  const auto* sig = model->GetModel()->signature_defs()->Get(0);
  std::vector<std::string> sig_outputs;
  for (const auto* entry : *sig->outputs()) {
    sig_outputs.push_back(entry->name()->str());
  }
  EXPECT_THAT(sig_outputs, ElementsAre("indices", "scores", "values"));
}

TEST(SerializationTest, AddingAnEmptySubgraphFails) {
  ModelFactory model_builder;
  EXPECT_THAT(model_builder.AddSubgraph({}), Not(IsOk()));
}

TEST(SerializationTest, ShapeSignaturePreservesConcreteShapeAndStrictResize) {
  const auto path = testing::TempDir() + "/explicit_shape_signature.tflite";
  TensorTf input({.name = "input", .type = Type::kFP32, .shape = {1, 3, 4}});
  auto output = Add(input, 1.0f);
  ModelFactory factory;
  ASSERT_THAT(factory.SetShapeSignature(input, {1, -1, 4}), IsOk());
  ASSERT_THAT(factory.SetShapeSignature(output, {1, -1, 4}), IsOk());
  ASSERT_THAT(factory.AddSignature({output}, "main"), IsOk());
  ASSERT_THAT(factory.Save(path), IsOk());
  // Export annotations don't mutate the authoring graph's concrete shapes.
  EXPECT_THAT(input.GetShape(), ElementsAre(1, 3, 4));
  EXPECT_THAT(output.GetShape(), ElementsAre(1, 3, 4));
  auto model = tflite::FlatBufferModel::BuildFromFile(path.c_str());
  ASSERT_NE(model, nullptr);
  const auto* subgraph = model->GetModel()->subgraphs()->Get(0);
  const auto* serialized_input =
      subgraph->tensors()->Get(subgraph->inputs()->Get(0));
  EXPECT_THAT(*serialized_input->shape(), ElementsAre(1, 3, 4));
  ASSERT_NE(serialized_input->shape_signature(), nullptr);
  EXPECT_THAT(*serialized_input->shape_signature(), ElementsAre(1, -1, 4));
  const auto* serialized_output =
      subgraph->tensors()->Get(subgraph->outputs()->Get(0));
  EXPECT_THAT(*serialized_output->shape(), ElementsAre(1, 3, 4));
  ASSERT_NE(serialized_output->shape_signature(), nullptr);
  EXPECT_THAT(*serialized_output->shape_signature(), ElementsAre(1, -1, 4));

  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  const int input_index = interpreter->inputs()[0];
  for (int rows : {3, 1, 7, 2, 0, 5}) {
    ASSERT_EQ(interpreter->ResizeInputTensorStrict(input_index, {1, rows, 4}),
              kTfLiteOk);
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
    for (int i = 0; i < rows * 4; ++i)
      interpreter->typed_input_tensor<float>(0)[i] =
          static_cast<float>(i + rows);
    ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
    const auto* result = interpreter->output_tensor(0);
    EXPECT_EQ(result->dims->data[1], rows);
    for (int i = 0; i < rows * 4; ++i)
      EXPECT_EQ(result->data.f[i], static_cast<float>(i + rows + 1));
  }
  EXPECT_EQ(interpreter->ResizeInputTensorStrict(input_index, {2, 5, 4}),
            kTfLiteError);
  EXPECT_EQ(interpreter->ResizeInputTensorStrict(input_index, {1, 5, 8}),
            kTfLiteError);
}

TEST(SerializationTest, ShapeSignatureRejectsInvalidAnnotations) {
  TensorTf input({.name = "input", .type = Type::kFP32, .shape = {1, 3, 4}});
  TensorTf constant({.name = "constant",
                     .shape = {2},
                     .buffer = std::vector<float>{1.0f, 2.0f}});
  ModelFactory factory;
  EXPECT_THAT(factory.SetShapeSignature(input, {-1, 4}), Not(IsOk()));
  EXPECT_THAT(factory.SetShapeSignature(input, {1, -2, 4}), Not(IsOk()));
  EXPECT_THAT(factory.SetShapeSignature(input, {1, -1, 8}), Not(IsOk()));
  EXPECT_THAT(factory.SetShapeSignature(constant, {-1}), Not(IsOk()));
  EXPECT_THAT(factory.SetShapeSignature(TensorHandle::Invalid(), {-1}),
              Not(IsOk()));
}

TEST(SerializationTest, ShapeSignatureDoesNotLeakIntoOtherFactories) {
  TensorTf input({.name = "input", .type = Type::kFP32, .shape = {2}});
  auto output = Add(input, 1.0f);
  ModelFactory annotated, original;
  ASSERT_THAT(annotated.SetShapeSignature(input, {-1}), IsOk());
  ASSERT_THAT(annotated.AddSignature({output}, "main"), IsOk());
  ASSERT_THAT(original.AddSignature({output}, "main"), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto bytes, original.CreateFlatbuffer());
  const auto* subgraph = tflite::GetModel(bytes.data())->subgraphs()->Get(0);
  const auto* tensor = subgraph->tensors()->Get(subgraph->inputs()->Get(0));
  EXPECT_EQ(tensor->shape_signature(), nullptr);
}

TEST(SerializationTest, AddingAnEmptySignatureFails) {
  ModelFactory model_builder;
  EXPECT_THAT(model_builder.AddSignature({}, /*name=*/"sig-name"), Not(IsOk()));
}

TEST(SerializationTest, ConstantTensorWorks) {
  const std::string model_path = testing::TempDir() + "/mul.tflite";
  const std::vector<int32_t> a_data = {1, 2, 3, 4};
  const std::vector<int32_t> b_data = {8, 7, 6, 5};
  {
    TensorTf a({.type = Type::kI32, .shape = {2, 2}, .buffer = a_data});
    TensorTf b({.type = Type::kI32, .shape = {2, 2}, .buffer = b_data});
    TensorTf c = Mul(a, b).SetName("c");
    ASSERT_THAT(Save({c}, model_path), IsOk());
  }

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->inputs().size(), 0);
  ASSERT_EQ(interpreter->outputs().size(), 1);

  ASSERT_EQ(interpreter->tensors_size(), 3);
  ASSERT_THAT(interpreter->tensor(0)->data.raw_const,
              AlignmentIs(alignof(double)));
  ASSERT_THAT(interpreter->tensor(1)->data.raw_const,
              AlignmentIs(alignof(double)));

  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TfLiteTensor & c,
                                    GetOutputTensor("c", *interpreter));
    EXPECT_EQ(c.type, kTfLiteInt32);
    EXPECT_THAT(c.dims, TfLiteArrayIs({2, 2}));
    absl::Span<const int32_t> output_data(
        reinterpret_cast<int32_t*>(c.data.data), 4);
    EXPECT_THAT(output_data, ElementsAre(8, 14, 18, 20));
  }
}

TEST(SerializationTest, SharedConstantTensorAcrossSubgraphs) {
  const std::string model_path = testing::TempDir() + "/shared_const.tflite";
  const std::vector<int32_t> shared_data = {1, 2, 3, 4};
  ModelFactory model_builder;

  std::shared_ptr<Buffer> shared_buffer =
      OwningCpuBuffer::Copy<Type::kI32>(shared_data);

  {
    TensorTf a({.type = Type::kI32, .shape = {2, 2}, .buffer = shared_buffer});
    TensorTf b({.type = Type::kI32,
                .shape = {2, 2},
                .buffer = std::vector<int32_t>{8, 7, 6, 5}});
    TensorTf c = Mul(a, b).SetName("c");
    ASSERT_THAT(model_builder.AddSignature({c}, /*name=*/"sig1"), IsOk());
  }
  {
    TensorTf a({.type = Type::kI32, .shape = {2, 2}, .buffer = shared_buffer});
    TensorTf d({.type = Type::kI32,
                .shape = {2, 2},
                .buffer = std::vector<int32_t>{1, 1, 1, 1}});
    TensorTf e = Add(a, d).SetName("e");
    ASSERT_THAT(model_builder.AddSignature({e}, /*name=*/"sig2"), IsOk());
  }

  ASSERT_THAT(model_builder.Save(model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);

  // Verify that the model has only 4 buffers:
  // 0: empty, 1: shared_data, 2: {8,7,6,5}, 3: {1,1,1,1}
  EXPECT_THAT(model->GetModel()->buffers(), Pointee(SizeIs(4)));
}

TEST(SerializationTest, CreateFlatbufferWorks) {
  const std::vector<int32_t> a_data = {1, 2, 3, 4};
  const std::vector<int32_t> b_data = {8, 7, 6, 5};
  std::vector<char> model_data;
  {
    TensorTf a(
        {.name = "a", .type = Type::kI32, .shape = {2, 2}, .buffer = a_data});
    TensorTf b(
        {.name = "b", .type = Type::kI32, .shape = {2, 2}, .buffer = b_data});
    TensorTf c = Mul(a, b).SetName("c");
    ModelFactory model_builder;
    ASSERT_THAT(model_builder.AddSubgraph({c}), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data,
                                    model_builder.CreateFlatbuffer());
  }
  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());
  ASSERT_THAT(model->GetModel()->buffers(), Pointee(SizeIs(3)));
  auto buffer_0 = model->GetModel()->buffers()->Get(0);
  EXPECT_THAT(buffer_0->offset(), Lt(model_data.size()));
  EXPECT_THAT(buffer_0->offset() + buffer_0->size(), Lt(model_data.size()));
  EXPECT_THAT(buffer_0->offset(), AlignmentIs(kCpuBufferAlignment));
  auto buffer_1 = model->GetModel()->buffers()->Get(1);
  ASSERT_THAT(buffer_1->offset(), Lt(model_data.size()));
  ASSERT_THAT(buffer_1->offset() + buffer_1->size(), Lt(model_data.size()));
  EXPECT_THAT(buffer_1->offset(), AlignmentIs(kCpuBufferAlignment));
  auto buffer_2 = model->GetModel()->buffers()->Get(2);
  ASSERT_THAT(buffer_2->offset(), Lt(model_data.size()));
  ASSERT_THAT(buffer_2->offset() + buffer_2->size(), Lt(model_data.size()));
  EXPECT_THAT(buffer_2->offset(), AlignmentIs(kCpuBufferAlignment));

  ASSERT_THAT(model->GetModel()->subgraphs(), Pointee(SizeIs(1)));
  auto subgraph = model->GetModel()->subgraphs()->Get(0);

  EXPECT_THAT(subgraph->tensors(), Pointee(SizeIs(3)));
  std::unordered_map<std::string, const tflite::Buffer*> named_buffers;
  ASSERT_THAT(subgraph->tensors()->Get(0)->name(), Not(IsNull()));
  named_buffers.emplace(
      subgraph->tensors()->Get(0)->name()->str(),
      model->GetModel()->buffers()->Get(subgraph->tensors()->Get(0)->buffer()));
  ASSERT_THAT(subgraph->tensors()->Get(1)->name(), Not(IsNull()));
  named_buffers.emplace(
      subgraph->tensors()->Get(1)->name()->str(),
      model->GetModel()->buffers()->Get(subgraph->tensors()->Get(1)->buffer()));
  ASSERT_THAT(subgraph->tensors()->Get(2)->name(), Not(IsNull()));
  named_buffers.emplace(
      subgraph->tensors()->Get(2)->name()->str(),
      model->GetModel()->buffers()->Get(subgraph->tensors()->Get(2)->buffer()));
  EXPECT_THAT(absl::Span<const int32_t>(
                  reinterpret_cast<int32_t*>(model_data.data() +
                                             named_buffers["a"]->offset()),
                  named_buffers["a"]->size() / sizeof(int32_t)),
              ElementsAreArray(a_data));
  EXPECT_THAT(absl::Span<const int32_t>(
                  reinterpret_cast<int32_t*>(model_data.data() +
                                             named_buffers["b"]->offset()),
                  named_buffers["b"]->size() / sizeof(int32_t)),
              ElementsAreArray(b_data));

  EXPECT_THAT(subgraph->inputs(), IsNull());
  EXPECT_THAT(subgraph->outputs(), Pointee(SizeIs(1)));
  EXPECT_THAT(subgraph->operators(), Pointee(SizeIs(1)));
  auto op = subgraph->operators()->Get(0);
  EXPECT_THAT(op->opcode_index(), Eq(0));
  EXPECT_THAT(op->inputs(), Pointee(SizeIs(2)));
  EXPECT_THAT(op->outputs(), Pointee(SizeIs(1)));

  ASSERT_THAT(model->GetModel()->operator_codes(), Pointee(SizeIs(1)));
  EXPECT_THAT(model->GetModel()->operator_codes()->Get(0)->builtin_code(),
              Eq(tflite::BuiltinOperator_MUL));
}

TEST(SerializationTest, CanSerializeStableHLOComposite) {
  const std::vector<int32_t> constant_data = {1, 2, 3, 4};
  std::vector<char> model_data;
  {
    TensorTf constant({.name = "constant",
                       .type = Type::kI32,
                       .shape = {2, 2},
                       .buffer = constant_data});
    TensorTf input({.name = "input", .type = Type::kI32, .shape = {2, 2}});
    TensorTf output = StableHLOComposite(
                          StableHLOCompositeOptions{
                              .name = "stablehlo.add",
                              .composite_attributes = {1, 2, 3},
                              .version = 7,
                          },
                          [](TensorTf x, TensorTf y) {
                            return Add(x, y).SetName("decomposition_sum");
                          },
                          constant, input)
                          .SetName("composite_sum");

    ModelFactory model_builder;
    ASSERT_THAT(model_builder.AddSubgraph({output}), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data,
                                    model_builder.CreateFlatbuffer());
  }

  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_THAT(model_fb->subgraphs(), Pointee(SizeIs(2)));
  const tflite::SubGraph* parent = model_fb->subgraphs()->Get(0);
  const tflite::SubGraph* decomposition = model_fb->subgraphs()->Get(1);

  ASSERT_THAT(parent->operators(), Pointee(SizeIs(1)));
  const tflite::Operator* composite_op = parent->operators()->Get(0);
  ASSERT_THAT(model_fb->operator_codes(), Pointee(SizeIs(2)));
  EXPECT_EQ(model_fb->operator_codes()
                ->Get(composite_op->opcode_index())
                ->builtin_code(),
            tflite::BuiltinOperator_STABLEHLO_COMPOSITE);

  const tflite::StableHLOCompositeOptions* composite_options =
      composite_op->builtin_options_2_as_StableHLOCompositeOptions();
  ASSERT_NE(composite_options, nullptr);
  ASSERT_NE(composite_options->name(), nullptr);
  EXPECT_EQ(composite_options->name()->str(), "stablehlo.add");
  EXPECT_EQ(composite_options->decomposition_subgraph_index(), 1);
  EXPECT_EQ(composite_options->version(), 7);
  ASSERT_NE(composite_options->composite_attributes(), nullptr);
  ASSERT_EQ(composite_options->composite_attributes()->size(), 3);
  EXPECT_EQ(composite_options->composite_attributes()->Get(0), 1);
  EXPECT_EQ(composite_options->composite_attributes()->Get(1), 2);
  EXPECT_EQ(composite_options->composite_attributes()->Get(2), 3);
  EXPECT_EQ(composite_options->composite_attributes_format(),
            tflite::CustomOptionsFormat_FLEXBUFFERS);

  ASSERT_THAT(parent->inputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(parent->outputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(composite_op->inputs(), Pointee(SizeIs(2)));
  ASSERT_THAT(composite_op->outputs(), Pointee(SizeIs(1)));
  const tflite::Tensor* parent_constant =
      parent->tensors()->Get(composite_op->inputs()->Get(0));
  const tflite::Tensor* parent_output =
      parent->tensors()->Get(parent->outputs()->Get(0));
  EXPECT_NE(parent_constant->buffer(), 0);
  ASSERT_NE(parent_output->name(), nullptr);
  EXPECT_EQ(parent_output->name()->str(), "composite_sum");

  ASSERT_THAT(decomposition->inputs(), Pointee(SizeIs(2)));
  ASSERT_THAT(decomposition->outputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(decomposition->operators(), Pointee(SizeIs(1)));
  EXPECT_EQ(model_fb->operator_codes()
                ->Get(decomposition->operators()->Get(0)->opcode_index())
                ->builtin_code(),
            tflite::BuiltinOperator_ADD);
  for (int i = 0; i < decomposition->inputs()->size(); ++i) {
    const tflite::Tensor* decomposition_input =
        decomposition->tensors()->Get(decomposition->inputs()->Get(i));
    EXPECT_EQ(decomposition_input->buffer(), 0);
  }
  const tflite::Tensor* decomposition_output =
      decomposition->tensors()->Get(decomposition->outputs()->Get(0));
  ASSERT_NE(decomposition_output->name(), nullptr);
  EXPECT_EQ(decomposition_output->name()->str(), "decomposition_sum");
}

TEST(SerializationTest, StableHLOCompositeRetainsDisconnectedInput) {
  std::vector<char> model_data;
  {
    TensorTf input({.name = "input", .type = Type::kFP32, .shape = {1}});
    TensorTf runtime_params(
        {.name = "runtime_params", .type = Type::kI32, .shape = {7}});
    TensorTf output = StableHLOComposite(
        "test.disconnected_input",
        [](TensorTf value, TensorTf) { return Add(value, value); }, input,
        runtime_params);

    ModelFactory model_builder;
    ASSERT_THAT(model_builder.AddSubgraph({output}), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data,
                                    model_builder.CreateFlatbuffer());
  }

  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_THAT(model_fb->subgraphs(), Pointee(SizeIs(2)));
  const tflite::SubGraph* decomposition = model_fb->subgraphs()->Get(1);
  ASSERT_THAT(decomposition->inputs(), Pointee(SizeIs(2)));
  EXPECT_EQ(decomposition->tensors()
                ->Get(decomposition->inputs()->Get(0))
                ->name()
                ->str(),
            "test.disconnected_input/decomposition_input_0");
  EXPECT_EQ(decomposition->tensors()
                ->Get(decomposition->inputs()->Get(1))
                ->name()
                ->str(),
            "test.disconnected_input/decomposition_input_1");
}

TEST(SerializationTest,
     StableHLOCompositePreservesOutputOrderUnderCreationOrder) {
  std::vector<char> model_data;
  {
    TensorTf a({.name = "a", .type = Type::kFP32, .shape = {2, 2}});
    TensorTf b({.name = "b", .type = Type::kFP32, .shape = {2, 4}});
    auto [out_small, out_large] = StableHLOComposite(
        "test.multi_output",
        [](TensorTf x, TensorTf y) {
          // Create the second output first so kCreationOrder visits it before
          // the first.
          TensorTf second = Add(y, y).SetName("decomp_second");
          TensorTf first = Add(x, x).SetName("decomp_first");
          return std::make_tuple(first, second);
        },
        a, b);
    out_small.SetName("out_small");
    out_large.SetName("out_large");

    ModelFactory model_builder;
    model_builder.SetExecutionPlanOrder(ExecutionPlanOrder::kCreationOrder);
    ASSERT_THAT(model_builder.AddSubgraph({out_small, out_large}), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data,
                                    model_builder.CreateFlatbuffer());
  }

  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                               model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_THAT(model_fb->subgraphs(), Pointee(SizeIs(2)));
  const tflite::SubGraph* parent = model_fb->subgraphs()->Get(0);
  const tflite::SubGraph* decomposition = model_fb->subgraphs()->Get(1);

  ASSERT_THAT(parent->outputs(), Pointee(SizeIs(2)));
  EXPECT_EQ(parent->tensors()->Get(parent->outputs()->Get(0))->name()->str(),
            "out_small");
  EXPECT_EQ(parent->tensors()->Get(parent->outputs()->Get(1))->name()->str(),
            "out_large");

  // Operators follow creation order (decomp_second before decomp_first), while
  // outputs preserve the caller-requested order (decomp_first, decomp_second).
  ASSERT_THAT(decomposition->operators(), Pointee(SizeIs(2)));
  EXPECT_EQ(decomposition->tensors()
                ->Get(decomposition->operators()->Get(0)->outputs()->Get(0))
                ->name()
                ->str(),
            "decomp_second");
  EXPECT_EQ(decomposition->tensors()
                ->Get(decomposition->operators()->Get(1)->outputs()->Get(0))
                ->name()
                ->str(),
            "decomp_first");

  ASSERT_THAT(decomposition->outputs(), Pointee(SizeIs(2)));
  const tflite::Tensor* decomp_out0 =
      decomposition->tensors()->Get(decomposition->outputs()->Get(0));
  const tflite::Tensor* decomp_out1 =
      decomposition->tensors()->Get(decomposition->outputs()->Get(1));
  EXPECT_EQ(decomp_out0->name()->str(), "decomp_first");
  EXPECT_THAT(*decomp_out0->shape(), ElementsAre(2, 2));
  EXPECT_EQ(decomp_out1->name()->str(), "decomp_second");
  EXPECT_THAT(*decomp_out1->shape(), ElementsAre(2, 4));
}

TEST(SerializationTest,
     StableHLOCompositeDecompositionDoesNotEmitImplicitSinkOutputs) {
  std::vector<char> model_data;
  {
    TensorTf a({.name = "a", .type = Type::kFP32, .shape = {2, 4}});
    TensorTf out = StableHLOComposite(
        "test.split_first_half",
        [](TensorTf x) {
          // Split produces two outputs; only the first is returned. The unused
          // second output must not be appended as an implicit decomposition
          // subgraph output (which would violate STABLEHLO_COMPOSITE arity).
          std::vector<TensorTf> halves = Split(x, /*axis=*/1, /*num_splits=*/2);
          return Add(halves[0], halves[0]).SetName("decomp_only_output");
        },
        a);
    out.SetName("out");

    ModelFactory model_builder;
    ASSERT_THAT(model_builder.AddSubgraph({out}), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data,
                                    model_builder.CreateFlatbuffer());
  }

  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                               model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_THAT(model_fb->subgraphs(), Pointee(SizeIs(2)));
  const tflite::SubGraph* decomposition = model_fb->subgraphs()->Get(1);
  ASSERT_NE(decomposition->name(), nullptr);
  EXPECT_EQ(decomposition->name()->str(), "test.split_first_half.impl_1");
  ASSERT_THAT(decomposition->outputs(), Pointee(SizeIs(1)));
  EXPECT_EQ(decomposition->tensors()
                ->Get(decomposition->outputs()->Get(0))
                ->name()
                ->str(),
            "decomp_only_output");
}

TEST(SerializationTest, UnnamedInputsAndOutputsAreGivenAName) {
  std::vector<char> model_data;
  {
    TensorTf a({.type = Type::kI32, .shape = {2, 2}});
    TensorTf b({.type = Type::kI32, .shape = {2, 2}});
    TensorTf c = Abs(a);
    TensorTf d = Abs(b);
    ModelFactory model_builder;
    ASSERT_THAT(model_builder.AddSubgraph({c, d}), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data,
                                    model_builder.CreateFlatbuffer());

    EXPECT_THAT((std::vector{a.GetName(), b.GetName()}),
                UnorderedElementsAre(StrEq("unnamed_input_0"),
                                     StrEq("unnamed_input_1")));
    EXPECT_THAT((std::vector{c.GetName(), d.GetName()}),
                UnorderedElementsAre(StrEq("unnamed_output_0"),
                                     StrEq("unnamed_output_1")));
  }
  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());

  auto GetInputName = [&](int idx) {
    return model->GetModel()
        ->subgraphs()
        ->Get(0)
        ->tensors()
        ->Get(model->GetModel()->subgraphs()->Get(0)->inputs()->Get(idx))
        ->name()
        ->str();
  };

  auto GetOutputName = [&](int idx) {
    return model->GetModel()
        ->subgraphs()
        ->Get(0)
        ->tensors()
        ->Get(model->GetModel()->subgraphs()->Get(0)->outputs()->Get(idx))
        ->name()
        ->str();
  };

  ASSERT_THAT(GetInputName(0), StrEq("unnamed_input_0"));
  ASSERT_THAT(GetInputName(1), StrEq("unnamed_input_1"));
  ASSERT_THAT(GetOutputName(0), StrEq("unnamed_output_0"));
  ASSERT_THAT(GetOutputName(1), StrEq("unnamed_output_1"));
}

TEST(SerializationTest, RetainsScopesAcrossIndependentSignatures) {
  std::weak_ptr<graph::Scope> first_scope;
  std::vector<char> model_data;
  {
    ModelFactory factory;
    {
      TensorTf input(
          {.name = "first_input", .type = Type::kFP32, .shape = {4}});
      graph::ScopeGuard scope("layer", "first_layer");
      first_scope = scope.scope();
      scope.Bind("input", input);
      TensorTf intermediate = Abs(input);
      scope.Bind("intermediate", intermediate);
      TensorTf output = Neg(intermediate).SetName("first_output");
      ASSERT_THAT(factory.AddSignature({output}, "first"), IsOk());
    }
    // No graph roots remain. Raw scope pointers used to dangle here, before
    // Build() walked all previously registered scopes for the next signature.
    ASSERT_FALSE(first_scope.expired());
    {
      TensorTf input(
          {.name = "second_input", .type = Type::kFP32, .shape = {4}});
      graph::ScopeGuard scope("layer", "second_layer");
      scope.Bind("input", input);
      TensorTf intermediate = Abs(input);
      scope.Bind("intermediate", intermediate);
      TensorTf output = Neg(intermediate).SetName("second_output");
      ASSERT_THAT(factory.AddSignature({output}, "second"), IsOk());
    }
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data, factory.CreateFlatbuffer());
  }
  EXPECT_TRUE(first_scope.expired());
  const tflite::Model* model = tflite::GetModel(model_data.data());
  ASSERT_EQ(model->subgraphs()->size(), 2);
  for (int i = 0; i < 2; ++i) {
    const std::string expected =
        i == 0 ? "first_layer/intermediate" : "second_layer/intermediate";
    bool found = false;
    for (const auto* tensor : *model->subgraphs()->Get(i)->tensors()) {
      found |= tensor->name()->str() == expected;
    }
    EXPECT_TRUE(found) << expected;
  }
}

TEST(SerializationTest, ScopedGraphPersistsHierarchicalTensorNamesAndMetadata) {
  std::vector<char> model_data;
  {
    TensorTf x({.name = "x", .type = Type::kFP32, .shape = {2, 4}});
    TensorTf w({.name = "w",
                .type = Type::kFP32,
                .shape = {4, 4},
                .buffer = std::vector<float>(16, 0.25f)});
    TensorTf out;
    {
      graph::ScopeGuard layer_scope("transformer_layer", "layer_0");
      layer_scope.Attr("layer_idx", 0).Bind("input", x);
      {
        graph::ScopeGuard swish_scope("swish");
        swish_scope.Bind("input", x);
        TensorTf sig = Logistic(x);
        TensorTf swish_out = Mul(x, sig);
        swish_scope.Bind("output", swish_out);
        out = FullyConnected(swish_out, w).SetName("out");
      }
      layer_scope.Bind("output", out);
    }

    ModelFactory model_builder;
    ASSERT_THAT(model_builder.AddSubgraph({out}), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(model_data,
                                    model_builder.CreateFlatbuffer());
  }

  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_NE(model_fb->metadata(), nullptr);
  bool found_scopes_meta = false;
  for (int i = 0; i < model_fb->metadata()->size(); ++i) {
    const tflite::Metadata* m = model_fb->metadata()->Get(i);
    if (m && m->name() &&
        m->name()->string_view() == kLiteRtGraphScopesMetadataKey) {
      found_scopes_meta = true;
      break;
    }
  }
  EXPECT_TRUE(found_scopes_meta);

  const tflite::SubGraph* sg = model_fb->subgraphs()->Get(0);
  std::vector<std::string> tensor_names;
  for (int i = 0; i < sg->tensors()->size(); ++i) {
    const tflite::Tensor* t = sg->tensors()->Get(i);
    if (t && t->name()) {
      tensor_names.push_back(t->name()->str());
    }
  }
  EXPECT_THAT(tensor_names, Contains(StrEq("layer_0/swish/Logistic_0:0")));
  EXPECT_THAT(tensor_names, Contains(StrEq("layer_0/swish/output")));
}

TEST(SerializationTest, CanSerializeAdd) {
  const std::string model_path = testing::TempDir() + "/add.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Add(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());
  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  const auto* add_options = reinterpret_cast<const TfLiteAddParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(add_options, nullptr);
  EXPECT_EQ(add_options->activation, kTfLiteActNone);
}

TEST(SerializationTest, CanSerializeSoftmax) {
  const std::string model_path = testing::TempDir() + "/softmax.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Softmax(a, 2.0f);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  const auto* softmax_options = reinterpret_cast<const TfLiteSoftmaxParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(softmax_options, nullptr);
  EXPECT_EQ(softmax_options->beta, 2.0f);
}

TEST(SerializationTest, CanSerializeLogSoftmax) {
  const std::string model_path = testing::TempDir() + "/log_softmax.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = LogSoftmax(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_LOG_SOFTMAX);
}

TEST(SerializationTest, CanSerializeRelu) {
  const std::string model_path = testing::TempDir() + "/relu.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Relu(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_RELU);
}

TEST(SerializationTest, CanSerializeRelu6) {
  const std::string model_path = testing::TempDir() + "/relu6.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Relu6(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_RELU6);
}

TEST(SerializationTest, CanSerializeLeakyRelu) {
  const std::string model_path = testing::TempDir() + "/leaky_relu.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = LeakyRelu(a, 0.2f);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_LEAKY_RELU);
  const auto* leaky_relu_options =
      reinterpret_cast<const TfLiteLeakyReluParams*>(
          node_and_reg->first.builtin_data);
  ASSERT_NE(leaky_relu_options, nullptr);
  EXPECT_EQ(leaky_relu_options->alpha, 0.2f);
}

TEST(SerializationTest, CanSerializeElu) {
  const std::string model_path = testing::TempDir() + "/elu.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Elu(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_ELU);
}

TEST(SerializationTest, CanSerializeHardSwish) {
  const std::string model_path = testing::TempDir() + "/hardswish.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = HardSwish(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_HARD_SWISH);
}

TEST(SerializationTest, CanSerializePRelu) {
  const std::string model_path = testing::TempDir() + "/prelu.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf alpha({.type = Type::kFP32, .shape = {5}});
  TensorTf c = PRelu(a, alpha);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_PRELU);
}

TEST(SerializationTest, CanSerializeL2Normalization) {
  const std::string model_path =
      testing::TempDir() + "/l2_normalization.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = L2Normalization(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_L2_NORMALIZATION);
}

TEST(SerializationTest, CanSerializeFullyConnected) {
  const std::string model_path = testing::TempDir() + "/fully_connected.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf c({.type = Type::kFP32, .shape = {1}});
  TensorTf d =
      FullyConnected(a, b, c, litert::tensor::FusedActivation::kActNone, true);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  const auto* fc_options = reinterpret_cast<const TfLiteFullyConnectedParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(fc_options->activation, kActNone);
  EXPECT_EQ(fc_options->keep_num_dims, true);
  EXPECT_EQ(fc_options->weights_format,
            kTfLiteFullyConnectedWeightsFormatDefault);
  EXPECT_EQ(fc_options->asymmetric_quantize_inputs, false);
  EXPECT_EQ(fc_options->quantized_bias_type, kTfLiteFloat32);
}

TEST(SerializationTest, CanSerializeFullyConnectedWithoutBias) {
  const std::string model_path =
      testing::TempDir() + "/fully_connected_no_bias.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf d =
      FullyConnected(a, b, litert::tensor::FusedActivation::kActRelu, true);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  const auto* fc_options = reinterpret_cast<const TfLiteFullyConnectedParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(fc_options->activation, kTfLiteActRelu);
  EXPECT_EQ(fc_options->keep_num_dims, true);
  EXPECT_EQ(fc_options->weights_format,
            kTfLiteFullyConnectedWeightsFormatDefault);
  EXPECT_EQ(fc_options->asymmetric_quantize_inputs, false);
  EXPECT_EQ(fc_options->quantized_bias_type, kTfLiteFloat32);
}

TEST(SerializationTest, CanSerializeConv2D) {
  const std::string model_path = testing::TempDir() + "/conv2d.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5, 5, 1}});
  TensorTf b({.type = Type::kFP32, .shape = {1, 3, 3, 1}});
  TensorTf c({.type = Type::kFP32, .shape = {1}});
  TensorTf d = Conv2D(a, b, c, 2, 2, kPaddingSame, 1, 1,
                      litert::tensor::FusedActivation::kActRelu);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  const auto* conv_options = reinterpret_cast<const TfLiteConvParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(conv_options->activation, kTfLiteActRelu);
  EXPECT_EQ(conv_options->padding, kTfLitePaddingSame);
  EXPECT_EQ(conv_options->stride_height, 2);
  EXPECT_EQ(conv_options->stride_width, 2);
  EXPECT_EQ(conv_options->dilation_height_factor, 1);
  EXPECT_EQ(conv_options->dilation_width_factor, 1);
}

TEST(SerializationTest, CanSerializeDepthwiseConv2D) {
  const std::string model_path =
      testing::TempDir() + "/depthwise_conv2d.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5, 5, 1}});
  TensorTf b({.type = Type::kFP32, .shape = {1, 3, 3, 1}});
  TensorTf c({.type = Type::kFP32, .shape = {1}});
  TensorTf d = DepthwiseConv2D(a, b, c, 2, 2, kPaddingSame, 1, 1, 1,
                               litert::tensor::FusedActivation::kActRelu);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  const auto* conv_options = reinterpret_cast<const TfLiteDepthwiseConvParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(conv_options->activation, kTfLiteActRelu);
  EXPECT_EQ(conv_options->padding, kTfLitePaddingSame);
  EXPECT_EQ(conv_options->stride_height, 2);
  EXPECT_EQ(conv_options->stride_width, 2);
  EXPECT_EQ(conv_options->dilation_height_factor, 1);
  EXPECT_EQ(conv_options->dilation_width_factor, 1);
  EXPECT_EQ(conv_options->depth_multiplier, 1);
}

TEST(SerializationTest, CanSerializePad) {
  const std::string model_path = testing::TempDir() + "/pad.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5, 5, 1}});
  const std::vector<int32_t> b_data = {1, 1, 1, 1, 0, 0, 0, 0};
  TensorTf b({.type = Type::kI32, .shape = {4, 2}, .buffer = b_data});
  TensorTf d = Pad(a, b);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_PAD);
}

TEST(SerializationTest, CanSerializePadV2) {
  const std::string model_path = testing::TempDir() + "/pad_v2.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5, 5, 1}});
  TensorTf b(
      {.type = Type::kI32,
       .shape = {4, 2},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({1, 1, 1, 1, 0, 0, 0, 0})});
  TensorTf c({.type = Type::kFP32, .shape = {}});
  TensorTf d = PadV2(a, b, c);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_PADV2);
}

TEST(SerializationTest, CanSerializeBatchMatMul) {
  const std::string model_path = testing::TempDir() + "/batch_mat_mul.tflite";
  TensorTf x({.type = Type::kFP32, .shape = {2, 3, 4}});
  TensorTf y({.type = Type::kFP32, .shape = {2, 3, 5}});
  TensorTf z = BatchMatMul(x, y, true, false);
  ASSERT_THAT(Save({z}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  const auto* bmm_options = reinterpret_cast<const TfLiteBatchMatMulParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(bmm_options->adj_x, true);
  EXPECT_EQ(bmm_options->adj_y, false);
}

TEST(SerializationTest, CanSerializeConcatenation) {
  const std::string model_path = testing::TempDir() + "/concatenation.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf c =
      Concatenation({a, b}, 0, litert::tensor::FusedActivation::kActNone);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  const auto* concatenation_options =
      reinterpret_cast<const TfLiteConcatenationParams*>(
          node_and_reg->first.builtin_data);
  ASSERT_NE(concatenation_options, nullptr);
  EXPECT_EQ(concatenation_options->axis, 0);
  EXPECT_EQ(concatenation_options->activation, kTfLiteActNone);
}

TEST(SerializationTest, CanSerializePack) {
  const std::string model_path = testing::TempDir() + "/pack.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {1, 5}});
  TensorTf c = Pack({a, b}, 0);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_PACK);
  const auto* pack_options = reinterpret_cast<const TfLitePackParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(pack_options, nullptr);
  EXPECT_EQ(pack_options->values_count, 2);
  EXPECT_EQ(pack_options->axis, 0);
}

TEST(SerializationTest, CanSerializeUnpack) {
  const std::string model_path = testing::TempDir() + "/unpack.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  std::vector<TensorTf> c = Unpack(a, 2, 0);
  ASSERT_THAT(Save(c, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_UNPACK);
  const auto* unpack_options = reinterpret_cast<const TfLiteUnpackParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(unpack_options, nullptr);
  EXPECT_EQ(unpack_options->num, 2);
  EXPECT_EQ(unpack_options->axis, 0);
}

TEST(SerializationTest, CanSerializeSplit) {
  const std::string model_path = testing::TempDir() + "/split.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 4}});
  std::vector<TensorTf> c = Split(a, 1, 2);
  ASSERT_THAT(Save(c, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_SPLIT);
  const auto* split_options = reinterpret_cast<const TfLiteSplitParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(split_options, nullptr);
  EXPECT_EQ(split_options->num_splits, 2);
}

TEST(SerializationTest, CanSerializeTranspose) {
  const std::string model_path = testing::TempDir() + "/transpose.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {5, 5}});
  TensorTf b({.type = Type::kI32, .shape = {5}});
  TensorTf d = Transpose(a, b);
  ASSERT_THAT(Save({d}, model_path), IsOk());
}

TEST(SerializationTest, CanSerializeTransposeWithVector) {
  const std::string model_path =
      testing::TempDir() + "/transpose_with_vector.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {5, 5}});
  TensorTf d = Transpose(a, {1, 0});
  ASSERT_THAT(Save({d}, model_path), IsOk());
}

TEST(SerializationTest, RunAddHasCorrectResults) {
  TensorTf a({.type = Type::kFP32,
              .shape = {2, 2},
              .buffer = std::vector<float>({1, 2, 3, 4})});
  TensorTf b({.type = Type::kFP32,
              .shape = {2, 2},
              .buffer = std::vector<float>({5, 6, 7, 8})});
  TensorTf c = Add(a, b);
  ASSERT_THAT(tensor::Run({c}), IsOk());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & buffer, c.GetBuffer());
  EXPECT_THAT(buffer.Lock().As<const float>(), ElementsAre(6, 8, 10, 12));
}

TEST(SerializationTest, CanSerializeGelu) {
  const std::string model_path = testing::TempDir() + "/gelu.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Gelu(a, true);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  const auto* gelu_options = reinterpret_cast<const TfLiteGeluParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(gelu_options, nullptr);
  EXPECT_EQ(gelu_options->approximate, true);
}

TEST(SerializationTest, CanSerializeTanh) {
  const std::string model_path = testing::TempDir() + "/tanh.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Tanh(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_TANH);
}

TEST(SerializationTest, CanSerializeSin) {
  const std::string model_path = testing::TempDir() + "/sin.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Sin(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_SIN);
}

TEST(SerializationTest, CanSerializeCos) {
  const std::string model_path = testing::TempDir() + "/cos.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Cos(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_COS);
}

TEST(SerializationTest, CanSerializeLogicalAnd) {
  const std::string model_path = testing::TempDir() + "/logical_and.tflite";
  TensorTf a({.type = Type::kBOOL, .shape = {2, 5}});
  TensorTf b({.type = Type::kBOOL, .shape = {2, 5}});
  TensorTf c = LogicalAnd(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_LOGICAL_AND);
}

TEST(SerializationTest, CanSerializeLogicalOr) {
  const std::string model_path = testing::TempDir() + "/logical_or.tflite";
  TensorTf a({.type = Type::kBOOL, .shape = {2, 5}});
  TensorTf b({.type = Type::kBOOL, .shape = {2, 5}});
  TensorTf c = LogicalOr(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_LOGICAL_OR);
}

TEST(SerializationTest, CanSerializeLogicalNot) {
  const std::string model_path = testing::TempDir() + "/logical_not.tflite";
  TensorTf a({.type = Type::kBOOL, .shape = {2, 5}});
  TensorTf c = LogicalNot(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_LOGICAL_NOT);
}

TEST(SerializationTest, CanSerializeBitwiseXor) {
  const std::string model_path = testing::TempDir() + "/bitwise_xor.tflite";
  TensorTf a({.type = Type::kI32, .shape = {2, 5}});
  TensorTf b({.type = Type::kI32, .shape = {2, 5}});
  TensorTf c = BitwiseXor(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_BITWISE_XOR);
}

TEST(SerializationTest, CanSerializeRightShift) {
  const std::string model_path = testing::TempDir() + "/right_shift.tflite";
  TensorTf a({.type = Type::kI32, .shape = {2, 5}});
  TensorTf b({.type = Type::kI32, .shape = {2, 5}});
  TensorTf c = RightShift(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_RIGHT_SHIFT);
}

TEST(SerializationTest, CanSerializeFloorDiv) {
  const std::string model_path = testing::TempDir() + "/floor_div.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = FloorDiv(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_FLOOR_DIV);
}

TEST(SerializationTest, CanSerializeFloorMod) {
  const std::string model_path = testing::TempDir() + "/floor_mod.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = FloorMod(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_FLOOR_MOD);
}

TEST(SerializationTest, CanSerializeMinimum) {
  const std::string model_path = testing::TempDir() + "/minimum.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Minimum(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_MINIMUM);
}

TEST(SerializationTest, CanSerializeMaximum) {
  const std::string model_path = testing::TempDir() + "/maximum.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Maximum(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_MAXIMUM);
}

TEST(SerializationTest, CanSerializeLess) {
  const std::string model_path = testing::TempDir() + "/less.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Less(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_LESS);
}

TEST(SerializationTest, CanSerializeLessEqual) {
  const std::string model_path = testing::TempDir() + "/less_equal.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = LessEqual(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_LESS_EQUAL);
}

TEST(SerializationTest, CanSerializeGreater) {
  const std::string model_path = testing::TempDir() + "/greater.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Greater(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_GREATER);
}

TEST(SerializationTest, CanSerializeGreaterEqual) {
  const std::string model_path = testing::TempDir() + "/greater_equal.tflite";
  const std::vector<int32_t> a_data = {1, 2, 3, 4};
  const std::vector<int32_t> b_data = {8, 7, 6, 5};
  TensorTf a({.type = Type::kI32, .shape = {2, 2}, .buffer = a_data});
  TensorTf b({.type = Type::kI32, .shape = {2, 2}, .buffer = b_data});
  TensorTf c = GreaterEqual(a, b);
  c.SetName("c");
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_GREATER_EQUAL);
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TfLiteTensor & c,
                                    GetOutputTensor("c", *interpreter));
    EXPECT_EQ(c.type, kTfLiteBool);
    EXPECT_THAT(c.dims, TfLiteArrayIs({2, 2}));
    absl::Span<const uint8_t> output_data(
        reinterpret_cast<uint8_t*>(c.data.data), 4);
    EXPECT_THAT(output_data, ElementsAre(0, 0, 0, 0));
  }
}

TEST(SerializationTest, CanSerializeSlice) {
  const std::string model_path = testing::TempDir() + "/slice.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {4, 4}});
  TensorTf b = Slice(a, {1, 1}, {2, 2});
  ASSERT_THAT(Save({b}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_SLICE);
}

TEST(SerializationTest, CanSerializeSelect) {
  const std::string model_path = testing::TempDir() + "/select.tflite";
  TensorTf condition({.type = Type::kBOOL, .shape = {2, 5}});
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Select(condition, a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_SELECT);
}

TEST(SerializationTest, CanSerializeSelectV2) {
  const std::string model_path = testing::TempDir() + "/select_v2.tflite";
  TensorTf condition({.type = Type::kBOOL, .shape = {2, 5}});
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = SelectV2(condition, a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_SELECT_V2);
}

TEST(SerializationTest, CanSerializeCast) {
  const std::string model_path = testing::TempDir() + "/cast.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b = Cast(a, Type::kI32);
  ASSERT_THAT(Save({b}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_CAST);
}

TEST(SerializationTest, ExpandsSharedZeroPointWithoutMutatingGraph) {
  const std::string path = testing::TempDir() + "/shared_zero_point.tflite";
  auto quantization = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({5}), 0);
  TensorTf input({.name = "input",
                  .type = Type::kI8,
                  .shape = {2, 2},
                  .quantization = quantization});
  TensorTf output = Dequantize(input);

  ASSERT_THAT(Save({output}, path), IsOk());
  EXPECT_EQ(quantization->zero_points, ZeroPoints::Int({5}));

  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromFile(path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  const std::vector<int8_t> codes{7, 9, 13, 17};
  absl::c_copy(codes, interpreter->typed_input_tensor<int8_t>(0));
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

  EXPECT_THAT(absl::MakeSpan(interpreter->typed_output_tensor<float>(0), 4),
              ElementsAre(1.0f, 2.0f, 2.0f, 3.0f));
}

TEST(SerializationTest, ExplicitQuantizeRoundTripUsesScalesAndZeroPoints) {
  const std::string path = testing::TempDir() + "/quantize_round_trip.tflite";
  TensorTf input({.name = "input", .type = Type::kFP32, .shape = {4}});
  TensorTf codes = Quantize(input, Type::kI8, {0.5f}, {3});
  TensorTf output = Dequantize(codes);
  ASSERT_THAT(Save({output}, path), IsOk());
  auto model = tflite::FlatBufferModel::BuildFromFile(path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  const std::vector<float> values{-1.0f, 0.0f, 0.5f, 2.5f};
  absl::c_copy(values, interpreter->typed_input_tensor<float>(0));
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
  EXPECT_THAT(
      absl::MakeConstSpan(interpreter->typed_output_tensor<float>(0), 4),
      ElementsAre(-1.0f, 0.0f, 0.5f, 2.5f));
  ASSERT_EQ(interpreter->nodes_size(), 2);
  EXPECT_EQ(interpreter->node_and_registration(0)->second.builtin_code,
            tflite::BuiltinOperator_QUANTIZE);
  EXPECT_EQ(interpreter->node_and_registration(1)->second.builtin_code,
            tflite::BuiltinOperator_DEQUANTIZE);
  const int codes_index =
      interpreter->node_and_registration(0)->first.outputs->data[0];
  EXPECT_THAT(
      absl::MakeConstSpan(interpreter->typed_tensor<int8_t>(codes_index),
                          values.size()),
      ElementsAre(1, 3, 4, 8));
}

TEST(SerializationTest, CastWithQuantizationMetadataRemainsNumeric) {
  const std::string path = testing::TempDir() + "/numeric_cast.tflite";
  TensorTf input({.name = "input", .type = Type::kFP32, .shape = {4}});
  TensorTf codes = Cast(input, Type::kI8);
  codes.SetQuantization(std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.5f}, std::vector<int64_t>{3}));
  TensorTf output = Cast(codes, Type::kFP32);
  ASSERT_THAT(Save({output}, path), IsOk());
  auto model = tflite::FlatBufferModel::BuildFromFile(path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  const std::vector<float> values{-1.0f, 0.0f, 0.5f, 2.5f};
  absl::c_copy(values, interpreter->typed_input_tensor<float>(0));
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
  EXPECT_THAT(
      absl::MakeConstSpan(interpreter->typed_output_tensor<float>(0), 4),
      ElementsAre(-1.0f, 0.0f, 0.0f, 2.0f));
  ASSERT_EQ(interpreter->nodes_size(), 2);
  EXPECT_EQ(interpreter->node_and_registration(0)->second.builtin_code,
            tflite::BuiltinOperator_CAST);
  EXPECT_EQ(interpreter->node_and_registration(1)->second.builtin_code,
            tflite::BuiltinOperator_CAST);
}

TEST(SerializationTest, PreservesExplicitPerChannelZeroPoints) {
  const std::string path =
      testing::TempDir() + "/explicit_per_channel_quantization.tflite";
  auto quantization = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.5f, 0.25f}, std::vector<int64_t>{3, -2}, 0);
  TensorTf input({.name = "input",
                  .type = Type::kI8,
                  .shape = {2, 2},
                  .quantization = quantization});
  TensorTf output = Dequantize(input);
  ASSERT_THAT(Save({output}, path), IsOk());
  EXPECT_EQ(quantization->zero_points, ZeroPoints::Int({3, -2}));
  auto model = tflite::FlatBufferModel::BuildFromFile(path.c_str());
  ASSERT_NE(model, nullptr);
  const auto* subgraph = model->GetModel()->subgraphs()->Get(0);
  const auto* serialized_quantization =
      subgraph->tensors()->Get(subgraph->inputs()->Get(0))->quantization();
  ASSERT_NE(serialized_quantization, nullptr);
  ASSERT_NE(serialized_quantization->scale(), nullptr);
  ASSERT_NE(serialized_quantization->zero_point(), nullptr);
  EXPECT_THAT(*serialized_quantization->scale(), ElementsAre(0.5f, 0.25f));
  EXPECT_THAT(*serialized_quantization->zero_point(), ElementsAre(3, -2));
  EXPECT_EQ(serialized_quantization->quantized_dimension(), 0);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  const std::vector<int8_t> codes{2, 4, 8, 12};
  absl::c_copy(codes, interpreter->typed_input_tensor<int8_t>(0));
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
  EXPECT_THAT(
      absl::MakeConstSpan(interpreter->typed_output_tensor<float>(0), 4),
      ElementsAre(-0.5f, 0.5f, 2.5f, 3.5f));
}

TEST(SerializationTest, CanSerializeReshape) {
  const std::string model_path = testing::TempDir() + "/reshape.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5, 1}});
  TensorTf b = Reshape(a, {5});
  ASSERT_THAT(Save({b}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  const auto* reshape_options = reinterpret_cast<const TfLiteReshapeParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(reshape_options, nullptr);
  EXPECT_THAT(
      absl::MakeSpan(reshape_options->shape, reshape_options->num_dimensions),
      ElementsAre(5));

  const tflite::Model* flatbuffer_model = model->GetModel();
  ASSERT_NE(flatbuffer_model, nullptr);
  const tflite::Operator* reshape_op =
      flatbuffer_model->subgraphs()->Get(0)->operators()->Get(0);
  ASSERT_EQ(reshape_op->inputs()->size(), 2);
  const tflite::Tensor* shape_tensor =
      flatbuffer_model->subgraphs()->Get(0)->tensors()->Get(
          reshape_op->inputs()->Get(1));
  const tflite::Buffer* shape_buffer =
      flatbuffer_model->buffers()->Get(shape_tensor->buffer());
  ASSERT_NE(shape_buffer->data(), nullptr);
  ASSERT_EQ(shape_buffer->data()->size(), sizeof(int32_t));
  int32_t serialized_shape = 0;
  std::memcpy(&serialized_shape, shape_buffer->data()->data(), sizeof(int32_t));
  EXPECT_EQ(serialized_shape, 5);
}

TEST(SerializationTest, InferredReshapeSurvivesSerializationAndResize) {
  const std::string path = testing::TempDir() + "/inferred_reshape.tflite";
  TensorTf input({.name = "input", .type = Type::kFP32, .shape = {1, 3, 4}});
  TensorTf output = Reshape(input, {1, kInferredDim, 2});
  ASSERT_THAT(Save({output}, path), IsOk());
  EXPECT_THAT(output.GetShape(), ElementsAre(1, 6, 2));
  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromFile(path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  for (int rows : {3, 1, 7, 2, 0, 5}) {
    ASSERT_EQ(
        interpreter->ResizeInputTensor(interpreter->inputs()[0], {1, rows, 4}),
        kTfLiteOk);
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
    const std::pair<TfLiteNode, TfLiteRegistration>* reshape =
        interpreter->node_and_registration(0);
    const auto* options = reinterpret_cast<const TfLiteReshapeParams*>(
        reshape->first.builtin_data);
    EXPECT_EQ(options->shape[1], -1);
    const TfLiteTensor* shape =
        interpreter->tensor(reshape->first.inputs->data[1]);
    EXPECT_EQ(shape->data.i32[1], -1);
    for (int i = 0; i < rows * 4; ++i) {
      interpreter->typed_input_tensor<float>(0)[i] =
          static_cast<float>(i + rows);
    }
    ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
    const TfLiteTensor* result = interpreter->output_tensor(0);
    EXPECT_EQ(result->dims->data[1], rows * 2);
    for (int i = 0; i < rows * 4; ++i) {
      EXPECT_EQ(result->data.f[i], static_cast<float>(i + rows));
    }
  }
}

TEST(SerializationTest, CanSerializeExpandDims) {
  const std::string model_path = testing::TempDir() + "/expand_dims.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 5, 1}});
  TensorTf b = ExpandDims(a, 0);
  ASSERT_THAT(Save({b}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_EXPAND_DIMS);
}

TEST(SerializationTest, CanSerializeLogistic) {
  const std::string model_path = testing::TempDir() + "/logistic.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Logistic(a);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_LOGISTIC);
}

TEST(SerializationTest, CanSerializeDynamicUpdateSlice) {
  const std::string model_path =
      testing::TempDir() + "/dynamic_update_slice.tflite";
  TensorTf operand({.type = Type::kFP32, .shape = {10, 10}});
  TensorTf update({.type = Type::kFP32, .shape = {2, 2}});
  TensorTf start_indices({.type = Type::kI32, .shape = {2}});
  TensorTf result = DynamicUpdateSlice(operand, update, start_indices);
  ASSERT_THAT(Save({result}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_DYNAMIC_UPDATE_SLICE);
}

TEST(SerializationTest, CanSerializeDynamicUpdateSliceWithVector) {
  const std::string model_path =
      testing::TempDir() + "/dynamic_update_slice_with_vector.tflite";
  TensorTf operand({.type = Type::kFP32, .shape = {10, 10}});
  TensorTf update({.type = Type::kFP32, .shape = {2, 2}});
  TensorTf result = DynamicUpdateSlice(operand, update, {0, 0});
  ASSERT_THAT(Save({result}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_DYNAMIC_UPDATE_SLICE);
}

TEST(SerializationTest, CanSerializeEmbeddingLookup) {
  const std::string model_path =
      testing::TempDir() + "/embedding_lookup.tflite";
  TensorTf value({.type = Type::kFP32, .shape = {10, 4}});
  TensorTf lookup({.type = Type::kI32, .shape = {2}});
  TensorTf result = EmbeddingLookup(lookup, value);
  ASSERT_THAT(Save({result}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_EMBEDDING_LOOKUP);
}

TEST(SerializationTest, CanSerializeEmbeddingLookupWithVector) {
  const std::string model_path =
      testing::TempDir() + "/embedding_lookup_with_vector.tflite";
  TensorTf value({.type = Type::kFP32, .shape = {10, 4}});
  TensorTf result = EmbeddingLookup({1, 2}, value);
  ASSERT_THAT(Save({result}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_EMBEDDING_LOOKUP);
}

TEST(SerializationTest, CanSerializeCustom) {
  const std::string model_path = testing::TempDir() + "/custom.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  std::vector<TensorTf> outputs =
      Custom({a}, "MyCustomOp", {1, 2, 3}, {{2, 5}}, {Type::kFP32});
  ASSERT_THAT(Save(outputs, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteUnresolvedOps);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_CUSTOM);
  ASSERT_THAT(node_and_reg->second.custom_name, StrEq("MyCustomOp"));
  const auto* custom_options = node_and_reg->first.custom_initial_data;
  const size_t custom_size = node_and_reg->first.custom_initial_data_size;
  EXPECT_THAT(absl::MakeSpan((const uint8_t*)custom_options, custom_size),
              ElementsAre(1, 2, 3));
}

TEST(SerializationTest, CanSerializeMultipleDistinctCustomOps) {
  const std::string model_path =
      testing::TempDir() + "/multi_custom_ops.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  std::vector<TensorTf> mid =
      Custom({a}, "FirstCustomOp", {1, 2}, {{2, 5}}, {Type::kFP32});
  std::vector<TensorTf> mid2 =
      Custom({mid[0]}, "SecondCustomOp", {3, 4, 5}, {{2, 5}}, {Type::kFP32});
  std::vector<TensorTf> out =
      Custom({mid2[0]}, "FirstCustomOp", {6, 7}, {{2, 5}}, {Type::kFP32});
  ASSERT_THAT(Save(out, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  ASSERT_NE(model->GetModel(), nullptr);
  ASSERT_NE(model->GetModel()->operator_codes(), nullptr);
  EXPECT_EQ(model->GetModel()->operator_codes()->size(), 2);

  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteUnresolvedOps);

  ASSERT_EQ(interpreter->nodes_size(), 3);
  const auto* first = interpreter->node_and_registration(0);
  const auto* second = interpreter->node_and_registration(1);
  const auto* third = interpreter->node_and_registration(2);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(third, nullptr);
  EXPECT_EQ(first->second.builtin_code, tflite::BuiltinOperator_CUSTOM);
  EXPECT_THAT(first->second.custom_name, StrEq("FirstCustomOp"));
  EXPECT_THAT(absl::MakeSpan((const uint8_t*)first->first.custom_initial_data,
                             first->first.custom_initial_data_size),
              ElementsAre(1, 2));
  EXPECT_EQ(second->second.builtin_code, tflite::BuiltinOperator_CUSTOM);
  EXPECT_THAT(second->second.custom_name, StrEq("SecondCustomOp"));
  EXPECT_THAT(absl::MakeSpan((const uint8_t*)second->first.custom_initial_data,
                             second->first.custom_initial_data_size),
              ElementsAre(3, 4, 5));
  EXPECT_EQ(third->second.builtin_code, tflite::BuiltinOperator_CUSTOM);
  EXPECT_THAT(third->second.custom_name, StrEq("FirstCustomOp"));
  EXPECT_THAT(absl::MakeSpan((const uint8_t*)third->first.custom_initial_data,
                             third->first.custom_initial_data_size),
              ElementsAre(6, 7));
}

TEST(SerializationTest, CanSerializeTile) {
  const std::string model_path = testing::TempDir() + "/tile.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf multiples({.type = Type::kI32, .shape = {2}});
  TensorTf b = Tile(a, multiples);
  ASSERT_THAT(Save({b}, model_path), IsOk());
}

TEST(SerializationTest, CanSerializeTileWithVector) {
  const std::string model_path =
      testing::TempDir() + "/tile_with_vector.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf b = Tile(a, {2, 1});
  ASSERT_THAT(Save({b}, model_path), IsOk());
}

TEST(SerializationTest, CanSerializeSum) {
  const std::string model_path = testing::TempDir() + "/sum_op.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf b(
      {.type = Type::kI32, .shape = {1}, .buffer = std::vector<int32_t>({1})});
  TensorTf c = Sum(a, b, true);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  const auto* gelu_options = reinterpret_cast<const TfLiteReducerParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(gelu_options, nullptr);
  EXPECT_EQ(gelu_options->keep_dims, true);
}

TEST(SerializationTest, CanSerializeReduceMax) {
  const std::string model_path = testing::TempDir() + "/reduce_max.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf b(
      {.type = Type::kI32, .shape = {1}, .buffer = std::vector<int32_t>({1})});
  TensorTf c = ReduceMax(a, b, true);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_REDUCE_MAX);
  const auto* reducer_options = reinterpret_cast<const TfLiteReducerParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(reducer_options, nullptr);
  EXPECT_EQ(reducer_options->keep_dims, true);
}

TEST(SerializationTest, CanSerializeReduceMaxWithoutKeepDims) {
  const std::string model_path =
      testing::TempDir() + "/reduce_max_no_keep_dims.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf b(
      {.type = Type::kI32, .shape = {1}, .buffer = std::vector<int32_t>({1})});
  TensorTf c = ReduceMax(a, b, false);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_REDUCE_MAX);
  const auto* reducer_options = reinterpret_cast<const TfLiteReducerParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(reducer_options, nullptr);
  EXPECT_EQ(reducer_options->keep_dims, false);
}

TEST(SerializationTest, CanSerializeMean) {
  const std::string model_path = testing::TempDir() + "/mean_op.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf b(
      {.type = Type::kI32, .shape = {1}, .buffer = std::vector<int32_t>({1})});
  TensorTf c = Mean(a, b, true);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_MEAN);
  const auto* reducer_options = reinterpret_cast<const TfLiteReducerParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(reducer_options, nullptr);
  EXPECT_EQ(reducer_options->keep_dims, true);
}

TEST(SerializationTest, CanSerializeMeanWithoutKeepDims) {
  const std::string model_path =
      testing::TempDir() + "/mean_op_no_keep_dims.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf b(
      {.type = Type::kI32, .shape = {1}, .buffer = std::vector<int32_t>({1})});
  TensorTf c = Mean(a, b, false);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_MEAN);
  const auto* reducer_options = reinterpret_cast<const TfLiteReducerParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(reducer_options, nullptr);
  EXPECT_EQ(reducer_options->keep_dims, false);
}

TEST(SerializationTest, CanSerializeTopK) {
  const std::string model_path = testing::TempDir() + "/topk.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  std::vector<TensorTf> c = TopK(a, 2);
  ASSERT_THAT(Save(c, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_TOPK_V2);
}

TEST(SerializationTest, CanSerializeTopKWithDifferentShapes) {
  const std::string model_path =
      testing::TempDir() + "/topk_different_shapes.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {3, 10}});
  std::vector<TensorTf> c = TopK(a, 5);
  ASSERT_THAT(Save(c, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_TOPK_V2);
}

TEST(SerializationTest, CanSerializeTopKWithSingleOutput) {
  const std::string model_path =
      testing::TempDir() + "/topk_different_shapes.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {3, 10}});
  std::vector<TensorTf> c = TopK(a, 5);
  ASSERT_THAT(Save({c[0]}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_TOPK_V2);
}

TEST(SerializationTest, CanSerializeQuantize) {
  const std::string model_path = testing::TempDir() + "/quantize.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Quantize(a, Type::kI8, {0.5}, {128});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const auto& c_info, GetInfo(c.GetRaw()));
  ASSERT_EQ(c_info.type, Type::kI8);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_QUANTIZE);
}

TEST(SerializationTest, CanSerializeDequantize) {
  const std::string model_path = testing::TempDir() + "/dequantize.tflite";
  TensorTf a({.type = Type::kI8, .shape = {2, 5}});
  TensorTf c = Dequantize(a);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const auto& c_info, GetInfo(c.GetRaw()));
  ASSERT_EQ(c_info.type, Type::kFP32);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_DEQUANTIZE);
}

TEST(SerializationTest, CanSerializeBlockwiseQuantization) {
  const std::string model_path = testing::TempDir() + "/blockwise_quant.tflite";
  std::vector<float> scales = {0.5f, 1.5f};
  std::vector<int64_t> zero_points = {12, 34};
  int block_size = 16;
  int quantized_dimension = 0;
  auto quantization = std::make_shared<BlockwiseQuantization>(
      scales, zero_points, block_size, quantized_dimension);

  std::vector<int8_t> buffer_data = {1, 2, 3, 4};
  TensorTf a({.name = "quantized_weights",
              .type = Type::kI8,
              .shape = {2, 2},
              .buffer = buffer_data,
              .quantization = quantization});

  ASSERT_THAT(Save({a}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_NE(model_fb, nullptr);
  ASSERT_EQ(model_fb->subgraphs()->size(), 1);
  const tflite::SubGraph* subgraph = model_fb->subgraphs()->Get(0);

  int weight_tensor_idx = -1;
  const tflite::Tensor* weight_tensor = nullptr;
  for (int i = 0; i < subgraph->tensors()->size(); ++i) {
    auto t = subgraph->tensors()->Get(i);
    if (t->name() && t->name()->str() == "quantized_weights") {
      weight_tensor_idx = i;
      weight_tensor = t;
      break;
    }
  }
  ASSERT_NE(weight_tensor, nullptr);

  const tflite::QuantizationParameters* q_params =
      weight_tensor->quantization();
  ASSERT_NE(q_params, nullptr);
  ASSERT_EQ(q_params->details_type(),
            tflite::QuantizationDetails_BlockwiseQuantization);
  const tflite::BlockwiseQuantization* bwq_fb =
      q_params->details_as_BlockwiseQuantization();
  ASSERT_NE(bwq_fb, nullptr);

  EXPECT_EQ(bwq_fb->block_size(), block_size);

  int scale_tensor_idx = bwq_fb->scales();
  int zero_point_tensor_idx = bwq_fb->zero_points();

  ASSERT_GE(scale_tensor_idx, 0);
  ASSERT_LT(scale_tensor_idx, subgraph->tensors()->size());
  const tflite::Tensor* scale_tensor =
      subgraph->tensors()->Get(scale_tensor_idx);
  EXPECT_EQ(scale_tensor->type(), tflite::TensorType_FLOAT16);

  ASSERT_GE(zero_point_tensor_idx, 0);
  ASSERT_LT(zero_point_tensor_idx, subgraph->tensors()->size());
  const tflite::Tensor* zp_tensor =
      subgraph->tensors()->Get(zero_point_tensor_idx);
  EXPECT_EQ(zp_tensor->type(), tflite::TensorType_INT64);

  // Now load interpreter to verify data.
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  const TfLiteTensor* weight_tensor_tflite =
      interpreter->tensor(weight_tensor_idx);
  ASSERT_NE(weight_tensor_tflite, nullptr);
  EXPECT_EQ(weight_tensor_tflite->quantization.type,
            kTfLiteBlockwiseQuantization);
  const auto* bwq_tflite = reinterpret_cast<const TfLiteBlockwiseQuantization*>(
      weight_tensor_tflite->quantization.params);
  ASSERT_NE(bwq_tflite, nullptr);
  EXPECT_EQ(bwq_tflite->scale, scale_tensor_idx);
  EXPECT_EQ(bwq_tflite->zero_point, zero_point_tensor_idx);
  EXPECT_EQ(bwq_tflite->blocksize, block_size);
  EXPECT_EQ(bwq_tflite->quantized_dimension, quantized_dimension);

  const TfLiteTensor* scale_tensor_tflite =
      interpreter->tensor(scale_tensor_idx);
  ASSERT_NE(scale_tensor_tflite, nullptr);
  EXPECT_EQ(scale_tensor_tflite->type, kTfLiteFloat16);
  const fp16_t* scale_data =
      reinterpret_cast<const fp16_t*>(scale_tensor_tflite->data.raw);
  EXPECT_FLOAT_EQ(static_cast<float>(scale_data[0]), 0.5f);
  EXPECT_FLOAT_EQ(static_cast<float>(scale_data[1]), 1.5f);

  const TfLiteTensor* zp_tensor_tflite =
      interpreter->tensor(zero_point_tensor_idx);
  ASSERT_NE(zp_tensor_tflite, nullptr);
  EXPECT_EQ(zp_tensor_tflite->type, kTfLiteInt64);
  const int64_t* zp_data =
      reinterpret_cast<const int64_t*>(zp_tensor_tflite->data.raw);
  EXPECT_EQ(zp_data[0], 12);
  EXPECT_EQ(zp_data[1], 34);
}

TEST(SerializationTest, CanSerializeBlockwiseQuantizationWithFloatZeroPoints) {
  const std::string model_path =
      testing::TempDir() + "/blockwise_quant_float_zero_points.tflite";
  const std::vector<float> scales = {0.5f, 1.5f};
  const std::vector<float> zero_points = {0.25f, -1.75f};
  auto quantization = std::make_shared<BlockwiseQuantization>(
      scales, ZeroPoints::Float(zero_points), /*block_size=*/16,
      /*quantized_dimension=*/0);
  TensorTf weights({.name = "quantized_weights",
                    .type = Type::kI8,
                    .shape = {2, 2},
                    .buffer = std::vector<int8_t>{1, 2, 3, 4},
                    .quantization = quantization});

  ASSERT_THAT(Save({weights}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_THAT(model_fb->subgraphs(), Pointee(SizeIs(1)));
  const tflite::SubGraph* subgraph = model_fb->subgraphs()->Get(0);
  ASSERT_THAT(subgraph->outputs(), Pointee(SizeIs(1)));
  const int weight_tensor_idx = subgraph->outputs()->Get(0);
  ASSERT_GE(weight_tensor_idx, 0);
  ASSERT_LT(weight_tensor_idx, subgraph->tensors()->size());
  const tflite::QuantizationParameters* q_params =
      subgraph->tensors()->Get(weight_tensor_idx)->quantization();
  ASSERT_NE(q_params, nullptr);
  const tflite::BlockwiseQuantization* bwq_fb =
      q_params->details_as_BlockwiseQuantization();
  ASSERT_NE(bwq_fb, nullptr);

  const int zero_point_tensor_idx = bwq_fb->zero_points();
  ASSERT_GE(zero_point_tensor_idx, 0);
  ASSERT_LT(zero_point_tensor_idx, subgraph->tensors()->size());
  const tflite::Tensor* zp_tensor =
      subgraph->tensors()->Get(zero_point_tensor_idx);
  ASSERT_EQ(zp_tensor->type(), tflite::TensorType_FLOAT32);
  ASSERT_THAT(zp_tensor->shape(), Pointee(SizeIs(1)));
  EXPECT_EQ(zp_tensor->shape()->Get(0), 2);
  ASSERT_NE(zp_tensor->name(), nullptr);
  EXPECT_EQ(zp_tensor->name()->str(), "quantized_weights_zero_points");

  ASSERT_GT(zp_tensor->buffer(), 0);
  ASSERT_LT(zp_tensor->buffer(), model_fb->buffers()->size());
  const tflite::Buffer* zp_buffer =
      model_fb->buffers()->Get(zp_tensor->buffer());
  ASSERT_EQ(zp_buffer->size(), zero_points.size() * sizeof(float));
  const auto* allocation = model->allocation();
  ASSERT_GT(zp_buffer->offset(), 1);
  ASSERT_LE(zp_buffer->offset(), allocation->bytes());
  ASSERT_LE(zp_buffer->size(), allocation->bytes() - zp_buffer->offset());
  const char* model_data = static_cast<const char*>(allocation->base());
  std::vector<float> serialized_zero_points(zero_points.size());
  std::memcpy(serialized_zero_points.data(), model_data + zp_buffer->offset(),
              zp_buffer->size());
  EXPECT_THAT(serialized_zero_points, ElementsAreArray(zero_points));

  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  const TfLiteTensor* weight_tensor_tflite =
      interpreter->tensor(weight_tensor_idx);
  ASSERT_NE(weight_tensor_tflite, nullptr);
  ASSERT_EQ(weight_tensor_tflite->quantization.type,
            kTfLiteBlockwiseQuantization);
  const auto* bwq_tflite = static_cast<const TfLiteBlockwiseQuantization*>(
      weight_tensor_tflite->quantization.params);
  ASSERT_NE(bwq_tflite, nullptr);
  ASSERT_EQ(bwq_tflite->zero_point, zero_point_tensor_idx);
  const TfLiteTensor* zp_tensor_tflite =
      interpreter->tensor(bwq_tflite->zero_point);
  ASSERT_NE(zp_tensor_tflite, nullptr);
  ASSERT_EQ(zp_tensor_tflite->type, kTfLiteFloat32);
  ASSERT_EQ(zp_tensor_tflite->bytes, zero_points.size() * sizeof(float));
  ASSERT_NE(zp_tensor_tflite->data.f, nullptr);
  EXPECT_THAT(absl::MakeConstSpan(zp_tensor_tflite->data.f, zero_points.size()),
              ElementsAreArray(zero_points));
}

TEST(SerializationTest, CanSerializeBlockwiseQuantizationWithNamedScales) {
  const std::string model_path =
      testing::TempDir() + "/blockwise_quant_named_scales.tflite";
  // Expert weights laid out [out, experts, 1, in] with one float32 scale per
  // (output row, expert, block of 4 inputs). The scales are a tensor of the
  // graph, e.g. the scale input of a custom op that consumes the weights.
  const std::vector<float> scale_data = {0.5f, 1.0f, 1.5f, 2.0f,
                                         2.5f, 3.0f, 3.5f, 4.0f};
  TensorTf scales({.name = "expert_scales",
                   .type = Type::kFP32,
                   .shape = {2, 2, 1, 2},
                   .buffer = scale_data});

  auto quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, std::vector<int64_t>{}, /*block_size=*/4,
      /*quantized_dimension=*/0);
  quantization->block_shape = {1, 1, 1, 4};
  quantization->scales_tensor_name = "expert_scales";
  TensorTf weights({.name = "expert_weights",
                    .type = Type::kI8,
                    .shape = {2, 2, 1, 8},
                    .buffer = std::vector<int8_t>(32, 1),
                    .quantization = quantization});

  ASSERT_THAT(Save({weights, scales}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_NE(model_fb, nullptr);
  ASSERT_EQ(model_fb->subgraphs()->size(), 1);
  const tflite::SubGraph* subgraph = model_fb->subgraphs()->Get(0);

  // No scale tensor is added: the subgraph holds the weights and the scales.
  ASSERT_EQ(subgraph->tensors()->size(), 2);
  int weight_tensor_idx = -1;
  int scale_tensor_idx = -1;
  for (int i = 0; i < subgraph->tensors()->size(); ++i) {
    const tflite::Tensor* t = subgraph->tensors()->Get(i);
    if (t->name() && t->name()->str() == "expert_weights") {
      weight_tensor_idx = i;
    } else if (t->name() && t->name()->str() == "expert_scales") {
      scale_tensor_idx = i;
    }
  }
  ASSERT_GE(weight_tensor_idx, 0);
  ASSERT_GE(scale_tensor_idx, 0);
  EXPECT_EQ(subgraph->tensors()->Get(scale_tensor_idx)->type(),
            tflite::TensorType_FLOAT32);

  const tflite::QuantizationParameters* q_params =
      subgraph->tensors()->Get(weight_tensor_idx)->quantization();
  ASSERT_NE(q_params, nullptr);
  EXPECT_EQ(q_params->quantized_dimension(), 0);
  ASSERT_EQ(q_params->details_type(),
            tflite::QuantizationDetails_BlockwiseQuantization);
  const tflite::BlockwiseQuantization* bwq_fb =
      q_params->details_as_BlockwiseQuantization();
  ASSERT_NE(bwq_fb, nullptr);
  EXPECT_EQ(bwq_fb->scales(), scale_tensor_idx);
  EXPECT_EQ(bwq_fb->zero_points(), -1);
  EXPECT_EQ(bwq_fb->block_size(), 4);
  ASSERT_NE(bwq_fb->block_shape(), nullptr);
  EXPECT_THAT(std::vector<int32_t>(bwq_fb->block_shape()->begin(),
                                   bwq_fb->block_shape()->end()),
              ElementsAre(1, 1, 1, 4));

  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  const TfLiteTensor* weight_tensor_tflite =
      interpreter->tensor(weight_tensor_idx);
  ASSERT_NE(weight_tensor_tflite, nullptr);
  ASSERT_EQ(weight_tensor_tflite->quantization.type,
            kTfLiteBlockwiseQuantizationV2);
  const auto* bwq_tflite = static_cast<const TfLiteBlockwiseQuantizationV2*>(
      weight_tensor_tflite->quantization.params);
  ASSERT_NE(bwq_tflite, nullptr);
  EXPECT_EQ(bwq_tflite->scale, scale_tensor_idx);
  EXPECT_EQ(bwq_tflite->zero_point, -1);
  EXPECT_THAT(bwq_tflite->block_shape, TfLiteArrayIs({1, 1, 1, 4}));

  const TfLiteTensor* scale_tensor_tflite =
      interpreter->tensor(scale_tensor_idx);
  ASSERT_NE(scale_tensor_tflite, nullptr);
  EXPECT_EQ(scale_tensor_tflite->type, kTfLiteFloat32);
  const float* scale_values = scale_tensor_tflite->data.f;
  EXPECT_THAT(absl::MakeConstSpan(scale_values, scale_data.size()),
              ElementsAreArray(scale_data));
}

TEST(SerializationTest, BlockwiseQuantizationWithUnknownScalesTensorFails) {
  auto quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, std::vector<int64_t>{}, /*block_size=*/4,
      /*quantized_dimension=*/0);
  quantization->block_shape = {1, 4};
  quantization->scales_tensor_name = "missing_scales";
  TensorTf weights({.name = "weights",
                    .type = Type::kI8,
                    .shape = {2, 8},
                    .buffer = std::vector<int8_t>(16, 1),
                    .quantization = quantization});

  std::vector<char> flatbuffer;
  const absl::Status status = Save({weights}, flatbuffer);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), HasSubstr("missing_scales"));
}

TEST(SerializationTest,
     BlockwiseQuantizationFailedScalesLookupLeavesIndexUnset) {
  auto quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, std::vector<int64_t>{}, /*block_size=*/4,
      /*quantized_dimension=*/0);
  quantization->block_shape = {1, 4};
  quantization->scales_tensor_name = "missing_scales";
  TensorTf weights({.name = "weights",
                    .type = Type::kI8,
                    .shape = {2, 8},
                    .quantization = quantization});

  ModelFactory factory;
  const auto result = factory.AddSubgraph({weights});
  ASSERT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto bytes, factory.CreateFlatbuffer());
  const tflite::Model* model = tflite::GetModel(bytes.data());
  ASSERT_THAT(model->subgraphs(), Pointee(SizeIs(1)));
  const tflite::SubGraph* subgraph = model->subgraphs()->Get(0);
  ASSERT_THAT(subgraph->tensors(), Pointee(SizeIs(1)));
  const tflite::QuantizationParameters* q_params =
      subgraph->tensors()->Get(0)->quantization();
  ASSERT_NE(q_params, nullptr);
  const tflite::BlockwiseQuantization* bwq_fb =
      q_params->details_as_BlockwiseQuantization();
  ASSERT_NE(bwq_fb, nullptr);
  EXPECT_EQ(bwq_fb->scales(), -1);
}

TEST(SerializationTest, BlockwiseQuantizationBlockShapeWithInlineScalesFails) {
  auto quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{0.5f, 1.5f}, std::vector<int64_t>{}, /*block_size=*/4,
      /*quantized_dimension=*/0);
  quantization->block_shape = {1, 4};
  TensorTf weights({.name = "weights",
                    .type = Type::kI8,
                    .shape = {2, 4},
                    .buffer = std::vector<int8_t>(8, 1),
                    .quantization = quantization});

  std::vector<char> flatbuffer;
  const absl::Status status = Save({weights}, flatbuffer);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), HasSubstr("scales_tensor_name"));
}

TEST(SerializationTest, BlockwiseQuantizationNamedScalesWithZeroPointsFails) {
  auto int_zero_points = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, ZeroPoints::Int({1, 1}), /*block_size=*/4,
      /*quantized_dimension=*/0);
  auto float_zero_points = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, ZeroPoints::Float({-0.5f, -0.5f}), /*block_size=*/4,
      /*quantized_dimension=*/0);
  for (const auto& quantization : {int_zero_points, float_zero_points}) {
    quantization->block_shape = {1, 4};
    quantization->scales_tensor_name = "expert_scales";
    TensorTf scales({.name = "expert_scales",
                     .type = Type::kFP32,
                     .shape = {2, 1},
                     .buffer = std::vector<float>{0.5f, 1.0f}});
    TensorTf weights({.name = "expert_weights",
                      .type = Type::kI8,
                      .shape = {2, 4},
                      .buffer = std::vector<int8_t>(8, 1),
                      .quantization = quantization});

    std::vector<char> flatbuffer;
    const absl::Status status = Save({weights, scales}, flatbuffer);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(status.message(), HasSubstr("zero points"));
  }
}

TEST(SerializationTest, BlockwiseQuantizationNamedScalesUseFirstTensorOfName) {
  const std::string model_path =
      testing::TempDir() + "/blockwise_quant_duplicate_scales_name.tflite";
  TensorTf first_scales({.name = "expert_scales",
                         .type = Type::kFP32,
                         .shape = {2, 1},
                         .buffer = std::vector<float>{0.5f, 1.0f}});
  TensorTf second_scales({.name = "expert_scales",
                          .type = Type::kFP32,
                          .shape = {2, 1},
                          .buffer = std::vector<float>{2.0f, 4.0f}});
  auto quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, std::vector<int64_t>{}, /*block_size=*/4,
      /*quantized_dimension=*/0);
  quantization->block_shape = {1, 4};
  quantization->scales_tensor_name = "expert_scales";
  TensorTf weights({.name = "expert_weights",
                    .type = Type::kI8,
                    .shape = {2, 4},
                    .buffer = std::vector<int8_t>(8, 1),
                    .quantization = quantization});

  ASSERT_THAT(Save({weights, first_scales, second_scales}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  const tflite::SubGraph* subgraph = model->GetModel()->subgraphs()->Get(0);
  int weight_tensor_idx = -1;
  std::vector<int> scale_tensor_indices;
  for (int i = 0; i < subgraph->tensors()->size(); ++i) {
    const tflite::Tensor* t = subgraph->tensors()->Get(i);
    if (t->name() && t->name()->str() == "expert_weights") {
      weight_tensor_idx = i;
    } else if (t->name() && t->name()->str() == "expert_scales") {
      scale_tensor_indices.push_back(i);
    }
  }
  ASSERT_GE(weight_tensor_idx, 0);
  ASSERT_EQ(scale_tensor_indices.size(), 2);
  const tflite::BlockwiseQuantization* bwq_fb =
      subgraph->tensors()
          ->Get(weight_tensor_idx)
          ->quantization()
          ->details_as_BlockwiseQuantization();
  ASSERT_NE(bwq_fb, nullptr);
  EXPECT_EQ(bwq_fb->scales(), scale_tensor_indices.front());
}

TEST(SerializationTest, CanSerializeCumsum) {
  const std::string model_path = testing::TempDir() + "/cumsum.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf axis({.type = Type::kI32, .shape = {}});
  TensorTf c = Cumsum(a, axis, /*exclusive=*/true, /*reverse=*/true);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_CUMSUM);
  const auto* cumsum_options = reinterpret_cast<const TfLiteCumsumParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(cumsum_options->exclusive, true);
  EXPECT_EQ(cumsum_options->reverse, true);
}

TEST(SerializationTest, CanSerializeReverse) {
  const std::string model_path = testing::TempDir() + "/reverse.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf axes({.type = Type::kI32, .shape = {1}});
  TensorTf c = Reverse(a, axes);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_REVERSE_V2);
}

TEST(SerializationTest, CanSerializeSpaceToDepth) {
  const std::string model_path = testing::TempDir() + "/space_to_depth.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 4, 4, 1}});
  TensorTf c = SpaceToDepth(a, 2);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_SPACE_TO_DEPTH);
  const auto* options = reinterpret_cast<const TfLiteSpaceToDepthParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(options->block_size, 2);
}

TEST(SerializationTest, CanSerializeDepthToSpace) {
  const std::string model_path = testing::TempDir() + "/depth_to_space.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {1, 2, 2, 4}});
  TensorTf c = DepthToSpace(a, 2);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_DEPTH_TO_SPACE);
  const auto* options = reinterpret_cast<const TfLiteDepthToSpaceParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(options->block_size, 2);
}

TEST(SerializationTest, CanSerializeGather) {
  const std::string model_path = testing::TempDir() + "/gather.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kI32, .shape = {2}});
  TensorTf c = Gather(a, b, 0);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_GATHER);
  const auto* gather_options = reinterpret_cast<const TfLiteGatherParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(gather_options->axis, 0);
}

TEST(SerializationTest, CanSerializeGatherWithBatchDims) {
  const std::string model_path =
      testing::TempDir() + "/gather_with_batch_dims.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3, 4}});
  TensorTf b({.type = Type::kI32, .shape = {2, 5}});
  TensorTf c = Gather(a, b, 1, 1);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_GATHER);
  const auto* gather_options = reinterpret_cast<const TfLiteGatherParams*>(
      node_and_reg->first.builtin_data);
  EXPECT_EQ(gather_options->axis, 1);
  EXPECT_EQ(gather_options->batch_dims, 1);
}

TEST(SerializationTest, CanSerializeGatherNd) {
  const std::string model_path = testing::TempDir() + "/gather_nd.tflite";
  TensorTf input({.type = Type::kFP32, .shape = {3, 2, 2}});
  TensorTf indices({.type = Type::kI32, .shape = {2, 2}});
  TensorTf output = GatherNd(input, indices);

  ASSERT_THAT(Save({output}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_GATHER_ND);
}

TEST(SerializationTest, CanSerializeOneHot) {
  const std::string model_path = testing::TempDir() + "/one_hot.tflite";
  TensorTf indices({.type = Type::kI32, .shape = {4}});
  TensorTf depth(
      {.type = Type::kI32, .shape = {}, .buffer = std::vector<int32_t>{3}});
  TensorTf on_value(
      {.type = Type::kFP32, .shape = {}, .buffer = std::vector<float>{1.0f}});
  TensorTf off_value(
      {.type = Type::kFP32, .shape = {}, .buffer = std::vector<float>{0.0f}});
  TensorTf output = OneHot(indices, depth, on_value, off_value, -1);

  ASSERT_THAT(Save({output}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_ONE_HOT);
}

TEST(SerializationTest, CanSerializeEqual) {
  const std::string model_path = testing::TempDir() + "/equal.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = Equal(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_EQUAL);
}

TEST(SerializationTest, CanSerializeNotEqual) {
  const std::string model_path = testing::TempDir() + "/not_equal.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf b({.type = Type::kFP32, .shape = {2, 5}});
  TensorTf c = NotEqual(a, b);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_NOT_EQUAL);
}

TEST(SerializationTest, CanSerializeResizeBilinear) {
  const std::string model_path = testing::TempDir() + "/resize_bilinear.tflite";
  TensorTf input({.type = Type::kFP32, .shape = {1, 10, 10, 3}});
  TensorTf size({.type = Type::kI32,
                 .shape = {2},
                 .buffer = std::vector<int32_t>({20, 20})});
  TensorTf output = ResizeBilinear(input, size, /*align_corners=*/true,
                                   /*half_pixel_centers=*/false);
  ASSERT_THAT(Save({output}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_RESIZE_BILINEAR);
  const auto* options = reinterpret_cast<const TfLiteResizeBilinearParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(options, nullptr);
  EXPECT_EQ(options->align_corners, true);
  EXPECT_EQ(options->half_pixel_centers, false);
}

TEST(SerializationTest, CanSerializeResizeNearestNeighbor) {
  const std::string model_path =
      testing::TempDir() + "/resize_nearest_neighbor.tflite";
  TensorTf input({.type = Type::kFP32, .shape = {1, 10, 10, 3}});
  TensorTf size({.type = Type::kI32,
                 .shape = {2},
                 .buffer = std::vector<int32_t>({20, 20})});
  TensorTf output = ResizeNearestNeighbor(input, size, /*align_corners=*/true,
                                          /*half_pixel_centers=*/false);
  ASSERT_THAT(Save({output}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code,
            tflite::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR);
  const auto* options =
      reinterpret_cast<const TfLiteResizeNearestNeighborParams*>(
          node_and_reg->first.builtin_data);
  ASSERT_NE(options, nullptr);
  EXPECT_EQ(options->align_corners, true);
  EXPECT_EQ(options->half_pixel_centers, false);
}

TEST(SerializationTest, CanSerializeLstm) {
  const std::string model_path = testing::TempDir() + "/lstm.tflite";
  TensorTf intermediate({.type = Type::kFP32, .shape = {1, 8}});
  TensorTf prev_state({.type = Type::kFP32, .shape = {1, 2}});
  std::vector<TensorTf> outputs = Lstm(intermediate, prev_state);
  ASSERT_THAT(Save({outputs[0], outputs[1]}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteUnresolvedOps);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_CUSTOM);
  ASSERT_THAT(node_and_reg->second.custom_name, StrEq("LSTM_BASIC"));
}

TEST(SerializationTest, CanSerializeTransposeConv) {
  const std::string model_path = testing::TempDir() + "/transpose_conv.tflite";
  TensorTf filter({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorTf input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorTf bias({.type = Type::kFP32, .shape = {1}});
  std::vector<int> output_shape_vec = {1, 4, 4, 1};

  TensorTf d =
      TransposeConv(filter, input, bias, output_shape_vec, kPaddingSame, 2, 2);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 2);
  const auto* node_and_reg_0 = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg_0, nullptr);
  EXPECT_EQ(node_and_reg_0->second.builtin_code,
            tflite::BuiltinOperator_TRANSPOSE_CONV);

  const auto* options = reinterpret_cast<const TfLiteTransposeConvParams*>(
      node_and_reg_0->first.builtin_data);
  EXPECT_EQ(options->padding, kTfLitePaddingSame);
  EXPECT_EQ(options->stride_height, 2);
  EXPECT_EQ(options->stride_width, 2);

  const auto* node_and_reg_1 = interpreter->node_and_registration(1);
  ASSERT_NE(node_and_reg_1, nullptr);
  EXPECT_EQ(node_and_reg_1->second.builtin_code, tflite::BuiltinOperator_ADD);
}

TEST(SerializationTest, CanSerializeTransposeConv2D) {
  const std::string model_path =
      testing::TempDir() + "/transpose_conv2d.tflite";
  TensorTf filter({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorTf input({.type = Type::kFP32, .shape = {1, 2, 2, 1}});
  TensorTf bias({.type = Type::kFP32, .shape = {1}});
  std::vector<int> output_shape_vec = {1, 4, 4, 1};

  TensorTf d = TransposeConv2D(filter, input, bias, output_shape_vec,
                               kPaddingSame, 2, 2);
  ASSERT_THAT(Save({d}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 2);
  const auto* node_and_reg_0 = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg_0, nullptr);
  EXPECT_EQ(node_and_reg_0->second.builtin_code,
            tflite::BuiltinOperator_TRANSPOSE_CONV);

  const auto* options = reinterpret_cast<const TfLiteTransposeConvParams*>(
      node_and_reg_0->first.builtin_data);
  EXPECT_EQ(options->padding, kTfLitePaddingSame);
  EXPECT_EQ(options->stride_height, 2);
  EXPECT_EQ(options->stride_width, 2);

  const auto* node_and_reg_1 = interpreter->node_and_registration(1);
  ASSERT_NE(node_and_reg_1, nullptr);
  EXPECT_EQ(node_and_reg_1->second.builtin_code, tflite::BuiltinOperator_ADD);
}

TEST(SerializationTest, CanSerializeArgMax) {
  const std::string model_path = testing::TempDir() + "/arg_max.tflite";
  TensorTf a({.type = Type::kFP32, .shape = {2, 3}});
  TensorTf b(
      {.type = Type::kI32, .shape = {1}, .buffer = std::vector<int32_t>({1})});
  TensorTf c = ArgMax(a, b, Type::kI64);
  ASSERT_THAT(Save({c}, model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interpreter->nodes_size(), 1);
  const auto* node_and_reg = interpreter->node_and_registration(0);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->second.builtin_code, tflite::BuiltinOperator_ARG_MAX);
  const auto* argmax_options = reinterpret_cast<const TfLiteArgMaxParams*>(
      node_and_reg->first.builtin_data);
  ASSERT_NE(argmax_options, nullptr);
  EXPECT_EQ(argmax_options->output_type, kTfLiteInt64);
}

TEST(SerializationTest, MultipleSerializationsGiveTheSameFile) {
  // We are rebuilding the graph multiple times because what we want to ensure
  // is that the same code will produce the same data.
  auto build_model = []() -> absl::StatusOr<std::vector<char>> {
    std::vector<char> buffer;
    TensorTf a({.name = "aaa", .type = Type::kI32, .shape = {3, 3}});
    TensorTf b({.name = "bbb", .type = Type::kI32, .shape = {3, 3}});
    TensorTf c({.name = "ccc", .type = Type::kI32, .shape = {3, 3}});
    TensorTf d = Mul(a, b).SetName("ddd");
    TensorTf e = Add(c, d).SetName("eee");
    if (auto status = Save({e, d}, buffer); !status.ok()) {
      return status;
    }
    return buffer;
  };
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> buffer1, build_model());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> buffer2, build_model());
  EXPECT_THAT(buffer1, ElementsAreArray(buffer2));
}

TEST(SerializationTest, TensorsShareBufferAcrossSignatures) {
  const std::string model_path =
      testing::TempDir() + "/" +
      testing::UnitTest::GetInstance()->current_test_info()->name() + ".tflite";
  const char kSignature1[] = "signature1";
  const char kSignature2[] = "signature2";
  ModelFactory model_builder;

  // Create a shared buffer using OwningCpuBuffer
  auto buffer = OwningCpuBuffer::Allocate<Type::kFP32>(4);
  auto span = buffer->Span<float>();
  span[0] = 1.0f;
  span[1] = 2.0f;
  span[2] = 3.0f;
  span[3] = 4.0f;

  {
    TensorTf input1({.name = "input1", .type = Type::kFP32, .shape = {2, 2}});
    TensorTf a({.name = "a", .type = Type::kFP32, .shape = {2, 2}});
    ASSERT_THAT(graph::SetBuffer(a.GetRaw(), buffer), IsOk());

    TensorTf b = Add(input1, a).SetName("b");
    EXPECT_THAT(model_builder.AddSignature({b}, /*name=*/kSignature1), IsOk());
  }
  {
    TensorTf input2({.name = "input2", .type = Type::kFP32, .shape = {2, 2}});
    TensorTf c({.name = "c", .type = Type::kFP32, .shape = {2, 2}});
    ASSERT_THAT(graph::SetBuffer(c.GetRaw(), buffer), IsOk());

    TensorTf d = Add(input2, c).SetName("d");
    EXPECT_THAT(model_builder.AddSignature({d}, /*name=*/kSignature2), IsOk());
  }
  EXPECT_THAT(model_builder.Save(model_path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
  ASSERT_NE(model, nullptr);
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  int sg1_idx = interpreter->GetSubgraphIndexFromSignature(kSignature1);
  int sg2_idx = interpreter->GetSubgraphIndexFromSignature(kSignature2);

  tflite::Subgraph* sg1 = interpreter->subgraph(sg1_idx);
  tflite::Subgraph* sg2 = interpreter->subgraph(sg2_idx);

  ASSERT_NE(sg1, nullptr);
  ASSERT_NE(sg2, nullptr);

  ASSERT_GE(sg1->nodes_size(), 1);
  ASSERT_GE(sg2->nodes_size(), 1);

  const auto* node_reg1 = sg1->node_and_registration(0);
  const auto* node_reg2 = sg2->node_and_registration(0);

  ASSERT_NE(node_reg1, nullptr);
  ASSERT_NE(node_reg2, nullptr);

  const TfLiteNode& node1 = node_reg1->first;
  const TfLiteNode& node2 = node_reg2->first;

  ASSERT_GE(node1.inputs->size, 2);
  ASSERT_GE(node2.inputs->size, 2);

  int a_idx = node1.inputs->data[1];
  int c_idx = node2.inputs->data[1];

  const TfLiteTensor* t1 = sg1->tensor(a_idx);
  const TfLiteTensor* t2 = sg2->tensor(c_idx);

  ASSERT_NE(t1, nullptr);
  ASSERT_NE(t2, nullptr);

  // Verify that they share the same data pointer!
  EXPECT_EQ(t1->data.raw, t2->data.raw);
}

template <typename T>
absl::StatusOr<std::vector<T>> RunClampGraph(TensorTf input, TensorTf output,
                                             const std::vector<T>& data) {
  auto bridge = TfLiteTraits::CreateBridge();
  LRT_TENSOR_RETURN_IF_ERROR(bridge->Initialize());
  LRT_TENSOR_RETURN_IF_ERROR(bridge->BuildGraph({input}, {output}));
  LRT_TENSOR_RETURN_IF_ERROR(bridge->SetInput(input, AsBytes(data)));
  LRT_TENSOR_RETURN_IF_ERROR(bridge->Execute());
  std::vector<T> result(data.size());
  LRT_TENSOR_RETURN_IF_ERROR(bridge->GetOutput(output, AsBytes(result)));
  return result;
}

void ExpectClampOps(TensorHandle output,
                    const std::vector<tflite::BuiltinOperator>& expected) {
  std::vector<char> bytes;
  ASSERT_THAT(Save({output}, bytes), IsOk());
  const auto* model = tflite::GetModel(bytes.data());
  ASSERT_THAT(model->subgraphs(), Pointee(SizeIs(1)));
  ASSERT_NE(model->operator_codes(), nullptr);
  const auto* sg = model->subgraphs()->Get(0);
  ASSERT_THAT(sg->inputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(sg->outputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(sg->operators(), Pointee(SizeIs(expected.size())));
  int lhs = sg->inputs()->Get(0);
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto* op = sg->operators()->Get(i);
    ASSERT_LT(op->opcode_index(), model->operator_codes()->size());
    EXPECT_EQ(model->operator_codes()->Get(op->opcode_index())->builtin_code(),
              expected[i]);
    if (expected.size() == 1) {
      EXPECT_EQ(op->builtin_options_type(), tflite::BuiltinOptions_NONE);
      ASSERT_THAT(op->inputs(), Pointee(SizeIs(1)));
    } else {
      ASSERT_THAT(op->inputs(), Pointee(SizeIs(2)));
    }
    EXPECT_EQ(op->inputs()->Get(0), lhs);
    ASSERT_THAT(op->outputs(), Pointee(SizeIs(1)));
    lhs = op->outputs()->Get(0);
  }
  EXPECT_EQ(lhs, sg->outputs()->Get(0));
}

TEST(SerializationTest, ClampSpecialRanges) {
  struct Case {
    float min;
    float max;
    tflite::BuiltinOperator code;
    std::vector<float> expected;
  };
  const Case cases[] = {
      {-1, 1, tflite::BuiltinOperator_RELU_N1_TO_1, {-1, 0, 0.5f, 1}},
      {0, 1, tflite::BuiltinOperator_RELU_0_TO_1, {0, 0, 0.5f, 1}},
      {0, 6, tflite::BuiltinOperator_RELU6, {0, 0, 0.5f, 6}},
      {0,
       std::numeric_limits<float>::infinity(),
       tflite::BuiltinOperator_RELU,
       {0, 0, 0.5f, 7}},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.code);
    TensorTf input({.type = Type::kFP32, .shape = {4}});
    auto output = Clamp(input, tc.min, tc.max);
    ExpectClampOps(output, {tc.code});
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        auto actual, RunClampGraph<float>(input, output, {-2, 0, 0.5f, 7}));
    EXPECT_EQ(actual, tc.expected);

    TensorTf half({.type = Type::kFP16, .shape = {4}});
    // The explicit template call here exercises a retained FP16 Clamp node.
    ExpectClampOps(Clamp<TfLiteMixinTag>(half, tc.min, tc.max), {tc.code});
    auto expanded = Clamp(half, tc.min, tc.max);
    ExpectClampOps(expanded, {tflite::BuiltinOperator_MAXIMUM,
                              tflite::BuiltinOperator_MINIMUM});
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        auto half_actual,
        RunClampGraph<fp16_t>(half, expanded, {-2.0f, 0.0f, 0.5f, 7.0f}));
    EXPECT_THAT(half_actual, ElementsAreArray(tc.expected));
  }
}

template <typename T>
void CheckGeneralClamp(Type type, tflite::TensorType saved_type) {
  TensorTf input({.type = type, .shape = {2, 2}});
  auto output = Clamp(input, -1.5f, 2.25f);
  ASSERT_THAT(output.GetStatus(), IsOk());
  EXPECT_EQ(output.GetShape(), input.GetShape());
  std::vector<char> bytes;
  ASSERT_THAT(Save({output}, bytes), IsOk());
  ASSERT_NE(tflite::FlatBufferModel::VerifyAndBuildFromBuffer(bytes.data(),
                                                              bytes.size()),
            nullptr);
  const auto* model = tflite::GetModel(bytes.data());
  ASSERT_THAT(model->subgraphs(), Pointee(SizeIs(1)));
  ASSERT_NE(model->operator_codes(), nullptr);
  ASSERT_NE(model->buffers(), nullptr);
  const auto* sg = model->subgraphs()->Get(0);
  ASSERT_NE(sg->tensors(), nullptr);
  ASSERT_THAT(sg->inputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(sg->outputs(), Pointee(SizeIs(1)));
  ASSERT_THAT(sg->operators(), Pointee(SizeIs(2)));
  int lhs = sg->inputs()->Get(0);
  for (int i = 0; i < 2; ++i) {
    const auto* op = sg->operators()->Get(i);
    ASSERT_LT(op->opcode_index(), model->operator_codes()->size());
    EXPECT_EQ(model->operator_codes()->Get(op->opcode_index())->builtin_code(),
              i == 0 ? tflite::BuiltinOperator_MAXIMUM
                     : tflite::BuiltinOperator_MINIMUM);
    ASSERT_THAT(op->inputs(), Pointee(SizeIs(2)));
    EXPECT_EQ(op->inputs()->Get(0), lhs);
    const auto* bound = sg->tensors()->Get(op->inputs()->Get(1));
    EXPECT_THAT(bound->shape(), Pointee(ElementsAre(1, 1)));
    EXPECT_EQ(bound->type(), saved_type);
    ASSERT_LT(bound->buffer(), model->buffers()->size());
    const auto* buffer = model->buffers()->Get(bound->buffer());
    ASSERT_NE(buffer->offset(), 0);
    ASSERT_EQ(buffer->size(), sizeof(T));
    ASSERT_LE(buffer->offset(), bytes.size());
    ASSERT_LE(sizeof(T), bytes.size() - buffer->offset());
    const T value = i == 0 ? -1.5f : 2.25f;
    EXPECT_EQ(std::memcmp(bytes.data() + buffer->offset(), &value, sizeof(T)),
              0);
    ASSERT_THAT(op->outputs(), Pointee(SizeIs(1)));
    lhs = op->outputs()->Get(0);
    EXPECT_EQ(sg->tensors()->Get(lhs)->type(), saved_type);
    EXPECT_THAT(sg->tensors()->Get(lhs)->shape(), Pointee(ElementsAre(2, 2)));
  }
  EXPECT_EQ(lhs, sg->outputs()->Get(0));

  TensorTf lo({.type = type, .shape = {1, 1}, .buffer = -1.5f});
  TensorTf hi({.type = type, .shape = {1, 1}, .buffer = 2.25f});
  const std::vector<T> data{-3.0f, -0.0f, 2.0f, 3.0f};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto actual,
                                  RunClampGraph(input, output, data));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      auto reference,
      RunClampGraph(input, Minimum(Maximum(input, lo), hi), data));
  EXPECT_EQ(AsBytes(actual), AsBytes(reference));
  EXPECT_THAT(actual, ElementsAre(-1.5f, -0.0f, 2.0f, 2.25f));
}

TEST(SerializationTest, ClampGeneralRange) {
  CheckGeneralClamp<float>(Type::kFP32, tflite::TensorType_FLOAT32);
}

TEST(SerializationTest, ClampFp16Numerics) {
  CheckGeneralClamp<fp16_t>(Type::kFP16, tflite::TensorType_FLOAT16);
}

void CheckRankFourClamp(Type type, float min, float max) {
  TensorTf input({.type = type, .shape = {1, 2, 3, 4}});
  TensorTf lo({.type = type, .shape = {1, 1, 1, 1}, .buffer = min});
  TensorTf hi({.type = type, .shape = {1, 1, 1, 1}, .buffer = max});
  std::vector<char> actual, expected;
  ASSERT_THAT(Save({Clamp(input, min, max)}, actual), IsOk());
  ASSERT_THAT(Save({Minimum(Maximum(input, lo), hi)}, expected), IsOk());
  EXPECT_EQ(actual, expected);
}

TEST(SerializationTest, ClampRankFourFp16Relu6Range) {
  CheckRankFourClamp(Type::kFP16, 0, 6);
}

TEST(SerializationTest, ClampRankFourFp32GeneralRange) {
  CheckRankFourClamp(Type::kFP32, -1.5f, 2.25f);
}

TEST(SerializationTest, ClampRejectsQuantization) {
  for (Type type : {Type::kFP32, Type::kI8}) {
    TensorTf input({.type = type, .shape = {2}});
    input.SetQuantization(std::make_shared<PerChannelAffineQuantization>(
        std::vector<float>{0.5f}, std::vector<int64_t>{0}, 0));
    for (auto output :
         {Clamp(input, 0, 6), Clamp<TfLiteMixinTag>(input, -2, 2)}) {
      ASSERT_THAT(output.GetStatus(), IsOk());
      std::vector<char> bytes;
      const auto status = Save({output}, bytes);
      EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
      EXPECT_THAT(status.message(), HasSubstr("quantization parameters"));
    }
  }
}

TEST(SerializationTest, GatedMlpWithQuantizedFloatClampInput) {
  TensorTf input({.type = Type::kFP32, .shape = {1, 1, 1}});
  input.SetQuantization(std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.5f}, std::vector<int64_t>{0}, 0));
  TensorTf w({.type = Type::kFP32, .shape = {1, 1}, .buffer = 1.0f});
  models::common::GatedMlpClamps clamps;
  clamps.gate_up_input = models::common::ActivationClampRange{-2, 2};
  auto output =
      models::common::GatedMlp(input, w, w, w, FFNActivation::kSwish, clamps);
  ASSERT_THAT(output.GetStatus(), IsOk());
  std::vector<char> bytes;
  ASSERT_THAT(Save({output}, bytes), IsOk());
  const auto* model = tflite::GetModel(bytes.data());
  ASSERT_THAT(model->subgraphs(), Pointee(SizeIs(1)));
  ASSERT_NE(model->operator_codes(), nullptr);
  const auto* ops = model->subgraphs()->Get(0)->operators();
  ASSERT_NE(ops, nullptr);
  ASSERT_GE(ops->size(), 2);
  for (int i = 0; i < 2; ++i) {
    const auto index = ops->Get(i)->opcode_index();
    ASSERT_LT(index, model->operator_codes()->size());
    EXPECT_EQ(model->operator_codes()->Get(index)->builtin_code(),
              i == 0 ? tflite::BuiltinOperator_MAXIMUM
                     : tflite::BuiltinOperator_MINIMUM);
  }
}

TEST(SerializationTest, ClampLateRegistration) {
  Tensor<> input({.type = Type::kFP32, .shape = {2}});
  auto output = Clamp(input, 0, 6);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto op, GetProducer(output.GetRaw()));
  ASSERT_NE(op, nullptr);
  ASSERT_EQ(op->GetExtension<graph::TfLiteOperation>(), nullptr);
  TfLiteMixinRegistrar().Register(op);
  ASSERT_NE(op->GetExtension<graph::TfLiteOperation>(), nullptr);
  ExpectClampOps(output, {tflite::BuiltinOperator_RELU6});
}

TEST(SerializationTest, MaybeClampUsesTfLiteOverloadAndCallerLocation) {
  TensorTf input({.type = Type::kFP32, .shape = {}});
  const models::common::ActivationClampRange range{-1.5f, 2.25f};
  const int line = __LINE__ + 1;
  auto output = models::common::MaybeClamp(input, range);
  ExpectClampOps(output, {tflite::BuiltinOperator_MAXIMUM,
                          tflite::BuiltinOperator_MINIMUM});

  auto tensor = output.GetRaw();
  for (int i = 0; i < 2; ++i) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(auto op, GetProducer(tensor));
    ASSERT_NE(op, nullptr);
    ASSERT_THAT(op->inputs, SizeIs(2));
    for (const auto& t : {tensor, op->inputs[1]}) {
      ASSERT_THAT(TensorTf(t).GetStatus(), IsOk());
      EXPECT_TRUE(TensorTf(t).GetShape().empty());
      EXPECT_EQ(graph::GetLocation(t).line(), line);
      EXPECT_THAT(graph::GetLocation(t).file_name(), StrEq(__FILE__));
    }
    tensor = op->inputs[0];
  }
}

TEST(SerializationTest, MaybeClampMultipleTagsReportsRequiredTypeAndRange) {
  struct SecondTag {};
  Tensor<TfLiteMixinTag, SecondTag> input({.type = Type::kFP32, .shape = {2}});
  auto output = models::common::MaybeClamp(
      input, models::common::ActivationClampRange{-1.5f, 2.25f});
  std::vector<char> bytes;
  const auto status = Save({output}, bytes);
  EXPECT_EQ(status.code(), absl::StatusCode::kUnimplemented);
  EXPECT_THAT(status.message(), HasSubstr("[-1.5, 2.25]"));
  EXPECT_THAT(status.message(), HasSubstr("Tensor<TfLiteMixinTag>"));
}

TEST(SerializationTest, ClampUsesExactBounds) {
  TensorTf input({.type = Type::kFP32, .shape = {2}});
  const int line = __LINE__ + 1;
  auto special = Clamp(input, -0.0f, 6);
  EXPECT_EQ(graph::GetLocation(special.GetRaw()).line(), line);
  ExpectClampOps(special, {tflite::BuiltinOperator_RELU6});

  for (float max : {std::nextafter(6.0f, 7.0f), 0.0f}) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        auto actual,
        RunClampGraph<float>(input, Clamp(input, 0, max), {-1, 7}));
    EXPECT_THAT(actual, ElementsAre(0, max));
  }
}

TEST(SerializationTest, ClampRejectsNanAndPropagatesInputError) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  TensorTf input({.type = Type::kFP32, .shape = {2}});
  for (auto output : {Clamp(input, nan, 6), Clamp(input, 0, nan)}) {
    const auto status = output.GetStatus();
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(status.message(), HasSubstr("Clamp requires min <= max"));
  }
  const auto error = absl::NotFoundError("missing input");
  TensorTf invalid(error);
  EXPECT_EQ(Clamp(invalid, 2, 1).GetStatus(), error);
}

TEST(SerializationTest, GeneralClampRequiresTfLiteOverload) {
  TensorTf input({.type = Type::kFP32, .shape = {4}});
  // Explicit template arguments bypass the backend overload.
  TensorTf output = Clamp<TfLiteMixinTag>(input, -1.5f, 2.25f);
  ASSERT_THAT(output.GetStatus(), IsOk());
  std::vector<char> bytes;
  const auto status = Save({output}, bytes);
  EXPECT_EQ(status.code(), absl::StatusCode::kUnimplemented);
  EXPECT_THAT(status.message(), HasSubstr("[-1.5, 2.25]"));
  EXPECT_THAT(status.message(),
              HasSubstr("tensor/backends/tflite/arithmetic_tflite.h"));
  EXPECT_THAT(status.message(), HasSubstr("Clamp(x, min, max)"));
  EXPECT_THAT(status.message(), HasSubstr("Tensor<TfLiteMixinTag>"));
  EXPECT_THAT(status.message(),
              HasSubstr("without explicit template arguments"));
}

TEST(SerializationTest, ClampRejectsInvalidBoundsAndIntegerInput) {
  TensorTf input({.type = Type::kFP32, .shape = {4}});
  const auto status = Clamp(input, 2, 1).GetStatus();
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(status.message(), HasSubstr("Clamp requires min <= max"));

  TensorTf integer({.type = Type::kI32, .shape = {4}});
  std::vector<char> bytes;
  for (float min : {-1.0f, -1.5f}) {
    TensorTf output = Clamp(integer, min, 1);
    ASSERT_THAT(output.GetStatus(), IsOk());
    const auto save_status = Save({output}, bytes);
    EXPECT_EQ(save_status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(save_status.message(),
                HasSubstr("Clamp requires FP32 or FP16"));
  }
}

TEST(SerializationTest, IdentityPreservesQuantization) {
  const std::string path =
      testing::TempDir() + "/identity_preserves_quantization.tflite";
  auto quantization = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.5f, 0.25f}, std::vector<int64_t>{3, -2},
      /*quantized_dimension=*/0);
  TensorTf input({.name = "input",
                  .type = Type::kI8,
                  .shape = {2, 2},
                  .quantization = quantization});
  TensorTf output = Identity(input);
  ASSERT_THAT(Save({output}, path), IsOk());

  auto model = tflite::FlatBufferModel::BuildFromFile(path.c_str());
  ASSERT_NE(model, nullptr);
  const auto* subgraph = model->GetModel()->subgraphs()->Get(0);
  ASSERT_EQ(subgraph->outputs()->size(), 1);
  const auto* out_quantization =
      subgraph->tensors()->Get(subgraph->outputs()->Get(0))->quantization();
  ASSERT_NE(out_quantization, nullptr);
  ASSERT_NE(out_quantization->scale(), nullptr);
  ASSERT_NE(out_quantization->zero_point(), nullptr);
  EXPECT_THAT(*out_quantization->scale(), ElementsAre(0.5f, 0.25f));
  EXPECT_THAT(*out_quantization->zero_point(), ElementsAre(3, -2));
  EXPECT_EQ(out_quantization->quantized_dimension(), 0);

  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  ASSERT_EQ(tflite::InterpreterBuilder(*model, resolver)(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  ASSERT_EQ(interpreter->nodes_size(), 1);
  EXPECT_EQ(interpreter->node_and_registration(0)->second.builtin_code,
            tflite::BuiltinOperator_RESHAPE);

  const std::vector<int8_t> codes{2, 4, 8, 12};
  absl::c_copy(codes, interpreter->typed_input_tensor<int8_t>(0));
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
  EXPECT_THAT(
      absl::MakeConstSpan(interpreter->typed_output_tensor<int8_t>(0), 4),
      ElementsAre(2, 4, 8, 12));
}

TEST(SerializationTest, BlockwiseScaleDedupByQuantizationIdAcrossSubgraphs) {
  constexpr int kNumSigs = 8;
  ModelFactory model_builder;
  std::vector<int8_t> weight_data = {1, 2, 3, 4};

  // Create and release a distinct BlockwiseQuantization per signature so the
  // heap allocator is free to reuse addresses; verify ModelFactory neither
  // pins the released Quantization nor collides on reused addresses.
  for (int i = 0; i < kNumSigs; ++i) {
    std::weak_ptr<BlockwiseQuantization> weak_q;
    {
      auto q = std::make_shared<BlockwiseQuantization>(
          std::vector<float>{static_cast<float>(i + 1) * 0.25f,
                             static_cast<float>(i + 1) * 0.5f},
          std::vector<int64_t>{0, 0}, /*block_size=*/2,
          /*quantized_dimension=*/0);
      weak_q = q;
      TensorTf w({.name = absl::StrCat("w_", i),
                  .type = Type::kI8,
                  .shape = {2, 2},
                  .buffer = weight_data,
                  .quantization = std::move(q)});
      ASSERT_THAT(model_builder.AddSignature({w}, absl::StrCat("sig_", i)),
                  IsOk());
    }
    EXPECT_TRUE(weak_q.expired());
  }

  // Also verify that two signatures sharing the same Quantization instance
  // still deduplicate their serialized FP16 scale buffer.
  auto shared_q = std::make_shared<BlockwiseQuantization>(
      std::vector<float>{3.0f, 4.0f}, std::vector<int64_t>{0, 0},
      /*block_size=*/2, /*quantized_dimension=*/0);
  {
    TensorTf w_a({.name = "w_shared_a",
                  .type = Type::kI8,
                  .shape = {2, 2},
                  .buffer = weight_data,
                  .quantization = shared_q});
    ASSERT_THAT(model_builder.AddSignature({w_a}, "sig_shared_a"), IsOk());
  }
  {
    TensorTf w_b({.name = "w_shared_b",
                  .type = Type::kI8,
                  .shape = {2, 2},
                  .buffer = weight_data,
                  .quantization = shared_q});
    ASSERT_THAT(model_builder.AddSignature({w_b}, "sig_shared_b"), IsOk());
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());
  auto model = tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                                        model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::Model* model_fb = model->GetModel();
  ASSERT_EQ(model_fb->subgraphs()->size(), kNumSigs + 2);

  auto get_scale_buffer_idx = [&](int sg_idx) -> int {
    const tflite::SubGraph* sg = model_fb->subgraphs()->Get(sg_idx);
    const tflite::Tensor* wt = sg->tensors()->Get(sg->outputs()->Get(0));
    const auto* bwq = wt->quantization()->details_as_BlockwiseQuantization();
    return sg->tensors()->Get(bwq->scales())->buffer();
  };

  absl::flat_hash_set<int> distinct_scale_buffers;
  for (int i = 0; i < kNumSigs; ++i) {
    distinct_scale_buffers.insert(get_scale_buffer_idx(i));
  }
  EXPECT_EQ(distinct_scale_buffers.size(), kNumSigs);
  EXPECT_EQ(get_scale_buffer_idx(kNumSigs), get_scale_buffer_idx(kNumSigs + 1));
}

template <typename IndexRange>
std::vector<std::string> TensorNames(const tflite::SubGraph& subgraph,
                                     const IndexRange& indices) {
  std::vector<std::string> names;
  names.reserve(indices.size());
  for (int32_t idx : indices) {
    names.push_back(subgraph.tensors()->Get(idx)->name()->str());
  }
  return names;
}

TEST(SerializationTest, EmitsOutputsInCallerRequestedOrder) {
  TensorTf x({.name = "x", .type = Type::kFP32, .shape = {2}});
  TensorTf y({.name = "y", .type = Type::kFP32, .shape = {2}});
  // `e` depends on `d`, so DFS visits and inserts `d` into `tensors_` before
  // `e`. Requesting `{e, d}` proves outputs follow caller order rather than
  // `tensors_` visitation order.
  TensorTf d = Add(x, y);
  d.SetName("d");
  TensorTf e = Mul(d, x);
  e.SetName("e");

  ModelFactory model_builder;
  ASSERT_THAT(model_builder.AddSignature({e, d}, "main"), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());
  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                               model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::SubGraph* sg = model->GetModel()->subgraphs()->Get(0);
  EXPECT_THAT(TensorNames(*sg, *sg->outputs()), ElementsAre("e", "d"));
}

TEST(SerializationTest, AppendsUnusedMultiOutputSinksAfterRequestedOutputs) {
  TensorTf x({.name = "x", .type = Type::kFP32, .shape = {2, 4}});
  std::vector<TensorTf> halves = Split(x, 1, 2);
  halves[0].SetName("kept");
  halves[1].SetName("unused_sink");

  ModelFactory model_builder;
  ASSERT_THAT(model_builder.AddSignature({halves[0]}, "main"), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());
  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                               model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::SubGraph* sg = model->GetModel()->subgraphs()->Get(0);
  EXPECT_THAT(TensorNames(*sg, *sg->outputs()),
              ElementsAre("kept", "unused_sink"));
}

TEST(SerializationTest, PreservesPassThroughInputInRequestedOutputPosition) {
  TensorTf x({.name = "x", .type = Type::kFP32, .shape = {2}});
  TensorTf y({.name = "y", .type = Type::kFP32, .shape = {2}});
  TensorTf sum = Add(x, y);
  sum.SetName("sum");

  // `x` is visited before `sum` as an input to Add; requesting `{sum, x}`
  // verifies pass-through inputs keep their caller-requested output slot.
  ModelFactory model_builder;
  ASSERT_THAT(model_builder.AddSignature({sum, x}, "main"), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());
  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                               model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::SubGraph* sg = model->GetModel()->subgraphs()->Get(0);
  EXPECT_THAT(TensorNames(*sg, *sg->outputs()), ElementsAre("sum", "x"));
}

TEST(SerializationTest,
     AddSubgraphPreservesPassThroughInputInRequestedOutputPosition) {
  TensorTf x({.name = "x", .type = Type::kFP32, .shape = {2}});
  TensorTf y({.name = "y", .type = Type::kFP32, .shape = {2}});
  TensorTf z({.name = "z", .type = Type::kFP32, .shape = {2}});
  TensorTf sum = Add(x, y);
  sum.SetName("sum");

  // Two-argument AddSubgraph appends explicit inputs as temporary exploration
  // roots so unused inputs (`z`) are retained, then strips those appended
  // roots without erasing pass-through inputs (`x`) from explicit output slots.
  ModelFactory model_builder;
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const int subgraph_idx, model_builder.AddSubgraph({x, y, z}, {sum, x}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());
  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                               model_data.size());
  ASSERT_NE(model, nullptr);
  const tflite::SubGraph* sg =
      model->GetModel()->subgraphs()->Get(subgraph_idx);
  EXPECT_THAT(TensorNames(*sg, *sg->inputs()), ElementsAre("x", "y", "z"));
  EXPECT_THAT(TensorNames(*sg, *sg->outputs()), ElementsAre("sum", "x"));
}

TEST(SerializationTest, AddSubgraphRestoresParentRequestedOutputs) {
  class TestModelFactory : public ModelFactory {
   public:
    using ModelFactory::Build;
    using ModelFactory::Explore;
  };

  TensorTf x({.name = "x", .type = Type::kFP32, .shape = {2}});
  TensorTf y({.name = "y", .type = Type::kFP32, .shape = {2}});
  TensorTf d = Add(x, y);
  d.SetName("d");
  TensorTf e = Mul(d, x);
  e.SetName("e");

  TensorTf nested_in({.name = "nested_in", .type = Type::kFP32, .shape = {2}});
  TensorTf nested_out = Add(nested_in, nested_in);
  nested_out.SetName("nested_out");

  // Calling AddSubgraph between Explore and Build must save and restore the
  // parent subgraph's requested output order.
  TestModelFactory model_builder;
  ASSERT_THAT(model_builder.Explore({e, d}), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const int nested_idx,
                                  model_builder.AddSubgraph({nested_out}));
  ASSERT_EQ(nested_idx, 0);
  ASSERT_THAT(model_builder.Build(), IsOk());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::vector<char> model_data,
                                  model_builder.CreateFlatbuffer());
  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_data.data(),
                                               model_data.size());
  ASSERT_NE(model, nullptr);
  ASSERT_THAT(model->GetModel()->subgraphs(), Pointee(SizeIs(2)));
  const tflite::SubGraph* nested_sg = model->GetModel()->subgraphs()->Get(0);
  const tflite::SubGraph* outer_sg = model->GetModel()->subgraphs()->Get(1);
  EXPECT_THAT(TensorNames(*nested_sg, *nested_sg->outputs()),
              ElementsAre("nested_out"));
  EXPECT_THAT(TensorNames(*outer_sg, *outer_sg->outputs()),
              ElementsAre("e", "d"));
}

TEST(SerializationTest, WriteBufferDataPropagatesStreamFailure) {
  class TestModelFactory : public ModelFactory {
   public:
    using ModelFactory::WriteBufferData;
  };

  TensorTf a({.name = "a",
              .type = Type::kFP32,
              .shape = {2},
              .buffer = std::vector<float>{1.0f, 2.0f}});
  TestModelFactory factory;
  ASSERT_THAT(factory.AddSubgraph({a}), IsOk());

  std::ofstream bad_stream;
  bad_stream.setstate(std::ios::badbit);
  const absl::Status status = factory.WriteBufferData(bad_stream);
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
}

TEST(SerializationTest, SaveReturnsErrorWhenWriteFails) {
  // On Linux, /dev/full opens cleanly and fails writes with ENOSPC.
  if (!std::ofstream("/dev/full", std::ios::binary | std::ios::trunc)
           .is_open()) {
    GTEST_SKIP() << "/dev/full is not available in this environment.";
  }

  TensorTf a({.name = "a",
              .type = Type::kFP32,
              .shape = {4},
              .buffer = std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}});
  const absl::Status status = Save({a}, "/dev/full");
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
}

}  // namespace
}  // namespace litert::tensor
