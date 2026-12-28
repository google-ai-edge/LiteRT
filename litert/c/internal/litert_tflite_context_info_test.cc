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

#include "litert/c/internal/litert_tflite_context_info.h"

#include <cstddef>
#include <cstring>
#include <unordered_map>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "tflite/c/common.h"
#include "tflite/core/interpreter.h"
#include "tflite/core/subgraph.h"

// tflite::Interpreter::AddSubgraphs is private; InterpreterTest is the friend
// class TFLite's own tests use to reach it.
namespace tflite {
class InterpreterTest {
 public:
  static void AddSubgraphs(Interpreter& interpreter, int count) {
    interpreter.AddSubgraphs(count);
  }
};
}  // namespace tflite

namespace {

constexpr float kWeights[4] = {1, 2, 3, 4};
constexpr float kOtherWeights[4] = {5, 6, 7, 8};

TfLiteQuantization NoQuantization() {
  TfLiteQuantization quantization;
  std::memset(&quantization, 0, sizeof(quantization));
  return quantization;
}

// Tensor 0 and 1 read the same FlatBuffer buffer (7), tensor 2 another one
// (9), tensor 3 is backed by external buffer 5, tensor 4 is an activation.
void AddTensors(tflite::Subgraph& subgraph) {
  ASSERT_EQ(subgraph.AddTensors(5), kTfLiteOk);
  const auto* weights = reinterpret_cast<const char*>(kWeights);
  const auto* other = reinterpret_cast<const char*>(kOtherWeights);
  ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                0, kTfLiteFloat32, "a", {4}, NoQuantization(), weights,
                sizeof(kWeights), nullptr, nullptr, /*buffer_identifier=*/7),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                1, kTfLiteFloat32, "b", {4}, NoQuantization(), weights,
                sizeof(kWeights), nullptr, nullptr, /*buffer_identifier=*/7),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                2, kTfLiteFloat32, "c", {4}, NoQuantization(), other,
                sizeof(kOtherWeights), nullptr, nullptr,
                /*buffer_identifier=*/9),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                3, kTfLiteFloat32, "d", {4}, NoQuantization(),
                /*is_variable=*/false, /*dims_signature=*/{},
                /*external_buffer_id=*/5),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(4, kTfLiteFloat32, "e", {4},
                                                  NoQuantization()),
            kTfLiteOk);
}

// What a caller rebuilds from the accessor, for comparison with the maps the
// subgraph holds.
void ReadMaps(const LiteRtRuntimeContext& runtime, const TfLiteContext* context,
              std::unordered_map<size_t, size_t>* buffer_ids,
              std::unordered_map<size_t, size_t>* external_ids) {
  for (size_t i = 0; i < context->tensors_size; ++i) {
    size_t buffer_id = 0;
    size_t external_id = 0;
    ASSERT_EQ(runtime.get_tensor_constant_buffer_ids(
                  context, static_cast<int>(i), &buffer_id, &external_id),
              kLiteRtStatusOk);
    if (buffer_id != kTfLiteNoBufferIdentifier) {
      buffer_ids->emplace(i, buffer_id);
    }
    if (external_id != kTfLiteNoBufferIdentifier) {
      external_ids->emplace(i, external_id);
    }
  }
}

TEST(LiteRtTfliteContextInfoTest, RuntimeContextHasTheAccessors) {
  const LiteRtRuntimeContext* runtime = LrtGetRuntimeContext();
  EXPECT_TRUE(LITERT_ABI_HAS_API(runtime, 1, get_tensor_constant_buffer_ids));
  EXPECT_TRUE(LITERT_ABI_HAS_API(runtime, 1, get_subgraph_index_and_name));
  EXPECT_GE(runtime->abi_header.minor_version, 4);
}

TEST(LiteRtTfliteContextInfoTest, BufferIdsAreTheSubgraphs) {
  tflite::Interpreter interpreter;
  tflite::Subgraph& subgraph = interpreter.primary_subgraph();
  AddTensors(subgraph);
  const TfLiteContext* context = subgraph.context();
  const LiteRtRuntimeContext& runtime = *LrtGetRuntimeContext();

  size_t buffer_id = 0;
  size_t external_id = 0;
  ASSERT_EQ(runtime.get_tensor_constant_buffer_ids(context, 0, &buffer_id,
                                                   &external_id),
            kLiteRtStatusOk);
  EXPECT_EQ(buffer_id, 7);
  EXPECT_EQ(external_id, kTfLiteNoBufferIdentifier);
  ASSERT_EQ(runtime.get_tensor_constant_buffer_ids(context, 1, &buffer_id,
                                                   &external_id),
            kLiteRtStatusOk);
  EXPECT_EQ(buffer_id, 7);
  ASSERT_EQ(runtime.get_tensor_constant_buffer_ids(context, 2, &buffer_id,
                                                   &external_id),
            kLiteRtStatusOk);
  EXPECT_EQ(buffer_id, 9);
  ASSERT_EQ(runtime.get_tensor_constant_buffer_ids(context, 3, &buffer_id,
                                                   &external_id),
            kLiteRtStatusOk);
  EXPECT_EQ(buffer_id, kTfLiteNoBufferIdentifier);
  EXPECT_EQ(external_id, 5);
  ASSERT_EQ(runtime.get_tensor_constant_buffer_ids(context, 4, &buffer_id,
                                                   &external_id),
            kLiteRtStatusOk);
  EXPECT_EQ(buffer_id, kTfLiteNoBufferIdentifier);
  EXPECT_EQ(external_id, kTfLiteNoBufferIdentifier);

  std::unordered_map<size_t, size_t> buffer_ids;
  std::unordered_map<size_t, size_t> external_ids;
  ReadMaps(runtime, context, &buffer_ids, &external_ids);
  EXPECT_EQ(buffer_ids, subgraph.GetTensorBufferIdentifiers());
  EXPECT_EQ(external_ids, subgraph.GetExternalTensorBufferIdentifiers());
}

TEST(LiteRtTfliteContextInfoTest, RejectsAnIndexOutOfRange) {
  tflite::Interpreter interpreter;
  tflite::Subgraph& subgraph = interpreter.primary_subgraph();
  AddTensors(subgraph);
  const TfLiteContext* context = subgraph.context();
  size_t buffer_id = 0;
  size_t external_id = 0;
  EXPECT_EQ(LrtGetTensorConstantBufferIds(context, 5, &buffer_id, &external_id),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LrtGetTensorConstantBufferIds(context, -1, &buffer_id, &external_id),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetTensorConstantBufferIds(nullptr, 0, &buffer_id, &external_id),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetTensorConstantBufferIds(context, 0, nullptr, &external_id),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetTensorConstantBufferIds(context, 0, &buffer_id, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  // The largest index in range is accepted.
  EXPECT_EQ(LrtGetTensorConstantBufferIds(context, 4, &buffer_id, &external_id),
            kLiteRtStatusOk);
}

TEST(LiteRtTfliteContextInfoTest, SubgraphIndexAndName) {
  tflite::Interpreter interpreter;
  tflite::InterpreterTest::AddSubgraphs(interpreter, 1);
  tflite::Subgraph* second = interpreter.subgraph(1);
  ASSERT_NE(second, nullptr);
  second->SetName("decode");
  int index = -1;
  const char* name = nullptr;
  ASSERT_EQ(LrtGetSubgraphIndexAndName(second->context(), &index, &name),
            kLiteRtStatusOk);
  EXPECT_EQ(index, 1);
  EXPECT_STREQ(name, "decode");
  ASSERT_EQ(LrtGetSubgraphIndexAndName(interpreter.primary_subgraph().context(),
                                       &index, &name),
            kLiteRtStatusOk);
  EXPECT_EQ(index, 0);
  EXPECT_EQ(LrtGetSubgraphIndexAndName(nullptr, &index, &name),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetSubgraphIndexAndName(second->context(), nullptr, &name),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetSubgraphIndexAndName(second->context(), &index, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

}  // namespace
