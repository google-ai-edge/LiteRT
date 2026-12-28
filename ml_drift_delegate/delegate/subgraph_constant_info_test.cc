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

#include "ml_drift_delegate/delegate/subgraph_constant_info.h"

#include <cstddef>
#include <cstring>
#include <unordered_map>

#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_tflite_context_info.h"
#include "litert/c/litert_common.h"
#include "tflite/core/c/common.h"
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

namespace litert::ml_drift {
namespace {

constexpr float kWeights[4] = {1, 2, 3, 4};

TfLiteQuantization NoQuantization() {
  TfLiteQuantization quantization;
  std::memset(&quantization, 0, sizeof(quantization));
  return quantization;
}

// Tensors 0 and 1 read FlatBuffer buffer 7, tensor 2 buffer 9, tensor 3 is
// backed by external buffer 5 and tensor 4 is an activation.
void AddTensors(tflite::Subgraph& subgraph) {
  ASSERT_EQ(subgraph.AddTensors(5), kTfLiteOk);
  const auto* weights = reinterpret_cast<const char*>(kWeights);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                  i, kTfLiteFloat32, "w", {4}, NoQuantization(), weights,
                  sizeof(kWeights), nullptr, nullptr,
                  /*buffer_identifier=*/i < 2 ? 7 : 9),
              kTfLiteOk);
  }
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                3, kTfLiteFloat32, "x", {4}, NoQuantization(),
                /*is_variable=*/false, /*dims_signature=*/{},
                /*external_buffer_id=*/5),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(4, kTfLiteFloat32, "y", {4},
                                                  NoQuantization()),
            kTfLiteOk);
}

// A runtime context table that only has the two subgraph accessors, wired to
// the runtime's implementation.
LiteRtRuntimeContext RuntimeWithAccessors() {
  LiteRtRuntimeContext runtime;
  std::memset(&runtime, 0, sizeof(runtime));
  runtime.abi_header.struct_size = sizeof(LiteRtRuntimeContext);
  runtime.abi_header.major_version = 1;
  runtime.abi_header.minor_version = 4;
  runtime.get_tensor_constant_buffer_ids = LrtGetTensorConstantBufferIds;
  runtime.get_subgraph_index_and_name = LrtGetSubgraphIndexAndName;
  return runtime;
}

// The same table as an older runtime hands it out: version 1.3, the size it
// had before the accessors were appended.
LiteRtRuntimeContext RuntimeBeforeAccessors() {
  LiteRtRuntimeContext runtime = RuntimeWithAccessors();
  runtime.abi_header.minor_version = 3;
  runtime.abi_header.struct_size =
      offsetof(LiteRtRuntimeContext, get_tensor_constant_buffer_ids);
  return runtime;
}

// What GetSubgraphConstantInfoSource gives for a runtime context without the
// accessors: this test is built with the same C++ standard library as the
// code under test.
#if defined(_LIBCPP_VERSION) && !defined(__APPLE__) && !defined(__ANDROID__)
constexpr SubgraphConstantInfoSource kSourceWithoutAccessors =
    SubgraphConstantInfoSource::kNone;
#else
constexpr SubgraphConstantInfoSource kSourceWithoutAccessors =
    SubgraphConstantInfoSource::kSubgraph;
#endif

TEST(SubgraphConstantInfoTest, AccessorGivesTheSubgraphsMaps) {
  tflite::Interpreter interpreter;
  tflite::InterpreterTest::AddSubgraphs(interpreter, 1);
  tflite::Subgraph& subgraph = *interpreter.subgraph(1);
  AddTensors(subgraph);
  subgraph.SetName("decode");

  const LiteRtRuntimeContext runtime = RuntimeWithAccessors();
  ASSERT_EQ(GetSubgraphConstantInfoSource(&runtime),
            SubgraphConstantInfoSource::kRuntimeContext);
  const absl::StatusOr<SubgraphConstantInfo> info =
      ReadSubgraphConstantInfo(&runtime, subgraph.context());
  ASSERT_TRUE(info.ok());
  EXPECT_EQ(info->buffer_ids, subgraph.GetTensorBufferIdentifiers());
  EXPECT_EQ(info->external_buffer_ids,
            subgraph.GetExternalTensorBufferIdentifiers());
  EXPECT_EQ(info->buffer_ids.size(), 3);
  EXPECT_EQ(info->buffer_ids.at(0), 7);
  EXPECT_EQ(info->buffer_ids.at(1), 7);
  EXPECT_EQ(info->buffer_ids.at(2), 9);
  EXPECT_EQ(info->external_buffer_ids.size(), 1);
  EXPECT_EQ(info->external_buffer_ids.at(3), 5);
  EXPECT_EQ(info->subgraph_index, 1);
  EXPECT_EQ(info->subgraph_name, "decode");
}

TEST(SubgraphConstantInfoTest, AccessorAndDirectReadAgree) {
  tflite::Interpreter interpreter;
  AddTensors(*interpreter.subgraph(0));
  const TfLiteContext* context = interpreter.subgraph(0)->context();

  const LiteRtRuntimeContext runtime = RuntimeWithAccessors();
  const absl::StatusOr<SubgraphConstantInfo> through_runtime =
      ReadSubgraphConstantInfo(&runtime, context);
  const absl::StatusOr<SubgraphConstantInfo> direct =
      ReadSubgraphConstantInfo(/*runtime_context=*/nullptr, context);
  ASSERT_TRUE(through_runtime.ok());
  ASSERT_TRUE(direct.ok());
  EXPECT_EQ(through_runtime->buffer_ids, direct->buffer_ids);
  EXPECT_EQ(through_runtime->external_buffer_ids, direct->external_buffer_ids);
  EXPECT_EQ(through_runtime->subgraph_index, direct->subgraph_index);
  EXPECT_EQ(through_runtime->subgraph_name, direct->subgraph_name);
}

// A fake runtime proves the maps come from the accessor and not from reading
// the subgraph: the subgraph records nothing, the accessor reports ids.
LiteRtStatus FakeBufferIds(const TfLiteContext* context, int tensor_index,
                           size_t* buffer_id, size_t* external_buffer_id) {
  *buffer_id = tensor_index == 1 ? 42 : kTfLiteNoBufferIdentifier;
  *external_buffer_id = tensor_index == 2 ? 8 : kTfLiteNoBufferIdentifier;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeIndexAndName(const TfLiteContext* context, int* subgraph_index,
                              const char** name) {
  *subgraph_index = 3;
  *name = "fake";
  return kLiteRtStatusOk;
}

TEST(SubgraphConstantInfoTest, MapsComeFromTheAccessor) {
  tflite::Interpreter interpreter;
  ASSERT_EQ(interpreter.subgraph(0)->AddTensors(3), kTfLiteOk);
  LiteRtRuntimeContext runtime = RuntimeWithAccessors();
  runtime.get_tensor_constant_buffer_ids = FakeBufferIds;
  runtime.get_subgraph_index_and_name = FakeIndexAndName;

  const absl::StatusOr<SubgraphConstantInfo> info =
      ReadSubgraphConstantInfo(&runtime, interpreter.subgraph(0)->context());
  ASSERT_TRUE(info.ok());
  EXPECT_EQ(info->buffer_ids, (std::unordered_map<size_t, size_t>{{1, 42}}));
  EXPECT_EQ(info->external_buffer_ids,
            (std::unordered_map<size_t, size_t>{{2, 8}}));
  EXPECT_EQ(info->subgraph_index, 3);
  EXPECT_EQ(info->subgraph_name, "fake");
}

// The crash this guards against is the delegate reading tflite::Subgraph
// through another C++ standard library's layout. Here `impl_` points at bytes
// that are no Subgraph at all, so any direct read of it would show.
TEST(SubgraphConstantInfoTest, AccessorReadNeverTouchesTheSubgraph) {
  alignas(tflite::Subgraph) unsigned char fake_impl[sizeof(tflite::Subgraph)];
  std::memset(fake_impl, 0xA5, sizeof(fake_impl));
  TfLiteTensor tensors[3] = {};
  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 3;
  context.impl_ = fake_impl;
  LiteRtRuntimeContext runtime = RuntimeWithAccessors();
  runtime.get_tensor_constant_buffer_ids = FakeBufferIds;
  runtime.get_subgraph_index_and_name = FakeIndexAndName;

  const absl::StatusOr<SubgraphConstantInfo> info =
      ReadSubgraphConstantInfo(&runtime, &context);
  ASSERT_TRUE(info.ok());
  EXPECT_EQ(info->buffer_ids, (std::unordered_map<size_t, size_t>{{1, 42}}));
  EXPECT_EQ(info->external_buffer_ids,
            (std::unordered_map<size_t, size_t>{{2, 8}}));
  EXPECT_EQ(info->subgraph_index, 3);
  EXPECT_EQ(info->subgraph_name, "fake");
}

LiteRtStatus FailingBufferIds(const TfLiteContext*, int, size_t*, size_t*) {
  return kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus FailingIndexAndName(const TfLiteContext*, int*, const char**) {
  return kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus IndexWithoutName(const TfLiteContext*, int* subgraph_index,
                              const char** name) {
  *subgraph_index = 2;
  *name = nullptr;
  return kLiteRtStatusOk;
}

TEST(SubgraphConstantInfoTest, AccessorErrorIsAnError) {
  tflite::Interpreter interpreter;
  AddTensors(*interpreter.subgraph(0));
  const TfLiteContext* context = interpreter.subgraph(0)->context();
  LiteRtRuntimeContext failing_ids = RuntimeWithAccessors();
  failing_ids.get_tensor_constant_buffer_ids = FailingBufferIds;
  EXPECT_EQ(ReadSubgraphConstantInfo(&failing_ids, context).status().code(),
            absl::StatusCode::kInternal);
  LiteRtRuntimeContext failing_index = RuntimeWithAccessors();
  failing_index.get_subgraph_index_and_name = FailingIndexAndName;
  EXPECT_EQ(ReadSubgraphConstantInfo(&failing_index, context).status().code(),
            absl::StatusCode::kInternal);
}

TEST(SubgraphConstantInfoTest, NullNameIsAnEmptyName) {
  tflite::Interpreter interpreter;
  AddTensors(*interpreter.subgraph(0));
  LiteRtRuntimeContext runtime = RuntimeWithAccessors();
  runtime.get_subgraph_index_and_name = IndexWithoutName;
  const absl::StatusOr<SubgraphConstantInfo> info =
      ReadSubgraphConstantInfo(&runtime, interpreter.subgraph(0)->context());
  ASSERT_TRUE(info.ok());
  EXPECT_EQ(info->subgraph_index, 2);
  EXPECT_EQ(info->subgraph_name, "");
}

TEST(SubgraphConstantInfoTest, RuntimeWithoutBothAccessorsIsNotUsed) {
  tflite::Interpreter interpreter;
  AddTensors(*interpreter.subgraph(0));
  const TfLiteContext* context = interpreter.subgraph(0)->context();

  // A table that ends before the accessors, one that ends between them,
  // full-size tables with either slot left empty, and another major version.
  // With one accessor missing the other is not called either.
  LiteRtRuntimeContext truncated = RuntimeBeforeAccessors();
  LiteRtRuntimeContext ends_between = RuntimeWithAccessors();
  ends_between.abi_header.struct_size =
      offsetof(LiteRtRuntimeContext, get_subgraph_index_and_name);
  LiteRtRuntimeContext no_buffer_ids = RuntimeWithAccessors();
  no_buffer_ids.get_tensor_constant_buffer_ids = nullptr;
  LiteRtRuntimeContext no_index = RuntimeWithAccessors();
  no_index.get_subgraph_index_and_name = nullptr;
  LiteRtRuntimeContext other_major = RuntimeWithAccessors();
  other_major.abi_header.major_version = 2;
  for (const LiteRtRuntimeContext* runtime :
       {&truncated, &ends_between, &no_buffer_ids, &no_index, &other_major}) {
    ASSERT_EQ(GetSubgraphConstantInfoSource(runtime), kSourceWithoutAccessors);
    const absl::StatusOr<SubgraphConstantInfo> info =
        ReadSubgraphConstantInfo(runtime, context);
    if (kSourceWithoutAccessors == SubgraphConstantInfoSource::kNone) {
      EXPECT_EQ(info.status().code(), absl::StatusCode::kFailedPrecondition);
    } else {
      ASSERT_TRUE(info.ok());
      EXPECT_EQ(info->buffer_ids,
                interpreter.subgraph(0)->GetTensorBufferIdentifiers());
      EXPECT_EQ(info->external_buffer_ids,
                interpreter.subgraph(0)->GetExternalTensorBufferIdentifiers());
    }
  }
}

TEST(SubgraphConstantInfoTest, NoRuntimeReadsTheSubgraph) {
  EXPECT_EQ(GetSubgraphConstantInfoSource(/*runtime_context=*/nullptr),
            SubgraphConstantInfoSource::kSubgraph);
}

TEST(SubgraphConstantInfoTest, NullContextIsNotFound) {
  const LiteRtRuntimeContext runtime = RuntimeWithAccessors();
  EXPECT_EQ(ReadSubgraphConstantInfo(&runtime, nullptr).status().code(),
            absl::StatusCode::kNotFound);
  TfLiteContext no_subgraph = {};
  EXPECT_EQ(ReadSubgraphConstantInfo(&runtime, &no_subgraph).status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(ReadSubgraphConstantInfo(/*runtime_context=*/nullptr, &no_subgraph)
                .status()
                .code(),
            absl::StatusCode::kNotFound);
}

}  // namespace
}  // namespace litert::ml_drift
