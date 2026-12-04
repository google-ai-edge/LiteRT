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

#include "litert/core/model/ops/fill.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/core/model/ops/test_util.h"
#include "litert/core/model/shape_inference_types.h"

namespace litert::internal {
namespace {

using TensorData = MockShapeInferenceContext::TensorData;

constexpr LiteRtElementType kF32 = kLiteRtElementTypeFloat32;
constexpr LiteRtElementType kI32 = kLiteRtElementTypeInt32;
constexpr LiteRtElementType kI64 = kLiteRtElementTypeInt64;

TensorData ScalarF32() { return {{}, {}, kF32}; }

TEST(FillOpTest, ValidShapes) {
  struct Case {
    const char* name;
    TensorData dims;
    Dims expected;
  };
  const std::vector<Case> cases = {
      {"StaticInt32", MakeTensorData<int32_t>({3}, {2, 4, 8}, kI32), {2, 4, 8}},
      {"StaticInt64", MakeTensorData<int64_t>({2}, {3, 5}, kI64), {3, 5}},
      {"EmptyDimsScalar", {{0}, {}, kI32}, {}},
      {"DynamicKnownRank", {{3}, {}, kI32}, {-1, -1, -1}},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(kLiteRtOpCodeTflFill, {tc.dims, ScalarF32()});
    InferenceResult result;
    ASSERT_EQ(InferFill(ctx, result), kLiteRtStatusOk);
    ASSERT_EQ(result.output_shapes.size(), 1);
    EXPECT_EQ(result.output_shapes[0], tc.expected);
  }
}

TEST(FillOpTest, DynamicRankReturnsUnsupported) {
  MockShapeInferenceContext ctx(kLiteRtOpCodeTflFill,
                                {{{-1}, {}, kI32}, ScalarF32()});
  InferenceResult result;
  EXPECT_EQ(InferFill(ctx, result), kLiteRtStatusErrorUnsupported);
}

TEST(FillOpTest, RejectsInvalidInputs) {
  const int64_t kOverflow =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
  struct Case {
    const char* name;
    std::vector<TensorData> inputs;
    size_t num_outputs = 1;
  };
  const std::vector<Case> cases = {
      {"NegativeDims",
       {MakeTensorData<int32_t>({2}, {2, -1}, kI32), ScalarF32()}},
      {"Int64Overflow",
       {MakeTensorData<int64_t>({1}, {kOverflow}, kI64), ScalarF32()}},
      {"NonScalarValue",
       {MakeTensorData<int32_t>({2}, {2, 3}, kI32), {{1}, {}, kF32}}},
      {"Rank2Dims", {{{2, 1}, {}, kI32}, ScalarF32()}},
      {"ExceedingMaxRank",
       {{{LITERT_TENSOR_MAX_RANK + 1}, {}, kI32}, ScalarF32()}},
      {"MissingInput", {MakeTensorData<int32_t>({1}, {2}, kI32)}},
      {"ZeroOutputs",
       {MakeTensorData<int32_t>({1}, {2}, kI32), ScalarF32()},
       0},
      {"StaticFloatDims",
       {MakeTensorData<float>({2}, {2.0f, 3.0f}, kF32), ScalarF32()}},
      {"DynamicFloatDims", {{{2}, {}, kF32}, ScalarF32()}},
      {"StaticNegDimsShape",
       {MakeTensorData<int32_t>({-2}, {2, 3}, kI32), ScalarF32()}},
      {"DynamicNegDimsShape", {{{-2}, {}, kI32}, ScalarF32()}},
      {"MismatchedLen",
       {MakeTensorData<int32_t>({3}, {2, 4}, kI32), ScalarF32()}},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(kLiteRtOpCodeTflFill, tc.inputs, {},
                                  tc.num_outputs);
    InferenceResult result;
    EXPECT_EQ(InferFill(ctx, result), kLiteRtStatusErrorInvalidArgument);
  }
}

}  // namespace
}  // namespace litert::internal
