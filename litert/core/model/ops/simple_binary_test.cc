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

#include "litert/core/model/ops/simple_binary.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/reference_numeric_utils.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"
#include "litert/test/matchers.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert::internal {
namespace {

// Synthetic 16-bit float with bitwise `operator==` (like `bf16_t`) to verify
// comparison kernels evaluate custom floats under IEEE-754 float semantics.
struct FakeBf16 {
  uint16_t bits = 0;

  constexpr FakeBf16() = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeBf16(float value) : bits(Encode(value)) {}
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator float() const { return Decode(bits); }

  friend bool operator==(FakeBf16 lhs, FakeBf16 rhs) {
    return lhs.bits == rhs.bits;
  }

  static uint16_t Encode(float value) {
    uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    return static_cast<uint16_t>(raw >> 16);
  }

  static float Decode(uint16_t encoded) {
    const uint32_t raw = static_cast<uint32_t>(encoded) << 16;
    float value = 0.0f;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
  }
};

}  // namespace

template <>
struct IsFloatingPoint<FakeBf16> : std::true_type {};

namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

TEST(SimpleBinaryOpTest, EqualBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, EqualDynamic) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{-1, 128}, {1, 128}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(-1, 128));
}

TEST(SimpleBinaryOpTest, AddBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);

  // We are testing InferAdd which is now part of simple_binary.h
  ASSERT_EQ(InferAdd(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, DivBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferDiv(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, MulBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferMul(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, SubBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferSub(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, FloorModSameShape) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 630, 2}, {1, 630, 2}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 630, 2));
}

TEST(SimpleBinaryOpTest, FloorModBroadcastScalarAndRank2) {
  LiteRtOpT op;
  {
    std::vector<Dims> input_shapes = {{1, 630, 2}, {}};
    std::vector<Dims> output_shapes(1);
    ASSERT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusOk);
    EXPECT_THAT(output_shapes[0], ElementsAre(1, 630, 2));
  }
  {
    std::vector<Dims> input_shapes = {{1, 630, 2}, {1, 1}};
    std::vector<Dims> output_shapes(1);
    ASSERT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusOk);
    EXPECT_THAT(output_shapes[0], ElementsAre(1, 630, 2));
  }
}

TEST(SimpleBinaryOpTest, FloorModIncompatibleShapesFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 630, 2}, {1, 5, 3}};
  std::vector<Dims> output_shapes(1);
  EXPECT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SimpleBinaryOpTest, ReferenceAddWithActivation) {
  static constexpr std::array<float, 3> kA = {1.0f, -5.0f, 10.0f};
  static constexpr std::array<float, 3> kB = {2.0f, 2.0f, 2.0f};
  static constexpr std::array<int32_t, 1> kDims = {3};
  std::array<float, 3> out = {};

  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1,
                           tflite::ActivationFunctionType_RELU6),
              IsOk());

  EXPECT_THAT(out, ElementsAre(3.0f, 0.0f, 6.0f));
}

TEST(SimpleBinaryOpTest, ReferenceSubBroadcast) {
  static constexpr std::array<float, 2> kA = {10.0f, 20.0f};
  static constexpr std::array<float, 1> kB = {1.0f};
  static constexpr std::array<int32_t, 1> kADims = {2};
  static constexpr std::array<int32_t, 1> kBDims = {1};
  static constexpr std::array<int32_t, 1> kOutDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceSub(kA.data(), kADims.data(), 1, kB.data(),
                           kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(9.0f, 19.0f));
}

TEST(SimpleBinaryOpTest, ReferenceMul) {
  static constexpr std::array<float, 2> kA = {2.0f, 3.0f};
  static constexpr std::array<float, 2> kB = {4.0f, 5.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceMul(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(8.0f, 15.0f));
}

TEST(SimpleBinaryOpTest, ReferenceDiv) {
  static constexpr std::array<float, 2> kA = {10.0f, 20.0f};
  static constexpr std::array<float, 2> kB = {2.0f, 4.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceDiv(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(5.0f, 5.0f));
}

TEST(SimpleBinaryOpTest, ReferencePow) {
  static constexpr std::array<float, 2> kA = {2.0f, 3.0f};
  static constexpr std::array<float, 2> kB = {3.0f, 2.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferencePow(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(8.0f, 9.0f));
}

TEST(SimpleBinaryOpTest, ReferenceComparisonsBroadcast) {
  static constexpr std::array<float, 3> kA = {1.0f, 2.0f, 3.0f};
  static constexpr std::array<float, 1> kB = {2.0f};
  static constexpr std::array<int32_t, 1> kADims = {3};
  static constexpr std::array<int32_t, 1> kBDims = {1};
  static constexpr std::array<int32_t, 1> kOutDims = {3};
  std::array<bool, 3> out = {false, false, false};

  EXPECT_THAT(ReferenceEqual(kA.data(), kADims.data(), 1, kB.data(),
                             kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, true, false));

  out.fill(false);
  EXPECT_THAT(
      ReferenceNotEqual(kA.data(), kADims.data(), 1, kB.data(), kBDims.data(),
                        1, out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, true));

  out.fill(false);
  EXPECT_THAT(
      ReferenceGreater(kA.data(), kADims.data(), 1, kB.data(), kBDims.data(), 1,
                       out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(false, false, true));

  out.fill(false);
  EXPECT_THAT(
      ReferenceGreaterEqual(kA.data(), kADims.data(), 1, kB.data(),
                            kBDims.data(), 1, out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(false, true, true));

  out.fill(false);
  EXPECT_THAT(ReferenceLess(kA.data(), kADims.data(), 1, kB.data(),
                            kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, false));

  out.fill(false);
  EXPECT_THAT(
      ReferenceLessEqual(kA.data(), kADims.data(), 1, kB.data(), kBDims.data(),
                         1, out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(true, true, false));
}

TEST(SimpleBinaryOpTest, EqualInvalidOutputsFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(2);  // Invalid number of outputs

  EXPECT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SimpleBinaryOpTest, EqualInvalidInputsFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {
      {1, 2, 3}};  // Invalid number of inputs (needs 2)
  std::vector<Dims> output_shapes(1);

  EXPECT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

struct EmptyBinaryCase {
  std::string test_name;
  std::vector<int32_t> a_dims;
  std::vector<int32_t> b_dims;
  std::vector<int32_t> out_dims;
  tflite::ActivationFunctionType faf = tflite::ActivationFunctionType_NONE;
};

using ReferenceBinaryEmptyTest = ::testing::TestWithParam<EmptyBinaryCase>;

TEST_P(ReferenceBinaryEmptyTest, EmptyShapesWithNullBuffersSucceed) {
  const EmptyBinaryCase& test_case = GetParam();

  EXPECT_THAT(
      ReferenceAdd(/*a_data=*/nullptr, test_case.a_dims.data(),
                   static_cast<int>(test_case.a_dims.size()),
                   /*b_data=*/nullptr, test_case.b_dims.data(),
                   static_cast<int>(test_case.b_dims.size()),
                   /*output_data=*/nullptr, test_case.out_dims.data(),
                   static_cast<int>(test_case.out_dims.size()), test_case.faf),
      IsOk());
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceBinaryEmptyTests, ReferenceBinaryEmptyTest,
    ::testing::Values(
        EmptyBinaryCase{.test_name = "BothEmpty1DWithRelu",
                        .a_dims = {0},
                        .b_dims = {0},
                        .out_dims = {0},
                        .faf = tflite::ActivationFunctionType_RELU},
        EmptyBinaryCase{.test_name = "EmptyAndSingleton1D",
                        .a_dims = {0},
                        .b_dims = {1},
                        .out_dims = {0}},
        EmptyBinaryCase{.test_name = "EmptyBroadcast2D",
                        .a_dims = {2, 0},
                        .b_dims = {1, 0},
                        .out_dims = {2, 0}}),
    [](const ::testing::TestParamInfo<EmptyBinaryCase>& info) {
      return info.param.test_name;
    });

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericRejectsIncompatibleOutputShape) {
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 1> kB = {3.0f};
  static constexpr std::array<int32_t, 1> kADims = {2};
  static constexpr std::array<int32_t, 1> kBDims = {1};
  static constexpr std::array<int32_t, 1> kOutDims = {3};
  std::array<float, 3> out = {-7.0f, -7.0f, -7.0f};

  EXPECT_THAT(ReferenceAdd(kA.data(), kADims.data(), 1, kB.data(),
                           kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-7.0f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericSupportsRankZeroScalar) {
  static constexpr std::array<float, 1> kA = {3.5f};
  static constexpr std::array<float, 1> kB = {1.5f};
  std::array<float, 1> out = {-1.0f};

  EXPECT_THAT(ReferenceAdd(kA.data(), /*a_dims=*/nullptr, /*a_rank=*/0,
                           kB.data(), /*b_dims=*/nullptr, /*b_rank=*/0,
                           out.data(), /*output_dims=*/nullptr, /*rank=*/0),
              IsOk());
  EXPECT_THAT(out, ElementsAre(5.0f));

  out.fill(-1.0f);
  EXPECT_THAT((ReferenceBinaryGeneric<float, float, float>(
                  ConstTensorView<float>{kA, /*dims=*/{}},
                  ConstTensorView<float>{kB, /*dims=*/{}},
                  TensorView<float>{absl::MakeSpan(out), /*dims=*/{}},
                  std::minus<float>())),
              IsOk());
  EXPECT_THAT(out, ElementsAre(2.0f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericSupportsHighRankAboveEight) {
  static constexpr std::array<int32_t, 9> kDims = {1, 1, 1, 1, 1, 1, 1, 1, 2};
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 2> kB = {10.0f, 20.0f};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 9, kB.data(), kDims.data(),
                           9, out.data(), kDims.data(), 9),
              IsOk());
  EXPECT_THAT(out, ElementsAre(11.0f, 22.0f));
}

TEST(SimpleBinaryOpTest,
     ReferenceBinaryGenericAsymmetricSubPreservesOperandOrder) {
  // [2,1,4] - [1,3,1] -> [2,3,4].
  static constexpr std::array<int32_t, 3> kADims = {2, 1, 4};
  static constexpr std::array<int32_t, 3> kBDims = {1, 3, 1};
  static constexpr std::array<int32_t, 3> kOutDims = {2, 3, 4};
  static constexpr std::array<float, 8> kA = {10,  20,  30,  40,
                                              100, 200, 300, 400};
  static constexpr std::array<float, 3> kB = {1, 2, 3};
  std::array<float, 24> out = {};

  EXPECT_THAT(ReferenceSub(kA.data(), kADims.data(), 3, kB.data(),
                           kBDims.data(), 3, out.data(), kOutDims.data(), 3),
              IsOk());
  EXPECT_THAT(out,
              ElementsAre(9, 19, 29, 39, 8, 18, 28, 38, 7, 17, 27, 37, 99, 199,
                          299, 399, 98, 198, 298, 398, 97, 197, 297, 397));
}

TEST(SimpleBinaryOpTest,
     ReferenceBinaryGenericTensorViewBroadcastsDistinctTypes) {
  // [2,1,2] (int16_t) and [1,2,1] (int32_t) -> [2,2,2] (float).
  static constexpr std::array<int32_t, 3> kADims = {2, 1, 2};
  static constexpr std::array<int32_t, 3> kBDims = {1, 2, 1};
  static constexpr std::array<int32_t, 3> kOutDims = {2, 2, 2};
  static constexpr std::array<int16_t, 4> kA = {1, 2, 10, 20};
  static constexpr std::array<int32_t, 2> kB = {1, 3};
  std::array<float, 8> out = {};

  EXPECT_THAT((ReferenceBinaryGeneric<int16_t, int32_t, float>(
                  ConstTensorView<int16_t>{kA, kADims},
                  ConstTensorView<int32_t>{kB, kBDims},
                  TensorView<float>{absl::MakeSpan(out), kOutDims},
                  [](int16_t lhs, int32_t rhs) {
                    return static_cast<float>(lhs) +
                           static_cast<float>(rhs) * 0.5f;
                  })),
              IsOk());
  EXPECT_THAT(out,
              ElementsAre(1.5f, 2.5f, 2.5f, 3.5f, 10.5f, 20.5f, 11.5f, 21.5f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericEmptyNeverInvokesCallback) {
  static constexpr std::array<int32_t, 2> kADims = {2, 0};
  static constexpr std::array<int32_t, 2> kBDims = {1, 1};
  static constexpr std::array<int32_t, 2> kOutDims = {2, 0};
  static constexpr std::array<float, 1> kBVal = {1.0f};
  int call_count = 0;

  EXPECT_THAT((ReferenceBinaryGeneric<float, float, float>(
                  ConstTensorView<float>{absl::Span<const float>(), kADims},
                  ConstTensorView<float>{kBVal, kBDims},
                  TensorView<float>{absl::Span<float>(), kOutDims},
                  [&](float x, float y) {
                    ++call_count;
                    return x + y;
                  })),
              IsOk());
  EXPECT_EQ(call_count, 0);
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericRejectsOverExpandedOutput) {
  static constexpr std::array<int32_t, 1> kOneDim = {1};
  static constexpr std::array<int32_t, 2> kTargetDims = {2, 3};
  static constexpr std::array<float, 1> kA = {1.0f};
  static constexpr std::array<float, 1> kB = {2.0f};
  std::array<float, 6> out;
  out.fill(-3.0f);

  EXPECT_THAT(
      ReferenceAdd(kA.data(), kOneDim.data(), 1, kB.data(), kOneDim.data(), 1,
                   out.data(), kTargetDims.data(), 2),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-3.0f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericRejectsUndersizedSpans) {
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<float, 4> kA = {1.0f, 2.0f, 3.0f, 4.0f};
  static constexpr std::array<float, 4> kB = {5.0f, 6.0f, 7.0f, 8.0f};
  std::array<float, 4> out = {-1.0f, -1.0f, -1.0f, -1.0f};

  EXPECT_THAT(
      (ReferenceBinaryGeneric<float, float, float>(
          ConstTensorView<float>{absl::MakeConstSpan(kA).first(3), kDims},
          ConstTensorView<float>{kB, kDims},
          TensorView<float>{absl::MakeSpan(out), kDims}, std::plus<float>())),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      (ReferenceBinaryGeneric<float, float, float>(
          ConstTensorView<float>{kA, kDims},
          ConstTensorView<float>{absl::MakeConstSpan(kB).first(3), kDims},
          TensorView<float>{absl::MakeSpan(out), kDims}, std::plus<float>())),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      (ReferenceBinaryGeneric<float, float, float>(
          ConstTensorView<float>{kA, kDims}, ConstTensorView<float>{kB, kDims},
          TensorView<float>{absl::MakeSpan(out).first(3), kDims},
          std::plus<float>())),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-1.0f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryRawPointersRejectInvalidRankAndNulls) {
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 2> kB = {3.0f, 4.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  static constexpr std::array<int32_t, 1> kBadDims = {3};
  std::array<float, 2> out = {-7.0f, -7.0f};

  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), /*a_rank=*/-1, kB.data(),
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           /*b_rank=*/-1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), /*rank=*/-1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), /*a_dims=*/nullptr, 1, kB.data(),
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(/*a_data=*/nullptr, kDims.data(), 1, kB.data(),
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, /*b_data=*/nullptr,
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, /*output_data=*/nullptr, kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceSub(kA.data(), kDims.data(), 1, kB.data(),
                           kBadDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-7.0f));
}

TEST(SimpleBinaryOpTest, FakeBf16OperatorEqualsIsBitwise) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(FakeBf16(-0.0f) == FakeBf16(0.0f));
  EXPECT_TRUE(FakeBf16(qnan) == FakeBf16(qnan));
}

TEST(SimpleBinaryOpTest, ReferenceComparisonsUseIeeeSemanticsForCustomFloat) {
  static constexpr std::array<int32_t, 1> kDims = {3};
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const std::array<FakeBf16, 3> a = {FakeBf16(-0.0f), FakeBf16(qnan),
                                     FakeBf16(1.0f)};
  const std::array<FakeBf16, 3> b = {FakeBf16(0.0f), FakeBf16(qnan),
                                     FakeBf16(2.0f)};

  std::array<bool, 3> out = {false, true, true};
  EXPECT_THAT(ReferenceEqual(a.data(), kDims.data(), 1, b.data(), kDims.data(),
                             1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, false));

  out = {true, false, false};
  EXPECT_THAT(ReferenceNotEqual(a.data(), kDims.data(), 1, b.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, true, true));

  out = {true, true, true};
  EXPECT_THAT(ReferenceGreater(a.data(), kDims.data(), 1, b.data(),
                               kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, false, false));

  out = {false, true, true};
  EXPECT_THAT(
      ReferenceGreaterEqual(a.data(), kDims.data(), 1, b.data(), kDims.data(),
                            1, out.data(), kDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, false));

  out = {true, true, false};
  EXPECT_THAT(ReferenceLess(a.data(), kDims.data(), 1, b.data(), kDims.data(),
                            1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, false, true));

  out = {false, true, false};
  EXPECT_THAT(ReferenceLessEqual(a.data(), kDims.data(), 1, b.data(),
                                 kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, true));
}

}  // namespace
}  // namespace litert::internal
