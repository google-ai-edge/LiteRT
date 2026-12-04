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

#include "litert/core/model/ops/pack.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/matchers.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

template <typename T>
std::vector<const T*> MakeConstPointers(
    const std::vector<std::vector<T>>& buffers) {
  std::vector<const T*> ptrs;
  ptrs.reserve(buffers.size());
  for (const std::vector<T>& buffer : buffers) {
    ptrs.push_back(buffer.data());
  }
  return ptrs;
}

const int32_t* DataOrNull(const std::vector<int32_t>& dims) {
  return dims.empty() ? nullptr : dims.data();
}

std::unique_ptr<tflite::PackOptionsT> CreatePackOptions(int axis) {
  auto options = std::make_unique<tflite::PackOptionsT>();
  options->axis = axis;
  return options;
}

TEST(PackOpTest, ThreeInputs) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2}, {2}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = CreatePackOptions(0);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferPack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(3, 2));
}

TEST(PackOpTest, ThreeInputsDifferentAxis) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2}, {2}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = CreatePackOptions(1);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferPack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 3));
}

TEST(PackOpTest, ThreeInputsNegativeAxis) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2}, {2}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = CreatePackOptions(-1);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferPack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 3));
}

class TestShapeInferenceContext : public ShapeInferenceContext {
 public:
  explicit TestShapeInferenceContext(
      std::vector<Dims> input_shapes, TflOptions options = {},
      std::vector<std::vector<uint8_t>> input_data = {})
      : input_shapes_(std::move(input_shapes)),
        options_(std::move(options)),
        input_data_(std::move(input_data)) {}

  size_t GetNumInputs() const override { return input_shapes_.size(); }

  size_t GetNumOutputs() const override { return 1; }

  Dims GetInputShape(size_t index) const override {
    if (index >= input_shapes_.size()) return {};
    return input_shapes_[index];
  }

  absl::Span<const uint8_t> GetInputData(size_t index) const override {
    if (index >= input_data_.size()) return {};
    return absl::MakeConstSpan(input_data_[index]);
  }

  LiteRtElementType GetInputElementType(size_t index) const override {
    return kLiteRtElementTypeInt32;
  }

  const TflOptions& GetOptions() const override { return options_; }

  LiteRtOpCode GetOpCode() const override { return kLiteRtOpCodeTflPack; }

  const LiteRtOpT* GetOp() const override { return nullptr; }

 private:
  std::vector<Dims> input_shapes_;
  TflOptions options_;
  std::vector<std::vector<uint8_t>> input_data_;
};

TEST(PackOpTest, StatelessWithTransientData) {
  std::vector<int32_t> val0 = {10};
  std::vector<int32_t> val1 = {20};
  std::vector<int32_t> val2 = {30};
  std::vector<std::vector<uint8_t>> input_data = {
      std::vector<uint8_t>(reinterpret_cast<uint8_t*>(val0.data()),
                           reinterpret_cast<uint8_t*>(val0.data() + 1)),
      std::vector<uint8_t>(reinterpret_cast<uint8_t*>(val1.data()),
                           reinterpret_cast<uint8_t*>(val1.data() + 1)),
      std::vector<uint8_t>(reinterpret_cast<uint8_t*>(val2.data()),
                           reinterpret_cast<uint8_t*>(val2.data() + 1))};

  auto options = CreatePackOptions(0);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();

  TestShapeInferenceContext ctx({{1}, {1}, {1}}, std::move(tfl_options),
                                std::move(input_data));
  InferenceResult result;

  ASSERT_EQ(InferPack(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(3, 1));
  ASSERT_TRUE(result.propagated_data.find(0) != result.propagated_data.end());
  ASSERT_EQ(result.propagated_data[0].size(), 3 * sizeof(int32_t));
  const int32_t* prop_ptr =
      reinterpret_cast<const int32_t*>(result.propagated_data[0].data());
  EXPECT_THAT(std::vector<int32_t>(prop_ptr, prop_ptr + 3),
              ElementsAre(10, 20, 30));
}

TEST(PackOpTest, StatelessMissingDataDoesNotPropagate) {
  auto options = CreatePackOptions(0);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();

  // No static byte buffers provided
  TestShapeInferenceContext ctx({{1}, {1}, {1}}, std::move(tfl_options));
  InferenceResult result;

  ASSERT_EQ(InferPack(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(3, 1));
  EXPECT_TRUE(result.propagated_data.find(0) == result.propagated_data.end());
}

TEST(PackOpTest, StatelessMismatchedShapesFail) {
  auto options = CreatePackOptions(0);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();

  TestShapeInferenceContext ctx({{2}, {3}}, std::move(tfl_options));
  InferenceResult result;

  EXPECT_EQ(InferPack(ctx, result), kLiteRtStatusErrorInvalidArgument);
}

TEST(PackOpTest, AxisOutOfBoundsBaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2}, {2}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = CreatePackOptions(5);  // Out of bounds for rank 1
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  // Must fail shape inference, but on base commit triggers std::vector::insert
  // abort (`SIGABRT`).
  EXPECT_EQ(InferPack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(PackOpTest, ConflictingStaticDimsWithDynamicS0BaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{-1}, {128}, {256}};  // 128 != 256 conflict
  std::vector<Dims> output_shapes(1);

  auto options = CreatePackOptions(0);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  // Must fail shape inference, but on base commit returns kLiteRtStatusOk ({3,
  // -1}).
  EXPECT_EQ(InferPack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(PackOpTest, InterleavingAlongAxis1BaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT s0, s1;
  int32_t d0[] = {10, 20};
  int32_t d1[] = {30, 40};
  SetWeightsFromOwnedBuffer(
      s0.Weights(), OwningBufferRef<uint8_t>(
                        absl::string_view(reinterpret_cast<char*>(d0), 8)));
  SetWeightsFromOwnedBuffer(
      s1.Weights(), OwningBufferRef<uint8_t>(
                        absl::string_view(reinterpret_cast<char*>(d1), 8)));
  s0.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
  s1.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));

  op.Inputs().push_back(&s0);
  op.Inputs().push_back(&s1);

  auto options =
      CreatePackOptions(1);  // Pack along axis 1 -> target shape {2, 2}
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferPack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 2));

  auto options2 = CreatePackOptions(1);
  TflOptions tfl_options2;
  tfl_options2.type = tflite::BuiltinOptions_PackOptions;
  tfl_options2.value = options2.release();

  TestShapeInferenceContext ctx(
      {{2}, {2}}, std::move(tfl_options2),
      {std::vector<uint8_t>(reinterpret_cast<uint8_t*>(d0),
                            reinterpret_cast<uint8_t*>(d0 + 2)),
       std::vector<uint8_t>(reinterpret_cast<uint8_t*>(d1),
                            reinterpret_cast<uint8_t*>(d1 + 2))});
  InferenceResult result;
  ASSERT_EQ(InferPack(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(2, 2));
  ASSERT_TRUE(result.propagated_data.find(0) != result.propagated_data.end());
  const int32_t* res =
      reinterpret_cast<const int32_t*>(result.propagated_data[0].data());
  EXPECT_THAT(std::vector<int32_t>(res, res + 4), ElementsAre(10, 30, 20, 40));
}

TEST(PackOpTest, MismatchedBufferSizesBaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {
      {1}, {2}};  // Buffer lengths differ: 4 bytes vs 8 bytes
  std::vector<Dims> output_shapes(1);

  auto options = CreatePackOptions(0);
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  // Must reject mismatched inputs, but on base commit returns kLiteRtStatusOk
  // ({2, 1}).
  EXPECT_EQ(InferPack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(PackOpTest, RejectsAxisUnderflow) {
  auto options = CreatePackOptions(std::numeric_limits<int32_t>::min());
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_options.value = options.release();

  TestShapeInferenceContext ctx({{2, 3}, {2, 3}}, std::move(tfl_options));
  InferenceResult result;
  EXPECT_EQ(InferPack(ctx, result), kLiteRtStatusErrorInvalidArgument);
}

struct ReferencePackValidCase {
  std::string test_name;
  std::vector<std::vector<int32_t>> inputs;
  std::vector<int32_t> input_dims;
  int32_t axis;
  std::vector<int32_t> expected;
};

using ReferencePackValidTest = ::testing::TestWithParam<ReferencePackValidCase>;

TEST_P(ReferencePackValidTest, PacksInputsAlongAxis) {
  const ReferencePackValidCase& test_case = GetParam();
  const std::vector<const int32_t*> input_ptrs =
      MakeConstPointers(test_case.inputs);
  std::vector<int32_t> out(test_case.expected.size(), -1);

  EXPECT_THAT(
      ReferencePack<int32_t>(input_ptrs, DataOrNull(test_case.input_dims),
                             static_cast<int>(test_case.input_dims.size()),
                             test_case.axis, out.data()),
      IsOk());
  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferencePackValidTests, ReferencePackValidTest,
    ::testing::Values(
        ReferencePackValidCase{"AxisZero",
                               {{1, 2, 3, 4}, {10, 20, 30, 40}},
                               {2, 2},
                               0,
                               {1, 2, 3, 4, 10, 20, 30, 40}},
        ReferencePackValidCase{"AxisMiddle",
                               {{1, 2, 3, 4}, {10, 20, 30, 40}},
                               {2, 2},
                               1,
                               {1, 2, 10, 20, 3, 4, 30, 40}},
        ReferencePackValidCase{"NegativeAxisLast",
                               {{1, 2, 3, 4}, {10, 20, 30, 40}},
                               {2, 2},
                               -1,
                               {1, 10, 2, 20, 3, 30, 4, 40}},
        ReferencePackValidCase{"RankZeroScalars", {{7}, {9}}, {}, 0, {7, 9}},
        ReferencePackValidCase{
            "RankZeroScalarsNegativeAxis", {{7}, {9}}, {}, -1, {7, 9}}),
    [](const ::testing::TestParamInfo<ReferencePackValidCase>& info) {
      return info.param.test_name;
    });

TEST(PackOpTest, ReferencePackNegativeRankLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 4> kA = {1, 2, 3, 4};
  static constexpr std::array<int32_t, 4> kB = {10, 20, 30, 40};
  const std::array<const int32_t*, 2> inputs = {kA.data(), kB.data()};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  std::array<int32_t, 8> out;
  out.fill(-55);

  EXPECT_THAT(ReferencePack<int32_t>(inputs, kDims.data(), /*input_rank=*/-1,
                                     /*axis=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(Eq(-55)));
}

TEST(PackOpTest, ReferencePackInvalidAxisOrNegativeDimLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 4> kA = {1, 2, 3, 4};
  static constexpr std::array<int32_t, 4> kB = {10, 20, 30, 40};
  const std::array<const int32_t*, 2> inputs = {kA.data(), kB.data()};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<int32_t, 2> kNegDims = {-1, 2};
  std::array<int32_t, 8> out;
  out.fill(-55);

  EXPECT_THAT(ReferencePack<int32_t>(inputs, kDims.data(), /*input_rank=*/2,
                                     /*axis=*/5, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferencePack<int32_t>(inputs, kDims.data(), /*input_rank=*/2,
                                     /*axis=*/-4, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferencePack<int32_t>(inputs, /*input_dims=*/nullptr,
                                     /*input_rank=*/0, /*axis=*/1, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferencePack<int32_t>(inputs, /*input_dims=*/nullptr,
                                     /*input_rank=*/0, /*axis=*/-2, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferencePack<int32_t>(inputs, kNegDims.data(), /*input_rank=*/2,
                                     /*axis=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(Eq(-55)));
}

TEST(PackOpTest, ReferencePackOutputByteCountOverflowLeavesUntouched) {
  // Single input = 2^61 int32 elements = 2^63 bytes (fits in size_t), while
  // 2 inputs = 2^62 elements = 2^64 bytes (overflows CheckedByteCount).
  static constexpr std::array<int32_t, 1> kA = {1};
  static constexpr std::array<int32_t, 1> kB = {2};
  const std::array<const int32_t*, 2> inputs = {kA.data(), kB.data()};
  static constexpr std::array<int32_t, 3> kDims = {1 << 30, 1 << 30, 2};
  std::array<int32_t, 8> out;
  out.fill(-55);

  EXPECT_THAT(ReferencePack<int32_t>(inputs, kDims.data(), /*input_rank=*/3,
                                     /*axis=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(Eq(-55)));
}

TEST(PackOpTest, ReferencePackOutputElementCountOverflowLeavesUntouched) {
  // Single input = 2^63 uint8 elements = 2^63 bytes (fits in size_t), while
  // 2 inputs overflow `SafeMultiply(num_elements, num_inputs)`.
  static constexpr std::array<uint8_t, 1> kA = {1};
  static constexpr std::array<uint8_t, 1> kB = {2};
  const std::array<const uint8_t*, 2> inputs = {kA.data(), kB.data()};
  static constexpr std::array<int32_t, 3> kDims = {1 << 30, 1 << 30, 8};
  std::array<uint8_t, 8> out;
  out.fill(55);

  EXPECT_THAT(ReferencePack<uint8_t>(inputs, kDims.data(), /*input_rank=*/3,
                                     /*axis=*/3, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(Eq(55)));
}

TEST(PackOpTest, ReferencePackEmptyTensorIsNoOp) {
  const std::array<const int32_t*, 2> null_inputs = {nullptr, nullptr};
  static constexpr std::array<int32_t, 2> kDims = {0, 2};

  EXPECT_THAT(ReferencePack<int32_t>(null_inputs, kDims.data(),
                                     /*input_rank=*/2, /*axis=*/0,
                                     /*output_data=*/nullptr),
              IsOk());
}

TEST(PackOpTest, ReferencePackEmptyInputsSpanLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  std::array<int32_t, 8> out;
  out.fill(-55);

  EXPECT_THAT(ReferencePack<int32_t>({}, kDims.data(), /*input_rank=*/2,
                                     /*axis=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(Eq(-55)));
}

TEST(PackOpTest, ReferencePackNullInputDimsLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 4> kA = {1, 2, 3, 4};
  static constexpr std::array<int32_t, 4> kB = {10, 20, 30, 40};
  const std::array<const int32_t*, 2> inputs = {kA.data(), kB.data()};
  std::array<int32_t, 8> out;
  out.fill(-55);

  EXPECT_THAT(ReferencePack<int32_t>(inputs, /*input_dims=*/nullptr,
                                     /*input_rank=*/2, /*axis=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(Eq(-55)));
}

TEST(PackOpTest, ReferencePackNullInputElementLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 4> kA = {1, 2, 3, 4};
  const std::array<const int32_t*, 2> inputs = {kA.data(), nullptr};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  std::array<int32_t, 8> out;
  out.fill(-55);

  EXPECT_THAT(ReferencePack<int32_t>(inputs, kDims.data(), /*input_rank=*/2,
                                     /*axis=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(Eq(-55)));
}

TEST(PackOpTest, ReferencePackNullOutputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 4> kA = {1, 2, 3, 4};
  static constexpr std::array<int32_t, 4> kB = {10, 20, 30, 40};
  const std::array<const int32_t*, 2> inputs = {kA.data(), kB.data()};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};

  EXPECT_THAT(ReferencePack<int32_t>(inputs, kDims.data(), /*input_rank=*/2,
                                     /*axis=*/0, /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

}  // namespace
}  // namespace litert::internal
