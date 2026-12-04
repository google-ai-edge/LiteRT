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

#include "litert/core/model/ops/spatial.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/reference_numeric_utils.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/matchers.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

struct FakeHalf {
  uint16_t bits = 0;

  constexpr FakeHalf() = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeHalf(float value) : bits(Encode(value)) {}
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeHalf(int value) : bits(Encode(static_cast<float>(value))) {}
  explicit operator float() const { return Decode(bits); }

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
struct IsFloatingPoint<FakeHalf> : std::true_type {};

namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

TEST(SpatialOpTest, ResizeOpStaticSize) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  int32_t size_data[] = {25, 25};
  SetWeightsFromOwnedBuffer(
      size_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(size_data),
                               sizeof(size_data)));

  ASSERT_EQ(InferResizeOp(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 25, 25, 3));
}

TEST(SpatialOpTest, ResizeOpDynamicSize) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  ASSERT_EQ(InferResizeOp(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_EQ(output_shapes[0].size(), 4);
  EXPECT_EQ(output_shapes[0][0], 1);
  EXPECT_EQ(output_shapes[0][1], -1);
  EXPECT_EQ(output_shapes[0][2], -1);
  EXPECT_EQ(output_shapes[0][3], 3);
}

TEST(SpatialOpTest, ResizeOpInvalidRank) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  EXPECT_EQ(InferResizeOp(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, ResizeBilinearStaticSize) {
  LiteRtOpT op;
  // Input 0: Image [1, 10, 10, 3]
  // Input 1: Size [2] (Height=20, Width=20) - Constant
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  // Setup constant size tensor
  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  int32_t size_data[] = {20, 20};
  SetWeightsFromOwnedBuffer(
      size_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(size_data),
                               sizeof(size_data)));

  ASSERT_EQ(
      InferResizeBilinear(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 20, 20, 3));
}

TEST(SpatialOpTest, ResizeNearestNeighborStaticSize) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  int32_t size_data[] = {30, 30};
  SetWeightsFromOwnedBuffer(
      size_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(size_data),
                               sizeof(size_data)));

  ASSERT_EQ(InferResizeNearestNeighbor(op, absl::MakeSpan(input_shapes),
                                       output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 30, 30, 3));
}

TEST(SpatialOpTest, ResizeBilinearDynamicSize) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  // Size tensor is dynamic (empty/no buffer)
  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  ASSERT_EQ(
      InferResizeBilinear(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusOk);

  // Check rank and known dimensions
  EXPECT_EQ(output_shapes[0].size(), 4);
  EXPECT_EQ(output_shapes[0][0], 1);
  EXPECT_EQ(output_shapes[0][1], -1);  // Height unknown
  EXPECT_EQ(output_shapes[0][2], -1);  // Width unknown
  EXPECT_EQ(output_shapes[0][3], 3);
}

TEST(SpatialOpTest, ResizeBilinearInvalidRank) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  EXPECT_EQ(
      InferResizeBilinear(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, ResizeNearestNeighborDynamicSize) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  // Size tensor is dynamic (empty/no buffer)
  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  ASSERT_EQ(InferResizeNearestNeighbor(op, absl::MakeSpan(input_shapes),
                                       output_shapes),
            kLiteRtStatusOk);

  // Check rank and known dimensions
  EXPECT_EQ(output_shapes[0].size(), 4);
  EXPECT_EQ(output_shapes[0][0], 1);
  EXPECT_EQ(output_shapes[0][1], -1);  // Height unknown
  EXPECT_EQ(output_shapes[0][2], -1);  // Width unknown
  EXPECT_EQ(output_shapes[0][3], 3);
}

TEST(SpatialOpTest, ResizeNearestNeighborInvalidRank) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&size_tensor);

  EXPECT_EQ(InferResizeNearestNeighbor(op, absl::MakeSpan(input_shapes),
                                       output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

LiteRtOpT MakeDepthToSpaceOp(int32_t block_size) {
  LiteRtOpT op;
  auto options = std::make_unique<tflite::DepthToSpaceOptionsT>();
  options->block_size = block_size;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_DepthToSpaceOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));
  return op;
}

LiteRtOpT MakeSpaceToDepthOp(int32_t block_size) {
  LiteRtOpT op;
  auto options = std::make_unique<tflite::SpaceToDepthOptionsT>();
  options->block_size = block_size;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_SpaceToDepthOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));
  return op;
}

template <typename T>
std::vector<uint8_t> ToBytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

TEST(SpatialOpTest, DepthToSpace) {
  LiteRtOpT op = MakeDepthToSpaceOp(2);
  std::vector<Dims> input_shapes = {{1, 10, 10, 12}};  // Depth 12
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferDepthToSpace(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 20, 20, 3));
}

TEST(SpatialOpTest, DepthToSpaceInvalidRank) {
  LiteRtOpT op = MakeDepthToSpaceOp(2);
  std::vector<Dims> input_shapes = {{1, 10, 10}};  // Rank 3
  std::vector<Dims> output_shapes(1);

  EXPECT_EQ(InferDepthToSpace(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, DepthToSpaceInvalidDepth) {
  LiteRtOpT op = MakeDepthToSpaceOp(2);
  std::vector<Dims> input_shapes = {
      {1, 10, 10, 10}};  // Depth 10 is not divisible by 2x2
  std::vector<Dims> output_shapes(1);

  EXPECT_EQ(InferDepthToSpace(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToDepth) {
  LiteRtOpT op = MakeSpaceToDepthOp(2);
  // Input [1, 10, 10, 3] (Depth 3)
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSpaceToDepth(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 5, 5, 12));
}

TEST(SpatialOpTest, SpaceToDepthInvalidRank) {
  LiteRtOpT op = MakeSpaceToDepthOp(2);
  std::vector<Dims> input_shapes = {{1, 10, 10}};  // Rank 3
  std::vector<Dims> output_shapes(1);

  EXPECT_EQ(InferSpaceToDepth(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToDepthInvalidSpatialDim) {
  LiteRtOpT op = MakeSpaceToDepthOp(2);
  std::vector<Dims> input_shapes = {
      {1, 10, 11, 3}};  // Width 11 not divisible by 2
  std::vector<Dims> output_shapes(1);

  EXPECT_EQ(InferSpaceToDepth(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

class SpatialTestShapeInferenceContext : public ShapeInferenceContext {
 public:
  explicit SpatialTestShapeInferenceContext(
      LiteRtOpCode op_code, std::vector<Dims> input_shapes,
      std::vector<std::vector<uint8_t>> input_data = {})
      : op_code_(op_code),
        input_shapes_(std::move(input_shapes)),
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

  const TflOptions& GetOptions() const override { return options_; }

  LiteRtOpCode GetOpCode() const override { return op_code_; }

 private:
  LiteRtOpCode op_code_;
  std::vector<Dims> input_shapes_;
  TflOptions options_;
  std::vector<std::vector<uint8_t>> input_data_;
};

TEST(SpatialOpTest, SpaceToBatchNdStatic) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> paddings = {0, 0};
  std::vector<uint8_t> padding_bytes(2 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 100, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, padding_bytes});
  InferenceResult result;
  ASSERT_EQ(InferSpaceToBatchNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(2, 50, 32));
}

TEST(SpatialOpTest, SpaceToBatchNdStatic4D) {
  std::vector<int32_t> block_shape = {2, 2};
  std::vector<uint8_t> block_bytes(2 * sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), 2 * sizeof(int32_t));

  std::vector<int32_t> paddings = {1, 1, 0, 0};
  std::vector<uint8_t> padding_bytes(4 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 4 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 10, 3}, {2}, {2, 2}},
                                       {{}, block_bytes, padding_bytes});
  InferenceResult result;
  ASSERT_EQ(InferSpaceToBatchNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(4, 6, 5, 3));
}

TEST(SpatialOpTest, SpaceToBatchNdDynamicBatch) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> paddings = {0, 0};
  std::vector<uint8_t> padding_bytes(2 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{-1, 100, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, padding_bytes});
  InferenceResult result;
  ASSERT_EQ(InferSpaceToBatchNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(-1, 50, 32));
}

TEST(SpatialOpTest, SpaceToBatchNdDynamicParameters) {
  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 100, 32}, {1}, {1, 2}},
                                       {{}, {}, {}});
  InferenceResult result;
  ASSERT_EQ(InferSpaceToBatchNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(-1, -1, 32));
}

TEST(SpatialOpTest, SpaceToBatchNdInvalidRank) {
  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{100, 32}, {1}, {1, 2}}, {{}, {}, {}});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToBatchNdNonDivisible) {
  std::vector<int32_t> block_shape = {3};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> paddings = {0, 0};
  std::vector<uint8_t> padding_bytes(2 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 3}, {1}, {1, 2}},
                                       {{}, block_bytes, padding_bytes});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToBatchNdZeroBlockSize) {
  std::vector<int32_t> block_shape = {0};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> paddings = {0, 0};
  std::vector<uint8_t> padding_bytes(2 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 3}, {1}, {1, 2}},
                                       {{}, block_bytes, padding_bytes});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToBatchNdNegativeBlockSize) {
  std::vector<int32_t> block_shape = {-2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> paddings = {0, 0};
  std::vector<uint8_t> padding_bytes(2 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 3}, {1}, {1, 2}},
                                       {{}, block_bytes, padding_bytes});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToBatchNdNegativePadding) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> paddings = {-1, 0};
  std::vector<uint8_t> padding_bytes(2 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 3}, {1}, {1, 2}},
                                       {{}, block_bytes, padding_bytes});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToBatchNdInvalidBlockShapeRank) {
  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 3}, {1, 2}, {1, 2}},
                                       {{}, {}, {}});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToBatchNdInvalidPaddingsRank) {
  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 3}, {1}, {1, 3}}, {{}, {}, {}});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, SpaceToBatchNdInvalidBufferBytes) {
  std::vector<uint8_t> invalid_bytes = {1, 2, 3};
  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflSpaceToBatchNd,
                                       {{1, 10, 3}, {1}, {1, 2}},
                                       {{}, invalid_bytes, {}});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(SpatialOpTest, SpaceToBatchNdBatchOverflow) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> paddings = {0, 0};
  std::vector<uint8_t> padding_bytes(2 * sizeof(int32_t));
  std::memcpy(padding_bytes.data(), paddings.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(
      kLiteRtOpCodeTflSpaceToBatchNd,
      {{INT32_MAX / 2 + 10, 10, 3}, {1}, {1, 2}},
      {{}, block_bytes, padding_bytes});
  InferenceResult result;
  EXPECT_EQ(InferSpaceToBatchNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdStatic) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> crops = {0, 0};
  std::vector<uint8_t> crop_bytes(2 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{2, 50, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  ASSERT_EQ(InferBatchToSpaceNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(1, 100, 32));
}

TEST(SpatialOpTest, BatchToSpaceNdStatic4D) {
  std::vector<int32_t> block_shape = {2, 2};
  std::vector<uint8_t> block_bytes(2 * sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), 2 * sizeof(int32_t));

  std::vector<int32_t> crops = {1, 1, 0, 0};
  std::vector<uint8_t> crop_bytes(4 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 4 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{4, 6, 5, 3}, {2}, {2, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  ASSERT_EQ(InferBatchToSpaceNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(1, 10, 10, 3));
}

TEST(SpatialOpTest, BatchToSpaceNdDynamicBatch) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> crops = {0, 0};
  std::vector<uint8_t> crop_bytes(2 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{-1, 50, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  ASSERT_EQ(InferBatchToSpaceNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(-1, 100, 32));
}

TEST(SpatialOpTest, BatchToSpaceNdDynamicParameters) {
  SpatialTestShapeInferenceContext ctx(
      kLiteRtOpCodeTflBatchToSpaceNd, {{2, 50, 32}, {1}, {1, 2}}, {{}, {}, {}});
  InferenceResult result;
  ASSERT_EQ(InferBatchToSpaceNd(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(-1, -1, 32));
}

TEST(SpatialOpTest, BatchToSpaceNdNonDivisibleBatch) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> crops = {0, 0};
  std::vector<uint8_t> crop_bytes(2 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{3, 50, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdZeroBlockSize) {
  std::vector<int32_t> block_shape = {0};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> crops = {0, 0};
  std::vector<uint8_t> crop_bytes(2 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{2, 50, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdNegativeBlockSize) {
  std::vector<int32_t> block_shape = {-2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> crops = {0, 0};
  std::vector<uint8_t> crop_bytes(2 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{2, 50, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdNegativeCrop) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> crops = {-1, 0};
  std::vector<uint8_t> crop_bytes(2 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{2, 50, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdNegativeOutputDim) {
  std::vector<int32_t> block_shape = {2};
  std::vector<uint8_t> block_bytes(sizeof(int32_t));
  std::memcpy(block_bytes.data(), block_shape.data(), sizeof(int32_t));

  std::vector<int32_t> crops = {6, 6};
  std::vector<uint8_t> crop_bytes(2 * sizeof(int32_t));
  std::memcpy(crop_bytes.data(), crops.data(), 2 * sizeof(int32_t));

  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{2, 5, 32}, {1}, {1, 2}},
                                       {{}, block_bytes, crop_bytes});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdInvalidBlockShapeRank) {
  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{2, 50, 32}, {1, 2}, {1, 2}},
                                       {{}, {}, {}});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdInvalidCropsRank) {
  SpatialTestShapeInferenceContext ctx(
      kLiteRtOpCodeTflBatchToSpaceNd, {{2, 50, 32}, {1}, {1, 3}}, {{}, {}, {}});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SpatialOpTest, BatchToSpaceNdInvalidBufferBytes) {
  std::vector<uint8_t> invalid_bytes = {1, 2, 3};
  SpatialTestShapeInferenceContext ctx(kLiteRtOpCodeTflBatchToSpaceNd,
                                       {{2, 50, 32}, {1}, {1, 2}},
                                       {{}, invalid_bytes, {}});
  InferenceResult result;
  EXPECT_EQ(InferBatchToSpaceNd(ctx, result),
            kLiteRtStatusErrorInvalidArgument);
}

struct DepthSpaceErrorCase {
  std::string test_name;
  Dims input_shape;
  int32_t block_size;
  size_t num_outputs = 1;
};

using DepthToSpaceErrorTest = ::testing::TestWithParam<DepthSpaceErrorCase>;

TEST_P(DepthToSpaceErrorTest, RejectsEmptyOutputsAndIntegerOverflows) {
  const auto& param = GetParam();
  LiteRtOpT op = MakeDepthToSpaceOp(param.block_size);
  std::vector<Dims> input_shapes = {param.input_shape};
  std::vector<Dims> output_shapes(param.num_outputs);
  EXPECT_EQ(InferDepthToSpace(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

INSTANTIATE_TEST_SUITE_P(
    DepthToSpaceErrorTests, DepthToSpaceErrorTest,
    ::testing::Values(
        DepthSpaceErrorCase{"EmptyOutputs",
                            {1, 10, 10, 12},
                            2,
                            /*num_outputs=*/0},
        DepthSpaceErrorCase{"BlockSizeSquareOverflow", {1, 10, 10, 12}, 225542},
        DepthSpaceErrorCase{
            "HeightProductOverflow", {1, INT32_MAX / 2 + 2, 4, 4}, 2},
        DepthSpaceErrorCase{
            "WidthProductOverflow", {1, 4, INT32_MAX / 2 + 2, 4}, 2},
        DepthSpaceErrorCase{"NegativeInputDimension", {-2, 4, 4, 4}, 2}),
    [](const ::testing::TestParamInfo<DepthSpaceErrorCase>& info) {
      return info.param.test_name;
    });

using SpaceToDepthErrorTest = ::testing::TestWithParam<DepthSpaceErrorCase>;

TEST_P(SpaceToDepthErrorTest, RejectsEmptyOutputsAndIntegerOverflows) {
  const auto& param = GetParam();
  LiteRtOpT op = MakeSpaceToDepthOp(param.block_size);
  std::vector<Dims> input_shapes = {param.input_shape};
  std::vector<Dims> output_shapes(param.num_outputs);
  EXPECT_EQ(InferSpaceToDepth(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

INSTANTIATE_TEST_SUITE_P(
    SpaceToDepthErrorTests, SpaceToDepthErrorTest,
    ::testing::Values(
        DepthSpaceErrorCase{"EmptyOutputs",
                            {1, 10, 10, 3},
                            2,
                            /*num_outputs=*/0},
        DepthSpaceErrorCase{"BlockSizeSquareOverflow", {1, 10, 10, 3}, 225542},
        DepthSpaceErrorCase{
            "DepthProductOverflow", {1, 4, 4, INT32_MAX / 4 + 2}, 2},
        DepthSpaceErrorCase{"NegativeInputDimension", {-2, 4, 4, 4}, 2}),
    [](const ::testing::TestParamInfo<DepthSpaceErrorCase>& info) {
      return info.param.test_name;
    });

struct SpaceBatchNdOverflowCase {
  std::string test_name;
  LiteRtOpCode op_code;
  Dims input_shape;
  std::vector<uint8_t> block_bytes;
  std::vector<uint8_t> padding_or_crop_bytes;
};

using SpaceBatchNdOverflowTest =
    ::testing::TestWithParam<SpaceBatchNdOverflowCase>;

TEST_P(SpaceBatchNdOverflowTest, RejectsNegativeDimsAndOverflows) {
  const auto& param = GetParam();
  SpatialTestShapeInferenceContext ctx(
      param.op_code, {param.input_shape, {1}, {1, 2}},
      {{}, param.block_bytes, param.padding_or_crop_bytes});
  InferenceResult result;
  LiteRtStatus status = param.op_code == kLiteRtOpCodeTflSpaceToBatchNd
                            ? InferSpaceToBatchNd(ctx, result)
                            : InferBatchToSpaceNd(ctx, result);
  EXPECT_EQ(status, kLiteRtStatusErrorShapeInferenceFailed);
}

INSTANTIATE_TEST_SUITE_P(
    SpaceBatchNdOverflowTests, SpaceBatchNdOverflowTest,
    ::testing::Values(
        SpaceBatchNdOverflowCase{
            "SpaceToBatchNdScaledDimExceedingInt32Max",
            kLiteRtOpCodeTflSpaceToBatchNd,
            {1, 1, 3},
            ToBytes<int32_t>({1}),
            ToBytes<int32_t>({INT32_MAX, 10}),
        },
        SpaceBatchNdOverflowCase{
            "SpaceToBatchNdNegativeInputDimension",
            kLiteRtOpCodeTflSpaceToBatchNd,
            {-2, 4, 3},
            ToBytes<int32_t>({1}),
            ToBytes<int32_t>({0, 0}),
        },
        SpaceBatchNdOverflowCase{
            "BatchToSpaceNdNegativeInputDimension",
            kLiteRtOpCodeTflBatchToSpaceNd,
            {-2, 4, 3},
            ToBytes<int32_t>({1}),
            ToBytes<int32_t>({0, 0}),
        },
        SpaceBatchNdOverflowCase{
            "SpaceToBatchNdOutputBatchSizeProductOverflow",
            kLiteRtOpCodeTflSpaceToBatchNd,
            {2, 4, 3},
            ToBytes<int64_t>({std::numeric_limits<int64_t>::max()}),
            ToBytes<int64_t>({0, 0}),
        }),
    [](const ::testing::TestParamInfo<SpaceBatchNdOverflowCase>& info) {
      return info.param.test_name;
    });

TEST(SpatialOpTest, ResizeOpRejectsMissingSizeTensorOrNonPositiveSize) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  // Missing op.Inputs() tensors is rejected without dereferencing nullptr.
  EXPECT_EQ(InferResizeOp(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);

  LiteRtTensorT input0;
  LiteRtTensorT size_tensor;
  op.Inputs() = {&input0, &size_tensor};

  int32_t non_positive_size[] = {0, 10};
  SetWeightsFromOwnedBuffer(
      size_tensor.Weights(),
      OwningBufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(non_positive_size),
          sizeof(non_positive_size)));
  EXPECT_EQ(InferResizeOp(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

struct ResizeBilinearInt8Case {
  std::string test_name;
  int in_h;
  int in_w;
  int out_h;
  int out_w;
  bool align_corners;
  bool half_pixel_centers;
  std::vector<int8_t> input;
  std::vector<int8_t> expected;
};

using ReferenceResizeBilinearInt8Test =
    ::testing::TestWithParam<ResizeBilinearInt8Case>;

TEST_P(ReferenceResizeBilinearInt8Test, ComputesRoundedSignedValues) {
  const ResizeBilinearInt8Case& test_case = GetParam();
  std::vector<int8_t> out(test_case.expected.size(), -99);

  EXPECT_THAT(ReferenceResizeBilinear(test_case.input.data(), /*batch=*/1,
                                      test_case.in_h, test_case.in_w,
                                      /*channels=*/1, test_case.out_h,
                                      test_case.out_w, test_case.align_corners,
                                      test_case.half_pixel_centers, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceResizeBilinearInt8Tests, ReferenceResizeBilinearInt8Test,
    ::testing::Values(
        ResizeBilinearInt8Case{"SignedIdentity",
                               2,
                               2,
                               2,
                               2,
                               /*align_corners=*/false,
                               /*half_pixel_centers=*/false,
                               {-10, -20, -30, -40},
                               {-10, -20, -30, -40}},
        ResizeBilinearInt8Case{"NegativeConstantAlignCorners",
                               2,
                               2,
                               3,
                               3,
                               /*align_corners=*/true,
                               /*half_pixel_centers=*/false,
                               {-17, -17, -17, -17},
                               {-17, -17, -17, -17, -17, -17, -17, -17, -17}},
        ResizeBilinearInt8Case{"NegativeHalfwayRoundsAwayFromZero",
                               1,
                               2,
                               1,
                               3,
                               /*align_corners=*/true,
                               /*half_pixel_centers=*/false,
                               {-3, -2},
                               {-3, -3, -2}},
        ResizeBilinearInt8Case{"PositiveHalfwayRoundsAwayFromZero",
                               1,
                               2,
                               1,
                               3,
                               /*align_corners=*/true,
                               /*half_pixel_centers=*/false,
                               {2, 3},
                               {2, 3, 3}},
        ResizeBilinearInt8Case{"ZeroCrossing",
                               1,
                               2,
                               1,
                               3,
                               /*align_corners=*/true,
                               /*half_pixel_centers=*/false,
                               {-10, 10},
                               {-10, 0, 10}},
        ResizeBilinearInt8Case{"SignedMinPreserved",
                               1,
                               2,
                               1,
                               3,
                               /*align_corners=*/true,
                               /*half_pixel_centers=*/false,
                               {-128, -128},
                               {-128, -128, -128}}),
    [](const ::testing::TestParamInfo<ResizeBilinearInt8Case>& info) {
      return info.param.test_name;
    });

struct ResizeBilinearInt16Case {
  std::string test_name;
  int in_h;
  int in_w;
  int out_h;
  int out_w;
  bool align_corners;
  bool half_pixel_centers;
  std::vector<int16_t> input;
  std::vector<int16_t> expected;
};

using ReferenceResizeBilinearInt16Test =
    ::testing::TestWithParam<ResizeBilinearInt16Case>;

TEST_P(ReferenceResizeBilinearInt16Test, ComputesRoundedSignedValues) {
  const ResizeBilinearInt16Case& test_case = GetParam();
  std::vector<int16_t> out(test_case.expected.size(), -99);

  EXPECT_THAT(ReferenceResizeBilinear(test_case.input.data(), /*batch=*/1,
                                      test_case.in_h, test_case.in_w,
                                      /*channels=*/1, test_case.out_h,
                                      test_case.out_w, test_case.align_corners,
                                      test_case.half_pixel_centers, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceResizeBilinearInt16Tests, ReferenceResizeBilinearInt16Test,
    ::testing::Values(ResizeBilinearInt16Case{"SignedIdentity",
                                              2,
                                              2,
                                              2,
                                              2,
                                              /*align_corners=*/false,
                                              /*half_pixel_centers=*/false,
                                              {-10, -20, -30, -40},
                                              {-10, -20, -30, -40}},
                      ResizeBilinearInt16Case{
                          "NegativeConstantHalfPixelCenters",
                          2,
                          2,
                          3,
                          3,
                          /*align_corners=*/false,
                          /*half_pixel_centers=*/true,
                          {-12345, -12345, -12345, -12345},
                          {-12345, -12345, -12345, -12345, -12345, -12345,
                           -12345, -12345, -12345}},
                      ResizeBilinearInt16Case{"NegativeHalfwayFromZero",
                                              1,
                                              2,
                                              1,
                                              3,
                                              /*align_corners=*/true,
                                              /*half_pixel_centers=*/false,
                                              {-1, 0},
                                              {-1, -1, 0}}),
    [](const ::testing::TestParamInfo<ResizeBilinearInt16Case>& info) {
      return info.param.test_name;
    });

TEST(SpatialOpTest,
     ReferenceResizeBilinearFloatAlignCornersInterpolatesEndpointsAndMidpoint) {
  static constexpr std::array<float, 2> kIn = {1.0f, 3.0f};
  std::array<float, 3> out = {-99.0f, -99.0f, -99.0f};

  EXPECT_THAT(ReferenceResizeBilinear(kIn.data(), /*batch=*/1, /*in_h=*/1,
                                      /*in_w=*/2, /*channels=*/1, /*out_h=*/1,
                                      /*out_w=*/3, /*align_corners=*/true,
                                      /*half_pixel_centers=*/false, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(1.0f, 2.0f, 3.0f));
}

TEST(SpatialOpTest, ReferenceResizeBilinearFloat2DAndMultiBatchChannels) {
  // 2x2 -> 3x3 align_corners interpolates both spatial axes.
  static constexpr std::array<float, 4> kIn2D = {0.0f, 2.0f, 4.0f, 6.0f};
  std::array<float, 9> out_2d;
  out_2d.fill(-99.0f);
  EXPECT_THAT(
      ReferenceResizeBilinear(kIn2D.data(), /*batch=*/1, /*in_h=*/2, /*in_w=*/2,
                              /*channels=*/1, /*out_h=*/3, /*out_w=*/3,
                              /*align_corners=*/true,
                              /*half_pixel_centers=*/false, out_2d.data()),
      IsOk());
  EXPECT_THAT(out_2d, ElementsAre(0.0f, 1.0f, 2.0f, 2.0f, 3.0f, 4.0f, 4.0f,
                                  5.0f, 6.0f));

  // batch = 2, channels = 2, 1x2 -> 1x1 with align_corners=true picks pixel 0.
  static constexpr std::array<float, 8> kInBatch = {1.0f, 2.0f, 3.0f, 4.0f,
                                                    5.0f, 6.0f, 7.0f, 8.0f};
  std::array<float, 4> out_batch = {-99.0f, -99.0f, -99.0f, -99.0f};
  EXPECT_THAT(
      ReferenceResizeBilinear(kInBatch.data(), /*batch=*/2, /*in_h=*/1,
                              /*in_w=*/2, /*channels=*/2, /*out_h=*/1,
                              /*out_w=*/1, /*align_corners=*/true,
                              /*half_pixel_centers=*/false, out_batch.data()),
      IsOk());
  EXPECT_THAT(out_batch, ElementsAre(1.0f, 2.0f, 5.0f, 6.0f));
}

TEST(SpatialOpTest, ReferenceResizeBilinearSupportsCustomFloat) {
  const std::array<FakeHalf, 2> in = {FakeHalf(1.0f), FakeHalf(3.0f)};
  std::array<FakeHalf, 3> out = {FakeHalf(99.0f), FakeHalf(99.0f),
                                 FakeHalf(99.0f)};

  EXPECT_THAT(ReferenceResizeBilinear(in.data(), /*batch=*/1, /*in_h=*/1,
                                      /*in_w=*/2, /*channels=*/1, /*out_h=*/1,
                                      /*out_w=*/3, /*align_corners=*/true,
                                      /*half_pixel_centers=*/false, out.data()),
              IsOk());
  EXPECT_FLOAT_EQ(static_cast<float>(out[0]), 1.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 2.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out[2]), 3.0f);
}

TEST(SpatialOpTest,
     ReferenceResizeBilinearFloatHalfPixelCentersMapsPixelCenters) {
  static constexpr std::array<float, 2> kIn = {0.0f, 10.0f};
  std::array<float, 4> out = {-1.0f, -1.0f, -1.0f, -1.0f};

  EXPECT_THAT(ReferenceResizeBilinear(kIn.data(), /*batch=*/1, /*in_h=*/1,
                                      /*in_w=*/2, /*channels=*/1, /*out_h=*/1,
                                      /*out_w=*/4, /*align_corners=*/false,
                                      /*half_pixel_centers=*/true, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(0.0f, 2.5f, 7.5f, 10.0f));
}

TEST(SpatialOpTest, BatchToSpaceNdInfersShapeFromStaticInt64Params) {
  SpatialTestShapeInferenceContext ctx(
      kLiteRtOpCodeTflBatchToSpaceNd, {{4, 6, 5, 3}, {2}, {2, 2}},
      {{}, ToBytes<int64_t>({2, 2}), ToBytes<int64_t>({1, 1, 0, 0})});
  InferenceResult result;

  ASSERT_THAT(InferBatchToSpaceNd(ctx, result), IsOk());
  EXPECT_THAT(result.output_shapes[0], ElementsAre(1, 10, 10, 3));
}

struct ResizeNearestNeighborModeCase {
  std::string test_name;
  bool align_corners;
  bool half_pixel_centers;
  std::vector<int32_t> expected;
};

using ReferenceResizeNearestNeighborModeTest =
    ::testing::TestWithParam<ResizeNearestNeighborModeCase>;

TEST_P(ReferenceResizeNearestNeighborModeTest, SamplesNearestPixels) {
  const ResizeNearestNeighborModeCase& test_case = GetParam();
  static constexpr std::array<int32_t, 4> kIn = {10, 20, 30, 40};
  std::vector<int32_t> out(test_case.expected.size(), -99);

  // Resizing 1x4 -> 1x2 distinguishes all three coordinate modes.
  EXPECT_THAT(
      ReferenceResizeNearestNeighbor(
          kIn.data(), /*batch=*/1, /*in_h=*/1, /*in_w=*/4,
          /*channels=*/1, /*out_h=*/1, /*out_w=*/2, test_case.align_corners,
          test_case.half_pixel_centers, out.data()),
      IsOk());

  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceResizeNearestNeighborModeTests,
    ReferenceResizeNearestNeighborModeTest,
    ::testing::Values(
        ResizeNearestNeighborModeCase{"DefaultMode",
                                      /*align_corners=*/false,
                                      /*half_pixel_centers=*/false,
                                      {10, 30}},
        ResizeNearestNeighborModeCase{"AlignCorners",
                                      /*align_corners=*/true,
                                      /*half_pixel_centers=*/false,
                                      {10, 40}},
        ResizeNearestNeighborModeCase{"HalfPixelCenters",
                                      /*align_corners=*/false,
                                      /*half_pixel_centers=*/true,
                                      {20, 40}}),
    [](const ::testing::TestParamInfo<ResizeNearestNeighborModeCase>& info) {
      return info.param.test_name;
    });

TEST(SpatialOpTest,
     ReferenceResizeNearestNeighborMultiBatchChannelsAndUnitOut) {
  static constexpr std::array<int32_t, 8> kIn = {1, 2, 3, 4, 5, 6, 7, 8};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(
      ReferenceResizeNearestNeighbor(
          kIn.data(), /*batch=*/2, /*in_h=*/1, /*in_w=*/2,
          /*channels=*/2, /*out_h=*/1, /*out_w=*/1,
          /*align_corners=*/true, /*half_pixel_centers=*/false, out.data()),
      IsOk());
  EXPECT_THAT(out, ElementsAre(1, 2, 5, 6));
}

TEST(SpatialOpTest, ReferenceResizeBilinearRejectsInvalidArgs) {
  static constexpr std::array<int32_t, 4> kIn = {10, 20, 30, 40};
  std::array<int32_t, 4> out = {-77, -77, -77, -77};

  EXPECT_THAT(
      ReferenceResizeBilinear<int32_t>(
          kIn.data(), /*batch=*/1, /*in_h=*/2, /*in_w=*/2,
          /*channels=*/1, /*out_h=*/0, /*out_w=*/2,
          /*align_corners=*/false, /*half_pixel_centers=*/false, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceResizeBilinear<int32_t>(
          kIn.data(), /*batch=*/1, /*in_h=*/2, /*in_w=*/2,
          /*channels=*/1, /*out_h=*/2, /*out_w=*/2,
          /*align_corners=*/true, /*half_pixel_centers=*/true, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceResizeBilinear<int32_t>(
          kIn.data(), /*batch=*/65536, /*in_h=*/65536, /*in_w=*/65536,
          /*channels=*/65536, /*out_h=*/1, /*out_w=*/1,
          /*align_corners=*/false, /*half_pixel_centers=*/false, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-77));
}

TEST(SpatialOpTest, ReferenceResizeNearestNeighborRejectsInvalidArgs) {
  static constexpr std::array<int32_t, 4> kIn = {10, 20, 30, 40};
  std::array<int32_t, 4> out = {-77, -77, -77, -77};

  EXPECT_THAT(
      ReferenceResizeNearestNeighbor<int32_t>(
          kIn.data(), /*batch=*/1, /*in_h=*/2, /*in_w=*/2,
          /*channels=*/1, /*out_h=*/0, /*out_w=*/2,
          /*align_corners=*/false, /*half_pixel_centers=*/false, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-77));
}

TEST(SpatialOpTest, ReferenceSpaceToDepthPermutesBlocksIntoChannels) {
  static constexpr std::array<int32_t, 8> kInput = {1, 2, 3, 4, 5, 6, 7, 8};
  std::array<int32_t, 8> out;
  out.fill(-99);

  EXPECT_THAT(ReferenceSpaceToDepth(kInput.data(), /*batch=*/1, /*in_h=*/2,
                                    /*in_w=*/4, /*in_c=*/1, /*block_size=*/2,
                                    out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(1, 2, 5, 6, 3, 4, 7, 8));
}

TEST(SpatialOpTest, ReferenceSpaceToDepthAndDepthToSpaceRoundTripMultiBatch) {
  // batch = 2, 2x2 spatial, 2 channels -> SpaceToDepth(block=2) -> 1x1x8 ->
  // DepthToSpace(block=2) recovers original tensor.
  static constexpr std::array<int32_t, 16> kInput = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::array<int32_t, 16> mid;
  std::array<int32_t, 16> round_trip;
  mid.fill(-99);
  round_trip.fill(-99);

  EXPECT_THAT(ReferenceSpaceToDepth(kInput.data(), /*batch=*/2, /*in_h=*/2,
                                    /*in_w=*/2, /*in_c=*/2, /*block_size=*/2,
                                    mid.data()),
              IsOk());
  EXPECT_THAT(ReferenceDepthToSpace(mid.data(), /*batch=*/2, /*in_h=*/1,
                                    /*in_w=*/1, /*in_c=*/8, /*block_size=*/2,
                                    round_trip.data()),
              IsOk());
  EXPECT_THAT(round_trip, ElementsAreArray(kInput));
}

TEST(SpatialOpTest, ReferenceDepthToSpaceRestoresSpatialBlocks) {
  static constexpr std::array<int32_t, 8> kInput = {1, 2, 5, 6, 3, 4, 7, 8};
  std::array<int32_t, 8> out;
  out.fill(-99);

  EXPECT_THAT(ReferenceDepthToSpace(kInput.data(), /*batch=*/1, /*in_h=*/1,
                                    /*in_w=*/2, /*in_c=*/4, /*block_size=*/2,
                                    out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));
}

struct SpaceToDepthGuardCase {
  std::string test_name;
  int in_h = 2;
  int in_w = 4;
  int block_size = 2;
};

using ReferenceSpaceToDepthGuardTest =
    ::testing::TestWithParam<SpaceToDepthGuardCase>;

TEST_P(ReferenceSpaceToDepthGuardTest, LeavesOutputUntouchedOnInvalidArgs) {
  const SpaceToDepthGuardCase& test_case = GetParam();
  static constexpr std::array<int32_t, 12> kInput = {1, 1, 1, 1, 1, 1,
                                                     1, 1, 1, 1, 1, 1};
  std::array<int32_t, 8> out;
  out.fill(-99);

  EXPECT_THAT(ReferenceSpaceToDepth(kInput.data(), /*batch=*/1, test_case.in_h,
                                    test_case.in_w, /*in_c=*/1,
                                    test_case.block_size, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-99));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceSpaceToDepthGuardTests, ReferenceSpaceToDepthGuardTest,
    ::testing::Values(
        SpaceToDepthGuardCase{.test_name = "ZeroBlockSize", .block_size = 0},
        SpaceToDepthGuardCase{.test_name = "BlockAreaOverflow",
                              .block_size = 50000},
        SpaceToDepthGuardCase{.test_name = "NonDivisibleHeight", .in_h = 3},
        SpaceToDepthGuardCase{.test_name = "NonDivisibleWidth", .in_w = 3}),
    [](const ::testing::TestParamInfo<SpaceToDepthGuardCase>& info) {
      return info.param.test_name;
    });

struct DepthToSpaceGuardCase {
  std::string test_name;
  int in_c = 4;
  int block_size = 2;
};

using ReferenceDepthToSpaceGuardTest =
    ::testing::TestWithParam<DepthToSpaceGuardCase>;

TEST_P(ReferenceDepthToSpaceGuardTest, LeavesOutputUntouchedOnInvalidArgs) {
  const DepthToSpaceGuardCase& test_case = GetParam();
  static constexpr std::array<int32_t, 8> kInput = {1, 2, 5, 6, 3, 4, 7, 8};
  std::array<int32_t, 8> out;
  out.fill(-99);

  EXPECT_THAT(ReferenceDepthToSpace(kInput.data(), /*batch=*/1, /*in_h=*/1,
                                    /*in_w=*/2, test_case.in_c,
                                    test_case.block_size, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-99));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceDepthToSpaceGuardTests, ReferenceDepthToSpaceGuardTest,
    ::testing::Values(
        DepthToSpaceGuardCase{.test_name = "ZeroBlockSize", .block_size = 0},
        DepthToSpaceGuardCase{.test_name = "BlockAreaOverflow",
                              .block_size = 50000},
        DepthToSpaceGuardCase{.test_name = "NonDivisibleChannels", .in_c = 3}),
    [](const ::testing::TestParamInfo<DepthToSpaceGuardCase>& info) {
      return info.param.test_name;
    });

TEST(SpatialOpTest, ReferenceSpaceToBatchNdPadsAndInterleavesIntoBatch) {
  static constexpr std::array<int32_t, 4> kInput = {1, 2, 3, 4};
  std::array<int32_t, 8> out;
  out.fill(-99);

  EXPECT_THAT(ReferenceSpaceToBatchNd(kInput.data(), /*batch=*/1, /*in_h=*/2,
                                      /*in_w=*/2, /*channels=*/1, /*block_h=*/2,
                                      /*block_w=*/2, /*pad_t=*/1, /*pad_b=*/1,
                                      /*pad_l=*/0, /*pad_r=*/0, /*pad_val=*/-1,
                                      out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(-1, 3, -1, 4, 1, -1, 2, -1));
}

TEST(SpatialOpTest, ReferenceBatchToSpaceNdUnpacksAndCropsSpatialDims) {
  static constexpr std::array<int32_t, 8> kInput = {-1, 3, -1, 4, 1, -1, 2, -1};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferenceBatchToSpaceNd(kInput.data(), /*batch=*/4, /*in_h=*/2,
                                      /*in_w=*/1, /*channels=*/1, /*block_h=*/2,
                                      /*block_w=*/2, /*crop_t=*/1, /*crop_b=*/1,
                                      /*crop_l=*/0, /*crop_r=*/0, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(1, 2, 3, 4));
}

TEST(SpatialOpTest, ReferenceSpaceBatchNdRoundTripMultiBatchAndChannels) {
  // batch = 2, 2x2 spatial, 2 channels, block = [2, 2], pad = [1, 1, 1, 1].
  // Output batch = 8, 2x2 spatial, 2 channels -> 64 elements.
  static constexpr std::array<int32_t, 16> kInput = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  std::array<int32_t, 64> batched;
  std::array<int32_t, 16> round_trip;
  batched.fill(-99);
  round_trip.fill(-99);

  EXPECT_THAT(ReferenceSpaceToBatchNd(kInput.data(), /*batch=*/2, /*in_h=*/2,
                                      /*in_w=*/2, /*channels=*/2, /*block_h=*/2,
                                      /*block_w=*/2, /*pad_t=*/1, /*pad_b=*/1,
                                      /*pad_l=*/1, /*pad_r=*/1, /*pad_val=*/0,
                                      batched.data()),
              IsOk());
  EXPECT_THAT(
      ReferenceBatchToSpaceNd(batched.data(), /*batch=*/8, /*in_h=*/2,
                              /*in_w=*/2, /*channels=*/2, /*block_h=*/2,
                              /*block_w=*/2, /*crop_t=*/1, /*crop_b=*/1,
                              /*crop_l=*/1, /*crop_r=*/1, round_trip.data()),
      IsOk());
  EXPECT_THAT(round_trip, ElementsAreArray(kInput));
}

struct SpaceToBatchGuardCase {
  std::string test_name;
  int batch = 1;
  int block_h = 2;
  int block_w = 2;
  int pad_t = 0;
  int pad_b = 0;
  int pad_l = 0;
  int pad_r = 0;
};

using ReferenceSpaceToBatchGuardTest =
    ::testing::TestWithParam<SpaceToBatchGuardCase>;

TEST_P(ReferenceSpaceToBatchGuardTest, LeavesOutputUntouchedOnInvalidArgs) {
  const SpaceToBatchGuardCase& test_case = GetParam();
  static constexpr std::array<int32_t, 4> kInput = {1, 2, 3, 4};
  std::array<int32_t, 4> out = {-55, -55, -55, -55};

  EXPECT_THAT(ReferenceSpaceToBatchNd(
                  kInput.data(), test_case.batch, /*in_h=*/2, /*in_w=*/2,
                  /*channels=*/1, test_case.block_h, test_case.block_w,
                  test_case.pad_t, test_case.pad_b, test_case.pad_l,
                  test_case.pad_r, /*pad_val=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-55));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceSpaceToBatchGuardTests, ReferenceSpaceToBatchGuardTest,
    ::testing::Values(
        SpaceToBatchGuardCase{.test_name = "ZeroBlockHeight", .block_h = 0},
        SpaceToBatchGuardCase{
            .test_name = "NegativePad", .pad_t = -1, .pad_b = 1},
        SpaceToBatchGuardCase{.test_name = "NegativeLeftPad", .pad_l = -1},
        SpaceToBatchGuardCase{.test_name = "NonDivisiblePaddedHeight",
                              .pad_t = 1},
        SpaceToBatchGuardCase{.test_name = "NonDivisiblePaddedWidth",
                              .pad_r = 1},
        SpaceToBatchGuardCase{.test_name = "PaddedHeightOverflow",
                              .pad_t = std::numeric_limits<int32_t>::max()},
        SpaceToBatchGuardCase{.test_name = "OutBatchOverflow",
                              .batch = std::numeric_limits<int32_t>::max()}),
    [](const ::testing::TestParamInfo<SpaceToBatchGuardCase>& info) {
      return info.param.test_name;
    });

struct BatchToSpaceGuardCase {
  std::string test_name;
  int batch = 4;
  int crop_t = 0;
  int crop_b = 0;
  int crop_l = 0;
  int crop_r = 0;
};

using ReferenceBatchToSpaceGuardTest =
    ::testing::TestWithParam<BatchToSpaceGuardCase>;

TEST_P(ReferenceBatchToSpaceGuardTest, LeavesOutputUntouchedOnInvalidArgs) {
  const BatchToSpaceGuardCase& test_case = GetParam();
  static constexpr std::array<int32_t, 8> kInput = {-1, 3, -1, 4, 1, -1, 2, -1};
  std::array<int32_t, 4> out = {-55, -55, -55, -55};

  EXPECT_THAT(
      ReferenceBatchToSpaceNd(
          kInput.data(), test_case.batch, /*in_h=*/2, /*in_w=*/1,
          /*channels=*/1, /*block_h=*/2, /*block_w=*/2, test_case.crop_t,
          test_case.crop_b, test_case.crop_l, test_case.crop_r, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-55));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceBatchToSpaceGuardTests, ReferenceBatchToSpaceGuardTest,
    ::testing::Values(
        BatchToSpaceGuardCase{.test_name = "NonDivisibleBatch", .batch = 3},
        BatchToSpaceGuardCase{.test_name = "NegativeCrop", .crop_t = -1},
        BatchToSpaceGuardCase{.test_name = "NegativeLeftCrop", .crop_l = -1},
        BatchToSpaceGuardCase{
            .test_name = "ExcessiveCropHeight", .crop_t = 2, .crop_b = 2},
        BatchToSpaceGuardCase{
            .test_name = "ExcessiveCropWidth", .crop_l = 1, .crop_r = 1},
        BatchToSpaceGuardCase{.test_name = "CropSumOverflow",
                              .crop_t = std::numeric_limits<int32_t>::max(),
                              .crop_b = 1}),
    [](const ::testing::TestParamInfo<BatchToSpaceGuardCase>& info) {
      return info.param.test_name;
    });

}  // namespace
}  // namespace litert::internal
