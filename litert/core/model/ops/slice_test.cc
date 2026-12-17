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

#include "litert/core/model/ops/slice.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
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
using ::testing::IsEmpty;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

TEST(SliceOpTest, DynamicUpdateSlice) {
  LiteRtOpT op;
  // DynamicUpdateSlice takes 3 inputs: operand, update, start_indices.
  // Output shape is same as operand.
  std::vector<Dims> input_shapes = {
      {1, 10, 10, 3},  // operand
      {1, 2, 2, 3},    // update
      {4}              // start_indices
  };
  std::vector<Dims> output_shapes(1);

  // Setup inputs
  LiteRtTensorT operand;
  LiteRtTensorT update;
  LiteRtTensorT start_indices;

  op.Inputs().push_back(&operand);
  op.Inputs().push_back(&update);
  op.Inputs().push_back(&start_indices);

  ASSERT_EQ(
      InferDynamicUpdateSlice(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 10, 10, 3));
}

TEST(SliceOpTest, SliceStatic) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {
      {1, 10, 10, 3}, {4}, {4}};  // Input, Begin, Size
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT size_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&size_tensor);

  int32_t size_data[] = {1, 5, 5, 3};
  SetWeightsFromOwnedBuffer(
      size_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(size_data),
                               sizeof(size_data)));

  ASSERT_EQ(InferSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 5, 5, 3));
}

TEST(SliceOpTest, StridedSliceSimple) {
  LiteRtOpT op;
  // Input [2, 3, 4]
  std::vector<Dims> input_shapes = {
      {2, 3, 4}, {3}, {3}, {3}};  // Input, Begin, End, Strides
  std::vector<Dims> output_shapes(1);

  // Setup inputs for begin/end/strides (dummy rank 1 tensors)
  LiteRtTensorT begin;
  LiteRtTensorT end;
  LiteRtTensorT strides;
  // Set shapes for begin/end/strides to match '3'
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));

  op.Inputs().push_back(nullptr);  // Input
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&end);
  op.Inputs().push_back(&strides);

  auto options = std::make_unique<tflite::StridedSliceOptionsT>();
  options->begin_mask = 0;
  options->end_mask = 0;
  options->ellipsis_mask = 0;
  options->new_axis_mask = 0;
  options->shrink_axis_mask = 0;

  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  // The simplified logic sets output dims to -1 if not shrink/new_axis.
  ASSERT_EQ(InferStridedSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  // Expect [ -1, -1, -1 ]
  EXPECT_THAT(output_shapes[0], ElementsAre(-1, -1, -1));
}

TEST(SliceOpTest, StridedSliceShrinkAxis) {
  LiteRtOpT op;
  // Input [2, 3, 4]
  std::vector<Dims> input_shapes = {{2, 3, 4}, {3}, {3}, {3}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin;
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(nullptr);

  auto options = std::make_unique<tflite::StridedSliceOptionsT>();
  options->shrink_axis_mask = 2;  // Shrink axis 1 (bit 1 set: 1<<1 = 2)

  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  // Axis 1 removed.
  // Expect [ -1, -1 ]
  ASSERT_EQ(InferStridedSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(-1, -1));
}

TEST(SliceOpTest, Int64SizeTensorBaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{10}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin, size;
  int64_t begin_data[] = {0};
  int64_t size_data[] = {5};  // INT64 size tensor
  SetWeightsFromOwnedBuffer(begin.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(begin_data), 8)));
  SetWeightsFromOwnedBuffer(size.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(size_data), 8)));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt64, {1}));
  size.SetType(MakeRankedTensorType(kLiteRtElementTypeInt64, {1}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&size);

  // Must return `{5}`, but on base commit casts INT64 to int32_t*, reading `{5,
  // 0}` (`rank = 2`).
  ASSERT_EQ(InferSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(5));
}

TEST(SliceOpTest, RejectsMismatchedBeginAndSizeTypes) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{10}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin, size;
  int32_t begin_data[] = {0};
  int64_t size_data[] = {5};
  SetWeightsFromOwnedBuffer(begin.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(begin_data), 4)));
  SetWeightsFromOwnedBuffer(size.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(size_data), 8)));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  size.SetType(MakeRankedTensorType(kLiteRtElementTypeInt64, {1}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&size);

  EXPECT_EQ(InferSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SliceOpTest, RejectsInt64BeginWithInt32Size) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{4, 6}, {2}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin, size;
  int64_t begin_data[] = {1, 2};
  int32_t size_data[] = {2, 3};
  SetWeightsFromOwnedBuffer(
      begin.Weights(),
      OwningBufferRef<uint8_t>(absl::string_view(
          reinterpret_cast<char*>(begin_data), sizeof(begin_data))));
  SetWeightsFromOwnedBuffer(
      size.Weights(),
      OwningBufferRef<uint8_t>(absl::string_view(
          reinterpret_cast<char*>(size_data), sizeof(size_data))));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt64, {2}));
  size.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&size);

  // TFLite's kernel would read the 8-byte INT32 size buffer as two INT64
  // values, i.e. past its end.
  EXPECT_EQ(InferSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SliceOpTest, RejectsInvalidBeginType) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{10}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin, size;
  float begin_data[] = {0.0f};
  int32_t size_data[] = {5};
  SetWeightsFromOwnedBuffer(begin.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(begin_data), 4)));
  SetWeightsFromOwnedBuffer(size.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(size_data), 4)));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  size.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&size);

  EXPECT_EQ(InferSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SliceOpTest, ZeroStrideBaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{10}, {1}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin, end, strides;
  int32_t b[] = {0}, e[] = {10}, s[] = {0};  // ZERO STRIDE
  SetWeightsFromOwnedBuffer(
      begin.Weights(), OwningBufferRef<uint8_t>(
                           absl::string_view(reinterpret_cast<char*>(b), 4)));
  SetWeightsFromOwnedBuffer(
      end.Weights(), OwningBufferRef<uint8_t>(
                         absl::string_view(reinterpret_cast<char*>(e), 4)));
  SetWeightsFromOwnedBuffer(
      strides.Weights(), OwningBufferRef<uint8_t>(
                             absl::string_view(reinterpret_cast<char*>(s), 4)));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  end.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  strides.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&end);
  op.Inputs().push_back(&strides);

  auto options = std::make_unique<tflite::StridedSliceOptionsT>();
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  // Must reject zero stride, but on base commit returns `kLiteRtStatusOk`
  // (`{-1}`).
  EXPECT_EQ(InferStridedSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(SliceOpTest, EndMaskOverrideBaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{3}, {1}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin, end, strides;
  int32_t b[] = {0}, e[] = {0}, s[] = {1};  // end = {0}, end_mask = 1
  SetWeightsFromOwnedBuffer(
      begin.Weights(), OwningBufferRef<uint8_t>(
                           absl::string_view(reinterpret_cast<char*>(b), 4)));
  SetWeightsFromOwnedBuffer(
      end.Weights(), OwningBufferRef<uint8_t>(
                         absl::string_view(reinterpret_cast<char*>(e), 4)));
  SetWeightsFromOwnedBuffer(
      strides.Weights(), OwningBufferRef<uint8_t>(
                             absl::string_view(reinterpret_cast<char*>(s), 4)));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  end.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  strides.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&end);
  op.Inputs().push_back(&strides);

  auto options = std::make_unique<tflite::StridedSliceOptionsT>();
  options->end_mask = 1;  // Override stop to dim_size (3)
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferStridedSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(3));
}

TEST(SliceOpTest, NegativeStrideBackwardBaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{3}, {1}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT begin, end, strides;
  int32_t b[] = {2}, e[] = {0},
          s[] = {-1};  // Slicing from index 2 down past index 0 (end_mask = 1)
  SetWeightsFromOwnedBuffer(
      begin.Weights(), OwningBufferRef<uint8_t>(
                           absl::string_view(reinterpret_cast<char*>(b), 4)));
  SetWeightsFromOwnedBuffer(
      end.Weights(), OwningBufferRef<uint8_t>(
                         absl::string_view(reinterpret_cast<char*>(e), 4)));
  SetWeightsFromOwnedBuffer(
      strides.Weights(), OwningBufferRef<uint8_t>(
                             absl::string_view(reinterpret_cast<char*>(s), 4)));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  end.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  strides.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&end);
  op.Inputs().push_back(&strides);

  auto options = std::make_unique<tflite::StridedSliceOptionsT>();
  options->end_mask = 1;  // TFLite requires end_mask = 1 to slice beyond index
                          // 0 when stride < 0
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferStridedSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(3));
}

class SliceTestShapeInferenceContext : public ShapeInferenceContext {
 public:
  explicit SliceTestShapeInferenceContext(
      std::vector<Dims> input_shapes, TflOptions options = {},
      std::vector<std::vector<uint8_t>> input_data = {},
      LiteRtElementType input0_type = kLiteRtElementTypeNone)
      : input_shapes_(std::move(input_shapes)),
        options_(std::move(options)),
        input_data_(std::move(input_data)),
        input0_type_(input0_type) {}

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
    if (index == 0) {
      if (input0_type_ != kLiteRtElementTypeNone) {
        return input0_type_;
      }
      if (!input_shapes_.empty() && !input_shapes_[0].empty() &&
          input_shapes_[0][0] > 0 && !input_data_.empty() &&
          input_data_[0].size() ==
              static_cast<size_t>(input_shapes_[0][0]) * sizeof(int32_t)) {
        return kLiteRtElementTypeInt32;
      }
      return kLiteRtElementTypeInt64;
    }
    return kLiteRtElementTypeInt32;
  }
  const TflOptions& GetOptions() const override { return options_; }
  LiteRtOpCode GetOpCode() const override {
    return kLiteRtOpCodeTflStridedSlice;
  }
  const LiteRtOpT* GetOp() const override { return nullptr; }

 private:
  std::vector<Dims> input_shapes_;
  TflOptions options_;
  std::vector<std::vector<uint8_t>> input_data_;
  LiteRtElementType input0_type_;
};

TEST(SliceOpTest, Int64DataPropagationBaseFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{3}, {1}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  std::vector<int64_t> in_vec = {100, 200, 300};
  std::vector<uint8_t> in_bytes(in_vec.size() * sizeof(int64_t));
  std::memcpy(in_bytes.data(), in_vec.data(), in_bytes.size());

  std::vector<int32_t> b = {1}, e = {3}, s = {1};
  std::vector<uint8_t> bb(4), eb(4), sb(4);
  std::memcpy(bb.data(), b.data(), 4);
  std::memcpy(eb.data(), e.data(), 4);
  std::memcpy(sb.data(), s.data(), 4);

  LiteRtTensorT begin, end, strides;
  SetWeightsFromOwnedBuffer(begin.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(bb.data()), 4)));
  SetWeightsFromOwnedBuffer(end.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(eb.data()), 4)));
  SetWeightsFromOwnedBuffer(strides.Weights(),
                            OwningBufferRef<uint8_t>(absl::string_view(
                                reinterpret_cast<char*>(sb.data()), 4)));
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  end.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  strides.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&begin);
  op.Inputs().push_back(&end);
  op.Inputs().push_back(&strides);

  auto options = std::make_unique<tflite::StridedSliceOptionsT>();
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferStridedSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // True contract: slicing {3}[1:3:1] produces {2}.
  // On base commit without fixes (`116`), out_shape is wildcard `{-1}`, so this
  // naturally FAILS. On HEAD commit with fixes (`117`), out_shape is calculated
  // as `{2}`, so this naturally PASSES.
  EXPECT_THAT(output_shapes[0], ElementsAre(2));
}

TEST(SliceOpTest, ReferenceSliceMultiDimensional) {
  // 3D tensor of shape [2, 3, 4]
  std::vector<int32_t> input(2 * 3 * 4);
  for (int i = 0; i < 24; ++i) {
    input[i] = i;
  }
  const int32_t input_dims[] = {2, 3, 4};
  const int32_t begins[] = {0, 1, 2};
  const int32_t output_dims[] = {2, 2, 2};
  std::vector<int32_t> output(2 * 2 * 2, -1);

  ReferenceSlice(input.data(), input_dims, begins, output_dims, 3,
                 output.data());

  // Expected coordinates:
  // (0,1,2)->6,  (0,1,3)->7
  // (0,2,2)->10, (0,2,3)->11
  // (1,1,2)->18, (1,1,3)->19
  // (1,2,2)->22, (1,2,3)->23
  EXPECT_THAT(output, ElementsAre(6, 7, 10, 11, 18, 19, 22, 23));
}

TflOptions MakeStridedSliceOptions(int32_t shrink_axis_mask = 0) {
  auto options = std::make_unique<tflite::StridedSliceOptionsT>();
  options->shrink_axis_mask = shrink_axis_mask;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
  tfl_options.value = options.release();
  return tfl_options;
}

template <typename T>
std::vector<uint8_t> ToBytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

struct SliceErrorCase {
  std::string test_name;
  std::vector<Dims> input_shapes;
  LiteRtElementType index_type;
  std::vector<uint8_t> begin_bytes;
  std::vector<uint8_t> size_bytes;
};

using SliceErrorTest = ::testing::TestWithParam<SliceErrorCase>;

TEST_P(SliceErrorTest, RejectsInvalidDimsAndOverflows) {
  const auto& param = GetParam();
  LiteRtOpT op;
  std::vector<Dims> input_shapes = param.input_shapes;
  std::vector<Dims> output_shapes(1);
  LiteRtTensorT begin, size;
  if (!param.begin_bytes.empty()) {
    SetWeightsFromOwnedBuffer(
        begin.Weights(), OwningBufferRef<uint8_t>(param.begin_bytes.data(),
                                                  param.begin_bytes.size()));
  }
  if (!param.size_bytes.empty()) {
    SetWeightsFromOwnedBuffer(
        size.Weights(), OwningBufferRef<uint8_t>(param.size_bytes.data(),
                                                 param.size_bytes.size()));
  }
  begin.SetType(MakeRankedTensorType(param.index_type, {1}));
  size.SetType(MakeRankedTensorType(param.index_type, {1}));
  op.Inputs() = {nullptr, &begin, &size};
  EXPECT_EQ(InferSlice(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

INSTANTIATE_TEST_SUITE_P(
    SliceErrorTests, SliceErrorTest,
    ::testing::Values(
        SliceErrorCase{
            "Int64SizeExceedingInt32Max",
            {{10}, {1}, {1}},
            kLiteRtElementTypeInt64,
            ToBytes<int64_t>({0}),
            ToBytes<int64_t>(
                {static_cast<int64_t>(std::numeric_limits<int32_t>::max()) +
                 1}),
        },
        SliceErrorCase{
            "NegativeInputDimWithDynamicBegin",
            {{-2}, {1}, {1}},
            kLiteRtElementTypeInt32,
            {},
            ToBytes<int32_t>({1}),
        }),
    [](const ::testing::TestParamInfo<SliceErrorCase>& info) {
      return info.param.test_name;
    });

struct StridedSliceErrorCase {
  std::string test_name;
  std::vector<Dims> input_shapes;
};

using StridedSliceErrorTest = ::testing::TestWithParam<StridedSliceErrorCase>;

TEST_P(StridedSliceErrorTest, RejectsInvalidDimsAndMaskShiftOverflow) {
  SliceTestShapeInferenceContext ctx(GetParam().input_shapes,
                                     MakeStridedSliceOptions());
  InferenceResult result;
  EXPECT_EQ(InferStridedSlice(ctx, result),
            kLiteRtStatusErrorShapeInferenceFailed);
}

INSTANTIATE_TEST_SUITE_P(
    StridedSliceErrorTests, StridedSliceErrorTest,
    ::testing::Values(StridedSliceErrorCase{"ProcessingDimsMaskShiftOverflow",
                                            {{2, 3}, {31}, {31}, {31}}},
                      StridedSliceErrorCase{"NegativeInputDimension",
                                            {{-2, 3}, {2}, {2}, {2}}}),
    [](const ::testing::TestParamInfo<StridedSliceErrorCase>& info) {
      return info.param.test_name;
    });

struct StridedSlicePropagationCase {
  std::string test_name;
  std::vector<uint8_t> input_bytes;
  size_t expected_output_bytes;
};

using StridedSlicePropagationTest =
    ::testing::TestWithParam<StridedSlicePropagationCase>;

TEST_P(StridedSlicePropagationTest, Propagates1DConstantData) {
  const auto& param = GetParam();
  SliceTestShapeInferenceContext ctx(
      {{3}, {1}, {1}, {1}}, MakeStridedSliceOptions(),
      {param.input_bytes, ToBytes<int32_t>({-2}), ToBytes<int32_t>({3}),
       ToBytes<int32_t>({1})});
  InferenceResult result;
  ASSERT_EQ(InferStridedSlice(ctx, result), kLiteRtStatusOk);
  EXPECT_THAT(result.output_shapes[0], ElementsAre(2));
  ASSERT_TRUE(result.propagated_data.find(0) != result.propagated_data.end());
  EXPECT_EQ(result.propagated_data[0].size(), param.expected_output_bytes);
}

INSTANTIATE_TEST_SUITE_P(
    StridedSlicePropagationTests, StridedSlicePropagationTest,
    ::testing::Values(StridedSlicePropagationCase{"Int64ConstantData",
                                                  ToBytes<int64_t>({100, 200,
                                                                    300}),
                                                  2 * sizeof(int64_t)},
                      StridedSlicePropagationCase{
                          "Int32ConstantData", ToBytes<int32_t>({10, 20, 30}),
                          2 * sizeof(int32_t)}),
    [](const ::testing::TestParamInfo<StridedSlicePropagationCase>& info) {
      return info.param.test_name;
    });

TEST(SliceOpTest, DynamicUpdateSliceRejectsEmptyOutputs) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10}, {1, 2}, {2}};
  std::vector<Dims> empty_outputs;
  EXPECT_EQ(
      InferDynamicUpdateSlice(op, absl::MakeSpan(input_shapes), empty_outputs),
      kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SliceOpTest, StridedSlice1DConstantPropagationSkipsShortAndNarrowBuffers) {
  struct Case {
    LiteRtElementType elem_type;
    int32_t dim_size;
    size_t buf_bytes;
    int32_t start;
  };
  const Case kCases[] = {
      {kLiteRtElementTypeUInt8, 8, 8, 6},
      {kLiteRtElementTypeInt32, 9, 4, 4},
      {kLiteRtElementTypeInt64, 9, 8, 4},
  };
  for (const auto& tc : kCases) {
    for (int32_t shrink_axis_mask : {1, 0}) {
      SliceTestShapeInferenceContext ctx(
          {{tc.dim_size}, {1}, {1}, {1}},
          MakeStridedSliceOptions(shrink_axis_mask),
          {std::vector<uint8_t>(tc.buf_bytes, 0x2a),
           ToBytes<int32_t>({tc.start}), ToBytes<int32_t>({tc.dim_size}),
           ToBytes<int32_t>({1})},
          tc.elem_type);
      InferenceResult result;
      ASSERT_EQ(InferStridedSlice(ctx, result), kLiteRtStatusOk);
      if (shrink_axis_mask != 0) {
        EXPECT_TRUE(result.output_shapes[0].empty());
      } else {
        EXPECT_THAT(result.output_shapes[0],
                    ElementsAre(tc.dim_size - tc.start));
      }
      EXPECT_TRUE(result.propagated_data.empty());
    }
  }
}

struct ReferenceStridedSliceValidCase {
  std::string test_name;
  std::vector<int32_t> input;
  std::vector<int32_t> dims;
  std::vector<int32_t> begin;
  std::vector<int32_t> end;
  std::vector<int32_t> strides;
  int32_t begin_mask = 0;
  int32_t end_mask = 0;
  int32_t shrink_axis_mask = 0;
  std::vector<int32_t> expected;
};

using ReferenceStridedSliceValidTest =
    ::testing::TestWithParam<ReferenceStridedSliceValidCase>;

TEST_P(ReferenceStridedSliceValidTest, ExtractsSliceForValidParams) {
  const ReferenceStridedSliceValidCase& test_case = GetParam();
  std::vector<int32_t> out(test_case.expected.size(), -1);

  EXPECT_THAT(
      ReferenceStridedSlice<int32_t>(
          test_case.input.data(), test_case.dims.data(),
          static_cast<int>(test_case.dims.size()), test_case.begin.data(),
          test_case.end.data(), test_case.strides.data(), test_case.begin_mask,
          test_case.end_mask, /*ellipsis_mask=*/0, /*new_axis_mask=*/0,
          test_case.shrink_axis_mask, out.data()),
      IsOk());
  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceStridedSliceValidTests, ReferenceStridedSliceValidTest,
    ::testing::Values(
        ReferenceStridedSliceValidCase{
            .test_name = "PositiveMasksSelectFullAxis0",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {2, 3},
            .begin = {0, 1},
            .end = {0, 3},
            .strides = {1, 1},
            .begin_mask = 1,
            .end_mask = 1,
            .expected = {1, 2, 4, 5}},
        ReferenceStridedSliceValidCase{.test_name = "ShrinkAxisMaskSelectsRow1",
                                       .input = {0, 1, 2, 3, 4, 5},
                                       .dims = {2, 3},
                                       .begin = {1, 0},
                                       .end = {2, 3},
                                       .strides = {1, 1},
                                       .shrink_axis_mask = 1,
                                       .expected = {3, 4, 5}},
        ReferenceStridedSliceValidCase{
            .test_name = "ShrinkAxisMaskNegativeIndexSelectsLastRow",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {2, 3},
            .begin = {-1, 0},
            .end = {0, 3},
            .strides = {1, 1},
            .shrink_axis_mask = 1,
            .expected = {3, 4, 5}},
        ReferenceStridedSliceValidCase{
            .test_name = "BeginMaskOverridesBeginOnShrunkAxisPositiveStride",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {2, 3},
            .begin = {1, 0},
            .end = {2, 3},
            .strides = {1, 1},
            .begin_mask = 1,
            .shrink_axis_mask = 1,
            .expected = {0, 1, 2}},
        ReferenceStridedSliceValidCase{
            .test_name = "BeginMaskOverridesBeginOnShrunkAxisNegativeStride",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {2, 3},
            .begin = {0, 0},
            .end = {0, 3},
            .strides = {-1, 1},
            .begin_mask = 1,
            .shrink_axis_mask = 1,
            .expected = {3, 4, 5}},
        ReferenceStridedSliceValidCase{
            .test_name = "ShrinkAllAxesProducesScalarValue",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {2, 3},
            .begin = {1, 2},
            .end = {2, 3},
            .strides = {1, 1},
            .shrink_axis_mask = 3,
            .expected = {5}},
        ReferenceStridedSliceValidCase{
            .test_name = "NegativeStrideReversesRows",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {2, 3},
            .begin = {0, 0},
            .end = {2, 0},
            .strides = {1, -1},
            .begin_mask = 2,
            .end_mask = 2,
            .expected = {2, 1, 0, 5, 4, 3}},
        ReferenceStridedSliceValidCase{
            .test_name = "PositiveStrideStepTwoSelectsAlternatingElements",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {6},
            .begin = {1},
            .end = {6},
            .strides = {2},
            .expected = {1, 3, 5}},
        ReferenceStridedSliceValidCase{
            .test_name = "NegativeStrideStepTwoWithUnmaskedBounds",
            .input = {0, 1, 2, 3, 4, 5},
            .dims = {6},
            .begin = {5},
            .end = {0},
            .strides = {-2},
            .expected = {5, 3, 1}},
        ReferenceStridedSliceValidCase{
            .test_name = "NegativeBeginAndEndNormalizedToMiddleSlice",
            .input = {10, 20, 30, 40, 50},
            .dims = {5},
            .begin = {-4},
            .end = {-1},
            .strides = {1},
            .expected = {20, 30, 40}},
        ReferenceStridedSliceValidCase{
            .test_name = "OutOfBoundsBeginAndEndClampedToTensorBounds",
            .input = {10, 20, 30, 40},
            .dims = {4},
            .begin = {-10},
            .end = {10},
            .strides = {1},
            .expected = {10, 20, 30, 40}},
        ReferenceStridedSliceValidCase{
            .test_name = "MaxInt32PositiveStrideSelectsFirstElement",
            .input = {10, 20, 30, 40},
            .dims = {4},
            .begin = {0},
            .end = {4},
            .strides = {std::numeric_limits<int32_t>::max()},
            .expected = {10}},
        ReferenceStridedSliceValidCase{
            .test_name = "MinInt32NegativeStrideSelectsLastElement",
            .input = {10, 20, 30, 40},
            .dims = {4},
            .begin = {0},
            .end = {4},
            .strides = {std::numeric_limits<int32_t>::min()},
            .begin_mask = 1,
            .end_mask = 1,
            .expected = {40}},
        ReferenceStridedSliceValidCase{
            .test_name = "NegMaxInt32StrideSelectsLastElement",
            .input = {10, 20, 30, 40},
            .dims = {4},
            .begin = {0},
            .end = {4},
            .strides = {-std::numeric_limits<int32_t>::max()},
            .begin_mask = 1,
            .end_mask = 1,
            .expected = {40}}),
    [](const ::testing::TestParamInfo<ReferenceStridedSliceValidCase>& info) {
      return info.param.test_name;
    });

TEST(SliceOpTest, ReferenceStridedSliceRankZeroCopiesScalar) {
  static constexpr int32_t kInput = 123;
  int32_t out = -1;

  EXPECT_THAT(
      ReferenceStridedSlice<int32_t>(
          &kInput, /*input_dims=*/nullptr, /*rank=*/0, /*begin=*/nullptr,
          /*end=*/nullptr, /*strides=*/nullptr, /*begin_mask=*/0,
          /*end_mask=*/0, /*ellipsis_mask=*/0, /*new_axis_mask=*/0,
          /*shrink_axis_mask=*/0, &out),
      IsOk());
  EXPECT_EQ(out, 123);
}

struct ReferenceStridedSliceEmptyOutputCase {
  std::string test_name;
  std::vector<int32_t> dims;
  std::vector<int32_t> begin;
  std::vector<int32_t> end;
  std::vector<int32_t> strides;
};

using ReferenceStridedSliceEmptyOutputTest =
    ::testing::TestWithParam<ReferenceStridedSliceEmptyOutputCase>;

TEST_P(ReferenceStridedSliceEmptyOutputTest, SucceedsWithNullDataPointers) {
  const ReferenceStridedSliceEmptyOutputCase& test_case = GetParam();

  EXPECT_THAT(ReferenceStridedSlice<int32_t>(
                  /*input_data=*/nullptr, test_case.dims.data(),
                  static_cast<int>(test_case.dims.size()),
                  test_case.begin.data(), test_case.end.data(),
                  test_case.strides.data(), /*begin_mask=*/0, /*end_mask=*/0,
                  /*ellipsis_mask=*/0, /*new_axis_mask=*/0,
                  /*shrink_axis_mask=*/0, /*output_data=*/nullptr),
              IsOk());
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceStridedSliceEmptyOutputTests, ReferenceStridedSliceEmptyOutputTest,
    ::testing::Values(
        ReferenceStridedSliceEmptyOutputCase{.test_name = "ZeroSizedInputDim",
                                             .dims = {0, 3},
                                             .begin = {0, 0},
                                             .end = {0, 3},
                                             .strides = {1, 1}},
        ReferenceStridedSliceEmptyOutputCase{.test_name = "PositiveStrideEmpty",
                                             .dims = {4},
                                             .begin = {3},
                                             .end = {1},
                                             .strides = {1}},
        ReferenceStridedSliceEmptyOutputCase{.test_name = "NegativeStrideEmpty",
                                             .dims = {4},
                                             .begin = {1},
                                             .end = {3},
                                             .strides = {-1}}),
    [](const ::testing::TestParamInfo<ReferenceStridedSliceEmptyOutputCase>&
           info) { return info.param.test_name; });

TEST(SliceOpTest,
     PrepareStridedSlicePlanNegativeStrideVeryNegativeBeginIsEmpty) {
  // Matches Python [10, 20, 30, 40][-10::-1] == [] and TFLite StartForAxis
  // clamping negative-stride start to [-1, dim - 1].
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<int32_t, 1> kBegin = {-10};
  static constexpr std::array<int32_t, 1> kEnd = {0};
  static constexpr std::array<int32_t, 1> kStrides = {-1};

  LITERT_ASSERT_OK_AND_ASSIGN(
      StridedSlicePlan plan,
      PrepareStridedSlicePlan(kDims, kBegin, kEnd, kStrides, /*begin_mask=*/0,
                              /*end_mask=*/1, /*ellipsis_mask=*/0,
                              /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
                              sizeof(int32_t)));
  EXPECT_THAT(plan.output_dims, ElementsAre(0));
  EXPECT_TRUE(plan.output_layout.IsEmpty());
}

TEST(
    SliceOpTest,
    ReferenceStridedSliceNegativeStrideVeryNegativeBeginLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 4> kInput = {10, 20, 30, 40};
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<int32_t, 1> kBegin = {-10};
  static constexpr std::array<int32_t, 1> kEnd = {0};
  static constexpr std::array<int32_t, 1> kStrides = {-1};
  std::array<int32_t, 1> out = {-99};

  EXPECT_THAT(ReferenceStridedSlice<int32_t>(
                  kInput.data(), kDims.data(), /*rank=*/1, kBegin.data(),
                  kEnd.data(), kStrides.data(), /*begin_mask=*/0,
                  /*end_mask=*/1, /*ellipsis_mask=*/0, /*new_axis_mask=*/0,
                  /*shrink_axis_mask=*/0, out.data()),
              IsOk());
  EXPECT_THAT(out, ElementsAre(-99));
}

TEST(SliceOpTest, PrepareStridedSlicePlanComputesReverseSliceOutputDims) {
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<int32_t, 1> kBegin = {3};
  static constexpr std::array<int32_t, 1> kEnd = {0};
  static constexpr std::array<int32_t, 1> kStrides = {-1};

  LITERT_ASSERT_OK_AND_ASSIGN(
      StridedSlicePlan plan,
      PrepareStridedSlicePlan(kDims, kBegin, kEnd, kStrides, /*begin_mask=*/0,
                              /*end_mask=*/0, /*ellipsis_mask=*/0,
                              /*new_axis_mask=*/0, /*shrink_axis_mask=*/0,
                              sizeof(int32_t)));
  EXPECT_THAT(plan.output_dims, ElementsAre(3));
  EXPECT_EQ(plan.output_layout.num_elements, 3);
}

TEST(SliceOpTest,
     PrepareStridedSlicePlanShrinkAllAxesProducesScalarOutputDims) {
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  static constexpr std::array<int32_t, 2> kBegin = {1, 2};
  static constexpr std::array<int32_t, 2> kEnd = {2, 3};
  static constexpr std::array<int32_t, 2> kStrides = {1, 1};

  LITERT_ASSERT_OK_AND_ASSIGN(
      StridedSlicePlan plan,
      PrepareStridedSlicePlan(kDims, kBegin, kEnd, kStrides, /*begin_mask=*/0,
                              /*end_mask=*/0, /*ellipsis_mask=*/0,
                              /*new_axis_mask=*/0, /*shrink_axis_mask=*/3,
                              sizeof(int32_t)));
  EXPECT_THAT(plan.output_dims, IsEmpty());
  EXPECT_EQ(plan.output_layout.num_elements, 1);
}

TEST(SliceOpTest, PrepareStridedSlicePlanRejectsMismatchedParamLengths) {
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  static constexpr std::array<int32_t, 1> kShort = {1};
  static constexpr std::array<int32_t, 2> kTwo = {1, 1};

  EXPECT_THAT(PrepareStridedSlicePlan(kDims, kShort, kTwo, kTwo, 0, 0, 0, 0, 0),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(PrepareStridedSlicePlan(kDims, kTwo, kShort, kTwo, 0, 0, 0, 0, 0),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(PrepareStridedSlicePlan(kDims, kTwo, kTwo, kShort, 0, 0, 0, 0, 0),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

struct ReferenceStridedSliceErrorCase {
  std::string test_name;
  std::optional<std::vector<int32_t>> dims = std::vector<int32_t>{2, 3};
  int rank = 2;
  std::optional<std::vector<int32_t>> begin = std::vector<int32_t>{0, 1};
  std::optional<std::vector<int32_t>> end = std::vector<int32_t>{2, 3};
  std::optional<std::vector<int32_t>> strides = std::vector<int32_t>{1, 1};
  int32_t ellipsis_mask = 0;
  int32_t new_axis_mask = 0;
  int32_t shrink_axis_mask = 0;
  LiteRtStatus expected_status = kLiteRtStatusErrorInvalidArgument;
};

using ReferenceStridedSliceErrorTest =
    ::testing::TestWithParam<ReferenceStridedSliceErrorCase>;

const int32_t* DataOrNull(const std::optional<std::vector<int32_t>>& values) {
  return values ? values->data() : nullptr;
}

TEST_P(ReferenceStridedSliceErrorTest, RejectsInvalidOrUnsupportedArgs) {
  const ReferenceStridedSliceErrorCase& test_case = GetParam();
  static constexpr std::array<int32_t, 6> kInput = {0, 1, 2, 3, 4, 5};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(
      ReferenceStridedSlice<int32_t>(
          kInput.data(), DataOrNull(test_case.dims), test_case.rank,
          DataOrNull(test_case.begin), DataOrNull(test_case.end),
          DataOrNull(test_case.strides), /*begin_mask=*/0, /*end_mask=*/0,
          test_case.ellipsis_mask, test_case.new_axis_mask,
          test_case.shrink_axis_mask, out.data()),
      IsError(test_case.expected_status));
  EXPECT_THAT(out, Each(-99));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceStridedSliceErrorTests, ReferenceStridedSliceErrorTest,
    ::testing::Values(
        ReferenceStridedSliceErrorCase{
            .test_name = "EllipsisMaskUnsupported",
            .ellipsis_mask = 1,
            .expected_status = kLiteRtStatusErrorUnsupported},
        ReferenceStridedSliceErrorCase{
            .test_name = "NewAxisMaskUnsupported",
            .new_axis_mask = 1,
            .expected_status = kLiteRtStatusErrorUnsupported},
        ReferenceStridedSliceErrorCase{.test_name = "ZeroStride",
                                       .strides = std::vector<int32_t>{0, 1}},
        ReferenceStridedSliceErrorCase{.test_name = "NegativeInputDim",
                                       .dims = std::vector<int32_t>{-1, 3}},
        ReferenceStridedSliceErrorCase{.test_name = "NegativeRank", .rank = -1},
        ReferenceStridedSliceErrorCase{.test_name = "Rank31MaskShiftOverflow",
                                       .dims = std::vector<int32_t>(31, 1),
                                       .rank = 31,
                                       .begin = std::vector<int32_t>(31, 0),
                                       .end = std::vector<int32_t>(31, 1),
                                       .strides = std::vector<int32_t>(31, 1)},
        ReferenceStridedSliceErrorCase{.test_name = "NullInputDims",
                                       .dims = std::nullopt},
        ReferenceStridedSliceErrorCase{.test_name = "NullBegin",
                                       .begin = std::nullopt},
        ReferenceStridedSliceErrorCase{.test_name = "NullEnd",
                                       .end = std::nullopt},
        ReferenceStridedSliceErrorCase{.test_name = "NullStrides",
                                       .strides = std::nullopt},
        ReferenceStridedSliceErrorCase{.test_name = "ZeroDimWithShrinkAxisMask",
                                       .dims = std::vector<int32_t>{0, 3},
                                       .begin = std::vector<int32_t>{0, 0},
                                       .end = std::vector<int32_t>{0, 3},
                                       .shrink_axis_mask = 1},
        ReferenceStridedSliceErrorCase{
            .test_name = "InputElementCountOverflow",
            .dims = std::vector<int32_t>{65536, 65536, 65536, 65536},
            .rank = 4,
            .begin = std::vector<int32_t>{0, 0, 0, 0},
            .end = std::vector<int32_t>{65536, 65536, 65536, 65536},
            .strides = std::vector<int32_t>{1, 1, 1, 1}},
        ReferenceStridedSliceErrorCase{
            .test_name = "InputStridesOverflow",
            .dims = std::vector<int32_t>{1, 65536, 65536, 65536, 65536},
            .rank = 5,
            .begin = std::vector<int32_t>{0, 0, 0, 0, 0},
            .end = std::vector<int32_t>{1, 1, 1, 1, 1},
            .strides = std::vector<int32_t>{1, 1, 1, 1, 1}}),
    [](const ::testing::TestParamInfo<ReferenceStridedSliceErrorCase>& info) {
      return info.param.test_name;
    });

TEST(SliceOpTest, ReferenceStridedSliceScalarNullInputReturnsInvalidArgument) {
  int32_t out = -99;

  EXPECT_THAT(ReferenceStridedSlice<int32_t>(
                  /*input_data=*/nullptr, /*input_dims=*/nullptr, /*rank=*/0,
                  /*begin=*/nullptr, /*end=*/nullptr, /*strides=*/nullptr,
                  /*begin_mask=*/0, /*end_mask=*/0, /*ellipsis_mask=*/0,
                  /*new_axis_mask=*/0, /*shrink_axis_mask=*/0, &out),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_EQ(out, -99);
}

TEST(SliceOpTest, ReferenceStridedSliceScalarNullOutputReturnsInvalidArgument) {
  static constexpr int32_t kInput = 123;

  EXPECT_THAT(
      ReferenceStridedSlice<int32_t>(
          &kInput, /*input_dims=*/nullptr, /*rank=*/0, /*begin=*/nullptr,
          /*end=*/nullptr, /*strides=*/nullptr, /*begin_mask=*/0,
          /*end_mask=*/0, /*ellipsis_mask=*/0, /*new_axis_mask=*/0,
          /*shrink_axis_mask=*/0, /*output_data=*/nullptr),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SliceOpTest, ReferenceStridedSliceNullInputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<int32_t, 1> kBegin = {0};
  static constexpr std::array<int32_t, 1> kEnd = {4};
  static constexpr std::array<int32_t, 1> kStrides = {1};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferenceStridedSlice<int32_t>(
                  /*input_data=*/nullptr, kDims.data(), /*rank=*/1,
                  kBegin.data(), kEnd.data(), kStrides.data(), /*begin_mask=*/0,
                  /*end_mask=*/0, /*ellipsis_mask=*/0, /*new_axis_mask=*/0,
                  /*shrink_axis_mask=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-99));
}

TEST(SliceOpTest, ReferenceStridedSliceNullOutputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 4> kInput = {0, 1, 2, 3};
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<int32_t, 1> kBegin = {0};
  static constexpr std::array<int32_t, 1> kEnd = {4};
  static constexpr std::array<int32_t, 1> kStrides = {1};

  EXPECT_THAT(ReferenceStridedSlice<int32_t>(
                  kInput.data(), kDims.data(), /*rank=*/1, kBegin.data(),
                  kEnd.data(), kStrides.data(), /*begin_mask=*/0,
                  /*end_mask=*/0, /*ellipsis_mask=*/0, /*new_axis_mask=*/0,
                  /*shrink_axis_mask=*/0, /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SliceOpTest, StridedSliceRejectsEllipsisMaskAndOffset) {
  auto make_options = [](int32_t ellipsis_mask, bool offset) {
    auto options = std::make_unique<tflite::StridedSliceOptionsT>();
    options->ellipsis_mask = ellipsis_mask;
    options->offset = offset;
    TflOptions tfl_options;
    tfl_options.type = tflite::BuiltinOptions_StridedSliceOptions;
    tfl_options.value = options.release();
    return tfl_options;
  };

  SliceTestShapeInferenceContext ellipsis_ctx(
      {{2, 3, 4}, {2}, {2}, {2}}, make_options(/*ellipsis_mask=*/1, false));
  InferenceResult result;
  EXPECT_EQ(InferStridedSlice(ellipsis_ctx, result),
            kLiteRtStatusErrorUnsupported);

  SliceTestShapeInferenceContext offset_ctx(
      {{2, 3, 4}, {3}, {3}, {3}}, make_options(/*ellipsis_mask=*/0, true));
  EXPECT_EQ(InferStridedSlice(offset_ctx, result),
            kLiteRtStatusErrorUnsupported);
}

}  // namespace
}  // namespace litert::internal
