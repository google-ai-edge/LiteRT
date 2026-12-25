// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/tflite/support/support_aux.h"

#include <cstdint>
#include <limits>
#include <string>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"

namespace litert::ml_drift::ir {
namespace {

using ::testing::HasSubstr;
using ::testing::status::StatusIs;

TEST(SupportAuxTest, CheckFusedActivation) {
  // Check that the activation is rejected if the node has 2 outputs.
  TfLiteNode node;
  node.outputs = TfLiteIntArrayCreate(2);
  EXPECT_THAT(CheckFusedActivation(&node, kTfLiteActNone),
              StatusIs(absl::StatusCode::kInvalidArgument));
  TfLiteIntArrayFree(node.outputs);
  // Check that the activation is accepted if the node has 1 output.
  node.outputs = TfLiteIntArrayCreate(1);
  EXPECT_OK(CheckFusedActivation(&node, kTfLiteActNone));
  EXPECT_OK(CheckFusedActivation(&node, kTfLiteActRelu));
  EXPECT_OK(CheckFusedActivation(&node, kTfLiteActReluN1To1));
  EXPECT_OK(CheckFusedActivation(&node, kTfLiteActRelu6));
  EXPECT_OK(CheckFusedActivation(&node, kTfLiteActTanh));
  EXPECT_OK(CheckFusedActivation(&node, kTfLiteActSigmoid));
  EXPECT_OK(CheckFusedActivation(&node, kTfLiteActSignBit));
  TfLiteIntArrayFree(node.outputs);
}

// Test fixture for CheckPopulateTensor tests.
class CheckPopulateTensorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    tensor_.quantization.type = kTfLiteAffineQuantization;
    quant_params_.quantized_dimension = 0;
    scale_arr_ = TfLiteFloatArrayCreate(1);
    zp_arr_ = TfLiteIntArrayCreate(1);
    quant_params_.scale = scale_arr_;
    quant_params_.zero_point = zp_arr_;
    tensor_.quantization.params = &quant_params_;
    dims_ = TfLiteIntArrayCreate(4);
    dims_->data[0] = 1;
    dims_->data[1] = 1;
    dims_->data[2] = 1;
    dims_->data[3] = 1;
    tensor_.dims = dims_;
    tensor_.bytes = 4 * sizeof(int);
    tensor_.name = "test_tensor";
  }

  void TearDown() override {
    TfLiteFloatArrayFree(scale_arr_);
    TfLiteIntArrayFree(zp_arr_);
    TfLiteIntArrayFree(dims_);
  }

  TfLiteTensor tensor_;
  TfLiteAffineQuantization quant_params_;
  TfLiteFloatArray* scale_arr_;
  TfLiteIntArray* zp_arr_;
  TfLiteIntArray* dims_;
};

TEST_F(CheckPopulateTensorTest, ValidTensors) {
  tensor_.bytes = 1;
  EXPECT_OK((CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
      &tensor_, /*enable_spanned_weights=*/false)));
  EXPECT_OK((CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4>(
      &tensor_, /*enable_spanned_weights=*/false)));
  EXPECT_OK((CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
      &tensor_, /*enable_spanned_weights=*/true)));
  EXPECT_OK((CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4>(
      &tensor_, /*enable_spanned_weights=*/true)));
  EXPECT_OK(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>(
          &tensor_, /*enable_spanned_weights=*/false)));
  EXPECT_OK(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>(
          &tensor_, /*enable_spanned_weights=*/true)));
  EXPECT_OK(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat16>(
          &tensor_, /*enable_spanned_weights=*/false)));
}


TEST_F(CheckPopulateTensorTest, InvalidQuantizationType) {
  tensor_.quantization.type = kTfLiteNoQuantization;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("quantization.type must be "
                         "kTfLiteAffineQuantization")));
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("quantization.type must be "
                         "kTfLiteAffineQuantization")));
}

TEST_F(CheckPopulateTensorTest, InvalidQuantizedDimension) {
  quant_params_.quantized_dimension = 1;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("quantized_dimension must be 0")));
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt4>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("quantized_dimension must be 0")));
}

TEST_F(CheckPopulateTensorTest, NullQuantParams) {
  quant_params_.scale = nullptr;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("scale must not be null")));
  quant_params_.scale = scale_arr_;
  quant_params_.zero_point = nullptr;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("zero_point must not be null")));
  quant_params_.zero_point = zp_arr_;
}

TEST_F(CheckPopulateTensorTest, UnsupportedTypeForZeroCopy) {
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat16>(
          &tensor_, /*enable_spanned_weights=*/true)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unsupported type for zero-copy")));
}

TEST_F(CheckPopulateTensorTest, DimSizeMismatch) {
  TfLiteIntArray* old_dims = tensor_.dims;
  tensor_.dims = TfLiteIntArrayCreate(1);
  tensor_.dims->data[0] = 1;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Expected 2D, 4D, or 5D quantized tensor: test_tensor")));
  TfLiteIntArrayFree(tensor_.dims);
  tensor_.dims = old_dims;
}

TEST_F(CheckPopulateTensorTest, InvalidQuantizedDims) {
  TfLiteIntArray* old_dims = tensor_.dims;
  // Test 1D
  tensor_.dims = TfLiteIntArrayCreate(1);
  tensor_.dims->data[0] = 1;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Expected 2D, 4D, or 5D quantized tensor: test_tensor")));
  TfLiteIntArrayFree(tensor_.dims);

  // Test 3D
  tensor_.dims = TfLiteIntArrayCreate(3);
  tensor_.dims->data[0] = 1;
  tensor_.dims->data[1] = 1;
  tensor_.dims->data[2] = 1;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Expected 2D, 4D, or 5D quantized tensor: test_tensor")));
  TfLiteIntArrayFree(tensor_.dims);
  tensor_.dims = old_dims;
}

TEST_F(CheckPopulateTensorTest, CheckAllDimensionsForNonFloat) {
  TfLiteIntArray* old_dims = tensor_.dims;
  // Test FLOAT16 with mismatched dims (expects 4D for OHWI)
  tensor_.dims = TfLiteIntArrayCreate(2);
  tensor_.dims->data[0] = 1;
  tensor_.dims->data[1] = 1;
  EXPECT_THAT(
      (CheckPopulateTensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat16>(
          &tensor_, /*enable_spanned_weights=*/false)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Expected a 4D tensor of shape OxHxWxI")));
  TfLiteIntArrayFree(tensor_.dims);
  tensor_.dims = old_dims;
}

TEST(SupportAuxTest, ValidateTensorIds) {
  TfLiteContext context;
  context.tensors_size = 5;
  std::string error;

  // Valid ID.
  EXPECT_TRUE(ValidateTensorId(context, 0, "test_tensor", error));
  EXPECT_TRUE(ValidateTensorId(context, 4, "test_tensor", error));

  // Invalid ID: out of range.
  EXPECT_FALSE(ValidateTensorId(context, 5, "test_tensor", error));
  EXPECT_THAT(error, HasSubstr("Invalid tensor ID for test_tensor: 5"));

  // Invalid ID: negative (not optional).
  EXPECT_FALSE(ValidateTensorId(context, -2, "test_tensor", error));
  EXPECT_THAT(error, HasSubstr("Invalid tensor ID for test_tensor: -2"));

  // Optional tensor ID (not supported by default).
  EXPECT_FALSE(
      ValidateTensorId(context, kTfLiteOptionalTensor, "test_tensor", error));
  EXPECT_THAT(error, HasSubstr("Invalid tensor ID for test_tensor: -1"));
}

TEST(SupportAuxTest, CheckFloat32SourceTensor) {
  TfLiteTensor tensor = {};
  TfLiteIntArray* dims = TfLiteIntArrayCreate(1);
  dims->data[0] = 2;
  tensor.dims = dims;

  // Null data / non-null sparsity / null dims / byte size mismatch.
  float f32_data[2] = {1.0f, 2.0f};
  tensor.type = kTfLiteFloat32;
  tensor.bytes = sizeof(f32_data);
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  tensor.data.f = f32_data;
  EXPECT_OK(CheckFloat32SourceTensor(tensor));

  TfLiteSparsity sparsity = {};
  tensor.sparsity = &sparsity;
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kUnimplemented));
  tensor.sparsity = nullptr;

  tensor.bytes = sizeof(float);  // Too small.
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));
  tensor.bytes = sizeof(f32_data) * 2;  // Too large.
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Integer types require kTfLiteAffineQuantization with valid scale.
  int32_t i32_data[2] = {1, 2};
  tensor.type = kTfLiteInt32;
  tensor.data.i32 = i32_data;
  tensor.bytes = sizeof(i32_data);
  tensor.quantization = {kTfLiteNoQuantization, nullptr};
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  TfLiteAffineQuantization quant_params = {};
  quant_params.scale = TfLiteFloatArrayCreate(1);
  quant_params.scale->data[0] = 0.5f;
  tensor.quantization = {kTfLiteAffineQuantization, &quant_params};
  EXPECT_OK(CheckFloat32SourceTensor(tensor));

  // Per-channel quantization requires zero_point and matching dimension.
  TfLiteFloatArrayFree(quant_params.scale);
  quant_params.scale = TfLiteFloatArrayCreate(2);
  quant_params.scale->data[0] = 0.5f;
  quant_params.scale->data[1] = 0.25f;
  quant_params.quantized_dimension = 0;
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  quant_params.zero_point = TfLiteIntArrayCreate(2);
  quant_params.zero_point->data[0] = 0;
  quant_params.zero_point->data[1] = 0;
  EXPECT_OK(CheckFloat32SourceTensor(tensor));

  TfLiteFloatArrayFree(quant_params.scale);
  TfLiteIntArrayFree(quant_params.zero_point);
  TfLiteIntArrayFree(dims);
}

TEST(SupportAuxTest, CheckFloat32SourceTensorRejectsInvalidDimsAndEmptyPc) {
  float f32_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  TfLiteTensor tensor = {};
  tensor.type = kTfLiteFloat32;
  tensor.data.f = f32_data;
  tensor.bytes = sizeof(f32_data);

  // Null dims and negative rank are rejected.
  tensor.dims = nullptr;
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  TfLiteIntArray neg_rank = {-1};
  tensor.dims = &neg_rank;
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Even count of negative dims ({-2, -2}, naive product == 4) is rejected.
  TfLiteIntArray* neg_dims = TfLiteIntArrayCreate(2);
  neg_dims->data[0] = -2;
  neg_dims->data[1] = -2;
  tensor.dims = neg_dims;
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));
  TfLiteIntArrayFree(neg_dims);

  // Zero dim followed by negative dim ({0, -1}) is rejected.
  TfLiteIntArray* zero_neg_dims = TfLiteIntArrayCreate(2);
  zero_neg_dims->data[0] = 0;
  zero_neg_dims->data[1] = -1;
  tensor.dims = zero_neg_dims;
  tensor.bytes = 0;
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));
  TfLiteIntArrayFree(zero_neg_dims);

  // Element count overflow is rejected.
  TfLiteIntArray* overflow_dims = TfLiteIntArrayCreate(3);
  overflow_dims->data[0] = std::numeric_limits<int>::max();
  overflow_dims->data[1] = std::numeric_limits<int>::max();
  overflow_dims->data[2] = std::numeric_limits<int>::max();
  tensor.dims = overflow_dims;
  tensor.bytes = sizeof(f32_data);
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));
  TfLiteIntArrayFree(overflow_dims);

  // Packed INT4 requires ceil(elements / 2) bytes.
  int8_t i4_data[2] = {0, 0};
  TfLiteIntArray* odd_dims = TfLiteIntArrayCreate(1);
  odd_dims->data[0] = 3;
  TfLiteAffineQuantization quant_params = {};
  quant_params.scale = TfLiteFloatArrayCreate(1);
  quant_params.scale->data[0] = 0.5f;
  tensor.type = kTfLiteInt4;
  tensor.data.int8 = i4_data;
  tensor.dims = odd_dims;
  tensor.quantization = {kTfLiteAffineQuantization, &quant_params};
  tensor.bytes = 1;  // Too small for 3 int4 elements.
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));
  tensor.bytes = 2;
  EXPECT_OK(CheckFloat32SourceTensor(tensor));
  TfLiteIntArrayFree(odd_dims);

  // Zero-element per-channel quantized tensor ({0, 2}) is rejected because
  // PerChannelDequantize unconditionally indexes element 0.
  int8_t i8_dummy = 0;
  TfLiteIntArray* empty_pc_dims = TfLiteIntArrayCreate(2);
  empty_pc_dims->data[0] = 0;
  empty_pc_dims->data[1] = 2;
  TfLiteFloatArrayFree(quant_params.scale);
  quant_params.scale = TfLiteFloatArrayCreate(2);
  quant_params.scale->data[0] = 0.5f;
  quant_params.scale->data[1] = 0.25f;
  quant_params.zero_point = TfLiteIntArrayCreate(2);
  quant_params.zero_point->data[0] = 0;
  quant_params.zero_point->data[1] = 0;
  quant_params.quantized_dimension = 1;
  tensor.type = kTfLiteInt8;
  tensor.data.int8 = &i8_dummy;
  tensor.dims = empty_pc_dims;
  tensor.bytes = 0;
  EXPECT_THAT(CheckFloat32SourceTensor(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Zero-element per-tensor quantized tensor remains valid.
  TfLiteFloatArrayFree(quant_params.scale);
  quant_params.scale = TfLiteFloatArrayCreate(1);
  quant_params.scale->data[0] = 0.5f;
  EXPECT_OK(CheckFloat32SourceTensor(tensor));

  TfLiteFloatArrayFree(quant_params.scale);
  TfLiteIntArrayFree(quant_params.zero_point);
  TfLiteIntArrayFree(empty_pc_dims);
}

}  // namespace
}  // namespace litert::ml_drift::ir
