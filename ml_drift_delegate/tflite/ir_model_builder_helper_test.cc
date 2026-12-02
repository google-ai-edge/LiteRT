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

#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"

namespace litert::ml_drift::ir {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

TfLiteTensor MakeConstTensor(TfLiteType dtype, TfLiteIntArray* dims,
                             const void* buf, size_t bytes) {
  TfLiteTensor t{};
  t.type = dtype;
  t.dims = dims;
  t.data.raw_const = static_cast<const char*>(buf);
  t.bytes = bytes;
  t.allocation_type = kTfLiteMmapRo;
  return t;
}

TEST(IrModelBuilderHelperTest, ExtractTensorShape) {
  TfLiteIntArray* dims = TfLiteIntArrayCreate(0);
  EXPECT_EQ(ExtractTensorShape(dims), ::ml_drift::BHWDC(1, 1, 1, 1, 1));
  TfLiteIntArrayFree(dims);

  dims = TfLiteIntArrayCreate(1);
  dims->data[0] = 4;
  EXPECT_EQ(ExtractTensorShape(dims), ::ml_drift::BHWDC(4, 1, 1, 1, 1));
  TfLiteIntArrayFree(dims);

  dims = TfLiteIntArrayCreate(2);
  dims->data[0] = 2;
  dims->data[1] = 3;
  EXPECT_EQ(ExtractTensorShape(dims), ::ml_drift::BHWDC(2, 1, 1, 1, 3));
  TfLiteIntArrayFree(dims);

  dims = TfLiteIntArrayCreate(3);
  dims->data[0] = 2;
  dims->data[1] = 3;
  dims->data[2] = 4;
  EXPECT_EQ(ExtractTensorShape(dims), ::ml_drift::BHWDC(2, 1, 3, 1, 4));
  TfLiteIntArrayFree(dims);

  dims = TfLiteIntArrayCreate(4);
  dims->data[0] = 1;
  dims->data[1] = 2;
  dims->data[2] = 3;
  dims->data[3] = 4;
  EXPECT_EQ(ExtractTensorShape(dims), ::ml_drift::BHWDC(1, 2, 3, 1, 4));
  TfLiteIntArrayFree(dims);

  dims = TfLiteIntArrayCreate(5);
  dims->data[0] = 1;
  dims->data[1] = 2;
  dims->data[2] = 3;
  dims->data[3] = 4;
  dims->data[4] = 5;
  EXPECT_EQ(ExtractTensorShape(dims), ::ml_drift::BHWDC(1, 2, 3, 4, 5));
  TfLiteIntArrayFree(dims);
}

TEST(IrModelBuilderHelperTest, GetConcatAxis) {
  EXPECT_EQ(GetConcatAxis({::ml_drift::BHWDC(1, 2, 3, 1, 5)},
                          ::ml_drift::BHWDC(2, 2, 3, 1, 5)),
            ::ml_drift::Axis::kBatch);
  EXPECT_EQ(GetConcatAxis({::ml_drift::BHWDC(1, 2, 3, 1, 5)},
                          ::ml_drift::BHWDC(1, 4, 3, 1, 5)),
            ::ml_drift::Axis::kHeight);
  EXPECT_EQ(GetConcatAxis({::ml_drift::BHWDC(1, 2, 3, 1, 5)},
                          ::ml_drift::BHWDC(1, 2, 6, 1, 5)),
            ::ml_drift::Axis::kWidth);
  EXPECT_EQ(GetConcatAxis({::ml_drift::BHWDC(1, 2, 3, 1, 5)},
                          ::ml_drift::BHWDC(1, 2, 3, 2, 5)),
            ::ml_drift::Axis::kDepth);
  EXPECT_EQ(GetConcatAxis({::ml_drift::BHWDC(1, 2, 3, 1, 5)},
                          ::ml_drift::BHWDC(1, 2, 3, 1, 10)),
            ::ml_drift::Axis::kChannels);
}

TEST(IrModelBuilderHelperTest, UpdatePadding) {
  ::ml_drift::DepthwiseConvolution2DAttributes attr;
  attr.weights
      .emplace<::ml_drift::Tensor<::ml_drift::OHWI,
                                  ::ml_drift::DataType::kFloat32>>()
      .shape = ::ml_drift::OHWI(1, 3, 3, 1);
  attr.strides = ::ml_drift::HW(2, 2);
  attr.dilations = ::ml_drift::HW(1, 1);
  UpdatePadding(kTfLitePaddingSame, ::ml_drift::BHWDC(1, 7, 7, 1, 1), &attr);
  EXPECT_EQ(attr.padding.prepended, ::ml_drift::HW(1, 1));
  EXPECT_EQ(attr.padding.appended, ::ml_drift::HW(1, 1));
  UpdatePadding(kTfLitePaddingValid, ::ml_drift::BHWDC(1, 7, 7, 1, 1), &attr);
  EXPECT_EQ(attr.padding.prepended, ::ml_drift::HW(0, 0));
  EXPECT_EQ(attr.padding.appended, ::ml_drift::HW(0, 0));
}

TEST(IrModelBuilderHelperTest, CopyFloat32DataUnquantizedConstants) {
  {
    int32_t data[4] = {-2, 0, 3, 42};
    TfLiteIntArray* dims = TfLiteIntArrayCreate(1);
    dims->data[0] = 4;
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteInt32, dims, data, sizeof(data));
    tensor.quantization = {kTfLiteNoQuantization, nullptr};
    float dst[4] = {};
    CopyFloat32Data(&tensor, dst);
    EXPECT_THAT(dst, ElementsAre(-2.0f, 0.0f, 3.0f, 42.0f));
    TfLiteIntArrayFree(dims);
  }
  {
    uint8_t data[3] = {0, 128, 255};
    TfLiteIntArray* dims = TfLiteIntArrayCreate(1);
    dims->data[0] = 3;
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteUInt8, dims, data, sizeof(data));
    tensor.quantization = {kTfLiteNoQuantization, nullptr};
    float dst[3] = {};
    CopyFloat32Data(&tensor, dst);
    EXPECT_THAT(dst, ElementsAre(0.0f, 128.0f, 255.0f));
    TfLiteIntArrayFree(dims);
  }
  {
    int8_t data[3] = {-5, 0, 7};
    TfLiteIntArray* dims = TfLiteIntArrayCreate(1);
    dims->data[0] = 3;
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteInt8, dims, data, sizeof(data));
    tensor.quantization = {kTfLiteNoQuantization, nullptr};
    float dst[3] = {};
    CopyFloat32Data(&tensor, dst);
    EXPECT_THAT(dst, ElementsAre(-5.0f, 0.0f, 7.0f));
    TfLiteIntArrayFree(dims);
  }
  {
    bool data[2] = {false, true};
    TfLiteIntArray* dims = TfLiteIntArrayCreate(1);
    dims->data[0] = 2;
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteBool, dims, data, sizeof(data));
    tensor.quantization = {kTfLiteNoQuantization, nullptr};
    float dst[2] = {};
    CopyFloat32Data(&tensor, dst);
    EXPECT_THAT(dst, ElementsAre(0.0f, 1.0f));
    TfLiteIntArrayFree(dims);
  }
}

TEST(IrModelBuilderHelperTest, CopyFloat32DataAffinePerTensorAndPerChannel) {
  // Per-tensor affine quantization.
  {
    int8_t data[4] = {-2, 0, 2, 4};
    TfLiteIntArray* dims = TfLiteIntArrayCreate(1);
    dims->data[0] = 4;
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteInt8, dims, data, sizeof(data));
    TfLiteFloatArray* scales = TfLiteFloatArrayCreate(1);
    scales->data[0] = 0.5f;
    TfLiteIntArray* zero_points = TfLiteIntArrayCreate(1);
    zero_points->data[0] = 2;
    TfLiteAffineQuantization quant = {
        .scale = scales, .zero_point = zero_points, .quantized_dimension = 0};
    tensor.quantization = {kTfLiteAffineQuantization, &quant};
    tensor.params = {.scale = 0.5f, .zero_point = 2};

    float dst[4] = {};
    CopyFloat32Data(&tensor, dst);
    EXPECT_THAT(dst, ElementsAre(-2.0f, -1.0f, 0.0f, 1.0f));

    TfLiteFloatArrayFree(scales);
    TfLiteIntArrayFree(zero_points);
    TfLiteIntArrayFree(dims);
  }

  // Per-channel affine quantization with broadcast single zero point.
  {
    int8_t data[4] = {1, 2, 3, 4};
    TfLiteIntArray* dims = TfLiteIntArrayCreate(2);
    dims->data[0] = 2;
    dims->data[1] = 2;
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteInt8, dims, data, sizeof(data));
    TfLiteFloatArray* scales = TfLiteFloatArrayCreate(2);
    scales->data[0] = 2.0f;
    scales->data[1] = 0.5f;
    TfLiteIntArray* zero_points = TfLiteIntArrayCreate(1);
    zero_points->data[0] = 1;
    TfLiteAffineQuantization quant = {
        .scale = scales, .zero_point = zero_points, .quantized_dimension = 0};
    tensor.quantization = {kTfLiteAffineQuantization, &quant};

    float dst[4] = {};
    CopyFloat32Data(&tensor, dst);
    EXPECT_THAT(dst, ElementsAre(0.0f, 2.0f, 1.0f, 1.5f));

    TfLiteFloatArrayFree(scales);
    TfLiteIntArrayFree(zero_points);
    TfLiteIntArrayFree(dims);
  }
}

TEST(IrModelBuilderHelperTest,
     DequantizeConstantTensorRejectsNonAffineAndMalformedAffine) {
  int8_t data[4] = {1, 2, 3, 4};
  TfLiteIntArray* dims = TfLiteIntArrayCreate(2);
  dims->data[0] = 2;
  dims->data[1] = 2;
  float dst[4] = {9.0f, 9.0f, 9.0f, 9.0f};

  // Blockwise V2 quantization: must return UnimplementedError and not crash.
  {
    TfLiteIntArray* bshape = TfLiteIntArrayCreate(2);
    bshape->data[0] = 1;
    bshape->data[1] = 2;
    TfLiteBlockwiseQuantizationV2 bw = {
        .scale = 1, .zero_point = kTfLiteOptionalTensor, .block_shape = bshape};
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteInt8, dims, data, sizeof(data));
    tensor.quantization = {kTfLiteBlockwiseQuantizationV2, &bw};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kUnimplemented));
    CopyFloat32Data(&tensor, dst);
    EXPECT_THAT(dst, ElementsAre(0.0f, 0.0f, 0.0f, 0.0f));
    TfLiteIntArrayFree(bshape);
  }

  // Malformed affine quantization: null params / empty scale.
  {
    TfLiteTensor tensor =
        MakeConstTensor(kTfLiteInt8, dims, data, sizeof(data));
    tensor.quantization = {kTfLiteAffineQuantization, nullptr};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kInvalidArgument));

    TfLiteFloatArray* empty_scales = TfLiteFloatArrayCreate(0);
    TfLiteIntArray* valid_zp = TfLiteIntArrayCreate(1);
    valid_zp->data[0] = 0;
    TfLiteAffineQuantization quant_empty_scale = {
        .scale = empty_scales,
        .zero_point = valid_zp,
        .quantized_dimension = 0,
    };
    tensor.quantization = {kTfLiteAffineQuantization, &quant_empty_scale};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kInvalidArgument));
    TfLiteFloatArrayFree(empty_scales);
    TfLiteIntArrayFree(valid_zp);

    // Null or empty zero_point.
    TfLiteFloatArray* valid_scales = TfLiteFloatArrayCreate(2);
    valid_scales->data[0] = 1.0f;
    valid_scales->data[1] = 1.0f;
    TfLiteIntArray* empty_zp = TfLiteIntArrayCreate(0);
    TfLiteAffineQuantization quant_null_zp = {
        .scale = valid_scales,
        .zero_point = nullptr,
        .quantized_dimension = 0,
    };
    tensor.quantization = {kTfLiteAffineQuantization, &quant_null_zp};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kInvalidArgument));

    TfLiteAffineQuantization quant_empty_zp = {
        .scale = valid_scales,
        .zero_point = empty_zp,
        .quantized_dimension = 0,
    };
    tensor.quantization = {kTfLiteAffineQuantization, &quant_empty_zp};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kInvalidArgument));

    // Out-of-range quantized_dimension and undersized per-channel scale.
    TfLiteIntArray* one_zp = TfLiteIntArrayCreate(1);
    one_zp->data[0] = 0;
    TfLiteAffineQuantization quant_bad_dim = {
        .scale = valid_scales,
        .zero_point = one_zp,
        .quantized_dimension = 5,
    };
    tensor.quantization = {kTfLiteAffineQuantization, &quant_bad_dim};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kInvalidArgument));

    TfLiteIntArray* wider_dims = TfLiteIntArrayCreate(2);
    wider_dims->data[0] = 3;
    wider_dims->data[1] = 2;
    tensor.dims = wider_dims;
    TfLiteAffineQuantization quant_short_scale = {
        .scale = valid_scales,
        .zero_point = one_zp,
        .quantized_dimension = 0,
    };
    tensor.quantization = {kTfLiteAffineQuantization, &quant_short_scale};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kInvalidArgument));

    // Null dims.
    tensor.dims = nullptr;
    tensor.quantization = {kTfLiteNoQuantization, nullptr};
    EXPECT_THAT(DequantizeConstantTensor(tensor, data, dst),
                StatusIs(absl::StatusCode::kInvalidArgument));

    TfLiteIntArrayFree(wider_dims);
    TfLiteFloatArrayFree(valid_scales);
    TfLiteIntArrayFree(empty_zp);
    TfLiteIntArrayFree(one_zp);
  }

  TfLiteIntArrayFree(dims);
}

}  // namespace
}  // namespace litert::ml_drift::ir
