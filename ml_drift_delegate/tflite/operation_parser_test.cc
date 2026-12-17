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

#include "ml_drift_delegate/tflite/operation_parser.h"

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <list>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/testing/matchers.h"

namespace litert::ml_drift {
namespace {

using ::testing::Not;
using ::testing::status::IsOk;
using ::testing::tflite::SimpleConstTensor;

// Convenience wrapper for TfLiteIntArray that frees it at destruction.
struct TfLiteIntArrayWrapper {
  TfLiteIntArrayWrapper() : ptr(TfLiteIntArrayCreate(0)) {}  // for `= {}`
  TfLiteIntArrayWrapper(std::initializer_list<int> il)
      : ptr(TfLiteIntArrayCreate(il.size())) {
    std::memcpy(ptr->data, std::data(il), il.size() * sizeof(int));
  }
  ~TfLiteIntArrayWrapper() { TfLiteIntArrayFree(ptr); }
  TfLiteIntArray* ptr;
};

TEST(OperationParserTest, CheckTensorShape) {
  {  // Success with 0D;
    TfLiteIntArrayWrapper dims = {};
    EXPECT_OK(CheckTensorShape(dims.ptr));
  }
  {  // Succeeds with 1D.
    TfLiteIntArrayWrapper dims = {42};
    EXPECT_OK(CheckTensorShape(dims.ptr));
  }
  {  // Succeeds with 2D.
    TfLiteIntArrayWrapper dims = {42, 69};
    EXPECT_OK(CheckTensorShape(dims.ptr));
  }
  {  // Succeeds with 3D.
    TfLiteIntArrayWrapper dims = {42, 69, 13};
    EXPECT_OK(CheckTensorShape(dims.ptr));
  }
  {  // Succeeds with 4D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50};
    EXPECT_OK(CheckTensorShape(dims.ptr));
  }
  {  // Succeeds with 5D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50, 87};
    EXPECT_OK(CheckTensorShape(dims.ptr));
  }
  {  // Fails with >=6D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50, 87, 99};
    EXPECT_THAT(CheckTensorShape(dims.ptr), Not(IsOk()));
  }
}

TEST(OperationParserTest, CheckAllDimensionsScalar) {
  {  // Succeeds with 0D.
    TfLiteIntArrayWrapper dims = {};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr));
  }
  {  // Succeeds with special 1D [1].
    TfLiteIntArrayWrapper dims = {1};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr));
  }
  {  // Fails with general 1D.
    TfLiteIntArrayWrapper dims = {42};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with special 2D [1, 1].
    TfLiteIntArrayWrapper dims = {1, 1};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr));
  }
  {  // Fails with general 2D.
    TfLiteIntArrayWrapper dims = {42, 69};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with special 3D [1, 1, 1].
    TfLiteIntArrayWrapper dims = {1, 1, 1};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr));
  }
  {  // Fails with general 3D.
    TfLiteIntArrayWrapper dims = {42, 69, 13};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with special 4D [1, 1, 1, 1].
    TfLiteIntArrayWrapper dims = {1, 1, 1, 1};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr));
  }
  {  // Fails with general 4D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Scalar>(dims.ptr), Not(IsOk()));
  }
}

TEST(OperationParserTest, CheckAllDimensionsLinear) {
  {  // Fails with 0D.
    TfLiteIntArrayWrapper dims = {};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Linear>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with 1D.
    TfLiteIntArrayWrapper dims = {42};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Linear>(dims.ptr));
  }
  {  // Succeeds with special 2D [1, x].
    TfLiteIntArrayWrapper dims = {1, 42};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Linear>(dims.ptr));
  }
  {  // Fails with general 2D.
    TfLiteIntArrayWrapper dims = {42, 69};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Linear>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with special 3D [1, 1, x].
    TfLiteIntArrayWrapper dims = {1, 1, 42};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Linear>(dims.ptr));
  }
  {  // Fails with general 3D.
    TfLiteIntArrayWrapper dims = {42, 69, 13};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Linear>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with special 4D [1, 1, 1, x].
    TfLiteIntArrayWrapper dims = {1, 1, 1, 42};
    EXPECT_OK(CheckAllDimensions<::ml_drift::Linear>(dims.ptr));
  }
  {  // Fails with general 4D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::Linear>(dims.ptr), Not(IsOk()));
  }
}

TEST(OperationParserTest, CheckAllDimensionsHw) {
  {  // Fails with 0D.
    TfLiteIntArrayWrapper dims = {};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HW>(dims.ptr), Not(IsOk()));
  }
  {  // Fails with 1D.
    TfLiteIntArrayWrapper dims = {42};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HW>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with 2D.
    TfLiteIntArrayWrapper dims = {42, 69};
    EXPECT_OK(CheckAllDimensions<::ml_drift::HW>(dims.ptr));
  }
  // TODO: who/impjdi - Should succeed with special 3D [1, x, y], but fails.
  // //third_party/ml_drift/common/operation_parser.cc;l=109-113;rcl=682602986
  // {
  //   TfLiteIntArrayWrapper dims = {1, 42, 69};
  //   EXPECT_OK(CheckAllDimensions<HW>(dims.ptr));
  // }
  {  // Fails with general 3D.
    TfLiteIntArrayWrapper dims = {42, 69, 13};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HW>(dims.ptr), Not(IsOk()));
  }
  // TODO: who/impjdi - Should succeed with special 4D [1, 1, x, y], but fails.
  // //third_party/ml_drift/common/operation_parser.cc;l=109-113;rcl=682602986
  // {
  //   TfLiteIntArrayWrapper dims = {1, 1, 42, 69};
  //   EXPECT_OK(CheckAllDimensions<HW>(dims.ptr));
  // }
  {  // Fails with general 4D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HW>(dims.ptr), Not(IsOk()));
  }
}

TEST(OperationParserTest, CheckAllDimensionsHWC) {
  {  // Fails with 0D.
    TfLiteIntArrayWrapper dims = {};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HWC>(dims.ptr), Not(IsOk()));
  }
  {  // Fails with 1D.
    TfLiteIntArrayWrapper dims = {42};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HWC>(dims.ptr), Not(IsOk()));
  }
  {  // Fails with 2D.
    TfLiteIntArrayWrapper dims = {42, 69};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HWC>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with 3D.
    TfLiteIntArrayWrapper dims = {42, 69, 13};
    EXPECT_OK(CheckAllDimensions<::ml_drift::HWC>(dims.ptr));
  }
  {  // Succeeds with special 4D [1, x, y, z].
    TfLiteIntArrayWrapper dims = {1, 42, 69, 13};
    EXPECT_OK(CheckAllDimensions<::ml_drift::HWC>(dims.ptr));
  }
  {  // Fails with general 4D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::HWC>(dims.ptr), Not(IsOk()));
  }
}

TEST(OperationParserTest, CheckAllDimensionsBHWC) {
  // In CheckAllDimensionsBWHC, it only check with CheckTensorShape.
  // Therefore 0 ~ 4D will be okay.
  ///
  // {  // Fails with 0D.
  //  TfLiteIntArrayWrapper dims = {};
  //  EXPECT_THAT(CheckAllDimensions(dims.ptr, &shape), Not(IsOk()));
  // }
  // TODO: who/impjdi - Should fail with 1D, but succeeds.
  // //third_party/ml_drift/common/model_builder_helper.cc;l=378;rcl=678476359
  // {
  //   TfLiteIntArrayWrapper dims = {42};
  //   EXPECT_THAT(CheckAllDimensions(dims.ptr, &shape), Not(IsOk()));
  // }
  // TODO: who/impjdi - Should fail with 2D, but succeeds.
  // //third_party/ml_drift/common/model_builder_helper.cc;l=378;rcl=678476359
  // {
  //   TfLiteIntArrayWrapper dims = {42, 69};
  //   EXPECT_THAT(CheckAllDimensions(dims.ptr, &shape), Not(IsOk()));
  // }
  // TODO: who/impjdi - Should fail with 3D, but succeeds.
  // //third_party/ml_drift/common/model_builder_helper.cc;l=378;rcl=678476359
  // {
  //   TfLiteIntArrayWrapper dims = {42, 69, 13};
  //   EXPECT_THAT(CheckAllDimensions(dims.ptr, &shape), Not(IsOk()));
  // }
  {  // Succeeds with 4D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50};
    EXPECT_OK(CheckAllDimensions<::ml_drift::BHWC>(dims.ptr));
  }
}

TEST(OperationParserTest, CheckAllDimensionsOHWI) {
  {  // Fails with 0D.
    TfLiteIntArrayWrapper dims = {};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::OHWI>(dims.ptr), Not(IsOk()));
  }
  {  // Fails with 1D.
    TfLiteIntArrayWrapper dims = {42};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::OHWI>(dims.ptr), Not(IsOk()));
  }
  {  // Fails with 2D.
    TfLiteIntArrayWrapper dims = {42, 69};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::OHWI>(dims.ptr), Not(IsOk()));
  }
  {  // Fails with 3D.
    TfLiteIntArrayWrapper dims = {42, 69, 13};
    EXPECT_THAT(CheckAllDimensions<::ml_drift::OHWI>(dims.ptr), Not(IsOk()));
  }
  {  // Succeeds with 4D.
    TfLiteIntArrayWrapper dims = {42, 69, 13, 50};
    EXPECT_OK(CheckAllDimensions<::ml_drift::OHWI>(dims.ptr));
  }
}

TEST(OperationParserTest, PreCheckCopyDataNonFloatSrc) {
  {  // Succeeds with float32 src.
    float data = 0.0f;
    SimpleConstTensor src(kTfLiteFloat32, {1}, absl::MakeSpan(&data, 1));
    uint32_t dst;
    EXPECT_OK(PreCheckCopyData(src, &dst));
  }
  {  // Fails with float16 src.
    ::ml_drift::half data(0.0f);
    SimpleConstTensor src(kTfLiteFloat16, {1}, absl::MakeSpan(&data, 1));
    uint16_t dst;
    EXPECT_THAT(PreCheckCopyData(src, &dst), Not(IsOk()));
  }
}

TEST(OperationParserTest, PreCheckCopyDataFloatSrc) {
  {  // Succeeds with float32 src.
    float data = 0.0f;
    SimpleConstTensor src(kTfLiteFloat32, {1}, absl::MakeSpan(&data, 1));
    float dst;
    EXPECT_OK(PreCheckCopyData(src, &dst));
  }
  {  // Succeeds with float16 src.
    ::ml_drift::half data(0.0f);
    SimpleConstTensor src(kTfLiteFloat16, {1}, absl::MakeSpan(&data, 1));
    float dst;
    EXPECT_OK(PreCheckCopyData(src, &dst));
  }
}

TEST(OperationParserTest, PreCheckCopyDataFloatRequiresAffineQuantization) {
  float dst = 0.0f;

  int32_t i32_val = 7;
  SimpleConstTensor i32_src(kTfLiteInt32, {1}, absl::MakeSpan(&i32_val, 1));
  EXPECT_THAT(PreCheckCopyData(i32_src, &dst), Not(IsOk()));

  uint8_t u8_val = 7;
  SimpleConstTensor u8_src(kTfLiteUInt8, {1}, absl::MakeSpan(&u8_val, 1));
  EXPECT_THAT(PreCheckCopyData(u8_src, &dst), Not(IsOk()));

  int8_t i8_val = -7;
  SimpleConstTensor i8_src(kTfLiteInt8, {1}, absl::MakeSpan(&i8_val, 1));
  EXPECT_THAT(PreCheckCopyData(i8_src, &dst), Not(IsOk()));

  // Affine quantization with null params or missing scale is rejected.
  u8_src.quantization.type = kTfLiteAffineQuantization;
  u8_src.quantization.params = nullptr;
  EXPECT_THAT(PreCheckCopyData(u8_src, &dst), Not(IsOk()));

  TfLiteAffineQuantization quant_params{};
  u8_src.quantization.params = &quant_params;
  EXPECT_THAT(PreCheckCopyData(u8_src, &dst), Not(IsOk()));

  // Per-tensor affine quantization does not read quant_params->zero_point in
  // DequantizeConstantTensor(), so symmetric tensors omitting it are valid.
  quant_params.scale = TfLiteFloatArrayCreate(1);
  quant_params.scale->data[0] = 0.25f;
  EXPECT_OK(PreCheckCopyData(u8_src, &dst));

  quant_params.zero_point = TfLiteIntArrayCreate(1);
  quant_params.zero_point->data[0] = 0;
  EXPECT_OK(PreCheckCopyData(u8_src, &dst));

  i32_src.quantization = {kTfLiteAffineQuantization, &quant_params};
  EXPECT_OK(PreCheckCopyData(i32_src, &dst));

  // Per-channel quantization requires non-empty zero_point, valid
  // quantized_dimension, and matching dim size.
  int8_t pc_data[2] = {1, 2};
  SimpleConstTensor pc_src(kTfLiteInt8, {1, 2}, absl::MakeSpan(pc_data, 2));
  TfLiteFloatArrayFree(quant_params.scale);
  quant_params.scale = TfLiteFloatArrayCreate(2);
  quant_params.scale->data[0] = 0.5f;
  quant_params.scale->data[1] = 0.25f;
  quant_params.quantized_dimension = 1;  // dims[1] == 2
  pc_src.quantization = {kTfLiteAffineQuantization, &quant_params};

  TfLiteIntArray* saved_zp = quant_params.zero_point;
  quant_params.zero_point = nullptr;
  EXPECT_THAT(PreCheckCopyData(pc_src, &dst), Not(IsOk()));
  quant_params.zero_point = saved_zp;

  quant_params.quantized_dimension = 0;  // dims[0] == 1 != 2
  EXPECT_THAT(PreCheckCopyData(pc_src, &dst), Not(IsOk()));

  quant_params.quantized_dimension = 1;  // dims[1] == 2
  TfLiteIntArray* mismatched_zp = TfLiteIntArrayCreate(3);
  mismatched_zp->data[0] = 0;
  mismatched_zp->data[1] = 0;
  mismatched_zp->data[2] = 0;
  quant_params.zero_point = mismatched_zp;
  EXPECT_THAT(PreCheckCopyData(pc_src, &dst), Not(IsOk()));
  TfLiteIntArrayFree(mismatched_zp);
  quant_params.zero_point = saved_zp;

  quant_params.quantized_dimension = 1;  // dims[1] == 2
  EXPECT_OK(PreCheckCopyData(pc_src, &dst));

  TfLiteFloatArrayFree(quant_params.scale);
  TfLiteIntArrayFree(quant_params.zero_point);
  u8_src.quantization = {kTfLiteNoQuantization, nullptr};
  i32_src.quantization = {kTfLiteNoQuantization, nullptr};
  pc_src.quantization = {kTfLiteNoQuantization, nullptr};
}

TEST(OperationParserTest, PreCheckFloat32SourceTensorEdgeCases) {
  float dst = 0.0f;
  float f32_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  TfLiteTensor tensor = {};
  tensor.type = kTfLiteFloat32;
  tensor.data.f = f32_data;
  tensor.bytes = sizeof(f32_data);

  // Null dims and negative rank are rejected.
  tensor.dims = nullptr;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));

  TfLiteIntArray neg_rank = {-1};
  tensor.dims = &neg_rank;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));

  // Even count of negative dims ({-2, -2}, naive product == 4) is rejected.
  TfLiteIntArrayWrapper neg_dims = {-2, -2};
  tensor.dims = neg_dims.ptr;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));

  // Zero dim followed by negative dim ({0, -1}) is rejected.
  TfLiteIntArrayWrapper zero_neg_dims = {0, -1};
  tensor.dims = zero_neg_dims.ptr;
  tensor.bytes = 0;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));

  // Element count overflow is rejected.
  TfLiteIntArrayWrapper overflow_dims = {std::numeric_limits<int>::max(),
                                         std::numeric_limits<int>::max(),
                                         std::numeric_limits<int>::max()};
  tensor.dims = overflow_dims.ptr;
  tensor.bytes = sizeof(f32_data);
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));

  // Float32 byte-size mismatch (too small or too large) and sparsity rejected.
  TfLiteIntArrayWrapper dims_4 = {4};
  tensor.dims = dims_4.ptr;
  EXPECT_OK(PreCheckCopyData(tensor, &dst));
  tensor.bytes = sizeof(float) * 2;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));
  tensor.bytes = sizeof(float) * 8;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));
  tensor.bytes = sizeof(f32_data);

  TfLiteSparsity sparsity = {};
  tensor.sparsity = &sparsity;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));
  tensor.sparsity = nullptr;

  // Packed INT4 requires ceil(elements / 2) bytes.
  int8_t i4_data[2] = {0, 0};
  TfLiteIntArrayWrapper odd_dims = {3};
  TfLiteAffineQuantization quant_params = {};
  quant_params.scale = TfLiteFloatArrayCreate(1);
  quant_params.scale->data[0] = 0.5f;
  tensor.type = kTfLiteInt4;
  tensor.data.int8 = i4_data;
  tensor.dims = odd_dims.ptr;
  tensor.quantization = {kTfLiteAffineQuantization, &quant_params};
  tensor.bytes = 1;  // Too small for 3 int4 elements.
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));
  tensor.bytes = 2;
  EXPECT_OK(PreCheckCopyData(tensor, &dst));

  // Zero-element per-channel quantized tensor ({0, 2}) is rejected because
  // PerChannelDequantize unconditionally indexes element 0.
  int8_t i8_dummy = 0;
  TfLiteIntArrayWrapper empty_pc_dims = {0, 2};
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
  tensor.dims = empty_pc_dims.ptr;
  tensor.bytes = 0;
  EXPECT_THAT(PreCheckCopyData(tensor, &dst), Not(IsOk()));

  // Zero-element per-tensor quantized tensor remains valid.
  TfLiteFloatArrayFree(quant_params.scale);
  quant_params.scale = TfLiteFloatArrayCreate(1);
  quant_params.scale->data[0] = 0.5f;
  EXPECT_OK(PreCheckCopyData(tensor, &dst));

  TfLiteFloatArrayFree(quant_params.scale);
  TfLiteIntArrayFree(quant_params.zero_point);
}

TEST(OperationParserTest, PreCheckTensorToTensorWrongShape) {
  float data = 0.0f;
  SimpleConstTensor src(kTfLiteFloat32, {1}, absl::MakeSpan(&data, 1));
  ::ml_drift::Tensor<::ml_drift::HW, ::ml_drift::DataType::kFloat32> dst;
  EXPECT_THAT(PreCheckTensorToTensor(&src, &dst), Not(IsOk()));
}

TEST(OperationParserTest, PreCheckAxisFromIndex) {
  float data = 0.0f;
  {  // Succeeds with negative index.
    SimpleConstTensor src(kTfLiteFloat32, {1}, absl::MakeSpan(&data, 1));
    EXPECT_OK(PreCheckAxisFromIndex(src, -1));
  }
  {  // Succeeds with proper index.
    SimpleConstTensor src(kTfLiteFloat32, {1}, absl::MakeSpan(&data, 1));
    EXPECT_OK(PreCheckAxisFromIndex(src, 0));
  }
  {  // Fails with out-of-bound index.
    SimpleConstTensor src(kTfLiteFloat32, {1}, absl::MakeSpan(&data, 1));
    EXPECT_THAT(PreCheckAxisFromIndex(src, 1), Not(IsOk()));
  }
  {  // Fails with >4D tensor.
    SimpleConstTensor src(kTfLiteFloat32, {1, 1, 1, 1, 1},
                          absl::MakeSpan(&data, 1));
    EXPECT_THAT(PreCheckAxisFromIndex(src, 0), Not(IsOk()));
  }
}

TEST(OperationParserTest, PreCheckTfLiteShape) {
  float data = 0.0f;
  {
    // Fails with 0D tensor
    SimpleConstTensor src(kTfLiteFloat32, {}, absl::MakeSpan(&data, 1));
    src.name = nullptr;
    EXPECT_THAT(PreCheckTfLiteShape(src), Not(IsOk()));
  }
  {  // Succeeds with 1D tensor.
    SimpleConstTensor src(kTfLiteFloat32, {1}, absl::MakeSpan(&data, 1));
    EXPECT_OK(PreCheckTfLiteShape(src));
  }
  {  // Succeeds with 2D tensor.
    SimpleConstTensor src(kTfLiteFloat32, {1, 1}, absl::MakeSpan(&data, 1));
    EXPECT_OK(PreCheckTfLiteShape(src));
  }
  {  // Succeeds with 3D tensor.
    SimpleConstTensor src(kTfLiteFloat32, {1, 1, 1}, absl::MakeSpan(&data, 1));
    EXPECT_OK(PreCheckTfLiteShape(src));
  }
  {  // Succeeds with 4D tensor.
    SimpleConstTensor src(kTfLiteFloat32, {1, 1, 1, 1},
                          absl::MakeSpan(&data, 1));
    EXPECT_OK(PreCheckTfLiteShape(src));
  }
  {
    SimpleConstTensor src(kTfLiteFloat32, {1, 1, 1, 1, 1},
                          absl::MakeSpan(&data, 1));
    src.name = nullptr;
    EXPECT_THAT(PreCheckTfLiteShape(src), Not(IsOk()));
  }
}

TEST(OperationParserTest, PreCheckMaybeFuseActivation) {
  {  // Fails with more than one output.
    TfLiteNode node;
    node.outputs = TfLiteIntArrayCreate(2);
    EXPECT_THAT(PreCheckMaybeFuseActivation(&node, kTfLiteActNone),
                Not(IsOk()));
    TfLiteIntArrayFree(node.outputs);
  }
  {  // Succeeds with one output.
    TfLiteNode node;
    node.outputs = TfLiteIntArrayCreate(1);
    EXPECT_OK(PreCheckMaybeFuseActivation(&node, kTfLiteActNone));
    TfLiteIntArrayFree(node.outputs);
  }
}

TEST(OperationParserTest, PreCheckMaybeFuseActivationForElementwiseNode) {
  {  // Succeeds without the optional TfLiteAddParams.
    TfLiteNode node;
    node.builtin_data = nullptr;
    EXPECT_OK(PreCheckMaybeFuseActivationForElementwiseNode(
        ::ml_drift::OperationType::kAdd, &node));
  }
  {  // Fails with more than one output.
    TfLiteNode node;
    TfLiteAddParams params;
    params.activation = kTfLiteActRelu;
    node.builtin_data = &params;
    node.outputs = TfLiteIntArrayCreate(2);
    EXPECT_THAT(PreCheckMaybeFuseActivationForElementwiseNode(
                    ::ml_drift::OperationType::kAdd, &node),
                Not(IsOk()));
    TfLiteIntArrayFree(node.outputs);
  }
  {  // Succeeds with one output.
    TfLiteNode node;
    TfLiteAddParams params;
    params.activation = kTfLiteActRelu;
    node.builtin_data = &params;
    node.outputs = TfLiteIntArrayCreate(1);
    EXPECT_OK(PreCheckMaybeFuseActivationForElementwiseNode(
        ::ml_drift::OperationType::kAdd, &node));
    TfLiteIntArrayFree(node.outputs);
  }
}

// TODO(b/371137307): To setup TfLiteContext is relatively complicated. Add
//                    test cases for helper functions with TfLiteContext as
//                    argument in the future.

}  // namespace
}  // namespace litert::ml_drift
