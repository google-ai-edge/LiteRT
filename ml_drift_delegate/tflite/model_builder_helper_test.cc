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

#include "ml_drift_delegate/tflite/model_builder_helper.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/core/c/common.h"
#include "tflite/testing/matchers.h"

namespace litert::ml_drift {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::tflite::SimpleConstTensor;

struct IntArrayWrapper {
  IntArrayWrapper() = delete;
  IntArrayWrapper(std::initializer_list<int> dims) {
    array = TfLiteIntArrayCreate(dims.size());
    int i = 0;
    for (int dim : dims) array->data[i++] = dim;
  }
  ~IntArrayWrapper() { TfLiteIntArrayFree(array); }
  TfLiteIntArray* array;
};

TEST(ModelBuilderHelperTest, CopyDataDifferentSize) {
  int32_t data[4] = {1, 2, 3, 4};
  SimpleConstTensor tensor(kTfLiteInt32, {4}, absl::MakeSpan(data));

  int32_t dst[4];
  CopyData(tensor, dst);

  EXPECT_THAT(dst, ElementsAre(1, 2, 3, 4));
}

TEST(ModelBuilderHelperTest, Broadcastable1d) {
  IntArrayWrapper dims_4d = {256, 128, 64, 32};

  IntArrayWrapper dims_1d0 = /*         */{01};
  EXPECT_TRUE(IsBroadcastable(dims_1d0.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_1d0.array));

  IntArrayWrapper dims_1d1 = /*         */{32};
  EXPECT_TRUE(IsBroadcastable(dims_1d1.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_1d1.array));
}

TEST(ModelBuilderHelperTest, NotBroadcastable1d) {
  IntArrayWrapper dims_4d = {256, 128, 64, 32};

  IntArrayWrapper dims_1d = /*          */{31};
  //                                       ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_1d.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_1d.array));
}

TEST(ModelBuilderHelperTest, Broadcastable2d) {
  IntArrayWrapper dims_4d = {256, 128, 64, 32};

  IntArrayWrapper dims_2d0 = /*     */{01, 01};
  EXPECT_TRUE(IsBroadcastable(dims_2d0.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_2d0.array));

  IntArrayWrapper dims_2d1 = /*     */{01, 32};
  EXPECT_TRUE(IsBroadcastable(dims_2d1.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_2d1.array));

  IntArrayWrapper dims_2d2 = /*     */{64, 01};
  EXPECT_TRUE(IsBroadcastable(dims_2d2.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_2d2.array));

  IntArrayWrapper dims_2d3 = /*     */{64, 32};
  EXPECT_TRUE(IsBroadcastable(dims_2d3.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_2d3.array));
}

TEST(ModelBuilderHelperTest, NotBroadcastable2d) {
  IntArrayWrapper dims_4d = {256, 128, 64, 32};

  IntArrayWrapper dims_2d0 = /*     */{01, 31};
  //                                       ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_2d0.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_2d0.array));

  IntArrayWrapper dims_2d1 = /*     */{63, 01};
  //                                   ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_2d1.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_2d1.array));

  IntArrayWrapper dims_2d2 = /*     */{63, 31};
  //                                   ^^  ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_2d2.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_2d2.array));

  IntArrayWrapper dims_2d3 = /*     */{63, 32};
  //                                   ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_2d3.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_2d3.array));

  IntArrayWrapper dims_2d4 = /*     */{64, 31};
  //                                       ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_2d4.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_2d4.array));
}

TEST(ModelBuilderHelperTest, Broadcastable3d) {
  IntArrayWrapper dims_4d = {256, 128, 64, 32};

  IntArrayWrapper dims_3d0 = /**/{001, 01, 01};
  EXPECT_TRUE(IsBroadcastable(dims_3d0.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d0.array));

  IntArrayWrapper dims_3d1 = /**/{001, 01, 32};
  EXPECT_TRUE(IsBroadcastable(dims_3d1.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d1.array));

  IntArrayWrapper dims_3d2 = /**/{001, 64, 01};
  EXPECT_TRUE(IsBroadcastable(dims_3d2.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d2.array));

  IntArrayWrapper dims_3d3 = /**/{001, 64, 32};
  EXPECT_TRUE(IsBroadcastable(dims_3d3.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d3.array));

  IntArrayWrapper dims_3d4 = /**/{128, 01, 01};
  EXPECT_TRUE(IsBroadcastable(dims_3d4.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d4.array));

  IntArrayWrapper dims_3d5 = /**/{128, 01, 32};
  EXPECT_TRUE(IsBroadcastable(dims_3d5.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d5.array));

  IntArrayWrapper dims_3d6 = /**/{128, 64, 01};
  EXPECT_TRUE(IsBroadcastable(dims_3d6.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d6.array));

  IntArrayWrapper dims_3d7 = /**/{128, 64, 32};
  EXPECT_TRUE(IsBroadcastable(dims_3d7.array, dims_4d.array));
  EXPECT_TRUE(IsBroadcastable(dims_4d.array, dims_3d7.array));
}

TEST(ModelBuilderHelperTest, NotBroadcastable3d) {
  IntArrayWrapper dims_4d = {256, 128, 64, 32};

  IntArrayWrapper dims_3d0 = /**/{001, 01, 31};
  //                                       ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d0.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d0.array));

  IntArrayWrapper dims_3d1 = /**/{001, 63, 01};
  //                                   ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d1.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d1.array));

  IntArrayWrapper dims_3d2 = /**/{001, 63, 31};
  //                                   ^^  ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d2.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d2.array));

  IntArrayWrapper dims_3d3 = /**/{001, 63, 32};
  //                                   ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d3.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d3.array));

  IntArrayWrapper dims_3d4 = /**/{001, 64, 31};
  //                                       ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d4.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d4.array));

  IntArrayWrapper dims_3d5 = /**/{127, 01, 01};
  //                              ^^^         not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d5.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d5.array));

  IntArrayWrapper dims_3d6 = /**/{127, 01, 31};
  //                              ^^^      ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d6.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d6.array));

  IntArrayWrapper dims_3d7 = /**/{127, 01, 32};
  //                              ^^^         not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d7.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d7.array));

  IntArrayWrapper dims_3d8 = /**/{127, 63, 01};
  //                              ^^^  ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d8.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d8.array));

  IntArrayWrapper dims_3d9 = /**/{127, 63, 31};
  //                              ^^^  ^^  ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3d9.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3d9.array));

  IntArrayWrapper dims_3da = /**/{127, 63, 32};
  //                              ^^^  ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3da.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3da.array));

  IntArrayWrapper dims_3db = /**/{127, 64, 01};
  //                              ^^^         not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3db.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3db.array));

  IntArrayWrapper dims_3dc = /**/{127, 64, 31};
  //                              ^^^      ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3dc.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3dc.array));

  IntArrayWrapper dims_3dd = /**/{127, 64, 32};
  //                              ^^^         not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3dd.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3dd.array));

  IntArrayWrapper dims_3de = /**/{128, 01, 31};
  //                                       ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3de.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3de.array));

  IntArrayWrapper dims_3df = /**/{128, 63, 01};
  //                                   ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3df.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3df.array));

  IntArrayWrapper dims_3dg = /**/{128, 63, 31};
  //                                   ^^  ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3dg.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3dg.array));

  IntArrayWrapper dims_3dh = /**/{128, 63, 32};
  //                                   ^^     not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3dh.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3dh.array));

  IntArrayWrapper dims_3di = /**/{128, 64, 31};
  //                                       ^^ not broadcastable
  EXPECT_FALSE(IsBroadcastable(dims_3di.array, dims_4d.array));
  EXPECT_FALSE(IsBroadcastable(dims_4d.array, dims_3di.array));
}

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

TEST(ModelBuilderHelperTest, BlockwiseV2BatchedWeightsHioAndHoi) {
  // 2 batches x 3 rows x 4 cols = 24 INT2 values (6 bytes).
  // Byte 0x4E packs (-2, -1, 0, 1) in 2-bit two's complement (0b10, 0b11, 0b00,
  // 0b01 from LSB to MSB).
  int8_t packed_int2[6] = {
      0x4E, 0x4E, 0x4E, 0x4E, 0x4E, 0x4E,
  };

  // Case 1: [H=2, I=4, O=3] with block_shape [1, 4, 1], scales [2, 1, 3].
  float scales_hio[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  float zps_hio[6] = {-0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f};
  IntArrayWrapper w_dims_hio = {2, 4, 3};
  IntArrayWrapper s_dims_hio = {2, 1, 3};
  IntArrayWrapper bshape_hio = {1, 4, 1};
  TfLiteBlockwiseQuantizationV2 q_hio = {
      .scale = 1, .zero_point = 2, .block_shape = bshape_hio.array};
  TfLiteTensor tensors_hio[3] = {
      MakeConstTensor(kTfLiteInt2, w_dims_hio.array, packed_int2,
                      sizeof(packed_int2)),
      MakeConstTensor(kTfLiteFloat32, s_dims_hio.array, scales_hio,
                      sizeof(scales_hio)),
      MakeConstTensor(kTfLiteFloat32, s_dims_hio.array, zps_hio,
                      sizeof(zps_hio)),
  };
  tensors_hio[0].quantization.type = kTfLiteBlockwiseQuantizationV2;
  tensors_hio[0].quantization.params = &q_hio;

  ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params_hio,
                       GetBlockwiseV2Params(tensors_hio, 3, tensors_hio[0]));
  BlockwiseV2WeightsInfo info_hio;
  ASSERT_OK(GetBlockwiseV2WeightsInfo(tensors_hio[0], params_hio, &info_hio,
                                      /*oi_transposed=*/true));
  EXPECT_EQ(info_hio.weights_shape, ::ml_drift::OHWI(3, 2, 1, 4));
  EXPECT_EQ(info_hio.scale_shape, ::ml_drift::OHWI(3, 2, 1, 1));
  EXPECT_TRUE(info_hio.has_zero_point);
  EXPECT_TRUE(info_hio.oi_transposed);
  EXPECT_THAT(
      ReadBlockwiseV2WeightsParam(tensors_hio[0], *params_hio.scale, info_hio),
      ElementsAre(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f));

  // Case 2: [H=2, O=3, I=4] with block_shape [1, 1, 4], scales [2, 3, 1].
  float scales_hoi[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  float zps_hoi[6] = {-0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f};
  IntArrayWrapper w_dims_hoi = {2, 3, 4};
  IntArrayWrapper s_dims_hoi = {2, 3, 1};
  IntArrayWrapper bshape_hoi = {1, 1, 4};
  TfLiteBlockwiseQuantizationV2 q_hoi = {
      .scale = 1, .zero_point = 2, .block_shape = bshape_hoi.array};
  TfLiteTensor tensors_hoi[3] = {
      MakeConstTensor(kTfLiteInt2, w_dims_hoi.array, packed_int2,
                      sizeof(packed_int2)),
      MakeConstTensor(kTfLiteFloat32, s_dims_hoi.array, scales_hoi,
                      sizeof(scales_hoi)),
      MakeConstTensor(kTfLiteFloat32, s_dims_hoi.array, zps_hoi,
                      sizeof(zps_hoi)),
  };
  tensors_hoi[0].quantization.type = kTfLiteBlockwiseQuantizationV2;
  tensors_hoi[0].quantization.params = &q_hoi;

  ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params_hoi,
                       GetBlockwiseV2Params(tensors_hoi, 3, tensors_hoi[0]));
  BlockwiseV2WeightsInfo info_hoi;
  ASSERT_OK(GetBlockwiseV2WeightsInfo(tensors_hoi[0], params_hoi, &info_hoi,
                                      /*oi_transposed=*/false));
  EXPECT_EQ(info_hoi.weights_shape, ::ml_drift::OHWI(3, 2, 1, 4));
  EXPECT_EQ(info_hoi.scale_shape, ::ml_drift::OHWI(3, 2, 1, 1));
  EXPECT_TRUE(info_hoi.has_zero_point);
  EXPECT_FALSE(info_hoi.oi_transposed);
  EXPECT_THAT(
      ReadBlockwiseV2WeightsParam(tensors_hoi[0], *params_hoi.scale, info_hoi),
      ElementsAre(1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f));
  EXPECT_THAT(ReadBlockwiseV2WeightsParam(tensors_hoi[0],
                                          *params_hoi.zero_point, info_hoi),
              ElementsAre(-0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f));

  float dequant[24];
  DequantizeBlockwiseV2(tensors_hoi[0], params_hoi, dequant);
  // Row 0 of batch 0 has scale 1.0f and zp -0.5f: (-1.5, -0.5, 0.5, 1.5).
  EXPECT_FLOAT_EQ(dequant[0], -1.5f);
  EXPECT_FLOAT_EQ(dequant[1], -0.5f);
  EXPECT_FLOAT_EQ(dequant[2], 0.5f);
  EXPECT_FLOAT_EQ(dequant[3], 1.5f);
}

TEST(ModelBuilderHelperTest, BlockwiseV2Weights2dMultiBlockBroadcastAndNoZp) {
  // 2D [O=2, I=4] INT8 weights with block_shape [1, 2] -> 2 blocks along I.
  int8_t weights[8] = {1, 2, 3, 4, -1, -2, -3, -4};
  float scales[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  // Broadcast zero point [1, 1] -> -0.5 for every block.
  float zp_scalar[1] = {-0.5f};
  IntArrayWrapper w_dims = {2, 4};
  IntArrayWrapper s_dims = {2, 2};
  IntArrayWrapper zp_dims = {1, 1};
  IntArrayWrapper bshape = {1, 2};

  // With broadcast zero point.
  TfLiteBlockwiseQuantizationV2 q_with_zp = {
      .scale = 1, .zero_point = 2, .block_shape = bshape.array};
  TfLiteTensor tensors[3] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, weights, sizeof(weights)),
      MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
      MakeConstTensor(kTfLiteFloat32, zp_dims.array, zp_scalar,
                      sizeof(zp_scalar)),
  };
  tensors[0].quantization.type = kTfLiteBlockwiseQuantizationV2;
  tensors[0].quantization.params = &q_with_zp;

  ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params,
                       GetBlockwiseV2Params(tensors, 3, tensors[0]));
  BlockwiseV2WeightsInfo info;
  ASSERT_OK(GetBlockwiseV2WeightsInfo(tensors[0], params, &info));
  EXPECT_EQ(info.weights_shape, ::ml_drift::OHWI(2, 1, 1, 4));
  EXPECT_EQ(info.scale_shape, ::ml_drift::OHWI(2, 1, 1, 2));
  EXPECT_TRUE(info.has_zero_point);
  EXPECT_THAT(ReadBlockwiseV2WeightsParam(tensors[0], *params.scale, info),
              ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  EXPECT_THAT(ReadBlockwiseV2WeightsParam(tensors[0], *params.zero_point, info),
              ElementsAre(-0.5f, -0.5f, -0.5f, -0.5f));

  float dequant[8];
  DequantizeBlockwiseV2(tensors[0], params, dequant);
  EXPECT_THAT(dequant, ElementsAre(1.5f, 2.5f, 7.0f, 9.0f, -1.5f, -4.5f, -10.0f,
                                   -14.0f));

  // Absent zero point (kTfLiteOptionalTensor) and broadcast scale [1, 1].
  float scale_scalar[1] = {0.5f};
  TfLiteBlockwiseQuantizationV2 q_no_zp = {.scale = 1,
                                           .zero_point = kTfLiteOptionalTensor,
                                           .block_shape = bshape.array};
  TfLiteTensor tensors_no_zp[2] = {
      MakeConstTensor(kTfLiteInt8, w_dims.array, weights, sizeof(weights)),
      MakeConstTensor(kTfLiteFloat32, zp_dims.array, scale_scalar,
                      sizeof(scale_scalar)),
  };
  tensors_no_zp[0].quantization.type = kTfLiteBlockwiseQuantizationV2;
  tensors_no_zp[0].quantization.params = &q_no_zp;

  ASSERT_OK_AND_ASSIGN(
      BlockwiseV2Params params_no_zp,
      GetBlockwiseV2Params(tensors_no_zp, 2, tensors_no_zp[0]));
  EXPECT_EQ(params_no_zp.zero_point, nullptr);
  BlockwiseV2WeightsInfo info_no_zp;
  ASSERT_OK(
      GetBlockwiseV2WeightsInfo(tensors_no_zp[0], params_no_zp, &info_no_zp));
  EXPECT_EQ(info_no_zp.scale_shape, ::ml_drift::OHWI(2, 1, 1, 1));
  EXPECT_FALSE(info_no_zp.has_zero_point);
  EXPECT_THAT(ReadBlockwiseV2WeightsParam(tensors_no_zp[0], *params_no_zp.scale,
                                          info_no_zp),
              ElementsAre(0.5f, 0.5f));

  DequantizeBlockwiseV2(tensors_no_zp[0], params_no_zp, dequant);
  EXPECT_THAT(dequant,
              ElementsAre(0.5f, 1.0f, 1.5f, 2.0f, -0.5f, -1.0f, -1.5f, -2.0f));
}

TEST(ModelBuilderHelperTest, BlockwiseV2Weights4dHioAndHoi) {
  // 1 x 2 x 4 x 2 = 16 INT4 values (8 bytes).
  int8_t packed_int4[8] = {};
  float scales[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

  // [1, H=2, I=4, O=2] with block_shape [1, 1, 2, 1] -> scale [1, 2, 2, 2].
  IntArrayWrapper w_dims_hio = {1, 2, 4, 2};
  IntArrayWrapper s_dims_hio = {1, 2, 2, 2};
  IntArrayWrapper bshape_hio = {1, 1, 2, 1};
  TfLiteBlockwiseQuantizationV2 q_hio = {.scale = 1,
                                         .zero_point = kTfLiteOptionalTensor,
                                         .block_shape = bshape_hio.array};
  TfLiteTensor tensors_hio[2] = {
      MakeConstTensor(kTfLiteInt4, w_dims_hio.array, packed_int4,
                      sizeof(packed_int4)),
      MakeConstTensor(kTfLiteFloat32, s_dims_hio.array, scales, sizeof(scales)),
  };
  tensors_hio[0].quantization.type = kTfLiteBlockwiseQuantizationV2;
  tensors_hio[0].quantization.params = &q_hio;

  ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params_hio,
                       GetBlockwiseV2Params(tensors_hio, 2, tensors_hio[0]));
  BlockwiseV2WeightsInfo info_hio;
  ASSERT_OK(GetBlockwiseV2WeightsInfo(tensors_hio[0], params_hio, &info_hio,
                                      /*oi_transposed=*/true));
  EXPECT_EQ(info_hio.weights_shape, ::ml_drift::OHWI(2, 2, 1, 4));
  EXPECT_EQ(info_hio.scale_shape, ::ml_drift::OHWI(2, 2, 1, 2));
  EXPECT_THAT(
      ReadBlockwiseV2WeightsParam(tensors_hio[0], *params_hio.scale, info_hio),
      ElementsAre(1.0f, 3.0f, 5.0f, 7.0f, 2.0f, 4.0f, 6.0f, 8.0f));

  // [1, H=2, O=2, I=4] with block_shape [1, 1, 1, 2] -> scale [1, 2, 2, 2].
  IntArrayWrapper w_dims_hoi = {1, 2, 2, 4};
  IntArrayWrapper s_dims_hoi = {1, 2, 2, 2};
  IntArrayWrapper bshape_hoi = {1, 1, 1, 2};
  TfLiteBlockwiseQuantizationV2 q_hoi = {.scale = 1,
                                         .zero_point = kTfLiteOptionalTensor,
                                         .block_shape = bshape_hoi.array};
  TfLiteTensor tensors_hoi[2] = {
      MakeConstTensor(kTfLiteInt4, w_dims_hoi.array, packed_int4,
                      sizeof(packed_int4)),
      MakeConstTensor(kTfLiteFloat32, s_dims_hoi.array, scales, sizeof(scales)),
  };
  tensors_hoi[0].quantization.type = kTfLiteBlockwiseQuantizationV2;
  tensors_hoi[0].quantization.params = &q_hoi;

  ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params_hoi,
                       GetBlockwiseV2Params(tensors_hoi, 2, tensors_hoi[0]));
  BlockwiseV2WeightsInfo info_hoi;
  ASSERT_OK(GetBlockwiseV2WeightsInfo(tensors_hoi[0], params_hoi, &info_hoi,
                                      /*oi_transposed=*/false));
  EXPECT_EQ(info_hoi.weights_shape, ::ml_drift::OHWI(2, 2, 1, 4));
  EXPECT_EQ(info_hoi.scale_shape, ::ml_drift::OHWI(2, 2, 1, 2));
  EXPECT_THAT(
      ReadBlockwiseV2WeightsParam(tensors_hoi[0], *params_hoi.scale, info_hoi),
      ElementsAre(1.0f, 2.0f, 5.0f, 6.0f, 3.0f, 4.0f, 7.0f, 8.0f));
}

TEST(ModelBuilderHelperTest, BlockwiseV2ParamsValidationErrors) {
  int8_t weights[8] = {};
  float scales[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  int8_t zps[4] = {};
  IntArrayWrapper w_dims = {2, 4};
  IntArrayWrapper s_dims = {2, 2};
  IntArrayWrapper bshape = {1, 2};

  auto make_valid = [&]() {
    std::vector<TfLiteTensor> tensors = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights, sizeof(weights)),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales)),
        MakeConstTensor(kTfLiteInt8, s_dims.array, zps, sizeof(zps)),
    };
    return tensors;
  };

  // Invalid scale index.
  {
    auto tensors = make_valid();
    TfLiteBlockwiseQuantizationV2 q = {.scale = 5,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Invalid zero point index.
  {
    auto tensors = make_valid();
    TfLiteBlockwiseQuantizationV2 q = {
        .scale = 1, .zero_point = 9, .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Non-constant scale tensor.
  {
    auto tensors = make_valid();
    tensors[1].allocation_type = kTfLiteArenaRw;
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Mismatched rank on scale tensor.
  {
    auto tensors = make_valid();
    IntArrayWrapper bad_rank = {2, 2, 1};
    tensors[1].dims = bad_rank.array;
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Mismatched dim extent on scale tensor (neither 1 nor num_blocks).
  {
    auto tensors = make_valid();
    IntArrayWrapper bad_extent = {2, 3};
    tensors[1].dims = bad_extent.array;
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Undersized scale buffer.
  {
    auto tensors = make_valid();
    tensors[1].bytes = sizeof(float) * 3;
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Unsupported scale dtype (INT8 scale is rejected).
  {
    auto tensors = make_valid();
    tensors[1].type = kTfLiteInt8;
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Unsupported zero point dtype (FLOAT16 zero point is rejected).
  {
    auto tensors = make_valid();
    tensors[2].type = kTfLiteFloat16;
    TfLiteBlockwiseQuantizationV2 q = {
        .scale = 1, .zero_point = 2, .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Unsupported quantized tensor dtype (FLOAT32).
  {
    auto tensors = make_valid();
    tensors[0].type = kTfLiteFloat32;
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(
        GetBlockwiseV2Params(tensors.data(), tensors.size(), tensors[0]),
        StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Overflow-safe num_blocks and num_elements calculation on huge dimensions.
  {
    constexpr int kMaxInt = std::numeric_limits<int>::max();
    IntArrayWrapper huge_dims = {kMaxInt, kMaxInt};
    IntArrayWrapper huge_bshape = {1, 1};
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = huge_bshape.array};
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, huge_dims.array, weights, sizeof(weights)),
        MakeConstTensor(kTfLiteFloat32, huge_dims.array, scales,
                        sizeof(scales)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    EXPECT_THAT(GetBlockwiseV2Params(tensors, 2, tensors[0]),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(ModelBuilderHelperTest, BlockwiseV2WeightsInfoValidationErrors) {
  int8_t weights[16] = {};
  float scales[8] = {};
  float zps[8] = {};

  // Uneven blocks (in_channels % block != 0) when not broadcast.
  {
    IntArrayWrapper w_dims = {2, 5};
    IntArrayWrapper s_dims = {2, 2};
    IntArrayWrapper bshape = {1, 4};
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape.array};
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims.array, weights, 10),
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales,
                        sizeof(float) * 4),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params,
                         GetBlockwiseV2Params(tensors, 2, tensors[0]));
    BlockwiseV2WeightsInfo info;
    EXPECT_THAT(GetBlockwiseV2WeightsInfo(tensors[0], params, &info),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Unsupported rank (1-D) and 4-D with leading dim != 1.
  {
    IntArrayWrapper w_dims_1d = {4};
    IntArrayWrapper s_dims_1d = {1};
    IntArrayWrapper bshape_1d = {4};
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape_1d.array};
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims_1d.array, weights, 4),
        MakeConstTensor(kTfLiteFloat32, s_dims_1d.array, scales, sizeof(float)),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params,
                         GetBlockwiseV2Params(tensors, 2, tensors[0]));
    BlockwiseV2WeightsInfo info;
    EXPECT_THAT(GetBlockwiseV2WeightsInfo(tensors[0], params, &info),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    IntArrayWrapper w_dims_4d = {2, 1, 2, 4};
    IntArrayWrapper s_dims_4d = {2, 1, 2, 1};
    IntArrayWrapper bshape_4d = {1, 1, 1, 4};
    TfLiteBlockwiseQuantizationV2 q = {.scale = 1,
                                       .zero_point = kTfLiteOptionalTensor,
                                       .block_shape = bshape_4d.array};
    TfLiteTensor tensors[2] = {
        MakeConstTensor(kTfLiteInt8, w_dims_4d.array, weights, 16),
        MakeConstTensor(kTfLiteFloat32, s_dims_4d.array, scales,
                        sizeof(float) * 4),
    };
    tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    ASSERT_OK_AND_ASSIGN(BlockwiseV2Params params,
                         GetBlockwiseV2Params(tensors, 2, tensors[0]));
    BlockwiseV2WeightsInfo info;
    EXPECT_THAT(GetBlockwiseV2WeightsInfo(tensors[0], params, &info),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Mismatched non-broadcast block counts between scale and zero_point.
  {
    IntArrayWrapper w_dims = {2, 8};
    IntArrayWrapper s_dims = {2, 4};
    IntArrayWrapper zp_dims = {2, 2};
    IntArrayWrapper bshape = {1, 2};
    TfLiteBlockwiseQuantizationV2 q = {
        .scale = 1, .zero_point = 2, .block_shape = bshape.array};
    TfLiteTensor w = MakeConstTensor(kTfLiteInt8, w_dims.array, weights, 16);
    w.quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    TfLiteTensor s =
        MakeConstTensor(kTfLiteFloat32, s_dims.array, scales, sizeof(scales));
    TfLiteTensor zp =
        MakeConstTensor(kTfLiteFloat32, zp_dims.array, zps, sizeof(float) * 4);
    BlockwiseV2Params params = {.scale = &s, .zero_point = &zp};
    BlockwiseV2WeightsInfo info;
    EXPECT_THAT(GetBlockwiseV2WeightsInfo(w, params, &info),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

struct MiniGraphFixture {
  struct NodeEntry {
    TfLiteNode node = {};
    TfLiteRegistration reg = {};
    TfLiteIntArray* inputs = nullptr;
    TfLiteIntArray* outputs = nullptr;
  };
  struct QuantOwner {
    TfLiteAffineQuantization quant = {};
    TfLiteFloatArray* scale = nullptr;
    TfLiteIntArray* zp = nullptr;
  };

  std::vector<TfLiteTensor> tensors;
  std::vector<NodeEntry> nodes;
  std::vector<std::unique_ptr<QuantOwner>> quants;
  std::vector<TfLiteIntArray*> dims_arrays;
  std::vector<std::unique_ptr<TfLiteStablehloCompositeParams>> composite_params;
  TfLiteContext context = {};

  ~MiniGraphFixture() {
    for (auto& entry : nodes) {
      TfLiteIntArrayFree(entry.inputs);
      TfLiteIntArrayFree(entry.outputs);
    }
    for (auto& q : quants) {
      TfLiteFloatArrayFree(q->scale);
      TfLiteIntArrayFree(q->zp);
    }
    for (TfLiteIntArray* dims : dims_arrays) {
      TfLiteIntArrayFree(dims);
    }
  }

  int AddTensorWithQuant(TfLiteType type, TfLiteAllocationType alloc,
                         std::initializer_list<float> scales,
                         std::initializer_list<int> zero_points,
                         bool is_variable = false,
                         std::initializer_list<int> shape = {}) {
    TfLiteTensor t = {};
    t.type = type;
    t.allocation_type = alloc;
    t.is_variable = is_variable;
    if (!shape.empty()) {
      TfLiteIntArray* dims = TfLiteIntArrayCreate(shape.size());
      int i = 0;
      for (int d : shape) dims->data[i++] = d;
      t.dims = dims;
      dims_arrays.push_back(dims);
    }
    if (!scales.empty() || !zero_points.empty()) {
      auto owner = std::make_unique<QuantOwner>();
      if (!scales.empty()) {
        owner->scale = TfLiteFloatArrayCreate(scales.size());
        int i = 0;
        for (float s : scales) owner->scale->data[i++] = s;
      }
      if (!zero_points.empty()) {
        owner->zp = TfLiteIntArrayCreate(zero_points.size());
        int i = 0;
        for (int zp : zero_points) owner->zp->data[i++] = zp;
      }
      owner->quant.scale = owner->scale;
      owner->quant.zero_point = owner->zp;
      t.quantization = {kTfLiteAffineQuantization, &owner->quant};
      quants.push_back(std::move(owner));
    }
    tensors.push_back(t);
    return static_cast<int>(tensors.size()) - 1;
  }

  int AddTensor(TfLiteType type, TfLiteAllocationType alloc = kTfLiteArenaRw,
                float scale = 0.0f, int zero_point = 0,
                bool is_variable = false,
                std::initializer_list<int> shape = {}) {
    if (scale != 0.0f) {
      return AddTensorWithQuant(type, alloc, {scale}, {zero_point}, is_variable,
                                shape);
    }
    return AddTensorWithQuant(type, alloc, {}, {}, is_variable, shape);
  }

  int AddNode(int32_t builtin_code, std::initializer_list<int> in_ids,
              std::initializer_list<int> out_ids,
              void* builtin_data = nullptr) {
    NodeEntry entry;
    entry.reg.builtin_code = builtin_code;
    entry.inputs = TfLiteIntArrayCreate(in_ids.size());
    int idx = 0;
    for (int id : in_ids) entry.inputs->data[idx++] = id;
    entry.outputs = TfLiteIntArrayCreate(out_ids.size());
    idx = 0;
    for (int id : out_ids) entry.outputs->data[idx++] = id;
    entry.node.inputs = entry.inputs;
    entry.node.outputs = entry.outputs;
    entry.node.builtin_data = builtin_data;
    nodes.push_back(entry);
    return static_cast<int>(nodes.size()) - 1;
  }

  int AddCompositeNode(const char* name, std::initializer_list<int> in_ids,
                       std::initializer_list<int> out_ids) {
    auto params = std::make_unique<TfLiteStablehloCompositeParams>();
    params->name = name;
    void* raw = params.get();
    composite_params.push_back(std::move(params));
    return AddNode(kTfLiteBuiltinStablehloComposite, in_ids, out_ids, raw);
  }

  absl::flat_hash_set<int> RunFind(
      std::initializer_list<int> graph_inputs,
      std::initializer_list<int> graph_outputs,
      const absl::flat_hash_set<int>& shared_tensor_ids = {},
      std::initializer_list<int> delegate_inputs = {},
      std::initializer_list<int> delegate_outputs = {}) {
    context.tensors = tensors.data();
    context.tensors_size = tensors.size();
    context.impl_ = this;
    context.GetNodeAndRegistration = [](TfLiteContext* ctx, int node_index,
                                        TfLiteNode** node,
                                        TfLiteRegistration** reg) {
      auto* self = static_cast<MiniGraphFixture*>(ctx->impl_);
      *node = &self->nodes[node_index].node;
      *reg = &self->nodes[node_index].reg;
      return kTfLiteOk;
    };
    TfLiteIntArray* replace = TfLiteIntArrayCreate(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
      replace->data[i] = static_cast<int>(i);
    }
    TfLiteIntArray* del_in = nullptr;
    if (!delegate_inputs.empty()) {
      del_in = TfLiteIntArrayCreate(delegate_inputs.size());
      int i = 0;
      for (int id : delegate_inputs) del_in->data[i++] = id;
    }
    TfLiteIntArray* del_out = nullptr;
    if (!delegate_outputs.empty()) {
      del_out = TfLiteIntArrayCreate(delegate_outputs.size());
      int i = 0;
      for (int id : delegate_outputs) del_out->data[i++] = id;
    }
    TfLiteDelegateParams params = {};
    params.nodes_to_replace = replace;
    params.input_tensors = del_in;
    params.output_tensors = del_out;
    std::vector<int> ins(graph_inputs);
    std::vector<int> outs(graph_outputs);
    absl::flat_hash_set<int> result = FindFp16QuantizedTensorIds(
        context, params, ins, outs,
        [&](int id) { return shared_tensor_ids.contains(id); });
    TfLiteIntArrayFree(replace);
    TfLiteIntArrayFree(del_in);
    TfLiteIntArrayFree(del_out);
    return result;
  }
};

TEST(ModelBuilderHelperTest, FindFp16QuantizedTensorIdsPropagatesInFp16Region) {
  using ::testing::UnorderedElementsAre;

  MiniGraphFixture g;
  const int f16_in = g.AddTensor(kTfLiteFloat16);
  const int q_in = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
  // Use kTfLiteInt8 for both constant and shared external weights so removing
  // IsConstantOrPersistentTensor or is_shared_tensor breaks this test.
  const int w_const = g.AddTensor(kTfLiteInt8, kTfLiteMmapRo, /*scale=*/0.02f);
  const int w_external =
      g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.02f);
  const int q_fc = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.04f);
  const int q_fc2 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.04f);
  const int q_reshaped =
      g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.04f);
  const int f16_out = g.AddTensor(kTfLiteFloat16);

  g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_in});
  g.AddNode(kTfLiteBuiltinFullyConnected, {q_in, w_const}, {q_fc});
  g.AddNode(kTfLiteBuiltinFullyConnected, {q_fc, w_external}, {q_fc2});
  g.AddNode(kTfLiteBuiltinReshape, {q_fc2}, {q_reshaped});
  g.AddNode(kTfLiteBuiltinDequantize, {q_reshaped}, {f16_out});

  EXPECT_THAT(g.RunFind({f16_in}, {f16_out}, /*shared_tensor_ids=*/{w_external},
                        /*delegate_inputs=*/{f16_in, w_external},
                        /*delegate_outputs=*/{f16_out}),
              UnorderedElementsAre(q_in, q_fc, q_fc2, q_reshaped));
}

TEST(ModelBuilderHelperTest, FindFp16QuantizedTensorIdsHandlesNullInputs) {
  using ::testing::IsEmpty;

  TfLiteContext context = {};
  TfLiteDelegateParams params = {};
  EXPECT_THAT(FindFp16QuantizedTensorIds(context, params, {}, {},
                                         [](int) { return false; }),
              IsEmpty());

  TfLiteIntArray* replace = TfLiteIntArrayCreate(0);
  params.nodes_to_replace = replace;
  EXPECT_THAT(FindFp16QuantizedTensorIds(context, params, {}, {},
                                         [](int) { return false; }),
              IsEmpty());
  TfLiteIntArrayFree(replace);
}

TEST(ModelBuilderHelperTest,
     FindFp16QuantizedTensorIdsDequantizeSeedingAndTaint) {
  using ::testing::IsEmpty;
  using ::testing::UnorderedElementsAre;

  // DEQUANTIZE-only FP16 seeding (no QUANTIZE op in subgraph).
  {
    MiniGraphFixture g;
    const int q_a = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q_b = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinReshape, {q_a}, {q_b});
    g.AddNode(kTfLiteBuiltinDequantize, {q_b}, {f16_out});
    EXPECT_THAT(g.RunFind({}, {f16_out}), UnorderedElementsAre(q_a, q_b));
  }

  // Mixed-boundary multi-hop tainting: FP16 QUANTIZE -> multi-hop -> FP32
  // DEQUANTIZE poisons the entire component.
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q1 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q2 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f32_out = g.AddTensor(kTfLiteFloat32);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q1});
    g.AddNode(kTfLiteBuiltinReshape, {q1}, {q2});
    g.AddNode(kTfLiteBuiltinDequantize, {q2}, {f32_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f32_out}), IsEmpty());
  }
}

TEST(ModelBuilderHelperTest, FindFp16QuantizedTensorIdsQuantParamsAndBounds) {
  using ::testing::IsEmpty;
  using ::testing::UnorderedElementsAre;

  // kTfLiteUInt8 with zero_point=200, scale=250: min_val = 250*(0-200) = -50000
  // fits FP16, while mutating qmin to -128 would overflow (-82000 < -65504).
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_u8 = g.AddTensor(kTfLiteUInt8, kTfLiteArenaRw, /*scale=*/250.0f,
                                 /*zero_point=*/200);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_u8});
    g.AddNode(kTfLiteBuiltinDequantize, {q_u8}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), UnorderedElementsAre(q_u8));
  }

  // kTfLiteInt8 with zero_point=0, scale=400: max_val = 400*127 = 50800 fits
  // FP16, while mutating qmax to 255 would overflow (102000 > 65504).
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_i8 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/400.0f,
                                 /*zero_point=*/0);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_i8});
    g.AddNode(kTfLiteBuiltinDequantize, {q_i8}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), UnorderedElementsAre(q_i8));
  }

  // Dequantized range overflowing +65504 or -65504 is rejected.
  for (const auto& [type, scale, zp] :
       std::vector<std::tuple<TfLiteType, float, int>>{
           {kTfLiteInt8, 300.0f, -128},      // max_val = +76500 > 65504
           {kTfLiteInt8, 300.0f, 127},       // min_val = -76500 < -65504
           {kTfLiteUInt8, 300.0f, 0},        // max_val = +76500 > 65504
           {kTfLiteInt8, 0.0001f, -100000},  // out-of-range int8 zero_point
           {kTfLiteInt8, 0.05f, 128},        // out-of-range int8 zero_point
           {kTfLiteUInt8, 0.05f, -1},        // out-of-range uint8 zero_point
           {kTfLiteUInt8, 0.05f, 256},       // out-of-range uint8 zero_point
           {kTfLiteInt8, 0.0000615f, 0},     // below kMinFp16Scale
           {kTfLiteInt8, -0.05f, 0},         // non-positive scale
           {kTfLiteInt8, std::numeric_limits<float>::quiet_NaN(), 0},
           {kTfLiteInt8, std::numeric_limits<float>::infinity(), 0},
       }) {
    SCOPED_TRACE(absl::StrCat("type=", type, " scale=", scale, " zp=", zp));
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_bad = g.AddTensorWithQuant(type, kTfLiteArenaRw, {scale}, {zp});
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_bad});
    g.AddNode(kTfLiteBuiltinDequantize, {q_bad}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), IsEmpty());
  }

  // Zero scale, per-channel scales, or non-scalar zero_point are rejected.
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_zero =
        g.AddTensorWithQuant(kTfLiteInt8, kTfLiteArenaRw, {0.0f}, {0});
    const int q_per_channel =
        g.AddTensorWithQuant(kTfLiteInt8, kTfLiteArenaRw, {0.05f, 0.05f}, {0});
    const int q_multi_zp =
        g.AddTensorWithQuant(kTfLiteInt8, kTfLiteArenaRw, {0.05f}, {0, 0});
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_zero});
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_per_channel});
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_multi_zp});
    g.AddNode(kTfLiteBuiltinDequantize, {q_zero}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), IsEmpty());
  }
}

TEST(ModelBuilderHelperTest, FindFp16QuantizedTensorIdsRequantizeTransitions) {
  using ::testing::IsEmpty;
  using ::testing::UnorderedElementsAre;

  // Requantize eligible -> eligible links both tensors in one FP16 component:
  // q1 has no boundary of its own (an int8 tensor without quantization is
  // neither FP16 nor FP32), so it is promoted only through q2.
  {
    MiniGraphFixture g;
    const int raw_in = g.AddTensor(kTfLiteInt8);
    const int q1 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q2 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.02f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinReshape, {raw_in}, {q1});
    g.AddNode(kTfLiteBuiltinQuantize, {q1}, {q2});
    g.AddNode(kTfLiteBuiltinDequantize, {q2}, {f16_out});
    EXPECT_THAT(g.RunFind({raw_in}, {f16_out}), UnorderedElementsAre(q1, q2));
  }

  // Requantize eligible -> ineligible (tiny scale or graph output) taints the
  // input component to FP32.
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q1 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q_tiny =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.00001f);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q1});
    g.AddNode(kTfLiteBuiltinQuantize, {q1}, {q_tiny});
    EXPECT_THAT(g.RunFind({f16_in}, {q_tiny}), IsEmpty());
  }

  // Requantize ineligible -> eligible taints the output component to FP32.
  {
    MiniGraphFixture g;
    const int q_io = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q2 = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.02f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {q_io}, {q2});
    g.AddNode(kTfLiteBuiltinDequantize, {q2}, {f16_out});
    EXPECT_THAT(g.RunFind({q_io}, {f16_out}), IsEmpty());
  }
}

TEST(ModelBuilderHelperTest, FindFp16QuantizedTensorIdsRespectsSafetyGuards) {
  using ::testing::IsEmpty;
  using ::testing::UnorderedElementsAre;

  // Pure FP32 boundaries stay FP32.
  {
    MiniGraphFixture g;
    const int f32_in = g.AddTensor(kTfLiteFloat32);
    const int q_mid = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f32_out = g.AddTensor(kTfLiteFloat32);
    g.AddNode(kTfLiteBuiltinQuantize, {f32_in}, {q_mid});
    g.AddNode(kTfLiteBuiltinDequantize, {q_mid}, {f32_out});
    EXPECT_THAT(g.RunFind({f32_in}, {f32_out}), IsEmpty());
  }

  // Scale below ML Drift's FP16 QDQ scale floor (0.000062f) poisons the whole
  // connected component to FP32.
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_ok = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q_tiny =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.0000615f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_ok});
    g.AddNode(kTfLiteBuiltinReshape, {q_ok}, {q_tiny});
    g.AddNode(kTfLiteBuiltinDequantize, {q_tiny}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), IsEmpty());
  }

  // Variable quantized tensors stay FP32.
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_var = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f,
                                  /*zero_point=*/0, /*is_variable=*/true);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_var});
    g.AddNode(kTfLiteBuiltinDequantize, {q_var}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), IsEmpty());
  }

  // Graph I/O and delegate partition I/O tensors stay FP32 on QUANTIZE,
  // DEQUANTIZE, and regular ops (and taint connected activations).
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_out_io =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_out_io});
    EXPECT_THAT(g.RunFind({f16_in}, {q_out_io}), IsEmpty());
  }
  {
    MiniGraphFixture g;
    const int q_in_io =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q_mid = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinReshape, {q_in_io}, {q_mid});
    g.AddNode(kTfLiteBuiltinDequantize, {q_mid}, {f16_out});
    EXPECT_THAT(g.RunFind({q_in_io}, {f16_out}), IsEmpty());
    // Also guarded when only present in delegate_params.input_tensors.
    EXPECT_THAT(g.RunFind({}, {f16_out}, {}, /*delegate_inputs=*/{q_in_io}),
                IsEmpty());
  }
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_in = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int q_part_out =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_in});
    g.AddNode(kTfLiteBuiltinReshape, {q_in}, {q_part_out});
    EXPECT_THAT(g.RunFind({f16_in}, {}, {}, /*delegate_inputs=*/{f16_in},
                          /*delegate_outputs=*/{q_part_out}),
                IsEmpty());
  }

  // Runtime affine-quantized INT4/UINT4/INT2 and non-FP16 float types
  // (BF16/FP64) taint connected components to FP32.
  for (const TfLiteType taint_type : {kTfLiteInt4, kTfLiteUInt4, kTfLiteInt2,
                                      kTfLiteBFloat16, kTfLiteFloat64}) {
    SCOPED_TRACE(absl::StrCat("taint_type=", taint_type));
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_act = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int other =
        (taint_type == kTfLiteBFloat16 || taint_type == kTfLiteFloat64)
            ? g.AddTensor(taint_type, kTfLiteArenaRw)
            : g.AddTensor(taint_type, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_act});
    g.AddNode(kTfLiteBuiltinAdd, {q_act, other}, {q_act});
    g.AddNode(kTfLiteBuiltinDequantize, {q_act}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in, other}, {f16_out}), IsEmpty());
  }
}

TEST(ModelBuilderHelperTest, FindFp16QuantizedTensorIdsStablehloComposites) {
  using ::testing::IsEmpty;
  using ::testing::UnorderedElementsAre;

  // Quantized KV composites handle quantized cache boundaries independently.
  for (const char* name :
       {"odml.sdpa_transposed", "odml.fused_sdpa_cache_update",
        "odml.sparse_sdpa_transposed"}) {
    SCOPED_TRACE(name);
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_query =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int kv_cache_io =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_query});
    g.AddCompositeNode(name, {q_query, kv_cache_io}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in, kv_cache_io}, {f16_out}),
                UnorderedElementsAre(q_query));
  }

  // odml.cache_update skips propagation only when its cache outputs are
  // quantized; float-cache odml.cache_update propagates FP32 taint.
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_k = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int k_cache_out =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int v_cache_out =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_k});
    g.AddCompositeNode("odml.cache_update", {q_k, q_k},
                       {k_cache_out, v_cache_out});
    EXPECT_THAT(g.RunFind({f16_in}, {k_cache_out, v_cache_out}),
                UnorderedElementsAre(q_k));
  }
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_k = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int k_cache_out = g.AddTensor(kTfLiteFloat32);
    const int v_cache_out = g.AddTensor(kTfLiteFloat32);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_k});
    g.AddCompositeNode("odml.cache_update", {q_k, q_k},
                       {k_cache_out, v_cache_out});
    EXPECT_THAT(g.RunFind({f16_in}, {k_cache_out, v_cache_out}), IsEmpty());
  }

  // Composites requiring matching input/output dtypes (e.g. odml.rope,
  // odml.qkv_norm_rope, odml.blocked_ffw, odml.swiglu,
  // odml.scaled_dot_product_attention) propagate FP32 taint normally.
  for (const char* name :
       {"odml.rope", "odml.qkv_norm_rope", "odml.blocked_ffw", "odml.swiglu",
        "odml.scaled_dot_product_attention"}) {
    SCOPED_TRACE(name);
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_in = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f32_out = g.AddTensor(kTfLiteFloat32);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_in});
    g.AddCompositeNode(name, {q_in}, {f32_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f32_out}), IsEmpty());
  }
}

TEST(ModelBuilderHelperTest, FindFp16QuantizedTensorIdsConstDataInputGuards) {
  using ::testing::IsEmpty;
  using ::testing::UnorderedElementsAre;

  // CONCATENATION with a constant FP32 or quantized input lowers that constant
  // via AddConstInput as FP32, tainting sibling activations; FP16 const stays
  // FP16.
  for (const TfLiteType const_type : {kTfLiteFloat32, kTfLiteInt8}) {
    SCOPED_TRACE(absl::StrCat("const_type=", const_type));
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_in = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int c_in = g.AddTensor(const_type, kTfLiteMmapRo,
                                 const_type == kTfLiteInt8 ? 0.05f : 0.0f);
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_in});
    g.AddNode(kTfLiteBuiltinConcatenation, {q_in, c_in}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), IsEmpty());
  }
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_in = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int c_f16 = g.AddTensor(kTfLiteFloat16, kTfLiteMmapRo);
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_in});
    g.AddNode(kTfLiteBuiltinConcatenation, {q_in, c_f16}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}),
                UnorderedElementsAre(q_in, q_out));
  }

  // An op without runtime inputs (e.g. ADD of two constants) lowers FP32 or
  // quantized constants via AddConstInput as FP32, tainting its output; FP16
  // constants stay FP16.
  for (const TfLiteType const_type : {kTfLiteInt8, kTfLiteFloat16}) {
    SCOPED_TRACE(absl::StrCat("const_type=", const_type));
    const float const_scale = const_type == kTfLiteInt8 ? 0.05f : 0.0f;
    MiniGraphFixture g;
    const int c_lhs = g.AddTensor(const_type, kTfLiteMmapRo, const_scale);
    const int c_rhs = g.AddTensor(const_type, kTfLiteMmapRo, const_scale);
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinAdd, {c_lhs, c_rhs}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_EQ(g.RunFind({}, {f16_out}).contains(q_out),
              const_type == kTfLiteFloat16);
  }

  // SELECT_V2 with constant FP32 else branch taints activations.
  {
    MiniGraphFixture g;
    const int cond = g.AddTensor(kTfLiteBool);
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_then =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int c_else = g.AddTensor(kTfLiteFloat32, kTfLiteMmapRo);
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_then});
    g.AddNode(kTfLiteBuiltinSelectV2, {cond, q_then, c_else}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({cond, f16_in}, {f16_out}), IsEmpty());
  }

  // GATHER with constant FP32 params (slot 0) taints, while constant INT32
  // indices (slot 1) do not.
  {
    MiniGraphFixture g;
    const int c_params = g.AddTensor(kTfLiteFloat32, kTfLiteMmapRo);
    const int indices = g.AddTensor(kTfLiteInt32);
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinGather, {c_params, indices}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({indices}, {f16_out}), IsEmpty());
  }
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_params =
        g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int c_indices = g.AddTensor(kTfLiteInt32, kTfLiteMmapRo);
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_params});
    g.AddNode(kTfLiteBuiltinGather, {q_params, c_indices}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}),
                UnorderedElementsAre(q_params, q_out));
  }

  // PAD, MEAN, and DYNAMIC_UPDATE_SLICE with constant FP32 data inputs taint.
  for (const int32_t op : {kTfLiteBuiltinPad, kTfLiteBuiltinMean,
                           kTfLiteBuiltinDynamicUpdateSlice}) {
    SCOPED_TRACE(absl::StrCat("builtin_code=", op));
    MiniGraphFixture g;
    const int c_data = g.AddTensor(kTfLiteFloat32, kTfLiteMmapRo);
    const int idx = g.AddTensor(kTfLiteInt32, kTfLiteMmapRo);
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(op, {c_data, idx}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({}, {f16_out}), IsEmpty());
  }

  // BATCH_MATMUL with >2D constant RHS lowers via AddConstInput as FP32
  // (taints), whereas non-shared 2D constant RHS lowers to FULLY_CONNECTED.
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_lhs = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int c_rhs_3d =
        g.AddTensor(kTfLiteInt8, kTfLiteMmapRo, /*scale=*/0.02f,
                    /*zero_point=*/0, /*is_variable=*/false,
                    /*shape=*/{2, 4, 4});
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_lhs});
    g.AddNode(kTfLiteBuiltinBatchMatmul, {q_lhs, c_rhs_3d}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}), IsEmpty());
  }
  {
    MiniGraphFixture g;
    const int f16_in = g.AddTensor(kTfLiteFloat16);
    const int q_lhs = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int c_rhs_2d =
        g.AddTensor(kTfLiteInt8, kTfLiteMmapRo, /*scale=*/0.02f,
                    /*zero_point=*/0, /*is_variable=*/false,
                    /*shape=*/{4, 4});
    const int q_out = g.AddTensor(kTfLiteInt8, kTfLiteArenaRw, /*scale=*/0.05f);
    const int f16_out = g.AddTensor(kTfLiteFloat16);
    g.AddNode(kTfLiteBuiltinQuantize, {f16_in}, {q_lhs});
    g.AddNode(kTfLiteBuiltinBatchMatmul, {q_lhs, c_rhs_2d}, {q_out});
    g.AddNode(kTfLiteBuiltinDequantize, {q_out}, {f16_out});
    EXPECT_THAT(g.RunFind({f16_in}, {f16_out}),
                UnorderedElementsAre(q_lhs, q_out));
  }
}

}  // namespace
}  // namespace litert::ml_drift
