// Copyright 2024 Google LLC.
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
//
// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/compiler/quant_apply.h"

#include <cstdint>
#include <limits>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/compiler/quant_override_loader.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace litert::qnn {
namespace {

// ============================================================
// QuantizeFloats (uniform scale) tests
// ============================================================

TEST(QuantizeFloatsTest, Int8Nominal) {
  // scale=1, zero_point=0: values round to themselves
  std::vector<float> in = {1.0f, -2.0f, 0.0f};
  auto out = QuantizeFloats<std::int8_t>(absl::MakeSpan(in), 1.0f, 0);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], -2);
  EXPECT_EQ(out[2], 0);
}

TEST(QuantizeFloatsTest, Uint8WithZeroPoint) {
  // scale=1, zero_point=128 (asymmetric): 0.0 → 128, -1.0 → 127, 1.0 → 129
  std::vector<float> in = {0.0f, -1.0f, 1.0f};
  auto out = QuantizeFloats<std::uint8_t>(absl::MakeSpan(in), 1.0f, 128);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_EQ(out[0], 128);
  EXPECT_EQ(out[1], 127);
  EXPECT_EQ(out[2], 129);
}

TEST(QuantizeFloatsTest, SaturationClampsAtInt8Max) {
  // 1000.0 / 1.0 = 1000, clamped to 127
  std::vector<float> in = {1000.0f};
  auto out = QuantizeFloats<std::int8_t>(absl::MakeSpan(in), 1.0f, 0);
  EXPECT_EQ(out[0], std::numeric_limits<std::int8_t>::max());
}

TEST(QuantizeFloatsTest, SaturationClampsAtInt8Min) {
  std::vector<float> in = {-1000.0f};
  auto out = QuantizeFloats<std::int8_t>(absl::MakeSpan(in), 1.0f, 0);
  EXPECT_EQ(out[0], std::numeric_limits<std::int8_t>::min());
}

TEST(QuantizeFloatsTest, EmptyInputProducesEmptyOutput) {
  std::vector<float> in;
  auto out = QuantizeFloats<std::int8_t>(absl::MakeSpan(in), 1.0f, 0);
  EXPECT_TRUE(out.empty());
}

TEST(QuantizeFloatsTest, ScaleApplied) {
  // scale=0.5: 1.0 / 0.5 = 2.0
  std::vector<float> in = {1.0f};
  auto out = QuantizeFloats<std::int8_t>(absl::MakeSpan(in), 0.5f, 0);
  EXPECT_EQ(out[0], 2);
}

// ============================================================
// QuantizeFloats (per-channel) tests
// ============================================================

TEST(QuantizeFloatsPerChannelTest, NominalPerChannel) {
  // Each element quantized with its own scale
  std::vector<float> in = {2.0f, 3.0f, 4.0f};
  std::vector<float> scales = {1.0f, 1.0f, 2.0f};
  auto out = QuantizeFloats(absl::MakeSpan(in), absl::MakeSpan(scales));
  ASSERT_EQ(out.size(), 3u);
  EXPECT_EQ(out[0], 2);   // 2.0 / 1.0
  EXPECT_EQ(out[1], 3);   // 3.0 / 1.0
  EXPECT_EQ(out[2], 2);   // 4.0 / 2.0
}

TEST(QuantizeFloatsPerChannelTest, SaturationPerChannel) {
  std::vector<float> in = {1e10f};
  std::vector<float> scales = {1.0f};
  auto out = QuantizeFloats(absl::MakeSpan(in), absl::MakeSpan(scales));
  EXPECT_EQ(out[0], std::numeric_limits<std::int32_t>::max());
}

TEST(QuantizeFloatsPerChannelTest, EmptyInputProducesEmptyOutput) {
  std::vector<float> in;
  std::vector<float> scales;
  auto out = QuantizeFloats(absl::MakeSpan(in), absl::MakeSpan(scales));
  EXPECT_TRUE(out.empty());
}

// ============================================================
// ApplyQuantOverride tests
// ============================================================

TEST(ApplyQuantOverrideTest, NullWrapperReturnsFalse) {
  absl::flat_hash_map<std::string, QuantEncoding> enc_map;
  enc_map["t"] = {0.01f, 128, QNN_DATATYPE_UFIXED_POINT_8};
  EXPECT_FALSE(ApplyQuantOverride(enc_map, "t", nullptr));
}

TEST(ApplyQuantOverrideTest, MissingKeyReturnsFalse) {
  ::qnn::TensorPool pool;
  ::qnn::TensorWrapper& w = pool.CreateNativeTensor(
      QNN_DATATYPE_FLOAT_32, ::qnn::UndefinedQuantizeParamsWrapper{}, {1});
  absl::flat_hash_map<std::string, QuantEncoding> enc_map;
  EXPECT_FALSE(ApplyQuantOverride(enc_map, "not_present", &w));
}

TEST(ApplyQuantOverrideTest, NonStaticActivationUpdatesDtypeOnly) {
  ::qnn::TensorPool pool;
  // CreateNativeTensor creates a non-static (native/activation) tensor
  ::qnn::TensorWrapper& w = pool.CreateNativeTensor(
      QNN_DATATYPE_FLOAT_32, ::qnn::UndefinedQuantizeParamsWrapper{}, {4});

  absl::flat_hash_map<std::string, QuantEncoding> enc_map;
  enc_map["act"] = {0.01f, 128, QNN_DATATYPE_UFIXED_POINT_8};

  EXPECT_TRUE(ApplyQuantOverride(enc_map, "act", &w));
  EXPECT_EQ(w.GetDataType(), QNN_DATATYPE_UFIXED_POINT_8);

  // Check quant params were set
  const auto& qp = w.GetQuantParams();
  const auto& sop =
      std::get<::qnn::ScaleOffsetQuantizeParamsWrapper>(qp);
  EXPECT_FLOAT_EQ(sop.GetScale(), 0.01f);
  EXPECT_EQ(sop.GetZeroPoint(), 128);
}

TEST(ApplyQuantOverrideTest, StaticFloat32QuantizedToInt8) {
  ::qnn::TensorPool pool;
  // Fill with float values: [0.5, 1.0, -0.5]
  // scale=0.5, zero_point=0 → [1, 2, -1]
  std::vector<float> data = {0.5f, 1.0f, -0.5f};
  ::qnn::TensorWrapper& w = pool.CreateStaticTensor(
      QNN_DATATYPE_FLOAT_32, ::qnn::UndefinedQuantizeParamsWrapper{}, {3},
      data.size() * sizeof(float), data.data());

  absl::flat_hash_map<std::string, QuantEncoding> enc_map;
  enc_map["weight"] = {0.5f, 0, QNN_DATATYPE_SFIXED_POINT_8};

  EXPECT_TRUE(ApplyQuantOverride(enc_map, "weight", &w));
  EXPECT_EQ(w.GetDataType(), QNN_DATATYPE_SFIXED_POINT_8);

  const auto quantized = w.GetTensorData<std::int8_t>();
  ASSERT_TRUE(quantized.has_value());
  EXPECT_EQ((*quantized)[0], 1);   // 0.5 / 0.5 = 1
  EXPECT_EQ((*quantized)[1], 2);   // 1.0 / 0.5 = 2
  EXPECT_EQ((*quantized)[2], -1);  // -0.5 / 0.5 = -1
}

TEST(ApplyQuantOverrideTest, StaticFloat32QuantizedToUint8) {
  ::qnn::TensorPool pool;
  std::vector<float> data = {0.0f};
  ::qnn::TensorWrapper& w = pool.CreateStaticTensor(
      QNN_DATATYPE_FLOAT_32, ::qnn::UndefinedQuantizeParamsWrapper{}, {1},
      sizeof(float), data.data());

  absl::flat_hash_map<std::string, QuantEncoding> enc_map;
  enc_map["w"] = {1.0f, 128, QNN_DATATYPE_UFIXED_POINT_8};

  EXPECT_TRUE(ApplyQuantOverride(enc_map, "w", &w));
  EXPECT_EQ(w.GetDataType(), QNN_DATATYPE_UFIXED_POINT_8);

  const auto quantized = w.GetTensorData<std::uint8_t>();
  ASSERT_TRUE(quantized.has_value());
  // 0.0 / 1.0 + 128 = 128
  EXPECT_EQ((*quantized)[0], 128u);
}

// ============================================================
// DeriveAndApplyBiasQuant tests
// ============================================================

TEST(DeriveAndApplyBiasQuantTest, BiasIdxOutOfRangeIsNoop) {
  ::qnn::TensorPool pool;
  ::qnn::TensorWrapper& act = pool.CreateNativeTensor(
      QNN_DATATYPE_FLOAT_32, ::qnn::ScaleOffsetQuantizeParamsWrapper(0.1f, 0),
      {4});
  std::vector<::qnn::TensorWrapperRef> tensors = {act};
  // bias_idx=5 >= tensors.size()=1 → no-op
  DeriveAndApplyBiasQuant(tensors, 0, 0, 5);
  // act tensor unchanged
  EXPECT_EQ(act.GetDataType(), QNN_DATATYPE_FLOAT_32);
}

TEST(DeriveAndApplyBiasQuantTest, BiasNotStaticFloat32IsNoop) {
  ::qnn::TensorPool pool;
  ::qnn::ScaleOffsetQuantizeParamsWrapper act_qp(0.1f, 0);
  ::qnn::ScaleOffsetQuantizeParamsWrapper wt_qp(0.2f, 0);
  ::qnn::TensorWrapper& act =
      pool.CreateNativeTensor(QNN_DATATYPE_FLOAT_32, act_qp, {1});
  ::qnn::TensorWrapper& weight =
      pool.CreateNativeTensor(QNN_DATATYPE_SFIXED_POINT_8, wt_qp, {1});
  // bias is non-static (native tensor)
  ::qnn::TensorWrapper& bias =
      pool.CreateNativeTensor(QNN_DATATYPE_FLOAT_32,
                               ::qnn::UndefinedQuantizeParamsWrapper{}, {1});
  std::vector<::qnn::TensorWrapperRef> tensors = {act, weight, bias};
  DeriveAndApplyBiasQuant(tensors, /*act=*/0, /*weight=*/1, /*bias=*/2);
  // bias dtype unchanged — it's not static
  EXPECT_EQ(bias.GetDataType(), QNN_DATATYPE_FLOAT_32);
}

TEST(DeriveAndApplyBiasQuantTest, PerTensorWeightDerivesBiasInt32) {
  ::qnn::TensorPool pool;
  // act_scale=0.1, weight_scale=0.2 → bias_scale=0.02
  // bias values [0.02, 0.04] → q32=[1, 2]
  ::qnn::ScaleOffsetQuantizeParamsWrapper act_qp(0.1f, 0);
  ::qnn::ScaleOffsetQuantizeParamsWrapper wt_qp(0.2f, 0);

  ::qnn::TensorWrapper& act =
      pool.CreateNativeTensor(QNN_DATATYPE_FLOAT_32, act_qp, {1});
  std::vector<float> wt_data = {1.0f};
  ::qnn::TensorWrapper& weight = pool.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, wt_qp, {1}, sizeof(float), wt_data.data());
  std::vector<float> bias_data = {0.02f, 0.04f};
  ::qnn::TensorWrapper& bias = pool.CreateStaticTensor(
      QNN_DATATYPE_FLOAT_32, ::qnn::UndefinedQuantizeParamsWrapper{}, {2},
      bias_data.size() * sizeof(float), bias_data.data());

  std::vector<::qnn::TensorWrapperRef> tensors = {act, weight, bias};
  DeriveAndApplyBiasQuant(tensors, /*act=*/0, /*weight=*/1, /*bias=*/2);

  EXPECT_EQ(bias.GetDataType(), QNN_DATATYPE_SFIXED_POINT_32);
  const auto q = bias.GetTensorData<std::int32_t>();
  ASSERT_TRUE(q.has_value());
  EXPECT_EQ((*q)[0], 1);  // 0.02 / 0.02 = 1
  EXPECT_EQ((*q)[1], 2);  // 0.04 / 0.02 = 2
}

TEST(DeriveAndApplyBiasQuantTest, PerChannelWeightSizeMismatchIsNoop) {
  ::qnn::TensorPool pool;
  ::qnn::ScaleOffsetQuantizeParamsWrapper act_qp(0.1f, 0);

  // Per-channel weight with 3 channels
  std::vector<float> scales3 = {0.2f, 0.3f, 0.4f};
  std::vector<std::int32_t> zeros3 = {0, 0, 0};
  ::qnn::AxisScaleOffsetQuantizeParamsWrapper wt_qp(
      0, absl::MakeSpan(scales3), absl::MakeSpan(zeros3));

  ::qnn::TensorWrapper& act =
      pool.CreateNativeTensor(QNN_DATATYPE_FLOAT_32, act_qp, {1});
  std::vector<std::int8_t> wt_data = {1, 2, 3};
  ::qnn::TensorWrapper& weight = pool.CreateStaticTensor(
      QNN_DATATYPE_SFIXED_POINT_8, wt_qp, {3}, wt_data.size(), wt_data.data());
  // bias has only 2 elements — size mismatch with 3 channels
  std::vector<float> bias_data = {0.1f, 0.2f};
  ::qnn::TensorWrapper& bias = pool.CreateStaticTensor(
      QNN_DATATYPE_FLOAT_32, ::qnn::UndefinedQuantizeParamsWrapper{}, {2},
      bias_data.size() * sizeof(float), bias_data.data());

  std::vector<::qnn::TensorWrapperRef> tensors = {act, weight, bias};
  DeriveAndApplyBiasQuant(tensors, /*act=*/0, /*weight=*/1, /*bias=*/2);

  // No change — size mismatch triggers early return
  EXPECT_EQ(bias.GetDataType(), QNN_DATATYPE_FLOAT_32);
}

}  // namespace
}  // namespace litert::qnn
