// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/utils/miscs.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "QnnTypes.h"  // from @qairt

namespace qnn {
namespace {

TEST(TensorWrapperTest, SanityTest) {
  TensorWrapper tensor_wrapper{};

  EXPECT_EQ(tensor_wrapper.GetRank(), 0);
  EXPECT_TRUE(tensor_wrapper.GetDimensions().empty());
  EXPECT_TRUE(std::holds_alternative<UndefinedQuantizeParamsWrapper>(
      tensor_wrapper.GetQuantParams()));
  EXPECT_FALSE(tensor_wrapper.IsPerTensorQuantWithOffsetDiff(tensor_wrapper));
  EXPECT_FALSE(tensor_wrapper.IsQuantU8());
  EXPECT_FALSE(tensor_wrapper.IsQuantI8());
  EXPECT_FALSE(tensor_wrapper.IsQuantU16());
  EXPECT_FALSE(tensor_wrapper.IsQuantI16());
  EXPECT_EQ(tensor_wrapper.GetDataType(), QNN_DATATYPE_UNDEFINED);
  EXPECT_FALSE(tensor_wrapper.IsSubgraphInput());
  EXPECT_FALSE(tensor_wrapper.IsSubgraphOutput());
  EXPECT_FALSE(tensor_wrapper.IsTensorStatic());
  EXPECT_EQ(tensor_wrapper.GetTensorData<std::uint8_t>(), std::nullopt);
  std::vector<std::uint8_t> data = {1, 2, 3};
  // expect no use, since tensor type not correct
  tensor_wrapper.SetTensorData<std::uint8_t>(
      absl::MakeSpan(data.data(), data.size()));
  EXPECT_EQ(tensor_wrapper.GetTensorData<std::uint8_t>(), std::nullopt);
}

TEST(TensorWrapperTest, CopyTensorTest) {
  std::vector<std::uint32_t> dummy_dims = {1, 1, 3};
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  TensorWrapper tensor_wrapper{"", QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8, q_param,
                               dummy_dims};
  TensorWrapper copied{tensor_wrapper};

  EXPECT_EQ(copied.GetRank(), 3);
  EXPECT_EQ(copied.GetDimensions(), dummy_dims);
  EXPECT_TRUE(std::holds_alternative<ScaleOffsetQuantizeParamsWrapper>(
      copied.GetQuantParams()));
  EXPECT_FALSE(copied.IsPerTensorQuantWithOffsetDiff(copied));
  EXPECT_TRUE(copied.IsQuantU8());
  EXPECT_FALSE(copied.IsQuantI8());
  EXPECT_FALSE(copied.IsQuantU16());
  EXPECT_FALSE(copied.IsQuantI16());
  EXPECT_EQ(copied.GetDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_FALSE(copied.IsSubgraphInput());
  EXPECT_FALSE(copied.IsSubgraphOutput());
  EXPECT_TRUE(copied.IsTensorStatic());
  EXPECT_EQ(copied.GetTensorData<std::uint8_t>(), std::nullopt);
  std::vector<std::uint8_t> data = {1, 2, 3};
  copied.SetTensorData<std::uint8_t>(absl::MakeSpan(data.data(), data.size()));
  const auto tensor_data = copied.GetTensorData<std::uint8_t>();
  EXPECT_TRUE(tensor_data.has_value());
  for (size_t i = 0; i < data.size(); i++) {
    EXPECT_EQ((*tensor_data)[i], data[i]);
  }
}

TEST(TensorWrapperTest, SetBoolTensorData) {
  TensorWrapper tensor_wrapper{
      "", QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_BOOL_8, {}, {3}};
  static constexpr std::array<bool, 3> kData{true, false, true};

  ASSERT_TRUE(tensor_wrapper.SetTensorData<bool>(absl::MakeConstSpan(kData)));
  const auto tensor_data = tensor_wrapper.GetTensorData<bool>();
  ASSERT_TRUE(tensor_data);
  EXPECT_THAT(tensor_data.value(), testing::ElementsAreArray(kData));
}

TEST(TensorWrapperTest, MoveTensorTest) {
  std::vector<std::uint32_t> dummy_dims = {1, 1, 3};
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  std::vector<std::uint8_t> data = {1, 2, 3};
  void* data_ptr = reinterpret_cast<void*>(data.data());
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               q_param,
                               dummy_dims,

                               static_cast<uint32_t>(data.size()),
                               data_ptr,
                               true};
  TensorWrapper moved{tensor_wrapper};

  EXPECT_EQ(moved.GetRank(), 3);
  EXPECT_EQ(moved.GetDimensions(), dummy_dims);
  EXPECT_TRUE(std::holds_alternative<ScaleOffsetQuantizeParamsWrapper>(
      moved.GetQuantParams()));
  EXPECT_FALSE(moved.IsPerTensorQuantWithOffsetDiff(moved));
  EXPECT_TRUE(moved.IsQuantU8());
  EXPECT_FALSE(moved.IsQuantI8());
  EXPECT_FALSE(moved.IsQuantU16());
  EXPECT_FALSE(moved.IsQuantI16());
  EXPECT_EQ(moved.GetDataType(), QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_FALSE(moved.IsSubgraphInput());
  EXPECT_FALSE(moved.IsSubgraphOutput());
  EXPECT_TRUE(moved.IsTensorStatic());
  const auto tensor_data = moved.GetTensorData<std::uint8_t>();
  EXPECT_TRUE(tensor_data.has_value());
  for (size_t i = 0; i < data.size(); i++) {
    EXPECT_EQ(tensor_data.value()[i], data[i]);
  }
}

TEST(TensorWrapperTest, QnnTensorTest) {
  std::vector<std::uint32_t> dummy_dims = {1, 1, 3};
  std::vector<std::uint8_t> data = {1, 2, 3};
  void* data_ptr = reinterpret_cast<void*>(data.data());
  const auto data_size =
      std::accumulate(dummy_dims.begin(), dummy_dims.end(),
                      sizeof(decltype(data)::value_type), std::multiplies<>());

  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_APP_WRITE,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               QuantizeParamsWrapperVariant(),
                               dummy_dims,
                               static_cast<uint32_t>(data_size),
                               data_ptr,
                               true};

  Qnn_Tensor_t cloned;
  tensor_wrapper.CloneTo(cloned);
  EXPECT_EQ(cloned.version, QNN_TENSOR_VERSION_2);
  EXPECT_EQ(cloned.v2.id, 0);
  EXPECT_EQ(cloned.v2.type, QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(cloned.v2.dataFormat, QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER);
  EXPECT_EQ(cloned.v2.dataType, QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(cloned.v2.quantizeParams.encodingDefinition,
            QNN_DEFINITION_UNDEFINED);
  EXPECT_EQ(cloned.v2.rank, dummy_dims.size());
  for (size_t i = 0; i < cloned.v2.rank; i++) {
    EXPECT_EQ(cloned.v2.dimensions[i], dummy_dims[i]);
  }
  EXPECT_EQ(cloned.v2.memType, QNN_TENSORMEMTYPE_RAW);
  EXPECT_EQ(cloned.v2.clientBuf.dataSize, data_size);
  const auto* cloned_data =
      reinterpret_cast<const std::uint8_t*>(cloned.v2.clientBuf.data);
  for (size_t i = 0; i < data.size(); i++) {
    EXPECT_EQ(cloned_data[i], data[i]);
  }

  Qnn_Tensor_t& ref = tensor_wrapper.GetQnnTensor();
  EXPECT_EQ(ref.version, QNN_TENSOR_VERSION_2);
  EXPECT_EQ(ref.v2.id, 0);
  EXPECT_EQ(ref.v2.type, QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(ref.v2.dataFormat, QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER);
  EXPECT_EQ(ref.v2.dataType, QNN_DATATYPE_UFIXED_POINT_8);
  EXPECT_EQ(ref.v2.quantizeParams.encodingDefinition, QNN_DEFINITION_UNDEFINED);
  EXPECT_EQ(ref.v2.rank, dummy_dims.size());
  for (size_t i = 0; i < ref.v2.rank; i++) {
    EXPECT_EQ(ref.v2.dimensions[i], dummy_dims[i]);
  }
  EXPECT_EQ(ref.v2.memType, QNN_TENSORMEMTYPE_RAW);
  EXPECT_EQ(ref.v2.clientBuf.dataSize, data_size);
  const auto* ref_data =
      reinterpret_cast<const std::uint8_t*>(ref.v2.clientBuf.data);
  for (size_t i = 0; i < data.size(); i++) {
    EXPECT_EQ(ref_data[i], data[i]);
  }
}

TEST(TensorWrapperTest, IsPerTensorQuantWithOffsetDiff8BitTest) {
  constexpr int kSUFixed8OffsetDiff = 128;
  ScaleOffsetQuantizeParamsWrapper wrapper1(1, 0);
  ScaleOffsetQuantizeParamsWrapper wrapper2(1, kSUFixed8OffsetDiff);
  TensorWrapper tensor_wrapper0{"",
                                QNN_TENSOR_TYPE_STATIC,
                                QNN_DATATYPE_UFIXED_POINT_8,
                                QuantizeParamsWrapperVariant(wrapper1),
                                {}};
  TensorWrapper tensor_wrapper1{"",
                                QNN_TENSOR_TYPE_STATIC,
                                QNN_DATATYPE_SFIXED_POINT_8,
                                QuantizeParamsWrapperVariant(wrapper2),
                                {}};
  EXPECT_TRUE(tensor_wrapper0.IsPerTensorQuantWithOffsetDiff(tensor_wrapper1));
}

TEST(TensorWrapperTest, IsPerTensorQuantWithOffsetDiff16BitTest) {
  constexpr int kSUFixed16OffsetDiff = 32768;
  ScaleOffsetQuantizeParamsWrapper wrapper1(1, 0);
  ScaleOffsetQuantizeParamsWrapper wrapper2(1, kSUFixed16OffsetDiff);
  TensorWrapper tensor_wrapper0{"",
                                QNN_TENSOR_TYPE_STATIC,
                                QNN_DATATYPE_UFIXED_POINT_16,
                                QuantizeParamsWrapperVariant(wrapper1),
                                {}};
  TensorWrapper tensor_wrapper1{"",
                                QNN_TENSOR_TYPE_STATIC,
                                QNN_DATATYPE_SFIXED_POINT_16,
                                QuantizeParamsWrapperVariant(wrapper2),
                                {}};
  EXPECT_TRUE(tensor_wrapper0.IsPerTensorQuantWithOffsetDiff(tensor_wrapper1));
}

TEST(TensorWrapperTest, SetQuantParams) {
  static constexpr float kInitialScale = 0.5f;
  static constexpr int kInitialZeroPoint = 3;
  static constexpr int kQuantizationAxis = 0;
  static constexpr std::uint32_t kNumScaleOffsets = 2;
  static constexpr float kScale = 0.25f;
  static constexpr int kZeroPoint = -1;
  static constexpr int kQnnOffset = -kZeroPoint;

  TensorWrapper tensor_wrapper{
      "",
      QNN_TENSOR_TYPE_STATIC,
      QNN_DATATYPE_SFIXED_POINT_8,
      ScaleOffsetQuantizeParamsWrapper(kInitialScale, kInitialZeroPoint),
      {kNumScaleOffsets, kNumScaleOffsets}};

  tensor_wrapper.SetQuantParams(AxisScaleOffsetQuantizeParamsWrapper(
      kQuantizationAxis, kNumScaleOffsets, kScale, kZeroPoint));

  EXPECT_TRUE(tensor_wrapper.IsPerChannelQuant());
  const auto& quant_params = std::get<AxisScaleOffsetQuantizeParamsWrapper>(
      tensor_wrapper.GetQuantParams());
  EXPECT_EQ(quant_params.GetAxis(), kQuantizationAxis);
  const auto scales = quant_params.GetScales();
  ASSERT_EQ(scales.size(), kNumScaleOffsets);
  EXPECT_FLOAT_EQ(scales[0], kScale);
  EXPECT_FLOAT_EQ(scales[1], kScale);
  EXPECT_THAT(quant_params.GetZeroPoints(),
              testing::ElementsAre(kZeroPoint, kZeroPoint));

  const Qnn_QuantizeParams_t& qnn_quant_params =
      tensor_wrapper.GetQnnTensor().v2.quantizeParams;
  EXPECT_EQ(qnn_quant_params.encodingDefinition, QNN_DEFINITION_DEFINED);
  EXPECT_EQ(qnn_quant_params.quantizationEncoding,
            QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET);
  EXPECT_EQ(qnn_quant_params.axisScaleOffsetEncoding.axis, kQuantizationAxis);
  EXPECT_EQ(qnn_quant_params.axisScaleOffsetEncoding.numScaleOffsets,
            kNumScaleOffsets);
  ASSERT_NE(qnn_quant_params.axisScaleOffsetEncoding.scaleOffset, nullptr);
  EXPECT_FLOAT_EQ(qnn_quant_params.axisScaleOffsetEncoding.scaleOffset[0].scale,
                  kScale);
  EXPECT_EQ(qnn_quant_params.axisScaleOffsetEncoding.scaleOffset[0].offset,
            kQnnOffset);
  EXPECT_FLOAT_EQ(qnn_quant_params.axisScaleOffsetEncoding.scaleOffset[1].scale,
                  kScale);
  EXPECT_EQ(qnn_quant_params.axisScaleOffsetEncoding.scaleOffset[1].offset,
            kQnnOffset);
}

TEST(TensorWrapperTest, StaticTensorTest) {
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UNDEFINED,
                               QuantizeParamsWrapperVariant(),
                               {}};

  EXPECT_TRUE(tensor_wrapper.IsTensorStatic());
  EXPECT_FALSE(tensor_wrapper.IsSubgraphInput());
  EXPECT_FALSE(tensor_wrapper.IsSubgraphOutput());
}

TEST(TensorWrapperTest, SubgraphInputTensorTest) {
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_APP_WRITE,
                               QNN_DATATYPE_UNDEFINED,
                               QuantizeParamsWrapperVariant(),
                               {}};

  EXPECT_FALSE(tensor_wrapper.IsTensorStatic());
  EXPECT_TRUE(tensor_wrapper.IsSubgraphInput());
  EXPECT_FALSE(tensor_wrapper.IsSubgraphOutput());
}

TEST(TensorWrapperTest, SubgraphOutputTensorTest) {
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_APP_READ,
                               QNN_DATATYPE_UNDEFINED,
                               QuantizeParamsWrapperVariant(),
                               {}};

  EXPECT_FALSE(tensor_wrapper.IsTensorStatic());
  EXPECT_FALSE(tensor_wrapper.IsSubgraphInput());
  EXPECT_TRUE(tensor_wrapper.IsSubgraphOutput());
}

TEST(TensorWrapperTest, DumpTensorTest) {
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_APP_READ,
                               QNN_DATATYPE_UNDEFINED,
                               QuantizeParamsWrapperVariant(),
                               {}};

  EXPECT_FALSE(tensor_wrapper.IsMarkedDump());
  tensor_wrapper.MarkDump();
  EXPECT_TRUE(tensor_wrapper.IsMarkedDump());
}

TEST(TensorWrapperTest, GetTensorDataNonStaticTest) {
  std::vector<std::uint32_t> dummy_dims = {1, 1, 3};
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  TensorWrapper tensor_wrapper{"", QNN_TENSOR_TYPE_APP_WRITE,
                               QNN_DATATYPE_UFIXED_POINT_8, q_param,
                               dummy_dims};
  EXPECT_FALSE(tensor_wrapper.GetTensorData<std::uint8_t>().has_value());
}

TEST(TensorWrapperTest, GetTensorDataTest) {
  std::vector<std::uint32_t> dummy_dims = {1, 1, 3};
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  TensorWrapper tensor_wrapper{"", QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8, q_param,
                               dummy_dims};

  EXPECT_FALSE(tensor_wrapper.GetTensorData<float>().has_value());
  EXPECT_FALSE(tensor_wrapper.GetTensorData<std::int8_t>().has_value());
  EXPECT_FALSE(tensor_wrapper.GetTensorData<std::uint8_t>().has_value());
  std::vector<std::uint8_t> data = {1, 2, 3};
  tensor_wrapper.SetTensorData<std::uint8_t>(
      absl::MakeSpan(data.data(), data.size()));
  const auto tensor_data = *(tensor_wrapper.GetTensorData<std::uint8_t>());
  for (size_t i = 0; i < data.size(); i++) {
    EXPECT_EQ(tensor_data[i], data[i]);
  }
}

TEST(TensorWrapperTest, UpdateBitWidthTest) {
  BwScaleOffsetQuantizeParamsWrapper q_param(2, 0.0001f, 0);
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_SFIXED_POINT_8,
                               q_param,
                               {1, 1, 4}};
  EXPECT_TRUE(tensor_wrapper.IsQuantBitwidth(2));

  tensor_wrapper.SetQuantBitwidth(4);
  EXPECT_TRUE(tensor_wrapper.IsQuantBitwidth(4));
  EXPECT_EQ(tensor_wrapper.GetQnnTensor()
                .v2.quantizeParams.bwScaleOffsetEncoding.bitwidth,
            4);

  tensor_wrapper.SetQuantBitwidth(8);
  EXPECT_TRUE(tensor_wrapper.IsQuantBitwidth(8));
  EXPECT_EQ(tensor_wrapper.GetQnnTensor()
                .v2.quantizeParams.bwScaleOffsetEncoding.bitwidth,
            8);
}

TEST(TensorWrapperTest, UpdateBitWidthOnUnsupportedQuantTypeTest) {
  ScaleOffsetQuantizeParamsWrapper q_param(0.0001f, 0);
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_SFIXED_POINT_8,
                               q_param,
                               {1, 1, 4}};
  tensor_wrapper.SetQuantBitwidth(4);
  EXPECT_FALSE(tensor_wrapper.IsQuantBitwidth(4));
}

TEST(TensorWrapperTest, ConvertFromQuantI16ToQuantU16Test) {
  static constexpr float kScale = 0.0001f;
  static constexpr std::int32_t kZeroPoint = -100;
  TensorWrapper tensor_wrapper{
      "",
      QNN_TENSOR_TYPE_APP_WRITE,
      QNN_DATATYPE_SFIXED_POINT_16,
      ScaleOffsetQuantizeParamsWrapper{kScale, kZeroPoint},
      {1, 1, 4}};
  ASSERT_TRUE(tensor_wrapper.IsQuantI16());

  tensor_wrapper.ConvertFromQuantI16ToQuantU16();

  EXPECT_TRUE(tensor_wrapper.IsQuantU16());
  EXPECT_FALSE(tensor_wrapper.IsQuantI16());
  const auto& converted = std::get<ScaleOffsetQuantizeParamsWrapper>(
      tensor_wrapper.GetQuantParams());
  EXPECT_FLOAT_EQ(converted.GetScale(), kScale);
  static constexpr std::int32_t kSUFixed16OffsetDiff = 32768;
  EXPECT_EQ(converted.GetZeroPoint(), kZeroPoint + kSUFixed16OffsetDiff);
}

TEST(TensorWrapperTest, ConvertFromQuantI16ToQuantU16OnNonI16IsNoOp) {
  static constexpr float kScale = 0.0001f;
  static constexpr std::int32_t kZeroPoint = 0;
  TensorWrapper tensor_wrapper{
      "",
      QNN_TENSOR_TYPE_APP_WRITE,
      QNN_DATATYPE_SFIXED_POINT_8,
      ScaleOffsetQuantizeParamsWrapper{kScale, kZeroPoint},
      {1, 1, 4}};

  tensor_wrapper.ConvertFromQuantI16ToQuantU16();

  EXPECT_TRUE(tensor_wrapper.IsQuantI8());
  EXPECT_FALSE(tensor_wrapper.IsQuantU16());
  const auto& unchanged = std::get<ScaleOffsetQuantizeParamsWrapper>(
      tensor_wrapper.GetQuantParams());
  EXPECT_EQ(unchanged.GetZeroPoint(), 0);
}

TEST(TensorWrapperTest, QnnTensorPerTensorQuantConstructTest) {
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               q_param,
                               {1, 1, 3}};
  const auto& qnn_tensor = tensor_wrapper.GetQnnTensor();
  TensorWrapper tensor_wrapper_1(qnn_tensor);
  Qnn_Tensor_t& ref = tensor_wrapper_1.GetQnnTensor();

  EXPECT_EQ(ref.version, qnn_tensor.version);
  EXPECT_EQ(ref.v2.id, qnn_tensor.v2.id);
  EXPECT_STREQ(ref.v2.name, qnn_tensor.v2.name);
  EXPECT_EQ(ref.v2.type, qnn_tensor.v2.type);
  EXPECT_EQ(ref.v2.dataFormat, qnn_tensor.v2.dataFormat);
  EXPECT_EQ(ref.v2.dataType, qnn_tensor.v2.dataType);
  EXPECT_EQ(ref.v2.rank, qnn_tensor.v2.rank);
  EXPECT_EQ(std::vector(ref.v2.dimensions, ref.v2.dimensions + ref.v2.rank),
            std::vector(qnn_tensor.v2.dimensions,
                        qnn_tensor.v2.dimensions + qnn_tensor.v2.rank));
  EXPECT_EQ(ref.v2.quantizeParams.encodingDefinition,
            qnn_tensor.v2.quantizeParams.encodingDefinition);
  EXPECT_EQ(ref.v2.quantizeParams.quantizationEncoding,
            qnn_tensor.v2.quantizeParams.quantizationEncoding);
  EXPECT_FLOAT_EQ(ref.v2.quantizeParams.scaleOffsetEncoding.scale,
                  qnn_tensor.v2.quantizeParams.scaleOffsetEncoding.scale);
  EXPECT_EQ(ref.v2.quantizeParams.scaleOffsetEncoding.offset,
            qnn_tensor.v2.quantizeParams.scaleOffsetEncoding.offset);
  EXPECT_EQ(ref.v2.memType, qnn_tensor.v2.memType);
  EXPECT_EQ(ref.v2.clientBuf.dataSize, qnn_tensor.v2.clientBuf.dataSize);
  EXPECT_EQ(ref.v2.clientBuf.data, qnn_tensor.v2.clientBuf.data);
}

TEST(TensorWrapperTest, QnnTensorPerChannelQuantConstructTest) {
  std::vector<float> scales = {1.0, 1.0};
  std::vector<std::int32_t> zero_points = {0, 0};
  AxisScaleOffsetQuantizeParamsWrapper q_param(
      0, absl::Span<float>(scales.data(), scales.size()),
      absl::Span<std::int32_t>(zero_points.data(), zero_points.size()));
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               q_param,
                               {1, 1, 3}};
  const auto& qnn_tensor = tensor_wrapper.GetQnnTensor();
  TensorWrapper tensor_wrapper_1(qnn_tensor);
  Qnn_Tensor_t& ref = tensor_wrapper.GetQnnTensor();

  EXPECT_EQ(ref.version, qnn_tensor.version);
  EXPECT_EQ(ref.v2.id, qnn_tensor.v2.id);
  EXPECT_STREQ(ref.v2.name, qnn_tensor.v2.name);
  EXPECT_EQ(ref.v2.type, qnn_tensor.v2.type);
  EXPECT_EQ(ref.v2.dataFormat, qnn_tensor.v2.dataFormat);
  EXPECT_EQ(ref.v2.dataType, qnn_tensor.v2.dataType);
  EXPECT_EQ(ref.v2.rank, qnn_tensor.v2.rank);
  EXPECT_EQ(std::vector(ref.v2.dimensions, ref.v2.dimensions + ref.v2.rank),
            std::vector(qnn_tensor.v2.dimensions,
                        qnn_tensor.v2.dimensions + qnn_tensor.v2.rank));
  EXPECT_EQ(ref.v2.quantizeParams.encodingDefinition,
            qnn_tensor.v2.quantizeParams.encodingDefinition);
  EXPECT_EQ(ref.v2.quantizeParams.quantizationEncoding,
            qnn_tensor.v2.quantizeParams.quantizationEncoding);
  EXPECT_FLOAT_EQ(ref.v2.quantizeParams.axisScaleOffsetEncoding.axis,
                  qnn_tensor.v2.quantizeParams.axisScaleOffsetEncoding.axis);
  EXPECT_EQ(
      ref.v2.quantizeParams.axisScaleOffsetEncoding.numScaleOffsets,
      qnn_tensor.v2.quantizeParams.axisScaleOffsetEncoding.numScaleOffsets);
  auto& numScaleOffsets =
      qnn_tensor.v2.quantizeParams.axisScaleOffsetEncoding.numScaleOffsets;
  for (size_t i = 0; i < numScaleOffsets; ++i) {
    auto& qnn_tensor_scale_offset =
        qnn_tensor.v2.quantizeParams.axisScaleOffsetEncoding.scaleOffset;
    auto& ref_scale_offset =
        ref.v2.quantizeParams.axisScaleOffsetEncoding.scaleOffset;
    EXPECT_EQ(ref_scale_offset[i].scale, qnn_tensor_scale_offset[i].scale);
    EXPECT_EQ(ref_scale_offset[i].offset, qnn_tensor_scale_offset[i].offset);
  }

  EXPECT_EQ(ref.v2.memType, qnn_tensor.v2.memType);
  EXPECT_EQ(ref.v2.clientBuf.dataSize, qnn_tensor.v2.clientBuf.dataSize);
  EXPECT_EQ(ref.v2.clientBuf.data, qnn_tensor.v2.clientBuf.data);
}

TEST(TensorWrapperTest, SameTensorWrapperTest) {
  TensorWrapper tensor_wrapper_1{};
  EXPECT_EQ(tensor_wrapper_1, tensor_wrapper_1);
  TensorWrapper& tensor_wrapper_ref = tensor_wrapper_1;
  EXPECT_EQ(tensor_wrapper_1, tensor_wrapper_ref);
}

TEST(TensorWrapperTest, ToStringNoQuant) {
  TensorWrapper tensor_wrapper{"my_tensor",
                               QNN_TENSOR_TYPE_NATIVE,
                               QNN_DATATYPE_FLOAT_32,
                               QuantizeParamsWrapperVariant(),
                               {1, 2, 3}};
  const std::string str = tensor_wrapper.ToString();
  EXPECT_EQ(str,
            "name=\"my_tensor\" dtype=QNN_DATATYPE_FLOAT_32 dims=[1,2,3] "
            "(no quantization)");
}

TEST(TensorWrapperTest, ToStringPerTensorQuant) {
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  TensorWrapper tensor_wrapper{"q_tensor",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               q_param,
                               {1, 1, 3}};
  const std::string str = tensor_wrapper.ToString();
  EXPECT_EQ(str,
            "name=\"q_tensor\" dtype=QNN_DATATYPE_UFIXED_POINT_8 dims=[1,1,3] "
            "per-tensor-quant");
}

TEST(TensorWrapperTest, ToStringPerChannelQuant) {
  std::vector<float> scales = {1.0, 1.0};
  std::vector<std::int32_t> zero_points = {0, 0};
  AxisScaleOffsetQuantizeParamsWrapper q_param(
      0, absl::Span<float>(scales.data(), scales.size()),
      absl::Span<std::int32_t>(zero_points.data(), zero_points.size()));
  TensorWrapper tensor_wrapper{"pc_tensor",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               q_param,
                               {1, 1, 3}};
  EXPECT_EQ(tensor_wrapper.ToString(),
            "name=\"pc_tensor\" dtype=QNN_DATATYPE_UFIXED_POINT_8 dims=[1,1,3] "
            "per-channel-quant");
}

TEST(TensorWrapperTest, QnnTensorIdAndName) {
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  TensorWrapper tensor_wrapper{"tensor_name",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               q_param,
                               {1, 1, 3}};
  const uint32_t id = tensor_wrapper.GetId();
  EXPECT_EQ(id, 0);
  std::string tensor_name = tensor_wrapper.GetName();
  EXPECT_EQ(tensor_name, "tensor_name");
}

TEST(TensorWrapperTest, ConstQnnTensorPerTensorQuantConstructTest) {
  ScaleOffsetQuantizeParamsWrapper q_param(1, 0);
  TensorWrapper tensor_wrapper{"",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_UFIXED_POINT_8,
                               q_param,
                               {1, 1, 3}};
  const auto& qnn_tensor = tensor_wrapper.GetQnnTensor();
  const TensorWrapper tensor_wrapper_1(qnn_tensor);
  const Qnn_Tensor_t& ref = tensor_wrapper_1.GetQnnTensor();

  EXPECT_EQ(ref.version, qnn_tensor.version);
  EXPECT_EQ(ref.v2.id, qnn_tensor.v2.id);
  EXPECT_STREQ(ref.v2.name, qnn_tensor.v2.name);
  EXPECT_EQ(ref.v2.type, qnn_tensor.v2.type);
  EXPECT_EQ(ref.v2.dataFormat, qnn_tensor.v2.dataFormat);
  EXPECT_EQ(ref.v2.dataType, qnn_tensor.v2.dataType);
  EXPECT_EQ(ref.v2.rank, qnn_tensor.v2.rank);
  EXPECT_EQ(std::vector(ref.v2.dimensions, ref.v2.dimensions + ref.v2.rank),
            std::vector(qnn_tensor.v2.dimensions,
                        qnn_tensor.v2.dimensions + qnn_tensor.v2.rank));
  EXPECT_EQ(ref.v2.quantizeParams.encodingDefinition,
            qnn_tensor.v2.quantizeParams.encodingDefinition);
  EXPECT_EQ(ref.v2.quantizeParams.quantizationEncoding,
            qnn_tensor.v2.quantizeParams.quantizationEncoding);
  EXPECT_FLOAT_EQ(ref.v2.quantizeParams.scaleOffsetEncoding.scale,
                  qnn_tensor.v2.quantizeParams.scaleOffsetEncoding.scale);
  EXPECT_EQ(ref.v2.quantizeParams.scaleOffsetEncoding.offset,
            qnn_tensor.v2.quantizeParams.scaleOffsetEncoding.offset);
  EXPECT_EQ(ref.v2.memType, qnn_tensor.v2.memType);
  EXPECT_EQ(ref.v2.clientBuf.dataSize, qnn_tensor.v2.clientBuf.dataSize);
  EXPECT_EQ(ref.v2.clientBuf.data, qnn_tensor.v2.clientBuf.data);
}

template <typename T, bool is_quant_defined = false>
void ValidateTensor(const Qnn_Tensor_t& tensor,
                    const Qnn_DataType_t expected_datatype,
                    const std::vector<uint32_t>& expected_dims,
                    const std::vector<T>& expected_data) {
  EXPECT_EQ(tensor.version, QNN_TENSOR_VERSION_2);
  EXPECT_EQ(tensor.v2.id, 0);
  EXPECT_EQ(tensor.v2.type, QNN_TENSOR_TYPE_APP_WRITE);
  EXPECT_EQ(tensor.v2.dataFormat, QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER);
  EXPECT_EQ(tensor.v2.dataType, expected_datatype);
  if constexpr (is_quant_defined) {
    EXPECT_EQ(tensor.v2.quantizeParams.encodingDefinition,
              QNN_DEFINITION_DEFINED);
  } else {
    EXPECT_EQ(tensor.v2.quantizeParams.encodingDefinition,
              QNN_DEFINITION_UNDEFINED);
  }
  EXPECT_EQ(tensor.v2.memType, QNN_TENSORMEMTYPE_RAW);

  // Validate dimensions.
  ASSERT_EQ(tensor.v2.rank, expected_dims.size());
  EXPECT_THAT(std::vector<uint32_t>(tensor.v2.dimensions,
                                    tensor.v2.dimensions + tensor.v2.rank),
              ::testing::ElementsAreArray(expected_dims));

  // Validate data buffer.
  ASSERT_EQ(tensor.v2.clientBuf.dataSize, expected_data.size() * sizeof(T));
  const auto* tensor_data_ptr = static_cast<const T*>(tensor.v2.clientBuf.data);
  EXPECT_THAT(
      std::vector<T>(tensor_data_ptr, tensor_data_ptr + expected_data.size()),
      ::testing::ElementsAreArray(expected_data));
}

template <typename T, size_t bitwidth = 0>
void RunQnnTensorImplicitCopyTest(Qnn_DataType_t datatype) {
  const std::vector<std::uint32_t> kDims = {1, 1, 4};
  std::vector<T> data = {1, 0, 1, 0};
  QuantizeParamsWrapperVariant quant_param;
  if constexpr (bitwidth == kQuantBitWidth4) {
    std::vector<int8_t> packed_data;
    // TODO (chunhsue-qti): Maybe BwAxisScaleOffsetQuantizeParamsWrapper should
    // also be tested.
    quant_param.emplace<BwScaleOffsetQuantizeParamsWrapper>(kQuantBitWidth4,
                                                            1.0f, 0);
    packed_data.reserve(data.size() / 2);
    for (size_t i = 0; i < data.size() / 2; ++i) {
      uint8_t low_nibble = data[i * 2] & 0x0F;
      uint8_t high_nibble = data[i * 2 + 1] & 0x0F;
      packed_data.emplace_back((high_nibble << 4) | low_nibble);
    }
    data = packed_data;
  } else if constexpr (bitwidth == kQuantBitWidth2) {
    quant_param.emplace<BwScaleOffsetQuantizeParamsWrapper>(kQuantBitWidth2,
                                                            1.0f, 0);
    std::vector<int8_t> packed_data;
    ConvertDataFromInt8ToInt2(data, packed_data);
    data = packed_data;
  }

  const auto data_size = data.size() * sizeof(T);
  const void* data_ptr = static_cast<const void*>(data.data());

  TensorWrapper tensor_wrapper{
      "",    QNN_TENSOR_TYPE_APP_WRITE,        datatype, quant_param,
      kDims, static_cast<uint32_t>(data_size), data_ptr, false};

  Qnn_Tensor_t cloned_tensor;
  tensor_wrapper.CloneTo(cloned_tensor);
  Qnn_Tensor_t& ref_tensor = tensor_wrapper.GetQnnTensor();
  if constexpr (bitwidth == kQuantBitWidth4) {
    auto int8_data = UnpackInt4Data(data.data(), data.size());
    ValidateTensor<int8_t, true>(cloned_tensor, QNN_DATATYPE_SFIXED_POINT_8,
                                 kDims, int8_data);
    ValidateTensor<int8_t, true>(ref_tensor, QNN_DATATYPE_SFIXED_POINT_8, kDims,
                                 int8_data);
  } else if constexpr (bitwidth == kQuantBitWidth2) {
    auto int8_data = UnpackInt2Data(data.data(), data.size());
    ValidateTensor<int8_t, true>(cloned_tensor, QNN_DATATYPE_SFIXED_POINT_8,
                                 kDims, int8_data);
    ValidateTensor<int8_t, true>(ref_tensor, QNN_DATATYPE_SFIXED_POINT_8, kDims,
                                 int8_data);
  } else {
    ValidateTensor(cloned_tensor, datatype, kDims, data);
    ValidateTensor(ref_tensor, datatype, kDims, data);
  }
}

TEST(TensorWrapperDatatypeTest, UFIXED_POINT_8) {
  RunQnnTensorImplicitCopyTest<std::uint8_t>(QNN_DATATYPE_UFIXED_POINT_8);
}
TEST(TensorWrapperDatatypeTest, SFIXED_POINT_8) {
  RunQnnTensorImplicitCopyTest<std::int8_t>(QNN_DATATYPE_SFIXED_POINT_8);
}
TEST(TensorWrapperDatatypeTest, UFIXED_POINT_16) {
  RunQnnTensorImplicitCopyTest<std::uint16_t>(QNN_DATATYPE_UFIXED_POINT_16);
}
TEST(TensorWrapperDatatypeTest, SFIXED_POINT_16) {
  RunQnnTensorImplicitCopyTest<std::int16_t>(QNN_DATATYPE_SFIXED_POINT_16);
}
TEST(TensorWrapperDatatypeTest, SFIXED_POINT_4) {
  RunQnnTensorImplicitCopyTest<std::int8_t, kQuantBitWidth4>(
      QNN_DATATYPE_SFIXED_POINT_8);
}
TEST(TensorWrapperDatatypeTest, SFIXED_POINT_2) {
  RunQnnTensorImplicitCopyTest<std::int8_t, kQuantBitWidth2>(
      QNN_DATATYPE_SFIXED_POINT_8);
}

using TensorEqualParams =
    std::tuple<std::string, std::string, Qnn_TensorType_t, Qnn_TensorType_t,
               Qnn_DataType_t, Qnn_DataType_t, std::vector<uint32_t>,
               std::vector<uint32_t>, bool>;
class TensorWrapperEqualTest
    : public ::testing::TestWithParam<TensorEqualParams> {};
TEST_P(TensorWrapperEqualTest, EqualityOperator) {
  auto [name1, name2, tensor_type1, tensor_type2, data_tensor_type1,
        data_tensor_type2, dims1, dims2, tweak_data] = GetParam();

  auto make_data = [](const std::vector<uint32_t>& dims,
                      Qnn_DataType_t data_type, uint8_t fill) {
    uint32_t count =
        std::accumulate(dims.begin(), dims.end(), 1u, std::multiplies<>());
    return std::vector<uint8_t>(count * GetDataTypeSize(data_type), fill);
  };
  std::vector<uint8_t> data1 = make_data(dims1, data_tensor_type1, 1);
  std::vector<uint8_t> data2 = make_data(dims2, data_tensor_type2, 1);

  if (tweak_data && tensor_type1 == tensor_type2 &&
      data_tensor_type1 == data_tensor_type2 && dims1 == dims2 &&
      !data2.empty()) {
    data2[0] = 100;
  }

  TensorWrapper wrapper1{name1,
                         tensor_type1,
                         data_tensor_type1,
                         QuantizeParamsWrapperVariant(),
                         dims1,
                         static_cast<uint32_t>(data1.size()),
                         data1.data(),
                         true};
  TensorWrapper wrapper2{name2,
                         tensor_type2,
                         data_tensor_type2,
                         QuantizeParamsWrapperVariant(),
                         dims2,
                         static_cast<uint32_t>(data2.size()),
                         data2.data(),
                         true};

  const bool expected_equal = (name1 == name2) &&
                              (tensor_type1 == tensor_type2) &&
                              (data_tensor_type1 == data_tensor_type2) &&
                              (dims1 == dims2) && !tweak_data;
  EXPECT_EQ(wrapper1 == wrapper2, expected_equal);
}
INSTANTIATE_TEST_SUITE_P(TensorWrapperTest_Combinations, TensorWrapperEqualTest,
                         ::testing::Values(
                             // All fields same
                             TensorEqualParams{"",
                                               "",
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               {1, 1, 3},
                                               {1, 1, 3},
                                               false},
                             // Tensor type
                             TensorEqualParams{
                                 "",
                                 "",
                                 QNN_TENSOR_TYPE_STATIC,
                                 QNN_TENSOR_TYPE_UPDATEABLE_STATIC,
                                 QNN_DATATYPE_UFIXED_POINT_8,
                                 QNN_DATATYPE_UFIXED_POINT_8,
                                 {1, 1, 3},
                                 {1, 1, 3},
                                 false},
                             // Data type
                             TensorEqualParams{"",
                                               "",
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               QNN_DATATYPE_FLOAT_32,
                                               {1, 1, 3},
                                               {1, 1, 3},
                                               false},
                             // Rank
                             TensorEqualParams{"",
                                               "",
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               {1, 1, 3},
                                               {1, 1, 3, 1},
                                               false},
                             // Dimensions
                             TensorEqualParams{"",
                                               "",
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               {1, 1, 3},
                                               {1, 1, 4},
                                               false},
                             // Data value
                             TensorEqualParams{"",
                                               "",
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               {1, 1, 3},
                                               {1, 1, 3},
                                               true},
                             // Name
                             TensorEqualParams{"1",
                                               "2",
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_TENSOR_TYPE_STATIC,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               QNN_DATATYPE_UFIXED_POINT_8,
                                               {1, 1, 3},
                                               {1, 1, 3},
                                               false}));

TEST(TensorWrapperTest, SetMemHandle) {
  TensorWrapper tensor_wrapper{};
  const auto& qnn_tensor = tensor_wrapper.GetQnnTensor();
  int mem_handle{};
  tensor_wrapper.SetMemHandle(&mem_handle);
  EXPECT_EQ(qnn_tensor.v2.memType, QNN_TENSORMEMTYPE_MEMHANDLE);
  EXPECT_EQ(qnn_tensor.v2.memHandle, &mem_handle);
  tensor_wrapper.SetMemHandle(nullptr);
  EXPECT_EQ(qnn_tensor.v2.memType, QNN_TENSORMEMTYPE_MEMHANDLE);
  EXPECT_FALSE(qnn_tensor.v2.memHandle);
}

TEST(TensorWrapperTest, BwFloatBlockInt4UnpackAndBitwidth) {
  const std::vector<std::uint32_t> dims = {1, 8};
  const std::vector<std::uint32_t> block_sizes = {1, 8};
  const std::vector<float> scales = {0.25f};
  const std::vector<float> zero_points = {0.0f};
  BwFloatBlockQuantizeParamsWrapper q_param(kQuantBitWidth4, block_sizes,
                                            scales, zero_points);
  // 8 signed int4 values packed into 4 bytes: {1, 2, -1, -2, 3, 4, -3, -4}.
  const std::vector<std::uint8_t> packed = {0x21, 0xEF, 0x43, 0xCD};
  TensorWrapper tensor_wrapper{"bw_block_w",
                               QNN_TENSOR_TYPE_STATIC,
                               QNN_DATATYPE_SFIXED_POINT_8,
                               q_param,
                               dims,
                               static_cast<std::uint32_t>(packed.size()),
                               packed.data(),
                               /*copy_data=*/false};

  EXPECT_TRUE(tensor_wrapper.IsQuantBitwidth(kQuantBitWidth4));
  EXPECT_FALSE(tensor_wrapper.IsQuantBitwidth(kQuantBitWidth2));
  const auto data = tensor_wrapper.GetTensorData<std::int8_t>();
  ASSERT_TRUE(data.has_value());
  EXPECT_THAT(*data, testing::ElementsAre(1, 2, -1, -2, 3, 4, -3, -4));

  tensor_wrapper.SetQuantBitwidth(kQuantBitWidth2);
  EXPECT_TRUE(tensor_wrapper.IsQuantBitwidth(kQuantBitWidth2));
}

TEST(TensorWrapperTest, TryGetTensorBytesDetectsOverflow) {
  TensorWrapper normal{"normal",
                       QNN_TENSOR_TYPE_NATIVE,
                       QNN_DATATYPE_FLOAT_32,
                       QuantizeParamsWrapperVariant{},
                       {2, 4}};
  EXPECT_EQ(normal.TryGetTensorBytes(), 32);

  TensorWrapper overflow{"overflow",
                         QNN_TENSOR_TYPE_NATIVE,
                         QNN_DATATYPE_FLOAT_64,
                         QuantizeParamsWrapperVariant{},
                         {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
  EXPECT_EQ(overflow.TryGetTensorBytes(), std::nullopt);
  EXPECT_EQ(overflow.GetTensorBytes(), 0);
}
}  // namespace
}  // namespace qnn
