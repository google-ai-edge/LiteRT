// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/tools/convert_quant_to_float.h"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "litert/core/util/flatbuffer_tools.h"

namespace litert::tools {
namespace {

template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

class ConvertQuantToFloatTest : public testing::Test {
 protected:
  void SetUp() override {
    model_.version = 3;
    model_.buffers.push_back(std::make_unique<tflite::BufferT>());
    model_.subgraphs.push_back(std::make_unique<tflite::SubGraphT>());
  }

  tflite::SubGraphT& Graph() { return *model_.subgraphs[0]; }

  tflite::TensorT& AddTensor(tflite::TensorType type,
                             const std::vector<uint8_t>& data = {},
                             const std::vector<float>& scales = {0.5f},
                             const std::vector<int64_t>& zero_points = {0}) {
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "tensor_" + std::to_string(Graph().tensors.size());
    tensor->type = type;
    tensor->shape = {2};
    tensor->has_rank = true;
    if (!scales.empty()) {
      tensor->quantization =
          std::make_unique<tflite::QuantizationParametersT>();
      tensor->quantization->scale = scales;
      tensor->quantization->zero_point = zero_points;
    }
    if (!data.empty()) {
      auto buffer = std::make_unique<tflite::BufferT>();
      buffer->data = data;
      tensor->buffer = model_.buffers.size();
      model_.buffers.push_back(std::move(buffer));
    }
    Graph().tensors.push_back(std::move(tensor));
    return *Graph().tensors.back();
  }

  tflite::OperatorT& AddOp(tflite::BuiltinOperator code, int input,
                           int output) {
    auto opcode = std::make_unique<tflite::OperatorCodeT>();
    opcode->builtin_code = code;
    opcode->version = 1;
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = model_.operator_codes.size();
    model_.operator_codes.push_back(std::move(opcode));
    op->inputs = {input};
    op->outputs = {output};
    Graph().operators.push_back(std::move(op));
    return *Graph().operators.back();
  }

  std::string ModelBytes() {
    return std::string(internal::SerializeFlatbuffer(model_).StrView());
  }

  tflite::ModelT model_;
};

TEST_F(ConvertQuantToFloatTest,
       DequantizesIntegerTypesAndKeepsUnquantizedTensors) {
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({-4, 6}));
  AddTensor(tflite::TensorType_UINT8, Bytes<uint8_t>({124, 134}), {0.5f},
            {128});
  AddTensor(tflite::TensorType_INT16, Bytes<int16_t>({-4, 6}));
  AddTensor(tflite::TensorType_UINT16, Bytes<uint16_t>({32764, 32774}), {0.5f},
            {32768});
  AddTensor(tflite::TensorType_INT32, Bytes<int32_t>({-4, 6}));
  AddTensor(tflite::TensorType_UINT32,
            Bytes<uint32_t>({2147483644, 2147483654}), {0.5f}, {2147483648});
  AddTensor(tflite::TensorType_INT8);
  AddTensor(tflite::TensorType_INT32, Bytes<int32_t>({1, 2}), {});
  AddTensor(tflite::TensorType_FLOAT16, Bytes<uint16_t>({0x3c00, 0x4000}), {});
  Graph().inputs = {6};
  Graph().outputs = {6, 7};
  auto result = ConvertQuantToFloat(model_);
  ASSERT_TRUE(result) << result.Error().Message();
  EXPECT_EQ(result->tensors_dequantized, 7);
  EXPECT_EQ(result->constants_dequantized, 6);
  for (size_t i = 0; i < 7; ++i) {
    const auto& tensor = *Graph().tensors[i];
    EXPECT_EQ(tensor.type, tflite::TensorType_FLOAT32);
    EXPECT_FALSE(tensor.quantization);
    if (i < 6) {
      EXPECT_EQ(model_.buffers[tensor.buffer]->data, Bytes<float>({-2, 3}));
    }
  }
  EXPECT_EQ(Graph().tensors[7]->type, tflite::TensorType_INT32);
  EXPECT_EQ(model_.buffers[Graph().tensors[7]->buffer]->data,
            Bytes<int32_t>({1, 2}));
  EXPECT_EQ(Graph().tensors[8]->type, tflite::TensorType_FLOAT16);
  EXPECT_EQ(Graph().inputs, std::vector<int32_t>({6}));
  EXPECT_EQ(Graph().outputs, std::vector<int32_t>({6, 7}));
}

TEST_F(ConvertQuantToFloatTest, PerChannelStrideAndImplicitZeroPoints) {
  auto& tensor = AddTensor(tflite::TensorType_INT8,
                           Bytes<int8_t>({1, 2, 3, 4, -1, -2, -3, -4}),
                           {0.5f, 2.0f}, {1, -1});
  tensor.shape = {2, 2, 2};
  tensor.quantization->quantized_dimension = 1;
  auto original = model_;
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_EQ(model_.buffers[tensor.buffer]->data,
            Bytes<float>({0, 0.5f, 8, 10, -1, -1.5f, -4, -6}));
  original.subgraphs[0]->tensors[0]->quantization->zero_point.clear();
  ASSERT_TRUE(ConvertQuantToFloat(original));
  EXPECT_EQ(original.buffers[original.subgraphs[0]->tensors[0]->buffer]->data,
            Bytes<float>({0.5f, 1, 6, 8, -0.5f, -1, -6, -8}));
}

TEST_F(ConvertQuantToFloatTest,
       PackedConstantsIncludeOddLengthsAndSignedExtremes) {
  auto& int4 = AddTensor(tflite::TensorType_INT4, {0x78, 0x0f});
  int4.shape = {3};
  auto& int2 = AddTensor(tflite::TensorType_INT2, {0x4e, 0x02});
  int2.shape = {5};
  auto& uint4 = AddTensor(tflite::TensorType_UINT4, {0xf0, 0x08}, {1}, {8});
  uint4.shape = {3};
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_EQ(model_.buffers[int4.buffer]->data, Bytes<float>({-4, 3.5f, -0.5f}));
  EXPECT_EQ(model_.buffers[int2.buffer]->data,
            Bytes<float>({-1, -0.5f, 0, 0.5f, -1}));
  EXPECT_EQ(model_.buffers[uint4.buffer]->data, Bytes<float>({-8, 7, 0}));
}

TEST_F(ConvertQuantToFloatTest,
       Int32SubtractionDoesNotOverflowOrLoseCancellation) {
  auto& extreme =
      AddTensor(tflite::TensorType_INT32,
                Bytes<int32_t>({std::numeric_limits<int32_t>::max(),
                                std::numeric_limits<int32_t>::min()}),
                {1}, {-1});
  auto& cancellation =
      AddTensor(tflite::TensorType_INT32,
                Bytes<int32_t>({std::numeric_limits<int32_t>::max(),
                                std::numeric_limits<int32_t>::max() - 1}),
                {1}, {std::numeric_limits<int32_t>::max() - 1});
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_EQ(model_.buffers[extreme.buffer]->data,
            Bytes<float>({2147483648.0f, -2147483647.0f}));
  EXPECT_EQ(model_.buffers[cancellation.buffer]->data, Bytes<float>({1, 0}));
}

TEST_F(ConvertQuantToFloatTest,
       QdqBecomeCastsAndExistingCastOptionsAreUpdated) {
  AddTensor(tflite::TensorType_FLOAT32, {}, {});
  AddTensor(tflite::TensorType_INT8);
  AddTensor(tflite::TensorType_FLOAT32, {}, {});
  AddTensor(tflite::TensorType_INT32, {}, {});
  auto& quantize = AddOp(tflite::BuiltinOperator_QUANTIZE, 0, 1);
  auto& dequantize = AddOp(tflite::BuiltinOperator_DEQUANTIZE, 1, 2);
  auto& cast = AddOp(tflite::BuiltinOperator_CAST, 1, 3);
  tflite::CastOptionsT cast_options;
  cast_options.in_data_type = tflite::TensorType_INT8;
  cast_options.out_data_type = tflite::TensorType_INT32;
  cast.builtin_options.Set(cast_options);
  auto result = ConvertQuantToFloat(model_);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->qdq_ops_replaced, 2);
  EXPECT_EQ(model_.operator_codes.size(), 3);
  EXPECT_EQ(quantize.opcode_index, 2);
  EXPECT_EQ(dequantize.opcode_index, 2);
  EXPECT_EQ(cast.builtin_options.AsCastOptions()->in_data_type,
            tflite::TensorType_FLOAT32);
  EXPECT_EQ(cast.builtin_options.AsCastOptions()->out_data_type,
            tflite::TensorType_INT32);
  EXPECT_EQ(quantize.inputs, std::vector<int32_t>({0}));
  EXPECT_EQ(quantize.outputs, std::vector<int32_t>({1}));
  const auto before = ModelBytes();
  auto repeated = ConvertQuantToFloat(model_);
  ASSERT_TRUE(repeated);
  EXPECT_EQ(repeated->tensors_dequantized, 0);
  EXPECT_EQ(repeated->qdq_ops_replaced, 0);
  EXPECT_EQ(ModelBytes(), before);
}

TEST_F(ConvertQuantToFloatTest, ClearsOnlyUnreferencedReplacedBuffers) {
  auto& orphaned = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({-4, 6}));
  auto& shared = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, 4}));
  auto& by_metadata = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, 6}));
  const uint32_t orphaned_buffer = orphaned.buffer;
  const uint32_t shared_buffer = shared.buffer;
  const uint32_t metadata_buffer = by_metadata.buffer;
  AddTensor(tflite::TensorType_INT8, {}, {}).buffer = shared_buffer;
  model_.metadata.push_back(std::make_unique<tflite::MetadataT>());
  model_.metadata[0]->buffer = metadata_buffer;
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_TRUE(model_.buffers[orphaned_buffer]->data.empty());
  EXPECT_EQ(model_.buffers[shared_buffer]->data, Bytes<int8_t>({2, 4}));
  EXPECT_EQ(model_.buffers[metadata_buffer]->data, Bytes<int8_t>({2, 6}));
}

TEST_F(ConvertQuantToFloatTest, UnsupportedEncodingsLeaveModelIntact) {
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  const auto original = model_;
  for (int error = 0; error < 6; ++error) {
    model_ = original;
    auto& tensor = *Graph().tensors[1];
    auto& q = *tensor.quantization;
    switch (error) {
      case 0:
        q.zero_point = {0, 0};
        break;
      case 1:
        q.scale = {1, 2};
        q.zero_point.clear();
        q.quantized_dimension = 1;
        break;
      case 2:
        tensor.type = tflite::TensorType_INT64;
        break;
      case 3:
        tensor.sparsity = std::make_unique<tflite::SparsityParametersT>();
        break;
      case 4:
        model_.buffers[tensor.buffer]->data = {1};
        break;
      case 5:
        q.details.Set(tflite::BlockwiseQuantizationT());
        break;
    }
    const auto before = ModelBytes();
    EXPECT_FALSE(ConvertQuantToFloat(model_)) << error;
    EXPECT_EQ(ModelBytes(), before) << error;
  }
}

TEST_F(ConvertQuantToFloatTest, FileConversionMaterializesAppendedBuffers) {
  auto& tensor = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  auto& buffer = *model_.buffers[tensor.buffer];
  const auto data = buffer.data;
  buffer.data.clear();
  buffer.offset = 4096;
  buffer.size = data.size();
  const auto input = std::filesystem::path(testing::TempDir()) / "in.tflite";
  const auto output = std::filesystem::path(testing::TempDir()) / "out.tflite";
  auto bytes = ModelBytes();
  bytes.resize(buffer.offset);
  bytes.append(reinterpret_cast<const char*>(data.data()), data.size());
  std::ofstream(input, std::ios::binary).write(bytes.data(), bytes.size());

  auto result = ConvertQuantToFloatFile(input.string(), output.string());
  ASSERT_TRUE(result) << result.Error().Message();
  auto loaded = internal::FlatbufferWrapper::CreateFromTflFile(output.string());
  ASSERT_TRUE(loaded);
  const auto converted = (*loaded)->Unpack();
  const auto& converted_tensor = *converted->subgraphs[0]->tensors[0];
  EXPECT_EQ(converted_tensor.type, tflite::TensorType_FLOAT32);
  EXPECT_EQ(converted->buffers[converted_tensor.buffer]->data,
            Bytes<float>({1, -2}));
  EXPECT_EQ(converted->buffers[tensor.buffer]->offset, 0);
  EXPECT_FALSE(ConvertQuantToFloatFile("missing.tflite", output.string()));
}

}  // namespace
}  // namespace litert::tools
