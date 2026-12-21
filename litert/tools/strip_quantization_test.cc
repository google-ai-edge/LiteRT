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

#include "litert/tools/strip_quantization.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/model/model_serialize.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/matchers.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tools {
namespace {

using ::litert::internal::AttachInput;
using ::litert::internal::AttachOutput;
using ::litert::internal::GetTflOpCodeInd;
using ::litert::internal::GetTflOpCodes;
using ::litert::internal::GetTflOptions;
using ::litert::internal::LoadModelFromBuffer;
using ::litert::internal::SerializeModel;
using ::litert::internal::SetTflOpCodes;
using ::litert::internal::SetTflOptions;
using ::litert::internal::SetTflOptions2;
using ::litert::internal::TflOpCode;
using ::litert::internal::TflOpCodePtr;
using ::litert::internal::TflOptions;
using ::litert::internal::TflOptions2;
using ::litert::internal::VerifyFlatbuffer;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

std::vector<float> FloatData(const LiteRtTensorT& tensor) {
  const auto buffer = tensor.Weights().Buffer();
  std::vector<float> values(buffer.Size() / sizeof(float));
  std::memcpy(values.data(), buffer.Data(), values.size() * sizeof(float));
  return values;
}

std::vector<uint8_t> RawData(const LiteRtTensorT& tensor) {
  const auto buffer = tensor.Weights().Buffer();
  return std::vector<uint8_t>(buffer.Data(), buffer.Data() + buffer.Size());
}

LiteRtElementType ElementType(const LiteRtTensorT& tensor) {
  return tensor.Type().second.ranked_tensor_type.element_type;
}

class StripQuantizationTest : public ::testing::Test {
 protected:
  LiteRtTensorT& AddTensor(LiteRtElementType element_type,
                           std::vector<int32_t> dims,
                           const std::vector<uint8_t>& data = {}) {
    auto& tensor = subgraph_.EmplaceTensor();
    tensor.SetName("tensor_" + std::to_string(subgraph_.Tensors().size() - 1));
    tensor.SetType(MakeRankedTensorType(element_type, dims));
    if (!data.empty()) {
      SetWeightsFromOwnedBuffer(
          tensor.Weights(), OwningBufferRef<uint8_t>(data.data(), data.size()));
    }
    return tensor;
  }

  LiteRtTensorT& AddQuantizedTensor(LiteRtElementType element_type,
                                    std::vector<int32_t> dims,
                                    const std::vector<uint8_t>& data = {},
                                    float scale = 0.5f,
                                    int64_t zero_point = 0) {
    auto& tensor = AddTensor(element_type, std::move(dims), data);
    tensor.SetQarams(MakePerTensorQuantization(scale, zero_point));
    return tensor;
  }

  LiteRtOpT& AddOp(LiteRtOpCode op_code, std::vector<LiteRtTensor> inputs,
                   std::vector<LiteRtTensor> outputs) {
    auto& op = subgraph_.EmplaceOp();
    op.SetOpCode(op_code);
    for (auto* input : inputs) {
      AttachInput(input, op);
    }
    for (auto* output : outputs) {
      AttachOutput(output, op);
    }
    return op;
  }

  LiteRtModelT model_;
  LiteRtSubgraphT& subgraph_ = model_.EmplaceSubgraph();
};

TEST_F(StripQuantizationTest, DequantizesConstantsOfAllByteStorageTypes) {
  auto& i8 =
      AddQuantizedTensor(kLiteRtElementTypeInt8, {2}, Bytes<int8_t>({-4, 6}));
  auto& u8 = AddQuantizedTensor(kLiteRtElementTypeUInt8, {2},
                                Bytes<uint8_t>({124, 134}), 0.5f, 128);
  auto& i16 =
      AddQuantizedTensor(kLiteRtElementTypeInt16, {2}, Bytes<int16_t>({-4, 6}));
  auto& u16 = AddQuantizedTensor(kLiteRtElementTypeUInt16, {2},
                                 Bytes<uint16_t>({32764, 32774}), 0.5f, 32768);
  auto& i32 =
      AddQuantizedTensor(kLiteRtElementTypeInt32, {2}, Bytes<int32_t>({-4, 6}));
  auto& u32 = AddQuantizedTensor(kLiteRtElementTypeUInt32, {2},
                                 Bytes<uint32_t>({2147483644u, 2147483654u}),
                                 0.5f, 2147483648);
  auto& i64 =
      AddQuantizedTensor(kLiteRtElementTypeInt64, {2}, Bytes<int64_t>({-4, 6}));
  auto& activation = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& plain_int =
      AddTensor(kLiteRtElementTypeInt32, {2}, Bytes<int32_t>({1, 2}));
  auto& fp16 =
      AddTensor(kLiteRtElementTypeFloat16, {2}, Bytes<uint16_t>({0x3c00, 0}));

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.tensors_dequantized, 8);
  EXPECT_EQ(stats.constants_dequantized, 7);
  EXPECT_TRUE(stats.ModelModified());

  for (auto* tensor : {&i8, &u8, &i16, &u16, &i32, &u32, &i64}) {
    EXPECT_EQ(ElementType(*tensor), kLiteRtElementTypeFloat32);
    EXPECT_EQ(tensor->Qparams().first, kLiteRtQuantizationNone);
    EXPECT_THAT(FloatData(*tensor), ElementsAre(-2.0f, 3.0f));
  }
  EXPECT_EQ(ElementType(activation), kLiteRtElementTypeFloat32);
  EXPECT_EQ(activation.Qparams().first, kLiteRtQuantizationNone);
  EXPECT_THAT(RawData(activation), IsEmpty());

  EXPECT_EQ(ElementType(plain_int), kLiteRtElementTypeInt32);
  EXPECT_EQ(RawData(plain_int), Bytes<int32_t>({1, 2}));
  EXPECT_EQ(ElementType(fp16), kLiteRtElementTypeFloat16);
}

TEST_F(StripQuantizationTest, PerChannelStridesOverQuantizedDimension) {
  auto& tensor = AddTensor(kLiteRtElementTypeInt8, {2, 2, 2},
                           Bytes<int8_t>({1, 2, 3, 4, -1, -2, -3, -4}));
  const float scales[] = {0.5f, 2.0f};
  const int64_t zero_points[] = {1, -1};
  tensor.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                              /*quantized_dim=*/1, tensor));

  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_THAT(FloatData(tensor),
              ElementsAre(0.0f, 0.5f, 8.0f, 10.0f, -1.0f, -1.5f, -4.0f, -6.0f));
}

TEST_F(StripQuantizationTest, PerChannelWithoutZeroPointsIsSymmetric) {
  auto& tensor =
      AddTensor(kLiteRtElementTypeInt8, {2, 2}, Bytes<int8_t>({1, 2, 3, 4}));
  const float scales[] = {0.5f, 2.0f};
  const int64_t zero_points[] = {7, 7};
  tensor.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                              /*quantized_dim=*/0, tensor));
  tensor.Qparams().second.per_channel.zero_points = nullptr;

  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_THAT(FloatData(tensor), ElementsAre(0.5f, 1.0f, 6.0f, 8.0f));
}

TEST_F(StripQuantizationTest, UnpacksSubByteStorage) {
  auto& int4 = AddQuantizedTensor(kLiteRtElementTypeInt4, {3}, {0x78, 0x0f});
  auto& int2 = AddQuantizedTensor(kLiteRtElementTypeInt2, {5}, {0x4e, 0x02});
  auto& uint4 = AddQuantizedTensor(kLiteRtElementTypeUInt4, {3}, {0xf0, 0x08},
                                   /*scale=*/1.0f, /*zero_point=*/8);

  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_THAT(FloatData(int4), ElementsAre(-4.0f, 3.5f, -0.5f));
  EXPECT_THAT(FloatData(int2), ElementsAre(-1.0f, -0.5f, 0.0f, 0.5f, -1.0f));
  EXPECT_THAT(FloatData(uint4), ElementsAre(-8.0f, 7.0f, 0.0f));
}

TEST_F(StripQuantizationTest, Int32DoesNotOverflowOrLosePrecision) {
  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
  auto& extreme = AddQuantizedTensor(kLiteRtElementTypeInt32, {2},
                                     Bytes<int32_t>({kMax, kMin}),
                                     /*scale=*/1.0f, /*zero_point=*/-1);
  auto& cancellation = AddQuantizedTensor(
      kLiteRtElementTypeInt32, {2}, Bytes<int32_t>({kMax, kMax - 1}),
      /*scale=*/1.0f, /*zero_point=*/kMax - 1);

  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_THAT(FloatData(extreme), ElementsAre(2147483648.0f, -2147483647.0f));
  EXPECT_THAT(FloatData(cancellation), ElementsAre(1.0f, 0.0f));
}

TEST_F(StripQuantizationTest, ConstantsSharingABufferShareTheFloatBuffer) {
  auto& a =
      AddQuantizedTensor(kLiteRtElementTypeInt8, {2}, Bytes<int8_t>({2, 4}));
  auto& b = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  b.Weights().SetBufferId(a.Weights().GetBufferId());
  auto& c = AddQuantizedTensor(kLiteRtElementTypeInt8, {2}, {},
                               /*scale=*/2.0f);
  c.Weights().SetBufferId(a.Weights().GetBufferId());

  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_EQ(a.Weights().GetBufferId(), b.Weights().GetBufferId());
  EXPECT_NE(a.Weights().GetBufferId(), c.Weights().GetBufferId());
  EXPECT_THAT(FloatData(b), ElementsAre(1.0f, 2.0f));
  EXPECT_THAT(FloatData(c), ElementsAre(4.0f, 8.0f));
}

TEST_F(StripQuantizationTest, PerChannelConstantsSharingABuffer) {
  auto& a =
      AddTensor(kLiteRtElementTypeInt8, {2, 2}, Bytes<int8_t>({2, 4, 6, 8}));
  const float scales[] = {0.5f, 1.0f};
  const int64_t zps[] = {0, 2};
  a.SetQarams(MakePerChannelQuantization(scales, zps, /*quantized_dim=*/0, a));

  auto& same = AddTensor(kLiteRtElementTypeInt8, {2, 2});
  same.Weights().SetBufferId(a.Weights().GetBufferId());
  same.SetQarams(
      MakePerChannelQuantization(scales, zps, /*quantized_dim=*/0, same));

  auto& diff_zp = AddTensor(kLiteRtElementTypeInt8, {2, 2});
  diff_zp.Weights().SetBufferId(a.Weights().GetBufferId());
  const int64_t other_zps[] = {1, 2};
  diff_zp.SetQarams(MakePerChannelQuantization(scales, other_zps,
                                               /*quantized_dim=*/0, diff_zp));

  auto& sym = AddTensor(kLiteRtElementTypeInt8, {2, 2});
  sym.Weights().SetBufferId(a.Weights().GetBufferId());
  sym.SetQarams(
      MakePerChannelQuantization(scales, zps, /*quantized_dim=*/0, sym));
  sym.Qparams().second.per_channel.zero_points = nullptr;

  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_EQ(a.Weights().GetBufferId(), same.Weights().GetBufferId());
  EXPECT_NE(a.Weights().GetBufferId(), diff_zp.Weights().GetBufferId());
  EXPECT_NE(a.Weights().GetBufferId(), sym.Weights().GetBufferId());
  EXPECT_THAT(FloatData(same), ElementsAre(1.0f, 2.0f, 4.0f, 6.0f));
  EXPECT_THAT(FloatData(diff_zp), ElementsAre(0.5f, 1.5f, 4.0f, 6.0f));
  EXPECT_THAT(FloatData(sym), ElementsAre(1.0f, 2.0f, 6.0f, 8.0f));
}

TEST_F(StripQuantizationTest, RetypesUnrankedQuantizedTensor) {
  auto& unranked = subgraph_.EmplaceTensor();
  unranked.SetName("unranked");
  unranked.Type().first = kLiteRtUnrankedTensorType;
  unranked.Type().second.unranked_tensor_type.element_type =
      kLiteRtElementTypeInt8;
  unranked.SetQarams(MakePerTensorQuantization(0.5f, 0));

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.tensors_dequantized, 1);
  ASSERT_EQ(unranked.Type().first, kLiteRtUnrankedTensorType);
  EXPECT_EQ(unranked.Type().second.unranked_tensor_type.element_type,
            kLiteRtElementTypeFloat32);
  EXPECT_EQ(unranked.Qparams().first, kLiteRtQuantizationNone);
}

TEST_F(StripQuantizationTest, RemovesQdqAroundQuantizedComputation) {
  // x (f32) -> QUANTIZE -> q (i8) -> ADD -> sum (i8) -> DEQUANTIZE -> y (f32)
  auto& x = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& q = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& sum = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& y = AddTensor(kLiteRtElementTypeFloat32, {2});
  y.SetName("y");
  AddOp(kLiteRtOpCodeTflQuantize, {&x}, {&q});
  auto& add = AddOp(kLiteRtOpCodeTflAdd, {&q, &q}, {&sum});
  AddOp(kLiteRtOpCodeTflDequantize, {&sum}, {&y});
  subgraph_.Inputs() = {&x};
  subgraph_.Outputs() = {&y};
  auto& signature = model_.EmplaceSignature(
      &subgraph_, std::vector<std::string>{"x"}, std::vector<LiteRtTensor>{&x},
      std::vector<std::string>{"out"}, std::vector<LiteRtTensor>{&y},
      "serving_default");

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.qdq_ops_removed, 2);
  EXPECT_EQ(stats.qdq_ops_replaced_with_cast, 0);

  ASSERT_EQ(subgraph_.Ops().size(), 1);
  EXPECT_EQ(subgraph_.Ops()[0], &add);
  EXPECT_THAT(add.Inputs(), ElementsAre(&x, &x));
  EXPECT_THAT(add.Outputs(), ElementsAre(&sum));
  EXPECT_EQ(x.NumUses(), 2);
  EXPECT_EQ(ElementType(sum), kLiteRtElementTypeFloat32);

  // `sum` replaces the removed output `y`, taking its name.
  EXPECT_THAT(subgraph_.Inputs(), ElementsAre(&x));
  EXPECT_THAT(subgraph_.Outputs(), ElementsAre(&sum));
  EXPECT_EQ(sum.Name(), "y");
  EXPECT_EQ(signature.GetOutputTensor(0), &sum);
  LITERT_ASSERT_OK_AND_ASSIGN(auto by_name, signature.FindOutputTensor("out"));
  EXPECT_EQ(by_name, &sum);
  EXPECT_EQ(subgraph_.Tensors().size(), 2);
}

TEST_F(StripQuantizationTest, RetypesQuantizedSubgraphIo) {
  auto& in = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& out = AddQuantizedTensor(kLiteRtElementTypeUInt8, {2}, {},
                                 /*scale=*/0.25f, /*zero_point=*/128);
  AddOp(kLiteRtOpCodeTflLogistic, {&in}, {&out});
  subgraph_.Inputs() = {&in};
  subgraph_.Outputs() = {&out};

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.io_tensors_dequantized, 2);
  EXPECT_EQ(ElementType(in), kLiteRtElementTypeFloat32);
  EXPECT_EQ(ElementType(out), kLiteRtElementTypeFloat32);
  EXPECT_THAT(subgraph_.Inputs(), ElementsAre(&in));
  EXPECT_THAT(subgraph_.Outputs(), ElementsAre(&out));
}

TEST_F(StripQuantizationTest, QuantizedInputPassedToOutputBecomesCast) {
  auto& x = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& y = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& quantize = AddOp(kLiteRtOpCodeTflQuantize, {&x}, {&y});
  subgraph_.Inputs() = {&x};
  subgraph_.Outputs() = {&y};

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.qdq_ops_removed, 0);
  EXPECT_EQ(stats.qdq_ops_replaced_with_cast, 1);
  ASSERT_EQ(subgraph_.Ops().size(), 1);
  EXPECT_EQ(quantize.OpCode(), kLiteRtOpCodeTflCast);
  const auto* cast_options = GetTflOptions(quantize).AsCastOptions();
  ASSERT_NE(cast_options, nullptr);
  EXPECT_EQ(cast_options->in_data_type, tflite::TensorType_FLOAT32);
  EXPECT_EQ(cast_options->out_data_type, tflite::TensorType_FLOAT32);

  const auto& op_codes = GetTflOpCodes(model_);
  ASSERT_EQ(op_codes.size(), 1);
  EXPECT_EQ(op_codes[GetTflOpCodeInd(quantize)]->builtin_code,
            tflite::BuiltinOperator_CAST);
}

TEST_F(StripQuantizationTest, ReusesExistingCastOpCode) {
  std::vector<TflOpCodePtr> op_codes;
  auto add_code = std::make_unique<TflOpCode>();
  add_code->builtin_code = tflite::BuiltinOperator_ADD;
  add_code->version = 1;
  op_codes.push_back(std::move(add_code));
  auto cast_code = std::make_unique<TflOpCode>();
  cast_code->builtin_code = tflite::BuiltinOperator_CAST;
  cast_code->version = 1;
  op_codes.push_back(std::move(cast_code));
  SetTflOpCodes(model_, std::move(op_codes));

  auto& x = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& y = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& quantize = AddOp(kLiteRtOpCodeTflQuantize, {&x}, {&y});
  subgraph_.Inputs() = {&x};
  subgraph_.Outputs() = {&y};

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.qdq_ops_replaced_with_cast, 1);
  EXPECT_EQ(GetTflOpCodes(model_).size(), 2);
  EXPECT_EQ(GetTflOpCodeInd(quantize), 1);
}

TEST_F(StripQuantizationTest, RemovesQuantizeFollowedByDequantize) {
  // a -> ABS -> b (f32) -> QUANTIZE -> q (i8) -> DEQUANTIZE -> d (f32) -> ABS
  auto& a = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& b = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& q = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& d = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& out = AddTensor(kLiteRtElementTypeFloat32, {2});
  AddOp(kLiteRtOpCodeTflAbs, {&a}, {&b});
  AddOp(kLiteRtOpCodeTflQuantize, {&b}, {&q});
  AddOp(kLiteRtOpCodeTflDequantize, {&q}, {&d});
  auto& consumer = AddOp(kLiteRtOpCodeTflAbs, {&d}, {&out});
  subgraph_.Inputs() = {&a};
  subgraph_.Outputs() = {&out};

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.qdq_ops_removed, 2);
  ASSERT_EQ(subgraph_.Ops().size(), 2);
  EXPECT_THAT(consumer.Inputs(), ElementsAre(&b));
  EXPECT_EQ(subgraph_.Tensors().size(), 3);
}

TEST_F(StripQuantizationTest, MalformedQdqEdgesBecomeCasts) {
  // A QUANTIZE reading its own output.
  auto& looped = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& self_loop = AddOp(kLiteRtOpCodeTflQuantize, {&looped}, {&looped});
  // A QUANTIZE defining a subgraph input.
  auto& x = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& input = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& defines_input = AddOp(kLiteRtOpCodeTflQuantize, {&x}, {&input});
  subgraph_.Inputs() = {&input};

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.qdq_ops_removed, 0);
  EXPECT_EQ(stats.qdq_ops_replaced_with_cast, 2);
  EXPECT_EQ(self_loop.OpCode(), kLiteRtOpCodeTflCast);
  EXPECT_EQ(defines_input.OpCode(), kLiteRtOpCodeTflCast);
  EXPECT_THAT(subgraph_.Inputs(), ElementsAre(&input));
}

TEST_F(StripQuantizationTest, KeepsDequantizeOfFloat16) {
  auto& weights =
      AddTensor(kLiteRtElementTypeFloat16, {2}, Bytes<uint16_t>({0x3c00, 0}));
  auto& f32 = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& dequantize = AddOp(kLiteRtOpCodeTflDequantize, {&weights}, {&f32});
  auto& q = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& sum = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  AddOp(kLiteRtOpCodeTflAdd, {&q, &q}, {&sum});

  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_EQ(subgraph_.Ops().size(), 2);
  EXPECT_EQ(dequantize.OpCode(), kLiteRtOpCodeTflDequantize);
  EXPECT_EQ(ElementType(weights), kLiteRtElementTypeFloat16);
}

TEST_F(StripQuantizationTest, CastOfQuantizedTensorIsUnsupported) {
  auto& q = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& i32 = AddTensor(kLiteRtElementTypeInt32, {2});
  AddOp(kLiteRtOpCodeTflCast, {&q}, {&i32});

  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(q), kLiteRtElementTypeInt8);
}

TEST_F(StripQuantizationTest, ChecksQuantizationAcrossControlFlow) {
  // main: WHILE(a) -> b, cond: (c) -> bool, body: (d) -> e.
  auto& a = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& b = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& loop = AddOp(kLiteRtOpCodeTflWhile, {&a}, {&b});
  tflite::WhileOptionsT while_options;
  while_options.cond_subgraph_index = 1;
  while_options.body_subgraph_index = 2;
  TflOptions options;
  options.Set(while_options);
  SetTflOptions(loop, std::move(options));

  auto& cond = model_.EmplaceSubgraph();
  auto& c = cond.EmplaceTensor();
  c.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  c.SetQarams(MakePerTensorQuantization(0.5f, 0));
  auto& keep_going = cond.EmplaceTensor();
  keep_going.SetType(MakeRankedTensorType(kLiteRtElementTypeBool, {}));
  cond.Inputs() = {&c};
  cond.Outputs() = {&keep_going};

  auto& body = model_.EmplaceSubgraph();
  auto& d = body.EmplaceTensor();
  d.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  auto& e = body.EmplaceTensor();
  e.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  body.Inputs() = {&d};
  body.Outputs() = {&e};

  // The body tensors are not quantized while the loop operands are.
  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(a), kLiteRtElementTypeInt8);

  for (auto* tensor : {&d, &e}) {
    tensor->SetQarams(MakePerTensorQuantization(0.5f, 0));
  }
  LITERT_ASSERT_OK(StripQuantization(model_));
  for (auto* tensor : {&a, &b, &c, &d, &e}) {
    EXPECT_EQ(ElementType(*tensor), kLiteRtElementTypeFloat32);
  }
  EXPECT_EQ(ElementType(keep_going), kLiteRtElementTypeBool);
}

TEST_F(StripQuantizationTest, ChecksQuantizationAcrossShloWhile) {
  auto& a = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& b = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& loop = AddOp(kLiteRtOpCodeShloWhile, {&a}, {&b});
  tflite::StablehloWhileOptionsT while_options;
  while_options.cond_subgraph_index = 1;
  while_options.body_subgraph_index = 2;
  TflOptions2 options;
  options.Set(while_options);
  SetTflOptions2(loop, std::move(options));

  auto& cond = model_.EmplaceSubgraph();
  auto& c = cond.EmplaceTensor();
  c.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  c.SetQarams(MakePerTensorQuantization(0.5f, 0));
  auto& keep_going = cond.EmplaceTensor();
  keep_going.SetType(MakeRankedTensorType(kLiteRtElementTypeBool, {}));
  cond.Inputs() = {&c};
  cond.Outputs() = {&keep_going};

  auto& body = model_.EmplaceSubgraph();
  auto& d = body.EmplaceTensor();
  d.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  d.SetQarams(MakePerTensorQuantization(0.5f, 0));
  auto& e = body.EmplaceTensor();
  e.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  e.SetQarams(MakePerTensorQuantization(0.5f, 0));
  body.Inputs() = {&d};
  body.Outputs() = {&e};

  LITERT_ASSERT_OK(StripQuantization(model_));
  for (auto* tensor : {&a, &b, &c, &d, &e}) {
    EXPECT_EQ(ElementType(*tensor), kLiteRtElementTypeFloat32);
  }
  EXPECT_EQ(ElementType(keep_going), kLiteRtElementTypeBool);
}

TEST_F(StripQuantizationTest, ChecksQuantizationAcrossShloCase) {
  auto& index = AddTensor(kLiteRtElementTypeInt32, {});
  auto& arg = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& out = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& case_op = AddOp(kLiteRtOpCodeShloCase, {&index, &arg}, {&out});
  tflite::StablehloCaseOptionsT case_options;
  case_options.branch_subgraph_indices = {1};
  TflOptions2 options;
  options.Set(case_options);
  SetTflOptions2(case_op, std::move(options));

  auto& branch = model_.EmplaceSubgraph();
  auto& b_in = branch.EmplaceTensor();
  b_in.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  auto& b_out = branch.EmplaceTensor();
  b_out.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {2}));
  b_out.SetQarams(MakePerTensorQuantization(0.5f, 0));
  branch.Inputs() = {&b_in};
  branch.Outputs() = {&b_out};

  // Branch input is unquantized while `arg` is quantized.
  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(arg), kLiteRtElementTypeInt8);

  b_in.SetQarams(MakePerTensorQuantization(0.5f, 0));
  LITERT_ASSERT_OK(StripQuantization(model_));
  EXPECT_EQ(ElementType(index), kLiteRtElementTypeInt32);
  for (auto* tensor : {&arg, &out, &b_in, &b_out}) {
    EXPECT_EQ(ElementType(*tensor), kLiteRtElementTypeFloat32);
  }
}

TEST_F(StripQuantizationTest, ChecksQuantizationAcrossShloSort) {
  auto& keys = AddQuantizedTensor(kLiteRtElementTypeInt8, {4});
  auto& sorted = AddQuantizedTensor(kLiteRtElementTypeInt8, {4});
  auto& sort_op = AddOp(kLiteRtOpCodeShloSort, {&keys}, {&sorted});
  tflite::StablehloSortOptionsT sort_options;
  sort_options.comparator_subgraph_index = 1;
  TflOptions2 options;
  options.Set(sort_options);
  SetTflOptions2(sort_op, std::move(options));

  auto& comp = model_.EmplaceSubgraph();
  auto& lhs = comp.EmplaceTensor();
  lhs.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {}));
  lhs.SetQarams(MakePerTensorQuantization(0.5f, 0));
  auto& rhs = comp.EmplaceTensor();
  rhs.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {}));
  auto& less = comp.EmplaceTensor();
  less.SetType(MakeRankedTensorType(kLiteRtElementTypeBool, {}));
  comp.Inputs() = {&lhs, &rhs};
  comp.Outputs() = {&less};

  // `rhs` is unquantized while `keys` is quantized.
  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(keys), kLiteRtElementTypeInt8);

  rhs.SetQarams(MakePerTensorQuantization(0.5f, 0));
  LITERT_ASSERT_OK(StripQuantization(model_));
  for (auto* tensor : {&keys, &sorted, &lhs, &rhs}) {
    EXPECT_EQ(ElementType(*tensor), kLiteRtElementTypeFloat32);
  }
  EXPECT_EQ(ElementType(less), kLiteRtElementTypeBool);
}

TEST_F(StripQuantizationTest, OversizedConstantIsRejected) {
  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  auto& tensor =
      AddQuantizedTensor(kLiteRtElementTypeInt8, {kMax, kMax, kMax, kMax}, {1});
  auto& scalar = AddQuantizedTensor(kLiteRtElementTypeInt32, {}, {1});

  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ElementType(tensor), kLiteRtElementTypeInt8);

  tensor.SetQarams(MakeEmptyQuantization());
  result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ElementType(scalar), kLiteRtElementTypeInt32);
}

TEST_F(StripQuantizationTest, AliasedConstantsCannotGrowWithoutBound) {
  auto& a = AddQuantizedTensor(kLiteRtElementTypeInt2, {4}, {0x1b},
                               /*scale=*/1.0f);
  auto& b = AddQuantizedTensor(kLiteRtElementTypeInt2, {4}, {},
                               /*scale=*/2.0f);
  b.Weights().SetBufferId(a.Weights().GetBufferId());

  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(a), kLiteRtElementTypeInt2);
}

TEST_F(StripQuantizationTest, OutputOfSeveralOpsIsNotRemoved) {
  // A malformed model where `t` is the output of both ABS and DEQUANTIZE.
  auto& x = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& t = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& abs = AddOp(kLiteRtOpCodeTflAbs, {&x}, {&t});
  auto& q = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& dequantize = AddOp(kLiteRtOpCodeTflDequantize, {&q}, {});
  dequantize.Outputs().push_back(&t);
  t.SetDefiningOp(dequantize, 0);

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_EQ(stats.qdq_ops_removed, 0);
  EXPECT_EQ(dequantize.OpCode(), kLiteRtOpCodeTflCast);
  EXPECT_THAT(abs.Outputs(), ElementsAre(&t));
  EXPECT_EQ(subgraph_.Tensors().size(), 3);
}

TEST_F(StripQuantizationTest, UnsupportedQuantizationLeavesModelIntact) {
  auto& valid =
      AddQuantizedTensor(kLiteRtElementTypeInt8, {2}, Bytes<int8_t>({2, 4}));
  auto& unsupported =
      AddQuantizedTensor(kLiteRtElementTypeUInt64, {1}, Bytes<uint64_t>({2}));
  const auto valid_buffer = valid.Weights().GetBufferId();

  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(valid), kLiteRtElementTypeInt8);
  EXPECT_EQ(valid.Qparams().first, kLiteRtQuantizationPerTensor);
  EXPECT_EQ(valid.Weights().GetBufferId(), valid_buffer);
  EXPECT_EQ(ElementType(unsupported), kLiteRtElementTypeUInt64);
}

TEST_F(StripQuantizationTest, BlockWiseQuantizationIsUnsupported) {
  auto& scales =
      AddTensor(kLiteRtElementTypeFloat32, {1}, Bytes<float>({0.5f}));
  auto& tensor = AddTensor(kLiteRtElementTypeInt8, {2}, Bytes<int8_t>({2, 4}));
  tensor.SetQarams(MakeBlockWiseQuantization(&scales, nullptr, 2));
  auto& quantized = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});

  auto result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(tensor), kLiteRtElementTypeInt8);
  EXPECT_EQ(ElementType(quantized), kLiteRtElementTypeInt8);

  // Also when the block-wise quantized tensor is not an integer one.
  tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2}));
  result = StripQuantization(model_);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ElementType(quantized), kLiteRtElementTypeInt8);
}

TEST_F(StripQuantizationTest, MismatchedPerChannelConstantIsRejected) {
  auto& tensor =
      AddTensor(kLiteRtElementTypeInt8, {3}, Bytes<int8_t>({1, 2, 3}));
  const float scales[] = {0.5f, 2.0f};
  const int64_t zero_points[] = {0, 0};
  tensor.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                              /*quantized_dim=*/0, tensor));

  EXPECT_FALSE(StripQuantization(model_));
  EXPECT_EQ(ElementType(tensor), kLiteRtElementTypeInt8);
}

TEST_F(StripQuantizationTest, ModelWithoutQuantizationIsUnchanged) {
  auto& x = AddTensor(kLiteRtElementTypeFloat32, {2});
  auto& y = AddTensor(kLiteRtElementTypeFloat32, {2});
  AddOp(kLiteRtOpCodeTflAbs, {&x}, {&y});

  LITERT_ASSERT_OK_AND_ASSIGN(auto stats, StripQuantization(model_));
  EXPECT_FALSE(stats.ModelModified());
  EXPECT_EQ(subgraph_.Ops().size(), 1);
}

TEST_F(StripQuantizationTest, SerializedModelIsFloat) {
  auto& x = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& weights =
      AddQuantizedTensor(kLiteRtElementTypeInt8, {2}, Bytes<int8_t>({2, -4}));
  auto& sum = AddQuantizedTensor(kLiteRtElementTypeInt8, {2});
  auto& y = AddTensor(kLiteRtElementTypeFloat32, {2});
  AddOp(kLiteRtOpCodeTflAdd, {&x, &weights}, {&sum});
  AddOp(kLiteRtOpCodeTflDequantize, {&sum}, {&y});
  subgraph_.Inputs() = {&x};
  subgraph_.Outputs() = {&y};

  LITERT_ASSERT_OK(StripQuantization(model_));
  LITERT_ASSERT_OK_AND_ASSIGN(auto serialized,
                              SerializeModel(std::move(model_)));
  ASSERT_TRUE(VerifyFlatbuffer(serialized.Span()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto loaded,
                              LoadModelFromBuffer(std::move(serialized)));
  ASSERT_EQ(loaded->NumSubgraphs(), 1);
  const auto& loaded_subgraph = loaded->Subgraph(0);
  ASSERT_EQ(loaded_subgraph.Ops().size(), 1);
  ASSERT_EQ(loaded_subgraph.Tensors().size(), 3);
  for (const auto* tensor : loaded_subgraph.Tensors()) {
    EXPECT_EQ(ElementType(*tensor), kLiteRtElementTypeFloat32);
    EXPECT_EQ(tensor->Qparams().first, kLiteRtQuantizationNone);
  }
  EXPECT_THAT(FloatData(loaded_subgraph.Op(0).Input(1)),
              ElementsAre(1.0f, -2.0f));
}

}  // namespace
}  // namespace litert::tools
