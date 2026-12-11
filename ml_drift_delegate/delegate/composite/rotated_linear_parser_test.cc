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

#include "ml_drift_delegate/delegate/composite/rotated_linear_parser.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/custom_parsers.h"
#include "ml_drift_delegate/delegate/composite/ir/custom_parsers.h"
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"
#include "tflite/core/subgraph.h"
#include "tflite/interpreter.h"

namespace litert::ml_drift {
namespace {

using ::absl_testing::StatusIs;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::OHWI;
using ::ml_drift::OperationType;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrTensorId;
using ::testing::ElementsAre;

struct IntArrayHolder {
  IntArrayHolder(std::initializer_list<int> vals) {
    ptr = TfLiteIntArrayCreate(vals.size());
    int i = 0;
    for (int v : vals) ptr->data[i++] = v;
  }
  explicit IntArrayHolder(const std::vector<int>& vals) {
    ptr = TfLiteIntArrayCreate(vals.size());
    for (int i = 0; i < static_cast<int>(vals.size()); ++i) {
      ptr->data[i] = vals[i];
    }
  }
  ~IntArrayHolder() { TfLiteIntArrayFree(ptr); }
  IntArrayHolder(const IntArrayHolder&) = delete;
  IntArrayHolder& operator=(const IntArrayHolder&) = delete;
  IntArrayHolder(IntArrayHolder&& other) noexcept : ptr(other.ptr) {
    other.ptr = nullptr;
  }
  TfLiteIntArray* ptr = nullptr;
};

struct FloatArrayHolder {
  explicit FloatArrayHolder(const std::vector<float>& vals) {
    ptr = TfLiteFloatArrayCreate(vals.size());
    for (int i = 0; i < static_cast<int>(vals.size()); ++i) {
      ptr->data[i] = vals[i];
    }
  }
  ~FloatArrayHolder() { TfLiteFloatArrayFree(ptr); }
  FloatArrayHolder(const FloatArrayHolder&) = delete;
  FloatArrayHolder& operator=(const FloatArrayHolder&) = delete;
  FloatArrayHolder(FloatArrayHolder&& other) noexcept : ptr(other.ptr) {
    other.ptr = nullptr;
  }
  TfLiteFloatArray* ptr = nullptr;
};

std::vector<uint8_t> BuildAttrs(const std::string& act_quant,
                                std::optional<float> in_scale = std::nullopt,
                                std::optional<float> out_scale = std::nullopt,
                                std::optional<int> bias_idx = std::nullopt,
                                std::optional<int> rot_d_idx = std::nullopt,
                                std::optional<int> rot_m_idx = std::nullopt,
                                const std::string& extra_key = "") {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.String("act_quant", act_quant);
    if (in_scale.has_value()) fbb.Float("in_scale", *in_scale);
    if (out_scale.has_value()) fbb.Float("out_scale", *out_scale);
    if (bias_idx.has_value()) fbb.Int("bias_idx", *bias_idx);
    if (rot_d_idx.has_value()) fbb.Int("rot_d_idx", *rot_d_idx);
    if (rot_m_idx.has_value()) fbb.Int("rot_m_idx", *rot_m_idx);
    if (!extra_key.empty()) fbb.Int(extra_key.c_str(), 1);
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

struct TestFixture {
  std::vector<TfLiteTensor> tensors;
  std::vector<std::unique_ptr<IntArrayHolder>> dims;
  std::vector<std::unique_ptr<FloatArrayHolder>> scales;
  std::vector<std::unique_ptr<IntArrayHolder>> zps;
  std::vector<std::unique_ptr<TfLiteAffineQuantization>> quants;
  std::vector<std::unique_ptr<TfLiteBlockwiseQuantizationV2>> blockwise_quants;
  std::vector<std::vector<float>> float_bufs;
  std::vector<std::vector<int8_t>> int8_bufs;

  int AddActivation(std::initializer_list<int> shape,
                    TfLiteType type = kTfLiteFloat32) {
    TfLiteTensor t{};
    t.type = type;
    t.allocation_type = kTfLiteArenaRw;
    dims.push_back(std::make_unique<IntArrayHolder>(shape));
    t.dims = dims.back()->ptr;
    t.quantization.type = kTfLiteNoQuantization;
    int id = static_cast<int>(tensors.size());
    tensors.push_back(t);
    return id;
  }

  int AddFloatConst(std::initializer_list<int> shape, std::vector<float> data) {
    TfLiteTensor t{};
    t.type = kTfLiteFloat32;
    t.allocation_type = kTfLiteMmapRo;
    dims.push_back(std::make_unique<IntArrayHolder>(shape));
    t.dims = dims.back()->ptr;
    float_bufs.push_back(std::move(data));
    t.data.f = float_bufs.back().data();
    t.bytes = float_bufs.back().size() * sizeof(float);
    t.quantization.type = kTfLiteNoQuantization;
    int id = static_cast<int>(tensors.size());
    tensors.push_back(t);
    return id;
  }

  int AddAffineInt4Weight(int O, int I, bool null_host_data = false) {
    return AddAffineWeight(kTfLiteInt4, O, I, null_host_data);
  }

  // Bytes of `count` densely packed INT8, INT4 or INT2 codes.
  static size_t PackedBytes(TfLiteType type, int count) {
    const int codes_per_byte =
        type == kTfLiteInt8 ? 1 : (type == kTfLiteInt4 ? 2 : 4);
    return (count + codes_per_byte - 1) / codes_per_byte;
  }

  // Adds an [O, I] weight of `type` (INT8, INT4 or INT2) with affine
  // quantization, scale 0.25 and zero point 0: per row, or for the whole
  // tensor if `scalar_scale` is set.
  int AddAffineWeight(TfLiteType type, int O, int I,
                      bool null_host_data = false, bool scalar_scale = false) {
    TfLiteTensor t{};
    t.type = type;
    t.allocation_type = kTfLiteMmapRo;
    dims.push_back(
        std::make_unique<IntArrayHolder>(std::initializer_list<int>{O, I}));
    t.dims = dims.back()->ptr;
    if (!null_host_data) {
      int8_bufs.emplace_back(PackedBytes(type, O * I), 0x11);
      t.data.int8 = int8_bufs.back().data();
      t.bytes = int8_bufs.back().size();
    } else {
      t.data.raw_const = nullptr;
      t.bytes = 0;
    }
    const int num_scales = scalar_scale ? 1 : O;
    scales.push_back(std::make_unique<FloatArrayHolder>(
        std::vector<float>(num_scales, 0.25f)));
    zps.push_back(
        std::make_unique<IntArrayHolder>(std::vector<int>(num_scales, 0)));
    auto q = std::make_unique<TfLiteAffineQuantization>();
    q->scale = scales.back()->ptr;
    q->zero_point = zps.back()->ptr;
    q->quantized_dimension = 0;
    t.quantization.type = kTfLiteAffineQuantization;
    t.quantization.params = q.get();
    quants.push_back(std::move(q));
    int id = static_cast<int>(tensors.size());
    tensors.push_back(t);
    return id;
  }

  // Adds an [O, I] weight of `type` (INT8, INT4 or INT2) with N-D blockwise
  // quantization: blocks of `block` input channels per row with scale 0.5,
  // and, if `zero_point` is set, one FLOAT32 zero point for the whole tensor.
  // Every byte of the weight is `fill`.
  int AddBlockwiseV2Weight(TfLiteType type, int O, int I, int block,
                           std::optional<float> zero_point = std::nullopt,
                           int8_t fill = 0x11) {
    const int num_blocks = I / block;
    const int scale_id = AddFloatConst(
        {O, num_blocks}, std::vector<float>(O * num_blocks, 0.5f));
    const int zero_point_id = zero_point.has_value()
                                  ? AddFloatConst({1, 1}, {*zero_point})
                                  : kTfLiteOptionalTensor;
    TfLiteTensor t{};
    t.type = type;
    t.allocation_type = kTfLiteMmapRo;
    dims.push_back(
        std::make_unique<IntArrayHolder>(std::initializer_list<int>{O, I}));
    t.dims = dims.back()->ptr;
    int8_bufs.emplace_back(PackedBytes(type, O * I), fill);
    t.data.int8 = int8_bufs.back().data();
    t.bytes = int8_bufs.back().size();
    dims.push_back(
        std::make_unique<IntArrayHolder>(std::initializer_list<int>{1, block}));
    auto q = std::make_unique<TfLiteBlockwiseQuantizationV2>();
    q->scale = scale_id;
    q->zero_point = zero_point_id;
    q->block_shape = dims.back()->ptr;
    t.quantization.type = kTfLiteBlockwiseQuantizationV2;
    t.quantization.params = q.get();
    blockwise_quants.push_back(std::move(q));
    int id = static_cast<int>(tensors.size());
    tensors.push_back(t);
    return id;
  }
};

using LinearTensor = ::ml_drift::Tensor<::ml_drift::Linear, DataType::kFloat32>;

// An `odml.rotated_linear` node over the tensors of a `TestFixture`.
struct TestNode {
  TestNode(const std::vector<int>& input_ids, int output_id,
           std::vector<uint8_t> attributes)
      : inputs(input_ids),
        outputs({output_id}),
        attr_buf(std::move(attributes)) {
    params.name = "odml.rotated_linear";
    params.attributes = attr_buf.data();
    params.attributes_size = attr_buf.size();
    node.inputs = inputs.ptr;
    node.outputs = outputs.ptr;
    node.builtin_data = &params;
  }

  IntArrayHolder inputs;
  IntArrayHolder outputs;
  std::vector<uint8_t> attr_buf;
  TfLiteStablehloCompositeParams params{};
  TfLiteNode node{};
};

absl::StatusOr<ResolvedRotatedLinearPlan> Resolve(const TestFixture& fx,
                                                  const TestNode& test_node) {
  return ResolveRotatedLinearPlan(fx.tensors.data(), fx.tensors.size(),
                                  test_node.node);
}

// Lowers `test_node`, x [1, 2, 16] -> y [1, 2, 8] with an [8, 16] quantized
// weight, with the GraphFloat32 parser. The reader shares the weight through
// an external buffer id.
void LowerToGraphFloat32(TestFixture& fx, TestNode& test_node,
                         GraphFloat32* graph) {
  TfLiteContext ctx{};
  ctx.tensors = fx.tensors.data();
  ctx.tensors_size = fx.tensors.size();
  TfLiteRegistration reg{};
  RotatedLinearOperationParser parser;
  ASSERT_OK(parser.IsSupported(&ctx, &test_node.node, &reg));

  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  SharedConstTensorsMap shared_tensors;
  TensorIndexToExternalBufferIdMap external_buffer_ids = {
      {static_cast<size_t>(test_node.node.inputs->data[1]), 42}};
  ObjectReader reader(graph, &ctx, &test_node.node, &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr, &external_buffer_ids,
                      &shared_tensors);
  parser.Parse(&test_node.node, &reg, graph, &reader);
}

// As LowerToGraphFloat32, with the IrModel parser and the weight marked as
// shared.
void LowerToIrModel(TestFixture& fx, TestNode& test_node, IrModel* ir_model) {
  TfLiteContext ctx{};
  ctx.tensors = fx.tensors.data();
  ctx.tensors_size = fx.tensors.size();
  TfLiteRegistration reg{};
  auto ir_parsers = ir::GetCustomParsers();
  const auto& ir_parser = ir_parsers.at("odml.rotated_linear");
  ASSERT_OK(ir_parser.is_supported(&ctx, &test_node.node, &reg));

  const int w_id = test_node.node.inputs->data[1];
  const TfLiteType w_type = fx.tensors[w_id].type;
  absl::flat_hash_map<int, IrTensorId> tensor_map;
  tensor_map[test_node.node.inputs->data[0]] =
      ir_model->add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 16))->id;
  auto* w_ir = ir_model->add_tensor(
      w_type == kTfLiteInt8
          ? DataType::kInt8
          : (w_type == kTfLiteInt4 ? DataType::kInt4 : DataType::kInt2),
      BHWC(8, 1, 1, 16));
  w_ir->buffer_source.is_shared = true;
  tensor_map[w_id] = w_ir->id;
  tensor_map[test_node.node.outputs->data[0]] =
      ir_model->add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 8))->id;

  ir::IrModelBuilderOptions ir_options;
  ir_parser.convert(ctx, test_node.node, reg, tensor_map, ir_options,
                    *ir_model);
}

std::vector<std::string> OpTypes(const GraphFloat32& graph) {
  std::vector<std::string> op_types;
  for (const auto* node : graph.nodes()) {
    op_types.push_back(node->operation.type);
  }
  return op_types;
}

std::vector<std::string> OpTypes(const IrModel& ir_model) {
  std::vector<std::string> op_types;
  for (const auto& op : ir_model.ops()) {
    op_types.push_back(op->name);
  }
  return op_types;
}

TEST(RotatedLinearParserTest, CustomParserFactoryRegistersOp) {
  ::ml_drift::GpuInfo gpu_info;
  CustomOperationParserFactory factory(&gpu_info);
  EXPECT_TRUE(factory.SupportsIntegerTypes(kRotatedLinearCompositeName));
  EXPECT_NE(factory.Create(kRotatedLinearCompositeName), nullptr);

  auto ir_parsers = ir::GetCustomParsers();
  EXPECT_TRUE(ir_parsers.contains("odml.rotated_linear"));
}

TEST(RotatedLinearParserTest, RejectsUnknownAttributeKey) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({1, 2, 8});

  TestNode known({x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_OK(Resolve(fx, known));

  TestNode unknown({x_id, w_id}, out_id,
                   BuildAttrs("none", std::nullopt, std::nullopt, std::nullopt,
                              std::nullopt, std::nullopt,
                              /*extra_key=*/"weight_centering"));
  EXPECT_THAT(Resolve(fx, unknown), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, RejectsInputOperandsThatNoIndexNames) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int extra_id = fx.AddFloatConst({8}, std::vector<float>(8, 0.5f));
  const int out_id = fx.AddActivation({1, 2, 8});

  TestNode named({x_id, w_id, extra_id}, out_id,
                 BuildAttrs("none", std::nullopt, std::nullopt,
                            /*bias_idx=*/2));
  EXPECT_OK(Resolve(fx, named));

  TestNode unnamed({x_id, w_id, extra_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, unnamed), StatusIs(absl::StatusCode::kUnimplemented));

  TestNode without_attributes({x_id, w_id, extra_id}, out_id, {});
  EXPECT_THAT(Resolve(fx, without_attributes),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, RejectsConstantActivations) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int const_x_id =
      fx.AddFloatConst({1, 2, 16}, std::vector<float>(32, 0.5f));
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({1, 2, 8});
  const int const_out_id =
      fx.AddFloatConst({1, 2, 8}, std::vector<float>(16, 0.5f));

  TestNode constant_input({const_x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, constant_input),
              StatusIs(absl::StatusCode::kUnimplemented));

  TestNode constant_output({x_id, w_id}, const_out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, constant_output),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, RejectsMismatchedActivationTypes) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16}, kTfLiteFloat32);
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({1, 2, 8}, kTfLiteFloat16);

  TestNode node({x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, node), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, RejectsRank1Activations) {
  TestFixture fx;
  const int x_id = fx.AddActivation({3});
  const int w_id = fx.AddFloatConst({1, 1}, {1.0f});
  const int out_id = fx.AddActivation({3});

  TestNode node({x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, node), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(RotatedLinearParserTest, RejectsNonPositiveActivationDimensions) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 0, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({1, 0, 8});

  TestNode node({x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, node), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(RotatedLinearParserTest, RejectsLeadingDimensionsThatOverflowInt) {
  TestFixture fx;
  const int x_id = fx.AddActivation({65536, 65536, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({65536, 65536, 8});

  TestNode node({x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, node), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(RotatedLinearParserTest, RejectsRotMWhenMIsOne) {
  // d = I = 8, so m = I / d = 1 and rot_m is [1, 1].
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 4, 8});
  const int w_id = fx.AddAffineInt4Weight(8, 8);
  const int rot_d_id = fx.AddFloatConst({8, 8}, std::vector<float>(64, 0.25f));
  const int rot_m_id = fx.AddFloatConst({1, 1}, {1.0f});
  const int out_id = fx.AddActivation({1, 4, 8});

  TestNode rot_d_only({x_id, w_id, rot_d_id}, out_id,
                      BuildAttrs("none", std::nullopt, std::nullopt,
                                 std::nullopt, /*rot_d_idx=*/2));
  EXPECT_OK(Resolve(fx, rot_d_only));

  TestNode with_rot_m({x_id, w_id, rot_d_id, rot_m_id}, out_id,
                      BuildAttrs("none", std::nullopt, std::nullopt,
                                 std::nullopt, /*rot_d_idx=*/2,
                                 /*rot_m_idx=*/3));
  EXPECT_THAT(Resolve(fx, with_rot_m),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, RejectsAffineInt2Weight) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineWeight(kTfLiteInt2, 8, 16);
  const int out_id = fx.AddActivation({1, 2, 8});

  TestNode node({x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, node), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, RejectsScalarAffineScaleOnSeveralOutputChannels) {
  // The quantized FullyConnected kernels read one scale per output channel of
  // the weight and don't broadcast a scalar scale.
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int out_id = fx.AddActivation({1, 2, 8});

  const int scalar_id = fx.AddAffineWeight(kTfLiteInt4, 8, 16,
                                           /*null_host_data=*/false,
                                           /*scalar_scale=*/true);
  TestNode scalar({x_id, scalar_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, scalar), StatusIs(absl::StatusCode::kUnimplemented));

  // The rotation factors are dequantized on the host, which broadcasts it.
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int rot_d_id = fx.AddAffineWeight(kTfLiteInt4, 16, 16,
                                          /*null_host_data=*/false,
                                          /*scalar_scale=*/true);
  TestNode scalar_rot_d({x_id, w_id, rot_d_id}, out_id,
                        BuildAttrs("none", std::nullopt, std::nullopt,
                                   std::nullopt, /*rot_d_idx=*/2));
  EXPECT_OK(Resolve(fx, scalar_rot_d));
}

TEST(RotatedLinearParserTest, RejectsBlockwiseV2Int2WeightWithoutZeroPoint) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddBlockwiseV2Weight(kTfLiteInt2, 8, 16, /*block=*/16);
  const int out_id = fx.AddActivation({1, 2, 8});

  TestNode node({x_id, w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, node), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, AcceptsCenteredBlockwiseV2Int2Weight) {
  // Every code is 1 (0b01), the scale is 0.5 and the zero point is -0.5, so
  // every weight is 0.5 * (1 + 0.5).
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddBlockwiseV2Weight(kTfLiteInt2, 8, 16, /*block=*/16,
                                           /*zero_point=*/-0.5f, /*fill=*/0x55);
  const int out_id = fx.AddActivation({1, 2, 8});
  TestNode node({x_id, w_id}, out_id, BuildAttrs("none"));

  const absl::StatusOr<ResolvedRotatedLinearPlan> plan = Resolve(fx, node);
  ASSERT_OK(plan);
  EXPECT_EQ(plan->weight.type, kTfLiteInt2);
  EXPECT_TRUE(plan->weight.has_zero_point);

  // Host dequantization applies the fractional zero point.
  EXPECT_THAT(ExtractRotatedLinearHostWeight(fx.tensors.data(),
                                             fx.tensors.size(), plan->weight),
              ::testing::AllOf(::testing::SizeIs(8 * 16),
                               ::testing::Each(::testing::FloatEq(0.75f))));

  // The shared weight is consumed by an INT2 FullyConnected with zero points.
  GraphFloat32 graph;
  ASSERT_NO_FATAL_FAILURE(LowerToGraphFloat32(fx, node, &graph));
  ASSERT_THAT(OpTypes(graph),
              ElementsAre(ToString(OperationType::kFullyConnectedInt2)));
  const auto& graph_attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt2Attributes&>(
          graph.nodes()[0]->operation.attributes);
  EXPECT_EQ(graph_attr.scale.shape, OHWI(8, 1, 1, 1));
  EXPECT_EQ(graph_attr.zero_point.shape, OHWI(8, 1, 1, 1));

  IrModel ir_model;
  ASSERT_NO_FATAL_FAILURE(LowerToIrModel(fx, node, &ir_model));
  ASSERT_THAT(OpTypes(ir_model),
              ElementsAre(ToString(OperationType::kFullyConnectedInt2)));
  const auto& ir_attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt2Attributes&>(
          ir_model.ops()[0]->attr);
  EXPECT_EQ(ir_attr.scale.shape, OHWI(8, 1, 1, 1));
  EXPECT_EQ(ir_attr.zero_point.shape, OHWI(8, 1, 1, 1));
}

TEST(RotatedLinearParserTest, RejectsBlockwiseV2BlocksThatKernelsCannotRead) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int out_id = fx.AddActivation({1, 2, 8});

  // Two blocks of 8 input channels: slice aligned.
  const int aligned_id =
      fx.AddBlockwiseV2Weight(kTfLiteInt4, 8, 16, /*block=*/8);
  TestNode aligned({x_id, aligned_id}, out_id, BuildAttrs("none"));
  EXPECT_OK(Resolve(fx, aligned));

  // Eight blocks of 2 input channels: not a multiple of 4.
  const int unaligned_id =
      fx.AddBlockwiseV2Weight(kTfLiteInt4, 8, 16, /*block=*/2);
  TestNode unaligned({x_id, unaligned_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, unaligned),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest, RejectsQuantizedWeightsWithSingleOutputChannel) {
  // The quantized FullyConnected kernels read the scale and zero point of a
  // weight with a single output channel as scalar arguments, which shared
  // weights don't bind.
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int out_id = fx.AddActivation({1, 2, 1});

  const int affine_id = fx.AddAffineInt4Weight(1, 16);
  TestNode affine({x_id, affine_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, affine), StatusIs(absl::StatusCode::kUnimplemented));

  const int one_block_id =
      fx.AddBlockwiseV2Weight(kTfLiteInt4, 1, 16, /*block=*/16);
  TestNode one_block({x_id, one_block_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, one_block),
              StatusIs(absl::StatusCode::kUnimplemented));

  const int two_blocks_id =
      fx.AddBlockwiseV2Weight(kTfLiteInt4, 1, 16, /*block=*/8);
  TestNode two_blocks({x_id, two_blocks_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, two_blocks),
              StatusIs(absl::StatusCode::kUnimplemented));

  // Float weights have no quantization parameters.
  const int float_id = fx.AddFloatConst({1, 16}, std::vector<float>(16, 0.5f));
  TestNode float_weight({x_id, float_id}, out_id, BuildAttrs("none"));
  EXPECT_OK(Resolve(fx, float_weight));
}

TEST(RotatedLinearParserTest, AddsBiasAfterSharedFcWithZeroPoint) {
  // The quantized FullyConnected of a shared weight with a zero point does not
  // read the bias in its attributes, so the bias is a separate Add.
  const std::vector<float> bias = {0.5f, 1.5f, 2.5f, 3.5f,
                                   4.5f, 5.5f, 6.5f, 7.5f};
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int bias_id = fx.AddFloatConst({8}, bias);
  const int out_id = fx.AddActivation({1, 2, 8});
  TestNode node({x_id, w_id, bias_id}, out_id,
                BuildAttrs("none", std::nullopt, std::nullopt,
                           /*bias_idx=*/2));
  const auto expected_ops =
      ElementsAre(ToString(OperationType::kFullyConnectedInt4),
                  ToString(OperationType::kAdd));

  GraphFloat32 graph;
  ASSERT_NO_FATAL_FAILURE(LowerToGraphFloat32(fx, node, &graph));
  ASSERT_THAT(OpTypes(graph), expected_ops);
  EXPECT_THAT(std::any_cast<const ::ml_drift::FullyConnectedInt4Attributes&>(
                  graph.nodes()[0]->operation.attributes)
                  .bias.data,
              ::testing::IsEmpty());
  const auto* graph_add_param = std::get_if<LinearTensor>(
      &std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
           graph.nodes()[1]->operation.attributes)
           .param);
  ASSERT_NE(graph_add_param, nullptr);
  EXPECT_THAT(graph_add_param->data, ::testing::ElementsAreArray(bias));
  // The Add reads the FullyConnected output and writes the node output.
  EXPECT_EQ(graph.FindInputs(graph.nodes()[1]->id)[0]->id,
            graph.FindOutputs(graph.nodes()[0]->id)[0]->id);
  EXPECT_EQ(graph.FindOutputs(graph.nodes()[1]->id)[0]->tensor.ref, out_id);

  IrModel ir_model;
  ASSERT_NO_FATAL_FAILURE(LowerToIrModel(fx, node, &ir_model));
  ASSERT_THAT(OpTypes(ir_model), expected_ops);
  EXPECT_THAT(std::any_cast<const ::ml_drift::FullyConnectedInt4Attributes&>(
                  ir_model.ops()[0]->attr)
                  .bias.data,
              ::testing::IsEmpty());
  const auto* ir_add_param = std::get_if<LinearTensor>(
      &std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
           ir_model.ops()[1]->attr)
           .param);
  ASSERT_NE(ir_add_param, nullptr);
  EXPECT_THAT(ir_add_param->data, ::testing::ElementsAreArray(bias));
  EXPECT_EQ(ir_model.ops()[1]->inputs, ir_model.ops()[0]->outputs);
}

TEST(RotatedLinearParserTest, KeepsBiasInSharedFcWithoutZeroPoint) {
  const std::vector<float> bias(8, 0.5f);
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddBlockwiseV2Weight(kTfLiteInt4, 8, 16, /*block=*/16);
  const int bias_id = fx.AddFloatConst({8}, bias);
  const int out_id = fx.AddActivation({1, 2, 8});
  TestNode node({x_id, w_id, bias_id}, out_id,
                BuildAttrs("none", std::nullopt, std::nullopt,
                           /*bias_idx=*/2));
  const auto expected_ops =
      ElementsAre(ToString(OperationType::kFullyConnectedInt4));

  GraphFloat32 graph;
  ASSERT_NO_FATAL_FAILURE(LowerToGraphFloat32(fx, node, &graph));
  ASSERT_THAT(OpTypes(graph), expected_ops);
  EXPECT_THAT(std::any_cast<const ::ml_drift::FullyConnectedInt4Attributes&>(
                  graph.nodes()[0]->operation.attributes)
                  .bias.data,
              ::testing::ElementsAreArray(bias));

  IrModel ir_model;
  ASSERT_NO_FATAL_FAILURE(LowerToIrModel(fx, node, &ir_model));
  ASSERT_THAT(OpTypes(ir_model), expected_ops);
  EXPECT_THAT(std::any_cast<const ::ml_drift::FullyConnectedInt4Attributes&>(
                  ir_model.ops()[0]->attr)
                  .bias.data,
              ::testing::ElementsAreArray(bias));
}

TEST(RotatedLinearParserTest, DynamicInt8RunsWithFloatActivations) {
  // Unlike static_int8, dynamic_int8 adds no quantize-dequantize before the
  // FullyConnected, even when the attributes carry an in_scale.
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({1, 2, 8});
  TestNode node({x_id, w_id}, out_id,
                BuildAttrs("dynamic_int8", /*in_scale=*/0.05f));
  const auto expected_ops =
      ElementsAre(ToString(OperationType::kFullyConnectedInt4));

  GraphFloat32 graph;
  ASSERT_NO_FATAL_FAILURE(LowerToGraphFloat32(fx, node, &graph));
  EXPECT_THAT(OpTypes(graph), expected_ops);

  IrModel ir_model;
  ASSERT_NO_FATAL_FAILURE(LowerToIrModel(fx, node, &ir_model));
  EXPECT_THAT(OpTypes(ir_model), expected_ops);
}

TEST(RotatedLinearParserTest, RejectsInvalidAttributes) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({1, 2, 8});

  IntArrayHolder inputs({x_id, w_id});
  IntArrayHolder outputs({out_id});

  // Missing in_scale for static_int8.
  {
    auto attr_buf = BuildAttrs("static_int8");
    TfLiteStablehloCompositeParams params{};
    params.name = "odml.rotated_linear";
    params.attributes = attr_buf.data();
    params.attributes_size = attr_buf.size();
    TfLiteNode node{};
    node.inputs = inputs.ptr;
    node.outputs = outputs.ptr;
    node.builtin_data = &params;
    EXPECT_THAT(
        ResolveRotatedLinearPlan(fx.tensors.data(), fx.tensors.size(), node),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // rot_m_idx without rot_d_idx.
  {
    const int rot_m_id = fx.AddFloatConst({2, 2}, std::vector<float>(4, 1.0f));
    IntArrayHolder inputs3({x_id, w_id, rot_m_id});
    auto attr_buf = BuildAttrs("dynamic_int8", std::nullopt, std::nullopt,
                               std::nullopt, std::nullopt, /*rot_m_idx=*/2);
    TfLiteStablehloCompositeParams params{};
    params.name = "odml.rotated_linear";
    params.attributes = attr_buf.data();
    params.attributes_size = attr_buf.size();
    TfLiteNode node{};
    node.inputs = inputs3.ptr;
    node.outputs = outputs.ptr;
    node.builtin_data = &params;
    EXPECT_THAT(
        ResolveRotatedLinearPlan(fx.tensors.data(), fx.tensors.size(), node),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

struct ParsedOpTypes {
  std::vector<std::string> graph_float32;
  std::vector<std::string> ir_model;
};

// Parses an `odml.rotated_linear` node on both paths and returns the op types
// that each of them emitted. x: [1, 2, 16], weight: [8, 16] shared INT4
// constant, bias: [8], rot_d: [d, d], rot_m: [16 / d, 16 / d], static_int8 +
// out_scale.
ParsedOpTypes ParseR2RotatedSharedInt4(int d) {
  const int m = 16 / d;
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int bias_id = fx.AddFloatConst({8}, std::vector<float>(8, 0.5f));
  const int rot_d_id =
      fx.AddFloatConst({d, d}, std::vector<float>(d * d, 0.25f));
  const int rot_m_id =
      fx.AddFloatConst({m, m}, std::vector<float>(m * m, 0.25f));
  const int out_id = fx.AddActivation({1, 2, 8});

  IntArrayHolder inputs({x_id, w_id, bias_id, rot_d_id, rot_m_id});
  IntArrayHolder outputs({out_id});
  auto attr_buf = BuildAttrs("static_int8", /*in_scale=*/0.05f,
                             /*out_scale=*/0.1f, /*bias_idx=*/2,
                             /*rot_d_idx=*/3, /*rot_m_idx=*/4);
  TfLiteStablehloCompositeParams params{};
  params.name = "odml.rotated_linear";
  params.attributes = attr_buf.data();
  params.attributes_size = attr_buf.size();
  TfLiteNode node{};
  node.inputs = inputs.ptr;
  node.outputs = outputs.ptr;
  node.builtin_data = &params;

  TfLiteContext ctx{};
  ctx.tensors = fx.tensors.data();
  ctx.tensors_size = fx.tensors.size();
  TfLiteRegistration reg{};

  ParsedOpTypes result;

  // GraphFloat32 path.
  RotatedLinearOperationParser parser;
  EXPECT_OK(parser.IsSupported(&ctx, &node, &reg));

  GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  SharedConstTensorsMap shared_tensors;
  TensorIndexToExternalBufferIdMap external_buffer_ids = {
      {static_cast<size_t>(w_id), 42}};
  ObjectReader reader(&graph, &ctx, &node, &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr, &external_buffer_ids,
                      &shared_tensors);
  parser.Parse(&node, &reg, &graph, &reader);
  for (const auto* n : graph.nodes()) {
    result.graph_float32.push_back(n->operation.type);
  }

  // IrModel path.
  auto ir_parsers = ir::GetCustomParsers();
  const auto& ir_parser = ir_parsers.at("odml.rotated_linear");
  EXPECT_OK(ir_parser.is_supported(&ctx, &node, &reg));

  IrModel ir_model;
  absl::flat_hash_map<int, IrTensorId> tensor_map;
  tensor_map[x_id] =
      ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 16))->id;
  auto* w_ir = ir_model.add_tensor(DataType::kInt4, BHWC(8, 1, 1, 16));
  w_ir->buffer_source.is_shared = true;
  tensor_map[w_id] = w_ir->id;
  tensor_map[out_id] =
      ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 8))->id;

  ir::IrModelBuilderOptions ir_options;
  ir_parser.convert(ctx, node, reg, tensor_map, ir_options, ir_model);
  for (const auto& op : ir_model.ops()) {
    result.ir_model.push_back(op->name);
  }
  return result;
}

TEST(RotatedLinearParserTest, ParsesR2RotatedSharedInt4OnGraphFloat32AndIr) {
  // d = 4 and m = 4 start on slice boundaries: single fused rotation op.
  const ParsedOpTypes ops = ParseR2RotatedSharedInt4(/*d=*/4);
  const auto expected =
      ElementsAre(std::string(kKroneckerRotationType),
                  ToString(OperationType::kQuantizeAndDequantize),
                  ToString(OperationType::kFullyConnectedInt4),
                  ToString(OperationType::kAdd),
                  ToString(OperationType::kQuantizeAndDequantize));
  EXPECT_THAT(ops.graph_float32, expected);
  EXPECT_THAT(ops.ir_model, expected);
}

TEST(RotatedLinearParserTest,
     FallsBackToGenericChainWhenBlocksAreNotSliceAligned) {
  // d = 2 does not start on slice boundaries: generic operation chain.
  const ParsedOpTypes ops = ParseR2RotatedSharedInt4(/*d=*/2);
  const auto expected = ElementsAre(
      ToString(OperationType::kReshape),
      ToString(OperationType::kFullyConnected),
      ToString(OperationType::kTranspose),
      ToString(OperationType::kFullyConnected),
      ToString(OperationType::kTranspose), ToString(OperationType::kReshape),
      ToString(OperationType::kQuantizeAndDequantize),
      ToString(OperationType::kFullyConnectedInt4),
      ToString(OperationType::kAdd),
      ToString(OperationType::kQuantizeAndDequantize));
  EXPECT_THAT(ops.graph_float32, expected);
  EXPECT_THAT(ops.ir_model, expected);
}

TEST(RotatedLinearParserTest, RejectsNullHostDataAndNonConstantUnlessExternal) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int out_id = fx.AddActivation({1, 2, 8});

  // Constant INT4 weight with null host data is rejected when not externalized.
  const int null_const_w_id =
      fx.AddAffineInt4Weight(8, 16, /*null_host_data=*/true);
  TestNode null_const_node({x_id, null_const_w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, null_const_node),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-constant INT4 weight (kTfLiteArenaRw, null host data) is rejected when
  // not externalized, and accepted when marked externalized.
  const int rw_w_id = fx.AddAffineInt4Weight(8, 16, /*null_host_data=*/true);
  fx.tensors[rw_w_id].allocation_type = kTfLiteArenaRw;
  TestNode rw_node({x_id, rw_w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(Resolve(fx, rw_node), StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_OK(ResolveRotatedLinearPlan(fx.tensors.data(), fx.tensors.size(),
                                     rw_node.node,
                                     /*main_weight_is_external=*/true));

  // Float weights are never consumed via the shared/external quantized path, so
  // non-constant float weights are rejected even if marked externalized.
  const int rw_float_w_id = fx.AddActivation({8, 16}, kTfLiteFloat32);
  TestNode rw_float_node({x_id, rw_float_w_id}, out_id, BuildAttrs("none"));
  EXPECT_THAT(ResolveRotatedLinearPlan(fx.tensors.data(), fx.tensors.size(),
                                       rw_float_node.node,
                                       /*main_weight_is_external=*/true),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(RotatedLinearParserTest,
     AcceptsExternalizedSubgraphWeightsOnGraphFloat32AndIr) {
  // Real externalized weights (e.g. from InterpreterBuilder) are registered via
  // SetTensorParametersReadWrite (kTfLiteArenaRw, null host data) with an
  // external_buffer_id recorded on tflite::Subgraph.
  constexpr size_t kExternalBufferId = 42;
  const std::vector<float> scale_data(8, 0.5f);
  const std::vector<float> zp_data(1, -0.5f);

  auto run_case = [&](bool blockwise_int2, size_t external_buffer_id,
                      bool expect_supported) {
    ::tflite::Interpreter interpreter;
    ::tflite::Subgraph& subgraph = interpreter.primary_subgraph();
    const int num_tensors = blockwise_int2 ? 5 : 3;
    ASSERT_EQ(subgraph.AddTensors(num_tensors), kTfLiteOk);

    TfLiteQuantization no_quant{};
    no_quant.type = kTfLiteNoQuantization;
    ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                  /*tensor_index=*/0, kTfLiteFloat32, "x", {1, 2, 16},
                  no_quant),
              kTfLiteOk);
    ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                  /*tensor_index=*/2, kTfLiteFloat32, "y", {1, 2, 8}, no_quant),
              kTfLiteOk);

    TfLiteQuantization weight_quant{};
    TfLiteType weight_type = kTfLiteInt4;
    if (blockwise_int2) {
      weight_type = kTfLiteInt2;
      ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                    /*tensor_index=*/3, kTfLiteFloat32, "scale", {8, 1},
                    no_quant, reinterpret_cast<const char*>(scale_data.data()),
                    scale_data.size() * sizeof(float)),
                kTfLiteOk);
      ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                    /*tensor_index=*/4, kTfLiteFloat32, "zp", {1, 1}, no_quant,
                    reinterpret_cast<const char*>(zp_data.data()),
                    zp_data.size() * sizeof(float)),
                kTfLiteOk);
      auto* bw = static_cast<TfLiteBlockwiseQuantizationV2*>(
          std::calloc(1, sizeof(TfLiteBlockwiseQuantizationV2)));
      bw->scale = 3;
      bw->zero_point = 4;
      bw->block_shape = TfLiteIntArrayCreate(2);
      bw->block_shape->data[0] = 1;
      bw->block_shape->data[1] = 16;
      weight_quant.type = kTfLiteBlockwiseQuantizationV2;
      weight_quant.params = bw;
    } else {
      auto* aq = static_cast<TfLiteAffineQuantization*>(
          std::calloc(1, sizeof(TfLiteAffineQuantization)));
      aq->scale = TfLiteFloatArrayCreate(8);
      for (int i = 0; i < 8; ++i) aq->scale->data[i] = 0.25f;
      aq->zero_point = TfLiteIntArrayCreate(8);
      for (int i = 0; i < 8; ++i) aq->zero_point->data[i] = 0;
      aq->quantized_dimension = 0;
      weight_quant.type = kTfLiteAffineQuantization;
      weight_quant.params = aq;
    }

    ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                  /*tensor_index=*/1, weight_type, "w", {8, 16}, weight_quant,
                  /*is_variable=*/false, /*dims_signature=*/{},
                  external_buffer_id),
              kTfLiteOk);

    TfLiteContext* ctx = subgraph.context();
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(ctx->tensors[1].allocation_type, kTfLiteArenaRw);
    EXPECT_EQ(ctx->tensors[1].data.raw_const, nullptr);

    TestNode test_node({0, 1}, 2, BuildAttrs("none"));
    TfLiteRegistration reg{};
    RotatedLinearOperationParser parser;
    auto ir_parsers = ir::GetCustomParsers();
    const auto& ir_parser = ir_parsers.at("odml.rotated_linear");

    if (!expect_supported) {
      EXPECT_THAT(parser.IsSupported(ctx, &test_node.node, &reg),
                  StatusIs(absl::StatusCode::kUnimplemented));
      EXPECT_THAT(ir_parser.is_supported(ctx, &test_node.node, &reg),
                  StatusIs(absl::StatusCode::kUnimplemented));
      return;
    }

    ASSERT_OK(parser.IsSupported(ctx, &test_node.node, &reg));
    ASSERT_OK(ir_parser.is_supported(ctx, &test_node.node, &reg));

    const OperationType expected_op = blockwise_int2
                                          ? OperationType::kFullyConnectedInt2
                                          : OperationType::kFullyConnectedInt4;
    // GraphFloat32 Parse path.
    GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    SharedConstTensorsMap shared_tensors;
    TensorIndexToExternalBufferIdMap external_buffer_ids = {
        {1, external_buffer_id}};
    ObjectReader reader(&graph, ctx, &test_node.node, &tensor_to_value,
                        /*quant_conversion_map=*/nullptr,
                        /*tensor_to_buffer_id_map=*/nullptr,
                        &external_buffer_ids, &shared_tensors);
    parser.Parse(&test_node.node, &reg, &graph, &reader);
    EXPECT_THAT(OpTypes(graph), ElementsAre(ToString(expected_op)));

    // IrModel Convert path.
    IrModel ir_model;
    absl::flat_hash_map<int, IrTensorId> tensor_map;
    tensor_map[0] =
        ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 16))->id;
    auto* w_ir = ir_model.add_tensor(
        blockwise_int2 ? DataType::kInt2 : DataType::kInt4, BHWC(8, 1, 1, 16));
    w_ir->buffer_source.is_shared = true;
    tensor_map[1] = w_ir->id;
    tensor_map[2] =
        ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 8))->id;
    ir::IrModelBuilderOptions ir_options;
    ir_parser.convert(*ctx, test_node.node, reg, tensor_map, ir_options,
                      ir_model);
    EXPECT_THAT(OpTypes(ir_model), ElementsAre(ToString(expected_op)));
  };

  run_case(/*blockwise_int2=*/true, /*external_buffer_id=*/kExternalBufferId,
           /*expect_supported=*/true);
  run_case(/*blockwise_int2=*/false, /*external_buffer_id=*/kExternalBufferId,
           /*expect_supported=*/true);
  run_case(/*blockwise_int2=*/true, /*external_buffer_id=*/0,
           /*expect_supported=*/false);
  run_case(/*blockwise_int2=*/false, /*external_buffer_id=*/0,
           /*expect_supported=*/false);
}

TEST(RotatedLinearParserTest,
     InspectsAffineInt2DecompositionForCenteredTailOnGraphFloat32AndIr) {
  // Build a two-subgraph TFLite interpreter where subgraph 0 holds the
  // composite operands and subgraph 1 holds the decomposition:
  //   - centered=true:  ADD(FC(x, w), MUL(SUM(x, -1, keep_dims), half_scales))
  //   - centered=false: FC(x, w)
  constexpr float kScale = 0.25f;
  const std::vector<int8_t> packed_int2(
      TestFixture::PackedBytes(kTfLiteInt2, 8 * 16),
      0x55);  // all codes = +1
  const std::vector<int32_t> axis_data = {-1};

  auto build_interpreter = [&](bool centered, float half_scale_val,
                               std::vector<float>& half_scales_storage) {
    auto interpreter = std::make_unique<::tflite::Interpreter>();
    auto* subgraphs = interpreter->primary_subgraph().GetSubgraphs();
    subgraphs->push_back(std::make_unique<::tflite::Subgraph>(
        /*error_reporter=*/nullptr, /*external_contexts=*/nullptr, subgraphs,
        /*resources=*/nullptr, /*resource_ids=*/nullptr,
        /*initialization_status_map=*/nullptr, /*subgraph_index=*/1));

    TfLiteQuantization no_quant{};
    no_quant.type = kTfLiteNoQuantization;

    auto make_affine_quant = [&]() {
      TfLiteQuantization q{};
      auto* aq = static_cast<TfLiteAffineQuantization*>(
          std::calloc(1, sizeof(TfLiteAffineQuantization)));
      aq->scale = TfLiteFloatArrayCreate(8);
      for (int i = 0; i < 8; ++i) aq->scale->data[i] = kScale;
      aq->zero_point = TfLiteIntArrayCreate(8);
      for (int i = 0; i < 8; ++i) aq->zero_point->data[i] = 0;
      aq->quantized_dimension = 0;
      q.type = kTfLiteAffineQuantization;
      q.params = aq;
      return q;
    };

    // Subgraph 0: x(0), w(1), y(2).
    ::tflite::Subgraph& main_sg = interpreter->primary_subgraph();
    EXPECT_EQ(main_sg.AddTensors(3), kTfLiteOk);
    EXPECT_EQ(main_sg.SetTensorParametersReadWrite(0, kTfLiteFloat32, "x",
                                                   {1, 2, 16}, no_quant),
              kTfLiteOk);
    EXPECT_EQ(main_sg.SetTensorParametersReadOnly(
                  1, kTfLiteInt2, "w", {8, 16}, make_affine_quant(),
                  reinterpret_cast<const char*>(packed_int2.data()),
                  packed_int2.size()),
              kTfLiteOk);
    EXPECT_EQ(main_sg.SetTensorParametersReadWrite(2, kTfLiteFloat32, "y",
                                                   {1, 2, 8}, no_quant),
              kTfLiteOk);

    // Subgraph 1: decomposition subgraph.
    ::tflite::Subgraph* decomp = interpreter->subgraph(1);
    EXPECT_EQ(decomp->AddTensors(centered ? 7 : 3), kTfLiteOk);
    EXPECT_EQ(decomp->SetInputs({0, 1}), kTfLiteOk);
    EXPECT_EQ(decomp->SetTensorParametersReadWrite(0, kTfLiteFloat32, "x",
                                                   {1, 2, 16}, no_quant),
              kTfLiteOk);
    EXPECT_EQ(decomp->SetTensorParametersReadOnly(
                  1, kTfLiteInt2, "w", {8, 16}, make_affine_quant(),
                  reinterpret_cast<const char*>(packed_int2.data()),
                  packed_int2.size()),
              kTfLiteOk);
    EXPECT_EQ(decomp->SetTensorParametersReadWrite(2, kTfLiteFloat32, "fc_out",
                                                   {1, 2, 8}, no_quant),
              kTfLiteOk);

    TfLiteRegistration fc_reg{};
    fc_reg.builtin_code = kTfLiteBuiltinFullyConnected;
    auto* fc_params = static_cast<TfLiteFullyConnectedParams*>(
        std::calloc(1, sizeof(TfLiteFullyConnectedParams)));
    fc_params->activation = kTfLiteActNone;
    EXPECT_EQ(decomp->AddNodeWithParameters({0, 1}, {2}, {}, nullptr, 0,
                                            fc_params, &fc_reg),
              kTfLiteOk);

    if (!centered) {
      EXPECT_EQ(decomp->SetOutputs({2}), kTfLiteOk);
      return interpreter;
    }

    half_scales_storage.assign(8, half_scale_val);
    EXPECT_EQ(decomp->SetTensorParametersReadOnly(
                  3, kTfLiteInt32, "axis", {1}, no_quant,
                  reinterpret_cast<const char*>(axis_data.data()),
                  axis_data.size() * sizeof(int32_t)),
              kTfLiteOk);
    EXPECT_EQ(decomp->SetTensorParametersReadWrite(4, kTfLiteFloat32, "sum",
                                                   {1, 2, 1}, no_quant),
              kTfLiteOk);
    EXPECT_EQ(decomp->SetTensorParametersReadOnly(
                  5, kTfLiteFloat32, "half_scales", {1, 1, 8}, no_quant,
                  reinterpret_cast<const char*>(half_scales_storage.data()),
                  half_scales_storage.size() * sizeof(float)),
              kTfLiteOk);
    EXPECT_EQ(decomp->SetTensorParametersReadWrite(6, kTfLiteFloat32, "mul",
                                                   {1, 2, 8}, no_quant),
              kTfLiteOk);
    EXPECT_EQ(decomp->AddTensors(1), kTfLiteOk);
    EXPECT_EQ(decomp->SetTensorParametersReadWrite(7, kTfLiteFloat32, "y",
                                                   {1, 2, 8}, no_quant),
              kTfLiteOk);
    EXPECT_EQ(decomp->SetOutputs({7}), kTfLiteOk);

    TfLiteRegistration sum_reg{};
    sum_reg.builtin_code = kTfLiteBuiltinSum;
    auto* sum_params = static_cast<TfLiteReducerParams*>(
        std::calloc(1, sizeof(TfLiteReducerParams)));
    sum_params->keep_dims = true;
    EXPECT_EQ(decomp->AddNodeWithParameters({0, 3}, {4}, {}, nullptr, 0,
                                            sum_params, &sum_reg),
              kTfLiteOk);

    TfLiteRegistration mul_reg{};
    mul_reg.builtin_code = kTfLiteBuiltinMul;
    auto* mul_params = static_cast<TfLiteMulParams*>(
        std::calloc(1, sizeof(TfLiteMulParams)));
    mul_params->activation = kTfLiteActNone;
    EXPECT_EQ(decomp->AddNodeWithParameters({4, 5}, {6}, {}, nullptr, 0,
                                            mul_params, &mul_reg),
              kTfLiteOk);

    TfLiteRegistration add_reg{};
    add_reg.builtin_code = kTfLiteBuiltinAdd;
    auto* add_params = static_cast<TfLiteAddParams*>(
        std::calloc(1, sizeof(TfLiteAddParams)));
    add_params->activation = kTfLiteActNone;
    EXPECT_EQ(decomp->AddNodeWithParameters({2, 6}, {7}, {}, nullptr, 0,
                                            add_params, &add_reg),
              kTfLiteOk);
    return interpreter;
  };

  // 1. Centered affine INT2: detected from decomposition tail and lowered with
  //    kReduceSum + kMul(0.5 * scale) + kAdd on both GraphFloat32 and IrModel.
  {
    std::vector<float> half_scales_storage;
    auto interpreter =
        build_interpreter(/*centered=*/true, /*half_scale_val=*/0.5f * kScale,
                          half_scales_storage);
    TfLiteContext* ctx = interpreter->primary_subgraph().context();
    TestNode test_node({0, 1}, 2, BuildAttrs("dynamic_int8"));
    test_node.params.subgraph_index = 1;
    TfLiteRegistration reg{};

    const absl::StatusOr<ResolvedRotatedLinearPlan> plan =
        ResolveRotatedLinearPlan(ctx->tensors, ctx->tensors_size,
                                 test_node.node,
                                 /*main_weight_is_external=*/false, ctx);
    ASSERT_OK(plan);
    EXPECT_TRUE(plan->weight.is_centered_affine_int2);
    // Host dequantization applies (q + 0.5) * scale = 1.5 * 0.25 = 0.375.
    EXPECT_THAT(ExtractRotatedLinearHostWeight(ctx->tensors, ctx->tensors_size,
                                               plan->weight),
                ::testing::Each(::testing::FloatEq(0.375f)));

    const auto expected_ops =
        ElementsAre(ToString(OperationType::kFullyConnectedInt2),
                    ToString(OperationType::kReduceSum),
                    ToString(OperationType::kMul),
                    ToString(OperationType::kAdd));

    RotatedLinearOperationParser parser;
    ASSERT_OK(parser.IsSupported(ctx, &test_node.node, &reg));
    GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    SharedConstTensorsMap shared_tensors;
    TensorIndexToExternalBufferIdMap external_buffer_ids = {{1, 42}};
    ObjectReader reader(&graph, ctx, &test_node.node, &tensor_to_value,
                        /*quant_conversion_map=*/nullptr,
                        /*tensor_to_buffer_id_map=*/nullptr,
                        &external_buffer_ids, &shared_tensors);
    parser.Parse(&test_node.node, &reg, &graph, &reader);
    ASSERT_THAT(OpTypes(graph), expected_ops);
    const auto* mul_param = std::get_if<LinearTensor>(
        &std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
             graph.nodes()[2]->operation.attributes)
             .param);
    ASSERT_NE(mul_param, nullptr);
    EXPECT_THAT(mul_param->data,
                ::testing::AllOf(::testing::SizeIs(8),
                                 ::testing::Each(::testing::FloatEq(0.125f))));

    auto ir_parsers = ir::GetCustomParsers();
    const auto& ir_parser = ir_parsers.at("odml.rotated_linear");
    ASSERT_OK(ir_parser.is_supported(ctx, &test_node.node, &reg));
    IrModel ir_model;
    absl::flat_hash_map<int, IrTensorId> tensor_map;
    tensor_map[0] =
        ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 16))->id;
    auto* w_ir = ir_model.add_tensor(DataType::kInt2, BHWC(8, 1, 1, 16));
    w_ir->buffer_source.is_shared = true;
    tensor_map[1] = w_ir->id;
    tensor_map[2] =
        ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 8))->id;
    ir::IrModelBuilderOptions ir_options;
    ir_parser.convert(*ctx, test_node.node, reg, tensor_map, ir_options,
                      ir_model);
    ASSERT_THAT(OpTypes(ir_model), expected_ops);
    const auto* ir_mul_param = std::get_if<LinearTensor>(
        &std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
             ir_model.ops()[2]->attr)
             .param);
    ASSERT_NE(ir_mul_param, nullptr);
    EXPECT_THAT(ir_mul_param->data,
                ::testing::AllOf(::testing::SizeIs(8),
                                 ::testing::Each(::testing::FloatEq(0.125f))));
  }

  // 2. Plain uncentered affine INT2: decomposition ends directly in FC, so no
  //    centered correction ops are emitted.
  {
    std::vector<float> half_scales_storage;
    auto interpreter =
        build_interpreter(/*centered=*/false, /*half_scale_val=*/0.0f,
                          half_scales_storage);
    TfLiteContext* ctx = interpreter->primary_subgraph().context();
    TestNode test_node({0, 1}, 2, BuildAttrs("dynamic_int8"));
    test_node.params.subgraph_index = 1;
    TfLiteRegistration reg{};

    const absl::StatusOr<ResolvedRotatedLinearPlan> plan =
        ResolveRotatedLinearPlan(ctx->tensors, ctx->tensors_size,
                                 test_node.node,
                                 /*main_weight_is_external=*/false, ctx);
    ASSERT_OK(plan);
    EXPECT_FALSE(plan->weight.is_centered_affine_int2);
    EXPECT_THAT(ExtractRotatedLinearHostWeight(ctx->tensors, ctx->tensors_size,
                                               plan->weight),
                ::testing::Each(::testing::FloatEq(0.25f)));

    RotatedLinearOperationParser parser;
    ASSERT_OK(parser.IsSupported(ctx, &test_node.node, &reg));
  }

  // 3. Mismatched half-scale constant in the ADD tail is declined.
  {
    std::vector<float> half_scales_storage;
    auto interpreter =
        build_interpreter(/*centered=*/true, /*half_scale_val=*/0.75f * kScale,
                          half_scales_storage);
    TfLiteContext* ctx = interpreter->primary_subgraph().context();
    TestNode test_node({0, 1}, 2, BuildAttrs("dynamic_int8"));
    test_node.params.subgraph_index = 1;
    TfLiteRegistration reg{};

    RotatedLinearOperationParser parser;
    EXPECT_THAT(parser.IsSupported(ctx, &test_node.node, &reg),
                StatusIs(absl::StatusCode::kUnimplemented));
    auto ir_parsers = ir::GetCustomParsers();
    EXPECT_THAT(
        ir_parsers.at("odml.rotated_linear").is_supported(ctx, &test_node.node,
                                                          &reg),
        StatusIs(absl::StatusCode::kUnimplemented));
  }
}

}  // namespace
}  // namespace litert::ml_drift
