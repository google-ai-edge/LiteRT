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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_TEST_MODEL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_TEST_MODEL_H_

// Test models with one odml.rotated_linear composite and its decomposition,
// written as a TFLite flatbuffer and loaded as LiteRT loads a model file, at
// small sizes. A Spec describes the composite as an exporter writes it; its
// hooks and the fields of its Body change single things of it for the tests
// of what the plugin declines.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/vendors/nvidia/tools/tflite_builder.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::rotated_linear_test {

using artifact::Builder;
using artifact::Shape;

// How a constant operand of the composite is quantized.
enum class Record {
  kNone,
  // One scale and one zero point per row (quantized dimension 0).
  kPerRow,
  kPerTensor,
  // INT4 only: an FP16 scale per row and block of 32 columns.
  kBlocksOf32,
  // INT2 only: per-row blockwise_v2 (block_size=0, FP32 scales [rows, 1],
  // FP32 zero_points [1, 1] = -0.5).
  kCenteredInt2Blockwise,
};

// A weight or a rotation factor.
struct Factor {
  tflite::TensorType type = tflite::TensorType_INT8;
  Record record = Record::kPerRow;
  // Row r has the scale `scale * (1 + r % 5)`: powers of two times small
  // integers, so that half a scale is exact.
  float scale = 0.015625f;
  int64_t zero_point = 0;
  int32_t quantized_dimension = 0;
  // Float zero point for kCenteredInt2Blockwise (defaults to -0.5f).
  float float_zero_point = -0.5f;
  // The packed codes (or float values) of the factor, where a test gives
  // them; else bytes of no meaning.
  std::vector<uint8_t> bytes;
  // The scale of each row (of the tensor, for a record per tensor), where a
  // test gives them in place of the pattern above.
  std::vector<float> scales;
};

inline Factor Int8PerRow() {
  return {tflite::TensorType_INT8, Record::kPerRow};
}
inline Factor Int4PerRow() {
  return {tflite::TensorType_INT4, Record::kPerRow};
}
inline Factor Int2PerRow() {
  return {tflite::TensorType_INT2, Record::kPerRow};
}
inline Factor Int2CenteredBlockwise() {
  return {tflite::TensorType_INT2, Record::kCenteredInt2Blockwise};
}
inline Factor Float32() { return {tflite::TensorType_FLOAT32, Record::kNone}; }
inline Factor Float16() { return {tflite::TensorType_FLOAT16, Record::kNone}; }

inline float RowScale(const Factor& factor, int row) {
  if (!factor.scales.empty()) {
    return factor.scales[factor.scales.size() == 1 ? 0 : row];
  }
  if (factor.record == Record::kPerTensor) {
    return factor.scale;
  }
  return factor.scale * static_cast<float>(1 + row % 5);
}

inline bool IsFloat(tflite::TensorType type) {
  return type == tflite::TensorType_FLOAT32 ||
         type == tflite::TensorType_FLOAT16;
}

// The bytes of `count` densely packed values of `type`.
inline size_t PackedBytes(tflite::TensorType type, size_t count) {
  switch (type) {
    case tflite::TensorType_FLOAT32:
    case tflite::TensorType_INT32:
      return count * 4;
    case tflite::TensorType_FLOAT16:
    case tflite::TensorType_INT16:
      return count * 2;
    case tflite::TensorType_INT4:
      return (count * 4 + 7) / 8;
    case tflite::TensorType_INT2:
      return (count * 2 + 7) / 8;
    default:
      return count;
  }
}

// The tensors of the main graph and of the body, by their index in each, -1
// for those the composite does not have.
struct Tensors {
  int32_t x = -1;
  int32_t weight = -1;
  int32_t bias = -1;
  int32_t rot_d = -1;
  int32_t rot_m = -1;
  int32_t y = -1;
};

// What the decomposition holds, where it differs from what an exporter
// writes for the composite.
struct Body {
  bool present = true;
  // The term of a centered weight: -1 as the weight requires (with an INT2
  // weight), 0 without, 1 with.
  int tail = -1;
  // asymmetric_quantize_inputs of every FULLY_CONNECTED: -1 as act_quant
  // has it, 0 false, 1 true.
  int asymmetric = -1;
  bool keep_num_dims = true;
  // The permutation of the two TRANSPOSE ops; empty swaps the last two
  // dimensions.
  std::vector<int32_t> perm;
  // The axis and the keep_dims of the term's SUM; the minimum is the last
  // axis.
  int32_t sum_axis = std::numeric_limits<int32_t>::min();
  bool sum_keep_dims = true;
  // The SUM reads x in place of the input of the product.
  bool sum_of_x = false;
  // The shape of the term's constant; empty is [1, .., 1, O].
  Shape half_scales_shape;
  // Changes the term's constant (0.5 times each row's scale).
  std::function<void(std::vector<float>&)> edit_half_scales;
  // The rot_d FULLY_CONNECTED reads a constant of its own.
  bool rot_d_from_constant = false;
  // The product has a bias constant that the composite does not have.
  bool stray_bias = false;
  // A second op reads the input of the product.
  bool extra_reader = false;
  // A RESHAPE to the same shape follows the product.
  bool extra_op = false;
  // The product reads x directly although the composite has a rotation.
  bool skip_rotation = false;
  // The operands of the term's ADD and of its MUL in the other order.
  bool swap_add = false;
  bool swap_mul = false;
  // No FULLY_CONNECTED reads its factor through a DEQUANTIZE.
  bool direct_factors = false;
  // Use rank-4 rotation FCs directly on [.., m, d] and [.., d, m] without
  // intermediate rank-2 RESHAPEs.
  bool rank4_rotation = false;
  // Called on the body when it is complete.
  std::function<void(Builder&, const Tensors&)> edit;
};

struct Spec {
  Shape x_shape = {1, 3, 64};
  tflite::TensorType x_type = tflite::TensorType_FLOAT32;
  int out_features = 16;
  Factor weight = Int4PerRow();
  // The codes (or values) of the weights of more composites of the main
  // graph, one each: they read the same x and the same optional operands as
  // the first, have its attributes and decomposition, and each gives a
  // result of its own.
  std::vector<std::vector<uint8_t>> more_weights;
  // The weight's columns, 0 for the last dimension of x.
  int weight_columns = 0;
  // The rotation: rot_d [d, d] if d is not 0, and rot_m [I / d, I / d].
  int d = 0;
  bool rot_m = false;
  Factor rot = Int8PerRow();
  // The codes and scales of rot_m, where a test gives them (`rot` gives the
  // type and record of both factors and the codes and scales of rot_d).
  std::vector<uint8_t> rot_m_bytes;
  std::vector<float> rot_m_scales;
  // The shapes of the rotation factors where they are not those.
  Shape rot_d_shape;
  Shape rot_m_shape;
  bool bias = false;
  tflite::TensorType bias_type = tflite::TensorType_FLOAT32;
  // The values of a FLOAT32 bias; zeros without.
  std::vector<float> bias_values;
  // The bias has this many values, 0 for out_features.
  int bias_size = 0;
  std::string act_quant = "dynamic_int8";
  // Absent when 0.
  float in_scale = 0.0f;
  float out_scale = 0.0f;
  // The order of the optional operands past the weight: 'b' the bias, 'd'
  // rot_d, 'm' rot_m.
  std::string order = "dmb";
  // The type and shape of y where they are not those of x with out_features.
  tflite::TensorType y_type = tflite::TensorType_FLOAT32;
  bool y_type_as_x = true;
  Shape y_shape;
  Body body;
  // Writes the attributes in place of those the fields above describe.
  std::function<void(flexbuffers::Builder*)> attrs;
  // Called on the main graph when the composite is in it: the composite is
  // its last operator.
  std::function<void(Builder&, const Tensors&)> edit;
};

// A loaded model, with the bytes it points into.
struct Model {
  std::string bytes;
  // Null if LiteRT did not load the bytes.
  std::unique_ptr<LiteRtModelT> model;

  bool ok() const { return model != nullptr; }
  LiteRtModel Get() const { return model.get(); }

  // The composite of the main graph (a null op if it has none).
  litert::compiler::Op Composite() const {
    const auto composites = Composites();
    return composites.empty() ? litert::compiler::Op() : composites.front();
  }

  // The composites of the main graph, in its order.
  std::vector<litert::compiler::Op> Composites() const {
    std::vector<litert::compiler::Op> composites;
    for (LiteRtOp op : model->Subgraph(0).Ops()) {
      if (op->OpCode() == kLiteRtOpCodeShloComposite) {
        composites.emplace_back(LrtGetCompilerContext(), op);
      }
    }
    return composites;
  }

  // The decomposition, the second subgraph.
  litert::compiler::Subgraph BodyGraph() const {
    return litert::compiler::Subgraph(LrtGetCompilerContext(),
                                      &model->Subgraph(1));
  }
};

namespace internal {

inline std::unique_ptr<tflite::QuantizationParametersT> MakeRecord(
    const Factor& factor, int rows) {
  auto quantization = std::make_unique<tflite::QuantizationParametersT>();
  if (factor.record == Record::kPerTensor) {
    quantization->scale = {RowScale(factor, 0)};
    quantization->zero_point = {factor.zero_point};
  } else {
    for (int row = 0; row < rows; ++row) {
      quantization->scale.push_back(RowScale(factor, row));
      quantization->zero_point.push_back(factor.zero_point);
    }
    quantization->quantized_dimension = factor.quantized_dimension;
  }
  return quantization;
}

// A constant [rows, columns] of `factor`'s type and record, with codes of no
// meaning.
inline int32_t AddFactor(Builder& b, const std::string& name,
                         const Factor& factor, int rows, int columns) {
  const size_t count = static_cast<size_t>(rows) * columns;
  std::vector<uint8_t> bytes(PackedBytes(factor.type, count));
  for (size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<uint8_t>(i * 37 + 11);
  }
  if (factor.bytes.size() == bytes.size()) {
    bytes = factor.bytes;
  }
  if (factor.record == Record::kBlocksOf32) {
    const std::vector<uint16_t> scales(
        static_cast<size_t>(rows) * (columns / 32), 0x3c00);  // 1.0
    const int32_t scales_tensor =
        b.Constant(name + "_scales", tflite::TensorType_FLOAT16,
                   {rows, columns / 32}, scales);
    const int32_t tensor =
        b.Constant(name, factor.type, {rows, columns}, bytes);
    tflite::BlockwiseQuantizationT blockwise;
    blockwise.scales = scales_tensor;
    blockwise.zero_points = -1;
    blockwise.block_size = 32;
    auto quantization = std::make_unique<tflite::QuantizationParametersT>();
    quantization->details.Set(std::move(blockwise));
    b.graph().tensors[tensor]->quantization = std::move(quantization);
    return tensor;
  }
  if (factor.record == Record::kCenteredInt2Blockwise) {
    std::vector<float> scales(static_cast<size_t>(rows));
    for (int row = 0; row < rows; ++row) {
      scales[row] = RowScale(factor, row);
    }
    const int32_t scales_tensor =
        b.ConstF32(name + "_scales", {rows, 1}, scales);
    const int32_t zp_tensor =
        b.ConstF32(name + "_zp", {1, 1}, {factor.float_zero_point});
    const int32_t tensor =
        b.Constant(name, factor.type, {rows, columns}, bytes);
    tflite::BlockwiseQuantizationT blockwise;
    blockwise.scales = scales_tensor;
    blockwise.zero_points = zp_tensor;
    blockwise.block_size = 0;
    auto quantization = std::make_unique<tflite::QuantizationParametersT>();
    quantization->details.Set(std::move(blockwise));
    b.graph().tensors[tensor]->quantization = std::move(quantization);
    return tensor;
  }
  const int32_t tensor = b.Constant(name, factor.type, {rows, columns}, bytes);
  if (factor.record != Record::kNone) {
    b.graph().tensors[tensor]->quantization = MakeRecord(factor, rows);
  }
  return tensor;
}

// The input of the body that stands for a factor of the composite: its type,
// shape and record, without data.
inline int32_t AddFactorInput(Builder& b, const std::string& name,
                              const Factor& factor, int rows, int columns) {
  const int32_t tensor = b.Input(b.Tensor(name, factor.type, {rows, columns}));
  if (factor.record == Record::kPerRow || factor.record == Record::kPerTensor) {
    b.graph().tensors[tensor]->quantization = MakeRecord(factor, rows);
  }
  return tensor;
}

// FULLY_CONNECTED of `x` by `factor` (and `bias` unless -1) into a float
// tensor of `shape`.
inline int32_t AddProduct(Builder& b, int32_t x, int32_t factor, int32_t bias,
                          const Shape& shape, bool asymmetric,
                          bool keep_num_dims) {
  const int32_t out =
      b.Tensor("product_" + std::to_string(b.graph().tensors.size()),
               b.graph().tensors[x]->type, shape);
  auto& op =
      b.Op(tflite::BuiltinOperator_FULLY_CONNECTED, {x, factor, bias}, {out});
  tflite::FullyConnectedOptionsT options;
  options.keep_num_dims = keep_num_dims;
  options.asymmetric_quantize_inputs = asymmetric;
  op.builtin_options.Set(options);
  return out;
}

inline int32_t Elements(const Shape& shape) {
  int32_t count = 1;
  for (const int32_t dim : shape) count *= dim;
  return count;
}

}  // namespace internal

// The model of `spec`, loaded: Model::ok() says whether LiteRT loaded it.
inline Model Build(const Spec& spec) {
  Builder b;
  const int features = spec.x_shape.empty() ? 1 : spec.x_shape.back();
  const int columns = spec.weight_columns != 0 ? spec.weight_columns : features;
  const int outputs = spec.out_features;
  const int d = spec.d;
  const int m = d != 0 ? features / d : 0;
  const Shape rot_d_shape =
      spec.rot_d_shape.empty() ? Shape{d, d} : spec.rot_d_shape;
  const Shape rot_m_shape =
      spec.rot_m_shape.empty() ? Shape{m, m} : spec.rot_m_shape;
  const int bias_size = spec.bias_size != 0 ? spec.bias_size : outputs;
  Factor rot_m_factor = spec.rot;
  rot_m_factor.bytes = spec.rot_m_bytes;
  rot_m_factor.scales = spec.rot_m_scales;
  Shape y_shape = spec.y_shape;
  if (y_shape.empty()) {
    y_shape = spec.x_shape;
    if (!y_shape.empty()) y_shape.back() = outputs;
  }
  const tflite::TensorType y_type =
      spec.y_type_as_x ? spec.x_type : spec.y_type;
  const bool dynamic_int8 = spec.act_quant == "dynamic_int8";
  const bool asymmetric =
      spec.body.asymmetric < 0 ? dynamic_int8 : spec.body.asymmetric != 0;

  // The main graph: the operands and the result.
  const int32_t main_graph = b.NewSubgraph("main");
  Tensors main;
  main.x = b.Input(b.Tensor("x", spec.x_type, spec.x_shape));
  main.weight = internal::AddFactor(b, "weight", spec.weight, outputs, columns);
  std::vector<int32_t> operands = {main.x, main.weight};
  int bias_index = -1;
  int rot_d_index = -1;
  int rot_m_index = -1;
  for (const char which : spec.order) {
    const int index = static_cast<int>(operands.size());
    if (which == 'b' && spec.bias) {
      std::vector<uint8_t> zeros(
          PackedBytes(spec.bias_type, static_cast<size_t>(bias_size)));
      if (spec.bias_values.size() * sizeof(float) == zeros.size()) {
        std::memcpy(zeros.data(), spec.bias_values.data(), zeros.size());
      }
      main.bias = b.Constant("bias", spec.bias_type, {bias_size}, zeros);
      operands.push_back(main.bias);
      bias_index = index;
    } else if (which == 'd' && d != 0) {
      main.rot_d = internal::AddFactor(b, "rot_d", spec.rot, rot_d_shape[0],
                                       rot_d_shape[1]);
      operands.push_back(main.rot_d);
      rot_d_index = index;
    } else if (which == 'm' && d != 0 && spec.rot_m) {
      main.rot_m = internal::AddFactor(b, "rot_m", rot_m_factor, rot_m_shape[0],
                                       rot_m_shape[1]);
      operands.push_back(main.rot_m);
      rot_m_index = index;
    }
  }
  main.y = b.Tensor("y", y_type, y_shape);

  // The decomposition, with the composite's operands as its inputs.
  int32_t body_graph = -1;
  if (spec.body.present) {
    body_graph = b.NewSubgraph("body");
    Tensors body;
    body.x = b.Input(b.Tensor("x", spec.x_type, spec.x_shape));
    body.weight =
        internal::AddFactorInput(b, "weight", spec.weight, outputs, columns);
    for (const char which : spec.order) {
      if (which == 'b' && spec.bias) {
        body.bias = b.Input(b.Tensor("bias", spec.bias_type, {bias_size}));
      } else if (which == 'd' && d != 0) {
        body.rot_d = internal::AddFactorInput(b, "rot_d", spec.rot,
                                              rot_d_shape[0], rot_d_shape[1]);
      } else if (which == 'm' && d != 0 && spec.rot_m) {
        body.rot_m = internal::AddFactorInput(b, "rot_m", rot_m_factor,
                                              rot_m_shape[0], rot_m_shape[1]);
      }
    }
    // A quantized factor of a product that does not quantize its input is
    // dequantized first.
    const auto factor_of = [&](int32_t operand, const Factor& factor) {
      return !IsFloat(factor.type) && !dynamic_int8 && !spec.body.direct_factors
                 ? b.Dequantize(operand)
                 : operand;
    };
    const int rows = internal::Elements(spec.x_shape) / features;
    Shape leading(spec.x_shape.begin(), spec.x_shape.end() - 1);
    const auto with = [&](std::initializer_list<int32_t> last) {
      Shape shape = leading;
      shape.insert(shape.end(), last);
      return shape;
    };
    const std::vector<int32_t> perm = [&] {
      if (!spec.body.perm.empty()) return spec.body.perm;
      std::vector<int32_t> swap(leading.size() + 2);
      for (size_t i = 0; i < swap.size(); ++i)
        swap[i] = static_cast<int32_t>(i);
      std::swap(swap[swap.size() - 2], swap[swap.size() - 1]);
      return swap;
    }();
    int32_t value = body.x;
    if (d != 0 && !spec.body.skip_rotation) {
      int32_t rot_d = factor_of(body.rot_d, spec.rot);
      if (spec.body.rot_d_from_constant) {
        rot_d = internal::AddFactor(b, "own_rot_d", spec.rot, d, d);
      }
      if (spec.body.rank4_rotation) {
        value = b.Reshape(value, with({m, d}));
        value = internal::AddProduct(b, value, rot_d, -1, with({m, d}),
                                     asymmetric, spec.body.keep_num_dims);
        if (spec.rot_m) {
          value = b.Transpose(value, perm, with({d, m}));
          value = internal::AddProduct(
              b, value, factor_of(body.rot_m, spec.rot), -1, with({d, m}),
              asymmetric, spec.body.keep_num_dims);
          value = b.Transpose(value, perm, with({m, d}));
        }
        value = b.Reshape(value, spec.x_shape);
      } else {
        value = b.Reshape(value, {rows * m, d});
        value = internal::AddProduct(b, value, rot_d, -1, {rows * m, d},
                                     asymmetric, spec.body.keep_num_dims);
        if (spec.rot_m) {
          value = b.Reshape(value, with({m, d}));
          value = b.Transpose(value, perm, with({d, m}));
          value = b.Reshape(value, {rows * d, m});
          value = internal::AddProduct(
              b, value, factor_of(body.rot_m, spec.rot), -1, {rows * d, m},
              asymmetric, spec.body.keep_num_dims);
          value = b.Reshape(value, with({d, m}));
          value = b.Transpose(value, perm, with({m, d}));
        }
        value = b.Reshape(value, spec.x_shape);
      }
    }
    if (spec.act_quant == "static_int8") {
      value = b.Dequantize(
          b.Quantize(value, tflite::TensorType_INT8, spec.in_scale, 0));
    }
    const int32_t product_input = value;
    int32_t bias = body.bias;
    if (spec.body.stray_bias) {
      bias = b.ConstF32("stray_bias", {outputs},
                        std::vector<float>(static_cast<size_t>(outputs), 0.0f));
    }
    value = internal::AddProduct(b, product_input,
                                 factor_of(body.weight, spec.weight), bias,
                                 y_shape, asymmetric, spec.body.keep_num_dims);
    if (spec.body.extra_reader) {
      b.Unary(tflite::BuiltinOperator_NEG, product_input, spec.x_type,
              spec.x_shape);
    }
    const bool tail =
        spec.body.tail < 0
            ? (spec.weight.type == tflite::TensorType_INT2 &&
               spec.weight.record != Record::kCenteredInt2Blockwise)
            : spec.body.tail != 0;
    if (tail) {
      std::vector<float> half_scales(static_cast<size_t>(outputs));
      for (int row = 0; row < outputs; ++row) {
        half_scales[row] = 0.5f * RowScale(spec.weight, row);
      }
      if (spec.body.edit_half_scales) spec.body.edit_half_scales(half_scales);
      Shape half_shape = spec.body.half_scales_shape;
      if (half_shape.empty()) {
        half_shape.assign(spec.x_shape.size(), 1);
        half_shape.back() = static_cast<int32_t>(half_scales.size());
      }
      const int32_t half = b.ConstF32("half_scales", half_shape, half_scales);
      const int32_t axis =
          spec.body.sum_axis == std::numeric_limits<int32_t>::min()
              ? static_cast<int32_t>(spec.x_shape.size()) - 1
              : spec.body.sum_axis;
      const int32_t sum =
          b.Reduce(tflite::BuiltinOperator_SUM,
                   spec.body.sum_of_x ? body.x : product_input, {axis},
                   spec.body.sum_keep_dims,
                   spec.body.sum_keep_dims ? with({1}) : leading);
      const int32_t term = spec.body.swap_mul ? b.MulF(half, sum, y_shape)
                                              : b.MulF(sum, half, y_shape);
      value = spec.body.swap_add ? b.AddF(term, value, y_shape)
                                 : b.AddF(value, term, y_shape);
    }
    if (spec.out_scale != 0.0f) {
      value = b.Dequantize(
          b.Quantize(value, tflite::TensorType_INT8, spec.out_scale, 0));
    }
    if (spec.body.extra_op) {
      value = b.Reshape(value, y_shape);
    }
    body.y = value;
    b.Output(value);
    if (spec.body.edit) spec.body.edit(b, body);
  }

  b.Select(main_graph);
  std::function<void(flexbuffers::Builder*)> attrs = spec.attrs;
  if (!attrs) {
    attrs = [&](flexbuffers::Builder* f) {
      f->String("act_quant", spec.act_quant);
      if (spec.in_scale != 0.0f) f->Float("in_scale", spec.in_scale);
      if (spec.out_scale != 0.0f) f->Float("out_scale", spec.out_scale);
      if (bias_index >= 0) f->Int("bias_idx", bias_index);
      if (rot_d_index >= 0) f->Int("rot_d_idx", rot_d_index);
      if (rot_m_index >= 0) f->Int("rot_m_idx", rot_m_index);
    };
  }
  b.Composite("odml.rotated_linear", body_graph, attrs, operands, {main.y});
  b.Output(main.y);
  if (spec.edit) spec.edit(b, main);
  for (size_t i = 0; i < spec.more_weights.size(); ++i) {
    Factor weight = spec.weight;
    weight.bytes = spec.more_weights[i];
    std::vector<int32_t> more_operands = operands;
    more_operands[1] = internal::AddFactor(b, "weight_" + std::to_string(i + 1),
                                           weight, outputs, columns);
    const int32_t y = b.Tensor("y_" + std::to_string(i + 1), y_type, y_shape);
    b.Composite("odml.rotated_linear", body_graph, attrs, more_operands, {y});
    b.Output(y);
  }

  Model model;
  model.bytes = b.Pack();
  auto loaded = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
  if (loaded.HasValue()) {
    model.model = std::move(*loaded);
  }
  return model;
}

// A top-level rank-4 two-stage plain FULLY_CONNECTED rotation chain:
//   RESHAPE [1, rows, m*d] -> [1, rows, m, d]
//   -> FULLY_CONNECTED(rot_d, keep_num_dims=true, asymmetric=false)
//   -> TRANSPOSE [0, 1, 3, 2] -> [1, rows, d, m]
//   -> FULLY_CONNECTED(rot_m, keep_num_dims=true, asymmetric=false)
//   -> TRANSPOSE [0, 1, 3, 2] -> [1, rows, m, d]
//   -> RESHAPE -> [1, rows, m*d].
inline Model BuildRank4PlainRotationChain(int rows, int d, int m,
                                          const Factor& rot_d,
                                          const Factor& rot_m) {
  Builder b;
  b.NewSubgraph("main");
  const int32_t x =
      b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, rows, m * d}));
  const int32_t rot_d_tensor = internal::AddFactor(b, "rot_d", rot_d, d, d);
  const int32_t rot_m_tensor = internal::AddFactor(b, "rot_m", rot_m, m, m);
  int32_t value = b.Reshape(x, {1, rows, m, d});
  value = internal::AddProduct(b, value, rot_d_tensor, /*bias=*/-1,
                               {1, rows, m, d}, /*asymmetric=*/false,
                               /*keep_num_dims=*/true);
  value = b.Transpose(value, {0, 1, 3, 2}, {1, rows, d, m});
  value = internal::AddProduct(b, value, rot_m_tensor, /*bias=*/-1,
                               {1, rows, d, m}, /*asymmetric=*/false,
                               /*keep_num_dims=*/true);
  value = b.Transpose(value, {0, 1, 3, 2}, {1, rows, m, d});
  value = b.Reshape(value, {1, rows, m * d});
  b.Output(value);

  Model model;
  model.bytes = b.Pack();
  auto loaded = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
  if (loaded.HasValue()) {
    model.model = std::move(*loaded);
  }
  return model;
}

}  // namespace litert::nvidia::rotated_linear_test

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_TEST_MODEL_H_
