# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structural tests of the layout pass (pure IR, nothing is lowered)."""

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import layout as layout_lib
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import layout
from litert.python.aot.vendors.apple_coreai.core.transforms import test_util
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
Layout = layout_lib.Layout
LayoutClass = registry_lib.LayoutClass
LayoutPlanner = options_lib.LayoutPlanner
LayoutPolicy = options_lib.LayoutPolicy
ModelBuilder = tflite_model_builder.ModelBuilder
OpCode = ir.OpCode

NHWC_TO_NCHW = (0, 3, 1, 2)
NCHW_TO_NHWC = (0, 2, 3, 1)

REGISTRY = test_util.make_registry()


def _options(**kwargs) -> CompilerOptions:
  return CompilerOptions(**kwargs)


def _conv_options(
    padding: int = schema_fb.Padding.VALID,
    stride: int = 1,
    activation: int = schema_fb.ActivationFunctionType.NONE,
) -> schema_fb.Conv2DOptionsT:
  options = schema_fb.Conv2DOptionsT()
  options.padding = padding
  options.strideH = stride
  options.strideW = stride
  options.dilationHFactor = 1
  options.dilationWFactor = 1
  options.fusedActivationFunction = activation
  return options


def _depthwise_options(multiplier: int = 1):
  options = schema_fb.DepthwiseConv2DOptionsT()
  options.padding = schema_fb.Padding.VALID
  options.strideH = 1
  options.strideW = 1
  options.dilationHFactor = 1
  options.dilationWFactor = 1
  options.depthMultiplier = multiplier
  return options


def _pool_options(size: int = 2) -> schema_fb.Pool2DOptionsT:
  options = schema_fb.Pool2DOptionsT()
  options.padding = schema_fb.Padding.VALID
  options.strideH = size
  options.strideW = size
  options.filterHeight = size
  options.filterWidth = size
  return options


def _reducer(keep_dims: bool) -> schema_fb.ReducerOptionsT:
  options = schema_fb.ReducerOptionsT()
  options.keepDims = keep_dims
  return options


def _concat(axis: int) -> schema_fb.ConcatenationOptionsT:
  options = schema_fb.ConcatenationOptionsT()
  options.axis = axis
  return options


def _weights(shape, seed=0) -> np.ndarray:
  return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _run(model: ir.Model, options: CompilerOptions, registry=REGISTRY):
  layout.layout_pass(model, options, registry)
  model.validate()
  return model.subgraph(0)


def _conv_model(*, activation=schema_fb.ActivationFunctionType.NONE):
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 8, 8, 3))
  w = builder.add_constant("w", _weights((4, 3, 3, 3)))
  b = builder.add_constant("b", np.arange(4, dtype=np.float32))
  y = builder.add_output("y", (1, 6, 6, 4))
  builder.add_operator(
      "CONV_2D", [x, w, b], [y], _conv_options(activation=activation)
  )
  return builder


def _branching_model() -> ModelBuilder:
  """x -> RELU -> r; r -> CONV -> y1; r -> RESHAPE -> y2."""
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 6, 6, 3))
  r = builder.add_tensor("r", (1, 6, 6, 3))
  w = builder.add_constant("w", _weights((2, 1, 1, 3)))
  y1 = builder.add_output("y1", (1, 6, 6, 2))
  shape = builder.add_constant("shape", np.array([1, 108], np.int32))
  y2 = builder.add_output("y2", (1, 108))
  builder.add_operator("RELU", [x], [r])
  builder.add_operator("CONV_2D", [r, w], [y1], _conv_options())
  builder.add_operator("RESHAPE", [r, shape], [y2])
  return builder


def _worked_example() -> ModelBuilder:
  """The old design doc's example: ADD -> RELU -> RESHAPE(rank 3) -> SOFTMAX."""
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 8, 8, 16))
  bias = builder.add_constant("b", np.linspace(-1, 1, 16, dtype=np.float32))
  added = builder.add_tensor("added", (1, 8, 8, 16))
  activated = builder.add_tensor("activated", (1, 8, 8, 16))
  shape = builder.add_constant("shape", np.array([1, 64, 16], np.int32))
  tokens = builder.add_tensor("tokens", (1, 64, 16))
  y = builder.add_output("y", (1, 64, 16))
  softmax = schema_fb.SoftmaxOptionsT()
  softmax.beta = 1.0
  builder.add_operator("ADD", [x, bias], [added], schema_fb.AddOptionsT())
  builder.add_operator("RELU", [added], [activated])
  builder.add_operator("RESHAPE", [activated, shape], [tokens])
  builder.add_operator("SOFTMAX", [tokens], [y], softmax)
  return builder


def _chain_between_convs() -> ModelBuilder:
  """x -> CONV -> ADD(bias) -> RELU -> CONV -> y."""
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 6, 6, 3))
  w1 = builder.add_constant("w1", _weights((4, 1, 1, 3), 1))
  a = builder.add_tensor("a", (1, 6, 6, 4))
  bias = builder.add_constant("bias", np.arange(4, dtype=np.float32))
  b = builder.add_tensor("b", (1, 6, 6, 4))
  c = builder.add_tensor("c", (1, 6, 6, 4))
  w2 = builder.add_constant("w2", _weights((2, 1, 1, 4), 2))
  y = builder.add_output("y", (1, 6, 6, 2))
  builder.add_operator("CONV_2D", [x, w1], [a], _conv_options())
  builder.add_operator("ADD", [a, bias], [b], schema_fb.AddOptionsT())
  builder.add_operator("RELU", [b], [c])
  builder.add_operator("CONV_2D", [c, w2], [y], _conv_options())
  return builder


def _diamond() -> ModelBuilder:
  """Two convolutions joined by ADD, then a pool and a MEAN."""
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 8, 8, 3))
  w1 = builder.add_constant("w1", _weights((4, 1, 1, 3), 3))
  w2 = builder.add_constant("w2", _weights((4, 3, 3, 3), 4))
  a = builder.add_tensor("a", (1, 8, 8, 4))
  p = builder.add_tensor("p", (1, 10, 10, 3))
  paddings = builder.add_constant(
      "paddings", np.array([[0, 0], [1, 1], [1, 1], [0, 0]], np.int32)
  )
  b = builder.add_tensor("b", (1, 8, 8, 4))
  s = builder.add_tensor("s", (1, 8, 8, 4))
  pooled = builder.add_tensor("pooled", (1, 4, 4, 4))
  axes = builder.add_constant("axes", np.array([1, 2], np.int32))
  y = builder.add_output("y", (1, 4))
  builder.add_operator("CONV_2D", [x, w1], [a], _conv_options())
  builder.add_operator("PAD", [x, paddings], [p])
  builder.add_operator("CONV_2D", [p, w2], [b], _conv_options())
  builder.add_operator("ADD", [a, b], [s], schema_fb.AddOptionsT())
  builder.add_operator("MAX_POOL_2D", [s], [pooled], _pool_options())
  builder.add_operator("MEAN", [pooled, axes], [y], _reducer(False))
  return builder


def _constant_computation() -> ModelBuilder:
  """x -> MAX_POOL -> ADD(ADD(c1, c2)) -> MAX_POOL -> y.

  The rank-four constant computation `ADD(c1, c2)` is not folded offline: it
  gets a runtime `TRANSPOSE` into the NCHW region.

  Returns:
    The `ModelBuilder`.
  """
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 4, 4, 3))
  a = builder.add_tensor("a", (1, 2, 2, 3))
  c1 = builder.add_constant("c1", _weights((1, 2, 2, 3), 5))
  c2 = builder.add_constant("c2", _weights((1, 2, 2, 3), 6))
  k = builder.add_tensor("k", (1, 2, 2, 3))
  s = builder.add_tensor("s", (1, 2, 2, 3))
  y = builder.add_output("y", (1, 1, 1, 3))
  builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
  builder.add_operator("ADD", [c1, c2], [k], schema_fb.AddOptionsT())
  builder.add_operator("ADD", [a, k], [s], schema_fb.AddOptionsT())
  builder.add_operator("MAX_POOL_2D", [s], [y], _pool_options())
  return builder


def _block_wise_dequantize(
    subgraph: ir.Subgraph, name: str, shape: tuple[int, ...], seed: int
) -> ir.Tensor:
  """Adds `DEQUANTIZE(w)` of a block-wise (block size 2) int8 constant `w`."""
  block_shape = (*shape[:-1], shape[-1] // 2)
  scales = subgraph.add_tensor(
      shape=block_shape,
      element_type=ElementType.FLOAT32,
      name=f"{name}_scales",
      weights=np.full(block_shape, 0.5, np.float32),
  )
  values = np.random.default_rng(seed).integers(-8, 8, shape, dtype=np.int8)
  w = subgraph.add_tensor(
      shape=shape, element_type=ElementType.INT8, name=name, weights=values
  )
  w.set_quantization(ir.BlockWiseQuantization(scales, None, 2))
  dequantized = subgraph.add_tensor(
      shape=shape, element_type=ElementType.FLOAT32, name=f"{name}_float"
  )
  subgraph.add_op(OpCode.DEQUANTIZE, [w], [dequantized])
  return dequantized


class _BlockWiseConstants:
  """x -> MAX_POOL -> ADD(DEQUANTIZE(k)) -> CONV(DEQUANTIZE(w)) -> y.

  Both constants are block-wise quantized, so neither is permuted offline:
  `k` gets a runtime `TRANSPOSE` into the NCHW region and `w` one into the
  CoreAI filter layout. Mimics `ModelBuilder.build`.
  """

  def build(self) -> ir.Model:
    model = ir.Model.create()
    subgraph = model.add_subgraph("main")
    x = subgraph.add_tensor(
        shape=(1, 4, 4, 4), element_type=ElementType.FLOAT32, name="x"
    )
    a = subgraph.add_tensor(
        shape=(1, 2, 2, 4), element_type=ElementType.FLOAT32, name="a"
    )
    s = subgraph.add_tensor(
        shape=(1, 2, 2, 4), element_type=ElementType.FLOAT32, name="s"
    )
    y = subgraph.add_tensor(
        shape=(1, 2, 2, 2), element_type=ElementType.FLOAT32, name="y"
    )
    subgraph.add_op(
        OpCode.MAX_POOL_2D, [x], [a], builtin_options=_pool_options()
    )
    k = _block_wise_dequantize(subgraph, "k", (1, 2, 2, 4), 7)
    subgraph.add_op(OpCode.ADD, [a, k], [s])
    w = _block_wise_dequantize(subgraph, "w", (2, 1, 1, 4), 8)
    subgraph.add_op(
        OpCode.CONV_2D, [s, w], [y], builtin_options=_conv_options()
    )
    subgraph.set_inputs([x])
    subgraph.set_outputs([y])
    return model


class SpatialTest(parameterized.TestCase):

  def test_conv2d_with_nhwc_ports(self):
    builder = _conv_model(activation=schema_fb.ActivationFunctionType.RELU6)
    model = builder.build()
    w = _weights((4, 3, 3, 3))
    subgraph = _run(model, _options())
    self.assertEqual(
        test_util.op_names(subgraph), ["TRANSPOSE", "CONV_2D", "TRANSPOSE"]
    )
    first, conv, last = subgraph.ops
    self.assertEqual(test_util.perm_of(first), NHWC_TO_NCHW)
    self.assertEqual(test_util.perm_of(last), NCHW_TO_NHWC)
    x, y = subgraph.inputs[0], subgraph.outputs[0]
    self.assertEqual(x.shape, (1, 8, 8, 3))
    self.assertEqual(y.shape, (1, 6, 6, 4))
    self.assertEqual(conv.inputs[0].shape, (1, 3, 8, 8))
    self.assertEqual(conv.outputs[0].shape, (1, 4, 6, 6))
    self.assertEqual(first.inputs[0], x)
    self.assertEqual(last.outputs[0], y)
    filter_tensor = conv.inputs[1]
    self.assertEqual(filter_tensor.shape, (4, 3, 3, 3))
    np.testing.assert_array_equal(
        test_util.weights(filter_tensor),
        np.transpose(w, layout.CONV_2D_FILTER_PERM),
    )
    np.testing.assert_array_equal(
        test_util.weights(conv.inputs[2]), np.arange(4)
    )
    options = test_util.options(conv)
    self.assertEqual(
        options.fusedActivationFunction,
        schema_fb.ActivationFunctionType.RELU6,
    )
    self.assertEqual(options.padding, schema_fb.Padding.VALID)
    self.assertTrue(layout.is_layout_ready(conv))
    # The original filter is gone.
    self.assertNotIn("w", [tensor.name for tensor in subgraph.tensors])

  def test_conv2d_with_nchw_ports_needs_no_transpose(self):
    model = _conv_model().build()
    subgraph = _run(model, _options(io_layout=LayoutPolicy.NCHW))
    self.assertEqual(test_util.op_names(subgraph), ["CONV_2D"])
    self.assertEqual(subgraph.inputs[0].shape, (1, 3, 8, 8))
    self.assertEqual(subgraph.outputs[0].shape, (1, 4, 6, 6))

  def test_depthwise_filter_and_per_channel_quantization(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 5, 5, 2))
    w = np.arange(1 * 3 * 3 * 4, dtype=np.int8).reshape(1, 3, 3, 4)
    scales = [0.5, 0.25, 0.125, 1.0]
    w_index = builder.add_constant(
        "w",
        w,
        quantization_parameters=tflite_model_builder.quantization(
            scales, 0, quantized_dimension=3
        ),
    )
    y = builder.add_output("y", (1, 3, 3, 4))
    builder.add_operator(
        "DEPTHWISE_CONV_2D", [x, w_index], [y], _depthwise_options(2)
    )
    subgraph = _run(builder.build(), _options())
    conv = test_util.ops_of(subgraph, OpCode.DEPTHWISE_CONV_2D)[0]
    filter_tensor = conv.inputs[1]
    self.assertEqual(filter_tensor.shape, (4, 1, 3, 3))
    self.assertEqual(filter_tensor.element_type, ElementType.INT8)
    np.testing.assert_array_equal(
        test_util.weights(filter_tensor),
        np.transpose(w, layout.DEPTHWISE_CONV_2D_FILTER_PERM),
    )
    quantization = filter_tensor.quantization
    self.assertIsInstance(quantization, ir.PerChannelQuantization)
    self.assertEqual(quantization.quantized_dimension, 0)
    np.testing.assert_array_equal(quantization.scales, scales)
    self.assertEqual(test_util.options(conv).depthMultiplier, 2)

  def test_transpose_conv(self):
    builder = ModelBuilder()
    output_shape = builder.add_constant(
        "output_shape", np.array([1, 8, 8, 2], np.int32)
    )
    w = np.arange(2 * 3 * 3 * 5, dtype=np.int8).reshape(2, 3, 3, 5)
    w_index = builder.add_constant(
        "w",
        w,
        quantization_parameters=tflite_model_builder.quantization(
            [0.1, 0.2], 0, quantized_dimension=0
        ),
    )
    x = builder.add_input("x", (1, 6, 6, 5))
    bias = builder.add_constant("bias", np.ones(2, np.float32))
    y = builder.add_output("y", (1, 8, 8, 2))
    options = schema_fb.TransposeConvOptionsT()
    options.padding = schema_fb.Padding.VALID
    options.strideH = 1
    options.strideW = 1
    builder.add_operator(
        "TRANSPOSE_CONV", [output_shape, w_index, x, bias], [y], options
    )
    subgraph = _run(builder.build(), _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "TRANSPOSE_CONV", "TRANSPOSE"],
    )
    conv = subgraph.ops[1]
    np.testing.assert_array_equal(
        test_util.weights(conv.inputs[0]), [1, 2, 8, 8]
    )
    self.assertEqual(conv.inputs[1].shape, (5, 2, 3, 3))
    np.testing.assert_array_equal(
        test_util.weights(conv.inputs[1]),
        np.transpose(w, layout.TRANSPOSE_CONV_FILTER_PERM),
    )
    self.assertEqual(test_util.quantized_dimension(conv.inputs[1]), 1)
    self.assertEqual(conv.inputs[2].shape, (1, 5, 6, 6))
    self.assertEqual(conv.outputs[0].shape, (1, 2, 8, 8))
    np.testing.assert_array_equal(test_util.weights(conv.inputs[3]), np.ones(2))

  def test_transpose_conv_rejects_runtime_output_shape(self):
    builder = ModelBuilder()
    output_shape = builder.add_input("s", (4,), ElementType.INT32)
    w = builder.add_constant("w", _weights((2, 3, 3, 5)))
    x = builder.add_input("x", (1, 6, 6, 5))
    y = builder.add_output("y", (1, 8, 8, 2))
    options = schema_fb.TransposeConvOptionsT()
    options.padding = schema_fb.Padding.VALID
    options.strideH = options.strideW = 1
    builder.add_operator("TRANSPOSE_CONV", [output_shape, w, x], [y], options)
    with self.assertRaisesRegex(layout.LayoutError, "constant rank-one shape"):
      layout.layout_pass(builder.build(), _options(), REGISTRY)

  def test_weights_behind_dequantize_are_permuted_at_the_constant(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    w = np.arange(2 * 1 * 1 * 3, dtype=np.int8).reshape(2, 1, 1, 3)
    w_index = builder.add_constant(
        "w",
        w,
        quantization_parameters=tflite_model_builder.quantization(
            [0.5, 2.0], 0, quantized_dimension=0
        ),
    )
    wf = builder.add_tensor("wf", (2, 1, 1, 3))
    y = builder.add_output("y", (1, 4, 4, 2))
    builder.add_operator("DEQUANTIZE", [w_index], [wf])
    builder.add_operator("CONV_2D", [x, wf], [y], _conv_options())
    subgraph = _run(builder.build(), _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        ["DEQUANTIZE", "TRANSPOSE", "CONV_2D", "TRANSPOSE"],
    )
    dequantize = subgraph.ops[0]
    conv = test_util.ops_of(subgraph, OpCode.CONV_2D)[0]
    self.assertEqual(conv.inputs[1], dequantize.outputs[0])
    self.assertEqual(dequantize.outputs[0].shape, (2, 3, 1, 1))
    constant = dequantize.inputs[0]
    self.assertEqual(constant.element_type, ElementType.INT8)
    np.testing.assert_array_equal(
        test_util.weights(constant), np.transpose(w, layout.CONV_2D_FILTER_PERM)
    )
    self.assertEqual(test_util.quantized_dimension(constant), 0)
    names = [tensor.name for tensor in subgraph.tensors]
    self.assertNotIn("w", names)
    self.assertNotIn("wf", names)

  def test_block_wise_weights_get_a_transpose_after_dequantize(self):
    model = ir.Model.create()
    subgraph = model.add_subgraph("main")
    x = subgraph.add_tensor(
        shape=(1, 4, 4, 4), element_type=ElementType.FLOAT32, name="x"
    )
    scales = subgraph.add_tensor(
        shape=(2, 1, 1, 2),
        element_type=ElementType.FLOAT32,
        name="scales",
        weights=np.full((2, 1, 1, 2), 0.5, np.float32),
    )
    w_values = np.arange(2 * 4, dtype=np.int8).reshape(2, 1, 1, 4)
    w = subgraph.add_tensor(
        shape=(2, 1, 1, 4),
        element_type=ElementType.INT8,
        name="w",
        weights=w_values,
    )
    w.set_quantization(ir.BlockWiseQuantization(scales, None, 2))
    wf = subgraph.add_tensor(
        shape=(2, 1, 1, 4), element_type=ElementType.FLOAT32, name="wf"
    )
    y = subgraph.add_tensor(
        shape=(1, 4, 4, 2), element_type=ElementType.FLOAT32, name="y"
    )
    subgraph.add_op(OpCode.DEQUANTIZE, [w], [wf])
    subgraph.add_op(
        OpCode.CONV_2D, [x, wf], [y], builtin_options=_conv_options()
    )
    subgraph.set_inputs([x])
    subgraph.set_outputs([y])
    subgraph = _run(model, _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "DEQUANTIZE", "TRANSPOSE", "CONV_2D", "TRANSPOSE"],
    )
    conv = test_util.ops_of(subgraph, OpCode.CONV_2D)[0]
    weight_transpose = test_util.producer(conv.inputs[1])
    self.assertEqual(weight_transpose.code, OpCode.TRANSPOSE)
    self.assertEqual(
        test_util.perm_of(weight_transpose), layout.CONV_2D_FILTER_PERM
    )
    self.assertEqual(weight_transpose.inputs[0], wf)
    self.assertEqual(conv.inputs[1].shape, (2, 4, 1, 1))
    # The compressed constant is untouched.
    self.assertEqual(w.shape, (2, 1, 1, 4))
    self.assertIsInstance(w.quantization, ir.BlockWiseQuantization)

  def test_block_wise_weights_without_dequantize_are_rejected(self):
    model = ir.Model.create()
    subgraph = model.add_subgraph("main")
    x = subgraph.add_tensor(
        shape=(1, 4, 4, 4), element_type=ElementType.FLOAT32, name="x"
    )
    scales = subgraph.add_tensor(
        shape=(2, 1, 1, 2),
        element_type=ElementType.FLOAT32,
        name="scales",
        weights=np.full((2, 1, 1, 2), 0.5, np.float32),
    )
    w = subgraph.add_tensor(
        shape=(2, 1, 1, 4),
        element_type=ElementType.INT8,
        name="w",
        weights=np.zeros((2, 1, 1, 4), np.int8),
    )
    w.set_quantization(ir.BlockWiseQuantization(scales, None, 2))
    y = subgraph.add_tensor(
        shape=(1, 4, 4, 2), element_type=ElementType.FLOAT32, name="y"
    )
    subgraph.add_op(
        OpCode.CONV_2D, [x, w], [y], builtin_options=_conv_options()
    )
    subgraph.set_inputs([x])
    subgraph.set_outputs([y])
    with self.assertRaisesRegex(layout.LayoutError, "block-wise"):
      layout.layout_pass(model, _options(), REGISTRY)

  def test_runtime_weights_get_a_transpose(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    w = builder.add_input("w", (2, 1, 1, 3))
    y = builder.add_output("y", (1, 4, 4, 2))
    builder.add_operator("CONV_2D", [x, w], [y], _conv_options())
    subgraph = _run(builder.build(), _options())
    conv = test_util.ops_of(subgraph, OpCode.CONV_2D)[0]
    transpose = test_util.producer(conv.inputs[1])
    self.assertEqual(transpose.inputs[0], subgraph.inputs[1])
    self.assertEqual(test_util.perm_of(transpose), layout.CONV_2D_FILTER_PERM)
    self.assertEqual(conv.inputs[1].shape, (2, 3, 1, 1))

  def test_shared_weight_is_permuted_once(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    w = builder.add_constant("w", _weights((3, 1, 1, 3)))
    a = builder.add_tensor("a", (1, 4, 4, 3))
    y = builder.add_output("y", (1, 4, 4, 3))
    builder.add_operator("CONV_2D", [x, w], [a], _conv_options())
    builder.add_operator("CONV_2D", [a, w], [y], _conv_options())
    subgraph = _run(builder.build(), _options())
    first, second = test_util.ops_of(subgraph, OpCode.CONV_2D)
    self.assertEqual(first.inputs[1], second.inputs[1])
    self.assertEqual(first.outputs[0], second.inputs[0])
    self.assertEqual(test_util.count_ops(subgraph, OpCode.TRANSPOSE), 2)

  def test_weight_also_used_elsewhere_is_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 1, 1, 3))
    w = builder.add_constant("w", _weights((3, 1, 1, 3)))
    y = builder.add_output("y", (1, 1, 1, 3))
    z = builder.add_output("z", (3, 1, 1, 3))
    builder.add_operator("CONV_2D", [x, w], [y], _conv_options())
    builder.add_operator("RELU", [w], [z])
    subgraph = _run(builder.build(), _options())
    relu = test_util.ops_of(subgraph, OpCode.RELU)[0]
    self.assertEqual(relu.inputs[0].name, "w")
    self.assertEqual(relu.inputs[0].shape, (3, 1, 1, 3))

  def test_pool_resize_and_depth_to_space_are_nchw(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    pooled = builder.add_tensor("pooled", (1, 4, 4, 4))
    size = builder.add_constant("size", np.array([8, 8], np.int32))
    resized = builder.add_tensor("resized", (1, 8, 8, 4))
    y = builder.add_output("y", (1, 16, 16, 1))
    builder.add_operator("AVERAGE_POOL_2D", [x], [pooled], _pool_options())
    builder.add_operator(
        "RESIZE_BILINEAR",
        [pooled, size],
        [resized],
        schema_fb.ResizeBilinearOptionsT(),
    )
    d2s = schema_fb.DepthToSpaceOptionsT()
    d2s.blockSize = 2
    builder.add_operator("DEPTH_TO_SPACE", [resized], [y], d2s)
    subgraph = _run(builder.build(), _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        [
            "TRANSPOSE",
            "AVERAGE_POOL_2D",
            "RESIZE_BILINEAR",
            "DEPTH_TO_SPACE",
            "TRANSPOSE",
        ],
    )
    pool, resize, d2s_op = subgraph.ops[1:4]
    self.assertEqual(pool.outputs[0].shape, (1, 4, 4, 4))
    self.assertEqual(resize.inputs[0], pool.outputs[0])
    np.testing.assert_array_equal(test_util.weights(resize.inputs[1]), [8, 8])
    self.assertEqual(resize.outputs[0].shape, (1, 4, 8, 8))
    self.assertEqual(d2s_op.outputs[0].shape, (1, 1, 16, 16))

  def test_spatial_operator_needs_rank_four(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (8, 8, 3))
    y = builder.add_output("y", (4, 4, 3))
    builder.add_operator("MAX_POOL_2D", [x], [y], _pool_options())
    with self.assertRaisesRegex(layout.LayoutError, "not rank four"):
      layout.layout_pass(builder.build(), _options(), REGISTRY)

  def test_spatial_operator_needs_nhwc_declaration(self):
    with self.assertRaisesRegex(layout.LayoutError, "declared NCHW"):
      layout.layout_pass(
          _conv_model().build(),
          _options(source_activation_layout=Layout.NCHW),
          REGISTRY,
      )


class PlannerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("cost", LayoutPlanner.COST, [False, False, False, False], 0),
      ("greedy", LayoutPlanner.GREEDY, [True, True, False, False], 2),
  )
  def test_worked_example(self, planner, converted, transposes):
    model = _worked_example().build()
    options = _options(layout_planner=planner)
    plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
    self.assertEqual(list(plan.converted), converted, plan.describe())
    self.assertEqual(plan.predicted_transposes, transposes, plan.describe())
    subgraph = _run(model, options)
    self.assertEqual(
        test_util.count_ops(subgraph, OpCode.TRANSPOSE), transposes
    )
    if planner is LayoutPlanner.GREEDY:
      add = test_util.ops_of(subgraph, OpCode.ADD)[0]
      # The broadcast bias constant is reshaped and permuted offline.
      self.assertEqual(add.inputs[1].shape, (1, 16, 1, 1))
      np.testing.assert_array_equal(
          test_util.weights(add.inputs[1]).reshape(-1),
          np.linspace(-1, 1, 16, dtype=np.float32),
      )

  def test_describe(self):
    model = _worked_example().build()
    plan = layout.plan_layouts(
        model.subgraph(0),
        _options(layout_planner=LayoutPlanner.GREEDY),
        REGISTRY,
    )
    self.assertEqual(
        plan.describe().splitlines(),
        [
            (
                "Layout plan (greedy planner, target NCHW): 2 of 4"
                " operator(s) in NCHW, 2 predicted transpose(s)"
            ),
            "  #0 ADD: NCHW (agnostic, feasible)",
            "  #1 RELU: NCHW (agnostic, feasible)",
            "  #2 RESHAPE: source (opaque, infeasible)",
            "  #3 SOFTMAX: source (opaque, infeasible)",
            "  transpose 'x': NHWC -> NCHW (#0 ADD)",
            "  transpose 'activated': NCHW -> NHWC (#2 RESHAPE)",
        ],
    )

  @parameterized.named_parameters(
      ("cost", LayoutPlanner.COST), ("greedy", LayoutPlanner.GREEDY)
  )
  def test_chain_between_convolutions_converts_as_a_whole(self, planner):
    model = _chain_between_convs().build()
    subgraph = _run(model, _options(layout_planner=planner))
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "CONV_2D", "ADD", "RELU", "CONV_2D", "TRANSPOSE"],
    )
    add = test_util.ops_of(subgraph, OpCode.ADD)[0]
    self.assertEqual(add.inputs[0].shape, (1, 4, 6, 6))
    self.assertEqual(add.inputs[1].shape, (1, 4, 1, 1))
    self.assertTrue(layout.is_layout_ready(add))

  def test_preserve_wraps_each_spatial_island(self):
    model = _chain_between_convs().build()
    subgraph = _run(model, _options(activation_layout=LayoutPolicy.PRESERVE))
    self.assertEqual(
        test_util.op_names(subgraph),
        [
            "TRANSPOSE",
            "CONV_2D",
            "TRANSPOSE",
            "ADD",
            "RELU",
            "TRANSPOSE",
            "CONV_2D",
            "TRANSPOSE",
        ],
    )
    add = test_util.ops_of(subgraph, OpCode.ADD)[0]
    self.assertEqual(add.inputs[0].shape, (1, 6, 6, 4))
    self.assertFalse(layout.is_layout_ready(add))

  def test_adjacent_spatial_operators_need_no_transposes(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 2))
    a = builder.add_tensor("a", (1, 4, 4, 2))
    y = builder.add_output("y", (1, 2, 2, 2))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("AVERAGE_POOL_2D", [a], [y], _pool_options())
    for policy in LayoutPolicy:
      with self.subTest(policy.value):
        subgraph = _run(builder.build(), _options(activation_layout=policy))
        self.assertEqual(
            test_util.op_names(subgraph),
            ["TRANSPOSE", "MAX_POOL_2D", "AVERAGE_POOL_2D", "TRANSPOSE"],
        )

  def test_cost_beats_greedy_on_a_branching_graph(self):
    counts = {}
    for planner in LayoutPlanner:
      model = _branching_model().build()
      options = _options(layout_planner=planner)
      plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
      subgraph = _run(model, options)
      counts[planner] = test_util.count_ops(subgraph, OpCode.TRANSPOSE)
      self.assertEqual(plan.predicted_transposes, counts[planner])
    # Greedy converts RELU, so `r` must also go back to NHWC for the RESHAPE;
    # the cost planner leaves RELU alone and converts `r` once for the CONV.
    self.assertEqual(counts, {LayoutPlanner.COST: 2, LayoutPlanner.GREEDY: 3})

  def test_one_by_one_spatial_fanin_into_concatenation_is_not_inflated(self):
    builder = ModelBuilder()
    inputs = [builder.add_input(f"x{i}", (1, 1, 1, 8)) for i in range(4)]
    joined = builder.add_tensor("joined", (1, 1, 1, 32))
    w = builder.add_constant("w", _weights((16, 1, 1, 32)))
    y = builder.add_output("y", (1, 1, 1, 16))
    builder.add_operator("CONCATENATION", inputs, [joined], _concat(3))
    builder.add_operator("CONV_2D", [joined, w], [y], _conv_options())
    counts = {}
    for planner in LayoutPlanner:
      model = builder.build()
      options = _options(layout_planner=planner)
      plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
      subgraph = _run(model, options)
      counts[planner] = test_util.count_ops(subgraph, OpCode.TRANSPOSE)
      self.assertEqual(plan.predicted_transposes, counts[planner])
    # Converting CONCATENATION would require 4 input transposes; keeping it in
    # NHWC requires only 1 transpose on `joined` (+ 1 on the output `y`).
    self.assertEqual(counts, {LayoutPlanner.COST: 2, LayoutPlanner.GREEDY: 5})

  def test_tail_after_spatial_operator_converts_on_tie(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    a = builder.add_tensor("a", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("RELU", [a], [y])
    model = builder.build()
    plan = layout.plan_layouts(model.subgraph(0), _options(), REGISTRY)
    self.assertEqual(plan.converted, (True, True))
    subgraph = _run(model, _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "MAX_POOL_2D", "RELU", "TRANSPOSE"],
    )

  def test_spatial_next_to_opaque_operators_shares_one_conversion(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    a = builder.add_tensor("a", (1, 2, 2, 3))
    shape = builder.add_constant("shape", np.array([1, 12], np.int32))
    flat = builder.add_output("flat", (1, 12))
    kept = builder.add_output("kept", (1, 2, 2, 3))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("RESHAPE", [a, shape], [flat])
    builder.add_operator("OpaqueOp", [a], [kept])
    subgraph = _run(builder.build(), _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "MAX_POOL_2D", "TRANSPOSE", "RESHAPE", "OpaqueOp"],
    )
    back = subgraph.ops[2]
    self.assertEqual(subgraph.ops[3].inputs[0], back.outputs[0])
    self.assertEqual(subgraph.ops[4].inputs[0], back.outputs[0])
    self.assertEqual(back.outputs[0].shape, (1, 2, 2, 3))

  @parameterized.named_parameters(
      ("cost", LayoutPlanner.COST), ("greedy", LayoutPlanner.GREEDY)
  )
  def test_nchw_ports_seed_conversion_without_spatial_operators(self, planner):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3, 3, 4))
    bias = builder.add_input("bias", (4,))
    a = builder.add_tensor("a", (2, 3, 3, 4))
    y = builder.add_output("y", (2, 3, 3, 4))
    builder.add_operator("ADD", [x, bias], [a], schema_fb.AddOptionsT())
    builder.add_operator("RELU", [a], [y])
    subgraph = _run(
        builder.build(),
        _options(io_layout=LayoutPolicy.NCHW, layout_planner=planner),
    )
    # The rank-one bias becomes [1, 4, 1, 1] with a free RESHAPE.
    self.assertEqual(test_util.op_names(subgraph), ["RESHAPE", "ADD", "RELU"])
    reshape = subgraph.ops[0]
    self.assertEqual(reshape.outputs[0].shape, (1, 4, 1, 1))
    self.assertEqual(list(test_util.options(reshape).newShape), [1, 4, 1, 1])
    self.assertEqual(subgraph.inputs[0].shape, (2, 4, 3, 3))
    self.assertEqual(subgraph.outputs[0].shape, (2, 4, 3, 3))

  def test_nchw_ports_with_preserve_transpose_at_the_ports(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("RELU", [x], [y])
    subgraph = _run(
        builder.build(),
        _options(
            io_layout=LayoutPolicy.NCHW,
            activation_layout=LayoutPolicy.PRESERVE,
        ),
    )
    self.assertEqual(
        test_util.op_names(subgraph), ["TRANSPOSE", "RELU", "TRANSPOSE"]
    )
    self.assertEqual(test_util.perm_of(subgraph.ops[0]), NCHW_TO_NHWC)
    self.assertEqual(test_util.perm_of(subgraph.ops[2]), NHWC_TO_NCHW)
    self.assertEqual(subgraph.inputs[0].shape, (1, 3, 2, 2))
    self.assertEqual(subgraph.outputs[0].shape, (1, 3, 2, 2))
    self.assertEqual(subgraph.ops[1].outputs[0].shape, (1, 2, 2, 3))

  def test_lower_rank_runtime_operand_is_reshaped_and_transposed(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    b = builder.add_input("b", (2, 3))
    a = builder.add_tensor("a", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("ADD", [a, b], [y], schema_fb.AddOptionsT())
    model = builder.build()
    options = _options(layout_planner=LayoutPlanner.GREEDY)
    plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
    subgraph = _run(model, options)
    add = test_util.ops_of(subgraph, OpCode.ADD)[0]
    operand = add.inputs[1]
    self.assertEqual(operand.shape, (1, 3, 1, 2))
    transpose = test_util.producer(operand)
    self.assertEqual(transpose.code, OpCode.TRANSPOSE)
    reshape = test_util.producer(transpose.inputs[0])
    self.assertEqual(reshape.code, OpCode.RESHAPE)
    self.assertEqual(reshape.outputs[0].shape, (1, 1, 2, 3))
    self.assertEqual(plan.predicted_transposes, 3)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.TRANSPOSE), 3)


class AxisTest(parameterized.TestCase):

  def test_concatenation_axis_follows_the_layout(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 2))
    a = builder.add_tensor("a", (1, 2, 2, 2))
    b = builder.add_tensor("b", (1, 2, 2, 2))
    c = builder.add_tensor("c", (1, 2, 2, 4))
    y = builder.add_output("y", (1, 1, 1, 4))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("AVERAGE_POOL_2D", [x], [b], _pool_options())
    builder.add_operator("CONCATENATION", [a, b], [c], _concat(-1))
    builder.add_operator("MAX_POOL_2D", [c], [y], _pool_options())
    subgraph = _run(builder.build(), _options())
    concat = test_util.ops_of(subgraph, OpCode.CONCATENATION)[0]
    self.assertEqual(test_util.options(concat).axis, 1)
    self.assertEqual(concat.outputs[0].shape, (1, 4, 2, 2))
    self.assertEqual(test_util.count_ops(subgraph, OpCode.TRANSPOSE), 2)

  def test_reduction_restores_the_axis_order(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 5, 3))
    axes = builder.add_constant("axes", np.array([1], np.int32))
    y = builder.add_output("y", (1, 5, 3))
    builder.add_operator("MEAN", [x, axes], [y], _reducer(False))
    model = builder.build()
    options = _options(io_layout=LayoutPolicy.NCHW)
    plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
    self.assertEqual(plan.converted, (True,))
    self.assertEqual(plan.predicted_transposes, 1)
    self.assertIn("axis order restore", plan.conversions[0])
    subgraph = _run(model, options)
    self.assertEqual(test_util.op_names(subgraph), ["MEAN", "TRANSPOSE"])
    mean, restore = subgraph.ops
    np.testing.assert_array_equal(test_util.weights(mean.inputs[1]), [2])
    self.assertEqual(mean.outputs[0].shape, (1, 3, 5))
    self.assertEqual(test_util.perm_of(restore), (0, 2, 1))
    self.assertEqual(restore.outputs[0], subgraph.outputs[0])
    self.assertEqual(subgraph.outputs[0].shape, (1, 5, 3))

  def test_reduction_over_spatial_axes_needs_no_restore(self):
    subgraph = _run(_diamond().build(), _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        [
            "TRANSPOSE",
            "CONV_2D",
            "PAD",
            "CONV_2D",
            "ADD",
            "MAX_POOL_2D",
            "MEAN",
        ],
    )
    pad = test_util.ops_of(subgraph, OpCode.PAD)[0]
    np.testing.assert_array_equal(
        test_util.weights(pad.inputs[1]), [[0, 0], [0, 0], [1, 1], [1, 1]]
    )
    mean = test_util.ops_of(subgraph, OpCode.MEAN)[0]
    np.testing.assert_array_equal(test_util.weights(mean.inputs[1]), [2, 3])
    self.assertEqual(mean.outputs[0].shape, (1, 4))

  def test_runtime_axis_makes_a_boundary(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    axes = builder.add_input("axes", (1,), ElementType.INT32)
    a = builder.add_tensor("a", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 2, 2, 1))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("SUM", [a, axes], [y], _reducer(True))
    model = builder.build()
    plan = layout.plan_layouts(model.subgraph(0), _options(), REGISTRY)
    self.assertFalse(plan.decisions[1].feasible)
    self.assertIn("not a constant", str(plan.decisions[1].reason))
    subgraph = _run(model, _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "MAX_POOL_2D", "TRANSPOSE", "SUM"],
    )
    self.assertEqual(subgraph.ops[3].inputs[1], subgraph.inputs[1])

  def test_axis_operator_without_remap_is_a_boundary(self):
    registry = test_util.make_registry(
        SQUEEZE=registry_lib.OpRegistration(
            test_util.must_not_lower, layout_class=LayoutClass.AXIS
        )
    )
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    y = builder.add_output("y", (4, 4, 3))
    builder.add_operator("SQUEEZE", [x], [y], schema_fb.SqueezeOptionsT())
    plan = layout.plan_layouts(
        builder.build().subgraph(0), _options(), registry
    )
    self.assertEqual(plan.decisions[0].reason, "no axis remap")

  def test_registration_remap_overrides_the_builtin(self):
    calls = []

    def apply(op, perm):
      calls.append((op.name, perm))

    remap = registry_lib.AxisRemap(check=lambda op: None, apply=apply)
    registry = test_util.make_registry(
        MyAxisOp=registry_lib.OpRegistration(
            test_util.must_not_lower,
            layout_class=LayoutClass.AXIS,
            axis_remap=remap,
        )
    )
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    a = builder.add_tensor("a", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("MyAxisOp", [a], [y])
    subgraph = _run(builder.build(), _options(), registry)
    self.assertEqual(calls, [("CUSTOM", NHWC_TO_NCHW)])
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "MAX_POOL_2D", "MyAxisOp", "TRANSPOSE"],
    )


class QuantizedActivationTest(googletest.TestCase):

  def test_transpose_of_quantized_port_keeps_its_quantization(self):
    builder = ModelBuilder()
    q = tflite_model_builder.quantization(0.5, 3)
    x = builder.add_input(
        "x", (1, 4, 4, 3), ElementType.INT8, quantization_parameters=q
    )
    xf = builder.add_tensor("xf", (1, 4, 4, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("DEQUANTIZE", [x], [xf])
    builder.add_operator("MAX_POOL_2D", [xf], [y], _pool_options())
    subgraph = _run(builder.build(), _options())
    self.assertEqual(
        test_util.op_names(subgraph),
        ["TRANSPOSE", "DEQUANTIZE", "MAX_POOL_2D", "TRANSPOSE"],
    )
    transposed = subgraph.ops[0].outputs[0]
    self.assertEqual(transposed.element_type, ElementType.INT8)
    self.assertEqual(transposed.shape, (1, 3, 4, 4))
    self.assertEqual(transposed.quantization, ir.PerTensorQuantization(0.5, 3))

  def test_per_channel_activation_dimension_is_remapped(self):
    builder = ModelBuilder()
    q = tflite_model_builder.quantization([0.5, 1.0, 2.0], 0, 3)
    x = builder.add_input("x", (1, 4, 4, 3))
    a = builder.add_tensor("a", (1, 2, 2, 3))
    qa = builder.add_tensor(
        "qa", (1, 2, 2, 3), ElementType.INT8, quantization_parameters=q
    )
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("QUANTIZE", [a], [qa])
    builder.add_operator("DEQUANTIZE", [qa], [y])
    subgraph = _run(builder.build(), _options())
    quantize = test_util.ops_of(subgraph, OpCode.QUANTIZE)[0]
    self.assertEqual(quantize.outputs[0].shape, (1, 3, 2, 2))
    self.assertEqual(test_util.quantized_dimension(quantize.outputs[0]), 1)


class PortTest(googletest.TestCase):

  def test_output_port_also_used_inside(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    a = builder.add_output("a", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 1, 1, 3))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("MAX_POOL_2D", [a], [y], _pool_options())
    subgraph = _run(builder.build(), _options())
    first, second = test_util.ops_of(subgraph, OpCode.MAX_POOL_2D)
    # The second pool reads the NCHW result directly, the port is transposed.
    self.assertEqual(second.inputs[0], first.outputs[0])
    self.assertEqual(first.outputs[0].shape, (1, 3, 2, 2))
    port = subgraph.outputs[0]
    self.assertEqual(port.name, "a")
    self.assertEqual(port.shape, (1, 2, 2, 3))
    self.assertEqual(test_util.producer(port).code, OpCode.TRANSPOSE)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.TRANSPOSE), 3)

  def test_signature_follows(self):
    model = _conv_model().build(signature_key="serving")
    _run(model, _options())
    signature = model.find_signature("serving")
    self.assertEqual(signature.input_names, ["x"])
    self.assertEqual(signature.output_names, ["y"])
    self.assertEqual(signature.outputs[0].shape, (1, 6, 6, 4))

  def test_input_also_output_with_nchw_ports(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("RELU", [x], [y])
    builder.mark_output(x)
    subgraph = _run(builder.build(), _options(io_layout=LayoutPolicy.NCHW))
    self.assertEqual(test_util.op_names(subgraph), ["RELU"])
    self.assertEqual(subgraph.outputs[1], subgraph.inputs[0])
    self.assertEqual(subgraph.outputs[1].shape, (1, 3, 2, 2))
    self.assertEqual(subgraph.outputs[0].shape, (1, 3, 2, 2))

  def test_unconverted_output_port_shares_transpose_with_converted_consumer(
      self,
  ):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 48))
    a = builder.add_output("a", (1, 4, 4, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("OpaqueOp", [x], [a])
    builder.add_operator("MAX_POOL_2D", [a], [y], _pool_options())
    model = builder.build()
    options = _options(io_layout=LayoutPolicy.NCHW)
    plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
    self.assertEqual(plan.predicted_transposes, 1)
    subgraph = _run(model, options)
    self.assertEqual(
        test_util.op_names(subgraph), ["OpaqueOp", "TRANSPOSE", "MAX_POOL_2D"]
    )
    self.assertEqual(test_util.count_ops(subgraph, OpCode.TRANSPOSE), 1)
    pool = test_util.ops_of(subgraph, OpCode.MAX_POOL_2D)[0]
    self.assertEqual(pool.inputs[0], subgraph.outputs[0])
    self.assertEqual(subgraph.outputs[0].shape, (1, 3, 4, 4))
    self.assertEqual(subgraph.outputs[1].shape, (1, 3, 2, 2))

  def test_foldable_constant_chain_output_port_is_permuted_offline(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4))
    w_values = np.arange(1 * 2 * 3 * 4, dtype=np.int8).reshape(1, 2, 3, 4)
    w = builder.add_constant(
        "w",
        w_values,
        quantization_parameters=tflite_model_builder.quantization(0.5, 0),
    )
    y = builder.add_output("y", (1, 2, 3, 4))
    z = builder.add_output("z", (1, 4))
    builder.add_operator("DEQUANTIZE", [w], [y])
    builder.add_operator("RELU", [x], [z])
    model = builder.build()
    options = _options(io_layout=LayoutPolicy.NCHW)
    plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
    self.assertEqual(plan.predicted_transposes, 0)
    subgraph = _run(model, options)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.TRANSPOSE), 0)
    self.assertEqual(subgraph.outputs[0].name, "y")
    self.assertEqual(subgraph.outputs[0].shape, (1, 4, 2, 3))
    dequantize = test_util.ops_of(subgraph, OpCode.DEQUANTIZE)[0]
    np.testing.assert_array_equal(
        test_util.weights(dequantize.inputs[0]),
        np.transpose(w_values, NHWC_TO_NCHW),
    )


class PassPropertiesTest(parameterized.TestCase):

  _MODELS = (
      _conv_model,
      _branching_model,
      _worked_example,
      _chain_between_convs,
      _diamond,
      _constant_computation,
      _BlockWiseConstants,
  )

  def test_idempotent(self):
    for make in self._MODELS:
      with self.subTest(make.__name__):
        model = make().build()
        layout.layout_pass(model, _options(), REGISTRY)
        once = test_util.fingerprint(model)
        layout.layout_pass(model, _options(), REGISTRY)
        self.assertEqual(test_util.fingerprint(model), once)

  def test_deterministic(self):
    for make in self._MODELS:
      with self.subTest(make.__name__):
        first, second = make().build(), make().build()
        layout.layout_pass(first, _options(), REGISTRY)
        layout.layout_pass(second, _options(), REGISTRY)
        self.assertEqual(
            test_util.fingerprint(first), test_util.fingerprint(second)
        )

  def test_default_is_never_worse_than_per_island(self):
    for make in self._MODELS:
      with self.subTest(make.__name__):
        default = _run(make().build(), _options())
        island = _run(
            make().build(), _options(activation_layout=LayoutPolicy.PRESERVE)
        )
        self.assertLessEqual(
            test_util.count_ops(default, OpCode.TRANSPOSE),
            test_util.count_ops(island, OpCode.TRANSPOSE),
        )

  def test_predicted_transposes_match(self):
    for make in self._MODELS:
      for planner in LayoutPlanner:
        with self.subTest(f"{make.__name__}-{planner.value}"):
          model = make().build()
          options = _options(layout_planner=planner)
          plan = layout.plan_layouts(model.subgraph(0), options, REGISTRY)
          subgraph = _run(model, options)
          self.assertEqual(
              plan.predicted_transposes,
              test_util.count_ops(subgraph, OpCode.TRANSPOSE),
              plan.describe(),
          )

  def test_unfoldable_constants_are_transposed_at_runtime(self):
    for make, transposed in (
        (_constant_computation, "k"),
        (_BlockWiseConstants, "k_float"),
    ):
      with self.subTest(make.__name__):
        model = make().build()
        plan = layout.plan_layouts(model.subgraph(0), _options(), REGISTRY)
        subgraph = _run(model, _options())
        add = [
            op
            for op in test_util.ops_of(subgraph, OpCode.ADD)
            if layout.is_layout_ready(op)
        ][0]
        transpose = test_util.producer(add.inputs[1])
        self.assertEqual(transpose.code, OpCode.TRANSPOSE)
        self.assertEqual(transpose.inputs[0].name, transposed)
        self.assertIn(f"{transposed!r}: NHWC -> NCHW", plan.describe())

  def test_graphs_without_spatial_operators_get_no_transposes(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    a = builder.add_tensor("a", (1, 4, 4, 3))
    axes = builder.add_constant("axes", np.array([3], np.int32))
    y = builder.add_output("y", (1, 4, 4, 1))
    builder.add_operator("RELU", [x], [a])
    builder.add_operator("SUM", [a, axes], [y], _reducer(True))
    for make in (_worked_example, lambda: builder):
      model = make().build()
      before = test_util.op_names(model.subgraph(0))
      subgraph = _run(model, _options())
      self.assertEqual(test_util.op_names(subgraph), before)

  def test_unregistered_operators_see_source_layout(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    a = builder.add_tensor("a", (1, 2, 2, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    builder.add_operator("MAX_POOL_2D", [x], [a], _pool_options())
    builder.add_operator("FLOOR", [a], [y])
    model = builder.build()
    plan = layout.plan_layouts(model.subgraph(0), _options(), REGISTRY)
    self.assertIs(plan.decisions[1].layout_class, LayoutClass.OPAQUE)
    subgraph = _run(model, _options())
    floor = test_util.ops_of(subgraph, OpCode.FLOOR)[0]
    self.assertEqual(floor.inputs[0].shape, (1, 2, 2, 3))

  def test_decomposition_subgraphs_are_not_mutated(self):
    builder = _conv_model()
    decomp = builder.add_subgraph("decomp")
    dx = decomp.add_input("dx", (1, 4, 4, 3))
    dw = decomp.add_constant("dw", _weights((2, 1, 1, 3), 9))
    dy = decomp.add_output("dy", (1, 4, 4, 2))
    decomp.add_operator("CONV_2D", [dx, dw], [dy], _conv_options())

    z = builder.add_output("z", (1, 6, 6, 4))
    scale = builder.add_constant("scale", np.ones((4,), np.float32))
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [builder._outputs[0], scale],
        [z],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )
    model = builder.build()
    decomp_before = test_util.fingerprint(model)[2:]
    _run(model, _options())
    self.assertEqual(test_util.fingerprint(model)[2:], decomp_before)
    decomp_sg = model.subgraph(1)
    self.assertEqual(test_util.op_names(decomp_sg), ["CONV_2D"])
    self.assertFalse(layout.is_layout_ready(decomp_sg.ops[0]))


if __name__ == "__main__":
  googletest.main()
