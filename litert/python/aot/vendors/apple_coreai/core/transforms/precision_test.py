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

"""Structural tests of the precision pass (pure IR, nothing is lowered)."""

from collections.abc import Callable
import warnings

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import precision
from litert.python.aot.vendors.apple_coreai.core.transforms import test_util
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
IoDType = options_lib.IoDType
LayoutClass = registry_lib.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
OpCode = ir.OpCode
Precision = options_lib.Precision
RequantizePolicy = options_lib.RequantizePolicy

REGISTRY = test_util.make_registry()
FP16 = CompilerOptions(precision=Precision.FP16)
PER_OP = CompilerOptions(requantize=RequantizePolicy.PER_OP)
BOUNDARY = CompilerOptions(requantize=RequantizePolicy.BOUNDARY)

_Q = tflite_model_builder.quantization


def _run(
    model: ir.Model,
    options: CompilerOptions,
    registry: registry_lib.OpRegistry = REGISTRY,
) -> ir.Subgraph:
  precision.precision_pass(model, options, registry)
  model.validate()
  return model.subgraph(0)


def _add() -> schema_fb.AddOptionsT:
  return schema_fb.AddOptionsT()


def _mul(activation: int = 0) -> schema_fb.MulOptionsT:
  options = schema_fb.MulOptionsT()
  options.fusedActivationFunction = activation
  return options


def _quantized_chain() -> ModelBuilder:
  """x(int8) -> ADD(x, x) -> a(int8) -> MUL(a, a) -> y(int8)."""
  builder = ModelBuilder()
  x = builder.add_input(
      "x", (2, 3), ElementType.INT8, quantization_parameters=_Q(0.5, 1)
  )
  a = builder.add_tensor(
      "a", (2, 3), ElementType.INT8, quantization_parameters=_Q(1.0, 0)
  )
  y = builder.add_output(
      "y", (2, 3), ElementType.INT8, quantization_parameters=_Q(2.0, -1)
  )
  builder.add_operator("ADD", [x, x], [a], _add())
  builder.add_operator("MUL", [a, a], [y], _mul())
  return builder


def _sub_byte_qat_chain(
    weight_type: ElementType = ElementType.INT2,
) -> ModelBuilder:
  """Sub-byte QAT: f32 -> QUANTIZE -> FC -> RESHAPE -> FC -> DEQUANTIZE."""
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 2, 4))
  q0 = builder.add_tensor(
      "q0", (1, 2, 4), ElementType.INT8, quantization_parameters=_Q(0.1, 0)
  )
  q0_flat = builder.add_tensor(
      "q0_flat", (2, 4), ElementType.INT8, quantization_parameters=_Q(0.1, 0)
  )
  shape_2d = builder.add_constant("shape_2d", np.array([2, 4], np.int32))
  w1 = builder.add_constant(
      "w1",
      np.array([[1, -1, 0, 1], [-2, 1, 0, -1]], np.int8),
      weight_type,
      quantization_parameters=_Q([0.2, 0.4], 0, 0),
  )
  q1 = builder.add_tensor(
      "q1", (2, 2), ElementType.INT8, quantization_parameters=_Q(0.05, 0)
  )
  shape_3d = builder.add_constant("shape_3d", np.array([1, 2, 2], np.int32))
  q1_3d = builder.add_tensor(
      "q1_3d", (1, 2, 2), ElementType.INT8, quantization_parameters=_Q(0.05, 0)
  )
  w2 = builder.add_constant(
      "w2",
      np.array([[1, -2], [0, 1]], np.int8),
      weight_type,
      quantization_parameters=_Q([0.25, 0.5], 0, 0),
  )
  q2 = builder.add_tensor(
      "q2", (1, 2, 2), ElementType.INT8, quantization_parameters=_Q(0.08, 0)
  )
  y = builder.add_output("y", (1, 2, 2))
  fc_opts = schema_fb.FullyConnectedOptionsT()
  fc_opts.keepNumDims = True
  builder.add_operator("QUANTIZE", [x], [q0])
  builder.add_operator("RESHAPE", [q0, shape_2d], [q0_flat])
  builder.add_operator("FULLY_CONNECTED", [q0_flat, w1], [q1], fc_opts)
  builder.add_operator("RESHAPE", [q1, shape_3d], [q1_3d])
  builder.add_operator("FULLY_CONNECTED", [q1_3d, w2], [q2], fc_opts)
  builder.add_operator("DEQUANTIZE", [q2], [y])
  return builder


def _float_graph() -> ModelBuilder:
  """x(f32) -> ADD(x, c) -> y(f32)."""
  builder = ModelBuilder()
  x = builder.add_input("x", (2, 3))
  c = builder.add_constant("c", np.full((3,), 0.25, np.float32))
  y = builder.add_output("y", (2, 3))
  builder.add_operator("ADD", [x, c], [y], _add())
  return builder


def _float_graph_with_constant(values: np.ndarray) -> ir.Model:
  """x(f32) -> ADD(x, c) -> y(f32) with constant `c` holding `values`."""
  builder = ModelBuilder()
  x = builder.add_input("x", values.shape)
  c = builder.add_constant("c", values)
  y = builder.add_output("y", values.shape)
  builder.add_operator("ADD", [x, c], [y], _add())
  return builder.build()


def _rotary() -> ModelBuilder:
  """positions -> CAST -> MUL(inv_freq) -> {COS -> y, ADD(1) -> z}."""
  builder = ModelBuilder()
  positions = builder.add_input("positions", (4, 1), ElementType.INT32)
  as_float = builder.add_tensor("as_float", (4, 1))
  inv_freq = builder.add_constant("inv_freq", np.array([1.0, 0.01], np.float32))
  angles = builder.add_tensor("angles", (4, 2))
  one = builder.add_constant("one", np.ones((2,), np.float32))
  y = builder.add_output("y", (4, 2))
  z = builder.add_output("z", (4, 2))
  builder.add_operator("CAST", [positions], [as_float])
  builder.add_operator("MUL", [as_float, inv_freq], [angles], _mul())
  builder.add_operator("COS", [angles], [y])
  builder.add_operator("ADD", [angles, one], [z], _add())
  return builder


def _reducer(keep_dims: bool = True) -> schema_fb.ReducerOptionsT:
  options = schema_fb.ReducerOptionsT()
  options.keepDims = keep_dims
  return options


def _rms_norm(square: str = "POW") -> ModelBuilder:
  """Builds `x = ADD(h, a); y = x * RSQRT(MEAN(square(x)) + eps) * gamma`.

  Args:
    square: How `x` is squared: `"POW"` (`POW(x, 2)`) or `"MUL"` (`x * x`).

  Returns:
    A `ModelBuilder` with the RMSNorm subgraph.
  """
  builder = ModelBuilder()
  h = builder.add_input("h", (1, 3, 8))
  a = builder.add_input("a", (1, 3, 8))
  x = builder.add_tensor("x", (1, 3, 8))
  sq = builder.add_tensor("sq", (1, 3, 8))
  axis = builder.add_constant("axis", np.array([-1], np.int32))
  var = builder.add_tensor("var", (1, 3, 1))
  eps = builder.add_constant("eps", np.array([1e-6], np.float32))
  var_eps = builder.add_tensor("var_eps", (1, 3, 1))
  inv = builder.add_tensor("inv", (1, 3, 1))
  normed = builder.add_tensor("normed", (1, 3, 8))
  gamma = builder.add_constant("gamma", np.full((8,), 0.5, np.float32))
  y = builder.add_output("y", (1, 3, 8))
  builder.add_operator("ADD", [h, a], [x], _add())
  if square == "POW":
    two = builder.add_constant("two", np.array([2.0], np.float32))
    builder.add_operator("POW", [x, two], [sq])
  else:
    builder.add_operator("MUL", [x, x], [sq], _mul())
  builder.add_operator("MEAN", [sq, axis], [var], _reducer())
  builder.add_operator("ADD", [var, eps], [var_eps], _add())
  builder.add_operator("RSQRT", [var_eps], [inv])
  builder.add_operator("MUL", [x, inv], [normed], _mul())
  builder.add_operator("MUL", [normed, gamma], [y], _mul())
  return builder


def _layer_norm(pattern: str) -> ModelBuilder:
  """Builds `x = ADD(h, a); y = LayerNorm(x)` over the last axis.

  Args:
    pattern: `"tf"`: `x * s - mean * s + beta` with `s = rsqrt(var) * gamma` and
      `var = MEAN(SQUARED_DIFFERENCE(x, mean))`; `"torch"`: `(x - mean) *
      rsqrt(var) * gamma + beta` with `var = MEAN(d * d)`; `"torch_sqdiff"`: the
      same with `var = MEAN(SQUARED_DIFFERENCE(x, mean))`.

  Returns:
    A `ModelBuilder` with the LayerNorm subgraph.
  """
  builder = ModelBuilder()
  h = builder.add_input("h", (1, 3, 8))
  a = builder.add_input("a", (1, 3, 8))
  x = builder.add_tensor("x", (1, 3, 8))
  axis = builder.add_constant("axis", np.array([-1], np.int32))
  mean = builder.add_tensor("mean", (1, 3, 1))
  sq = builder.add_tensor("sq", (1, 3, 8))
  var = builder.add_tensor("var", (1, 3, 1))
  eps = builder.add_constant("eps", np.array([1e-12], np.float32))
  var_eps = builder.add_tensor("var_eps", (1, 3, 1))
  inv = builder.add_tensor("inv", (1, 3, 1))
  gamma = builder.add_constant("gamma", np.full((8,), 0.5, np.float32))
  beta = builder.add_constant("beta", np.full((8,), 0.25, np.float32))
  scaled = builder.add_tensor("scaled", (1, 3, 8))
  y = builder.add_output("y", (1, 3, 8))
  sub = schema_fb.SubOptionsT()
  builder.add_operator("ADD", [h, a], [x], _add())
  builder.add_operator("MEAN", [x, axis], [mean], _reducer())
  d = builder.add_tensor("d", (1, 3, 8))
  if pattern != "tf":
    builder.add_operator("SUB", [x, mean], [d], sub)
  if pattern == "torch":
    builder.add_operator("MUL", [d, d], [sq], _mul())
  else:
    builder.add_operator("SQUARED_DIFFERENCE", [x, mean], [sq])
  builder.add_operator("MEAN", [sq, axis], [var], _reducer())
  builder.add_operator("ADD", [var, eps], [var_eps], _add())
  builder.add_operator("RSQRT", [var_eps], [inv])
  if pattern == "tf":
    s = builder.add_tensor("s", (1, 3, 8))
    xs = builder.add_tensor("xs", (1, 3, 8))
    ms = builder.add_tensor("ms", (1, 3, 8))
    builder.add_operator("MUL", [inv, gamma], [s], _mul())
    builder.add_operator("MUL", [x, s], [xs], _mul())
    builder.add_operator("MUL", [mean, s], [ms], _mul())
    builder.add_operator("SUB", [xs, ms], [scaled], sub)
  else:
    normed = builder.add_tensor("normed", (1, 3, 8))
    builder.add_operator("MUL", [d, inv], [normed], _mul())
    builder.add_operator("MUL", [normed, gamma], [scaled], _mul())
  builder.add_operator("ADD", [scaled, beta], [y], _add())
  return builder


def _scaled_sum(
    scale: float = 1.0 / 64.0, keep_dims: bool = False
) -> ModelBuilder:
  """SUM(x, (1, 2)) * scale, the global average pooling PyTorch exports."""
  builder = ModelBuilder()
  x = builder.add_input("x", (1, 8, 8, 4))
  axes = builder.add_constant("axes", np.array([1, 2], np.int32))
  summed = builder.add_tensor("summed", (1, 1, 1, 4) if keep_dims else (1, 4))
  c = builder.add_constant("c", np.array([scale], np.float32))
  y = builder.add_output("y", (1, 1, 1, 4) if keep_dims else (1, 4))
  builder.add_operator("SUM", [x, axes], [summed], _reducer(keep_dims))
  builder.add_operator("MUL", [summed, c], [y], _mul())
  return builder


def _wide_output_concat() -> ModelBuilder:
  """CONCATENATION of 8 inputs feeding a subgraph output port."""
  builder = ModelBuilder()
  inputs = [builder.add_input(f"x{i}", (2, 1, 4)) for i in range(8)]
  y = builder.add_output("y", (2, 8, 4))
  opts = schema_fb.ConcatenationOptionsT()
  opts.axis = 1
  builder.add_operator("CONCATENATION", inputs, [y], opts)
  return builder


def _topk_sampler() -> ModelBuilder:
  """TOPK_V2 -> MUL(temp) -> ADD(noise) -> ARG_MAX sampling subgraph."""
  builder = ModelBuilder()
  x = builder.add_input("x", (16,))
  temp = builder.add_input("temp", (1,))
  noise = builder.add_input("noise", (4,))
  k = builder.add_constant("k", np.array(4, dtype=np.int32))
  axis = builder.add_constant("axis", np.array(0, dtype=np.int32))
  vals = builder.add_tensor("vals", (4,))
  idxs = builder.add_output("idxs", (4,), ElementType.INT32)
  scaled = builder.add_tensor("scaled", (4,))
  noisy = builder.add_tensor("noisy", (4,))
  picked = builder.add_output("picked", (), ElementType.INT32)
  builder.add_operator("TOPK_V2", [x, k], [vals, idxs])
  builder.add_operator("MUL", [vals, temp], [scaled], _mul())
  builder.add_operator("ADD", [scaled, noise], [noisy], _add())
  arg_max_opts = schema_fb.ArgMaxOptionsT()
  arg_max_opts.outputType = schema_fb.TensorType.INT32
  builder.add_operator("ARG_MAX", [noisy, axis], [picked], arg_max_opts)
  return builder


def _types(subgraph: ir.Subgraph, *names: str) -> list[ElementType]:
  return [
      test_util.tensor_by_name(subgraph, name).element_type for name in names
  ]


class QuantizationTest(parameterized.TestCase):

  def test_per_op_emulates_every_requantization(self):
    subgraph = _run(_quantized_chain().build(), PER_OP)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("DEQUANTIZE", ("x",)),
            ("ADD", ("x/dequantized", "x/dequantized")),
            ("QUANTIZE", ("a/float",)),
            ("DEQUANTIZE", ("a",)),
            ("MUL", ("a/dequantized", "a/dequantized")),
            ("QUANTIZE", ("y/float",)),
        ],
    )
    self.assertEqual(
        _types(subgraph, "x", "a", "y", "a/float", "y/float"),
        [ElementType.INT8] * 3 + [ElementType.FLOAT32] * 2,
    )
    a = test_util.tensor_by_name(subgraph, "a")
    self.assertEqual(a.quantization, ir.PerTensorQuantization(1.0, 0))
    self.assertEqual(subgraph.outputs[0].name, "y")
    self.assertEqual(subgraph.inputs[0].element_type, ElementType.INT8)

  def test_boundary_requantizes_only_at_outputs(self):
    subgraph = _run(_quantized_chain().build(), BOUNDARY)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("DEQUANTIZE", ("x",)),
            ("ADD", ("x/dequantized", "x/dequantized")),
            ("MUL", ("a/float", "a/float")),
            ("QUANTIZE", ("y/float",)),
        ],
    )
    self.assertNotIn("a", [tensor.name for tensor in subgraph.tensors])

  def test_fp16_forces_boundary(self):
    subgraph = _run(_quantized_chain().build(), FP16)
    self.assertEqual(
        test_util.op_names(subgraph), ["DEQUANTIZE", "ADD", "MUL", "QUANTIZE"]
    )
    self.assertEqual(
        _types(subgraph, "x/dequantized", "a/float", "y/float"),
        [ElementType.FLOAT16] * 3,
    )

  def test_boundary_keeps_storage_for_dequantize_consumers(self):
    builder = ModelBuilder()
    x = builder.add_input(
        "x", (4,), ElementType.INT8, quantization_parameters=_Q(0.5, 0)
    )
    a = builder.add_tensor(
        "a", (4,), ElementType.INT8, quantization_parameters=_Q(0.5, 0)
    )
    y = builder.add_output("y", (4,))
    builder.add_operator("RELU", [x], [a])
    builder.add_operator("DEQUANTIZE", [a], [y])
    subgraph = _run(builder.build(), BOUNDARY)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("DEQUANTIZE", ("x",)),
            ("RELU", ("x/dequantized",)),
            ("QUANTIZE", ("a/float",)),
            ("DEQUANTIZE", ("a",)),
        ],
    )

  @parameterized.named_parameters(
      ("per_tensor_int8", ElementType.INT8, _Q(0.1, 2)),
      ("per_channel_int8", ElementType.INT8, _Q([0.1, 0.2, 0.3], 0, 0)),
      ("int4", ElementType.INT4, _Q(0.5, 0)),
      ("int2", ElementType.INT2, _Q(0.5, 0)),
  )
  def test_quantized_weights_stay_compressed(self, element_type, params):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4))
    values = (np.arange(12) % 2 - 1).astype(np.int8).reshape(3, 4)
    w = builder.add_constant(
        "w", values, element_type, quantization_parameters=params
    )
    y = builder.add_output("y", (2, 3))
    builder.add_operator(
        "FULLY_CONNECTED", [x, w], [y], schema_fb.FullyConnectedOptionsT()
    )
    model = builder.build()
    raw = test_util.weights_bytes(model.subgraph(0).ops[0].inputs[1])
    subgraph = _run(model, PER_OP)
    self.assertEqual(
        test_util.structure(subgraph),
        [("DEQUANTIZE", ("w",)), ("FULLY_CONNECTED", ("x", "w/dequantized"))],
    )
    w_tensor = test_util.tensor_by_name(subgraph, "w")
    self.assertEqual(w_tensor.element_type, element_type)
    self.assertEqual(test_util.weights_bytes(w_tensor), raw)
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "w/dequantized").element_type,
        ElementType.FLOAT32,
    )

  def test_block_wise_weights_stay_compressed(self):
    model = ir.Model.create()
    subgraph = model.add_subgraph("main")
    x = subgraph.add_tensor(
        shape=(1, 4), element_type=ElementType.FLOAT32, name="x"
    )
    scales = subgraph.add_tensor(
        shape=(2, 2),
        element_type=ElementType.FLOAT32,
        name="scales",
        weights=np.full((2, 2), 0.5, np.float32),
    )
    w = subgraph.add_tensor(
        shape=(2, 4),
        element_type=ElementType.INT8,
        name="w",
        weights=np.arange(8, dtype=np.int8).reshape(2, 4),
    )
    w.set_quantization(ir.BlockWiseQuantization(scales, None, 2))
    y = subgraph.add_tensor(
        shape=(1, 2), element_type=ElementType.FLOAT32, name="y"
    )
    subgraph.add_op(OpCode.FULLY_CONNECTED, [x, w], [y])
    subgraph.set_inputs([x])
    subgraph.set_outputs([y])
    subgraph = _run(model, FP16)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("CAST", ("x",)),
            ("DEQUANTIZE", ("w",)),
            ("FULLY_CONNECTED", ("x/float16", "w/dequantized")),
            ("CAST", ("y/float16",)),
        ],
    )
    self.assertIsInstance(w.quantization, ir.BlockWiseQuantization)
    # Block-wise scales are parameters, not activations: they stay float32.
    self.assertEqual(scales.element_type, ElementType.FLOAT32)
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "w/dequantized").element_type,
        ElementType.FLOAT16,
    )

  def test_shared_constant_gets_one_dequantize(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (3,))
    c = builder.add_constant(
        "c", np.array([1, 2, 3], np.int8), quantization_parameters=_Q(0.5, 0)
    )
    a = builder.add_tensor("a", (3,))
    y = builder.add_output("y", (3,))
    builder.add_operator("ADD", [x, c], [a], _add())
    builder.add_operator("MUL", [a, c], [y], _mul())
    subgraph = _run(builder.build(), PER_OP)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.DEQUANTIZE), 1)
    self.assertEqual(
        test_util.structure(subgraph)[1:],
        [("ADD", ("x", "c/dequantized")), ("MUL", ("a", "c/dequantized"))],
    )

  def test_source_quantize_and_dequantize_are_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (3,))
    q = builder.add_tensor(
        "q", (3,), ElementType.INT8, quantization_parameters=_Q(0.5, 0)
    )
    y = builder.add_output("y", (3,))
    builder.add_operator("QUANTIZE", [x], [q])
    builder.add_operator("DEQUANTIZE", [q], [y])
    for options in (PER_OP, BOUNDARY, FP16):
      with self.subTest(options.requantize.value):
        subgraph = _run(builder.build(), options)
        self.assertEqual(
            test_util.op_names(subgraph)[-2:], ["QUANTIZE", "DEQUANTIZE"]
        )

  def test_shape_gets_a_dequantized_operand(self):
    builder = ModelBuilder()
    x = builder.add_input(
        "x", (3,), ElementType.INT8, quantization_parameters=_Q(0.5, 0)
    )
    y = builder.add_output("y", (1,), ElementType.INT32)
    builder.add_operator("SHAPE", [x], [y])
    subgraph = _run(builder.build(), PER_OP)
    self.assertEqual(
        test_util.structure(subgraph),
        [("DEQUANTIZE", ("x",)), ("SHAPE", ("x/dequantized",))],
    )

  def test_cast_reads_raw_storage(self):
    builder = ModelBuilder()
    x = builder.add_input(
        "x", (3,), ElementType.INT8, quantization_parameters=_Q(0.5, 0)
    )
    y = builder.add_output("y", (3,), ElementType.INT32)
    builder.add_operator("CAST", [x], [y])
    subgraph = _run(builder.build(), PER_OP)
    self.assertEqual(test_util.structure(subgraph), [("CAST", ("x",))])

  def test_natively_quantized_operators_are_left_alone(self):
    registry = test_util.make_registry(
        QAdd=registry_lib.OpRegistration(
            test_util.must_not_lower, natively_quantized=True
        )
    )
    builder = ModelBuilder()
    q = _Q(0.5, 0)
    x = builder.add_input(
        "x", (3,), ElementType.INT8, quantization_parameters=q
    )
    y = builder.add_output(
        "y", (3,), ElementType.INT8, quantization_parameters=q
    )
    builder.add_operator("QAdd", [x, x], [y])
    subgraph = _run(builder.build(), PER_OP, registry)
    self.assertEqual(test_util.structure(subgraph), [("QAdd", ("x", "x"))])

  def test_float_tensor_with_quantization_parameters_is_not_quantized(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (3,), quantization_parameters=_Q(0.5, 0))
    y = builder.add_output("y", (3,))
    builder.add_operator("RELU", [x], [y])
    subgraph = _run(builder.build(), PER_OP)
    self.assertEqual(test_util.structure(subgraph), [("RELU", ("x",))])


class Fp16Test(parameterized.TestCase):

  def test_activations_and_constants_become_float16(self):
    subgraph = _run(_float_graph().build(), FP16)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("CAST", ("x",)),
            ("ADD", ("x/float16", "c")),
            ("CAST", ("y/float16",)),
        ],
    )
    self.assertEqual(
        _types(subgraph, "x", "x/float16", "c", "y/float16", "y"),
        [
            ElementType.FLOAT32,
            ElementType.FLOAT16,
            ElementType.FLOAT16,
            ElementType.FLOAT16,
            ElementType.FLOAT32,
        ],
    )
    c = test_util.tensor_by_name(subgraph, "c")
    np.testing.assert_array_equal(
        test_util.weights(c), np.full((3,), 0.25, np.float16)
    )

  def test_fp16_ports(self):
    options = CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16)
    subgraph = _run(_float_graph().build(), options)
    self.assertEqual(test_util.structure(subgraph), [("ADD", ("x", "c"))])
    self.assertEqual(_types(subgraph, "x", "c", "y"), [ElementType.FLOAT16] * 3)

  def test_preserve_changes_nothing(self):
    model = _float_graph().build()
    before = test_util.fingerprint(model)
    _run(model, CompilerOptions())
    self.assertEqual(test_util.fingerprint(model), before)

  def test_protected_cone_stays_float32(self):
    subgraph = _run(_rotary().build(), FP16)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("CAST", ("positions",)),
            ("MUL", ("as_float", "inv_freq")),
            ("CAST", ("angles",)),
            ("COS", ("angles",)),
            ("ADD", ("angles/float16", "one")),
            ("CAST", ("z/float16",)),
        ],
    )
    self.assertEqual(
        _types(subgraph, "as_float", "inv_freq", "angles", "y", "one"),
        [ElementType.FLOAT32] * 4 + [ElementType.FLOAT16],
    )
    self.assertEqual(
        precision.protected_ops(subgraph, REGISTRY),
        set(subgraph.ops[i] for i in (0, 1, 3)),
    )

  def test_fp16_ports_of_a_protected_operator_get_a_cast(self):
    options = CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16)
    subgraph = _run(_rotary().build(), options)
    cos = test_util.ops_of(subgraph, OpCode.COS)[0]
    self.assertEqual(cos.outputs[0].element_type, ElementType.FLOAT32)
    self.assertEqual(cos.outputs[0].name, "y/float32")
    port = subgraph.outputs[0]
    self.assertEqual(port.name, "y")
    self.assertEqual(port.element_type, ElementType.FLOAT16)
    self.assertEqual(test_util.producer(port).code, OpCode.CAST)

  def test_cone_falls_back_at_unsupported_producers(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    one = builder.add_constant("one", np.ones((4,), np.float32))
    a = builder.add_tensor("a", (4,))
    y = builder.add_output("y", (4,))
    builder.add_operator("ADD", [x, one], [a], _add())
    builder.add_operator("SIN", [a], [y])
    subgraph = _run(builder.build(), FP16)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("CAST", ("x",)),
            ("ADD", ("x/float16", "one")),
            ("CAST", ("a",)),
            ("SIN", ("a/float32",)),
        ],
    )
    self.assertEqual(
        _types(subgraph, "a", "a/float32", "y"),
        [ElementType.FLOAT16, ElementType.FLOAT32, ElementType.FLOAT32],
    )

  def test_cone_stops_at_fused_activations_and_depth(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    two = builder.add_constant("two", np.full((4,), 2.0, np.float32))
    previous = x
    chain = []
    for index in range(precision.MAX_CONE_DEPTH + 1):
      current = builder.add_tensor(f"m{index}", (4,))
      activation = 1 if index == 0 else 0
      builder.add_operator("MUL", [previous, two], [current], _mul(activation))
      chain.append(current)
      previous = current
    y = builder.add_output("y", (4,))
    builder.add_operator("COS", [previous], [y])
    subgraph = _run(builder.build(), FP16)
    muls = test_util.ops_of(subgraph, OpCode.MUL)
    # The MUL feeding COS is at depth 0; the one at depth MAX_CONE_DEPTH is
    # left in float16 (and the first one also has a fused activation).
    self.assertEqual(
        [op.outputs[0].element_type for op in muls],
        [ElementType.FLOAT16]
        + [ElementType.FLOAT32] * precision.MAX_CONE_DEPTH,
    )

  def test_float16_constant_feeding_the_cone_is_widened(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2,))
    scale = builder.add_constant("scale", np.array([0.5, 2.0], np.float16))
    a = builder.add_tensor("a", (2,))
    y = builder.add_output("y", (2,))
    builder.add_operator("MUL", [x, scale], [a], _mul())
    builder.add_operator("SIN", [a], [y])
    subgraph = _run(builder.build(), FP16)
    mul = test_util.ops_of(subgraph, OpCode.MUL)[0]
    self.assertEqual(mul.inputs[0].name, "x")
    self.assertEqual(mul.inputs[1].name, "scale/float32")
    self.assertEqual(mul.inputs[1].element_type, ElementType.FLOAT32)
    np.testing.assert_array_equal(test_util.weights(mul.inputs[1]), [0.5, 2.0])

  def test_constant_shared_by_cone_and_float16_operators_is_split(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2,))
    c = builder.add_constant("c", np.array([0.5, 2.0], np.float32))
    a = builder.add_tensor("a", (2,))
    y = builder.add_output("y", (2,))
    z = builder.add_output("z", (2,))
    builder.add_operator("MUL", [x, c], [a], _mul())
    builder.add_operator("SIN", [a], [y])
    builder.add_operator("ADD", [x, c], [z], _add())
    subgraph = _run(builder.build(), FP16)
    mul = test_util.ops_of(subgraph, OpCode.MUL)[0]
    add = test_util.ops_of(subgraph, OpCode.ADD)[0]
    self.assertEqual(mul.inputs[1].name, "c")
    self.assertEqual(mul.inputs[1].element_type, ElementType.FLOAT32)
    self.assertEqual(add.inputs[1].name, "c/float16")
    self.assertEqual(add.inputs[1].element_type, ElementType.FLOAT16)

  def test_constant_clamping_to_float16_range(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (3,))
    c = builder.add_constant(
        "c", np.array([-3.4028235e38, 1.0e6, 0.25], dtype=np.float32)
    )
    y = builder.add_output("y", (3,))
    builder.add_operator("ADD", [x, c], [y], _add())
    subgraph = _run(builder.build(), FP16)
    c_tensor = test_util.tensor_by_name(subgraph, "c")
    self.assertEqual(c_tensor.element_type, ElementType.FLOAT16)
    weights = test_util.weights(c_tensor)
    self.assertTrue(np.all(np.isfinite(weights)))
    np.testing.assert_array_equal(
        weights, np.array([-65504.0, 65504.0, 0.25], dtype=np.float16)
    )

  def test_spatial_sum_and_scaling_mul_rewritten_to_mean(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], dtype=np.int32))
    summed = builder.add_tensor("summed", (1, 1, 1, 4))
    scale = builder.add_constant("scale", np.full((4,), 1.0 / 64.0, np.float32))
    scaled = builder.add_tensor("scaled", (1, 1, 1, 4))
    y = builder.add_output("y", (1, 8, 8, 4))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    builder.add_operator("SUM", [x, axes], [summed], reducer)
    builder.add_operator("MUL", [summed, scale], [scaled], _mul())
    builder.add_operator("ADD", [x, scaled], [y], _add())
    subgraph = _run(builder.build(), FP16)
    self.assertEqual(test_util.ops_of(subgraph, OpCode.SUM), [])
    mean_op = test_util.ops_of(subgraph, OpCode.MEAN)[0]
    mul_op = test_util.ops_of(subgraph, OpCode.MUL)[0]
    add_op = test_util.ops_of(subgraph, OpCode.ADD)[0]
    self.assertEqual(mean_op.outputs[0].element_type, ElementType.FLOAT16)
    self.assertEqual(mul_op.outputs[0].element_type, ElementType.FLOAT16)
    self.assertEqual(add_op.outputs[0].element_type, ElementType.FLOAT16)
    np.testing.assert_allclose(
        test_util.weights(mul_op.inputs[1]), np.ones((4,), dtype=np.float16)
    )

  def test_layer_norm_cone_stays_float32(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4))
    axis = builder.add_constant("axis", np.array([-1], dtype=np.int32))
    mean = builder.add_tensor("mean", (2, 1))
    sq = builder.add_tensor("sq", (2, 4))
    var = builder.add_tensor("var", (2, 1))
    eps = builder.add_constant("eps", np.array([1e-12], dtype=np.float32))
    var_eps = builder.add_tensor("var_eps", (2, 1))
    inv_std = builder.add_tensor("inv_std", (2, 1))
    gamma = builder.add_constant("gamma", np.ones((4,), dtype=np.float32))
    scale = builder.add_tensor("scale", (2, 4))
    scaled_x = builder.add_tensor("scaled_x", (2, 4))
    scaled_mean = builder.add_tensor("scaled_mean", (2, 4))
    centered = builder.add_tensor("centered", (2, 4))
    beta = builder.add_constant("beta", np.zeros((4,), dtype=np.float32))
    y = builder.add_output("y", (2, 4))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    builder.add_operator("MEAN", [x, axis], [mean], reducer)
    builder.add_operator("SQUARED_DIFFERENCE", [x, mean], [sq])
    builder.add_operator("MEAN", [sq, axis], [var], reducer)
    builder.add_operator("ADD", [var, eps], [var_eps], _add())
    builder.add_operator("RSQRT", [var_eps], [inv_std])
    builder.add_operator("MUL", [inv_std, gamma], [scale], _mul())
    builder.add_operator("MUL", [x, scale], [scaled_x], _mul())
    builder.add_operator("MUL", [mean, scale], [scaled_mean], _mul())
    builder.add_operator(
        "SUB", [scaled_x, scaled_mean], [centered], schema_fb.SubOptionsT()
    )
    builder.add_operator("ADD", [centered, beta], [y], _add())
    model = builder.build()
    subgraph = model.subgraph(0)
    self.assertEqual(
        precision.protected_ops(subgraph, REGISTRY), set(subgraph.ops)
    )
    _run(model, FP16)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.CAST), 0)

  def test_sum_in_variance_cone_stays_float32_sum(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 1, 16))
    axis = builder.add_constant("axis", np.array([2], dtype=np.int32))
    scale = builder.add_constant("scale", np.array([1.0 / 16.0], np.float32))
    sum1 = builder.add_tensor("sum1", (1, 1, 1))
    mean = builder.add_tensor("mean", (1, 1, 1))
    diff = builder.add_tensor("diff", (1, 1, 16))
    sq = builder.add_tensor("sq", (1, 1, 16))
    sum2 = builder.add_tensor("sum2", (1, 1, 1))
    var = builder.add_tensor("var", (1, 1, 1))
    eps = builder.add_constant("eps", np.array([1e-5], np.float32))
    var_eps = builder.add_tensor("var_eps", (1, 1, 1))
    inv_std = builder.add_tensor("inv_std", (1, 1, 1))
    y = builder.add_output("y", (1, 1, 16))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    builder.add_operator("SUM", [x, axis], [sum1], reducer)
    builder.add_operator("MUL", [sum1, scale], [mean], _mul())
    builder.add_operator("SUB", [x, mean], [diff], schema_fb.SubOptionsT())
    builder.add_operator("MUL", [diff, diff], [sq], _mul())
    builder.add_operator("SUM", [sq, axis], [sum2], reducer)
    builder.add_operator("MUL", [sum2, scale], [var], _mul())
    builder.add_operator("ADD", [var, eps], [var_eps], _add())
    builder.add_operator("RSQRT", [var_eps], [inv_std])
    builder.add_operator("MUL", [diff, inv_std], [y], _mul())
    subgraph = _run(builder.build(), FP16)
    self.assertLen(test_util.ops_of(subgraph, OpCode.SUM), 2)
    self.assertEqual(test_util.ops_of(subgraph, OpCode.MEAN), [])
    self.assertEqual(test_util.count_ops(subgraph, OpCode.CAST), 0)

  def test_scaled_sum_mean_in_group_norm_flows_into_forward_cone(self):
    # wav2vec2 GroupNorm computes mean as SUM -> MUL(1/N) -> RESHAPE inside the
    # variance cone, then negates the reshaped mean (`MUL(mean, -1)`) in the
    # forward affine tail `x * (rsqrt * gamma) + (-mean * (rsqrt * gamma))`.
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 1, 16))
    axes = builder.add_constant("axes", np.array([2, 3], dtype=np.int32))
    inv_n = builder.add_constant("inv_n", np.array([1.0 / 16.0], np.float32))
    shape_4d = builder.add_constant(
        "shape_4d", np.array([1, 4, 1, 1], dtype=np.int32)
    )
    sum1 = builder.add_tensor("sum1", (1, 4))
    mean_2d = builder.add_tensor("mean_2d", (1, 4))
    mean = builder.add_tensor("mean", (1, 4, 1, 1))
    diff = builder.add_tensor("diff", (1, 4, 1, 16))
    sq = builder.add_tensor("sq", (1, 4, 1, 16))
    sum2 = builder.add_tensor("sum2", (1, 4))
    var = builder.add_tensor("var", (1, 4))
    eps = builder.add_constant("eps", np.array([1e-5], np.float32))
    var_eps = builder.add_tensor("var_eps", (1, 4))
    inv_std_2d = builder.add_tensor("inv_std_2d", (1, 4))
    inv_std = builder.add_tensor("inv_std", (1, 4, 1, 1))
    gamma = builder.add_constant("gamma", np.ones((1, 4, 1, 1), np.float32))
    scale = builder.add_tensor("scale", (1, 4, 1, 1))
    neg_one = builder.add_constant("neg_one", np.array([-1.0], np.float32))
    neg_mean = builder.add_tensor("neg_mean", (1, 4, 1, 1))
    shift = builder.add_tensor("shift", (1, 4, 1, 1))
    scaled_x = builder.add_tensor("scaled_x", (1, 4, 1, 16))
    y = builder.add_output("y", (1, 4, 1, 16))
    builder.add_operator("SUM", [x, axes], [sum1], _reducer(False))
    builder.add_operator("MUL", [sum1, inv_n], [mean_2d], _mul())
    builder.add_operator("RESHAPE", [mean_2d, shape_4d], [mean])
    builder.add_operator("SUB", [x, mean], [diff], schema_fb.SubOptionsT())
    builder.add_operator("MUL", [diff, diff], [sq], _mul())
    builder.add_operator("SUM", [sq, axes], [sum2], _reducer(False))
    builder.add_operator("MUL", [sum2, inv_n], [var], _mul())
    builder.add_operator("ADD", [var, eps], [var_eps], _add())
    builder.add_operator("RSQRT", [var_eps], [inv_std_2d])
    builder.add_operator("RESHAPE", [inv_std_2d, shape_4d], [inv_std])
    builder.add_operator("MUL", [inv_std, gamma], [scale], _mul())
    builder.add_operator("MUL", [mean, neg_one], [neg_mean], _mul())
    builder.add_operator("MUL", [scale, neg_mean], [shift], _mul())
    builder.add_operator("MUL", [x, scale], [scaled_x], _mul())
    builder.add_operator("ADD", [scaled_x, shift], [y], _add())
    model = builder.build()
    subgraph = model.subgraph(0)
    self.assertEqual(
        precision.protected_ops(subgraph, REGISTRY), set(subgraph.ops)
    )
    _run(model, FP16)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.CAST), 0)

  def test_scalar_1d_rsqrt_stays_float16(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1,))
    y = builder.add_output("y", (1,))
    builder.add_operator("RSQRT", [x], [y])
    model = builder.build()
    subgraph = model.subgraph(0)
    self.assertEqual(precision.protected_ops(subgraph, REGISTRY), set())

  @parameterized.parameters("POW", "MUL")
  def test_rms_norm_protects_only_the_statistic(self, square):
    model = _rms_norm(square).build()
    subgraph = model.subgraph(0)
    residual, *norm = subgraph.ops
    self.assertEqual(precision.protected_ops(subgraph, REGISTRY), set(norm))
    _run(model, FP16)
    # The residual stream stays float16 and is widened at the squared term
    # and at the normalization.
    self.assertEqual(residual.outputs[0].element_type, ElementType.FLOAT16)
    self.assertEqual(norm[0].inputs[0].name, "x/float32")
    self.assertEqual(norm[0].outputs[0].element_type, ElementType.FLOAT32)
    self.assertEqual(norm[-1].outputs[0].element_type, ElementType.FLOAT32)

  @parameterized.named_parameters(
      ("layer_norm_tf", lambda: _layer_norm("tf")),
      ("layer_norm_torch", lambda: _layer_norm("torch")),
      (
          "layer_norm_torch_squared_difference",
          lambda: _layer_norm("torch_sqdiff"),
      ),
      ("rms_norm_pow", lambda: _rms_norm("POW")),
      ("rms_norm_mul", lambda: _rms_norm("MUL")),
  )
  def test_normalization_costs_two_casts(self, make):
    model = make().build()
    subgraph = model.subgraph(0)
    residual = subgraph.ops[0]
    options = CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16)
    _run(model, options)
    # One CAST widens the residual stream into the cone, one narrows the
    # normalized result; the residual ADD itself stays float16.
    self.assertEqual(test_util.count_ops(subgraph, OpCode.CAST), 2)
    self.assertEqual(residual.outputs[0].element_type, ElementType.FLOAT16)
    self.assertEqual(test_util.producer(subgraph.outputs[0]).code, OpCode.CAST)

  def test_pow_with_another_exponent_is_no_squared_term(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 3, 8))
    three = builder.add_constant("three", np.array([3.0], np.float32))
    cube = builder.add_tensor("cube", (1, 3, 8))
    axis = builder.add_constant("axis", np.array([-1], np.int32))
    moment = builder.add_tensor("moment", (1, 3, 1))
    y = builder.add_output("y", (1, 3, 1))
    builder.add_operator("POW", [x, three], [cube])
    builder.add_operator("MEAN", [cube, axis], [moment], _reducer())
    builder.add_operator("RSQRT", [moment], [y])
    subgraph = builder.build().subgraph(0)
    pow_op, mean, rsqrt = subgraph.ops
    protected = precision.protected_ops(subgraph, REGISTRY)
    self.assertEqual(protected, {mean, rsqrt})
    self.assertNotIn(pow_op, protected)

  def test_group_norm_leaves_the_feature_map_float16(self):
    builder = ModelBuilder()
    h = builder.add_input("h", (1, 4, 4, 8))
    a = builder.add_input("a", (1, 4, 4, 8))
    x = builder.add_tensor("x", (1, 4, 4, 8))
    shape = builder.add_constant("shape", np.array([1, 16, 2, 4], np.int32))
    grouped = builder.add_tensor("grouped", (1, 16, 2, 4))
    axes = builder.add_constant("axes", np.array([1, 3], np.int32))
    mean = builder.add_tensor("mean", (1, 1, 2, 1))
    sq = builder.add_tensor("sq", (1, 16, 2, 4))
    var = builder.add_tensor("var", (1, 1, 2, 1))
    eps = builder.add_constant("eps", np.array([1e-5], np.float32))
    var_eps = builder.add_tensor("var_eps", (1, 1, 2, 1))
    inv = builder.add_tensor("inv", (1, 1, 2, 1))
    centered = builder.add_tensor("centered", (1, 16, 2, 4))
    y = builder.add_output("y", (1, 16, 2, 4))
    builder.add_operator("ADD", [h, a], [x], _add())
    builder.add_operator("RESHAPE", [x, shape], [grouped])
    builder.add_operator("MEAN", [grouped, axes], [mean], _reducer())
    builder.add_operator("SQUARED_DIFFERENCE", [grouped, mean], [sq])
    builder.add_operator("MEAN", [sq, axes], [var], _reducer())
    builder.add_operator("ADD", [var, eps], [var_eps], _add())
    builder.add_operator("RSQRT", [var_eps], [inv])
    builder.add_operator(
        "SUB", [grouped, mean], [centered], schema_fb.SubOptionsT()
    )
    builder.add_operator("MUL", [centered, inv], [y], _mul())
    subgraph = builder.build().subgraph(0)
    residual, reshape, *norm = subgraph.ops
    protected = precision.protected_ops(subgraph, REGISTRY)
    self.assertEqual(protected, set(norm))
    self.assertNotIn(residual, protected)
    self.assertNotIn(reshape, protected)

  def test_variance_written_as_moment_difference(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 8))
    axis = builder.add_constant("axis", np.array([1], np.int32))
    sq = builder.add_tensor("sq", (2, 8))
    second = builder.add_tensor("second", (2, 1))
    first = builder.add_tensor("first", (2, 1))
    first_sq = builder.add_tensor("first_sq", (2, 1))
    var = builder.add_tensor("var", (2, 1))
    y = builder.add_output("y", (2, 1))
    builder.add_operator("MUL", [x, x], [sq], _mul())
    builder.add_operator("MEAN", [sq, axis], [second], _reducer())
    builder.add_operator("MEAN", [x, axis], [first], _reducer())
    builder.add_operator("MUL", [first, first], [first_sq], _mul())
    builder.add_operator(
        "SUB", [second, first_sq], [var], schema_fb.SubOptionsT()
    )
    builder.add_operator("RSQRT", [var], [y])
    subgraph = builder.build().subgraph(0)
    self.assertEqual(
        precision.protected_ops(subgraph, REGISTRY), set(subgraph.ops)
    )

  def test_rsqrt_of_an_unreduced_value_stays_float16(self):
    builder = ModelBuilder()
    h = builder.add_input("h", (2, 8))
    a = builder.add_input("a", (2, 8))
    x = builder.add_tensor("x", (2, 8))
    eps = builder.add_constant("eps", np.array([1e-6], np.float32))
    x_eps = builder.add_tensor("x_eps", (2, 8))
    inv = builder.add_tensor("inv", (2, 8))
    y = builder.add_output("y", (2, 8))
    builder.add_operator("ADD", [h, a], [x], _add())
    builder.add_operator("ADD", [x, eps], [x_eps], _add())
    builder.add_operator("RSQRT", [x_eps], [inv])
    builder.add_operator("MUL", [x, inv], [y], _mul())
    subgraph = builder.build().subgraph(0)
    self.assertEqual(precision.protected_ops(subgraph, REGISTRY), set())

  @parameterized.named_parameters(
      ("small_rank_reducing_mean", (2, 16), False, False),
      ("large_rank_reducing_mean", (2, 256), False, True),
      ("small_mean_keeping_its_rank", (2, 16), True, True),
  )
  def test_variance_cone_needs_float32(self, shape, keep_dims, protected):
    builder = ModelBuilder()
    x = builder.add_input("x", shape)
    axis = builder.add_constant("axis", np.array([1], np.int32))
    sq = builder.add_tensor("sq", shape)
    var = builder.add_tensor("var", (2, 1) if keep_dims else (2,))
    y = builder.add_output("y", (2, 1) if keep_dims else (2,))
    builder.add_operator("MUL", [x, x], [sq], _mul())
    builder.add_operator("MEAN", [sq, axis], [var], _reducer(keep_dims))
    builder.add_operator("RSQRT", [var], [y])
    subgraph = builder.build().subgraph(0)
    self.assertEqual(
        precision.protected_ops(subgraph, REGISTRY),
        set(subgraph.ops) if protected else set(),
    )

  def test_l2_normalization_is_protected_alone(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 8))
    r = builder.add_tensor("r", (2, 8))
    y = builder.add_output("y", (2, 8))
    builder.add_operator("RELU", [x], [r])
    builder.add_operator(
        "L2_NORMALIZATION", [r], [y], schema_fb.L2NormOptionsT()
    )
    model = builder.build()
    subgraph = model.subgraph(0)
    relu, l2 = subgraph.ops
    self.assertEqual(precision.protected_ops(subgraph, REGISTRY), {l2})
    _run(model, FP16)
    self.assertEqual(
        test_util.structure(subgraph),
        [
            ("CAST", ("x",)),
            ("RELU", ("x/float16",)),
            ("CAST", ("r",)),
            ("L2_NORMALIZATION", ("r/float32",)),
        ],
    )
    self.assertEqual(relu.outputs[0].element_type, ElementType.FLOAT16)

  def test_reductions_alone_are_not_protected(self):
    for name in ("SUM", "MEAN"):
      with self.subTest(name):
        builder = ModelBuilder()
        x = builder.add_input("x", (1, 8, 8, 4))
        axes = builder.add_constant("axes", np.array([1, 2], np.int32))
        y = builder.add_output("y", (1, 4))
        builder.add_operator(name, [x, axes], [y], _reducer(False))
        subgraph = builder.build().subgraph(0)
        self.assertEqual(precision.protected_ops(subgraph, REGISTRY), set())

  def test_clamped_constants_are_reported(self):
    with self.assertWarnsRegex(
        precision.PrecisionWarning, r"clamped 1 float32 constant.*'c'"
    ):
      _run(
          _float_graph_with_constant(np.array([1.0e6, 0.5, 0.25], np.float32)),
          FP16,
      )

  def test_constants_in_float16_range_are_not_reported(self):
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      _run(_float_graph().build(), FP16)
    self.assertEmpty([
        w for w in caught if issubclass(w.category, precision.PrecisionWarning)
    ])

  def test_internal_qdq_staircase_is_stripped_in_fp16(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4))
    h0 = builder.add_tensor("h0", (1, 4))
    q = builder.add_tensor(
        "q", (1, 4), ElementType.INT8, quantization_parameters=_Q(0.1, 0)
    )
    dq = builder.add_tensor("dq", (1, 4))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("RELU", [x], [h0])
    builder.add_operator("QUANTIZE", [h0], [q])
    builder.add_operator("DEQUANTIZE", [q], [dq])
    builder.add_operator("RELU", [dq], [y])
    subgraph = _run(builder.build(), FP16)
    self.assertEqual(
        test_util.op_names(subgraph), ["CAST", "RELU", "RELU", "CAST"]
    )

  def test_sub_byte_qat_inserts_saturation_clamps_and_skips_same_scale_movement(
      self,
  ):
    qat_subgraph = _run(_sub_byte_qat_chain(ElementType.INT2).build(), FP16)
    # Input `q0`, intermediate `FULLY_CONNECTED` (`q1`), and output `q2` all
    # replace dynamic INT8 QDQ staircases with float16 `MAXIMUM` + `MINIMUM`
    # saturation clamps and port `CAST`s; only the two INT2 weight constants
    # keep `DEQUANTIZE`, and the two same-scale `RESHAPE`s add no extra clamps.
    self.assertEqual(test_util.count_ops(qat_subgraph, OpCode.MAXIMUM), 3)
    self.assertEqual(test_util.count_ops(qat_subgraph, OpCode.MINIMUM), 3)
    self.assertEqual(test_util.count_ops(qat_subgraph, OpCode.QUANTIZE), 0)
    self.assertEqual(test_util.count_ops(qat_subgraph, OpCode.DEQUANTIZE), 2)
    self.assertEqual(test_util.count_ops(qat_subgraph, OpCode.CAST), 2)

    # An INT8-weight PTQ graph with the exact same topology inserts no QAT
    # saturation clamps under FP16.
    ptq_subgraph = _run(_sub_byte_qat_chain(ElementType.INT8).build(), FP16)
    self.assertEqual(test_util.count_ops(ptq_subgraph, OpCode.MAXIMUM), 0)
    self.assertEqual(test_util.count_ops(ptq_subgraph, OpCode.MINIMUM), 0)
    self.assertEqual(test_util.count_ops(ptq_subgraph, OpCode.QUANTIZE), 2)
    self.assertEqual(test_util.count_ops(ptq_subgraph, OpCode.DEQUANTIZE), 4)

  def test_sub_byte_qat_converts_internal_same_scale_transpose_to_float16(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2, 4))
    w = builder.add_constant(
        "w",
        np.array([[1, -2, 0, 1], [-1, 1, -2, 0]], np.int8),
        ElementType.INT2,
        quantization_parameters=_Q([0.25, 0.5], 0, 0),
    )
    qx = builder.add_tensor(
        "qx", (1, 2, 4), ElementType.INT8, quantization_parameters=_Q(0.1, 0)
    )
    qh = builder.add_tensor(
        "qh", (1, 2, 2), ElementType.INT8, quantization_parameters=_Q(0.05, 0)
    )
    perm = builder.add_constant("perm", np.array([0, 2, 1], np.int32))
    qt = builder.add_tensor(
        "qt", (1, 2, 2), ElementType.INT8, quantization_parameters=_Q(0.05, 0)
    )
    ft = builder.add_tensor("ft", (1, 2, 2), ElementType.FLOAT32)
    y = builder.add_output("y", (1, 2, 2))
    fc_opts = schema_fb.FullyConnectedOptionsT()
    fc_opts.keepNumDims = True
    builder.add_operator("QUANTIZE", [x], [qx])
    builder.add_operator("FULLY_CONNECTED", [qx, w], [qh], fc_opts)
    builder.add_operator("TRANSPOSE", [qh, perm], [qt])
    builder.add_operator("DEQUANTIZE", [qt], [ft])
    builder.add_operator("RELU", [ft], [y])

    sg = _run(builder.build(), FP16)
    self.assertEqual(test_util.count_ops(sg, OpCode.QUANTIZE), 0)
    self.assertEqual(test_util.count_ops(sg, OpCode.DEQUANTIZE), 1)
    tr_op = test_util.ops_of(sg, OpCode.TRANSPOSE)[0]
    self.assertEqual(tr_op.inputs[0].element_type, ElementType.FLOAT16)
    self.assertEqual(tr_op.outputs[0].element_type, ElementType.FLOAT16)

  def test_sub_byte_qat_strips_explicit_qdq_staircase_into_floating_clamps(
      self,
  ):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4))
    w = builder.add_constant(
        "w",
        np.array([[1, -2, 0, 1], [-1, 1, -2, 0]], np.int8),
        ElementType.INT2,
        quantization_parameters=_Q([0.25, 0.5], 0, 0),
    )
    h0 = builder.add_tensor("h0", (1, 2), ElementType.FLOAT32)
    qh = builder.add_tensor(
        "qh", (1, 2), ElementType.INT8, quantization_parameters=_Q(0.05, 0)
    )
    h1 = builder.add_tensor("h1", (1, 2), ElementType.FLOAT32)
    y = builder.add_output("y", (1, 2))
    builder.add_operator("FULLY_CONNECTED", [x, w], [h0])
    builder.add_operator("QUANTIZE", [h0], [qh])
    builder.add_operator("DEQUANTIZE", [qh], [h1])
    builder.add_operator("RELU", [h1], [y])

    fp16_sg = _run(builder.build(), FP16)
    self.assertEqual(test_util.count_ops(fp16_sg, OpCode.QUANTIZE), 0)
    self.assertEqual(test_util.count_ops(fp16_sg, OpCode.DEQUANTIZE), 1)
    self.assertEqual(test_util.count_ops(fp16_sg, OpCode.MAXIMUM), 1)
    self.assertEqual(test_util.count_ops(fp16_sg, OpCode.MINIMUM), 1)

    cont_model = builder.build()
    precision.precision_pass(cont_model, PER_OP, REGISTRY)
    self.assertTrue(precision.strip_internal_activation_qdq(cont_model))
    cont_sg = cont_model.subgraph(0)
    self.assertEqual(test_util.count_ops(cont_sg, OpCode.QUANTIZE), 0)
    self.assertEqual(test_util.count_ops(cont_sg, OpCode.MAXIMUM), 1)
    self.assertEqual(test_util.count_ops(cont_sg, OpCode.MINIMUM), 1)

  def test_preamble_dequantizes_are_sunk_to_first_consumer_in_fp16(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4))
    w1 = builder.add_constant(
        "w1", np.ones((1, 4), np.int8), quantization_parameters=_Q(0.5, 0)
    )
    w2 = builder.add_constant(
        "w2", np.ones((1, 4), np.int8), quantization_parameters=_Q(0.25, 0)
    )
    h = builder.add_tensor("h", (1, 4))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("ADD", [x, w1], [h], _add())
    builder.add_operator("MUL", [h, w2], [y], _mul())
    subgraph = _run(builder.build(), FP16)
    self.assertEqual(
        test_util.op_names(subgraph),
        ["CAST", "DEQUANTIZE", "ADD", "DEQUANTIZE", "MUL", "CAST"],
    )


class ScaledSumTest(parameterized.TestCase):

  def _assert_kept(self, subgraph: ir.Subgraph):
    self.assertLen(test_util.ops_of(subgraph, OpCode.SUM), 1)
    self.assertEmpty(test_util.ops_of(subgraph, OpCode.MEAN))

  def test_mul_consumer(self):
    subgraph = _run(_scaled_sum(1.0 / 64.0).build(), FP16)
    self.assertEqual(
        test_util.op_names(subgraph), ["CAST", "MEAN", "MUL", "CAST"]
    )
    mean, mul = subgraph.ops[1:3]
    self.assertEqual(mul.inputs[0], mean.outputs[0])
    self.assertEqual(mean.outputs[0].element_type, ElementType.FLOAT16)
    self.assertFalse(test_util.options(mean).keepDims)
    np.testing.assert_array_equal(test_util.weights(mul.inputs[1]), [1.0])
    self.assertEqual(mul.inputs[1].name, "c/mean_scale")

  def test_scale_on_the_left(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 4))
    c = builder.add_constant("c", np.full((4,), 0.5, np.float32))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(False))
    builder.add_operator("MUL", [c, summed], [y], _mul())
    subgraph = _run(builder.build(), FP16)
    mul = test_util.ops_of(subgraph, OpCode.MUL)[0]
    np.testing.assert_array_equal(test_util.weights(mul.inputs[0]), [32.0] * 4)

  def test_fully_connected_consumer(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 4))
    w_values = np.arange(12, dtype=np.float32).reshape(3, 4) / 64.0
    w = builder.add_constant("w", w_values)
    b = builder.add_constant("b", np.array([1.0, 2.0, 3.0], np.float32))
    y = builder.add_output("y", (1, 3))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(False))
    builder.add_operator(
        "FULLY_CONNECTED",
        [summed, w, b],
        [y],
        schema_fb.FullyConnectedOptionsT(),
    )
    subgraph = _run(builder.build(), FP16)
    self.assertEmpty(test_util.ops_of(subgraph, OpCode.SUM))
    fc = test_util.ops_of(subgraph, OpCode.FULLY_CONNECTED)[0]
    self.assertEqual(test_util.producer(fc.inputs[0]).code, OpCode.MEAN)
    np.testing.assert_array_equal(
        test_util.weights(fc.inputs[1]), w_values * 64.0
    )
    np.testing.assert_array_equal(test_util.weights(fc.inputs[2]), [1, 2, 3])

  def test_reshape_between_sum_and_mul(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 1, 1, 4))
    shape = builder.add_constant("shape", np.array([1, 4], np.int32))
    flat = builder.add_tensor("flat", (1, 4))
    c = builder.add_constant("c", np.array([1.0 / 64.0], np.float32))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(True))
    builder.add_operator("RESHAPE", [summed, shape], [flat])
    builder.add_operator("MUL", [flat, c], [y], _mul())
    subgraph = _run(builder.build(), FP16)
    self.assertEqual(
        test_util.op_names(subgraph),
        ["CAST", "MEAN", "RESHAPE", "MUL", "CAST"],
    )
    mean, reshape, mul = subgraph.ops[1:4]
    self.assertEqual(reshape.inputs[0], mean.outputs[0])
    np.testing.assert_array_equal(test_util.weights(mul.inputs[1]), [1.0])

  def test_fused_activation_of_the_consumer_is_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 4))
    c = builder.add_constant("c", np.array([1.0 / 64.0], np.float32))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(False))
    builder.add_operator(
        "MUL", [summed, c], [y], _mul(schema_fb.ActivationFunctionType.RELU)
    )
    subgraph = _run(builder.build(), FP16)
    mul = test_util.ops_of(subgraph, OpCode.MUL)[0]
    self.assertEqual(test_util.producer(mul.inputs[0]).code, OpCode.MEAN)
    self.assertEqual(
        test_util.options(mul).fusedActivationFunction,
        schema_fb.ActivationFunctionType.RELU,
    )

  @parameterized.named_parameters(
      ("infinite_scale", np.inf),
      ("nan_scale", np.nan),
      ("scale_overflowing_float16", 2048.0),
  )
  def test_scale_must_stay_finite_in_float16(self, scale):
    self._assert_kept(_run(_scaled_sum(scale).build(), FP16))

  def test_sum_with_another_use_is_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 4))
    c = builder.add_constant("c", np.array([1.0 / 64.0], np.float32))
    y = builder.add_output("y", (1, 4))
    z = builder.add_output("z", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(False))
    builder.add_operator("MUL", [summed, c], [y], _mul())
    builder.add_operator("RELU", [summed], [z])
    self._assert_kept(_run(builder.build(), FP16))

  def test_sum_that_is_an_output_is_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_output("summed", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(False))
    self._assert_kept(_run(builder.build(), FP16))

  def test_reshape_with_another_use_is_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 1, 1, 4))
    shape = builder.add_constant("shape", np.array([1, 4], np.int32))
    flat = builder.add_output("flat", (1, 4))
    c = builder.add_constant("c", np.array([1.0 / 64.0], np.float32))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(True))
    builder.add_operator("RESHAPE", [summed, shape], [flat])
    builder.add_operator("MUL", [flat, c], [y], _mul())
    self._assert_kept(_run(builder.build(), FP16))

  def test_runtime_scale_is_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    c = builder.add_input("c", (1,))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 4))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(False))
    builder.add_operator("MUL", [summed, c], [y], _mul())
    self._assert_kept(_run(builder.build(), FP16))

  def test_other_consumer_is_kept(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 8, 4))
    axes = builder.add_constant("axes", np.array([1, 2], np.int32))
    summed = builder.add_tensor("summed", (1, 4))
    c = builder.add_constant("c", np.array([1.0 / 64.0], np.float32))
    y = builder.add_output("y", (1, 4))
    builder.add_operator("SUM", [x, axes], [summed], _reducer(False))
    builder.add_operator("ADD", [summed, c], [y], _add())
    self._assert_kept(_run(builder.build(), FP16))

  def test_preserve_keeps_the_sum(self):
    self._assert_kept(_run(_scaled_sum().build(), CompilerOptions()))


class NarrowingTest(parameterized.TestCase):

  def _registry(self, **kwargs):
    return test_util.make_registry(
        Index=registry_lib.OpRegistration(test_util.must_not_lower, **kwargs)
    )

  def _model(self, values, element_type=ElementType.INT32, uses=1):
    builder = ModelBuilder()
    x = builder.add_input("x", (3,))
    c = builder.add_constant("c", values, element_type)
    for index in range(uses):
      y = builder.add_output(f"y{index}", (3,))
      builder.add_operator("Index", [x, c], [y])
    return builder.build()

  def test_narrowable_constant_becomes_int16(self):
    for element_type, dtype in (
        (ElementType.INT32, np.int32),
        (ElementType.INT64, np.int64),
    ):
      with self.subTest(element_type.name):
        subgraph = _run(
            self._model(np.array([1, -2, 300], dtype), element_type, uses=2),
            FP16,
            self._registry(narrowable_inputs=(1,)),
        )
        c = test_util.tensor_by_name(subgraph, "c")
        self.assertEqual(c.element_type, ElementType.INT16)
        np.testing.assert_array_equal(test_util.weights(c), [1, -2, 300])

  @parameterized.named_parameters(
      ("not_narrowable", {}, np.array([1, 2, 3], np.int32), FP16),
      (
          "parameter",
          {"parameter_inputs": (1,)},
          np.array([1, 2], np.int32),
          FP16,
      ),
      (
          "too_wide",
          {"narrowable_inputs": (1,)},
          np.array([1, 40000], np.int32),
          FP16,
      ),
      (
          "preserve",
          {"narrowable_inputs": (1,)},
          np.array([1, 2], np.int32),
          CompilerOptions(),
      ),
  )
  def test_constant_is_kept(self, traits, values, options):
    subgraph = _run(self._model(values), options, self._registry(**traits))
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "c").element_type, ElementType.INT32
    )

  def test_mixed_uses_keep_the_constant(self):
    registry = test_util.make_registry(
        Index=registry_lib.OpRegistration(
            test_util.must_not_lower, narrowable_inputs=(1,)
        ),
        Other=registry_lib.OpRegistration(test_util.must_not_lower),
    )
    builder = ModelBuilder()
    x = builder.add_input("x", (3,))
    c = builder.add_constant("c", np.array([1, 2, 3], np.int32))
    y = builder.add_output("y", (3,))
    z = builder.add_output("z", (3,))
    builder.add_operator("Index", [x, c], [y])
    builder.add_operator("Other", [x, c], [z])
    subgraph = _run(builder.build(), FP16, registry)
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "c").element_type, ElementType.INT32
    )

  def test_wide_output_concatenation_stays_float32(self):
    subgraph = _run(_wide_output_concat().build(), FP16, REGISTRY)
    concat_op = test_util.producer(subgraph.outputs[0])
    self.assertEqual(concat_op.code, OpCode.CONCATENATION)
    self.assertEqual(concat_op.outputs[0].element_type, ElementType.FLOAT32)

  def test_wide_output_concatenation_is_float16_under_fp16_ports(self):
    options = CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16)
    subgraph = _run(_wide_output_concat().build(), options, REGISTRY)
    concat_op = test_util.producer(subgraph.outputs[0])
    self.assertEqual(concat_op.code, OpCode.CONCATENATION)
    self.assertEqual(concat_op.outputs[0].element_type, ElementType.FLOAT16)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.CAST), 0)

  def test_topk_v2_stays_float32(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 16))
    k = builder.add_constant("k", np.array(4, dtype=np.int32))
    vals = builder.add_output("vals", (2, 4))
    idxs = builder.add_output("idxs", (2, 4), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x, k], [vals, idxs])
    subgraph = _run(builder.build(), FP16, REGISTRY)
    topk_ops = [op for op in subgraph.ops if op.code == OpCode.TOPK_V2]
    self.assertLen(topk_ops, 1)
    self.assertEqual(topk_ops[0].inputs[0].element_type, ElementType.FLOAT32)
    self.assertEqual(topk_ops[0].outputs[0].element_type, ElementType.FLOAT32)

  def test_topk_v2_post_sampler_stays_float32(self):
    subgraph = _run(_topk_sampler().build(), FP16, REGISTRY)
    for code in (OpCode.TOPK_V2, OpCode.MUL, OpCode.ADD, OpCode.ARG_MAX):
      ops = test_util.ops_of(subgraph, code)
      self.assertLen(ops, 1)
      self.assertEqual(ops[0].inputs[0].element_type, ElementType.FLOAT32)

  def test_topk_v2_non_sampler_consumers_stay_float16(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (16,))
    temp = builder.add_input("temp", (1,))
    noise = builder.add_input("noise", (4,))
    weight = builder.add_input("weight", (4,))
    residual = builder.add_input("residual", (4,))
    k = builder.add_constant("k", np.array(4, dtype=np.int32))
    axis = builder.add_constant("axis", np.array(0, dtype=np.int32))
    vals = builder.add_tensor("vals", (4,))
    idxs = builder.add_output("idxs", (4,), ElementType.INT32)
    scaled = builder.add_tensor("scaled", (4,))
    noisy = builder.add_tensor("noisy", (4,))
    picked = builder.add_output("picked", (), ElementType.INT32)
    weighted = builder.add_tensor("weighted", (4,))
    out = builder.add_output("out", (4,))
    builder.add_operator("TOPK_V2", [x, k], [vals, idxs])
    # Sampling path ending at ARG_MAX -> stays float32.
    builder.add_operator("MUL", [vals, temp], [scaled], _mul())
    builder.add_operator("ADD", [scaled, noise], [noisy], _add())
    arg_max_opts = schema_fb.ArgMaxOptionsT()
    arg_max_opts.outputType = schema_fb.TensorType.INT32
    builder.add_operator("ARG_MAX", [noisy, axis], [picked], arg_max_opts)
    # Non-sampling arithmetic branch -> stays float16.
    builder.add_operator("MUL", [vals, weight], [weighted], _mul())
    builder.add_operator("ADD", [weighted, residual], [out], _add())

    subgraph = _run(builder.build(), FP16, REGISTRY)
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "scaled").element_type,
        ElementType.FLOAT32,
    )
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "noisy").element_type,
        ElementType.FLOAT32,
    )
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "weighted").element_type,
        ElementType.FLOAT16,
    )
    self.assertEqual(
        test_util.tensor_by_name(subgraph, "out/float16").element_type,
        ElementType.FLOAT16,
    )


class PassPropertiesTest(parameterized.TestCase):

  _CASES: tuple[tuple[Callable[[], ModelBuilder], CompilerOptions], ...] = (
      (_quantized_chain, PER_OP),
      (_quantized_chain, BOUNDARY),
      (_quantized_chain, FP16),
      (_sub_byte_qat_chain, FP16),
      (_float_graph, FP16),
      (
          _float_graph,
          CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16),
      ),
      (_rotary, FP16),
      (
          _rotary,
          CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16),
      ),
      (_rms_norm, FP16),
      (_scaled_sum, FP16),
      (_wide_output_concat, FP16),
      (
          _wide_output_concat,
          CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16),
      ),
      (_topk_sampler, FP16),
      (
          _topk_sampler,
          CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16),
      ),
  )

  def test_idempotent(self):
    for make, options in self._CASES:
      with self.subTest(f"{make.__name__}-{options}"):
        model = make().build()
        precision.precision_pass(model, options, REGISTRY)
        once = test_util.fingerprint(model)
        precision.precision_pass(model, options, REGISTRY)
        self.assertEqual(test_util.fingerprint(model), once)

  def test_deterministic(self):
    for make, options in self._CASES:
      with self.subTest(f"{make.__name__}-{options}"):
        first, second = make().build(), make().build()
        precision.precision_pass(first, options, REGISTRY)
        precision.precision_pass(second, options, REGISTRY)
        self.assertEqual(
            test_util.fingerprint(first), test_util.fingerprint(second)
        )

  def test_fits_narrow(self):
    self.assertTrue(precision.fits_narrow(np.array([-32768, 32767])))
    self.assertFalse(precision.fits_narrow(np.array([32768])))
    self.assertFalse(precision.fits_narrow(np.array([], np.int32)))

  def test_decomposition_subgraphs_are_not_mutated(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4))
    scale = builder.add_constant("scale", np.ones((4,), np.float32))
    y = builder.add_output("y", (2, 4))

    decomp = builder.add_subgraph("rms_norm_decomp")
    dx = decomp.add_input("dx", (2, 4))
    dscale = decomp.add_input("dscale", (4,))
    dq_const = decomp.add_constant(
        "dq_c",
        np.ones((2, 4), np.int8),
        quantization_parameters=_Q(0.5, 0),
    )
    dtmp = decomp.add_tensor(
        "dtmp", (2, 4), ElementType.INT8, quantization_parameters=_Q(0.5, 0)
    )
    dy = decomp.add_output("dy", (2, 4))
    decomp.add_operator("ADD", [dq_const, dq_const], [dtmp], _add())
    decomp.add_operator("MUL", [dx, dscale], [dy], _mul())

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )
    model = builder.build()
    decomp_before = test_util.fingerprint(model)[2:]
    _run(model, FP16)
    self.assertEqual(test_util.fingerprint(model)[2:], decomp_before)
    decomp_sg = model.subgraph(1)
    self.assertEqual(test_util.op_names(decomp_sg), ["ADD", "MUL"])
    self.assertEqual(decomp_sg.inputs[0].element_type, ElementType.FLOAT32)
    self.assertEqual(decomp_sg.outputs[0].element_type, ElementType.FLOAT32)


if __name__ == "__main__":
  googletest.main()
