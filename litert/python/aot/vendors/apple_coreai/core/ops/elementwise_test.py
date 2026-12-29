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

"""Compile-and-run tests for ops.elementwise."""

import math
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import elementwise
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.ops import shape as shape_ops
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

Activation = schema_fb.ActivationFunctionType
CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
QuantParams = schema_fb.QuantizationParametersT
UnsupportedConfigurationError = common.UnsupportedConfigurationError
quantization = tflite_model_builder.quantization

_REGISTRY = registry.build_registry(
    elementwise.REGISTRATIONS, shape_ops.REGISTRATIONS, quant.REGISTRATIONS
)
# Floating element types the IR may carry (float16 after the precision pass).
_FLOATS = (
    ("f32", ElementType.FLOAT32, np.float32),
    ("f16", ElementType.FLOAT16, np.float16),
)

_erf = np.vectorize(math.erf, otypes=[np.float64])


def _rng() -> np.random.Generator:
  return np.random.default_rng(20261009)


def _quantize(
    values: np.ndarray, scale: float, zero_point: int, dtype: Any = np.int8
) -> np.ndarray:
  info = np.iinfo(dtype)
  codes = np.rint(np.asarray(values, np.float64) / scale) + zero_point
  return np.clip(codes, info.min, info.max).astype(dtype)


def _dequantize(codes: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
  return (codes.astype(np.float64) - zero_point) * scale


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
  shifted = np.exp(values - values.max(axis=axis, keepdims=True))
  return shifted / shifted.sum(axis=axis, keepdims=True)


def _gelu(values: np.ndarray) -> np.ndarray:
  return 0.5 * values * (1.0 + _erf(values / math.sqrt(2.0)))


def _gelu_tanh(values: np.ndarray) -> np.ndarray:
  inner = math.sqrt(2.0 / math.pi) * (values + 0.044715 * values**3)
  return 0.5 * values * (1.0 + np.tanh(inner))


def _hard_swish(values: np.ndarray) -> np.ndarray:
  return values * np.clip(values + 3.0, 0.0, 6.0) / 6.0


def _l2_normalize(values: np.ndarray) -> np.ndarray:
  norm = np.sqrt(np.sum(values * values, axis=-1, keepdims=True))
  return values / np.maximum(norm, 1e-6)


def _sigmoid(values: np.ndarray) -> np.ndarray:
  return 1.0 / (1.0 + np.exp(-values))


def _relu(values: np.ndarray) -> np.ndarray:
  return np.maximum(values, 0.0)


def _squared_difference(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
  return (lhs - rhs) ** 2


def _unary_model(
    name: str,
    shape: tuple[int, ...],
    options: Any = None,
    *,
    input_type: ElementType = ElementType.FLOAT32,
    output_type: ElementType | None = None,
    input_quantization: QuantParams | None = None,
) -> bytes:
  builder = ModelBuilder()
  x = builder.add_input(
      "x", shape, input_type, quantization_parameters=input_quantization
  )
  y = builder.add_output(
      "y", shape, input_type if output_type is None else output_type
  )
  builder.add_operator(name, [x], [y], options)
  return builder.to_bytes()


def _binary_model(
    name: str,
    lhs_shape: tuple[int, ...],
    rhs_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
    options: Any = None,
    *,
    tensor_type: ElementType = ElementType.FLOAT32,
    rhs_type: ElementType | None = None,
    output_type: ElementType | None = None,
    rhs_constant: np.ndarray | None = None,
    lhs_quantization: QuantParams | None = None,
) -> bytes:
  builder = ModelBuilder()
  lhs = builder.add_input(
      "lhs", lhs_shape, tensor_type, quantization_parameters=lhs_quantization
  )
  rhs_type = tensor_type if rhs_type is None else rhs_type
  if rhs_constant is None:
    rhs = builder.add_input("rhs", rhs_shape, rhs_type)
  else:
    rhs = builder.add_constant("rhs", rhs_constant, rhs_type, shape=rhs_shape)
  out = builder.add_output(
      "out", out_shape, tensor_type if output_type is None else output_type
  )
  builder.add_operator(name, [lhs, rhs], [out], options)
  return builder.to_bytes()


def _dequantized_input(
    builder: ModelBuilder,
    name: str,
    shape: tuple[int, ...],
    element_type: ElementType,
    params: QuantParams,
    *,
    constant: np.ndarray | None = None,
) -> int:
  """A quantized input (or constant) followed by an explicit DEQUANTIZE."""
  if constant is None:
    stored = builder.add_input(
        name, shape, element_type, quantization_parameters=params
    )
  else:
    stored = builder.add_constant(
        name, constant, element_type, quantization_parameters=params
    )
  real = builder.add_tensor(f"{name}_real", shape)
  builder.add_operator("DEQUANTIZE", [stored], [real])
  return real


def _quantized_output(
    builder: ModelBuilder,
    name: str,
    real: int,
    shape: tuple[int, ...],
    element_type: ElementType,
    params: QuantParams,
) -> None:
  """An explicit QUANTIZE of `real` into a quantized graph output."""
  stored = builder.add_output(
      name, shape, element_type, quantization_parameters=params
  )
  builder.add_operator("QUANTIZE", [real], [stored])


def _activation_options(name: str, activation: int) -> Any:
  options = {
      "ADD": schema_fb.AddOptionsT,
      "SUB": schema_fb.SubOptionsT,
      "MUL": schema_fb.MulOptionsT,
      "DIV": schema_fb.DivOptionsT,
  }[name]()
  options.fusedActivationFunction = activation
  return options


_INTS_32_64 = (
    ("int32", ElementType.INT32, np.int32),
    ("int64", ElementType.INT64, np.int64),
)


def _op_dtype_cases(ops, dtypes_list):
  cases = []
  for name, fn in ops:
    for label, element_type, dtype in dtypes_list:
      cases.append((f"{name.lower()}_{label}", name, fn, element_type, dtype))
  return cases


def _fused_activation_cases():
  cases = []
  for activation_name, activation, fn in (
      ("relu", Activation.RELU, _relu),
      ("relu6", Activation.RELU6, lambda v: np.clip(v, 0.0, 6.0)),
      (
          "relu_n1_to_1",
          Activation.RELU_N1_TO_1,
          lambda v: np.clip(v, -1, 1),
      ),
      ("tanh", Activation.TANH, np.tanh),
  ):
    for label, element_type, dtype in _FLOATS:
      cases.append(
          (f"{activation_name}_{label}", activation, fn, element_type, dtype)
      )
  return cases


class ElementwiseTest(op_test_harness.OpTestCase, parameterized.TestCase):

  # ------------------------------------------------------- binary arithmetic

  @parameterized.named_parameters(
      *_op_dtype_cases(
          (
              ("ADD", np.add),
              ("SUB", np.subtract),
              ("MUL", np.multiply),
              ("DIV", np.divide),
              ("POW", np.power),
              ("SQUARED_DIFFERENCE", _squared_difference),
              ("MAXIMUM", np.maximum),
              ("MINIMUM", np.minimum),
          ),
          _FLOATS,
      )
  )
  def test_binary_float_with_broadcasting(self, name, fn, element_type, dtype):
    rng = _rng()
    lhs = rng.uniform(0.5, 2.0, (2, 3)).astype(dtype)
    rhs = rng.uniform(-1.0, 2.0, (3,)).astype(dtype)
    model = _binary_model(
        name,
        (2, 3),
        (3,),
        (2, 3),
        schema_fb.PowOptionsT() if name == "POW" else None,
        tensor_type=element_type,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    self.assertEqual(outputs["out"].dtype, np.dtype(dtype))
    self.assert_outputs_close(
        outputs, {"out": fn(lhs.astype(np.float64), rhs.astype(np.float64))}
    )

  @parameterized.named_parameters(*_fused_activation_cases())
  def test_binary_fused_activation(self, activation, fn, element_type, dtype):
    lhs = np.linspace(-4.0, 8.0, 12, dtype=dtype).reshape(3, 4)
    rhs = np.full((4,), 0.5, dtype=dtype)
    model = _binary_model(
        "ADD",
        (3, 4),
        (4,),
        (3, 4),
        _activation_options("ADD", activation),
        tensor_type=element_type,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    self.assert_outputs_close(
        outputs, {"out": fn(lhs.astype(np.float64) + rhs)}
    )

  @parameterized.named_parameters(
      ("sub_relu6", "SUB", np.subtract, Activation.RELU6),
      ("mul_relu", "MUL", np.multiply, Activation.RELU),
      ("div_relu_n1_to_1", "DIV", np.divide, Activation.RELU_N1_TO_1),
  )
  def test_fused_activation_on_other_operators(self, name, fn, activation):
    lhs = np.linspace(-6.0, 9.0, 8, dtype=np.float32).reshape(2, 4)
    rhs = np.array([0.5, 2.0, -1.5, 3.0], np.float32)
    model = _binary_model(
        name, (2, 4), (4,), (2, 4), _activation_options(name, activation)
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    low, high = {
        Activation.RELU: (0.0, np.inf),
        Activation.RELU6: (0.0, 6.0),
        Activation.RELU_N1_TO_1: (-1.0, 1.0),
    }[activation]
    expected = np.clip(fn(lhs.astype(np.float64), rhs), low, high)
    self.assert_outputs_close(outputs, {"out": expected})

  @parameterized.named_parameters(
      *_op_dtype_cases(
          (
              ("ADD", np.add),
              ("SUB", np.subtract),
              ("MUL", np.multiply),
              ("SQUARED_DIFFERENCE", _squared_difference),
              ("MAXIMUM", np.maximum),
              ("MINIMUM", np.minimum),
          ),
          _INTS_32_64,
      )
  )
  def test_binary_integer_with_constant(self, name, fn, element_type, dtype):
    lhs = np.array([[1, -2, 300], [40000, 5, -6]], dtype=dtype)
    rhs = np.array([3, -4, 5], dtype=dtype)
    model = _binary_model(
        name,
        (2, 3),
        (3,),
        (2, 3),
        tensor_type=element_type,
        rhs_constant=rhs,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs])
    self.assertEqual(outputs["out"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"out": fn(lhs, rhs)})

  @parameterized.named_parameters(
      ("int32", ElementType.INT32, np.int32),
      ("int64", ElementType.INT64, np.int64),
  )
  def test_div_integer_truncates_toward_zero(self, element_type, dtype):
    lhs = np.array([[-7, -6, 7], [8, -1, 0]], dtype=dtype)
    rhs = np.array([3, -3, -2], dtype=dtype)
    model = _binary_model(
        "DIV",
        (2, 3),
        (3,),
        (2, 3),
        schema_fb.DivOptionsT(),
        tensor_type=element_type,
        rhs_constant=rhs,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs])
    expected = np.trunc(lhs.astype(np.float64) / rhs.astype(np.float64)).astype(
        dtype
    )
    self.assertEqual(outputs["out"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"out": expected})

  @parameterized.named_parameters(
      ("f32", ElementType.FLOAT32, np.float32),
      ("f16", ElementType.FLOAT16, np.float16),
      ("int32", ElementType.INT32, np.int32),
      ("int64", ElementType.INT64, np.int64),
  )
  def test_floor_div(self, element_type, dtype):
    lhs = np.array([[-7, -6, 7], [8, -1, 0]], dtype=dtype)
    rhs = np.array([3, -3, 2], dtype=dtype)
    model = _binary_model(
        "FLOOR_DIV",
        (2, 3),
        (3,),
        (2, 3),
        schema_fb.FloorDivOptionsT(),
        tensor_type=element_type,
        rhs_constant=rhs,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs])
    self.assertEqual(outputs["out"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"out": np.floor_divide(lhs, rhs)})

  @parameterized.named_parameters(
      ("f32", ElementType.FLOAT32, np.float32),
      ("f16", ElementType.FLOAT16, np.float16),
      ("int32", ElementType.INT32, np.int32),
      ("int64", ElementType.INT64, np.int64),
  )
  def test_floor_mod_dynamic_signed(self, element_type, dtype):
    lhs = np.array([[-7, -6, 7], [8, -1, 0]], dtype=dtype)
    rhs = np.array([3, -3, -2], dtype=dtype)
    model = _binary_model(
        "FLOOR_MOD",
        (2, 3),
        (3,),
        (2, 3),
        schema_fb.FloorModOptionsT(),
        tensor_type=element_type,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    self.assertEqual(outputs["out"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"out": np.mod(lhs, rhs)})

  @parameterized.named_parameters(
      ("f32", ElementType.FLOAT32, np.float32),
      ("f16", ElementType.FLOAT16, np.float16),
      ("int32", ElementType.INT32, np.int32),
      ("int64", ElementType.INT64, np.int64),
  )
  def test_floor_mod_positive_constant_rhs_fast_path(self, element_type, dtype):
    lhs = np.array([[-7, -6, 7], [8, -1, 0]], dtype=dtype)
    rhs = np.array([3, 4, 2], dtype=dtype)
    model = _binary_model(
        "FLOOR_MOD",
        (2, 3),
        (3,),
        (2, 3),
        schema_fb.FloorModOptionsT(),
        tensor_type=element_type,
        rhs_constant=rhs,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs])
    self.assertEqual(outputs["out"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"out": np.mod(lhs, rhs)})

  @parameterized.named_parameters(
      ("div_bool", "DIV", ElementType.BOOL),
      ("pow", "POW", ElementType.INT32),
      ("add_bool", "ADD", ElementType.BOOL),
      ("maximum_bool", "MAXIMUM", ElementType.BOOL),
      ("minimum_bool", "MINIMUM", ElementType.BOOL),
      ("floor_div_bool", "FLOOR_DIV", ElementType.BOOL),
      ("floor_mod_bool", "FLOOR_MOD", ElementType.BOOL),
  )
  def test_unsupported_binary_types_are_rejected(self, name, element_type):
    model = _binary_model(name, (2,), (2,), (2,), tensor_type=element_type)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        f"{name} on {element_type.name} tensors is not supported",
    )

  @parameterized.named_parameters(
      ("add", "ADD", np.add, ElementType.INT32),
      ("mul", "MUL", np.multiply, ElementType.INT32),
      (
          "div",
          "DIV",
          lambda a, b: np.trunc(a / b).astype(np.int32),
          ElementType.INT32,
      ),
      ("floor_mod", "FLOOR_MOD", np.mod, ElementType.INT32),
      ("equal", "EQUAL", np.equal, ElementType.BOOL),
      ("greater", "GREATER", np.greater, ElementType.BOOL),
      ("greater_equal", "GREATER_EQUAL", np.greater_equal, ElementType.BOOL),
      ("less_equal", "LESS_EQUAL", np.less_equal, ElementType.BOOL),
  )
  def test_narrowed_integer_constant_is_widened(self, name, fn, output_type):
    # Under FP16 the precision pass may store small INT32 constants of
    # narrowable operands as INT16.
    lhs = np.array([[-3, 0, 5], [70000, 2, -70000]], dtype=np.int32)
    rhs = np.array([-3, 1, 5], dtype=np.int16)
    model = _binary_model(
        name,
        (2, 3),
        (3,),
        (2, 3),
        tensor_type=ElementType.INT32,
        rhs_type=ElementType.INT16,
        output_type=output_type,
        rhs_constant=rhs,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs])
    expected = fn(lhs, rhs.astype(np.int32))
    self.assertEqual(outputs["out"].dtype, expected.dtype)
    self.assert_outputs_close(outputs, {"out": expected})

  def test_wider_integer_operand_is_rejected(self):
    model = _binary_model(
        "ADD",
        (2,),
        (2,),
        (2,),
        tensor_type=ElementType.INT32,
        rhs_type=ElementType.INT64,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"ADD: tensor 1 \('rhs'\) is INT64, which does not widen losslessly"
        " to INT32",
    )

  def test_integer_fused_activation_is_rejected(self):
    model = _binary_model(
        "ADD",
        (2,),
        (2,),
        (2,),
        _activation_options("ADD", Activation.RELU),
        tensor_type=ElementType.INT32,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        "ADD: fused activation RELU is not supported with integer operands",
    )

  def test_mixed_operand_types_are_rejected(self):
    # A float16 constant next to a float32 activation is not cast implicitly;
    # the precision pass makes such conversions explicit CAST operators.
    model = _binary_model(
        "MUL",
        (2,),
        (2,),
        (2,),
        rhs_type=ElementType.FLOAT16,
        rhs_constant=np.array([1.0, 2.0], np.float16),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"MUL: operands and results must share one element type, got tensor 0"
        r" \('lhs'\): FLOAT32, tensor 1 \('rhs'\): FLOAT16",
    )

  def test_quantized_operand_is_rejected(self):
    model = _binary_model(
        "ADD",
        (2,),
        (2,),
        (2,),
        tensor_type=ElementType.INT8,
        lhs_quantization=quantization(0.5, 1),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        lowering.QuantizedOperandError,
        r"ADD: input 0 \(tensor 0 \('lhs'\)\) is quantized INT8.*explicit"
        " DEQUANTIZE / QUANTIZE",
    )

  @parameterized.named_parameters(
      ("none", Activation.NONE), ("relu6", Activation.RELU6)
  )
  def test_quantized_add_through_explicit_conversions(self, activation):
    # The form the precision pass produces for a quantized ADD under
    # per-operator re-quantization.
    rng = _rng()
    lhs = rng.integers(-128, 128, (2, 6), dtype=np.int8)
    rhs = rng.integers(-128, 128, (6,), dtype=np.int8)
    builder = ModelBuilder()
    lhs_real = _dequantized_input(
        builder, "lhs", (2, 6), ElementType.INT8, quantization(0.05, -3)
    )
    rhs_real = _dequantized_input(
        builder, "rhs", (6,), ElementType.INT8, quantization(0.1, 5)
    )
    total = builder.add_tensor("total", (2, 6))
    builder.add_operator(
        "ADD",
        [lhs_real, rhs_real],
        [total],
        _activation_options("ADD", activation),
    )
    _quantized_output(
        builder, "out", total, (2, 6), ElementType.INT8, quantization(0.2, 1)
    )
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [lhs, rhs])
    real = _dequantize(lhs, 0.05, -3) + _dequantize(rhs, 0.1, 5)
    if activation == Activation.RELU6:
      real = np.clip(real, 0.0, 6.0)
    self.assertEqual(outputs["out"].dtype, np.dtype(np.int8))
    self.assert_outputs_close(
        outputs,
        {"out": _quantize(real, 0.2, 1)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  @parameterized.named_parameters(*((label, et) for label, et, _ in _FLOATS))
  def test_quantized_mul_with_constant_weight(self, element_type):
    # uint8 activation x int8 constant weight -> int8, computed in the
    # floating type the IR declares.
    rng = _rng()
    lhs = rng.integers(0, 256, (3, 4), dtype=np.uint8)
    weight = np.array([-100, -20, 30, 127], dtype=np.int8)
    builder = ModelBuilder()
    lhs_stored = builder.add_input(
        "lhs",
        (3, 4),
        ElementType.UINT8,
        quantization_parameters=quantization(0.02, 128),
    )
    weight_stored = builder.add_constant(
        "weight", weight, quantization_parameters=quantization(0.01, 0)
    )
    lhs_real = builder.add_tensor("lhs_real", (3, 4), element_type)
    weight_real = builder.add_tensor("weight_real", (4,), element_type)
    product = builder.add_tensor("product", (3, 4), element_type)
    builder.add_operator("DEQUANTIZE", [lhs_stored], [lhs_real])
    builder.add_operator("DEQUANTIZE", [weight_stored], [weight_real])
    builder.add_operator(
        "MUL", [lhs_real, weight_real], [product], schema_fb.MulOptionsT()
    )
    _quantized_output(
        builder,
        "out",
        product,
        (3, 4),
        ElementType.INT8,
        quantization(0.03, -5),
    )
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [lhs])
    real = _dequantize(lhs, 0.02, 128) * _dequantize(weight, 0.01, 0)
    self.assert_outputs_close(
        outputs,
        {"out": _quantize(real, 0.03, -5)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_rank_four_binary_in_any_layout(self):
    # Elementwise operators are layout agnostic: an NCHW-ordered operand
    # pair (as the layout pass leaves them) lowers like any other.
    rng = _rng()
    x = rng.standard_normal((2, 5, 3, 4), dtype=np.float32)
    bias = rng.standard_normal((5, 1, 1), dtype=np.float32)
    model = _binary_model(
        "ADD", (2, 5, 3, 4), (5, 1, 1), (2, 5, 3, 4), schema_fb.AddOptionsT()
    )
    outputs = self.compile_and_run(model, _REGISTRY, [x, bias])
    self.assert_outputs_close(outputs, {"out": x + bias})

  # ---------------------------------------------------------- unary functions

  @parameterized.named_parameters(
      *_op_dtype_cases(
          (
              ("RELU", _relu),
              ("RELU_0_TO_1", lambda v: np.clip(v, 0.0, 1.0)),
              ("LOGISTIC", _sigmoid),
              ("TANH", np.tanh),
              ("EXP", np.exp),
              ("ABS", np.abs),
              ("COS", np.cos),
              ("SIN", np.sin),
              ("HARD_SWISH", _hard_swish),
              ("L2_NORMALIZATION", _l2_normalize),
              ("SOFTMAX", _softmax),
          ),
          _FLOATS,
      )
  )
  def test_unary_float(self, name, fn, element_type, dtype):
    x = _rng().uniform(-5.0, 5.0, (3, 8)).astype(dtype)
    if name == "L2_NORMALIZATION":
      x[1] = 0.0  # Exercises the epsilon floor on a zero row.
    model = _unary_model(name, (3, 8), input_type=element_type)
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": fn(x.astype(np.float64))})

  @parameterized.named_parameters(
      *_op_dtype_cases(
          (
              ("LOG", np.log),
              ("SQRT", np.sqrt),
          ),
          _FLOATS,
      )
  )
  def test_positive_unary_float(self, name, fn, element_type, dtype):
    x = np.array([[0.25, 1.0, 4.0, 16.0], [0.5, 2.0, 9.0, 100.0]], dtype)
    outputs = self.compile_and_run(
        _unary_model(name, (2, 4), input_type=element_type), _REGISTRY, [x]
    )
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": fn(x.astype(np.float64))})

  @parameterized.named_parameters(
      ("int32", ElementType.INT32, np.int32),
      ("int64", ElementType.INT64, np.int64),
  )
  def test_abs_integer(self, element_type, dtype):
    x = np.array([[-100, 0, 42], [70000, -70000, -1]], dtype=dtype)
    outputs = self.compile_and_run(
        _unary_model("ABS", (2, 3), input_type=element_type), _REGISTRY, [x]
    )
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": np.abs(x)})

  @parameterized.named_parameters(
      *((label, et, dt) for label, et, dt in _FLOATS)
  )
  def test_sign_float_with_nan(self, element_type, dtype):
    x = np.array([[-3.5, -0.0, 0.0], [2.25, np.nan, -100.0]], dtype=dtype)
    outputs = self.compile_and_run(
        _unary_model("SIGN", (2, 3), input_type=element_type), _REGISTRY, [x]
    )
    actual = outputs["y"]
    self.assertEqual(actual.dtype, np.dtype(dtype))
    self.assertTrue(np.isnan(actual[1, 1]))
    expected = np.sign(x)
    mask = ~np.isnan(x)
    np.testing.assert_allclose(actual[mask], expected[mask])

  @parameterized.named_parameters(
      ("int8", ElementType.INT8, np.int8),
      ("int16", ElementType.INT16, np.int16),
      ("int32", ElementType.INT32, np.int32),
      ("int64", ElementType.INT64, np.int64),
  )
  def test_sign_integer(self, element_type, dtype):
    x = np.array([[-100, 0, 42], [127, -128, -1]], dtype=dtype)
    outputs = self.compile_and_run(
        _unary_model("SIGN", (2, 3), input_type=element_type), _REGISTRY, [x]
    )
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": np.sign(x)})

  @parameterized.named_parameters(
      ("bool", ElementType.BOOL),
      ("uint8", ElementType.UINT8),
  )
  def test_sign_unsupported_types_are_rejected(self, element_type):
    self.assert_lowering_fails(
        _unary_model("SIGN", (2,), input_type=element_type),
        _REGISTRY,
        UnsupportedConfigurationError,
        f"SIGN on {element_type.name} tensors is not supported",
    )

  @parameterized.named_parameters(
      ("alpha_0_2_f32", 0.2, ElementType.FLOAT32, np.float32),
      ("alpha_0_2_f16", 0.2, ElementType.FLOAT16, np.float16),
      ("negative_alpha", -0.5, ElementType.FLOAT32, np.float32),
      ("zero_alpha", 0.0, ElementType.FLOAT32, np.float32),
  )
  def test_leaky_relu(self, alpha, element_type, dtype):
    options = schema_fb.LeakyReluOptionsT()
    options.alpha = alpha
    x = np.linspace(-4.0, 4.0, 12, dtype=dtype).reshape(3, 4)
    outputs = self.compile_and_run(
        _unary_model("LEAKY_RELU", (3, 4), options, input_type=element_type),
        _REGISTRY,
        [x],
    )
    expected = np.where(x >= 0, x, x.astype(np.float64) * alpha)
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      *((label, et, dt) for label, et, dt in _FLOATS)
  )
  def test_elu(self, element_type, dtype):
    # Include values > 11 to verify float16 exp() does not overflow.
    x = np.array(
        [[-5.0, -1.0, -0.25, 0.0], [0.5, 2.0, 15.0, 20.0]], dtype=dtype
    )
    outputs = self.compile_and_run(
        _unary_model("ELU", (2, 4), input_type=element_type),
        _REGISTRY,
        [x],
    )
    x64 = x.astype(np.float64)
    expected = np.where(x64 >= 0.0, x64, np.exp(np.minimum(x64, 0.0)) - 1.0)
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      *((label, et, dt) for label, et, dt in _FLOATS)
  )
  def test_rsqrt(self, element_type, dtype):
    x = np.array([[0.25, 1.0, 4.0, 16.0], [0.01, 2.0, 9.0, 100.0]], dtype)
    outputs = self.compile_and_run(
        _unary_model("RSQRT", (2, 4), input_type=element_type), _REGISTRY, [x]
    )
    self.assert_outputs_close(
        outputs, {"y": 1.0 / np.sqrt(x.astype(np.float64))}
    )

  @parameterized.named_parameters(
      ("exact", False, _gelu, ElementType.FLOAT32, np.float32),
      ("tanh_approximation", True, _gelu_tanh, ElementType.FLOAT32, np.float32),
      ("exact_f16", False, _gelu, ElementType.FLOAT16, np.float16),
  )
  def test_gelu(self, approximate, fn, element_type, dtype):
    options = schema_fb.GeluOptionsT()
    options.approximate = approximate
    x = np.linspace(-4.0, 4.0, 16, dtype=dtype).reshape(2, 8)
    outputs = self.compile_and_run(
        _unary_model("GELU", (2, 8), options, input_type=element_type),
        _REGISTRY,
        [x],
    )
    self.assert_outputs_close(outputs, {"y": fn(x.astype(np.float64))})

  def test_gelu_without_options_is_exact(self):
    x = np.linspace(-3.0, 3.0, 6, dtype=np.float32)
    outputs = self.compile_and_run(_unary_model("GELU", (6,)), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": _gelu(x.astype(np.float64))})

  @parameterized.named_parameters(
      *((label, et, dt) for label, et, dt in _FLOATS)
  )
  def test_hard_swish_composite_lowering(self, element_type, dtype):
    options = CompilerOptions(lowerings={"HARD_SWISH": "composite"})
    x = np.linspace(-5.0, 5.0, 12, dtype=dtype).reshape(3, 4)
    compiled = self.compile_model(
        _unary_model("HARD_SWISH", (3, 4), input_type=element_type),
        _REGISTRY,
        options=options,
    )
    # The composite contract the CoreAI compiler pattern-matches.
    declaration = composites.composite_declaration_text(
        elementwise.HARD_SIGMOID_COMPOSITE, ["input"], ["output"]
    )
    self.assertEqual(
        declaration,
        '#coreai.composite_declaration<"hard_sigmoid" = {input_names ='
        ' ["input"], op_attrs = {version = 1 : si64}, output_names ='
        ' ["output"]}>',
    )
    self.assertIn(declaration, compiled.module_text)
    self.assertIn("hard_sigmoid_0", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assert_outputs_close(outputs, {"y": _hard_swish(x.astype(np.float64))})

  def test_hard_swish_primitive_lowering_has_no_composite(self):
    compiled = self.compile_model(
        _unary_model("HARD_SWISH", (4,)),
        _REGISTRY,
        options=CompilerOptions(lowerings={"HARD_SWISH": "primitive"}),
    )
    self.assertNotIn("composite_declaration", compiled.module_text)

  @parameterized.named_parameters(
      ("primitive", "primitive"), ("composite", "composite")
  )
  def test_hard_swish_float16_does_not_overflow(self, lowering_name):
    # `x * 6` exceeds the float16 range for these inputs; the result does not.
    x = np.array([-12000.0, -3.0, 11000.0, 12000.0, 60000.0], np.float16)
    outputs = self.compile_and_run(
        _unary_model("HARD_SWISH", (5,), input_type=ElementType.FLOAT16),
        _REGISTRY,
        [x],
        options=CompilerOptions(lowerings={"HARD_SWISH": lowering_name}),
    )
    self.assertTrue(np.all(np.isfinite(outputs["y"])))
    self.assert_outputs_close(outputs, {"y": _hard_swish(x.astype(np.float64))})

  def test_softmax_beta(self):
    options = schema_fb.SoftmaxOptionsT()
    options.beta = 0.5
    x = _rng().uniform(-3.0, 3.0, (2, 7)).astype(np.float32)
    outputs = self.compile_and_run(
        _unary_model("SOFTMAX", (2, 7), options), _REGISTRY, [x]
    )
    self.assert_outputs_close(outputs, {"y": _softmax(0.5 * x)})

  @parameterized.named_parameters(
      *((label, et, dt) for label, et, dt in _FLOATS)
  )
  def test_softmax_guarded_lowering_emits_maximum_barrier(
      self, element_type, dtype
  ):
    x = _rng().uniform(-5.0, 5.0, (2, 7)).astype(dtype)
    compiled = self.compile_model(
        _unary_model("SOFTMAX", (2, 7), input_type=element_type),
        _REGISTRY,
    )
    self.assertIn("coreai.softmax", compiled.module_text)
    self.assertIn(
        "coreai.decomposable.broadcasting_maximum", compiled.module_text
    )
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": _softmax(x.astype(np.float64))})

  @parameterized.named_parameters(
      *((label, et, dt) for label, et, dt in _FLOATS)
  )
  def test_softmax_primitive_lowering_omits_maximum_barrier(
      self, element_type, dtype
  ):
    x = _rng().uniform(-5.0, 5.0, (2, 7)).astype(dtype)
    compiled = self.compile_model(
        _unary_model("SOFTMAX", (2, 7), input_type=element_type),
        _REGISTRY,
        options=CompilerOptions(lowerings={"SOFTMAX": "primitive"}),
    )
    self.assertIn("coreai.softmax", compiled.module_text)
    self.assertNotIn(
        "coreai.decomposable.broadcasting_maximum", compiled.module_text
    )
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": _softmax(x.astype(np.float64))})

  @parameterized.named_parameters(
      ("softmax", "SOFTMAX", _softmax),
      ("l2_normalization", "L2_NORMALIZATION", _l2_normalize),
  )
  def test_last_axis_operators_on_rank_four(self, name, fn):
    x = _rng().uniform(-3.0, 3.0, (1, 2, 3, 4)).astype(np.float32)
    outputs = self.compile_and_run(
        _unary_model(name, (1, 2, 3, 4)), _REGISTRY, [x]
    )
    self.assert_outputs_close(outputs, {"y": fn(x.astype(np.float64))})

  @parameterized.named_parameters(
      ("logistic", "LOGISTIC", _sigmoid, 1 / 256, -128),
      ("tanh", "TANH", np.tanh, 1 / 128, 0),
      ("relu", "RELU", _relu, 0.1, -20),
      ("softmax", "SOFTMAX", _softmax, 1 / 256, -128),
      ("gelu", "GELU", _gelu, 0.05, -10),
  )
  def test_quantized_unary_through_explicit_conversions(
      self, name, fn, output_scale, output_zero_point
  ):
    codes = _rng().integers(-128, 128, (2, 8), dtype=np.int8)
    builder = ModelBuilder()
    real = _dequantized_input(
        builder, "x", (2, 8), ElementType.INT8, quantization(0.1, -20)
    )
    result = builder.add_tensor("result", (2, 8))
    builder.add_operator(name, [real], [result])
    _quantized_output(
        builder,
        "y",
        result,
        (2, 8),
        ElementType.INT8,
        quantization(output_scale, output_zero_point),
    )
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [codes])
    expected = _quantize(
        fn(_dequantize(codes, 0.1, -20)), output_scale, output_zero_point
    )
    self.assert_outputs_close(
        outputs,
        {"y": expected},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_l2_normalization_rejects_fused_activation(self):
    options = schema_fb.L2NormOptionsT()
    options.fusedActivationFunction = Activation.RELU
    self.assert_lowering_fails(
        _unary_model("L2_NORMALIZATION", (2, 2), options),
        _REGISTRY,
        UnsupportedConfigurationError,
        "L2_NORMALIZATION: fused activation RELU is not supported",
    )

  @parameterized.named_parameters(
      ("relu", "RELU"),
      ("relu_0_to_1", "RELU_0_TO_1"),
      ("leaky_relu", "LEAKY_RELU"),
      ("elu", "ELU"),
      ("tanh", "TANH"),
      ("exp", "EXP"),
      ("log", "LOG"),
      ("sqrt", "SQRT"),
      ("softmax", "SOFTMAX"),
      ("hard_swish", "HARD_SWISH"),
  )
  def test_unary_on_integers_is_rejected(self, name):
    self.assert_lowering_fails(
        _unary_model(name, (2,), input_type=ElementType.INT32),
        _REGISTRY,
        UnsupportedConfigurationError,
        f"{name} on INT32 tensors is not supported",
    )

  def test_abs_on_booleans_is_rejected(self):
    self.assert_lowering_fails(
        _unary_model("ABS", (2,), input_type=ElementType.BOOL),
        _REGISTRY,
        UnsupportedConfigurationError,
        "ABS on BOOL tensors is not supported",
    )

  def test_unary_output_type_must_match(self):
    self.assert_lowering_fails(
        _unary_model("TANH", (2,), output_type=ElementType.FLOAT16),
        _REGISTRY,
        ValueError,
        "TANH: operands and results must share one element type",
    )

  def test_softmax_rejects_scalars(self):
    self.assert_lowering_fails(
        _unary_model("SOFTMAX", ()),
        _REGISTRY,
        ValueError,
        "SOFTMAX needs an input of rank one or more",
    )

  @parameterized.named_parameters(
      ("cos", "COS", np.cos),
      ("sin", "SIN", np.sin),
  )
  def test_trigonometric_rotary_prefix(self, name, fn):
    # A rotary-embedding style prefix: positions -> CAST -> RESHAPE -> MUL by
    # inverse frequencies -> CONCATENATION -> COS/SIN -> CAST to float16.
    # The angles stay float32 (the precision pass protects that cone and
    # makes the float16 boundary an explicit CAST after the function).
    builder = ModelBuilder()
    positions = builder.add_input("positions", (4,), ElementType.INT32)
    as_float = builder.add_tensor("as_float", (4,))
    column = builder.add_tensor("column", (4, 1))
    frequencies = builder.add_constant(
        "inv_freq", np.array([[1.0, 0.25]], dtype=np.float32)
    )
    angles = builder.add_tensor("angles", (4, 2))
    both = builder.add_tensor("both", (4, 4))
    result = builder.add_tensor("result", (4, 4))
    y = builder.add_output("y", (4, 4), ElementType.FLOAT16)
    builder.add_operator("CAST", [positions], [as_float])
    reshape_options = schema_fb.ReshapeOptionsT()
    reshape_options.newShape = [4, 1]
    builder.add_operator("RESHAPE", [as_float], [column], reshape_options)
    builder.add_operator(
        "MUL", [column, frequencies], [angles], schema_fb.MulOptionsT()
    )
    concat_options = schema_fb.ConcatenationOptionsT()
    concat_options.axis = 1
    builder.add_operator(
        "CONCATENATION", [angles, angles], [both], concat_options
    )
    builder.add_operator(name, [both], [result])
    builder.add_operator("CAST", [result], [y])
    values = np.array([3001, 4097, 10001, 20001], dtype=np.int32)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [values])
    angle = values.astype(np.float64)[:, None] * np.array([1.0, 0.25])
    expected = fn(np.concatenate([angle, angle], axis=1))
    self.assert_outputs_close(outputs, {"y": expected})

  # -------------------------------------------------------------------- CAST

  @parameterized.named_parameters(
      (
          "float_to_int32_truncates",
          ElementType.FLOAT32,
          ElementType.INT32,
          np.array([1.7, -1.7, 2.5, -0.2], np.float32),
          np.array([1, -1, 2, 0], np.int32),
      ),
      (
          "int32_to_float",
          ElementType.INT32,
          ElementType.FLOAT32,
          np.array([-7, 0, 300, 70000], np.int32),
          np.array([-7.0, 0.0, 300.0, 70000.0], np.float32),
      ),
      (
          "float_to_bool",
          ElementType.FLOAT32,
          ElementType.BOOL,
          np.array([0.0, 0.5, -2.0, 1.0], np.float32),
          np.array([False, True, True, True]),
      ),
      (
          "bool_to_float",
          ElementType.BOOL,
          ElementType.FLOAT32,
          np.array([True, False, True, False]),
          np.array([1.0, 0.0, 1.0, 0.0], np.float32),
      ),
      (
          "int64_to_int32",
          ElementType.INT64,
          ElementType.INT32,
          np.array([-5, 0, 123456, 7], np.int64),
          np.array([-5, 0, 123456, 7], np.int32),
      ),
      (
          "int32_to_int64",
          ElementType.INT32,
          ElementType.INT64,
          np.array([-5, 0, 123456, 7], np.int32),
          np.array([-5, 0, 123456, 7], np.int64),
      ),
      (
          "float32_to_float16",
          ElementType.FLOAT32,
          ElementType.FLOAT16,
          np.array([1.0, -2.5, 1024.0, 0.1], np.float32),
          np.array([1.0, -2.5, 1024.0, 0.1], np.float16),
      ),
      (
          "float16_to_float32",
          ElementType.FLOAT16,
          ElementType.FLOAT32,
          np.array([1.0, -2.5, 1024.0, 0.1], np.float16),
          np.array([1.0, -2.5, 1024.0, 0.1], np.float16).astype(np.float32),
      ),
      (
          "identity",
          ElementType.INT32,
          ElementType.INT32,
          np.array([1, 2, 3, 4], np.int32),
          np.array([1, 2, 3, 4], np.int32),
      ),
      (
          "int32_to_uint32",
          ElementType.INT32,
          ElementType.UINT32,
          np.array([0, 1, 2, 3], np.int32),
          np.array([0, 1, 2, 3], np.uint32),
      ),
      (
          "uint32_to_int32",
          ElementType.UINT32,
          ElementType.INT32,
          np.array([0, 1, 2, 3], np.uint32),
          np.array([0, 1, 2, 3], np.int32),
      ),
  )
  def test_cast(self, input_type, output_type, values, expected):
    model = _unary_model(
        "CAST", (4,), input_type=input_type, output_type=output_type
    )
    outputs = self.compile_and_run(model, _REGISTRY, [values])
    self.assertEqual(outputs["y"].dtype, expected.dtype)
    self.assert_outputs_close(outputs, {"y": expected})

  def test_cast_chain_through_float16_keeps_the_public_port_float32(self):
    # The explicit boundary the precision pass inserts under fp16: int32 ->
    # float16 activation -> float32 public port.
    builder = ModelBuilder()
    x = builder.add_input("x", (3,), ElementType.INT32)
    half = builder.add_tensor("half", (3,), ElementType.FLOAT16)
    y = builder.add_output("y", (3,))
    builder.add_operator("CAST", [x], [half])
    builder.add_operator("CAST", [half], [y])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    self.assertEqual(compiled.output_specs[0].dtype, common.ca.float32)
    outputs = op_test_harness.run_graph(
        compiled, [np.array([1, -2, 1024], np.int32)]
    )
    self.assert_outputs_close(outputs, {"y": [1.0, -2.0, 1024.0]})

  def test_cast_rejects_quantized_tensors(self):
    model = _unary_model(
        "CAST",
        (2,),
        input_type=ElementType.INT8,
        output_type=ElementType.FLOAT32,
        input_quantization=quantization(0.5),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        lowering.QuantizedOperandError,
        r"CAST: input 0 \(tensor 0 \('x'\)\) is quantized INT8",
    )

  # ------------------------------------------------------------- comparisons

  @parameterized.named_parameters(
      *_op_dtype_cases(
          (
              ("EQUAL", np.equal),
              ("NOT_EQUAL", np.not_equal),
              ("LESS", np.less),
              ("GREATER", np.greater),
              ("LESS_EQUAL", np.less_equal),
              ("GREATER_EQUAL", np.greater_equal),
          ),
          _FLOATS,
      )
  )
  def test_comparison_float_with_broadcasting(
      self, name, fn, element_type, dtype
  ):
    lhs = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], dtype=dtype)
    rhs = np.array([1.0, 2.5, 3.0], dtype=dtype)
    model = _binary_model(
        name,
        (2, 3),
        (3,),
        (2, 3),
        tensor_type=element_type,
        output_type=ElementType.BOOL,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    self.assertEqual(outputs["out"].dtype, np.dtype(np.bool_))
    self.assert_outputs_close(outputs, {"out": fn(lhs, rhs)})

  @parameterized.named_parameters(
      *_op_dtype_cases(
          (
              ("LESS_EQUAL", np.less_equal),
              ("GREATER_EQUAL", np.greater_equal),
          ),
          _FLOATS,
      )
  )
  def test_ordering_comparison_float_nan_returns_false(
      self, name, fn, element_type, dtype
  ):
    lhs = np.array([np.nan, 1.0, np.nan, -2.0], dtype=dtype)
    rhs = np.array([1.0, np.nan, np.nan, -2.0], dtype=dtype)
    model = _binary_model(
        name,
        (4,),
        (4,),
        (4,),
        tensor_type=element_type,
        output_type=ElementType.BOOL,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    self.assert_outputs_close(outputs, {"out": fn(lhs, rhs)})

  @parameterized.named_parameters(
      *_op_dtype_cases(
          (
              ("EQUAL", np.equal),
              ("NOT_EQUAL", np.not_equal),
              ("LESS", np.less),
              ("GREATER", np.greater),
              ("LESS_EQUAL", np.less_equal),
              ("GREATER_EQUAL", np.greater_equal),
          ),
          _INTS_32_64,
      )
  )
  def test_comparison_integer_with_constant(
      self, name, fn, element_type, dtype
  ):
    lhs = np.array([[-3, 0, 5], [70000, 2, -70000]], dtype=dtype)
    rhs = np.array([-3, 1, 5], dtype=dtype)
    model = _binary_model(
        name,
        (2, 3),
        (3,),
        (2, 3),
        tensor_type=element_type,
        output_type=ElementType.BOOL,
        rhs_constant=rhs,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs])
    self.assert_outputs_close(outputs, {"out": fn(lhs, rhs)})

  @parameterized.named_parameters(
      ("equal", "EQUAL", np.equal), ("not_equal", "NOT_EQUAL", np.not_equal)
  )
  def test_comparison_on_booleans(self, name, fn):
    lhs = np.array([True, False, True, False])
    rhs = np.array([True, True, False, False])
    model = _binary_model(name, (4,), (4,), (4,), tensor_type=ElementType.BOOL)
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    self.assert_outputs_close(outputs, {"out": fn(lhs, rhs)})

  @parameterized.named_parameters(
      ("greater", "GREATER"),
      ("less", "LESS"),
      ("greater_equal", "GREATER_EQUAL"),
      ("less_equal", "LESS_EQUAL"),
  )
  def test_ordering_comparison_rejects_booleans(self, name):
    model = _binary_model(name, (4,), (4,), (4,), tensor_type=ElementType.BOOL)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        f"{name} on BOOL tensors is not supported",
    )

  # ------------------------------------------------------------ logical ops

  @parameterized.named_parameters(
      ("logical_and", "LOGICAL_AND", np.logical_and),
      ("logical_or", "LOGICAL_OR", np.logical_or),
  )
  def test_logical_binary_with_broadcasting(self, name, fn):
    lhs = np.array([[True, False, True], [False, False, True]])
    rhs = np.array([True, True, False])
    model = _binary_model(
        name, (2, 3), (3,), (2, 3), tensor_type=ElementType.BOOL
    )
    outputs = self.compile_and_run(model, _REGISTRY, [lhs, rhs])
    self.assertEqual(outputs["out"].dtype, np.dtype(np.bool_))
    self.assert_outputs_close(outputs, {"out": fn(lhs, rhs)})

  def test_logical_not(self):
    x = np.array([[True, False, True], [False, True, False]])
    model = _unary_model("LOGICAL_NOT", (2, 3), input_type=ElementType.BOOL)
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(np.bool_))
    self.assert_outputs_close(outputs, {"y": np.logical_not(x)})

  @parameterized.named_parameters(
      ("logical_and", "LOGICAL_AND"),
      ("logical_or", "LOGICAL_OR"),
  )
  def test_logical_binary_rejects_non_bool(self, name):
    model = _binary_model(name, (2,), (2,), (2,), tensor_type=ElementType.INT32)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        f"{name}: operand tensor 2 \\('out'\\) must be BOOL, got INT32",
    )

  def test_logical_not_rejects_non_bool(self):
    model = _unary_model("LOGICAL_NOT", (2,), input_type=ElementType.INT32)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"LOGICAL_NOT: operand tensor 1 \('y'\) must be BOOL, got INT32",
    )

  def test_quantized_comparison_through_explicit_dequantize(self):
    lhs = np.array([-10, 0, 10, 20], dtype=np.int8)
    rhs = np.array([-5, 0, 20, 10], dtype=np.int8)
    builder = ModelBuilder()
    lhs_real = _dequantized_input(
        builder, "lhs", (4,), ElementType.INT8, quantization(0.5, 0)
    )
    rhs_real = _dequantized_input(
        builder, "rhs", (4,), ElementType.INT8, quantization(0.25, 0)
    )
    out = builder.add_output("out", (4,), ElementType.BOOL)
    builder.add_operator("GREATER", [lhs_real, rhs_real], [out])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [lhs, rhs])
    self.assert_outputs_close(outputs, {"out": lhs * 0.5 > rhs * 0.25})  # pyrefly: ignore[unsupported-operation]

  def test_comparison_requires_boolean_output(self):
    model = _binary_model("EQUAL", (2,), (2,), (2,))
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"EQUAL: output tensor 2 \('out'\) must be BOOL, got FLOAT32",
    )

  def test_comparison_requires_matching_operand_types(self):
    model = _binary_model(
        "LESS",
        (2,),
        (2,),
        (2,),
        rhs_type=ElementType.INT32,
        output_type=ElementType.BOOL,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "LESS: operands and results must share one element type",
    )

  # ------------------------------------------------------------------ SELECT

  def _select_model(
      self,
      name: str,
      condition_shape: tuple[int, ...],
      value_shape: tuple[int, ...],
      element_type: ElementType = ElementType.FLOAT32,
      *,
      condition_type: ElementType = ElementType.BOOL,
      false_shape: tuple[int, ...] | None = None,
      out_shape: tuple[int, ...] | None = None,
  ) -> bytes:
    builder = ModelBuilder()
    condition = builder.add_input("condition", condition_shape, condition_type)
    on_true = builder.add_input("on_true", value_shape, element_type)
    on_false = builder.add_input(
        "on_false",
        value_shape if false_shape is None else false_shape,
        element_type,
    )
    out = builder.add_output(
        "out", value_shape if out_shape is None else out_shape, element_type
    )
    builder.add_operator(name, [condition, on_true, on_false], [out])
    return builder.to_bytes()

  @parameterized.named_parameters(
      *((label, et, dt) for label, et, dt in _FLOATS)
  )
  def test_select_v2_broadcasts_the_condition(self, element_type, dtype):
    condition = np.array([True, False, True])
    on_true = np.arange(6, dtype=dtype).reshape(2, 3)
    on_false = -on_true
    model = self._select_model("SELECT_V2", (3,), (2, 3), element_type)
    outputs = self.compile_and_run(
        model, _REGISTRY, [condition, on_true, on_false]
    )
    self.assert_outputs_close(
        outputs, {"out": np.where(condition, on_true, on_false)}
    )

  def test_select_v2_broadcasts_the_values(self):
    condition = np.array([[True], [False]])
    on_true = np.arange(3, dtype=np.float32)
    on_false = np.array([[-1.0], [-2.0]], np.float32)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("condition", (2, 1), ElementType.BOOL),
        builder.add_input("on_true", (3,)),
        builder.add_input("on_false", (2, 1)),
    ]
    out = builder.add_output("out", (2, 3))
    builder.add_operator("SELECT_V2", inputs, [out])
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [condition, on_true, on_false]
    )
    self.assert_outputs_close(
        outputs, {"out": np.where(condition, on_true, on_false)}
    )

  @parameterized.named_parameters(
      # (2,) also equals the trailing dimension of (2, 2); SELECT still
      # selects along the first axis.
      ("square", (2, 2)),
      ("rank3", (2, 3, 2)),
  )
  def test_select_matches_a_vector_condition_to_the_first_axis(
      self, value_shape
  ):
    condition = np.array([True, False])
    on_true = np.arange(np.prod(value_shape), dtype=np.float32).reshape(
        value_shape
    )
    on_false = -on_true - 1
    model = self._select_model("SELECT", (2,), value_shape)
    outputs = self.compile_and_run(
        model, _REGISTRY, [condition, on_true, on_false]
    )
    mask = condition.reshape((2,) + (1,) * (len(value_shape) - 1))
    self.assert_outputs_close(
        outputs, {"out": np.where(mask, on_true, on_false)}
    )

  @parameterized.named_parameters(("true", True), ("false", False))
  def test_select_with_a_scalar_condition(self, flag):
    on_true = np.arange(6, dtype=np.float32).reshape(2, 3)
    on_false = -on_true - 1
    builder = ModelBuilder()
    inputs = [
        builder.add_constant("condition", np.array(flag)),
        builder.add_input("on_true", (2, 3)),
        builder.add_input("on_false", (2, 3)),
    ]
    out = builder.add_output("out", (2, 3))
    builder.add_operator("SELECT", inputs, [out])
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [on_true, on_false]
    )
    self.assert_outputs_close(outputs, {"out": on_true if flag else on_false})

  @parameterized.named_parameters(
      ("int32", ElementType.INT32, np.int32),
      ("bool", ElementType.BOOL, np.bool_),
  )
  def test_select_with_equal_shapes(self, element_type, dtype):
    condition = np.array([[True, False], [False, True]])
    on_true = np.array([[1, 2], [3, 4]]).astype(dtype)
    on_false = np.array([[-1, 0], [-3, 0]]).astype(dtype)
    model = self._select_model("SELECT", (2, 2), (2, 2), element_type)
    outputs = self.compile_and_run(
        model, _REGISTRY, [condition, on_true, on_false]
    )
    self.assertEqual(outputs["out"].dtype, np.dtype(dtype))
    self.assert_outputs_close(
        outputs, {"out": np.where(condition, on_true, on_false)}
    )

  def test_select_quantized_through_explicit_conversions(self):
    condition = np.array([True, False, True, False])
    on_true = np.array([10, 20, 30, 40], dtype=np.int8)
    on_false = np.array([-10, -20, -30, -40], dtype=np.int8)
    params = quantization(0.5, 1)
    builder = ModelBuilder()
    cond = builder.add_input("condition", (4,), ElementType.BOOL)
    true_real = _dequantized_input(
        builder, "on_true", (4,), ElementType.INT8, params
    )
    false_real = _dequantized_input(
        builder, "on_false", (4,), ElementType.INT8, params
    )
    chosen = builder.add_tensor("chosen", (4,))
    builder.add_operator("SELECT_V2", [cond, true_real, false_real], [chosen])
    _quantized_output(builder, "out", chosen, (4,), ElementType.INT8, params)
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [condition, on_true, on_false]
    )
    self.assert_outputs_close(
        outputs, {"out": np.where(condition, on_true, on_false)}
    )

  def test_select_widens_a_narrowed_integer_branch(self):
    condition = np.array([True, False, False, True])
    on_true = np.array([100000, -7, 3, 9], np.int32)
    on_false = np.array([-1, 2, -3, 4], np.int16)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("condition", (4,), ElementType.BOOL),
        builder.add_input("on_true", (4,), ElementType.INT32),
        builder.add_constant("on_false", on_false),
    ]
    out = builder.add_output("out", (4,), ElementType.INT32)
    builder.add_operator("SELECT_V2", inputs, [out])
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [condition, on_true]
    )
    self.assert_outputs_close(
        outputs, {"out": np.where(condition, on_true, on_false)}
    )

  def test_select_requires_boolean_condition(self):
    model = self._select_model(
        "SELECT_V2", (2,), (2,), condition_type=ElementType.INT32
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"SELECT_V2: condition tensor 0 \('condition'\) must be BOOL",
    )

  def test_select_rejects_broadcasting_conditions(self):
    model = self._select_model("SELECT", (3,), (2, 3))
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"SELECT: condition shape \[3\] must be a scalar, equal the value"
        r" shape \[2, 3\]",
    )

  def test_select_rejects_broadcasting_values(self):
    model = self._select_model("SELECT", (2, 3), (2, 3), false_shape=(3,))
    self.assert_lowering_fails(
        model, _REGISTRY, ValueError, "SELECT: the values must have one shape"
    )

  # ---------------------------------------------------------------- registry

  def test_registration_traits(self):
    # name: (layout class, narrowable inputs, precision-sensitive inputs,
    #        handles fused activation)
    agnostic, opaque = LayoutClass.AGNOSTIC, LayoutClass.OPAQUE
    binary, select = (0, 1), (1, 2)
    expected = {
        "ADD": (agnostic, binary, (), False),
        "SUB": (agnostic, binary, (), False),
        "MUL": (agnostic, binary, (), False),
        "DIV": (agnostic, binary, (), False),
        "POW": (agnostic, (), (), False),
        "SQUARED_DIFFERENCE": (agnostic, binary, (), False),
        "MAXIMUM": (agnostic, binary, (), False),
        "MINIMUM": (agnostic, binary, (), False),
        "FLOOR_DIV": (agnostic, binary, (), False),
        "FLOOR_MOD": (agnostic, binary, (), False),
        "RELU": (agnostic, (), (), False),
        "RELU_0_TO_1": (agnostic, (), (), False),
        "LEAKY_RELU": (agnostic, (), (), False),
        "ELU": (agnostic, (), (), False),
        "LOGISTIC": (agnostic, (), (), False),
        "TANH": (agnostic, (), (), False),
        "GELU": (agnostic, (), (), False),
        "HARD_SWISH": (agnostic, (), (), False),
        "EXP": (agnostic, (), (), False),
        "LOG": (agnostic, (), (), False),
        "SQRT": (agnostic, (), (), False),
        "ABS": (agnostic, (), (), False),
        "SIGN": (agnostic, (), (), False),
        "RSQRT": (agnostic, (), (0,), False),
        "COS": (agnostic, (), (0,), False),
        "SIN": (agnostic, (), (0,), False),
        "CAST": (agnostic, (), (), False),
        "EQUAL": (agnostic, binary, (), False),
        "NOT_EQUAL": (agnostic, binary, (), False),
        "GREATER": (agnostic, binary, (), False),
        "LESS": (agnostic, binary, (), False),
        "GREATER_EQUAL": (agnostic, binary, (), False),
        "LESS_EQUAL": (agnostic, binary, (), False),
        "LOGICAL_AND": (agnostic, (), (), False),
        "LOGICAL_OR": (agnostic, (), (), False),
        "LOGICAL_NOT": (agnostic, (), (), False),
        "SELECT_V2": (agnostic, select, (), False),
        "SELECT": (opaque, select, (), False),
        "SOFTMAX": (opaque, (), (), False),
        # TFLite rejects L2_NORMALIZATION's fused activation; the translator
        # claims it so that it can reject it instead of lowering applying it.
        "L2_NORMALIZATION": (opaque, (), (0,), True),
    }
    self.assertEqual(set(elementwise.REGISTRATIONS), set(expected))
    for name, registration in elementwise.REGISTRATIONS.items():
      with self.subTest(name):
        self.assertEqual(
            (
                registration.layout_class,
                registration.narrowable_inputs,
                registration.precision_sensitive_inputs,
                registration.handles_fused_activation,
            ),
            expected[name],
        )
        self.assertEqual(registration.parameter_inputs, ())
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertFalse(registration.natively_quantized)
        self.assertEqual(registration.name, f"translate_{name.lower()}")


if __name__ == "__main__":
  googletest.main()
