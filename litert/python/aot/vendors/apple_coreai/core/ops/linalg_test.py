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

"""Compile-and-run tests for ops.linalg, through the default IR passes."""

from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import linalg
from litert.python.aot.vendors.apple_coreai.core.ops import test_util
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

Activation = schema_fb.ActivationFunctionType
CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
Precision = options_lib.Precision
UnsupportedConfigurationError = common.UnsupportedConfigurationError
quantization = tflite_model_builder.quantization

_REGISTRY = test_util.REGISTRY
_TRANSFORMS = test_util.TRANSFORMS
_LOWERINGS = ("matmul", "conv")
_FP16_TOLERANCE = op_test_harness.Tolerance(rtol=1e-2, atol=2e-2)


def _options(op: str, lowering_choice: str, **kwargs: Any) -> CompilerOptions:
  return CompilerOptions(lowerings={op: lowering_choice}, **kwargs)


def _fc_options(
    activation: int = Activation.NONE,
    keep_num_dims: bool = False,
    weights_format: int = 0,
    asymmetric_quantize_inputs: bool = False,
) -> schema_fb.FullyConnectedOptionsT:
  options = schema_fb.FullyConnectedOptionsT()
  options.fusedActivationFunction = activation
  options.keepNumDims = keep_num_dims
  options.weightsFormat = weights_format
  options.asymmetricQuantizeInputs = asymmetric_quantize_inputs
  return options


def _fc_model(
    x_shape: tuple[int, ...],
    weights: np.ndarray,
    bias: np.ndarray | None,
    out_shape: tuple[int, ...],
    options: Any,
    *,
    element_type: ElementType = ElementType.FLOAT32,
    runtime_weights: bool = False,
    weight_params: Any = None,
) -> ModelBuilder:
  builder = ModelBuilder()
  x = builder.add_input("x", x_shape, element_type)
  if runtime_weights:
    w = builder.add_input("w", weights.shape, element_type)
  else:
    w = builder.add_constant(
        "w", weights, quantization_parameters=weight_params
    )
  inputs = [x, w]
  if bias is not None:
    inputs.append(builder.add_constant("b", bias))
  y = builder.add_output("y", out_shape, element_type)
  builder.add_operator("FULLY_CONNECTED", inputs, [y], options)
  return builder


def _bmm_options(
    adj_x: bool = False, adj_y: bool = False
) -> schema_fb.BatchMatMulOptionsT:
  options = schema_fb.BatchMatMulOptionsT()
  options.adjX = adj_x
  options.adjY = adj_y
  return options


def _fully_connected_cases():
  """Named parameter cases for `test_fully_connected`."""
  cases = []
  for label, x_shape, keep, with_bias, activation in (
      ("rank2_bias", (3, 4), False, True, Activation.NONE),
      ("rank3_flattened_relu", (2, 3, 4), False, True, Activation.RELU),
      ("rank3_keep_num_dims", (2, 3, 4), True, False, Activation.NONE),
      ("rank4_flattened_into_k", (1, 2, 2, 3), False, True, Activation.RELU6),
  ):
    for choice in _LOWERINGS:
      cases.append(
          (f"{label}_{choice}", x_shape, keep, with_bias, activation, choice)
      )
  return cases


def _quantized_fc_cases():
  """Named parameter cases for `test_quantized_fully_connected_per_channel`."""
  cases = []
  for label, relu in (("plain", False), ("relu", True)):
    for choice in _LOWERINGS:
      cases.append((f"{label}_{choice}", relu, choice))
  return cases


def _bmm_runtime_cases():
  """Named parameter cases for `test_batch_matmul_runtime_operands`."""
  cases = []
  for label, lhs_shape, rhs_shape, adj_x, adj_y in (
      ("rank3", (2, 3, 4), (2, 4, 5), False, False),
      ("adj_x", (2, 4, 3), (2, 4, 5), True, False),
      ("adj_y", (2, 3, 4), (2, 5, 4), False, True),
      ("adj_both", (4, 3), (5, 4), True, True),
      ("broadcast_batch", (2, 1, 3, 4), (3, 4, 5), False, False),
  ):
    for choice in _LOWERINGS:
      cases.append(
          (f"{label}_{choice}", lhs_shape, rhs_shape, adj_x, adj_y, choice)
      )
  return cases


def _bmm_constant_rhs_cases():
  """Named parameter cases for `test_batch_matmul_constant_rhs`."""
  cases = []
  for label, lhs_shape, rhs_shape, adj_y in (
      ("shared_2d", (2, 3, 4), (4, 5), False),
      ("shared_unit_batch_adj_y", (2, 3, 4), (1, 5, 4), True),
      ("lhs_broadcast_to_unit_batches", (3, 4), (1, 1, 4, 5), False),
  ):
    for choice in _LOWERINGS:
      cases.append((f"{label}_{choice}", lhs_shape, rhs_shape, adj_y, choice))
  return cases


class LinalgTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def _run(self, model, inputs, *, options=None, **kwargs):
    return self.compile_and_run(
        model,
        _REGISTRY,
        inputs,
        options=options,
        transforms=_TRANSFORMS,
        **kwargs,
    )

  # ---------------------------------------------------------- FULLY_CONNECTED

  @parameterized.named_parameters(*_fully_connected_cases())
  def test_fully_connected(self, x_shape, keep, with_bias, activation, choice):
    rng = test_util.rng()
    k = 12 if x_shape == (1, 2, 2, 3) else 4
    x = rng.uniform(-1, 1, x_shape).astype(np.float32)
    w = rng.uniform(-1, 1, (5, k)).astype(np.float32)
    b = rng.uniform(-1, 1, (5,)).astype(np.float32) if with_bias else None
    product = x.reshape(-1, k).astype(np.float64) @ w.T
    if b is not None:
      product = product + b
    product = {
        Activation.NONE: lambda v: v,
        Activation.RELU: lambda v: np.maximum(v, 0),
        Activation.RELU6: lambda v: np.clip(v, 0, 6),
    }[activation](product)
    out_shape = (*x_shape[:-1], 5) if keep else product.shape
    model = _fc_model(
        x_shape, w, b, out_shape, _fc_options(activation, keep_num_dims=keep)
    )
    outputs = self._run(
        model.to_bytes(),
        [x],
        options=_options("FULLY_CONNECTED", choice),
        # LiteRT's shape inference assumes the last input dimension is K
        # (rows = product of the leading dimensions), which is wrong when the
        # input flattens into K; the declared output shape is kept.
        infer_shapes=x_shape[-1] == k,
    )
    self.assert_outputs_close(outputs, {"y": product.reshape(out_shape)})

  @parameterized.named_parameters(*((choice, choice) for choice in _LOWERINGS))
  def test_fully_connected_float16(self, choice):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (2, 8)).astype(np.float32)
    w = rng.uniform(-0.5, 0.5, (3, 8)).astype(np.float32)
    b = rng.uniform(-1, 1, (3,)).astype(np.float32)
    model = _fc_model((2, 8), w, b, (2, 3), _fc_options())
    outputs = self._run(
        model.to_bytes(),
        [x],
        options=_options("FULLY_CONNECTED", choice, precision=Precision.FP16),
    )
    self.assert_outputs_close(
        outputs,
        {"y": x.astype(np.float64) @ w.T + b},
        tolerance=_FP16_TOLERANCE,
    )

  @parameterized.named_parameters(*((choice, choice) for choice in _LOWERINGS))
  def test_fully_connected_runtime_weights(self, choice):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (2, 4)).astype(np.float32)
    w = rng.uniform(-1, 1, (3, 4)).astype(np.float32)
    model = _fc_model(
        (2, 4), w, None, (2, 3), _fc_options(), runtime_weights=True
    )
    outputs = self._run(
        model.to_bytes(), [x, w], options=_options("FULLY_CONNECTED", choice)
    )
    self.assert_outputs_close(outputs, {"y": x.astype(np.float64) @ w.T})

  @parameterized.named_parameters(*_quantized_fc_cases())
  def test_quantized_fully_connected_per_channel(self, relu, choice):
    rng = test_util.rng()
    x_params, y_params = (0.05, 4), (0.1, -2)
    x_codes = rng.integers(-128, 128, (3, 6)).astype(np.int8)
    w_codes = rng.integers(-127, 128, (4, 6)).astype(np.int8)
    w_scales = np.array([0.01, 0.02, 0.005, 0.015], np.float32)
    b_codes = rng.integers(-1000, 1000, (4,)).astype(np.int32)
    real = test_util.dequantize(x_codes, *x_params) @ test_util.dequantize(
        w_codes, w_scales, 0, 0
    ).T + test_util.dequantize(b_codes, w_scales * x_params[0])
    if relu:
      real = np.maximum(real, 0)
    builder = ModelBuilder()
    x = builder.add_input(
        "x",
        (3, 6),
        ElementType.INT8,
        quantization_parameters=quantization(*x_params),
    )
    w = builder.add_constant(
        "w", w_codes, quantization_parameters=quantization(w_scales, 0, 0)
    )
    b = builder.add_constant(
        "b",
        b_codes,
        quantization_parameters=quantization(w_scales * x_params[0], 0, 0),
    )
    y = builder.add_output(
        "y",
        (3, 4),
        ElementType.INT8,
        quantization_parameters=quantization(*y_params),
    )
    builder.add_operator(
        "FULLY_CONNECTED",
        [x, w, b],
        [y],
        _fc_options(Activation.RELU if relu else Activation.NONE),
    )
    outputs = self._run(
        builder.to_bytes(),
        [x_codes],
        options=_options("FULLY_CONNECTED", choice),
    )
    self.assert_outputs_close(
        outputs,
        {"y": test_util.quantize(real, *y_params)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_hybrid_fully_connected(self):
    # Float activations with INT8 per-channel weights (dynamic-range
    # quantization): the weights are dequantized, the product is float.
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (2, 4)).astype(np.float32)
    w_codes = rng.integers(-127, 128, (3, 4)).astype(np.int8)
    w_scales = np.array([0.01, 0.02, 0.03], np.float32)
    model = _fc_model(
        (2, 4),
        w_codes,
        None,
        (2, 3),
        _fc_options(asymmetric_quantize_inputs=True),
        weight_params=quantization(w_scales, 0, 0),
    )
    outputs = self._run(model.to_bytes(), [x])
    expected = (
        x.astype(np.float64) @ test_util.dequantize(w_codes, w_scales, 0, 0).T
    )
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(*((choice, choice) for choice in _LOWERINGS))
  def test_fully_connected_blockwise_int4_weights(self, choice):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (2, 16)).astype(np.float32)
    codes = rng.integers(-8, 8, (3, 16)).astype(np.int8)
    scales = rng.uniform(0.05, 0.2, (3, 4)).astype(np.float32)
    builder = ModelBuilder()
    xi = builder.add_input("x", (2, 16))
    w = builder.add_constant("w", codes, ElementType.INT4)
    y = builder.add_output("y", (2, 3))
    builder.add_operator("FULLY_CONNECTED", [xi, w], [y], _fc_options())
    model = builder.build()
    test_util.set_blockwise(model, "w", scales, 4)
    outputs = self._run(model, [x], options=_options("FULLY_CONNECTED", choice))
    weights = test_util.blockwise_dequantize(codes, scales, 4)
    self.assert_outputs_close(outputs, {"y": x.astype(np.float64) @ weights.T})

  def test_fully_connected_rejects_shuffled_weights(self):
    model = _fc_model(
        (1, 4),
        np.ones((2, 4), np.float32),
        None,
        (1, 2),
        _fc_options(weights_format=1),
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        UnsupportedConfigurationError,
        r"FULLY_CONNECTED: weights_format 1 \(shuffled\) is not supported",
        transforms=_TRANSFORMS,
    )

  def test_fully_connected_rejects_keep_num_dims_mismatch(self):
    model = _fc_model(
        (2, 2, 3),
        np.ones((2, 6), np.float32),
        None,
        (2, 2),
        _fc_options(keep_num_dims=True),
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        ValueError,
        r"FULLY_CONNECTED: keep_num_dims needs the last input dimension \(3\)"
        " to equal K=6",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_fully_connected_rejects_indivisible_input(self):
    model = _fc_model(
        (1, 5), np.ones((2, 4), np.float32), None, (1, 2), _fc_options()
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        ValueError,
        r"FULLY_CONNECTED: an input of shape \[1, 5\] cannot be flattened into"
        " rows of K=4",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_fully_connected_rejects_integer_tensors(self):
    model = _fc_model(
        (1, 4),
        np.ones((2, 4), np.int32),
        None,
        (1, 2),
        _fc_options(),
        element_type=ElementType.INT32,
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        UnsupportedConfigurationError,
        "FULLY_CONNECTED on INT32 tensors is not supported",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_fully_connected_rejects_wrong_weight_rank(self):
    model = _fc_model(
        (1, 4),
        np.ones((2, 2, 2), np.float32),
        None,
        (1, 2),
        _fc_options(),
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        ValueError,
        r"FULLY_CONNECTED: weights .* must have rank 2, got shape \[2, 2, 2\]",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_fully_connected_rejects_wrong_bias(self):
    model = _fc_model(
        (1, 4),
        np.ones((2, 4), np.float32),
        np.ones((3,), np.float32),
        (1, 2),
        _fc_options(),
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        ValueError,
        r"FULLY_CONNECTED: bias tensor 2 \('b'\) must have shape \[2\]",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ------------------------------------------------------------- BATCH_MATMUL

  def _bmm_model(
      self,
      lhs_shape: tuple[int, ...],
      rhs: np.ndarray | tuple[int, ...],
      out_shape: tuple[int, ...],
      options: Any,
      element_type: ElementType = ElementType.FLOAT32,
  ) -> bytes:
    builder = ModelBuilder()
    lhs = builder.add_input("lhs", lhs_shape, element_type)
    if isinstance(rhs, np.ndarray):
      rhs_index = builder.add_constant("rhs", rhs)
    else:
      rhs_index = builder.add_input("rhs", rhs, element_type)
    y = builder.add_output("y", out_shape, element_type)
    builder.add_operator("BATCH_MATMUL", [lhs, rhs_index], [y], options)
    return builder.to_bytes()

  @parameterized.named_parameters(*_bmm_runtime_cases())
  def test_batch_matmul_runtime_operands(
      self, lhs_shape, rhs_shape, adj_x, adj_y, choice
  ):
    rng = test_util.rng()
    lhs = rng.uniform(-1, 1, lhs_shape).astype(np.float32)
    rhs = rng.uniform(-1, 1, rhs_shape).astype(np.float32)
    a = np.swapaxes(lhs, -1, -2) if adj_x else lhs
    b = np.swapaxes(rhs, -1, -2) if adj_y else rhs
    expected = np.matmul(a.astype(np.float64), b)
    model = self._bmm_model(
        lhs_shape, rhs_shape, expected.shape, _bmm_options(adj_x, adj_y)
    )
    outputs = self._run(
        model, [lhs, rhs], options=_options("BATCH_MATMUL", choice)
    )
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(*_bmm_constant_rhs_cases())
  def test_batch_matmul_constant_rhs(self, lhs_shape, rhs_shape, adj_y, choice):
    rng = test_util.rng()
    lhs = rng.uniform(-1, 1, lhs_shape).astype(np.float32)
    rhs = rng.uniform(-1, 1, rhs_shape).astype(np.float32)
    b = np.swapaxes(rhs, -1, -2) if adj_y else rhs
    expected = np.matmul(lhs.astype(np.float64), b)
    model = self._bmm_model(
        lhs_shape, rhs, expected.shape, _bmm_options(adj_y=adj_y)
    )
    compiled = self.compile_model(
        model,
        _REGISTRY,
        options=_options("BATCH_MATMUL", choice),
        transforms=_TRANSFORMS,
    )
    self.assertEqual("conv2d" in compiled.module_text, choice == "conv")
    outputs = op_test_harness.run_graph(compiled, [lhs])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_batch_matmul_conv_falls_back_for_batched_rhs(self):
    rng = test_util.rng()
    lhs = rng.uniform(-1, 1, (2, 3, 4)).astype(np.float32)
    rhs = rng.uniform(-1, 1, (2, 4, 5)).astype(np.float32)
    model = self._bmm_model((2, 3, 4), rhs, (2, 3, 5), _bmm_options())
    with self.assertWarnsRegex(
        lowering.LoweringWarning, "needs a right-hand side without batch"
    ):
      outputs = self._run(
          model, [lhs], options=_options("BATCH_MATMUL", "conv")
      )
    self.assert_outputs_close(
        outputs, {"y": np.matmul(lhs.astype(np.float64), rhs)}
    )

  def test_batch_matmul_float16(self):
    rng = test_util.rng()
    lhs = rng.uniform(-1, 1, (2, 3, 8)).astype(np.float32)
    rhs = rng.uniform(-1, 1, (2, 8, 2)).astype(np.float32)
    model = self._bmm_model((2, 3, 8), (2, 8, 2), (2, 3, 2), _bmm_options())
    outputs = self._run(
        model, [lhs, rhs], options=CompilerOptions(precision=Precision.FP16)
    )
    self.assert_outputs_close(
        outputs,
        {"y": np.matmul(lhs.astype(np.float64), rhs)},
        tolerance=_FP16_TOLERANCE,
    )

  def test_quantized_batch_matmul(self):
    rng = test_util.rng()
    lhs = rng.integers(-128, 128, (2, 3, 4)).astype(np.int8)
    rhs = rng.integers(-128, 128, (2, 4, 2)).astype(np.int8)
    builder = ModelBuilder()
    a = builder.add_input(
        "lhs",
        lhs.shape,
        ElementType.INT8,
        quantization_parameters=quantization(0.02, 1),
    )
    b = builder.add_input(
        "rhs",
        rhs.shape,
        ElementType.INT8,
        quantization_parameters=quantization(0.03, -2),
    )
    y = builder.add_output(
        "y",
        (2, 3, 2),
        ElementType.INT8,
        quantization_parameters=quantization(0.05, 0),
    )
    builder.add_operator("BATCH_MATMUL", [a, b], [y], _bmm_options())
    outputs = self._run(builder.to_bytes(), [lhs, rhs])
    real = np.matmul(
        test_util.dequantize(lhs, 0.02, 1), test_util.dequantize(rhs, 0.03, -2)
    )
    self.assert_outputs_close(
        outputs,
        {"y": test_util.quantize(real, 0.05, 0)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_batch_matmul_rejects_contraction_mismatch(self):
    model = self._bmm_model((2, 3), (4, 5), (2, 5), _bmm_options())
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "BATCH_MATMUL: contraction dimensions differ after adjoints: K=3 and"
        " K=4",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_batch_matmul_rejects_rank_one(self):
    model = self._bmm_model((3,), (3, 2), (2,), _bmm_options())
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "BATCH_MATMUL operands must have rank 2 or more",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_batch_matmul_rejects_incompatible_batches(self):
    model = self._bmm_model((2, 3, 4), (3, 4, 5), (2, 3, 5), _bmm_options())
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"BATCH_MATMUL: batch dimensions \[2\] and \[3\] do not broadcast",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_batch_matmul_rejects_integer_tensors(self):
    model = self._bmm_model(
        (2, 2), (2, 2), (2, 2), _bmm_options(), ElementType.INT32
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        "BATCH_MATMUL on INT32 tensors is not supported",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ---------------------------------------------------------------- registry

  def test_registration_traits(self):
    self.assertEqual(
        set(linalg.REGISTRATIONS), {"FULLY_CONNECTED", "BATCH_MATMUL"}
    )
    for name, registration in linalg.REGISTRATIONS.items():
      with self.subTest(name):
        self.assertEqual(registration.layout_class, LayoutClass.OPAQUE)
        # Weights and biases may be dequantized at runtime.
        self.assertEqual(registration.parameter_inputs, ())
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertEqual(registration.narrowable_inputs, ())
        self.assertEqual(registration.precision_sensitive_inputs, ())
        self.assertFalse(registration.handles_fused_activation)
        self.assertFalse(registration.natively_quantized)


if __name__ == "__main__":
  googletest.main()
