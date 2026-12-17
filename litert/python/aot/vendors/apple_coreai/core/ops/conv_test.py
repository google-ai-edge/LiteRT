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

"""Compile-and-run tests for ops.conv, through the default IR passes.

Models are TFLite models (NHWC data, OHWI filters, quantized tensors); the
precision and layout passes turn them into the NCHW / CoreAI-layout IR the
translators lower, and results are compared with NumPy references of the
original TFLite semantics.
"""

from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import conv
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
SAME, VALID = test_util.SAME, test_util.VALID
UnsupportedConfigurationError = common.UnsupportedConfigurationError
quantization = tflite_model_builder.quantization

_REGISTRY = test_util.REGISTRY
_TRANSFORMS = test_util.TRANSFORMS
_FP16 = CompilerOptions(precision=Precision.FP16)
# Float16 accumulation over a few dozen products.
_FP16_TOLERANCE = op_test_harness.Tolerance(rtol=1e-2, atol=2e-2)


def _conv_options(
    padding: int = VALID,
    stride: tuple[int, int] = (1, 1),
    dilation: tuple[int, int] = (1, 1),
    activation: int = Activation.NONE,
) -> schema_fb.Conv2DOptionsT:
  options = schema_fb.Conv2DOptionsT()
  options.padding = padding
  options.strideH, options.strideW = stride
  options.dilationHFactor, options.dilationWFactor = dilation
  options.fusedActivationFunction = activation
  return options


def _depthwise_options(
    padding: int = VALID,
    stride: tuple[int, int] = (1, 1),
    dilation: tuple[int, int] = (1, 1),
    multiplier: int = 1,
    activation: int = Activation.NONE,
) -> schema_fb.DepthwiseConv2DOptionsT:
  options = schema_fb.DepthwiseConv2DOptionsT()
  options.padding = padding
  options.strideH, options.strideW = stride
  options.dilationHFactor, options.dilationWFactor = dilation
  options.depthMultiplier = multiplier
  options.fusedActivationFunction = activation
  return options


def _transpose_conv_options(
    padding: int = VALID,
    stride: tuple[int, int] = (1, 1),
    activation: int = Activation.NONE,
) -> schema_fb.TransposeConvOptionsT:
  options = schema_fb.TransposeConvOptionsT()
  options.padding = padding
  options.strideH, options.strideW = stride
  options.fusedActivationFunction = activation
  return options


def _float_conv_model(
    operator: str,
    x_shape: tuple[int, ...],
    weights: np.ndarray,
    bias: np.ndarray | None,
    out_shape: tuple[int, ...],
    options: Any,
    *,
    element_type: ElementType = ElementType.FLOAT32,
    runtime_weights: bool = False,
) -> bytes:
  builder = ModelBuilder()
  x = builder.add_input("x", x_shape, element_type)
  if runtime_weights:
    w = builder.add_input("w", weights.shape, element_type)
  else:
    w = builder.add_constant("w", weights)
  inputs = [x, w]
  if bias is not None:
    inputs.append(builder.add_constant("b", bias))
  y = builder.add_output("y", out_shape, element_type)
  builder.add_operator(operator, inputs, [y], options)
  return builder.to_bytes()


def _quantized_conv_model(
    operator: str,
    x_shape: tuple[int, ...],
    weight_codes: np.ndarray,
    weight_scales: np.ndarray,
    weight_axis: int,
    bias_codes: np.ndarray,
    out_shape: tuple[int, ...],
    options: Any,
    *,
    x_params: tuple[float, int],
    y_params: tuple[float, int],
) -> bytes:
  """An int8 model with per-channel weights and an INT32 bias."""
  builder = ModelBuilder()
  x = builder.add_input(
      "x",
      x_shape,
      ElementType.INT8,
      quantization_parameters=quantization(*x_params),
  )
  w = builder.add_constant(
      "w",
      weight_codes,
      quantization_parameters=quantization(weight_scales, 0, weight_axis),
  )
  b = builder.add_constant(
      "b",
      bias_codes,
      quantization_parameters=quantization(weight_scales * x_params[0], 0, 0),
  )
  y = builder.add_output(
      "y",
      out_shape,
      ElementType.INT8,
      quantization_parameters=quantization(*y_params),
  )
  builder.add_operator(operator, [x, w, b], [y], options)
  return builder.to_bytes()


class ConvTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def _run(self, model, inputs, *, options=None, **kwargs):
    return self.compile_and_run(
        model,
        _REGISTRY,
        inputs,
        options=options,
        transforms=_TRANSFORMS,
        **kwargs,
    )

  # ----------------------------------------------------------------- CONV_2D

  @parameterized.named_parameters(
      ("valid", VALID, (1, 1), (1, 1), False, Activation.NONE),
      ("same_stride2_bias_relu6", SAME, (2, 2), (1, 1), True, Activation.RELU6),
      ("same_dilation2", SAME, (1, 1), (2, 2), True, Activation.NONE),
      ("valid_stride_2x1_relu", VALID, (2, 1), (1, 1), True, Activation.RELU),
      ("same_odd_padding", SAME, (2, 2), (1, 1), False, Activation.TANH),
  )
  def test_conv_2d(self, padding, stride, dilation, with_bias, activation):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (2, 7, 6, 3)).astype(np.float32)
    w = rng.uniform(-1, 1, (4, 3, 2, 3)).astype(np.float32)
    b = rng.uniform(-1, 1, (4,)).astype(np.float32) if with_bias else None
    expected = test_util.conv2d_nhwc(
        x, w, b, stride=stride, dilation=dilation, padding=padding
    )
    expected = {
        Activation.NONE: lambda v: v,
        Activation.RELU: lambda v: np.maximum(v, 0),
        Activation.RELU6: lambda v: np.clip(v, 0, 6),
        Activation.TANH: np.tanh,
    }[activation](expected)
    model = _float_conv_model(
        "CONV_2D",
        x.shape,
        w,
        b,
        expected.shape,
        _conv_options(padding, stride, dilation, activation),
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_grouped_conv_2d(self):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 5, 5, 4)).astype(np.float32)
    w = rng.uniform(-1, 1, (6, 3, 3, 2)).astype(np.float32)  # 2 groups.
    b = rng.uniform(-1, 1, (6,)).astype(np.float32)
    expected = test_util.conv2d_nhwc(x, w, b, padding=SAME)
    model = _float_conv_model(
        "CONV_2D", x.shape, w, b, expected.shape, _conv_options(SAME)
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_conv_2d_float16(self):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 6, 6, 3)).astype(np.float32)
    w = rng.uniform(-0.5, 0.5, (4, 3, 3, 3)).astype(np.float32)
    b = rng.uniform(-1, 1, (4,)).astype(np.float32)
    expected = test_util.conv2d_nhwc(x, w, b, stride=(2, 2), padding=SAME)
    model = _float_conv_model(
        "CONV_2D", x.shape, w, b, expected.shape, _conv_options(SAME, (2, 2))
    )
    outputs = self._run(model, [x], options=_FP16)
    self.assert_outputs_close(
        outputs, {"y": expected}, tolerance=_FP16_TOLERANCE
    )

  def test_conv_2d_with_float16_tensors(self):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 4, 4, 2)).astype(np.float16)
    w = rng.uniform(-0.5, 0.5, (3, 2, 2, 2)).astype(np.float16)
    expected = test_util.conv2d_nhwc(x, w, None)
    model = _float_conv_model(
        "CONV_2D",
        x.shape,
        w,
        None,
        expected.shape,
        _conv_options(),
        element_type=ElementType.FLOAT16,
    )
    outputs = self._run(model, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(np.float16))
    self.assert_outputs_close(
        outputs, {"y": expected}, tolerance=_FP16_TOLERANCE
    )

  def test_conv_2d_runtime_weights(self):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 5, 5, 2)).astype(np.float32)
    w = rng.uniform(-1, 1, (3, 3, 3, 2)).astype(np.float32)
    expected = test_util.conv2d_nhwc(x, w, None, padding=SAME)
    model = _float_conv_model(
        "CONV_2D",
        x.shape,
        w,
        None,
        expected.shape,
        _conv_options(SAME),
        runtime_weights=True,
    )
    outputs = self._run(model, [x, w])
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("nchw_regions", options_lib.LayoutPolicy.NCHW),
      ("spatial_only", options_lib.LayoutPolicy.PRESERVE),
  )
  def test_conv_chain_in_both_layout_plans(self, activation_layout):
    # CONV_2D -> ADD -> CONV_2D: NCHW regions may span the ADD or not.
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 6, 6, 2)).astype(np.float32)
    w1 = rng.uniform(-1, 1, (3, 3, 3, 2)).astype(np.float32)
    w2 = rng.uniform(-1, 1, (2, 1, 1, 3)).astype(np.float32)
    shift = rng.uniform(-1, 1, (3,)).astype(np.float32)
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    h1 = builder.add_tensor("h1", (1, 6, 6, 3))
    h2 = builder.add_tensor("h2", (1, 6, 6, 3))
    y = builder.add_output("y", (1, 6, 6, 2))
    builder.add_operator(
        "CONV_2D",
        [xi, builder.add_constant("w1", w1)],
        [h1],
        _conv_options(SAME),
    )
    builder.add_operator(
        "ADD",
        [h1, builder.add_constant("shift", shift)],
        [h2],
        schema_fb.AddOptionsT(),
    )
    builder.add_operator(
        "CONV_2D", [h2, builder.add_constant("w2", w2)], [y], _conv_options()
    )
    options = CompilerOptions(activation_layout=activation_layout)
    outputs = self._run(builder.to_bytes(), [x], options=options)
    h = test_util.conv2d_nhwc(x, w1, None, padding=SAME) + shift
    self.assert_outputs_close(
        outputs, {"y": test_util.conv2d_nhwc(h, w2, None)}
    )

  @parameterized.named_parameters(
      ("same", SAME, (1, 1), Activation.NONE),
      ("valid_stride2_relu", VALID, (2, 2), Activation.RELU),
  )
  def test_quantized_conv_2d_per_channel(self, padding, stride, activation):
    rng = test_util.rng()
    x_params, y_params = (0.05, -3), (0.08, 2)
    x_codes = rng.integers(-128, 128, (1, 6, 6, 3)).astype(np.int8)
    w_codes = rng.integers(-127, 128, (4, 3, 3, 3)).astype(np.int8)
    w_scales = np.array([0.01, 0.02, 0.015, 0.03], np.float32)
    b_codes = rng.integers(-500, 500, (4,)).astype(np.int32)
    real = test_util.conv2d_nhwc(
        test_util.dequantize(x_codes, *x_params),
        test_util.dequantize(w_codes, w_scales, 0, 0),
        test_util.dequantize(b_codes, w_scales * x_params[0]),
        stride=stride,
        padding=padding,
    )
    if activation == Activation.RELU:
      real = np.maximum(real, 0)
    model = _quantized_conv_model(
        "CONV_2D",
        x_codes.shape,
        w_codes,
        w_scales,
        0,
        b_codes,
        real.shape,
        _conv_options(padding, stride, activation=activation),
        x_params=x_params,
        y_params=y_params,
    )
    outputs = self._run(model, [x_codes])
    self.assertEqual(outputs["y"].dtype, np.dtype(np.int8))
    self.assert_outputs_close(
        outputs,
        {"y": test_util.quantize(real, *y_params)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_conv_2d_blockwise_weights(self):
    # Block-wise INT4 filters cannot be permuted at their constant: the layout
    # pass transposes them after their DEQUANTIZE (non-constant weights).
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 5, 5, 8)).astype(np.float32)
    codes = rng.integers(-8, 8, (3, 3, 3, 8)).astype(np.int8)
    scales = rng.uniform(0.05, 0.2, (3, 3, 3, 2)).astype(np.float32)
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    w = builder.add_constant("w", codes, ElementType.INT4)
    y = builder.add_output("y", (1, 5, 5, 3))
    builder.add_operator("CONV_2D", [xi, w], [y], _conv_options(SAME))
    model = builder.build()
    test_util.set_blockwise(model, "w", scales, 4)
    outputs = self._run(model, [x])
    weights = test_util.blockwise_dequantize(codes, scales, 4)
    self.assert_outputs_close(
        outputs, {"y": test_util.conv2d_nhwc(x, weights, None, padding=SAME)}
    )

  def test_conv_2d_rejects_integer_tensors(self):
    model = _float_conv_model(
        "CONV_2D",
        (1, 3, 3, 1),
        np.ones((1, 1, 1, 1), np.int32),
        None,
        (1, 3, 3, 1),
        _conv_options(),
        element_type=ElementType.INT32,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        "CONV_2D on INT32 tensors is not supported",
        transforms=_TRANSFORMS,
    )

  def test_conv_2d_rejects_unknown_padding(self):
    model = _float_conv_model(
        "CONV_2D",
        (1, 3, 3, 1),
        np.ones((1, 1, 1, 1), np.float32),
        None,
        (1, 3, 3, 1),
        _conv_options(padding=7),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        "CONV_2D: padding 7 is not supported",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_conv_2d_rejects_mismatched_channels(self):
    model = _float_conv_model(
        "CONV_2D",
        (1, 3, 3, 3),
        np.ones((2, 1, 1, 2), np.float32),
        None,
        (1, 3, 3, 2),
        _conv_options(),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "CONV_2D: 3 input channels are not a multiple of the filter's 2",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_conv_2d_rejects_indivisible_output_groups(self):
    model = _float_conv_model(
        "CONV_2D",
        (1, 3, 3, 4),
        np.ones((3, 1, 1, 2), np.float32),
        None,
        (1, 3, 3, 3),
        _conv_options(),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "CONV_2D: 3 output channels are not divisible into 2 groups",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_conv_2d_rejects_zero_stride(self):
    model = _float_conv_model(
        "CONV_2D",
        (1, 3, 3, 1),
        np.ones((1, 1, 1, 1), np.float32),
        None,
        (1, 3, 3, 1),
        _conv_options(stride=(0, 1)),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "CONV_2D: stride_h must be at least 1, got 0",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_conv_2d_rejects_wrong_output_shape(self):
    model = _float_conv_model(
        "CONV_2D",
        (1, 4, 4, 1),
        np.ones((1, 3, 3, 1), np.float32),
        None,
        (1, 4, 4, 1),
        _conv_options(VALID),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"CONV_2D: output .* has shape \[1, 1, 4, 4\] but the operator's"
        r" options imply \[1, 1, 2, 2\]",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ------------------------------------------------------- DEPTHWISE_CONV_2D

  @parameterized.named_parameters(
      ("same_m1_bias", SAME, (1, 1), (1, 1), 1, True, Activation.NONE),
      (
          "valid_m2_stride2_relu6",
          VALID,
          (2, 2),
          (1, 1),
          2,
          True,
          Activation.RELU6,
      ),
      ("same_dilation2_m1", SAME, (1, 1), (2, 2), 1, False, Activation.NONE),
  )
  def test_depthwise_conv_2d(
      self, padding, stride, dilation, multiplier, with_bias, activation
  ):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (2, 7, 7, 3)).astype(np.float32)
    w = rng.uniform(-1, 1, (1, 3, 3, 3 * multiplier)).astype(np.float32)
    b = (
        rng.uniform(-1, 1, (3 * multiplier,)).astype(np.float32)
        if with_bias
        else None
    )
    expected = test_util.depthwise_nhwc(
        x, w, b, stride=stride, dilation=dilation, padding=padding
    )
    if activation == Activation.RELU6:
      expected = np.clip(expected, 0, 6)
    model = _float_conv_model(
        "DEPTHWISE_CONV_2D",
        x.shape,
        w,
        b,
        expected.shape,
        _depthwise_options(padding, stride, dilation, multiplier, activation),
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_depthwise_conv_2d_float16(self):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 5, 5, 4)).astype(np.float32)
    w = rng.uniform(-1, 1, (1, 3, 3, 4)).astype(np.float32)
    expected = test_util.depthwise_nhwc(x, w, None, padding=SAME)
    model = _float_conv_model(
        "DEPTHWISE_CONV_2D",
        x.shape,
        w,
        None,
        expected.shape,
        _depthwise_options(SAME),
    )
    outputs = self._run(model, [x], options=_FP16)
    self.assert_outputs_close(
        outputs, {"y": expected}, tolerance=_FP16_TOLERANCE
    )

  def test_quantized_depthwise_conv_2d_per_channel(self):
    rng = test_util.rng()
    x_params, y_params = (0.04, 1), (0.05, -4)
    x_codes = rng.integers(-128, 128, (1, 5, 5, 2)).astype(np.int8)
    w_codes = rng.integers(-127, 128, (1, 3, 3, 4)).astype(np.int8)
    w_scales = np.array([0.02, 0.01, 0.03, 0.025], np.float32)
    b_codes = rng.integers(-300, 300, (4,)).astype(np.int32)
    real = test_util.depthwise_nhwc(
        test_util.dequantize(x_codes, *x_params),
        test_util.dequantize(w_codes, w_scales, 0, 3),
        test_util.dequantize(b_codes, w_scales * x_params[0]),
        padding=SAME,
    )
    model = _quantized_conv_model(
        "DEPTHWISE_CONV_2D",
        x_codes.shape,
        w_codes,
        w_scales,
        3,
        b_codes,
        real.shape,
        _depthwise_options(SAME, multiplier=2),
        x_params=x_params,
        y_params=y_params,
    )
    outputs = self._run(model, [x_codes])
    self.assert_outputs_close(
        outputs,
        {"y": test_util.quantize(real, *y_params)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_depthwise_rejects_inconsistent_multiplier(self):
    model = _float_conv_model(
        "DEPTHWISE_CONV_2D",
        (1, 3, 3, 2),
        np.ones((1, 1, 1, 4), np.float32),
        None,
        (1, 3, 3, 4),
        _depthwise_options(multiplier=3),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "DEPTHWISE_CONV_2D: depth_multiplier=3 does not match the filter",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ---------------------------------------------------------- TRANSPOSE_CONV

  def _transpose_conv_model(
      self,
      x_shape: tuple[int, ...],
      weights: np.ndarray,
      out_shape: tuple[int, ...],
      bias: np.ndarray | None,
      options: Any,
      element_type: ElementType = ElementType.FLOAT32,
  ) -> bytes:
    builder = ModelBuilder()
    inputs = [
        builder.add_constant("output_shape", np.array(out_shape, np.int32)),
        builder.add_constant("w", weights),
        builder.add_input("x", x_shape, element_type),
    ]
    if bias is not None:
      inputs.append(builder.add_constant("b", bias))
    y = builder.add_output("y", out_shape, element_type)
    builder.add_operator("TRANSPOSE_CONV", inputs, [y], options)
    return builder.to_bytes()

  @parameterized.named_parameters(
      # (padding, stride, kernel, input size, output size)
      ("valid_stride2", VALID, (2, 2), (3, 3), (3, 4), (7, 9)),
      # Full extent 2 * in + 1 cropped by one at the end only.
      ("same_stride2_asymmetric_crop", SAME, (2, 2), (3, 3), (3, 4), (6, 8)),
      # Symmetric crop by one on each side: conv_transpose2d padding.
      ("same_stride1_symmetric_crop", SAME, (1, 1), (3, 3), (4, 4), (4, 4)),
      # Output one larger than the full extent: zero-filled last row/column.
      ("same_stride2_k1_zero_fill", SAME, (2, 2), (1, 1), (3, 3), (6, 6)),
      ("valid_stride_2x1", VALID, (2, 1), (2, 3), (3, 3), (6, 5)),
  )
  def test_transpose_conv(self, padding, stride, kernel, in_size, out_size):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, *in_size, 3)).astype(np.float32)
    w = rng.uniform(-1, 1, (2, *kernel, 3)).astype(np.float32)
    b = rng.uniform(-1, 1, (2,)).astype(np.float32)
    out_shape = (1, *out_size, 2)
    expected = test_util.transpose_conv_nhwc(
        x, w, out_shape, b, stride=stride, padding=padding
    )
    model = self._transpose_conv_model(
        x.shape, w, out_shape, b, _transpose_conv_options(padding, stride)
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_transpose_conv_fused_relu_without_bias(self):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (2, 2, 2, 2)).astype(np.float32)
    w = rng.uniform(-1, 1, (3, 2, 2, 2)).astype(np.float32)
    out_shape = (2, 4, 4, 3)
    expected = np.maximum(
        test_util.transpose_conv_nhwc(x, w, out_shape, None, stride=(2, 2)),
        0,
    )
    model = self._transpose_conv_model(
        x.shape,
        w,
        out_shape,
        None,
        _transpose_conv_options(VALID, (2, 2), Activation.RELU),
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_transpose_conv_float16(self):
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 3, 3, 2)).astype(np.float32)
    w = rng.uniform(-1, 1, (2, 3, 3, 2)).astype(np.float32)
    out_shape = (1, 6, 6, 2)
    expected = test_util.transpose_conv_nhwc(
        x, w, out_shape, None, stride=(2, 2), padding=SAME
    )
    model = self._transpose_conv_model(
        x.shape, w, out_shape, None, _transpose_conv_options(SAME, (2, 2))
    )
    outputs = self._run(model, [x], options=_FP16)
    self.assert_outputs_close(
        outputs, {"y": expected}, tolerance=_FP16_TOLERANCE
    )

  def test_quantized_transpose_conv_per_channel(self):
    rng = test_util.rng()
    x_params, y_params = (0.05, 0), (0.06, 3)
    x_codes = rng.integers(-128, 128, (1, 3, 3, 2)).astype(np.int8)
    w_codes = rng.integers(-127, 128, (3, 2, 2, 2)).astype(np.int8)
    w_scales = np.array([0.02, 0.03, 0.01], np.float32)
    out_shape = (1, 6, 6, 3)
    real = test_util.transpose_conv_nhwc(
        test_util.dequantize(x_codes, *x_params),
        test_util.dequantize(w_codes, w_scales, 0, 0),
        out_shape,
        None,
        stride=(2, 2),
    )
    builder = ModelBuilder()
    inputs = [
        builder.add_constant("output_shape", np.array(out_shape, np.int32)),
        builder.add_constant(
            "w", w_codes, quantization_parameters=quantization(w_scales, 0, 0)
        ),
        builder.add_input(
            "x",
            x_codes.shape,
            ElementType.INT8,
            quantization_parameters=quantization(*x_params),
        ),
    ]
    y = builder.add_output(
        "y",
        out_shape,
        ElementType.INT8,
        quantization_parameters=quantization(*y_params),
    )
    builder.add_operator(
        "TRANSPOSE_CONV", inputs, [y], _transpose_conv_options(VALID, (2, 2))
    )
    outputs = self._run(builder.to_bytes(), [x_codes])
    self.assert_outputs_close(
        outputs,
        {"y": test_util.quantize(real, *y_params)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_transpose_conv_rejects_wrong_bias_shape(self):
    model = self._transpose_conv_model(
        (1, 2, 2, 1),
        np.ones((2, 1, 1, 1), np.float32),
        (1, 2, 2, 2),
        np.ones((3,), np.float32),
        _transpose_conv_options(),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"TRANSPOSE_CONV: bias tensor \d+ \('b'\) must have shape \[2\]",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_transpose_conv_rejects_mismatched_filter(self):
    model = self._transpose_conv_model(
        (1, 2, 2, 3),
        np.ones((2, 1, 1, 1), np.float32),
        (1, 2, 2, 2),
        None,
        _transpose_conv_options(),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"TRANSPOSE_CONV: filter .* must be \[I, O, KH, KW\] with I=3",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_transpose_conv_rejects_mismatched_output_batch_or_channels(self):
    model = self._transpose_conv_model(
        (1, 2, 2, 1),
        np.ones((2, 1, 1, 1), np.float32),
        (2, 2, 2, 2),
        None,
        _transpose_conv_options(),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"TRANSPOSE_CONV: output_shape \[2, 2, 2, 2\] must be \[N, C, H, W\]"
        " with N=1 and C=2",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ---------------------------------------------------------------- registry

  def test_registration_traits(self):
    expected = {
        "CONV_2D": (),
        "DEPTHWISE_CONV_2D": (),
        "TRANSPOSE_CONV": (0,),
    }
    self.assertEqual(set(conv.REGISTRATIONS), set(expected))
    for name, registration in conv.REGISTRATIONS.items():
      with self.subTest(name):
        self.assertEqual(registration.layout_class, LayoutClass.SPATIAL)
        # Weights and biases may be dequantized or transposed at runtime.
        self.assertEqual(registration.parameter_inputs, expected[name])
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertEqual(registration.narrowable_inputs, ())
        self.assertEqual(registration.precision_sensitive_inputs, ())
        self.assertFalse(registration.handles_fused_activation)
        self.assertFalse(registration.natively_quantized)


if __name__ == "__main__":
  googletest.main()
