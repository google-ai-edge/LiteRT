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

"""Compile-and-run tests for ops.pool_resize, through the default IR passes."""

import re
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import pool_resize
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
_COMPOSITE = CompilerOptions(lowerings={"AVERAGE_POOL_2D": "composite"})


def _pool_options(
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: int,
    activation: int = Activation.NONE,
) -> schema_fb.Pool2DOptionsT:
  options = schema_fb.Pool2DOptionsT()
  options.filterHeight, options.filterWidth = kernel
  options.strideH, options.strideW = stride
  options.padding = padding
  options.fusedActivationFunction = activation
  return options


def _pool_model(
    operator: str,
    x_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
    options: Any,
    element_type: ElementType = ElementType.FLOAT32,
    params: Any = None,
) -> bytes:
  builder = ModelBuilder()
  x = builder.add_input(
      "x", x_shape, element_type, quantization_parameters=params
  )
  y = builder.add_output(
      "y", out_shape, element_type, quantization_parameters=params
  )
  builder.add_operator(operator, [x], [y], options)
  return builder.to_bytes()


def _resize_model(
    operator: str,
    x_shape: tuple[int, ...],
    size: tuple[int, int],
    *,
    align_corners: bool = False,
    half_pixel_centers: bool = False,
    element_type: ElementType = ElementType.FLOAT32,
    out_shape: tuple[int, ...] | None = None,
    params: Any = None,
) -> bytes:
  if operator == "RESIZE_BILINEAR":
    options = schema_fb.ResizeBilinearOptionsT()
  else:
    options = schema_fb.ResizeNearestNeighborOptionsT()
  options.alignCorners = align_corners
  options.halfPixelCenters = half_pixel_centers
  builder = ModelBuilder()
  x = builder.add_input(
      "x", x_shape, element_type, quantization_parameters=params
  )
  size_index = builder.add_constant("size", np.array(size, np.int32))
  if out_shape is None:
    out_shape = (x_shape[0], *size, x_shape[3])
  y = builder.add_output(
      "y", out_shape, element_type, quantization_parameters=params
  )
  builder.add_operator(operator, [x, size_index], [y], options)
  return builder.to_bytes()


def _pool_cases():
  """Named parameter cases for `test_pool`."""
  cases = []
  for operator, mode in (("MAX_POOL_2D", "max"), ("AVERAGE_POOL_2D", "avg")):
    for label, kernel, stride, padding, activation in (
        ("valid_2x2_s2", (2, 2), (2, 2), VALID, Activation.NONE),
        ("same_3x3_s1", (3, 3), (1, 1), SAME, Activation.NONE),
        ("same_3x3_s2_asymmetric", (3, 3), (2, 2), SAME, Activation.NONE),
        ("same_2x3_s2x1_relu6", (2, 3), (2, 1), SAME, Activation.RELU6),
        ("valid_3x2_s1_relu", (3, 2), (1, 1), VALID, Activation.RELU),
    ):
      cases.append((
          f"{mode}_{label}",
          operator,
          mode,
          kernel,
          stride,
          padding,
          activation,
      ))
  return cases


def _resize_bilinear_cases():
  """Named parameter cases for `test_resize_bilinear`."""
  cases = []
  for label, in_hw, size in (
      ("up_4x5_to_8x10", (4, 5), (8, 10)),
      ("up_3x3_to_7x5", (3, 3), (7, 5)),
      ("down_6x5_to_3x2", (6, 5), (3, 2)),
      ("to_single_row", (4, 4), (1, 3)),
  ):
    for mode, align, half in (
        ("default", False, False),
        ("align_corners", True, False),
        ("half_pixel_centers", False, True),
    ):
      cases.append((f"{label}_{mode}", in_hw, size, align, half))
  return cases


def _resize_nearest_cases():
  """Named parameter cases for `test_resize_nearest_neighbor`."""
  cases = []
  for label, in_hw, size in (
      ("up_2x_integer", (3, 4), (6, 8)),
      ("up_3x2_integer", (2, 3), (6, 6)),
      ("up_height_only_integer", (2, 3), (6, 3)),
      ("up_width_only_integer", (2, 3), (2, 9)),
      ("up_fractional", (3, 3), (7, 5)),
      ("up_single_axis_fractional", (3, 4), (3, 7)),
      ("down", (6, 5), (3, 2)),
      ("identity", (3, 3), (3, 3)),
  ):
    for mode, align, half in (
        ("default", False, False),
        ("align_corners", True, False),
        ("half_pixel_centers", False, True),
    ):
      cases.append((f"{label}_{mode}", in_hw, size, align, half))
  return cases


class PoolResizeTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def _run(self, model, inputs, *, options=None, **kwargs):
    return self.compile_and_run(
        model,
        _REGISTRY,
        inputs,
        options=options,
        transforms=_TRANSFORMS,
        **kwargs,
    )

  # ------------------------------------------------------------------ pools

  @parameterized.named_parameters(*_pool_cases())
  def test_pool(self, operator, mode, kernel, stride, padding, activation):
    x = test_util.rng().uniform(-8, 8, (2, 7, 6, 3)).astype(np.float32)
    expected = test_util.pool_nhwc(x, kernel, stride, padding, mode)
    if activation == Activation.RELU6:
      expected = np.clip(expected, 0, 6)
    elif activation == Activation.RELU:
      expected = np.maximum(expected, 0)
    model = _pool_model(
        operator,
        x.shape,
        expected.shape,
        _pool_options(kernel, stride, padding, activation),
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("max", "MAX_POOL_2D", "max"), ("avg", "AVERAGE_POOL_2D", "avg")
  )
  def test_pool_float16(self, operator, mode):
    x = test_util.rng().uniform(-4, 4, (1, 6, 6, 2)).astype(np.float32)
    expected = test_util.pool_nhwc(x, (3, 3), (2, 2), SAME, mode)
    model = _pool_model(
        operator, x.shape, expected.shape, _pool_options((3, 3), (2, 2), SAME)
    )
    outputs = self._run(model, [x], options=_FP16)
    self.assert_outputs_close(outputs, {"y": expected}, options=_FP16)

  @parameterized.named_parameters(
      ("max", "MAX_POOL_2D", "max"), ("avg", "AVERAGE_POOL_2D", "avg")
  )
  def test_quantized_pool(self, operator, mode):
    codes = test_util.rng().integers(-128, 128, (1, 5, 5, 2)).astype(np.int8)
    params = quantization(0.1, -5)
    real = test_util.pool_nhwc(
        test_util.dequantize(codes, 0.1, -5), (2, 2), (1, 1), SAME, mode
    )
    model = _pool_model(
        operator,
        codes.shape,
        real.shape,
        _pool_options((2, 2), (1, 1), SAME),
        ElementType.INT8,
        params,
    )
    outputs = self._run(model, [codes])
    self.assert_outputs_close(
        outputs,
        {"y": test_util.quantize(real, 0.1, -5)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_max_pool_pads_with_negative_infinity(self):
    # All-negative data: zero padding would win the max at the borders.
    x = -1.0 - test_util.rng().uniform(0, 1, (1, 4, 4, 1)).astype(np.float32)
    expected = test_util.pool_nhwc(x, (3, 3), (1, 1), SAME, "max")
    model = _pool_model(
        "MAX_POOL_2D",
        x.shape,
        expected.shape,
        _pool_options((3, 3), (1, 1), SAME),
    )
    outputs = self._run(model, [x])
    self.assertTrue(np.all(outputs["y"] < 0))
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("max", "MAX_POOL_2D"), ("avg", "AVERAGE_POOL_2D")
  )
  def test_pool_rejects_integer_tensors(self, operator):
    model = _pool_model(
        operator,
        (1, 4, 4, 1),
        (1, 2, 2, 1),
        _pool_options((2, 2), (2, 2), VALID),
        ElementType.INT32,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        f"{operator} on INT32 tensors is not supported",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_pool_rejects_zero_filter(self):
    model = _pool_model(
        "MAX_POOL_2D",
        (1, 4, 4, 1),
        (1, 4, 4, 1),
        _pool_options((0, 2), (1, 1), SAME),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "MAX_POOL_2D: filter_height must be at least 1, got 0",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_pool_rejects_oversized_valid_window(self):
    model = _pool_model(
        "AVERAGE_POOL_2D",
        (1, 2, 2, 1),
        (1, 1, 1, 1),
        _pool_options((3, 3), (1, 1), VALID),
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "AVERAGE_POOL_2D: a VALID window of extent 3 does not fit an input"
        " extent of 2",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ------------------------------------------------ AVERAGE_POOL_2D composite

  def test_avg_pool_2d_declaration(self):
    self.assertEqual(
        composites.composite_declaration_text(
            pool_resize.AVG_POOL_2D_COMPOSITE,
            pool_resize.AVG_POOL_2D_INPUT_NAMES,
            ["output"],
        ),
        '#coreai.composite_declaration<"avg_pool_2d" = {input_names ='
        ' ["input", "kernel_size", "stride", "padding", "ceil_mode",'
        ' "count_include_pad", "divisor_override"], op_attrs = {version = 1'
        ' : si64}, output_names = ["output"]}>',
    )

  @parameterized.named_parameters(
      ("valid", (2, 2), (2, 2), VALID),
      ("same_symmetric", (3, 3), (1, 1), SAME),
  )
  def test_average_pool_composite(self, kernel, stride, padding):
    x = test_util.rng().uniform(-4, 4, (1, 6, 6, 2)).astype(np.float32)
    expected = test_util.pool_nhwc(x, kernel, stride, padding, "avg")
    model = _pool_model(
        "AVERAGE_POOL_2D",
        x.shape,
        expected.shape,
        _pool_options(kernel, stride, padding),
    )
    compiled = self.compile_model(
        model, _REGISTRY, options=_COMPOSITE, transforms=_TRANSFORMS
    )
    self.assertIn('composite_declaration<"avg_pool_2d"', compiled.module_text)
    self.assertIn("avg_pool_2d_0", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_average_pool_composite_falls_back_for_asymmetric_padding(self):
    # SAME 2x2 / stride 2 over 5x5 pads only after the data.
    x = test_util.rng().uniform(-4, 4, (1, 5, 5, 2)).astype(np.float32)
    expected = test_util.pool_nhwc(x, (2, 2), (2, 2), SAME, "avg")
    model = _pool_model(
        "AVERAGE_POOL_2D",
        x.shape,
        expected.shape,
        _pool_options((2, 2), (2, 2), SAME),
    )
    with self.assertWarnsRegex(
        lowering.LoweringWarning, "avg_pool_2d composite takes symmetric"
    ):
      compiled = self.compile_model(
          model, _REGISTRY, options=_COMPOSITE, transforms=_TRANSFORMS
      )
    self.assertNotIn("composite_declaration", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_average_pool_composites_with_different_windows(self):
    # Two pools over the same input type but different windows need two
    # composite graphs (the composite cache is keyed by the window).
    x = test_util.rng().uniform(-4, 4, (1, 6, 6, 2)).astype(np.float32)
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    y1 = builder.add_output("y1", (1, 3, 3, 2))
    y2 = builder.add_output("y2", (1, 2, 2, 2))
    builder.add_operator(
        "AVERAGE_POOL_2D", [xi], [y1], _pool_options((2, 2), (2, 2), VALID)
    )
    builder.add_operator(
        "AVERAGE_POOL_2D", [xi], [y2], _pool_options((3, 3), (3, 3), VALID)
    )
    compiled = self.compile_model(
        builder.to_bytes(),
        _REGISTRY,
        options=_COMPOSITE,
        transforms=_TRANSFORMS,
    )
    self.assertIn("avg_pool_2d_0", compiled.module_text)
    self.assertIn("avg_pool_2d_1", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assert_outputs_close(
        outputs,
        {
            "y1": test_util.pool_nhwc(x, (2, 2), (2, 2), VALID, "avg"),
            "y2": test_util.pool_nhwc(x, (3, 3), (3, 3), VALID, "avg"),
        },
    )

  # ------------------------------------------------------- RESIZE_BILINEAR

  @parameterized.named_parameters(*_resize_bilinear_cases())
  def test_resize_bilinear(self, in_hw, size, align, half):
    x = test_util.rng().uniform(-2, 2, (2, *in_hw, 3)).astype(np.float32)
    expected = test_util.resize_bilinear_nhwc(
        x, size, align_corners=align, half_pixel_centers=half
    )
    model = _resize_model(
        "RESIZE_BILINEAR",
        x.shape,
        size,
        align_corners=align,
        half_pixel_centers=half,
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(
        outputs,
        {"y": expected},
        tolerance=op_test_harness.Tolerance(rtol=1e-5, atol=1e-5),
    )

  def test_resize_bilinear_float16(self):
    x = test_util.rng().uniform(-2, 2, (1, 4, 4, 2)).astype(np.float32)
    expected = test_util.resize_bilinear_nhwc(
        x, (8, 6), half_pixel_centers=True
    )
    model = _resize_model(
        "RESIZE_BILINEAR", x.shape, (8, 6), half_pixel_centers=True
    )
    outputs = self._run(model, [x], options=_FP16)
    self.assert_outputs_close(outputs, {"y": expected}, options=_FP16)

  def test_quantized_resize_bilinear(self):
    codes = test_util.rng().integers(-128, 128, (1, 3, 3, 2)).astype(np.int8)
    real = test_util.resize_bilinear_nhwc(
        test_util.dequantize(codes, 0.05, 3), (6, 6)
    )
    model = _resize_model(
        "RESIZE_BILINEAR",
        codes.shape,
        (6, 6),
        element_type=ElementType.INT8,
        params=quantization(0.05, 3),
    )
    outputs = self._run(model, [codes])
    self.assert_outputs_close(
        outputs,
        {"y": test_util.quantize(real, 0.05, 3)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_resize_rejects_both_coordinate_flags(self):
    model = _resize_model(
        "RESIZE_BILINEAR",
        (1, 2, 2, 1),
        (4, 4),
        align_corners=True,
        half_pixel_centers=True,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "RESIZE_BILINEAR: align_corners and half_pixel_centers are mutually"
        " exclusive",
        transforms=_TRANSFORMS,
    )

  def test_resize_rejects_non_positive_size(self):
    model = _resize_model(
        "RESIZE_BILINEAR", (1, 2, 2, 1), (0, 4), out_shape=(1, 1, 4, 1)
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"RESIZE_BILINEAR: size must hold two positive values"
        r" \[new_height, new_width\], got \[0, 4\]",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_resize_rejects_size_mismatch(self):
    model = _resize_model(
        "RESIZE_BILINEAR", (1, 2, 2, 1), (4, 4), out_shape=(1, 4, 5, 1)
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"RESIZE_BILINEAR: output .* has shape \[1, 1, 4, 5\] but the"
        r" operator's options imply \[1, 1, 4, 4\]",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_resize_bilinear_rejects_integer_tensors(self):
    model = _resize_model(
        "RESIZE_BILINEAR", (1, 2, 2, 1), (4, 4), element_type=ElementType.INT32
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        "RESIZE_BILINEAR on INT32 tensors is not supported",
        transforms=_TRANSFORMS,
    )

  def test_resize_rejects_runtime_size(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2, 2, 1))
    size = builder.add_input("size", (2,), ElementType.INT32)
    y = builder.add_output("y", (1, 4, 4, 1))
    builder.add_operator(
        "RESIZE_BILINEAR", [x, size], [y], schema_fb.ResizeBilinearOptionsT()
    )
    self.assert_lowering_fails(
        builder.to_bytes(),
        _REGISTRY,
        ValueError,
        r"\(RESIZE_BILINEAR\) .* input 1 \(tensor 1 \('size'\)\) must be a"
        " constant tensor",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ------------------------------------------------ RESIZE_NEAREST_NEIGHBOR

  @parameterized.named_parameters(*_resize_nearest_cases())
  def test_resize_nearest_neighbor(self, in_hw, size, align, half):
    x = test_util.rng().uniform(-2, 2, (2, *in_hw, 3)).astype(np.float32)
    expected = test_util.resize_nearest_nhwc(
        x, size, align_corners=align, half_pixel_centers=half
    )
    model = _resize_model(
        "RESIZE_NEAREST_NEIGHBOR",
        x.shape,
        size,
        align_corners=align,
        half_pixel_centers=half,
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_nearest_indices_follow_tflite(self):
    # Pins the host-side index formulas against hand-computed TFLite values.
    self.assertEqual(
        pool_resize.nearest_indices(3, 5, False, False).tolist(),
        [0, 0, 1, 1, 2],
    )
    self.assertEqual(
        pool_resize.nearest_indices(3, 5, True, False).tolist(),
        [0, 1, 1, 2, 2],
    )
    self.assertEqual(
        pool_resize.nearest_indices(3, 5, False, True).tolist(),
        [0, 0, 1, 2, 2],
    )
    self.assertEqual(
        pool_resize.nearest_indices(4, 1, True, False).tolist(), [0]
    )

  @parameterized.named_parameters(
      # The exact source coordinates are 7.0, 6.5 and 4.0; in float32 they
      # land just below and TFLite reads the previous index.
      ("default_14_to_46", 14, 46, False, False, 23, 6),
      ("align_corners_14_to_23", 14, 23, True, False, 11, 6),
      ("half_pixel_centers_8_to_41", 8, 41, False, True, 20, 3),
  )
  def test_nearest_indices_use_float32_arithmetic(
      self, in_size, out_size, align, half, output_index, input_index
  ):
    indices = pool_resize.nearest_indices(in_size, out_size, align, half)
    self.assertEqual(indices[output_index], input_index)
    reference = test_util.resize_nearest_nhwc(
        np.arange(in_size).reshape(1, in_size, 1, 1),
        (out_size, 1),
        align_corners=align,
        half_pixel_centers=half,
    )
    self.assertEqual(reference[0, output_index, 0, 0], input_index)

  @parameterized.named_parameters(
      ("default_14_to_46", 14, 46, False, False),
      ("align_corners_14_to_23", 14, 23, True, False),
      ("half_pixel_centers_8_to_41", 8, 41, False, True),
  )
  def test_resize_nearest_neighbor_float32_rounding(
      self, in_size, out_size, align, half
  ):
    x = np.arange(in_size * in_size, dtype=np.float32).reshape(
        1, in_size, in_size, 1
    )
    expected = test_util.resize_nearest_nhwc(
        x, (out_size, out_size), align_corners=align, half_pixel_centers=half
    )
    model = _resize_model(
        "RESIZE_NEAREST_NEIGHBOR",
        x.shape,
        (out_size, out_size),
        align_corners=align,
        half_pixel_centers=half,
    )
    outputs = self._run(model, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("int32", ElementType.INT32, np.int32),
      ("float16", ElementType.FLOAT16, np.float16),
  )
  def test_resize_nearest_neighbor_other_types(self, element_type, dtype):
    x = (test_util.rng().uniform(-50, 50, (1, 3, 3, 2))).astype(dtype)
    expected = test_util.resize_nearest_nhwc(x, (5, 6))
    model = _resize_model(
        "RESIZE_NEAREST_NEIGHBOR", x.shape, (5, 6), element_type=element_type
    )
    outputs = self._run(model, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  def test_quantized_resize_nearest_neighbor(self):
    codes = test_util.rng().integers(-128, 128, (1, 2, 3, 2)).astype(np.int8)
    model = _resize_model(
        "RESIZE_NEAREST_NEIGHBOR",
        codes.shape,
        (4, 6),
        element_type=ElementType.INT8,
        params=quantization(0.1, 7),
    )
    outputs = self._run(model, [codes])
    self.assert_outputs_close(
        outputs, {"y": test_util.resize_nearest_nhwc(codes, (4, 6))}
    )

  @parameterized.named_parameters(
      ("both_axes", (2, 3), (6, 6)),
      ("height_only", (2, 3), (6, 3)),
      ("width_only", (2, 3), (2, 9)),
  )
  def test_resize_nearest_integer_repeat_stays_rank_le_5(self, in_hw, size):
    x = test_util.rng().uniform(-4, 4, (1, *in_hw, 2)).astype(np.float32)
    expected = test_util.resize_nearest_nhwc(x, size)
    model = _resize_model("RESIZE_NEAREST_NEIGHBOR", x.shape, size)
    compiled = self.compile_model(model, _REGISTRY, transforms=_TRANSFORMS)
    for tensor_spec in re.findall(r"tensor<([^>]+)>", compiled.module_text):
      self.assertLessEqual(tensor_spec.count("x"), 5, tensor_spec)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_resize_nearest_rejects_both_coordinate_flags(self):
    model = _resize_model(
        "RESIZE_NEAREST_NEIGHBOR",
        (1, 2, 2, 1),
        (4, 4),
        align_corners=True,
        half_pixel_centers=True,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "RESIZE_NEAREST_NEIGHBOR: align_corners and half_pixel_centers are"
        " mutually exclusive",
        transforms=_TRANSFORMS,
    )

  # ---------------------------------------------------------------- registry

  def test_registration_traits(self):
    expected = {
        "MAX_POOL_2D": (),
        "AVERAGE_POOL_2D": (),
        "RESIZE_BILINEAR": (1,),
        "RESIZE_NEAREST_NEIGHBOR": (1,),
    }
    self.assertEqual(set(pool_resize.REGISTRATIONS), set(expected))
    for name, registration in pool_resize.REGISTRATIONS.items():
      with self.subTest(name):
        self.assertEqual(registration.layout_class, LayoutClass.SPATIAL)
        self.assertEqual(registration.parameter_inputs, expected[name])
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertEqual(registration.narrowable_inputs, ())
        self.assertEqual(registration.precision_sensitive_inputs, ())
        self.assertFalse(registration.handles_fused_activation)
        self.assertFalse(registration.natively_quantized)


if __name__ == "__main__":
  googletest.main()
