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

"""Compile-and-run tests for ops.space_depth, through the default IR passes."""

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import space_depth
from litert.python.aot.vendors.apple_coreai.core.ops import test_util
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
Precision = options_lib.Precision
quantization = tflite_model_builder.quantization

_REGISTRY = test_util.REGISTRY
_TRANSFORMS = test_util.TRANSFORMS
_LOWERINGS = (
    ("primitive", CompilerOptions()),
    ("composite", CompilerOptions(lowerings={"DEPTH_TO_SPACE": "composite"})),
)


def _space_to_depth_nhwc(x: np.ndarray, b: int) -> np.ndarray:
  """TFLite SPACE_TO_DEPTH: channel `(by * b + bx) * C + c`."""
  n, h, w, c = x.shape
  blocks = x.reshape(n, h // b, b, w // b, b, c).transpose(0, 1, 3, 2, 4, 5)
  return blocks.reshape(n, h // b, w // b, b * b * c)


def _depth_to_space_nhwc(x: np.ndarray, b: int) -> np.ndarray:
  """TFLite DEPTH_TO_SPACE (the inverse of `_space_to_depth_nhwc`)."""
  n, h, w, channels = x.shape
  c = channels // (b * b)
  blocks = x.reshape(n, h, w, b, b, c).transpose(0, 1, 3, 2, 4, 5)
  return blocks.reshape(n, h * b, w * b, c)


def _model(
    operator: str,
    x_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
    block: int,
    element_type: ElementType = ElementType.FLOAT32,
    params: schema_fb.QuantizationParametersT | None = None,
) -> bytes:
  options = (
      schema_fb.SpaceToDepthOptionsT()
      if operator == "SPACE_TO_DEPTH"
      else schema_fb.DepthToSpaceOptionsT()
  )
  options.blockSize = block
  builder = ModelBuilder()
  x = builder.add_input(
      "x", x_shape, element_type, quantization_parameters=params
  )
  y = builder.add_output(
      "y", out_shape, element_type, quantization_parameters=params
  )
  builder.add_operator(operator, [x], [y], options)
  return builder.to_bytes()


def _depth_to_space_cases():
  """Named parameter cases for `test_depth_to_space`."""
  cases = []
  for label, block, shape, element_type, dtype in (
      ("block2_c3_f32", 2, (2, 3, 4, 12), ElementType.FLOAT32, np.float32),
      ("block3_c2_int32", 3, (1, 2, 2, 18), ElementType.INT32, np.int32),
      ("block2_c2_f16", 2, (1, 2, 3, 8), ElementType.FLOAT16, np.float16),
      ("block2_c1_f32", 2, (1, 3, 3, 4), ElementType.FLOAT32, np.float32),
      ("block1_identity", 1, (1, 2, 2, 3), ElementType.FLOAT32, np.float32),
  ):
    for lowering, options in _LOWERINGS:
      cases.append(
          (f"{label}_{lowering}", block, shape, element_type, dtype, options)
      )
  return cases


class SpaceDepthTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def _run(self, model, inputs, *, options=None, **kwargs):
    return self.compile_and_run(
        model,
        _REGISTRY,
        inputs,
        options=options,
        transforms=_TRANSFORMS,
        **kwargs,
    )

  def test_reference_round_trip(self):
    x = np.arange(2 * 4 * 6 * 3).reshape(2, 4, 6, 3)
    np.testing.assert_array_equal(
        _depth_to_space_nhwc(_space_to_depth_nhwc(x, 2), 2), x
    )

  # ---------------------------------------------------------- SPACE_TO_DEPTH

  @parameterized.named_parameters(
      ("block2_f32", 2, (2, 4, 6, 3), ElementType.FLOAT32, np.float32),
      ("block3_int32", 3, (1, 6, 3, 2), ElementType.INT32, np.int32),
      ("block2_f16", 2, (1, 2, 4, 5), ElementType.FLOAT16, np.float16),
      ("block1_identity", 1, (1, 3, 3, 2), ElementType.FLOAT32, np.float32),
  )
  def test_space_to_depth(self, block, shape, element_type, dtype):
    x = (test_util.rng().uniform(-50, 50, shape)).astype(dtype)
    expected = _space_to_depth_nhwc(x, block)
    model = _model("SPACE_TO_DEPTH", shape, expected.shape, block, element_type)
    outputs = self._run(model, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  def test_space_to_depth_float16_precision(self):
    x = test_util.rng().uniform(-2, 2, (1, 4, 4, 3)).astype(np.float32)
    options = CompilerOptions(precision=Precision.FP16)
    model = _model("SPACE_TO_DEPTH", x.shape, (1, 2, 2, 12), 2)
    outputs = self._run(model, [x], options=options)
    self.assert_outputs_close(
        outputs, {"y": _space_to_depth_nhwc(x, 2)}, options=options
    )

  def test_quantized_space_to_depth(self):
    codes = test_util.rng().integers(-128, 128, (1, 4, 4, 2)).astype(np.int8)
    model = _model(
        "SPACE_TO_DEPTH",
        codes.shape,
        (1, 2, 2, 8),
        2,
        ElementType.INT8,
        quantization(0.1, 3),
    )
    outputs = self._run(model, [codes])
    self.assert_outputs_close(outputs, {"y": _space_to_depth_nhwc(codes, 2)})

  def test_space_to_depth_rejects_indivisible_input(self):
    model = _model("SPACE_TO_DEPTH", (1, 5, 4, 1), (1, 2, 2, 4), 2)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "SPACE_TO_DEPTH: spatial dimensions 5x4 are not divisible by the"
        " block size 2",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  # ---------------------------------------------------------- DEPTH_TO_SPACE

  @parameterized.named_parameters(*_depth_to_space_cases())
  def test_depth_to_space(self, block, shape, element_type, dtype, options):
    x = test_util.rng().uniform(-50, 50, shape).astype(dtype)
    expected = _depth_to_space_nhwc(x, block)
    model = _model("DEPTH_TO_SPACE", shape, expected.shape, block, element_type)
    outputs = self._run(model, [x], options=options)
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  def test_pixel_shuffle_declaration(self):
    self.assertEqual(
        composites.composite_declaration_text(
            space_depth.PIXEL_SHUFFLE_COMPOSITE,
            ["input"],
            ["output"],
            {"upscale_factor": 2},
        ),
        '#coreai.composite_declaration<"pixel_shuffle" = {input_names ='
        ' ["input"], op_attrs = {upscale_factor = 2 : si64, version = 1 :'
        ' si64}, output_names = ["output"]}>',
    )

  def test_composite_lowering_emits_pixel_shuffle(self):
    x = test_util.rng().uniform(-2, 2, (1, 3, 3, 8)).astype(np.float32)
    model = _model("DEPTH_TO_SPACE", x.shape, (1, 6, 6, 2), 2)
    compiled = self.compile_model(
        model, _REGISTRY, options=_LOWERINGS[1][1], transforms=_TRANSFORMS
    )
    self.assertIn(
        composites.composite_declaration_text(
            "pixel_shuffle", ["input"], ["output"], {"upscale_factor": 2}
        ),
        compiled.module_text,
    )
    self.assertIn("pixel_shuffle_0", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assert_outputs_close(outputs, {"y": _depth_to_space_nhwc(x, 2)})

  def test_primitive_lowering_has_no_composite(self):
    model = _model("DEPTH_TO_SPACE", (1, 2, 2, 8), (1, 4, 4, 2), 2)
    compiled = self.compile_model(
        model, _REGISTRY, options=_LOWERINGS[0][1], transforms=_TRANSFORMS
    )
    self.assertNotIn("composite_declaration", compiled.module_text)

  @parameterized.named_parameters(*_LOWERINGS)
  def test_convolution_pixel_shuffle_upsampler(self, options):
    # The super-resolution pattern the composite exists for: CONV_2D producing
    # b*b*C channels in TFLite's packing, then DEPTH_TO_SPACE.
    rng = test_util.rng()
    x = rng.uniform(-1, 1, (1, 4, 4, 3)).astype(np.float32)
    w = rng.uniform(-1, 1, (8, 3, 3, 3)).astype(np.float32)
    b = rng.uniform(-1, 1, (8,)).astype(np.float32)
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    hidden = builder.add_tensor("hidden", (1, 4, 4, 8))
    y = builder.add_output("y", (1, 8, 8, 2))
    conv_options = schema_fb.Conv2DOptionsT()
    conv_options.padding = test_util.SAME
    conv_options.strideH = conv_options.strideW = 1
    conv_options.dilationHFactor = conv_options.dilationWFactor = 1
    builder.add_operator(
        "CONV_2D",
        [xi, builder.add_constant("w", w), builder.add_constant("b", b)],
        [hidden],
        conv_options,
    )
    d2s_options = schema_fb.DepthToSpaceOptionsT()
    d2s_options.blockSize = 2
    builder.add_operator("DEPTH_TO_SPACE", [hidden], [y], d2s_options)
    outputs = self._run(builder.to_bytes(), [x], options=options)
    expected = _depth_to_space_nhwc(
        test_util.conv2d_nhwc(x, w, b, padding=test_util.SAME), 2
    )
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(*_LOWERINGS)
  def test_depth_to_space_float16_precision(self, options):
    options = CompilerOptions(
        precision=Precision.FP16, lowerings=dict(options.lowerings)
    )
    x = test_util.rng().uniform(-2, 2, (1, 2, 3, 12)).astype(np.float32)
    model = _model("DEPTH_TO_SPACE", x.shape, (1, 4, 6, 3), 2)
    outputs = self._run(model, [x], options=options)
    self.assert_outputs_close(
        outputs, {"y": _depth_to_space_nhwc(x, 2)}, options=options
    )

  @parameterized.named_parameters(*_LOWERINGS)
  def test_quantized_depth_to_space(self, options):
    codes = test_util.rng().integers(-128, 128, (1, 2, 2, 8)).astype(np.int8)
    model = _model(
        "DEPTH_TO_SPACE",
        codes.shape,
        (1, 4, 4, 2),
        2,
        ElementType.INT8,
        quantization(0.2, -1),
    )
    outputs = self._run(model, [codes], options=options)
    self.assert_outputs_close(outputs, {"y": _depth_to_space_nhwc(codes, 2)})

  def test_depth_to_space_rejects_indivisible_channels(self):
    model = _model("DEPTH_TO_SPACE", (1, 2, 2, 6), (1, 4, 4, 1), 2)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "DEPTH_TO_SPACE: 6 input channels are not divisible by the squared"
        " block size 4",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_rejects_wrong_output_shape(self):
    model = _model("DEPTH_TO_SPACE", (1, 2, 2, 4), (1, 4, 4, 2), 2)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"DEPTH_TO_SPACE: output .* has shape \[1, 2, 4, 4\] but the"
        r" operator's options imply \[1, 1, 4, 4\]",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_rejects_zero_block_size(self):
    model = _model("DEPTH_TO_SPACE", (1, 2, 2, 4), (1, 2, 2, 4), 0)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "DEPTH_TO_SPACE: block_size must be at least 1, got 0",
        transforms=_TRANSFORMS,
        infer_shapes=False,
    )

  def test_registration_traits(self):
    self.assertEqual(
        set(space_depth.REGISTRATIONS), {"SPACE_TO_DEPTH", "DEPTH_TO_SPACE"}
    )
    for name, registration in space_depth.REGISTRATIONS.items():
      with self.subTest(name):
        self.assertEqual(registration.layout_class, LayoutClass.SPATIAL)
        self.assertEqual(registration.parameter_inputs, ())
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertFalse(registration.handles_fused_activation)
        self.assertFalse(registration.natively_quantized)


if __name__ == "__main__":
  googletest.main()
