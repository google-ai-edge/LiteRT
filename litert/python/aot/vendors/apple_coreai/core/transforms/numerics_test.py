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

"""Numerics of transformed models on the CoreAI host runtime.

Each model is built in TFLite (NHWC, float or quantized) form, transformed
by the default passes, lowered and run; the outputs must match a NumPy
reference of the ORIGINAL model's semantics. Elementwise, shape, reduction
and quantization operators use the real `core/ops` translators; spatial
operators use the small NCHW-only translators below, which (like the real
ones) assume the layout pass ran: NCHW activations and CoreAI weight
layouts, no transposes of their own. They keep these layout-pass numerics
independent of the production spatial lowerings, which have their own tests.
"""

from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import elementwise
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.ops import reduce
from litert.python.aot.vendors.apple_coreai.core.ops import shape as shape_ops
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import defaults
from litert.python.aot.vendors.apple_coreai.core.transforms import layout
from litert.python.aot.vendors.apple_coreai.core.transforms import test_util
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
LayoutClass = registry_lib.LayoutClass
LayoutPlanner = options_lib.LayoutPlanner
LayoutPolicy = options_lib.LayoutPolicy
ModelBuilder = tflite_model_builder.ModelBuilder
OpCode = ir.OpCode
Precision = options_lib.Precision
RequantizePolicy = options_lib.RequantizePolicy

_Q = tflite_model_builder.quantization
_SAME = schema_fb.Padding.SAME
_VALID = schema_fb.Padding.VALID
_RELU6 = schema_fb.ActivationFunctionType.RELU6


# ------------------------------------------------- NCHW spatial translators


def _same_padding(size: int, kernel: int, stride: int, dilation: int):
  effective = (kernel - 1) * dilation + 1
  out = -(-size // stride)
  total = max((out - 1) * stride + effective - size, 0)
  return total // 2, total - total // 2


def _pad_spatial(value, options: Any, shape, kernel) -> Any:
  """Applies TFLite SAME padding to an NCHW value."""
  if options.padding != _SAME:
    return value
  dilation = (
      getattr(options, "dilationHFactor", 1) or 1,
      getattr(options, "dilationWFactor", 1) or 1,
  )
  top, bottom = _same_padding(shape[2], kernel[0], options.strideH, dilation[0])
  left, right = _same_padding(shape[3], kernel[1], options.strideW, dilation[1])
  if not top + bottom + left + right:
    return value
  return ca.pad(
      value,
      common.uint32_vector([0, 0, 0, 0, top, bottom, left, right]),
      common.scalar_like(value, 0),
      "constant",
  )


def _translate_conv(ctx: Any, op: ir.Op) -> Any:
  """CONV_2D / DEPTHWISE_CONV_2D on NCHW data and `[O, I, KH, KW]` weights."""
  x, w = op.inputs[0], op.inputs[1]
  options = ctx.builtin_options(op)
  x_shape, w_shape = common.shape(x), common.shape(w)
  value = _pad_spatial(ctx.value(x), options, x_shape, w_shape[2:])
  groups = x_shape[1] // w_shape[1]
  result = ca.conv2d(
      value,
      ctx.value(w),
      np.array([options.strideH, options.strideW], np.uint32),
      np.array(
          [options.dilationHFactor or 1, options.dilationWFactor or 1],
          np.uint32,
      ),
      np.array(groups, np.uint32),
  )
  if len(op.inputs) > 2:
    bias = common.reshape(ctx.value(op.inputs[2]), (1, w_shape[0], 1, 1))
    result = ca.broadcasting_add(result, bias)
  return result


def _translate_transpose_conv(ctx: Any, op: ir.Op) -> Any:
  """TRANSPOSE_CONV (VALID) on NCHW data and `[I, O, KH, KW]` weights."""
  options = ctx.builtin_options(op)
  if options.padding != _VALID:
    raise NotImplementedError("test translator: VALID only")
  w, x = op.inputs[1], op.inputs[2]
  output_shape = ctx.required_constant(op, 0, "output shape")
  result = ca.conv_transpose2d(
      ctx.value(x),
      ctx.value(w),
      np.array([options.strideH, options.strideW], np.uint32),
      np.array([0, 0], np.uint32),
      np.array([1, 1], np.uint32),
      np.array([0, 0], np.uint32),
      np.array(1, np.uint32),
  )
  assert tuple(coreai_adapter.shape_of(result)) == tuple(output_shape)
  if len(op.inputs) > 3:
    bias = common.reshape(
        ctx.value(op.inputs[3]), (1, int(output_shape[1]), 1, 1)
    )
    result = ca.broadcasting_add(result, bias)
  return result


def _translate_max_pool(ctx: Any, op: ir.Op) -> Any:
  """MAX_POOL_2D (VALID) on NCHW data."""
  options = ctx.builtin_options(op)
  if options.padding != _VALID:
    raise NotImplementedError("test translator: VALID only")
  out = op.outputs[0]
  return ca.maxpool2d(
      coreai_adapter.tensor_type(
          common.shape(out), dtypes.facade_dtype(out.element_type)
      ),
      ctx.value(op.inputs[0]),
      coreai_adapter.constant(
          np.array([options.filterHeight, options.filterWidth], np.uint32)
      ),
      coreai_adapter.constant(
          np.array([options.strideH, options.strideW], np.uint32)
      ),
      coreai_adapter.constant(np.array([1, 1], np.uint32)),
      coreai_adapter.constant(np.array(False)),
  )


_SPATIAL = {
    "CONV_2D": _translate_conv,
    "DEPTHWISE_CONV_2D": _translate_conv,
    "TRANSPOSE_CONV": _translate_transpose_conv,
    "MAX_POOL_2D": _translate_max_pool,
}


def _registry(**overrides: registry_lib.OpRegistration):
  registrations = {
      **elementwise.REGISTRATIONS,
      **shape_ops.REGISTRATIONS,
      **reduce.REGISTRATIONS,
      **quant.REGISTRATIONS,
      **{
          name: registry_lib.OpRegistration(
              translator, layout_class=LayoutClass.SPATIAL
          )
          for name, translator in _SPATIAL.items()
      },
  }
  registrations.update(overrides)
  return registry_lib.build_registry(registrations)


REGISTRY = _registry()


# ------------------------------------------------------- NumPy references


def _conv_nhwc(x, w, b, *, stride=1, padding=_VALID, depthwise=False):
  """TFLite CONV_2D / DEPTHWISE_CONV_2D reference (dilation 1)."""
  kh, kw = w.shape[1:3]
  if padding == _SAME:
    top, bottom = _same_padding(x.shape[1], kh, stride, 1)
    left, right = _same_padding(x.shape[2], kw, stride, 1)
    x = np.pad(x, [(0, 0), (top, bottom), (left, right), (0, 0)])
  n, h, wd, c = x.shape
  oh, ow = (h - kh) // stride + 1, (wd - kw) // stride + 1
  channels = w.shape[3] if depthwise else w.shape[0]
  out = np.zeros((n, oh, ow, channels), np.float64)
  for i in range(oh):
    for j in range(ow):
      patch = x[:, i * stride : i * stride + kh, j * stride : j * stride + kw]
      if depthwise:
        multiplier = channels // c
        repeated = np.repeat(patch, multiplier, axis=3)
        out[:, i, j] = np.einsum("nhwc,hwc->nc", repeated, w[0])
      else:
        out[:, i, j] = np.einsum("nhwc,ohwc->no", patch, w)
  if b is not None:
    out += b
  return out


def _transpose_conv_nhwc(x, w, b, stride):
  """TFLite TRANSPOSE_CONV reference (VALID): filter `[O, KH, KW, I]`."""
  n, h, wd, _ = x.shape
  o, kh, kw, _ = w.shape
  out = np.zeros((n, (h - 1) * stride + kh, (wd - 1) * stride + kw, o))
  for i in range(h):
    for j in range(wd):
      out[
          :, i * stride : i * stride + kh, j * stride : j * stride + kw
      ] += np.einsum("ni,ohwi->nhwo", x[:, i, j], w)
  return out if b is None else out + b


def _max_pool_nhwc(x, size):
  n, h, w, c = x.shape
  return x.reshape(n, h // size, size, w // size, size, c).max(axis=(2, 4))


def _nchw(array):
  return np.ascontiguousarray(np.transpose(array, (0, 3, 1, 2)))


def _rng(seed):
  return np.random.default_rng(seed)


def _f32(rng, shape):
  return rng.standard_normal(shape).astype(np.float32)


def _conv_options(padding=_VALID, stride=1, activation=0):
  options = schema_fb.Conv2DOptionsT()
  options.padding = padding
  options.strideH = options.strideW = stride
  options.dilationHFactor = options.dilationWFactor = 1
  options.fusedActivationFunction = activation
  return options


def _pool_options(size=2):
  options = schema_fb.Pool2DOptionsT()
  options.padding = _VALID
  options.strideH = options.strideW = size
  options.filterHeight = options.filterWidth = size
  return options


class NumericsTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def _compile_and_run(
      self,
      builder: ModelBuilder,
      inputs: dict[str, np.ndarray],
      options: CompilerOptions,
      registry=REGISTRY,
  ) -> dict[str, np.ndarray]:
    model = builder.build()
    compiled = self.compile_model(
        model,
        registry,
        options=options,
        transforms=defaults.default_transforms(),
    )
    self.transformed = model
    return op_test_harness.run_graph(compiled, inputs)

  def _transposes(self) -> int:
    return test_util.count_ops(self.transformed.subgraph(0), OpCode.TRANSPOSE)

  # ------------------------------------------------------- float models

  @parameterized.product(
      planner=list(LayoutPlanner),
      activation_layout=[LayoutPolicy.NCHW, LayoutPolicy.PRESERVE],
      io_layout=[LayoutPolicy.PRESERVE, LayoutPolicy.NCHW],
  )
  def test_conv_chain(self, planner, activation_layout, io_layout):
    rng = _rng(0)
    x, w1, b1 = _f32(rng, (1, 6, 6, 3)), _f32(rng, (4, 3, 3, 3)), _f32(rng, 4)
    bias, w2 = _f32(rng, 4), _f32(rng, (2, 1, 1, 4))
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    w1i, b1i = builder.add_constant("w1", w1), builder.add_constant("b1", b1)
    a = builder.add_tensor("a", (1, 6, 6, 4))
    biasi = builder.add_constant("bias", bias)
    s = builder.add_tensor("s", (1, 6, 6, 4))
    r = builder.add_tensor("r", (1, 6, 6, 4))
    w2i = builder.add_constant("w2", w2)
    y = builder.add_output("y", (1, 6, 6, 2))
    builder.add_operator(
        "CONV_2D", [xi, w1i, b1i], [a], _conv_options(_SAME, 1, _RELU6)
    )
    builder.add_operator("ADD", [a, biasi], [s], schema_fb.AddOptionsT())
    builder.add_operator("RELU", [s], [r])
    builder.add_operator("CONV_2D", [r, w2i], [y], _conv_options())
    options = CompilerOptions(
        layout_planner=planner,
        activation_layout=activation_layout,
        io_layout=io_layout,
    )
    nchw_ports = io_layout is LayoutPolicy.NCHW
    outputs = self._compile_and_run(
        builder, {"x": _nchw(x) if nchw_ports else x}, options
    )
    a_ref = np.clip(_conv_nhwc(x, w1, b1, padding=_SAME), 0, 6)
    expected = _conv_nhwc(np.maximum(a_ref + bias, 0), w2, None)
    self.assert_outputs_close(
        outputs,
        {"y": _nchw(expected) if nchw_ports else expected},
        options=options,
    )
    expected_transposes = 0 if nchw_ports else 2
    if activation_layout is LayoutPolicy.PRESERVE:
      expected_transposes += 2
    self.assertEqual(self._transposes(), expected_transposes)

  def test_depthwise_and_transpose_conv(self):
    rng = _rng(1)
    x = _f32(rng, (1, 5, 5, 2))
    dw, db = _f32(rng, (1, 3, 3, 4)), _f32(rng, 4)
    tw, tb = _f32(rng, (3, 2, 2, 4)), _f32(rng, 3)
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    a = builder.add_tensor("a", (1, 3, 3, 4))
    options = schema_fb.DepthwiseConv2DOptionsT()
    options.padding = _VALID
    options.strideH = options.strideW = 1
    options.dilationHFactor = options.dilationWFactor = 1
    options.depthMultiplier = 2
    builder.add_operator(
        "DEPTHWISE_CONV_2D",
        [xi, builder.add_constant("dw", dw), builder.add_constant("db", db)],
        [a],
        options,
    )
    y = builder.add_output("y", (1, 6, 6, 3))
    transpose_options = schema_fb.TransposeConvOptionsT()
    transpose_options.padding = _VALID
    transpose_options.strideH = transpose_options.strideW = 2
    builder.add_operator(
        "TRANSPOSE_CONV",
        [
            builder.add_constant("shape", np.array([1, 6, 6, 3], np.int32)),
            builder.add_constant("tw", tw),
            a,
            builder.add_constant("tb", tb),
        ],
        [y],
        transpose_options,
    )
    outputs = self._compile_and_run(builder, {"x": x}, CompilerOptions())
    expected = _transpose_conv_nhwc(
        _conv_nhwc(x, dw, db, depthwise=True), tw, tb, 2
    )
    self.assert_outputs_close(outputs, {"y": expected})
    self.assertEqual(self._transposes(), 2)

  def test_axis_operators_in_an_nchw_region(self):
    rng = _rng(2)
    x, w = _f32(rng, (1, 4, 4, 3)), _f32(rng, (2, 1, 1, 3))
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    paddings = np.array([[0, 0], [1, 1], [0, 2], [0, 0]], np.int32)
    p = builder.add_tensor("p", (1, 6, 6, 3))
    builder.add_operator(
        "PAD", [xi, builder.add_constant("paddings", paddings)], [p]
    )
    pooled = builder.add_tensor("pooled", (1, 3, 3, 3))
    builder.add_operator("MAX_POOL_2D", [p], [pooled], _pool_options())
    conv = builder.add_tensor("conv", (1, 3, 3, 2))
    builder.add_operator(
        "CONV_2D",
        [pooled, builder.add_constant("w", w)],
        [conv],
        _conv_options(),
    )
    concat = builder.add_tensor("concat", (1, 3, 3, 5))
    concat_options = schema_fb.ConcatenationOptionsT()
    concat_options.axis = 3
    builder.add_operator(
        "CONCATENATION", [pooled, conv], [concat], concat_options
    )
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = False
    y = builder.add_output("y", (1, 3, 5))
    builder.add_operator(
        "MEAN",
        [concat, builder.add_constant("axes", np.array([1], np.int32))],
        [y],
        reducer,
    )
    outputs = self._compile_and_run(builder, {"x": x}, CompilerOptions())
    pooled_ref = _max_pool_nhwc(np.pad(x, paddings), 2)
    concat_ref = np.concatenate(
        [pooled_ref, _conv_nhwc(pooled_ref, w, None)], axis=3
    )
    self.assert_outputs_close(outputs, {"y": concat_ref.mean(axis=1)})
    # PAD joins the region (one transpose in); MEAN over H restores (N, W, C).
    self.assertEqual(self._transposes(), 2)

  # --------------------------------------------------- quantized models

  def _quantized_conv(self, rng):
    x = rng.integers(-20, 20, (1, 4, 4, 2), dtype=np.int8)
    w = rng.integers(-8, 8, (3, 1, 1, 2), dtype=np.int8)
    b = rng.integers(-50, 50, 3, dtype=np.int32)
    w_scales = np.array([0.1, 0.2, 0.3], np.float32)
    builder = ModelBuilder()
    xi = builder.add_input(
        "x", x.shape, ElementType.INT8, quantization_parameters=_Q(0.5, 2)
    )
    wi = builder.add_constant(
        "w", w, quantization_parameters=_Q(w_scales, 0, 0)
    )
    bi = builder.add_constant(
        "b", b, quantization_parameters=_Q(w_scales * 0.5, 0, 0)
    )
    a = builder.add_tensor(
        "a",
        (1, 4, 4, 3),
        ElementType.INT8,
        quantization_parameters=_Q(0.25, -3),
    )
    y = builder.add_output(
        "y",
        (1, 2, 2, 3),
        ElementType.INT8,
        quantization_parameters=_Q(0.25, -3),
    )
    builder.add_operator("CONV_2D", [xi, wi, bi], [a], _conv_options())
    builder.add_operator("MAX_POOL_2D", [a], [y], _pool_options())
    xf = (x.astype(np.float64) - 2) * 0.5
    wf = w.astype(np.float64) * w_scales[:, None, None, None]
    bf = b * w_scales * 0.5
    a_ref = np.clip(np.rint(_conv_nhwc(xf, wf, bf) / 0.25) - 3, -128, 127)
    y_ref = _max_pool_nhwc(a_ref, 2).astype(np.int8)
    return builder, x, y_ref

  @parameterized.named_parameters(
      ("per_op", RequantizePolicy.PER_OP),
      ("boundary", RequantizePolicy.BOUNDARY),
  )
  def test_quantized_convolution(self, requantize):
    builder, x, expected = self._quantized_conv(_rng(3))
    options = CompilerOptions(requantize=requantize)
    outputs = self._compile_and_run(builder, {"x": x}, options)
    self.assert_outputs_close(
        outputs, {"y": expected}, tolerance=op_test_harness.QUANTIZED_TOLERANCE
    )
    subgraph = self.transformed.subgraph(0)
    quantizes = test_util.count_ops(subgraph, OpCode.QUANTIZE)
    self.assertEqual(
        quantizes, 2 if requantize is RequantizePolicy.PER_OP else 1
    )

  def test_block_wise_weights(self):
    rng = _rng(4)
    x = _f32(rng, (1, 3, 3, 4))
    w = rng.integers(-8, 8, (2, 1, 1, 4), dtype=np.int8)
    scales = np.array([[[[0.5, 0.25]]], [[[0.125, 1.0]]]], np.float32)
    model = ir.Model.create()
    subgraph = model.add_subgraph("main")
    xt = subgraph.add_tensor(
        shape=x.shape, element_type=ElementType.FLOAT32, name="x"
    )
    scale_tensor = subgraph.add_tensor(
        shape=scales.shape,
        element_type=ElementType.FLOAT32,
        name="scales",
        weights=scales,
    )
    wt = subgraph.add_tensor(
        shape=w.shape, element_type=ElementType.INT8, name="w", weights=w
    )
    wt.set_quantization(ir.BlockWiseQuantization(scale_tensor, None, 2))
    yt = subgraph.add_tensor(
        shape=(1, 3, 3, 2), element_type=ElementType.FLOAT32, name="y"
    )
    subgraph.add_op(
        OpCode.CONV_2D, [xt, wt], [yt], builtin_options=_conv_options()
    )
    subgraph.set_inputs([xt])
    subgraph.set_outputs([yt])
    compiled = self.compile_model(
        model, REGISTRY, transforms=defaults.default_transforms()
    )
    outputs = op_test_harness.run_graph(compiled, {"x": x})
    wf = w.astype(np.float32) * np.repeat(scales, 2, axis=-1)
    self.assert_outputs_close(outputs, {"y": _conv_nhwc(x, wf, None)})
    conv = test_util.ops_of(model.subgraph(0), OpCode.CONV_2D)[0]
    self.assertEqual(test_util.producer(conv.inputs[1]).code, OpCode.TRANSPOSE)

  # -------------------------------------------------------------- fp16

  def test_fp16_convolution(self):
    rng = _rng(5)
    x, w, b = _f32(rng, (1, 4, 4, 3)), _f32(rng, (2, 3, 3, 3)), _f32(rng, 2)
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    y = builder.add_output("y", (1, 2, 2, 2))
    builder.add_operator(
        "CONV_2D",
        [xi, builder.add_constant("w", w), builder.add_constant("b", b)],
        [y],
        _conv_options(),
    )
    options = CompilerOptions(precision=Precision.FP16)
    outputs = self._compile_and_run(builder, {"x": x}, options)
    self.assertEqual(outputs["y"].dtype, np.float32)
    self.assert_outputs_close(
        outputs,
        {"y": _conv_nhwc(x, w, b)},
        options=options,
        tolerance=op_test_harness.Tolerance(rtol=1e-2, atol=2e-2),
    )

  def _rotary(self) -> ModelBuilder:
    builder = ModelBuilder()
    positions = builder.add_input("positions", (8, 1), ElementType.INT32)
    as_float = builder.add_tensor("as_float", (8, 1))
    angles = builder.add_tensor("angles", (8, 2))
    y = builder.add_output("y", (8, 2))
    builder.add_operator("CAST", [positions], [as_float])
    builder.add_operator(
        "MUL",
        [
            as_float,
            builder.add_constant("inv_freq", np.array([1.0, 0.1], np.float32)),
        ],
        [angles],
        schema_fb.MulOptionsT(),
    )
    builder.add_operator("COS", [angles], [y])
    return builder

  def test_protected_cone_keeps_angles_accurate(self):
    positions = np.arange(3001, 3017, 2, dtype=np.int32).reshape(8, 1)
    expected = np.cos(positions * np.array([1.0, 0.1]))
    options = CompilerOptions(precision=Precision.FP16)
    tolerance = op_test_harness.Tolerance(rtol=0.0, atol=5e-3)
    outputs = self._compile_and_run(
        self._rotary(), {"positions": positions}, options
    )
    self.assert_outputs_close(outputs, {"y": expected}, tolerance=tolerance)
    # Without the trait the odd positions are rounded to float16 (spacing 2
    # above 2048) and the cosines are off by up to 2 radians.
    unprotected = _registry(
        COS=registry_lib.OpRegistration(
            elementwise.REGISTRATIONS["COS"].translator,
            layout_class=LayoutClass.AGNOSTIC,
        )
    )
    outputs = self._compile_and_run(
        self._rotary(), {"positions": positions}, options, unprotected
    )
    self.assertGreater(np.max(np.abs(outputs["y"] - expected)), 0.5)

  def _rms_norm(self) -> ModelBuilder:
    """y = x * RSQRT(MEAN(x * x) + eps) over the last axis."""
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 8))
    sq = builder.add_tensor("sq", (2, 8))
    var = builder.add_tensor("var", (2, 1))
    var_eps = builder.add_tensor("var_eps", (2, 1))
    inv = builder.add_tensor("inv", (2, 1))
    y = builder.add_output("y", (2, 8))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    builder.add_operator("MUL", [x, x], [sq], schema_fb.MulOptionsT())
    builder.add_operator(
        "MEAN",
        [sq, builder.add_constant("axis", np.array([-1], np.int32))],
        [var],
        reducer,
    )
    builder.add_operator(
        "ADD",
        [var, builder.add_constant("eps", np.array([1e-6], np.float32))],
        [var_eps],
        schema_fb.AddOptionsT(),
    )
    builder.add_operator("RSQRT", [var_eps], [inv])
    builder.add_operator("MUL", [x, inv], [y], schema_fb.MulOptionsT())
    return builder

  def test_variance_cone_keeps_large_activations_finite(self):
    x = np.linspace(300.0, 1000.0, 16, dtype=np.float32).reshape(2, 8)
    x[:, ::2] *= -1
    expected = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    options = CompilerOptions(precision=Precision.FP16)
    tolerance = op_test_harness.Tolerance(rtol=1e-2, atol=1e-2)
    outputs = self._compile_and_run(self._rms_norm(), {"x": x}, options)
    self.assert_outputs_close(outputs, {"y": expected}, tolerance=tolerance)
    # Without the trait, x * x overflows float16 for |x| > 256, the RSQRT of
    # the infinite variance is zero and so is every output.
    unprotected = _registry(
        RSQRT=registry_lib.OpRegistration(
            elementwise.REGISTRATIONS["RSQRT"].translator,
            layout_class=LayoutClass.AGNOSTIC,
        )
    )
    outputs = self._compile_and_run(
        self._rms_norm(), {"x": x}, options, unprotected
    )
    self.assertGreater(np.max(np.abs(outputs["y"] - expected)), 0.5)

  @parameterized.parameters(1.0 / 256.0, 3.0 / 256.0)
  def test_scaled_sum_becomes_an_equivalent_mean(self, scale):
    # The float16 SUM of these 16 x 16 values (about 128000) would overflow.
    x = _rng(7).uniform(400.0, 600.0, (1, 16, 16, 4)).astype(np.float32)
    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    summed = builder.add_tensor("summed", (1, 4))
    y = builder.add_output("y", (1, 4))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = False
    builder.add_operator(
        "SUM",
        [xi, builder.add_constant("axes", np.array([1, 2], np.int32))],
        [summed],
        reducer,
    )
    builder.add_operator(
        "MUL",
        [summed, builder.add_constant("c", np.array([scale], np.float32))],
        [y],
        schema_fb.MulOptionsT(),
    )
    options = CompilerOptions(precision=Precision.FP16)
    outputs = self._compile_and_run(builder, {"x": x}, options)
    self.assert_outputs_close(
        outputs,
        {"y": x.astype(np.float64).sum(axis=(1, 2)) * scale},
        tolerance=op_test_harness.Tolerance(rtol=1e-2, atol=0.0),
    )
    subgraph = self.transformed.subgraph(0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.SUM), 0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.MEAN), 1)

  def test_layout_marks_are_on_converted_operators(self):
    builder, x, _ = self._quantized_conv(_rng(6))
    del x
    model = builder.build()
    model.infer_shapes()
    for transform in defaults.default_transforms():
      transform(model, CompilerOptions(), REGISTRY)
    conv = test_util.ops_of(model.subgraph(0), OpCode.CONV_2D)[0]
    self.assertTrue(layout.is_layout_ready(conv))

  def test_fp16_sub_byte_qat_preserves_clamping_numerics(self):
    rng = _rng(8)
    # Include activation values that saturate the learned QAT INT8 scales so
    # stripping intermediate QUANTIZE -> DEQUANTIZE staircases diverges sharply.
    x = (rng.standard_normal((1, 2, 2, 4)) * 3.0).astype(np.float32)
    w1 = np.array(
        [
            [[[1, -2, 1, -1]]],
            [[[-1, 1, -2, 1]]],
            [[[1, 1, 0, -2]]],
            [[[-2, 0, 1, 1]]],
        ],
        dtype=np.int8,
    )
    w1_scales = np.array([0.4, 0.3, 0.5, 0.35], dtype=np.float32)
    w2 = np.array(
        [
            [[[1, -1, 1, -2]]],
            [[[-2, 1, -1, 1]]],
        ],
        dtype=np.int8,
    )
    w2_scales = np.array([0.5, 0.25], dtype=np.float32)
    s0, s1, s2 = 0.01, 0.008, 0.01

    builder = ModelBuilder()
    xi = builder.add_input("x", x.shape)
    q0 = builder.add_tensor(
        "q0", x.shape, ElementType.INT8, quantization_parameters=_Q(s0, 0)
    )
    w1i = builder.add_constant(
        "w1",
        w1,
        ElementType.INT2,
        quantization_parameters=_Q(w1_scales, 0, 0),
    )
    q1 = builder.add_tensor(
        "q1", (1, 2, 2, 4), ElementType.INT8, quantization_parameters=_Q(s1, 0)
    )
    paddings = np.array([[0, 0], [0, 1], [0, 0], [0, 0]], np.int32)
    q1_pad = builder.add_tensor(
        "q1_pad",
        (1, 3, 2, 4),
        ElementType.INT8,
        quantization_parameters=_Q(s1, 0),
    )
    w2i = builder.add_constant(
        "w2",
        w2,
        ElementType.INT2,
        quantization_parameters=_Q(w2_scales, 0, 0),
    )
    q2 = builder.add_tensor(
        "q2", (1, 3, 2, 2), ElementType.INT8, quantization_parameters=_Q(s2, 0)
    )
    y = builder.add_output("y", (1, 3, 2, 2))
    builder.add_operator("QUANTIZE", [xi], [q0])
    builder.add_operator("CONV_2D", [q0, w1i], [q1], _conv_options())
    builder.add_operator(
        "PAD", [q1, builder.add_constant("paddings", paddings)], [q1_pad]
    )
    builder.add_operator("CONV_2D", [q1_pad, w2i], [q2], _conv_options())
    builder.add_operator("DEQUANTIZE", [q2], [y])

    options = CompilerOptions(precision=Precision.FP16)
    outputs = self._compile_and_run(builder, {"x": x}, options)

    q0_ref = np.clip(np.trunc(x / s0), -128, 127) * s0
    w1_ref = w1.astype(np.float64) * w1_scales[:, None, None, None]
    q1_clamped = np.clip(_conv_nhwc(q0_ref, w1_ref, None), -128 * s1, 127 * s1)
    q1_pad_ref = np.pad(q1_clamped, paddings)
    w2_ref = w2.astype(np.float64) * w2_scales[:, None, None, None]
    expected = (
        np.clip(np.trunc(_conv_nhwc(q1_pad_ref, w2_ref, None) / s2), -128, 127)
        * s2
    )
    unclamped = (
        np.clip(
            np.trunc(
                _conv_nhwc(
                    np.pad(_conv_nhwc(q0_ref, w1_ref, None), paddings),
                    w2_ref,
                    None,
                )
                / s2
            ),
            -128,
            127,
        )
        * s2
    )
    self.assertGreater(float(np.max(np.abs(unclamped - expected))), 0.2)
    self.assert_outputs_close(
        outputs,
        {"y": expected},
        options=options,
        tolerance=op_test_harness.Tolerance(rtol=2e-2, atol=2 * s2),
    )


if __name__ == "__main__":
  googletest.main()
