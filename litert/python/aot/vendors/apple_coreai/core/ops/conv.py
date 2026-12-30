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

"""Convolutions: CONV_2D, DEPTHWISE_CONV_2D and TRANSPOSE_CONV.

These are `LayoutClass.SPATIAL`: after the layout pass their data tensors
are NCHW and their filters are in the CoreAI layout:

*   CONV_2D `[O, I, KH, KW]` (`groups = C_in / I`);
*   DEPTHWISE_CONV_2D `[C * M, 1, KH, KW]` (`groups = C_in`);
*   TRANSPOSE_CONV `[I, O, KH, KW]`, with its `output_shape` operand in
    `[N, C, H, W]` order.

Filters and biases may be computed at runtime (dequantized or transposed
weights), so they are ordinary operands; only TRANSPOSE_CONV's
`output_shape` is a parameter. TFLite's SAME padding becomes an explicit
zero `pad` (`spatial.axis_padding`), strides and dilations map onto the
CoreAI operands, and the fused activation is applied by `lowering`.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import quantization
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import spatial
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
UnsupportedConfigurationError = common.UnsupportedConfigurationError
Value = coreai_adapter.Value


def _check_floating(operator: str, tensors: list[ir.Tensor]) -> None:
  """All tensors share one floating element type."""
  common.require_same_type(operator, tensors)
  if not common.is_floating(tensors[0]):
    raise UnsupportedConfigurationError(
        f"{operator} on {common.type_name(tensors[0])} tensors is not"
        " supported; it computes in FLOAT32 or FLOAT16."
    )


def _add_bias(
    operator: str,
    ctx: LoweringContext,
    result: Value,
    bias: ir.Tensor | None,
    channels: int,
) -> Value:
  """Adds a `[C]` bias along the channel axis of an NCHW result."""
  if bias is None:
    return result
  if common.shape(bias) != (channels,):
    raise ValueError(
        f"{operator}: bias {common.describe(bias)} must have shape"
        f" [{channels}], got {list(common.shape(bias))}."
    )
  return ca.broadcasting_add(
      result, common.reshape(ctx.value(bias), (1, channels, 1, 1))
  )


def _convolution(ctx: LoweringContext, op: ir.Op, *, depthwise: bool) -> Value:
  """CONV_2D / DEPTHWISE_CONV_2D on NCHW data and CoreAI-layout filters."""
  name = ctx.op_name(op)
  inputs = common.check_inputs(ctx, op, 2, 3)
  x, weights = inputs[0], inputs[1]
  bias = inputs[2] if len(inputs) == 3 else None
  out = common.single_output(ctx, op)
  _check_floating(name, [x, weights, out, *([bias] if bias else [])])
  n, c_in, height, width = spatial.nchw_shape(name, x, "input")
  weight_shape = common.shape(weights)
  if len(weight_shape) != 4:
    raise ValueError(
        f"{name}: filter {common.describe(weights)} must have rank 4, got"
        f" shape {list(weight_shape)}."
    )
  c_out, filter_channels, kh, kw = weight_shape
  options = ctx.builtin_options(op)
  window = spatial.Window(
      kernel=(kh, kw),
      stride=(
          spatial.positive(name, "stride_h", options.strideH),
          spatial.positive(name, "stride_w", options.strideW),
      ),
      dilation=(
          spatial.positive(name, "dilation_h_factor", options.dilationHFactor),
          spatial.positive(name, "dilation_w_factor", options.dilationWFactor),
      ),
  )
  if depthwise:
    if c_in < 1 or c_out < 1 or filter_channels != 1 or c_out % c_in:
      raise ValueError(
          f"{name}: filter shape {list(weight_shape)} must be"
          f" [C*M, 1, KH, KW] with C={c_in} input channels."
      )
    multiplier = int(getattr(options, "depthMultiplier", 0))
    if multiplier and multiplier != c_out // c_in:
      raise ValueError(
          f"{name}: depth_multiplier={multiplier} does not match the filter"
          f" ({c_out} output channels for {c_in} input channels)."
      )
    groups = c_in
  else:
    if c_in < 1 or filter_channels < 1 or c_in % filter_channels:
      raise ValueError(
          f"{name}: {c_in} input channels are not a multiple of the filter's"
          f" {filter_channels} input channels."
      )
    groups = c_in // filter_channels
    if c_out < 1 or c_out % groups:
      raise ValueError(
          f"{name}: {c_out} output channels are not divisible into {groups}"
          " groups."
      )
  pads = spatial.window_padding(name, options.padding, height, width, window)
  ekh, ekw = window.effective_kernel
  spatial.check_output(
      name,
      out,
      (
          n,
          c_out,
          spatial.output_size(options.padding, height, ekh, window.stride[0]),
          spatial.output_size(options.padding, width, ekw, window.stride[1]),
      ),
  )
  result = ca.conv2d(
      spatial.pad_hw(ctx.value(x), pads),
      ctx.value(weights),
      spatial.uint32_pair(window.stride),
      spatial.uint32_pair(window.dilation),
      np.array(groups, dtype=np.uint32),
  )
  return _add_bias(name, ctx, result, bias, c_out)


def translate_conv_2d(ctx: LoweringContext, op: ir.Op) -> Value:
  """CONV_2D (grouped when the filter has fewer input channels)."""
  return _convolution(ctx, op, depthwise=False)


def translate_depthwise_conv_2d(ctx: LoweringContext, op: ir.Op) -> Value:
  """DEPTHWISE_CONV_2D as a convolution with `groups = C_in`."""
  return _convolution(ctx, op, depthwise=True)


def _try_constant_float_array(
    tensor: ir.Tensor, depth: int = 0
) -> np.ndarray | None:
  """Evaluates a constant (or constant DEQUANTIZE/TRANSPOSE/CAST/RESHAPE) float tensor.

  Args:
    tensor: IR tensor to evaluate.
    depth: Current recursion depth along constant-folding ops.

  Returns:
    The evaluated floating-point NumPy array, or `None` if `tensor` is not a
    floating-point tensor, recursion `depth` exceeds 6, `tensor` is not a
    constant (nor produced by a supported constant `DEQUANTIZE`, `TRANSPOSE`,
    `CAST`, or `RESHAPE` chain), or a quantized `DEQUANTIZE` source lacks
    quantization parameters.
  """
  if depth > 6 or not common.is_floating(tensor):
    return None
  target = dtypes.numpy_dtype(tensor.element_type)
  if tensor.is_constant:
    return dtypes.constant_array(tensor).astype(target, copy=False)
  op = tensor.defining_op
  if op is None:
    return None
  if op.code == ir.OpCode.DEQUANTIZE:
    src = op.inputs[0]
    if not src.is_constant:
      return None
    if common.is_floating(src):
      return dtypes.constant_array(src).astype(target, copy=False)
    if common.is_quantized_storage(src):
      params = quantization.params_of(src)
      if params is not None:
        return quantization.dequantize_array(
            dtypes.constant_array(src), params, target
        )
    return None
  if (
      op.code == ir.OpCode.TRANSPOSE
      and len(op.inputs) == 2
      and op.inputs[1].is_constant
  ):
    base = _try_constant_float_array(op.inputs[0], depth + 1)
    if base is None:
      return None
    perm = [int(p) for p in dtypes.constant_array(op.inputs[1]).reshape(-1)]
    return np.transpose(base, perm)
  if op.code == ir.OpCode.CAST and len(op.inputs) == 1:
    base = _try_constant_float_array(op.inputs[0], depth + 1)
    if base is None:
      return None
    return base.astype(target, copy=False)
  if op.code == ir.OpCode.RESHAPE and tensor.shape is not None:
    base = _try_constant_float_array(op.inputs[0], depth + 1)
    if base is None:
      return None
    return base.reshape(tuple(int(d) for d in tensor.shape))
  return None


def _polyphase_transpose_conv(
    ctx: LoweringContext,
    x: Value,
    weights_tensor: ir.Tensor,
    *,
    n: int,
    c_in: int,
    c_out: int,
    height: int,
    width: int,
    kh: int,
    kw: int,
    stride: tuple[int, int],
) -> tuple[Value, tuple[int, int]]:
  """Lowers `TRANSPOSE_CONV` via polyphase stride-1 `conv2d` (rank <= 5).

  Apple's ANE compiler aborts on `conv_transpose2d` with stride > 2
  (`ZinIrMappedData_Impl.h:371`) and fails MLIR module verification on
  multi-consumer sliced outputs of stride-2 `conv_transpose2d`. Decomposing the
  transposed convolution into `sh * sw` polyphase sub-kernels evaluated with a
  single stride-1 `conv2d` followed by rank-5 phase interleaving is
  mathematically exact and compiles natively on ANE.

  Args:
    ctx: Lowering context.
    x: Input tensor value in NCHW layout.
    weights_tensor: Weight tensor in `(c_in, c_out, kh, kw)` layout.
    n: Batch size of `x`.
    c_in: Number of input channels.
    c_out: Number of output channels.
    height: Input height.
    width: Input width.
    kh: Kernel height.
    kw: Kernel width.
    stride: `(stride_h, stride_w)` convolution stride pair.

  Returns:
    A `(value, (out_h, out_w))` tuple with the interleaved output tensor in NCHW
    layout and its spatial dimensions.
  """
  sh, sw = stride
  k_h = (kh + sh - 1) // sh
  k_w = (kw + sw - 1) // sw
  kh_eff = k_h * sh
  kw_eff = k_w * sw
  poly_out_channels = c_out * sh * sw
  const_w = _try_constant_float_array(weights_tensor)
  if const_w is not None:
    w_pad = np.pad(
        const_w, ((0, 0), (0, 0), (0, kh_eff - kh), (0, kw_eff - kw))
    )
    w_poly = (
        w_pad.reshape(c_in, c_out, k_h, sh, k_w, sw)[:, :, ::-1, :, ::-1, :]
        .transpose(1, 3, 5, 0, 2, 4)
        .reshape(poly_out_channels, c_in, k_h, k_w)
    )
    w = coreai_adapter.constant(np.ascontiguousarray(w_poly))
  else:
    w = spatial.pad_hw(
        ctx.value(weights_tensor), (0, kh_eff - kh, 0, kw_eff - kw)
    )
    w = common.reshape(w, (c_in * c_out, k_h, sh, k_w, sw))
    w = ca.reverse(w, common.int32_vector([1, 3]))
    w = ca.transpose(w, np.array([0, 2, 4, 1, 3], dtype=np.uint32))
    w = common.reshape(w, (c_in, c_out, sh * sw, k_h, k_w))
    w = ca.transpose(w, np.array([1, 2, 0, 3, 4], dtype=np.uint32))
    w = common.reshape(w, (poly_out_channels, c_in, k_h, k_w))

  x_pad = spatial.pad_hw(x, (k_h - 1, k_h - 1, k_w - 1, k_w - 1))
  y = ca.conv2d(
      x_pad,
      w,
      spatial.uint32_pair((1, 1)),
      spatial.uint32_pair((1, 1)),
      np.array(1, dtype=np.uint32),
  )
  q_h = height + k_h - 1
  q_w = width + k_w - 1
  if sw > 1:
    y = common.reshape(y, (n, c_out * sh, sw, q_h, q_w))
    y = ca.transpose(y, np.array([0, 1, 3, 4, 2], dtype=np.uint32))
    y = common.reshape(y, (n, c_out * sh, q_h, q_w * sw))
  if sh > 1:
    y = common.reshape(y, (n, c_out, sh, q_h, q_w * sw))
    y = ca.transpose(y, np.array([0, 1, 3, 2, 4], dtype=np.uint32))
    y = common.reshape(y, (n, c_out, q_h * sh, q_w * sw))
  return y, (q_h * sh, q_w * sw)


def _crop_and_pad_output(
    value: Value,
    *,
    n: int,
    c_out: int,
    full: tuple[int, int],
    extent: tuple[int, int],
    befores: Sequence[int],
    target: tuple[int, int],
) -> Value:
  """Crops `value` from `befores` and zero-pads to `target` spatial extent."""
  kept = [min(f - b, t) for f, b, t in zip(full, befores, target)]
  if any(befores) or tuple(kept) != extent:
    value = ca.slice_(
        value,
        common.int32_vector([0, 0, befores[0], befores[1]]),
        common.int32_vector(
            [n, c_out, befores[0] + kept[0], befores[1] + kept[1]]
        ),
        common.int32_vector([1, 1, 1, 1]),
    )
  return spatial.pad_hw(
      value, (0, target[0] - kept[0], 0, target[1] - kept[1])
  )


def translate_transpose_conv(ctx: LoweringContext, op: ir.Op) -> Value:
  """TRANSPOSE_CONV: the full transposed convolution cropped like TFLite.

  The full result has extent `(in - 1) * stride + k`; TFLite keeps `out`
  elements starting at its padding `before` (derived from `output_shape`,
  stride, kernel and padding scheme) and leaves outputs beyond the full
  result zero (before the bias). A symmetric crop maps onto
  `conv_transpose2d`'s padding; other crops are an explicit slice (and pad).
  Strides above 1 use a polyphase stride-1 `conv2d` lowering so ANE compiles
  cleanly.

  Args:
    ctx: Lowering context.
    op: The `TRANSPOSE_CONV` operator to lower.

  Returns:
    The lowered CoreAI value before any fused activation.
  """
  name = "TRANSPOSE_CONV"
  inputs = common.check_inputs(ctx, op, 3, 4)
  weights, x = inputs[1], inputs[2]
  bias = inputs[3] if len(inputs) == 4 else None
  out = common.single_output(ctx, op)
  _check_floating(name, [x, weights, out, *([bias] if bias else [])])
  n, c_in, height, width = spatial.nchw_shape(name, x, "input")
  weight_shape = common.shape(weights)
  if len(weight_shape) != 4 or weight_shape[0] != c_in:
    raise ValueError(
        f"{name}: filter {common.describe(weights)} must be [I, O, KH, KW]"
        f" with I={c_in}, got shape {list(weight_shape)}."
    )
  _, c_out, kh, kw = weight_shape
  output_shape = tuple(
      int(dim)
      for dim in common.constant_vector(ctx, op, 0, f"{name} output_shape")
  )
  expected = (n, c_out)
  if len(output_shape) != 4 or output_shape[:2] != expected:
    raise ValueError(
        f"{name}: output_shape {list(output_shape)} must be [N, C, H, W] with"
        f" N={n} and C={c_out}."
    )
  spatial.check_output(name, out, output_shape)
  options = ctx.builtin_options(op)
  stride = (
      spatial.positive(name, "stride_h", options.strideH),
      spatial.positive(name, "stride_w", options.strideW),
  )
  full = ((height - 1) * stride[0] + kh, (width - 1) * stride[1] + kw)
  target = output_shape[2:]
  # TFLite derives the crop from the requested output size
  # (`ComputePaddingHeightWidth` with the output extent as the input of a
  # forward window): `before = max((in' - 1) * stride + k - out, 0) // 2`.
  befores = [
      spatial.axis_padding(name, options.padding, t, k, s)[0]
      for t, k, s in zip(target, (kh, kw), stride)
  ]
  if stride[0] > 1 or stride[1] > 1:
    value, extent = _polyphase_transpose_conv(
        ctx,
        ctx.value(x),
        weights,
        n=n,
        c_in=c_in,
        c_out=c_out,
        height=height,
        width=width,
        kh=kh,
        kw=kw,
        stride=stride,
    )
    value = _crop_and_pad_output(
        value,
        n=n,
        c_out=c_out,
        full=full,
        extent=extent,
        befores=befores,
        target=target,
    )
    return _add_bias(name, ctx, value, bias, c_out)

  symmetric = all(f - 2 * b == t for b, f, t in zip(befores, full, target))
  value = ca.conv_transpose2d(
      ctx.value(x),
      ctx.value(weights),
      spatial.uint32_pair(stride),
      spatial.uint32_pair(befores if symmetric else (0, 0)),
      spatial.uint32_pair((1, 1)),
      spatial.uint32_pair((0, 0)),
      np.array(1, dtype=np.uint32),
  )
  if not symmetric:
    value = _crop_and_pad_output(
        value,
        n=n,
        c_out=c_out,
        full=full,
        extent=full,
        befores=befores,
        target=target,
    )
  return _add_bias(name, ctx, value, bias, c_out)


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "CONV_2D": common.register(
        translate_conv_2d, layout_class=LayoutClass.SPATIAL
    ),
    "DEPTHWISE_CONV_2D": common.register(
        translate_depthwise_conv_2d, layout_class=LayoutClass.SPATIAL
    ),
    "TRANSPOSE_CONV": common.register(
        translate_transpose_conv,
        layout_class=LayoutClass.SPATIAL,
        parameter_inputs=(0,),
    ),
}
