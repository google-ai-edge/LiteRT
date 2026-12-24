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

"""Pooling and resizing operators.

MAX_POOL_2D, AVERAGE_POOL_2D, RESIZE_BILINEAR and RESIZE_NEAREST_NEIGHBOR are
all `LayoutClass.SPATIAL` and see NCHW data after the layout pass.

*   MAX_POOL_2D pads SAME windows with `-inf` and runs `maxpool2d`.
*   AVERAGE_POOL_2D divides a zero-padded `sumpool2d` by the number of
    non-padding elements under each window (TFLite excludes padding). Its
    `composite` lowering wraps the computation in the CoreAI-Torch
    `avg_pool_2d` composite (`AVG_POOL_2D_COMPOSITE`); windows whose SAME
    padding is asymmetric, which that contract cannot express, use the
    primitive lowering with a warning.
*   RESIZE_BILINEAR maps TFLite's coordinate transforms (default,
    `align_corners`, `half_pixel_centers`) exactly onto `interpolate`'s
    affine `scale` / `offset`; `interpolate` computes the source coordinate of
    output index `o` as `(o + 0.5 - offset) / scale - 0.5`, clamped to the
    input (pinned by the tests).
*   RESIZE_NEAREST_NEIGHBOR uses integer source indices computed on the host
    with the float32 arithmetic of TFLite's reference kernel: integer
    upsampling factors repeat elements (`broadcast_to`); other sizes gather
    the rows and columns.

Fused activations are applied by `lowering`.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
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

AVG_POOL_2D_COMPOSITE = "avg_pool_2d"
"""Name of the composite AVERAGE_POOL_2D emits under the `composite` lowering.

Its inputs follow the CoreAI-Torch contract: the data plus `kernel_size`,
`stride` and `padding` (`int32[2]`, (H, W) order, symmetric padding),
`ceil_mode` and `count_include_pad` (`bool`) and `divisor_override`
(`int32`, 0 for none).
"""

AVG_POOL_2D_INPUT_NAMES = (
    "input",
    "kernel_size",
    "stride",
    "padding",
    "ceil_mode",
    "count_include_pad",
    "divisor_override",
)


# ------------------------------------------------------------------ pooling


def _pool_window(
    ctx: LoweringContext, op: ir.Op
) -> tuple[ir.Tensor, ir.Tensor, spatial.Window, tuple[int, int, int, int]]:
  """Validates a pooling operator; returns input, output, window and pads."""
  name = ctx.op_name(op)
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  common.require_same_type(name, [x, out])
  if not common.is_floating(x):
    raise UnsupportedConfigurationError(
        f"{name} on {common.type_name(x)} tensors is not supported; it"
        " computes in FLOAT32 or FLOAT16."
    )
  n, c, height, width = spatial.nchw_shape(name, x, "input")
  options = ctx.builtin_options(op)
  window = spatial.Window(
      kernel=(
          spatial.positive(name, "filter_height", options.filterHeight),
          spatial.positive(name, "filter_width", options.filterWidth),
      ),
      stride=(
          spatial.positive(name, "stride_h", options.strideH),
          spatial.positive(name, "stride_w", options.strideW),
      ),
  )
  pads = spatial.window_padding(name, options.padding, height, width, window)
  spatial.check_output(
      name,
      out,
      (
          n,
          c,
          spatial.output_size(
              options.padding, height, window.kernel[0], window.stride[0]
          ),
          spatial.output_size(
              options.padding, width, window.kernel[1], window.stride[1]
          ),
      ),
  )
  return x, out, window, pads


def translate_max_pool_2d(ctx: LoweringContext, op: ir.Op) -> Value:
  """MAX_POOL_2D: SAME windows are padded with `-inf`."""
  x, out, window, pads = _pool_window(ctx, op)
  return ca.maxpool2d(
      coreai_adapter.tensor_type(
          common.shape(out), dtypes.facade_dtype(out.element_type)
      ),
      spatial.pad_hw(ctx.value(x), pads, -np.inf),
      coreai_adapter.constant(spatial.uint32_pair(window.kernel)),
      coreai_adapter.constant(spatial.uint32_pair(window.stride)),
      coreai_adapter.constant(spatial.uint32_pair((1, 1))),
      coreai_adapter.constant(np.array(False)),
  )


def _average_pool(
    value: Value,
    window: spatial.Window,
    pads: Sequence[int],
    out_shape: tuple[int, int],
) -> Value:
  """Average over the non-padding elements of each window of NCHW `value`."""
  _, _, height, width = coreai_adapter.shape_of(value)
  # The SDK's `sumpool2d` leaves its default `dilation` unconverted ("Operand
  # 3 of coreai.sum_pool_2d must be a Value"), so every operand is passed as
  # an explicit constant.
  summed = ca.sumpool2d(
      spatial.pad_hw(value, pads),
      coreai_adapter.constant(spatial.uint32_pair(window.kernel)),
      coreai_adapter.constant(spatial.uint32_pair(window.stride)),
      coreai_adapter.constant(spatial.uint32_pair((1, 1))),
  )
  dtype = dtypes.numpy_dtype_of(coreai_adapter.dtype_of(value))
  counts = spatial.valid_counts(height, width, window, pads, out_shape)
  if np.all(counts == counts.flat[0]):
    divisor = coreai_adapter.constant(np.array(counts.flat[0], dtype=dtype))
  else:
    divisor = coreai_adapter.constant(
        counts.astype(dtype).reshape(1, 1, *out_shape)
    )
  return ca.broadcasting_divide(summed, divisor)


def translate_average_pool_2d(ctx: LoweringContext, op: ir.Op) -> Value:
  """AVERAGE_POOL_2D: padding is excluded from each window's count."""
  x, out, window, pads = _pool_window(ctx, op)
  _, _, out_height, out_width = common.shape(out)
  out_shape = (out_height, out_width)
  value = ctx.value(x)
  if ctx.options.lowering("AVERAGE_POOL_2D") != "composite":
    return _average_pool(value, window, pads, out_shape)
  top, bottom, left, right = pads
  if top != bottom or left != right:
    ctx.warn_once(
        "AVERAGE_POOL_2D",
        "asymmetric_padding",
        "AVERAGE_POOL_2D: the avg_pool_2d composite takes symmetric padding;"
        f" SAME padding {list(pads)} (top, bottom, left, right) uses the"
        " primitive lowering.",
    )
    return _average_pool(value, window, pads, out_shape)

  def body(arguments: Sequence[Value]) -> Value:
    return _average_pool(arguments[0], window, pads, out_shape)

  operands = [
      value,
      coreai_adapter.constant(np.array(window.kernel, dtype=np.int32)),
      coreai_adapter.constant(np.array(window.stride, dtype=np.int32)),
      coreai_adapter.constant(np.array([top, left], dtype=np.int32)),
      coreai_adapter.constant(np.array(False)),
      coreai_adapter.constant(np.array(False)),
      coreai_adapter.constant(np.array(0, dtype=np.int32)),
  ]
  (result,) = ctx.composite(
      AVG_POOL_2D_COMPOSITE,
      operands,
      body,
      input_names=AVG_POOL_2D_INPUT_NAMES,
      key=(window, tuple(pads)),
  )
  return result


# ------------------------------------------------------------------- resize


def _resize_operands(
    ctx: LoweringContext, op: ir.Op, *, floating_only: bool
) -> tuple[ir.Tensor, tuple[int, int, int, int], tuple[int, int], bool, bool]:
  """Validates a resize; returns input, NCHW shape, size and the flags."""
  name = ctx.op_name(op)
  x, _ = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type(name, [x, out])
  if floating_only and not common.is_floating(x):
    raise UnsupportedConfigurationError(
        f"{name} on {common.type_name(x)} tensors is not supported; it"
        " interpolates in FLOAT32 or FLOAT16."
    )
  n, c, height, width = spatial.nchw_shape(name, x, "input")
  size = common.constant_vector(ctx, op, 1, f"{name} size")
  if size.size != 2 or np.any(size < 1):
    raise ValueError(
        f"{name}: size must hold two positive values [new_height, new_width],"
        f" got {size.tolist()}."
    )
  new_size = (int(size[0]), int(size[1]))
  spatial.check_output(name, out, (n, c, *new_size))
  options = common.options_of(op)
  align_corners = bool(getattr(options, "alignCorners", False))
  half_pixel_centers = bool(getattr(options, "halfPixelCenters", False))
  if align_corners and half_pixel_centers:
    raise ValueError(
        f"{name}: align_corners and half_pixel_centers are mutually exclusive."
    )
  return x, (n, c, height, width), new_size, align_corners, half_pixel_centers


def _source_scale(in_size: int, out_size: int, align_corners: bool) -> float:
  """TFLite's `scale` from output to input coordinates along one axis."""
  if align_corners and out_size > 1:
    return (in_size - 1) / (out_size - 1)
  if align_corners:
    return 0.0
  return in_size / out_size


def translate_resize_bilinear(ctx: LoweringContext, op: ir.Op) -> Value:
  """RESIZE_BILINEAR with TFLite's coordinate transforms.

  TFLite samples output index `o` at `a * o + b` (`a` the axis scale, `b`
  is `0.5 * a - 0.5` under `half_pixel_centers`, else 0), clamped to the
  input. `interpolate` samples at `(o + 0.5 - offset) / scale - 0.5`, so
  `scale = 1 / a` and `offset = 0.5 - (b + 0.5) / a`; a zero `a` (a single
  output under `align_corners`) only ever samples index 0, where any scale
  works.

  Args:
    ctx: Lowering context.
    op: The `RESIZE_BILINEAR` operator to lower.

  Returns:
    The lowered CoreAI value.
  """
  x, (n, c, height, width), new_size, align, half_pixel = _resize_operands(
      ctx, op, floating_only=True
  )
  scales, offsets = [1.0, 1.0], [0.0, 0.0]
  for in_size, out_size in zip((height, width), new_size):
    a = _source_scale(in_size, out_size, align)
    b = 0.5 * a - 0.5 if half_pixel else 0.0
    if a == 0.0:
      a, b = 1.0, 0.0
    scales.append(1.0 / a)
    offsets.append(0.5 - (b + 0.5) / a)
  # The SDK does not document `interpolate`'s coordinate transform; the
  # formula above was established on the CoreAI CPU runtime and is pinned by
  # the bilinear numerics tests.
  return ca.interpolate(
      ctx.value(x),
      np.array([n, c, *new_size], dtype=np.int32),
      np.array(scales, dtype=np.float32),
      np.array(offsets, dtype=np.float32),
      "linear",
  )


def nearest_indices(
    in_size: int, out_size: int, align_corners: bool, half_pixel_centers: bool
) -> np.ndarray:
  """TFLite's nearest-neighbor source index of every output index.

  Mirrors `GetNearestNeighbor` of TFLite's reference kernel, including its
  float32 arithmetic: where the exact source coordinate is an integer (or a
  half under `align_corners`), the float32 product can land just below it and
  select the previous index (e.g. output 23 of 14 -> 46 reads input 6).

  Args:
    in_size: Input extent.
    out_size: Output extent.
    align_corners: `ResizeNearestNeighborOptions.align_corners`.
    half_pixel_centers: `ResizeNearestNeighborOptions.half_pixel_centers`.

  Returns:
    `int64` indices of shape `(out_size,)`.
  """
  if align_corners and out_size > 1:
    scale = np.float32(in_size - 1) / np.float32(out_size - 1)
  else:
    scale = np.float32(in_size) / np.float32(out_size)
  offset = np.float32(0.5 if half_pixel_centers else 0.0)
  source = (np.arange(out_size, dtype=np.float32) + offset) * scale
  indices = np.floor(source)
  if align_corners:
    # `std::round` of a non-negative value: ties go up. `source - indices` is
    # exact, unlike `source + 0.5`.
    indices += source - indices >= 0.5
  indices = np.minimum(indices.astype(np.int64), in_size - 1)
  return np.maximum(indices, 0) if half_pixel_centers else indices


def _gather_axis(value: Value, indices: np.ndarray, axis: int) -> Value:
  """Selects `indices` along `axis` of a rank-four value."""
  rank = len(coreai_adapter.shape_of(value))
  to_front = [axis, *(i for i in range(rank) if i != axis)]
  back = [to_front.index(i) for i in range(rank)]
  moved = ca.transpose(value, np.array(to_front, dtype=np.uint32))
  gathered = ca.gather_nd(
      moved,
      coreai_adapter.constant(indices.astype(np.int32).reshape(-1, 1)),
  )
  return ca.transpose(gathered, np.array(back, dtype=np.uint32))


def translate_resize_nearest_neighbor(ctx: LoweringContext, op: ir.Op) -> Value:
  """RESIZE_NEAREST_NEIGHBOR with TFLite's exact source indices."""
  x, (n, c, height, width), new_size, align, half_pixel = _resize_operands(
      ctx, op, floating_only=False
  )
  value = ctx.value(x)
  index_sets = [
      nearest_indices(in_size, out_size, align, half_pixel)
      for in_size, out_size in zip((height, width), new_size)
  ]
  factors = [
      out_size // in_size if out_size % in_size == 0 else 0
      for in_size, out_size in zip((height, width), new_size)
  ]
  repeats = all(
      factor and np.array_equal(indices, np.arange(out_size) // factor)
      for factor, indices, out_size in zip(factors, index_sets, new_size)
  )
  if repeats:
    fh, fw = factors
    cur_h, cur_w = height, width
    # Repeat one spatial axis at a time so intermediate tensors stay at
    # rank <= 5 (ANE rejects rank-6 reshapes with "output rank 6 exceeds the
    # max rank 5").
    if fh > 1:
      expanded = common.reshape(value, (n, c, cur_h, 1, cur_w))
      expanded = ca.broadcast_to(
          expanded, np.array([n, c, cur_h, fh, cur_w], dtype=np.int64)
      )
      cur_h = new_size[0]
      value = common.reshape(expanded, (n, c, cur_h, cur_w))
    if fw > 1:
      expanded = common.reshape(value, (n, c, cur_h, cur_w, 1))
      expanded = ca.broadcast_to(
          expanded, np.array([n, c, cur_h, cur_w, fw], dtype=np.int64)
      )
      cur_w = new_size[1]
      value = common.reshape(expanded, (n, c, cur_h, cur_w))
    return value
  for axis, (indices, in_size) in enumerate(
      zip(index_sets, (height, width)), start=2
  ):
    if not np.array_equal(indices, np.arange(in_size)):
      value = _gather_axis(value, indices, axis)
  return value


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "MAX_POOL_2D": common.register(
        translate_max_pool_2d, layout_class=LayoutClass.SPATIAL
    ),
    "AVERAGE_POOL_2D": common.register(
        translate_average_pool_2d, layout_class=LayoutClass.SPATIAL
    ),
    "RESIZE_BILINEAR": common.register(
        translate_resize_bilinear,
        layout_class=LayoutClass.SPATIAL,
        parameter_inputs=(1,),
    ),
    "RESIZE_NEAREST_NEIGHBOR": common.register(
        translate_resize_nearest_neighbor,
        layout_class=LayoutClass.SPATIAL,
        parameter_inputs=(1,),
    ),
}
