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

"""Shared helpers of the spatial and linear-algebra operator tests.

Models are built in TFLite's own conventions (NHWC data, OHWI filters,
quantized tensors) and compiled through the default IR passes
(`TRANSFORMS`), so the references below implement TFLite's NHWC semantics
directly in NumPy, independently of the translators.
"""

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from litert.python.aot.vendors.apple_coreai.core.ops import all_ops
from litert.python.aot.vendors.apple_coreai.core.transforms import defaults
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ElementType = ir.ElementType
SAME = schema_fb.Padding.SAME
VALID = schema_fb.Padding.VALID

REGISTRY = all_ops.default_registry()
"""Every operator of `core/ops`."""

TRANSFORMS = defaults.default_transforms()
"""The compiler's IR passes (precision, then layout)."""


def rng(seed: int = 11) -> np.random.Generator:
  """Returns a seeded NumPy random number generator for deterministic tests."""
  return np.random.default_rng(seed)


# ------------------------------------------------------------- quantization


def quantize(
    real: np.ndarray,
    scales: Any,
    zero_points: Any = 0,
    axis: int = 0,
    dtype: Any = np.int8,
) -> np.ndarray:
  """Affine quantization (round half to even, saturating)."""
  real = np.asarray(real, np.float64)
  scale = _broadcast(scales, real.ndim, axis)
  zero = _broadcast(zero_points, real.ndim, axis)
  low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
  return np.clip(np.rint(real / scale) + zero, low, high).astype(dtype)


def dequantize(
    codes: np.ndarray, scales: Any, zero_points: Any = 0, axis: int = 0
) -> np.ndarray:
  """`(codes - zero_point) * scale` in float64."""
  codes = np.asarray(codes, np.float64)
  return (codes - _broadcast(zero_points, codes.ndim, axis)) * _broadcast(
      scales, codes.ndim, axis
  )


def _broadcast(param: Any, rank: int, axis: int) -> np.ndarray:
  param = np.asarray(param, np.float64).reshape(-1)
  if param.size == 1:
    return param.reshape(())
  shape = [1] * rank
  shape[axis] = param.size
  return param.reshape(shape)


def set_blockwise(
    model: ir.Model,
    tensor_name: str,
    scales: np.ndarray,
    block_size: int,
) -> None:
  """Gives tensor `tensor_name` symmetric block-wise parameters (in place)."""
  subgraph = model.subgraph(0)
  (tensor,) = [t for t in subgraph.tensors if t.name == tensor_name]
  scales_tensor = subgraph.add_tensor(
      shape=scales.shape,
      element_type=ElementType.from_numpy(scales.dtype),
      name=f"{tensor_name}_scales",
      weights=scales.tobytes(),
  )
  tensor.set_quantization(
      ir.BlockWiseQuantization(scales_tensor, None, block_size)
  )


def blockwise_dequantize(
    codes: np.ndarray, scales: np.ndarray, block_size: int
) -> np.ndarray:
  """Block-wise dequantization along the last axis (symmetric)."""
  return codes.astype(np.float64) * np.repeat(
      scales.astype(np.float64), block_size, axis=-1
  )


# ------------------------------------------------------ TFLite references


def same_padding(
    size: int, kernel: int, stride: int, dilation: int = 1
) -> tuple[int, int]:
  """TFLite's `(before, after)` SAME padding."""
  effective = (kernel - 1) * dilation + 1
  out = -(-size // stride)
  total = max((out - 1) * stride + effective - size, 0)
  return total // 2, total - total // 2


def _padded(
    x: np.ndarray,
    padding: int,
    kernel: Sequence[int],
    stride: Sequence[int],
    dilation: Sequence[int],
    fill: float,
) -> np.ndarray:
  """Pads the H and W axes of NHWC array `x` when `padding == SAME`."""
  if padding != SAME:
    return x
  top, bottom = same_padding(x.shape[1], kernel[0], stride[0], dilation[0])
  left, right = same_padding(x.shape[2], kernel[1], stride[1], dilation[1])
  return np.pad(
      x,
      [(0, 0), (top, bottom), (left, right), (0, 0)],
      constant_values=fill,
  )


def conv2d_nhwc(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    *,
    stride: Sequence[int] = (1, 1),
    dilation: Sequence[int] = (1, 1),
    padding: int = VALID,
) -> np.ndarray:
  """TFLite CONV_2D: `x [N, H, W, C]`, `w [O, KH, KW, I]` (grouped if I < C)."""
  x = np.asarray(x, np.float64)
  w = np.asarray(w, np.float64)
  o, kh, kw, i = w.shape
  groups = x.shape[3] // i
  xp = _padded(x, padding, (kh, kw), stride, dilation, 0.0)
  ekh, ekw = (kh - 1) * dilation[0] + 1, (kw - 1) * dilation[1] + 1
  oh = (xp.shape[1] - ekh) // stride[0] + 1
  ow = (xp.shape[2] - ekw) // stride[1] + 1
  out = np.zeros((x.shape[0], oh, ow, o))
  per_group = o // groups
  for y in range(oh):
    for z in range(ow):
      patch = xp[
          :,
          y * stride[0] : y * stride[0] + ekh : dilation[0],
          z * stride[1] : z * stride[1] + ekw : dilation[1],
          :,
      ]
      for oc in range(o):
        g = oc // per_group
        out[:, y, z, oc] = np.sum(
            patch[..., g * i : (g + 1) * i] * w[oc], axis=(1, 2, 3)
        )
  return out if b is None else out + np.asarray(b, np.float64)


def depthwise_nhwc(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    *,
    stride: Sequence[int] = (1, 1),
    dilation: Sequence[int] = (1, 1),
    padding: int = VALID,
) -> np.ndarray:
  """TFLite DEPTHWISE_CONV_2D: `w [1, KH, KW, C * M]`."""
  x = np.asarray(x, np.float64)
  w = np.asarray(w, np.float64)
  _, kh, kw, cm = w.shape
  multiplier = cm // x.shape[3]
  xp = _padded(x, padding, (kh, kw), stride, dilation, 0.0)
  ekh, ekw = (kh - 1) * dilation[0] + 1, (kw - 1) * dilation[1] + 1
  oh = (xp.shape[1] - ekh) // stride[0] + 1
  ow = (xp.shape[2] - ekw) // stride[1] + 1
  out = np.zeros((x.shape[0], oh, ow, cm))
  for y in range(oh):
    for z in range(ow):
      patch = xp[
          :,
          y * stride[0] : y * stride[0] + ekh : dilation[0],
          z * stride[1] : z * stride[1] + ekw : dilation[1],
          :,
      ]
      for oc in range(cm):
        out[:, y, z, oc] = np.sum(
            patch[..., oc // multiplier] * w[0, :, :, oc], axis=(1, 2)
        )
  return out if b is None else out + np.asarray(b, np.float64)


def transpose_conv_nhwc(
    x: np.ndarray,
    w: np.ndarray,
    output_shape: Sequence[int],
    b: np.ndarray | None,
    *,
    stride: Sequence[int] = (1, 1),
    padding: int = VALID,
) -> np.ndarray:
  """TFLite TRANSPOSE_CONV: `w [O, KH, KW, I]`, `output_shape` NHWC."""
  x = np.asarray(x, np.float64)
  w = np.asarray(w, np.float64)
  o, kh, kw, _ = w.shape
  n, h, wd, _ = x.shape
  _, out_h, out_w, _ = output_shape

  def before(out: int, k: int, s: int) -> int:
    computed = -(-out // s) if padding == SAME else (out - k + s) // s
    return max((computed - 1) * s + k - out, 0) // 2

  top, left = before(out_h, kh, stride[0]), before(out_w, kw, stride[1])
  out = np.zeros((n, out_h, out_w, o))
  for y in range(h):
    for z in range(wd):
      for fy in range(kh):
        oy = y * stride[0] - top + fy
        if not 0 <= oy < out_h:
          continue
        for fx in range(kw):
          ox = z * stride[1] - left + fx
          if 0 <= ox < out_w:
            out[:, oy, ox, :] += x[:, y, z, :] @ w[:, fy, fx, :].T
  return out if b is None else out + np.asarray(b, np.float64)


def pool_nhwc(
    x: np.ndarray,
    kernel: Sequence[int],
    stride: Sequence[int],
    padding: int,
    mode: str,
) -> np.ndarray:
  """TFLite MAX_POOL_2D / AVERAGE_POOL_2D (padding excluded from averages)."""
  x = np.asarray(x, np.float64)
  n, h, w, c = x.shape
  if padding == SAME:
    top, _ = same_padding(h, kernel[0], stride[0])
    left, _ = same_padding(w, kernel[1], stride[1])
    oh, ow = -(-h // stride[0]), -(-w // stride[1])
  else:
    top = left = 0
    oh = (h - kernel[0]) // stride[0] + 1
    ow = (w - kernel[1]) // stride[1] + 1
  out = np.zeros((n, oh, ow, c))
  for y in range(oh):
    for z in range(ow):
      y0, z0 = y * stride[0] - top, z * stride[1] - left
      window = x[
          :,
          max(y0, 0) : min(y0 + kernel[0], h),
          max(z0, 0) : min(z0 + kernel[1], w),
          :,
      ]
      reduce_fn = np.max if mode == "max" else np.mean
      out[:, y, z, :] = reduce_fn(window, axis=(1, 2))
  return out


def resize_bilinear_nhwc(
    x: np.ndarray,
    size: Sequence[int],
    *,
    align_corners: bool = False,
    half_pixel_centers: bool = False,
) -> np.ndarray:
  """TFLite's reference RESIZE_BILINEAR."""
  x = np.asarray(x, np.float64)
  _, h, w, _ = x.shape

  def axis(in_size: int, out_size: int):
    if align_corners and out_size > 1:
      scale = (in_size - 1) / (out_size - 1)
    else:
      scale = in_size / out_size
    out = np.arange(out_size, dtype=np.float64)
    source = (out + 0.5) * scale - 0.5 if half_pixel_centers else out * scale
    lower = np.floor(source)
    weight = source - lower
    low = np.maximum(lower, 0).astype(int)
    if half_pixel_centers:
      high = np.minimum(np.ceil(source), in_size - 1).astype(int)
    else:
      high = np.minimum(lower + 1, in_size - 1).astype(int)
    return low, high, weight

  y0, y1, wy = axis(h, size[0])
  x0, x1, wx = axis(w, size[1])
  top = (
      x[:, y0][:, :, x0] * (1 - wx)[None, None, :, None]
      + x[:, y0][:, :, x1] * wx[None, None, :, None]
  )
  bottom = (
      x[:, y1][:, :, x0] * (1 - wx)[None, None, :, None]
      + x[:, y1][:, :, x1] * wx[None, None, :, None]
  )
  return top * (1 - wy)[None, :, None, None] + bottom * wy[None, :, None, None]


def resize_nearest_nhwc(
    x: np.ndarray,
    size: Sequence[int],
    *,
    align_corners: bool = False,
    half_pixel_centers: bool = False,
) -> np.ndarray:
  """TFLite's reference RESIZE_NEAREST_NEIGHBOR (float32 index arithmetic)."""
  _, h, w, _ = x.shape

  def axis(in_size: int, out_size: int) -> np.ndarray:
    if align_corners and out_size > 1:
      scale = np.float32(in_size - 1) / np.float32(out_size - 1)
    else:
      scale = np.float32(in_size) / np.float32(out_size)
    offset = np.float32(0.5 if half_pixel_centers else 0.0)
    indices = []
    for o in range(out_size):
      # A float32 is exact in float64, so are `source + 0.5` and its floor.
      source = float((np.float32(o) + offset) * scale)
      index = math.floor(source + 0.5 if align_corners else source)
      indices.append(max(min(index, in_size - 1), 0))
    return np.array(indices)

  return x[:, axis(h, size[0])][:, :, axis(w, size[1])]
