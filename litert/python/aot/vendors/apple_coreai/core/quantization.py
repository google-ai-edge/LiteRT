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

"""Quantization parameters of LiteRT IR tensors and their CoreAI lowering.

Two schemes are supported, both with `f = scale * (q - zero_point)`:

*   affine (`QuantParams`): one scale per tensor or one per slice along a
    quantized dimension (`ir.PerTensorQuantization`,
    `ir.PerChannelQuantization`);
*   block-wise (`BlockwiseParams`): one scale per block of `block_size`
    consecutive elements along the last dimension
    (`ir.BlockWiseQuantization`).

`dequantize` and `quantize` emit the conversions between a quantized storage
value and a floating value. They are the building blocks of the `DEQUANTIZE`
/ `QUANTIZE` emitters and of emitters that consume quantized parameters.
"""

from collections.abc import Sequence
import dataclasses

import numpy as np
import numpy.typing as npt

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
ElementType = ir.ElementType
Value = coreai_adapter.Value

# CoreAI's quantize/dequantize primitives take these storage types directly;
# other integer widths go through explicit arithmetic.
_PRIMITIVE_STORAGE = (np.dtype(np.int8), np.dtype(np.uint8))

SINGLE_AXIS_PER_TENSOR_WIDTHS = frozenset({64, 3072})
"""Last-dimension sizes at which a per-tensor `ca.dequantize` uses one axis.

A per-tensor `ca.dequantize` normally takes scalar parameters with
`axes = [0, ..., rank - 1]`. ANE rejects that multi-axis form on dynamic
activations whose last dimension is a head-norm (64) or MLP (3072) width, so
for these widths the scale and zero point are repeated along the last axis and
`axes = rank - 1`, which computes the same values. Other widths keep the
multi-axis form: the single-axis form is only verified on ANE for these.
"""


class UnsupportedQuantizationError(NotImplementedError):
  """The tensor uses a quantization scheme this compiler does not lower."""


def _frozen(array: np.ndarray) -> np.ndarray:
  array.setflags(write=False)
  return array


@dataclasses.dataclass(frozen=True, eq=False, init=False)
class QuantParams:
  """Affine (per-tensor or per-axis) quantization parameters of one tensor.

  Attributes:
    scales: One `float32` scale per quantized slice (one for per-tensor).
    zero_points: One `int64` zero point per scale.
    quantized_dimension: The axis the slices run along (per-axis only).
  """

  scales: np.ndarray
  zero_points: np.ndarray
  quantized_dimension: int

  def __init__(
      self,
      scales: npt.ArrayLike,
      zero_points: npt.ArrayLike,
      quantized_dimension: int = 0,
  ):
    scales_array = np.array(scales, dtype=np.float32).reshape(-1)
    zero_points_array = np.array(zero_points, dtype=np.int64).reshape(-1)
    if scales_array.size == 0:
      raise ValueError("Quantization needs at least one scale.")
    if zero_points_array.size != scales_array.size:
      raise ValueError(
          f"{scales_array.size} scales but {zero_points_array.size} zero"
          " points."
      )
    if quantized_dimension < 0:
      raise ValueError("quantized_dimension must be non-negative.")
    object.__setattr__(self, "scales", _frozen(scales_array))
    object.__setattr__(self, "zero_points", _frozen(zero_points_array))
    object.__setattr__(self, "quantized_dimension", int(quantized_dimension))

  @property
  def per_tensor(self) -> bool:
    """Whether a single scale applies to the whole tensor."""
    return self.scales.size == 1

  @property
  def has_zero_points(self) -> bool:
    """Whether any zero point is non-zero (asymmetric quantization)."""
    return bool(np.any(self.zero_points))

  def check_shape(self, shape: Sequence[int]) -> None:
    """Checks that the parameters fit a tensor of `shape`.

    Args:
      shape: Shape of the quantized tensor; negative dimensions are dynamic.

    Raises:
      ValueError: If per-axis parameters do not have one scale per slice along
        the quantized dimension.
    """
    if self.per_tensor:
      return
    axis = self.quantized_dimension
    if axis >= len(shape):
      raise ValueError(
          f"Quantized dimension {axis} is out of range for rank {len(shape)}."
      )
    size = int(shape[axis])
    if size >= 0 and size != self.scales.size:
      raise ValueError(
          f"{self.scales.size} scales for quantized dimension {axis} of size"
          f" {size}."
      )


@dataclasses.dataclass(frozen=True, eq=False, init=False)
class BlockwiseParams:
  """Block-wise quantization parameters of one tensor.

  Element `[..., j]` of the quantized tensor belongs to block
  `j // block_size` of its row, i.e. its scale and zero point are
  `scales[..., j // block_size]`.

  Attributes:
    scales: `float32` scales; their shape is the tensor's shape with the last
      dimension divided by `block_size`.
    zero_points: `int64` zero points of the same shape as `scales`.
    block_size: Number of consecutive elements of the last dimension that share
      one scale.
  """

  scales: np.ndarray
  zero_points: np.ndarray
  block_size: int

  def __init__(
      self,
      scales: npt.ArrayLike,
      zero_points: npt.ArrayLike | None,
      block_size: int,
  ):
    scales_array = np.array(scales, dtype=np.float32)
    if scales_array.ndim == 0 or scales_array.size == 0:
      raise ValueError(
          "Block-wise quantization needs a non-empty scales array."
      )
    if zero_points is None:
      zero_points_array = np.zeros(scales_array.shape, dtype=np.int64)
    else:
      zero_points_array = np.array(zero_points, dtype=np.int64)
    if zero_points_array.shape != scales_array.shape:
      raise ValueError(
          f"Block-wise zero points have shape {zero_points_array.shape} but the"
          f" scales have shape {scales_array.shape}."
      )
    if block_size <= 0:
      raise ValueError(f"block_size must be positive, got {block_size}.")
    object.__setattr__(self, "scales", _frozen(scales_array))
    object.__setattr__(self, "zero_points", _frozen(zero_points_array))
    object.__setattr__(self, "block_size", int(block_size))

  @property
  def has_zero_points(self) -> bool:
    """Whether any zero point is non-zero (asymmetric quantization)."""
    return bool(np.any(self.zero_points))

  def block_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
    """The shape of the parameters for a tensor of `shape`.

    Args:
      shape: Static shape of the quantized tensor.

    Returns:
      `shape` with its last dimension divided by `block_size`.

    Raises:
      ValueError: If the tensor is a scalar, its last dimension is not a
        multiple of `block_size`, or the parameter count does not match.
    """
    if not shape:
      raise ValueError("Block-wise quantization needs a tensor of rank >= 1.")
    if shape[-1] % self.block_size:
      raise ValueError(
          f"Last dimension {shape[-1]} is not a multiple of the block size"
          f" {self.block_size}."
      )
    blocks = (*shape[:-1], shape[-1] // self.block_size)
    if int(np.prod(blocks)) != self.scales.size:
      raise ValueError(
          f"A tensor of shape {shape} has {int(np.prod(blocks))} blocks of"
          f" {self.block_size} but {self.scales.size} scales are given."
      )
    return blocks

  def shaped(self, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(scales, zero_points)` reshaped to `block_shape(shape)`."""
    blocks = self.block_shape(shape)
    return self.scales.reshape(blocks), self.zero_points.reshape(blocks)


Params = QuantParams | BlockwiseParams
"""Quantization parameters of one tensor."""


def params_from(quantization: ir.Quantization) -> Params | None:
  """Converts IR quantization parameters; `None` for unquantized tensors.

  Args:
    quantization: The value of `ir.Tensor.quantization`.

  Returns:
    A `QuantParams` or `BlockwiseParams` instance, or `None` if `quantization`
    is `None`.

  Raises:
    UnsupportedQuantizationError: If the block-wise scales or zero points are
      not constant tensors.
    TypeError: For values that are not IR quantization parameters.
  """
  if quantization is None:
    return None
  if isinstance(quantization, ir.PerTensorQuantization):
    return QuantParams([quantization.scale], [quantization.zero_point])
  if isinstance(quantization, ir.PerChannelQuantization):
    zero_points = np.asarray(quantization.zero_points)
    if zero_points.size == 0:
      zero_points = np.zeros(np.asarray(quantization.scales).size, np.int64)
    return QuantParams(
        quantization.scales, zero_points, quantization.quantized_dimension
    )
  if isinstance(quantization, ir.BlockWiseQuantization):
    return BlockwiseParams(
        _block_parameter(quantization.scales, "scales"),
        None
        if quantization.zero_points is None
        else _block_parameter(quantization.zero_points, "zero points"),
        quantization.block_size,
    )
  raise TypeError(
      f"Not an IR quantization: {type(quantization).__name__} {quantization!r}"
  )


def params_of(tensor: ir.Tensor) -> Params | None:
  """Returns the quantization parameters of `tensor`, or `None`.

  Args:
    tensor: The IR tensor to inspect.

  Returns:
    The tensor's `QuantParams` or `BlockwiseParams`, or `None` if unquantized.

  Raises:
    UnsupportedQuantizationError: If the block-wise scales or zero points are
      not constant tensors.
    ValueError: If per-axis parameters do not fit the tensor's shape.
  """
  try:
    params = params_from(tensor.quantization)
  except UnsupportedQuantizationError as error:
    raise UnsupportedQuantizationError(
        f"Tensor {dtypes.describe_tensor(tensor)}: {error}"
    ) from error
  if isinstance(params, QuantParams) and tensor.shape is not None:
    try:
      params.check_shape(tuple(tensor.shape))
    except ValueError as error:
      raise ValueError(
          f"Tensor {dtypes.describe_tensor(tensor)}: {error}"
      ) from error
  return params


def is_quantized(tensor: ir.Tensor) -> bool:
  """Whether `tensor` carries quantization parameters."""
  return tensor.quantization is not None


def _block_parameter(tensor: ir.Tensor, what: str) -> np.ndarray:
  if not tensor.is_constant:
    raise UnsupportedQuantizationError(
        f"Block-wise {what} must be a constant tensor."
    )
  return dtypes.constant_array(tensor)


def broadcast_param(
    param: np.ndarray, rank: int, axis: int, *, full_rank: bool = False
) -> np.ndarray:
  """Shapes a per-slice parameter so it broadcasts against a rank-`rank` value.

  Args:
    param: One entry per slice, or a single entry for per-tensor parameters.
    rank: Rank of the value the parameter applies to.
    axis: The quantized dimension.
    full_rank: Return a rank-`rank` array even for per-tensor parameters
      (otherwise those become scalars).

  Returns:
    `param` reshaped to broadcast along `axis` (a scalar for per-tensor
    parameters unless `full_rank`).

  Raises:
    ValueError: If `axis` is out of range for per-axis parameters.
  """
  param = np.asarray(param).reshape(-1)
  if param.size == 1:
    return param.reshape([1] * rank if full_rank else ())
  if not 0 <= axis < rank:
    raise ValueError(
        f"Quantized dimension {axis} is out of range for rank {rank}."
    )
  shape = [1] * rank
  shape[axis] = param.size
  return param.reshape(shape)


def _expanded(
    params: Params, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
  """Scales and zero points broadcastable against a tensor of `shape`."""
  if isinstance(params, BlockwiseParams):
    scales, zero_points = params.shaped(shape)
    return (
        np.repeat(scales, params.block_size, axis=-1),
        np.repeat(zero_points, params.block_size, axis=-1),
    )
  rank = len(shape)
  axis = params.quantized_dimension
  params.check_shape(shape)
  return (
      broadcast_param(params.scales, rank, axis),
      broadcast_param(params.zero_points, rank, axis),
  )


def dequantize_array(
    array: np.ndarray, params: Params, target: npt.DTypeLike
) -> np.ndarray:
  """Dequantizes a host array: `(array - zero_point) * scale`.

  The arithmetic runs in at least float32 so that wide storage values and
  small scales do not overflow or flush to zero in a float16 `target`.

  Args:
    array: Quantized integer host array.
    params: Quantization parameters of `array`.
    target: Floating-point NumPy dtype of the returned array.

  Returns:
    The dequantized host array in dtype `target`.
  """
  target = _floating_dtype(target)
  compute = np.promote_types(target, np.float32)
  scales, zero_points = _expanded(params, tuple(array.shape))
  return (
      (array.astype(compute) - zero_points.astype(compute))
      * scales.astype(compute)
  ).astype(target)


def round_half_away_from_zero(array: npt.ArrayLike) -> np.ndarray:
  """Rounds to the nearest integer, ties away from zero (C's `round`)."""
  values = np.asarray(array, dtype=np.float64)
  return np.sign(values) * np.floor(np.abs(values) + 0.5)


def quantize_array(
    array: np.ndarray, params: Params, element_type: ElementType | int
) -> np.ndarray:
  """Quantizes a host array like TFLite's reference `AffineQuantize`.

  The scaled value is computed in float32 and rounded half away from zero
  (`std::round`), then offset by the zero point and saturated.

  Args:
    array: Floating values.
    params: The target quantization.
    element_type: The integer storage type.

  Returns:
    The quantized values in the storage dtype of `element_type`.
  """
  scales, zero_points = _expanded(params, tuple(array.shape))
  scaled = np.asarray(array, dtype=np.float32) / scales.astype(np.float32)
  values = round_half_away_from_zero(scaled) + zero_points
  low, high = _storage_limits(element_type)
  return np.clip(values, low, high).astype(dtypes.numpy_dtype(element_type))


def dequantize(
    value: Value,
    element_type: ElementType | int,
    params: Params | None,
    target: npt.DTypeLike,
    *,
    blockwise_shift_scale: bool = False,
    affine_arithmetic: bool = False,
) -> Value:
  """Converts a stored value to a floating value.

  Args:
    value: The value in the storage representation of `element_type` (already
      floating values are merely cast).
    element_type: The element type the value is stored in.
    params: The quantization of the stored value, or `None` (integers are then
      cast).
    target: The floating dtype of the result. Byte-wide and sub-byte storage is
      dequantized in `target`; wider affine storage (INT16, INT32) is
      dequantized in float32 and then cast to `target`.
    blockwise_shift_scale: Lower byte-wide affine storage through
      `blockwise_shift_scale` instead of the `dequantize` primitive, which lets
      CoreAI fuse the conversion into consumers. Sub-byte storage and block-wise
      parameters always use `blockwise_shift_scale`; wider affine storage
      ignores the flag.
    affine_arithmetic: Lower byte-wide affine storage through explicit
      `(cast(value) - zero_point) * scale` arithmetic instead of the
      `dequantize` primitive.

  Returns:
    A value of dtype `target` with `value`'s shape.

  Raises:
    ValueError: If `target` is not floating or the parameters do not fit the
      value's shape.
  """
  target = _floating_dtype(target)
  target_dtype = dtypes.facade_dtype_from_numpy(target)
  current = coreai_adapter.dtype_of(value)
  if dtypes.is_floating_dtype(current):
    return value if current == target_dtype else ca.cast(value, target_dtype)
  if params is None:
    return ca.cast(value, target_dtype)
  storage = dtypes.numpy_dtype(element_type)
  shape = coreai_adapter.shape_of(value)
  rank = len(shape)
  if isinstance(params, BlockwiseParams):
    scales, zero_points = params.shaped(shape)
    return _blockwise_shift_scale(
        value, scales.astype(target), zero_points.astype(storage), element_type
    )
  axis = params.quantized_dimension
  params.check_shape(shape)
  scales = params.scales.astype(target)
  if dtypes.is_sub_byte(element_type) or (
      blockwise_shift_scale and storage in _PRIMITIVE_STORAGE
  ):
    return _blockwise_shift_scale(
        value,
        broadcast_param(scales, rank, axis, full_rank=True),
        broadcast_param(
            params.zero_points.astype(storage), rank, axis, full_rank=True
        ),
        element_type,
    )
  if storage in _PRIMITIVE_STORAGE and not affine_arithmetic:
    scale, zero_point, offset, axes = _primitive_operands(
        params, storage, target, shape
    )
    return ca.dequantize(value, scale, zero_point, offset, axes)
  # Wider storage (INT16, INT32 biases) holds values beyond float16's range
  # and comes with scales below its normal range: compute in float32.
  # Byte-wide storage (INT8, UINT8) with normal scales fits directly in target.
  use_target = storage in _PRIMITIVE_STORAGE and bool(
      np.all(np.abs(params.scales) >= 1e-4)
  )
  compute_dtype = target_dtype if use_target else ca.float32
  compute_np = target if use_target else np.dtype(np.float32)
  value = ca.cast(value, compute_dtype)
  if params.has_zero_points:
    value = ca.broadcasting_sub(
        value,
        coreai_adapter.constant(
            broadcast_param(params.zero_points.astype(compute_np), rank, axis)
        ),
    )
  value = ca.broadcasting_mul(
      value,
      coreai_adapter.constant(
          broadcast_param(params.scales.astype(compute_np), rank, axis)
      ),
  )
  return (
      value if compute_dtype == target_dtype else ca.cast(value, target_dtype)
  )


def quantize(
    value: Value, element_type: ElementType | int, params: Params | None
) -> Value:
  """Converts a floating `value` to the storage representation.

  Floating element types are cast to; quantized integer types are quantized
  like TFLite's reference `AffineQuantize`: divided by the scale, rounded half
  away from zero (`std::round`), offset by the zero point and saturated.
  Unquantized integer types are cast to. A value that already has the storage
  type is returned unchanged (it is taken to be quantized already).

  The arithmetic runs in the dtype of `value`, or in float32 for storage
  wider than a byte (INT16, INT32), whose range and typical scales float16
  cannot represent. The `quantize` primitive is not used: it rounds ties to
  even.

  Args:
    value: A floating-point value, or one already in the storage type.
    element_type: The storage element type.
    params: The target quantization, or `None`.

  Returns:
    The value in the storage dtype of `element_type`.

  Raises:
    ValueError: If a quantized result is requested from a non-floating value.
  """
  current = coreai_adapter.dtype_of(value)
  storage_dtype = dtypes.facade_dtype(element_type)
  if current == storage_dtype:
    return value
  if params is None or dtypes.is_floating(element_type):
    return ca.cast(value, storage_dtype)
  if not dtypes.is_floating_dtype(current):
    raise ValueError(f"quantize expects a floating value, got {current}.")
  compute = dtypes.numpy_dtype_of(current)
  if dtypes.numpy_dtype(element_type).itemsize > 1 and compute.itemsize < 4:
    compute = np.dtype(np.float32)
    value = ca.cast(value, ca.float32)
  shape = coreai_adapter.shape_of(value)
  scales, zero_points = _expanded(params, shape)
  value = ca.broadcasting_divide(
      value, coreai_adapter.constant(scales.astype(compute))
  )
  value = _round_half_away_from_zero(value, compute)
  if np.any(zero_points):
    value = ca.broadcasting_add(
        value, coreai_adapter.constant(zero_points.astype(compute))
    )
  low, high = _storage_limits(element_type)
  value = ca.broadcasting_maximum(
      value, coreai_adapter.constant(compute.type(low))
  )
  value = ca.broadcasting_minimum(
      value, coreai_adapter.constant(compute.type(high))
  )
  return ca.cast(value, storage_dtype)


def _round_half_away_from_zero(value: Value, compute: np.dtype) -> Value:
  """Rounds a floating value to integers, ties away from zero.

  `ca.round_` rounds ties to even; where `|value| - |round(value)| == 0.5`,
  the tie went towards zero and is pushed one step further
  (`round + 2 * (value - round)`).

  Args:
    value: The floating value.
    compute: Its NumPy dtype.

  Returns:
    The rounded floating value in dtype `compute`.
  """
  rounded = ca.round_(value)
  remainder = ca.broadcasting_sub(value, rounded)
  mag_diff = ca.broadcasting_sub(ca.abs_(value), ca.abs_(rounded))
  tie_towards_zero = ca.broadcasting_equal(
      mag_diff, coreai_adapter.constant(compute.type(0.5))
  )
  correction = ca.broadcasting_where(
      tie_towards_zero,
      ca.broadcasting_mul(
          remainder, coreai_adapter.constant(compute.type(2.0))
      ),
      coreai_adapter.constant(compute.type(0.0)),
  )
  return ca.broadcasting_add(rounded, correction)


def _blockwise_shift_scale(
    value: Value,
    scales: np.ndarray,
    zero_points: np.ndarray,
    element_type: ElementType | int,
) -> Value:
  """Emits `blockwise_shift_scale` with full-rank parameter constants."""
  # The zero points must have the value's dtype, which differs from
  # `element_type` for large `INT2` constants (see `dtypes.value_storage_type`).
  zero_point_type = dtypes.value_storage_type(
      element_type, coreai_adapter.dtype_of(value)
  )
  return ca.blockwise_shift_scale(
      value,
      coreai_adapter.constant(scales),
      dtypes.make_array_constant(zero_points, zero_point_type),
      coreai_adapter.constant(np.zeros_like(scales)),
  )


def _primitive_operands(
    params: QuantParams,
    storage: np.dtype,
    compute: np.dtype,
    shape: tuple[int, ...],
) -> tuple[Value, Value, Value, Value]:
  """Builds the scale/offset1/offset2/axis operands of `ca.dequantize`.

  Args:
    params: Affine parameters; checked against `shape` by the caller.
    storage: NumPy dtype of the stored value (int8 or uint8).
    compute: NumPy dtype of the result.
    shape: Shape of the stored value.

  Returns:
    A `(scale, zero_point, offset, axes)` tuple of constant `Value`s.
  """
  rank = len(shape)
  if params.per_tensor:
    if rank >= 1 and shape[-1] in SINGLE_AXIS_PER_TENSOR_WIDTHS:
      scale = np.repeat(params.scales.astype(compute), shape[-1])
      zero_point = np.repeat(params.zero_points.astype(storage), shape[-1])
      axes = np.array(rank - 1, dtype=np.int32)
    else:
      scale = params.scales.astype(compute).reshape(())
      zero_point = params.zero_points.astype(storage).reshape(())
      axes = np.arange(rank, dtype=np.int32)
  else:
    scale = params.scales.astype(compute)
    zero_point = params.zero_points.astype(storage)
    axes = np.array(params.quantized_dimension, dtype=np.int32)
  return (
      coreai_adapter.constant(scale),
      coreai_adapter.constant(zero_point),
      coreai_adapter.constant(np.zeros(scale.shape, dtype=compute)),
      coreai_adapter.constant(axes),
  )


def _storage_limits(element_type: ElementType | int) -> tuple[int, int]:
  bits = dtypes.packed_bits(element_type)
  if bits is not None:
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
  storage = dtypes.numpy_dtype(element_type)
  if storage.kind not in ("i", "u"):
    raise ValueError(
        f"{dtypes.element_type_name(element_type)} is not an integer type."
    )
  info = np.iinfo(storage)
  return int(info.min), int(info.max)


def _floating_dtype(dtype: npt.DTypeLike) -> np.dtype:
  dtype = np.dtype(dtype)
  if dtype.kind != "f":
    raise ValueError(f"Expected a floating dtype, got {dtype}.")
  return dtype
