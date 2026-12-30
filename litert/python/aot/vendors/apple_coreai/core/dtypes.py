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

"""Explicit dtype tables between LiteRT IR, NumPy and the CoreAI facade.

Element types are `litert_model.ElementType` members. Sub-byte types (`INT4`,
`INT2`) are held unpacked as `int8` NumPy arrays on the host and baked as
`si4` / `si2` constants from their bit-packed bytes; see `unpack_sub_byte`,
`pack_sub_byte` and `make_constant`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import types

import numpy as np
import numpy.typing as npt

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
ElementType = ir.ElementType

_SUB_BYTE_WIDTHS = (2, 4)

INT2_TO_INT4_MIN_ELEMENTS = 1024
"""`INT2` constants with at least this many elements are emitted as `si4`.

Apple's ANE compiler fails with an internal MATRIX_MULT connectivity error
when `blockwise_shift_scale` unpacks large `si2` weight matrices. The `INT2`
range `[-2, 1]` fits `si4` exactly, so storing such constants as `si4` is
lossless and compiles on ANE. Small `INT2` constants stay `si2`. See
`constant_storage_type`.
"""


class UnsupportedDTypeError(ValueError):
  """An element type or NumPy dtype has no CoreAI counterpart here."""


@dataclasses.dataclass(frozen=True)
class _Entry:
  numpy: np.dtype
  facade: coreai_adapter.DType
  packed_bits: int | None = None


_ENTRIES: Mapping[ElementType, _Entry] = types.MappingProxyType({
    ElementType.FLOAT32: _Entry(np.dtype(np.float32), ca.float32),
    ElementType.FLOAT16: _Entry(np.dtype(np.float16), ca.float16),
    ElementType.INT64: _Entry(np.dtype(np.int64), ca.int64),
    ElementType.INT32: _Entry(np.dtype(np.int32), ca.int32),
    ElementType.INT16: _Entry(np.dtype(np.int16), ca.int16),
    ElementType.INT8: _Entry(np.dtype(np.int8), ca.int8),
    ElementType.UINT8: _Entry(np.dtype(np.uint8), ca.uint8),
    ElementType.UINT16: _Entry(np.dtype(np.uint16), ca.uint16),
    ElementType.UINT32: _Entry(np.dtype(np.uint32), ca.uint32),
    ElementType.UINT64: _Entry(np.dtype(np.uint64), ca.uint64),
    ElementType.BOOL: _Entry(np.dtype(np.bool_), ca.bool_),
    ElementType.INT4: _Entry(np.dtype(np.int8), ca.int4, 4),
    ElementType.INT2: _Entry(np.dtype(np.int8), ca.int2, 2),
})

# Byte-sized element types by their NumPy storage. Sub-byte types share `int8`
# storage with INT8 and are therefore not reachable from a NumPy dtype.
_NUMPY_TO_ELEMENT_TYPE: Mapping[np.dtype, ElementType] = (
    types.MappingProxyType({
        entry.numpy: element_type
        for element_type, entry in _ENTRIES.items()
        if entry.packed_bits is None
    })
)

# Keyed by the facade dtype's canonical name (`f32`, `si8`, `i1`, ...).
_FACADE_NAME_TO_ELEMENT_TYPE: Mapping[str, ElementType] = (
    types.MappingProxyType({
        str(entry.facade): element_type
        for element_type, entry in _ENTRIES.items()
    })
)


def element_type_name(element_type: ElementType | int) -> str:
  """Returns the name of an element type, e.g. `"FLOAT32"`."""
  try:
    return ElementType(element_type).name
  except ValueError:
    return str(int(element_type))


def _entry(element_type: ElementType | int) -> _Entry:
  try:
    entry = _ENTRIES.get(ElementType(element_type))
  except ValueError:
    entry = None
  if entry is None:
    raise UnsupportedDTypeError(
        f"Unsupported element type {element_type_name(element_type)}."
    )
  return entry


def is_supported(element_type: ElementType | int) -> bool:
  """Whether the compiler can represent tensors of `element_type`."""
  try:
    return ElementType(element_type) in _ENTRIES
  except ValueError:
    return False


def numpy_dtype(element_type: ElementType | int) -> np.dtype:
  """Host storage dtype of an element type (`int8` for sub-byte types)."""
  return _entry(element_type).numpy


def facade_dtype(element_type: ElementType | int) -> coreai_adapter.DType:
  """CoreAI element type of a LiteRT element type."""
  return _entry(element_type).facade


def facade_dtype_from_numpy(dtype: npt.DTypeLike) -> coreai_adapter.DType:
  """CoreAI element type for a NumPy dtype (sub-byte types are not NumPy)."""
  return facade_dtype(element_type_from_numpy(dtype))


def element_type_from_numpy(dtype: npt.DTypeLike) -> ElementType:
  """The byte-sized element type that stores NumPy `dtype`.

  Args:
    dtype: A NumPy dtype (or anything `np.dtype` accepts).

  Returns:
    The element type, e.g. `FLOAT16` for `np.float16`.

  Raises:
    UnsupportedDTypeError: If no supported byte-sized element type has that
      storage (sub-byte types are never returned: `np.int8` maps to `INT8`).
  """
  element_type = _NUMPY_TO_ELEMENT_TYPE.get(np.dtype(dtype))
  if element_type is None:
    raise UnsupportedDTypeError(f"Unsupported NumPy dtype {np.dtype(dtype)}.")
  return element_type


def element_type_of(dtype: coreai_adapter.DType) -> ElementType:
  """The LiteRT element type of a CoreAI element type."""
  element_type = _FACADE_NAME_TO_ELEMENT_TYPE.get(str(dtype))
  if element_type is None:
    raise UnsupportedDTypeError(f"Unsupported CoreAI dtype {dtype}.")
  return element_type


def numpy_dtype_of(dtype: coreai_adapter.DType) -> np.dtype:
  """Host storage dtype for a CoreAI element type."""
  return numpy_dtype(element_type_of(dtype))


def is_floating(element_type: ElementType | int) -> bool:
  """Whether an element type is a floating-point type."""
  return _entry(element_type).numpy.kind == "f"


def is_integer(element_type: ElementType | int) -> bool:
  """Whether an element type is a (signed or unsigned) integer type."""
  return _entry(element_type).numpy.kind in ("i", "u")


def is_floating_dtype(dtype: coreai_adapter.DType) -> bool:
  """Whether a CoreAI element type is a floating-point type."""
  return numpy_dtype_of(dtype).kind == "f"


def is_sub_byte(element_type: ElementType | int) -> bool:
  """Whether an element type packs several elements per byte."""
  return _entry(element_type).packed_bits is not None


def packed_bits(element_type: ElementType | int) -> int | None:
  """Bit width of a sub-byte element type, or `None` for byte types."""
  return _entry(element_type).packed_bits


def all_finite_in_float16(arr: np.ndarray) -> bool:
  """Whether every value of `arr` is finite after a cast to float16."""
  with np.errstate(over="ignore"):
    return bool(np.all(np.isfinite(arr.astype(np.float16, copy=False))))


def _packed_size(bits: int, count: int) -> int:
  if bits not in _SUB_BYTE_WIDTHS:
    raise ValueError(f"Not a supported sub-byte width: {bits}")
  per_byte = 8 // bits
  return -(-count // per_byte)


def unpack_sub_byte(
    data: bytes | memoryview[int] | np.ndarray, bits: int, count: int
) -> np.ndarray:
  """Unpacks `count` signed `bits`-wide integers into an `int8` array.

  Elements are packed least-significant first, matching TFLite's layout for
  `INT4` and `INT2` buffers.

  Args:
    data: The packed bytes.
    bits: Element width in bits; must be 2 or 4.
    count: Number of elements to unpack.

  Returns:
    An `int8` array of `count` sign-extended elements.

  Raises:
    ValueError: If `bits` is not a sub-byte width or `data` is too short.
  """
  needed = _packed_size(bits, count)
  packed = np.frombuffer(bytes(data), dtype=np.uint8)
  if packed.size < needed:
    raise ValueError(
        f"Need {needed} bytes for {count} {bits}-bit elements, got"
        f" {packed.size}."
    )
  per_byte = 8 // bits
  packed = packed[:needed].astype(np.int16)
  mask = (1 << bits) - 1
  sign_bit = 1 << (bits - 1)
  unpacked = np.empty(needed * per_byte, dtype=np.int8)
  for offset in range(per_byte):
    fields = (packed >> (offset * bits)) & mask
    fields = np.where(fields >= sign_bit, fields - (1 << bits), fields)
    unpacked[offset::per_byte] = fields.astype(np.int8)
  return unpacked[:count]


def pack_sub_byte(values: np.ndarray, bits: int) -> np.ndarray:
  """Packs signed `bits`-wide integers least-significant first into bytes.

  The inverse of `unpack_sub_byte`; the layout is shared by TFLite buffers and
  CoreAI constants. The last byte is zero-padded when the element count is not
  a multiple of the elements per byte.

  Args:
    values: Integer array whose values lie in the `bits`-wide signed range.
    bits: Element width in bits; must be 2 or 4.

  Returns:
    A `uint8` array of `ceil(values.size / (8 // bits))` bytes.

  Raises:
    ValueError: If `bits` is not a sub-byte width or a value is out of range.
  """
  flat = np.asarray(values).reshape(-1)
  needed = _packed_size(bits, flat.size)
  limit = 1 << (bits - 1)
  if flat.size and (flat.min() < -limit or flat.max() >= limit):
    raise ValueError(f"{bits}-bit values must lie in [{-limit}, {limit - 1}].")
  per_byte = 8 // bits
  fields = np.zeros(needed * per_byte, dtype=np.uint8)
  fields[: flat.size] = flat.astype(np.int16) & ((1 << bits) - 1)
  packed = np.zeros(needed, dtype=np.uint8)
  for offset in range(per_byte):
    packed |= fields[offset::per_byte] << (offset * bits)
  return packed


def parse_constant_buffer(
    data: bytes | memoryview[int] | np.ndarray,
    element_type: ElementType | int,
    shape: Sequence[int],
) -> np.ndarray:
  """Decodes raw tensor bytes into a host array of the tensor's shape.

  Args:
    data: The raw buffer contents.
    element_type: The tensor's element type.
    shape: The tensor's static shape; `()` for scalars.

  Returns:
    A writable array that owns its data; sub-byte types are unpacked into
    `int8`.

  Raises:
    ValueError: If the buffer is shorter than the tensor requires or the shape
      is dynamic.
    UnsupportedDTypeError: If the element type is not supported.
  """
  entry = _entry(element_type)
  shape = tuple(int(dim) for dim in shape)
  if any(dim < 0 for dim in shape):
    raise ValueError(f"Constant tensors must have static shapes, got {shape}.")
  count = math.prod(shape)
  if entry.packed_bits is not None:
    array = unpack_sub_byte(data, entry.packed_bits, count)
  else:
    raw = np.frombuffer(data, dtype=np.uint8).reshape(-1)
    needed = count * entry.numpy.itemsize
    if raw.size < needed:
      raise ValueError(
          f"Buffer holds {raw.size} bytes but a"
          f" {element_type_name(element_type)} tensor of shape {shape} needs"
          f" {needed}."
      )
    array = raw[:needed].view(entry.numpy)
  return np.array(array.reshape(shape), copy=True)


def constant_array(tensor: ir.Tensor) -> np.ndarray:
  """Returns the contents of a constant tensor as a host array.

  Args:
    tensor: A constant tensor (`tensor.is_constant`).

  Returns:
    A writable copy in the tensor's storage dtype (see `numpy_dtype`) and
    shape; sub-byte types are unpacked into `int8`.

  Raises:
    ValueError: If the tensor is not constant or its data does not match its
      type and shape.
    UnsupportedDTypeError: If the element type is not supported.
  """
  if not tensor.is_constant:
    raise ValueError(f"Tensor {describe_tensor(tensor)} is not a constant.")
  shape = tensor.shape
  if shape is None:
    raise ValueError(f"Constant {describe_tensor(tensor)} is unranked.")
  data = tensor.weights_bytes
  if data is None:
    if 0 in shape:
      data = b""
    else:
      raise ValueError(f"Tensor {describe_tensor(tensor)} is not a constant.")
  try:
    return parse_constant_buffer(data, tensor.element_type, shape)
  except ValueError as error:
    raise type(error)(
        f"Constant {describe_tensor(tensor)}: {error}"
    ) from error


def constant_storage_type(
    element_type: ElementType | int, size: int
) -> ElementType | int:
  """The element type a constant of `element_type` is emitted in.

  This is `element_type` itself, except for `INT2` constants of at least
  `INT2_TO_INT4_MIN_ELEMENTS` elements, which are emitted as `INT4`.

  Args:
    element_type: The constant tensor's element type.
    size: Number of elements of the constant.

  Returns:
    The storage element type to emit (`INT4` for large `INT2` constants, or
    `element_type` otherwise).
  """
  if element_type == ElementType.INT2 and size >= INT2_TO_INT4_MIN_ELEMENTS:
    return ElementType.INT4
  return element_type


def value_storage_type(
    element_type: ElementType | int, dtype: coreai_adapter.DType
) -> ElementType | int:
  """The element type a value of a tensor of `element_type` is stored in.

  Differs from `element_type` only for an `INT2` constant that
  `constant_storage_type` emitted as `si4`. Code that builds constants to
  combine with such a value (e.g. `blockwise_shift_scale` zero points) uses
  this type so that the dtypes match.

  Args:
    element_type: The IR tensor's element type.
    dtype: The CoreAI dtype of the tensor's value.

  Returns:
    `INT4` for an `INT2` tensor held in an `si4` value, else `element_type`.
  """
  if element_type == ElementType.INT2 and dtype == ca.int4:
    return ElementType.INT4
  return element_type


def make_array_constant(
    array: np.ndarray, element_type: ElementType | int
) -> coreai_adapter.Value:
  """Emits `array` as a constant of the CoreAI type matching `element_type`.

  Args:
    array: Host array in the storage dtype of `element_type` (see
      `numpy_dtype`); sub-byte types take unpacked `int8` values.
    element_type: The constant's element type.

  Returns:
    The constant's result value.

  Raises:
    ValueError: If the array has the wrong dtype or sub-byte values are out
      of range.
  """
  entry = _entry(element_type)
  array = np.asarray(array)
  if array.dtype != entry.numpy:
    raise ValueError(
        f"Expected a {entry.numpy} array for"
        f" {element_type_name(element_type)}, got {array.dtype}."
    )
  if entry.packed_bits is not None:
    try:
      packed = pack_sub_byte(array, entry.packed_bits)
    except ValueError as error:
      raise ValueError(f"{element_type_name(element_type)}: {error}") from error
    return coreai_adapter.packed_constant(packed, array.shape, entry.facade)
  return coreai_adapter.constant(array)


def make_constant(tensor: ir.Tensor) -> coreai_adapter.Value:
  """Emits a constant tensor of the IR as a CoreAI constant.

  Args:
    tensor: A constant tensor (`tensor.is_constant`).

  Returns:
    The constant's result value, with the tensor's shape and CoreAI element
    type.

  Raises:
    ValueError: If the tensor is not a valid constant.
    UnsupportedDTypeError: If the element type is not supported.
  """
  return make_array_constant(constant_array(tensor), tensor.element_type)


def describe_tensor(tensor: ir.Tensor) -> str:
  """A short description of `tensor` for diagnostics: `index ('name')`."""
  name = tensor.name
  return f"{tensor.index} ({name!r})" if name else str(tensor.index)
