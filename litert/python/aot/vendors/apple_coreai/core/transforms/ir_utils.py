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

"""LiteRT IR editing helpers shared by the transform passes.

Everything here works on `litert_model` handles. Conventions:

*   New operators are inserted right after the producer of their first input
    (or at the start of the subgraph for constants and subgraph inputs), so
    they always precede the consumers that are rewired to their results.
*   Constants are never edited in place when they may be shared; passes
    create a fresh constant and drop the old one once it is dead
    (`remove_if_dead`).
"""

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.litert_model import litert_model as ir

ElementType = ir.ElementType
OpCode = ir.OpCode

FLOAT_TYPES = frozenset({
    ElementType.FLOAT16,
    ElementType.FLOAT32,
    ElementType.FLOAT64,
    ElementType.BFLOAT16,
})
"""Floating element types."""

_SCALAR_FLOAT_TYPES = frozenset({
    ElementType.FLOAT16,
    ElementType.FLOAT32,
})

INTEGER_TYPES = frozenset({
    ElementType.INT2,
    ElementType.INT4,
    ElementType.INT8,
    ElementType.INT16,
    ElementType.INT32,
    ElementType.INT64,
    ElementType.UINT4,
    ElementType.UINT8,
    ElementType.UINT16,
    ElementType.UINT32,
    ElementType.UINT64,
})
"""Integer element types (the storage types of quantized tensors)."""

CONVERSION_OPS = frozenset({OpCode.DEQUANTIZE, OpCode.CAST})
"""Unary, shape-preserving operators a constant may flow through and still be
treated as a (compressed or re-typed) constant by the passes."""

_REMOVABLE_OPS = CONVERSION_OPS | {
    OpCode.QUANTIZE,
    OpCode.TRANSPOSE,
    OpCode.RESHAPE,
}

_KEEP = object()


def is_float(tensor: ir.Tensor) -> bool:
  """Whether `tensor` has a floating element type."""
  return tensor.element_type in FLOAT_TYPES


def is_quantized(tensor: ir.Tensor) -> bool:
  """Whether `tensor` stores quantized integers (has parameters, int type)."""
  return (
      tensor.element_type in INTEGER_TYPES and tensor.quantization is not None
  )


def rank(tensor: ir.Tensor) -> int | None:
  """The rank of `tensor`, or `None` when it is unranked."""
  dims = tensor.shape
  return None if dims is None else len(dims)


def shape(tensor: ir.Tensor) -> tuple[int, ...]:
  """Returns the shape of a ranked tensor, or raises `ValueError`."""
  result = tensor.shape
  if result is None:
    raise ValueError(f"Tensor {tensor.name!r} is unranked.")
  return result


def insertion_index(tensor: ir.Tensor) -> int:
  """Position right after the producer of `tensor` (0 without producer)."""
  producer = tensor.defining_op
  return 0 if producer is None else producer.index + 1


def derived_name(tensor: ir.Tensor, suffix: str) -> str:
  """A name for a tensor derived from `tensor`: `<name>/<suffix>`."""
  name = tensor.name
  return f"{name}/{suffix}" if name else suffix


def add_tensor_like(
    tensor: ir.Tensor,
    *,
    suffix: str,
    shape: Sequence[int] | None = None,  # pylint: disable=redefined-outer-name
    element_type: ElementType | None = None,
    quantization: Any = _KEEP,
) -> ir.Tensor:
  """Adds a non-constant tensor modeled on `tensor`.

  Args:
    tensor: The model tensor (any subgraph tensor).
    suffix: Name suffix (see `derived_name`).
    shape: The new shape; defaults to `tensor.shape`.
    element_type: The new element type; defaults to `tensor.element_type`.
    quantization: The new quantization; defaults to `tensor.quantization` (pass
      `None` for an unquantized tensor).

  Returns:
    The new tensor, in `tensor`'s subgraph.
  """
  if quantization is _KEEP:
    quantization = tensor.quantization
  if shape is None:
    shape = tensor.shape
    if shape is None:
      raise ValueError(f"Tensor {tensor.name!r} is unranked.")
  return tensor.subgraph.add_tensor(
      shape=tuple(shape),
      element_type=(
          tensor.element_type if element_type is None else element_type
      ),
      name=derived_name(tensor, suffix),
      quantization=quantization,
  )


def constant_array(tensor: ir.Tensor) -> np.ndarray:
  """A writable host copy of a constant (sub-byte types unpacked to int8)."""
  return dtypes.constant_array(tensor)


def is_scalar_float_close(tensor: ir.Tensor, expected: float) -> bool:
  """Whether `tensor` is a 1-element f16/f32 constant close to `expected`."""
  if (
      not tensor.is_constant
      or is_quantized(tensor)
      or tensor.shape is None
      or any(dim != 1 for dim in tensor.shape)
      or tensor.element_type not in _SCALAR_FLOAT_TYPES
  ):
    return False
  val = float(constant_array(tensor).item())
  if not math.isfinite(val):
    return False
  if tensor.element_type == ElementType.FLOAT16:
    with np.errstate(over="ignore"):
      expected_f16 = float(np.float16(expected))
    if not math.isfinite(expected_f16) or (
        expected != 0.0 and expected_f16 == 0.0
    ):
      return False
    return val == expected_f16
  return math.isclose(val, expected, rel_tol=1e-5, abs_tol=0.0)


def encode_array(array: np.ndarray, element_type: ElementType) -> np.ndarray:
  """Encodes a host array as the raw weights of `element_type`.

  Args:
    array: Values in the host storage dtype of `element_type` (int8 for sub-byte
      types).
    element_type: The tensor element type.

  Returns:
    An array accepted by `ir.Tensor.set_weights` (bit-packed `uint8` for
    sub-byte types).
  """
  bits = dtypes.packed_bits(element_type)
  if bits is not None:
    return dtypes.pack_sub_byte(array, bits)
  return np.ascontiguousarray(array, dtype=dtypes.numpy_dtype(element_type))


def add_constant(
    subgraph: ir.Subgraph,
    array: np.ndarray,
    *,
    name: str,
    element_type: ElementType | None = None,
    quantization: ir.Quantization = None,
) -> ir.Tensor:
  """Adds a constant tensor holding `array`.

  Args:
    subgraph: The subgraph.
    array: Host values (int8 for sub-byte element types).
    name: Tensor name.
    element_type: Element type; defaults to the one of `array.dtype`.
    quantization: Optional quantization parameters.

  Returns:
    The new constant.
  """
  array = np.asarray(array)
  if element_type is None:
    element_type = ElementType.from_numpy(array.dtype)
  return subgraph.add_tensor(
      shape=array.shape,
      element_type=element_type,
      name=name,
      quantization=quantization,
      weights=encode_array(array, element_type),
  )


def reencode_constant(
    tensor: ir.Tensor, array: np.ndarray, element_type: ElementType
) -> ir.Tensor:
  """Replaces a constant by one of another element type, everywhere.

  The IR cannot change the element type of a constant in place when the
  storage size changes, so a new constant with the same name and
  quantization takes over every use and the old one is removed.

  Args:
    tensor: The constant (not a subgraph input or output).
    array: The new values, in the host storage dtype of `element_type`.
    element_type: The new element type.

  Returns:
    The new constant.
  """
  subgraph = tensor.subgraph
  new = add_constant(
      subgraph,
      array,
      name=tensor.name,
      element_type=element_type,
      quantization=tensor.quantization,
  )
  subgraph.replace_all_uses(tensor, new)
  subgraph.remove_tensor(tensor)
  return new


def replace_constant_input(
    op: ir.Op, position: int, array: np.ndarray, *, suffix: str
) -> ir.Tensor:
  """Replaces constant input `position` of `op` by a fresh constant.

  The new constant keeps the old one's element type; the old constant is
  removed if nothing else uses it.

  Args:
    op: The operator.
    position: The input position; must hold a constant.
    array: The new values (any dtype castable to the element type).
    suffix: Name suffix of the new constant.

  Returns:
    The new constant.
  """
  old = op.inputs[position]
  element_type = old.element_type
  values = np.asarray(array).astype(dtypes.numpy_dtype(element_type))
  new = add_constant(
      op.subgraph,
      values,
      name=derived_name(old, suffix),
      element_type=element_type,
      quantization=old.quantization,
  )
  op.set_input(position, new)
  remove_if_dead(old)
  return new


def insert_op(
    code: OpCode,
    inputs: Sequence[ir.Tensor],
    outputs: Sequence[ir.Tensor],
    *,
    index: int | None = None,
    builtin_options: object | None = None,
) -> ir.Op:
  """Inserts an operator after the producer of `inputs[0]`.

  Args:
    code: The operator code.
    inputs: Input tensors.
    outputs: Output tensors (fresh, without producer).
    index: Explicit position; defaults to `insertion_index(inputs[0])`.
    builtin_options: Optional schema_fb options object.

  Returns:
    The new operator.
  """
  subgraph = outputs[0].subgraph
  if index is None:
    index = insertion_index(inputs[0])
  return subgraph.add_op(
      code,
      list(inputs),
      list(outputs),
      index=index,
      builtin_options=builtin_options,
  )


def constant_chain(
    tensor: ir.Tensor,
) -> tuple[ir.Tensor, tuple[ir.Op, ...]] | None:
  """Returns the constant `tensor` is derived from through conversions.

  Args:
    tensor: Any tensor.

  Returns:
    `(root, ops)` where `root` is a constant and `ops` the `CONVERSION_OPS`
    leading from it to `tensor` (in execution order; empty when `tensor` is
    the constant itself), or `None` when `tensor` is not such a value.
  """
  ops: list[ir.Op] = []
  while not tensor.is_constant:
    op = tensor.defining_op
    if (
        op is None
        or op.code not in CONVERSION_OPS
        or len(op.inputs) != 1
        or len(op.outputs) != 1
    ):
      return None
    ops.append(op)
    tensor = op.inputs[0]
  return tensor, tuple(reversed(ops))


def is_constant_derived(
    tensor: ir.Tensor, memo: dict[ir.Tensor, bool] | None = None
) -> bool:
  """Whether `tensor` is a constant or computed from constants only.

  Args:
    tensor: Any tensor.
    memo: Optional cache shared across calls.

  Returns:
    True for constants and for results of operators whose inputs are all
    constant-derived (operators without inputs do not count).
  """
  if memo is None:
    memo = {}
  pending = [tensor]
  while pending:
    current = pending[-1]
    if current in memo:
      pending.pop()
      continue
    if current.is_constant:
      memo[current] = True
      pending.pop()
      continue
    producer = current.defining_op
    if producer is None or not producer.inputs:
      memo[current] = False
      pending.pop()
      continue
    unknown = [t for t in producer.inputs if t not in memo]
    if unknown:
      pending.extend(unknown)
      continue
    memo[current] = all(memo[t] for t in producer.inputs)
    pending.pop()
  return memo[tensor]


def remove_if_dead(tensor: ir.Tensor) -> None:
  """Removes `tensor` and its dead conversion producers.

  A tensor is dead when it has no users and is neither a subgraph input nor
  output. When its producer is a conversion operator (`DEQUANTIZE`, `CAST`,
  `QUANTIZE`, `TRANSPOSE`, `RESHAPE`) whose outputs are all dead, the
  producer is removed too and its inputs are visited in turn. Block-wise
  quantized tensors are kept (their parameter tensors are referenced by the
  quantization).

  Args:
    tensor: The tensor.
  """
  pending = [tensor]
  removed: set[ir.Tensor] = set()
  while pending:
    current = pending.pop()
    if current in removed:
      continue
    if (
        current.users
        or current.is_subgraph_input
        or current.is_subgraph_output
        or isinstance(current.quantization, ir.BlockWiseQuantization)
    ):
      continue
    subgraph = current.subgraph
    producer = current.defining_op
    if producer is None:
      subgraph.remove_tensor(current)
      removed.add(current)
      continue
    if producer.code not in _REMOVABLE_OPS:
      continue
    outputs = producer.outputs
    if any(output.users or output.is_subgraph_output for output in outputs):
      continue
    inputs = producer.inputs
    subgraph.remove_op(producer)
    for output in outputs:
      subgraph.remove_tensor(output)
      removed.add(output)
    pending.extend(inputs)


def preserves_linear_order(
    shape: Sequence[int],  # pylint: disable=redefined-outer-name
    perm: Sequence[int],
) -> bool:
  """Whether permuting `shape` by `perm` keeps the non-singleton axis order.

  Such a permutation moves only size-one axes: it is a reshape in disguise,
  which CoreAI rewrites into a free reshape.

  Args:
    shape: The shape before the permutation.
    perm: The permutation (`result[i] = shape[perm[i]]`).

  Returns:
    True if non-singleton axes stay in the same relative order.
  """
  if len(shape) != len(perm):
    return False
  non_singleton = [axis for axis, size in enumerate(shape) if size != 1]
  return [axis for axis in perm if shape[axis] != 1] == non_singleton


def decomposition_subgraph_indices(model: ir.Model) -> frozenset[int]:
  """Indices of subgraphs referenced by `STABLEHLO_COMPOSITE` ops in `model`.

  Only valid references count: in range, and not to the subgraph holding the
  composite (a self-reference is malformed, is never inlined, and must not
  hide that subgraph from the transforms).

  Args:
    model: The model to scan for composite decomposition subgraphs.

  Returns:
    Subgraph indices referenced as valid composite decompositions.
  """
  subgraphs = model.subgraphs
  num_subgraphs = len(subgraphs)
  indices: set[int] = set()
  for subgraph in subgraphs:
    for op in subgraph.ops:
      if op.code != OpCode.STABLEHLO_COMPOSITE:
        continue
      options = op.builtin_options
      index = getattr(options, "decompositionSubgraphIndex", None)
      if (
          index is not None
          and 0 <= int(index) < num_subgraphs
          and int(index) != subgraph.index
      ):
        indices.add(int(index))
  return frozenset(indices)


def compute_subgraphs(model: ir.Model) -> list[ir.Subgraph]:
  """Subgraphs of `model` that are not composite decomposition subgraphs."""
  excluded = decomposition_subgraph_indices(model)
  return [
      subgraph for subgraph in model.subgraphs if subgraph.index not in excluded
  ]

