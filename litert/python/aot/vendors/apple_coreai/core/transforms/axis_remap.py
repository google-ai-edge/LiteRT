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

"""Axis remaps of the TFLite builtin `AXIS` operators for the layout pass.

When the layout pass computes an `AXIS` operator in NCHW, its rank-four data
operands and results are permuted with `perm` (NCHW axis `i` is source axis
`perm[i]`, i.e. `perm = (0, 3, 1, 2)` from NHWC). The remap rewrites what
refers to source axes so that the operator computes the same values:

| Operators                           | What is rewritten                   |
|-------------------------------------|-------------------------------------|
| `CONCATENATION`, `GATHER`           | the `axis` option                   |
| `SUM`, `MEAN`, `REDUCE_*`           | the axes constant (input 1)         |
| `ARG_MAX`, `ARG_MIN`, `REVERSE_V2`, | the axis constant (input 1)         |
| `CUMSUM`                            |                                     |
| `SPLIT` / `SPLIT_V`                 | the axis constant (input 0 / 2)     |
| `PAD`, `PADV2`, `MIRROR_PAD`        | the rows of the paddings (input 1)  |
| `SLICE`                             | the begin / size entries            |
| `STRIDED_SLICE`                     | begin / end / strides and the masks |
| `TILE`                              | the multiples entries               |

An axis `a` maps to `perm.index(a)`; a per-axis vector `v` becomes
`[v[perm[i]] for i in range(4)]`. Operators whose parameters are not
constant, or that use features without a remap (`STRIDED_SLICE` ellipsis /
new-axis / shrink masks, `GATHER` with `batch_dims` or non-vector indices),
are rejected by `check` and become layout boundaries.

Rewritten constants are always fresh tensors; the old ones are removed once
unused.
"""

from collections.abc import Callable, Mapping, Sequence
import types
from typing import Any

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import layout as layout_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir

AxisRemap = registry_lib.AxisRemap
RANK = layout_lib.RANK

_SUFFIX = "nchw"


def _constant_input(op: ir.Op, position: int) -> np.ndarray | None:
  """Host values of constant input `position`, or `None`."""
  inputs = op.inputs
  if position >= len(inputs) or not inputs[position].is_constant:
    return None
  return ir_utils.constant_array(inputs[position])


def _normalized_axes(values: np.ndarray) -> list[int] | None:
  """Axes in `0..3`, or `None` if a value is out of range for rank four."""
  axes = [int(value) for value in np.asarray(values).reshape(-1)]
  if any(not -RANK <= axis < RANK for axis in axes):
    return None
  return [axis % RANK for axis in axes]


def _inverse(perm: Sequence[int]) -> tuple[int, ...]:
  return layout_lib.inverse_permutation(perm)


# ----------------------------------------------------------- axis options


def _option_axis_check(op: ir.Op) -> str | None:
  options = op.builtin_options
  if options is None or not hasattr(options, "axis"):
    return "the operator has no axis option"
  if not -RANK <= int(options.axis) < RANK:
    return f"axis {options.axis} is out of range for rank {RANK}"
  return None


def _option_axis_apply(op: ir.Op, perm: tuple[int, ...]) -> None:
  options: Any = op.builtin_options
  options.axis = _inverse(perm)[int(options.axis) % RANK]
  op.set_builtin_options(options)


def _gather_check(op: ir.Op) -> str | None:
  reason = _option_axis_check(op)
  if reason:
    return reason
  if int(getattr(op.builtin_options, "batchDims", 0)):
    return "batch_dims is not supported"
  inputs = op.inputs
  if len(inputs) < 2 or ir_utils.rank(inputs[1]) != 1:
    return "only rank-one indices keep the result rank four"
  return None


# ------------------------------------------------------- axis constants


def _axes_operand(
    position: int,
    *,
    data_inputs: tuple[int, ...] = (0,),
    dropped: Callable[[ir.Op], tuple[int, ...]] | None = None,
) -> AxisRemap:
  """A remap for an operator whose axes are constant input `position`."""

  def check(op: ir.Op) -> str | None:
    values = _constant_input(op, position)
    if values is None:
      return f"the axis operand (input {position}) is not a constant"
    if _normalized_axes(values) is None:
      return f"the axis operand (input {position}) is out of range"
    return None

  def apply(op: ir.Op, perm: tuple[int, ...]) -> None:
    values = _constant_input(op, position)
    assert values is not None
    inverse = _inverse(perm)
    axes = _normalized_axes(values)
    assert axes is not None
    remapped = np.array([inverse[axis] for axis in axes]).reshape(values.shape)
    ir_utils.replace_constant_input(op, position, remapped, suffix=_SUFFIX)

  return AxisRemap(
      check=check, apply=apply, data_inputs=data_inputs, dropped_axes=dropped
  )


def _reduced_axes(op: ir.Op) -> tuple[int, ...]:
  """Axes a reduction drops: its axes unless `keep_dims` is set."""
  if bool(getattr(op.builtin_options, "keepDims", False)):
    return ()
  values = _constant_input(op, 1)
  axes = [] if values is None else _normalized_axes(values) or []
  return tuple(sorted(set(axes)))


def _arg_axis(op: ir.Op) -> tuple[int, ...]:
  """The axis `ARG_MAX` / `ARG_MIN` drops."""
  values = _constant_input(op, 1)
  axes = [] if values is None else _normalized_axes(values) or []
  return tuple(sorted(set(axes)))


# ---------------------------------------------------- per-axis vectors


def _vector_operands(
    positions: Sequence[int],
    *,
    row_shape: tuple[int, ...] = (),
    data_inputs: tuple[int, ...] = (0,),
    options_check: Callable[[ir.Op], str | None] | None = None,
    options_apply: Callable[[ir.Op, tuple[int, ...]], None] | None = None,
) -> AxisRemap:
  """A remap for constants holding one entry (row) per source axis.

  Args:
    positions: Input positions of the constants (shape `(4, *row_shape)`).
    row_shape: Shape of one entry, e.g. `(2,)` for paddings.
    data_inputs: The operator's data operands.
    options_check: Extra check of the builtin options.
    options_apply: Extra rewrite of the builtin options.

  Returns:
    The `AxisRemap` specification.
  """
  expected = (RANK, *row_shape)

  def check(op: ir.Op) -> str | None:
    for position in positions:
      values = _constant_input(op, position)
      if values is None:
        return f"input {position} is not a constant"
      if values.shape != expected:
        return f"input {position} has shape {values.shape}, not {expected}"
    return options_check(op) if options_check else None

  def apply(op: ir.Op, perm: tuple[int, ...]) -> None:
    for position in positions:
      values = _constant_input(op, position)
      assert values is not None
      ir_utils.replace_constant_input(
          op, position, values[list(perm)], suffix=_SUFFIX
      )
    if options_apply:
      options_apply(op, perm)

  return AxisRemap(check=check, apply=apply, data_inputs=data_inputs)


_STRIDED_SLICE_UNSUPPORTED_MASKS = (
    "ellipsisMask",
    "newAxisMask",
    "shrinkAxisMask",
)


def _strided_slice_check(op: ir.Op) -> str | None:
  options = op.builtin_options
  for name in _STRIDED_SLICE_UNSUPPORTED_MASKS:
    if options is not None and int(getattr(options, name, 0)):
      return f"{name} is not supported"
  return None


def permute_mask(mask: int, perm: Sequence[int]) -> int:
  """Permutes the bits `0..3` of a per-axis bit mask like the axes.

  Args:
    mask: Bit `a` set means source axis `a` is flagged.
    perm: NCHW axis `i` is source axis `perm[i]`.

  Returns:
    The mask with bit `i` set iff bit `perm[i]` of `mask` is set.
  """
  return sum(((int(mask) >> axis) & 1) << i for i, axis in enumerate(perm))


def _strided_slice_apply(op: ir.Op, perm: tuple[int, ...]) -> None:
  options: Any = op.builtin_options
  if options is None:
    return
  options.beginMask = permute_mask(getattr(options, "beginMask", 0), perm)
  options.endMask = permute_mask(getattr(options, "endMask", 0), perm)
  op.set_builtin_options(options)


_REDUCTION = _axes_operand(1, dropped=_reduced_axes)

BUILTIN_REMAPS: Mapping[str, AxisRemap] = types.MappingProxyType({
    "CONCATENATION": AxisRemap(
        check=_option_axis_check, apply=_option_axis_apply, data_inputs=None
    ),
    "GATHER": AxisRemap(check=_gather_check, apply=_option_axis_apply),
    "SUM": _REDUCTION,
    "MEAN": _REDUCTION,
    "REDUCE_MAX": _REDUCTION,
    "REDUCE_MIN": _REDUCTION,
    "REDUCE_PROD": _REDUCTION,
    "REDUCE_ANY": _REDUCTION,
    "REDUCE_ALL": _REDUCTION,
    "ARG_MAX": _axes_operand(1, dropped=_arg_axis),
    "ARG_MIN": _axes_operand(1, dropped=_arg_axis),
    "REVERSE_V2": _axes_operand(1),
    "CUMSUM": _axes_operand(1),
    "SPLIT": _axes_operand(0, data_inputs=(1,)),
    "SPLIT_V": _axes_operand(2),
    "PAD": _vector_operands((1,), row_shape=(2,)),
    "PADV2": _vector_operands((1,), row_shape=(2,)),
    "MIRROR_PAD": _vector_operands((1,), row_shape=(2,)),
    "SLICE": _vector_operands((1, 2)),
    "TILE": _vector_operands((1,)),
    "STRIDED_SLICE": _vector_operands(
        (1, 2, 3),
        options_check=_strided_slice_check,
        options_apply=_strided_slice_apply,
    ),
})
"""Remaps of the TFLite builtins, keyed by operator name."""


def remap_for(
    name: str, registration: registry_lib.OpRegistration | None
) -> AxisRemap | None:
  """The remap of an operator: the registration's override or the builtin."""
  if registration is not None and registration.axis_remap is not None:
    return registration.axis_remap
  return BUILTIN_REMAPS.get(name)
