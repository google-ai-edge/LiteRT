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

"""Helpers shared by the operator translators.

Translators lower "CoreAI-lowering-ready" IR (see `lowering`): precision,
re-quantization and layout decisions are explicit IR operators inserted by
the passes in `transforms/`. A translator therefore emits exactly the
computation its operator describes, in the element types the IR declares,
and never dequantizes, casts or transposes behind the IR's back. In
particular:

*   Quantized integer tensors only meet `natively_quantized` registrations
    (`QUANTIZE`, `DEQUANTIZE`, `TRANSPOSE`); `lowering` rejects them
    everywhere else with `lowering.QuantizedOperandError` before the
    translator runs (constant parameter operands, read on the host, are
    exempt).
*   Operands of one computation must share the element type the IR declares
    for them (`require_same_type`); a mismatch is reported, not cast away.
    The only exception are integer operands a registration declares
    `narrowable_inputs`: the precision pass may store them narrower, and
    `widened` restores the declared width losslessly.
*   Parameter operands (axes, shapes, paddings, ...) are read on the host
    with `constant_vector` / `constant_scalar`, whatever their integer width.
"""

from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import fused_activation
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
LoweringContext = lowering.LoweringContext
OpRegistration = registry.OpRegistration
Value = coreai_adapter.Value

Translator = Callable[[LoweringContext, ir.Op], Any]

INDEX_TYPES = frozenset({ElementType.INT32, ElementType.INT64})
"""Element types TFLite accepts for index operands."""


UnsupportedConfigurationError = lowering.UnsupportedConfigurationError
"""A valid TFLite operator configuration this compiler does not lower."""


# ------------------------------------------------------------- descriptions


def describe(tensor: ir.Tensor) -> str:
  """Returns `tensor <index> ('<name>')` for diagnostics."""
  return f"tensor {lowering.describe_tensor(tensor)}"


def type_name(tensor: ir.Tensor) -> str:
  """Returns the name of the tensor's element type, e.g. `"INT8"`."""
  return dtypes.element_type_name(tensor.element_type)


def shape(tensor: ir.Tensor) -> tuple[int, ...]:
  """The shape of a ranked tensor (see `lowering.tensor_shape`)."""
  return lowering.tensor_shape(tensor)


def rank(tensor: ir.Tensor) -> int:
  """The rank of a ranked tensor."""
  return len(shape(tensor))


# ------------------------------------------------------- element type tests


def is_floating(tensor: ir.Tensor) -> bool:
  """Whether the tensor has a supported floating-point element type."""
  return dtypes.is_supported(tensor.element_type) and dtypes.is_floating(
      tensor.element_type
  )


def is_integer(tensor: ir.Tensor) -> bool:
  """Whether the tensor has a supported integer element type."""
  return dtypes.is_supported(tensor.element_type) and dtypes.is_integer(
      tensor.element_type
  )


def is_bool(tensor: ir.Tensor) -> bool:
  """Whether the tensor is boolean."""
  return tensor.element_type == ElementType.BOOL


def is_quantized_storage(tensor: ir.Tensor) -> bool:
  """Whether the tensor holds quantized integers (integer + parameters)."""
  return lowering.is_quantized_storage(tensor)


# ------------------------------------------------------------- validation


def check_inputs(
    ctx: LoweringContext,
    op: ir.Op,
    minimum: int,
    maximum: int | None = None,
) -> list[ir.Tensor]:
  """Validates the number of inputs and returns them.

  The LiteRT loader drops absent optional inputs (index `-1`), so only
  trailing optional inputs can be told apart, by the input count.

  Args:
    ctx: The lowering context.
    op: The operator.
    minimum: Smallest allowed number of inputs.
    maximum: Largest allowed number of inputs; defaults to `minimum`.

  Returns:
    The input tensors.

  Raises:
    ValueError: On a wrong input count.
  """
  inputs = list(op.inputs)
  maximum = minimum if maximum is None else maximum
  if not minimum <= len(inputs) <= maximum:
    expected = str(minimum) if minimum == maximum else f"{minimum} to {maximum}"
    raise ValueError(
        f"{ctx.op_name(op)} expects {expected} inputs, got {len(inputs)}."
    )
  return inputs


def single_output(ctx: LoweringContext, op: ir.Op) -> ir.Tensor:
  """Returns the only output of `op`.

  Args:
    ctx: The lowering context.
    op: The operator.

  Returns:
    The single output tensor of `op`.

  Raises:
    ValueError: If the operator does not have exactly one output.
  """
  outputs = list(op.outputs)
  if len(outputs) != 1:
    raise ValueError(f"{ctx.op_name(op)} expects 1 output, got {len(outputs)}.")
  return outputs[0]


def require_same_type(
    operator: str, tensors: Sequence[ir.Tensor]
) -> ElementType:
  """Checks that `tensors` share one element type and returns it.

  Args:
    operator: The operator name, for diagnostics.
    tensors: Operands and results that must agree.

  Returns:
    The shared `ElementType`.

  Raises:
    ValueError: On differing element types. Precision changes are explicit
      `CAST` / `QUANTIZE` / `DEQUANTIZE` operators in lowering-ready IR, so a
      mismatch is never resolved here.
  """
  element_type = ElementType(tensors[0].element_type)
  if any(tensor.element_type != element_type for tensor in tensors[1:]):
    raise ValueError(
        f"{operator}: operands and results must share one element type, got"
        f" {_types_of(tensors)}. Precision changes must be explicit CAST"
        " operators."
    )
  return element_type


def _types_of(tensors: Sequence[ir.Tensor]) -> str:
  return ", ".join(
      f"{describe(tensor)}: {type_name(tensor)}" for tensor in tensors
  )


def require_type(
    operator: str,
    tensor: ir.Tensor,
    allowed: Collection[ElementType],
    role: str,
) -> ElementType:
  """Checks that `tensor` has one of the `allowed` element types.

  Args:
    operator: The operator name, for diagnostics.
    tensor: The tensor to check.
    allowed: The accepted element types.
    role: What the tensor is (e.g. `"indices"`), for the message.

  Returns:
    The tensor's element type.

  Raises:
    ValueError: If the element type is not allowed.
  """
  element_type = ElementType(tensor.element_type)
  if element_type not in allowed:
    names = " or ".join(sorted(ElementType(t).name for t in allowed))
    raise ValueError(
        f"{operator}: {role} {describe(tensor)} must be {names}, got"
        f" {type_name(tensor)}."
    )
  return element_type


def reject_activation(ctx: LoweringContext, op: ir.Op, reason: str) -> None:
  """Raises if `op` declares a fused activation.

  Args:
    ctx: The lowering context.
    op: The operator.
    reason: Why the activation cannot be applied, e.g. `"integer operands"`.

  Raises:
    UnsupportedConfigurationError: If a fused activation is declared.
  """
  activation = fused_activation.fused_activation_of(op)
  if activation != fused_activation.Activation.NONE:
    raise UnsupportedConfigurationError(
        f"{ctx.op_name(op)}: fused activation"
        f" {fused_activation.activation_name(activation)} is not supported"
        f" with {reason}."
    )


def normalize_axis(operator: str, axis: int, rank_: int) -> int:
  """Returns `axis` as a non-negative axis of a rank-`rank_` tensor.

  Args:
    operator: The operator name, for diagnostics.
    axis: Possibly negative axis index.
    rank_: Rank of the tensor.

  Returns:
    The normalized axis in `[0, rank_)`.

  Raises:
    ValueError: If the axis is out of range.
  """
  if not -rank_ <= axis < rank_:
    raise ValueError(
        f"{operator}: axis {axis} is out of range for rank {rank_}."
    )
  return axis % rank_


# --------------------------------------------------------------- constants


def constant_vector(
    ctx: LoweringContext, op: ir.Op, position: int, purpose: str
) -> np.ndarray:
  """Returns constant input `position` of `op` as a flat `int64` array.

  Args:
    ctx: The lowering context.
    op: The operator.
    position: The input position.
    purpose: What the operand is, for messages (e.g. `"SUM axes"`).

  Returns:
    The 1-D `int64` array of constant values.

  Raises:
    ValueError: If the input is absent, computed at runtime or not integer.
  """
  tensor = ctx.input_tensor(op, position)
  array = ctx.required_constant(op, position, purpose)
  if array.dtype.kind not in "iu":
    raise ValueError(
        f"The {purpose} ({describe(tensor)}) must be an integer tensor, got"
        f" {type_name(tensor)}."
    )
  return np.asarray(array, dtype=np.int64).reshape(-1)


def constant_scalar(
    ctx: LoweringContext, op: ir.Op, position: int, purpose: str
) -> int:
  """Returns constant input `position` of `op`, which must hold one integer.

  Args:
    ctx: The lowering context.
    op: The operator.
    position: The input position.
    purpose: What the operand is, for messages.

  Returns:
    The scalar integer value.

  Raises:
    ValueError: If the input is not a constant integer with one element.
  """
  values = constant_vector(ctx, op, position, purpose)
  if values.size != 1:
    raise ValueError(
        f"The {purpose} must hold a single value, got {values.size} values."
    )
  return int(values[0])


def scalar_like(value: Value, number: float | int | bool) -> Value:
  """Returns a rank-0 constant of `value`'s element type holding `number`."""
  dtype = dtypes.numpy_dtype_of(coreai_adapter.dtype_of(value))
  return coreai_adapter.constant(np.array(number, dtype=dtype))


def int32_vector(values: Sequence[int] | np.ndarray) -> Value:
  """Returns a rank-1 `int32` constant."""
  return coreai_adapter.constant(np.asarray(values, dtype=np.int32).reshape(-1))


def uint32_vector(values: Sequence[int] | np.ndarray) -> Value:
  """Returns a rank-1 `uint32` constant."""
  return coreai_adapter.constant(
      np.asarray(values, dtype=np.uint32).reshape(-1)
  )


def reshape(value: Value, new_shape: Iterable[int]) -> Value:
  """Reshapes `value` to `new_shape` (rank 0 allowed), skipping no-ops."""
  target = tuple(int(dim) for dim in new_shape)
  if coreai_adapter.shape_of(value) == target:
    return value
  return ca.reshape(value, np.array(target, dtype=np.int64))


def cast_to(value: Value, element_type: ElementType) -> Value:
  """Casts `value` to `element_type` unless it already has it.

  Only for values the translator creates itself (e.g. index arithmetic) or
  operands whose conversion is the operator's own semantics (CAST);
  operands are never cast implicitly otherwise.

  Args:
    value: The value to cast.
    element_type: Target element type.

  Returns:
    `value` cast to `element_type` (or `value` itself if already matching).
  """
  target = dtypes.facade_dtype(element_type)
  if coreai_adapter.dtype_of(value) == target:
    return value
  return ca.cast(value, target)


def widest_integer_type(
    operator: str, tensors: Sequence[ir.Tensor]
) -> ElementType:
  """The integer type all `tensors` (integers) widen to without loss.

  Args:
    operator: The operator name, for diagnostics.
    tensors: Integer tensors to find a common lossless integer type for.

  Returns:
    The common lossless `ElementType`.

  Raises:
    ValueError: If a tensor is not an integer tensor or the types have no
      common lossless integer type.
  """
  if all(is_integer(tensor) for tensor in tensors):
    storage = np.result_type(
        *(dtypes.numpy_dtype(tensor.element_type) for tensor in tensors)
    )
    if storage.kind in "iu":
      try:
        return dtypes.element_type_from_numpy(storage)
      except dtypes.UnsupportedDTypeError:
        pass
  raise ValueError(
      f"{operator}: operands must be integers of one family that widen to a"
      f" common type, got {_types_of(tensors)}."
  )


def widened(
    ctx: LoweringContext,
    op: ir.Op,
    tensor: ir.Tensor,
    element_type: ElementType,
) -> Value:
  """The value of an integer operand, widened losslessly to `element_type`.

  Used for operands in `narrowable_inputs`, which the precision pass may
  re-encode in a narrower integer type (e.g. `INT16` constants under
  `Precision.FP16`): widening restores the operator's declared arithmetic.

  Args:
    ctx: The lowering context.
    op: The operator.
    tensor: An integer operand of `op`.
    element_type: The integer type the operator computes in.

  Returns:
    The operand value widened to `element_type`.

  Raises:
    ValueError: If the operand is not an integer tensor that converts to
      `element_type` without loss.
  """
  if tensor.element_type == element_type:
    return ctx.value(tensor)
  if not is_integer(tensor) or not np.can_cast(
      dtypes.numpy_dtype(tensor.element_type),
      dtypes.numpy_dtype(element_type),
      casting="safe",
  ):
    raise ValueError(
        f"{ctx.op_name(op)}: {describe(tensor)} is {type_name(tensor)}, which"
        f" does not widen losslessly to {ElementType(element_type).name}."
    )
  return ca.cast(ctx.value(tensor), dtypes.facade_dtype(element_type))


class _NoOptions:
  """Stands in for an absent builtin options table."""


def options_of(op: ir.Op) -> Any:
  """Returns `op.builtin_options`, or an empty options object if absent.

  Converters may omit the options table when every field has its default
  value; callers read fields with `getattr(options, field, default)`.

  Args:
    op: The operator whose builtin options to retrieve.

  Returns:
    `op.builtin_options` if present, otherwise an empty fallback object.
  """
  options = op.builtin_options
  return _NoOptions() if options is None else options


# ------------------------------------------------------------ registrations


def register(
    translator: Translator,
    *,
    layout_class: registry.LayoutClass,
    parameter_inputs: Sequence[int] = (),
    handles_fused_activation: bool = False,
    data_inputs: Sequence[int] | None = None,
    precision_sensitive_inputs: Sequence[int] = (),
    narrowable_inputs: Sequence[int] = (),
    natively_quantized: bool = False,
) -> OpRegistration:
  """Builds an operator registration (keyword-only traits).

  Quantized integer operands of registrations that are not
  `natively_quantized` are rejected centrally by `lowering` (see
  `lowering.QuantizedOperandError`), so the translator is registered as is.

  Args:
    translator: The translation function.
    layout_class: See `registry.OpRegistration.layout_class`.
    parameter_inputs: See `registry.OpRegistration.parameter_inputs`.
    handles_fused_activation: See
      `registry.OpRegistration.handles_fused_activation`.
    data_inputs: See `registry.OpRegistration.data_inputs`.
    precision_sensitive_inputs: See
      `registry.OpRegistration.precision_sensitive_inputs`.
    narrowable_inputs: See `registry.OpRegistration.narrowable_inputs`; the
      translator must accept these integer operands in any narrower width (see
      `widened`).
    natively_quantized: See `registry.OpRegistration.natively_quantized`; the
      translator then handles quantized integer tensors itself.

  Returns:
    The registration.
  """
  return OpRegistration(
      translator,
      layout_class=layout_class,
      parameter_inputs=tuple(parameter_inputs),
      handles_fused_activation=handles_fused_activation,
      data_inputs=None if data_inputs is None else tuple(data_inputs),
      precision_sensitive_inputs=tuple(precision_sensitive_inputs),
      narrowable_inputs=tuple(narrowable_inputs),
      natively_quantized=natively_quantized,
  )
