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

"""Elementwise arithmetic, activation, comparison and selection operators.

Every operator computes in the element type the IR declares for it: float32
or float16 for the floating operators, the integer type for the integer
paths of the binary arithmetic operators (except POW), ABS, SIGN, the
comparisons and the selections. Fused activations are applied by `lowering`
(floating results only); integer results with a fused activation are
rejected.

SOFTMAX and L2_NORMALIZATION work on the last axis, which TFLite does not
spell out as an attribute, so they are layout boundaries (`OPAQUE`).
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
UnsupportedConfigurationError = common.UnsupportedConfigurationError
Value = coreai_adapter.Value

_BinaryFn = Callable[[Value, Value], Value]
_UnaryFn = Callable[[Value], Value]

HARD_SIGMOID_COMPOSITE = "hard_sigmoid"
"""Name of the composite HARD_SWISH emits under the `composite` lowering."""

L2_NORMALIZATION_EPSILON = 1e-6
"""Lower bound of the L2 norm, as in TFLite's reference kernel."""


# ----------------------------------------------------------- binary arithmetic


def _binary(
    ctx: LoweringContext,
    op: ir.Op,
    fn: _BinaryFn,
    *,
    integer: bool,
) -> Value:
  """Lowers a broadcasting binary operator.

  Args:
    ctx: The lowering context.
    op: The operator.
    fn: Emits the operation on two values of one element type.
    integer: Whether integer operands are supported. Integer operands narrower
      than the result (narrowed constants) are widened to the result type.

  Returns:
    The result, before any fused activation (applied by `lowering`).
  """
  name = ctx.op_name(op)
  lhs, rhs = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  if common.is_floating(out):
    common.require_same_type(name, [lhs, rhs, out])
    return fn(ctx.value(lhs), ctx.value(rhs))
  if common.is_integer(out) and integer:
    common.reject_activation(ctx, op, "integer operands")
    element_type = ElementType(out.element_type)
    return fn(
        common.widened(ctx, op, lhs, element_type),
        common.widened(ctx, op, rhs, element_type),
    )
  raise UnsupportedConfigurationError(
      f"{name} on {common.type_name(out)} tensors is not supported."
  )


def _squared_difference(lhs: Value, rhs: Value) -> Value:
  difference = ca.broadcasting_sub(lhs, rhs)
  return ca.broadcasting_mul(difference, difference)


def translate_add(ctx: LoweringContext, op: ir.Op) -> Value:
  """ADD: `lhs + rhs` with broadcasting."""
  return _binary(ctx, op, ca.broadcasting_add, integer=True)


def translate_sub(ctx: LoweringContext, op: ir.Op) -> Value:
  """SUB: `lhs - rhs` with broadcasting."""
  return _binary(ctx, op, ca.broadcasting_sub, integer=True)


def translate_mul(ctx: LoweringContext, op: ir.Op) -> Value:
  """MUL: `lhs * rhs` with broadcasting."""
  return _binary(ctx, op, ca.broadcasting_mul, integer=True)


def translate_div(ctx: LoweringContext, op: ir.Op) -> Value:
  """DIV: `lhs / rhs` with broadcasting (integer division truncates to 0)."""
  return _binary(ctx, op, ca.broadcasting_divide, integer=True)


def translate_pow(ctx: LoweringContext, op: ir.Op) -> Value:
  """POW: `lhs ** rhs` with broadcasting (floating point only)."""
  return _binary(ctx, op, ca.broadcasting_pow, integer=False)


def translate_squared_difference(ctx: LoweringContext, op: ir.Op) -> Value:
  """SQUARED_DIFFERENCE: `(lhs - rhs) ** 2` with broadcasting."""
  return _binary(ctx, op, _squared_difference, integer=True)


def translate_maximum(ctx: LoweringContext, op: ir.Op) -> Value:
  """MAXIMUM: `max(lhs, rhs)` with broadcasting."""
  return _binary(ctx, op, ca.broadcasting_maximum, integer=True)


def translate_minimum(ctx: LoweringContext, op: ir.Op) -> Value:
  """MINIMUM: `min(lhs, rhs)` with broadcasting."""
  return _binary(ctx, op, ca.broadcasting_minimum, integer=True)


def translate_floor_div(ctx: LoweringContext, op: ir.Op) -> Value:
  """FLOOR_DIV: `floor(lhs / rhs)` with broadcasting."""
  return _binary(ctx, op, ca.broadcasting_floor_divide, integer=True)


def _floor_mod(lhs: Value, rhs: Value, *, positive_rhs: bool = False) -> Value:
  """Floored modulo from CoreAI's truncated `broadcasting_modulo`."""
  r = ca.broadcasting_modulo(lhs, rhs)
  zero = common.scalar_like(r, 0)
  r_neg = ca.broadcasting_greater(zero, r)
  if positive_rhs:
    return ca.broadcasting_where(r_neg, ca.broadcasting_add(r, rhs), r)
  non_zero = ca.broadcasting_not_equal(r, zero)
  y_neg = ca.broadcasting_greater(zero, rhs)
  sign_diff = ca.broadcasting_not_equal(r_neg, y_neg)
  needs_adj = ca.broadcasting_and(non_zero, sign_diff)
  return ca.broadcasting_where(needs_adj, ca.broadcasting_add(r, rhs), r)


def translate_floor_mod(ctx: LoweringContext, op: ir.Op) -> Value:
  """FLOOR_MOD: `lhs - floor(lhs / rhs) * rhs` with broadcasting."""
  _, rhs = common.check_inputs(ctx, op, 2)
  rhs_values = ctx.constant(rhs)
  positive_rhs = (
      rhs_values is not None
      and rhs_values.size > 0
      and bool(np.all(rhs_values > 0))
  )
  return _binary(
      ctx,
      op,
      lambda x, y: _floor_mod(x, y, positive_rhs=positive_rhs),
      integer=True,
  )


# ------------------------------------------------------------ unary functions


def _float_input(ctx: LoweringContext, op: ir.Op) -> Value:
  """Validates a floating unary operator and returns its operand."""
  name = ctx.op_name(op)
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  element_type = common.require_same_type(name, [x, out])
  if not common.is_floating(out):
    raise UnsupportedConfigurationError(
        f"{name} on {dtypes.element_type_name(element_type)} tensors is not"
        " supported; it computes in FLOAT32 or FLOAT16."
    )
  return ctx.value(x)


def _unary(ctx: LoweringContext, op: ir.Op, fn: _UnaryFn) -> Value:
  """Lowers a floating-point unary operator."""
  return fn(_float_input(ctx, op))


def translate_relu(ctx: LoweringContext, op: ir.Op) -> Value:
  """RELU: `max(x, 0)`."""
  return _unary(ctx, op, ca.relu)


def translate_logistic(ctx: LoweringContext, op: ir.Op) -> Value:
  """LOGISTIC: `1 / (1 + exp(-x))`."""
  return _unary(ctx, op, ca.sigmoid)


def translate_tanh(ctx: LoweringContext, op: ir.Op) -> Value:
  """TANH."""
  return _unary(ctx, op, ca.tanh)


def translate_rsqrt(ctx: LoweringContext, op: ir.Op) -> Value:
  """RSQRT: `1 / sqrt(x)`."""
  return _unary(ctx, op, ca.rsqrt)


def translate_exp(ctx: LoweringContext, op: ir.Op) -> Value:
  """EXP: `exp(x)`."""
  return _unary(ctx, op, ca.exp)


def translate_log(ctx: LoweringContext, op: ir.Op) -> Value:
  """LOG: `log(x)`."""
  return _unary(ctx, op, ca.log)


def translate_sqrt(ctx: LoweringContext, op: ir.Op) -> Value:
  """SQRT: `sqrt(x)`."""
  return _unary(ctx, op, ca.sqrt)


def _is_signed_or_floating(tensor: ir.Tensor) -> bool:
  """Returns whether `tensor` is a floating-point or signed integer tensor."""
  return common.is_floating(tensor) or (
      common.is_integer(tensor)
      and dtypes.numpy_dtype(tensor.element_type).kind == "i"
  )


def translate_abs(ctx: LoweringContext, op: ir.Op) -> Value:
  """ABS: `|x|` for floating-point and signed integer tensors."""
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  element_type = common.require_same_type("ABS", [x, out])
  if _is_signed_or_floating(out):
    return ca.abs_(ctx.value(x))
  raise UnsupportedConfigurationError(
      f"ABS on {dtypes.element_type_name(element_type)} tensors is not"
      " supported; it computes on floating-point or signed integer tensors."
  )


def translate_sign(ctx: LoweringContext, op: ir.Op) -> Value:
  """SIGN: `-1`, `0`, or `+1` (`NaN` preserved for floating-point tensors)."""
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  element_type = common.require_same_type("SIGN", [x, out])
  if not _is_signed_or_floating(out):
    raise UnsupportedConfigurationError(
        f"SIGN on {dtypes.element_type_name(element_type)} tensors is not"
        " supported; it computes on floating-point or signed integer tensors."
    )
  value = ctx.value(x)
  zero = common.scalar_like(value, 0)
  pos = common.cast_to(ca.broadcasting_greater(value, zero), element_type)
  neg = common.cast_to(ca.broadcasting_greater(zero, value), element_type)
  result = ca.broadcasting_sub(pos, neg)
  if common.is_floating(out):
    is_nan = ca.broadcasting_not_equal(value, value)
    result = ca.broadcasting_where(is_nan, value, result)
  return result


def translate_relu_0_to_1(ctx: LoweringContext, op: ir.Op) -> Value:
  """RELU_0_TO_1: `min(max(x, 0), 1)`."""
  return _unary(
      ctx,
      op,
      lambda x: ca.broadcasting_minimum(ca.relu(x), common.scalar_like(x, 1.0)),
  )


def translate_leaky_relu(ctx: LoweringContext, op: ir.Op) -> Value:
  """LEAKY_RELU: `x if x > 0 else alpha * x` per `LeakyReluOptions.alpha`."""
  alpha = float(getattr(common.options_of(op), "alpha", 0.0))

  def leaky_relu(x: Value) -> Value:
    scaled = ca.broadcasting_mul(x, common.scalar_like(x, alpha))
    if 0.0 <= alpha <= 1.0:
      return ca.broadcasting_maximum(x, scaled)
    return ca.broadcasting_where(
        ca.broadcasting_greater(x, common.scalar_like(x, 0.0)), x, scaled
    )

  return _unary(ctx, op, leaky_relu)


def translate_elu(ctx: LoweringContext, op: ir.Op) -> Value:
  """ELU: `x if x >= 0 else exp(x) - 1`."""

  def elu(x: Value) -> Value:
    zero = common.scalar_like(x, 0.0)
    one = common.scalar_like(x, 1.0)
    # Clamp positive inputs before exp() so float16 exp() cannot overflow
    # to +inf in the discarded branch.
    neg_branch = ca.broadcasting_sub(
        ca.exp(ca.broadcasting_minimum(x, zero)), one
    )
    return ca.broadcasting_where(
        ca.broadcasting_greater(x, zero), x, neg_branch
    )

  return _unary(ctx, op, elu)


def translate_cos(ctx: LoweringContext, op: ir.Op) -> Value:
  """COS (precision-sensitive arguments are kept float32 by the IR)."""
  return _unary(ctx, op, ca.cos)


def translate_sin(ctx: LoweringContext, op: ir.Op) -> Value:
  """SIN (precision-sensitive arguments are kept float32 by the IR)."""
  return _unary(ctx, op, ca.sin)


def translate_gelu(ctx: LoweringContext, op: ir.Op) -> Value:
  """GELU, exact or with the `tanh` approximation per `GeluOptions`."""
  approximate = bool(getattr(common.options_of(op), "approximate", False))

  def gelu(x: Value) -> Value:
    return ca.gelu(x, approximate="tanh" if approximate else "none")

  return _unary(ctx, op, gelu)


def _hard_sigmoid_body(arguments: Sequence[Value]) -> Value:
  """`min(max(x + 3, 0), 6) / 6`, the body of the hard_sigmoid composite."""
  (x,) = arguments
  shifted = ca.broadcasting_add(x, common.scalar_like(x, 3.0))
  clipped = ca.broadcasting_minimum(
      ca.broadcasting_maximum(shifted, common.scalar_like(x, 0.0)),
      common.scalar_like(x, 6.0),
  )
  return ca.broadcasting_divide(clipped, common.scalar_like(x, 6.0))


def hard_sigmoid(ctx: LoweringContext, x: Value) -> Value:
  """Invokes the `hard_sigmoid` composite on a floating value."""
  (result,) = ctx.composite(HARD_SIGMOID_COMPOSITE, [x], _hard_sigmoid_body)
  return result


def translate_hard_swish(ctx: LoweringContext, op: ir.Op) -> Value:
  """HARD_SWISH: `x * (min(max(x + 3, 0), 6) / 6)`.

  The hard sigmoid is computed first, so no intermediate exceeds `|x|`: the
  product `x * min(max(x + 3, 0), 6)` of TFLite's formula overflows float16
  for `x` above 65504 / 6. The `composite` lowering factors the hard sigmoid
  into a named composite the CoreAI compiler recognizes; the `primitive`
  lowering emits the arithmetic inline.

  Args:
    ctx: The lowering context.
    op: The `HARD_SWISH` operator.

  Returns:
    The lowered `HARD_SWISH` result.
  """
  composite = ctx.options.lowering("HARD_SWISH") == "composite"

  def hard_swish(x: Value) -> Value:
    if composite:
      return ca.broadcasting_mul(x, hard_sigmoid(ctx, x))
    return ca.broadcasting_mul(x, _hard_sigmoid_body([x]))

  return _unary(ctx, op, hard_swish)


def _last_axis(ctx: LoweringContext, op: ir.Op, value: Value) -> int:
  """The last axis of `value`, which must have rank one or more."""
  rank = len(coreai_adapter.shape_of(value))
  if rank == 0:
    raise ValueError(f"{ctx.op_name(op)} needs an input of rank one or more.")
  return rank - 1


def translate_softmax(ctx: LoweringContext, op: ir.Op) -> Value:
  """SOFTMAX over the last axis, scaled by `SoftmaxOptions.beta`.

  By default (`SOFTMAX=guarded`), clamps the output with `maximum(y, 0.0)`
  (a mathematical identity on softmax probabilities) to prevent Apple
  `MPSGraph` from fusing `batch_matmul -> softmax -> batch_matmul` attention
  blocks into its internal SDPA op, which fails ANE import (`Failed to import
  MPS module`) and leaks `MPSTemporaryNDArray` / `IOAccelerator` buffers on
  GPU on macOS 27.2.1 / Xcode 27.2. Use `SOFTMAX=primitive` to emit a bare
  `softmax`.

  Args:
    ctx: The lowering context.
    op: The `SOFTMAX` operator.

  Returns:
    The lowered `SOFTMAX` result.
  """
  value = _float_input(ctx, op)
  beta = float(getattr(common.options_of(op), "beta", 1.0))
  axis = _last_axis(ctx, op, value)
  if beta != 1.0:
    value = ca.broadcasting_mul(value, common.scalar_like(value, beta))
  result = ca.softmax(value, np.array(axis, dtype=np.int32))
  if ctx.options.lowering("SOFTMAX") == "guarded":
    result = ca.broadcasting_maximum(result, common.scalar_like(result, 0.0))
  return result


def translate_l2_normalization(ctx: LoweringContext, op: ir.Op) -> Value:
  """L2_NORMALIZATION over the last axis.

  Computes `x / max(sqrt(sum(x^2)), 1e-6)` like TFLite's reference kernel.
  TFLite's kernel fails to prepare when `fused_activation_function` is set, so
  such a model is rejected (the registration claims the activation so that
  `lowering` does not apply it).

  Args:
    ctx: The lowering context.
    op: The `L2_NORMALIZATION` operator.

  Returns:
    The L2-normalized value.

  Raises:
    UnsupportedConfigurationError: If a fused activation is declared.
  """
  value = _float_input(ctx, op)
  common.reject_activation(
      ctx, op, "L2_NORMALIZATION (TFLite's kernel rejects it too)"
  )
  axis = _last_axis(ctx, op, value)
  sum_of_squares = ca.reduce_sum(
      ca.broadcasting_mul(value, value), common.int32_vector([axis])
  )
  norm = ca.broadcasting_maximum(
      ca.sqrt(sum_of_squares),
      common.scalar_like(value, L2_NORMALIZATION_EPSILON),
  )
  return ca.broadcasting_divide(value, norm)


# -------------------------------------------------------------------- CAST


def translate_cast(ctx: LoweringContext, op: ir.Op) -> Value:
  """CAST between plain (unquantized) element types.

  `CastOptions` only mirror the tensor types and are not consulted, as in
  TFLite's kernel. Floating-to-integer casts truncate toward zero. A cast to
  the operand's own type is the identity.

  Args:
    ctx: The lowering context.
    op: The `CAST` operator.

  Returns:
    The cast value.
  """
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  return common.cast_to(ctx.value(x), ElementType(out.element_type))


# ------------------------------------------------------------- comparisons


def _comparison(
    ctx: LoweringContext,
    op: ir.Op,
    fn: _BinaryFn,
    *,
    allow_bool: bool = False,
) -> Value:
  """Lowers a broadcasting comparison producing a boolean tensor.

  Integer operands are compared in their common (widest) integer type, so a
  constant narrowed by the precision pass compares like the original.

  Args:
    ctx: The lowering context.
    op: The comparison operator.
    fn: Binary comparison builder taking two same-typed values.
    allow_bool: Whether boolean operands are accepted.

  Returns:
    The boolean comparison result.
  """
  name = ctx.op_name(op)
  lhs, rhs = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_type(name, out, (ElementType.BOOL,), "output")
  if common.is_integer(lhs) and common.is_integer(rhs):
    element_type = common.widest_integer_type(name, [lhs, rhs])
    return fn(
        common.widened(ctx, op, lhs, element_type),
        common.widened(ctx, op, rhs, element_type),
    )
  common.require_same_type(name, [lhs, rhs])
  if not allow_bool and not common.is_floating(lhs):
    raise UnsupportedConfigurationError(
        f"{name} on {common.type_name(lhs)} tensors is not supported."
    )
  return fn(ctx.value(lhs), ctx.value(rhs))


def _greater_equal(lhs: Value, rhs: Value) -> Value:
  """`lhs >= rhs` (IEEE-754 NaN-safe for floating-point operands)."""
  if dtypes.is_floating_dtype(coreai_adapter.dtype_of(lhs)):
    return ca.broadcasting_or(
        ca.broadcasting_greater(lhs, rhs),
        ca.broadcasting_equal(lhs, rhs),
    )
  return ca.not_(ca.broadcasting_greater(rhs, lhs))


def translate_equal(ctx: LoweringContext, op: ir.Op) -> Value:
  """EQUAL."""
  return _comparison(ctx, op, ca.broadcasting_equal, allow_bool=True)


def translate_not_equal(ctx: LoweringContext, op: ir.Op) -> Value:
  """NOT_EQUAL."""
  return _comparison(ctx, op, ca.broadcasting_not_equal, allow_bool=True)


def translate_greater(ctx: LoweringContext, op: ir.Op) -> Value:
  """GREATER: `lhs > rhs`."""
  return _comparison(ctx, op, ca.broadcasting_greater)


def translate_less(ctx: LoweringContext, op: ir.Op) -> Value:
  """LESS: `lhs < rhs`, emitted as `rhs > lhs`."""
  return _comparison(
      ctx, op, lambda lhs, rhs: ca.broadcasting_greater(rhs, lhs)
  )


def translate_greater_equal(ctx: LoweringContext, op: ir.Op) -> Value:
  """GREATER_EQUAL: `lhs >= rhs`."""
  return _comparison(ctx, op, _greater_equal)


def translate_less_equal(ctx: LoweringContext, op: ir.Op) -> Value:
  """LESS_EQUAL: `lhs <= rhs`, emitted as `rhs >= lhs`."""
  return _comparison(ctx, op, lambda lhs, rhs: _greater_equal(rhs, lhs))


# ------------------------------------------------------------ logical ops


def _logical_binary(ctx: LoweringContext, op: ir.Op, fn: _BinaryFn) -> Value:
  """Lowers a broadcasting boolean binary operator."""
  name = ctx.op_name(op)
  lhs, rhs = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type(name, [lhs, rhs, out])
  common.require_type(name, out, (ElementType.BOOL,), "operand")
  return fn(ctx.value(lhs), ctx.value(rhs))


def translate_logical_and(ctx: LoweringContext, op: ir.Op) -> Value:
  """LOGICAL_AND: `lhs and rhs` with broadcasting."""
  return _logical_binary(ctx, op, ca.broadcasting_and)


def translate_logical_or(ctx: LoweringContext, op: ir.Op) -> Value:
  """LOGICAL_OR: `lhs or rhs` with broadcasting."""
  return _logical_binary(ctx, op, ca.broadcasting_or)


def translate_logical_not(ctx: LoweringContext, op: ir.Op) -> Value:
  """LOGICAL_NOT: `not x`."""
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  common.require_same_type("LOGICAL_NOT", [x, out])
  common.require_type("LOGICAL_NOT", out, (ElementType.BOOL,), "operand")
  return ca.not_(ctx.value(x))


# ------------------------------------------------------------------ SELECT


def _select_operands(
    ctx: LoweringContext, op: ir.Op
) -> tuple[ir.Tensor, ir.Tensor, ir.Tensor, ir.Tensor]:
  """Validates SELECT / SELECT_V2 operand types; returns the tensors."""
  name = ctx.op_name(op)
  condition, on_true, on_false = common.check_inputs(ctx, op, 3)
  out = common.single_output(ctx, op)
  common.require_type(name, condition, (ElementType.BOOL,), "condition")
  if not common.is_integer(out):
    common.require_same_type(name, [on_true, on_false, out])
  return condition, on_true, on_false, out


def _select_values(
    ctx: LoweringContext,
    op: ir.Op,
    on_true: ir.Tensor,
    on_false: ir.Tensor,
    out: ir.Tensor,
) -> tuple[Value, Value]:
  """The selected values; narrowed integer branches widen to the result."""
  if not common.is_integer(out):
    return ctx.value(on_true), ctx.value(on_false)
  element_type = ElementType(out.element_type)
  return (
      common.widened(ctx, op, on_true, element_type),
      common.widened(ctx, op, on_false, element_type),
  )


def translate_select(ctx: LoweringContext, op: ir.Op) -> Value:
  """SELECT: a scalar condition, one of the values' shape, or a first-axis one.

  Unlike SELECT_V2, TFLite's SELECT does not broadcast: the two values have
  one shape and the condition is a scalar choosing between them, has that
  shape too, or is a vector selecting whole slices along the first axis.

  Args:
    ctx: The lowering context.
    op: The `SELECT` operator.

  Returns:
    The selected value.
  """
  condition, on_true, on_false, out = _select_operands(ctx, op)
  value_shape = common.shape(on_true)
  condition_shape = common.shape(condition)
  if common.shape(on_false) != value_shape:
    raise ValueError(
        f"SELECT: the values must have one shape, got {list(value_shape)} and"
        f" {list(common.shape(on_false))}; use SELECT_V2 to broadcast."
    )
  condition_value = ctx.value(condition)
  if condition_shape != value_shape:
    if condition_shape and (
        len(condition_shape) != 1
        or not value_shape
        or (condition_shape[0] != value_shape[0])
    ):
      raise ValueError(
          f"SELECT: condition shape {list(condition_shape)} must be a scalar,"
          f" equal the value shape {list(value_shape)} or be a vector over"
          " its first axis; use SELECT_V2 to broadcast."
      )
    leading = condition_shape[0] if condition_shape else 1
    condition_value = common.reshape(
        condition_value, [leading] + [1] * (len(value_shape) - 1)
    )
  return ca.broadcasting_where(
      condition_value, *_select_values(ctx, op, on_true, on_false, out)
  )


def translate_select_v2(ctx: LoweringContext, op: ir.Op) -> Value:
  """SELECT_V2: fully broadcasting selection."""
  condition, on_true, on_false, out = _select_operands(ctx, op)
  return ca.broadcasting_where(
      ctx.value(condition), *_select_values(ctx, op, on_true, on_false, out)
  )


# ---------------------------------------------------------------- registry

# Integer operands the precision pass may narrow (to INT16 under FP16).
_BINARY_NARROWABLE = (0, 1)
_SELECT_NARROWABLE = (1, 2)


def _agnostic(
    translator: common.Translator,
    *,
    narrowable_inputs: Sequence[int] = (),
    precision_sensitive_inputs: Sequence[int] = (),
) -> OpRegistration:
  """Registration for an operator applied elementwise over all inputs."""
  return common.register(
      translator,
      layout_class=LayoutClass.AGNOSTIC,
      narrowable_inputs=narrowable_inputs,
      precision_sensitive_inputs=precision_sensitive_inputs,
  )


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "ADD": _agnostic(translate_add, narrowable_inputs=_BINARY_NARROWABLE),
    "SUB": _agnostic(translate_sub, narrowable_inputs=_BINARY_NARROWABLE),
    "MUL": _agnostic(translate_mul, narrowable_inputs=_BINARY_NARROWABLE),
    "DIV": _agnostic(translate_div, narrowable_inputs=_BINARY_NARROWABLE),
    "POW": _agnostic(translate_pow),
    "SQUARED_DIFFERENCE": _agnostic(
        translate_squared_difference, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "MAXIMUM": _agnostic(
        translate_maximum, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "MINIMUM": _agnostic(
        translate_minimum, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "FLOOR_DIV": _agnostic(
        translate_floor_div, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "FLOOR_MOD": _agnostic(
        translate_floor_mod, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "RELU": _agnostic(translate_relu),
    "RELU_0_TO_1": _agnostic(translate_relu_0_to_1),
    "LEAKY_RELU": _agnostic(translate_leaky_relu),
    "ELU": _agnostic(translate_elu),
    "LOGISTIC": _agnostic(translate_logistic),
    "TANH": _agnostic(translate_tanh),
    "GELU": _agnostic(translate_gelu),
    "HARD_SWISH": _agnostic(translate_hard_swish),
    "EXP": _agnostic(translate_exp),
    "LOG": _agnostic(translate_log),
    "SQRT": _agnostic(translate_sqrt),
    "ABS": _agnostic(translate_abs),
    "SIGN": _agnostic(translate_sign),
    "RSQRT": _agnostic(translate_rsqrt, precision_sensitive_inputs=(0,)),
    # Angles (e.g. rotary-embedding phases) must not be rounded to float16.
    "COS": _agnostic(translate_cos, precision_sensitive_inputs=(0,)),
    "SIN": _agnostic(translate_sin, precision_sensitive_inputs=(0,)),
    "CAST": _agnostic(translate_cast),
    "EQUAL": _agnostic(translate_equal, narrowable_inputs=_BINARY_NARROWABLE),
    "NOT_EQUAL": _agnostic(
        translate_not_equal, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "GREATER": _agnostic(
        translate_greater, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "LESS": _agnostic(translate_less, narrowable_inputs=_BINARY_NARROWABLE),
    "GREATER_EQUAL": _agnostic(
        translate_greater_equal, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "LESS_EQUAL": _agnostic(
        translate_less_equal, narrowable_inputs=_BINARY_NARROWABLE
    ),
    "LOGICAL_AND": _agnostic(translate_logical_and),
    "LOGICAL_OR": _agnostic(translate_logical_or),
    "LOGICAL_NOT": _agnostic(translate_logical_not),
    "SELECT_V2": _agnostic(
        translate_select_v2, narrowable_inputs=_SELECT_NARROWABLE
    ),
    # A vector condition indexes the first axis, which is not how AGNOSTIC
    # operands broadcast (trailing-aligned).
    "SELECT": common.register(
        translate_select,
        layout_class=LayoutClass.OPAQUE,
        narrowable_inputs=_SELECT_NARROWABLE,
    ),
    # The normalized axis is implicit (the last one).
    "SOFTMAX": common.register(
        translate_softmax, layout_class=LayoutClass.OPAQUE
    ),
    # Claims the fused activation so the translator can reject it, as TFLite
    # does.
    "L2_NORMALIZATION": common.register(
        translate_l2_normalization,
        layout_class=LayoutClass.OPAQUE,
        handles_fused_activation=True,
        precision_sensitive_inputs=(0,),
    ),
}
