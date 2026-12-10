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

"""Composite inlining pass for `STABLEHLO_COMPOSITE` operators.

`composite_pass` runs first in `default_transforms()` (before pattern
rewrites, precision, and layout planning). For each `STABLEHLO_COMPOSITE`
operator in a compute subgraph, it decides whether to keep the composite for
dedicated lowering (such as `STABLEHLO_COMPOSITE:odml.rms_norm`) or inline its
decomposition subgraph in place:

1.  Explicit decomposition lowering:
    `options.lowerings.get(name) == "decomposition"`.
2.  Non-standard `odml.rms_norm` decomposition body: issues a `LoweringWarning`
    and falls back to inlining the decomposition subgraph.
3.  Unregistered composite (`registry.lookup(registry, op) is None`) with a
    valid `decompositionSubgraphIndex`: inlines the decomposition subgraph so
    existing primitive translators lower the expanded operators. If the
    decomposition index is missing or out of range, the composite operator is
    left untouched so `lower_subgraph` raises `UnsupportedOpError`.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import warnings

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir

OpCode = ir.OpCode

RMS_NORM = f"{registry_lib.COMPOSITE_PREFIX}odml.rms_norm"
"""Qualified registry key for `odml.rms_norm` composites."""

MAX_INLINE_DEPTH = 8
"""Maximum nesting depth of inlined `STABLEHLO_COMPOSITE` operators."""

_ALLOWED_RMS_NORM_OPS = frozenset({
    OpCode.MUL,
    OpCode.DIV,
    OpCode.POW,
    OpCode.MEAN,
    OpCode.SUM,
    OpCode.ADD,
    OpCode.RSQRT,
    OpCode.RESHAPE,
    OpCode.CAST,
    OpCode.DEQUANTIZE,
})

# Value-preserving operators an `odml.rms_norm` decomposition may route its
# tensors through (dtype changes, quantized weights, broadcast reshapes).
_RMS_NORM_PASSTHROUGH_OPS = frozenset({
    OpCode.RESHAPE,
    OpCode.CAST,
    OpCode.DEQUANTIZE,
})


def _clone_quantization(
    quantization: ir.Quantization,
    clone_tensor: Callable[[ir.Tensor], ir.Tensor],
) -> ir.Quantization:
  """Clones `quantization`, remapping block-wise parameter tensors."""
  if quantization is None:
    return None
  if isinstance(
      quantization, (ir.PerTensorQuantization, ir.PerChannelQuantization)
  ):
    return quantization
  if isinstance(quantization, ir.BlockWiseQuantization):
    scales = clone_tensor(quantization.scales)
    zero_points = (
        None
        if quantization.zero_points is None
        else clone_tensor(quantization.zero_points)
    )
    return ir.BlockWiseQuantization(
        scales=scales,
        zero_points=zero_points,
        block_size=quantization.block_size,
    )
  raise TypeError(f"Unsupported quantization {type(quantization).__name__}.")


def inline_composite(
    subgraph: ir.Subgraph, op: ir.Op, decomp: ir.Subgraph
) -> None:
  """Inlines decomposition subgraph `decomp` in place of composite `op`.

  Args:
    subgraph: The caller subgraph owning `op`.
    op: The `STABLEHLO_COMPOSITE` operator to replace.
    decomp: The referenced decomposition subgraph.

  Raises:
    ValueError: If the input or output arity of `op` and `decomp` differ.
  """
  op_inputs = list(op.inputs)
  op_outputs = list(op.outputs)
  decomp_inputs = list(decomp.inputs)
  decomp_outputs = list(decomp.outputs)
  if len(op_inputs) != len(decomp_inputs) or len(op_outputs) != len(
      decomp_outputs
  ):
    raise ValueError(
        f"Composite {registry_lib.op_name(op)} at index {op.index} has"
        f" ({len(op_inputs)} inputs, {len(op_outputs)} outputs), but"
        f" decomposition subgraph {decomp.index} has ({len(decomp_inputs)}"
        f" inputs, {len(decomp_outputs)} outputs)."
    )

  insert_index = op.index
  prefix = (
      op_outputs[0].name
      if op_outputs and op_outputs[0].name
      else f"composite_{insert_index}"
  )
  tensor_map: dict[ir.Tensor, ir.Tensor] = dict(zip(decomp_inputs, op_inputs))

  for d_out, c_out in zip(decomp_outputs, op_outputs):
    if (
        d_out not in tensor_map
        and not d_out.is_constant
        and d_out.defining_op is not None
    ):
      tensor_map[d_out] = c_out

  def _clone_tensor(tensor: ir.Tensor) -> ir.Tensor:
    existing = tensor_map.get(tensor)
    if existing is not None:
      return existing
    quantization = _clone_quantization(tensor.quantization, _clone_tensor)
    shape = tensor.shape if tensor.shape is not None else ()
    name = f"{prefix}/{tensor.name}" if tensor.name else prefix
    weights = tensor.weights if tensor.is_constant else None
    cloned = subgraph.add_tensor(
        shape=shape,
        element_type=tensor.element_type,
        name=name,
        quantization=quantization,
        weights=weights,
    )
    tensor_map[tensor] = cloned
    return cloned

  subgraph.remove_op(op)

  for offset, d_op in enumerate(decomp.ops):
    inputs = [_clone_tensor(t) for t in d_op.inputs]
    outputs = [_clone_tensor(t) for t in d_op.outputs]
    subgraph.add_op(
        d_op.code,
        inputs,
        outputs,
        index=insert_index + offset,
        custom_code=d_op.custom_code,
        custom_options=d_op.custom_options or None,
        builtin_options=d_op.builtin_options,
    )

  for d_out, c_out in zip(decomp_outputs, op_outputs):
    mapped = _clone_tensor(d_out)
    if mapped != c_out:
      subgraph.replace_all_uses(c_out, mapped)
      ir_utils.remove_if_dead(c_out)


def _rms_norm_source(tensor: ir.Tensor) -> ir.Tensor:
  """Follows `tensor` back through `_RMS_NORM_PASSTHROUGH_OPS` producers."""
  while True:
    producer = tensor.defining_op
    if (
        producer is None
        or producer.code not in _RMS_NORM_PASSTHROUGH_OPS
        or not producer.inputs
    ):
      return tensor
    tensor = producer.inputs[0]


def _has_fused_activation(op: ir.Op) -> bool:
  """Whether a `MUL` or `ADD` operator has a fused activation."""
  activation = getattr(op.builtin_options, "fusedActivationFunction", 0)
  return bool(activation)


def _constant_values(tensor: ir.Tensor) -> np.ndarray | None:
  """The values of a constant `tensor` (through passthroughs), or `None`."""
  source = _rms_norm_source(tensor)
  if not source.is_constant or ir_utils.is_quantized(source):
    return None
  return ir_utils.constant_array(source).reshape(-1)


def _is_scalar_constant(tensor: ir.Tensor, value: float | None = None) -> bool:
  """Whether `tensor` is a one-element constant (equal to `value` if given)."""
  values = _constant_values(tensor)
  if values is None or values.size != 1:
    return False
  return value is None or float(values[0]) == value


def _is_scalar_close(tensor: ir.Tensor, expected: float) -> bool:
  """Whether `tensor` is a one-element float constant close to `expected`."""
  source = _rms_norm_source(tensor)
  if (
      not source.is_constant
      or ir_utils.is_quantized(source)
      or source.element_type not in ir_utils.FLOAT_TYPES
  ):
    return False
  values = ir_utils.constant_array(source).reshape(-1)
  if values.size != 1:
    return False
  val = float(values[0])
  if not math.isfinite(val):
    return False
  if source.element_type == ir.ElementType.FLOAT16:
    return val == float(np.float16(expected))
  return math.isclose(val, expected, rel_tol=1e-5, abs_tol=0.0)


def _match_rms_norm_variance_reduction(
    variance: ir.Tensor,
    means: list[ir.Op],
    sums: list[ir.Op],
    divs: list[ir.Op],
    x: ir.Tensor,
    rsqrt_op: ir.Op,
) -> ir.Op | None:
  """Returns the `MEAN` or scaled `SUM` producing `variance`, or `None`."""
  if means:
    if divs or variance.defining_op != means[0]:
      return None
    return means[0]

  (sum_op,) = sums
  if len(sum_op.inputs) != 2:
    return None
  in_shape = sum_op.inputs[0].shape or x.shape
  if not in_shape or in_shape[-1] <= 0:
    return None
  last_dim = int(in_shape[-1])
  scale_op = variance.defining_op
  if (
      scale_op is None
      or len(scale_op.inputs) != 2
      or _has_fused_activation(scale_op)
  ):
    return None
  lhs, rhs = scale_op.inputs
  if scale_op.code == OpCode.MUL:
    if divs:
      return None
    if _rms_norm_source(lhs).defining_op == sum_op and _is_scalar_close(
        rhs, 1.0 / last_dim
    ):
      pass
    elif _rms_norm_source(rhs).defining_op == sum_op and _is_scalar_close(
        lhs, 1.0 / last_dim
    ):
      pass
    else:
      return None
  elif scale_op.code == OpCode.DIV:
    if len(divs) != 1 or scale_op != divs[0]:
      return None
    if not (
        _rms_norm_source(lhs).defining_op == sum_op
        and _is_scalar_close(rhs, float(last_dim))
    ):
      return None
  else:
    return None

  keep_dims = bool(getattr(sum_op.builtin_options, "keepDims", False))
  if not keep_dims and len(in_shape) > 1:
    expected_var_shape = (*in_shape[:-1], 1)
    rsqrt_out = rsqrt_op.outputs[0]
    has_trailing_unit = rsqrt_out.shape == expected_var_shape or any(
        user.code == OpCode.RESHAPE
        and bool(user.outputs)
        and user.outputs[0].shape == expected_var_shape
        for user, _ in rsqrt_out.users
    )
    if not has_trailing_unit:
      return None
  return sum_op


def _product_factors(tensor: ir.Tensor, factors: list[ir.Tensor]) -> None:
  """Appends the factors of the `MUL` tree that computes `tensor`."""
  source = _rms_norm_source(tensor)
  producer = source.defining_op
  if (
      producer is not None
      and producer.code == OpCode.MUL
      and len(producer.inputs) == 2
      and not _has_fused_activation(producer)
  ):
    for operand in producer.inputs:
      _product_factors(operand, factors)
  else:
    factors.append(source)


def _is_supported_rms_norm_decomposition(decomp: ir.Subgraph) -> bool:
  """Whether `decomp` computes standard `x * rsqrt(mean(x^2, -1) + eps) * scale`.

  This is the computation `ops.composite.translate_rms_norm` lowers, so any
  other body (a unit offset `(1 + scale)`, a bias, an extra factor...) must be
  inlined instead. The check is structural:

  *   the output is a product of exactly `x`, `rsqrt(...)` and `scale` (in any
      `MUL` order; constant all-ones factors are ignored);
  *   the `RSQRT` reads `mean(square(x)) [+ eps]`, where `square(x)` is
      `MUL(x, x)` or `POW(x, 2)`, `mean(...)` is either `MEAN(..., -1)` or
      `SUM(..., -1) * (1 / D)` / `SUM(..., -1) / D` over the last axis of size
      `D`, and `eps` is a one-element constant;
  *   there is exactly one reduction (`MEAN` or `SUM`) and one `RSQRT`, and at
      most one `ADD` (the `eps` addition), so `scale` and `x` feed no other
      addition.

  Tensors may pass through `RESHAPE`, `CAST` and `DEQUANTIZE` anywhere along
  these paths (e.g. `CAST(x)` to FLOAT32, a `DEQUANTIZE`d INT8 `scale`).

  Args:
    decomp: The decomposition subgraph of an `odml.rms_norm` composite.

  Returns:
    True if `decomp` is the standard RMSNorm computation.
  """
  if len(decomp.inputs) != 2 or len(decomp.outputs) != 1:
    return False
  x, scale = decomp.inputs
  out = decomp.outputs[0]
  if not x.users or not scale.users or out.defining_op is None:
    return False
  ops = decomp.ops
  if not ops or any(op.code not in _ALLOWED_RMS_NORM_OPS for op in ops):
    return False
  by_code: dict[OpCode, list[ir.Op]] = {}
  for op in ops:
    by_code.setdefault(op.code, []).append(op)
  means = by_code.get(OpCode.MEAN, [])
  sums = by_code.get(OpCode.SUM, [])
  divs = by_code.get(OpCode.DIV, [])
  rsqrts = by_code.get(OpCode.RSQRT, [])
  adds = by_code.get(OpCode.ADD, [])
  if (
      len(means) + len(sums) != 1
      or len(rsqrts) != 1
      or len(adds) > 1
      or len(divs) > 1
  ):
    return False
  (rsqrt_op,) = rsqrts

  # out = x * rsqrt(...) * scale.
  factors: list[ir.Tensor] = []
  _product_factors(out, factors)
  roles = []
  for factor in factors:
    if factor == x:
      roles.append("x")
    elif factor == scale:
      roles.append("scale")
    elif factor.defining_op == rsqrt_op:
      roles.append("rsqrt")
    else:
      values = _constant_values(factor)
      if values is None or values.size == 0 or not np.all(values == 1):
        return False
  if sorted(roles) != ["rsqrt", "scale", "x"]:
    return False

  # rsqrt(mean(...) [+ eps]).
  variance = _rms_norm_source(rsqrt_op.inputs[0])
  if adds:
    (add_op,) = adds
    if variance.defining_op != add_op or _has_fused_activation(add_op):
      return False
    if len(add_op.inputs) != 2:
      return False
    lhs, rhs = add_op.inputs
    if _is_scalar_constant(rhs):
      variance = _rms_norm_source(lhs)
    elif _is_scalar_constant(lhs):
      variance = _rms_norm_source(rhs)
    else:
      return False
  reduce_op = _match_rms_norm_variance_reduction(
      variance, means, sums, divs, x, rsqrt_op
  )
  if reduce_op is None:
    return False

  # mean(square(x), last axis) or sum(square(x), last axis) / D.
  if len(reduce_op.inputs) != 2 or not reduce_op.inputs[1].is_constant:
    return False
  axes = [
      int(a) for a in ir_utils.constant_array(reduce_op.inputs[1]).reshape(-1)
  ]
  if len(axes) != 1:
    return False
  axis = axes[0]
  in_shape = reduce_op.inputs[0].shape or x.shape
  if in_shape is not None and len(in_shape) > 0:
    if axis not in (-1, len(in_shape) - 1):
      return False
  elif axis != -1:
    return False
  square_op = _rms_norm_source(reduce_op.inputs[0]).defining_op
  if square_op is None or len(square_op.inputs) != 2:
    return False
  base, other = square_op.inputs
  if _rms_norm_source(base) != x:
    return False
  if square_op.code == OpCode.MUL:
    return not _has_fused_activation(square_op) and _rms_norm_source(other) == x
  if square_op.code == OpCode.POW:
    return _is_scalar_constant(other, 2.0)
  return False


def _decomposition_subgraph(
    model: ir.Model, subgraph: ir.Subgraph, op: ir.Op
) -> ir.Subgraph | None:
  """Returns the valid decomposition subgraph referenced by `op`, or `None`."""
  opts = registry_lib.composite_options(op)
  if opts is None:
    return None
  index = getattr(opts, "decompositionSubgraphIndex", None)
  if index is None:
    return None
  index = int(index)
  subgraphs = model.subgraphs
  if not (0 <= index < len(subgraphs)) or index == subgraph.index:
    return None
  return subgraphs[index]


def _inline_decision(
    model: ir.Model,
    subgraph: ir.Subgraph,
    op: ir.Op,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
) -> tuple[ir.Subgraph | None, bool]:
  """Whether to inline composite `op`.

  Args:
    model: The model containing `subgraph` and decomposition subgraphs.
    subgraph: The subgraph containing `op`.
    op: The `STABLEHLO_COMPOSITE` operator to inspect.
    options: Compiler options (`lowerings`).
    registry: Operator registrations.

  Returns:
    The decomposition subgraph to inline in place of `op` (`None` to keep `op`
    or if `op` does not reference a valid decomposition subgraph), and whether
    that is because `op` is an `odml.rms_norm` composite with a non-standard
    decomposition.
  """
  decomp = _decomposition_subgraph(model, subgraph, op)
  if decomp is None:
    return None, False
  name = registry_lib.op_name(op)
  if options.lowerings.get(name) == "decomposition":
    return decomp, False
  if registry_lib.lookup(registry, op) is None:
    return decomp, False
  if name == RMS_NORM and not _is_supported_rms_norm_decomposition(decomp):
    return decomp, True
  return None, False


def composite_pass(
    model: ir.Model,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
) -> None:
  """Inlines `STABLEHLO_COMPOSITE` operators where required.

  Composites exposed by inlining are handled in the next round, up to
  `MAX_INLINE_DEPTH` rounds; composites still to inline after that (deeper
  nesting or cyclic decomposition references) are left in place with a
  `LoweringWarning`.

  Args:
    model: The model, modified in place.
    options: Compiler options (`lowerings`).
    registry: Operator registrations.
  """
  target_subgraphs = ir_utils.compute_subgraphs(model)
  any_inlined = False
  for _ in range(MAX_INLINE_DEPTH):
    inlined_in_round = False
    for subgraph in target_subgraphs:
      for op in list(subgraph.ops):
        if op.code != OpCode.STABLEHLO_COMPOSITE:
          continue
        decomp, non_standard = _inline_decision(
            model, subgraph, op, options, registry
        )
        if decomp is None:
          continue
        if non_standard:
          warnings.warn(
              f"Composite {registry_lib.op_name(op)} at op {op.index} of"
              f" subgraph {subgraph.name!r} has a non-standard decomposition"
              f" subgraph {decomp.index}; inlining decomposition instead of"
              " lowering as an rms_norm composite.",
              lowering.LoweringWarning,
              stacklevel=2,
          )
        inline_composite(subgraph, op, decomp)
        inlined_in_round = True
        any_inlined = True
    if not inlined_in_round:
      break
  else:
    remaining = []
    for subgraph in target_subgraphs:
      for op in subgraph.ops:
        if (
            op.code == OpCode.STABLEHLO_COMPOSITE
            and _inline_decision(model, subgraph, op, options, registry)[0]
            is not None
        ):
          remaining.append((subgraph.name, op.index))
    if remaining:
      warnings.warn(
          f"Composite inlining stopped after {MAX_INLINE_DEPTH} rounds"
          " (nesting too deep or cyclic decomposition subgraphs);"
          f" {len(remaining)} composite(s) left in place, first at op"
          f" {remaining[0][1]} of subgraph {remaining[0][0]!r}.",
          lowering.LoweringWarning,
          stacklevel=2,
      )
  if any_inlined:
    model.infer_shapes()
