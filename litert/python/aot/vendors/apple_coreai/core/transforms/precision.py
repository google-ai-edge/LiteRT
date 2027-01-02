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

r"""The precision pass: explicit dequantization, re-quantization and fp16.

`precision_pass` rewrites every subgraph of a model in place so that every
operator sees operand dtypes its translator supports directly (invariants
P1-P5 of the "CoreAI-lowering-ready" IR). It runs right after shape
inference and before the layout pass.

Quantization (always):

*   P1: a non-constant quantized tensor (integer element type with
    quantization parameters) is consumed only by natively quantized operators
    (`OpRegistration.natively_quantized`: `QUANTIZE`, `DEQUANTIZE` and
    `TRANSPOSE` in `core/ops`), by `DEQUANTIZE`, or by operators whose TFLite
    semantics read raw storage (`STORAGE_CONSUMERS`).
    Every other operator producing a quantized result now produces a float32
    tensor:

    -   `RequantizePolicy.PER_OP`: it is followed by `QUANTIZE` back to the
        original tensor, which consumers read through `DEQUANTIZE`: every
        TFLite re-quantization is emulated::

            x(int8) -> DEQUANTIZE -> ADD -> f32 -> QUANTIZE -> y(int8)
                                                       -> DEQUANTIZE -> ...

    -   `RequantizePolicy.BOUNDARY` (always in effect under `Precision.FP16`):
        consumers read the float32 tensor directly; `QUANTIZE` is only
        inserted where the storage type is needed (graph outputs, `DEQUANTIZE`
        and raw-storage consumers). Under `Precision.FP16` with
        `requantize=RequantizePolicy.PER_OP` on sub-byte QAT subgraphs,
        saturation bounds of bypassed quantized activations and stripped
        internal `QUANTIZE` -> `DEQUANTIZE` staircases are preserved via
        floating `MAXIMUM` / `MINIMUM` clamps.

    Graph ports keep their declared (quantized) dtype. Explicit `QUANTIZE` /
    `DEQUANTIZE` operators of the source model are kept.
*   P2: quantized constants (per-tensor, per-channel or block-wise; int8,
    int4, int2, ...) stay compressed: each one consumed by a float operator
    gets one shared explicit `DEQUANTIZE`. Nothing is dequantized offline.

Precision `Precision.FP16`:

*   P3: every float32 activation becomes float16 and float32 constants are
    re-encoded as float16, except for the protected operators
    (`protected_ops`), which compute in float32. Finite constants outside the
    float16 range are clamped to it and reported with a `PrecisionWarning`.
    Explicit `CAST`s sit at every float16 / float32 boundary, including
    float32 graph ports when `io_dtype=PRESERVE`. An operator asks for
    protection with `OpRegistration.precision_sensitive_inputs`; what is
    protected depends on the operator:

    -   P3a, angle cones (`SIN`, `COS` and every operator not named below):
        the operator and the backward cone producing the operand
        (`CONE_OPERATORS`, at most `MAX_CONE_DEPTH` deep, without fused
        activations). Rotary phases `position * inv_freq` exceed 2048, where
        the float16 spacing is 2 radians or more::

            pos(int32) -> CAST -> MUL(inv_freq) -> COS -> f32 -> CAST -> f16
                          \\-------- float32 cone --------/

    -   P3b, variance cones (`RSQRT`): when the operand is a statistic, i.e.
        computed only from `MEAN` / `SUM` reductions and constants by
        `_STATISTIC_OPERATORS`, the `RSQRT`, that arithmetic, the reductions
        and the squared terms they reduce (`SQUARED_DIFFERENCE(x, mean)`,
        `POW(d, 2)` or `MUL(d, d)`, with `d` optionally a centering
        `SUB(x, mean)`) compute in float32: squaring overflows float16 once
        `|x| > 256`. The reduced feature map `x` itself (e.g. the residual
        stream feeding an RMSNorm) is never part of the cone; it is `CAST` at
        the squared term::

            x -> POW(2) -> MEAN -> ADD(eps) -> RSQRT -> f32 -> MUL(x, .) -> ...
                 \\----------- float32 cone ----------/

        Measured on Apple Neural Engine hardware, float32 regions next to
        rank-reducing reductions break the `MPSGraph` ANE partitioning (at the
        squeeze / expand-dims boundaries), so a cone is only protected when
        float16 is unsafe: it contains a `SUM` (unnormalized), or a `MEAN`
        that keeps its rank (`keep_dims`) or reduces at least
        `MIN_FLOAT32_REDUCTION` elements into one. `RSQRT`s of other operands
        stay float16 (their operand is already rounded to float16), and so do
        `(1,)`-shaped ones (measured on hardware as well).
    -   P3c, forward normalization cones: from the protected reductions and
        `RSQRT`s, the cone follows the operators applying the statistic,
        e.g. `(x - mean) * rsqrt(var) * gamma + beta`: `MUL` / `DIV` / `SUB`
        with an operand that is the `RSQRT` (scaled by constants), and
        `MUL` / `DIV` / `SUB` / `ADD` whose operands all derive from the
        cone or are constants (for a centering `SUB(x, mean)`, `x` may also
        be a value the cone already reads). They must keep the rank of a
        non-constant operand (a broadcast to a higher rank leaves the cone).
        A `RESHAPE` on the way is protected only when a protected operator
        consumes it. The `RSQRT` of a near-zero variance overflows float16
        (`1 / sqrt(1e-12)`), and `x * s - mean * s` cancels catastrophically,
        so the normalized value stays float32 until it leaves the
        normalization: a standard LayerNorm or RMSNorm costs two `CAST`s,
        one into the cone and one out of it.
    -   P3d, `L2_NORMALIZATION`: only the operator, whose translator squares
        and sums its operand internally.
    -   P3e, `SUM` / `MEAN`: not protected by themselves (only inside a
        variance cone), for the ANE partitioning reason above. Instead, an
        unnormalized `SUM(x, axes)` scaled by a constant, as PyTorch exports
        global average pooling, is rewritten into a `MEAN` with the scale
        multiplied by the number `N` of reduced elements
        (`_rewrite_scaled_sum`): the float16 `SUM` of 112 x 112 activations
        overflows, the `MEAN` does not. Other `SUM`s compute in float16.

*   P4: `INT32` / `INT64` constants used only at `narrowable_inputs`
    positions and fitting `int16` are re-encoded as `INT16`.

The pass is idempotent: running it on its own output changes nothing.
"""

from __future__ import annotations

import warnings

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import fused_activation
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir

ElementType = ir.ElementType
OpCode = ir.OpCode
RequantizePolicy = options_lib.RequantizePolicy

CONE_OPERATORS = frozenset(
    {OpCode.CAST, OpCode.RESHAPE, OpCode.MUL, OpCode.CONCATENATION}
)
"""Operators of an angle cone (P3a): the arithmetic of angle prefixes."""

MAX_CONE_DEPTH = 8
"""Longest producer chain an angle cone follows."""

_REDUCTIONS = frozenset({OpCode.SUM, OpCode.MEAN})
"""Reductions: protected only inside a variance cone (P3b, P3e)."""

_STATISTIC_OPERATORS = frozenset({
    OpCode.ADD,
    OpCode.SUB,
    OpCode.MUL,
    OpCode.DIV,
    OpCode.POW,
    OpCode.SQUARED_DIFFERENCE,
    OpCode.RESHAPE,
    OpCode.SQRT,
})
"""Operators that turn statistics and constants into a statistic (P3b), e.g.
`ADD(MEAN(x * x), eps)` or `SUB(MEAN(x * x), MUL(m, m))`."""

_MAX_VARIANCE_CONE_DEPTH = 10
"""Longest producer chain a variance cone follows from `RSQRT`."""

MIN_FLOAT32_REDUCTION = 256
"""Reduced elements per result from which a rank-reducing `MEAN` in a variance
cone needs float32 (P3b)."""

_FORWARD_OPERATORS = frozenset(
    {OpCode.RESHAPE, OpCode.MUL, OpCode.DIV, OpCode.SUB, OpCode.ADD}
)
"""Operators a forward normalization cone (P3c) may consist of."""

STORAGE_CONSUMERS = frozenset({OpCode.CAST, OpCode.BITCAST})
"""Operators whose TFLite semantics read the raw storage of quantized operands
(`CAST` converts the stored integers, not the real values). They never get a
`DEQUANTIZE`; unless registered `natively_quantized`, lowering then rejects
them with a precise error instead of silently changing their meaning."""

PRECISION_CONVERTERS = frozenset(
    {OpCode.CAST, OpCode.DEQUANTIZE, OpCode.QUANTIZE}
)
"""Operators whose translators accept any floating input dtype."""

NARROWABLE_TYPES = frozenset({ElementType.INT32, ElementType.INT64})
"""Integer constant types that may be narrowed under `Precision.FP16`."""

NARROW_TYPE = ElementType.INT16
"""The type narrowed integer constants are re-encoded in."""

_FLOAT32 = ElementType.FLOAT32
_FLOAT16 = ElementType.FLOAT16
_WIDE_FLOATS = frozenset({ElementType.FLOAT32, ElementType.FLOAT64})
_AXIS_TYPES = frozenset(
    {ElementType.INT16, ElementType.INT32, ElementType.INT64}
)
_SUB_BYTE_TYPES = frozenset({ElementType.INT2, ElementType.INT4})
_STORAGE_LIMITS: dict[ElementType, tuple[int, int]] = {
    ElementType.INT2: (-2, 1),
    ElementType.INT4: (-8, 7),
    ElementType.UINT4: (0, 15),
    ElementType.INT8: (-128, 127),
    ElementType.UINT8: (0, 255),
    ElementType.INT16: (-32768, 32767),
    ElementType.UINT16: (0, 65535),
}
_SAME_SCALE_DATA_MOVEMENT_OPS = frozenset({
    OpCode.RESHAPE,
    OpCode.SLICE,
    OpCode.CONCATENATION,
    OpCode.PAD,
    OpCode.TRANSPOSE,
    OpCode.SQUEEZE,
    OpCode.EXPAND_DIMS,
})
_FLOAT16_MAX = float(np.finfo(np.float16).max)


class PrecisionWarning(UserWarning):
  """A compile-time warning about a value changed by `Precision.FP16`."""


def _overflows_float16(array: np.ndarray) -> bool:
  """Whether `array` holds finite values outside the float16 range."""
  return bool(np.any(np.isfinite(array) & (np.abs(array) > _FLOAT16_MAX)))


def _to_float16(array: np.ndarray) -> np.ndarray:
  """Converts a float array to float16, clamping finite values into range."""
  clamped = np.where(
      np.isfinite(array), np.clip(array, -_FLOAT16_MAX, _FLOAT16_MAX), array
  )
  return clamped.astype(np.float16)


def precision_pass(
    model: ir.Model,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
) -> None:
  """Makes quantization and activation precision explicit in `model`.

  A `pipeline.Transform`; runs after shape inference, before the layout pass.

  Args:
    model: The model, modified in place.
    options: Compiler options (`precision`, `io_dtype`, `requantize`).
    registry: Operator registrations (precision traits).
  """
  for subgraph in ir_utils.compute_subgraphs(model):
    preserve_qat = (
        options.fp16_activation
        and options.requantize is RequantizePolicy.PER_OP
        and _has_sub_byte_qat(subgraph)
    )
    same_scale_ops = (
        _same_scale_data_movement_ops(subgraph) if preserve_qat else set()
    )
    qat_bounds: dict[ir.Tensor, tuple[np.ndarray, np.ndarray]] = {}
    _Quantization(
        subgraph,
        options,
        registry,
        same_scale_ops=same_scale_ops,
        qat_bounds=qat_bounds if preserve_qat else None,
    ).run()
    if options.fp16_activation:
      protected = protected_ops(subgraph, registry, io_dtype=options.io_dtype)
      _rewrite_scaled_sums(subgraph, protected)
      _Fp16(subgraph, options, registry, protected).run()
      _narrow_constants(subgraph, registry)
      _strip_redundant_qdq(
          subgraph,
          qat_bounds=qat_bounds if preserve_qat else None,
          same_scale_ops=same_scale_ops,
          strip_port_qdq=preserve_qat,
      )
      if qat_bounds:
        _insert_qat_clamps(subgraph, qat_bounds)
      _sink_preamble_conversions(subgraph)


def fits_narrow(array: np.ndarray) -> bool:
  """Whether every value of a non-empty integer array fits `int16`."""
  if array.size == 0:
    return False
  limits = np.iinfo(np.int16)
  return bool(array.min() >= limits.min and array.max() <= limits.max)


# ------------------------------------------------------- protected operators


def protected_ops(
    subgraph: ir.Subgraph,
    registry: registry_lib.OpRegistry,
    io_dtype: options_lib.IoDType = options_lib.IoDType.PRESERVE,
) -> set[ir.Op]:
  """The operators that compute in float32 under `Precision.FP16` (P3a-P3d).

  Args:
    subgraph: The subgraph.
    registry: Operator registrations.
    io_dtype: Public port dtype policy.

  Returns:
    The protected operators.
  """
  protected: set[ir.Op] = set()
  for op in subgraph.ops:
    registration = registry_lib.lookup(registry, op)
    if registration is None:
      continue
    inputs = op.inputs
    for position in registration.precision_sensitive_inputs:
      if position >= len(inputs):
        continue
      operand = inputs[position]
      if operand.element_type not in _WIDE_FLOATS:
        continue
      if op.code in _REDUCTIONS:
        continue
      if op.code == OpCode.RSQRT:
        protected |= _variance_cone(op, operand)
      elif op.code == OpCode.L2_NORMALIZATION:
        protected.add(op)
      else:
        protected |= _angle_cone(operand)
        protected.add(op)
  _ForwardNormCone(protected).extend(subgraph)
  # Keep TOPK_V2 and its post-topk sampling arithmetic (e.g. temperature
  # scaling, Gumbel noise addition, and ARG_MAX) in float32 so `ca.argsort` +
  # `ca.gather_along_axis` + `ca.argmax` stay together outside ANE regions
  # while preserving exact float32 logit ranking for autoregressive sampling.
  sampler_tensors: set[ir.Tensor] = set()
  for op in subgraph.ops:
    if (
        op.code == OpCode.TOPK_V2
        and op.inputs
        and _is_static(op.inputs[0])
        and op.inputs[0].element_type in _WIDE_FLOATS
    ):
      protected.add(op)
      if op.outputs and op.outputs[0].element_type in _WIDE_FLOATS:
        sampler_tensors.add(op.outputs[0])
  if sampler_tensors:
    candidate_producers: dict[ir.Tensor, ir.Op] = {}
    arg_max_ops: list[ir.Op] = []
    for op in subgraph.ops:
      if op.code in (OpCode.MUL, OpCode.ADD, OpCode.SUB, OpCode.DIV):
        if (
            any(t in sampler_tensors for t in op.inputs)
            and len(op.outputs) == 1
        ):
          if (
              _is_static(op.outputs[0])
              and op.outputs[0].element_type in _WIDE_FLOATS
          ):
            sampler_tensors.add(op.outputs[0])
            candidate_producers[op.outputs[0]] = op
      elif (
          op.code == OpCode.ARG_MAX
          and op.inputs
          and op.inputs[0] in sampler_tensors
      ):
        arg_max_ops.append(op)
    pending: list[ir.Tensor] = []
    for op in arg_max_ops:
      protected.add(op)
      pending.append(op.inputs[0])
    visited: set[ir.Tensor] = set()
    while pending:
      tensor = pending.pop()
      if tensor in visited:
        continue
      visited.add(tensor)
      producer = candidate_producers.get(tensor)
      if producer is None:
        continue
      protected.add(producer)
      pending.extend(producer.inputs)
  # Wide output-port concatenations (e.g. stacking 18 depth-step embeddings)
  # run in float32 directly at the graph boundary so ANE does not have to keep
  # every input tensor live across an entire ANE region only to immediately
  # widen the result for the float32 output port. Only protect under
  # `IoDType.PRESERVE`: under `IoDType.FP16` the output port is float16, so
  # protecting the concat would add redundant casts and break idempotency.
  if io_dtype is options_lib.IoDType.PRESERVE:
    subgraph_outputs = set(subgraph.outputs)
    for op in subgraph.ops:
      if (
          op.code == OpCode.CONCATENATION
          and len(op.inputs) >= 8
          and len(op.outputs) == 1
          and op.outputs[0] in subgraph_outputs
          and op.outputs[0].element_type in _WIDE_FLOATS
      ):
        protected.add(op)
  return protected


def _eligible_cone_op(op: ir.Op) -> bool:
  """Whether `op` has one static float output and no fused activation."""
  return (
      fused_activation.fused_activation_of(op)
      == fused_activation.Activation.NONE
      and len(op.outputs) == 1
      and _is_static(op.outputs[0])
      and op.outputs[0].element_type in _WIDE_FLOATS
  )


def _producer(tensor: ir.Tensor) -> ir.Op | None:
  """The eligible (`_eligible_cone_op`) producer of a computed tensor."""
  if tensor.is_constant or tensor.is_subgraph_input:
    return None
  op = tensor.defining_op
  if op is None or not _eligible_cone_op(op):
    return None
  return op


def _angle_cone(seed: ir.Tensor) -> set[ir.Op]:
  """P3a: the `CONE_OPERATORS` producing `seed`, `MAX_CONE_DEPTH` deep."""
  cone: set[ir.Op] = set()
  visited: set[ir.Tensor] = set()
  pending = [(seed, 0)]
  while pending:
    tensor, depth = pending.pop()
    if tensor in visited or depth >= MAX_CONE_DEPTH:
      continue
    visited.add(tensor)
    op = _producer(tensor)
    if op is None or op.code not in CONE_OPERATORS:
      continue
    cone.add(op)
    pending.extend((operand, depth + 1) for operand in op.inputs)
  return cone


def _variance_cone(rsqrt: ir.Op, operand: ir.Tensor) -> set[ir.Op]:
  """P3b: `rsqrt` and the cone computing its statistic `operand`, if needed.

  Args:
    rsqrt: The `RSQRT` operator.
    operand: Its float32 operand.

  Returns:
    The operators to protect; empty when `operand` is not a statistic, has
    shape `(1,)` or when float16 is safe for its reductions.
  """
  if operand.shape == (1,):
    return set()
  cone = _statistic_ops(operand, 0)
  if cone is None or not any(_needs_float32(op) for op in cone):
    return set()
  return cone | {rsqrt}


def _statistic_ops(tensor: ir.Tensor, depth: int) -> set[ir.Op] | None:
  """The operators computing `tensor` from reductions, if it is a statistic.

  A statistic is the result of a `MEAN` / `SUM`, or of `_STATISTIC_OPERATORS`
  applied to statistics and constants.

  Args:
    tensor: Any tensor.
    depth: Length of the producer chain followed so far.

  Returns:
    The reductions, the arithmetic and the squared terms of second moments
    (`_squared_term_ops`), or `None` when `tensor` is not a statistic.
  """
  if depth >= _MAX_VARIANCE_CONE_DEPTH:
    return None
  op = _producer(tensor)
  if op is None:
    return None
  if op.code in _REDUCTIONS:
    if not op.inputs:
      return None
    return {op} | _squared_term_ops(op.inputs[0], depth + 1)
  if op.code not in _STATISTIC_OPERATORS:
    return None
  # The shape operand of a `RESHAPE` is a parameter, not a value.
  operands = op.inputs[:1] if op.code == OpCode.RESHAPE else op.inputs
  cone = {op}
  for operand in operands:
    if operand.is_constant:
      continue
    operand_cone = _statistic_ops(operand, depth + 1)
    if operand_cone is None:
      return None
    cone |= operand_cone
  return cone if len(cone) > 1 else None


def _squared_term_ops(tensor: ir.Tensor, depth: int) -> set[ir.Op]:
  """The squared term a reduction reduces, with its centering.

  Recognized terms are `SQUARED_DIFFERENCE(x, m)`, `POW(d, 2)` and
  `MUL(d, d)`, where `d` may be a centering `SUB(x, m)` and `m` is a
  statistic. Operands that are not statistics (the feature map `x`) are left
  out.

  Args:
    tensor: The operand of a reduction.
    depth: Length of the producer chain followed so far.

  Returns:
    The squared term, the centering `SUB` and the statistic operators of
    `m`; empty when `tensor` is not a squared term (e.g. the feature map
    reduced by a first moment `MEAN(x)`).
  """
  if depth >= _MAX_VARIANCE_CONE_DEPTH:
    return set()
  op = _producer(tensor)
  if op is None:
    return set()
  if op.code == OpCode.SQUARED_DIFFERENCE:
    return {op} | _statistic_operand_ops(op, depth + 1)
  base = _squared_base(op)
  if base is None:
    return set()
  cone = {op}
  centering = _producer(base)
  if centering is not None and centering.code == OpCode.SUB:
    statistics = _statistic_operand_ops(centering, depth + 2)
    if statistics:
      cone |= {centering} | statistics
  return cone


def _squared_base(op: ir.Op) -> ir.Tensor | None:
  """`d` when `op` is `MUL(d, d)` or `POW(d, 2)` (constant exponent)."""
  inputs = op.inputs
  if len(inputs) != 2:
    return None
  base, other = inputs
  if op.code == OpCode.MUL and base == other:
    return base
  if (
      op.code == OpCode.POW
      and other.is_constant
      and other.element_type in ir_utils.FLOAT_TYPES
      and np.all(ir_utils.constant_array(other) == 2)
  ):
    return base
  return None


def _statistic_operand_ops(op: ir.Op, depth: int) -> set[ir.Op]:
  """The statistic operators of the operands of `op` that are statistics."""
  cone: set[ir.Op] = set()
  for operand in op.inputs:
    cone |= _statistic_ops(operand, depth) or set()
  return cone


def _needs_float32(op: ir.Op) -> bool:
  """Whether reduction `op` of a variance cone needs float32 (P3b)."""
  if op.code == OpCode.SUM:
    return True
  if op.code != OpCode.MEAN:
    return False
  in_shape = op.inputs[0].shape
  out_shape = op.outputs[0].shape
  if in_shape is None or out_shape is None or len(out_shape) == len(in_shape):
    return True
  results = int(np.prod(out_shape))
  return results > 0 and int(np.prod(in_shape)) // results >= (
      MIN_FLOAT32_REDUCTION
  )


class _ForwardNormCone:
  """P3c: extends the protected operators forward through normalizations.

  Attributes:
    protected: The protected operators, extended in place.
    derived: Values computed from the cone's statistics and constants.
    rsqrt_scaled: Values that are a protected `RSQRT` scaled by constants.
    widened: Values protected operators read, which are float32 anyway.
    pending_reshapes: `RESHAPE`s of derived values, by result, protected once a
      protected operator consumes them.
  """

  def __init__(self, protected: set[ir.Op]):
    self.protected = protected
    self.derived: set[ir.Tensor] = set()
    self.rsqrt_scaled: set[ir.Tensor] = set()
    self.widened: set[ir.Tensor] = set()
    self.pending_reshapes: dict[ir.Tensor, ir.Op] = {}
    for op in protected:
      self.widened.update(op.inputs)
      if op.code in _REDUCTIONS or op.code == OpCode.RSQRT:
        self.derived.add(op.outputs[0])
        if op.code == OpCode.RSQRT:
          self.rsqrt_scaled.add(op.outputs[0])

  def extend(self, subgraph: ir.Subgraph) -> None:
    """Visits the operators of `subgraph` in order and extends the cone."""
    if not self.derived:
      return
    for op in subgraph.ops:
      if op in self.protected:
        self._follow_protected(op)
      elif (
          _eligible_cone_op(op)
          and op.code in _FORWARD_OPERATORS
          and any(t in self.derived for t in op.inputs)
      ):
        self._admit(op)

  def _follow_protected(self, op: ir.Op) -> None:
    """Lets statistics flow through operators the variance cone protects."""
    if op.code == OpCode.RESHAPE:
      if op.inputs[0] in self.derived:
        self._derive(
            op.outputs[0], from_rsqrt=op.inputs[0] in self.rsqrt_scaled
        )
    elif op.code in _FORWARD_OPERATORS and all(
        t in self.derived or t.is_constant for t in op.inputs
    ):
      self._derive(
          op.outputs[0],
          from_rsqrt=op.code != OpCode.ADD
          and all(t in self.rsqrt_scaled or t.is_constant for t in op.inputs),
      )

  def _admit(self, op: ir.Op) -> None:
    """Protects `op` if it applies the cone's statistics (see P3c)."""
    inputs = op.inputs
    result = op.outputs[0]
    if op.code == OpCode.RESHAPE:
      if inputs[0] in self.derived:
        self.pending_reshapes[result] = op
        self._derive(result, from_rsqrt=inputs[0] in self.rsqrt_scaled)
      return
    if len(inputs) != 2 or not _keeps_operand_rank(op):
      return
    # A centering `SUB(x, mean)` whose `x` the variance cone already reads
    # costs no extra `CAST`; keeping it float16 would cost two.
    from_cone = all(
        t in self.derived
        or t.is_constant
        or (op.code == OpCode.SUB and t in self.widened)
        for t in inputs
    )
    scales_by_rsqrt = op.code != OpCode.ADD and any(
        t in self.rsqrt_scaled for t in inputs
    )
    if not (from_cone or scales_by_rsqrt):
      return
    self.protected.add(op)
    self.widened.update(inputs)
    for t in inputs:
      reshape = self.pending_reshapes.get(t)
      if reshape is not None:
        self.protected.add(reshape)
    self._derive(
        result,
        from_rsqrt=op.code != OpCode.ADD
        and all(t in self.rsqrt_scaled or t.is_constant for t in inputs),
    )

  def _derive(self, tensor: ir.Tensor, *, from_rsqrt: bool) -> None:
    self.derived.add(tensor)
    if from_rsqrt:
      self.rsqrt_scaled.add(tensor)


def _keeps_operand_rank(op: ir.Op) -> bool:
  """Whether a result of `op` has the rank of a non-constant operand."""
  shape = op.outputs[0].shape
  return shape is not None and any(
      t.shape is not None and len(t.shape) == len(shape)
      for t in op.inputs
      if not t.is_constant
  )


# ------------------------------------------------------- scaled-SUM rewrite


def _rewrite_scaled_sums(subgraph: ir.Subgraph, protected: set[ir.Op]) -> None:
  """P3e: rewrites every eligible scaled `SUM` (`_rewrite_scaled_sum`)."""
  for op in list(subgraph.ops):
    if op.code == OpCode.SUM and op not in protected:
      _rewrite_scaled_sum(op)


def _rewrite_scaled_sum(op: ir.Op) -> None:
  """Rewrites `SUM(x, axes) -> MUL(., c)` into `MEAN(x, axes) -> MUL(., c * N)`.

  `N` is the number of elements each result reduces, so the product is
  unchanged: `MEAN(x) * (c * N) == SUM(x) * c`. The consumer may also be a
  `FULLY_CONNECTED` with constant weights `c` (`FC(MEAN(x), c * N, bias)`),
  reached directly or through one `RESHAPE`. A fused activation of the
  consumer sees the same product and is kept.

  The rewrite is skipped unless `x` is a static float32 tensor, `axes` a
  constant reducing more than one element, every intermediate result has
  exactly one use and is no graph output, and `c * N` is finite and fits
  float16 (the scale is re-encoded as float16 afterwards).

  Args:
    op: A float32 `SUM`, not protected.
  """
  if len(op.inputs) != 2 or len(op.outputs) != 1:
    return
  x, axes = op.inputs
  summed = op.outputs[0]
  if (
      x.element_type not in _WIDE_FLOATS
      or not _is_static(x)
      or not axes.is_constant
      or axes.element_type not in _AXIS_TYPES
  ):
    return
  count = _reduced_elements(x, axes)
  if count <= 1:
    return
  consumer = _single_use(summed)
  if consumer is None:
    return
  user, position = consumer
  if user.code == OpCode.RESHAPE:
    consumer = _single_use(user.outputs[0]) if len(user.outputs) == 1 else None
    if consumer is None:
      return
    user, position = consumer
  if user.code == OpCode.MUL and len(user.inputs) == 2:
    scale_position = 1 - position
  elif user.code == OpCode.FULLY_CONNECTED and position == 0:
    scale_position = 1
  else:
    return
  if scale_position >= len(user.inputs):
    return
  scale = user.inputs[scale_position]
  if not scale.is_constant or scale.element_type not in (_FLOAT16, _FLOAT32):
    return
  scaled = ir_utils.constant_array(scale).astype(np.float64) * count
  if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled) > _FLOAT16_MAX):
    return
  subgraph = op.subgraph
  mean = ir_utils.add_tensor_like(summed, suffix="mean")
  ir_utils.insert_op(
      OpCode.MEAN,
      [x, axes],
      [mean],
      index=op.index,
      builtin_options=op.builtin_options,
  )
  summed_user, summed_position = summed.users[0]
  summed_user.set_input(summed_position, mean)
  subgraph.remove_op(op)
  subgraph.remove_tensor(summed)
  ir_utils.replace_constant_input(
      user, scale_position, scaled, suffix="mean_scale"
  )


def _reduced_elements(x: ir.Tensor, axes: ir.Tensor) -> int:
  """How many elements of static `x` each result of a reduction reduces."""
  shape = ir_utils.shape(x)
  if not shape:
    return 1
  reduced = {
      int(axis) % len(shape)
      for axis in ir_utils.constant_array(axes).reshape(-1)
  }
  return int(np.prod([shape[axis] for axis in reduced]))


def _single_use(tensor: ir.Tensor) -> tuple[ir.Op, int] | None:
  """The only `(user, position)` of an internal tensor, if it has one."""
  users = tensor.users
  if tensor.is_subgraph_output or len(users) != 1:
    return None
  return users[0]


def _is_static(tensor: ir.Tensor) -> bool:
  shape = tensor.shape
  return shape is not None and all(dim >= 0 for dim in shape)


def _has_float_input(op: ir.Op) -> bool:
  inputs = op.inputs
  return bool(inputs) and inputs[0].element_type in (_FLOAT16, _FLOAT32)


def _reads_storage(op: ir.Op, registry: registry_lib.OpRegistry) -> bool:
  """Whether `op` consumes quantized operands in their storage form."""
  if op.code == OpCode.DEQUANTIZE or op.code in STORAGE_CONSUMERS:
    return True
  registration = registry_lib.lookup(registry, op)
  return registration is not None and registration.natively_quantized


def _has_sub_byte_qat(subgraph: ir.Subgraph) -> bool:
  """Whether `subgraph` has both sub-byte weights and quantized activations."""
  has_sub_byte_weight = False
  has_quantized_activation = False
  for tensor in subgraph.tensors:
    if not ir_utils.is_quantized(tensor):
      continue
    if tensor.is_constant:
      if tensor.element_type in _SUB_BYTE_TYPES:
        has_sub_byte_weight = True
    else:
      has_quantized_activation = True
    if has_sub_byte_weight and has_quantized_activation:
      return True
  return False


def _is_same_scale_data_movement(op: ir.Op) -> bool:
  """Whether `op` rearranges or zero-pads identically quantized activations."""
  if op.code not in _SAME_SCALE_DATA_MOVEMENT_OPS or len(op.outputs) != 1:
    return False
  out = op.outputs[0]
  if (
      out.is_subgraph_output
      or not ir_utils.is_quantized(out)
      or not isinstance(out.quantization, ir.PerTensorQuantization)
  ):
    return False
  if op.code == OpCode.CONCATENATION:
    data_inputs = list(op.inputs)
  else:
    if op.code == OpCode.PAD and (
        len(op.inputs) != 2 or out.quantization.zero_point != 0
    ):
      return False
    data_inputs = list(op.inputs[:1])
  if not data_inputs:
    return False
  if op.code == OpCode.TRANSPOSE:
    inp = data_inputs[0]
    if inp.is_subgraph_input:
      return False
  return all(
      not inp.is_constant
      and inp.element_type == out.element_type
      and inp.quantization == out.quantization
      for inp in data_inputs
  )


def _same_scale_data_movement_ops(subgraph: ir.Subgraph) -> set[ir.Op]:
  """Ops in `subgraph` whose quantized output is a same-scale rearrange."""
  return {op for op in subgraph.ops if _is_same_scale_data_movement(op)}


def _quantization_bounds(
    tensor: ir.Tensor,
) -> tuple[np.ndarray, np.ndarray] | None:
  """Real-valued `(min_bound, max_bound)` representable by `tensor`."""
  limits = _STORAGE_LIMITS.get(tensor.element_type)
  if limits is None:
    return None
  low, high = limits
  quant = tensor.quantization
  if isinstance(quant, ir.PerTensorQuantization):
    scales = np.asarray(quant.scale, dtype=np.float64)
    zero_points = np.asarray(quant.zero_point, dtype=np.float64)
  elif isinstance(quant, ir.PerChannelQuantization):
    shape = tensor.shape
    axis = quant.quantized_dimension
    if shape is None or not 0 <= axis < len(shape):
      return None
    scales_1d = np.asarray(quant.scales, dtype=np.float64).reshape(-1)
    zp_1d = np.asarray(quant.zero_points, dtype=np.float64).reshape(-1)
    if zp_1d.size == 0:
      zp_1d = np.zeros_like(scales_1d)
    if scales_1d.size == 1 and zp_1d.size == 1:
      scales = scales_1d.reshape(())
      zero_points = zp_1d.reshape(())
    elif scales_1d.size == shape[axis] and zp_1d.size == shape[axis]:
      bshape = [1] * len(shape)
      bshape[axis] = scales_1d.size
      scales = scales_1d.reshape(bshape)
      zero_points = zp_1d.reshape(bshape)
    else:
      return None
  else:
    return None
  b0 = (low - zero_points) * scales
  b1 = (high - zero_points) * scales
  min_bound = np.minimum(b0, b1)
  max_bound = np.maximum(b0, b1)
  if not (np.all(np.isfinite(min_bound)) and np.all(np.isfinite(max_bound))):
    return None
  if np.all(min_bound <= -_FLOAT16_MAX) and np.all(max_bound >= _FLOAT16_MAX):
    return None
  return min_bound, max_bound


def _record_qat_bounds(
    qat_bounds: dict[ir.Tensor, tuple[np.ndarray, np.ndarray]],
    tensor: ir.Tensor,
    bounds: tuple[np.ndarray, np.ndarray] | None,
) -> None:
  """Records or tightens QAT saturation bounds for `tensor`."""
  if bounds is None:
    return
  existing = qat_bounds.get(tensor)
  if existing is None:
    qat_bounds[tensor] = bounds
  else:
    qat_bounds[tensor] = (
        np.maximum(existing[0], bounds[0]),
        np.minimum(existing[1], bounds[1]),
    )


class _Quantization:
  """P1 / P2 for one subgraph."""

  def __init__(
      self,
      subgraph: ir.Subgraph,
      options: options_lib.CompilerOptions,
      registry: registry_lib.OpRegistry,
      *,
      same_scale_ops: set[ir.Op] | None = None,
      qat_bounds: dict[ir.Tensor, tuple[np.ndarray, np.ndarray]] | None = None,
  ):
    self.subgraph = subgraph
    self.registry = registry
    self.policy = options.effective_requantize
    self.same_scale_ops = same_scale_ops or set()
    self.qat_bounds = qat_bounds

  def run(self) -> None:
    for op in self.subgraph.ops:
      if self._produces_storage(op):
        continue
      for index, tensor in enumerate(op.outputs):
        if ir_utils.is_quantized(tensor):
          self._float_result(op, index, tensor)
    for tensor in self.subgraph.tensors:
      if ir_utils.is_quantized(tensor):
        self._dequantize_uses(tensor)

  def _is_storage_op(self, op: ir.Op) -> bool:
    """Whether `op` stays on quantized storage during this pass."""
    if op in self.same_scale_ops:
      return False
    return _reads_storage(op, self.registry)

  def _produces_storage(self, op: ir.Op) -> bool:
    """Whether `op` produces quantized results itself (left as is)."""
    if op.code in (OpCode.QUANTIZE, OpCode.DEQUANTIZE):
      return True
    return self._is_storage_op(op)

  def _float_result(self, op: ir.Op, index: int, tensor: ir.Tensor) -> None:
    """Makes `op` produce float32 instead of the quantized `tensor`."""
    users = tensor.users
    storage_users = [
        (user, position)
        for user, position in users
        if self._is_storage_op(user)
    ]
    result = ir_utils.add_tensor_like(
        tensor, suffix="float", element_type=_FLOAT32, quantization=None
    )
    if self.qat_bounds is not None and op not in self.same_scale_ops:
      _record_qat_bounds(self.qat_bounds, result, _quantization_bounds(tensor))
    op.set_output(index, result)
    keep_storage = (
        self.policy is RequantizePolicy.PER_OP
        or tensor.is_subgraph_output
        or bool(storage_users)
    )
    if keep_storage:
      ir_utils.insert_op(OpCode.QUANTIZE, [result], [tensor])
    if self.policy is RequantizePolicy.BOUNDARY:
      for user, position in users:
        if not self._is_storage_op(user):
          user.set_input(position, result)
    if not keep_storage:
      self.subgraph.remove_tensor(tensor)

  def _dequantize_uses(self, tensor: ir.Tensor) -> None:
    """Routes the float consumers of `tensor` through one `DEQUANTIZE`."""
    users = [
        (user, position)
        for user, position in tensor.users
        if not self._is_storage_op(user)
    ]
    if not users:
      return
    result = ir_utils.add_tensor_like(
        tensor, suffix="dequantized", element_type=_FLOAT32, quantization=None
    )
    ir_utils.insert_op(OpCode.DEQUANTIZE, [tensor], [result])
    for user, position in users:
      user.set_input(position, result)


class _Fp16:
  """P3 for one subgraph."""

  def __init__(
      self,
      subgraph: ir.Subgraph,
      options: options_lib.CompilerOptions,
      registry: registry_lib.OpRegistry,
      protected: set[ir.Op],
  ):
    self.subgraph = subgraph
    self.registry = registry
    self.port_type = (
        _FLOAT16 if options.io_dtype is options_lib.IoDType.FP16 else _FLOAT32
    )
    self.protected = protected
    self.ops = subgraph.ops
    self.casts: dict[tuple[ir.Tensor, ElementType], ir.Tensor] = {}
    self.clamped: list[str] = []

  def precision(self, op: ir.Op) -> ElementType:
    """The float type `op` computes in."""
    return _FLOAT32 if op in self.protected else _FLOAT16

  def run(self) -> None:
    """Rewrites unprotected subgraph activations and constants to float16."""
    for tensor in self.subgraph.inputs:
      if tensor.element_type == _FLOAT32:
        tensor.set_element_type(self.port_type)
    for op in self.ops:
      for index, tensor in enumerate(op.outputs):
        if tensor.element_type == _FLOAT32:
          self._retype_result(op, index, tensor)
    for tensor in self.subgraph.tensors:
      if tensor.is_constant and tensor.element_type == _FLOAT32:
        self._reencode_constant(tensor)
    for op in self.ops:
      if op.code in PRECISION_CONVERTERS:
        continue
      want = self.precision(op)
      for position, tensor in enumerate(op.inputs):
        if tensor.element_type in (_FLOAT16, _FLOAT32) and (
            tensor.element_type != want
        ):
          op.set_input(position, self._converted(tensor, want))
    if self.clamped:
      warnings.warn(
          f"Precision.FP16 clamped {len(self.clamped)} float32 constant(s) of"
          f" subgraph {self.subgraph.index} to the float16 range"
          f" [-{_FLOAT16_MAX:g}, {_FLOAT16_MAX:g}]:"
          f" {', '.join(repr(name) for name in self.clamped)}.",
          PrecisionWarning,
          stacklevel=2,
      )

  def _retype_result(self, op: ir.Op, index: int, tensor: ir.Tensor) -> None:
    """Gives a float32 result the type of its producer's precision."""
    want = self.precision(op)
    if not tensor.is_subgraph_output:
      if op.code == OpCode.CAST and _has_float_input(op):
        # An explicit float-to-float conversion (e.g. a cone boundary) keeps
        # the type it converts to.
        return
      tensor.set_element_type(want)
      return
    if op.code in PRECISION_CONVERTERS or want == self.port_type:
      tensor.set_element_type(self.port_type)
      return
    internal = ir_utils.add_tensor_like(
        tensor, suffix=want.name.lower(), element_type=want
    )
    users = tensor.users
    op.set_output(index, internal)
    for user, position in users:
      user.set_input(position, internal)
    ir_utils.insert_op(OpCode.CAST, [internal], [tensor])
    tensor.set_element_type(self.port_type)

  def _reencode_constant(self, tensor: ir.Tensor) -> None:
    """Re-encodes a float32 constant in place when all users want float16."""
    if tensor.is_subgraph_output:
      return
    wants = {
        self.precision(user)
        for user, _ in tensor.users
        if user.code not in PRECISION_CONVERTERS
    }
    if wants != {_FLOAT16}:
      return
    ir_utils.reencode_constant(tensor, self._float16_array(tensor), _FLOAT16)

  def _float16_array(self, tensor: ir.Tensor) -> np.ndarray:
    """The values of a float constant as float16, recording clamped ones."""
    array = ir_utils.constant_array(tensor)
    if _overflows_float16(array) and tensor.name not in self.clamped:
      self.clamped.append(tensor.name)
    return _to_float16(array)

  def _converted(self, tensor: ir.Tensor, want: ElementType) -> ir.Tensor:
    """`tensor` as float type `want` (constants re-encoded, else `CAST`)."""
    key = (tensor, want)
    cached = self.casts.get(key)
    if cached is not None:
      return cached
    if tensor.is_constant:
      if want == _FLOAT16:
        converted_array = self._float16_array(tensor)
      else:
        converted_array = ir_utils.constant_array(tensor).astype(np.float32)
      cached = ir_utils.add_constant(
          self.subgraph,
          converted_array,
          name=ir_utils.derived_name(tensor, want.name.lower()),
          element_type=want,
      )
    else:
      cached = ir_utils.add_tensor_like(
          tensor, suffix=want.name.lower(), element_type=want
      )
      ir_utils.insert_op(OpCode.CAST, [tensor], [cached])
    self.casts[key] = cached
    return cached


def _narrow_constants(
    subgraph: ir.Subgraph, registry: registry_lib.OpRegistry
) -> None:
  """P4: re-encodes narrowable integer constants as `INT16`."""
  for tensor in subgraph.tensors:
    if (
        not tensor.is_constant
        or tensor.element_type not in NARROWABLE_TYPES
        or tensor.quantization is not None
        or tensor.is_subgraph_output
    ):
      continue
    users = tensor.users
    if not users or not all(
        _is_narrowable(user, position, registry) for user, position in users
    ):
      continue
    array = ir_utils.constant_array(tensor)
    if not fits_narrow(array):
      continue
    ir_utils.reencode_constant(tensor, array.astype(np.int16), NARROW_TYPE)


def _is_narrowable(
    op: ir.Op, position: int, registry: registry_lib.OpRegistry
) -> bool:
  registration = registry_lib.lookup(registry, op)
  return registration is not None and position in registration.narrowable_inputs


def _strip_redundant_qdq(
    subgraph: ir.Subgraph,
    *,
    float_type: ElementType = _FLOAT16,
    qat_bounds: dict[ir.Tensor, tuple[np.ndarray, np.ndarray]] | None = None,
    same_scale_ops: set[ir.Op] | None = None,
    strip_port_qdq: bool = False,
) -> bool:
  """Bypasses `float -> QUANTIZE -> DEQUANTIZE -> float` staircases."""
  skip_producers = same_scale_ops or set()
  input_casts: dict[tuple[ir.Tensor, ElementType], ir.Tensor] = {}
  changed = False
  for op in list(subgraph.ops):
    if op.code != OpCode.DEQUANTIZE or op.inputs[0].is_constant:
      continue
    q_in = op.inputs[0]
    f_out = op.outputs[0]
    q_chain: list[ir.Tensor] = []
    cur = q_in
    while (
        not cur.is_subgraph_input
        and not cur.is_subgraph_output
        and cur.defining_op is not None
        and cur.defining_op.code == OpCode.QUANTIZE
    ):
      q_chain.append(cur)
      cur = cur.defining_op.inputs[0]
    if not q_chain:
      continue
    f_in = cur
    if f_in.is_subgraph_input:
      if not strip_port_qdq or f_in.element_type not in (_FLOAT16, _FLOAT32):
        continue
    elif f_in.element_type != float_type:
      continue
    if f_out.is_subgraph_output:
      if not strip_port_qdq or f_out.element_type not in (_FLOAT16, _FLOAT32):
        continue
    elif f_out.element_type != float_type:
      continue

    if f_in.element_type != float_type:
      key = (f_in, float_type)
      src = input_casts.get(key)
      if src is None:
        src = ir_utils.add_tensor_like(
            f_in,
            suffix=float_type.name.lower(),
            element_type=float_type,
            quantization=None,
        )
        ir_utils.insert_op(OpCode.CAST, [f_in], [src])
        input_casts[key] = src
    else:
      src = f_in

    if qat_bounds is not None and (
        f_in.is_subgraph_input
        or len(q_chain) > 1
        or f_in.defining_op not in skip_producers
    ):
      for q_tensor in q_chain:
        _record_qat_bounds(qat_bounds, src, _quantization_bounds(q_tensor))

    if not f_out.is_subgraph_output:
      subgraph.replace_all_uses(f_out, src)
    else:
      idx = op.index
      subgraph.remove_op(op)
      ir_utils.insert_op(OpCode.CAST, [src], [f_out], index=idx)
    changed = True
  if changed:
    subgraph.dce()
  return changed


def strip_internal_activation_qdq(
    model: ir.Model, *, float_type: ElementType = _FLOAT32
) -> bool:
  """Bypasses internal `float -> QUANTIZE -> DEQUANTIZE -> float` staircases.

  When a subgraph combines sub-byte weights with quantized activations, QAT
  saturation bounds from stripped staircases are preserved as floating clamps.

  Args:
    model: The model, modified in place.
    float_type: Floating element type of the staircases to strip.

  Returns:
    Whether any subgraph was modified.
  """
  changed = False
  for subgraph in ir_utils.compute_subgraphs(model):
    qat_bounds: dict[ir.Tensor, tuple[np.ndarray, np.ndarray]] | None = (
        {} if _has_sub_byte_qat(subgraph) else None
    )
    if _strip_redundant_qdq(
        subgraph, float_type=float_type, qat_bounds=qat_bounds
    ):
      changed = True
      if qat_bounds:
        _insert_qat_clamps(subgraph, qat_bounds)
  return changed


def _insert_qat_clamps(
    subgraph: ir.Subgraph,
    qat_bounds: dict[ir.Tensor, tuple[np.ndarray, np.ndarray]],
) -> None:
  """Inserts floating `MAXIMUM` / `MINIMUM` saturation ops for QAT bounds."""
  live = set(subgraph.tensors)
  for tensor, (min_bound, max_bound) in qat_bounds.items():
    if (
        tensor not in live
        or tensor.is_constant
        or tensor.element_type not in (_FLOAT16, _FLOAT32)
    ):
      continue
    users = [
        (user, pos)
        for user, pos in tensor.users
        if user.code != OpCode.QUANTIZE
    ]
    if not users:
      continue
    np_dtype = np.float16 if tensor.element_type == _FLOAT16 else np.float32
    need_min = bool(np.any(min_bound > -_FLOAT16_MAX))
    need_max = bool(np.any(max_bound < _FLOAT16_MAX))
    if not need_min and not need_max:
      continue
    current = tensor
    insert_at = ir_utils.insertion_index(tensor)
    if need_min:
      lo_const = ir_utils.add_constant(
          subgraph,
          np.clip(min_bound, -_FLOAT16_MAX, _FLOAT16_MAX).astype(np_dtype),
          name=ir_utils.derived_name(tensor, "qat_min"),
          element_type=tensor.element_type,
      )
      clamped_lo = ir_utils.add_tensor_like(
          tensor, suffix="qat_clamp_min", quantization=None
      )
      op_min = ir_utils.insert_op(
          OpCode.MAXIMUM, [current, lo_const], [clamped_lo], index=insert_at
      )
      current = clamped_lo
      insert_at = op_min.index + 1
    if need_max:
      hi_const = ir_utils.add_constant(
          subgraph,
          np.clip(max_bound, -_FLOAT16_MAX, _FLOAT16_MAX).astype(np_dtype),
          name=ir_utils.derived_name(tensor, "qat_max"),
          element_type=tensor.element_type,
      )
      clamped_hi = ir_utils.add_tensor_like(
          tensor, suffix="qat_clamp_max", quantization=None
      )
      ir_utils.insert_op(
          OpCode.MINIMUM, [current, hi_const], [clamped_hi], index=insert_at
      )
      current = clamped_hi
    for user, pos in users:
      user.set_input(pos, current)


def _sink_preamble_conversions(subgraph: ir.Subgraph) -> None:
  """Sinks preamble conversion, transpose, and clamp ops to their consumer."""
  preamble_ops: list[ir.Op] = []
  preamble_tensors: set[ir.Tensor] = set()
  for op in subgraph.ops:
    is_clamp = op.code in (OpCode.MAXIMUM, OpCode.MINIMUM) and any(
        inp.is_constant for inp in op.inputs
    )
    if (
        (op.code in (*ir_utils.CONVERSION_OPS, OpCode.TRANSPOSE) or is_clamp)
        and len(op.outputs) == 1
        and not op.outputs[0].is_subgraph_output
        and all(
            inp.is_constant or inp.is_subgraph_input or inp in preamble_tensors
            for inp in op.inputs
        )
    ):
      preamble_ops.append(op)
      preamble_tensors.add(op.outputs[0])
  if not preamble_ops:
    return

  preamble_set = set(preamble_ops)
  non_preamble = [op for op in subgraph.ops if op not in preamble_set]
  non_preamble_pos = {op: i for i, op in enumerate(non_preamble)}
  target_pos_cache: dict[ir.Op, int] = {}

  def _target_pos(op: ir.Op) -> int:
    if op in target_pos_cache:
      return target_pos_cache[op]
    positions: list[int] = []
    for user, _ in op.outputs[0].users:
      if user in preamble_set:
        positions.append(_target_pos(user))
      elif user in non_preamble_pos:
        positions.append(non_preamble_pos[user])
    res = min(positions) if positions else len(non_preamble)
    target_pos_cache[op] = res
    return res

  by_target: dict[
      int, list[tuple[OpCode, list[ir.Tensor], list[ir.Tensor], object | None]]
  ] = {}
  for op in preamble_ops:
    by_target.setdefault(_target_pos(op), []).append(
        (op.code, list(op.inputs), list(op.outputs), op.builtin_options)
    )

  for op in preamble_ops:
    subgraph.remove_op(op)

  for pos in sorted(by_target):
    target_op = non_preamble[pos] if pos < len(non_preamble) else None
    for code, inputs, outputs, builtin_options in by_target[pos]:
      insert_idx = (
          target_op.index if target_op is not None else len(subgraph.ops)
      )
      ir_utils.insert_op(
          code,
          inputs,
          outputs,
          index=insert_idx,
          builtin_options=builtin_options,
      )
