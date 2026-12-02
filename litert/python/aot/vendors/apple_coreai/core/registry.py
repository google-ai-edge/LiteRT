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

"""Operator registrations and the registry built from them.

Operator modules export a `REGISTRATIONS` mapping from TFLite operator name
(`"ADD"`, `"CONV_2D"`, a custom operator's code, ...; see `op_name`) to
`OpRegistration`; the compiler assembles them with `build_registry`. There is
no import-time side-effect registration.

A translator has the signature::

    def translate(ctx: lowering.LoweringContext, op: ir.Op) -> Result

where `Result` is one facade `Value` or a sequence with one value per output
of the operator. The translator fetches operands with `ctx.operand(op, i)`
and returns values whose shapes and element types are exactly those of the
operator's output tensors in the IR: the IR handed to lowering is already
"CoreAI-lowering-ready" (layouts, precisions and re-quantization are explicit
IR operators inserted by earlier passes), so translators are 1:1 and keep no
state of their own.

Besides the translator, a registration declares traits that the IR passes
running before lowering rely on (see `LayoutClass`, `parameter_inputs`,
`data_inputs`, `AxisRemap`, `precision_sensitive_inputs`,
`narrowable_inputs` and `natively_quantized`).
"""

from collections.abc import Callable, Mapping
import dataclasses
import enum
import types
from typing import Any

from flatbuffers import flexbuffers

from litert.python.litert_model import litert_model as ir

COMPOSITE_PREFIX = "STABLEHLO_COMPOSITE:"
"""Prefix of qualified `STABLEHLO_COMPOSITE` registry keys."""

Translator = Callable[..., Any]
"""A translation function.

Signature: `(ctx: lowering.LoweringContext, op: ir.Op) -> Value |
Sequence[Value]`. Spelled loosely because `lowering` depends on this module.
"""


class LayoutClass(enum.Enum):
  """How an operator relates to the layout of rank-four activations.

  The layout pass rewrites spatial operators to NCHW and propagates the
  layout through the graph; the class tells it what each operator allows.
  """

  OPAQUE = "opaque"
  """A layout boundary: the operator must see its operands in source order.

  The layout pass inserts `TRANSPOSE`s back to source order around it
  (index-based operators such as `RESHAPE`, `GATHER`, integer bookkeeping).
  This is the default, so unknown operators are always safe.
  """

  AGNOSTIC = "agnostic"
  """Computes identically in any layout (elementwise operators).

  Operands and results may be permuted together; lower-rank operands that
  broadcast against rank-four ones are permuted alongside.
  """

  AXIS = "axis"
  """Layout-transparent once its axis attributes or axis constants are remapped
  (`CONCATENATION`, reductions, `SOFTMAX`, ...).
  """

  SPATIAL = "spatial"
  """Consumes and produces NCHW activations after the layout pass (convolution,
  pooling, resize, depth/space rearrangements). Its translator assumes NCHW.
  """


@dataclasses.dataclass(frozen=True)
class AxisRemap:
  """How an `AXIS` operator follows a permutation of its rank-four operands.

  The layout pass computes an `AXIS` operator in NCHW by permuting its
  rank-four data operands and results with `perm` (NCHW axis `i` is source
  axis `perm[i]`) and asking the remap to rewrite the operator's axis
  attributes or constant axis operands to match. The layout pass ships remaps
  for the TFLite builtins; a registration only sets `OpRegistration.axis_remap`
  to override them (e.g. for custom operators).

  Attributes:
    check: `check(op)` returns `None` when `op` can be remapped, otherwise the
      reason why not (e.g. a non-constant axis operand); the operator is then a
      layout boundary, i.e. treated as `LayoutClass.OPAQUE`.
    apply: `apply(op, perm)` rewrites `op` in place. Constant operands must be
      replaced by fresh constants rather than edited, since constants may be
      shared. Only called when `check(op)` returned `None`.
    data_inputs: Positions of the operands that carry the layout when the
      registration does not override them (`OpRegistration.data_inputs`); `None`
      means every input (e.g. `CONCATENATION`).
    dropped_axes: `dropped_axes(op)` returns the source axes (in `0..3`) that
      the operator removes from its rank-four data operand, for operators whose
      results have a lower rank (reductions without `keep_dims`, `ARG_MAX`,
      ...). Lower-rank results stay in source axis order: the pass inserts a
      `TRANSPOSE` after the operator when the permuted order differs. `None`
      means every result is rank four.
  """

  check: Callable[[ir.Op], str | None]
  apply: Callable[[ir.Op, tuple[int, ...]], None]
  data_inputs: tuple[int, ...] | None = (0,)
  dropped_axes: Callable[[ir.Op], tuple[int, ...]] | None = None

  def __post_init__(self):
    if not callable(self.check) or not callable(self.apply):
      raise TypeError("AxisRemap check and apply must be callable.")
    if self.dropped_axes is not None and not callable(self.dropped_axes):
      raise TypeError("AxisRemap dropped_axes must be callable or None.")
    if self.data_inputs is not None:
      object.__setattr__(
          self, "data_inputs", _positions("data_inputs", self.data_inputs)
      )


def _positions(name: str, positions: Any) -> tuple[int, ...]:
  """Validates operand positions and returns them as a tuple."""
  positions = tuple(positions)
  if any(not isinstance(position, int) for position in positions):
    raise TypeError(f"{name} must be integer positions.")
  if any(position < 0 for position in positions):
    raise ValueError(f"{name} positions must be non-negative.")
  if len(set(positions)) != len(positions):
    raise ValueError(f"{name} positions must be unique.")
  return positions


@dataclasses.dataclass(frozen=True)
class OpRegistration:
  """Declares how one TFLite operator is lowered.

  Attributes:
    translator: The translation function.
    layout_class: How the operator relates to activation layouts; see
      `LayoutClass`.
    parameter_inputs: Positions (into `op.inputs`) of operands that must be
      constant tensors (weights, biases, axis or shape operands). Lowering
      rejects operators whose present parameter operands are computed at
      runtime, and the precision pass keeps their storage dtype.
    handles_fused_activation: Whether the translator applies the operator's
      fused activation itself (needed when the activation must be applied before
      a final conversion). Otherwise lowering applies it to every result.
    data_inputs: Positions of the operands that carry the activation layout
      (they are permuted together with the results), or `None` for the default:
      every input that is not a parameter for `AGNOSTIC` operators, the remap's
      `AxisRemap.data_inputs` for `AXIS` operators, and the layout pass's
      spatial table for `SPATIAL` operators (input 0, or input 2 for
      `TRANSPOSE_CONV`). Ignored for `OPAQUE` operators, which see every
      rank-four operand in source order.
    axis_remap: Overrides the layout pass's builtin `AxisRemap` of an `AXIS`
      operator. An `AXIS` operator without either is a layout boundary.
    precision_sensitive_inputs: Positions of floating operands whose precision
      matters under `Precision.FP16`. By default (e.g. the angle of `SIN` and
      `COS`) the precision pass keeps them, the backward cone producing them and
      the operator itself in float32, with explicit `CAST`s at the cone's
      boundary. The precision pass handles a few operators by kind instead:
      `RSQRT` protects the variance cone of a reduced statistic,
      `L2_NORMALIZATION` only itself, and `SUM` / `MEAN` are protected only
      inside a variance cone.
    narrowable_inputs: Positions of integer operands the translator accepts in
      any integer width. Under `Precision.FP16`, `INT32` / `INT64` constants
      whose values fit `int16` and that are only used at such positions are
      re-encoded as `INT16`. Must not overlap `parameter_inputs`.
    natively_quantized: Whether the translator consumes quantized operands in
      their storage form and produces quantized results itself. The precision
      pass then inserts no `DEQUANTIZE` / `QUANTIZE` around the operator.
  """

  translator: Translator
  layout_class: LayoutClass = LayoutClass.OPAQUE
  parameter_inputs: tuple[int, ...] = ()
  handles_fused_activation: bool = False
  data_inputs: tuple[int, ...] | None = None
  axis_remap: AxisRemap | None = None
  precision_sensitive_inputs: tuple[int, ...] = ()
  narrowable_inputs: tuple[int, ...] = ()
  natively_quantized: bool = False

  def __post_init__(self):
    if not callable(self.translator):
      raise TypeError("translator must be callable.")
    if not isinstance(self.layout_class, LayoutClass):
      raise TypeError(
          f"layout_class must be a LayoutClass, got {self.layout_class!r}."
      )
    for name in (
        "parameter_inputs",
        "precision_sensitive_inputs",
        "narrowable_inputs",
    ):
      object.__setattr__(self, name, _positions(name, getattr(self, name)))
    if self.data_inputs is not None:
      object.__setattr__(
          self, "data_inputs", _positions("data_inputs", self.data_inputs)
      )
    if self.axis_remap is not None and not isinstance(
        self.axis_remap, AxisRemap
    ):
      raise TypeError(
          f"axis_remap must be an AxisRemap, got {self.axis_remap!r}."
      )
    overlap = set(self.parameter_inputs) & set(self.narrowable_inputs)
    if overlap:
      raise ValueError(
          "narrowable_inputs must not overlap parameter_inputs (parameters"
          f" keep their storage dtype): {sorted(overlap)}."
      )

  @property
  def name(self) -> str:
    """The translator's name, for diagnostics."""
    return getattr(self.translator, "__name__", repr(self.translator))


OpRegistry = Mapping[str, OpRegistration]


def composite_options(op: ir.Op) -> Any | None:
  """Returns the `StableHLOCompositeOptionsT` of a `STABLEHLO_COMPOSITE` op."""
  if op.code != ir.OpCode.STABLEHLO_COMPOSITE:
    return None
  return op.builtin_options


def composite_name(op: ir.Op) -> str | None:
  """Returns the composite name of a `STABLEHLO_COMPOSITE` op, or `None`."""
  opts = composite_options(op)
  if opts is None:
    return None
  raw = getattr(opts, "name", None)
  if not raw:
    return None
  name = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
  return name or None


def composite_attributes(op: ir.Op) -> dict[str, Any]:
  """Decodes the FlexBuffers `composite_attributes` of a `STABLEHLO_COMPOSITE`.

  Args:
    op: The operator.

  Returns:
    A dictionary of decoded attributes, or `{}` if none are present.

  Raises:
    ValueError: If the decoded FlexBuffers root is not a mapping.
  """
  opts = composite_options(op)
  if opts is None:
    return {}
  raw = getattr(opts, "compositeAttributes", None)
  if raw is None or len(raw) == 0:
    return {}
  decoded = flexbuffers.Loads(bytes(raw))
  if not isinstance(decoded, Mapping):
    raise ValueError(
        f"Operator {op.index} ({op_name(op)}): expected FlexBuffers map in"
        f" compositeAttributes, got {type(decoded).__name__}."
    )
  return dict(decoded)


def op_name(op: ir.Op) -> str:
  """The registry key of `op`: its custom code, composite name, or builtin name.

  Args:
    op: The operator.

  Returns:
    The custom code for `CUSTOM` operators, `"STABLEHLO_COMPOSITE:<name>"` for
    named `STABLEHLO_COMPOSITE` operators, otherwise the TFLite builtin name
    (`"ADD"`, `"CONV_2D"`, ...).
  """
  if op.code == ir.OpCode.CUSTOM:
    return op.custom_code or ir.OpCode.CUSTOM.name
  if op.code == ir.OpCode.STABLEHLO_COMPOSITE:
    name = composite_name(op)
    return (
        f"{COMPOSITE_PREFIX}{name}"
        if name
        else ir.OpCode.STABLEHLO_COMPOSITE.name
    )
  return ir.OpCode(op.code).name


def lookup(registry: OpRegistry, op: ir.Op) -> OpRegistration | None:
  """Returns the registration of `op`, or `None` if it is unsupported."""
  return registry.get(op_name(op))


def build_registry(*groups: Mapping[str, OpRegistration]) -> OpRegistry:
  """Merges operator registration groups into one read-only registry.

  Args:
    *groups: Operator name to registration, typically one mapping per operator
      module.

  Returns:
    The merged registry.

  Raises:
    ValueError: If an operator is registered more than once or a name is empty.
    TypeError: If a value is not an `OpRegistration`.
  """
  merged: dict[str, OpRegistration] = {}
  for group in groups:
    for name, registration in group.items():
      if not name:
        raise ValueError("Operator names must not be empty.")
      if name in merged:
        raise ValueError(f"Operator {name!r} is registered twice.")
      if not isinstance(registration, OpRegistration):
        raise TypeError(f"{name!r} is not registered with an OpRegistration.")
      merged[name] = registration
  return types.MappingProxyType(merged)
