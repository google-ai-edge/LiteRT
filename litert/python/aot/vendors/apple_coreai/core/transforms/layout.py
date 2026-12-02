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

"""The layout pass: spatial operators to NCHW with explicit `TRANSPOSE`s.

`layout_pass` rewrites every subgraph of a model in place so that lowering
needs no layout state (invariants L1-L6 of the "CoreAI-lowering-ready" IR):

*   L1: every `SPATIAL` operator (`registry.LayoutClass.SPATIAL`) consumes and
    produces rank-four NCHW tensors; their shapes are rewritten.
*   L2: the weights of spatial operators are constants in the layout the
    CoreAI operator expects (see `SPATIAL_SPECS`): `CONV_2D` filters
    `[O, KH, KW, I] -> [O, I, KH, KW]`, `DEPTHWISE_CONV_2D` filters
    `[1, KH, KW, C*M] -> [C*M, 1, KH, KW]`, `TRANSPOSE_CONV` filters
    `[O, KH, KW, I] -> [I, O, KH, KW]` (`coreai.conv_transpose2d` takes
    `(C_in, C_out / groups, kH, kW)`) and its output shape `[N, H, W, C] ->
    [N, C, H, W]`. A weight that reaches the operator through
    `DEQUANTIZE` / `CAST` (the precision pass keeps quantized weights
    compressed) is permuted at its constant, with the per-channel
    `quantized_dimension` remapped; block-wise quantized and runtime
    weights instead get an explicit `TRANSPOSE`.
*   L3: layout changes are explicit TFLite `TRANSPOSE` operators with constant
    int32 permutations `[0, 3, 1, 2]` (NHWC -> NCHW) or `[0, 2, 3, 1]`; graph
    ports keep their public layout (`CompilerOptions.public_layout`).
*   L4: `AXIS` operators inside NCHW regions have their axis attributes and
    constants remapped (`axis_remap`); those that cannot be remapped are
    boundaries.
*   L5: `OPAQUE` operators (and unregistered ones) only see tensors in their
    source layout.
*   L6: fused activations and all other options are left untouched.

Which layout-agnostic operators join the NCHW regions is decided by a
planner (`plan_layouts`), ported from the old `planning/layout_plan`:

*   Spatial operators are always NCHW; opaque and infeasible operators always
    keep source order.
*   `activation_layout=NCHW` (default) lets feasible `AGNOSTIC` / `AXIS`
    operators join: `layout_planner=COST` (default) groups them into regions
    connected by rank-four tensors and converts a region when it borders the
    target layout and converting does not increase the number of
    `TRANSPOSE`s; `GREEDY` converts every feasible operator.
*   `activation_layout=PRESERVE` / `NHWC` keeps every non-spatial operator in
    source order (one `TRANSPOSE` pair per spatial island).

The planner counts the exact `TRANSPOSE` operators the rewriter emits: one per
(tensor, target layout) pair, one per broadcast operand and spatial weight that
is permuted at runtime, and one per non-spatial reduction that needs an
axis-order restore. Foldable constants (`_Planner.is_foldable`: a constant or a
`DEQUANTIZE` / `CAST` chain from one, not block-wise quantized) are permuted
offline and broadcasts that move only size-one axes are emitted as `RESHAPE`;
both cost zero `TRANSPOSE`s. Other constant computations (e.g. `ADD(c1, c2)`)
are transposed at runtime like any other value.

Operators the pass converts or creates are tagged with `MARKER` in their
custom options (`is_layout_ready`), and subgraphs that already contain
tagged operators are skipped, which makes the pass idempotent. The tags never
reach a serialized model: the compiler outlines every lowered subgraph into
a dispatch operator.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import types

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import layout as layout_lib
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.transforms import axis_remap
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

Layout = layout_lib.Layout
LayoutClass = registry_lib.LayoutClass
LayoutPlanner = options_lib.LayoutPlanner
PortKind = options_lib.PortKind
RANK = layout_lib.RANK
OpCode = ir.OpCode

TARGET = Layout.NCHW
"""The layout spatial operators compute in."""

MARKER = b"apple_coreai:layout_ready"
"""Custom options of operators the layout pass converted or created."""

CONV_2D_FILTER_PERM = (0, 3, 1, 2)
"""`CONV_2D` filter `[O, KH, KW, I]` -> `[O, I, KH, KW]`."""

DEPTHWISE_CONV_2D_FILTER_PERM = (3, 0, 1, 2)
"""`DEPTHWISE_CONV_2D` filter `[1, KH, KW, C*M]` -> `[C*M, 1, KH, KW]`."""

TRANSPOSE_CONV_FILTER_PERM = (3, 0, 1, 2)
"""`TRANSPOSE_CONV` filter `[O, KH, KW, I]` -> `[I, O, KH, KW]`."""


class LayoutError(ValueError):  # pylint: disable=g-bad-exception-name
  """The model cannot be brought into the CoreAI-lowering-ready layout."""


@dataclasses.dataclass(frozen=True)
class SpatialSpec:
  """What the layout pass rewrites for one spatial operator.

  Attributes:
    data_inputs: Positions of the NCHW activation operands.
    weights: Input position to the permutation taking the TFLite weight layout
      to the CoreAI one (`new_shape[i] == old_shape[perm[i]]`).
    nhwc_vectors: Positions of constant `[N, H, W, C]` shape vectors that are
      rewritten to `[N, C, H, W]` order.
  """

  data_inputs: tuple[int, ...] = (0,)
  weights: Mapping[int, tuple[int, ...]] = dataclasses.field(
      default_factory=lambda: types.MappingProxyType({})
  )
  nhwc_vectors: tuple[int, ...] = ()


SPATIAL_SPECS: Mapping[str, SpatialSpec] = types.MappingProxyType({
    "CONV_2D": SpatialSpec(
        weights=types.MappingProxyType({1: CONV_2D_FILTER_PERM})
    ),
    "DEPTHWISE_CONV_2D": SpatialSpec(
        weights=types.MappingProxyType({1: DEPTHWISE_CONV_2D_FILTER_PERM})
    ),
    "TRANSPOSE_CONV": SpatialSpec(
        data_inputs=(2,),
        weights=types.MappingProxyType({1: TRANSPOSE_CONV_FILTER_PERM}),
        nhwc_vectors=(0,),
    ),
    "MAX_POOL_2D": SpatialSpec(),
    "AVERAGE_POOL_2D": SpatialSpec(),
    "L2_POOL_2D": SpatialSpec(),
    "RESIZE_BILINEAR": SpatialSpec(),
    "RESIZE_NEAREST_NEIGHBOR": SpatialSpec(),
    "SPACE_TO_DEPTH": SpatialSpec(),
    "DEPTH_TO_SPACE": SpatialSpec(),
})
"""Spatial operators the pass knows; others default to `SpatialSpec()`."""


def is_layout_ready(op: ir.Op) -> bool:
  """Whether the layout pass converted or created `op`."""
  return op.custom_options == MARKER


# ------------------------------------------------------------------ plan


@dataclasses.dataclass(frozen=True)
class OpDecision:
  """The planner's decision for one operator.

  Attributes:
    index: Position in the subgraph (before the pass).
    name: Registry key of the operator.
    layout_class: The registered layout class (`OPAQUE` if unregistered).
    feasible: Whether the operator could compute in NCHW.
    converted: Whether it does.
    reason: Why a non-spatial operator keeps source order, if it is not just the
      planner's choice.
  """

  index: int
  name: str
  layout_class: LayoutClass
  feasible: bool
  converted: bool
  reason: str | None


@dataclasses.dataclass(frozen=True)
class LayoutPlan:
  """Layout decisions for one subgraph.

  Attributes:
    planner: The planner used.
    target: `NCHW` when layout-agnostic operators may join NCHW regions, `None`
      when only spatial operators convert.
    decisions: One decision per operator, in subgraph order.
    conversions: The `TRANSPOSE`s the plan predicts, as descriptions.
  """

  planner: LayoutPlanner
  target: Layout | None
  decisions: tuple[OpDecision, ...]
  conversions: tuple[str, ...]

  @property
  def predicted_transposes(self) -> int:
    """Number of runtime `TRANSPOSE`s the plan predicts."""
    return len(self.conversions)

  @property
  def converted(self) -> tuple[bool, ...]:
    """Per operator, whether it computes in NCHW."""
    return tuple(decision.converted for decision in self.decisions)

  def describe(self) -> str:
    """A human-readable summary."""
    target = "spatial only" if self.target is None else self.target.name
    lines = [
        f"Layout plan ({self.planner.value} planner, target {target}):"
        f" {sum(self.converted)} of {len(self.decisions)} operator(s) in"
        f" NCHW, {self.predicted_transposes} predicted transpose(s)"
    ]
    for decision in self.decisions:
      layout = "NCHW" if decision.converted else "source"
      notes = [decision.layout_class.value]
      notes.append("feasible" if decision.feasible else "infeasible")
      if decision.reason:
        notes.append(decision.reason)
      lines.append(
          f"  #{decision.index} {decision.name}: {layout} ({', '.join(notes)})"
      )
    lines.extend(f"  transpose {conversion}" for conversion in self.conversions)
    return "\n".join(lines)


_SPATIAL = "spatial"
_FREE = "free"
_FIXED = "fixed"


@dataclasses.dataclass
class _OpFacts:
  """What the planner and the rewriter know about one operator."""

  op: ir.Op
  index: int
  name: str
  registration: registry_lib.OpRegistration | None
  layout_class: LayoutClass
  kind: str
  data_positions: tuple[int, ...] = ()
  reason: str | None = None
  remap: registry_lib.AxisRemap | None = None
  spatial: SpatialSpec | None = None
  dropped: tuple[int, ...] = ()
  source: Layout = Layout.NHWC

  @property
  def feasible(self) -> bool:
    return self.kind != _FIXED


def plan_layouts(
    subgraph: ir.Subgraph,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
) -> LayoutPlan:
  """Plans the layouts of `subgraph` without modifying it.

  Args:
    subgraph: The subgraph (shapes inferred, precision pass done).
    options: Compiler options (`activation_layout`, `layout_planner`, port
      layouts).
    registry: Operator registrations (layout traits).

  Returns:
    The plan.

  Raises:
    LayoutError: If a spatial operator does not have rank-four NHWC operands.
  """
  return _Planner(subgraph, options, registry).plan()


class _Planner:
  """Decides which operators compute in NCHW."""

  def __init__(
      self,
      subgraph: ir.Subgraph,
      options: options_lib.CompilerOptions,
      registry: registry_lib.OpRegistry,
  ):
    self.subgraph = subgraph
    self.options = options
    self.target = (
        TARGET if options.target_activation_layout is Layout.NCHW else None
    )
    self.public_input = options.public_layout(PortKind.INPUT)
    self.public_output = options.public_layout(PortKind.OUTPUT)
    self.ops = subgraph.ops
    self.position = {op: index for index, op in enumerate(self.ops)}
    self.constant_memo: dict[ir.Tensor, bool] = {}
    self.inputs = frozenset(subgraph.inputs)
    self.outputs = frozenset(subgraph.outputs)
    self.facts = [
        self._facts(index, op, registry) for index, op in enumerate(self.ops)
    ]

  # ----------------------------------------------------------------- facts

  def source_layout(self, tensor: ir.Tensor) -> Layout | None:
    """Declared layout of a rank-four tensor (`None` for other ranks)."""
    if ir_utils.rank(tensor) != RANK:
      return None
    if tensor in self.inputs:
      return self.options.source_layout(PortKind.INPUT)
    if tensor in self.outputs:
      return self.options.source_layout(PortKind.OUTPUT)
    return self.options.source_layout()

  def is_constant_derived(self, tensor: ir.Tensor) -> bool:
    return ir_utils.is_constant_derived(tensor, self.constant_memo)

  def is_foldable(self, tensor: ir.Tensor) -> bool:
    """Whether `tensor` is re-laid out offline, without a runtime transpose.

    The one predicate the planner's cost and the rewriter share: a constant,
    or a `DEQUANTIZE` / `CAST` chain from one (`ir_utils.constant_chain`),
    whose constant is not block-wise quantized (its blocks cannot be
    permuted).

    Args:
      tensor: Any tensor.

    Returns:
      True if `tensor` can be re-laid out offline.
    """
    chain = ir_utils.constant_chain(tensor)
    return chain is not None and not isinstance(
        chain[0].quantization, ir.BlockWiseQuantization
    )

  def _facts(
      self,
      index: int,
      op: ir.Op,
      registry: registry_lib.OpRegistry,
  ) -> _OpFacts:
    """Collects layout facts for one operator."""
    registration = registry_lib.lookup(registry, op)
    name = registry_lib.op_name(op)
    layout_class = (
        registration.layout_class if registration else LayoutClass.OPAQUE
    )
    facts = _OpFacts(
        op=op,
        index=index,
        name=name,
        registration=registration,
        layout_class=layout_class,
        kind=_FIXED,
    )
    if layout_class is LayoutClass.SPATIAL:
      spec = SPATIAL_SPECS.get(name, SpatialSpec())
      if registration is not None and registration.data_inputs is not None:
        spec = dataclasses.replace(spec, data_inputs=registration.data_inputs)
      facts.spatial = spec
      facts.data_positions = spec.data_inputs
      reason = self._spatial_feasibility(op, spec)
      if reason:
        raise LayoutError(
            f"Operator {index} ({name}) of subgraph {self.subgraph.index}"
            f" cannot compute in NCHW: {reason}."
        )
      facts.kind = _SPATIAL
      return facts
    if op.inputs and all(self.is_constant_derived(t) for t in op.inputs):
      facts.reason = "constant computation"
      return facts
    if layout_class is LayoutClass.AGNOSTIC:
      assert registration is not None
      if registration.data_inputs is not None:
        positions = registration.data_inputs
      else:
        parameters = set(registration.parameter_inputs)
        positions = tuple(
            position
            for position in range(len(op.inputs))
            if position not in parameters
        )
      facts.data_positions = positions
      facts.reason = self._feasibility(op, positions, broadcast=True)
    elif layout_class is LayoutClass.AXIS:
      remap = axis_remap.remap_for(name, registration)
      if remap is None:
        facts.reason = "no axis remap"
        return facts
      reason = remap.check(op)
      if reason:
        facts.reason = reason
        return facts
      facts.remap = remap
      if registration is not None and registration.data_inputs is not None:
        positions = registration.data_inputs
      elif remap.data_inputs is None:
        positions = tuple(range(len(op.inputs)))
      else:
        positions = remap.data_inputs
      facts.data_positions = positions
      facts.dropped = (
          tuple(remap.dropped_axes(op)) if remap.dropped_axes else ()
      )
      facts.reason = self._feasibility(
          op, positions, broadcast=False, dropped=facts.dropped
      )
    else:
      facts.reason = None
      return facts
    if facts.reason is None:
      facts.kind = _FREE
      facts.source = self._op_source(facts)
    return facts

  def _present(self, op: ir.Op, positions: Iterable[int]) -> list[ir.Tensor]:
    inputs = op.inputs
    return [
        inputs[position] for position in positions if position < len(inputs)
    ]

  def _spatial_feasibility(self, op: ir.Op, spec: SpatialSpec) -> str | None:
    """Returns why spatial `op` cannot compute in NCHW, or `None` if it can."""
    data = self._present(op, spec.data_inputs)
    if not data:
      return "it has no data operand"
    for tensor in [*data, *op.outputs]:
      if ir_utils.rank(tensor) != RANK:
        return f"tensor {tensor.name!r} is not rank four"
      declared = self.source_layout(tensor)
      if declared is not Layout.NHWC:
        assert declared is not None
        return (
            f"tensor {tensor.name!r} is declared {declared.name} but TFLite"
            " spatial operators are NHWC"
        )
      if isinstance(tensor.quantization, ir.BlockWiseQuantization):
        return f"tensor {tensor.name!r} is block-wise quantized"
    return None

  def _feasibility(
      self,
      op: ir.Op,
      positions: Sequence[int],
      *,
      broadcast: bool,
      dropped: tuple[int, ...] = (),
  ) -> str | None:
    """Why `op` cannot compute in NCHW, or `None` if it can."""
    data = self._present(op, positions)
    if not data:
      return "no data operands"
    if not op.outputs:
      return "no results"
    rank_four: list[ir.Tensor] = []
    for tensor in data:
      tensor_rank = ir_utils.rank(tensor)
      if tensor_rank == RANK:
        rank_four.append(tensor)
      elif tensor_rank is None or tensor_rank > RANK or not broadcast:
        return f"operand {tensor.name!r} has rank {tensor_rank}"
    for tensor in op.outputs:
      tensor_rank = ir_utils.rank(tensor)
      if tensor_rank == RANK:
        rank_four.append(tensor)
      elif not (dropped and tensor_rank == RANK - len(dropped)):
        return f"result {tensor.name!r} has rank {tensor_rank}"
    if not rank_four:
      return "no rank-four operands"
    if len({self.source_layout(tensor) for tensor in rank_four}) != 1:
      return "rank-four operands have different source layouts"
    for tensor in rank_four:
      if isinstance(tensor.quantization, ir.BlockWiseQuantization):
        return f"tensor {tensor.name!r} is block-wise quantized"
    return None

  # ------------------------------------------------------------ evaluation

  def _stored(self, tensor: ir.Tensor, converted: Sequence[bool]) -> Layout:
    """Layout a rank-four tensor is stored in under `converted`."""
    if tensor in self.inputs:
      return self.public_input
    producer = tensor.defining_op
    if producer is not None and converted[self.position[producer]]:
      return TARGET
    source = self.source_layout(tensor)
    assert source is not None
    return source

  def conversions(self, converted: Sequence[bool]) -> list[str]:
    """The runtime `TRANSPOSE`s the rewrite inserts under `converted`."""
    wanted: dict[tuple[ir.Tensor, Layout], str] = {}
    extra: dict[tuple[ir.Tensor, object], str] = {}
    for facts in self.facts:
      if facts.reason == "constant computation":
        continue
      op = facts.op
      is_converted = converted[facts.index]
      label = f"#{facts.index} {facts.name}"
      for position, tensor in enumerate(op.inputs):
        tensor_rank = ir_utils.rank(tensor)
        if is_converted:
          if position not in facts.data_positions:
            continue
          if tensor_rank == RANK:
            want = TARGET
          else:
            if (
                tensor_rank
                and facts.layout_class is LayoutClass.AGNOSTIC
                and not self.is_foldable(tensor)
                and not self._broadcast_is_free(tensor, facts)
            ):
              extra.setdefault(
                  (tensor, "broadcast"),
                  f"{tensor.name!r}: broadcast operand of {label}",
              )
            continue
        elif tensor_rank == RANK:
          want = self.source_layout(tensor)
          assert want is not None
        else:
          continue
        stored = self._stored(tensor, converted)
        if want != stored and not self.is_foldable(tensor):
          wanted.setdefault(
              (tensor, want),
              f"{tensor.name!r}: {stored.name} -> {want.name} ({label})",
          )
      if is_converted and facts.spatial is not None:
        for position, perm in facts.spatial.weights.items():
          if position < len(op.inputs) and not self.is_foldable(
              op.inputs[position]
          ):
            extra.setdefault(
                (op.inputs[position], perm),
                f"{op.inputs[position].name!r}: weights of {label}",
            )
      if is_converted and facts.dropped:
        perm = layout_lib.permutation(facts.source, TARGET)
        order, kept = _dropped_orders(perm, facts.dropped)
        for output in op.outputs:
          if ir_utils.rank(output) == RANK or order == kept:
            continue
          extra.setdefault(
              (output, "restore"),
              f"{output.name!r}: axis order restore of {label}",
          )
    for tensor in self.subgraph.outputs:
      if ir_utils.rank(tensor) != RANK:
        continue
      stored = self._stored(tensor, converted)
      if stored != self.public_output and not self.is_foldable(tensor):
        wanted.setdefault(
            (tensor, self.public_output),
            f"{tensor.name!r}: {stored.name} -> {self.public_output.name}"
            " (output port)",
        )
    return [*wanted.values(), *extra.values()]

  def _op_source(self, facts: _OpFacts) -> Layout:
    """The common source layout of an operator's rank-four tensors."""
    for tensor in [
        *self._present(facts.op, facts.data_positions),
        *facts.op.outputs,
    ]:
      layout = self.source_layout(tensor)
      if layout is not None:
        return layout
    return self.options.source_layout()

  def _broadcast_is_free(self, tensor: ir.Tensor, facts: _OpFacts) -> bool:
    padded = _padded(ir_utils.shape(tensor))
    return ir_utils.preserves_linear_order(
        padded, layout_lib.permutation(facts.source, TARGET)
    )

  # -------------------------------------------------------------- planning

  def plan(self) -> LayoutPlan:
    """Computes the `LayoutPlan` for the subgraph."""
    planner = self.options.layout_planner
    converted = [facts.kind == _SPATIAL for facts in self.facts]
    if self.target is not None:
      free = [facts.index for facts in self.facts if facts.kind == _FREE]
      if planner is LayoutPlanner.GREEDY:
        for index in free:
          converted[index] = True
      else:
        self._plan_by_cost(converted, free)
    decisions = tuple(
        OpDecision(
            index=facts.index,
            name=facts.name,
            layout_class=facts.layout_class,
            feasible=facts.feasible,
            converted=converted[facts.index],
            reason=facts.reason,
        )
        for facts in self.facts
    )
    return LayoutPlan(
        planner=planner,
        target=self.target,
        decisions=decisions,
        conversions=tuple(self.conversions(converted)),
    )

  def _plan_by_cost(self, converted: list[bool], free: Sequence[int]) -> None:
    """The cost planner (see the module docstring); updates `converted`."""
    regions = self._regions(free)
    # Each evaluation recounts the whole graph: O(regions^2 * operators).
    for _ in range(len(regions) + 2):
      changed = False
      for region in regions:
        current = converted[region[0]]
        if not self._touches_target(region, converted):
          desired = False
        else:
          with_target = list(converted)
          with_source = list(converted)
          for index in region:
            with_target[index] = True
            with_source[index] = False
          desired = len(self.conversions(with_target)) <= len(
              self.conversions(with_source)
          )
        if desired != current:
          for index in region:
            converted[index] = desired
          changed = True
      if not changed:
        break

  def _rank_four_data(self, facts: _OpFacts) -> list[ir.Tensor]:
    return [
        tensor
        for tensor in self._present(facts.op, facts.data_positions)
        if ir_utils.rank(tensor) == RANK
    ]

  def _regions(self, free: Sequence[int]) -> list[list[int]]:
    """Connected regions of free operators linked by rank-four tensors."""
    members = set(free)
    neighbours: dict[int, set[int]] = {index: set() for index in free}
    for index in free:
      for tensor in self._rank_four_data(self.facts[index]):
        producer = tensor.defining_op
        other = None if producer is None else self.position[producer]
        if other in members:
          neighbours[index].add(other)
          neighbours[other].add(index)
    regions: list[list[int]] = []
    visited: set[int] = set()
    for start in free:
      if start in visited:
        continue
      region = []
      stack = [start]
      visited.add(start)
      while stack:
        index = stack.pop()
        region.append(index)
        for other in sorted(neighbours[index]):
          if other not in visited:
            visited.add(other)
            stack.append(other)
      regions.append(sorted(region))
    return regions

  def _touches_target(
      self, region: Iterable[int], converted: Sequence[bool]
  ) -> bool:
    """Whether `region` borders an NCHW operator or an NCHW port."""
    members = set(region)
    for index in members:
      facts = self.facts[index]
      for tensor in self._rank_four_data(facts):
        if tensor in self.inputs and self.public_input is TARGET:
          return True
        producer = tensor.defining_op
        if producer is not None:
          other = self.position[producer]
          if other not in members and converted[other]:
            return True
      for tensor in facts.op.outputs:
        if ir_utils.rank(tensor) != RANK:
          continue
        if tensor in self.outputs and self.public_output is TARGET:
          return True
        for user, position in tensor.users:
          other = self.position.get(user)
          if (
              other is not None
              and other not in members
              and converted[other]
              and position in self.facts[other].data_positions
          ):
            return True
    return False


def _padded(shape: Sequence[int]) -> tuple[int, ...]:
  """`shape` left-padded with ones to rank four (numpy broadcasting)."""
  return (1,) * (RANK - len(shape)) + tuple(shape)


def _dropped_orders(
    perm: Sequence[int], dropped: Sequence[int]
) -> tuple[list[int], list[int]]:
  """Surviving source axes in computed (permuted) order and in source order."""
  order = [axis for axis in perm if axis not in dropped]
  kept = [axis for axis in range(RANK) if axis not in dropped]
  return order, kept


def _shape_in_order(
    shape: Sequence[int], kept: Sequence[int], order: Sequence[int]
) -> tuple[int, ...]:
  """Reorders a lower-rank result `shape` (axes `kept`) into `order`."""
  return tuple(shape[kept.index(axis)] for axis in order)


# --------------------------------------------------------------- rewrite


def _permute_quantization(
    quantization: ir.Quantization, perm: Sequence[int], what: str
) -> ir.Quantization:
  """Quantization of a tensor whose axes are permuted by `perm`."""
  if isinstance(quantization, ir.PerChannelQuantization):
    return ir.PerChannelQuantization(
        scales=quantization.scales,
        zero_points=quantization.zero_points,
        quantized_dimension=list(perm).index(quantization.quantized_dimension),
    )
  if isinstance(quantization, ir.BlockWiseQuantization):
    raise LayoutError(
        f"{what} is block-wise quantized and cannot be permuted (the block"
        " axis must stay last); run the precision pass first so that it is"
        " dequantized explicitly."
    )
  return quantization


def _shift_quantization(
    quantization: ir.Quantization, offset: int
) -> ir.Quantization:
  """Per-channel quantization of a tensor left-padded by `offset` axes."""
  if isinstance(quantization, ir.PerChannelQuantization):
    return ir.PerChannelQuantization(
        scales=quantization.scales,
        zero_points=quantization.zero_points,
        quantized_dimension=quantization.quantized_dimension + offset,
    )
  return quantization


class _Rewriter:
  """Applies a plan to its subgraph."""

  def __init__(self, planner: _Planner, plan: LayoutPlan):
    self.planner = planner
    self.plan = plan
    self.subgraph = planner.subgraph
    self.options = planner.options
    self.public_input = planner.public_input
    self.public_output = planner.public_output
    self.shapes: dict[ir.Tensor, tuple[int, ...]] = {
        tensor: ir_utils.shape(tensor)
        for tensor in self.subgraph.tensors
        if tensor.shape is not None
    }
    self.stored: dict[ir.Tensor, Layout] = {}
    self.cache: dict[tuple[ir.Tensor, object], ir.Tensor] = {}
    self.perm_constants: dict[tuple[int, ...], ir.Tensor] = {}
    self.tagged: list[ir.Op] = []
    self.abandoned: list[ir.Tensor] = []
    self.ports_done: set[ir.Tensor] = set()
    # Internal tensors that replaced an output port as an operator's result
    # keep the port's declared source layout.
    self.source_override: dict[ir.Tensor, Layout] = {}

  def source(self, tensor: ir.Tensor) -> Layout:
    override = self.source_override.get(tensor)
    if override is not None:
      return override
    layout = self.planner.source_layout(tensor)
    return self.options.source_layout() if layout is None else layout

  def current(self, tensor: ir.Tensor) -> Layout:
    """The layout a rank-four tensor is stored in right now."""
    return self.stored.get(tensor) or self.source(tensor)

  def run(self) -> None:
    """Executes the layout rewrite on the subgraph."""
    for tensor in self.subgraph.inputs:
      if ir_utils.rank(tensor) != RANK:
        continue
      source = self.source(tensor)
      self.stored[tensor] = self.public_input
      if self.public_input != source:
        self._relayout_port(tensor, source, self.public_input)
    for facts, decision in zip(self.planner.facts, self.plan.decisions):
      if decision.converted:
        self._convert_op(facts)
      else:
        self._keep_op(facts)
    self._output_ports()
    for tensor in self.abandoned:
      ir_utils.remove_if_dead(tensor)
    for op in self.tagged:
      if not op.custom_options:
        op.set_custom_options(MARKER)

  def _relayout_port(
      self, tensor: ir.Tensor, source: Layout, public: Layout
  ) -> None:
    """Gives a port tensor its public layout (shape and quantization)."""
    perm = layout_lib.permutation(source, public)
    tensor.set_shape(
        layout_lib.permute_shape(self.shapes[tensor], source, public)
    )
    tensor.set_quantization(
        _permute_quantization(tensor.quantization, perm, repr(tensor.name))
    )

  # --------------------------------------------------------------- ops

  def _keep_op(self, facts: _OpFacts) -> None:
    """Keeps one operator in NHWC, converting its inputs to source layout."""
    op = facts.op
    for position, tensor in enumerate(op.inputs):
      if ir_utils.rank(tensor) != RANK:
        continue
      want = self.source(tensor)
      if self.current(tensor) != want:
        op.set_input(position, self._convert(tensor, want))
    for index, tensor in enumerate(op.outputs):
      if ir_utils.rank(tensor) == RANK:
        stored = self.source(tensor)
        if (
            tensor.is_subgraph_output
            and self.public_output != stored
            and not self.planner.is_foldable(tensor)
        ):
          internal = ir_utils.add_tensor_like(tensor, suffix=stored.value)
          self._redirect_producer(op, index, tensor, internal)
          self.stored[internal] = stored
          self._port_transpose(internal, tensor, stored, self.public_output)
        else:
          self.stored[tensor] = stored

  def _convert_op(self, facts: _OpFacts) -> None:
    """Converts one operator to compute in NCHW."""
    op = facts.op
    source = facts.source
    perm = layout_lib.permutation(source, TARGET)
    inputs = op.inputs
    for position in facts.data_positions:
      if position >= len(inputs):
        continue
      tensor = inputs[position]
      tensor_rank = ir_utils.rank(tensor)
      if tensor_rank == RANK:
        if self.current(tensor) != TARGET:
          op.set_input(position, self._convert(tensor, TARGET))
      elif tensor_rank and facts.layout_class is LayoutClass.AGNOSTIC:
        op.set_input(position, self._broadcast(tensor, source))
    if facts.spatial is not None:
      for position, weight_perm in sorted(facts.spatial.weights.items()):
        if position < len(inputs):
          op.set_input(position, self._weights(inputs[position], weight_perm))
      for position in facts.spatial.nhwc_vectors:
        if position < len(inputs):
          op.set_input(position, self._nhwc_vector(op, position, perm))
    if facts.remap is not None:
      facts.remap.apply(op, perm)
    for index, tensor in enumerate(op.outputs):
      tensor_rank = ir_utils.rank(tensor)
      if tensor_rank == RANK:
        self._convert_output(op, index, tensor, perm)
      elif facts.dropped:
        self._restore_axis_order(op, index, tensor, perm, facts.dropped)
    self.tagged.append(op)

  def _convert_output(
      self, op: ir.Op, index: int, tensor: ir.Tensor, perm: tuple[int, ...]
  ) -> None:
    """Moves a rank-four result of a converted operator to NCHW."""
    source = self.source(tensor)
    shape = layout_lib.permute_shape(self.shapes[tensor], source, TARGET)
    quantization = _permute_quantization(
        tensor.quantization, perm, repr(tensor.name)
    )
    if tensor.is_subgraph_output and self.public_output != TARGET:
      internal = ir_utils.add_tensor_like(
          tensor, suffix="nchw", shape=shape, quantization=quantization
      )
      self._redirect_producer(op, index, tensor, internal)
      self.stored[internal] = TARGET
      self._port_transpose(internal, tensor, TARGET, self.public_output)
      return
    tensor.set_shape(shape)
    tensor.set_quantization(quantization)
    self.stored[tensor] = TARGET

  def _redirect_producer(
      self, op: ir.Op, index: int, old: ir.Tensor, new: ir.Tensor
  ) -> None:
    """Makes `op` produce `new` and moves every use of `old` to it."""
    self.source_override[new] = self.source(old)
    users = old.users
    op.set_output(index, new)
    for user, position in users:
      user.set_input(position, new)

  def _port_transpose(
      self,
      internal: ir.Tensor,
      port: ir.Tensor,
      stored: Layout,
      public: Layout,
  ) -> None:
    """Produces output port `port` (public layout) from `internal`."""
    source = self.source(port)
    perm = layout_lib.permutation(stored, public)
    self._tag(
        ir_utils.insert_op(
            OpCode.TRANSPOSE, [internal, self._perm_constant(perm)], [port]
        )
    )
    port.set_shape(layout_lib.permute_shape(self.shapes[port], source, public))
    port.set_quantization(
        _permute_quantization(
            port.quantization,
            layout_lib.permutation(source, public),
            repr(port.name),
        )
    )
    self.stored[port] = public
    self.cache[(internal, public)] = port
    self.ports_done.add(port)

  def _restore_axis_order(
      self,
      op: ir.Op,
      index: int,
      tensor: ir.Tensor,
      perm: tuple[int, ...],
      dropped: tuple[int, ...],
  ) -> None:
    """Keeps a lower-rank result of a converted operator in source order."""
    order, kept = _dropped_orders(perm, dropped)
    if order == kept:
      return
    shape = _shape_in_order(self.shapes[tensor], kept, order)
    quantization = tensor.quantization
    if isinstance(quantization, ir.PerChannelQuantization):
      axis = kept[quantization.quantized_dimension]
      quantization = dataclasses.replace(
          quantization, quantized_dimension=order.index(axis)
      )
    internal = ir_utils.add_tensor_like(
        tensor, suffix="nchw", shape=shape, quantization=quantization
    )
    op.set_output(index, internal)
    restore = tuple(order.index(axis) for axis in kept)
    self._tag(
        ir_utils.insert_op(
            OpCode.TRANSPOSE, [internal, self._perm_constant(restore)], [tensor]
        )
    )

  def _output_ports(self) -> None:
    """Brings subgraph output ports to their public layout."""
    outputs = self.subgraph.outputs
    replaced = list(outputs)
    changed = False
    for position, tensor in enumerate(outputs):
      if ir_utils.rank(tensor) != RANK or tensor in self.ports_done:
        continue
      stored = self.current(tensor)
      if stored == self.public_output:
        continue
      producer = tensor.defining_op
      if (
          producer is None
          or tensor.is_subgraph_input
          or self.planner.is_foldable(tensor)
      ):
        # A port without a runtime producer of its own (input or foldable
        # constant).
        new = self._convert(tensor, self.public_output)
        new.set_name(tensor.name)
        replaced[position] = new
        changed = True
        continue
      internal = ir_utils.add_tensor_like(tensor, suffix=stored.value)
      self._redirect_producer(
          producer, tensor.defining_op_output_index, tensor, internal
      )
      self.stored[internal] = stored
      self._port_transpose(internal, tensor, stored, self.public_output)
    if changed:
      self.subgraph.set_outputs(replaced)

  # ------------------------------------------------------------ tensors

  def _tag(self, op: ir.Op) -> ir.Op:
    self.tagged.append(op)
    return op

  def _perm_constant(self, perm: Sequence[int]) -> ir.Tensor:
    perm = tuple(int(axis) for axis in perm)
    constant = self.perm_constants.get(perm)
    if constant is None:
      constant = ir_utils.add_constant(
          self.subgraph,
          np.array(perm, dtype=np.int32),
          name="perm_" + "".join(str(axis) for axis in perm),
      )
      self.perm_constants[perm] = constant
    return constant

  def _transpose(
      self, tensor: ir.Tensor, perm: Sequence[int], suffix: str
  ) -> ir.Tensor:
    """Inserts `TRANSPOSE(tensor, perm)` and returns its result."""
    shape = tensor.shape
    assert shape is not None
    result = ir_utils.add_tensor_like(
        tensor,
        suffix=suffix,
        shape=[shape[axis] for axis in perm],
        quantization=_permute_quantization(
            tensor.quantization, perm, repr(tensor.name)
        ),
    )
    self._tag(
        ir_utils.insert_op(
            OpCode.TRANSPOSE, [tensor, self._perm_constant(perm)], [result]
        )
    )
    return result

  def _convert(self, tensor: ir.Tensor, want: Layout) -> ir.Tensor:
    """`tensor` in layout `want` (cached; constants are permuted offline)."""
    key = (tensor, want)
    cached = self.cache.get(key)
    if cached is not None:
      return cached
    current = self.current(tensor)
    if current == want:
      return tensor
    perm = layout_lib.permutation(current, want)
    result = self._permuted_constant(tensor, perm, suffix=want.value)
    if result is None:
      result = self._transpose(tensor, perm, want.value)
    self.stored[result] = want
    self.cache[key] = result
    return result

  def _permuted_constant(
      self,
      tensor: ir.Tensor,
      perm: Sequence[int],
      *,
      suffix: str,
      padded: tuple[int, ...] | None = None,
  ) -> ir.Tensor | None:
    """A permuted copy of a constant (through its conversion chain).

    Args:
      tensor: A constant, or the end of a `DEQUANTIZE` / `CAST` chain from one.
      perm: The permutation.
      suffix: Name suffix of the new tensors.
      padded: Reshape the constant to this rank-four shape first (broadcast
        operands).

    Returns:
      The permuted value, or `None` if `tensor` is not foldable
      (`_Planner.is_foldable`).
    """
    if not self.planner.is_foldable(tensor):
      return None
    chain = ir_utils.constant_chain(tensor)
    assert chain is not None
    root, conversions = chain
    quantization = root.quantization
    array = ir_utils.constant_array(root)
    offset = 0
    if padded is not None:
      offset = RANK - array.ndim
      array = array.reshape(padded)
      quantization = _shift_quantization(quantization, offset)
    array = np.ascontiguousarray(np.transpose(array, perm))
    value = ir_utils.add_constant(
        self.subgraph,
        array,
        name=ir_utils.derived_name(root, suffix),
        element_type=root.element_type,
        quantization=_permute_quantization(quantization, perm, repr(root.name)),
    )
    for conversion in conversions:
      output = conversion.outputs[0]
      output_quantization = _shift_quantization(output.quantization, offset)
      result = ir_utils.add_tensor_like(
          output,
          suffix=suffix,
          shape=array.shape,
          quantization=_permute_quantization(
              output_quantization, perm, repr(output.name)
          ),
      )
      self._tag(
          ir_utils.insert_op(
              conversion.code,
              [value],
              [result],
              builtin_options=conversion.builtin_options,
          )
      )
      value = result
    self.abandoned.append(tensor)
    return value

  def _weights(self, tensor: ir.Tensor, perm: tuple[int, ...]) -> ir.Tensor:
    """A spatial operator's weight in the CoreAI layout."""
    key = (tensor, ("weights", perm))
    cached = self.cache.get(key)
    if cached is None:
      if ir_utils.rank(tensor) != len(perm):
        raise LayoutError(
            f"Weight {tensor.name!r} has shape {tensor.shape}; expected rank"
            f" {len(perm)}."
        )
      cached = self._permuted_constant(tensor, perm, suffix="coreai")
      if cached is None:
        cached = self._transpose(tensor, perm, "coreai")
      self.cache[key] = cached
    return cached

  def _nhwc_vector(
      self, op: ir.Op, position: int, perm: tuple[int, ...]
  ) -> ir.Tensor:
    """A constant `[N, H, W, C]` vector reordered like the activations."""
    tensor = op.inputs[position]
    if not tensor.is_constant or tensor.shape != (RANK,):
      raise LayoutError(
          f"Input {position} of {registry_lib.op_name(op)} must be a constant"
          f" rank-one shape of {RANK} entries, got {tensor.name!r}"
          f" {tensor.shape}."
      )
    key = (tensor, ("vector", perm))
    cached = self.cache.get(key)
    if cached is None:
      values = ir_utils.constant_array(tensor)
      cached = ir_utils.add_constant(
          self.subgraph,
          np.ascontiguousarray(values[list(perm)]),
          name=ir_utils.derived_name(tensor, "nchw"),
          element_type=tensor.element_type,
      )
      self.cache[key] = cached
      self.abandoned.append(tensor)
    return cached

  def _broadcast(self, tensor: ir.Tensor, source: Layout) -> ir.Tensor:
    """A lower-rank broadcast operand as a rank-four NCHW operand."""
    key = (tensor, ("broadcast", source))
    cached = self.cache.get(key)
    if cached is not None:
      return cached
    shape = tensor.shape
    assert shape is not None
    padded = _padded(shape)
    perm = layout_lib.permutation(source, TARGET)
    target = tuple(padded[axis] for axis in perm)
    result = self._permuted_constant(tensor, perm, suffix="nchw", padded=padded)
    if result is None:
      offset = RANK - len(shape)
      quantization = _shift_quantization(tensor.quantization, offset)
      if ir_utils.preserves_linear_order(padded, perm):
        result = self._reshape(
            tensor,
            target,
            _permute_quantization(quantization, perm, repr(tensor.name)),
        )
      else:
        result = self._transpose(
            self._reshape(tensor, padded, quantization), perm, "nchw"
        )
    self.stored[result] = TARGET
    self.cache[key] = result
    return result

  def _reshape(
      self,
      tensor: ir.Tensor,
      shape: Sequence[int],
      quantization: ir.Quantization,
  ) -> ir.Tensor:
    """Inserts `RESHAPE(tensor, shape)` and returns its result."""
    shape_constant = ir_utils.add_constant(
        self.subgraph,
        np.array(shape, dtype=np.int32),
        name=ir_utils.derived_name(tensor, "shape"),
    )
    result = ir_utils.add_tensor_like(
        tensor, suffix="rank4", shape=shape, quantization=quantization
    )
    options = schema_fb.ReshapeOptionsT()
    options.newShape = [int(dim) for dim in shape]
    self._tag(
        ir_utils.insert_op(
            OpCode.RESHAPE,
            [tensor, shape_constant],
            [result],
            builtin_options=options,
        )
    )
    return result


def layout_pass(
    model: ir.Model,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
) -> None:
  """Brings every subgraph of `model` into the CoreAI-lowering-ready layout.

  A `pipeline.Transform`; runs after shape inference and the precision pass.

  Args:
    model: The model, modified in place.
    options: Compiler options.
    registry: Operator registrations (layout traits).

  Raises:
    LayoutError: If a spatial operator cannot compute in NCHW (operands that
      are not rank-four NHWC, non-constant `TRANSPOSE_CONV` output shapes,
      block-wise quantized weights without explicit dequantization).
  """
  for subgraph in ir_utils.compute_subgraphs(model):
    if any(is_layout_ready(op) for op in subgraph.ops):
      continue
    planner = _Planner(subgraph, options, registry)
    _Rewriter(planner, planner.plan()).run()
