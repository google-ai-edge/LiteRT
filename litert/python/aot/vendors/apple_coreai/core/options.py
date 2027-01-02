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

"""Compiler configuration for the Apple CoreAI backend.

`CompilerOptions` separates three independent decisions:

*   computation: the activation precision and per-operator lowering choices;
*   the public interface: dtype and layout of the graph's input/output ports;
*   source declarations: the layout the source model's rank-four tensors are
    in (TFLite activations are NHWC unless declared otherwise).

This module has no SDK dependency so that the backend plugin can parse and
validate options without importing `coreai`.
"""

from collections.abc import Mapping
import dataclasses
import enum
import types
from typing import Any

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import layout

Layout = layout.Layout


class Precision(enum.Enum):
  """Precision of inter-operator activations."""

  PRESERVE = "preserve"
  """Keep the source dtypes; quantized tensors compute in float32."""

  FP16 = "fp16"
  """Compute every floating-point or quantized activation in float16."""


class IoDType(enum.Enum):
  """Dtype of the public input/output ports."""

  PRESERVE = "preserve"
  FP16 = "fp16"


class LayoutPolicy(enum.Enum):
  """Layout of rank-four activations or of the public ports."""

  PRESERVE = "preserve"
  NHWC = "nhwc"
  NCHW = "nchw"

  @property
  def layout(self) -> Layout | None:
    """The concrete layout, or `None` for `PRESERVE`."""
    if self is LayoutPolicy.PRESERVE:
      return None
    return Layout(self.value)


class PortKind(enum.Enum):
  """The two kinds of public graph ports."""

  INPUT = "input"
  OUTPUT = "output"


class LayoutPlanner(enum.Enum):
  """How operators are assigned to `activation_layout`."""

  COST = "cost"
  """Convert only where it does not add layout conversions (default).

  Spatial operators (`registry.LayoutClass.SPATIAL`) and ports declared in
  the target layout seed the conversion; layout-agnostic neighbours follow
  when that keeps the number of conversions minimal.
  """

  GREEDY = "greedy"
  """Convert every operator that can compute in the target layout."""


class RequantizePolicy(enum.Enum):
  """Where quantized tensors are re-quantized to their storage type."""

  PER_OP = "per_op"
  """After every operator, like TFLite's quantized kernels (default).

  Each quantized tensor is held in its storage type between operators, so
  the compiled graph reproduces TFLite's per-operator rounding.
  """

  BOUNDARY = "boundary"
  """Only at graph outputs.

  Quantized tensors flow between operators as floating values of the
  quantized compute dtype; constants and inputs are dequantized once.
  """


class Fp32Outputs(enum.Enum):
  """Where float32 output ports of a float16 graph are converted to float32."""

  HOST_CAST = "host_cast"
  """CoreAI returns float16; a `CAST` after the dispatch op converts (default).

  The Neural Engine cannot write float32 outputs, so an in-graph conversion
  makes CoreAI run it as a separate GPU step with two hand-offs per call. The
  `CAST` after the dispatch op runs on the CPU in LiteRT; the compiled model's
  ports keep their float32 type. Applies under `precision=FP16` with
  `io_dtype=PRESERVE` to outputs whose value is computed in float16.
  """

  IN_GRAPH = "in_graph"
  """The conversion stays inside the CoreAI graph."""


class ComputeUnit(enum.Enum):
  """Compute unit a device-compiled bundle prefers (`--preferred-compute`)."""

  AUTO = "auto"
  NEURAL_ENGINE = "neural_engine"
  GPU = "gpu"


LOWERING_CHOICES: Mapping[str, tuple[str, ...]] = types.MappingProxyType({
    "HARD_SWISH": ("composite", "primitive"),
    "SOFTMAX": ("guarded", "primitive"),
    "AVERAGE_POOL_2D": ("primitive", "composite"),
    "DEPTH_TO_SPACE": ("primitive", "composite"),
    "FULLY_CONNECTED": ("matmul", "conv"),
    "BATCH_MATMUL": ("matmul", "conv"),
    "DEQUANTIZE": ("dequantize", "blockwise_shift_scale", "materialize"),
    "EMBEDDING_LOOKUP": ("auto", "gather", "one_hot"),
    "STABLEHLO_COMPOSITE:odml.rms_norm": (
        "composite",
        "primitive",
        "decomposition",
    ),
})
"""Operators with alternative lowerings; the first choice is the default."""

_FIELD_ENUMS: Mapping[str, type[enum.Enum]] = types.MappingProxyType({
    "precision": Precision,
    "io_dtype": IoDType,
    "io_layout": LayoutPolicy,
    "activation_layout": LayoutPolicy,
    "source_input_layout": Layout,
    "source_output_layout": Layout,
    "source_activation_layout": Layout,
    "layout_planner": LayoutPlanner,
    "requantize": RequantizePolicy,
    "fp32_outputs": Fp32Outputs,
    "compute_unit": ComputeUnit,
})


@dataclasses.dataclass(frozen=True)
class CompilerOptions:
  """Validated, immutable compiler configuration.

  Attributes:
    precision: Precision of inter-operator activations.
    io_dtype: Dtype of the public ports; `FP16` requires `precision=FP16`.
    io_layout: Layout of rank-four public ports; `PRESERVE` keeps the source
      layout.
    activation_layout: Layout the layout pass extends the regions of spatial
      operators in (`NCHW`, the default, with `layout_planner` choosing which
      layout-agnostic operators join). Spatial operators always compute in NCHW;
      `PRESERVE` and `NHWC` keep every other operator in source order, so each
      spatial island gets its own pair of `TRANSPOSE`s.
    source_input_layout: Declared layout of rank-four input ports; defaults to
      `source_activation_layout`.
    source_output_layout: Declared layout of rank-four output ports; defaults to
      `source_activation_layout`.
    source_activation_layout: Declared layout of the source model's rank-four
      tensors; TFLite models are NHWC.
    layout_planner: How operators are assigned to `activation_layout`; see
      `LayoutPlanner`.
    requantize: Where quantized tensors are re-quantized; see
      `RequantizePolicy`. Under `precision=FP16` activations are float16 between
      operators regardless, so `BOUNDARY` is in effect (see
      `effective_requantize`).
    lowerings: Operator name to lowering choice; see `LOWERING_CHOICES`.
    fp32_outputs: Where float32 output ports of a float16 graph are converted;
      see `Fp32Outputs`.
    compute_unit: Preferred compute unit; see `ComputeUnit`.
    partition_cpu_ops: When `True`, keeps GPU-fallback ops (`TOPK_V2`,
      `ARG_MAX`, dynamic `SLICE`, and large `EMBEDDING_LOOKUP` tables) on LiteRT
      host CPU and outlines contiguous neural-network blocks into shared ANE
      `DISPATCH_OP` functions. Applies to unfiltered single-subgraph models and
      requires `io_dtype=PRESERVE` and `io_layout=PRESERVE`.
    host_cast_fp32_inputs: When `True` under `precision=FP16` and
      `io_dtype=PRESERVE`, moves `FLOAT32 -> FLOAT16` input casts (including
      `TRANSPOSE -> CAST`), `BOOL` inputs (reconstructed via `GREATER(inp, 0.5)`
      inside CoreAI), and eligible `INT32` `DYNAMIC_UPDATE_SLICE`
      `start_indices` (single-slice FP16 updates on axes `<= 2048`) onto LiteRT
      host CPU before `DISPATCH_OP`, avoiding CoreAI Metal GPU input-cast
      passes.
  """

  precision: Precision = Precision.PRESERVE
  io_dtype: IoDType = IoDType.PRESERVE
  io_layout: LayoutPolicy = LayoutPolicy.PRESERVE
  activation_layout: LayoutPolicy = LayoutPolicy.NCHW
  source_input_layout: Layout | None = None
  source_output_layout: Layout | None = None
  source_activation_layout: Layout | None = None
  layout_planner: LayoutPlanner = LayoutPlanner.COST
  requantize: RequantizePolicy = RequantizePolicy.PER_OP
  lowerings: Mapping[str, str] = dataclasses.field(default_factory=dict)
  fp32_outputs: Fp32Outputs = Fp32Outputs.HOST_CAST
  compute_unit: ComputeUnit = ComputeUnit.AUTO
  partition_cpu_ops: bool = False
  host_cast_fp32_inputs: bool = False

  def __post_init__(self):
    if not isinstance(self.partition_cpu_ops, bool):
      raise TypeError(
          f"partition_cpu_ops must be a bool, got {self.partition_cpu_ops!r}."
      )
    if not isinstance(self.host_cast_fp32_inputs, bool):
      raise TypeError(
          "host_cast_fp32_inputs must be a bool, got"
          f" {self.host_cast_fp32_inputs!r}."
      )
    for name, enum_type in _FIELD_ENUMS.items():
      value = getattr(self, name)
      if value is None and name.startswith("source_"):
        continue
      if not isinstance(value, enum_type):
        raise TypeError(
            f"{name} must be a {enum_type.__name__}, got {value!r}."
        )
    lowerings = dict(self.lowerings)
    for op, choice in lowerings.items():
      if op not in LOWERING_CHOICES:
        raise ValueError(
            f"No alternative lowerings for {op!r}; configurable operators:"
            f" {sorted(LOWERING_CHOICES)}."
        )
      if choice not in LOWERING_CHOICES[op]:
        raise ValueError(
            f"Unsupported lowering {op}={choice!r}; choices:"
            f" {LOWERING_CHOICES[op]}."
        )
    object.__setattr__(self, "lowerings", types.MappingProxyType(lowerings))
    if self.io_dtype is IoDType.FP16 and self.precision is not Precision.FP16:
      raise ValueError("io_dtype=fp16 requires precision=fp16.")
    if self.partition_cpu_ops and (
        self.io_dtype is not IoDType.PRESERVE
        or self.io_layout is not LayoutPolicy.PRESERVE
    ):
      raise ValueError(
          "partition_cpu_ops=True requires io_dtype=preserve and"
          " io_layout=preserve."
      )

  def __deepcopy__(self, memo: dict[int, Any]) -> "CompilerOptions":
    # Immutable, and `deepcopy` rejects the `MappingProxyType` of `lowerings`.
    del memo
    return self

  @property
  def fp16_activation(self) -> bool:
    """Whether activations are computed in float16."""
    return self.precision is Precision.FP16

  @property
  def quantized_compute_dtype(self) -> np.dtype:
    """The floating dtype quantized tensors are dequantized to."""
    return np.dtype(np.float16 if self.fp16_activation else np.float32)

  @property
  def host_cast_fp32_outputs(self) -> bool:
    """Whether float32 outputs computed in float16 are cast after dispatch."""
    return (
        self.fp32_outputs is Fp32Outputs.HOST_CAST
        and self.fp16_activation
        and self.io_dtype is IoDType.PRESERVE
    )

  @property
  def effective_requantize(self) -> RequantizePolicy:
    """The re-quantization policy in effect.

    `precision=FP16` keeps every floating or quantized activation in float16
    between operators, which is `RequantizePolicy.BOUNDARY` whatever
    `requantize` says; otherwise `requantize` applies.
    """
    if self.fp16_activation:
      return RequantizePolicy.BOUNDARY
    return self.requantize

  def lowering(self, op: str) -> str:
    """Returns the lowering choice for `op` (an entry of `LOWERING_CHOICES`)."""
    return self.lowerings.get(op, LOWERING_CHOICES[op][0])

  def source_layout(self, port: PortKind | None = None) -> Layout:
    """Declared layout of rank-four source tensors.

    Args:
      port: A public port kind, or `None` for internal activations. Ports
        inherit the activation layout unless declared separately.

    Returns:
      The declared layout.
    """
    activation = self.source_activation_layout or Layout.NHWC
    if port is PortKind.INPUT:
      return self.source_input_layout or activation
    if port is PortKind.OUTPUT:
      return self.source_output_layout or activation
    return activation

  def public_layout(self, port: PortKind) -> Layout:
    """Layout of a rank-four public port after compilation."""
    return self.io_layout.layout or self.source_layout(port)

  @property
  def target_activation_layout(self) -> Layout | None:
    """Layout eligible operators compute in, or `None` to keep source order."""
    return self.activation_layout.layout

  @classmethod
  def from_mapping(cls, values: Mapping[str, Any]) -> "CompilerOptions":
    """Builds options from plain values, e.g. a parsed configuration file.

    Enum-valued fields accept either the enum member or its string value;
    `source_*_layout` fields also accept `None`.

    Args:
      values: Field name to value.

    Returns:
      A validated `CompilerOptions` instance.

    Raises:
      ValueError: On unknown keys or unknown enum values.
    """
    known = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
      raise ValueError(
          f"Unknown compiler options {unknown}; valid options are"
          f" {sorted(known)}."
      )
    normalized: dict[str, Any] = {}
    for name, value in values.items():
      enum_type = _FIELD_ENUMS.get(name)
      if enum_type is None or isinstance(value, enum_type):
        normalized[name] = value
      elif value is None and name.startswith("source_"):
        normalized[name] = None
      else:
        try:
          normalized[name] = enum_type(value)
        except ValueError as error:
          choices = [member.value for member in enum_type]
          raise ValueError(
              f"{name} must be one of {choices}, got {value!r}."
          ) from error
    return cls(**normalized)
