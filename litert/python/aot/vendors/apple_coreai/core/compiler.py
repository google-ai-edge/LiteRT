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

"""Compiles a LiteRT model for Apple CoreAI into a LiteRT dispatch model.

`compile_model` is the entry point behind the AOT backend plugin. One LiteRT
IR model (`litert_model.Model`, backed by the C++ `LiteRtModelT`) is held in
process for the whole compilation:

1.  load the model and infer its shapes;
2.  run the IR transforms (`pipeline.run_transforms`), by default the
    composite, pattern, precision and layout passes (`transforms.defaults`);
3.  select the compile units (`select_units`): every subgraph a signature
    exposes, or the main subgraph of a model without signatures. A subgraph
    exposed by several signatures is compiled once and every signature keeps
    pointing at it. All units are checked up front (registered operators,
    static ports of a runtime-bindable element type, valid names), so a
    compilation either offloads every unit completely or fails before
    anything is compiled;
4.  lower every unit into one public graph of a single CoreAI module and
    compile the module into one deterministic `.aimodel` bundle in
    `work_dir`;
5.  read the port contract back from the compiled bundle
    (`aimodel_manifest.manifest_from_asset`, shared with the `aimodel_to_lcai`
    tool) and cross-check it against the IR's ports;
6.  pack the bundle into an LCAI container (`lcai_writer`), outline every unit
    into one dispatch op that carries the container as its asset under the
    unit's function name, stamp the model for Apple silicon and serialize it
    with 8-byte aligned bytecode. This is the layout `ApplyPluginWithPartition`
    produces, so the dispatch runtime's contract (function name = asset name,
    ports bound by order) is met by construction.
    Float32 output ports computed in float16 are returned as float16 and
    converted by a `CAST` after the dispatch op (`fp32_outputs=HOST_CAST`).

With `soc_model`, step 6 packs the bundle Apple's `coreai-build` compiled from
the portable one for that SoC (macOS only; the host is checked first).
`specialize_dispatch_model` does the same for a model already compiled without
`soc_model`, for example on Linux.

Function names derive from the subgraph (see `select_units`). They are
reserved in the module before lowering starts, so composite helper graphs
created along the way are renamed around them and a function never clashes
with a composite symbol.

Diagnostics are returned in `CompileReport`; lowering warnings are also
issued through the `warnings` module. Nothing is printed.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import operator
import os
import pathlib
import shutil
import types

import numpy as np

from litert.python.aot.core import aot_types
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import partition
from litert.python.aot.vendors.apple_coreai.core import pipeline
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.ops import all_ops
from litert.python.aot.vendors.apple_coreai.core.transforms import defaults
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir
from litert.vendors.apple_coreai.schema import lcai_manifest_schema_py_generated as lcai_fb
from litert.vendors.apple_coreai.tools import aimodel_device_compiler
from litert.vendors.apple_coreai.tools import aimodel_manifest
from litert.vendors.apple_coreai.tools import lcai_writer
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ASSET_NAME = "model" + coreai_adapter.ASSET_SUFFIX
"""Name of the `.aimodel` bundle created inside `work_dir`."""

SOC_MANUFACTURER = "Apple"
"""Manufacturer recorded in the build stamp of compiled models."""

SOC_MODEL = "APPLE_SILICON"
"""SoC model recorded in the build stamp of portable compiled models."""

BYTECODE_ALIGNMENT = 8
"""Alignment of the LCAI container in the serialized model (`ALIGNMENT`)."""

MAIN_SUBGRAPH_INDEX = 0

ModelInput = (
    bytes | bytearray | memoryview[int] | str | os.PathLike[str] | ir.Model
)
"""Accepted model forms: serialized bytes, a `.tflite` path or an IR model."""

LcaiFunction = lcai_writer.LcaiFunction
LcaiPort = lcai_writer.LcaiPort
Transform = pipeline.Transform

_LCAI_ELEMENT_TYPES: Mapping[str, int] = types.MappingProxyType({
    name: value
    for name, value in vars(lcai_fb.LcaiElementType).items()
    if isinstance(value, int) and not name.startswith("_")
})

BINDABLE_ELEMENT_TYPES: frozenset[int] = frozenset(
    aimodel_manifest.ELEMENT_TYPES.values()
)
"""`LcaiElementType`s the CoreAI dispatch runtime can bind to a port."""

_BINDABLE_NAMES: tuple[str, ...] = tuple(
    sorted(
        name
        for name, value in _LCAI_ELEMENT_TYPES.items()
        if value in BINDABLE_ELEMENT_TYPES
    )
)


class UnsupportedPortError(ValueError):
  """A port cannot cross the dispatch op boundary (dynamic or unbindable)."""


class ManifestMismatchError(RuntimeError):
  """Internal error: the compiled bundle's ports differ from the IR's."""


@dataclasses.dataclass(frozen=True)
class CompileUnit:
  """A subgraph selected for compilation and its public naming.

  Attributes:
    subgraph_index: Index of the source subgraph.
    function_name: CoreAI function (and dispatch op asset) name; see
      `select_units` for how it derives from the subgraph.
    input_names: Port names, in subgraph input order.
    output_names: Port names, in subgraph output order.
  """

  subgraph_index: int
  function_name: str
  input_names: tuple[str, ...]
  output_names: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class SubgraphReport:
  """Compilation outcome of one subgraph.

  Attributes:
    subgraph_index: Index of the compiled subgraph in the output model: its
      source index, minus the decomposition subgraphs pruned before it.
    function_name: Name of the compiled function (the dispatch op's asset), or
      the first partition's function name when split into multiple partitions.
    num_ops: Number of IR operators in the subgraph (after the transforms),
      including any host casts and CPU fallback ops.
    num_ops_offloaded: Number of operators compiled into the bundle.
    function: The port contract of the compiled function, in dispatch op port
      order.
    num_partitions_offloaded: Number of offloaded dispatch partitions in the
      subgraph.
  """

  subgraph_index: int
  function_name: str
  num_ops: int
  num_ops_offloaded: int
  function: LcaiFunction
  num_partitions_offloaded: int = 1

  @property
  def input_names(self) -> tuple[str, ...]:
    """Input port names, in dispatch op order."""
    return tuple(port.name for port in self.function.inputs)

  @property
  def output_names(self) -> tuple[str, ...]:
    """Output port names, in dispatch op order."""
    return tuple(port.name for port in self.function.outputs)

  def partition_stats(self) -> aot_types.SubgraphPartitionStats:
    """The subgraph's statistics in the AOT framework's format."""
    return aot_types.SubgraphPartitionStats(
        subgraph_index=self.subgraph_index,
        num_ops_offloaded=self.num_ops_offloaded,
        num_total_ops=self.num_ops,
        num_partitions_offloaded=self.num_partitions_offloaded,
    )


@dataclasses.dataclass(frozen=True)
class CompileReport:
  """What a compilation did, for logs and the AOT compilation report.

  Attributes:
    subgraphs: One entry per compiled subgraph, in subgraph index order.
    warnings: Messages of the lowering warnings, in emission order.
    soc_manufacturer: Manufacturer recorded in the build stamp.
    soc_model: SoC model recorded in the build stamp.
    bytecode_size: Size of the embedded LCAI container in bytes.
    num_composites: Number of distinct composite graphs in the module.
    partition_functions: When a single subgraph is partitioned into multiple
      dispatch functions, all `LcaiFunction` contracts stored in the shared
      container. Empty for whole-subgraph compilation.
  """

  subgraphs: tuple[SubgraphReport, ...]
  warnings: tuple[str, ...]
  soc_manufacturer: str
  soc_model: str
  bytecode_size: int
  num_composites: int
  partition_functions: tuple[LcaiFunction, ...] = ()

  @property
  def function_names(self) -> tuple[str, ...]:
    """Functions of the compiled bundle, in subgraph or partition order."""
    return tuple(function.name for function in self.functions)

  @property
  def functions(self) -> tuple[LcaiFunction, ...]:
    """The port contract recorded in the container, in container order."""
    if self.partition_functions:
      return self.partition_functions
    return tuple(subgraph.function for subgraph in self.subgraphs)

  def partition_stats(self) -> aot_types.PartitionStats:
    """Per-subgraph statistics in the AOT framework's format."""
    return aot_types.PartitionStats(
        subgraph_stats=[
            subgraph.partition_stats() for subgraph in self.subgraphs
        ]
    )

  def summary(self) -> str:
    """A human-readable, multi-line description of the compilation."""
    lines = [
        f"Compiled {len(self.subgraphs)} subgraph(s) for"
        f" {self.soc_manufacturer}/{self.soc_model};"
        f" {self.bytecode_size} bytecode bytes,"
        f" {self.num_composites} composite graph(s)."
    ]
    for subgraph in self.subgraphs:
      if self.partition_functions:
        names = [function.name for function in self.partition_functions]
        lines.append(
            f"  subgraph {subgraph.subgraph_index} -> {names}:"
            f" {subgraph.num_ops_offloaded}/{subgraph.num_ops} operators"
            f" offloaded across {subgraph.num_partitions_offloaded}"
            " partition(s)"
        )
      else:
        lines.append(
            f"  subgraph {subgraph.subgraph_index} ->"
            f" {subgraph.function_name!r}:"
            f" {subgraph.num_ops_offloaded}/{subgraph.num_ops} operators"
            f" offloaded; inputs {list(subgraph.input_names)}; outputs"
            f" {list(subgraph.output_names)}"
        )
    for message in self.warnings:
      lines.append(f"  warning: {message}")
    return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class CompileResult:
  """The product of `compile_model`.

  Attributes:
    model_bytes: The serialized dispatch model (a complete `.tflite` file whose
      dispatch ops carry the LCAI container as bytecode).
    report: Diagnostics, including the port contract of every function.
    aimodel_path: The compiler's `.aimodel` bundle inside `work_dir`, from which
      the container was packed.
  """

  model_bytes: bytes
  report: CompileReport
  aimodel_path: pathlib.Path


def lcai_element_type(element_type: ir.ElementType) -> int:
  """The `LcaiElementType` (= TFLite `TensorType`) of an IR element type.

  LiteRT and TFLite number their element types differently; both name them
  alike (`FLOAT32`, `INT4`, ...), so the mapping goes through the name.

  Args:
    element_type: The LiteRT element type to convert.

  Returns:
    The corresponding `LcaiElementType` integer value.

  Raises:
    UnsupportedPortError: If LCAI has no counterpart for `element_type`.
  """
  element_type = ir.ElementType(element_type)
  value = _LCAI_ELEMENT_TYPES.get(element_type.name)
  if value is None:
    raise UnsupportedPortError(
        f"Element type {element_type.name} has no LCAI counterpart."
    )
  return value


def load_model(model: ModelInput) -> ir.Model:
  """Returns `model` as an IR model.

  Args:
    model: Serialized `.tflite` bytes, a `.tflite` path, or an IR model
      (returned as is; `compile_model` consumes it).

  Returns:
    The loaded `ir.Model`.

  Raises:
    TypeError: If `model` has none of the accepted types.
  """
  if isinstance(model, ir.Model):
    return model
  if isinstance(model, (bytes, bytearray, memoryview)):
    return ir.Model.load_from_bytes(model)
  if isinstance(model, (str, os.PathLike)):
    return ir.Model.load_from_file(model)
  raise TypeError(
      "model must be .tflite bytes, a path or an ir.Model, got"
      f" {type(model).__name__}."
  )


def select_units(
    model: ir.Model,
    *,
    signatures: Sequence[str] | None = None,
    subgraph_indices: Sequence[int] | None = None,
    _decomp_indices: frozenset[int] | None = None,
) -> tuple[CompileUnit, ...]:
  """Chooses the subgraphs to compile and their public names.

  The compile unit is the subgraph. By default every subgraph that a signature
  exposes is selected, each once however many signatures expose it; a model
  without signatures contributes its main subgraph. The placeholder
  signature the LiteRT loader adds to models without signatures
  (`ir.DEFAULT_SIGNATURE_KEY`, `ir.Signature.is_placeholder`) is ignored.

  Naming is a function of the model alone:

  *   The function of a subgraph exposed by exactly one signature is named by
      that signature's key; otherwise by the subgraph's name, or
      `subgraph_<index>` for an unnamed subgraph. If selected subgraphs would
      share a name, every holder of the name gets `_<subgraph index>`
      appended (again while a clash remains), so function names are unique.
  *   Port names come from the exposing signature when exactly one signature
      exposes the subgraph (matched by tensor, so they follow subgraph port
      order), otherwise from the tensor names; unnamed tensors fall back to
      `input_<i>` / `output_<i>`.

  Args:
    model: The model.
    signatures: Signature keys whose subgraphs to compile; mutually exclusive
      with `subgraph_indices`.
    subgraph_indices: Subgraph indices to compile.
    _decomp_indices: Precomputed composite decomposition subgraph indices to
      exclude; if `None`, computed from `model`.

  Returns:
    The units, in subgraph index order.

  Raises:
    ValueError: If the model has no subgraphs, both selectors are given, a
      selector names an unknown, duplicate, or decomposition subgraph entry, or
      a subgraph has duplicate port names.
  """
  subgraphs = model.subgraphs
  if not subgraphs:
    raise ValueError("The model has no subgraphs.")
  if signatures is not None and subgraph_indices is not None:
    raise ValueError("Pass either signatures or subgraph_indices, not both.")
  exposing = _signatures_by_subgraph(model)

  if signatures is not None:
    selected = _subgraphs_of_signatures(model, signatures)
  elif subgraph_indices is not None:
    selected = _validated_subgraph_indices(subgraph_indices, len(subgraphs))
  elif exposing:
    selected = sorted(exposing)
  else:
    selected = [MAIN_SUBGRAPH_INDEX]
  decomp = (
      _decomposition_subgraph_indices(model)
      if _decomp_indices is None
      else _decomp_indices
  )
  bad_decomp = [index for index in selected if index in decomp]
  if bad_decomp:
    raise ValueError(
        f"Subgraphs {bad_decomp} are STABLEHLO_COMPOSITE decomposition"
        " subgraphs and cannot be compiled as standalone units."
    )

  names = _unique_function_names({
      index: _candidate_name(subgraphs[index], exposing.get(index, []))
      for index in selected
  })
  return tuple(
      _unit(subgraphs[index], exposing.get(index, []), names[index])
      for index in selected
  )


def compile_model(
    model: ModelInput,
    *,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry | None = None,
    work_dir: str | os.PathLike[str],
    signatures: Sequence[str] | None = None,
    subgraph_indices: Sequence[int] | None = None,
    transforms: Sequence[Transform] | None = None,
    soc_model: str | None = None,
) -> CompileResult:
  """Compiles `model` for Apple CoreAI.

  Args:
    model: The source model: serialized `.tflite` bytes, a `.tflite` path, or an
      IR model. An IR model is transformed in place and consumed by the final
      serialization; pass bytes or a path to keep the source intact.
    options: Compiler options.
    registry: Operator translators; `None` uses `all_ops.default_registry()`
      (every operator of `core/ops`).
    work_dir: Directory for the `.aimodel` bundle; created if missing. The
      bundle is written to `work_dir / ASSET_NAME`, replacing any previous one.
    signatures: Signature keys to compile; see `select_units`.
    subgraph_indices: Subgraph indices to compile; see `select_units`.
    transforms: IR passes run after shape inference and before lowering; `None`
      runs `defaults.default_transforms()` (the composite inlining and pattern
      rewrite passes, then the precision and layout passes), `()` runs none.
    soc_model: A device SoC (`aimodel_device_compiler.SOC_PLATFORMS`) to compile
      the bundle for with `options.compute_unit`; `None` packs the portable
      bundle.

  Returns:
    The dispatch model and its report.

  Raises:
    TypeError: If `options` or `model` has an invalid type.
    lowering.UnsupportedOpError: If a selected subgraph holds an operator
      without a registered translator (nothing is compiled).
    UnsupportedPortError: If a port is dynamic or of an element type the
      dispatch runtime cannot bind (nothing is compiled).
    ValueError: On invalid selectors or names, or models the
      lowering rejects.
    ManifestMismatchError: If the compiled bundle's ports differ from the IR's
      (an internal error).
    aimodel_device_compiler.DeviceCompilationError: With `soc_model`, if this
      host cannot run `coreai-build` (checked before lowering) or the device
      compilation fails.
  """
  if not isinstance(options, options_lib.CompilerOptions):
    raise TypeError(
        f"options must be a CompilerOptions, got {type(options).__name__}."
    )
  if soc_model is not None:
    if soc_model not in aimodel_device_compiler.SOC_PLATFORMS:
      raise ValueError(
          f"Unsupported soc_model {soc_model!r}; expected one of"
          f" {list(aimodel_device_compiler.SOC_PLATFORMS)}."
      )
    aimodel_device_compiler.check_device_compilation_host()
  ir_model = load_model(model)
  decomp_indices = _decomposition_subgraph_indices(ir_model)
  ir_model.infer_shapes()
  if (
      options.partition_cpu_ops
      and signatures is None
      and subgraph_indices is None
      and len(ir_model.subgraphs) == 1
  ):
    inferred_bytes = ir_model.serialize()
    orig_fb = schema_fb.ModelT.InitFromObj(
        schema_fb.Model.GetRootAs(inferred_bytes, 0)
    )
    plan = partition.plan_ane_partitions(orig_fb)
    if plan is not None:
      sub_bytes = partition.build_ane_subgraphs_model(orig_fb, plan)
      sub_options = dataclasses.replace(options, partition_cpu_ops=False)
      sub_result = compile_model(
          sub_bytes,
          options=sub_options,
          registry=registry,
          work_dir=work_dir,
          transforms=transforms,
          soc_model=soc_model,
      )
      container, host_cast_inputs, host_cast_outputs = (
          _extract_partition_artifacts(sub_result.model_bytes, orig_fb, plan)
      )
      stamp_soc_model = soc_model or SOC_MODEL
      stitched_bytes = partition.stitch_dispatched_model(
          orig_fb,
          plan,
          container,
          host_cast_inputs,
          host_cast_outputs,
          SOC_MANUFACTURER,
          stamp_soc_model,
          BYTECODE_ALIGNMENT,
      )
      return CompileResult(
          model_bytes=stitched_bytes,
          report=_build_stitched_report(
              sub_result.report,
              plan,
              host_cast_inputs,
              host_cast_outputs,
          ),
          aimodel_path=sub_result.aimodel_path,
      )
    # `serialize()` consumes `ir_model`; reload the shape-inferred model.
    ir_model = load_model(inferred_bytes)
    decomp_indices = _decomposition_subgraph_indices(ir_model)
  if registry is None:
    registry = all_ops.default_registry()
  if transforms is None:
    transforms = defaults.default_transforms()
  pipeline.run_transforms(ir_model, options, registry, transforms)
  # Transforms may add composites (e.g. `odml.rms_norm`) with decomposition
  # subgraphs of their own; those are not units and must be pruned too.
  decomp_indices |= _decomposition_subgraph_indices(ir_model)
  units = select_units(
      ir_model,
      signatures=signatures,
      subgraph_indices=subgraph_indices,
      _decomp_indices=decomp_indices,
  )
  subgraphs = [ir_model.subgraph(unit.subgraph_index) for unit in units]
  detach_inputs = (
      options.host_cast_fp32_inputs
      and options.fp16_activation
      and options.io_dtype is options_lib.IoDType.PRESERVE
  )
  host_input_casts = [
      _detach_fp32_input_casts(subgraph) if detach_inputs else ()
      for subgraph in subgraphs
  ]
  host_casts = [
      _detach_fp32_output_casts(subgraph)
      if options.host_cast_fp32_outputs
      else ()
      for subgraph in subgraphs
  ]
  expected = [
      _check_unit(unit, subgraph, registry)
      for unit, subgraph in zip(units, subgraphs, strict=True)
  ]
  work_dir = pathlib.Path(work_dir)
  work_dir.mkdir(parents=True, exist_ok=True)
  asset_path = work_dir / ASSET_NAME

  warning_log = lowering.WarningLog()
  with coreai_adapter.module_scope() as scope:
    # Functions win over composite helper symbols, whatever the helpers are
    # called and whenever they are created.
    scope.reserve_names(unit.function_name for unit in units)
    composite_cache = composites.CompositeCache(scope)
    for unit, subgraph in zip(units, subgraphs, strict=True):
      lowering.lower_subgraph(
          subgraph,
          scope=scope,
          graph_name=unit.function_name,
          input_names=unit.input_names,
          output_names=unit.output_names,
          registry=registry,
          options=options,
          composites=composite_cache,
          warning_log=warning_log,
      )
  coreai_adapter.compile_to_asset(scope.module, asset_path)

  functions = aimodel_manifest.manifest_from_asset(
      asset_path, [unit.function_name for unit in units]
  )
  check_manifest(functions, expected, asset_path)
  if soc_model is None:
    container = lcai_writer.write_lcai_container(asset_path, functions)
  else:
    container = _compile_for_device(
        asset_path, functions, soc_model, options.compute_unit.value
    )

  reports = []
  buffer_id = ir_model.register_buffer(container)
  for unit, subgraph, function, in_cast_positions, cast_positions in zip(
      units, subgraphs, functions, host_input_casts, host_casts, strict=True
  ):
    num_ops = len(subgraph.ops)
    dispatch_op = subgraph.outline_to_dispatch_op()
    ir_model.attach_asset(dispatch_op, buffer_id, unit.function_name)
    _attach_host_input_casts(subgraph, dispatch_op, in_cast_positions)
    _attach_host_casts(subgraph, cast_positions)
    reports.append(
        SubgraphReport(
            subgraph_index=unit.subgraph_index,
            function_name=unit.function_name,
            num_ops=num_ops + len(in_cast_positions) + len(cast_positions),
            num_ops_offloaded=num_ops,
            function=function,
        )
    )
  if decomp_indices:
    _prune_decomposition_subgraphs(ir_model, decomp_indices)
    # Pruning shifts later subgraphs down; report the final positions.
    reports = [
        dataclasses.replace(report, subgraph_index=subgraph.index)
        for report, subgraph in zip(reports, subgraphs, strict=True)
    ]
  stamp_soc_model = soc_model or SOC_MODEL
  ir_model.set_build_stamp(SOC_MANUFACTURER, stamp_soc_model)
  model_bytes = ir_model.serialize(bytecode_alignment=BYTECODE_ALIGNMENT)
  return CompileResult(
      model_bytes=model_bytes,
      report=CompileReport(
          subgraphs=tuple(reports),
          warnings=warning_log.messages,
          soc_manufacturer=SOC_MANUFACTURER,
          soc_model=stamp_soc_model,
          bytecode_size=len(container),
          num_composites=len(composite_cache),
      ),
      aimodel_path=asset_path,
  )


def _build_stitched_report(
    sub_report: CompileReport,
    plan: partition.PartitionPlan,
    host_cast_inputs: Sequence[Sequence[bool]],
    host_cast_outputs: Sequence[Sequence[bool]],
) -> CompileReport:
  """Builds a single-subgraph `CompileReport` for a stitched partition model."""
  num_ops_offloaded = sum(sg.num_ops_offloaded for sg in sub_report.subgraphs)
  num_host_casts = sum(
      sum(flags) for flags in host_cast_inputs
  ) + sum(sum(flags) for flags in host_cast_outputs)
  num_total_ops = (
      num_ops_offloaded + num_host_casts + len(plan.cpu_op_indices)
  )
  stitched_subgraph = SubgraphReport(
      subgraph_index=MAIN_SUBGRAPH_INDEX,
      function_name=sub_report.subgraphs[0].function_name,
      num_ops=num_total_ops,
      num_ops_offloaded=num_ops_offloaded,
      function=sub_report.subgraphs[0].function,
      num_partitions_offloaded=len(plan.ane_clusters),
  )
  return CompileReport(
      subgraphs=(stitched_subgraph,),
      warnings=sub_report.warnings,
      soc_manufacturer=sub_report.soc_manufacturer,
      soc_model=sub_report.soc_model,
      bytecode_size=sub_report.bytecode_size,
      num_composites=sub_report.num_composites,
      partition_functions=sub_report.functions,
  )


def _extract_partition_artifacts(
    compiled_sub_bytes: bytes,
    orig_fb: schema_fb.ModelT,
    plan: partition.PartitionPlan,
) -> tuple[bytes, list[list[bool]], list[list[bool]]]:
  """Extracts the shared LCAI container and per-cluster host-cast flags."""
  sub_ir = ir.Model.load_from_bytes(compiled_sub_bytes)
  orig_tensors = orig_fb.subgraphs[0].tensors or []
  container: bytes | None = None
  host_cast_inputs: list[list[bool]] = []
  host_cast_outputs: list[list[bool]] = []
  for sg_idx, cluster in enumerate(plan.ane_clusters):
    sub_sg = sub_ir.subgraph(sg_idx)
    dispatch_ops = [op for op in sub_sg.ops if op.is_dispatch_op]
    if len(dispatch_ops) != 1:
      raise RuntimeError(
          f"Expected 1 DISPATCH_OP in subgraph {sg_idx}, got"
          f" {len(dispatch_ops)}."
      )
    disp_op = dispatch_ops[0]
    if container is None:
      opts = disp_op.dispatch_options()
      if opts is None:
        raise RuntimeError("Compiled partition DISPATCH_OP has no LCAI asset.")
      container = compiled_sub_bytes[
          opts.bytecode_offset : opts.bytecode_offset + opts.bytecode_size
      ]
    in_flags: list[bool] = []
    for disp_in, orig_in_idx in zip(
        disp_op.inputs, cluster.input_tensors, strict=True
    ):
      orig_type = int(orig_tensors[orig_in_idx].type)
      needs_cast = (
          disp_in.element_type == ir.ElementType.FLOAT16
          and orig_type in (
              schema_fb.TensorType.FLOAT32,
              schema_fb.TensorType.INT32,
              schema_fb.TensorType.BOOL,
          )
      )
      in_flags.append(needs_cast)
    host_cast_inputs.append(in_flags)
    out_flags: list[bool] = []
    for disp_out, orig_out_idx in zip(
        disp_op.outputs, cluster.output_tensors, strict=True
    ):
      orig_type = int(orig_tensors[orig_out_idx].type)
      needs_cast = (
          disp_out.element_type == ir.ElementType.FLOAT16
          and orig_type == schema_fb.TensorType.FLOAT32
      )
      out_flags.append(needs_cast)
    host_cast_outputs.append(out_flags)
  if container is None:
    raise RuntimeError("No LCAI container extracted from compiled partitions.")
  return container, host_cast_inputs, host_cast_outputs


def specialize_dispatch_model(
    model: bytes | str | os.PathLike[str],
    *,
    work_dir: str | os.PathLike[str],
    soc_model: str,
    compute_unit: str,
) -> bytes:
  """Compiles a model `compile_model` wrote without `soc_model` for one SoC.

  Every `DISPATCH_OP` must carry a portable LCAI container. Each container is
  extracted to `work_dir / f"model_{i}.aimodel"` (which must not exist),
  compiled with `coreai-build` for `soc_model` and `compute_unit` (a
  `ComputeUnit` value), and replaced by one that packs the compiled bundle.
  The build stamp becomes `("Apple", soc_model)`; everything else is kept.

  Args:
    model: Portable `.tflite` model bytes or path.
    work_dir: Scratch directory for extracted `.aimodel` bundles.
    soc_model: Target Apple SoC architecture (key of `SOC_PLATFORMS`).
    compute_unit: Target `ComputeUnit` value.

  Returns:
    The serialized specialized model.

  Raises:
    aimodel_device_compiler.DeviceCompilationError: If this host cannot run
      `coreai-build` (checked first) or a device compilation fails.
    ValueError: If the model has no `DISPATCH_OP`, a `DISPATCH_OP` carries no
      LCAI container, or a container is already compiled.
  """
  aimodel_device_compiler.check_device_compilation_host()
  if not isinstance(model, bytes):
    model = pathlib.Path(model).read_bytes()
  ir_model = ir.Model.load_from_bytes(model)
  ops_by_range = collections.defaultdict(list)
  for subgraph in ir_model.subgraphs:
    for op in subgraph.ops:
      if not op.is_dispatch_op:
        continue
      options = op.dispatch_options()
      if options is None:
        raise ValueError(
            "DISPATCH_OP is missing dispatch options (no LCAI container)."
        )
      key = (options.bytecode_offset, options.bytecode_size)
      ops_by_range[key].append((op, options.name))
  if not ops_by_range:
    raise ValueError("The model has no DISPATCH_OP to specialize.")
  with memoryview(model) as model_view:
    validated: list[
        tuple[
            memoryview[int],
            lcai_writer.ParsedContainer,
            list[tuple[ir.Op, str]],
        ]
    ] = []
    for (offset, size), ops in ops_by_range.items():
      if offset < 0 or size < 0 or offset + size > len(model_view):
        raise ValueError(
            f"DISPATCH_OP bytecode range [{offset}, {offset + size}) is out of"
            f" bounds for model of size {len(model_view)}."
        )
      container = model_view[offset : offset + size]
      parsed = lcai_writer.parse_lcai_container(container)
      if parsed.compiled_soc is not None:
        raise ValueError(
            f"The model is already compiled for {parsed.compiled_soc}."
        )
      validated.append((container, parsed, ops))
    work_dir = pathlib.Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for index, (container, parsed, ops) in enumerate(validated):
      aimodel_path = work_dir / f"model_{index}.aimodel"
      lcai_writer.extract_lcai_container(container, aimodel_path)
      compiled = _compile_for_device(
          aimodel_path, parsed.functions, soc_model, compute_unit
      )
      buffer_id = ir_model.register_buffer(compiled)
      for op, name in ops:
        ir_model.attach_asset(op, buffer_id, name)
  ir_model.set_build_stamp(SOC_MANUFACTURER, soc_model, overwrite=True)
  return ir_model.serialize(bytecode_alignment=BYTECODE_ALIGNMENT)


def _compile_for_device(
    aimodel_path: pathlib.Path,
    functions: Sequence[LcaiFunction],
    soc_model: str,
    compute_unit: str,
) -> bytes:
  """Compiles a portable bundle for `soc_model`; returns its LCAI container."""
  # Replaces any `.aimodelc` next to `aimodel_path`.
  bundle_path = aimodel_path.with_suffix(".aimodelc")
  shutil.rmtree(bundle_path, ignore_errors=True)
  aimodel_device_compiler.compile_for_device(
      aimodel_path, bundle_path, soc_model, compute_unit=compute_unit
  )
  return lcai_writer.write_lcai_container(bundle_path, functions)


def _is_detachable_fp32_to_fp16_cast(op: ir.Op) -> bool:
  return (
      op.code == ir.OpCode.CAST
      and len(op.inputs) == 1
      and len(op.outputs) == 1
      and op.outputs[0].element_type == ir.ElementType.FLOAT16
      and not op.outputs[0].is_subgraph_output
  )


def _is_fp16_compatible_dus_start(inp: ir.Tensor) -> bool:
  """Whether `inp` is an `INT32` `DYNAMIC_UPDATE_SLICE` index exact in FP16."""
  if inp.element_type != ir.ElementType.INT32 or inp.is_subgraph_output:
    return False
  users = list(inp.users)
  if not users:
    return False
  for op, pos in users:
    if op.code != ir.OpCode.DYNAMIC_UPDATE_SLICE or pos != 2:
      return False
    if len(op.inputs) < 3:
      return False
    operand, update = op.inputs[0], op.inputs[1]
    if operand.element_type != ir.ElementType.FLOAT16:
      return False
    op_shape = operand.shape
    upd_shape = update.shape
    if (
        op_shape is None
        or upd_shape is None
        or len(op_shape) != len(upd_shape)
        or inp.shape != (len(op_shape),)
    ):
      return False
    updated_axes = [
        i for i, (u, n) in enumerate(zip(upd_shape, op_shape)) if u < n
    ]
    if not updated_axes:
      return False
    if any(s <= 0 for s in upd_shape):
      return False
    if not all(upd_shape[i] == 1 and op_shape[i] <= 2048 for i in updated_axes):
      return False
  return True


def _detach_input_cast(inp: ir.Tensor) -> ir.ElementType | None:
  """Moves non-`FLOAT16` input conversions out of the CoreAI graph.

  Handles:
  - `FLOAT32 -> CAST(f16)` and `FLOAT32 -> TRANSPOSE -> CAST(f16)`
  - `BOOL` inputs (replaced by `GREATER(inp_f16, 0.5)` inside the ANE graph)
  - `INT32` `DYNAMIC_UPDATE_SLICE` start indices for FP16 single-slice updates
    on axes of size <= 2048 (exact in `FLOAT16`).

  Args:
    inp: Subgraph input tensor to inspect and rewrite in place.

  Returns:
    The original `ir.ElementType` if `inp` was narrowed to `FLOAT16`, otherwise
    `None`.
  """
  if inp.is_subgraph_output:
    return None
  orig_type = inp.element_type
  users = [op for op, _ in inp.users]
  if not users:
    return None

  if orig_type == ir.ElementType.BOOL:
    subgraph = inp.subgraph
    inp.set_element_type(ir.ElementType.FLOAT16)
    half = ir_utils.add_constant(
        subgraph,
        np.array(0.5, dtype=np.float16),
        name=ir_utils.derived_name(inp, "half"),
    )
    bool_out = subgraph.add_tensor(
        shape=ir_utils.shape(inp),
        element_type=ir.ElementType.BOOL,
        name=ir_utils.derived_name(inp, "bool"),
    )
    subgraph.replace_all_uses(inp, bool_out)
    subgraph.add_op(ir.OpCode.GREATER, [inp, half], [bool_out], index=0)
    return orig_type

  if _is_fp16_compatible_dus_start(inp):
    inp.set_element_type(ir.ElementType.FLOAT16)
    return orig_type

  if orig_type != ir.ElementType.FLOAT32:
    return None
  direct_casts: list[ir.Op] = []
  transposed_casts: list[tuple[ir.Tensor, list[ir.Op]]] = []
  for op in users:
    if _is_detachable_fp32_to_fp16_cast(op):
      direct_casts.append(op)
      continue
    if (
        op.code == ir.OpCode.TRANSPOSE
        and op.inputs
        and op.inputs[0] == inp
        and len(op.outputs) == 1
        and op.outputs[0].element_type == ir.ElementType.FLOAT32
        and not op.outputs[0].is_subgraph_output
    ):
      t_out = op.outputs[0]
      t_users = [u for u, _ in t_out.users]
      if t_users and all(_is_detachable_fp32_to_fp16_cast(u) for u in t_users):
        transposed_casts.append((t_out, t_users))
        continue
    return None
  subgraph = inp.subgraph
  inp.set_element_type(ir.ElementType.FLOAT16)
  for op in direct_casts:
    cast_out = op.outputs[0]
    subgraph.replace_all_uses(cast_out, inp)
    subgraph.remove_op(op)
    subgraph.remove_tensor(cast_out)
  for t_out, t_users in transposed_casts:
    t_out.set_element_type(ir.ElementType.FLOAT16)
    for op in t_users:
      cast_out = op.outputs[0]
      subgraph.replace_all_uses(cast_out, t_out)
      subgraph.remove_op(op)
      subgraph.remove_tensor(cast_out)
  return orig_type


def _detach_fp32_input_casts(
    subgraph: ir.Subgraph,
) -> tuple[tuple[int, ir.ElementType], ...]:
  """Makes eligible non-float16 input ports accept float16."""
  inputs = subgraph.inputs
  detached: dict[ir.Tensor, ir.ElementType] = {}
  for inp in dict.fromkeys(inputs):
    orig_type = _detach_input_cast(inp)
    if orig_type is not None:
      detached[inp] = orig_type
  return tuple(
      (position, detached[inp])
      for position, inp in enumerate(inputs)
      if inp in detached
  )


def _attach_host_input_casts(
    subgraph: ir.Subgraph,
    dispatch_op: ir.Op,
    positions: Sequence[tuple[int, ir.ElementType]],
) -> None:
  """Restores original input port dtypes by inserting host `CAST(-> fp16)`."""
  inputs = subgraph.inputs
  seen: set[ir.Tensor] = set()
  for position, orig_type in positions:
    inp = inputs[position]
    if inp in seen:
      continue
    seen.add(inp)
    inp.set_element_type(orig_type)
    fp16 = subgraph.add_tensor(
        shape=ir_utils.shape(inp),
        element_type=ir.ElementType.FLOAT16,
        name=ir_utils.derived_name(inp, "fp16"),
    )
    subgraph.add_op(ir.OpCode.CAST, [inp], [fp16], index=0)
    for idx, t in enumerate(dispatch_op.inputs):
      if t == inp:
        dispatch_op.set_input(idx, fp16)


def _detach_cast(output: ir.Tensor) -> bool:
  """Moves the float32 conversion feeding the output port `output` out.

  Handles the two forms the transforms leave at a float32 port computed in
  float16: `value -> CAST(float16 -> float32) -> output`, and, after the layout
  pass converted the `CAST` to NCHW,
  `value -> CAST(float16 -> float32) -> TRANSPOSE -> output`. The `CAST` is
  removed and `output` is retyped to float16 (in the second form the
  `TRANSPOSE` then runs on float16). In the first form, other operators that
  read `value` read `output` instead.

  Args:
    output: A float32 subgraph output.

  Returns:
    Whether the conversion was detached.
  """
  if output.element_type != ir.ElementType.FLOAT32 or output.users:
    return False
  op = output.defining_op
  if op is None:
    return False
  transpose = None
  if op.code == ir.OpCode.TRANSPOSE:
    transpose, op = op, op.inputs[0].defining_op
    if op is None or len(transpose.inputs[0].users) != 1:
      return False
  if op.code != ir.OpCode.CAST or len(op.inputs) != 1:
    return False
  cast_output = op.outputs[0]
  if transpose is None and cast_output != output:
    return False
  if cast_output != output and cast_output.is_subgraph_output:
    return False
  value = op.inputs[0]
  producer = value.defining_op
  if (
      value.element_type != ir.ElementType.FLOAT16
      or producer is None
      or value.is_subgraph_output
  ):
    return False
  subgraph = output.subgraph
  subgraph.remove_op(op)
  output.set_element_type(ir.ElementType.FLOAT16)
  if transpose is not None:
    transpose.set_input(0, value)
    subgraph.remove_tensor(cast_output)
    return True
  position = value.defining_op_output_index
  producer.set_output(position, output)
  subgraph.replace_all_uses(value, output)
  subgraph.remove_tensor(value)
  return True


def _detach_fp32_output_casts(subgraph: ir.Subgraph) -> tuple[int, ...]:
  """Makes float32 output ports computed in float16 return float16.

  The precision pass ends such a port with `CAST(float16 -> float32)`. On the
  Neural Engine CoreAI doesn't convert wide float32 outputs correctly, and
  otherwise runs the conversion as a separate GPU step. `_detach_cast` moves
  the conversion out of the graph, keeping the output tensor (and its name and
  signature entry) as the port; `_attach_host_casts` restores the float32 port
  after outlining.

  Args:
    subgraph: A compile unit's subgraph, after the transforms.

  Returns:
    The positions in `subgraph.outputs` whose ports were detached; a tensor
    listed several times yields every one of its positions.
  """
  outputs = subgraph.outputs
  detached = {
      output for output in dict.fromkeys(outputs) if _detach_cast(output)
  }
  return tuple(
      position
      for position, output in enumerate(outputs)
      if output in detached
  )


def _attach_host_casts(
    subgraph: ir.Subgraph, positions: Sequence[int]
) -> None:
  """Converts detached float16 dispatch outputs back to float32 ports.

  Outlining gives every output position its own dispatch op output (a repeated
  tensor gets a fresh one per repeat). For each position of
  `_detach_fp32_output_casts`, a `CAST` after the dispatch op writes a float32
  tensor that takes over that output's name and its places among the subgraph
  and signature outputs. LiteRT runs the `CAST` on the CPU.

  Args:
    subgraph: The outlined subgraph.
    positions: Output positions holding float16 dispatch outputs to convert.
  """
  outputs = subgraph.outputs
  for value in dict.fromkeys(outputs[position] for position in positions):
    name = value.name
    value.set_name(ir_utils.derived_name(value, "fp16"))
    host = subgraph.add_tensor(
        shape=ir_utils.shape(value),
        element_type=ir.ElementType.FLOAT32,
        name=name,
    )
    cast = subgraph.add_op(ir.OpCode.CAST, [value], [host])
    subgraph.replace_all_uses(value, host, exclude=[cast])


def _check_unit(
    unit: CompileUnit,
    subgraph: ir.Subgraph,
    registry: registry_lib.OpRegistry,
) -> LcaiFunction:
  """Checks that a unit can be compiled; returns its expected port contract.

  Args:
    unit: The compile unit describing the subgraph and port names.
    subgraph: The IR subgraph to validate.
    registry: Operator registry to check operator support against.

  Returns:
    The expected `LcaiFunction` port contract for `unit`.

  Raises:
    lowering.UnsupportedOpError: If an operator has no registration.
    UnsupportedPortError: If a port is dynamic or of an unbindable type.
    ValueError: If a name is not a valid LCAI name.
  """
  unsupported = lowering.unsupported_ops(subgraph, registry)
  if unsupported:
    index, name = unsupported[0]
    raise lowering.UnsupportedOpError(
        name, index, unit.function_name, unsupported
    )
  try:
    return LcaiFunction(
        name=unit.function_name,
        inputs=[
            _port(unit, "input", name, tensor)
            for name, tensor in zip(
                unit.input_names, subgraph.inputs, strict=True
            )
        ],
        outputs=[
            _port(unit, "output", name, tensor)
            for name, tensor in zip(
                unit.output_names, subgraph.outputs, strict=True
            )
        ],
    )
  except lcai_writer.LcaiFormatError as error:
    raise ValueError(f"Function {unit.function_name!r}: {error}") from error


def _port(
    unit: CompileUnit, kind: str, name: str, tensor: ir.Tensor
) -> LcaiPort:
  """The expected LCAI port of a subgraph input or output tensor."""
  where = (
      f"{kind.capitalize()} {name!r} (tensor"
      f" {lowering.describe_tensor(tensor)}) of function {unit.function_name!r}"
  )
  shape = tensor.shape
  if shape is None or not lowering.is_static_shape(shape):
    raise UnsupportedPortError(
        f"{where} has the dynamic shape {shape}; dispatch ports must be"
        " static. Specialize the subgraph to static input shapes first."
    )
  element_type = tensor.element_type
  if kind == "input" and element_type == ir.ElementType.BOOL and not shape:
    raise UnsupportedPortError(
        f"{where} is a rank-0 (scalar) BOOL input, which the CoreAI"
        " compiler cannot lower; reshape the input port to rank >= 1"
        " (e.g. (1,))."
    )
  value = _LCAI_ELEMENT_TYPES.get(element_type.name)
  if value is None or value not in BINDABLE_ELEMENT_TYPES:
    raise UnsupportedPortError(
        f"{where} has element type {element_type.name}, which the CoreAI"
        " dispatch runtime cannot bind; port element types must be one of"
        f" {list(_BINDABLE_NAMES)}."
    )
  return LcaiPort(name, shape, value)


def check_manifest(
    functions: Sequence[LcaiFunction],
    expected: Sequence[LcaiFunction],
    asset_path: pathlib.Path,
) -> None:
  """Checks the compiled bundle's port contract against the IR's.

  Args:
    functions: Functions read back from the compiled `.aimodel` bundle.
    expected: Expected functions derived from the IR subgraphs.
    asset_path: Path to the compiled `.aimodel` bundle (for error messages).

  Raises:
    ManifestMismatchError: On any difference in function or port names, port
      order, element types or shapes.
  """
  if tuple(functions) != tuple(expected):
    raise ManifestMismatchError(
        f"Internal error: the compiled bundle {asset_path} declares the port"
        f" contract {list(functions)}, but the IR expects {list(expected)}."
    )


def _decomposition_subgraph_indices(model: ir.Model) -> frozenset[int]:
  """Indices of subgraphs referenced as STABLEHLO_COMPOSITE decompositions."""
  return ir_utils.decomposition_subgraph_indices(model)


def _prune_decomposition_subgraphs(
    model: ir.Model, decomp_indices: frozenset[int]
) -> None:
  """Removes the decomposition subgraphs nothing references any more.

  Once the units are outlined, the decomposition subgraphs of the composites
  they held are unreferenced. `ir.Model.prune_unreachable_subgraphs` removes
  every subgraph unreachable from the signatures (or the main subgraph of a
  signatureless model) through composite references, which could include a
  unit selected by index or a subgraph left out of the compilation. It is
  therefore called only when every subgraph it would remove is one of
  `decomp_indices`; otherwise the unreferenced decomposition subgraphs are
  kept (dead, but harmless).

  Args:
    model: The model, after outlining.
    decomp_indices: Indices of the decomposition subgraphs.
  """
  subgraphs = model.subgraphs
  roots = {signature.subgraph.index for signature in model.signatures}
  pending = list(roots or {MAIN_SUBGRAPH_INDEX})
  reachable: set[int] = set()
  while pending:
    index = pending.pop()
    if index in reachable:
      continue
    reachable.add(index)
    for op in subgraphs[index].ops:
      opts = registry_lib.composite_options(op)
      if opts is None:
        continue
      target = int(getattr(opts, "decompositionSubgraphIndex", -1))
      if 0 <= target < len(subgraphs):
        pending.append(target)
  unreachable = set(range(len(subgraphs))) - reachable
  if unreachable and unreachable <= decomp_indices:
    model.prune_unreachable_subgraphs()


def _declared_signatures(model: ir.Model) -> list[ir.Signature]:
  """The model's signatures, without the loader's placeholder signature."""
  return [
      signature
      for signature in model.signatures
      if not signature.is_placeholder
  ]


def _signatures_by_subgraph(model: ir.Model) -> dict[int, list[ir.Signature]]:
  """Maps subgraph index to the signatures that expose it, in model order."""
  result: dict[int, list[ir.Signature]] = {}
  for signature in _declared_signatures(model):
    result.setdefault(signature.subgraph.index, []).append(signature)
  return result


def _subgraphs_of_signatures(
    model: ir.Model, signatures: Sequence[str]
) -> list[int]:
  """Resolves signature keys to subgraph indices, in subgraph order."""
  by_key = {
      signature.key: signature.subgraph.index
      for signature in _declared_signatures(model)
  }
  if not by_key:
    raise ValueError(
        "The model has no signatures; select subgraphs by index instead."
    )
  requested = list(signatures)
  if not requested:
    raise ValueError("At least one signature must be selected.")
  if len(set(requested)) != len(requested):
    raise ValueError(f"Signatures must be unique, got {requested}.")
  unknown = [key for key in requested if key not in by_key]
  if unknown:
    raise ValueError(
        f"Unknown signatures {unknown}; the model defines {sorted(by_key)}."
    )
  return sorted({by_key[key] for key in requested})


def _validated_subgraph_indices(
    subgraph_indices: Sequence[int], count: int
) -> list[int]:
  """Validates `subgraph_indices` against `count` and returns them sorted."""
  requested = [operator.index(index) for index in subgraph_indices]
  if not requested:
    raise ValueError("At least one subgraph must be selected.")
  if len(set(requested)) != len(requested):
    raise ValueError(f"Subgraph indices must be unique, got {requested}.")
  out_of_range = [index for index in requested if not 0 <= index < count]
  if out_of_range:
    raise ValueError(
        f"Subgraph indices {out_of_range} are out of range; the model has"
        f" {count} subgraphs."
    )
  return sorted(requested)


def _candidate_name(
    subgraph: ir.Subgraph, exposing: Sequence[ir.Signature]
) -> str:
  """The function name of a subgraph before de-duplication."""
  if len(exposing) == 1 and exposing[0].key:
    return exposing[0].key
  return subgraph.name or f"subgraph_{subgraph.index}"


def _unique_function_names(candidates: Mapping[int, str]) -> dict[int, str]:
  """Makes candidate names unique by suffixing clashes with `_<index>`.

  A name shared by several subgraphs is suffixed for every holder; a suffixed
  name that still clashes with an assigned name or with another subgraph's
  candidate is suffixed again. Subgraphs are processed in index order, so the
  result depends only on the candidates.

  Args:
    candidates: Mapping from subgraph index to candidate function name.

  Returns:
    Mapping from subgraph index to unique function name.
  """
  counts = collections.Counter(candidates.values())
  assigned: dict[int, str] = {}
  taken: set[str] = set()
  for index in sorted(candidates):
    candidate = candidates[index]
    name = candidate
    if counts[candidate] > 1:
      name = f"{candidate}_{index}"
    while name in taken or (name != candidate and name in counts):
      name = f"{name}_{index}"
    taken.add(name)
    assigned[index] = name
  return assigned


def _unit(
    subgraph: ir.Subgraph,
    exposing: Sequence[ir.Signature],
    function_name: str,
) -> CompileUnit:
  """Builds the unit for one subgraph."""
  input_names: dict[ir.Tensor, list[str]] = {}
  output_names: dict[ir.Tensor, list[str]] = {}
  if len(exposing) == 1:
    (signature,) = exposing
    input_names = _names_by_tensor(signature.inputs, signature.input_names)
    output_names = _names_by_tensor(signature.outputs, signature.output_names)
  return CompileUnit(
      subgraph_index=subgraph.index,
      function_name=function_name,
      input_names=_port_names(subgraph, subgraph.inputs, input_names, "input"),
      output_names=_port_names(
          subgraph, subgraph.outputs, output_names, "output"
      ),
  )


def _names_by_tensor(
    tensors: Sequence[ir.Tensor], names: Sequence[str]
) -> dict[ir.Tensor, list[str]]:
  """Groups a signature's names by tensor, in signature order.

  A tensor listed several times (e.g. an output repeated under two names)
  keeps all its names; they are handed out in order to its port positions.

  Args:
    tensors: Signature input or output tensors.
    names: Signature port names corresponding to `tensors`.

  Returns:
    Mapping from each tensor to its list of signature port names.
  """
  result: dict[ir.Tensor, list[str]] = {}
  for tensor, name in zip(tensors, names, strict=True):
    result.setdefault(tensor, []).append(name)
  return result


def _port_names(
    subgraph: ir.Subgraph,
    tensors: Sequence[ir.Tensor],
    signature_names: Mapping[ir.Tensor, Sequence[str]],
    kind: str,
) -> tuple[str, ...]:
  """Names ports of one kind: signature name, tensor name, or positional.

  A port without a signature name takes its tensor's name, or
  `<kind>_<position>` when the tensor is unnamed. When that name is already
  taken by an earlier port (a repeated output, or outputs whose tensors share
  a name) it becomes `<name>_<position>`, then `<name>_<position>_<n>` with
  the first free `n >= 1`. This is the rule `ir.Subgraph.outline_to_dispatch_op`
  applies to the loader's placeholder signature, so the function's ports and
  the placeholder signature of the compiled model agree.

  Args:
    subgraph: The subgraph whose ports are being named.
    tensors: Subgraph input or output tensors in port order.
    signature_names: Per-tensor signature names from `_names_by_tensor`.
    kind: Port kind (`"input"` or `"output"`).

  Returns:
    Unique port names in `tensors` order.

  Raises:
    ValueError: If two ports end up with the same name (only possible through
      signature names or duplicate input names).
  """
  remaining = {tensor: list(names) for tensor, names in signature_names.items()}
  taken: set[str] = set()
  names = []
  for position, tensor in enumerate(tensors):
    pending = remaining.get(tensor)
    if pending:
      name = pending.pop(0)
    else:
      name = tensor.name or f"{kind}_{position}"
      if kind == "output" and name in taken:
        candidate = f"{name}_{position}"
        suffix = 1
        while candidate in taken:
          candidate = f"{name}_{position}_{suffix}"
          suffix += 1
        name = candidate
    taken.add(name)
    names.append(name)
  if len(set(names)) != len(names):
    raise ValueError(
        f"Subgraph {subgraph.index} ({subgraph.name!r}) has duplicate {kind}"
        f" names: {names}."
    )
  return tuple(names)
