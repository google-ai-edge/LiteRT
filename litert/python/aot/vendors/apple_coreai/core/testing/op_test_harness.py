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

"""Compile-and-run harness for operator lowering and compiler tests.

Two paths are offered, both taking a model the way the compiler does
(`.tflite` bytes, e.g. from `tflite_model_builder.ModelBuilder.to_bytes`):

*   `compile_model` (operator tests) loads the model into the LiteRT IR, infers
    shapes, runs the given IR transforms, lowers one subgraph with a given
    operator registry and compiles the module to an `.aimodel` asset;
    `run_graph` runs it on the CoreAI host runtime. Errors surface directly
    from the lowering, and any subgraph can be lowered.
*   `compile_dispatch_model` (end-to-end tests) runs the full compiler
    (`compiler.compile_model`), then restores the `.aimodel` bundle from the
    LCAI container embedded in the serialized dispatch model
    (`extract_dispatch_model`); `run_dispatch_model` runs its functions.

Both check real numerics rather than IR structure. `OpTestCase` wraps the
harness for `googletest` tests with per-dtype tolerance helpers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import pathlib
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import compiler
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import pipeline
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.litert_model import litert_model as ir
from litert.vendors.apple_coreai.tools import lcai_writer

CompilerOptions = options_lib.CompilerOptions
PortSpec = coreai_adapter.PortSpec

ModelSource = compiler.ModelInput
Transform = pipeline.Transform

DEFAULT_GRAPH_NAME = "main"
ASSET_NAME = compiler.ASSET_NAME
load_model = compiler.load_model

_LCAI_NUMPY_DTYPES: Mapping[int, np.dtype[Any]] = {
    compiler.lcai_element_type(element_type): dtypes.numpy_dtype(element_type)
    for element_type in ir.ElementType
    if dtypes.is_supported(element_type)
    and dtypes.packed_bits(element_type) is None
}

_ErrorT = TypeVar("_ErrorT", bound=BaseException)


@dataclasses.dataclass(frozen=True)
class Tolerance:
  """Closeness bounds for `np.testing.assert_allclose`.

  Attributes:
    rtol: Relative tolerance.
    atol: Absolute tolerance.
  """

  rtol: float
  atol: float


FLOAT32_TOLERANCE = Tolerance(rtol=1e-5, atol=1e-6)
"""Bounds for values computed in float32 (a few ulps of accumulation)."""

FLOAT16_TOLERANCE = Tolerance(rtol=5e-3, atol=5e-3)
"""Bounds for values computed in float16 (10-bit mantissa, short chains)."""

EXACT = Tolerance(rtol=0.0, atol=0.0)
"""Bounds for integer and boolean results."""

QUANTIZED_TOLERANCE = Tolerance(rtol=0.0, atol=1.0)
"""Bounds for re-quantized integer results: one quantization step.

Rounding a float32 result and a float64 reference can land on different
sides of a half step; the step itself is the quantization error budget.
"""


def tolerance_for(
    options: CompilerOptions, output_dtype: npt.DTypeLike
) -> Tolerance:
  """Returns the default tolerance for an output of a compiled graph.

  Floating results are judged by the precision they were *computed* in: under
  `Precision.FP16` every floating activation is float16 even when the public
  port is float32. Integer and boolean results must match exactly.

  Args:
    options: The compiler options the graph was compiled with.
    output_dtype: Dtype of the output array.

  Returns:
    The default `Tolerance` for outputs of `output_dtype`.
  """
  dtype = np.dtype(output_dtype)
  if dtype.kind != "f":
    return EXACT
  if options.fp16_activation or dtype == np.dtype(np.float16):
    return FLOAT16_TOLERANCE
  return FLOAT32_TOLERANCE


@dataclasses.dataclass(frozen=True)
class CompiledGraph:
  """A lowered and compiled subgraph.

  Attributes:
    asset_path: The `.aimodel` asset directory.
    graph_name: The runtime function name.
    lowered: The lowering's port contract and statistics.
    module_text: The authored module as MLIR text, captured before compilation
      for structural assertions (e.g. composite declarations).
    warnings: Messages of the lowering warnings, in emission order.
  """

  asset_path: pathlib.Path
  graph_name: str
  lowered: lowering.LoweredGraph
  module_text: str
  warnings: tuple[str, ...]

  @property
  def input_specs(self) -> tuple[PortSpec, ...]:
    """Public input ports in order."""
    return self.lowered.input_specs

  @property
  def output_specs(self) -> tuple[PortSpec, ...]:
    """Public output ports in order."""
    return self.lowered.output_specs

  @property
  def input_names(self) -> tuple[str, ...]:
    """Public input port names, in order."""
    return self.lowered.input_names

  @property
  def output_names(self) -> tuple[str, ...]:
    """Public output port names, in order."""
    return self.lowered.output_names


def _tensor_names(kind: str, tensors: Sequence[ir.Tensor]) -> list[str]:
  """Returns the tensor names of a subgraph's ports of one kind."""
  for position, tensor in enumerate(tensors):
    if not tensor.name:
      raise ValueError(
          f"Subgraph {kind} {position} (tensor {tensor.index}) is unnamed;"
          f" pass explicit {kind}_names."
      )
  return [tensor.name for tensor in tensors]


def compile_model(
    model: ModelSource,
    registry: registry_lib.OpRegistry,
    directory: pathlib.Path,
    *,
    options: CompilerOptions | None = None,
    transforms: Sequence[Transform] = (),
    infer_shapes: bool = True,
    subgraph_index: int = 0,
    graph_name: str = DEFAULT_GRAPH_NAME,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
) -> CompiledGraph:
  """Lowers one subgraph and compiles it to an asset in `directory`.

  Mirrors the compiler's pipeline up to the asset: load, shape inference,
  transforms, lowering, compilation.

  Args:
    model: The model, as `.tflite` bytes or an IR model (which is modified in
      place by shape inference and the transforms).
    registry: Operator registrations to lower with.
    directory: An existing, writable directory for the asset.
    options: Compiler options; defaults to `CompilerOptions()`.
    transforms: IR passes to run after shape inference, in order.
    infer_shapes: Whether to run shape inference first.
    subgraph_index: The subgraph to lower.
    graph_name: Symbol and runtime function name of the graph.
    input_names: Public input names; default to the input tensor names.
    output_names: Public output names; default to the output tensor names.

  Returns:
    The compiled graph.

  Raises:
    lowering.UnsupportedOpError: If the registry has no lowering for an op.
    ValueError: On invalid models or ports (e.g. unnamed or dynamic ports).
  """
  if options is None:
    options = CompilerOptions()
  ir_model = load_model(model)
  if infer_shapes:
    ir_model.infer_shapes()
  pipeline.run_transforms(ir_model, options, registry, transforms)
  subgraph = ir_model.subgraph(subgraph_index)
  if input_names is None:
    input_names = _tensor_names("input", subgraph.inputs)
  if output_names is None:
    output_names = _tensor_names("output", subgraph.outputs)
  warning_log = lowering.WarningLog()
  with coreai_adapter.module_scope() as scope:
    lowered = lowering.lower_subgraph(
        subgraph,
        scope=scope,
        graph_name=graph_name,
        input_names=list(input_names),
        output_names=list(output_names),
        registry=registry,
        options=options,
        composites=composites.CompositeCache(scope),
        warning_log=warning_log,
    )
  module_text = coreai_adapter.module_text(scope.module)
  asset_path = pathlib.Path(directory) / ASSET_NAME
  coreai_adapter.compile_to_asset(scope.module, asset_path)
  return CompiledGraph(
      asset_path=asset_path,
      graph_name=graph_name,
      lowered=lowered,
      module_text=module_text,
      warnings=warning_log.messages,
  )


def run_graph(
    compiled: CompiledGraph,
    inputs: Mapping[str, npt.ArrayLike] | Sequence[npt.ArrayLike],
) -> dict[str, np.ndarray]:
  """Runs a compiled graph on the host runtime.

  Args:
    compiled: The compiled graph.
    inputs: Input arrays by port name, or positionally in port order. Arrays
      must already have the port's dtype and shape; the check here turns runtime
      crashes into readable errors.

  Returns:
    Output arrays by port name.

  Raises:
    ValueError: On missing, extra or mismatched inputs.
  """
  if isinstance(inputs, Mapping):
    provided = {name: np.asarray(array) for name, array in inputs.items()}
  else:
    arrays = list(inputs)
    if len(arrays) != len(compiled.input_specs):
      raise ValueError(
          f"Graph {compiled.graph_name!r} has {len(compiled.input_specs)}"
          f" inputs, got {len(arrays)}."
      )
    provided = {
        spec.name: np.asarray(array)
        for spec, array in zip(compiled.input_specs, arrays)
    }
  expected_names = set(compiled.input_names)
  if set(provided) != expected_names:
    raise ValueError(
        f"Graph {compiled.graph_name!r} expects inputs"
        f" {sorted(expected_names)}, got {sorted(provided)}."
    )
  for spec in compiled.input_specs:
    array = provided[spec.name]
    expected_dtype = dtypes.numpy_dtype_of(spec.dtype)
    if array.dtype != expected_dtype or array.shape != spec.shape:
      raise ValueError(
          f"Input {spec.name!r} must be a {expected_dtype} array of shape"
          f" {spec.shape}, got {array.dtype} with shape {array.shape}."
      )
  return coreai_adapter.run_asset(
      compiled.asset_path, compiled.graph_name, provided
  )


@dataclasses.dataclass(frozen=True)
class DispatchModel:
  """A serialized dispatch model with its bundle restored on disk.

  Attributes:
    model_bytes: The serialized dispatch model.
    function_names: Subgraph index to the function name of its dispatch op.
    bytecode: The LCAI container the dispatch ops share, sliced from
      `model_bytes` at the offset their options record.
    bytecode_offset: Offset of `bytecode` in `model_bytes`.
    aimodel_path: The `.aimodel` bundle restored from `bytecode`.
    report: The compiler's report, when the model was compiled here.
  """

  model_bytes: bytes
  function_names: Mapping[int, str]
  bytecode: bytes
  bytecode_offset: int
  aimodel_path: pathlib.Path
  report: compiler.CompileReport | None = None

  @property
  def functions(self) -> tuple[lcai_writer.LcaiFunction, ...]:
    """The port contract carried by the container."""
    return lcai_writer.parse_lcai_container(self.bytecode).functions


def extract_dispatch_model(
    model_bytes: bytes, destination: pathlib.Path
) -> DispatchModel:
  """Restores the bundle embedded in a serialized dispatch model.

  Args:
    model_bytes: A model produced by `compiler.compile_model`.
    destination: The `.aimodel` directory to create; must not exist yet.

  Returns:
    The dispatch model with its bundle restored at `destination`.

  Raises:
    ValueError: If the model has no dispatch op or its dispatch ops do not
      share one container.
  """
  model = ir.Model.load_from_bytes(model_bytes)
  function_names: dict[int, str] = {}
  ranges: set[tuple[int, int]] = set()
  for subgraph in model.subgraphs:
    for op in subgraph.ops:
      options = op.dispatch_options() if op.is_dispatch_op else None
      if options is None:
        continue
      function_names[subgraph.index] = options.name
      ranges.add((options.bytecode_offset, options.bytecode_size))
  if not function_names:
    raise ValueError("The model has no dispatch op.")
  if len(ranges) != 1:
    raise ValueError(
        f"The dispatch ops reference {len(ranges)} bytecode ranges; the"
        " compiler emits one shared container."
    )
  offset, size = next(iter(ranges))
  bytecode = bytes(model_bytes[offset : offset + size])
  lcai_writer.extract_lcai_container(bytecode, destination)
  return DispatchModel(
      model_bytes=bytes(model_bytes),
      function_names=function_names,
      bytecode=bytecode,
      bytecode_offset=offset,
      aimodel_path=pathlib.Path(destination),
  )


def compile_dispatch_model(
    model: compiler.ModelInput,
    registry: registry_lib.OpRegistry,
    directory: pathlib.Path,
    *,
    options: CompilerOptions | None = None,
    transforms: Sequence[Transform] | None = None,
    **kwargs: Any,
) -> DispatchModel:
  """Compiles `model` with the full compiler and restores its bundle.

  Like `compile_model`, this runs the compiler's default transforms unless told
  otherwise.

  Args:
    model: The model (see `compiler.compile_model`).
    registry: Operator registrations.
    directory: An existing, writable, empty directory; the compiler works in
      `directory / "work"` and the bundle is restored to `directory /
      "restored.aimodel"`.
    options: Compiler options; defaults to `CompilerOptions()`.
    transforms: IR passes; `None` runs the compiler's defaults (the precision
      and layout passes), `()` runs none.
    **kwargs: Forwarded to `compiler.compile_model` (`signatures`,
      `subgraph_indices`).

  Returns:
    The dispatch model, its restored bundle and the compiler's report.
  """
  directory = pathlib.Path(directory)
  result = compiler.compile_model(
      model,
      options=options if options is not None else CompilerOptions(),
      registry=registry,
      work_dir=directory / "work",
      transforms=transforms,
      **kwargs,
  )
  extracted = extract_dispatch_model(
      result.model_bytes, directory / "restored.aimodel"
  )
  return dataclasses.replace(extracted, report=result.report)


def run_dispatch_model(
    dispatch_model: DispatchModel,
    calls: Mapping[str, Mapping[str, npt.ArrayLike]],
) -> dict[str, dict[str, np.ndarray]]:
  """Runs functions of a restored bundle with a single runtime load.

  Args:
    dispatch_model: The dispatch model.
    calls: Function name to its inputs by port name. Arrays must have the ports'
      dtypes and shapes; names and shapes are checked against the container's
      port contract.

  Returns:
    Function name to its outputs by port name.

  Raises:
    ValueError: On unknown functions or mismatched inputs.
  """
  contract = {function.name: function for function in dispatch_model.functions}
  prepared: dict[str, dict[str, np.ndarray]] = {}
  for name, inputs in calls.items():
    function = contract.get(name)
    if function is None:
      raise ValueError(
          f"The bundle has no function {name!r}; functions: {sorted(contract)}."
      )
    arrays = {key: np.asarray(value) for key, value in inputs.items()}
    expected = {port.name: port for port in function.inputs}
    if set(arrays) != set(expected):
      raise ValueError(
          f"Function {name!r} expects inputs {sorted(expected)}, got"
          f" {sorted(arrays)}."
      )
    for port_name, array in arrays.items():
      port = expected[port_name]
      expected_dtype = _LCAI_NUMPY_DTYPES[port.element_type]
      if (
          tuple(array.shape) != tuple(port.shape)
          or array.dtype != expected_dtype
      ):
        raise ValueError(
            f"Input {port_name!r} of {name!r} must be a {expected_dtype} array"
            f" of shape {port.shape}, got {array.dtype} with shape"
            f" {array.shape}."
        )
    prepared[name] = arrays
  return coreai_adapter.run_asset_functions(
      dispatch_model.aimodel_path, prepared
  )


def assert_arrays_close(
    actual: np.ndarray,
    expected: npt.ArrayLike,
    tolerance: Tolerance,
    *,
    name: str = "output",
) -> None:
  """Asserts that `actual` matches `expected` in dtype, shape and values.

  Args:
    actual: The produced array.
    expected: The reference values. Must be of the same kind as `actual`
      (floating, integer or boolean); widths may differ, e.g. a float64
      reference for a float32 output or int64 for int8.
    tolerance: Closeness bounds. Integer outputs use only `atol`; boolean
      outputs must match exactly.
    name: Label for failure messages.

  Raises:
    AssertionError: On any mismatch.
  """
  expected_array = np.asarray(expected)
  if actual.shape != expected_array.shape:
    raise AssertionError(
        f"{name}: shape {actual.shape} differs from expected"
        f" {expected_array.shape}."
    )
  if actual.dtype.kind != expected_array.dtype.kind and not (
      actual.dtype.kind in "iu" and expected_array.dtype.kind in "iu"
  ):
    raise AssertionError(
        f"{name}: dtype {actual.dtype} differs from expected"
        f" {expected_array.dtype}."
    )
  if actual.dtype.kind == "b":
    np.testing.assert_array_equal(actual, expected_array, err_msg=name)
    return
  if actual.dtype.kind in "iu":
    if tolerance.atol == 0.0:
      np.testing.assert_array_equal(
          actual.astype(np.int64), expected_array.astype(np.int64), err_msg=name
      )
    else:
      np.testing.assert_allclose(
          actual.astype(np.int64),
          expected_array.astype(np.int64),
          rtol=0.0,
          atol=tolerance.atol,
          err_msg=name,
      )
    return
  np.testing.assert_allclose(
      actual.astype(np.float64),
      expected_array.astype(np.float64),
      rtol=tolerance.rtol,
      atol=tolerance.atol,
      err_msg=name,
  )


class OpTestCase(googletest.TestCase):
  """Base class for operator tests: compile, run and compare.

  Each compilation gets its own temporary directory. Subclasses usually
  combine this with `parameterized.TestCase`.
  """

  def compile_model(
      self,
      model: ModelSource,
      registry: registry_lib.OpRegistry,
      *,
      options: CompilerOptions | None = None,
      **kwargs: Any,
  ) -> CompiledGraph:
    """Compiles `model` in a fresh temporary directory; see `compile_model`."""
    directory = pathlib.Path(self.create_tempdir().full_path)
    return compile_model(model, registry, directory, options=options, **kwargs)

  def compile_and_run(
      self,
      model: ModelSource,
      registry: registry_lib.OpRegistry,
      inputs: Mapping[str, npt.ArrayLike] | Sequence[npt.ArrayLike],
      *,
      options: CompilerOptions | None = None,
      **kwargs: Any,
  ) -> dict[str, np.ndarray]:
    """Compiles `model` and runs it once; returns outputs by port name."""
    compiled = self.compile_model(model, registry, options=options, **kwargs)
    return run_graph(compiled, inputs)

  def compile_dispatch_model(
      self,
      model: compiler.ModelInput,
      registry: registry_lib.OpRegistry,
      *,
      options: CompilerOptions | None = None,
      **kwargs: Any,
  ) -> DispatchModel:
    """Runs `compile_dispatch_model` in a fresh temporary directory."""
    directory = pathlib.Path(self.create_tempdir().full_path)
    return compile_dispatch_model(
        model, registry, directory, options=options, **kwargs
    )

  def assert_outputs_close(
      self,
      outputs: Mapping[str, np.ndarray],
      expected: Mapping[str, npt.ArrayLike],
      *,
      options: CompilerOptions | None = None,
      tolerance: Tolerance | None = None,
  ) -> None:
    """Asserts that every expected output matches, with default tolerances.

    Args:
      outputs: Outputs returned by `run_graph` / `compile_and_run`.
      expected: Reference arrays by output name; must cover every output.
      options: The compiler options used, which select the default tolerance
        (see `tolerance_for`). Defaults to `CompilerOptions()`.
      tolerance: Overrides the default tolerance for every output.
    """
    if options is None:
      options = CompilerOptions()
    self.assertEqual(set(outputs), set(expected))
    for name, actual in outputs.items():
      assert_arrays_close(
          actual,
          expected[name],
          tolerance
          if tolerance is not None
          else tolerance_for(options, actual.dtype),
          name=name,
      )

  def assert_lowering_fails(
      self,
      model: ModelSource,
      registry: registry_lib.OpRegistry,
      error: type[_ErrorT],
      message: str,
      *,
      options: CompilerOptions | None = None,
      **kwargs: Any,
  ) -> _ErrorT:
    """Asserts that compiling `model` raises `error` matching `message`.

    Args:
      model: The model to compile.
      registry: Operator registrations to compile with.
      error: The exception type that must be raised.
      message: Regular expression the exception message must match.
      options: Compiler options; defaults to `CompilerOptions()`.
      **kwargs: Forwarded to `compile_model`.

    Returns:
      The raised exception, for further assertions.
    """
    with self.assertRaisesRegex(error, message) as caught:
      self.compile_model(model, registry, options=options, **kwargs)
    return caught.exception
