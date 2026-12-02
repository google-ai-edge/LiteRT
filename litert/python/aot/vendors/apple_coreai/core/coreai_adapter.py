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

"""The single seam between the LiteRT CoreAI compiler and the `coreai` SDK.

Every other module of this package programs against the public authoring
facade re-exported here as `ca` (`coreai.authoring`) plus the helpers below.
The helpers wrap the few places where the public facade is not sufficient:

*   `coreai.authoring.graph_builder.GraphOp`: graphs with arbitrary port
    names (TFLite signature names such as `serving_default_x:0` are not valid
    Python identifiers, so the `@coreai.authoring.graph` decorator cannot
    express them) and private composite graphs that carry a `composite_decl`
    attribute. Being an MLIR op view, it also offers `operation.erase()`,
    which backs `ModuleScope.discard_graph`.
*   `coreai.authoring.constant.constant`: the facade constant builder is not
    re-exported from `coreai.authoring`.
*   `coreai._compiler.ir.DenseResourceElementsAttr` +
    `coreai._compiler.dialects.coreai.ConstantOp`: sub-byte (`int4`/`int2`)
    constants. The facade's `constant(value, dtype=int4)` stores one byte per
    element, but the compiled model reads sub-byte constants bit-packed (least
    significant bits first), so `packed_constant` authors the packed buffer
    directly.
*   `coreai._compiler.ir.Attribute` / `InsertionPoint`: parsing composite
    declarations and capturing the module-body insertion point so that
    composite graphs can be created while another graph is being built.
*   `Value._from_mlir` / `Value._to_mlir` / `TensorType._to_mlir`: the
    facade's own seams for crossing between facade values and the raw graph
    arguments of a `GraphOp`.
*   `coreai.runtime.NDArray`: wrapping host arrays for the CPU executor.

These seams are pinned to one SDK version (`SUPPORTED_SDK_VERSION`); importing
this module against any other version fails loudly instead of degrading.

Type checking: the SDK is remapped at import time by the `//third_party/py/
coreai` shim (`coreai/__init__.py` inserts `coreai/latest` into `__path__`),
which static analysis cannot follow, so the facade is opaque to the type
checker. The import lines below carry targeted suppressions and the facade
types are declared as `Any` under `TYPE_CHECKING`. Keeping every SDK import in
this module keeps those suppressions out of the rest of the package.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Iterable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import json
import pathlib
from typing import Any, TYPE_CHECKING

from coreai import _version  # pyrefly: ignore[missing-module-attribute]
from coreai import authoring as ca  # pyrefly: ignore[missing-module-attribute]
from coreai import runtime as _runtime  # pyrefly: ignore[missing-module-attribute]
from coreai._compiler import ir as _ir  # pyrefly: ignore[missing-import]
from coreai._compiler.dialects import coreai as _coreai_dialect  # pyrefly: ignore[missing-import]
from coreai.authoring import constant as _constant  # pyrefly: ignore[missing-import]
from coreai.authoring import graph_builder as _graph_builder  # pyrefly: ignore[missing-import]
import numpy as np
import numpy.typing as npt

SUPPORTED_SDK_VERSION = "1.0.0"
"""The `coreai` release whose private seams this adapter was written against."""

ASSET_SUFFIX = ".aimodel"

ASSET_METADATA_FILE_NAME = "metadata.json"
"""Name of the asset's metadata file inside the `.aimodel` bundle."""


class UnsupportedSdkVersionError(ImportError):
  """The installed `coreai` SDK is not the version this adapter supports."""


def check_sdk_version(found: str) -> None:
  """Raises `UnsupportedSdkVersionError` unless `found` is the pinned version.

  Args:
    found: The version string reported by the installed SDK.
  """
  if found != SUPPORTED_SDK_VERSION:
    raise UnsupportedSdkVersionError(
        f"coreai {found} is installed but the LiteRT CoreAI compiler supports"
        f" only coreai {SUPPORTED_SDK_VERSION}. The adapter relies on a few"
        " SDK internals that must be re-verified for every release; update"
        " coreai_adapter.py together with //third_party/py/coreai"
        " (see //third_party/py/coreai/google:upgrade_coreai)."
    )


check_sdk_version(_version.__version__)

if TYPE_CHECKING:
  # The facade types are opaque to the type checker (see module docstring).
  Value = Any
  DType = Any
  TensorType = Any
  Module = Any
  Attribute = Any
  AIModelAsset = Any
else:
  Value = ca.Value
  DType = ca.DType
  TensorType = ca.TensorType
  Module = ca.Module
  Attribute = _ir.Attribute
  AIModelAsset = ca.AIModelAsset


@dataclasses.dataclass(frozen=True)
class PortSpec:
  """A named, statically shaped graph argument.

  Attributes:
    name: Public port name.
    shape: Static dimension sizes of the port tensor.
    dtype: CoreAI element type of the port tensor.
  """

  name: str
  shape: tuple[int, ...]
  dtype: DType

  def __post_init__(self):
    if not self.name:
      raise ValueError("Graph ports must be named.")
    if any(dim < 0 for dim in self.shape):
      raise ValueError(
          f"Port {self.name!r} must have a static shape, got {self.shape}."
      )


def _to_mlir(facade_object: Any) -> Any:
  """Unwraps a facade value or type to its MLIR object (seam)."""
  return facade_object._to_mlir()  # pylint: disable=protected-access


def _value_from_mlir(mlir_value: Any) -> Value:
  """Wraps an MLIR value as a facade `Value` (seam)."""
  return ca.Value._from_mlir(mlir_value)  # pylint: disable=protected-access


class GraphHandle:
  """A `coreai.graph` under construction inside a `ModuleScope`.

  The handle stays valid only while the enclosing `module_scope` is active:
  on exit the SDK runs its rewrite passes, after which handles to rewritten
  operations are dangling.
  """

  def __init__(self, graph_op: Any, name: str):
    self._graph_op = graph_op
    self._name = name
    self._arguments = [
        _value_from_mlir(argument) for argument in graph_op.arguments
    ]

  @property
  def name(self) -> str:
    """The graph's symbol name, which is also its runtime function name."""
    return self._name

  @property
  def arguments(self) -> list[Value]:
    """The graph's block arguments, one per input port."""
    return list(self._arguments)

  @contextlib.contextmanager
  def block(self) -> Iterator[None]:
    """Makes the graph body the insertion point for facade operations."""
    with self._graph_op.block:
      yield

  def set_outputs(self, outputs: Mapping[str, Value]) -> None:
    """Terminates the graph with the given named results.

    Args:
      outputs: Output port name to value, in port order.
    """
    if not outputs:
      raise ValueError(f"Graph {self._name!r} must have at least one output.")
    self._graph_op.set_outputs_spec_from_dict(
        collections.OrderedDict(
            (name, _to_mlir(value)) for name, value in outputs.items()
        )
    )

  def invoke(self, *operands: Value) -> list[Value]:
    """Emits an invocation of this graph at the current insertion point."""
    results = self._graph_op(*(_to_mlir(operand) for operand in operands))
    return [_value_from_mlir(result) for result in results]

  def erase(self) -> None:
    """Removes the graph and its body from the module.

    Prefer `ModuleScope.discard_graph`, which also releases the graph's name.
    The handle must not be used afterwards.
    """
    self._graph_op.operation.erase()


class ModuleScope:
  """A module being authored, with the ability to add graphs to it.

  Graph symbols form one namespace per module. Public graphs are the module's
  API and are created under exactly the requested name; private graphs are
  helpers (composites) whose symbol is an implementation detail, so the scope
  renames them when their requested name is taken or reserved. Reserving the
  public names first (`reserve_names`) therefore guarantees that no helper
  created in between can stand in their way.
  """

  def __init__(self, module: Module, insertion_point: Any):
    self._module = module
    self._insertion_point = insertion_point
    self._graph_names: set[str] = set()
    self._reserved_names: set[str] = set()

  @property
  def module(self) -> Module:
    """The module under construction."""
    return self._module

  def reserve_names(self, names: Iterable[str]) -> None:
    """Keeps `names` free for public graphs created later.

    Private graphs requested under a reserved name are renamed (see
    `new_graph`); the public graph itself is created under the reserved name
    as usual. Reservations last for the scope's lifetime.

    Args:
      names: Symbol names of public graphs still to be created.

    Raises:
      ValueError: If a name is empty or a graph of that name already exists.
    """
    for name in names:
      if not name:
        raise ValueError("Graph names must not be empty.")
      if name in self._graph_names:
        raise ValueError(f"Module already contains a graph named {name!r}.")
      self._reserved_names.add(name)

  def new_graph(
      self,
      name: str,
      input_specs: Sequence[PortSpec],
      *,
      private: bool = False,
      no_inline: bool = False,
      composite_decl: Attribute | None = None,
  ) -> GraphHandle:
    """Adds an empty graph to the module body.

    The graph is inserted into the module body regardless of the current
    insertion point, so composite helper graphs can be created while another
    graph's block is active.

    Args:
      name: Symbol name of the graph; public graphs are callable by it. A
        private graph whose name is already used by a graph or reserved with
        `reserve_names` is created as `<name>_1`, `<name>_2`, ... instead; the
        returned handle's `name` is the symbol actually used.
      input_specs: The graph's input ports.
      private: Whether the graph has private symbol visibility.
      no_inline: Whether the compiler must keep the graph as a call.
      composite_decl: Optional composite declaration attribute (see
        `composites.composite_declaration_text`).

    Returns:
      A handle for populating the graph.

    Raises:
      ValueError: If `name` is empty, or a public graph is requested under a
        name that a graph already uses.
    """
    if not name:
      raise ValueError("Graph names must not be empty.")
    if private:
      name = self._free_private_name(name)
    elif name in self._graph_names:
      raise ValueError(f"Module already contains a graph named {name!r}.")
    input_types = [
        _to_mlir(tensor_type(spec.shape, spec.dtype)) for spec in input_specs
    ]
    ip = (
        _ir.InsertionPoint.at_block_begin(self._insertion_point.block)
        if composite_decl is not None
        else self._insertion_point
    )
    graph_op = _graph_builder.GraphOp(
        name,
        input_types=input_types,
        result_types=[],
        input_names=[spec.name for spec in input_specs],
        private=private,
        no_inline=no_inline,
        composite_decl=composite_decl,
        ip=ip,
    )
    self._graph_names.add(name)
    return GraphHandle(graph_op, name)

  def discard_graph(self, graph: GraphHandle) -> None:
    """Removes `graph` from the module, e.g. after its body failed to build.

    A graph left without outputs makes the SDK's exit-time rewrite fail, so
    callers that create graphs should discard the ones they cannot complete.
    The graph's name becomes available again (a reservation stays in force).

    Args:
      graph: A handle returned by `new_graph` on this scope.
    """
    graph.erase()
    self._graph_names.discard(graph.name)

  def _free_private_name(self, name: str) -> str:
    """Returns `name`, or its first `<name>_<n>` variant that is free."""
    taken = self._graph_names | self._reserved_names
    candidate = name
    suffix = 0
    while candidate in taken:
      suffix += 1
      candidate = f"{name}_{suffix}"
    return candidate


@contextlib.contextmanager
def module_scope() -> Iterator[ModuleScope]:
  """Creates a module and activates it for authoring.

  On a clean exit the SDK's pre-compilation rewrite runs over the module; the
  resulting module (`scope.module`) can then be verified and compiled.

  Yields:
    The scope through which graphs are added to the module.
  """
  module = ca.Module.create()
  with module:
    yield ModuleScope(module, _ir.InsertionPoint.current)


def tensor_type(shape: Sequence[int], dtype: DType) -> TensorType:
  """Builds a ranked tensor type."""
  return ca.TensorType(tuple(int(dim) for dim in shape), dtype)


def dtype_of(value: Value) -> DType:
  """Returns the element type of a tensor value."""
  return value.type.dtype


def shape_of(value: Value) -> tuple[int, ...]:
  """Returns the static shape of a tensor value."""
  shape = value.type.shape
  if shape is None:
    raise ValueError(f"Value has no static shape: {value.type}")
  return tuple(int(dim) for dim in shape)


def is_value(obj: object) -> bool:
  """Whether `obj` is a facade tensor value."""
  return isinstance(obj, ca.Value)


def constant(array: npt.ArrayLike, *, dtype: DType | None = None) -> Value:
  """Emits a constant holding `array`.

  Args:
    array: The constant's contents (array or scalar); its dtype selects the
      element type. Rank-0 inputs stay rank-0 constants.
    dtype: Overrides the element type (byte-sized types only; sub-byte constants
      go through `packed_constant`).

  Returns:
    The constant's result value.
  """
  # Not `np.ascontiguousarray`, which promotes 0-d arrays to 1-d.
  return _constant.constant(np.asarray(array, order="C"), dtype=dtype)


def packed_constant(
    packed: np.ndarray, shape: Sequence[int], dtype: DType
) -> Value:
  """Emits a sub-byte constant from its bit-packed bytes.

  The compiled model reads sub-byte tensors packed least-significant bits
  first (`element 0` in the low bits of byte 0); see `dtypes.pack_sub_byte`.

  Args:
    packed: `uint8` array holding the packed elements in row-major order.
    shape: The constant's shape.
    dtype: The sub-byte element type, e.g. `ca.int4`.

  Returns:
    The constant's result value.
  """
  packed = np.ascontiguousarray(packed, dtype=np.uint8).reshape(-1)
  attribute = _ir.DenseResourceElementsAttr.get_from_buffer(
      packed, "dense_resource", _to_mlir(tensor_type(shape, dtype))
  )
  return _value_from_mlir(_coreai_dialect.ConstantOp(value=attribute).result)


def parse_attribute(text: str) -> Attribute:
  """Parses MLIR attribute text in the active context."""
  return _ir.Attribute.parse(text)


@contextlib.contextmanager
def op_location(graph_name: str, line: int) -> Iterator[None]:
  """Attributes operations emitted inside the block to `graph_name:line`."""
  with ca.DebugInfo.file(graph_name, line).activate():
    yield


def verify(module: Module) -> None:
  """Verifies the module, raising on malformed IR."""
  module.verify()


def module_text(module: Module) -> str:
  """Returns the module's IR as text (for diagnostics and tests)."""
  return module.as_string()


def compile_to_asset(module: Module, path: pathlib.Path) -> AIModelAsset:
  """Verifies `module` and serializes it as an `.aimodel` asset at `path`.

  The bundle is deterministic: `save_asset` stamps the wall-clock time into
  the asset's `metadata.json` and writes its keys in hash order, so the
  timestamp is cleared again and the file is rewritten with sorted keys.
  Identical modules therefore produce byte-identical bundles (and reproducible
  LCAI containers and dispatch models).

  Args:
    module: The authored module.
    path: Destination directory; must end in `.aimodel`. An existing asset at
      the path is replaced.

  Returns:
    The saved asset.
  """
  path = pathlib.Path(path)
  if path.suffix != ASSET_SUFFIX:
    raise ValueError(
        f"CoreAI assets must use the {ASSET_SUFFIX} suffix, got {path}."
    )
  verify(module)
  asset = ca.AIProgram(module).save_asset(path)
  asset.update_metadata(_clear_creation_date)
  _canonicalize_metadata_file(path / ASSET_METADATA_FILE_NAME)
  return asset


def _clear_creation_date(metadata: Any) -> None:
  """Resets the creation timestamp of asset metadata (mutates in place)."""
  metadata.creation_date = None


def _canonicalize_metadata_file(path: pathlib.Path) -> None:
  """Rewrites a JSON file with sorted keys and fixed formatting."""
  payload = json.loads(path.read_text(encoding="utf-8"))
  path.write_text(
      json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
  )


def _host_cpu_specialization_options() -> Any:
  """CPU-only specialization options when OS CoreAI delegates are active."""
  if _runtime.SpecializationOptions.is_supported():
    return _runtime.SpecializationOptions.cpu_only()
  return None


def function_names(path: pathlib.Path) -> list[str]:
  """Returns the names of the functions exported by the asset at `path`."""

  async def _list() -> list[str]:
    asset = ca.AIModelAsset.load(pathlib.Path(path))
    async with asset.executable(
        specialization_options=_host_cpu_specialization_options()
    ) as model:
      return list(model.function_names)

  return asyncio.run(_list())


def run_asset(
    path: pathlib.Path,
    function_name: str,
    inputs: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
  """Runs one function of a saved asset on the host runtime.

  Args:
    path: The `.aimodel` asset directory.
    function_name: The graph to run.
    inputs: Input port name to host array.

  Returns:
    Output port name to host array.
  """
  return run_asset_functions(path, {function_name: inputs})[function_name]


def run_asset_functions(
    path: pathlib.Path,
    calls: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, dict[str, np.ndarray]]:
  """Runs several functions of a saved asset with a single runtime load.

  Args:
    path: The `.aimodel` asset directory.
    calls: Function name to its inputs (input port name to host array). Each
      function runs once, in mapping order.

  Returns:
    Function name to its outputs (output port name to host array).
  """

  async def _run() -> dict[str, dict[str, np.ndarray]]:
    asset = ca.AIModelAsset.load(pathlib.Path(path))
    results: dict[str, dict[str, np.ndarray]] = {}
    async with asset.executable(
        specialization_options=_host_cpu_specialization_options()
    ) as model:
      for function_name, inputs in calls.items():
        function = model.load_function(function_name)
        outputs = await function({
            name: _runtime.NDArray(np.ascontiguousarray(array))
            for name, array in inputs.items()
        })
        results[function_name] = {
            name: np.array(output.numpy(), copy=True)
            for name, output in outputs.items()
        }
    return results

  return asyncio.run(_run())
