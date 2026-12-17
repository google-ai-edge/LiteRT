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

"""Reads the LCAI port contract of a compiled CoreAI `.aimodel` bundle.

`manifest_from_asset` is the single source of truth for the `functions` field
of an LCAI manifest: the `aimodel_to_lcai` tool calls it on any `.aimodel`, and
the LiteRT CoreAI AOT compiler calls it on the asset it has just compiled, so
the tool and the compiler can never disagree about ports.

Only the public CoreAI SDK surface is used:
`coreai.authoring.AIModelAsset.load(path).summary(include_statistics=False)`
and, on the returned summary, `function_names`, `function_inputs(name)` and
`function_outputs(name)`. The latter two describe every port as a
`(name, type)` pair whose type is a display string. The grammar of tensor
types, as produced by `coreai` 1.0.0, is::

    tensor_type  := "NDArray (" element_type [", " dims] ")"
    dims         := dim (" × " dim)*            # U+00D7 MULTIPLICATION SIGN
    dim          := decimal_integer | "?"       # "?" is a dynamic dimension

A scalar has no `dims` (for example `NDArray (Float32)`), `NDArray (Int8, 2 ×
3)` is a rank-2 tensor. Images are reported as `Image (<w> × <h>,
<fourcc>)`.
Stateful handles and async tokens are not listed among the inputs and outputs
at all; the summary reports state through `function_states`, which this module
consults (see `function_state_names`) in order to reject stateful functions
(the LCAI format describes stateless functions only).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import pathlib
import re
from typing import Protocol

from coreai import authoring as _ca  # pyrefly: ignore[missing-module-attribute]

from litert.vendors.apple_coreai.schema import lcai_manifest_schema_py_generated as lcai_fb
from litert.vendors.apple_coreai.tools import lcai_writer

_ElementType = lcai_fb.LcaiElementType

ELEMENT_TYPES: Mapping[str, int] = {
    "Float32": _ElementType.FLOAT32,
    "Float16": _ElementType.FLOAT16,
    "Int32": _ElementType.INT32,
    "UInt8": _ElementType.UINT8,
    "Int64": _ElementType.INT64,
    "Int16": _ElementType.INT16,
    "Int8": _ElementType.INT8,
    "UInt64": _ElementType.UINT64,
    "UInt32": _ElementType.UINT32,
    "UInt16": _ElementType.UINT16,
    "Bool": _ElementType.BOOL,
}
"""CoreAI element type name to `LcaiElementType` (= TFLite `TensorType`).

Exactly the element types the Apple CoreAI dispatch runtime can bind to tensors
(see `MapElementType` in `vendors/apple_coreai/dispatch/coreai_tensor_buffer.cc`
and the table `dispatch_element_types.txt`, which tests pin to both this mapping
and the runtime). Every other CoreAI element type is rejected.
"""

_UNSUPPORTED_BY_RUNTIME: Mapping[str, int] = {
    "Int4": _ElementType.INT4,
    "Int2": _ElementType.INT2,
}
"""CoreAI element types with an LCAI counterpart that the runtime cannot bind.

Every other CoreAI element type (for example `BFloat16`, `Float64`, `UInt4`,
`UInt2`, `ComplexFloat32` or the `Float8*`/`Float4*` types) has no LCAI
counterpart at all.
"""

_MAX_DIMENSION = (1 << 63) - 1
_DIMENSION_SEPARATOR = "\u00d7"
_TENSOR_TYPE = re.compile(
    r"NDArray \((?P<element_type>[^,()]+?)(?:, (?P<dims>[^()]*))?\)"
)
_STATIC_DIMENSION = re.compile(r"[0-9]+")


class AimodelManifestError(ValueError):  # pylint: disable=g-bad-exception-name
  """A `.aimodel` bundle cannot be described by an LCAI port contract."""


class AssetSummary(Protocol):
  """The part of `coreai.runtime.AIModelAssetSummary` this module reads."""

  @property
  def function_names(self) -> list[str]:
    ...

  def function_inputs(self, function_name: str) -> list[tuple[str, str]]:
    ...

  def function_outputs(self, function_name: str) -> list[tuple[str, str]]:
    ...


def parse_tensor_type(type_string: str) -> tuple[tuple[int, ...], int]:
  """Parses a CoreAI port type string into a static shape and element type.

  Args:
    type_string: A port type as reported by `AIModelAssetSummary`, for example
      `"NDArray (Float32, 1 × 3)"`.

  Returns:
    `(shape, element_type)`: the static shape (empty for a scalar) and the
    `LcaiElementType` value.

  Raises:
    AimodelManifestError: If the type is not a tensor (for example an image),
      has a dynamic or malformed dimension, or an element type without an LCAI
      counterpart.
  """
  match = _TENSOR_TYPE.fullmatch(type_string)
  if match is None:
    kind = type_string.split(" (", 1)[0] if " (" in type_string else ""
    if kind and kind != "NDArray":
      raise AimodelManifestError(
          f"type {type_string!r} is not a tensor ({kind} ports are not"
          " supported); LCAI ports must be tensors"
      )
    raise AimodelManifestError(
        f"type {type_string!r} is not a CoreAI tensor type of the form"
        f" 'NDArray (<element type>[, <d0> {_DIMENSION_SEPARATOR} <d1> ...])'"
    )
  element_type_name = match.group("element_type")
  element_type = ELEMENT_TYPES.get(element_type_name)
  if element_type is None:
    if element_type_name in _UNSUPPORTED_BY_RUNTIME:
      reason = "which the Apple CoreAI dispatch runtime cannot bind to tensors"
    else:
      reason = "which LCAI cannot represent"
    raise AimodelManifestError(
        f"type {type_string!r} has element type {element_type_name!r},"
        f" {reason}; supported element types are {', '.join(ELEMENT_TYPES)}"
    )
  dims_text = match.group("dims")
  if dims_text is None:
    return (), element_type
  shape = []
  for index, token in enumerate(dims_text.split(_DIMENSION_SEPARATOR)):
    token = token.strip()
    if token == "?":
      raise AimodelManifestError(
          f"type {type_string!r} has a dynamic dimension {index}; LCAI ports"
          " must have static shapes (specialize the function to static shapes"
          " before compiling it)"
      )
    if not _STATIC_DIMENSION.fullmatch(token):
      raise AimodelManifestError(
          f"type {type_string!r} has a malformed dimension {index}: {token!r}"
      )
    dim = int(token)
    if dim > _MAX_DIMENSION:
      raise AimodelManifestError(
          f"type {type_string!r} has dimension {index} = {dim}, which exceeds"
          " the 64-bit range of LCAI shapes"
      )
    shape.append(dim)
  return tuple(shape), element_type


def manifest_from_summary(
    summary: AssetSummary,
    function_names: Sequence[str] | None = None,
) -> list[lcai_writer.LcaiFunction]:
  """Builds the LCAI port contract from an asset summary.

  Args:
    summary: The summary of a compiled asset (see `manifest_from_asset`).
    function_names: The functions to describe, in the order they are to be
      listed. `None` selects every function of the asset, in the order the asset
      reports them.

  Returns:
    One `LcaiFunction` per selected function; ports keep the order in which the
    function declares them.

  Raises:
    AimodelManifestError: If a requested function does not exist or is
      requested twice, the selection is empty, a function is stateful, or a
      port is not a statically shaped tensor of a supported element type or has
      an invalid name.
  """
  available = list(summary.function_names)
  if function_names is None:
    selected = available
  else:
    selected = list(function_names)
    if not selected:
      raise AimodelManifestError("no functions were requested")
    duplicates = sorted({name for name in selected if selected.count(name) > 1})
    if duplicates:
      raise AimodelManifestError(
          f"functions requested more than once: {', '.join(duplicates)}"
      )
    missing = [name for name in selected if name not in available]
    if missing:
      raise AimodelManifestError(
          f"the asset has no function named {', '.join(map(repr, missing))};"
          f" available functions: {', '.join(map(repr, available)) or 'none'}"
      )
  if not selected:
    raise AimodelManifestError("the asset declares no functions")
  return [_describe_function(summary, name) for name in selected]


def manifest_from_asset(
    aimodel_path: pathlib.Path,
    function_names: Sequence[str] | None = None,
) -> list[lcai_writer.LcaiFunction]:
  """Builds the LCAI port contract of a compiled CoreAI `.aimodel` bundle.

  Args:
    aimodel_path: The `.aimodel` bundle directory.
    function_names: The functions to describe, in the order they are to be
      listed. `None` selects every function of the asset, in the order the asset
      reports them.

  Returns:
    One `LcaiFunction` per selected function; ports keep the order in which the
    function declares them.

  Raises:
    AimodelManifestError: If `aimodel_path` is not a directory or holds no
      source program, or for any reason listed in `manifest_from_summary`.
  """
  aimodel_path = pathlib.Path(aimodel_path)
  if not aimodel_path.is_dir():
    raise AimodelManifestError(f"{aimodel_path} is not a directory")
  try:
    summary = _ca.AIModelAsset.load(aimodel_path).summary(
        include_statistics=False
    )
  except RuntimeError as error:
    raise AimodelManifestError(
        f"cannot read the CoreAI asset at {aimodel_path}: {error}"
    ) from error
  if summary is None:
    raise AimodelManifestError(
        f"{aimodel_path} holds no CoreAI source program; is it a compiled"
        " .aimodel bundle?"
    )
  return manifest_from_summary(summary, function_names)


def function_state_names(summary: object, function_name: str) -> list[str]:
  """Returns the names of the states (handles) of a function, if any.

  State handles and async tokens never appear among a function's inputs and
  outputs; `AIModelAssetSummary` reports them only through
  `function_states(name)`, a list of `(name, type)` pairs. That method exists
  on the SDK's summary object (`_coreai_runtime.AIModelAssetSummary`, coreai
  1.0.0) but is missing from the SDK's type stub (`runtime/__init__.pyi`), so
  it is looked up dynamically here, and only here. A summary without the method
  is treated as describing stateless functions.

  Args:
    summary: The asset summary.
    function_name: A function of the asset.

  Returns:
    The state names, in the order the summary reports them; empty for a
    stateless function.
  """
  function_states = getattr(summary, "function_states", None)
  if not callable(function_states):
    return []
  return [state_name for state_name, _ in function_states(function_name)]


def _describe_function(
    summary: AssetSummary, name: str
) -> lcai_writer.LcaiFunction:
  """Builds the `LcaiFunction` of one function of the asset."""
  state_names = function_state_names(summary, name)
  if state_names:
    raise AimodelManifestError(
        f"function {name!r} is stateful (states: {', '.join(state_names)});"
        " LCAI describes stateless functions only"
    )
  try:
    inputs = summary.function_inputs(name)
    outputs = summary.function_outputs(name)
  except KeyError as error:
    raise AimodelManifestError(
        f"the asset has no function named {name!r}"
    ) from error
  try:
    return lcai_writer.LcaiFunction(
        name=name,
        inputs=[_describe_port(name, "input", port) for port in inputs],
        outputs=[_describe_port(name, "output", port) for port in outputs],
    )
  except lcai_writer.LcaiFormatError as error:
    raise AimodelManifestError(f"function {name!r}: {error}") from error


def _describe_port(
    function_name: str, direction: str, port: tuple[str, str]
) -> lcai_writer.LcaiPort:
  """Builds the `LcaiPort` of one `(name, type)` port descriptor."""
  port_name, type_string = port
  try:
    shape, element_type = parse_tensor_type(type_string)
  except AimodelManifestError as error:
    raise AimodelManifestError(
        f"function {function_name!r} {direction} {port_name!r}: {error}"
    ) from error
  return lcai_writer.LcaiPort(port_name, shape, element_type)
