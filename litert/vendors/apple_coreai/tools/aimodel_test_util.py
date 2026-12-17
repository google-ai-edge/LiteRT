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

"""Builds small CoreAI `.aimodel` bundles with the CoreAI SDK for tests.

Every function built here forwards each of its outputs from one of its inputs,
which is enough to give the bundle an arbitrary port contract. Graphs are
created through `coreai.authoring.graph_builder.GraphOp` because the public
`@coreai.authoring.graph` decorator needs Python identifiers as port names and
static annotations; tests need neither restriction.

The bundles are deterministic: the creation timestamp that `save_asset` stamps
into `metadata.json` is cleared and the file is rewritten with sorted keys, so
identical specifications produce byte-identical bundles.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence
import dataclasses
import json
import pathlib
from typing import Any

from coreai import authoring as ca  # pyrefly: ignore[missing-module-attribute]
from coreai._compiler import ir as _ir  # pyrefly: ignore[missing-import]
from coreai._compiler.dialects import coreai as _dialect  # pyrefly: ignore[missing-import]
from coreai.authoring import graph_builder as _graph_builder  # pyrefly: ignore[missing-import]

_METADATA_FILE_NAME = "metadata.json"


@dataclasses.dataclass(frozen=True)
class Port:
  """A tensor port.

  Attributes:
    name: Port name; any string the SDK accepts.
    shape: Shape; `-1` marks a dynamic dimension, `()` a scalar.
    dtype: Name of a `coreai.authoring` dtype singleton, e.g. `"float32"`.
  """

  name: str
  shape: tuple[int, ...]
  dtype: str = "float32"


@dataclasses.dataclass(frozen=True)
class Function:
  """A function whose outputs forward its inputs.

  Attributes:
    name: Function (graph) name.
    inputs: Input ports, in declaration order.
    outputs: `(output name, input index)` pairs, in declaration order; output
      `i` returns input `outputs[i][1]` unchanged. Defaults to one output
      `out_<input name>` per input.
  """

  name: str
  inputs: Sequence[Port]
  outputs: Sequence[tuple[str, int]] | None = None

  def resolved_outputs(self) -> list[tuple[str, int]]:
    if self.outputs is not None:
      return list(self.outputs)
    return [
        (f"out_{port.name}", index) for index, port in enumerate(self.inputs)
    ]


def build_aimodel(path: pathlib.Path, functions: Sequence[Function]) -> None:
  """Compiles `functions` into a deterministic `.aimodel` bundle at `path`.

  Args:
    path: Destination directory; must end in `.aimodel`.
    functions: The functions, in module order.
  """

  def populate(insertion_point: Any) -> None:
    for function in functions:
      graph = _graph_builder.GraphOp(
          function.name,
          input_types=[
              _mlir_type(ca.TensorType(port.shape, getattr(ca, port.dtype)))
              for port in function.inputs
          ],
          result_types=[],
          input_names=[port.name for port in function.inputs],
          ip=insertion_point,
      )
      with graph.block:
        graph.set_outputs_spec_from_dict(
            collections.OrderedDict(
                (name, graph.arguments[index])
                for name, index in function.resolved_outputs()
            )
        )

  _build(path, populate)


def build_stateful_aimodel(path: pathlib.Path, function_name: str) -> None:
  """Builds a bundle whose function writes its input `x` into a state `h`.

  Args:
    path: Destination directory; must end in `.aimodel`.
    function_name: Name of the single, stateful function.
  """

  def populate(insertion_point: Any) -> None:
    tensor = ca.TensorType((2,), ca.float32)
    graph = _graph_builder.GraphOp(
        function_name,
        input_types=[_mlir_type(ca.HandleType(tensor)), _mlir_type(tensor)],
        result_types=[],
        input_names=["h", "x"],
        ip=insertion_point,
    )
    with graph.block:
      handle, x = graph.arguments
      token = _dialect.write_handle(handle, x, _dialect.create_token())
      graph.set_outputs_spec_from_dict(
          collections.OrderedDict([("y", x), ("t", token)])
      )

  _build(path, populate)


def build_image_aimodel(path: pathlib.Path, function_name: str) -> None:
  """Builds a bundle whose function takes a 4x6 BGRA image `img`.

  Args:
    path: Destination directory; must end in `.aimodel`.
    function_name: Name of the single function; it returns the image as a
      `uint8` tensor `t`.
  """

  def populate(insertion_point: Any) -> None:
    image_type = _dialect.ImageType.get(
        fourcc_attr=_dialect.FourCCAttr.get_enum(
            enum_value=_dialect.FourCC.BGRA32
        ),
        height=4,
        width=6,
        image_constraints=None,
    )
    graph = _graph_builder.GraphOp(
        function_name,
        input_types=[image_type],
        result_types=[],
        input_names=["img"],
        ip=insertion_point,
    )
    with graph.block:
      (image,) = graph.arguments
      graph.set_outputs_spec_from_dict(
          collections.OrderedDict([("t", _dialect.image_to_tensor(image))])
      )

  _build(path, populate)


def load_summary(path: pathlib.Path) -> Any:
  """Returns the SDK's `AIModelAssetSummary` of the bundle at `path`."""
  return ca.AIModelAsset.load(path).summary(include_statistics=False)


def _build(path: pathlib.Path, populate: Callable[[Any], None]) -> None:
  """Creates a module, lets `populate` add graphs, and saves it at `path`."""
  path = pathlib.Path(path)
  module = ca.Module.create()
  with module:
    populate(_ir.InsertionPoint.current)
  asset = ca.AIProgram(module).save_asset(path)
  asset.update_metadata(_clear_creation_date)
  metadata_path = path / _METADATA_FILE_NAME
  payload = json.loads(metadata_path.read_text(encoding="utf-8"))
  metadata_path.write_text(
      json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
  )


def _mlir_type(facade_type: Any) -> Any:
  """Returns the MLIR type of a facade type (needs an active context)."""
  return facade_type._to_mlir()  # pylint: disable=protected-access


def _clear_creation_date(metadata: Any) -> None:
  metadata.creation_date = None
