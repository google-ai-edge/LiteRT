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

"""Composite declarations and reusable private composite graphs.

A composite is a private, non-inlined `coreai.graph` tagged with a
`#coreai.composite_declaration` attribute naming the operation it implements
(e.g. `hard_sigmoid`), its port names and its attributes. The CoreAI compiler
can recognize such graphs and substitute specialized implementations.

The attribute text is produced here (the SDK only offers the attribute as a
raw MLIR escape hatch); `composite_declaration_text` is the format's single
point of truth and is pinned by a golden test.
"""

from collections.abc import Callable, Hashable, Mapping, Sequence
import math
import re
from typing import Any

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter

Value = coreai_adapter.Value

AttributeValue = (
    bool | int | float | str | Sequence[Any] | Mapping[str, Any]
)
"""Composite attribute values: scalars, lists of values, or nested dicts."""

CompositeBody = Callable[[Sequence[Value]], Value | Sequence[Value]]
"""Builds a composite's body from its arguments; returns its result(s)."""

DEFAULT_VERSION = 1

_BARE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$.]*$")


def composite_declaration_text(
    name: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    attributes: Mapping[str, AttributeValue] | None = None,
    *,
    version: int = DEFAULT_VERSION,
) -> str:
  """Formats a `#coreai.composite_declaration` attribute.

  Dictionary keys are emitted sorted, matching MLIR's canonical printing, so
  the text round-trips unchanged through `parse_attribute`.

  Args:
    name: The composite operation name, e.g. `"hard_sigmoid"`.
    input_names: Names of the composite's inputs.
    output_names: Names of the composite's outputs.
    attributes: Operation attributes; booleans print as `true`/`false`, integers
      as `si64`, floats as `f32`, strings quoted, sequences as lists and
      mappings as nested dictionaries.
    version: Composite version, stored as the `version` attribute.

  Returns:
    The attribute text.

  Raises:
    ValueError: On empty names, a conflicting `version` attribute, or values
      that have no attribute representation (NaN/inf, control characters).
  """
  if not name:
    raise ValueError("Composite name must not be empty.")
  for names, kind in ((input_names, "input"), (output_names, "output")):
    if not names or any(not port for port in names):
      raise ValueError(f"Composite {name!r} needs non-empty {kind} names.")
  op_attrs = dict(attributes or {})
  if "version" in op_attrs and op_attrs["version"] != version:
    raise ValueError(
        f"Composite {name!r} declares version={op_attrs['version']!r} but"
        f" version={version} was requested."
    )
  op_attrs["version"] = version
  body = _format_dict({
      "input_names": list(input_names),
      "output_names": list(output_names),
      "op_attrs": op_attrs,
  })
  return f"#coreai.composite_declaration<{_format_string(name)} = {body}>"


class CompositeCache:
  """Creates each distinct composite graph once per module and invokes it.

  Two invocations share a graph when their declaration text, operand types
  and `key` match; the graph's symbol is `<name>_<n>` with a module-wide
  counter, further suffixed by the module scope if that name is taken or
  reserved.
  """

  def __init__(self, scope: coreai_adapter.ModuleScope):
    self._scope = scope
    self._graphs: dict[
        tuple[str, tuple[tuple[tuple[int, ...], str], ...], Hashable],
        coreai_adapter.GraphHandle,
    ] = {}

  def __len__(self) -> int:
    return len(self._graphs)

  def invoke(
      self,
      name: str,
      operands: Sequence[Value],
      body: CompositeBody,
      *,
      attributes: Mapping[str, AttributeValue] | None = None,
      input_names: Sequence[str] | None = None,
      output_names: Sequence[str] = ("output",),
      version: int = DEFAULT_VERSION,
      key: Hashable = None,
  ) -> list[Value]:
    """Invokes the composite `name` on `operands`, creating it if needed.

    Must be called while a graph block of the same module is active; the
    invocation is emitted at the current insertion point.

    Args:
      name: The composite operation name.
      operands: The operands, which fix the composite's input types.
      body: Builds the composite's implementation from its graph arguments. Only
        run the first time a given signature is seen.
      attributes: Composite attributes (see `composite_declaration_text`).
      input_names: Input port names; defaults to `input` for one operand and
        `input_0`, `input_1`, ... otherwise.
      output_names: Output port names; the body must return as many values.
      version: Composite version.
      key: Distinguishes graphs whose bodies depend on static host values that
        neither the declaration nor the operand types capture (e.g. a kernel
        size or padding the body bakes into constants and shapes). Invocations
        share a graph only if their keys are equal; `None` (the default) means
        the body depends on the declaration and operand types alone. Must be
        hashable and should compare by value (tuples of numbers or strings).

    Returns:
      The invocation results, one per output.

    Raises:
      ValueError: On missing operands, mismatched names or a body returning
        the wrong number of values.
      TypeError: If `key` is not hashable.
    """
    operands = list(operands)
    if not operands:
      raise ValueError(f"Composite {name!r} needs at least one operand.")
    if input_names is None:
      input_names = (
          ["input"]
          if len(operands) == 1
          else [f"input_{index}" for index in range(len(operands))]
      )
    if len(input_names) != len(operands):
      raise ValueError(
          f"Composite {name!r} has {len(operands)} operands but"
          f" {len(input_names)} input names."
      )
    text = composite_declaration_text(
        name, input_names, output_names, attributes, version=version
    )
    signature = tuple(
        (
            coreai_adapter.shape_of(operand),
            str(coreai_adapter.dtype_of(operand)),
        )
        for operand in operands
    )
    try:
      hash(key)
    except TypeError as error:
      raise TypeError(
          f"Composite {name!r}: key must be hashable, got {key!r}."
      ) from error
    cache_key = (text, signature, key)
    graph = self._graphs.get(cache_key)
    if graph is None:
      graph = self._scope.new_graph(
          f"{name}_{len(self._graphs)}",
          [
              coreai_adapter.PortSpec(
                  port,
                  coreai_adapter.shape_of(operand),
                  coreai_adapter.dtype_of(operand),
              )
              for port, operand in zip(input_names, operands)
          ],
          private=True,
          no_inline=True,
          composite_decl=coreai_adapter.parse_attribute(text),
      )
      try:
        with graph.block():
          produced = body(graph.arguments)
          results = (
              [produced]
              if coreai_adapter.is_value(produced)
              else list(produced)
          )
          if len(results) != len(output_names):
            raise ValueError(
                f"Composite {name!r} body returned {len(results)} values for"
                f" {len(output_names)} outputs."
            )
          graph.set_outputs(dict(zip(output_names, results)))
      except BaseException:
        # Leave the module well-formed: a graph without outputs would make
        # the SDK's exit-time rewrite fail and mask the original error.
        self._scope.discard_graph(graph)
        raise
      self._graphs[cache_key] = graph
    return graph.invoke(*operands)


def _format_value(value: AttributeValue) -> str:
  """Formats one attribute value as MLIR attribute text."""
  if isinstance(value, np.generic):
    value = value.item()
  if isinstance(value, bool):
    return "true" if value else "false"
  if isinstance(value, int):
    return f"{value} : si64"
  if isinstance(value, float):
    return f"{_format_float(value)} : f32"
  if isinstance(value, str):
    return _format_string(value)
  if isinstance(value, Mapping):
    return _format_dict(value)
  if isinstance(value, Sequence):
    return "[" + ", ".join(_format_value(item) for item in value) + "]"
  raise TypeError(f"Unsupported composite attribute value: {value!r}")


def _format_dict(values: Mapping[str, AttributeValue]) -> str:
  entries = []
  for key in sorted(values):
    if not isinstance(key, str) or not key:
      raise ValueError(f"Attribute keys must be non-empty strings: {key!r}")
    printed_key = key if _BARE_IDENTIFIER.match(key) else _format_string(key)
    entries.append(f"{printed_key} = {_format_value(values[key])}")
  return "{" + ", ".join(entries) + "}"


def _format_float(value: float) -> str:
  if not math.isfinite(value):
    raise ValueError(f"Composite attributes cannot hold {value!r}.")
  text = repr(float(value))
  mantissa, _, exponent = text.partition("e")
  if "." not in mantissa:
    mantissa += ".0"
  return mantissa + ("e" + exponent if exponent else "")


def _format_string(value: str) -> str:
  if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
    raise ValueError(
        f"Composite strings cannot hold control characters: {value!r}"
    )
  escaped = value.replace("\\", "\\\\").replace('"', '\\"')
  return f'"{escaped}"'
