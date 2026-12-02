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

r"""Packs a compiled CoreAI `.aimodel` bundle into an LCAI container.

The container carries every file of the bundle plus the port contract of the
selected functions (see `aimodel_manifest`), exactly as the LiteRT CoreAI AOT
compiler embeds it. Turn it into a runnable LiteRT model with `lcai_to_tflite`:

  aimodel_to_lcai --aimodel=model.aimodel --output=model.lcai \
      [--functions=main,decode]
  lcai_to_tflite --lcai=model.lcai --output=model.tflite

On success the port contract is printed, one function per line. On failure the
error is printed to stderr, the exit status is 1 and `--output` is untouched.
"""

from collections.abc import Sequence
import pathlib
import sys

from absl import app
from absl import flags

from litert.vendors.apple_coreai.tools import aimodel_manifest
from litert.vendors.apple_coreai.tools import lcai_writer

_AIMODEL = flags.DEFINE_string(
    "aimodel",
    None,
    "Path of the compiled CoreAI .aimodel bundle directory.",
    required=True,
)
_OUTPUT = flags.DEFINE_string(
    "output",
    None,
    "Path of the LCAI container to write (e.g. model.lcai).",
    required=True,
)
_FUNCTIONS = flags.DEFINE_list(
    "functions",
    None,
    "Comma-separated functions to describe, in the order the dispatch model"
    " should list them as signatures. Defaults to every function of the"
    " bundle, in bundle order.",
)

_ELEMENT_TYPE_NAMES = {
    value: name for name, value in aimodel_manifest.ELEMENT_TYPES.items()
}


def _format_ports(items: Sequence[lcai_writer.LcaiPort]) -> str:
  """Formats a sequence of ports as `name: TYPE[d0,d1,...], ...`."""
  return ", ".join(
      f"{port.name}: {_ELEMENT_TYPE_NAMES[port.element_type]}"
      f"[{','.join(map(str, port.shape))}]"
      for port in items
  )


def _describe(functions: Sequence[lcai_writer.LcaiFunction]) -> str:
  """Returns a one-line-per-function summary of a port contract."""
  return "\n".join(
      f"{function.name}({_format_ports(function.inputs)}) ->"
      f" ({_format_ports(function.outputs)})"
      for function in functions
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {' '.join(argv[1:])}")
  aimodel = pathlib.Path(_AIMODEL.value)
  output = pathlib.Path(_OUTPUT.value)
  try:
    functions = aimodel_manifest.manifest_from_asset(aimodel, _FUNCTIONS.value)
    lcai_writer.write_lcai_file(aimodel, output, functions)
  except (ValueError, OSError) as error:
    print(f"aimodel_to_lcai: error: {error}", file=sys.stderr)
    sys.exit(1)
  print(f"Wrote {output}:")
  print(_describe(functions))


if __name__ == "__main__":
  app.run(main)
