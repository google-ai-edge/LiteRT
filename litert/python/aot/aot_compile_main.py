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

"""Command-line interface for LiteRT Python ahead-of-time (AOT) compilation."""

from collections.abc import Sequence

from absl import app
from absl import flags

from litert.python.aot import aot_compile_cli

# Re-exported for callers and tests importing CLI helpers from this module.
normalize_backend_id = aot_compile_cli.normalize_backend_id
parse_backend_options = aot_compile_cli.parse_backend_options
parse_subgraph_indices = aot_compile_cli.parse_subgraph_indices
resolve_target = aot_compile_cli.resolve_target
compile_from_cli = aot_compile_cli.compile_from_cli

_INPUT_MODEL = flags.DEFINE_string(
    "input_model",
    "",
    "Path to the input .tflite model file to compile.",
)
_MODEL = flags.DEFINE_string(
    "model",
    "",
    "Alias for --input_model (matching apply_plugin_main).",
)
_OUTPUT_MODEL = flags.DEFINE_string(
    "output_model",
    "",
    "Exact output .tflite file path when compiling for a single target.",
)
_OUTPUT_SHORT = flags.DEFINE_string(
    "o",
    "",
    "Alias for --output_model (matching apply_plugin_main).",
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    "",
    "Directory to write compiled .tflite model(s) to.",
)
_BACKEND = flags.DEFINE_string(
    "backend",
    "",
    "Backend ID or manufacturer name (e.g. 'qualcomm', 'mediatek',"
    " 'google_tensor', 'samsung', 'intel_openvino', 'fallback', 'all')."
    " Defaults to 'all'.",
)
_SOC_MANUFACTURER = flags.DEFINE_string(
    "soc_manufacturer",
    "",
    "Alias for --backend (matching apply_plugin_main).",
)
_SOC_MODEL = flags.DEFINE_string(
    "soc_model",
    "ALL",
    "Target SoC model (e.g. 'SM8750', 'MT6989', 'Tensor_G5', 'E9965', 'LNL',"
    " 'ALL').",
)
_SUBGRAPHS_TO_COMPILE = flags.DEFINE_list(
    "subgraphs_to_compile",
    [],
    "Optional comma-separated subgraph indices to compile (e.g. '0,1').",
)
_SUBGRAPHS = flags.DEFINE_list(
    "subgraphs",
    [],
    "Alias for --subgraphs_to_compile (matching apply_plugin_main).",
)
_KEEP_GOING = flags.DEFINE_bool(
    "keep_going",
    False,
    "Whether to continue compiling remaining targets when a target fails.",
)
_BACKEND_OPTION = flags.DEFINE_multi_string(
    "backend_option",
    [],
    "Repeatable key=value option forwarded to aot_compile (e.g."
    " --backend_option=quantize_recipe=...).",
)


def _resolve_aliased_flag(
    primary_value: str,
    alias_value: str,
    primary_name: str,
    alias_name: str,
) -> str:
  """Returns the active flag value and rejects conflicting alias values."""
  primary = primary_value.strip()
  alias = alias_value.strip()
  if primary and alias and primary != alias:
    raise ValueError(
        f"Cannot specify conflicting values for --{primary_name}={primary!r}"
        f" and --{alias_name}={alias!r}."
    )
  return primary or alias


def main(argv: Sequence[str]) -> None:
  """Executes the LiteRT Python ahead-of-time (AOT) compilation CLI."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")

  try:
    input_model = _resolve_aliased_flag(
        _INPUT_MODEL.value, _MODEL.value, "input_model", "model"
    )
    if not input_model:
      raise app.UsageError(
          "Must specify --input_model (or --model) with the .tflite path."
      )
    output_model = _resolve_aliased_flag(
        _OUTPUT_MODEL.value, _OUTPUT_SHORT.value, "output_model", "o"
    )
    backend = _resolve_aliased_flag(
        _BACKEND.value,
        _SOC_MANUFACTURER.value,
        "backend",
        "soc_manufacturer",
    )
    if _SUBGRAPHS_TO_COMPILE.value and _SUBGRAPHS.value:
      if _SUBGRAPHS_TO_COMPILE.value != _SUBGRAPHS.value:
        raise app.UsageError(
            "Cannot specify conflicting values for --subgraphs_to_compile and"
            " --subgraphs."
        )
    raw_subgraphs = _SUBGRAPHS_TO_COMPILE.value or _SUBGRAPHS.value
    subgraphs = aot_compile_cli.parse_subgraph_indices(raw_subgraphs)

    result = aot_compile_cli.compile_from_cli(
        input_model,
        output_model=output_model or None,
        output_dir=_OUTPUT_DIR.value.strip() or None,
        backend=backend or "all",
        soc_model=_SOC_MODEL.value,
        subgraphs_to_compile=subgraphs,
        keep_going=_KEEP_GOING.value,
        backend_options=_BACKEND_OPTION.value,
    )
  except (FileNotFoundError, ValueError) as error:
    raise app.UsageError(str(error)) from error

  print(result.compilation_report())
  for compiled_backend, compiled_model in result.models_with_backend:
    if not compiled_model.in_memory:
      print(
          f"Output [{compiled_backend.target_id or compiled_backend.id()}]:"
          f" {compiled_model.path}"
      )


if __name__ == "__main__":
  app.run(main)
