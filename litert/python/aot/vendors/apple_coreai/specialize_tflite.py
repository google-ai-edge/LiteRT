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

r"""Compiles a portable Apple CoreAI `.tflite` model for one Apple SoC (macOS).

On a Mac, `aot_compile` with `Target(soc_model="h18p")` compiles for a SoC
directly. This tool does it later, for a model already compiled for Apple
CoreAI without a SoC (for example on Linux):

  specialize_tflite --input=model.tflite --output=model_h18p.tflite \
      --soc_model=h18p [--compute_unit=auto|neural_engine|gpu]

The output loads only on that SoC and cannot be compiled again. On failure the
error is printed to stderr, the exit status is 1 and `--output` is untouched.
"""

from collections.abc import Sequence
import pathlib
import sys
import tempfile

from absl import app
from absl import flags

from litert.python.aot.vendors.apple_coreai.core import compiler
from litert.python.aot.vendors.apple_coreai.core import options
from litert.python.litert_model import litert_model as ir
from litert.vendors.apple_coreai.tools import aimodel_device_compiler
from litert.vendors.apple_coreai.tools import lcai_writer

_INPUT = flags.DEFINE_string(
    "input", None, "Portable .tflite model compiled for Apple CoreAI."
)
_OUTPUT = flags.DEFINE_string("output", None, ".tflite model to write.")
_SOC_MODEL = flags.DEFINE_enum(
    "soc_model",
    None,
    list(aimodel_device_compiler.SOC_PLATFORMS),
    "Apple SoC to compile for (`AIModel.deviceArchitectureName`).",
)
_COMPUTE_UNIT = flags.DEFINE_enum(
    "compute_unit",
    options.ComputeUnit.AUTO.value,
    [unit.value for unit in options.ComputeUnit],
    "Compute unit the compiled model prefers.",
)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {' '.join(argv[1:])}")
  input_path, output, soc_model = _INPUT.value, _OUTPUT.value, _SOC_MODEL.value
  if not input_path or not output or not soc_model:
    raise app.UsageError("--input, --output and --soc_model must be non-empty.")
  try:
    with tempfile.TemporaryDirectory(prefix="specialize_tflite_") as work_dir:
      model = compiler.specialize_dispatch_model(
          input_path,
          work_dir=work_dir,
          soc_model=soc_model,
          compute_unit=_COMPUTE_UNIT.value,
      )
    lcai_writer.atomic_write_bytes(pathlib.Path(output), model)
  except (
      ValueError,
      OSError,
      ir.LiteRtError,
      aimodel_device_compiler.DeviceCompilationError,
  ) as error:
    print(f"specialize_tflite: error: {error}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
  flags.mark_flags_as_required(["input", "output", "soc_model"])
  app.run(main)
