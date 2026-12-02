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

"""Apple CoreAI-specific runtime options for LiteRT compiled models.

These options configure the Apple CoreAI dispatch runtime
(`libLiteRtDispatch_AppleCoreAI.dylib`) when a compiled model runs on the NPU
of an Apple silicon device. They mirror the C API in
`litert/c/options/litert_apple_coreai_options.h`; unset fields keep the
runtime's defaults.
"""

import dataclasses
import enum
import os
from typing import Any, Optional, Union

# pylint: disable=g-import-not-at-top
if not os.path.splitext(__file__)[0].endswith(
    os.path.join("ai_edge_litert", "apple_coreai_options")
):
  from litert.python.litert_wrapper.compiled_model_wrapper import option_utils
else:
  from ai_edge_litert import option_utils
# pylint: enable=g-import-not-at-top

_FORBIDDEN_DIRECTORY_CHARACTERS = ("\n", "\r", "\0")


class AppleCoreAiComputeUnit(enum.IntEnum):
  """Compute unit the CoreAI runtime prefers when it specializes a model.

  The values mirror `LiteRtAppleCoreAiComputeUnit` and are part of the
  serialized options payload.
  """

  AUTO = 0
  """Let the CoreAI runtime decide."""

  CPU = 1
  """Prefer the CPU."""

  GPU = 2
  """Prefer the GPU."""

  NEURAL_ENGINE = 3
  """Prefer the Apple Neural Engine."""


@dataclasses.dataclass
class AppleCoreAiOptions:
  """Apple CoreAI-specific options for a LiteRT compiled model.

  Attributes:
    compute_unit: Compute unit the CoreAI runtime should prefer; `None` keeps
      the runtime default (`AUTO`).
    model_cache_directory: Directory under which the runtime extracts and caches
      compiled CoreAI models; `None` keeps the default (the system temporary
      directory). Must not contain line breaks or NUL characters.
    keep_model_cache: Whether to retain the extracted `.aimodel` directory and
      the specialized `.aimodelx` entry in `AIModelCache.default` when the model
      is destroyed; `None` keeps the runtime default (`False`, which evicts
      both on destruction).
  """

  COMPUTE_UNIT = AppleCoreAiComputeUnit

  compute_unit: Optional[AppleCoreAiComputeUnit] = None
  model_cache_directory: Optional[Union[str, os.PathLike[str]]] = None
  keep_model_cache: Optional[bool] = None

  def __post_init__(self):
    self.validate()

  def validate(self) -> None:
    """Checks the field values.

    Raises:
      TypeError: If a field has the wrong type.
      ValueError: If a field has an invalid value.
    """
    if self.compute_unit is not None:
      if isinstance(self.compute_unit, bool) or not isinstance(
          self.compute_unit, int
      ):
        raise TypeError(
            "compute_unit must be an AppleCoreAiComputeUnit, got"
            f" {self.compute_unit!r}."
        )
      try:
        self.compute_unit = AppleCoreAiComputeUnit(self.compute_unit)
      except ValueError as error:
        raise ValueError(
            f"Unknown Apple CoreAI compute unit {self.compute_unit!r}; valid"
            f" values are {[unit.name for unit in AppleCoreAiComputeUnit]}."
        ) from error
    if self.model_cache_directory is not None:
      if not isinstance(self.model_cache_directory, (str, os.PathLike)):
        raise TypeError(
            "model_cache_directory must be a str or os.PathLike, got"
            f" {type(self.model_cache_directory).__name__}."
        )
      directory = os.fspath(self.model_cache_directory)
      if not isinstance(directory, str):
        raise TypeError("model_cache_directory must be a text path.")
      if any(char in directory for char in _FORBIDDEN_DIRECTORY_CHARACTERS):
        raise ValueError(
            "model_cache_directory must not contain line breaks or NUL"
            f" characters: {directory!r}."
        )
    if self.keep_model_cache is not None and not isinstance(
        self.keep_model_cache, bool
    ):
      raise TypeError(
          f"keep_model_cache must be a bool, got {self.keep_model_cache!r}."
      )

  def _as_flat_kwargs(self) -> dict[str, Any]:
    """Returns kwargs for the internal pybind wrapper."""
    self.validate()
    return {
        "apple_coreai_compute_unit": option_utils.optional_enum_to_int(
            self.compute_unit
        ),
        "apple_coreai_model_cache_directory": (
            ""
            if self.model_cache_directory is None
            else os.fspath(self.model_cache_directory)
        ),
        "apple_coreai_keep_model_cache": option_utils.optional_bool_to_int(
            self.keep_model_cache
        ),
    }
