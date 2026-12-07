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

"""Compilation target for Apple CoreAI SoCs."""

import dataclasses
import sys
from typing import Any

from litert.python.aot.core import aot_types

# The ai-edge-litert wheel supports Python 3.10.
# pylint: disable=g-import-not-at-top,g-importing-member
if sys.version_info >= (3, 11):
  from enum import StrEnum
else:
  from backports.strenum import StrEnum
# pylint: enable=g-import-not-at-top,g-importing-member

_APPLE_COREAI_BACKEND_ID = "apple_coreai"


class SocModel(StrEnum):
  """Apple CoreAI SoC model.

  `ALL` and `APPLE_SILICON` select the portable model, which CoreAI compiles on
  the device at first load. A device SoC (`AIModel.deviceArchitectureName`)
  selects code that `coreai-build` compiled ahead of time for that SoC.
  """

  ALL = "ALL"
  APPLE_SILICON = "APPLE_SILICON"
  H16S = "h16s"  # M4 Pro; macOS.
  H17C = "h17c"  # M5 Max; macOS.
  H18P = "h18p"  # A19 Pro; iOS.
  H19P = "h19p"  # A20 Pro; iOS.


class SocManufacturer(StrEnum):
  """Apple CoreAI SoC manufacturer."""

  APPLE = "Apple"


@dataclasses.dataclass
class Target(aot_types.Target):
  """Compilation target for Apple CoreAI SoCs.

  Attributes:
    soc_model: The Apple SoC model; see `SocModel`.
    soc_manufacturer: The SoC manufacturer (`Apple`).
  """

  soc_model: SocModel = SocModel.ALL
  soc_manufacturer: SocManufacturer = SocManufacturer.APPLE

  @classmethod
  def backend_id(cls) -> str:
    """Returns the unique identifier of the Apple CoreAI backend."""
    return _APPLE_COREAI_BACKEND_ID

  def __hash__(self) -> int:
    return hash((self.soc_manufacturer, self.soc_model))

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, Target):
      return NotImplemented
    return (
        self.soc_manufacturer == other.soc_manufacturer
        and self.soc_model == other.soc_model
    )

  def __repr__(self) -> str:
    return f"{self.soc_manufacturer.value}_{self.soc_model.value}"

  def flatten(self) -> dict[str, Any]:
    """Serializes the target to a configuration dictionary."""
    flattened_target = super().flatten()
    flattened_target.update({
        "soc_manufacturer": self.soc_manufacturer.value,
        "soc_model": self.soc_model.value,
    })
    return flattened_target

  def __setattr__(self, name: str, value: Any) -> None:
    # Coerces the enum fields on construction and on assignment, so string
    # values such as "APPLE_SILICON" work and invalid values fail immediately.
    if name in ("soc_model", "soc_manufacturer"):
      enum_type = SocModel if name == "soc_model" else SocManufacturer
      try:
        value = enum_type(value)
      except ValueError as error:
        raise ValueError(
            f"{name} must be one of {[member.value for member in enum_type]},"
            f" got {value!r}."
        ) from error
    super().__setattr__(name, value)
