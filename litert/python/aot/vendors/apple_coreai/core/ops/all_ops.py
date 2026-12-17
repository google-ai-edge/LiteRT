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

"""The default operator registry: every operator family of this package."""

from collections.abc import Mapping
import types

from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import composite
from litert.python.aot.vendors.apple_coreai.core.ops import conv
from litert.python.aot.vendors.apple_coreai.core.ops import elementwise
from litert.python.aot.vendors.apple_coreai.core.ops import linalg
from litert.python.aot.vendors.apple_coreai.core.ops import pool_resize
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.ops import reduce
from litert.python.aot.vendors.apple_coreai.core.ops import shape
from litert.python.aot.vendors.apple_coreai.core.ops import space_depth

FAMILIES: Mapping[str, Mapping[str, registry.OpRegistration]] = {
    "elementwise": elementwise.REGISTRATIONS,
    "shape": shape.REGISTRATIONS,
    "reduce": reduce.REGISTRATIONS,
    "quant": quant.REGISTRATIONS,
    "linalg": linalg.REGISTRATIONS,
    "conv": conv.REGISTRATIONS,
    "pool_resize": pool_resize.REGISTRATIONS,
    "space_depth": space_depth.REGISTRATIONS,
    "composite": composite.REGISTRATIONS,
}
"""Operator family (module) name to its registrations."""

FAMILIES = types.MappingProxyType(FAMILIES)
_DEFAULT_REGISTRY: registry.OpRegistry = registry.build_registry(
    *FAMILIES.values()
)


def default_registry() -> registry.OpRegistry:
  """The registry of every operator this package lowers.

  Returns:
    A read-only mapping from TFLite operator name to registration.
  """
  return _DEFAULT_REGISTRY
