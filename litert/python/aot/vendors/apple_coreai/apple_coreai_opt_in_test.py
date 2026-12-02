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

"""Tests that the Apple CoreAI backend is available only once imported.

This test must not import `apple_coreai_backend` at module level: it checks
the state of the registries before and after the opt-in import.
"""

import importlib

from absl.testing import absltest as googletest
from litert.python.aot import aot_compile as aot_compile_lib
from litert.python.aot.core import aot_types
from litert.python.aot.core import apply_plugin
from litert.python.aot.vendors import import_vendor
from litert.python.aot.vendors.apple_coreai import target as target_lib
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder


def _add_model() -> aot_types.Model:
  builder = tflite_model_builder.ModelBuilder()
  lhs = builder.add_input("a", (2, 4))
  rhs = builder.add_input("b", (2, 4))
  out = builder.add_output("y", (2, 4))
  builder.add_operator("ADD", [lhs, rhs], [out])
  return aot_types.Model.create_from_bytes(builder.to_bytes())


def _all_registered_ids() -> set[str]:
  """Backend ids `AllRegisteredBackend` specializes into."""
  return {
      backend.id()
      for backend in import_vendor.AllRegisteredBackend.create({}).specialize()
  }


class AppleCoreAiOptInTest(googletest.TestCase):

  def test_backend_is_registered_only_after_its_import(self):
    apple_target = target_lib.Target(
        soc_model=target_lib.SocModel.APPLE_SILICON
    )
    # `aot_compile` imports the default vendors, which exclude Apple CoreAI.
    with self.assertRaisesRegex(
        ValueError, "Unsupported backend id: apple_coreai"
    ):
      aot_compile_lib.aot_compile(_add_model(), target=apple_target)
    self.assertIsNone(
        apply_plugin.find_python_plugin(target_lib.SocManufacturer.APPLE)
    )
    # Compiling for all registered backends skips Apple CoreAI.
    self.assertNotIn(target_lib.Target.backend_id(), _all_registered_ids())

    backend_module = importlib.import_module(
        ".apple_coreai_backend", target_lib.__package__
    )

    self.assertIn(target_lib.Target.backend_id(), _all_registered_ids())
    self.assertIs(
        import_vendor.import_vendor(target_lib.Target.backend_id()),
        backend_module.AppleCoreAiBackend,
    )
    self.assertIs(
        apply_plugin.find_python_plugin(target_lib.SocManufacturer.APPLE),
        backend_module.apple_coreai_python_plugin,
    )
    result = aot_compile_lib.aot_compile(_add_model(), target=apple_target)
    self.assertEmpty(result.failed_backends)
    self.assertLen(result.models_with_backend, 1)


if __name__ == "__main__":
  googletest.main()
