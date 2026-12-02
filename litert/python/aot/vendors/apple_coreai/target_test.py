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

from typing import Any

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai import target as target_lib
from litert.vendors.apple_coreai.tools import aimodel_device_compiler


class TargetTest(googletest.TestCase):

  def test_defaults(self):
    target = target_lib.Target()
    self.assertEqual(target.soc_model, target_lib.SocModel.ALL)
    self.assertEqual(target.soc_manufacturer, target_lib.SocManufacturer.APPLE)
    self.assertEqual(target.backend_id(), "apple_coreai")
    self.assertEqual(repr(target), "Apple_ALL")

  def test_string_soc_fields_are_coerced_to_enums(self):
    soc_model: Any = "APPLE_SILICON"
    soc_manufacturer: Any = "Apple"
    target = target_lib.Target(
        soc_model=soc_model, soc_manufacturer=soc_manufacturer
    )
    self.assertIs(target.soc_model, target_lib.SocModel.APPLE_SILICON)
    self.assertIs(target.soc_manufacturer, target_lib.SocManufacturer.APPLE)
    self.assertEqual(repr(target), "Apple_APPLE_SILICON")
    self.assertEqual(target.flatten()["soc_model"], "APPLE_SILICON")
    self.assertEqual(
        target, target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON)
    )
    all_models: Any = "ALL"
    target.soc_model = all_models
    self.assertIs(target.soc_model, target_lib.SocModel.ALL)

  def test_invalid_soc_fields_raise(self):
    untyped: Any = "M4"
    with self.assertRaisesRegex(ValueError, r"soc_model must be one of"):
      target_lib.Target(soc_model=untyped)
    with self.assertRaisesRegex(ValueError, r"soc_manufacturer must be one of"):
      target_lib.Target(soc_manufacturer=untyped)

  def test_apple_silicon_target(self):
    target = target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON)
    self.assertEqual(repr(target), "Apple_APPLE_SILICON")
    self.assertEqual(
        target.flatten(),
        {
            "backend_id": "apple_coreai",
            "soc_manufacturer": "Apple",
            "soc_model": "APPLE_SILICON",
        },
    )

  def test_device_soc_models_match_the_device_compiler(self):
    portable = {target_lib.SocModel.ALL, target_lib.SocModel.APPLE_SILICON}
    self.assertCountEqual(
        set(target_lib.SocModel) - portable,
        aimodel_device_compiler.SOC_PLATFORMS,
    )

  def test_device_soc_target(self):
    soc_model: Any = "h18p"
    target = target_lib.Target(soc_model=soc_model)
    self.assertEqual(repr(target), "Apple_h18p")
    self.assertEqual(
        target.flatten(),
        {
            "backend_id": "apple_coreai",
            "soc_manufacturer": "Apple",
            "soc_model": "h18p",
        },
    )

  def test_equality_and_hash(self):
    first = target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON)
    second = target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON)
    all_target = target_lib.Target(soc_model=target_lib.SocModel.ALL)
    self.assertEqual(first, second)
    self.assertEqual(hash(first), hash(second))
    self.assertNotEqual(first, all_target)
    self.assertNotEqual(first, "Apple_APPLE_SILICON")


if __name__ == "__main__":
  googletest.main()
