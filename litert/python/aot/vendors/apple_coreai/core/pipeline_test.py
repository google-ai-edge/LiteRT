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
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import pipeline
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.litert_model import litert_model as ir


class RunTransformsTest(googletest.TestCase):

  def test_runs_in_order_with_arguments(self):
    model = ir.Model.create()
    options = options_lib.CompilerOptions()
    ops = registry.build_registry()
    calls = []

    def make(name: str) -> pipeline.Transform:
      def transform(
          seen_model: ir.Model,
          seen_options: options_lib.CompilerOptions,
          seen_registry: registry.OpRegistry,
      ) -> None:
        self.assertIs(seen_model, model)
        self.assertIs(seen_options, options)
        self.assertIs(seen_registry, ops)
        calls.append(name)

      return transform

    pipeline.run_transforms(model, options, ops, [make("a"), make("b")])
    self.assertEqual(calls, ["a", "b"])

  def test_empty_pipeline(self):
    pipeline.run_transforms(
        ir.Model.create(),
        options_lib.CompilerOptions(),
        registry.build_registry(),
        (),
    )

  def test_errors_propagate(self):
    def failing(*args: Any) -> None:
      del args
      raise ValueError("pass failed")

    with self.assertRaisesRegex(ValueError, "pass failed"):
      pipeline.run_transforms(
          ir.Model.create(),
          options_lib.CompilerOptions(),
          registry.build_registry(),
          [failing],
      )


if __name__ == "__main__":
  googletest.main()
