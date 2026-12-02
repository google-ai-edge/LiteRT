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

import os
import pathlib

from absl import app
from absl.testing import flagsaver

from absl.testing import absltest as googletest
from litert.python.aot.core import test_common
from litert.python.aot.vendors.apple_coreai import specialize_tflite
from litert.python.aot.vendors.apple_coreai.core import compiler
from litert.python.aot.vendors.apple_coreai.core import options
from litert.python.litert_model import litert_model as ir
from litert.vendors.apple_coreai.tools import fake_coreai_build


class SpecializeTfliteTest(test_common.TestWithTfliteModels):

  def setUp(self):
    super().setUp()
    self.fake = fake_coreai_build.write_fake_coreai_build(
        pathlib.Path(self.create_tempdir())
    )
    self.enter_context(fake_coreai_build.use_fake_coreai_build(self.fake))
    portable = compiler.compile_model(
        self.get_model_path("add_simple.tflite"),
        options=options.CompilerOptions(),
        work_dir=self.create_tempdir().full_path,
    )
    self.portable = self.create_tempfile(content=portable.model_bytes)
    self.output = os.path.join(self.create_tempdir().full_path, "out.tflite")

  def specialize(
      self, input_path: str, output: str, *, compute_unit: str = "auto"
  ) -> int:
    """Runs the tool for `h18p`; returns its exit status."""
    with flagsaver.flagsaver(
        input=input_path,
        output=output,
        soc_model="h18p",
        compute_unit=compute_unit,
    ):
      try:
        specialize_tflite.main(["specialize_tflite"])
      except SystemExit as error:
        assert isinstance(error.code, int)
        return error.code
    return 0

  def test_writes_the_specialized_model(self):
    self.assertEqual(self.specialize(self.portable.full_path, self.output), 0)
    model = ir.Model.load_from_file(self.output)
    self.assertEqual(model.build_stamp(), ("Apple", "h18p"))
    (invocation,) = fake_coreai_build.compile_invocations(self.fake)
    self.assertNotIn("--preferred-compute", invocation)

  def test_forwards_compute_unit_flag(self):
    self.assertEqual(
        self.specialize(
            self.portable.full_path, self.output, compute_unit="neural_engine"
        ),
        0,
    )
    (invocation,) = fake_coreai_build.compile_invocations(self.fake)
    self.assertIn("--preferred-compute", invocation)
    idx = invocation.index("--preferred-compute")
    self.assertEqual(invocation[idx + 1], "neural-engine")

  def test_already_compiled_model_leaves_the_output_untouched(self):
    self.assertEqual(self.specialize(self.portable.full_path, self.output), 0)
    existing = self.create_tempfile(content="existing")
    self.assertEqual(self.specialize(self.output, existing.full_path), 1)
    self.assertEqual(existing.read_text(), "existing")

  def test_unsupported_host_fails(self):
    self.enter_context(fake_coreai_build.use_non_macos_host())
    self.assertEqual(self.specialize(self.portable.full_path, self.output), 1)
    self.assertFalse(os.path.exists(self.output))

  def test_model_without_apple_dispatch_op_fails(self):
    source = str(self.get_model_path("add_simple.tflite"))
    self.assertEqual(self.specialize(source, self.output), 1)
    self.assertFalse(os.path.exists(self.output))

  def test_missing_input_and_invalid_flatbuffer_exit_with_status_1(self):
    missing = os.path.join(self.create_tempdir().full_path, "missing.tflite")
    self.assertEqual(self.specialize(missing, self.output), 1)
    corrupt = self.create_tempfile(content=b"not a flatbuffer")
    self.assertEqual(self.specialize(corrupt.full_path, self.output), 1)
    self.assertFalse(os.path.exists(self.output))

  def test_empty_required_flag_raises_usage_error(self):
    with self.assertRaises(app.UsageError):
      self.specialize("", self.output)


if __name__ == "__main__":
  googletest.main()
