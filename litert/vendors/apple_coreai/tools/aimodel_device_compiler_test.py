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

"""Tests for aimodel_device_compiler, run against the fake coreai-build."""

import os
import pathlib
import sys
from unittest import mock

from absl.testing import parameterized

from absl.testing import absltest as googletest
from litert.vendors.apple_coreai.tools import aimodel_device_compiler as device_compiler
from litert.vendors.apple_coreai.tools import fake_coreai_build

_Error = device_compiler.DeviceCompilationError
_PLATFORMS = {"h16s": "macOS", "h17c": "macOS", "h18p": "iOS", "h19p": "iOS"}


class AimodelDeviceCompilerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.create_tempdir().full_path)
    self.source = self.root / "model.aimodel"
    self.source.mkdir()
    (self.source / "main.mlirb").write_bytes(b"portable")
    self.output = self.root / "out" / "model.aimodelc"
    self.fake = self.root / "coreai-build"

  def _compile(
      self,
      soc_model: str = "h18p",
      *,
      mode: str = "ok",
      compute_unit: str = "auto",
      version: str = fake_coreai_build.DEFAULT_VERSION,
  ) -> pathlib.Path:
    fake_coreai_build.write_fake_coreai_build(
        self.root, mode=mode, version=version
    )
    with fake_coreai_build.use_fake_coreai_build(self.fake):
      return device_compiler.compile_for_device(
          self.source, self.output, soc_model, compute_unit=compute_unit
      )

  def _assert_nothing_written(self):
    if self.output.parent.exists():
      self.assertEmpty(list(self.output.parent.iterdir()))

  @parameterized.parameters(*_PLATFORMS.items())
  def test_compiles_soc_with_exact_command_line(self, soc_model, platform):
    self.assertEqual(dict(device_compiler.SOC_PLATFORMS), _PLATFORMS)
    with self.assertNoLogs(level="WARNING"):
      self.assertEqual(self._compile(soc_model), self.output)
    self.assertEqual(list(self.output.parent.iterdir()), [self.output])
    self.assertTrue((self.output / f"main-{soc_model}.mlirb").is_file())
    self.assertFalse((self.output / "main.mlirb").exists())
    [arguments] = fake_coreai_build.compile_invocations(self.fake)
    self.assertEqual(
        arguments[:-1],
        [
            "compile",
            str(self.source),
            "--platform",
            platform,
            "--min-deployment-version",
            "27.0",
            "--architecture",
            soc_model,
            "--output",
        ],
    )
    # coreai-build writes to a sibling temporary directory, renamed on success.
    self.assertEqual(pathlib.Path(arguments[-1]).parent, self.output.parent)

  @parameterized.parameters(("neural_engine", "neural-engine"), ("gpu", "gpu"))
  def test_passes_preferred_compute(self, compute_unit, preferred):
    self._compile(compute_unit=compute_unit)
    [arguments] = fake_coreai_build.compile_invocations(self.fake)
    self.assertEqual(arguments[8:10], ["--preferred-compute", preferred])

  @parameterized.named_parameters(
      ("unknown_soc", "h99x", "auto", None, "Unsupported soc_model"),
      ("upper_case_soc", "H18P", "auto", None, "Unsupported soc_model"),
      ("cpu", "h18p", "cpu", None, "Unsupported soc_model"),
      ("no_main_mlirb", "h18p", "auto", "main.mlirb", "has no main.mlirb"),
      (
          "existing_output",
          "h18p",
          "auto",
          "out/model.aimodelc",
          r"new \*\.aimodelc path",
      ),
      (
          "output_not_aimodelc",
          "h18p",
          "auto",
          "out/model.aimodel",
          r"new \*\.aimodelc path",
      ),
  )
  def test_rejects_invalid_arguments(
      self, soc_model, compute_unit, path, expected_error
  ):
    if path == "main.mlirb":
      (self.source / path).unlink()
    elif path:
      self.output = self.root / path
      if path.endswith("aimodelc"):
        self.output.mkdir(parents=True)
    with self.assertRaisesRegex(ValueError, expected_error):
      self._compile(soc_model, compute_unit=compute_unit)
    self.assertEmpty(fake_coreai_build.compile_invocations(self.fake))

  def test_requires_macos(self):
    with mock.patch.object(sys, "platform", "linux"):
      with self.assertRaisesRegex(_Error, "needs macOS"):
        device_compiler.check_device_compilation_host()
    with fake_coreai_build.use_non_macos_host():
      with self.assertRaisesRegex(_Error, "needs macOS"):
        device_compiler.compile_for_device(
            self.source, self.output, "h18p", compute_unit="auto"
        )
    self._assert_nothing_written()

  def test_darwin_host_check_runs_xcrun_and_wraps_errors(self):
    with mock.patch.object(sys, "platform", "darwin"):
      with mock.patch.object(
          device_compiler,
          "_run",
          autospec=True,
          return_value=("/path/to/coreai-build\n", ""),
      ) as mock_run:
        self.assertEqual(
            device_compiler.check_device_compilation_host(),
            "/path/to/coreai-build",
        )
        mock_run.assert_called_once_with(
            ["/usr/bin/xcrun", "-f", "coreai-build"], mock.ANY
        )
      with mock.patch.object(
          device_compiler,
          "_run",
          autospec=True,
          side_effect=_Error("xcrun failed"),
      ):
        with self.assertRaisesRegex(_Error, "MetalToolchain"):
          device_compiler.check_device_compilation_host()

  @parameterized.parameters(
      ("fail", "auto", "Exit code 1"),
      ("no_output", "auto", "got: nothing"),
      ("wrong_soc_name", "auto", "got: model.wrong.aimodelc"),
      ("missing_llir", "neural_engine", "No Neural Engine code for h18p"),
      ("mps_import_failure", "gpu", "Failed to import MPS module"),
      ("anec_compile_failure", "auto", "ANECCompileOffline"),
      ("anec_compile_failure", "neural_engine", "ANECCompileOffline"),
  )
  def test_rejects_bad_coreai_build_output(self, mode, compute_unit, message):
    with self.assertRaisesRegex(_Error, message):
      self._compile(mode=mode, compute_unit=compute_unit)
    self._assert_nothing_written()

  def test_gpu_ignores_neural_engine_compiler_failure(self):
    self._compile(mode="anec_compile_failure", compute_unit="gpu")
    self.assertTrue((self.output / "main-h18p.mlirb").is_file())

  def test_timeout_kills_process_group(self):
    # The fake's sleeping child holds the output pipes, so this returns only
    # if the whole process group was killed.
    with mock.patch.object(device_compiler, "_TIMEOUT_S", 1):
      with self.assertRaisesRegex(_Error, "Timed out after 1 s"):
        self._compile(mode="timeout")
    self._assert_nothing_written()

  @parameterized.named_parameters(
      ("unverified_version", "3605.6.3", "ok", "3605.6.3 is not the verified"),
      (
          "auto_without_neural_engine_code",
          fake_coreai_build.DEFAULT_VERSION,
          "missing_llir",
          "No Neural Engine code for h18p (compute_unit=auto)",
      ),
  )
  def test_warns(self, version, mode, message):
    with self.assertLogs(level="WARNING") as logs:
      self._compile(mode=mode, version=version)
    self.assertIn(message, "\n".join(logs.output))
    self.assertTrue((self.output / "main-h18p.mlirb").is_file())

  def test_toolchain_env_prepends_toolchain_frameworks(self):
    toolchain = self.root.resolve() / "Metal.xctoolchain"
    frameworks = toolchain / "System" / "Library" / "PrivateFrameworks"
    frameworks.mkdir(parents=True)
    tool = toolchain / "usr" / "bin" / "coreai-build"
    tool.parent.mkdir(parents=True)
    tool.touch()
    link = self.root / "coreai-build-link"
    link.symlink_to(tool)
    with mock.patch.dict(os.environ, {"DYLD_FRAMEWORK_PATH": "/other"}):
      for executable in (tool, link):
        self.assertEqual(
            device_compiler._toolchain_env(str(executable)),
            {**os.environ, "DYLD_FRAMEWORK_PATH": f"{frameworks}:/other"},
        )
      self.assertIsNone(device_compiler._toolchain_env(str(self.fake)))


if __name__ == "__main__":
  googletest.main()
