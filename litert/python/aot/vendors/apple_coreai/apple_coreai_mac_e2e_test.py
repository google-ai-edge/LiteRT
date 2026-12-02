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

"""End-to-end test of the Mac Python flow on the real CoreAI runtime.

Compiles real `.tflite` models with `aot_compile` for Apple CoreAI, runs the
result with `CompiledModel` on the NPU through the real
`libLiteRtDispatch_AppleCoreAI.dylib`, and compares the outputs with the same
source model run on the CPU. Needs a Mac with macOS 27 or later.

The device tests also compile for this Mac's SoC with Apple's `coreai-build`.
They need `--test_env=APPLE_COREAI_TEST_HOST_SOC=<soc>` (this Mac's
`AIModel.deviceArchitectureName`, e.g. `h17c`) and are skipped without it.
"""

from collections.abc import Iterator
import contextlib
import os
import pathlib
import sys
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot import aot_compile as aot_compile_lib
from litert.python.aot.core import common
from litert.python.aot.core import test_common
from litert.python.aot.vendors.apple_coreai import apple_coreai_backend  # pylint: disable=unused-import
from litert.python.aot.vendors.apple_coreai import target as target_lib
from litert.python.aot.vendors.apple_coreai.core import compiler
from litert.python.litert_model import litert_model as ir
from litert.python.litert_wrapper.compiled_model_wrapper import compiled_model as compiled_model_lib
from litert.python.litert_wrapper.compiled_model_wrapper import options as options_lib
from litert.python.litert_wrapper.environment_wrapper import environment as env_lib

_DISPATCH_DYLIB = pathlib.Path(
    "vendors/apple_coreai/dispatch/libLiteRtDispatch_AppleCoreAI.dylib"
)
_HOST_SOC_ENV = "APPLE_COREAI_TEST_HOST_SOC"


@contextlib.contextmanager
def _capture_native_stderr(log_path: pathlib.Path) -> Iterator[None]:
  """Redirects file descriptor 2 to `log_path` while the block runs."""
  sys.stderr.flush()
  log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
  saved_stderr: int | None = None
  try:
    saved_stderr = os.dup(2)
    os.dup2(log_fd, 2)
    yield
  finally:
    sys.stderr.flush()
    if saved_stderr is not None:
      os.dup2(saved_stderr, 2)
      os.close(saved_stderr)
    os.close(log_fd)


def _npu_options(cache_dir: pathlib.Path) -> options_lib.Options:
  """Neural Engine options with a fresh CoreAI model cache in `cache_dir`."""
  cache_dir.mkdir(parents=True)
  return options_lib.Options(
      hardware_accelerators=options_lib.HardwareAccelerator.NPU,
      apple_coreai_options=options_lib.AppleCoreAiOptions(
          compute_unit=options_lib.AppleCoreAiComputeUnit.NEURAL_ENGINE,
          model_cache_directory=cache_dir,
      ),
  )


def _npu_environment() -> env_lib.Environment:
  """An environment with the real CoreAI dispatch library."""
  dispatch_dir = common.get_resource(_DISPATCH_DYLIB).parent
  return env_lib.Environment.create(dispatch_library_path=str(dispatch_dir))


def _run(
    model_path: pathlib.Path,
    environment: env_lib.Environment,
    options: options_lib.Options,
    seed: int,
) -> tuple[list[np.ndarray], bool]:
  """Runs signature 0 on seeded random inputs.

  Args:
    model_path: The model to run.
    environment: The LiteRT environment.
    options: The compiled model options.
    seed: Seed for the random inputs, so two runs see the same inputs.

  Returns:
    The outputs of signature 0 and `is_fully_accelerated()`.
  """
  with compiled_model_lib.CompiledModel.from_file(
      str(model_path), environment=environment, options=options
  ) as model:
    signature_key = list(model.get_signature_list())[0]
    input_details = model.get_input_tensor_details(signature_key)
    output_details = model.get_output_tensor_details(signature_key)
    input_buffers = model.create_input_buffers(0)
    output_buffers = model.create_output_buffers(0)
    try:
      rng = np.random.default_rng(seed)
      for buffer, detail in zip(
          input_buffers, input_details.values(), strict=True
      ):
        if detail["dtype"] != "float32":
          raise ValueError(f"Unsupported input dtype in test: {detail}")
        buffer.write(rng.standard_normal(detail["shape"]).astype(np.float32))
      model.run_by_index(0, input_buffers, output_buffers)
      outputs = []
      for buffer, detail in zip(
          output_buffers, output_details.values(), strict=True
      ):
        shape = tuple(detail["shape"])
        outputs.append(
            buffer.read(int(np.prod(shape)), np.float32).reshape(shape)
        )
    finally:
      for buffer in input_buffers + output_buffers:
        buffer.destroy()
    return outputs, model.is_fully_accelerated()


class AppleCoreAiMacE2eTest(
    test_common.TestWithTfliteModels, parameterized.TestCase
):

  def _compile(
      self, model_name: str, target: target_lib.Target, **kwargs: Any
  ) -> pathlib.Path:
    """Compiles `model_name` for `target` with `aot_compile`."""
    source_path = self.get_model_path(model_name)
    output_dir = self.output_dir() / repr(target)
    result = aot_compile_lib.aot_compile(
        str(source_path), output_dir=output_dir, target=target, **kwargs
    )
    self.assertEmpty(result.failed_backends)
    ((_, compiled),) = result.models_with_backend
    self.assertEqual(
        compiled.path,
        output_dir / f"{source_path.stem}_{target!r}_apply_plugin.tflite",
    )
    return compiled.path

  def _assert_npu_matches_cpu(
      self, model_name: str, compiled_path: pathlib.Path, fp16: bool = False
  ) -> None:
    """Runs `compiled_path` on the Neural Engine and the source on the CPU."""
    expected, _ = _run(
        self.get_model_path(model_name),
        env_lib.Environment.create(),
        options_lib.Options(
            hardware_accelerators=options_lib.HardwareAccelerator.CPU
        ),
        seed=0,
    )
    actual, fully_accelerated = _run(
        compiled_path,
        _npu_environment(),
        _npu_options(compiled_path.parent / "coreai_cache"),
        seed=0,
    )

    # The Neural Engine may compute in float16, so allow float16 error;
    # `precision=fp16` rounds every activation, which accumulates more error.
    tolerance = 5e-2 if fp16 else 1e-2
    self.assertTrue(fully_accelerated)
    self.assertLen(actual, len(expected))
    for actual_output, expected_output in zip(actual, expected, strict=True):
      self.assertEqual(actual_output.shape, expected_output.shape)
      np.testing.assert_allclose(
          actual_output, expected_output, rtol=tolerance, atol=tolerance
      )
      cosine = np.dot(actual_output.ravel(), expected_output.ravel()) / (
          np.linalg.norm(actual_output) * np.linalg.norm(expected_output)
      )
      self.assertGreater(cosine, 0.995 if fp16 else 0.999)

  def _require_host_soc(self) -> target_lib.SocModel:
    """This Mac's device SoC; skips the test when it is not given."""
    host_soc = os.environ.get(_HOST_SOC_ENV)
    if not host_soc:
      self.skipTest(f"Pass --test_env={_HOST_SOC_ENV}=<soc> to run it.")
    soc_model = target_lib.SocModel(host_soc)  # Rejects unknown SoCs.
    self.assertNotIn(soc_model, ("ALL", "APPLE_SILICON"))
    return soc_model

  @parameterized.parameters("add_simple.tflite", "mobilenet_v2_1.0_224.tflite")
  def test_aot_compile_and_run_on_coreai_dispatch_matches_cpu(
      self, model_name: str
  ):
    target = target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON)
    self._assert_npu_matches_cpu(model_name, self._compile(model_name, target))

  @parameterized.parameters(
      ("add_simple.tflite", "auto", False),
      ("mobilenet_v2_1.0_224.tflite", "auto", True),
      ("mobilenet_v2_1.0_224.tflite", "neural_engine", True),
  )
  def test_device_compiled_for_host_soc_matches_cpu(
      self, model_name: str, compute_unit: str, fp16: bool
  ):
    host_soc = self._require_host_soc()
    # With `precision=fp16`, `fp32_outputs=in_graph` keeps the float32 output
    # conversion inside the CoreAI graph, so the model is fully accelerated.
    fp16_options = {}
    if fp16:
      fp16_options = {
          "apple_coreai_precision": "fp16",
          "apple_coreai_fp32_outputs": "in_graph",
      }
    compiled_path = self._compile(
        model_name,
        target_lib.Target(soc_model=host_soc),
        apple_coreai_compute_unit=compute_unit,
        **fp16_options,
    )
    self.assertEqual(
        ir.Model.load_from_file(compiled_path).build_stamp(),
        ("Apple", host_soc),
    )
    self._assert_npu_matches_cpu(model_name, compiled_path, fp16)

  def test_model_compiled_for_another_soc_fails_to_load(self):
    host_soc = self._require_host_soc()
    other_soc = target_lib.SocModel.H18P
    if host_soc == other_soc:
      other_soc = target_lib.SocModel.H16S
    compiled_path = self._compile(
        "add_simple.tflite", target_lib.Target(soc_model=other_soc)
    )
    stderr_log = self.output_dir() / "wrong_soc_stderr.log"
    with _capture_native_stderr(stderr_log):
      with self.assertRaises(RuntimeError):
        _run(
            compiled_path,
            _npu_environment(),
            _npu_options(self.output_dir() / "wrong_soc_cache"),
            seed=0,
        )
    self.assertIn(f'device: "{host_soc}"', stderr_log.read_text())

  def test_post_hoc_specialized_model_matches_cpu(self):
    host_soc = self._require_host_soc()
    portable = self._compile(
        "add_simple.tflite",
        target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON),
    )
    specialized_path = self.output_dir() / "post_hoc" / "add_simple.tflite"
    specialized_path.parent.mkdir()
    specialized_path.write_bytes(
        compiler.specialize_dispatch_model(
            portable,
            work_dir=self.output_dir() / "post_hoc_work",
            soc_model=host_soc,
            compute_unit="auto",
        )
    )
    self._assert_npu_matches_cpu("add_simple.tflite", specialized_path)


if __name__ == "__main__":
  googletest.main()
