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

"""Compiles a portable CoreAI `.aimodel` for one Apple SoC with `coreai-build`.

`coreai-build` (Apple's Metal Toolchain, macOS only) writes a compiled
`<name>.<soc>.aimodelc`, which Core AI loads only on that SoC.
"""

from collections.abc import Mapping, Sequence
import contextlib
import logging
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import types

# Hardware-verified SoCs: `coreai-build --architecture` (which is also
# `AIModel.deviceArchitectureName`) -> `coreai-build --platform`.
SOC_PLATFORMS: Mapping[str, str] = types.MappingProxyType({
    "h16s": "macOS",  # M4 Pro
    "h17c": "macOS",  # M5 Max
    "h18p": "iOS",  # A19 Pro (iPhone 17 Pro)
    "h19p": "iOS",  # A20 Pro (iPhone 18 Pro)
})

_XCRUN = "/usr/bin/xcrun"
_MIN_OS_VERSION = "27.0"
_TIMEOUT_S = 1800.0
_SHORT_TIMEOUT_S = 120.0
_LOG_TAIL = 4000  # Characters of coreai-build output in error messages.
_VERIFIED_VERSION = "3600.83.1"  # coreai-build of Xcode 27.0.
_PREFERRED_COMPUTE: Mapping[str, str | None] = types.MappingProxyType({
    "auto": None,
    "neural_engine": "neural-engine",
    "gpu": "gpu",
})


class DeviceCompilationError(RuntimeError):
  """coreai-build is unavailable, failed, timed out or wrote unusable output."""


def check_device_compilation_host() -> str:
  """Returns `xcrun -f coreai-build`; raises DeviceCompilationError if none."""
  if sys.platform != "darwin":
    raise DeviceCompilationError(
        f"coreai-build needs macOS, not {sys.platform}. Compile a portable"
        " model (soc_model=APPLE_SILICON) instead; devices compile it on load."
    )
  try:
    return _run([_XCRUN, "-f", "coreai-build"], _SHORT_TIMEOUT_S)[0].strip()
  except DeviceCompilationError as error:
    raise DeviceCompilationError(
        f"{error}\nInstall Apple's Metal Toolchain (`xcodebuild"
        " -downloadComponent MetalToolchain`) and select Xcode 27.0."
    ) from error


def compile_for_device(
    aimodel_dir: pathlib.Path,
    output_dir: pathlib.Path,
    soc_model: str,
    *,
    compute_unit: str,
) -> pathlib.Path:
  """Compiles the portable bundle `aimodel_dir` for `soc_model`.

  Args:
    aimodel_dir: Portable `.aimodel` bundle (with a root `main.mlirb`).
    output_dir: New `*.aimodelc` path. Receives coreai-build's output unchanged,
      renamed from a sibling temporary directory.
    soc_model: A key of `SOC_PLATFORMS`: `--architecture`, with its value as
      `--platform` and `--min-deployment-version 27.0`.
    compute_unit: "auto", "neural_engine" (also requires Neural Engine code) or
      "gpu"; passed as `--preferred-compute` unless "auto".

  Returns:
    `output_dir`.

  Raises:
    ValueError: On an unknown `soc_model` or `compute_unit`, no
      `aimodel_dir/main.mlirb`, or an existing or non-`.aimodelc` `output_dir`.
    DeviceCompilationError: See `check_device_compilation_host`; or
      coreai-build failed, ran for 30 minutes, or wrote unusable output.
  """
  aimodel_dir, output_dir = pathlib.Path(aimodel_dir), pathlib.Path(output_dir)
  if soc_model not in SOC_PLATFORMS or compute_unit not in _PREFERRED_COMPUTE:
    raise ValueError(
        f"Unsupported soc_model {soc_model!r} or compute_unit {compute_unit!r};"
        f" expected {list(SOC_PLATFORMS)} and {list(_PREFERRED_COMPUTE)}."
    )
  if not (aimodel_dir / "main.mlirb").is_file():
    raise ValueError(f"{aimodel_dir} has no main.mlirb.")
  if output_dir.suffix != ".aimodelc" or os.path.lexists(output_dir):
    raise ValueError(f"Output {output_dir} must be a new *.aimodelc path.")
  tool = check_device_compilation_host()
  _warn_if_unverified_version(tool)
  command = [tool, "compile", str(aimodel_dir)]
  command += ["--platform", SOC_PLATFORMS[soc_model]]
  command += ["--min-deployment-version", _MIN_OS_VERSION]
  command += ["--architecture", soc_model]
  if preferred := _PREFERRED_COMPUTE[compute_unit]:
    command += ["--preferred-compute", preferred]
  output_dir.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(
      prefix=f".{output_dir.name}.", dir=output_dir.parent
  ) as work:
    log = "".join(_run([*command, "--output", work], _TIMEOUT_S))
    bundle = _verify(pathlib.Path(work), soc_model, compute_unit, log)
    os.rename(bundle, output_dir)
  return output_dir


def _run(command: Sequence[str], timeout_s: float) -> tuple[str, str]:
  """Runs `command` in a new session; returns its `(stdout, stderr)`."""
  try:
    popen = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
        env=_toolchain_env(command[0]),
    )
  except OSError as error:
    raise DeviceCompilationError(f"Cannot run {command[0]}: {error}") from error
  with popen:
    try:
      stdout, stderr = popen.communicate(timeout=timeout_s)
    except BaseException as error:  # E.g. `KeyboardInterrupt`.
      # Kill helpers too, so none keeps writing into a deleted directory.
      with contextlib.suppress(ProcessLookupError):
        os.killpg(popen.pid, signal.SIGKILL)
      popen.communicate()
      if isinstance(error, subprocess.TimeoutExpired):
        raise DeviceCompilationError(
            f"Timed out after {timeout_s:g} s: {' '.join(command)}"
        ) from error
      raise
  if popen.returncode:
    raise DeviceCompilationError(
        f"Exit code {popen.returncode}: {' '.join(command)}\n"
        f"{(stdout + stderr)[-_LOG_TAIL:]}"
    )
  return stdout, stderr


# coreai-build in Xcode 27.0 links its CoreAI* frameworks from the host's
# `/System/Library/SubFrameworks`, not from its `.xctoolchain`'s matching
# `System/Library/PrivateFrameworks`. Remove this once `otool -l $(xcrun -f
# coreai-build)` shows `@rpath/CoreAIAsset.framework` and an `LC_RPATH` to
# `@executable_path/../../System/Library/PrivateFrameworks`.
def _toolchain_env(executable: str) -> dict[str, str] | None:
  """Builds an environment with the toolchain's private frameworks first.

  Args:
    executable: Path to the `coreai-build` binary.

  Returns:
    A copy of `os.environ` with `DYLD_FRAMEWORK_PATH` prefixed by the enclosing
    `.xctoolchain`'s `System/Library/PrivateFrameworks`, or `None` when
    `executable` is not under an `.xctoolchain` directory containing
    `System/Library/PrivateFrameworks`.
  """
  path = pathlib.Path(executable)
  for parent in (*path.absolute().parents, *path.resolve().parents):
    frameworks = parent / "System" / "Library" / "PrivateFrameworks"
    if parent.suffix == ".xctoolchain" and frameworks.is_dir():
      env = dict(os.environ)
      paths = [str(frameworks), env.get("DYLD_FRAMEWORK_PATH", "")]
      env["DYLD_FRAMEWORK_PATH"] = ":".join(filter(None, paths))
      return env
  return None


def _warn_if_unverified_version(tool: str) -> None:
  """Warns unless `tool --version` is the hardware-verified version."""
  try:
    stdout, _ = _run([tool, "--version"], _SHORT_TIMEOUT_S)
    version = stdout.strip().removeprefix("coreai-build").strip()
  except DeviceCompilationError as error:
    version = f"unknown ({error})"
  if version != _VERIFIED_VERSION:
    logging.warning(
        "coreai-build %s is not the verified version %s (Xcode 27.0); others"
        " can fail or silently degrade bundles (e.g. Xcode 27.2 for iOS).",
        version,
        _VERIFIED_VERSION,
    )


def _verify(
    work: pathlib.Path, soc: str, compute_unit: str, log: str
) -> pathlib.Path:
  """Checks coreai-build's output in `work`; returns its `.aimodelc`."""
  # coreai-build exits with 0 after printing one of these when its MPSGraph or
  # Neural Engine (not needed for compute_unit=gpu) compiler fails.
  markers = ["Failed to import MPS module", "ANECCompileOffline() failed"]
  for marker in markers[: 1 if compute_unit == "gpu" else 2]:
    if marker in log:
      raise DeviceCompilationError(
          f"coreai-build reported '{marker}' for {soc}.\n{log[-_LOG_TAIL:]}"
      )
  entries = sorted(
      entry.name for entry in work.iterdir() if not entry.name.startswith(".")
  )
  bundle = work / entries[0] if len(entries) == 1 else None
  if (
      bundle is None
      or not bundle.name.endswith(f".{soc}.aimodelc")
      or not (bundle / f"main-{soc}.mlirb").is_file()
      or (bundle / "main.mlirb").exists()
  ):
    raise DeviceCompilationError(
        f"coreai-build did not write one <name>.{soc}.aimodelc with"
        f" main-{soc}.mlirb and no main.mlirb (got:"
        f" {', '.join(entries) or 'nothing'}).\n{log[-_LOG_TAIL:]}"
    )
  # Neural Engine code is in non-empty `binary_<n>.llir.bundle` directories.
  ane_files = bundle.glob("**/binary_*.llir.bundle/**/*")
  if compute_unit != "gpu" and not any(path.is_file() for path in ane_files):
    if compute_unit == "neural_engine":
      tail = f"\n{log[-_LOG_TAIL:]}" if log else ""
      raise DeviceCompilationError(f"No Neural Engine code for {soc}.{tail}")
    logging.warning("No Neural Engine code for %s (compute_unit=auto).", soc)
  return bundle
