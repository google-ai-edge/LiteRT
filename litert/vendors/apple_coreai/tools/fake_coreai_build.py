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

"""A fake Apple `coreai-build` for tests of device compilation on any host.

In mode "ok", `compile` writes Xcode 27.0's `<stem>.<soc>.aimodelc` layout,
with Neural Engine code unless `--preferred-compute gpu` (see `_SCRIPT`).
"""

from collections.abc import Sequence
import contextlib
import pathlib
import shlex
import textwrap
from unittest import mock

from litert.vendors.apple_coreai.tools import aimodel_device_compiler

# "fail" exits with 1, "timeout" sleeps for an hour in a child; the others exit
# with 0 after writing no bundle, a `<stem>.wrong.aimodelc`, a bundle without
# Neural Engine code, or that plus an MPSGraph / Neural Engine compiler error.
MODES = (
    "ok",
    "fail",
    "timeout",
    "no_output",
    "wrong_soc_name",
    "missing_llir",
    "mps_import_failure",
    "anec_compile_failure",
)
DEFAULT_VERSION = "3600.83.1"  # The verified version.

_END = "--end-of-invocation--"
_HOST_CHECK = "check_device_compilation_host"
_ORIG_HOST_CHECK = aimodel_device_compiler.check_device_compilation_host
_SCRIPT = textwrap.dedent(r"""
    #!/bin/sh
    for arg in "$@"; do printf '%s\n' "$arg"; done >> "$0.invocations"
    echo __END__ >> "$0.invocations"
    if [ "$1" = --version ]; then echo "coreai-build "__VERSION__; exit 0; fi
    input=$2
    shift 2
    while [ $# -gt 0 ]; do
      case "$1" in
        --architecture) arch=$2 ;;
        --output) output=$2 ;;
        --preferred-compute) compute=$2 ;;
      esac
      shift 2
    done
    case __MODE__ in
      fail) echo "error: fake failure" >&2; exit 1 ;;
      timeout) sleep 3600 & wait; exit 1 ;;
      no_output) exit 0 ;;
      wrong_soc_name) name=wrong ;;
      *) name=$arch ;;
    esac
    bundle="$output/$(basename "$input" .aimodel).$name.aimodelc"
    package="$bundle/main-$arch-delegates/MPSGraph/mpsExecutable.mpsgraphpackage"
    mkdir -p "$package" || exit 1
    echo "fake $arch" > "$bundle/main-$arch.mlirb"
    cat "$input/main.mlirb" > "$package/resources.bin"
    case __MODE__:$compute in
      mps_import_failure:*) echo "Failed to import MPS module" >&2 ;;
      anec_compile_failure:*) echo "ANECCompileOffline() failed: 1" >&2 ;;
      missing_llir:* | *:gpu) ;;
      *) mkdir "$package/binary_0.llir.bundle" &&
         echo ane > "$package/binary_0.llir.bundle/model.bc" ;;
    esac
    """).lstrip("\n")


def write_fake_coreai_build(
    directory: pathlib.Path, *, mode: str = "ok", version: str = DEFAULT_VERSION
) -> pathlib.Path:
  """Writes the fake `coreai-build` in `mode` to `directory`; returns its path.

  Args:
    directory: An existing directory.
    mode: One of `MODES`.
    version: What `--version` reports.

  Returns:
    The path of the script.
  """
  if mode not in MODES:
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
  script = pathlib.Path(directory) / "coreai-build"
  text = _SCRIPT.replace("__MODE__", mode).replace("__END__", _END)
  script.write_text(text.replace("__VERSION__", shlex.quote(version)))
  script.chmod(0o755)
  return script


def use_fake_coreai_build(
    script: pathlib.Path,
) -> contextlib.AbstractContextManager[mock.MagicMock]:
  """Returns a context making `check_device_compilation_host` return `script`."""
  return mock.patch.object(
      aimodel_device_compiler,
      _HOST_CHECK,
      autospec=_ORIG_HOST_CHECK,
      return_value=str(script),
  )


def use_non_macos_host() -> contextlib.AbstractContextManager[mock.MagicMock]:
  """Returns a context making `check_device_compilation_host` fail."""
  error = aimodel_device_compiler.DeviceCompilationError(
      "coreai-build needs macOS (fake non-macOS host)."
  )
  return mock.patch.object(
      aimodel_device_compiler,
      _HOST_CHECK,
      autospec=_ORIG_HOST_CHECK,
      side_effect=error,
  )


def compile_invocations(script: pathlib.Path) -> Sequence[Sequence[str]]:
  """Returns the arguments of each `compile` run of `script`, in order."""
  log = pathlib.Path(f"{script}.invocations")
  if not log.exists():
    return []
  runs = [run.splitlines() for run in log.read_text().split(f"{_END}\n")[:-1]]
  return [arguments for arguments in runs if arguments[:1] == ["compile"]]
