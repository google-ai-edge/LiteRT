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

"""Python wrapper for LiteRT environments."""

import dataclasses
import enum
import glob
from importlib import util as importlib_util
import os
import sys
from typing import Optional, Union

# pylint: disable=g-import-not-at-top,g-bad-import-order
if not os.path.splitext(__file__)[0].endswith(
    os.path.join("ai_edge_litert", "environment")
):
  from litert.python.litert_wrapper.environment_wrapper import (
      _pywrap_litert_environment_wrapper as _env,
  )
else:
  from ai_edge_litert import _pywrap_litert_environment_wrapper as _env
# pylint: enable=g-import-not-at-top,g-bad-import-order


_SDK_MODULES = (
    "ai_edge_litert_sdk_qualcomm",
    "ai_edge_litert_sdk_intel",
    "ai_edge_litert_sdk_mediatek",
    "ai_edge_litert_sdk_google_tensor",
    "ai_edge_litert_sdk_apple_coreai",
)


def _vendors_dir() -> str:
  """Returns `<ai_edge_litert>/vendors`, or "" when the package is missing."""
  try:
    # pylint: disable=g-import-not-at-top
    import ai_edge_litert  # pytype: disable=import-error
    # pylint: enable=g-import-not-at-top
  except ImportError:
    return ""
  path = os.path.join(
      os.path.dirname(os.path.abspath(ai_edge_litert.__file__)), "vendors"
  )
  return path if os.path.isdir(path) else ""


def _sdk_vendors_dirs() -> list[str]:
  """Returns `<sdk_pkg>/vendors` directories from installed vendor SDKs.

  Uses `sys.modules` or `importlib.util.find_spec` so that discovery does not
  import (execute) the SDK packages.
  """
  dirs = []
  for module_name in _SDK_MODULES:
    if module_name in sys.modules:
      origin = getattr(sys.modules[module_name], "__file__", None)
    else:
      try:
        spec = importlib_util.find_spec(module_name)
      except (ImportError, ValueError):
        continue
      origin = spec.origin if spec is not None else None
    if not isinstance(origin, (str, os.PathLike)):
      continue
    path = os.path.join(os.path.dirname(os.path.abspath(origin)), "vendors")
    if os.path.isdir(path):
      dirs.append(path)
  return dirs


def _all_vendors_dirs() -> list[str]:
  """Returns candidate `vendors/` roots (SDK packages first, then wheel)."""
  dirs = _sdk_vendors_dirs()
  wheel_vendors = _vendors_dir()
  if wheel_vendors and wheel_vendors not in dirs:
    dirs.append(wheel_vendors)
  return dirs


def _vendor_subdir_if_has_lib(
    vendor: str,
    subdir: str,
    win_glob: str,
    nix_glob: str,
    bases: Optional[list[str]] = None,
) -> str:
  """Returns `<vendors>/<vendor>/<subdir>/` iff it has a matching library."""
  if sys.platform == "win32":
    lib_globs = [win_glob]
  elif sys.platform == "darwin":
    # On macOS, shared libraries may also use the `.dylib` extension.
    lib_globs = [nix_glob, os.path.splitext(nix_glob)[0] + ".dylib"]
  else:
    lib_globs = [nix_glob]
  for base in _all_vendors_dirs() if bases is None else bases:
    path = os.path.join(base, vendor, subdir)
    if os.path.isdir(path) and any(
        glob.glob(os.path.join(path, lib_glob)) for lib_glob in lib_globs
    ):
      return path
  return ""


def _find_first_vendor_subdir_with_library(
    subdir: str, win_glob: str, nix_glob: str
) -> str:
  """Returns the first `<vendors>/<vendor>/<subdir>/` dir with a matching lib."""
  for base in _all_vendors_dirs():
    try:
      entries = sorted(os.listdir(base))
    except OSError:
      continue
    for entry in entries:
      path = _vendor_subdir_if_has_lib(
          entry, subdir, win_glob, nix_glob, bases=[base]
      )
      if path:
        return path
  return ""


def _autodiscover_dispatch_library_path() -> str:
  """Returns a vendor dispatch directory under an installed SDK or wheel."""
  return _find_first_vendor_subdir_with_library(
      "dispatch", "LiteRtDispatch*.dll", "libLiteRtDispatch_*.so"
  )


def _autodiscover_compiler_plugin_path(preferred_vendor: str = "") -> str:
  """Returns a vendor compiler-plugin directory under an installed SDK or wheel."""
  compiler_win = "LiteRtCompilerPlugin*.dll"
  compiler_nix = "libLiteRtCompilerPlugin_*.so"
  if preferred_vendor:
    path = _vendor_subdir_if_has_lib(
        preferred_vendor, "compiler", compiler_win, compiler_nix
    )
    if path:
      return path
  return _find_first_vendor_subdir_with_library(
      "compiler", compiler_win, compiler_nix
  )


class LogSeverity(enum.IntEnum):
  """Severity levels of the LiteRT logger, from most to least verbose."""

  DEBUG = -1
  VERBOSE = 0
  INFO = 1
  WARNING = 2
  ERROR = 3
  SILENT = 4


@dataclasses.dataclass(frozen=True)
class EnvironmentOptions:
  """Environment-level options for a shared LiteRT environment.

  Attributes:
    runtime_path: Path to the LiteRT runtime library directory. When None, the
      directory containing this module is used.
    compiler_plugin_path: Path to compiler plugin libraries, needed for JIT
      compilation of raw .tflite models. When empty, `Environment.create`
      auto-discovers a vendor compiler-plugin directory in the installed
      package.
    dispatch_library_path: Path to dispatch libraries. When empty,
      `Environment.create` auto-discovers a vendor dispatch directory in the
      installed package.
    compiler_cache_dir: Directory used to cache on-device compiled models across
      runs. When empty (the default, same as the C++ API), compiled models are
      not cached.
    min_logger_severity: Lowest severity that the LiteRT logger prints. For
      example, `LogSeverity.ERROR` hides INFO and WARNING messages. The setting
      applies to the whole process. When None, the logger keeps its current
      level.
  """

  runtime_path: Optional[str] = None
  compiler_plugin_path: str = ""
  dispatch_library_path: str = ""
  compiler_cache_dir: str = ""
  min_logger_severity: LogSeverity | None = None


class Environment:
  """Python wrapper for a shared LiteRT environment."""

  def __init__(
      self,
      capsule,
      options: EnvironmentOptions,
  ):
    self._capsule = capsule
    self._options = options

  def __enter__(self) -> "Environment":
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()

  def close(self):
    self._capsule = None

  @classmethod
  def create(
      cls,
      options: Optional[Union[EnvironmentOptions, str]] = None,
      *,
      runtime_path: Optional[str] = None,
      compiler_plugin_path: str = "",
      dispatch_library_path: str = "",
      compiler_cache_dir: str = "",
      min_logger_severity: LogSeverity | None = None,
  ) -> "Environment":
    """Creates a reusable LiteRT environment.

    Args:
      options: Optional grouped environment options. Use this to mirror the
        native C++ EnvironmentOptions API.
      runtime_path: Optional path to the LiteRT runtime library directory. This
        shortcut is mutually exclusive with options.
      compiler_plugin_path: Optional path to compiler plugin libraries. This
        shortcut is mutually exclusive with options. When omitted or empty,
        auto-discovers the first `vendors/<vendor>/compiler/` dir that contains
        a compiler-plugin shared library, searching installed
        `ai_edge_litert_sdk_*` packages first, then `ai_edge_litert`. The vendor
        of the selected dispatch library is preferred. Needed for JIT
        compilation of raw .tflite models.
      dispatch_library_path: Optional path to dispatch libraries. This shortcut
        is mutually exclusive with options. When omitted or empty,
        auto-discovers the first `vendors/<vendor>/dispatch/` dir that contains
        a dispatch shared library, searching installed `ai_edge_litert_sdk_*`
        packages first, then `ai_edge_litert`.
      compiler_cache_dir: Optional directory path used to cache on-device
        compiled models across runs. This shortcut is mutually exclusive with
        options. When empty (the default, same as the C++ API), compiled models
        are not cached. Caching is skipped when the compiler plugin produces
        in-memory JIT executables (e.g.
        `QualcommOptions(enable_just_in_time=True)`).
      min_logger_severity: Optional lowest severity that the LiteRT logger
        prints, e.g. `LogSeverity.ERROR`. This shortcut is mutually exclusive
        with options. The setting applies to the whole process.

    Returns:
      A new Environment instance.
    """
    provided_runtime_path = runtime_path
    if isinstance(options, str):
      if provided_runtime_path is not None:
        raise ValueError("runtime_path was provided twice.")
      provided_runtime_path = options
      options = None
    if options is not None and (
        provided_runtime_path is not None
        or compiler_plugin_path
        or dispatch_library_path
        or compiler_cache_dir
        or min_logger_severity is not None
    ):
      raise ValueError("Pass either options or environment path shortcuts.")
    if options is None:
      options = EnvironmentOptions(
          runtime_path=provided_runtime_path,
          compiler_plugin_path=compiler_plugin_path,
          dispatch_library_path=dispatch_library_path,
          compiler_cache_dir=compiler_cache_dir,
          min_logger_severity=min_logger_severity,
      )

    # Auto-discover a vendor dispatch directory when the caller did not set
    # one, so NPU accelerator registration succeeds out of the box.
    if not options.dispatch_library_path:
      discovered = _autodiscover_dispatch_library_path()
      if discovered:
        options = dataclasses.replace(options, dispatch_library_path=discovered)

    # Auto-discover the compiler-plugin directory too, so JIT compilation
    # for raw .tflite models works out of the box. Without this, dispatch
    # loads and silently returns a non-partitioned model that the TFLite
    # fallback interpreter runs on CPU while the benchmark still reports
    # "Fully accelerated: True". Pair the compiler plugin with whichever
    # vendor's dispatch library was selected, so mixed wheels (e.g.
    # google_tensor + intel_openvino) do not cross-wire an Intel compile
    # into a google_tensor dispatch path.
    if not options.compiler_plugin_path:
      preferred_vendor = ""
      if options.dispatch_library_path:
        # dispatch path looks like <vendors>/<vendor>/dispatch/ — extract
        # <vendor>.
        parent = os.path.dirname(options.dispatch_library_path.rstrip(os.sep))
        preferred_vendor = os.path.basename(parent)
      discovered = _autodiscover_compiler_plugin_path(preferred_vendor)
      if discovered:
        options = dataclasses.replace(options, compiler_plugin_path=discovered)

    # Determine the final runtime path to be used.
    final_runtime_path = (
        provided_runtime_path
        or options.runtime_path
        or os.path.dirname(os.path.abspath(__file__))
    )

    capsule = _env.CreateEnvironment(
        runtime_path=final_runtime_path,
        compiler_plugin_path=options.compiler_plugin_path,
        dispatch_library_path=options.dispatch_library_path,
        compiler_cache_dir=options.compiler_cache_dir,
        min_logger_severity=(
            None
            if options.min_logger_severity is None
            else int(LogSeverity(options.min_logger_severity))
        ),
    )
    return cls(
        capsule, dataclasses.replace(options, runtime_path=final_runtime_path)
    )

  @property
  def options(self) -> EnvironmentOptions:
    """Returns the environment options used to create this environment."""
    return self._options

  @property
  def capsule(self):
    if self._capsule is None:
      raise ValueError("Environment is no longer valid")
    return self._capsule
