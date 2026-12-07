# Copyright 2025 The Tensorflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""This script is used to build a python wheel from a list of source files.

It takes a list of source files, a setup.py file, and a version string as input.
It then uses a python script, wheel_builder.py, to generate the wheel file. The
wheel builder binary is responsible for preparing the build environment and
calling the setuptools command to generate the wheel file.

args:
  --setup_py: Path to the setup.py file.
  --output: Output directory for the wheel.
  --version: Version of the wheel.
  --src: List of source files for the wheel.
  --platform: Platform name to be passed to build module.
  --license_file: Path to the LICENSE file to bundle in the wheel.

output:
  A python wheel file is created in the output directory. The name of the wheel
  file is based on various factors, including the version and platform.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
from typing import Optional


def parse_args() -> argparse.Namespace:
  """Arguments parser."""
  parser = argparse.ArgumentParser(
      description="Helper for building python wheel from pyproject.toml",
      fromfile_prefix_chars="@",
  )
  parser.add_argument(
      "--project_name",
      required=True,
      help="Name of the project",
  )
  parser.add_argument("--pyproject", help="location of pyproject.toml file")
  parser.add_argument("--setup_py", help="location of setup.py file")
  parser.add_argument("--output", help="output directory")
  parser.add_argument("--version", help="version of the wheel")
  parser.add_argument(
      "--src", help="single source file for the wheel", action="append"
  )
  parser.add_argument(
      "--py_src", help="single source file for the wheel", action="append"
  )
  parser.add_argument(
      "--structured_deps",
      help="single structured dep for the wheel",
      action="append",
  )
  parser.add_argument(
      "--package_data", help="single source data for the wheel", action="append"
  )
  parser.add_argument(
      "--platform",
      required=True,
      help="Platform name to be passed to build module",
  )
  parser.add_argument(
      "--license_file",
      help="Path to the LICENSE file to bundle in the wheel",
  )
  parser.add_argument(
      "--nightly_suffix",
      help=(
          "Suffix to be added to the name of the wheel for nightly builds. Does"
          " not affect the name of the module."
      ),
  )
  return parser.parse_args()


def _to_posix(path: str) -> str:
  """Converts an OS-specific path to a posix path.

  Args:
    path: An OS-specific path.

  Returns:
    A posix path with "/" separators.
  """
  return path.replace("\\", "/")


def _join_posix(root: str, posix_relpath: str) -> str:
  """Joins root with a posix relative path, returns an OS-specific path.

  Args:
    root: An OS-specific path to join with.
    posix_relpath: A relative path that uses posix style "/" separators.

  Returns:
    An OS-specific path by joining root and posix_relpath.
  """
  return os.path.join(root, *posix_relpath.split("/"))


def _get_python_subprocess_env():
  """Returns the current Python runtime and import path for child processes.

  Bazel's Python binaries resolve third-party deps like setuptools via the
  parent's sys.path. When we spawn a plain Python subprocess for wheel
  packaging, preserve that import path explicitly so the child can import the
  same dependencies.
  """
  env = os.environ.copy()
  pythonpath_entries = []

  for entry in sys.path:
    if entry and entry not in pythonpath_entries:
      pythonpath_entries.append(entry)

  existing_pythonpath = env.get("PYTHONPATH")
  if existing_pythonpath:
    for entry in existing_pythonpath.split(os.pathsep):
      if entry and entry not in pythonpath_entries:
        pythonpath_entries.append(entry)

  if pythonpath_entries:
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

  return sys.executable, env


def _strip_bazel_out_prefix(path_posix: str) -> str:
  bazel_out = "bazel-out/"
  idx = path_posix.find(bazel_out)
  if idx == -1:
    return path_posix
  bin_idx = path_posix.find("/bin/", idx + len(bazel_out))
  if bin_idx == -1:
    return path_posix
  return path_posix[bin_idx + len("/bin/") :]


def create_empty_init_files(dst_dir: str) -> None:
  """Create __init__.py files."""
  dir_list = [f for f in os.scandir(dst_dir) if f.is_dir()]
  for dir_name in dir_list:
    if not os.path.exists(os.path.join(dir_name, "__init__.py")):
      with open(os.path.join(dir_name, "__init__.py"), "w"):
        pass
    create_empty_init_files(dir_name.path)


_PLATFORM_INIT = """\
import os as _os
import sys as _sys

if _sys.platform == "win32" and hasattr(_os, "add_dll_directory"):
    # Collect DLL dirs and register them two ways:
    #   1) os.add_dll_directory  -> honored by LoadLibraryExA(LOAD_LIBRARY_*).
    #   2) prepend to PATH       -> honored by plain LoadLibraryA.
    # Both are needed because LiteRT's C++ shared-library loader falls back to
    # LoadLibraryA when LoadLibraryExA rejects the flag combination used with
    # absolute paths; that fallback only consults PATH, not add_dll_directory.
    _dll_dirs = []
    _pkg_dir = _os.path.dirname(_os.path.abspath(__file__))
    if _os.path.isdir(_pkg_dir):
        _dll_dirs.append(_pkg_dir)
    try:
        import openvino as _ov
        _ov_libs = _os.path.join(_os.path.dirname(_ov.__file__), "libs")
        if _os.path.isdir(_ov_libs):
            _dll_dirs.append(_ov_libs)
    except ImportError:
        pass
    # Register vendor SDK data dirs so in-process dispatch DLLs can resolve
    # vendor-shipped dependencies (e.g. openvino_intel_npu_compiler.dll, or
    # QnnHtp.dll's dependencies on Windows ARM64).
    # The SDK packages also register them when used; this loop covers the
    # case where the user imports ai_edge_litert before the SDK.
    for _sdk_mod in ("ai_edge_litert_sdk_intel", "ai_edge_litert_sdk_qualcomm"):
        try:
            _sdk = __import__(_sdk_mod)
        except ImportError:
            continue
        try:
            _sdk_dir = _sdk.path_to_sdk_libs()
        except (AttributeError, NotImplementedError):
            continue
        if _sdk_dir and _os.path.isdir(str(_sdk_dir)):
            _dll_dirs.append(str(_sdk_dir))
    _seen = set()
    for _d in _dll_dirs:
        if _d in _seen:
            continue
        _seen.add(_d)
        try:
            _os.add_dll_directory(_d)
        except OSError:
            pass
    if _dll_dirs:
        _cur_path = _os.environ.get("PATH", "")
        _path_parts = _cur_path.split(_os.pathsep) if _cur_path else []
        _path_lower = {p.lower() for p in _path_parts}
        _new_prefix = [d for d in _dll_dirs if d.lower() not in _path_lower]
        if _new_prefix:
            _os.environ["PATH"] = _os.pathsep.join(_new_prefix + _path_parts)
else:
    _pkg_dir = _os.path.dirname(_os.path.abspath(__file__))
    _litert_so = _os.path.join(_pkg_dir, "libLiteRt.so")
    if _os.path.isfile(_litert_so):
        import ctypes as _ctypes
        _ctypes.CDLL(_litert_so, mode=_os.RTLD_LAZY | _ctypes.RTLD_GLOBAL)
    # Import vendor SDKs so their __init__.py runs (which on Linux copies
    # bundled libraries like libopenvino_intel_npu_compiler.so into their
    # expected locations under openvino/libs/). Silent on ImportError since
    # the SDK packages are optional extras.
    for _sdk_mod in ("ai_edge_litert_sdk_intel",):
        try:
            __import__(_sdk_mod)
        except ImportError:
            pass
"""


# Python 3.10 reached upstream end-of-life on 2026-10-01 (PEP 619). Support for
# it is deprecated and will be removed in the next release. Emitted on import
# for both the ai-edge-litert and litert-converter wheels.
#
# FutureWarning rather than DeprecationWarning: per PEP 565, DeprecationWarning
# is hidden by default unless triggered directly from __main__ (or run with
# -Wd), so it would be silently dropped for nearly every end user importing the
# package. FutureWarning is the category intended for end-user-facing
# deprecations and is shown by default.
_PYTHON_DEPRECATION_INIT = """\
import sys as _sys

if _sys.version_info < (3, 11):
    import warnings as _warnings

    _warnings.warn(
        "{pip_name} support for Python 3.10 is deprecated and will be removed"
        " in the next release, following Python 3.10's upstream end-of-life"
        " (https://peps.python.org/pep-0619/). Please upgrade to Python 3.11"
        " or newer.",
        FutureWarning,
        stacklevel=2,
    )
"""


def create_init_files(
    dst_dir: str,
    meta_dict: Optional[dict[str, str]] = None,
    project_name: Optional[str] = None,
):
  """Creates `__init__.py` files under `dst_dir`, populating the top-level one.

  Empty `__init__.py` files are created (where missing) in every subdirectory
  of `dst_dir`, recursively. The top-level `__init__.py` is (re)written with,
  in order: the key/value pairs from `meta_dict` as module-level string
  constants, the platform initialization code (`_PLATFORM_INIT`), and, if
  `project_name` is given, the Python 3.10 deprecation warning
  (`_PYTHON_DEPRECATION_INIT`). If `meta_dict` is empty or `None`, the
  top-level `__init__.py` is left empty.

  Args:
    dst_dir: Root directory of the package in which to create the files.
    meta_dict: Optional mapping of metadata attribute names to string values
      (e.g. `__version__`) to write into the top-level `__init__.py`.
    project_name: Optional project name used to derive the pip package name
      shown in the deprecation warning (underscores are replaced with dashes).
  """
  create_empty_init_files(dst_dir)

  with open(os.path.join(dst_dir, "__init__.py"), "w") as f:
    if meta_dict:
      for key, value in meta_dict.items():
        f.write(f'{key} = "{value}"\n')
      f.write(_PLATFORM_INIT)
      if project_name:
        f.write(
            _PYTHON_DEPRECATION_INIT.format(
                pip_name=project_name.replace("_", "-")
            )
        )


def construct_meta_dict(args) -> dict[str, str]:
  return {
      "__version__": args.version,
  }


def _dedupe_macos_rpaths(file_path: str) -> None:
  """Remove duplicate LC_RPATH entries from a Mach-O file on macOS."""
  try:
    output = subprocess.check_output(["otool", "-l", file_path], text=True)
  except (subprocess.CalledProcessError, FileNotFoundError):
    return

  rpaths = []
  saw_cmd = False
  for line in output.splitlines():
    stripped = line.strip()
    if stripped == "cmd LC_RPATH":
      saw_cmd = True
      continue
    if saw_cmd and stripped.startswith("path "):
      # Example: "path @loader_path (offset 12)"
      path = stripped.split(" ", 1)[1].split(" (offset", 1)[0].strip()
      rpaths.append(path)
      saw_cmd = False

  seen = set()
  for path in rpaths:
    if path in seen:
      subprocess.run(
          ["install_name_tool", "-delete_rpath", path, file_path],
          check=False,
      )
    else:
      seen.add(path)


# This is a temporary workaround to dedupe LC_RPATH entries in macos binaries.
# Otherwise we get the following error
# ImportError: dlopen(...):
#   Library not loaded: @rpath/libpywrap_litert_common.dylib
# ...
# duplicate LC_RPATH '@loader_path'
def _postprocess_macos_binaries(package_dir: str) -> None:
  if sys.platform != "darwin":
    return
  for root, _, files in os.walk(package_dir):
    for name in files:
      if name.endswith((".dylib", ".so")):
        _dedupe_macos_rpaths(os.path.join(root, name))


# Add an RPATH hint to the Intel OpenVINO compiler plugin and dispatch library
# so they can locate their OpenVINO runtime deps (libopenvino.so.* and the
# device plugins libopenvino_intel_npu_plugin.so etc.) via the pip-installed
# `openvino` package at `<site-packages>/openvino/libs/`.
#
# Without this, the plugin's dlopen fails on machines that don't have a
# system-wide OpenVINO installation: the bundled plugin .so has no RPATH and
# ld.so falls back to LD_LIBRARY_PATH / /etc/ld.so.cache, which don't know
# about the venv's openvino/libs/.
#
# Scoped to intel_openvino only — other vendors ship their own SDK bundles
# (Qualcomm QNN, MediaTek Neuron, etc.) and should not inherit an Intel path.
_INTEL_OV_WHEEL_RPATH = "$ORIGIN/../../../../openvino/libs"


def _postprocess_linux_binaries(package_dir: str) -> None:
  """Postprocesses Linux binaries within the package directory.

  This function adds an RPATH to Intel OpenVINO related shared libraries
  to help them locate their dependencies within the pip-installed `openvino`
  package. It uses `patchelf` to modify the binaries.

  Args:
    package_dir: The root directory of the Python package being built.
  """
  if sys.platform != "linux":
    return
  # package_dir is already <tree>/ai_edge_litert (see prepare_build_tree:
  # src_dir = os.path.join(tree_path, project_name.replace("-", "_"))).
  intel_ov_dir = os.path.join(package_dir, "vendors", "intel_openvino")
  if not os.path.isdir(intel_ov_dir):
    return
  if not shutil.which("patchelf"):
    print(
        "warning: patchelf not found; skipping Intel OpenVINO RPATH injection."
        " libLiteRtCompilerPlugin_IntelOpenvino.so will fail to locate"
        " libopenvino.so at runtime unless LD_LIBRARY_PATH is set manually.",
        file=sys.stderr,
    )
    return
  for root, _, files in os.walk(intel_ov_dir):
    for name in files:
      if not name.endswith(".so"):
        continue
      path = os.path.join(root, name)
      try:
        subprocess.run(
            ["patchelf", "--set-rpath", _INTEL_OV_WHEEL_RPATH, path],
            check=True,
            capture_output=True,
            text=True,
        )
      except subprocess.CalledProcessError as e:
        print(
            f"warning: patchelf failed on {path}: {e.stderr}",
            file=sys.stderr,
        )


def prepare_build_tree(tree_path, args, project_name: str):
  """Prepares the build tree for the wheel build.

  Args:
    tree_path: Path to the build tree.
    args: Command line arguments.
    project_name: Name of the project.

  Raises:
    FileNotFoundError: If the license file does not exist.
  """
  src_dir = os.path.join(tree_path, project_name.replace("-", "_"))
  os.makedirs(src_dir)

  shutil.copyfile(args.setup_py, os.path.join(tree_path, "setup.py"))

  if args.license_file:
    if os.path.exists(args.license_file):
      shutil.copyfile(args.license_file, os.path.join(tree_path, "LICENSE"))
    else:
      raise FileNotFoundError(
          f"License file missing at {args.license_file}"
      )

  for src in args.src:
    shutil.copyfile(src, os.path.join(src_dir, os.path.basename(src)))

  for src in args.py_src or []:
    src_posix = _to_posix(src)
    if src_posix.startswith("litert/python/"):
      src_path = src_posix.removeprefix("litert/python/")
    elif src_posix.startswith("litert/vendors/"):
      # Vendor modules outside litert/python/ (e.g. the Apple CoreAI AOT
      # compiler's) go to <package>/vendors/.
      src_path = src_posix.removeprefix("litert/")
    elif src_posix.startswith("bazel-out/"):
      delimiter = None  # pylint: disable=unused-variable
      if "litert/python/" in src_posix:
        delimiter = "litert/python/"
      elif "ai_edge_litert/" in src_posix:
        delimiter = "ai_edge_litert/"
      elif "litert/vendors/" in src_posix:
        delimiter = "litert/"
      else:
        raise ValueError(f"Unsupported source file: {src}")
      _, src_path = src_posix.split(delimiter, 1)
    else:
      raise ValueError(f"Unsupported source file: {src}")
    dest = _join_posix(src_dir, src_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copyfile(src, dest)

  structured_deps_pairs = []
  relpath_set = set()
  if args.structured_deps:
    for dep in args.structured_deps:
      dep_posix = _to_posix(dep)
      relative_path = _strip_bazel_out_prefix(dep_posix)
      structured_deps_pairs.append((dep, relative_path))
      relpath_set.add(relative_path.split("/")[0])

  # Create directory structure for structured deps
  dir_set = set()
  for _, relative_path in structured_deps_pairs:
    dir_set.add(os.path.dirname(relative_path))
  for dir_name in dir_set:
    os.makedirs(_join_posix(tree_path, dir_name), exist_ok=True)

  # Copy structured deps
  for original_path, relative_path in structured_deps_pairs:
    shutil.copyfile(original_path, _join_posix(tree_path, relative_path))

  # create empty init files for structured deps
  for relative_path in relpath_set:
    create_init_files(_join_posix(tree_path, relative_path))

  meta_dict = construct_meta_dict(args)

  create_init_files(src_dir, meta_dict, project_name)

  # Copy package data files to the build tree, after filling the __init__.
  if args.package_data is not None:
    for src in args.package_data:
      src_posix = _to_posix(src)

      def get_dest(file_path_posix: str):
        delimiter = "litert/"
        index = file_path_posix.find(delimiter)
        if index != -1:
          return file_path_posix[index + len(delimiter) :]
        else:
          return file_path_posix

      dest_rel = get_dest(src_posix)
      dest = _join_posix(src_dir, dest_rel)
      os.makedirs(os.path.dirname(dest), exist_ok=True)
      shutil.copyfile(src, dest)
  _postprocess_macos_binaries(src_dir)
  _postprocess_linux_binaries(src_dir)


def build_pyproject_wheel(
    buildtree_path: str, platform_name: Optional[str] = None
):
  """Builds a python wheel from a pyproject.toml file.

  Args:
    buildtree_path: Path to the build tree.
    platform_name: Platform name to be passed to build module.
  """
  py_executable, env = _get_python_subprocess_env()

  command = [
      py_executable,
      "-m",
      "build",
      "-w",
      "-o",
      os.getcwd(),
  ]

  if platform_name:
    command.append(
        # This is due to setuptools not making it possible to pass the
        # platform name as a dynamic pyproject.toml property.
        f"--config-setting=--build-option=--plat-name={platform_name}"
    )

  subprocess.run(
      command,
      check=True,
      cwd=buildtree_path,
      env=env,
  )


def build_setup_py_wheel(
    project_name: str,
    buildtree_path: str,
    output_dir: str,
    version: str,
    platform_name: Optional[str] = None,
    nightly_suffix: Optional[str] = None,
):
  """Builds a python wheel from a setup.py file.

  Args:
    project_name: Name of the project.
    buildtree_path: Path to the build tree.
    output_dir: Output directory for the wheel.
    version: Version of the wheel.
    platform_name: Platform name to be passed to build module.
    nightly_suffix: Suffix to be added to the name of the wheel for nightly
      builds. Does not affect the name of the module.
  """
  py_executable, env = _get_python_subprocess_env()

  env["PROJECT_NAME"] = (
      project_name + nightly_suffix if nightly_suffix else project_name
  )
  env["PACKAGE_VERSION"] = version

  command = [
      py_executable,
      os.path.join(buildtree_path, "setup.py"),
      "bdist_wheel",
      f"--plat-name={platform_name}",
  ]

  subprocess.run(
      command,
      check=True,
      cwd=buildtree_path,
      env=env,
  )

  for filename in glob.glob(os.path.join(buildtree_path, "dist/*.whl")):
    shutil.copy(filename, output_dir)


if __name__ == "__main__":
  build_dir = os.path.join(os.getcwd(), "wheel_build")
  arg_data = parse_args()

  prepare_build_tree(build_dir, arg_data, arg_data.project_name)
  build_setup_py_wheel(
      arg_data.project_name,
      build_dir,
      arg_data.output,
      arg_data.version,
      arg_data.platform,
      arg_data.nightly_suffix if arg_data.nightly_suffix else None,
  )
