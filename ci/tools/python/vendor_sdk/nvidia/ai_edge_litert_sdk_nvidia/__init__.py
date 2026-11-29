# Copyright 2026 The LiteRT Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""NVIDIA TensorRT-RTX SDK for AI Edge LiteRT.

Holds LiteRT's compiler plugin and dispatch library for NVIDIA TensorRT-RTX,
which setup.py fetches at install time. The CUDA runtime and TensorRT-RTX
libraries that they load come from NVIDIA's PyPI packages, which this package
requires.
"""

from importlib import metadata
import pathlib
import re

__version__ = "{{ PACKAGE_VERSION }}"

# The directory of both libraries. LiteRT-LM looks for the compiler plugin in
# the directory of the dispatch library.
_VENDOR_SUBDIR = "vendors/nvidia"

# NVIDIA's PyPI packages with the CUDA runtime and TensorRT-RTX libraries, for
# CUDA 12 and for CUDA 13, and the file names of those libraries on Linux and
# on Windows.
_RUNTIME_PACKAGES = (
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-runtime",
    "tensorrt-rtx-cu12-libs",
    "tensorrt-rtx-cu13-libs",
)
_RUNTIME_LIB_NAME = re.compile(
    r"libcudart\.so\.\d+|cudart64_\d+\.dll"
    r"|libtensorrt_rtx\.so\.\d+|tensorrt_rtx_\d+_\d+\.dll"
)


def _vendor_lib_dir() -> pathlib.Path | None:
  lib_dir = pathlib.Path(__file__).parent.resolve() / _VENDOR_SUBDIR
  return lib_dir if lib_dir.is_dir() else None


def get_dispatch_lib_dir() -> pathlib.Path | None:
  """Returns the directory of LiteRT's NVIDIA dispatch library, or None."""
  return _vendor_lib_dir()


def get_compiler_plugin_lib_dir() -> pathlib.Path | None:
  """Returns the directory of LiteRT's NVIDIA compiler plugin, or None."""
  return _vendor_lib_dir()


def get_runtime_lib_dirs() -> list[pathlib.Path]:
  """Returns the directories of the CUDA runtime and TensorRT-RTX libraries.

  LiteRT's NVIDIA libraries load these libraries by name, so a program that
  uses them needs these directories on PATH (Windows) or LD_LIBRARY_PATH
  (Linux).

  Returns:
    The directories inside NVIDIA's PyPI packages that are installed.
  """
  lib_dirs = []
  for package in _RUNTIME_PACKAGES:
    try:
      files = metadata.files(package) or ()
    except metadata.PackageNotFoundError:
      continue
    for file in files:
      if not _RUNTIME_LIB_NAME.fullmatch(file.name):
        continue
      lib_dir = pathlib.Path(file.locate()).parent
      if lib_dir not in lib_dirs:
        lib_dirs.append(lib_dir)
  return lib_dirs
