#!/usr/bin/env bash
# Copyright 2024 The AI Edge LiteRT Authors.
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
set -ex

# Test AI Edge LiteRT's pip package.
# Run this script under the root directory.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
INSTALL_APT_DEPS="${INSTALL_APT_DEPS:-true}"

echo "Testing on Python version ${PYTHON_VERSION}"


function create_venv {

  if [[ "${INSTALL_APT_DEPS}" == true ]]; then
    # Install libssl-dev to use pyenv.
    # https://github.com/pyenv/pyenv/wiki/Common-build-problems#0-first-check
    sudo apt-get update -y
    sudo apt install libssl-dev build-essential libbz2-dev libncurses5-dev \
      libncursesw5-dev libffi-dev libreadline-dev libsqlite3-dev liblzma-dev zlib1g-dev -y
  fi

  if ! command -v pyenv &> /dev/null; then
    PYENV_ROOT="$(pwd)/pyenv"
    if ! git clone https://github.com/pyenv/pyenv.git 2>/dev/null && [ -d "${PYENV_ROOT}" ] ; then
        echo "${PYENV_ROOT} exists"
    fi
    export PATH="$PYENV_ROOT/bin:$PATH"
    eval "$(pyenv init -)"
  fi

  pyenv install -s "${PYTHON_VERSION}"
  pyenv global "${PYTHON_VERSION}"

  PYTHON_BIN=$(pyenv which python)
  echo "PYTHON_BIN: ${PYTHON_BIN}"
  export PYTHON_BIN

  ${PYTHON_BIN} -m pip install virtualenv
  ${PYTHON_BIN} -m virtualenv ai_edge_litert_env
  source ai_edge_litert_env/bin/activate
}

function initialize_pip_wheel_environment {
  # Build and install pip package.
  if [[ "${PYTHON_BIN}" == "" ]]; then
    echo "python is not available."
    exit 1
  fi

  ${PYTHON_BIN} -m pip install --upgrade pip
  ${PYTHON_BIN} -m pip install build wheel

  echo "------ build pip and install -----"

  # Clean up distributions.
  rm -r -f ./dist

}

function configure_litert_environment {
  configs=(
    '/usr/bin/python3'
    '/usr/lib/python3/dist-packages'
    'N'
    'N'
    'Y'
    '/usr/lib/llvm-18/bin/clang'
    '-Wno-sign-compare -Wno-c++20-designator -Wno-gnu-inline-cpp-without-extern'
    'N'
  )
  printf '%s\n' "${configs[@]}" | ./configure
}

function install_sdk {
  # SKIP_SDK_DOWNLOAD skips the (large) vendor SDKs; the LiteRT compiler plugin
  # and dispatch libraries are still fetched. Locally built SDKs carry a version
  # that may not be on GCS yet, so default to the latest nightly archive.
  local prebuilts_url="${LITERT_PREBUILTS_URL:-https://storage.googleapis.com/litert/binaries/nightly/litert_prebuilts.zip}"

  local qc_dist_pkg="$(ls ./dist/ai_edge_litert_sdk_qualcomm*.tar.gz)"
  SKIP_SDK_DOWNLOAD="true" LITERT_PREBUILTS_URL="${prebuilts_url}" \
    ${PYTHON_BIN} -m pip install ${qc_dist_pkg?} --ignore-installed

  local mtk_dist_pkg="$(ls ./dist/ai_edge_litert_sdk_mediatek*.tar.gz)"
  SKIP_SDK_DOWNLOAD="true" LITERT_PREBUILTS_URL="${prebuilts_url}" \
    ${PYTHON_BIN} -m pip install ${mtk_dist_pkg?} --ignore-installed

  local gt_dist_pkg="$(ls ./dist/ai_edge_litert_sdk_google_tensor*.tar.gz)"
  SKIP_SDK_DOWNLOAD="true" LITERT_PREBUILTS_URL="${prebuilts_url}" \
    ${PYTHON_BIN} -m pip install ${gt_dist_pkg?} --ignore-installed

  local intel_dist_pkg="$(ls ./dist/ai_edge_litert_sdk_intel*.tar.gz)"
  LITERT_PREBUILTS_URL="${prebuilts_url}" \
    ${PYTHON_BIN} -m pip install --pre --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly ${intel_dist_pkg?} --ignore-installed

  local nvidia_dist_pkgs=(./dist/ai_edge_litert_sdk_nvidia*.tar.gz)
  if [[ -e "${nvidia_dist_pkgs[0]}" ]]; then
    LITERT_PREBUILTS_URL="${prebuilts_url}" \
      "${PYTHON_BIN}" -m pip install "${nvidia_dist_pkgs[0]}" --ignore-installed
  fi

  # The Apple Core AI SDK needs Python 3.11+. --no-deps skips downloading its
  # `coreai-core` requirement: these tests do not compile for Core AI.
  local apple_coreai_dist_pkgs=(./dist/ai_edge_litert_sdk_apple_coreai*.tar.gz)
  if [[ -e "${apple_coreai_dist_pkgs[0]}" ]] && \
      "${PYTHON_BIN}" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    LITERT_PREBUILTS_URL="${prebuilts_url}" \
      "${PYTHON_BIN}" -m pip install --no-deps "${apple_coreai_dist_pkgs[0]}" --ignore-installed
  fi

  echo
}

function install_wheel {
  local dist_pkg="$(ls ./dist/${pkg}*.whl)"
  ${PYTHON_BIN} -m pip install ${dist_pkg?} --ignore-installed

  echo
}

function uninstall_pip {
  # Uninstall pip package.
  echo "------ uninstall pip -----"

  local pip_pkg="ai-edge-litert"

  yes | ${PYTHON_BIN} -m pip uninstall ${pip_pkg}

  local qnn_pip_pkg="ai_edge_litert_sdk_qualcomm"

  yes | ${PYTHON_BIN} -m pip uninstall ${qnn_pip_pkg}

  local mtk_pip_pkg="ai_edge_litert_sdk_mediatek"

  yes | ${PYTHON_BIN} -m pip uninstall ${mtk_pip_pkg}

  local google_tensor_pip_pkg="ai_edge_litert_sdk_google_tensor"

  yes | ${PYTHON_BIN} -m pip uninstall ${google_tensor_pip_pkg}

  local intel_pip_pkg="ai_edge_litert_sdk_intel"

  yes | ${PYTHON_BIN} -m pip uninstall ${intel_pip_pkg}

  local nvidia_pip_pkg="ai_edge_litert_sdk_nvidia"
  if "${PYTHON_BIN}" -m pip show "${nvidia_pip_pkg}" &>/dev/null; then
    yes | "${PYTHON_BIN}" -m pip uninstall "${nvidia_pip_pkg}"
  fi

  local apple_coreai_pip_pkg="ai_edge_litert_sdk_apple_coreai"
  if "${PYTHON_BIN}" -m pip show "${apple_coreai_pip_pkg}" &>/dev/null; then
    yes | "${PYTHON_BIN}" -m pip uninstall "${apple_coreai_pip_pkg}"
  fi

  echo
}

function test_import {
  # Test whether import is successful.
  echo "------ Test import -----"
  ${PYTHON_BIN} -c "import ai_edge_litert"
  ${PYTHON_BIN} -c "import ai_edge_litert.environment"
  ${PYTHON_BIN} -c "import ai_edge_litert_sdk_qualcomm"
  ${PYTHON_BIN} -c "import ai_edge_litert_sdk_mediatek"
  ${PYTHON_BIN} -c "import ai_edge_litert_sdk_google_tensor"
  ${PYTHON_BIN} -c "import ai_edge_litert_sdk_intel"
  # The Apple CoreAI AOT backend (opt-in) imports without Apple's coreai-core,
  # which it loads only to compile; compiling without it says how to install it.
  ${PYTHON_BIN} -c "
from ai_edge_litert.aot.core import aot_types
from ai_edge_litert.aot.vendors.apple_coreai import apple_coreai_backend
from ai_edge_litert.vendors.apple_coreai.tools import aimodel_device_compiler
from ai_edge_litert.vendors.apple_coreai.tools import lcai_writer
print('Apple CoreAI backend ID:', apple_coreai_backend.AppleCoreAiBackend.id())
try:
  import coreai
except ImportError:
  model = aot_types.Model.create_from_bytes(b'')
  try:
    apple_coreai_backend.apple_coreai_python_plugin(model, model, 'APPLE_SILICON')
  except ModuleNotFoundError as e:
    assert 'npu-apple-coreai' in str(e), e
  else:
    raise AssertionError('Expected the coreai-core install hint')
"

  # Intel OpenVINO backend imports (no Intel OpenVINO support on macOS or
  # Linux aarch64).
  if [[ "$(uname -s)" != "Darwin" && "$(uname -m)" != "aarch64" ]]; then
    ${PYTHON_BIN} -c "from ai_edge_litert.aot.vendors.intel_openvino import intel_openvino_backend; print('Intel OpenVINO backend ID:', intel_openvino_backend.IntelOpenVinoBackend.id())"
    ${PYTHON_BIN} -c "
import os
from ai_edge_litert.aot.vendors.intel_openvino import intel_openvino_backend
d = intel_openvino_backend.get_dispatch_dir()
assert d and os.path.isdir(d), f'Dispatch dir not found: {d}'
print('Dispatch dir:', d)
"
  fi

  if "${PYTHON_BIN}" -m pip show ai_edge_litert_sdk_nvidia &>/dev/null; then
    "${PYTHON_BIN}" -c "import ai_edge_litert_sdk_nvidia"

    # On Linux x86_64, verify the fetched NVIDIA libraries, NVIDIA's PyPI
    # runtime packages, and that both libraries load cleanly with their LiteRT
    # entrypoints exported (no GPU required).
    if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]]; then
      "${PYTHON_BIN}" -c "
import ctypes
import ai_edge_litert_sdk_nvidia as nv
dispatch_dir = nv.get_dispatch_lib_dir()
compiler_dir = nv.get_compiler_plugin_lib_dir()
assert dispatch_dir and dispatch_dir.is_dir(), f'Missing dispatch dir: {dispatch_dir}'
assert compiler_dir and compiler_dir.is_dir(), f'Missing compiler dir: {compiler_dir}'
dispatch_lib = dispatch_dir / 'libLiteRtDispatch_Nvidia.so'
compiler_lib = compiler_dir / 'libLiteRtCompilerPlugin_Nvidia.so'
assert dispatch_lib.is_file(), f'Missing {dispatch_lib}'
assert compiler_lib.is_file(), f'Missing {compiler_lib}'
runtime_dirs = nv.get_runtime_lib_dirs()
runtime_files = {
    p.name: p for d in runtime_dirs for p in d.iterdir() if p.is_file()
}
for dep in ('libcudart.so.12', 'libtensorrt_rtx.so.1'):
  assert dep in runtime_files, f'Missing {dep} in runtime dirs {runtime_dirs}'
  ctypes.CDLL(str(runtime_files[dep]), mode=ctypes.RTLD_GLOBAL)
dispatch_cdll = ctypes.CDLL(str(dispatch_lib))
compiler_cdll = ctypes.CDLL(str(compiler_lib))
assert hasattr(dispatch_cdll, 'LiteRtDispatchQueryInterface'), 'Missing LiteRtDispatchQueryInterface'
assert hasattr(compiler_cdll, 'LiteRtCompilerPluginQueryInterface'), 'Missing LiteRtCompilerPluginQueryInterface'
print('NVIDIA SDK OK:', dispatch_lib, compiler_lib, runtime_dirs)
"
    fi
  fi

  if "${PYTHON_BIN}" -m pip show ai_edge_litert_sdk_apple_coreai &>/dev/null; then
    # On macOS arm64 the SDK holds the dispatch library (which needs macOS 27+
    # to load); elsewhere it holds none.
    "${PYTHON_BIN}" -c "
from importlib import metadata
import os
import platform
import sys
from ai_edge_litert import environment
import ai_edge_litert_sdk_apple_coreai as sdk
requires = metadata.requires('ai-edge-litert-sdk-apple-coreai') or []
assert any(r.startswith('coreai-core==') for r in requires), requires
d = sdk.get_dispatch_lib_dir()
if sys.platform == 'darwin' and platform.machine() == 'arm64':
  lib = d / 'libLiteRtDispatch_AppleCoreAI.dylib' if d else None
  assert lib and lib.is_file(), f'Missing dispatch library in {d}'
  found = environment._autodiscover_dispatch_library_path()  # pylint: disable=protected-access
  assert found and os.path.samefile(found, d), f'LiteRT finds {found!r}, not {d}'
else:
  assert d is None, f'Unexpected dispatch dir {d}'
print('Apple Core AI SDK OK:', d)
"
  fi

  # Vendor compiler plugins / dispatch libraries installed by the SDK sdists
  # (no longer in the ai-edge-litert wheel), and found by runtime discovery.
  if [[ "$(uname -s)" == "Linux" ]]; then
    ${PYTHON_BIN} -c "
import importlib, os, pathlib, platform
from ai_edge_litert import environment
from ai_edge_litert.aot.core import common
expected = {
    'x86_64': [
        ('qualcomm', 'compiler/libLiteRtCompilerPlugin_Qualcomm.so'),
        ('mediatek', 'compiler/libLiteRtCompilerPlugin_MediaTek.so'),
        ('google_tensor', 'compiler/libLiteRtCompilerPlugin_google_tensor.so'),
        ('intel', 'compiler/libLiteRtCompilerPlugin_IntelOpenvino.so'),
        ('intel', 'dispatch/libLiteRtDispatch_IntelOpenvino.so'),
    ],
    'aarch64': [
        ('qualcomm', 'compiler/libLiteRtCompilerPlugin_Qualcomm.so'),
        ('qualcomm', 'dispatch/libLiteRtDispatch_Qualcomm.so'),
    ],
}[platform.machine()]
vendor_dirs = {'intel': 'intel_openvino'}
for sdk, rel in expected:
  pkg = importlib.import_module('ai_edge_litert_sdk_' + sdk)
  lib = os.path.join(os.path.dirname(pkg.__file__), 'vendors',
                     vendor_dirs.get(sdk, sdk), rel)
  assert os.path.isfile(lib), f'Missing vendor library: {lib}'
  found = common.get_resource(
      pathlib.Path('vendors', vendor_dirs.get(sdk, sdk), rel))
  assert os.path.samefile(found, lib), f'get_resource found {found}, not {lib}'
  print('OK:', lib)
dispatch = environment._autodiscover_dispatch_library_path()
assert 'ai_edge_litert_sdk_' in dispatch, f'Bad dispatch dir: {dispatch!r}'
print('Autodiscovered dispatch dir:', dispatch)
"
  fi

  # apply_plugin_main must keep its execute bit in every Linux wheel.
  if [[ "$(uname -s)" == "Linux" ]]; then
    ${PYTHON_BIN} -c "
import os
import ai_edge_litert
tool = os.path.join(os.path.dirname(ai_edge_litert.__file__), 'tools/apply_plugin_main')
assert os.access(tool, os.X_OK), f'apply_plugin_main is not executable: {tool}'
"
  fi

  if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "aarch64" ]]; then
    ${PYTHON_BIN} -c "
from ai_edge_litert.aot.vendors.qualcomm import target
assert target.SocModel.QCS8275
"
  fi
  echo
}

function test_ai_edge_litert {
  echo "===== Test AI Edge Litert ====="

  create_venv
  configure_litert_environment
  initialize_pip_wheel_environment
  ./ci/build_pip_package_with_bazel.sh
  install_sdk
  install_wheel
  test_import
  uninstall_pip
  deactivate  # deactivate virtualenv
  echo
}

function test_ai_edge_litert_with_docker {
  echo "===== Test AI Edge Litert with Docker ====="
  export TEST_WHEEL=true
  ./ci/build_pip_package_with_docker.sh
  echo
}
