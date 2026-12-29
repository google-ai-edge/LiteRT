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


# Build configuration: "opt" (default) or "dbg" for debug builds.
LITERT_BUILD_MODE=${LITERT_BUILD_MODE:-opt}
if [[ "${LITERT_BUILD_MODE}" == "dbg" ]]; then
  OPTIMIZATION_COPT=""
elif [[ "${LITERT_BUILD_MODE}" == "opt" ]]; then
  OPTIMIZATION_COPT="--copt=-O3"
  export CFLAGS="${CFLAGS:-} -O3"
  export CXXFLAGS="${CXXFLAGS:-} -O3"
else
  echo "Unsupported LITERT_BUILD_MODE: ${LITERT_BUILD_MODE} (expected: opt or dbg)"
  exit 1
fi
BAZEL_BUILD_MODE_FLAGS=(--config="${LITERT_BUILD_MODE}")

ARCH="$(uname -m)"
OS_NAME="$(uname -s)"
TENSORFLOW_TARGET=${TENSORFLOW_TARGET:-$1}
if [ "${TENSORFLOW_TARGET}" = "rpi" ]; then
  export TENSORFLOW_TARGET="armhf"
fi

# Build python interpreter_wrapper.
case "${TENSORFLOW_TARGET}" in
  armhf)
    BAZEL_FLAGS="--config=elinux_armhf
      --copt=-march=armv7-a --copt=-mfpu=neon-vfpv4
      ${OPTIMIZATION_COPT} --copt=-fno-tree-pre --copt=-fpermissive
      --define tensorflow_mkldnn_contraction_kernel=0
      --define=raspberry_pi_with_neon=true
      --repo_env=USE_PYWRAP_RULES=True"
    ;;
  rpi0)
    BAZEL_FLAGS="--config=elinux_armhf
      --copt=-march=armv6 -mfpu=vfp -mfloat-abi=hard
      ${OPTIMIZATION_COPT} --copt=-fno-tree-pre --copt=-fpermissivec
      --define tensorflow_mkldnn_contraction_kernel=0
      --define=raspberry_pi_with_neon=true
      --repo_env=USE_PYWRAP_RULES=True"
    ;;
  aarch64)
    BAZEL_FLAGS="--define tensorflow_mkldnn_contraction_kernel=0
      ${OPTIMIZATION_COPT}
      --repo_env=USE_PYWRAP_RULES=True"
    if [[ "${ARCH}" == "x86_64" ]]; then
      # Cross-compile the linux_aarch64 wheel from an x86_64 host.
      BAZEL_FLAGS="${BAZEL_FLAGS} --config=cross_compile_linux_arm64"
    fi
    ;;
  native)
    BAZEL_FLAGS="${OPTIMIZATION_COPT}
      --copt=-march=native
      --repo_env=USE_PYWRAP_RULES=True"
    ;;
  *)
    BAZEL_FLAGS="${OPTIMIZATION_COPT}
      --repo_env=USE_PYWRAP_RULES=True"
    ;;
esac

if [[ -n "${HERMETIC_PYTHON_VERSION}" ]]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} --action_env=HERMETIC_PYTHON_VERSION=${HERMETIC_PYTHON_VERSION}"
fi

if [[ "${OS_NAME}" == "Darwin" ]]; then
  # Ensure LiteRT runtime dylib is built and linked for macOS wheels.
  BAZEL_FLAGS="${BAZEL_FLAGS} --config=macos_wheel"
fi

if [[ -n "${BAZEL_CONFIG_FLAGS}" ]]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} ${BAZEL_CONFIG_FLAGS}"
fi

if [ ! -z "${NIGHTLY_RELEASE_DATE}" ]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} --//ci/tools/python/wheel:nightly_iso_date=${NIGHTLY_RELEASE_DATE}"
fi


# Set linkopt for arm64 architecture, and remote_cache for x86_64.
case "${ARCH}" in
  x86_64)
    ;;
  arm64)
    BAZEL_FLAGS="${BAZEL_FLAGS} --linkopt="-ld_classic""
    ;;
  aarch64)
    ;;
  *)
    echo "Unsupported architecture: ${ARCH}"
    exit 1
    ;;
esac

# Only Linux x86_64 hosts have the hermetic toolchain that .bazelrc sets up for
# C++20. Other Linux hosts build with their local toolchain and stay on C++17.
if [[ "${OS_NAME}" == "Linux" && "${ARCH}" != "x86_64" ]]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} --cxxopt=-std=gnu++17 --host_cxxopt=-std=c++17"
fi

if [[ "${LITERT_PACKAGE_MODE:-wheel}" == "prebuilts" ]]; then
  if [[ "${ARCH}" != "x86_64" || -n "${TENSORFLOW_TARGET}" ]]; then
    echo "LITERT_PACKAGE_MODE=prebuilts requires a linux x86_64 host with TENSORFLOW_TARGET unset."
    exit 1
  fi
  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} \
    //litert/vendors/qualcomm/compiler:qnn_compiler_plugin_so \
    //litert/vendors/mediatek/compiler:compiler_plugin_so \
    //litert/vendors/google_tensor/compiler:google_tensor_compiler_plugin_so

  PREBUILTS_X86_DIR="dist/prebuilts/linux_x86_64"
  rm -fr ./dist
  mkdir -p "${PREBUILTS_X86_DIR}"
  install -m 0755 \
    bazel-bin/litert/vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so \
    bazel-bin/litert/vendors/mediatek/compiler/libLiteRtCompilerPlugin_MediaTek.so \
    bazel-bin/litert/vendors/google_tensor/compiler/libLiteRtCompilerPlugin_google_tensor.so \
    "${PREBUILTS_X86_DIR}/"

  # The OpenVINO runtime is built against libstdc++, so its plugins only load
  # when they are built against libstdc++ as well.
  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} --config=linux_libstdcxx \
    //litert/vendors/intel_openvino/compiler:intel_openvino_compiler_plugin_so \
    //litert/vendors/intel_openvino/dispatch:dispatch_api_so
  install -m 0755 \
    bazel-bin/litert/vendors/intel_openvino/compiler/libLiteRtCompilerPlugin_IntelOpenvino.so \
    bazel-bin/litert/vendors/intel_openvino/dispatch/libLiteRtDispatch_IntelOpenvino.so \
    "${PREBUILTS_X86_DIR}/"
  # $ORIGIN covers standalone zip extraction where OpenVINO libs sit alongside
  # the plugin; $ORIGIN/../../../../openvino/libs (see _INTEL_OV_WHEEL_RPATH in
  # wheel_builder.py) covers installation inside ai_edge_litert_sdk_intel at
  # <site-packages>/ai_edge_litert_sdk_intel/vendors/intel_openvino/{compiler,dispatch}/.
  patchelf --set-rpath '$ORIGIN:$ORIGIN/../../../../openvino/libs' "${PREBUILTS_X86_DIR}"/*IntelOpenvino.so

  # The NVIDIA TensorRT-RTX libraries. Bazel downloads the CUDA toolkit and the
  # TensorRT-RTX SDK that they build against (see third_party/nvidia_sdk).
  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} \
    //litert/vendors/nvidia/compiler:compiler_plugin_so \
    //litert/vendors/nvidia/dispatch:dispatch_api_so
  install -m 0755 \
    bazel-bin/litert/vendors/nvidia/compiler/libLiteRtCompilerPlugin_Nvidia.so \
    bazel-bin/litert/vendors/nvidia/dispatch/libLiteRtDispatch_Nvidia.so \
    "${PREBUILTS_X86_DIR}/"
  "${CI_BUILD_PYTHON:-python3}" - "${PREBUILTS_X86_DIR}" <<'EOF'
import pathlib
import re
import subprocess
import sys

lib_dir = pathlib.Path(sys.argv[1])
max_glibc = (2, 31)
expected = {
    "libLiteRtCompilerPlugin_Nvidia.so": "LiteRtCompilerPluginQueryInterface",
    "libLiteRtDispatch_Nvidia.so": "LiteRtDispatchQueryInterface",
}
required_needed = ("libtensorrt_rtx.so.1", "libcudart.so.12")

for filename, entrypoint in expected.items():
  path = lib_dir / filename
  assert path.is_file() and path.stat().st_size > 0, f"Missing or empty {path}"

  hdr = subprocess.check_output(["readelf", "-h", str(path)], text=True)
  assert "X86-64" in hdr, f"{filename} is not an x86-64 ELF binary"

  dyn = subprocess.check_output(["readelf", "-d", str(path)], text=True)
  needed = set(re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dyn))
  for dep in required_needed:
    assert dep in needed, f"{filename} missing DT_NEEDED {dep}; got {sorted(needed)}"

  vers = subprocess.check_output(["readelf", "-V", str(path)], text=True)
  glibc_vers = [
      tuple(int(x) for x in m.split("."))
      for m in set(re.findall(r"GLIBC_(\d+(?:\.\d+)*)", vers))
  ]
  assert glibc_vers, f"{filename} has no GLIBC version entries"
  highest = max(glibc_vers)
  assert highest <= max_glibc, (
      f"{filename} requires GLIBC_{'.'.join(map(str, highest))} > "
      f"GLIBC_{'.'.join(map(str, max_glibc))}"
  )

  syms = subprocess.check_output(
      ["nm", "-D", "--defined-only", str(path)], text=True
  )
  exported = {
      line.split()[-1].split("@")[0]
      for line in syms.splitlines()
      if len(line.split()) >= 3
  }
  assert entrypoint in exported, f"{filename} does not export {entrypoint}"
  print(
      f"Verified {filename}: x86-64 ELF, max GLIBC_"
      f"{'.'.join(map(str, highest))}, exports {entrypoint}, "
      f"DT_NEEDED includes {', '.join(required_needed)}"
  )
EOF

  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    ${BAZEL_FLAGS} --config=cross_compile_linux_arm64 \
    ${CUSTOM_BAZEL_FLAGS} \
    //litert/vendors/qualcomm/compiler:qnn_compiler_plugin_so \
    //litert/vendors/qualcomm/dispatch:dispatch_api_so

  PREBUILTS_ARM64_DIR="dist/prebuilts/linux_arm64"
  mkdir -p "${PREBUILTS_ARM64_DIR}"
  install -m 0755 \
    bazel-bin/litert/vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so \
    bazel-bin/litert/vendors/qualcomm/dispatch/libLiteRtDispatch_Qualcomm.so \
    "${PREBUILTS_ARM64_DIR}/"

  # Cross-compile the Windows x86_64 Intel OpenVINO DLLs against the MSVC
  # OpenVINO SDK using @llvm18_linux_x86_64 clang-cl + xwin. Omit Linux/GCC
  # flags (${BAZEL_FLAGS} has -O3) because clang-cl uses MSVC flags
  # (-c opt -> /O2 /DNDEBUG, --cxxopt=/std:c++20).
  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    --config=cross_compile_windows_x86_64 \
    ${BAZEL_CONFIG_FLAGS} ${CUSTOM_BAZEL_FLAGS} \
    //litert/vendors/intel_openvino/compiler:LiteRtCompilerPlugin_IntelOpenvino \
    //litert/vendors/intel_openvino/dispatch:LiteRtDispatch_IntelOpenvino

  PREBUILTS_WIN_X86_DIR="dist/prebuilts/windows_x86_64"
  mkdir -p "${PREBUILTS_WIN_X86_DIR}"
  install -m 0755 \
    bazel-bin/litert/vendors/intel_openvino/compiler/LiteRtCompilerPlugin_IntelOpenvino.dll \
    bazel-bin/litert/vendors/intel_openvino/dispatch/LiteRtDispatch_IntelOpenvino.dll \
    "${PREBUILTS_WIN_X86_DIR}/"
  exit 0
fi

bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
  ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} //ci/tools/python/wheel:litert_wheel

# Move the wheel file to the root directory since it is not accessible from the
# bazel output directory to anyone other than the root user.
rm -fr ./dist
mkdir -p dist/
mv bazel-bin/ci/tools/python/wheel/dist/*.whl dist/

echo "Output can be found here:"
find "./dist/"

if [ "${TEST_MANYLINUX_COMPLIANCE}" = "true" ]; then
  if [[ "${TENSORFLOW_TARGET}" == "aarch64" && "${ARCH}" == "x86_64" ]]; then
    # The bazel test would be built for the cross-compiled target platform and
    # cannot run on the host; check the wheel with auditwheel directly.
    echo "Testing manylinux compliance of the cross-compiled wheel..."
    ${CI_BUILD_PYTHON:-python3} -m pip install -q auditwheel
    ${CI_BUILD_PYTHON:-python3} -m auditwheel show dist/*.whl | tee /tmp/auditwheel.txt
    grep -q "manylinux_2_27_aarch64" /tmp/auditwheel.txt
  else
    echo "Testing manylinux compliance..."
    bazel ${BAZEL_STARTUP_OPTIONS} test -c opt \
      ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} //ci/tools/python/wheel:manylinux_compliance_test
  fi
fi

# Vendor SDKs

## Pin the LiteRT prebuilt archive (immutable URL + SHA-256 of every vendor
## library) into the SDK sdists; setup.py then only installs verified files.
## LITERT_PREBUILTS_PIN:
##   required: wait up to LITERT_PREBUILTS_PIN_WAIT_SECONDS (default 3600) for
##     the archive (nightly/archive/litert_prebuilts_<date>.zip or
##     <version>/litert_prebuilts.zip). If it never appears, skip the SDK
##     sdists (the wheels are still built). Set by the publishing jobs.
##   auto (default): try once; if unavailable, build unpinned sdists, which
##     need LITERT_PREBUILTS_URL at install time and must not be published.
PREBUILTS_PIN_FILE="$(mktemp)"
trap 'rm -f "${PREBUILTS_PIN_FILE}"' EXIT
BUILD_SDK_SDISTS=true
SDK_PIN_FLAGS=()
PIN_ARGS=(pin --version_bzl litert/version.bzl --out "${PREBUILTS_PIN_FILE}")
if [[ -n "${NIGHTLY_RELEASE_DATE}" ]]; then
  PIN_ARGS+=(--nightly_date "${NIGHTLY_RELEASE_DATE}")
fi
if [[ "${LITERT_PREBUILTS_PIN:-auto}" == "required" ]]; then
  PIN_ARGS+=(--wait_seconds "${LITERT_PREBUILTS_PIN_WAIT_SECONDS:-3600}")
fi
if "${CI_BUILD_PYTHON:-python3}" ci/tools/python/vendor_sdk/sdist_wrapper.py "${PIN_ARGS[@]}"; then
  SDK_PIN_FLAGS=("--//ci/tools/python/vendor_sdk:litert_prebuilts_pin=$(cat "${PREBUILTS_PIN_FILE}")")
elif [[ "${LITERT_PREBUILTS_PIN:-auto}" == "required" ]]; then
  echo "ERROR: LiteRT prebuilt archive unavailable; skipping SDK sdists."
  BUILD_SDK_SDISTS=false
else
  echo "WARNING: Building unpinned SDK sdists (not publishable)."
fi

if [[ "${BUILD_SDK_SDISTS}" == "true" ]]; then
## Qualcomm SDK
bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
  ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} "${SDK_PIN_FLAGS[@]}" \
    //ci/tools/python/vendor_sdk/qualcomm:ai_edge_litert_sdk_qualcomm_sdist

mv bazel-bin/ci/tools/python/vendor_sdk/qualcomm/ai_edge_litert_sdk_qualcomm*.tar.gz dist/

## Mediatek SDK
bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
  ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} "${SDK_PIN_FLAGS[@]}" \
    //ci/tools/python/vendor_sdk/mediatek:ai_edge_litert_sdk_mediatek_sdist

mv bazel-bin/ci/tools/python/vendor_sdk/mediatek/ai_edge_litert_sdk_mediatek*.tar.gz dist/

## Google Tensor SDK
if [[ -d "ci/tools/python/vendor_sdk/google_tensor" ]]; then
  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} "${SDK_PIN_FLAGS[@]}" \
    //ci/tools/python/vendor_sdk/google_tensor:ai_edge_litert_sdk_google_tensor_sdist

  mv bazel-bin/ci/tools/python/vendor_sdk/google_tensor/ai_edge_litert_sdk_google_tensor*.tar.gz dist/
fi

## Samsung SDK: intentionally not built. LiteRT does not publish
## ai-edge-litert-sdk-samsung (or its nightly) to PyPI.

## Intel SDK
bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
  ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} "${SDK_PIN_FLAGS[@]}" \
    //ci/tools/python/vendor_sdk/intel:ai_edge_litert_sdk_intel_sdist

mv bazel-bin/ci/tools/python/vendor_sdk/intel/ai_edge_litert_sdk_intel*.tar.gz dist/

## NVIDIA SDK. A pinned sdist needs LiteRT's NVIDIA libraries for every host it
## supports, so it is skipped while the pinned archive lacks one of them.
BUILD_NVIDIA_SDK_SDIST=true
if [[ -s "${PREBUILTS_PIN_FILE}" ]]; then
  for entry in {linux_x86_64,windows_x86_64,windows_arm64}/libLiteRt{CompilerPlugin,Dispatch}_Nvidia.so; do
    grep -q "\"${entry}\"" "${PREBUILTS_PIN_FILE}" || BUILD_NVIDIA_SDK_SDIST=false
  done
fi
if [[ "${BUILD_NVIDIA_SDK_SDIST}" == "true" ]]; then
  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} "${SDK_PIN_FLAGS[@]}" \
      //ci/tools/python/vendor_sdk/nvidia:ai_edge_litert_sdk_nvidia_sdist

  mv bazel-bin/ci/tools/python/vendor_sdk/nvidia/ai_edge_litert_sdk_nvidia*.tar.gz dist/
else
  echo "Skipping the NVIDIA SDK sdist: the pinned archive lacks LiteRT's NVIDIA libraries."
fi

## Apple Core AI SDK. Like the NVIDIA SDK sdist, it is skipped while the pinned
## archive lacks its library.
BUILD_APPLE_COREAI_SDK_SDIST=true
if [[ -s "${PREBUILTS_PIN_FILE}" ]] && \
    ! grep -q '"macos_arm64/libLiteRtDispatch_AppleCoreAI.dylib"' "${PREBUILTS_PIN_FILE}"; then
  BUILD_APPLE_COREAI_SDK_SDIST=false
fi
if [[ "${BUILD_APPLE_COREAI_SDK_SDIST}" == "true" ]]; then
  bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
    ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} "${SDK_PIN_FLAGS[@]}" \
      //ci/tools/python/vendor_sdk/apple_coreai:ai_edge_litert_sdk_apple_coreai_sdist

  mv bazel-bin/ci/tools/python/vendor_sdk/apple_coreai/ai_edge_litert_sdk_apple_coreai*.tar.gz dist/
else
  echo "Skipping the Apple Core AI SDK sdist: the pinned archive lacks LiteRT's Apple Core AI dispatch library."
fi

fi  # BUILD_SDK_SDISTS

echo "Output can be found here:"
find "./dist/"
