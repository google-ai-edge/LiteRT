#!/usr/bin/env bash
# Copyright 2026 The AI Edge LiteRT Authors.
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

ARCH="$(uname -m)"
OS_NAME="$(uname -s)"

BAZEL_FLAGS="--copt=-O2 --cxxopt=-std=gnu++17 --config=litert_compiler"

if [[ -n "${HERMETIC_PYTHON_VERSION}" ]]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} --repo_env=HERMETIC_PYTHON_VERSION=${HERMETIC_PYTHON_VERSION} --action_env=HERMETIC_PYTHON_VERSION=${HERMETIC_PYTHON_VERSION}"
fi

if [[ "${OS_NAME}" == "Darwin" ]]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} --config=macos_wheel --macos_minimum_os=12.0"
fi

if [[ -n "${BAZEL_CONFIG_FLAGS}" ]]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} ${BAZEL_CONFIG_FLAGS}"
fi

if [[ -n "${NIGHTLY_RELEASE_DATE}" ]]; then
  BAZEL_FLAGS="${BAZEL_FLAGS} --//ci/tools/python/wheel:nightly_iso_date=${NIGHTLY_RELEASE_DATE}"
fi

case "${ARCH}" in
  x86_64|aarch64|arm64)
    ;;
  *)
    echo "Unsupported architecture: ${ARCH}"
    exit 1
    ;;
esac

bazel ${BAZEL_STARTUP_OPTIONS} build -c opt \
  ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} //ci/tools/python/wheel:litert_compiler_wheel

rm -fr ./dist
mkdir -p dist/
cp bazel-bin/ci/tools/python/wheel/dist/litert_compiler*.whl dist/

echo "Output can be found here:"
find "./dist/"

if [[ "${TEST_MANYLINUX_COMPLIANCE}" = "true" ]]; then
  echo "Testing manylinux compliance..."
  bazel ${BAZEL_STARTUP_OPTIONS} test -c opt \
    ${BAZEL_FLAGS} ${CUSTOM_BAZEL_FLAGS} //ci/tools/python/wheel:manylinux_compliance_test_compiler
fi
