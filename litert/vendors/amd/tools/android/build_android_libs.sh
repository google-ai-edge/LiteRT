#!/bin/bash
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
#
# Cross-compiles the AMD backend for an Android device: the compiler plugin, the dispatch library,
# the stage 1-5 test apps and the LLM benchmark.
# usage: build_android_libs.sh [-n NDK_DIR] [-a x86_64|arm64-v8a] [-p API_LEVEL] [-o BUILD_DIR]
set -euo pipefail

NDK=${ANDROID_NDK:-}
ABI=x86_64
API=26
HERE=$(cd "$(dirname "$0")" && pwd)
AMD=$(cd "$HERE/../.." && pwd)
OUT=${TMPDIR:-/tmp}/amd_android_$ABI

while getopts "n:a:p:o:" opt; do
  case $opt in
    n) NDK=$OPTARG ;;
    a) ABI=$OPTARG; OUT=${TMPDIR:-/tmp}/amd_android_$ABI ;;
    p) API=$OPTARG ;;
    o) OUT=$OPTARG ;;
    *) sed -n 16,18p "$0"; exit 2 ;;
  esac
done
[ -f "$NDK/build/cmake/android.toolchain.cmake" ] || { echo "set -n or \$ANDROID_NDK to an NDK"; exit 2; }

cmake -S "$AMD" -B "$OUT" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$ABI" -DANDROID_PLATFORM="android-$API" -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT"
echo "artifacts: $OUT/out"
