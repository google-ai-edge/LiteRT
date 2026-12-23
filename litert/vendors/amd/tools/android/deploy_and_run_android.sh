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
# Host side of the Android flow: builds the backend, pushes it with the models and runs the compile
# and dispatch flows on the device (see run_tests_on_device.sh).
# usage: deploy_and_run_android.sh [-s ADB_SERIAL] [-b BUILD_DIR] [-m LLM_MODEL] [-i PROMPT_IDS_FILE]
#                        {build|push|run|all} [ref|gpu|mock] [compile|dispatch|llm|all]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
AMD=$(cd "$HERE/../.." && pwd)
ROOT=$(cd "$AMD/../../.." && pwd)
ABI=${ABI:-x86_64}
BUILD=${TMPDIR:-/tmp}/amd_android_$ABI
DEV_DIR=/data/local/tmp/amd_mgx
SERIAL=""
LLM_MODEL=""
IDS_FILE=""

while getopts "s:b:m:i:" opt; do
  case $opt in
    s) SERIAL=$OPTARG ;;
    b) BUILD=$OPTARG ;;
    m) LLM_MODEL=$OPTARG ;;
    i) IDS_FILE=$OPTARG ;;
    *) sed -n 16,19p "$0"; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
ACTION=${1:-all}
MODE=${2:-ref}
PHASE=${3:-all}
ADB="adb${SERIAL:+ -s $SERIAL}"

prebuilt_dir() {
  case $ABI in
    x86_64) echo android_x86_64 ;;
    arm64-v8a) echo android_arm64 ;;
    armeabi-v7a) echo android_arm32 ;;
  esac
}

push() {
  $ADB shell "mkdir -p $DEV_DIR"
  for f in "$BUILD"/out/*; do $ADB push "$f" "$DEV_DIR/" > /dev/null; done
  $ADB push "$ROOT/litert/prebuilt/$(prebuilt_dir)/libLiteRt.so" "$DEV_DIR/" > /dev/null
  $ADB push "$ROOT/litert/test/testdata/mobilenet_v2_1.0_224.tflite" "$DEV_DIR/" > /dev/null
  $ADB push "$HERE/run_tests_on_device.sh" "$DEV_DIR/" > /dev/null
  [ -z "$LLM_MODEL" ] || $ADB push "$LLM_MODEL" "$DEV_DIR/llm.tflite" > /dev/null
  [ -z "$IDS_FILE" ] || $ADB push "$IDS_FILE" "$DEV_DIR/prompt_ids.txt" > /dev/null
  $ADB shell "chmod 755 $DEV_DIR/*"
}

case $ACTION in
  build) ABI=$ABI "$HERE/build_android_libs.sh" -a "$ABI" -o "$BUILD" ;;
  push) push ;;
  run) $ADB shell "sh $DEV_DIR/run_tests_on_device.sh $MODE $PHASE" ;;
  all) ABI=$ABI "$HERE/build_android_libs.sh" -a "$ABI" -o "$BUILD"; push
       $ADB shell "sh $DEV_DIR/run_tests_on_device.sh $MODE $PHASE" ;;
  *) sed -n 16,19p "$0"; exit 2 ;;
esac
