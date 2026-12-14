#!/usr/bin/env bash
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

# signature_check.sh RUNTIME_LIBS OUT_DIR MODEL [DRAFTER]: every trajectory of
# signature_check (signature_check.h) of the model MODEL (a .tflite or a
# .litertlm) and, if given, of its drafter DRAFTER, on LiteRT's CPU and
# through the NVIDIA compiler plugin and dispatch library in RUNTIME_LIBS with
# FP32 and with BF16 activations (a quantized model: with BF16 only, the one
# way the plugin runs it). Then each NVIDIA run against the CPU's (FP32
# to 1e-3, BF16 to 3e-2), and in each backend the wide calls against the
# one-row calls (the CPU to 1e-4, the others to the same tolerances). Every
# run's log and every report stay under OUT_DIR; the script prints a line per
# run and per check and exits with 1 if one failed.
#
# The runs, for a backend B of cpu, npu_fp32, npu_bf16 (--accelerator=cpu, or
# npu with --runtime_libs and LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=0 or
# bf16; every other LITERT_NVIDIA_ variable unset, but the two below), each
# into OUT_DIR/B/NAME:
#   decode          --trajectory=decode --steps=8
#   verify_W_K      --trajectory=verify:W:K, W of WIDTHS, K of 1..W
#   mtp_prime[_2], mtp_steps[_2]
#                   the drafter, --trajectory=mtp:prime[:2] and mtp:steps[:2]
#                   with --hidden_from=OUT_DIR/cpu/decode: the drafter reads
#                   the same rows in every backend
# and the checks, each into OUT_DIR/NAME.txt:
#   --consistency --dir=OUT_DIR/B/decode --with=OUT_DIR/B/verify_W_K
#   --consistency --dir=OUT_DIR/B/mtp_steps[_2] --with=OUT_DIR/B/mtp_prime[_2]
#   --compare --ref_dir=OUT_DIR/cpu/NAME --test_dir=OUT_DIR/B/NAME
#
# Through the plugin a run has LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH (the
# model's file: the plugin maps some weights from it) and
# LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR (a directory per backend under
# AOT_CACHE_DIR, by default OUT_DIR/aot_cache): the plugin compiles some ops
# with both only. LD_LIBRARY_PATH must reach the TensorRT-RTX and CUDA
# libraries.
#
# SIGNATURE_CHECK names the tool (default: this tree's bazel-bin), WIDTHS the
# verify widths ("2 3 4"), BACKENDS the backends ("cpu npu_fp32 npu_bf16";
# "cpu" alone needs no GPU), SECTION and DRAFTER_SECTION the model types of a
# container's sections (default: the first with the signatures).
set -uo pipefail
libs=$1
out=$2
model=$3
drafter=${4:-}
tool=${SIGNATURE_CHECK:-$(dirname "$0")/../../../../bazel-bin/litert/vendors/nvidia/tools/signature_check}
widths=${WIDTHS:-2 3 4}
backends=${BACKENDS:-cpu npu_fp32 npu_bf16}
aot_cache=${AOT_CACHE_DIR:-$out/aot_cache}
status=0
mkdir -p "$out"

# run BACKEND NAME FILE SECTION FLAGS...: a trajectory into $out/BACKEND/NAME.
run() {
  local backend=$1 name=$2 file=$3 section=$4
  shift 4
  local dir=$out/$backend/$name
  mkdir -p "$dir"
  (
    for variable in ${!LITERT_NVIDIA_@}; do unset "$variable"; done
    flags=(--model="$file" --out_dir="$dir")
    [[ -z $section ]] || flags+=(--section="$section")
    if [[ $backend == cpu ]]; then
      flags+=(--accelerator=cpu)
    else
      flags+=(--accelerator=npu --runtime_libs="$libs")
      export LD_LIBRARY_PATH=$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
      export LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH=$file
      export LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR=$aot_cache/$backend
      mkdir -p "$aot_cache/$backend"
      if [[ $backend == npu_fp32 ]]; then
        export LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=0
      else
        export LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16
      fi
    fi
    "$tool" "${flags[@]}" "$@"
  ) > "$dir.log" 2>&1
  local code=$?
  echo "run $backend/$name: exit $code"
  [[ $code == 0 ]] || status=1
}

# check NAME FLAGS...: a comparison, its report in $out/NAME.txt.
check() {
  local name=$1
  shift
  "$tool" "$@" > "$out/$name.txt" 2>&1
  local code=$?
  echo "check $name: $(tail -n 1 "$out/$name.txt")"
  [[ $code == 0 ]] || status=1
}

# quantized FILE SECTION SIGNATURE: whether the model of FILE that has
# SIGNATURE (FILE's first, or the one of SECTION) is quantized, as --describe
# says on the line before the model's signatures.
quantized() {
  local line flag=
  while IFS= read -r line; do
    case $line in
      *'"quantized":true'*) flag=1 ;;
      *'"quantized":false'*) flag= ;;
      *'"key":"'"$3"'"'*)
        [[ -n $flag ]]
        return
        ;;
    esac
  done < <("$tool" --describe --model="$1" ${2:+--section="$2"} 2> /dev/null)
  return 1
}

for backend in $backends; do
  if [[ $backend == npu_fp32 ]] && {
    quantized "$model" "${SECTION:-}" decode ||
      { [[ -n $drafter ]] &&
        quantized "$drafter" "${DRAFTER_SECTION:-}" mtp_step; }
  }; then
    echo "skip npu_fp32: a quantized model runs with BF16 activations only"
    continue
  fi
  case $backend in
    cpu) tolerance=1e-3 consistent=1e-4 ;;
    npu_fp32) tolerance=1e-3 consistent=1e-3 ;;
    npu_bf16) tolerance=3e-2 consistent=3e-2 ;;
    *)
      echo "unknown backend $backend"
      exit 1
      ;;
  esac
  names=(decode)
  run "$backend" decode "$model" "${SECTION:-}" --trajectory=decode --steps=8
  for width in $widths; do
    for ((kept = 1; kept <= width; ++kept)); do
      name=verify_${width}_$kept
      names+=("$name")
      run "$backend" "$name" "$model" "${SECTION:-}" \
        --trajectory="verify:$width:$kept"
      check "consistency_${backend}_$name" --consistency \
        --dir="$out/$backend/decode" --with="$out/$backend/$name" \
        --tolerance=$consistent
    done
  done
  if [[ -n $drafter ]]; then
    for rows in "" 2; do
      for kind in prime steps; do
        name=mtp_$kind${rows:+_$rows}
        names+=("$name")
        run "$backend" "$name" "$drafter" "${DRAFTER_SECTION:-}" \
          --trajectory="mtp:$kind${rows:+:$rows}" \
          --hidden_from="$out/cpu/decode"
      done
      check "consistency_${backend}_mtp${rows:+_$rows}" --consistency \
        --dir="$out/$backend/mtp_steps${rows:+_$rows}" \
        --with="$out/$backend/mtp_prime${rows:+_$rows}" \
        --tolerance=$consistent
    done
  fi
  [[ $backend != cpu ]] || continue
  for name in "${names[@]}"; do
    check "compare_${backend}_$name" --compare --ref_dir="$out/cpu/$name" \
      --test_dir="$out/$backend/$name" --tolerance=$tolerance \
      --json="$out/compare_${backend}_$name.json"
  done
done
echo "status $status"
exit $status
