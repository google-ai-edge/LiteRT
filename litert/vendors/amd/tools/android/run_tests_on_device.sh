#!/system/bin/sh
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
# Runs on the Android device. The compile flow exercises the compiler plugin (partition, lowering,
# MIGraphX compile, bytecode module); the dispatch flow loads that bytecode and executes it; the
# llm flow measures prefill and decode through the LiteRT delegate.
# usage: run_tests_on_device.sh ref|gpu|mock [compile|dispatch|llm|all]
D=${AMD_DIR:-/data/local/tmp/amd_mgx}
MODE=${1:-ref}
PHASE=${2:-all}
MGX=${LITERT_AMD_MIGRAPHX_LIB:-/data/local/tmp/d01/lib/libmigraphx_c.so.3}
MODEL=${AMD_MODEL:-$D/mobilenet_v2_1.0_224.tflite}
LLM=${AMD_LLM_MODEL:-$D/llm.tflite}
IDS=${AMD_LLM_IDS:-$D/prompt_ids.txt}
DECODE_TOKENS=${AMD_DECODE_TOKENS:-32}
RUNS=${AMD_RUNS:-3}

cd "$D" || exit 1
export LD_LIBRARY_PATH=$D:$(dirname "$MGX"):/data/local/tmp/rocm/lib:/data/local/tmp/rocm/lib/llvm/lib
export TMPDIR=$D HSA_DISABLE_HMM=1 MIOPEN_FIND_MODE=FAST

case $MODE in
  ref)  ARGS="--migraphx_lib=$MGX"; SOC=--soc_model=AmdRef; export LITERT_AMD_MIGRAPHX_TARGET=ref ;;
  gpu)  ARGS="--migraphx_lib=$MGX"; SOC=--soc_model=AmdGpu
        # The guest reaches the GPU through the virtio HIP shim.
        export SHIM_FORCE_COPY=1 SHIM_DEDUP_MODULES=1 ROCM_HIP_LIB=$(dirname "$MGX")/libamdhip64.so
        # Large weight uploads and FP16 compiles fail in the guest without these.
        export GPU_PINNED_MIN_XFER_SIZE=4194304 MIGRAPHX_GPU_COMPILE_PARALLEL=1
        [ -f /data/local/tmp/mgx-rocm/hipshim_android.so ] && export LD_PRELOAD=/data/local/tmp/mgx-rocm/hipshim_android.so ;;
  mock) ARGS=""; SOC="" ;;
  *) echo "usage: run_tests_on_device.sh ref|gpu|mock [compile|dispatch|llm|all]"; exit 2 ;;
esac

FAILED=0
run() {  # run NAME TIMEOUT CMD...
  name=$1; limit=$2; shift 2
  printf "%-18s " "$name"
  timeout "$limit" "$@" > "$name.$MODE.log" 2>&1
  rc=$?
  echo "rc=$rc $(tail -n1 "$name.$MODE.log")"
  [ $rc -eq 0 ] || FAILED=1
}

compile_flow() {
  run stage2_aot 600 ./amd_stage2_aot_test $ARGS $SOC
  run stage4_ops 600 ./amd_stage4_ops_test $ARGS $SOC
}

dispatch_flow() {
  run stage1_dispatch 600 ./amd_stage1_dispatch_test $ARGS $SOC
  run stage3_jit 600 ./amd_stage3_jit_test $ARGS $SOC
  run stage5_model 1800 ./amd_stage5_model_test --model="$MODEL" $ARGS
  grep -E "^\[amd\]|^output" stage5_model.$MODE.log
}

llm_flow() {
  [ -f "$LLM" ] || { echo "llm: no model at $LLM"; return; }
  ids=""
  [ -f "$IDS" ] && ids="--ids=$(cat "$IDS")"
  # AMD_PP / AMD_TG / AMD_DEPTH select the llama-bench style protocol (pp<N> and tg<M> at a depth).
  extra="--decode_tokens=$DECODE_TOKENS"
  [ -n "$AMD_PP" ] && extra="--pp=$AMD_PP --tg=${AMD_TG:-128} --depth=${AMD_DEPTH:-0}"
  rm -f "$D/llm.$MODE.done"
  ( while [ ! -e "$D/llm.$MODE.done" ]; do
      echo "$(date +%s) $(grep MemAvailable /proc/meminfo | tr -s ' ') rss: $(ps -A -o RSS,NAME | grep amd_llm_bench | head -n1)"
      sleep 5
    done > "$D/llm.$MODE.mem.log" ) &
  SAMPLER=$!
  # Let the kernel kill this process first if the guest runs out of memory.
  run llm_bench 3600 sh -c 'echo 1000 > /proc/self/oom_score_adj; exec ./amd_llm_bench "$@"' sh \
    --model="$LLM" --accelerator=amd --lib_dir="$D" $ARGS $ids $extra --runs="$RUNS" --json="$D/llm.$MODE.json"
  touch "$D/llm.$MODE.done"; wait $SAMPLER
  grep -E "^run|^pp|^tg|^RESULT|compiled in" llm_bench.$MODE.log
  grep -E '"(prefill|decode|pp|tg|ttft|vmhwm)[a-z_0-9]*"' "$D/llm.$MODE.json"
  echo "min MemAvailable kB: $(grep -o 'MemAvailable: *[0-9]*' "$D/llm.$MODE.mem.log" | tr -dc '0-9\n' | sort -n | head -n1)"
}

case $PHASE in
  compile) compile_flow ;;
  dispatch) dispatch_flow ;;
  llm) llm_flow ;;
  all) compile_flow; dispatch_flow; llm_flow ;;
esac
exit $FAILED
