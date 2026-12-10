#!/usr/bin/env bash
# Copyright 2026 The ODML Authors. Licensed under the Apache License, Version 2.0.
# One measurement = one run of the LiteRT-LM advanced CLI in benchmark mode on the
# NVIDIA (TensorRT-RTX) backend, or with --backend gpu on LiteRT-LM's GPU backend (ML Drift;
# on macOS, where it is the default, Metal). The CLI's own benchmark report is the data; this
# script only chooses the flags of a workload, keeps the run's files together and samples the
# GPU memory with nvidia-smi for the memory metric. report.py turns run directories into tables.
#
# usage: bench.sh --model e2b|e4b|12b|26b|FILE --out DIR [options]
#   --workload short|4k|8k|16k|30k|32k|64k|128k|256k  prefill tokens / decode tokens / context (default short;
#                                         1,024-token prefill batches throughout)
#   --metric latency|memory|verify|cold   latency: the benchmark (default); memory: one benchmark
#                                         iteration with GPU sampling and the CLI's peak RSS;
#                                         verify: the Paris answer check on the NPU and the CPU;
#                                         cold: one iteration on an empty cache (compiles AOT),
#                                         sampled like memory (the profiler logs the compile phases)
#   --backend npu|gpu                     npu: the NVIDIA dispatch (default); gpu: LiteRT-LM's GPU
#                                         backend (the default on macOS); verify compares it
#                                         with the CPU
#   --mtp                                 speculative decoding with the model's MTP drafter
#   --prompt-file FILE                    prefill the file's text instead of synthetic tokens
#                                         and decode the model's answer, at most the workload's
#                                         decode tokens (acceptance needs real text)
#   --context N                           override the workload context capacity (input plus output)
#   --iterations N                        benchmark iterations (default by workload)
#   --label NAME                          run directory name under --out (default derived)
#   --pool DIR                            model cache pool (default: by model and build id)
#   --cli-arg ARG                         an extra CLI flag, after the workload's (repeatable)
#   --env NAME=VALUE                      an environment variable for the CLI (repeatable;
#                                         after the pool's standard settings)
# Environment: see env.sh. Output: DIR/LABEL/{cli.log,time.txt,gpu.tsv,meta.json}.
set -euo pipefail
source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/env.sh"
nb_resolve_paths

model_arg= out= workload=short metric=latency backend=npu mtp=false prompt_file= iterations= context_override= label= pool= extra=() env_extra=()
! nb_darwin || backend=gpu
while (($#)); do
  case "$1" in
    --model) model_arg=$2; shift 2 ;;
    --backend) backend=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --workload) workload=$2; shift 2 ;;
    --metric) metric=$2; shift 2 ;;
    --mtp) mtp=true; shift ;;
    --prompt-file) prompt_file=$(nb_native_path "$(realpath "$2")"); shift 2 ;;
    --iterations) iterations=$2; shift 2 ;;
    --context) context_override=$2; shift 2 ;;
    --label) label=$2; shift 2 ;;
    --pool) pool=$2; shift 2 ;;
    --cli-arg) extra+=("$2"); shift 2 ;;
    --env) env_extra+=("$2"); shift 2 ;;
    # The one-word forms, which eval/gpqa/run.tool passes (windows/bench.tool's argparse needs
    # them for values that start with a dash).
    --cli-arg=*) extra+=("${1#--cli-arg=}"); shift ;;
    --env=*) env_extra+=("${1#--env=}"); shift ;;
    -h|--help) sed -n '3,31p' "$0"; exit 0 ;;
    *) nb_die "Unknown option $1" ;;
  esac
done
[[ -n $model_arg && -n $out ]] || nb_die "--model and --out are required"
if [[ -n $prompt_file ]]; then
  [[ -f $prompt_file && -r $prompt_file ]] || nb_die "Cannot read prompt file: $prompt_file"
fi
[[ $workload =~ ^(short|4k|8k|16k|30k|32k|64k|128k|256k)$ ]] || nb_die "Invalid workload"
[[ $metric =~ ^(latency|memory|verify|cold)$ ]] || nb_die "Invalid metric"
[[ $backend =~ ^(npu|gpu)$ ]] || nb_die "Invalid backend"
model=$(nb_model_file "$model_arg")
profile=$model_arg; [[ $profile =~ ^(e2b|e4b|12b|26b)$ ]] || profile=$(basename "${model%.litertlm}")
engine=$NB_RUNTIME_LIBS/$NB_CLI
[[ -x $engine && ( $backend == gpu || -f $NB_RUNTIME_LIBS/$NB_DISPATCH_LIB ) ]] || nb_die "Run build.sh first ($NB_RUNTIME_LIBS)"
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
# The CLI's accounting (its peak RSS, the wall time): GNU time, or on Windows process_time.tool,
# which writes the same lines from the process's peak working set.
if nb_windows; then
  timer=("$NB_PYTHON" "$here/process_time.tool" -o)
else
  gnu_time=$(nb_gnu_time)
  [[ -n $gnu_time ]] || nb_die "GNU time is required (/usr/bin/time on Linux, Homebrew's gtime on macOS)"
  timer=("$gnu_time" -v -o)
fi

# Workload presets: prefill tokens, decode tokens, context, iterations, warm-ups, prefill batch.
case "$workload" in
  short) input=1024 output=256 context=2048 default_iterations=8 warmups=2 prefill=1024 ;;
  4k) input=3072 output=256 context=4096 default_iterations=4 warmups=1 prefill=1024 ;;
  8k) input=7168 output=256 context=8192 default_iterations=4 warmups=1 prefill=1024 ;;
  16k) input=15360 output=256 context=16384 default_iterations=4 warmups=1 prefill=1024 ;;
  30k) input=30720 output=256 context=31744 default_iterations=4 warmups=1 prefill=1024 ;;
  32k) input=31744 output=256 context=32768 default_iterations=4 warmups=1 prefill=1024 ;;
  64k) input=64512 output=256 context=65536 default_iterations=4 warmups=1 prefill=1024 ;;
  128k) input=130048 output=256 context=131072 default_iterations=4 warmups=1 prefill=1024 ;;
  256k) input=261120 output=256 context=262144 default_iterations=4 warmups=1 prefill=1024 ;;
esac
if [[ -n $context_override ]]; then
  [[ $context_override =~ ^[1-9][0-9]*$ ]] || nb_die "--context must be a positive integer"
  context=$context_override
fi
iterations=${iterations:-$default_iterations}
# Under MTP the decode engine runs once per conversation (the priming step), so its second run,
# where TensorRT-RTX captures its CUDA graph (a one-time cost that grows with the context), is
# the second conversation: the report skips two.
[[ $mtp == false || $warmups -ge 2 ]] || warmups=2
[[ $metric != memory && $metric != cold ]] || { iterations=1; warmups=0; }
mode=plain; [[ $mtp == false ]] || mode=mtp
label=${label:-${profile}_${workload}_${mode}_${metric}}
# The host's clocks (clock_check.tool beside this script: the kernel tick and frequency, the monotonic
# clock's rate against the raw clock over 3 s): recorded with the run; a formal or idle-verified run
# refuses a clock that is not fit, since the CLI's rates are read on the monotonic clock.
if [[ -f $here/clock_check.tool ]]; then
  NB_HOST_CLOCK=$("$NB_PYTHON" "$here/clock_check.tool" 3) || {
    case ${CI_HOST_MODE:-unspecified} in
      formal|idle-verified) nb_die "The host's clock is not fit for a $CI_HOST_MODE run: $NB_HOST_CLOCK" ;;
      *) echo "Warning: the host's clock is not fit: $NB_HOST_CLOCK" >&2 ;;
    esac
  }
else
  # A tree without the checker: the run records no clock report (meta.json's host_clock is null).
  case ${CI_HOST_MODE:-unspecified} in
    formal|idle-verified) nb_die "No clock_check.tool beside bench.sh: a $CI_HOST_MODE run needs the host's clock checked" ;;
    *) echo "Warning: no clock_check.tool beside bench.sh: the host's clock is not checked" >&2 ;;
  esac
  NB_HOST_CLOCK=
fi
export NB_HOST_CLOCK
run=$out/$label
mkdir -p "$run"
build_id=$(nb_build_id)
if [[ $metric == cold ]]; then
  pool=${pool:-$NB_ROOT/cache/scratch/$label-$(date -u +%Y%m%dT%H%M%S)}
  [[ ! -d $pool ]] || nb_die "A cold run needs an empty pool: $pool"
else
  pool=${pool:-$NB_ROOT/cache/models/$profile/$build_id}
fi
nb_runtime_env "$pool" "$model"
for assignment in "${env_extra[@]}"; do export "$assignment"; done

# Plain runs of the larger models compile only the signatures they run. An MTP run compiles
# every signature: a selection would also apply to the drafter model, which has none of them.
selected=()
if [[ $backend == npu && $mtp == false && ( $profile == 12b || $profile == 26b || $prefill == 128 ) ]]; then
  selected=("--selected_signatures=prefill_$prefill,decode")
fi
base_args=("--model_path=$model" "--prefill_batch_sizes=$prefill" --min_log_severity=0)
if [[ $backend == npu ]]; then
  mapfile -t lib_args < <(nb_cli_lib_args)
  base_args+=("${lib_args[@]}")
fi
benchmark_args() {  # ITERATIONS
  local args=(--benchmark=true "--num_iterations=$1" "--max_output_tokens=$output")
  if [[ -n $prompt_file ]]; then
    # Real text: the model's own answer, up to $output tokens, stop tokens honored (a decode
    # token count would keep a speculative round going past a stop token).
    args+=(--benchmark_prefill_tokens=0 --benchmark_decode_tokens=0 "--input_prompt_file=$prompt_file")
  else
    args+=("--benchmark_prefill_tokens=$input" "--benchmark_decode_tokens=$output" '--input_prompt=Write one sentence explaining why CUDA is useful for neural network inference:')
  fi
  printf '%s\n' "${args[@]}"
}

# invoke NAME BACKEND SAMPLE_GPU ARGS...: one CLI run into $run/NAME.* (NAME empty: $run/cli.*).
invoke() {
  local name=$1 backend=$2 sample=$3; shift 3
  local prefix=$run/${name:+$name.}
  local args=("$engine" "${base_args[@]}" "--backend=$backend" "--max_num_tokens=$context"
    "--cache_dir=$pool/$([[ $backend == cpu ]] && echo cpu || echo compiler)")
  [[ $backend == cpu ]] || args+=("${selected[@]}" "--enable_speculative_decoding=$mtp")
  args+=("$@" "${extra[@]}")  # --cli-arg flags last, so they override the workload's
  export LITERT_NVIDIA_MEMORY_PROFILE=$([[ $sample == 1 ]] && echo 1 || echo 0)
  local baseline; baseline=$(nb_gpu_used_mib)
  local busy
  if nb_windows; then
    # nvidia-smi lists every process with a context on the GPU here, the desktop's included:
    # another instance of the CLI is what counts.
    busy=$(nb_gpu_compute_apps "$NB_CLI")
  else
    busy=$(nb_gpu_compute_apps)
  fi
  [[ $busy == 0 ]] || nb_die "Another GPU compute process is running"
  local sampler=
  if [[ $sample == 1 ]] && ! nb_darwin; then
    ( while :; do printf '%s\t%s\n' "$(date +%s.%N)" "$(nb_gpu_used_mib)"; sleep 0.1; done ) > "${prefix}gpu.tsv" 2>/dev/null &
    sampler=$!
  fi
  local start end rc=0
  start=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
  echo "$label${name:+ ($name)}: ${args[*]}" | cut -c1-240
  (cd "$NB_LM" && "${timer[@]}" "${prefix}time.txt" "${args[@]}" > "${prefix}cli.log" 2>&1) || rc=$?
  end=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
  [[ -z $sampler ]] || { kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null || true; }
  "$NB_PYTHON" - "${prefix}meta.json" "$rc" "$start" "$end" "$baseline" "${args[@]}" <<'PY'
import json, os, sys, hashlib
meta_path, rc, start, end, baseline, *command = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''): h.update(block)
    return h.hexdigest()
libs = os.environ['NB_RUNTIME_LIBS']
meta = {
  'label': os.environ['NB_LABEL'], 'name': os.path.basename(meta_path).replace('meta.json', '').rstrip('.') or None,
  'profile': os.environ['NB_PROFILE'], 'model': os.environ['NB_MODEL'], 'workload': os.environ['NB_WORKLOAD'],
  'metric': os.environ['NB_METRIC'], 'mtp': os.environ['NB_MTP'] == 'true', 'prompt_file': os.environ.get('NB_PROMPT_FILE') or None,
  'input_tokens': int(os.environ['NB_INPUT']), 'output_tokens': int(os.environ['NB_OUTPUT']), 'context': int(os.environ['NB_CONTEXT']),
  'iterations': int(os.environ['NB_ITERATIONS']), 'warmups': int(os.environ['NB_WARMUPS']),
  'build_id': os.environ['NB_BUILD_ID'], 'pool': os.environ['NB_POOL'], 'command': command, 'exit_code': int(rc),
  'host_mode': os.environ.get('CI_HOST_MODE', 'unspecified'),
  'host_clock': json.loads(os.environ['NB_HOST_CLOCK']) if os.environ.get('NB_HOST_CLOCK') else None,
  'start': start, 'end': end, 'gpu_baseline_mib': int(baseline),
  'environment': {k: v for k, v in os.environ.items() if k.startswith('LITERT_NVIDIA_')},
  'backend': os.environ['NB_BACKEND'],
  'binaries': {n: sha(os.path.realpath(os.path.join(libs, n))) for n in (os.environ['NB_COMPILER_LIB'], os.environ['NB_DISPATCH_LIB'], os.environ['NB_CLI'])
               if os.path.exists(os.path.join(libs, n))},
  # The build the binaries came from (build.sh's stamp), beside the checkout's build_id.
  'binaries_build_id': open(os.path.join(libs, 'BUILD_ID')).read().strip() if os.path.exists(os.path.join(libs, 'BUILD_ID')) else None,
  'sources': {k: os.environ[k] for k in ('NB_RT', 'NB_LM', 'NB_MLD') if os.environ.get(k)},
}
json.dump(meta, open(meta_path, 'w'), indent=1)
PY
  return $rc
}
export NB_LABEL=$label NB_PROFILE=$profile NB_MODEL=$model NB_WORKLOAD=$workload NB_METRIC=$metric NB_MTP=$mtp
export NB_PROMPT_FILE=$prompt_file NB_INPUT=$input NB_OUTPUT=$output NB_CONTEXT=$context NB_ITERATIONS=$iterations
export NB_WARMUPS=$warmups NB_BUILD_ID=$build_id NB_POOL=$pool NB_BACKEND=$backend

# A pool compiles a configuration's engines in the first run that asks for them (the context
# capacity, the prefill sizes and signatures, speculative decoding, extra flags and overrides shape
# them), and the compiling process's rates read low. That run is kept apart as "prepare", once per
# configuration (a marker in the pool), so the measured runs read warm caches (the cold metric is
# that first run itself). The sampler and the output limit compile nothing: a run that differs
# only in them (a GPQA question's seed) is not a new configuration, and does not prepare again.
shaping=()
for arg in "${extra[@]}"; do
  [[ $arg == --sampler_* || $arg == --max_output_tokens=* ]] || shaping+=("$arg")
done
shape="$context|$prefill|${selected[*]}|$mtp|${shaping[*]}|${env_extra[*]}"
[[ $backend == npu ]] || shape+="|$backend"
prepared=$pool/prepared/$(printf '%s' "$shape" | sha256sum | cut -c1-16)
if [[ $metric != cold && ! -e $prepared ]]; then
  mapfile -t prep < <(benchmark_args 1)
  invoke prepare "$backend" 0 "${prep[@]}" || nb_die "Preparation failed; see $run/prepare.cli.log"
  mkdir -p "$pool/prepared" && printf '%s\n' "$shape" > "$prepared"
fi
rc=0
case "$metric" in
  latency)
    mapfile -t args < <(benchmark_args "$iterations")
    invoke "" "$backend" 0 "${args[@]}" || rc=$? ;;
  cold)
    # Sampled like the memory metric: the memory profiler also logs the compiler's phases.
    mapfile -t args < <(benchmark_args 1)
    invoke "" "$backend" 1 "${args[@]}" || rc=$? ;;
  memory)
    mapfile -t args < <(benchmark_args 1)
    invoke "" "$backend" 1 "${args[@]}" --report_peak_memory_footprint=true || rc=$? ;;
  verify)
    # A model that reasons before it answers needs room for it (models.json: verify_output_tokens).
    verify_tokens=$("$NB_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], {}).get("verify_output_tokens", 16))' "$here/models.json" "$profile" 2>/dev/null) || verify_tokens=16
    answer=(--benchmark=false "--max_output_tokens=${verify_tokens:-16}" '--input_prompt=Answer with only the capital city: What is the capital of France?' --expected_output=Paris)
    invoke npu "$backend" 0 "${answer[@]}" || rc=$?
    invoke cpu cpu 0 "${answer[@]}" --enable_speculative_decoding=false || rc=$? ;;
esac
echo "Run: $run (exit $rc)"
exit $rc
