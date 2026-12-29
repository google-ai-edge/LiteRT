#!/usr/bin/env bash
# Copyright 2026 The ODML Authors. Licensed under the Apache License, Version 2.0.
# Runs a job list through engine_runner.tool in the environment bench.sh gives the CLI: the
# model of a bench.sh profile (or a file), its cache pool by build id, the pool's TensorRT-RTX
# settings. The model, the dispatch libraries and the cache directory of JOBS.json's engine are
# filled in here; the caller sets the rest (context, signatures, speculative decoding, jobs).
#   usage: one_process.sh MODEL JOBS.json [--pool DIR] [--env NAME=VALUE]... [--slots N]
#   LITERT_LM_PYTHON: the directory of LiteRT-LM's Python package (litert_lm).
#   --slots N (1 to 8) runs the jobs as N sequences of one loaded model (engine_runner.tool's
#   "slots", which it puts in JOBS.json), with LiteRT-LM's continuous batching and, for 2 slots
#   and more, the batched decode engines in the pool's environment: it sets
#   LITERT_NVIDIA_EXECUTOR_SLOTS=N (never in --env) and, for 2 slots and more,
#   LITERT_NVIDIA_DISPATCH_SLOTS=N (in --env only at N to 8, to reuse a pool compiled for more;
#   refused for 1 slot). What the runner would refuse is refused before JOBS.json changes.
set -euo pipefail
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
source "$here/../env.sh"
nb_resolve_paths
model_arg=${1:?usage: one_process.sh MODEL JOBS.json [--pool DIR] [--env NAME=VALUE]... [--slots N]} jobs=${2:?}
shift 2
pool= env_extra=() slots=
while (($#)); do
  case "$1" in
    --pool) pool=$2; shift 2 ;;
    --env) env_extra+=("$2"); shift 2 ;;
    --slots) slots=${2-}; [[ $slots =~ ^[12345678]$ ]] || nb_die "--slots is 1 to 8"; shift 2 ;;
    *) nb_die "Unknown option $1" ;;
  esac
done
if [[ -n $slots ]]; then
  for assignment in "${env_extra[@]}"; do
    case ${assignment%%=*} in
      LITERT_NVIDIA_EXECUTOR_SLOTS)
        nb_die "--slots sets LITERT_NVIDIA_EXECUTOR_SLOTS itself: not --env $assignment" ;;
      LITERT_NVIDIA_DISPATCH_SLOTS)
        if [[ $slots == 1 ]]; then
          nb_die "--slots 1 runs without LITERT_NVIDIA_DISPATCH_SLOTS: not --env $assignment"
        fi
        if [[ $assignment != *=* ]] || ! [[ ${assignment#*=} =~ ^[2345678]$ ]] || (( ${assignment#*=} < slots )); then
          nb_die "--slots $slots needs LITERT_NVIDIA_DISPATCH_SLOTS from $slots to 8: not --env $assignment"
        fi ;;
    esac
  done
fi
[[ -f ${LITERT_LM_PYTHON:-}/litert_lm/__init__.py ]] || nb_die "LITERT_LM_PYTHON must name the directory of the litert_lm package"
model=$(nb_model_file "$model_arg")
profile=$model_arg; [[ $profile =~ ^(e2b|e4b|12b|26b)$ ]] || profile=$(basename "${model%.litertlm}")
pool=${pool:-$NB_ROOT/cache/models/$profile/$(nb_build_id)}
nb_runtime_env "$pool" "$model"
if [[ -n $slots ]]; then
  export LITERT_NVIDIA_EXECUTOR_SLOTS=$slots
  [[ $slots == 1 ]] || export LITERT_NVIDIA_DISPATCH_SLOTS=$slots
fi
for assignment in "${env_extra[@]}"; do export "$assignment"; done
"$NB_PYTHON" - "$jobs" "$model" "$NB_RUNTIME_LIBS" "$pool/compiler" "$slots" <<'PY'
import json, sys
path, model, libs, cache, slots = sys.argv[1:]
spec = json.load(open(path))
if slots:
    # engine_runner.tool's rules for "slots", before JOBS.json changes.
    if not isinstance(spec, dict) or not isinstance(spec.get('engine'), dict):
        raise SystemExit('--slots: JOBS.json must hold an "engine" object')
    n = int(slots)
    engines = spec.get('engines', n)
    if type(engines) is not int or not 1 <= engines <= n:
        raise SystemExit(f'--slots {n}: "engines" of JOBS.json is a whole number from 1 to {n}')
    if spec['engine'].get('speculative_decoding'):
        raise SystemExit('--slots does not go with speculative decoding')
    spec['slots'] = n
spec['engine'].update(model=model, dispatch_lib_dir=libs, cache_dir=cache)
json.dump(spec, open(path, 'w'), indent=1)
PY
# The CLI runs from the LiteRT-LM checkout (bench.sh, run.sh); so does the runner.
cd "$NB_LM"
exec "$NB_PYTHON" "$here/engine_runner.tool" "$jobs"
