# Copyright 2026 The ODML Authors. Licensed under the Apache License, Version 2.0.
#
# Paths and the TensorRT-RTX runtime environment of the NVIDIA benchmarks.
# Sourced by build.sh, bench.sh and matrix.sh; nothing here runs a command. An env.local.sh
# next to this file, if present, is sourced first: a machine's paths without editing this one.
#
# Inputs (environment, all optional):
#   LITERT_RT_DIR      this LiteRT tree (default: the tree this file is in)
#   LITERT_LM_DIR      LiteRT-LM checkout (default: ../../llm/LiteRT-LM next to this tree)
#   TENSORRT_RTX_ROOT  TensorRT-RTX SDK (default: ~/opt/tensorrt-rtx-sdk)
#   CUDA_HOME          CUDA toolkit (default: /usr/local/cuda)
#   LITERT_BENCH_ROOT  where builds, caches and runs live
#                      (default: ~/.local/state/litert-nvidia-benchmark-wl)
#   LITERT_BENCH_MODELS directory of the litertlm files (default: $LITERT_LM_DIR/../models)
#   LITERT_BENCH_DISTDIR a Bazel --distdir for offline builds
#   LITERT_BENCH_RUNTIME_LIBS the directory of the CLI and the plugin libraries (default: the
#                      runtime-libs build.sh fills under the benchmark root); on Windows a
#                      staged directory of the PE files, stamped with its BUILD_ID by hand
#   LITERT_BENCH_PYTHON the Python 3 interpreter the scripts run (default: python3; on Windows
#                      a bare python3 can be the Store's stub)
#   ML_DRIFT_DIR       an ML Drift checkout the GPU backend is built from (optional; default:
#                      the commit LiteRT-LM's WORKSPACE pins)
#   LITERT_BENCH_MODEL_<PROFILE> the litertlm file of a profile name on this machine
#                      (LITERT_BENCH_MODEL_26B=/path/file), instead of the path under
#                      LITERT_BENCH_MODELS
#
# Windows (Git Bash or MSYS2): the paths are resolved in their mixed form (C:/...), which the
# shell and the native binaries both read; the CLI is litert_lm_advanced_main.exe beside the
# plugin DLLs, the SDK's DLLs are put on PATH instead of LD_LIBRARY_PATH, and bench.sh times the
# CLI with process_time.tool in place of GNU time.
#
# macOS (Apple silicon): there is no NVIDIA device; bench.sh measures LiteRT-LM's GPU backend
# (ML Drift on Metal, --backend gpu, the default there) and llama/ measures llama.cpp's Metal
# backend, with the same workloads. The scripts need Homebrew's bash (4 or later), coreutils
# and gnu-time (gtime); the device memory columns stay empty (unified memory: the process's
# peak RSS is the figure).

if [[ -f "$(dirname "${BASH_SOURCE[0]}")/env.local.sh" ]]; then
  source "$(dirname "${BASH_SOURCE[0]}")/env.local.sh"
fi

nb_die() { echo "ERROR: $*" >&2; exit 2; }

# nb_windows: the shell is Git Bash or MSYS2 on Windows.
nb_windows() { [[ $OSTYPE == msys || $OSTYPE == cygwin ]]; }

# nb_darwin: the host is macOS.
nb_darwin() { [[ $OSTYPE == darwin* ]]; }

# nb_gnu_time -> GNU time's path: /usr/bin/time on Linux, Homebrew's gtime on macOS (whose
# /usr/bin/time is BSD's); empty when there is none.
nb_gnu_time() {
  if nb_darwin; then command -v gtime || true; elif [[ -x /usr/bin/time ]]; then echo /usr/bin/time; fi
}

# nb_gpu_used_mib -> the device memory in use, MiB (nvidia-smi's memory.used); 0 on macOS.
# nb_gpu_compute_apps [PATTERN] -> the number of compute processes on the device (those whose
# name matches PATTERN, when given); on macOS, where nothing lists them, the running LiteRT-LM
# CLIs and llama.cpp tools.
nb_smi() { command -v nvidia-smi 2>/dev/null || echo /usr/lib/wsl/lib/nvidia-smi; }
nb_gpu_used_mib() {
  if nb_darwin; then echo 0; else "$(nb_smi)" --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; fi
}
nb_gpu_compute_apps() {
  if nb_darwin; then ps -Ao comm= | grep -cE '/(litert_lm_advanced_main|llama-bench|llama-server)$' || true
  elif [[ -n ${1:-} ]]; then "$(nb_smi)" --query-compute-apps=pid,process_name --format=csv,noheader | grep -c "$1" || true
  else "$(nb_smi)" --query-compute-apps=pid --format=csv,noheader | wc -l
  fi
}

# nb_native_path PATH -> the path a native binary reads: on Windows its mixed form (C:/...).
nb_native_path() {
  if nb_windows; then cygpath -m "$1"; else printf '%s\n' "$1"; fi
}

nb_resolve_paths() {
  local here
  here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
  export NB_RT NB_LM NB_ROOT NB_SDK NB_CUDA NB_MODELS NB_BUILD_RT NB_BUILD_LM NB_RUNTIME_LIBS
  export NB_PYTHON NB_CLI NB_COMPILER_LIB NB_DISPATCH_LIB NB_MLD
  NB_RT=$(realpath -m "${LITERT_RT_DIR:-$here/../../../..}")
  NB_LM=$(realpath -m "${LITERT_LM_DIR:-$NB_RT/../../llm/LiteRT-LM}")
  NB_ROOT=$(realpath -m "${LITERT_BENCH_ROOT:-$HOME/.local/state/litert-nvidia-benchmark-wl}")
  NB_SDK=$(realpath -m "${TENSORRT_RTX_ROOT:-$HOME/opt/tensorrt-rtx-sdk}")
  NB_CUDA=$(realpath -m "${CUDA_HOME:-/usr/local/cuda}")
  NB_MODELS=$(realpath -m "${LITERT_BENCH_MODELS:-$NB_LM/../models}")
  NB_BUILD_RT=$NB_ROOT/cache/build/litert
  NB_BUILD_LM=$NB_ROOT/cache/build/litert-lm
  NB_RUNTIME_LIBS=$(realpath -m "${LITERT_BENCH_RUNTIME_LIBS:-$NB_BUILD_RT/runtime-libs}")
  NB_PYTHON=${LITERT_BENCH_PYTHON:-python3}
  NB_MLD=${ML_DRIFT_DIR:+$(realpath -m "$ML_DRIFT_DIR")}
  if nb_windows; then
    local variable
    for variable in NB_RT NB_LM NB_ROOT NB_SDK NB_CUDA NB_MODELS NB_BUILD_RT NB_BUILD_LM NB_RUNTIME_LIBS; do
      printf -v "$variable" '%s' "$(cygpath -m "${!variable}")"
    done
    NB_CLI=litert_lm_advanced_main.exe
    NB_COMPILER_LIB=libLiteRtCompilerPlugin_Nvidia.dll
    NB_DISPATCH_LIB=libLiteRtDispatch_Nvidia.dll
  else
    NB_CLI=litert_lm_advanced_main
    NB_COMPILER_LIB=libLiteRtCompilerPlugin_Nvidia.so
    NB_DISPATCH_LIB=libLiteRtDispatch_Nvidia.so
  fi
  export LITERT_BENCH_ROOT=$NB_ROOT
}

# nb_cli_lib_args: the CLI arguments that name the directory of the NVIDIA libraries, one a line. A
# LiteRT-LM of 2026-11-20 or later sets LiteRT's compiler plugin directory only from
# --litert_compiler_lib_dir; without it the model is not compiled for the backend and runs on the CPU,
# with no error. An older CLI takes the dispatch directory for both and rejects the flag, so the flag
# is passed when the CLI binary knows it.
nb_cli_lib_args() {
  echo "--litert_dispatch_lib_dir=$NB_RUNTIME_LIBS"
  if grep -q -a -F litert_compiler_lib_dir "$NB_RUNTIME_LIBS/$NB_CLI"; then
    echo "--litert_compiler_lib_dir=$NB_RUNTIME_LIBS"
  fi
}

# nb_model_file NAME -> the litertlm path of a profile name (e2b, e4b, 12b, 26b), or NAME itself
# when it is a file.
nb_model_file() {
  local override=LITERT_BENCH_MODEL_$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')
  if [[ $1 =~ ^(e2b|e4b|12b|26b)$ && -n ${!override:-} ]]; then
    nb_native_path "$(realpath "${!override}")"
    return
  fi
  case "$1" in
    e2b) echo "$NB_MODELS/gemma-4-E2B-it-litert-lm/gemma-4-E2B-it.litertlm" ;;
    e4b) echo "$NB_MODELS/gemma-4-E4B-it-litert-lm/gemma-4-E4B-it.litertlm" ;;
    12b) echo "$NB_MODELS/gemma-4-12B-it-litert-lm/gemma-4-12B-it.litertlm" ;;
    26b) echo "$NB_MODELS/gemma-4-26B-moe-mtp-external/gemma-4-26B-moe-mtp.external.litertlm" ;;
    *) [[ -f $1 ]] || nb_die "Model is neither a profile name (e2b, e4b, 12b, 26b) nor a file: $1"; nb_native_path "$(realpath "$1")" ;;
  esac
}

# nb_build_id -> "<litert sha>[+]-<litert-lm sha>[+]" (a + marks local changes; with ML_DRIFT_DIR
# set, "-<ml-drift sha>[+]" follows: the GPU backend's kernels come from it); the model
# caches of one build live under it, because the compiler, dispatch and CLI binaries decide
# what the AOT and runtime caches hold. The LiteRT side is the last commit that changed
# anything but this benchmark directory: its scripts and tools are not part of the binaries,
# so editing them keeps the pools warm.
nb_build_id() {
  local rt lm
  local -a sources=(. ':(exclude)litert/vendors/nvidia/benchmark')
  rt=$(git -C "$NB_RT" log -1 --format=%h --abbrev=9 HEAD -- "${sources[@]}")
  [[ -z $(git -C "$NB_RT" status --porcelain --untracked-files=no -- "${sources[@]}") ]] || rt+=+
  lm=$(git -C "$NB_LM" rev-parse --short=8 HEAD)
  [[ -z $(git -C "$NB_LM" status --porcelain --untracked-files=no) ]] || lm+=+
  if [[ -n ${NB_MLD:-} ]]; then
    local mld
    mld=$(git -C "$NB_MLD" rev-parse --short=8 HEAD)
    [[ -z $(git -C "$NB_MLD" status --porcelain --untracked-files=no) ]] || mld+=+
    lm+=-$mld
  fi
  echo "$rt-$lm"
}

# nb_runtime_env POOL MODEL: exports the TensorRT-RTX environment of one model cache pool
# (AOT artifacts, runtime caches and the CUDA JIT cache under POOL): its paths alone. The
# compiler's and dispatch's defaults are the settings of every model, and they choose the rest
# by model.
nb_runtime_env() {
  local pool=$1 model=$2 variable
  for variable in ${!LITERT_NVIDIA_@}; do unset "$variable"; done
  mkdir -p "$pool/aot" "$pool/runtime" "$pool/compiler/cuda" "$pool/cpu"
  if nb_windows; then
    # The CLI loads the plugin DLLs from its own directory and the SDK's DLLs through PATH.
    # NB_DLL_PATH is that list in Windows form, for a native caller (nvguard) that composes the
    # CLI's environment itself.
    export NB_DLL_PATH
    NB_DLL_PATH=$(cygpath -wp "$(cygpath -u "$NB_RUNTIME_LIBS"):$(cygpath -u "$NB_SDK/bin"):$(cygpath -u "$NB_CUDA/bin"):$(cygpath -u "$NB_CUDA/bin/arm64")")
    export PATH=$(cygpath -up "$NB_DLL_PATH"):$PATH
  elif nb_darwin; then
    : # The CLI finds its prebuilt dylibs beside itself (build.sh stages them there).
  else
    export LD_LIBRARY_PATH=$NB_RUNTIME_LIBS:$NB_LM/prebuilt/linux_x86_64:$NB_SDK/lib:$NB_CUDA/lib64:/usr/lib/wsl/lib
  fi
  export LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH=$model
  export LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR=$pool/aot
  export LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR=$pool/runtime
  export CUDA_CACHE_DISABLE=0 CUDA_CACHE_PATH=$pool/compiler/cuda
  export CUDA_HOME=$NB_CUDA TENSORRT_RTX_ROOT=$NB_SDK
}
