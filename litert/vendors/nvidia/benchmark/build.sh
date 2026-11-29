#!/usr/bin/env bash
# Copyright 2026 The ODML Authors. Licensed under the Apache License, Version 2.0.
# Builds what the NVIDIA benchmarks run: the compiler plugin and dispatch libraries of this
# LiteRT tree and the LiteRT-LM advanced CLI against it, with Bazel output bases
# under the benchmark root so the benchmark caches and the binaries stay together.
# usage: build.sh [--rt-only | --lm-only]    (environment: see env.sh)
set -euo pipefail
source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/env.sh"
nb_resolve_paths
what=${1:-all}
if nb_darwin; then
  # macOS: the CLI with LiteRT-LM's GPU backend linked in (ML Drift on Metal; on WebGPU with
  # LITERT_BENCH_GPU_ACCELERATOR=webgpu), built against this LiteRT tree and, with ML_DRIFT_DIR
  # set, that ML Drift checkout. Bazel keeps its default output base; the CLI and LiteRT-LM's
  # prebuilt dylibs are copied into the runtime directory, so a later build of another
  # configuration leaves a staged one as it was.
  for command in bazel git realpath; do command -v "$command" >/dev/null || nb_die "Missing prerequisite: $command"; done
  [[ -f $NB_LM/runtime/engine/litert_lm_advanced_main.cc ]] || nb_die "LiteRT-LM checkout missing: $NB_LM (set LITERT_LM_DIR)"
  accelerator=${LITERT_BENCH_GPU_ACCELERATOR:-metal}
  echo "Building the LiteRT-LM advanced CLI ($NB_LM) with the $accelerator GPU accelerator of $NB_RT${NB_MLD:+ and $NB_MLD}"
  (cd "$NB_LM" && bazel build -c opt "--override_repository=litert=$NB_RT" \
    ${NB_MLD:+"--override_repository=ml_drift=$NB_MLD"} \
    "--//runtime/executor:gpu_accelerator=$accelerator" //runtime/engine:litert_lm_advanced_main)
  mkdir -p "$NB_RUNTIME_LIBS"
  cp -f "$NB_LM/bazel-bin/runtime/engine/litert_lm_advanced_main" "$NB_LM"/prebuilt/macos_arm64/*.dylib "$NB_RUNTIME_LIBS/"
  nb_build_id > "$NB_RUNTIME_LIBS/BUILD_ID"
  echo "Build id: $(cat "$NB_RUNTIME_LIBS/BUILD_ID") ($accelerator)"
  echo "Runtime directory: $NB_RUNTIME_LIBS"
  exit 0
fi
echo "TensorRT-RTX SDK: $NB_SDK; CUDA: $NB_CUDA"
for command in bazel git realpath flock; do command -v "$command" >/dev/null || nb_die "Missing prerequisite: $command"; done
# The system clang, not the caller's CC/CXX: toolchain managers (swiftly) export proxies named
# clang that print their own help when Bazel calls them. LITERT_BENCH_CC/CXX override.
cc=${LITERT_BENCH_CC:-/usr/bin/clang} cxx=${LITERT_BENCH_CXX:-/usr/bin/clang++}
[[ -x $cc && -x $cxx ]] || nb_die "clang and clang++ are needed (LITERT_BENCH_CC, LITERT_BENCH_CXX)"
[[ -f $NB_RT/MODULE.bazel || -f $NB_RT/WORKSPACE ]] || nb_die "Not a LiteRT tree: $NB_RT"
[[ -f $NB_LM/runtime/engine/litert_lm_advanced_main.cc ]] || nb_die "LiteRT-LM checkout missing: $NB_LM (set LITERT_LM_DIR)"
[[ -f $NB_SDK/lib/libtensorrt_rtx.so && -x $NB_CUDA/bin/nvcc ]] || nb_die "SDK files missing; set TENSORRT_RTX_ROOT and CUDA_HOME"
mkdir -p "$NB_ROOT/cache/build" "$NB_RUNTIME_LIBS"
exec 9>"$NB_ROOT/.lock"
flock 9

bazel_build() {
  local repo=$1 base=$2; shift 2
  # A clean environment: the build does not depend on the caller's shell.
  (cd "$repo" && exec env -i HOME="$HOME" USER="${USER:-$(id -un)}" LOGNAME="${USER:-$(id -un)}" \
    SHELL=/bin/bash LANG=en_US.UTF-8 PATH="$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    CUDA_HOME="$NB_CUDA" TENSORRT_RTX_ROOT="$NB_SDK" \
    bazel --batch "--output_base=$base" build -c opt \
      --noincompatible_enable_android_toolchain_resolution \
      "--repo_env=CC=$cc" "--repo_env=CXX=$cxx" "--action_env=CC=$cc" "--action_env=CXX=$cxx" \
      "--jobs=${LITERT_BENCH_JOBS:-8}" "--local_ram_resources=${LITERT_BENCH_BUILD_RAM_MB:-8192}" \
      --disk_cache= --remote_cache= --remote_executor= --noremote_accept_cached \
      ${LITERT_BENCH_DISTDIR:+--distdir=$LITERT_BENCH_DISTDIR} "$@")
}

if [[ $what != --lm-only ]]; then
  echo "Building the LiteRT NVIDIA compiler plugin and dispatch libraries ($NB_RT)"
  bazel_build "$NB_RT" "$NB_BUILD_RT" "--repo_env=CUDA_HOME=$NB_CUDA" "--repo_env=TENSORRT_RTX_ROOT=$NB_SDK" \
    //litert/vendors/nvidia/compiler:compiler_plugin_so //litert/vendors/nvidia/dispatch:dispatch_api_so
  ln -sfn "$(realpath "$NB_RT/bazel-bin/litert/vendors/nvidia/compiler/libLiteRtCompilerPlugin_Nvidia.so")" "$NB_RUNTIME_LIBS/libLiteRtCompilerPlugin_Nvidia.so"
  ln -sfn "$(realpath "$NB_RT/bazel-bin/litert/vendors/nvidia/dispatch/libLiteRtDispatch_Nvidia.so")" "$NB_RUNTIME_LIBS/libLiteRtDispatch_Nvidia.so"
fi
if [[ $what != --rt-only ]]; then
  echo "Building the LiteRT-LM advanced CLI ($NB_LM) against this LiteRT tree"
  bazel_build "$NB_LM" "$NB_BUILD_LM" "--override_repository=litert=$NB_RT" //runtime/engine:litert_lm_advanced_main
  ln -sfn "$(realpath "$NB_LM/bazel-bin/runtime/engine/litert_lm_advanced_main")" "$NB_RUNTIME_LIBS/litert_lm_advanced_main"
fi
# The stamp names the build the binaries came from: a run records it beside the checkout's build
# id, which moves with commits that rebuild nothing. A partial build keeps the other half of the
# previous stamp (the binaries it names were not rebuilt); without one, that half is "unknown".
id=$(nb_build_id); rt=${id%-*}; lm=${id##*-}
if [[ -f $NB_RUNTIME_LIBS/BUILD_ID ]]; then prev=$(cat "$NB_RUNTIME_LIBS/BUILD_ID"); prev_rt=${prev%-*}; prev_lm=${prev##*-}; else prev_rt=unknown; prev_lm=unknown; fi
[[ $what != --lm-only ]] || rt=$prev_rt
[[ $what != --rt-only ]] || lm=$prev_lm
echo "$rt-$lm" > "$NB_RUNTIME_LIBS/BUILD_ID"
echo "Build id: $(cat "$NB_RUNTIME_LIBS/BUILD_ID")"
echo "Runtime libraries and CLI: $NB_RUNTIME_LIBS"
