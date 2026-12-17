# Copyright 2025 Google LLC.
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

#!/bin/bash

source "${0%.sh}_lib.sh" || exit 1
remote_helper="$(remote_path_helper)"
readonly remote_helper
if [[ -n "${remote_helper}" && -f "${remote_helper}" ]]; then
  source "${remote_helper}" || exit 1
fi

models_out_is_ephemeral=""
if [[ -n "${TEST_TMPDIR:-}" ]]; then
  models_out="${TEST_TMPDIR}/litert_aot_out"
else
  models_out="$(mktemp -d -t litert_aot_out.XXXXXX)"
  models_out_is_ephemeral="true"
fi
readonly models_out
readonly provider_sharded_marker="${TEST_TMPDIR:-/tmp}/litert_extras/.provider_sharded"
readonly exec_args=("${@:1}")

function cleanup_ats_aot() {
  if [[ -n "${models_out_is_ephemeral}" && -d "${models_out}" ]]; then
    rm -rf "${models_out}"
  fi
  if [[ -n "${models_out_is_ephemeral}" && -n "${raw_models_dir}" && -d "${raw_models_dir}" ]]; then
    rm -rf "${raw_models_dir}"
  fi
  if [[ -n "${exec_workdir}" && -d "${exec_workdir}" ]]; then
    rm -rf "${exec_workdir}"
  fi
  if type cleanup_remote_paths >/dev/null 2>&1; then
    cleanup_remote_paths
  fi
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  trap cleanup_ats_aot EXIT
fi

compile_bin=""
py_compiler=""
py_soc_model=""
py_backend_options=()
raw_models_dir=""
exec_workdir=""
host_loader_bin=""
compile_args=()
upload_models_out=""
dry_run=""
has_user_models=""
provided_model_count=0
link_path=""
plugin_dir=""
runtime_lib_dir=""
compiler_libs=()

# Strips outer shell quotes (\'...\', '...', "...") from macro-generated regex
# flag values so the compiler binary can be executed directly as an argv array
# without eval.
function strip_flag_quotes() {
  local flag="$1"
  if [[ "${flag}" != *=* ]]; then
    printf '%s\n' "${flag}"
    return 0
  fi
  local key="${flag%%=*}"
  local val="${flag#*=}"
  local bs_sq="\\'"
  local sq="'"
  local dq='"'
  if [[ "${val}" == "${bs_sq}"*"${bs_sq}" ]]; then
    val="${val#"${bs_sq}"}"
    val="${val%"${bs_sq}"}"
  elif [[ "${val}" == "${sq}"*"${sq}" ]]; then
    val="${val#"${sq}"}"
    val="${val%"${sq}"}"
  elif [[ "${val}" == "${dq}"*"${dq}" ]]; then
    val="${val#"${dq}"}"
    val="${val%"${dq}"}"
  fi
  printf '%s=%s\n' "${key}" "${val}"
}

# Parses runner-specific flags (--dry_run, --upload_models_out, --models) and
# collects passthrough arguments for the host compiler binary.
function parse_flags() {
  local arg
  local m_path
  for arg in "$@"; do
    arg="$(strip_flag_quotes "${arg}")"
    if [[ "${arg}" == "--dry_run"* ]]; then
      dry_run="true"
    elif [[ "${arg}" == "--upload_models_out="* ]]; then
      upload_models_out="${arg#*=}"
    elif [[ "${arg}" == "--models="* ]]; then
      m_path="${arg#*=}"
      compile_args+=("--extra_models=${m_path}")
      compile_args+=("--do_register=ExtraModel")
      has_user_models="true"
    elif [[ "${arg}" == "--backend_option="* ]]; then
      py_backend_options+=("${arg}")
    else
      if [[ "${arg}" == "--soc_model="* ]]; then
        py_soc_model="${arg#*=}"
      fi
      compile_args+=("${arg}")
    fi
  done
}

# Locates the host compiler binary, optional Python AOT compiler, compiler
# plugin, runtime library, and vendor shared libraries packaged with this
# target, populating link_path.
function resolve_host_libraries() {
  compile_bin="$(host_bin)"
  if [[ -z "${compile_bin}" ]]; then
    fatal "No binary provided, please provide a binary to execute."
  fi

  py_compiler="$(python_aot_compiler)"
  if [[ -n "${py_compiler}" ]]; then
    if [[ -n "${models_out_is_ephemeral}" ]]; then
      raw_models_dir="$(mktemp -d -t litert_aot_raw.XXXXXX)"
    else
      raw_models_dir="${models_out}_raw"
      mkdir -p "${raw_models_dir}"
      rm -rf "${raw_models_dir:?}"/*
    fi
    compile_args+=(
      "--dump_models_only=true"
      "--models_out=${raw_models_dir}"
    )
    return 0
  fi

  if (( ${#py_backend_options[@]} > 0 )); then
    fatal "--backend_option is only supported with Python AOT compiler backends."
  fi

  compile_args+=("--models_out=${models_out}")

  local plugin_lib
  plugin_lib="$(find_host_plugin)"
  if [[ -z "${plugin_lib}" ]]; then
    fatal "No plugin dir provided, please provide a directory containing the plugin library."
  fi
  plugin_dir="$(dirname "${plugin_lib}")"
  compile_args+=("--plugin_dir=${plugin_dir}")
  link_path="${plugin_dir}:${link_path}"

  local runtime_lib
  runtime_lib="$(find_host_runtime_lib)"
  if [[ -z "${runtime_lib}" ]]; then
    fatal "No runtime lib dir provided, please provide a directory containing the runtime library."
  fi
  runtime_lib_dir="$(dirname "${runtime_lib}")"
  link_path="${runtime_lib_dir}:${link_path}"

  local raw_host_libs
  raw_host_libs="$(host_libs)"
  local in_host_libs=()
  if [[ -n "${raw_host_libs}" ]]; then
    read -r -a in_host_libs <<< "${raw_host_libs}"
  fi
  local lib
  local lib_dir
  for lib in "${in_host_libs[@]}"; do
    if [[ "${lib}" != *"libLiteRt"* ]]; then
      compiler_libs+=("${lib}")
      lib_dir="$(dirname "${lib}")"
      link_path="${lib_dir}:${link_path}"
    fi
  done
  link_path="${link_path%:}"
}

# Prebuilt host compiler plugins (for example, vendor SDKs built against a
# newer glibc than the host OS) may bundle a dynamic loader
# (ld-linux-x86-64.so.2) and sysroot library directories.
function configure_host_sysroot_loader() {
  host_loader_bin="$(host_loader)"
  local loader_lib_dirs
  loader_lib_dirs="$(host_loader_lib_dirs)"
  if [[ -n "${loader_lib_dirs}" ]]; then
    link_path="${link_path:+${link_path}:}${loader_lib_dirs}"
  fi
}

# Invokes packaged model provider scripts when the caller did not pass --models,
# clearing any stale shard marker first so unsharded targets stay isolated.
function stage_provided_models() {
  if [[ -n "${has_user_models}" ]]; then
    return 0
  fi
  rm -f "${provider_sharded_marker}"
  local raw_models
  if ! raw_models="$(get_provided_models)"; then
    fatal "Failed to get provided models."
  fi
  local input_models=()
  if [[ -n "${raw_models}" ]]; then
    mapfile -t input_models <<< "${raw_models}"
  fi
  provided_model_count="${#input_models[@]}"
  if (( ${#input_models[@]} > 0 )); then
    local joined_models
    joined_models="$(str_join "," "${input_models[@]}")"
    compile_args+=("--extra_models=${joined_models}")
  fi
}

function setup_context() {
  mkdir -p "${models_out}"
  rm -rf "${models_out:?}"/*

  parse_flags "$@"
  resolve_host_libraries
  configure_host_sysroot_loader
  stage_provided_models
}

function print_args() {
  print_hightlight "<<< LiteRt ATS Aot >>>"
  print "compile_bin"
  print_file "${compile_bin}"
  if [[ -n "${py_compiler}" ]]; then
    print "py_compiler"
    print_file "${py_compiler}"
    print "raw_models_dir"
    echo "    ${raw_models_dir}"
  fi
  if [[ -n "${host_loader_bin}" ]]; then
    print "host_loader_bin"
    print_file "${host_loader_bin}"
  fi
  if [[ -n "${plugin_dir}" ]]; then
    print "plugin_dir"
    print_file "${plugin_dir}"
  fi
  if [[ -n "${runtime_lib_dir}" ]]; then
    print "runtime_lib_dir"
    print_file "${runtime_lib_dir}"
  fi
  print "compile_args"
  echo "    ${compile_args[*]}"
  if (( ${#py_backend_options[@]} > 0 )); then
    print "py_backend_options"
    echo "    ${py_backend_options[*]}"
  fi
  print "link_path"
  echo "    ${link_path}"
  if [[ -n "${upload_models_out}" ]]; then
    print "upload_models_out"
    echo "    ${upload_models_out}"
  fi
  if [[ -n "${dry_run}" ]]; then
    print "dry_run"
    echo "    yes"
  fi
  print "compiler_libs"
  printf "\t%s\n" "${compiler_libs[*]}"
}

# Returns 0 when a model provider already partitioned input models for this test
# shard. In that mode TEST_SHARD_* must be unset before running the compiler
# binary to prevent GTest from double-sharding the already-sliced model list.
function is_provider_sharded() {
  [[ -z "${has_user_models}" && -f "${provider_sharded_marker}" ]]
}

# Resolves relative entries in a delimiter-separated path list against base_dir.
function absolutize_delimited_paths() {
  local delim="$1"
  local base_dir="$2"
  local value="$3"
  if [[ -z "${value}" ]]; then
    printf '%s\n' ""
    return 0
  fi
  local parts=()
  local i
  IFS="${delim}" read -r -a parts <<< "${value}"
  for i in "${!parts[@]}"; do
    if [[ -n "${parts[i]}" && "${parts[i]}" != /* ]]; then
      parts[i]="${base_dir}/${parts[i]}"
    fi
  done
  local joined
  joined="$(IFS="${delim}"; printf '%s' "${parts[*]}")"
  printf '%s\n' "${joined}"
}

# TODO(b/595669216): Remove once Exynos ISAExporter::exportISA() stops writing
# ./backend.isa to $PWD and prebuilt libgraphgen{,_api}.so clear PT_GNU_STACK
# PF_X. Runs the Samsung host compiler from an isolated writable working
# directory after absolutizing relative paths against $PWD, with
# glibc.rtld.execstack=2 so glibc >= 2.41 permits dlopen() of the SDK libs.
function run_samsung_compiler_in_workdir() {
  local run_base="${PWD}"
  local run_link_path
  run_link_path="$(absolutize_delimited_paths ':' "${run_base}" "${link_path}")"

  local abs_cmd=()
  local item
  local abs_val
  for item in "$@"; do
    case "${item}" in
      --plugin_dir=*|--models_out=*|--csv=*)
        abs_val="${item#*=}"
        if [[ -n "${abs_val}" && "${abs_val}" != /* ]]; then
          abs_val="${run_base}/${abs_val}"
        fi
        abs_cmd+=("${item%%=*}=${abs_val}")
        ;;
      --extra_models=*)
        abs_val="$(absolutize_delimited_paths ',' "${run_base}" "${item#*=}")"
        abs_cmd+=("--extra_models=${abs_val}")
        ;;
      *)
        if [[ "${item}" != -* && -e "${item}" && "${item}" != /* ]]; then
          abs_cmd+=("${run_base}/${item}")
        else
          abs_cmd+=("${item}")
        fi
        ;;
    esac
  done

  local env_cmd=(env)
  if is_provider_sharded; then
    env_cmd+=(
      -u TEST_SHARD_INDEX -u TEST_TOTAL_SHARDS -u TEST_SHARD_STATUS_FILE
    )
  fi
  env_cmd+=(
    "GLIBC_TUNABLES=${GLIBC_TUNABLES:+${GLIBC_TUNABLES}:}glibc.rtld.execstack=2"
    "LD_LIBRARY_PATH=${run_link_path}"
  )

  print "Running: ${hightlight_color}\"${env_cmd[*]} ${abs_cmd[*]}\""
  if [[ -n "${dry_run}" ]]; then
    print "[dry run]"
    return 0
  fi

  exec_workdir="$(mktemp -d "${TEST_TMPDIR:-/tmp}/litert_aot_workdir.XXXXXX")" || fatal "Failed to create temporary working directory."
  (
    cd "${exec_workdir}" || exit 1
    exec "${env_cmd[@]}" "${abs_cmd[@]}"
  )
}

# Runs the host compiler binary with the resolved library path, optional bundled
# dynamic loader, and shard env isolation when inputs were pre-sharded.
function run_host_compiler() {
  if [[ -n "${py_compiler}" ]]; then
    local dump_prefix=(env -u XML_OUTPUT_FILE)
    if is_provider_sharded; then
      dump_prefix+=(
        -u TEST_SHARD_INDEX -u TEST_TOTAL_SHARDS -u TEST_SHARD_STATUS_FILE
      )
    fi
    local py_cmd=(
      "${py_compiler}"
      "--input_dir=${raw_models_dir}"
      "--output_dir=${models_out}"
    )
    if [[ -n "${py_soc_model}" ]]; then
      py_cmd+=("--soc_model=${py_soc_model}")
    fi
    if (( ${#py_backend_options[@]} > 0 )); then
      py_cmd+=("${py_backend_options[@]}")
    fi
    if [[ -n "${XML_OUTPUT_FILE:-}" ]]; then
      py_cmd+=("--xml_output=${XML_OUTPUT_FILE}")
    fi
    print "Running dump: \"${dump_prefix[*]} ${compile_bin} ${compile_args[*]}\""
    print "Running python compiler: \"${py_cmd[*]}\""
    if [[ -n "${dry_run}" ]]; then
      print "[dry run]"
      return 0
    fi
    "${dump_prefix[@]}" "${compile_bin}" "${compile_args[@]}" || return $?
    "${py_cmd[@]}"
    return $?
  fi

  local exec_cmd=("${compile_bin}" "${compile_args[@]}")
  if [[ -n "${host_loader_bin}" ]]; then
    exec_cmd=("${host_loader_bin}" "${exec_cmd[@]}")
  fi

  # TODO(b/595669216): Remove Samsung-only workaround once Exynos SDK drops
  # stop writing ./backend.isa to $PWD and clear PT_GNU_STACK PF_X.
  if [[ "${plugin_dir}" == *"vendors/samsung"* ]]; then
    run_samsung_compiler_in_workdir "${exec_cmd[@]}"
    return $?
  fi

  local env_cmd=(env)
  if is_provider_sharded; then
    env_cmd+=(
      -u TEST_SHARD_INDEX -u TEST_TOTAL_SHARDS -u TEST_SHARD_STATUS_FILE
    )
  fi
  env_cmd+=("LD_LIBRARY_PATH=${link_path}")

  print "Running: ${hightlight_color}\"${env_cmd[*]} ${exec_cmd[*]}\""
  if [[ -n "${dry_run}" ]]; then
    print "[dry run]"
    return 0
  fi

  "${env_cmd[@]}" "${exec_cmd[@]}"
}

# Uploads any compiled .tflite outputs when --upload_models_out is set. Runs
# even if individual models fail to compile so partial shard outputs remain
# available downstream, preserving the compiler's non-zero exit code on failure.
function maybe_upload_compiled_models() {
  local compile_status="$1"
  if [[ -z "${upload_models_out}" || -n "${dry_run}" ]]; then
    return "${compile_status}"
  fi
  if ! type upload_compiled_models >/dev/null 2>&1; then
    fatal "upload_compiled_models helper is unavailable for --upload_models_out=${upload_models_out}."
  fi
  print "Uploading compiled models to ${upload_models_out}"
  local upload_status=0
  upload_compiled_models "${models_out}" "${upload_models_out}" || upload_status=$?
  if (( upload_status != 0 && compile_status == 0 )); then
    return "${upload_status}"
  fi
  return "${compile_status}"
}

# Model Provider Callable ######################################################

setup_context "${exec_args[@]}"
print_args

function provide_models() {
  if is_provider_sharded && (( provided_model_count == 0 )); then
    print "Shard has 0 provided models; nothing to compile."
    return 0
  fi

  local compile_status=0
  run_host_compiler || compile_status=$?
  maybe_upload_compiled_models "${compile_status}" || return $?

  declare -n provided="$1"
  local f
  for f in "${models_out}"/*; do
    if [[ -f "${f}" ]]; then
      provided+=("${f}")
    fi
  done
  return 0
}

# Execute the model provider if this script is being called directly.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  provided_models=()
  status=0
  provide_models provided_models || status=$?
  if [[ -n "${dry_run}" ]]; then
    exit 1
  fi
  if (( status != 0 )); then
    exit "${status}"
  fi
  print "\nCompiled models:"
  printf "${hightlight_color}\ttotal compiled models: %s\n${reset_color}" "${#provided_models[@]}"
  printf "\t%s\n" "${provided_models[@]}"
  exit 0
fi
