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
# Creates or updates a Python environment for the PyTorch side of the FLUX
# text2image benchmark from a wheelhouse, without network access, and reports
# whether it works (env_report.py, which must lie beside this script).
#
# Exit status: 0 the environment is verified, 2 usage, 3 an input is missing,
# 4 the environment has no pip and the wheelhouse has no pip wheel, 5 an
# install failed, 10 installed but a probe of env_report.py failed.

set -euo pipefail

# Never contact PyPI to check for a newer pip version.
export PIP_DISABLE_PIP_VERSION_CHECK=1

readonly EXIT_USAGE=2
readonly EXIT_INPUT=3
readonly EXIT_NO_PIP=4
readonly EXIT_INSTALL=5
# Distributions that an override replaces, matched without regard to case.
readonly TRT_RTX_PATTERN='^tensorrt[-_]rtx'
# Fallback names shown in --dry_run if the requirements file names none itself.
readonly -a DRY_RUN_TRT_RTX_FALLBACK=(
  tensorrt-rtx
  tensorrt-rtx-cu12
  tensorrt-rtx-cu13
)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR

ENV_DIR=''
WHEELHOUSE=''
REQUIREMENTS=''
PYTHON='python3'
ENV_NAME='ga'
TRT_RTX_OVERRIDE=''
NATIVE_LIB_DIR=''
REQUIRE_CUDA=1
DRY_RUN=0
TEE_OUT_PID=''
TEE_ERR_PID=''

usage() {
  cat <<'EOF'
Usage: setup_env.sh --env_dir DIR --wheelhouse DIR --requirements FILE
                    [--python EXE] [--env_name NAME]
                    [--trt_rtx_override WHEEL_OR_REQUIREMENT]
                    [--native_lib_dir DIR] [--no_require_cuda] [--dry_run]
                    [--help]

Creates the virtual environment DIR (or updates it if it exists), installs
the requirements from the wheelhouse without network access, and runs
env_report.py in it.

  --env_dir DIR        The environment. All output also goes to DIR/setup.log.
  --wheelhouse DIR     Directory of wheels; nothing is downloaded.
  --requirements FILE  Requirements file, for example requirements_ga.txt.
  --python EXE         Interpreter that creates the environment
                       (default: python3).
  --env_name NAME      Name recorded in DIR/t2i_env.json (default: ga).
  --trt_rtx_override WHEEL_OR_REQUIREMENT
                       After the requirements, uninstall every distribution
                       whose name starts with tensorrt-rtx or tensorrt_rtx and
                       install this instead: a .whl file (installed with
                       --no-deps) or a requirement such as
                       tensorrt-rtx-cu12==1.7.1.116.
  --native_lib_dir DIR Put DIR first on LD_LIBRARY_PATH in DIR/bin/t2i_python,
                       the launcher the benchmark is run with.
  --no_require_cuda    Do not require a CUDA device in env_report.py.
  --dry_run            Print each command as "+ <argv>" and run nothing.

Environments of the benchmark:
  ga    no override
  ea    --trt_rtx_override <sdk>/python/tensorrt_rtx-<version>-...whl
        --native_lib_dir <sdk>/lib
  ga17  --trt_rtx_override tensorrt-rtx-cu12==1.7.1.116

Exit status: 0 verified, 2 usage, 3 an input is missing, 4 no pip and no pip
wheel, 5 an install failed, 10 installed but a probe failed.
EOF
}

err() {
  echo "setup_env: $*" >&2
}

usage_error() {
  err "$*"
  usage >&2
  exit "${EXIT_USAGE}"
}

#######################################
# Prints a command as "+ <shell-quoted argv>" and runs it unless --dry_run.
# Globals:
#   DRY_RUN
# Arguments:
#   The command and its arguments.
# Returns:
#   The status of the command; 0 in a dry run.
#######################################
run() {
  local quoted
  printf -v quoted '%q ' "$@"
  echo "+ ${quoted% }"
  if (( DRY_RUN )); then
    return 0
  fi
  "$@"
}

#######################################
# Like run, with the command's output (stdout and stderr) written to a file.
# Arguments:
#   The file, then the command and its arguments.
#######################################
run_to_file() {
  local file="$1"
  shift
  local quoted quoted_file
  printf -v quoted '%q ' "$@"
  printf -v quoted_file '%q' "${file}"
  echo "+ ${quoted}> ${quoted_file}"
  if (( DRY_RUN )); then
    return 0
  fi
  "$@" > "${file}" 2>&1
}

# Quotes a string for a /bin/sh script.
sh_quote() {
  printf "'%s'" "${1//\'/\'\\\'\'}"
}

#######################################
# Writes the launcher the benchmark is run with: the interpreter of the
# environment, with the native library directory first on LD_LIBRARY_PATH.
# Arguments:
#   The launcher path, the interpreter, and optionally the native library dir.
#######################################
write_launcher() {
  local launcher="$1"
  local interpreter="$2"
  local native_lib_dir="${3:-}"
  mkdir -p -- "$(dirname -- "${launcher}")"
  local abs_interpreter abs_native=''
  abs_interpreter="$(cd -- "$(dirname -- "${interpreter}")" && pwd)/$(basename -- "${interpreter}")"
  if [[ -n "${native_lib_dir}" ]]; then
    abs_native="$(cd -- "${native_lib_dir}" && pwd)"
  fi
  {
    echo '#!/bin/sh'
    echo '# Written by setup_env.sh; runs the interpreter of this environment.'
    if [[ -n "${abs_native}" ]]; then
      echo "LD_LIBRARY_PATH=$(sh_quote "${abs_native}")"'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}'
      echo 'export LD_LIBRARY_PATH'
    fi
    echo "exec $(sh_quote "${abs_interpreter}") \"\$@\""
  } > "${launcher}"
  chmod 755 -- "${launcher}"
}

assign_option() {
  local flag="$1"
  local value="$2"
  case "${flag}" in
    --env_dir) ENV_DIR="${value}" ;;
    --wheelhouse) WHEELHOUSE="${value}" ;;
    --requirements) REQUIREMENTS="${value}" ;;
    --python) PYTHON="${value}" ;;
    --env_name) ENV_NAME="${value}" ;;
    --trt_rtx_override) TRT_RTX_OVERRIDE="${value}" ;;
    --native_lib_dir) NATIVE_LIB_DIR="${value}" ;;
    *) usage_error "unknown argument ${flag}" ;;
  esac
}

# Prevents a relative path starting with '-' from being parsed as an option.
safe_path() {
  if [[ "$1" == -* ]]; then
    printf './%s' "$1"
  else
    printf '%s' "$1"
  fi
}

parse_args() {
  if (( $# == 0 )); then
    usage_error 'no arguments'
  fi
  local flag
  while (( $# > 0 )); do
    flag="$1"
    shift
    case "${flag}" in
      --help | -h)
        usage
        exit 0
        ;;
      --no_require_cuda) REQUIRE_CUDA=0 ;;
      --dry_run) DRY_RUN=1 ;;
      --env_dir=* | --wheelhouse=* | --requirements=* | --python=* | \
        --env_name=* | --trt_rtx_override=* | --native_lib_dir=*)
        assign_option "${flag%%=*}" "${flag#*=}"
        ;;
      --env_dir | --wheelhouse | --requirements | --python | --env_name | \
        --trt_rtx_override | --native_lib_dir)
        if (( $# == 0 )); then
          usage_error "${flag} needs a value"
        fi
        assign_option "${flag}" "$1"
        shift
        ;;
      *) usage_error "unknown argument ${flag}" ;;
    esac
  done
  if [[ -z "${ENV_DIR}" || -z "${WHEELHOUSE}" || -z "${REQUIREMENTS}" ]]; then
    usage_error '--env_dir, --wheelhouse and --requirements are required'
  fi
  if [[ -z "${ENV_NAME}" ]]; then
    usage_error '--env_name must not be empty'
  fi
  if [[ -z "${PYTHON}" ]]; then
    usage_error '--python must not be empty'
  fi
  ENV_DIR="$(safe_path "${ENV_DIR}")"
  WHEELHOUSE="$(safe_path "${WHEELHOUSE}")"
  REQUIREMENTS="$(safe_path "${REQUIREMENTS}")"
  if [[ -n "${NATIVE_LIB_DIR}" ]]; then
    NATIVE_LIB_DIR="$(safe_path "${NATIVE_LIB_DIR}")"
  fi
  if [[ "${TRT_RTX_OVERRIDE}" == *.whl ]]; then
    TRT_RTX_OVERRIDE="$(safe_path "${TRT_RTX_OVERRIDE}")"
  fi
  if [[ "${PYTHON}" == -* && "${PYTHON}" == */* ]]; then
    PYTHON="$(safe_path "${PYTHON}")"
  fi
}

python_exists() {
  if [[ "${PYTHON}" == */* ]]; then
    [[ -f "${PYTHON}" && -x "${PYTHON}" ]]
  else
    command -v "${PYTHON}" > /dev/null
  fi
}

check_inputs() {
  local reason=''
  if [[ -e "${ENV_DIR}" && ! -d "${ENV_DIR}" ]]; then
    reason="the environment path ${ENV_DIR} exists and is not a directory"
  elif [[ ! -d "${WHEELHOUSE}" ]]; then
    reason="the wheelhouse ${WHEELHOUSE} is not a directory"
  elif [[ ! -f "${REQUIREMENTS}" ]]; then
    reason="the requirements file ${REQUIREMENTS} does not exist"
  elif ! python_exists; then
    reason="the interpreter ${PYTHON} does not exist or is not executable"
  elif [[ ! -f "${SCRIPT_DIR}/env_report.py" ]]; then
    reason="env_report.py is not beside this script in ${SCRIPT_DIR}"
  elif (( ! DRY_RUN )) && [[ "${TRT_RTX_OVERRIDE}" == *.whl && ! -f "${TRT_RTX_OVERRIDE}" ]]; then
    reason="the override wheel ${TRT_RTX_OVERRIDE} does not exist"
  elif (( ! DRY_RUN )) && [[ -n "${NATIVE_LIB_DIR}" && ! -d "${NATIVE_LIB_DIR}" ]]; then
    reason="the native library directory ${NATIVE_LIB_DIR} does not exist"
  fi
  if [[ -n "${reason}" ]]; then
    err "${reason}"
    exit "${EXIT_INPUT}"
  fi
}

# Sends all further stdout and stderr to the log file as well, keeping the two
# streams separate for the caller.
start_log() {
  local log="$1"
  exec 3>&1 4>&2
  exec 1> >(exec 3>&- 4>&-; exec tee -a -- "${log}")
  TEE_OUT_PID=$!
  exec 2> >(exec 1>&3 3>&- 4>&-; exec tee -a -- "${log}" >&2)
  TEE_ERR_PID=$!
}

# EXIT trap: lets both tee processes flush before the script ends.
finish_log() {
  local status=$?
  if [[ -n "${TEE_OUT_PID}" ]]; then
    exec 1>&3 3>&-
    wait "${TEE_OUT_PID}" || true
    TEE_OUT_PID=''
  fi
  if [[ -n "${TEE_ERR_PID}" ]]; then
    exec 2>&4 4>&-
    wait "${TEE_ERR_PID}" || true
    TEE_ERR_PID=''
  fi
  exit "${status}"
}

# What the machine is; failures here are not failures of the setup.
describe_machine() {
  local existing="${ENV_DIR}"
  while [[ ! -e "${existing}" ]]; do
    existing="$(dirname -- "${existing}")"
  done
  run uname -a || true
  run "${PYTHON}" --version || true
  run df -h -- "${existing}" || true
  if command -v nvidia-smi > /dev/null; then
    run nvidia-smi -L || true
  fi
}

create_environment() {
  local env_python="${ENV_DIR}/bin/python"
  if [[ -x "${env_python}" ]]; then
    if (( DRY_RUN )) || "${env_python}" -m pip --version > /dev/null 2>&1; then
      echo "# ${ENV_DIR} exists; it is updated, not created again"
      return 0
    fi
    echo "# ${ENV_DIR} has no pip; bootstrapping pip from ${WHEELHOUSE}"
  elif run "${PYTHON}" -m venv "${ENV_DIR}"; then
    return 0
  else
    echo '# venv could not provide pip; creating the environment without it'
  fi
  local -a pip_wheels=()
  shopt -s nullglob
  pip_wheels=("${WHEELHOUSE}"/pip-*.whl)
  shopt -u nullglob
  if (( ${#pip_wheels[@]} == 0 )); then
    err "no pip wheel (pip-*.whl) in the wheelhouse ${WHEELHOUSE}"
    exit "${EXIT_NO_PIP}"
  fi
  if ! run "${PYTHON}" -m venv --without-pip "${ENV_DIR}"; then
    err "cannot create the environment ${ENV_DIR}"
    exit "${EXIT_INSTALL}"
  fi
  # A wheel is a zip file; Python runs the pip package inside it.
  if ! run "${env_python}" "${pip_wheels[-1]}/pip" install --no-index \
    --find-links "${WHEELHOUSE}" pip setuptools wheel; then
    err 'cannot install pip from the wheelhouse'
    exit "${EXIT_INSTALL}"
  fi
}

#######################################
# Prints the names of the distributions an override replaces, one per line:
# the installed ones, or in a dry run the ones the requirements file names.
#######################################
trt_rtx_distributions() {
  local line trimmed name
  local -a lines=()
  local -A seen=()
  if (( DRY_RUN )); then
    mapfile -t lines < "${REQUIREMENTS}"
  else
    local list_out
    if ! list_out="$("${ENV_DIR}/bin/python" -m pip list --format=freeze)"; then
      err 'cannot list installed distributions'
      exit "${EXIT_INSTALL}"
    fi
    mapfile -t lines <<< "${list_out}"
  fi
  shopt -s nocasematch
  for line in "${lines[@]}"; do
    trimmed="${line%$'\r'}"
    trimmed="${trimmed#"${trimmed%%[![:space:]]*}"}"
    if [[ -z "${trimmed}" || "${trimmed}" == \#* || "${trimmed}" == -* ]]; then
      continue
    fi
    name="${trimmed%%[=<>~! ;@\[]*}"
    if [[ "${name}" =~ ${TRT_RTX_PATTERN} && -z "${seen["${name}"]:-}" ]]; then
      seen["${name}"]=1
      echo "${name}"
    fi
  done
  shopt -u nocasematch
  if (( DRY_RUN && ${#seen[@]} == 0 )); then
    printf '%s\n' "${DRY_RUN_TRT_RTX_FALLBACK[@]}"
  fi
}

install_packages() {
  local env_python="${ENV_DIR}/bin/python"
  if ! run "${env_python}" -m pip install --no-index \
    --find-links "${WHEELHOUSE}" -r "${REQUIREMENTS}"; then
    err "cannot install ${REQUIREMENTS} from ${WHEELHOUSE}"
    exit "${EXIT_INSTALL}"
  fi
  if [[ -z "${TRT_RTX_OVERRIDE}" ]]; then
    return 0
  fi
  local dist_out
  if ! dist_out="$(trt_rtx_distributions)"; then
    exit "${EXIT_INSTALL}"
  fi
  local -a replaced=()
  if [[ -n "${dist_out}" ]]; then
    mapfile -t replaced <<< "${dist_out}"
  fi
  if (( DRY_RUN )); then
    echo '# at run time: every installed distribution matching' \
      "${TRT_RTX_PATTERN}"
  fi
  if (( ${#replaced[@]} > 0 )); then
    if ! run "${env_python}" -m pip uninstall -y "${replaced[@]}"; then
      err "cannot uninstall ${replaced[*]}"
      exit "${EXIT_INSTALL}"
    fi
  fi
  local -a no_deps=()
  if [[ "${TRT_RTX_OVERRIDE}" == *.whl ]]; then
    no_deps=(--no-deps)
  fi
  # pip may report that other packages want another TensorRT-RTX version.
  # That is expected for an override and is left in the log.
  if ! run "${env_python}" -m pip install --no-index \
    --find-links "${WHEELHOUSE}" "${no_deps[@]}" "${TRT_RTX_OVERRIDE}"; then
    err "cannot install the override ${TRT_RTX_OVERRIDE}"
    exit "${EXIT_INSTALL}"
  fi
}

# Records what is installed, then probes it; returns env_report's status.
record_and_probe() {
  local env_python="${ENV_DIR}/bin/python"
  local launcher="${ENV_DIR}/bin/t2i_python"
  if [[ -n "${NATIVE_LIB_DIR}" ]]; then
    run write_launcher "${launcher}" "${env_python}" "${NATIVE_LIB_DIR}"
  else
    run write_launcher "${launcher}" "${env_python}"
  fi
  local pip_check_status=0
  run_to_file "${ENV_DIR}/pip_check.txt" "${env_python}" -m pip check \
    || pip_check_status=$?
  echo "# pip check exit status: ${pip_check_status} (recorded, not fatal)"
  run_to_file "${ENV_DIR}/pip_freeze.txt" "${env_python}" -m pip freeze || true
  local -a report=("${launcher}" "${SCRIPT_DIR}/env_report.py"
    --out "${ENV_DIR}/t2i_env.json" --env_name "${ENV_NAME}"
    --pip_check_file "${ENV_DIR}/pip_check.txt")
  if (( ! REQUIRE_CUDA )); then
    report+=(--no_require_cuda)
  fi
  run "${report[@]}"
}

main() {
  parse_args "$@"
  check_inputs
  if (( ! DRY_RUN )); then
    mkdir -p -- "${ENV_DIR}"
    trap finish_log EXIT
    start_log "${ENV_DIR}/setup.log"
  fi
  echo "# setup_env.sh: environment ${ENV_NAME} in ${ENV_DIR}"
  describe_machine
  create_environment
  install_packages
  local status=0
  record_and_probe || status=$?
  echo "# env_report.py exit status: ${status}"
  exit "${status}"
}

main "$@"
