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
"""Tests for setup_env.sh and requirements_ga.txt.

Runs bash on setup_env.sh directly: syntax check (S1), usage and missing-input
checks (S2), dry runs for ga, ea and ga17 with spaces in directory names (S3),
and full non-dry runs driven against a stub interpreter written by the test so
that venv fallback, package overrides, the t2i_python launcher, pip check,
log capture and exit codes are exercised without a wheelhouse or network.
"""

from collections.abc import Callable, Mapping, Sequence
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import textwrap
import unittest

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPT = os.path.join(_PACKAGE_DIR, 'setup_env.sh')
_REQUIREMENTS_GA = os.path.join(_PACKAGE_DIR, 'requirements_ga.txt')
_ENV_REPORT = os.path.join(_PACKAGE_DIR, 'env_report.py')

# A stand-in for python3 that logs every invocation as JSON lines and emulates
# venv, pip, pip-wheel bootstrap and env_report.py under STUB_* env vars.
_STUB_PYTHON = textwrap.dedent(r"""
    #!/bin/bash
    set -euo pipefail
    log="${STUB_LOG:?}"
    {
      printf 'CALL'
      for arg in "$@"; do
        printf '\t%s' "${arg}"
      done
      printf '\n'
    } >> "${log}"

    env_has_pip_marker="$(dirname -- "$0")/.has_pip"

    case "${1:-}" in
      --version)
        echo 'Python 3.12.9 (stub)'
        exit 0
        ;;
      -m)
        case "${2:-}" in
          venv)
            if [[ "${3:-}" == '--without-pip' ]]; then
              target="$4"
              if [[ "${STUB_FAIL_VENV_NO_PIP:-0}" == '1' ]]; then
                echo 'stub: venv --without-pip failed' >&2
                exit 1
              fi
              mkdir -p -- "${target}/bin"
              cp -- "$0" "${target}/bin/python"
              chmod 755 -- "${target}/bin/python"
              rm -f -- "${target}/bin/.has_pip"
              exit 0
            fi
            target="$3"
            if [[ "${STUB_FAIL_VENV:-0}" == '1' ]]; then
              if [[ "${STUB_PARTIAL_VENV:-0}" == '1' ]]; then
                mkdir -p -- "${target}/bin"
                cp -- "$0" "${target}/bin/python"
                chmod 755 -- "${target}/bin/python"
                rm -f -- "${target}/bin/.has_pip"
              fi
              echo 'stub: ensurepip is not available' >&2
              exit 1
            fi
            mkdir -p -- "${target}/bin"
            cp -- "$0" "${target}/bin/python"
            chmod 755 -- "${target}/bin/python"
            touch -- "${target}/bin/.has_pip"
            exit 0
            ;;
          pip)
            if [[ ! -f "${env_has_pip_marker}" ]]; then
              echo 'No module named pip' >&2
              exit 1
            fi
            case "${3:-}" in
              --version)
                echo 'pip 25.0 (stub)'
                exit 0
                ;;
              install)
                if [[ "${STUB_FAIL_INSTALL:-0}" == '1' ]]; then
                  echo 'ERROR: No matching distribution found' >&2
                  exit 1
                fi
                if [[ "${STUB_FAIL_OVERRIDE:-0}" == '1' && " $* " != *' -r '* ]]; then
                  echo 'ERROR: override wheel is incompatible' >&2
                  exit 1
                fi
                echo "PIP_DISABLE_PIP_VERSION_CHECK=${PIP_DISABLE_PIP_VERSION_CHECK:-}" >> "${log}"
                echo 'Successfully installed stub-packages'
                exit 0
                ;;
              list)
                if [[ "${STUB_FAIL_PIP_LIST:-0}" == '1' ]]; then
                  echo 'stub: pip list failed' >&2
                  exit 1
                fi
                printf '%s\n' "${STUB_INSTALLED:-torch==2.14.1+cu126}"
                exit 0
                ;;
              uninstall)
                echo 'Successfully uninstalled requested packages'
                exit 0
                ;;
              check)
                if [[ "${STUB_PIP_CHECK_FAIL:-0}" == '1' ]]; then
                  echo 'torch-tensorrt-rtx 2.14.0 has requirement tensorrt-rtx<1.7, but you have tensorrt-rtx 1.8.1.40.'
                  exit 1
                fi
                echo 'No broken requirements found.'
                exit 0
                ;;
              freeze)
                printf '%s\n' "${STUB_INSTALLED:-torch==2.14.1+cu126}"
                exit 0
                ;;
            esac
            ;;
        esac
        ;;
      */pip)
        if [[ "${STUB_FAIL_BOOTSTRAP:-0}" == '1' ]]; then
          echo 'stub: bootstrap pip failed' >&2
          exit 1
        fi
        touch "${env_has_pip_marker}"
        echo "Bootstrapped pip via $1"
        exit 0
        ;;
      *env_report.py)
        printf 'ENV_REPORT_LD=%s\n' "${LD_LIBRARY_PATH-<unset>}" >> "${log}"
        out=''
        env_name=''
        pip_check=''
        shift
        while (( $# > 0 )); do
          case "$1" in
            --out) out="$2"; shift 2 ;;
            --env_name) env_name="$2"; shift 2 ;;
            --pip_check_file) pip_check="$2"; shift 2 ;;
            *) shift ;;
          esac
        done
        if [[ -n "${out}" ]]; then
          printf '{"schema":"t2i-env-report/1","env_name":"%s","pip_check_path":"%s"}\n' \
            "${env_name}" "${pip_check}" > "${out}"
        fi
        echo 'ENV_VERDICT {"eager_usable": true, "trt_usable": true, "failures": []}'
        exit "${STUB_ENV_REPORT_RC:-0}"
        ;;
    esac
    echo "stub: unexpected argv: $*" >&2
    exit 99
    """).lstrip('\n')


def _printed_commands(stdout: str) -> list[list[str]]:
  """Parses every `+ ...` command line printed by setup_env.sh."""
  commands = []
  for line in stdout.splitlines():
    if line.startswith('+ '):
      commands.append(shlex.split(line[2:]))
  return commands


def _find_command(
    commands: Sequence[Sequence[str]],
    predicate: Callable[[Sequence[str]], bool],
    description: str,
) -> int:
  """Returns the index of the first command matching `predicate`."""
  for index, argv in enumerate(commands):
    if predicate(argv):
      return index
  raise AssertionError(
      f'no printed command matched {description!r} in:\n'
      + '\n'.join('  ' + repr(argv) for argv in commands)
  )


class SetupEnvTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.tmp = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    # Every path has a space so quoting bugs surface in every test.
    self.env_dir = os.path.join(self.tmp, 'env dir', 'venv ga')
    self.wheelhouse = os.path.join(self.tmp, 'wheel house')
    self.sdk_dir = os.path.join(self.tmp, 'sdk dir')
    self.native_lib_dir = os.path.join(self.sdk_dir, 'lib')
    self.wheel_override = os.path.join(
        self.sdk_dir,
        'python',
        'tensorrt_rtx-1.8.1.40-cp312-none-linux_x86_64.whl',
    )
    os.makedirs(self.wheelhouse)
    os.makedirs(self.native_lib_dir)
    os.makedirs(os.path.dirname(self.wheel_override))
    with open(self.wheel_override, 'wb') as f:
      f.write(b'fake wheel')
    self.stub_log = os.path.join(self.tmp, 'stub_calls.log')
    self.stub_python = os.path.join(self.tmp, 'py dir', 'stub python')
    os.makedirs(os.path.dirname(self.stub_python))
    with open(self.stub_python, 'w', encoding='utf-8') as f:
      f.write(_STUB_PYTHON)
    os.chmod(self.stub_python, 0o755)

  def run_script(
      self,
      argv: Sequence[str],
      env: Mapping[str, str] | None = None,
      cwd: str | None = None,
  ) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    merged_env['STUB_LOG'] = self.stub_log
    if env:
      merged_env.update(env)
    return subprocess.run(
        ['bash', _SCRIPT, *argv],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=merged_env,
        cwd=cwd,
        check=False,
    )

  def stub_calls(self) -> list[list[str]]:
    if not os.path.isfile(self.stub_log):
      return []
    calls = []
    with open(self.stub_log, encoding='utf-8') as f:
      for line in f:
        if line.startswith('CALL\t'):
          calls.append(line.rstrip('\n').split('\t')[1:])
    return calls

  def stub_log_lines(self) -> list[str]:
    if not os.path.isfile(self.stub_log):
      return []
    with open(self.stub_log, encoding='utf-8') as f:
      return f.read().splitlines()

  # S1

  def test_bash_syntax_check(self):
    completed = subprocess.run(
        ['bash', '-n', _SCRIPT],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(0, completed.returncode, completed.stderr)
    self.assertTrue(os.access(_SCRIPT, os.X_OK))

  def test_requirements_ga_pins_the_expected_packages(self):
    with open(_REQUIREMENTS_GA, encoding='utf-8') as f:
      lines = [
          line.strip()
          for line in f
          if line.strip() and not line.lstrip().startswith('#')
      ]
    self.assertIn('torch==2.14.1+cu126', lines)
    self.assertIn('torch_tensorrt_rtx==2.14.0+cu126', lines)
    self.assertIn('tensorrt-rtx-cu12==1.6.1.120', lines)

  # S2

  def test_help_and_usage_errors(self):
    for flag in ('--help', '-h'):
      completed = self.run_script([flag])
      self.assertEqual(0, completed.returncode, completed.stderr)
      self.assertIn('--wheelhouse', completed.stdout)
      self.assertIn('--trt_rtx_override', completed.stdout)

    no_args = self.run_script([])
    self.assertEqual(2, no_args.returncode)
    self.assertIn('Usage:', no_args.stderr)

    for bad_argv in (
        ['--env_dir', self.env_dir],
        ['--env_dir', self.env_dir, '--wheelhouse', self.wheelhouse],
        [
            '--env_dir',
            self.env_dir,
            '--wheelhouse',
            self.wheelhouse,
            '--requirements',
            _REQUIREMENTS_GA,
            '--unknown_flag',
        ],
        [
            '--env_dir',
            self.env_dir,
            '--wheelhouse',
            self.wheelhouse,
            '--requirements',
        ],
        [
            '--env_dir',
            self.env_dir,
            '--wheelhouse',
            self.wheelhouse,
            '--requirements',
            _REQUIREMENTS_GA,
            '--env_name',
            '',
        ],
    ):
      with self.subTest(argv=bad_argv):
        completed = self.run_script(bad_argv)
        self.assertEqual(2, completed.returncode, completed.stderr)
        self.assertFalse(os.path.exists(self.env_dir))

  def test_missing_inputs_exit_3(self):
    base = [
        '--env_dir',
        self.env_dir,
        '--wheelhouse',
        self.wheelhouse,
        '--requirements',
        _REQUIREMENTS_GA,
        '--python',
        self.stub_python,
        '--dry_run',
    ]

    cases = [
        (
            'missing wheelhouse',
            [
                '--env_dir',
                self.env_dir,
                '--wheelhouse',
                os.path.join(self.tmp, 'no such wheelhouse'),
                '--requirements',
                _REQUIREMENTS_GA,
                '--python',
                self.stub_python,
                '--dry_run',
            ],
            'wheelhouse',
        ),
        (
            'missing requirements',
            [
                '--env_dir',
                self.env_dir,
                '--wheelhouse',
                self.wheelhouse,
                '--requirements',
                os.path.join(self.tmp, 'no_req.txt'),
                '--python',
                self.stub_python,
                '--dry_run',
            ],
            'requirements',
        ),
        (
            'missing python',
            [
                '--env_dir',
                self.env_dir,
                '--wheelhouse',
                self.wheelhouse,
                '--requirements',
                _REQUIREMENTS_GA,
                '--python',
                os.path.join(self.tmp, 'no_such_python'),
                '--dry_run',
            ],
            'interpreter',
        ),
        (
            'python is a directory',
            [
                '--env_dir',
                self.env_dir,
                '--wheelhouse',
                self.wheelhouse,
                '--requirements',
                _REQUIREMENTS_GA,
                '--python',
                self.wheelhouse,
                '--dry_run',
            ],
            'interpreter',
        ),
        (
            'missing override wheel in real run',
            [
                *base[:-1],
                '--trt_rtx_override',
                os.path.join(self.tmp, 'missing.whl'),
            ],
            'override wheel',
        ),
        (
            'missing native lib dir in real run',
            [
                *base[:-1],
                '--native_lib_dir',
                os.path.join(self.tmp, 'no_lib_dir'),
            ],
            'native library directory',
        ),
    ]
    for label, argv, expected_text in cases:
      with self.subTest(label):
        completed = self.run_script(argv)
        self.assertEqual(3, completed.returncode, completed.stderr)
        self.assertIn(expected_text, completed.stderr)
        self.assertFalse(os.path.exists(self.env_dir))

    # env_dir pointing to a regular file is also exit 3.
    regular_file = os.path.join(self.tmp, 'plain file')
    with open(regular_file, 'w', encoding='utf-8') as f:
      f.write('not a directory\n')
    completed = self.run_script([
        '--env_dir',
        regular_file,
        '--wheelhouse',
        self.wheelhouse,
        '--requirements',
        _REQUIREMENTS_GA,
        '--python',
        self.stub_python,
        '--dry_run',
    ])
    self.assertEqual(3, completed.returncode, completed.stderr)
    self.assertIn('not a directory', completed.stderr)

  # S3

  def test_dry_run_ga_order_quoting_and_no_files_created(self):
    req_copy = os.path.join(self.tmp, 'req dir', 'requirements_ga.txt')
    os.makedirs(os.path.dirname(req_copy))
    shutil.copy(_REQUIREMENTS_GA, req_copy)

    before_entries = sorted(os.listdir(self.tmp))
    completed = self.run_script([
        '--env_dir',
        self.env_dir,
        '--wheelhouse',
        self.wheelhouse,
        '--requirements',
        req_copy,
        '--python',
        self.stub_python,
        '--env_name',
        'ga',
        '--dry_run',
    ])

    self.assertEqual(0, completed.returncode, completed.stderr)
    self.assertFalse(os.path.exists(os.path.dirname(self.env_dir)))
    self.assertEqual(before_entries, sorted(os.listdir(self.tmp)))
    self.assertEqual([], self.stub_calls())

    env_python = os.path.join(self.env_dir, 'bin', 'python')
    launcher = os.path.join(self.env_dir, 'bin', 't2i_python')
    commands = _printed_commands(completed.stdout)

    idx_venv = _find_command(
        commands,
        lambda c: c == [self.stub_python, '-m', 'venv', self.env_dir],
        'venv creation',
    )
    idx_req = _find_command(
        commands,
        lambda c: (
            c == [
                env_python,
                '-m',
                'pip',
                'install',
                '--no-index',
                '--find-links',
                self.wheelhouse,
                '-r',
                req_copy,
            ]
        ),
        'requirements install',
    )
    idx_launcher = _find_command(
        commands,
        lambda c: c == ['write_launcher', launcher, env_python],
        'launcher creation',
    )
    idx_check = _find_command(
        commands,
        lambda c: (
            c == [
                env_python,
                '-m',
                'pip',
                'check',
                '>',
                os.path.join(self.env_dir, 'pip_check.txt'),
            ]
        ),
        'pip check',
    )
    idx_freeze = _find_command(
        commands,
        lambda c: (
            c == [
                env_python,
                '-m',
                'pip',
                'freeze',
                '>',
                os.path.join(self.env_dir, 'pip_freeze.txt'),
            ]
        ),
        'pip freeze',
    )
    idx_report = _find_command(
        commands,
        lambda c: (
            c == [
                launcher,
                _ENV_REPORT,
                '--out',
                os.path.join(self.env_dir, 't2i_env.json'),
                '--env_name',
                'ga',
                '--pip_check_file',
                os.path.join(self.env_dir, 'pip_check.txt'),
            ]
        ),
        'env_report.py',
    )
    self.assertLess(idx_venv, idx_req)
    self.assertLess(idx_req, idx_launcher)
    self.assertLess(idx_launcher, idx_check)
    self.assertLess(idx_check, idx_freeze)
    self.assertLess(idx_freeze, idx_report)
    self.assertFalse(any('uninstall' in c for c in commands))

  def test_dry_run_ea_wheel_override_and_native_lib_dir(self):
    # Also exercise --flag=VALUE form and spaces in every path.
    completed = self.run_script([
        f'--env_dir={self.env_dir}',
        f'--wheelhouse={self.wheelhouse}',
        f'--requirements={_REQUIREMENTS_GA}',
        f'--python={self.stub_python}',
        '--env_name=ea',
        f'--trt_rtx_override={self.wheel_override}',
        f'--native_lib_dir={self.native_lib_dir}',
        '--dry_run',
    ])

    self.assertEqual(0, completed.returncode, completed.stderr)
    self.assertFalse(os.path.exists(self.env_dir))

    env_python = os.path.join(self.env_dir, 'bin', 'python')
    launcher = os.path.join(self.env_dir, 'bin', 't2i_python')
    commands = _printed_commands(completed.stdout)

    idx_venv = _find_command(
        commands,
        lambda c: c == [self.stub_python, '-m', 'venv', self.env_dir],
        'venv creation',
    )
    idx_req = _find_command(
        commands,
        lambda c: (
            c[:7]
            == [
                env_python,
                '-m',
                'pip',
                'install',
                '--no-index',
                '--find-links',
                self.wheelhouse,
            ]
            and '-r' in c
        ),
        'requirements install',
    )
    idx_uninstall = _find_command(
        commands,
        lambda c: (
            c == [
                env_python,
                '-m',
                'pip',
                'uninstall',
                '-y',
                'tensorrt-rtx-cu12',
            ]
        ),
        'tensorrt-rtx uninstall',
    )
    idx_override = _find_command(
        commands,
        lambda c: (
            c == [
                env_python,
                '-m',
                'pip',
                'install',
                '--no-index',
                '--find-links',
                self.wheelhouse,
                '--no-deps',
                self.wheel_override,
            ]
        ),
        'wheel override install with --no-deps',
    )
    idx_launcher = _find_command(
        commands,
        lambda c: (
            c == ['write_launcher', launcher, env_python, self.native_lib_dir]
        ),
        'launcher creation with native_lib_dir',
    )
    idx_check = _find_command(
        commands, lambda c: c[:4] == [env_python, '-m', 'pip', 'check'], 'check'
    )
    idx_report = _find_command(
        commands,
        lambda c: c[0] == launcher and c[1] == _ENV_REPORT and 'ea' in c,
        'env_report.py',
    )
    self.assertLess(idx_venv, idx_req)
    self.assertLess(idx_req, idx_uninstall)
    self.assertLess(idx_uninstall, idx_override)
    self.assertLess(idx_override, idx_launcher)
    self.assertLess(idx_launcher, idx_check)
    self.assertLess(idx_check, idx_report)

  def test_dry_run_ga17_requirement_override_and_no_require_cuda(self):
    req_minimal = os.path.join(self.tmp, 'minimal reqs.txt')
    with open(req_minimal, 'w', encoding='utf-8') as f:
      f.write(
          '# No tensorrt-rtx line here: transitive via torch_tensorrt_rtx.\n'
      )
      f.write('torch==2.14.1+cu126\n')

    completed = self.run_script([
        '--env_dir',
        self.env_dir,
        '--wheelhouse',
        self.wheelhouse,
        '--requirements',
        req_minimal,
        '--python',
        self.stub_python,
        '--env_name',
        'ga17',
        '--trt_rtx_override',
        'tensorrt-rtx-cu12==1.7.1.116',
        '--no_require_cuda',
        '--dry_run',
    ])

    self.assertEqual(0, completed.returncode, completed.stderr)
    self.assertFalse(os.path.exists(self.env_dir))

    env_python = os.path.join(self.env_dir, 'bin', 'python')
    launcher = os.path.join(self.env_dir, 'bin', 't2i_python')
    commands = _printed_commands(completed.stdout)

    idx_venv = _find_command(
        commands,
        lambda c: c == [self.stub_python, '-m', 'venv', self.env_dir],
        'venv creation',
    )
    idx_req = _find_command(
        commands,
        lambda c: '-r' in c and req_minimal in c,
        'requirements install',
    )
    idx_uninstall = _find_command(
        commands,
        lambda c: (
            c[:5] == [env_python, '-m', 'pip', 'uninstall', '-y']
            and 'tensorrt-rtx-cu12' in c[5:]
        ),
        'fallback uninstall when requirements file omits tensorrt-rtx',
    )
    idx_override = _find_command(
        commands,
        lambda c: (
            c == [
                env_python,
                '-m',
                'pip',
                'install',
                '--no-index',
                '--find-links',
                self.wheelhouse,
                'tensorrt-rtx-cu12==1.7.1.116',
            ]
        ),
        'requirement override install without --no-deps',
    )
    idx_launcher = _find_command(
        commands,
        lambda c: c == ['write_launcher', launcher, env_python],
        'launcher creation',
    )
    idx_check = _find_command(
        commands, lambda c: c[:4] == [env_python, '-m', 'pip', 'check'], 'check'
    )
    idx_report = _find_command(
        commands,
        lambda c: (
            c[0] == launcher
            and c[1] == _ENV_REPORT
            and '--no_require_cuda' in c
            and 'ga17' in c
        ),
        'env_report.py with --no_require_cuda',
    )
    self.assertLess(idx_venv, idx_req)
    self.assertLess(idx_req, idx_uninstall)
    self.assertLess(idx_uninstall, idx_override)
    self.assertLess(idx_override, idx_launcher)
    self.assertLess(idx_launcher, idx_check)
    self.assertLess(idx_check, idx_report)

  # Non-dry runs with stub python

  def test_full_ea_run_override_launcher_pip_check_and_exit_10(self):
    # Include a single quote and a space in paths to test POSIX sh quoting.
    tricky_env = os.path.join(self.tmp, "bob's env", 'venv ea')
    tricky_lib = os.path.join(self.tmp, "sdk's dir", 'lib path')
    os.makedirs(tricky_lib)
    installed = '\n'.join([
        'torch==2.14.1+cu126',
        'torch-tensorrt-rtx==2.14.0+cu126',
        'tensorrt-rtx-cu12==1.6.1.120',
        'TensorRT_RTX==1.7.0',
        'tensorrt_rtx_cu13 @ file:///tmp/old.whl',
        'numpy==2.5.5',
    ])

    completed = self.run_script(
        [
            '--env_dir',
            tricky_env,
            '--wheelhouse',
            self.wheelhouse,
            '--requirements',
            _REQUIREMENTS_GA,
            '--python',
            self.stub_python,
            '--env_name',
            'ea',
            '--trt_rtx_override',
            self.wheel_override,
            '--native_lib_dir',
            tricky_lib,
        ],
        env={
            'STUB_INSTALLED': installed,
            'STUB_PIP_CHECK_FAIL': '1',
            'STUB_ENV_REPORT_RC': '10',
            'LD_LIBRARY_PATH': '/existing/cuda/lib',
        },
    )

    # env_report.py's exit status becomes the script's exit status.
    self.assertEqual(10, completed.returncode, completed.stderr)

    calls = self.stub_calls()
    # Uninstall matched every ^tensorrt[-_]rtx distribution case-insensitively,
    # and never touched torch-tensorrt-rtx.
    uninstall_calls = [c for c in calls if c[:3] == ['-m', 'pip', 'uninstall']]
    self.assertEqual(
        [[
            '-m',
            'pip',
            'uninstall',
            '-y',
            'tensorrt-rtx-cu12',
            'TensorRT_RTX',
            'tensorrt_rtx_cu13',
        ]],
        uninstall_calls,
    )
    self.assertIn('PIP_DISABLE_PIP_VERSION_CHECK=1', self.stub_log_lines())
    self.assertIn(
        f'ENV_REPORT_LD={tricky_lib}:/existing/cuda/lib',
        self.stub_log_lines(),
    )

    # Check recorded artifacts and log.
    with open(os.path.join(tricky_env, 'pip_check.txt'), encoding='utf-8') as f:
      self.assertIn('tensorrt-rtx 1.8.1.40', f.read())
    with open(
        os.path.join(tricky_env, 'pip_freeze.txt'), encoding='utf-8'
    ) as f:
      self.assertIn('torch==2.14.1+cu126', f.read())
    with open(os.path.join(tricky_env, 't2i_env.json'), encoding='utf-8') as f:
      report = json.load(f)
    self.assertEqual('ea', report['env_name'])
    self.assertEqual(
        os.path.join(tricky_env, 'pip_check.txt'), report['pip_check_path']
    )
    with open(os.path.join(tricky_env, 'setup.log'), encoding='utf-8') as f:
      log_text = f.read()
    self.assertIn('# pip check exit status: 1 (recorded, not fatal)', log_text)
    self.assertIn('# env_report.py exit status: 10', log_text)

    # Verify the launcher works when LD_LIBRARY_PATH is unset (no trailing ':')
    # and from another working directory.
    launcher = os.path.join(tricky_env, 'bin', 't2i_python')
    clean_env = {k: v for k, v in os.environ.items() if k != 'LD_LIBRARY_PATH'}
    clean_env['STUB_LOG'] = self.stub_log
    check_ld = subprocess.run(
        [launcher, _ENV_REPORT],
        env=clean_env,
        cwd='/',
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(0, check_ld.returncode, check_ld.stderr)
    self.assertIn(f'ENV_REPORT_LD={tricky_lib}', self.stub_log_lines())

  def test_rerun_on_existing_env_skips_venv_and_updates_launcher(self):
    # First run: ea (with native_lib_dir).
    first = self.run_script([
        '--env_dir',
        self.env_dir,
        '--wheelhouse',
        self.wheelhouse,
        '--requirements',
        _REQUIREMENTS_GA,
        '--python',
        self.stub_python,
        '--env_name',
        'ea',
        '--trt_rtx_override',
        self.wheel_override,
        '--native_lib_dir',
        self.native_lib_dir,
    ])
    self.assertEqual(0, first.returncode, first.stderr)
    self.assertEqual(1, sum(c[:2] == ['-m', 'venv'] for c in self.stub_calls()))

    # Second run on the same env_dir: switch to ga (no native_lib_dir).
    os.remove(self.stub_log)
    second = self.run_script(
        [
            '--env_dir',
            self.env_dir,
            '--wheelhouse',
            self.wheelhouse,
            '--requirements',
            _REQUIREMENTS_GA,
            '--python',
            self.stub_python,
            '--env_name',
            'ga',
        ],
        env={'LD_LIBRARY_PATH': '/only/original'},
    )
    self.assertEqual(0, second.returncode, second.stderr)
    calls = self.stub_calls()
    self.assertEqual(0, sum(c[:2] == ['-m', 'venv'] for c in calls))
    self.assertEqual(1, sum(c[:3] == ['-m', 'pip', 'install'] for c in calls))
    self.assertIn('ENV_REPORT_LD=/only/original', self.stub_log_lines())
    with open(
        os.path.join(self.env_dir, 'bin', 't2i_python'), encoding='utf-8'
    ) as f:
      self.assertNotIn('LD_LIBRARY_PATH', f.read())

  def test_venv_without_pip_fallback_and_missing_pip_wheel_exit_4(self):
    # Without a pip-*.whl in wheelhouse: exit 4 even if first venv left a
    # partial directory behind.
    missing_pip = self.run_script(
        [
            '--env_dir',
            self.env_dir,
            '--wheelhouse',
            self.wheelhouse,
            '--requirements',
            _REQUIREMENTS_GA,
            '--python',
            self.stub_python,
        ],
        env={'STUB_FAIL_VENV': '1', 'STUB_PARTIAL_VENV': '1'},
    )
    self.assertEqual(4, missing_pip.returncode, missing_pip.stderr)
    self.assertIn('pip-*.whl', missing_pip.stderr)
    with open(os.path.join(self.env_dir, 'setup.log'), encoding='utf-8') as f:
      self.assertIn('pip-*.whl', f.read())

    # Add a pip wheel and re-run on the partial env: bootstraps pip and passes.
    pip_wheel = os.path.join(self.wheelhouse, 'pip-25.0-py3-none-any.whl')
    with open(pip_wheel, 'wb') as f:
      f.write(b'fake pip wheel')
    os.remove(self.stub_log)
    recovered = self.run_script(
        [
            '--env_dir',
            self.env_dir,
            '--wheelhouse',
            self.wheelhouse,
            '--requirements',
            _REQUIREMENTS_GA,
            '--python',
            self.stub_python,
        ],
        env={'STUB_FAIL_VENV': '1'},
    )
    self.assertEqual(0, recovered.returncode, recovered.stderr)
    calls = self.stub_calls()
    self.assertIn(['-m', 'venv', '--without-pip', self.env_dir], calls)
    self.assertIn(
        [
            f'{pip_wheel}/pip',
            'install',
            '--no-index',
            '--find-links',
            self.wheelhouse,
            'pip',
            'setuptools',
            'wheel',
        ],
        calls,
    )

  def test_install_failures_exit_5(self):
    for label, extra_argv, extra_env in (
        ('requirements install fails', [], {'STUB_FAIL_INSTALL': '1'}),
        (
            'override install fails',
            ['--trt_rtx_override', 'tensorrt-rtx-cu12==1.7.1.116'],
            {'STUB_FAIL_OVERRIDE': '1'},
        ),
        (
            'pip list fails before override',
            ['--trt_rtx_override', 'tensorrt-rtx-cu12==1.7.1.116'],
            {'STUB_FAIL_PIP_LIST': '1'},
        ),
    ):
      with self.subTest(label):
        env_dir = os.path.join(self.tmp, f'fail {label}')
        completed = self.run_script(
            [
                '--env_dir',
                env_dir,
                '--wheelhouse',
                self.wheelhouse,
                '--requirements',
                _REQUIREMENTS_GA,
                '--python',
                self.stub_python,
                *extra_argv,
            ],
            env=extra_env,
        )
        self.assertEqual(5, completed.returncode, completed.stderr)
        with open(os.path.join(env_dir, 'setup.log'), encoding='utf-8') as f:
          self.assertIn('setup_env:', f.read())

  def test_dash_prefixed_relative_env_dir(self):
    workdir = os.path.join(self.tmp, 'work dir')
    os.makedirs(workdir)
    completed = self.run_script(
        [
            '--env_dir=-dash_env',
            f'--wheelhouse={self.wheelhouse}',
            f'--requirements={_REQUIREMENTS_GA}',
            f'--python={self.stub_python}',
        ],
        cwd=workdir,
    )
    self.assertEqual(0, completed.returncode, completed.stderr)
    env_path = os.path.join(workdir, '-dash_env')
    self.assertTrue(os.path.isfile(os.path.join(env_path, 'setup.log')))
    self.assertTrue(os.path.isfile(os.path.join(env_path, 't2i_env.json')))
    self.assertTrue(
        os.access(os.path.join(env_path, 'bin', 't2i_python'), os.X_OK)
    )


if __name__ == '__main__':
  unittest.main()
