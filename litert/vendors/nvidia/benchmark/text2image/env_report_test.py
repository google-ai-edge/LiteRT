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
"""Tests for env_report.py.

No test needs torch or a GPU. The children are started through
testdata/fake_python.py, which runs `-c CODE` like an interpreter and can be
started under Bazel, which may give no interpreter path. The probes that need
torch or torch_tensorrt run against small stub modules written by the tests;
those stubs offer exactly the calls the probe code makes, so they show that
the probe logic holds together, not that the real libraries accept the calls.
"""

from collections.abc import Sequence
import contextlib
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any
import unittest
from unittest import mock

from litert.vendors.nvidia.benchmark.text2image import env_report
from litert.vendors.nvidia.benchmark.text2image import t2i_testing

_REPORT_KEYS = {
    'schema',
    'env_name',
    'python',
    'executable',
    'prefix',
    'platform',
    'created_utc',
    'python_cmd',
    'ld_library_path',
    'packages',
    'identity',
    'probes',
    'pip_check',
    'verdict',
}
_PROBE_KEYS = {'ok', 'detail', 'returncode', 'stderr_tail'}
_DEFAULT_PROBES = [
    'torch',
    'diffusers',
    'transformers',
    'accelerate',
    'safetensors',
    'huggingface_hub',
    'numpy',
    'PIL',
    'tensorrt_rtx',
    'torch_tensorrt',
    'modelopt.torch.quantization',
    'trt_smoke',
]

_GOOD = env_report.Probe(
    'good', "print('PROBE_DETAIL fine')", env_report.GROUP_EAGER
)
_GOOD_TRT = env_report.Probe(
    'good_trt', "print('PROBE_DETAIL 1.2.3')", env_report.GROUP_TRT
)
_BAD = env_report.Probe(
    'bad', "raise SystemExit('reason one')", env_report.GROUP_EAGER
)
_BAD_TRT = env_report.Probe(
    'bad_trt', "raise SystemExit('no engine')", env_report.GROUP_TRT
)
_KILLER = env_report.Probe(
    'killer',
    'import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n',
    env_report.GROUP_EAGER,
)
_SLOW = env_report.Probe(
    'slow', 'import time\ntime.sleep(60)\n', env_report.GROUP_EAGER
)

# The calls the torch, torch_tensorrt and trt_smoke probes make, and nothing
# else. STUB_* environment variables choose what the stubs report.
_STUB_TORCH = textwrap.dedent("""\
    import os, types

    class Tensor:
      def __init__(self, value):
        self.value = value
      def cuda(self):
        return self
      def __sub__(self, other):
        return Tensor(self.value - other.value)
      def abs(self):
        return Tensor(abs(self.value))
      def max(self):
        return self
      def item(self):
        return self.value

    class Module:
      def __init__(self, *children):
        self.children = children
        self.output = 1.0
      def eval(self):
        return self
      def cuda(self):
        return self
      def modules(self):
        return [self, *self.children]
      def __call__(self, x):
        return Tensor(self.output)

    __version__ = '0.0+stub'
    version = types.SimpleNamespace(cuda='12.6')
    _available = os.environ.get('STUB_CUDA', '1') == '1'
    cuda = types.SimpleNamespace(
        is_available=lambda: _available,
        get_device_name=lambda index: 'Fake GPU 9000',
        get_device_capability=lambda index: (8, 9),
    )
    nn = types.SimpleNamespace(
        Module=Module,
        Sequential=Module,
        Linear=lambda *sizes: Module(),
        ReLU=Module,
    )
    randn = lambda *shape: Tensor(0.0)
    export = types.SimpleNamespace(
        export=lambda module, args: ('program', module)
    )
    """)

_STUB_TORCH_TENSORRT = textwrap.dedent("""\
    import json, os, types
    import torch

    __version__ = '0.0+stub'
    ENABLED_FEATURES = types.SimpleNamespace(
        tensorrt_rtx=os.environ.get('STUB_RTX_FEATURE', '1') == '1'
    )

    class TorchTensorRTModule(torch.Module):
      pass

    # Inherits from torch.Module (not TorchTensorRTModule), as in
    # pytorch/TensorRT.
    class PythonTorchTensorRTModule(torch.Module):
      pass

    def _compile(program, inputs, **kwargs):
      with open(os.environ['STUB_COMPILE_LOG'], 'w') as f:
        json.dump({'inputs': len(inputs), 'kwargs': kwargs}, f)
      engine_class = (
          PythonTorchTensorRTModule
          if os.environ.get('STUB_PYTHON_RUNTIME')
          else TorchTensorRTModule
      )
      engine_count = int(os.environ.get('STUB_ENGINES', '1'))
      compiled = torch.Module(*[engine_class() for _ in range(engine_count)])
      compiled.output = float(os.environ.get('STUB_OUTPUT', '1.25'))
      return compiled

    dynamo = types.SimpleNamespace(compile=_compile)
    """)


def _process_gone(pid: int) -> bool:
  """Whether a process has ended (a zombie nobody reaped counts as ended)."""
  try:
    with open(f'/proc/{pid}/stat', encoding='utf-8') as f:
      state = f.read().rpartition(')')[2].split()[0]
  except OSError:
    return True
  return state == 'Z'


class EnvReportTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.tmp = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    self.python_cmd = t2i_testing.program_argv('fake_python')
    # The first call may start a process of its own (uname); the result is
    # cached, so that tests which watch subprocess.Popen see only children of
    # env_report.
    platform.platform()
    # A directory that does not exist yet and has a space in its name.
    self.out = os.path.join(self.tmp, 'env out', 't2i_env.json')

  def run_main(
      self,
      probes: Sequence[env_report.Probe] | None,
      extra: Sequence[str] = (),
      python_cmd: Sequence[str] | None = None,
  ) -> tuple[int, list[str], str]:
    """Runs main(); returns its status, its stdout lines and its stderr."""
    command = self.python_cmd if python_cmd is None else python_cmd
    argv = ['--out', self.out]
    argv += [f'--python_cmd={argument}' for argument in command]
    argv += list(extra)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = env_report.main(argv, probes=probes)
    return status, stdout.getvalue().splitlines(), stderr.getvalue()

  def load_report(self) -> dict[str, Any]:
    with open(self.out, encoding='utf-8') as f:
      return json.load(f)

  def write_stubs(self, **settings: str) -> str:
    """Writes the stub modules; children import them. Returns the log path."""
    stubs = os.path.join(self.tmp, 'stubs')
    os.makedirs(stubs, exist_ok=True)
    with open(os.path.join(stubs, 'torch.py'), 'w', encoding='utf-8') as f:
      f.write(_STUB_TORCH)
    path = os.path.join(stubs, 'torch_tensorrt.py')
    with open(path, 'w', encoding='utf-8') as f:
      f.write(_STUB_TORCH_TENSORRT)
    compile_log = os.path.join(self.tmp, 'compile_log.json')
    environment = {
        'FAKE_PYTHON_PATH': stubs,
        'STUB_COMPILE_LOG': compile_log,
        **settings,
    }
    patcher = mock.patch.dict(os.environ, environment)
    patcher.start()
    self.addCleanup(patcher.stop)
    return compile_log

  def assertLen(self, container: Sequence[Any], length: int) -> None:
    if len(container) != length:
      self.fail(
          f'expected length {length}, got {len(container)}: {container!r}'
      )

  def default_probe(self, name: str, require_cuda: bool = True):
    probes = env_report.build_probes(require_cuda)
    return next(probe for probe in probes if probe.name == name)

  # E1

  def test_killed_and_hung_probes_fail_and_report_is_written(self):
    started = time.monotonic()
    status, lines, _ = self.run_main(
        [_KILLER, _SLOW, _GOOD], extra=['--probe_timeout_s', '5']
    )
    elapsed_s = time.monotonic() - started

    self.assertEqual(env_report.EXIT_PROBE_FAILED, status)
    self.assertLess(elapsed_s, 45, 'the hung probe was not cut off')
    report = self.load_report()
    killer = report['probes']['killer']
    self.assertIs(False, killer['ok'])
    self.assertEqual(-9, killer['returncode'])
    self.assertEqual('killed by signal 9', killer['detail'])
    slow = report['probes']['slow']
    self.assertIs(False, slow['ok'])
    self.assertIsNone(slow['returncode'])
    self.assertEqual('timed out after 5 s', slow['detail'])
    self.assertIs(True, report['probes']['good']['ok'])
    self.assertEqual(['killer', 'slow'], report['verdict']['failures'])
    self.assertIn('ENV_PROBE killer FAIL killed by signal 9', lines)
    self.assertIn('ENV_PROBE slow FAIL timed out after 5 s', lines)
    self.assertIn('ENV_PROBE good OK fine', lines)

  def test_timeout_kills_the_interpreter_behind_a_launcher(self):
    # The launcher starts the interpreter as its own child, as a wrapper
    # script without `exec` would. Killing only the launcher would leave the
    # probe running and holding the pipes.
    pid_file = os.path.join(self.tmp, 'pid')
    code = (
        'import os, time\n'
        f'open({pid_file!r}, "w").write(str(os.getpid()))\n'
        'time.sleep(60)\n'
    )
    launcher = ['/bin/sh', '-c', '"$@"\nexit $?', 'launcher', *self.python_cmd]

    started = time.monotonic()
    result = env_report.run_child(launcher, code, timeout_s=5)
    elapsed_s = time.monotonic() - started

    self.assertIs(False, result['ok'])
    self.assertEqual('timed out after 5 s', result['detail'])
    self.assertLess(elapsed_s, 12)
    with open(pid_file, encoding='utf-8') as f:
      pid = int(f.read())
    deadline = time.monotonic() + 5
    while not _process_gone(pid) and time.monotonic() < deadline:
      time.sleep(0.05)
    self.assertTrue(_process_gone(pid), f'the probe (pid {pid}) is still alive')

  def test_interpreter_that_cannot_be_started(self):
    missing = os.path.join(self.tmp, 'no such python')

    status, lines, _ = self.run_main([_GOOD], python_cmd=[missing])

    self.assertEqual(env_report.EXIT_PROBE_FAILED, status)
    report = self.load_report()
    self.assertIs(False, report['probes']['good']['ok'])
    self.assertIsNone(report['probes']['good']['returncode'])
    self.assertIn('cannot start', report['probes']['good']['detail'])
    self.assertIn(missing, report['probes']['good']['detail'])
    self.assertEqual(['identity', 'good'], report['verdict']['failures'])
    self.assertEqual(2, sum(line.startswith('ENV_PROBE ') for line in lines))

  # E2

  def test_exit_status_0_when_all_probes_pass(self):
    status, _, _ = self.run_main([_GOOD, _GOOD_TRT])

    self.assertEqual(0, status)
    self.assertEqual(
        {'eager_usable': True, 'trt_usable': True, 'failures': []},
        self.load_report()['verdict'],
    )

  def test_exit_status_10_when_a_probe_fails(self):
    status, lines, _ = self.run_main([_GOOD, _BAD])

    self.assertEqual(10, status)
    report = self.load_report()
    self.assertEqual(['bad'], report['verdict']['failures'])
    self.assertEqual(1, report['probes']['bad']['returncode'])
    self.assertEqual('reason one', report['probes']['bad']['detail'])
    self.assertIn('ENV_PROBE bad FAIL reason one', lines)

  def test_error_line_is_the_first_line_of_the_exception(self):
    probes = [
        env_report.Probe(
            'two_lines',
            'import sys\n'
            'print("UserWarning: something unrelated", file=sys.stderr)\n'
            'raise ValueError("first line\\nsecond line")\n',
            env_report.GROUP_EAGER,
        ),
        env_report.Probe(
            'chained',
            'try:\n'
            '  raise KeyError("inner")\n'
            'except KeyError:\n'
            '  raise ImportError("libfake.so.1: cannot open shared object")\n',
            env_report.GROUP_EAGER,
        ),
        env_report.Probe(
            'silent', 'import os\nos._exit(3)\n', env_report.GROUP_EAGER
        ),
    ]

    self.run_main(probes)

    report = self.load_report()['probes']
    self.assertEqual('ValueError: first line', report['two_lines']['detail'])
    self.assertEqual(
        'ImportError: libfake.so.1: cannot open shared object',
        report['chained']['detail'],
    )
    self.assertEqual('exited with status 3', report['silent']['detail'])
    self.assertIn('second line', report['two_lines']['stderr_tail'])
    self.assertIn('KeyError', report['chained']['stderr_tail'])

  def test_unwritable_out_exits_2(self):
    blocker = os.path.join(self.tmp, 'a file')
    with open(blocker, 'w', encoding='utf-8'):
      pass
    self.out = os.path.join(blocker, 't2i_env.json')

    status, _, stderr = self.run_main([_GOOD])

    self.assertEqual(env_report.EXIT_USAGE, status)
    self.assertIn('cannot write --out', stderr)

  # E3

  def test_report_keys_and_stdout_lines(self):
    probes = [
        _GOOD,
        env_report.Probe(
            'structured',
            'import json\n'
            'print("some library banner")\n'
            'print("PROBE_DETAIL " + json.dumps({"version": "1.2", "n": 3}))\n',
            env_report.GROUP_EAGER,
        ),
        _BAD_TRT,
    ]

    status, lines, _ = self.run_main(probes, extra=['--env_name', 'ea'])

    self.assertEqual(10, status)
    report = self.load_report()
    self.assertEqual(_REPORT_KEYS, set(report))
    self.assertEqual('t2i-env-report/1', report['schema'])
    self.assertEqual('ea', report['env_name'])
    # fake_python runs on the interpreter this test runs on.
    self.assertEqual(platform.python_version(), report['python'])
    self.assertIsInstance(report['prefix'], str)
    self.assertEqual(set(env_report.PACKAGES), set(report['packages']))
    self.assertEqual(platform.platform(), report['platform'])
    self.assertRegex(
        report['created_utc'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$'
    )
    self.assertEqual(
        os.environ.get('LD_LIBRARY_PATH'), report['ld_library_path']
    )
    self.assertEqual(self.python_cmd, report['python_cmd'])
    self.assertIsNone(report['pip_check'])
    self.assertIs(True, report['identity']['ok'])
    self.assertEqual(['good', 'structured', 'bad_trt'], list(report['probes']))
    for name, probe in report['probes'].items():
      self.assertEqual(_PROBE_KEYS, set(probe), name)
    self.assertEqual(
        {'version': '1.2', 'n': 3}, report['probes']['structured']['detail']
    )
    self.assertEqual(
        {'eager_usable', 'trt_usable', 'failures'}, set(report['verdict'])
    )

    self.assertEqual(
        [
            'ENV_PROBE good OK fine',
            'ENV_PROBE structured OK {"n": 3, "version": "1.2"}',
            'ENV_PROBE bad_trt FAIL no engine',
        ],
        [line for line in lines if line.startswith('ENV_PROBE ')],
    )
    verdict_lines = [line for line in lines if line.startswith('ENV_VERDICT ')]
    self.assertLen(verdict_lines, 1)
    self.assertEqual(verdict_lines[0], lines[-1])
    self.assertEqual(
        report['verdict'], json.loads(verdict_lines[0].split(' ', 1)[1])
    )

  def test_pip_check_file_is_copied_into_the_report(self):
    clean = os.path.join(self.tmp, 'pip_check_clean.txt')
    broken = os.path.join(self.tmp, 'pip_check_broken.txt')
    missing = os.path.join(self.tmp, 'pip_check_missing.txt')
    with open(clean, 'w', encoding='utf-8') as f:
      f.write('No broken requirements found.\n')
    with open(broken, 'w', encoding='utf-8') as f:
      f.write(
          'torch-tensorrt-rtx 2.14.0 has requirement tensorrt-rtx<1.7, but'
          ' you have tensorrt-rtx 1.8.1.40.\n'
      )

    self.run_main([_GOOD], extra=['--pip_check_file', clean])
    self.assertEqual(
        {
            'path': clean,
            'clean': True,
            'lines': ['No broken requirements found.'],
        },
        self.load_report()['pip_check'],
    )

    status, _, _ = self.run_main([_GOOD], extra=['--pip_check_file', broken])
    pip_check = self.load_report()['pip_check']
    self.assertIs(False, pip_check['clean'])
    self.assertIn('tensorrt-rtx 1.8.1.40', pip_check['lines'][0])
    # A dependency conflict is recorded, not judged: the ea environment has
    # one by construction.
    self.assertEqual(0, status)

    self.run_main([_GOOD], extra=['--pip_check_file', missing])
    pip_check = self.load_report()['pip_check']
    self.assertIsNone(pip_check['clean'])
    self.assertIn('cannot read', pip_check['lines'][0])

  # E4

  def test_trt_smoke_code_forces_conversion_and_surfaces_build_failures(self):
    self.assertIn('min_block_size=1', env_report.TRT_SMOKE_CODE)
    self.assertIn('pass_through_build_failures=True', env_report.TRT_SMOKE_CODE)
    self.assertIn('TorchTensorRTModule', env_report.TRT_SMOKE_CODE)
    self.assertIn('/proc/self/maps', env_report.TRT_SMOKE_CODE)
    smoke = self.default_probe('trt_smoke')
    self.assertEqual(env_report.TRT_SMOKE_CODE, smoke.code)
    self.assertEqual(env_report.GROUP_TRT, smoke.group)

  def test_default_probe_table(self):
    with_cuda = env_report.build_probes(require_cuda=True)
    without_cuda = env_report.build_probes(require_cuda=False)

    self.assertEqual(_DEFAULT_PROBES, [probe.name for probe in with_cuda])
    self.assertEqual(
        _DEFAULT_PROBES[:-1], [probe.name for probe in without_cuda]
    )
    for probe in (*with_cuda, *without_cuda):
      compile(probe.code, probe.name, 'exec')  # Raises on a syntax error.
    groups = {probe.name: probe.group for probe in with_cuda}
    trt_only = {
        'tensorrt_rtx',
        'torch_tensorrt',
        'modelopt.torch.quantization',
        'trt_smoke',
    }
    self.assertEqual(
        trt_only,
        {
            name
            for name, group in groups.items()
            if group == env_report.GROUP_TRT
        },
    )
    self.assertIn('Flux2KleinPipeline', self.default_probe('diffusers').code)

  def test_trt_smoke_skipped_without_cuda(self):
    # The default probe table: the imports fail or pass depending on where
    # the test runs, which does not matter here.
    status, lines, _ = self.run_main(None, extra=['--no_require_cuda'])

    self.assertIn(status, (0, 10))
    report = self.load_report()
    self.assertEqual(_DEFAULT_PROBES, list(report['probes']))
    self.assertEqual(
        {
            'ok': None,
            'detail': 'not run: --no_require_cuda',
            'returncode': None,
            'stderr_tail': '',
        },
        report['probes']['trt_smoke'],
    )
    self.assertNotIn('trt_smoke', report['verdict']['failures'])
    self.assertIn('ENV_PROBE trt_smoke SKIP not run: --no_require_cuda', lines)
    self.assertLen(
        [line for line in lines if line.startswith('ENV_PROBE ')],
        len(_DEFAULT_PROBES),
    )

  def test_trt_verdict_stays_open_when_smoke_is_skipped(self):
    status, _, _ = self.run_main(
        [_GOOD, _GOOD_TRT], extra=['--no_require_cuda']
    )

    self.assertEqual(0, status)
    verdict = self.load_report()['verdict']
    self.assertIs(True, verdict['eager_usable'])
    self.assertIsNone(verdict['trt_usable'])
    self.assertEqual([], verdict['failures'])

  def test_failing_trt_smoke_leaves_eager_usable(self):
    smoke = env_report.Probe(
        'trt_smoke',
        "raise SystemExit('engine build failed')",
        env_report.GROUP_TRT,
    )

    status, _, _ = self.run_main([_GOOD, _GOOD_TRT, smoke])

    self.assertEqual(10, status)
    self.assertEqual(
        {'eager_usable': True, 'trt_usable': False, 'failures': ['trt_smoke']},
        self.load_report()['verdict'],
    )

  def test_failing_eager_probe_makes_both_unusable(self):
    self.run_main([_BAD, _GOOD_TRT])

    self.assertEqual(
        {'eager_usable': False, 'trt_usable': False, 'failures': ['bad']},
        self.load_report()['verdict'],
    )

  def test_trt_smoke_against_stub_with_an_engine(self):
    compile_log = self.write_stubs(STUB_ENGINES='1', STUB_OUTPUT='1.25')

    status, _, _ = self.run_main([self.default_probe('trt_smoke')])

    report = self.load_report()
    self.assertEqual(0, status, report['probes']['trt_smoke'])
    # The stub module returns 1.0, the stub engine 1.25.
    self.assertEqual(
        {'max_abs_diff': 0.25, 'engine_modules': 1, 'libraries': []},
        report['probes']['trt_smoke']['detail'],
    )
    self.assertIs(True, report['verdict']['trt_usable'])
    with open(compile_log, encoding='utf-8') as f:
      call = json.load(f)
    self.assertEqual(
        {
            'inputs': 1,
            'kwargs': {
                'min_block_size': 1,
                'pass_through_build_failures': True,
            },
        },
        call,
    )

  def test_trt_smoke_counts_the_python_runtime_engine_class(self):
    self.write_stubs(STUB_ENGINES='2', STUB_PYTHON_RUNTIME='1')

    status, _, _ = self.run_main([self.default_probe('trt_smoke')])

    self.assertEqual(0, status)
    detail = self.load_report()['probes']['trt_smoke']['detail']
    self.assertEqual(2, detail['engine_modules'])

  def test_trt_smoke_fails_when_the_graph_stayed_in_pytorch(self):
    self.write_stubs(STUB_ENGINES='0')

    status, lines, _ = self.run_main([_GOOD, self.default_probe('trt_smoke')])

    self.assertEqual(10, status)
    report = self.load_report()
    self.assertIs(False, report['probes']['trt_smoke']['ok'])
    self.assertIn(
        'no TorchTensorRTModule', report['probes']['trt_smoke']['detail']
    )
    self.assertEqual(
        {'eager_usable': True, 'trt_usable': False, 'failures': ['trt_smoke']},
        report['verdict'],
    )
    self.assertTrue(
        any(
            line.startswith('ENV_PROBE trt_smoke FAIL no TorchTensorRTModule')
            for line in lines
        ),
        lines,
    )

  def test_trt_smoke_fails_on_non_finite_output(self):
    self.write_stubs(STUB_OUTPUT='nan')

    status, _, _ = self.run_main([self.default_probe('trt_smoke')])

    self.assertEqual(10, status)
    self.assertIn(
        'non-finite', self.load_report()['probes']['trt_smoke']['detail']
    )

  def test_torch_probe_requires_cuda_unless_told_otherwise(self):
    self.write_stubs(STUB_CUDA='0')

    status, _, _ = self.run_main([self.default_probe('torch')])
    self.assertEqual(10, status)
    self.assertEqual(
        'CUDA is not available to torch',
        self.load_report()['probes']['torch']['detail'],
    )

    status, _, _ = self.run_main(
        [self.default_probe('torch', require_cuda=False)],
        extra=['--no_require_cuda'],
    )
    self.assertEqual(0, status)
    self.assertEqual(
        {
            'version': '0.0+stub',
            'cuda_version': '12.6',
            'cuda_available': False,
            'device_name': None,
            'capability': None,
        },
        self.load_report()['probes']['torch']['detail'],
    )

  def test_torch_probe_reports_the_device(self):
    self.write_stubs(STUB_CUDA='1')

    status, _, _ = self.run_main([self.default_probe('torch')])

    self.assertEqual(0, status)
    self.assertEqual(
        {
            'version': '0.0+stub',
            'cuda_version': '12.6',
            'cuda_available': True,
            'device_name': 'Fake GPU 9000',
            'capability': [8, 9],
        },
        self.load_report()['probes']['torch']['detail'],
    )

  def test_torch_tensorrt_probe_needs_the_rtx_feature(self):
    self.write_stubs(STUB_RTX_FEATURE='1')
    status, _, _ = self.run_main([self.default_probe('torch_tensorrt')])
    self.assertEqual(0, status)
    self.assertEqual(
        {'version': '0.0+stub', 'tensorrt_rtx_feature': True},
        self.load_report()['probes']['torch_tensorrt']['detail'],
    )

    self.write_stubs(STUB_RTX_FEATURE='0')
    status, _, _ = self.run_main([self.default_probe('torch_tensorrt')])
    self.assertEqual(10, status)
    self.assertIn(
        'not built for TensorRT-RTX',
        self.load_report()['probes']['torch_tensorrt']['detail'],
    )

  # E5

  def test_no_python_cmd_and_no_executable_exits_2(self):
    stderr = io.StringIO()
    with mock.patch.object(sys, 'executable', None):
      with contextlib.redirect_stderr(stderr):
        status = env_report.main(['--out', self.out], probes=[_GOOD])

    self.assertEqual(2, status)
    self.assertIn('--python_cmd', stderr.getvalue())
    self.assertFalse(os.path.exists(self.out))

  def test_every_child_argv_starts_with_python_cmd(self):
    command = [*self.python_cmd, 'ignored argument', '-B']
    real_popen = subprocess.Popen
    with mock.patch.object(
        env_report.subprocess, 'Popen', side_effect=real_popen
    ) as popen:
      status, _, _ = self.run_main([_GOOD, _BAD, _GOOD_TRT], python_cmd=command)

    self.assertEqual(10, status)
    # The identity child and one child per probe.
    self.assertEqual(4, popen.call_count)
    for call in popen.call_args_list:
      argv = call.args[0]
      self.assertEqual(command, argv[: len(command)])
      self.assertEqual('-c', argv[len(command)])
      self.assertLen(argv, len(command) + 2)
    self.assertEqual(
        [_GOOD.code, _BAD.code, _GOOD_TRT.code],
        [call.args[0][-1] for call in popen.call_args_list[1:]],
    )
    self.assertEqual(command, self.load_report()['python_cmd'])

  def test_default_python_cmd_is_the_running_interpreter(self):
    # A stand-in for sys.executable that works under Bazel too.
    interpreter = os.path.join(self.tmp, 'python stand-in')
    with open(interpreter, 'w', encoding='utf-8') as f:
      f.write(f'#!/bin/sh\nexec {shlex.join(self.python_cmd)} "$@"\n')
    os.chmod(interpreter, 0o755)
    real_popen = subprocess.Popen
    stdout = io.StringIO()
    with mock.patch.object(sys, 'executable', interpreter):
      with mock.patch.object(
          env_report.subprocess, 'Popen', side_effect=real_popen
      ) as popen:
        with contextlib.redirect_stdout(stdout):
          status = env_report.main(['--out', self.out], probes=[_GOOD])

    self.assertEqual(0, status, stdout.getvalue())
    self.assertEqual(2, popen.call_count)
    for call in popen.call_args_list:
      self.assertEqual([interpreter, '-c'], call.args[0][:2])
    self.assertEqual([interpreter], self.load_report()['python_cmd'])

  def test_failing_identity_child_leaves_identity_fields_null(self):
    # fake_python refuses the identity code, which is the only code that
    # reads importlib.metadata.
    with mock.patch.dict(
        os.environ, {'FAKE_PYTHON_FAIL_MARKER': 'importlib.metadata'}
    ):
      status, lines, _ = self.run_main([_GOOD, _GOOD_TRT])

    self.assertEqual(10, status)
    report = self.load_report()
    for field in ('python', 'executable', 'prefix', 'packages'):
      self.assertIsNone(report[field], field)
    self.assertIs(False, report['identity']['ok'])
    self.assertEqual(7, report['identity']['returncode'])
    self.assertEqual(['identity'], report['verdict']['failures'])
    # The probes still ran, and they decide what is usable.
    self.assertIs(True, report['probes']['good']['ok'])
    self.assertIs(True, report['verdict']['eager_usable'])
    self.assertTrue(
        any(
            re.match(r'ENV_PROBE identity FAIL .*importlib\.metadata', line)
            for line in lines
        ),
        lines,
    )

  def test_bad_timeout_exits_2(self):
    for bad in ('0', '-1', 'nan', 'inf', '-inf'):
      with self.subTest(timeout=bad):
        status, _, stderr = self.run_main(
            [_GOOD], extra=['--probe_timeout_s', bad]
        )
        self.assertEqual(2, status, stderr)
        self.assertIn('--probe_timeout_s', stderr)
        self.assertFalse(os.path.exists(self.out))

  def test_two_component_and_nonfinite_versions_stay_exact_strings(self):
    stubs = os.path.join(self.tmp, 'version_stubs')
    os.makedirs(stubs)
    versions = {
        'PIL': '11.10',
        'numpy': '2.10',
        'tensorrt_rtx': '1.0',
        'safetensors': '0.30',
        'accelerate': 'NaN',
    }
    for name, version in versions.items():
      with open(os.path.join(stubs, f'{name}.py'), 'w', encoding='utf-8') as f:
        f.write(f'__version__ = {version!r}\n')
    with mock.patch.dict(os.environ, {'FAKE_PYTHON_PATH': stubs}):
      status, _, _ = self.run_main(
          [self.default_probe(name) for name in versions]
      )

    self.assertEqual(0, status)
    with open(self.out, encoding='utf-8') as f:
      raw = f.read()

    def reject(constant: str):
      raise AssertionError(f'non-standard JSON constant {constant!r} in {raw}')

    report = json.loads(raw, parse_constant=reject)
    for name, expected in versions.items():
      actual = report['probes'][name]['detail']
      self.assertIsInstance(actual, str, name)
      self.assertEqual(expected, actual, name)

  def test_nonfinite_probe_detail_still_writes_strict_json(self):
    probes = [
        env_report.Probe(
            'nan_bare', "print('PROBE_DETAIL NaN')", env_report.GROUP_EAGER
        ),
        env_report.Probe(
            'inf_bare',
            "print('PROBE_DETAIL Infinity')",
            env_report.GROUP_EAGER,
        ),
        env_report.Probe(
            'nan_obj',
            'print(\'PROBE_DETAIL {"x": NaN}\')',
            env_report.GROUP_EAGER,
        ),
    ]
    status, _, _ = self.run_main(probes)
    self.assertEqual(0, status)
    with open(self.out, encoding='utf-8') as f:
      raw = f.read()

    def reject(constant: str):
      raise AssertionError(f'non-standard JSON constant {constant!r} in {raw}')

    report = json.loads(raw, parse_constant=reject)
    self.assertEqual('NaN', report['probes']['nan_bare']['detail'])
    self.assertEqual('Infinity', report['probes']['inf_bare']['detail'])
    self.assertEqual('{"x": NaN}', report['probes']['nan_obj']['detail'])


if __name__ == '__main__':
  unittest.main()
