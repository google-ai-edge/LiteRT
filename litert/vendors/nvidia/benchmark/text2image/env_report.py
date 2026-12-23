#!/usr/bin/env python3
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
"""Reports whether a Python environment can run the text2image benchmark.

  env_report.py --out FILE [--env_name NAME] [--pip_check_file FILE]
                [--no_require_cuda] [--probe_timeout_s 180]
                [--python_cmd ARG]...

Each probe imports or exercises one thing the PyTorch side of the benchmark
needs, in its own child interpreter with a timeout, so that a crash inside a
native library fails that probe and not the report. The children are started
as `<python_cmd> -c <code>`; `python_cmd` is the running interpreter unless
--python_cmd names another one.

The `trt_smoke` probe is the only one that proves TensorRT-RTX works on the
GPU: it compiles a two-layer module with torch_tensorrt, checks that the
result holds a TensorRT engine module (a graph that stayed in PyTorch is a
failure), runs it, and reports which libtensorrt_rtx libraries were loaded.
It needs CUDA and is skipped with --no_require_cuda.

Writes a `t2i-env-report/1` JSON file and prints one line per probe,

  ENV_PROBE <name> OK <detail>
  ENV_PROBE <name> FAIL <first line of the error>
  ENV_PROBE <name> SKIP <reason>

followed by `ENV_VERDICT <json>`. The verdict says whether the eager mode
and the torch-tensorrt-rtx modes are usable; nothing is interpreted beyond
that. `trt_usable` is null when the imports passed but `trt_smoke` was
skipped, because imports alone do not prove that an engine builds and runs.

The interpreter's version, path, prefix and package versions are read by one
more child before the probes. If that child fails, those fields are null,
`identity` is listed among the failures and printed as a FAIL line, and the
probes still run.

This file imports nothing but the standard library, so it runs in any
environment as a plain script.

Exit status: 0 every probe that ran passed, 2 usage or --out cannot be
written, 10 a probe or the identity child failed.
"""

import argparse
from collections.abc import Sequence
import dataclasses
import datetime
import json
import math
import os
import platform
import signal
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

SCHEMA = 't2i-env-report/1'
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_PROBE_FAILED = 10

GROUP_EAGER = 'eager'
GROUP_TRT = 'trt'
DETAIL_MARKER = 'PROBE_DETAIL '
TRT_SMOKE = 'trt_smoke'
IDENTITY = 'identity'
PACKAGES = (
    'torch',
    'torch-tensorrt-rtx',
    'tensorrt-rtx',
    'tensorrt-rtx-cu12',
    'tensorrt-rtx-cu13',
    'nvidia-modelopt',
    'diffusers',
    'transformers',
    'huggingface-hub',
    'accelerate',
    'safetensors',
    'numpy',
    'pillow',
)
_STDERR_TAIL_CHARACTERS = 4000
_TRACEBACK_HEADER = 'Traceback (most recent call last):'
# How long to wait for the output of a child that was killed.
_REAP_TIMEOUT_S = 10.0
_PIP_CHECK_CLEAN = 'No broken requirements found'

_IDENTITY_CODE = textwrap.dedent(f"""\
    import importlib.metadata, json, platform, sys
    packages = {{}}
    for name in {PACKAGES!r}:
      try:
        packages[name] = importlib.metadata.version(name)
      except importlib.metadata.PackageNotFoundError:
        packages[name] = None
    print({DETAIL_MARKER!r} + json.dumps({{
        'python': platform.python_version(),
        'executable': sys.executable,
        'prefix': sys.prefix,
        'packages': packages,
    }}))
    """)

_TORCH_CODE = textwrap.dedent("""\
    import json, torch
    available = torch.cuda.is_available()
    detail = {
        'version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'cuda_available': available,
        'device_name': torch.cuda.get_device_name(0) if available else None,
        'capability': (
            list(torch.cuda.get_device_capability(0)) if available else None
        ),
    }
    print(%(marker)r + json.dumps(detail))
    if %(require_cuda)r and not available:
      raise SystemExit('CUDA is not available to torch')
    """)

_TORCH_TENSORRT_CODE = textwrap.dedent("""\
    import json, torch_tensorrt
    features = getattr(torch_tensorrt, 'ENABLED_FEATURES', None)
    feature = getattr(features, 'tensorrt_rtx', None)
    feature = None if feature is None else bool(feature)
    payload = {
        'version': str(torch_tensorrt.__version__),
        'tensorrt_rtx_feature': feature,
    }
    print(%(marker)r + json.dumps(payload))
    if feature is False:
      raise SystemExit('torch_tensorrt was not built for TensorRT-RTX')
    """)

# min_block_size=1 is required: with the default this tiny graph is not
# converted and the probe would prove nothing. Engine modules are recognised
# by class name, like bench_torch.py does, so that the probe does not depend
# on where a torch_tensorrt version keeps the class.
TRT_SMOKE_CODE = textwrap.dedent("""\
    import json, math, torch, torch_tensorrt
    module = (
        torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())
        .eval()
        .cuda()
    )
    x = torch.randn(1, 8).cuda()
    program = torch.export.export(module, (x,))
    compiled = torch_tensorrt.dynamo.compile(
        program,
        inputs=[x],
        min_block_size=1,
        pass_through_build_failures=True,
    )
    engines = sum(
        any(
            c.__name__ in (
                'TorchTensorRTModule',
                'PythonTorchTensorRTModule',
            )
            for c in type(m).__mro__
        )
        for m in compiled.modules()
    )
    if engines < 1:
      raise SystemExit(
          'no TorchTensorRTModule in the compiled result: '
          'the graph stayed in PyTorch'
      )
    difference = (compiled(x) - module(x)).abs().max().item()
    if not math.isfinite(difference):
      raise SystemExit('the compiled module returned non-finite values')
    libraries = sorted({
        line.split(None, 5)[5].strip()
        for line in open('/proc/self/maps')
        if 'tensorrt_rtx' in line and len(line.split(None, 5)) == 6
    })
    print(%(marker)r + json.dumps({
        'max_abs_diff': difference,
        'engine_modules': engines,
        'libraries': libraries,
    }))
    """) % {'marker': DETAIL_MARKER}


@dataclasses.dataclass(frozen=True)
class Probe:
  """One check of the environment.

  Attributes:
    name: Name of the probe.
    code: Python source run with `-c` in a child interpreter. It prints one
      `PROBE_DETAIL <text>` line and fails by raising.
    group: 'eager' if the eager mode needs it, 'trt' if only the
      torch-tensorrt-rtx modes do.
  """

  name: str
  code: str
  group: str


def build_probes(require_cuda: bool) -> Sequence[Probe]:
  """Returns the probes of the benchmark's PyTorch environment.

  Args:
    require_cuda: Whether torch must see a CUDA device. Without it the
      `trt_smoke` probe is left out, because it needs the GPU.
  """
  probes = [
      Probe(
          'torch',
          _TORCH_CODE % {'marker': DETAIL_MARKER, 'require_cuda': require_cuda},
          GROUP_EAGER,
      ),
      Probe(
          'diffusers',
          _import_code('diffusers', 'from diffusers import Flux2KleinPipeline'),
          GROUP_EAGER,
      ),
  ]
  for module in (
      'transformers',
      'accelerate',
      'safetensors',
      'huggingface_hub',
      'numpy',
      'PIL',
  ):
    probes.append(Probe(module, _import_code(module), GROUP_EAGER))
  probes += [
      Probe('tensorrt_rtx', _import_code('tensorrt_rtx'), GROUP_TRT),
      Probe(
          'torch_tensorrt',
          _TORCH_TENSORRT_CODE % {'marker': DETAIL_MARKER},
          GROUP_TRT,
      ),
      Probe(
          'modelopt.torch.quantization',
          _import_code('modelopt', 'import modelopt.torch.quantization'),
          GROUP_TRT,
      ),
  ]
  if require_cuda:
    probes.append(Probe(TRT_SMOKE, TRT_SMOKE_CODE, GROUP_TRT))
  return probes


def run_child(
    python_cmd: Sequence[str], code: str, timeout_s: float
) -> dict[str, Any]:
  """Runs Python source in a child interpreter.

  The child gets its own process group, and on a timeout the whole group is
  killed: an interpreter command may be a launcher that starts the real
  interpreter as its own child.

  Args:
    python_cmd: argv that starts the interpreter.
    code: The source, passed with `-c`.
    timeout_s: The child is killed after this many seconds.

  Returns:
    `ok` (it exited with status 0), `detail` (on success the text of its
    `PROBE_DETAIL` line, parsed as JSON where it is JSON; on failure the
    first line of the error), `returncode` (None after a timeout or if it
    could not be started) and `stderr_tail`.
  """
  try:
    process = subprocess.Popen(
        list(python_cmd) + ['-c', code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors='replace',
        start_new_session=True,
    )
  except OSError as e:
    return {
        'ok': False,
        'detail': f'cannot start {list(python_cmd)}: {e}',
        'returncode': None,
        'stderr_tail': '',
    }
  try:
    stdout, stderr = process.communicate(timeout=timeout_s)
  except subprocess.TimeoutExpired:
    _kill_group(process)
    try:
      _, stderr = process.communicate(timeout=_REAP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
      stderr = ''
    return {
        'ok': False,
        'detail': f'timed out after {timeout_s:g} s',
        'returncode': None,
        'stderr_tail': stderr[-_STDERR_TAIL_CHARACTERS:],
    }
  except BaseException:
    # For example Ctrl-C: do not leave the probe running.
    _kill_group(process)
    raise
  stderr_tail = stderr[-_STDERR_TAIL_CHARACTERS:]
  if process.returncode != 0:
    return {
        'ok': False,
        'detail': _error_line(process.returncode, stderr),
        'returncode': process.returncode,
        'stderr_tail': stderr_tail,
    }
  return {
      'ok': True,
      'detail': _detail(stdout),
      'returncode': 0,
      'stderr_tail': stderr_tail,
  }


def make_report(
    python_cmd: Sequence[str],
    probes: Sequence[Probe],
    env_name: str,
    pip_check_file: str | None,
    require_cuda: bool,
    timeout_s: float,
) -> dict[str, Any]:
  """Probes an environment; prints the probe lines; returns the report.

  Args:
    python_cmd: argv that starts the interpreter of the environment.
    probes: The probes to run.
    env_name: Name of the environment, for the report.
    pip_check_file: File holding the output of `pip check`, or None.
    require_cuda: Whether CUDA was required; without it `trt_smoke` is recorded
      as skipped and the trt verdict stays open.
    timeout_s: Timeout of each child.

  Returns:
    The `t2i-env-report/1` document.
  """
  identity = run_child(python_cmd, _IDENTITY_CODE, timeout_s)
  fields = identity['detail'] if identity['ok'] else {}
  if not isinstance(fields, dict):
    fields = {}
  results: dict[str, dict[str, Any]] = {}
  failures = []
  if not identity['ok'] or not fields:
    identity['ok'] = False
    failures.append(IDENTITY)
    print(f'ENV_PROBE {IDENTITY} FAIL {_text(identity["detail"])}', flush=True)
  for probe in probes:
    result = run_child(python_cmd, probe.code, timeout_s)
    results[probe.name] = result
    outcome = 'OK' if result['ok'] else 'FAIL'
    print(
        f'ENV_PROBE {probe.name} {outcome} {_text(result["detail"])}',
        flush=True,
    )
    if not result['ok']:
      failures.append(probe.name)
  smoke_skipped = not require_cuda and TRT_SMOKE not in results
  if smoke_skipped:
    reason = 'not run: --no_require_cuda'
    results[TRT_SMOKE] = {
        'ok': None,
        'detail': reason,
        'returncode': None,
        'stderr_tail': '',
    }
    print(f'ENV_PROBE {TRT_SMOKE} SKIP {reason}', flush=True)
  groups = {probe.name: probe.group for probe in probes}
  eager_usable = all(
      results[name]['ok']
      for name, group in groups.items()
      if group == GROUP_EAGER
  )
  trt_usable: bool | None = eager_usable and all(
      results[name]['ok']
      for name, group in groups.items()
      if group == GROUP_TRT
  )
  if trt_usable and smoke_skipped:
    # Imports alone do not prove that TensorRT-RTX works on the GPU.
    trt_usable = None
  return {
      'schema': SCHEMA,
      'env_name': env_name,
      'python': fields.get('python'),
      'executable': fields.get('executable'),
      'prefix': fields.get('prefix'),
      'platform': platform.platform(),
      'created_utc': (
          datetime.datetime.now(datetime.timezone.utc).strftime(
              '%Y-%m-%dT%H:%M:%SZ'
          )
      ),
      'python_cmd': list(python_cmd),
      'ld_library_path': os.environ.get('LD_LIBRARY_PATH'),
      'packages': fields.get('packages'),
      'identity': identity,
      'probes': results,
      'pip_check': _read_pip_check(pip_check_file),
      'verdict': {
          'eager_usable': eager_usable,
          'trt_usable': trt_usable,
          'failures': failures,
      },
  }


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('--out', required=True, help='The JSON report to write.')
  parser.add_argument('--env_name', default='unnamed')
  parser.add_argument(
      '--pip_check_file', help='File holding the output of `pip check`.'
  )
  parser.add_argument(
      '--no_require_cuda',
      action='store_true',
      help='Do not require a CUDA device; skips the trt_smoke probe.',
  )
  parser.add_argument('--probe_timeout_s', type=float, default=180.0)
  parser.add_argument(
      '--python_cmd',
      action='append',
      help=(
          'argv of the interpreter to probe, one element per flag; write'
          ' --python_cmd=-X for an element that starts with a dash (default:'
          ' the running interpreter).'
      ),
  )
  args = parser.parse_args(argv)
  if not math.isfinite(args.probe_timeout_s) or args.probe_timeout_s <= 0:
    parser.error('--probe_timeout_s must be positive and finite')
  if not args.python_cmd:
    if not sys.executable:
      parser.error(
          'this interpreter has no executable path to start children with;'
          ' pass --python_cmd'
      )
    args.python_cmd = [sys.executable]
  return args


def main(
    argv: Sequence[str] | None = None, probes: Sequence[Probe] | None = None
) -> int:
  """Probes the environment for a command line.

  Args:
    argv: The arguments; None means `sys.argv[1:]`.
    probes: The probes to run; None means the benchmark's own.

  Returns:
    The exit status.
  """
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  require_cuda = not args.no_require_cuda
  report = make_report(
      python_cmd=args.python_cmd,
      probes=build_probes(require_cuda) if probes is None else probes,
      env_name=args.env_name,
      pip_check_file=args.pip_check_file,
      require_cuda=require_cuda,
      timeout_s=args.probe_timeout_s,
  )
  try:
    _write_json(args.out, report)
  except OSError as e:
    print(f'env_report: cannot write --out {args.out}: {e}', file=sys.stderr)
    return EXIT_USAGE
  print(
      'ENV_VERDICT ' + json.dumps(report['verdict'], allow_nan=False),
      flush=True,
  )
  return EXIT_PROBE_FAILED if report['verdict']['failures'] else EXIT_OK


def _import_code(module: str, statement: str | None = None) -> str:
  """Source that imports a module and prints its version."""
  return (
      f'{statement or "import " + module}\nimport json, {module}\n'
      f'print({DETAIL_MARKER!r} + json.dumps(str(getattr({module},'
      ' "__version__", "imported"))))\n'
  )


def _reject_nonfinite(constant: str) -> Any:
  raise ValueError(f'non-standard JSON constant {constant!r}')


def _detail(stdout: str) -> Any:
  """The payload of the last PROBE_DETAIL line: strict JSON if it parses."""
  payload = ''
  for line in stdout.splitlines():
    if line.startswith(DETAIL_MARKER):
      payload = line[len(DETAIL_MARKER) :]
  try:
    return json.loads(payload, parse_constant=_reject_nonfinite)
  except (json.JSONDecodeError, ValueError):
    return payload


def _kill_group(process: subprocess.Popen[str]) -> None:
  """Kills a child started in its own session, with its descendants."""
  try:
    os.killpg(process.pid, signal.SIGKILL)
  except OSError:
    process.kill()


def _error_line(returncode: int, stderr: str) -> str:
  """The first line of the error a failed child reported.

  After a Python traceback that is the line naming the exception (the first
  line of its message if the message has several). Without a traceback it is
  the last line on stderr, which is where `SystemExit('reason')` and native
  libraries leave their reason; warnings printed earlier are passed over.

  Args:
    returncode: Exit status of the child; negative for a signal.
    stderr: Everything the child wrote to stderr.

  Returns:
    The single-line error summary for the failed child.
  """
  lines = [line.rstrip() for line in stderr.splitlines() if line.strip()]
  error = lines[-1].strip() if lines else ''
  if _TRACEBACK_HEADER in lines:
    start = len(lines) - lines[::-1].index(_TRACEBACK_HEADER)
    unindented = [line for line in lines[start:] if not line[0].isspace()]
    if unindented:
      error = unindented[0]
  if returncode < 0:
    reason = f'killed by signal {-returncode}'
    return f'{reason}: {error}' if error else reason
  return error or f'exited with status {returncode}'


def _text(detail: Any) -> str:
  return (
      detail
      if isinstance(detail, str)
      else json.dumps(detail, sort_keys=True, allow_nan=False)
  )


def _read_pip_check(path: str | None) -> dict[str, Any] | None:
  """Returns the content of a `pip check` output file, or None."""
  if not path:
    return None
  try:
    with open(path, encoding='utf-8', errors='replace') as f:
      lines = f.read().splitlines()
  except OSError as e:
    return {'path': path, 'clean': None, 'lines': [f'cannot read: {e}']}
  return {
      'path': path,
      'clean': any(_PIP_CHECK_CLEAN in line for line in lines),
      'lines': lines,
  }


def _write_json(path: str, document: dict[str, Any]) -> None:
  """Writes JSON through a temporary file in the same directory."""
  directory = os.path.dirname(os.path.abspath(path))
  os.makedirs(directory, exist_ok=True)
  handle, temporary_path = tempfile.mkstemp(dir=directory, suffix='.tmp')
  try:
    with os.fdopen(handle, 'w', encoding='utf-8') as f:
      json.dump(document, f, indent=2, allow_nan=False)
      f.write('\n')
    os.replace(temporary_path, path)
  finally:
    if os.path.exists(temporary_path):
      os.remove(temporary_path)


if __name__ == '__main__':
  sys.exit(main())
