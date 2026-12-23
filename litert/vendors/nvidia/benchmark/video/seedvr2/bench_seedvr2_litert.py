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
"""LiteRT side of the SeedVR2 video restoration benchmark.

Runs the LiteRT video runner once for one configuration, has it restore all
clips of the benchmark in that one process, and writes a `v2v-bench-result/1`
result directory from what the runner reports. By default the runner is invoked
from `protocol.DEFAULT_RUNNER_PROFILE` (replaceable via `--runner_profile`):

  <prefix...> <runner> --model_name=seedvr2 --model_path=... --backend=npu
      [--litert_dispatch_lib_dir=...] --cache_dir=<runner_cache_dir>
      --input_video_path=<input_f32.npy> --init_noise_path=<dit_noise_f32.npy>
      --vae_posterior=<mode|sample> [--vae_eps_path=<vae_eps_f32.npy>]
      --num_frames=<T> --height=<H> --width=<W> --steps=<steps> --seed=0
      --num_videos=<N> --output_path=<out_dir>/outputs/clip.npy <extra...>

The runner may print one `OMNI_V2V_CONFIG {json}` line and must print one
`OMNI_V2V_TIMING {json}` line per clip on stdout:

  OMNI_V2V_TIMING {"frames":T,"height":H,"width":W,"steps":1,"seed":i,
                   "init_ms":..,"vae_encode_ms":..,"dit_ms":..,
                   "vae_decode_ms":..,"total_ms":..}

Clip `i` must report seed `i` and use slice `i` of the canonical noise files,
as on the PyTorch side. The timings in the result are the runner's own numbers,
copied; this script measures nothing itself except VRAM (nvidia-smi) and wall
time. The first `--num_warmup` lines are the warm-up clips.

Nothing is dropped silently: a timing line that does not parse or validate,
too few or too many lines, a missing/wrong/truncated/degenerate `.npy` output,
a non-zero exit status or a timeout fails the run. The runner's stdout and
stderr are kept verbatim in runner_stdout.log and runner_stderr.log.

Standard library only for normal 8-bit `.npy` outputs; NumPy is imported lazily
only to convert float32 runner outputs to 8-bit `.npy`.

When run as a program, stdout and stderr of this process are redirected into
<out_dir>/console.log once the run directory exists (--no_capture_console
turns this off), and the last line on the real stdout is

  RESULT <path of result.json> status=<ok|failed> exit=<status>

Exit status: 0 success, 1 internal error, 2 usage, 3 preflight failure,
4 the runner failed before its first valid timing line, 5 failure after it.
"""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import importlib
import json
import logging
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, IO

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import run as run_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import vram as vram_lib

# What the runner and LiteRT's NVIDIA plugin log on stderr. The wording is
# theirs; these patterns are the only place that depends on it.
TENSORRT_RTX_VERSION_PATTERN = re.compile(
    r'NVIDIA TensorRT-RTX runtime version (\S+) \(headers (\S+)\)'
    r' library=(.*\S)'
)
COMPILING_PARTITION_TEXT = 'compiling partition'
ENGINE_BUILD_PATTERN = re.compile(
    r'Engine generation completed in ([0-9]+(?:\.[0-9]+)?) seconds'
)
AOT_PERSISTED_TEXT = 'persisted AOT artifact'
AOT_MAPPED_TEXT = 'mapped TensorRT AOT artifact'
CUDA_GRAPH_PATTERN = re.compile(r'cuda graph', re.IGNORECASE)
MAX_CUDA_GRAPH_LINES = 50

WARNING_INIT_MS_NOT_CONSTANT = 'INIT_MS_NOT_CONSTANT'
WARNING_PIXEL_STATS_UNAVAILABLE = 'PIXEL_STATS_UNAVAILABLE'
WARNING_WARM_RUN_COMPILED_PARTITIONS = 'WARM_RUN_COMPILED_PARTITIONS'
WARNING_GRAPH_NOT_FULLY_ACCELERATED = 'NPU_GRAPH_NOT_FULLY_ACCELERATED'

RUNNER_STDOUT_NAME = 'runner_stdout.log'
RUNNER_STDERR_NAME = 'runner_stderr.log'
RUNNER_ARGV_NAME = 'runner_argv.json'

BATCH = 1
CFG_SCALE = 1.0
DEFAULT_MODEL_NAME = 'seedvr2'
DEFAULT_BACKEND = 'npu'
DEFAULT_TIMEOUT_S = 3600.0
VAE_POSTERIOR_MODE = 'mode'
VAE_POSTERIOR_SAMPLE = 'sample'
VAE_POSTERIORS = (VAE_POSTERIOR_MODE, VAE_POSTERIOR_SAMPLE)
OPTIONAL_TIMING_DURATION_KEYS = ('postprocess_ms', 'write_ms')
LABEL_SECTIONS = ('precision', 'accelerator', 'settings')
# Benchmark deviations shared by the LiteRT driver (SPEC_P1 section 2):
# D1 canonical pre-resized input tensor, D2 canonical noise & deterministic
# posterior, D4 lossless .npy output outside total_ms.
DEVIATIONS = ('D1', 'D2', 'D4')

_MS_PER_S = 1000.0
_READER_JOIN_TIMEOUT_S = 10.0


class UsageError(Exception):
  """A command-line argument or runner profile file is invalid."""


class PreflightError(Exception):
  """An input of the run is missing or wrong; the runner was not started."""


class RunnerError(Exception):
  """The runner failed or its output broke the protocol."""


class DegenerateClipError(Exception):
  """A restored clip is flat."""


def parse_timing_line(line: str) -> dict[str, Any] | None:
  """Extracts the timing object of an `OMNI_V2V_TIMING` line.

  Args:
    line: One line of the runner's stdout.

  Returns:
    The parsed JSON object, or None if the line is not a timing line.

  Raises:
    ValueError: If the line is a timing line whose payload is not a JSON
      object.
  """
  return protocol.parse_marker_line(line, protocol.TIMING_MARKER)


def parse_config_line(line: str) -> dict[str, Any] | None:
  """Extracts the object of an `OMNI_V2V_CONFIG` line; see parse_timing_line."""
  return protocol.parse_marker_line(line, protocol.CONFIG_MARKER)


def validate_timing_line(
    obj: Mapping[str, Any],
    profile: protocol.Profile,
    steps: int,
    expected_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
  """Canonicalises and validates a timing object against its clip request.

  Args:
    obj: The parsed object of an `OMNI_V2V_TIMING` line.
    profile: The clip profile the runner was asked for.
    steps: Denoising steps it was asked for.
    expected_seed: Seed of the clip this line must describe.

  Returns:
    `(timing, extra, findings)`: canonical required keys, remaining unknown
    keys (including optional `postprocess_ms`/`write_ms` when present), and
    one message per validation finding (empty if valid).
  """
  findings = protocol.validate_timing(obj, profile, steps, expected_seed)
  canonical, extra, _ = protocol.canonical_timing(obj, steps)
  for key in OPTIONAL_TIMING_DURATION_KEYS:
    if key in extra:
      value = extra[key]
      if value is not None and not _is_duration(value):
        findings.append(
            f'{key} is {value!r}, expected a finite number >= 0 or null'
        )
  return canonical, extra, findings


def build_runner_argv(
    runner: str,
    runner_profile: protocol.RunnerProfile,
    input_plan: run_lib.InputPlan,
    out_dir: str,
    runner_cache_dir: str,
    model_name: str,
    model_path: str,
    backend: str,
    litert_dispatch_lib_dir: str | None,
    vae_posterior: str,
    steps: int,
    num_warmup: int,
    num_timed: int,
    prefix: Sequence[str] = (),
    extra: Sequence[str] = (),
) -> tuple[Sequence[str], str]:
  """Builds the command line of the runner from a profile template.

  Args:
    runner: Absolute path of the runner executable.
    runner_profile: Template profile (`protocol.DEFAULT_RUNNER_PROFILE` or from
      `--runner_profile`).
    input_plan: Verified inputs and clip schedule.
    out_dir: Absolute path of the run directory.
    runner_cache_dir: Absolute path of the runner's cache directory.
    model_name: Value of `{model_name}`.
    model_path: Absolute path of the model bundle.
    backend: Value of `{backend}`.
    litert_dispatch_lib_dir: Absolute path of the dispatch library directory, or
      None to omit its argument.
    vae_posterior: 'mode' or 'sample'; `{vae_eps}` is only filled for 'sample'.
    steps: Denoising steps per clip.
    num_warmup: Warm-up clip count.
    num_timed: Timed clip count.
    prefix: argv placed before the runner, for example an interpreter.
    extra: Arguments appended after the expanded profile arguments.

  Returns:
    `(argv, output_path)`: full argv list and expanded output path template.

  Raises:
    ValueError: If `runner_profile` cannot be expanded with these values.
  """
  values: dict[str, Any] = {
      'model_name': model_name,
      'model_path': model_path,
      'backend': backend,
      'dispatch_dir': litert_dispatch_lib_dir,
      'cache_dir': runner_cache_dir,
      'inputs_dir': input_plan.inputs_dir,
      'input_f32': input_plan.input_f32,
      'input_u8': input_plan.input_u8,
      'lr_u8': input_plan.lr_u8,
      'dit_noise': input_plan.dit_noise,
      'vae_eps': (
          input_plan.vae_eps if vae_posterior == VAE_POSTERIOR_SAMPLE else None
      ),
      'vae_posterior': vae_posterior,
      'frames': input_plan.profile.frames,
      'height': input_plan.profile.height,
      'width': input_plan.profile.width,
      'lr_height': input_plan.profile.lr_height,
      'lr_width': input_plan.profile.lr_width,
      'steps': steps,
      'num_clips': len(input_plan.schedule),
      'num_warmup': num_warmup,
      'num_timed': num_timed,
      'out_dir': out_dir,
  }
  arguments, output_path = protocol.expand_runner_profile(
      runner_profile, values
  )
  return list(prefix) + [runner] + arguments + list(extra), output_path


def scan_runner_stderr(
    text: str, cache_state: str
) -> tuple[Mapping[str, Any], Sequence[str]]:
  """Collects what the runner and the NVIDIA plugin log on stderr.

  Best effort: a stderr without any of these lines gives empty fields.

  Args:
    text: Content of the runner's stderr.
    cache_state: 'cold' or 'warm'.

  Returns:
    Fields for `software.runner`: `tensorrt_rtx` (`runtime_version`,
    `headers_version`, `library` of the first version line, or None),
    `graphs` (the objects of the `OMNI_NPU_GRAPH` lines), `compiled_partitions`
    (number of `compiling partition` lines), `engine_build_s` (sum of the
    `Engine generation completed in X seconds` lines), `aot_persisted` and
    `aot_mapped` (numbers of `persisted AOT artifact` and `mapped TensorRT AOT
    artifact` lines: evidence of a cold build and of a cache hit) and
    `cuda_graph_lines` (at most 50, verbatim). And warnings: one
    `NPU_GRAPH_NOT_FULLY_ACCELERATED:<name>` per such graph, and
    `WARM_RUN_COMPILED_PARTITIONS` if a warm run compiled.
  """
  info: dict[str, Any] = {
      'tensorrt_rtx': None,
      'graphs': [],
      'compiled_partitions': 0,
      'engine_build_s': 0.0,
      'aot_persisted': 0,
      'aot_mapped': 0,
      'cuda_graph_lines': [],
  }
  warnings: list[str] = []
  for line in text.splitlines():
    version = TENSORRT_RTX_VERSION_PATTERN.search(line)
    if version and info['tensorrt_rtx'] is None:
      info['tensorrt_rtx'] = {
          'runtime_version': version.group(1),
          'headers_version': version.group(2),
          'library': version.group(3),
      }
    try:
      graph = protocol.parse_marker_line(
          line, protocol.GRAPH_MARKER, protocol.GRAPH_PATTERN
      )
    except ValueError:
      logging.warning('unreadable %s line: %r', protocol.GRAPH_MARKER, line)
      graph = None
    if graph is not None:
      info['graphs'].append(graph)
      fully_accelerated = graph.get('fully_accelerated')
      if isinstance(fully_accelerated, bool) and not fully_accelerated:
        warnings.append(
            f'{WARNING_GRAPH_NOT_FULLY_ACCELERATED}:{graph.get("name")}'
        )
    if COMPILING_PARTITION_TEXT in line:
      info['compiled_partitions'] += 1
    engine_build = ENGINE_BUILD_PATTERN.search(line)
    if engine_build:
      info['engine_build_s'] += float(engine_build.group(1))
    if AOT_PERSISTED_TEXT in line:
      info['aot_persisted'] += 1
    if AOT_MAPPED_TEXT in line:
      info['aot_mapped'] += 1
    if (
        CUDA_GRAPH_PATTERN.search(line)
        and len(info['cuda_graph_lines']) < MAX_CUDA_GRAPH_LINES
    ):
      info['cuda_graph_lines'].append(line)
  if cache_state == result_lib.CACHE_WARM and info['compiled_partitions']:
    warnings.append(WARNING_WARM_RUN_COMPILED_PARTITIONS)
  return info, warnings


def _import_numpy() -> Any:
  """Imports NumPy lazily; returns None if NumPy is not installed."""
  try:
    return importlib.import_module('numpy')
  except ImportError:
    return None


def convert_f32_to_u8(
    src_path: str, dst_path: str, profile: protocol.Profile
) -> bool:
  """Converts a float32 `[-1, 1]` clip `.npy` to 8-bit `[T, H, W, 3]` `.npy`.

  Applies `u8 = rint((clip(x, -1, 1) * 0.5 + 0.5) * 255)` on float32 arrays of
  shape `[1, 3, T, H, W]` or `[3, T, H, W]`, writing format 1.0 `|u1` to
  `dst_path`.

  Args:
    src_path: Path of the validated `<f4` `.npy` file.
    dst_path: Destination path for the converted `|u1` `.npy` file.
    profile: Expected clip profile.

  Returns:
    True if NumPy was available and `dst_path` was written, False if NumPy is
    not installed.

  Raises:
    ValueError: If the float array contains NaN or Infinity.
  """
  np = _import_numpy()
  if np is None:
    return False
  arr = np.load(src_path, allow_pickle=False)
  if not bool(np.all(np.isfinite(arr))):
    raise ValueError(
        f'{src_path}: float output contains non-finite values (NaN or Inf)'
    )
  if arr.ndim == 5:
    arr = arr[0]
  # [3, T, H, W] -> [T, H, W, 3]
  hwc = np.transpose(arr, (1, 2, 3, 0)).astype(np.float32, copy=False)
  clipped = np.clip(hwc, np.float32(-1.0), np.float32(1.0))
  scaled = (clipped * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)
  u8 = np.rint(scaled).astype(np.uint8)
  os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
  protocol.write_npy(
      dst_path,
      protocol.DESCR_U8,
      (profile.frames, profile.height, profile.width, 3),
      np.ascontiguousarray(u8).tobytes(),
  )
  return True


@dataclasses.dataclass(frozen=True)
class Plan:
  """Everything a run needs, resolved and checked before it starts.

  Attributes:
    config: The planned `config` section of the result.
    inputs: The planned `inputs` section of the result.
    config_id: Configuration id including the cache state.
    profile: Validated clip profile of the inputs directory.
    schedule: The clips the runner must restore.
    runner_argv: The command line of the runner.
    child_env: Environment variables added for the runner.
    output_path: Expanded output path template passed to the runner.
    model: Recorded metadata of the model bundle file.
    runner: Recorded metadata of the runner binary and invocation options.
    warnings: Warnings found while planning.
  """

  config: dict[str, Any]
  inputs: dict[str, Any]
  config_id: str
  profile: protocol.Profile
  schedule: list[protocol.ClipRequest]
  runner_argv: Sequence[str]
  child_env: dict[str, str]
  output_path: str
  model: dict[str, Any]
  runner: dict[str, Any]
  warnings: list[str]

  def summary(self) -> dict[str, Any]:
    """The plan as the JSON object --dry_run prints."""
    return {
        'config_id': self.config_id,
        'config': self.config,
        'inputs': self.inputs,
        'schedule': [dataclasses.asdict(request) for request in self.schedule],
        'runner_argv': self.runner_argv,
        'child_env': self.child_env,
        'model': self.model,
        'runner': self.runner,
        'warnings': self.warnings,
    }


def build_plan(args: argparse.Namespace) -> Plan:
  """Resolves and checks every input of a run without creating anything.

  Args:
    args: The parsed command line.

  Returns:
    The plan.

  Raises:
    UsageError: If `--runner_profile` is malformed or cannot be expanded.
    PreflightError: Naming the input that is missing or wrong.
  """
  if args.runner_profile:
    try:
      runner_profile = protocol.load_runner_profile(args.runner_profile)
    except ValueError as e:
      raise UsageError(str(e)) from e
  else:
    runner_profile = protocol.DEFAULT_RUNNER_PROFILE

  out_dir = os.path.abspath(args.out_dir)
  runner_cache_dir = os.path.abspath(args.runner_cache_dir)
  try:
    input_plan = run_lib.plan_inputs(
        args.inputs_dir, args.num_warmup, args.num_timed
    )
  except (ValueError, OSError) as e:
    raise PreflightError(str(e)) from e

  if not os.path.isfile(args.runner):
    raise PreflightError(f'{args.runner}: runner file not found')
  if not (os.path.isfile(args.model_path) or os.path.isdir(args.model_path)):
    raise PreflightError(f'{args.model_path}: model file not found')
  if args.litert_dispatch_lib_dir and not os.path.isdir(
      args.litert_dispatch_lib_dir
  ):
    raise PreflightError(
        f'{args.litert_dispatch_lib_dir}: dispatch library directory not found'
    )
  if args.cache_state == result_lib.CACHE_WARM and not os.path.isdir(
      runner_cache_dir
  ):
    raise PreflightError(
        f'{runner_cache_dir}: a warm run needs the cache directory of a'
        ' previous run'
    )

  labels = _parse_labels(args.label)
  profile = input_plan.profile
  config: dict[str, Any] = {
      'backend': result_lib.BACKEND_LITERT,
      'mode': args.backend,
      'variant': args.variant or None,
      'model': protocol.MODEL,
      'profile': profile.name,
      'frames': profile.frames,
      'height': profile.height,
      'width': profile.width,
      'lr_height': profile.lr_height,
      'lr_width': profile.lr_width,
      'steps': args.steps,
      'cfg_scale': CFG_SCALE,
      'batch': BATCH,
      'num_warmup': args.num_warmup,
      'num_timed': args.num_timed,
      'env_name': args.env_name,
      'cache_state': args.cache_state,
      'precision': {
          **dict.fromkeys(result_lib.STAGE_KEYS, result_lib.UNKNOWN),
          **labels['precision'],
      },
      'accelerator': {
          **dict.fromkeys(result_lib.STAGE_KEYS, result_lib.UNKNOWN),
          **labels['accelerator'],
      },
      'settings': {
          **labels['settings'],
          'vae_posterior': args.vae_posterior,
      },
      'deviations': list(DEVIATIONS),
  }

  abs_runner = os.path.abspath(args.runner)
  abs_model = os.path.abspath(args.model_path)
  abs_dispatch = (
      os.path.abspath(args.litert_dispatch_lib_dir)
      if args.litert_dispatch_lib_dir
      else None
  )
  try:
    runner_argv, output_path = build_runner_argv(
        runner=abs_runner,
        runner_profile=runner_profile,
        input_plan=input_plan,
        out_dir=out_dir,
        runner_cache_dir=runner_cache_dir,
        model_name=args.model_name,
        model_path=abs_model,
        backend=args.backend,
        litert_dispatch_lib_dir=abs_dispatch,
        vae_posterior=args.vae_posterior,
        steps=args.steps,
        num_warmup=args.num_warmup,
        num_timed=args.num_timed,
        prefix=args.runner_prefix,
        extra=args.extra_runner_arg,
    )
  except ValueError as e:
    raise UsageError(str(e)) from e

  child_env: dict[str, str] = {}
  for item in args.child_env:
    key, _, value = item.partition('=')
    child_env[key] = value

  try:
    model_record = {
        **_model_record(abs_model, name=protocol.MODEL),
        'runner_model_name': args.model_name,
    }
    runner_record = {
        **_file_record(abs_runner),
        'prefix': list(args.runner_prefix),
        'extra_args': list(args.extra_runner_arg),
        'child_env': dict(child_env),
        'runner_profile': (
            os.path.abspath(args.runner_profile)
            if args.runner_profile
            else None
        ),
    }
  except OSError as e:
    raise PreflightError(str(e)) from e

  config_id = protocol.config_id(
      result_lib.BACKEND_LITERT,
      args.backend,
      args.variant,
      protocol.MODEL,
      profile.name,
      args.env_name,
      args.cache_state,
  )
  return Plan(
      config=config,
      inputs=input_plan.record(),
      config_id=config_id,
      profile=profile,
      schedule=input_plan.schedule,
      runner_argv=runner_argv,
      child_env=child_env,
      output_path=output_path,
      model=model_record,
      runner=runner_record,
      warnings=[],
  )


class _RunnerOutput:
  """Copies the runner's stdout to a file and keeps its marker lines."""

  def __init__(self, stream: IO[str], log_path: str):
    """Starts copying.

    Args:
      stream: The text stream of the runner's stdout.
      log_path: File that receives every line.
    """
    self.marker_lines: list[tuple[float, str]] = []
    self._stream = stream
    self._log_path = log_path
    self._thread = threading.Thread(
        target=self._copy, name='runner-stdout', daemon=True
    )
    self._thread.start()

  def join(self) -> None:
    """Waits until the stream has ended and every line is written."""
    self._thread.join(timeout=_READER_JOIN_TIMEOUT_S)

  def _copy(self) -> None:
    with open(self._log_path, 'w', encoding='utf-8') as log:
      for line in self._stream:
        received = time.monotonic()
        log.write(line)
        log.flush()
        if protocol.MARKER_PATTERN.search(line):
          self.marker_lines.append((received, line))


def execute(
    args: argparse.Namespace, plan: Plan, capture_console: bool = False
) -> int:
  """Runs a planned benchmark and writes its result directory.

  Args:
    args: The parsed command line.
    plan: Its plan.
    capture_console: Redirect stdout and stderr of this process into
      `console.log` of the run directory for the rest of the process.

  Returns:
    The exit status.
  """
  out_dir = os.path.abspath(args.out_dir)
  fingerprint = result_lib.input_fingerprint(
      plan.config,
      {
          **plan.inputs,
          'model': plan.model,
          'runner': plan.runner,
          'runner_argv': plan.runner_argv,
      },
  )
  try:
    state = result_lib.prepare_run_dir(
        out_dir, plan.config_id, fingerprint, args.force
    )
  except (ValueError, OSError) as e:
    print(f'bench_seedvr2_litert: preflight failed: {e}', file=sys.stderr)
    return result_lib.EXIT_PREFLIGHT
  if state == result_lib.RUN_ALREADY_COMPLETE:
    print(f'ALREADY_COMPLETE {out_dir}')
    return result_lib.EXIT_OK
  real_stdout = (
      result_lib.capture_console(out_dir)
      if capture_console and not args.no_capture_console
      else None
  )
  result_lib.setup_logging(os.path.join(out_dir, result_lib.LOG_NAME))
  run = _Run(args, plan, out_dir, fingerprint)
  exit_status = run.execute()
  run_lib.emit_result_line(real_stdout, out_dir, run.status, exit_status)
  return exit_status


class _Run:
  """One attempt at a planned run: its result, sampler and runner child."""

  def __init__(
      self,
      args: argparse.Namespace,
      plan: Plan,
      out_dir: str,
      fingerprint: str,
  ):
    self._args = args
    self._plan = plan
    self._out_dir = out_dir
    self._cache_dir = os.path.abspath(args.runner_cache_dir)
    self._smi_command = args.nvidia_smi_cmd or None
    self._sampler = vram_lib.NvidiaSmiSampler(
        gpu_index=args.gpu_index,
        interval_ms=args.vram_interval_ms,
        command=self._smi_command,
    )
    self._phase = result_lib.PHASE_PREFLIGHT
    self._valid_lines = 0
    self._expected_output_paths = protocol.clip_output_paths(
        plan.output_path, len(plan.schedule)
    )
    result = result_lib.empty_result()
    result['run'] = {
        'run_id': result_lib.new_run_id(),
        'config_id': plan.config_id,
        'input_fingerprint': fingerprint,
        'script': os.path.basename(__file__),
        'argv': list(sys.argv[1:] if args.argv is None else args.argv),
        'started_utc': result_lib.utc_now(),
        'finished_utc': None,
        'hostname': socket.gethostname(),
        'attempt': result_lib.attempt_number(out_dir),
    }
    result['config'] = json.loads(json.dumps(plan.config, allow_nan=False))
    result['inputs'] = plan.inputs
    result['software'] = result_lib.software_info(('numpy', 'pillow'))
    result['software']['runner'] = {
        'path': plan.runner['path'],
        'bytes': plan.runner['bytes'],
        'sha256': plan.runner['sha256'],
        'prefix': list(plan.runner['prefix']),
        'extra_args': list(plan.runner['extra_args']),
        'child_env': dict(plan.child_env),
        'runner_profile': plan.runner['runner_profile'],
        'model': dict(plan.model),
        'argv': plan.runner_argv,
        'pid': None,
        'exit_status': None,
        'timed_out': False,
        'spawn_to_first_timing_ms': None,
        'wall_ms': None,
        'config': None,
        'tensorrt_rtx': None,
        'graphs': [],
        'compiled_partitions': None,
        'engine_build_s': None,
        'aot_persisted': None,
        'aot_mapped': None,
        'cuda_graph_lines': [],
    }
    result['gpu']['index'] = args.gpu_index
    result['warnings'] = list(plan.warnings)
    self._result = result

  @property
  def status(self) -> str:
    """Status of the result: 'ok' or 'failed'."""
    return self._result['status']

  def execute(self) -> int:
    """Runs all phases; always writes `result.json`. Returns the status."""
    result = self._result
    exit_status = result_lib.EXIT_OK
    try:
      self._preflight()
      self._phase = result_lib.PHASE_INIT
      self._run_runner()
      self._phase = result_lib.PHASE_FINALIZE
      result['status'] = result_lib.STATUS_OK
    # Whatever failed, the result file must record it.
    # pylint: disable-next=broad-exception-caught
    except (Exception, KeyboardInterrupt) as e:
      logging.exception('run failed in phase %s', self._phase)
      result['status'] = result_lib.STATUS_FAILED
      result['error'] = result_lib.error_record(self._phase, e)
      exit_status = run_lib.exit_status_for_phase(self._phase)
    try:
      self._finalize()
    # Record any finalize failure so write_result still writes result.json.
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.exception('could not finalize the result')
      result['status'] = result_lib.STATUS_FAILED
      if result['error'] is None:
        result['error'] = result_lib.error_record(result_lib.PHASE_FINALIZE, e)
      exit_status = exit_status or result_lib.EXIT_INTERNAL
    return run_lib.write_result(self._out_dir, result, exit_status)

  def _preflight(self) -> None:
    """Cache state, VRAM baseline and the GPU's state."""
    args = self._args
    result = self._result
    state = result_lib.apply_cache_state(
        self._cache_dir,
        args.cache_state,
        result_lib.cache_owner(self._plan.config_id),
    )
    result['cache'] = {
        'dir': self._cache_dir,
        'state': args.cache_state,
        'files_before': state['files_before'],
        'files_after': [],
    }
    os.makedirs(
        os.path.join(self._out_dir, result_lib.OUTPUTS_DIR), exist_ok=True
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(self._plan.output_path)), exist_ok=True
    )
    result_lib.write_json_atomic(
        os.path.join(self._out_dir, RUNNER_ARGV_NAME),
        {'argv': self._plan.runner_argv, 'child_env': self._plan.child_env},
    )
    self._sampler.start()
    if not self._sampler.wait_for_idle_baseline():
      logging.warning(
          'the GPU did not settle at or below %d %% utilization within %g s,'
          ' or nvidia-smi gives no samples; the idle baseline is what the'
          ' last samples show',
          vram_lib.IDLE_UTILIZATION_PCT,
          vram_lib.IDLE_SETTLE_TIMEOUT_S,
      )
    self._sampler.mark(vram_lib.MARK_IDLE_END)
    gpu = run_lib.gpu_snapshot(args.gpu_index, self._smi_command)
    result['gpu'].update({
        'name': gpu['name'],
        'driver_version': gpu['driver_version'],
        'memory_total_mib': gpu['memory_total_mib'],
        'start': gpu,
    })
    warnings, idle_utilization = run_lib.gpu_start_warnings(
        self._sampler, gpu, [os.getpid()]
    )
    result['warnings'] += warnings
    if run_lib.WARNING_GPU_BUSY in warnings and args.strict_gpu_idle:
      raise PreflightError(
          'the GPU is busy before the run (utilization up to'
          f' {idle_utilization} %) and --strict_gpu_idle is set'
      )

  def _run_runner(self) -> None:
    """Runs the runner to its end and records what it reported."""
    args = self._args
    runner = self._result['software']['runner']
    environment = {**os.environ, **self._plan.child_env}
    stderr_path = os.path.join(self._out_dir, RUNNER_STDERR_NAME)
    logging.info('starting the runner: %s', self._plan.runner_argv)
    spawned_s = time.monotonic()
    with open(stderr_path, 'wb') as stderr_log:
      process = subprocess.Popen(
          self._plan.runner_argv,
          stdin=subprocess.DEVNULL,
          stdout=subprocess.PIPE,
          stderr=stderr_log,
          env=environment,
          text=True,
          encoding='utf-8',
          errors='replace',
          bufsize=1,
          # Its own process group, so a timeout can stop its children too.
          start_new_session=True,
      )
      runner['pid'] = process.pid
      self._sampler.track_pid(process.pid)
      assert process.stdout is not None
      output = _RunnerOutput(
          process.stdout, os.path.join(self._out_dir, RUNNER_STDOUT_NAME)
      )
      try:
        process.wait(timeout=args.timeout_s)
      except subprocess.TimeoutExpired:
        runner['timed_out'] = True
      finally:
        if process.poll() is None:
          _kill_process_group(process)
        output.join()
    exited_s = time.monotonic()
    runner['exit_status'] = process.returncode
    runner['wall_ms'] = (exited_s - spawned_s) * _MS_PER_S
    with open(stderr_path, encoding='utf-8', errors='replace') as f:
      stderr_info, stderr_warnings = scan_runner_stderr(
          f.read(), args.cache_state
      )
    runner.update(stderr_info)
    self._result['warnings'] += stderr_warnings

    # The most specific cause first: a timeout, a line that breaks the
    # protocol, the exit status, a missing line, a bad output.
    problem = self._record_lines(output.marker_lines, spawned_s, exited_s)
    if self._valid_lines:
      # From here on whatever fails, fails after the runner generated.
      self._phase = result_lib.PHASE_GENERATE
    output_problem = self._check_outputs()
    expected_lines = len(self._plan.schedule)
    if runner['timed_out']:
      problem = (
          f'the runner did not finish within {args.timeout_s} s and was killed'
      )
    elif problem is not None:
      pass
    elif process.returncode != 0:
      problem = f'the runner exited with status {process.returncode}'
    elif self._valid_lines != expected_lines:
      problem = (
          f'{self._valid_lines} timing lines were printed, expected'
          f' {expected_lines}'
      )
    else:
      problem = output_problem
    if problem is not None:
      raise RunnerError(f'{problem}; see {RUNNER_STDERR_NAME}')
    degenerate = [
        clip['index'] for clip in self._result['clips'] if clip['degenerate']
    ]
    if degenerate:
      raise DegenerateClipError(f'degenerate clips: {degenerate}')

  def _record_lines(
      self,
      marker_lines: Sequence[tuple[float, str]],
      spawned_s: float,
      exited_s: float,
  ) -> str | None:
    """Turns the runner's marker lines into clip records.

    Recording stops at the first line that breaks the protocol. A missing
    line is not judged here.

    Args:
      marker_lines: `(receive time, line)` of the timing and config lines.
      spawned_s: When the runner was started.
      exited_s: When it had exited.

    Returns:
      What is wrong with the lines, or None.
    """
    args = self._args
    plan = self._plan
    result = self._result
    runner = result['software']['runner']
    schedule = plan.schedule
    problem: str | None = None
    last_received_s = exited_s
    for received_s, line in marker_lines:
      try:
        config = parse_config_line(line)
        raw_timing = parse_timing_line(line) if config is None else None
      except ValueError as e:
        problem = str(e)
        break
      if config is not None:
        runner['config'] = config
        continue
      if raw_timing is None:
        continue
      position = self._valid_lines
      if position >= len(schedule):
        problem = (
            f'more than the expected {len(schedule)} timing lines were printed'
        )
        break
      request = schedule[position]
      canonical, extra, findings = validate_timing_line(
          raw_timing, plan.profile, args.steps, request.seed
      )
      if findings:
        problem = f'timing line {position} is invalid: ' + '; '.join(findings)
        break
      if position == 0:
        runner['spawn_to_first_timing_ms'] = (
            received_s - spawned_s
        ) * _MS_PER_S
        result['init']['total_ms'] = canonical['init_ms']
        # The first clip ended when its line arrived, so the runner's init
        # ended one clip time earlier.
        self._sampler.mark(
            vram_lib.MARK_INIT_END,
            max(spawned_s, received_s - canonical['total_ms'] / _MS_PER_S),
        )
      elif (
          canonical['init_ms'] != result['init']['total_ms']
          and WARNING_INIT_MS_NOT_CONSTANT not in result['warnings']
      ):
        result['warnings'].append(WARNING_INIT_MS_NOT_CONSTANT)
      result['clips'].append(self._clip_record(request, canonical, extra))
      self._valid_lines += 1
      last_received_s = received_s
    if self._valid_lines:
      self._sampler.mark(vram_lib.MARK_GENERATE_END, last_received_s)
    self._apply_runner_config(runner['config'])
    return problem

  def _clip_record(
      self,
      request: protocol.ClipRequest,
      timing: Mapping[str, Any],
      extra: Mapping[str, Any],
  ) -> dict[str, Any]:
    """Builds the record of one clip from its canonical timing line."""
    output_path = self._expected_output_paths[request.index]
    remaining = dict(extra)
    postprocess_ms = remaining.pop('postprocess_ms', None)
    write_ms = remaining.pop('write_ms', None)
    return {
        'index': request.index,
        'kind': request.kind,
        'seed': request.seed,
        'noise_slice': request.noise_slice,
        'vae_encode_ms': timing['vae_encode_ms'],
        'dit_ms': timing['dit_ms'],
        'vae_decode_ms': timing['vae_decode_ms'],
        'total_ms': timing['total_ms'],
        'wall_ms': timing['total_ms'],
        'offload_ms': None,
        'postprocess_ms': postprocess_ms,
        'write_ms': write_ms,
        'output': os.path.relpath(output_path, self._out_dir),
        'output_sha256': None,
        'pixel_stats': None,
        'degenerate': None,
        'torch_stage_peaks_mib': None,
        'extra': remaining,
    }

  def _check_outputs(self) -> str | None:
    """Checks the `.npy` output of every recorded clip; returns any problem."""
    profile = self._plan.profile
    result = self._result
    u8_shape = (profile.frames, profile.height, profile.width, 3)
    f32_shapes = (
        (1, 3, profile.frames, profile.height, profile.width),
        (3, profile.frames, profile.height, profile.width),
    )
    statistics_available = True
    for clip in result['clips']:
      raw_path = self._expected_output_paths[clip['index']]
      if not os.path.isfile(raw_path):
        return f'{clip["output"]}: the runner did not write the clip'
      try:
        header = protocol.read_npy_header(raw_path)
      except ValueError as e:
        return str(e)
      except OSError as e:
        return f'{clip["output"]}: cannot be read: {e}'
      if header.descr == protocol.DESCR_U8:
        try:
          protocol.check_npy_file(raw_path, protocol.DESCR_U8, u8_shape)
          clip['output_sha256'] = protocol.sha256_file(raw_path)
          stats = protocol.u8_pixel_stats(raw_path)
        except ValueError as e:
          return str(e)
        except OSError as e:
          return f'{clip["output"]}: cannot be read: {e}'
        clip['pixel_stats'] = stats
        clip['degenerate'] = stats['std'] < protocol.DEGENERATE_STD
      elif header.descr == protocol.DESCR_F32:
        if header.shape not in f32_shapes:
          return (
              f'{clip["output"]}: shape is {list(header.shape)}, expected'
              f' {list(f32_shapes[0])} or {list(f32_shapes[1])} for'
              f' {protocol.DESCR_F32!r}'
          )
        try:
          protocol.check_npy_file(raw_path, protocol.DESCR_F32, header.shape)
        except ValueError as e:
          return str(e)
        except OSError as e:
          return f'{clip["output"]}: cannot be read: {e}'
        u8_path = os.path.join(
            self._out_dir,
            result_lib.OUTPUTS_DIR,
            f'clip_{clip["index"]:03d}_u8.npy',
        )
        try:
          converted = convert_f32_to_u8(raw_path, u8_path, profile)
        except ValueError as e:
          return str(e)
        except OSError as e:
          return f'{clip["output"]}: cannot be read: {e}'
        if converted:
          clip['output'] = os.path.relpath(u8_path, self._out_dir)
          clip['output_sha256'] = protocol.sha256_file(u8_path)
          stats = protocol.u8_pixel_stats(u8_path)
          clip['pixel_stats'] = stats
          clip['degenerate'] = stats['std'] < protocol.DEGENERATE_STD
        else:
          clip['output_sha256'] = protocol.sha256_file(raw_path)
          statistics_available = False
      else:
        return (
            f'{clip["output"]}: dtype is {header.descr!r}, expected'
            f' {protocol.DESCR_U8!r} or {protocol.DESCR_F32!r}'
        )
    if not statistics_available:
      result['warnings'].append(WARNING_PIXEL_STATS_UNAVAILABLE)
    return None

  def _apply_runner_config(self, runner_config: Any) -> None:
    """Fills labels the command line left unknown from OMNI_V2V_CONFIG."""
    if not isinstance(runner_config, dict):
      return
    config = self._result['config']
    for section in LABEL_SECTIONS:
      reported = runner_config.get(section)
      if not isinstance(reported, dict):
        continue
      for key, value in reported.items():
        if section != 'settings' and key not in result_lib.STAGE_KEYS:
          continue
        if config[section].get(key, result_lib.UNKNOWN) == result_lib.UNKNOWN:
          config[section][key] = value

  def _finalize(self) -> None:
    """Stops sampling and completes the sections that close a run.

    Each step that asks the GPU or the file system is guarded on its own: a
    failure is logged and recorded as a `FINALIZE_STEP_FAILED:<step>`
    warning. Whatever happens, the sampler is stopped and the summary and the
    finish time are set, so the result that is written validates.
    """
    result = self._result
    try:
      gpu_end = run_lib.guarded_step(
          result,
          'gpu_snapshot',
          lambda: run_lib.gpu_snapshot(self._args.gpu_index, self._smi_command),
      )
      if gpu_end is not None:
        result['gpu']['end'] = gpu_end
      run_lib.guarded_step(result, 'vram', self._finalize_vram)
      run_lib.guarded_step(result, 'cache', self._finalize_cache)
    finally:
      self._sampler.stop()
      result['summary'] = result_lib.expected_summary(result)
      result['run']['finished_utc'] = result_lib.utc_now()

  def _finalize_vram(self) -> None:
    """Stops the sampler and fills the `vram` section and its CSV files."""
    vram, warnings = run_lib.finish_vram(self._sampler, self._out_dir)
    self._result['vram'] = vram
    self._result['warnings'] += warnings

  def _finalize_cache(self) -> None:
    """Lists the cache directory as the runner left it."""
    cache = self._result['cache']
    if cache is None:
      return
    cache['files_after'] = [
        entry
        for entry in result_lib.list_files(self._cache_dir)
        if entry['path'] != result_lib.CACHE_MARKER
    ]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      '--runner', required=True, help='The LiteRT video runner binary.'
  )
  parser.add_argument(
      '--model_path',
      required=True,
      help='The model bundle file or directory.',
  )
  parser.add_argument(
      '--inputs_dir',
      required=True,
      help='Inputs directory created by make_video_inputs.py.',
  )
  parser.add_argument('--out_dir', required=True, help='The run directory.')
  parser.add_argument(
      '--runner_cache_dir',
      required=True,
      help=(
          'Cache directory of this configuration, passed to the runner as'
          ' --cache_dir.'
      ),
  )
  parser.add_argument(
      '--cache_state',
      required=True,
      choices=(result_lib.CACHE_COLD, result_lib.CACHE_WARM),
      help='cold empties --runner_cache_dir, warm requires its caches.',
  )
  parser.add_argument(
      '--model_name',
      default=DEFAULT_MODEL_NAME,
      help="Value of the runner's --model_name flag.",
  )
  parser.add_argument('--backend', default=DEFAULT_BACKEND)
  parser.add_argument('--litert_dispatch_lib_dir')
  parser.add_argument(
      '--runner_profile',
      help=(
          'JSON file {"argv": [...], "output": "..."} replacing'
          ' protocol.DEFAULT_RUNNER_PROFILE.'
      ),
  )
  parser.add_argument(
      '--vae_posterior',
      default=VAE_POSTERIOR_MODE,
      choices=VAE_POSTERIORS,
      help='VAE posterior mode passed to the runner (default: mode).',
  )
  parser.add_argument(
      '--steps',
      type=int,
      default=protocol.FORMAL_STEPS,
      help='Denoising steps per clip (default: formal step count).',
  )
  parser.add_argument('--num_warmup', type=int, default=2)
  parser.add_argument('--num_timed', type=int, default=5)
  parser.add_argument(
      '--runner_prefix',
      action='append',
      default=[],
      help='argv placed before the runner, one element per flag.',
  )
  parser.add_argument(
      '--extra_runner_arg',
      action='append',
      default=[],
      help='Argument passed to the runner after the generated flags.',
  )
  parser.add_argument(
      '--child_env',
      action='append',
      default=[],
      metavar='KEY=VALUE',
      help='Environment variable added for the runner.',
  )
  parser.add_argument(
      '--label',
      action='append',
      default=[],
      metavar='KEY=VALUE',
      help=(
          'precision.<stage>, accelerator.<stage> or settings.<name>, for'
          ' the comparison tables; what the runner cannot report itself.'
      ),
  )
  parser.add_argument('--env_name', default='unnamed')
  parser.add_argument('--variant', default='')
  parser.add_argument('--timeout_s', type=float, default=DEFAULT_TIMEOUT_S)
  parser.add_argument('--gpu_index', type=int, default=0)
  parser.add_argument('--vram_interval_ms', type=int, default=100)
  parser.add_argument(
      '--nvidia_smi_cmd',
      action='append',
      help='argv of the nvidia-smi command, one flag per element (tests).',
  )
  parser.add_argument('--strict_gpu_idle', action='store_true')
  parser.add_argument('--force', action='store_true')
  parser.add_argument('--dry_run', action='store_true')
  parser.add_argument(
      '--no_capture_console',
      action='store_true',
      help=(
          'Leave stdout and stderr on the console instead of redirecting'
          ' them into <out_dir>/console.log.'
      ),
  )
  args = parser.parse_args(argv)
  args.argv = None if argv is None else list(argv)
  problem = _usage_problem(args)
  if problem:
    parser.error(problem)
  return args


def main(
    argv: Sequence[str] | None = None, capture_console: bool = False
) -> int:
  """Runs the benchmark for a command line.

  Args:
    argv: The arguments; None means `sys.argv[1:]`.
    capture_console: Redirect stdout and stderr into the run directory once it
      exists. The program entry point passes True; in-process callers leave
      their own console alone.

  Returns:
    The exit status.
  """
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else result_lib.EXIT_USAGE
  try:
    plan = build_plan(args)
  except UsageError as e:
    print(f'bench_seedvr2_litert: usage error: {e}', file=sys.stderr)
    return result_lib.EXIT_USAGE
  except PreflightError as e:
    print(f'bench_seedvr2_litert: preflight failed: {e}', file=sys.stderr)
    return result_lib.EXIT_PREFLIGHT
  if args.dry_run:
    print(json.dumps(plan.summary(), indent=2, allow_nan=False))
    return result_lib.EXIT_OK
  return execute(args, plan, capture_console)


def _parse_labels(items: Sequence[str]) -> Mapping[str, Mapping[str, str]]:
  """Parses `section.key=value` items; raises ValueError for a bad one."""
  labels: dict[str, dict[str, str]] = {
      section: {} for section in LABEL_SECTIONS
  }
  for item in items:
    name, separator, value = item.partition('=')
    section, dot, key = name.partition('.')
    if not separator or not dot or not key or section not in LABEL_SECTIONS:
      raise ValueError(
          f'--label {item!r} is not precision.<stage>=VALUE,'
          ' accelerator.<stage>=VALUE or settings.<name>=VALUE'
      )
    if section != 'settings' and key not in result_lib.STAGE_KEYS:
      raise ValueError(
          f'--label {item!r}: the stage must be one of'
          f' {", ".join(result_lib.STAGE_KEYS)}'
      )
    labels[section][key] = value
  return labels


def _usage_problem(args: argparse.Namespace) -> str | None:
  """Returns what is wrong with the combination of arguments, or None."""
  if args.steps < 1 or args.num_warmup < 0 or args.num_timed < 1:
    return '--steps and --num_timed must be >= 1, --num_warmup >= 0'
  if (
      args.vram_interval_ms < 1
      or not math.isfinite(args.timeout_s)
      or args.timeout_s <= 0
  ):
    return '--vram_interval_ms and --timeout_s must be positive and finite'
  for item in args.child_env:
    if '=' not in item or item.startswith('='):
      return f'--child_env {item!r} is not KEY=VALUE'
  try:
    _parse_labels(args.label)
    protocol.config_id(
        result_lib.BACKEND_LITERT,
        args.backend,
        args.variant,
        protocol.MODEL,
        't5_512',
        args.env_name,
        args.cache_state,
    )
    if args.runner_profile:
      runner_profile = protocol.load_runner_profile(args.runner_profile)
      dummy_values: dict[str, Any] = {
          name: name
          for name in protocol.RUNNER_PLACEHOLDERS
          if name != 'output'
      }
      if not args.litert_dispatch_lib_dir:
        dummy_values['dispatch_dir'] = None
      if args.vae_posterior != VAE_POSTERIOR_SAMPLE:
        dummy_values['vae_eps'] = None
      protocol.expand_runner_profile(runner_profile, dummy_values)
  except ValueError as e:
    return str(e)
  return None


def _is_duration(value: Any) -> bool:
  """Whether a value is a finite number >= 0 (and not a bool)."""
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
      and value >= 0
  )


def _file_record(path: str, name: str | None = None) -> Mapping[str, Any]:
  """Returns path, size and sha256 of a file, with an optional name."""
  record: dict[str, Any] = {} if name is None else {'name': name}
  record.update({
      'path': os.path.abspath(path),
      'bytes': os.path.getsize(path),
      'sha256': protocol.sha256_file(path),
  })
  return record


def _raise_walk_error(error: OSError) -> None:
  raise error


def _model_record(path: str, name: str) -> Mapping[str, Any]:
  """Returns deterministic metadata for a model file or bundle directory."""
  abs_path = os.path.abspath(path)
  if os.path.isfile(abs_path):
    return _file_record(abs_path, name=name)
  if not os.path.isdir(abs_path):
    raise PreflightError(f'{path}: model file not found')
  entries: list[tuple[str, str, int]] = []
  for root, dirnames, filenames in os.walk(
      abs_path, onerror=_raise_walk_error
  ):
    dirnames.sort()
    for filename in sorted(filenames):
      full = os.path.join(root, filename)
      if os.path.islink(full) and not os.path.exists(full):
        raise PreflightError(
            f'{full}: broken symlink in model bundle directory'
        )
      if not os.path.isfile(full):
        continue
      rel = os.path.relpath(full, abs_path).replace(os.sep, '/')
      entries.append((rel, protocol.sha256_file(full), os.path.getsize(full)))
  if not entries:
    raise PreflightError(
        f'{path}: model bundle directory contains no regular files'
    )
  entries.sort(key=lambda item: item[0])
  pairs = [[rel, digest] for rel, digest, _ in entries]
  digest = hashlib.sha256(
      json.dumps(pairs, separators=(',', ':'), allow_nan=False).encode('utf-8')
  ).hexdigest()
  return {
      'name': name,
      'path': abs_path,
      'kind': 'directory',
      'bytes': sum(size for _, _, size in entries),
      'file_count': len(entries),
      'sha256': digest,
  }


def _kill_process_group(process: 'subprocess.Popen[str]') -> None:
  """Kills a child started in its own session, and its children."""
  try:
    os.killpg(process.pid, signal.SIGKILL)
  except ProcessLookupError:
    # The group ended between the poll and the kill.
    pass
  process.wait()


if __name__ == '__main__':
  sys.exit(main(capture_console=True))
