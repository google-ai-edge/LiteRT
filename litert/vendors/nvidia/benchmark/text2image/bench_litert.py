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
"""LiteRT side of the FLUX text2image benchmark.

Runs `omni_runner` once for one configuration, has it generate all images of
the benchmark in that one process, and writes a `t2i-bench-result/1` result
directory from what the runner reports:

  <prefix...> <runner> --model_name=... --model_path=... --backend=...
      [--litert_dispatch_lib_dir=...] --cache_dir=<runner_cache_dir>
      --img_size=<H> --steps=<steps> --seed=0 --num_images=<N>
      --prompts_file=<prompts> --init_latent_path=<latents file>
      --output_path=<out_dir>/images/img.png <extra...>

The runner prints one line per image on stdout,

  OMNI_T2I_TIMING {"img_size":..,"steps":..,"seed":..,"init_ms":..,
                   "text_encode_ms":..,"denoise_step_ms":[..],
                   "vae_decode_ms":..,"total_ms":..}

and image `i` must use seed `i`, prompt `i mod 8` and latent slice `i`, as on
the PyTorch side. The timings in the result are the runner's own numbers,
copied; this script measures nothing itself except VRAM (nvidia-smi) and wall
time. The first two lines are the warm-up images.

Nothing is dropped silently: a timing line that does not parse or validate,
a missing line, a missing or wrongly sized PNG, a non-zero exit status or a
timeout fails the run. The runner's stdout and stderr are kept verbatim in
runner_stdout.log and runner_stderr.log.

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
import struct
import subprocess
import sys
import threading
import time
import types
from typing import Any

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_run
from litert.vendors.nvidia.benchmark.text2image import t2i_timing
from litert.vendors.nvidia.benchmark.text2image import t2i_vram

TIMING_MARKER = 'OMNI_T2I_TIMING '
CONFIG_MARKER = 'OMNI_T2I_CONFIG '

# A marker is a word of its own: at the start of the line or after white
# space, and followed by white space or the end of the line. So
# `OMNI_T2I_TIMING_ENABLED=1` is not a marker line.
_MARKER_WORD = r'(?:^|(?<=\s))(?:%s)(?=\s|$)'
# The first of these in a stdout line decides what the line is.
MARKER_PATTERN = re.compile(
    _MARKER_WORD
    % '|'.join(re.escape(m.strip()) for m in (TIMING_MARKER, CONFIG_MARKER))
)
TIMING_KEYS = (
    'img_size',
    'steps',
    'seed',
    'init_ms',
    'text_encode_ms',
    'denoise_step_ms',
    'vae_decode_ms',
    'total_ms',
)

# What the runner and LiteRT's NVIDIA plugin log on stderr. The wording is
# theirs; these patterns are the only place that depends on it.
GRAPH_MARKER = 'OMNI_NPU_GRAPH '
_GRAPH_PATTERN = re.compile(_MARKER_WORD % re.escape(GRAPH_MARKER.strip()))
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
GUIDANCE_SCALE = 1.0
# An 8-bit image whose standard deviation is below this is flat.
DEGENERATE_STD = 2.0
LABEL_SECTIONS = ('precision', 'accelerator', 'settings')
# Value of the runner's `--model_name` flag per benchmark model.
RUNNER_MODEL_NAMES = types.MappingProxyType({
    'flux2-klein-4b': 'flux2-klein',
    'flux3-image-klein': 'flux3-klein',
    'bonsai-flux2': 'bonsai-flux2',
})

_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_MS_PER_S = 1000.0
_READER_JOIN_TIMEOUT_S = 10.0


class PreflightError(Exception):
  """An input of the run is missing or wrong; the runner was not started."""


class RunnerError(Exception):
  """The runner failed or its output broke the protocol."""


class DegenerateImageError(Exception):
  """A generated image is flat."""


def parse_timing_line(line: str) -> dict[str, Any] | None:
  """Extracts the timing object of an `OMNI_T2I_TIMING` line.

  The marker may stand anywhere in the line (for example behind a log
  prefix) as a word of its own; the payload is the rest of the line. The
  first marker of a line decides what the line is, so a marker word inside
  the payload of another marker changes nothing.

  Args:
    line: One line of the runner's stdout.

  Returns:
    The parsed JSON object, or None if the line is not a timing line.

  Raises:
    ValueError: If the line is a timing line but its payload is not a JSON
      object.
  """
  return _parse_marker_line(line, TIMING_MARKER)


def parse_config_line(line: str) -> dict[str, Any] | None:
  """Extracts the object of an `OMNI_T2I_CONFIG` line; see parse_timing_line."""
  return _parse_marker_line(line, CONFIG_MARKER)


def validate_timing(
    obj: Mapping[str, Any], img_size: int, steps: int, expected_seed: int
) -> Sequence[str]:
  """Checks a timing object against the request it answers.

  Args:
    obj: The parsed object of an `OMNI_T2I_TIMING` line.
    img_size: Image side the runner was asked for.
    steps: Denoising steps it was asked for.
    expected_seed: Seed of the image this line must describe.

  Returns:
    One message per finding; empty if the object is valid. Unknown keys are
    not findings.
  """
  missing = [key for key in TIMING_KEYS if key not in obj]
  if missing:
    return [f'missing key {key}' for key in missing]
  findings = []
  for key, expected in (
      ('img_size', img_size),
      ('steps', steps),
      ('seed', expected_seed),
  ):
    value = obj[key]
    if not isinstance(value, int) or isinstance(value, bool):
      findings.append(f'{key} is {value!r}, expected an integer')
    elif value != expected:
      findings.append(f'{key} is {value}, expected {expected}')
  step_values = obj['denoise_step_ms']
  if not isinstance(step_values, list):
    findings.append('denoise_step_ms is not a list')
    step_values = []
  elif len(step_values) != steps:
    findings.append(
        f'denoise_step_ms has {len(step_values)} entries, expected {steps}'
    )
  durations = [
      (key, obj[key])
      for key in ('init_ms', 'text_encode_ms', 'vae_decode_ms', 'total_ms')
  ] + [(f'denoise_step_ms[{i}]', value) for i, value in enumerate(step_values)]
  for key, value in durations:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
      findings.append(f'{key} is {value!r}, expected a finite number >= 0')
  return findings


def build_runner_argv(
    runner: str,
    model_name: str,
    model_path: str,
    backend: str,
    litert_dispatch_lib_dir: str | None,
    runner_cache_dir: str,
    img_size: int,
    steps: int,
    num_images: int,
    prompts: str,
    latents_file: str,
    output_path: str,
    prefix: Sequence[str] = (),
    extra: Sequence[str] = (),
) -> Sequence[str]:
  """Builds the command line of the runner.

  This is the only place that knows the runner's flags.

  Args:
    runner: The runner executable.
    model_name: Value of --model_name.
    model_path: The model bundle.
    backend: Value of --backend.
    litert_dispatch_lib_dir: Directory of the dispatch library; None omits the
      flag.
    runner_cache_dir: Directory for all of the runner's persistent caches.
    img_size: Image side in pixels.
    steps: Denoising steps.
    num_images: Images to generate in the one process; image `i` gets seed `i`.
    prompts: The prompt file.
    latents_file: The initial latent file.
    output_path: PNG path; with more than one image the runner inserts `_<iii>`
      before the extension.
    prefix: argv placed before the runner, for example an interpreter.
    extra: Arguments appended after the generated flags.

  Returns:
    The argv list.
  """
  argv = list(prefix) + [
      runner,
      f'--model_name={model_name}',
      f'--model_path={model_path}',
      f'--backend={backend}',
  ]
  if litert_dispatch_lib_dir:
    argv.append(f'--litert_dispatch_lib_dir={litert_dispatch_lib_dir}')
  argv += [
      f'--cache_dir={runner_cache_dir}',
      f'--img_size={img_size}',
      f'--steps={steps}',
      '--seed=0',
      f'--num_images={num_images}',
      f'--prompts_file={prompts}',
      f'--init_latent_path={latents_file}',
      f'--output_path={output_path}',
  ]
  return argv + list(extra)


def expected_png_paths(output_path: str, num_images: int) -> Sequence[str]:
  """Returns the PNG files the runner writes for `num_images` images."""
  if num_images == 1:
    return [output_path]
  stem, extension = os.path.splitext(output_path)
  return [f'{stem}_{index:03d}{extension}' for index in range(num_images)]


def scan_runner_stderr(
    text: str, cache_state: str
) -> tuple[dict[str, Any], list[str]]:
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
  warnings = []
  for line in text.splitlines():
    version = TENSORRT_RTX_VERSION_PATTERN.search(line)
    if version and info['tensorrt_rtx'] is None:
      info['tensorrt_rtx'] = {
          'runtime_version': version.group(1),
          'headers_version': version.group(2),
          'library': version.group(3),
      }
    try:
      graph = _parse_marker_line(line, GRAPH_MARKER, _GRAPH_PATTERN)
    except ValueError:
      logging.warning('unreadable %s line: %r', GRAPH_MARKER.strip(), line)
      graph = None
    if graph is not None:
      info['graphs'].append(graph)
      accelerated = graph.get('fully_accelerated')
      if isinstance(accelerated, bool) and not accelerated:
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
  if cache_state == t2i_result.CACHE_WARM and info['compiled_partitions']:
    warnings.append(WARNING_WARM_RUN_COMPILED_PARTITIONS)
  return info, warnings


def read_png_size(path: str) -> tuple[int, int]:
  """Returns `(width, height)` of a PNG file from its header.

  Args:
    path: The file.

  Raises:
    ValueError: If the file is empty or does not start like a PNG file.
    OSError: If it cannot be read.
  """
  with open(path, 'rb') as f:
    head = f.read(24)
  if len(head) < 24 or head[:8] != _PNG_SIGNATURE or head[12:16] != b'IHDR':
    raise ValueError(f'{path}: not a PNG file ({len(head)} header bytes)')
  width, height = struct.unpack('>II', head[16:24])
  return width, height


def png_pixel_stats(path: str) -> dict[str, Any] | None:
  """Statistics of the pixels of a PNG file, read as 8-bit RGB.

  Args:
    path: The file.

  Returns:
    `mean`, `std`, `min`, `max` over all values and `finite` (always true for
    an 8-bit image), or None if NumPy or Pillow is not installed.
  """
  try:
    # Loaded by name: a bare stdlib interpreter can still drive the runner.
    np = importlib.import_module('numpy')
    pil_image = importlib.import_module('PIL.Image')
  except ImportError:
    # A bare interpreter can still drive the runner; the statistics are then
    # recorded as unavailable.
    return None
  with pil_image.open(path) as image:
    pixels = np.asarray(image.convert('RGB'))
  return {
      'mean': float(pixels.mean()),
      'std': float(pixels.std()),
      'min': int(pixels.min()),
      'max': int(pixels.max()),
      'finite': True,
  }


@dataclasses.dataclass(frozen=True)
class Plan:
  """Everything a run needs, resolved and checked before it starts.

  Attributes:
    config: The planned `config` section of the result.
    inputs: The planned `inputs` section of the result.
    config_id: Configuration id including the cache state.
    schedule: The images the runner must generate.
    prompts: The prompts, by prompt index.
    runner_argv: The command line of the runner.
    child_env: Environment variables added for the runner.
    output_path: Value of the runner's --output_path.
    warnings: Warnings found while planning.
  """

  config: dict[str, Any]
  inputs: dict[str, Any]
  config_id: str
  schedule: list[t2i_protocol.ImageRequest]
  prompts: list[str]
  runner_argv: Sequence[str]
  child_env: dict[str, str]
  output_path: str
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
        'warnings': self.warnings,
    }


def build_plan(args: argparse.Namespace) -> Plan:
  """Resolves and checks every input of a run without creating anything.

  Args:
    args: The parsed command line.

  Returns:
    The plan.

  Raises:
    PreflightError: Naming the input that is missing or wrong.
  """
  out_dir = os.path.abspath(args.out_dir)
  runner_cache_dir = os.path.abspath(args.runner_cache_dir)
  try:
    schedule = t2i_protocol.build_schedule(args.num_warmup, args.num_timed)
    prompts, prompts_record, warnings = t2i_run.plan_prompts(args.prompts)
    latents_path, _, latents_record, latents_warnings = t2i_run.plan_latents(
        args.latents_dir,
        args.latents_file,
        args.height,
        args.width,
        len(schedule),
    )
  except (ValueError, OSError) as e:
    raise PreflightError(str(e)) from e
  warnings += latents_warnings
  for what, path in (('runner', args.runner), ('model', args.model_path)):
    if not os.path.isfile(path):
      raise PreflightError(f'{path}: {what} file not found')
  if args.litert_dispatch_lib_dir and not os.path.isdir(
      args.litert_dispatch_lib_dir
  ):
    raise PreflightError(
        f'{args.litert_dispatch_lib_dir}: dispatch library directory not found'
    )
  if args.cache_state == t2i_result.CACHE_WARM and not os.path.isdir(
      runner_cache_dir
  ):
    raise PreflightError(
        f'{runner_cache_dir}: a warm run needs the cache directory of a'
        ' previous run'
    )
  labels = _parse_labels(args.label)
  config = {
      'backend': t2i_result.BACKEND_LITERT,
      'mode': args.backend,
      'variant': args.variant or None,
      'model': args.model,
      'height': args.height,
      'width': args.width,
      'batch': BATCH,
      'steps': args.steps,
      'guidance_scale': (
          None
          if args.model in t2i_timing.MODELS_WITHOUT_GUIDANCE_SCALE
          else GUIDANCE_SCALE
      ),
      'max_sequence_length': args.max_sequence_length,
      'num_warmup': args.num_warmup,
      'num_timed': args.num_timed,
      'cache_state': args.cache_state,
      'env_name': args.env_name,
      'precision': {
          **dict.fromkeys(t2i_result.STAGE_KEYS, t2i_result.UNKNOWN),
          **labels['precision'],
      },
      'accelerator': {
          **dict.fromkeys(t2i_result.STAGE_KEYS, t2i_result.UNKNOWN),
          **labels['accelerator'],
      },
      'settings': {
          **dict.fromkeys(t2i_result.SETTINGS_KEYS, t2i_result.UNKNOWN),
          **labels['settings'],
      },
  }
  output_path = os.path.join(out_dir, t2i_result.IMAGES_DIR, 'img.png')
  runner_argv = build_runner_argv(
      runner=os.path.abspath(args.runner),
      model_name=args.model_name,
      model_path=os.path.abspath(args.model_path),
      backend=args.backend,
      litert_dispatch_lib_dir=(
          os.path.abspath(args.litert_dispatch_lib_dir)
          if args.litert_dispatch_lib_dir
          else None
      ),
      runner_cache_dir=runner_cache_dir,
      img_size=args.height,
      steps=args.steps,
      num_images=len(schedule),
      prompts=prompts_record['path'],
      latents_file=latents_path,
      output_path=output_path,
      prefix=args.runner_prefix,
      extra=args.extra_runner_arg,
  )
  child_env = {}
  for item in args.child_env:
    key, _, value = item.partition('=')
    child_env[key] = value
  inputs = {
      'prompts': prompts_record,
      'latents': latents_record,
      'model': {
          **_file_record(args.model_path, name=args.model),
          'runner_model_name': args.model_name,
      },
      'external_code': None,
      'runner': {
          **_file_record(args.runner),
          'prefix': list(args.runner_prefix),
          'extra_args': list(args.extra_runner_arg),
          'child_env': child_env,
      },
  }
  return Plan(
      config=config,
      inputs=inputs,
      config_id=t2i_protocol.config_id(
          t2i_result.BACKEND_LITERT,
          args.backend,
          args.variant,
          args.model,
          args.height,
          args.width,
          args.max_sequence_length,
          args.env_name,
          args.cache_state,
      ),
      schedule=schedule,
      prompts=prompts,
      runner_argv=runner_argv,
      child_env=child_env,
      output_path=output_path,
      warnings=warnings,
  )


class _RunnerOutput:
  """Copies the runner's stdout to a file and keeps its marker lines."""

  def __init__(self, stream: Any, log_path: str):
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
        if MARKER_PATTERN.search(line):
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
  fingerprint = t2i_result.input_fingerprint(plan.config, plan.inputs)
  try:
    state = t2i_result.prepare_run_dir(
        out_dir, plan.config_id, fingerprint, args.force
    )
  except (ValueError, OSError) as e:
    print(f'bench_litert: preflight failed: {e}', file=sys.stderr)
    return t2i_result.EXIT_PREFLIGHT
  if state == t2i_result.RUN_ALREADY_COMPLETE:
    print(f'ALREADY_COMPLETE {out_dir}')
    return t2i_result.EXIT_OK
  real_stdout = (
      t2i_result.capture_console(out_dir)
      if capture_console and not args.no_capture_console
      else None
  )
  t2i_result.setup_logging(os.path.join(out_dir, t2i_result.LOG_NAME))
  run = _Run(args, plan, out_dir, fingerprint)
  exit_status = run.execute()
  t2i_run.emit_result_line(real_stdout, out_dir, run.status, exit_status)
  return exit_status


class _Run:
  """One attempt at a planned run: its result, sampler and runner child."""

  def __init__(
      self, args: argparse.Namespace, plan: Plan, out_dir: str, fingerprint: str
  ):
    self._args = args
    self._plan = plan
    self._out_dir = out_dir
    self._cache_dir = os.path.abspath(args.runner_cache_dir)
    self._smi_command = args.nvidia_smi_cmd or None
    self._sampler = t2i_vram.NvidiaSmiSampler(
        gpu_index=args.gpu_index,
        interval_ms=args.vram_interval_ms,
        command=self._smi_command,
    )
    self._phase = t2i_result.PHASE_PREFLIGHT
    self._valid_lines = 0
    result = t2i_result.empty_result()
    result['run'] = {
        'run_id': t2i_result.new_run_id(),
        'config_id': plan.config_id,
        'input_fingerprint': fingerprint,
        'script': os.path.basename(__file__),
        'argv': list(sys.argv[1:] if args.argv is None else args.argv),
        'started_utc': t2i_result.utc_now(),
        'finished_utc': None,
        'hostname': socket.gethostname(),
        'attempt': t2i_result.attempt_number(out_dir),
    }
    result['config'] = json.loads(json.dumps(plan.config))
    result['inputs'] = plan.inputs
    result['software'] = t2i_result.software_info(('numpy', 'pillow'))
    result['software']['runner'] = {
        'path': plan.inputs['runner']['path'],
        'bytes': plan.inputs['runner']['bytes'],
        'sha256': plan.inputs['runner']['sha256'],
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
    exit_status = t2i_result.EXIT_OK
    try:
      self._preflight()
      self._phase = t2i_result.PHASE_INIT
      self._run_runner()
      self._phase = t2i_result.PHASE_FINALIZE
      result['status'] = t2i_result.STATUS_OK
    # Whatever failed, the result file must record it.
    except (Exception, KeyboardInterrupt) as e:  # pylint: disable=broad-exception-caught
      logging.exception('run failed in phase %s', self._phase)
      result['status'] = t2i_result.STATUS_FAILED
      result['error'] = t2i_result.error_record(self._phase, e)
      exit_status = t2i_run.exit_status_for_phase(self._phase)
    try:
      self._finalize()
    # Finalize errors must still be recorded in result.json before exit.
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.exception('could not finalize the result')
      result['status'] = t2i_result.STATUS_FAILED
      if result['error'] is None:
        result['error'] = t2i_result.error_record(t2i_result.PHASE_FINALIZE, e)
      exit_status = exit_status or t2i_result.EXIT_INTERNAL
    return t2i_run.write_result(self._out_dir, result, exit_status)

  def _preflight(self) -> None:
    """Cache state, VRAM baseline and the GPU's state."""
    args = self._args
    result = self._result
    state = t2i_result.apply_cache_state(
        self._cache_dir,
        args.cache_state,
        t2i_result.cache_owner(self._plan.config_id),
    )
    result['cache'] = {
        'dir': self._cache_dir,
        'state': args.cache_state,
        'files_before': state['files_before'],
        'files_after': [],
    }
    os.makedirs(os.path.join(self._out_dir, t2i_result.IMAGES_DIR))
    t2i_result.write_json_atomic(
        os.path.join(self._out_dir, RUNNER_ARGV_NAME),
        {'argv': self._plan.runner_argv, 'child_env': self._plan.child_env},
    )
    self._sampler.start()
    if not self._sampler.wait_for_idle_baseline():
      logging.warning(
          'the GPU did not settle at or below %d %% utilization within %g s,'
          ' or nvidia-smi gives no samples; the idle baseline is what the'
          ' last samples show',
          t2i_vram.IDLE_UTILIZATION_PCT,
          t2i_vram.IDLE_SETTLE_TIMEOUT_S,
      )
    self._sampler.mark(t2i_vram.MARK_IDLE_END)
    gpu = t2i_run.gpu_snapshot(args.gpu_index, self._smi_command)
    result['gpu'].update({
        'name': gpu['name'],
        'driver_version': gpu['driver_version'],
        'memory_total_mib': gpu['memory_total_mib'],
        'start': gpu,
    })
    warnings, idle_utilization = t2i_run.gpu_start_warnings(
        self._sampler, gpu, [os.getpid()]
    )
    result['warnings'] += warnings
    if t2i_run.WARNING_GPU_BUSY in warnings and args.strict_gpu_idle:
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
    # protocol, the exit status, a missing line, a bad image.
    problem = self._record_lines(output.marker_lines, spawned_s, exited_s)
    if self._valid_lines:
      # From here on whatever fails, fails after the runner generated.
      self._phase = t2i_result.PHASE_GENERATE
    image_problem = self._check_images()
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
      problem = image_problem
    if problem is not None:
      raise RunnerError(f'{problem}; see {RUNNER_STDERR_NAME}')
    degenerate = [
        image['index']
        for image in self._result['images']
        if image['degenerate']
    ]
    if degenerate:
      raise DegenerateImageError(f'degenerate images: {degenerate}')

  def _record_lines(
      self,
      marker_lines: Sequence[tuple[float, str]],
      spawned_s: float,
      exited_s: float,
  ) -> str | None:
    """Turns the runner's marker lines into image records.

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
    problem = None
    last_received_s = exited_s
    for received_s, line in marker_lines:
      try:
        config = parse_config_line(line)
        timing = parse_timing_line(line) if config is None else None
      except ValueError as e:
        problem = str(e)
        break
      if config is not None:
        runner['config'] = config
        continue
      if timing is None:
        continue
      position = self._valid_lines
      if position >= len(schedule):
        problem = (
            f'more than the expected {len(schedule)} timing lines were printed'
        )
        break
      request = schedule[position]
      findings = validate_timing(timing, args.height, args.steps, request.seed)
      if findings:
        problem = f'timing line {position} is invalid: ' + '; '.join(findings)
        break
      if position == 0:
        runner['spawn_to_first_timing_ms'] = (
            received_s - spawned_s
        ) * _MS_PER_S
        result['init']['total_ms'] = timing['init_ms']
        # The first image ended when its line arrived, so the runner's init
        # ended one image time earlier.
        self._sampler.mark(
            t2i_vram.MARK_INIT_END,
            max(spawned_s, received_s - timing['total_ms'] / _MS_PER_S),
        )
      elif (
          timing['init_ms'] != result['init']['total_ms']
          and WARNING_INIT_MS_NOT_CONSTANT not in result['warnings']
      ):
        result['warnings'].append(WARNING_INIT_MS_NOT_CONSTANT)
      result['images'].append(self._image_record(request, timing))
      self._valid_lines += 1
      last_received_s = received_s
    if self._valid_lines:
      self._sampler.mark(t2i_vram.MARK_GENERATE_END, last_received_s)
    self._apply_runner_config(runner['config'])
    return problem

  def _image_record(
      self, request: t2i_protocol.ImageRequest, timing: Mapping[str, Any]
  ) -> dict[str, Any]:
    """Builds the record of one image from its timing line."""
    prompt = self._plan.prompts[request.prompt_index]
    png_path = expected_png_paths(
        self._plan.output_path, len(self._plan.schedule)
    )[request.index]
    return {
        'index': request.index,
        'kind': request.kind,
        'seed': request.seed,
        'prompt_index': request.prompt_index,
        'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        'latent_slice': request.latent_slice,
        'text_encode_ms': timing['text_encode_ms'],
        'denoise_step_ms': list(timing['denoise_step_ms']),
        'vae_decode_ms': timing['vae_decode_ms'],
        'total_ms': timing['total_ms'],
        'postprocess_ms': None,
        'png_ms': None,
        'png': os.path.relpath(png_path, self._out_dir),
        'png_sha256': None,
        'pixel_stats': None,
        'degenerate': None,
        'extra': {
            key: value
            for key, value in timing.items()
            if key not in TIMING_KEYS
        },
    }

  def _check_images(self) -> str | None:
    """Checks the PNG of every recorded image; returns what is wrong."""
    args = self._args
    result = self._result
    statistics_available = True
    for image in result['images']:
      path = os.path.join(self._out_dir, image['png'])
      if not os.path.isfile(path):
        return f'{image["png"]}: the runner did not write the image'
      try:
        size = read_png_size(path)
      except ValueError as e:
        return str(e)
      except OSError as e:
        return f'{image["png"]}: cannot be read: {e}'
      if size != (args.width, args.height):
        return (
            f'{image["png"]}: the image is {size[0]}x{size[1]}, expected'
            f' {args.width}x{args.height}'
        )
      try:
        image['png_sha256'] = t2i_protocol.sha256_file(path)
        stats = png_pixel_stats(path) if statistics_available else None
      # Pillow reports a damaged file with OSError, SyntaxError, ValueError
      # and others, depending on where the damage is. Whatever it is, the
      # runner wrote an image that cannot be decoded.
      except Exception as e:  # pylint: disable=broad-exception-caught
        return (
            f'{image["png"]}: cannot be decoded as an image:'
            f' {type(e).__name__}: {e}'
        )
      if stats is None:
        statistics_available = False
        continue
      image['pixel_stats'] = stats
      image['degenerate'] = stats['std'] < DEGENERATE_STD
    if not statistics_available:
      result['warnings'].append(WARNING_PIXEL_STATS_UNAVAILABLE)
    return None

  def _apply_runner_config(self, runner_config: Any) -> None:
    """Fills labels the command line left unknown from OMNI_T2I_CONFIG."""
    if not isinstance(runner_config, dict):
      return
    config = self._result['config']
    for section in LABEL_SECTIONS:
      reported = runner_config.get(section)
      if not isinstance(reported, dict):
        continue
      for key, value in reported.items():
        if config[section].get(key, t2i_result.UNKNOWN) == t2i_result.UNKNOWN:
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
      gpu_end = t2i_run.guarded_step(
          result,
          'gpu_snapshot',
          lambda: t2i_run.gpu_snapshot(self._args.gpu_index, self._smi_command),
      )
      if gpu_end is not None:
        result['gpu']['end'] = gpu_end
      t2i_run.guarded_step(result, 'vram', self._finalize_vram)
      t2i_run.guarded_step(result, 'cache', self._finalize_cache)
    finally:
      self._sampler.stop()
      result['summary'] = t2i_result.expected_summary(result)
      result['run']['finished_utc'] = t2i_result.utc_now()

  def _finalize_vram(self) -> None:
    """Stops the sampler and fills the `vram` section and its CSV files."""
    vram, warnings = t2i_run.finish_vram(self._sampler, self._out_dir)
    self._result['vram'] = vram
    self._result['warnings'] += warnings

  def _finalize_cache(self) -> None:
    """Lists the cache directory as the runner left it."""
    cache = self._result['cache']
    if cache is None:
      return
    cache['files_after'] = [
        entry
        for entry in t2i_result.list_files(self._cache_dir)
        if entry['path'] != t2i_result.CACHE_MARKER
    ]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('--runner', required=True, help='The omni_runner binary.')
  parser.add_argument('--model_path', required=True, help='The model bundle.')
  latents = parser.add_mutually_exclusive_group(required=True)
  latents.add_argument(
      '--latents_dir',
      help=(
          'Directory of the latent files; the file name follows from the'
          ' resolution.'
      ),
  )
  latents.add_argument('--latents_file', help='The initial latent file.')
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
      choices=(t2i_result.CACHE_COLD, t2i_result.CACHE_WARM),
      help='cold empties --runner_cache_dir, warm requires its caches.',
  )
  parser.add_argument('--height', type=int, required=True)
  parser.add_argument('--width', type=int, required=True)
  parser.add_argument(
      '--max_sequence_length',
      type=int,
      required=True,
      choices=(80, 256, 512),
      help=(
          'Text length of the bundle. A label only: the bundle fixes it; it'
          ' is recorded to match the run with PyTorch rows.'
      ),
  )
  parser.add_argument(
      '--model',
      default='flux2-klein-4b',
      help=(
          'Name of the model in the benchmark, as on the PyTorch side; it'
          ' puts the run into the same tables.'
      ),
  )
  parser.add_argument(
      '--model_name',
      default=None,
      help=(
          "Value of the runner's --model_name flag (default: mapped from"
          ' --model via RUNNER_MODEL_NAMES, or --model itself if unlisted; an'
          ' explicit value always wins).'
      ),
  )
  parser.add_argument('--backend', default='npu')
  parser.add_argument('--litert_dispatch_lib_dir')
  parser.add_argument(
      '--prompts',
      default=os.path.join(
          os.path.dirname(os.path.abspath(__file__)), 'prompts.txt'
      ),
      help='Prompt file (default: prompts.txt beside this script).',
  )
  parser.add_argument(
      '--steps',
      type=int,
      default=None,
      help='Denoising steps per image (default: the formal count of --model).',
  )
  parser.add_argument('--num_warmup', type=int, default=2)
  parser.add_argument('--num_timed', type=int, default=10)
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
  parser.add_argument('--timeout_s', type=float, default=1800.0)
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
  args.model_name = args.model_name or RUNNER_MODEL_NAMES.get(
      args.model, args.model
  )
  if args.steps is None:
    args.steps = t2i_timing.formal_steps(args.model)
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
    return e.code if isinstance(e.code, int) else t2i_result.EXIT_USAGE
  try:
    plan = build_plan(args)
  except PreflightError as e:
    print(f'bench_litert: preflight failed: {e}', file=sys.stderr)
    return t2i_result.EXIT_PREFLIGHT
  if args.dry_run:
    print(json.dumps(plan.summary(), indent=2))
    return t2i_result.EXIT_OK
  return execute(args, plan, capture_console)


def _parse_marker_line(
    line: str, marker: str, pattern: re.Pattern[str] = MARKER_PATTERN
) -> dict[str, Any] | None:
  """Returns the JSON object of a line whose first marker is `marker`.

  Args:
    line: The line.
    marker: The marker wanted.
    pattern: Matches the markers that can decide what the line is.

  Returns:
    The object, or None if the first marker of the line is not `marker`.

  Raises:
    ValueError: If the payload after the marker is not a JSON object.
  """
  word = marker.strip()
  match = pattern.search(line)
  if match is None or match.group(0) != word:
    return None
  payload = line[match.end() :].strip()
  try:
    obj = json.loads(payload)
  except json.JSONDecodeError as e:
    raise ValueError(
        f'{word} line with a payload that is not JSON: {line!r}'
    ) from e
  if not isinstance(obj, dict):
    raise ValueError(f'{word} line whose payload is not an object: {line!r}')
  return obj


def _parse_labels(items: Sequence[str]) -> dict[str, dict[str, str]]:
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
    if section != 'settings' and key not in t2i_result.STAGE_KEYS:
      raise ValueError(
          f'--label {item!r}: the stage must be one of'
          f' {", ".join(t2i_result.STAGE_KEYS)}'
      )
    labels[section][key] = value
  return labels


def _usage_problem(args: argparse.Namespace) -> str | None:
  """Returns what is wrong with the combination of arguments, or None."""
  if args.height != args.width:
    return '--height and --width must be equal: the runner has one --img_size'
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
    t2i_protocol.latent_grid(args.height, args.width)
    t2i_protocol.config_id(
        t2i_result.BACKEND_LITERT,
        args.backend,
        args.variant,
        args.model,
        args.height,
        args.width,
        args.max_sequence_length,
        args.env_name,
        args.cache_state,
    )
  except ValueError as e:
    return str(e)
  return None


def _file_record(path: str, name: str | None = None) -> dict[str, Any]:
  """Returns path, size and sha256 of a file, with an optional name."""
  record: dict[str, Any] = {} if name is None else {'name': name}
  record.update({
      'path': os.path.abspath(path),
      'bytes': os.path.getsize(path),
      'sha256': t2i_protocol.sha256_file(path),
  })
  return record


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
