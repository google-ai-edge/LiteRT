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
"""LiteRT side of the LTX-2.5 text-to-video + audio benchmark (stdlib only).

Runs the LiteRT T2V runner once for one configuration, has it generate all clips
of the benchmark in that one process, and writes a `t2v-bench-result/1` result
directory from what the runner reports. The runner command line is data-driven
from `protocol.DEFAULT_RUNNER_ARGV` (or `--runner_profile FILE.json`):

  <prefix...> <runner> --model_name=... --model_path=... --backend=...
      [--litert_dispatch_lib_dir=...] --cache_dir=<runner_cache_dir>
      --pipeline=<one_stage|two_stage> --prompts_file=<prompts>
      --width=<W> --height=<H> --num_frames=<F> --fps=<fps> --steps=<steps>
      --seed=0 --num_videos=<N> [--init_video_noise_path=...]
      [--init_audio_noise_path=...] [--step_video_noise_path=...]
      [--step_audio_noise_path=...] --output_dir=<out_dir>/outputs <extra...>

The runner prints one flushed line per clip on stdout,

  OMNI_T2V_TIMING {"schema_version":0,"pipeline":..,"width":..,"height":..,
                   "num_frames":..,"fps":..,"audio_sample_rate":..,"steps":..,
                   "seed":..,"init_ms":..,"text_encode_ms":..,
                   "denoise_step_ms":[..],"denoise_ms":..,
                   "video_vae_decode_ms":..,"audio_vae_decode_ms":..,
                   "total_ms":..}

and optional `OMNI_T2V_CONFIG {...}` and `OMNI_T2V_STAGE {...}` lines. Clip `i`
must use seed `i`, prompt `i mod 4` and canonical noise slice `i`, as on the
PyTorch side. Output of clip `i` is `outputs/clip_<iii>/frame_<00000..F-1>.png`
and `outputs/clip_<iii>/audio.wav` (PCM16, stereo or mono, sample rate matching
`audio_sample_rate`).

Nothing is dropped silently: a timing line that does not parse or validate, a
missing or extra line, a missing/wrongly sized frame, a missing/invalid/silent
WAV, a degenerate clip, a non-zero exit status or a timeout fails the run. The
runner's stdout and stderr are kept verbatim in `runner_stdout.log` and
`runner_stderr.log`.

When run as a program, stdout and stderr of this process are redirected into
`<out_dir>/console.log` once the run directory exists (`--no_capture_console`
turns this off), and the last line on the real stdout is

  RESULT <path of result.json> status=<ok|failed> exit=<status>

Exit status: 0 success, 1 internal error, 2 usage, 3 preflight failure,
4 the runner failed before its first valid timing line, 5 failure after it.
"""

import argparse
import array
from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import importlib
import json
import logging
import math
import operator
import os
import re
import signal
import socket
import string
import struct
import subprocess
import sys
import threading
import time
from typing import Any
import wave

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import run as run_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import vram as vram_mod

# A marker is a word of its own: at the start of the line or after white space,
# and followed by white space or the end of the line.
_MARKER_WORD = r'(?:^|(?<=\s))(?:%s)(?=\s|$)'
MARKER_PATTERN = re.compile(
    _MARKER_WORD % '|'.join(re.escape(m) for m in protocol.ALL_MARKERS)
)

# What the runner and LiteRT's NVIDIA plugin log on stderr.
GRAPH_MARKER = 'OMNI_NPU_GRAPH'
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
MAX_STAGE_EVENTS = 1000

WARNING_INIT_MS_NOT_CONSTANT = 'INIT_MS_NOT_CONSTANT'
WARNING_PIXEL_STATS_UNAVAILABLE = 'PIXEL_STATS_UNAVAILABLE'
WARNING_WARM_RUN_COMPILED_PARTITIONS = 'WARM_RUN_COMPILED_PARTITIONS'
WARNING_GRAPH_NOT_FULLY_ACCELERATED = 'NPU_GRAPH_NOT_FULLY_ACCELERATED'
WARNING_QUIET_AUDIO = result_mod.WARNING_QUIET_AUDIO

RUNNER_STDOUT_NAME = 'runner_stdout.log'
RUNNER_STDERR_NAME = 'runner_stderr.log'
RUNNER_ARGV_NAME = 'runner_argv.json'
BATCH = 1
CFG_SCALE = 1.0
LABEL_SECTIONS = ('precision', 'accelerator', 'settings')

_HANDLED_TIMING_KEYS = frozenset(
    protocol.TIMING_REQUIRED_KEYS
    + ('upscale_ms', 'write_ms')
    + protocol.TIMING_STAGE_LOAD_KEYS
    + protocol.TIMING_STAGE_UNLOAD_KEYS
)
_FORMATTER = string.Formatter()
_MS_PER_S = 1000.0
_READER_JOIN_TIMEOUT_S = 10.0
_WAV_CHUNK_FRAMES = 65536
_PCM16_SCALE = 32768.0
_AUDIO_RMS_FLOOR = 1e-12


class PreflightError(Exception):
  """An input of the run is missing or wrong; the runner was not started."""


class RunnerError(Exception):
  """The runner failed or its output broke the protocol."""


class DegenerateClipError(Exception):
  """A generated clip has flat video or silent/non-finite audio."""


def parse_timing_line(line: str) -> dict[str, Any] | None:
  """Extracts the JSON object of an `OMNI_T2V_TIMING` line.

  Args:
    line: One line of the runner output.

  Returns:
    The parsed JSON object, or None if the first marker of the line is not
    `OMNI_T2V_TIMING`.
  """
  return protocol.parse_marker_line(line, protocol.TIMING_MARKER)


def parse_config_line(line: str) -> dict[str, Any] | None:
  """Extracts the JSON object of an `OMNI_T2V_CONFIG` line.

  Args:
    line: One line of the runner output.

  Returns:
    The parsed JSON object, or None if the first marker of the line is not
    `OMNI_T2V_CONFIG`.
  """
  return protocol.parse_marker_line(line, protocol.CONFIG_MARKER)


def parse_stage_line(line: str) -> str | None:
  """Returns `line` verbatim if its first marker is `OMNI_T2V_STAGE`.

  Args:
    line: One line of the runner output.

  Returns:
    The line without its line ending, or None if the line has no marker or
    its first marker is not `OMNI_T2V_STAGE`.
  """
  match = MARKER_PATTERN.search(line)
  if match is None or match.group(0) != protocol.STAGE_MARKER:
    return None
  return line.rstrip('\r\n')


def load_runner_profile(path: str) -> tuple[tuple[str, ...], str]:
  """Loads and validates a `--runner_profile` JSON file.

  Args:
    path: Path to a JSON object `{"argv": [...], "output": "..."}` where
      `"output"` is optional and defaults to `protocol.DEFAULT_RUNNER_OUTPUT`.

  Returns:
    `(argv_templates, output_template)`.

  Raises:
    ValueError: If the file cannot be read, is malformed JSON, lacks a valid
      `argv` list of strings, has a non-string `output`, references an unknown
      placeholder, or references `{output_dir}` inside `output`.
  """
  try:
    with open(path, encoding='utf-8') as f:
      data = protocol.loads_strict_json(f.read())
  except (OSError, json.JSONDecodeError, ValueError) as e:
    raise ValueError(f'--runner_profile {path}: cannot read JSON: {e}') from e
  if not isinstance(data, dict):
    raise ValueError(
        f'--runner_profile {path}: top level must be a JSON object'
    )
  if 'argv' not in data:
    raise ValueError(f'--runner_profile {path}: missing required key "argv"')
  argv = data['argv']
  if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
    raise ValueError(
        f'--runner_profile {path}: "argv" must be a list of strings'
    )
  output = data.get('output')
  if output is None:
    output_template = protocol.DEFAULT_RUNNER_OUTPUT
  elif not isinstance(output, str) or not output:
    raise ValueError(
        f'--runner_profile {path}: "output" must be a non-empty string'
    )
  else:
    output_template = output
  protocol.validate_runner_templates(argv, output_template)
  output_fields = [
      name
      for _, name, _, _ in _FORMATTER.parse(output_template)
      if name is not None
  ]
  if 'output_dir' in output_fields:
    raise ValueError(
        f'--runner_profile {path}: "output" template must not reference'
        ' {output_dir}'
    )
  return tuple(argv), output_template


def build_runner_argv(
    runner: str,
    placeholders: Mapping[str, Any],
    templates: Sequence[str] = protocol.DEFAULT_RUNNER_ARGV,
    prefix: Sequence[str] = (),
    extra: Sequence[str] = (),
) -> list[str]:
  """Builds the runner argv from `templates` and `placeholders`."""
  return (
      list(prefix)
      + [runner]
      + protocol.render_runner_argv(templates, placeholders)
      + list(extra)
  )


def expected_clip_dir(output_dir: str, index: int) -> str:
  """Returns the directory where the runner writes clip `index`."""
  return os.path.join(output_dir, f'clip_{index:03d}')


def expected_frame_paths(clip_dir: str, num_frames: int) -> list[str]:
  """Returns the ordered PNG paths for a clip of `num_frames` frames."""
  return [
      os.path.join(clip_dir, f'frame_{frame_idx:05d}.png')
      for frame_idx in range(num_frames)
  ]


def expected_audio_path(clip_dir: str) -> str:
  """Returns the WAV path for a clip."""
  return os.path.join(clip_dir, 'audio.wav')


def scan_runner_stderr(
    text: str, cache_state: str
) -> tuple[dict[str, Any], list[str]]:
  """Collects what the runner and the NVIDIA plugin log on stderr.

  Best effort: a stderr without any of these lines gives empty fields.

  Args:
    text: Content of the runner's stderr.
    cache_state: `'cold'` or `'warm'`.

  Returns:
    `(info, warnings)` where `info` has `tensorrt_rtx`, `graphs`,
    `compiled_partitions`, `engine_build_s`, `aot_persisted`, `aot_mapped`,
    and `cuda_graph_lines` (capped at 50, verbatim).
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
          line, GRAPH_MARKER, markers=(GRAPH_MARKER,)
      )
    except ValueError:
      logging.warning('unreadable %s line: %r', GRAPH_MARKER, line)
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
  if cache_state == result_mod.CACHE_WARM and info['compiled_partitions']:
    warnings.append(WARNING_WARM_RUN_COMPILED_PARTITIONS)
  return info, warnings


def clip_pixel_stats(frame_paths: Sequence[str]) -> dict[str, Any] | None:
  """Statistics of 8-bit RGB pixels across all frames of a clip.

  Args:
    frame_paths: Ordered PNG frame files of one clip.

  Returns:
    `mean`, `std`, `min`, `max` and `finite`, or None if NumPy or Pillow is not
    installed.
  """
  if not frame_paths:
    raise ValueError('clip has no frames')
  try:
    np: Any = importlib.import_module('numpy')
    pil_image: Any = importlib.import_module('PIL.Image')
  except ImportError:
    return None
  total_count = 0
  total_sum = 0
  total_sum_sq = 0
  min_val: int | None = None
  max_val: int | None = None
  for path in frame_paths:
    with pil_image.open(path) as image:
      pixels = np.asarray(image.convert('RGB'), dtype=np.uint8)
    values = pixels.astype(np.int64)
    total_count += int(values.size)
    total_sum += int(values.sum())
    total_sum_sq += int((values * values).sum())
    frame_min = int(pixels.min())
    frame_max = int(pixels.max())
    min_val = frame_min if min_val is None else min(min_val, frame_min)
    max_val = frame_max if max_val is None else max(max_val, frame_max)
  if total_count == 0 or min_val is None or max_val is None:
    raise ValueError('clip frames contain no pixels')
  mean = total_sum / total_count
  variance = (total_sum_sq * total_count - total_sum * total_sum) / (
      total_count * total_count
  )
  std = math.sqrt(max(0.0, variance))
  return {
      'mean': mean,
      'std': std,
      'min': min_val,
      'max': max_val,
      'finite': True,
  }


def wav_audio_stats(path: str) -> dict[str, Any]:
  """Computes RMS (dBFS), peak amplitude and finiteness of a PCM16 WAV file.

  Uses the standard library only (`wave`, `array`, `math`) so silent/degenerate
  audio (stereo or mono, any sample rate) is always caught even without NumPy.

  Args:
    path: Path to a 16-bit uncompressed PCM WAV file.

  Returns:
    `{'rms_dbfs': float, 'peak': float, 'finite': bool}` where values are
    normalized by `32768.0` (`int16 / 32768.0`). `rms_dbfs` is floored at
    `20 * log10(1e-12) = -240.0` so strict JSON never sees `-inf`.

  Raises:
    ValueError: If the WAV is not 16-bit PCM, has 0 frames, or is truncated.
  """
  try:
    with wave.open(path, 'rb') as wf:
      comp = wf.getcomptype()
      if comp != 'NONE':
        raise ValueError(f'{path}: unsupported compressed WAV type {comp!r}')
      sample_width = wf.getsampwidth()
      channels = wf.getnchannels()
      num_frames = wf.getnframes()
      if sample_width != 2:
        raise ValueError(
            f'{path}: sample width is {sample_width * 8}-bit, expected 16-bit'
            ' PCM'
        )
      if num_frames < 1 or channels < 1:
        raise ValueError(
            f'{path}: invalid WAV length frames={num_frames},'
            f' channels={channels}'
        )
      expected_samples = num_frames * channels
      total_samples = 0
      sum_sq = 0
      peak_int = 0
      while True:
        raw = wf.readframes(_WAV_CHUNK_FRAMES)
        if not raw:
          break
        if len(raw) % 2 != 0:
          raise ValueError(f'{path}: odd byte count in PCM16 WAV payload')
        samples = array.array('h')
        samples.frombytes(raw)
        if sys.byteorder == 'big':
          samples.byteswap()
        if not samples:
          continue
        total_samples += len(samples)
        lo = min(samples)
        hi = max(samples)
        chunk_peak = max(-lo, hi)
        if chunk_peak > peak_int:
          peak_int = chunk_peak
        sum_sq += int(sum(map(operator.mul, samples, samples)))
  except (wave.Error, EOFError, struct.error) as e:
    raise ValueError(f'{path}: invalid WAV file: {e}') from e
  if total_samples != expected_samples:
    raise ValueError(
        f'{path}: truncated WAV data ({total_samples} samples, expected'
        f' {expected_samples})'
    )
  rms = math.sqrt(sum_sq / total_samples) / _PCM16_SCALE
  rms_dbfs = 20.0 * math.log10(max(rms, _AUDIO_RMS_FLOOR))
  peak = peak_int / _PCM16_SCALE
  return {
      'rms_dbfs': rms_dbfs,
      'peak': peak,
      'finite': math.isfinite(rms_dbfs) and math.isfinite(peak),
  }


@dataclasses.dataclass(frozen=True)
class Plan:
  """Everything a run needs, resolved and checked before it starts.

  Attributes:
    config: `config` section of the result.
    inputs: `inputs` section of the result.
    config_id: Configuration id of the run.
    profile: Clip profile of the run.
    schedule: One request per clip of the run.
    prompts: Prompts of the run.
    runner_argv: Command line that starts the runner.
    child_env: Environment variables added to the environment of the runner.
    output_dir: Directory where the runner writes the clips.
    warnings: Warnings found while planning.
  """

  config: dict[str, Any]
  inputs: dict[str, Any]
  config_id: str
  profile: protocol.Profile
  schedule: list[protocol.ClipRequest]
  prompts: list[str]
  runner_argv: list[str]
  child_env: dict[str, str]
  output_dir: str
  warnings: list[str]

  @property
  def model(self) -> dict[str, Any]:
    """The resolved model metadata record (single source with `inputs`)."""
    return self.inputs['model']

  def summary(self) -> dict[str, Any]:
    """The plan as the JSON object `--dry_run` prints."""
    return {
        'config_id': self.config_id,
        'config': self.config,
        'inputs': self.inputs,
        'model': self.model,
        'schedule': [dataclasses.asdict(request) for request in self.schedule],
        'runner_argv': self.runner_argv,
        'child_env': self.child_env,
        'output_dir': self.output_dir,
        'warnings': self.warnings,
    }


def build_plan(args: argparse.Namespace) -> Plan:
  """Resolves and checks every input of a run without creating anything.

  Args:
    args: Parsed command line from `parse_args`.

  Returns:
    The resolved `Plan`.

  Raises:
    PreflightError: Naming the input that is missing or wrong.
  """
  out_dir = os.path.abspath(args.out_dir)
  runner_cache_dir = os.path.abspath(args.runner_cache_dir)
  try:
    input_plan = run_mod.plan_inputs(
        args.inputs_dir,
        args.num_warmup,
        args.num_timed,
        prompts_path=args.prompts,
    )
  except (ValueError, OSError) as e:
    raise PreflightError(str(e)) from e
  warnings = list(input_plan.warnings)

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
  if args.cache_state == result_mod.CACHE_WARM and not os.path.isdir(
      runner_cache_dir
  ):
    raise PreflightError(
        f'{runner_cache_dir}: a warm run needs the cache directory of a'
        ' previous run'
    )

  profile = input_plan.profile
  labels = _parse_labels(args.label)
  config: dict[str, Any] = {
      'backend': result_mod.BACKEND_LITERT,
      'mode': args.backend,
      'variant': args.variant or None,
      'model': args.model,
      'pipeline': args.pipeline,
      'profile': profile.name,
      'frames': profile.frames,
      'height': profile.height,
      'width': profile.width,
      'fps': profile.fps,
      'steps': args.steps,
      'cfg_scale': CFG_SCALE,
      'batch': BATCH,
      'num_warmup': args.num_warmup,
      'num_timed': args.num_timed,
      'noise_contract': args.noise,
      'env_name': args.env_name,
      'cache_state': args.cache_state,
      'precision': {
          **dict.fromkeys(result_mod.STAGE_KEYS, result_mod.UNKNOWN),
          **labels['precision'],
      },
      'accelerator': {
          **dict.fromkeys(result_mod.STAGE_KEYS, result_mod.UNKNOWN),
          **labels['accelerator'],
      },
      'settings': dict(labels['settings']),
      'deviations': [],
  }

  use_canonical_noise = args.noise == protocol.NOISE_CONTRACT_CANONICAL
  base_placeholders: dict[str, Any] = {
      'model_name': args.model_name,
      'model_path': os.path.abspath(args.model_path),
      'backend': args.backend,
      'dispatch_dir': (
          os.path.abspath(args.litert_dispatch_lib_dir)
          if args.litert_dispatch_lib_dir
          else None
      ),
      'cache_dir': runner_cache_dir,
      'pipeline': args.pipeline,
      'prompts': input_plan.prompts_path,
      'width': profile.width,
      'height': profile.height,
      'frames': profile.frames,
      'fps': profile.fps,
      'steps': args.steps,
      'num_clips': len(input_plan.schedule),
      'video_init_noise': (
          input_plan.video_init_noise if use_canonical_noise else None
      ),
      'audio_init_noise': (
          input_plan.audio_init_noise if use_canonical_noise else None
      ),
      'video_step_noise': (
          input_plan.video_step_noise if use_canonical_noise else None
      ),
      'audio_step_noise': (
          input_plan.audio_step_noise if use_canonical_noise else None
      ),
      'out_dir': out_dir,
  }

  argv_templates: tuple[str, ...] = getattr(
      args, 'runner_argv_templates', protocol.DEFAULT_RUNNER_ARGV
  )
  output_template: str = getattr(
      args, 'runner_output_template', protocol.DEFAULT_RUNNER_OUTPUT
  )
  for _, field_name, _, _ in _FORMATTER.parse(output_template):
    if field_name is not None and base_placeholders.get(field_name) is None:
      raise PreflightError(
          f'runner output template {output_template!r} requires placeholder'
          f' {{{field_name}}} which is unset'
      )
  output_dir = os.path.abspath(output_template.format(**base_placeholders))
  placeholders = {**base_placeholders, 'output_dir': output_dir}
  try:
    runner_argv = build_runner_argv(
        runner=os.path.abspath(args.runner),
        placeholders=placeholders,
        templates=argv_templates,
        prefix=args.runner_prefix,
        extra=args.extra_runner_arg,
    )
  except ValueError as e:
    raise PreflightError(str(e)) from e

  child_env: dict[str, str] = {}
  for item in args.child_env:
    key, _, value = item.partition('=')
    child_env[key] = value

  try:
    model_record = {
        **_model_record(args.model_path, name=args.model),
        'runner_model_name': args.model_name,
    }
    runner_record = {
        **_file_record(args.runner),
        'prefix': list(args.runner_prefix),
        'extra_args': list(args.extra_runner_arg),
        'child_env': child_env,
        'profile': (
            _file_record(args.runner_profile)
            if args.runner_profile is not None
            else None
        ),
    }
  except OSError as e:
    raise PreflightError(str(e)) from e

  inputs = input_plan.record(
      model=model_record,
      external_code=None,
      include_noise_files=use_canonical_noise,
  )
  inputs['runner'] = runner_record

  try:
    cfg_id = protocol.config_id(
        result_mod.BACKEND_LITERT,
        args.backend,
        args.variant or None,
        args.model,
        profile.name,
        args.env_name,
        args.cache_state,
    )
  except ValueError as e:
    raise PreflightError(str(e)) from e

  return Plan(
      config=config,
      inputs=inputs,
      config_id=cfg_id,
      profile=profile,
      schedule=list(input_plan.schedule),
      prompts=list(input_plan.prompts),
      runner_argv=runner_argv,
      child_env=child_env,
      output_dir=output_dir,
      warnings=warnings,
  )


class _RunnerOutput:
  """Copies the runner's stdout to a file and keeps its marker lines."""

  def __init__(self, stream: Any, log_path: str):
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
  """Runs a planned benchmark and writes its result directory."""
  out_dir = os.path.abspath(args.out_dir)
  fingerprint = result_mod.input_fingerprint(plan.config, plan.inputs)
  try:
    state = result_mod.prepare_run_dir(
        out_dir, plan.config_id, fingerprint, args.force
    )
  except (ValueError, OSError) as e:
    print(f'bench_ltx25_litert: preflight failed: {e}', file=sys.stderr)
    return result_mod.EXIT_PREFLIGHT
  if state == result_mod.RUN_ALREADY_COMPLETE:
    print(f'ALREADY_COMPLETE {out_dir}')
    run_mod.emit_result_line(
        None, out_dir, result_mod.STATUS_OK, result_mod.EXIT_OK
    )
    return result_mod.EXIT_OK
  real_stdout = (
      result_mod.capture_console(out_dir)
      if capture_console and not args.no_capture_console
      else None
  )
  result_mod.setup_logging(os.path.join(out_dir, result_mod.LOG_NAME))
  run = _Run(args, plan, out_dir, fingerprint)
  exit_status = run.execute()
  run_mod.emit_result_line(real_stdout, out_dir, run.status, exit_status)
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
    self._sampler = vram_mod.NvidiaSmiSampler(
        gpu_index=args.gpu_index,
        interval_ms=args.vram_interval_ms,
        command=self._smi_command,
    )
    self._phase = result_mod.PHASE_PREFLIGHT
    self._valid_lines = 0
    result = result_mod.empty_result()
    result['run'] = {
        'run_id': result_mod.new_run_id(),
        'config_id': plan.config_id,
        'input_fingerprint': fingerprint,
        'script': os.path.basename(__file__),
        'argv': list(sys.argv[1:] if args.argv is None else args.argv),
        'started_utc': result_mod.utc_now(),
        'finished_utc': None,
        'hostname': socket.gethostname(),
        'attempt': result_mod.attempt_number(out_dir),
    }
    result['config'] = json.loads(json.dumps(plan.config, allow_nan=False))
    result['inputs'] = plan.inputs
    result['software'] = result_mod.software_info(('numpy', 'pillow'))
    result['software']['runner'] = {
        'path': plan.inputs['runner']['path'],
        'bytes': plan.inputs['runner']['bytes'],
        'sha256': plan.inputs['runner']['sha256'],
        'model': dict(plan.model),
        'argv': plan.runner_argv,
        'pid': None,
        'exit_status': None,
        'timed_out': False,
        'spawn_to_first_timing_ms': None,
        'wall_ms': None,
        'config': None,
        'stage_events': [],
        'stage_events_truncated': False,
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
    """Status of the result: `'ok'` or `'failed'`."""
    return self._result['status']

  def execute(self) -> int:
    """Runs all phases; always writes `result.json`. Returns the exit status."""
    result = self._result
    exit_status = result_mod.EXIT_OK
    try:
      self._preflight()
      self._phase = result_mod.PHASE_INIT
      self._run_runner()
      self._phase = result_mod.PHASE_FINALIZE
      result['status'] = result_mod.STATUS_OK
    # Every failure of the run, an interrupt included, must be recorded in
    # `result.json` with its phase before the process exits.
    except (Exception, KeyboardInterrupt) as e:  # pylint: disable=broad-exception-caught
      logging.exception('run failed in phase %s', self._phase)
      result['status'] = result_mod.STATUS_FAILED
      result['error'] = result_mod.error_record(self._phase, e)
      exit_status = run_mod.exit_status_for_phase(self._phase)
    try:
      self._finalize()
    # Whatever stops the finalization, the run must end as failed with a
    # non-zero exit status.
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.exception('could not finalize the result')
      result['status'] = result_mod.STATUS_FAILED
      if result['error'] is None:
        result['error'] = result_mod.error_record(result_mod.PHASE_FINALIZE, e)
      exit_status = exit_status or result_mod.EXIT_INTERNAL
    return run_mod.write_result(self._out_dir, result, exit_status)

  def _preflight(self) -> None:
    """Prepares cache state, outputs dir, VRAM baseline and GPU snapshot."""
    args = self._args
    result = self._result
    state = result_mod.apply_cache_state(
        self._cache_dir,
        args.cache_state,
        result_mod.cache_owner(self._plan.config_id),
    )
    result['cache'] = {
        'dir': self._cache_dir,
        'state': args.cache_state,
        'files_before': state['files_before'],
        'files_after': [],
    }
    os.makedirs(self._plan.output_dir, exist_ok=True)
    result_mod.write_json_atomic(
        os.path.join(self._out_dir, RUNNER_ARGV_NAME),
        {'argv': self._plan.runner_argv, 'child_env': self._plan.child_env},
    )
    self._sampler.start()
    if not self._sampler.wait_for_idle_baseline():
      logging.warning(
          'the GPU did not settle at or below %d %% utilization within %g s,'
          ' or nvidia-smi gives no samples; the idle baseline is what the'
          ' last samples show',
          vram_mod.IDLE_UTILIZATION_PCT,
          vram_mod.IDLE_SETTLE_TIMEOUT_S,
      )
    self._sampler.mark(vram_mod.MARK_IDLE_END)
    gpu = run_mod.gpu_snapshot(args.gpu_index, self._smi_command)
    result['gpu'].update({
        'name': gpu['name'],
        'driver_version': gpu['driver_version'],
        'memory_total_mib': gpu['memory_total_mib'],
        'start': gpu,
    })
    warnings, idle_utilization = run_mod.gpu_start_warnings(
        self._sampler, gpu, [os.getpid()]
    )
    result['warnings'] += warnings
    if run_mod.WARNING_GPU_BUSY in warnings and args.strict_gpu_idle:
      raise PreflightError(
          'the GPU is busy before the run (utilization up to'
          f' {idle_utilization} %) and --strict_gpu_idle is set'
      )

  def _run_runner(self) -> None:
    """Runs the runner to completion and records all clips and diagnostics."""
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

    problem = self._record_lines(output.marker_lines, spawned_s, exited_s)
    if self._valid_lines:
      self._phase = result_mod.PHASE_GENERATE
    clip_problem = self._check_clips()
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
      problem = clip_problem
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
    """Turns the runner's marker lines into clip records and runner metadata."""
    args = self._args
    plan = self._plan
    result = self._result
    runner = result['software']['runner']
    schedule = plan.schedule
    problem: str | None = None
    last_received_s = exited_s
    for received_s, line in marker_lines:
      stage_line = parse_stage_line(line)
      if stage_line is not None:
        if len(runner['stage_events']) < MAX_STAGE_EVENTS:
          runner['stage_events'].append(stage_line)
        else:
          runner['stage_events_truncated'] = True
        continue
      try:
        config = parse_config_line(line)
        timing_obj = parse_timing_line(line) if config is None else None
      except ValueError as e:
        problem = str(e)
        break
      if config is not None:
        runner['config'] = config
        continue
      if timing_obj is None:
        continue
      position = self._valid_lines
      if position >= len(schedule):
        problem = (
            f'more than the expected {len(schedule)} timing lines were printed'
        )
        break
      request = schedule[position]
      findings = protocol.validate_timing(
          timing_obj, plan.profile, args.pipeline, args.steps, request.seed
      )
      if findings:
        problem = f'timing line {position} is invalid: ' + '; '.join(findings)
        break
      normalized = protocol.normalize_timing(timing_obj)
      init_ms = float(normalized['init_ms'])
      if position == 0:
        runner['spawn_to_first_timing_ms'] = (
            received_s - spawned_s
        ) * _MS_PER_S
        result['init']['total_ms'] = init_ms
        self._sampler.mark(
            vram_mod.MARK_INIT_END,
            max(
                spawned_s,
                received_s - float(normalized['total_ms']) / _MS_PER_S,
            ),
        )
      elif (
          init_ms != result['init']['total_ms']
          and WARNING_INIT_MS_NOT_CONSTANT not in result['warnings']
      ):
        result['warnings'].append(WARNING_INIT_MS_NOT_CONSTANT)
      result['clips'].append(self._clip_record(request, normalized))
      self._valid_lines += 1
      last_received_s = received_s
    if self._valid_lines:
      self._sampler.mark(vram_mod.MARK_GENERATE_END, last_received_s)
    self._apply_runner_config(runner['config'])
    return problem

  def _clip_record(
      self, request: protocol.ClipRequest, timing_data: Mapping[str, Any]
  ) -> dict[str, Any]:
    """Maps a validated v0 timing object onto a `result.CLIP_KEYS` record."""
    prompt = self._plan.prompts[request.prompt_index]
    clip_dir = expected_clip_dir(self._plan.output_dir, request.index)
    audio_path = expected_audio_path(clip_dir)

    text_encode_ms = float(timing_data['text_encode_ms'])
    denoise_step_ms = [float(v) for v in timing_data['denoise_step_ms']]
    denoise_ms = float(timing_data['denoise_ms'])
    upscale_ms = (
        None
        if timing_data.get('upscale_ms') is None
        else float(timing_data['upscale_ms'])
    )
    video_vae_decode_ms = float(timing_data['video_vae_decode_ms'])
    audio_vae_decode_ms = float(timing_data['audio_vae_decode_ms'])
    total_ms = float(timing_data['total_ms'])
    exec_ms = (
        text_encode_ms
        + denoise_ms
        + (upscale_ms or 0.0)
        + video_vae_decode_ms
        + audio_vae_decode_ms
    )

    if all(
        timing_data.get(key) is not None
        for key in protocol.TIMING_STAGE_LOAD_KEYS
    ):
      load_ms: float | None = sum(
          float(timing_data[key]) for key in protocol.TIMING_STAGE_LOAD_KEYS
      )
    else:
      load_ms = None

    if all(
        timing_data.get(key) is not None
        for key in protocol.TIMING_STAGE_UNLOAD_KEYS
    ):
      unload_ms: float | None = sum(
          float(timing_data[key]) for key in protocol.TIMING_STAGE_UNLOAD_KEYS
      )
    else:
      unload_ms = None

    if load_ms is not None and unload_ms is not None:
      other_ms: float | None = max(
          0.0, total_ms - exec_ms - load_ms - unload_ms
      )
    else:
      other_ms = None

    stages: dict[str, float] = {}
    for key in (
        protocol.TIMING_STAGE_LOAD_KEYS + protocol.TIMING_STAGE_UNLOAD_KEYS
    ):
      if timing_data.get(key) is not None:
        stages[key] = float(timing_data[key])

    write_ms = (
        None
        if timing_data.get('write_ms') is None
        else float(timing_data['write_ms'])
    )
    extra = {
        key: value
        for key, value in timing_data.items()
        if key not in _HANDLED_TIMING_KEYS
    }

    return {
        'index': request.index,
        'kind': request.kind,
        'seed': request.seed,
        'noise_slice': request.noise_slice,
        'prompt_index': request.prompt_index,
        'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        'text_encode_ms': text_encode_ms,
        'denoise_step_ms': denoise_step_ms,
        'denoise_ms': denoise_ms,
        'upscale_ms': upscale_ms,
        'video_vae_decode_ms': video_vae_decode_ms,
        'audio_vae_decode_ms': audio_vae_decode_ms,
        'exec_ms': exec_ms,
        'load_ms': load_ms,
        'unload_ms': unload_ms,
        'other_ms': other_ms,
        'total_ms': total_ms,
        'stages': stages,
        'postprocess_ms': None,
        'write_ms': write_ms,
        'video_dir': os.path.relpath(clip_dir, self._out_dir),
        'video_frames': None,
        'video_sha256': None,
        'audio': os.path.relpath(audio_path, self._out_dir),
        'audio_sha256': None,
        'audio_sample_rate': int(timing_data['audio_sample_rate']),
        'audio_channels': None,
        'audio_samples': None,
        'pixel_stats': None,
        'audio_stats': None,
        'degenerate': False,
        'quiet_audio': None,
        'torch_stage_peaks_mib': None,
        'extra': extra,
    }

  def _check_clips(self) -> str | None:
    """Checks frame PNGs and audio WAV for every recorded clip."""
    profile = self._plan.profile
    result = self._result
    pixel_stats_available = True
    expected_names = [
        f'frame_{frame_idx:05d}.png' for frame_idx in range(profile.frames)
    ]

    for clip in result['clips']:
      clip_dir = os.path.join(self._out_dir, clip['video_dir'])
      if not os.path.isdir(clip_dir):
        return (
            f'{clip["video_dir"]}: the runner did not create the clip directory'
        )
      frame_paths = expected_frame_paths(clip_dir, profile.frames)
      frame_lines: list[str] = []
      for name, frame_path in zip(expected_names, frame_paths):
        rel_frame = os.path.join(clip['video_dir'], name)
        if not os.path.isfile(frame_path):
          return f'{rel_frame}: the runner did not write the frame'
        try:
          size = protocol.read_png_size(frame_path)
        except ValueError as e:
          return str(e)
        except OSError as e:
          return f'{rel_frame}: cannot be read: {e}'
        if size != (profile.width, profile.height):
          return (
              f'{rel_frame}: the frame is {size[0]}x{size[1]}, expected'
              f' {profile.width}x{profile.height}'
          )
        try:
          digest = protocol.sha256_file(frame_path)
        except OSError as e:
          return f'{rel_frame}: cannot be read: {e}'
        frame_lines.append(f'{name} {digest}\n')

      actual_pngs = sorted(
          entry for entry in os.listdir(clip_dir) if entry.endswith('.png')
      )
      if actual_pngs != expected_names:
        extra_pngs = sorted(set(actual_pngs) - set(expected_names))
        return (
            f'{clip["video_dir"]}: unexpected extra frame files: {extra_pngs}'
        )

      clip['video_frames'] = profile.frames
      clip['video_sha256'] = protocol.sha256_bytes(
          ''.join(frame_lines).encode('utf-8')
      )

      if pixel_stats_available:
        try:
          pstats = clip_pixel_stats(frame_paths)
        # Pillow raises many unrelated exception types for a damaged file.
        # Each of them means that the frames cannot be decoded.
        except Exception as e:  # pylint: disable=broad-exception-caught
          return (
              f'{clip["video_dir"]}: cannot decode frames as images:'
              f' {type(e).__name__}: {e}'
          )
        if pstats is None:
          pixel_stats_available = False
        else:
          clip['pixel_stats'] = pstats
          if not pstats['finite'] or pstats['std'] < protocol.DEGENERATE_STD:
            clip['degenerate'] = True

      audio_path = os.path.join(self._out_dir, clip['audio'])
      if not os.path.isfile(audio_path):
        return f'{clip["audio"]}: the runner did not write the audio file'
      try:
        wav_info = protocol.read_wav_info(audio_path)
      except ValueError as e:
        return str(e)
      except OSError as e:
        return f'{clip["audio"]}: cannot be read: {e}'
      if wav_info.sample_width != 2:
        return (
            f'{clip["audio"]}: sample width is {wav_info.sample_width * 8}-bit,'
            ' expected 16-bit PCM'
        )
      if wav_info.sample_rate != clip['audio_sample_rate']:
        return (
            f'{clip["audio"]}: sample rate is {wav_info.sample_rate} Hz,'
            f' expected {clip["audio_sample_rate"]} Hz'
        )
      if wav_info.num_frames < 1:
        return f'{clip["audio"]}: WAV has 0 frames, expected at least 1'
      try:
        clip['audio_sha256'] = protocol.sha256_file(audio_path)
        astats = wav_audio_stats(audio_path)
      except ValueError as e:
        return str(e)
      except OSError as e:
        return f'{clip["audio"]}: cannot be read: {e}'
      clip['audio_channels'] = wav_info.channels
      clip['audio_samples'] = wav_info.num_frames
      clip['audio_stats'] = astats
      audio_degenerate = not astats['finite'] or astats['peak'] <= 0.0
      quiet_audio = (
          astats['finite']
          and astats['peak'] > 0.0
          and astats['rms_dbfs'] < protocol.SILENCE_DBFS
      )
      clip['quiet_audio'] = quiet_audio
      if audio_degenerate:
        clip['degenerate'] = True
      if quiet_audio and WARNING_QUIET_AUDIO not in result['warnings']:
        result['warnings'].append(WARNING_QUIET_AUDIO)

    if (
        not pixel_stats_available
        and WARNING_PIXEL_STATS_UNAVAILABLE not in result['warnings']
    ):
      result['warnings'].append(WARNING_PIXEL_STATS_UNAVAILABLE)
    return None

  def _apply_runner_config(self, runner_config: Any) -> None:
    """Fills labels the command line left unknown from `OMNI_T2V_CONFIG`."""
    if not isinstance(runner_config, dict):
      return
    config = self._result['config']
    for section in LABEL_SECTIONS:
      reported = runner_config.get(section)
      if not isinstance(reported, dict):
        continue
      for key, value in reported.items():
        if config[section].get(key, result_mod.UNKNOWN) == result_mod.UNKNOWN:
          config[section][key] = value

  def _finalize(self) -> None:
    """Stops sampling and completes the sections that close a run."""
    result = self._result
    try:
      gpu_end = run_mod.guarded_step(
          result,
          'gpu_snapshot',
          lambda: run_mod.gpu_snapshot(self._args.gpu_index, self._smi_command),
      )
      if gpu_end is not None:
        result['gpu']['end'] = gpu_end
      run_mod.guarded_step(result, 'vram', self._finalize_vram)
      run_mod.guarded_step(result, 'cache', self._finalize_cache)
    finally:
      self._sampler.stop()
      result['summary'] = result_mod.expected_summary(result)
      result['run']['finished_utc'] = result_mod.utc_now()

  def _finalize_vram(self) -> None:
    vram_section, warnings = run_mod.finish_vram(self._sampler, self._out_dir)
    self._result['vram'] = vram_section
    self._result['warnings'] += warnings

  def _finalize_cache(self) -> None:
    cache = self._result['cache']
    if cache is None:
      return
    cache['files_after'] = [
        entry
        for entry in result_mod.list_files(self._cache_dir)
        if entry['path'] != result_mod.CACHE_MARKER
    ]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2.

  Args:
    argv: Command-line arguments without the program name. None parses
      `sys.argv[1:]`.

  Returns:
    The parsed arguments.
  """
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('--runner', required=True, help='The LiteRT T2V runner.')
  parser.add_argument(
      '--model_path',
      required=True,
      help='The model bundle file or directory.',
  )
  parser.add_argument(
      '--inputs_dir',
      required=True,
      help=(
          'Verified LTX-2.5 inputs directory produced by make_ltx25_inputs.py.'
      ),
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
      choices=(result_mod.CACHE_COLD, result_mod.CACHE_WARM),
      help='cold empties --runner_cache_dir, warm requires its caches.',
  )
  parser.add_argument(
      '--model',
      default=protocol.MODEL,
      help='Model name in the benchmark, matching the PyTorch side.',
  )
  parser.add_argument(
      '--model_name',
      default='ltx25',
      help="Value of the runner's --model_name flag.",
  )
  parser.add_argument('--backend', default='npu')
  parser.add_argument('--litert_dispatch_lib_dir', default=None)
  parser.add_argument(
      '--pipeline',
      default=protocol.FORMAL_PIPELINE,
      choices=protocol.PIPELINES,
      help='Pipeline topology (one_stage is formal; two_stage is optional).',
  )
  parser.add_argument(
      '--noise',
      default=protocol.NOISE_CONTRACT_CANONICAL,
      choices=(
          protocol.NOISE_CONTRACT_CANONICAL,
          protocol.NOISE_CONTRACT_UPSTREAM,
      ),
      help='canonical passes the canonical noise files; upstream omits them.',
  )
  parser.add_argument(
      '--prompts',
      default=None,
      help='Override prompt file (default: <inputs_dir>/prompts.txt).',
  )
  parser.add_argument(
      '--runner_profile',
      default=None,
      help=(
          'JSON file {"argv": [...], "output": "..."} replacing the default'
          ' runner argv and output templates.'
      ),
  )
  parser.add_argument(
      '--steps',
      type=int,
      default=None,
      help='Denoising steps per clip (default: formal count of --pipeline).',
  )
  parser.add_argument('--num_warmup', type=int, default=2)
  parser.add_argument('--num_timed', type=int, default=5)
  parser.add_argument('--variant', default='')
  parser.add_argument('--env_name', default='unnamed')
  parser.add_argument('--timeout_s', type=float, default=7200.0)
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
  parser.add_argument(
      '--label',
      action='append',
      default=[],
      metavar='KEY=VALUE',
      help=(
          'precision.<stage>, accelerator.<stage> or settings.<name> for the'
          ' comparison tables.'
      ),
  )
  parser.add_argument(
      '--child_env',
      action='append',
      default=[],
      metavar='KEY=VALUE',
      help='Environment variable added for the runner.',
  )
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

  args = parser.parse_args(argv)
  if args.steps is None:
    args.steps = protocol.FORMAL_STEPS[args.pipeline]
  args.argv = None if argv is None else list(argv)

  if args.runner_profile is not None:
    try:
      argv_templates, output_template = load_runner_profile(args.runner_profile)
    except ValueError as e:
      parser.error(str(e))
    args.runner_argv_templates = argv_templates
    args.runner_output_template = output_template
  else:
    args.runner_argv_templates = protocol.DEFAULT_RUNNER_ARGV
    args.runner_output_template = protocol.DEFAULT_RUNNER_OUTPUT

  problem = _usage_problem(args)
  if problem:
    parser.error(problem)
  return args


def main(
    argv: Sequence[str] | None = None, capture_console: bool = False
) -> int:
  """Runs the benchmark for a command line.

  Args:
    argv: Command-line arguments without the program name. None uses
      `sys.argv[1:]`.
    capture_console: Whether to redirect stdout and stderr of the process
      into the run directory.

  Returns:
    The exit status of the process.
  """
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else result_mod.EXIT_USAGE
  try:
    plan = build_plan(args)
  except PreflightError as e:
    print(f'bench_ltx25_litert: preflight failed: {e}', file=sys.stderr)
    return result_mod.EXIT_PREFLIGHT
  if args.dry_run:
    print(json.dumps(plan.summary(), indent=2, allow_nan=False))
    return result_mod.EXIT_OK
  return execute(args, plan, capture_console)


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
    if section != 'settings' and key not in result_mod.STAGE_KEYS:
      raise ValueError(
          f'--label {item!r}: the stage must be one of'
          f' {", ".join(result_mod.STAGE_KEYS)}'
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
  if (
      args.pipeline == 'two_stage'
      and args.noise == protocol.NOISE_CONTRACT_CANONICAL
  ):
    return (
        '--pipeline two_stage has no canonical noise files; pass'
        ' --noise upstream'
    )
  for item in args.child_env:
    if '=' not in item or item.startswith('='):
      return f'--child_env {item!r} is not KEY=VALUE'
  try:
    _parse_labels(args.label)
    protocol.config_id(
        result_mod.BACKEND_LITERT,
        args.backend,
        args.variant or None,
        args.model,
        'f25_512x768',
        args.env_name,
        args.cache_state,
    )
  except ValueError as e:
    return str(e)
  return None


def _sha256_file_fast(path: str) -> str:
  """Returns lowercase hex sha256 of `path` using streaming C-level I/O."""
  with open(path, 'rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def _file_record(path: str, name: str | None = None) -> dict[str, Any]:
  """Returns path, size and sha256 of a file, with an optional name."""
  record: dict[str, Any] = {} if name is None else {'name': name}
  record.update({
      'path': os.path.abspath(path),
      'bytes': os.path.getsize(path),
      'sha256': _sha256_file_fast(path),
  })
  return record


def _raise_walk_error(error: OSError) -> None:
  raise error


def _model_record(path: str, name: str) -> dict[str, Any]:
  """Returns deterministic metadata for a model file or bundle directory."""
  abs_path = os.path.abspath(path)
  if os.path.isfile(abs_path):
    return _file_record(abs_path, name=name)
  if not os.path.isdir(abs_path):
    raise PreflightError(f'{path}: model file not found')
  entries: list[tuple[str, str, int]] = []
  for root, dirnames, filenames in os.walk(
      abs_path, onerror=_raise_walk_error, followlinks=False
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
      entries.append((rel, _sha256_file_fast(full), os.path.getsize(full)))
  if not entries:
    raise PreflightError(
        f'{path}: model bundle directory contains no regular files'
    )
  entries.sort(key=lambda item: item[0])
  pairs = [[rel, digest] for rel, digest, _ in entries]
  digest = hashlib.sha256(
      json.dumps(
          pairs, separators=(',', ':'), sort_keys=True, allow_nan=False
      ).encode('utf-8')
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
    pass
  process.wait()


if __name__ == '__main__':
  sys.exit(main(capture_console=True))
