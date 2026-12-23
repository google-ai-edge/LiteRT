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
"""Result files and run directories of the LTX-2.5 benchmark (stdlib only).

Every run of a benchmark driver writes one `result.json` with the schema
`t2v-bench-result/1` into its own run directory, for failed runs too:

  schema, status ("ok" | "failed"), error, run, config, inputs, software,
  gpu, init, clips[], summary, vram, cache, warnings[]

Every key is always present; a value that does not apply is null. `validate`
checks a result, including that its `summary` equals the statistics recomputed
from `clips`, so every number in a report traces back to per-clip records.
"""

from collections.abc import Mapping, Sequence
import datetime
import faulthandler
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any
import uuid

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import timing
from litert.vendors.nvidia.benchmark.video.ltx25 import vram

SCHEMA = 't2v-bench-result/1'

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_PREFLIGHT = 3
EXIT_INIT = 4
EXIT_GENERATE = 5

STATUS_OK = 'ok'
STATUS_FAILED = 'failed'
PHASE_PREFLIGHT = 'preflight'
PHASE_INIT = 'init'
PHASE_GENERATE = 'generate'
PHASE_FINALIZE = 'finalize'
BACKEND_TORCH = 'torch'
BACKEND_LITERT = 'litert'
WARNING_QUIET_AUDIO = 'QUIET_AUDIO'
CACHE_COLD = 'cold'
CACHE_WARM = 'warm'
CACHE_NONE = 'none'
UNKNOWN = 'unknown'

RUN_FRESH = 'fresh'
RUN_ALREADY_COMPLETE = 'already_complete'

RESULT_NAME = 'result.json'
LOG_NAME = 'run.log'
CONSOLE_NAME = 'console.log'
VRAM_CSV_NAME = 'vram_samples.csv'
VRAM_PROCESS_CSV_NAME = 'vram_process_samples.csv'
BENCH_PROMPTS_NAME = protocol.PROMPTS_NAME
OUTPUTS_DIR = 'outputs'
ATTEMPTS_DIR = 'attempts'
RUN_MARKER = '.t2v_run'
CACHE_MARKER = '.t2v_cache'

STAGE_KEYS = (
    'text_encoder',
    'transformer',
    'upsampler',
    'video_vae',
    'audio_vae',
)

_TOP_KEYS = (
    'schema',
    'status',
    'error',
    'run',
    'config',
    'inputs',
    'software',
    'gpu',
    'init',
    'clips',
    'summary',
    'vram',
    'cache',
    'warnings',
)
_ERROR_KEYS = ('phase', 'type', 'message', 'traceback')
_ERROR_PHASES = (PHASE_PREFLIGHT, PHASE_INIT, PHASE_GENERATE, PHASE_FINALIZE)
_RUN_KEYS = (
    'run_id',
    'config_id',
    'input_fingerprint',
    'script',
    'argv',
    'started_utc',
    'finished_utc',
    'hostname',
    'attempt',
)
_CONFIG_KEYS = (
    'backend',
    'mode',
    'variant',
    'model',
    'pipeline',
    'profile',
    'frames',
    'height',
    'width',
    'fps',
    'steps',
    'cfg_scale',
    'batch',
    'num_warmup',
    'num_timed',
    'noise_contract',
    'env_name',
    'cache_state',
    'precision',
    'accelerator',
    'settings',
    'deviations',
)
_INPUTS_KEYS = (
    'dir',
    'manifest_sha256',
    'content_id',
    'k',
    'profile',
    'prompts',
    'files',
    'model',
    'external_code',
)
_PROMPTS_KEYS = ('path', 'sha256', 'count')
_SOFTWARE_KEYS = (
    'python',
    'platform',
    'packages',
    'env',
    'bench_files',
    'runner',
    'loaded_libs',
    'upstream',
)
_GPU_KEYS = (
    'index',
    'name',
    'driver_version',
    'memory_total_mib',
    'start',
    'end',
)
INIT_KEYS = (
    'total_ms',
    'import_ms',
    'load_ms',
    'compile_ms',
    'other_ms',
)
CLIP_KEYS = (
    'index',
    'kind',
    'seed',
    'noise_slice',
    'prompt_index',
    'prompt_sha256',
    'text_encode_ms',
    'denoise_step_ms',
    'denoise_ms',
    'upscale_ms',
    'video_vae_decode_ms',
    'audio_vae_decode_ms',
    'exec_ms',
    'load_ms',
    'unload_ms',
    'other_ms',
    'total_ms',
    'stages',
    'postprocess_ms',
    'write_ms',
    'video_dir',
    'video_frames',
    'video_sha256',
    'audio',
    'audio_sha256',
    'audio_sample_rate',
    'audio_channels',
    'audio_samples',
    'pixel_stats',
    'audio_stats',
    'degenerate',
    'quiet_audio',
    'torch_stage_peaks_mib',
    'extra',
)
_SUMMARY_KEYS = (
    'formal',
    'violations',
    'n_timed',
    'e2e_ms',
    'exec_ms',
    'load_ms',
    'unload_ms',
    'text_encode_ms',
    'denoise_step_ms',
    'denoise_ms',
    'video_vae_decode_ms',
    'audio_vae_decode_ms',
)
_VRAM_KEYS = (
    'method',
    'interval_ms',
    'idle_mib',
    'peak_mib',
    'peak_minus_idle_mib',
    'peak_init_minus_idle_mib',
    'peak_generate_minus_idle_mib',
    'idle_utilization_pct_max',
    'n_samples',
    'achieved_hz',
    'max_gap_ms',
    'max_recv_gap_ms',
    'clock',
    'rate_ok',
    'bad_lines',
    'samples_csv',
    'tracked_pids',
    'process_peak_mib',
    'others_min_mib',
    'others_max_mib',
    'process_n_samples',
    'process_samples_csv',
    'torch_max_memory_allocated_mib',
    'torch_max_memory_reserved_mib',
    'torch_stage_peaks_mib',
)
_VRAM_CLOCKS = (None, vram.CLOCK_NVIDIA_SMI, vram.CLOCK_RECEIVE)
_CACHE_KEYS = ('dir', 'state', 'files_before', 'files_after')
_GPU_SNAPSHOT_KEYS = ('compute_apps',)
_TOTAL_TOLERANCE_MS = 0.01
_ATTEMPT_PREFIX = 'attempt_'

_installed_log_handlers: list[logging.Handler] = []


def empty_result() -> dict[str, Any]:
  """Returns a result with every key of `t2v-bench-result/1` present."""
  return {
      'schema': SCHEMA,
      'status': STATUS_FAILED,
      'error': None,
      'run': dict.fromkeys(_RUN_KEYS),
      'config': {
          **dict.fromkeys(_CONFIG_KEYS),
          'precision': dict.fromkeys(STAGE_KEYS, UNKNOWN),
          'accelerator': dict.fromkeys(STAGE_KEYS, UNKNOWN),
          'settings': {},
          'deviations': [],
      },
      'inputs': {
          **dict.fromkeys(_INPUTS_KEYS),
          'prompts': dict.fromkeys(_PROMPTS_KEYS),
          'files': {},
      },
      'software': {
          'python': None,
          'platform': None,
          'packages': {},
          'env': None,
          'bench_files': {},
          'runner': None,
          'loaded_libs': [],
          'upstream': None,
      },
      'gpu': dict.fromkeys(_GPU_KEYS),
      'init': dict.fromkeys(INIT_KEYS),
      'clips': [],
      'summary': timing.summarize([], steps=0, batch=0, num_warmup=0),
      'vram': {
          **dict.fromkeys(_VRAM_KEYS),
          'method': vram.METHOD_UNAVAILABLE,
          'rate_ok': False,
          'tracked_pids': [],
      },
      'cache': None,
      'warnings': [],
  }


def expected_summary(result: Mapping[str, Any]) -> dict[str, Any]:
  """Recomputes `summary` from `config`, `clips` and `vram`."""
  config = result['config']
  vram_section = result['vram']
  extra_violations: list[str] = []
  if vram_section['method'] == vram.METHOD_UNAVAILABLE:
    extra_violations.append(timing.VIOLATION_VRAM_UNAVAILABLE)
  elif not vram_section['rate_ok']:
    extra_violations.append(timing.VIOLATION_VRAM_RATE)
  if any(clip['degenerate'] for clip in result['clips']):
    extra_violations.append(timing.VIOLATION_DEGENERATE_OUTPUT)
  return timing.summarize(
      result['clips'],
      steps=config['steps'],
      batch=config['batch'],
      num_warmup=config['num_warmup'],
      pipeline=config['pipeline'],
      extra_violations=extra_violations,
  )


def validate(result: Mapping[str, Any]) -> list[str]:
  """Checks a result against the schema `t2v-bench-result/1`."""
  try:
    json.dumps(result, allow_nan=False)
  except ValueError as e:
    return [f'not strict JSON (NaN or Infinity present): {e}']
  except TypeError as e:
    return [f'not JSON serialisable: {e}']
  findings = _structure_findings(result)
  if findings:
    return findings
  config = result['config']
  status = result['status']
  clips = result['clips']
  if status == STATUS_OK:
    if result['error'] is not None:
      findings.append('status is "ok" but error is not null')
    if config['num_timed'] < 1:
      findings.append('status is "ok" but config.num_timed < 1')
    expected_clips = config['num_warmup'] + config['num_timed']
    if len(clips) != expected_clips:
      findings.append(
          f'{len(clips)} clips, expected num_warmup + num_timed ='
          f' {expected_clips}'
      )
  elif result['error'] is None:
    findings.append('status is "failed" but error is null')
  for position, clip in enumerate(clips):
    findings.extend(_clip_findings(position, clip, config, status))
  if not findings and result['summary'] != expected_summary(result):
    findings.append(
        'summary differs from the statistics recomputed from clips'
    )
  return findings


def write_json_atomic(path: str, obj: Mapping[str, Any]) -> None:
  """Writes strict JSON through a temporary file in the same directory."""
  text = json.dumps(obj, indent=2, allow_nan=False) + '\n'
  directory = os.path.dirname(os.path.abspath(path))
  handle, temporary_path = tempfile.mkstemp(
      dir=directory, prefix=f'.{os.path.basename(path)}.', suffix='.tmp'
  )
  try:
    with os.fdopen(handle, 'w', encoding='utf-8') as f:
      f.write(text)
      f.flush()
      os.fsync(f.fileno())
    os.replace(temporary_path, path)
  finally:
    if os.path.exists(temporary_path):
      os.remove(temporary_path)


def load_result(path: str) -> dict[str, Any]:
  """Reads and validates a `result.json`."""
  try:
    with open(path, encoding='utf-8') as f:
      result = json.load(f)
  except json.JSONDecodeError as e:
    raise ValueError(f'{path}: not valid JSON: {e}') from e
  if not isinstance(result, dict):
    raise ValueError(f'{path}: the top level is not an object')
  findings = validate(result)
  if findings:
    raise ValueError(f'{path}: invalid result: ' + '; '.join(findings))
  return result


def input_fingerprint(
    config: Mapping[str, Any], inputs: Mapping[str, Any]
) -> str:
  """Returns sha256 over canonical JSON of planned `config` and `inputs`."""
  canonical = json.dumps(
      {'config': config, 'inputs': inputs},
      sort_keys=True,
      separators=(',', ':'),
      allow_nan=False,
  )
  return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def prepare_run_dir(
    out_dir: str, config_id: str, fingerprint: str, force: bool
) -> str:
  """Makes a run directory ready for a new attempt (archiving failed runs)."""
  _refuse_unsafe_directory(out_dir, 'run directory')
  if os.path.lexists(out_dir) and not os.path.isdir(out_dir):
    raise ValueError(f'{out_dir}: run directory path is not a directory')
  os.makedirs(out_dir, exist_ok=True)
  entries = sorted(
      name
      for name in os.listdir(out_dir)
      if name not in (ATTEMPTS_DIR, RUN_MARKER)
  )
  marker_path = os.path.join(out_dir, RUN_MARKER)
  if entries and not os.path.exists(marker_path):
    raise ValueError(
        f'{out_dir}: not empty and not a run directory of this benchmark (no'
        f' {RUN_MARKER} file); refusing to move its content'
    )
  previous = _read_previous_result(out_dir)
  if previous is not None and previous.get('status') == STATUS_OK and not force:
    run = previous.get('run')
    run = run if isinstance(run, dict) else {}
    same = (
        run.get('config_id') == config_id
        and run.get('input_fingerprint') == fingerprint
    )
    if same:
      return RUN_ALREADY_COMPLETE
    raise ValueError(
        f'{out_dir}: holds a finished run of another configuration or other'
        f' inputs (config_id {run.get("config_id")!r}); use another --out_dir'
        ' or --force'
    )
  if entries:
    attempt_dir = os.path.join(
        out_dir, ATTEMPTS_DIR, f'{_ATTEMPT_PREFIX}{_next_attempt(out_dir):03d}'
    )
    os.makedirs(attempt_dir)
    for name in entries:
      os.rename(os.path.join(out_dir, name), os.path.join(attempt_dir, name))
  with open(marker_path, 'w', encoding='utf-8') as f:
    f.write(f'{config_id}\n')
  return RUN_FRESH


def attempt_number(out_dir: str) -> int:
  """Returns the number of the attempt now running in `out_dir`."""
  return _next_attempt(out_dir)


def collect_packages(names: Sequence[str]) -> dict[str, str | None]:
  """Returns installed distribution versions without importing them.

  Args:
    names: Names of the distributions to look up.

  Returns:
    The version of each distribution, keyed by name. The value of a
    distribution that is not installed is None.
  """
  versions: dict[str, str | None] = {}
  for name in names:
    try:
      versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      versions[name] = None
  return versions


def cache_owner(config_id: str) -> str:
  """Returns a configuration id without its trailing cache-state part."""
  return config_id.rsplit('-', 1)[0]


def apply_cache_state(cache_dir: str, state: str, owner: str) -> dict[str, Any]:
  """Puts a cache directory into `'cold'`, `'warm'`, or `'none'` state."""
  if state == CACHE_NONE:
    return {'files_before': []}
  if state not in (CACHE_COLD, CACHE_WARM):
    raise ValueError(f'unknown cache state {state!r}')
  _refuse_unsafe_directory(cache_dir, 'cache directory')
  marker_path = os.path.join(cache_dir, CACHE_MARKER)
  exists = os.path.isdir(cache_dir)
  if os.path.lexists(cache_dir) and not exists:
    raise ValueError(f'{cache_dir}: cache path is not a directory')
  names = os.listdir(cache_dir) if exists else []
  if names and CACHE_MARKER not in names:
    raise ValueError(
        f'{cache_dir}: has content but no {CACHE_MARKER} marker, so it was not'
        ' created by this benchmark; refusing to use it'
    )
  if exists:
    files_before = [
        entry
        for entry in list_files(cache_dir)
        if entry['path'] != CACHE_MARKER
    ]
  else:
    files_before = []
  if state == CACHE_WARM:
    if not files_before:
      raise ValueError(
          f'{cache_dir}: a warm run needs the caches of a previous run, but'
          ' the cache directory is missing or empty'
      )
    with open(marker_path, encoding='utf-8') as f:
      found_owner = f.read().strip()
    if found_owner != owner:
      raise ValueError(
          f'{cache_dir}: the cache belongs to {found_owner!r}, but this run'
          f' is {owner!r}; a warm run only accepts its own cache'
      )
    return {'files_before': files_before}
  os.makedirs(cache_dir, exist_ok=True)
  with os.scandir(cache_dir) as scan:
    for entry in list(scan):
      if entry.is_dir(follow_symlinks=False):
        shutil.rmtree(entry.path)
      else:
        os.unlink(entry.path)
  with open(marker_path, 'w', encoding='utf-8') as f:
    f.write(f'{owner}\n')
  return {'files_before': files_before}


def list_files(directory: str) -> list[dict[str, Any]]:
  """Lists the files below `directory` without following symlinks."""
  files = []
  for root, directory_names, file_names in os.walk(directory):
    links = [
        name
        for name in directory_names
        if os.path.islink(os.path.join(root, name))
    ]
    for name in file_names + links:
      path = os.path.join(root, name)
      files.append({
          'path': os.path.relpath(path, directory),
          'bytes': os.lstat(path).st_size,
      })
  return sorted(files, key=lambda entry: entry['path'])


def capture_console(out_dir: str) -> int:
  """Redirects fds 1 and 2 into `<out_dir>/console.log`, returns dup stdout."""
  sys.stdout.flush()
  sys.stderr.flush()
  original_stdout = os.dup(1)
  console = os.open(
      os.path.join(out_dir, CONSOLE_NAME),
      os.O_WRONLY | os.O_CREAT | os.O_APPEND,
      0o644,
  )
  try:
    os.dup2(console, 1)
    os.dup2(console, 2)
  finally:
    os.close(console)
  faulthandler.enable()
  return original_stdout


def setup_logging(log_path: str) -> None:
  """Sends root logger records to `log_path` and stderr with UTC timestamps."""
  root = logging.getLogger()
  for handler in _installed_log_handlers:
    root.removeHandler(handler)
    handler.close()
  _installed_log_handlers.clear()
  formatter = logging.Formatter(
      '%(asctime)sZ %(levelname)s %(message)s', datefmt='%Y-%m-%dT%H:%M:%S'
  )
  formatter.converter = time.gmtime
  for handler in (
      logging.FileHandler(log_path, encoding='utf-8'),
      logging.StreamHandler(sys.stderr),
  ):
    handler.setFormatter(formatter)
    root.addHandler(handler)
    _installed_log_handlers.append(handler)
  root.setLevel(logging.INFO)


def utc_now() -> str:
  """Returns current UTC time as `YYYY-MM-DDTHH:MM:SSZ`."""
  now = datetime.datetime.now(datetime.timezone.utc)
  return now.strftime('%Y-%m-%dT%H:%M:%SZ')


def new_run_id() -> str:
  """Returns a random hex id for one run."""
  return uuid.uuid4().hex


def bench_files(directory: str | None = None) -> dict[str, str | None]:
  """Returns sha256 of every `.py` file and `prompts.txt` in the package.

  Args:
    directory: Directory to scan. None scans the directory of this module.

  Returns:
    The hex sha256 of each file, keyed by file name. The value of a file that
    cannot be read is None.
  """
  if directory is None:
    directory = os.path.dirname(os.path.abspath(__file__))
  names = [name for name in os.listdir(directory) if name.endswith('.py')]
  if os.path.exists(os.path.join(directory, BENCH_PROMPTS_NAME)):
    names.append(BENCH_PROMPTS_NAME)
  digests: dict[str, str | None] = {}
  for name in sorted(names):
    try:
      with open(os.path.join(directory, name), 'rb') as f:
        digests[name] = hashlib.sha256(f.read()).hexdigest()
    except OSError:
      digests[name] = None
  return digests


def software_info(package_names: Sequence[str]) -> dict[str, Any]:
  """Returns the `software` section for the running interpreter."""
  return {
      'python': platform.python_version(),
      'platform': platform.platform(),
      'packages': collect_packages(package_names),
      'env': None,
      'bench_files': bench_files(),
      'runner': None,
      'loaded_libs': [],
      'upstream': None,
  }


def error_record(phase: str, error: BaseException) -> dict[str, Any]:
  """Returns the `error` section for an exception."""
  return {
      'phase': phase,
      'type': type(error).__name__,
      'message': str(error),
      'traceback': ''.join(
          traceback.format_exception(type(error), error, error.__traceback__)
      ),
  }


def _structure_findings(result: Mapping[str, Any]) -> list[str]:
  """Validates top-level sections and keys of a result dict."""
  findings = _missing_keys('result', result, _TOP_KEYS)
  if findings:
    return findings
  if result['schema'] != SCHEMA:
    findings.append(f'schema is {result["schema"]!r}, expected {SCHEMA!r}')
  if result['status'] not in (STATUS_OK, STATUS_FAILED):
    findings.append(
        f'status is {result["status"]!r}, expected "ok" or "failed"'
    )
  sections = (
      ('run', _RUN_KEYS),
      ('config', _CONFIG_KEYS),
      ('inputs', _INPUTS_KEYS),
      ('software', _SOFTWARE_KEYS),
      ('gpu', _GPU_KEYS),
      ('init', INIT_KEYS),
      ('summary', _SUMMARY_KEYS),
      ('vram', _VRAM_KEYS),
  )
  for name, keys in sections:
    findings.extend(_missing_keys(name, result[name], keys))
  for name, keys in (('error', _ERROR_KEYS), ('cache', _CACHE_KEYS)):
    if result[name] is not None:
      findings.extend(_missing_keys(name, result[name], keys))
  if not findings:
    for name in ('start', 'end'):
      if result['gpu'][name] is not None:
        findings.extend(
            _missing_keys(
                f'gpu.{name}', result['gpu'][name], _GPU_SNAPSHOT_KEYS
            )
        )
  if isinstance(result['software'], dict):
    files = result['software'].get('bench_files')
    if not isinstance(files, dict) or not all(
        isinstance(name, str) and isinstance(digest, (str, type(None)))
        for name, digest in files.items()
    ):
      findings.append('software.bench_files does not map file names to sha256')
  if isinstance(result['vram'], dict):
    clock = result['vram'].get('clock')
    if clock not in _VRAM_CLOCKS:
      findings.append(
          f'vram.clock is {clock!r}, expected "nvidia-smi", "receive" or null'
      )
  if not isinstance(result['clips'], list):
    findings.append('clips is not a list')
  if not isinstance(result['warnings'], list):
    findings.append('warnings is not a list')
  if findings:
    return findings

  config = result['config']
  inputs = result['inputs']
  findings.extend(
      _missing_keys('config.precision', config['precision'], STAGE_KEYS)
  )
  findings.extend(
      _missing_keys('config.accelerator', config['accelerator'], STAGE_KEYS)
  )
  if not isinstance(config['settings'], dict):
    findings.append('config.settings is not an object')
  if not isinstance(config['deviations'], list) or not all(
      isinstance(item, str) for item in config['deviations']
  ):
    findings.append('config.deviations is not a list of strings')
  if inputs['prompts'] is not None:
    findings.extend(
        _missing_keys('inputs.prompts', inputs['prompts'], _PROMPTS_KEYS)
    )
  if not isinstance(inputs['files'], dict):
    findings.append('inputs.files is not an object')
  if config['backend'] not in (BACKEND_TORCH, BACKEND_LITERT):
    findings.append(f'config.backend is {config["backend"]!r}')
  if config['pipeline'] not in protocol.PIPELINES:
    findings.append(f'config.pipeline is {config["pipeline"]!r}')
  for key, minimum in (
      ('steps', 1),
      ('batch', 1),
      ('num_warmup', 0),
      ('num_timed', 0),
  ):
    value = config[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
      findings.append(
          f'config.{key} is {value!r}, expected an integer >= {minimum}'
      )
  error = result['error']
  if error is not None and not findings:
    if error['phase'] not in _ERROR_PHASES:
      findings.append(f'error.phase is {error["phase"]!r}')
  init = result['init']
  for key in INIT_KEYS:
    value = init[key]
    if value is not None and not _is_duration(value):
      findings.append(f'init.{key} is not a finite number >= 0')
  return findings


def _missing_keys(name: str, section: Any, keys: Sequence[str]) -> list[str]:
  if not isinstance(section, dict):
    return [f'{name} is not an object']
  return [f'missing key {name}.{key}' for key in keys if key not in section]


def _clip_findings(
    position: int, clip: Any, config: Mapping[str, Any], status: str
) -> list[str]:
  """Validates one clip record against the result schema and timing rules."""
  name = f'clips[{position}]'
  findings = _missing_keys(name, clip, CLIP_KEYS)
  if findings:
    return findings
  for key in ('index', 'seed', 'noise_slice'):
    val = clip[key]
    if not isinstance(val, int) or isinstance(val, bool) or val != position:
      findings.append(f'{name}.{key} is {val!r}, expected {position}')
  expected_kind = 'warmup' if position < config['num_warmup'] else 'timed'
  if clip['kind'] != expected_kind:
    findings.append(
        f'{name}.kind is {clip["kind"]!r}, expected {expected_kind!r}'
    )
  if not isinstance(clip['stages'], dict):
    findings.append(f'{name}.stages is not an object')
  if not isinstance(clip['extra'], dict):
    findings.append(f'{name}.extra is not an object')
  if not isinstance(clip['degenerate'], bool):
    findings.append(f'{name}.degenerate is not a bool')
  if clip['quiet_audio'] is not None and not isinstance(
      clip['quiet_audio'], bool
  ):
    findings.append(f'{name}.quiet_audio is not a bool or null')
  if clip['torch_stage_peaks_mib'] is not None and not isinstance(
      clip['torch_stage_peaks_mib'], dict
  ):
    findings.append(f'{name}.torch_stage_peaks_mib is not an object or null')
  if status == STATUS_OK:
    if not isinstance(clip['video_sha256'], str) or not clip['video_sha256']:
      findings.append(f'{name}.video_sha256 must be set when status is "ok"')
    if not isinstance(clip['audio_sha256'], str) or not clip['audio_sha256']:
      findings.append(f'{name}.audio_sha256 must be set when status is "ok"')

  steps = clip['denoise_step_ms']
  if not isinstance(steps, list):
    return findings + [f'{name}.denoise_step_ms is not a list']
  if len(steps) != config['steps']:
    findings.append(
        f'{name}.denoise_step_ms has {len(steps)} entries, expected'
        f' steps = {config["steps"]}'
    )

  required_durations = [
      ('text_encode_ms', clip['text_encode_ms']),
      ('denoise_ms', clip['denoise_ms']),
      ('video_vae_decode_ms', clip['video_vae_decode_ms']),
      ('audio_vae_decode_ms', clip['audio_vae_decode_ms']),
      ('exec_ms', clip['exec_ms']),
      ('total_ms', clip['total_ms']),
  ] + [(f'denoise_step_ms[{i}]', val) for i, val in enumerate(steps)]
  optional_durations = [
      (key, clip[key])
      for key in (
          'upscale_ms',
          'load_ms',
          'unload_ms',
          'other_ms',
          'postprocess_ms',
          'write_ms',
      )
      if clip[key] is not None
  ]
  bad = [
      key
      for key, val in required_durations + optional_durations
      if not _is_duration(val)
  ]
  if bad:
    return findings + [
        f'{name}.{key} is not a finite number >= 0' for key in bad
    ]

  expected_exec = (
      clip['text_encode_ms']
      + clip['denoise_ms']
      + (clip['upscale_ms'] or 0.0)
      + clip['video_vae_decode_ms']
      + clip['audio_vae_decode_ms']
  )
  if abs(clip['exec_ms'] - expected_exec) > _TOTAL_TOLERANCE_MS:
    findings.append(
        f'{name}.exec_ms is {clip["exec_ms"]!r} but stages sum to'
        f' {expected_exec!r}'
    )

  if config['backend'] == BACKEND_TORCH:
    for key in ('load_ms', 'unload_ms', 'other_ms'):
      if clip[key] is None:
        findings.append(f'{name}.{key} must not be null for torch backend')
    if (
        clip['load_ms'] is not None
        and clip['unload_ms'] is not None
        and clip['other_ms'] is not None
    ):
      parts_sum = (
          clip['exec_ms']
          + clip['load_ms']
          + clip['unload_ms']
          + clip['other_ms']
      )
      if abs(clip['total_ms'] - parts_sum) > _TOTAL_TOLERANCE_MS:
        findings.append(
            f'{name}.total_ms is {clip["total_ms"]!r} but'
            f' exec+load+unload+other sums to {parts_sum!r}'
        )
  elif config['backend'] == BACKEND_LITERT:
    parts_min = (
        clip['exec_ms']
        + (clip['load_ms'] or 0.0)
        + (clip['unload_ms'] or 0.0)
    )
    if clip['total_ms'] + _TOTAL_TOLERANCE_MS < parts_min:
      findings.append(
          f'{name}.total_ms is {clip["total_ms"]!r} but stages sum to'
          f' {parts_min!r}'
      )
  return findings


def _is_duration(value: Any) -> bool:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
      and value >= 0
  )


def _refuse_unsafe_directory(path: str, what: str) -> None:
  resolved = os.path.realpath(path)
  home = os.path.realpath(os.path.expanduser('~'))
  if resolved == os.path.sep or resolved == home:
    raise ValueError(
        f'{path}: refusing to use the root or the home directory as {what}'
    )


def _read_previous_result(out_dir: str) -> dict[str, Any] | None:
  try:
    with open(os.path.join(out_dir, RESULT_NAME), encoding='utf-8') as f:
      previous = json.load(f)
  except (OSError, json.JSONDecodeError):
    return None
  return previous if isinstance(previous, dict) else None


def _next_attempt(out_dir: str) -> int:
  attempts_dir = os.path.join(out_dir, ATTEMPTS_DIR)
  numbers = [0]
  if os.path.isdir(attempts_dir):
    for name in os.listdir(attempts_dir):
      suffix = name.removeprefix(_ATTEMPT_PREFIX)
      if name.startswith(_ATTEMPT_PREFIX) and suffix.isdecimal():
        numbers.append(int(suffix))
  return max(numbers) + 1
