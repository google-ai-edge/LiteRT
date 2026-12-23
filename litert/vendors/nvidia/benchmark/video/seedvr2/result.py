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
"""Result files and run directories of the SeedVR2 benchmark.

Every run of a benchmark driver writes one `result.json` with the schema
`v2v-bench-result/1` into its own run directory, for failed runs too:

  schema, status ("ok" | "failed"), error, run, config, inputs, software,
  gpu, init, clips[], summary, vram, cache, warnings[]

Every key is always present; a value that does not apply is null. `validate`
checks a result, including that its `summary` equals the statistics
recomputed from `clips`, so a number in a report can be traced back to the
per-clip records.

A run directory is never reused silently: a finished run of the same inputs
is reported as already complete, a finished run of other inputs is refused,
and the files of a failed or interrupted attempt are moved to
`attempts/attempt_NNN/`. Cache directories are emptied only if this benchmark
created them, and a warm run only accepts the cache of its own configuration.

Standard library only.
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

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import timing
from litert.vendors.nvidia.benchmark.video.seedvr2 import vram as vram_lib

SCHEMA = 'v2v-bench-result/1'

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
OUTPUTS_DIR = 'outputs'
ATTEMPTS_DIR = 'attempts'
# Marks a directory as a run directory created by this benchmark.
RUN_MARKER = '.v2v_run'
# Marks a directory as a cache created by this benchmark; holds its owner.
CACHE_MARKER = '.v2v_cache'

STAGE_KEYS = ('vae_encoder', 'dit', 'vae_decoder')
INIT_KEYS = (
    'total_ms',
    'import_ms',
    'load_ms',
    'compile_ms',
    'other_ms',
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
    'profile',
    'frames',
    'height',
    'width',
    'lr_height',
    'lr_width',
    'steps',
    'cfg_scale',
    'batch',
    'num_warmup',
    'num_timed',
    'env_name',
    'cache_state',
    'precision',
    'accelerator',
    'settings',
    'deviations',
)
_CONFIG_POSITIVE_INT_KEYS = (
    'frames',
    'height',
    'width',
    'lr_height',
    'lr_width',
)
_INPUTS_KEYS = (
    'dir',
    'manifest_sha256',
    'content_id',
    'content_seed',
    'k',
    'profile',
    'files',
)
_PROFILE_KEYS = ('name', 'frames', 'lr_height', 'lr_width', 'height', 'width')
_INPUT_FILES_KEYS = ('input_f32', 'dit_noise', 'vae_eps')
_INPUT_FILE_KEYS = ('file', 'sha256', 'shape')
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
_CLIP_KEYS = (
    'index',
    'kind',
    'seed',
    'noise_slice',
    'vae_encode_ms',
    'dit_ms',
    'vae_decode_ms',
    'total_ms',
    'wall_ms',
    'offload_ms',
    'postprocess_ms',
    'write_ms',
    'output',
    'output_sha256',
    'pixel_stats',
    'degenerate',
    'torch_stage_peaks_mib',
    'extra',
)
_OPTIONAL_CLIP_DURATION_KEYS = ('offload_ms', 'postprocess_ms', 'write_ms')
_PIXEL_STATS_KEYS = ('mean', 'std', 'min', 'max', 'finite')
_SUMMARY_KEYS = (
    'formal',
    'violations',
    'n_timed',
    'e2e_ms',
) + timing.STAGE_KEYS + ('offload_ms', 'wall_ms')
_VRAM_KEYS = (
    'method',
    'interval_ms',
    'clock',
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
_VRAM_CLOCKS = (None, vram_lib.CLOCK_NVIDIA_SMI, vram_lib.CLOCK_RECEIVE)
_CACHE_KEYS = ('dir', 'state', 'files_before', 'files_after')
# Keys the `gpu.start` and `gpu.end` snapshots must have when they are set.
_GPU_SNAPSHOT_KEYS = ('compute_apps',)
# total_ms may differ from the sum of its stages by this much (rounding).
_TOTAL_TOLERANCE_MS = 0.01
_ATTEMPT_PREFIX = 'attempt_'

_installed_log_handlers: list[logging.Handler] = []


def empty_result() -> dict[str, Any]:
  """Returns a result with every key of the schema present and unset.

  The drivers fill this in as a run proceeds, so a result written after a
  failure still has every key.
  """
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
          'dir': None,
          'manifest_sha256': None,
          'content_id': None,
          'content_seed': None,
          'k': None,
          'profile': dict.fromkeys(_PROFILE_KEYS),
          'files': {
              name: dict.fromkeys(_INPUT_FILE_KEYS)
              for name in _INPUT_FILES_KEYS
          },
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
          'method': vram_lib.METHOD_UNAVAILABLE,
          'rate_ok': False,
          'tracked_pids': [],
      },
      'cache': None,
      'warnings': [],
  }


def expected_summary(result: Mapping[str, Any]) -> dict[str, Any]:
  """Recomputes the `summary` section of a result from its other sections.

  Besides the counts checked by `timing.summarize`, a run is informal if
  VRAM was not sampled (`VRAM_UNAVAILABLE`), was sampled below the required
  rate (`VRAM_RATE_LT_5HZ`), a clip is degenerate (`DEGENERATE_OUTPUT`), or
  model settings depart from the formal configuration (`COLOR_FIX_ON`).

  Args:
    result: A result with valid `config`, `clips` and `vram` sections.

  Returns:
    The recomputed `summary` dictionary.
  """
  config = result['config']
  vram_section = result['vram']
  settings = config['settings']
  extra_violations = []
  if vram_section['method'] == vram_lib.METHOD_UNAVAILABLE:
    extra_violations.append(timing.VIOLATION_VRAM_UNAVAILABLE)
  elif not vram_section['rate_ok']:
    extra_violations.append(timing.VIOLATION_VRAM_RATE)
  if any(clip['degenerate'] for clip in result['clips']):
    extra_violations.append(timing.VIOLATION_DEGENERATE_OUTPUT)
  if config['backend'] == BACKEND_TORCH:
    if settings.get('color_fix') not in (None, 'off', UNKNOWN):
      extra_violations.append(timing.VIOLATION_COLOR_FIX)
  return timing.summarize(
      result['clips'],
      steps=config['steps'],
      batch=config['batch'],
      num_warmup=config['num_warmup'],
      extra_violations=extra_violations,
  )


def validate(result: Mapping[str, Any]) -> list[str]:
  """Checks a result against the schema `v2v-bench-result/1`.

  Args:
    result: The parsed `result.json`.

  Returns:
    One message per finding; empty if the result is valid.
  """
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
      findings.append(
          f'status is "ok" but config.num_timed is {config["num_timed"]!r},'
          ' expected >= 1'
      )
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
    findings.append('summary differs from the statistics recomputed from clips')
  return findings


def write_json_atomic(path: str, obj: Mapping[str, Any]) -> None:
  """Writes strict JSON through a temporary file in the same directory.

  The previous file stays intact unless the new content was serialised and
  written completely.

  Args:
    path: The file to write.
    obj: JSON-serialisable content.

  Raises:
    ValueError: If `obj` holds NaN or Infinity.
  """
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
  """Reads and validates a `result.json`.

  Args:
    path: The file.

  Returns:
    The validated result dictionary.

  Raises:
    ValueError: If the file is not JSON or `validate` reports findings; the
      message lists them.
  """
  try:
    with open(path, encoding='utf-8') as f:
      result = protocol.loads_strict_json(f.read())
  except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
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
  """Returns the sha256 over the canonical JSON of `config` and `inputs`.

  The drivers compute it from the plan of a run, before the run starts; it
  tells whether a finished run directory was made from the same inputs.

  Args:
    config: The planned `config` section.
    inputs: The planned `inputs` section.
  """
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
  """Makes a run directory ready for a new attempt.

  Args:
    out_dir: The run directory; created if missing.
    config_id: Configuration id of the run that is about to start.
    fingerprint: Fingerprint of its planned config and inputs.
    force: Run again even if a finished run of the same inputs is there.

  Returns:
    'already_complete' if the directory holds a successful result of the same
    configuration and inputs and `force` is false: nothing was changed.
    Otherwise 'fresh': whatever a previous attempt left was moved to
    `attempts/attempt_NNN/` (nothing is deleted) and the directory is ready.

  Raises:
    ValueError: If the directory holds a successful result of another
      configuration or other inputs and `force` is false, or it is not a
      directory this benchmark may write to.
  """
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
  """Returns the number of the attempt now running in a run directory."""
  return _next_attempt(out_dir)


def collect_packages(names: Sequence[str]) -> dict[str, str | None]:
  """Returns the installed version of each distribution without importing it.

  Args:
    names: Distribution names, for example 'torch' or 'diffusers'.

  Returns:
    Version by name; None for a distribution that is not installed.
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
  """Puts a cache directory into the state a run asks for.

  Args:
    cache_dir: The cache directory of one configuration.
    state: 'cold' empties the directory (creating it if missing) and writes
      `owner` into its marker file; 'warm' requires caches left by a previous
      run of the same owner; 'none' does nothing.
    owner: Configuration id without its cache-state part. A cache is never
      shared between environments, modes or profiles.

  Returns:
    `{"files_before": [...]}`: the files found before anything was removed,
    as from `list_files`, without the marker.

  Raises:
    ValueError: If the directory has content but no marker (it was not created
      by this benchmark), a warm cache is missing, empty or owned by another
      configuration, or `state` is unknown.
  """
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
  """Lists the files below a directory without following symlinks.

  Args:
    directory: The directory; a missing directory gives an empty list.

  Returns:
    `{"path": relative path, "bytes": size}` per file or symlink, sorted by
    path.
  """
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
  """Redirects stdout and stderr of the process into `console.log`.

  File descriptors 1 and 2 are pointed at `<out_dir>/console.log` (appending),
  so a run directory also holds what native libraries print: they write
  their errors straight to descriptor 2, not through Python. Redirecting the
  descriptors, rather than copying through a pipe, keeps the last lines even
  when the process dies. Python's fault handler is enabled as well.

  Args:
    out_dir: The run directory.

  Returns:
    A duplicate of the original stdout descriptor; the caller writes its
    final result line there and closes it.
  """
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
  """Sends log records to a file and to stderr, with UTC timestamps.

  The root logger is configured (level INFO), so records of libraries that
  log under their own names, such as upstream model code, diffusers and
  torch, reach the file without those libraries being configured. Calling it
  again replaces the handlers of the previous call.

  Args:
    log_path: The log file; appended to.
  """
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
  """Returns the current UTC time as `YYYY-MM-DDTHH:MM:SSZ`."""
  now = datetime.datetime.now(datetime.timezone.utc)
  return now.strftime('%Y-%m-%dT%H:%M:%SZ')


def new_run_id() -> str:
  """Returns a random id for one run."""
  return uuid.uuid4().hex


def bench_files(directory: str | None = None) -> dict[str, str | None]:
  """Returns the sha256 of the benchmark's own Python files.

  Results come from runs made at different times, some of them with an older
  copy of this folder. This says which code produced a result.

  Args:
    directory: The folder of the benchmark; None means the one this module is
      in.

  Returns:
    sha256 by file name for every `.py` file directly in the folder; None
    for a file that cannot be read.
  """
  if directory is None:
    directory = os.path.dirname(os.path.abspath(__file__))
  names = [name for name in os.listdir(directory) if name.endswith('.py')]
  digests: dict[str, str | None] = {}
  for name in sorted(names):
    try:
      with open(os.path.join(directory, name), 'rb') as f:
        digests[name] = hashlib.sha256(f.read()).hexdigest()
    except OSError:
      digests[name] = None
  return digests


def software_info(package_names: Sequence[str]) -> dict[str, Any]:
  """Returns the `software` section for the running interpreter.

  Args:
    package_names: Distributions whose versions are recorded.
  """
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
  """Returns the `error` section for an exception.

  Args:
    phase: 'preflight', 'init', 'generate' or 'finalize'.
    error: The exception that ended the run.
  """
  return {
      'phase': phase,
      'type': type(error).__name__,
      'message': str(error),
      'traceback': ''.join(
          traceback.format_exception(type(error), error, error.__traceback__)
      ),
  }


def _structure_findings(result: Mapping[str, Any]) -> list[str]:
  """Returns findings about missing keys and wrong container types."""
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
  if (
      isinstance(result['software'], dict)
      and 'bench_files' in result['software']
  ):
    files = result['software']['bench_files']
    if not isinstance(files, dict) or not all(
        isinstance(name, str) and isinstance(digest, (str, type(None)))
        for name, digest in files.items()
    ):
      findings.append('software.bench_files does not map file names to sha256')
  if isinstance(result['vram'], dict):
    if 'clock' in result['vram']:
      clock = result['vram']['clock']
      if clock not in _VRAM_CLOCKS:
        findings.append(
            f'vram.clock is {clock!r}, expected "nvidia-smi", "receive" or null'
        )
    if 'torch_stage_peaks_mib' in result['vram']:
      findings.extend(
          _stage_peaks_findings(
              'vram.torch_stage_peaks_mib',
              result['vram']['torch_stage_peaks_mib'],
          )
      )
  if isinstance(result['init'], dict):
    for key in INIT_KEYS:
      if key in result['init']:
        value = result['init'][key]
        if value is not None and not _is_duration(value):
          findings.append(f'init.{key} is not a finite number >= 0 or null')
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
  findings.extend(
      _missing_keys('inputs.profile', inputs['profile'], _PROFILE_KEYS)
  )
  files_findings = _missing_keys(
      'inputs.files', inputs['files'], _INPUT_FILES_KEYS
  )
  findings.extend(files_findings)
  if not files_findings:
    for file_key in _INPUT_FILES_KEYS:
      findings.extend(
          _missing_keys(
              f'inputs.files.{file_key}',
              inputs['files'][file_key],
              _INPUT_FILE_KEYS,
          )
      )
  if config['backend'] not in (BACKEND_TORCH, BACKEND_LITERT):
    findings.append(f'config.backend is {config["backend"]!r}')
  for key, minimum in (
      ('steps', 1),
      ('batch', 1),
      ('num_warmup', 0),
      ('num_timed', 0),
  ):
    value = config[key]
    if not _is_int(value) or value < minimum:
      findings.append(
          f'config.{key} is {value!r}, expected an integer >= {minimum}'
      )
  for key in _CONFIG_POSITIVE_INT_KEYS:
    value = config[key]
    if value is not None and (not _is_int(value) or value < 1):
      findings.append(f'config.{key} is {value!r}, expected an integer >= 1')
  error = result['error']
  if error is not None and not findings:
    if error['phase'] not in _ERROR_PHASES:
      findings.append(f'error.phase is {error["phase"]!r}')
  return findings


def _missing_keys(name: str, section: Any, keys: Sequence[str]) -> list[str]:
  if not isinstance(section, dict):
    return [f'{name} is not an object']
  return [f'missing key {name}.{key}' for key in keys if key not in section]


def _stage_peaks_findings(name: str, peaks: Any) -> list[str]:
  """Returns findings about a `torch_stage_peaks_mib` field."""
  if peaks is None:
    return []
  findings = _missing_keys(name, peaks, timing.STAGES)
  if findings:
    return findings
  for stage in timing.STAGES:
    value = peaks[stage]
    if value is not None and not _is_duration(value):
      findings.append(f'{name}.{stage} is not a finite number >= 0 or null')
  return findings


def _clip_findings(
    position: int, clip: Any, config: Mapping[str, Any], status: str
) -> list[str]:
  """Returns the findings about one clip record."""
  name = f'clips[{position}]'
  findings = _missing_keys(name, clip, _CLIP_KEYS)
  if findings:
    return findings
  for key in ('index', 'seed', 'noise_slice'):
    value = clip[key]
    if not _is_int(value) or value != position:
      findings.append(f'{name}.{key} is {value!r}, expected {position}')
  expected_kind = 'warmup' if position < config['num_warmup'] else 'timed'
  if clip['kind'] != expected_kind:
    findings.append(
        f'{name}.kind is {clip["kind"]!r}, expected {expected_kind!r}'
    )
  required_durations = timing.STAGE_KEYS + ('total_ms', 'wall_ms')
  bad_required = [
      key for key in required_durations if not _is_duration(clip[key])
  ]
  for key in bad_required:
    findings.append(f'{name}.{key} is not a finite number >= 0')
  bad_optional = set()
  for key in _OPTIONAL_CLIP_DURATION_KEYS:
    value = clip[key]
    if value is not None and not _is_duration(value):
      bad_optional.add(key)
      findings.append(f'{name}.{key} is not a finite number >= 0 or null')
  if not bad_required:
    parts_ms = sum(clip[key] for key in timing.STAGE_KEYS)
    difference_ms = clip['total_ms'] - parts_ms
    # A PyTorch run measures the borders itself: the total is the sum. A
    # runner may spend time between its stages, but not less than their sum.
    if (
        abs(difference_ms) > _TOTAL_TOLERANCE_MS
        if config['backend'] == BACKEND_TORCH
        else difference_ms < -_TOTAL_TOLERANCE_MS
    ):
      findings.append(
          f'{name}.total_ms is {clip["total_ms"]!r} but its stages sum to'
          f' {parts_ms!r}'
      )
    if config['backend'] == BACKEND_TORCH:
      if 'offload_ms' not in bad_optional:
        expected_wall = clip['total_ms'] + (clip['offload_ms'] or 0.0)
        if abs(clip['wall_ms'] - expected_wall) > _TOTAL_TOLERANCE_MS:
          findings.append(
              f'{name}.wall_ms is {clip["wall_ms"]!r} but'
              f' total_ms + offload_ms is {expected_wall!r}'
          )
    else:
      if clip['offload_ms'] is not None:
        findings.append(
            f'{name}.offload_ms is {clip["offload_ms"]!r}, expected null for'
            ' LiteRT'
        )
      if abs(clip['wall_ms'] - clip['total_ms']) > _TOTAL_TOLERANCE_MS:
        findings.append(
            f'{name}.wall_ms is {clip["wall_ms"]!r} but total_ms is'
            f' {clip["total_ms"]!r}'
        )
  output_sha256 = clip['output_sha256']
  if status == STATUS_OK:
    if not isinstance(output_sha256, str) or not output_sha256:
      findings.append(f'{name}.output_sha256 is not set')
  elif output_sha256 is not None and not isinstance(output_sha256, str):
    findings.append(f'{name}.output_sha256 is not a string or null')
  if clip['pixel_stats'] is not None:
    findings.extend(
        _missing_keys(
            f'{name}.pixel_stats', clip['pixel_stats'], _PIXEL_STATS_KEYS
        )
    )
  degenerate = clip['degenerate']
  if degenerate is not None and not isinstance(degenerate, bool):
    findings.append(
        f'{name}.degenerate is {degenerate!r}, expected a bool or null'
    )
  findings.extend(
      _stage_peaks_findings(
          f'{name}.torch_stage_peaks_mib', clip['torch_stage_peaks_mib']
      )
  )
  if not isinstance(clip['extra'], dict):
    findings.append(f'{name}.extra is not an object')
  return findings


def _is_int(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool)


def _is_duration(value: Any) -> bool:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
      and value >= 0
  )


def _refuse_unsafe_directory(path: str, what: str) -> None:
  """Raises ValueError for the root or the home directory."""
  resolved = os.path.realpath(path)
  home = os.path.realpath(os.path.expanduser('~'))
  if resolved == os.path.sep or resolved == home:
    raise ValueError(
        f'{path}: refusing to use the root or the home directory as {what}'
    )


def _read_previous_result(out_dir: str) -> dict[str, Any] | None:
  """Returns the parsed result of a run directory, or None if unusable."""
  try:
    with open(os.path.join(out_dir, RESULT_NAME), encoding='utf-8') as f:
      previous = protocol.loads_strict_json(f.read())
  except (OSError, ValueError):
    return None
  return previous if isinstance(previous, dict) else None


def _next_attempt(out_dir: str) -> int:
  """Returns one more than the highest attempt number already archived."""
  attempts_dir = os.path.join(out_dir, ATTEMPTS_DIR)
  numbers = [0]
  if os.path.isdir(attempts_dir):
    for name in os.listdir(attempts_dir):
      suffix = name.removeprefix(_ATTEMPT_PREFIX)
      if name.startswith(_ATTEMPT_PREFIX) and suffix.isdecimal():
        numbers.append(int(suffix))
  return max(numbers) + 1
