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
"""Steps of a benchmark run that every driver performs the same way.

The drivers of the SeedVR2 benchmark differ in how clips are restored, not in
how a run is planned, watched and recorded. This module holds the common
steps, so a number means the same whichever driver wrote it:

- verifying an inputs directory and building the clip schedule (`plan_inputs`);
- the GPU snapshot at the start and end of a run and the warnings about a
  shared or busy GPU;
- closing the VRAM sampler into the `vram` section and its two CSV files;
- guarded teardown steps, validating and writing `result.json`, and the final
  `RESULT` line.

Standard library only.
"""

from collections.abc import Callable, Sequence
import dataclasses
import logging
import math
import os
import sys
import types
from typing import Any

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import vram as vram_lib

# Another compute process is on the GPU at start; informational.
WARNING_GPU_SHARED = 'GPU_SHARED'
# The GPU was busy before the run loaded anything.
WARNING_GPU_BUSY = 'GPU_BUSY_AT_START'
# Other processes changed their GPU memory during the run, so the device-wide
# peak above idle is not this run's memory alone.
WARNING_GPU_SHARED_MEMORY_CHANGED = 'GPU_SHARED_MEMORY_CHANGED'
# A teardown step raised; recorded as `FINALIZE_STEP_FAILED:<step>`.
WARNING_FINALIZE_STEP_FAILED = 'FINALIZE_STEP_FAILED'

GPU_BUSY_UTILIZATION_PCT = 10
GPU_SHARED_MEMORY_CHANGE_MIB = 64

_EXIT_BY_PHASE = types.MappingProxyType({
    result_lib.PHASE_PREFLIGHT: result_lib.EXIT_PREFLIGHT,
    result_lib.PHASE_INIT: result_lib.EXIT_INIT,
    result_lib.PHASE_GENERATE: result_lib.EXIT_GENERATE,
    result_lib.PHASE_FINALIZE: result_lib.EXIT_INTERNAL,
})
_RECORD_FILES = (
    ('input_f32', protocol.INPUT_F32_NAME),
    ('dit_noise', protocol.DIT_NOISE_NAME),
    ('vae_eps', protocol.VAE_EPS_NAME),
)


@dataclasses.dataclass(frozen=True)
class InputPlan:
  """Verified inputs and clip schedule of a benchmark run.

  Attributes:
    inputs_dir: Absolute path of the inputs directory.
    manifest: Verified manifest loaded from `inputs_manifest.json`.
    manifest_sha256: Lower-case hex sha256 of `inputs_manifest.json`.
    profile: Validated clip profile of the inputs directory.
    k: Number of noise slices stored in `dit_noise_f32.npy` and
      `vae_eps_f32.npy`.
    schedule: Ordered clip requests (`warmup` then `timed`).
    input_f32: Absolute path of `input_f32.npy`.
    input_u8: Absolute path of `input_u8.npy`.
    lr_u8: Absolute path of `lr_u8.npy`.
    dit_noise: Absolute path of `dit_noise_f32.npy`.
    vae_eps: Absolute path of `vae_eps_f32.npy`.
  """

  inputs_dir: str
  manifest: dict[str, Any]
  manifest_sha256: str
  profile: protocol.Profile
  k: int
  schedule: list[protocol.ClipRequest]
  input_f32: str
  input_u8: str
  lr_u8: str
  dit_noise: str
  vae_eps: str

  def record(self) -> dict[str, Any]:
    """Returns the `inputs` section of a result for this plan."""
    by_file = {entry['file']: entry for entry in self.manifest['files']}
    files = {}
    for key, filename in _RECORD_FILES:
      entry = by_file[filename]
      files[key] = {
          'file': entry['file'],
          'sha256': entry['sha256'],
          'shape': list(entry['shape']),
      }
    return {
        'dir': self.inputs_dir,
        'manifest_sha256': self.manifest_sha256,
        'content_id': self.manifest['content_id'],
        'content_seed': self.manifest.get('content_seed'),
        'k': self.k,
        'profile': protocol.profile_to_dict(self.profile),
        'files': files,
    }


def exit_status_for_phase(phase: str) -> int:
  """Returns the exit status of a run that failed in `phase`."""
  return _EXIT_BY_PHASE[phase]


def plan_inputs(inputs_dir: str, num_warmup: int, num_timed: int) -> InputPlan:
  """Verifies an inputs directory and builds the clip schedule for a run.

  Args:
    inputs_dir: Directory written by `make_video_inputs.py`.
    num_warmup: Number of warm-up clips.
    num_timed: Number of timed clips.

  Returns:
    The verified `InputPlan`.

  Raises:
    ValueError: Naming the problem if the schedule counts are invalid,
      `inputs_dir` is missing or fails `protocol.verify_inputs`, or
      `num_warmup + num_timed > k` (the schedule never wraps).
  """
  schedule = protocol.build_schedule(num_warmup, num_timed)
  abs_dir = os.path.abspath(inputs_dir)
  if not os.path.isdir(abs_dir):
    raise ValueError(f'{abs_dir}: inputs directory not found')
  manifest = protocol.verify_inputs(abs_dir)
  k = manifest['k']
  needed = len(schedule)
  if needed > k:
    raise ValueError(
        f'{abs_dir}: inputs have k={k} noise slices, but num_warmup +'
        f' num_timed = {needed} clips are needed (the schedule never wraps)'
    )
  profile = protocol.profile_from_dict(manifest['profile'])
  manifest_sha256 = protocol.sha256_file(
      os.path.join(abs_dir, protocol.MANIFEST_NAME)
  )
  return InputPlan(
      inputs_dir=abs_dir,
      manifest=manifest,
      manifest_sha256=manifest_sha256,
      profile=profile,
      k=k,
      schedule=schedule,
      input_f32=protocol.file_path(abs_dir, protocol.INPUT_F32_NAME),
      input_u8=protocol.file_path(abs_dir, protocol.INPUT_U8_NAME),
      lr_u8=protocol.file_path(abs_dir, protocol.LR_U8_NAME),
      dit_noise=protocol.file_path(abs_dir, protocol.DIT_NOISE_NAME),
      vae_eps=protocol.file_path(abs_dir, protocol.VAE_EPS_NAME),
  )


def gpu_snapshot(
    gpu_index: int, command: Sequence[str] | None
) -> dict[str, Any]:
  """Returns the state of the GPU and its compute processes right now.

  Args:
    gpu_index: Index of the GPU, as in `nvidia-smi -i`.
    command: argv prefix that runs nvidia-smi; None means `nvidia-smi`.

  Returns:
    The fields of `vram.query_gpu` plus `compute_apps`.
  """
  snapshot = vram_lib.query_gpu(gpu_index, command)
  snapshot['compute_apps'] = vram_lib.query_compute_apps(gpu_index, command)
  return snapshot


def gpu_start_warnings(
    sampler: vram_lib.NvidiaSmiSampler,
    snapshot: dict[str, Any],
    own_pids: Sequence[int],
) -> tuple[list[str], int | None]:
  """Judges the GPU at the start of a run, after the idle baseline.

  Args:
    sampler: The sampler, with 'idle_end' marked.
    snapshot: `gpu_snapshot` taken at the start.
    own_pids: Processes of the benchmark itself.

  Returns:
    The warnings and the highest utilization of the idle baseline (None if
    not reported). `GPU_SHARED`: another compute process is on the GPU, which
    is normal on a shared machine and never fails a run. `GPU_BUSY_AT_START`:
    the baseline still shows utilization above 10 %, which happens only when
    the GPU did not settle before `wait_for_idle_baseline` gave up.
  """
  warnings = []
  others = [
      app for app in snapshot['compute_apps'] if app['pid'] not in own_pids
  ]
  if others:
    warnings.append(WARNING_GPU_SHARED)
    logging.warning('other compute processes on the GPU: %s', others)
  idle_utilization = sampler.summary()['idle_utilization_pct_max']
  if (
      idle_utilization is not None
      and idle_utilization > GPU_BUSY_UTILIZATION_PCT
  ):
    warnings.append(WARNING_GPU_BUSY)
  return warnings, idle_utilization


def finish_vram(
    sampler: vram_lib.NvidiaSmiSampler, out_dir: str
) -> tuple[dict[str, Any], list[str]]:
  """Stops the sampler and turns its samples into the `vram` section.

  Writes `vram_samples.csv` and `vram_process_samples.csv` into the run
  directory.

  Args:
    sampler: The sampler of the run.
    out_dir: The run directory.

  Returns:
    The `vram` section (the torch allocator fields are None) and warnings:
    `GPU_SHARED_MEMORY_CHANGED` if other processes moved by more than 64 MiB.
  """
  sampler.stop()
  _, process_samples, _, _ = sampler.snapshot()
  sampler.write_csv(os.path.join(out_dir, result_lib.VRAM_CSV_NAME))
  vram_lib.write_process_csv(
      os.path.join(out_dir, result_lib.VRAM_PROCESS_CSV_NAME), process_samples
  )
  vram_section = sampler.summary()
  vram_section['samples_csv'] = result_lib.VRAM_CSV_NAME
  vram_section['process_samples_csv'] = result_lib.VRAM_PROCESS_CSV_NAME
  vram_section['torch_max_memory_allocated_mib'] = None
  vram_section['torch_max_memory_reserved_mib'] = None
  vram_section['torch_stage_peaks_mib'] = None
  warnings = []
  if (
      vram_section['others_max_mib'] is not None
      and vram_section['others_max_mib'] - vram_section['others_min_mib']
      > GPU_SHARED_MEMORY_CHANGE_MIB
  ):
    warnings.append(WARNING_GPU_SHARED_MEMORY_CHANGED)
  return vram_section, warnings


def guarded_step(
    result: dict[str, Any], name: str, step: Callable[[], Any]
) -> Any:
  """Runs one teardown step of a run so that its failure stops nothing.

  Teardown must go on whatever a backend, the GPU or the file system does at
  that point: the sampler has to stop and the result has to be written.

  Args:
    result: The result under construction; a failure is recorded in its
      `warnings` as `FINALIZE_STEP_FAILED:<name>`.
    name: Name of the step.
    step: The step.

  Returns:
    What the step returned, or None if it raised.
  """
  try:
    return step()
  # Catch all exceptions so one teardown failure cannot stop other steps or
  # prevent result.json from being written.
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception('teardown step %s failed', name)
    result['warnings'].append(f'{WARNING_FINALIZE_STEP_FAILED}:{name}')
    return None


def write_result(out_dir: str, result: dict[str, Any], exit_status: int) -> int:
  """Validates a result and writes `result.json`.

  A result that does not validate is a bug in the driver; it is written as a
  failed result so that it is never reported as a success.

  Args:
    out_dir: The run directory.
    result: The assembled result; `status` and `error` may be changed.
    exit_status: The exit status decided so far.

  A NaN or an Infinity cannot be written as JSON. Each one is replaced by
  null and named in the error of the result, which is then failed, so that
  even such a run leaves a `result.json`.

  Returns:
    The exit status: unchanged, or 1 if the result was invalid and the run
    had not failed already.
  """
  non_finite = _null_non_finite(result, '')
  findings = result_lib.validate(result)
  if non_finite:
    findings.insert(
        0,
        'NaN or Infinity, written as null, at ' + ', '.join(non_finite),
    )
  if findings:
    logging.error('the result does not validate: %s', '; '.join(findings))
    result['status'] = result_lib.STATUS_FAILED
    if result['error'] is None:
      result['error'] = {
          'phase': result_lib.PHASE_FINALIZE,
          'type': 'InvalidResult',
          'message': '; '.join(findings),
          'traceback': '',
      }
    exit_status = exit_status or result_lib.EXIT_INTERNAL
  path = os.path.join(out_dir, result_lib.RESULT_NAME)
  result_lib.write_json_atomic(path, result)
  logging.info(
      'wrote %s (status %s, exit %d)', path, result['status'], exit_status
  )
  return exit_status


def emit_result_line(
    real_stdout: int | None, out_dir: str, status: str, exit_status: int
) -> None:
  """Prints the final `RESULT <result.json> status=... exit=...` line.

  Args:
    real_stdout: Descriptor of the original stdout when the console is captured
      (it is closed afterwards); None to print to `sys.stdout`.
    out_dir: The run directory.
    status: 'ok' or 'failed'.
    exit_status: The exit status of the run.
  """
  line = (
      f'RESULT {os.path.join(out_dir, result_lib.RESULT_NAME)}'
      f' status={status} exit={exit_status}\n'
  )
  if real_stdout is None:
    sys.stdout.write(line)
    sys.stdout.flush()
  else:
    os.write(real_stdout, line.encode('utf-8'))
    os.close(real_stdout)


def _null_non_finite(value: Any, pointer: str) -> list[str]:
  """Replaces NaN and Infinity in a JSON-like value by None, in place.

  Args:
    value: A dict or list of the result, at any depth.
    pointer: JSON pointer of `value`.

  Returns:
    The JSON pointers of the replaced numbers.
  """
  if isinstance(value, dict):
    items: Any = list(value.items())
  elif isinstance(value, list):
    items = list(enumerate(value))
  else:
    return []
  replaced = []
  for key, item in items:
    token = str(key).replace('~', '~0').replace('/', '~1')
    item_pointer = f'{pointer}/{token}'
    if isinstance(item, float) and not math.isfinite(item):
      value[key] = None
      replaced.append(item_pointer)
    else:
      replaced.extend(_null_non_finite(item, item_pointer))
  return replaced
