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
"""Common run lifecycle steps shared by every LTX-2.5 driver (stdlib only)."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import logging
import math
import os
import sys
from typing import Any

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import vram as vram_mod

WARNING_GPU_SHARED = 'GPU_SHARED'
WARNING_GPU_BUSY = 'GPU_BUSY_AT_START'
WARNING_GPU_SHARED_MEMORY_CHANGED = 'GPU_SHARED_MEMORY_CHANGED'
WARNING_PROMPTS_NOT_CANONICAL = 'PROMPTS_NOT_CANONICAL'
WARNING_FINALIZE_STEP_FAILED = 'FINALIZE_STEP_FAILED'

GPU_BUSY_UTILIZATION_PCT = 10
GPU_SHARED_MEMORY_CHANGE_MIB = 64

_EXIT_BY_PHASE = {
    result_mod.PHASE_PREFLIGHT: result_mod.EXIT_PREFLIGHT,
    result_mod.PHASE_INIT: result_mod.EXIT_INIT,
    result_mod.PHASE_GENERATE: result_mod.EXIT_GENERATE,
    result_mod.PHASE_FINALIZE: result_mod.EXIT_INTERNAL,
}


def exit_status_for_phase(phase: str) -> int:
  """Returns the exit status of a run that failed in `phase`."""
  return _EXIT_BY_PHASE[phase]


def plan_prompts(path: str) -> tuple[list[str], dict[str, Any], list[str]]:
  """Reads and validates a prompt file, flagging non-canonical digests."""
  prompts = protocol.load_prompts(path)
  sha256 = protocol.sha256_file(path)
  warnings = []
  if sha256 != protocol.PROMPTS_SHA256:
    warnings.append(WARNING_PROMPTS_NOT_CANONICAL)
  record = {
      'path': os.path.abspath(path),
      'sha256': sha256,
      'count': len(prompts),
  }
  return prompts, record, warnings


@dataclasses.dataclass(frozen=True)
class InputPlan:
  """Verified inputs directory, schedule and absolute paths for a run.

  Attributes:
    inputs_dir: Absolute path of the inputs directory.
    manifest_sha256: sha256 of the manifest file.
    manifest: Verified manifest of the inputs directory.
    profile: Clip profile of the inputs.
    k: Number of clip slices that the noise files hold.
    prompts_path: Path of the prompt file in use.
    prompts: Prompts of the run.
    prompts_record: `prompts` section recorded in the result.
    schedule: One request per clip of the run.
    video_init_noise: Path of the initial video noise file.
    audio_init_noise: Path of the initial audio noise file.
    video_step_noise: Path of the per-step video noise file.
    audio_step_noise: Path of the per-step audio noise file.
    warnings: Warnings found while planning the prompts.
  """

  inputs_dir: str
  manifest_sha256: str
  manifest: Mapping[str, Any]
  profile: protocol.Profile
  k: int
  prompts_path: str
  prompts: tuple[str, ...]
  prompts_record: Mapping[str, Any]
  schedule: tuple[protocol.ClipRequest, ...]
  video_init_noise: str
  audio_init_noise: str
  video_step_noise: str
  audio_step_noise: str
  warnings: tuple[str, ...]

  def record(
      self,
      model: Mapping[str, Any] | None = None,
      external_code: Mapping[str, Any] | None = None,
      include_noise_files: bool = True,
  ) -> dict[str, Any]:
    """Returns the `inputs` section dictionary for `result.json`.

    Args:
      model: Description of the model files, recorded as `model`. None
        records null.
      external_code: Description of the external code, recorded as
        `external_code`. None records null.
      include_noise_files: Whether to list the four noise files under `files`.
    """
    entries = {
        entry['file']: entry for entry in self.manifest['files']
    }
    files: dict[str, Any] = {}
    if include_noise_files:
      for key, filename in (
          ('video_init_noise', protocol.VIDEO_INIT_NOISE_FILE),
          ('audio_init_noise', protocol.AUDIO_INIT_NOISE_FILE),
          ('video_step_noise', protocol.VIDEO_STEP_NOISE_FILE),
          ('audio_step_noise', protocol.AUDIO_STEP_NOISE_FILE),
      ):
        entry = entries[filename]
        files[key] = {
            'file': filename,
            'sha256': entry['sha256'],
            'shape': list(entry['shape']),
        }
    return {
        'dir': self.inputs_dir,
        'manifest_sha256': self.manifest_sha256,
        'content_id': self.manifest['content_id'],
        'k': self.k,
        'profile': dataclasses.asdict(self.profile),
        'prompts': dict(self.prompts_record),
        'files': files,
        'model': dict(model) if model is not None else None,
        'external_code': (
            dict(external_code) if external_code is not None else None
        ),
    }


def plan_inputs(
    inputs_dir: str,
    num_warmup: int,
    num_timed: int,
    prompts_path: str | None = None,
) -> InputPlan:
  """Verifies `inputs_dir`, builds the clip schedule and checks the K bound.

  Args:
    inputs_dir: Directory produced by `make_ltx25_inputs.py`.
    num_warmup: Warm-up clips.
    num_timed: Timed clips.
    prompts_path: Optional override prompt file; defaults to
      `<inputs_dir>/prompts.txt`.

  Returns:
    The verified `InputPlan`.

  Raises:
    ValueError: Naming any manifest/file verification failure or if
      `num_warmup + num_timed > k`.
  """
  abs_dir = os.path.abspath(inputs_dir)
  manifest = protocol.verify_inputs(abs_dir)
  manifest_path = os.path.join(abs_dir, protocol.MANIFEST_NAME)
  manifest_sha256 = protocol.sha256_file(manifest_path)
  profile = protocol.profile_from_dict(manifest['profile'])
  k = int(manifest['k'])
  schedule = protocol.build_schedule(num_warmup, num_timed)
  if len(schedule) > k:
    raise ValueError(
        f'{abs_dir}: requested {len(schedule)} clips'
        f' (num_warmup={num_warmup} + num_timed={num_timed}), but the input'
        f' files hold only k={k} slices (the schedule never wraps)'
    )
  resolved_prompts = (
      os.path.abspath(prompts_path)
      if prompts_path is not None
      else os.path.join(abs_dir, protocol.PROMPTS_NAME)
  )
  prompts, prompts_record, warnings = plan_prompts(resolved_prompts)
  return InputPlan(
      inputs_dir=abs_dir,
      manifest_sha256=manifest_sha256,
      manifest=manifest,
      profile=profile,
      k=k,
      prompts_path=resolved_prompts,
      prompts=tuple(prompts),
      prompts_record=prompts_record,
      schedule=tuple(schedule),
      video_init_noise=os.path.join(abs_dir, protocol.VIDEO_INIT_NOISE_FILE),
      audio_init_noise=os.path.join(abs_dir, protocol.AUDIO_INIT_NOISE_FILE),
      video_step_noise=os.path.join(abs_dir, protocol.VIDEO_STEP_NOISE_FILE),
      audio_step_noise=os.path.join(abs_dir, protocol.AUDIO_STEP_NOISE_FILE),
      warnings=tuple(warnings),
  )


def gpu_snapshot(
    gpu_index: int, command: Sequence[str] | None
) -> dict[str, Any]:
  """Returns GPU state and compute processes right now.

  Args:
    gpu_index: Index of the GPU, as in `nvidia-smi -i`.
    command: argv prefix that runs nvidia-smi. None runs `nvidia-smi`.

  Returns:
    The fields of `vram.query_gpu` plus `compute_apps`, the result of
    `vram.query_compute_apps`.
  """
  snapshot = vram_mod.query_gpu(gpu_index, command)
  snapshot['compute_apps'] = vram_mod.query_compute_apps(gpu_index, command)
  return snapshot


def gpu_start_warnings(
    sampler: vram_mod.NvidiaSmiSampler,
    snapshot: dict[str, Any],
    own_pids: Sequence[int],
) -> tuple[list[str], int | None]:
  """Judges GPU state after the idle baseline.

  Args:
    sampler: Sampler that has recorded the idle baseline.
    snapshot: GPU snapshot from `gpu_snapshot`.
    own_pids: Ids of the processes that belong to this run.

  Returns:
    The warnings to record and the highest GPU utilization in percent during
    the idle baseline. The utilization is None when the sampler has none.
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
    sampler: vram_mod.NvidiaSmiSampler, out_dir: str
) -> tuple[dict[str, Any], list[str]]:
  """Stops `sampler`, writes both CSVs and builds the `vram` section."""
  sampler.stop()
  _, process_samples, _, _ = sampler.snapshot()
  sampler.write_csv(os.path.join(out_dir, result_mod.VRAM_CSV_NAME))
  vram_mod.write_process_csv(
      os.path.join(out_dir, result_mod.VRAM_PROCESS_CSV_NAME), process_samples
  )
  vram_section = sampler.summary()
  vram_section['samples_csv'] = result_mod.VRAM_CSV_NAME
  vram_section['process_samples_csv'] = result_mod.VRAM_PROCESS_CSV_NAME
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
  """Runs a teardown step, recording a warning if it raises."""
  try:
    return step()
  # A teardown step may raise anything, and the steps after it must still run.
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception('teardown step %s failed', name)
    result['warnings'].append(f'{WARNING_FINALIZE_STEP_FAILED}:{name}')
    return None


def _sanitize_for_strict_json(value: Any) -> Any:
  if isinstance(value, float) and not math.isfinite(value):
    return None
  if isinstance(value, dict):
    return {k: _sanitize_for_strict_json(v) for k, v in value.items()}
  if isinstance(value, list):
    return [_sanitize_for_strict_json(v) for v in value]
  return value


def write_result(
    out_dir: str, result: dict[str, Any], exit_status: int
) -> int:
  """Validates `result` and writes `result.json` atomically."""
  findings = result_mod.validate(result)
  if findings:
    logging.error('the result does not validate: %s', '; '.join(findings))
    result['status'] = result_mod.STATUS_FAILED
    if result['error'] is None:
      result['error'] = {
          'phase': result_mod.PHASE_FINALIZE,
          'type': 'InvalidResult',
          'message': '; '.join(findings),
          'traceback': '',
      }
    exit_status = exit_status or result_mod.EXIT_INTERNAL
  path = os.path.join(out_dir, result_mod.RESULT_NAME)
  try:
    result_mod.write_json_atomic(path, result)
  except ValueError as e:
    logging.error('sanitizing non-strict JSON before writing %s: %s', path, e)
    result['status'] = result_mod.STATUS_FAILED
    if result['error'] is None:
      result['error'] = {
          'phase': result_mod.PHASE_FINALIZE,
          'type': 'InvalidResult',
          'message': str(e),
          'traceback': '',
      }
    exit_status = exit_status or result_mod.EXIT_INTERNAL
    result_mod.write_json_atomic(path, _sanitize_for_strict_json(result))
  logging.info(
      'wrote %s (status %s, exit %d)', path, result['status'], exit_status
  )
  return exit_status


def emit_result_line(
    real_stdout: int | None, out_dir: str, status: str, exit_status: int
) -> None:
  """Prints the final `RESULT <result.json> status=... exit=...` line.

  Args:
    real_stdout: File descriptor to write the line to. It is closed after the
      write. None writes the line to `sys.stdout`.
    out_dir: Run directory that holds `result.json`.
    status: Status of the run.
    exit_status: Exit status of the process.
  """
  line = (
      f'RESULT {os.path.join(out_dir, result_mod.RESULT_NAME)}'
      f' status={status} exit={exit_status}\n'
  )
  if real_stdout is None:
    sys.stdout.write(line)
    sys.stdout.flush()
  else:
    os.write(real_stdout, line.encode('utf-8'))
    os.close(real_stdout)
