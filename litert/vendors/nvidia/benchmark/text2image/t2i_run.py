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

The drivers of the text2image benchmark differ in how images are generated,
not in how a run is planned, watched and recorded. This module holds the
common steps, so a number means the same whichever driver wrote it:

- finding and checking the initial latent file of a run;
- the GPU snapshot at the start and end of a run and the warnings about a
  shared or busy GPU;
- closing the VRAM sampler into the `vram` section and its two CSV files;
- validating and writing `result.json`, and the final `RESULT` line.

Standard library only.
"""

from collections.abc import Callable, Sequence
import logging
import os
import sys
import types
from typing import Any

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_vram

# Another compute process is on the GPU at start; informational.
WARNING_GPU_SHARED = 'GPU_SHARED'
# The GPU was busy before the run loaded anything.
WARNING_GPU_BUSY = 'GPU_BUSY_AT_START'
# Other processes changed their GPU memory during the run, so the device-wide
# peak above idle is not this run's memory alone.
WARNING_GPU_SHARED_MEMORY_CHANGED = 'GPU_SHARED_MEMORY_CHANGED'
WARNING_PROMPTS_NOT_CANONICAL = 'PROMPTS_NOT_CANONICAL'
WARNING_LATENTS_MANIFEST_MISSING = 'LATENTS_MANIFEST_MISSING'
# A teardown step raised; recorded as `FINALIZE_STEP_FAILED:<step>`.
WARNING_FINALIZE_STEP_FAILED = 'FINALIZE_STEP_FAILED'

GPU_BUSY_UTILIZATION_PCT = 10
GPU_SHARED_MEMORY_CHANGE_MIB = 64

_EXIT_BY_PHASE = types.MappingProxyType({
    t2i_result.PHASE_PREFLIGHT: t2i_result.EXIT_PREFLIGHT,
    t2i_result.PHASE_INIT: t2i_result.EXIT_INIT,
    t2i_result.PHASE_GENERATE: t2i_result.EXIT_GENERATE,
    t2i_result.PHASE_FINALIZE: t2i_result.EXIT_INTERNAL,
})


def exit_status_for_phase(phase: str) -> int:
  """Returns the exit status of a run that failed in `phase`."""
  return _EXIT_BY_PHASE[phase]


def plan_prompts(path: str) -> tuple[list[str], dict[str, Any], list[str]]:
  """Reads the prompt file of a run.

  Args:
    path: The prompt file.

  Returns:
    The prompts, the `inputs.prompts` record, and warnings
    (`PROMPTS_NOT_CANONICAL` if the file is not the benchmark's own).

  Raises:
    ValueError: If the file is not a valid prompt file.
    OSError: If it cannot be read.
  """
  prompts = t2i_protocol.load_prompts(path)
  sha256 = t2i_protocol.sha256_file(path)
  warnings = []
  if sha256 != t2i_protocol.PROMPTS_SHA256:
    warnings.append(WARNING_PROMPTS_NOT_CANONICAL)
  record = {
      'path': os.path.abspath(path),
      'sha256': sha256,
      'count': len(prompts),
  }
  return prompts, record, warnings


def plan_latents(
    latents_dir: str | None,
    latents_file: str | None,
    height: int,
    width: int,
    num_images: int,
) -> tuple[str, t2i_protocol.NpyHeader, dict[str, Any], list[str]]:
  """Finds and checks the initial latent file of a run.

  Args:
    latents_dir: Directory of the latent files and their manifest; the file name
      follows from the resolution. None if `latents_file` is given.
    latents_file: The latent file itself. Without a manifest beside it the file
      is accepted with the warning `LATENTS_MANIFEST_MISSING`.
    height: Image height in pixels.
    width: Image width in pixels.
    num_images: Number of slices the run needs.

  Returns:
    The path, its `.npy` header, the `inputs.latents` record and warnings.

  Raises:
    ValueError: Naming what is missing or wrong with the file.
  """
  if latents_file:
    path = os.path.abspath(latents_file)
  elif latents_dir:
    path = os.path.join(
        os.path.abspath(latents_dir),
        t2i_protocol.latents_filename(
            height, width, t2i_protocol.DEFAULT_LATENTS_K
        ),
    )
  else:
    raise ValueError('neither a latent directory nor a latent file was given')
  if not os.path.isfile(path):
    raise ValueError(f'{path}: latent file not found')
  header = t2i_protocol.check_latents_file(path, height, width, num_images)
  directory = os.path.dirname(path)
  warnings = []
  if os.path.isfile(os.path.join(directory, t2i_protocol.MANIFEST_NAME)):
    sha256 = t2i_protocol.verify_manifest(directory, os.path.basename(path))[
        'sha256'
    ]
  elif latents_file:
    warnings.append(WARNING_LATENTS_MANIFEST_MISSING)
    sha256 = t2i_protocol.sha256_file(path)
  else:
    raise ValueError(
        f'{directory}: no {t2i_protocol.MANIFEST_NAME}; a latent directory'
        ' needs the manifest written by make_latents.py'
    )
  record = {
      'path': path,
      'sha256': sha256,
      'shape': list(header.shape),
      'k': header.shape[0],
  }
  return path, header, record, warnings


def gpu_snapshot(
    gpu_index: int, command: Sequence[str] | None
) -> dict[str, Any]:
  """Returns the state of the GPU and its compute processes right now.

  Args:
    gpu_index: Index of the GPU, as in `nvidia-smi -i`.
    command: argv prefix that runs nvidia-smi; None means `nvidia-smi`.

  Returns:
    The fields of `t2i_vram.query_gpu` plus `compute_apps`.
  """
  snapshot = t2i_vram.query_gpu(gpu_index, command)
  snapshot['compute_apps'] = t2i_vram.query_compute_apps(gpu_index, command)
  return snapshot


def gpu_start_warnings(
    sampler: t2i_vram.NvidiaSmiSampler,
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
    sampler: t2i_vram.NvidiaSmiSampler, out_dir: str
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
  sampler.write_csv(os.path.join(out_dir, t2i_result.VRAM_CSV_NAME))
  t2i_vram.write_process_csv(
      os.path.join(out_dir, t2i_result.VRAM_PROCESS_CSV_NAME), process_samples
  )
  vram = sampler.summary()
  vram['samples_csv'] = t2i_result.VRAM_CSV_NAME
  vram['process_samples_csv'] = t2i_result.VRAM_PROCESS_CSV_NAME
  vram['torch_max_memory_allocated_mib'] = None
  vram['torch_max_memory_reserved_mib'] = None
  warnings = []
  if (
      vram['others_max_mib'] is not None
      and vram['others_max_mib'] - vram['others_min_mib']
      > GPU_SHARED_MEMORY_CHANGE_MIB
  ):
    warnings.append(WARNING_GPU_SHARED_MEMORY_CHANGED)
  return vram, warnings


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
  # Any teardown failure is recorded as a warning so remaining cleanup and
  # result writing still run.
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

  Returns:
    The exit status: unchanged, or 1 if the result was invalid and the run
    had not failed already.
  """
  findings = t2i_result.validate(result)
  if findings:
    logging.error('the result does not validate: %s', '; '.join(findings))
    result['status'] = t2i_result.STATUS_FAILED
    if result['error'] is None:
      result['error'] = {
          'phase': t2i_result.PHASE_FINALIZE,
          'type': 'InvalidResult',
          'message': '; '.join(findings),
          'traceback': '',
      }
    exit_status = exit_status or t2i_result.EXIT_INTERNAL
  path = os.path.join(out_dir, t2i_result.RESULT_NAME)
  t2i_result.write_json_atomic(path, result)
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
      f'RESULT {os.path.join(out_dir, t2i_result.RESULT_NAME)}'
      f' status={status} exit={exit_status}\n'
  )
  if real_stdout is None:
    sys.stdout.write(line)
    sys.stdout.flush()
  else:
    os.write(real_stdout, line.encode('utf-8'))
    os.close(real_stdout)
