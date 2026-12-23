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

import contextlib
import csv
import io
import json
import os
import tempfile
from typing import Any
import unittest
from unittest import mock

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_run
from litert.vendors.nvidia.benchmark.text2image import t2i_testing
from litert.vendors.nvidia.benchmark.text2image import t2i_vram


def _sampler(
    memory: list[int],
    utilization: list[int | None],
    idle_count: int,
    processes: list[dict[int, int]] | None = None,
) -> t2i_vram.NvidiaSmiSampler:
  """A sampler that was never started, holding synthetic samples at 10 Hz."""
  sampler = t2i_vram.NvidiaSmiSampler(interval_ms=100)
  for index, (value, percent) in enumerate(zip(memory, utilization)):
    sampler.samples.append(
        t2i_vram.Sample(10.0 + index * 0.1, f'ts{index}', value, percent)
    )
  for index, tick in enumerate(processes or []):
    for pid, used in tick.items():
      sampler.process_samples.append(
          t2i_vram.ProcessSample(10.0 + index * 0.1, f'ts{index}', pid, used)
      )
  sampler.marks['idle_end'] = 10.0 + (idle_count - 1) * 0.1 + 0.05
  return sampler


class T2iRunTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name


class PlanInputsTest(T2iRunTestCase):

  def test_canonical_prompts(self):
    prompts, record, warnings = t2i_run.plan_prompts(t2i_testing.PROMPTS_PATH)
    self.assertEqual(8, len(prompts))
    self.assertEqual(
        {
            'path': t2i_testing.PROMPTS_PATH,
            'sha256': t2i_protocol.PROMPTS_SHA256,
            'count': 8,
        },
        record,
    )
    self.assertEqual([], warnings)

  def test_other_prompts_are_flagged_and_bad_ones_rejected(self):
    path = os.path.join(self.tmp, 'prompts.txt')
    with open(path, 'w') as f:
      f.write(''.join(f'Prompt {letter}\n' for letter in 'abcdefgh'))
    prompts, record, warnings = t2i_run.plan_prompts(path)
    self.assertEqual('Prompt c', prompts[2])
    self.assertEqual(t2i_protocol.sha256_file(path), record['sha256'])
    self.assertEqual(['PROMPTS_NOT_CANONICAL'], warnings)
    with open(path, 'w') as f:
      f.write('one line\n')
    with self.assertRaisesRegex(ValueError, 'expected 8 prompts'):
      t2i_run.plan_prompts(path)

  def test_latents_from_a_directory_with_manifest(self):
    directory = os.path.join(self.tmp, 'latents')
    path = t2i_testing.write_latents(directory, 32, 48, 16)
    found, header, record, warnings = t2i_run.plan_latents(
        directory, None, 32, 48, 12
    )
    self.assertEqual(path, found)
    self.assertEqual((16, 128, 2, 3), header.shape)
    self.assertEqual(
        {
            'path': path,
            'sha256': t2i_protocol.sha256_file(path),
            'shape': [16, 128, 2, 3],
            'k': 16,
        },
        record,
    )
    self.assertEqual([], warnings)

  def test_latent_file_without_manifest_is_flagged(self):
    directory = os.path.join(self.tmp, 'latents')
    path = t2i_testing.write_latents(directory, 32, 32, 16, manifest=False)
    _, _, record, warnings = t2i_run.plan_latents(None, path, 32, 32, 4)
    self.assertEqual(t2i_protocol.sha256_file(path), record['sha256'])
    self.assertEqual(['LATENTS_MANIFEST_MISSING'], warnings)
    with self.assertRaisesRegex(ValueError, r'no latents_manifest\.json'):
      t2i_run.plan_latents(directory, None, 32, 32, 4)

  def test_latent_problems_are_named(self):
    directory = os.path.join(self.tmp, 'latents')
    path = t2i_testing.write_latents(directory, 32, 32, 16)
    with self.assertRaisesRegex(
        ValueError, 'K is 16 slices, but 17 are needed'
    ):
      t2i_run.plan_latents(None, path, 32, 32, 17)
    with self.assertRaisesRegex(ValueError, r'grid size is \(2, 2\)'):
      t2i_run.plan_latents(None, path, 64, 64, 4)
    with self.assertRaisesRegex(ValueError, 'latent file not found'):
      t2i_run.plan_latents(directory, None, 64, 64, 4)
    with self.assertRaisesRegex(ValueError, 'neither a latent directory'):
      t2i_run.plan_latents(None, None, 32, 32, 4)
    with open(path, 'r+b') as f:
      f.seek(-1, os.SEEK_END)
      last = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes((last[0] ^ 1,)))
    for arguments in ((directory, None), (None, path)):
      with self.assertRaisesRegex(ValueError, 'differs from the manifest'):
        t2i_run.plan_latents(*arguments, 32, 32, 4)


class GpuTest(T2iRunTestCase):

  def test_gpu_snapshot(self):
    environment = {
        'FAKE_NVIDIA_SMI_MEMORY_MIB': '700',
        'FAKE_NVIDIA_SMI_APPS': '77:other job:386',
    }
    with mock.patch.dict(os.environ, environment):
      snapshot = t2i_run.gpu_snapshot(
          0, t2i_testing.program_argv('fake_nvidia_smi')
      )
    self.assertEqual('Fake GPU 9000', snapshot['name'])
    self.assertEqual(700, snapshot['memory_used_mib'])
    self.assertEqual(
        [{'pid': 77, 'process_name': 'other job', 'used_memory_mib': 386}],
        snapshot['compute_apps'],
    )

  def _warnings(self, apps, utilization, own_pids=(4242,)):
    sampler = _sampler([500] * len(utilization), utilization, len(utilization))
    snapshot = {'compute_apps': apps}
    return t2i_run.gpu_start_warnings(sampler, snapshot, own_pids)

  def test_quiet_gpu_has_no_warnings(self):
    self.assertEqual(([], 3), self._warnings([], [0, 3, 1]))

  def test_other_process_is_a_note(self):
    other = {'pid': 77, 'process_name': 'other', 'used_memory_mib': 386}
    own = {'pid': 4242, 'process_name': 'python3', 'used_memory_mib': 10}
    with self.assertLogs(level='WARNING'):
      self.assertEqual(
          (['GPU_SHARED'], 0), self._warnings([own, other], [0, 0])
      )
    self.assertEqual(([], 0), self._warnings([own], [0, 0]))

  def test_busy_gpu(self):
    self.assertEqual(
        (['GPU_BUSY_AT_START'], 50), self._warnings([], [2, 50, 4])
    )
    self.assertEqual((['GPU_BUSY_AT_START'], 11), self._warnings([], [11, 0]))
    self.assertEqual(([], 10), self._warnings([], [10, 10]))
    self.assertEqual(([], None), self._warnings([], [None, None]))

  def test_only_utilization_before_the_run_counts(self):
    # Two idle samples, then the run itself drives the GPU to 99 %.
    sampler = _sampler([500, 500, 9000, 9000], [1, 2, 99, 99], idle_count=2)
    self.assertEqual(
        ([], 2), t2i_run.gpu_start_warnings(sampler, {'compute_apps': []}, [1])
    )

  def test_tail_of_a_previous_run_is_not_a_busy_gpu(self):
    # As a driver does: wait for the baseline, mark its end, then judge.
    environment = {'FAKE_NVIDIA_SMI_UTILIZATION': '83,83,63,63,0'}
    with mock.patch.dict(os.environ, environment):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=t2i_testing.program_argv('fake_nvidia_smi')
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.mark(t2i_vram.MARK_IDLE_END)
      sampler.stop()
    self.assertEqual(
        ([], 0), t2i_run.gpu_start_warnings(sampler, {'compute_apps': []}, [])
    )

  def test_gpu_that_never_settles_is_busy(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=t2i_testing.program_argv('fake_nvidia_smi')
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertFalse(sampler.wait_for_idle_baseline(timeout=0.5))
      sampler.mark(t2i_vram.MARK_IDLE_END)
      sampler.stop()
    self.assertEqual(
        (['GPU_BUSY_AT_START'], 50),
        t2i_run.gpu_start_warnings(sampler, {'compute_apps': []}, []),
    )

  def test_shared_and_busy_together(self):
    other = {'pid': 77, 'process_name': 'other', 'used_memory_mib': 386}
    with self.assertLogs(level='WARNING'):
      self.assertEqual(
          (['GPU_SHARED', 'GPU_BUSY_AT_START'], 60),
          self._warnings([other], [60, 60]),
      )


class FinishVramTest(T2iRunTestCase):

  def _finish(self, others: list[int]) -> tuple[dict[str, Any], list[str]]:
    count = len(others)
    sampler = _sampler(
        [500 + 1000 * index for index in range(count)],
        [0] * count,
        idle_count=1,
        processes=[
            {4242: 100 * index, 77: used} for index, used in enumerate(others)
        ],
    )
    sampler.track_pid(4242)
    sampler.bad_lines = 2
    return t2i_run.finish_vram(sampler, self.tmp)

  def test_vram_section_and_csv_files(self):
    vram, warnings = self._finish([386, 386, 390, 386])
    self.assertEqual([], warnings)
    # Exactly the keys of the result schema.
    self.assertEqual(set(t2i_testing.make_result()['vram']), set(vram))
    self.assertEqual('nvidia-smi', vram['method'])
    self.assertEqual(500, vram['idle_mib'])
    self.assertEqual(3000, vram['peak_minus_idle_mib'])
    self.assertEqual(2, vram['bad_lines'])
    self.assertEqual([4242], vram['tracked_pids'])
    self.assertEqual(300, vram['process_peak_mib'])
    self.assertEqual(386, vram['others_min_mib'])
    self.assertEqual(390, vram['others_max_mib'])
    self.assertIsNone(vram['torch_max_memory_allocated_mib'])
    self.assertIsNone(vram['torch_max_memory_reserved_mib'])
    self.assertEqual('vram_samples.csv', vram['samples_csv'])
    self.assertEqual('vram_process_samples.csv', vram['process_samples_csv'])
    for name, rows in (
        (vram['samples_csv'], 4),
        (vram['process_samples_csv'], 8),
    ):
      with open(os.path.join(self.tmp, name), newline='') as f:
        self.assertEqual(rows + 1, len(list(csv.reader(f))), name)

  def test_others_that_move_more_than_64_mib(self):
    _, warnings = self._finish([386, 450])
    self.assertEqual([], warnings)  # 64 MiB is still steady.
    _, warnings = self._finish([386, 451])
    self.assertEqual(['GPU_SHARED_MEMORY_CHANGED'], warnings)
    _, warnings = self._finish([1704, 386, 1704])
    self.assertEqual(['GPU_SHARED_MEMORY_CHANGED'], warnings)

  def test_no_samples_at_all(self):
    sampler = t2i_vram.NvidiaSmiSampler()
    vram, warnings = t2i_run.finish_vram(sampler, self.tmp)
    self.assertEqual([], warnings)
    self.assertEqual('unavailable', vram['method'])
    self.assertIsNone(vram['others_max_mib'])
    self.assertTrue(os.path.isfile(os.path.join(self.tmp, 'vram_samples.csv')))


class WriteResultTest(T2iRunTestCase):

  def _read(self) -> dict[str, Any]:
    with open(os.path.join(self.tmp, 'result.json')) as f:
      return json.load(f)

  def test_valid_result_is_written_unchanged(self):
    result = t2i_testing.make_result()
    self.assertEqual(0, t2i_run.write_result(self.tmp, result, 0))
    self.assertEqual('ok', self._read()['status'])
    self.assertEqual(
        result, t2i_result.load_result(os.path.join(self.tmp, 'result.json'))
    )

  def test_exit_status_of_a_failed_run_is_kept(self):
    result = t2i_testing.make_result()
    result['status'] = 'failed'
    result['error'] = t2i_result.error_record('generate', RuntimeError('boom'))
    self.assertEqual(5, t2i_run.write_result(self.tmp, result, 5))
    self.assertEqual('boom', self._read()['error']['message'])

  def test_invalid_result_is_never_a_success(self):
    result = t2i_testing.make_result()
    result['summary']['e2e_ms']['median'] += 1.0
    with self.assertLogs(level='ERROR') as logs:
      self.assertEqual(1, t2i_run.write_result(self.tmp, result, 0))
    self.assertIn('does not validate', '\n'.join(logs.output))
    written = self._read()
    self.assertEqual('failed', written['status'])
    self.assertEqual('finalize', written['error']['phase'])
    self.assertEqual('InvalidResult', written['error']['type'])
    self.assertIn('summary differs', written['error']['message'])

  def test_invalid_result_of_a_failed_run_keeps_its_error_and_status(self):
    result = t2i_testing.make_result()
    result['status'] = 'failed'
    result['error'] = t2i_result.error_record('init', RuntimeError('first'))
    result['images'].pop()
    with self.assertLogs(level='ERROR'):
      self.assertEqual(4, t2i_run.write_result(self.tmp, result, 4))
    self.assertEqual('first', self._read()['error']['message'])

  def test_exit_status_for_phase(self):
    self.assertEqual(
        [3, 4, 5, 1],
        [
            t2i_run.exit_status_for_phase(phase)
            for phase in ('preflight', 'init', 'generate', 'finalize')
        ],
    )


class EmitResultLineTest(T2iRunTestCase):

  def test_to_sys_stdout(self):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      t2i_run.emit_result_line(None, '/runs/a b', 'ok', 0)
    self.assertEqual(
        'RESULT /runs/a b/result.json status=ok exit=0\n', stdout.getvalue()
    )

  def test_to_a_descriptor_which_is_closed(self):
    read_end, write_end = os.pipe()
    t2i_run.emit_result_line(write_end, '/runs/x', 'failed', 5)
    with os.fdopen(read_end) as pipe:
      # Reading to the end only returns because the write end was closed.
      self.assertEqual(
          'RESULT /runs/x/result.json status=failed exit=5\n', pipe.read()
      )
    with self.assertRaises(OSError):
      os.close(write_end)


if __name__ == '__main__':
  unittest.main()
