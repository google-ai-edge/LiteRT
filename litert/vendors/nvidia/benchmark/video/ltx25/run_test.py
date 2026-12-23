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

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import run as run_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import testing
from litert.vendors.nvidia.benchmark.video.ltx25 import vram as vram_mod


def _sampler(
    memory: list[int],
    utilization: list[int | None],
    idle_count: int,
    processes: list[dict[int, int]] | None = None,
) -> vram_mod.NvidiaSmiSampler:
  """A sampler that was never started, holding synthetic samples at 10 Hz."""
  sampler = vram_mod.NvidiaSmiSampler(interval_ms=100)
  for index, (value, percent) in enumerate(zip(memory, utilization)):
    sampler.samples.append(
        vram_mod.Sample(10.0 + index * 0.1, f'ts{index}', value, percent)
    )
  for index, tick in enumerate(processes or []):
    for pid, used in tick.items():
      sampler.process_samples.append(
          vram_mod.ProcessSample(10.0 + index * 0.1, f'ts{index}', pid, used)
      )
  sampler.marks['idle_end'] = 10.0 + (idle_count - 1) * 0.1 + 0.05
  return sampler


class RunTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name


class PlanInputsTest(RunTestCase):

  def test_canonical_prompts(self):
    prompts, record, warnings = run_mod.plan_prompts(testing.PROMPTS_PATH)
    self.assertEqual(4, len(prompts))
    self.assertEqual(
        {
            'path': os.path.abspath(testing.PROMPTS_PATH),
            'sha256': protocol.PROMPTS_SHA256,
            'count': 4,
        },
        record,
    )
    self.assertEqual([], warnings)

  def test_other_prompts_are_flagged_and_bad_ones_rejected(self):
    path = os.path.join(self.tmp, 'prompts.txt')
    with open(path, 'w', encoding='ascii') as f:
      f.write('Prompt a\nPrompt b\nPrompt c\nPrompt d\n')
    prompts, record, warnings = run_mod.plan_prompts(path)
    self.assertEqual('Prompt c', prompts[2])
    self.assertEqual(protocol.sha256_file(path), record['sha256'])
    self.assertEqual(['PROMPTS_NOT_CANONICAL'], warnings)
    with open(path, 'w', encoding='ascii') as f:
      f.write('one line\n')
    with self.assertRaisesRegex(ValueError, 'expected 4 prompts'):
      run_mod.plan_prompts(path)

  def test_canonical_inputs_plan_and_record(self):
    inputs_dir = os.path.join(self.tmp, 'in')
    testing.write_tiny_inputs(inputs_dir, k=8)
    plan = run_mod.plan_inputs(inputs_dir, num_warmup=2, num_timed=5)
    self.assertEqual(os.path.abspath(inputs_dir), plan.inputs_dir)
    self.assertEqual(7, len(plan.schedule))
    self.assertEqual(
        [0, 1, 2, 3, 0, 1, 2], [req.prompt_index for req in plan.schedule]
    )
    self.assertEqual((), plan.warnings)
    rec = plan.record(model={'name': protocol.MODEL})
    self.assertEqual(plan.manifest['content_id'], rec['content_id'])
    self.assertEqual(4, len(rec['files']))
    self.assertEqual(protocol.PROMPTS_SHA256, rec['prompts']['sha256'])
    rec_up = plan.record(include_noise_files=False)
    self.assertEqual({}, rec_up['files'])

  def test_inputs_problems_are_named(self):
    inputs_dir = os.path.join(self.tmp, 'in')
    testing.write_tiny_inputs(inputs_dir, k=4)
    with self.assertRaisesRegex(ValueError, 'k=4'):
      run_mod.plan_inputs(inputs_dir, num_warmup=2, num_timed=3)

    alt_prompts = os.path.join(self.tmp, 'alt_prompts.txt')
    with open(alt_prompts, 'w', encoding='ascii') as f:
      f.write('One.\nTwo.\nThree.\nFour.\n')
    plan = run_mod.plan_inputs(
        inputs_dir, num_warmup=1, num_timed=2, prompts_path=alt_prompts
    )
    self.assertEqual((run_mod.WARNING_PROMPTS_NOT_CANONICAL,), plan.warnings)

    noise_path = os.path.join(inputs_dir, protocol.VIDEO_STEP_NOISE_FILE)
    with open(noise_path, 'r+b') as f:
      f.seek(-1, os.SEEK_END)
      last = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes((last[0] ^ 1,)))
    with self.assertRaisesRegex(ValueError, 'video_step_noise_f32.npy.*sha256'):
      run_mod.plan_inputs(inputs_dir, num_warmup=1, num_timed=1)

    os.remove(os.path.join(inputs_dir, protocol.MANIFEST_NAME))
    with self.assertRaisesRegex(ValueError, 'no inputs manifest'):
      run_mod.plan_inputs(inputs_dir, num_warmup=1, num_timed=1)


class GpuTest(RunTestCase):

  def test_gpu_snapshot(self):
    environment = {
        'FAKE_NVIDIA_SMI_MEMORY_MIB': '700',
        'FAKE_NVIDIA_SMI_APPS': '77:other job:386',
    }
    with mock.patch.dict(os.environ, environment):
      snapshot = run_mod.gpu_snapshot(
          0, testing.program_argv('fake_nvidia_smi')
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
    return run_mod.gpu_start_warnings(sampler, snapshot, own_pids)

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
    sampler = _sampler([500, 500, 9000, 9000], [1, 2, 99, 99], idle_count=2)
    self.assertEqual(
        ([], 2), run_mod.gpu_start_warnings(sampler, {'compute_apps': []}, [1])
    )

  def test_tail_of_a_previous_run_is_not_a_busy_gpu(self):
    environment = {'FAKE_NVIDIA_SMI_UTILIZATION': '83,83,63,63,0'}
    with mock.patch.dict(os.environ, environment):
      sampler = vram_mod.NvidiaSmiSampler(
          interval_ms=20, command=testing.program_argv('fake_nvidia_smi')
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.mark(vram_mod.MARK_IDLE_END)
      sampler.stop()
    self.assertEqual(
        ([], 0), run_mod.gpu_start_warnings(sampler, {'compute_apps': []}, [])
    )

  def test_gpu_that_never_settles_is_busy(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
      sampler = vram_mod.NvidiaSmiSampler(
          interval_ms=20, command=testing.program_argv('fake_nvidia_smi')
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertFalse(sampler.wait_for_idle_baseline(timeout=0.5))
      sampler.mark(vram_mod.MARK_IDLE_END)
      sampler.stop()
    self.assertEqual(
        (['GPU_BUSY_AT_START'], 50),
        run_mod.gpu_start_warnings(sampler, {'compute_apps': []}, []),
    )

  def test_shared_and_busy_together(self):
    other = {'pid': 77, 'process_name': 'other', 'used_memory_mib': 386}
    with self.assertLogs(level='WARNING'):
      self.assertEqual(
          (['GPU_SHARED', 'GPU_BUSY_AT_START'], 60),
          self._warnings([other], [60, 60]),
      )


class FinishVramTest(RunTestCase):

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
    return run_mod.finish_vram(sampler, self.tmp)

  def test_vram_section_and_csv_files(self):
    vram_sec, warnings = self._finish([386, 386, 390, 386])
    self.assertEqual([], warnings)
    self.assertEqual(set(testing.make_result()['vram']), set(vram_sec))
    self.assertEqual('nvidia-smi', vram_sec['method'])
    self.assertEqual(500, vram_sec['idle_mib'])
    self.assertEqual(3000, vram_sec['peak_minus_idle_mib'])
    self.assertEqual(2, vram_sec['bad_lines'])
    self.assertEqual([4242], vram_sec['tracked_pids'])
    self.assertEqual(300, vram_sec['process_peak_mib'])
    self.assertEqual(386, vram_sec['others_min_mib'])
    self.assertEqual(390, vram_sec['others_max_mib'])
    self.assertIsNone(vram_sec['torch_max_memory_allocated_mib'])
    self.assertIsNone(vram_sec['torch_max_memory_reserved_mib'])
    self.assertIsNone(vram_sec['torch_stage_peaks_mib'])
    self.assertEqual('vram_samples.csv', vram_sec['samples_csv'])
    self.assertEqual(
        'vram_process_samples.csv', vram_sec['process_samples_csv']
    )
    for name, rows in (
        (vram_sec['samples_csv'], 4),
        (vram_sec['process_samples_csv'], 8),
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
    sampler = vram_mod.NvidiaSmiSampler()
    vram_sec, warnings = run_mod.finish_vram(sampler, self.tmp)
    self.assertEqual([], warnings)
    self.assertEqual('unavailable', vram_sec['method'])
    self.assertIsNone(vram_sec['others_max_mib'])
    self.assertTrue(os.path.isfile(os.path.join(self.tmp, 'vram_samples.csv')))


class WriteResultTest(RunTestCase):

  def _read(self) -> dict[str, Any]:
    with open(os.path.join(self.tmp, 'result.json'), encoding='utf-8') as f:
      return json.load(f)

  def test_valid_result_is_written_unchanged(self):
    res = testing.make_result()
    self.assertEqual(0, run_mod.write_result(self.tmp, res, 0))
    self.assertEqual('ok', self._read()['status'])
    self.assertEqual(
        res, result_mod.load_result(os.path.join(self.tmp, 'result.json'))
    )

  def test_exit_status_of_a_failed_run_is_kept(self):
    res = testing.make_result()
    res['status'] = 'failed'
    res['error'] = result_mod.error_record('generate', RuntimeError('boom'))
    self.assertEqual(5, run_mod.write_result(self.tmp, res, 5))
    self.assertEqual('boom', self._read()['error']['message'])

  def test_invalid_result_is_never_a_success(self):
    res = testing.make_result()
    res['summary']['e2e_ms']['median'] += 1.0
    with self.assertLogs(level='ERROR') as logs:
      self.assertEqual(1, run_mod.write_result(self.tmp, res, 0))
    self.assertIn('does not validate', '\n'.join(logs.output))
    written = self._read()
    self.assertEqual('failed', written['status'])
    self.assertEqual('finalize', written['error']['phase'])
    self.assertEqual('InvalidResult', written['error']['type'])
    self.assertIn('summary differs', written['error']['message'])

  def test_invalid_result_of_a_failed_run_keeps_its_error_and_status(self):
    res = testing.make_result()
    res['status'] = 'failed'
    res['error'] = result_mod.error_record('init', RuntimeError('first'))
    res['clips'].pop()
    with self.assertLogs(level='ERROR'):
      self.assertEqual(4, run_mod.write_result(self.tmp, res, 4))
    self.assertEqual('first', self._read()['error']['message'])

  def test_nan_in_result_is_sanitized_and_written(self):
    res = testing.make_result()
    res['clips'][0]['extra']['peak_rss_mb'] = float('nan')
    with self.assertLogs(level='ERROR'):
      self.assertEqual(1, run_mod.write_result(self.tmp, res, 0))
    written = self._read()
    self.assertEqual('failed', written['status'])
    self.assertIsNone(written['clips'][0]['extra']['peak_rss_mb'])
    self.assertEqual('InvalidResult', written['error']['type'])

  def test_exit_status_for_phase(self):
    self.assertEqual(
        [3, 4, 5, 1],
        [
            run_mod.exit_status_for_phase(phase)
            for phase in ('preflight', 'init', 'generate', 'finalize')
        ],
    )

  def test_guarded_step_records_warning(self):
    res = testing.make_result()
    with self.assertLogs(level='ERROR'):
      self.assertIsNone(run_mod.guarded_step(res, 'close', lambda: 1 / 0))
    self.assertEqual(['FINALIZE_STEP_FAILED:close'], res['warnings'])


class EmitResultLineTest(RunTestCase):

  def test_to_sys_stdout(self):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      run_mod.emit_result_line(None, '/runs/a b', 'ok', 0)
    self.assertEqual(
        'RESULT /runs/a b/result.json status=ok exit=0\n', stdout.getvalue()
    )

  def test_to_a_descriptor_which_is_closed(self):
    read_end, write_end = os.pipe()
    run_mod.emit_result_line(write_end, '/runs/x', 'failed', 5)
    with os.fdopen(read_end) as pipe:
      self.assertEqual(
          'RESULT /runs/x/result.json status=failed exit=5\n', pipe.read()
      )
    with self.assertRaises(OSError):
      os.close(write_end)


if __name__ == '__main__':
  unittest.main()
