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

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import run
from litert.vendors.nvidia.benchmark.video.seedvr2 import testing
from litert.vendors.nvidia.benchmark.video.seedvr2 import vram as vram_lib


def _sampler(
    memory: list[int],
    utilization: list[int | None],
    idle_count: int,
    processes: list[dict[int, int]] | None = None,
) -> vram_lib.NvidiaSmiSampler:
  """A sampler that was never started, holding synthetic samples at 10 Hz."""
  sampler = vram_lib.NvidiaSmiSampler(interval_ms=100)
  for index, (value, percent) in enumerate(zip(memory, utilization)):
    sampler.samples.append(
        vram_lib.Sample(10.0 + index * 0.1, f'ts{index}', value, percent)
    )
  for index, tick in enumerate(processes or []):
    for pid, used in tick.items():
      sampler.process_samples.append(
          vram_lib.ProcessSample(10.0 + index * 0.1, f'ts{index}', pid, used)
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

  def test_plan_inputs_returns_paths_schedule_and_record(self):
    inputs_dir = os.path.join(self.tmp, 'inputs')
    manifest = testing.write_inputs(
        inputs_dir, profile=testing.TINY_PROFILE, k=4, content_seed=7
    )
    # Pass a non-canonical relative path to check abs normalization.
    rel_dir = os.path.relpath(inputs_dir)
    plan = run.plan_inputs(rel_dir, num_warmup=1, num_timed=3)

    self.assertEqual(os.path.abspath(inputs_dir), plan.inputs_dir)
    self.assertEqual(manifest, plan.manifest)
    self.assertEqual(
        protocol.sha256_file(os.path.join(inputs_dir, protocol.MANIFEST_NAME)),
        plan.manifest_sha256,
    )
    self.assertEqual(testing.TINY_PROFILE, plan.profile)
    self.assertEqual(4, plan.k)
    self.assertEqual(protocol.build_schedule(1, 3), plan.schedule)
    self.assertEqual(
        os.path.join(plan.inputs_dir, protocol.INPUT_F32_NAME), plan.input_f32
    )
    self.assertEqual(
        os.path.join(plan.inputs_dir, protocol.INPUT_U8_NAME), plan.input_u8
    )
    self.assertEqual(
        os.path.join(plan.inputs_dir, protocol.LR_U8_NAME), plan.lr_u8
    )
    self.assertEqual(
        os.path.join(plan.inputs_dir, protocol.DIT_NOISE_NAME), plan.dit_noise
    )
    self.assertEqual(
        os.path.join(plan.inputs_dir, protocol.VAE_EPS_NAME), plan.vae_eps
    )
    for path in (
        plan.input_f32,
        plan.input_u8,
        plan.lr_u8,
        plan.dit_noise,
        plan.vae_eps,
    ):
      self.assertTrue(os.path.isabs(path), path)
      self.assertTrue(os.path.isfile(path), path)

    record = plan.record()
    self.assertEqual(plan.inputs_dir, record['dir'])
    self.assertEqual(plan.manifest_sha256, record['manifest_sha256'])
    self.assertEqual(manifest['content_id'], record['content_id'])
    self.assertEqual(7, record['content_seed'])
    self.assertEqual(4, record['k'])
    self.assertEqual(
        protocol.profile_to_dict(testing.TINY_PROFILE), record['profile']
    )
    self.assertEqual(
        {'input_f32', 'dit_noise', 'vae_eps'}, set(record['files'])
    )
    self.assertEqual(
        protocol.INPUT_F32_NAME, record['files']['input_f32']['file']
    )
    self.assertEqual(
        protocol.sha256_file(plan.input_f32),
        record['files']['input_f32']['sha256'],
    )
    self.assertEqual([1, 3, 5, 32, 32], record['files']['input_f32']['shape'])
    self.assertEqual([4, 16, 2, 4, 4], record['files']['dit_noise']['shape'])
    self.assertEqual([4, 16, 2, 4, 4], record['files']['vae_eps']['shape'])
    # The record plugs straight into a result and validates.
    result = testing.make_result(
        profile=testing.TINY_PROFILE, num_warmup=1, num_timed=3
    )
    result['inputs'] = record
    self.assertEqual([], result_lib.validate(result))

  def test_plan_inputs_rejects_clips_exceeding_k(self):
    inputs_dir = os.path.join(self.tmp, 'inputs')
    testing.write_inputs(inputs_dir, profile=testing.TINY_PROFILE, k=3)
    # Exactly k clips succeeds.
    plan = run.plan_inputs(inputs_dir, num_warmup=1, num_timed=2)
    self.assertEqual(3, len(plan.schedule))
    # One more clip exceeds k and must not wrap.
    with self.assertRaisesRegex(ValueError, r'k=3.*4 clips'):
      run.plan_inputs(inputs_dir, num_warmup=2, num_timed=2)

  def test_plan_inputs_rejects_tampered_file(self):
    inputs_dir = os.path.join(self.tmp, 'inputs')
    testing.write_inputs(inputs_dir, profile=testing.TINY_PROFILE, k=4)
    target = os.path.join(inputs_dir, protocol.INPUT_F32_NAME)
    with open(target, 'r+b') as f:
      f.seek(-1, os.SEEK_END)
      last = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes((last[0] ^ 1,)))
    with self.assertRaisesRegex(
        ValueError, r'input_f32\.npy.*sha256.*differs from the manifest'
    ):
      run.plan_inputs(inputs_dir, num_warmup=1, num_timed=2)

  def test_plan_inputs_rejects_missing_dir_manifest_or_bad_counts(self):
    missing_dir = os.path.join(self.tmp, 'missing')
    with self.assertRaisesRegex(ValueError, 'inputs directory not found'):
      run.plan_inputs(missing_dir, num_warmup=1, num_timed=2)
    empty_dir = os.path.join(self.tmp, 'empty')
    os.makedirs(empty_dir)
    with self.assertRaisesRegex(ValueError, 'no inputs manifest'):
      run.plan_inputs(empty_dir, num_warmup=1, num_timed=2)
    inputs_dir = os.path.join(self.tmp, 'inputs')
    testing.write_inputs(inputs_dir, profile=testing.TINY_PROFILE, k=4)
    with self.assertRaisesRegex(ValueError, 'num_warmup must be >= 0'):
      run.plan_inputs(inputs_dir, num_warmup=-1, num_timed=2)
    with self.assertRaisesRegex(ValueError, 'num_timed must be >= 1'):
      run.plan_inputs(inputs_dir, num_warmup=0, num_timed=0)


class GpuTest(RunTestCase):

  def test_gpu_snapshot(self):
    environment = {
        'FAKE_NVIDIA_SMI_MEMORY_MIB': '700',
        'FAKE_NVIDIA_SMI_APPS': '77:other job:386',
    }
    with mock.patch.dict(os.environ, environment):
      snapshot = run.gpu_snapshot(0, testing.program_argv('fake_nvidia_smi'))
    self.assertEqual('Fake GPU 9000', snapshot['name'])
    self.assertEqual(700, snapshot['memory_used_mib'])
    self.assertEqual(
        [{'pid': 77, 'process_name': 'other job', 'used_memory_mib': 386}],
        snapshot['compute_apps'],
    )

  def _warnings(self, apps, utilization, own_pids=(4242,)):
    sampler = _sampler([500] * len(utilization), utilization, len(utilization))
    snapshot = {'compute_apps': apps}
    return run.gpu_start_warnings(sampler, snapshot, own_pids)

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
        ([], 2), run.gpu_start_warnings(sampler, {'compute_apps': []}, [1])
    )

  def test_tail_of_a_previous_run_is_not_a_busy_gpu(self):
    # As a driver does: wait for the baseline, mark its end, then judge.
    environment = {'FAKE_NVIDIA_SMI_UTILIZATION': '83,83,63,63,0'}
    with mock.patch.dict(os.environ, environment):
      sampler = vram_lib.NvidiaSmiSampler(
          interval_ms=20, command=testing.program_argv('fake_nvidia_smi')
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.mark(vram_lib.MARK_IDLE_END)
      sampler.stop()
    self.assertEqual(
        ([], 0), run.gpu_start_warnings(sampler, {'compute_apps': []}, [])
    )

  def test_gpu_that_never_settles_is_busy(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
      sampler = vram_lib.NvidiaSmiSampler(
          interval_ms=20, command=testing.program_argv('fake_nvidia_smi')
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertFalse(sampler.wait_for_idle_baseline(timeout=0.5))
      sampler.mark(vram_lib.MARK_IDLE_END)
      sampler.stop()
    self.assertEqual(
        (['GPU_BUSY_AT_START'], 50),
        run.gpu_start_warnings(sampler, {'compute_apps': []}, []),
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
    return run.finish_vram(sampler, self.tmp)

  def test_vram_section_and_csv_files(self):
    vram_section, warnings = self._finish([386, 386, 390, 386])
    self.assertEqual([], warnings)
    # Exactly the keys of the result schema.
    self.assertEqual(set(testing.make_result()['vram']), set(vram_section))
    self.assertEqual('nvidia-smi', vram_section['method'])
    self.assertEqual(500, vram_section['idle_mib'])
    self.assertEqual(3000, vram_section['peak_minus_idle_mib'])
    self.assertEqual(2, vram_section['bad_lines'])
    self.assertEqual([4242], vram_section['tracked_pids'])
    self.assertEqual(300, vram_section['process_peak_mib'])
    self.assertEqual(386, vram_section['others_min_mib'])
    self.assertEqual(390, vram_section['others_max_mib'])
    self.assertIsNone(vram_section['torch_max_memory_allocated_mib'])
    self.assertIsNone(vram_section['torch_max_memory_reserved_mib'])
    self.assertIsNone(vram_section['torch_stage_peaks_mib'])
    self.assertEqual('vram_samples.csv', vram_section['samples_csv'])
    self.assertEqual(
        'vram_process_samples.csv', vram_section['process_samples_csv']
    )
    for name, rows in (
        (vram_section['samples_csv'], 4),
        (vram_section['process_samples_csv'], 8),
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
    sampler = vram_lib.NvidiaSmiSampler()
    vram_section, warnings = run.finish_vram(sampler, self.tmp)
    self.assertEqual([], warnings)
    self.assertEqual('unavailable', vram_section['method'])
    self.assertIsNone(vram_section['others_max_mib'])
    self.assertIsNone(vram_section['torch_stage_peaks_mib'])
    self.assertTrue(os.path.isfile(os.path.join(self.tmp, 'vram_samples.csv')))


class GuardedStepTest(RunTestCase):

  def test_returns_value_or_records_warning_on_error(self):
    result = result_lib.empty_result()
    self.assertEqual(42, run.guarded_step(result, 'close', lambda: 42))
    self.assertEqual([], result['warnings'])

    def fail():
      raise RuntimeError('teardown boom')

    with self.assertLogs(level='ERROR') as logs:
      self.assertIsNone(run.guarded_step(result, 'gpu_end', fail))
    self.assertIn('teardown step gpu_end failed', '\n'.join(logs.output))
    self.assertEqual(['FINALIZE_STEP_FAILED:gpu_end'], result['warnings'])


class WriteResultTest(RunTestCase):

  def _read(self) -> dict[str, Any]:
    with open(os.path.join(self.tmp, 'result.json')) as f:
      return json.load(f)

  def test_valid_result_is_written_unchanged(self):
    result = testing.make_result()
    self.assertEqual(0, run.write_result(self.tmp, result, 0))
    self.assertEqual('ok', self._read()['status'])
    self.assertEqual(
        result, result_lib.load_result(os.path.join(self.tmp, 'result.json'))
    )

  def test_exit_status_of_a_failed_run_is_kept(self):
    result = testing.make_result()
    result['status'] = 'failed'
    result['error'] = result_lib.error_record('generate', RuntimeError('boom'))
    self.assertEqual(5, run.write_result(self.tmp, result, 5))
    self.assertEqual('boom', self._read()['error']['message'])

  def test_invalid_result_is_never_a_success(self):
    result = testing.make_result()
    result['summary']['e2e_ms']['median'] += 1.0
    with self.assertLogs(level='ERROR') as logs:
      self.assertEqual(1, run.write_result(self.tmp, result, 0))
    self.assertIn('does not validate', '\n'.join(logs.output))
    written = self._read()
    self.assertEqual('failed', written['status'])
    self.assertEqual('finalize', written['error']['phase'])
    self.assertEqual('InvalidResult', written['error']['type'])
    self.assertIn('summary differs', written['error']['message'])

  def test_invalid_result_of_a_failed_run_keeps_its_error_and_status(self):
    result = testing.make_result()
    result['status'] = 'failed'
    result['error'] = result_lib.error_record('init', RuntimeError('first'))
    result['clips'].pop()
    with self.assertLogs(level='ERROR'):
      self.assertEqual(4, run.write_result(self.tmp, result, 4))
    self.assertEqual('first', self._read()['error']['message'])

  def test_non_finite_numbers_are_written_as_null_and_fail_the_run(self):
    result = testing.make_result()
    result['clips'][3]['extra'] = {
        'peak_rss_mb': float('nan'),
        'a/b~c': float('inf'),
        'ok': 1.5,
    }
    result['software']['runner'] = {'config': {'budget': [float('inf')]}}
    result['init']['load_ms'] = float('-inf')
    with self.assertLogs(level='ERROR'):
      self.assertEqual(1, run.write_result(self.tmp, result, 0))
    with open(os.path.join(self.tmp, 'result.json')) as f:
      text = f.read()
    # The file is strict JSON: no NaN or Infinity literal in it.
    written = json.loads(text, parse_constant=self.fail)
    self.assertEqual('failed', written['status'])
    self.assertEqual('finalize', written['error']['phase'])
    self.assertEqual('InvalidResult', written['error']['type'])
    for pointer in (
        '/clips/3/extra/peak_rss_mb',
        '/clips/3/extra/a~1b~0c',
        '/software/runner/config/budget/0',
        '/init/load_ms',
    ):
      self.assertIn(pointer, written['error']['message'])
    self.assertIn('NaN or Infinity', written['error']['message'])
    self.assertEqual(
        {'peak_rss_mb': None, 'a/b~c': None, 'ok': 1.5},
        written['clips'][3]['extra'],
    )
    self.assertEqual([None], written['software']['runner']['config']['budget'])
    self.assertIsNone(written['init']['load_ms'])

  def test_non_finite_number_in_a_failed_run_keeps_its_error_and_status(self):
    result = testing.make_result()
    result['status'] = 'failed'
    result['error'] = result_lib.error_record('generate', RuntimeError('boom'))
    result['clips'][0]['extra'] = {'x': float('nan')}
    with self.assertLogs(level='ERROR') as logs:
      self.assertEqual(5, run.write_result(self.tmp, result, 5))
    self.assertIn('/clips/0/extra/x', '\n'.join(logs.output))
    written = self._read()
    self.assertEqual('boom', written['error']['message'])
    self.assertEqual({'x': None}, written['clips'][0]['extra'])

  def test_exit_status_for_phase(self):
    self.assertEqual(
        [3, 4, 5, 1],
        [
            run.exit_status_for_phase(phase)
            for phase in ('preflight', 'init', 'generate', 'finalize')
        ],
    )


class EmitResultLineTest(RunTestCase):

  def test_to_sys_stdout(self):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      run.emit_result_line(None, '/runs/a b', 'ok', 0)
    self.assertEqual(
        'RESULT /runs/a b/result.json status=ok exit=0\n', stdout.getvalue()
    )

  def test_to_a_descriptor_which_is_closed(self):
    read_end, write_end = os.pipe()
    run.emit_result_line(write_end, '/runs/x', 'failed', 5)
    with os.fdopen(read_end) as pipe:
      # Reading to the end only returns because the write end was closed.
      self.assertEqual(
          'RESULT /runs/x/result.json status=failed exit=5\n', pipe.read()
      )
    with self.assertRaises(OSError):
      os.close(write_end)


if __name__ == '__main__':
  unittest.main()
