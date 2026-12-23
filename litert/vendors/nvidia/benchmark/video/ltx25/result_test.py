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

import copy
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from typing import Any
import unittest

from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import testing


def _complete_result(
    num_warmup: int = 2, num_timed: int = 5, steps: int = 8
) -> dict[str, Any]:
  return testing.make_result(
      num_warmup=num_warmup, num_timed=num_timed, steps=steps
  )


class ResultTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def write(self, relative_path: str, content: str = 'x') -> str:
    path = os.path.join(self.tmp, relative_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
      f.write(content)
    return path

  def tree(self, directory: str) -> dict[str, str]:
    found = {}
    for root, _, names in os.walk(directory):
      for name in names:
        path = os.path.join(root, name)
        with open(path, encoding='utf-8') as f:
          found[os.path.relpath(path, directory)] = f.read()
    return found


class ValidateTest(ResultTestCase):

  def assert_finding(self, result: dict[str, Any], pattern: str):
    findings = result_mod.validate(result)
    self.assertTrue(
        any(re.search(pattern, finding) for finding in findings),
        f'no finding matches {pattern!r} in {findings}',
    )

  def test_complete_result_validates(self):
    res = _complete_result()
    self.assertEqual([], result_mod.validate(res))
    self.assertTrue(res['summary']['formal'])
    self.assertEqual([], result_mod.validate(json.loads(json.dumps(res))))

  def test_empty_result_has_every_key(self):
    empty = result_mod.empty_result()
    complete = _complete_result()
    self.assertEqual(set(complete), set(empty))
    for section in (
        'run',
        'config',
        'inputs',
        'software',
        'gpu',
        'init',
        'summary',
        'vram',
    ):
      self.assertEqual(set(complete[section]), set(empty[section]), section)
    for sub in ('precision', 'accelerator'):
      self.assertEqual(
          set(complete['config'][sub]), set(empty['config'][sub])
      )
    self.assertEqual('failed', empty['status'])
    self.assertEqual(
        [], [f for f in result_mod.validate(empty) if 'missing key' in f]
    )

  def test_vram_clock_must_be_a_known_clock(self):
    for clock in ('nvidia-smi', 'receive', None):
      with self.subTest(clock=clock):
        res = _complete_result()
        res['vram']['clock'] = clock
        self.assertEqual([], result_mod.validate(res))
    for clock in ('wall', '', 3, ['receive']):
      with self.subTest(clock=clock):
        res = _complete_result()
        res['vram']['clock'] = clock
        findings = result_mod.validate(res)
        self.assertEqual(1, len(findings), findings)
        self.assertIn('vram.clock', findings[0])

  def test_filled_in_empty_result_validates(self):
    res = result_mod.empty_result()
    complete = _complete_result()
    for section in complete:
      if isinstance(res[section], dict):
        res[section].update(complete[section])
      else:
        res[section] = complete[section]
    self.assertEqual([], result_mod.validate(res))

  def test_missing_key(self):
    for section, key in (
        (None, 'vram'),
        ('run', 'finished_utc'),
        ('config', 'pipeline'),
        ('config', 'noise_contract'),
        ('inputs', 'content_id'),
        ('software', 'loaded_libs'),
        ('software', 'upstream'),
        ('software', 'bench_files'),
        ('gpu', 'driver_version'),
        ('init', 'compile_ms'),
        ('summary', 'n_timed'),
        ('summary', 'exec_ms'),
        ('vram', 'peak_minus_idle_mib'),
        ('vram', 'idle_utilization_pct_max'),
        ('vram', 'tracked_pids'),
        ('vram', 'process_peak_mib'),
        ('vram', 'others_max_mib'),
        ('vram', 'process_samples_csv'),
        ('vram', 'torch_stage_peaks_mib'),
    ):
      with self.subTest(section=section, key=key):
        res = _complete_result()
        del (res[section] if section else res)[key]
        name = f'{section}.{key}' if section else f'result.{key}'
        self.assert_finding(res, f'missing key {re.escape(name)}$')

  def test_missing_compute_apps_in_a_gpu_snapshot(self):
    for name in ('start', 'end'):
      with self.subTest(name=name):
        res = _complete_result()
        del res['gpu'][name]['compute_apps']
        self.assert_finding(res, f'missing key gpu.{name}.compute_apps')
    res = _complete_result()
    res['gpu']['start'] = None
    res['gpu']['end'] = None
    self.assertEqual([], result_mod.validate(res))

  def test_missing_clip_key(self):
    res = _complete_result()
    del res['clips'][3]['video_sha256']
    self.assert_finding(res, r'missing key clips\[3\]\.video_sha256')

  def test_missing_precision_and_accelerator_key(self):
    res = _complete_result()
    del res['config']['precision']['video_vae']
    self.assert_finding(res, r'missing key config\.precision\.video_vae')
    res = _complete_result()
    del res['config']['accelerator']['transformer']
    self.assert_finding(res, r'missing key config\.accelerator\.transformer')

  def test_config_settings_and_deviations_types(self):
    res = _complete_result()
    res['config']['settings'] = 'not-a-dict'
    self.assert_finding(res, r'config\.settings is not an object')
    res = _complete_result()
    res['config']['deviations'] = [123]
    self.assert_finding(res, r'config\.deviations is not a list of strings')

  def test_nan(self):
    res = _complete_result()
    res['init']['load_ms'] = float('nan')
    self.assert_finding(res, 'NaN or Infinity')
    res = _complete_result()
    res['vram']['achieved_hz'] = float('inf')
    self.assert_finding(res, 'NaN or Infinity')

  def test_init_durations_checked(self):
    for key, bad_val in (
        ('total_ms', -5.0),
        ('load_ms', 'fast'),
        ('import_ms', True),
        ('compile_ms', -0.1),
        ('other_ms', -1.0),
    ):
      with self.subTest(key=key, bad_val=bad_val):
        res = _complete_result()
        res['init'][key] = bad_val
        self.assert_finding(res, rf'init\.{key} is not a finite number >= 0')
    res = _complete_result()
    res['init']['other_ms'] = float('inf')
    self.assert_finding(res, 'NaN or Infinity')

  def test_wrong_clip_count(self):
    res = _complete_result()
    res['clips'].pop()
    self.assert_finding(res, r'6 clips, expected .* 7')

  def test_ok_status_requires_at_least_one_timed_clip(self):
    res = _complete_result(num_warmup=2, num_timed=0)
    self.assert_finding(res, 'num_timed < 1')

  def test_wrong_step_count(self):
    res = _complete_result()
    clip = res['clips'][4]
    clip['denoise_step_ms'] = clip['denoise_step_ms'][:7]
    self.assert_finding(
        res,
        r'clips\[4\]\.denoise_step_ms has 7 entries, expected steps = 8',
    )

  def test_exec_ms_must_equal_sum_of_stages(self):
    res = _complete_result()
    res['clips'][2]['exec_ms'] += 0.5
    self.assert_finding(res, r'clips\[2\]\.exec_ms .* stages sum to')

    res = _complete_result()
    res['clips'][2]['exec_ms'] += 0.005
    res['summary'] = result_mod.expected_summary(res)
    self.assertEqual([], result_mod.validate(res))

  def test_total_that_does_not_match_its_parts(self):
    res = _complete_result()
    res['clips'][2]['total_ms'] += 0.5
    self.assert_finding(res, r'clips\[2\]\.total_ms .* sums to')

    res = _complete_result()
    res['clips'][2]['total_ms'] += 0.005
    res['summary'] = result_mod.expected_summary(res)
    self.assertEqual([], result_mod.validate(res))

    res = _complete_result()
    res['clips'][2]['load_ms'] = None
    self.assert_finding(res, r'clips\[2\]\.load_ms must not be null')

  def test_litert_total_may_exceed_its_parts_but_not_fall_short(self):
    lr = testing.make_result(
        backend='litert',
        mode='npu',
        cache_state='warm',
        load_ms=400.0,
        unload_ms=200.0,
    )
    lr['clips'][2]['total_ms'] += 40.0
    lr['summary'] = result_mod.expected_summary(lr)
    self.assertEqual([], result_mod.validate(lr))

    lr['clips'][2]['total_ms'] -= 41.0
    lr['summary'] = result_mod.expected_summary(lr)
    self.assert_finding(lr, r'clips\[2\]\.total_ms .* stages sum to')

    # Nullable load/unload allowed; total_ms must still be >= exec_ms.
    lr_null = testing.make_result(
        backend='litert',
        mode='npu',
        cache_state='warm',
        load_ms=None,
        unload_ms=None,
    )
    lr_null['clips'][2]['total_ms'] += 150.0
    lr_null['summary'] = result_mod.expected_summary(lr_null)
    self.assertEqual([], result_mod.validate(lr_null))

    lr_null['clips'][2]['total_ms'] = 1.0
    lr_null['summary'] = result_mod.expected_summary(lr_null)
    self.assert_finding(lr_null, r'clips\[2\]\.total_ms .* stages sum to')

  def test_negative_and_bool_timing(self):
    res = _complete_result()
    res['clips'][3]['video_vae_decode_ms'] = -1.0
    self.assert_finding(
        res, r'clips\[3\]\.video_vae_decode_ms is not a finite number >= 0'
    )
    res = _complete_result()
    res['clips'][3]['postprocess_ms'] = True
    self.assert_finding(
        res, r'clips\[3\]\.postprocess_ms is not a finite number >= 0'
    )

  def test_clip_identity_and_sha256_rules(self):
    res = _complete_result()
    res['clips'][1]['noise_slice'] = 99
    self.assert_finding(res, r'clips\[1\]\.noise_slice')

    res = _complete_result()
    res['clips'][1]['seed'] = 99
    self.assert_finding(res, r'clips\[1\]\.seed')

    res = _complete_result()
    res['clips'][0]['kind'] = 'timed'
    self.assert_finding(res, r'clips\[0\]\.kind')

    res = _complete_result()
    res['clips'][2]['video_sha256'] = None
    self.assert_finding(res, r'clips\[2\]\.video_sha256')

    res = _complete_result()
    res['clips'][2]['audio_sha256'] = ''
    self.assert_finding(res, r'clips\[2\]\.audio_sha256')

  def test_quiet_audio_field_validation(self):
    for good in (False, True, None):
      with self.subTest(good=good):
        res = _complete_result()
        res['clips'][2]['quiet_audio'] = good
        self.assertEqual([], result_mod.validate(res))
    for bad in ('yes', 1, 0, []):
      with self.subTest(bad=bad):
        res = _complete_result()
        res['clips'][2]['quiet_audio'] = bad
        self.assert_finding(res, r'clips\[2\]\.quiet_audio is not a bool')
    res = _complete_result()
    del res['clips'][2]['quiet_audio']
    self.assert_finding(res, r'missing key clips\[2\]\.quiet_audio')

  def test_summary_that_differs_from_the_recomputation(self):
    res = _complete_result()
    res['summary']['e2e_ms']['median'] += 1.0
    self.assert_finding(res, 'summary differs')
    res = _complete_result()
    res['summary']['formal'] = False
    self.assert_finding(res, 'summary differs')

  def test_summary_must_carry_vram_and_clip_violations(self):
    res = _complete_result()
    res['vram']['rate_ok'] = False
    self.assert_finding(res, 'summary differs')
    res['summary'] = result_mod.expected_summary(res)
    self.assertEqual(['VRAM_RATE_LT_5HZ'], res['summary']['violations'])
    self.assertFalse(res['summary']['formal'])
    self.assertEqual([], result_mod.validate(res))

    res = _complete_result()
    res['vram']['method'] = 'unavailable'
    res['vram']['rate_ok'] = False
    res['clips'][3]['degenerate'] = True
    res['summary'] = result_mod.expected_summary(res)
    self.assertEqual(
        ['VRAM_UNAVAILABLE', 'DEGENERATE_OUTPUT'], res['summary']['violations']
    )
    self.assertEqual([], result_mod.validate(res))

  def test_ok_with_an_error(self):
    res = _complete_result()
    res['error'] = result_mod.error_record('generate', RuntimeError('boom'))
    self.assert_finding(res, 'status is "ok" but error is not null')

  def test_failed_without_an_error(self):
    res = _complete_result()
    res['status'] = 'failed'
    self.assert_finding(res, 'status is "failed" but error is null')

  def test_failed_run_may_have_fewer_clips(self):
    res = _complete_result()
    res['status'] = 'failed'
    res['error'] = result_mod.error_record(
        'generate', RuntimeError('out of memory')
    )
    res['clips'] = res['clips'][:3]
    res['summary'] = result_mod.expected_summary(res)
    self.assertEqual([], result_mod.validate(res))
    self.assertEqual('RuntimeError', res['error']['type'])
    self.assertEqual('out of memory', res['error']['message'])
    self.assertEqual(1, res['summary']['n_timed'])

  def test_unknown_schema_status_and_phase(self):
    res = _complete_result()
    res['schema'] = 't2v-bench-result/2'
    self.assert_finding(res, 'schema is')
    res = _complete_result()
    res['status'] = 'done'
    self.assert_finding(res, 'status is')
    res = _complete_result()
    res['status'] = 'failed'
    res['error'] = result_mod.error_record('cleanup', ValueError('x'))
    self.assert_finding(res, "error.phase is 'cleanup'")
    res = _complete_result()
    res['config']['backend'] = 'onnx'
    self.assert_finding(res, "config.backend is 'onnx'")
    res = _complete_result()
    res['config']['pipeline'] = 'three_stage'
    self.assert_finding(res, "config.pipeline is 'three_stage'")

  def test_zero_steps_or_batch_is_a_finding_not_a_crash(self):
    res = _complete_result()
    res['config']['steps'] = 0
    for clip in res['clips']:
      clip['denoise_step_ms'] = []
    self.assertEqual(
        ['config.steps is 0, expected an integer >= 1'],
        result_mod.validate(res),
    )
    res = _complete_result()
    res['config']['batch'] = 0
    self.assertEqual(
        ['config.batch is 0, expected an integer >= 1'],
        result_mod.validate(res),
    )
    for key, value in (
        ('steps', -1),
        ('steps', 8.0),
        ('num_timed', True),
        ('num_warmup', -2),
        ('batch', '1'),
    ):
      with self.subTest(key=key, value=value):
        res = _complete_result()
        res['config'][key] = value
        self.assert_finding(
            res, rf'config\.{key} is .*, expected an integer'
        )

  def test_malformed_sections_are_findings_not_crashes(self):
    for change in (
        lambda r: r.update(clips=[1, 2, 3]),
        lambda r: r.update(clips=[None] * 7),
        lambda r: r['clips'][0].update(denoise_step_ms='fast'),
        lambda r: r['clips'][0].update(denoise_step_ms=[None] * 8),
        lambda r: r['clips'][0].update(total_ms=None),
        lambda r: r.update(config=None),
        lambda r: r.update(summary=[]),
        lambda r: r.update(vram='none'),
        lambda r: r.update(gpu={}),
        lambda r: r['config'].update(precision=None),
        lambda r: r['gpu'].update(start=5),
        lambda r: r.update(error='boom'),
    ):
      res = _complete_result()
      change(res)
      findings = result_mod.validate(res)
      self.assertNotEqual([], findings)
      self.assertTrue(all(isinstance(finding, str) for finding in findings))

  def test_load_result_lists_the_findings(self):
    res = _complete_result()
    path = self.write('good/result.json', json.dumps(res))
    self.assertEqual(res, result_mod.load_result(path))
    res['clips'].pop()
    path = self.write('bad/result.json', json.dumps(res))
    with self.assertRaisesRegex(ValueError, r'invalid result: 6 clips'):
      result_mod.load_result(path)
    path = self.write('broken/result.json', '{"schema": ')
    with self.assertRaisesRegex(ValueError, 'not valid JSON'):
      result_mod.load_result(path)


class WriteJsonAtomicTest(ResultTestCase):

  def test_writes_strict_json(self):
    path = os.path.join(self.tmp, 'result.json')
    result_mod.write_json_atomic(path, {'a': 1, 'b': [1.5, None]})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'a': 1, 'b': [1.5, None]}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))

  def test_previous_file_survives_a_failed_serialisation(self):
    path = os.path.join(self.tmp, 'result.json')
    result_mod.write_json_atomic(path, {'generation': 1})
    with self.assertRaises(TypeError):
      result_mod.write_json_atomic(path, {'generation': 2, 'bad': object()})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'generation': 1}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))

  def test_refuses_nan(self):
    path = os.path.join(self.tmp, 'result.json')
    result_mod.write_json_atomic(path, {'generation': 1})
    for value in (float('nan'), float('inf'), float('-inf')):
      with self.subTest(value=value):
        with self.assertRaises(ValueError):
          result_mod.write_json_atomic(path, {'generation': 2, 'x': value})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'generation': 1}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))


class CaptureConsoleTest(ResultTestCase):

  def test_descriptors_1_and_2_go_to_console_log(self):
    out_dir = os.path.join(self.tmp, 'run')
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, 'console.log'), 'w', encoding='utf-8') as f:
      f.write('earlier attempt\n')
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
      status = 1
      try:
        os.close(read_end)
        os.dup2(write_end, 1)
        original_stdout = result_mod.capture_console(out_dir)
        print('python print to stdout')
        print('python print to stderr', file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        os.write(1, b'raw write to fd 1\n')
        os.write(2, b'raw write to fd 2\n')
        os.write(original_stdout, b'RESULT line on the real stdout\n')
        status = 0
      finally:
        os._exit(status)
    os.close(write_end)
    with os.fdopen(read_end, 'rb') as pipe:
      real_stdout = pipe.read()
    _, wait_status = os.waitpid(pid, 0)
    self.assertEqual(0, os.waitstatus_to_exitcode(wait_status))
    self.assertEqual(b'RESULT line on the real stdout\n', real_stdout)
    with open(os.path.join(out_dir, 'console.log'), encoding='utf-8') as f:
      console = f.read()
    self.assertTrue(console.startswith('earlier attempt\n'))
    for line in (
        'python print to stdout',
        'python print to stderr',
        'raw write to fd 1',
        'raw write to fd 2',
    ):
      self.assertIn(line + '\n', console)
    self.assertNotIn('RESULT', console)


class PrepareRunDirTest(ResultTestCase):

  def _finish_run(
      self,
      out_dir: str,
      status: str,
      config_id: str = 'cfg-a',
      fingerprint: str = 'fp-a',
  ):
    res = {
        'status': status,
        'run': {'config_id': config_id, 'input_fingerprint': fingerprint},
    }
    for name, content in (
        ('result.json', json.dumps(res)),
        ('run.log', f'log of {status}'),
        ('outputs/clip_000/audio.wav', 'wav0'),
    ):
      path = os.path.join(out_dir, name)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

  def test_fresh_directory_is_created(self):
    out_dir = os.path.join(self.tmp, 'runs', 'a')
    self.assertEqual(
        'fresh', result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    )
    self.assertEqual([result_mod.RUN_MARKER], os.listdir(out_dir))
    self.assertEqual(1, result_mod.attempt_number(out_dir))

  def test_finished_run_of_the_same_inputs_is_already_complete(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    before = self.tree(out_dir)
    self.assertEqual(
        'already_complete',
        result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False),
    )
    self.assertEqual(before, self.tree(out_dir))

  def test_finished_run_of_other_inputs_raises(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    before = self.tree(out_dir)
    for config_id, fingerprint in (('cfg-b', 'fp-a'), ('cfg-a', 'fp-b')):
      with self.subTest(config_id=config_id, fingerprint=fingerprint):
        with self.assertRaisesRegex(ValueError, 'another configuration'):
          result_mod.prepare_run_dir(out_dir, config_id, fingerprint, False)
        self.assertEqual(before, self.tree(out_dir))

  def test_failed_attempts_are_archived_in_order_and_nothing_disappears(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'failed')
    self.assertEqual(
        'fresh', result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    )
    self.assertEqual(
        [result_mod.RUN_MARKER, 'attempts'], sorted(os.listdir(out_dir))
    )
    first = self.tree(os.path.join(out_dir, 'attempts', 'attempt_001'))
    self.assertEqual(
        {
            'result.json',
            'run.log',
            os.path.join('outputs', 'clip_000', 'audio.wav'),
        },
        set(first),
    )
    self.assertEqual('log of failed', first['run.log'])
    self.assertEqual(
        'wav0', first[os.path.join('outputs', 'clip_000', 'audio.wav')]
    )
    self.assertEqual(2, result_mod.attempt_number(out_dir))

    with open(os.path.join(out_dir, 'run.log'), 'w', encoding='utf-8') as f:
      f.write('interrupted')
    self.assertEqual(
        'fresh', result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    )
    self.assertEqual(
        ['attempt_001', 'attempt_002'],
        sorted(os.listdir(os.path.join(out_dir, 'attempts'))),
    )
    second = self.tree(os.path.join(out_dir, 'attempts', 'attempt_002'))
    self.assertEqual({'run.log': 'interrupted'}, second)
    self.assertEqual(
        first, self.tree(os.path.join(out_dir, 'attempts', 'attempt_001'))
    )
    self.assertEqual(3, result_mod.attempt_number(out_dir))

  def test_force_archives_a_finished_run(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    for config_id in ('cfg-a', 'cfg-b'):
      with self.subTest(config_id=config_id):
        self.assertEqual(
            'fresh',
            result_mod.prepare_run_dir(out_dir, config_id, 'fp-a', True),
        )
        self._finish_run(out_dir, 'ok', config_id=config_id)
    archived = self.tree(os.path.join(out_dir, 'attempts'))
    self.assertEqual(
        'log of ok', archived[os.path.join('attempt_001', 'run.log')]
    )
    self.assertIn(os.path.join('attempt_002', 'result.json'), archived)

  def test_refuses_a_directory_it_did_not_create(self):
    out_dir = os.path.join(self.tmp, 'documents')
    self.write('documents/thesis.txt', 'important')
    with self.assertRaisesRegex(ValueError, 'not a run directory'):
      result_mod.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', True)
    self.assertEqual({'thesis.txt': 'important'}, self.tree(out_dir))
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      result_mod.prepare_run_dir(os.path.expanduser('~'), 'c', 'f', False)
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      result_mod.prepare_run_dir('/', 'c', 'f', False)


class ApplyCacheStateTest(ResultTestCase):

  def test_cold_creates_a_missing_directory_with_its_owner(self):
    cache_dir = os.path.join(self.tmp, 'cache', 'a')
    self.assertEqual(
        {'files_before': []},
        result_mod.apply_cache_state(cache_dir, 'cold', 'owner-a'),
    )
    self.assertEqual(
        {result_mod.CACHE_MARKER: 'owner-a\n'}, self.tree(cache_dir)
    )

  def test_cold_empties_a_marked_directory_and_writes_the_owner(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_mod.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.write('cache/runtime.cache', 'r' * 10)
    self.write('cache/nv/engines/e.bin', 'e' * 7)
    state = result_mod.apply_cache_state(cache_dir, 'cold', 'owner-b')
    self.assertEqual(
        [
            {'path': os.path.join('nv', 'engines', 'e.bin'), 'bytes': 7},
            {'path': 'runtime.cache', 'bytes': 10},
        ],
        state['files_before'],
    )
    self.assertEqual(
        {result_mod.CACHE_MARKER: 'owner-b\n'}, self.tree(cache_dir)
    )
    self.assertEqual([result_mod.CACHE_MARKER], os.listdir(cache_dir))

  def test_unmarked_directory_with_content_is_refused(self):
    cache_dir = os.path.join(self.tmp, 'photos')
    self.write('photos/holiday.jpg', 'jpg')
    for state in ('cold', 'warm'):
      with self.subTest(state=state):
        with self.assertRaisesRegex(
            ValueError, f'no {result_mod.CACHE_MARKER} marker'
        ):
          result_mod.apply_cache_state(cache_dir, state, 'owner-a')
        self.assertEqual({'holiday.jpg': 'jpg'}, self.tree(cache_dir))

  def test_warm_needs_existing_caches(self):
    missing_dir = os.path.join(self.tmp, 'missing')
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      result_mod.apply_cache_state(missing_dir, 'warm', 'owner-a')
    self.assertFalse(os.path.exists(missing_dir))
    empty_dir = os.path.join(self.tmp, 'empty')
    os.makedirs(empty_dir)
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      result_mod.apply_cache_state(empty_dir, 'warm', 'owner-a')
    result_mod.apply_cache_state(empty_dir, 'cold', 'owner-a')
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      result_mod.apply_cache_state(empty_dir, 'warm', 'owner-a')

  def test_warm_keeps_the_files_and_lists_them(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_mod.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.write('cache/runtime.cache', 'r' * 10)
    before = self.tree(cache_dir)
    state = result_mod.apply_cache_state(cache_dir, 'warm', 'owner-a')
    self.assertEqual(
        [{'path': 'runtime.cache', 'bytes': 10}], state['files_before']
    )
    self.assertEqual(before, self.tree(cache_dir))

  def test_warm_with_another_owner_names_both(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_mod.apply_cache_state(cache_dir, 'cold', 'litert-npu-lab')
    self.write('cache/runtime.cache', 'r')
    before = self.tree(cache_dir)
    with self.assertRaisesRegex(
        ValueError,
        "belongs to 'litert-npu-lab', but this run is 'litert-npu-other'",
    ):
      result_mod.apply_cache_state(cache_dir, 'warm', 'litert-npu-other')
    self.assertEqual(before, self.tree(cache_dir))

  def test_symlinks_are_removed_and_their_targets_survive(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_mod.apply_cache_state(cache_dir, 'cold', 'owner-a')
    outside_file = self.write('outside/keep.txt', 'keep me')
    outside_dir = os.path.join(self.tmp, 'outside')
    os.symlink(outside_file, os.path.join(cache_dir, 'file_link'))
    os.symlink(outside_dir, os.path.join(cache_dir, 'dir_link'))
    os.makedirs(os.path.join(cache_dir, 'sub'))
    os.symlink(outside_dir, os.path.join(cache_dir, 'sub', 'nested_link'))
    state = result_mod.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.assertEqual(
        ['dir_link', 'file_link', os.path.join('sub', 'nested_link')],
        [entry['path'] for entry in state['files_before']],
    )
    self.assertEqual([result_mod.CACHE_MARKER], os.listdir(cache_dir))
    self.assertEqual({'keep.txt': 'keep me'}, self.tree(outside_dir))

  def test_none_does_nothing(self):
    cache_dir = os.path.join(self.tmp, 'never')
    self.assertEqual(
        {'files_before': []},
        result_mod.apply_cache_state(cache_dir, 'none', 'owner-a'),
    )
    self.assertFalse(os.path.exists(cache_dir))

  def test_unsafe_directories_and_unknown_states_are_refused(self):
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      result_mod.apply_cache_state(os.path.expanduser('~'), 'cold', 'o')
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      result_mod.apply_cache_state('/', 'cold', 'o')
    with self.assertRaisesRegex(ValueError, 'unknown cache state'):
      result_mod.apply_cache_state(os.path.join(self.tmp, 'c'), 'hot', 'o')

  def test_cache_owner_drops_the_cache_state(self):
    self.assertEqual(
        'litert-npu-ltx-2.5-distilled-f25_512x768-lab',
        result_mod.cache_owner(
            'litert-npu-ltx-2.5-distilled-f25_512x768-lab-warm'
        ),
    )


class HelpersTest(ResultTestCase):

  def test_collect_packages_returns_none_for_missing_distribution(self):
    versions = result_mod.collect_packages(
        ['surely-not-an-installed-distribution-ltx25', 'another-missing-one']
    )
    self.assertEqual(
        {
            'surely-not-an-installed-distribution-ltx25': None,
            'another-missing-one': None,
        },
        versions,
    )

  def test_list_files_is_sorted_and_relative(self):
    self.write('d/b.bin', 'bb')
    self.write('d/a/z.bin', 'zzz')
    self.write('d/a.bin', '')
    self.assertEqual(
        [
            {'path': 'a.bin', 'bytes': 0},
            {'path': os.path.join('a', 'z.bin'), 'bytes': 3},
            {'path': 'b.bin', 'bytes': 2},
        ],
        result_mod.list_files(os.path.join(self.tmp, 'd')),
    )
    self.assertEqual([], result_mod.list_files(os.path.join(self.tmp, 'no')))

  def test_input_fingerprint_depends_on_content_not_key_order(self):
    config = {'mode': 'eager_fp8', 'height': 512}
    inputs = {'content_id': 'aa'}
    fp = result_mod.input_fingerprint(config, inputs)
    self.assertRegex(fp, r'^[0-9a-f]{64}$')
    self.assertEqual(
        fp,
        result_mod.input_fingerprint(
            {'height': 512, 'mode': 'eager_fp8'}, inputs
        ),
    )
    self.assertNotEqual(
        fp, result_mod.input_fingerprint(config, {'content_id': 'ab'})
    )
    self.assertNotEqual(
        fp, result_mod.input_fingerprint({**config, 'height': 384}, inputs)
    )

  def test_setup_logging_writes_utc_lines_to_the_file(self):
    first_log = os.path.join(self.tmp, 'first.log')
    second_log = os.path.join(self.tmp, 'second.log')
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    try:
      result_mod.setup_logging(first_log)
      logging.info('to the %s file', 'first')
      result_mod.setup_logging(second_log)
      logging.info('to the second file')
    finally:
      for handler in list(root.handlers):
        if handler not in handlers_before:
          root.removeHandler(handler)
          handler.close()
      root.setLevel(level_before)
    with open(first_log, encoding='utf-8') as f:
      first = f.read()
    with open(second_log, encoding='utf-8') as f:
      second = f.read()
    self.assertRegex(
        first, r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ INFO to the first file\n$'
    )
    self.assertIn('to the second file', second)
    self.assertNotIn('second', first)

  def test_setup_logging_captures_library_loggers(self):
    log_path = os.path.join(self.tmp, 'run.log')
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    try:
      result_mod.setup_logging(log_path)
      logging.getLogger('ltx_pipelines.distilled').info('stage 1')
      logging.getLogger('ltx_core.loader').warning('slow disk')
      logging.getLogger('ltx_core.loader').debug('too detailed')
    finally:
      for handler in list(root.handlers):
        if handler not in handlers_before:
          root.removeHandler(handler)
          handler.close()
      root.setLevel(level_before)
    with open(log_path, encoding='utf-8') as f:
      lines = f.read().splitlines()
    self.assertEqual(2, len(lines))
    self.assertTrue(lines[0].endswith(' INFO stage 1'))
    self.assertTrue(lines[1].endswith(' WARNING slow disk'))

  def test_utc_now_and_run_id(self):
    self.assertRegex(result_mod.utc_now(), r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')
    self.assertNotEqual(result_mod.new_run_id(), result_mod.new_run_id())

  def test_software_info_has_the_schema_keys(self):
    info = result_mod.software_info(['surely-not-installed-ltx25'])
    self.assertEqual(
        {
            'python',
            'platform',
            'packages',
            'env',
            'bench_files',
            'runner',
            'loaded_libs',
            'upstream',
        },
        set(info),
    )
    self.assertEqual({'surely-not-installed-ltx25': None}, info['packages'])

  def test_software_info_records_the_benchmark_files(self):
    directory = os.path.dirname(os.path.abspath(result_mod.__file__))
    expected = {}
    for name in os.listdir(directory):
      if name.endswith('.py') or name == 'prompts.txt':
        with open(os.path.join(directory, name), 'rb') as f:
          expected[name] = hashlib.sha256(f.read()).hexdigest()
    self.assertIn('result.py', expected)
    self.assertIn('protocol.py', expected)
    self.assertIn('prompts.txt', expected)
    self.assertEqual(expected, result_mod.software_info([])['bench_files'])

  def test_bench_files_of_a_directory(self):
    directory = os.path.join(self.tmp, 'bench copy')
    os.makedirs(os.path.join(directory, 'testdata'))
    contents = {
        'b_script.py': b'print(2)\n',
        'a_module.py': b'',
        'prompts.txt': b'a prompt\n',
        'README.md': b'not recorded\n',
        os.path.join('testdata', 'fake.py'): b'not recorded\n',
    }
    for name, content in contents.items():
      with open(os.path.join(directory, name), 'wb') as f:
        f.write(content)
    os.symlink(
        os.path.join(directory, 'gone.py'), os.path.join(directory, 'link.py')
    )
    files = result_mod.bench_files(directory)
    self.assertEqual(
        ['a_module.py', 'b_script.py', 'link.py', 'prompts.txt'], list(files)
    )
    for name in ('a_module.py', 'b_script.py', 'prompts.txt'):
      self.assertEqual(hashlib.sha256(contents[name]).hexdigest(), files[name])
    self.assertIsNone(files['link.py'])
    os.remove(os.path.join(directory, 'prompts.txt'))
    self.assertNotIn('prompts.txt', result_mod.bench_files(directory))

  def test_bench_files_must_map_names_to_digests(self):
    for files in (['bench.py'], 'abc', {'bench.py': 3}, None):
      with self.subTest(files=files):
        res = _complete_result()
        res['software']['bench_files'] = files
        findings = result_mod.validate(res)
        self.assertEqual(1, len(findings), findings)
        self.assertIn('software.bench_files', findings[0])

  def test_complete_result_is_not_mutated_by_validate(self):
    res = _complete_result()
    snap = copy.deepcopy(res)
    result_mod.validate(res)
    self.assertEqual(snap, res)

  def test_expected_summary_uses_pipeline_formal_steps(self):
    one_ok = testing.make_result(pipeline='one_stage', steps=8)
    self.assertTrue(one_ok['summary']['formal'])
    self.assertEqual([], one_ok['summary']['violations'])

    one_bad = testing.make_result(pipeline='one_stage', steps=4)
    self.assertFalse(one_bad['summary']['formal'])
    self.assertEqual(['STEPS_NOT_8'], one_bad['summary']['violations'])

    two_stage = testing.make_result(pipeline='two_stage', steps=11)
    self.assertFalse(two_stage['summary']['formal'])
    self.assertEqual(
        ['PIPELINE_NOT_ONE_STAGE'], two_stage['summary']['violations']
    )


if __name__ == '__main__':
  unittest.main()
