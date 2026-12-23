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

from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_testing
from litert.vendors.nvidia.benchmark.text2image import t2i_timing


def _image(index: int, num_warmup: int, steps: int) -> dict[str, Any]:
  step_ms = [100.0 + index + step for step in range(steps)]
  text_ms = 30.0 + index
  vae_ms = 20.0 + 0.5 * index
  return {
      'index': index,
      'kind': 'warmup' if index < num_warmup else 'timed',
      'seed': index,
      'prompt_index': index % 8,
      'prompt_sha256': 'ab' * 32,
      'latent_slice': index,
      'text_encode_ms': text_ms,
      'denoise_step_ms': step_ms,
      'vae_decode_ms': vae_ms,
      'total_ms': text_ms + sum(step_ms) + vae_ms,
      'postprocess_ms': 1.5,
      'png_ms': 12.0,
      'png': f'images/img_{index:03d}.png',
      'png_sha256': 'cd' * 32,
      'pixel_stats': {
          'mean': 120.0,
          'std': 60.0,
          'min': 0,
          'max': 255,
          'finite': True,
      },
      'degenerate': False,
  }


def _complete_result(
    num_warmup: int = 2, num_timed: int = 10, steps: int = 4
) -> dict[str, Any]:
  """A synthetic successful result built key by key from the schema text."""
  result: dict[str, Any] = {
      'schema': 't2i-bench-result/1',
      'status': 'ok',
      'error': None,
      'run': {
          'run_id': 'run-1',
          'config_id': 'torch-eager-flux2-klein-4b-256x256-t256-test-none',
          'input_fingerprint': 'ef' * 32,
          'script': 'bench_torch.py',
          'argv': ['--mode', 'eager'],
          'started_utc': '2026-01-02T03:04:05Z',
          'finished_utc': '2026-01-02T03:05:05Z',
          'hostname': 'testhost',
          'attempt': 1,
      },
      'config': {
          'backend': 'torch',
          'mode': 'eager',
          'variant': None,
          'model': 'flux2-klein-4b',
          'height': 256,
          'width': 256,
          'batch': 1,
          'steps': steps,
          'guidance_scale': 1.0,
          'max_sequence_length': 256,
          'num_warmup': num_warmup,
          'num_timed': num_timed,
          'cache_state': 'none',
          'env_name': 'test',
          'precision': {
              'text_encoder': 'bf16',
              'transformer': 'bf16',
              'vae': 'bf16',
          },
          'accelerator': {
              'text_encoder': 'pytorch-eager',
              'transformer': 'pytorch-eager',
              'vae': 'pytorch-eager',
          },
          'settings': {
              'engine_cache': None,
              'runtime_cache': None,
              'weight_streaming_budget': None,
              'cuda_graphs': None,
              'immutable_weights': None,
              'inference_mode': True,
              'dtype': 'bf16',
          },
      },
      'inputs': {
          'prompts': {
              'path': '/p/prompts.txt',
              'sha256': '11' * 32,
              'count': 8,
          },
          'latents': {
              'path': '/l/init_latents_h256_w256_k16.npy',
              'sha256': '22' * 32,
              'shape': [16, 128, 16, 16],
              'k': 16,
          },
          'model': {'model_dir': '/m'},
          'external_code': None,
      },
      'software': {
          'python': '3.12.0',
          'platform': 'Linux',
          'packages': {'torch': '2.0', 'absent': None},
          'env': None,
          'runner': None,
          'loaded_libs': [],
          'bench_files': {'bench_torch.py': 'ab' * 32, 'prompts.txt': None},
      },
      'gpu': {
          'index': 0,
          'name': 'Fake GPU',
          'driver_version': '1.0',
          'memory_total_mib': 24564,
          'start': {'memory_used_mib': 500, 'compute_apps': []},
          'end': {
              'memory_used_mib': 600,
              'compute_apps': [
                  {'pid': 77, 'process_name': 'other', 'used_memory_mib': 386}
              ],
          },
      },
      'init': {
          'total_ms': 5000.0,
          'import_ms': 1000.0,
          'load_ms': 3900.0,
          'export_ms': None,
          'compile_ms': None,
          'jit_ms': None,
          'other_ms': 100.0,
          'trt_engine_modules': None,
      },
      'images': [
          _image(index, num_warmup, steps)
          for index in range(num_warmup + num_timed)
      ],
      'summary': None,
      'vram': {
          'method': 'nvidia-smi',
          'interval_ms': 100,
          'idle_mib': 500,
          'peak_mib': 16000,
          'peak_minus_idle_mib': 15500,
          'peak_init_minus_idle_mib': 15000,
          'peak_generate_minus_idle_mib': 15500,
          'idle_utilization_pct_max': 3,
          'n_samples': 600,
          'achieved_hz': 9.9,
          'max_gap_ms': 130.0,
          'max_recv_gap_ms': 135.0,
          'clock': 'nvidia-smi',
          'rate_ok': True,
          'bad_lines': 0,
          'samples_csv': 'vram_samples.csv',
          'tracked_pids': [4242],
          'process_peak_mib': 15200,
          'others_min_mib': 386,
          'others_max_mib': 386,
          'process_n_samples': 1200,
          'process_samples_csv': 'vram_process_samples.csv',
          'torch_max_memory_allocated_mib': 15190.0,
          'torch_max_memory_reserved_mib': 15400.0,
      },
      'cache': None,
      'warnings': [],
  }
  result['summary'] = t2i_timing.summarize(
      result['images'], steps=steps, batch=1, num_warmup=num_warmup
  )
  return result


class T2iResultTestCase(unittest.TestCase):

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
    """Maps every file below `directory` to its content."""
    found = {}
    for root, _, names in os.walk(directory):
      for name in names:
        path = os.path.join(root, name)
        with open(path, encoding='utf-8') as f:
          found[os.path.relpath(path, directory)] = f.read()
    return found


class ValidateTest(T2iResultTestCase):

  def assert_finding(self, result: dict[str, Any], pattern: str):
    findings = t2i_result.validate(result)
    self.assertTrue(
        any(re.search(pattern, finding) for finding in findings),
        f'no finding matches {pattern!r} in {findings}',
    )

  def test_complete_result_validates(self):
    result = _complete_result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertTrue(result['summary']['formal'])
    # It also survives a JSON round trip unchanged.
    self.assertEqual([], t2i_result.validate(json.loads(json.dumps(result))))

  def test_empty_result_has_every_key(self):
    empty = t2i_result.empty_result()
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
    for section in ('precision', 'accelerator', 'settings'):
      self.assertEqual(
          set(complete['config'][section]), set(empty['config'][section])
      )
    self.assertEqual('failed', empty['status'])
    self.assertEqual(
        [], [f for f in t2i_result.validate(empty) if 'missing key' in f]
    )

  def test_result_written_before_the_vram_clock_was_recorded_validates(self):
    # The first device runs have neither `clock` nor `max_recv_gap_ms`.
    result = _complete_result()
    del result['vram']['clock']
    del result['vram']['max_recv_gap_ms']
    self.assertEqual([], t2i_result.validate(result))

  def test_vram_clock_must_be_a_known_clock(self):
    for clock in ('nvidia-smi', 'receive', None):
      with self.subTest(clock=clock):
        result = _complete_result()
        result['vram']['clock'] = clock
        self.assertEqual([], t2i_result.validate(result))
    for clock in ('wall', '', 3, ['receive']):
      with self.subTest(clock=clock):
        result = _complete_result()
        result['vram']['clock'] = clock
        findings = t2i_result.validate(result)
        self.assertEqual(1, len(findings), findings)
        self.assertIn('vram.clock', findings[0])

  def test_filled_in_empty_result_validates(self):
    # What a driver does: start from the empty result and fill the sections.
    result = t2i_result.empty_result()
    complete = _complete_result()
    for section in complete:
      if isinstance(result[section], dict):
        result[section].update(complete[section])
      else:
        result[section] = complete[section]
    self.assertEqual([], t2i_result.validate(result))

  def test_missing_key(self):
    for section, key in (
        (None, 'vram'),
        ('run', 'finished_utc'),
        ('config', 'max_sequence_length'),
        ('inputs', 'external_code'),
        ('software', 'loaded_libs'),
        ('gpu', 'driver_version'),
        ('init', 'jit_ms'),
        ('init', 'trt_engine_modules'),
        ('summary', 'n_timed'),
        ('vram', 'peak_minus_idle_mib'),
        ('vram', 'idle_utilization_pct_max'),
        ('vram', 'tracked_pids'),
        ('vram', 'process_peak_mib'),
        ('vram', 'others_max_mib'),
        ('vram', 'process_samples_csv'),
    ):
      with self.subTest(section=section, key=key):
        result = _complete_result()
        del (result[section] if section else result)[key]
        name = f'{section}.{key}' if section else f'result.{key}'
        self.assert_finding(result, f'missing key {re.escape(name)}$')

  def test_missing_compute_apps_in_a_gpu_snapshot(self):
    for name in ('start', 'end'):
      with self.subTest(name=name):
        result = _complete_result()
        del result['gpu'][name]['compute_apps']
        self.assert_finding(result, f'missing key gpu.{name}.compute_apps')
    # A run that failed before the GPU was queried has no snapshots.
    result = _complete_result()
    result['gpu']['start'] = None
    result['gpu']['end'] = None
    self.assertEqual([], t2i_result.validate(result))

  def test_missing_image_key(self):
    result = _complete_result()
    del result['images'][3]['png_sha256']
    self.assert_finding(result, r'missing key images\[3\]\.png_sha256')

  def test_missing_precision_key(self):
    result = _complete_result()
    del result['config']['precision']['vae']
    self.assert_finding(result, r'missing key config\.precision\.vae')

  def test_missing_settings_key(self):
    result = _complete_result()
    del result['config']['settings']['cuda_graphs']
    self.assert_finding(result, r'missing key config\.settings\.cuda_graphs')

  def test_nan(self):
    result = _complete_result()
    result['init']['load_ms'] = float('nan')
    self.assert_finding(result, 'NaN or Infinity')
    result = _complete_result()
    result['vram']['achieved_hz'] = float('inf')
    self.assert_finding(result, 'NaN or Infinity')

  def test_wrong_image_count(self):
    result = _complete_result()
    result['images'].pop()
    self.assert_finding(result, r'11 images, expected .* 12')

  def test_wrong_step_count(self):
    result = _complete_result()
    image = result['images'][4]
    image['denoise_step_ms'] = image['denoise_step_ms'][:3]
    self.assert_finding(
        result,
        r'images\[4\]\.denoise_step_ms has 3 entries, expected steps = 4',
    )

  def test_total_that_does_not_match_its_parts(self):
    result = _complete_result()
    result['images'][2]['total_ms'] += 0.5
    self.assert_finding(result, r'images\[2\]\.total_ms .* phases sum to')
    # Rounding noise within the tolerance is accepted (the summary is
    # recomputed for the changed value).
    result = _complete_result()
    result['images'][2]['total_ms'] += 0.005
    result['summary'] = t2i_result.expected_summary(result)
    self.assertEqual([], t2i_result.validate(result))

  def test_litert_total_may_exceed_its_parts_but_not_fall_short(self):
    result = _complete_result()
    result['config']['backend'] = 'litert'
    result['images'][2]['total_ms'] += 40.0
    result['summary'] = t2i_result.expected_summary(result)
    self.assertEqual([], t2i_result.validate(result))
    result['images'][2]['total_ms'] -= 41.0
    result['summary'] = t2i_result.expected_summary(result)
    self.assert_finding(result, r'images\[2\]\.total_ms .* phases sum to')

  def test_negative_timing(self):
    result = _complete_result()
    result['images'][5]['vae_decode_ms'] = -1.0
    self.assert_finding(
        result, r'images\[5\]\.vae_decode_ms is not a finite number >= 0'
    )

  def test_summary_that_differs_from_the_recomputation(self):
    result = _complete_result()
    result['summary']['e2e_ms']['median'] += 1.0
    self.assert_finding(result, 'summary differs')
    result = _complete_result()
    result['summary']['formal'] = False
    self.assert_finding(result, 'summary differs')

  def test_summary_must_carry_vram_and_image_violations(self):
    result = _complete_result()
    result['vram']['rate_ok'] = False
    self.assert_finding(result, 'summary differs')
    result['summary'] = t2i_result.expected_summary(result)
    self.assertEqual(['VRAM_RATE_LT_5HZ'], result['summary']['violations'])
    self.assertFalse(result['summary']['formal'])
    self.assertEqual([], t2i_result.validate(result))

    result = _complete_result()
    result['vram']['method'] = 'unavailable'
    result['vram']['rate_ok'] = False
    result['images'][7]['degenerate'] = True
    result['summary'] = t2i_result.expected_summary(result)
    self.assertEqual(
        ['VRAM_UNAVAILABLE', 'DEGENERATE_IMAGE'],
        result['summary']['violations'],
    )
    self.assertEqual([], t2i_result.validate(result))

  def test_ok_with_an_error(self):
    result = _complete_result()
    result['error'] = {
        'phase': 'generate',
        'type': 'RuntimeError',
        'message': 'boom',
        'traceback': '',
    }
    self.assert_finding(result, 'status is "ok" but error is not null')

  def test_failed_without_an_error(self):
    result = _complete_result()
    result['status'] = 'failed'
    self.assert_finding(result, 'status is "failed" but error is null')

  def test_failed_run_may_have_fewer_images(self):
    result = _complete_result()
    result['status'] = 'failed'
    result['error'] = t2i_result.error_record(
        'generate', RuntimeError('out of memory')
    )
    result['images'] = result['images'][:5]
    result['summary'] = t2i_result.expected_summary(result)
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('RuntimeError', result['error']['type'])
    self.assertEqual('out of memory', result['error']['message'])
    self.assertEqual(3, result['summary']['n_timed'])

  def test_unknown_schema_status_and_phase(self):
    result = _complete_result()
    result['schema'] = 't2i-bench-result/2'
    self.assert_finding(result, 'schema is')
    result = _complete_result()
    result['status'] = 'done'
    self.assert_finding(result, 'status is')
    result = _complete_result()
    result['status'] = 'failed'
    result['error'] = t2i_result.error_record('cleanup', ValueError('x'))
    self.assert_finding(result, "error.phase is 'cleanup'")

  def test_zero_steps_or_batch_is_a_finding_not_a_crash(self):
    result = _complete_result()
    result['config']['steps'] = 0
    for image in result['images']:
      image['denoise_step_ms'] = []
      image['total_ms'] = image['text_encode_ms'] + image['vae_decode_ms']
    self.assertEqual(
        ['config.steps is 0, expected an integer >= 1'],
        t2i_result.validate(result),
    )
    result = _complete_result()
    result['config']['batch'] = 0
    self.assertEqual(
        ['config.batch is 0, expected an integer >= 1'],
        t2i_result.validate(result),
    )
    for key, value in (
        ('steps', -1),
        ('steps', 4.0),
        ('num_timed', True),
        ('num_warmup', -2),
        ('batch', '1'),
    ):
      with self.subTest(key=key, value=value):
        result = _complete_result()
        result['config'][key] = value
        self.assert_finding(
            result, rf'config\.{key} is .*, expected an integer'
        )

  def test_malformed_sections_are_findings_not_crashes(self):
    for change in (
        lambda r: r.update(images=[1, 2, 3]),
        lambda r: r.update(images=[None] * 12),
        lambda r: r['images'][0].update(denoise_step_ms='fast'),
        lambda r: r['images'][0].update(denoise_step_ms=[None] * 4),
        lambda r: r['images'][0].update(total_ms=None),
        lambda r: r.update(config=None),
        lambda r: r.update(summary=[]),
        lambda r: r.update(vram='none'),
        lambda r: r.update(gpu={}),
        lambda r: r['config'].update(precision=None),
        lambda r: r['gpu'].update(start=5),
        lambda r: r.update(error='boom'),
    ):
      result = _complete_result()
      change(result)
      findings = t2i_result.validate(result)
      self.assertNotEqual([], findings)
      self.assertTrue(all(isinstance(finding, str) for finding in findings))

  def test_load_result_lists_the_findings(self):
    result = _complete_result()
    path = self.write('good/result.json', json.dumps(result))
    self.assertEqual(result, t2i_result.load_result(path))
    result['images'].pop()
    path = self.write('bad/result.json', json.dumps(result))
    with self.assertRaisesRegex(ValueError, r'invalid result: 11 images'):
      t2i_result.load_result(path)
    path = self.write('broken/result.json', '{"schema": ')
    with self.assertRaisesRegex(ValueError, 'not valid JSON'):
      t2i_result.load_result(path)


class WriteJsonAtomicTest(T2iResultTestCase):

  def test_writes_strict_json(self):
    path = os.path.join(self.tmp, 'result.json')
    t2i_result.write_json_atomic(path, {'a': 1, 'b': [1.5, None]})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'a': 1, 'b': [1.5, None]}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))

  def test_previous_file_survives_a_failed_serialisation(self):
    path = os.path.join(self.tmp, 'result.json')
    t2i_result.write_json_atomic(path, {'generation': 1})
    with self.assertRaises(TypeError):
      t2i_result.write_json_atomic(path, {'generation': 2, 'bad': object()})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'generation': 1}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))

  def test_refuses_nan(self):
    path = os.path.join(self.tmp, 'result.json')
    t2i_result.write_json_atomic(path, {'generation': 1})
    for value in (float('nan'), float('inf'), float('-inf')):
      with self.subTest(value=value):
        with self.assertRaises(ValueError):
          t2i_result.write_json_atomic(path, {'generation': 2, 'x': value})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'generation': 1}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))


class CaptureConsoleTest(T2iResultTestCase):

  def test_descriptors_1_and_2_go_to_console_log(self):
    out_dir = os.path.join(self.tmp, 'run')
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, 'console.log'), 'w') as f:
      f.write('earlier attempt\n')
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
      # The child: its stdout is the pipe, as a console would be.
      status = 1
      try:
        os.close(read_end)
        os.dup2(write_end, 1)
        original_stdout = t2i_result.capture_console(out_dir)
        print('python print to stdout')
        print('python print to stderr', file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        # What a native library does: no Python buffering involved.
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


class PrepareRunDirTest(T2iResultTestCase):

  def _finish_run(
      self,
      out_dir: str,
      status: str,
      config_id: str = 'cfg-a',
      fingerprint: str = 'fp-a',
  ):
    """Leaves the files a run writes into its directory."""
    result = {
        'status': status,
        'run': {'config_id': config_id, 'input_fingerprint': fingerprint},
    }
    for name, content in (
        ('result.json', json.dumps(result)),
        ('run.log', f'log of {status}'),
        ('images/img_000.png', 'png0'),
    ):
      path = os.path.join(out_dir, name)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

  def test_fresh_directory_is_created(self):
    out_dir = os.path.join(self.tmp, 'runs', 'a')
    self.assertEqual(
        'fresh', t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    )
    self.assertEqual(['.t2i_run'], os.listdir(out_dir))
    self.assertEqual(1, t2i_result.attempt_number(out_dir))

  def test_finished_run_of_the_same_inputs_is_already_complete(self):
    out_dir = os.path.join(self.tmp, 'run')
    t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    before = self.tree(out_dir)
    self.assertEqual(
        'already_complete',
        t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False),
    )
    self.assertEqual(before, self.tree(out_dir))

  def test_finished_run_of_other_inputs_raises(self):
    out_dir = os.path.join(self.tmp, 'run')
    t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    before = self.tree(out_dir)
    for config_id, fingerprint in (('cfg-b', 'fp-a'), ('cfg-a', 'fp-b')):
      with self.subTest(config_id=config_id, fingerprint=fingerprint):
        with self.assertRaisesRegex(ValueError, 'another configuration'):
          t2i_result.prepare_run_dir(out_dir, config_id, fingerprint, False)
        self.assertEqual(before, self.tree(out_dir))

  def test_failed_attempts_are_archived_in_order_and_nothing_disappears(self):
    out_dir = os.path.join(self.tmp, 'run')
    t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'failed')
    self.assertEqual(
        'fresh', t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    )
    self.assertEqual(['.t2i_run', 'attempts'], sorted(os.listdir(out_dir)))
    first = self.tree(os.path.join(out_dir, 'attempts', 'attempt_001'))
    self.assertEqual(
        {'result.json', 'run.log', os.path.join('images', 'img_000.png')},
        set(first),
    )
    self.assertEqual('log of failed', first['run.log'])
    self.assertEqual('png0', first[os.path.join('images', 'img_000.png')])
    self.assertEqual(2, t2i_result.attempt_number(out_dir))

    # An interrupted attempt leaves a log and no result at all.
    with open(os.path.join(out_dir, 'run.log'), 'w', encoding='utf-8') as f:
      f.write('interrupted')
    self.assertEqual(
        'fresh', t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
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
    self.assertEqual(3, t2i_result.attempt_number(out_dir))

  def test_force_archives_a_finished_run(self):
    out_dir = os.path.join(self.tmp, 'run')
    t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    for config_id in ('cfg-a', 'cfg-b'):
      with self.subTest(config_id=config_id):
        self.assertEqual(
            'fresh',
            t2i_result.prepare_run_dir(out_dir, config_id, 'fp-a', True),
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
      t2i_result.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', True)
    self.assertEqual({'thesis.txt': 'important'}, self.tree(out_dir))
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      t2i_result.prepare_run_dir(os.path.expanduser('~'), 'c', 'f', False)
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      t2i_result.prepare_run_dir('/', 'c', 'f', False)


class ApplyCacheStateTest(T2iResultTestCase):

  def test_cold_creates_a_missing_directory_with_its_owner(self):
    cache_dir = os.path.join(self.tmp, 'cache', 'a')
    self.assertEqual(
        {'files_before': []},
        t2i_result.apply_cache_state(cache_dir, 'cold', 'owner-a'),
    )
    self.assertEqual({'.t2i_cache': 'owner-a\n'}, self.tree(cache_dir))

  def test_cold_empties_a_marked_directory_and_writes_the_owner(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    t2i_result.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.write('cache/runtime.cache', 'r' * 10)
    self.write('cache/nv/engines/e.bin', 'e' * 7)
    state = t2i_result.apply_cache_state(cache_dir, 'cold', 'owner-b')
    self.assertEqual(
        [
            {'path': os.path.join('nv', 'engines', 'e.bin'), 'bytes': 7},
            {'path': 'runtime.cache', 'bytes': 10},
        ],
        state['files_before'],
    )
    self.assertEqual({'.t2i_cache': 'owner-b\n'}, self.tree(cache_dir))
    self.assertEqual(['.t2i_cache'], os.listdir(cache_dir))

  def test_unmarked_directory_with_content_is_refused(self):
    cache_dir = os.path.join(self.tmp, 'photos')
    self.write('photos/holiday.jpg', 'jpg')
    for state in ('cold', 'warm'):
      with self.subTest(state=state):
        with self.assertRaisesRegex(ValueError, 'no .t2i_cache marker'):
          t2i_result.apply_cache_state(cache_dir, state, 'owner-a')
        self.assertEqual({'holiday.jpg': 'jpg'}, self.tree(cache_dir))

  def test_warm_needs_existing_caches(self):
    missing_dir = os.path.join(self.tmp, 'missing')
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      t2i_result.apply_cache_state(missing_dir, 'warm', 'owner-a')
    self.assertFalse(os.path.exists(missing_dir))
    empty_dir = os.path.join(self.tmp, 'empty')
    os.makedirs(empty_dir)
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      t2i_result.apply_cache_state(empty_dir, 'warm', 'owner-a')
    # A directory holding only the marker of a cold run is still empty.
    t2i_result.apply_cache_state(empty_dir, 'cold', 'owner-a')
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      t2i_result.apply_cache_state(empty_dir, 'warm', 'owner-a')

  def test_warm_keeps_the_files_and_lists_them(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    t2i_result.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.write('cache/runtime.cache', 'r' * 10)
    before = self.tree(cache_dir)
    state = t2i_result.apply_cache_state(cache_dir, 'warm', 'owner-a')
    self.assertEqual(
        [{'path': 'runtime.cache', 'bytes': 10}], state['files_before']
    )
    self.assertEqual(before, self.tree(cache_dir))

  def test_warm_with_another_owner_names_both(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    t2i_result.apply_cache_state(cache_dir, 'cold', 'torch-trt_demo-ga')
    self.write('cache/runtime.cache', 'r')
    before = self.tree(cache_dir)
    with self.assertRaisesRegex(
        ValueError,
        "belongs to 'torch-trt_demo-ga', but this run is 'torch-trt_demo-ea'",
    ):
      t2i_result.apply_cache_state(cache_dir, 'warm', 'torch-trt_demo-ea')
    self.assertEqual(before, self.tree(cache_dir))

  def test_symlinks_are_removed_and_their_targets_survive(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    t2i_result.apply_cache_state(cache_dir, 'cold', 'owner-a')
    outside_file = self.write('outside/keep.txt', 'keep me')
    outside_dir = os.path.join(self.tmp, 'outside')
    os.symlink(outside_file, os.path.join(cache_dir, 'file_link'))
    os.symlink(outside_dir, os.path.join(cache_dir, 'dir_link'))
    os.makedirs(os.path.join(cache_dir, 'sub'))
    os.symlink(outside_dir, os.path.join(cache_dir, 'sub', 'nested_link'))
    state = t2i_result.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.assertEqual(
        ['dir_link', 'file_link', os.path.join('sub', 'nested_link')],
        [entry['path'] for entry in state['files_before']],
    )
    self.assertEqual(['.t2i_cache'], os.listdir(cache_dir))
    self.assertEqual({'keep.txt': 'keep me'}, self.tree(outside_dir))

  def test_none_does_nothing(self):
    cache_dir = os.path.join(self.tmp, 'never')
    self.assertEqual(
        {'files_before': []},
        t2i_result.apply_cache_state(cache_dir, 'none', 'owner-a'),
    )
    self.assertFalse(os.path.exists(cache_dir))

  def test_unsafe_directories_and_unknown_states_are_refused(self):
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      t2i_result.apply_cache_state(os.path.expanduser('~'), 'cold', 'o')
    with self.assertRaisesRegex(ValueError, 'unknown cache state'):
      t2i_result.apply_cache_state(os.path.join(self.tmp, 'c'), 'hot', 'o')

  def test_cache_owner_drops_the_cache_state(self):
    self.assertEqual(
        'torch-trt_demo-flux2-klein-4b-256x256-t256-ga',
        t2i_result.cache_owner(
            'torch-trt_demo-flux2-klein-4b-256x256-t256-ga-warm'
        ),
    )


class HelpersTest(T2iResultTestCase):

  def test_collect_packages_returns_none_for_missing_distribution(self):
    versions = t2i_result.collect_packages(
        ['surely-not-an-installed-distribution-t2i', 'another-missing-one']
    )
    self.assertEqual(
        {
            'surely-not-an-installed-distribution-t2i': None,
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
        t2i_result.list_files(os.path.join(self.tmp, 'd')),
    )
    self.assertEqual([], t2i_result.list_files(os.path.join(self.tmp, 'no')))

  def test_input_fingerprint_depends_on_content_not_key_order(self):
    config = {'mode': 'eager', 'height': 256}
    inputs = {'latents': {'sha256': 'aa'}}
    fingerprint = t2i_result.input_fingerprint(config, inputs)
    self.assertRegex(fingerprint, r'^[0-9a-f]{64}$')
    self.assertEqual(
        fingerprint,
        t2i_result.input_fingerprint({'height': 256, 'mode': 'eager'}, inputs),
    )
    self.assertNotEqual(
        fingerprint,
        t2i_result.input_fingerprint(config, {'latents': {'sha256': 'ab'}}),
    )
    self.assertNotEqual(
        fingerprint,
        t2i_result.input_fingerprint({**config, 'height': 512}, inputs),
    )

  def test_setup_logging_writes_utc_lines_to_the_file(self):
    first_log = os.path.join(self.tmp, 'first.log')
    second_log = os.path.join(self.tmp, 'second.log')
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    try:
      t2i_result.setup_logging(first_log)
      logging.info('to the %s file', 'first')
      t2i_result.setup_logging(second_log)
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
      t2i_result.setup_logging(log_path)
      # Loggers the benchmark never configures itself.
      logging.getLogger('rtx_demo.flux2').info('Step 1/2: exporting')
      logging.getLogger('torch_tensorrt.dynamo').warning('engine built')
      logging.getLogger('diffusers').info('pipeline loaded')
      logging.getLogger('rtx_demo.flux2').debug('too detailed')
    finally:
      for handler in list(root.handlers):
        if handler not in handlers_before:
          root.removeHandler(handler)
          handler.close()
      root.setLevel(level_before)
    with open(log_path, encoding='utf-8') as f:
      lines = f.read().splitlines()
    self.assertEqual(3, len(lines))
    self.assertTrue(lines[0].endswith(' INFO Step 1/2: exporting'))
    self.assertTrue(lines[1].endswith(' WARNING engine built'))
    self.assertTrue(lines[2].endswith(' INFO pipeline loaded'))

  def test_utc_now_and_run_id(self):
    self.assertRegex(t2i_result.utc_now(), r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')
    self.assertNotEqual(t2i_result.new_run_id(), t2i_result.new_run_id())

  def test_software_info_has_the_schema_keys(self):
    info = t2i_result.software_info(['surely-not-installed-t2i'])
    self.assertEqual(
        {
            'python',
            'platform',
            'packages',
            'env',
            'runner',
            'loaded_libs',
            'bench_files',
        },
        set(info),
    )
    self.assertEqual({'surely-not-installed-t2i': None}, info['packages'])

  def test_software_info_records_the_benchmark_files(self):
    # R8: every .py file beside the scripts and prompts.txt, by sha256.
    directory = os.path.dirname(os.path.abspath(t2i_result.__file__))
    expected = {}
    for name in os.listdir(directory):
      if name.endswith('.py') or name == 'prompts.txt':
        with open(os.path.join(directory, name), 'rb') as f:
          expected[name] = hashlib.sha256(f.read()).hexdigest()
    self.assertIn('t2i_result.py', expected)
    self.assertIn('t2i_protocol.py', expected)
    self.assertIn('prompts.txt', expected)
    self.assertEqual(expected, t2i_result.software_info([])['bench_files'])

  def test_bench_files_of_a_directory(self):
    directory = os.path.join(self.tmp, 'bench copy')
    os.makedirs(os.path.join(directory, 'testdata'))
    contents = {
        'b_script.py': b'print(2)\n',
        'a_module.py': b'',
        'prompts.txt': b'a prompt\n',
        'README.md': b'not recorded\n',
        'setup_env.sh': b'not recorded\n',
        os.path.join('testdata', 'fake.py'): b'not recorded\n',
    }
    for name, content in contents.items():
      with open(os.path.join(directory, name), 'wb') as f:
        f.write(content)
    os.symlink(
        os.path.join(directory, 'gone.py'), os.path.join(directory, 'link.py')
    )

    files = t2i_result.bench_files(directory)

    self.assertEqual(
        ['a_module.py', 'b_script.py', 'link.py', 'prompts.txt'], list(files)
    )
    for name in ('a_module.py', 'b_script.py', 'prompts.txt'):
      self.assertEqual(hashlib.sha256(contents[name]).hexdigest(), files[name])
    # A file that cannot be read is listed, not dropped.
    self.assertIsNone(files['link.py'])

    os.remove(os.path.join(directory, 'prompts.txt'))
    self.assertNotIn('prompts.txt', t2i_result.bench_files(directory))

  def test_result_written_before_bench_files_was_recorded_validates(self):
    result = _complete_result()
    del result['software']['bench_files']
    self.assertEqual([], t2i_result.validate(result))

  def test_bench_files_must_map_names_to_digests(self):
    for files in (['bench_torch.py'], 'abc', {'bench_torch.py': 3}, None):
      with self.subTest(files=files):
        result = _complete_result()
        result['software']['bench_files'] = files
        findings = t2i_result.validate(result)
        self.assertEqual(1, len(findings), findings)
        self.assertIn('software.bench_files', findings[0])

  def test_complete_result_is_not_mutated_by_validate(self):
    result = _complete_result()
    snapshot = copy.deepcopy(result)
    t2i_result.validate(result)
    self.assertEqual(snapshot, result)

  def test_expected_summary_uses_model_formal_steps(self):
    # X3
    flux3_formal = t2i_testing.make_result(
        model='flux3-image-klein',
        max_sequence_length=80,
        steps=16,
        guidance_scale=None,
    )
    self.assertTrue(flux3_formal['summary']['formal'])
    self.assertEqual([], flux3_formal['summary']['violations'])
    self.assertIsNone(flux3_formal['config']['guidance_scale'])
    self.assertEqual([], t2i_result.validate(flux3_formal))

    flux3_wrong_steps = t2i_testing.make_result(
        model='flux3-image-klein',
        max_sequence_length=80,
        steps=4,
        guidance_scale=None,
    )
    self.assertFalse(flux3_wrong_steps['summary']['formal'])
    self.assertEqual(
        ['STEPS_NOT_16'], flux3_wrong_steps['summary']['violations']
    )
    self.assertEqual([], t2i_result.validate(flux3_wrong_steps))

    flux2_wrong_steps = t2i_testing.make_result(
        model='flux2-klein-4b',
        max_sequence_length=256,
        steps=16,
    )
    self.assertFalse(flux2_wrong_steps['summary']['formal'])
    self.assertEqual(
        ['STEPS_NOT_4'], flux2_wrong_steps['summary']['violations']
    )
    self.assertEqual([], t2i_result.validate(flux2_wrong_steps))


if __name__ == '__main__':
  unittest.main()
