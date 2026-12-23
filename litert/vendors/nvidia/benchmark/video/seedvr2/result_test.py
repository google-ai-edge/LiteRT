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

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import testing
from litert.vendors.nvidia.benchmark.video.seedvr2 import timing


def _clip(index: int, num_warmup: int) -> dict[str, Any]:
  vae_encode_ms = 30.0 + index
  dit_ms = 100.0 + 2.0 * index
  vae_decode_ms = 20.0 + 0.5 * index
  return {
      'index': index,
      'kind': 'warmup' if index < num_warmup else 'timed',
      'seed': index,
      'noise_slice': index,
      'vae_encode_ms': vae_encode_ms,
      'dit_ms': dit_ms,
      'vae_decode_ms': vae_decode_ms,
      'total_ms': vae_encode_ms + dit_ms + vae_decode_ms,
      'wall_ms': vae_encode_ms + dit_ms + vae_decode_ms,
      'offload_ms': None,
      'postprocess_ms': 1.5,
      'write_ms': 12.0,
      'output': f'outputs/clip_{index:03d}.npy',
      'output_sha256': 'cd' * 32,
      'pixel_stats': {
          'mean': 120.0,
          'std': 60.0,
          'min': 0,
          'max': 255,
          'finite': True,
      },
      'degenerate': False,
      'torch_stage_peaks_mib': {
          'vae_encode': 4000.0,
          'dit': 14000.0,
          'vae_decode': 6000.0,
      },
      'extra': {},
  }


def _complete_result(
    num_warmup: int = 2, num_timed: int = 5, steps: int = 1
) -> dict[str, Any]:
  """A synthetic successful result built key by key from the schema text."""
  profile = protocol.PROFILES['t5_720p']
  result: dict[str, Any] = {
      'schema': 'v2v-bench-result/1',
      'status': 'ok',
      'error': None,
      'run': {
          'run_id': 'run-1',
          'config_id': 'torch-eager-seedvr2-3b-t5_720p-test-none',
          'input_fingerprint': 'ef' * 32,
          'script': 'bench_seedvr2_torch.py',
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
          'model': 'seedvr2-3b',
          'profile': profile.name,
          'frames': profile.frames,
          'height': profile.height,
          'width': profile.width,
          'lr_height': profile.lr_height,
          'lr_width': profile.lr_width,
          'steps': steps,
          'cfg_scale': 1.0,
          'batch': 1,
          'num_warmup': num_warmup,
          'num_timed': num_timed,
          'env_name': 'test',
          'cache_state': 'none',
          'precision': {
              'vae_encoder': 'bf16',
              'dit': 'fp32 weights, bf16 autocast',
              'vae_decoder': 'bf16',
          },
          'accelerator': {
              'vae_encoder': 'pytorch-eager',
              'dit': 'pytorch-eager',
              'vae_decoder': 'pytorch-eager',
          },
          'settings': {
              'offload': 'none',
              'vae_posterior': 'mode',
              'dit_weights': 'fp32',
              'color_fix': 'off',
              'attention_kernel': 'torch-sdpa (shim)',
              'norm_kernel': 'torch (shim)',
          },
          'deviations': ['D1', 'D2', 'D3', 'D4', 'D5'],
      },
      'inputs': {
          'dir': '/inputs/t5_720p',
          'manifest_sha256': '11' * 32,
          'content_id': '22' * 32,
          'content_seed': 0,
          'k': 8,
          'profile': protocol.profile_to_dict(profile),
          'files': {
              'input_f32': {
                  'file': 'input_f32.npy',
                  'sha256': '33' * 32,
                  'shape': [1, 3, 5, 720, 1280],
              },
              'dit_noise': {
                  'file': 'dit_noise_f32.npy',
                  'sha256': '44' * 32,
                  'shape': [8, 16, 2, 90, 160],
              },
              'vae_eps': {
                  'file': 'vae_eps_f32.npy',
                  'sha256': '55' * 32,
                  'shape': [8, 16, 2, 90, 160],
              },
          },
      },
      'software': {
          'python': '3.12.0',
          'platform': 'Linux',
          'packages': {'torch': '2.0', 'absent': None},
          'env': None,
          'bench_files': {'bench_seedvr2_torch.py': 'ab' * 32, 'x.py': None},
          'runner': None,
          'loaded_libs': [],
          'upstream': {'commit': 'e4de8c24', 'pinned': True},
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
          'compile_ms': None,
          'other_ms': 100.0,
      },
      'clips': [
          _clip(index, num_warmup) for index in range(num_warmup + num_timed)
      ],
      'summary': None,
      'vram': {
          'method': 'nvidia-smi',
          'interval_ms': 100,
          'clock': 'nvidia-smi',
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
          'torch_stage_peaks_mib': {
              'vae_encode': 4000.0,
              'dit': 14000.0,
              'vae_decode': 6000.0,
          },
      },
      'cache': None,
      'warnings': [],
  }
  result['summary'] = timing.summarize(
      result['clips'], steps=steps, batch=1, num_warmup=num_warmup
  )
  return result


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
    """Maps every file below `directory` to its content."""
    found = {}
    for root, _, names in os.walk(directory):
      for name in names:
        path = os.path.join(root, name)
        with open(path, encoding='utf-8') as f:
          found[os.path.relpath(path, directory)] = f.read()
    return found


class ValidateTest(ResultTestCase):

  def assert_finding(self, result: dict[str, Any], pattern: str):
    findings = result_lib.validate(result)
    self.assertTrue(
        any(re.search(pattern, finding) for finding in findings),
        f'no finding matches {pattern!r} in {findings}',
    )

  def test_complete_result_validates(self):
    result = _complete_result()
    self.assertEqual([], result_lib.validate(result))
    self.assertTrue(result['summary']['formal'])
    # It also survives a JSON round trip unchanged.
    self.assertEqual([], result_lib.validate(json.loads(json.dumps(result))))

  def test_empty_result_has_every_key(self):
    empty = result_lib.empty_result()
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
    for section in ('precision', 'accelerator'):
      self.assertEqual(
          set(complete['config'][section]), set(empty['config'][section])
      )
    self.assertEqual({}, empty['config']['settings'])
    self.assertEqual([], empty['config']['deviations'])
    self.assertEqual(
        set(complete['inputs']['profile']), set(empty['inputs']['profile'])
    )
    self.assertEqual(
        set(complete['inputs']['files']), set(empty['inputs']['files'])
    )
    for file_key in complete['inputs']['files']:
      self.assertEqual(
          set(complete['inputs']['files'][file_key]),
          set(empty['inputs']['files'][file_key]),
      )
    self.assertEqual('failed', empty['status'])
    self.assertEqual(
        [], [f for f in result_lib.validate(empty) if 'missing key' in f]
    )

  def test_vram_clock_must_be_a_known_clock(self):
    for clock in ('nvidia-smi', 'receive', None):
      with self.subTest(clock=clock):
        result = _complete_result()
        result['vram']['clock'] = clock
        self.assertEqual([], result_lib.validate(result))
    for clock in ('wall', '', 3, ['receive']):
      with self.subTest(clock=clock):
        result = _complete_result()
        result['vram']['clock'] = clock
        findings = result_lib.validate(result)
        self.assertEqual(1, len(findings), findings)
        self.assertIn('vram.clock', findings[0])

  def test_filled_in_empty_result_validates(self):
    # What a driver does: start from the empty result and fill the sections.
    result = result_lib.empty_result()
    complete = _complete_result()
    for section in complete:
      if isinstance(result[section], dict):
        result[section].update(complete[section])
      else:
        result[section] = complete[section]
    self.assertEqual([], result_lib.validate(result))

  def test_missing_key(self):
    for section, key in (
        (None, 'vram'),
        (None, 'clips'),
        ('run', 'finished_utc'),
        ('config', 'profile'),
        ('config', 'cfg_scale'),
        ('config', 'deviations'),
        ('inputs', 'manifest_sha256'),
        ('inputs', 'content_id'),
        ('inputs', 'files'),
        ('software', 'bench_files'),
        ('software', 'loaded_libs'),
        ('software', 'upstream'),
        ('gpu', 'driver_version'),
        ('init', 'compile_ms'),
        ('summary', 'n_timed'),
        ('summary', 'vae_encode_ms'),
        ('summary', 'dit_ms'),
        ('summary', 'vae_decode_ms'),
        ('vram', 'clock'),
        ('vram', 'max_recv_gap_ms'),
        ('vram', 'peak_minus_idle_mib'),
        ('vram', 'idle_utilization_pct_max'),
        ('vram', 'tracked_pids'),
        ('vram', 'process_peak_mib'),
        ('vram', 'others_max_mib'),
        ('vram', 'process_samples_csv'),
        ('vram', 'torch_stage_peaks_mib'),
    ):
      with self.subTest(section=section, key=key):
        result = _complete_result()
        del (result[section] if section else result)[key]
        name = f'{section}.{key}' if section else f'result.{key}'
        self.assert_finding(result, f'missing key {re.escape(name)}$')

    for nested, key in (
        ('profile', 'lr_width'),
        ('files', 'vae_eps'),
    ):
      with self.subTest(nested=nested, key=key):
        result = _complete_result()
        del result['inputs'][nested][key]
        self.assert_finding(
            result, rf'missing key inputs\.{nested}\.{re.escape(key)}$'
        )
    result = _complete_result()
    del result['inputs']['files']['dit_noise']['sha256']
    self.assert_finding(result, r'missing key inputs\.files\.dit_noise\.sha256')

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
    self.assertEqual([], result_lib.validate(result))

  def test_missing_clip_key(self):
    for key in (
        'output_sha256',
        'noise_slice',
        'extra',
        'torch_stage_peaks_mib',
    ):
      with self.subTest(key=key):
        result = _complete_result()
        del result['clips'][3][key]
        self.assert_finding(result, rf'missing key clips\[3\]\.{key}$')

  def test_missing_precision_key(self):
    result = _complete_result()
    del result['config']['precision']['vae_decoder']
    self.assert_finding(result, r'missing key config\.precision\.vae_decoder')
    result = _complete_result()
    del result['config']['accelerator']['dit']
    self.assert_finding(result, r'missing key config\.accelerator\.dit')

  def test_config_settings_and_deviations(self):
    result = _complete_result()
    result['config']['settings'] = {'custom_flag': 42, 'nested': {'a': True}}
    self.assertEqual([], result_lib.validate(result))
    result['config']['settings'] = ['not', 'an', 'object']
    self.assert_finding(result, 'config.settings is not an object')

    result = _complete_result()
    result['config']['deviations'] = 'D1'
    self.assert_finding(result, 'config.deviations is not a list of strings')
    result = _complete_result()
    result['config']['deviations'] = ['D1', 2]
    self.assert_finding(result, 'config.deviations is not a list of strings')

  def test_nan(self):
    result = _complete_result()
    result['init']['load_ms'] = float('nan')
    self.assert_finding(result, 'NaN or Infinity')
    result = _complete_result()
    result['vram']['achieved_hz'] = float('inf')
    self.assert_finding(result, 'NaN or Infinity')

  def test_wrong_clip_count(self):
    result = _complete_result()
    result['clips'].pop()
    self.assert_finding(result, r'6 clips, expected .* 7')

  def test_ok_requires_at_least_one_timed_clip(self):
    result = _complete_result(num_warmup=2, num_timed=0)
    self.assert_finding(result, r'config\.num_timed is 0, expected >= 1')

  def test_ok_requires_output_sha256_on_every_clip(self):
    for bad in (None, '', 123):
      with self.subTest(bad=bad):
        result = _complete_result()
        result['clips'][2]['output_sha256'] = bad
        self.assert_finding(result, r'clips\[2\]\.output_sha256 is not set')
    # A failed run may leave output_sha256 null.
    result = _complete_result()
    result['status'] = 'failed'
    result['error'] = result_lib.error_record('generate', RuntimeError('boom'))
    result['clips'][-1]['output_sha256'] = None
    self.assertEqual([], result_lib.validate(result))

  def test_seed_index_and_noise_slice_must_match_position(self):
    for key, value in (
        ('index', 9),
        ('seed', 9),
        ('noise_slice', 9),
        ('noise_slice', True),
        ('seed', False),
    ):
      with self.subTest(key=key, value=value):
        result = _complete_result()
        result['clips'][1][key] = value
        self.assert_finding(result, rf'clips\[1\]\.{key} is .*, expected 1')
    result = _complete_result()
    result['clips'][1]['kind'] = 'timed'
    self.assert_finding(
        result, r"clips\[1\]\.kind is 'timed', expected 'warmup'"
    )
    result = _complete_result()
    result['clips'][2]['kind'] = 'warmup'
    self.assert_finding(
        result, r"clips\[2\]\.kind is 'warmup', expected 'timed'"
    )

  def test_total_that_does_not_match_its_parts(self):
    result = _complete_result()
    result['clips'][2]['total_ms'] += 0.5
    self.assert_finding(result, r'clips\[2\]\.total_ms .* stages sum to')
    result = _complete_result()
    result['clips'][2]['total_ms'] -= 0.5
    self.assert_finding(result, r'clips\[2\]\.total_ms .* stages sum to')
    # Rounding noise within the tolerance is accepted (the summary is
    # recomputed for the changed value).
    result = _complete_result()
    result['clips'][2]['total_ms'] += 0.005
    result['clips'][2]['wall_ms'] += 0.005
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual([], result_lib.validate(result))

  def test_litert_total_may_exceed_its_parts_but_not_fall_short(self):
    result = _complete_result()
    result['config']['backend'] = 'litert'
    result['clips'][2]['total_ms'] += 40.0
    result['clips'][2]['wall_ms'] = result['clips'][2]['total_ms']
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual([], result_lib.validate(result))
    result['clips'][2]['total_ms'] -= 40.005
    result['clips'][2]['wall_ms'] = result['clips'][2]['total_ms']
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual([], result_lib.validate(result))
    result['clips'][2]['total_ms'] -= 0.995
    result['clips'][2]['wall_ms'] = result['clips'][2]['total_ms']
    result['summary'] = result_lib.expected_summary(result)
    self.assert_finding(result, r'clips\[2\]\.total_ms .* stages sum to')

  def test_wall_ms_rules_for_torch_and_litert(self):
    # Missing wall_ms.
    result = _complete_result()
    del result['clips'][1]['wall_ms']
    self.assert_finding(result, r'missing key clips\[1\]\.wall_ms')
    # Torch: |wall_ms - total_ms - (offload_ms or 0)| <= 0.01.
    result = _complete_result()
    result['clips'][2]['offload_ms'] = 40.0
    result['clips'][2]['wall_ms'] = result['clips'][2]['total_ms'] + 40.005
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual([], result_lib.validate(result))
    result['clips'][2]['wall_ms'] = result['clips'][2]['total_ms'] + 40.05
    result['summary'] = result_lib.expected_summary(result)
    self.assert_finding(result, r'clips\[2\]\.wall_ms .* total_ms \+ offload')
    # LiteRT: wall_ms == total_ms and offload_ms is null.
    litert = _complete_result()
    litert['config']['backend'] = 'litert'
    litert['clips'][2]['wall_ms'] += 0.5
    litert['summary'] = result_lib.expected_summary(litert)
    self.assert_finding(result=litert, pattern=r'clips\[2\]\.wall_ms .* total')
    litert = _complete_result()
    litert['config']['backend'] = 'litert'
    litert['clips'][2]['offload_ms'] = 1.0
    litert['summary'] = result_lib.expected_summary(litert)
    self.assert_finding(
        result=litert, pattern=r'clips\[2\]\.offload_ms .* expected null'
    )

  def test_negative_timing(self):
    for key in (
        'vae_encode_ms',
        'dit_ms',
        'vae_decode_ms',
        'total_ms',
        'wall_ms',
    ):
      for bad in (-1.0, True, False, None, '10'):
        with self.subTest(key=key, bad=bad):
          result = _complete_result()
          result['clips'][5][key] = bad
          self.assert_finding(
              result, rf'clips\[5\]\.{key} is not a finite number >= 0'
          )

  def test_nullable_clip_durations(self):
    result = _complete_result()
    for key in ('offload_ms', 'postprocess_ms', 'write_ms'):
      result['clips'][0][key] = None
      result['clips'][1][key] = 0.0
      result['clips'][2][key] = 4.25
    result['clips'][2]['wall_ms'] = result['clips'][2]['total_ms'] + 4.25
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual([], result_lib.validate(result))
    for key in ('offload_ms', 'postprocess_ms', 'write_ms'):
      for bad in (-0.1, True, '5'):
        with self.subTest(key=key, bad=bad):
          result = _complete_result()
          result['clips'][3][key] = bad
          self.assert_finding(
              result, rf'clips\[3\]\.{key} is not a finite number >= 0 or null'
          )

  def test_clip_extra_must_be_an_object(self):
    result = _complete_result()
    result['clips'][0]['extra'] = {'denoise_step_ms': [100.0], 'custom': 'ok'}
    self.assertEqual([], result_lib.validate(result))
    for bad in (None, [], 'extra', 1):
      with self.subTest(bad=bad):
        result = _complete_result()
        result['clips'][0]['extra'] = bad
        self.assert_finding(result, r'clips\[0\]\.extra is not an object')

  def test_clip_pixel_stats_and_degenerate(self):
    result = _complete_result()
    result['clips'][0]['pixel_stats'] = None
    result['clips'][0]['degenerate'] = None
    self.assertEqual([], result_lib.validate(result))
    result = _complete_result()
    del result['clips'][0]['pixel_stats']['finite']
    self.assert_finding(result, r'missing key clips\[0\]\.pixel_stats\.finite')
    result = _complete_result()
    result['clips'][0]['pixel_stats'] = 'none'
    self.assert_finding(result, r'clips\[0\]\.pixel_stats is not an object')
    result = _complete_result()
    result['clips'][0]['degenerate'] = 0
    self.assert_finding(result, r'clips\[0\]\.degenerate is 0, expected a bool')

  def test_torch_stage_peaks_mib(self):
    result = _complete_result()
    result['vram']['torch_stage_peaks_mib'] = None
    result['clips'][0]['torch_stage_peaks_mib'] = None
    result['clips'][1]['torch_stage_peaks_mib'] = {
        'vae_encode': None,
        'dit': 12345.5,
        'vae_decode': 0,
    }
    self.assertEqual([], result_lib.validate(result))

    for target, label in (
        (
            lambda r, val: r['vram'].update(torch_stage_peaks_mib=val),
            'vram.torch_stage_peaks_mib',
        ),
        (
            lambda r, val: r['clips'][2].update(torch_stage_peaks_mib=val),
            r'clips\[2\]\.torch_stage_peaks_mib',
        ),
    ):
      with self.subTest(label=label, case='not_object'):
        result = _complete_result()
        target(result, [1.0, 2.0, 3.0])
        self.assert_finding(result, rf'{label} is not an object')
      with self.subTest(label=label, case='missing_stage'):
        result = _complete_result()
        target(result, {'vae_encode': 1.0, 'dit': 2.0})
        self.assert_finding(result, rf'missing key {label}\.vae_decode')
      with self.subTest(label=label, case='negative'):
        result = _complete_result()
        target(result, {'vae_encode': 1.0, 'dit': -5.0, 'vae_decode': 3.0})
        self.assert_finding(result, rf'{label}\.dit is not a finite number')
      with self.subTest(label=label, case='bool'):
        result = _complete_result()
        target(result, {'vae_encode': True, 'dit': 2.0, 'vae_decode': 3.0})
        self.assert_finding(
            result, rf'{label}\.vae_encode is not a finite number'
        )

  def test_init_durations_must_be_non_negative_or_null(self):
    for bad in (-1.0, True, '10'):
      with self.subTest(bad=bad):
        result = _complete_result()
        result['init']['load_ms'] = bad
        self.assert_finding(
            result, r'init\.load_ms is not a finite number >= 0 or null'
        )

  def test_summary_that_differs_from_the_recomputation(self):
    result = _complete_result()
    result['summary']['e2e_ms']['median'] += 1.0
    self.assert_finding(result, 'summary differs')
    result = _complete_result()
    result['summary']['formal'] = False
    self.assert_finding(result, 'summary differs')

  def test_summary_must_carry_vram_clip_and_settings_violations(self):
    result = _complete_result()
    result['vram']['rate_ok'] = False
    self.assert_finding(result, 'summary differs')
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual(['VRAM_RATE_LT_5HZ'], result['summary']['violations'])
    self.assertFalse(result['summary']['formal'])
    self.assertEqual([], result_lib.validate(result))

    result = _complete_result()
    result['vram']['method'] = 'unavailable'
    result['vram']['rate_ok'] = False
    result['clips'][4]['degenerate'] = True
    result['config']['settings']['offload'] = 'upstream'
    result['config']['settings']['dit_weights'] = 'bf16'
    result['config']['settings']['color_fix'] = 'wavelet'
    self.assert_finding(result, 'summary differs')
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual(
        [
            'VRAM_UNAVAILABLE',
            'DEGENERATE_OUTPUT',
            'COLOR_FIX_ON',
        ],
        result['summary']['violations'],
    )
    self.assertFalse(result['summary']['formal'])
    self.assertEqual([], result_lib.validate(result))

    # Offload modes and dit_weights do not produce violations.
    for offload in ('none', 'swap', 'upstream'):
      with self.subTest(offload=offload):
        clean = _complete_result()
        clean['config']['settings']['offload'] = offload
        clean['summary'] = result_lib.expected_summary(clean)
        self.assertTrue(clean['summary']['formal'])
        self.assertEqual([], clean['summary']['violations'])

    # Neither bf16 nor fp32 dit_weights produces a violation.
    for weights in ('bf16', 'fp32'):
      with self.subTest(dit_weights=weights):
        clean = _complete_result()
        clean['config']['settings']['dit_weights'] = weights
        clean['summary'] = result_lib.expected_summary(clean)
        self.assertTrue(clean['summary']['formal'])
        self.assertEqual([], clean['summary']['violations'])

    # The torch-only settings violations do not apply to LiteRT runs.
    litert = testing.make_result(
        backend='litert',
        mode='npu',
        cache_state='warm',
        settings={'vae_posterior': 'mode', 'dit_weights': 'fp16'},
    )
    self.assertTrue(litert['summary']['formal'])
    self.assertEqual([], litert['summary']['violations'])
    self.assertEqual([], result_lib.validate(litert))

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

  def test_failed_run_may_have_fewer_clips(self):
    result = _complete_result()
    result['status'] = 'failed'
    result['error'] = result_lib.error_record(
        'generate', RuntimeError('out of memory')
    )
    result['clips'] = result['clips'][:5]
    result['summary'] = result_lib.expected_summary(result)
    self.assertEqual([], result_lib.validate(result))
    self.assertEqual('RuntimeError', result['error']['type'])
    self.assertEqual('out of memory', result['error']['message'])
    self.assertEqual(3, result['summary']['n_timed'])

  def test_unknown_schema_status_and_phase(self):
    result = _complete_result()
    result['schema'] = 'v2v-bench-result/2'
    self.assert_finding(result, 'schema is')
    result = _complete_result()
    result['status'] = 'done'
    self.assert_finding(result, 'status is')
    result = _complete_result()
    result['status'] = 'failed'
    result['error'] = result_lib.error_record('cleanup', ValueError('x'))
    self.assert_finding(result, "error.phase is 'cleanup'")

  def test_zero_steps_or_batch_is_a_finding_not_a_crash(self):
    result = _complete_result()
    result['config']['steps'] = 0
    self.assertEqual(
        ['config.steps is 0, expected an integer >= 1'],
        result_lib.validate(result),
    )
    result = _complete_result()
    result['config']['batch'] = 0
    self.assertEqual(
        ['config.batch is 0, expected an integer >= 1'],
        result_lib.validate(result),
    )
    for key, value in (
        ('steps', -1),
        ('steps', 4.0),
        ('num_timed', True),
        ('num_warmup', -2),
        ('batch', '1'),
        ('frames', 0),
        ('height', True),
    ):
      with self.subTest(key=key, value=value):
        result = _complete_result()
        result['config'][key] = value
        self.assert_finding(
            result, rf'config\.{key} is .*, expected an integer'
        )

  def test_malformed_sections_are_findings_not_crashes(self):
    for change in (
        lambda r: r.update(clips=[1, 2, 3]),
        lambda r: r.update(clips=[None] * 7),
        lambda r: r['clips'][0].update(dit_ms='fast'),
        lambda r: r['clips'][0].update(total_ms=None),
        lambda r: r['clips'][0].update(extra=None),
        lambda r: r['clips'][0].update(torch_stage_peaks_mib='bad'),
        lambda r: r.update(config=None),
        lambda r: r.update(summary=[]),
        lambda r: r.update(vram='none'),
        lambda r: r.update(gpu={}),
        lambda r: r['config'].update(precision=None),
        lambda r: r['config'].update(settings=None),
        lambda r: r['config'].update(deviations=None),
        lambda r: r['inputs'].update(files=None),
        lambda r: r['gpu'].update(start=5),
        lambda r: r.update(error='boom'),
    ):
      result = _complete_result()
      change(result)
      findings = result_lib.validate(result)
      self.assertNotEqual([], findings)
      self.assertTrue(all(isinstance(finding, str) for finding in findings))

  def test_load_result_lists_the_findings(self):
    result = _complete_result()
    path = self.write('good/result.json', json.dumps(result))
    self.assertEqual(result, result_lib.load_result(path))
    result['clips'].pop()
    path = self.write('bad/result.json', json.dumps(result))
    with self.assertRaisesRegex(ValueError, r'invalid result: 6 clips'):
      result_lib.load_result(path)
    path = self.write('broken/result.json', '{"schema": ')
    with self.assertRaisesRegex(ValueError, 'not valid JSON'):
      result_lib.load_result(path)
    for literal in ('NaN', 'Infinity', '1e999'):
      with self.subTest(literal=literal):
        path = self.write(f'{literal}/result.json', '{"x": ' + literal + '}')
        with self.assertRaisesRegex(ValueError, 'not valid JSON'):
          result_lib.load_result(path)


class WriteJsonAtomicTest(ResultTestCase):

  def test_writes_strict_json(self):
    path = os.path.join(self.tmp, 'result.json')
    result_lib.write_json_atomic(path, {'a': 1, 'b': [1.5, None]})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'a': 1, 'b': [1.5, None]}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))

  def test_previous_file_survives_a_failed_serialisation(self):
    path = os.path.join(self.tmp, 'result.json')
    result_lib.write_json_atomic(path, {'generation': 1})
    with self.assertRaises(TypeError):
      result_lib.write_json_atomic(path, {'generation': 2, 'bad': object()})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'generation': 1}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))

  def test_refuses_nan(self):
    path = os.path.join(self.tmp, 'result.json')
    result_lib.write_json_atomic(path, {'generation': 1})
    for value in (float('nan'), float('inf'), float('-inf')):
      with self.subTest(value=value):
        with self.assertRaises(ValueError):
          result_lib.write_json_atomic(path, {'generation': 2, 'x': value})
    with open(path, encoding='utf-8') as f:
      self.assertEqual({'generation': 1}, json.load(f))
    self.assertEqual(['result.json'], os.listdir(self.tmp))


class CaptureConsoleTest(ResultTestCase):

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
        original_stdout = result_lib.capture_console(out_dir)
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


class PrepareRunDirTest(ResultTestCase):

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
        ('outputs/clip_000.npy', 'clip0'),
    ):
      path = os.path.join(out_dir, name)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

  def test_fresh_directory_is_created(self):
    out_dir = os.path.join(self.tmp, 'runs', 'a')
    self.assertEqual(
        'fresh', result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    )
    self.assertEqual([result_lib.RUN_MARKER], os.listdir(out_dir))
    self.assertEqual(1, result_lib.attempt_number(out_dir))

  def test_finished_run_of_the_same_inputs_is_already_complete(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    before = self.tree(out_dir)
    self.assertEqual(
        'already_complete',
        result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False),
    )
    self.assertEqual(before, self.tree(out_dir))

  def test_finished_run_of_other_inputs_raises(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    before = self.tree(out_dir)
    for config_id, fingerprint in (('cfg-b', 'fp-a'), ('cfg-a', 'fp-b')):
      with self.subTest(config_id=config_id, fingerprint=fingerprint):
        with self.assertRaisesRegex(ValueError, 'another configuration'):
          result_lib.prepare_run_dir(out_dir, config_id, fingerprint, False)
        self.assertEqual(before, self.tree(out_dir))

  def test_failed_attempts_are_archived_in_order_and_nothing_disappears(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'failed')
    self.assertEqual(
        'fresh', result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    )
    self.assertEqual(
        [result_lib.RUN_MARKER, 'attempts'], sorted(os.listdir(out_dir))
    )
    first = self.tree(os.path.join(out_dir, 'attempts', 'attempt_001'))
    self.assertEqual(
        {'result.json', 'run.log', os.path.join('outputs', 'clip_000.npy')},
        set(first),
    )
    self.assertEqual('log of failed', first['run.log'])
    self.assertEqual('clip0', first[os.path.join('outputs', 'clip_000.npy')])
    self.assertEqual(2, result_lib.attempt_number(out_dir))

    # An interrupted attempt leaves a log and no result at all.
    with open(os.path.join(out_dir, 'run.log'), 'w', encoding='utf-8') as f:
      f.write('interrupted')
    self.assertEqual(
        'fresh', result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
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
    self.assertEqual(3, result_lib.attempt_number(out_dir))

  def test_force_archives_a_finished_run(self):
    out_dir = os.path.join(self.tmp, 'run')
    result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', False)
    self._finish_run(out_dir, 'ok')
    for config_id in ('cfg-a', 'cfg-b'):
      with self.subTest(config_id=config_id):
        self.assertEqual(
            'fresh',
            result_lib.prepare_run_dir(out_dir, config_id, 'fp-a', True),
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
      result_lib.prepare_run_dir(out_dir, 'cfg-a', 'fp-a', True)
    self.assertEqual({'thesis.txt': 'important'}, self.tree(out_dir))
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      result_lib.prepare_run_dir(os.path.expanduser('~'), 'c', 'f', False)
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      result_lib.prepare_run_dir('/', 'c', 'f', False)


class ApplyCacheStateTest(ResultTestCase):

  def test_cold_creates_a_missing_directory_with_its_owner(self):
    cache_dir = os.path.join(self.tmp, 'cache', 'a')
    self.assertEqual(
        {'files_before': []},
        result_lib.apply_cache_state(cache_dir, 'cold', 'owner-a'),
    )
    self.assertEqual(
        {result_lib.CACHE_MARKER: 'owner-a\n'}, self.tree(cache_dir)
    )

  def test_cold_empties_a_marked_directory_and_writes_the_owner(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_lib.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.write('cache/runtime.cache', 'r' * 10)
    self.write('cache/nv/engines/e.bin', 'e' * 7)
    state = result_lib.apply_cache_state(cache_dir, 'cold', 'owner-b')
    self.assertEqual(
        [
            {'path': os.path.join('nv', 'engines', 'e.bin'), 'bytes': 7},
            {'path': 'runtime.cache', 'bytes': 10},
        ],
        state['files_before'],
    )
    self.assertEqual(
        {result_lib.CACHE_MARKER: 'owner-b\n'}, self.tree(cache_dir)
    )
    self.assertEqual([result_lib.CACHE_MARKER], os.listdir(cache_dir))

  def test_unmarked_directory_with_content_is_refused(self):
    cache_dir = os.path.join(self.tmp, 'photos')
    self.write('photos/holiday.jpg', 'jpg')
    for state in ('cold', 'warm'):
      with self.subTest(state=state):
        with self.assertRaisesRegex(
            ValueError, f'no {re.escape(result_lib.CACHE_MARKER)} marker'
        ):
          result_lib.apply_cache_state(cache_dir, state, 'owner-a')
        self.assertEqual({'holiday.jpg': 'jpg'}, self.tree(cache_dir))

  def test_warm_needs_existing_caches(self):
    missing_dir = os.path.join(self.tmp, 'missing')
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      result_lib.apply_cache_state(missing_dir, 'warm', 'owner-a')
    self.assertFalse(os.path.exists(missing_dir))
    empty_dir = os.path.join(self.tmp, 'empty')
    os.makedirs(empty_dir)
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      result_lib.apply_cache_state(empty_dir, 'warm', 'owner-a')
    # A directory holding only the marker of a cold run is still empty.
    result_lib.apply_cache_state(empty_dir, 'cold', 'owner-a')
    with self.assertRaisesRegex(ValueError, 'missing or empty'):
      result_lib.apply_cache_state(empty_dir, 'warm', 'owner-a')

  def test_warm_keeps_the_files_and_lists_them(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_lib.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.write('cache/runtime.cache', 'r' * 10)
    before = self.tree(cache_dir)
    state = result_lib.apply_cache_state(cache_dir, 'warm', 'owner-a')
    self.assertEqual(
        [{'path': 'runtime.cache', 'bytes': 10}], state['files_before']
    )
    self.assertEqual(before, self.tree(cache_dir))

  def test_warm_with_another_owner_names_both(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_lib.apply_cache_state(cache_dir, 'cold', 'litert-npu-ga')
    self.write('cache/runtime.cache', 'r')
    before = self.tree(cache_dir)
    with self.assertRaisesRegex(
        ValueError,
        "belongs to 'litert-npu-ga', but this run is 'litert-npu-ea'",
    ):
      result_lib.apply_cache_state(cache_dir, 'warm', 'litert-npu-ea')
    self.assertEqual(before, self.tree(cache_dir))

  def test_symlinks_are_removed_and_their_targets_survive(self):
    cache_dir = os.path.join(self.tmp, 'cache')
    result_lib.apply_cache_state(cache_dir, 'cold', 'owner-a')
    outside_file = self.write('outside/keep.txt', 'keep me')
    outside_dir = os.path.join(self.tmp, 'outside')
    os.symlink(outside_file, os.path.join(cache_dir, 'file_link'))
    os.symlink(outside_dir, os.path.join(cache_dir, 'dir_link'))
    os.makedirs(os.path.join(cache_dir, 'sub'))
    os.symlink(outside_dir, os.path.join(cache_dir, 'sub', 'nested_link'))
    state = result_lib.apply_cache_state(cache_dir, 'cold', 'owner-a')
    self.assertEqual(
        ['dir_link', 'file_link', os.path.join('sub', 'nested_link')],
        [entry['path'] for entry in state['files_before']],
    )
    self.assertEqual([result_lib.CACHE_MARKER], os.listdir(cache_dir))
    self.assertEqual({'keep.txt': 'keep me'}, self.tree(outside_dir))

  def test_none_does_nothing(self):
    cache_dir = os.path.join(self.tmp, 'never')
    self.assertEqual(
        {'files_before': []},
        result_lib.apply_cache_state(cache_dir, 'none', 'owner-a'),
    )
    self.assertFalse(os.path.exists(cache_dir))

  def test_unsafe_directories_and_unknown_states_are_refused(self):
    with self.assertRaisesRegex(ValueError, 'root or the home directory'):
      result_lib.apply_cache_state(os.path.expanduser('~'), 'cold', 'o')
    with self.assertRaisesRegex(ValueError, 'unknown cache state'):
      result_lib.apply_cache_state(os.path.join(self.tmp, 'c'), 'hot', 'o')

  def test_cache_owner_drops_the_cache_state(self):
    self.assertEqual(
        'litert-npu-seedvr2-3b-t5_720p-ga',
        result_lib.cache_owner('litert-npu-seedvr2-3b-t5_720p-ga-warm'),
    )


class HelpersTest(ResultTestCase):

  def test_collect_packages_returns_none_for_missing_distribution(self):
    versions = result_lib.collect_packages(
        ['surely-not-an-installed-distribution-v2v', 'another-missing-one']
    )
    self.assertEqual(
        {
            'surely-not-an-installed-distribution-v2v': None,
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
        result_lib.list_files(os.path.join(self.tmp, 'd')),
    )
    self.assertEqual([], result_lib.list_files(os.path.join(self.tmp, 'no')))

  def test_input_fingerprint_depends_on_content_not_key_order(self):
    config = {'mode': 'eager', 'profile': 't5_720p'}
    inputs = {'content_id': 'aa'}
    fingerprint = result_lib.input_fingerprint(config, inputs)
    self.assertRegex(fingerprint, r'^[0-9a-f]{64}$')
    self.assertEqual(
        fingerprint,
        result_lib.input_fingerprint(
            {'profile': 't5_720p', 'mode': 'eager'}, inputs
        ),
    )
    self.assertNotEqual(
        fingerprint,
        result_lib.input_fingerprint(config, {'content_id': 'ab'}),
    )
    self.assertNotEqual(
        fingerprint,
        result_lib.input_fingerprint({**config, 'profile': 't5_512'}, inputs),
    )

  def test_setup_logging_writes_utc_lines_to_the_file(self):
    first_log = os.path.join(self.tmp, 'first.log')
    second_log = os.path.join(self.tmp, 'second.log')
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    try:
      result_lib.setup_logging(first_log)
      logging.info('to the %s file', 'first')
      result_lib.setup_logging(second_log)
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
      result_lib.setup_logging(log_path)
      # Loggers the benchmark never configures itself.
      logging.getLogger('seedvr.infer').info('Step 1/2: loading DiT')
      logging.getLogger('torch.compile').warning('graph break')
      logging.getLogger('diffusers').info('VAE loaded')
      logging.getLogger('seedvr.infer').debug('too detailed')
    finally:
      for handler in list(root.handlers):
        if handler not in handlers_before:
          root.removeHandler(handler)
          handler.close()
      root.setLevel(level_before)
    with open(log_path, encoding='utf-8') as f:
      lines = f.read().splitlines()
    self.assertEqual(3, len(lines))
    self.assertTrue(lines[0].endswith(' INFO Step 1/2: loading DiT'))
    self.assertTrue(lines[1].endswith(' WARNING graph break'))
    self.assertTrue(lines[2].endswith(' INFO VAE loaded'))

  def test_utc_now_and_run_id(self):
    self.assertRegex(result_lib.utc_now(), r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')
    self.assertNotEqual(result_lib.new_run_id(), result_lib.new_run_id())

  def test_software_info_has_the_schema_keys(self):
    info = result_lib.software_info(['surely-not-installed-v2v'])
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
    self.assertEqual({'surely-not-installed-v2v': None}, info['packages'])

  def test_software_info_records_the_benchmark_files(self):
    directory = os.path.dirname(os.path.abspath(result_lib.__file__))
    expected = {}
    for name in os.listdir(directory):
      if name.endswith('.py'):
        with open(os.path.join(directory, name), 'rb') as f:
          expected[name] = hashlib.sha256(f.read()).hexdigest()
    self.assertIn('result.py', expected)
    self.assertIn('protocol.py', expected)
    self.assertEqual(expected, result_lib.software_info([])['bench_files'])

  def test_bench_files_of_a_directory(self):
    directory = os.path.join(self.tmp, 'bench copy')
    os.makedirs(os.path.join(directory, 'testdata'))
    contents = {
        'b_script.py': b'print(2)\n',
        'a_module.py': b'',
        'prompts.txt': b'not recorded here\n',
        'README.md': b'not recorded\n',
        'requirements_seedvr2.txt': b'not recorded\n',
        os.path.join('testdata', 'fake.py'): b'not recorded\n',
    }
    for name, content in contents.items():
      with open(os.path.join(directory, name), 'wb') as f:
        f.write(content)
    os.symlink(
        os.path.join(directory, 'gone.py'), os.path.join(directory, 'link.py')
    )

    files = result_lib.bench_files(directory)

    self.assertEqual(['a_module.py', 'b_script.py', 'link.py'], list(files))
    for name in ('a_module.py', 'b_script.py'):
      self.assertEqual(hashlib.sha256(contents[name]).hexdigest(), files[name])
    # A file that cannot be read is listed, not dropped.
    self.assertIsNone(files['link.py'])

  def test_bench_files_must_map_names_to_digests(self):
    for files in (['bench_seedvr2_torch.py'], 'abc', {'a.py': 3}, None):
      with self.subTest(files=files):
        result = _complete_result()
        result['software']['bench_files'] = files
        findings = result_lib.validate(result)
        self.assertEqual(1, len(findings), findings)
        self.assertIn('software.bench_files', findings[0])

  def test_complete_result_is_not_mutated_by_validate(self):
    result = _complete_result()
    snapshot = copy.deepcopy(result)
    result_lib.validate(result)
    self.assertEqual(snapshot, result)

  def test_expected_summary_checks_formal_steps(self):
    formal = testing.make_result(steps=1)
    self.assertTrue(formal['summary']['formal'])
    self.assertEqual([], formal['summary']['violations'])
    self.assertEqual([], result_lib.validate(formal))

    wrong_steps = testing.make_result(steps=4)
    self.assertFalse(wrong_steps['summary']['formal'])
    self.assertEqual(['STEPS_NOT_1'], wrong_steps['summary']['violations'])
    self.assertEqual([], result_lib.validate(wrong_steps))


if __name__ == '__main__':
  unittest.main()
