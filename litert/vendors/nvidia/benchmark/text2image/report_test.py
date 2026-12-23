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
import copy
import hashlib
import io
import json
import os
import re
import shutil
import statistics
import tempfile
from typing import Any
import unittest

from litert.vendors.nvidia.benchmark.text2image import report
from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_testing

_GPU = 'Fake GPU 9000'
_RTX4090 = 'NVIDIA GeForce RTX 4090'
_CHECKED_IN_LEDGER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'report_ledger.json'
)
_TEXT_COLUMNS = frozenset((
    'configuration',
    'drop',
    'baseline',
    'band',
    'cache',
    'status',
    'method',
    'file',
    'role',
    'finished',
    'contact sheet',
    'test',
    'reference',
    'group',
    'setting',
    'GPU',
))
_NOT_NUMBERS = frozenset((
    '-',
    'identical',
    'single run',
    'n/a (no eager row)',
    'n/a (image mismatch)',
    'n/a (unstable)',
    'n/a',
    'unknown',
    'on',
    'off',
))
_NUMBER = re.compile(r'^[+-]?\d+(\.\d+)?( %|x)?$')


def _median_total_ms(result: dict[str, Any]) -> float:
  return statistics.median(
      image['total_ms']
      for image in result['images']
      if image['kind'] == 'timed'
  )


def _median_step_ms(result: dict[str, Any]) -> float:
  return statistics.median(
      statistics.fmean(image['denoise_step_ms'])
      for image in result['images']
      if image['kind'] == 'timed'
  )


def _pointer(document: Any, pointer: str) -> Any:
  """A JSON pointer resolver written for the test."""
  for token in pointer.split('/')[1:]:
    token = token.replace('~1', '/').replace('~0', '~')
    document = (
        document[int(token)] if isinstance(document, list) else document[token]
    )
  return document


def _recompute(entry: dict[str, Any]) -> float:
  """Recomputes a ledger entry from its sources, as a reader would."""
  values = []
  for source in entry['sources']:
    with open(source['path'], encoding='utf-8') as f:
      values.append(_pointer(json.load(f), source['pointer']))
  formula = entry['formula']
  if formula == 'identity':
    return values[0]
  if formula == 'ms_to_s':
    return values[0] / 1000
  if formula == 'ratio':
    return values[0] / values[1]
  if formula == 'spread_pct':
    return (max(values) / min(values) - 1) * 100
  if formula == 'sum_median_ms_to_s':
    sums = [
        sum(image[field] for field in entry['fields'])
        for image in values[0]
        if image['kind'] == 'timed'
    ]
    return statistics.median(sums) / 1000
  if formula == 'ms_to_target':
    target = entry['params']['target']
    return max(0.0, values[1] - values[0] / target)
  if formula == 'delta':
    if len(values) == 2:
      return values[0] - values[1]
    return values[0] / values[1] - values[2] / values[3]
  raise AssertionError(f'unknown formula {formula}')


def _parse_tables(text: str) -> dict[str, list[dict[str, str]]]:
  """Maps each heading to the rows of the tables below it."""
  tables: dict[str, list[dict[str, str]]] = {}
  heading = ''
  headers: list[str] | None = None
  for line in text.splitlines():
    if line.startswith('#'):
      heading = line.lstrip('#').strip()
      headers = None
    elif line.startswith('| '):
      cells = line[2:-2].split(' | ')
      if headers is None:
        headers = cells
      elif set(cells) == {'---'}:
        continue
      else:
        assert len(cells) == len(headers), line
        tables.setdefault(heading, []).append(dict(zip(headers, cells)))
    elif not line.startswith('|'):
      headers = None
  return tables


class ReportTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.runs_dir = os.path.join(self.tmp, 'runs dir')
    self.out = os.path.join(self.tmp, 'out', 'report.md')
    self._counter = 0

  def add_run(
      self, name: str | None = None, change=None, **arguments
  ) -> dict[str, Any]:
    """Writes a synthetic run; returns its result with its path added."""
    self._counter += 1
    arguments.setdefault(
        'finished_utc', f'2026-01-02T03:{self._counter:02d}:00Z'
    )
    result = t2i_testing.make_result(**arguments)
    if change is not None:
      change(result)
    directory = os.path.join(self.runs_dir, name or f'run{self._counter:02d}')
    os.makedirs(directory)
    path = os.path.join(directory, 'result.json')
    t2i_result.write_json_atomic(path, result)
    return {**result, '_path': path}

  def add_compare(
      self,
      test: dict[str, Any],
      reference: dict[str, Any],
      psnr=(31.25, 28.5),
      ssim=(0.9512, 0.9004),
      n_identical: int = 0,
  ) -> str:
    """Writes a compare file as compare_images.py would."""

    def record(result):
      with open(result['_path'], 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
      return {
          'config_id': result['run']['config_id'],
          'run_id': result['run']['run_id'],
          'result_path': result['_path'],
          'result_sha256': digest,
      }

    document = {
        'schema': 't2i-bench-compare/1',
        'created_utc': '2026-01-02T04:00:00Z',
        'include_warmup': False,
        'ref': record(reference),
        'test': record(test),
        'pairs': [],
        'summary': {
            'n': 10,
            'n_identical': n_identical,
            'psnr_db': {'median': psnr[0], 'min': psnr[1]},
            'ssim': {'median': ssim[0], 'min': ssim[1]},
        },
    }
    directory = os.path.join(self.tmp, 'compare dir')
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(
        directory,
        f'compare__{test["run"]["config_id"]}__vs__'
        f'{reference["run"]["config_id"]}.json',
    )
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(document, f)
    return path

  def run_report(self, *extra: str, results=None) -> tuple[int, str, str]:
    argv = [
        '--results',
        *(results or [self.runs_dir]),
        '--out',
        self.out,
        *extra,
    ]
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = report.main(argv)
    return status, stdout.getvalue(), stderr.getvalue()

  def report_text(self, *extra: str, results=None) -> str:
    status, _, stderr = self.run_report(*extra, results=results)
    self.assertEqual(0, status, stderr)
    with open(self.out, encoding='utf-8') as f:
      return f.read()

  def ledger(self) -> dict[str, Any]:
    with open(os.path.splitext(self.out)[0] + '.json', encoding='utf-8') as f:
      return json.load(f)

  def headline(
      self, text: str, size: int, text_length: int
  ) -> dict[str, dict[str, str]]:
    """The headline table of a resolution, by configuration label."""
    title = f'{_GPU}, flux2-klein-4b, {size}x{size}, text length {text_length}'
    rows = _parse_tables(text)[title]
    return {row['configuration']: row for row in rows}

  def add_matrix(
      self, size: int, text_length: int, scale: float
  ) -> dict[str, dict[str, Any]]:
    """Eager, trt_demo cold and warm, trt_fp16 and LiteRT at one size."""
    common = dict(height=size, max_sequence_length=text_length)
    return {
        'eager': self.add_run(mode='eager', image_ms=1000 * scale, **common),
        'demo_cold': self.add_run(
            mode='trt_demo',
            cache_state='cold',
            image_ms=436 * scale,
            init_ms=60000,
            **common,
        ),
        'demo_warm': self.add_run(
            mode='trt_demo',
            cache_state='warm',
            image_ms=430 * scale,
            init_ms=9000,
            **common,
        ),
        'fp16': self.add_run(
            mode='trt_fp16',
            cache_state='cold',
            image_ms=610 * scale,
            init_ms=70000,
            **common,
        ),
        'litert': self.add_run(
            backend='litert',
            mode='npu',
            cache_state='cold',
            image_ms=520 * scale,
            init_ms=30000,
            **common,
        ),
    }


class HeadlineTest(ReportTestCase):

  def test_one_headline_table_per_resolution_with_speedups(self):
    matrices = {
        (256, 256): self.add_matrix(256, 256, 1.0),
        (512, 512): self.add_matrix(512, 512, 2.5),
    }
    text = self.report_text()
    titles = [
        line[3:]
        for line in text.splitlines()
        if line.startswith(f'## {_GPU}, ')
    ]
    self.assertEqual(
        [
            f'{_GPU}, flux2-klein-4b, 256x256, text length 256',
            f'{_GPU}, flux2-klein-4b, 512x512, text length 512',
        ],
        titles,
    )
    for (size, text_length), runs in matrices.items():
      table = self.headline(text, size, text_length)
      self.assertEqual(
          [
              'litert npu [ga]',
              'torch eager [ga]',
              'torch trt_demo [ga]',
              'torch trt_fp16 [ga]',
          ],
          sorted(table),
      )
      eager_ms = _median_total_ms(runs['eager'])
      eager_step_ms = _median_step_ms(runs['eager'])
      # trt_demo takes its steady numbers from the warm run.
      for label, key in (
          ('torch eager [ga]', 'eager'),
          ('torch trt_demo [ga]', 'demo_warm'),
          ('torch trt_fp16 [ga]', 'fp16'),
          ('litert npu [ga]', 'litert'),
      ):
        row = table[label]
        median_ms = _median_total_ms(runs[key])
        self.assertEqual(
            f'{median_ms / 1000:.3f}', row['end to end s/image (median)'], label
        )
        self.assertEqual(
            f'{eager_ms / median_ms:.2f}x',
            row['speedup vs eager (end to end)'],
            label,
        )
        self.assertEqual(
            f'{eager_step_ms / _median_step_ms(runs[key]):.2f}x',
            row['speedup vs eager (denoise step)'],
            label,
        )
        self.assertEqual('10', row['n'])
        self.assertEqual('ok', row['status'])
        self.assertEqual('15000', row['peak VRAM above idle MiB'])
      self.assertEqual(
          '1.00x', table['torch eager [ga]']['speedup vs eager (end to end)']
      )
      demo = table['torch trt_demo [ga]']
      self.assertEqual('60.000', demo['init cold s'])
      self.assertEqual('9.000', demo['init warm s'])
      # Its cold and warm runs are repeats of each other.
      spread = (
          _median_total_ms(runs['demo_cold'])
          / _median_total_ms(runs['demo_warm'])
          - 1
      ) * 100
      self.assertEqual(f'{spread:.1f} %', demo['repeat spread'])
      self.assertEqual('70.000', table['torch trt_fp16 [ga]']['init cold s'])
      self.assertEqual('-', table['torch trt_fp16 [ga]']['init warm s'])
      self.assertEqual('-', table['torch eager [ga]']['init cold s'])
      self.assertEqual('single run', table['torch eager [ga]']['repeat spread'])

  def test_no_eager_row(self):
    self.add_run(mode='trt_demo', cache_state='cold')
    self.add_run(backend='litert', mode='npu', cache_state='cold')
    text = self.report_text()
    table = self.headline(text, 256, 256)
    for row in table.values():
      self.assertEqual(
          'n/a (no eager row)', row['speedup vs eager (end to end)']
      )
      self.assertEqual(
          'n/a (no eager row)', row['speedup vs eager (denoise step)']
      )
    self.assertIn('torch trt_demo [ga]: n/a (no eager row).', text)

  def test_eager_baseline_prefers_the_same_environment(self):
    self.add_run(mode='eager', env_name='ga', image_ms=1000)
    self.add_run(mode='eager', env_name='ea', image_ms=2000)
    demo_ea = self.add_run(
        mode='trt_demo', env_name='ea', cache_state='cold', image_ms=500
    )
    table = self.headline(self.report_text(), 256, 256)
    self.assertEqual(
        f'{2004 / _median_total_ms(demo_ea):.2f}x',
        table['torch trt_demo [ea]']['speedup vs eager (end to end)'],
    )

  def test_failed_run_is_a_row_marked_failed(self):
    def fail(result):
      result['status'] = 'failed'
      result['error'] = {
          'phase': 'generate',
          'type': 'RuntimeError',
          'message': 'CUDA out of memory\nTried to allocate 2 GiB',
          'traceback': '',
      }
      result['images'] = result['images'][:5]
      result['summary'] = t2i_result.expected_summary(result)

    self.add_run(mode='eager')
    self.add_run(mode='trt_fp16', cache_state='cold', change=fail)
    text = self.report_text()
    row = self.headline(text, 256, 256)['torch trt_fp16 [ga]']
    self.assertEqual('FAILED: CUDA out of memory', row['status'])
    self.assertEqual('-', row['end to end s/image (median)'])
    self.assertEqual('-', row['speedup vs eager (end to end)'])
    self.assertNotIn('Tried to allocate', row['status'])
    self.assertIn('1 formal, 0 informal, 1 failed, 0 rejected', text)

  def test_message_with_a_pipe_stays_in_one_cell(self):
    def fail(result):
      result['status'] = 'failed'
      result['error'] = {
          'phase': 'init',
          'type': 'ValueError',
          'message': 'bad option: expected foo | bar',
          'traceback': '',
      }
      result['images'] = []
      result['summary'] = t2i_result.expected_summary(result)

    self.add_run(mode='eager')
    self.add_run(mode='trt_fp16', cache_state='cold', change=fail)
    text = self.report_text()
    # _parse_tables refuses a row with another number of cells than headers.
    row = self.headline(text, 256, 256)['torch trt_fp16 [ga]']
    self.assertEqual('FAILED: bad option: expected foo \\| bar', row['status'])
    table_lines = [
        line
        for line in text.split('\n## ')[1].splitlines()
        if line.startswith('| ')
    ]
    self.assertEqual(4, len(table_lines))
    columns = {len(re.split(r'(?<!\\)\|', line)) for line in table_lines}
    self.assertEqual(1, len(columns), table_lines)

  def test_shared_memory_change_prints_own_process_peak(self):
    def others_moved(result):
      result['warnings'] = ['GPU_SHARED', 'GPU_SHARED_MEMORY_CHANGED']
      result['vram']['peak_minus_idle_mib'] = 18000
      result['vram']['process_peak_mib'] = 12345
      result['vram']['others_min_mib'] = 2000
      result['vram']['others_max_mib'] = 7000

    def others_moved_unmeasured(result):
      others_moved(result)
      result['vram']['process_peak_mib'] = None

    eager = self.add_run(mode='eager', peak_minus_idle_mib=15000)
    moved = self.add_run(
        mode='trt_fp16', cache_state='warm', change=others_moved
    )
    self.add_run(
        mode='trt_demo', cache_state='warm', change=others_moved_unmeasured
    )
    text = self.report_text()

    rows = self.headline(text, 256, 256)
    column = 'peak VRAM above idle MiB'
    self.assertEqual('15000', rows['torch eager [ga]'][column])
    self.assertEqual('12345 (own process)', rows['torch trt_fp16 [ga]'][column])
    self.assertEqual('- (own process)', rows['torch trt_demo [ga]'][column])
    self.assertIn('`(own process)`: other processes on the GPU moved', text)
    self.assertNotIn('18000', text.split('\n## ')[1])

    headline_entries = [
        entry
        for entry in self.ledger()['entries']
        if 'VRAM' in entry['column'] and 'text length' in entry['section']
    ]
    self.assertEqual(
        [
            (
                'peak VRAM above idle MiB',
                eager['_path'],
                '/vram/peak_minus_idle_mib',
                15000,
            ),
            (
                'peak VRAM of own process MiB',
                moved['_path'],
                '/vram/process_peak_mib',
                12345,
            ),
        ],
        sorted(
            (
                entry['column'],
                entry['sources'][0]['path'],
                entry['sources'][0]['pointer'],
                entry['value'],
            )
            for entry in headline_entries
        ),
    )

    vram = {row['configuration']: row for row in _parse_tables(text)['VRAM']}
    moved_row = next(row for name, row in vram.items() if 'trt_fp16' in name)
    for name in (
        'peak above idle MiB',
        'init above idle MiB',
        'generate above idle MiB',
    ):
      self.assertEqual('not trustworthy', moved_row[name])
    self.assertEqual('12345', moved_row['own process peak MiB'])
    self.assertEqual('2000', moved_row['others min MiB'])
    self.assertEqual('7000', moved_row['others max MiB'])
    eager_row = next(row for name, row in vram.items() if 'eager' in name)
    self.assertEqual('15000', eager_row['peak above idle MiB'])
    self.assertNotIn('18000', text)

  def test_no_own_process_note_without_the_warning(self):
    self.add_run(mode='eager')
    text = self.report_text()
    self.assertNotIn('(own process)', text)
    self.assertNotIn('not trustworthy', text)

  def test_informal_run_is_absent_unless_included(self):
    self.add_run(mode='eager')
    informal = self.add_run(
        mode='trt_fp16',
        cache_state='cold',
        num_warmup=0,
        num_timed=1,
        image_ms=500,
    )
    text = self.report_text()
    self.assertNotIn('torch trt_fp16 [ga]', self.headline(text, 256, 256))
    self.assertIn(
        'Not shown: `torch-trt_fp16-flux2-klein-4b-256x256-t256-ga` has only'
        ' informal runs (NUM_WARMUP_LT_2, NUM_TIMED_LT_10).',
        text,
    )
    self.assertIn('1 formal, 1 informal, 0 failed', text)

    text = self.report_text('--include_informal')
    row = self.headline(text, 256, 256)['torch trt_fp16 [ga]']
    self.assertEqual(
        f'{_median_total_ms(informal) / 1000:.3f}',
        row['end to end s/image (median)'],
    )
    self.assertEqual('1', row['n'])
    self.assertEqual(
        'informal (NUM_WARMUP_LT_2, NUM_TIMED_LT_10)', row['status']
    )

  def test_older_failed_run_is_superseded_and_older_formal_run_is_a_repeat(
      self,
  ):
    def fail(result):
      result['status'] = 'failed'
      result['error'] = t2i_result.error_record('init', RuntimeError('no GPU'))
      result['images'] = []
      result['summary'] = t2i_result.expected_summary(result)

    failed = self.add_run(mode='eager', change=fail)
    first = self.add_run(mode='eager', image_ms=1000)
    second = self.add_run(mode='eager', image_ms=1010)
    self.assertEqual(first['run']['config_id'], failed['run']['config_id'])
    text = self.report_text()
    row = self.headline(text, 256, 256)['torch eager [ga]']
    # The latest formal run provides the numbers.
    self.assertEqual(
        f'{_median_total_ms(second) / 1000:.3f}',
        row['end to end s/image (median)'],
    )
    self.assertEqual('ok', row['status'])
    self.assertIn(
        'Failed run, superseded by a later successful run:'
        f' `{failed["run"]["config_id"]}` (`{failed["_path"]}`): init: no GPU',
        text,
    )
    repeats = _parse_tables(text)['Repeats']
    self.assertEqual(
        [
            (f'`{first["_path"]}`', 'repeat'),
            (f'`{second["_path"]}`', 'numbers of the row'),
        ],
        [(row['file'], row['role']) for row in repeats],
    )

  def test_invalid_file_is_rejected_and_attempts_are_ignored(self):
    good = self.add_run(mode='eager')

    def spoil(result):
      result['summary']['e2e_ms']['median'] += 1

    bad = self.add_run(mode='trt_fp16', cache_state='cold', change=spoil)
    broken_path = os.path.join(self.runs_dir, 'broken', 'result.json')
    os.makedirs(os.path.dirname(broken_path))
    with open(broken_path, 'w') as f:
      f.write('{not json')
    # An archived attempt inside a run directory.
    attempt_dir = os.path.join(
        os.path.dirname(good['_path']), 'attempts', 'attempt_001'
    )
    os.makedirs(attempt_dir)
    t2i_result.write_json_atomic(
        os.path.join(attempt_dir, 'result.json'),
        t2i_testing.make_result(mode='trt_demo', cache_state='cold'),
    )
    text = self.report_text()
    self.assertIn('1 formal, 0 informal, 0 failed, 2 rejected', text)
    rejected = text.split('## Rejected inputs')[1].split('## ')[0]
    self.assertIn(f'`{bad["_path"]}`', rejected)
    self.assertIn('summary differs', rejected)
    self.assertIn(f'`{broken_path}`', rejected)
    self.assertIn('not valid JSON', rejected)
    self.assertNotIn('attempt_001', text)
    self.assertNotIn('trt_demo [ga]', text)
    self.assertEqual(['torch eager [ga]'], list(self.headline(text, 256, 256)))

  def test_different_gpus_and_models_get_their_own_tables(self):
    # X27
    self.add_run(mode='eager', image_ms=1000)
    other = self.add_run(mode='eager', gpu_name='Other GPU', image_ms=2000)
    self.add_run(
        mode='eager',
        model='flux3-image-klein',
        steps=16,
        max_sequence_length=80,
        guidance_scale=None,
    )
    text = self.report_text()
    # The same configuration id on another GPU is another row, not a repeat.
    other_rows = _parse_tables(text)[
        'Other GPU, flux2-klein-4b, 256x256, text length 256'
    ]
    self.assertEqual(1, len(other_rows))
    self.assertEqual(
        f'{_median_total_ms(other) / 1000:.3f}',
        other_rows[0]['end to end s/image (median)'],
    )
    self.assertEqual('single run', other_rows[0]['repeat spread'])
    self.assertEqual(
        'single run',
        self.headline(text, 256, 256)['torch eager [ga]']['repeat spread'],
    )
    flux3_rows = _parse_tables(text)[
        'Fake GPU 9000, flux3-image-klein, 256x256, text length 80'
    ]
    self.assertEqual(1, len(flux3_rows))
    self.assertEqual('ok', flux3_rows[0]['status'])
    self.assertEqual(
        [
            '## Fake GPU 9000, flux2-klein-4b, 256x256, text length 256',
            '## Fake GPU 9000, flux3-image-klein, 256x256, text length 80',
            '## Other GPU, flux2-klein-4b, 256x256, text length 256',
        ],
        [
            line
            for line in text.splitlines()
            if line.startswith('## ')
            and '256x256' in line
            and 'settings' not in line
        ],
    )


class RepeatabilityTest(ReportTestCase):

  def _two_runs(
      self, second_ms: float
  ) -> tuple[str, dict[str, Any], dict[str, Any]]:
    self.add_run(mode='eager', image_ms=3000)
    self.add_run(mode='eager', image_ms=3000)
    first = self.add_run(mode='trt_fp16', cache_state='cold', image_ms=1000)
    second = self.add_run(
        mode='trt_fp16', cache_state='warm', image_ms=second_ms
    )
    return self.report_text(), first, second

  def test_two_runs_within_the_limit(self):
    text, first, second = self._two_runs(1024)
    spread = (_median_total_ms(second) / _median_total_ms(first) - 1) * 100
    self.assertLess(spread, 3.0)
    row = self.headline(text, 256, 256)['torch trt_fp16 [ga]']
    self.assertEqual(f'{spread:.1f} %', row['repeat spread'])
    self.assertEqual('ok', row['status'])
    claim = text.split('## Claim and reference')[1].split('\n## ')[0]
    self.assertRegex(
        claim, r'torch trt_fp16 \[ga\]: \d+\.\d\dx end to end, \d+\.\d\dx per'
    )
    self.assertNotIn('left out', claim)
    self.assertEqual(
        '0.0 %',
        self.headline(text, 256, 256)['torch eager [ga]']['repeat spread'],
    )

  def test_two_runs_beyond_the_limit_are_unstable(self):
    text, first, second = self._two_runs(1055)
    spread = (_median_total_ms(second) / _median_total_ms(first) - 1) * 100
    self.assertGreater(spread, 3.0)
    row = self.headline(text, 256, 256)['torch trt_fp16 [ga]']
    self.assertEqual(f'{spread:.1f} %', row['repeat spread'])
    self.assertEqual('UNSTABLE', row['status'])
    claim = text.split('## Claim and reference')[1].split('\n## ')[0]
    self.assertIn('torch trt_fp16 [ga]: left out, UNSTABLE', claim)
    self.assertNotRegex(claim, r'trt_fp16 \[ga\]: \d')

  def test_unstable_eager_baseline_keeps_its_rows_out_of_the_claim(self):
    self.add_run(mode='eager', image_ms=3000)
    self.add_run(mode='eager', image_ms=3400)
    self.add_run(mode='trt_fp16', cache_state='cold', image_ms=1000)
    self.add_run(mode='trt_fp16', cache_state='warm', image_ms=1001)
    text = self.report_text()
    claim = text.split('## Claim and reference')[1].split('\n## ')[0]
    self.assertIn(
        'torch trt_fp16 [ga]: left out, UNSTABLE (torch eager [ga];', claim
    )

  def test_single_formal_run(self):
    self.add_run(mode='eager')
    self.add_run(mode='trt_fp16', cache_state='cold', image_ms=400)
    text = self.report_text()
    table = self.headline(text, 256, 256)
    self.assertEqual(
        'single run', table['torch trt_fp16 [ga]']['repeat spread']
    )
    self.assertEqual('ok', table['torch trt_fp16 [ga]']['status'])
    claim = text.split('## Claim and reference')[1].split('\n## ')[0]
    self.assertIn('(single run: torch trt_fp16 [ga], torch eager [ga])', claim)


class LedgerTest(ReportTestCase):

  def _full_report(self) -> str:
    runs = self.add_matrix(256, 256, 1.0)
    self.add_run(mode='eager', image_ms=1003)
    compare = self.add_compare(runs['demo_warm'], runs['eager'])
    self.add_compare(
        runs['fp16'],
        runs['eager'],
        psnr=(None, None),
        ssim=(1.0, 1.0),
        n_identical=10,
    )
    return self.report_text('--compare', os.path.dirname(compare))

  def test_every_entry_recomputes_and_its_text_is_in_the_report(self):
    text = self._full_report()
    ledger = self.ledger()
    self.assertEqual('t2i-bench-ledger/1', ledger['schema'])
    self.assertGreater(len(ledger['entries']), 100)
    formulas = set()
    for entry in ledger['entries']:
      self.assertEqual(
          {'section', 'row', 'column', 'text', 'value', 'sources', 'formula'},
          set(entry) - {'fields', 'params'},
      )
      self.assertIn(entry['text'], text)
      formulas.add(entry['formula'])
      if entry['formula'] == 'quoted':
        continue
      self.assertAlmostEqual(
          _recompute(entry), entry['value'], places=9, msg=str(entry)
      )
    self.assertEqual(
        {
            'identity',
            'ms_to_s',
            'ratio',
            'spread_pct',
            'sum_median_ms_to_s',
            'ms_to_target',
            'quoted',
        },
        formulas,
    )
    self.assertEqual(formulas | {'delta'}, set(ledger['formulas']))

  def test_every_numeric_cell_of_every_table_is_in_the_ledger(self):
    text = self._full_report()
    by_section: dict[str, set[str]] = {}
    for entry in self.ledger()['entries']:
      by_section.setdefault(entry['section'], set()).add(entry['text'])
    checked = 0
    for section, rows in _parse_tables(text).items():
      for row in rows:
        for column, cell in row.items():
          if column in _TEXT_COLUMNS or section in ('Software', 'Sources'):
            continue
          for token in re.split(r', | - ', cell):
            if token in _NOT_NUMBERS:
              continue
            if not _NUMBER.match(token):
              # Labels of the settings tables: text, not a number.
              self.assertTrue(
                  section.startswith('Fair-comparison'), (section, cell)
              )
              continue
            self.assertIn(token, by_section.get(section, ()), (section, row))
            checked += 1
    self.assertGreater(checked, 100)

  def test_quoted_figures_are_the_ones_of_the_readme(self):
    self._full_report()
    quoted = {
        entry['column']: entry
        for entry in self.ledger()['entries']
        if entry['formula'] == 'quoted'
    }
    self.assertEqual(
        {
            'end to end per image': 0.61,
            'device memory after generation': 13.81,
            'torch.export': 2.18,
            'torch_tensorrt.dynamo.compile': 34.53,
            'JIT plus first execution, cold': 4.04,
            'JIT plus first execution, warm': 0.30,
        },
        {column: entry['value'] for column, entry in quoted.items()},
    )
    for entry in quoted.values():
      self.assertEqual(
          [{
              'path': 'TensorRT-RTX demo/flux2/README.md at commit cbffacf0',
              'pointer': None,
          }],
          entry['sources'],
      )

  def test_ledger_path_can_be_given(self):
    self.add_run(mode='eager')
    ledger_path = os.path.join(self.tmp, 'elsewhere', 'numbers.json')
    os.makedirs(os.path.dirname(ledger_path))
    status, stdout, stderr = self.run_report('--ledger', ledger_path)
    self.assertEqual(0, status, stderr)
    self.assertEqual(f'REPORT {self.out}\nLEDGER {ledger_path}\n', stdout)
    self.assertTrue(os.path.isfile(ledger_path))
    self.assertFalse(os.path.exists(os.path.splitext(self.out)[0] + '.json'))

  def test_torch_rows_get_end_to_end_plus_image_conversion(self):
    runs = self.add_matrix(256, 256, 1.0)
    text = self.report_text()
    rows = {
        row['configuration']: row
        for row in _parse_tables(text)['Claim and reference']
    }
    self.assertEqual(
        ['torch eager [ga]', 'torch trt_demo [ga]', 'torch trt_fp16 [ga]'],
        sorted(rows),
    )
    expected = statistics.median(
        image['total_ms'] + image['postprocess_ms']
        for image in runs['eager']['images']
        if image['kind'] == 'timed'
    )
    self.assertEqual(
        f'{expected / 1000:.3f}',
        rows['torch eager [ga]'][
            'end to end plus image conversion s/image (median)'
        ],
    )


class SectionsTest(ReportTestCase):

  def test_settings_table_has_no_empty_cell_and_prints_unknown(self):
    def label(result):
      result['config']['precision'].update(
          text_encoder='bf16', transformer='fp8+bf16', vae='bf16'
      )
      result['config']['settings'].update({
          'engine_cache': False,
          'runtime_cache': True,
          'weight_streaming_budget': 'disabled',
          'cuda_graphs': None,
          'torchtrt_compile_options': {'immutable_weights': True},
          'extra_number': 7,
          'fraction': 0.5,
      })

    self.add_run(mode='eager')
    self.add_run(mode='trt_demo', cache_state='cold', change=label)
    self.add_run(backend='litert', mode='npu', cache_state='cold')
    text = self.report_text()
    title = (
        f'Fair-comparison settings: {_GPU}, flux2-klein-4b, 256x256, text'
        ' length 256'
    )
    rows = {row['setting']: row for row in _parse_tables(text)[title]}
    for name in (
        'precision.text_encoder',
        'precision.transformer',
        'precision.vae',
        'accelerator.text_encoder',
        'accelerator.transformer',
        'accelerator.vae',
        'settings.engine_cache',
        'settings.runtime_cache',
        'settings.cuda_graphs',
        'settings.dtype',
        'max_sequence_length',
        'steps',
        'guidance_scale',
        'TensorRT-RTX version',
        'torch version',
    ):
      self.assertIn(name, rows)
    for name, row in rows.items():
      self.assertEqual(4, len(row), name)
      for column, cell in row.items():
        self.assertNotEqual('', cell.strip(), (name, column))
    demo = 'torch trt_demo [ga]'
    litert = 'litert npu [ga]'
    self.assertEqual('fp8+bf16', rows['precision.transformer'][demo])
    self.assertEqual('unknown', rows['precision.transformer'][litert])
    self.assertEqual('unknown', rows['accelerator.vae'][litert])
    self.assertEqual('off', rows['settings.engine_cache'][demo])
    self.assertEqual('on', rows['settings.runtime_cache'][demo])
    self.assertEqual('n/a', rows['settings.cuda_graphs'][demo])
    self.assertEqual('disabled', rows['settings.weight_streaming_budget'][demo])
    self.assertEqual(
        '{"immutable_weights": true}',
        rows['settings.torchtrt_compile_options'][demo],
    )
    # A setting only one configuration has is n/a for the others.
    self.assertEqual('n/a', rows['settings.torchtrt_compile_options'][litert])
    self.assertEqual('7', rows['settings.extra_number'][demo])
    self.assertEqual('0.500', rows['settings.fraction'][demo])
    self.assertEqual('256', rows['max_sequence_length'][litert])
    self.assertEqual('4', rows['steps'][litert])
    self.assertEqual('1.000', rows['guidance_scale'][litert])

  def test_tensorrt_and_torch_versions(self):
    def torch_packages(result):
      result['config']['accelerator']['transformer'] = 'torch-tensorrt-rtx'
      result['software']['packages'] = {
          'torch': '2.14.1+cu126',
          'tensorrt-rtx': None,
          'tensorrt-rtx-cu12': '1.6.1.120',
      }

    def runner_version(result):
      result['software']['runner'] = {
          'tensorrt_rtx': {'runtime_version': '1.8.1.40'}
      }

    self.add_run(mode='trt_demo', cache_state='cold', change=torch_packages)
    self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=runner_version
    )
    text = self.report_text()
    title = (
        f'Fair-comparison settings: {_GPU}, flux2-klein-4b, 256x256, text'
        ' length 256'
    )
    rows = {row['setting']: row for row in _parse_tables(text)[title]}
    self.assertEqual(
        '1.6.1.120 (tensorrt-rtx-cu12)',
        rows['TensorRT-RTX version']['torch trt_demo [ga]'],
    )
    self.assertEqual(
        '1.8.1.40', rows['TensorRT-RTX version']['litert npu [ga]']
    )
    self.assertEqual(
        '2.14.1+cu126', rows['torch version']['torch trt_demo [ga]']
    )
    self.assertEqual('n/a', rows['torch version']['litert npu [ga]'])
    self.assertIn(
        'rows use different TensorRT-RTX versions: 1.6.1.120'
        ' (tensorrt-rtx-cu12), 1.8.1.40.',
        text,
    )

  def test_claim_text_and_source_and_the_nvidia_block(self):
    self.add_run(mode='eager')
    default = self.report_text()
    self.assertIn(
        'Claim (task owner): the 2 to 3 times speedup over PyTorch eager'
        ' that the owner cited for torch-tensorrt-rtx.',
        default,
    )
    for text in (
        default,
        self.report_text(
            '--claim_text',
            'a claim with "quotes" & 3x numbers',
            '--claim_source',
            'someone, somewhere',
        ),
    ):
      self.assertIn('context only, different GPU', text)
      self.assertIn('- end to end per image: 0.61 s', text)
      self.assertIn('- device memory after generation: 13.81 GiB', text)
      self.assertIn('"up to 5x compared to eager execution"', text)
      self.assertIn('ce53267382155bcfe82f99b37b48771cb7982454', text)
      self.assertNotIn('http', text)
    self.assertIn(
        'Claim (someone, somewhere): a claim with "quotes" & 3x numbers.', text
    )

  def test_compare_files_fill_the_agreement_columns(self):
    runs = self.add_matrix(256, 256, 1.0)
    without = self.headline(self.report_text(), 256, 256)
    for row in without.values():
      self.assertEqual('-', row['PSNR vs eager dB (median, min)'])
      self.assertEqual('-', row['SSIM vs eager (median, min)'])
    compare = self.add_compare(runs['demo_warm'], runs['eager'])
    self.add_compare(
        runs['fp16'],
        runs['eager'],
        psnr=(None, None),
        ssim=(1.0, 1.0),
        n_identical=10,
    )
    text = self.report_text('--compare', os.path.dirname(compare))
    table = self.headline(text, 256, 256)
    demo = table['torch trt_demo [ga]']
    self.assertEqual('31.25, 28.50', demo['PSNR vs eager dB (median, min)'])
    self.assertEqual('0.9512, 0.9004', demo['SSIM vs eager (median, min)'])
    fp16 = table['torch trt_fp16 [ga]']
    self.assertEqual('identical', fp16['PSNR vs eager dB (median, min)'])
    self.assertEqual('1.0000, 1.0000', fp16['SSIM vs eager (median, min)'])
    self.assertEqual(
        '-', table['litert npu [ga]']['SSIM vs eager (median, min)']
    )
    agreement = _parse_tables(text)['Image agreement']
    self.assertEqual(2, len(agreement))
    self.assertEqual({'10'}, {row['pairs'] for row in agreement})
    # A single compare file can also be named directly.
    text = self.report_text('--compare', compare)
    self.assertEqual(1, len(_parse_tables(text)['Image agreement']))

  def test_same_inputs_give_the_same_report(self):
    runs = self.add_matrix(256, 256, 1.0)
    compare = self.add_compare(runs['demo_warm'], runs['eager'])
    first = self.report_text('--compare', compare)
    first_ledger = self.ledger()
    second = self.report_text('--compare', compare)
    second_ledger = self.ledger()

    def stable(text: str) -> list[str]:
      return [l for l in text.splitlines() if not l.startswith('Generated: ')]

    self.assertEqual(stable(first), stable(second))
    self.assertEqual(len(first.splitlines()), len(stable(first)) + 1)
    self.assertEqual(first_ledger['entries'], second_ledger['entries'])

  def test_warnings_and_input_mismatches_are_caveats(self):
    def warn(result):
      result['warnings'] = ['GPU_SHARED', 'RUNTIME_CACHE_NOT_SAVED']

    def other_latents(result):
      result['inputs']['latents']['sha256'] = 'f' * 64

    self.add_run(mode='eager', change=warn)
    self.add_run(mode='trt_fp16', cache_state='cold', change=other_latents)
    text = self.report_text()
    caveats = text.split('## Caveats')[1].split('\n## ')[0]
    self.assertIn('GPU_SHARED, RUNTIME_CACHE_NOT_SAVED', caveats)
    self.assertIn('rows were generated from different latents files', caveats)
    self.assertIn('D1', caveats)
    self.assertIn('D4', caveats)
    self.assertIn('D5', caveats)

  def test_environment_reports(self):
    self.add_run(mode='eager')
    path = os.path.join(self.tmp, 'env ea', 't2i_env.json')
    os.makedirs(os.path.dirname(path))
    with open(path, 'w') as f:
      json.dump(
          {
              'schema': 't2i-env-report/1',
              'env_name': 'ea',
              'verdict': {
                  'eager_usable': True,
                  'trt_usable': False,
                  'failures': ['trt_smoke', 'torch_tensorrt'],
              },
          },
          f,
      )
    text = self.report_text('--env_reports', os.path.dirname(path))
    (row,) = _parse_tables(text)['Environments']
    self.assertEqual('ea', row['environment'])
    self.assertEqual('yes', row['eager usable'])
    self.assertEqual('no', row['trt usable'])
    self.assertEqual('trt_smoke; torch_tensorrt', row['failed probes'])

  def test_software_table_identifies_the_benchmark_files(self):
    def older_copy(result):
      result['software']['bench_files'] = {
          'bench_torch.py': 'ef' * 32,
          'prompts.txt': 'cd' * 32,
      }

    def before_the_record(result):
      del result['software']['bench_files']

    current = self.add_run(mode='eager')
    self.add_run(mode='trt_fp16', cache_state='cold', change=older_copy)
    self.add_run(mode='trt_fp16', cache_state='warm')
    self.add_run(mode='trt_demo', cache_state='warm', change=before_the_record)
    text = self.report_text()

    def expected_id(files: dict[str, str]) -> str:
      canonical = json.dumps(sorted(files.items()), separators=(',', ':'))
      return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    current_id = expected_id(current['software']['bench_files'])
    older_id = expected_id(
        {'bench_torch.py': 'ef' * 32, 'prompts.txt': 'cd' * 32}
    )
    self.assertNotEqual(current_id, older_id)
    rows = {
        row['configuration']: row['benchmark files']
        for row in _parse_tables(text)['Software']
    }
    by_mode = {
        mode: next(cell for name, cell in rows.items() if f'-{mode}-' in name)
        for mode in ('eager', 'trt_fp16', 'trt_demo')
    }
    self.assertEqual(f'`{current_id}`', by_mode['eager'])
    # The cold run and the warm run of one row came from different copies.
    self.assertEqual(
        ', '.join(f'`{version}`' for version in sorted([current_id, older_id])),
        by_mode['trt_fp16'],
    )
    self.assertEqual('`not recorded`', by_mode['trt_demo'])
    caveats = text.split('## Caveats')[1].split('\n## ')[0]
    self.assertIn(
        'The runs were made with different copies of the benchmark files',
        caveats,
    )
    self.assertIn(f'`{current_id}` (2 runs)', caveats)
    self.assertIn(f'`{older_id}` (1 run)', caveats)
    self.assertIn('`not recorded` (1 run)', caveats)

  def test_one_copy_of_the_benchmark_files_is_no_caveat(self):
    self.add_run(mode='eager')
    self.add_run(mode='trt_fp16', cache_state='warm')
    text = self.report_text()
    self.assertNotIn('different copies of the benchmark files', text)

  def test_sources_list_every_input_with_its_sha256(self):
    runs = self.add_matrix(256, 256, 1.0)
    compare = self.add_compare(runs['demo_warm'], runs['eager'])
    text = self.report_text('--compare', compare)
    sources = {
        row['file']: row['sha256'] for row in _parse_tables(text)['Sources']
    }
    expected = [run['_path'] for run in runs.values()] + [compare]
    self.assertCountEqual([f'`{path}`' for path in expected], sources)
    for path in expected:
      with open(path, 'rb') as f:
        self.assertEqual(
            hashlib.sha256(f.read()).hexdigest(), sources[f'`{path}`']
        )

  def test_flux2_and_flux3_tables_settings_caveats_and_ledger(self):
    # X24
    self.add_matrix(256, 256, 1.0)
    f3_common = dict(
        model='flux3-image-klein',
        height=256,
        max_sequence_length=80,
        steps=16,
        guidance_scale=None,
        env_name='f3',
    )
    self.add_run(mode='eager', image_ms=1000, **f3_common)
    f3_eager = self.add_run(mode='eager', image_ms=1004, **f3_common)
    self.add_run(mode='eager_fp8', image_ms=700, **f3_common)
    f3_fp8 = self.add_run(mode='eager_fp8', image_ms=702, **f3_common)
    self.add_run(
        mode='trt_fp16',
        cache_state='cold',
        image_ms=505,
        init_ms=80000,
        **f3_common,
    )
    f3_trt = self.add_run(
        mode='trt_fp16',
        cache_state='warm',
        image_ms=500,
        init_ms=20000,
        **f3_common,
    )
    text = self.report_text()
    tables = _parse_tables(text)

    f2_title = f'{_GPU}, flux2-klein-4b, 256x256, text length 256'
    f3_title = f'{_GPU}, flux3-image-klein, 256x256, text length 80'
    self.assertIn(f2_title, tables)
    self.assertIn(f3_title, tables)

    f3_rows = {row['configuration']: row for row in tables[f3_title]}
    self.assertEqual(
        [
            'torch eager [f3]',
            'torch eager_fp8 [f3]',
            'torch trt_fp16 [f3]',
        ],
        sorted(f3_rows),
    )
    eager_e2e = _median_total_ms(f3_eager)
    eager_step = _median_step_ms(f3_eager)
    for label, run in (
        ('torch eager [f3]', f3_eager),
        ('torch eager_fp8 [f3]', f3_fp8),
        ('torch trt_fp16 [f3]', f3_trt),
    ):
      row = f3_rows[label]
      self.assertEqual('ok', row['status'], label)
      self.assertEqual(
          f'{eager_e2e / _median_total_ms(run):.2f}x',
          row['speedup vs eager (end to end)'],
          label,
      )
      self.assertEqual(
          f'{eager_step / _median_step_ms(run):.2f}x',
          row['speedup vs eager (denoise step)'],
          label,
      )

    # Settings tables have steps and guidance_scale (n/a for FLUX.3).
    f2_settings = {
        row['setting']: row
        for row in tables[f'Fair-comparison settings: {f2_title}']
    }
    f3_settings = {
        row['setting']: row
        for row in tables[f'Fair-comparison settings: {f3_title}']
    }
    self.assertEqual('4', f2_settings['steps']['torch eager [ga]'])
    self.assertEqual('1.000', f2_settings['guidance_scale']['torch eager [ga]'])
    self.assertEqual('16', f3_settings['steps']['torch eager [f3]'])
    self.assertEqual('n/a', f3_settings['guidance_scale']['torch eager [f3]'])

    # All six FLUX.3 caveats appear, plus FLUX.2 labels on README/fixed caveats.
    self.assertIn('RTX 5090 (32 GiB), FLUX.2 klein 4B,', text)
    self.assertIn('FLUX.2 klein: `eager` runs', text)
    self.assertIn("FLUX.2 klein: deviations from NVIDIA's demo", text)
    self.assertEqual(6, len(report._FLUX3_CAVEATS))
    for caveat in report._FLUX3_CAVEATS:
      self.assertIn(caveat, text)

    # Every ledger entry recomputes and appears in the report.
    for entry in self.ledger()['entries']:
      self.assertIn(entry['text'], text)
      if entry['formula'] != 'quoted':
        self.assertAlmostEqual(
            _recompute(entry), entry['value'], places=9, msg=str(entry)
        )

  def test_flux2_only_report_has_no_flux3_caveats(self):
    # X25
    self.add_matrix(256, 256, 1.0)
    text = self.report_text()
    for caveat in report._FLUX3_CAVEATS:
      self.assertNotIn(caveat, text)

  def test_different_step_counts_in_one_group_is_a_caveat(self):
    # X26
    self.add_run(
        mode='eager',
        model='flux3-image-klein',
        height=256,
        max_sequence_length=80,
        steps=16,
        guidance_scale=None,
    )
    self.add_run(
        mode='eager_fp8',
        model='flux3-image-klein',
        height=256,
        max_sequence_length=80,
        steps=4,
        guidance_scale=None,
    )
    expected = (
        f'- {_GPU}, flux3-image-klein, 256x256, text length 80: rows use'
        ' different step counts: 4, 16; their per-image times are not'
        ' comparable.'
    )
    self.assertIn(expected, self.report_text())
    self.assertIn(expected, self.report_text('--include_informal'))


class ImageMismatchTest(ReportTestCase):

  def _claim_section(self, text: str) -> str:
    return text.split('## Claim and reference')[1].split('\n## ')[0]

  def _caveats_section(self, text: str) -> str:
    return text.split('## Caveats')[1].split('\n## ')[0]

  def _assert_ledger_recomputes(self, text: str) -> None:
    for entry in self.ledger()['entries']:
      self.assertIn(entry['text'], text)
      if entry['formula'] != 'quoted':
        self.assertAlmostEqual(
            _recompute(entry), entry['value'], places=9, msg=str(entry)
        )

  def test_low_ssim_marks_row_image_mismatch_and_omits_speedups(self):
    # G1
    eager = self.add_run(mode='eager', image_ms=1000)
    self.add_run(mode='eager', image_ms=1004)
    bad = self.add_run(
        mode='trt_demo',
        variant='enginecache',
        cache_state='warm',
        image_ms=500,
    )
    good = self.add_run(mode='trt_fp16', cache_state='warm', image_ms=800)
    compare_bad = self.add_compare(
        bad, eager, psnr=(9.10, 7.31), ssim=(0.12, 0.05)
    )
    self.add_compare(good, eager, psnr=(33.43, 25.39), ssim=(0.9776, 0.9302))
    text = self.report_text('--compare', os.path.dirname(compare_bad))

    table = self.headline(text, 256, 256)
    bad_row = table['torch trt_demo enginecache [ga]']
    self.assertEqual('IMAGE MISMATCH', bad_row['status'])
    self.assertEqual(
        'n/a (image mismatch)', bad_row['speedup vs eager (end to end)']
    )
    self.assertEqual(
        'n/a (image mismatch)', bad_row['speedup vs eager (denoise step)']
    )
    self.assertEqual(
        f'{_median_total_ms(bad) / 1000:.3f}',
        bad_row['end to end s/image (median)'],
    )
    self.assertEqual('9.10, 7.31', bad_row['PSNR vs eager dB (median, min)'])
    self.assertEqual('0.1200, 0.0500', bad_row['SSIM vs eager (median, min)'])

    claim = self._claim_section(text)
    self.assertIn(
        f'- {_GPU}, flux2-klein-4b, 256x256, text length 256: torch trt_demo'
        ' enginecache [ga]: left out, IMAGE MISMATCH (median SSIM against the'
        " eager row below 0.30; its images are not the benchmark's images).",
        claim,
    )
    self.assertNotRegex(claim, r'trt_demo enginecache \[ga\]: \d')
    conv_configs = [
        row['configuration']
        for row in _parse_tables(text)['Claim and reference']
    ]
    self.assertNotIn('torch trt_demo enginecache [ga]', conv_configs)
    self.assertIn('torch eager [ga]', conv_configs)
    self.assertIn('torch trt_fp16 [ga]', conv_configs)

    caveats = self._caveats_section(text)
    self.assertIn(
        f'- {_GPU}, flux2-klein-4b, 256x256, text length 256: `torch trt_demo'
        ' enginecache [ga]` is IMAGE MISMATCH: its images do not match the'
        " eager row's (median SSIM below 0.30; the values are in the headline"
        " table). Its timings are not results for the benchmark's images, so"
        ' it has no speedup and is left out of the claim section.',
        caveats,
    )

    self._assert_ledger_recomputes(text)
    bad_speedup_entries = [
        entry
        for entry in self.ledger()['entries']
        if 'enginecache' in entry['row'] and 'speedup' in entry['column']
    ]
    self.assertEqual([], bad_speedup_entries)

  def test_ssim_threshold_boundary(self):
    # G2
    eager = self.add_run(mode='eager', image_ms=1000)
    self.add_run(mode='eager', image_ms=1002)
    at_limit = self.add_run(
        mode='trt_demo', variant='atlimit', cache_state='warm', image_ms=500
    )
    below_limit = self.add_run(
        mode='trt_demo', variant='below', cache_state='warm', image_ms=500
    )
    compare = self.add_compare(
        at_limit, eager, psnr=(18.0, 15.0), ssim=(0.3, 0.25)
    )
    self.add_compare(below_limit, eager, psnr=(17.9, 15.0), ssim=(0.2999, 0.25))
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text, 256, 256)
    ok_row = table['torch trt_demo atlimit [ga]']
    self.assertEqual('ok', ok_row['status'])
    self.assertRegex(ok_row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$')
    self.assertRegex(ok_row['speedup vs eager (denoise step)'], r'^\d+\.\d\dx$')

    bad_row = table['torch trt_demo below [ga]']
    self.assertEqual('IMAGE MISMATCH', bad_row['status'])
    self.assertEqual(
        'n/a (image mismatch)', bad_row['speedup vs eager (end to end)']
    )
    self.assertEqual(
        'n/a (image mismatch)', bad_row['speedup vs eager (denoise step)']
    )

    conv_configs = [
        row['configuration']
        for row in _parse_tables(text)['Claim and reference']
    ]
    self.assertIn('torch trt_demo atlimit [ga]', conv_configs)
    self.assertNotIn('torch trt_demo below [ga]', conv_configs)
    self._assert_ledger_recomputes(text)

  def test_unchanged_for_uncompared_identical_and_eager_rows(self):
    # G3
    eager = self.add_run(mode='eager', image_ms=1000)
    self.add_run(mode='eager', image_ms=1002)
    uncompared = self.add_run(mode='trt_demo', cache_state='warm', image_ms=500)
    identical = self.add_run(mode='trt_fp16', cache_state='warm', image_ms=800)
    # Even a low-SSIM compare targeting the eager row itself never flags eager.
    compare = self.add_compare(
        identical,
        eager,
        psnr=(None, None),
        ssim=(1.0, 1.0),
        n_identical=10,
    )
    self.add_compare(eager, eager, psnr=(8.0, 7.0), ssim=(0.1, 0.05))
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text, 256, 256)
    for label in (
        'torch eager [ga]',
        'torch trt_demo [ga]',
        'torch trt_fp16 [ga]',
    ):
      row = table[label]
      self.assertEqual('ok', row['status'], label)
      self.assertRegex(
          row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$', label
      )
      self.assertRegex(
          row['speedup vs eager (denoise step)'], r'^\d+\.\d\dx$', label
      )
    self.assertEqual(
        '-', table['torch trt_demo [ga]']['PSNR vs eager dB (median, min)']
    )
    self.assertEqual(
        '-', table['torch trt_demo [ga]']['SSIM vs eager (median, min)']
    )
    self.assertEqual(
        'identical',
        table['torch trt_fp16 [ga]']['PSNR vs eager dB (median, min)'],
    )
    self.assertEqual(
        '1.0000, 1.0000',
        table['torch trt_fp16 [ga]']['SSIM vs eager (median, min)'],
    )
    self.assertNotIn('left out, IMAGE MISMATCH', self._claim_section(text))
    self.assertNotIn('is IMAGE MISMATCH', self._caveats_section(text))
    self.assertEqual(uncompared['config']['mode'], 'trt_demo')

  def test_mismatch_takes_precedence_over_unstable_and_preserves_siblings(self):
    # G4
    eager = self.add_run(mode='eager', image_ms=1000)
    self.add_run(mode='eager', image_ms=1002)
    self.add_run(
        mode='trt_demo',
        variant='enginecache',
        cache_state='cold',
        image_ms=500,
    )
    bad_warm = self.add_run(
        mode='trt_demo',
        variant='enginecache',
        cache_state='warm',
        image_ms=600,
    )
    sibling = self.add_run(mode='trt_fp16', cache_state='warm', image_ms=800)
    self.add_run(mode='trt_fp16', cache_state='cold', image_ms=802)
    compare = self.add_compare(
        bad_warm, eager, psnr=(9.0, 7.5), ssim=(0.12, 0.05)
    )
    self.add_compare(sibling, eager, psnr=(33.0, 25.0), ssim=(0.98, 0.93))
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text, 256, 256)
    bad_row = table['torch trt_demo enginecache [ga]']
    self.assertEqual('IMAGE MISMATCH', bad_row['status'])
    self.assertEqual(
        'n/a (image mismatch)', bad_row['speedup vs eager (end to end)']
    )
    self.assertEqual(
        'n/a (image mismatch)', bad_row['speedup vs eager (denoise step)']
    )

    sibling_row = table['torch trt_fp16 [ga]']
    self.assertEqual('ok', sibling_row['status'])
    self.assertRegex(
        sibling_row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$'
    )
    self.assertRegex(
        sibling_row['speedup vs eager (denoise step)'], r'^\d+\.\d\dx$'
    )

    claim = self._claim_section(text)
    self.assertIn(
        'torch trt_demo enginecache [ga]: left out, IMAGE MISMATCH', claim
    )
    self.assertNotIn(
        'torch trt_demo enginecache [ga]: left out, UNSTABLE', claim
    )
    self.assertRegex(
        claim, r'torch trt_fp16 \[ga\]: \d+\.\d\dx end to end, \d+\.\d\dx per'
    )

  def test_fixed_caveat_present_in_every_report(self):
    # G5
    expected = (
        'Whether a row generated the right images is checked only where a'
        ' compare file against the eager row is given (compare_images.py). A'
        ' row whose median SSIM against eager is below 0.30 is marked IMAGE'
        ' MISMATCH: unrelated pictures and noise score below that value,'
        ' quantized models that follow the prompt score well above it. A dash'
        ' in the PSNR and SSIM columns means the images of that row were not'
        ' checked.'
    )
    eager = self.add_run(mode='eager', image_ms=1000)
    self.assertIn(expected, self.report_text())
    other = self.add_run(mode='trt_fp16', cache_state='warm', image_ms=800)
    compare = self.add_compare(other, eager)
    self.assertIn(expected, self.report_text('--compare', compare))


class CommandLineTest(ReportTestCase):

  def test_help_and_usage(self):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      self.assertEqual(0, report.main(['--help']))
    self.assertIn('--include_informal', stdout.getvalue())
    with contextlib.redirect_stderr(io.StringIO()):
      self.assertEqual(2, report.main(['--out', self.out]))
      self.assertEqual(
          2,
          report.main(
              ['--results', self.tmp, '--out', self.out, '--ledger', self.out]
          ),
      )

  def test_json_report_path_without_ledger_is_a_usage_error(self):
    # The default ledger path of report.json is report.json itself.
    self.add_run(mode='eager')
    self.out = os.path.join(self.tmp, 'out', 'report.json')
    status, _, stderr = self.run_report()
    self.assertEqual(2, status)
    self.assertIn('--ledger', stderr)
    self.assertFalse(os.path.exists(self.out))

    ledger = os.path.join(self.tmp, 'out', 'ledger.json')
    status, _, stderr = self.run_report('--ledger', ledger)
    self.assertEqual(0, status, stderr)
    with open(self.out, encoding='utf-8') as f:
      self.assertTrue(f.read().startswith('# '))
    with open(ledger, encoding='utf-8') as f:
      self.assertEqual('t2i-bench-ledger/1', json.load(f)['schema'])

  def test_ledger_directory_is_created(self):
    self.add_run(mode='eager')
    ledger = os.path.join(self.tmp, 'new dir', 'deeper', 'ledger.json')
    status, stdout, stderr = self.run_report('--ledger', ledger)
    self.assertEqual(0, status, stderr)
    self.assertIn(f'LEDGER {ledger}', stdout)
    self.assertTrue(os.path.isfile(self.out))
    with open(ledger, encoding='utf-8') as f:
      self.assertEqual('t2i-bench-ledger/1', json.load(f)['schema'])

  def test_unwritable_ledger_leaves_no_partial_output(self):
    self.add_run(mode='eager')
    os.makedirs(os.path.dirname(self.out))
    with open(self.out, 'w', encoding='utf-8') as f:
      f.write('the previous report\n')
    blocker = os.path.join(self.tmp, 'a file')
    with open(blocker, 'w', encoding='utf-8'):
      pass
    for ledger in (
        os.path.join(blocker, 'ledger.json'),  # Its directory is a file.
        os.path.join(self.tmp, 'runs dir'),  # It is a directory.
    ):
      with self.subTest(ledger=ledger):
        status, _, stderr = self.run_report('--ledger', ledger)
        self.assertEqual(3, status)
        self.assertIn('report: error:', stderr)
        with open(self.out, encoding='utf-8') as f:
          self.assertEqual('the previous report\n', f.read())
        self.assertEqual(['report.md'], os.listdir(os.path.dirname(self.out)))

  def test_compare_file_without_its_fields_exits_3(self):
    self.add_run(mode='eager')
    good = {
        'schema': 't2i-bench-compare/1',
        'ref': {'config_id': 'a', 'result_sha256': 'b' * 64},
        'test': {'config_id': 'c', 'result_sha256': 'd' * 64},
        'summary': {
            'n': 10,
            'n_identical': 0,
            'psnr_db': {'median': 30.0, 'min': 28.0},
            'ssim': {'median': 0.9, 'min': 0.8},
        },
    }
    path = os.path.join(self.tmp, 'compare__bad.json')

    def status_for(document) -> tuple[int, str]:
      with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f)
      status, _, stderr = self.run_report('--compare', path)
      return status, stderr

    self.assertEqual(0, status_for(good)[0])
    cases = {
        'schema only': ({'schema': 't2i-bench-compare/1'}, '`test`'),
        'test is a list': ({**good, 'test': []}, '`test` is not an object'),
        'no sha256': (
            {**good, 'ref': {'config_id': 'a'}},
            '`ref.result_sha256` is not a string',
        ),
        'summary is null': ({**good, 'summary': None}, '`summary`'),
        'n is text': (
            {**good, 'summary': {**good['summary'], 'n': 'ten'}},
            '`summary.n` is not a count',
        ),
        'n is a float': (
            {**good, 'summary': {**good['summary'], 'n_identical': 1.5}},
            '`summary.n_identical` is not a count',
        ),
        'psnr is text': (
            {
                **good,
                'summary': {
                    **good['summary'],
                    'psnr_db': {'median': 'high', 'min': 1.0},
                },
            },
            '`summary.psnr_db.median`',
        ),
        'ssim missing': (
            {
                **good,
                'summary': {
                    key: value
                    for key, value in good['summary'].items()
                    if key != 'ssim'
                },
            },
            '`summary.ssim` is not an object',
        ),
    }
    for name, (document, message) in cases.items():
      with self.subTest(name):
        status, stderr = status_for(document)
        self.assertEqual(3, status, stderr)
        self.assertIn(path, stderr)
        self.assertIn(message, stderr)
        self.assertNotIn('Traceback', stderr)

  def test_env_report_without_its_fields_exits_3(self):
    self.add_run(mode='eager')
    path = os.path.join(self.tmp, 't2i_env_bad.json')
    good = {
        'schema': 't2i-env-report/1',
        'env_name': 'ea',
        'verdict': {'eager_usable': True, 'trt_usable': None, 'failures': []},
    }

    def status_for(document) -> tuple[int, str]:
      with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f)
      status, _, stderr = self.run_report('--env_reports', path)
      return status, stderr

    self.assertEqual(0, status_for(good)[0])
    cases = {
        'verdict is a list': ({**good, 'verdict': []}, '`verdict`'),
        'no verdict': (
            {'schema': good['schema'], 'env_name': 'x'},
            '`verdict`',
        ),
        'no name': (
            {'schema': good['schema'], 'verdict': good['verdict']},
            '`env_name` is not a string',
        ),
        'failures is text': (
            {**good, 'verdict': {**good['verdict'], 'failures': 'trt_smoke'}},
            '`verdict.failures` is not a list of strings',
        ),
        'usable is text': (
            {**good, 'verdict': {**good['verdict'], 'trt_usable': 'yes'}},
            '`verdict.trt_usable` is not true, false or null',
        ),
    }
    for name, (document, message) in cases.items():
      with self.subTest(name):
        status, stderr = status_for(document)
        self.assertEqual(3, status, stderr)
        self.assertIn(path, stderr)
        self.assertIn(message, stderr)
        self.assertNotIn('Traceback', stderr)

  def test_missing_paths_exit_3(self):
    self.add_run(mode='eager')
    for extra, results in (
        ((), [os.path.join(self.tmp, 'no such dir')]),
        (('--compare', os.path.join(self.tmp, 'no compare')), None),
        (('--env_reports', os.path.join(self.tmp, 'no env')), None),
    ):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_report(*extra, results=results)
        self.assertEqual(3, status)
        self.assertIn('no such file or directory', stderr)
    self.assertFalse(os.path.exists(self.out))

  def test_compare_file_of_another_schema_exits_3(self):
    self.add_run(mode='eager')
    path = os.path.join(self.tmp, 'compare__x.json')
    with open(path, 'w') as f:
      json.dump({'schema': 'something-else/1'}, f)
    status, _, stderr = self.run_report('--compare', path)
    self.assertEqual(3, status)
    self.assertIn('not a t2i-bench-compare/1 file', stderr)

  def test_directory_without_results_still_gives_a_report(self):
    os.makedirs(self.runs_dir)
    text = self.report_text()
    self.assertIn('0 formal, 0 informal, 0 failed, 0 rejected', text)
    self.assertIn('No input file was usable.', text)

  def test_result_file_can_be_named_directly(self):
    run = self.add_run(mode='eager')
    self.add_run(mode='trt_fp16', cache_state='cold')
    text = self.report_text(results=[run['_path']])
    self.assertEqual(['torch eager [ga]'], list(self.headline(text, 256, 256)))


def _set_exact_image_ms(result: dict[str, Any], total_ms: float) -> None:
  """Overwrites timed image durations with an exact total."""
  steps = result['config']['steps']
  text_ms = total_ms * 0.1
  vae_ms = total_ms * 0.1
  step_ms = (total_ms - text_ms - vae_ms) / steps
  for image in result['images']:
    if image['kind'] == 'timed':
      image['text_encode_ms'] = text_ms
      image['denoise_step_ms'] = [step_ms] * steps
      image['vae_decode_ms'] = vae_ms
      image['total_ms'] = total_ms
  result['summary'] = t2i_result.expected_summary(result)


class HillClimbTest(ReportTestCase):

  def _hc_table(
      self,
      text: str,
      gpu: str = _GPU,
      model: str = 'flux2-klein-4b',
      size: int = 256,
      text_length: int = 256,
  ) -> list[dict[str, str]]:
    title = (
        f'Hill-climb: {gpu}, {model}, {size}x{size}, text length {text_length}'
    )
    return _parse_tables(text)[title]

  def _hc_section(self, text: str) -> str:
    return text.split('## Hill-climb toward the 2x to 3x target')[1].split(
        '\n## '
    )[0]

  def _assert_all_ledger_entries_recompute(self, text: str) -> None:
    for entry in self.ledger()['entries']:
      self.assertIn(entry['text'], text)
      if entry['formula'] != 'quoted':
        self.assertAlmostEqual(
            _recompute(entry), entry['value'], places=9, msg=str(entry)
        )

  def test_h1_same_model_drops_order_speedups_targets_change_and_best(self):
    self.add_run(
        mode='eager', change=lambda r: _set_exact_image_ms(r, 300.0)
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop6-opt',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 120.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 200.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 160.0),
    )
    text = self.report_text()
    rows = self._hc_table(text)
    self.assertEqual(['#5', '#6', '-'], [row['drop'] for row in rows])
    drop5, drop6, plain = rows
    self.assertEqual('litert npu drop5 [ga]', drop5['configuration'])
    self.assertEqual('torch eager [ga] (measured)', drop5['baseline'])
    self.assertEqual('160.0', drop5['end to end ms (median)'])
    self.assertEqual('1.88x', drop5['speedup vs baseline'])
    self.assertEqual('below 2x', drop5['band'])
    self.assertEqual('10.0', drop5['ms to reach 2x'])
    self.assertEqual('60.0', drop5['ms to reach 3x'])
    self.assertEqual('-', drop5['speedup vs reference LiteRT'])
    self.assertEqual('-', drop5['change vs previous drop'])
    self.assertEqual('ok', drop5['status'])

    self.assertEqual('litert npu drop6-opt [ga]', drop6['configuration'])
    self.assertEqual('120.0', drop6['end to end ms (median)'])
    self.assertEqual('2.50x', drop6['speedup vs baseline'])
    self.assertEqual('2x to 3x', drop6['band'])
    self.assertEqual('0.0', drop6['ms to reach 2x'])
    self.assertEqual('20.0', drop6['ms to reach 3x'])
    self.assertEqual('+0.62x', drop6['change vs previous drop'])

    self.assertEqual('litert npu [ga]', plain['configuration'])
    self.assertEqual('1.50x', plain['speedup vs baseline'])
    self.assertEqual('-', plain['change vs previous drop'])
    self.assertIn(
        'Best scored row: litert npu drop6-opt [ga], 2.50x (2x to 3x).',
        self._hc_section(text),
    )
    self._assert_all_ledger_entries_recompute(text)

  def test_h2_band_boundaries_with_exact_medians(self):
    self.assertEqual('below 2x', report.band(1.999))
    self.assertEqual('2x to 3x', report.band(2.0))
    self.assertEqual('2x to 3x', report.band(3.0))
    self.assertEqual('above 3x', report.band(3.001))

    self.add_run(mode='eager', change=lambda r: _set_exact_image_ms(r, 300.0))
    for variant, ms in (
        ('drop1', 150.1),
        ('drop2', 150.0),
        ('drop3', 100.0),
        ('drop4', 99.9),
    ):
      self.add_run(
          backend='litert',
          mode='npu',
          variant=variant,
          cache_state='warm',
          change=lambda r, m=ms: _set_exact_image_ms(r, m),
      )
    text = self.report_text()
    by_drop = {row['drop']: row for row in self._hc_table(text)}
    self.assertEqual('below 2x', by_drop['#1']['band'])
    self.assertEqual('2.00x', by_drop['#1']['speedup vs baseline'])
    self.assertEqual('0.1', by_drop['#1']['ms to reach 2x'])
    self.assertEqual('2x to 3x', by_drop['#2']['band'])
    self.assertEqual('0.0', by_drop['#2']['ms to reach 2x'])
    self.assertEqual('2x to 3x', by_drop['#3']['band'])
    self.assertEqual('0.0', by_drop['#3']['ms to reach 3x'])
    self.assertEqual('above 3x', by_drop['#4']['band'])
    self.assertEqual('3.00x', by_drop['#4']['speedup vs baseline'])
    self.assertEqual('0.0', by_drop['#4']['ms to reach 3x'])
    self._assert_all_ledger_entries_recompute(text)

  def test_h3_unstable_row_unstable_eager_and_image_mismatch_unscored(self):
    eager = self.add_run(
        mode='eager', change=lambda r: _set_exact_image_ms(r, 300.0)
    )
    self.add_run(mode='eager', change=lambda r: _set_exact_image_ms(r, 300.0))
    # drop4: scored baseline drop.
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop4',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 200.0),
    )
    # drop5: unstable (spread > 3 %).
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='cold',
        change=lambda r: _set_exact_image_ms(r, 100.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 120.0),
    )
    # drop6: IMAGE MISMATCH (very fast, must never be best or previous).
    mismatch_run = self.add_run(
        backend='litert',
        mode='npu',
        variant='drop6',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 50.0),
    )
    compare = self.add_compare(
        mismatch_run, eager, psnr=(9.0, 7.0), ssim=(0.12, 0.05)
    )
    # drop7: scored; previous drop must skip drop5/drop6 and compare with drop4.
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop7',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 150.0),
    )
    text = self.report_text('--compare', compare)
    by_drop = {row['drop']: row for row in self._hc_table(text)}
    self.assertEqual('n/a (unstable)', by_drop['#5']['speedup vs baseline'])
    self.assertEqual('-', by_drop['#5']['band'])
    self.assertEqual('-', by_drop['#5']['ms to reach 2x'])
    self.assertEqual('-', by_drop['#5']['change vs previous drop'])
    self.assertEqual('UNSTABLE', by_drop['#5']['status'])

    self.assertEqual(
        'n/a (image mismatch)', by_drop['#6']['speedup vs baseline']
    )
    self.assertEqual('-', by_drop['#6']['band'])
    self.assertEqual('-', by_drop['#6']['ms to reach 2x'])
    self.assertEqual('-', by_drop['#6']['change vs previous drop'])
    self.assertEqual('IMAGE MISMATCH', by_drop['#6']['status'])

    # drop7 (2.00x) vs drop4 (1.50x) -> +0.50x.
    self.assertEqual('2.00x', by_drop['#7']['speedup vs baseline'])
    self.assertEqual('+0.50x', by_drop['#7']['change vs previous drop'])
    self.assertIn(
        'Best scored row: litert npu drop7 [ga], 2.00x (2x to 3x).',
        self._hc_section(text),
    )
    self._assert_all_ledger_entries_recompute(text)

    # Unstable eager baseline makes all rows in that group unscored.
    self.runs_dir = os.path.join(self.tmp, 'unstable_eager_runs')
    self.add_run(mode='eager', change=lambda r: _set_exact_image_ms(r, 300.0))
    self.add_run(mode='eager', change=lambda r: _set_exact_image_ms(r, 350.0))
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 100.0),
    )
    text_u = self.report_text()
    (row_u,) = self._hc_table(text_u)
    self.assertEqual('n/a (unstable)', row_u['speedup vs baseline'])
    self.assertEqual('-', row_u['band'])
    self.assertIn('No row to score.', self._hc_section(text_u))

  def test_h4_cross_model_measured_bonsai_against_klein(self):
    self.add_run(
        model='flux2-klein-4b',
        mode='eager',
        change=lambda r: _set_exact_image_ms(r, 200.0),
    )
    self.add_run(
        model='flux2-klein-4b',
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 150.0),
    )
    self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 80.0),
    )
    text = self.report_text()
    (bonsai_row,) = self._hc_table(text, model='bonsai-flux2')
    self.assertEqual('#5', bonsai_row['drop'])
    self.assertIn('(measured, cross-model)', bonsai_row['baseline'])
    self.assertEqual('80.0', bonsai_row['end to end ms (median)'])
    self.assertEqual('2.50x', bonsai_row['speedup vs baseline'])
    self.assertEqual('2x to 3x', bonsai_row['band'])
    self.assertEqual('0.0', bonsai_row['ms to reach 2x'])
    self.assertEqual('13.3', bonsai_row['ms to reach 3x'])
    self.assertEqual('1.88x', bonsai_row['speedup vs reference LiteRT'])
    self._assert_all_ledger_entries_recompute(text)

  def test_h7_every_number_recomputes_from_sources(self):
    self.add_run(mode='eager', change=lambda r: _set_exact_image_ms(r, 300.0))
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 160.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop6',
        cache_state='warm',
        change=lambda r: _set_exact_image_ms(r, 120.0),
    )
    text = self.report_text()
    self._assert_all_ledger_entries_recompute(text)
    hc_entries = [
        entry
        for entry in self.ledger()['entries']
        if entry['section'].startswith('Hill-climb:')
    ]
    self.assertEqual(
        {'identity', 'ratio', 'ms_to_target', 'delta'},
        {entry['formula'] for entry in hc_entries},
    )

  def test_h11_no_non_eager_row_and_matches_headline_speedups(self):
    self.add_run(mode='eager')
    text = self.report_text()
    self.assertIn('No row to score.', self._hc_section(text))

    self.add_run(backend='litert', mode='npu', cache_state='warm', image_ms=400)
    self.add_run(mode='trt_fp16', cache_state='warm', image_ms=500)
    text = self.report_text()
    headline = self.headline(text, 256, 256)
    hc_rows = {row['configuration']: row for row in self._hc_table(text)}
    for label in ('litert npu [ga]', 'torch trt_fp16 [ga]'):
      self.assertEqual(
          headline[label]['speedup vs eager (end to end)'],
          hc_rows[label]['speedup vs baseline'],
      )

  def test_p3_a6_synthetic_report_without_ledger(self):
    self.add_run(mode='eager', image_ms=163.0)
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        image_ms=119.7,
    )
    text = self.report_text()
    (row,) = self._hc_table(text)
    self.assertEqual('#5', row['drop'])
    self.assertEqual('123.7', row['end to end ms (median)'])
    self.assertEqual('1.35x', row['speedup vs baseline'])
    self.assertEqual('below 2x', row['band'])
    self.assertEqual('40.2', row['ms to reach 2x'])
    self.assertEqual('68.0', row['ms to reach 3x'])
    hc_formulas = {
        entry['formula']
        for entry in self.ledger()['entries']
        if entry['section'].startswith('Hill-climb:')
    }
    self.assertEqual({'identity', 'ratio', 'ms_to_target'}, hc_formulas)
    self._assert_all_ledger_entries_recompute(text)

    # With --hillclimb_ledger (GPU = RTX 4090), #4 (ledger) appears before #5
    # and change vs previous drop of #5 is -0.00x.
    self.runs_dir = os.path.join(self.tmp, 'p3_a6_with_ledger')
    self.add_run(mode='eager', gpu_name=_RTX4090, image_ms=163.0)
    self.add_run(
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        gpu_name=_RTX4090,
        image_ms=119.7,
    )
    text_hc = self.report_text('--hillclimb_ledger', _CHECKED_IN_LEDGER)
    rows = self._hc_table(text_hc, gpu=_RTX4090)
    self.assertEqual(['#4', '#5'], [r['drop'] for r in rows])
    self.assertIn('(ledger)', rows[0]['configuration'])
    self.assertEqual('-0.00x', rows[1]['change vs previous drop'])
    self._assert_all_ledger_entries_recompute(text_hc)

  def test_h5_quoted_bonsai_and_ledger_only_klein_group(self):
    self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 80.0),
    )
    text = self.report_text('--hillclimb_ledger', _CHECKED_IN_LEDGER)
    (bonsai,) = self._hc_table(
        text, gpu=_RTX4090, model='bonsai-flux2', size=256, text_length=256
    )
    self.assertEqual('80.0', bonsai['end to end ms (median)'])
    self.assertEqual('2.09x', bonsai['speedup vs baseline'])
    self.assertEqual('2x to 3x', bonsai['band'])
    self.assertEqual('0.0', bonsai['ms to reach 2x'])
    self.assertEqual('24.3', bonsai['ms to reach 3x'])
    self.assertEqual('1.55x', bonsai['speedup vs reference LiteRT'])
    self.assertIn('(quoted, cross-model)', bonsai['baseline'])

    (klein_row,) = self._hc_table(
        text, gpu=_RTX4090, model='flux2-klein-4b', size=256, text_length=256
    )
    self.assertEqual('#4', klein_row['drop'])
    self.assertEqual(
        'litert-npu-d4_default-flux2-klein-4b-256x256-t256-ea (ledger)',
        klein_row['configuration'],
    )
    self.assertEqual('123.7', klein_row['end to end ms (median)'])
    self.assertEqual('1.35x', klein_row['speedup vs baseline'])
    self.assertEqual('below 2x', klein_row['band'])
    self.assertEqual('40.2', klein_row['ms to reach 2x'])
    self.assertEqual('68.0', klein_row['ms to reach 3x'])
    self.assertIn('(quoted)', klein_row['baseline'])
    self._assert_all_ledger_entries_recompute(text)
    hc_sources: set[str] = set()
    ledger_path = os.path.abspath(_CHECKED_IN_LEDGER)
    for entry in self.ledger()['entries']:
      for src in entry['sources']:
        if src['path'] == ledger_path:
          hc_sources.add(src['pointer'])
    self.assertTrue(
        any(p.startswith('/references/') for p in hc_sources), hc_sources
    )
    self.assertTrue(
        any(p.startswith('/drops/') for p in hc_sources), hc_sources
    )

  def test_h6_progression_from_ledger_drop4_to_measured_drop5(self):
    self.add_run(
        model='flux2-klein-4b',
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=512,
        max_sequence_length=512,
        change=lambda r: _set_exact_image_ms(r, 180.0),
    )
    text = self.report_text('--hillclimb_ledger', _CHECKED_IN_LEDGER)
    rows = self._hc_table(
        text, gpu=_RTX4090, model='flux2-klein-4b', size=512, text_length=512
    )
    self.assertEqual(['#4', '#5'], [r['drop'] for r in rows])
    drop4, drop5 = rows
    self.assertIn('(ledger)', drop4['configuration'])
    self.assertEqual('235.6', drop4['end to end ms (median)'])
    self.assertEqual('1.70x', drop4['speedup vs baseline'])
    self.assertEqual('180.0', drop5['end to end ms (median)'])
    self.assertIn('(quoted)', drop5['baseline'])
    self.assertEqual('2.23x', drop5['speedup vs baseline'])
    self.assertEqual('2x to 3x', drop5['band'])
    self.assertEqual('+0.53x', drop5['change vs previous drop'])
    self.assertIn(
        'Best scored row: litert npu drop5 [ga], 2.23x (2x to 3x).',
        self._hc_section(text),
    )
    self._assert_all_ledger_entries_recompute(text)

  def test_h8_record_drops_upsert_idempotency_and_errors(self):
    hc_copy = os.path.join(self.tmp, 'hc_dir', 'report_ledger.json')
    os.makedirs(os.path.dirname(hc_copy))
    shutil.copyfile(_CHECKED_IN_LEDGER, hc_copy)
    with open(_CHECKED_IN_LEDGER, encoding='utf-8') as f:
      original_quoted = json.load(f)['drops']

    # Scored bonsai drop5, non-drop row (must not be recorded), and an unstable
    # drop6 row (must not be recorded).
    bonsai_run = self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 80.0),
    )
    self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 90.0),
    )
    self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        variant='drop6',
        cache_state='cold',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 70.0),
    )
    self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        variant='drop6',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 85.0),
    )
    text = self.report_text(
        '--hillclimb_ledger', hc_copy, '--record_drops'
    )
    self._assert_all_ledger_entries_recompute(text)
    with open(hc_copy, encoding='utf-8') as f:
      first_bytes = f.read()
    recorded_doc = json.loads(first_bytes)
    self.assertEqual(8, len(recorded_doc['drops']))
    quoted_after = [
        d for d in recorded_doc['drops'] if d['formula'] == 'quoted'
    ]
    self.assertEqual(original_quoted, quoted_after)
    (new_drop,) = [
        d for d in recorded_doc['drops'] if d['formula'] == 'recorded'
    ]
    self.assertEqual(5, new_drop['drop'])
    self.assertEqual('bonsai-flux2', new_drop['model'])
    self.assertEqual(80.0, new_drop['e2e_median_ms'])
    self.assertEqual('within', new_drop['band'])
    self.assertEqual('single_run', new_drop['status'])
    self.assertEqual(
        bonsai_run['run']['finished_utc'], new_drop['recorded_utc']
    )
    # Recorded ledger passes --verify_ledger.
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      self.assertEqual(0, report.main(['--verify_ledger', hc_copy]))
    self.assertIn('references=5 drops=8 quoted_checked=0', stdout.getvalue())

    # Recording the same inputs twice leaves the file byte-identical.
    self.report_text('--hillclimb_ledger', hc_copy, '--record_drops')
    with open(hc_copy, encoding='utf-8') as f:
      self.assertEqual(first_bytes, f.read())

    # Re-recording with updated numbers replaces the existing recorded entry.
    with open(bonsai_run['_path'], encoding='utf-8') as f:
      updated_res = json.load(f)
    _set_exact_image_ms(updated_res, 50.0)
    t2i_result.write_json_atomic(bonsai_run['_path'], updated_res)
    self.report_text('--hillclimb_ledger', hc_copy, '--record_drops')
    with open(hc_copy, encoding='utf-8') as f:
      replaced_doc = json.load(f)
    self.assertEqual(8, len(replaced_doc['drops']))
    (replaced_drop,) = [
        d for d in replaced_doc['drops'] if d['formula'] == 'recorded'
    ]
    self.assertEqual(50.0, replaced_drop['e2e_median_ms'])
    self.assertEqual('above', replaced_drop['band'])

    # --record_drops without --hillclimb_ledger is exit 2.
    status, _, stderr = self.run_report('--record_drops')
    self.assertEqual(2, status, stderr)

    # drop0 is not a positive drop number and must not be recorded or fail.
    self.assertIsNone(report.drop_number('drop0'))
    self.assertIsNone(report.drop_number('drop00'))
    self.assertEqual(1, report.drop_number('drop1'))
    self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        variant='drop0',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 82.0),
    )
    text_drop0 = self.report_text(
        '--hillclimb_ledger', hc_copy, '--record_drops'
    )
    self.assertNotIn('| #0 |', text_drop0)
    with open(hc_copy, encoding='utf-8') as f:
      drop0_doc = json.load(f)
    self.assertEqual(8, len(drop0_doc['drops']))

    # Unwritable hill-climb ledger leaves report and number ledger unwritten.
    ro_out = os.path.join(self.tmp, 'ro_out', 'report.md')
    ro_ledger = os.path.join(self.tmp, 'ro_out', 'report.json')
    hc_dir = os.path.dirname(hc_copy)
    os.chmod(hc_dir, 0o555)
    self.addCleanup(os.chmod, hc_dir, 0o755)
    self.out = ro_out
    status, _, stderr = self.run_report(
        '--hillclimb_ledger', hc_copy, '--record_drops'
    )
    os.chmod(hc_dir, 0o755)
    self.assertEqual(3, status, stderr)
    self.assertFalse(os.path.exists(ro_out))
    self.assertFalse(os.path.exists(ro_ledger))

  def test_h9_verify_ledger_valid_source_ledger_and_all_findings(self):
    # Checked-in file passes --verify_ledger with quoted_checked=0.
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      status = report.main(['--verify_ledger', _CHECKED_IN_LEDGER])
    self.assertEqual(0, status)
    self.assertEqual(
        f'LEDGER_OK {_CHECKED_IN_LEDGER} references=5 drops=7'
        ' quoted_checked=0\n',
        stdout.getvalue(),
    )

    # Build a synthetic source ledger and a matching hill-climb ledger (with
    # both a quoted entry and a recorded entry).
    source_doc = {
        'schema': 't2i-bench-ledger/1',
        'created_utc': '2026-01-02T03:00:00Z',
        'formulas': {'ms_to_s': 'source / 1000'},
        'entries': [
            {
                'section': 'GPU, flux2-klein-4b, 256x256, text length 256',
                'row': 'torch-eager-flux2-klein-4b-256x256-t256-ea on GPU',
                'column': 'end to end s/image (median)',
                'text': '0.200',
                'value': 0.2,
                'sources': [],
                'formula': 'ms_to_s',
            },
            {
                'section': 'GPU, flux2-klein-4b, 256x256, text length 256',
                'row': 'litert-npu-d4-flux2-klein-4b-256x256-t256-ea on GPU',
                'column': 'end to end s/image (median)',
                'text': '0.100',
                'value': 0.1,
                'sources': [],
                'formula': 'ms_to_s',
            },
        ],
    }
    src_path = os.path.join(self.tmp, 'source_ledger.json')
    with open(src_path, 'w', encoding='utf-8') as f:
      json.dump(source_doc, f)
    with open(src_path, 'rb') as f:
      src_sha = hashlib.sha256(f.read()).hexdigest()

    good: dict[str, Any] = {
        'schema': 't2i-hillclimb-ledger/1',
        'target': {'low': 2.0, 'high': 3.0},
        'sources': [{
            'id': 'syn-src',
            'description': 'synthetic source ledger',
            'sha256': src_sha,
        }],
        'references': [{
            'id': 'flux2-klein-4b/256x256/t256/torch-eager',
            'gpu': 'GPU',
            'model': 'flux2-klein-4b',
            'height': 256,
            'width': 256,
            'max_sequence_length': 256,
            'backend': 'torch',
            'mode': 'eager',
            'env_name': 'ea',
            'e2e_median_ms': 200.0,
            'formula': 'quoted',
            'source': 'syn-src',
            'source_section': 'GPU, flux2-klein-4b, 256x256, text length 256',
            'source_row': 'torch-eager-flux2-klein-4b-256x256-t256-ea on GPU',
            'source_column': 'end to end s/image (median)',
        }],
        'drops': [
            {
                'drop': 4,
                'row_id': 'litert-npu-d4-flux2-klein-4b-256x256-t256-ea',
                'gpu': 'GPU',
                'model': 'flux2-klein-4b',
                'height': 256,
                'width': 256,
                'max_sequence_length': 256,
                'backend': 'litert',
                'mode': 'npu',
                'variant': 'd4',
                'env_name': 'ea',
                'e2e_median_ms': 100.0,
                'baseline': {
                    'kind': 'quoted',
                    'cross_model': False,
                    'reference_id': 'flux2-klein-4b/256x256/t256/torch-eager',
                    'result_sha256': None,
                    'e2e_median_ms': 200.0,
                },
                'speedup': 2.0,
                'band': 'within',
                'ms_to_low': 0.0,
                'ms_to_high': 100.0 - 200.0 / 3.0,
                'status': 'ok',
                'result_sha256': None,
                'recorded_utc': None,
                'formula': 'quoted',
                'source': 'syn-src',
                'source_section': (
                    'GPU, flux2-klein-4b, 256x256, text length 256'
                ),
                'source_row': (
                    'litert-npu-d4-flux2-klein-4b-256x256-t256-ea on GPU'
                ),
                'source_column': 'end to end s/image (median)',
            },
            {
                'drop': 5,
                'row_id': 'litert-npu-drop5-flux2-klein-4b-256x256-t256-ea',
                'gpu': 'GPU',
                'model': 'flux2-klein-4b',
                'height': 256,
                'width': 256,
                'max_sequence_length': 256,
                'backend': 'litert',
                'mode': 'npu',
                'variant': 'drop5',
                'env_name': 'ea',
                'e2e_median_ms': 80.0,
                'baseline': {
                    'kind': 'measured',
                    'cross_model': False,
                    'reference_id': None,
                    'result_sha256': 'a' * 64,
                    'e2e_median_ms': 200.0,
                },
                'speedup': 2.5,
                'band': 'within',
                'ms_to_low': 0.0,
                'ms_to_high': 80.0 - 200.0 / 3.0,
                'status': 'single_run',
                'result_sha256': 'b' * 64,
                'recorded_utc': '2026-01-02T03:05:05Z',
                'formula': 'recorded',
                'source': None,
                'source_section': None,
                'source_row': None,
                'source_column': None,
            },
        ],
    }
    hc_path = os.path.join(self.tmp, 'syn_hc.json')

    def verify(
        doc: dict[str, Any], *extra: str
    ) -> tuple[int, str, str]:
      with open(hc_path, 'w', encoding='utf-8') as f:
        json.dump(doc, f)
      out_buf = io.StringIO()
      err_buf = io.StringIO()
      with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(
          err_buf
      ):
        code = report.main(['--verify_ledger', hc_path, *extra])
      return code, out_buf.getvalue(), err_buf.getvalue()

    code, out_text, err_text = verify(good, '--source_ledger', src_path)
    self.assertEqual(0, code, err_text)
    self.assertIn('references=1 drops=2 quoted_checked=2', out_text)

    # Source-ledger negative checks: wrong sha256, changed value, missing entry.
    bad_src_path = os.path.join(self.tmp, 'bad_src.json')
    with open(bad_src_path, 'w', encoding='utf-8') as f:
      json.dump({**source_doc, 'entries': source_doc['entries'][:1]}, f)
    code, _, err_text = verify(good, '--source_ledger', bad_src_path)
    self.assertEqual(3, code)
    self.assertIn('sha256', err_text)

    changed_src = copy.deepcopy(source_doc)
    changed_src['entries'][1]['value'] = 0.15
    changed_src_path = os.path.join(self.tmp, 'changed_src.json')
    with open(changed_src_path, 'w', encoding='utf-8') as f:
      json.dump(changed_src, f)
    with open(changed_src_path, 'rb') as f:
      changed_sha = hashlib.sha256(f.read()).hexdigest()
    doc_changed = copy.deepcopy(good)
    doc_changed['sources'][0]['sha256'] = changed_sha
    code, _, err_text = verify(doc_changed, '--source_ledger', changed_src_path)
    self.assertEqual(3, code)
    self.assertIn('e2e_median_ms', err_text)

    missing_src = copy.deepcopy(source_doc)
    missing_src['entries'] = missing_src['entries'][:1]
    missing_src_path = os.path.join(self.tmp, 'missing_src.json')
    with open(missing_src_path, 'w', encoding='utf-8') as f:
      json.dump(missing_src, f)
    with open(missing_src_path, 'rb') as f:
      missing_sha = hashlib.sha256(f.read()).hexdigest()
    doc_missing = copy.deepcopy(good)
    doc_missing['sources'][0]['sha256'] = missing_sha
    code, _, err_text = verify(doc_missing, '--source_ledger', missing_src_path)
    self.assertEqual(3, code)
    self.assertIn('not found', err_text)

    # Unreadable / malformed JSON exits 3.
    missing_hc = os.path.join(self.tmp, 'does_not_exist.json')
    err_buf = io.StringIO()
    with contextlib.redirect_stderr(err_buf):
      self.assertEqual(3, report.main(['--verify_ledger', missing_hc]))
    self.assertIn(missing_hc, err_buf.getvalue())

    bad_json_path = os.path.join(self.tmp, 'bad_json.json')
    with open(bad_json_path, 'w', encoding='utf-8') as f:
      f.write('{not json')
    err_buf = io.StringIO()
    with contextlib.redirect_stderr(err_buf):
      self.assertEqual(3, report.main(['--verify_ledger', bad_json_path]))
    self.assertIn(bad_json_path, err_buf.getvalue())

    # Non-strict JSON literals (NaN/Infinity/1e999) in the hill-climb ledger,
    # source ledger, or compare docs exit 3 (never crash --record_drops).
    os.makedirs(self.runs_dir, exist_ok=True)
    raw_good = report.serialize_hillclimb_ledger(good)
    for literal in ('NaN', 'Infinity', '-Infinity', '1e999'):
      with self.subTest(non_strict_literal=literal):
        nan_hc = os.path.join(self.tmp, f'non_strict_{literal}.json')
        tampered = raw_good.replace(
            '"schema": "t2i-hillclimb-ledger/1",',
            f'"schema": "t2i-hillclimb-ledger/1", "extra": {literal},',
        )
        self.assertNotEqual(raw_good, tampered)
        with open(nan_hc, 'w', encoding='utf-8') as f:
          f.write(tampered)
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
          self.assertEqual(3, report.main(['--verify_ledger', nan_hc]))
        self.assertIn(nan_hc, err_buf.getvalue())
        self.assertNotIn('Traceback', err_buf.getvalue())
        # Passing the same file to --hillclimb_ledger --record_drops exits 3.
        status, _, stderr = self.run_report(
            '--hillclimb_ledger', nan_hc, '--record_drops'
        )
        self.assertEqual(3, status, stderr)
        self.assertIn(nan_hc, stderr)
        self.assertNotIn('Traceback', stderr)

    nan_src_path = os.path.join(self.tmp, 'nan_src.json')
    with open(nan_src_path, 'w', encoding='utf-8') as f:
      f.write('{"schema": "t2i-bench-ledger/1", "entries": [NaN]}')
    with open(nan_src_path, 'rb') as f:
      nan_src_sha = hashlib.sha256(f.read()).hexdigest()
    doc_nan_src = copy.deepcopy(good)
    doc_nan_src['sources'][0]['sha256'] = nan_src_sha
    code, _, err_text = verify(doc_nan_src, '--source_ledger', nan_src_path)
    self.assertEqual(3, code)
    self.assertIn(nan_src_path, err_text)
    self.assertNotIn('Traceback', err_text)

    nan_compare = os.path.join(self.tmp, 'compare__nan.json')
    with open(nan_compare, 'w', encoding='utf-8') as f:
      f.write('{"schema": "t2i-bench-compare/1", "x": NaN}')
    status, _, stderr = self.run_report('--compare', nan_compare)
    self.assertEqual(3, status)
    self.assertIn(nan_compare, stderr)
    self.assertNotIn('Traceback', stderr)

    # Duplicate sources[].sha256 with distinct ids must still check every id.
    dup_sha_doc = copy.deepcopy(good)
    dup_sha_doc['sources'].append({
        'id': 'syn-src-alias',
        'description': 'second id for same source file',
        'sha256': src_sha,
    })
    dup_sha_doc['references'][0]['e2e_median_ms'] = 999.0
    dup_sha_doc['drops'][0]['baseline']['e2e_median_ms'] = 999.0
    dup_sha_doc['drops'][0]['speedup'] = 999.0 / 100.0
    dup_sha_doc['drops'][0]['band'] = 'above'
    dup_sha_doc['drops'][0]['ms_to_low'] = 0.0
    dup_sha_doc['drops'][0]['ms_to_high'] = 0.0
    dup_sha_doc['drops'][1]['baseline']['e2e_median_ms'] = 999.0
    dup_sha_doc['drops'][1]['speedup'] = 999.0 / 80.0
    dup_sha_doc['drops'][1]['band'] = 'above'
    dup_sha_doc['drops'][1]['ms_to_low'] = 0.0
    dup_sha_doc['drops'][1]['ms_to_high'] = 0.0
    code, _, err_text = verify(dup_sha_doc, '--source_ledger', src_path)
    self.assertEqual(3, code)
    self.assertIn('e2e_median_ms', err_text)
    self.assertIn(dup_sha_doc['references'][0]['id'], err_text)

    # Structural findings: one test per finding of section 3.
    def mutated(fn) -> dict[str, Any]:
      d = copy.deepcopy(good)
      fn(d)
      return d

    tmp_token = '/' + 'tmp' + '/'
    cases: list[tuple[str, dict[str, Any], str]] = [
        (
            'wrong schema',
            mutated(lambda d: d.update(schema='other/1')),
            'schema',
        ),
        (
            'target low>=high',
            mutated(lambda d: d['target'].update(low=3.0)),
            'target.low',
        ),
        (
            'target low<=0',
            mutated(lambda d: d['target'].update(low=0.0)),
            'target.low',
        ),
        (
            'source bad sha256',
            mutated(lambda d: d['sources'][0].update(sha256='xyz')),
            'sha256',
        ),
        (
            'source dup id',
            mutated(lambda d: d['sources'].append(dict(d['sources'][0]))),
            'duplicate id',
        ),
        (
            'ref missing key',
            mutated(lambda d: d['references'][0].pop('model')),
            'model',
        ),
        (
            'ref dup id',
            mutated(lambda d: d['references'].append(dict(d['references'][0]))),
            'duplicate id',
        ),
        (
            'ref bad ms',
            mutated(lambda d: d['references'][0].update(e2e_median_ms=-1.0)),
            'e2e_median_ms',
        ),
        (
            'ref unknown source',
            mutated(lambda d: d['references'][0].update(source='nope')),
            'source',
        ),
        (
            'ref empty section',
            mutated(lambda d: d['references'][0].update(source_section='')),
            'source_section',
        ),
        (
            'ref out of order',
            mutated(
                lambda d: d['references'].append({
                    **d['references'][0],
                    'id': 'aaa-first',
                })
            ),
            'out of order',
        ),
        (
            'drop missing key',
            mutated(lambda d: d['drops'][0].pop('speedup')),
            'speedup',
        ),
        (
            'drop bad ms',
            mutated(lambda d: d['drops'][0].update(e2e_median_ms=0.0)),
            'e2e_median_ms',
        ),
        (
            'drop bad speedup',
            mutated(lambda d: d['drops'][0].update(speedup=2.5)),
            'disagrees with baseline/e2e',
        ),
        (
            'drop bad band',
            mutated(lambda d: d['drops'][0].update(band='below')),
            'band',
        ),
        (
            'drop bad ms_to_low',
            mutated(lambda d: d['drops'][0].update(ms_to_low=1.0)),
            'ms_to_low',
        ),
        (
            'drop bad ms_to_high',
            mutated(lambda d: d['drops'][0].update(ms_to_high=0.0)),
            'ms_to_high',
        ),
        (
            'drop unknown ref_id',
            mutated(
                lambda d: d['drops'][0]['baseline'].update(
                    reference_id='missing'
                )
            ),
            'baseline.reference_id',
        ),
        (
            'drop ref ms differs',
            mutated(
                lambda d: d['drops'][0]['baseline'].update(e2e_median_ms=250.0)
            ),
            'baseline.e2e_median_ms',
        ),
        (
            'drop both ref and sha',
            mutated(
                lambda d: d['drops'][0]['baseline'].update(
                    result_sha256='c' * 64
                )
            ),
            'baseline.reference_id',
        ),
        (
            'drop neither ref nor sha',
            mutated(
                lambda d: d['drops'][0]['baseline'].update(reference_id=None)
            ),
            'baseline.reference_id',
        ),
        (
            'quoted non-null sha',
            mutated(lambda d: d['drops'][0].update(result_sha256='c' * 64)),
            'result_sha256',
        ),
        (
            'quoted non-null recorded_utc',
            mutated(
                lambda d: d['drops'][0].update(
                    recorded_utc='2026-01-01T00:00:00Z'
                )
            ),
            'recorded_utc',
        ),
        (
            'recorded bad sha',
            mutated(lambda d: d['drops'][1].update(result_sha256='short')),
            'result_sha256',
        ),
        (
            'recorded non-null source',
            mutated(lambda d: d['drops'][1].update(source='syn-src')),
            'source',
        ),
        (
            'drop dup (row_id, gpu)',
            mutated(lambda d: d['drops'].append(dict(d['drops'][1]))),
            'duplicate',
        ),
        (
            'drops out of order',
            mutated(lambda d: d['drops'].reverse()),
            'out of order',
        ),
        (
            'forbidden tmp string',
            mutated(
                lambda d: d['sources'][0].update(
                    description=f'from {tmp_token}x.json'
                )
            ),
            'forbidden path',
        ),
        (
            'forbidden leading slash',
            mutated(
                lambda d: d['sources'][0].update(
                    description='/' + 'abs/path'
                )
            ),
            'forbidden path',
        ),
    ]
    for name, doc, needle in cases:
      with self.subTest(case=name):
        code, _, err_text = verify(doc)
        self.assertEqual(3, code, (name, err_text))
        self.assertIn(hc_path, err_text)
        self.assertIn(needle, err_text)

  def test_h10_checked_in_ledger_content_and_canonical_serialization(self):
    with open(_CHECKED_IN_LEDGER, encoding='utf-8') as f:
      raw = f.read()
    doc = json.loads(raw)
    self.assertEqual(raw, report.serialize_hillclimb_ledger(doc))
    self.assertEqual('t2i-hillclimb-ledger/1', doc['schema'])
    self.assertEqual({'low': 2.0, 'high': 3.0}, doc['target'])
    self.assertNotIn('/tmp', raw)

    expected_refs = {
        'flux2-klein-4b/256x256/t256/torch-eager': 167.101304,
        'flux2-klein-4b/512x512/t512/torch-eager': 401.087805,
        'flux2-klein-4b/1024x1024/t512/torch-eager': 1328.052742,
        'flux3-image-klein/512x512/t80/torch-eager': 1420.964541,
        'flux3-image-klein/1024x1024/t80/torch-eager': 5864.190262,
    }
    self.assertEqual(
        expected_refs,
        {r['id']: r['e2e_median_ms'] for r in doc['references']},
    )
    expected_drops = {
        'litert-npu-d4_default-flux2-klein-4b-256x256-t256-ea': 123.7425,
        'litert-npu-d4_fp8_default-flux2-klein-4b-512x512-t512-ea': 235.5905,
        'litert-npu-d4_fp8_default-flux2-klein-4b-1024x1024-t512-ea': 796.0165,
        'litert-npu-fp16_h4-flux3-image-klein-512x512-t80-ea': 784.7755,
        'litert-npu-fp8r_d4_default-flux3-image-klein-512x512-t80-ea': 884.5895,
        'litert-npu-fp16_h4-flux3-image-klein-1024x1024-t80-ea': 3362.391,
        'litert-npu-fp8r_d4_default-flux3-image-klein-1024x1024-t80-ea': (
            3670.222
        ),
    }
    self.assertEqual(
        expected_drops,
        {d['row_id']: d['e2e_median_ms'] for d in doc['drops']},
    )
    for drop in doc['drops']:
      self.assertEqual('below', drop['band'])

  def test_h12_cli_flag_combinations(self):
    with contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(0, report.main(['--help']))
    with contextlib.redirect_stderr(io.StringIO()):
      self.assertEqual(
          2,
          report.main([
              '--verify_ledger',
              _CHECKED_IN_LEDGER,
              '--results',
              self.tmp,
          ]),
      )
      self.assertEqual(
          2,
          report.main([
              '--results',
              self.tmp,
              '--out',
              self.out,
              '--source_ledger',
              _CHECKED_IN_LEDGER,
          ]),
      )
      self.assertEqual(2, report.main(['--results', self.tmp]))

  def test_quoted_drop_collision_dedups_display_and_preserves_quoted(self):
    measured = self.add_run(
        model='flux2-klein-4b',
        backend='litert',
        mode='npu',
        variant='drop4',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 80.0),
    )
    row_id = measured['run']['config_id'].rsplit('-', 1)[0]
    hc_path = os.path.join(self.tmp, 'collision_ledger.json')
    ledger = {
        'schema': 't2i-hillclimb-ledger/1',
        'target': {'low': 2.0, 'high': 3.0},
        'sources': [{
            'id': 'syn-src',
            'description': 'synthetic source',
            'sha256': 'a' * 64,
        }],
        'references': [{
            'id': 'flux2-klein-4b/256x256/t256/torch-eager',
            'model': 'flux2-klein-4b',
            'height': 256,
            'width': 256,
            'max_sequence_length': 256,
            'backend': 'torch',
            'mode': 'eager',
            'env_name': 'ea',
            'gpu': _RTX4090,
            'e2e_median_ms': 200.0,
            'source': 'syn-src',
            'source_section': 'sec',
            'source_row': 'eager-row',
            'source_column': 'end to end s/image (median)',
            'formula': 'quoted',
        }],
        'drops': [{
            'drop': 4,
            'row_id': row_id,
            'model': 'flux2-klein-4b',
            'backend': 'litert',
            'mode': 'npu',
            'variant': 'drop4',
            'env_name': 'ga',
            'height': 256,
            'width': 256,
            'max_sequence_length': 256,
            'gpu': _RTX4090,
            'e2e_median_ms': 100.0,
            'baseline': {
                'kind': 'quoted',
                'cross_model': False,
                'reference_id': 'flux2-klein-4b/256x256/t256/torch-eager',
                'result_sha256': None,
                'e2e_median_ms': 200.0,
            },
            'speedup': 2.0,
            'band': 'within',
            'ms_to_low': 0.0,
            'ms_to_high': 100.0 - 200.0 / 3.0,
            'status': 'ok',
            'result_sha256': None,
            'recorded_utc': None,
            'source': 'syn-src',
            'source_section': 'sec',
            'source_row': 'litert-row',
            'source_column': 'end to end s/image (median)',
            'formula': 'quoted',
        }],
    }
    with open(hc_path, 'w', encoding='utf-8') as f:
      f.write(report.serialize_hillclimb_ledger(ledger))
    text = self.report_text('--hillclimb_ledger', hc_path, '--record_drops')
    rows = self._hc_table(
        text, gpu=_RTX4090, model='flux2-klein-4b', size=256, text_length=256
    )
    # Measured row replaces the matching (row_id, gpu) ledger row in display.
    self.assertEqual(1, len(rows))
    self.assertEqual('80.0', rows[0]['end to end ms (median)'])
    self.assertNotIn('(ledger)', rows[0]['configuration'])
    # --record_drops must not overwrite an existing quoted entry.
    with open(hc_path, encoding='utf-8') as f:
      after = json.load(f)
    self.assertEqual(1, len(after['drops']))
    self.assertEqual('quoted', after['drops'][0]['formula'])
    self.assertEqual(100.0, after['drops'][0]['e2e_median_ms'])

  def test_cross_model_reference_litert_picks_fastest_in_highest_drop(self):
    self.add_run(
        model='bonsai-flux2',
        backend='litert',
        mode='npu',
        variant='drop5',
        cache_state='warm',
        gpu_name=_RTX4090,
        height=256,
        max_sequence_length=256,
        change=lambda r: _set_exact_image_ms(r, 45.0),
    )

    def make_drop(drop: int, variant: str, ms: float) -> dict[str, Any]:
      speedup = 200.0 / ms
      return {
          'drop': drop,
          'row_id': f'litert-npu-{variant}-flux2-klein-4b-256x256-t256-ea',
          'model': 'flux2-klein-4b',
          'backend': 'litert',
          'mode': 'npu',
          'variant': variant,
          'env_name': 'ea',
          'height': 256,
          'width': 256,
          'max_sequence_length': 256,
          'gpu': _RTX4090,
          'e2e_median_ms': ms,
          'baseline': {
              'kind': 'quoted',
              'cross_model': False,
              'reference_id': 'flux2-klein-4b/256x256/t256/torch-eager',
              'result_sha256': None,
              'e2e_median_ms': 200.0,
          },
          'speedup': speedup,
          'band': report.ledger_band(speedup),
          'ms_to_low': max(0.0, ms - 200.0 / 2.0),
          'ms_to_high': max(0.0, ms - 200.0 / 3.0),
          'status': 'ok',
          'result_sha256': None,
          'recorded_utc': None,
          'source': 'syn-src',
          'source_section': 'sec',
          'source_row': f'row-{variant}',
          'source_column': 'end to end s/image (median)',
          'formula': 'quoted',
      }

    # Drop 2 is faster (50 ms) than drop 4, but highest drop is 4; within
    # drop 4, drop4_fast (90 ms) beats drop4_slow (120 ms).
    hc_path = os.path.join(self.tmp, 'ref_litert_ledger.json')
    ledger = {
        'schema': 't2i-hillclimb-ledger/1',
        'target': {'low': 2.0, 'high': 3.0},
        'sources': [{
            'id': 'syn-src',
            'description': 'synthetic source',
            'sha256': 'a' * 64,
        }],
        'references': [{
            'id': 'flux2-klein-4b/256x256/t256/torch-eager',
            'model': 'flux2-klein-4b',
            'height': 256,
            'width': 256,
            'max_sequence_length': 256,
            'backend': 'torch',
            'mode': 'eager',
            'env_name': 'ea',
            'gpu': _RTX4090,
            'e2e_median_ms': 200.0,
            'source': 'syn-src',
            'source_section': 'sec',
            'source_row': 'eager-row',
            'source_column': 'end to end s/image (median)',
            'formula': 'quoted',
        }],
        'drops': [
            make_drop(2, 'drop2_fast', 50.0),
            make_drop(4, 'drop4_fast', 90.0),
            make_drop(4, 'drop4_slow', 120.0),
        ],
    }
    with open(hc_path, 'w', encoding='utf-8') as f:
      f.write(report.serialize_hillclimb_ledger(ledger))
    text = self.report_text('--hillclimb_ledger', hc_path)
    (bonsai,) = self._hc_table(
        text, gpu=_RTX4090, model='bonsai-flux2', size=256, text_length=256
    )
    # 90.0 / 45.0 = 2.00x (not 50.0/45.0 = 1.11x and not 120.0/45.0 = 2.67x).
    self.assertEqual('2.00x', bonsai['speedup vs reference LiteRT'])
    self._assert_all_ledger_entries_recompute(text)


if __name__ == '__main__':
  unittest.main()
