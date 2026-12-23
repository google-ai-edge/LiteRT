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

from collections.abc import Callable
import contextlib
import hashlib
import io
import json
import os
import re
import statistics
import tempfile
from typing import Any
import unittest

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import report
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import testing

_GPU = 'Fake GPU 9000'
_TEXT_COLUMNS = frozenset((
    'configuration',
    'baseline',
    'band',
    'note',
    'cache',
    'status',
    'parity',
    'method',
    'file',
    'role',
    'finished',
    'contact strips',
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
    'n/a (video mismatch)',
    'n/a',
    'unknown',
    'on',
    'off',
    'none',
))
_NUMBER = re.compile(r'^-?\d+(\.\d+)?( %|x)?$')


def _median_total_ms(result: dict[str, Any]) -> float:
  return statistics.median(
      clip['total_ms'] for clip in result['clips'] if clip['kind'] == 'timed'
  )


def _median_dit_ms(result: dict[str, Any]) -> float:
  return statistics.median(
      clip['dit_ms'] for clip in result['clips'] if clip['kind'] == 'timed'
  )


def _set_exact_clip_ms(
    result: dict[str, Any],
    vae_encode_ms: float,
    dit_ms: float,
    vae_decode_ms: float,
) -> None:
  """Overwrites timed clip stage durations with exact values."""
  total_ms = vae_encode_ms + dit_ms + vae_decode_ms
  for clip in result['clips']:
    if clip['kind'] == 'timed':
      clip['vae_encode_ms'] = vae_encode_ms
      clip['dit_ms'] = dit_ms
      clip['vae_decode_ms'] = vae_decode_ms
      clip['total_ms'] = total_ms
      clip['wall_ms'] = total_ms + (clip['offload_ms'] or 0.0)
  result['summary'] = result_lib.expected_summary(result)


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
    return values[0] / 1000.0
  if formula == 'ratio':
    return values[0] / values[1]
  if formula == 'spread_pct':
    return (max(values) / min(values) - 1.0) * 100.0
  if formula == 'per_second':
    return values[0] / (values[1] / 1000.0)
  if formula == 'ms_to_target':
    target = entry['params']['target']
    return max(0.0, values[1] - values[0] / target)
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
      self,
      name: str | None = None,
      change: Callable[[dict[str, Any]], None] | None = None,
      **arguments: Any,
  ) -> dict[str, Any]:
    """Writes a synthetic run; returns its result with its path added."""
    self._counter += 1
    arguments.setdefault(
        'finished_utc', f'2026-01-02T03:{self._counter:02d}:00Z'
    )
    result = testing.make_result(**arguments)
    if change is not None:
      change(result)
    directory = os.path.join(self.runs_dir, name or f'run{self._counter:02d}')
    os.makedirs(directory)
    path = os.path.join(directory, 'result.json')
    result_lib.write_json_atomic(path, result)
    return {**result, '_path': path}

  def add_compare(
      self,
      test: dict[str, Any],
      reference: dict[str, Any],
      psnr: tuple[float | None, float | None] = (31.25, 28.5),
      ssim: tuple[float, float] = (0.9512, 0.9004),
      temporal_ssim: tuple[float | None, float | None] | None = (
          0.9123,
          0.8801,
      ),
      temporal_psnr: tuple[float | None, float | None] | None = (32.0, 29.0),
      flicker_ratio: float | None = 0.985,
      n_clips: int = 5,
      n_frames: int = 25,
      n_identical_frames: int = 0,
      parity_override: str | None = None,
  ) -> str:
    """Writes a v2v-bench-compare/1 file as compare_videos.py would."""

    def record(result: dict[str, Any]) -> dict[str, Any]:
      with open(result['_path'], 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
      return {
          'config_id': result['run']['config_id'],
          'run_id': result['run']['run_id'],
          'result_path': result['_path'],
          'result_sha256': digest,
      }

    psnr_mean = (
        None if psnr[0] is None or psnr[1] is None else (psnr[0] + psnr[1]) / 2
    )
    ssim_mean = (ssim[0] + ssim[1]) / 2
    summary: dict[str, Any] = {
        'n_clips': n_clips,
        'n_frames': n_frames,
        'n_identical_frames': n_identical_frames,
        'psnr_db': {'median': psnr[0], 'min': psnr[1], 'mean': psnr_mean},
        'ssim': {'median': ssim[0], 'min': ssim[1], 'mean': ssim_mean},
        'temporal_psnr_db': (
            {'median': None, 'min': None}
            if temporal_psnr is None
            else {'median': temporal_psnr[0], 'min': temporal_psnr[1]}
        ),
        'temporal_ssim': (
            {'median': None, 'min': None}
            if temporal_ssim is None
            else {'median': temporal_ssim[0], 'min': temporal_ssim[1]}
        ),
        'flicker_ratio': {'median': flicker_ratio},
    }
    summary['parity_level'] = (
        parity_override
        if parity_override is not None
        else protocol.parity_level(summary)
    )
    document = {
        'schema': 'v2v-bench-compare/1',
        'created_utc': '2026-01-02T04:00:00Z',
        'include_warmup': False,
        'ref': record(reference),
        'test': record(test),
        'clips': [],
        'summary': summary,
        'ground_truth': None,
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

  def run_report(
      self, *extra: str, results: list[str] | None = None
  ) -> tuple[int, str, str]:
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

  def report_text(
      self, *extra: str, results: list[str] | None = None
  ) -> str:
    status, _, stderr = self.run_report(*extra, results=results)
    self.assertEqual(0, status, stderr)
    with open(self.out, encoding='utf-8') as f:
      return f.read()

  def ledger(self) -> dict[str, Any]:
    with open(os.path.splitext(self.out)[0] + '.json', encoding='utf-8') as f:
      return json.load(f)

  def headline(
      self, text: str, profile: str = 't5_720p'
  ) -> dict[str, dict[str, str]]:
    """The headline table of a profile, by configuration label."""
    title = f'{_GPU}, {protocol.MODEL}, {profile}'
    rows = _parse_tables(text)[title]
    return {row['configuration']: row for row in rows}

  def claim_section(self, text: str) -> str:
    return text.split('## Claim and target band')[1].split('\n## ')[0]

  def caveats_section(self, text: str) -> str:
    return text.split('## Caveats')[1].split('\n## ')[0]

  def assert_ledger_recomputes(self, text: str) -> None:
    for entry in self.ledger()['entries']:
      self.assertIn(entry['text'], text)
      if entry['formula'] != 'quoted':
        self.assertAlmostEqual(
            _recompute(entry), entry['value'], places=9, msg=str(entry)
        )

  def add_matrix(
      self, profile: str, scale: float
  ) -> dict[str, dict[str, Any]]:
    """Eager, torch compile, and LiteRT cold + warm for one profile."""
    common = dict(profile=profile)
    return {
        'eager': self.add_run(mode='eager', clip_ms=1000 * scale, **common),
        'compile': self.add_run(
            mode='compile',
            cache_state='cold',
            clip_ms=610 * scale,
            init_ms=70000,
            **common,
        ),
        'litert_cold': self.add_run(
            backend='litert',
            mode='npu',
            cache_state='cold',
            clip_ms=436 * scale,
            init_ms=60000,
            **common,
        ),
        'litert_warm': self.add_run(
            backend='litert',
            mode='npu',
            cache_state='warm',
            clip_ms=430 * scale,
            init_ms=9000,
            **common,
        ),
    }


class HeadlineTest(ReportTestCase):

  def test_one_headline_table_per_profile_with_speedups(self):
    matrices = {
        't5_512': self.add_matrix('t5_512', 1.0),
        't5_720p': self.add_matrix('t5_720p', 2.5),
    }
    text = self.report_text()
    titles = [
        line[3:]
        for line in text.splitlines()
        if line.startswith(f'## {_GPU}, ')
    ]
    self.assertEqual(
        [
            f'{_GPU}, {protocol.MODEL}, t5_512',
            f'{_GPU}, {protocol.MODEL}, t5_720p',
        ],
        titles,
    )
    expected_columns = [
        'configuration',
        'end to end s/clip (median)',
        'min - max',
        'n',
        'VAE encode ms',
        'DiT ms',
        'VAE decode ms',
        'offload s/clip',
        'wall s/clip',
        'output frames/s',
        'speedup vs eager (end to end)',
        'speedup vs eager (DiT)',
        'init cold s',
        'init warm s',
        'peak VRAM above idle MiB',
        'PSNR vs eager dB (median, min)',
        'SSIM vs eager (median, min)',
        'temporal SSIM vs eager (median)',
        'parity',
        'repeat spread',
        'status',
    ]
    for profile, runs in matrices.items():
      table = self.headline(text, profile)
      self.assertEqual(
          ['litert npu [ga]', 'torch compile [ga]', 'torch eager [ga]'],
          sorted(table),
      )
      for row in table.values():
        self.assertEqual(expected_columns, list(row.keys()))
      eager_ms = _median_total_ms(runs['eager'])
      eager_dit_ms = _median_dit_ms(runs['eager'])
      # LiteRT takes its steady numbers from the warm run.
      for label, key in (
          ('torch eager [ga]', 'eager'),
          ('torch compile [ga]', 'compile'),
          ('litert npu [ga]', 'litert_warm'),
      ):
        row = table[label]
        run = runs[key]
        median_ms = _median_total_ms(run)
        self.assertEqual(
            f'{median_ms / 1000:.3f}', row['end to end s/clip (median)'], label
        )
        self.assertEqual(
            f'{run["summary"]["vae_encode_ms"]["median"]:.1f}',
            row['VAE encode ms'],
            label,
        )
        self.assertEqual(
            f'{run["summary"]["dit_ms"]["median"]:.1f}', row['DiT ms'], label
        )
        self.assertEqual(
            f'{run["summary"]["vae_decode_ms"]["median"]:.1f}',
            row['VAE decode ms'],
            label,
        )
        expected_fps = run['config']['frames'] / (median_ms / 1000.0)
        self.assertEqual(f'{expected_fps:.2f}', row['output frames/s'], label)
        self.assertEqual(
            f'{eager_ms / median_ms:.2f}x',
            row['speedup vs eager (end to end)'],
            label,
        )
        self.assertEqual(
            f'{eager_dit_ms / _median_dit_ms(run):.2f}x',
            row['speedup vs eager (DiT)'],
            label,
        )
        self.assertEqual('5', row['n'])
        self.assertEqual('ok', row['status'])
        self.assertEqual('15000', row['peak VRAM above idle MiB'])
      self.assertEqual(
          '1.00x', table['torch eager [ga]']['speedup vs eager (end to end)']
      )
      litert = table['litert npu [ga]']
      self.assertEqual('60.000', litert['init cold s'])
      self.assertEqual('9.000', litert['init warm s'])
      spread = (
          _median_total_ms(runs['litert_cold'])
          / _median_total_ms(runs['litert_warm'])
          - 1
      ) * 100
      self.assertEqual(f'{spread:.1f} %', litert['repeat spread'])
      self.assertEqual('70.000', table['torch compile [ga]']['init cold s'])
      self.assertEqual('-', table['torch compile [ga]']['init warm s'])
      self.assertEqual('-', table['torch eager [ga]']['init cold s'])
      self.assertEqual('single run', table['torch eager [ga]']['repeat spread'])

  def test_no_eager_row(self):
    self.add_run(mode='compile', cache_state='cold')
    self.add_run(backend='litert', mode='npu', cache_state='cold')
    text = self.report_text()
    table = self.headline(text)
    for row in table.values():
      self.assertEqual(
          'n/a (no eager row)', row['speedup vs eager (end to end)']
      )
      self.assertEqual('n/a (no eager row)', row['speedup vs eager (DiT)'])
    self.assertIn('torch compile [ga]: n/a (no eager row).', text)

  def test_eager_variant_is_not_the_eager_baseline(self):
    # A torch eager row with a variant (e.g. bf16 weights) is not the eager
    # baseline: without a plain eager row it has no baseline, and with one it
    # is compared against the plain eager row.
    self.add_run(mode='eager', variant='bf16', clip_ms=600)
    self.add_run(backend='litert', mode='npu', cache_state='warm', clip_ms=400)
    text_no_plain = self.report_text()
    table_no_plain = self.headline(text_no_plain)
    self.assertEqual(
        'n/a (no eager row)',
        table_no_plain['torch eager bf16 [ga]'][
            'speedup vs eager (end to end)'
        ],
    )
    self.assertEqual(
        'n/a (no eager row)',
        table_no_plain['litert npu [ga]']['speedup vs eager (end to end)'],
    )

    eager = self.add_run(mode='eager', clip_ms=1000)
    text_with_plain = self.report_text()
    table_with_plain = self.headline(text_with_plain)
    self.assertEqual(
        '1.00x',
        table_with_plain['torch eager [ga]']['speedup vs eager (end to end)'],
    )
    self.assertEqual(
        f'{_median_total_ms(eager) / 601.0:.2f}x',
        table_with_plain['torch eager bf16 [ga]'][
            'speedup vs eager (end to end)'
        ],
    )

  def test_eager_baseline_prefers_the_same_environment(self):
    self.add_run(mode='eager', env_name='ga', clip_ms=1000)
    eager_ea = self.add_run(mode='eager', env_name='ea', clip_ms=2000)
    litert_ea = self.add_run(
        backend='litert', mode='npu', env_name='ea', cache_state='cold',
        clip_ms=500,
    )
    table = self.headline(self.report_text())
    self.assertEqual(
        f'{_median_total_ms(eager_ea) / _median_total_ms(litert_ea):.2f}x',
        table['litert npu [ea]']['speedup vs eager (end to end)'],
    )

  def test_failed_run_is_a_row_marked_failed(self):
    def fail(result: dict[str, Any]) -> None:
      result['status'] = 'failed'
      result['error'] = {
          'phase': 'generate',
          'type': 'RuntimeError',
          'message': 'CUDA out of memory\nTried to allocate 2 GiB',
          'traceback': '',
      }
      result['clips'] = result['clips'][:3]
      result['summary'] = result_lib.expected_summary(result)

    self.add_run(mode='eager')
    self.add_run(mode='compile', cache_state='cold', change=fail)
    text = self.report_text()
    row = self.headline(text)['torch compile [ga]']
    self.assertEqual('FAILED: CUDA out of memory', row['status'])
    self.assertEqual('-', row['end to end s/clip (median)'])
    self.assertEqual('-', row['output frames/s'])
    self.assertEqual('-', row['speedup vs eager (end to end)'])
    self.assertNotIn('Tried to allocate', row['status'])
    self.assertIn('1 formal, 0 informal, 1 failed, 0 rejected', text)

  def test_message_with_a_pipe_stays_in_one_cell(self):
    def fail(result: dict[str, Any]) -> None:
      result['status'] = 'failed'
      result['error'] = {
          'phase': 'init',
          'type': 'ValueError',
          'message': 'bad option: expected foo | bar',
          'traceback': '',
      }
      result['clips'] = []
      result['summary'] = result_lib.expected_summary(result)

    self.add_run(mode='eager')
    self.add_run(mode='compile', cache_state='cold', change=fail)
    text = self.report_text()
    # _parse_tables refuses a row with another number of cells than headers.
    row = self.headline(text)['torch compile [ga]']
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
    def others_moved(result: dict[str, Any]) -> None:
      result['warnings'] = ['GPU_SHARED', 'GPU_SHARED_MEMORY_CHANGED']
      result['vram']['peak_minus_idle_mib'] = 18000
      result['vram']['process_peak_mib'] = 12345
      result['vram']['others_min_mib'] = 2000
      result['vram']['others_max_mib'] = 7000

    def others_moved_unmeasured(result: dict[str, Any]) -> None:
      others_moved(result)
      result['vram']['process_peak_mib'] = None

    eager = self.add_run(mode='eager', peak_minus_idle_mib=15000)
    moved = self.add_run(
        mode='compile', cache_state='warm', change=others_moved
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=others_moved_unmeasured,
    )
    text = self.report_text()

    rows = self.headline(text)
    column = 'peak VRAM above idle MiB'
    self.assertEqual('15000', rows['torch eager [ga]'][column])
    self.assertEqual('12345 (own process)', rows['torch compile [ga]'][column])
    self.assertEqual('- (own process)', rows['litert npu [ga]'][column])
    self.assertIn('`(own process)`: other processes on the GPU moved', text)
    self.assertNotIn('18000', text.split('\n## ')[1])

    headline_entries = [
        entry
        for entry in self.ledger()['entries']
        if 'VRAM' in entry['column'] and protocol.MODEL in entry['section']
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
    moved_row = next(row for name, row in vram.items() if 'compile' in name)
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
        mode='compile',
        cache_state='cold',
        num_warmup=0,
        num_timed=1,
        clip_ms=500,
    )
    text = self.report_text()
    self.assertNotIn('torch compile [ga]', self.headline(text))
    self.assertIn(
        f'Not shown: `torch-compile-{protocol.MODEL}-t5_720p-ga` has only'
        ' informal runs (NUM_WARMUP_LT_2, NUM_TIMED_LT_5).',
        text,
    )
    self.assertIn('1 formal, 1 informal, 0 failed', text)

    text = self.report_text('--include_informal')
    row = self.headline(text)['torch compile [ga]']
    self.assertEqual(
        f'{_median_total_ms(informal) / 1000:.3f}',
        row['end to end s/clip (median)'],
    )
    self.assertEqual('1', row['n'])
    self.assertEqual(
        'informal (NUM_WARMUP_LT_2, NUM_TIMED_LT_5)', row['status']
    )

  def test_older_failed_run_is_superseded_and_older_formal_run_is_a_repeat(
      self,
  ):
    def fail(result: dict[str, Any]) -> None:
      result['status'] = 'failed'
      result['error'] = result_lib.error_record('init', RuntimeError('no GPU'))
      result['clips'] = []
      result['summary'] = result_lib.expected_summary(result)

    failed = self.add_run(mode='eager', change=fail)
    first = self.add_run(mode='eager', clip_ms=1000)
    second = self.add_run(mode='eager', clip_ms=1010)
    self.assertEqual(first['run']['config_id'], failed['run']['config_id'])
    text = self.report_text()
    row = self.headline(text)['torch eager [ga]']
    # The latest formal run provides the numbers.
    self.assertEqual(
        f'{_median_total_ms(second) / 1000:.3f}',
        row['end to end s/clip (median)'],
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

    def spoil(result: dict[str, Any]) -> None:
      result['summary']['e2e_ms']['median'] += 1

    bad = self.add_run(mode='compile', cache_state='cold', change=spoil)
    broken_path = os.path.join(self.runs_dir, 'broken', 'result.json')
    os.makedirs(os.path.dirname(broken_path))
    with open(broken_path, 'w', encoding='utf-8') as f:
      f.write('{not json')
    # An archived attempt inside a run directory.
    attempt_dir = os.path.join(
        os.path.dirname(good['_path']), 'attempts', 'attempt_001'
    )
    os.makedirs(attempt_dir)
    result_lib.write_json_atomic(
        os.path.join(attempt_dir, 'result.json'),
        testing.make_result(backend='litert', mode='npu', cache_state='cold'),
    )
    text = self.report_text()
    self.assertIn('1 formal, 0 informal, 0 failed, 2 rejected', text)
    rejected = text.split('## Rejected inputs')[1].split('## ')[0]
    self.assertIn(f'`{bad["_path"]}`', rejected)
    self.assertIn('summary differs', rejected)
    self.assertIn(f'`{broken_path}`', rejected)
    self.assertIn('not valid JSON', rejected)
    self.assertNotIn('attempt_001', text)
    self.assertNotIn('litert npu [ga]', text)
    self.assertEqual(['torch eager [ga]'], list(self.headline(text)))

  def test_different_gpus_and_models_get_their_own_tables(self):
    self.add_run(mode='eager', clip_ms=1000)
    other = self.add_run(mode='eager', gpu_name='Other GPU', clip_ms=2000)
    self.add_run(mode='eager', model='other-model', profile='t5_512')
    text = self.report_text()
    # The same configuration id on another GPU is another row, not a repeat.
    other_rows = _parse_tables(text)[f'Other GPU, {protocol.MODEL}, t5_720p']
    self.assertEqual(1, len(other_rows))
    self.assertEqual(
        f'{_median_total_ms(other) / 1000:.3f}',
        other_rows[0]['end to end s/clip (median)'],
    )
    self.assertEqual('single run', other_rows[0]['repeat spread'])
    self.assertEqual(
        'single run',
        self.headline(text)['torch eager [ga]']['repeat spread'],
    )
    other_model_rows = _parse_tables(text)[f'{_GPU}, other-model, t5_512']
    self.assertEqual(1, len(other_model_rows))
    self.assertEqual('ok', other_model_rows[0]['status'])
    self.assertEqual(
        [
            f'## {_GPU}, other-model, t5_512',
            f'## {_GPU}, {protocol.MODEL}, t5_720p',
            f'## Other GPU, {protocol.MODEL}, t5_720p',
        ],
        [
            line
            for line in text.splitlines()
            if line.startswith('## ')
            and ('t5_720p' in line or 't5_512' in line)
            and 'settings' not in line
        ],
    )

  def test_steady_prefers_warm_run_over_later_cold_run(self):
    self.add_run(
        mode='eager',
        finished_utc='2026-01-02T03:00:00Z',
        change=lambda r: _set_exact_clip_ms(r, 200.0, 500.0, 300.0),
    )
    warm = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        finished_utc='2026-01-02T03:01:00Z',
        init_ms=9000.0,
        change=lambda r: _set_exact_clip_ms(r, 80.0, 200.0, 120.0),
    )
    later_cold = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        finished_utc='2026-01-02T03:02:00Z',
        init_ms=60000.0,
        change=lambda r: _set_exact_clip_ms(r, 82.0, 205.0, 123.0),
    )
    text = self.report_text()
    row = self.headline(text)['litert npu [ga]']
    self.assertEqual('0.400', row['end to end s/clip (median)'])
    self.assertEqual('60.000', row['init cold s'])
    self.assertEqual('9.000', row['init warm s'])
    self.assertEqual('ok', row['status'])
    repeats = {
        r['file']: r['role']
        for r in _parse_tables(text)['Repeats']
        if 'litert' in r['configuration']
    }
    self.assertEqual(
        {
            f'`{warm["_path"]}`': 'numbers of the row',
            f'`{later_cold["_path"]}`': 'repeat',
        },
        repeats,
    )

  def test_offload_and_wall_columns_and_compute_only_speedup(self):
    def set_with_offload(
        result: dict[str, Any],
        encode_ms: float,
        dit_ms: float,
        decode_ms: float,
        offload_ms: float,
    ) -> None:
      total_ms = encode_ms + dit_ms + decode_ms
      for clip in result['clips']:
        if clip['kind'] == 'timed':
          clip['vae_encode_ms'] = encode_ms
          clip['dit_ms'] = dit_ms
          clip['vae_decode_ms'] = decode_ms
          clip['total_ms'] = total_ms
          clip['offload_ms'] = offload_ms
          clip['wall_ms'] = total_ms + offload_ms
      result['summary'] = result_lib.expected_summary(result)

    # Scenario 1 (R3-A3): eager compute 300 ms + offload 400 ms -> wall 700 ms;
    # LiteRT 120 ms (no offload) -> speedup is 300 / 120 = 2.50x.
    self.add_run(
        mode='eager',
        change=lambda r: set_with_offload(r, 100.0, 150.0, 50.0, 400.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(r, 40.0, 60.0, 20.0),
    )
    text = self.report_text()
    table = self.headline(text)
    eager = table['torch eager [ga]']
    litert = table['litert npu [ga]']
    self.assertEqual('0.300', eager['end to end s/clip (median)'])
    self.assertEqual('0.400', eager['offload s/clip'])
    self.assertEqual('0.700', eager['wall s/clip'])
    self.assertEqual('0.120', litert['end to end s/clip (median)'])
    self.assertEqual('-', litert['offload s/clip'])
    self.assertEqual('0.120', litert['wall s/clip'])
    self.assertEqual('2.50x', litert['speedup vs eager (end to end)'])
    ledger = self.ledger()
    offload_entries = [
        e for e in ledger['entries'] if e['column'] == 'offload s/clip'
    ]
    wall_entries = [
        e for e in ledger['entries'] if e['column'] == 'wall s/clip'
    ]
    self.assertEqual(1, len(offload_entries))
    self.assertEqual('0.400', offload_entries[0]['text'])
    self.assertEqual(
        '/summary/offload_ms/median',
        offload_entries[0]['sources'][0]['pointer'],
    )
    self.assertEqual(2, len(wall_entries))
    self.assertEqual({'0.700', '0.120'}, {e['text'] for e in wall_entries})
    self.assert_ledger_recomputes(text)

    # Scenario 2 (H5): eager with offload_ms=4000 ms still uses compute ratio.
    self.runs_dir = os.path.join(self.tmp, 'runs_heavy_offload')
    self.add_run(
        mode='eager',
        change=lambda r: set_with_offload(r, 200.0, 500.0, 300.0, 4000.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(r, 80.0, 200.0, 120.0),
    )
    text_heavy = self.report_text()
    heavy = self.headline(text_heavy)
    self.assertEqual('4.000', heavy['torch eager [ga]']['offload s/clip'])
    self.assertEqual('5.000', heavy['torch eager [ga]']['wall s/clip'])
    self.assertEqual(
        '2.50x', heavy['litert npu [ga]']['speedup vs eager (end to end)']
    )
    self.assert_ledger_recomputes(text_heavy)


class RepeatabilityTest(ReportTestCase):

  def _two_runs(
      self, second_ms: float
  ) -> tuple[str, dict[str, Any], dict[str, Any]]:
    self.add_run(mode='eager', clip_ms=3000)
    self.add_run(mode='eager', clip_ms=3000)
    first = self.add_run(
        backend='litert', mode='npu', cache_state='cold', clip_ms=1000
    )
    second = self.add_run(
        backend='litert', mode='npu', cache_state='warm', clip_ms=second_ms
    )
    return self.report_text(), first, second

  def test_two_runs_within_the_limit(self):
    text, first, second = self._two_runs(1024)
    spread = (_median_total_ms(second) / _median_total_ms(first) - 1) * 100
    self.assertLess(spread, 3.0)
    row = self.headline(text)['litert npu [ga]']
    self.assertEqual(f'{spread:.1f} %', row['repeat spread'])
    self.assertEqual('ok', row['status'])
    claim_rows = _parse_tables(text)['Claim and target band']
    self.assertEqual(1, len(claim_rows))
    self.assertEqual('litert npu [ga]', claim_rows[0]['configuration'])
    self.assertRegex(
        claim_rows[0]['speedup vs eager (end to end)'], r'^\d+\.\d\dx$'
    )
    self.assertEqual('ok', claim_rows[0]['note'])
    self.assertNotIn('left out', self.claim_section(text))
    self.assertEqual(
        '0.0 %', self.headline(text)['torch eager [ga]']['repeat spread']
    )

  def test_two_runs_beyond_the_limit_are_unstable(self):
    text, first, second = self._two_runs(1055)
    spread = (_median_total_ms(second) / _median_total_ms(first) - 1) * 100
    self.assertGreater(spread, 3.0)
    row = self.headline(text)['litert npu [ga]']
    self.assertEqual(f'{spread:.1f} %', row['repeat spread'])
    self.assertEqual('UNSTABLE', row['status'])
    claim = self.claim_section(text)
    self.assertIn('litert npu [ga]: left out, UNSTABLE', claim)
    self.assertNotIn('Claim and target band', _parse_tables(text))

  def test_unstable_eager_baseline_keeps_its_rows_out_of_the_claim(self):
    self.add_run(mode='eager', clip_ms=3000)
    self.add_run(mode='eager', clip_ms=3400)
    self.add_run(backend='litert', mode='npu', cache_state='cold', clip_ms=1000)
    self.add_run(backend='litert', mode='npu', cache_state='warm', clip_ms=1001)
    text = self.report_text()
    claim = self.claim_section(text)
    self.assertIn(
        'litert npu [ga]: left out, UNSTABLE (torch eager [ga];', claim
    )
    self.assertNotIn('Claim and target band', _parse_tables(text))

  def test_single_formal_run(self):
    self.add_run(mode='eager')
    self.add_run(backend='litert', mode='npu', cache_state='cold', clip_ms=400)
    text = self.report_text()
    table = self.headline(text)
    self.assertEqual('single run', table['litert npu [ga]']['repeat spread'])
    self.assertEqual('ok', table['litert npu [ga]']['status'])
    (claim_row,) = _parse_tables(text)['Claim and target band']
    self.assertEqual(
        'single run: litert npu [ga], torch eager [ga]', claim_row['note']
    )

  def test_repeat_spread_limit_boundary_at_three_percent(self):
    cases = (
        ('below_limit', 1029.0, '2.9 %', 'ok', True),
        ('above_limit', 1031.0, '3.1 %', 'UNSTABLE', False),
    )
    for name, second_ms, expected_spread, expected_status, in_claim in cases:
      with self.subTest(name=name):
        self.runs_dir = os.path.join(self.tmp, f'runs_{name}')
        self.add_run(
            mode='eager',
            change=lambda r: _set_exact_clip_ms(r, 600.0, 1500.0, 900.0),
        )
        self.add_run(
            mode='eager',
            change=lambda r: _set_exact_clip_ms(r, 600.0, 1500.0, 900.0),
        )
        self.add_run(
            backend='litert',
            mode='npu',
            cache_state='cold',
            change=lambda r: _set_exact_clip_ms(r, 200.0, 500.0, 300.0),
        )
        self.add_run(
            backend='litert',
            mode='npu',
            cache_state='warm',
            change=lambda r, m=second_ms: _set_exact_clip_ms(
                r, 200.0, m - 500.0, 300.0
            ),
        )
        text = self.report_text()
        row = self.headline(text)['litert npu [ga]']
        self.assertEqual(expected_spread, row['repeat spread'])
        self.assertEqual(expected_status, row['status'])
        tables = _parse_tables(text)
        if in_claim:
          self.assertIn('Claim and target band', tables)
          self.assertNotIn('left out', self.claim_section(text))
        else:
          self.assertNotIn('Claim and target band', tables)
          self.assertIn(
              'litert npu [ga]: left out, UNSTABLE', self.claim_section(text)
          )


class TargetBandTest(ReportTestCase):

  def test_band_function_boundaries(self):
    self.assertEqual('below 2x', report.band(1.999))
    self.assertEqual('2x to 3x', report.band(2.0))
    self.assertEqual('2x to 3x', report.band(3.0))
    self.assertEqual('above 3x', report.band(3.001))

  def test_band_boundaries_and_ms_to_reach_2x_in_report(self):
    # Exact unrounded ratios: 1.999, 2.0, 3.0, 3.001 plus a slower row with a
    # positive ms_to_reach_2x value.
    cases = (
        ('r1999', 199.9, 100.0, '2.00x', 'below 2x', '0.0'),
        ('r2000', 200.0, 100.0, '2.00x', '2x to 3x', '0.0'),
        ('r3000', 300.0, 100.0, '3.00x', '2x to 3x', '0.0'),
        ('r3001', 300.1, 100.0, '3.00x', 'above 3x', '0.0'),
        ('slow', 300.0, 160.0, '1.88x', 'below 2x', '10.0'),
    )
    for name, eager_ms, row_ms, expected_x, expected_band, expected_gap in (
        cases
    ):
      with self.subTest(name=name):
        sub_dir = os.path.join(self.tmp, f'runs_{name}')
        self.runs_dir = sub_dir
        self.add_run(
            mode='eager',
            change=lambda r, m=eager_ms: _set_exact_clip_ms(
                r, m * 0.2, m * 0.5, m * 0.3
            ),
        )
        self.add_run(
            backend='litert',
            mode='npu',
            cache_state='warm',
            change=lambda r, m=row_ms: _set_exact_clip_ms(
                r, m * 0.2, m * 0.5, m * 0.3
            ),
        )
        text = self.report_text()
        (claim_row,) = _parse_tables(text)['Claim and target band']
        self.assertEqual(expected_x, claim_row['speedup vs eager (end to end)'])
        self.assertEqual(expected_band, claim_row['band'])
        self.assertEqual(expected_gap, claim_row['ms to reach 2x'])
        self.assert_ledger_recomputes(text)

    # Also check an unrounded ratio < 2.0 whose gap rounds to 0.1 ms even
    # though the printed speedup rounds to 2.00x (300.0 / 150.1 = 1.998667...).
    self.runs_dir = os.path.join(self.tmp, 'runs_gap01')
    self.add_run(
        mode='eager',
        change=lambda r: _set_exact_clip_ms(r, 100.0, 150.0, 50.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(r, 50.0, 75.1, 25.0),
    )
    text = self.report_text()
    (claim_row,) = _parse_tables(text)['Claim and target band']
    self.assertEqual('2.00x', claim_row['speedup vs eager (end to end)'])
    self.assertEqual('below 2x', claim_row['band'])
    self.assertEqual('0.1', claim_row['ms to reach 2x'])
    self.assert_ledger_recomputes(text)

  def test_e2e_target_scenario_300ms_vs_120ms(self):
    eager = self.add_run(
        mode='eager',
        profile='t5_512',
        change=lambda r: _set_exact_clip_ms(r, 100.0, 150.0, 50.0),
    )
    litert = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        profile='t5_512',
        change=lambda r: _set_exact_clip_ms(r, 40.0, 60.0, 20.0),
    )
    text = self.report_text()
    headline = self.headline(text, 't5_512')['litert npu [ga]']
    self.assertEqual('0.120', headline['end to end s/clip (median)'])
    self.assertEqual('40.0', headline['VAE encode ms'])
    self.assertEqual('60.0', headline['DiT ms'])
    self.assertEqual('20.0', headline['VAE decode ms'])
    self.assertEqual('41.67', headline['output frames/s'])
    self.assertEqual('2.50x', headline['speedup vs eager (end to end)'])
    self.assertEqual('2.50x', headline['speedup vs eager (DiT)'])
    (claim_row,) = _parse_tables(text)['Claim and target band']
    self.assertEqual('2.50x', claim_row['speedup vs eager (end to end)'])
    self.assertEqual('2x to 3x', claim_row['band'])
    self.assertEqual('0.0', claim_row['ms to reach 2x'])
    self.assert_ledger_recomputes(text)

    # Programmatic API (`report.Report`) produces the same figures without CLI.
    built = report.Report(
        runs=[
            report.RunRecord(
                eager['_path'], protocol.sha256_file(eager['_path']), eager
            ),
            report.RunRecord(
                litert['_path'], protocol.sha256_file(litert['_path']), litert
            ),
        ],
    )
    direct_text = built.build()
    self.assertEqual(
        '2.50x',
        self.headline(direct_text, 't5_512')['litert npu [ga]'][
            'speedup vs eager (end to end)'
        ],
    )
    (direct_claim,) = _parse_tables(direct_text)['Claim and target band']
    self.assertEqual('2x to 3x', direct_claim['band'])
    self.assertEqual('0.0', direct_claim['ms to reach 2x'])


class LedgerTest(ReportTestCase):

  def _full_report(self) -> str:
    runs = self.add_matrix('t5_720p', 1.0)
    self.add_run(mode='eager', profile='t5_720p', clip_ms=1003)
    compare = self.add_compare(runs['litert_warm'], runs['eager'])
    self.add_compare(
        runs['compile'],
        runs['eager'],
        psnr=(None, None),
        ssim=(1.0, 1.0),
        temporal_ssim=(1.0, 1.0),
        flicker_ratio=1.0,
        n_identical_frames=25,
    )
    return self.report_text('--compare', os.path.dirname(compare))

  def test_every_entry_recomputes_and_its_text_is_in_the_report(self):
    text = self._full_report()
    ledger = self.ledger()
    self.assertEqual('v2v-bench-ledger/1', ledger['schema'])
    self.assertGreater(len(ledger['entries']), 80)
    formulas = set()
    for entry in ledger['entries']:
      self.assertEqual(
          {'section', 'row', 'column', 'text', 'value', 'sources', 'formula'},
          set(entry) - {'params'},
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
            'per_second',
            'ms_to_target',
        },
        formulas,
    )
    self.assertEqual(formulas | {'quoted'}, set(ledger['formulas']))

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
    self.assertGreater(checked, 80)

  def test_quoted_ledger_entry_records_document_and_formula(self):
    ledger = report.Ledger({})
    text = ledger.quoted(
        'Claim and target band',
        'reference',
        'target speedup',
        2.5,
        'reference_doc',
        'x',
    )
    self.assertEqual('2.50x', text)
    self.assertEqual(
        [{
            'section': 'Claim and target band',
            'row': 'reference',
            'column': 'target speedup',
            'text': '2.50x',
            'value': 2.5,
            'sources': [{'path': 'reference_doc', 'pointer': None}],
            'formula': 'quoted',
        }],
        ledger.entries,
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


class SectionsTest(ReportTestCase):

  def test_settings_table_has_no_empty_cell_and_prints_unknown(self):
    def label(result: dict[str, Any]) -> None:
      result['config']['precision'].update(
          vae_encoder='bf16',
          dit='fp32 weights, bf16 autocast',
          vae_decoder='bf16',
      )
      result['config']['accelerator'].update(
          vae_encoder='pytorch-eager',
          dit='torch.compile',
          vae_decoder='pytorch-eager',
      )
      result['config']['settings'].update({
          'offload': 'none',
          'vae_posterior': 'mode',
          'attention_kernel': 'torch-sdpa (shim)',
          'norm_kernel': 'torch (shim)',
          'cuda_graphs': None,
          'extra_flag': True,
          'disabled_flag': False,
          'nested': {'a': 1},
          'extra_number': 7,
          'fraction': 0.5,
      })
      result['config']['deviations'] = ['D1', 'D2', 'D3', 'D4', 'D5', 'D7']

    self.add_run(mode='eager')
    self.add_run(mode='compile', cache_state='cold', change=label)
    self.add_run(backend='litert', mode='npu', cache_state='cold')
    text = self.report_text()
    title = f'Fair-comparison settings: {_GPU}, {protocol.MODEL}, t5_720p'
    rows = {row['setting']: row for row in _parse_tables(text)[title]}
    for name in (
        'precision.vae_encoder',
        'precision.dit',
        'precision.vae_decoder',
        'accelerator.vae_encoder',
        'accelerator.dit',
        'accelerator.vae_decoder',
        'settings.offload',
        'settings.dit_weights',
        'settings.rope_table',
        'settings.vae_posterior',
        'settings.attention_kernel',
        'settings.norm_kernel',
        'settings.cuda_graphs',
        'steps',
        'frames',
        'deviations',
        'torch version',
        'TensorRT-RTX version',
    ):
      self.assertIn(name, rows)
    for name, row in rows.items():
      self.assertEqual(4, len(row), name)
      for column, cell in row.items():
        self.assertNotEqual('', cell.strip(), (name, column))
    comp = 'torch compile [ga]'
    litert = 'litert npu [ga]'
    self.assertEqual(
        'fp32 weights, bf16 autocast', rows['precision.dit'][comp]
    )
    self.assertEqual('unknown', rows['precision.dit'][litert])
    self.assertEqual('unknown', rows['accelerator.vae_decoder'][litert])
    self.assertEqual('on', rows['settings.extra_flag'][comp])
    self.assertEqual('off', rows['settings.disabled_flag'][comp])
    self.assertEqual('n/a', rows['settings.cuda_graphs'][comp])
    self.assertEqual('{"a": 1}', rows['settings.nested'][comp])
    self.assertEqual('n/a', rows['settings.nested'][litert])
    self.assertEqual('7', rows['settings.extra_number'][comp])
    self.assertEqual('0.500', rows['settings.fraction'][comp])
    self.assertEqual('1', rows['steps'][litert])
    self.assertEqual('5', rows['frames'][litert])
    self.assertEqual('D1, D2, D3, D4, D5, D7', rows['deviations'][comp])
    self.assertEqual('none', rows['deviations'][litert])

  def test_tensorrt_and_torch_versions(self):
    def eager_with_trt_installed(result: dict[str, Any]) -> None:
      result['config']['accelerator'] = {
          'vae_encoder': 'pytorch-eager',
          'dit': 'pytorch-eager',
          'vae_decoder': 'pytorch-eager',
      }
      result['software']['packages'] = {
          'torch': '2.14.1+cu126',
          'tensorrt-rtx': None,
          'tensorrt-rtx-cu12': '1.6.1.120',
      }

    def trt_package_run(result: dict[str, Any]) -> None:
      result['config']['accelerator']['dit'] = 'tensorrt-rtx'
      result['software']['packages'] = {
          'torch': '2.14.1+cu126',
          'tensorrt-rtx-cu12': '1.6.1.120',
      }

    def runner_version(result: dict[str, Any]) -> None:
      result['software']['runner'] = {
          'tensorrt_rtx': {'runtime_version': '1.8.1.40'}
      }

    self.add_run(mode='eager', change=eager_with_trt_installed)
    self.add_run(
        mode='compile',
        variant='trtpkg',
        cache_state='cold',
        change=trt_package_run,
    )
    self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=runner_version
    )
    text = self.report_text()
    title = f'Fair-comparison settings: {_GPU}, {protocol.MODEL}, t5_720p'
    rows = {row['setting']: row for row in _parse_tables(text)[title]}
    self.assertEqual('n/a', rows['TensorRT-RTX version']['torch eager [ga]'])
    self.assertEqual(
        '1.6.1.120 (tensorrt-rtx-cu12)',
        rows['TensorRT-RTX version']['torch compile trtpkg [ga]'],
    )
    self.assertEqual(
        '1.8.1.40', rows['TensorRT-RTX version']['litert npu [ga]']
    )
    self.assertEqual(
        '2.14.1+cu126', rows['torch version']['torch eager [ga]']
    )
    self.assertEqual('n/a', rows['torch version']['litert npu [ga]'])
    self.assertIn(
        'rows use different TensorRT-RTX versions: 1.6.1.120'
        ' (tensorrt-rtx-cu12), 1.8.1.40.',
        text,
    )

  def test_claim_text_and_source(self):
    self.add_run(mode='eager')
    default = self.report_text()
    self.assertIn(
        f'Claim ({report.DEFAULT_CLAIM_SOURCE}): {report.DEFAULT_CLAIM_TEXT}.',
        default,
    )
    custom = self.report_text(
        '--claim_text',
        'a claim with "quotes" & 3x numbers',
        '--claim_source',
        'someone, somewhere',
    )
    self.assertIn(
        'Claim (someone, somewhere): a claim with "quotes" & 3x numbers.',
        custom,
    )

  def test_compare_files_fill_the_agreement_columns(self):
    runs = self.add_matrix('t5_720p', 1.0)
    without = self.headline(self.report_text())
    for row in without.values():
      self.assertEqual('-', row['PSNR vs eager dB (median, min)'])
      self.assertEqual('-', row['SSIM vs eager (median, min)'])
      self.assertEqual('-', row['temporal SSIM vs eager (median)'])
      self.assertEqual('-', row['parity'])
    compare = self.add_compare(runs['litert_warm'], runs['eager'])
    # Also write a contact strip PNG beside the compare file.
    strip_path = os.path.join(
        os.path.dirname(compare),
        f'strip__{runs["litert_warm"]["run"]["config_id"]}__vs__'
        f'{runs["eager"]["run"]["config_id"]}__clip002.png',
    )
    with open(strip_path, 'wb') as f:
      f.write(b'\x89PNG')
    # Identical compare with null temporal stats (one-frame clip case).
    self.add_compare(
        runs['compile'],
        runs['eager'],
        psnr=(None, None),
        ssim=(1.0, 1.0),
        temporal_ssim=None,
        temporal_psnr=None,
        flicker_ratio=None,
        n_clips=5,
        n_frames=5,
        n_identical_frames=5,
    )
    text = self.report_text('--compare', os.path.dirname(compare))
    table = self.headline(text)
    litert = table['litert npu [ga]']
    self.assertEqual('31.25, 28.50', litert['PSNR vs eager dB (median, min)'])
    self.assertEqual('0.9512, 0.9004', litert['SSIM vs eager (median, min)'])
    self.assertEqual('0.9123', litert['temporal SSIM vs eager (median)'])
    self.assertEqual('strict', litert['parity'])
    comp = table['torch compile [ga]']
    self.assertEqual('identical', comp['PSNR vs eager dB (median, min)'])
    self.assertEqual('1.0000, 1.0000', comp['SSIM vs eager (median, min)'])
    self.assertEqual('-', comp['temporal SSIM vs eager (median)'])
    self.assertEqual('identical', comp['parity'])
    self.assertEqual(
        '-', table['torch eager [ga]']['SSIM vs eager (median, min)']
    )
    agreement = _parse_tables(text)['Video agreement']
    self.assertEqual(2, len(agreement))
    by_test = {row['test']: row for row in agreement}
    litert_ag = by_test[f'`{runs["litert_warm"]["run"]["config_id"]}`']
    self.assertEqual('5', litert_ag['clips'])
    self.assertEqual('25', litert_ag['frames'])
    self.assertEqual('0.985', litert_ag['flicker ratio (median)'])
    self.assertEqual('strict', litert_ag['parity'])
    self.assertEqual(f'`{strip_path}`', litert_ag['contact strips'])
    comp_ag = by_test[f'`{runs["compile"]["run"]["config_id"]}`']
    self.assertEqual('-', comp_ag['temporal SSIM (median)'])
    self.assertEqual('-', comp_ag['flicker ratio (median)'])
    self.assertEqual('identical', comp_ag['parity'])
    self.assertEqual('n/a', comp_ag['contact strips'])
    # A single compare file can also be named directly.
    text = self.report_text('--compare', compare)
    self.assertEqual(1, len(_parse_tables(text)['Video agreement']))

  def test_same_inputs_give_the_same_report(self):
    runs = self.add_matrix('t5_720p', 1.0)
    compare = self.add_compare(runs['litert_warm'], runs['eager'])
    first = self.report_text('--compare', compare)
    first_ledger = self.ledger()
    second = self.report_text('--compare', compare)
    second_ledger = self.ledger()

    def stable(text: str) -> list[str]:
      return [
          line
          for line in text.splitlines()
          if not line.startswith('Generated: ')
      ]

    self.assertEqual(stable(first), stable(second))
    self.assertEqual(len(first.splitlines()), len(stable(first)) + 1)
    self.assertEqual(first_ledger['entries'], second_ledger['entries'])

  def test_warnings_and_input_mismatches_are_caveats(self):
    def warn(result: dict[str, Any]) -> None:
      result['warnings'] = ['GPU_SHARED', 'WARM_RUN_COMPILED_PARTITIONS']

    def other_inputs(result: dict[str, Any]) -> None:
      result['inputs']['content_id'] = 'f' * 64
      result['config']['settings']['vae_posterior'] = 'sample'

    self.add_run(mode='eager', change=warn)
    self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=other_inputs
    )
    text = self.report_text()
    caveats = self.caveats_section(text)
    self.assertIn('GPU_SHARED, WARM_RUN_COMPILED_PARTITIONS', caveats)
    self.assertIn('rows were generated from different inputs', caveats)
    self.assertIn('rows use different vae_posterior settings', caveats)
    for tag in ('D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D8', 'M14'):
      self.assertIn(tag, caveats)
    self.assertIn(
        'Speedups compare compute time only (VAE encode + DiT + VAE decode).'
        ' Moving models between devices is reported as offload and is never'
        ' counted for or against a backend.',
        caveats,
    )

  def test_software_table_identifies_the_benchmark_files(self):
    def older_copy(result: dict[str, Any]) -> None:
      result['software']['bench_files'] = {
          'bench_seedvr2_torch.py': 'ef' * 32,
          'protocol.py': 'cd' * 32,
      }

    def empty_record(result: dict[str, Any]) -> None:
      result['software']['bench_files'] = {}

    current = self.add_run(mode='eager')
    self.add_run(mode='compile', cache_state='cold', change=older_copy)
    self.add_run(mode='compile', cache_state='warm')
    self.add_run(
        backend='litert', mode='npu', cache_state='warm', change=empty_record
    )
    text = self.report_text()

    def expected_id(files: dict[str, str]) -> str:
      canonical = json.dumps(sorted(files.items()), separators=(',', ':'))
      return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    current_id = expected_id(current['software']['bench_files'])
    older_id = expected_id(
        {'bench_seedvr2_torch.py': 'ef' * 32, 'protocol.py': 'cd' * 32}
    )
    self.assertNotEqual(current_id, older_id)
    rows = {
        row['configuration']: row['benchmark files']
        for row in _parse_tables(text)['Software']
    }
    by_mode = {
        mode: next(cell for name, cell in rows.items() if f'-{mode}-' in name)
        for mode in ('eager', 'compile', 'npu')
    }
    self.assertEqual(f'`{current_id}`', by_mode['eager'])
    # The cold run and the warm run of one row came from different copies.
    self.assertEqual(
        ', '.join(f'`{version}`' for version in sorted([current_id, older_id])),
        by_mode['compile'],
    )
    self.assertEqual('`not recorded`', by_mode['npu'])
    caveats = self.caveats_section(text)
    self.assertIn(
        'The runs were made with different copies of the benchmark files',
        caveats,
    )
    self.assertIn(f'`{current_id}` (2 runs)', caveats)
    self.assertIn(f'`{older_id}` (1 run)', caveats)
    self.assertIn('`not recorded` (1 run)', caveats)

  def test_one_copy_of_the_benchmark_files_is_no_caveat(self):
    self.add_run(mode='eager')
    self.add_run(mode='compile', cache_state='warm')
    text = self.report_text()
    self.assertNotIn('different copies of the benchmark files', text)

  def test_sources_list_every_input_with_its_sha256(self):
    runs = self.add_matrix('t5_720p', 1.0)
    compare = self.add_compare(runs['litert_warm'], runs['eager'])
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

  def test_different_step_counts_in_one_group_is_a_caveat(self):
    self.add_run(mode='eager', steps=1)
    self.add_run(
        backend='litert', mode='npu', cache_state='warm', steps=4
    )
    expected = (
        f'- {_GPU}, {protocol.MODEL}, t5_720p: rows use different step counts:'
        ' 1, 4; their per-clip times are not comparable.'
    )
    self.assertIn(expected, self.report_text())
    self.assertIn(expected, self.report_text('--include_informal'))


class VideoMismatchTest(ReportTestCase):

  def test_low_ssim_marks_row_video_mismatch_and_omits_speedups(self):
    eager = self.add_run(mode='eager', clip_ms=1000)
    self.add_run(mode='eager', clip_ms=1004)
    bad = self.add_run(
        backend='litert',
        mode='npu',
        variant='badcache',
        cache_state='warm',
        clip_ms=500,
    )
    good = self.add_run(mode='compile', cache_state='warm', clip_ms=800)
    compare_bad = self.add_compare(
        bad,
        eager,
        psnr=(9.10, 7.31),
        ssim=(0.12, 0.05),
        temporal_ssim=(0.15, 0.10),
    )
    self.add_compare(
        good,
        eager,
        psnr=(33.43, 25.39),
        ssim=(0.9776, 0.9302),
        temporal_ssim=(0.9500, 0.9200),
    )
    text = self.report_text('--compare', os.path.dirname(compare_bad))

    table = self.headline(text)
    bad_row = table['litert npu badcache [ga]']
    self.assertEqual('VIDEO MISMATCH', bad_row['status'])
    self.assertEqual('mismatch', bad_row['parity'])
    self.assertEqual(
        'n/a (video mismatch)', bad_row['speedup vs eager (end to end)']
    )
    self.assertEqual('n/a (video mismatch)', bad_row['speedup vs eager (DiT)'])
    self.assertEqual(
        f'{_median_total_ms(bad) / 1000:.3f}',
        bad_row['end to end s/clip (median)'],
    )
    self.assertEqual('9.10, 7.31', bad_row['PSNR vs eager dB (median, min)'])
    self.assertEqual('0.1200, 0.0500', bad_row['SSIM vs eager (median, min)'])
    self.assertEqual('0.1500', bad_row['temporal SSIM vs eager (median)'])

    claim = self.claim_section(text)
    self.assertIn(
        f'- {_GPU}, {protocol.MODEL}, t5_720p: litert npu badcache [ga]:'
        ' left out, VIDEO MISMATCH (median SSIM against the eager row below'
        " 0.30; its clips do not match the eager row's).",
        claim,
    )
    claim_configs = [
        row['configuration']
        for row in _parse_tables(text)['Claim and target band']
    ]
    self.assertNotIn('litert npu badcache [ga]', claim_configs)
    self.assertIn('torch compile [ga]', claim_configs)

    caveats = self.caveats_section(text)
    self.assertIn(
        f'- {_GPU}, {protocol.MODEL}, t5_720p: `litert npu badcache [ga]` is'
        " VIDEO MISMATCH: its clips do not match the eager row's (median SSIM"
        ' below 0.30; the values are in the headline table). Its timings are'
        " not results for the benchmark's clips, so it has no speedup and is"
        ' left out of the claim section.',
        caveats,
    )

    self.assert_ledger_recomputes(text)
    bad_speedup_entries = [
        entry
        for entry in self.ledger()['entries']
        if 'badcache' in entry['row'] and 'speedup' in entry['column']
    ]
    self.assertEqual([], bad_speedup_entries)

  def test_ssim_threshold_boundary(self):
    eager = self.add_run(mode='eager', clip_ms=1000)
    self.add_run(mode='eager', clip_ms=1002)
    at_limit = self.add_run(
        backend='litert',
        mode='npu',
        variant='atlimit',
        cache_state='warm',
        clip_ms=500,
    )
    below_limit = self.add_run(
        backend='litert',
        mode='npu',
        variant='below',
        cache_state='warm',
        clip_ms=500,
    )
    compare = self.add_compare(
        at_limit, eager, psnr=(18.0, 15.0), ssim=(0.30, 0.25)
    )
    self.add_compare(
        below_limit, eager, psnr=(17.9, 15.0), ssim=(0.2999, 0.25)
    )
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text)
    ok_row = table['litert npu atlimit [ga]']
    self.assertEqual('ok', ok_row['status'])
    self.assertEqual('loose', ok_row['parity'])
    self.assertRegex(ok_row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$')
    self.assertRegex(ok_row['speedup vs eager (DiT)'], r'^\d+\.\d\dx$')

    bad_row = table['litert npu below [ga]']
    self.assertEqual('VIDEO MISMATCH', bad_row['status'])
    self.assertEqual('mismatch', bad_row['parity'])
    self.assertEqual(
        'n/a (video mismatch)', bad_row['speedup vs eager (end to end)']
    )
    self.assertEqual('n/a (video mismatch)', bad_row['speedup vs eager (DiT)'])

    claim_configs = [
        row['configuration']
        for row in _parse_tables(text)['Claim and target band']
    ]
    self.assertIn('litert npu atlimit [ga]', claim_configs)
    self.assertNotIn('litert npu below [ga]', claim_configs)
    self.assert_ledger_recomputes(text)

  def test_unchanged_for_uncompared_identical_and_eager_rows(self):
    eager = self.add_run(mode='eager', clip_ms=1000)
    self.add_run(mode='eager', clip_ms=1002)
    uncompared = self.add_run(
        backend='litert', mode='npu', cache_state='warm', clip_ms=500
    )
    identical = self.add_run(mode='compile', cache_state='warm', clip_ms=800)
    # Even a low-SSIM compare targeting the eager row itself never flags eager.
    compare = self.add_compare(
        identical,
        eager,
        psnr=(None, None),
        ssim=(1.0, 1.0),
        temporal_ssim=(1.0, 1.0),
        n_identical_frames=25,
    )
    self.add_compare(eager, eager, psnr=(8.0, 7.0), ssim=(0.1, 0.05))
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text)
    for label in (
        'torch eager [ga]',
        'litert npu [ga]',
        'torch compile [ga]',
    ):
      row = table[label]
      self.assertEqual('ok', row['status'], label)
      self.assertRegex(
          row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$', label
      )
      self.assertRegex(row['speedup vs eager (DiT)'], r'^\d+\.\d\dx$', label)
    self.assertEqual(
        '-', table['litert npu [ga]']['PSNR vs eager dB (median, min)']
    )
    self.assertEqual(
        '-', table['litert npu [ga]']['SSIM vs eager (median, min)']
    )
    self.assertEqual('-', table['litert npu [ga]']['parity'])
    self.assertEqual(
        'identical',
        table['torch compile [ga]']['PSNR vs eager dB (median, min)'],
    )
    self.assertEqual(
        '1.0000, 1.0000',
        table['torch compile [ga]']['SSIM vs eager (median, min)'],
    )
    self.assertEqual('identical', table['torch compile [ga]']['parity'])
    self.assertNotIn('left out, VIDEO MISMATCH', self.claim_section(text))
    self.assertNotIn('is VIDEO MISMATCH', self.caveats_section(text))
    self.assertEqual(uncompared['config']['mode'], 'npu')

  def test_mismatch_takes_precedence_over_unstable_and_preserves_siblings(self):
    eager = self.add_run(mode='eager', clip_ms=1000)
    self.add_run(mode='eager', clip_ms=1002)
    self.add_run(
        backend='litert',
        mode='npu',
        variant='badcache',
        cache_state='cold',
        clip_ms=500,
    )
    bad_warm = self.add_run(
        backend='litert',
        mode='npu',
        variant='badcache',
        cache_state='warm',
        clip_ms=600,
    )
    sibling = self.add_run(mode='compile', cache_state='warm', clip_ms=800)
    self.add_run(mode='compile', cache_state='cold', clip_ms=802)
    compare = self.add_compare(
        bad_warm, eager, psnr=(9.0, 7.5), ssim=(0.12, 0.05)
    )
    self.add_compare(sibling, eager, psnr=(33.0, 25.0), ssim=(0.98, 0.93))
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text)
    bad_row = table['litert npu badcache [ga]']
    self.assertEqual('VIDEO MISMATCH', bad_row['status'])
    self.assertEqual(
        'n/a (video mismatch)', bad_row['speedup vs eager (end to end)']
    )
    self.assertEqual('n/a (video mismatch)', bad_row['speedup vs eager (DiT)'])

    sibling_row = table['torch compile [ga]']
    self.assertEqual('ok', sibling_row['status'])
    self.assertRegex(
        sibling_row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$'
    )
    self.assertRegex(sibling_row['speedup vs eager (DiT)'], r'^\d+\.\d\dx$')

    claim = self.claim_section(text)
    self.assertIn(
        'litert npu badcache [ga]: left out, VIDEO MISMATCH', claim
    )
    self.assertNotIn('litert npu badcache [ga]: left out, UNSTABLE', claim)
    claim_configs = [
        row['configuration']
        for row in _parse_tables(text)['Claim and target band']
    ]
    self.assertEqual(['torch compile [ga]'], claim_configs)

  def test_fixed_caveat_present_in_every_report(self):
    expected = (
        'Whether a row generated the right clips is checked only where a'
        ' compare file against the eager row is given (compare_videos.py). A'
        ' row whose median SSIM against eager is below 0.30 is marked VIDEO'
        ' MISMATCH: unrelated clips and noise score below that value, while'
        ' valid accelerated or quantized runs score well above it. A dash in'
        ' the PSNR, SSIM, temporal SSIM and parity columns means the clips of'
        ' that row were not checked.'
    )
    eager = self.add_run(mode='eager', clip_ms=1000)
    self.assertIn(expected, self.report_text())
    other = self.add_run(mode='compile', cache_state='warm', clip_ms=800)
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
      self.assertEqual('v2v-bench-ledger/1', json.load(f)['schema'])

  def test_ledger_directory_is_created(self):
    self.add_run(mode='eager')
    ledger = os.path.join(self.tmp, 'new dir', 'deeper', 'ledger.json')
    status, stdout, stderr = self.run_report('--ledger', ledger)
    self.assertEqual(0, status, stderr)
    self.assertIn(f'LEDGER {ledger}', stdout)
    self.assertTrue(os.path.isfile(self.out))
    with open(ledger, encoding='utf-8') as f:
      self.assertEqual('v2v-bench-ledger/1', json.load(f)['schema'])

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
    good: dict[str, Any] = {
        'schema': 'v2v-bench-compare/1',
        'ref': {'config_id': 'a', 'result_sha256': 'b' * 64},
        'test': {'config_id': 'c', 'result_sha256': 'd' * 64},
        'summary': {
            'n_clips': 5,
            'n_frames': 25,
            'n_identical_frames': 0,
            'psnr_db': {'median': 30.0, 'min': 28.0, 'mean': 29.0},
            'ssim': {'median': 0.9, 'min': 0.8, 'mean': 0.85},
            'temporal_psnr_db': {'median': 31.0, 'min': 29.0},
            'temporal_ssim': {'median': 0.88, 'min': 0.82},
            'flicker_ratio': {'median': 1.0},
            'parity_level': 'strict',
        },
    }
    path = os.path.join(self.tmp, 'compare__bad.json')

    def status_for(document: dict[str, Any]) -> tuple[int, str]:
      with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f)
      status, _, stderr = self.run_report('--compare', path)
      return status, stderr

    self.assertEqual(0, status_for(good)[0])
    # Top-level null for psnr_db / temporal_ssim / flicker_ratio also works.
    self.assertEqual(
        0,
        status_for({
            **good,
            'summary': {
                **good['summary'],
                'psnr_db': None,
                'temporal_ssim': None,
                'flicker_ratio': None,
            },
        })[0],
    )
    cases = {
        'schema only': ({'schema': 'v2v-bench-compare/1'}, '`test`'),
        'test is a list': ({**good, 'test': []}, '`test` is not an object'),
        'no sha256': (
            {**good, 'ref': {'config_id': 'a'}},
            '`ref.result_sha256` is not a string',
        ),
        'summary is null': ({**good, 'summary': None}, '`summary`'),
        'n_clips is text': (
            {**good, 'summary': {**good['summary'], 'n_clips': 'five'}},
            '`summary.n_clips` is not a count',
        ),
        'n_frames is float': (
            {**good, 'summary': {**good['summary'], 'n_frames': 1.5}},
            '`summary.n_frames` is not a count',
        ),
        'n_identical_frames is bool': (
            {
                **good,
                'summary': {**good['summary'], 'n_identical_frames': True},
            },
            '`summary.n_identical_frames` is not a count',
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
        'temporal_ssim missing': (
            {
                **good,
                'summary': {
                    key: value
                    for key, value in good['summary'].items()
                    if key != 'temporal_ssim'
                },
            },
            '`summary.temporal_ssim` is missing',
        ),
        'flicker_ratio bad': (
            {
                **good,
                'summary': {
                    **good['summary'],
                    'flicker_ratio': {'median': 'fast'},
                },
            },
            '`summary.flicker_ratio.median`',
        ),
        'bad parity_level': (
            {
                **good,
                'summary': {**good['summary'], 'parity_level': 'unknown'},
            },
            '`summary.parity_level`',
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
    ):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_report(*extra, results=results)
        self.assertEqual(3, status)
        self.assertIn('no such file or directory', stderr)
    self.assertFalse(os.path.exists(self.out))

  def test_compare_file_of_another_schema_exits_3(self):
    self.add_run(mode='eager')
    path = os.path.join(self.tmp, 'compare__x.json')
    with open(path, 'w', encoding='utf-8') as f:
      json.dump({'schema': 'something-else/1'}, f)
    status, _, stderr = self.run_report('--compare', path)
    self.assertEqual(3, status)
    self.assertIn('not a v2v-bench-compare/1 file', stderr)

  def test_compare_file_with_nan_exits_3(self):
    self.add_run(mode='eager')
    path = os.path.join(self.tmp, 'compare__nan.json')
    with open(path, 'w', encoding='utf-8') as f:
      f.write('{"schema": "v2v-bench-compare/1", "x": NaN}')
    status, _, stderr = self.run_report('--compare', path)
    self.assertEqual(3, status)
    self.assertIn(path, stderr)
    self.assertNotIn('Traceback', stderr)

  def test_directory_without_results_still_gives_a_report(self):
    os.makedirs(self.runs_dir)
    text = self.report_text()
    self.assertIn('0 formal, 0 informal, 0 failed, 0 rejected', text)
    self.assertIn('No input file was usable.', text)

  def test_result_file_can_be_named_directly(self):
    run = self.add_run(mode='eager')
    self.add_run(mode='compile', cache_state='cold')
    text = self.report_text(results=[run['_path']])
    self.assertEqual(['torch eager [ga]'], list(self.headline(text)))


if __name__ == '__main__':
  unittest.main()
