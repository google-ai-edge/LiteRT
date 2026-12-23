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
import hashlib
import io
import json
import os
import re
import statistics
import tempfile
from typing import Any
import unittest

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import report
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import testing

_GPU = 'Fake GPU 9000'
_MODEL = protocol.MODEL
_DEFAULT_PROFILE = protocol.PRESETS['f25_512x768']
_TEXT_COLUMNS = frozenset((
    'configuration',
    'cache',
    'status',
    'method',
    'file',
    'role',
    'finished',
    'test',
    'reference',
    'comparable',
    'parity',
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
    'n/a (not comparable)',
    'n/a',
    'not trustworthy',
    'unknown',
    'on',
    'off',
    'none',
))
_NUMBER = re.compile(r'^-?\d+(\.\d+)?( %|x)?$')


def _median_total_ms(res: dict[str, Any]) -> float:
  return statistics.median(
      clip['total_ms'] for clip in res['clips'] if clip['kind'] == 'timed'
  )


def _median_exec_ms(res: dict[str, Any]) -> float:
  return statistics.median(
      clip['exec_ms'] for clip in res['clips'] if clip['kind'] == 'timed'
  )


def _median_step_ms(res: dict[str, Any]) -> float:
  return statistics.median(
      statistics.fmean(clip['denoise_step_ms'])
      for clip in res['clips']
      if clip['kind'] == 'timed'
  )


def _pointer(document: Any, pointer: str) -> Any:
  """An independent JSON pointer resolver written for the test."""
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
  if formula == 'sum_ms_to_s':
    return sum(values) / 1000.0
  if formula == 'ratio':
    return values[0] / values[1]
  if formula == 'spread_pct':
    return (max(values) / min(values) - 1.0) * 100.0
  if formula == 'per_second':
    return values[0] / (values[1] / 1000.0)
  if formula == 'rtf':
    return (values[0] / values[1]) / (values[2] / 1000.0)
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


def _set_exact_clip_ms(
    res: dict[str, Any],
    timed_totals_ms: list[float],
    load_ms: float | None = 0.0,
    unload_ms: float | None = 0.0,
) -> None:
  """Sets exact per-clip totals (recomputing summary) for boundary tests."""
  timed_idx = 0
  for clip in res['clips']:
    if clip['kind'] != 'timed':
      continue
    total = timed_totals_ms[timed_idx]
    timed_idx += 1
    l_ms = 0.0 if load_ms is None else load_ms
    u_ms = 0.0 if unload_ms is None else unload_ms
    exec_ms = total - l_ms - u_ms
    steps = len(clip['denoise_step_ms'])
    clip['text_encode_ms'] = exec_ms * 0.1
    clip['denoise_ms'] = exec_ms * 0.7
    clip['denoise_step_ms'] = [clip['denoise_ms'] / steps] * steps
    clip['upscale_ms'] = None
    clip['video_vae_decode_ms'] = exec_ms * 0.15
    clip['audio_vae_decode_ms'] = exec_ms * 0.05
    clip['exec_ms'] = (
        clip['text_encode_ms']
        + clip['denoise_ms']
        + clip['video_vae_decode_ms']
        + clip['audio_vae_decode_ms']
    )
    clip['load_ms'] = load_ms
    clip['unload_ms'] = unload_ms
    clip['other_ms'] = (
        total - clip['exec_ms'] - l_ms - u_ms
        if (load_ms is not None and unload_ms is not None)
        else None
    )
    clip['total_ms'] = total
  res['summary'] = result_mod.expected_summary(res)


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
    res = testing.make_result(**arguments)
    if change is not None:
      change(res)
    directory = os.path.join(self.runs_dir, name or f'run{self._counter:02d}')
    os.makedirs(directory)
    path = os.path.join(directory, 'result.json')
    result_mod.write_json_atomic(path, res)
    return {**res, '_path': path}

  def add_compare(
      self,
      test: dict[str, Any],
      reference: dict[str, Any],
      *,
      comparable: bool = True,
      incomparable_reason: str | None = None,
      psnr: tuple[float | None, float | None] = (32.5, 30.1),
      ssim: tuple[float | None, float | None] = (0.94, 0.91),
      temporal_psnr: tuple[float | None, float | None] = (31.0, 29.0),
      temporal_ssim: tuple[float | None, float | None] = (0.92, 0.88),
      flicker_ratio: float | None = 1.01,
      n_clips: int = 5,
      n_frames: int = 125,
      n_identical_frames: int = 0,
      audio_snr: tuple[float | None, float | None] = (25.0, 22.0),
      audio_mae: tuple[float | None, float | None] = (1.2, 1.8),
      audio_pearson: tuple[float | None, float | None] = (0.96, 0.94),
      audio_identical_clips: int = 0,
      include_audio: bool = True,
      parity_level: str | None = 'AUTO',
      audio_parity_level: str | None = 'AUTO',
      filename: str | None = None,
  ) -> str:
    """Writes a `t2v-bench-compare/1` compare file."""

    def record(res: dict[str, Any]) -> dict[str, Any]:
      with open(res['_path'], 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
      return {
          'config_id': res['run']['config_id'],
          'result_path': res['_path'],
          'result_sha256': digest,
          'run_id': res['run']['run_id'],
          'model': res['config']['model'],
          'profile': res['config']['profile'],
          'pipeline': res['config']['pipeline'],
          'noise_contract': res['config']['noise_contract'],
          'gpu': res['gpu']['name'],
      }

    audio_summary: dict[str, Any] | None = None
    if include_audio:
      audio_summary = {
          'n_clips': n_clips,
          'n_identical_clips': audio_identical_clips,
          'snr_db': {'median': audio_snr[0], 'min': audio_snr[1]},
          'log_mel_mae_db': {'median': audio_mae[0], 'max': audio_mae[1]},
          'pearson_r': {'median': audio_pearson[0], 'min': audio_pearson[1]},
      }
    summary: dict[str, Any] = {
        'comparable': comparable,
        'incomparable_reason': incomparable_reason,
        'n_clips': n_clips,
        'n_frames': n_frames,
        'n_identical_frames': n_identical_frames,
        'psnr_db': {'median': psnr[0], 'min': psnr[1], 'mean': psnr[0]},
        'ssim': {'median': ssim[0], 'min': ssim[1], 'mean': ssim[0]},
        'temporal_psnr_db': {
            'median': temporal_psnr[0],
            'min': temporal_psnr[1],
        },
        'temporal_ssim': {
            'median': temporal_ssim[0],
            'min': temporal_ssim[1],
        },
        'flicker_ratio': {'median': flicker_ratio},
        'audio': audio_summary,
    }
    if not comparable:
      summary['parity_level'] = None
      summary['audio_parity_level'] = None
    else:
      if parity_level == 'AUTO':
        summary['parity_level'] = protocol.parity_level(summary)
      else:
        summary['parity_level'] = parity_level
      if audio_parity_level == 'AUTO':
        summary['audio_parity_level'] = (
            protocol.audio_parity_level(audio_summary)
            if audio_summary is not None
            else None
        )
      else:
        summary['audio_parity_level'] = audio_parity_level

    document = {
        'schema': report.COMPARE_SCHEMA,
        'reference': record(reference),
        'test': record(test),
        'comparable': comparable,
        'incomparable_reason': incomparable_reason,
        'clips': [],
        'summary': summary,
    }
    directory = os.path.join(self.tmp, 'compare dir')
    os.makedirs(directory, exist_ok=True)
    name = filename or (
        f'compare__{test["run"]["config_id"]}__vs__'
        f'{reference["run"]["config_id"]}.json'
    )
    path = os.path.join(directory, name)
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
      self, text: str, profile_name: str = 'f25_512x768', gpu: str = _GPU
  ) -> dict[str, dict[str, str]]:
    """Returns the headline table of a profile, keyed by configuration label."""
    title = f'{gpu}, {_MODEL}, {profile_name}'
    rows = _parse_tables(text)[title]
    return {row['configuration']: row for row in rows}

  def add_matrix(
      self, profile: protocol.Profile, scale: float = 1.0
  ) -> dict[str, dict[str, Any]]:
    """Adds eager_fp8, eager_stream, litert cold+warm, and litert noload."""
    return {
        'eager': self.add_run(
            backend='torch',
            mode='eager_fp8',
            profile=profile,
            exec_ms=3000.0 * scale,
            load_ms=700.0 * scale,
            unload_ms=300.0 * scale,
            init_ms=1500.0,
        ),
        'stream': self.add_run(
            backend='torch',
            mode='eager_stream',
            profile=profile,
            exec_ms=6000.0 * scale,
            load_ms=2000.0 * scale,
            unload_ms=1000.0 * scale,
            init_ms=1200.0,
        ),
        'litert_cold': self.add_run(
            backend='litert',
            mode='npu',
            cache_state='cold',
            profile=profile,
            exec_ms=1010.0 * scale,
            load_ms=405.0 * scale,
            unload_ms=205.0 * scale,
            init_ms=60000.0,
        ),
        'litert_warm': self.add_run(
            backend='litert',
            mode='npu',
            cache_state='warm',
            profile=profile,
            exec_ms=1000.0 * scale,
            load_ms=400.0 * scale,
            unload_ms=200.0 * scale,
            init_ms=9000.0,
        ),
        'litert_noload': self.add_run(
            backend='litert',
            mode='npu',
            variant='noload',
            cache_state='warm',
            profile=profile,
            exec_ms=1600.0 * scale,
            load_ms=None,
            unload_ms=None,
            init_ms=8000.0,
        ),
    }


class HeadlineTest(ReportTestCase):

  def test_one_headline_table_per_profile_with_exact_columns_and_metrics(self):
    p_small = protocol.PRESETS['f25_512x768']
    p_large = protocol.PRESETS['f121_512x768']
    matrices = {
        p_small: self.add_matrix(p_small, 1.0),
        p_large: self.add_matrix(p_large, 4.0),
    }
    text = self.report_text()
    titles = [
        line[3:]
        for line in text.splitlines()
        if line.startswith(f'## {_GPU}, ')
    ]
    self.assertEqual(
        [
            f'{_GPU}, {_MODEL}, f121_512x768',
            f'{_GPU}, {_MODEL}, f25_512x768',
        ],
        titles,
    )
    # Verify exact column order on the headline table.
    header_line = next(
        line
        for line in text.splitlines()
        if line.startswith('| configuration |')
    )
    self.assertEqual(
        list(report._HEADLINE_HEADERS), header_line[2:-2].split(' | ')
    )

    for prof, runs in matrices.items():
      table = self.headline(text, prof.name)
      self.assertEqual(
          [
              'litert npu [lab]',
              'litert npu noload [lab]',
              'torch eager_fp8 [lab]',
              'torch eager_stream [lab]',
          ],
          sorted(table),
      )
      eager_ms = _median_total_ms(runs['eager'])
      eager_exec = _median_exec_ms(runs['eager'])
      eager_step = _median_step_ms(runs['eager'])
      clip_s = prof.frames / prof.fps
      for label, key in (
          ('torch eager_fp8 [lab]', 'eager'),
          ('torch eager_stream [lab]', 'stream'),
          ('litert npu [lab]', 'litert_warm'),
          ('litert npu noload [lab]', 'litert_noload'),
      ):
        row = table[label]
        summary = runs[key]['summary']
        median_ms = _median_total_ms(runs[key])
        self.assertEqual(
            f'{median_ms / 1000:.3f}', row['end to end s/clip (median)'], label
        )
        self.assertEqual(
            f'{summary["exec_ms"]["median"] / 1000:.3f}',
            row['exec s/clip'],
            label,
        )
        self.assertEqual(
            f'{summary["text_encode_ms"]["median"] / 1000:.3f}',
            row['text encode s'],
            label,
        )
        self.assertEqual(
            f'{summary["denoise_step_ms"]["median"] / 1000:.3f}',
            row['denoise s/step'],
            label,
        )
        self.assertEqual(
            f'{summary["denoise_ms"]["median"] / 1000:.3f}',
            row['denoise s'],
            label,
        )
        self.assertEqual(
            f'{summary["video_vae_decode_ms"]["median"] / 1000:.3f}',
            row['video decode s'],
            label,
        )
        self.assertEqual(
            f'{summary["audio_vae_decode_ms"]["median"] / 1000:.3f}',
            row['audio decode s'],
            label,
        )
        expected_rtf = clip_s / (median_ms / 1000.0)
        self.assertEqual(f'{expected_rtf:.3f}', row['real-time factor'], label)
        self.assertEqual(
            f'{eager_ms / median_ms:.2f}x',
            row['speedup vs eager (end to end)'],
            label,
        )
        self.assertEqual(
            f'{eager_exec / _median_exec_ms(runs[key]):.2f}x',
            row['speedup vs eager (exec)'],
            label,
        )
        self.assertEqual(
            f'{eager_step / _median_step_ms(runs[key]):.2f}x',
            row['speedup vs eager (denoise step)'],
            label,
        )
        self.assertEqual('5', row['n'])
        self.assertEqual('ok', row['status'])
        self.assertEqual('18000', row['peak VRAM above idle MiB'])

      litert = table['litert npu [lab]']
      self.assertEqual('2.50x', litert['speedup vs eager (end to end)'])
      self.assertEqual('3.00x', litert['speedup vs eager (exec)'])
      self.assertEqual('3.00x', litert['speedup vs eager (denoise step)'])
      warm_summary = runs['litert_warm']['summary']
      load_unload_s = (
          warm_summary['load_ms']['median']
          + warm_summary['unload_ms']['median']
      ) / 1000.0
      self.assertEqual(
          f'{load_unload_s:.3f}', litert['model load + unload s/clip']
      )
      self.assertEqual('60.000', litert['init cold s'])
      self.assertEqual('9.000', litert['init warm s'])
      spread = (
          _median_total_ms(runs['litert_cold'])
          / _median_total_ms(runs['litert_warm'])
          - 1.0
      ) * 100.0
      self.assertEqual(f'{spread:.1f} %', litert['repeat spread'])
      # Load/unload missing -> '-'
      self.assertEqual(
          '-', table['litert npu noload [lab]']['model load + unload s/clip']
      )
      # Eager baseline has 1.00x and '-' for cold/warm init
      eager_row = table['torch eager_fp8 [lab]']
      self.assertEqual('1.00x', eager_row['speedup vs eager (end to end)'])
      self.assertEqual('-', eager_row['init cold s'])
      self.assertEqual('-', eager_row['init warm s'])
      self.assertEqual('single run', eager_row['repeat spread'])
    self.assertIn('Baseline: `torch eager_fp8 [lab]`', text)

  def test_min_max_displays_distinct_bounds(self):
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        change=lambda r: _set_exact_clip_ms(
            r, [3800.0, 3900.0, 4000.0, 4100.0, 4200.0]
        ),
    )
    row = self.headline(self.report_text())['torch eager_fp8 [lab]']
    self.assertEqual('4.000', row['end to end s/clip (median)'])
    self.assertEqual('3.800 - 4.200', row['min - max'])

  def test_no_eager_row(self):
    self.add_run(backend='litert', mode='npu', cache_state='cold')
    text = self.report_text()
    row = self.headline(text)['litert npu [lab]']
    for col in (
        'speedup vs eager (end to end)',
        'speedup vs eager (exec)',
        'speedup vs eager (denoise step)',
    ):
      self.assertEqual('n/a (no eager row)', row[col])
    self.assertIn('litert npu [lab]: n/a (no eager row).', text)
    self.assertIn(
        'Baseline: none (no usable PyTorch eager row in this group).', text
    )

  def test_baseline_selection_prefers_env_then_no_variant_then_smallest_median(
      self,
  ):
    # Env A: two plain eager rows (4000 ms vs 9000 ms) and a faster variant
    # (3000 ms). Plain 4000 ms must beat both the faster variant and 9000 ms.
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        env_name='enva',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    self.add_run(
        backend='torch',
        mode='eager_stream',
        env_name='enva',
        exec_ms=6000.0,
        load_ms=2000.0,
        unload_ms=1000.0,
    )
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        variant='fastvar',
        env_name='enva',
        exec_ms=2000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    # Env B: slower plain eager row (8000 ms); rows in envb must prefer it
    # over enva's 4000 ms eager row.
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        env_name='envb',
        exec_ms=6000.0,
        load_ms=1500.0,
        unload_ms=500.0,
    )
    # LiteRT rows in enva, envb, and envc (no eager in envc -> falls back to
    # global best plain eager = enva 4000 ms).
    self.add_run(
        backend='litert',
        mode='npu',
        env_name='enva',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=600.0,
        unload_ms=400.0,
    )
    self.add_run(
        backend='litert',
        mode='npu',
        env_name='envb',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=600.0,
        unload_ms=400.0,
    )
    self.add_run(
        backend='litert',
        mode='npu',
        env_name='envc',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=600.0,
        unload_ms=400.0,
    )
    text = self.report_text()
    table = self.headline(text)
    # 4000 / 2000 = 2.00x (enva plain eager_fp8 beats fastvar & stream)
    self.assertEqual(
        '2.00x', table['litert npu [enva]']['speedup vs eager (end to end)']
    )
    # 8000 / 2000 = 4.00x (envb eager_fp8 beats enva 4000)
    self.assertEqual(
        '4.00x', table['litert npu [envb]']['speedup vs eager (end to end)']
    )
    # 4000 / 2000 = 2.00x (envc has no eager -> picks enva plain smallest 4000)
    self.assertEqual(
        '2.00x', table['litert npu [envc]']['speedup vs eager (end to end)']
    )
    self.assertIn('Baselines (same environment preferred', text)
    self.assertIn('`torch eager_fp8 [enva]`', text)
    self.assertIn('`torch eager_fp8 [envb]`', text)

  def test_failed_run_is_a_row_marked_failed(self):
    def fail(res):
      res['status'] = 'failed'
      res['error'] = {
          'phase': 'generate',
          'type': 'RuntimeError',
          'message': 'CUDA out of memory\nTried to allocate 2 GiB',
          'traceback': '',
      }
      res['clips'] = res['clips'][:2]
      res['summary'] = result_mod.expected_summary(res)

    self.add_run(backend='torch', mode='eager_fp8')
    self.add_run(backend='litert', mode='npu', cache_state='cold', change=fail)
    text = self.report_text()
    row = self.headline(text)['litert npu [lab]']
    self.assertEqual('FAILED: CUDA out of memory', row['status'])
    self.assertEqual('-', row['end to end s/clip (median)'])
    self.assertEqual('-', row['exec s/clip'])
    self.assertEqual('-', row['model load + unload s/clip'])
    self.assertEqual('-', row['real-time factor'])
    self.assertEqual('-', row['speedup vs eager (end to end)'])
    self.assertNotIn('Tried to allocate', row['status'])
    self.assertIn('1 formal, 0 informal, 1 failed, 0 rejected', text)
    claim = text.split('## Claim and target band')[1].split('\n## ')[0]
    self.assertNotIn('litert npu [lab]', claim)

  def test_message_with_a_pipe_stays_in_one_cell(self):
    def fail(res):
      res['status'] = 'failed'
      res['error'] = {
          'phase': 'init',
          'type': 'ValueError',
          'message': 'bad option: expected foo | bar',
          'traceback': '',
      }
      res['clips'] = []
      res['summary'] = result_mod.expected_summary(res)

    self.add_run(backend='torch', mode='eager_fp8')
    self.add_run(backend='litert', mode='npu', cache_state='cold', change=fail)
    text = self.report_text()
    row = self.headline(text)['litert npu [lab]']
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
    def others_moved(res):
      res['warnings'] = ['GPU_SHARED', 'GPU_SHARED_MEMORY_CHANGED']
      res['vram']['peak_minus_idle_mib'] = 21000
      res['vram']['process_peak_mib'] = 12345
      res['vram']['others_min_mib'] = 2000
      res['vram']['others_max_mib'] = 7000

    def others_moved_unmeasured(res):
      others_moved(res)
      res['vram']['process_peak_mib'] = None

    eager = self.add_run(
        backend='torch', mode='eager_fp8', peak_minus_idle_mib=18000
    )
    moved = self.add_run(
        backend='litert', mode='npu', cache_state='warm', change=others_moved
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='unmeasured',
        cache_state='warm',
        change=others_moved_unmeasured,
    )
    text = self.report_text()

    rows = self.headline(text)
    column = 'peak VRAM above idle MiB'
    self.assertEqual('18000', rows['torch eager_fp8 [lab]'][column])
    self.assertEqual('12345 (own process)', rows['litert npu [lab]'][column])
    self.assertEqual(
        '- (own process)', rows['litert npu unmeasured [lab]'][column]
    )
    self.assertIn('`(own process)`: other processes on the GPU moved', text)
    self.assertNotIn('21000', text)

    headline_entries = [
        entry
        for entry in self.ledger()['entries']
        if 'VRAM' in entry['column'] and 'f25_512x768' in entry['section']
    ]
    self.assertEqual(
        [
            (
                'peak VRAM above idle MiB',
                eager['_path'],
                '/vram/peak_minus_idle_mib',
                18000,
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

    vram_rows = {
        row['configuration']: row for row in _parse_tables(text)['VRAM']
    }
    moved_row = next(
        row
        for name, row in vram_rows.items()
        if 'litert-npu-ltx' in name and 'unmeasured' not in name
    )
    for name in (
        'peak above idle MiB',
        'init above idle MiB',
        'generate above idle MiB',
    ):
      self.assertEqual('not trustworthy', moved_row[name])
    self.assertEqual('12345', moved_row['own process peak MiB'])
    self.assertEqual('2000', moved_row['others min MiB'])
    self.assertEqual('7000', moved_row['others max MiB'])
    eager_row = next(
        row for name, row in vram_rows.items() if 'eager_fp8' in name
    )
    self.assertEqual('18000', eager_row['peak above idle MiB'])

  def test_no_own_process_note_without_the_warning(self):
    self.add_run(backend='torch', mode='eager_fp8')
    text = self.report_text()
    self.assertNotIn('(own process)', text)
    self.assertNotIn('not trustworthy', text)

  def test_informal_run_is_absent_unless_included(self):
    self.add_run(backend='torch', mode='eager_fp8')
    informal = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        num_warmup=0,
        num_timed=1,
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    text = self.report_text()
    self.assertNotIn('litert npu [lab]', self.headline(text))
    self.assertIn(
        'Not shown: `litert-npu-ltx-2.5-distilled-f25_512x768-lab` has only'
        ' informal runs (NUM_WARMUP_LT_2, NUM_TIMED_LT_5).',
        text,
    )
    self.assertIn('1 formal, 1 informal, 0 failed', text)

    text = self.report_text('--include_informal')
    row = self.headline(text)['litert npu [lab]']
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
    def fail(res):
      res['status'] = 'failed'
      res['error'] = result_mod.error_record('init', RuntimeError('no GPU'))
      res['clips'] = []
      res['summary'] = result_mod.expected_summary(res)

    failed = self.add_run(backend='torch', mode='eager_fp8', change=fail)
    first = self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    second = self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3010.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    self.assertEqual(first['run']['config_id'], failed['run']['config_id'])
    text = self.report_text()
    row = self.headline(text)['torch eager_fp8 [lab]']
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
        [(r['file'], r['role']) for r in repeats],
    )

  def test_invalid_file_is_rejected_and_attempts_are_ignored(self):
    good = self.add_run(backend='torch', mode='eager_fp8')

    def spoil(res):
      res['summary']['e2e_ms']['median'] += 1.0

    bad = self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=spoil
    )
    broken_path = os.path.join(self.runs_dir, 'broken', 'result.json')
    os.makedirs(os.path.dirname(broken_path))
    with open(broken_path, 'w', encoding='utf-8') as f:
      f.write('{not json')
    attempt_dir = os.path.join(
        os.path.dirname(good['_path']), 'attempts', 'attempt_001'
    )
    os.makedirs(attempt_dir)
    result_mod.write_json_atomic(
        os.path.join(attempt_dir, 'result.json'),
        testing.make_result(
            backend='litert', mode='npu', variant='archived', cache_state='cold'
        ),
    )
    text = self.report_text()
    self.assertIn('1 formal, 0 informal, 0 failed, 2 rejected', text)
    rejected = text.split('## Rejected inputs')[1].split('## ')[0]
    self.assertIn(f'`{bad["_path"]}`', rejected)
    self.assertIn('summary differs', rejected)
    self.assertIn(f'`{broken_path}`', rejected)
    self.assertIn('not valid JSON', rejected)
    self.assertNotIn('attempt_001', text)
    self.assertNotIn('archived', text)
    self.assertEqual(['torch eager_fp8 [lab]'], list(self.headline(text)))

  def test_different_gpus_and_models_get_their_own_tables(self):
    self.add_run(backend='torch', mode='eager_fp8', exec_ms=3000.0)
    other_gpu = self.add_run(
        backend='torch',
        mode='eager_fp8',
        gpu_name='Other GPU',
        exec_ms=5000.0,
    )
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        model='ltx-2.5-other',
        exec_ms=2000.0,
    )
    text = self.report_text()
    other_rows = _parse_tables(text)[f'Other GPU, {_MODEL}, f25_512x768']
    self.assertEqual(1, len(other_rows))
    self.assertEqual(
        f'{_median_total_ms(other_gpu) / 1000:.3f}',
        other_rows[0]['end to end s/clip (median)'],
    )
    self.assertEqual('single run', other_rows[0]['repeat spread'])
    self.assertEqual(
        'single run',
        self.headline(text)['torch eager_fp8 [lab]']['repeat spread'],
    )
    other_model_rows = _parse_tables(text)[
        f'{_GPU}, ltx-2.5-other, f25_512x768'
    ]
    self.assertEqual(1, len(other_model_rows))
    self.assertEqual('ok', other_model_rows[0]['status'])
    self.assertEqual(
        [
            f'## {_GPU}, {_MODEL}, f25_512x768',
            f'## {_GPU}, ltx-2.5-other, f25_512x768',
            f'## Other GPU, {_MODEL}, f25_512x768',
        ],
        [
            line
            for line in text.splitlines()
            if line.startswith('## ')
            and 'f25_512x768' in line
            and 'settings' not in line
        ],
    )


class RepeatabilityTest(ReportTestCase):

  def _two_runs(
      self, second_total_ms: float
  ) -> tuple[str, dict[str, Any], dict[str, Any]]:
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    first = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        change=lambda r: _set_exact_clip_ms(r, [1600.0] * 5, 400.0, 200.0),
    )
    second = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(
            r, [second_total_ms] * 5, 400.0, 200.0
        ),
    )
    return self.report_text(), first, second

  def test_two_runs_within_the_limit(self):
    text, first, second = self._two_runs(1640.0)
    spread = (_median_total_ms(second) / _median_total_ms(first) - 1.0) * 100.0
    self.assertLess(spread, 3.0)
    row = self.headline(text)['litert npu [lab]']
    self.assertEqual(f'{spread:.1f} %', row['repeat spread'])
    self.assertEqual('ok', row['status'])
    claim = text.split('## Claim and target band')[1].split('\n## ')[0]
    self.assertRegex(
        claim,
        r'litert npu \[lab\]: \d+\.\d\dx end to end \(2x to 3x; ms to reach'
        r' 2x: 0\.0 ms\), \d+\.\d\dx exec, \d+\.\d\dx per denoising step',
    )
    self.assertNotIn('left out', claim)
    self.assertEqual(
        '0.0 %', self.headline(text)['torch eager_fp8 [lab]']['repeat spread']
    )

  def test_two_runs_beyond_the_limit_are_unstable(self):
    text, first, second = self._two_runs(1680.0)
    spread = (_median_total_ms(second) / _median_total_ms(first) - 1.0) * 100.0
    self.assertGreater(spread, 3.0)
    row = self.headline(text)['litert npu [lab]']
    self.assertEqual(f'{spread:.1f} %', row['repeat spread'])
    self.assertEqual('UNSTABLE', row['status'])
    claim = text.split('## Claim and target band')[1].split('\n## ')[0]
    self.assertIn('litert npu [lab]: left out, UNSTABLE', claim)
    self.assertNotRegex(claim, r'litert npu \[lab\]: \d')

  def test_unstable_eager_baseline_keeps_its_rows_out_of_the_claim(self):
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        change=lambda r: _set_exact_clip_ms(r, [4000.0] * 5, 700.0, 300.0),
    )
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        change=lambda r: _set_exact_clip_ms(r, [4400.0] * 5, 700.0, 300.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        change=lambda r: _set_exact_clip_ms(r, [1600.0] * 5, 400.0, 200.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(r, [1602.0] * 5, 400.0, 200.0),
    )
    text = self.report_text()
    claim = text.split('## Claim and target band')[1].split('\n## ')[0]
    self.assertIn(
        'litert npu [lab]: left out, UNSTABLE (torch eager_fp8 [lab];', claim
    )

  def test_single_formal_run(self):
    self.add_run(backend='torch', mode='eager_fp8')
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    text = self.report_text()
    table = self.headline(text)
    self.assertEqual('single run', table['litert npu [lab]']['repeat spread'])
    self.assertEqual('ok', table['litert npu [lab]']['status'])
    claim = text.split('## Claim and target band')[1].split('\n## ')[0]
    self.assertIn(
        '(single run: litert npu [lab], torch eager_fp8 [lab])', claim
    )

  def test_repeat_spread_exact_3_percent_boundary(self):
    # O6: <= 3.0% (2.999%) is ok; > 3.0% (3.001%) is UNSTABLE.
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        change=lambda r: _set_exact_clip_ms(r, [2500.0] * 5, 400.0, 100.0),
    )
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        change=lambda r: _set_exact_clip_ms(r, [2500.0] * 5, 400.0, 100.0),
    )
    # Just below 3.0%: 1000.0 and 1029.99 -> 2.999% (displays 3.0 %) -> ok.
    self.add_run(
        backend='litert',
        mode='npu',
        variant='at3',
        cache_state='cold',
        change=lambda r: _set_exact_clip_ms(r, [1000.0] * 5, 200.0, 100.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='at3',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(r, [1029.99] * 5, 200.0, 100.0),
    )
    # Just over 3.0%: 1000.0 and 1030.01 -> 3.001% (displays 3.0 %) -> UNSTABLE.
    self.add_run(
        backend='litert',
        mode='npu',
        variant='over3',
        cache_state='cold',
        change=lambda r: _set_exact_clip_ms(r, [1000.0] * 5, 200.0, 100.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='over3',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(r, [1030.01] * 5, 200.0, 100.0),
    )
    text = self.report_text()
    table = self.headline(text)
    self.assertEqual('3.0 %', table['litert npu at3 [lab]']['repeat spread'])
    self.assertEqual('ok', table['litert npu at3 [lab]']['status'])
    self.assertEqual('3.0 %', table['litert npu over3 [lab]']['repeat spread'])
    self.assertEqual('UNSTABLE', table['litert npu over3 [lab]']['status'])
    claim = text.split('## Claim and target band')[1].split('\n## ')[0]
    self.assertIn('litert npu at3 [lab]: 2.43x end to end', claim)
    self.assertIn('litert npu over3 [lab]: left out, UNSTABLE', claim)

  def test_repeat_spread_uses_formal_runs_only(self):
    # O6: an informal run with a wild median must not destabilise repeat spread.
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        change=lambda r: _set_exact_clip_ms(r, [4000.0] * 5, 700.0, 300.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        change=lambda r: _set_exact_clip_ms(r, [1600.0] * 5, 400.0, 200.0),
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        change=lambda r: _set_exact_clip_ms(r, [1600.0] * 5, 400.0, 200.0),
    )
    # Informal cold run is 2x slower (100% away), but must be ignored by spread.
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        num_warmup=0,
        num_timed=1,
        change=lambda r: _set_exact_clip_ms(r, [3200.0], 400.0, 200.0),
    )
    for flag in ((), ('--include_informal',)):
      with self.subTest(flag=flag):
        text = self.report_text(*flag)
        row = self.headline(text)['litert npu [lab]']
        self.assertEqual('0.0 %', row['repeat spread'])
        self.assertEqual('ok', row['status'])
        self.assertEqual('1.600', row['end to end s/clip (median)'])

  def test_latest_warm_run_preferred_over_later_cold_run(self):
    # O6: steady-state row numbers come from the latest warm run even when a
    # cold run happened afterwards.
    def _set_warm(res: dict[str, Any]) -> None:
      res['init']['total_ms'] = 9000.0
      _set_exact_clip_ms(res, [1500.0] * 5, 400.0, 200.0)

    def _set_cold(res: dict[str, Any]) -> None:
      res['init']['total_ms'] = 60000.0
      _set_exact_clip_ms(res, [1515.0] * 5, 400.0, 200.0)

    self.add_run(
        backend='torch',
        mode='eager_fp8',
        change=lambda r: _set_exact_clip_ms(r, [4000.0] * 5, 700.0, 300.0),
    )
    self.add_run(
        backend='litert', mode='npu', cache_state='warm', change=_set_warm
    )
    self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=_set_cold
    )
    text = self.report_text()
    row = self.headline(text)['litert npu [lab]']
    self.assertEqual('1.500', row['end to end s/clip (median)'])
    self.assertEqual('60.000', row['init cold s'])
    self.assertEqual('9.000', row['init warm s'])
    self.assertEqual('ok', row['status'])


class TargetBandTest(ReportTestCase):

  def test_target_band_boundaries_unit(self):
    self.assertEqual('below 2x', report.target_band(1.999))
    self.assertEqual('2x to 3x', report.target_band(2.0))
    self.assertEqual('2x to 3x', report.target_band(2.5))
    self.assertEqual('2x to 3x', report.target_band(3.0))
    self.assertEqual('above 3x', report.target_band(3.001))

  def test_claim_section_band_boundaries_and_ms_to_reach_2x(self):
    # Each case uses its own GPU group so eager medians are exact integers
    # without floating-point division residue.
    cases = [
        ('GPU_1999', 1999.0, 1000.0, '2.00x', 'below 2x', '0.5'),
        ('GPU_2000', 2000.0, 1000.0, '2.00x', '2x to 3x', '0.0'),
        ('GPU_3000', 3000.0, 1000.0, '3.00x', '2x to 3x', '0.0'),
        ('GPU_3001', 3001.0, 1000.0, '3.00x', 'above 3x', '0.0'),
        ('GPU_SLOW', 4000.0, 2500.0, '1.60x', 'below 2x', '500.0'),
    ]
    for gpu, eager_ms, row_ms, _, _, _ in cases:
      self.add_run(
          backend='torch',
          mode='eager_fp8',
          gpu_name=gpu,
          change=lambda r, m=eager_ms: _set_exact_clip_ms(r, [m] * 5),
      )
      self.add_run(
          backend='torch',
          mode='eager_fp8',
          gpu_name=gpu,
          change=lambda r, m=eager_ms: _set_exact_clip_ms(r, [m] * 5),
      )
      self.add_run(
          backend='litert',
          mode='npu',
          cache_state='cold',
          gpu_name=gpu,
          change=lambda r, m=row_ms: _set_exact_clip_ms(r, [m] * 5),
      )
      self.add_run(
          backend='litert',
          mode='npu',
          cache_state='warm',
          gpu_name=gpu,
          change=lambda r, m=row_ms: _set_exact_clip_ms(r, [m] * 5),
      )

    text = self.report_text()
    claim = text.split('## Claim and target band')[1].split('\n## ')[0]
    for gpu, _, _, speedup_str, band, ms_to_2x in cases:
      with self.subTest(gpu=gpu):
        self.assertIn(
            f'- {gpu}, {_MODEL}, f25_512x768: litert npu [lab]: {speedup_str}'
            f' end to end ({band}; ms to reach 2x: {ms_to_2x} ms),',
            claim,
        )

    target_entries = [
        e for e in self.ledger()['entries'] if e['formula'] == 'ms_to_target'
    ]
    self.assertEqual(len(cases), len(target_entries))
    for entry in target_entries:
      self.assertEqual({'target': 2.0}, entry['params'])
      self.assertAlmostEqual(_recompute(entry), entry['value'], places=9)


class VideoMismatchAndComparabilityTest(ReportTestCase):

  def _claim_section(self, text: str) -> str:
    return text.split('## Claim and target band')[1].split('\n## ')[0]

  def _caveats_section(self, text: str) -> str:
    return text.split('## Caveats')[1].split('\n## ')[0]

  def _assert_ledger_recomputes(self, text: str) -> None:
    for entry in self.ledger()['entries']:
      self.assertIn(entry['text'], text)
      if entry['formula'] != 'quoted':
        self.assertAlmostEqual(
            _recompute(entry), entry['value'], places=9, msg=str(entry)
        )

  def test_low_ssim_marks_row_video_mismatch_and_omits_speedups(self):
    eager = self.add_run(backend='torch', mode='eager_fp8', exec_ms=3000.0)
    self.add_run(backend='torch', mode='eager_fp8', exec_ms=3002.0)
    bad = self.add_run(
        backend='litert',
        mode='npu',
        variant='broken',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    good = self.add_run(
        backend='litert',
        mode='npu',
        variant='good',
        cache_state='warm',
        exec_ms=1200.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    compare_bad = self.add_compare(
        bad, eager, psnr=(9.10, 7.31), ssim=(0.12, 0.05)
    )
    self.add_compare(good, eager, psnr=(33.43, 25.39), ssim=(0.9776, 0.9302))
    text = self.report_text('--compare', os.path.dirname(compare_bad))

    table = self.headline(text)
    bad_row = table['litert npu broken [lab]']
    self.assertEqual('VIDEO MISMATCH', bad_row['status'])
    for col in (
        'speedup vs eager (end to end)',
        'speedup vs eager (exec)',
        'speedup vs eager (denoise step)',
    ):
      self.assertEqual('n/a (video mismatch)', bad_row[col])
    self.assertEqual(
        f'{_median_total_ms(bad) / 1000:.3f}',
        bad_row['end to end s/clip (median)'],
    )
    self.assertEqual('9.10, 0.1200', bad_row['video PSNR dB, SSIM vs eager'])
    self.assertIn('mismatch', bad_row['parity'])

    claim = self._claim_section(text)
    self.assertIn(
        f'- {_GPU}, {_MODEL}, f25_512x768: litert npu broken [lab]: left out,'
        ' VIDEO MISMATCH (median SSIM against the eager row below 0.30; its'
        " clips do not match the benchmark's clips).",
        claim,
    )
    self.assertNotRegex(claim, r'litert npu broken \[lab\]: \d')
    self.assertRegex(claim, r'litert npu good \[lab\]: \d+\.\d\dx end to end')

    caveats = self._caveats_section(text)
    self.assertIn(
        f'- {_GPU}, {_MODEL}, f25_512x768: `litert npu broken [lab]` is'
        ' VIDEO MISMATCH',
        caveats,
    )

    self._assert_ledger_recomputes(text)
    bad_speedup_entries = [
        entry
        for entry in self.ledger()['entries']
        if 'broken' in entry['row'] and 'speedup' in entry['column']
    ]
    self.assertEqual([], bad_speedup_entries)

  def test_ssim_threshold_boundary(self):
    eager = self.add_run(backend='torch', mode='eager_fp8', exec_ms=3000.0)
    self.add_run(backend='torch', mode='eager_fp8', exec_ms=3002.0)
    at_limit = self.add_run(
        backend='litert',
        mode='npu',
        variant='atlimit',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    below_limit = self.add_run(
        backend='litert',
        mode='npu',
        variant='below',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    compare = self.add_compare(
        at_limit, eager, psnr=(18.0, 15.0), ssim=(0.30, 0.25)
    )
    self.add_compare(
        below_limit, eager, psnr=(17.9, 15.0), ssim=(0.2999, 0.25)
    )
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text)
    ok_row = table['litert npu atlimit [lab]']
    self.assertEqual('ok', ok_row['status'])
    for col in (
        'speedup vs eager (end to end)',
        'speedup vs eager (exec)',
        'speedup vs eager (denoise step)',
    ):
      self.assertRegex(ok_row[col], r'^\d+\.\d\dx$')

    bad_row = table['litert npu below [lab]']
    self.assertEqual('VIDEO MISMATCH', bad_row['status'])
    for col in (
        'speedup vs eager (end to end)',
        'speedup vs eager (exec)',
        'speedup vs eager (denoise step)',
    ):
      self.assertEqual('n/a (video mismatch)', bad_row[col])

    claim = self._claim_section(text)
    self.assertRegex(claim, r'litert npu atlimit \[lab\]: \d+\.\d\dx')
    self.assertIn('litert npu below [lab]: left out, VIDEO MISMATCH', claim)
    self._assert_ledger_recomputes(text)

  def test_not_comparable_prints_na_and_never_marks_video_mismatch(self):
    eager = self.add_run(
        backend='torch',
        mode='eager_fp8',
        noise_contract='upstream',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        noise_contract='upstream',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    litert = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        noise_contract='upstream',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    # Even with very low SSIM (0.05), comparable=False MUST NOT trigger
    # VIDEO MISMATCH!
    compare = self.add_compare(
        litert,
        eager,
        comparable=False,
        incomparable_reason='noise_contract is upstream',
        psnr=(8.0, 6.0),
        ssim=(0.05, 0.02),
    )
    text = self.report_text('--compare', compare)

    table = self.headline(text)
    row = table['litert npu [lab]']
    self.assertEqual('ok', row['status'])
    self.assertEqual('2.50x', row['speedup vs eager (end to end)'])
    self.assertEqual('3.00x', row['speedup vs eager (exec)'])
    self.assertEqual('3.00x', row['speedup vs eager (denoise step)'])
    self.assertEqual(
        'n/a (not comparable)', row['video PSNR dB, SSIM vs eager']
    )
    self.assertEqual(
        'n/a (not comparable)', row['audio log-mel MAE dB, SNR dB vs eager']
    )
    self.assertEqual('n/a (not comparable)', row['parity'])

    claim = self._claim_section(text)
    self.assertIn(
        'litert npu [lab]: 2.50x end to end (2x to 3x; ms to reach 2x: 0.0 ms)',
        claim,
    )
    self.assertNotIn('VIDEO MISMATCH', claim)

    (ag_row,) = _parse_tables(text)['Video and audio agreement']
    self.assertEqual('no (noise_contract is upstream)', ag_row['comparable'])
    self.assertEqual('n/a (not comparable)', ag_row['PSNR dB (median, min)'])
    self.assertEqual('n/a (not comparable)', ag_row['SSIM (median, min)'])
    self.assertEqual('n/a (not comparable)', ag_row['parity'])

    caveats = self._caveats_section(text)
    self.assertIn('is not comparable (noise_contract is upstream)', caveats)
    self._assert_ledger_recomputes(text)

  def test_unchanged_for_uncompared_identical_and_eager_rows(self):
    eager = self.add_run(backend='torch', mode='eager_fp8', exec_ms=3000.0)
    self.add_run(backend='torch', mode='eager_fp8', exec_ms=3002.0)
    uncompared = self.add_run(
        backend='litert',
        mode='npu',
        variant='uncompared',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    identical = self.add_run(
        backend='litert',
        mode='npu',
        variant='identical',
        cache_state='warm',
        exec_ms=1200.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    compare = self.add_compare(
        identical,
        eager,
        psnr=(None, None),
        ssim=(1.0, 1.0),
        n_identical_frames=125,
        audio_snr=(None, None),
        audio_mae=(0.0, 0.0),
        audio_pearson=(1.0, 1.0),
        audio_identical_clips=5,
    )
    # Even a low-SSIM compare targeting eager itself never flags eager.
    self.add_compare(eager, eager, psnr=(8.0, 7.0), ssim=(0.1, 0.05))
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text)
    for label in (
        'torch eager_fp8 [lab]',
        'litert npu uncompared [lab]',
        'litert npu identical [lab]',
    ):
      row = table[label]
      self.assertEqual('ok', row['status'], label)
      self.assertRegex(
          row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$', label
      )
    self.assertEqual(
        '-',
        table['litert npu uncompared [lab]']['video PSNR dB, SSIM vs eager'],
    )
    self.assertEqual(
        '-',
        table['litert npu uncompared [lab]'][
            'audio log-mel MAE dB, SNR dB vs eager'
        ],
    )
    self.assertEqual('-', table['litert npu uncompared [lab]']['parity'])
    self.assertEqual(
        'identical, 1.0000',
        table['litert npu identical [lab]']['video PSNR dB, SSIM vs eager'],
    )
    self.assertEqual(
        '0.00, identical',
        table['litert npu identical [lab]'][
            'audio log-mel MAE dB, SNR dB vs eager'
        ],
    )
    self.assertEqual(
        'video identical, audio identical',
        table['litert npu identical [lab]']['parity'],
    )
    self.assertNotIn('left out, VIDEO MISMATCH', self._claim_section(text))
    self.assertNotIn('is VIDEO MISMATCH', self._caveats_section(text))
    self.assertEqual('uncompared', uncompared['config']['variant'])

  def test_mismatch_takes_precedence_over_unstable_and_preserves_siblings(self):
    eager = self.add_run(backend='torch', mode='eager_fp8', exec_ms=3000.0)
    self.add_run(backend='torch', mode='eager_fp8', exec_ms=3002.0)
    self.add_run(
        backend='litert',
        mode='npu',
        variant='bad',
        cache_state='cold',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    bad_warm = self.add_run(
        backend='litert',
        mode='npu',
        variant='bad',
        cache_state='warm',
        exec_ms=1400.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    sibling = self.add_run(
        backend='litert',
        mode='npu',
        variant='good',
        cache_state='warm',
        exec_ms=1200.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    self.add_run(
        backend='litert',
        mode='npu',
        variant='good',
        cache_state='cold',
        exec_ms=1205.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    compare = self.add_compare(
        bad_warm, eager, psnr=(9.0, 7.5), ssim=(0.12, 0.05)
    )
    self.add_compare(sibling, eager, psnr=(33.0, 25.0), ssim=(0.98, 0.93))
    text = self.report_text('--compare', os.path.dirname(compare))

    table = self.headline(text)
    bad_row = table['litert npu bad [lab]']
    self.assertEqual('VIDEO MISMATCH', bad_row['status'])
    self.assertEqual(
        'n/a (video mismatch)', bad_row['speedup vs eager (end to end)']
    )

    sibling_row = table['litert npu good [lab]']
    self.assertEqual('ok', sibling_row['status'])
    self.assertRegex(
        sibling_row['speedup vs eager (end to end)'], r'^\d+\.\d\dx$'
    )

    claim = self._claim_section(text)
    self.assertIn('litert npu bad [lab]: left out, VIDEO MISMATCH', claim)
    self.assertNotIn('litert npu bad [lab]: left out, UNSTABLE', claim)
    self.assertRegex(claim, r'litert npu good \[lab\]: \d+\.\d\dx end to end')

  def test_parity_level_mismatch_marks_video_mismatch(self):
    eager = self.add_run(backend='torch', mode='eager_fp8', exec_ms=3000.0)
    litert = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    compare = self.add_compare(
        litert,
        eager,
        psnr=(None, None),
        ssim=(None, None),
        parity_level='mismatch',
    )
    text = self.report_text('--compare', compare)
    row = self.headline(text)['litert npu [lab]']
    self.assertEqual('VIDEO MISMATCH', row['status'])
    self.assertEqual(
        'n/a (video mismatch)', row['speedup vs eager (end to end)']
    )
    self.assertIn(
        'litert npu [lab]: left out, VIDEO MISMATCH', self._claim_section(text)
    )

  def test_compare_prefers_selected_baseline_among_multiple_eager_rows(self):
    fast_eager = self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    slow_eager = self.add_run(
        backend='torch',
        mode='eager_stream',
        exec_ms=6000.0,
        load_ms=2000.0,
        unload_ms=1000.0,
    )
    litert = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    # Give slow_eager a lexicographically later filename to prove selection
    # follows the chosen baseline (fast_eager), not filename sort order.
    c1 = self.add_compare(
        litert,
        fast_eager,
        psnr=(34.0, 31.0),
        ssim=(0.96, 0.92),
        filename='compare__a_vs_fast.json',
    )
    self.add_compare(
        litert,
        slow_eager,
        psnr=(20.0, 18.0),
        ssim=(0.60, 0.50),
        filename='compare__z_vs_slow.json',
    )
    text = self.report_text('--compare', os.path.dirname(c1))
    row = self.headline(text)['litert npu [lab]']
    self.assertEqual('34.00, 0.9600', row['video PSNR dB, SSIM vs eager'])
    self._assert_ledger_recomputes(text)

  def test_e2e_synthetic_contract_4000_vs_1600(self):
    # Matches SPEC_P2_ltx25.md section 10 e2e_synthetic_test numbers.
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    eager = self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    warm = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    compare = self.add_compare(warm, eager)
    text = self.report_text('--compare', compare)
    row = self.headline(text)['litert npu [lab]']
    self.assertEqual('1.600', row['end to end s/clip (median)'])
    self.assertEqual('1.000', row['exec s/clip'])
    self.assertEqual('0.600', row['model load + unload s/clip'])
    self.assertEqual('2.50x', row['speedup vs eager (end to end)'])
    self.assertEqual('3.00x', row['speedup vs eager (exec)'])
    self.assertEqual('ok', row['status'])
    claim = self._claim_section(text)
    self.assertIn(
        'litert npu [lab]: 2.50x end to end (2x to 3x; ms to reach 2x:'
        ' 0.0 ms), 3.00x exec,',
        claim,
    )
    self._assert_ledger_recomputes(text)

  def test_fixed_caveats_cover_l9_baseline_e1_to_e6_noise_vae_l11(self):
    self.add_run(backend='torch', mode='eager_fp8')
    text = self.report_text()
    caveats = self._caveats_section(text)
    for required in (
        'L9',
        '24 GB',
        'total_ms',
        'E1',
        'E2',
        'E3',
        'E4',
        'E5',
        'E6',
        'canonical',
        'canonical+vae-rng',
        'convolutional',
        'L11',
        'natten',
        'VIDEO MISMATCH',
        '0.30',
    ):
      self.assertIn(required, caveats)


class LedgerTest(ReportTestCase):

  def _full_report(self) -> str:
    runs = self.add_matrix(_DEFAULT_PROFILE, 1.0)
    self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3005.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    compare = self.add_compare(runs['litert_warm'], runs['eager'])
    self.add_compare(
        runs['litert_noload'],
        runs['eager'],
        psnr=(None, None),
        ssim=(1.0, 1.0),
        n_identical_frames=125,
        audio_snr=(None, None),
        audio_mae=(0.0, 0.0),
        audio_pearson=(1.0, 1.0),
        audio_identical_clips=5,
    )
    return self.report_text('--compare', os.path.dirname(compare))

  def test_every_entry_recomputes_and_its_text_is_in_the_report(self):
    text = self._full_report()
    ledger = self.ledger()
    self.assertEqual('t2v-bench-ledger/1', ledger['schema'])
    self.assertGreater(len(ledger['entries']), 100)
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
            'sum_ms_to_s',
            'ratio',
            'spread_pct',
            'rtf',
            'ms_to_target',
        },
        formulas,
    )
    self.assertTrue(formulas.issubset(set(ledger['formulas'])))
    self.assertEqual(
        {
            'identity',
            'ms_to_s',
            'sum_ms_to_s',
            'ratio',
            'spread_pct',
            'per_second',
            'rtf',
            'ms_to_target',
            'quoted',
        },
        set(ledger['formulas']),
    )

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
              self.assertTrue(
                  section.startswith('Fair-comparison'), (section, cell)
              )
              continue
            self.assertIn(
                token, by_section.get(section, ()), (section, column, row)
            )
            checked += 1
    self.assertGreater(checked, 100)

  def test_per_second_and_quoted_formulas(self):
    run = self.add_run(
        backend='torch',
        mode='eager_fp8',
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
    )
    with open(run['_path'], encoding='utf-8') as f:
      doc = json.load(f)
    ledger = report.Ledger({run['_path']: doc})
    fps_text = ledger.cell(
        'Test',
        'row',
        'frames/s',
        [
            (run['_path'], '/config/frames'),
            (run['_path'], '/summary/e2e_ms/median'),
        ],
        report.FORMULA_PER_SECOND,
        's2',
    )
    # 25 frames / 4.0 s = 6.25
    self.assertEqual('6.25', fps_text)
    self.assertAlmostEqual(
        _recompute(ledger.entries[0]), ledger.entries[0]['value'], places=9
    )
    quoted_text = ledger.quoted(
        'Test', 'ref', 'published', 2.5, 'Reference doc', 's2'
    )
    self.assertEqual('2.50', quoted_text)
    self.assertEqual(report.FORMULA_QUOTED, ledger.entries[1]['formula'])
    self.assertEqual(
        [{'path': 'Reference doc', 'pointer': None}],
        ledger.entries[1]['sources'],
    )

  def test_ledger_path_can_be_given(self):
    self.add_run(backend='torch', mode='eager_fp8')
    ledger_path = os.path.join(self.tmp, 'elsewhere', 'numbers.json')
    os.makedirs(os.path.dirname(ledger_path))
    status, stdout, stderr = self.run_report('--ledger', ledger_path)
    self.assertEqual(0, status, stderr)
    self.assertEqual(f'REPORT {self.out}\nLEDGER {ledger_path}\n', stdout)
    self.assertTrue(os.path.isfile(ledger_path))
    self.assertFalse(os.path.exists(os.path.splitext(self.out)[0] + '.json'))


class SectionsTest(ReportTestCase):

  def test_settings_table_has_no_empty_cell_and_prints_unknown(self):
    def label(res):
      res['config']['precision'].update(
          text_encoder='bf16',
          transformer='fp8-cast',
          upsampler='n/a',
          video_vae='bf16',
          audio_vae='bf16',
      )
      res['config']['accelerator'].update(
          text_encoder='pytorch-eager',
          transformer='pytorch-eager',
          video_vae='pytorch-eager',
          audio_vae='pytorch-eager',
      )
      res['config']['settings'].update({
          'quantization': 'fp8-cast',
          'offload': 'none',
          'text_encoder_offload': 'cpu',
          'use_ancestral_sampler': True,
          'compile': False,
          'extra_null': None,
          'extra_dict': {'immutable_weights': True},
          'extra_int': 7,
          'extra_float': 0.5,
      })

    self.add_run(backend='torch', mode='eager_fp8', change=label)
    self.add_run(backend='litert', mode='npu', cache_state='cold')
    text = self.report_text()
    title = f'Fair-comparison settings: {_GPU}, {_MODEL}, f25_512x768'
    rows = {row['setting']: row for row in _parse_tables(text)[title]}
    for name in (
        'precision.text_encoder',
        'precision.transformer',
        'precision.upsampler',
        'precision.video_vae',
        'precision.audio_vae',
        'accelerator.text_encoder',
        'accelerator.transformer',
        'accelerator.upsampler',
        'accelerator.video_vae',
        'accelerator.audio_vae',
        'settings.quantization',
        'settings.use_ancestral_sampler',
        'settings.compile',
        'settings.extra_null',
        'pipeline',
        'steps',
        'frames',
        'fps',
        'noise_contract',
        'deviations',
        'TensorRT-RTX version',
        'torch version',
    ):
      self.assertIn(name, rows)
    for name, row in rows.items():
      self.assertEqual(3, len(row), name)
      for column, cell in row.items():
        self.assertNotEqual('', cell.strip(), (name, column))

    torch_col = 'torch eager_fp8 [lab]'
    litert_col = 'litert npu [lab]'
    self.assertEqual('fp8-cast', rows['precision.transformer'][torch_col])
    self.assertEqual('unknown', rows['precision.transformer'][litert_col])
    self.assertEqual('unknown', rows['accelerator.audio_vae'][litert_col])
    self.assertEqual('on', rows['settings.use_ancestral_sampler'][torch_col])
    self.assertEqual('off', rows['settings.compile'][torch_col])
    self.assertEqual('n/a', rows['settings.extra_null'][torch_col])
    self.assertEqual(
        '{"immutable_weights": true}', rows['settings.extra_dict'][torch_col]
    )
    self.assertEqual('n/a', rows['settings.extra_dict'][litert_col])
    self.assertEqual('7', rows['settings.extra_int'][torch_col])
    self.assertEqual('0.500', rows['settings.extra_float'][torch_col])
    self.assertEqual('one_stage', rows['pipeline'][litert_col])
    self.assertEqual('8', rows['steps'][litert_col])
    self.assertEqual('25', rows['frames'][litert_col])
    self.assertEqual('24.000', rows['fps'][litert_col])
    self.assertEqual('canonical', rows['noise_contract'][litert_col])
    self.assertEqual('E1, E2, E3', rows['deviations'][torch_col])
    self.assertEqual('none', rows['deviations'][litert_col])

  def test_tensorrt_and_torch_versions(self):
    def torch_packages(res):
      res['config']['accelerator']['transformer'] = 'torch-tensorrt-rtx'
      res['software']['packages'] = {
          'torch': '2.14.1+cu126',
          'tensorrt-rtx': None,
          'tensorrt-rtx-cu12': '1.6.1.120',
      }

    def runner_version(res):
      res['software']['runner'] = {
          'tensorrt_rtx': {'runtime_version': '1.8.1.40'}
      }

    self.add_run(
        backend='torch',
        mode='trt_fp16',
        cache_state='cold',
        change=torch_packages,
    )
    self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=runner_version
    )
    text = self.report_text()
    title = f'Fair-comparison settings: {_GPU}, {_MODEL}, f25_512x768'
    rows = {row['setting']: row for row in _parse_tables(text)[title]}
    self.assertEqual(
        '1.6.1.120 (tensorrt-rtx-cu12)',
        rows['TensorRT-RTX version']['torch trt_fp16 [lab]'],
    )
    self.assertEqual(
        '1.8.1.40', rows['TensorRT-RTX version']['litert npu [lab]']
    )
    self.assertEqual(
        '2.14.1+cu126', rows['torch version']['torch trt_fp16 [lab]']
    )
    self.assertEqual('n/a', rows['torch version']['litert npu [lab]'])
    self.assertIn(
        'rows use different TensorRT-RTX versions: 1.6.1.120'
        ' (tensorrt-rtx-cu12), 1.8.1.40.',
        text,
    )

  def test_claim_text_and_source(self):
    self.add_run(backend='torch', mode='eager_fp8')
    default = self.report_text()
    self.assertIn(
        f'Claim ({report.DEFAULT_CLAIM_SOURCE}): {report.DEFAULT_CLAIM_TEXT}.',
        default,
    )
    custom = self.report_text(
        '--claim_text',
        'a custom 2x speedup target',
        '--claim_source',
        'benchmark lead',
    )
    self.assertIn(
        'Claim (benchmark lead): a custom 2x speedup target.', custom
    )

  def test_compare_files_fill_headline_and_agreement_tables(self):
    runs = self.add_matrix(_DEFAULT_PROFILE, 1.0)
    without = self.headline(self.report_text())
    for row in without.values():
      self.assertEqual('-', row['video PSNR dB, SSIM vs eager'])
      self.assertEqual('-', row['audio log-mel MAE dB, SNR dB vs eager'])
      self.assertEqual('-', row['parity'])

    compare = self.add_compare(runs['litert_warm'], runs['eager'])
    self.add_compare(
        runs['litert_noload'],
        runs['eager'],
        psnr=(None, None),
        ssim=(1.0, 1.0),
        n_identical_frames=125,
        include_audio=False,
    )
    text = self.report_text('--compare', os.path.dirname(compare))
    table = self.headline(text)
    litert = table['litert npu [lab]']
    self.assertEqual('32.50, 0.9400', litert['video PSNR dB, SSIM vs eager'])
    self.assertEqual(
        '1.20, 25.00', litert['audio log-mel MAE dB, SNR dB vs eager']
    )
    self.assertEqual('video strict, audio strict', litert['parity'])

    noload = table['litert npu noload [lab]']
    self.assertEqual(
        'identical, 1.0000', noload['video PSNR dB, SSIM vs eager']
    )
    self.assertEqual('-', noload['audio log-mel MAE dB, SNR dB vs eager'])
    self.assertEqual('video identical', noload['parity'])

    agreement = _parse_tables(text)['Video and audio agreement']
    self.assertEqual(2, len(agreement))
    by_test = {row['test']: row for row in agreement}
    warm_ag = by_test[f'`{runs["litert_warm"]["run"]["config_id"]}`']
    self.assertEqual('yes', warm_ag['comparable'])
    self.assertEqual('5', warm_ag['clips'])
    self.assertEqual('125', warm_ag['frames'])
    self.assertEqual('0', warm_ag['identical frames'])
    self.assertEqual('32.50, 30.10', warm_ag['PSNR dB (median, min)'])
    self.assertEqual('0.9400, 0.9100', warm_ag['SSIM (median, min)'])
    self.assertEqual('0.9200', warm_ag['temporal SSIM (median)'])
    self.assertEqual('1.010', warm_ag['flicker ratio (median)'])
    self.assertEqual(
        '1.20, 1.80', warm_ag['audio log-mel MAE dB (median, max)']
    )
    self.assertEqual('25.00, 22.00', warm_ag['audio SNR dB (median, min)'])
    self.assertEqual('0.9600, 0.9400', warm_ag['audio Pearson r (median, min)'])
    self.assertEqual('video strict, audio strict', warm_ag['parity'])

    # A single compare file can also be named directly.
    text_single = self.report_text('--compare', compare)
    self.assertEqual(
        1, len(_parse_tables(text_single)['Video and audio agreement'])
    )

  def test_same_inputs_give_the_same_report(self):
    runs = self.add_matrix(_DEFAULT_PROFILE, 1.0)
    compare = self.add_compare(runs['litert_warm'], runs['eager'])
    first = self.report_text('--compare', compare)
    first_ledger = self.ledger()
    second = self.report_text('--compare', compare)
    second_ledger = self.ledger()

    def stable(text: str) -> list[str]:
      return [l for l in text.splitlines() if not l.startswith('Generated: ')]

    self.assertEqual(stable(first), stable(second))
    self.assertEqual(len(first.splitlines()), len(stable(first)) + 1)
    self.assertEqual(first_ledger['entries'], second_ledger['entries'])

  def test_warnings_and_mismatches_are_caveats(self):
    def warn(res):
      res['warnings'] = ['GPU_SHARED', 'UPSTREAM_UNPINNED']

    def other_inputs(res):
      res['inputs']['content_id'] = 'ff' * 32
      res['inputs']['prompts']['sha256'] = 'ee' * 32

    self.add_run(backend='torch', mode='eager_fp8', change=warn)
    self.add_run(
        backend='litert',
        mode='npu',
        cache_state='cold',
        pipeline='two_stage',
        steps=11,
        noise_contract='upstream',
        change=other_inputs,
    )
    text = self.report_text('--include_informal')
    caveats = text.split('## Caveats')[1].split('\n## ')[0]
    self.assertIn('GPU_SHARED, UPSTREAM_UNPINNED', caveats)
    self.assertIn('rows use different pipelines: one_stage, two_stage', caveats)
    self.assertIn('rows use different step counts: 8, 11', caveats)
    self.assertIn(
        'rows use different noise contracts: canonical, upstream', caveats
    )
    self.assertIn('rows were generated from different inputs', caveats)
    self.assertIn('rows were generated from different prompts files', caveats)

  def test_software_table_identifies_the_benchmark_files(self):
    def older_copy(res):
      res['software']['bench_files'] = {
          'protocol.py': 'ef' * 32,
          'prompts.txt': 'cd' * 32,
      }

    def unrecorded(res):
      res['software']['bench_files'] = {}

    current = self.add_run(backend='torch', mode='eager_fp8')
    self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=older_copy
    )
    self.add_run(backend='litert', mode='npu', cache_state='warm')
    self.add_run(
        backend='litert',
        mode='npu',
        variant='old',
        cache_state='warm',
        change=unrecorded,
    )
    text = self.report_text()

    def expected_id(files: dict[str, str]) -> str:
      canonical = json.dumps(sorted(files.items()), separators=(',', ':'))
      return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    current_id = expected_id(current['software']['bench_files'])
    older_id = expected_id(
        {'protocol.py': 'ef' * 32, 'prompts.txt': 'cd' * 32}
    )
    self.assertNotEqual(current_id, older_id)
    rows = {
        row['configuration']: row['benchmark files']
        for row in _parse_tables(text)['Software']
    }
    eager_cell = next(v for k, v in rows.items() if 'eager_fp8' in k)
    litert_cell = next(
        v for k, v in rows.items() if 'litert-npu-ltx' in k and 'old' not in k
    )
    old_cell = next(v for k, v in rows.items() if 'old' in k)
    self.assertEqual(f'`{current_id}`', eager_cell)
    self.assertEqual(
        ', '.join(f'`{v}`' for v in sorted([current_id, older_id])),
        litert_cell,
    )
    self.assertEqual('`not recorded`', old_cell)
    caveats = text.split('## Caveats')[1].split('\n## ')[0]
    self.assertIn(
        'The runs were made with different copies of the benchmark files',
        caveats,
    )
    self.assertIn(f'`{current_id}` (2 runs)', caveats)
    self.assertIn(f'`{older_id}` (1 run)', caveats)
    self.assertIn('`not recorded` (1 run)', caveats)

  def test_one_copy_of_the_benchmark_files_is_no_caveat(self):
    self.add_run(backend='torch', mode='eager_fp8')
    self.add_run(backend='litert', mode='npu', cache_state='warm')
    text = self.report_text()
    self.assertNotIn('different copies of the benchmark files', text)

  def test_init_table_shows_all_five_phases(self):
    def set_init(res):
      res['init'] = {
          'total_ms': 12500.0,
          'import_ms': 1500.0,
          'load_ms': 2500.0,
          'compile_ms': 8000.0,
          'other_ms': 500.0,
      }

    self.add_run(
        backend='litert', mode='npu', cache_state='cold', change=set_init
    )
    text = self.report_text()
    (row,) = _parse_tables(text)['Init']
    self.assertEqual('12.500', row['total s'])
    self.assertEqual('1.500', row['import s'])
    self.assertEqual('2.500', row['load s'])
    self.assertEqual('8.000', row['compile s'])
    self.assertEqual('0.500', row['other s'])

  def test_sources_list_every_input_with_its_sha256(self):
    runs = self.add_matrix(_DEFAULT_PROFILE, 1.0)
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
    self.add_run(backend='torch', mode='eager_fp8')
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
      self.assertEqual('t2v-bench-ledger/1', json.load(f)['schema'])

  def test_ledger_directory_is_created(self):
    self.add_run(backend='torch', mode='eager_fp8')
    ledger = os.path.join(self.tmp, 'new dir', 'deeper', 'ledger.json')
    status, stdout, stderr = self.run_report('--ledger', ledger)
    self.assertEqual(0, status, stderr)
    self.assertIn(f'LEDGER {ledger}', stdout)
    self.assertTrue(os.path.isfile(self.out))
    with open(ledger, encoding='utf-8') as f:
      self.assertEqual('t2v-bench-ledger/1', json.load(f)['schema'])

  def test_unwritable_ledger_leaves_no_partial_output(self):
    self.add_run(backend='torch', mode='eager_fp8')
    os.makedirs(os.path.dirname(self.out))
    with open(self.out, 'w', encoding='utf-8') as f:
      f.write('the previous report\n')
    blocker = os.path.join(self.tmp, 'a file')
    with open(blocker, 'w', encoding='utf-8'):
      pass
    for ledger in (
        os.path.join(blocker, 'ledger.json'),
        os.path.join(self.tmp, 'runs dir'),
    ):
      with self.subTest(ledger=ledger):
        status, _, stderr = self.run_report('--ledger', ledger)
        self.assertEqual(3, status)
        self.assertIn('report: error:', stderr)
        with open(self.out, encoding='utf-8') as f:
          self.assertEqual('the previous report\n', f.read())
        self.assertEqual(['report.md'], os.listdir(os.path.dirname(self.out)))

  def test_compare_file_without_its_fields_exits_3(self):
    self.add_run(backend='torch', mode='eager_fp8')
    good: dict[str, Any] = {
        'schema': report.COMPARE_SCHEMA,
        'reference': {'config_id': 'a', 'result_sha256': 'b' * 64},
        'test': {'config_id': 'c', 'result_sha256': 'd' * 64},
        'comparable': True,
        'incomparable_reason': None,
        'clips': [],
        'summary': {
            'comparable': True,
            'incomparable_reason': None,
            'n_clips': 5,
            'n_frames': 125,
            'n_identical_frames': 0,
            'psnr_db': {'median': 32.5, 'min': 30.1, 'mean': 32.4},
            'ssim': {'median': 0.94, 'min': 0.91, 'mean': 0.94},
            'temporal_psnr_db': {'median': 31.0, 'min': 29.0},
            'temporal_ssim': {'median': 0.92, 'min': 0.88},
            'flicker_ratio': {'median': 1.01},
            'audio': {
                'n_clips': 5,
                'n_identical_clips': 0,
                'snr_db': {'median': 25.0, 'min': 22.0},
                'log_mel_mae_db': {'median': 1.2, 'max': 1.8},
                'pearson_r': {'median': 0.96, 'min': 0.94},
            },
            'parity_level': 'strict',
            'audio_parity_level': 'strict',
        },
    }
    path = os.path.join(self.tmp, 'compare__bad.json')

    def status_for(document: dict[str, Any]) -> tuple[int, str]:
      with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f)
      status, _, stderr = self.run_report('--compare', path)
      return status, stderr

    self.assertEqual(0, status_for(good)[0])
    cases = {
        'schema only': ({'schema': report.COMPARE_SCHEMA}, '`reference`'),
        'test is a list': ({**good, 'test': []}, '`test` is not an object'),
        'no sha256': (
            {**good, 'reference': {'config_id': 'a'}},
            '`reference.result_sha256` is not a string',
        ),
        'comparable not bool': (
            {**good, 'comparable': 'yes'},
            '`comparable` is not a boolean',
        ),
        'comparable disagrees': (
            {
                **good,
                'comparable': True,
                'summary': {**good['summary'], 'comparable': False},
            },
            '`comparable` disagrees with `summary.comparable`',
        ),
        'summary is null': ({**good, 'summary': None}, '`summary`'),
        'n_clips is text': (
            {**good, 'summary': {**good['summary'], 'n_clips': 'five'}},
            '`summary.n_clips` is not a count',
        ),
        'n_frames is bool': (
            {**good, 'summary': {**good['summary'], 'n_frames': True}},
            '`summary.n_frames` is not a count',
        ),
        'n_identical_frames is float': (
            {
                **good,
                'summary': {**good['summary'], 'n_identical_frames': 1.5},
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
                    k: v for k, v in good['summary'].items() if k != 'ssim'
                },
            },
            '`summary.ssim` is not an object',
        ),
        'audio not object': (
            {**good, 'summary': {**good['summary'], 'audio': []}},
            '`summary.audio` is not an object or null',
        ),
        'audio mae bad': (
            {
                **good,
                'summary': {
                    **good['summary'],
                    'audio': {
                        **good['summary']['audio'],
                        'log_mel_mae_db': {'median': 'low', 'max': 1.0},
                    },
                },
            },
            '`summary.audio.log_mel_mae_db.median`',
        ),
        'parity not str': (
            {**good, 'summary': {**good['summary'], 'parity_level': 42}},
            '`summary.parity_level` is neither a string nor null',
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
    self.add_run(backend='torch', mode='eager_fp8')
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
    self.add_run(backend='torch', mode='eager_fp8')
    path = os.path.join(self.tmp, 'compare__x.json')
    with open(path, 'w', encoding='utf-8') as f:
      json.dump({'schema': 'something-else/1'}, f)
    status, _, stderr = self.run_report('--compare', path)
    self.assertEqual(3, status)
    self.assertIn('not a t2v-bench-compare/1 file', stderr)

  def test_compare_file_with_non_finite_json_exits_3(self):
    self.add_run(backend='torch', mode='eager_fp8')
    for token in ('NaN', '1e999'):
      with self.subTest(token=token):
        path = os.path.join(self.tmp, f'compare__bad_{token}.json')
        with open(path, 'w', encoding='utf-8') as f:
          f.write(f'{{"schema": "t2v-bench-compare/1", "x": {token}}}')
        status, _, stderr = self.run_report('--compare', path)
        self.assertEqual(3, status)
        self.assertIn('cannot read', stderr)
        self.assertNotIn('Traceback', stderr)

  def test_null_audio_snr_and_pearson_on_non_identical_quiet_compare(self):
    eager = self.add_run(backend='torch', mode='eager_fp8', exec_ms=3000.0)
    litert = self.add_run(
        backend='litert',
        mode='npu',
        cache_state='warm',
        exec_ms=1000.0,
        load_ms=400.0,
        unload_ms=200.0,
    )
    cmp_path = self.add_compare(
        litert,
        eager,
        psnr=(34.0, 32.0),
        ssim=(0.95, 0.92),
        audio_snr=(None, None),
        audio_mae=(0.0, 0.0),
        audio_pearson=(None, None),
        audio_identical_clips=0,
    )
    text = self.report_text('--compare', os.path.dirname(cmp_path))
    quality = _parse_tables(text)['Video and audio agreement']
    self.assertEqual(1, len(quality))
    self.assertEqual('-', quality[0]['audio SNR dB (median, min)'])
    self.assertEqual('-', quality[0]['audio Pearson r (median, min)'])
    self.assertEqual('video strict, audio loose', quality[0]['parity'])
    for entry in self.ledger()['entries']:
      if entry['formula'] != 'quoted':
        self.assertAlmostEqual(
            _recompute(entry), entry['value'], places=9, msg=str(entry)
        )

  def test_directory_without_results_still_gives_a_report(self):
    os.makedirs(self.runs_dir)
    text = self.report_text()
    self.assertIn('0 formal, 0 informal, 0 failed, 0 rejected', text)
    self.assertIn('No input file was usable.', text)

  def test_result_file_can_be_named_directly(self):
    run = self.add_run(backend='torch', mode='eager_fp8')
    self.add_run(backend='litert', mode='npu', cache_state='cold')
    text = self.report_text(results=[run['_path']])
    self.assertEqual(['torch eager_fp8 [lab]'], list(self.headline(text)))


if __name__ == '__main__':
  unittest.main()
