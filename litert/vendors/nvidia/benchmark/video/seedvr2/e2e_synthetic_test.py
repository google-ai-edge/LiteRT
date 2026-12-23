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
"""The benchmark end to end without a GPU: inputs, both drivers, the report.

The PyTorch driver runs with a backend that reports fixed stage times
(100 + 150 + 50 = 300 ms per clip), the LiteRT driver with the fake runner
(40 + 60 + 20 = 120 ms per clip). The report must then show a 2.50x speedup.
"""

import contextlib
import glob
import io
import json
import logging
import os
import tempfile
from typing import Any
import unittest
from unittest import mock

import numpy as np

from litert.vendors.nvidia.benchmark.video.seedvr2 import bench_seedvr2_litert
from litert.vendors.nvidia.benchmark.video.seedvr2 import bench_seedvr2_torch
from litert.vendors.nvidia.benchmark.video.seedvr2 import compare_videos
from litert.vendors.nvidia.benchmark.video.seedvr2 import make_video_inputs
from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import report
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import testing
from litert.vendors.nvidia.benchmark.video.seedvr2 import timing as timing_lib

_GPU = 'Fake GPU 9000'
_PROFILE = 't5_32x32'
_EAGER = 'torch eager [e2e]'
_LITERT = 'litert npu [e2e]'


class _FixedTimeBackend:
  """A PyTorch backend that returns the input clip in 100 + 150 + 50 ms."""

  def __init__(self, args: Any, plan: bench_seedvr2_torch.Plan):
    del args
    self._frames = np.load(plan.input_plan.input_u8)

  def init(self) -> dict[str, Any]:
    return {
        'init': {'import_ms': 1000.0, 'load_ms': 9000.0, 'compile_ms': 0.0},
        'settings': {
            'attention_kernel': 'torch-sdpa (shim)',
            'norm_kernel': 'torch (shim)',
        },
        'deviations': ['D7'],
    }

  def generate(
      self, request: protocol.ClipRequest
  ) -> bench_seedvr2_torch.ClipOutput:
    del request
    return bench_seedvr2_torch.ClipOutput(
        timing=timing_lib.ClipTiming(100.0, 150.0, 50.0, 300.0, wall_ms=300.0),
        frames=self._frames,
        finite=True,
        postprocess_ms=2.0,
        offload_ms=None,
        stage_peaks_mib=None,
    )

  def memory_stats(self) -> dict[str, Any]:
    return {}

  def close(self) -> None:
    pass


def _quiet(function: Any, argv: list[str], **kwargs: Any) -> tuple[int, str]:
  """Runs a command-line entry point; returns its status and its output."""
  output = io.StringIO()
  with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
    status = function(argv, **kwargs)
  return status, output.getvalue()


def _tables(text: str) -> dict[str, list[dict[str, str]]]:
  """Maps each heading of a Markdown report to the rows of its tables."""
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
      elif set(cells) != {'---'}:
        tables.setdefault(heading, []).append(dict(zip(headers, cells)))
    elif not line.startswith('|'):
      headers = None
  return tables


def _recompute(entry: dict[str, Any]) -> float:
  """Recomputes a ledger entry from the files it names, as a reader would."""
  values = []
  for source in entry['sources']:
    with open(source['path'], encoding='utf-8') as f:
      values.append(report.resolve_pointer(json.load(f), source['pointer']))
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
    return max(0.0, values[1] - values[0] / entry['params']['target'])
  raise AssertionError(f'unknown formula {formula}')


class EndToEndTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.enterContext(mock.patch.dict(os.environ))
    root = logging.getLogger()
    self.addCleanup(self._restore_logging, list(root.handlers), root.level)
    # An upstream checkout that passes the pin check; the fixed-time backend
    # never imports it.
    self.seedvr_dir = os.path.join(self.tmp, 'upstream')
    pinned = {}
    for relative in bench_seedvr2_torch.UPSTREAM_FILES_SHA256:
      path = os.path.join(self.seedvr_dir, *relative.split('/'))
      self._write(path, f'{relative}\n')
      pinned[relative] = protocol.sha256_file(path)
    self.enterContext(
        mock.patch.object(bench_seedvr2_torch, 'UPSTREAM_FILES_SHA256', pinned)
    )
    self.model_file = os.path.join(self.tmp, 'models', 'model.bin')
    self._write(self.model_file, 'not a model\n')
    self.smi_flags = ['--vram_interval_ms', '20']
    for element in testing.program_argv('fake_nvidia_smi'):
      self.smi_flags += ['--nvidia_smi_cmd', element]

  def _restore_logging(self, handlers, level):
    root = logging.getLogger()
    for handler in list(root.handlers):
      if handler not in handlers:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)

  def _write(self, path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
      f.write(content)

  def _run_dir(self, name: str) -> str:
    return os.path.join(self.tmp, 'runs', name)

  def _torch_run(self, name: str, inputs_dir: str) -> dict[str, Any]:
    out_dir = self._run_dir(name)
    status, output = _quiet(
        bench_seedvr2_torch.main,
        [
            '--seedvr_dir', self.seedvr_dir,
            '--dit_checkpoint', self.model_file,
            '--vae_checkpoint', self.model_file,
            '--inputs_dir', inputs_dir,
            '--out_dir', out_dir,
            '--env_name', 'e2e',
            *self.smi_flags,
        ],  # pyformat: disable
        backend_factory=_FixedTimeBackend,
    )
    self.assertEqual(0, status, output)
    return self._load(out_dir)

  def _litert_run(
      self, name: str, inputs_dir: str, cache_state: str
  ) -> dict[str, Any]:
    out_dir = self._run_dir(name)
    runner = testing.program_argv('fake_v2v_runner')
    argv = ['--runner', runner[-1]]
    for element in runner[:-1]:
      argv += ['--runner_prefix', element]
    argv += [
        '--model_path', self.model_file,
        '--inputs_dir', inputs_dir,
        '--out_dir', out_dir,
        '--runner_cache_dir', os.path.join(self.tmp, 'cache', 'litert npu'),
        '--cache_state', cache_state,
        '--env_name', 'e2e',
        *self.smi_flags,
    ]  # pyformat: disable
    status, output = _quiet(bench_seedvr2_litert.main, argv)
    self.assertEqual(0, status, output)
    return self._load(out_dir)

  def _load(self, out_dir: str) -> dict[str, Any]:
    loaded = result_lib.load_result(os.path.join(out_dir, 'result.json'))
    self.assertEqual([], result_lib.validate(loaded))
    self.assertEqual('ok', loaded['status'])
    self.assertTrue(loaded['summary']['formal'], loaded['summary'])
    return loaded

  def test_inputs_drivers_compare_and_report(self):
    # 1. The canonical inputs of a tiny profile.
    inputs_dir = os.path.join(self.tmp, 'inputs', _PROFILE)
    status, output = _quiet(
        make_video_inputs.main,
        [
            '--out_dir',
            inputs_dir,
            '--frames',
            '5',
            '--lr_size',
            '16x16',
            '--size',
            '32x32',
        ],  # pyformat: disable
    )
    self.assertEqual(0, status, output)
    manifest = protocol.verify_inputs(inputs_dir)
    self.assertEqual(_PROFILE, manifest['profile']['name'])

    # 2. The PyTorch driver, twice: 100 + 150 + 50 = 300 ms per clip.
    eager = [
        self._torch_run(name, inputs_dir) for name in ('eager 1', 'eager 2')
    ]
    for run in eager:
      self.assertEqual(
          f'torch-eager-seedvr2-3b-{_PROFILE}-e2e-none', run['run']['config_id']
      )
      self.assertEqual(300.0, run['summary']['e2e_ms']['median'])
      self.assertEqual(7, len(run['clips']))

    # 3. The LiteRT driver with the fake runner, cold then warm:
    #    40 + 60 + 20 = 120 ms per clip.
    cold = self._litert_run('litert cold', inputs_dir, 'cold')
    warm = self._litert_run('litert warm', inputs_dir, 'warm')
    self.assertEqual(
        f'litert-npu-seedvr2-3b-{_PROFILE}-e2e-warm', warm['run']['config_id']
    )
    for run in (cold, warm):
      self.assertEqual(120.0, run['summary']['e2e_ms']['median'])
      self.assertEqual(
          (40.0, 60.0, 20.0),
          tuple(
              run['summary'][key]['median']
              for key in ('vae_encode_ms', 'dit_ms', 'vae_decode_ms')
          ),
      )
      self.assertEqual(manifest['content_id'], run['inputs']['content_id'])
    self.assertGreater(cold['init']['total_ms'], warm['init']['total_ms'])

    # 4. The warm LiteRT run against the first eager run.
    compare_dir = os.path.join(self.tmp, 'compare')
    status, output = _quiet(
        compare_videos.main,
        [
            '--ref',
            self._run_dir('eager 1'),
            '--test',
            self._run_dir('litert warm'),
            '--out_dir',
            compare_dir,
            '--inputs_dir',
            inputs_dir,
        ],  # pyformat: disable
    )
    self.assertEqual(0, status, output)
    stem = (
        f'litert-npu-seedvr2-3b-{_PROFILE}-e2e-warm__vs__'
        f'torch-eager-seedvr2-3b-{_PROFILE}-e2e-none'
    )
    with open(
        os.path.join(compare_dir, f'compare__{stem}.json'), encoding='utf-8'
    ) as f:
      compared = json.load(f)
    self.assertEqual('v2v-bench-compare/1', compared['schema'])
    summary = compared['summary']
    self.assertEqual((5, 25), (summary['n_clips'], summary['n_frames']))
    self.assertIn(summary['parity_level'], ('strict', 'loose'))
    self.assertGreater(summary['ssim']['median'], protocol.MISMATCH_SSIM)
    self.assertIsNotNone(compared['ground_truth'])
    strips = sorted(
        glob.glob(os.path.join(compare_dir, f'strip__{stem}__clip*.png'))
    )
    self.assertEqual(
        [f'strip__{stem}__clip{index:03d}.png' for index in range(2, 7)],
        [os.path.basename(path) for path in strips],
    )
    for path in strips:
      height, width = protocol.png_size(path)
      self.assertGreater(min(height, width), 32)

    # 5. The report.
    report_path = os.path.join(self.tmp, 'report', 'report.md')
    ledger_path = os.path.join(self.tmp, 'report', 'report.json')
    status, output = _quiet(
        report.main,
        [
            '--results',
            self._run_dir('eager 1'),
            self._run_dir('eager 2'),
            self._run_dir('litert cold'),
            self._run_dir('litert warm'),
            '--compare',
            compare_dir,
            '--out',
            report_path,
            '--ledger',
            ledger_path,
        ],  # pyformat: disable
    )
    self.assertEqual(0, status, output)
    with open(report_path, encoding='utf-8') as f:
      text = f.read()
    tables = _tables(text)
    headline = {
        row['configuration']: row
        for row in tables[f'{_GPU}, {protocol.MODEL}, {_PROFILE}']
    }
    self.assertEqual({_EAGER, _LITERT}, set(headline))
    self.assertEqual('0.300', headline[_EAGER]['end to end s/clip (median)'])
    self.assertEqual('-', headline[_EAGER]['offload s/clip'])
    self.assertEqual('0.300', headline[_EAGER]['wall s/clip'])
    row = headline[_LITERT]
    self.assertEqual('0.120', row['end to end s/clip (median)'])
    self.assertEqual('-', row['offload s/clip'])
    self.assertEqual('0.120', row['wall s/clip'])
    self.assertEqual('2.50x', row['speedup vs eager (end to end)'])
    self.assertEqual('2.50x', row['speedup vs eager (DiT)'])
    self.assertEqual(
        ('40.0', '60.0', '20.0'),
        (row['VAE encode ms'], row['DiT ms'], row['VAE decode ms']),
    )
    # 5 frames in 0.120 s.
    self.assertEqual('41.67', row['output frames/s'])
    self.assertRegex(row['PSNR vs eager dB (median, min)'], r'^\d+\.\d+, \d')
    self.assertRegex(row['SSIM vs eager (median, min)'], r'^[01]\.\d+, [01]\.')
    self.assertRegex(row['temporal SSIM vs eager (median)'], r'^[01]\.\d+$')
    self.assertEqual(summary['parity_level'], row['parity'])
    self.assertNotIn('MISMATCH', row['status'])
    (claim,) = tables['Claim and target band']
    self.assertEqual('2.50x', claim['speedup vs eager (end to end)'])
    self.assertEqual('2x to 3x', claim['band'])
    self.assertEqual('0.0', claim['ms to reach 2x'])

    # 6. Every number of the report can be recomputed from the run files.
    with open(ledger_path, encoding='utf-8') as f:
      ledger = json.load(f)
    self.assertEqual('v2v-bench-ledger/1', ledger['schema'])
    self.assertGreater(len(ledger['entries']), 30)
    formulas = set()
    for entry in ledger['entries']:
      self.assertIn(entry['text'], text)
      formulas.add(entry['formula'])
      if entry['formula'] != 'quoted':
        self.assertAlmostEqual(
            _recompute(entry), entry['value'], places=9, msg=str(entry)
        )
    self.assertLessEqual(
        {'identity', 'ms_to_s', 'ratio', 'per_second', 'ms_to_target'},
        formulas,
    )
    speedups = [
        entry
        for entry in ledger['entries']
        if entry['formula'] == 'ratio' and entry['text'] == '2.50x'
    ]
    self.assertTrue(speedups)
    self.assertEqual(2.5, speedups[0]['value'])


if __name__ == '__main__':
  unittest.main()
