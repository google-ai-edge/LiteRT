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

from collections.abc import Callable, Sequence
import contextlib
import io
import json
import math
import os
import statistics
import tempfile
from typing import Any
import unittest

import numpy as np
from PIL import Image
from skimage import metrics

from litert.vendors.nvidia.benchmark.video.seedvr2 import compare_videos
from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import testing

_SIZE = 32
_FRAMES = 5
_C1 = (0.01 * 255) ** 2
_C2 = (0.03 * 255) ** 2


def _random_frame(
    seed: int, height: int = _SIZE, width: int = _SIZE
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _random_clip(
    seed: int,
    frames: int = _FRAMES,
    height: int = _SIZE,
    width: int = _SIZE,
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  return rng.integers(0, 256, (frames, height, width, 3), dtype=np.uint8)


def _noisy(array: np.ndarray, seed: int, amplitude: int) -> np.ndarray:
  """The array with uniform noise of up to +-amplitude, clipped to 8 bit."""
  rng = np.random.default_rng(seed)
  noise = rng.integers(-amplitude, amplitude + 1, array.shape)
  return np.clip(array.astype(np.int64) + noise, 0, 255).astype(np.uint8)


def _brute_force_ssim(first: np.ndarray, second: np.ndarray) -> float:
  """SSIM written as plain loops over every 7x7 window."""
  channel_means = []
  for channel in range(3):
    x = first[:, :, channel].astype(np.float64)
    y = second[:, :, channel].astype(np.float64)
    values = []
    for top in range(x.shape[0] - 6):
      for left in range(x.shape[1] - 6):
        window_x = x[top : top + 7, left : left + 7].reshape(-1)
        window_y = y[top : top + 7, left : left + 7].reshape(-1)
        mean_x = window_x.mean()
        mean_y = window_y.mean()
        variance_x = window_x.var(ddof=1)
        variance_y = window_y.var(ddof=1)
        covariance = np.cov(window_x, window_y, ddof=1)[0, 1]
        values.append(
            (2 * mean_x * mean_y + _C1)
            * (2 * covariance + _C2)
            / ((mean_x**2 + mean_y**2 + _C1) * (variance_x + variance_y + _C2))
        )
    channel_means.append(np.mean(values))
  return float(np.mean(channel_means))


def _summary_fixture(
    *,
    n_frames: int = 5,
    n_identical: int = 0,
    psnr_median: float | None = 35.0,
    ssim_median: float = 0.95,
    ssim_min: float = 0.90,
    temporal_ssim_median: float | None = 0.90,
) -> dict[str, Any]:
  return {
      'n_clips': 1,
      'n_frames': n_frames,
      'n_identical_frames': n_identical,
      'psnr_db': {
          'median': psnr_median,
          'min': psnr_median,
          'mean': psnr_median,
      },
      'ssim': {
          'median': ssim_median,
          'min': ssim_min,
          'mean': ssim_median,
      },
      'temporal_psnr_db': {'median': 35.0, 'min': 35.0},
      'temporal_ssim': {
          'median': temporal_ssim_median,
          'min': temporal_ssim_median,
      },
      'flicker_ratio': {'median': 1.0},
  }


class MetricsTest(unittest.TestCase):

  def test_identical_frames(self):
    frame = _random_frame(1)
    self.assertEqual(0.0, compare_videos.mse(frame, frame.copy()))
    self.assertIsNone(compare_videos.psnr_db(0.0))
    self.assertEqual(1.0, compare_videos.ssim(frame, frame.copy()))

  def test_constant_difference(self):
    base = np.random.default_rng(2).integers(0, 200, (_SIZE, _SIZE, 3))
    for difference in (1, 7, 40):
      with self.subTest(difference=difference):
        first = base.astype(np.uint8)
        second = (base + difference).astype(np.uint8)
        error = compare_videos.mse(first, second)
        self.assertEqual(float(difference**2), error)
        psnr = compare_videos.psnr_db(error)
        self.assertIsNotNone(psnr)
        self.assertAlmostEqual(
            10 * math.log10(255**2 / difference**2), psnr, places=12
        )
        # The order does not matter, although uint8 cannot hold a negative
        # difference.
        self.assertEqual(error, compare_videos.mse(second, first))

  def test_ssim_of_two_constant_frames(self):
    for a, b in ((100, 100), (100, 140), (0, 255), (10, 0)):
      with self.subTest(a=a, b=b):
        first = np.full((16, 20, 3), a, dtype=np.uint8)
        second = np.full((16, 20, 3), b, dtype=np.uint8)
        self.assertAlmostEqual(
            (2 * a * b + _C1) / (a * a + b * b + _C1),
            compare_videos.ssim(first, second),
            places=12,
        )

  def test_ssim_equals_a_brute_force_window_loop(self):
    for seed, (height, width) in enumerate(((12, 10), (7, 7), (9, 23))):
      with self.subTest(height=height, width=width):
        first = _random_frame(seed, height, width)
        second = _noisy(first, seed + 100, 30)
        self.assertAlmostEqual(
            _brute_force_ssim(first, second),
            compare_videos.ssim(first, second),
            delta=1e-9,
        )
    unrelated = _random_frame(50, 12, 10), _random_frame(51, 12, 10)
    self.assertAlmostEqual(
        _brute_force_ssim(*unrelated),
        compare_videos.ssim(*unrelated),
        delta=1e-9,
    )

  def test_ssim_is_symmetric_and_drops_with_noise(self):
    frame = _random_frame(3)
    slightly = _noisy(frame, 4, 4)
    heavily = _noisy(frame, 5, 80)
    self.assertEqual(
        compare_videos.ssim(frame, slightly),
        compare_videos.ssim(slightly, frame),
    )
    self.assertLess(
        compare_videos.ssim(frame, heavily),
        compare_videos.ssim(frame, slightly),
    )
    self.assertLess(compare_videos.ssim(frame, slightly), 1.0)

  def test_ssim_matches_skimage(self):
    for seed, (height, width) in enumerate(((40, 33), (64, 64), (7, 9))):
      with self.subTest(height=height, width=width):
        first = _random_frame(seed + 10, height, width)
        second = _noisy(first, seed + 20, 25)
        expected = metrics.structural_similarity(
            first, second, channel_axis=2, data_range=255
        )
        self.assertAlmostEqual(
            float(expected), compare_videos.ssim(first, second), delta=1e-6
        )

  def test_ssim_rejects_unusable_shapes(self):
    with self.assertRaisesRegex(ValueError, 'shapes differ'):
      compare_videos.ssim(_random_frame(1, 8, 8), _random_frame(1, 8, 9))
    with self.assertRaisesRegex(ValueError, 'sides >= 7'):
      compare_videos.ssim(_random_frame(1, 6, 20), _random_frame(2, 6, 20))

  def test_temporal_metrics_on_hand_built_three_frame_clip(self):
    # Hand-built 3-frame clip: known per-frame jumps so every difference frame
    # and flicker figure can be checked analytically.
    base = np.zeros((16, 16, 3), dtype=np.uint8)
    for row in range(16):
      for col in range(16):
        base[row, col] = (50 + row * 4, 80 + col * 4, 100 + (row + col) * 2)
    ref = np.stack(
        [
            base,
            (base.astype(np.int16) + 20).astype(np.uint8),
            (base.astype(np.int16) - 10).astype(np.uint8),
        ],
        axis=0,
    )
    # Test clip shifts frame 1 by +24 (diff +24 vs +20 -> d_test=139 vs
    # d_ref=137) and frame 2 by -26 relative to frame 1 (diff -26 vs -30 ->
    # d_test=114 vs d_ref=112).
    test = np.stack(
        [
            base,
            (base.astype(np.int16) + 24).astype(np.uint8),
            (base.astype(np.int16) - 2).astype(np.uint8),
        ],
        axis=0,
    )
    # Check extreme values of difference_frame too.
    low = np.zeros((8, 8, 3), dtype=np.uint8)
    high = np.full((8, 8, 3), 255, dtype=np.uint8)
    self.assertTrue(
        np.all(compare_videos.difference_frame(high, low) == 0)
    )
    self.assertTrue(
        np.all(compare_videos.difference_frame(low, high) == 255)
    )
    self.assertTrue(
        np.all(compare_videos.difference_frame(low, low) == 127)
    )

    temporal = compare_videos.temporal_metrics(ref, test)
    self.assertEqual([1, 2], [diff['frame'] for diff in temporal['diffs']])
    # Transition 1: d_ref = (20+255)//2 = 137, d_test = (24+255)//2 = 139.
    # Transition 2: d_ref = (-30+255)//2 = 112, d_test = (-26+255)//2 = 114.
    expected_mse = 4.0
    expected_psnr = 10.0 * math.log10(255.0**2 / expected_mse)
    for diff_entry, ref_val, test_val in zip(
        temporal['diffs'], (137, 112), (139, 114)
    ):
      self.assertFalse(diff_entry['identical'])
      self.assertAlmostEqual(expected_mse, diff_entry['mse'], places=12)
      self.assertAlmostEqual(expected_psnr, diff_entry['psnr_db'], places=12)
      expected_ssim = (2 * ref_val * test_val + _C1) / (
          ref_val * ref_val + test_val * test_val + _C1
      )
      self.assertAlmostEqual(expected_ssim, diff_entry['ssim'], places=12)
    # ref flicker: mean of |+20| and |-30| = 25.0.
    # test flicker: mean of |+24| and |-26| = 25.0 -> ratio 1.0.
    self.assertAlmostEqual(25.0, temporal['ref_flicker'], places=12)
    self.assertAlmostEqual(25.0, temporal['test_flicker'], places=12)
    self.assertAlmostEqual(1.0, temporal['flicker_ratio'], places=12)

    # Also verify non-unit flicker_ratio with asymmetric motion.
    doubled = np.stack(
        [
            base,
            (base.astype(np.int16) + 40).astype(np.uint8),
            (base.astype(np.int16) - 20).astype(np.uint8),
        ],
        axis=0,
    )
    temporal2 = compare_videos.temporal_metrics(ref, doubled)
    self.assertAlmostEqual(50.0, temporal2['test_flicker'], places=12)
    self.assertAlmostEqual(2.0, temporal2['flicker_ratio'], places=12)
    # Cross-check temporal SSIM against skimage on non-constant diffs.
    noisy_ref = _random_clip(11, frames=3, height=16, width=16)
    noisy_test = _noisy(noisy_ref, 12, 15)
    noisy_temporal = compare_videos.temporal_metrics(noisy_ref, noisy_test)
    for diff_entry in noisy_temporal['diffs']:
      t = diff_entry['frame']
      d_ref = compare_videos.difference_frame(noisy_ref[t - 1], noisy_ref[t])
      d_test = compare_videos.difference_frame(
          noisy_test[t - 1], noisy_test[t]
      )
      expected_ssim = float(
          metrics.structural_similarity(
              d_ref, d_test, channel_axis=2, data_range=255
          )
      )
      self.assertAlmostEqual(expected_ssim, diff_entry['ssim'], delta=1e-6)

  def test_flicker_ratio_zero_ref_and_single_frame(self):
    frame = _random_frame(7, 16, 16)
    static_ref = np.stack([frame, frame, frame], axis=0)
    moving_test = np.stack([frame, _noisy(frame, 8, 10), frame], axis=0)
    temporal = compare_videos.temporal_metrics(static_ref, moving_test)
    self.assertEqual(0.0, temporal['ref_flicker'])
    self.assertGreater(temporal['test_flicker'], 0.0)
    self.assertIsNone(temporal['flicker_ratio'])

    single_ref = frame[np.newaxis, ...]
    single_test = _noisy(frame, 9, 5)[np.newaxis, ...]
    single_temporal = compare_videos.temporal_metrics(single_ref, single_test)
    self.assertEqual([], single_temporal['diffs'])
    self.assertIsNone(single_temporal['ref_flicker'])
    self.assertIsNone(single_temporal['test_flicker'])
    self.assertIsNone(single_temporal['flicker_ratio'])

  def test_parity_level_at_all_threshold_boundaries(self):
    cases = [
        (
            'identical',
            _summary_fixture(n_frames=5, n_identical=5, psnr_median=None),
            protocol.PARITY_IDENTICAL,
        ),
        (
            'mismatch below 0.30',
            _summary_fixture(
                psnr_median=12.0, ssim_median=0.2999, ssim_min=0.20
            ),
            protocol.PARITY_MISMATCH,
        ),
        (
            'at 0.30 is loose not mismatch',
            _summary_fixture(
                psnr_median=15.0, ssim_median=0.30, ssim_min=0.25
            ),
            protocol.PARITY_LOOSE,
        ),
        (
            'strict at exact thresholds',
            _summary_fixture(
                psnr_median=30.0,
                ssim_median=0.90,
                ssim_min=0.80,
                temporal_ssim_median=0.80,
            ),
            protocol.PARITY_STRICT,
        ),
        (
            'strict for single frame (temporal None)',
            _summary_fixture(
                n_frames=1,
                psnr_median=30.0,
                ssim_median=0.90,
                ssim_min=0.80,
                temporal_ssim_median=None,
            ),
            protocol.PARITY_STRICT,
        ),
        (
            'loose when median PSNR below 30.0',
            _summary_fixture(
                psnr_median=29.9999,
                ssim_median=0.95,
                ssim_min=0.90,
                temporal_ssim_median=0.90,
            ),
            protocol.PARITY_LOOSE,
        ),
        (
            'loose when median SSIM below 0.90',
            _summary_fixture(
                psnr_median=35.0,
                ssim_median=0.8999,
                ssim_min=0.85,
                temporal_ssim_median=0.90,
            ),
            protocol.PARITY_LOOSE,
        ),
        (
            'loose when min SSIM below 0.80',
            _summary_fixture(
                psnr_median=35.0,
                ssim_median=0.95,
                ssim_min=0.7999,
                temporal_ssim_median=0.90,
            ),
            protocol.PARITY_LOOSE,
        ),
        (
            'loose when temporal SSIM below 0.80',
            _summary_fixture(
                psnr_median=35.0,
                ssim_median=0.95,
                ssim_min=0.90,
                temporal_ssim_median=0.7999,
            ),
            protocol.PARITY_LOOSE,
        ),
    ]
    for label, summary, expected in cases:
      with self.subTest(label):
        self.assertEqual(expected, protocol.parity_level(summary))

  def test_strip_size_and_frame_sampling(self):
    self.assertEqual([0, 1, 2, 3, 4], compare_videos.sample_frame_indices(5, 5))
    self.assertEqual([0, 2, 4, 6, 8], compare_videos.sample_frame_indices(9, 5))
    self.assertEqual([0, 2, 4], compare_videos.sample_frame_indices(5, 3))
    self.assertEqual([0, 4], compare_videos.sample_frame_indices(5, 2))
    self.assertEqual([0], compare_videos.sample_frame_indices(5, 1))
    self.assertEqual([0], compare_videos.sample_frame_indices(1, 5))
    self.assertEqual([0, 1, 2], compare_videos.sample_frame_indices(3, 5))
    sampled = compare_videos.sample_frame_indices(10, 5)
    self.assertEqual(5, len(sampled))
    self.assertEqual(0, sampled[0])
    self.assertEqual(9, sampled[-1])
    self.assertEqual(sorted(set(sampled)), sampled)
    with self.assertRaisesRegex(ValueError, '>= 1'):
      compare_videos.sample_frame_indices(0, 5)
    with self.assertRaisesRegex(ValueError, '>= 1'):
      compare_videos.sample_frame_indices(5, 0)

    self.assertEqual((20, 20), compare_videos.thumbnail_size(32, 32, 20))
    self.assertEqual((256, 144), compare_videos.thumbnail_size(720, 1280, 256))
    self.assertEqual((144, 256), compare_videos.thumbnail_size(1280, 720, 256))

    width2, height2 = compare_videos.strip_size(
        ['PyTorch Eager', 'LiteRT TRT-RTX'], [0, 2, 4], 32, 64, 32
    )
    width3, height3 = compare_videos.strip_size(
        ['Input LR', 'PyTorch Eager', 'LiteRT TRT-RTX'], [0, 2, 4], 32, 64, 32
    )
    self.assertEqual(width2 + 32, width3)
    self.assertEqual(height2, height3)
    self.assertGreater(height2, 3 * 16)


class CompareVideosTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.out_dir = os.path.join(self.tmp, 'compare out')
    self.profile = testing.TINY_PROFILE
    # 2 warm-up clips and 5 timed clips.
    self.clips = [_random_clip(index) for index in range(7)]

  def make_run(
      self,
      name: str,
      clips: Sequence[np.ndarray],
      *,
      backend: str = 'torch',
      mode: str = 'eager',
      variant: str | None = None,
      cache_state: str = 'none',
      profile: protocol.Profile | None = None,
      num_warmup: int = 2,
      content_id: str | None = None,
      settings: dict[str, Any] | None = None,
      change: Callable[[dict[str, Any]], None] | None = None,
  ) -> str:
    """Writes a run directory with `.npy` clips; returns its path."""
    run_dir = os.path.join(self.tmp, name)
    resolved_profile = profile or self.profile
    result = testing.make_result(
        backend=backend,
        mode=mode,
        variant=variant,
        profile=resolved_profile,
        cache_state=cache_state,
        num_warmup=num_warmup,
        num_timed=len(clips) - num_warmup,
        settings=settings,
    )
    if content_id is not None:
      result['inputs']['content_id'] = content_id
    for record, clip_pixels in zip(result['clips'], clips):
      path = os.path.join(run_dir, record['output'])
      os.makedirs(os.path.dirname(path), exist_ok=True)
      np.save(path, clip_pixels)
      record['output_sha256'] = protocol.sha256_file(path)
    if change is not None:
      change(result)
    result_lib.write_json_atomic(os.path.join(run_dir, 'result.json'), result)
    return run_dir

  def run_main(self, *argv: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = compare_videos.main(list(argv))
    return status, stdout.getvalue(), stderr.getvalue()

  def compare(
      self, reference: str, *tests: str, extra: Sequence[str] = ()
  ) -> tuple[int, str, str]:
    argv = ['--ref', reference, '--out_dir', self.out_dir, *extra]
    for test in tests:
      argv += ['--test', test]
    return self.run_main(*argv)

  def document(self, name: str) -> dict[str, Any]:
    with open(os.path.join(self.out_dir, name), encoding='utf-8') as f:
      return json.load(f)


class OutputsTest(CompareVideosTestCase):

  def test_compare_document_and_summary(self):
    test_clips = list(self.clips)
    for index in (3, 5):
      test_clips[index] = _noisy(self.clips[index], index + 100, 3 * index)
    reference = self.make_run('ref run', self.clips)
    test = self.make_run(
        'test run', test_clips, backend='litert', mode='npu', cache_state='warm'
    )
    status, stdout, stderr = self.compare(reference, test)
    self.assertEqual(0, status, stderr)
    name = (
        'compare__litert-npu-seedvr2-3b-t5_32x32-ga-warm'
        '__vs__torch-eager-seedvr2-3b-t5_32x32-ga-none.json'
    )
    self.assertIn(os.path.join(self.out_dir, name), stdout)
    document = self.document(name)
    self.assertEqual(
        {
            'schema',
            'created_utc',
            'include_warmup',
            'ref',
            'test',
            'clips',
            'summary',
            'ground_truth',
        },
        set(document),
    )
    self.assertEqual('v2v-bench-compare/1', document['schema'])
    self.assertFalse(document['include_warmup'])
    self.assertIsNone(document['ground_truth'])
    for key, run_dir in (('ref', reference), ('test', test)):
      result_path = os.path.join(run_dir, 'result.json')
      with open(result_path, encoding='utf-8') as f:
        result = json.load(f)
      self.assertEqual(
          {
              'config_id': result['run']['config_id'],
              'run_id': result['run']['run_id'],
              'result_path': result_path,
              'result_sha256': protocol.sha256_file(result_path),
          },
          document[key],
      )
    # Warm-up clips 0 and 1 are left out.
    self.assertEqual(
        [2, 3, 4, 5, 6], [clip['index'] for clip in document['clips']]
    )

    psnr_values = []
    ssim_values = []
    temporal_psnr_values = []
    temporal_ssim_values = []
    flicker_ratios = []
    for clip in document['clips']:
      index = clip['index']
      self.assertEqual(index, clip['seed'])
      self.assertEqual(index, clip['noise_slice'])
      self.assertEqual(f'outputs/clip_{index:03d}.npy', clip['ref_output'])
      self.assertEqual(f'outputs/clip_{index:03d}.npy', clip['test_output'])
      self.assertEqual(_FRAMES, len(clip['frames']))
      for frame in clip['frames']:
        t = frame['frame']
        first = self.clips[index][t]
        second = test_clips[index][t]
        error = float(
            np.mean((first.astype(np.float64) - second.astype(np.float64)) ** 2)
        )
        self.assertAlmostEqual(error, frame['mse'], places=9)
        self.assertEqual(index not in (3, 5), frame['identical'])
        expected_ssim = float(
            metrics.structural_similarity(
                first, second, channel_axis=2, data_range=255
            )
        )
        self.assertAlmostEqual(expected_ssim, frame['ssim'], delta=1e-6)
        ssim_values.append(frame['ssim'])
        if frame['identical']:
          self.assertIsNone(frame['psnr_db'])
          self.assertEqual(1.0, frame['ssim'])
        else:
          expected_psnr = 10 * math.log10(255**2 / error)
          self.assertAlmostEqual(expected_psnr, frame['psnr_db'], places=9)
          psnr_values.append(frame['psnr_db'])
      temporal = clip['temporal']
      self.assertEqual(_FRAMES - 1, len(temporal['diffs']))
      for diff in temporal['diffs']:
        temporal_ssim_values.append(diff['ssim'])
        if not diff['identical']:
          temporal_psnr_values.append(diff['psnr_db'])
      flicker_ratios.append(temporal['flicker_ratio'])

    expected_summary: dict[str, Any] = {
        'n_clips': 5,
        'n_frames': 25,
        'n_identical_frames': 15,
        'psnr_db': {
            'median': statistics.median(psnr_values),
            'min': min(psnr_values),
            'mean': statistics.mean(psnr_values),
        },
        'ssim': {
            'median': statistics.median(ssim_values),
            'min': min(ssim_values),
            'mean': statistics.mean(ssim_values),
        },
        'temporal_psnr_db': {
            'median': statistics.median(temporal_psnr_values),
            'min': min(temporal_psnr_values),
        },
        'temporal_ssim': {
            'median': statistics.median(temporal_ssim_values),
            'min': min(temporal_ssim_values),
        },
        'flicker_ratio': {
            'median': statistics.median(flicker_ratios),
        },
    }
    expected_summary['parity_level'] = protocol.parity_level(expected_summary)
    self.assertEqual(expected_summary, document['summary'])
    self.assertLess(document['summary']['ssim']['min'], 1.0)

  def test_all_identical(self):
    reference = self.make_run('ref', self.clips)
    test = self.make_run(
        'test', self.clips, backend='litert', mode='npu', cache_state='warm'
    )
    self.assertEqual(0, self.compare(reference, test)[0])
    (name,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    summary = self.document(name)['summary']
    self.assertEqual(
        {
            'n_clips': 5,
            'n_frames': 25,
            'n_identical_frames': 25,
            'psnr_db': {'median': None, 'min': None, 'mean': None},
            'ssim': {'median': 1.0, 'min': 1.0, 'mean': 1.0},
            'temporal_psnr_db': {'median': None, 'min': None},
            'temporal_ssim': {'median': 1.0, 'min': 1.0},
            'flicker_ratio': {'median': 1.0},
            'parity_level': protocol.PARITY_IDENTICAL,
        },
        summary,
    )

  def test_include_warmup(self):
    reference = self.make_run('ref', self.clips)
    test = self.make_run(
        'test', self.clips, backend='litert', mode='npu', cache_state='warm'
    )
    self.assertEqual(
        0, self.compare(reference, test, extra=['--include_warmup'])[0]
    )
    (name,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    document = self.document(name)
    self.assertTrue(document['include_warmup'])
    self.assertEqual(list(range(7)), [c['index'] for c in document['clips']])
    self.assertEqual('warmup', document['clips'][0]['kind'])
    self.assertEqual(7, document['summary']['n_clips'])
    self.assertEqual(35, document['summary']['n_frames'])
    strips = [n for n in os.listdir(self.out_dir) if n.startswith('strip__')]
    self.assertEqual(7, len(strips))

  def test_single_frame_clip_temporal_summary_is_null(self):
    single_profile = protocol.make_profile(1, 16, 16, 32, 32)
    ref_clips = [_random_clip(i, frames=1) for i in range(3)]
    test_clips = [_noisy(clip, i + 50, 2) for i, clip in enumerate(ref_clips)]
    reference = self.make_run(
        'ref', ref_clips, profile=single_profile, num_warmup=1
    )
    test = self.make_run(
        'test',
        test_clips,
        backend='litert',
        mode='npu',
        cache_state='warm',
        profile=single_profile,
        num_warmup=1,
    )
    status, _, stderr = self.compare(reference, test)
    self.assertEqual(0, status, stderr)
    (name,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    summary = self.document(name)['summary']
    self.assertEqual({'median': None, 'min': None}, summary['temporal_psnr_db'])
    self.assertEqual({'median': None, 'min': None}, summary['temporal_ssim'])
    self.assertEqual({'median': None}, summary['flicker_ratio'])
    self.assertEqual(protocol.PARITY_STRICT, summary['parity_level'])

  def test_parity_levels_end_to_end(self):
    reference = self.make_run('ref', self.clips)
    cases = [
        ('identical', list(self.clips), protocol.PARITY_IDENTICAL),
        (
            'strict',
            [_noisy(c, i + 10, 2) for i, c in enumerate(self.clips)],
            protocol.PARITY_STRICT,
        ),
        (
            'loose',
            [_noisy(c, i + 20, 25) for i, c in enumerate(self.clips)],
            protocol.PARITY_LOOSE,
        ),
        (
            'mismatch',
            [_random_clip(i + 500) for i in range(len(self.clips))],
            protocol.PARITY_MISMATCH,
        ),
    ]
    for label, test_clips, expected_level in cases:
      with self.subTest(label):
        out_dir = os.path.join(self.tmp, f'out_{label}')
        test = self.make_run(
            f'test_{label}',
            test_clips,
            backend='litert',
            mode='npu',
            variant=label,
            cache_state='warm',
        )
        status, _, stderr = self.run_main(
            '--ref', reference, '--test', test, '--out_dir', out_dir
        )
        self.assertEqual(0, status, stderr)
        (name,) = [n for n in os.listdir(out_dir) if n.endswith('.json')]
        with open(os.path.join(out_dir, name), encoding='utf-8') as f:
          doc = json.load(f)
        self.assertEqual(expected_level, doc['summary']['parity_level'])

  def test_strips_with_and_without_inputs_dir(self):
    wide_profile = protocol.make_profile(5, 16, 32, 32, 64)
    inputs_dir = os.path.join(self.tmp, 'inputs_wide')
    manifest = testing.write_inputs(inputs_dir, profile=wide_profile)
    lr_u8 = np.load(os.path.join(inputs_dir, protocol.LR_U8_NAME))
    ref_clips = [
        _random_clip(i, frames=5, height=32, width=64) for i in range(7)
    ]
    test_clips = [_noisy(c, i + 50, 5) for i, c in enumerate(ref_clips)]
    reference = self.make_run(
        'ref',
        ref_clips,
        profile=wide_profile,
        content_id=manifest['content_id'],
    )
    test = self.make_run(
        'test',
        test_clips,
        backend='litert',
        mode='npu',
        cache_state='warm',
        profile=wide_profile,
        content_id=manifest['content_id'],
    )
    stem = (
        'litert-npu-seedvr2-3b-t5_32x64-ga-warm'
        '__vs__torch-eager-seedvr2-3b-t5_32x64-ga-none'
    )

    out_without = os.path.join(self.tmp, 'out_no_inputs')
    status, _, stderr = self.run_main(
        '--ref',
        reference,
        '--test',
        test,
        '--out_dir',
        out_without,
        '--strip_frames',
        '3',
        '--thumb',
        '32',
    )
    self.assertEqual(0, status, stderr)
    names_without = sorted(os.listdir(out_without))
    self.assertEqual(
        [f'strip__{stem}__clip{i:03d}.png' for i in range(2, 7)],
        [n for n in names_without if n.endswith('.png')],
    )
    expected_w2, expected_h2 = compare_videos.strip_size(
        ['PyTorch Eager', 'LiteRT TRT-RTX'], [0, 2, 4], 32, 64, 32
    )
    with Image.open(
        os.path.join(out_without, f'strip__{stem}__clip002.png')
    ) as strip2:
      self.assertEqual((expected_w2, expected_h2), strip2.size)
      header_h = expected_h2 - 3 * 16
      margin_w = expected_w2 - 2 * 32
      strip2_arr = np.asarray(strip2.convert('RGB'))
      # Row 0 = frame 0, col 0 = reference clip 2.
      cell_ref0 = strip2_arr[
          header_h : header_h + 16, margin_w : margin_w + 32
      ]
      expected_ref0 = np.asarray(
          Image.fromarray(ref_clips[2][0]).resize(
              (32, 16), resample=Image.Resampling.BICUBIC
          )
      )
      np.testing.assert_array_equal(expected_ref0, cell_ref0)
      # Row 2 = frame 4 (last frame), col 1 = test clip 2.
      cell_test4 = strip2_arr[
          header_h + 2 * 16 : header_h + 3 * 16,
          margin_w + 32 : margin_w + 64,
      ]
      expected_test4 = np.asarray(
          Image.fromarray(test_clips[2][4]).resize(
              (32, 16), resample=Image.Resampling.BICUBIC
          )
      )
      np.testing.assert_array_equal(expected_test4, cell_test4)

    out_with = os.path.join(self.tmp, 'out_with_inputs')
    status, _, stderr = self.run_main(
        '--ref',
        reference,
        '--test',
        test,
        '--inputs_dir',
        inputs_dir,
        '--out_dir',
        out_with,
        '--strip_frames',
        '3',
        '--thumb',
        '32',
    )
    self.assertEqual(0, status, stderr)
    expected_w3, expected_h3 = compare_videos.strip_size(
        ['Input LR', 'PyTorch Eager', 'LiteRT TRT-RTX'], [0, 2, 4], 32, 64, 32
    )
    # Adding --inputs_dir adds one column (Input LR) of width 32.
    self.assertEqual(expected_w2 + 32, expected_w3)
    self.assertEqual(expected_h2, expected_h3)
    with Image.open(
        os.path.join(out_with, f'strip__{stem}__clip002.png')
    ) as strip3:
      self.assertEqual((expected_w3, expected_h3), strip3.size)
      header_h = expected_h3 - 3 * 16
      margin_w = expected_w3 - 3 * 32
      strip3_arr = np.asarray(strip3.convert('RGB'))
      # Col 0 = Input LR nearest-neighbour scaled, row 1 = frame 2.
      cell_lr2 = strip3_arr[
          header_h + 16 : header_h + 32, margin_w : margin_w + 32
      ]
      expected_lr2 = np.asarray(
          Image.fromarray(lr_u8[2]).resize(
              (32, 16), resample=Image.Resampling.NEAREST
          )
      )
      np.testing.assert_array_equal(expected_lr2, cell_lr2)

  def test_multiple_tests_strips_and_side_by_side(self):
    inputs_dir = os.path.join(self.tmp, 'inputs_multi')
    manifest = testing.write_inputs(inputs_dir, profile=self.profile)
    reference = self.make_run(
        'ref', self.clips, content_id=manifest['content_id']
    )
    first = self.make_run(
        'first',
        self.clips,
        backend='litert',
        mode='npu',
        cache_state='cold',
        content_id=manifest['content_id'],
    )
    second = self.make_run(
        'second',
        self.clips,
        backend='litert',
        mode='npu',
        cache_state='warm',
        content_id=manifest['content_id'],
    )
    status, _, stderr = self.compare(
        reference,
        first,
        second,
        extra=[
            '--inputs_dir',
            inputs_dir,
            '--thumb',
            '24',
            '--strip_frames',
            '2',
        ],
    )
    self.assertEqual(0, status, stderr)
    names = sorted(os.listdir(self.out_dir))
    self.assertEqual(2, len([n for n in names if n.startswith('compare__')]))
    # 5 timed clips x 2 tests = 10 per-test strips, plus 5 shared side_by_side.
    self.assertEqual(10, len([n for n in names if n.startswith('strip__')]))
    shared = [n for n in names if n.startswith('side_by_side__')]
    self.assertEqual(
        [f'side_by_side__clip{i:03d}.png' for i in range(2, 7)], shared
    )
    expected_size = compare_videos.strip_size(
        ['Input LR', 'PyTorch Eager', 'LiteRT TRT-RTX', 'LiteRT TRT-RTX'],
        [0, 4],
        32,
        32,
        24,
    )
    with Image.open(os.path.join(self.out_dir, shared[0])) as img:
      self.assertEqual(expected_size, img.size)

  def test_ground_truth_section_with_inputs_dir(self):
    inputs_dir = os.path.join(self.tmp, 'inputs_gt')
    manifest = testing.write_inputs(inputs_dir, profile=self.profile)
    ref_u8 = np.load(os.path.join(inputs_dir, protocol.REFERENCE_U8_NAME))
    in_u8 = np.load(os.path.join(inputs_dir, protocol.INPUT_U8_NAME))
    # Reference clips match reference_u8 identically; test clips add +-4 noise.
    ref_clips = [ref_u8.copy() for _ in range(7)]
    test_clips = [_noisy(ref_u8, 200 + i, 4) for i in range(7)]
    reference = self.make_run(
        'ref', ref_clips, content_id=manifest['content_id']
    )
    test = self.make_run(
        'test',
        test_clips,
        backend='litert',
        mode='npu',
        cache_state='warm',
        content_id=manifest['content_id'],
    )
    status, _, stderr = self.compare(
        reference, test, extra=['--inputs_dir', inputs_dir]
    )
    self.assertEqual(0, status, stderr)
    (name,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    gt = self.document(name)['ground_truth']
    self.assertIsNotNone(gt)
    self.assertEqual(os.path.abspath(inputs_dir), gt['inputs_dir'])
    self.assertEqual(manifest['content_id'], gt['content_id'])
    self.assertEqual(
        protocol.sha256_file(
            os.path.join(inputs_dir, protocol.REFERENCE_U8_NAME)
        ),
        gt['reference_u8_sha256'],
    )
    # input_u8 against reference_u8: 5 frames.
    in_psnrs = []
    in_ssims = []
    for t in range(_FRAMES):
      err = compare_videos.mse(in_u8[t], ref_u8[t])
      in_psnrs.append(compare_videos.psnr_db(err))
      in_ssims.append(compare_videos.ssim(in_u8[t], ref_u8[t]))
    self.assertEqual(5, gt['input_u8']['n_frames'])
    self.assertEqual(0, gt['input_u8']['n_identical_frames'])
    self.assertAlmostEqual(
        statistics.median(in_psnrs),
        gt['input_u8']['psnr_db']['median'],
        places=9,
    )
    self.assertAlmostEqual(
        statistics.median(in_ssims),
        gt['input_u8']['ssim']['median'],
        places=9,
    )
    # ref run is identical to reference_u8 -> all 25 timed frames identical.
    self.assertEqual(
        {
            'n_clips': 5,
            'n_frames': 25,
            'n_identical_frames': 25,
            'psnr_db': {'median': None, 'min': None, 'mean': None},
            'ssim': {'median': 1.0, 'min': 1.0, 'mean': 1.0},
        },
        gt['ref'],
    )
    # test run vs reference_u8 over timed clips 2..6.
    test_psnrs = []
    test_ssims = []
    for clip_idx in range(2, 7):
      for t in range(_FRAMES):
        err = compare_videos.mse(test_clips[clip_idx][t], ref_u8[t])
        test_psnrs.append(compare_videos.psnr_db(err))
        test_ssims.append(
            compare_videos.ssim(test_clips[clip_idx][t], ref_u8[t])
        )
    self.assertEqual(5, gt['test']['n_clips'])
    self.assertEqual(25, gt['test']['n_frames'])
    self.assertEqual(0, gt['test']['n_identical_frames'])
    self.assertAlmostEqual(
        statistics.median(test_psnrs),
        gt['test']['psnr_db']['median'],
        places=9,
    )
    self.assertAlmostEqual(
        min(test_psnrs), gt['test']['psnr_db']['min'], places=9
    )
    self.assertAlmostEqual(
        statistics.mean(test_psnrs), gt['test']['psnr_db']['mean'], places=9
    )
    self.assertAlmostEqual(
        statistics.median(test_ssims), gt['test']['ssim']['median'], places=9
    )

  def test_two_test_runs_of_one_configuration_get_distinct_files(self):
    reference = self.make_run('ref', self.clips)
    first = self.make_run(
        'first', self.clips, backend='litert', mode='npu', cache_state='warm'
    )
    second = self.make_run(
        'second', self.clips, backend='litert', mode='npu', cache_state='warm'
    )
    self.assertEqual(0, self.compare(reference, first, second)[0])
    stem = (
        'litert-npu-seedvr2-3b-t5_32x32-ga-warm'
        '__vs__torch-eager-seedvr2-3b-t5_32x32-ga-none'
    )
    names = sorted(n for n in os.listdir(self.out_dir) if n.endswith('.json'))
    self.assertEqual(
        [f'compare__{stem}.json', f'compare__{stem}__2.json'], names
    )
    self.assertEqual(
        os.path.join(second, 'result.json'),
        self.document(f'compare__{stem}__2.json')['test']['result_path'],
    )
    self.assertTrue(
        os.path.isfile(
            os.path.join(self.out_dir, f'strip__{stem}__2__clip002.png')
        )
    )


class NotComparableTest(CompareVideosTestCase):

  def assert_not_comparable(
      self,
      test: str,
      message: str,
      reference: str | None = None,
      extra: Sequence[str] = (),
  ) -> None:
    reference = reference or self.make_run('ref', self.clips)
    status, stdout, stderr = self.compare(reference, test, extra=extra)
    self.assertEqual(3, status, stderr)
    self.assertIn(message, stderr)
    self.assertEqual('', stdout)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_different_content_id(self):
    test = self.make_run('test', self.clips, content_id='f' * 64)
    self.assert_not_comparable(test, 'content_id')

  def test_different_profile(self):
    other_profile = protocol.make_profile(5, 32, 32, 64, 64)
    test = self.make_run('test', self.clips, profile=other_profile)
    self.assert_not_comparable(test, 'profile is t5_32x32 in')

  def test_different_dimensions_same_profile_name(self):
    # Same custom profile name (t5_32x32) but different lr_height/lr_width.
    scale1_profile = protocol.make_profile(5, 32, 32, 32, 32)
    self.assertEqual(self.profile.name, scale1_profile.name)
    test = self.make_run('test', self.clips, profile=scale1_profile)
    self.assert_not_comparable(test, 'lr_height is 16 in')

  def test_different_vae_posterior(self):
    test = self.make_run(
        'test',
        self.clips,
        backend='litert',
        mode='npu',
        cache_state='warm',
        settings={'vae_posterior': 'sample'},
    )
    self.assert_not_comparable(test, "vae_posterior is 'mode' in")

  def test_different_seed(self):
    def other_seed(result: dict[str, Any]) -> None:
      result['clips'][3]['seed'] = 103

    test = self.make_run('test', self.clips, change=other_seed)
    self.assert_not_comparable(test, 'seed')

    # Also check compare_runs directly (bypassing result.validate's
    # seed == index check).
    reference_dir = self.make_run('ref_direct', self.clips)
    ref_run = compare_videos.load_run(reference_dir)
    mutated = json.loads(json.dumps(ref_run.result))
    mutated['clips'][3]['seed'] = 103
    bad_run = compare_videos.Run(
        run_dir=ref_run.run_dir,
        result_path=ref_run.result_path,
        result_sha256=ref_run.result_sha256,
        result=mutated,
    )
    with self.assertRaisesRegex(
        compare_videos.NotComparableError, 'clip 3: seed is 3 in'
    ):
      compare_videos.compare_runs(ref_run, bad_run, include_warmup=False)

  def test_different_noise_slice(self):
    def other_slice(result: dict[str, Any]) -> None:
      result['clips'][4]['noise_slice'] = 104

    test = self.make_run('test', self.clips, change=other_slice)
    self.assert_not_comparable(test, 'noise_slice')

    reference_dir = self.make_run('ref_direct_slice', self.clips)
    ref_run = compare_videos.load_run(reference_dir)
    mutated = json.loads(json.dumps(ref_run.result))
    mutated['clips'][4]['noise_slice'] = 104
    bad_run = compare_videos.Run(
        run_dir=ref_run.run_dir,
        result_path=ref_run.result_path,
        result_sha256=ref_run.result_sha256,
        result=mutated,
    )
    with self.assertRaisesRegex(
        compare_videos.NotComparableError, 'clip 4: noise_slice is 4 in'
    ):
      compare_videos.compare_runs(ref_run, bad_run, include_warmup=False)

  def test_clip_of_another_shape(self):
    clips = list(self.clips)
    clips[4] = _random_clip(4, frames=5, height=16, width=16)
    test = self.make_run('test', clips)
    self.assert_not_comparable(test, 'clip 4: the shape is [5, 32, 32, 3] in')

  def test_different_steps(self):
    def other_steps(result: dict[str, Any]) -> None:
      result['config']['steps'] = 4
      result['summary'] = result_lib.expected_summary(result)

    test = self.make_run('test', self.clips, change=other_steps)
    self.assert_not_comparable(test, 'steps is 1 in')

  def test_different_model(self):
    def other_model(result: dict[str, Any]) -> None:
      result['config']['model'] = 'seedvr2-7b'

    test = self.make_run('test', self.clips, change=other_model)
    self.assert_not_comparable(test, 'model is seedvr2-3b in')

  def test_failed_run(self):
    def failed(result: dict[str, Any]) -> None:
      result['status'] = result_lib.STATUS_FAILED
      result['error'] = result_lib.error_record(
          'generate', RuntimeError('out of memory')
      )

    test = self.make_run('test', self.clips, change=failed)
    self.assert_not_comparable(test, 'the run failed (out of memory)')
    good = self.make_run('good', self.clips)
    self.assert_not_comparable(good, 'the run failed', reference=test)

  def test_missing_clip_npy(self):
    test = self.make_run('test', self.clips)
    os.remove(os.path.join(test, 'outputs', 'clip_005.npy'))
    self.assert_not_comparable(test, 'clip_005.npy: the clip file is missing')

  def test_clip_npy_changed_after_the_run(self):
    test = self.make_run('test', self.clips)
    np.save(
        os.path.join(test, 'outputs', 'clip_003.npy'),
        _random_clip(99),
    )
    self.assert_not_comparable(test, 'is not the one the run wrote')

  def _spoil_clip(self, run_dir: str, name: str, content: bytes) -> None:
    """Replaces a clip file and records its new sha256 in result.json."""
    path = os.path.join(run_dir, 'outputs', name)
    with open(path, 'wb') as f:
      f.write(content)
    result_path = os.path.join(run_dir, 'result.json')
    with open(result_path, encoding='utf-8') as f:
      result = json.load(f)
    for record in result['clips']:
      if record['output'].endswith(name):
        record['output_sha256'] = protocol.sha256_file(path)
    result_lib.write_json_atomic(result_path, result)

  def _npy_bytes(self, array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, array)
    return buf.getvalue()

  def test_clip_npy_that_cannot_be_decoded(self):
    with open(
        os.path.join(
            self.make_run('good', self.clips), 'outputs', 'clip_004.npy'
        ),
        'rb',
    ) as f:
      valid = f.read()
    cases = {
        'truncated payload': valid[:-10],
        'header only': valid[:64],
        'not a npy': b'this is not a numpy file\n',
        'empty': b'',
        'float32 dtype': self._npy_bytes(self.clips[4].astype(np.float32)),
        'four channels': self._npy_bytes(
            np.zeros((5, 32, 32, 4), dtype=np.uint8)
        ),
        '3d array': self._npy_bytes(np.zeros((32, 32, 3), dtype=np.uint8)),
        'too small for ssim': self._npy_bytes(
            np.zeros((5, 4, 4, 3), dtype=np.uint8)
        ),
        'fortran order': self._npy_bytes(np.asfortranarray(self.clips[4])),
    }
    for number, (name, content) in enumerate(cases.items()):
      with self.subTest(name):
        test = self.make_run(f'test{number}', self.clips)
        self._spoil_clip(test, 'clip_004.npy', content)
        reference = self.make_run(f'reference{number}', self.clips)
        status, _, stderr = self.compare(reference, test)
        self.assertEqual(3, status, stderr)
        self.assertIn('clip_004.npy: cannot be decoded as a clip', stderr)
        self.assertIn(test, stderr)
        self.assertNotIn('Traceback', stderr)
        # The same damage in the reference run.
        status, _, stderr = self.compare(test, reference)
        self.assertEqual(3, status, stderr)
        self.assertIn('clip_004.npy: cannot be decoded as a clip', stderr)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_clip_npy_that_cannot_be_read(self):
    if os.geteuid() == 0:
      self.skipTest('root reads files without permissions')
    test = self.make_run('test', self.clips)
    path = os.path.join(test, 'outputs', 'clip_005.npy')
    os.chmod(path, 0)
    self.addCleanup(os.chmod, path, 0o644)
    status, _, stderr = self.compare(
        self.make_run('reference', self.clips), test
    )
    self.assertEqual(3, status, stderr)
    self.assertIn('clip_005.npy', stderr)
    self.assertNotIn('Traceback', stderr)

  def test_inputs_dir_errors(self):
    inputs_dir = os.path.join(self.tmp, 'inputs_bad')
    testing.write_inputs(inputs_dir, profile=self.profile)
    # Runs have testing.make_result's default content_id != manifest content_id.
    test = self.make_run('test_mismatch_inputs', self.clips)
    self.assert_not_comparable(
        test, 'content_id', extra=['--inputs_dir', inputs_dir]
    )
    # Tamper a file inside inputs_dir.
    with open(
        os.path.join(inputs_dir, protocol.REFERENCE_U8_NAME), 'r+b'
    ) as f:
      f.seek(-1, os.SEEK_END)
      byte = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes([byte[0] ^ 0xFF]))
    self.assert_not_comparable(
        test,
        protocol.REFERENCE_U8_NAME,
        extra=['--inputs_dir', inputs_dir],
    )
    # Missing inputs_dir.
    self.assert_not_comparable(
        test,
        'cannot use inputs',
        extra=['--inputs_dir', os.path.join(self.tmp, 'no_such_inputs')],
    )

  def test_out_dir_that_is_a_file(self):
    reference = self.make_run('reference', self.clips)
    test = self.make_run('test', self.clips)
    self.out_dir = os.path.join(self.tmp, 'a file')
    with open(self.out_dir, 'w', encoding='utf-8') as f:
      f.write('kept')
    for out_dir in (self.out_dir, os.path.join(self.out_dir, 'below')):
      with self.subTest(out_dir=out_dir):
        status, _, stderr = self.run_main(
            '--ref', reference, '--test', test, '--out_dir', out_dir
        )
        self.assertEqual(3, status, stderr)
        self.assertIn('compare_videos: error:', stderr)
        self.assertIn(self.out_dir, stderr)
        self.assertNotIn('Traceback', stderr)
    with open(self.out_dir, encoding='utf-8') as f:
      self.assertEqual('kept', f.read())

  def test_run_with_fewer_clips(self):
    test = self.make_run('test', self.clips[:5])
    self.assert_not_comparable(test, 'has no clip 5')

  def test_missing_or_invalid_result(self):
    self.assert_not_comparable(
        os.path.join(self.tmp, 'no such run'), 'cannot use the run'
    )
    test = self.make_run('test', self.clips)
    with open(os.path.join(test, 'result.json'), 'w', encoding='utf-8') as f:
      f.write('{"schema": "v2v-bench-result/1"}')
    self.assert_not_comparable(test, 'invalid result')

  def test_usage_errors(self):
    self.assertEqual(2, self.run_main('--ref', 'a', '--out_dir', 'o')[0])
    self.assertEqual(
        2,
        self.run_main(
            '--ref', 'a', '--test', 'b', '--out_dir', 'o', '--strip_frames', '0'
        )[0],
    )
    self.assertEqual(
        2,
        self.run_main(
            '--ref', 'a', '--test', 'b', '--out_dir', 'o', '--thumb', '15'
        )[0],
    )
    status, stdout, _ = self.run_main('--help')
    self.assertEqual(0, status)
    self.assertIn('--include_warmup', stdout)
    self.assertIn('--inputs_dir', stdout)
    self.assertIn('--strip_frames', stdout)


if __name__ == '__main__':
  unittest.main()
