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

import statistics
from typing import Any
import unittest

from litert.vendors.nvidia.benchmark.video.seedvr2 import timing


class _ScriptedClock:
  """A clock that returns scripted times and logs every sync and read."""

  def __init__(self, times_s: list[float]):
    self._times_s = list(times_s)
    self.events: list[str] = []

  def clock(self) -> float:
    self.events.append('clock')
    return self._times_s.pop(0)

  def sync(self) -> None:
    self.events.append('sync')

  def on_border(self, border: str) -> None:
    self.events.append(f'border:{border}')


def _clip(
    kind: str,
    encode_ms: float,
    dit_ms: float,
    decode_ms: float,
    offload_ms: float | None = None,
) -> dict[str, Any]:
  total_ms = encode_ms + dit_ms + decode_ms
  return {
      'kind': kind,
      'vae_encode_ms': encode_ms,
      'dit_ms': dit_ms,
      'vae_decode_ms': decode_ms,
      'total_ms': total_ms,
      'wall_ms': total_ms + (offload_ms or 0.0),
      'offload_ms': offload_ms,
  }


def _record(recorder: timing.StageRecorder) -> timing.ClipTiming:
  recorder.begin()
  for stage in timing.STAGES:
    recorder.mark(stage)
  return recorder.end()


class StageRecorderTest(unittest.TestCase):

  def test_stage_names(self):
    self.assertEqual(('vae_encode', 'dit', 'vae_decode'), timing.STAGES)
    self.assertEqual(
        ('vae_encode_ms', 'dit_ms', 'vae_decode_ms'), timing.STAGE_KEYS
    )

  def test_stages_are_differences_of_the_borders(self):
    # begin, vae_encode, dit, vae_decode, in seconds.
    scripted = _ScriptedClock([10.0, 10.25, 10.75, 11.0])
    clip = _record(
        timing.StageRecorder(clock=scripted.clock, sync=scripted.sync)
    )
    self.assertEqual(250.0, clip.vae_encode_ms)
    self.assertEqual(500.0, clip.dit_ms)
    self.assertEqual(250.0, clip.vae_decode_ms)
    self.assertEqual(1000.0, clip.total_ms)
    self.assertEqual(1000.0, clip.wall_ms)
    self.assertEqual(
        {
            'vae_encode_ms': 250.0,
            'dit_ms': 500.0,
            'vae_decode_ms': 250.0,
            'total_ms': 1000.0,
            'wall_ms': 1000.0,
        },
        clip.as_dict(),
    )

  def test_exclude_subtracts_from_open_stage_and_keeps_wall(self):
    # begin=1.0, encode=2.0 (excl 0.2), dit=5.0 (excl 0.5+0.3), decode=6.0.
    scripted = _ScriptedClock([1.0, 2.0, 5.0, 6.0])
    recorder = timing.StageRecorder(clock=scripted.clock, sync=scripted.sync)
    recorder.begin()
    recorder.exclude(0.2)
    self.assertAlmostEqual(0.8, recorder.mark('vae_encode'), places=9)
    recorder.exclude(0.5)
    recorder.exclude(0.3)
    self.assertAlmostEqual(2.2, recorder.mark('dit'), places=9)
    self.assertAlmostEqual(1.0, recorder.mark('vae_decode'), places=9)
    clip = recorder.end()
    self.assertAlmostEqual(800.0, clip.vae_encode_ms, places=6)
    self.assertAlmostEqual(2200.0, clip.dit_ms, places=6)
    self.assertAlmostEqual(1000.0, clip.vae_decode_ms, places=6)
    self.assertAlmostEqual(4000.0, clip.total_ms, places=6)
    self.assertAlmostEqual(5000.0, clip.wall_ms, places=6)

  def test_exclude_misuse_raises(self):
    scripted = _ScriptedClock([0.0, 1.0, 2.0, 3.0])
    recorder = timing.StageRecorder(clock=scripted.clock)
    with self.assertRaisesRegex(timing.ProtocolError, 'outside an open stage'):
      recorder.exclude(0.1)
    recorder.begin()
    for bad in (-0.01, float('nan'), float('inf'), True):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          recorder.exclude(bad)
    recorder.mark('vae_encode')
    recorder.mark('dit')
    recorder.mark('vae_decode')
    with self.assertRaisesRegex(timing.ProtocolError, 'outside an open stage'):
      recorder.exclude(0.1)
    recorder.end()
    with self.assertRaisesRegex(timing.ProtocolError, 'outside an open stage'):
      recorder.exclude(0.1)

  def test_exclude_exceeding_stage_elapsed_raises(self):
    scripted = _ScriptedClock([0.0, 0.5, 1.0, 1.5])
    recorder = timing.StageRecorder(clock=scripted.clock)
    recorder.begin()
    recorder.exclude(0.6)
    with self.assertRaisesRegex(timing.ProtocolError, 'exceeding elapsed'):
      recorder.mark('vae_encode')

  def test_total_is_last_border_minus_first_and_the_sum_of_the_stages(self):
    scripted = _ScriptedClock([3.1, 3.2003, 3.3507, 3.4011])
    clip = _record(timing.StageRecorder(clock=scripted.clock))
    self.assertEqual((3.4011 - 3.1) * 1000.0, clip.total_ms)
    self.assertAlmostEqual(
        clip.vae_encode_ms + clip.dit_ms + clip.vae_decode_ms,
        clip.total_ms,
        places=9,
    )

  def test_one_sync_before_the_clock_at_every_border(self):
    scripted = _ScriptedClock([0.0, 1.0, 2.0, 3.0])
    recorder = timing.StageRecorder(clock=scripted.clock, sync=scripted.sync)
    recorder.begin()
    self.assertEqual(['sync', 'clock'], scripted.events)
    for stage in timing.STAGES:
      recorder.mark(stage)
    self.assertEqual(['sync', 'clock'] * 4, scripted.events)
    recorder.end()
    # end() reads no clock: the last border is the one of vae_decode.
    self.assertEqual(['sync', 'clock'] * 4, scripted.events)

  def test_on_border_runs_after_the_clock_was_read(self):
    scripted = _ScriptedClock([0.0, 1.0, 2.0, 3.0])
    _record(
        timing.StageRecorder(
            clock=scripted.clock,
            sync=scripted.sync,
            on_border=scripted.on_border,
        )
    )
    self.assertEqual(
        [
            'sync',
            'clock',
            'border:begin',
            'sync',
            'clock',
            'border:vae_encode',
            'sync',
            'clock',
            'border:dit',
            'sync',
            'clock',
            'border:vae_decode',
        ],
        scripted.events,
    )

  def test_default_clock_and_sync(self):
    clip = _record(timing.StageRecorder())
    self.assertGreaterEqual(clip.vae_encode_ms, 0.0)
    self.assertGreaterEqual(clip.total_ms, clip.dit_ms)

  def test_next_stage_follows_the_borders(self):
    recorder = timing.StageRecorder(clock=_ScriptedClock([0, 1, 2, 3]).clock)
    self.assertIsNone(recorder.next_stage)
    recorder.begin()
    self.assertEqual('vae_encode', recorder.next_stage)
    recorder.mark('vae_encode')
    self.assertEqual('dit', recorder.next_stage)
    recorder.mark('dit')
    self.assertEqual('vae_decode', recorder.next_stage)
    recorder.mark('vae_decode')
    self.assertIsNone(recorder.next_stage)
    recorder.end()
    self.assertIsNone(recorder.next_stage)

  def test_mark_before_begin_fails(self):
    recorder = timing.StageRecorder()
    with self.assertRaisesRegex(timing.ProtocolError, 'outside begin'):
      recorder.mark('vae_encode')

  def test_begin_twice_fails(self):
    recorder = timing.StageRecorder()
    recorder.begin()
    with self.assertRaisesRegex(timing.ProtocolError, 'begin'):
      recorder.begin()

  def test_stages_out_of_order_fail(self):
    for done, wrong in (
        ((), 'dit'),
        ((), 'vae_decode'),
        (('vae_encode',), 'vae_decode'),
        (('vae_encode',), 'vae_encode'),
        (('vae_encode', 'dit'), 'dit'),
        (('vae_encode', 'dit'), 'vae_encode'),
        ((), 'text_encode'),
    ):
      with self.subTest(done=done, wrong=wrong):
        recorder = timing.StageRecorder()
        recorder.begin()
        for stage in done:
          recorder.mark(stage)
        with self.assertRaisesRegex(
            timing.ProtocolError, 'when the next border is'
        ):
          recorder.mark(wrong)

  def test_fourth_mark_fails(self):
    recorder = timing.StageRecorder()
    recorder.begin()
    for stage in timing.STAGES:
      recorder.mark(stage)
    with self.assertRaisesRegex(
        timing.ProtocolError, r'next border is end\(\)'
    ):
      recorder.mark('vae_decode')

  def test_end_needs_every_border(self):
    with self.assertRaisesRegex(timing.ProtocolError, 'before begin'):
      timing.StageRecorder().end()
    for done in ((), ('vae_encode',), ('vae_encode', 'dit')):
      with self.subTest(done=done):
        recorder = timing.StageRecorder()
        recorder.begin()
        for stage in done:
          recorder.mark(stage)
        with self.assertRaisesRegex(
            timing.ProtocolError,
            rf"end\(\) before mark\('{timing.STAGES[len(done)]}'\)",
        ):
          recorder.end()

  def test_a_recorder_serves_one_clip(self):
    recorder = timing.StageRecorder()
    _record(recorder)
    with self.assertRaisesRegex(timing.ProtocolError, 'end.. called twice'):
      recorder.end()
    with self.assertRaises(timing.ProtocolError):
      recorder.begin()
    with self.assertRaises(timing.ProtocolError):
      recorder.mark('vae_encode')


class StatsTest(unittest.TestCase):

  def test_statistics_of_several_values(self):
    values = [4.0, 1.0, 3.0, 2.0, 10.0]
    self.assertEqual(
        {
            'median': 3.0,
            'mean': 4.0,
            'min': 1.0,
            'max': 10.0,
            'stdev': statistics.stdev(values),
            'n': 5,
        },
        timing.stats(values),
    )

  def test_even_count_median_is_the_mean_of_the_middle_pair(self):
    self.assertEqual(2.5, timing.stats([1.0, 2.0, 3.0, 4.0])['median'])

  def test_one_value_has_stdev_zero(self):
    self.assertEqual(
        {
            'median': 7.5,
            'mean': 7.5,
            'min': 7.5,
            'max': 7.5,
            'stdev': 0.0,
            'n': 1,
        },
        timing.stats([7.5]),
    )

  def test_rejects_no_values(self):
    with self.assertRaisesRegex(ValueError, 'at least one value'):
      timing.stats([])


class SummarizeTest(unittest.TestCase):

  def _formal_clips(self) -> list[dict[str, Any]]:
    clips = [_clip('warmup', 900.0, 5000.0, 700.0) for _ in range(2)]
    clips += [
        _clip('timed', 40.0 + i, 100.0 + 2 * i, 60.0 - i) for i in range(5)
    ]
    return clips

  def test_formal_run(self):
    summary = timing.summarize(self._formal_clips(), 1, 1, 2)
    self.assertEqual(
        [
            'dit_ms',
            'e2e_ms',
            'formal',
            'n_timed',
            'offload_ms',
            'vae_decode_ms',
            'vae_encode_ms',
            'violations',
            'wall_ms',
        ],
        sorted(summary),
    )
    self.assertTrue(summary['formal'])
    self.assertEqual([], summary['violations'])
    self.assertEqual(5, summary['n_timed'])
    # Warm-up clips are in no statistic.
    self.assertEqual(
        timing.stats([200.0 + 2 * i for i in range(5)]), summary['e2e_ms']
    )
    self.assertEqual(
        timing.stats([40.0 + i for i in range(5)]), summary['vae_encode_ms']
    )
    self.assertEqual(
        timing.stats([100.0 + 2 * i for i in range(5)]), summary['dit_ms']
    )
    self.assertEqual(
        timing.stats([60.0 - i for i in range(5)]), summary['vae_decode_ms']
    )
    self.assertEqual(204.0, summary['e2e_ms']['median'])

  def test_formal_thresholds(self):
    self.assertEqual(2, timing.FORMAL_MIN_WARMUP)
    self.assertEqual(5, timing.FORMAL_MIN_TIMED)
    self.assertEqual(1, timing.FORMAL_STEPS)
    self.assertEqual(1, timing.FORMAL_BATCH)

  def test_each_violation(self):
    clips = self._formal_clips()
    self.assertEqual(
        ['NUM_WARMUP_LT_2'],
        timing.summarize(clips[1:], 1, 1, 1)['violations'],
    )
    self.assertEqual(
        ['NUM_TIMED_LT_5'], timing.summarize(clips[:-1], 1, 1, 2)['violations']
    )
    self.assertEqual(
        ['STEPS_NOT_1'], timing.summarize(clips, 2, 1, 2)['violations']
    )
    self.assertEqual(
        ['BATCH_NOT_1'], timing.summarize(clips, 1, 2, 2)['violations']
    )
    for violations in (
        timing.summarize(clips[1:], 1, 1, 1),
        timing.summarize(clips, 2, 1, 2),
    ):
      self.assertFalse(violations['formal'])

  def test_violations_in_a_fixed_order_then_the_callers(self):
    summary = timing.summarize(
        [_clip('timed', 1.0, 2.0, 3.0)],
        4,
        2,
        0,
        extra_violations=['VRAM_UNAVAILABLE', 'COLOR_FIX_ON'],
    )
    self.assertEqual(
        [
            'NUM_WARMUP_LT_2',
            'NUM_TIMED_LT_5',
            'STEPS_NOT_1',
            'BATCH_NOT_1',
            'VRAM_UNAVAILABLE',
            'COLOR_FIX_ON',
        ],
        summary['violations'],
    )
    self.assertFalse(summary['formal'])
    self.assertEqual(1, summary['n_timed'])
    self.assertEqual(6.0, summary['e2e_ms']['median'])

  def test_caller_violation_alone_makes_the_run_informal(self):
    summary = timing.summarize(
        self._formal_clips(), 1, 1, 2, extra_violations=['DEGENERATE_OUTPUT']
    )
    self.assertEqual(['DEGENERATE_OUTPUT'], summary['violations'])
    self.assertFalse(summary['formal'])

  def test_violation_names(self):
    self.assertEqual('NUM_WARMUP_LT_2', timing.VIOLATION_NUM_WARMUP)
    self.assertEqual('NUM_TIMED_LT_5', timing.VIOLATION_NUM_TIMED)
    self.assertEqual('STEPS_NOT_1', timing.VIOLATION_STEPS)
    self.assertEqual('BATCH_NOT_1', timing.VIOLATION_BATCH)
    self.assertEqual('VRAM_RATE_LT_5HZ', timing.VIOLATION_VRAM_RATE)
    self.assertEqual('VRAM_UNAVAILABLE', timing.VIOLATION_VRAM_UNAVAILABLE)
    self.assertEqual('DEGENERATE_OUTPUT', timing.VIOLATION_DEGENERATE_OUTPUT)
    self.assertEqual('COLOR_FIX_ON', timing.VIOLATION_COLOR_FIX)
    self.assertFalse(hasattr(timing, 'VIOLATION_OFFLOAD'))
    self.assertFalse(hasattr(timing, 'VIOLATION_DIT_WEIGHTS'))

  def test_summarize_offload_and_wall_statistics(self):
    clips = [_clip('warmup', 100.0, 200.0, 50.0, offload_ms=500.0)] * 2 + [
        _clip('timed', 10.0, 20.0, 30.0, offload_ms=40.0),
        _clip('timed', 12.0, 22.0, 32.0, offload_ms=44.0),
        _clip('timed', 14.0, 24.0, 34.0, offload_ms=48.0),
        _clip('timed', 16.0, 26.0, 36.0, offload_ms=52.0),
        _clip('timed', 18.0, 28.0, 38.0, offload_ms=56.0),
    ]
    summary = timing.summarize(clips, 1, 1, 2)
    self.assertEqual(72.0, summary['e2e_ms']['median'])
    self.assertEqual(48.0, summary['offload_ms']['median'])
    self.assertEqual(120.0, summary['wall_ms']['median'])
    no_offload = timing.summarize(self._formal_clips(), 1, 1, 2)
    self.assertIsNone(no_offload['offload_ms'])
    self.assertEqual(no_offload['e2e_ms'], no_offload['wall_ms'])

  def test_run_without_timed_clips_has_no_statistics(self):
    summary = timing.summarize([_clip('warmup', 1.0, 2.0, 3.0)] * 2, 1, 1, 2)
    self.assertEqual(0, summary['n_timed'])
    self.assertEqual(['NUM_TIMED_LT_5'], summary['violations'])
    for key in (
        'e2e_ms',
        'vae_encode_ms',
        'dit_ms',
        'vae_decode_ms',
        'offload_ms',
        'wall_ms',
    ):
      self.assertIsNone(summary[key])


if __name__ == '__main__':
  unittest.main()
