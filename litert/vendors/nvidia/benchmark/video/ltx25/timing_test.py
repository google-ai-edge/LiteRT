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

from litert.vendors.nvidia.benchmark.video.ltx25 import timing


class _ScriptedClock:
  """Returns scripted times and logs every sync and clock read."""

  def __init__(self, times_s: list[float]):
    self._times_s = list(times_s)
    self.events: list[str] = []

  def clock(self) -> float:
    self.events.append('clock')
    return self._times_s.pop(0)

  def sync(self) -> None:
    self.events.append('sync')


def _clip(
    kind: str,
    text_ms: float,
    step_ms: list[float],
    video_ms: float,
    audio_ms: float,
    load_ms: float | None = 100.0,
    unload_ms: float | None = 50.0,
    upscale_ms: float | None = None,
) -> dict[str, Any]:
  denoise_ms = sum(step_ms)
  exec_ms = text_ms + denoise_ms + (upscale_ms or 0.0) + video_ms + audio_ms
  total_ms = exec_ms + (load_ms or 0.0) + (unload_ms or 0.0)
  return {
      'kind': kind,
      'text_encode_ms': text_ms,
      'denoise_step_ms': step_ms,
      'denoise_ms': denoise_ms,
      'upscale_ms': upscale_ms,
      'video_vae_decode_ms': video_ms,
      'audio_vae_decode_ms': audio_ms,
      'exec_ms': exec_ms,
      'load_ms': load_ms,
      'unload_ms': unload_ms,
      'total_ms': total_ms,
  }


class StageRecorderTest(unittest.TestCase):

  def _recorder(self, steps: int = 2) -> timing.StageRecorder:
    ticks = iter(float(i) for i in range(200))
    return timing.StageRecorder(steps=steps, clock=lambda: next(ticks))

  def test_one_stage_recording_and_sync_order(self):
    times = [
        0.0,
        0.1,
        0.3,
        0.5,
        0.6,
        0.8,
        0.9,
        1.0,
        1.5,
        1.6,
        1.7,
        2.0,
        2.5,
        2.6,
        2.8,
        2.9,
        3.0,
        3.4,
        3.5,
        3.6,
        3.7,
        3.9,
        4.0,
        4.2,
    ]
    scripted = _ScriptedClock(times)
    peaks = [1000.0, 15000.0, 4000.0, 500.0]
    resets: list[int] = []
    rec = timing.StageRecorder(
        steps=2,
        clock=scripted.clock,
        sync=scripted.sync,
        reset_peak_fn=lambda: resets.append(1),
        read_peak_mib_fn=lambda: peaks.pop(0),
    )
    rec.begin()
    rec.block_begin(timing.BLOCK_PROMPT_ENCODER)
    rec.lifetime_enter()
    rec.lifetime_exit_begin()
    rec.lifetime_enter()
    rec.lifetime_exit_begin()
    rec.block_end(timing.BLOCK_PROMPT_ENCODER)

    rec.block_begin(timing.BLOCK_STAGE)
    rec.lifetime_enter()
    rec.denoise_loop_begin()
    rec.denoise_step_begin()
    rec.denoise_step_begin()
    rec.denoise_loop_end()
    rec.lifetime_exit_begin()
    rec.block_end(timing.BLOCK_STAGE)

    rec.block_begin(timing.BLOCK_VIDEO_DECODER)
    rec.lifetime_enter()
    rec.lifetime_exit_begin()
    rec.block_end(timing.BLOCK_VIDEO_DECODER)

    rec.block_begin(timing.BLOCK_AUDIO_DECODER)
    rec.lifetime_enter()
    rec.lifetime_exit_begin()
    rec.block_end(timing.BLOCK_AUDIO_DECODER)

    res = rec.end()
    self.assertEqual(['sync', 'clock'] * len(times), scripted.events)
    self.assertEqual(4, len(resets))
    self.assertAlmostEqual(500.0, res.text_encode_ms)
    self.assertEqual(2, len(res.denoise_step_ms))
    self.assertAlmostEqual(300.0, res.denoise_step_ms[0])
    self.assertAlmostEqual(500.0, res.denoise_step_ms[1])
    self.assertAlmostEqual(900.0, res.denoise_ms)
    self.assertIsNone(res.upscale_ms)
    self.assertAlmostEqual(400.0, res.video_vae_decode_ms)
    self.assertAlmostEqual(200.0, res.audio_vae_decode_ms)
    self.assertAlmostEqual(2000.0, res.exec_ms)
    self.assertAlmostEqual(900.0, res.load_ms)
    self.assertAlmostEqual(500.0, res.unload_ms)
    self.assertAlmostEqual(800.0, res.other_ms)
    self.assertAlmostEqual(4200.0, res.total_ms)
    self.assertAlmostEqual(
        res.total_ms, res.exec_ms + res.load_ms + res.unload_ms + res.other_ms
    )
    self.assertEqual(
        {
            'prompt_encoder': 1000.0,
            'stage': 15000.0,
            'video_decoder': 4000.0,
            'audio_decoder': 500.0,
        },
        res.torch_stage_peaks_mib,
    )

  def test_two_stage_accumulates_stage_passes_and_upsampler(self):
    ticks = iter(i * 0.1 for i in range(100))
    rec = timing.StageRecorder(steps=3, clock=lambda: next(ticks))
    rec.begin()
    rec.block_begin(timing.BLOCK_PROMPT_ENCODER)
    rec.block_end(timing.BLOCK_PROMPT_ENCODER)
    rec.block_begin(timing.BLOCK_STAGE)
    rec.denoise_loop_begin()
    rec.denoise_step_begin()
    rec.denoise_step_begin()
    rec.denoise_loop_end()
    rec.block_end(timing.BLOCK_STAGE)
    rec.block_begin(timing.BLOCK_UPSAMPLER)
    rec.block_end(timing.BLOCK_UPSAMPLER)
    rec.block_begin(timing.BLOCK_STAGE)
    rec.denoise_loop_begin()
    rec.denoise_step_begin()
    rec.denoise_loop_end()
    rec.block_end(timing.BLOCK_STAGE)
    rec.block_begin(timing.BLOCK_VIDEO_DECODER)
    rec.block_end(timing.BLOCK_VIDEO_DECODER)
    rec.block_begin(timing.BLOCK_AUDIO_DECODER)
    rec.block_end(timing.BLOCK_AUDIO_DECODER)
    res = rec.end()
    self.assertEqual(3, len(res.denoise_step_ms))
    self.assertIsNotNone(res.upscale_ms)
    self.assertAlmostEqual(
        res.total_ms, res.exec_ms + res.load_ms + res.unload_ms + res.other_ms
    )

  def test_error_bad_steps_and_before_begin(self):
    with self.assertRaises(ValueError):
      timing.StageRecorder(steps=0)
    rec = self._recorder()
    with self.assertRaisesRegex(timing.ProtocolError, 'before begin'):
      rec.end()
    with self.assertRaisesRegex(timing.ProtocolError, 'outside begin'):
      rec.block_begin(timing.BLOCK_PROMPT_ENCODER)
    with self.assertRaisesRegex(timing.ProtocolError, 'outside begin'):
      rec.denoise_loop_begin()

  def test_error_overlapping_and_mismatched_blocks(self):
    rec = self._recorder()
    rec.begin()
    with self.assertRaisesRegex(timing.ProtocolError, 'called twice'):
      rec.begin()
    rec.block_begin(timing.BLOCK_PROMPT_ENCODER)
    with self.assertRaisesRegex(timing.ProtocolError, 'while block'):
      rec.block_begin(timing.BLOCK_STAGE)
    with self.assertRaisesRegex(timing.ProtocolError, 'does not match'):
      rec.block_end(timing.BLOCK_STAGE)
    with self.assertRaisesRegex(timing.ProtocolError, 'still active'):
      rec.end()

  def test_error_without_denoise_loop(self):
    rec = self._recorder()
    rec.begin()
    with self.assertRaisesRegex(timing.ProtocolError, 'before denoise_loop'):
      rec.denoise_step_begin()
    with self.assertRaisesRegex(timing.ProtocolError, 'before denoise_loop'):
      rec.denoise_loop_end()

  def test_error_one_step_too_few(self):
    rec = self._recorder(steps=2)
    rec.begin()
    for blk in (
        timing.BLOCK_PROMPT_ENCODER,
        timing.BLOCK_STAGE,
        timing.BLOCK_VIDEO_DECODER,
        timing.BLOCK_AUDIO_DECODER,
    ):
      rec.block_begin(blk)
      if blk == timing.BLOCK_STAGE:
        rec.denoise_loop_begin()
        rec.denoise_step_begin()
        rec.denoise_loop_end()
      rec.block_end(blk)
    with self.assertRaisesRegex(timing.ProtocolError, '1 denoise steps'):
      rec.end()

  def test_error_one_step_too_many(self):
    rec = self._recorder(steps=2)
    rec.begin()
    rec.denoise_loop_begin()
    rec.denoise_step_begin()
    rec.denoise_step_begin()
    with self.assertRaisesRegex(timing.ProtocolError, 'more than the expected'):
      rec.denoise_step_begin()

  def test_error_missing_required_block_and_use_after_end(self):
    rec = self._recorder(steps=1)
    rec.begin()
    rec.block_begin(timing.BLOCK_STAGE)
    rec.denoise_loop_begin()
    rec.denoise_step_begin()
    rec.denoise_loop_end()
    rec.block_end(timing.BLOCK_STAGE)
    with self.assertRaisesRegex(timing.ProtocolError, 'required block'):
      rec.end()

    done = self._recorder(steps=1)
    done.begin()
    for blk in (
        timing.BLOCK_PROMPT_ENCODER,
        timing.BLOCK_STAGE,
        timing.BLOCK_VIDEO_DECODER,
        timing.BLOCK_AUDIO_DECODER,
    ):
      done.block_begin(blk)
      if blk == timing.BLOCK_STAGE:
        done.denoise_loop_begin()
        done.denoise_step_begin()
        done.denoise_loop_end()
      done.block_end(blk)
    done.end()
    for fn in (
        done.begin,
        lambda: done.block_begin(timing.BLOCK_STAGE),
        done.denoise_loop_begin,
        done.end,
    ):
      with self.assertRaises(timing.ProtocolError):
        fn()


class StatsTest(unittest.TestCase):

  def test_odd_count(self):
    res = timing.stats([5.0, 1.0, 3.0])
    self.assertEqual(3.0, res['median'])
    self.assertEqual(3.0, res['mean'])
    self.assertEqual(1.0, res['min'])
    self.assertEqual(5.0, res['max'])
    self.assertEqual(2.0, res['stdev'])
    self.assertEqual(3, res['n'])

  def test_even_count_takes_the_middle_mean(self):
    res = timing.stats([4.0, 1.0, 2.0, 10.0])
    self.assertEqual(3.0, res['median'])
    self.assertEqual(4.25, res['mean'])
    self.assertEqual(1.0, res['min'])
    self.assertEqual(10.0, res['max'])
    self.assertEqual(4, res['n'])

  def test_single_value_has_zero_stdev(self):
    res = timing.stats([7.5])
    self.assertEqual(
        {
            'median': 7.5,
            'mean': 7.5,
            'min': 7.5,
            'max': 7.5,
            'stdev': 0.0,
            'n': 1,
        },
        res,
    )

  def test_no_values_is_an_error(self):
    with self.assertRaisesRegex(ValueError, 'at least one value'):
      timing.stats([])


class SummarizeTest(unittest.TestCase):

  def _formal_clips(self) -> list[dict[str, Any]]:
    clips = [
        _clip('warmup', 5000.0, [900.0] * 8, 2000.0, 500.0),
        _clip('warmup', 500.0, [100.0] * 8, 200.0, 50.0),
    ]
    for i in range(5):
      clips.append(
          _clip(
              'timed',
              100.0 + i,
              [50.0 + i, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0 + 7 * i],
              80.0 + 2 * i,
              20.0 + i,
          )
      )
    return clips

  def test_formal_run(self):
    clips = self._formal_clips()
    summary = timing.summarize(clips, steps=8, batch=1, num_warmup=2)
    self.assertTrue(summary['formal'])
    self.assertEqual([], summary['violations'])
    self.assertEqual(5, summary['n_timed'])

    timed = clips[2:]
    totals = [c['total_ms'] for c in timed]
    self.assertEqual(statistics.median(totals), summary['e2e_ms']['median'])
    self.assertEqual(min(totals), summary['e2e_ms']['min'])
    self.assertEqual(max(totals), summary['e2e_ms']['max'])
    self.assertEqual(5, summary['e2e_ms']['n'])
    # Warm-up clips are much slower and must not leak into timed stats.
    self.assertLess(summary['e2e_ms']['max'], 1000.0)
    self.assertEqual(102.0, summary['text_encode_ms']['median'])
    self.assertEqual(84.0, summary['video_vae_decode_ms']['median'])
    self.assertEqual(22.0, summary['audio_vae_decode_ms']['median'])
    self.assertEqual(100.0, summary['load_ms']['median'])
    self.assertEqual(50.0, summary['unload_ms']['median'])

  def test_denoise_statistic_is_over_per_clip_mean_step_times(self):
    clips = [
        _clip('timed', 0.0, [10.0, 30.0], 0.0, 0.0),  # mean 20
        _clip('timed', 0.0, [100.0, 300.0], 0.0, 0.0),  # mean 200
        _clip('timed', 0.0, [40.0, 40.0], 0.0, 0.0),  # mean 40
    ]
    summary = timing.summarize(clips, steps=2, batch=1, num_warmup=0)
    self.assertEqual(40.0, summary['denoise_step_ms']['median'])
    self.assertEqual(20.0, summary['denoise_step_ms']['min'])
    self.assertEqual(200.0, summary['denoise_step_ms']['max'])
    self.assertAlmostEqual(260.0 / 3, summary['denoise_step_ms']['mean'])

  def test_each_violation_appears_alone(self):
    clips = self._formal_clips()
    two_stage_clips = [
        _clip('warmup', 10.0, [1.0] * 11, 10.0, 5.0) for _ in range(2)
    ] + [_clip('timed', 10.0, [1.0] * 11, 10.0, 5.0) for _ in range(5)]
    cases = (
        ('NUM_WARMUP_LT_2', dict(clips=clips[1:], num_warmup=1)),
        ('NUM_TIMED_LT_5', dict(clips=clips[:-1])),
        ('STEPS_NOT_8', dict(steps=4)),
        ('BATCH_NOT_1', dict(batch=2)),
        (
            'PIPELINE_NOT_ONE_STAGE',
            dict(pipeline='two_stage', steps=11, clips=two_stage_clips),
        ),
    )
    for violation, overrides in cases:
      with self.subTest(violation=violation):
        kwargs: dict[str, Any] = dict(
            clips=clips,
            steps=8,
            batch=1,
            num_warmup=2,
            pipeline='one_stage',
        )
        kwargs.update(overrides)
        summary = timing.summarize(**kwargs)
        self.assertEqual([violation], summary['violations'])
        self.assertFalse(summary['formal'])

  def test_extra_violations_are_appended(self):
    for violation in (
        timing.VIOLATION_VRAM_RATE,
        timing.VIOLATION_VRAM_UNAVAILABLE,
        timing.VIOLATION_DEGENERATE_OUTPUT,
        'CFG_SCALE_NOT_1',
        'NOISE_NOT_CANONICAL',
    ):
      with self.subTest(violation=violation):
        summary = timing.summarize(
            self._formal_clips(),
            steps=8,
            batch=1,
            num_warmup=2,
            extra_violations=[violation],
        )
        self.assertEqual([violation], summary['violations'])
        self.assertFalse(summary['formal'])

  def test_single_clip_run_is_informal(self):
    summary = timing.summarize(
        [_clip('timed', 10.0, [5.0] * 8, 8.0, 2.0, load_ms=0.0, unload_ms=0.0)],
        steps=8,
        batch=1,
        num_warmup=0,
    )
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_5'], summary['violations']
    )
    self.assertEqual(60.0, summary['e2e_ms']['median'])
    self.assertEqual(0.0, summary['e2e_ms']['stdev'])

  def test_no_timed_clips_gives_null_statistics(self):
    summary = timing.summarize(
        [_clip('warmup', 10.0, [5.0] * 8, 8.0, 2.0)],
        steps=8,
        batch=1,
        num_warmup=2,
    )
    self.assertEqual(0, summary['n_timed'])
    for key in (
        'e2e_ms',
        'exec_ms',
        'load_ms',
        'unload_ms',
        'text_encode_ms',
        'denoise_step_ms',
        'denoise_ms',
        'video_vae_decode_ms',
        'audio_vae_decode_ms',
    ):
      self.assertIsNone(summary[key])
    self.assertEqual(['NUM_TIMED_LT_5'], summary['violations'])

  def test_nullable_load_and_unload_statistics(self):
    clips = [
        _clip('timed', 10.0, [5.0] * 8, 8.0, 2.0, load_ms=None, unload_ms=None)
    ]
    summary = timing.summarize(clips, steps=8, batch=1, num_warmup=0)
    self.assertIsNone(summary['load_ms'])
    self.assertIsNone(summary['unload_ms'])
    self.assertEqual(60.0, summary['exec_ms']['median'])

  def test_formal_steps_by_pipeline(self):
    self.assertEqual(8, timing.formal_steps('one_stage'))
    self.assertEqual(11, timing.formal_steps('two_stage'))
    self.assertEqual('STEPS_NOT_8', timing.steps_violation(8))
    self.assertEqual('STEPS_NOT_11', timing.steps_violation(11))


if __name__ == '__main__':
  unittest.main()
