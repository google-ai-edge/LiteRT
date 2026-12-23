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

from litert.vendors.nvidia.benchmark.text2image import t2i_timing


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


def _image(
    kind: str, text_ms: float, step_ms: list[float], vae_ms: float
) -> dict[str, Any]:
  return {
      'kind': kind,
      'text_encode_ms': text_ms,
      'denoise_step_ms': step_ms,
      'vae_decode_ms': vae_ms,
      'total_ms': text_ms + sum(step_ms) + vae_ms,
  }


class PhaseRecorderTest(unittest.TestCase):

  def test_phases_are_differences_of_the_borders(self):
    # begin, denoise_begin, 4 step ends, end, in seconds.
    scripted = _ScriptedClock([10.0, 10.25, 10.75, 11.0, 11.5, 13.5, 13.625])
    recorder = t2i_timing.PhaseRecorder(
        4, clock=scripted.clock, sync=scripted.sync
    )
    recorder.begin()
    recorder.denoise_begin()
    for _ in range(4):
      recorder.denoise_begin()  # Later transformer calls of the same image.
      recorder.step_end()
    timing = recorder.end()

    self.assertEqual(250.0, timing.text_encode_ms)
    self.assertEqual((500.0, 250.0, 500.0, 2000.0), timing.denoise_step_ms)
    self.assertEqual(125.0, timing.vae_decode_ms)
    self.assertEqual(250.0 + 3250.0 + 125.0, timing.total_ms)
    # One sync per border, 4 steps + 3, each immediately before its clock read.
    self.assertEqual(['sync', 'clock'] * 7, scripted.events)

  def test_repeated_denoise_begin_changes_nothing(self):
    scripted = _ScriptedClock([0.0, 1.0, 3.0, 6.0])
    recorder = t2i_timing.PhaseRecorder(
        1, clock=scripted.clock, sync=scripted.sync
    )
    recorder.begin()
    recorder.denoise_begin()
    events_after_first = list(scripted.events)
    recorder.denoise_begin()
    recorder.denoise_begin()
    self.assertEqual(events_after_first, scripted.events)
    recorder.step_end()
    timing = recorder.end()
    self.assertEqual(1000.0, timing.text_encode_ms)
    self.assertEqual((2000.0,), timing.denoise_step_ms)
    self.assertEqual(3000.0, timing.vae_decode_ms)

  def _recorder(self, steps: int = 2) -> t2i_timing.PhaseRecorder:
    ticks = iter(range(100))
    return t2i_timing.PhaseRecorder(steps, clock=lambda: float(next(ticks)))

  def test_error_without_denoise_begin(self):
    recorder = self._recorder()
    recorder.begin()
    with self.assertRaisesRegex(t2i_timing.ProtocolError, 'denoise_begin'):
      recorder.step_end()
    with self.assertRaisesRegex(t2i_timing.ProtocolError, 'denoise_begin'):
      recorder.end()

  def test_error_one_step_too_few(self):
    recorder = self._recorder()
    recorder.begin()
    recorder.denoise_begin()
    recorder.step_end()
    with self.assertRaisesRegex(
        t2i_timing.ProtocolError, '1 step ends were reported, expected 2'
    ):
      recorder.end()

  def test_error_one_step_too_many(self):
    recorder = self._recorder()
    recorder.begin()
    recorder.denoise_begin()
    recorder.step_end()
    recorder.step_end()
    with self.assertRaisesRegex(
        t2i_timing.ProtocolError, 'more than the expected 2 step ends'
    ):
      recorder.step_end()

  def test_error_end_before_begin(self):
    recorder = self._recorder()
    with self.assertRaisesRegex(t2i_timing.ProtocolError, 'before begin'):
      recorder.end()
    with self.assertRaisesRegex(t2i_timing.ProtocolError, 'outside begin'):
      recorder.denoise_begin()

  def test_error_use_after_end(self):
    recorder = self._recorder(steps=1)
    recorder.begin()
    recorder.denoise_begin()
    recorder.step_end()
    recorder.end()
    for call in (
        recorder.begin,
        recorder.denoise_begin,
        recorder.step_end,
        recorder.end,
    ):
      with self.subTest(call=call.__name__):
        with self.assertRaises(t2i_timing.ProtocolError):
          call()

  def test_image_timing_total_is_the_sum(self):
    timing = t2i_timing.ImageTiming(
        text_encode_ms=1.5, denoise_step_ms=(2.0, 3.0), vae_decode_ms=4.25
    )
    self.assertEqual(10.75, timing.total_ms)


class StatsTest(unittest.TestCase):

  def test_odd_count(self):
    result = t2i_timing.stats([5.0, 1.0, 3.0])
    self.assertEqual(3.0, result['median'])
    self.assertEqual(3.0, result['mean'])
    self.assertEqual(1.0, result['min'])
    self.assertEqual(5.0, result['max'])
    self.assertEqual(2.0, result['stdev'])  # sqrt((4 + 0 + 4) / 2)
    self.assertEqual(3, result['n'])

  def test_even_count_takes_the_middle_mean(self):
    result = t2i_timing.stats([4.0, 1.0, 2.0, 10.0])
    self.assertEqual(3.0, result['median'])
    self.assertEqual(4.25, result['mean'])
    self.assertEqual(4, result['n'])

  def test_single_value_has_zero_stdev(self):
    result = t2i_timing.stats([7.5])
    self.assertEqual(
        {
            'median': 7.5,
            'mean': 7.5,
            'min': 7.5,
            'max': 7.5,
            'stdev': 0.0,
            'n': 1,
        },
        result,
    )

  def test_no_values_is_an_error(self):
    with self.assertRaisesRegex(ValueError, 'at least one value'):
      t2i_timing.stats([])


class SummarizeTest(unittest.TestCase):

  def _formal_images(self) -> list[dict[str, Any]]:
    images = [
        _image('warmup', 9000.0, [800.0] * 4, 700.0),
        _image('warmup', 90.0, [80.0] * 4, 70.0),
    ]
    for index in range(10):
      images.append(
          _image(
              'timed',
              10.0 + index,
              [20.0 + index, 20.0, 20.0, 20.0 + 3 * index],
              5.0 + 2 * index,
          )
      )
    return images

  def test_formal_run(self):
    images = self._formal_images()
    summary = t2i_timing.summarize(images, steps=4, batch=1, num_warmup=2)
    self.assertTrue(summary['formal'])
    self.assertEqual([], summary['violations'])
    self.assertEqual(10, summary['n_timed'])

    timed = images[2:]
    totals = [image['total_ms'] for image in timed]
    self.assertEqual(statistics.median(totals), summary['e2e_ms']['median'])
    self.assertEqual(min(totals), summary['e2e_ms']['min'])
    self.assertEqual(max(totals), summary['e2e_ms']['max'])
    self.assertEqual(10, summary['e2e_ms']['n'])
    # Warm-up images are far slower; they must not show up anywhere.
    self.assertLess(summary['e2e_ms']['max'], 200.0)
    self.assertEqual(14.5, summary['text_encode_ms']['median'])
    self.assertEqual(14.0, summary['vae_decode_ms']['median'])

  def test_denoise_statistic_is_over_per_image_mean_step_times(self):
    images = [
        _image('timed', 0.0, [10.0, 30.0], 0.0),  # mean 20
        _image('timed', 0.0, [100.0, 300.0], 0.0),  # mean 200
        _image('timed', 0.0, [40.0, 40.0], 0.0),  # mean 40
    ]
    summary = t2i_timing.summarize(images, steps=2, batch=1, num_warmup=0)
    self.assertEqual(40.0, summary['denoise_step_ms']['median'])
    self.assertEqual(20.0, summary['denoise_step_ms']['min'])
    self.assertEqual(200.0, summary['denoise_step_ms']['max'])
    # The median over all six steps would be 40 as well, the mean would not:
    self.assertAlmostEqual(260.0 / 3, summary['denoise_step_ms']['mean'])

  def test_each_violation_appears_alone(self):
    images = self._formal_images()
    cases = (
        ('NUM_WARMUP_LT_2', dict(images=images[1:], num_warmup=1)),
        ('NUM_TIMED_LT_10', dict(images=images[:-1])),
        ('STEPS_NOT_4', dict(steps=5)),
        ('BATCH_NOT_1', dict(batch=2)),
    )
    for violation, overrides in cases:
      with self.subTest(violation=violation):
        arguments: dict[str, Any] = dict(
            images=images, steps=4, batch=1, num_warmup=2
        )
        arguments.update(overrides)
        summary = t2i_timing.summarize(**arguments)
        self.assertEqual([violation], summary['violations'])
        self.assertFalse(summary['formal'])

  def test_extra_violations_are_appended(self):
    summary = t2i_timing.summarize(
        self._formal_images(),
        steps=4,
        batch=1,
        num_warmup=2,
        extra_violations=['VRAM_RATE_LT_5HZ'],
    )
    self.assertEqual(['VRAM_RATE_LT_5HZ'], summary['violations'])
    self.assertFalse(summary['formal'])

  def test_single_image_run_is_informal(self):
    summary = t2i_timing.summarize(
        [_image('timed', 1.0, [2.0] * 4, 3.0)], steps=4, batch=1, num_warmup=0
    )
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_10'], summary['violations']
    )
    self.assertEqual(12.0, summary['e2e_ms']['median'])
    self.assertEqual(0.0, summary['e2e_ms']['stdev'])

  def test_no_timed_images_gives_null_statistics(self):
    summary = t2i_timing.summarize(
        [_image('warmup', 1.0, [2.0] * 4, 3.0)], steps=4, batch=1, num_warmup=2
    )
    self.assertEqual(0, summary['n_timed'])
    self.assertIsNone(summary['e2e_ms'])
    self.assertIsNone(summary['denoise_step_ms'])
    self.assertIsNone(summary['text_encode_ms'])
    self.assertIsNone(summary['vae_decode_ms'])
    self.assertEqual(['NUM_TIMED_LT_10'], summary['violations'])

  def test_formal_steps_by_model(self):
    # X1
    self.assertEqual(16, t2i_timing.formal_steps('flux3-image-klein'))
    self.assertEqual(4, t2i_timing.formal_steps('flux2-klein-4b'))
    self.assertEqual(4, t2i_timing.formal_steps('some-other-model'))
    self.assertEqual(4, t2i_timing.formal_steps(None))
    self.assertEqual(t2i_timing.VIOLATION_STEPS, t2i_timing.steps_violation(4))
    self.assertEqual('STEPS_NOT_16', t2i_timing.steps_violation(16))

  def test_summarize_respects_formal_steps(self):
    # X2
    images_16 = [
        _image('warmup', 100.0, [20.0] * 16, 50.0) for _ in range(2)
    ] + [_image('timed', 10.0, [5.0] * 16, 5.0) for _ in range(10)]
    formal = t2i_timing.summarize(
        images_16, steps=16, batch=1, num_warmup=2, expected_steps=16
    )
    self.assertTrue(formal['formal'])
    self.assertEqual([], formal['violations'])

    wrong = t2i_timing.summarize(
        self._formal_images(), steps=4, batch=1, num_warmup=2, expected_steps=16
    )
    self.assertFalse(wrong['formal'])
    self.assertEqual(['STEPS_NOT_16'], wrong['violations'])

    default = t2i_timing.summarize(images_16, steps=16, batch=1, num_warmup=2)
    self.assertFalse(default['formal'])
    self.assertEqual(['STEPS_NOT_4'], default['violations'])

  def test_bonsai_flux2_formal_steps_and_guidance_scale(self):
    self.assertEqual(4, t2i_timing.formal_steps('bonsai-flux2'))
    self.assertNotIn('bonsai-flux2', t2i_timing.MODELS_WITHOUT_GUIDANCE_SCALE)


if __name__ == '__main__':
  unittest.main()
