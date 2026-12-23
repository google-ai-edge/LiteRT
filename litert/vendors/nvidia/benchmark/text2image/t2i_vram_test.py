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

from collections.abc import Sequence
import csv
import dataclasses
import os
import statistics
import tempfile
import time
import unittest
from unittest import mock

from litert.vendors.nvidia.benchmark.text2image import t2i_testing
from litert.vendors.nvidia.benchmark.text2image import t2i_vram

_DEVICE_MEASUREMENTS = (
    'idle_mib',
    'peak_mib',
    'peak_minus_idle_mib',
    'peak_init_minus_idle_mib',
    'peak_generate_minus_idle_mib',
    'idle_utilization_pct_max',
    'achieved_hz',
    'max_gap_ms',
    'max_recv_gap_ms',
    'clock',
)
_PROCESS_MEASUREMENTS = ('process_peak_mib', 'others_min_mib', 'others_max_mib')


def _fake_command() -> list[str]:
  return t2i_testing.program_argv('fake_nvidia_smi')


def _samples(
    start_s: float,
    period_s: float,
    values: list[int],
    utilization: Sequence[int | None] | None = None,
) -> list[t2i_vram.Sample]:
  return [
      t2i_vram.Sample(
          start_s + index * period_s,
          f'ts{index}',
          value,
          utilization[index] if utilization else 0,
      )
      for index, value in enumerate(values)
  ]


def _smi_timestamp(epoch_s: float) -> str:
  """The text nvidia-smi prints for a time: local time with milliseconds."""
  milliseconds = round(epoch_s * 1000)
  whole = time.strftime(
      '%Y/%m/%d %H:%M:%S', time.localtime(milliseconds // 1000)
  )
  return f'{whole}.{milliseconds % 1000:03d}'


def _process_samples(
    ticks: list[dict[int, int]],
) -> list[t2i_vram.ProcessSample]:
  """One tick per dict of pid -> MiB; rows of a tick share a timestamp."""
  samples = []
  for index, tick in enumerate(ticks):
    for pid, memory in tick.items():
      samples.append(
          t2i_vram.ProcessSample(50.0 + index * 0.1, f'ts{index}', pid, memory)
      )
  return samples


def _process_exists(pid: int) -> bool:
  try:
    os.kill(pid, 0)
  except ProcessLookupError:
    return False
  return True


class ParseLineTest(unittest.TestCase):

  def test_sample_line(self):
    self.assertEqual(
        ('2026/01/02 03:04:05.678', 1234, 17),
        t2i_vram.parse_sample_line('2026/01/02 03:04:05.678, 1234, 17\n'),
    )

  def test_sample_line_with_extra_spaces(self):
    self.assertEqual(
        ('2026/01/02 03:04:05.678', 7, 0),
        t2i_vram.parse_sample_line('  2026/01/02 03:04:05.678 ,    7 ,  0 \n'),
    )

  def test_sample_line_without_utilization(self):
    self.assertEqual(
        ('2026/01/02 03:04:05.678', 512, None),
        t2i_vram.parse_sample_line('2026/01/02 03:04:05.678, 512, [N/A]'),
    )

  def test_sample_line_garbage(self):
    for line in (
        '',
        '\n',
        'Unable to determine the device handle: Unknown Error',
        '2026/01/02 03:04:05.678',
        '2026/01/02 03:04:05.678, 12',
        '2026/01/02 03:04:05.678, 12, 13, 14',
        '2026/01/02 03:04:05.678, -5, 0',
        ', 12, 0',
    ):
      with self.subTest(line=line):
        self.assertIsNone(t2i_vram.parse_sample_line(line))

  def test_sample_line_with_memory_not_available(self):
    self.assertIsNone(
        t2i_vram.parse_sample_line('2026/01/02 03:04:05.678, [N/A], 3')
    )

  def test_process_line(self):
    self.assertEqual(
        ('2026/01/02 03:04:05.678', 4242, 15190),
        t2i_vram.parse_process_line('2026/01/02 03:04:05.678, 4242, 15190\n'),
    )

  def test_process_line_with_memory_not_available(self):
    self.assertIsNone(
        t2i_vram.parse_process_line('2026/01/02 03:04:05.678, 4242, [N/A]')
    )

  def test_process_line_garbage(self):
    for line in (
        '',
        'No running processes found',
        '2026/01/02 03:04:05.678, 4242',
        '2026/01/02 03:04:05.678, python3, 100',
        '2026/01/02 03:04:05.678, 4242, 100, extra',
        ', 4242, 100',
    ):
      with self.subTest(line=line):
        self.assertIsNone(t2i_vram.parse_process_line(line))


class SummarizeTest(unittest.TestCase):

  def test_idle_median_and_peaks_follow_the_marks(self):
    # 10 Hz. Samples at 0.0 .. 1.1 s.
    idle = [1000, 1004, 1001]  # t = 0.0, 0.1, 0.2
    init = [3000, 9000, 8000]  # t = 0.3, 0.4, 0.5
    generate = [12000, 15000, 14000]  # t = 0.6, 0.7, 0.8
    after = [15500, 2000, 1000]  # t = 0.9, 1.0, 1.1
    utilization = [2, 7, 4] + [99] * 9
    samples = _samples(100.0, 0.1, idle + init + generate + after, utilization)
    marks = {'idle_end': 100.25, 'init_end': 100.55, 'generate_end': 100.85}

    summary = t2i_vram.summarize(
        samples, [], [], marks, interval_ms=100, bad_lines=3
    )

    idle_mib = statistics.median(idle)
    self.assertEqual('nvidia-smi', summary['method'])
    self.assertEqual(100, summary['interval_ms'])
    self.assertEqual(idle_mib, summary['idle_mib'])
    self.assertEqual(15500, summary['peak_mib'])
    self.assertEqual(15500 - idle_mib, summary['peak_minus_idle_mib'])
    self.assertEqual(max(init) - idle_mib, summary['peak_init_minus_idle_mib'])
    self.assertEqual(
        max(generate) - idle_mib, summary['peak_generate_minus_idle_mib']
    )
    # Only the idle samples count: the busy 99 % afterwards is the run itself.
    self.assertEqual(7, summary['idle_utilization_pct_max'])
    self.assertEqual(12, summary['n_samples'])
    self.assertAlmostEqual(11 / 1.1, summary['achieved_hz'], places=6)
    self.assertAlmostEqual(100.0, summary['max_gap_ms'], places=6)
    self.assertTrue(summary['rate_ok'])
    self.assertEqual(3, summary['bad_lines'])

  def test_idle_utilization_ignores_unreported_values(self):
    samples = _samples(0.0, 0.1, [10, 10, 10, 10], [None, 12, None, 80])
    summary = t2i_vram.summarize(samples, [], [], {'idle_end': 0.25}, 100)
    self.assertEqual(12, summary['idle_utilization_pct_max'])
    unreported = _samples(0.0, 0.1, [10, 10, 10], [None, None, None])
    summary = t2i_vram.summarize(unreported, [], [], {'idle_end': 0.25}, 100)
    self.assertIsNone(summary['idle_utilization_pct_max'])
    self.assertEqual(10, summary['idle_mib'])

  def test_max_gap_is_the_longest_interval(self):
    samples = [
        t2i_vram.Sample(5.0, 'a', 10, 0),
        t2i_vram.Sample(5.1, 'b', 10, 0),
        t2i_vram.Sample(5.85, 'c', 10, 0),
        t2i_vram.Sample(5.9, 'd', 10, 0),
    ]
    summary = t2i_vram.summarize(samples, [], [], {}, interval_ms=100)
    self.assertAlmostEqual(750.0, summary['max_gap_ms'], places=6)
    self.assertAlmostEqual(3 / 0.9, summary['achieved_hz'], places=6)

  def test_rate_ok_at_10_hz_and_not_at_2_hz(self):
    marks = {'idle_end': 0.0}
    fast = t2i_vram.summarize(_samples(0.0, 0.1, [5] * 20), [], [], marks, 100)
    slow = t2i_vram.summarize(_samples(0.0, 0.5, [5] * 20), [], [], marks, 500)
    self.assertAlmostEqual(10.0, fast['achieved_hz'], places=6)
    self.assertTrue(fast['rate_ok'])
    self.assertAlmostEqual(2.0, slow['achieved_hz'], places=6)
    self.assertFalse(slow['rate_ok'])
    self.assertEqual('nvidia-smi', slow['method'])

  def test_unavailable_below_two_samples(self):
    for count in (0, 1):
      with self.subTest(count=count):
        summary = t2i_vram.summarize(
            _samples(0.0, 0.1, [1000] * count), [], [], {'idle_end': 5.0}, 100
        )
        self.assertEqual('unavailable', summary['method'])
        self.assertFalse(summary['rate_ok'])
        self.assertEqual(count, summary['n_samples'])
        for key in _DEVICE_MEASUREMENTS:
          self.assertIsNone(summary[key], key)

  def test_missing_marks_leave_their_measurements_null(self):
    samples = _samples(0.0, 0.1, [1000, 1000, 5000, 6000])
    no_marks = t2i_vram.summarize(samples, [], [], {}, 100)
    self.assertEqual(6000, no_marks['peak_mib'])
    self.assertIsNone(no_marks['idle_mib'])
    self.assertIsNone(no_marks['peak_minus_idle_mib'])
    self.assertIsNone(no_marks['idle_utilization_pct_max'])
    idle_only = t2i_vram.summarize(samples, [], [], {'idle_end': 0.15}, 100)
    self.assertEqual(1000, idle_only['idle_mib'])
    self.assertEqual(5000, idle_only['peak_minus_idle_mib'])
    self.assertIsNone(idle_only['peak_init_minus_idle_mib'])
    self.assertIsNone(idle_only['peak_generate_minus_idle_mib'])

  def test_sample_phase_boundaries(self):
    marks = {'idle_end': 1.0, 'init_end': 2.0, 'generate_end': 3.0}
    for received, phase in (
        (0.5, 'idle'),
        (1.0, 'idle'),
        (1.5, 'init'),
        (2.0, 'init'),
        (2.5, 'generate'),
        (3.0, 'generate'),
        (3.5, 'after'),
    ):
      with self.subTest(received=received):
        self.assertEqual(
            phase,
            t2i_vram.sample_phase(t2i_vram.Sample(received, 't', 1, 0), marks),
        )


class ClockTest(unittest.TestCase):
  """Samples are placed by the time nvidia-smi took them."""

  _WALL_S = 1_800_000_000.0  # When the first sample was taken.
  _RECEIVED_S = 500.0  # `time.monotonic()` when it was read.

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def _stalled_samples(self) -> list[t2i_vram.Sample]:
    """40 samples taken every 100 ms; the reader stalls for 3 s after 10.

    Samples 0 to 4 are idle at 1000 MiB, 5 to 20 rise by 100 MiB each to
    3000 MiB, 21 to 39 are at 9000 MiB. Samples 10 to 39 are all read in one
    burst, 3 s after sample 9.

    Returns:
      The 40 synthetic `Sample` records.
    """
    samples = []
    for index in range(40):
      if index < 5:
        memory = 1000
      elif index <= 20:
        memory = 1000 + 100 * index
      else:
        memory = 9000
      if index < 10:
        received = self._RECEIVED_S + index * 0.1
      else:
        received = self._RECEIVED_S + 0.9 + 3.0 + (index - 10) * 0.0001
      samples.append(
          t2i_vram.Sample(
              received, _smi_timestamp(self._WALL_S + index * 0.1), memory, 0
          )
      )
    return samples

  def _marks(self, start_s: float) -> dict[str, float]:
    """Marks made 0.45 s, 2.05 s and 3.95 s after the first sample."""
    return {
        'idle_end': start_s + 0.45,
        'init_end': start_s + 2.05,
        'generate_end': start_s + 3.95,
    }

  def test_smi_epoch_s(self):
    whole = time.mktime(
        time.strptime('2026/12/11 14:09:56', '%Y/%m/%d %H:%M:%S')
    )
    parsed = t2i_vram.smi_epoch_s('2026/12/11 14:09:56.738')
    self.assertIsNotNone(parsed)
    self.assertAlmostEqual(whole + 0.738, parsed, places=6)
    round_trip = t2i_vram.smi_epoch_s(_smi_timestamp(self._WALL_S + 2.1))
    self.assertIsNotNone(round_trip)
    self.assertAlmostEqual(self._WALL_S + 2.1, round_trip, places=6)
    for text in ('', 'ts0', '[N/A]', '2026-12-11 14:09:56.738', '14:09:56.738'):
      with self.subTest(text=text):
        self.assertIsNone(t2i_vram.smi_epoch_s(text))

  def test_stalled_reader_does_not_move_samples_between_phases(self):
    samples = self._stalled_samples()

    summary = t2i_vram.summarize(
        samples,
        [],
        [],
        self._marks(self._RECEIVED_S),
        interval_ms=100,
        wall_marks=self._marks(self._WALL_S),
    )

    self.assertEqual('nvidia-smi', summary['clock'])
    self.assertAlmostEqual(100.0, summary['max_gap_ms'], delta=1.5)
    self.assertAlmostEqual(3000.0, summary['max_recv_gap_ms'], delta=1.0)
    self.assertAlmostEqual(10.0, summary['achieved_hz'], delta=0.05)
    self.assertTrue(summary['rate_ok'])
    self.assertEqual(1000, summary['idle_mib'])
    # Sample 20 (3000 MiB) was taken 50 ms before 'init_end' and read 1.85 s
    # after it: it belongs to init.
    self.assertEqual(2000, summary['peak_init_minus_idle_mib'])
    self.assertEqual(8000, summary['peak_generate_minus_idle_mib'])

    csv_path = os.path.join(self.tmp, 'vram_samples.csv')
    t2i_vram.write_csv(
        csv_path,
        samples,
        self._marks(self._RECEIVED_S),
        self._marks(self._WALL_S),
    )
    with open(csv_path, newline='', encoding='utf-8') as f:
      phases = [row[4] for row in list(csv.reader(f))[1:]]
    self.assertEqual(['idle'] * 5 + ['init'] * 16 + ['generate'] * 19, phases)

  def test_receive_clock_would_have_misplaced_them(self):
    # The same samples placed by the time they were read, which is what a
    # caller without wall-clock marks gets: everything read after the stall
    # lands behind 'init_end'.
    summary = t2i_vram.summarize(
        self._stalled_samples(),
        [],
        [],
        self._marks(self._RECEIVED_S),
        interval_ms=100,
    )
    self.assertEqual('receive', summary['clock'])
    self.assertAlmostEqual(3000.0, summary['max_gap_ms'], delta=1.0)
    self.assertAlmostEqual(3000.0, summary['max_recv_gap_ms'], delta=1.0)
    self.assertEqual(900, summary['peak_init_minus_idle_mib'])

  def test_unparsable_timestamp_falls_back_to_the_receive_clock(self):
    samples = self._stalled_samples()
    samples[17] = dataclasses.replace(samples[17], smi_timestamp='[N/A]')

    summary = t2i_vram.summarize(
        samples,
        [],
        [],
        self._marks(self._RECEIVED_S),
        interval_ms=100,
        wall_marks=self._marks(self._WALL_S),
    )

    self.assertEqual('receive', summary['clock'])
    self.assertAlmostEqual(3000.0, summary['max_gap_ms'], delta=1.0)
    self.assertEqual(900, summary['peak_init_minus_idle_mib'])

  def test_unavailable_summary_has_no_clock(self):
    summary = t2i_vram.summarize([], [], [], {}, 100, wall_marks={})
    self.assertIsNone(summary['clock'])
    self.assertIsNone(summary['max_recv_gap_ms'])


class IdleBaselineTest(unittest.TestCase):
  """The baseline is taken after the GPU has settled."""

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def _phases(self, sampler: t2i_vram.NvidiaSmiSampler) -> list[list[str]]:
    """`[utilization, phase]` of every row of the sampler's CSV file."""
    path = os.path.join(self.tmp, 'vram_samples.csv')
    sampler.write_csv(path)
    with open(path, newline='', encoding='utf-8') as f:
      return [row[3:] for row in list(csv.reader(f))[1:]]

  def test_settled_run_counts_the_idle_samples_at_the_end(self):
    def run(utilization: Sequence[int | None]) -> int:
      return t2i_vram.settled_run(
          _samples(0.0, 0.1, [1] * len(utilization), utilization)
      )

    self.assertEqual(0, run([]))
    self.assertEqual(10, run([83, 83, 63, 63] + [0] * 10))
    self.assertEqual(3, run([0] * 9 + [50] + [0] * 3))
    self.assertEqual(0, run([0, 0, 11]))
    self.assertEqual(3, run([10, 10, 10]))
    self.assertEqual(2, run([90, None, 4]))
    self.assertEqual(
        2,
        t2i_vram.settled_run(
            _samples(0.0, 0.1, [1] * 3, [30, 20, 20]), max_utilization_pct=20
        ),
    )

  def test_samples_before_idle_start_count_for_nothing(self):
    utilization = [83, 83, 63, 63] + [0] * 10 + [99, 99]
    memory = [9000, 9000, 5000, 2000] + [1000] * 10 + [4000, 3000]
    samples = _samples(0.0, 0.1, memory, utilization)
    marks = {'idle_start': 0.35, 'idle_end': 1.35, 'init_end': 1.55}

    summary = t2i_vram.summarize(samples, [], [], marks, 100)

    self.assertEqual(1000, summary['idle_mib'])
    self.assertEqual(0, summary['idle_utilization_pct_max'])
    # Not the 9000 MiB the previous run still held.
    self.assertEqual(4000, summary['peak_mib'])
    self.assertEqual(3000, summary['peak_minus_idle_mib'])
    self.assertEqual(3000, summary['peak_init_minus_idle_mib'])
    self.assertEqual(16, summary['n_samples'])
    self.assertEqual(
        ['settle'] * 4 + ['idle'] * 10 + ['init'] * 2,
        [t2i_vram.sample_phase(sample, marks) for sample in samples],
    )

  def test_tail_of_a_previous_run_is_left_out_of_the_baseline(self):
    environment = {
        'FAKE_NVIDIA_SMI_UTILIZATION': '83,83,63,63,0',
        'FAKE_NVIDIA_SMI_MEMORY_MIB': '9000,9000,5000,2000,1000',
    }
    with mock.patch.dict(os.environ, environment):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=_fake_command()
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.mark('idle_end')
      sampler.stop()

    summary = sampler.summary()
    self.assertEqual('nvidia-smi', summary['clock'])
    self.assertEqual(1000, summary['idle_mib'])
    self.assertEqual(0, summary['idle_utilization_pct_max'])
    self.assertEqual(1000, summary['peak_mib'])
    rows = self._phases(sampler)
    self.assertEqual(
        [
            ['83', 'settle'],
            ['83', 'settle'],
            ['63', 'settle'],
            ['63', 'settle'],
        ],
        rows[:4],
    )
    idle = [row for row in rows if row[1] == 'idle']
    self.assertGreaterEqual(len(idle), 10)
    self.assertEqual({'0'}, {row[0] for row in idle})
    self.assertEqual(['settle'] * 4, [row[1] for row in rows if row[0] != '0'])
    self.assertIn('idle_start', sampler.marks)
    self.assertIn('idle_start', sampler.wall_marks)

  def test_a_busy_sample_restarts_the_wait(self):
    with mock.patch.dict(
        os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '0,0,0,0,0,90,0'}
    ):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=_fake_command()
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.mark('idle_end')
      sampler.stop()

    rows = self._phases(sampler)
    self.assertEqual(['settle'] * 6, [row[1] for row in rows[:6]])
    self.assertEqual(['90', 'settle'], rows[5])
    self.assertEqual('idle', rows[6][1])
    self.assertEqual(0, sampler.summary()['idle_utilization_pct_max'])

  def test_gpu_that_starts_idle_has_no_settle_phase(self):
    sampler = t2i_vram.NvidiaSmiSampler(interval_ms=20, command=_fake_command())
    sampler.start()
    self.addCleanup(sampler.stop)
    self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
    sampler.mark('idle_end')
    sampler.stop()
    self.assertNotIn('idle_start', sampler.marks)
    self.assertNotIn('settle', {row[1] for row in self._phases(sampler)})
    self.assertGreaterEqual(len(sampler.samples), 10)

  def test_gpu_that_never_settles_times_out_with_a_busy_baseline(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=_fake_command()
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      started = time.monotonic()
      self.assertFalse(sampler.wait_for_idle_baseline(timeout=1.0))
      elapsed_s = time.monotonic() - started
      sampler.mark('idle_end')
      sampler.stop()

    # The second counts from the first sample, whenever the fake got going.
    self.assertGreaterEqual(elapsed_s, 1.0)
    self.assertLess(elapsed_s, 30.0)
    first, last = sampler.samples[0], sampler.samples[-1]
    self.assertGreaterEqual(last.recv_monotonic_s - first.recv_monotonic_s, 0.9)
    summary = sampler.summary()
    self.assertEqual(50, summary['idle_utilization_pct_max'])
    self.assertEqual(1000, summary['idle_mib'])
    rows = self._phases(sampler)
    idle = [row for row in rows if row[1] == 'idle']
    # The baseline is the last ten samples and what arrived until the mark.
    self.assertGreaterEqual(len(idle), min(10, len(rows)))
    if len(rows) > 12:
      self.assertEqual('settle', rows[0][1])
      self.assertLess(len(idle), len(rows))

  def test_stream_that_prints_nothing_is_given_up_on(self):
    # A child that runs but never prints a sample: not a busy GPU, and not
    # waited for longer than the first-sample timeout.
    sampler = t2i_vram.NvidiaSmiSampler(
        interval_ms=20, command=['/bin/sh', '-c', 'exec sleep 30', 'silent']
    )
    sampler.start()
    self.addCleanup(sampler.stop)
    with mock.patch.object(t2i_vram, '_FIRST_SAMPLE_TIMEOUT_S', 0.3):
      started = time.monotonic()
      self.assertFalse(sampler.wait_for_idle_baseline(timeout=60.0))
      self.assertLess(time.monotonic() - started, 20.0)
    sampler.mark('idle_end')
    sampler.stop()
    summary = sampler.summary()
    self.assertEqual('unavailable', summary['method'])
    self.assertIsNone(summary['idle_utilization_pct_max'])

  def test_default_timeout_is_the_module_constant(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=_fake_command()
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertEqual(30.0, t2i_vram.IDLE_SETTLE_TIMEOUT_S)
      with mock.patch.object(t2i_vram, 'IDLE_SETTLE_TIMEOUT_S', 0.3):
        started = time.monotonic()
        self.assertFalse(sampler.wait_for_idle_baseline())
        self.assertLess(time.monotonic() - started, 20.0)
      sampler.stop()
    self.assertGreaterEqual(len(sampler.samples), 1)


class ProcessSummaryTest(unittest.TestCase):

  def _device(self) -> list[t2i_vram.Sample]:
    return _samples(50.0, 0.1, [1000, 1000, 9000, 16000, 16000])

  def test_tracked_peak_and_the_range_of_the_others(self):
    tracked, other = 4242, 77
    ticks = [
        {other: 386},
        {other: 386, tracked: 300},
        {other: 1704, tracked: 8000},
        {other: 900, tracked: 14900},
        {other: 386, tracked: 14500},
    ]
    summary = t2i_vram.summarize(
        self._device(),
        _process_samples(ticks),
        [tracked],
        {'idle_end': 50.15},
        100,
    )
    self.assertEqual([tracked], summary['tracked_pids'])
    self.assertEqual(14900, summary['process_peak_mib'])
    self.assertEqual(386, summary['others_min_mib'])
    self.assertEqual(1704, summary['others_max_mib'])
    self.assertEqual(9, summary['process_n_samples'])

  def test_several_tracked_and_several_other_processes_are_summed(self):
    ticks = [
        {1: 100, 2: 50, 8: 10, 9: 20},
        {1: 400, 2: 300, 8: 500, 9: 25},
        {1: 600, 2: 50, 8: 10},
    ]
    summary = t2i_vram.summarize(
        self._device(), _process_samples(ticks), [2, 1], {}, 100
    )
    self.assertEqual([1, 2], summary['tracked_pids'])
    self.assertEqual(700, summary['process_peak_mib'])  # 400 + 300
    self.assertEqual(10, summary['others_min_mib'])
    self.assertEqual(525, summary['others_max_mib'])  # 500 + 25

  def test_others_are_zero_at_a_tick_with_only_tracked_processes(self):
    ticks = [{5: 1000, 6: 200}, {5: 1100}]
    summary = t2i_vram.summarize(
        self._device(), _process_samples(ticks), [5], {}, 100
    )
    self.assertEqual(1100, summary['process_peak_mib'])
    self.assertEqual(0, summary['others_min_mib'])
    self.assertEqual(200, summary['others_max_mib'])

  def test_tracked_pid_that_never_appears_gives_null_peak(self):
    ticks = [{77: 386}, {77: 400}]
    summary = t2i_vram.summarize(
        self._device(), _process_samples(ticks), [4242], {}, 100
    )
    self.assertIsNone(summary['process_peak_mib'])
    self.assertEqual(386, summary['others_min_mib'])
    self.assertEqual(400, summary['others_max_mib'])
    self.assertEqual(2, summary['process_n_samples'])

  def test_empty_process_stream_leaves_the_device_summary_intact(self):
    marks = {'idle_end': 50.15, 'init_end': 50.25, 'generate_end': 50.45}
    with_stream = t2i_vram.summarize(
        self._device(), _process_samples([{4242: 5}]), [4242], marks, 100
    )
    without = t2i_vram.summarize(self._device(), [], [4242], marks, 100)
    for key in _PROCESS_MEASUREMENTS:
      self.assertIsNone(without[key], key)
    self.assertEqual(0, without['process_n_samples'])
    self.assertEqual([4242], without['tracked_pids'])
    for key in _DEVICE_MEASUREMENTS + ('method', 'rate_ok', 'n_samples'):
      self.assertEqual(with_stream[key], without[key], key)
    self.assertEqual(15000, without['peak_minus_idle_mib'])

  def test_process_stream_without_device_samples(self):
    summary = t2i_vram.summarize(
        [], _process_samples([{4242: 700}]), [4242], {}, 100
    )
    self.assertEqual('unavailable', summary['method'])
    self.assertEqual(700, summary['process_peak_mib'])


class SamplerTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def test_both_streams_marks_children_and_csv_files(self):
    own_pid = os.getpid()
    environment = {
        'FAKE_NVIDIA_SMI_MEMORY_MIB': ','.join(
            str(1000 + 10 * index) for index in range(400)
        ),
        'FAKE_NVIDIA_SMI_UTILIZATION': '6',
        'FAKE_NVIDIA_SMI_APPS': f'{own_pid}:python3:100/2500;77:other:386',
    }
    with mock.patch.dict(os.environ, environment):
      sampler = t2i_vram.NvidiaSmiSampler(
          gpu_index=0, interval_ms=50, command=_fake_command()
      )
      sampler.track_pid(own_pid)
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.mark('idle_end')
      time.sleep(0.5)
      sampler.mark('init_end')
      time.sleep(0.5)
      sampler.mark('generate_end')
      child_pids = list(sampler.child_pids)
      self.assertEqual(2, len(child_pids))
      for pid in child_pids:
        self.assertTrue(_process_exists(pid), pid)
      sampler.stop()
    for pid in child_pids:
      self.assertFalse(_process_exists(pid), pid)
    sampler.stop()  # A second stop is harmless.

    samples, process_samples, tracked_pids, marks = sampler.snapshot()
    self.assertEqual([own_pid], tracked_pids)
    self.assertEqual(
        ['idle_end', 'init_end', 'generate_end'],
        sorted(marks, key=lambda label: marks[label]),
    )
    self.assertEqual(0, sampler.bad_lines)
    self.assertEqual(0, sampler.process_bad_lines)
    # The fake reports 1000, 1010, 1020, ... in order, always at 6 %.
    self.assertEqual(
        [1000 + 10 * index for index in range(len(samples))],
        [sample.memory_used_mib for sample in samples],
    )
    self.assertEqual({6}, {sample.utilization_pct for sample in samples})
    summary = t2i_vram.summarize(
        samples, process_samples, tracked_pids, marks, sampler.interval_ms
    )
    self.assertGreaterEqual(summary['achieved_hz'], 5.0)
    self.assertTrue(summary['rate_ok'])
    duration_s = samples[-1].recv_monotonic_s - samples[0].recv_monotonic_s
    self.assertGreaterEqual(len(samples), 5 * duration_s)
    self.assertGreater(summary['peak_generate_minus_idle_mib'], 0)
    self.assertEqual(6, summary['idle_utilization_pct_max'])
    # The fake prints wall-clock timestamps as nvidia-smi does, so the
    # sampler's own summary places the samples by them.
    self.assertEqual('receive', summary['clock'])
    own_summary = sampler.summary()
    self.assertEqual('nvidia-smi', own_summary['clock'])
    self.assertGreaterEqual(own_summary['achieved_hz'], 5.0)
    self.assertEqual(summary['idle_mib'], own_summary['idle_mib'])
    self.assertCountEqual(marks, sampler.wall_marks)
    for label, wall_s in sampler.wall_marks.items():
      # Both clocks tell the same story: the same distance from 'idle_end'.
      self.assertAlmostEqual(
          marks[label] - marks['idle_end'],
          wall_s - sampler.wall_marks['idle_end'],
          delta=0.05,
      )
    # Process stream: this process goes 100 -> 2500, the other stays at 386.
    self.assertEqual({own_pid, 77}, {sample.pid for sample in process_samples})
    self.assertEqual(2500, summary['process_peak_mib'])
    self.assertEqual(386, summary['others_min_mib'])
    self.assertEqual(386, summary['others_max_mib'])
    self.assertEqual(len(process_samples), summary['process_n_samples'])

    csv_path = os.path.join(self.tmp, 'vram_samples.csv')
    t2i_vram.write_csv(csv_path, samples, marks)
    with open(csv_path, newline='', encoding='utf-8') as f:
      rows = list(csv.reader(f))
    self.assertEqual(list(t2i_vram.CSV_COLUMNS), rows[0])
    self.assertEqual(len(samples), len(rows) - 1)
    for sample, row in zip(samples, rows[1:]):
      self.assertEqual(sample.recv_monotonic_s, float(row[0]))
      self.assertEqual(sample.smi_timestamp, row[1])
      self.assertEqual(sample.memory_used_mib, int(row[2]))
      self.assertEqual(sample.utilization_pct, int(row[3]))
      self.assertEqual(t2i_vram.sample_phase(sample, marks), row[4])
    self.assertEqual({'idle', 'init', 'generate'}, {row[4] for row in rows[1:]})

    process_csv_path = os.path.join(self.tmp, 'vram_process_samples.csv')
    t2i_vram.write_process_csv(process_csv_path, process_samples)
    with open(process_csv_path, newline='', encoding='utf-8') as f:
      rows = list(csv.reader(f))
    self.assertEqual(list(t2i_vram.PROCESS_CSV_COLUMNS), rows[0])
    self.assertEqual(len(process_samples), len(rows) - 1)
    for sample, row in zip(process_samples, rows[1:]):
      self.assertEqual(sample.recv_monotonic_s, float(row[0]))
      self.assertEqual(sample.smi_timestamp, row[1])
      self.assertEqual(sample.pid, int(row[2]))
      self.assertEqual(sample.used_memory_mib, int(row[3]))

  def test_mark_now_and_at_a_given_time(self):
    sampler = t2i_vram.NvidiaSmiSampler()
    before = time.monotonic()
    sampler.mark('idle_end')
    after = time.monotonic()
    sampler.mark('init_end', 123.5)
    sampler.mark('generate_end', at_monotonic_s=0.0)
    _, _, _, marks = sampler.snapshot()
    self.assertBetween(marks['idle_end'], before, after)
    self.assertEqual(123.5, marks['init_end'])
    self.assertEqual(0.0, marks['generate_end'])

  def assertBetween(self, value: float, low: float, high: float) -> None:
    self.assertGreaterEqual(value, low)
    self.assertLessEqual(value, high)

  def test_csv_leaves_unreported_utilization_empty(self):
    csv_path = os.path.join(self.tmp, 'vram_samples.csv')
    t2i_vram.write_csv(csv_path, [t2i_vram.Sample(1.5, 'ts', 10, None)], {})
    with open(csv_path, newline='', encoding='utf-8') as f:
      rows = list(csv.reader(f))
    self.assertEqual(['1.5', 'ts', '10', '', 'after'], rows[1])

  def test_lines_that_are_not_samples_are_counted(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_BAD_EVERY': '2'}):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=_fake_command()
      )
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.stop()
    self.assertGreaterEqual(sampler.bad_lines, 2)
    self.assertGreaterEqual(len(sampler.samples), 6)

  def test_failing_process_stream_leaves_the_device_stream_working(self):
    environment = {
        'FAKE_NVIDIA_SMI_NO_PROCESS_STREAM': '1',
        'FAKE_NVIDIA_SMI_APPS': '77:other:386',
    }
    with mock.patch.dict(os.environ, environment):
      sampler = t2i_vram.NvidiaSmiSampler(
          interval_ms=20, command=_fake_command()
      )
      sampler.track_pid(os.getpid())
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertTrue(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.mark('idle_end')
      sampler.stop()
    samples, process_samples, tracked_pids, marks = sampler.snapshot()
    self.assertEqual([], process_samples)
    summary = t2i_vram.summarize(
        samples, process_samples, tracked_pids, marks, sampler.interval_ms
    )
    self.assertEqual('nvidia-smi', summary['method'])
    self.assertEqual(1000, summary['idle_mib'])
    for key in _PROCESS_MEASUREMENTS:
      self.assertIsNone(summary[key], key)

  def test_missing_binary_yields_unavailable(self):
    sampler = t2i_vram.NvidiaSmiSampler(
        command=[os.path.join(self.tmp, 'no-such-nvidia-smi')]
    )
    with self.assertLogs(level='WARNING') as logs:
      sampler.start()
    self.assertIn('VRAM sampling is unavailable', '\n'.join(logs.output))
    self.assertEqual([], sampler.child_pids)
    started = time.monotonic()
    self.assertFalse(sampler.wait_for_idle_baseline(timeout=30.0))
    self.assertLess(time.monotonic() - started, 5.0)
    sampler.mark('idle_end')
    sampler.stop()
    samples, process_samples, tracked_pids, marks = sampler.snapshot()
    summary = t2i_vram.summarize(
        samples, process_samples, tracked_pids, marks, sampler.interval_ms
    )
    self.assertEqual('unavailable', summary['method'])
    self.assertFalse(summary['rate_ok'])
    self.assertEqual(0, summary['n_samples'])
    self.assertEqual(0, summary['process_n_samples'])

  def test_child_that_exits_at_once_yields_unavailable(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_EXIT': '9'}):
      sampler = t2i_vram.NvidiaSmiSampler(command=_fake_command())
      sampler.start()
      self.addCleanup(sampler.stop)
      self.assertFalse(sampler.wait_for_idle_baseline(timeout=60.0))
      sampler.stop()
    self.assertEqual(
        'unavailable',
        t2i_vram.summarize(sampler.samples, [], [], sampler.marks, 100)[
            'method'
        ],
    )


class QueryTest(unittest.TestCase):

  def test_query_gpu(self):
    environment = {
        'FAKE_NVIDIA_SMI_MEMORY_MIB': '777',
        'FAKE_NVIDIA_SMI_UTILIZATION': '37',
    }
    with mock.patch.dict(os.environ, environment):
      gpu = t2i_vram.query_gpu(0, command=_fake_command())
    self.assertEqual(
        {
            'name': 'Fake GPU 9000',
            'driver_version': '000.00.00',
            'memory_total_mib': 24564,
            'memory_used_mib': 777,
            'utilization_gpu_pct': 37,
            'temperature_c': 41,
        },
        gpu,
    )

  def test_query_gpu_without_nvidia_smi(self):
    with self.assertLogs(level='WARNING'):
      gpu = t2i_vram.query_gpu(0, command=['/no-such-dir/nvidia-smi'])
    self.assertEqual(
        {
            'name',
            'driver_version',
            'memory_total_mib',
            'memory_used_mib',
            'utilization_gpu_pct',
            'temperature_c',
        },
        set(gpu),
    )
    self.assertEqual({None}, set(gpu.values()))

  def test_query_gpu_when_nvidia_smi_fails(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_EXIT': '6'}):
      with self.assertLogs(level='WARNING') as logs:
        gpu = t2i_vram.query_gpu(0, command=_fake_command())
    self.assertIsNone(gpu['name'])
    self.assertIn('exited with status 6', '\n'.join(logs.output))

  def test_query_compute_apps(self):
    apps_text = '4242:python3:15190/16000;77:/usr/bin/other tool:312'
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_APPS': apps_text}):
      apps = t2i_vram.query_compute_apps(0, command=_fake_command())
    self.assertEqual(
        [
            {'pid': 4242, 'process_name': 'python3', 'used_memory_mib': 15190},
            {
                'pid': 77,
                'process_name': '/usr/bin/other tool',
                'used_memory_mib': 312,
            },
        ],
        apps,
    )

  def test_query_compute_apps_with_none_running(self):
    with mock.patch.dict(os.environ, {'FAKE_NVIDIA_SMI_APPS': ''}):
      self.assertEqual(
          [], t2i_vram.query_compute_apps(0, command=_fake_command())
      )


if __name__ == '__main__':
  unittest.main()
