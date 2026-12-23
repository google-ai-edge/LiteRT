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
r"""GPU memory sampling with nvidia-smi for the text2image benchmark.

Two long-lived nvidia-smi children are read line by line on daemon threads,
so sampling costs no process start per sample and is the same for every
backend, whichever allocator it uses:

  device stream
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu \
        --format=csv,noheader,nounits -i <index> -lms <interval>
  process stream
    nvidia-smi --query-compute-apps=timestamp,pid,used_memory \
        --format=csv,noheader,nounits -i <index> -lms <interval>

Peak VRAM of a run is the highest `memory.used` of the device stream minus
the median it reported before the run loaded anything (the idle baseline).
On a shared GPU that figure also contains whatever other jobs allocate or
free meanwhile. The process stream gives the memory of the tracked processes
alone, and shows how much the other processes moved.

Two things learnt on a shared lab GPU shape the details:

  * Right after another run has exited, the first samples still show its
    utilization and memory. The idle baseline is therefore taken only from
    samples after the GPU has settled (`wait_for_idle_baseline`); the samples
    before that have the phase 'settle' and count for nothing.
  * The reader threads only run when the main thread releases the
    interpreter. While TensorRT compiles, lines were received seconds after
    nvidia-smi printed them. Rates, gaps and the phase of a sample are
    therefore computed from the timestamp nvidia-smi prints (local time, the
    clock of `time.time()`), against marks taken in that clock; `clock` in
    the summary says 'nvidia-smi', or 'receive' when a timestamp could not be
    parsed and receive times had to be used.

A missing nvidia-smi binary or a child that dies never raises: the summary
then says `method: "unavailable"`, or leaves the process fields None.

Standard library only.
"""

from collections.abc import Callable, Mapping, Sequence
import csv
import dataclasses
import datetime
import logging
import statistics
import subprocess
import threading
import time
from typing import Any

METHOD_NVIDIA_SMI = 'nvidia-smi'
METHOD_UNAVAILABLE = 'unavailable'
CLOCK_NVIDIA_SMI = 'nvidia-smi'
CLOCK_RECEIVE = 'receive'
MARK_IDLE_START = 'idle_start'
MARK_IDLE_END = 'idle_end'
MARK_INIT_END = 'init_end'
MARK_GENERATE_END = 'generate_end'
# Phase of a device sample in the CSV file, by the marks that precede it.
PHASE_SETTLE = 'settle'
PHASE_IDLE = 'idle'
PHASE_INIT = 'init'
PHASE_GENERATE = 'generate'
PHASE_AFTER = 'after'
CSV_COLUMNS = (
    'recv_monotonic_s',
    'smi_timestamp',
    'memory_used_mib',
    'utilization_pct',
    'phase',
)
PROCESS_CSV_COLUMNS = (
    'recv_monotonic_s',
    'smi_timestamp',
    'pid',
    'used_memory_mib',
)

# The GPU counts as idle once this many consecutive samples are at or below
# this utilization; waiting for that is given up this long after the first
# sample arrived.
IDLE_SETTLE_SAMPLES = 10
IDLE_UTILIZATION_PCT = 10
IDLE_SETTLE_TIMEOUT_S = 30.0

_DEFAULT_COMMAND = ('nvidia-smi',)
_SMI_TIMESTAMP_FORMAT = '%Y/%m/%d %H:%M:%S.%f'
_PHASE_BEFORE_MARK = (
    (MARK_IDLE_START, PHASE_SETTLE),
    (MARK_IDLE_END, PHASE_IDLE),
    (MARK_INIT_END, PHASE_INIT),
    (MARK_GENERATE_END, PHASE_GENERATE),
)
_DEVICE_QUERY = '--query-gpu=timestamp,memory.used,utilization.gpu'
_PROCESS_QUERY = '--query-compute-apps=timestamp,pid,used_memory'
_QUERY_TIMEOUT_S = 30.0
_STOP_TIMEOUT_S = 5.0
# How long a running nvidia-smi may take to print its first sample.
_FIRST_SAMPLE_TIMEOUT_S = 10.0
_POLL_S = 0.02
_GPU_QUERY_FIELDS = (
    'name',
    'driver_version',
    'memory.total',
    'memory.used',
    'utilization.gpu',
    'temperature.gpu',
)
_COMPUTE_APP_QUERY_FIELDS = ('pid', 'process_name', 'used_memory')


@dataclasses.dataclass(frozen=True)
class Sample:
  """One line of the device stream.

  Attributes:
    recv_monotonic_s: `time.monotonic()` when the line was read.
    smi_timestamp: The timestamp nvidia-smi printed.
    memory_used_mib: `memory.used` of the GPU in MiB.
    utilization_pct: `utilization.gpu` in percent; None if not reported.
  """

  recv_monotonic_s: float
  smi_timestamp: str
  memory_used_mib: int
  utilization_pct: int | None


@dataclasses.dataclass(frozen=True)
class ProcessSample:
  """One line of the process stream.

  Attributes:
    recv_monotonic_s: `time.monotonic()` when the line was read.
    smi_timestamp: The timestamp nvidia-smi printed.
    pid: Process id of a compute process on the GPU.
    used_memory_mib: Its GPU memory in MiB.
  """

  recv_monotonic_s: float
  smi_timestamp: str
  pid: int
  used_memory_mib: int


def parse_sample_line(line: str) -> tuple[str, int, int | None] | None:
  """Parses a `timestamp, memory.used, utilization.gpu` line.

  Args:
    line: One line of the device stream, for example '2026/01/02
      03:04:05.678, 1234, 17'.

  Returns:
    `(timestamp, memory_used_mib, utilization_pct)`; the utilization is None
    if nvidia-smi does not report it. None if the line is not a sample, for
    example when the memory is '[N/A]' or nvidia-smi printed an error.
  """
  fields = [field.strip() for field in line.split(',')]
  if len(fields) != 3 or not fields[0] or not fields[1].isdecimal():
    return None
  return fields[0], int(fields[1]), _int_or_none(fields[2])


def smi_epoch_s(timestamp: str) -> float | None:
  """Converts a timestamp printed by nvidia-smi to seconds since the epoch.

  Args:
    timestamp: For example '2026/01/02 03:04:05.678'; nvidia-smi prints local
      time.

  Returns:
    The time on the clock of `time.time()`, or None if the text is not such
    a timestamp.
  """
  try:
    parsed = datetime.datetime.strptime(timestamp, _SMI_TIMESTAMP_FORMAT)
    return parsed.timestamp()
  except (ValueError, OverflowError, OSError):
    return None


def settled_run(
    samples: Sequence[Sample], max_utilization_pct: int = IDLE_UTILIZATION_PCT
) -> int:
  """Counts the latest samples in a row that show an idle GPU.

  Args:
    samples: Device samples in arrival order.
    max_utilization_pct: Highest utilization that counts as idle.

  Returns:
    How many samples at the end are at or below that utilization. A sample
    without a reported utilization counts as idle: it cannot show otherwise.
  """
  count = 0
  for sample in reversed(samples):
    utilization = sample.utilization_pct
    if utilization is not None and utilization > max_utilization_pct:
      break
    count += 1
  return count


def parse_process_line(line: str) -> tuple[str, int, int] | None:
  """Parses a `timestamp, pid, used_memory` line.

  Args:
    line: One line of the process stream.

  Returns:
    `(timestamp, pid, used_memory_mib)`, or None if the line is not a sample,
    for example when the memory is '[N/A]' (as inside some containers).
  """
  fields = [field.strip() for field in line.split(',')]
  if (
      len(fields) != 3
      or not fields[0]
      or not fields[1].isdecimal()
      or not fields[2].isdecimal()
  ):
    return None
  return fields[0], int(fields[1]), int(fields[2])


class NvidiaSmiSampler:
  """Samples one GPU with two long-lived nvidia-smi children.

  Attributes:
    samples: Device samples read so far, in arrival order.
    process_samples: Process samples read so far, in arrival order.
    marks: `time.monotonic()` of every mark, by label.
    wall_marks: The same marks on the clock of `time.time()`, which is the clock
      of the timestamps nvidia-smi prints.
    tracked_pids: Processes whose GPU memory counts as the benchmark's own.
    bad_lines: Number of device-stream lines that were not samples.
    process_bad_lines: Number of process-stream lines that were not samples.
    interval_ms: The requested sampling interval.
    child_pids: Process ids of the nvidia-smi children that were started.
  """

  def __init__(
      self,
      gpu_index: int = 0,
      interval_ms: int = 100,
      command: Sequence[str] | None = None,
  ):
    """Initializes the instance.

    Args:
      gpu_index: Index of the GPU, as in `nvidia-smi -i`.
      interval_ms: Sampling interval passed to `nvidia-smi -lms`.
      command: argv prefix that runs nvidia-smi; None means `nvidia-smi`.
    """
    self.samples: list[Sample] = []
    self.process_samples: list[ProcessSample] = []
    self.marks: dict[str, float] = {}
    self.wall_marks: dict[str, float] = {}
    self.tracked_pids: list[int] = []
    self.bad_lines = 0
    self.process_bad_lines = 0
    self.interval_ms = interval_ms
    self.child_pids: list[int] = []
    self._gpu_index = gpu_index
    self._command = list(command or _DEFAULT_COMMAND)
    self._lock = threading.Lock()
    self._device_process: subprocess.Popen[str] | None = None
    self._children: list[tuple[subprocess.Popen[str], threading.Thread]] = []

  def start(self) -> None:
    """Starts both nvidia-smi children and their readers; never raises."""
    self._device_process = self._start_stream(
        _DEVICE_QUERY, self._on_device_line
    )
    self._start_stream(_PROCESS_QUERY, self._on_process_line)

  def track_pid(self, pid: int) -> None:
    """Counts the GPU memory of a process as the benchmark's own.

    Args:
      pid: The benchmark's own process, or a runner child.
    """
    with self._lock:
      if pid not in self.tracked_pids:
        self.tracked_pids.append(pid)

  def mark(self, label: str, at_monotonic_s: float | None = None) -> None:
    """Records a time under `label`, for example 'init_end'.

    Args:
      label: Name of the mark.
      at_monotonic_s: The `time.monotonic()` value to record; None means now. A
        driver that learns of a border only afterwards (from a runner's output)
        passes the time the border happened.
    """
    now_monotonic_s = time.monotonic()
    now_wall_s = time.time()
    if at_monotonic_s is None:
      at_monotonic_s = now_monotonic_s
    with self._lock:
      self.marks[label] = at_monotonic_s
      self.wall_marks[label] = now_wall_s - (now_monotonic_s - at_monotonic_s)

  def wait_for_idle_baseline(
      self,
      settle_samples: int = IDLE_SETTLE_SAMPLES,
      max_utilization_pct: int = IDLE_UTILIZATION_PCT,
      timeout: float | None = None,
  ) -> bool:
    """Waits until the GPU has settled, and fixes where the baseline starts.

    Right after another run has exited, the device stream still shows its
    utilization and memory. This waits until `settle_samples` samples in a
    row are at or below `max_utilization_pct`. Those samples are the idle
    baseline: 'idle_start' is marked at the last sample before them, and the
    caller marks 'idle_end' next.

    If the GPU does not settle in time, the baseline is the last
    `settle_samples` samples as they are; their utilization then shows that
    the GPU was busy. The time counts from the first sample, so that a slow
    start of nvidia-smi is not mistaken for a busy GPU.

    Args:
      settle_samples: Idle samples in a row that are needed.
      max_utilization_pct: Highest utilization that counts as idle.
      timeout: Give up this many seconds after the first sample; None means
        `IDLE_SETTLE_TIMEOUT_S`.

    Returns:
      True if the GPU settled; False on timeout, if the device stream is not
      running, or if it prints no sample within 10 s.
    """
    timeout_s = IDLE_SETTLE_TIMEOUT_S if timeout is None else timeout
    deadline = time.monotonic() + _FIRST_SAMPLE_TIMEOUT_S
    waiting_for_first_sample = True
    while True:
      with self._lock:
        samples = list(self.samples)
      settled = settled_run(samples, max_utilization_pct)
      if settled >= settle_samples:
        self._mark_idle_start(samples, len(samples) - settled)
        return True
      if samples and waiting_for_first_sample:
        waiting_for_first_sample = False
        deadline = time.monotonic() + timeout_s
      process = self._device_process
      if process is None or process.poll() is not None:
        break
      if time.monotonic() >= deadline:
        break
      time.sleep(_POLL_S)
    self._mark_idle_start(samples, max(0, len(samples) - settle_samples))
    return False

  def summary(self, min_hz: float = 5.0) -> dict[str, Any]:
    """Summarises the samples so far; see `summarize`."""
    with self._lock:
      return summarize(
          list(self.samples),
          list(self.process_samples),
          list(self.tracked_pids),
          dict(self.marks),
          self.interval_ms,
          min_hz,
          bad_lines=self.bad_lines,
          wall_marks=dict(self.wall_marks),
      )

  def write_csv(self, path: str) -> None:
    """Writes one row per device sample so far; see `write_csv`."""
    with self._lock:
      samples = list(self.samples)
      marks = dict(self.marks)
      wall_marks = dict(self.wall_marks)
    write_csv(path, samples, marks, wall_marks)

  def stop(self) -> None:
    """Stops both children and their readers; safe to call more than once."""
    children, self._children = self._children, []
    self._device_process = None
    for process, _ in children:
      if process.poll() is None:
        process.terminate()
    for process, thread in children:
      try:
        process.wait(timeout=_STOP_TIMEOUT_S)
      except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
      thread.join(timeout=_STOP_TIMEOUT_S)
      if process.stdout is not None:
        process.stdout.close()

  def snapshot(
      self,
  ) -> tuple[list[Sample], list[ProcessSample], list[int], dict[str, float]]:
    """Returns copies of the samples, tracked pids and marks so far."""
    with self._lock:
      return (
          list(self.samples),
          list(self.process_samples),
          list(self.tracked_pids),
          dict(self.marks),
      )

  def _start_stream(
      self, query: str, on_line: Callable[[str, float], None]
  ) -> 'subprocess.Popen[str] | None':
    """Starts one sampling child; returns it, or None if it cannot run."""
    argv = self._command + [
        query,
        '--format=csv,noheader,nounits',
        '-i',
        str(self._gpu_index),
        '-lms',
        str(self.interval_ms),
    ]
    try:
      process = subprocess.Popen(
          argv,
          stdin=subprocess.DEVNULL,
          stdout=subprocess.PIPE,
          stderr=subprocess.DEVNULL,
          text=True,
          bufsize=1,
      )
    except OSError as e:
      logging.warning(
          'VRAM sampling is unavailable: cannot run %s: %s', argv, e
      )
      return None
    thread = threading.Thread(
        target=_read_lines,
        args=(process, on_line),
        name='nvidia-smi-sampler',
        daemon=True,
    )
    thread.start()
    self.child_pids.append(process.pid)
    self._children.append((process, thread))
    return process

  def _mark_idle_start(self, samples: Sequence[Sample], first: int) -> None:
    """Marks 'idle_start' at the sample before `samples[first]`, if any."""
    if first <= 0:
      return
    last_before = samples[first - 1]
    now_monotonic_s = time.monotonic()
    now_wall_s = time.time()
    wall_s = smi_epoch_s(last_before.smi_timestamp)
    if wall_s is None:
      wall_s = now_wall_s - (now_monotonic_s - last_before.recv_monotonic_s)
    with self._lock:
      self.marks[MARK_IDLE_START] = last_before.recv_monotonic_s
      self.wall_marks[MARK_IDLE_START] = wall_s

  def _on_device_line(self, line: str, received_s: float) -> None:
    parsed = parse_sample_line(line)
    with self._lock:
      if parsed is None:
        self.bad_lines += 1
      else:
        self.samples.append(Sample(received_s, *parsed))

  def _on_process_line(self, line: str, received_s: float) -> None:
    parsed = parse_process_line(line)
    with self._lock:
      if parsed is None:
        self.process_bad_lines += 1
      else:
        self.process_samples.append(ProcessSample(received_s, *parsed))


def phase_at(time_s: float, marks: Mapping[str, float]) -> str:
  """Returns the phase a time falls in, by the marks around it.

  A time belongs to the first of 'idle_start', 'idle_end', 'init_end' and
  'generate_end' that was marked at or after it: 'settle', 'idle', 'init' or
  'generate'. After the last mark it is 'after'.

  Args:
    time_s: The time.
    marks: Time of each mark on the same clock, by label; marks may be missing.
  """
  for label, phase in _PHASE_BEFORE_MARK:
    mark = marks.get(label)
    if mark is not None and time_s <= mark:
      return phase
  return PHASE_AFTER


def sample_phase(sample: Sample, marks: Mapping[str, float]) -> str:
  """Returns the phase of a sample by the time it was received.

  Args:
    sample: The device sample.
    marks: `time.monotonic()` of each mark, by label; marks may be missing.
  """
  return phase_at(sample.recv_monotonic_s, marks)


def sample_times(
    samples: Sequence[Sample],
    marks: Mapping[str, float],
    wall_marks: Mapping[str, float] | None,
) -> tuple[str, list[float], Mapping[str, float]]:
  """Chooses the clock on which samples are placed between marks.

  Args:
    samples: Device samples in arrival order.
    marks: `time.monotonic()` of each mark, by label.
    wall_marks: `time.time()` of each mark, by label; None if unknown.

  Returns:
    The clock, the time of each sample on it, and the marks on it:
    'nvidia-smi' with the timestamps nvidia-smi printed if every one of them
    parses and `wall_marks` is given, else 'receive' with the times the lines
    were read.
  """
  if wall_marks is not None and samples:
    times = []
    for sample in samples:
      epoch_s = smi_epoch_s(sample.smi_timestamp)
      if epoch_s is None:
        break
      times.append(epoch_s)
    if len(times) == len(samples):
      return CLOCK_NVIDIA_SMI, times, wall_marks
  return CLOCK_RECEIVE, [sample.recv_monotonic_s for sample in samples], marks


def summarize(
    samples: Sequence[Sample],
    process_samples: Sequence[ProcessSample],
    tracked_pids: Sequence[int],
    marks: Mapping[str, float],
    interval_ms: int,
    min_hz: float = 5.0,
    bad_lines: int = 0,
    wall_marks: Mapping[str, float] | None = None,
) -> dict[str, Any]:
  """Summarises the samples of a run.

  Args:
    samples: Device samples in arrival order.
    process_samples: Process samples in arrival order.
    tracked_pids: Processes whose memory counts as the benchmark's own.
    marks: `time.monotonic()` of 'idle_start', 'idle_end', 'init_end' and
      'generate_end'.
    interval_ms: The requested sampling interval.
    min_hz: Lowest achieved device-stream rate that counts as adequate.
    bad_lines: Number of device-stream lines that were not samples.
    wall_marks: The marks on the clock of `time.time()`. With them, and if every
      nvidia-smi timestamp parses, samples are placed by the time nvidia-smi
      took them and not by the time they were read.

  Returns:
    From the device stream: `method`, `interval_ms`, `clock` ('nvidia-smi' or
    'receive': which time placed the samples), `idle_mib` (median of the
    samples after 'idle_start' up to 'idle_end'), `peak_mib`,
    `peak_minus_idle_mib`, `peak_init_minus_idle_mib` (samples up to
    'init_end'), `peak_generate_minus_idle_mib` (samples after 'init_end' up
    to 'generate_end'), `idle_utilization_pct_max` (highest utilization of
    the idle samples), `n_samples`, `achieved_hz` and `max_gap_ms` (on
    `clock`), `max_recv_gap_ms` (longest time between two lines being read),
    `rate_ok` and `bad_lines`. Samples up to 'idle_start' (the GPU had not
    settled) count for no peak and no baseline. With fewer than 2 device
    samples `method` is 'unavailable', `rate_ok` is false and the
    measurements are None. A measurement whose samples or marks are missing
    is None.

    From the process stream: `tracked_pids`, `process_peak_mib` (highest
    summed memory of the tracked processes at one timestamp),
    `others_min_mib` and `others_max_mib` (summed memory of all other
    processes, per timestamp) and `process_n_samples`. They are None when the
    stream gave nothing; `process_peak_mib` is also None when no tracked
    process ever appeared.
  """
  summary: dict[str, Any] = {
      'method': METHOD_UNAVAILABLE,
      'interval_ms': interval_ms,
      'clock': None,
      'idle_mib': None,
      'peak_mib': None,
      'peak_minus_idle_mib': None,
      'peak_init_minus_idle_mib': None,
      'peak_generate_minus_idle_mib': None,
      'idle_utilization_pct_max': None,
      'n_samples': len(samples),
      'achieved_hz': None,
      'max_gap_ms': None,
      'max_recv_gap_ms': None,
      'rate_ok': False,
      'bad_lines': bad_lines,
  }
  summary.update(_summarize_processes(process_samples, tracked_pids))
  if len(samples) < 2:
    return summary
  clock, times, clock_marks = sample_times(samples, marks, wall_marks)
  by_phase: dict[str, list[Sample]] = {
      PHASE_SETTLE: [],
      PHASE_IDLE: [],
      PHASE_INIT: [],
      PHASE_GENERATE: [],
      PHASE_AFTER: [],
  }
  for sample, time_s in zip(samples, times):
    by_phase[phase_at(time_s, clock_marks)].append(sample)
  duration_s = times[-1] - times[0]
  achieved_hz = (len(samples) - 1) / duration_s if duration_s > 0 else 0.0
  receive_times = [sample.recv_monotonic_s for sample in samples]
  idle = by_phase[PHASE_IDLE] if MARK_IDLE_END in clock_marks else []
  idle_mib = (
      statistics.median(sample.memory_used_mib for sample in idle)
      if idle
      else None
  )
  idle_utilization = [
      sample.utilization_pct
      for sample in idle
      if sample.utilization_pct is not None
  ]
  init = [
      sample.memory_used_mib
      for sample in by_phase[PHASE_IDLE] + by_phase[PHASE_INIT]
  ]
  generate = [sample.memory_used_mib for sample in by_phase[PHASE_GENERATE]]
  settled = []
  for phase, phase_samples in by_phase.items():
    if phase != PHASE_SETTLE:
      for sample in phase_samples:
        settled.append(sample.memory_used_mib)
  summary.update({
      'method': METHOD_NVIDIA_SMI,
      'clock': clock,
      'idle_mib': idle_mib,
      'peak_mib': max(settled) if settled else None,
      'idle_utilization_pct_max': (
          max(idle_utilization) if idle_utilization else None
      ),
      'achieved_hz': achieved_hz,
      'max_gap_ms': _max_gap_ms(times),
      'max_recv_gap_ms': _max_gap_ms(receive_times),
      'rate_ok': achieved_hz >= min_hz,
  })
  if idle_mib is not None and summary['peak_mib'] is not None:
    summary['peak_minus_idle_mib'] = summary['peak_mib'] - idle_mib
    if MARK_INIT_END in clock_marks and init:
      summary['peak_init_minus_idle_mib'] = max(init) - idle_mib
    if (
        MARK_INIT_END in clock_marks
        and MARK_GENERATE_END in clock_marks
        and generate
    ):
      summary['peak_generate_minus_idle_mib'] = max(generate) - idle_mib
  return summary


def write_csv(
    path: str,
    samples: Sequence[Sample],
    marks: Mapping[str, float],
    wall_marks: Mapping[str, float] | None = None,
) -> None:
  """Writes one row per device sample, with its phase.

  Args:
    path: The CSV file to write.
    samples: Device samples in arrival order.
    marks: `time.monotonic()` of each mark, by label.
    wall_marks: `time.time()` of each mark; see `summarize`. The phases are the
      ones `summarize` uses for the same arguments.
  """
  _, times, clock_marks = sample_times(samples, marks, wall_marks)
  with open(path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(CSV_COLUMNS)
    for sample, time_s in zip(samples, times):
      writer.writerow([
          repr(sample.recv_monotonic_s),
          sample.smi_timestamp,
          sample.memory_used_mib,
          '' if sample.utilization_pct is None else sample.utilization_pct,
          phase_at(time_s, clock_marks),
      ])


def write_process_csv(
    path: str, process_samples: Sequence[ProcessSample]
) -> None:
  """Writes one row per process sample.

  Args:
    path: The CSV file to write.
    process_samples: Process samples in arrival order.
  """
  with open(path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(PROCESS_CSV_COLUMNS)
    for sample in process_samples:
      writer.writerow([
          repr(sample.recv_monotonic_s),
          sample.smi_timestamp,
          sample.pid,
          sample.used_memory_mib,
      ])


def query_gpu(
    gpu_index: int, command: Sequence[str] | None = None
) -> dict[str, Any]:
  """Asks nvidia-smi for the state of one GPU.

  Args:
    gpu_index: Index of the GPU, as in `nvidia-smi -i`.
    command: argv prefix that runs nvidia-smi; None means `nvidia-smi`.

  Returns:
    `name`, `driver_version`, `memory_total_mib`, `memory_used_mib`,
    `utilization_gpu_pct` and `temperature_c`. A value nvidia-smi does not
    report is None; if nvidia-smi cannot be run, all are None.
  """
  result: dict[str, Any] = {
      'name': None,
      'driver_version': None,
      'memory_total_mib': None,
      'memory_used_mib': None,
      'utilization_gpu_pct': None,
      'temperature_c': None,
  }
  lines = _run_query(
      command, f'--query-gpu={",".join(_GPU_QUERY_FIELDS)}', gpu_index
  )
  if not lines:
    return result
  fields = [field.strip() for field in lines[0].split(',')]
  if len(fields) != len(_GPU_QUERY_FIELDS):
    logging.warning('unexpected nvidia-smi GPU line: %r', lines[0])
    return result
  result['name'] = fields[0] or None
  result['driver_version'] = fields[1] or None
  result['memory_total_mib'] = _int_or_none(fields[2])
  result['memory_used_mib'] = _int_or_none(fields[3])
  result['utilization_gpu_pct'] = _int_or_none(fields[4])
  result['temperature_c'] = _int_or_none(fields[5])
  return result


def query_compute_apps(
    gpu_index: int, command: Sequence[str] | None = None
) -> list[dict[str, Any]]:
  """Lists the compute processes nvidia-smi reports on one GPU.

  Args:
    gpu_index: Index of the GPU, as in `nvidia-smi -i`.
    command: argv prefix that runs nvidia-smi; None means `nvidia-smi`.

  Returns:
    One `{pid, process_name, used_memory_mib}` per process; empty if there is
    none or nvidia-smi cannot be run.
  """
  apps = []
  for line in _run_query(
      command,
      f'--query-compute-apps={",".join(_COMPUTE_APP_QUERY_FIELDS)}',
      gpu_index,
  ):
    fields = [field.strip() for field in line.split(',')]
    if len(fields) != len(_COMPUTE_APP_QUERY_FIELDS):
      logging.warning('unexpected nvidia-smi compute-app line: %r', line)
      continue
    apps.append({
        'pid': _int_or_none(fields[0]),
        'process_name': fields[1],
        'used_memory_mib': _int_or_none(fields[2]),
    })
  return apps


def _read_lines(
    process: 'subprocess.Popen[str]', on_line: Callable[[str, float], None]
) -> None:
  """Feeds every output line of a child to `on_line` with its arrival time."""
  stdout = process.stdout
  if stdout is None:
    return
  try:
    for line in stdout:
      on_line(line, time.monotonic())
  except ValueError:
    # stop() closed the pipe while this thread was reading it.
    pass


def _max_gap_ms(times: Sequence[float]) -> float:
  """Longest distance between two neighbouring times, in milliseconds."""
  return max(
      (later - earlier) * 1000.0 for earlier, later in zip(times, times[1:])
  )


def _summarize_processes(
    process_samples: Sequence[ProcessSample], tracked_pids: Sequence[int]
) -> dict[str, Any]:
  """Returns the process-stream part of the summary."""
  summary: dict[str, Any] = {
      'tracked_pids': sorted(tracked_pids),
      'process_peak_mib': None,
      'others_min_mib': None,
      'others_max_mib': None,
      'process_n_samples': len(process_samples),
  }
  if not process_samples:
    return summary
  tracked = set(tracked_pids)
  # nvidia-smi prints the same timestamp on all rows of one sampling tick.
  tracked_by_tick: dict[str, int] = {}
  others_by_tick: dict[str, int] = {}
  for sample in process_samples:
    tick = sample.smi_timestamp
    others_by_tick.setdefault(tick, 0)
    if sample.pid in tracked:
      tracked_by_tick[tick] = (
          tracked_by_tick.get(tick, 0) + sample.used_memory_mib
      )
    else:
      others_by_tick[tick] += sample.used_memory_mib
  if tracked_by_tick:
    summary['process_peak_mib'] = max(tracked_by_tick.values())
  summary['others_min_mib'] = min(others_by_tick.values())
  summary['others_max_mib'] = max(others_by_tick.values())
  return summary


def _run_query(
    command: Sequence[str] | None, query: str, gpu_index: int
) -> list[str]:
  """Runs one nvidia-smi query; returns its non-empty output lines."""
  argv = list(command or _DEFAULT_COMMAND) + [
      query,
      '--format=csv,noheader,nounits',
      '-i',
      str(gpu_index),
  ]
  try:
    completed = subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=_QUERY_TIMEOUT_S,
        check=False,
    )
  except (OSError, subprocess.TimeoutExpired) as e:
    logging.warning('cannot run %s: %s', argv, e)
    return []
  if completed.returncode != 0:
    logging.warning(
        '%s exited with status %d: %s',
        argv,
        completed.returncode,
        completed.stderr.strip(),
    )
    return []
  return [line for line in completed.stdout.splitlines() if line.strip()]


def _int_or_none(text: str) -> int | None:
  return int(text) if text.isdecimal() else None
