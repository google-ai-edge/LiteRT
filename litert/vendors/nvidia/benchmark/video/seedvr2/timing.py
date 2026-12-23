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
"""Stage timing and statistics of the SeedVR2 benchmark (stdlib only).

One clip has three stages, separated by borders at which the GPU is
synchronised before the clock is read:

  begin       b0  just before the input clip is handed to the VAE encoder
  vae_encode  b1  the scaled latent of the clip is ready
  dit         b2  the transformer ran and the Euler endpoint is computed
  vae_decode  b3  the decoded frames are ready, still as floating point

  vae_encode_ms = b1 - b0
  dit_ms        = b2 - b1
  vae_decode_ms = b3 - b2
  total_ms      = b3 - b0

Converting the frames to 8 bits and writing files happen after `b3` and are
not part of `total_ms`.

`summarize` turns the per-clip timings of a run into the statistics of the
result file and says whether the run followed the formal protocol.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
import statistics
import time
from typing import Any

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol

# The stages of a clip, in the order of their closing borders.
STAGES = ('vae_encode', 'dit', 'vae_decode')
# Keys of the stage durations in a clip record and in the summary.
STAGE_KEYS = tuple(f'{stage}_ms' for stage in STAGES)
# Name `on_border` is called with for the opening border of a clip.
BORDER_BEGIN = 'begin'

FORMAL_MIN_WARMUP = 2
FORMAL_MIN_TIMED = 5
FORMAL_STEPS = protocol.FORMAL_STEPS
FORMAL_BATCH = 1

VIOLATION_NUM_WARMUP = 'NUM_WARMUP_LT_2'
VIOLATION_NUM_TIMED = 'NUM_TIMED_LT_5'
VIOLATION_STEPS = f'STEPS_NOT_{FORMAL_STEPS}'
VIOLATION_BATCH = 'BATCH_NOT_1'
# Appended by the callers of `summarize`, which know about VRAM, the output
# and the settings of the model.
VIOLATION_VRAM_RATE = 'VRAM_RATE_LT_5HZ'
VIOLATION_VRAM_UNAVAILABLE = 'VRAM_UNAVAILABLE'
VIOLATION_DEGENERATE_OUTPUT = 'DEGENERATE_OUTPUT'
VIOLATION_COLOR_FIX = 'COLOR_FIX_ON'

_MS_PER_S = 1000.0


class ProtocolError(Exception):
  """The stage borders of a clip were not reported in the expected order."""


@dataclasses.dataclass(frozen=True)
class ClipTiming:
  """Stage durations of one clip, in milliseconds.

  Attributes:
    vae_encode_ms: From the input tensor on the host to the scaled latent,
      excluding any time subtracted with `exclude()`.
    dit_ms: Noise and condition assembly, the transformer, the Euler endpoint,
      excluding any time subtracted with `exclude()`.
    vae_decode_ms: From the latent to the decoded frames in `[-1, 1]`,
      excluding any time subtracted with `exclude()`.
    total_ms: Compute-only end-to-end duration (the sum of the three stages up
      to rounding).
    wall_ms: Last border minus first border (compute plus excluded offload).
  """

  vae_encode_ms: float
  dit_ms: float
  vae_decode_ms: float
  total_ms: float
  wall_ms: float

  def as_dict(self) -> dict[str, float]:
    """Returns the durations under their clip record keys."""
    return dataclasses.asdict(self)


def _no_sync() -> None:
  """Default `sync`: there is no device to wait for."""


class StageRecorder:
  """Records the stage borders of one clip.

  A recorder serves one clip: `begin`, then `mark` once per stage in the
  order of `STAGES`, then `end`.
  """

  def __init__(
      self,
      clock: Callable[[], float] = time.perf_counter,
      sync: Callable[[], None] = _no_sync,
      on_border: Callable[[str], None] | None = None,
  ):
    """Initializes the instance.

    Args:
      clock: Returns the current time in seconds.
      sync: Blocks until the device has finished its queued work; called once at
        every border, before the clock is read.
      on_border: Called at every border after the clock was read, with 'begin'
        or the name of the stage the border closes; what it does counts towards
        the next stage.
    """
    self._clock = clock
    self._sync = sync
    self._on_border = on_border
    self._borders_s: list[float] = []
    self._excluded_s: list[float] = [0.0] * len(STAGES)
    self._ended = False

  @property
  def clock(self) -> Callable[[], float]:
    """The clock function of this recorder."""
    return self._clock

  @property
  def sync(self) -> Callable[[], None]:
    """The device synchronisation function of this recorder."""
    return self._sync

  @property
  def next_stage(self) -> str | None:
    """The stage whose closing border is expected next, or None."""
    marked = len(self._borders_s) - 1
    if self._ended or marked < 0 or marked >= len(STAGES):
      return None
    return STAGES[marked]

  def begin(self) -> None:
    """Marks the start of the clip."""
    if self._ended or self._borders_s:
      raise ProtocolError('begin() called twice or after end()')
    self._read_clock(BORDER_BEGIN)

  def exclude(self, seconds: float) -> None:
    """Subtracts non-compute time from the currently open stage.

    Args:
      seconds: Non-negative finite duration in seconds to exclude from the open
        stage (for example, device-to-host / host-to-device model moves).

    Raises:
      ProtocolError: If called before `begin()`, after all stages are marked,
        or after `end()`.
      ValueError: If `seconds` is negative, a bool, or non-finite.
    """
    if self.next_stage is None:
      raise ProtocolError('exclude() called outside an open stage')
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or seconds < 0.0
    ):
      raise ValueError(
          f'exclude() expects a finite duration >= 0, got {seconds!r}'
      )
    self._excluded_s[len(self._borders_s) - 1] += float(seconds)

  def mark(self, stage: str) -> float:
    """Marks the border that closes a stage and returns its compute duration.

    Args:
      stage: 'vae_encode', 'dit' or 'vae_decode'.

    Returns:
      The compute duration of `stage` in seconds:
      `(border - previous border) - excluded`.

    Raises:
      ProtocolError: If the stage is not the next one of `STAGES`, the call is
        outside `begin` .. `end`, or excluded time exceeds the stage elapsed
        time.
    """
    if self._ended or not self._borders_s:
      raise ProtocolError(f'mark({stage!r}) outside begin() .. end()')
    expected = self.next_stage
    if stage != expected:
      raise ProtocolError(
          f'mark({stage!r}) when the next border is'
          f' {expected if expected else "end()"}'
      )
    self._read_clock(stage)
    stage_index = len(self._borders_s) - 2
    elapsed_s = self._borders_s[-1] - self._borders_s[-2]
    duration_s = elapsed_s - self._excluded_s[stage_index]
    if duration_s < -1e-9:
      raise ProtocolError(
          f'stage {stage!r} excluded {self._excluded_s[stage_index]!r} s,'
          f' exceeding elapsed {elapsed_s!r} s'
      )
    return max(0.0, duration_s)

  def end(self) -> ClipTiming:
    """Closes the clip and returns its stage durations.

    The clock is not read: the last border is the one of `vae_decode`.

    Returns:
      A `ClipTiming` with the stage durations, compute total and wall time.

    Raises:
      ProtocolError: Unless there was one `begin` and one `mark` per stage,
        and `end` was not called before.
    """
    if self._ended:
      raise ProtocolError('end() called twice')
    if not self._borders_s:
      raise ProtocolError('end() before begin()')
    if len(self._borders_s) != len(STAGES) + 1:
      raise ProtocolError(f'end() before mark({self.next_stage!r})')
    self._ended = True
    borders = self._borders_s
    durations = [
        max(0.0, (later - earlier) - excluded) * _MS_PER_S
        for earlier, later, excluded in zip(
            borders, borders[1:], self._excluded_s
        )
    ]
    wall_s = borders[-1] - borders[0]
    total_s = max(0.0, wall_s - sum(self._excluded_s))
    return ClipTiming(
        vae_encode_ms=durations[0],
        dit_ms=durations[1],
        vae_decode_ms=durations[2],
        total_ms=total_s * _MS_PER_S,
        wall_ms=wall_s * _MS_PER_S,
    )

  def _read_clock(self, border: str) -> None:
    self._sync()
    self._borders_s.append(self._clock())
    if self._on_border is not None:
      self._on_border(border)


def stats(values: Sequence[float]) -> dict[str, float | int]:
  """Returns median, mean, min, max, sample standard deviation and count.

  Args:
    values: At least one number.

  Returns:
    Keys `median`, `mean`, `min`, `max`, `stdev` (0.0 for one value) and `n`.

  Raises:
    ValueError: If `values` is empty.
  """
  if not values:
    raise ValueError('stats() needs at least one value')
  return {
      'median': statistics.median(values),
      'mean': statistics.fmean(values),
      'min': min(values),
      'max': max(values),
      'stdev': statistics.stdev(values) if len(values) > 1 else 0.0,
      'n': len(values),
  }


def summarize(
    clips: Sequence[Mapping[str, Any]],
    steps: int,
    batch: int,
    num_warmup: int,
    extra_violations: Sequence[str] = (),
) -> dict[str, Any]:
  """Summarises the timed clips of a run.

  Args:
    clips: Clip records of the result file. Each has `kind` ('warmup' or
      'timed'), `total_ms`, `vae_encode_ms`, `dit_ms` and `vae_decode_ms`.
    steps: Denoising steps per clip.
    batch: Clips per model call.
    num_warmup: Number of warm-up clips the run was asked to make.
    extra_violations: Protocol violations found by the caller (VRAM sampling,
      degenerate output, settings of the model); appended after the ones found
      here.

  Returns:
    `n_timed`; `e2e_ms`, `vae_encode_ms`, `dit_ms` and `vae_decode_ms`, each a
    `stats` dictionary over the timed clips or None when there is none;
    `violations`; and `formal`, true only without violations.
  """
  timed = [clip for clip in clips if clip['kind'] == 'timed']
  violations = []
  if num_warmup < FORMAL_MIN_WARMUP:
    violations.append(VIOLATION_NUM_WARMUP)
  if len(timed) < FORMAL_MIN_TIMED:
    violations.append(VIOLATION_NUM_TIMED)
  if steps != FORMAL_STEPS:
    violations.append(VIOLATION_STEPS)
  if batch != FORMAL_BATCH:
    violations.append(VIOLATION_BATCH)
  violations.extend(extra_violations)
  summary: dict[str, Any] = {
      'formal': not violations,
      'violations': violations,
      'n_timed': len(timed),
      'e2e_ms': None,
  }
  for key in STAGE_KEYS:
    summary[key] = None
  summary['offload_ms'] = None
  summary['wall_ms'] = None
  if timed:
    summary['e2e_ms'] = stats([clip['total_ms'] for clip in timed])
    for key in STAGE_KEYS:
      summary[key] = stats([clip[key] for clip in timed])
    offload_values = [
        clip['offload_ms']
        for clip in timed
        if clip.get('offload_ms') is not None
    ]
    if offload_values:
      summary['offload_ms'] = stats(offload_values)
    wall_values = [
        clip['wall_ms'] for clip in timed if clip.get('wall_ms') is not None
    ]
    if wall_values:
      summary['wall_ms'] = stats(wall_values)
  return summary
