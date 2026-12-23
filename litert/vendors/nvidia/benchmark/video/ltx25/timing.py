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
"""Stage timing and statistics of the LTX-2.5 benchmark (stdlib only).

One clip runs a sequence of blocks (prompt_encoder, diffusion stage(s),
optional upsampler, video_decoder, audio_decoder). At every border the GPU is
synchronised before the clock is read. Inside a block call, model build
(load_ms) and disposal (unload_ms) are separated from execution using the
first lifetime context entry and last lifetime context exit.

`summarize` turns the per-clip timings of a run into the statistics of the
result file and reports any formal-protocol violations.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import statistics
import time
from typing import Any

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol

FORMAL_MIN_WARMUP = 2
FORMAL_MIN_TIMED = 5
FORMAL_BATCH = 1
FORMAL_PIPELINE = protocol.FORMAL_PIPELINE
FORMAL_STEPS = protocol.FORMAL_STEPS

VIOLATION_NUM_WARMUP = 'NUM_WARMUP_LT_2'
VIOLATION_NUM_TIMED = 'NUM_TIMED_LT_5'
VIOLATION_BATCH = 'BATCH_NOT_1'
VIOLATION_VRAM_RATE = 'VRAM_RATE_LT_5HZ'
VIOLATION_VRAM_UNAVAILABLE = 'VRAM_UNAVAILABLE'
VIOLATION_DEGENERATE_OUTPUT = 'DEGENERATE_OUTPUT'
VIOLATION_PIPELINE_NOT_ONE_STAGE = 'PIPELINE_NOT_ONE_STAGE'

BLOCK_PROMPT_ENCODER = 'prompt_encoder'
BLOCK_STAGE = 'stage'
BLOCK_UPSAMPLER = 'upsampler'
BLOCK_VIDEO_DECODER = 'video_decoder'
BLOCK_AUDIO_DECODER = 'audio_decoder'

_MS_PER_S = 1000.0


class ProtocolError(Exception):
  """The timing borders of a clip were not reported in the expected order."""


def _no_sync() -> None:
  """Default `sync`: there is no device to wait for."""


@dataclasses.dataclass(frozen=True)
class BlockTiming:
  """Timings of one block (summed across calls when invoked more than once).

  Attributes:
    wall_ms: Milliseconds from the entry to the exit of the block call.
    load_ms: Milliseconds from the entry of the block call until the first
      model build completed. 0.0 when no model build was reported.
    exec_ms: Milliseconds of execution, which is `wall_ms` without `load_ms`
      and `unload_ms`.
    unload_ms: Milliseconds from the start of the last model disposal to the
      exit of the block call. 0.0 when no disposal was reported.
  """

  wall_ms: float
  load_ms: float
  exec_ms: float
  unload_ms: float

  def as_dict(self) -> dict[str, float]:
    """Returns the four timings keyed by field name."""
    return {
        'wall_ms': self.wall_ms,
        'load_ms': self.load_ms,
        'exec_ms': self.exec_ms,
        'unload_ms': self.unload_ms,
    }


@dataclasses.dataclass(frozen=True)
class ClipTiming:
  """Per-stage timings of one clip, in milliseconds.

  Attributes:
    text_encode_ms: Execution time of the prompt encoder block.
    denoise_step_ms: Duration of every denoise step, in step order.
    denoise_ms: Time spent inside the denoising loop.
    upscale_ms: Execution time of the upsampler block. None when the clip
      ran no upsampler block.
    video_vae_decode_ms: Execution time of the video decoder block.
    audio_vae_decode_ms: Execution time of the audio decoder block.
    exec_ms: Sum of the five stage times above.
    load_ms: Model build time summed over all blocks.
    unload_ms: Model disposal time summed over all blocks.
    other_ms: Part of `total_ms` that is neither execution, load nor unload.
    total_ms: Time from `begin()` to `end()` of the clip.
    stages: `BlockTiming.as_dict()` of every block, keyed by block name.
    torch_stage_peaks_mib: Peak memory of every block in MiB, keyed by block
      name, where a value is None when the peak could not be read. None when
      no peak was recorded for the clip.
  """

  text_encode_ms: float
  denoise_step_ms: tuple[float, ...]
  denoise_ms: float
  upscale_ms: float | None
  video_vae_decode_ms: float
  audio_vae_decode_ms: float
  exec_ms: float
  load_ms: float
  unload_ms: float
  other_ms: float
  total_ms: float
  stages: Mapping[str, dict[str, float]]
  torch_stage_peaks_mib: Mapping[str, float | None] | None = None


class StageRecorder:
  """Records borders, block lifetimes and denoise steps of one clip.

  Order enforced per clip:
    `begin()` -> sequential `block_begin(name)` / `block_end(name)` calls
    (inside which `lifetime_enter()` / `lifetime_exit_begin()` and
    `denoise_loop_begin()` / `denoise_step_begin()` / `denoise_loop_end()`
    may run) -> `end()`.
  """

  def __init__(
      self,
      steps: int,
      clock: Callable[[], float] = time.perf_counter,
      sync: Callable[[], None] = _no_sync,
      reset_peak_fn: Callable[[], None] | None = None,
      read_peak_mib_fn: Callable[[], float | None] | None = None,
  ):
    """Initializes the recorder of one clip.

    Args:
      steps: Number of denoise steps that the clip must report.
      clock: Returns the current time in seconds.
      sync: Waits for the device. It runs before every read of `clock`.
      reset_peak_fn: Resets the peak memory counter. It runs when a block
        begins. None skips the reset.
      read_peak_mib_fn: Returns the peak memory in MiB since the last reset,
        or None when the peak is unknown. It runs when a block ends. None
        records no peak memory.

    Raises:
      ValueError: If `steps` is less than 1.
    """
    if steps < 1:
      raise ValueError(f'steps must be >= 1, got {steps}')
    self._steps = steps
    self._clock = clock
    self._sync = sync
    self._reset_peak_fn = reset_peak_fn
    self._read_peak_mib_fn = read_peak_mib_fn

    self._begin_s: float | None = None
    self._ended = False

    self._active_block: str | None = None
    self._block_begin_s: float | None = None
    self._block_first_enter_s: float | None = None
    self._block_last_exit_begin_s: float | None = None

    self._loop_begin_s: float | None = None
    self._loop_step_starts_s: list[float] = []
    self._denoise_step_ms: list[float] = []
    self._denoise_ms = 0.0

    self._blocks: dict[str, BlockTiming] = {}
    self._stage_peaks_mib: dict[str, float | None] = {}

  def begin(self) -> None:
    """Marks the start of the clip."""
    if self._ended or self._begin_s is not None:
      raise ProtocolError('begin() called twice or after end()')
    self._begin_s = self._read_clock()

  def block_begin(self, name: str) -> None:
    """Marks the entry of a pipeline block call."""
    if self._ended or self._begin_s is None:
      raise ProtocolError(f'block_begin({name!r}) outside begin() .. end()')
    if self._active_block is not None:
      raise ProtocolError(
          f'block_begin({name!r}) while block {self._active_block!r} is active'
      )
    if self._reset_peak_fn is not None:
      self._reset_peak_fn()
    self._active_block = name
    self._block_begin_s = self._read_clock()
    self._block_first_enter_s = None
    self._block_last_exit_begin_s = None

  def lifetime_enter(self) -> None:
    """Marks completion of a model build inside the active block."""
    if self._ended or self._begin_s is None:
      raise ProtocolError('lifetime_enter() outside begin() .. end()')
    if self._active_block is None:
      return
    now = self._read_clock()
    if self._block_first_enter_s is None:
      self._block_first_enter_s = now

  def lifetime_exit_begin(self) -> None:
    """Marks the start of model disposal inside the active block."""
    if self._ended or self._begin_s is None:
      raise ProtocolError('lifetime_exit_begin() outside begin() .. end()')
    if self._active_block is None:
      return
    self._block_last_exit_begin_s = self._read_clock()

  def denoise_loop_begin(self) -> None:
    """Marks the start of one denoising loop invocation."""
    if self._ended or self._begin_s is None:
      raise ProtocolError('denoise_loop_begin() outside begin() .. end()')
    if self._loop_begin_s is not None:
      raise ProtocolError('denoise_loop_begin() called while a loop is active')
    self._loop_begin_s = self._read_clock()
    self._loop_step_starts_s = []

  def denoise_step_begin(self) -> None:
    """Marks the start of one denoising step (denoiser invocation)."""
    if self._ended or self._begin_s is None:
      raise ProtocolError('denoise_step_begin() outside begin() .. end()')
    if self._loop_begin_s is None:
      raise ProtocolError('denoise_step_begin() before denoise_loop_begin()')
    if (
        len(self._denoise_step_ms) + len(self._loop_step_starts_s)
        >= self._steps
    ):
      raise ProtocolError(
          f'more than the expected {self._steps} denoise steps were reported'
      )
    self._loop_step_starts_s.append(self._read_clock())

  def denoise_loop_end(self) -> None:
    """Marks the end of the active denoising loop invocation."""
    if self._ended or self._begin_s is None:
      raise ProtocolError('denoise_loop_end() outside begin() .. end()')
    if self._loop_begin_s is None:
      raise ProtocolError('denoise_loop_end() before denoise_loop_begin()')
    end_s = self._read_clock()
    self._denoise_ms += (end_s - self._loop_begin_s) * _MS_PER_S
    if self._loop_step_starts_s:
      borders = self._loop_step_starts_s + [end_s]
      for earlier, later in zip(borders, borders[1:]):
        self._denoise_step_ms.append((later - earlier) * _MS_PER_S)
    self._loop_begin_s = None
    self._loop_step_starts_s = []

  def block_end(self, name: str) -> None:
    """Marks the exit of the active pipeline block call."""
    if self._ended or self._begin_s is None:
      raise ProtocolError(f'block_end({name!r}) outside begin() .. end()')
    if self._active_block != name:
      raise ProtocolError(
          f'block_end({name!r}) does not match active block'
          f' {self._active_block!r}'
      )
    if self._loop_begin_s is not None:
      raise ProtocolError(
          f'block_end({name!r}) while a denoise loop is still active'
      )
    end_s = self._read_clock()
    assert self._block_begin_s is not None
    wall_ms = (end_s - self._block_begin_s) * _MS_PER_S
    if (
        self._block_first_enter_s is not None
        and self._block_last_exit_begin_s is not None
    ):
      load_ms = (self._block_first_enter_s - self._block_begin_s) * _MS_PER_S
      exec_ms = (
          self._block_last_exit_begin_s - self._block_first_enter_s
      ) * _MS_PER_S
      unload_ms = (end_s - self._block_last_exit_begin_s) * _MS_PER_S
    elif self._block_first_enter_s is not None:
      load_ms = (self._block_first_enter_s - self._block_begin_s) * _MS_PER_S
      exec_ms = (end_s - self._block_first_enter_s) * _MS_PER_S
      unload_ms = 0.0
    else:
      load_ms = 0.0
      exec_ms = wall_ms
      unload_ms = 0.0

    prev = self._blocks.get(name)
    if prev is None:
      self._blocks[name] = BlockTiming(
          wall_ms=wall_ms,
          load_ms=load_ms,
          exec_ms=exec_ms,
          unload_ms=unload_ms,
      )
    else:
      self._blocks[name] = BlockTiming(
          wall_ms=prev.wall_ms + wall_ms,
          load_ms=prev.load_ms + load_ms,
          exec_ms=prev.exec_ms + exec_ms,
          unload_ms=prev.unload_ms + unload_ms,
      )

    if self._read_peak_mib_fn is not None:
      peak = self._read_peak_mib_fn()
      if peak is not None:
        prev_peak = self._stage_peaks_mib.get(name)
        self._stage_peaks_mib[name] = (
            peak if prev_peak is None else max(prev_peak, peak)
        )
      elif name not in self._stage_peaks_mib:
        self._stage_peaks_mib[name] = None

    self._active_block = None
    self._block_begin_s = None
    self._block_first_enter_s = None
    self._block_last_exit_begin_s = None

  def end(self) -> ClipTiming:
    """Marks the end of the clip and returns its stage timings."""
    if self._ended:
      raise ProtocolError('end() called twice')
    if self._begin_s is None:
      raise ProtocolError('end() before begin()')
    if self._active_block is not None:
      raise ProtocolError(
          f'end() while block {self._active_block!r} is still active'
      )
    if self._loop_begin_s is not None:
      raise ProtocolError('end() while a denoise loop is still active')
    if len(self._denoise_step_ms) != self._steps:
      raise ProtocolError(
          f'{len(self._denoise_step_ms)} denoise steps were reported, expected'
          f' {self._steps}'
      )
    for required in (
        BLOCK_PROMPT_ENCODER,
        BLOCK_STAGE,
        BLOCK_VIDEO_DECODER,
        BLOCK_AUDIO_DECODER,
    ):
      if required not in self._blocks:
        raise ProtocolError(f'end() without required block {required!r}')

    end_s = self._read_clock()
    self._ended = True
    total_ms = (end_s - self._begin_s) * _MS_PER_S

    text_encode_ms = self._blocks[BLOCK_PROMPT_ENCODER].exec_ms
    denoise_ms = self._denoise_ms
    upscale_ms = (
        self._blocks[BLOCK_UPSAMPLER].exec_ms
        if BLOCK_UPSAMPLER in self._blocks
        else None
    )
    video_vae_decode_ms = self._blocks[BLOCK_VIDEO_DECODER].exec_ms
    audio_vae_decode_ms = self._blocks[BLOCK_AUDIO_DECODER].exec_ms
    exec_ms = (
        text_encode_ms
        + denoise_ms
        + (upscale_ms or 0.0)
        + video_vae_decode_ms
        + audio_vae_decode_ms
    )
    load_ms = sum(block.load_ms for block in self._blocks.values())
    unload_ms = sum(block.unload_ms for block in self._blocks.values())
    other_ms = total_ms - exec_ms - load_ms - unload_ms
    if -1e-6 <= other_ms < 0.0:
      other_ms = 0.0

    stages = {
        name: block.as_dict() for name, block in self._blocks.items()
    }
    peaks = dict(self._stage_peaks_mib) if self._stage_peaks_mib else None
    return ClipTiming(
        text_encode_ms=text_encode_ms,
        denoise_step_ms=tuple(self._denoise_step_ms),
        denoise_ms=denoise_ms,
        upscale_ms=upscale_ms,
        video_vae_decode_ms=video_vae_decode_ms,
        audio_vae_decode_ms=audio_vae_decode_ms,
        exec_ms=exec_ms,
        load_ms=load_ms,
        unload_ms=unload_ms,
        other_ms=other_ms,
        total_ms=total_ms,
        stages=stages,
        torch_stage_peaks_mib=peaks,
    )

  def _read_clock(self) -> float:
    self._sync()
    return self._clock()


def stats(values: Sequence[float]) -> dict[str, float | int]:
  """Returns median, mean, min, max, sample standard deviation and count."""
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


def formal_steps(pipeline: str | None = None) -> int:
  """Returns the formal step count for `pipeline`.

  Args:
    pipeline: Pipeline name, a key of `FORMAL_STEPS`. None selects
      `FORMAL_PIPELINE`.

  Raises:
    ValueError: If `pipeline` is not a known pipeline.
  """
  key = FORMAL_PIPELINE if pipeline is None else pipeline
  if key not in FORMAL_STEPS:
    raise ValueError(f'unknown pipeline {key!r}')
  return FORMAL_STEPS[key]


def steps_violation(formal: int) -> str:
  """Returns the violation name for a step count other than `formal`."""
  return f'STEPS_NOT_{formal}'


def summarize(
    clips: Sequence[Mapping[str, Any]],
    steps: int,
    batch: int,
    num_warmup: int,
    pipeline: str = FORMAL_PIPELINE,
    extra_violations: Sequence[str] = (),
) -> dict[str, Any]:
  """Summarises the timed clips of a run and checks formal protocol rules."""
  timed = [clip for clip in clips if clip['kind'] == 'timed']
  violations: list[str] = []
  if num_warmup < FORMAL_MIN_WARMUP:
    violations.append(VIOLATION_NUM_WARMUP)
  if len(timed) < FORMAL_MIN_TIMED:
    violations.append(VIOLATION_NUM_TIMED)
  if pipeline != FORMAL_PIPELINE:
    violations.append(VIOLATION_PIPELINE_NOT_ONE_STAGE)
  expected_steps = FORMAL_STEPS.get(pipeline, FORMAL_STEPS[FORMAL_PIPELINE])
  if steps != expected_steps:
    violations.append(steps_violation(expected_steps))
  if batch != FORMAL_BATCH:
    violations.append(VIOLATION_BATCH)
  violations.extend(extra_violations)

  summary: dict[str, Any] = {
      'formal': not violations,
      'violations': violations,
      'n_timed': len(timed),
      'e2e_ms': None,
      'exec_ms': None,
      'load_ms': None,
      'unload_ms': None,
      'text_encode_ms': None,
      'denoise_step_ms': None,
      'denoise_ms': None,
      'video_vae_decode_ms': None,
      'audio_vae_decode_ms': None,
  }
  if timed:
    summary['e2e_ms'] = stats([clip['total_ms'] for clip in timed])
    summary['exec_ms'] = _optional_stats(timed, 'exec_ms')
    summary['load_ms'] = _optional_stats(timed, 'load_ms')
    summary['unload_ms'] = _optional_stats(timed, 'unload_ms')
    summary['text_encode_ms'] = _optional_stats(timed, 'text_encode_ms')
    step_means = [
        statistics.fmean(clip['denoise_step_ms'])
        for clip in timed
        if clip.get('denoise_step_ms')
    ]
    if step_means:
      summary['denoise_step_ms'] = stats(step_means)
    summary['denoise_ms'] = _optional_stats(timed, 'denoise_ms')
    summary['video_vae_decode_ms'] = _optional_stats(
        timed, 'video_vae_decode_ms'
    )
    summary['audio_vae_decode_ms'] = _optional_stats(
        timed, 'audio_vae_decode_ms'
    )
  return summary


def _optional_stats(
    clips: Sequence[Mapping[str, Any]], key: str
) -> dict[str, float | int] | None:
  values = [clip[key] for clip in clips if clip.get(key) is not None]
  return stats(values) if values else None
