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
"""Phase timing and statistics of the text2image benchmark (stdlib only).

One image has three phases, separated by borders at which the GPU is
synchronised before the clock is read:

  begin          t0     just before the pipeline is called
  denoise_begin  t1     first call of the denoising transformer
  step_end       s_i    end of denoising step i
  end            t_end  just after the pipeline returned

  text_encode_ms     = t1 - t0
  denoise_step_ms[0] = s_0 - t1
  denoise_step_ms[i] = s_i - s_(i-1)
  vae_decode_ms      = t_end - s_last

`summarize` turns the per-image timings of a run into the statistics of the
result file and says whether the run followed the formal protocol.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import statistics
import time
import types
from typing import Any

FORMAL_MIN_WARMUP = 2
FORMAL_MIN_TIMED = 10
FORMAL_STEPS = 4
FORMAL_STEPS_BY_MODEL = types.MappingProxyType({'flux3-image-klein': 16})
# Models whose pipeline takes no guidance scale: `config.guidance_scale` is
# null.
MODELS_WITHOUT_GUIDANCE_SCALE = frozenset({'flux3-image-klein'})
FORMAL_BATCH = 1

VIOLATION_NUM_WARMUP = 'NUM_WARMUP_LT_2'
VIOLATION_NUM_TIMED = 'NUM_TIMED_LT_10'
VIOLATION_STEPS = 'STEPS_NOT_4'
VIOLATION_BATCH = 'BATCH_NOT_1'
# Appended by the callers of `summarize`, which know about VRAM and images.
VIOLATION_VRAM_RATE = 'VRAM_RATE_LT_5HZ'
VIOLATION_VRAM_UNAVAILABLE = 'VRAM_UNAVAILABLE'
VIOLATION_DEGENERATE_IMAGE = 'DEGENERATE_IMAGE'

_MS_PER_S = 1000.0


class ProtocolError(Exception):
  """The phase borders of an image were not reported in the expected order."""


@dataclasses.dataclass(frozen=True)
class ImageTiming:
  """Phase durations of one image, in milliseconds.

  Attributes:
    text_encode_ms: Everything before the first denoiser call: tokenising, text
      encoder, latent and timestep preparation.
    denoise_step_ms: One entry per step: transformer plus scheduler step.
    vae_decode_ms: Everything after the last step: unpacking and VAE decode.
  """

  text_encode_ms: float
  denoise_step_ms: tuple[float, ...]
  vae_decode_ms: float

  @property
  def total_ms(self) -> float:
    """Sum of the three phases."""
    return self.text_encode_ms + sum(self.denoise_step_ms) + self.vae_decode_ms


def _no_sync() -> None:
  """Default `sync`: there is no device to wait for."""


class PhaseRecorder:
  """Records the phase borders of one image.

  A recorder serves one image: `begin`, `denoise_begin` (repeat calls are
  ignored), `step_end` once per step, `end`.
  """

  def __init__(
      self,
      steps: int,
      clock: Callable[[], float] = time.perf_counter,
      sync: Callable[[], None] = _no_sync,
  ):
    """Initializes the instance.

    Args:
      steps: Number of denoising steps the image must report.
      clock: Returns the current time in seconds.
      sync: Blocks until the device has finished its queued work; called once at
        every border, before the clock is read.
    """
    if steps < 1:
      raise ValueError(f'steps must be >= 1, got {steps}')
    self._steps = steps
    self._clock = clock
    self._sync = sync
    self._begin_s: float | None = None
    self._denoise_begin_s: float | None = None
    self._step_end_s: list[float] = []
    self._ended = False

  def begin(self) -> None:
    """Marks the start of the image."""
    if self._ended or self._begin_s is not None:
      raise ProtocolError('begin() called twice or after end()')
    self._begin_s = self._read_clock()

  def denoise_begin(self) -> None:
    """Marks the first denoiser call; later calls for the image are no-ops."""
    if self._ended or self._begin_s is None:
      raise ProtocolError('denoise_begin() outside begin() .. end()')
    if self._denoise_begin_s is None:
      self._denoise_begin_s = self._read_clock()

  def step_end(self) -> None:
    """Marks the end of one denoising step."""
    if self._ended or self._begin_s is None:
      raise ProtocolError('step_end() outside begin() .. end()')
    if self._denoise_begin_s is None:
      raise ProtocolError('step_end() before denoise_begin()')
    if len(self._step_end_s) == self._steps:
      raise ProtocolError(
          f'more than the expected {self._steps} step ends were reported'
      )
    self._step_end_s.append(self._read_clock())

  def end(self) -> ImageTiming:
    """Marks the end of the image and returns its phase durations.

    Returns:
      An `ImageTiming` with the durations of the three phases.

    Raises:
      ProtocolError: Unless there was one `begin`, a `denoise_begin` and
        exactly `steps` step ends, and `end` was not called before.
    """
    if self._ended:
      raise ProtocolError('end() called twice')
    if self._begin_s is None:
      raise ProtocolError('end() before begin()')
    if self._denoise_begin_s is None:
      raise ProtocolError('end() without denoise_begin()')
    if len(self._step_end_s) != self._steps:
      raise ProtocolError(
          f'{len(self._step_end_s)} step ends were reported, expected'
          f' {self._steps}'
      )
    end_s = self._read_clock()
    self._ended = True
    borders = [self._denoise_begin_s] + self._step_end_s
    return ImageTiming(
        text_encode_ms=(self._denoise_begin_s - self._begin_s) * _MS_PER_S,
        denoise_step_ms=tuple(
            (later - earlier) * _MS_PER_S
            for earlier, later in zip(borders, borders[1:])
        ),
        vae_decode_ms=(end_s - self._step_end_s[-1]) * _MS_PER_S,
    )

  def _read_clock(self) -> float:
    self._sync()
    return self._clock()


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


def formal_steps(model: str | None) -> int:
  """Returns the denoising steps the formal protocol fixes for a model.

  Args:
    model: Model name, or None to use the default `FORMAL_STEPS`.

  Returns:
    The formal denoising step count for `model`, or `FORMAL_STEPS` (4) if
    `model` is None or has no model-specific override.
  """
  if model is None:
    return FORMAL_STEPS
  return FORMAL_STEPS_BY_MODEL.get(model, FORMAL_STEPS)


def steps_violation(formal: int) -> str:
  """Name of the violation for a step count other than `formal`."""
  return f'STEPS_NOT_{formal}'


def summarize(
    images: Sequence[Mapping[str, Any]],
    steps: int,
    batch: int,
    num_warmup: int,
    extra_violations: Sequence[str] = (),
    expected_steps: int = FORMAL_STEPS,
) -> dict[str, Any]:
  """Summarises the timed images of a run.

  Args:
    images: Image records of the result file. Each has `kind` ('warmup' or
      'timed'), `total_ms`, `text_encode_ms`, `denoise_step_ms` (list) and
      `vae_decode_ms`.
    steps: Denoising steps per image.
    batch: Images per pipeline call.
    num_warmup: Number of warm-up images the run was asked to make.
    extra_violations: Protocol violations found by the caller (VRAM sampling,
      degenerate images); appended after the ones found here.
    expected_steps: Expected denoising step count for a formal run of the model.

  Returns:
    `n_timed`; `e2e_ms`, `denoise_step_ms`, `text_encode_ms` and
    `vae_decode_ms`, each a `stats` dictionary over the timed images or None
    when there is none; `violations`; and `formal`, true only without
    violations. `denoise_step_ms` is the statistic over images of the mean
    step time of each image.
  """
  timed = [image for image in images if image['kind'] == 'timed']
  violations = []
  if num_warmup < FORMAL_MIN_WARMUP:
    violations.append(VIOLATION_NUM_WARMUP)
  if len(timed) < FORMAL_MIN_TIMED:
    violations.append(VIOLATION_NUM_TIMED)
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
      'denoise_step_ms': None,
      'text_encode_ms': None,
      'vae_decode_ms': None,
  }
  if timed:
    summary['e2e_ms'] = stats([image['total_ms'] for image in timed])
    summary['denoise_step_ms'] = stats(
        [statistics.fmean(image['denoise_step_ms']) for image in timed]
    )
    summary['text_encode_ms'] = stats(
        [image['text_encode_ms'] for image in timed]
    )
    summary['vae_decode_ms'] = stats(
        [image['vae_decode_ms'] for image in timed]
    )
  return summary
