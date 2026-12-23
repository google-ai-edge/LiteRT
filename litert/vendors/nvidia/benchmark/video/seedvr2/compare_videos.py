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
"""Compares the video clips of benchmark runs: PSNR, SSIM, temporal, strips.

  compare_videos.py --ref RUN_DIR --test RUN_DIR [--test RUN_DIR]...
                    --out_dir DIR [--inputs_dir DIR] [--include_warmup]
                    [--strip_frames 5] [--thumb 256]

Clips are paired by index. Two runs are comparable only if they generated the
same thing: same model, profile (shape), step count, `vae_posterior` setting,
inputs `content_id`, and per clip the same seed and noise slice. Anything else
is an error (exit 3) that names the first difference; a failed run or a
missing, changed or unreadable clip file is an error too, never a skip.

Per frame, over 8-bit RGB `[T, H, W, 3]`:
  mse       mean squared difference
  psnr_db   10 * log10(255^2 / mse); null for identical frames
  ssim      structural similarity with a 7x7 uniform window over all fully
            contained positions, K1 = 0.01, K2 = 0.03, L = 255, sample
            variance and covariance, averaged over positions and then over
            the three channels (the defaults of
            skimage.metrics.structural_similarity with channel_axis=2 and
            data_range=255)

Temporal metrics per clip, for t = 1..T-1, on difference frames mapped to
8 bits `d[t] = ((f[t].astype(int16) - f[t-1]) + 255) // 2`:
  temporal_psnr_db[t], temporal_ssim[t] between d_ref[t] and d_test[t]
  flicker = mean(|f[t] - f[t-1]|), flicker_ratio = test / ref (null if
  ref flicker is 0 or T < 2)

Written to --out_dir:
  compare__<test config id>__vs__<ref config id>.json         one per test run
  strip__<test config id>__vs__<ref config id>__clip<iii>.png per clip
  side_by_side__clip<iii>.png   all runs together when multiple --test given

Warm-up clips are left out unless --include_warmup is given.

Exit status: 0 success, 2 usage, 3 the runs are not comparable, a file cannot
be read or decoded, or the output cannot be written.
"""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import math
import os
import statistics
import sys
from typing import Any

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib

SCHEMA = 'v2v-bench-compare/1'
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NOT_COMPARABLE = 3

SSIM_WINDOW = 7
SSIM_K1 = 0.01
SSIM_K2 = 0.03
PIXEL_RANGE = 255.0

DEFAULT_STRIP_FRAMES = 5
DEFAULT_THUMB = 256
# Minimum width of the left margin that holds the frame index of each row.
FRAME_LABEL_WIDTH = 32
INPUT_LR_TITLE = 'Input LR'

# Size of a character of Pillow's default font, for wrapping headers.
_CHARACTER_WIDTH = 6
_LINE_HEIGHT = 12
_BACKGROUND = (255, 255, 255)
_TEXT_COLOR = (0, 0, 0)
_CONFIG_KEYS = (
    'model',
    'profile',
    'frames',
    'height',
    'width',
    'lr_height',
    'lr_width',
    'steps',
)
_CLIP_KEYS = ('seed', 'noise_slice')


class NotComparableError(Exception):
  """Two runs did not generate the same clips, or an input cannot be used."""


@dataclasses.dataclass(frozen=True)
class Run:
  """A successful benchmark run and where its files are.

  Attributes:
    run_dir: The run directory.
    result_path: Its `result.json`.
    result_sha256: sha256 of that file.
    result: The validated result.
  """

  run_dir: str
  result_path: str
  result_sha256: str
  result: Mapping[str, Any]

  @property
  def config_id(self) -> str:
    """Configuration id of the run."""
    return self.result['run']['config_id']

  def clip(self, index: int) -> Mapping[str, Any] | None:
    """The record of clip `index`, or None if the run has none."""
    for clip in self.result['clips']:
      if clip['index'] == index:
        return clip
    return None


@dataclasses.dataclass(frozen=True)
class InputsBundle:
  """Verified canonical input clips used for ground-truth metrics and strips.

  Attributes:
    inputs_dir: Path of the inputs directory.
    content_id: Content id from the verified manifest.
    reference_u8_sha256: sha256 of `reference_u8.npy`.
    reference_u8: Clean ground-truth clip, uint8 `[T, H, W, 3]`.
    input_u8: Resized degraded model input clip, uint8 `[T, H, W, 3]`.
    lr_u8: Low-resolution degraded clip, uint8 `[T, lr_H, lr_W, 3]`.
  """

  inputs_dir: str
  content_id: str
  reference_u8_sha256: str
  reference_u8: np.ndarray
  input_u8: np.ndarray
  lr_u8: np.ndarray


def load_run(run_dir: str) -> Run:
  """Loads a run directory for comparison.

  Args:
    run_dir: The run directory.

  Returns:
    The validated `Run` record.

  Raises:
    NotComparableError: If the result is missing or invalid, or the run
      failed.
  """
  result_path = os.path.join(run_dir, result_lib.RESULT_NAME)
  try:
    result = result_lib.load_result(result_path)
  except (OSError, ValueError) as e:
    raise NotComparableError(f'{run_dir}: cannot use the run: {e}') from e
  if result['status'] != result_lib.STATUS_OK:
    raise NotComparableError(
        f'{run_dir}: the run failed ({result["error"]["message"]}); a failed'
        ' run is not compared'
    )
  return Run(
      run_dir=run_dir,
      result_path=os.path.abspath(result_path),
      result_sha256=protocol.sha256_file(result_path),
      result=result,
  )


def load_inputs(inputs_dir: str) -> InputsBundle:
  """Verifies an inputs directory and loads its 8-bit clips.

  Args:
    inputs_dir: Directory containing `inputs_manifest.json` and the clips.

  Returns:
    The verified `InputsBundle`.

  Raises:
    NotComparableError: If the directory fails `protocol.verify_inputs` or a
      required clip cannot be loaded.
  """
  try:
    manifest = protocol.verify_inputs(inputs_dir)
  except (OSError, ValueError) as e:
    raise NotComparableError(f'{inputs_dir}: cannot use inputs: {e}') from e
  entries = {entry['file']: entry for entry in manifest['files']}
  ref_path = protocol.file_path(inputs_dir, protocol.REFERENCE_U8_NAME)
  input_path = protocol.file_path(inputs_dir, protocol.INPUT_U8_NAME)
  lr_path = protocol.file_path(inputs_dir, protocol.LR_U8_NAME)
  reference_u8 = _load_u8_npy(ref_path, min_side=SSIM_WINDOW)
  input_u8 = _load_u8_npy(input_path, min_side=SSIM_WINDOW)
  lr_u8 = _load_u8_npy(lr_path, min_side=1)
  return InputsBundle(
      inputs_dir=os.path.abspath(inputs_dir),
      content_id=manifest['content_id'],
      reference_u8_sha256=entries[protocol.REFERENCE_U8_NAME]['sha256'],
      reference_u8=reference_u8,
      input_u8=input_u8,
      lr_u8=lr_u8,
  )


def mse(first: np.ndarray, second: np.ndarray) -> float:
  """Mean squared difference of two uint8 arrays of the same shape."""
  if first.shape != second.shape:
    raise ValueError(f'shapes differ: {first.shape} and {second.shape}')
  difference = first.astype(np.float64) - second.astype(np.float64)
  return float(np.mean(difference * difference))


def psnr_db(mean_squared_error: float) -> float | None:
  """Peak signal-to-noise ratio in dB for 8-bit frames; None if identical."""
  if mean_squared_error == 0:
    return None
  return 10.0 * math.log10(PIXEL_RANGE * PIXEL_RANGE / mean_squared_error)


def ssim(first: np.ndarray, second: np.ndarray) -> float:
  """Structural similarity of two `(height, width, 3)` uint8 arrays.

  Args:
    first: One frame.
    second: The other frame, of the same shape.

  Returns:
    The mean over the three channels of the mean SSIM over all 7x7 windows
    that lie fully inside the frame.

  Raises:
    ValueError: If the shapes differ or a side is shorter than the window.
  """
  if first.shape != second.shape:
    raise ValueError(f'shapes differ: {first.shape} and {second.shape}')
  if first.ndim != 3 or min(first.shape[:2]) < SSIM_WINDOW:
    raise ValueError(
        f'need (height, width, channels) with sides >= {SSIM_WINDOW}, got'
        f' {first.shape}'
    )
  window_elements = SSIM_WINDOW * SSIM_WINDOW
  # Sample (not population) variance and covariance.
  sample_factor = window_elements / (window_elements - 1.0)
  c1 = (SSIM_K1 * PIXEL_RANGE) ** 2
  c2 = (SSIM_K2 * PIXEL_RANGE) ** 2
  channel_values = []
  for channel in range(first.shape[2]):
    x = first[:, :, channel].astype(np.float64)
    y = second[:, :, channel].astype(np.float64)
    mean_x = _window_mean(x)
    mean_y = _window_mean(y)
    variance_x = sample_factor * (_window_mean(x * x) - mean_x * mean_x)
    variance_y = sample_factor * (_window_mean(y * y) - mean_y * mean_y)
    covariance = sample_factor * (_window_mean(x * y) - mean_x * mean_y)
    numerator = (2.0 * mean_x * mean_y + c1) * (2.0 * covariance + c2)
    denominator = (mean_x * mean_x + mean_y * mean_y + c1) * (
        variance_x + variance_y + c2
    )
    channel_values.append(float(np.mean(numerator / denominator)))
  return float(np.mean(channel_values))


def difference_frame(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
  """Maps the signed frame difference `current - previous` to 8 bits.

  Uses `((current.astype(int16) - previous) + 255) // 2` as uint8.

  Args:
    previous: Frame `t - 1`, uint8.
    current: Frame `t`, uint8, same shape as `previous`.

  Returns:
    The 8-bit uint8 difference frame of the same shape as `previous`.

  Raises:
    ValueError: If the shapes differ.
  """
  if previous.shape != current.shape:
    raise ValueError(f'shapes differ: {previous.shape} and {current.shape}')
  diff = current.astype(np.int16) - previous.astype(np.int16)
  return ((diff + 255) // 2).astype(np.uint8)


def clip_flicker(clip: np.ndarray) -> float | None:
  """Returns `mean(|f[t] - f[t-1]|)` over a `[T, H, W, 3]` clip, or None.

  Args:
    clip: An 8-bit clip of shape `[T, H, W, 3]`.

  Returns:
    Mean absolute frame-to-frame pixel difference, or None when `T < 2`.

  Raises:
    ValueError: If `clip` is not 4-D.
  """
  if clip.ndim != 4:
    raise ValueError(f'expected 4-D clip [T, H, W, 3], got {clip.shape}')
  if clip.shape[0] < 2:
    return None
  deltas = np.abs(clip[1:].astype(np.int16) - clip[:-1].astype(np.int16))
  return float(np.mean(deltas))


def temporal_metrics(reference: np.ndarray, test: np.ndarray) -> dict[str, Any]:
  """Computes temporal difference metrics and flicker ratio of two clips.

  Args:
    reference: Reference clip, uint8 `[T, H, W, 3]`.
    test: Test clip, uint8 `[T, H, W, 3]`, same shape as `reference`.

  Returns:
    `{"diffs": [...], "ref_flicker": ..., "test_flicker": ...,
    "flicker_ratio": ...}`. For `T == 1`, `diffs` is empty and the flicker
    fields are None; `flicker_ratio` is also None if `ref_flicker == 0`.

  Raises:
    ValueError: If the shapes differ or are not valid `[T, H, W, 3]` clips.
  """
  if reference.shape != test.shape:
    raise ValueError(f'shapes differ: {reference.shape} and {test.shape}')
  if reference.ndim != 4 or min(reference.shape[1:3]) < SSIM_WINDOW:
    raise ValueError(
        f'need (T, H, W, 3) with H, W >= {SSIM_WINDOW}, got {reference.shape}'
    )
  diffs = []
  for frame_index in range(1, reference.shape[0]):
    ref_diff = difference_frame(
        reference[frame_index - 1], reference[frame_index]
    )
    test_diff = difference_frame(test[frame_index - 1], test[frame_index])
    error = mse(ref_diff, test_diff)
    diffs.append({
        'frame': frame_index,
        'mse': error,
        'psnr_db': psnr_db(error),
        'identical': error == 0.0,
        'ssim': ssim(ref_diff, test_diff),
    })
  ref_flicker = clip_flicker(reference)
  test_flicker = clip_flicker(test)
  if ref_flicker is None or test_flicker is None or ref_flicker == 0.0:
    flicker_ratio = None
  else:
    flicker_ratio = test_flicker / ref_flicker
  return {
      'diffs': diffs,
      'ref_flicker': ref_flicker,
      'test_flicker': test_flicker,
      'flicker_ratio': flicker_ratio,
  }


def compare_clips(
    reference: np.ndarray, test: np.ndarray
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Computes per-frame and temporal metrics of one pair of clips.

  Args:
    reference: Reference clip, uint8 `[T, H, W, 3]`.
    test: Test clip, uint8 `[T, H, W, 3]`, same shape as `reference`.

  Returns:
    `(frames, temporal)`.

  Raises:
    ValueError: If the shapes differ or are not valid `[T, H, W, 3]` clips.
  """
  if reference.shape != test.shape:
    raise ValueError(f'shapes differ: {reference.shape} and {test.shape}')
  if reference.ndim != 4 or reference.shape[0] < 1:
    raise ValueError(
        f'need (T, H, W, 3) with T >= 1, got {reference.shape}'
    )
  frames = []
  for frame_index in range(reference.shape[0]):
    error = mse(reference[frame_index], test[frame_index])
    frames.append({
        'frame': frame_index,
        'mse': error,
        'psnr_db': psnr_db(error),
        'identical': error == 0.0,
        'ssim': ssim(reference[frame_index], test[frame_index]),
    })
  return frames, temporal_metrics(reference, test)


def summarize_clips(clips: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  """Summarises the compared clips of a comparison document.

  Args:
    clips: The `clips` of a compare document; at least one clip with at least
      one frame.

  Returns:
    Summary dict with `n_clips`, `n_frames`, `n_identical_frames`, `psnr_db`
    (`median`, `min`, `mean` over non-identical frames; all None if all frames
    are identical), `ssim` (`median`, `min`, `mean`), `temporal_psnr_db`
    (`median`, `min`; None if no non-identical diffs), `temporal_ssim`
    (`median`, `min`; None for 1-frame clips), `flicker_ratio` (`median`; None
    if no clip has a defined ratio), and `parity_level`.
  """
  n_frames = 0
  n_identical_frames = 0
  psnr_values: list[float] = []
  ssim_values: list[float] = []
  temporal_psnr_values: list[float] = []
  temporal_ssim_values: list[float] = []
  flicker_ratios: list[float] = []
  for clip in clips:
    for frame in clip['frames']:
      n_frames += 1
      ssim_values.append(frame['ssim'])
      if frame['identical']:
        n_identical_frames += 1
      else:
        psnr_values.append(frame['psnr_db'])
    temporal = clip['temporal']
    for diff in temporal['diffs']:
      temporal_ssim_values.append(diff['ssim'])
      if not diff['identical']:
        temporal_psnr_values.append(diff['psnr_db'])
    ratio = temporal['flicker_ratio']
    if ratio is not None:
      flicker_ratios.append(ratio)
  summary: dict[str, Any] = {
      'n_clips': len(clips),
      'n_frames': n_frames,
      'n_identical_frames': n_identical_frames,
      'psnr_db': _metric_stats(psnr_values, include_mean=True),
      'ssim': _metric_stats(ssim_values, include_mean=True),
      'temporal_psnr_db': _metric_stats(
          temporal_psnr_values, include_mean=False
      ),
      'temporal_ssim': _metric_stats(temporal_ssim_values, include_mean=False),
      'flicker_ratio': {
          'median': (
              statistics.median(flicker_ratios) if flicker_ratios else None
          ),
      },
  }
  summary['parity_level'] = protocol.parity_level(summary)
  return summary


def compare_runs(
    reference: Run,
    test: Run,
    include_warmup: bool,
    inputs: InputsBundle | None = None,
) -> dict[str, Any]:
  """Compares the clips of a test run with those of the reference run.

  Args:
    reference: The run the other is compared against.
    test: The run that is compared.
    include_warmup: Also compare the warm-up clips.
    inputs: Optional verified inputs directory for `ground_truth` metrics.

  Returns:
    The `v2v-bench-compare/1` document.

  Raises:
    NotComparableError: Naming the first difference that makes the runs not
      comparable, or the clip file that is missing, changed or unreadable.
  """
  _check_same_inputs(reference, test, inputs)
  clips = []
  ref_gt_frames: list[dict[str, Any]] = []
  test_gt_frames: list[dict[str, Any]] = []
  for reference_clip in reference.result['clips']:
    if reference_clip['kind'] != 'timed' and not include_warmup:
      continue
    index = reference_clip['index']
    test_clip = test.clip(index)
    if test_clip is None:
      raise NotComparableError(
          f'{test.run_dir}: has no clip {index}, which {reference.run_dir} has'
      )
    for key in _CLIP_KEYS:
      if reference_clip[key] != test_clip[key]:
        raise NotComparableError(
            f'clip {index}: {key} is {reference_clip[key]} in'
            f' {reference.run_dir} and {test_clip[key]} in {test.run_dir}'
        )
    first = _load_clip(reference, reference_clip)
    second = _load_clip(test, test_clip)
    if first.shape != second.shape:
      raise NotComparableError(
          f'clip {index}: the shape is {list(first.shape)} in'
          f' {reference.run_dir} and {list(second.shape)} in {test.run_dir}'
      )
    if inputs is not None and first.shape != inputs.reference_u8.shape:
      raise NotComparableError(
          f'clip {index}: the shape is {list(first.shape)}, but'
          f' {protocol.REFERENCE_U8_NAME} in {inputs.inputs_dir} has shape'
          f' {list(inputs.reference_u8.shape)}'
      )
    frames, temporal = compare_clips(first, second)
    clips.append({
        'index': index,
        'kind': reference_clip['kind'],
        'seed': reference_clip['seed'],
        'noise_slice': reference_clip['noise_slice'],
        'ref_output': reference_clip['output'],
        'test_output': test_clip['output'],
        'ref_output_sha256': reference_clip['output_sha256'],
        'test_output_sha256': test_clip['output_sha256'],
        'frames': frames,
        'temporal': temporal,
    })
    if inputs is not None:
      ref_gt_frames.extend(_frame_metrics_against(first, inputs.reference_u8))
      test_gt_frames.extend(_frame_metrics_against(second, inputs.reference_u8))
  if not clips:
    raise NotComparableError(
        f'{reference.run_dir}: no clips to compare (only warm-up clips?)'
    )
  ground_truth = None
  if inputs is not None:
    input_gt_frames = _frame_metrics_against(
        inputs.input_u8, inputs.reference_u8
    )
    ground_truth = {
        'inputs_dir': inputs.inputs_dir,
        'content_id': inputs.content_id,
        'reference_u8_sha256': inputs.reference_u8_sha256,
        'input_u8': _summarize_ground_truth_frames(
            input_gt_frames, n_clips=None
        ),
        'ref': _summarize_ground_truth_frames(
            ref_gt_frames, n_clips=len(clips)
        ),
        'test': _summarize_ground_truth_frames(
            test_gt_frames, n_clips=len(clips)
        ),
    }
  return {
      'schema': SCHEMA,
      'created_utc': result_lib.utc_now(),
      'include_warmup': include_warmup,
      'ref': _run_record(reference),
      'test': _run_record(test),
      'clips': clips,
      'summary': summarize_clips(clips),
      'ground_truth': ground_truth,
  }


def sample_frame_indices(num_frames: int, strip_frames: int) -> list[int]:
  """Returns evenly spaced frame indices, including the first and last.

  Args:
    num_frames: Total frames in the clip (`>= 1`).
    strip_frames: Desired number of sampled rows (`>= 1`).

  Raises:
    ValueError: If `num_frames < 1` or `strip_frames < 1`.
  """
  if num_frames < 1 or strip_frames < 1:
    raise ValueError(
        f'num_frames ({num_frames}) and strip_frames ({strip_frames}) must be'
        ' >= 1'
    )
  if strip_frames == 1 or num_frames == 1:
    return [0]
  if strip_frames >= num_frames:
    return list(range(num_frames))
  span = num_frames - 1
  steps = strip_frames - 1
  return [(k * span * 2 + steps) // (2 * steps) for k in range(strip_frames)]


def thumbnail_size(height: int, width: int, thumb: int) -> tuple[int, int]:
  """Returns `(cell_width, cell_height)` scaled to fit `thumb` preserving ratio.

  Args:
    height: Source frame height (`>= 1`).
    width: Source frame width (`>= 1`).
    thumb: Target length of the longer side in pixels (`>= 1`).

  Raises:
    ValueError: If any argument is `< 1`.
  """
  if height < 1 or width < 1 or thumb < 1:
    raise ValueError(
        f'height ({height}), width ({width}) and thumb ({thumb}) must be >= 1'
    )
  scale = thumb / max(height, width)
  return max(1, round(width * scale)), max(1, round(height * scale))


def strip_size(
    titles: Sequence[str],
    frame_indices: Sequence[int],
    frame_height: int,
    frame_width: int,
    thumb: int,
) -> tuple[int, int]:
  """Returns `(width, height)` in pixels of a contact strip PNG.

  Args:
    titles: Column headers, one per source.
    frame_indices: Sampled frame indices, one per row.
    frame_height: Height of the output frames.
    frame_width: Width of the output frames.
    thumb: Length of the longer thumbnail side in pixels.

  Raises:
    ValueError: If `titles` or `frame_indices` is empty.
  """
  if not titles or not frame_indices:
    raise ValueError('titles and frame_indices must be non-empty')
  cell_width, cell_height = thumbnail_size(frame_height, frame_width, thumb)
  header_height, margin_width, _ = _strip_layout(
      titles, frame_indices, cell_width
  )
  return (
      margin_width + len(titles) * cell_width,
      header_height + len(frame_indices) * cell_height,
  )


def write_strip(
    sources: Sequence[tuple[str, np.ndarray, bool]],
    frame_indices: Sequence[int],
    path: str,
    thumb: int,
) -> None:
  """Writes one contact strip PNG: one row per sampled frame, one col per src.

  Args:
    sources: Sequence of `(title, clip_array, nearest_neighbor)` tuples, where
      `clip_array` has shape `[T, H, W, 3]` uint8 and `nearest_neighbor` selects
      nearest-neighbour resizing (used for `Input LR`).
    frame_indices: Frame indices to sample, one per row.
    path: Output PNG file path.
    thumb: Length of the longer thumbnail side in pixels.

  Raises:
    ValueError: If `sources` or `frame_indices` is empty.
  """
  if not sources or not frame_indices:
    raise ValueError('sources and frame_indices must be non-empty')
  frame_height = max(clip.shape[1] for _, clip, _ in sources)
  frame_width = max(clip.shape[2] for _, clip, _ in sources)
  cell_width, cell_height = thumbnail_size(frame_height, frame_width, thumb)
  titles = [title for title, _, _ in sources]
  header_height, margin_width, headers = _strip_layout(
      titles, frame_indices, cell_width
  )
  width = margin_width + len(sources) * cell_width
  height = header_height + len(frame_indices) * cell_height
  image = Image.new('RGB', (width, height), _BACKGROUND)
  draw = ImageDraw.Draw(image)
  font = ImageFont.load_default()
  for row, frame_index in enumerate(frame_indices):
    draw.text(
        (4, header_height + row * cell_height + 2),
        _frame_label(frame_index),
        fill=_TEXT_COLOR,
        font=font,
    )
  for column, ((_, clip, nearest), lines) in enumerate(zip(sources, headers)):
    left = margin_width + column * cell_width
    for line_number, line in enumerate(lines):
      draw.text(
          (left + 2, 2 + line_number * _LINE_HEIGHT),
          line,
          fill=_TEXT_COLOR,
          font=font,
      )
    resample = (
        Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC
    )
    for row, frame_index in enumerate(frame_indices):
      thumbnail = Image.fromarray(clip[frame_index]).resize(
          (cell_width, cell_height), resample=resample
      )
      image.paste(thumbnail, (left, header_height + row * cell_height))
  image.save(path, format='PNG')


def run(args: argparse.Namespace) -> int:
  """Compares the runs named on the command line; returns the exit status."""
  reference = load_run(args.ref)
  tests = [load_run(run_dir) for run_dir in args.test]
  inputs = load_inputs(args.inputs_dir) if args.inputs_dir else None
  documents = [
      compare_runs(reference, test, args.include_warmup, inputs)
      for test in tests
  ]
  if os.path.exists(args.out_dir) and not os.path.isdir(args.out_dir):
    raise NotADirectoryError(f'--out_dir {args.out_dir} is not a directory')
  os.makedirs(args.out_dir, exist_ok=True)
  used_stems: set[str] = set()
  stems: list[str] = []
  for test, document in zip(tests, documents):
    stem = _unique_name(
        f'{test.config_id}__vs__{reference.config_id}', used_stems
    )
    stems.append(stem)
    path = os.path.join(args.out_dir, f'compare__{stem}.json')
    result_lib.write_json_atomic(path, document)
    summary = document['summary']
    print(
        f'COMPARE {path} clips={summary["n_clips"]}'
        f' frames={summary["n_frames"]}'
        f' identical={summary["n_identical_frames"]}'
        f' psnr_db_median={summary["psnr_db"]["median"]}'
        f' ssim_median={summary["ssim"]["median"]}'
        f' parity={summary["parity_level"]}'
    )
  clip_indices = [clip['index'] for clip in documents[0]['clips']]
  ref_title = protocol.strip_title(reference.result['config'])
  for clip_index in clip_indices:
    ref_record = reference.clip(clip_index)
    if ref_record is None:
      raise NotComparableError(
          f'{reference.run_dir}: has no clip {clip_index}'
      )
    ref_clip = _load_clip(reference, ref_record)
    frame_indices = sample_frame_indices(ref_clip.shape[0], args.strip_frames)
    prefix: list[tuple[str, np.ndarray, bool]] = []
    if inputs is not None:
      prefix.append((INPUT_LR_TITLE, inputs.lr_u8, True))
    prefix.append((ref_title, ref_clip, False))
    all_sources = list(prefix)
    for test, stem in zip(tests, stems):
      test_record = test.clip(clip_index)
      if test_record is None:
        raise NotComparableError(f'{test.run_dir}: has no clip {clip_index}')
      test_clip = _load_clip(test, test_record)
      test_source = (
          protocol.strip_title(test.result['config']),
          test_clip,
          False,
      )
      strip_path = os.path.join(
          args.out_dir, f'strip__{stem}__clip{clip_index:03d}.png'
      )
      write_strip(prefix + [test_source], frame_indices, strip_path, args.thumb)
      all_sources.append(test_source)
    if len(tests) > 1:
      shared_path = os.path.join(
          args.out_dir, f'side_by_side__clip{clip_index:03d}.png'
      )
      write_strip(all_sources, frame_indices, shared_path, args.thumb)
  return EXIT_OK


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('--ref', required=True, help='Reference run directory.')
  parser.add_argument(
      '--test',
      action='append',
      required=True,
      help='Run directory to compare with the reference; repeatable.',
  )
  parser.add_argument('--out_dir', required=True, help='Output directory.')
  parser.add_argument(
      '--inputs_dir',
      help=(
          'Verified inputs directory; adds Input LR strip column and'
          ' ground_truth metrics against reference_u8.npy.'
      ),
  )
  parser.add_argument(
      '--include_warmup',
      action='store_true',
      help='Also compare the warm-up clips.',
  )
  parser.add_argument(
      '--strip_frames',
      type=int,
      default=DEFAULT_STRIP_FRAMES,
      help='Sampled frames per clip contact strip.',
  )
  parser.add_argument(
      '--thumb',
      type=int,
      default=DEFAULT_THUMB,
      help='Longer thumbnail side in pixels.',
  )
  args = parser.parse_args(argv)
  if args.thumb < 16 or args.strip_frames < 1:
    parser.error('--thumb must be >= 16 and --strip_frames >= 1')
  return args


def main(argv: Sequence[str] | None = None) -> int:
  """Command-line entry point; returns the exit status."""
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  try:
    return run(args)
  except NotComparableError as e:
    print(f'compare_videos: not comparable: {e}', file=sys.stderr)
    return EXIT_NOT_COMPARABLE
  except OSError as e:
    # A file that cannot be read or an output that cannot be written.
    print(f'compare_videos: error: {e}', file=sys.stderr)
    return EXIT_NOT_COMPARABLE


def _window_mean(values: np.ndarray) -> np.ndarray:
  """Mean over every 7x7 window that lies fully inside a 2-D array."""
  windows = np.lib.stride_tricks.sliding_window_view(
      values, (SSIM_WINDOW, SSIM_WINDOW)
  )
  return windows.mean(axis=(-1, -2))


def _metric_stats(
    values: Sequence[float], include_mean: bool
) -> dict[str, float | None]:
  """Returns median/min (and optional mean) over `values`, or None entries."""
  if not values:
    stats: dict[str, float | None] = {'median': None, 'min': None}
    if include_mean:
      stats['mean'] = None
    return stats
  stats = {
      'median': statistics.median(values),
      'min': min(values),
  }
  if include_mean:
    stats['mean'] = statistics.mean(values)
  return stats


def _frame_metrics_against(
    clip: np.ndarray, ground_truth: np.ndarray
) -> list[dict[str, Any]]:
  """Computes per-frame PSNR/SSIM of `clip` against `ground_truth`."""
  frames = []
  for frame_index in range(clip.shape[0]):
    error = mse(clip[frame_index], ground_truth[frame_index])
    frames.append({
        'psnr_db': psnr_db(error),
        'identical': error == 0.0,
        'ssim': ssim(clip[frame_index], ground_truth[frame_index]),
    })
  return frames


def _summarize_ground_truth_frames(
    frames: Sequence[Mapping[str, Any]], n_clips: int | None
) -> dict[str, Any]:
  """Summarises per-frame metrics against `reference_u8.npy`."""
  psnr_values = [
      frame['psnr_db'] for frame in frames if not frame['identical']
  ]
  ssim_values = [frame['ssim'] for frame in frames]
  summary: dict[str, Any] = {}
  if n_clips is not None:
    summary['n_clips'] = n_clips
  summary.update({
      'n_frames': len(frames),
      'n_identical_frames': sum(1 for frame in frames if frame['identical']),
      'psnr_db': _metric_stats(psnr_values, include_mean=True),
      'ssim': _metric_stats(ssim_values, include_mean=True),
  })
  return summary


def _check_same_inputs(
    reference: Run, test: Run, inputs: InputsBundle | None
) -> None:
  """Raises NotComparableError unless the runs generated the same thing."""
  for key in _CONFIG_KEYS:
    first = reference.result['config'][key]
    second = test.result['config'][key]
    if first != second:
      raise NotComparableError(
          f'{key} is {first} in {reference.run_dir} and {second} in'
          f' {test.run_dir}'
      )
  ref_posterior = reference.result['config']['settings'].get('vae_posterior')
  test_posterior = test.result['config']['settings'].get('vae_posterior')
  if ref_posterior != test_posterior:
    raise NotComparableError(
        f'vae_posterior is {ref_posterior!r} in {reference.run_dir} and'
        f' {test_posterior!r} in {test.run_dir}'
    )
  ref_content = reference.result['inputs']['content_id']
  test_content = test.result['inputs']['content_id']
  if ref_content != test_content:
    raise NotComparableError(
        f'inputs content_id is {ref_content} in {reference.run_dir} and'
        f' {test_content} in {test.run_dir}'
    )
  if inputs is not None and inputs.content_id != ref_content:
    raise NotComparableError(
        f'{inputs.inputs_dir}: inputs content_id is {inputs.content_id},'
        f' expected {ref_content} from {reference.run_dir}'
    )


def _load_clip(run_: Run, clip: Mapping[str, Any]) -> np.ndarray:
  """Loads the `.npy` of a clip record as a `(T, H, W, 3)` uint8 array."""
  output = clip['output']
  if not isinstance(output, str) or not output:
    raise NotComparableError(
        f'{run_.run_dir}: clip {clip["index"]} has no output file recorded'
    )
  path = os.path.join(run_.run_dir, output)
  if not os.path.isfile(path):
    raise NotComparableError(f'{path}: the clip file is missing')
  recorded = clip['output_sha256']
  if recorded is not None and protocol.sha256_file(path) != recorded:
    raise NotComparableError(
        f'{path}: the file is not the one the run wrote (sha256 differs from'
        ' result.json)'
    )
  return _load_u8_npy(path, min_side=SSIM_WINDOW)


def _load_u8_npy(path: str, min_side: int) -> np.ndarray:
  """Loads and validates a 4-D `|u1` `[T, H, W, 3]` `.npy` clip."""
  try:
    header = protocol.read_npy_header(path)
    if header.descr != protocol.DESCR_U8:
      raise ValueError(
          f'dtype is {header.descr!r}, expected {protocol.DESCR_U8!r}'
      )
    if header.fortran_order:
      raise ValueError('fortran_order is True, expected C order')
    if (
        len(header.shape) != 4
        or header.shape[0] < 1
        or header.shape[3] != 3
        or min(header.shape[1], header.shape[2]) < min_side
    ):
      raise ValueError(
          f'shape is {list(header.shape)}, expected [T, H, W, 3] with T >= 1'
          f' and H, W >= {min_side}'
      )
    protocol.check_npy_file(path, protocol.DESCR_U8, header.shape)
    array = np.load(path, allow_pickle=False)
  except (ValueError, EOFError) as e:
    raise NotComparableError(f'{path}: cannot be decoded as a clip: {e}') from e
  return array


def _run_record(run_: Run) -> dict[str, Any]:
  return {
      'config_id': run_.config_id,
      'run_id': run_.result['run']['run_id'],
      'result_path': run_.result_path,
      'result_sha256': run_.result_sha256,
  }


def _unique_name(name: str, used: set[str]) -> str:
  """Returns `name`, with `__2`, `__3`, ... appended if already used."""
  candidate = name
  number = 1
  while candidate in used:
    number += 1
    candidate = f'{name}__{number}'
  used.add(candidate)
  return candidate


def _frame_label(frame_index: int) -> str:
  return f'f{frame_index}'


def _strip_layout(
    titles: Sequence[str], frame_indices: Sequence[int], cell_width: int
) -> tuple[int, int, list[list[str]]]:
  """Computes `(header_height, margin_width, wrapped_headers)` for a strip."""
  characters_per_line = max(1, (cell_width - 4) // _CHARACTER_WIDTH)
  headers = [_wrap(title, characters_per_line) for title in titles]
  header_height = _LINE_HEIGHT * max(len(lines) for lines in headers) + 4
  max_label_len = max(len(_frame_label(index)) for index in frame_indices)
  margin_width = max(FRAME_LABEL_WIDTH, _CHARACTER_WIDTH * max_label_len + 8)
  return header_height, margin_width, headers


def _wrap(text: str, width: int) -> list[str]:
  if not text:
    return ['']
  return [text[start : start + width] for start in range(0, len(text), width)]


if __name__ == '__main__':
  sys.exit(main())
