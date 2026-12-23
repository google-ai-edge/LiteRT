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
"""Compares video and audio outputs of LTX-2.5 benchmark runs.

  compare_videos.py --ref RUN_DIR --test RUN_DIR [--test RUN_DIR]...
                    --out_dir DIR [--inputs_dir DIR] [--include_warmup]
                    [--strip_frames 5] [--thumb 256]

Clips are paired by index. Two runs must agree in model, profile, geometry,
fps, pipeline, steps, noise_contract, inputs content_id, prompts sha256, and
per-clip seed, noise_slice and prompt_index. Missing or modified PNG/WAV files,
failed runs, or mismatched audio sample rates / channel counts fail with
exit 3 (never a silent skip).

Pixel/audio agreement is only meaningful when `noise_contract == 'canonical'`.
For non-canonical contracts (`upstream`, `canonical+vae-rng`), all metrics and
plots are still written, with `comparable: false` and `parity_level: null`.

Exit status: 0 success, 2 usage, 3 not comparable / bad input / I/O failure.
"""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import itertools
import math
import os
import statistics
import sys
from typing import Any
import wave

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod

SCHEMA = 't2v-bench-compare/1'
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NOT_COMPARABLE = 3

SSIM_WINDOW = 7
SSIM_K1 = 0.01
SSIM_K2 = 0.03
PIXEL_RANGE = 255.0

STFT_N_FFT = 1024
STFT_HOP = 256
NUM_MELS = 64
LOG_MEL_FLOOR = 1e-10
_SILENCE_RMS_FLOOR = 1e-12

_CHARACTER_WIDTH = 6
_LINE_HEIGHT = 12
_LEFT_MARGIN = 52
_BACKGROUND = (255, 255, 255)
_TEXT_COLOR = (0, 0, 0)
_GRID_COLOR = (220, 220, 220)
_REF_WAVE_COLOR = (30, 100, 200)
_TEST_WAVE_COLOR = (210, 100, 20)

_CONFIG_KEYS = (
    'model',
    'pipeline',
    'profile',
    'frames',
    'height',
    'width',
    'fps',
    'steps',
    'noise_contract',
)
_CLIP_KEYS = ('seed', 'noise_slice', 'prompt_index')


class NotComparableError(Exception):
  """Two runs cannot be compared, or a run/output file is invalid."""


@dataclasses.dataclass(frozen=True)
class Run:
  """A successful benchmark run and where its files are.

  Attributes:
    run_dir: Directory of the run.
    result_path: Path of the `result.json` file of the run.
    result_sha256: sha256 of the `result.json` file.
    result: Parsed content of `result.json`.
  """

  run_dir: str
  result_path: str
  result_sha256: str
  result: Mapping[str, Any]

  @property
  def config_id(self) -> str:
    """The configuration id of the run."""
    return self.result['run']['config_id']

  def clip(self, index: int) -> Mapping[str, Any] | None:
    """Returns the record of the clip `index`, or None if the run has none."""
    for item in self.result['clips']:
      if item['index'] == index:
        return item
    return None


def load_run(run_dir: str) -> Run:
  """Loads and validates a successful run directory."""
  result_path = os.path.join(run_dir, result_mod.RESULT_NAME)
  try:
    res = result_mod.load_result(result_path)
  except (OSError, ValueError) as e:
    raise NotComparableError(f'{run_dir}: cannot use the run: {e}') from e
  if res['status'] != result_mod.STATUS_OK:
    err = res.get('error') or {}
    msg = err.get('message', 'unknown error')
    raise NotComparableError(
        f'{run_dir}: the run failed ({msg}); a failed run is not compared'
    )
  return Run(
      run_dir=run_dir,
      result_path=os.path.abspath(result_path),
      result_sha256=protocol.sha256_file(result_path),
      result=res,
  )


# ---------------------------------------------------------------------------
# Video metrics (C5)
# ---------------------------------------------------------------------------


def mse(first: np.ndarray, second: np.ndarray) -> float:
  """Mean squared difference of two uint8 arrays of the same shape."""
  if first.shape != second.shape:
    raise ValueError(f'shapes differ: {first.shape} and {second.shape}')
  diff = first.astype(np.float64) - second.astype(np.float64)
  return float(np.mean(diff * diff))


def psnr_db(mean_squared_error: float) -> float | None:
  """Peak signal-to-noise ratio in dB for 8-bit images; None if identical."""
  if mean_squared_error == 0.0:
    return None
  return 10.0 * math.log10(PIXEL_RANGE * PIXEL_RANGE / mean_squared_error)


def _window_mean(values: np.ndarray) -> np.ndarray:
  windows = np.lib.stride_tricks.sliding_window_view(
      values, (SSIM_WINDOW, SSIM_WINDOW)
  )
  return windows.mean(axis=(-1, -2))


def ssim(first: np.ndarray, second: np.ndarray) -> float:
  """Structural similarity of two `(H, W, 3)` uint8 arrays (matches skimage)."""
  if first.shape != second.shape:
    raise ValueError(f'shapes differ: {first.shape} and {second.shape}')
  if first.ndim != 3 or min(first.shape[:2]) < SSIM_WINDOW:
    raise ValueError(
        f'need (height, width, channels) with sides >= {SSIM_WINDOW}, got'
        f' {first.shape}'
    )
  window_elements = SSIM_WINDOW * SSIM_WINDOW
  sample_factor = window_elements / (window_elements - 1.0)
  c1 = (SSIM_K1 * PIXEL_RANGE) ** 2
  c2 = (SSIM_K2 * PIXEL_RANGE) ** 2
  channel_values: list[float] = []
  for channel in range(first.shape[2]):
    x = first[:, :, channel].astype(np.float64)
    y = second[:, :, channel].astype(np.float64)
    mean_x = _window_mean(x)
    mean_y = _window_mean(y)
    var_x = sample_factor * (_window_mean(x * x) - mean_x * mean_x)
    var_y = sample_factor * (_window_mean(y * y) - mean_y * mean_y)
    cov = sample_factor * (_window_mean(x * y) - mean_x * mean_y)
    num = (2.0 * mean_x * mean_y + c1) * (2.0 * cov + c2)
    den = (mean_x * mean_x + mean_y * mean_y + c1) * (var_x + var_y + c2)
    channel_values.append(float(np.mean(num / den)))
  return float(np.mean(channel_values))


def difference_frame(
    prev_frame: np.ndarray, curr_frame: np.ndarray
) -> np.ndarray:
  """Maps adjacent-frame difference to uint8: `((f[t] - f[t-1]) + 255) // 2`."""
  diff = (curr_frame.astype(np.int16) - prev_frame.astype(np.int16) + 255) // 2
  return diff.astype(np.uint8)


def compare_video_arrays(
    ref_frames: np.ndarray, test_frames: np.ndarray
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Computes per-frame and temporal video metrics on `[T, H, W, 3]` uint8."""
  if ref_frames.shape != test_frames.shape:
    raise ValueError(
        f'video shapes differ: {ref_frames.shape} vs {test_frames.shape}'
    )
  num_frames = int(ref_frames.shape[0])
  frame_records: list[dict[str, Any]] = []
  for t in range(num_frames):
    err = mse(ref_frames[t], test_frames[t])
    frame_records.append({
        'frame': t,
        'mse': err,
        'psnr_db': psnr_db(err),
        'identical': err == 0.0,
        'ssim': ssim(ref_frames[t], test_frames[t]),
    })

  diffs: list[dict[str, Any]] = []
  if num_frames > 1:
    for t in range(1, num_frames):
      d_ref = difference_frame(ref_frames[t - 1], ref_frames[t])
      d_test = difference_frame(test_frames[t - 1], test_frames[t])
      d_err = mse(d_ref, d_test)
      diffs.append({
          'frame': t,
          'mse': d_err,
          'psnr_db': psnr_db(d_err),
          'identical': d_err == 0.0,
          'ssim': ssim(d_ref, d_test),
      })
    ref_flicker = float(
        np.mean(
            np.abs(
                ref_frames[1:].astype(np.float64)
                - ref_frames[:-1].astype(np.float64)
            )
        )
    )
    test_flicker = float(
        np.mean(
            np.abs(
                test_frames[1:].astype(np.float64)
                - test_frames[:-1].astype(np.float64)
            )
        )
    )
    flicker_ratio = None if ref_flicker == 0.0 else test_flicker / ref_flicker
  else:
    ref_flicker = None
    test_flicker = None
    flicker_ratio = None

  temporal = {
      'diffs': diffs,
      'ref_flicker': ref_flicker,
      'test_flicker': test_flicker,
      'flicker_ratio': flicker_ratio,
  }
  return frame_records, temporal


# ---------------------------------------------------------------------------
# Audio metrics (NumPy only: waveform + HTK 64-mel STFT)
# ---------------------------------------------------------------------------


def hz_to_mel_htk(hz: np.ndarray | float) -> Any:
  """Converts frequency in Hz to HTK mel scale."""
  return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz_htk(mel: np.ndarray | float) -> Any:
  """Converts HTK mel frequency back to Hz."""
  return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int = STFT_N_FFT,
    n_mels: int = NUM_MELS,
) -> np.ndarray:
  """Builds `[n_mels, n_fft // 2 + 1]` triangular HTK mel filters (0..sr/2)."""
  if sample_rate <= 0 or n_fft < 2 or n_mels < 1:
    raise ValueError(
        f'invalid mel_filterbank params: sr={sample_rate}, n_fft={n_fft},'
        f' n_mels={n_mels}'
    )
  n_bins = n_fft // 2 + 1
  fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
  mel_low = float(hz_to_mel_htk(0.0))
  mel_high = float(hz_to_mel_htk(float(sample_rate) / 2.0))
  mel_points = np.linspace(mel_low, mel_high, n_mels + 2, dtype=np.float64)
  hz_points = mel_to_hz_htk(mel_points)

  fb = np.zeros((n_mels, n_bins), dtype=np.float64)
  for band in range(n_mels):
    left = float(hz_points[band])
    center = float(hz_points[band + 1])
    right = float(hz_points[band + 2])
    up = (fft_freqs - left) / max(center - left, 1e-12)
    down = (right - fft_freqs) / max(right - center, 1e-12)
    fb[band] = np.maximum(0.0, np.minimum(up, down))
  return fb


def stft_power(
    mono: np.ndarray,
    n_fft: int = STFT_N_FFT,
    hop: int = STFT_HOP,
) -> np.ndarray:
  """Computes STFT power `[n_frames, n_fft // 2 + 1]` with periodic Hann."""
  signal = np.asarray(mono, dtype=np.float64).reshape(-1)
  if signal.size < n_fft:
    signal = np.pad(signal, (0, n_fft - signal.size), mode='constant')
  n_frames = 1 + (signal.size - n_fft) // hop
  indices = (
      np.arange(n_frames, dtype=np.int64)[:, np.newaxis] * hop
      + np.arange(n_fft, dtype=np.int64)[np.newaxis, :]
  )
  frames = signal[indices]
  # Periodic Hann window (sym=False): 0.5 - 0.5 * cos(2*pi*n/N).
  window = 0.5 - 0.5 * np.cos(
      2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft)
  )
  spec = np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=-1)
  return (spec.real * spec.real) + (spec.imag * spec.imag)


def log_mel_spectrogram(
    mono: np.ndarray,
    sample_rate: int,
    n_fft: int = STFT_N_FFT,
    hop: int = STFT_HOP,
    n_mels: int = NUM_MELS,
) -> tuple[np.ndarray, np.ndarray]:
  """Computes `(mel_power, log_mel_db)` of shape `[n_frames, n_mels]`."""
  power = stft_power(mono, n_fft=n_fft, hop=hop)
  fb = mel_filterbank(sample_rate, n_fft=n_fft, n_mels=n_mels)
  mel = power @ fb.T
  log_mel = 10.0 * np.log10(np.maximum(mel, LOG_MEL_FLOOR))
  return mel, log_mel


def _rms_dbfs(wav: np.ndarray) -> float:
  if wav.size == 0:
    return 20.0 * math.log10(_SILENCE_RMS_FLOOR)
  rms = math.sqrt(float(np.mean(wav * wav)))
  return 20.0 * math.log10(max(rms, _SILENCE_RMS_FLOOR))


def compare_audio_arrays(
    ref_wav: np.ndarray,
    test_wav: np.ndarray,
    sample_rate: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  """Computes waveform and HTK 64-mel audio metrics on `[C, S]` float64."""
  if ref_wav.ndim != 2 or test_wav.ndim != 2:
    raise ValueError(
        f'expected 2D [C, S] waveforms, got {ref_wav.shape} and'
        f' {test_wav.shape}'
    )
  if ref_wav.shape[0] != test_wav.shape[0]:
    raise ValueError(
        f'channel counts differ: {ref_wav.shape[0]} vs {test_wav.shape[0]}'
    )
  channels = int(ref_wav.shape[0])
  ref_samples = int(ref_wav.shape[1])
  test_samples = int(test_wav.shape[1])
  compared = min(ref_samples, test_samples)
  if compared < 1:
    raise ValueError('cannot compare empty audio waveforms')
  length_diff = abs(ref_samples - test_samples)

  r = ref_wav[:, :compared].astype(np.float64)
  t = test_wav[:, :compared].astype(np.float64)
  diff = r - t
  max_abs_diff = float(np.max(np.abs(diff)))
  ref_energy = float(np.sum(r * r))
  err_energy = float(np.sum(diff * diff))
  identical = max_abs_diff == 0.0 and length_diff == 0
  if err_energy == 0.0 or ref_energy == 0.0:
    snr_db: float | None = None
  else:
    snr_db = 10.0 * math.log10(ref_energy / err_energy)

  r_flat = r.reshape(-1)
  t_flat = t.reshape(-1)
  rc = r_flat - float(np.mean(r_flat))
  tc = t_flat - float(np.mean(t_flat))
  denom = math.sqrt(float(np.sum(rc * rc)) * float(np.sum(tc * tc)))
  if denom == 0.0:
    pearson_r: float | None = 1.0 if max_abs_diff == 0.0 else None
  else:
    pearson_r = float(np.clip(float(np.sum(rc * tc)) / denom, -1.0, 1.0))

  ref_mono = np.mean(r, axis=0)
  test_mono = np.mean(t, axis=0)
  mel_ref, log_mel_ref = log_mel_spectrogram(ref_mono, sample_rate)
  mel_test, log_mel_test = log_mel_spectrogram(test_mono, sample_rate)
  log_mel_mae_db = float(np.mean(np.abs(log_mel_ref - log_mel_test)))
  mel_ref_norm = float(np.linalg.norm(mel_ref))
  if mel_ref_norm == 0.0:
    mel_sc: float | None = None
  else:
    mel_sc = float(np.linalg.norm(mel_ref - mel_test) / mel_ref_norm)

  metrics = {
      'sample_rate': int(sample_rate),
      'channels': channels,
      'ref_samples': ref_samples,
      'test_samples': test_samples,
      'compared_samples': compared,
      'length_diff_samples': length_diff,
      'identical': identical,
      'snr_db': snr_db,
      'max_abs_diff': max_abs_diff,
      'pearson_r': pearson_r,
      'ref_rms_dbfs': _rms_dbfs(r),
      'test_rms_dbfs': _rms_dbfs(t),
      'log_mel_mae_db': log_mel_mae_db,
      'mel_spectral_convergence': mel_sc,
  }
  plot_data = {
      'ref_mono': ref_mono,
      'test_mono': test_mono,
      'log_mel_ref': log_mel_ref,
      'log_mel_test': log_mel_test,
  }
  return metrics, plot_data


# ---------------------------------------------------------------------------
# Loading PNG frames & WAV files with sha256 verification
# ---------------------------------------------------------------------------


def _decode_rgb(path: str) -> Image.Image:
  try:
    with Image.open(path) as img:
      return img.convert('RGB')
  # Pillow raises many unrelated exception types for a damaged file. Each of
  # them means that the frame cannot be compared.
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise NotComparableError(
        f'{path}: cannot be decoded as an image: {type(e).__name__}: {e}'
    ) from e


def _load_clip_frames(run_: Run, clip: Mapping[str, Any]) -> np.ndarray:
  """Loads `outputs/clip_<iii>/frame_%05d.png` and verifies `video_sha256`."""
  video_dir_rel = clip.get('video_dir')
  num_frames = clip.get('video_frames')
  if not isinstance(video_dir_rel, str) or not video_dir_rel:
    raise NotComparableError(
        f'{run_.run_dir}: clip {clip["index"]} has no video_dir'
    )
  if not isinstance(num_frames, int) or num_frames < 1:
    raise NotComparableError(
        f'{run_.run_dir}: clip {clip["index"]} has invalid video_frames'
        f' {num_frames!r}'
    )
  abs_dir = os.path.join(run_.run_dir, video_dir_rel)
  if not os.path.isdir(abs_dir):
    raise NotComparableError(f'{abs_dir}: clip video directory is missing')

  frames: list[np.ndarray] = []
  digest_lines: list[str] = []
  expected_shape: tuple[int, ...] | None = None
  for frame_idx in range(num_frames):
    fname = f'frame_{frame_idx:05d}.png'
    fpath = os.path.join(abs_dir, fname)
    if not os.path.isfile(fpath):
      raise NotComparableError(f'{fpath}: frame file is missing')
    try:
      fsha = protocol.sha256_file(fpath)
    except OSError as e:
      raise NotComparableError(f'{fpath}: cannot read frame: {e}') from e
    digest_lines.append(f'{fname} {fsha}\n')
    arr = np.asarray(_decode_rgb(fpath), dtype=np.uint8)
    if expected_shape is None:
      expected_shape = arr.shape
    elif arr.shape != expected_shape:
      raise NotComparableError(
          f'{fpath}: frame shape {arr.shape} differs from frame 0 shape'
          f' {expected_shape}'
      )
    frames.append(arr)

  recorded_sha = clip.get('video_sha256')
  actual_sha = protocol.sha256_bytes(''.join(digest_lines).encode('utf-8'))
  if recorded_sha is not None and actual_sha != recorded_sha:
    raise NotComparableError(
        f'{abs_dir}: video_sha256 differs from result.json (files changed'
        ' after the run)'
    )
  return np.stack(frames, axis=0)


def _load_clip_audio(
    run_: Run, clip: Mapping[str, Any]
) -> tuple[np.ndarray, int, int]:
  """Loads PCM16 WAV as float64 `[C, S]` in `[-1, 1)` and verifies sha256."""
  audio_rel = clip.get('audio')
  if not isinstance(audio_rel, str) or not audio_rel:
    raise NotComparableError(
        f'{run_.run_dir}: clip {clip["index"]} has no audio file'
    )
  path = os.path.join(run_.run_dir, audio_rel)
  if not os.path.isfile(path):
    raise NotComparableError(f'{path}: audio file is missing')
  try:
    actual_sha = protocol.sha256_file(path)
  except OSError as e:
    raise NotComparableError(f'{path}: cannot read audio file: {e}') from e
  recorded_sha = clip.get('audio_sha256')
  if recorded_sha is not None and actual_sha != recorded_sha:
    raise NotComparableError(
        f'{path}: audio_sha256 differs from result.json (file changed after'
        ' the run)'
    )
  try:
    with wave.open(path, 'rb') as wf:
      comp = wf.getcomptype()
      sample_rate = wf.getframerate()
      channels = wf.getnchannels()
      sample_width = wf.getsampwidth()
      num_frames = wf.getnframes()
      raw = wf.readframes(num_frames)
  # `wave` raises several unrelated exception types for a damaged file. Each
  # of them means that the audio cannot be compared.
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise NotComparableError(
        f'{path}: cannot be decoded as a WAV file: {type(e).__name__}: {e}'
    ) from e
  if comp != 'NONE':
    raise NotComparableError(f'{path}: compressed WAV ({comp}) is unsupported')
  if sample_width != 2:
    raise NotComparableError(
        f'{path}: expected 16-bit PCM WAV (sampwidth=2), got {sample_width}'
    )
  if sample_rate < 1 or channels < 1 or num_frames < 1:
    raise NotComparableError(
        f'{path}: invalid WAV header (rate={sample_rate}, channels={channels},'
        f' frames={num_frames})'
    )
  expected_bytes = num_frames * channels * 2
  if len(raw) != expected_bytes:
    raise NotComparableError(
        f'{path}: truncated WAV payload ({len(raw)} bytes != {expected_bytes})'
    )
  pcm = np.frombuffer(raw, dtype='<i2').reshape(num_frames, channels).T
  waveform = pcm.astype(np.float64) / 32768.0
  return waveform, int(sample_rate), int(channels)


# ---------------------------------------------------------------------------
# Comparison & summary
# ---------------------------------------------------------------------------


def _run_record(run_: Run) -> dict[str, Any]:
  cfg = run_.result['config']
  return {
      'config_id': run_.config_id,
      'run_id': run_.result['run']['run_id'],
      'result_path': run_.result_path,
      'result_sha256': run_.result_sha256,
      'model': cfg['model'],
      'profile': cfg['profile'],
      'pipeline': cfg['pipeline'],
      'noise_contract': cfg['noise_contract'],
      'gpu': run_.result['gpu'].get('name'),
      'n_clips': len(run_.result['clips']),
  }


def _check_same_inputs(reference: Run, test: Run) -> None:
  """Verifies that two runs used matching input configuration keys."""
  for key in _CONFIG_KEYS:
    first = reference.result['config'][key]
    second = test.result['config'][key]
    if first != second:
      raise NotComparableError(
          f'{key} is {first!r} in {reference.run_dir} and {second!r} in'
          f' {test.run_dir}'
      )
  ref_cid = reference.result['inputs'].get('content_id')
  test_cid = test.result['inputs'].get('content_id')
  if ref_cid != test_cid:
    raise NotComparableError(
        f'inputs content_id is {ref_cid!r} in {reference.run_dir} and'
        f' {test_cid!r} in {test.run_dir}'
    )
  ref_psha = reference.result['inputs']['prompts'].get('sha256')
  test_psha = test.result['inputs']['prompts'].get('sha256')
  if ref_psha != test_psha:
    raise NotComparableError(
        f'prompts file differs: sha256 {ref_psha} in {reference.run_dir} and'
        f' {test_psha} in {test.run_dir}'
    )


def summarize_clips(
    clips: Sequence[Mapping[str, Any]],
    comparable: bool,
    incomparable_reason: str | None,
) -> dict[str, Any]:
  """Aggregates per-clip video, temporal and audio metrics into `summary`.

  Args:
    clips: Comparison record of every clip.
    comparable: Whether the two runs are comparable.
    incomparable_reason: Why the runs are not comparable, recorded in the
      summary as it is. None when the runs are comparable.

  Returns:
    The `summary` section of the comparison.
  """
  all_frames = list(
      itertools.chain.from_iterable(clip['frames'] for clip in clips)
  )
  n_frames = len(all_frames)
  n_identical_frames = sum(1 for f in all_frames if f['identical'])
  psnr_vals = [f['psnr_db'] for f in all_frames if not f['identical']]
  ssim_vals = [f['ssim'] for f in all_frames]

  all_diffs = list(
      itertools.chain.from_iterable(
          clip['temporal']['diffs'] for clip in clips
      )
  )
  t_psnr_vals = [d['psnr_db'] for d in all_diffs if not d['identical']]
  t_ssim_vals = [d['ssim'] for d in all_diffs]
  flicker_vals = [
      clip['temporal']['flicker_ratio']
      for clip in clips
      if clip['temporal']['flicker_ratio'] is not None
  ]

  audio_clips = [clip['audio'] for clip in clips]
  n_audio_identical = sum(1 for a in audio_clips if a['identical'])
  snr_vals = [a['snr_db'] for a in audio_clips if a['snr_db'] is not None]
  mae_vals = [a['log_mel_mae_db'] for a in audio_clips]
  pearson_vals = [
      a['pearson_r'] for a in audio_clips if a['pearson_r'] is not None
  ]

  audio_summary: dict[str, Any] = {
      'n_clips': len(audio_clips),
      'n_identical_clips': n_audio_identical,
      'snr_db': {
          'median': statistics.median(snr_vals) if snr_vals else None,
          'min': min(snr_vals) if snr_vals else None,
      },
      'log_mel_mae_db': {
          'median': statistics.median(mae_vals) if mae_vals else None,
          'max': max(mae_vals) if mae_vals else None,
      },
      'pearson_r': {
          'median': statistics.median(pearson_vals) if pearson_vals else None,
          'min': min(pearson_vals) if pearson_vals else None,
      },
  }

  summary: dict[str, Any] = {
      'comparable': comparable,
      'incomparable_reason': incomparable_reason,
      'n_clips': len(clips),
      'n_frames': n_frames,
      'n_identical_frames': n_identical_frames,
      'psnr_db': {
          'median': statistics.median(psnr_vals) if psnr_vals else None,
          'min': min(psnr_vals) if psnr_vals else None,
          'mean': statistics.fmean(psnr_vals) if psnr_vals else None,
      },
      'ssim': {
          'median': statistics.median(ssim_vals),
          'min': min(ssim_vals),
          'mean': statistics.fmean(ssim_vals),
      },
      'temporal_psnr_db': {
          'median': statistics.median(t_psnr_vals) if t_psnr_vals else None,
          'min': min(t_psnr_vals) if t_psnr_vals else None,
      },
      'temporal_ssim': {
          'median': statistics.median(t_ssim_vals) if t_ssim_vals else None,
          'min': min(t_ssim_vals) if t_ssim_vals else None,
      },
      'flicker_ratio': {
          'median': statistics.median(flicker_vals) if flicker_vals else None,
      },
      'audio': audio_summary,
      'parity_level': None,
      'audio_parity_level': None,
  }
  if comparable:
    summary['parity_level'] = protocol.parity_level(summary)
    summary['audio_parity_level'] = protocol.audio_parity_level(audio_summary)
  return summary


def _compare_runs_detailed(
    reference: Run,
    test: Run,
    include_warmup: bool,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
  """Compares `reference` and `test`, returning `(document, clip_artifacts)`."""
  _check_same_inputs(reference, test)
  noise_contract = reference.result['config']['noise_contract']
  comparable = noise_contract == protocol.NOISE_CONTRACT_CANONICAL
  incomparable_reason = (
      None
      if comparable
      else f"noise_contract is {noise_contract!r}, not 'canonical'"
  )

  clips_out: list[dict[str, Any]] = []
  artifacts: dict[int, dict[str, Any]] = {}

  for ref_clip in reference.result['clips']:
    if ref_clip['kind'] != 'timed' and not include_warmup:
      continue
    index = ref_clip['index']
    test_clip = test.clip(index)
    if test_clip is None:
      raise NotComparableError(
          f'{test.run_dir}: has no clip {index}, which {reference.run_dir} has'
      )
    for key in _CLIP_KEYS:
      if ref_clip[key] != test_clip[key]:
        raise NotComparableError(
            f'clip {index}: {key} is {ref_clip[key]} in {reference.run_dir}'
            f' and {test_clip[key]} in {test.run_dir}'
        )

    ref_frames = _load_clip_frames(reference, ref_clip)
    test_frames = _load_clip_frames(test, test_clip)
    if ref_frames.shape != test_frames.shape:
      raise NotComparableError(
          f'clip {index}: video shape is {ref_frames.shape} in'
          f' {reference.run_dir} and {test_frames.shape} in {test.run_dir}'
      )
    frame_records, temporal = compare_video_arrays(ref_frames, test_frames)

    ref_wav, ref_sr, ref_ch = _load_clip_audio(reference, ref_clip)
    test_wav, test_sr, test_ch = _load_clip_audio(test, test_clip)
    if ref_sr != test_sr:
      raise NotComparableError(
          f'clip {index}: audio sample_rate is {ref_sr} in'
          f' {reference.run_dir} and {test_sr} in {test.run_dir}'
      )
    if ref_ch != test_ch:
      raise NotComparableError(
          f'clip {index}: audio channels is {ref_ch} in {reference.run_dir}'
          f' and {test_ch} in {test.run_dir}'
      )
    audio_metrics, audio_plot = compare_audio_arrays(ref_wav, test_wav, ref_sr)

    clips_out.append({
        'index': index,
        'kind': ref_clip['kind'],
        'seed': ref_clip['seed'],
        'noise_slice': ref_clip['noise_slice'],
        'prompt_index': ref_clip['prompt_index'],
        'ref_video_dir': ref_clip['video_dir'],
        'test_video_dir': test_clip['video_dir'],
        'ref_video_sha256': ref_clip['video_sha256'],
        'test_video_sha256': test_clip['video_sha256'],
        'ref_audio': ref_clip['audio'],
        'test_audio': test_clip['audio'],
        'ref_audio_sha256': ref_clip['audio_sha256'],
        'test_audio_sha256': test_clip['audio_sha256'],
        'frames': frame_records,
        'temporal': temporal,
        'audio': audio_metrics,
    })
    artifacts[index] = {
        'prompt_index': ref_clip['prompt_index'],
        'ref_frames': ref_frames,
        'test_frames': test_frames,
        'audio_metrics': audio_metrics,
        'audio_plot': audio_plot,
    }

  if not clips_out:
    raise NotComparableError(
        f'{reference.run_dir}: no clips to compare (only warm-up clips?)'
    )

  document = {
      'schema': SCHEMA,
      'created_utc': result_mod.utc_now(),
      'include_warmup': include_warmup,
      'reference': _run_record(reference),
      'test': _run_record(test),
      'comparable': comparable,
      'incomparable_reason': incomparable_reason,
      'clip_indices': [clip['index'] for clip in clips_out],
      'clips': clips_out,
      'summary': summarize_clips(clips_out, comparable, incomparable_reason),
  }
  return document, artifacts


def compare_runs(
    reference: Run,
    test: Run,
    include_warmup: bool = False,
) -> dict[str, Any]:
  """Compares `reference` and `test` and returns a `t2v-bench-compare/1` doc."""
  document, _ = _compare_runs_detailed(reference, test, include_warmup)
  return document


# ---------------------------------------------------------------------------
# Visual outputs: contact strip PNG and audio waveform + log-mel plot PNG
# ---------------------------------------------------------------------------


def sample_frame_indices(num_frames: int, strip_frames: int) -> list[int]:
  """Returns up to `strip_frames` evenly spaced indices including 0 and F-1."""
  if num_frames < 1 or strip_frames < 1:
    raise ValueError(
        f'num_frames ({num_frames}) and strip_frames ({strip_frames}) must be'
        ' >= 1'
    )
  if strip_frames == 1 or num_frames == 1:
    return [0]
  if num_frames <= strip_frames:
    return list(range(num_frames))
  indices = [
      round(i * (num_frames - 1) / (strip_frames - 1))
      for i in range(strip_frames)
  ]
  # Deduplicate while preserving order.
  seen: set[int] = set()
  unique: list[int] = []
  for idx in indices:
    if idx not in seen:
      seen.add(idx)
      unique.append(idx)
  return unique


def _wrap(text: str, width: int) -> list[str]:
  if width < 1:
    width = 1
  return [text[i : i + width] for i in range(0, len(text), width)] or ['']


def write_contact_strip(
    titles: Sequence[str],
    frames_by_col: Sequence[np.ndarray],
    clip_index: int,
    prompt_index: int,
    path: str,
    strip_frames: int,
    thumb: int,
) -> tuple[int, int]:
  """Writes a contact strip PNG (rows=sampled frames, cols=runs)."""
  if not titles or len(titles) != len(frames_by_col):
    raise ValueError('titles and frames_by_col must be non-empty of equal len')
  num_frames, src_h, src_w, _ = frames_by_col[0].shape
  sampled = sample_frame_indices(num_frames, strip_frames)
  thumb_w = thumb
  thumb_h = max(16, round(thumb * src_h / src_w))

  chars_per_col = max(1, (thumb_w - 4) // _CHARACTER_WIDTH)
  wrapped = [_wrap(title, chars_per_col) for title in titles]
  banner_h = _LINE_HEIGHT + 6
  col_hdr_h = _LINE_HEIGHT * max(len(lines) for lines in wrapped) + 6
  header_h = banner_h + col_hdr_h

  total_w = _LEFT_MARGIN + len(titles) * thumb_w
  total_h = header_h + len(sampled) * thumb_h
  canvas = Image.new('RGB', (total_w, total_h), _BACKGROUND)
  draw = ImageDraw.Draw(canvas)
  font = ImageFont.load_default()

  banner = f'clip {clip_index:03d} | prompt {prompt_index}'
  draw.text((4, 3), banner, fill=_TEXT_COLOR, font=font)
  draw.line([(0, banner_h - 1), (total_w, banner_h - 1)], fill=_GRID_COLOR)

  for col, lines in enumerate(wrapped):
    x0 = _LEFT_MARGIN + col * thumb_w
    for line_idx, line in enumerate(lines):
      draw.text(
          (x0 + 3, banner_h + 2 + line_idx * _LINE_HEIGHT),
          line,
          fill=_TEXT_COLOR,
          font=font,
      )

  for row, frame_idx in enumerate(sampled):
    y0 = header_h + row * thumb_h
    draw.text((4, y0 + max(2, (thumb_h - _LINE_HEIGHT) // 2)),
              f'f{frame_idx:03d}', fill=_TEXT_COLOR, font=font)
    for col, frames in enumerate(frames_by_col):
      x0 = _LEFT_MARGIN + col * thumb_w
      pil_frame = Image.fromarray(frames[frame_idx], mode='RGB').resize(
          (thumb_w, thumb_h)
      )
      canvas.paste(pil_frame, (x0, y0))

  canvas.save(path, format='PNG')
  return canvas.size


def _colormap_rgb(norm01: np.ndarray) -> np.ndarray:
  """Maps `[0, 1]` values to a dark-blue -> magenta -> yellow RGB palette."""
  v = np.clip(norm01, 0.0, 1.0)
  r = np.clip(1.6 * v - 0.25, 0.0, 1.0)
  g = np.clip(1.8 * (v - 0.45), 0.0, 1.0)
  b = np.clip(0.85 * np.sin(np.pi * v) + 0.15 * (1.0 - v), 0.0, 1.0)
  rgb = np.stack([r, g, b], axis=-1)
  return np.rint(rgb * 255.0).astype(np.uint8)


def _render_waveform_panel(
    mono: np.ndarray,
    width: int,
    height: int,
    color: tuple[int, int, int],
) -> Image.Image:
  """Renders a min/max waveform envelope onto a white panel."""
  panel = Image.new('RGB', (width, height), _BACKGROUND)
  draw = ImageDraw.Draw(panel)
  mid_y = height // 2
  draw.line([(0, mid_y), (width - 1, mid_y)], fill=_GRID_COLOR)
  draw.rectangle([(0, 0), (width - 1, height - 1)], outline=_GRID_COLOR)
  n = mono.size
  if n == 0:
    return panel
  scale = (height - 4) / 2.0
  for x in range(width):
    start = (x * n) // width
    end = max(start + 1, ((x + 1) * n) // width)
    seg = mono[start:end]
    lo = float(np.clip(np.min(seg), -1.0, 1.0))
    hi = float(np.clip(np.max(seg), -1.0, 1.0))
    y_top = int(round(mid_y - hi * scale))
    y_bot = int(round(mid_y - lo * scale))
    y_top = max(1, min(height - 2, y_top))
    y_bot = max(1, min(height - 2, y_bot))
    draw.line([(x, y_top), (x, y_bot)], fill=color)
  return panel


def _render_mel_panel(
    log_mel: np.ndarray,
    width: int,
    height: int,
    db_min: float = -80.0,
    db_max: float = 0.0,
) -> Image.Image:
  """Renders `[n_frames, n_mels]` log-mel spectrogram (low freq at bottom)."""
  # Transpose to [n_mels, n_frames] and flip vertically so bin 0 is at bottom.
  img_db = log_mel.T[::-1, :]
  norm = (img_db - db_min) / max(db_max - db_min, 1e-6)
  rgb = _colormap_rgb(norm)
  return Image.fromarray(rgb, mode='RGB').resize((width, height))


def write_audio_plot(
    ref_title: str,
    test_title: str,
    clip_index: int,
    prompt_index: int,
    audio_metrics: Mapping[str, Any],
    plot_data: Mapping[str, np.ndarray],
    path: str,
) -> tuple[int, int]:
  """Writes labelled waveform envelope + log-mel PNG for reference vs test."""
  plot_w = 512
  wave_h = 72
  mel_h = 112
  pad = 8
  label_h = _LINE_HEIGHT + 4
  banner_h = _LINE_HEIGHT + 8

  total_w = plot_w + 2 * pad
  total_h = (
      banner_h
      + 2 * (label_h + wave_h + pad)
      + 2 * (label_h + mel_h + pad)
      + pad
  )
  canvas = Image.new('RGB', (total_w, total_h), _BACKGROUND)
  draw = ImageDraw.Draw(canvas)
  font = ImageFont.load_default()

  snr_val = audio_metrics['snr_db']
  if snr_val is not None:
    snr_str = f'{snr_val:.1f} dB'
  elif audio_metrics['identical']:
    snr_str = 'identical'
  else:
    snr_str = 'n/a'
  mae_str = f'{audio_metrics["log_mel_mae_db"]:.2f} dB'
  header = (
      f'clip {clip_index:03d} (p{prompt_index}) |'
      f' {audio_metrics["sample_rate"]}Hz {audio_metrics["channels"]}ch |'
      f' MAE={mae_str} SNR={snr_str}'
  )
  draw.text((pad, 4), header, fill=_TEXT_COLOR, font=font)

  y = banner_h
  for label, mono, color in (
      (f'Waveform - {ref_title}', plot_data['ref_mono'], _REF_WAVE_COLOR),
      (f'Waveform - {test_title}', plot_data['test_mono'], _TEST_WAVE_COLOR),
  ):
    draw.text((pad, y), label, fill=_TEXT_COLOR, font=font)
    y += label_h
    canvas.paste(_render_waveform_panel(mono, plot_w, wave_h, color), (pad, y))
    y += wave_h + pad

  for label, log_mel in (
      (f'Log-mel (64 HTK, dB) - {ref_title}', plot_data['log_mel_ref']),
      (f'Log-mel (64 HTK, dB) - {test_title}', plot_data['log_mel_test']),
  ):
    draw.text((pad, y), label, fill=_TEXT_COLOR, font=font)
    y += label_h
    canvas.paste(_render_mel_panel(log_mel, plot_w, mel_h), (pad, y))
    y += mel_h + pad

  canvas.save(path, format='PNG')
  return canvas.size


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _unique_name(name: str, used: set[str]) -> str:
  candidate = name
  number = 1
  while candidate in used:
    number += 1
    candidate = f'{name}__{number}'
  used.add(candidate)
  return candidate


def run(args: argparse.Namespace) -> int:
  """Compares runs named on the CLI and writes JSON, strip and audio PNGs."""
  reference = load_run(args.ref)
  if args.inputs_dir is not None:
    try:
      manifest = protocol.verify_inputs(args.inputs_dir)
    except (OSError, ValueError) as e:
      raise NotComparableError(
          f'{args.inputs_dir}: invalid --inputs_dir: {e}'
      ) from e
    ref_cid = reference.result['inputs'].get('content_id')
    if manifest['content_id'] != ref_cid:
      raise NotComparableError(
          f'--inputs_dir content_id ({manifest["content_id"]}) differs from'
          f' reference run ({ref_cid})'
      )

  tests = [load_run(run_dir) for run_dir in args.test]
  results = [
      _compare_runs_detailed(reference, test, args.include_warmup)
      for test in tests
  ]

  if os.path.exists(args.out_dir) and not os.path.isdir(args.out_dir):
    raise NotADirectoryError(f'--out_dir {args.out_dir} is not a directory')
  os.makedirs(args.out_dir, exist_ok=True)

  ref_title = protocol.strip_title(reference.result['config'])
  used_stems: set[str] = set()
  for test, (document, artifacts) in zip(tests, results):
    pair_stem = _unique_name(
        f'{test.config_id}__vs__{reference.config_id}', used_stems
    )
    json_path = os.path.join(args.out_dir, f'compare__{pair_stem}.json')
    result_mod.write_json_atomic(json_path, document)

    test_title = protocol.strip_title(test.result['config'])
    for clip in document['clips']:
      idx = clip['index']
      art = artifacts[idx]
      strip_path = os.path.join(
          args.out_dir, f'strip__{pair_stem}__clip{idx:03d}.png'
      )
      write_contact_strip(
          [ref_title, test_title],
          [art['ref_frames'], art['test_frames']],
          idx,
          art['prompt_index'],
          strip_path,
          args.strip_frames,
          args.thumb,
      )
      audio_path = os.path.join(
          args.out_dir, f'audio__{pair_stem}__clip{idx:03d}.png'
      )
      write_audio_plot(
          ref_title,
          test_title,
          idx,
          art['prompt_index'],
          art['audio_metrics'],
          art['audio_plot'],
          audio_path,
      )

    summary = document['summary']
    print(
        f'COMPARE {json_path} clips={summary["n_clips"]}'
        f' frames={summary["n_frames"]}'
        f' comparable={summary["comparable"]}'
        f' ssim_median={summary["ssim"]["median"]}'
        f' audio_mae_median={summary["audio"]["log_mel_mae_db"]["median"]}'
    )

  if len(tests) > 1:
    all_titles = [ref_title] + [
        protocol.strip_title(t.result['config']) for t in tests
    ]
    first_doc, first_art = results[0]
    for clip in first_doc['clips']:
      idx = clip['index']
      cols = [first_art[idx]['ref_frames']] + [
          art[idx]['test_frames'] for _, art in results
      ]
      write_contact_strip(
          all_titles,
          cols,
          idx,
          first_art[idx]['prompt_index'],
          os.path.join(args.out_dir, f'side_by_side__clip{idx:03d}.png'),
          args.strip_frames,
          args.thumb,
      )

  return EXIT_OK


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses CLI arguments; usage errors exit with status 2.

  Args:
    argv: Command-line arguments without the program name. None parses
      `sys.argv[1:]`.

  Returns:
    The parsed arguments.
  """
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('--ref', required=True, help='Reference run directory.')
  parser.add_argument(
      '--test',
      action='append',
      required=True,
      help='Test run directory to compare against --ref (repeatable).',
  )
  parser.add_argument('--out_dir', required=True, help='Output directory.')
  parser.add_argument(
      '--inputs_dir',
      default=None,
      help='Optional inputs directory to verify against runs content_id.',
  )
  parser.add_argument(
      '--include_warmup',
      action='store_true',
      help='Include warm-up clips in comparison.',
  )
  parser.add_argument(
      '--strip_frames',
      type=int,
      default=5,
      help='Number of evenly spaced frames per contact strip.',
  )
  parser.add_argument(
      '--thumb',
      type=int,
      default=256,
      help='Thumbnail width in pixels for contact strips.',
  )
  args = parser.parse_args(argv)
  if args.strip_frames < 1 or args.thumb < 16:
    parser.error('--strip_frames must be >= 1 and --thumb >= 16')
  return args


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entrypoint; returns exit status.

  Args:
    argv: Command-line arguments without the program name. None uses
      `sys.argv[1:]`.

  Returns:
    The process exit status.
  """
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
    print(f'compare_videos: error: {e}', file=sys.stderr)
    return EXIT_NOT_COMPARABLE


if __name__ == '__main__':
  sys.exit(main())
