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

import contextlib
import io
import json
import math
import os
import tempfile
from typing import Any
import unittest
import wave

import numpy as np
from PIL import Image
from skimage import metrics

from litert.vendors.nvidia.benchmark.video.ltx25 import compare_videos
from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import testing

_C1 = (0.01 * 255.0) ** 2
_C2 = (0.03 * 255.0) ** 2
_TINY_PROFILE = protocol.make_profile(9, 64, 64, 24.0)


def _random_frame(seed: int, height: int = 32, width: int = 32) -> np.ndarray:
  rng = np.random.default_rng(seed)
  return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _random_clip(
    seed: int, frames: int = 9, height: int = 64, width: int = 64
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  base = rng.integers(20, 235, (height, width, 3), dtype=np.int16)
  out = []
  for t in range(frames):
    delta = rng.integers(-15, 16, (height, width, 3), dtype=np.int16)
    out.append(np.clip(base + t * 2 + delta, 0, 255).astype(np.uint8))
  return np.stack(out, axis=0)


def _noisy(arr: np.ndarray, seed: int, amplitude: int) -> np.ndarray:
  rng = np.random.default_rng(seed)
  noise = rng.integers(-amplitude, amplitude + 1, arr.shape)
  return np.clip(arr.astype(np.int64) + noise, 0, 255).astype(np.uint8)


def _sine_wav(
    freq_hz: float,
    sample_rate: int = 48000,
    num_samples: int = 4096,
    channels: int = 2,
    amp: float = 0.5,
) -> np.ndarray:
  t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
  mono = amp * np.sin(2.0 * np.pi * freq_hz * t)
  if channels == 1:
    return mono[np.newaxis, :]
  # Slightly phase-offset right channel so stereo is genuinely 2-channel.
  right = amp * np.sin(2.0 * np.pi * freq_hz * t + 0.25)
  return np.stack([mono, right], axis=0)


def _write_wav_from_float(
    path: str, wav_f64: np.ndarray, sample_rate: int
) -> None:
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  pcm = np.clip(np.rint(wav_f64 * 32768.0), -32768, 32767).astype('<i2')
  channels = int(pcm.shape[0])
  interleaved = pcm.T.copy(order='C')
  with wave.open(path, 'wb') as wf:
    wf.setnchannels(channels)
    wf.setsampwidth(2)
    wf.setframerate(sample_rate)
    wf.writeframes(interleaved.tobytes())


class VideoMetricsTest(unittest.TestCase):

  def test_identical_frames(self):
    img = _random_frame(1)
    self.assertEqual(0.0, compare_videos.mse(img, img.copy()))
    self.assertIsNone(compare_videos.psnr_db(0.0))
    self.assertEqual(1.0, compare_videos.ssim(img, img.copy()))

  def test_constant_difference_mse_and_psnr(self):
    base = np.random.default_rng(2).integers(0, 200, (32, 32, 3))
    for diff in (1, 7, 40):
      with self.subTest(diff=diff):
        a = base.astype(np.uint8)
        b = (base + diff).astype(np.uint8)
        err = compare_videos.mse(a, b)
        self.assertEqual(float(diff * diff), err)
        psnr = compare_videos.psnr_db(err)
        self.assertIsNotNone(psnr)
        self.assertAlmostEqual(
            10.0 * math.log10(255.0**2 / (diff**2)), psnr, places=12
        )
        self.assertEqual(err, compare_videos.mse(b, a))

  def test_ssim_constant_and_matches_skimage(self):
    for a, b in ((100, 100), (100, 140), (0, 255), (10, 0)):
      first = np.full((16, 20, 3), a, dtype=np.uint8)
      second = np.full((16, 20, 3), b, dtype=np.uint8)
      self.assertAlmostEqual(
          (2 * a * b + _C1) / (a * a + b * b + _C1),
          compare_videos.ssim(first, second),
          places=12,
      )
    for seed, (h, w) in enumerate(((40, 33), (64, 64), (7, 9))):
      with self.subTest(h=h, w=w):
        first = _random_frame(seed + 10, h, w)
        second = _noisy(first, seed + 20, 25)
        expected = float(
            metrics.structural_similarity(
                first, second, channel_axis=2, data_range=255
            )
        )
        self.assertAlmostEqual(
            expected, compare_videos.ssim(first, second), delta=1e-6
        )

  def test_ssim_rejects_bad_shapes(self):
    with self.assertRaisesRegex(ValueError, 'shapes differ'):
      compare_videos.ssim(_random_frame(1, 8, 8), _random_frame(1, 8, 9))
    with self.assertRaisesRegex(ValueError, 'sides >= 7'):
      compare_videos.ssim(_random_frame(1, 6, 20), _random_frame(2, 6, 20))

  def test_temporal_metrics_and_flicker_ratio(self):
    ref = _random_clip(10, frames=5, height=16, width=16)
    test = _noisy(ref, 11, 10)
    frames, temporal = compare_videos.compare_video_arrays(ref, test)
    self.assertEqual(5, len(frames))
    self.assertEqual(4, len(temporal['diffs']))
    self.assertGreater(temporal['ref_flicker'], 0.0)
    self.assertGreater(temporal['test_flicker'], 0.0)
    self.assertAlmostEqual(
        temporal['test_flicker'] / temporal['ref_flicker'],
        temporal['flicker_ratio'],
        places=12,
    )

    # Constant video across time -> ref_flicker == 0 -> flicker_ratio None.
    static = np.repeat(_random_frame(5, 16, 16)[np.newaxis, ...], 4, axis=0)
    _, temporal_static = compare_videos.compare_video_arrays(static, static)
    self.assertEqual(0.0, temporal_static['ref_flicker'])
    self.assertIsNone(temporal_static['flicker_ratio'])

    # Single-frame clip -> empty diffs and null flicker.
    one_frame = ref[:1]
    _, temporal_one = compare_videos.compare_video_arrays(one_frame, one_frame)
    self.assertEqual([], temporal_one['diffs'])
    self.assertIsNone(temporal_one['ref_flicker'])
    self.assertIsNone(temporal_one['flicker_ratio'])

  def test_sample_frame_indices(self):
    self.assertEqual(
        [0, 6, 12, 18, 24], compare_videos.sample_frame_indices(25, 5)
    )
    self.assertEqual([0, 2, 4, 6, 8], compare_videos.sample_frame_indices(9, 5))
    self.assertEqual([0, 1, 2], compare_videos.sample_frame_indices(3, 5))
    self.assertEqual([0], compare_videos.sample_frame_indices(9, 1))


class AudioMetricsTest(unittest.TestCase):

  def test_identical_audio_stereo_and_mono(self):
    for sr, ch in ((48000, 2), (24000, 1)):
      with self.subTest(sr=sr, ch=ch):
        wav = _sine_wav(440.0, sample_rate=sr, channels=ch)
        m, _ = compare_videos.compare_audio_arrays(wav, wav.copy(), sr)
        self.assertTrue(m['identical'])
        self.assertIsNone(m['snr_db'])
        self.assertEqual(0.0, m['max_abs_diff'])
        self.assertAlmostEqual(1.0, m['pearson_r'], places=12)
        self.assertEqual(0.0, m['log_mel_mae_db'])
        self.assertEqual(0.0, m['mel_spectral_convergence'])
        self.assertEqual(0, m['length_diff_samples'])

  def test_scaled_audio_exact_snr(self):
    ref = _sine_wav(440.0, sample_rate=48000, channels=2, amp=0.5)
    for scale in (0.5, 0.9):
      with self.subTest(scale=scale):
        test = ref * scale
        m, _ = compare_videos.compare_audio_arrays(ref, test, 48000)
        expected_snr = 10.0 * math.log10(1.0 / ((1.0 - scale) ** 2))
        self.assertAlmostEqual(expected_snr, m['snr_db'], places=9)
        self.assertAlmostEqual(1.0, m['pearson_r'], places=12)
        self.assertFalse(m['identical'])

  def test_440hz_vs_880hz_mel_band_and_mae(self):
    sr = 24000
    w440 = _sine_wav(440.0, sample_rate=sr, num_samples=8192, channels=2)
    w880 = _sine_wav(880.0, sample_rate=sr, num_samples=8192, channels=2)
    m, plots = compare_videos.compare_audio_arrays(w440, w880, sr)
    peak_440 = int(np.argmax(np.mean(plots['log_mel_ref'], axis=0)))
    peak_880 = int(np.argmax(np.mean(plots['log_mel_test'], axis=0)))
    self.assertNotEqual(peak_440, peak_880)
    self.assertGreater(peak_880, peak_440)
    self.assertGreater(m['log_mel_mae_db'], 5.0)

  def test_mel_filter_peak_positions(self):
    for sr in (24000, 48000):
      with self.subTest(sr=sr):
        fb = compare_videos.mel_filterbank(sr, n_fft=1024, n_mels=64)
        self.assertEqual((64, 513), fb.shape)
        self.assertGreaterEqual(float(np.min(fb)), 0.0)
        self.assertLessEqual(float(np.max(fb)), 1.0 + 1e-12)
        mel_pts = np.linspace(
            float(compare_videos.hz_to_mel_htk(0.0)),
            float(compare_videos.hz_to_mel_htk(sr / 2.0)),
            66,
        )
        hz_centers = compare_videos.mel_to_hz_htk(mel_pts[1:-1])
        bin_hz = sr / 1024.0
        fft_freqs = np.fft.rfftfreq(1024, d=1.0 / sr)
        for band in range(64):
          self.assertGreater(float(np.max(fb[band])), 0.0)
          peak_bin = int(np.argmax(fb[band]))
          self.assertLessEqual(
              abs(float(fft_freqs[peak_bin]) - float(hz_centers[band])),
              bin_hz + 1e-6,
          )

  def test_length_difference_recorded_and_truncated(self):
    ref = _sine_wav(440.0, sample_rate=48000, num_samples=4096, channels=2)
    test = ref[:, :3500].copy()
    m, _ = compare_videos.compare_audio_arrays(ref, test, 48000)
    self.assertEqual(4096, m['ref_samples'])
    self.assertEqual(3500, m['test_samples'])
    self.assertEqual(3500, m['compared_samples'])
    self.assertEqual(596, m['length_diff_samples'])
    self.assertFalse(m['identical'])
    self.assertIsNone(m['snr_db'])
    self.assertEqual(0.0, m['log_mel_mae_db'])

  def test_stereo_uses_mono_mix_not_channel_zero(self):
    sr = 48000
    n = 4096
    zeros = np.zeros(n, dtype=np.float64)
    s440 = _sine_wav(440.0, sample_rate=sr, num_samples=n, channels=1)[0]
    s880 = _sine_wav(880.0, sample_rate=sr, num_samples=n, channels=1)[0]
    ref = np.stack([zeros, s440], axis=0)
    test = np.stack([zeros, s880], axis=0)
    m, plots = compare_videos.compare_audio_arrays(ref, test, sr)
    np.testing.assert_allclose(0.5 * s440, plots['ref_mono'], atol=1e-12)
    np.testing.assert_allclose(0.5 * s880, plots['test_mono'], atol=1e-12)
    self.assertGreater(m['log_mel_mae_db'], 5.0)

  def test_stft_hop_256_periodic_hann_and_1e10_floor(self):
    # Signal of 2048 samples -> 1 + (2048 - 1024) // 256 = 5 frames (hop 512
    # would give 3).
    n_fft = 1024
    hop = 256
    t = np.arange(2048, dtype=np.float64)
    sig = 0.4 * np.sin(2.0 * np.pi * 19.3 * t / n_fft) + 0.0005 * t
    actual = compare_videos.stft_power(sig)
    self.assertEqual((5, 513), actual.shape)

    # Independent periodic Hann vs symmetric Hann check.
    frames = np.stack([sig[i * hop : i * hop + n_fft] for i in range(5)])
    n = np.arange(n_fft, dtype=np.float64)
    w_periodic = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(n_fft))
    w_symmetric = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(n_fft - 1))
    spec_per = np.fft.rfft(frames * w_periodic[np.newaxis, :], n=n_fft, axis=-1)
    spec_sym = np.fft.rfft(
        frames * w_symmetric[np.newaxis, :], n=n_fft, axis=-1
    )
    exp_per = np.abs(spec_per) ** 2
    exp_sym = np.abs(spec_sym) ** 2
    np.testing.assert_allclose(actual, exp_per, rtol=1e-11, atol=1e-11)
    self.assertGreater(float(np.max(np.abs(actual - exp_sym))), 1e-4)

    # Silence floor must be 1e-10 -> 10 * log10(1e-10) = -100.0 dB.
    _, log_mel_zero = compare_videos.log_mel_spectrogram(
        np.zeros(2048, dtype=np.float64), 48000
    )
    self.assertEqual((5, 64), log_mel_zero.shape)
    np.testing.assert_allclose(log_mel_zero, -100.0, atol=1e-12)

  def test_quiet_and_zero_vs_quiet_audio_are_finite_strict_json(self):
    sr = 48000
    n = 4096
    # -70 dBFS quiet stereo sine vs slightly perturbed -70 dBFS.
    q70_ref = _sine_wav(440.0, sample_rate=sr, num_samples=n, amp=0.00045)
    q70_test = q70_ref * 0.9
    m70, _ = compare_videos.compare_audio_arrays(q70_ref, q70_test, sr)
    self.assertIsNotNone(m70['snr_db'])
    self.assertTrue(math.isfinite(m70['snr_db']))
    self.assertTrue(math.isfinite(m70['log_mel_mae_db']))
    self.assertAlmostEqual(1.0, m70['pearson_r'], places=9)
    json.dumps(m70, allow_nan=False)

    # -110 dBFS sparse impulse (peak ~0.0001) vs perturbed -110 dBFS.
    q110_ref = np.zeros((2, n), dtype=np.float64)
    q110_ref[:, :4] = 0.0001
    q110_test = np.zeros((2, n), dtype=np.float64)
    q110_test[:, :4] = 0.00009
    m110, _ = compare_videos.compare_audio_arrays(q110_ref, q110_test, sr)
    self.assertIsNotNone(m110['snr_db'])
    self.assertTrue(math.isfinite(m110['snr_db']))
    self.assertTrue(math.isfinite(m110['log_mel_mae_db']))
    self.assertAlmostEqual(1.0, m110['pearson_r'], places=9)
    json.dumps(m110, allow_nan=False)

    # Zero ref vs quiet non-zero test: snr_db, pearson_r, mel_sc are None,
    # identical is False, log_mel_mae_db is finite, strict JSON succeeds.
    zeros = np.zeros((2, n), dtype=np.float64)
    mzq, _ = compare_videos.compare_audio_arrays(zeros, q110_ref, sr)
    self.assertFalse(mzq['identical'])
    self.assertIsNone(mzq['snr_db'])
    self.assertIsNone(mzq['pearson_r'])
    self.assertIsNone(mzq['mel_spectral_convergence'])
    self.assertTrue(math.isfinite(mzq['log_mel_mae_db']))
    json.dumps(mzq, allow_nan=False)

    # Quiet non-zero ref vs zero test: snr_db is finite (0 dB), pearson_r None.
    mqz, _ = compare_videos.compare_audio_arrays(q110_ref, zeros, sr)
    self.assertFalse(mqz['identical'])
    self.assertAlmostEqual(0.0, mqz['snr_db'], places=9)
    self.assertIsNone(mqz['pearson_r'])
    self.assertTrue(math.isfinite(mqz['log_mel_mae_db']))
    json.dumps(mqz, allow_nan=False)

    # Identical zero-variance waveforms (all-zero & constant DC) -> pearson=1.0.
    dc = np.full((2, n), 0.25, dtype=np.float64)
    for label, w in (('zeros', zeros), ('dc', dc)):
      with self.subTest(zero_var=label):
        mzv, _ = compare_videos.compare_audio_arrays(w, w.copy(), sr)
        self.assertTrue(mzv['identical'])
        self.assertIsNone(mzv['snr_db'])
        self.assertEqual(1.0, mzv['pearson_r'])
        self.assertEqual(0.0, mzv['log_mel_mae_db'])
        json.dumps(mzv, allow_nan=False)


class CompareVideosTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = tmp.name
    self.out_dir = os.path.join(self.tmp, 'compare_out')
    self.inputs_dir = os.path.join(self.tmp, 'inputs')
    self.manifest = testing.write_tiny_inputs(
        self.inputs_dir, profile=_TINY_PROFILE, k=4
    )
    self.clips = [
        _random_clip(100 + i, frames=9, height=64, width=64) for i in range(4)
    ]
    self.wavs = [
        _sine_wav(
            440.0 + 50.0 * i, sample_rate=48000, num_samples=4096, channels=2
        )
        for i in range(4)
    ]

  def make_run(
      self,
      name: str,
      clips: list[np.ndarray],
      wavs: list[np.ndarray],
      *,
      backend: str = 'torch',
      mode: str = 'eager_fp8',
      noise_contract: str = protocol.NOISE_CONTRACT_CANONICAL,
      sample_rate: int = 48000,
      num_warmup: int = 1,
      mutate: Any = None,
  ) -> str:
    run_dir = os.path.join(self.tmp, name)
    res = testing.make_result(
        backend=backend,
        mode=mode,
        profile=_TINY_PROFILE,
        num_warmup=num_warmup,
        num_timed=len(clips) - num_warmup,
        noise_contract=noise_contract,
        content_id=self.manifest['content_id'],
    )
    for rec, vid, wav in zip(res['clips'], clips, wavs):
      vdir = os.path.join(run_dir, rec['video_dir'])
      os.makedirs(vdir, exist_ok=True)
      digest_lines = []
      for t in range(vid.shape[0]):
        fname = f'frame_{t:05d}.png'
        fpath = os.path.join(vdir, fname)
        Image.fromarray(vid[t], mode='RGB').save(fpath, format='PNG')
        digest_lines.append(f'{fname} {protocol.sha256_file(fpath)}\n')
      rec['video_frames'] = int(vid.shape[0])
      rec['video_sha256'] = protocol.sha256_bytes(
          ''.join(digest_lines).encode('utf-8')
      )
      apath = os.path.join(run_dir, rec['audio'])
      _write_wav_from_float(apath, wav, sample_rate)
      rec['audio_sha256'] = protocol.sha256_file(apath)
      rec['audio_sample_rate'] = sample_rate
      rec['audio_channels'] = int(wav.shape[0])
      rec['audio_samples'] = int(wav.shape[1])
    if mutate is not None:
      mutate(res)
    result_mod.write_json_atomic(os.path.join(run_dir, 'result.json'), res)
    return run_dir

  def run_main(self, *argv: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      code = compare_videos.main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()

  def compare(
      self, ref: str, *tests: str, extra: tuple[str, ...] = ()
  ) -> tuple[int, str, str]:
    argv = ['--ref', ref, '--out_dir', self.out_dir, *extra]
    for t in tests:
      argv.extend(['--test', t])
    return self.run_main(*argv)


class OutputsTest(CompareVideosTestCase):

  def test_full_comparison_document_strips_and_audio_plots(self):
    test_clips = [c.copy() for c in self.clips]
    test_clips[2] = _noisy(self.clips[2], 77, 8)
    test_wavs = [w.copy() for w in self.wavs]
    test_wavs[2] = self.wavs[2] * 0.9

    ref = self.make_run('ref', self.clips, self.wavs)
    test = self.make_run(
        'test', test_clips, test_wavs, backend='litert', mode='npu'
    )
    code, stdout, stderr = self.compare(
        ref,
        test,
        extra=(
            '--inputs_dir',
            self.inputs_dir,
            '--strip_frames',
            '5',
            '--thumb',
            '48',
        ),
    )
    self.assertEqual(0, code, stderr)
    stem = (
        'litert-npu-ltx-2.5-distilled-f9_64x64-lab-none'
        '__vs__torch-eager_fp8-ltx-2.5-distilled-f9_64x64-lab-none'
    )
    json_path = os.path.join(self.out_dir, f'compare__{stem}.json')
    self.assertIn(json_path, stdout)
    with open(json_path, encoding='utf-8') as f:
      doc = json.load(f)

    self.assertEqual('t2v-bench-compare/1', doc['schema'])
    self.assertTrue(doc['comparable'])
    self.assertIsNone(doc['incomparable_reason'])
    self.assertFalse(doc['include_warmup'])
    # Warm-up clip 0 omitted -> clips 1, 2, 3 compared; O7 clip_indices/n_clips.
    self.assertEqual([1, 2, 3], doc['clip_indices'])
    self.assertEqual([1, 2, 3], [c['index'] for c in doc['clips']])
    self.assertEqual(4, doc['reference']['n_clips'])
    self.assertEqual(4, doc['test']['n_clips'])
    summary = doc['summary']
    self.assertTrue(summary['comparable'])
    self.assertEqual(3, summary['n_clips'])
    self.assertEqual(27, summary['n_frames'])
    self.assertEqual(18, summary['n_identical_frames'])
    self.assertEqual('strict', summary['parity_level'])
    self.assertEqual('strict', summary['audio_parity_level'])
    self.assertEqual(2, summary['audio']['n_identical_clips'])
    self.assertIsNotNone(summary['psnr_db']['mean'])
    self.assertIsNotNone(summary['temporal_ssim']['median'])

    # Verify strip PNG and audio PNG exist and have expected sizes.
    for idx in (1, 2, 3):
      strip_path = os.path.join(
          self.out_dir, f'strip__{stem}__clip{idx:03d}.png'
      )
      audio_path = os.path.join(
          self.out_dir, f'audio__{stem}__clip{idx:03d}.png'
      )
      self.assertTrue(os.path.isfile(strip_path))
      self.assertTrue(os.path.isfile(audio_path))
      with Image.open(strip_path) as s_img:
        w, h = s_img.size
        # Left margin (52) + 2 columns * 48 = 148; 5 rows * 48 + header > 240.
        self.assertEqual(52 + 2 * 48, w)
        self.assertGreater(h, 5 * 48)
        self.assertGreater(float(np.asarray(s_img).std()), 5.0)
      with Image.open(audio_path) as a_img:
        aw, ah = a_img.size
        self.assertEqual(512 + 16, aw)
        self.assertGreater(ah, 360)
        self.assertGreater(float(np.asarray(a_img).std()), 5.0)

  def test_all_identical_and_include_warmup_and_multi_test(self):
    ref = self.make_run('ref', self.clips, self.wavs)
    t1 = self.make_run(
        't1', self.clips, self.wavs, backend='litert', mode='npu'
    )
    t2 = self.make_run(
        't2', self.clips, self.wavs, backend='litert', mode='npu'
    )
    code, _, stderr = self.compare(
        ref, t1, t2, extra=('--include_warmup', '--thumb', '32')
    )
    self.assertEqual(0, code, stderr)
    files = sorted(os.listdir(self.out_dir))
    jsons = [f for f in files if f.endswith('.json')]
    self.assertEqual(2, len(jsons))
    self.assertTrue(jsons[1].endswith('__2.json'))
    with open(os.path.join(self.out_dir, jsons[0]), encoding='utf-8') as f:
      doc = json.load(f)
    self.assertEqual([0, 1, 2, 3], [c['index'] for c in doc['clips']])
    self.assertEqual('identical', doc['summary']['parity_level'])
    self.assertEqual('identical', doc['summary']['audio_parity_level'])
    self.assertIsNone(doc['summary']['psnr_db']['median'])
    self.assertIsNone(doc['summary']['audio']['snr_db']['median'])
    # Multi-test writes side_by_side__clip<iii>.png with 3 columns.
    sbs = os.path.join(self.out_dir, 'side_by_side__clip000.png')
    self.assertTrue(os.path.isfile(sbs))
    with Image.open(sbs) as img:
      self.assertEqual(52 + 3 * 32, img.size[0])

  def test_extra_test_clip_records_clip_indices_and_n_clips(self):
    # O7: test run with an extra clip compares ref's timed clips and records
    # both clip_indices and reference/test n_clips.
    ref = self.make_run('ref_o7', self.clips, self.wavs)
    extra_clips = list(self.clips) + [_random_clip(199, 9, 64, 64)]
    extra_wavs = list(self.wavs) + [
        _sine_wav(640.0, sample_rate=48000, num_samples=4096, channels=2)
    ]
    test = self.make_run(
        'test_o7', extra_clips, extra_wavs, backend='litert', mode='npu'
    )
    code, _, stderr = self.compare(ref, test, extra=('--thumb', '32'))
    self.assertEqual(0, code, stderr)
    (jname,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    with open(os.path.join(self.out_dir, jname), encoding='utf-8') as f:
      doc = json.load(f)
    self.assertEqual([1, 2, 3], doc['clip_indices'])
    self.assertEqual(4, doc['reference']['n_clips'])
    self.assertEqual(5, doc['test']['n_clips'])

  def test_non_canonical_contract_sets_comparable_false(self):
    for contract in (
        protocol.NOISE_CONTRACT_UPSTREAM,
        protocol.NOISE_CONTRACT_CANONICAL_VAE_RNG,
    ):
      with self.subTest(contract=contract):
        out_sub = os.path.join(self.tmp, f'out_{contract.replace("+", "_")}')
        ref = self.make_run(
            f'ref_{contract}', self.clips, self.wavs, noise_contract=contract
        )
        test = self.make_run(
            f'test_{contract}',
            [_noisy(c, 5, 20) for c in self.clips],
            self.wavs,
            backend='litert',
            mode='npu',
            noise_contract=contract,
        )
        code, _, stderr = self.run_main(
            '--ref', ref, '--test', test, '--out_dir', out_sub, '--thumb', '32'
        )
        self.assertEqual(0, code, stderr)
        (jname,) = [n for n in os.listdir(out_sub) if n.endswith('.json')]
        with open(os.path.join(out_sub, jname), encoding='utf-8') as f:
          doc = json.load(f)
        self.assertFalse(doc['comparable'])
        self.assertIn(contract, doc['incomparable_reason'])
        self.assertFalse(doc['summary']['comparable'])
        self.assertIsNone(doc['summary']['parity_level'])
        self.assertIsNone(doc['summary']['audio_parity_level'])
        # Metrics are still computed.
        self.assertIsNotNone(doc['summary']['ssim']['median'])
        self.assertIsNotNone(
            doc['summary']['audio']['log_mel_mae_db']['median']
        )

  def test_rgba_png_compared_as_rgb(self):
    ref = self.make_run('ref', self.clips, self.wavs)
    test = self.make_run(
        'test', self.clips, self.wavs, backend='litert', mode='npu'
    )
    rpath = os.path.join(test, 'result.json')
    with open(rpath, encoding='utf-8') as f:
      res = json.load(f)
    for rec, vid in zip(res['clips'], self.clips):
      digest_lines = []
      for t in range(vid.shape[0]):
        fname = f'frame_{t:05d}.png'
        fpath = os.path.join(test, rec['video_dir'], fname)
        alpha = np.full(vid[t].shape[:2] + (1,), 123, dtype=np.uint8)
        Image.fromarray(np.concatenate([vid[t], alpha], axis=2)).save(fpath)
        digest_lines.append(f'{fname} {protocol.sha256_file(fpath)}\n')
      rec['video_sha256'] = protocol.sha256_bytes(
          ''.join(digest_lines).encode()
      )
    result_mod.write_json_atomic(rpath, res)
    code, _, stderr = self.compare(ref, test, extra=('--thumb', '32'))
    self.assertEqual(0, code, stderr)
    (jname,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    with open(os.path.join(self.out_dir, jname), encoding='utf-8') as f:
      doc = json.load(f)
    self.assertEqual('identical', doc['summary']['parity_level'])

  def test_quiet_and_zero_vs_quiet_clips_end_to_end_strict_json(self):
    sr = 48000
    n = 4096
    q70 = _sine_wav(440.0, sample_rate=sr, num_samples=n, amp=0.00045)
    q110 = np.zeros((2, n), dtype=np.float64)
    q110[:, :4] = 3.0 / 32768.0
    zeros = np.zeros((2, n), dtype=np.float64)

    # Ref has -70 dBFS, -110 dBFS, and zero; test has slightly scaled quiet.
    ref_wavs = [self.wavs[0], q70, q110, zeros]
    test_wavs = [self.wavs[0], q70 * 0.9, q110 * 0.9, q110]
    ref = self.make_run('ref_q', self.clips, ref_wavs)
    test = self.make_run(
        'test_q', self.clips, test_wavs, backend='litert', mode='npu'
    )
    code, _, stderr = self.compare(ref, test, extra=('--thumb', '32'))
    self.assertEqual(0, code, stderr)
    (jname,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    with open(os.path.join(self.out_dir, jname), encoding='utf-8') as f:
      doc = protocol.loads_strict_json(f.read())
    # Must serialize cleanly as strict JSON with zero NaN/Inf.
    json.dumps(doc, allow_nan=False)
    self.assertEqual([1, 2, 3], doc['clip_indices'])
    # Clip 3 is zero ref vs quiet test -> snr_db and pearson_r are None.
    clip3_audio = doc['clips'][2]['audio']
    self.assertFalse(clip3_audio['identical'])
    self.assertIsNone(clip3_audio['snr_db'])
    self.assertIsNone(clip3_audio['pearson_r'])
    self.assertTrue(math.isfinite(clip3_audio['log_mel_mae_db']))
    # All-zero ref vs quiet test across every timed clip -> not 'identical'.
    out_z = os.path.join(self.tmp, 'compare_zq')
    ref_z = self.make_run('ref_z', self.clips, [zeros] * 4)
    test_z = self.make_run(
        'test_zq', self.clips, [q110] * 4, backend='litert', mode='npu'
    )
    code_z, _, stderr_z = self.run_main(
        '--ref', ref_z, '--test', test_z, '--out_dir', out_z, '--thumb', '32'
    )
    self.assertEqual(0, code_z, stderr_z)
    (jz,) = [n for n in os.listdir(out_z) if n.endswith('.json')]
    with open(os.path.join(out_z, jz), encoding='utf-8') as f:
      doc_z = protocol.loads_strict_json(f.read())
    json.dumps(doc_z, allow_nan=False)
    self.assertIsNone(doc_z['summary']['audio']['snr_db']['median'])
    self.assertIsNone(doc_z['summary']['audio']['pearson_r']['median'])
    self.assertEqual('loose', doc_z['summary']['audio_parity_level'])


class NotComparableTest(CompareVideosTestCase):

  def assert_exit3(self, test: str, expected_msg: str, ref: str | None = None):
    ref_dir = ref or self.make_run('ref_base', self.clips, self.wavs)
    code, stdout, stderr = self.compare(ref_dir, test)
    self.assertEqual(3, code, stderr)
    self.assertIn(expected_msg, stderr)
    self.assertEqual('', stdout)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_audio_rate_and_channel_mismatch(self):
    bad_rate = self.make_run(
        'bad_rate', self.clips, self.wavs, sample_rate=24000
    )
    self.assert_exit3(bad_rate, 'audio sample_rate is 48000')

    mono_wavs = [w[:1] for w in self.wavs]
    bad_ch = self.make_run('bad_ch', self.clips, mono_wavs)
    self.assert_exit3(bad_ch, 'audio channels is 2')

  def test_pipeline_and_noise_contract_and_content_id_mismatch(self):
    def set_upstream(res):
      res['config']['noise_contract'] = protocol.NOISE_CONTRACT_UPSTREAM

    t_nc = self.make_run('t_nc', self.clips, self.wavs, mutate=set_upstream)
    self.assert_exit3(t_nc, 'noise_contract')

    def set_cid(res):
      res['inputs']['content_id'] = 'ff' * 32

    t_cid = self.make_run('t_cid', self.clips, self.wavs, mutate=set_cid)
    self.assert_exit3(t_cid, 'content_id')

    def set_two_stage(res):
      res['config']['pipeline'] = 'two_stage'
      res['config']['steps'] = 11
      for c in res['clips']:
        c['denoise_step_ms'] = [10.0] * 11
      res['summary'] = result_mod.expected_summary(res)

    t_pipe = self.make_run(
        't_pipe', self.clips, self.wavs, mutate=set_two_stage
    )
    self.assert_exit3(t_pipe, 'pipeline')

  def test_every_config_and_clip_identity_field_mismatch_fails(self):
    # F5: every single field in _CONFIG_KEYS, prompts sha256, and _CLIP_KEYS
    # must fail comparison naming the differing field.
    ref = self.make_run('ref_fields', self.clips, self.wavs)

    def _mutate_steps(res):
      res['config']['steps'] = 4
      for c in res['clips']:
        c['denoise_step_ms'] = [10.0] * 4
        c['denoise_ms'] = 40.0
        c['exec_ms'] = (
            c['text_encode_ms']
            + c['denoise_ms']
            + c['video_vae_decode_ms']
            + c['audio_vae_decode_ms']
        )
        c['total_ms'] = (
            c['exec_ms'] + c['load_ms'] + c['unload_ms'] + c['other_ms']
        )
      res['summary'] = result_mod.expected_summary(res)

    def _mutate_prompts_sha(res):
      res['inputs']['prompts']['sha256'] = 'aa' * 32

    cli_cases = (
        ('model', lambda r: r['config'].update({'model': 'other-model'})),
        (
            'profile',
            lambda r: r['config'].update({'profile': 'f25_512x768'}),
        ),
        ('frames', lambda r: r['config'].update({'frames': 17})),
        ('height', lambda r: r['config'].update({'height': 128})),
        ('width', lambda r: r['config'].update({'width': 128})),
        ('fps', lambda r: r['config'].update({'fps': 25.0})),
        ('steps', _mutate_steps),
        ('prompts file differs', _mutate_prompts_sha),
    )
    for field, mutator in cli_cases:
      with self.subTest(config_field=field):
        tag = field.replace(' ', '_')
        test_dir = self.make_run(
            f't_cfg_{tag}', self.clips, self.wavs, mutate=mutator
        )
        self.assert_exit3(test_dir, field, ref=ref)

    # Direct compare_runs check for per-clip identity fields (result.validate
    # pins them on disk, so construct Run objects directly to isolate each).
    ref_run = compare_videos.load_run(ref)
    for clip_key, bad_val in (
        ('seed', 99),
        ('noise_slice', 99),
        ('prompt_index', 3),
    ):
      with self.subTest(clip_field=clip_key):
        test_dir = self.make_run(f't_clip_{clip_key}', self.clips, self.wavs)
        test_run = compare_videos.load_run(test_dir)
        test_run.result['clips'][1][clip_key] = bad_val
        with self.assertRaisesRegex(
            compare_videos.NotComparableError, clip_key
        ):
          compare_videos.compare_runs(ref_run, test_run)

  def test_missing_or_tampered_png_and_wav_and_failed_run(self):
    ref = self.make_run('ref_ok', self.clips, self.wavs)

    # Missing PNG frame.
    t_miss_png = self.make_run('t_miss_png', self.clips, self.wavs)
    os.remove(
        os.path.join(t_miss_png, 'outputs', 'clip_001', 'frame_00003.png')
    )
    self.assert_exit3(
        t_miss_png, 'frame_00003.png: frame file is missing', ref=ref
    )

    # Tampered PNG -> video_sha256 mismatch.
    t_mod_png = self.make_run('t_mod_png', self.clips, self.wavs)
    Image.fromarray(_random_frame(999, 64, 64)).save(
        os.path.join(t_mod_png, 'outputs', 'clip_001', 'frame_00000.png')
    )
    self.assert_exit3(t_mod_png, 'video_sha256 differs', ref=ref)

    # Tampered WAV -> audio_sha256 mismatch.
    t_mod_wav = self.make_run('t_mod_wav', self.clips, self.wavs)
    _write_wav_from_float(
        os.path.join(t_mod_wav, 'outputs', 'clip_001', 'audio.wav'),
        self.wavs[1] * 0.2,
        48000,
    )
    self.assert_exit3(t_mod_wav, 'audio_sha256 differs', ref=ref)

    # 8-bit WAV rejected even if sha256 matches.
    t_8bit = self.make_run('t_8bit', self.clips, self.wavs)
    apath = os.path.join(t_8bit, 'outputs', 'clip_001', 'audio.wav')
    with wave.open(apath, 'wb') as wf:
      wf.setnchannels(2)
      wf.setsampwidth(1)
      wf.setframerate(48000)
      wf.writeframes(bytes([128] * 400))
    rpath = os.path.join(t_8bit, 'result.json')
    with open(rpath, encoding='utf-8') as f:
      res = json.load(f)
    res['clips'][1]['audio_sha256'] = protocol.sha256_file(apath)
    result_mod.write_json_atomic(rpath, res)
    self.assert_exit3(t_8bit, '16-bit PCM WAV', ref=ref)

    # Failed run rejected.
    def fail_run(res):
      res['status'] = 'failed'
      res['error'] = result_mod.error_record('generate', RuntimeError('oom'))

    t_fail = self.make_run('t_fail', self.clips, self.wavs, mutate=fail_run)
    self.assert_exit3(t_fail, 'the run failed (oom)', ref=ref)

  def test_out_dir_is_file_and_usage_errors(self):
    ref = self.make_run('ref_u', self.clips, self.wavs)
    test = self.make_run('test_u', self.clips, self.wavs)
    file_path = os.path.join(self.tmp, 'not_a_dir')
    with open(file_path, 'w', encoding='utf-8') as f:
      f.write('keep')
    code, _, stderr = self.run_main(
        '--ref', ref, '--test', test, '--out_dir', file_path
    )
    self.assertEqual(3, code)
    self.assertIn('compare_videos: error:', stderr)

    self.assertEqual(
        2, self.run_main('--ref', ref, '--out_dir', self.out_dir)[0]
    )
    self.assertEqual(
        2,
        self.run_main(
            '--ref',
            ref,
            '--test',
            test,
            '--out_dir',
            self.out_dir,
            '--strip_frames',
            '0',
        )[0],
    )
    code_h, out_h, _ = self.run_main('--help')
    self.assertEqual(0, code_h)
    self.assertIn('--strip_frames', out_h)


if __name__ == '__main__':
  unittest.main()
