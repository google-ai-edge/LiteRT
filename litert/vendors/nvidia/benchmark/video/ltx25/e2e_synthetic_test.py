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
"""End-to-end synthetic test of the full LTX-2.5 benchmark pipeline.

Exercises:
  1. `make_ltx25_inputs`: tiny profile (`F=9, 64x64, k=8`).
  2. `bench_ltx25_torch`: two formal runs with a fake backend
     (`exec 3000 + load 700 + unload 300 = 4000 ms`, stereo 48 kHz WAV).
  3. `bench_ltx25_litert`: cold then warm formal runs with `fake_t2v_runner`
     (`exec 1000 + load 400 + unload 200 = 1600 ms`, stereo 48 kHz WAV).
  4. `compare_videos`: compares Torch vs LiteRT warm run (`t2v-bench-compare/1`
     JSON, contact strip PNGs, and audio waveform/log-mel plot PNGs).
  5. `report`: builds Markdown report and `t2v-bench-ledger/1` JSON -> verifies
     end-to-end speedup `2.50x` (band `2x to 3x`), exec speedup `3.00x`,
     `ms to reach 2x` `0.0`, and recomputes every ledger entry from its sources.
"""

import contextlib
import io
import json
import math
import os
import tempfile
from typing import Any
import unittest

import numpy as np
from PIL import Image
import torch

from litert.vendors.nvidia.benchmark.video.ltx25 import bench_ltx25_litert
from litert.vendors.nvidia.benchmark.video.ltx25 import bench_ltx25_torch
from litert.vendors.nvidia.benchmark.video.ltx25 import compare_videos
from litert.vendors.nvidia.benchmark.video.ltx25 import make_ltx25_inputs
from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import report
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import testing
from litert.vendors.nvidia.benchmark.video.ltx25 import timing

_SAMPLE_RATE = 48000
_CHANNELS = 2


def _matching_frames_u8(
    num_frames: int, height: int, width: int, seed: int
) -> np.ndarray:
  """Generates RGB frames matching `fake_t2v_runner` with a tiny +1 delta."""
  period = 64
  row_bytes = width * 3
  frames: list[np.ndarray] = []
  for frame_idx in range(num_frames):
    base = np.fromiter(
        (
            ((idx * 37 + seed * 53 + frame_idx * 17) & 0xFF)
            for idx in range((width + period) * 3)
        ),
        dtype=np.uint8,
        count=(width + period) * 3,
    )
    rows = np.empty((height, width, 3), dtype=np.uint8)
    for y in range(height):
      off = ((y * 3 + frame_idx * 5) % period) * 3
      rows[y] = base[off : off + row_bytes].reshape(width, 3)
    # Apply a +1 offset (saturated) so PSNR is finite (>48 dB) and parity is
    # 'strict' rather than bit-identical.
    frames.append(np.minimum(rows.astype(np.int16) + 1, 255).astype(np.uint8))
  return np.stack(frames, axis=0)


def _matching_audio_f32(
    num_frames: int, fps: float, seed: int
) -> np.ndarray:
  """Generates stereo 48 kHz audio matching `fake_t2v_runner` scaled 0.98x."""
  total_samples = max(1, round((num_frames / fps) * _SAMPLE_RATE))
  tile_frames = min(total_samples, max(64, _SAMPLE_RATE // 100))
  freq_base = 440.0 + 20.0 * (seed % 16)
  amp = (8000.0 / 32767.0) * 0.98
  t = np.arange(tile_frames, dtype=np.float64) / float(_SAMPLE_RATE)
  tile = np.stack(
      [
          amp * np.sin(2.0 * math.pi * (freq_base + 110.0 * ch) * t)
          for ch in range(_CHANNELS)
      ],
      axis=0,
  )
  repeats, remainder = divmod(total_samples, tile_frames)
  parts = [tile] * repeats + ([tile[:, :remainder]] if remainder else [])
  return np.concatenate(parts, axis=1).astype(np.float32)


class _SyntheticTorchBackend:
  """Deterministic fake Torch backend: exec 3000 ms + load/unload 1000 ms."""

  def __init__(self, args: Any, input_plan: Any, out_dir: str):
    self._args = args
    self._input_plan = input_plan
    self._out_dir = out_dir

  def init(self) -> dict[str, Any]:
    return {
        'init': {
            'total_ms': 1200.0,
            'import_ms': 400.0,
            'load_ms': 800.0,
            'compile_ms': None,
            'other_ms': 0.0,
        },
        'noise_contract': self._args.noise,
        'warnings': [],
        'precision': {
            'text_encoder': 'bf16',
            'transformer': 'fp8-cast',
            'upsampler': 'n/a',
            'video_vae': 'bf16',
            'audio_vae': 'bf16',
        },
        'accelerator': {
            'text_encoder': 'pytorch-eager',
            'transformer': 'pytorch-eager',
            'upsampler': 'n/a',
            'video_vae': 'pytorch-eager',
            'audio_vae': 'pytorch-eager',
        },
        'settings': {
            'pipeline': self._args.pipeline,
            'quantization': self._args.quantization,
            'offload': self._args.offload,
            'text_encoder_offload': self._args.text_encoder_offload,
            'noise': self._args.noise,
            'compile': False,
            'use_ancestral_sampler': True,
            'video_decoder_kind': 'conv',
        },
        'packages': {'torch': torch.__version__},
    }

  def generate(
      self, request: protocol.ClipRequest
  ) -> bench_ltx25_torch.ClipOutput:
    profile = self._input_plan.profile
    frames_u8 = _matching_frames_u8(
        profile.frames, profile.height, profile.width, request.seed
    )
    frames_f32 = torch.from_numpy(frames_u8.astype(np.float32) / 255.0)
    wav_f32 = _matching_audio_f32(profile.frames, profile.fps, request.seed)
    wav_tensor = torch.from_numpy(wav_f32)
    arr_f32, pcm16 = bench_ltx25_torch.waveform_to_pcm16(wav_tensor)
    pixel_stats = bench_ltx25_torch.compute_pixel_stats(frames_f32, frames_u8)
    audio_stats = bench_ltx25_torch.compute_audio_stats(arr_f32, pcm16)
    io_info = bench_ltx25_torch.write_clip_outputs(
        self._out_dir, request.index, frames_u8, pcm16, _SAMPLE_RATE
    )

    step_ms = tuple([262.5] * self._args.steps)
    ct = timing.ClipTiming(
        text_encode_ms=300.0,
        denoise_step_ms=step_ms,
        denoise_ms=2100.0,
        upscale_ms=None,
        video_vae_decode_ms=450.0,
        audio_vae_decode_ms=150.0,
        exec_ms=3000.0,
        load_ms=700.0,
        unload_ms=300.0,
        other_ms=0.0,
        total_ms=4000.0,
        stages={
            'prompt_encoder': {
                'wall_ms': 450.0,
                'load_ms': 100.0,
                'exec_ms': 300.0,
                'unload_ms': 50.0,
            },
            'stage': {
                'wall_ms': 2700.0,
                'load_ms': 400.0,
                'exec_ms': 2100.0,
                'unload_ms': 200.0,
            },
            'video_decoder': {
                'wall_ms': 600.0,
                'load_ms': 120.0,
                'exec_ms': 450.0,
                'unload_ms': 30.0,
            },
            'audio_decoder': {
                'wall_ms': 250.0,
                'load_ms': 80.0,
                'exec_ms': 150.0,
                'unload_ms': 20.0,
            },
        },
        torch_stage_peaks_mib={
            'prompt_encoder': 4100.0,
            'stage': 19500.0,
            'video_decoder': 3100.0,
            'audio_decoder': 600.0,
        },
    )
    return bench_ltx25_torch.ClipOutput(
        timing=ct,
        postprocess_ms=12.0,
        write_ms=20.0,
        video_dir=io_info['video_dir'],
        video_frames=io_info['video_frames'],
        video_sha256=io_info['video_sha256'],
        audio=io_info['audio'],
        audio_sha256=io_info['audio_sha256'],
        audio_sample_rate=io_info['audio_sample_rate'],
        audio_channels=io_info['audio_channels'],
        audio_samples=io_info['audio_samples'],
        pixel_stats=pixel_stats,
        audio_stats=audio_stats,
        degenerate=False,
    )

  def memory_stats(self) -> dict[str, Any]:
    return {
        'torch_max_memory_allocated_mib': 19500.0,
        'torch_max_memory_reserved_mib': 20200.0,
    }

  def close(self) -> None:
    pass


def _recompute_ledger_entry(
    entry: dict[str, Any], docs: dict[str, Any]
) -> float | int:
  formula = entry['formula']
  if formula == report.FORMULA_QUOTED:
    return entry['value']
  vals = [
      report.resolve_pointer(docs[src['path']], src['pointer'])
      for src in entry['sources']
  ]
  match formula:
    case report.FORMULA_IDENTITY:
      return vals[0]
    case report.FORMULA_MS_TO_S:
      return vals[0] / 1000.0
    case report.FORMULA_SUM_MS_TO_S:
      return sum(vals) / 1000.0
    case report.FORMULA_RATIO:
      return vals[0] / vals[1]
    case report.FORMULA_SPREAD_PCT:
      return (max(vals) / min(vals) - 1.0) * 100.0
    case report.FORMULA_PER_SECOND:
      return vals[0] / (vals[1] / 1000.0)
    case report.FORMULA_RTF:
      return (vals[0] / vals[1]) / (vals[2] / 1000.0)
    case report.FORMULA_MS_TO_TARGET:
      target = float(entry['params']['target'])
      return max(0.0, vals[1] - vals[0] / target)
    case _:
      raise AssertionError(f'unexpected ledger formula: {formula!r}')


class E2ESyntheticTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = tmp.name

  def _make_dummy_upstream_and_models(self) -> tuple[str, dict[str, str]]:
    ltx_dir = os.path.join(self.tmp, 'fake_ltx2')
    for rel_path in bench_ltx25_torch.UPSTREAM_FILES_SHA256:
      full = os.path.join(ltx_dir, rel_path)
      os.makedirs(os.path.dirname(full), exist_ok=True)
      with open(full, 'w', encoding='utf-8') as f:
        f.write('# placeholder\n')
    models: dict[str, str] = {}
    for name in ('dit.safetensors', 'gemma.safetensors', 'vvae.safetensors',
                 'avae.safetensors', 'bundle.bin'):
      path = os.path.join(self.tmp, name)
      with open(path, 'wb') as f:
        f.write(b'synthetic-model-bytes-' + name.encode('ascii'))
      models[name] = path
    return ltx_dir, models

  def test_full_pipeline_torch_litert_compare_and_report(self):
    inputs_dir = os.path.join(self.tmp, 'inputs_tiny')
    runs_dir = os.path.join(self.tmp, 'runs')
    cache_dir = os.path.join(self.tmp, 'litert_cache')
    compare_dir = os.path.join(self.tmp, 'compare')
    report_md = os.path.join(self.tmp, 'report.md')
    report_json = os.path.join(self.tmp, 'report.json')

    # 1. Generate tiny canonical inputs (F=9, 64x64, k=8).
    with contextlib.redirect_stdout(io.StringIO()):
      code = make_ltx25_inputs.main([
          '--out_dir',
          inputs_dir,
          '--frames',
          '9',
          '--size',
          '64x64',
          '--k',
          '8',
      ])
    self.assertEqual(0, code)
    protocol.verify_inputs(inputs_dir)

    ltx_dir, models = self._make_dummy_upstream_and_models()
    smi_argv = testing.program_argv('fake_nvidia_smi')
    runner_argv = testing.program_argv('fake_t2v_runner')

    def smi_flags() -> list[str]:
      flags: list[str] = []
      for item in smi_argv:
        flags.extend(['--nvidia_smi_cmd', item])
      return flags

    # 2. Run PyTorch driver twice with fake backend (4000 ms e2e, 3000 ms exec).
    torch_dirs = [
        os.path.join(runs_dir, 'torch_1'),
        os.path.join(runs_dir, 'torch_2'),
    ]
    for out_dir in torch_dirs:
      argv = [
          '--ltx_dir', ltx_dir,
          '--allow_unpinned_upstream',
          '--transformer', models['dit.safetensors'],
          '--text_encoder', models['gemma.safetensors'],
          '--video_vae', models['vvae.safetensors'],
          '--audio_vae', models['avae.safetensors'],
          '--inputs_dir', inputs_dir,
          '--out_dir', out_dir,
          '--num_warmup', '2',
          '--num_timed', '5',
          '--env_name', 'lab',
          '--vram_interval_ms', '50',
          '--no_capture_console',
          *smi_flags(),
      ]
      with contextlib.redirect_stdout(io.StringIO()):
        rc = bench_ltx25_torch.main(
            argv, backend_factory=_SyntheticTorchBackend
        )
      self.assertEqual(0, rc)
      res = result_mod.load_result(os.path.join(out_dir, 'result.json'))
      self.assertTrue(res['summary']['formal'])
      self.assertAlmostEqual(4000.0, res['summary']['e2e_ms']['median'])
      self.assertAlmostEqual(3000.0, res['summary']['exec_ms']['median'])
      wav0 = os.path.join(out_dir, res['clips'][0]['audio'])
      self.assertEqual(
          bench_ltx25_litert.wav_audio_stats(wav0),
          res['clips'][0]['audio_stats'],
      )

    # 3. Run LiteRT driver cold then warm (1600 ms e2e, 1000 ms exec).
    litert_cold = os.path.join(runs_dir, 'litert_cold')
    litert_warm = os.path.join(runs_dir, 'litert_warm')
    for cache_state, out_dir in (('cold', litert_cold), ('warm', litert_warm)):
      argv = [
          '--runner', runner_argv[-1],
          '--model_path', models['bundle.bin'],
          '--inputs_dir', inputs_dir,
          '--out_dir', out_dir,
          '--runner_cache_dir', cache_dir,
          '--cache_state', cache_state,
          '--num_warmup', '2',
          '--num_timed', '5',
          '--env_name', 'lab',
          '--vram_interval_ms', '50',
          '--no_capture_console',
          *smi_flags(),
      ]
      for prefix_item in runner_argv[:-1]:
        argv.extend(['--runner_prefix', prefix_item])
      with contextlib.redirect_stdout(io.StringIO()):
        rc = bench_ltx25_litert.main(argv)
      self.assertEqual(0, rc)
      res = result_mod.load_result(os.path.join(out_dir, 'result.json'))
      self.assertTrue(res['summary']['formal'])
      self.assertAlmostEqual(1600.0, res['summary']['e2e_ms']['median'])
      self.assertAlmostEqual(1000.0, res['summary']['exec_ms']['median'])

    # 4. Compare Torch vs LiteRT warm run -> JSON + strip PNGs + audio PNGs.
    with contextlib.redirect_stdout(io.StringIO()):
      cmp_rc = compare_videos.main([
          '--ref', torch_dirs[1],
          '--test', litert_warm,
          '--inputs_dir', inputs_dir,
          '--out_dir', compare_dir,
          '--strip_frames', '5',
          '--thumb', '32',
      ])
    self.assertEqual(0, cmp_rc)
    cmp_files = sorted(os.listdir(compare_dir))
    jsons = [
        f
        for f in cmp_files
        if f.startswith('compare__') and f.endswith('.json')
    ]
    self.assertEqual(1, len(jsons))
    with open(os.path.join(compare_dir, jsons[0]), encoding='utf-8') as f:
      cmp_doc = json.load(f)
    self.assertTrue(cmp_doc['comparable'])
    self.assertEqual('strict', cmp_doc['summary']['parity_level'])
    self.assertEqual('strict', cmp_doc['summary']['audio_parity_level'])

    strip_pngs = [
        f for f in cmp_files if f.startswith('strip__') and f.endswith('.png')
    ]
    audio_pngs = [
        f for f in cmp_files if f.startswith('audio__') and f.endswith('.png')
    ]
    self.assertEqual(5, len(strip_pngs))
    self.assertEqual(5, len(audio_pngs))
    for png in strip_pngs + audio_pngs:
      with Image.open(os.path.join(compare_dir, png)) as img:
        self.assertGreater(img.size[0], 0)
        self.assertGreater(img.size[1], 0)

    # 5. Generate report + ledger and verify speedups, band, and recomputation.
    with contextlib.redirect_stdout(io.StringIO()):
      rep_rc = report.main([
          '--results', runs_dir,
          '--compare', compare_dir,
          '--out', report_md,
          '--ledger', report_json,
      ])
    self.assertEqual(0, rep_rc)

    with open(report_md, encoding='utf-8') as f:
      md_text = f.read()
    with open(report_json, encoding='utf-8') as f:
      ledger = json.load(f)

    self.assertEqual(report.LEDGER_SCHEMA, ledger['schema'])
    self.assertIn('2.50x', md_text)
    self.assertIn('2x to 3x', md_text)
    self.assertIn('3.00x', md_text)
    self.assertIn('0.0 ms', md_text)
    self.assertIn('video strict, audio strict', md_text)

    # Verify specific speedup & ms-to-2x entries in the ledger.
    claim_entries = {
        e['column']: e
        for e in ledger['entries']
        if e['section'] == 'Claim and target band'
    }
    e2e_claim = claim_entries['speedup vs eager (end to end)']
    exec_claim = claim_entries['speedup vs eager (exec)']
    step_claim = claim_entries['speedup vs eager (denoise step)']
    ms2x_claim = claim_entries['ms to reach 2x']
    self.assertAlmostEqual(2.5, e2e_claim['value'], places=9)
    self.assertEqual('2.50x', e2e_claim['text'])
    self.assertAlmostEqual(3.0, exec_claim['value'], places=9)
    self.assertEqual('3.00x', exec_claim['text'])
    self.assertAlmostEqual(3.0, step_claim['value'], places=9)
    self.assertAlmostEqual(0.0, ms2x_claim['value'], places=9)

    # Every ledger entry recomputes cleanly from disk and appears in report.md.
    loaded_docs: dict[str, Any] = {}
    self.assertGreater(len(ledger['entries']), 40)
    for entry in ledger['entries']:
      for src in entry['sources']:
        path = src['path']
        if src['pointer'] is not None and path not in loaded_docs:
          with open(path, encoding='utf-8') as f:
            loaded_docs[path] = json.load(f)
      recomputed = _recompute_ledger_entry(entry, loaded_docs)
      self.assertAlmostEqual(
          float(recomputed), float(entry['value']), places=9, msg=str(entry)
      )
      self.assertIn(entry['text'], md_text, msg=str(entry))


if __name__ == '__main__':
  unittest.main()
