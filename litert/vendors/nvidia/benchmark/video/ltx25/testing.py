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
"""Helpers shared by the tests of the LTX-2.5 benchmark (stdlib only)."""

from collections.abc import Callable, Sequence
import dataclasses
import hashlib
import os
import shutil
import struct
import sys
from typing import Any
import wave
import zlib

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_PATH = os.path.join(_PACKAGE_DIR, protocol.PROMPTS_NAME)


def program_argv(name: str) -> list[str]:
  """Returns the argv prefix that runs testdata/<name>.py as a program.

  Args:
    name: Name of the fake program, for example 'fake_nvidia_smi'.

  Returns:
    The built binary `<package dir>/<name>` if it exists (under Bazel, from
    the `data` of the test); otherwise the interpreter followed by the script
    `<package dir>/testdata/<name>.py`.

  Raises:
    RuntimeError: If there is neither a built binary nor an interpreter.
  """
  # abspath, not realpath: under Bazel the package directory is a tree of
  # symlinks, and the built binary lives in that tree, not at their targets.
  binary = os.path.join(_PACKAGE_DIR, name)
  script = os.path.join(_PACKAGE_DIR, 'testdata', f'{name}.py')
  if os.path.isfile(binary):
    return [binary]
  if sys.executable:
    return [sys.executable, script]
  raise RuntimeError(
      f'cannot run the test program {name}: there is no built binary at'
      f' {binary} and no Python executable to run {script}'
  )


def write_tiny_inputs(
    directory: str,
    profile: protocol.Profile | None = None,
    k: int = 8,
    prompts_path: str = PROMPTS_PATH,
) -> dict[str, Any]:
  """Writes a small verified LTX-2.5 inputs directory using stdlib only.

  Args:
    directory: Directory to write. It is created when it is missing.
    profile: Clip profile of the inputs. None uses a profile of 9 frames of
      64x64 pixels at 24 fps.
    k: Number of clip slices in the noise files.
    prompts_path: Prompt file to copy into the directory.

  Returns:
    The manifest that was written.
  """
  prof = profile or protocol.make_profile(9, 64, 64, 24.0)
  os.makedirs(directory, exist_ok=True)
  dst_prompts = os.path.join(directory, protocol.PROMPTS_NAME)
  shutil.copyfile(prompts_path, dst_prompts)
  shapes = protocol.expected_noise_shapes(prof, k)
  for file_index, (filename, shape) in enumerate(shapes.items()):
    count = 1
    for dim in shape:
      count *= dim
    values = (
        ((file_index + 1) * 0.1 + (idx % 17 - 8) * 0.05) for idx in range(count)
    )
    protocol.write_npy_f4(os.path.join(directory, filename), shape, values)
  entries = [
      protocol.manifest_entry(directory, protocol.PROMPTS_NAME, 'prompts')
  ]
  for filename in protocol.NOISE_FILES:
    entries.append(protocol.manifest_entry(directory, filename, 'noise'))
  manifest = protocol.build_manifest(prof, k, entries, tools={'test': 'stdlib'})
  protocol.write_manifest(directory, manifest)
  return manifest


def _png_chunk(kind: bytes, data: bytes) -> bytes:
  """Returns one PNG chunk: length, type, data and CRC."""
  body = kind + data
  return (
      struct.pack('>I', len(data))
      + body
      + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)
  )


def write_png_rgb(
    path: str,
    width: int,
    height: int,
    pixel_fn: Callable[[int, int], tuple[int, int, int]] | None = None,
) -> None:
  """Writes a valid 8-bit RGB PNG file using the standard library.

  Args:
    path: File to write. Its directory is created when it is missing.
    width: Image width in pixels.
    height: Image height in pixels.
    pixel_fn: Returns the `(red, green, blue)` value of the pixel at
      `(x, y)`. None draws a fixed gradient pattern.
  """
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  rows = bytearray()
  for y in range(height):
    rows.append(0)
    for x in range(width):
      if pixel_fn is None:
        r = (x * 19 + y * 7) % 256
        g = (x * 5 + y * 23) % 256
        b = (x * 11 + y * 13) % 256
      else:
        r, g, b = pixel_fn(x, y)
      rows.extend((r & 0xFF, g & 0xFF, b & 0xFF))
  ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  data = (
      b'\x89PNG\r\n\x1a\n'
      + _png_chunk(b'IHDR', ihdr)
      + _png_chunk(b'IDAT', zlib.compress(bytes(rows)))
      + _png_chunk(b'IEND', b'')
  )
  with open(path, 'wb') as f:
    f.write(data)


def write_wav_pcm16(
    path: str,
    sample_rate: int,
    channels: int,
    samples: Sequence[int],
) -> None:
  """Writes a PCM16 WAV file from interleaved int16 samples (stdlib only)."""
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with wave.open(path, 'wb') as wf:
    wf.setnchannels(channels)
    wf.setsampwidth(2)
    wf.setframerate(sample_rate)
    wf.writeframes(struct.pack(f'<{len(samples)}h', *samples))


def make_result(
    backend: str = 'torch',
    mode: str = 'eager_fp8',
    variant: str | None = None,
    model: str = protocol.MODEL,
    pipeline: str = protocol.FORMAL_PIPELINE,
    profile: protocol.Profile | None = None,
    env_name: str = 'lab',
    cache_state: str = 'none',
    num_warmup: int = 2,
    num_timed: int = 5,
    steps: int | None = None,
    noise_contract: str = protocol.NOISE_CONTRACT_CANONICAL,
    exec_ms: float = 3000.0,
    load_ms: float | None = 700.0,
    unload_ms: float | None = 300.0,
    init_ms: float = 1500.0,
    gpu_name: str = 'Fake GPU 9000',
    peak_minus_idle_mib: int = 18000,
    finished_utc: str = '2026-01-02T03:05:05Z',
    content_id: str | None = None,
) -> dict[str, Any]:
  """Builds a synthetic valid `t2v-bench-result/1` result dictionary."""
  prof = profile or protocol.PRESETS['f25_512x768']
  resolved_steps = (
      protocol.FORMAL_STEPS[pipeline] if steps is None else steps
  )
  cid = content_id or ('cc' * 32)
  res = result_mod.empty_result()
  config = res['config']
  config.update({
      'backend': backend,
      'mode': mode,
      'variant': variant,
      'model': model,
      'pipeline': pipeline,
      'profile': prof.name,
      'frames': prof.frames,
      'height': prof.height,
      'width': prof.width,
      'fps': prof.fps,
      'steps': resolved_steps,
      'cfg_scale': 1.0,
      'batch': 1,
      'num_warmup': num_warmup,
      'num_timed': num_timed,
      'noise_contract': noise_contract,
      'env_name': env_name,
      'cache_state': cache_state,
      'deviations': ['E1', 'E2', 'E3'] if backend == 'torch' else [],
  })
  tv = protocol.video_tokens(prof)
  ta = protocol.audio_tokens(prof)
  res['inputs'].update({
      'dir': f'/inputs/{prof.name}',
      'manifest_sha256': 'aa' * 32,
      'content_id': cid,
      'k': 8,
      'profile': dataclasses.asdict(prof),
      'prompts': {
          'path': f'/inputs/{prof.name}/prompts.txt',
          'sha256': protocol.PROMPTS_SHA256,
          'count': protocol.NUM_PROMPTS,
      },
      'files': {
          'video_init_noise': {
              'file': protocol.VIDEO_INIT_NOISE_FILE,
              'sha256': '11' * 32,
              'shape': [8, tv, protocol.TOKEN_DIM],
          },
          'audio_init_noise': {
              'file': protocol.AUDIO_INIT_NOISE_FILE,
              'sha256': '22' * 32,
              'shape': [8, ta, protocol.TOKEN_DIM],
          },
          'video_step_noise': {
              'file': protocol.VIDEO_STEP_NOISE_FILE,
              'sha256': '33' * 32,
              'shape': [8, 7, tv, protocol.TOKEN_DIM],
          },
          'audio_step_noise': {
              'file': protocol.AUDIO_STEP_NOISE_FILE,
              'sha256': '44' * 32,
              'shape': [8, 7, ta, protocol.TOKEN_DIM],
          },
      },
      'model': {'name': model},
  })
  cfg_id = protocol.config_id(
      backend, mode, variant, model, prof.name, env_name, cache_state
  )
  res['run'].update({
      'run_id': f'run-{cfg_id}-{finished_utc}',
      'config_id': cfg_id,
      'input_fingerprint': result_mod.input_fingerprint(config, res['inputs']),
      'script': f'bench_ltx25_{backend}.py',
      'argv': [],
      'started_utc': '2026-01-02T03:04:05Z',
      'finished_utc': finished_utc,
      'hostname': 'testhost',
      'attempt': 1,
  })
  res['software'].update({
      'python': '3.12.0',
      'platform': 'Linux',
      'bench_files': {'protocol.py': 'ab' * 32, 'prompts.txt': 'cd' * 32},
  })
  res['gpu'].update({
      'index': 0,
      'name': gpu_name,
      'driver_version': '550.163.01',
      'memory_total_mib': 24564,
      'start': {'memory_used_mib': 500, 'compute_apps': []},
      'end': {'memory_used_mib': 500, 'compute_apps': []},
  })
  res['init'].update({'total_ms': init_ms})

  for index in range(num_warmup + num_timed):
    scale = 2.0 if index < num_warmup else 1.0
    text_ms = scale * 0.1 * exec_ms
    denoise_ms = scale * 0.7 * exec_ms
    step_ms = [denoise_ms / resolved_steps for _ in range(resolved_steps)]
    upscale_ms = scale * 0.05 * exec_ms if pipeline == 'two_stage' else None
    vid_ms = scale * (0.1 if pipeline == 'two_stage' else 0.15) * exec_ms
    aud_ms = scale * 0.05 * exec_ms
    clip_exec = (
        text_ms + denoise_ms + (upscale_ms or 0.0) + vid_ms + aud_ms
    )
    clip_load = None if load_ms is None else scale * load_ms
    clip_unload = None if unload_ms is None else scale * unload_ms
    clip_other = (
        0.0
        if (clip_load is not None and clip_unload is not None)
        else None
    )
    clip_total = clip_exec + (clip_load or 0.0) + (clip_unload or 0.0)
    stage_peaks = None
    if backend == 'torch':
      stage_peaks = {
          'prompt_encoder': 4000.0,
          'stage': 18000.0,
          'video_decoder': 3000.0,
          'audio_decoder': 500.0,
      }
    res['clips'].append({
        'index': index,
        'kind': 'warmup' if index < num_warmup else 'timed',
        'seed': index,
        'noise_slice': index,
        'prompt_index': index % protocol.NUM_PROMPTS,
        'prompt_sha256': hashlib.sha256(f'p{index}'.encode()).hexdigest(),
        'text_encode_ms': text_ms,
        'denoise_step_ms': step_ms,
        'denoise_ms': denoise_ms,
        'upscale_ms': upscale_ms,
        'video_vae_decode_ms': vid_ms,
        'audio_vae_decode_ms': aud_ms,
        'exec_ms': clip_exec,
        'load_ms': clip_load,
        'unload_ms': clip_unload,
        'other_ms': clip_other,
        'total_ms': clip_total,
        'stages': {},
        'postprocess_ms': 10.0,
        'write_ms': 25.0,
        'video_dir': f'outputs/clip_{index:03d}',
        'video_frames': prof.frames,
        'video_sha256': f'{index + 100:064x}',
        'audio': f'outputs/clip_{index:03d}/audio.wav',
        'audio_sha256': f'{index + 200:064x}',
        'audio_sample_rate': 24000,
        'audio_channels': 2,
        'audio_samples': round(prof.frames / prof.fps * 24000),
        'pixel_stats': {
            'mean': 120.0,
            'std': 45.0,
            'min': 0,
            'max': 255,
            'finite': True,
        },
        'audio_stats': {'rms_dbfs': -18.0, 'peak': 0.5, 'finite': True},
        'degenerate': False,
        'quiet_audio': False,
        'torch_stage_peaks_mib': stage_peaks,
        'extra': {},
    })

  res['vram'].update({
      'method': 'nvidia-smi',
      'interval_ms': 100,
      'idle_mib': 500,
      'peak_mib': 500 + peak_minus_idle_mib,
      'peak_minus_idle_mib': peak_minus_idle_mib,
      'peak_init_minus_idle_mib': peak_minus_idle_mib - 500,
      'peak_generate_minus_idle_mib': peak_minus_idle_mib,
      'idle_utilization_pct_max': 0,
      'n_samples': 600,
      'achieved_hz': 9.9,
      'max_gap_ms': 130.0,
      'max_recv_gap_ms': 130.0,
      'clock': 'nvidia-smi',
      'rate_ok': True,
      'bad_lines': 0,
      'samples_csv': 'vram_samples.csv',
      'tracked_pids': [4242],
      'process_peak_mib': peak_minus_idle_mib - 100,
      'others_min_mib': 0,
      'others_max_mib': 0,
      'process_n_samples': 600,
      'process_samples_csv': 'vram_process_samples.csv',
  })
  if cache_state != result_mod.CACHE_NONE:
    res['cache'] = {
        'dir': '/cache/config',
        'state': cache_state,
        'files_before': [],
        'files_after': [{'path': 'runtime.cache', 'bytes': 12}],
    }
  res['status'] = result_mod.STATUS_OK
  res['summary'] = result_mod.expected_summary(res)
  return res
