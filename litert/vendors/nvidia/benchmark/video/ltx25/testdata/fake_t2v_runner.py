#!/usr/bin/env python3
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
"""Stand-in for the LiteRT LTX-2.5 T2V runner in benchmark tests.

Accepts the flags `bench_ltx25_litert.py` passes (from
`protocol.DEFAULT_RUNNER_ARGV`), writes deterministic RGB PNG frames
(`outputs/clip_<iii>/frame_<00000..F-1>.png`) and a PCM16 WAV file
(`outputs/clip_<iii>/audio.wav`) per clip, and prints `OMNI_T2V_CONFIG`,
`OMNI_T2V_STAGE`, and `OMNI_T2V_TIMING` v0 lines on stdout.

Default timings per clip are fixed numbers suitable for end-to-end tests:
  exec_ms = 1000.0 (text_encode 100, denoise 700, upscale 0 or 50,
                    video_vae_decode 150 or 100, audio_vae_decode 50)
  load_ms = 400.0 (stage1 100, stage2 200, stage3 100)
  unload_ms = 200.0 (stage1 50, stage2 100, stage3 50)
  total_ms = 1600.0

A cold run on an empty `--cache_dir` writes a fake engine file, logs a
`compiling partition` line on stderr, and reports `init_ms = 500.0`. A warm
run that finds the engine file reports `init_ms = 50.0`.

Standard library only; imports nothing from the benchmark package.
"""

import argparse
import array
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import wave
import zlib

_LOG_PREFIX = 'I0000 00:00:1797024843.980826 1369899 t2v_runner.cc:123] '
_ENGINE_FILE = os.path.join('nvidia', 'aot', 'fake_ltx25_engine.bin')
_COLD_INIT_MS = 500.0
_WARM_INIT_MS = 50.0


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
  body = kind + payload
  return (
      struct.pack('>I', len(payload))
      + body
      + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)
  )


def _log(text: str) -> None:
  print(text, file=sys.stderr, flush=True)


def _write_png(
    path: str,
    width: int,
    height: int,
    seed: int,
    frame_index: int,
    flat: bool = False,
    corrupt: bool = False,
) -> None:
  """Writes a deterministic 8-bit RGB PNG using only the standard library."""
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  row_bytes = width * 3
  if flat:
    single_row = b'\x00' + bytes((128,)) * row_bytes
    rows = single_row * height
  else:
    # Build a shifted deterministic stripe/gradient base row once per frame so
    # pixel std is high (~74 >> 2.0), frames differ, and zlib compresses fast.
    period = 64
    base = bytes(
        ((idx * 37 + seed * 53 + frame_index * 17) & 0xFF)
        for idx in range((width + period) * 3)
    )
    row_list = [
        b'\x00'
        + base[
            ((y * 3 + frame_index * 5) % period) * 3 : (
                ((y * 3 + frame_index * 5) % period) * 3 + row_bytes
            )
        ]
        for y in range(height)
    ]
    rows = b''.join(row_list)
  ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  idata = b'not a zlib stream' if corrupt else zlib.compress(rows, 1)
  with open(path, 'wb') as f:
    f.write(b'\x89PNG\r\n\x1a\n')
    f.write(_png_chunk(b'IHDR', ihdr))
    f.write(_png_chunk(b'IDAT', idata))
    f.write(_png_chunk(b'IEND', b''))


def _write_wav(
    path: str,
    sample_rate: int,
    channels: int,
    num_frames: int,
    seed: int,
    *,
    silent: bool = False,
    quiet_mode: str = '',
    eight_bit: bool = False,
    corrupt: bool = False,
    truncate: bool = False,
) -> None:
  """Writes a deterministic WAV file (PCM16 stereo by default) using stdlib."""
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  if corrupt:
    with open(path, 'wb') as f:
      f.write(b'not a valid wav file')
    return
  sampwidth = 1 if eight_bit else 2
  if num_frames == 0:
    payload = b''
  elif eight_bit:
    payload = bytes((128,)) * (num_frames * channels)
  elif silent:
    payload = bytes(num_frames * channels * 2)
  elif quiet_mode == '110db':
    # Sparse 3-LSB impulse: peak ~0.0000916 (~0.0001), rms ~-110.8 dBFS.
    nonzero_frames = max(1, min(num_frames, round(num_frames / 1000.0)))
    pulse = array.array('h', [3] * (nonzero_frames * channels))
    if sys.byteorder == 'big':
      pulse.byteswap()
    payload = pulse.tobytes() + bytes(
        (num_frames - nonzero_frames) * channels * 2
    )
  else:
    # Build a short repeating tile of stereo/mono sine waves for fast writing.
    tile_frames = min(num_frames, max(64, sample_rate // 100))
    freq_base = 440.0 + 20.0 * (seed % 16)
    amplitude = 14.0 if quiet_mode == '70db' else 8000.0
    tile = array.array('h')
    two_pi = 2.0 * math.pi
    for i in range(tile_frames):
      t = i / float(sample_rate)
      for ch in range(channels):
        freq = freq_base + 110.0 * ch
        sample = int(round(amplitude * math.sin(two_pi * freq * t)))
        tile.append(max(-32768, min(32767, sample)))
    if sys.byteorder == 'big':
      tile.byteswap()
    tile_bytes = tile.tobytes()
    frame_stride = channels * 2
    repeats, remainder = divmod(num_frames, tile_frames)
    payload = tile_bytes * repeats + tile_bytes[: remainder * frame_stride]

  with wave.open(path, 'wb') as wf:
    wf.setnchannels(channels)
    wf.setsampwidth(sampwidth)
    wf.setframerate(sample_rate)
    wf.writeframes(payload)

  if truncate and os.path.getsize(path) > 48:
    with open(path, 'r+b') as f:
      f.truncate(os.path.getsize(path) - 16)


def _parse_size(text: str) -> tuple[int, int]:
  parts = text.lower().split('x')
  if len(parts) != 2:
    raise ValueError(f'expected WxH, got {text!r}')
  return int(parts[0]), int(parts[1])


def _parse_args(argv: list[str]) -> argparse.Namespace:
  """Parses CLI flags for the fake T2V runner."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model_name', default='ltx25')
  parser.add_argument('--model_path', default='')
  parser.add_argument('--backend', default='npu')
  parser.add_argument('--litert_dispatch_lib_dir', default='')
  parser.add_argument('--cache_dir', default='')
  parser.add_argument('--pipeline', default='one_stage')
  parser.add_argument('--prompts_file', default='')
  parser.add_argument('--width', type=int, default=64)
  parser.add_argument('--height', type=int, default=64)
  parser.add_argument('--num_frames', type=int, default=9)
  parser.add_argument('--fps', type=float, default=24.0)
  parser.add_argument('--steps', type=int, default=8)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--num_videos', type=int, default=1)
  parser.add_argument('--init_video_noise_path', default='')
  parser.add_argument('--init_audio_noise_path', default='')
  parser.add_argument('--step_video_noise_path', default='')
  parser.add_argument('--step_audio_noise_path', default='')
  parser.add_argument('--output_dir', default='outputs')

  # Timing & media customization flags.
  parser.add_argument('--fake_exec_ms', type=float, default=1000.0)
  parser.add_argument('--fake_load_ms', type=float, default=400.0)
  parser.add_argument('--fake_unload_ms', type=float, default=200.0)
  parser.add_argument('--fake_other_ms', type=float, default=0.0)
  parser.add_argument('--fake_per_clip_delta_ms', type=float, default=0.0)
  parser.add_argument('--fake_audio_sample_rate', type=int, default=48000)
  parser.add_argument('--fake_audio_channels', type=int, default=2)
  parser.add_argument('--fake_stage_events', type=int, default=4)

  # Failure and protocol testing switches.
  parser.add_argument('--fake_fail_at', type=int, default=-1)
  parser.add_argument('--fake_bad_json_at', type=int, default=-1)
  parser.add_argument('--fake_bad_config_json', action='store_true')
  parser.add_argument('--fake_invalid_timing_at', type=int, default=-1)
  parser.add_argument('--fake_wrong_seed_at', type=int, default=-1)
  parser.add_argument('--fake_wrong_steps_len_at', type=int, default=-1)
  parser.add_argument('--fake_drop_line_at', type=int, default=-1)
  parser.add_argument('--fake_extra_line', action='store_true')
  parser.add_argument('--fake_sleep_ms', type=int, default=0)
  parser.add_argument('--fake_spawn_grandchild_s', type=float, default=0.0)
  parser.add_argument('--fake_grandchild_pid_file', default='')
  parser.add_argument('--fake_log_prefix', action='store_true')
  parser.add_argument('--fake_lookalike_lines', action='store_true')
  parser.add_argument('--fake_extra_keys', action='store_true')
  parser.add_argument('--fake_config_labels', action='store_true')
  parser.add_argument('--fake_no_config', action='store_true')
  parser.add_argument('--fake_graph_not_accelerated', action='store_true')
  parser.add_argument('--fake_varying_init_ms', action='store_true')
  parser.add_argument('--fake_missing_frame_at', type=int, default=-1)
  parser.add_argument('--fake_extra_frame_at', type=int, default=-1)
  parser.add_argument('--fake_wrong_frame_size', default='')
  parser.add_argument('--fake_flat_png', action='store_true')
  parser.add_argument('--fake_corrupt_png_at', type=int, default=-1)
  parser.add_argument('--fake_unreadable_png_at', type=int, default=-1)
  parser.add_argument('--fake_missing_wav_at', type=int, default=-1)
  parser.add_argument('--fake_wav_8bit', action='store_true')
  parser.add_argument('--fake_wav_sample_rate', type=int, default=0)
  parser.add_argument('--fake_empty_wav', action='store_true')
  parser.add_argument('--fake_corrupt_wav_at', type=int, default=-1)
  parser.add_argument('--fake_truncated_wav_at', type=int, default=-1)
  parser.add_argument('--fake_silent_audio', action='store_true')
  parser.add_argument('--fake_quiet_audio', action='store_true')
  parser.add_argument('--fake_quiet_audio_at', type=int, default=-1)
  parser.add_argument('--fake_missing_key', default='')
  parser.add_argument('--fake_schema_version', type=int, default=0)
  parser.add_argument('--fake_omit_stage_loads', action='store_true')
  parser.add_argument('--fake_partial_stage_loads', action='store_true')
  parser.add_argument('--fake_nan_config', action='store_true')
  parser.add_argument('--fake_nan_extra_at', type=int, default=-1)
  parser.add_argument('--fake_total_below_exec_at', type=int, default=-1)
  return parser.parse_args(argv)


def _config_line(args: argparse.Namespace) -> str:
  """Builds the `OMNI_T2V_CONFIG` line emitted by the fake runner."""
  if args.fake_bad_config_json:
    return 'OMNI_T2V_CONFIG {"model_name":'
  config: dict[str, object] = {
      'model_name': args.model_name,
      'model_path': args.model_path,
      'backend': args.backend,
      'cache_dir': args.cache_dir,
      'litert_dispatch_lib_dir': args.litert_dispatch_lib_dir,
      'pipeline': args.pipeline,
      'width': args.width,
      'height': args.height,
      'num_frames': args.num_frames,
      'fps': args.fps,
      'steps': args.steps,
      'seed': args.seed,
      'num_videos': args.num_videos,
      'prompts_file': args.prompts_file,
      'init_video_noise_path': args.init_video_noise_path,
      'init_audio_noise_path': args.init_audio_noise_path,
      'step_video_noise_path': args.step_video_noise_path,
      'step_audio_noise_path': args.step_audio_noise_path,
      'output_dir': args.output_dir,
      'nvidia_env': {
          key: value
          for key, value in sorted(os.environ.items())
          if key.startswith('LITERT_NVIDIA_')
      },
  }
  if args.fake_config_labels:
    config['precision'] = {
        'text_encoder': 'int4',
        'transformer': 'int4',
        'upsampler': 'none',
        'video_vae': 'fp16',
        'audio_vae': 'fp16',
    }
    config['accelerator'] = {
        'text_encoder': 'tensorrt-rtx',
        'transformer': 'tensorrt-rtx',
        'upsampler': 'none',
        'video_vae': 'tensorrt-rtx',
        'audio_vae': 'tensorrt-rtx',
    }
    config['settings'] = {
        'cuda_graphs': 'off',
        'stage_lifecycle': 'sequential',
    }
  if args.fake_nan_config:
    config['scale'] = float('inf')
  line = 'OMNI_T2V_CONFIG ' + json.dumps(
      config, separators=(',', ':'), allow_nan=True
  )
  return _LOG_PREFIX + line if args.fake_log_prefix else line


def _init(args: argparse.Namespace) -> float:
  """Emulates TensorRT-RTX engine creation/mapping; returns `init_ms`."""
  _log(
      'INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version'
      ' 9.9.9.9 (headers 9.9.9.1) library=/fake/sdk/lib/libtensorrt_rtx.so.9'
  )
  engine_path = os.path.join(args.cache_dir, _ENGINE_FILE)
  cold = not (args.cache_dir and os.path.isfile(engine_path))
  if cold:
    _log(
        'INFO: [compiler_plugin.cc:2594] NVIDIA TensorRT-RTX compiling'
        ' partition 1/1 with 512 ops'
    )
    _log(
        'INFO: [tensorrt_logger.h:35] TensorRT: Engine generation completed'
        ' in 1.25 seconds.'
    )
    if args.cache_dir:
      os.makedirs(os.path.dirname(engine_path), exist_ok=True)
      with open(engine_path, 'wb') as f:
        f.write(b'fake ltx25 engine')
      _log(
          'INFO: [compiler_plugin.cc:1190] NVIDIA TensorRT-RTX persisted AOT'
          f' artifact 1/1: artifact_bytes=17 path={engine_path}'
      )
  else:
    _log(
        'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT'
        f' artifact for tensorrt_partition_0 (path={engine_path})'
    )
  for name, accelerated in (
      ('ltx25_textenc_0', not args.fake_graph_not_accelerated),
      ('ltx25_dit_0', True),
      ('ltx25_video_vae_0', True),
      ('ltx25_audio_vae_0', True),
  ):
    graph = json.dumps(
        {'name': name, 'fully_accelerated': accelerated}, separators=(',', ':')
    )
    _log(f'{_LOG_PREFIX}OMNI_NPU_GRAPH {graph}')
  _log('INFO: [dispatch_api.cc:1] NVIDIA dispatch engine uses CUDA graphs: no')
  return _COLD_INIT_MS if cold else _WARM_INIT_MS


def _build_timing(
    args: argparse.Namespace, index: int, seed: int, init_ms: float
) -> dict[str, object]:
  """Constructs a Swarm F v0 timing dictionary for clip `index`."""
  delta = args.fake_per_clip_delta_ms * index
  exec_total = args.fake_exec_ms + delta
  text_encode_ms = round(exec_total * 0.10, 6)
  denoise_ms = round(exec_total * 0.70, 6)
  if args.pipeline == 'two_stage':
    upscale_ms = round(exec_total * 0.05, 6)
    video_vae_decode_ms = round(exec_total * 0.10, 6)
  else:
    upscale_ms = 0.0
    video_vae_decode_ms = round(exec_total * 0.15, 6)
  audio_vae_decode_ms = round(
      exec_total
      - text_encode_ms
      - denoise_ms
      - upscale_ms
      - video_vae_decode_ms,
      6,
  )
  step_ms = [denoise_ms / args.steps for _ in range(args.steps)]
  if index == args.fake_wrong_steps_len_at and len(step_ms) > 1:
    step_ms = step_ms[:-1]

  load_total = args.fake_load_ms
  unload_total = args.fake_unload_ms
  stage1_load = round(load_total * 0.25, 6)
  stage2_load = round(load_total * 0.50, 6)
  stage3_load = round(load_total - stage1_load - stage2_load, 6)
  stage1_unload = round(unload_total * 0.25, 6)
  stage2_unload = round(unload_total * 0.50, 6)
  stage3_unload = round(unload_total - stage1_unload - stage2_unload, 6)

  reported_init_ms = (
      init_ms + 10.0 * index if args.fake_varying_init_ms else init_ms
  )
  reported_seed = seed + 99 if index == args.fake_wrong_seed_at else seed
  total_ms = round(
      exec_total + load_total + unload_total + args.fake_other_ms, 6
  )

  timing: dict[str, object] = {
      'schema_version': args.fake_schema_version,
      'clip': index,
      'model': args.model_name,
      'pipeline': args.pipeline,
      'backend': args.backend,
      'width': args.width,
      'height': args.height,
      'num_frames': args.num_frames,
      'fps': args.fps,
      'audio_sample_rate': args.fake_audio_sample_rate,
      'steps': args.steps,
      'seed': reported_seed,
      'prompt_tokens': 1024,
      'init_ms': reported_init_ms,
      'text_encode_ms': text_encode_ms,
      'denoise_step_ms': step_ms,
      'denoise_ms': (
          -1.0 if index == args.fake_invalid_timing_at else denoise_ms
      ),
      'upscale_ms': upscale_ms,
      'video_vae_decode_ms': video_vae_decode_ms,
      'audio_vae_decode_ms': audio_vae_decode_ms,
      'total_ms': total_ms,
      'write_ms': 25.0,
      'peak_vram_mb': 14200.0,
      'stage_loaded_bytes': {
          'stage1': 1200000000,
          'stage2': 4800000000,
          'stage3': 900000000,
      },
      'peak_loaded_bytes': 4800000000,
      'total_bundle_bytes': 6900000000,
      'stage_peak_rss_mb': {
          'stage1': 2100.0,
          'stage2': 3200.0,
          'stage3': 1800.0,
      },
      'peak_rss_mb': 3200.0,
      'stage_peak_vram_mb': {
          'stage1': 6100.0,
          'stage2': 14200.0,
          'stage3': 4500.0,
      },
  }
  if not args.fake_omit_stage_loads:
    timing['stage1_load_ms'] = stage1_load
    timing['stage2_load_ms'] = stage2_load
    timing['stage1_unload_ms'] = stage1_unload
    timing['stage2_unload_ms'] = stage2_unload
    if not args.fake_partial_stage_loads:
      timing['stage3_load_ms'] = stage3_load
      timing['stage3_unload_ms'] = stage3_unload

  if args.fake_extra_keys:
    timing['clip_index'] = index
    timing['prompt_index'] = index % 4
    timing['custom_tag'] = f'clip-{index}'
  if args.fake_lookalike_lines:
    timing['note'] = (
        'see OMNI_T2V_CONFIG and OMNI_T2V_STAGE and OMNI_T2V_TIMING {"x":1}'
    )
  if args.fake_missing_key:
    timing.pop(args.fake_missing_key, None)
  if index == args.fake_nan_extra_at:
    timing['peak_rss_mb'] = float('nan')
  if index == args.fake_total_below_exec_at:
    timing['total_ms'] = 1.0
  return timing


def main(argv: list[str]) -> int:
  """Emulates one run of the T2V runner and returns its exit status."""
  args = _parse_args(argv)
  if not args.fake_no_config:
    print(_config_line(args), flush=True)

  for flag, path in (
      ('--prompts_file', args.prompts_file),
      ('--init_video_noise_path', args.init_video_noise_path),
      ('--init_audio_noise_path', args.init_audio_noise_path),
      ('--step_video_noise_path', args.step_video_noise_path),
      ('--step_audio_noise_path', args.step_audio_noise_path),
  ):
    if path and not os.path.isfile(path):
      _log(f'InvalidArgument: {flag} {path} not found')
      return 2

  grandchild: subprocess.Popen[bytes] | None = None
  if args.fake_spawn_grandchild_s > 0:
    sleep_bin = shutil.which('sleep')
    if sleep_bin:
      gc_cmd = [sleep_bin, str(args.fake_spawn_grandchild_s)]
    elif sys.executable:
      gc_cmd = [
          sys.executable,
          '-c',
          f'import time; time.sleep({args.fake_spawn_grandchild_s})',
      ]
    else:
      raise RuntimeError('no sleep binary or python executable available')
    grandchild = subprocess.Popen(
        gc_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if args.fake_grandchild_pid_file:
      with open(args.fake_grandchild_pid_file, 'w', encoding='utf-8') as f:
        f.write(f'{grandchild.pid}\n')

  init_ms = _init(args)
  if args.fake_lookalike_lines:
    print('INFO: OMNI_T2V_TIMING_ENABLED=1', flush=True)
    print('INFO: OMNI_T2V_CONFIG_PATH=/fake/cfg.json', flush=True)
    print('INFO: OMNI_T2V_STAGE_MODE=verbose', flush=True)
    print('INFO: flags: --noOMNI_T2V_CONFIG "OMNI_T2V_TIMING"', flush=True)

  frame_w, frame_h = (
      _parse_size(args.fake_wrong_frame_size)
      if args.fake_wrong_frame_size
      else (args.width, args.height)
  )
  wav_rate = args.fake_wav_sample_rate or args.fake_audio_sample_rate
  wav_frames = (
      0
      if args.fake_empty_wav
      else max(1, round((args.num_frames / args.fps) * wav_rate))
  )

  stage_names = (
      'stage1_text',
      'stage2_dit',
      'stage3a_video_vae',
      'stage3b_audio_vae',
  )
  last_timing_line = ''

  try:
    for index in range(args.num_videos):
      if args.fake_sleep_ms:
        time.sleep(args.fake_sleep_ms / 1000.0)
      if index == args.fake_fail_at:
        _log(f'fake t2v runner: failing before clip {index}')
        return 3

      seed = args.seed + index
      clip_dir = os.path.join(args.output_dir, f'clip_{index:03d}')
      os.makedirs(clip_dir, exist_ok=True)

      for ev_idx in range(args.fake_stage_events):
        stage_payload = {
            'clip': index,
            'stage': stage_names[ev_idx % len(stage_names)],
            'event': 'complete',
            'seq': ev_idx,
        }
        stage_line = 'OMNI_T2V_STAGE ' + json.dumps(
            stage_payload, separators=(',', ':')
        )
        if args.fake_log_prefix:
          stage_line = _LOG_PREFIX + stage_line
        print(stage_line, flush=True)

      for frame_idx in range(args.num_frames):
        if (
            index == args.fake_missing_frame_at
            and frame_idx == args.num_frames - 1
        ):
          continue
        frame_path = os.path.join(clip_dir, f'frame_{frame_idx:05d}.png')
        _write_png(
            frame_path,
            frame_w,
            frame_h,
            seed,
            frame_idx,
            flat=args.fake_flat_png,
            corrupt=(index == args.fake_corrupt_png_at and frame_idx == 0),
        )
        if index == args.fake_unreadable_png_at and frame_idx == 0:
          os.chmod(frame_path, 0)

      if index == args.fake_extra_frame_at:
        extra_path = os.path.join(clip_dir, f'frame_{args.num_frames:05d}.png')
        _write_png(extra_path, frame_w, frame_h, seed, args.num_frames)

      if index != args.fake_missing_wav_at:
        audio_path = os.path.join(clip_dir, 'audio.wav')
        quiet_mode = ''
        if index == args.fake_quiet_audio_at:
          quiet_mode = '110db'
        elif args.fake_quiet_audio:
          quiet_mode = '70db'
        _write_wav(
            audio_path,
            sample_rate=wav_rate,
            channels=args.fake_audio_channels,
            num_frames=wav_frames,
            seed=seed,
            silent=args.fake_silent_audio,
            quiet_mode=quiet_mode,
            eight_bit=args.fake_wav_8bit,
            corrupt=(index == args.fake_corrupt_wav_at),
            truncate=(index == args.fake_truncated_wav_at),
        )

      if index == args.fake_drop_line_at:
        continue

      timing = _build_timing(args, index, seed, init_ms)
      line = 'OMNI_T2V_TIMING ' + json.dumps(
          timing, separators=(',', ':'), allow_nan=True
      )
      if index == args.fake_bad_json_at:
        line = line[: len(line) // 2]
      if args.fake_log_prefix:
        line = _LOG_PREFIX + line
      last_timing_line = line
      print(
          f'Saved {args.num_frames} frames ({frame_w}x{frame_h}) and audio to'
          f' {clip_dir}',
          flush=True,
      )
      print(line, flush=True)

    if args.fake_extra_line and last_timing_line:
      print(last_timing_line, flush=True)
  finally:
    if grandchild is not None and grandchild.poll() is None:
      grandchild.terminate()
      grandchild.wait()
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
