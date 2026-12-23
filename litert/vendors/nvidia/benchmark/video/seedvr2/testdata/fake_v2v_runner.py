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
"""Stand-in for the LiteRT video runner in tests of the SeedVR2 benchmark.

Accepts the default flags bench_seedvr2_litert.py passes, writes deterministic
`.npy` clip outputs (clip `i` = `input_u8.npy` from the directory of
`--input_video_path` with a small clamped seed-dependent offset, or a synthetic
non-flat clip if `input_u8.npy` is not present), prints an `OMNI_V2V_CONFIG`
line and one `OMNI_V2V_TIMING` line per clip on stdout.

Default timings are constant across clips:
  vae_encode_ms = 40.0, dit_ms = 60.0, vae_decode_ms = 20.0, total_ms = 120.0.

A first run on an empty --cache_dir "compiles": it writes a fake engine file
there, logs a `compiling partition` line on stderr and reports init_ms 500. A
run that finds the file reports init_ms 50.

Switches that change behaviour or inject failures:

  --fake_vae_encode_ms MS       override reported vae_encode_ms (default 40.0)
  --fake_dit_ms MS              override reported dit_ms (default 60.0)
  --fake_vae_decode_ms MS       override reported vae_decode_ms (default 20.0)
  --fake_total_ms MS            override reported total_ms (default sum)
  --fake_vary_init_ms           add clip index to init_ms on each line
  --fake_report_postprocess_ms MS
                                include postprocess_ms in each timing line
  --fake_report_write_ms MS     include write_ms in each timing line
  --fake_fail_at I              exit with status 3 before clip I
  --fake_bad_json_at I          print a truncated timing line for clip I
  --fake_bad_config_json        print a truncated OMNI_V2V_CONFIG line
  --fake_infinity_config        put Infinity into the OMNI_V2V_CONFIG object
  --fake_nan_extra_at I         add "peak_rss_mb": NaN to the line of clip I
  --fake_invalid_timing_at I    report dit_ms = -1.0 for clip I
  --fake_wrong_seed_at I        report seed + 100 for clip I
  --fake_drop_line_at I         do not print the timing line of clip I
  --fake_extra_line             print one extra timing line after the last clip
  --fake_missing_output_at I    do not write the output file of clip I
  --fake_wrong_shape_at I       write half height/width shape for clip I
  --fake_wrong_dtype_at I       write `<i4` dtype for clip I
  --fake_truncate_output_at I   truncate payload bytes of clip I
  --fake_corrupt_output_at I    write non-.npy bytes for clip I
  --fake_unreadable_output_at I strip all file permissions from clip I
  --fake_flat_output            write constant pixel values (degenerate clip)
  --fake_f32_output             write `<f4` in `[-1, 1]` instead of `|u1`
  --fake_f32_layout {ncthw,cthw}
                                shape of `--fake_f32_output`: [1,3,T,H,W] or
                                [3,T,H,W] (default ncthw)
  --fake_nan_output             put NaN into the first element of f32 output
  --fake_sleep_ms MS            sleep MS milliseconds before every clip
  --fake_spawn_sleeper_file PATH
                                fork a child sleeper and write its PID to PATH
  --fake_log_prefix             put a log prefix before every marker line
  --fake_extra_keys             add clip_index and runner_note to timing lines
  --fake_alias_keys             report num_frames and denoise_ms aliases
  --fake_denoise_step_ms        omit dit_ms and report denoise_step_ms list
  --fake_no_config              do not emit OMNI_V2V_CONFIG
  --fake_config_labels          include precision/accelerator/settings in config
  --fake_graph_not_accelerated  report one graph as not fully accelerated
  --fake_lookalike_lines        print OMNI_V2V_TIMING_ENABLED=1 decoy lines and
                                mention both markers inside each timing payload

Standard library only; imports nothing from the benchmark.
"""

import argparse
import ast
import json
import os
import signal
import struct
import sys
import time
from typing import Any

_LOG_PREFIX = 'I0000 00:00:1797024843.980826 1369899 seedvr2_runner.cc:123] '
_ENGINE_FILE = os.path.join('nvidia', 'aot', 'fake_engine.bin')
_COLD_INIT_MS = 500.0
_WARM_INIT_MS = 50.0
_NPY_MAGIC = b'\x93NUMPY'
_NPY_HEADER_ALIGNMENT = 64


def _log(text: str) -> None:
  print(text, file=sys.stderr, flush=True)


def _npy_header(descr: str, shape: tuple[int, ...]) -> bytes:
  shape_text = f'({shape[0]},)' if len(shape) == 1 else str(tuple(shape))
  dictionary = (
      f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}"
  )
  preamble_bytes = len(_NPY_MAGIC) + 2 + struct.calcsize('<H')
  unpadded = preamble_bytes + len(dictionary) + 1
  padding = -unpadded % _NPY_HEADER_ALIGNMENT
  text = (dictionary + ' ' * padding + '\n').encode('latin1')
  return _NPY_MAGIC + bytes((1, 0)) + struct.pack('<H', len(text)) + text


def _write_npy(
    path: str, descr: str, shape: tuple[int, ...], payload: bytes
) -> None:
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, 'wb') as f:
    f.write(_npy_header(descr, shape))
    f.write(payload)


def _read_u8_npy(path: str) -> tuple[tuple[int, ...], bytes] | None:
  """Reads a `|u1` `.npy` file; returns `(shape, payload)` or None."""
  if not os.path.isfile(path):
    return None
  with open(path, 'rb') as f:
    preamble = f.read(len(_NPY_MAGIC) + 2)
    if len(preamble) != len(_NPY_MAGIC) + 2 or not preamble.startswith(
        _NPY_MAGIC
    ):
      return None
    version = (preamble[-2], preamble[-1])
    length_format = '<H' if version == (1, 0) else '<I'
    (header_len,) = struct.unpack(
        length_format, f.read(struct.calcsize(length_format))
    )
    encoding = 'utf-8' if version == (3, 0) else 'latin1'
    fields = ast.literal_eval(f.read(header_len).decode(encoding))
    if fields.get('descr') != '|u1' or fields.get('fortran_order'):
      return None
    return tuple(fields['shape']), f.read()


def _synthetic_u8_bytes(
    frames: int, height: int, width: int, seed: int
) -> bytes:
  """Deterministic non-flat RGB uint8 bytes of shape `[T, H, W, 3]`."""
  out = bytearray(frames * height * width * 3)
  pos = 0
  base = seed * 11
  for frame in range(frames):
    frame_base = base + frame * 37
    for row in range(height):
      row_base = frame_base + row * 13
      for col in range(width):
        pixel_base = row_base + col * 7
        out[pos] = pixel_base & 0xFF
        out[pos + 1] = (pixel_base + 61) & 0xFF
        out[pos + 2] = (pixel_base + 122) & 0xFF
        pos += 3
  return bytes(out)


def _u8_to_f32_cthw_bytes(
    u8_bytes: bytes, frames: int, height: int, width: int, put_nan: bool
) -> bytes:
  """Converts `[T, H, W, 3]` uint8 to `[3, T, H, W]` `<f4` in `[-1, 1]`."""
  values: list[float] = []
  frame_stride = height * width * 3
  row_stride = width * 3
  for channel in range(3):
    for frame in range(frames):
      frame_offset = frame * frame_stride
      for row in range(height):
        row_offset = frame_offset + row * row_stride + channel
        for col in range(width):
          values.append(u8_bytes[row_offset + col * 3] / 127.5 - 1.0)
  if put_nan and values:
    values[0] = float('nan')
  return struct.pack(f'<{len(values)}f', *values)


def _load_base_u8(
    input_video_path: str, frames: int, height: int, width: int
) -> bytes | None:
  """Loads `input_u8.npy` beside `input_video_path` when shape matches."""
  if not input_video_path:
    return None
  sibling = os.path.join(
      os.path.dirname(os.path.abspath(input_video_path)), 'input_u8.npy'
  )
  loaded = _read_u8_npy(sibling)
  if loaded is None:
    return None
  shape, payload = loaded
  expected = (frames, height, width, 3)
  if shape != expected or len(payload) != frames * height * width * 3:
    return None
  return payload


def _clip_u8_bytes(
    base_u8: bytes | None,
    frames: int,
    height: int,
    width: int,
    seed: int,
    flat: bool,
) -> bytes:
  """Returns `[T, H, W, 3]` uint8 clip bytes for `seed`."""
  count = frames * height * width * 3
  if flat:
    return bytes((128,)) * count
  if base_u8 is not None and len(base_u8) == count:
    delta = (seed % 5) + 1
    table = bytes(min(255, value + delta) for value in range(256))
    return base_u8.translate(table)
  return _synthetic_u8_bytes(frames, height, width, seed)


def _clip_path(output_path: str, index: int, num_videos: int) -> str:
  if num_videos == 1:
    return output_path
  stem, extension = os.path.splitext(output_path)
  return f'{stem}_{index:03d}{extension}'


def _write_clip_output(
    path: str,
    args: argparse.Namespace,
    base_u8: bytes | None,
    index: int,
    seed: int,
) -> None:
  """Writes one clip `.npy` file according to the runner and fake flags."""
  if index == args.fake_corrupt_output_at:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'wb') as f:
      f.write(b'not a npy file')
    return

  frames = args.num_frames
  height = args.height
  width = args.width
  if index == args.fake_wrong_shape_at:
    height = max(1, height // 2)
    width = max(1, width // 2)

  shape: tuple[int, ...]
  if index == args.fake_wrong_dtype_at:
    shape = (frames, height, width, 3)
    payload = struct.pack(
        f'<{frames * height * width * 3}i',
        *([0] * (frames * height * width * 3)),
    )
    _write_npy(path, '<i4', shape, payload)
    return

  u8_bytes = _clip_u8_bytes(
      base_u8 if index != args.fake_wrong_shape_at else None,
      frames,
      height,
      width,
      seed,
      args.fake_flat_output,
  )
  if args.fake_f32_output:
    descr = '<f4'
    shape = (
        (1, 3, frames, height, width)
        if args.fake_f32_layout == 'ncthw'
        else (3, frames, height, width)
    )
    payload = _u8_to_f32_cthw_bytes(
        u8_bytes, frames, height, width, args.fake_nan_output
    )
  else:
    descr = '|u1'
    shape = (frames, height, width, 3)
    payload = u8_bytes

  if index == args.fake_truncate_output_at:
    payload = payload[:-10] if len(payload) > 10 else payload[:-1]
  _write_npy(path, descr, shape, payload)


def _parse_args(argv: list[str]) -> argparse.Namespace:
  """Parses the fake runner's command-line flags."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model_name', default='')
  parser.add_argument('--model_path', default='')
  parser.add_argument('--backend', default='npu')
  parser.add_argument('--litert_dispatch_lib_dir', default='')
  parser.add_argument('--cache_dir', default='')
  parser.add_argument('--input_video_path', default='')
  parser.add_argument('--init_noise_path', default='')
  parser.add_argument('--vae_posterior', default='mode')
  parser.add_argument('--vae_eps_path', default='')
  parser.add_argument('--num_frames', type=int, default=5)
  parser.add_argument('--height', type=int, default=32)
  parser.add_argument('--width', type=int, default=32)
  parser.add_argument('--steps', type=int, default=1)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--num_videos', type=int, default=1)
  parser.add_argument('--output_path', default='clip.npy')

  parser.add_argument('--fake_vae_encode_ms', type=float, default=40.0)
  parser.add_argument('--fake_dit_ms', type=float, default=60.0)
  parser.add_argument('--fake_vae_decode_ms', type=float, default=20.0)
  parser.add_argument('--fake_total_ms', type=float, default=None)
  parser.add_argument('--fake_vary_init_ms', action='store_true')
  parser.add_argument('--fake_report_postprocess_ms', type=float, default=None)
  parser.add_argument('--fake_report_write_ms', type=float, default=None)
  parser.add_argument('--fake_fail_at', type=int, default=-1)
  parser.add_argument('--fake_bad_json_at', type=int, default=-1)
  parser.add_argument('--fake_bad_config_json', action='store_true')
  parser.add_argument('--fake_infinity_config', action='store_true')
  parser.add_argument('--fake_nan_extra_at', type=int, default=-1)
  parser.add_argument('--fake_invalid_timing_at', type=int, default=-1)
  parser.add_argument('--fake_wrong_seed_at', type=int, default=-1)
  parser.add_argument('--fake_drop_line_at', type=int, default=-1)
  parser.add_argument('--fake_extra_line', action='store_true')
  parser.add_argument('--fake_missing_output_at', type=int, default=-1)
  parser.add_argument('--fake_wrong_shape_at', type=int, default=-1)
  parser.add_argument('--fake_wrong_dtype_at', type=int, default=-1)
  parser.add_argument('--fake_truncate_output_at', type=int, default=-1)
  parser.add_argument('--fake_corrupt_output_at', type=int, default=-1)
  parser.add_argument('--fake_unreadable_output_at', type=int, default=-1)
  parser.add_argument('--fake_flat_output', action='store_true')
  parser.add_argument('--fake_f32_output', action='store_true')
  parser.add_argument(
      '--fake_f32_layout', choices=('ncthw', 'cthw'), default='ncthw'
  )
  parser.add_argument('--fake_nan_output', action='store_true')
  parser.add_argument('--fake_sleep_ms', type=int, default=0)
  parser.add_argument('--fake_spawn_sleeper_file', default='')
  parser.add_argument('--fake_log_prefix', action='store_true')
  parser.add_argument('--fake_extra_keys', action='store_true')
  parser.add_argument('--fake_alias_keys', action='store_true')
  parser.add_argument('--fake_denoise_step_ms', action='store_true')
  parser.add_argument('--fake_no_config', action='store_true')
  parser.add_argument('--fake_config_labels', action='store_true')
  parser.add_argument('--fake_graph_not_accelerated', action='store_true')
  parser.add_argument('--fake_lookalike_lines', action='store_true')
  return parser.parse_args(argv)


def _config_line(args: argparse.Namespace) -> str:
  """Builds the `OMNI_V2V_CONFIG` line according to the fake flags."""
  if args.fake_bad_config_json:
    line = 'OMNI_V2V_CONFIG {"model_name":'
    return (_LOG_PREFIX + line) if args.fake_log_prefix else line
  config: dict[str, Any] = {
      'model_name': args.model_name,
      'model_path': args.model_path,
      'backend': args.backend,
      'cache_dir': args.cache_dir,
      'litert_dispatch_lib_dir': args.litert_dispatch_lib_dir,
      'input_video_path': args.input_video_path,
      'init_noise_path': args.init_noise_path,
      'vae_posterior': args.vae_posterior,
      'vae_eps_path': args.vae_eps_path,
      'num_frames': args.num_frames,
      'height': args.height,
      'width': args.width,
      'steps': args.steps,
      'seed': args.seed,
      'num_videos': args.num_videos,
      'npu_allow_cpu_fallback': False,
      'nvidia_env': {
          key: value
          for key, value in sorted(os.environ.items())
          if key.startswith('LITERT_NVIDIA_')
      },
  }
  if args.fake_config_labels:
    config['precision'] = {
        'vae_encoder': 'bf16',
        'dit': 'fp16',
        'vae_decoder': 'bf16',
        'ignored_stage': 'fp8',
    }
    config['accelerator'] = {
        'vae_encoder': 'tensorrt-rtx',
        'dit': 'tensorrt-rtx',
    }
    config['settings'] = {
        'cuda_graphs': 'on',
        'vae_posterior': 'should_not_overwrite',
        'runner_setting': 'from_config',
    }
  if args.fake_infinity_config:
    config['memory_budget'] = float('inf')
  line = 'OMNI_V2V_CONFIG ' + json.dumps(config, separators=(',', ':'))
  return (_LOG_PREFIX + line) if args.fake_log_prefix else line


def _init(args: argparse.Namespace) -> float:
  """Emulates engine creation; returns init_ms."""
  _log(
      'INFO: [tensorrt_runtime.h:117] NVIDIA TensorRT-RTX runtime version'
      ' 9.9.9.9 (headers 9.9.9.1) library=/fake/sdk/lib/libtensorrt_rtx.so.9'
  )
  engine_path = os.path.join(args.cache_dir, _ENGINE_FILE)
  cold = not (args.cache_dir and os.path.isfile(engine_path))
  if cold:
    _log(
        'INFO: [compiler_plugin.cc:2594] NVIDIA TensorRT-RTX compiling'
        ' partition 1/1 with 468 ops'
    )
    _log(
        'INFO: [tensorrt_logger.h:35] TensorRT: Engine generation completed'
        ' in 1.25 seconds.'
    )
    if args.cache_dir:
      os.makedirs(os.path.dirname(engine_path), exist_ok=True)
      with open(engine_path, 'wb') as f:
        f.write(b'fake engine')
      _log(
          'INFO: [compiler_plugin.cc:1190] NVIDIA TensorRT-RTX persisted AOT'
          f' artifact 1/1: artifact_bytes=11 path={engine_path}'
      )
  else:
    _log(
        'INFO: [dispatch_api.cc:4323] NVIDIA dispatch mapped TensorRT AOT'
        f' artifact for tensorrt_partition_0 (path={engine_path})'
    )
  for name, accelerated in (
      ('seedvr2_vae_enc_0', not args.fake_graph_not_accelerated),
      ('seedvr2_dit_0', True),
      ('seedvr2_vae_dec_0', True),
  ):
    graph = json.dumps(
        {'name': name, 'fully_accelerated': accelerated}, separators=(',', ':')
    )
    _log(f'{_LOG_PREFIX}OMNI_NPU_GRAPH {graph}')
  _log('INFO: [dispatch_api.cc:1] NVIDIA dispatch engine uses CUDA graphs: no')
  return _COLD_INIT_MS if cold else _WARM_INIT_MS


def _timing_object(
    args: argparse.Namespace, index: int, seed: int, init_ms: float
) -> dict[str, Any]:
  """Builds one timing JSON payload according to the fake flags."""
  vae_encode_ms = args.fake_vae_encode_ms
  dit_ms = args.fake_dit_ms
  vae_decode_ms = args.fake_vae_decode_ms
  if index == args.fake_invalid_timing_at:
    dit_ms = -1.0
  total_ms = (
      args.fake_total_ms
      if args.fake_total_ms is not None
      else vae_encode_ms + args.fake_dit_ms + vae_decode_ms
  )
  reported_seed = seed + 100 if index == args.fake_wrong_seed_at else seed
  reported_init_ms = init_ms + index if args.fake_vary_init_ms else init_ms
  timing: dict[str, Any] = {
      'num_frames' if args.fake_alias_keys else 'frames': args.num_frames,
      'height': args.height,
      'width': args.width,
      'steps': args.steps,
      'seed': reported_seed,
      'init_ms': reported_init_ms,
      'vae_encode_ms': vae_encode_ms,
      'vae_decode_ms': vae_decode_ms,
      'total_ms': total_ms,
  }
  if args.fake_denoise_step_ms:
    step_ms = dit_ms / max(args.steps, 1)
    timing['denoise_step_ms'] = [step_ms for _ in range(args.steps)]
  else:
    timing['denoise_ms' if args.fake_alias_keys else 'dit_ms'] = dit_ms
  if args.fake_report_postprocess_ms is not None:
    timing['postprocess_ms'] = args.fake_report_postprocess_ms
  if args.fake_report_write_ms is not None:
    timing['write_ms'] = args.fake_report_write_ms
  if args.fake_extra_keys:
    timing['clip_index'] = index
    timing['runner_note'] = f'clip-{index}'
  if index == args.fake_nan_extra_at:
    timing['peak_rss_mb'] = float('nan')
  if args.fake_lookalike_lines:
    timing['note'] = 'see OMNI_V2V_CONFIG and OMNI_V2V_TIMING {"x":1}'
  return timing


def _spawn_sleeper(pid_file: str) -> int:
  """Forks a sleeping child in our process group and writes its PID."""
  child_pid = os.fork()
  if child_pid == 0:
    try:
      os.close(1)
    except OSError:
      pass
    try:
      time.sleep(60.0)
    finally:
      os._exit(0)
  tmp = f'{pid_file}.tmp'
  with open(tmp, 'w', encoding='utf-8') as f:
    f.write(f'{child_pid}\n')
  os.replace(tmp, pid_file)
  return child_pid


def main(argv: list[str]) -> int:
  args = _parse_args(argv)
  child_pid: int | None = None
  if args.fake_spawn_sleeper_file:
    child_pid = _spawn_sleeper(args.fake_spawn_sleeper_file)
  try:
    if not args.fake_no_config:
      print(_config_line(args), flush=True)
    for flag, path in (
        ('--input_video_path', args.input_video_path),
        ('--init_noise_path', args.init_noise_path),
        ('--vae_eps_path', args.vae_eps_path),
    ):
      if path and not os.path.isfile(path):
        _log(f'InvalidArgument: {flag} {path} not found')
        return 2
    init_ms = _init(args)
    if args.fake_lookalike_lines:
      print('INFO: OMNI_V2V_TIMING_ENABLED=1', flush=True)
      print('INFO: flags: --noOMNI_V2V_CONFIG "OMNI_V2V_TIMING"', flush=True)
    base_u8 = _load_base_u8(
        args.input_video_path, args.num_frames, args.height, args.width
    )
    for index in range(args.num_videos):
      if args.fake_sleep_ms:
        time.sleep(args.fake_sleep_ms / 1000.0)
      if index == args.fake_fail_at:
        _log(f'fake runner: failing before clip {index}')
        return 3
      seed = args.seed + index
      clip_path = _clip_path(args.output_path, index, args.num_videos)
      if index != args.fake_missing_output_at:
        _write_clip_output(clip_path, args, base_u8, index, seed)
      if index == args.fake_unreadable_output_at:
        os.chmod(clip_path, 0)
      if index == args.fake_drop_line_at:
        continue
      timing = _timing_object(args, index, seed, init_ms)
      line = 'OMNI_V2V_TIMING ' + json.dumps(timing, separators=(',', ':'))
      if index == args.fake_bad_json_at:
        line = line[: len(line) // 2]
      if args.fake_log_prefix:
        line = _LOG_PREFIX + line
      print(
          f'Saved {args.num_frames}x{args.height}x{args.width} clip to'
          f' {clip_path}',
          flush=True,
      )
      print(line, flush=True)
    if args.fake_extra_line:
      extra_timing = _timing_object(
          args, args.num_videos, args.seed + args.num_videos, init_ms
      )
      line = 'OMNI_V2V_TIMING ' + json.dumps(
          extra_timing, separators=(',', ':')
      )
      print(line, flush=True)
    return 0
  finally:
    if child_pid is not None:
      try:
        os.kill(child_pid, signal.SIGKILL)
        os.waitpid(child_pid, 0)
      except OSError:
        pass


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
