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
"""Stand-in for omni_runner in tests of the text2image benchmark.

Accepts the text-to-image flags bench_litert.py passes, writes one small
random PNG per image and prints a `Saved ... image to ...` line and one
`OMNI_T2I_TIMING {json}` line per image on stdout, like the real runner. Timings
are fixed numbers, not measurements:
image `i` reports text_encode_ms 10 + i, step `s` 20 + i + s, vae_decode_ms 5
and a total 0.5 ms above their sum.

A first run on an empty --cache_dir "compiles": it writes a fake engine file
there, logs a `compiling partition` line on stderr and reports init_ms 500. A
run that finds the file reports init_ms 50.

Switches that make it misbehave:

  --fake_fail_at I           exit with status 3 before image I
  --fake_bad_json_at I       print a truncated timing line for image I
  --fake_missing_png_at I    do not write the PNG of image I
  --fake_drop_line_at I      do not print the timing line of image I
  --fake_sleep_ms MS         sleep MS milliseconds before every image
  --fake_log_prefix          put a log prefix in front of every timing line
  --fake_extra_keys          add image_index and prompt_index to the lines
  --fake_emit_config         print an OMNI_T2I_CONFIG line first
  --fake_graph_not_accelerated
                             report one graph as not fully accelerated
  --fake_png_size N          write PNGs of N x N pixels whatever --img_size
  --fake_flat_png            write single-colour PNGs
  --fake_lookalike_lines     print lines that contain a marker's text without
                             being marker lines, and name both markers inside
                             the payload of every timing line
  --fake_corrupt_png_at I    give the PNG of image I a valid header and
                             pixel data that cannot be decompressed
  --fake_unreadable_png_at I
                             take all permissions from the PNG of image I

Standard library only; imports nothing from the benchmark.
"""

import argparse
import json
import os
import random
import struct
import sys
import time
import zlib

_LOG_PREFIX = 'I0000 00:00:1797024843.980826 1369899 omni_runner.cc:123] '
_ENGINE_FILE = os.path.join('nvidia', 'aot', 'fake_engine.bin')
_COLD_INIT_MS = 500.0
_WARM_INIT_MS = 50.0
_DEFAULT_IMG_SIZE = 64


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
  return (
      struct.pack('>I', len(payload))
      + kind
      + payload
      + struct.pack('>I', zlib.crc32(kind + payload))
  )


def _log(text: str) -> None:
  print(text, file=sys.stderr, flush=True)


def _write_png(
    path: str, size: int, seed: int, flat: bool, corrupt: bool = False
) -> None:
  """Writes a size x size RGB image, pseudo-random or of one colour.

  With `corrupt` the header is valid and the pixel data is not a zlib stream.

  Args:
    path: Output PNG file path.
    size: Width and height in pixels.
    seed: RNG seed for pseudo-random pixels.
    flat: If True, fill every pixel with a single grey value.
    corrupt: If True, write invalid IDAT bytes after a valid PNG header.
  """
  if flat:
    pixels = bytes((128,)) * (size * size * 3)
  else:
    pixels = random.Random(seed).randbytes(size * size * 3)
  row_bytes = size * 3
  rows = b''.join(
      b'\x00' + pixels[start : start + row_bytes]
      for start in range(0, len(pixels), row_bytes)
  )
  header = struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0)
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, 'wb') as f:
    f.write(b'\x89PNG\r\n\x1a\n')
    f.write(_png_chunk(b'IHDR', header))
    data = b'not a zlib stream' if corrupt else zlib.compress(rows, 1)
    f.write(_png_chunk(b'IDAT', data))
    f.write(_png_chunk(b'IEND', b''))


def _image_path(output_path: str, index: int, num_images: int) -> str:
  if num_images == 1:
    return output_path
  stem, extension = os.path.splitext(output_path)
  return f'{stem}_{index:03d}{extension}'


def _parse_args(argv: list[str]) -> argparse.Namespace:
  """Parses fake omni_runner command-line flags.

  Args:
    argv: Command-line arguments excluding the program name.

  Returns:
    The parsed argument namespace.
  """
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model_name', default='')
  parser.add_argument('--model_path', default='')
  parser.add_argument('--backend', default='cpu')
  parser.add_argument('--litert_dispatch_lib_dir', default='')
  parser.add_argument('--cache_dir', default='')
  parser.add_argument('--text', default='')
  parser.add_argument('--img_size', type=int, default=0)
  parser.add_argument('--steps', type=int, default=4)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--num_images', type=int, default=1)
  parser.add_argument('--prompts_file', default='')
  parser.add_argument('--init_latent_path', default='')
  parser.add_argument('--output_path', default='output.png')
  parser.add_argument('--fake_fail_at', type=int, default=-1)
  parser.add_argument('--fake_bad_json_at', type=int, default=-1)
  parser.add_argument('--fake_missing_png_at', type=int, default=-1)
  parser.add_argument('--fake_drop_line_at', type=int, default=-1)
  parser.add_argument('--fake_sleep_ms', type=int, default=0)
  parser.add_argument('--fake_log_prefix', action='store_true')
  parser.add_argument('--fake_extra_keys', action='store_true')
  parser.add_argument('--fake_emit_config', action='store_true')
  parser.add_argument('--fake_graph_not_accelerated', action='store_true')
  parser.add_argument('--fake_png_size', type=int, default=0)
  parser.add_argument('--fake_flat_png', action='store_true')
  parser.add_argument('--fake_lookalike_lines', action='store_true')
  parser.add_argument('--fake_corrupt_png_at', type=int, default=-1)
  parser.add_argument('--fake_unreadable_png_at', type=int, default=-1)
  return parser.parse_args(argv)


def _config_line(args: argparse.Namespace) -> str:
  """Formats the OMNI_T2I_CONFIG stdout line for the parsed flags.

  Args:
    args: Parsed command-line arguments.

  Returns:
    The formatted config marker line.
  """
  config = {
      'model_name': args.model_name,
      'model_path': args.model_path,
      'backend': args.backend,
      'cache_dir': args.cache_dir,
      'litert_dispatch_lib_dir': args.litert_dispatch_lib_dir,
      'img_size': args.img_size,
      'steps': args.steps,
      'seed': args.seed,
      'num_images': args.num_images,
      'prompts_file': args.prompts_file,
      'init_latent_path': args.init_latent_path,
      'npu_allow_cpu_fallback': False,
      'nvidia_env': {
          key: value
          for key, value in sorted(os.environ.items())
          if key.startswith('LITERT_NVIDIA_')
      },
  }
  return 'OMNI_T2I_CONFIG ' + json.dumps(config, separators=(',', ':'))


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
      ('flux2_textenc_0', not args.fake_graph_not_accelerated),
      ('flux2_dit_0', True),
  ):
    graph = json.dumps(
        {'name': name, 'fully_accelerated': accelerated}, separators=(',', ':')
    )
    _log(f'{_LOG_PREFIX}OMNI_NPU_GRAPH {graph}')
  _log('INFO: [dispatch_api.cc:1] NVIDIA dispatch engine uses CUDA graphs: no')
  return _COLD_INIT_MS if cold else _WARM_INIT_MS


def main(argv: list[str]) -> int:
  args = _parse_args(argv)
  if args.fake_emit_config:
    print(_config_line(args), flush=True)
  for flag, path in (
      ('--prompts_file', args.prompts_file),
      ('--init_latent_path', args.init_latent_path),
  ):
    if path and not os.path.isfile(path):
      _log(f'InvalidArgument: {flag} {path} not found')
      return 2
  init_ms = _init(args)
  if args.fake_lookalike_lines:
    print('INFO: OMNI_T2I_TIMING_ENABLED=1', flush=True)
    print('INFO: flags: --noOMNI_T2I_CONFIG "OMNI_T2I_TIMING"', flush=True)
  size = args.img_size or _DEFAULT_IMG_SIZE
  for index in range(args.num_images):
    if args.fake_sleep_ms:
      time.sleep(args.fake_sleep_ms / 1000.0)
    if index == args.fake_fail_at:
      _log(f'fake runner: failing before image {index}')
      return 3
    seed = args.seed + index
    png_path = _image_path(args.output_path, index, args.num_images)
    if index != args.fake_missing_png_at:
      _write_png(
          png_path,
          args.fake_png_size or size,
          seed,
          args.fake_flat_png,
          corrupt=index == args.fake_corrupt_png_at,
      )
    if index == args.fake_unreadable_png_at:
      os.chmod(png_path, 0)
    if index == args.fake_drop_line_at:
      continue
    steps = [20.0 + index + step for step in range(args.steps)]
    timing = {
        'img_size': size,
        'steps': args.steps,
        'seed': seed,
        'init_ms': init_ms,
        'text_encode_ms': 10.0 + index,
        'denoise_step_ms': steps,
        'vae_decode_ms': 5.0,
        'total_ms': 10.0 + index + sum(steps) + 5.0 + 0.5,
    }
    if args.fake_extra_keys:
      timing['image_index'] = index
      timing['prompt_index'] = index % 8
    if args.fake_lookalike_lines:
      timing['note'] = 'see OMNI_T2I_CONFIG and OMNI_T2I_TIMING {"x":1}'
    line = 'OMNI_T2I_TIMING ' + json.dumps(timing, separators=(',', ':'))
    if index == args.fake_bad_json_at:
      line = line[: len(line) // 2]
    if args.fake_log_prefix:
      line = _LOG_PREFIX + line
    # The real runner announces every image on stdout before its timing line.
    print(f'Saved {size}x{size} image to {png_path}', flush=True)
    print(line, flush=True)
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
