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
"""Writes and verifies canonical inputs for the LTX-2.5 benchmark.

Every backend runs the same fixed prompt list and the same float32 token-layout
noise tensors (initial latents + 7 non-terminal Euler-ancestral step draws):

  prompts.txt               copy of the package prompt file
  video_init_noise_f32.npy  <f4 [K, Tv, 128]     RandomState(3000 + k)
  audio_init_noise_f32.npy  <f4 [K, Ta, 128]     RandomState(5000 + k)
  video_step_noise_f32.npy  <f4 [K, 7, Tv, 128]  RandomState(7000 + 100*k + j)
  audio_step_noise_f32.npy  <f4 [K, 7, Ta, 128]  RandomState(8000 + 100*k + j)
  inputs_manifest.json      t2v-inputs/1 manifest with content_id and sha256s

`--verify` and `--help` use the standard library only (no NumPy).

Exit status: 0 success, 2 usage, 3 verification or I/O failure.
"""

import argparse
from collections.abc import Sequence
import importlib
import json
import os
import sys
from typing import Any

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol

try:
  np = importlib.import_module('numpy')
except ImportError:
  # `--verify` and `--help` use the standard library only. The functions that
  # generate arrays raise `ModuleNotFoundError` when NumPy is missing.
  np = None

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

VIDEO_INIT_SEED_BASE = 3000
AUDIO_INIT_SEED_BASE = 5000
VIDEO_STEP_SEED_BASE = 7000
AUDIO_STEP_SEED_BASE = 8000
STEP_SEED_CLIP_STRIDE = 100

_PACKAGE_PROMPTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), protocol.PROMPTS_NAME
)


def parse_size(text: str) -> tuple[int, int]:
  """Parses `'HxW'` into `(height, width)` integers."""
  parts = text.strip().lower().split('x')
  if len(parts) != 2 or not all(part.isdecimal() for part in parts):
    raise ValueError(f'size {text!r} is not HEIGHTxWIDTH')
  return int(parts[0]), int(parts[1])


def _numpy_missing() -> ModuleNotFoundError:
  """Returns the error that `import numpy` raises when NumPy is missing."""
  return ModuleNotFoundError("No module named 'numpy'", name='numpy')


def generate_noise_arrays(
    profile: protocol.Profile, k: int
) -> dict[str, Any]:
  """Generates the four canonical `<f4` noise arrays in token layout."""
  if np is None:
    raise _numpy_missing()
  protocol.validate_profile(profile)
  if not isinstance(k, int) or isinstance(k, bool) or k < 1:
    raise ValueError(f'k must be >= 1, got {k!r}')
  tv = protocol.video_tokens(profile)
  ta = protocol.audio_tokens(profile)
  dim = protocol.TOKEN_DIM
  n_steps = protocol.NON_TERMINAL_STEPS

  video_init = np.empty((k, tv, dim), dtype='<f4')
  audio_init = np.empty((k, ta, dim), dtype='<f4')
  video_step = np.empty((k, n_steps, tv, dim), dtype='<f4')
  audio_step = np.empty((k, n_steps, ta, dim), dtype='<f4')

  for clip_idx in range(k):
    video_init[clip_idx] = (
        np.random.RandomState(VIDEO_INIT_SEED_BASE + clip_idx)
        .standard_normal((tv, dim))
        .astype('<f4')
    )
    audio_init[clip_idx] = (
        np.random.RandomState(AUDIO_INIT_SEED_BASE + clip_idx)
        .standard_normal((ta, dim))
        .astype('<f4')
    )
    for step_idx in range(n_steps):
      video_step[clip_idx, step_idx] = (
          np.random.RandomState(
              VIDEO_STEP_SEED_BASE + STEP_SEED_CLIP_STRIDE * clip_idx + step_idx
          )
          .standard_normal((tv, dim))
          .astype('<f4')
      )
      audio_step[clip_idx, step_idx] = (
          np.random.RandomState(
              AUDIO_STEP_SEED_BASE + STEP_SEED_CLIP_STRIDE * clip_idx + step_idx
          )
          .standard_normal((ta, dim))
          .astype('<f4')
      )

  return {
      protocol.VIDEO_INIT_NOISE_FILE: np.ascontiguousarray(
          video_init, dtype='<f4'
      ),
      protocol.AUDIO_INIT_NOISE_FILE: np.ascontiguousarray(
          audio_init, dtype='<f4'
      ),
      protocol.VIDEO_STEP_NOISE_FILE: np.ascontiguousarray(
          video_step, dtype='<f4'
      ),
      protocol.AUDIO_STEP_NOISE_FILE: np.ascontiguousarray(
          audio_step, dtype='<f4'
      ),
  }


def _npy_bytes_for_array(arr: Any) -> bytes:
  """Serialises a contiguous `<f4` array to deterministic v1.0 `.npy` bytes."""
  if np is None:
    raise _numpy_missing()
  contig = np.ascontiguousarray(arr, dtype='<f4')
  # Build header identically to protocol.write_npy so bytes are format-1.0,
  # 64-byte aligned and independent of NumPy header quirks.
  shape = tuple(int(dim) for dim in contig.shape)
  header = protocol.npy_v1_header('<f4', shape)
  return header + contig.tobytes(order='C')


def _install_bytes(
    out_dir: str, filename: str, content: bytes, overwrite: bool
) -> None:
  """Writes `content` atomically, keeping identical files or raising."""
  path = os.path.join(out_dir, filename)
  if os.path.exists(path):
    if not os.path.isfile(path):
      raise ValueError(f'{path}: exists and is not a regular file')
    with open(path, 'rb') as f:
      existing = f.read()
    if existing == content:
      return
    if not overwrite:
      raise ValueError(
          f'{path}: already exists with different content; pass --overwrite to'
          ' replace'
      )
  tmp = f'{path}.tmp{os.getpid()}'
  try:
    with open(tmp, 'wb') as f:
      f.write(content)
    os.replace(tmp, path)
  finally:
    if os.path.exists(tmp):
      os.remove(tmp)


def write_inputs(
    out_dir: str,
    profile: protocol.Profile,
    k: int = protocol.DEFAULT_K,
    overwrite: bool = False,
    prompts_src: str = _PACKAGE_PROMPTS,
) -> dict[str, Any]:
  """Writes prompts, canonical noise files and `inputs_manifest.json`."""
  if np is None:
    raise _numpy_missing()
  protocol.validate_profile(profile)
  os.makedirs(out_dir, exist_ok=True)
  with open(prompts_src, 'rb') as f:
    prompts_bytes = f.read()
  protocol.load_prompts(prompts_src)
  _install_bytes(out_dir, protocol.PROMPTS_NAME, prompts_bytes, overwrite)

  arrays = generate_noise_arrays(profile, k)
  for filename, arr in arrays.items():
    _install_bytes(out_dir, filename, _npy_bytes_for_array(arr), overwrite)

  entries = [
      protocol.manifest_entry(out_dir, protocol.PROMPTS_NAME, 'prompts')
  ]
  for filename in protocol.NOISE_FILES:
    entries.append(protocol.manifest_entry(out_dir, filename, 'noise'))

  manifest = protocol.build_manifest(
      profile, k, entries, tools={'numpy': str(np.__version__)}
  )
  manifest_path = os.path.join(out_dir, protocol.MANIFEST_NAME)
  if os.path.isfile(manifest_path) and not overwrite:
    with open(manifest_path, encoding='utf-8') as f:
      existing_text = f.read()
    new_text = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    if existing_text != new_text:
      raise ValueError(
          f'{manifest_path}: already exists with different content; pass'
          ' --overwrite to replace'
      )
  protocol.write_manifest(out_dir, manifest)
  return manifest


def verify_files(out_dir: str) -> bool:
  """Verifies an inputs directory using the standard library only."""
  try:
    manifest = protocol.verify_inputs(out_dir)
  except (ValueError, OSError) as e:
    print(f'VERIFY_FAIL {e}', file=sys.stderr)
    return False
  for entry in manifest['files']:
    print(f'VERIFY_OK {entry["file"]} sha256={entry["sha256"]}')
  return True


def verify_regenerate(
    out_dir: str, prompts_src: str = _PACKAGE_PROMPTS
) -> bool:
  """Verifies directory, regenerates every file in memory, compares sha256."""
  try:
    manifest = protocol.verify_inputs(out_dir)
  except (ValueError, OSError) as e:
    print(f'REGENERATE_MISMATCH manifest: {e}')
    return False

  profile = protocol.profile_from_dict(manifest['profile'])
  k = int(manifest['k'])
  arrays = generate_noise_arrays(profile, k)

  with open(prompts_src, 'rb') as f:
    expected_prompts_sha = protocol.sha256_bytes(f.read())

  all_match = True
  entries_by_file = {entry['file']: entry for entry in manifest['files']}
  for filename in protocol.INPUT_FILES:
    disk_sha = entries_by_file[filename]['sha256']
    if filename == protocol.PROMPTS_NAME:
      expected_sha = expected_prompts_sha
    else:
      expected_sha = protocol.sha256_bytes(
          _npy_bytes_for_array(arrays[filename])
      )
    if disk_sha == expected_sha:
      print(f'REGENERATE_MATCH {filename} sha256={disk_sha}')
    else:
      all_match = False
      print(
          f'REGENERATE_MISMATCH {filename} disk={disk_sha}'
          f' expected={expected_sha}'
      )
  return all_match


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses CLI arguments.

  Args:
    argv: Command-line arguments without the program name. None parses
      `sys.argv[1:]`.

  Returns:
    The parsed arguments. Outside the verify modes, `resolved_profile` holds
    the clip profile to generate.
  """
  parser = argparse.ArgumentParser(
      description='Generate or verify canonical LTX-2.5 benchmark inputs.'
  )
  parser.add_argument(
      '--out_dir', required=True, help='Profile input directory.'
  )
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument(
      '--verify',
      action='store_true',
      help='Verify manifest and files (standard library only).',
  )
  mode.add_argument(
      '--verify_regenerate',
      action='store_true',
      help='Verify and redraw every file in memory to check sha256.',
  )
  parser.add_argument(
      '--profile',
      choices=sorted(protocol.PRESETS),
      default=None,
      help='Preset profile name.',
  )
  parser.add_argument(
      '--frames', type=int, default=None, help='Custom clip frame count (8k+1).'
  )
  parser.add_argument(
      '--size', default=None, help='Custom clip size HEIGHTxWIDTH.'
  )
  parser.add_argument(
      '--fps',
      type=float,
      default=None,
      help='Custom frame rate (default 24.0).',
  )
  parser.add_argument(
      '--k',
      type=int,
      default=protocol.DEFAULT_K,
      help=f'Number of canonical clip slices (default {protocol.DEFAULT_K}).',
  )
  parser.add_argument(
      '--overwrite',
      action='store_true',
      help='Overwrite existing files whose content differs.',
  )
  args = parser.parse_args(argv)

  if args.verify or args.verify_regenerate:
    if any(
        x is not None
        for x in (args.profile, args.frames, args.size, args.fps)
    ):
      parser.error(
          '--profile/--frames/--size/--fps cannot be used with --verify or'
          ' --verify_regenerate'
      )
    return args

  has_custom = any(x is not None for x in (args.frames, args.size, args.fps))
  if args.profile is not None and has_custom:
    parser.error('--profile cannot be combined with --frames/--size/--fps')
  if has_custom and (args.frames is None or args.size is None):
    parser.error('custom profile requires both --frames and --size')
  if args.k < 1:
    parser.error(f'--k must be >= 1, got {args.k}')

  if args.profile is not None:
    args.resolved_profile = protocol.PRESETS[args.profile]
  elif has_custom:
    try:
      height, width = parse_size(args.size)
      fps = protocol.DEFAULT_FPS if args.fps is None else args.fps
      args.resolved_profile = protocol.make_profile(
          frames=args.frames, height=height, width=width, fps=fps
      )
    except ValueError as e:
      parser.error(str(e))
  else:
    args.resolved_profile = protocol.PRESETS['f121_512x768']
  return args


def main(argv: Sequence[str] | None = None) -> int:
  """Generates or verifies an inputs directory.

  Args:
    argv: Command-line arguments without the program name. None uses
      `sys.argv[1:]`.

  Returns:
    The exit status: `EXIT_OK`, `EXIT_USAGE` or `EXIT_FAILED`.
  """
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  if args.verify:
    return EXIT_OK if verify_files(args.out_dir) else EXIT_FAILED
  if args.verify_regenerate:
    return EXIT_OK if verify_regenerate(args.out_dir) else EXIT_FAILED
  try:
    manifest = write_inputs(
        args.out_dir,
        args.resolved_profile,
        k=args.k,
        overwrite=args.overwrite,
    )
  except (ValueError, OSError) as e:
    print(f'make_ltx25_inputs: {e}', file=sys.stderr)
    return EXIT_FAILED
  print(
      f'WROTE {args.out_dir} profile={args.resolved_profile.name} k={args.k}'
      f' content_id={manifest["content_id"]}'
  )
  return EXIT_OK


if __name__ == '__main__':
  sys.exit(main())
