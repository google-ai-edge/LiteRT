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
"""Writes and verifies the initial latent files of the text2image benchmark.

Every backend starts image `i` from the same noise: slice `i` of one file per
resolution, shape `(K, 128, H/16, W/16)`, little-endian float32, C order.
Slice `k` is the tensor `Flux2KleinPipeline.__call__` accepts as `latents=`:

  torch.randn((1, 128, H // 16, W // 16),
              generator=torch.Generator('cpu').manual_seed(k),
              dtype=torch.float32)

usage:
  make_latents.py --out_dir DIR [--resolutions 256x256,512x512,1024x1024]
                  [--k 16] [--overwrite]
      Writes init_latents_h{H}_w{W}_k{K}.npy (needs torch and NumPy).
  make_latents.py --out_dir DIR --pattern [--resolutions ...] [--k 16]
      Writes pattern_h{H}_w{W}_k{K}.npy with
      x[k, p, i, j] = k*524288 + p*4096 + i*64 + j, which shows whether a
      loader permutes the file correctly. Standard library only.
  make_latents.py --out_dir DIR --verify
      Checks header, size and sha256 of every file in latents_manifest.json.
      Standard library only.
  make_latents.py --out_dir DIR --verify_regenerate
      --verify, then redraws the random files with the local torch and
      compares the values.

The files are distributed as bytes. A REGENERATE_MISMATCH means the local
torch build draws different numbers and must not be used to produce the files.

Exit status: 0 success, 2 usage, 3 verification or I/O failure.
"""

import argparse
from collections.abc import Iterator, Sequence
import importlib
import io
import os
import sys
from typing import Any

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

_DEFAULT_RESOLUTIONS = '256x256,512x512,1024x1024'
_GENERATOR = (
    'slice k = torch.randn((1, 128, H // 16, W // 16),'
    " generator=torch.Generator('cpu').manual_seed(k), dtype=torch.float32)"
)
_PATTERN_GENERATOR = 'x[k, p, i, j] = k * 524288 + p * 4096 + i * 64 + j'


def parse_resolutions(text: str) -> list[tuple[int, int]]:
  """Parses 'HxW,HxW,...' into `(height, width)` pairs.

  Args:
    text: Comma-separated image sizes, height first.

  Returns:
    The sizes in the order given; a size named more than once appears once,
    so each file is written, and listed in the manifest, once.

  Raises:
    ValueError: If an item is not `HxW` with positive multiples of 16.
  """
  resolutions = []
  for item in text.split(','):
    sides = item.strip().split('x')
    if len(sides) != 2 or not all(side.isdecimal() for side in sides):
      raise ValueError(f'resolution {item!r} is not HEIGHTxWIDTH')
    height, width = int(sides[0]), int(sides[1])
    t2i_protocol.latent_grid(height, width)
    if (height, width) not in resolutions:
      resolutions.append((height, width))
  return resolutions


def random_latents(height: int, width: int, k: int) -> Any:
  """Draws the initial latents of a resolution.

  Args:
    height: Image height in pixels.
    width: Image width in pixels.
    k: Number of slices; slice `s` is drawn from a fresh CPU generator seeded
      with `s`.

  Returns:
    A NumPy array of shape `(k, 128, height / 16, width / 16)`, dtype '<f4',
    C order.
  """
  # Loaded by name: --pattern and --verify run on the standard library alone.
  np = importlib.import_module('numpy')
  torch = importlib.import_module('torch')

  grid_height, grid_width = t2i_protocol.latent_grid(height, width)
  shape = (1, t2i_protocol.LATENT_CHANNELS, grid_height, grid_width)
  latents = np.empty((k,) + shape[1:], dtype='<f4')
  for index in range(k):
    generator = torch.Generator(device='cpu').manual_seed(index)
    latents[index] = torch.randn(
        shape, generator=generator, dtype=torch.float32
    )[0].numpy()
  return np.ascontiguousarray(latents, dtype='<f4')


def check_pattern_size(height: int, width: int, k: int) -> None:
  """Checks that the pattern is unique and exact in float32 for a size.

  Args:
    height: Image height in pixels.
    width: Image width in pixels.
    k: Number of slices.

  Raises:
    ValueError: If `k` or the token grid is too large for the pattern.
  """
  grid_height, grid_width = t2i_protocol.latent_grid(height, width)
  if (
      k > t2i_protocol.PATTERN_MAX_K
      or max(grid_height, grid_width) > t2i_protocol.PATTERN_MAX_GRID
  ):
    raise ValueError(
        f'the pattern needs k <= {t2i_protocol.PATTERN_MAX_K} and a grid up to'
        f' {t2i_protocol.PATTERN_MAX_GRID}; got k={k}, grid'
        f' {grid_height}x{grid_width}'
    )


def pattern_values(height: int, width: int, k: int) -> Iterator[int]:
  """Yields the elements of a pattern file in C order.

  Args:
    height: Image height in pixels.
    width: Image width in pixels.
    k: Number of slices.

  Raises:
    ValueError: If the pattern is not defined for this size.
  """
  check_pattern_size(height, width, k)
  grid_height, grid_width = t2i_protocol.latent_grid(height, width)
  for index in range(k):
    for channel in range(t2i_protocol.LATENT_CHANNELS):
      for row in range(grid_height):
        start = t2i_protocol.pattern_value(index, channel, row, 0)
        yield from range(start, start + grid_width)


def write_random_files(
    out_dir: str,
    resolutions: Sequence[tuple[int, int]],
    k: int,
    overwrite: bool,
) -> None:
  """Writes the random latent files and updates the manifest.

  Args:
    out_dir: Output directory; created if missing.
    resolutions: `(height, width)` pairs.
    k: Number of slices per file.
    overwrite: Replace an existing file whose content differs.

  Raises:
    ValueError: If an existing file differs and `overwrite` is false.
  """
  np = importlib.import_module('numpy')
  torch = importlib.import_module('torch')

  os.makedirs(out_dir, exist_ok=True)
  entries = []
  for height, width in resolutions:
    filename = t2i_protocol.latents_filename(height, width, k)
    buffer = io.BytesIO()
    np.save(buffer, random_latents(height, width, k), allow_pickle=False)
    _install_file(out_dir, filename, buffer.getvalue(), overwrite)
    entries.append(
        t2i_protocol.manifest_entry(out_dir, filename, 'random', height, width)
    )
  _update_manifest(
      out_dir,
      entries,
      {
          'generator': _GENERATOR,
          'torch_version': torch.__version__,
          'numpy_version': np.__version__,
      },
  )


def write_pattern_files(
    out_dir: str,
    resolutions: Sequence[tuple[int, int]],
    k: int,
    overwrite: bool,
) -> None:
  """Writes the pattern files and updates the manifest.

  Args:
    out_dir: Output directory; created if missing.
    resolutions: `(height, width)` pairs.
    k: Number of slices per file.
    overwrite: Replace an existing file whose content differs.

  Raises:
    ValueError: If an existing file differs and `overwrite` is false, or the
      pattern is not defined for a size.
  """
  os.makedirs(out_dir, exist_ok=True)
  entries = []
  for height, width in resolutions:
    grid_height, grid_width = t2i_protocol.latent_grid(height, width)
    filename = t2i_protocol.pattern_filename(height, width, k)
    staging_path = os.path.join(out_dir, f'{filename}.new{os.getpid()}')
    try:
      t2i_protocol.write_npy_f4(
          staging_path,
          (k, t2i_protocol.LATENT_CHANNELS, grid_height, grid_width),
          pattern_values(height, width, k),
      )
      with open(staging_path, 'rb') as f:
        content = f.read()
    finally:
      if os.path.exists(staging_path):
        os.remove(staging_path)
    _install_file(out_dir, filename, content, overwrite)
    entries.append(
        t2i_protocol.manifest_entry(out_dir, filename, 'pattern', height, width)
    )
  _update_manifest(out_dir, entries, {'pattern_generator': _PATTERN_GENERATOR})


def verify_files(out_dir: str) -> bool:
  """Checks every file of the manifest; prints one line per file.

  Args:
    out_dir: Directory holding the files and `latents_manifest.json`.

  Returns:
    True if every file matches its manifest entry.

  Raises:
    ValueError: If the manifest itself is missing or malformed.
  """
  manifest = t2i_protocol.read_manifest(out_dir)
  all_match = True
  for entry in manifest['files']:
    filename = entry.get('file')
    try:
      t2i_protocol.verify_manifest(out_dir, filename)
    except (ValueError, OSError) as e:
      all_match = False
      print(f'VERIFY_FAIL {filename}: {e}')
    else:
      print(f'VERIFY_OK {filename} sha256={entry["sha256"]}')
  if not manifest['files']:
    all_match = False
    print('VERIFY_FAIL the manifest lists no files')
  return all_match


def verify_regenerate(out_dir: str) -> bool:
  """Redraws the random files with the local torch and compares the values.

  Only the float32 payload is compared, so a NumPy version that writes a
  different `.npy` header does not count as a mismatch.

  Args:
    out_dir: Directory holding the files and `latents_manifest.json`.

  Returns:
    True if every random file of the manifest is reproduced bit for bit.
  """
  manifest = t2i_protocol.read_manifest(out_dir)
  all_match = True
  for entry in manifest['files']:
    if entry.get('kind') != 'random':
      continue
    filename = entry['file']
    path = os.path.join(out_dir, filename)
    header = t2i_protocol.read_npy_header(path)
    with open(path, 'rb') as f:
      f.seek(header.data_offset)
      payload = f.read()
    regenerated = random_latents(entry['height'], entry['width'], entry['k'])
    if (
        tuple(regenerated.shape) == header.shape
        and regenerated.tobytes() == payload
    ):
      print(f'REGENERATE_MATCH {filename}')
    else:
      all_match = False
      print(f'REGENERATE_MISMATCH {filename}')
  return all_match


def _install_file(
    out_dir: str, filename: str, content: bytes, overwrite: bool
) -> None:
  """Writes `content` unless an identical file is already there."""
  path = os.path.join(out_dir, filename)
  if os.path.exists(path):
    with open(path, 'rb') as f:
      existing = f.read()
    if existing == content:
      print(f'UNCHANGED {path}')
      return
    if not overwrite:
      raise ValueError(
          f'{path} exists with different content; pass --overwrite to replace'
          ' it'
      )
  temporary_path = f'{path}.tmp{os.getpid()}'
  with open(temporary_path, 'wb') as f:
    f.write(content)
  os.replace(temporary_path, path)
  print(f'WROTE {path}')


def _update_manifest(
    out_dir: str, entries: Sequence[dict[str, Any]], meta: dict[str, Any]
) -> None:
  """Merges entries and metadata into the manifest of `out_dir`."""
  try:
    manifest = t2i_protocol.read_manifest(out_dir)
  except ValueError:
    if os.path.exists(os.path.join(out_dir, t2i_protocol.MANIFEST_NAME)):
      raise
    manifest = {'files': []}
  new_names = {entry['file'] for entry in entries}
  merged = [e for e in manifest['files'] if e.get('file') not in new_names]
  merged.extend(entries)
  merged_meta = {
      key: value
      for key, value in manifest.items()
      if key not in ('schema', 'files')
  }
  merged_meta.update(meta)
  t2i_protocol.write_manifest(out_dir, merged, merged_meta)
  manifest_path = os.path.join(out_dir, t2i_protocol.MANIFEST_NAME)
  print(
      f'MANIFEST {manifest_path}'
      f' sha256={t2i_protocol.sha256_file(manifest_path)}'
  )


def _build_parser() -> argparse.ArgumentParser:
  """Returns the argument parser for the CLI."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      '--out_dir', required=True, help='Directory of the files.'
  )
  parser.add_argument(
      '--resolutions',
      default=_DEFAULT_RESOLUTIONS,
      help='Comma-separated HEIGHTxWIDTH list (default: %(default)s).',
  )
  parser.add_argument(
      '--k',
      type=int,
      default=t2i_protocol.DEFAULT_LATENTS_K,
      help='Slices per file (default: %(default)s).',
  )
  parser.add_argument(
      '--overwrite',
      action='store_true',
      help='Replace an existing file whose content differs.',
  )
  action = parser.add_mutually_exclusive_group()
  action.add_argument(
      '--pattern', action='store_true', help='Write the pattern files.'
  )
  action.add_argument(
      '--verify', action='store_true', help='Check files against the manifest.'
  )
  action.add_argument(
      '--verify_regenerate',
      action='store_true',
      help='--verify, then redraw the random files and compare.',
  )
  return parser


def _parse_args(
    argv: Sequence[str] | None,
) -> tuple[argparse.Namespace, list[tuple[int, int]]]:
  """Parses the command line; usage errors exit with status 2."""
  parser = _build_parser()
  args = parser.parse_args(argv)
  try:
    resolutions = parse_resolutions(args.resolutions)
    if args.k < 1:
      raise ValueError(f'--k must be >= 1, got {args.k}')
    if args.pattern:
      for height, width in resolutions:
        check_pattern_size(height, width, args.k)
  except ValueError as e:
    parser.error(str(e))
  return args, resolutions


def run(
    args: argparse.Namespace, resolutions: Sequence[tuple[int, int]]
) -> int:
  """Executes the action selected on the command line; returns the status."""
  if args.verify or args.verify_regenerate:
    if not verify_files(args.out_dir):
      return EXIT_FAILED
    if args.verify_regenerate and not verify_regenerate(args.out_dir):
      return EXIT_FAILED
  elif args.pattern:
    write_pattern_files(args.out_dir, resolutions, args.k, args.overwrite)
  else:
    write_random_files(args.out_dir, resolutions, args.k, args.overwrite)
  return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
  """Command-line entry point.

  Args:
    argv: Command-line arguments, or None to parse `sys.argv[1:]`.

  Returns:
    The process exit status (0 success, 2 usage, 3 failure).
  """
  try:
    args, resolutions = _parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  try:
    return run(args, resolutions)
  except ImportError as e:
    print(
        f'make_latents: error: random latents need torch and NumPy: {e}',
        file=sys.stderr,
    )
    return EXIT_FAILED
  except (ValueError, OSError) as e:
    print(f'make_latents: error: {e}', file=sys.stderr)
    return EXIT_FAILED


if __name__ == '__main__':
  sys.exit(main())
