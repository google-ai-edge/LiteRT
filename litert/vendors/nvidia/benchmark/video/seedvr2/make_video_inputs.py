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
"""Writes and verifies the inputs directory of a SeedVR2 benchmark profile.

Every backend restores the same clip from the same noise. The clip is
synthetic, so that it can be regenerated anywhere, and every step that makes
it is exact: the clean clip and its degradation use integer arithmetic only,
the resize to the model size is Pillow's bicubic filter on 8-bit frames, and
the noise comes from NumPy's legacy `RandomState`, whose stream is frozen
across NumPy versions. The PNG frames are written uncompressed by this
file, so that their bytes do not depend on a compression library.

usage:
  make_video_inputs.py --out_dir DIR
                       [--profile NAME | --frames T --lr_size HxW --size HxW]
                       [--k 8] [--content_seed 0] [--overwrite]
      Writes the files of one profile and inputs_manifest.json (needs NumPy
      and Pillow). --out_dir is the directory of the profile itself. An
      existing identical file is left alone; a different one is an error
      unless --overwrite is given.
  make_video_inputs.py --out_dir DIR --verify
      Checks header, size and sha256 of every file in inputs_manifest.json.
      Standard library only.
  make_video_inputs.py --out_dir DIR --verify_regenerate
      --verify, then makes the content again in memory with the local NumPy
      and Pillow and compares it with the manifest: REGENERATE_MATCH <file> or
      REGENERATE_MISMATCH <file> per file.

The files are distributed as bytes. A REGENERATE_MISMATCH means the local
libraries make different content and must not be used to produce the files.

Exit status: 0 success, 2 usage, 3 verification or I/O failure.
"""

import argparse
from collections.abc import Sequence
import dataclasses
import hashlib
import importlib
import io
import os
import struct
import sys
from typing import Any
import zlib

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

DEFAULT_PROFILE = 't5_720p'
# Seeds of the legacy generators: degradation noise, then slice k of each
# noise file.
DEGRADATION_SEED_OFFSET = 7
DIT_NOISE_SEED_BASE = 1000
VAE_EPS_SEED_BASE = 2000
# Additive degradation noise is uniform in [-6, 6].
DEGRADATION_NOISE_LOW = -6
DEGRADATION_NOISE_HIGH = 7
# The PNG frames are written without compression; see `frame_png`.
_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
# The largest stored deflate block.
_PNG_STORED_BLOCK_SIZE = 65535

# The clean clip. All of it is integer arithmetic on pixel coordinates.
# Global motion of the scene per frame, in pixels.
_MOTION_X = 3
_MOTION_Y = 2
# Background ramps:
# channel = base + triangle(coordinate, period) * span // period.
_RAMP_BASE = 48
_RAMP_SPAN = 144
_RAMP_PERIODS = (128, 96, 160)
# Pseudo-texture: an integer hash of the scene position, in [-12, 12].
_TEXTURE_LEVELS = 25
_TEXTURE_MULTIPLIERS = (1103515245, 214013, 2654435761, 12345)
# The scene is cut in horizontal bands; band 1 is a checkerboard, band 3 has
# vertical stripes, bands 0 and 2 show the textured ramps.
_BAND_COUNT = 4
_MIN_BAND_HEIGHT = 8
_CHECKER_CELL = 8
_CHECKER_VALUES = (25, 230)
_STRIPE_WIDTH = 4
_STRIPE_COLORS = ((20, 30, 60), (235, 225, 200))
# The moving solid shape: a disc.
_DISC_COLOR = (220, 64, 40)
_BLUR_WEIGHTS = (1, 2, 1)


@dataclasses.dataclass(frozen=True)
class GeneratedFile:
  """One file of an inputs directory, made in memory.

  Attributes:
    kind: What the file holds; `kind` of its manifest entry.
    dtype: NumPy dtype string of an array file, 'png' for a PNG file.
    shape: Shape of the array, `(h, w, 3)` for a PNG file.
    content: The bytes of the file.
  """

  kind: str
  dtype: str
  shape: tuple[int, ...]
  content: bytes

  def entry(self, file: str) -> dict[str, Any]:
    """Returns the manifest entry of the file."""
    return {
        'file': file,
        'kind': self.kind,
        'dtype': self.dtype,
        'shape': list(self.shape),
        'bytes': len(self.content),
        'sha256': hashlib.sha256(self.content).hexdigest(),
    }


def parse_size(text: str) -> tuple[int, int]:
  """Parses 'HxW' into `(height, width)`.

  Args:
    text: A size, height first.

  Returns:
    `(height, width)` as integers.

  Raises:
    ValueError: If the text is not `HEIGHTxWIDTH` with decimal numbers.
  """
  sides = text.strip().split('x')
  if len(sides) != 2 or not all(side.isdecimal() for side in sides):
    raise ValueError(f'size {text!r} is not HEIGHTxWIDTH')
  return int(sides[0]), int(sides[1])


def reference_clip(profile: protocol.Profile) -> Any:
  """Makes the clean clip of a profile.

  Frame `t` shows a scene that moved by `(3 t, 2 t)` pixels: textured colour
  ramps, a checkerboard band, a band of vertical stripes, and on top a solid
  disc that moves on its own.

  Args:
    profile: The profile.

  Returns:
    A NumPy array of dtype uint8 and shape `[T, H, W, 3]`, RGB.
  """
  # Loaded by name: --verify runs on the standard library alone.
  np = importlib.import_module('numpy')

  height, width = profile.height, profile.width
  y, x = np.meshgrid(
      np.arange(height, dtype=np.int64),
      np.arange(width, dtype=np.int64),
      indexing='ij',
  )
  band_height = max(height // _BAND_COUNT, _MIN_BAND_HEIGHT)
  radius = max(min(height, width) // 6, 2)
  clip = np.empty((profile.frames, height, width, 3), dtype=np.uint8)
  for t in range(profile.frames):
    u = x + _MOTION_X * t
    v = y + _MOTION_Y * t
    rgb = np.stack(
        [
            _RAMP_BASE
            + _triangle(np, coordinate, period) * _RAMP_SPAN // period
            for coordinate, period in zip((u, v, u + v), _RAMP_PERIODS)
        ],
        axis=-1,
    )
    a, b, c, d = _TEXTURE_MULTIPLIERS
    texture = ((u * a + v * b + u * v * c + d) >> 16) % _TEXTURE_LEVELS
    rgb += (texture - _TEXTURE_LEVELS // 2)[..., None]
    band = (v // band_height) % _BAND_COUNT
    checker = (u // _CHECKER_CELL + v // _CHECKER_CELL) % 2
    for value, level in enumerate(_CHECKER_VALUES):
      rgb[(band == 1) & (checker == value)] = level
    stripe = (u // _STRIPE_WIDTH) % 2
    for value, color in enumerate(_STRIPE_COLORS):
      rgb[(band == 3) & (stripe == value)] = color
    center_x = width // 4 + t * max(width // 32, 1)
    center_y = height // 2 + t * max(height // 64, 1)
    disc = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius * radius
    rgb[disc] = _DISC_COLOR
    clip[t] = np.clip(rgb, 0, 255).astype(np.uint8)
  return clip


def degrade(reference: Any, scale: int, content_seed: int) -> Any:
  """Degrades the clean clip into the low-resolution clip.

  Integer arithmetic only: a 3x3 binomial blur with edge replication
  (`(sum + 8) // 16`), a box downsample by `scale`
  (`(sum + scale * scale // 2) // (scale * scale)`), additive noise from
  `RandomState(content_seed + 7).randint(-6, 7)`, and a clip to `[0, 255]`.

  Args:
    reference: The clean clip, uint8 `[T, H, W, 3]`.
    scale: Downsampling factor; `H` and `W` are multiples of it.
    content_seed: Seed of the content.

  Returns:
    A NumPy array of dtype uint8 and shape `[T, H / scale, W / scale, 3]`.
  """
  np = importlib.import_module('numpy')

  frames, height, width, channels = reference.shape
  padded = np.pad(
      reference.astype(np.int64), ((0, 0), (1, 1), (1, 1), (0, 0)), mode='edge'
  )
  total = np.zeros(reference.shape, dtype=np.int64)
  for row, row_weight in enumerate(_BLUR_WEIGHTS):
    for column, column_weight in enumerate(_BLUR_WEIGHTS):
      total += (
          row_weight
          * column_weight
          * padded[:, row : row + height, column : column + width, :]
      )
  blurred = (total + 8) // 16
  boxed = blurred.reshape(
      frames, height // scale, scale, width // scale, scale, channels
  ).sum(axis=(2, 4))
  low = (boxed + scale * scale // 2) // (scale * scale)
  noise = np.random.RandomState(content_seed + DEGRADATION_SEED_OFFSET).randint(
      DEGRADATION_NOISE_LOW,
      DEGRADATION_NOISE_HIGH,
      size=low.shape,
      dtype=np.int64,
  )
  return np.clip(low + noise, 0, 255).astype(np.uint8)


def resize_clip(low: Any, height: int, width: int) -> Any:
  """Resizes the low-resolution clip to the model size.

  Args:
    low: The low-resolution clip, uint8 `[T, h, w, 3]`.
    height: Height of the model input.
    width: Width of the model input.

  Returns:
    uint8 `[T, height, width, 3]`: each frame through Pillow's
    `Image.resize((width, height), Image.Resampling.BICUBIC)`; a copy of the
    clip if it already has the model size.
  """
  np = importlib.import_module('numpy')
  pil_image = importlib.import_module('PIL.Image')

  if low.shape[1:3] == (height, width):
    return low.copy()
  resized = np.empty((low.shape[0], height, width, 3), dtype=np.uint8)
  for index, frame in enumerate(low):
    resized[index] = np.asarray(
        pil_image.fromarray(frame, mode='RGB').resize(
            (width, height), pil_image.Resampling.BICUBIC
        )
    )
  return resized


def model_input(input_u8: Any) -> Any:
  """Returns the tensor the VAE encodes: `u8 / 127.5 - 1.0`, float32.

  Args:
    input_u8: uint8 `[T, H, W, 3]`.

  Returns:
    float32 `[1, 3, T, H, W]` in `[-1, 1]`, C order.
  """
  np = importlib.import_module('numpy')

  scaled = input_u8.astype(np.float32) / np.float32(127.5) - np.float32(1.0)
  return np.ascontiguousarray(
      scaled.transpose(3, 0, 1, 2)[np.newaxis], dtype='<f4'
  )


def noise_slices(profile: protocol.Profile, k: int, seed_base: int) -> Any:
  """Draws the slices of a noise file.

  Args:
    profile: The profile.
    k: Number of slices.
    seed_base: 1000 for the transformer start noise, 2000 for the VAE posterior
      noise.

  Returns:
    float32 `[k, 16, t, H / 8, W / 8]`; slice `s` is
    `RandomState(seed_base + s).standard_normal(shape).astype('<f4')`.
  """
  np = importlib.import_module('numpy')

  shape = protocol.latent_shape(profile)
  noise = np.empty((k,) + shape, dtype='<f4')
  for index in range(k):
    noise[index] = (
        np.random.RandomState(seed_base + index)
        .standard_normal(shape)
        .astype('<f4')
    )
  return noise


def frame_png(frame: Any) -> bytes:
  """Returns the PNG file of an 8-bit RGB frame `[h, w, 3]`.

  The file is written here, without a compression library: filter 0 on
  every row and stored (uncompressed) deflate blocks. What a compression
  library writes depends on its version, on its build and, for the zlib
  some of these tools are built with, on a compression level chosen per
  process; these bytes depend on the pixels only, and the manifest lists
  their sha256.

  Args:
    frame: The frame, a `uint8` array of shape `[h, w, 3]`.

  Returns:
    The bytes of the PNG file.
  """
  if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype.str != '|u1':
    raise ValueError(
        f'frame is {frame.dtype.str} {list(frame.shape)}, expected |u1 [h, w,'
        ' 3]'
    )
  height, width, _ = frame.shape
  pixels = frame.tobytes()
  row_size = 3 * width
  rows = b''.join(
      b'\x00' + pixels[start : start + row_size]
      for start in range(0, height * row_size, row_size)
  )
  # A zlib stream: header, stored blocks (final flag, size, ~size, bytes),
  # Adler-32 of the content.
  stream = [b'\x78\x01']
  for start in range(0, len(rows), _PNG_STORED_BLOCK_SIZE):
    block = rows[start : start + _PNG_STORED_BLOCK_SIZE]
    final = start + _PNG_STORED_BLOCK_SIZE >= len(rows)
    stream.append(
        struct.pack('<BHH', int(final), len(block), len(block) ^ 0xFFFF)
    )
    stream.append(block)
  stream.append(struct.pack('>I', zlib.adler32(rows)))
  # 8 bits per sample, colour type 2 (RGB), no interlace.
  header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  return (
      _PNG_SIGNATURE
      + _png_chunk(b'IHDR', header)
      + _png_chunk(b'IDAT', b''.join(stream))
      + _png_chunk(b'IEND', b'')
  )


def _png_chunk(kind: bytes, data: bytes) -> bytes:
  """Returns a PNG chunk: size, type, data, CRC-32 of type and data."""
  return (
      struct.pack('>I', len(data))
      + kind
      + data
      + struct.pack('>I', zlib.crc32(kind + data))
  )


def generate(
    profile: protocol.Profile, k: int, content_seed: int
) -> dict[str, GeneratedFile]:
  """Makes the content of every file of an inputs directory.

  Args:
    profile: The profile.
    k: Number of slices of the noise files.
    content_seed: Seed of the degradation noise.

  Returns:
    The files by manifest file name. The `.npy` files have the header
    `numpy.save` writes.
  """
  np = importlib.import_module('numpy')

  reference = reference_clip(profile)
  low = degrade(reference, profile.scale, content_seed)
  input_u8 = resize_clip(low, profile.height, profile.width)
  arrays = {
      protocol.REFERENCE_U8_NAME: reference,
      protocol.LR_U8_NAME: low,
      protocol.INPUT_U8_NAME: input_u8,
      protocol.INPUT_F32_NAME: model_input(input_u8),
      protocol.DIT_NOISE_NAME: noise_slices(profile, k, DIT_NOISE_SEED_BASE),
      protocol.VAE_EPS_NAME: noise_slices(profile, k, VAE_EPS_SEED_BASE),
  }
  files: dict[str, GeneratedFile] = {}
  for spec in protocol.input_files(profile, k):
    array = arrays[spec.file]
    if array.dtype != np.dtype(spec.descr) or array.shape != spec.shape:
      raise ValueError(
          f'{spec.file}: made {array.dtype.str} {list(array.shape)}, expected'
          f' {spec.descr} {list(spec.shape)}'
      )
    files[spec.file] = GeneratedFile(
        kind=spec.kind,
        dtype=spec.descr,
        shape=spec.shape,
        content=protocol.npy_header(spec.descr, spec.shape)
        + np.ascontiguousarray(array).tobytes(),
    )
  for index, frame in enumerate(low):
    files[protocol.lr_frame_name(index)] = GeneratedFile(
        kind=protocol.KIND_LR_FRAME,
        dtype=protocol.DTYPE_PNG,
        shape=(profile.lr_height, profile.lr_width, 3),
        content=frame_png(frame),
    )
  return files


def tool_versions() -> dict[str, str]:
  """Returns the versions of the libraries that make the content."""
  np = importlib.import_module('numpy')
  pil = importlib.import_module('PIL')

  return {'numpy': np.__version__, 'pillow': pil.__version__}


def write_inputs(
    out_dir: str,
    profile: protocol.Profile,
    k: int,
    content_seed: int,
    overwrite: bool,
) -> dict[str, Any]:
  """Writes the files of a profile and their manifest into a directory.

  Args:
    out_dir: The directory of the profile; created if needed.
    profile: The profile.
    k: Number of slices of the noise files.
    content_seed: Seed of the degradation noise.
    overwrite: Replace existing files whose content differs.

  Returns:
    The manifest.

  Raises:
    ValueError: If a file exists with different content and `overwrite` is
      false; nothing is written then.
  """
  files = generate(profile, k, content_seed)
  os.makedirs(os.path.join(out_dir, protocol.LR_FRAMES_DIR), exist_ok=True)
  manifest = protocol.build_manifest(
      profile,
      k,
      content_seed,
      tool_versions(),
      [made.entry(file) for file, made in files.items()],
  )
  contents = {file: made.content for file, made in files.items()}
  contents[protocol.MANIFEST_NAME] = protocol.manifest_text(manifest).encode(
      'utf-8'
  )
  unchanged = set()
  for file, content in sorted(contents.items()):
    path = protocol.file_path(out_dir, file)
    if not os.path.exists(path):
      continue
    with open(path, 'rb') as f:
      if f.read() == content:
        unchanged.add(file)
      elif not overwrite:
        raise ValueError(
            f'{path} exists with different content; pass --overwrite to'
            ' replace it'
        )
  # The manifest goes last: it never describes files that are not there.
  names = sorted(set(contents) - {protocol.MANIFEST_NAME})
  for file in names + [protocol.MANIFEST_NAME]:
    path = protocol.file_path(out_dir, file)
    if file in unchanged:
      print(f'UNCHANGED {path}')
      continue
    temporary_path = f'{path}.tmp{os.getpid()}'
    with open(temporary_path, 'wb') as f:
      f.write(contents[file])
    os.replace(temporary_path, path)
    print(f'WROTE {path}')
  manifest_path = os.path.join(out_dir, protocol.MANIFEST_NAME)
  print(
      f'MANIFEST {manifest_path} sha256={protocol.sha256_file(manifest_path)}'
      f' content_id={manifest["content_id"]}'
  )
  return manifest


def verify(out_dir: str) -> dict[str, Any]:
  """Checks every file of a directory against its manifest (stdlib only).

  Args:
    out_dir: The inputs directory.

  Returns:
    The manifest.

  Raises:
    ValueError: Naming the file and the property that is wrong.
  """
  manifest = protocol.verify_inputs(out_dir)
  print(
      f'VERIFIED {out_dir} profile={manifest["profile"]["name"]}'
      f' k={manifest["k"]} files={len(manifest["files"])}'
      f' content_id={manifest["content_id"]}'
  )
  return manifest


def verify_regenerate(out_dir: str) -> bool:
  """Makes the content again and compares it with the manifest.

  The array files are compared by sha256. A PNG frame is compared by its
  pixels: a frame that another PNG writer encoded is the same content.

  Args:
    out_dir: A directory that passed `verify`.

  Returns:
    True if every file of the manifest matches. Prints `REGENERATE_MATCH
    <file>` or `REGENERATE_MISMATCH <file>` per file.
  """
  np = importlib.import_module('numpy')
  pil_image = importlib.import_module('PIL.Image')

  manifest = protocol.read_manifest(out_dir)
  profile = protocol.profile_from_dict(manifest['profile'])
  content_seed = manifest.get('content_seed')
  if not isinstance(content_seed, int) or isinstance(content_seed, bool):
    raise ValueError(
        f'{os.path.join(out_dir, protocol.MANIFEST_NAME)}: content_seed is'
        f' {content_seed!r}, expected an integer'
    )
  files = generate(profile, manifest['k'], content_seed)
  all_match = True
  for entry in manifest['files']:
    file = entry['file']
    if file not in files:
      match = False
    elif entry['dtype'] == protocol.DTYPE_PNG:
      with pil_image.open(protocol.file_path(out_dir, file)) as stored:
        stored_pixels = np.asarray(stored.convert('RGB'))
      with pil_image.open(io.BytesIO(files[file].content)) as made:
        made_pixels = np.asarray(made.convert('RGB'))
      match = stored_pixels.shape == made_pixels.shape and bool(
          (stored_pixels == made_pixels).all()
      )
    else:
      match = files[file].entry(file)['sha256'] == entry['sha256']
    all_match = all_match and match
    print(f'REGENERATE_{"MATCH" if match else "MISMATCH"} {file}')
  return all_match


def _triangle(np: Any, coordinate: Any, period: int) -> Any:
  """Triangle wave of a coordinate: 0 .. period .. 0 over `2 * period`."""
  phase = coordinate % (2 * period)
  return np.where(phase < period, phase, 2 * period - phase)


def _build_parser() -> argparse.ArgumentParser:
  """Builds the command-line argument parser."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      '--out_dir', required=True, help='Directory of the profile.'
  )
  parser.add_argument(
      '--profile',
      choices=sorted(protocol.PROFILES),
      help=f'Preset profile (default: {DEFAULT_PROFILE}).',
  )
  parser.add_argument(
      '--frames', type=int, help='Frames of a custom profile (4k + 1).'
  )
  parser.add_argument(
      '--lr_size',
      help='Low-resolution HEIGHTxWIDTH of a custom profile.',
  )
  parser.add_argument(
      '--size',
      help='Model HEIGHTxWIDTH of a custom profile (multiples of 16).',
  )
  parser.add_argument(
      '--k',
      type=int,
      default=protocol.DEFAULT_K,
      help='Slices per noise file (default: %(default)s).',
  )
  parser.add_argument(
      '--content_seed',
      type=int,
      default=0,
      help='Seed of the degradation noise (default: %(default)s).',
  )
  parser.add_argument(
      '--overwrite',
      action='store_true',
      help='Replace an existing file whose content differs.',
  )
  action = parser.add_mutually_exclusive_group()
  action.add_argument(
      '--verify', action='store_true', help='Check files against the manifest.'
  )
  action.add_argument(
      '--verify_regenerate',
      action='store_true',
      help='--verify, then make the content again and compare.',
  )
  return parser


def _parse_args(
    argv: Sequence[str] | None,
) -> tuple[argparse.Namespace, protocol.Profile]:
  """Parses the command line; usage errors exit with status 2."""
  parser = _build_parser()
  args = parser.parse_args(argv)
  custom = {
      '--frames': args.frames,
      '--lr_size': args.lr_size,
      '--size': args.size,
  }
  given = [name for name, value in custom.items() if value is not None]
  try:
    if args.profile and given:
      raise ValueError(f'--profile cannot be combined with {given}')
    if given and len(given) != len(custom):
      missing = [name for name in custom if name not in given]
      raise ValueError(f'a custom profile also needs {missing}')
    if given:
      lr_height, lr_width = parse_size(args.lr_size)
      height, width = parse_size(args.size)
      profile = protocol.make_profile(
          args.frames, lr_height, lr_width, height, width
      )
    else:
      profile = protocol.PROFILES[args.profile or DEFAULT_PROFILE]
    if args.k < 1:
      raise ValueError(f'--k must be >= 1, got {args.k}')
    if args.content_seed < 0:
      raise ValueError(f'--content_seed must be >= 0, got {args.content_seed}')
  except ValueError as e:
    parser.error(str(e))
  return args, profile


def run(args: argparse.Namespace, profile: protocol.Profile) -> int:
  """Executes the action selected on the command line; returns the status."""
  if args.verify or args.verify_regenerate:
    verify(args.out_dir)
    if args.verify_regenerate and not verify_regenerate(args.out_dir):
      return EXIT_FAILED
  else:
    write_inputs(
        args.out_dir, profile, args.k, args.content_seed, args.overwrite
    )
  return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
  """Command-line entry point; returns the exit status."""
  try:
    args, profile = _parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  try:
    return run(args, profile)
  except ImportError as e:
    print(
        'make_video_inputs: error: making the content needs NumPy and'
        f' Pillow: {e}',
        file=sys.stderr,
    )
    return EXIT_FAILED
  except (ValueError, OSError) as e:
    print(f'make_video_inputs: error: {e}', file=sys.stderr)
    return EXIT_FAILED


if __name__ == '__main__':
  sys.exit(main())
