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
"""Shared inputs and runner contract of the SeedVR2 benchmark (stdlib only).

Every backend of the benchmark restores the same clips: clip `i` of a process
has seed `i`, encodes the one canonical input tensor of its profile and starts
the diffusion transformer from slice `i` of the canonical noise file. This
module holds that protocol:

- the profiles (frame count, low-resolution size, model size);
- the names, the `.npy` header reader and writer, and the checks of the files
  of an inputs directory, and the manifest that lists them with their sha256;
- the clip schedule and the configuration id that names a run;
- what a LiteRT runner is sent (its command line, as templates) and what it
  must print (the timing line and its checks);
- the parity levels of a comparison between two runs.

Nothing here imports NumPy or torch, so the benchmark drivers can validate
their inputs with a bare interpreter.
"""

import ast
import collections
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import hashlib
import json
import math
import os
import re
import string
import struct
import types
from typing import Any

MODEL = 'seedvr2-3b'
# One-step model: the formal protocol fixes one denoising step.
FORMAL_STEPS = 1
VAE_SPATIAL = 8
VAE_TEMPORAL = 4
LATENT_CHANNELS = 16
SIZE_MULTIPLE = 16
# The noise files the benchmark distributes hold this many slices.
DEFAULT_K = 8
# The VAE latent is multiplied by this before it reaches the transformer.
LATENT_SCALE = 0.9152
UPSCALE_FACTORS = (1, 2, 4)
# An 8-bit clip whose standard deviation is below this is flat.
DEGENERATE_STD = 2.0

MANIFEST_NAME = 'inputs_manifest.json'
MANIFEST_SCHEMA = 'v2v-inputs/1'
GENERATOR = 'make_video_inputs'
GENERATOR_VERSION = 1
NORMALIZATION = 'f32 = u8 / 127.5 - 1.0'

REFERENCE_U8_NAME = 'reference_u8.npy'
LR_U8_NAME = 'lr_u8.npy'
INPUT_U8_NAME = 'input_u8.npy'
INPUT_F32_NAME = 'input_f32.npy'
DIT_NOISE_NAME = 'dit_noise_f32.npy'
VAE_EPS_NAME = 'vae_eps_f32.npy'
LR_FRAMES_DIR = 'lr'

KIND_REFERENCE = 'reference'
KIND_LR = 'lr'
KIND_INPUT_U8 = 'input_u8'
KIND_INPUT_F32 = 'input_f32'
KIND_DIT_NOISE = 'dit_noise'
KIND_VAE_EPS = 'vae_eps'
KIND_LR_FRAME = 'lr_frame'

DESCR_U8 = '|u1'
DESCR_F32 = '<f4'
# `dtype` of a manifest entry that is a PNG file and not an array.
DTYPE_PNG = 'png'

TIMING_MARKER = 'OMNI_V2V_TIMING'
CONFIG_MARKER = 'OMNI_V2V_CONFIG'
GRAPH_MARKER = 'OMNI_NPU_GRAPH'

TIMING_INT_KEYS = ('frames', 'height', 'width', 'steps', 'seed')
TIMING_DURATION_KEYS = (
    'init_ms',
    'vae_encode_ms',
    'dit_ms',
    'vae_decode_ms',
    'total_ms',
)
# The stage durations, whose sum the total must not fall short of.
TIMING_STAGE_KEYS = ('vae_encode_ms', 'dit_ms', 'vae_decode_ms')
# Keys every timing line must have, after aliases are applied.
TIMING_REQUIRED_KEYS = TIMING_INT_KEYS + TIMING_DURATION_KEYS
# Other spellings a runner may use: alias -> key of TIMING_REQUIRED_KEYS.
TIMING_ALIASES = types.MappingProxyType(
    {'num_frames': 'frames', 'denoise_ms': 'dit_ms'}
)
# A list with one duration per step; its sum may stand in for `dit_ms`.
TIMING_STEP_LIST_KEY = 'denoise_step_ms'
# Two reports of one duration agree if they differ by at most this.
TIMING_AGREEMENT_MS = 0.01

# Values a runner command line can refer to as `{name}`.
RUNNER_PLACEHOLDERS = (
    'model_name',
    'model_path',
    'backend',
    'dispatch_dir',
    'cache_dir',
    'inputs_dir',
    'input_f32',
    'input_u8',
    'lr_u8',
    'dit_noise',
    'vae_eps',
    'vae_posterior',
    'frames',
    'height',
    'width',
    'lr_height',
    'lr_width',
    'steps',
    'num_clips',
    'num_warmup',
    'num_timed',
    'out_dir',
    'output',
)
# An argument that refers to one of these is left out when the value is None.
RUNNER_OPTIONAL_PLACEHOLDERS = ('dispatch_dir', 'vae_eps')
# The command line the benchmark sends to the runner, one template per
# argument. A `--runner_profile` file replaces it.
DEFAULT_RUNNER_ARGV = (
    '--model_name={model_name}',
    '--model_path={model_path}',
    '--backend={backend}',
    '--litert_dispatch_lib_dir={dispatch_dir}',
    '--cache_dir={cache_dir}',
    '--input_video_path={input_f32}',
    '--init_noise_path={dit_noise}',
    '--vae_posterior={vae_posterior}',
    '--vae_eps_path={vae_eps}',
    '--num_frames={frames}',
    '--height={height}',
    '--width={width}',
    '--steps={steps}',
    '--seed=0',
    '--num_videos={num_clips}',
    '--output_path={output}',
)
# The path the runner is given for its output. With more than one clip the
# runner writes `<stem>_<iii><extension>` per clip; see `clip_output_paths`.
DEFAULT_RUNNER_OUTPUT = '{out_dir}/outputs/clip.npy'

# Parity of a run against the reference run; see `parity_level`.
PARITY_IDENTICAL = 'identical'
PARITY_STRICT = 'strict'
PARITY_LOOSE = 'loose'
PARITY_MISMATCH = 'mismatch'
MISMATCH_SSIM = 0.30
STRICT_MEDIAN_PSNR_DB = 30.0
STRICT_MEDIAN_SSIM = 0.90
STRICT_MIN_SSIM = 0.80
STRICT_MEDIAN_TEMPORAL_SSIM = 0.80

_NPY_MAGIC = b'\x93NUMPY'
_NPY_HEADER_ALIGNMENT = 64
_ITEM_BYTES = types.MappingProxyType({DESCR_U8: 1, DESCR_F32: 4})
_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_PNG_IHDR_END = 26
_PNG_COLOR_TYPE_RGB = 2
_HASH_CHUNK_BYTES = 1 << 20
_NAME_PART = re.compile(r'[a-z0-9_.\-]+')
_CACHE_STATES = ('cold', 'warm', 'none')
_ENTRY_KEYS = ('file', 'kind', 'dtype', 'shape', 'bytes', 'sha256')
_PROFILE_KEYS = ('name', 'frames', 'lr_height', 'lr_width', 'height', 'width')
# A marker is a word of its own: at the start of the line or after white
# space, and followed by white space or the end of the line. So
# `OMNI_V2V_TIMING_ENABLED=1` is not a marker line.
_MARKER_WORD = r'(?:^|(?<=\s))(?:%s)(?=\s|$)'


@dataclasses.dataclass(frozen=True)
class Profile:
  """Shape of the clips of a run.

  Attributes:
    name: Name of the profile, part of the configuration id.
    frames: Number of frames `T` of a clip; `(T - 1) % 4 == 0`.
    lr_height: Height of the degraded low-resolution clip.
    lr_width: Width of the degraded low-resolution clip.
    height: Height the model reads and writes, a multiple of 16.
    width: Width the model reads and writes, a multiple of 16.
  """

  name: str
  frames: int
  lr_height: int
  lr_width: int
  height: int
  width: int

  @property
  def scale(self) -> int:
    """Upscaling factor from the low-resolution clip to the model size."""
    return self.height // self.lr_height


_PRESETS = (
    Profile('t5_720p', 5, 360, 640, 720, 1280),
    Profile('t5_512', 5, 256, 256, 512, 512),
    Profile('t9_720p', 9, 360, 640, 720, 1280),
    Profile('t9_512', 9, 256, 256, 512, 512),
)
PROFILES: Mapping[str, Profile] = types.MappingProxyType(
    {profile.name: profile for profile in _PRESETS}
)
# The profiles a formal comparison uses; the others are optional.
FORMAL_PROFILES = ('t5_720p', 't5_512')


def validate_profile(profile: Profile) -> None:
  """Checks the numbers of a profile.

  Args:
    profile: The profile.

  Raises:
    ValueError: Naming the first field that is wrong: a number is not a
      non-negative integer; `name` is not made of `[a-z0-9_.-]`; `frames` is
      not `4k + 1`; `height` or `width` is not a positive multiple of 16;
      `lr_height` or `lr_width` is not the model size divided by one factor
      of 1, 2 or 4.
  """
  for field in _PROFILE_KEYS[1:]:
    if not _is_count(getattr(profile, field)):
      raise ValueError(
          f'profile {field} is {getattr(profile, field)!r}, expected a'
          ' non-negative integer'
      )
  if not isinstance(profile.name, str) or not _NAME_PART.fullmatch(
      profile.name
  ):
    raise ValueError(
        f'profile name {profile.name!r} must be non-empty and use only'
        ' [a-z0-9_.-]'
    )
  if profile.frames < 1 or (profile.frames - 1) % VAE_TEMPORAL:
    raise ValueError(
        f'profile frames is {profile.frames}, expected {VAE_TEMPORAL}k + 1'
        ' (1, 5, 9, ...)'
    )
  for field in ('height', 'width'):
    value = getattr(profile, field)
    if value <= 0 or value % SIZE_MULTIPLE:
      raise ValueError(
          f'profile {field} is {value}, expected a positive multiple of'
          f' {SIZE_MULTIPLE}'
      )
  factors = [
      factor
      for factor in UPSCALE_FACTORS
      if factor * profile.lr_height == profile.height
  ]
  if not factors:
    raise ValueError(
        f'profile lr_height is {profile.lr_height}, expected height'
        f' {profile.height} divided by one of {UPSCALE_FACTORS}'
    )
  if factors[0] * profile.lr_width != profile.width:
    raise ValueError(
        f'profile lr_width is {profile.lr_width}, expected'
        f' {profile.width // factors[0]}: width {profile.width} divided by'
        f' the factor {factors[0]} of the height'
    )


def make_profile(
    frames: int,
    lr_height: int,
    lr_width: int,
    height: int,
    width: int,
    name: str | None = None,
) -> Profile:
  """Returns a validated profile.

  Args:
    frames: Number of frames of a clip.
    lr_height: Height of the low-resolution clip.
    lr_width: Width of the low-resolution clip.
    height: Height of the model input and output.
    width: Width of the model input and output.
    name: Name of the profile. By default the name of the preset with these
      numbers, else `t<frames>_<height>x<width>`.

  Raises:
    ValueError: See `validate_profile`.
  """
  if name is None:
    name = f't{frames}_{height}x{width}'
    for preset in _PRESETS:
      if dataclasses.astuple(preset)[1:] == (
          frames,
          lr_height,
          lr_width,
          height,
          width,
      ):
        name = preset.name
  profile = Profile(name, frames, lr_height, lr_width, height, width)
  validate_profile(profile)
  return profile


def profile_to_dict(profile: Profile) -> dict[str, Any]:
  """Returns the profile as the object the manifest and the results hold."""
  return dataclasses.asdict(profile)


def profile_from_dict(obj: Any) -> Profile:
  """Returns the validated profile of a manifest or result object.

  Args:
    obj: Object with the keys `name`, `frames`, `lr_height`, `lr_width`,
      `height` and `width`.

  Raises:
    ValueError: If `obj` is not such an object; see also `validate_profile`.
  """
  if not isinstance(obj, dict):
    raise ValueError(f'profile is {obj!r}, expected an object')
  missing = [key for key in _PROFILE_KEYS if key not in obj]
  if missing:
    raise ValueError(f'profile lacks {missing}')
  profile = Profile(**{key: obj[key] for key in _PROFILE_KEYS})
  validate_profile(profile)
  return profile


def latent_shape(profile: Profile) -> tuple[int, int, int, int]:
  """Returns `(16, (T - 1) / 4 + 1, H / 8, W / 8)`, the latent of one clip."""
  return (
      LATENT_CHANNELS,
      (profile.frames - 1) // VAE_TEMPORAL + 1,
      profile.height // VAE_SPATIAL,
      profile.width // VAE_SPATIAL,
  )


@dataclasses.dataclass(frozen=True)
class FileSpec:
  """One array file of an inputs directory.

  Attributes:
    file: Name of the file in the directory.
    kind: What the file holds; `kind` of its manifest entry.
    descr: NumPy dtype string of the array.
    shape: Shape of the array.
  """

  file: str
  kind: str
  descr: str
  shape: tuple[int, ...]


def input_files(profile: Profile, k: int) -> list[FileSpec]:
  """Returns the array files an inputs directory of a profile must hold.

  Args:
    profile: The profile of the directory.
    k: Number of slices of the two noise files.
  """
  clip = (profile.frames, profile.height, profile.width, 3)
  lr_clip = (profile.frames, profile.lr_height, profile.lr_width, 3)
  noise = (k,) + latent_shape(profile)
  return [
      FileSpec(REFERENCE_U8_NAME, KIND_REFERENCE, DESCR_U8, clip),
      FileSpec(LR_U8_NAME, KIND_LR, DESCR_U8, lr_clip),
      FileSpec(INPUT_U8_NAME, KIND_INPUT_U8, DESCR_U8, clip),
      FileSpec(
          INPUT_F32_NAME,
          KIND_INPUT_F32,
          DESCR_F32,
          (1, 3, profile.frames, profile.height, profile.width),
      ),
      FileSpec(DIT_NOISE_NAME, KIND_DIT_NOISE, DESCR_F32, noise),
      FileSpec(VAE_EPS_NAME, KIND_VAE_EPS, DESCR_F32, noise),
  ]


def lr_frame_name(index: int) -> str:
  """Returns the manifest name of the PNG of low-resolution frame `index`."""
  return f'{LR_FRAMES_DIR}/frame_{index:04d}.png'


def file_path(inputs_dir: str, file: str) -> str:
  """Returns the path of a manifest file name, which uses `/` separators."""
  return os.path.join(inputs_dir, *file.split('/'))


@dataclasses.dataclass(frozen=True)
class NpyHeader:
  """Header of a `.npy` file.

  Attributes:
    version: Format version, `(major, minor)`.
    descr: NumPy dtype string, for example '<f4'.
    fortran_order: True if the payload is in column-major order.
    shape: Array shape.
    data_offset: Offset of the first payload byte in the file.
  """

  version: tuple[int, int]
  descr: str
  fortran_order: bool
  shape: tuple[int, ...]
  data_offset: int


def read_npy_header(path: str) -> NpyHeader:
  """Reads the header of a `.npy` file of format version 1.0, 2.0 or 3.0.

  Args:
    path: The file.

  Returns:
    The parsed `NpyHeader`.

  Raises:
    ValueError: If the file is not a `.npy` file of a supported version or its
      header dictionary is malformed.
  """
  with open(path, 'rb') as f:
    preamble = f.read(len(_NPY_MAGIC) + 2)
    if len(preamble) != len(_NPY_MAGIC) + 2 or not preamble.startswith(
        _NPY_MAGIC
    ):
      raise ValueError(f'{path}: not a .npy file (bad magic)')
    version = (preamble[-2], preamble[-1])
    if version == (1, 0):
      length_format = '<H'
    elif version in ((2, 0), (3, 0)):
      length_format = '<I'
    else:
      raise ValueError(f'{path}: unsupported .npy version {version}')
    length_bytes = f.read(struct.calcsize(length_format))
    if len(length_bytes) != struct.calcsize(length_format):
      raise ValueError(f'{path}: truncated .npy header')
    (header_length,) = struct.unpack(length_format, length_bytes)
    header_bytes = f.read(header_length)
    if len(header_bytes) != header_length:
      raise ValueError(f'{path}: truncated .npy header')
    data_offset = f.tell()
  encoding = 'utf-8' if version == (3, 0) else 'latin1'
  try:
    fields = ast.literal_eval(header_bytes.decode(encoding))
  except (ValueError, SyntaxError) as e:
    raise ValueError(f'{path}: malformed .npy header dictionary') from e
  if not isinstance(fields, dict) or set(fields) != {
      'descr',
      'fortran_order',
      'shape',
  }:
    raise ValueError(f'{path}: unexpected .npy header keys: {fields!r}')
  descr = fields['descr']
  fortran_order = fields['fortran_order']
  shape = fields['shape']
  if (
      not isinstance(descr, str)
      or not isinstance(fortran_order, bool)
      or not isinstance(shape, tuple)
      or not all(_is_count(n) for n in shape)
  ):
    raise ValueError(f'{path}: unexpected .npy header values: {fields!r}')
  return NpyHeader(
      version=version,
      descr=descr,
      fortran_order=fortran_order,
      shape=shape,
      data_offset=data_offset,
  )


def item_bytes(descr: str) -> int:
  """Returns the element size of a dtype the benchmark uses.

  Args:
    descr: '|u1' or '<f4'.

  Raises:
    ValueError: For any other dtype string.
  """
  if descr not in _ITEM_BYTES:
    raise ValueError(
        f'dtype {descr!r} is not one of {sorted(_ITEM_BYTES)}, the dtypes of'
        ' the benchmark files'
    )
  return _ITEM_BYTES[descr]


def check_npy_file(path: str, descr: str, shape: Sequence[int]) -> NpyHeader:
  """Checks that a `.npy` file holds an array of a dtype and shape.

  Args:
    path: The `.npy` file.
    descr: Expected NumPy dtype string, '|u1' or '<f4'.
    shape: Expected shape.

  Returns:
    The header of the file.

  Raises:
    ValueError: Naming the first property that is wrong: the `dtype`,
      `fortran_order`, the `shape`, or the `payload size`.
  """
  header = read_npy_header(path)
  if header.descr != descr:
    raise ValueError(f'{path}: dtype is {header.descr!r}, expected {descr!r}')
  if header.fortran_order:
    raise ValueError(f'{path}: fortran_order is True, expected C order')
  if header.shape != tuple(shape):
    raise ValueError(
        f'{path}: shape is {list(header.shape)}, expected {list(shape)}'
    )
  expected_bytes = _element_count(header.shape) * item_bytes(descr)
  payload_bytes = os.path.getsize(path) - header.data_offset
  if payload_bytes != expected_bytes:
    raise ValueError(
        f'{path}: payload size is {payload_bytes} bytes, expected'
        f' {expected_bytes} for shape {list(header.shape)}'
    )
  return header


def npy_header(descr: str, shape: Sequence[int]) -> bytes:
  """Returns magic, version and header dictionary of a format 1.0 file.

  The bytes are the ones `numpy.save` writes for a C-order array: the
  dictionary is padded with spaces so that the payload starts at a multiple of
  64 bytes.

  Args:
    descr: NumPy dtype string, '|u1' or '<f4'.
    shape: Array shape.

  Raises:
    ValueError: If the dtype is not one the benchmark uses.
  """
  item_bytes(descr)
  shape_text = f'({shape[0]},)' if len(shape) == 1 else str(tuple(shape))
  dictionary = (
      f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}"
  )
  preamble_bytes = len(_NPY_MAGIC) + 2 + struct.calcsize('<H')
  unpadded = preamble_bytes + len(dictionary) + 1
  padding = -unpadded % _NPY_HEADER_ALIGNMENT
  text = (dictionary + ' ' * padding + '\n').encode('latin1')
  return _NPY_MAGIC + bytes((1, 0)) + struct.pack('<H', len(text)) + text


def write_npy(
    path: str,
    descr: str,
    shape: Sequence[int],
    payload: bytes | Iterable[bytes],
) -> None:
  """Writes a `.npy` file, format 1.0, C order.

  Args:
    path: The file to write; replaced atomically.
    descr: NumPy dtype string, '|u1' or '<f4'.
    shape: Array shape.
    payload: The elements in C order as little-endian bytes: one bytes object or
      an iterable of chunks.

  Raises:
    ValueError: If the dtype is not one the benchmark uses or the payload
      size does not match the shape.
  """
  expected = _element_count(shape) * item_bytes(descr)
  chunks: Iterable[bytes]
  if isinstance(payload, bytes):
    chunks = (payload,)
  else:
    chunks = payload
  temporary_path = f'{path}.tmp{os.getpid()}'
  written = 0
  try:
    with open(temporary_path, 'wb') as f:
      f.write(npy_header(descr, shape))
      for chunk in chunks:
        written += f.write(chunk)
    if written != expected:
      raise ValueError(
          f'{path}: got {written} payload bytes for shape {list(shape)} of'
          f' {descr!r}, expected {expected}'
      )
    os.replace(temporary_path, path)
  finally:
    if os.path.exists(temporary_path):
      os.remove(temporary_path)


def read_npy_slice(path: str, header: NpyHeader, k: int) -> bytes:
  """Reads the bytes of slice `k` along the first axis of a `.npy` file.

  Args:
    path: The `.npy` file.
    header: Its header, from `read_npy_header`.
    k: Index along the first axis.

  Returns:
    The `prod(shape[1:])` elements of the slice in C order, as stored.

  Raises:
    ValueError: If the file is not in C order or of a dtype the benchmark
      uses, `k` is out of range, or the payload is truncated.
  """
  if header.fortran_order:
    raise ValueError(f'{path}: fortran_order is True, expected C order')
  if not header.shape or not 0 <= k < header.shape[0]:
    raise ValueError(
        f'{path}: slice {k} is out of range for shape {list(header.shape)}'
    )
  try:
    slice_bytes = _element_count(header.shape[1:]) * item_bytes(header.descr)
  except ValueError as e:
    raise ValueError(f'{path}: {e}') from e
  with open(path, 'rb') as f:
    f.seek(header.data_offset + k * slice_bytes)
    payload = f.read(slice_bytes)
  if len(payload) != slice_bytes:
    raise ValueError(f'{path}: truncated payload in slice {k}')
  return payload


def u8_pixel_stats(path: str) -> dict[str, Any]:
  """Returns the pixel statistics of an 8-bit `.npy` file.

  Args:
    path: A `.npy` file of dtype '|u1'.

  Returns:
    `mean`, `std` (population standard deviation), `min`, `max` over all
    elements, and `finite`, which is always True for 8-bit data.

  Raises:
    ValueError: If the file is not a C-order '|u1' array with at least one
      element, or its payload is truncated.
  """
  header = read_npy_header(path)
  if header.descr != DESCR_U8:
    raise ValueError(
        f'{path}: dtype is {header.descr!r}, expected {DESCR_U8!r}'
    )
  if header.fortran_order:
    raise ValueError(f'{path}: fortran_order is True, expected C order')
  counts = [0] * 256
  with open(path, 'rb') as f:
    f.seek(header.data_offset)
    while chunk := f.read(_HASH_CHUNK_BYTES):
      for value, count in collections.Counter(chunk).items():
        counts[value] += count
  total = sum(counts)
  expected = _element_count(header.shape)
  if total != expected or not total:
    raise ValueError(
        f'{path}: payload size is {total} bytes, expected {expected} (at'
        f' least 1) for shape {list(header.shape)}'
    )
  first = sum(value * count for value, count in enumerate(counts))
  second = sum(value * value * count for value, count in enumerate(counts))
  present = [value for value, count in enumerate(counts) if count]
  return {
      'mean': first / total,
      'std': math.sqrt(max(second * total - first * first, 0)) / total,
      'min': present[0],
      'max': present[-1],
      'finite': True,
  }


def png_size(path: str) -> tuple[int, int]:
  """Returns `(height, width)` of an 8-bit RGB PNG file.

  Args:
    path: The PNG file.

  Raises:
    ValueError: If the file does not start like a PNG file with 8 bits per
      sample and colour type RGB.
  """
  with open(path, 'rb') as f:
    start = f.read(_PNG_IHDR_END)
  if (
      len(start) != _PNG_IHDR_END
      or not start.startswith(_PNG_SIGNATURE)
      or start[12:16] != b'IHDR'
  ):
    raise ValueError(f'{path}: not a PNG file')
  width, height, bit_depth, color_type = struct.unpack('>IIBB', start[16:26])
  if bit_depth != 8 or color_type != _PNG_COLOR_TYPE_RGB:
    raise ValueError(
        f'{path}: PNG with bit depth {bit_depth} and colour type'
        f' {color_type}, expected 8-bit RGB'
    )
  return height, width


def sha256_file(path: str) -> str:
  """Returns the sha256 of a file as lower-case hex."""
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    while chunk := f.read(_HASH_CHUNK_BYTES):
      digest.update(chunk)
  return digest.hexdigest()


def manifest_entry(inputs_dir: str, file: str, kind: str) -> dict[str, Any]:
  """Describes one file of an inputs directory for the manifest.

  Args:
    inputs_dir: The inputs directory.
    file: Name of the file in the directory, with `/` separators: a `.npy` file
      or a PNG file.
    kind: What the file holds, for example 'input_f32'.

  Returns:
    The manifest entry: file, kind, dtype, shape, bytes, sha256. A PNG file
    has dtype 'png' and shape `[height, width, 3]`.

  Raises:
    ValueError: If the file is neither a `.npy` nor an 8-bit RGB PNG file.
  """
  path = file_path(inputs_dir, file)
  if file.endswith('.png'):
    height, width = png_size(path)
    dtype = DTYPE_PNG
    shape = [height, width, 3]
  else:
    header = read_npy_header(path)
    dtype = header.descr
    shape = list(header.shape)
  return {
      'file': file,
      'kind': kind,
      'dtype': dtype,
      'shape': shape,
      'bytes': os.path.getsize(path),
      'sha256': sha256_file(path),
  }


def content_id(entries: Iterable[Mapping[str, Any]]) -> str:
  """Returns the id of the content of an inputs directory.

  Args:
    entries: Manifest entries, in any order.

  Returns:
    The sha256, as lower-case hex, of the JSON text (no white space) of the
    list of `[file, sha256]` pairs sorted by file name.
  """
  pairs = sorted([entry['file'], entry['sha256']] for entry in entries)
  text = json.dumps(pairs, separators=(',', ':'))
  return hashlib.sha256(text.encode('utf-8')).hexdigest()


def build_manifest(
    profile: Profile,
    k: int,
    content_seed: int,
    tools: Mapping[str, str],
    entries: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
  """Returns the manifest of an inputs directory.

  The manifest has no timestamp, host name or path, so that identical content
  made by the same tools gives an identical manifest.

  Args:
    profile: The profile of the directory.
    k: Number of slices of the noise files.
    content_seed: Seed of the degradation noise of the clip.
    tools: Versions of the libraries that made the files: `numpy`, `pillow`.
    entries: One `manifest_entry` per file.
  """
  files = sorted(
      (dict(entry) for entry in entries), key=lambda entry: entry['file']
  )
  return {
      'schema': MANIFEST_SCHEMA,
      'generator': GENERATOR,
      'generator_version': GENERATOR_VERSION,
      'content_seed': content_seed,
      'k': k,
      'profile': profile_to_dict(profile),
      'normalization': NORMALIZATION,
      'tools': dict(tools),
      'content_id': content_id(files),
      'files': files,
  }


def manifest_text(manifest: Mapping[str, Any]) -> str:
  """Returns the text of a manifest file."""
  return json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n'


def write_manifest(out_dir: str, manifest: Mapping[str, Any]) -> None:
  """Writes `inputs_manifest.json`, replacing the previous one atomically.

  Args:
    out_dir: The inputs directory.
    manifest: The manifest, from `build_manifest`.
  """
  path = os.path.join(out_dir, MANIFEST_NAME)
  temporary_path = f'{path}.tmp{os.getpid()}'
  with open(temporary_path, 'w', encoding='utf-8') as f:
    f.write(manifest_text(manifest))
  os.replace(temporary_path, path)


def loads_strict_json(text: str) -> Any:
  """Parses strict JSON, refusing NaN, Infinity and overflowing floats."""
  return json.loads(
      text, parse_constant=_reject_constant, parse_float=_finite_float
  )


def read_manifest(inputs_dir: str) -> dict[str, Any]:
  """Reads `inputs_manifest.json` of a directory.

  Args:
    inputs_dir: The inputs directory.

  Returns:
    The manifest. Its structure was checked; its files were not.

  Raises:
    ValueError: If the manifest is missing, is not a `v2v-inputs/1` file, or
      an entry of `files` lacks a key or has a value of the wrong type; the
      message names the entry and the keys.
  """
  path = os.path.join(inputs_dir, MANIFEST_NAME)
  try:
    with open(path, encoding='utf-8') as f:
      manifest = loads_strict_json(f.read())
  except FileNotFoundError as e:
    raise ValueError(f'{path}: no inputs manifest') from e
  except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
    raise ValueError(f'{path}: not valid JSON: {e}') from e
  if (
      not isinstance(manifest, dict)
      or manifest.get('schema') != MANIFEST_SCHEMA
      or not isinstance(manifest.get('files'), list)
  ):
    raise ValueError(f'{path}: not a {MANIFEST_SCHEMA} manifest')
  if not _is_count(manifest.get('k')) or manifest['k'] < 1:
    raise ValueError(
        f'{path}: k is {manifest.get("k")!r}, expected a positive integer'
    )
  if not _is_count(manifest.get('content_seed')):
    raise ValueError(
        f'{path}: content_seed is {manifest.get("content_seed")!r}, expected'
        ' a non-negative integer'
    )
  if not isinstance(manifest.get('content_id'), str):
    raise ValueError(f'{path}: content_id is missing or not a string')
  try:
    profile_from_dict(manifest.get('profile'))
  except ValueError as e:
    raise ValueError(f'{path}: {e}') from e
  seen = set()
  for position, entry in enumerate(manifest['files']):
    if not isinstance(entry, dict) or not isinstance(entry.get('file'), str):
      raise ValueError(
          f'{path}: entry {position} of "files" is not an object with a'
          ' "file" name'
      )
    file = entry['file']
    missing = [key for key in _ENTRY_KEYS if key not in entry]
    if missing:
      raise ValueError(f'{path}: the entry of {file} lacks {missing}')
    wrong = [
        key
        for key in ('kind', 'dtype', 'sha256')
        if not isinstance(entry[key], str)
    ]
    if not isinstance(entry['shape'], list) or not all(
        _is_count(n) for n in entry['shape']
    ):
      wrong.append('shape')
    if not _is_count(entry['bytes']):
      wrong.append('bytes')
    if wrong:
      raise ValueError(
          f'{path}: the entry of {file} has values of the wrong type for'
          f' {wrong}'
      )
    if file in seen:
      raise ValueError(f'{path}: more than one entry for {file}')
    seen.add(file)
  return manifest


def verify_inputs(inputs_dir: str) -> dict[str, Any]:
  """Checks every file of an inputs directory against its manifest.

  Args:
    inputs_dir: Directory with `inputs_manifest.json` and the files it lists.

  Returns:
    The manifest.

  Raises:
    ValueError: Naming the file and the property that is wrong: an array
      file of the profile that the manifest does not list, an entry whose
      `dtype` or `shape` is not the one of the profile, a listed file that is
      missing, a file whose `dtype`, `shape`, `payload size`, `bytes` or
      `sha256` differs from its entry, or a `content_id` that is not the one
      of the entries.
  """
  manifest = read_manifest(inputs_dir)
  manifest_path = os.path.join(inputs_dir, MANIFEST_NAME)
  profile = profile_from_dict(manifest['profile'])
  entries = {entry['file']: entry for entry in manifest['files']}
  for spec in input_files(profile, manifest['k']):
    entry = entries.get(spec.file)
    if entry is None:
      raise ValueError(f'{manifest_path}: no entry for {spec.file}')
    if entry['dtype'] != spec.descr:
      raise ValueError(
          f'{manifest_path}: the entry of {spec.file} has dtype'
          f' {entry["dtype"]!r}, the profile {profile.name} needs'
          f' {spec.descr!r}'
      )
    if entry['shape'] != list(spec.shape):
      raise ValueError(
          f'{manifest_path}: the entry of {spec.file} has shape'
          f' {entry["shape"]}, the profile {profile.name} with k'
          f' {manifest["k"]} needs {list(spec.shape)}'
      )
  for file, entry in sorted(entries.items()):
    path = file_path(inputs_dir, file)
    if not os.path.isfile(path):
      raise ValueError(f'{path}: listed in the manifest but missing')
    if entry['dtype'] == DTYPE_PNG:
      height, width = png_size(path)
      if [height, width, 3] != entry['shape']:
        raise ValueError(
            f'{path}: shape is {[height, width, 3]}, the manifest says'
            f' {entry["shape"]}'
        )
    else:
      check_npy_file(path, entry['dtype'], entry['shape'])
    size = os.path.getsize(path)
    if size != entry['bytes']:
      raise ValueError(
          f'{path}: {size} bytes, the manifest says {entry["bytes"]}'
      )
    digest = sha256_file(path)
    if digest != entry['sha256']:
      raise ValueError(
          f'{path}: sha256 {digest} differs from the manifest'
          f' ({entry["sha256"]})'
      )
  expected_id = content_id(manifest['files'])
  if manifest['content_id'] != expected_id:
    raise ValueError(
        f'{manifest_path}: content_id {manifest["content_id"]} is not the'
        f' one of the listed files ({expected_id})'
    )
  return manifest


@dataclasses.dataclass(frozen=True)
class ClipRequest:
  """One clip of a benchmark process.

  Attributes:
    index: Position of the clip in the process, from 0.
    kind: 'warmup' for clips whose timings are discarded, else 'timed'.
    seed: Seed of the clip; equal to `index`.
    noise_slice: Slice of the canonical noise files; equal to `index`.
  """

  index: int
  kind: str
  seed: int
  noise_slice: int


def build_schedule(num_warmup: int, num_timed: int) -> list[ClipRequest]:
  """Returns the clips one process restores, warm-up clips first.

  Args:
    num_warmup: Number of leading clips excluded from the statistics.
    num_timed: Number of clips that are measured.

  Raises:
    ValueError: If a count is out of range.
  """
  if num_warmup < 0:
    raise ValueError(f'num_warmup must be >= 0, got {num_warmup}')
  if num_timed < 1:
    raise ValueError(f'num_timed must be >= 1, got {num_timed}')
  return [
      ClipRequest(
          index=index,
          kind='warmup' if index < num_warmup else 'timed',
          seed=index,
          noise_slice=index,
      )
      for index in range(num_warmup + num_timed)
  ]


def config_id(
    backend: str,
    mode: str,
    variant: str | None,
    model: str,
    profile_name: str,
    env_name: str,
    cache_state: str,
) -> str:
  """Returns the id that names a configuration in one cache state.

  The form is `{backend}-{mode}[-{variant}]-{model}-{profile}-{env}-{cache}`.

  Args:
    backend: 'torch' or 'litert'.
    mode: Mode of the backend, for example 'eager'.
    variant: Optional label that separates runs of one mode; None or '' omits
      it.
    model: Model name, for example 'seedvr2-3b'.
    profile_name: Name of the profile, for example 't5_720p'.
    env_name: Name of the software environment.
    cache_state: 'cold', 'warm' or 'none'.

  Raises:
    ValueError: If a part is empty or has a character outside `[a-z0-9_.-]`,
      or the cache state is not one of the three.
  """
  parts = [('backend', backend), ('mode', mode)]
  if variant:
    parts.append(('variant', variant))
  parts += [
      ('model', model),
      ('profile_name', profile_name),
      ('env_name', env_name),
      ('cache_state', cache_state),
  ]
  for name, value in parts:
    if not isinstance(value, str) or not _NAME_PART.fullmatch(value):
      raise ValueError(
          f'{name} {value!r} must be non-empty and use only [a-z0-9_.-]'
      )
  if cache_state not in _CACHE_STATES:
    raise ValueError(
        f'cache_state {cache_state!r} must be one of {_CACHE_STATES}'
    )
  return '-'.join(value for _, value in parts)


def strip_title(config: Mapping[str, Any]) -> str:
  """Returns the column title of a run in a contact strip.

  Args:
    config: The `config` section of a result: `backend`, `mode`, `variant`.

  Returns:
    'PyTorch Eager' for the eager torch run, 'LiteRT TRT-RTX' for a LiteRT
    run, else `<backend> <mode>[ <variant>]`.
  """
  backend = config.get('backend')
  mode = config.get('mode')
  if backend == 'torch' and mode == 'eager':
    return 'PyTorch Eager'
  if backend == 'litert':
    return 'LiteRT TRT-RTX'
  title = f'{backend} {mode}'
  if config.get('variant'):
    title += f' {config["variant"]}'
  return title


def marker_pattern(*markers: str) -> re.Pattern[str]:
  """Returns the pattern that finds any of the markers as a word of its own."""
  return re.compile(
      _MARKER_WORD % '|'.join(re.escape(marker) for marker in markers)
  )


# The first of these in a stdout line decides what the line is.
MARKER_PATTERN = marker_pattern(TIMING_MARKER, CONFIG_MARKER)
GRAPH_PATTERN = marker_pattern(GRAPH_MARKER)


def parse_marker_line(
    line: str, marker: str, pattern: re.Pattern[str] = MARKER_PATTERN
) -> dict[str, Any] | None:
  """Returns the JSON object of a line whose first marker is `marker`.

  The marker may stand anywhere in the line (for example behind a log
  prefix) as a word of its own; the payload is the rest of the line. The
  first marker of a line decides what the line is, so a marker word inside
  the payload of another marker changes nothing.

  Args:
    line: One line of the runner's output.
    marker: The marker wanted, for example `TIMING_MARKER`.
    pattern: Matches the markers that can decide what the line is.

  Returns:
    The object, or None if the first marker of the line is not `marker`.

  Raises:
    ValueError: If the payload after the marker is not a JSON object, or it
      holds a number that JSON does not have: NaN, Infinity, or a literal
      beyond the range of a float.
  """
  match = pattern.search(line)
  if match is None or match.group(0) != marker:
    return None
  payload = line[match.end() :].strip()
  try:
    obj = loads_strict_json(payload)
  except ValueError as e:
    raise ValueError(
        f'{marker} line with a payload that is not JSON: {line!r} ({e})'
    ) from e
  if not isinstance(obj, dict):
    raise ValueError(f'{marker} line whose payload is not an object: {line!r}')
  return obj


def canonical_timing(
    obj: Mapping[str, Any], steps: int
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
  """Sorts the keys of a timing object into the benchmark's and the others.

  Args:
    obj: The parsed object of an `OMNI_V2V_TIMING` line.
    steps: Denoising steps the runner was asked for.

  Returns:
    `(timing, extra, findings)`. `timing` has the keys of
    `TIMING_REQUIRED_KEYS` the object provides, under their own name or an
    alias of `TIMING_ALIASES`; `dit_ms` may come from the sum of a
    `denoise_step_ms` list of `steps` durations. `extra` has every other key
    (the step list included). `findings` has one message for each duration
    that is reported twice with values more than 0.01 ms apart, for a key and
    its alias that disagree, and for a malformed step list.
  """
  timing: dict[str, Any] = {}
  extra: dict[str, Any] = {}
  findings = []
  for key, value in obj.items():
    canonical = TIMING_ALIASES.get(key, key)
    if canonical not in TIMING_REQUIRED_KEYS:
      extra[key] = value
    elif canonical not in timing:
      timing[canonical] = value
    elif not _agree(canonical, timing[canonical], value):
      findings.append(
          f'{key} is {value!r} but {canonical} is also reported as'
          f' {timing[canonical]!r}'
      )
  if TIMING_STEP_LIST_KEY in obj:
    step_values = obj[TIMING_STEP_LIST_KEY]
    if not isinstance(step_values, list):
      findings.append(f'{TIMING_STEP_LIST_KEY} is not a list')
    elif len(step_values) != steps:
      findings.append(
          f'{TIMING_STEP_LIST_KEY} has {len(step_values)} entries, expected'
          f' {steps}'
      )
    else:
      bad = [
          f'{TIMING_STEP_LIST_KEY}[{i}] is {value!r}, expected a finite'
          ' number >= 0'
          for i, value in enumerate(step_values)
          if not _is_duration(value)
      ]
      findings.extend(bad)
      if not bad:
        total = math.fsum(step_values)
        if 'dit_ms' not in timing:
          timing['dit_ms'] = total
        elif not _agree('dit_ms', timing['dit_ms'], total):
          findings.append(
              f'dit_ms is {timing["dit_ms"]!r} but {TIMING_STEP_LIST_KEY}'
              f' sums to {total!r}'
          )
  return timing, extra, findings


def validate_timing(
    obj: Mapping[str, Any], profile: Profile, steps: int, expected_seed: int
) -> list[str]:
  """Checks a timing object against the request it answers.

  Args:
    obj: The parsed object of an `OMNI_V2V_TIMING` line.
    profile: The profile the runner was asked for.
    steps: Denoising steps it was asked for.
    expected_seed: Seed of the clip this line must describe.

  Returns:
    One message per finding; empty if the object is valid. Unknown keys are
    not findings. The total may exceed the sum of the three stages (a runner
    may spend time between them) but must not fall short of it.
  """
  timing, _, findings = canonical_timing(obj, steps)
  missing = [key for key in TIMING_REQUIRED_KEYS if key not in timing]
  if missing:
    return findings + [f'missing key {key}' for key in missing]
  for key, expected in (
      ('frames', profile.frames),
      ('height', profile.height),
      ('width', profile.width),
      ('steps', steps),
      ('seed', expected_seed),
  ):
    value = timing[key]
    if not isinstance(value, int) or isinstance(value, bool):
      findings.append(f'{key} is {value!r}, expected an integer')
    elif value != expected:
      findings.append(f'{key} is {value}, expected {expected}')
  bad_durations = [
      key for key in TIMING_DURATION_KEYS if not _is_duration(timing[key])
  ]
  for key in bad_durations:
    findings.append(f'{key} is {timing[key]!r}, expected a finite number >= 0')
  if not bad_durations:
    stages_ms = math.fsum(timing[key] for key in TIMING_STAGE_KEYS)
    if timing['total_ms'] < stages_ms - TIMING_AGREEMENT_MS:
      findings.append(
          f'total_ms is {timing["total_ms"]!r}, less than the sum of its'
          f' stages {stages_ms!r}'
      )
  return findings


@dataclasses.dataclass(frozen=True)
class RunnerProfile:
  """The command line of a LiteRT runner, as templates.

  Attributes:
    argv: One template per argument; `{name}` refers to a value of
      `RUNNER_PLACEHOLDERS`.
    output: Template of the output path the runner is given; it may refer to
      every value but `{output}`.
  """

  argv: tuple[str, ...]
  output: str


DEFAULT_RUNNER_PROFILE = RunnerProfile(
    argv=DEFAULT_RUNNER_ARGV, output=DEFAULT_RUNNER_OUTPUT
)


def check_runner_profile(profile: RunnerProfile) -> None:
  """Checks the templates of a runner profile.

  Args:
    profile: The profile.

  Raises:
    ValueError: If a template is not a string, is malformed, uses a
      positional or unknown placeholder, or the output template refers to
      `{output}`.
  """
  if not isinstance(profile.output, str):
    raise ValueError(f'"output" is {profile.output!r}, expected a string')
  if 'output' in _placeholders(profile.output, 'output'):
    raise ValueError('"output" refers to {output}, which is its own value')
  if not profile.argv:
    raise ValueError('"argv" is empty')
  for position, template in enumerate(profile.argv):
    if not isinstance(template, str):
      raise ValueError(f'"argv"[{position}] is {template!r}, expected a string')
    _placeholders(template, f'argv[{position}]')


def load_runner_profile(path: str) -> RunnerProfile:
  """Reads a `--runner_profile` file.

  Args:
    path: JSON file `{"argv": [...], "output": "..."}`; `output` is optional and
      defaults to `DEFAULT_RUNNER_OUTPUT`.

  Returns:
    The validated `RunnerProfile`.

  Raises:
    ValueError: If the file cannot be read, is not such an object, has
      another key, or fails `check_runner_profile`. The message names the
      file.
  """
  try:
    with open(path, encoding='utf-8') as f:
      obj = loads_strict_json(f.read())
  except OSError as e:
    raise ValueError(f'{path}: cannot be read: {e}') from e
  except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
    raise ValueError(f'{path}: not valid JSON: {e}') from e
  if not isinstance(obj, dict) or not isinstance(obj.get('argv'), list):
    raise ValueError(f'{path}: not an object with an "argv" list')
  unknown = sorted(set(obj) - {'argv', 'output'})
  if unknown:
    raise ValueError(f'{path}: unknown keys {unknown}')
  profile = RunnerProfile(
      argv=tuple(obj['argv']), output=obj.get('output', DEFAULT_RUNNER_OUTPUT)
  )
  try:
    check_runner_profile(profile)
  except ValueError as e:
    raise ValueError(f'{path}: {e}') from e
  return profile


def expand_runner_profile(
    profile: RunnerProfile, values: Mapping[str, Any]
) -> tuple[list[str], str]:
  """Fills the templates of a runner profile.

  Args:
    profile: The profile.
    values: A value for every name of `RUNNER_PLACEHOLDERS` except `output`.
      None stands for "not given"; an argument that refers to an optional
      placeholder (`RUNNER_OPTIONAL_PLACEHOLDERS`) without a value is left out.

  Returns:
    `(arguments, output)`: the runner's arguments after its program name, and
    the output path they refer to.

  Raises:
    ValueError: If a template is wrong (see `check_runner_profile`), a value
      is missing, or a template refers to a required value that is None.
  """
  check_runner_profile(profile)
  filled = dict(values)
  filled.pop('output', None)
  missing = [
      name
      for name in RUNNER_PLACEHOLDERS
      if name != 'output' and name not in filled
  ]
  if missing:
    raise ValueError(f'no value for the runner placeholders {missing}')
  output = _fill(profile.output, 'output', filled)
  if output is None:
    raise ValueError('"output" refers to a value that is not given')
  filled['output'] = output
  arguments = []
  for position, template in enumerate(profile.argv):
    argument = _fill(template, f'argv[{position}]', filled)
    if argument is not None:
      arguments.append(argument)
  return arguments, output


def clip_output_paths(output: str, num_clips: int) -> list[str]:
  """Returns the files the runner writes for an output path.

  Args:
    output: The path the runner is given.
    num_clips: Number of clips of the process.

  Returns:
    `[output]` for one clip, else `<stem>_<iii><extension>` for clip `i`, with
    three digits.
  """
  if num_clips == 1:
    return [output]
  stem, extension = os.path.splitext(output)
  return [f'{stem}_{index:03d}{extension}' for index in range(num_clips)]


def parity_level(summary: Mapping[str, Any]) -> str:
  """Classifies how close a run is to the reference run.

  Args:
    summary: The `summary` of a compare file: `n_frames`, `n_identical_frames`,
      and the statistics `psnr_db`, `ssim` and `temporal_ssim` (objects with
      `median` and `min`; None where there is nothing to measure).

  Returns:
    'identical' if every frame is identical; 'mismatch' if the median SSIM is
    below 0.30; 'strict' if the median PSNR is at least 30 dB, the median
    SSIM at least 0.90, the minimum frame SSIM at least 0.80 and the median
    temporal SSIM at least 0.80 (a clip of one frame has no temporal SSIM,
    which then does not count); else 'loose'.
  """
  if (
      summary['n_frames']
      and summary['n_identical_frames'] == summary['n_frames']
  ):
    return PARITY_IDENTICAL
  ssim = summary['ssim']
  if ssim['median'] < MISMATCH_SSIM:
    return PARITY_MISMATCH
  psnr = summary['psnr_db']
  temporal = summary.get('temporal_ssim')
  strict = (
      psnr is not None
      and psnr['median'] is not None
      and psnr['median'] >= STRICT_MEDIAN_PSNR_DB
      and ssim['median'] >= STRICT_MEDIAN_SSIM
      and ssim['min'] >= STRICT_MIN_SSIM
      and (
          temporal is None
          or temporal['median'] is None
          or temporal['median'] >= STRICT_MEDIAN_TEMPORAL_SSIM
      )
  )
  return PARITY_STRICT if strict else PARITY_LOOSE


def _placeholders(template: str, where: str) -> list[str]:
  """Returns the placeholder names of a template; raises for a bad one."""
  try:
    fields = list(string.Formatter().parse(template))
  except ValueError as e:
    raise ValueError(f'{where} {template!r} is malformed: {e}') from e
  names = []
  for _, name, format_spec, conversion in fields:
    if name is None:
      continue
    if name not in RUNNER_PLACEHOLDERS or format_spec or conversion:
      raise ValueError(
          f'{where} {template!r} uses the unknown placeholder {{{name}}};'
          f' the placeholders are {list(RUNNER_PLACEHOLDERS)}'
      )
    names.append(name)
  return names


def _fill(template: str, where: str, values: Mapping[str, Any]) -> str | None:
  """Fills a template; None if it refers to an optional value not given."""
  names = _placeholders(template, where)
  absent = [name for name in names if values.get(name) is None]
  if any(name not in RUNNER_OPTIONAL_PLACEHOLDERS for name in absent):
    required = [
        name for name in absent if name not in RUNNER_OPTIONAL_PLACEHOLDERS
    ]
    raise ValueError(
        f'{where} {template!r} refers to {required}, which have no value'
    )
  if absent:
    return None
  return template.format(**{name: values[name] for name in names})


def _reject_constant(name: str) -> Any:
  """`parse_constant` of `json.loads` that refuses NaN and Infinity."""
  raise ValueError(f'{name} is not a JSON value')


def _finite_float(text: str) -> float:
  """`parse_float` of `json.loads` that refuses literals like 1e999."""
  value = float(text)
  if not math.isfinite(value):
    raise ValueError(f'{text} is beyond the range of a float')
  return value


def _is_count(value: Any) -> bool:
  """Whether a value is a non-negative integer (and not a bool)."""
  return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_duration(value: Any) -> bool:
  """Whether a value is a finite number >= 0 (and not a bool)."""
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
      and value >= 0
  )


def _agree(key: str, first: Any, second: Any) -> bool:
  """Whether two reports of one canonical key agree."""
  if isinstance(first, bool) or isinstance(second, bool):
    return False
  if key in TIMING_INT_KEYS:
    return (
        isinstance(first, int)
        and isinstance(second, int)
        and first == second
    )
  if _is_duration(first) and _is_duration(second):
    return abs(first - second) <= TIMING_AGREEMENT_MS
  return type(first) is type(second) and first == second


def _element_count(shape: Sequence[int]) -> int:
  count = 1
  for dimension in shape:
    count *= dimension
  return count
