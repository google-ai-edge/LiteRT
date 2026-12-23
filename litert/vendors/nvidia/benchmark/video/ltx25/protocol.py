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
"""Shared inputs and contracts of the LTX-2.5 benchmark (stdlib only).

Every backend of the benchmark generates the same clips: clip `i` of a process
uses seed `i`, prompt `i mod 4` of prompts.txt and slice `i` of each canonical
float32 noise file in token layout (`video_init_noise_f32.npy`,
`audio_init_noise_f32.npy`, `video_step_noise_f32.npy`,
`audio_step_noise_f32.npy`).

Nothing here imports NumPy, Pillow or torch, so the benchmark drivers can
validate their inputs with a bare interpreter.
"""

from __future__ import annotations

import array
import ast
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import hashlib
import json
import math
import os
import re
import string
import struct
import sys
import types
from typing import Any
import wave

MODEL = 'ltx-2.5-distilled'
NUM_PROMPTS = 4
DEFAULT_K = 8
TOKEN_DIM = 128
VAE_TEMPORAL = 8
VAE_SPATIAL = 32
SIZE_MULTIPLE = 64
MIN_FRAMES = 9
AUDIO_LATENTS_PER_SECOND = 25.0
DEFAULT_FPS = 24.0
SIGMAS = (
    1.0,
    0.99375,
    0.9875,
    0.98125,
    0.975,
    0.909375,
    0.725,
    0.421875,
    0.0,
)
STAGE2_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)
NON_TERMINAL_STEPS = 7

FORMAL_PIPELINE = 'one_stage'
PIPELINES = ('one_stage', 'two_stage')
FORMAL_STEPS = types.MappingProxyType({'one_stage': 8, 'two_stage': 11})

PROMPTS_NAME = 'prompts.txt'
PROMPTS_SHA256 = (
    '239466d8bb4f63c6ac26347c066c1ba544b694cd8cb2eb0594ceacc3c510bc64'
)
MANIFEST_NAME = 'inputs_manifest.json'
MANIFEST_SCHEMA = 't2v-inputs/1'

VIDEO_INIT_NOISE_FILE = 'video_init_noise_f32.npy'
AUDIO_INIT_NOISE_FILE = 'audio_init_noise_f32.npy'
VIDEO_STEP_NOISE_FILE = 'video_step_noise_f32.npy'
AUDIO_STEP_NOISE_FILE = 'audio_step_noise_f32.npy'
NOISE_FILES = (
    VIDEO_INIT_NOISE_FILE,
    AUDIO_INIT_NOISE_FILE,
    VIDEO_STEP_NOISE_FILE,
    AUDIO_STEP_NOISE_FILE,
)
INPUT_FILES = (PROMPTS_NAME,) + NOISE_FILES

NOISE_CONTRACT_CANONICAL = 'canonical'
NOISE_CONTRACT_UPSTREAM = 'upstream'
NOISE_CONTRACT_CANONICAL_VAE_RNG = 'canonical+vae-rng'

DEGENERATE_STD = 2.0
MISMATCH_SSIM = 0.30
STRICT_PSNR_DB = 30.0
STRICT_SSIM = 0.90
STRICT_MIN_FRAME_SSIM = 0.80
STRICT_TEMPORAL_SSIM = 0.80
SILENCE_DBFS = -60.0
STRICT_AUDIO_LOG_MEL_MAE_DB = 3.0
STRICT_AUDIO_PEARSON_R = 0.90

PARITY_IDENTICAL = 'identical'
PARITY_STRICT = 'strict'
PARITY_LOOSE = 'loose'
PARITY_MISMATCH = 'mismatch'

TIMING_MARKER = 'OMNI_T2V_TIMING'
CONFIG_MARKER = 'OMNI_T2V_CONFIG'
STAGE_MARKER = 'OMNI_T2V_STAGE'
ALL_MARKERS = (TIMING_MARKER, CONFIG_MARKER, STAGE_MARKER)

TIMING_SCHEMA_VERSION = 0
TIMING_REQUIRED_KEYS = (
    'schema_version',
    'pipeline',
    'width',
    'height',
    'num_frames',
    'fps',
    'audio_sample_rate',
    'steps',
    'seed',
    'init_ms',
    'text_encode_ms',
    'denoise_step_ms',
    'denoise_ms',
    'video_vae_decode_ms',
    'audio_vae_decode_ms',
    'total_ms',
)
TIMING_OPTIONAL_KEYS = (
    'upscale_ms',
    'stage1_load_ms',
    'stage2_load_ms',
    'stage3_load_ms',
    'stage1_unload_ms',
    'stage2_unload_ms',
    'stage3_unload_ms',
    'write_ms',
    'peak_vram_mb',
)
TIMING_STAGE_LOAD_KEYS = (
    'stage1_load_ms',
    'stage2_load_ms',
    'stage3_load_ms',
)
TIMING_STAGE_UNLOAD_KEYS = (
    'stage1_unload_ms',
    'stage2_unload_ms',
    'stage3_unload_ms',
)
TIMING_ALIASES: Mapping[str, str] = types.MappingProxyType({})

DEFAULT_RUNNER_ARGV = (
    '--model_name={model_name}',
    '--model_path={model_path}',
    '--backend={backend}',
    '--litert_dispatch_lib_dir={dispatch_dir}',
    '--cache_dir={cache_dir}',
    '--pipeline={pipeline}',
    '--prompts_file={prompts}',
    '--width={width}',
    '--height={height}',
    '--num_frames={frames}',
    '--fps={fps}',
    '--steps={steps}',
    '--seed=0',
    '--num_videos={num_clips}',
    '--init_video_noise_path={video_init_noise}',
    '--init_audio_noise_path={audio_init_noise}',
    '--step_video_noise_path={video_step_noise}',
    '--step_audio_noise_path={audio_step_noise}',
    '--output_dir={out_dir}/outputs',
)
DEFAULT_RUNNER_OUTPUT = '{out_dir}/outputs'
RUNNER_PLACEHOLDERS = frozenset({
    'model_name',
    'model_path',
    'backend',
    'dispatch_dir',
    'cache_dir',
    'pipeline',
    'prompts',
    'width',
    'height',
    'frames',
    'fps',
    'steps',
    'num_clips',
    'video_init_noise',
    'audio_init_noise',
    'video_step_noise',
    'audio_step_noise',
    'out_dir',
    'output_dir',
})
RUNNER_OPTIONAL_PLACEHOLDERS = frozenset({
    'dispatch_dir',
    'video_init_noise',
    'audio_init_noise',
    'video_step_noise',
    'audio_step_noise',
})

QUANTIZATION_VALUES = ('fp8-cast', 'fp8-scaled-mm', 'none')
OFFLOAD_VALUES = ('none', 'cpu', 'disk')

_NPY_MAGIC = b'\x93NUMPY'
_NPY_DESCR_F4 = '<f4'
_NPY_HEADER_ALIGNMENT = 64
_FLOAT32_BYTES = 4
_HASH_CHUNK_BYTES = 1 << 20
_WRITE_CHUNK_VALUES = 1 << 16
_PROMPT_BAD_CHARACTER = re.compile(r'[^A-Za-z ,.\-]')
_CONFIG_ID_PART = re.compile(r'[a-z0-9_.\-]+')
_MARKER_WORD = r'(?:^|(?<=\s))(?:%s)(?=\s|$)'
_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_DESCR_PATTERN = re.compile(r'^[<>|=]([biuf])([1248])$')
_FORMATTER = string.Formatter()


@dataclasses.dataclass(frozen=True)
class Profile:
  """Video clip geometry and frame rate.

  Attributes:
    name: Profile identifier used in manifests and configuration ids.
    frames: Number of pixel frames (`8k + 1 >= 9`).
    height: Pixel height (positive multiple of 64).
    width: Pixel width (positive multiple of 64).
    fps: Frame rate in frames per second.
  """

  name: str
  frames: int
  height: int
  width: int
  fps: float = DEFAULT_FPS


PRESETS: Mapping[str, Profile] = types.MappingProxyType({
    'f121_512x768': Profile(
        name='f121_512x768', frames=121, height=512, width=768, fps=24.0
    ),
    'f25_512x768': Profile(
        name='f25_512x768', frames=25, height=512, width=768, fps=24.0
    ),
    'f25_384x512': Profile(
        name='f25_384x512', frames=25, height=384, width=512, fps=24.0
    ),
})


def custom_profile_name(
    frames: int, height: int, width: int, fps: float = DEFAULT_FPS
) -> str:
  """Returns the canonical name for a profile (`f<F>_<H>x<W>[_fps<n>]`)."""
  base = f'f{frames}_{height}x{width}'
  if fps == DEFAULT_FPS:
    return base
  fps_text = str(int(fps)) if float(fps).is_integer() else f'{fps:g}'
  return f'{base}_fps{fps_text}'


def video_tokens(profile: Profile) -> int:
  """Returns the number of video latent tokens for `profile`."""
  latent_frames = (profile.frames - 1) // VAE_TEMPORAL + 1
  return (
      latent_frames
      * (profile.height // VAE_SPATIAL)
      * (profile.width // VAE_SPATIAL)
  )


def audio_tokens(profile: Profile) -> int:
  """Returns the number of audio latent tokens for `profile`."""
  return round((profile.frames / profile.fps) * AUDIO_LATENTS_PER_SECOND)


def video_latent_shape(profile: Profile) -> tuple[int, int, int, int]:
  """Returns `(C, F_lat, H_lat, W_lat)` of the video latent for `profile`."""
  return (
      TOKEN_DIM,
      (profile.frames - 1) // VAE_TEMPORAL + 1,
      profile.height // VAE_SPATIAL,
      profile.width // VAE_SPATIAL,
  )


def validate_profile(profile: Profile) -> None:
  """Validates a profile's geometry and token counts.

  Args:
    profile: Profile to check.

  Raises:
    ValueError: Naming the invalid field.
  """
  if (
      not isinstance(profile.name, str)
      or not _CONFIG_ID_PART.fullmatch(profile.name)
  ):
    raise ValueError(
        f'profile.name {profile.name!r} must be non-empty and use only'
        ' [a-z0-9_.-]'
    )
  if (
      not isinstance(profile.frames, int)
      or isinstance(profile.frames, bool)
      or profile.frames < MIN_FRAMES
      or (profile.frames - 1) % VAE_TEMPORAL != 0
  ):
    raise ValueError(
        f'frames must be 8k+1 >= {MIN_FRAMES}, got {profile.frames!r}'
    )
  for field_name, value in (
      ('height', profile.height),
      ('width', profile.width),
  ):
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
        or value % SIZE_MULTIPLE != 0
    ):
      raise ValueError(
          f'{field_name} must be a positive multiple of {SIZE_MULTIPLE}, got'
          f' {value!r}'
      )
  if (
      not isinstance(profile.fps, (int, float))
      or isinstance(profile.fps, bool)
      or not math.isfinite(profile.fps)
      or profile.fps <= 0
  ):
    raise ValueError(
        f'fps must be a finite positive number, got {profile.fps!r}'
    )
  tv = video_tokens(profile)
  ta = audio_tokens(profile)
  if ta < 1:
    raise ValueError(
        f'audio_tokens must be >= 1, got {ta} for frames={profile.frames},'
        f' fps={profile.fps}'
    )
  if tv == ta:
    raise ValueError(
        f'video_tokens ({tv}) must differ from audio_tokens ({ta})'
    )


def make_profile(
    frames: int,
    height: int,
    width: int,
    fps: float = DEFAULT_FPS,
    name: str | None = None,
) -> Profile:
  """Builds and validates a `Profile`.

  Args:
    frames: Number of frames of a clip.
    height: Frame height in pixels.
    width: Frame width in pixels.
    fps: Frame rate in frames per second.
    name: Name of the profile. None derives the name from the other arguments
      with `custom_profile_name`.

  Returns:
    The validated profile.

  Raises:
    ValueError: If the profile is not valid.
  """
  if (
      not isinstance(frames, int)
      or isinstance(frames, bool)
      or frames < MIN_FRAMES
      or (frames - 1) % VAE_TEMPORAL != 0
  ):
    raise ValueError(
        f'frames must be 8k+1 >= {MIN_FRAMES}, got {frames!r}'
    )
  for field_name, value in (('height', height), ('width', width)):
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
        or value % SIZE_MULTIPLE != 0
    ):
      raise ValueError(
          f'{field_name} must be a positive multiple of {SIZE_MULTIPLE}, got'
          f' {value!r}'
      )
  if (
      not isinstance(fps, (int, float))
      or isinstance(fps, bool)
      or not math.isfinite(fps)
      or fps <= 0
  ):
    raise ValueError(f'fps must be a finite positive number, got {fps!r}')
  resolved_name = (
      name
      if name is not None
      else custom_profile_name(frames, height, width, float(fps))
  )
  profile = Profile(
      name=resolved_name,
      frames=frames,
      height=height,
      width=width,
      fps=float(fps),
  )
  validate_profile(profile)
  return profile


def profile_from_dict(data: Mapping[str, Any]) -> Profile:
  """Parses and validates a `Profile` from a mapping."""
  missing = [
      key for key in ('name', 'frames', 'height', 'width', 'fps')
      if key not in data
  ]
  if missing:
    raise ValueError(f'profile is missing keys: {missing}')
  fps = data['fps']
  if isinstance(fps, bool) or not isinstance(fps, (int, float)):
    raise ValueError(f'fps must be a finite positive number, got {fps!r}')
  profile = Profile(
      name=data['name'],
      frames=data['frames'],
      height=data['height'],
      width=data['width'],
      fps=float(fps),
  )
  validate_profile(profile)
  return profile


def torch_mode(quantization: str, offload: str) -> str:
  """Derives `config.mode` from transformer quantization and offload flags.

  Args:
    quantization: One of `'fp8-cast'`, `'fp8-scaled-mm'`, `'none'`.
    offload: Transformer offload mode, one of `'none'`, `'cpu'`, `'disk'`.

  Returns:
    One of `'eager_stream'`, `'eager_fp8'`, `'eager_fp8mm'`, `'eager'`.

  Raises:
    ValueError: If an argument is outside the allowed values.
  """
  if quantization not in QUANTIZATION_VALUES:
    raise ValueError(
        f'quantization must be one of {QUANTIZATION_VALUES}, got'
        f' {quantization!r}'
    )
  if offload not in OFFLOAD_VALUES:
    raise ValueError(
        f'offload must be one of {OFFLOAD_VALUES}, got {offload!r}'
    )
  if offload != 'none':
    return 'eager_stream'
  if quantization == 'fp8-cast':
    return 'eager_fp8'
  if quantization == 'fp8-scaled-mm':
    return 'eager_fp8mm'
  return 'eager'


def load_prompts(path: str) -> list[str]:
  """Reads the prompt file of the benchmark.

  Args:
    path: File with one prompt per line.

  Returns:
    The prompts in file order; the prompt index is the zero-based line number.

  Raises:
    ValueError: If the file is not exactly `NUM_PROMPTS` lines of characters
      from `[A-Za-z ,.-]` with LF line endings and a final newline, without
      empty lines and without leading or trailing spaces.
  """
  with open(path, 'rb') as f:
    raw = f.read()
  lines = raw.split(b'\n')
  if lines.pop():
    raise ValueError(
        f'{path}: line {len(lines) + 1}: the file does not end with a newline'
    )
  prompts = []
  for number, line in enumerate(lines, start=1):
    where = f'{path}: line {number}'
    if b'\r' in line:
      raise ValueError(f'{where}: carriage return (CR) character')
    try:
      text = line.decode('ascii')
    except UnicodeDecodeError as e:
      raise ValueError(f'{where}: non-ASCII character') from e
    if not text:
      raise ValueError(f'{where}: empty line')
    if text != text.strip(' '):
      raise ValueError(f'{where}: leading or trailing space')
    bad = _PROMPT_BAD_CHARACTER.search(text)
    if bad:
      raise ValueError(
          f'{where}: character {bad.group()!r} is outside [A-Za-z ,.-]'
      )
    prompts.append(text)
  if len(prompts) != NUM_PROMPTS:
    raise ValueError(
        f'{path}: expected {NUM_PROMPTS} prompts, found {len(prompts)} lines'
    )
  return prompts


@dataclasses.dataclass(frozen=True)
class ClipRequest:
  """One clip of a benchmark process.

  Attributes:
    index: Position of the clip in the process, from 0.
    kind: `'warmup'` for clips whose timings are discarded, else `'timed'`.
    seed: Seed label of the clip; equal to `index`.
    noise_slice: Slice of each canonical noise file; equal to `index`.
    prompt_index: Zero-based line of the prompt file, `index % num_prompts`.
  """

  index: int
  kind: str
  seed: int
  noise_slice: int
  prompt_index: int


def build_schedule(
    num_warmup: int, num_timed: int, num_prompts: int = NUM_PROMPTS
) -> list[ClipRequest]:
  """Returns the clips one process generates, warm-up clips first."""
  if (
      not isinstance(num_warmup, int)
      or isinstance(num_warmup, bool)
      or num_warmup < 0
  ):
    raise ValueError(f'num_warmup must be >= 0, got {num_warmup!r}')
  if (
      not isinstance(num_timed, int)
      or isinstance(num_timed, bool)
      or num_timed < 1
  ):
    raise ValueError(f'num_timed must be >= 1, got {num_timed!r}')
  if (
      not isinstance(num_prompts, int)
      or isinstance(num_prompts, bool)
      or num_prompts < 1
  ):
    raise ValueError(f'num_prompts must be >= 1, got {num_prompts!r}')
  return [
      ClipRequest(
          index=index,
          kind='warmup' if index < num_warmup else 'timed',
          seed=index,
          noise_slice=index,
          prompt_index=index % num_prompts,
      )
      for index in range(num_warmup + num_timed)
  ]


@dataclasses.dataclass(frozen=True)
class NpyHeader:
  """Header of a `.npy` file.

  Attributes:
    version: Format version as `(major, minor)`.
    descr: dtype descriptor of the array, for example `'<f4'`.
    fortran_order: Whether the array data is stored in Fortran order.
    shape: Shape of the array.
    data_offset: Byte offset of the array data in the file.
  """

  version: tuple[int, int]
  descr: str
  fortran_order: bool
  shape: tuple[int, ...]
  data_offset: int


def read_npy_header(path: str) -> NpyHeader:
  """Reads the header of a `.npy` file of format version 1.0, 2.0 or 3.0."""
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


def check_npy_file(
    path: str, descr: str, shape: tuple[int, ...]
) -> NpyHeader:
  """Checks a `.npy` file's dtype, C order, exact shape and payload length."""
  itemsize = _descr_itemsize(descr)
  header = read_npy_header(path)
  if header.descr != descr:
    raise ValueError(
        f'{path}: dtype descr is {header.descr!r}, expected {descr!r}'
    )
  if header.fortran_order:
    raise ValueError(f'{path}: fortran_order is True, expected C order')
  if header.shape != tuple(shape):
    raise ValueError(
        f'{path}: shape is {header.shape}, expected {tuple(shape)}'
    )
  expected_bytes = _element_count(header.shape) * itemsize
  payload_bytes = os.path.getsize(path) - header.data_offset
  if payload_bytes != expected_bytes:
    raise ValueError(
        f'{path}: payload size is {payload_bytes} bytes, expected'
        f' {expected_bytes} for shape {header.shape}'
    )
  return header


def write_npy(
    path: str,
    descr: str,
    shape: tuple[int, ...],
    payload: bytes | bytearray | memoryview[int],
) -> None:
  """Writes a format 1.0 C-order `.npy` file atomically."""
  itemsize = _descr_itemsize(descr)
  if not all(_is_count(dim) for dim in shape):
    raise ValueError(f'{path}: invalid shape {shape!r}')
  expected_bytes = _element_count(shape) * itemsize
  if len(payload) != expected_bytes:
    raise ValueError(
        f'{path}: payload is {len(payload)} bytes for shape {shape} and'
        f' descr {descr!r}, expected {expected_bytes}'
    )
  temporary_path = f'{path}.tmp{os.getpid()}'
  try:
    with open(temporary_path, 'wb') as f:
      f.write(npy_v1_header(descr, shape))
      f.write(payload)
    os.replace(temporary_path, path)
  finally:
    if os.path.exists(temporary_path):
      os.remove(temporary_path)


def write_npy_f4(
    path: str, shape: tuple[int, ...], values: Iterable[float]
) -> None:
  """Writes a `.npy` file, format 1.0, little-endian float32, C order."""
  expected = _element_count(shape)
  temporary_path = f'{path}.tmp{os.getpid()}'
  written = 0
  try:
    with open(temporary_path, 'wb') as f:
      f.write(npy_v1_header(_NPY_DESCR_F4, shape))
      chunk = array.array('f')
      for value in values:
        chunk.append(value)
        if len(chunk) == _WRITE_CHUNK_VALUES:
          written += _write_float32_chunk(f, chunk)
          chunk = array.array('f')
      written += _write_float32_chunk(f, chunk)
    if written != expected:
      raise ValueError(
          f'{path}: got {written} values for shape {shape}, expected {expected}'
      )
    os.replace(temporary_path, path)
  finally:
    if os.path.exists(temporary_path):
      os.remove(temporary_path)


def read_npy_f4_slice(
    path: str, header: NpyHeader, k: int
) -> array.array[float]:
  """Reads slice `k` along axis 0 of a `<f4` C-order `.npy` file."""
  if header.descr != _NPY_DESCR_F4 or header.fortran_order:
    raise ValueError(
        f"{path}: need '<f4' in C order, found descr {header.descr!r},"
        f' fortran_order {header.fortran_order}'
    )
  if not header.shape or not 0 <= k < header.shape[0]:
    raise ValueError(f'{path}: slice {k} is out of range for {header.shape}')
  slice_elements = _element_count(header.shape[1:])
  slice_bytes = slice_elements * _FLOAT32_BYTES
  with open(path, 'rb') as f:
    f.seek(header.data_offset + k * slice_bytes)
    payload = f.read(slice_bytes)
  if len(payload) != slice_bytes:
    raise ValueError(f'{path}: truncated payload in slice {k}')
  values = array.array('f')
  values.frombytes(payload)
  if sys.byteorder == 'big':
    values.byteswap()
  return values


def sha256_bytes(data: bytes) -> str:
  """Returns the sha256 of `data` as lower-case hex."""
  return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
  """Returns the sha256 of a file as lower-case hex."""
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    while chunk := f.read(_HASH_CHUNK_BYTES):
      digest.update(chunk)
  return digest.hexdigest()


def expected_noise_shapes(
    profile: Profile, k: int
) -> dict[str, tuple[int, ...]]:
  """Returns the required `.npy` shapes for `profile` and `k` slices."""
  tv = video_tokens(profile)
  ta = audio_tokens(profile)
  return {
      VIDEO_INIT_NOISE_FILE: (k, tv, TOKEN_DIM),
      AUDIO_INIT_NOISE_FILE: (k, ta, TOKEN_DIM),
      VIDEO_STEP_NOISE_FILE: (k, NON_TERMINAL_STEPS, tv, TOKEN_DIM),
      AUDIO_STEP_NOISE_FILE: (k, NON_TERMINAL_STEPS, ta, TOKEN_DIM),
  }


def content_id(entries: Sequence[Mapping[str, Any]]) -> str:
  """Returns sha256 over the canonical JSON of sorted `[file, sha256]` pairs."""
  pairs = sorted([entry['file'], entry['sha256']] for entry in entries)
  canonical = json.dumps(
      pairs, separators=(',', ':'), ensure_ascii=True, allow_nan=False
  )
  return sha256_bytes(canonical.encode('utf-8'))


def manifest_entry(
    directory: str, filename: str, kind: str
) -> dict[str, Any]:
  """Builds one file entry for `inputs_manifest.json`."""
  path = os.path.join(directory, filename)
  dtype: str | None = None
  shape: list[int] | None = None
  if filename.endswith('.npy'):
    header = read_npy_header(path)
    dtype = header.descr
    shape = list(header.shape)
  return {
      'file': filename,
      'kind': kind,
      'dtype': dtype,
      'shape': shape,
      'bytes': os.path.getsize(path),
      'sha256': sha256_file(path),
  }


def build_manifest(
    profile: Profile,
    k: int,
    entries: Sequence[Mapping[str, Any]],
    tools: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Assembles a deterministic `t2v-inputs/1` manifest dictionary.

  Args:
    profile: Clip profile that the inputs were generated for.
    k: Number of canonical clip slices in the noise files.
    entries: One entry per input file. The manifest lists them sorted by file
      name.
    tools: Versions of the tools that generated the files, keyed by tool
      name. None records an empty mapping.

  Returns:
    The manifest dictionary.

  Raises:
    ValueError: If `profile` is not valid or `k` is not an integer >= 1.
  """
  validate_profile(profile)
  if not isinstance(k, int) or isinstance(k, bool) or k < 1:
    raise ValueError(f'k must be an integer >= 1, got {k!r}')
  sorted_entries = sorted(
      (dict(entry) for entry in entries), key=lambda entry: entry['file']
  )
  return {
      'schema': MANIFEST_SCHEMA,
      'generator': 'make_ltx25_inputs',
      'generator_version': 1,
      'model': MODEL,
      'pipeline': FORMAL_PIPELINE,
      'steps': FORMAL_STEPS[FORMAL_PIPELINE],
      'k': k,
      'profile': dataclasses.asdict(profile),
      'token_counts': {
          'video': video_tokens(profile),
          'audio': audio_tokens(profile),
      },
      'token_layout': {
          'video': 'b c f h w -> b (f h w) c',
          'audio': 'b c t m -> b t (c m)',
      },
      'tools': dict(tools) if tools is not None else {},
      'content_id': content_id(sorted_entries),
      'files': sorted_entries,
  }


def _reject_non_finite(token: str) -> Any:
  """Rejects non-finite JSON constants (`NaN`, `Infinity`, `-Infinity`)."""
  raise ValueError(f'non-finite JSON constant {token!r}')


def _finite_float(token: str) -> float:
  value = float(token)
  if not math.isfinite(value):
    raise ValueError(f'non-finite JSON float {token!r}')
  return value


def loads_strict_json(text: str) -> Any:
  """Parses strict JSON, rejecting NaN, Infinity, and overflowing floats."""
  return json.loads(
      text,
      parse_constant=_reject_non_finite,
      parse_float=_finite_float,
  )


def read_manifest(inputs_dir: str) -> dict[str, Any]:
  """Reads `inputs_manifest.json` from `inputs_dir`."""
  path = os.path.join(inputs_dir, MANIFEST_NAME)
  try:
    with open(path, encoding='utf-8') as f:
      manifest = loads_strict_json(f.read())
  except FileNotFoundError as e:
    raise ValueError(f'{path}: no inputs manifest') from e
  except (json.JSONDecodeError, ValueError) as e:
    raise ValueError(f'{path}: not valid JSON: {e}') from e
  if (
      not isinstance(manifest, dict)
      or manifest.get('schema') != MANIFEST_SCHEMA
      or not isinstance(manifest.get('files'), list)
  ):
    raise ValueError(f'{path}: not a {MANIFEST_SCHEMA} manifest')
  for position, entry in enumerate(manifest['files']):
    if not isinstance(entry, dict) or not isinstance(entry.get('file'), str):
      raise ValueError(
          f'{path}: entry {position} of "files" is not an object with a'
          ' "file" name'
      )
  return manifest


def write_manifest(inputs_dir: str, manifest: Mapping[str, Any]) -> None:
  """Writes `inputs_manifest.json` atomically."""
  path = os.path.join(inputs_dir, MANIFEST_NAME)
  temporary_path = f'{path}.tmp{os.getpid()}'
  try:
    with open(temporary_path, 'w', encoding='utf-8') as f:
      json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
      f.write('\n')
    os.replace(temporary_path, path)
  finally:
    if os.path.exists(temporary_path):
      os.remove(temporary_path)


def verify_inputs(inputs_dir: str) -> dict[str, Any]:
  """Verifies an LTX-2.5 inputs directory against its manifest.

  Args:
    inputs_dir: Directory holding `inputs_manifest.json`, `prompts.txt` and
      the four canonical `.npy` noise files.

  Returns:
    The verified manifest dictionary.

  Raises:
    ValueError: Naming the file and property that failed verification.
  """
  manifest_path = os.path.join(inputs_dir, MANIFEST_NAME)
  manifest = read_manifest(inputs_dir)
  for key in ('pipeline', 'k', 'profile', 'content_id', 'files'):
    if key not in manifest:
      raise ValueError(f'{manifest_path}: missing required key {key!r}')
  if manifest['pipeline'] != FORMAL_PIPELINE:
    raise ValueError(
        f'{manifest_path}: pipeline is {manifest["pipeline"]!r}, expected'
        f' {FORMAL_PIPELINE!r}'
    )
  k = manifest['k']
  if not isinstance(k, int) or isinstance(k, bool) or k < 1:
    raise ValueError(f'{manifest_path}: k must be an integer >= 1, got {k!r}')
  if not isinstance(manifest['profile'], dict):
    raise ValueError(f'{manifest_path}: profile is not an object')
  profile = profile_from_dict(manifest['profile'])
  expected_shapes = expected_noise_shapes(profile, k)

  entries_by_file: dict[str, dict[str, Any]] = {}
  for entry in manifest['files']:
    filename = entry['file']
    if filename in entries_by_file:
      raise ValueError(
          f'{manifest_path}: duplicate entry for file {filename!r}'
      )
    entries_by_file[filename] = entry

  for required in INPUT_FILES:
    if required not in entries_by_file:
      raise ValueError(
          f'{manifest_path}: missing required file entry {required!r}'
      )
  unexpected = sorted(set(entries_by_file) - set(INPUT_FILES))
  if unexpected:
    raise ValueError(
        f'{manifest_path}: unexpected file entries {unexpected}'
    )

  for filename in INPUT_FILES:
    entry = entries_by_file[filename]
    missing = [
        key
        for key in ('file', 'kind', 'dtype', 'shape', 'bytes', 'sha256')
        if key not in entry
    ]
    if missing:
      raise ValueError(
          f'{manifest_path}: entry for {filename} is missing keys {missing}'
      )
    if not _is_count(entry['bytes']):
      raise ValueError(
          f'{manifest_path}: entry for {filename} has invalid bytes'
          f' {entry["bytes"]!r}'
      )
    if not isinstance(entry['sha256'], str) or not entry['sha256']:
      raise ValueError(
          f'{manifest_path}: entry for {filename} has invalid sha256'
          f' {entry["sha256"]!r}'
      )
    path = os.path.join(inputs_dir, filename)
    if not os.path.isfile(path):
      raise ValueError(f'{path}: listed in manifest but missing')
    if filename == PROMPTS_NAME:
      load_prompts(path)
    else:
      exp_shape = expected_shapes[filename]
      if entry['dtype'] != _NPY_DESCR_F4:
        raise ValueError(
            f'{filename}: manifest dtype is {entry["dtype"]!r}, expected'
            f' {_NPY_DESCR_F4!r}'
        )
      if entry['shape'] != list(exp_shape):
        raise ValueError(
            f'{filename}: manifest shape is {entry["shape"]!r}, expected'
            f' {list(exp_shape)!r} for profile {profile.name} and k={k}'
        )
      check_npy_file(path, _NPY_DESCR_F4, exp_shape)
    size = os.path.getsize(path)
    if size != entry['bytes']:
      raise ValueError(
          f'{path}: bytes size is {size}, manifest says {entry["bytes"]}'
      )
    digest = sha256_file(path)
    if digest != entry['sha256']:
      raise ValueError(
          f'{path}: sha256 {digest} differs from manifest ({entry["sha256"]})'
      )

  expected_cid = content_id(manifest['files'])
  if manifest['content_id'] != expected_cid:
    raise ValueError(
        f'{manifest_path}: content_id {manifest["content_id"]!r} differs from'
        f' computed {expected_cid!r}'
    )
  return manifest


def config_id(
    backend: str,
    mode: str,
    variant: str | None,
    model: str,
    profile_name: str,
    env_name: str,
    cache_state: str,
) -> str:
  """Returns `{backend}-{mode}[-{variant}]-{model}-{profile}-{env}-{cache}`.

  Args:
    backend: Name of the backend.
    mode: Execution mode of the backend.
    variant: Variant of the mode. None or an empty string leaves the variant
      part out of the id.
    model: Name of the model.
    profile_name: Name of the clip profile.
    env_name: Name of the environment that the run used.
    cache_state: State of the caches at the start of the run.

  Raises:
    ValueError: If a part is not a non-empty string of `[a-z0-9_.-]`.
  """
  parts = [('backend', backend), ('mode', mode)]
  if variant:
    parts.append(('variant', variant))
  parts.extend([
      ('model', model),
      ('profile', profile_name),
      ('env_name', env_name),
      ('cache_state', cache_state),
  ])
  texts = []
  for name, value in parts:
    if not isinstance(value, str) or not _CONFIG_ID_PART.fullmatch(value):
      raise ValueError(
          f'{name} {value!r} must be non-empty and use only [a-z0-9_.-]'
      )
    texts.append(value)
  return '-'.join(texts)


def strip_title(config: Mapping[str, Any]) -> str:
  """Returns the column title of a run in contact strips and plots."""
  backend = str(config.get('backend', ''))
  mode = str(config.get('mode', ''))
  variant = config.get('variant') or ''
  if backend == 'torch' and mode.startswith('eager'):
    return f'PyTorch Eager {variant}' if variant else 'PyTorch Eager'
  if backend == 'litert':
    return f'LiteRT TRT-RTX {variant}' if variant else 'LiteRT TRT-RTX'
  return f'{backend} {mode} {variant}' if variant else f'{backend} {mode}'


def parse_marker_line(
    line: str,
    marker: str,
    markers: Sequence[str] = ALL_MARKERS,
) -> dict[str, Any] | None:
  """Extracts the JSON object of a line whose first marker word is `marker`.

  Args:
    line: One line of stdout or stderr.
    marker: The marker word wanted (leading/trailing spaces ignored).
    markers: All marker words that can claim a line; the first one in `line`
      decides what the line is.

  Returns:
    The parsed JSON object, or None if the first marker is not `marker`.

  Raises:
    ValueError: If the payload after the marker is not a JSON object.
  """
  word = marker.strip()
  pattern = re.compile(
      _MARKER_WORD % '|'.join(re.escape(m.strip()) for m in markers)
  )
  match = pattern.search(line)
  if match is None or match.group(0) != word:
    return None
  payload = line[match.end() :].strip()
  try:
    obj = loads_strict_json(payload)
  except (json.JSONDecodeError, ValueError) as e:
    raise ValueError(
        f'{word} line with a payload that is not JSON ({e}): {line!r}'
    ) from e
  if not isinstance(obj, dict):
    raise ValueError(f'{word} line whose payload is not an object: {line!r}')
  return obj


def normalize_timing(
    obj: Mapping[str, Any],
    aliases: Mapping[str, str] = TIMING_ALIASES,
) -> dict[str, Any]:
  """Returns a copy of `obj` with alias keys mapped to canonical names."""
  normalized: dict[str, Any] = {}
  for key, value in obj.items():
    canonical = aliases.get(key, key)
    if canonical in normalized and key != canonical:
      continue
    normalized[canonical] = value
  return normalized


def validate_timing(
    obj: Mapping[str, Any],
    profile: Profile,
    pipeline: str,
    steps: int,
    expected_seed: int,
    aliases: Mapping[str, str] = TIMING_ALIASES,
) -> list[str]:
  """Checks an `OMNI_T2V_TIMING` v0 object against the request it answers.

  Args:
    obj: Parsed JSON object of a timing line.
    profile: Requested clip profile.
    pipeline: Requested pipeline (`'one_stage'` or `'two_stage'`).
    steps: Requested denoising steps.
    expected_seed: Expected seed label (`clip.index`).
    aliases: Optional alias-to-canonical key mapping.

  Returns:
    List of finding messages; empty if valid. Unknown keys are allowed.
  """
  data = normalize_timing(obj, aliases)
  missing = [key for key in TIMING_REQUIRED_KEYS if key not in data]
  if missing:
    return [f'missing key {key}' for key in missing]

  findings: list[str] = []
  for key, expected in (
      ('schema_version', TIMING_SCHEMA_VERSION),
      ('width', profile.width),
      ('height', profile.height),
      ('num_frames', profile.frames),
      ('steps', steps),
      ('seed', expected_seed),
  ):
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
      findings.append(f'{key} is {value!r}, expected an integer')
    elif value != expected:
      findings.append(f'{key} is {value}, expected {expected}')

  if not isinstance(data['pipeline'], str):
    findings.append(f'pipeline is {data["pipeline"]!r}, expected a string')
  elif data['pipeline'] != pipeline:
    findings.append(f'pipeline is {data["pipeline"]!r}, expected {pipeline!r}')

  fps = data['fps']
  if (
      not isinstance(fps, (int, float))
      or isinstance(fps, bool)
      or not math.isfinite(fps)
      or fps <= 0
  ):
    findings.append(f'fps is {fps!r}, expected a finite positive number')
  elif abs(float(fps) - profile.fps) > 1e-3:
    findings.append(f'fps is {fps}, expected {profile.fps}')

  sample_rate = data['audio_sample_rate']
  if (
      not isinstance(sample_rate, int)
      or isinstance(sample_rate, bool)
      or sample_rate <= 0
  ):
    findings.append(
        f'audio_sample_rate is {sample_rate!r}, expected a positive integer'
    )

  step_values = data['denoise_step_ms']
  if not isinstance(step_values, list):
    findings.append('denoise_step_ms is not a list')
    step_values = []
  elif len(step_values) != steps:
    findings.append(
        f'denoise_step_ms has {len(step_values)} entries, expected {steps}'
    )

  durations: list[tuple[str, Any]] = [
      (key, data[key])
      for key in (
          'init_ms',
          'text_encode_ms',
          'denoise_ms',
          'video_vae_decode_ms',
          'audio_vae_decode_ms',
          'total_ms',
      )
  ] + [(f'denoise_step_ms[{i}]', value) for i, value in enumerate(step_values)]
  for key in TIMING_OPTIONAL_KEYS:
    if key in data and data[key] is not None:
      durations.append((key, data[key]))

  for key, value in durations:
    if not _is_duration(value):
      findings.append(f'{key} is {value!r}, expected a finite number >= 0')
  if not findings:
    exec_ms = (
        float(data['text_encode_ms'])
        + float(data['denoise_ms'])
        + float(data.get('upscale_ms') or 0.0)
        + float(data['video_vae_decode_ms'])
        + float(data['audio_vae_decode_ms'])
    )
    load_ms = (
        sum(float(data[k]) for k in TIMING_STAGE_LOAD_KEYS)
        if all(data.get(k) is not None for k in TIMING_STAGE_LOAD_KEYS)
        else 0.0
    )
    unload_ms = (
        sum(float(data[k]) for k in TIMING_STAGE_UNLOAD_KEYS)
        if all(data.get(k) is not None for k in TIMING_STAGE_UNLOAD_KEYS)
        else 0.0
    )
    parts_min = exec_ms + load_ms + unload_ms
    if float(data['total_ms']) < parts_min - 0.01:
      findings.append(
          f'total_ms is {data["total_ms"]!r}, which is less than'
          f' exec+load+unload ({parts_min!r})'
      )
  return findings


def validate_runner_templates(
    templates: Sequence[str],
    output_template: str | None = None,
) -> None:
  """Validates runner argv and output templates for unknown placeholders.

  Args:
    templates: Templates of the runner arguments.
    output_template: Template of the output path, validated like the others.
      None validates `templates` only.

  Raises:
    ValueError: If a template is not a string, is malformed, or names a
      placeholder that is not in `RUNNER_PLACEHOLDERS`.
  """
  items = list(templates)
  if output_template is not None:
    items.append(output_template)
  for template in items:
    if not isinstance(template, str):
      raise ValueError(f'runner template must be a string, got {template!r}')
    try:
      fields = list(_FORMATTER.parse(template))
    except ValueError as e:
      raise ValueError(f'malformed runner template {template!r}: {e}') from e
    for _, field_name, _, _ in fields:
      if field_name is None:
        continue
      if field_name not in RUNNER_PLACEHOLDERS:
        raise ValueError(
            f'unknown runner placeholder {{{field_name}}} in {template!r};'
            f' allowed: {sorted(RUNNER_PLACEHOLDERS)}'
        )


def render_runner_argv(
    templates: Sequence[str],
    placeholders: Mapping[str, Any],
) -> list[str]:
  """Expands runner argv templates, omitting entries with None optionals."""
  validate_runner_templates(templates)
  rendered: list[str] = []
  for template in templates:
    field_names = [
        name for _, name, _, _ in _FORMATTER.parse(template) if name is not None
    ]
    missing_optional = False
    for name in field_names:
      value = placeholders.get(name)
      if value is None:
        if name in RUNNER_OPTIONAL_PLACEHOLDERS:
          missing_optional = True
          break
        raise ValueError(
            f'required runner placeholder {{{name}}} is missing for'
            f' {template!r}'
        )
    if missing_optional:
      continue
    rendered.append(template.format(**placeholders))
  return rendered


def read_png_size(path: str) -> tuple[int, int]:
  """Reads `(width, height)` from a PNG file's IHDR chunk (stdlib only)."""
  with open(path, 'rb') as f:
    header = f.read(24)
  if len(header) != 24 or header[:8] != _PNG_SIGNATURE:
    raise ValueError(f'{path}: not a PNG file')
  length, chunk_type, width, height = struct.unpack('>I4sII', header[8:24])
  if chunk_type != b'IHDR' or length != 13:
    raise ValueError(f'{path}: invalid PNG IHDR chunk')
  if width < 1 or height < 1:
    raise ValueError(f'{path}: invalid PNG dimensions {width}x{height}')
  return width, height


@dataclasses.dataclass(frozen=True)
class WavInfo:
  """Metadata of a WAV file read with the standard library.

  Attributes:
    sample_rate: Sampling rate in Hz.
    channels: Number of audio channels.
    sample_width: Size of one sample in bytes.
    num_frames: Number of audio frames.
  """

  sample_rate: int
  channels: int
  sample_width: int
  num_frames: int


def read_wav_info(path: str) -> WavInfo:
  """Reads WAV header parameters using the standard library."""
  try:
    with wave.open(path, 'rb') as wf:
      sample_rate = wf.getframerate()
      channels = wf.getnchannels()
      sample_width = wf.getsampwidth()
      num_frames = wf.getnframes()
      comp = wf.getcomptype()
  except (wave.Error, EOFError, struct.error) as e:
    raise ValueError(f'{path}: invalid WAV file: {e}') from e
  if comp != 'NONE':
    raise ValueError(f'{path}: unsupported compressed WAV type {comp!r}')
  if sample_rate < 1 or channels < 1 or sample_width < 1:
    raise ValueError(
        f'{path}: invalid WAV parameters rate={sample_rate},'
        f' channels={channels}, width={sample_width}'
    )
  return WavInfo(
      sample_rate=sample_rate,
      channels=channels,
      sample_width=sample_width,
      num_frames=num_frames,
  )


def parity_level(summary: Mapping[str, Any]) -> str:
  """Classifies video comparison parity: identical, strict, loose, mismatch."""
  n_frames = summary.get('n_frames', 0)
  n_identical = summary.get('n_identical_frames', 0)
  if n_frames > 0 and n_identical == n_frames:
    return PARITY_IDENTICAL
  ssim = summary['ssim']
  if ssim['median'] < MISMATCH_SSIM:
    return PARITY_MISMATCH
  psnr_median = summary['psnr_db']['median']
  temporal_ssim = summary.get('temporal_ssim')
  temporal_median = (
      temporal_ssim['median'] if isinstance(temporal_ssim, Mapping) else None
  )
  strict_psnr = psnr_median is None or psnr_median >= STRICT_PSNR_DB
  strict_ssim = ssim['median'] >= STRICT_SSIM
  strict_min_ssim = ssim['min'] >= STRICT_MIN_FRAME_SSIM
  strict_temporal = (
      temporal_median is None or temporal_median >= STRICT_TEMPORAL_SSIM
  )
  if strict_psnr and strict_ssim and strict_min_ssim and strict_temporal:
    return PARITY_STRICT
  return PARITY_LOOSE


def audio_parity_level(audio_summary: Mapping[str, Any]) -> str:
  """Classifies audio comparison parity: identical, strict, or loose."""
  mae = audio_summary['log_mel_mae_db']
  snr = audio_summary['snr_db']
  pearson = audio_summary['pearson_r']
  identical = audio_summary.get('identical')
  if isinstance(identical, bool) and identical:
    return PARITY_IDENTICAL
  n_clips = audio_summary.get('n_clips')
  n_identical = audio_summary.get('n_identical_clips')
  if (
      isinstance(n_clips, int)
      and n_clips > 0
      and n_identical == n_clips
  ):
    return PARITY_IDENTICAL
  if (
      n_identical is None
      and snr.get('median') is None
      and mae.get('max') == 0.0
      and (pearson.get('min') is None or pearson.get('min') == 1.0)
  ):
    return PARITY_IDENTICAL
  mae_median = mae.get('median')
  pearson_median = pearson.get('median')
  if (
      mae_median is not None
      and mae_median <= STRICT_AUDIO_LOG_MEL_MAE_DB
      and pearson_median is not None
      and pearson_median >= STRICT_AUDIO_PEARSON_R
  ):
    return PARITY_STRICT
  return PARITY_LOOSE


def _is_count(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_duration(value: Any) -> bool:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
      and value >= 0
  )


def _element_count(shape: Sequence[int]) -> int:
  count = 1
  for dimension in shape:
    count *= dimension
  return count


def _descr_itemsize(descr: str) -> int:
  match = _DESCR_PATTERN.fullmatch(descr)
  if not match:
    raise ValueError(f'unsupported .npy descr {descr!r}')
  return int(match.group(2))


def npy_v1_header(descr: str, shape: tuple[int, ...]) -> bytes:
  """Returns magic, version and 64-byte padded header dictionary (v1.0)."""
  shape_text = f'({shape[0]},)' if len(shape) == 1 else str(tuple(shape))
  dictionary = (
      f"{{'descr': '{descr}', 'fortran_order': False,"
      f" 'shape': {shape_text}, }}"
  )
  preamble_bytes = len(_NPY_MAGIC) + 2 + struct.calcsize('<H')
  unpadded = preamble_bytes + len(dictionary) + 1
  padding = -unpadded % _NPY_HEADER_ALIGNMENT
  text = (dictionary + ' ' * padding + '\n').encode('latin1')
  return _NPY_MAGIC + bytes((1, 0)) + struct.pack('<H', len(text)) + text


def _write_float32_chunk(f: Any, chunk: array.array[float]) -> int:
  if sys.byteorder == 'big':
    chunk.byteswap()
  chunk.tofile(f)
  return len(chunk)
