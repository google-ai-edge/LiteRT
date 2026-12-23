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
"""Shared inputs of the FLUX text2image benchmark (standard library only).

Every backend of the benchmark generates the same images: image `i` of a
process uses seed `i`, prompt `i mod 8` of prompts.txt and slice `i` of the
initial latent file of its resolution. This module holds that protocol:

- the prompt file reader and the image schedule;
- the names, the `.npy` header reader and writer, and the checks of the
  initial latent files, shape `(K, 128, H/16, W/16)`, little-endian float32,
  C order;
- the manifest that lists the latent files with their sha256;
- the configuration id that names a run.

Nothing here imports NumPy or torch, so the benchmark drivers can validate
their inputs with a bare interpreter.
"""

import array
import ast
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import hashlib
import json
import os
import re
import struct
import sys
from typing import Any

NUM_PROMPTS = 8
LATENT_CHANNELS = 128
LATENT_DOWNSCALE = 16
# The latent files the benchmark distributes hold this many slices.
DEFAULT_LATENTS_K = 16
# sha256 of the prompts.txt that every backend of the benchmark uses.
PROMPTS_SHA256 = (
    '7f710af807ae6162511b18a1dd16da370cd3d5a92f21d42ad0f4188328e3181d'
)
MANIFEST_NAME = 'latents_manifest.json'
MANIFEST_SCHEMA = 't2i-latents/1'
# Pattern files: x[k, p, i, j] = k * 524288 + p * 4096 + i * 64 + j.
PATTERN_SLICE_STRIDE = 524288
PATTERN_CHANNEL_STRIDE = 4096
PATTERN_ROW_STRIDE = 64
PATTERN_MAX_K = 16
PATTERN_MAX_GRID = 64

_NPY_MAGIC = b'\x93NUMPY'
_NPY_DESCR_F4 = '<f4'
_NPY_HEADER_ALIGNMENT = 64
_FLOAT32_BYTES = 4
_HASH_CHUNK_BYTES = 1 << 20
_WRITE_CHUNK_VALUES = 1 << 16
_PROMPT_BAD_CHARACTER = re.compile(r'[^A-Za-z ,.\-]')
_CONFIG_ID_PART = re.compile(r'[a-z0-9_.\-]+')


def load_prompts(path: str) -> list[str]:
  """Reads the prompt file of the benchmark.

  Args:
    path: File with one prompt per line.

  Returns:
    The prompts in file order; the prompt index is the zero-based line number.

  Raises:
    ValueError: If the file is not exactly `NUM_PROMPTS` lines of characters
      from `[A-Za-z ,.-]` with LF line endings and a final newline, without
      empty lines and without leading or trailing spaces. The message names
      the line.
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
class ImageRequest:
  """One image of a benchmark process.

  Attributes:
    index: Position of the image in the process, from 0.
    kind: 'warmup' for images whose timings are discarded, else 'timed'.
    seed: Seed of the image; equal to `index`.
    prompt_index: Zero-based line of the prompt file, `index % num_prompts`.
    latent_slice: Slice of the initial latent file; equal to `index`.
  """

  index: int
  kind: str
  seed: int
  prompt_index: int
  latent_slice: int


def build_schedule(
    num_warmup: int, num_timed: int, num_prompts: int = NUM_PROMPTS
) -> list[ImageRequest]:
  """Returns the images one process generates, warm-up images first.

  Args:
    num_warmup: Number of leading images excluded from the statistics.
    num_timed: Number of images that are measured.
    num_prompts: Number of prompts the images cycle through.

  Raises:
    ValueError: If a count is out of range.
  """
  if num_warmup < 0:
    raise ValueError(f'num_warmup must be >= 0, got {num_warmup}')
  if num_timed < 1:
    raise ValueError(f'num_timed must be >= 1, got {num_timed}')
  if num_prompts < 1:
    raise ValueError(f'num_prompts must be >= 1, got {num_prompts}')
  return [
      ImageRequest(
          index=index,
          kind='warmup' if index < num_warmup else 'timed',
          seed=index,
          prompt_index=index % num_prompts,
          latent_slice=index,
      )
      for index in range(num_warmup + num_timed)
  ]


def latent_grid(height: int, width: int) -> tuple[int, int]:
  """Returns the token grid `(height / 16, width / 16)` of an image size.

  Args:
    height: Image height in pixels.
    width: Image width in pixels.

  Raises:
    ValueError: If a side is not a positive multiple of 16.
  """
  for name, value in (('height', height), ('width', width)):
    if value <= 0 or value % LATENT_DOWNSCALE:
      raise ValueError(
          f'{name} must be a positive multiple of {LATENT_DOWNSCALE}, got'
          f' {value}'
      )
  return height // LATENT_DOWNSCALE, width // LATENT_DOWNSCALE


def latents_filename(height: int, width: int, k: int) -> str:
  """Returns the name of the random initial latent file of a resolution."""
  return f'init_latents_h{height}_w{width}_k{k}.npy'


def pattern_filename(height: int, width: int, k: int) -> str:
  """Returns the name of the RNG-free pattern file of a resolution."""
  return f'pattern_h{height}_w{width}_k{k}.npy'


def pattern_value(k: int, channel: int, row: int, column: int) -> int:
  """Returns element `[k, channel, row, column]` of a pattern file."""
  return (
      k * PATTERN_SLICE_STRIDE
      + channel * PATTERN_CHANNEL_STRIDE
      + row * PATTERN_ROW_STRIDE
      + column
  )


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


def check_latents_file(
    path: str, height: int, width: int, min_k: int
) -> NpyHeader:
  """Checks that a file holds initial latents for a resolution.

  Args:
    path: The `.npy` file.
    height: Image height in pixels.
    width: Image width in pixels.
    min_k: Number of slices the caller needs.

  Returns:
    The header of the file.

  Raises:
    ValueError: Naming the first property that is wrong: the dtype (`descr`),
      `fortran_order`, the rank, the channel count, the grid size, the number
      of slices `K`, or the payload size.
  """
  grid = latent_grid(height, width)
  header = read_npy_header(path)
  if header.descr != _NPY_DESCR_F4:
    raise ValueError(
        f"{path}: descr is {header.descr!r}, expected '<f4' (little-endian"
        ' float32)'
    )
  if header.fortran_order:
    raise ValueError(f'{path}: fortran_order is True, expected C order')
  if len(header.shape) != 4:
    raise ValueError(
        f'{path}: rank is {len(header.shape)} (shape {header.shape}), expected'
        ' 4: (K, 128, H/16, W/16)'
    )
  if header.shape[1] != LATENT_CHANNELS:
    raise ValueError(
        f'{path}: channel count is {header.shape[1]}, expected'
        f' {LATENT_CHANNELS}'
    )
  if header.shape[2:] != grid:
    raise ValueError(
        f'{path}: grid size is {header.shape[2:]}, expected {grid} for'
        f' {height}x{width} images'
    )
  if header.shape[0] < min_k:
    raise ValueError(
        f'{path}: K is {header.shape[0]} slices, but {min_k} are needed'
    )
  expected_bytes = _element_count(header.shape) * _FLOAT32_BYTES
  payload_bytes = os.path.getsize(path) - header.data_offset
  if payload_bytes != expected_bytes:
    raise ValueError(
        f'{path}: payload size is {payload_bytes} bytes, expected'
        f' {expected_bytes} for shape {header.shape}'
    )
  return header


def write_npy_f4(
    path: str, shape: tuple[int, ...], values: Iterable[float]
) -> None:
  """Writes a `.npy` file, format 1.0, little-endian float32, C order.

  Args:
    path: The file to write; replaced atomically.
    shape: Array shape.
    values: The elements in C order.

  Raises:
    ValueError: If the number of values does not match the shape.
  """
  expected = _element_count(shape)
  temporary_path = f'{path}.tmp{os.getpid()}'
  written = 0
  try:
    with open(temporary_path, 'wb') as f:
      f.write(_npy_v1_header(shape))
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
  """Reads slice `k` along the first axis of a float32 `.npy` file.

  Args:
    path: The `.npy` file.
    header: Its header, from `read_npy_header`.
    k: Index along the first axis.

  Returns:
    The `prod(shape[1:])` elements of the slice in C order, as float32.

  Raises:
    ValueError: If the file is not little-endian float32 in C order, `k` is
      out of range, or the payload is truncated.
  """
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


def sha256_file(path: str) -> str:
  """Returns the sha256 of a file as lower-case hex."""
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    while chunk := f.read(_HASH_CHUNK_BYTES):
      digest.update(chunk)
  return digest.hexdigest()


def manifest_entry(
    directory: str, filename: str, kind: str, height: int, width: int
) -> dict[str, Any]:
  """Describes one latent file for the manifest.

  Args:
    directory: Directory of the file.
    filename: Name of the `.npy` file.
    kind: 'random' or 'pattern'.
    height: Image height in pixels.
    width: Image width in pixels.

  Returns:
    The manifest entry: file, kind, height, width, k, shape, bytes, sha256.
  """
  path = os.path.join(directory, filename)
  header = read_npy_header(path)
  return {
      'file': filename,
      'kind': kind,
      'height': height,
      'width': width,
      'k': header.shape[0],
      'shape': list(header.shape),
      'bytes': os.path.getsize(path),
      'sha256': sha256_file(path),
  }


def read_manifest(latents_dir: str) -> dict[str, Any]:
  """Reads `latents_manifest.json` of a directory.

  Args:
    latents_dir: Directory holding the latent files.

  Returns:
    The parsed manifest dictionary.

  Raises:
    ValueError: If the manifest is missing or is not a `t2i-latents/1` file.
  """
  path = os.path.join(latents_dir, MANIFEST_NAME)
  try:
    with open(path, encoding='utf-8') as f:
      manifest = json.load(f)
  except FileNotFoundError as e:
    raise ValueError(f'{path}: no latent manifest') from e
  except json.JSONDecodeError as e:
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


def write_manifest(
    out_dir: str, entries: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]
) -> None:
  """Writes `latents_manifest.json`, replacing the previous one atomically.

  Args:
    out_dir: Directory holding the latent files.
    entries: One `manifest_entry` per file; written sorted by file name.
    meta: Top-level fields besides `schema` and `files`, for example
      `generator`, `torch_version` and `numpy_version`.
  """
  manifest: dict[str, Any] = {'schema': MANIFEST_SCHEMA}
  manifest.update(meta)
  manifest['files'] = sorted(
      (dict(entry) for entry in entries), key=lambda entry: entry['file']
  )
  path = os.path.join(out_dir, MANIFEST_NAME)
  temporary_path = f'{path}.tmp{os.getpid()}'
  with open(temporary_path, 'w', encoding='utf-8') as f:
    json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
    f.write('\n')
  os.replace(temporary_path, path)


def verify_manifest(latents_dir: str, filename: str) -> dict[str, Any]:
  """Checks one latent file against the manifest of its directory.

  Args:
    latents_dir: Directory holding the file and `latents_manifest.json`.
    filename: Name of the `.npy` file.

  Returns:
    The manifest entry of the file.

  Raises:
    ValueError: If the manifest does not list the file, or the header, the
      size or the sha256 of the file differs from its entry.
  """
  manifest = read_manifest(latents_dir)
  entries = [e for e in manifest['files'] if e.get('file') == filename]
  if len(entries) != 1:
    raise ValueError(
        f'{os.path.join(latents_dir, MANIFEST_NAME)}: {len(entries)} entries'
        f' for {filename}, expected 1'
    )
  entry = entries[0]
  missing = [
      key
      for key in ('height', 'width', 'k', 'shape', 'bytes', 'sha256')
      if key not in entry
  ]
  if missing:
    raise ValueError(
        f'{os.path.join(latents_dir, MANIFEST_NAME)}: the entry of {filename}'
        f' lacks {missing}'
    )
  wrong = [
      key
      for key in ('height', 'width', 'k', 'bytes')
      if not _is_count(entry[key])
  ]
  if not isinstance(entry['shape'], list):
    wrong.append('shape')
  if not isinstance(entry['sha256'], str):
    wrong.append('sha256')
  if wrong:
    raise ValueError(
        f'{os.path.join(latents_dir, MANIFEST_NAME)}: the entry of {filename}'
        f' has values of the wrong type for {wrong}'
    )
  path = os.path.join(latents_dir, filename)
  if not os.path.isfile(path):
    raise ValueError(f'{path}: listed in the manifest but missing')
  header = check_latents_file(path, entry['height'], entry['width'], entry['k'])
  if list(header.shape) != entry['shape']:
    raise ValueError(
        f'{path}: shape {list(header.shape)} differs from the manifest'
        f' ({entry["shape"]})'
    )
  size = os.path.getsize(path)
  if size != entry['bytes']:
    raise ValueError(
        f'{path}: {size} bytes, the manifest says {entry["bytes"]}'
    )
  digest = sha256_file(path)
  if digest != entry['sha256']:
    raise ValueError(
        f'{path}: sha256 {digest} differs from the manifest ({entry["sha256"]})'
    )
  return entry


def config_id(
    backend: str,
    mode: str,
    variant: str | None,
    model: str,
    height: int,
    width: int,
    max_sequence_length: int,
    env_name: str,
    cache_state: str,
) -> str:
  """Returns the id that names a configuration in one cache state.

  The form is `{backend}-{mode}[-{variant}]-{model}-{H}x{W}-t{L}-{env}-{cache}`.

  Args:
    backend: 'torch' or 'litert'.
    mode: Mode of the backend, for example 'eager'.
    variant: Optional label that separates runs of one mode; None or '' omits
      it.
    model: Model name, for example 'flux2-klein-4b'.
    height: Image height in pixels.
    width: Image width in pixels.
    max_sequence_length: Text length in tokens.
    env_name: Name of the software environment.
    cache_state: 'cold', 'warm' or 'none'.

  Raises:
    ValueError: If a text part is empty or has a character outside
      `[a-z0-9_.-]`.
  """
  parts = [('backend', backend), ('mode', mode)]
  if variant:
    parts.append(('variant', variant))
  parts.append(('model', model))
  texts = []
  for name, value in parts + [
      ('env_name', env_name),
      ('cache_state', cache_state),
  ]:
    if not isinstance(value, str) or not _CONFIG_ID_PART.fullmatch(value):
      raise ValueError(
          f'{name} {value!r} must be non-empty and use only [a-z0-9_.-]'
      )
    texts.append(value)
  size = f'{int(height)}x{int(width)}-t{int(max_sequence_length)}'
  return '-'.join(texts[:-2] + [size] + texts[-2:])


def _is_count(value: Any) -> bool:
  """Whether a value is a non-negative integer (and not a bool)."""
  return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _element_count(shape: Sequence[int]) -> int:
  count = 1
  for dimension in shape:
    count *= dimension
  return count


def _npy_v1_header(shape: tuple[int, ...]) -> bytes:
  """Returns magic, version and padded header dictionary of a v1.0 file."""
  shape_text = f'({shape[0]},)' if len(shape) == 1 else str(tuple(shape))
  dictionary = (
      f"{{'descr': '{_NPY_DESCR_F4}', 'fortran_order': False,"
      f" 'shape': {shape_text}, }}"
  )
  preamble_bytes = len(_NPY_MAGIC) + 2 + struct.calcsize('<H')
  unpadded = preamble_bytes + len(dictionary) + 1
  padding = -unpadded % _NPY_HEADER_ALIGNMENT
  text = (dictionary + ' ' * padding + '\n').encode('latin1')
  return _NPY_MAGIC + bytes((1, 0)) + struct.pack('<H', len(text)) + text


def _write_float32_chunk(f, chunk: array.array[float]) -> int:
  if sys.byteorder == 'big':
    chunk.byteswap()
  chunk.tofile(f)
  return len(chunk)
