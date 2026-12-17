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

"""Writer, and a validating reader, for the LCAI container format.

An LCAI (LiteRT CoreAI) container packs the regular files of a compiled CoreAI
`.aimodel` bundle into one contiguous byte range so that the bundle can travel
as the bytecode of a LiteRT dispatch op. The normative format description is
`vendors/apple_coreai/schema/README.md`; the schema is `lcai_manifest.fbs` and
the production reader is `vendors/apple_coreai/utils/lcai_extraction_util.cc`.

Layout, with all offsets relative to the first byte of the container::

    [0, 4)                little-endian uint32 N: manifest bytes after it
    [4, 4 + N)            LcaiManifest FlatBuffer (identifier "LCAI" at [8, 12))
    [4 + N, data_offset)  zero padding up to a multiple of ALIGNMENT
    [data_offset, end)    file contents, each at an ALIGNMENT-aligned offset

Besides the files, the manifest carries the *port contract* of the bundle's
functions (`LcaiFunction`/`LcaiPort`: entry point names and the name, static
shape and element type of every argument and result, in dispatch op port
order), which the dispatch runtime uses to bind the dispatch op's tensors.

The writer (`write_lcai_container`) is deterministic: entries are sorted by the
UTF-8 bytes of their relative path, laid out in that order, and padded with
zeros, so identical bundles produce identical containers. The reader
(`parse_lcai_container`, `extract_lcai_container`) enforces the same rules as
the C++ reader so that tests can prove a container is well-formed without a
native dependency; the C++ reader remains the authority at runtime.

This module is the single LCAI writer: the `aimodel_to_lcai` tool and the
LiteRT CoreAI AOT compiler both use it, together with
`aimodel_manifest.manifest_from_asset` for the port contract.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import io
import mmap
import os
import pathlib
import re
import secrets
import struct
from typing import BinaryIO, TypeVar

import flatbuffers

from litert.vendors.apple_coreai.schema import lcai_manifest_schema_py_generated as lcai_fb

ALIGNMENT = 8
"""Required alignment of `data_offset` and of every file offset."""

CONTAINER_VERSION = 1
"""The container format version this module writes and reads."""

FILE_IDENTIFIER = b"LCAI"
"""FlatBuffer file identifier of the manifest."""

MAX_FILE_ENTRIES = 1 << 16
"""Upper bound on the number of files a container may list."""

MAX_PATH_COMPONENT_LENGTH = 255
"""Upper bound, in bytes, on one path component (`NAME_MAX`)."""

MAX_MANIFEST_SIZE = (1 << 31) - 1
"""`FLATBUFFERS_MAX_BUFFER_SIZE`; size prefix plus manifest stay below it."""

MAX_FUNCTION_ENTRIES = 1 << 12
"""Upper bound on the number of functions a container may declare."""

MAX_PORT_ENTRIES = 1 << 12
"""Upper bound on the inputs, and separately the outputs, of one function."""

MAX_TOTAL_PORTS = 1 << 16
"""Upper bound on the number of ports of all functions together."""

MAX_PORT_RANK = 8
"""Upper bound on the number of dimensions of a port's shape."""

MAX_NAME_LENGTH = 255
"""Upper bound, in bytes, on a function or port name."""

ELEMENT_TYPES: frozenset[int] = frozenset(
    value
    for name, value in vars(lcai_fb.LcaiElementType).items()
    if isinstance(value, int) and not name.startswith("_")
)
"""The `LcaiElementType` values; equal to the TFLite `TensorType` values."""

_SIZE_PREFIX_LENGTH = 4
_FILE_IDENTIFIER_OFFSET = 2 * _SIZE_PREFIX_LENGTH
_MIN_CONTAINER_SIZE = _FILE_IDENTIFIER_OFFSET + len(FILE_IDENTIFIER)
_SIZE_PREFIX = struct.Struct("<I")
_COPY_CHUNK_BYTES = 1 << 20
_DIRECTORY_MODE = 0o700
_FILE_MODE = 0o600
# Mode of written output files before the umask is applied, as for `open`.
_OUTPUT_FILE_MODE = 0o666
# The root model file of a compiled bundle (`coreai-build`'s
# `<name>.<soc>.aimodelc`), which has no root `main.mlirb`.
_COMPILED_MODEL_FILE = re.compile(r"main-([^/]+)\.mlirb")


class LcaiFormatError(ValueError):
  """A bundle cannot be represented as, or bytes are not, an LCAI container."""


@dataclasses.dataclass(frozen=True)
class FileEntry:
  """One packed file: its bundle-relative path and its range in the data region.

  Attributes:
    path: Relative POSIX path of the file inside the `.aimodel` bundle.
    offset: Offset of the first content byte relative to the data region (not to
      the container start). Always a multiple of `ALIGNMENT`.
    size: Number of content bytes; zero for empty files.
  """

  path: str
  offset: int
  size: int


@dataclasses.dataclass(frozen=True)
class ContainerLayout:
  """The byte layout of a container, computed before any file is copied.

  Attributes:
    manifest: The size-prefixed manifest (`4 + N` bytes).
    data_offset: Offset of the data region relative to the container start.
    files: The packed files in container order (sorted by path bytes).
    size: Total container length in bytes.
  """

  manifest: bytes
  data_offset: int
  files: tuple[FileEntry, ...]
  size: int


@dataclasses.dataclass(frozen=True)
class BundleFile:
  """A regular file found below a bundle directory."""

  path: str
  source: pathlib.Path
  size: int


@dataclasses.dataclass(frozen=True)
class LcaiPort:
  """One argument or result of a compiled function.

  Attributes:
    name: The port name the compiled function declares; see `validate_name`.
    shape: Static shape of the port; empty for scalars. Any sequence is
      accepted; the stored value is a tuple of ints.
    element_type: Element type as an `LcaiElementType` (equivalently TFLite
      `TensorType`) value.
  """

  name: str
  shape: Sequence[int]
  element_type: int

  def __post_init__(self):
    validate_name(self.name, "port name")
    shape = tuple(int(dim) for dim in self.shape)
    _check_rank(self.name, len(shape))
    if any(dim < 0 for dim in shape):
      raise LcaiFormatError(
          f"Port {self.name!r} has a negative dimension in {shape}; shapes"
          " must be static."
      )
    object.__setattr__(self, "shape", shape)
    object.__setattr__(self, "element_type", int(self.element_type))
    if self.element_type not in ELEMENT_TYPES:
      raise LcaiFormatError(
          f"Port {self.name!r} has unknown element type {self.element_type}."
      )


@dataclasses.dataclass(frozen=True)
class LcaiFunction:
  """One function of the bundle with its port contract.

  The i-th input (output) port binds the i-th input (output) tensor of the
  dispatch op that names the function.

  Attributes:
    name: Entry point name, identical to the dispatch op's `name`; see
      `validate_name`.
    inputs: Argument ports in dispatch op input order; names unique.
    outputs: Result ports in dispatch op output order; names unique.
  """

  name: str
  inputs: Sequence[LcaiPort]
  outputs: Sequence[LcaiPort]

  def __post_init__(self):
    validate_name(self.name, "function name")
    for direction, raw_ports in (
        ("inputs", self.inputs),
        ("outputs", self.outputs),
    ):
      ports = tuple(raw_ports)
      if len(ports) > MAX_PORT_ENTRIES:
        raise LcaiFormatError(
            f"Function {self.name!r} declares {len(ports)} {direction}; at"
            f" most {MAX_PORT_ENTRIES} are allowed."
        )
      names = [port.name for port in ports]
      if len(set(names)) != len(names):
        raise LcaiFormatError(
            f"Function {self.name!r} has duplicate {direction[:-1]} names:"
            f" {names}."
        )
      object.__setattr__(self, direction, ports)


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
  """Rounds `value` up to the next multiple of `alignment`."""
  return (value + alignment - 1) // alignment * alignment


def validate_path(path: str) -> None:
  """Checks that `path` follows the path grammar of the format.

  Args:
    path: A bundle-relative path.

  Raises:
    LcaiFormatError: If the path is empty, absolute, contains an empty, `.` or
      `..` component, a backslash, a NUL byte, a component longer than
      `MAX_PATH_COMPONENT_LENGTH` bytes, or is not encodable as UTF-8.
  """
  if not path:
    raise LcaiFormatError("File path is empty.")
  if "\0" in path:
    raise LcaiFormatError(f"File path {path!r} contains a NUL byte.")
  if "\\" in path:
    raise LcaiFormatError(f"File path {path!r} contains a backslash.")
  try:
    path.encode("utf-8")
  except UnicodeEncodeError as error:
    raise LcaiFormatError(f"File path {path!r} is not UTF-8.") from error
  for component in path.split("/"):
    if not component:
      raise LcaiFormatError(
          f"File path {path!r} has an empty component (leading, trailing or"
          " doubled '/')."
      )
    if component in (".", ".."):
      raise LcaiFormatError(
          f"File path {path!r} contains a '.' or '..' component."
      )
    if len(component.encode("utf-8")) > MAX_PATH_COMPONENT_LENGTH:
      raise LcaiFormatError(
          f"File path {path!r} has a component longer than"
          f" {MAX_PATH_COMPONENT_LENGTH} bytes."
      )


def validate_name(name: str, what: str = "name") -> None:
  """Checks that a function or port name follows the grammar of the format.

  Args:
    name: The name.
    what: What the name designates, for the error message.

  Raises:
    LcaiFormatError: If the name is empty, holds a NUL character, is not
      encodable as UTF-8, or exceeds `MAX_NAME_LENGTH` bytes.
  """
  if not name:
    raise LcaiFormatError(f"The {what} is empty.")
  if "\0" in name:
    raise LcaiFormatError(f"The {what} {name!r} contains a NUL character.")
  try:
    encoded = name.encode("utf-8")
  except UnicodeEncodeError as error:
    raise LcaiFormatError(f"The {what} {name!r} is not UTF-8.") from error
  if len(encoded) > MAX_NAME_LENGTH:
    raise LcaiFormatError(
        f"The {what} {name!r} is {len(encoded)} bytes long; names are limited"
        f" to {MAX_NAME_LENGTH} bytes."
    )


def validate_functions(
    functions: Sequence[LcaiFunction],
) -> tuple[LcaiFunction, ...]:
  """Checks a port contract as a whole and returns it as a tuple.

  Args:
    functions: The functions, in the order they are to be listed.

  Returns:
    `functions` as a tuple.

  Raises:
    LcaiFormatError: If there are more than `MAX_FUNCTION_ENTRIES` functions
      or `MAX_TOTAL_PORTS` ports, or two functions share a name.
  """
  functions = tuple(functions)
  _check_counts(
      len(functions),
      sum(
          len(function.inputs) + len(function.outputs) for function in functions
      ),
  )
  names = [function.name for function in functions]
  if len(set(names)) != len(names):
    raise LcaiFormatError(f"Function names must be unique: {names}.")
  return functions


def collect_bundle_files(aimodel_dir: pathlib.Path) -> list[BundleFile]:
  """Lists the regular files below `aimodel_dir`, sorted by path bytes.

  Args:
    aimodel_dir: The `.aimodel` bundle directory.

  Returns:
    One entry per regular file, with paths relative to `aimodel_dir`.

  Raises:
    LcaiFormatError: If `aimodel_dir` is not a directory, or the bundle holds
      a symbolic link, a special file, an empty directory, or a file whose
      path violates the format's path grammar.
  """
  aimodel_dir = pathlib.Path(aimodel_dir)
  if not aimodel_dir.is_dir():
    raise LcaiFormatError(f"{aimodel_dir} is not a directory.")
  files: list[BundleFile] = []
  pending = [aimodel_dir]
  while pending:
    directory = pending.pop()
    with os.scandir(directory) as entries:
      children = sorted(entries, key=lambda entry: entry.name)
    if not children and directory != aimodel_dir:
      raise LcaiFormatError(
          f"Empty directory {directory} cannot be represented in an LCAI"
          " container."
      )
    for child in children:
      source = pathlib.Path(child.path)
      if child.is_symlink():
        raise LcaiFormatError(f"{source} is a symbolic link.")
      if child.is_dir(follow_symlinks=False):
        pending.append(source)
        continue
      if not child.is_file(follow_symlinks=False):
        raise LcaiFormatError(f"{source} is not a regular file.")
      relative = source.relative_to(aimodel_dir).as_posix()
      validate_path(relative)
      size = child.stat(follow_symlinks=False).st_size
      files.append(BundleFile(relative, source, size))
  files.sort(key=lambda bundle_file: bundle_file.path.encode("utf-8"))
  return files


def layout_files(
    files: Sequence[tuple[str, int]],
    functions: Sequence[LcaiFunction] = (),
) -> ContainerLayout:
  """Computes the container layout for files of known sizes.

  Args:
    files: `(relative_path, size)` pairs, in any order.
    functions: The port contract to record in the manifest.

  Returns:
    The layout: entries sorted by path bytes, each at an aligned offset, and
    the finished manifest.

  Raises:
    LcaiFormatError: On invalid or duplicate paths, a path that is also used
      as a directory, too many entries, an invalid port contract, or a
      manifest exceeding the FlatBuffers size limit.
  """
  functions = validate_functions(functions)
  if len(files) > MAX_FILE_ENTRIES:
    raise LcaiFormatError(
        f"Bundle holds {len(files)} files; at most {MAX_FILE_ENTRIES} are"
        " allowed."
    )
  ordered = sorted(files, key=lambda item: item[0].encode("utf-8"))
  entries: list[FileEntry] = []
  offset = 0
  for path, size in ordered:
    validate_path(path)
    if size < 0:
      raise LcaiFormatError(f"File {path!r} has a negative size {size}.")
    entries.append(FileEntry(path, offset, size))
    offset = align_up(offset + size)
  _check_paths_distinct(entries)
  _compiled_soc_from_paths([entry.path for entry in entries])
  # `ForceDefaults` keeps every scalar slot present, so the manifest has the
  # same size whichever `data_offset` it carries; measure, then finalize.
  provisional = build_manifest(entries, 0, functions)
  data_offset = align_up(len(provisional))
  manifest = build_manifest(entries, data_offset, functions)
  if len(manifest) != len(provisional):
    raise LcaiFormatError(
        "Internal error: manifest size changed while resolving data_offset."
    )
  if len(manifest) >= MAX_MANIFEST_SIZE:
    raise LcaiFormatError(
        f"Manifest of {len(manifest)} bytes exceeds the FlatBuffers size"
        f" limit of {MAX_MANIFEST_SIZE} bytes."
    )
  data_size = entries[-1].offset + entries[-1].size if entries else 0
  return ContainerLayout(
      manifest=manifest,
      data_offset=data_offset,
      files=tuple(entries),
      size=data_offset + data_size,
  )


def build_manifest(
    files: Sequence[FileEntry],
    data_offset: int,
    functions: Sequence[LcaiFunction] | None = None,
) -> bytes:
  """Serializes a size-prefixed `LcaiManifest` with identifier `LCAI`.

  This is the low-level encoder behind `layout_files`; it performs no
  validation so that tests can craft malformed manifests.

  Args:
    files: The entries, in the order they are to be listed.
    data_offset: Value of the `data_offset` field.
    functions: The port contract; `None` omits the `functions` field as writers
      that predate it did.

  Returns:
    The `4 + N` manifest bytes, including the size prefix.
  """
  builder = flatbuffers.Builder(1024)
  builder.ForceDefaults(True)
  functions_vector = (
      None if functions is None else _build_functions(builder, functions)
  )
  entry_offsets = []
  for entry in files:
    path = builder.CreateString(entry.path)
    lcai_fb.LcaiFileEntryStart(builder)
    lcai_fb.LcaiFileEntryAddPath(builder, path)
    lcai_fb.LcaiFileEntryAddOffset(builder, entry.offset)
    lcai_fb.LcaiFileEntryAddSize(builder, entry.size)
    entry_offsets.append(lcai_fb.LcaiFileEntryEnd(builder))
  lcai_fb.LcaiManifestStartFilesVector(builder, len(entry_offsets))
  for entry_offset in reversed(entry_offsets):
    builder.PrependUOffsetTRelative(entry_offset)
  files_vector = builder.EndVector()
  lcai_fb.LcaiManifestStart(builder)
  lcai_fb.LcaiManifestAddVersion(builder, CONTAINER_VERSION)
  lcai_fb.LcaiManifestAddDataOffset(builder, data_offset)
  lcai_fb.LcaiManifestAddFiles(builder, files_vector)
  if functions_vector is not None:
    lcai_fb.LcaiManifestAddFunctions(builder, functions_vector)
  root = lcai_fb.LcaiManifestEnd(builder)
  builder.FinishSizePrefixed(root, file_identifier=FILE_IDENTIFIER)
  return bytes(builder.Output())


def _build_functions(
    builder: flatbuffers.Builder, functions: Sequence[LcaiFunction]
) -> int:
  """Serializes the `functions` vector; returns its offset."""
  function_offsets = []
  for function in functions:
    name = builder.CreateString(function.name)
    inputs = _build_ports(builder, function.inputs)
    outputs = _build_ports(builder, function.outputs)
    lcai_fb.LcaiFunctionStart(builder)
    lcai_fb.LcaiFunctionAddName(builder, name)
    lcai_fb.LcaiFunctionAddInputs(builder, inputs)
    lcai_fb.LcaiFunctionAddOutputs(builder, outputs)
    function_offsets.append(lcai_fb.LcaiFunctionEnd(builder))
  lcai_fb.LcaiManifestStartFunctionsVector(builder, len(function_offsets))
  for offset in reversed(function_offsets):
    builder.PrependUOffsetTRelative(offset)
  return builder.EndVector()


def _build_ports(
    builder: flatbuffers.Builder, ports: Sequence[LcaiPort]
) -> int:
  """Serializes one direction's port vector; returns its offset."""
  port_offsets = []
  for port in ports:
    name = builder.CreateString(port.name)
    lcai_fb.LcaiPortStartShapeVector(builder, len(port.shape))
    for dim in reversed(port.shape):
      builder.PrependInt64(dim)
    shape = builder.EndVector()
    lcai_fb.LcaiPortStart(builder)
    lcai_fb.LcaiPortAddName(builder, name)
    lcai_fb.LcaiPortAddShape(builder, shape)
    lcai_fb.LcaiPortAddElementType(builder, port.element_type)
    port_offsets.append(lcai_fb.LcaiPortEnd(builder))
  # Inputs and outputs are both vectors of table offsets (4-byte elements).
  builder.StartVector(4, len(port_offsets), 4)
  for offset in reversed(port_offsets):
    builder.PrependUOffsetTRelative(offset)
  return builder.EndVector()


def write_lcai_container_to(
    aimodel_dir: pathlib.Path,
    stream: BinaryIO,
    functions: Sequence[LcaiFunction] = (),
) -> int:
  """Writes the container for the bundle at `aimodel_dir` to `stream`.

  File contents are copied in chunks, so the bundle never needs to fit in
  memory. The stream receives exactly `ContainerLayout.size` bytes starting
  at its current position.

  Args:
    aimodel_dir: The `.aimodel` bundle directory.
    stream: A binary stream open for writing.
    functions: The port contract of the bundle's functions.

  Returns:
    The number of bytes written.

  Raises:
    LcaiFormatError: If the bundle cannot be represented (see
      `collect_bundle_files`), mixes compiled models (see
      `parse_lcai_container`), the port contract is invalid, or a file changed
      size while being copied.
    OSError: On read or write failures.
  """
  files = collect_bundle_files(aimodel_dir)
  layout = layout_files([(file.path, file.size) for file in files], functions)
  stream.write(layout.manifest)
  written = len(layout.manifest)
  written += _write_zeros(stream, layout.data_offset - written)
  for bundle_file, entry in zip(files, layout.files, strict=True):
    written += _write_zeros(stream, layout.data_offset + entry.offset - written)
    written += _copy_file(bundle_file, stream)
  if written != layout.size:
    raise LcaiFormatError(
        f"Internal error: wrote {written} bytes for a {layout.size}-byte"
        " container."
    )
  return written


def write_lcai_container(
    aimodel_dir: pathlib.Path, functions: Sequence[LcaiFunction] = ()
) -> bytes:
  """Returns the LCAI container packing the bundle at `aimodel_dir`.

  The result is validated with `parse_lcai_container` before it is returned,
  so a container produced here is never rejected by a conforming reader.

  Args:
    aimodel_dir: The `.aimodel` bundle directory.
    functions: The port contract of the bundle's functions.

  Raises:
    LcaiFormatError: If the bundle cannot be represented (see
      `collect_bundle_files`) or the port contract is invalid.
    OSError: On read failures.
  """
  stream = io.BytesIO()
  write_lcai_container_to(aimodel_dir, stream, functions)
  container = stream.getvalue()
  parse_lcai_container(container)
  return container


def write_lcai_file(
    aimodel_dir: pathlib.Path,
    output: pathlib.Path,
    functions: Sequence[LcaiFunction] = (),
) -> ParsedContainer:
  """Writes the LCAI container packing the bundle at `aimodel_dir` to a file.

  The container is streamed to a uniquely named temporary file next to
  `output` (so the bundle never needs to fit in memory), validated with
  `parse_lcai_container`, and atomically renamed to `output`, whose mode is
  then 0666 minus the umask, as for `open`. On any failure `output` is left
  untouched and the temporary file is removed.

  Args:
    aimodel_dir: The `.aimodel` bundle directory.
    output: Destination file; replaced if it exists. Its directory must exist.
    functions: The port contract of the bundle's functions.

  Returns:
    The written container, as parsed back from the file.

  Raises:
    LcaiFormatError: If the bundle cannot be represented (see
      `collect_bundle_files`) or the port contract is invalid.
    OSError: On read or write failures.
  """
  with _atomic_output(pathlib.Path(output)) as stream:
    size = write_lcai_container_to(aimodel_dir, stream, functions)
    stream.flush()
    # A container always holds at least its manifest, so `size` > 0.
    with mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_READ) as mapped:
      parsed = parse_lcai_container(mapped)
    if parsed.functions != validate_functions(functions):
      raise LcaiFormatError(
          "Internal error: the written container does not carry the port"
          " contract it was written with."
      )
  return parsed


@contextlib.contextmanager
def _atomic_output(output: pathlib.Path) -> Iterator[BinaryIO]:
  """Yields a new file that replaces `output` when the `with` block succeeds.

  The file is created next to `output` (whose directory must exist) with mode
  `_OUTPUT_FILE_MODE`, so the kernel applies the umask without changing
  process-wide state. On any failure `output` is left untouched and the file
  is removed.
  """
  while True:
    temporary = output.parent / f".{output.name}.{secrets.token_hex(8)}.tmp"
    try:
      descriptor = os.open(
          temporary, os.O_RDWR | os.O_CREAT | os.O_EXCL, _OUTPUT_FILE_MODE
      )
      break
    except FileExistsError:
      continue
  try:
    with os.fdopen(descriptor, "w+b") as stream:
      yield stream
    os.replace(temporary, output)
  except BaseException:
    temporary.unlink(missing_ok=True)
    raise


def atomic_write_bytes(output: str | os.PathLike[str], data: bytes) -> None:
  """Writes `data` to `output` atomically, as `write_lcai_file` does.

  Args:
    output: File to replace (mode 0666 minus the umask; untouched on failure).
      Its directory must exist.
    data: The new contents.
  """
  with _atomic_output(pathlib.Path(output)) as stream:
    stream.write(data)


@dataclasses.dataclass(frozen=True)
class ParsedContainer:
  """A validated container: its data region, files and port contract.

  Attributes:
    data_offset: Offset of the data region relative to the container start.
    files: The packed files, in manifest order, with offsets relative to the
      data region.
    functions: The port contract, in manifest order; empty if the container
      declares none.
  """

  data_offset: int
  files: tuple[FileEntry, ...]
  functions: tuple[LcaiFunction, ...] = ()

  def content_range(self, entry: FileEntry) -> tuple[int, int]:
    """Returns `(start, end)` of a file's contents within the container."""
    start = self.data_offset + entry.offset
    return start, start + entry.size

  @property
  def compiled_soc(self) -> str | None:
    """The `<soc>` of a compiled bundle (root `main-<soc>.mlirb`), or `None`."""
    return _compiled_soc_from_paths([entry.path for entry in self.files])


def parse_lcai_container(
    container: bytes | bytearray | memoryview[int] | mmap.mmap,
) -> ParsedContainer:
  """Validates `container` and returns the files it packs.

  Applies the rules of the C++ reader (`ParseLcaiContainer`): identifier, size
  prefix, version, alignment and bounds of `data_offset` and of every file
  range, the entry limit, the path grammar, distinct paths that never name a
  directory of another path, disjoint file ranges, at most one root
  `main-<soc>.mlirb` and none next to a root `main.mlirb`, and a well-formed
  port contract (name grammar, unique function names, unique port names per
  direction, static shapes, known element types, limits). No file content is
  copied. Unlike the C++ reader, this function cannot check the alignment of
  the container's base address, and it has no FlatBuffers verifier: a corrupt
  manifest surfaces as `LcaiFormatError` all the same.

  Args:
    container: The container bytes.

  Returns:
    The parsed container.

  Raises:
    LcaiFormatError: If `container` is not a well-formed version-1 container.
  """
  with memoryview(container) as view:
    try:
      return _parse(view)
    except (
        AttributeError,
        IndexError,
        struct.error,
        UnicodeDecodeError,
        TypeError,
    ) as error:
      raise LcaiFormatError(f"Malformed LCAI manifest: {error}") from error


def extract_lcai_container(
    container: bytes | bytearray | memoryview[int] | mmap.mmap,
    destination: pathlib.Path,
) -> None:
  """Restores the bundle packed in `container` below `destination`.

  `destination` is created with owner-only permissions and must not exist
  yet; files are created with mode 0600 and `O_EXCL | O_NOFOLLOW` so that a
  pre-existing entry or a planted symbolic link fails the extraction instead
  of being followed. Nothing is left behind if the extraction fails.

  Args:
    container: The container bytes.
    destination: The `.aimodel` directory to create.

  Raises:
    LcaiFormatError: If `container` is malformed (checked before anything is
      created on disk).
    FileExistsError: If `destination` already exists.
    OSError: On other filesystem failures.
  """
  parsed = parse_lcai_container(container)
  destination = pathlib.Path(destination)
  destination.mkdir(mode=_DIRECTORY_MODE)
  view = memoryview(container)
  try:
    for entry in parsed.files:
      components = entry.path.split("/")
      directory = destination
      for component in components[:-1]:
        directory = directory / component
        directory.mkdir(mode=_DIRECTORY_MODE, exist_ok=True)
      start, end = parsed.content_range(entry)
      descriptor = os.open(
          directory / components[-1],
          os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
          _FILE_MODE,
      )
      with os.fdopen(descriptor, "wb") as output:
        output.write(view[start:end])
  except BaseException:
    _remove_tree(destination)
    raise
  finally:
    view.release()


def _parse(view: memoryview[int]) -> ParsedContainer:
  """Implements `parse_lcai_container` on a memoryview."""
  size = view.nbytes
  if size < _MIN_CONTAINER_SIZE:
    raise LcaiFormatError(
        f"Payload of {size} bytes is shorter than the"
        f" {_MIN_CONTAINER_SIZE}-byte container header."
    )
  identifier = bytes(
      view[_FILE_IDENTIFIER_OFFSET : _FILE_IDENTIFIER_OFFSET + 4]
  )
  if identifier != FILE_IDENTIFIER:
    raise LcaiFormatError(
        f"Expected file identifier {FILE_IDENTIFIER!r} at byte"
        f" {_FILE_IDENTIFIER_OFFSET}, found {identifier!r}."
    )
  (prefix,) = _SIZE_PREFIX.unpack_from(view, 0)
  manifest_size = prefix + _SIZE_PREFIX_LENGTH
  if manifest_size > size:
    raise LcaiFormatError(
        f"Manifest of {manifest_size} bytes exceeds the {size}-byte payload."
    )
  if manifest_size >= MAX_MANIFEST_SIZE:
    raise LcaiFormatError(
        f"Manifest of {manifest_size} bytes exceeds the FlatBuffers size limit."
    )
  manifest = lcai_fb.LcaiManifest.GetRootAs(
      bytes(view[:manifest_size]), _SIZE_PREFIX_LENGTH
  )
  version = manifest.Version()
  if version != CONTAINER_VERSION:
    raise LcaiFormatError(
        f"Unsupported LCAI container version {version}; this reader supports"
        f" version {CONTAINER_VERSION}."
    )
  data_offset = manifest.DataOffset()
  if data_offset % ALIGNMENT:
    raise LcaiFormatError(
        f"data_offset {data_offset} is not a multiple of {ALIGNMENT}."
    )
  if data_offset < manifest_size:
    raise LcaiFormatError(
        f"data_offset {data_offset} lies inside the {manifest_size}-byte"
        " manifest."
    )
  if data_offset > size:
    raise LcaiFormatError(
        f"data_offset {data_offset} exceeds the {size}-byte payload."
    )
  data_size = size - data_offset
  if manifest.FilesIsNone():
    raise LcaiFormatError("Manifest has no files vector.")
  count = manifest.FilesLength()
  if count > MAX_FILE_ENTRIES:
    raise LcaiFormatError(
        f"Manifest lists {count} files; at most {MAX_FILE_ENTRIES} are allowed."
    )
  entries: list[FileEntry] = []
  for index in range(count):
    item = _required_table(manifest.Files(index), f"file entry {index}")
    raw_path = item.Path()
    if raw_path is None:
      raise LcaiFormatError(f"File entry {index} has no path.")
    path = raw_path.decode("utf-8")
    validate_path(path)
    offset, file_size = item.Offset(), item.Size()
    if offset % ALIGNMENT:
      raise LcaiFormatError(
          f"File {path!r} offset {offset} is not a multiple of {ALIGNMENT}."
      )
    if offset > data_size or file_size > data_size - offset:
      raise LcaiFormatError(
          f"File {path!r} range [{offset}, +{file_size}) exceeds the"
          f" {data_size}-byte data region."
      )
    entries.append(FileEntry(path, offset, file_size))
  _check_paths_distinct(entries)
  _check_ranges_disjoint(entries)
  _compiled_soc_from_paths([entry.path for entry in entries])
  return ParsedContainer(
      data_offset=data_offset,
      files=tuple(entries),
      functions=_parse_functions(manifest),
  )


def _parse_functions(
    manifest: lcai_fb.LcaiManifest,
) -> tuple[LcaiFunction, ...]:
  """Reads and validates the `functions` field (absent means none)."""
  if manifest.FunctionsIsNone():
    return ()
  count = manifest.FunctionsLength()
  # Check the counts before reading any port: functions may share one port
  # vector to declare far more ports than the manifest stores.
  _check_counts(count, 0)
  tables = [
      _required_table(manifest.Functions(index), f"function {index}")
      for index in range(count)
  ]
  _check_counts(
      count,
      sum(table.InputsLength() + table.OutputsLength() for table in tables),
  )
  return validate_functions([_parse_function(table) for table in tables])


def _parse_function(function: lcai_fb.LcaiFunction) -> LcaiFunction:
  """Reads and validates one function table."""
  name = _required_string(function.Name(), "function name")
  if function.InputsIsNone() or function.OutputsIsNone():
    raise LcaiFormatError(
        f"Function {name!r} lacks its inputs or outputs vector."
    )
  for label, count in (
      ("inputs", function.InputsLength()),
      ("outputs", function.OutputsLength()),
  ):
    if count > MAX_PORT_ENTRIES:
      raise LcaiFormatError(
          f"Function {name!r} has {count} {label}; at most"
          f" {MAX_PORT_ENTRIES} are allowed."
      )
  return LcaiFunction(
      name=name,
      inputs=[
          _parse_port(function.Inputs(index), f"input {index} of {name!r}")
          for index in range(function.InputsLength())
      ],
      outputs=[
          _parse_port(function.Outputs(index), f"output {index} of {name!r}")
          for index in range(function.OutputsLength())
      ],
  )


def _parse_port(port: lcai_fb.LcaiPort | None, what: str) -> LcaiPort:
  """Reads and validates one port table; `what` names it in errors."""
  port = _required_table(port, what)
  name = _required_string(port.Name(), "port name")
  if port.ShapeIsNone():
    raise LcaiFormatError(f"Port {name!r} has no shape.")
  rank = port.ShapeLength()
  _check_rank(name, rank)
  return LcaiPort(
      name=name,
      shape=[port.Shape(index) for index in range(rank)],
      element_type=port.ElementType(),
  )


def _check_rank(port_name: str, rank: int) -> None:
  """Rejects a port of rank above `MAX_PORT_RANK`."""
  if rank > MAX_PORT_RANK:
    raise LcaiFormatError(
        f"Port {port_name!r} has rank {rank}; at most {MAX_PORT_RANK}"
        " dimensions are allowed."
    )


def _check_counts(num_functions: int, num_ports: int) -> None:
  """Rejects more than `MAX_FUNCTION_ENTRIES` functions or `MAX_TOTAL_PORTS`."""
  if num_functions > MAX_FUNCTION_ENTRIES:
    raise LcaiFormatError(
        f"{num_functions} functions declared; at most {MAX_FUNCTION_ENTRIES}"
        " are allowed."
    )
  if num_ports > MAX_TOTAL_PORTS:
    raise LcaiFormatError(
        f"{num_ports} ports declared in total; at most {MAX_TOTAL_PORTS} are"
        " allowed."
    )


_Table = TypeVar("_Table")


def _required_table(table: _Table | None, what: str) -> _Table:
  """Returns `table`; `None` (a missing vector element) is a format error."""
  if table is None:
    raise LcaiFormatError(f"The table of {what} is missing.")
  return table


def _required_string(value: bytes | None, what: str) -> str:
  if value is None:
    raise LcaiFormatError(f"A {what} is missing.")
  return value.decode("utf-8")


def _compiled_soc_from_paths(paths: Sequence[str]) -> str | None:
  """Returns `<soc>` if `paths` has a root `main-<soc>.mlirb`, else `None`."""
  # Like the C++ reader, reject several root `main-<soc>.mlirb`, or one next to
  # a root `main.mlirb` (`LcaiFormatError`).
  compiled = [
      match for match in map(_COMPILED_MODEL_FILE.fullmatch, paths) if match
  ]
  if len(compiled) > 1:
    names = ", ".join(repr(match[0]) for match in compiled[:2])
    raise LcaiFormatError(f"Bundle holds several compiled models: {names}.")
  if compiled and "main.mlirb" in paths:
    raise LcaiFormatError(
        f"Bundle holds both 'main.mlirb' and {compiled[0][0]!r}."
    )
  return compiled[0][1] if compiled else None


def _check_paths_distinct(entries: Sequence[FileEntry]) -> None:
  """Rejects duplicate paths and paths used both as file and directory."""
  paths: set[str] = set()
  for entry in entries:
    if entry.path in paths:
      raise LcaiFormatError(f"Duplicate file path {entry.path!r}.")
    paths.add(entry.path)
  for entry in entries:
    for directory in _directory_prefixes(entry.path):
      if directory in paths:
        raise LcaiFormatError(
            f"Path {directory!r} is used both as a file and as a directory of"
            f" {entry.path!r}."
        )


def _directory_prefixes(path: str) -> Iterator[str]:
  """Yields every proper directory prefix of `path` (`a`, `a/b`, ...)."""
  components = path.split("/")
  for count in range(1, len(components)):
    yield "/".join(components[:count])


def _check_ranges_disjoint(entries: Sequence[FileEntry]) -> None:
  """Rejects file ranges that share a byte; empty files may share offsets."""
  ordered = sorted(entries, key=lambda entry: (entry.offset, entry.size))
  for previous, current in zip(ordered, ordered[1:]):
    if previous.offset + previous.size > current.offset:
      raise LcaiFormatError(
          f"File {current.path!r} at [{current.offset},"
          f" {current.offset + current.size}) overlaps file"
          f" {previous.path!r} at [{previous.offset},"
          f" {previous.offset + previous.size})."
      )


def _write_zeros(stream: BinaryIO, count: int) -> int:
  """Writes `count` zero bytes; returns `count`."""
  if count:
    stream.write(bytes(count))
  return count


def _copy_file(bundle_file: BundleFile, stream: BinaryIO) -> int:
  """Copies a bundle file to `stream`, checking that its size is unchanged."""
  copied = 0
  with bundle_file.source.open("rb") as source:
    while True:
      chunk = source.read(_COPY_CHUNK_BYTES)
      if not chunk:
        break
      stream.write(chunk)
      copied += len(chunk)
  if copied != bundle_file.size:
    raise LcaiFormatError(
        f"File {bundle_file.path!r} changed while being packed: expected"
        f" {bundle_file.size} bytes, read {copied}."
    )
  return copied


def _remove_tree(root: pathlib.Path) -> None:
  """Removes `root` and everything below it without following symlinks."""
  for directory, directory_names, file_names in os.walk(root, topdown=False):
    for name in file_names:
      os.unlink(os.path.join(directory, name))
    for name in directory_names:
      path = os.path.join(directory, name)
      if os.path.islink(path):
        os.unlink(path)
      else:
        os.rmdir(path)
  os.rmdir(root)
