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

"""Unit tests for the LCAI container writer, parser, and extractor."""

from collections.abc import Mapping, Sequence
import dataclasses
import io
import os
import pathlib
import struct
from unittest import mock

from absl.testing import parameterized
import flatbuffers

from absl.testing import absltest as googletest
from litert.vendors.apple_coreai.schema import lcai_manifest_schema_py_generated as lcai_fb
from litert.vendors.apple_coreai.tools import lcai_writer as lcai

ElementType = lcai_fb.LcaiElementType
FileEntry = lcai.FileEntry
LcaiFunction = lcai.LcaiFunction
LcaiPort = lcai.LcaiPort

_FUNCTIONS = (
    LcaiFunction(
        "serving_default",
        inputs=[
            LcaiPort("x", (1, 8), ElementType.FLOAT32),
            LcaiPort("mask", (1, 8), ElementType.BOOL),
        ],
        outputs=[
            LcaiPort("logits", (1, 8, 32), ElementType.FLOAT16),
            LcaiPort("scalar", (), ElementType.INT32),
        ],
    ),
    LcaiFunction("decode", inputs=[], outputs=[LcaiPort("out", [4], 9)]),
)

# The bundle of the README example plus an empty file, a nested directory
# and a non-ASCII name.
_BUNDLE: Mapping[str, bytes] = {
    "main.mlirb": b"MLIR bytecode",  # 13 bytes
    "weights/w.bin": b"abc",
    "empty.bin": b"",
    "deep/er/dir/x.bin": bytes(range(20)),
    "z\u00e9.txt": b"accent",
}


def _manifest(container: bytes) -> lcai_fb.LcaiManifest:
  return lcai_fb.LcaiManifest.GetRootAs(container, 4)


def _entries(container: bytes) -> list[tuple[str, int, int]]:
  manifest = _manifest(container)
  return [
      (
          manifest.Files(index).Path().decode("utf-8"),
          manifest.Files(index).Offset(),
          manifest.Files(index).Size(),
      )
      for index in range(manifest.FilesLength())
  ]


def _container(
    entries: Sequence[FileEntry],
    data: bytes = b"",
    functions: Sequence[LcaiFunction] | None = None,
) -> bytes:
  """Builds a container from raw entries, for reader rejection tests."""
  manifest = lcai.build_manifest(entries, 0, functions)
  data_offset = lcai.align_up(len(manifest))
  manifest = lcai.build_manifest(entries, data_offset, functions)
  return manifest + bytes(data_offset - len(manifest)) + data


# Raw (unvalidated) port and function descriptions for crafting manifests
# that the dataclasses would refuse to build. Such containers hold no files;
# their data region starts at a fixed offset large enough for any manifest.
_RAW_DATA_OFFSET = 1 << 20
RawPort = tuple[bytes, Sequence[int] | None, int]
RawFunction = tuple[bytes, Sequence[RawPort] | None, Sequence[RawPort] | None]


def _raw_ports(
    builder: flatbuffers.Builder, ports: Sequence[RawPort]
) -> list[int]:
  offsets = []
  for name, shape, element_type in ports:
    name_offset = builder.CreateString(name)
    shape_offset = None
    if shape is not None:
      lcai_fb.LcaiPortStartShapeVector(builder, len(shape))
      for dim in reversed(shape):
        builder.PrependInt64(dim)
      shape_offset = builder.EndVector()
    lcai_fb.LcaiPortStart(builder)
    lcai_fb.LcaiPortAddName(builder, name_offset)
    if shape_offset is not None:
      lcai_fb.LcaiPortAddShape(builder, shape_offset)
    lcai_fb.LcaiPortAddElementType(builder, element_type)
    offsets.append(lcai_fb.LcaiPortEnd(builder))
  return offsets


def _raw_port_vector(
    builder: flatbuffers.Builder, ports: Sequence[RawPort] | None
) -> int | None:
  if ports is None:
    return None
  offsets = _raw_ports(builder, ports)
  builder.StartVector(4, len(offsets), 4)
  for offset in reversed(offsets):
    builder.PrependUOffsetTRelative(offset)
  return builder.EndVector()


def _raw_container(functions: Sequence[RawFunction]) -> bytes:
  """Builds a file-less container declaring unvalidated `functions`."""
  builder = flatbuffers.Builder(256)
  builder.ForceDefaults(True)
  # Port lists that are the same object share one FlatBuffer vector, so the
  # manifest may declare more ports than it stores.
  port_vectors: dict[int, int | None] = {}

  def port_vector(ports: Sequence[RawPort] | None) -> int | None:
    port_id = id(ports)
    try:
      return port_vectors[port_id]
    except KeyError:
      offset = _raw_port_vector(builder, ports)
      port_vectors[port_id] = offset
      return offset

  function_offsets = []
  for name, inputs, outputs in functions:
    name_offset = builder.CreateString(name)
    inputs_offset = port_vector(inputs)
    outputs_offset = port_vector(outputs)
    lcai_fb.LcaiFunctionStart(builder)
    lcai_fb.LcaiFunctionAddName(builder, name_offset)
    if inputs_offset is not None:
      lcai_fb.LcaiFunctionAddInputs(builder, inputs_offset)
    if outputs_offset is not None:
      lcai_fb.LcaiFunctionAddOutputs(builder, outputs_offset)
    function_offsets.append(lcai_fb.LcaiFunctionEnd(builder))
  lcai_fb.LcaiManifestStartFunctionsVector(builder, len(function_offsets))
  for offset in reversed(function_offsets):
    builder.PrependUOffsetTRelative(offset)
  functions_vector = builder.EndVector()
  lcai_fb.LcaiManifestStartFilesVector(builder, 0)
  files_vector = builder.EndVector()
  lcai_fb.LcaiManifestStart(builder)
  lcai_fb.LcaiManifestAddVersion(builder, 1)
  lcai_fb.LcaiManifestAddDataOffset(builder, _RAW_DATA_OFFSET)
  lcai_fb.LcaiManifestAddFiles(builder, files_vector)
  lcai_fb.LcaiManifestAddFunctions(builder, functions_vector)
  builder.FinishSizePrefixed(
      lcai_fb.LcaiManifestEnd(builder), file_identifier=b"LCAI"
  )
  manifest = bytes(builder.Output())
  assert len(manifest) <= _RAW_DATA_OFFSET
  return manifest + bytes(_RAW_DATA_OFFSET - len(manifest))


class WriterTest(parameterized.TestCase):

  def _write_bundle(
      self, files: Mapping[str, bytes], name: str = "model.aimodel"
  ) -> pathlib.Path:
    root = pathlib.Path(self.create_tempdir().full_path) / name
    root.mkdir()
    for relative, content in files.items():
      path = root / relative
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_bytes(content)
    return root

  def test_layout_matches_the_format(self):
    bundle = self._write_bundle(_BUNDLE)
    container = lcai.write_lcai_container(bundle)

    # Size prefix, identifier and manifest.
    (prefix,) = struct.unpack_from("<I", container, 0)
    manifest_size = 4 + prefix
    self.assertEqual(container[8:12], b"LCAI")
    self.assertTrue(
        lcai_fb.LcaiManifest.LcaiManifestBufferHasIdentifier(
            container, 0, size_prefixed=True
        )
    )
    manifest = _manifest(container)
    self.assertEqual(manifest.Version(), 1)
    data_offset = manifest.DataOffset()
    self.assertEqual(data_offset % 8, 0)
    self.assertGreaterEqual(data_offset, manifest_size)
    self.assertLess(data_offset - manifest_size, 8)
    self.assertEqual(
        container[manifest_size:data_offset], bytes(data_offset - manifest_size)
    )

    # Entries: sorted by UTF-8 bytes, aligned, sized, laid out in order.
    entries = _entries(container)
    paths = [path for path, _, _ in entries]
    self.assertEqual(
        paths, sorted(_BUNDLE, key=lambda path: path.encode("utf-8"))
    )
    self.assertEqual(
        paths,
        [
            "deep/er/dir/x.bin",
            "empty.bin",
            "main.mlirb",
            "weights/w.bin",
            "z\u00e9.txt",
        ],
    )
    expected_offset = 0
    for path, offset, size in entries:
      self.assertEqual(offset % 8, 0, path)
      self.assertEqual(offset, expected_offset, path)
      self.assertLen(_BUNDLE[path], size, path)
      start = data_offset + offset
      self.assertEqual(container[start : start + size], _BUNDLE[path])
      expected_offset = lcai.align_up(offset + size)
    # The empty file shares its offset with the file that follows it.
    self.assertEqual(entries[1][1], entries[2][1])
    # The container ends right after the last file: no trailing padding.
    last_path, last_offset, last_size = entries[-1]
    self.assertLen(container, data_offset + last_offset + last_size)
    self.assertEqual(last_path, "z\u00e9.txt")
    # Padding between files is zero.
    for (_, offset, size), (_, next_offset, _) in zip(entries, entries[1:]):
      start = data_offset + offset + size
      end = data_offset + next_offset
      self.assertEqual(container[start:end], bytes(end - start))

  def test_version_is_materialized_despite_being_the_default(self):
    container = lcai.write_lcai_container(self._write_bundle(_BUNDLE))
    manifest = _manifest(container)
    table = manifest._tab  # pylint: disable=protected-access
    version_slot = flatbuffers.number_types.UOffsetTFlags.py_type(
        table.Offset(4)
    )
    self.assertNotEqual(version_slot, 0)

  def test_output_is_deterministic(self):
    first = lcai.write_lcai_container(self._write_bundle(_BUNDLE, "a.aimodel"))
    other = self._write_bundle(_BUNDLE, "b.aimodel")
    os.utime(other / "main.mlirb", (0, 0))
    self.assertEqual(first, lcai.write_lcai_container(other))

  def test_streaming_variant_writes_the_same_bytes(self):
    bundle = self._write_bundle(_BUNDLE)
    stream = io.BytesIO(b"prefix")
    stream.seek(0, io.SEEK_END)
    written = lcai.write_lcai_container_to(bundle, stream)
    container = lcai.write_lcai_container(bundle)
    self.assertLen(container, written)
    self.assertEqual(stream.getvalue(), b"prefix" + container)

  def test_empty_bundle(self):
    container = lcai.write_lcai_container(self._write_bundle({}))
    parsed = lcai.parse_lcai_container(container)
    self.assertEqual(parsed.files, ())
    self.assertLen(container, parsed.data_offset)

  def test_functions_are_written_and_read_back(self):
    bundle = self._write_bundle(_BUNDLE)
    container = lcai.write_lcai_container(bundle, _FUNCTIONS)
    parsed = lcai.parse_lcai_container(container)
    self.assertEqual(parsed.functions, _FUNCTIONS)
    self.assertEqual(
        [entry.path for entry in parsed.files],
        sorted(_BUNDLE, key=lambda path: path.encode("utf-8")),
    )
    # The same bytes through the generated schema.
    manifest = _manifest(container)
    self.assertEqual(manifest.FunctionsLength(), 2)
    function = manifest.Functions(0)
    self.assertEqual(function.Name(), b"serving_default")
    self.assertEqual(function.InputsLength(), 2)
    self.assertEqual(function.OutputsLength(), 2)
    port = function.Outputs(0)
    self.assertEqual(port.Name(), b"logits")
    self.assertEqual(
        [port.Shape(index) for index in range(port.ShapeLength())], [1, 8, 32]
    )
    self.assertEqual(port.ElementType(), ElementType.FLOAT16)
    scalar = function.Outputs(1)
    self.assertEqual(scalar.ShapeLength(), 0)
    self.assertFalse(scalar.ShapeIsNone())
    self.assertEqual(manifest.Functions(1).InputsLength(), 0)
    # Deterministic, and distinct from the contract-less container.
    self.assertEqual(
        lcai.write_lcai_container(bundle, list(_FUNCTIONS)), container
    )
    self.assertNotEqual(lcai.write_lcai_container(bundle), container)
    # Files are unaffected by the contract.
    plain = lcai.parse_lcai_container(lcai.write_lcai_container(bundle))
    self.assertEqual(plain.files, parsed.files)
    self.assertEqual(plain.functions, ())

  def test_write_lcai_file_writes_the_container_atomically(self):
    bundle = self._write_bundle(_BUNDLE)
    root = pathlib.Path(self.create_tempdir().full_path)
    output = root / "model.lcai"
    output.write_bytes(b"stale")
    self.addCleanup(os.umask, os.umask(0o027))
    parsed = lcai.write_lcai_file(bundle, output, _FUNCTIONS)
    container = lcai.write_lcai_container(bundle, _FUNCTIONS)
    self.assertEqual(output.read_bytes(), container)
    self.assertEqual(parsed, lcai.parse_lcai_container(container))
    self.assertEqual(output.stat().st_mode & 0o777, 0o640)
    self.assertEqual(
        sorted(path.name for path in root.iterdir()), ["model.lcai"]
    )

  def test_atomic_write_bytes(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    output = root / "out.bin"
    output.write_bytes(b"stale")
    self.addCleanup(os.umask, os.umask(0o027))
    lcai.atomic_write_bytes(str(output), b"data")
    self.assertEqual(output.read_bytes(), b"data")
    self.assertEqual(output.stat().st_mode & 0o777, 0o640)
    (root / "dir").mkdir()
    with self.assertRaises(OSError):
      lcai.atomic_write_bytes(root / "dir", b"data")
    self.assertCountEqual(
        [path.name for path in root.iterdir()], ["out.bin", "dir"]
    )

  def test_write_lcai_file_leaves_output_untouched_on_failure(self):
    bundle = self._write_bundle({"main.mlirb": b"x"})
    os.symlink("main.mlirb", bundle / "link")
    root = pathlib.Path(self.create_tempdir().full_path)
    output = root / "model.lcai"
    output.write_bytes(b"previous")
    with self.assertRaisesRegex(lcai.LcaiFormatError, "symbolic link"):
      lcai.write_lcai_file(bundle, output)
    self.assertEqual(output.read_bytes(), b"previous")
    self.assertEqual(
        sorted(path.name for path in root.iterdir()), ["model.lcai"]
    )
    with self.assertRaisesRegex(lcai.LcaiFormatError, "must be unique"):
      lcai.write_lcai_file(
          self._write_bundle({"a": b"y"}, "b.aimodel"),
          output,
          [_FUNCTIONS[0], _FUNCTIONS[0]],
      )
    self.assertEqual(
        sorted(path.name for path in root.iterdir()), ["model.lcai"]
    )

  def test_functions_survive_extraction_round_trip(self):
    bundle = self._write_bundle(_BUNDLE)
    container = lcai.write_lcai_container(bundle, _FUNCTIONS)
    destination = pathlib.Path(self.create_tempdir().full_path) / "o.aimodel"
    lcai.extract_lcai_container(container, destination)
    self.assertEqual(
        lcai.write_lcai_container(destination, _FUNCTIONS), container
    )

  def test_packs_compiled_bundle(self):
    files = {
        "main.hash": b"hash",
        "main-h18p.mlirb": b"h18p",
        "main-h18p-delegates/MPSGraph/resources.bin": b"w",
    }
    bundle = self._write_bundle(files, "model.h18p.aimodelc")
    container = lcai.write_lcai_container(bundle, _FUNCTIONS)
    parsed = lcai.parse_lcai_container(container)
    self.assertCountEqual([entry.path for entry in parsed.files], files)
    self.assertEqual(parsed.compiled_soc, "h18p")
    portable = lcai.write_lcai_container(self._write_bundle(_BUNDLE))
    self.assertIsNone(lcai.parse_lcai_container(portable).compiled_soc)

  @parameterized.named_parameters(
      ("portable_and_compiled", ["main.mlirb", "main-h18p.mlirb"], "both"),
      ("two_socs", ["main-h18p.mlirb", "main-h19p.mlirb"], "several"),
  )
  def test_rejects_mixed_compiled_bundles(self, paths, message):
    bundle = self._write_bundle(dict.fromkeys(paths, b"x"), "mixed.aimodelc")
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      lcai.write_lcai_container(bundle)
    entries = [
        FileEntry(path, 8 * index, 1) for index, path in enumerate(paths)
    ]
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      lcai.parse_lcai_container(_container(entries, bytes(16)))

  def test_writer_rejects_invalid_port_contract(self):
    bundle = self._write_bundle({"main.mlirb": b"x"})
    function = _FUNCTIONS[0]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "must be unique"):
      lcai.write_lcai_container(bundle, [function, function])
    too_many = [
        LcaiFunction(f"f{index}", [], [])
        for index in range(lcai.MAX_FUNCTION_ENTRIES + 1)
    ]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 4096"):
      lcai.layout_files([], too_many)
    lcai.layout_files([], too_many[:-1])

  def test_round_trip_through_parse_and_extract(self):
    bundle = self._write_bundle(_BUNDLE)
    container = lcai.write_lcai_container(bundle)
    parsed = lcai.parse_lcai_container(container)
    self.assertEqual(
        {
            entry.path: container[slice(*parsed.content_range(entry))]
            for entry in parsed.files
        },
        dict(_BUNDLE),
    )
    destination = pathlib.Path(self.create_tempdir().full_path) / "out.aimodel"
    lcai.extract_lcai_container(container, destination)
    restored = {
        path.relative_to(destination).as_posix(): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    self.assertEqual(restored, dict(_BUNDLE))
    self.assertEqual(lcai.write_lcai_container(destination), container)

  def test_extract_rejects_existing_destination_and_leaves_nothing_behind(
      self,
  ):
    container = lcai.write_lcai_container(self._write_bundle(_BUNDLE))
    destination = pathlib.Path(self.create_tempdir().full_path) / "existing"
    destination.mkdir()
    with self.assertRaises(FileExistsError):
      lcai.extract_lcai_container(container, destination)
    malformed = _container(
        [FileEntry("a", 0, 4), FileEntry("a/b", 8, 1)], bytes(16)
    )
    fresh = pathlib.Path(self.create_tempdir().full_path) / "fresh"
    with self.assertRaisesRegex(lcai.LcaiFormatError, "directory"):
      lcai.extract_lcai_container(malformed, fresh)
    self.assertFalse(fresh.exists())

  def test_rejects_symlinked_file(self):
    bundle = self._write_bundle({"main.mlirb": b"x"})
    os.symlink("main.mlirb", bundle / "link")
    with self.assertRaisesRegex(lcai.LcaiFormatError, "symbolic link"):
      lcai.write_lcai_container(bundle)

  def test_rejects_symlinked_directory(self):
    bundle = self._write_bundle({"main.mlirb": b"x", "sub/w.bin": b"y"})
    os.symlink("sub", bundle / "alias")
    with self.assertRaisesRegex(lcai.LcaiFormatError, "symbolic link"):
      lcai.write_lcai_container(bundle)

  def test_rejects_special_file(self):
    bundle = self._write_bundle({"main.mlirb": b"x"})
    os.mkfifo(bundle / "pipe")
    with self.assertRaisesRegex(lcai.LcaiFormatError, "not a regular file"):
      lcai.write_lcai_container(bundle)

  def test_rejects_empty_directory(self):
    bundle = self._write_bundle({"main.mlirb": b"x"})
    (bundle / "empty_dir").mkdir()
    with self.assertRaisesRegex(lcai.LcaiFormatError, "Empty directory"):
      lcai.write_lcai_container(bundle)

  def test_rejects_backslash_in_name(self):
    bundle = self._write_bundle({"main.mlirb": b"x", "back\\slash": b"y"})
    with self.assertRaisesRegex(lcai.LcaiFormatError, "backslash"):
      lcai.write_lcai_container(bundle)

  def test_rejects_non_utf8_name(self):
    bundle = self._write_bundle({"main.mlirb": b"x"})
    try:
      pathlib.Path(os.fsdecode(bytes(bundle) + b"/bad\xff")).write_bytes(b"y")
    except OSError:
      self.skipTest("Filesystem rejects non-UTF-8 filenames")
    with self.assertRaisesRegex(lcai.LcaiFormatError, "not UTF-8"):
      lcai.write_lcai_container(bundle)

  def test_rejects_missing_or_non_directory_bundle(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    with self.assertRaisesRegex(lcai.LcaiFormatError, "not a directory"):
      lcai.write_lcai_container(root / "missing.aimodel")
    (root / "file.aimodel").write_bytes(b"")
    with self.assertRaisesRegex(lcai.LcaiFormatError, "not a directory"):
      lcai.write_lcai_container(root / "file.aimodel")

  def test_detects_file_changing_size_while_packing(self):
    bundle = self._write_bundle({"main.mlirb": b"x" * 10})

    class _Truncating(io.BytesIO):
      """Truncates the source file the first time anything is written."""

      def write(self, data):
        (bundle / "main.mlirb").write_bytes(b"x")
        return super().write(data)

    with self.assertRaisesRegex(lcai.LcaiFormatError, "changed while"):
      lcai.write_lcai_container_to(bundle, _Truncating())

  def test_layout_files_rejects_too_many_entries(self):
    files = [(f"f{index}", 0) for index in range(lcai.MAX_FILE_ENTRIES + 1)]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 65536"):
      lcai.layout_files(files)
    lcai.layout_files(files[:-1])

  def test_layout_files_rejects_long_component(self):
    with self.assertRaisesRegex(lcai.LcaiFormatError, "longer than 255"):
      lcai.layout_files([("a" * 256, 1)])
    lcai.layout_files([("a" * 255, 1)])
    # Limits are in bytes, not characters.
    with self.assertRaisesRegex(lcai.LcaiFormatError, "longer than 255"):
      lcai.layout_files([("\u00e9" * 128, 1)])

  @parameterized.named_parameters(
      ("duplicate", [("a", 1), ("a", 2)], "Duplicate"),
      ("file_and_directory", [("a", 1), ("a/b", 2)], "both as a file"),
      ("directory_then_file", [("a/b", 1), ("a", 2)], "both as a file"),
      ("negative_size", [("a", -1)], "negative size"),
  )
  def test_layout_files_rejections(self, files, message):
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      lcai.layout_files(files)


class PathValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("empty", "", "empty"),
      ("absolute", "/a", "empty component"),
      ("trailing_slash", "a/", "empty component"),
      ("double_slash", "a//b", "empty component"),
      ("dot", "a/./b", "'.' or '..'"),
      ("dot_dot", "../a", "'.' or '..'"),
      ("backslash", "a\\b", "backslash"),
      ("nul", "a\0b", "NUL"),
      ("surrogate", "a\udcff", "not UTF-8"),
      ("long_component", "a/" + "b" * 256, "longer than 255"),
  )
  def test_rejects(self, path, message):
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      lcai.validate_path(path)

  @parameterized.parameters("a", "a/b/c", "weights.bin", ".hidden", "a..b")
  def test_accepts(self, path):
    lcai.validate_path(path)


class PortContractTest(parameterized.TestCase):

  def test_ports_normalize_shapes_and_types(self):
    port = LcaiPort("x", [1, 2], ElementType.INT8)
    self.assertEqual(port.shape, (1, 2))
    self.assertIsInstance(port.shape[0], int)
    self.assertEqual(port.element_type, 9)
    self.assertEqual(LcaiPort("s", (), 0).shape, ())
    for element_type in lcai.ELEMENT_TYPES:
      LcaiPort("x", (1,), element_type)
    self.assertEqual(
        lcai.ELEMENT_TYPES,
        {0, 1, 2, 3, 4, 6, 7, 9, 12, 15, 16, 17, 19},
    )

  @parameterized.named_parameters(
      ("empty_name", "", (1,), 0, "port name is empty"),
      ("nul", "a\0b", (1,), 0, "NUL"),
      ("long_name", "n" * 256, (1,), 0, "limited to 255"),
      ("multi_byte_name", "\u00e9" * 128, (1,), 0, "limited to 255"),
      ("surrogate", "a\udcff", (1,), 0, "not UTF-8"),
      ("negative_dim", "x", (1, -1), 0, "negative dimension"),
      ("high_rank", "x", (1,) * (lcai.MAX_PORT_RANK + 1), 0, "at most 8"),
      ("unknown_type", "x", (1,), 5, "unknown element type 5"),
      ("negative_type", "x", (1,), -1, "unknown element type -1"),
  )
  def test_port_rejections(self, name, shape, element_type, message):
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      LcaiPort(name, shape, element_type)

  def test_function_rejections(self):
    x = LcaiPort("x", (1,), 0)
    with self.assertRaisesRegex(lcai.LcaiFormatError, "function name is empty"):
      LcaiFunction("", [x], [x])
    with self.assertRaisesRegex(lcai.LcaiFormatError, "duplicate input names"):
      LcaiFunction("f", [x, x], [])
    with self.assertRaisesRegex(lcai.LcaiFormatError, "duplicate output names"):
      LcaiFunction("f", [], [x, LcaiPort("x", (2,), 1)])
    many = [LcaiPort(f"p{i}", (), 0) for i in range(lcai.MAX_PORT_ENTRIES + 1)]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 4096"):
      LcaiFunction("f", many, [])
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 4096"):
      LcaiFunction("f", [], many)
    LcaiFunction("f", many[:-1], many[:-1])
    # The same name may serve as input and output, and across functions.
    LcaiFunction("n" * 255, [x], [x])
    lcai.validate_functions(
        [LcaiFunction("f", [x], [x]), LcaiFunction("g", [x], [x])]
    )
    with self.assertRaisesRegex(lcai.LcaiFormatError, "must be unique"):
      lcai.validate_functions(
          [LcaiFunction("f", [x], []), LcaiFunction("f", [], [x])]
      )
    shared = LcaiFunction("f", many[:-1], many[:-1])
    too_many_ports = [
        dataclasses.replace(shared, name=f"f{index}")
        for index in range(lcai.MAX_TOTAL_PORTS // len(many[:-1]) // 2 + 1)
    ]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 65536"):
      lcai.validate_functions(too_many_ports)
    lcai.validate_functions(too_many_ports[:-1])


class ReaderTest(parameterized.TestCase):

  def test_parses_the_readme_example_layout(self):
    container = _container(
        [FileEntry("main.mlirb", 0, 13), FileEntry("weights/w.bin", 16, 3)],
        b"MLIR bytecode" + bytes(3) + b"abc",
    )
    parsed = lcai.parse_lcai_container(container)
    self.assertEqual(parsed.data_offset % 8, 0)
    self.assertEqual(
        parsed.files,
        (FileEntry("main.mlirb", 0, 13), FileEntry("weights/w.bin", 16, 3)),
    )
    start, end = parsed.content_range(parsed.files[1])
    self.assertEqual(container[start:end], b"abc")
    # Slack after the last file is tolerated.
    lcai.parse_lcai_container(container + bytes(5))
    # Accepts the other buffer types too.
    lcai.parse_lcai_container(bytearray(container))
    lcai.parse_lcai_container(memoryview(container))

  def test_empty_files_may_share_an_offset(self):
    container = _container(
        [FileEntry("a", 0, 0), FileEntry("b", 0, 2), FileEntry("c", 0, 0)],
        b"xy",
    )
    self.assertLen(lcai.parse_lcai_container(container).files, 3)

  def test_rejects_short_and_misidentified_payloads(self):
    with self.assertRaisesRegex(lcai.LcaiFormatError, "shorter than"):
      lcai.parse_lcai_container(b"\0" * 11)
    container = bytearray(_container([]))
    container[8:12] = b"TFL3"
    with self.assertRaisesRegex(lcai.LcaiFormatError, "identifier"):
      lcai.parse_lcai_container(container)

  def test_rejects_manifest_exceeding_payload(self):
    container = bytearray(_container([FileEntry("a", 0, 1)], b"x"))
    struct.pack_into("<I", container, 0, len(container))
    with self.assertRaisesRegex(lcai.LcaiFormatError, "exceeds the"):
      lcai.parse_lcai_container(container)

  def test_rejects_other_versions(self):
    builder = flatbuffers.Builder(64)
    builder.ForceDefaults(True)
    lcai_fb.LcaiManifestStartFilesVector(builder, 0)
    files = builder.EndVector()
    lcai_fb.LcaiManifestStart(builder)
    lcai_fb.LcaiManifestAddVersion(builder, 2)
    lcai_fb.LcaiManifestAddDataOffset(builder, 64)
    lcai_fb.LcaiManifestAddFiles(builder, files)
    builder.FinishSizePrefixed(
        lcai_fb.LcaiManifestEnd(builder), file_identifier=b"LCAI"
    )
    manifest = bytes(builder.Output())
    with self.assertRaisesRegex(lcai.LcaiFormatError, "version 2"):
      lcai.parse_lcai_container(manifest + bytes(64 - len(manifest)))

  @parameterized.named_parameters(
      ("misaligned", 4, "not a multiple of 8"),
      ("inside_manifest", 8, "inside the"),
      ("beyond_payload", 1 << 20, "exceeds the"),
  )
  def test_rejects_bad_data_offsets(self, data_offset, message):
    manifest = lcai.build_manifest([], data_offset)
    container = manifest + bytes(lcai.align_up(len(manifest)) - len(manifest))
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      lcai.parse_lcai_container(container)

  def test_rejects_too_many_entries(self):
    entries = [
        FileEntry(f"f{index}", 0, 0)
        for index in range(lcai.MAX_FILE_ENTRIES + 1)
    ]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 65536"):
      lcai.parse_lcai_container(_container(entries))

  @parameterized.named_parameters(
      ("empty_path", [FileEntry("", 0, 0)], "empty"),
      ("dot_dot", [FileEntry("../x", 0, 0)], "'.' or '..'"),
      ("backslash", [FileEntry("a\\b", 0, 0)], "backslash"),
      ("absolute", [FileEntry("/a", 0, 0)], "empty component"),
      ("misaligned_offset", [FileEntry("a", 4, 1)], "not a multiple of 8"),
      ("out_of_range", [FileEntry("a", 0, 17)], "exceeds the 16-byte"),
      ("offset_out_of_range", [FileEntry("a", 24, 0)], "exceeds the 16-byte"),
      ("duplicate", [FileEntry("a", 0, 1), FileEntry("a", 8, 1)], "Duplicate"),
      (
          "file_and_directory",
          [FileEntry("a", 0, 1), FileEntry("a/b", 8, 1)],
          "both as a file",
      ),
      (
          "overlap",
          [FileEntry("a", 0, 9), FileEntry("b", 8, 1)],
          "overlaps",
      ),
  )
  def test_rejects_bad_entries(self, entries, message):
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      lcai.parse_lcai_container(_container(entries, bytes(16)))

  def test_rejects_invalid_utf8_path(self):
    builder = flatbuffers.Builder(64)
    builder.ForceDefaults(True)
    path = builder.CreateString(b"bad\xff")
    lcai_fb.LcaiFileEntryStart(builder)
    lcai_fb.LcaiFileEntryAddPath(builder, path)
    entry = lcai_fb.LcaiFileEntryEnd(builder)
    lcai_fb.LcaiManifestStartFilesVector(builder, 1)
    builder.PrependUOffsetTRelative(entry)
    files = builder.EndVector()
    lcai_fb.LcaiManifestStart(builder)
    lcai_fb.LcaiManifestAddVersion(builder, 1)
    lcai_fb.LcaiManifestAddDataOffset(builder, 128)
    lcai_fb.LcaiManifestAddFiles(builder, files)
    builder.FinishSizePrefixed(
        lcai_fb.LcaiManifestEnd(builder), file_identifier=b"LCAI"
    )
    manifest = bytes(builder.Output())
    with self.assertRaisesRegex(lcai.LcaiFormatError, "Malformed"):
      lcai.parse_lcai_container(manifest + bytes(128 - len(manifest)))

  def test_rejects_negative_vtable_offset(self):
    container = bytearray(_container([FileEntry("a", 0, 1)], b"x"))
    (root,) = struct.unpack_from("<I", container, 4)
    # The root table's vtable would start before the buffer.
    struct.pack_into("<i", container, 4 + root, 4 + root + 8)
    with self.assertRaisesRegex(lcai.LcaiFormatError, "Malformed"):
      lcai.parse_lcai_container(container)

  def test_attribute_error_is_a_format_error(self):
    container = _container([FileEntry("a", 0, 1)], b"x")
    with mock.patch.object(
        lcai_fb.LcaiManifest,
        "DataOffset",
        autospec=True,
        side_effect=AttributeError("x"),
    ):
      with self.assertRaisesRegex(lcai.LcaiFormatError, "Malformed"):
        lcai.parse_lcai_container(container)

  @parameterized.named_parameters(
      ("file", lcai_fb.LcaiManifest, "Files", "file entry 0"),
      ("function", lcai_fb.LcaiManifest, "Functions", "function 0"),
      ("input", lcai_fb.LcaiFunction, "Inputs", "input 0 of 'main'"),
      ("output", lcai_fb.LcaiFunction, "Outputs", "output 0 of 'main'"),
  )
  def test_rejects_missing_vector_element(self, table_class, accessor, what):
    port = LcaiPort("x", (1,), ElementType.FLOAT32)
    container = _container(
        [FileEntry("a", 0, 1)], b"x", [LcaiFunction("main", [port], [port])]
    )
    lcai.parse_lcai_container(container)
    with mock.patch.object(
        table_class, accessor, autospec=True, return_value=None
    ):
      with self.assertRaisesRegex(lcai.LcaiFormatError, f"{what} is missing"):
        lcai.parse_lcai_container(container)

  def test_container_without_functions_field_has_no_functions(self):
    entries = [FileEntry("a", 0, 1)]
    legacy = _container(entries, b"x", functions=None)
    self.assertEqual(lcai.parse_lcai_container(legacy).functions, ())
    empty = _container(entries, b"x", functions=[])
    self.assertEqual(lcai.parse_lcai_container(empty).functions, ())
    self.assertNotEqual(legacy, empty)
    manifest = _manifest(legacy)
    self.assertTrue(manifest.FunctionsIsNone())
    self.assertFalse(_manifest(empty).FunctionsIsNone())

  def test_reads_functions_from_crafted_manifest(self):
    container = _raw_container([
        (b"main", [(b"a", [2, 2], 0), (b"b", [], 6)], [(b"p", [2, 2], 1)]),
        (b"other", [], []),
    ])
    parsed = lcai.parse_lcai_container(container)
    self.assertEqual(
        parsed.functions,
        (
            LcaiFunction(
                "main",
                [LcaiPort("a", (2, 2), 0), LcaiPort("b", (), 6)],
                [LcaiPort("p", (2, 2), 1)],
            ),
            LcaiFunction("other", [], []),
        ),
    )

  @parameterized.named_parameters(
      ("empty_function_name", [(b"", [], [])], "function name is empty"),
      ("duplicate_function", [(b"f", [], []), (b"f", [], [])], "unique"),
      ("invalid_utf8_function", [(b"\xff", [], [])], "Malformed"),
      ("missing_inputs", [(b"f", None, [])], "lacks its inputs"),
      ("missing_outputs", [(b"f", [], None)], "lacks its inputs"),
      ("empty_port_name", [(b"f", [(b"", [1], 0)], [])], "port name is empty"),
      ("missing_shape", [(b"f", [(b"x", None, 0)], [])], "has no shape"),
      ("high_rank", [(b"f", [(b"x", [1] * 9, 0)], [])], "at most 8"),
      ("negative_dim", [(b"f", [], [(b"y", [-3], 0)])], "negative dimension"),
      ("unknown_type", [(b"f", [], [(b"y", [1], 8)])], "unknown element type"),
      (
          "duplicate_input",
          [(b"f", [(b"x", [1], 0), (b"x", [2], 0)], [])],
          "duplicate input names",
      ),
      (
          "duplicate_output",
          [(b"f", [], [(b"y", [1], 0), (b"y", [1], 0)])],
          "duplicate output names",
      ),
      ("long_name", [(b"n" * 256, [], [])], "limited to 255"),
  )
  def test_rejects_malformed_functions(self, functions, message):
    with self.assertRaisesRegex(lcai.LcaiFormatError, message):
      lcai.parse_lcai_container(_raw_container(functions))

  def test_rejects_too_many_functions_and_ports(self):
    functions = [
        (b"f%d" % index, [], [])
        for index in range(lcai.MAX_FUNCTION_ENTRIES + 1)
    ]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 4096"):
      lcai.parse_lcai_container(_raw_container(functions))
    ports = [
        (b"p%d" % index, [], 0) for index in range(lcai.MAX_PORT_ENTRIES + 1)
    ]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 4096"):
      lcai.parse_lcai_container(_raw_container([(b"f", ports, [])]))
    # Functions sharing one port vector declare more than 65536 ports in total.
    shared = ports[:-1]
    functions = [
        (b"f%d" % index, shared, shared)
        for index in range(lcai.MAX_TOTAL_PORTS // len(shared) // 2 + 1)
    ]
    with self.assertRaisesRegex(lcai.LcaiFormatError, "at most 65536"):
      lcai.parse_lcai_container(_raw_container(functions))

  def test_rejects_truncated_manifest(self):
    container = _container([FileEntry("a", 0, 1)], b"x")
    truncated = bytearray(container[:20])
    struct.pack_into("<I", truncated, 0, 16)
    with self.assertRaisesRegex(lcai.LcaiFormatError, "Malformed|exceeds"):
      lcai.parse_lcai_container(truncated)


if __name__ == "__main__":
  googletest.main()
