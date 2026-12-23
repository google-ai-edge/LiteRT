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

import hashlib
import json
import math
import os
import struct
import tempfile
from typing import Any
import unittest
import zlib

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol

# T=5, 16x16 -> 32x32: latent (16, 2, 4, 4).
_TINY = protocol.Profile('t5_32x32', 5, 16, 16, 32, 32)
_K = 2


def _element_count(shape: tuple[int, ...]) -> int:
  count = 1
  for dimension in shape:
    count *= dimension
  return count


def _payload(spec: protocol.FileSpec) -> bytes:
  """Deterministic bytes that differ from file to file."""
  size = _element_count(spec.shape) * protocol.item_bytes(spec.descr)
  seed = hashlib.sha256(spec.file.encode()).digest()
  return (seed * (size // len(seed) + 1))[:size]


def _png_bytes(height: int, width: int) -> bytes:
  """An 8-bit RGB PNG of one colour, written with zlib."""

  def chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return (
        struct.pack('>I', len(data))
        + body
        + struct.pack('>I', zlib.crc32(body))
    )

  rows = (b'\x00' + b'\x10\x20\x30' * width) * height
  return (
      b'\x89PNG\r\n\x1a\n'
      + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
      + chunk(b'IDAT', zlib.compress(rows))
      + chunk(b'IEND', b'')
  )


def _write_inputs(
    directory: str, profile: protocol.Profile = _TINY, k: int = _K
) -> dict[str, Any]:
  """Writes a tiny inputs directory with the standard library only."""
  entries = []
  for spec in protocol.input_files(profile, k):
    protocol.write_npy(
        os.path.join(directory, spec.file),
        spec.descr,
        spec.shape,
        _payload(spec),
    )
    entries.append(protocol.manifest_entry(directory, spec.file, spec.kind))
  os.makedirs(os.path.join(directory, protocol.LR_FRAMES_DIR), exist_ok=True)
  for index in range(profile.frames):
    name = protocol.lr_frame_name(index)
    with open(protocol.file_path(directory, name), 'wb') as f:
      f.write(_png_bytes(profile.lr_height, profile.lr_width))
    entries.append(
        protocol.manifest_entry(directory, name, protocol.KIND_LR_FRAME)
    )
  manifest = protocol.build_manifest(
      profile, k, 0, {'numpy': '0', 'pillow': '0'}, entries
  )
  protocol.write_manifest(directory, manifest)
  return manifest


class ProtocolTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.dir = directory.name

  def path(self, name: str) -> str:
    return os.path.join(self.dir, name)

  def rewrite_manifest(self, manifest: dict[str, Any]) -> None:
    with open(self.path(protocol.MANIFEST_NAME), 'w', encoding='utf-8') as f:
      json.dump(manifest, f)


class ProfileTest(unittest.TestCase):

  def test_preset_table(self):
    self.assertEqual(
        {
            't5_720p': (5, 360, 640, 720, 1280),
            't5_512': (5, 256, 256, 512, 512),
            't9_720p': (9, 360, 640, 720, 1280),
            't9_512': (9, 256, 256, 512, 512),
        },
        {
            name: (p.frames, p.lr_height, p.lr_width, p.height, p.width)
            for name, p in protocol.PROFILES.items()
        },
    )
    self.assertEqual(('t5_720p', 't5_512'), protocol.FORMAL_PROFILES)
    for profile in protocol.PROFILES.values():
      protocol.validate_profile(profile)
      self.assertEqual(2, profile.scale)

  def test_constants_of_the_model(self):
    self.assertEqual('seedvr2-3b', protocol.MODEL)
    self.assertEqual(1, protocol.FORMAL_STEPS)
    self.assertEqual(8, protocol.VAE_SPATIAL)
    self.assertEqual(4, protocol.VAE_TEMPORAL)
    self.assertEqual(16, protocol.LATENT_CHANNELS)
    self.assertEqual(16, protocol.SIZE_MULTIPLE)
    self.assertEqual(8, protocol.DEFAULT_K)
    self.assertEqual(0.9152, protocol.LATENT_SCALE)
    self.assertEqual(2.0, protocol.DEGENERATE_STD)
    self.assertEqual('inputs_manifest.json', protocol.MANIFEST_NAME)

  def test_make_profile_names_presets_and_custom_sizes(self):
    self.assertEqual(
        protocol.PROFILES['t5_512'],
        protocol.make_profile(5, 256, 256, 512, 512),
    )
    self.assertEqual(_TINY, protocol.make_profile(5, 16, 16, 32, 32))
    self.assertEqual('t1_64x48', protocol.make_profile(1, 64, 48, 64, 48).name)
    self.assertEqual(
        'mine', protocol.make_profile(9, 8, 8, 32, 32, name='mine').name
    )

  def test_each_rejection_names_its_field(self):
    cases = [
        ('frames', (4, 16, 16, 32, 32)),
        ('frames', (0, 16, 16, 32, 32)),
        ('frames', (6, 16, 16, 32, 32)),
        ('height', (5, 15, 16, 30, 32)),
        ('height', (5, 0, 16, 0, 32)),
        ('width', (5, 16, 12, 32, 24)),
        ('lr_height', (5, 10, 16, 32, 32)),
        ('lr_height', (5, 4, 4, 32, 32)),  # factor 8
        ('lr_width', (5, 16, 8, 32, 32)),  # 2x in height, 4x in width
        ('lr_width', (5, 16, 16, 32, 48)),
    ]
    for field, numbers in cases:
      with self.subTest(numbers=numbers):
        with self.assertRaisesRegex(ValueError, f'profile {field} is'):
          protocol.make_profile(*numbers)

  def test_rejects_values_that_are_not_integers(self):
    bad_frames: Any = 5.0
    with self.assertRaisesRegex(ValueError, 'profile frames is'):
      protocol.make_profile(bad_frames, 16, 16, 32, 32)
    with self.assertRaisesRegex(ValueError, 'profile width is'):
      protocol.make_profile(5, 16, 16, 32, True)
    with self.assertRaisesRegex(ValueError, 'profile name'):
      protocol.make_profile(5, 16, 16, 32, 32, name='T5 big')

  def test_dict_round_trip(self):
    obj = protocol.profile_to_dict(_TINY)
    self.assertEqual(
        {
            'name': 't5_32x32',
            'frames': 5,
            'lr_height': 16,
            'lr_width': 16,
            'height': 32,
            'width': 32,
        },
        obj,
    )
    self.assertEqual(_TINY, protocol.profile_from_dict(obj))
    del obj['lr_width']
    with self.assertRaisesRegex(ValueError, r"lacks \['lr_width'\]"):
      protocol.profile_from_dict(obj)
    with self.assertRaisesRegex(ValueError, 'expected an object'):
      protocol.profile_from_dict([5])

  def test_latent_shape(self):
    self.assertEqual((16, 2, 4, 4), protocol.latent_shape(_TINY))
    self.assertEqual(
        (16, 2, 90, 160), protocol.latent_shape(protocol.PROFILES['t5_720p'])
    )
    self.assertEqual(
        (16, 3, 64, 64), protocol.latent_shape(protocol.PROFILES['t9_512'])
    )
    self.assertEqual(
        (16, 1, 8, 6),
        protocol.latent_shape(protocol.make_profile(1, 64, 48, 64, 48)),
    )

  def test_input_files_of_a_profile(self):
    specs = {spec.file: spec for spec in protocol.input_files(_TINY, 3)}
    self.assertEqual(
        {
            'reference_u8.npy': ('reference', '|u1', (5, 32, 32, 3)),
            'lr_u8.npy': ('lr', '|u1', (5, 16, 16, 3)),
            'input_u8.npy': ('input_u8', '|u1', (5, 32, 32, 3)),
            'input_f32.npy': ('input_f32', '<f4', (1, 3, 5, 32, 32)),
            'dit_noise_f32.npy': ('dit_noise', '<f4', (3, 16, 2, 4, 4)),
            'vae_eps_f32.npy': ('vae_eps', '<f4', (3, 16, 2, 4, 4)),
        },
        {name: (s.kind, s.descr, s.shape) for name, s in specs.items()},
    )
    self.assertEqual('lr/frame_0007.png', protocol.lr_frame_name(7))


class ScheduleTest(unittest.TestCase):

  def test_formal_schedule(self):
    schedule = protocol.build_schedule(2, 5)
    self.assertEqual(7, len(schedule))
    self.assertEqual(
        ['warmup'] * 2 + ['timed'] * 5, [clip.kind for clip in schedule]
    )
    for index, clip in enumerate(schedule):
      self.assertEqual(
          (index, index, index), (clip.index, clip.seed, clip.noise_slice)
      )

  def test_single_timed_clip(self):
    self.assertEqual(
        [protocol.ClipRequest(index=0, kind='timed', seed=0, noise_slice=0)],
        protocol.build_schedule(0, 1),
    )

  def test_rejects_bad_counts(self):
    with self.assertRaisesRegex(ValueError, 'num_warmup'):
      protocol.build_schedule(-1, 5)
    with self.assertRaisesRegex(ValueError, 'num_timed'):
      protocol.build_schedule(2, 0)


class NpyHeaderTest(ProtocolTestCase):

  def _write_raw(self, name: str, version: tuple[int, int], text: str) -> str:
    encoded = text.encode('utf-8' if version == (3, 0) else 'latin1')
    length = struct.pack('<H' if version == (1, 0) else '<I', len(encoded))
    path = self.path(name)
    with open(path, 'wb') as f:
      f.write(b'\x93NUMPY' + bytes(version) + length + encoded + b'\x00' * 6)
    return path

  def test_parses_versions_1_2_and_3(self):
    text = "{'descr': '|u1', 'fortran_order': False, 'shape': (2, 3), }\n"
    for version in ((1, 0), (2, 0), (3, 0)):
      with self.subTest(version=version):
        header = protocol.read_npy_header(
            self._write_raw('a.npy', version, text)
        )
        self.assertEqual(version, header.version)
        self.assertEqual('|u1', header.descr)
        self.assertFalse(header.fortran_order)
        self.assertEqual((2, 3), header.shape)
        self.assertEqual(
            8 + (2 if version == (1, 0) else 4) + len(text), header.data_offset
        )

  def test_rejects_non_npy_and_unknown_version(self):
    with open(self.path('a.npy'), 'wb') as f:
      f.write(b'not a numpy file')
    with self.assertRaisesRegex(ValueError, 'bad magic'):
      protocol.read_npy_header(self.path('a.npy'))
    path = self._write_raw('b.npy', (4, 0), '{}')
    with self.assertRaisesRegex(ValueError, 'unsupported .npy version'):
      protocol.read_npy_header(path)

  def test_rejects_malformed_dictionaries(self):
    cases = [
        ('malformed', "{'descr': "),
        ('unexpected .npy header keys', "{'descr': '|u1'}"),
        (
            'unexpected .npy header values',
            "{'descr': '|u1', 'fortran_order': False, 'shape': (True, 2)}",
        ),
        (
            'unexpected .npy header values',
            "{'descr': '|u1', 'fortran_order': False, 'shape': (-1,)}",
        ),
        (
            'unexpected .npy header values',
            "{'descr': '|u1', 'fortran_order': 0, 'shape': (1,)}",
        ),
    ]
    for message, text in cases:
      with self.subTest(text=text):
        with self.assertRaisesRegex(ValueError, message):
          protocol.read_npy_header(self._write_raw('a.npy', (1, 0), text))

  def test_rejects_truncated_header(self):
    with open(self.path('a.npy'), 'wb') as f:
      f.write(b'\x93NUMPY\x01\x00' + struct.pack('<H', 100) + b'{')
    with self.assertRaisesRegex(ValueError, 'truncated .npy header'):
      protocol.read_npy_header(self.path('a.npy'))

  def test_header_bytes_are_the_ones_numpy_save_writes(self):
    # Captured from numpy.save of np.zeros((2, 3), '<f4') and of a 1-D array.
    self.assertEqual(
        b"\x93NUMPY\x01\x00v\x00{'descr': '<f4', 'fortran_order': False,"
        b" 'shape': (2, 3), }"
        + b' ' * 58
        + b'\n',
        protocol.npy_header('<f4', (2, 3)),
    )
    header = protocol.npy_header('|u1', (7,))
    self.assertIn(b"'shape': (7,), }", header)
    self.assertEqual(0, len(header) % 64)
    self.assertEqual(b'\n', header[-1:])


class NpyRoundTripTest(ProtocolTestCase):

  def test_u8_round_trip(self):
    payload = bytes(range(24))
    protocol.write_npy(self.path('a.npy'), '|u1', (2, 3, 4), payload)
    header = protocol.check_npy_file(self.path('a.npy'), '|u1', (2, 3, 4))
    self.assertEqual((1, 0), header.version)
    self.assertEqual(0, header.data_offset % 64)
    self.assertEqual(
        payload[12:], protocol.read_npy_slice(self.path('a.npy'), header, 1)
    )
    with open(self.path('a.npy'), 'rb') as f:
      self.assertEqual(payload, f.read()[header.data_offset :])

  def test_f32_round_trip_from_chunks(self):
    values = [0.0, -1.0, 0.5, 3.25, 1e-3, 7.0]
    chunks = [struct.pack('<3f', *values[:3]), struct.pack('<3f', *values[3:])]
    protocol.write_npy(self.path('a.npy'), '<f4', (3, 2), iter(chunks))
    header = protocol.check_npy_file(self.path('a.npy'), '<f4', [3, 2])
    self.assertEqual(
        struct.pack('<2f', 0.5, 3.25),
        protocol.read_npy_slice(self.path('a.npy'), header, 1),
    )

  def test_write_rejects_wrong_size_and_leaves_no_file(self):
    with self.assertRaisesRegex(ValueError, 'got 5 payload bytes'):
      protocol.write_npy(self.path('a.npy'), '|u1', (2, 3), bytes(5))
    self.assertEqual([], os.listdir(self.dir))

  def test_write_rejects_other_dtypes(self):
    with self.assertRaisesRegex(ValueError, "dtype '<f8'"):
      protocol.write_npy(self.path('a.npy'), '<f8', (1,), bytes(8))
    self.assertEqual([], os.listdir(self.dir))

  def test_check_names_the_wrong_property(self):
    path = self.path('a.npy')
    protocol.write_npy(path, '<f4', (2, 3), bytes(24))
    with self.assertRaisesRegex(ValueError, "a.npy: dtype is '<f4'"):
      protocol.check_npy_file(path, '|u1', (2, 3))
    with self.assertRaisesRegex(ValueError, r'a.npy: shape is \[2, 3\]'):
      protocol.check_npy_file(path, '<f4', (3, 2))
    with open(path, 'r+b') as f:
      f.truncate(os.path.getsize(path) - 1)
    with self.assertRaisesRegex(ValueError, 'a.npy: payload size is 23 bytes'):
      protocol.check_npy_file(path, '<f4', (2, 3))

  def test_check_rejects_fortran_order(self):
    text = "{'descr': '|u1', 'fortran_order': True, 'shape': (2,), }\n"
    with open(self.path('a.npy'), 'wb') as f:
      f.write(
          b'\x93NUMPY\x01\x00'
          + struct.pack('<H', len(text))
          + text.encode()
          + bytes(2)
      )
    with self.assertRaisesRegex(ValueError, 'fortran_order is True'):
      protocol.check_npy_file(self.path('a.npy'), '|u1', (2,))

  def test_read_slice_rejects_out_of_range_and_truncation(self):
    path = self.path('a.npy')
    protocol.write_npy(path, '|u1', (2, 3), bytes(6))
    header = protocol.read_npy_header(path)
    for k in (-1, 2):
      with self.assertRaisesRegex(ValueError, f'slice {k} is out of range'):
        protocol.read_npy_slice(path, header, k)
    with open(path, 'r+b') as f:
      f.truncate(os.path.getsize(path) - 1)
    with self.assertRaisesRegex(ValueError, 'truncated payload in slice 1'):
      protocol.read_npy_slice(path, header, 1)

  def test_u8_pixel_stats(self):
    path = self.path('a.npy')
    protocol.write_npy(path, '|u1', (2, 2), bytes([0, 10, 20, 250]))
    stats = protocol.u8_pixel_stats(path)
    self.assertEqual(70.0, stats['mean'])
    self.assertAlmostEqual(
        math.sqrt((70**2 + 60**2 + 50**2 + 180**2) / 4), stats['std'], places=9
    )
    self.assertEqual(
        (0, 250, True), (stats['min'], stats['max'], stats['finite'])
    )
    protocol.write_npy(path, '|u1', (5,), bytes([7] * 5))
    self.assertEqual(
        {'mean': 7.0, 'std': 0.0, 'min': 7, 'max': 7, 'finite': True},
        protocol.u8_pixel_stats(path),
    )

  def test_u8_pixel_stats_rejects_other_files(self):
    path = self.path('a.npy')
    protocol.write_npy(path, '<f4', (1,), bytes(4))
    with self.assertRaisesRegex(ValueError, "dtype is '<f4'"):
      protocol.u8_pixel_stats(path)
    protocol.write_npy(path, '|u1', (4,), bytes(4))
    with open(path, 'r+b') as f:
      f.truncate(os.path.getsize(path) - 1)
    with self.assertRaisesRegex(ValueError, 'payload size is 3 bytes'):
      protocol.u8_pixel_stats(path)

  def test_png_size(self):
    path = self.path('a.png')
    with open(path, 'wb') as f:
      f.write(_png_bytes(6, 9))
    self.assertEqual((6, 9), protocol.png_size(path))
    with open(path, 'wb') as f:
      f.write(b'GIF89a' + bytes(40))
    with self.assertRaisesRegex(ValueError, 'not a PNG file'):
      protocol.png_size(path)
    grey = bytearray(_png_bytes(6, 9))
    grey[25] = 0  # Colour type: greyscale.
    with open(path, 'wb') as f:
      f.write(grey)
    with self.assertRaisesRegex(ValueError, 'expected 8-bit RGB'):
      protocol.png_size(path)

  def test_sha256_file(self):
    with open(self.path('a.bin'), 'wb') as f:
      f.write(b'abc')
    self.assertEqual(
        hashlib.sha256(b'abc').hexdigest(),
        protocol.sha256_file(self.path('a.bin')),
    )


class ManifestTest(ProtocolTestCase):

  def test_manifest_fields(self):
    manifest = _write_inputs(self.dir)
    self.assertEqual(
        [
            'content_id',
            'content_seed',
            'files',
            'generator',
            'generator_version',
            'k',
            'normalization',
            'profile',
            'schema',
            'tools',
        ],
        sorted(manifest),
    )
    self.assertEqual('v2v-inputs/1', manifest['schema'])
    self.assertEqual('make_video_inputs', manifest['generator'])
    self.assertEqual(1, manifest['generator_version'])
    self.assertEqual('f32 = u8 / 127.5 - 1.0', manifest['normalization'])
    self.assertEqual(protocol.profile_to_dict(_TINY), manifest['profile'])
    files = [entry['file'] for entry in manifest['files']]
    self.assertEqual(sorted(files), files)
    self.assert_len(files, 6 + _TINY.frames)
    for entry in manifest['files']:
      self.assertEqual(
          ['bytes', 'dtype', 'file', 'kind', 'sha256', 'shape'], sorted(entry)
      )
    frame = manifest['files'][files.index('lr/frame_0000.png')]
    self.assertEqual(('png', [16, 16, 3]), (frame['dtype'], frame['shape']))

  def assert_len(self, container, expected):
    self.assertEqual(expected, len(container))

  def test_content_id_is_the_sha256_of_the_sorted_file_hash_pairs(self):
    entries = [
        {'file': 'b.npy', 'sha256': '22'},
        {'file': 'a.npy', 'sha256': '11'},
    ]
    self.assertEqual(
        hashlib.sha256(b'[["a.npy","11"],["b.npy","22"]]').hexdigest(),
        protocol.content_id(entries),
    )
    self.assertEqual(
        protocol.content_id(entries), protocol.content_id(reversed(entries))
    )

  def test_identical_content_gives_identical_manifest_bytes(self):
    other = tempfile.TemporaryDirectory()
    self.addCleanup(other.cleanup)
    _write_inputs(self.dir)
    _write_inputs(other.name)
    with open(self.path(protocol.MANIFEST_NAME), 'rb') as f:
      first = f.read()
    with open(os.path.join(other.name, protocol.MANIFEST_NAME), 'rb') as f:
      second = f.read()
    self.assertEqual(first, second)
    self.assertNotIn(self.dir.encode(), first)
    self.assertTrue(first.endswith(b'}\n'))

  def test_intact_directory_verifies(self):
    written = _write_inputs(self.dir)
    self.assertEqual(written, protocol.verify_inputs(self.dir))
    self.assertEqual(written, protocol.read_manifest(self.dir))

  def test_missing_manifest_and_wrong_schema_fail(self):
    with self.assertRaisesRegex(ValueError, 'no inputs manifest'):
      protocol.verify_inputs(self.dir)
    manifest = _write_inputs(self.dir)
    manifest['schema'] = 't2i-latents/1'
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(ValueError, 'not a v2v-inputs/1 manifest'):
      protocol.verify_inputs(self.dir)
    with open(self.path(protocol.MANIFEST_NAME), 'w', encoding='utf-8') as f:
      f.write('{')
    with self.assertRaisesRegex(ValueError, 'not valid JSON'):
      protocol.verify_inputs(self.dir)

  def test_manifest_rejects_non_strict_json_and_bad_content_seed(self):
    manifest = _write_inputs(self.dir)
    base = json.dumps(manifest)
    for literal in ('NaN', 'Infinity', '-Infinity', '1e999'):
      with self.subTest(literal=literal):
        tampered = base.replace(
            '"content_seed": 0', f'"content_seed": {literal}'
        )
        self.assertNotEqual(base, tampered)
        with open(
            self.path(protocol.MANIFEST_NAME), 'w', encoding='utf-8'
        ) as f:
          f.write(tampered)
        with self.assertRaisesRegex(
            ValueError, r'inputs_manifest\.json: not valid JSON'
        ):
          protocol.verify_inputs(self.dir)
    for bad in (-1, True, 0.5, '0', None):
      with self.subTest(content_seed=bad):
        copy = dict(manifest)
        copy['content_seed'] = bad
        self.rewrite_manifest(copy)
        with self.assertRaisesRegex(
            ValueError, r'inputs_manifest\.json: content_seed'
        ):
          protocol.verify_inputs(self.dir)
    missing = dict(manifest)
    del missing['content_seed']
    self.rewrite_manifest(missing)
    with self.assertRaisesRegex(
        ValueError, r'inputs_manifest\.json: content_seed'
    ):
      protocol.verify_inputs(self.dir)

  def test_missing_file_fails(self):
    _write_inputs(self.dir)
    os.remove(self.path('dit_noise_f32.npy'))
    with self.assertRaisesRegex(
        ValueError, r'dit_noise_f32\.npy: listed in the manifest but missing'
    ):
      protocol.verify_inputs(self.dir)

  def test_missing_frame_png_fails(self):
    _write_inputs(self.dir)
    os.remove(protocol.file_path(self.dir, 'lr/frame_0003.png'))
    with self.assertRaisesRegex(ValueError, r'frame_0003\.png: listed'):
      protocol.verify_inputs(self.dir)

  def test_wrong_dtype_fails(self):
    _write_inputs(self.dir)
    spec = protocol.input_files(_TINY, _K)[2]  # input_u8.npy
    size = _element_count(spec.shape) // 4
    protocol.write_npy(
        self.path(spec.file), '<f4', spec.shape[:-1] + (3,), bytes(size * 16)
    )
    with self.assertRaisesRegex(ValueError, r"input_u8\.npy: dtype is '<f4'"):
      protocol.verify_inputs(self.dir)

  def test_wrong_shape_fails(self):
    _write_inputs(self.dir)
    protocol.write_npy(
        self.path('lr_u8.npy'), '|u1', (5, 16, 3, 16), bytes(5 * 16 * 16 * 3)
    )
    with self.assertRaisesRegex(
        ValueError, r'lr_u8\.npy: shape is \[5, 16, 3, 16\]'
    ):
      protocol.verify_inputs(self.dir)

  def test_truncated_payload_fails(self):
    _write_inputs(self.dir)
    path = self.path('input_f32.npy')
    with open(path, 'r+b') as f:
      f.truncate(os.path.getsize(path) - 4)
    with self.assertRaisesRegex(
        ValueError, r'input_f32\.npy: payload size is \d+ bytes'
    ):
      protocol.verify_inputs(self.dir)

  def test_flipped_byte_fails(self):
    _write_inputs(self.dir)
    path = self.path('input_f32.npy')
    with open(path, 'r+b') as f:
      f.seek(os.path.getsize(path) - 9)
      byte = f.read(1)
      f.seek(-1, os.SEEK_CUR)
      f.write(bytes([byte[0] ^ 0x40]))
    with self.assertRaisesRegex(
        ValueError, r'input_f32\.npy: sha256 [0-9a-f]{64} differs'
    ):
      protocol.verify_inputs(self.dir)

  def test_flipped_byte_in_a_frame_png_fails(self):
    _write_inputs(self.dir)
    path = protocol.file_path(self.dir, 'lr/frame_0001.png')
    with open(path, 'r+b') as f:
      f.seek(-13, os.SEEK_END)
      f.write(b'\xff')
    with self.assertRaisesRegex(ValueError, r'frame_0001\.png: sha256'):
      protocol.verify_inputs(self.dir)

  def test_entry_missing_a_key_fails(self):
    for key in ('kind', 'dtype', 'shape', 'bytes', 'sha256'):
      with self.subTest(key=key):
        manifest = _write_inputs(self.dir)
        entry = [e for e in manifest['files'] if e['file'] == 'lr_u8.npy'][0]
        del entry[key]
        self.rewrite_manifest(manifest)
        with self.assertRaisesRegex(
            ValueError, rf"the entry of lr_u8\.npy lacks \['{key}'\]"
        ):
          protocol.verify_inputs(self.dir)

  def test_entry_with_values_of_the_wrong_type_fails(self):
    for key, value in (
        ('kind', 5),
        ('dtype', None),
        ('shape', '5x16'),
        ('shape', [5, -1]),
        ('bytes', True),
        ('sha256', 12),
    ):
      with self.subTest(key=key, value=value):
        manifest = _write_inputs(self.dir)
        entry = [e for e in manifest['files'] if e['file'] == 'lr_u8.npy'][0]
        entry[key] = value
        self.rewrite_manifest(manifest)
        with self.assertRaisesRegex(
            ValueError,
            r'entry of lr_u8\.npy has values of the wrong type for'
            rf" \['{key}'\]",
        ):
          protocol.verify_inputs(self.dir)

  def test_entries_that_are_not_objects_or_repeat_fail(self):
    manifest = _write_inputs(self.dir)
    manifest['files'].append('lr_u8.npy')
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(ValueError, r'entry \d+ of "files"'):
      protocol.verify_inputs(self.dir)
    manifest = _write_inputs(self.dir)
    manifest['files'].append(dict(manifest['files'][0]))
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(ValueError, 'more than one entry for'):
      protocol.verify_inputs(self.dir)

  def test_unlisted_array_file_fails(self):
    manifest = _write_inputs(self.dir)
    manifest['files'] = [
        e for e in manifest['files'] if e['file'] != 'vae_eps_f32.npy'
    ]
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(ValueError, r'no entry for vae_eps_f32\.npy'):
      protocol.verify_inputs(self.dir)

  def test_profile_and_shape_mismatch_fails(self):
    # The files are those of T=5, 32x32; the manifest claims T=9.
    manifest = _write_inputs(self.dir)
    manifest['profile']['frames'] = 9
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(
        ValueError,
        r'the entry of reference_u8\.npy has shape \[5, 32, 32, 3\], the'
        r' profile t5_32x32 with k 2 needs \[9, 32, 32, 3\]',
    ):
      protocol.verify_inputs(self.dir)

  def test_k_and_noise_shape_mismatch_fails(self):
    manifest = _write_inputs(self.dir)
    manifest['k'] = 3
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(
        ValueError, r'entry of dit_noise_f32\.npy has shape \[2, 16, 2, 4, 4\]'
    ):
      protocol.verify_inputs(self.dir)

  def test_entry_dtype_that_is_not_the_profiles_fails(self):
    manifest = _write_inputs(self.dir)
    entry = [e for e in manifest['files'] if e['file'] == 'input_f32.npy'][0]
    entry['dtype'] = '<f8'
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(
        ValueError, r"entry of input_f32\.npy has dtype '<f8'"
    ):
      protocol.verify_inputs(self.dir)

  def test_invalid_profile_or_k_fails(self):
    manifest = _write_inputs(self.dir)
    manifest['profile']['frames'] = 6
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(ValueError, 'profile frames is 6'):
      protocol.verify_inputs(self.dir)
    manifest = _write_inputs(self.dir)
    manifest['k'] = 0
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(ValueError, 'k is 0'):
      protocol.verify_inputs(self.dir)

  def test_wrong_bytes_field_fails(self):
    manifest = _write_inputs(self.dir)
    entry = [e for e in manifest['files'] if e['file'] == 'lr_u8.npy'][0]
    entry['bytes'] += 1
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(
        ValueError, r'lr_u8\.npy: \d+ bytes, the manifest says \d+'
    ):
      protocol.verify_inputs(self.dir)

  def test_wrong_content_id_fails(self):
    manifest = _write_inputs(self.dir)
    manifest['content_id'] = '0' * 64
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(ValueError, 'content_id 0{64} is not the one'):
      protocol.verify_inputs(self.dir)

  def test_frame_png_of_another_size_fails(self):
    manifest = _write_inputs(self.dir)
    entry = [e for e in manifest['files'] if e['file'] == 'lr/frame_0000.png'][
        0
    ]
    entry['shape'] = [8, 8, 3]
    self.rewrite_manifest(manifest)
    with self.assertRaisesRegex(
        ValueError, r'frame_0000\.png: shape is \[16, 16, 3\]'
    ):
      protocol.verify_inputs(self.dir)


class ConfigIdTest(unittest.TestCase):

  def test_documented_form(self):
    self.assertEqual(
        'torch-eager-seedvr2-3b-t5_512-unnamed-none',
        protocol.config_id(
            'torch', 'eager', None, 'seedvr2-3b', 't5_512', 'unnamed', 'none'
        ),
    )
    self.assertEqual(
        'litert-npu-seedvr2-3b-t5_720p-ea-cold',
        protocol.config_id(
            'litert', 'npu', '', 'seedvr2-3b', 't5_720p', 'ea', 'cold'
        ),
    )
    self.assertEqual(
        'torch-eager-bf16-seedvr2-3b-t5_32x32-ea_2.14-warm',
        protocol.config_id(
            'torch',
            'eager',
            'bf16',
            'seedvr2-3b',
            't5_32x32',
            'ea_2.14',
            'warm',
        ),
    )

  def test_rejects_other_characters_and_empty_parts(self):
    good = ['torch', 'eager', 'v', 'seedvr2-3b', 't5_512', 'ea', 'none']
    names = [
        'backend',
        'mode',
        'variant',
        'model',
        'profile_name',
        'env_name',
        'cache_state',
    ]
    for position, name in enumerate(names):
      for bad in ('Eager', 'a b', 'a/b', 'é'):
        with self.subTest(name=name, bad=bad):
          arguments = list(good)
          arguments[position] = bad
          with self.assertRaisesRegex(ValueError, name):
            protocol.config_id(*arguments)
      if name != 'variant':
        arguments = list(good)
        arguments[position] = ''
        with self.subTest(name=name, bad=''):
          with self.assertRaisesRegex(ValueError, name):
            protocol.config_id(*arguments)

  def test_rejects_unknown_cache_state(self):
    with self.assertRaisesRegex(ValueError, "cache_state 'hot'"):
      protocol.config_id(
          'torch', 'eager', None, 'seedvr2-3b', 't5_512', 'ea', 'hot'
      )

  def test_strip_titles(self):
    self.assertEqual(
        'PyTorch Eager',
        protocol.strip_title({'backend': 'torch', 'mode': 'eager'}),
    )
    self.assertEqual(
        'LiteRT TRT-RTX',
        protocol.strip_title(
            {'backend': 'litert', 'mode': 'npu', 'variant': 'int8'}
        ),
    )
    self.assertEqual(
        'torch compile',
        protocol.strip_title(
            {'backend': 'torch', 'mode': 'compile', 'variant': None}
        ),
    )
    self.assertEqual(
        'torch compile bf16',
        protocol.strip_title(
            {'backend': 'torch', 'mode': 'compile', 'variant': 'bf16'}
        ),
    )


def _timing(**changes: Any) -> dict[str, Any]:
  timing = {
      'frames': 5,
      'height': 32,
      'width': 32,
      'steps': 1,
      'seed': 3,
      'init_ms': 1500.0,
      'vae_encode_ms': 40.0,
      'dit_ms': 60.5,
      'vae_decode_ms': 20,
      'total_ms': 120.5,
  }
  timing.update(changes)
  return timing


class MarkerLineTest(unittest.TestCase):

  def test_parses_a_timing_line(self):
    line = 'OMNI_V2V_TIMING ' + json.dumps(_timing())
    self.assertEqual(
        _timing(), protocol.parse_marker_line(line, protocol.TIMING_MARKER)
    )
    self.assertIsNone(protocol.parse_marker_line(line, protocol.CONFIG_MARKER))

  def test_marker_behind_a_log_prefix(self):
    line = 'I0000 12:00:00.1 runner.cc:42] OMNI_V2V_TIMING\t{"seed": 1}\r\n'
    self.assertEqual(
        {'seed': 1}, protocol.parse_marker_line(line, protocol.TIMING_MARKER)
    )

  def test_marker_must_be_a_word_of_its_own(self):
    for line in (
        'OMNI_V2V_TIMING_ENABLED=1',
        'export OMNI_V2V_TIMING=1 {"seed": 1}',
        'xOMNI_V2V_TIMING {"seed": 1}',
        '--flag=OMNI_V2V_TIMING {"seed": 1}',
        'nothing here',
        '',
    ):
      with self.subTest(line=line):
        self.assertIsNone(
            protocol.parse_marker_line(line, protocol.TIMING_MARKER)
        )
        self.assertIsNone(protocol.MARKER_PATTERN.search(line))

  def test_first_marker_decides(self):
    line = 'OMNI_V2V_CONFIG {"note": "OMNI_V2V_TIMING {}"}'
    self.assertIsNone(protocol.parse_marker_line(line, protocol.TIMING_MARKER))
    self.assertEqual(
        {'note': 'OMNI_V2V_TIMING {}'},
        protocol.parse_marker_line(line, protocol.CONFIG_MARKER),
    )

  def test_payload_must_be_a_json_object(self):
    for payload in ('[1, 2]', '5', '"text"', 'null', '{"a": 1', '', 'x=1'):
      with self.subTest(payload=payload):
        with self.assertRaisesRegex(ValueError, 'OMNI_V2V_TIMING line'):
          protocol.parse_marker_line(
              'OMNI_V2V_TIMING ' + payload, protocol.TIMING_MARKER
          )

  def test_payload_must_not_hold_numbers_json_does_not_have(self):
    # Python's parser would read these; a result with them cannot be
    # written as strict JSON.
    for payload in (
        '{"peak_rss_mb": NaN}',
        '{"budget": Infinity}',
        '{"budget": -Infinity}',
        '{"nested": {"values": [1.0, NaN]}}',
        '{"total_ms": 1e999}',
        '{"total_ms": -1e999}',
    ):
      with self.subTest(payload=payload):
        for marker in (protocol.TIMING_MARKER, protocol.CONFIG_MARKER):
          with self.assertRaisesRegex(ValueError, 'payload that is not JSON'):
            protocol.parse_marker_line(f'{marker} {payload}', marker)
    self.assertEqual(
        {'total_ms': 1e300, 'name': 'NaN', 'n': -0.0},
        protocol.parse_marker_line(
            'OMNI_V2V_TIMING {"total_ms": 1e300, "name": "NaN", "n": -0.0}',
            protocol.TIMING_MARKER,
        ),
    )

  def test_graph_marker_has_its_own_pattern(self):
    line = 'W0000 OMNI_NPU_GRAPH {"name": "dit", "fully_accelerated": true}'
    self.assertIsNone(protocol.MARKER_PATTERN.search(line))
    self.assertEqual(
        {'name': 'dit', 'fully_accelerated': True},
        protocol.parse_marker_line(
            line, protocol.GRAPH_MARKER, protocol.GRAPH_PATTERN
        ),
    )


class ValidateTimingTest(unittest.TestCase):

  def test_required_keys(self):
    self.assertEqual(
        (
            'frames',
            'height',
            'width',
            'steps',
            'seed',
            'init_ms',
            'vae_encode_ms',
            'dit_ms',
            'vae_decode_ms',
            'total_ms',
        ),
        protocol.TIMING_REQUIRED_KEYS,
    )
    self.assertEqual(
        {'num_frames': 'frames', 'denoise_ms': 'dit_ms'},
        dict(protocol.TIMING_ALIASES),
    )

  def test_valid_object_has_no_findings(self):
    self.assertEqual([], protocol.validate_timing(_timing(), _TINY, 1, 3))

  def test_unknown_keys_are_kept_and_are_not_findings(self):
    obj = _timing(postprocess_ms=3.0, note='x')
    self.assertEqual([], protocol.validate_timing(obj, _TINY, 1, 3))
    timing, extra, findings = protocol.canonical_timing(obj, 1)
    self.assertEqual(_timing(), timing)
    self.assertEqual({'postprocess_ms': 3.0, 'note': 'x'}, extra)
    self.assertEqual([], findings)

  def test_each_missing_key_is_a_finding(self):
    for key in protocol.TIMING_REQUIRED_KEYS:
      with self.subTest(key=key):
        obj = _timing()
        del obj[key]
        self.assertEqual(
            [f'missing key {key}'], protocol.validate_timing(obj, _TINY, 1, 3)
        )
    self.assertEqual(
        [f'missing key {key}' for key in protocol.TIMING_REQUIRED_KEYS],
        protocol.validate_timing({}, _TINY, 1, 3),
    )

  def test_mismatching_integers(self):
    for key, value, expected in (
        ('frames', 9, 5),
        ('height', 64, 32),
        ('width', 16, 32),
        ('steps', 2, 1),
        ('seed', 4, 3),
    ):
      with self.subTest(key=key):
        self.assertEqual(
            [f'{key} is {value}, expected {expected}'],
            protocol.validate_timing(_timing(**{key: value}), _TINY, 1, 3),
        )

  def test_values_that_are_not_integers(self):
    for key in protocol.TIMING_INT_KEYS:
      for value in (5.0, '5', True, None):
        with self.subTest(key=key, value=value):
          self.assertEqual(
              [f'{key} is {value!r}, expected an integer'],
              protocol.validate_timing(_timing(**{key: value}), _TINY, 1, 3),
          )

  def test_durations_must_be_finite_and_not_negative(self):
    for key in protocol.TIMING_DURATION_KEYS:
      for value in (-0.5, float('nan'), float('inf'), '12', None, True, [1.0]):
        with self.subTest(key=key, value=value):
          self.assertEqual(
              [f'{key} is {value!r}, expected a finite number >= 0'],
              protocol.validate_timing(_timing(**{key: value}), _TINY, 1, 3),
          )
    self.assertEqual(
        [],
        protocol.validate_timing(_timing(init_ms=0, dit_ms=0.0), _TINY, 1, 3),
    )

  def test_total_may_exceed_the_stages_but_not_fall_short(self):
    # 40.0 + 60.5 + 20 = 120.5.
    for total in (120.5, 120.495, 120.49, 500.0):
      with self.subTest(total=total):
        self.assertEqual(
            [],
            protocol.validate_timing(_timing(total_ms=total), _TINY, 1, 3),
        )
    self.assertEqual(
        ['total_ms is 120.4, less than the sum of its stages 120.5'],
        protocol.validate_timing(_timing(total_ms=120.4), _TINY, 1, 3),
    )
    self.assertEqual(
        ['total_ms is 0, less than the sum of its stages 120.5'],
        protocol.validate_timing(_timing(total_ms=0), _TINY, 1, 3),
    )
    # An invalid duration is reported as such, not as a short total.
    self.assertEqual(
        ['dit_ms is -1, expected a finite number >= 0'],
        protocol.validate_timing(_timing(dit_ms=-1), _TINY, 1, 3),
    )

  def test_aliases_stand_in_for_their_keys(self):
    obj = _timing(num_frames=5, denoise_ms=60.5)
    del obj['frames']
    del obj['dit_ms']
    self.assertEqual([], protocol.validate_timing(obj, _TINY, 1, 3))
    timing, extra, findings = protocol.canonical_timing(obj, 1)
    self.assertEqual(_timing(), timing)
    self.assertEqual({}, extra)
    self.assertEqual([], findings)

  def test_alias_that_disagrees_with_its_key(self):
    self.assertEqual(
        ['num_frames is 9 but frames is also reported as 5'],
        protocol.validate_timing(_timing(num_frames=9), _TINY, 1, 3),
    )
    self.assertEqual(
        [],
        protocol.validate_timing(
            _timing(num_frames=5, denoise_ms=60.505), _TINY, 1, 3
        ),
    )
    self.assertEqual(
        ['denoise_ms is 60.52 but dit_ms is also reported as 60.5'],
        protocol.validate_timing(_timing(denoise_ms=60.52), _TINY, 1, 3),
    )

  def test_alias_agreement_rejects_booleans_and_non_int_counts(self):
    for changes, fragment in (
        ({'frames': 1, 'num_frames': True}, 'num_frames is True'),
        ({'frames': 1, 'num_frames': 1.005}, 'num_frames is 1.005'),
        ({'frames': 5, 'num_frames': 5.0}, 'num_frames is 5.0'),
        ({'dit_ms': 1.0, 'denoise_ms': True}, 'denoise_ms is True'),
        ({'dit_ms': True, 'denoise_ms': 1.0}, 'denoise_ms is 1.0'),
    ):
      with self.subTest(changes=changes):
        findings = protocol.validate_timing(_timing(**changes), _TINY, 1, 3)
        self.assertTrue(
            any(fragment in finding for finding in findings), findings
        )

  def test_step_list_stands_in_for_dit_ms(self):
    obj = _timing(denoise_step_ms=[30.25, 30.25])
    del obj['dit_ms']
    self.assertEqual([], protocol.validate_timing(obj, _TINY, 2, 3)[1:])
    timing, extra, findings = protocol.canonical_timing(obj, 2)
    self.assertEqual(60.5, timing['dit_ms'])
    self.assertEqual({'denoise_step_ms': [30.25, 30.25]}, extra)
    self.assertEqual([], findings)
    obj['steps'] = 2
    self.assertEqual([], protocol.validate_timing(obj, _TINY, 2, 3))

  def test_step_list_must_agree_with_dit_ms(self):
    self.assertEqual(
        [],
        protocol.validate_timing(
            _timing(denoise_step_ms=[60.495]), _TINY, 1, 3
        ),
    )
    self.assertEqual(
        ['dit_ms is 60.5 but denoise_step_ms sums to 60.0'],
        protocol.validate_timing(_timing(denoise_step_ms=[60.0]), _TINY, 1, 3),
    )

  def test_malformed_step_lists(self):
    self.assertEqual(
        ['denoise_step_ms is not a list'],
        protocol.validate_timing(_timing(denoise_step_ms=60.5), _TINY, 1, 3),
    )
    self.assertEqual(
        ['denoise_step_ms has 2 entries, expected 1'],
        protocol.validate_timing(
            _timing(denoise_step_ms=[30.0, 30.5]), _TINY, 1, 3
        ),
    )
    self.assertEqual(
        ['denoise_step_ms[0] is -1, expected a finite number >= 0'],
        protocol.validate_timing(_timing(denoise_step_ms=[-1]), _TINY, 1, 3),
    )
    obj = _timing(denoise_step_ms=[True])
    del obj['dit_ms']
    self.assertEqual(
        [
            'denoise_step_ms[0] is True, expected a finite number >= 0',
            'missing key dit_ms',
        ],
        protocol.validate_timing(obj, _TINY, 1, 3),
    )


def _runner_values(**changes: Any) -> dict[str, Any]:
  values = {
      'model_name': 'seedvr2',
      'model_path': '/m/model.bin',
      'backend': 'npu',
      'dispatch_dir': '/m/dispatch',
      'cache_dir': '/c',
      'inputs_dir': '/in',
      'input_f32': '/in/input_f32.npy',
      'input_u8': '/in/input_u8.npy',
      'lr_u8': '/in/lr_u8.npy',
      'dit_noise': '/in/dit_noise_f32.npy',
      'vae_eps': '/in/vae_eps_f32.npy',
      'vae_posterior': 'sample',
      'frames': 5,
      'height': 720,
      'width': 1280,
      'lr_height': 360,
      'lr_width': 640,
      'steps': 1,
      'num_clips': 7,
      'num_warmup': 2,
      'num_timed': 5,
      'out_dir': '/out',
  }
  values.update(changes)
  return values


class RunnerProfileTest(ProtocolTestCase):

  def _profile_file(self, obj: Any) -> str:
    path = self.path('profile.json')
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(obj, f)
    return path

  def test_default_command_line(self):
    arguments, output = protocol.expand_runner_profile(
        protocol.DEFAULT_RUNNER_PROFILE, _runner_values()
    )
    self.assertEqual('/out/outputs/clip.npy', output)
    self.assertEqual(
        [
            '--model_name=seedvr2',
            '--model_path=/m/model.bin',
            '--backend=npu',
            '--litert_dispatch_lib_dir=/m/dispatch',
            '--cache_dir=/c',
            '--input_video_path=/in/input_f32.npy',
            '--init_noise_path=/in/dit_noise_f32.npy',
            '--vae_posterior=sample',
            '--vae_eps_path=/in/vae_eps_f32.npy',
            '--num_frames=5',
            '--height=720',
            '--width=1280',
            '--steps=1',
            '--seed=0',
            '--num_videos=7',
            '--output_path=/out/outputs/clip.npy',
        ],
        arguments,
    )

  def test_optional_arguments_are_left_out_without_a_value(self):
    arguments, _ = protocol.expand_runner_profile(
        protocol.DEFAULT_RUNNER_PROFILE,
        _runner_values(dispatch_dir=None, vae_eps=None, vae_posterior='mode'),
    )
    self.assertFalse(
        [a for a in arguments if 'dispatch' in a or 'vae_eps' in a]
    )
    self.assertIn('--vae_posterior=mode', arguments)
    self.assertEqual(14, len(arguments))

  def test_required_value_that_is_none_or_absent_fails(self):
    with self.assertRaisesRegex(ValueError, r"refers to \['model_path'\]"):
      protocol.expand_runner_profile(
          protocol.DEFAULT_RUNNER_PROFILE, _runner_values(model_path=None)
      )
    values = _runner_values()
    del values['frames']
    with self.assertRaisesRegex(ValueError, r"placeholders \['frames'\]"):
      protocol.expand_runner_profile(protocol.DEFAULT_RUNNER_PROFILE, values)

  def test_custom_profile_file(self):
    path = self._profile_file({
        'argv': ['run', '--in', '{input_u8}', '-n{num_clips}', '--o={output}'],
        'output': '{out_dir}/outputs/video_{frames}f.npy',
    })
    profile = protocol.load_runner_profile(path)
    arguments, output = protocol.expand_runner_profile(
        profile, _runner_values()
    )
    self.assertEqual('/out/outputs/video_5f.npy', output)
    self.assertEqual(
        ['run', '--in', '/in/input_u8.npy', '-n7', '--o=' + output], arguments
    )

  def test_profile_file_without_output_uses_the_default(self):
    profile = protocol.load_runner_profile(
        self._profile_file({'argv': ['--o={output}']})
    )
    self.assertEqual(protocol.DEFAULT_RUNNER_OUTPUT, profile.output)

  def test_bad_profile_files_name_the_file_and_the_problem(self):
    cases = [
        ('not an object with an "argv" list', ['--a']),
        ('not an object with an "argv" list', {'argv': '--a'}),
        ('not an object with an "argv" list', {'output': 'x'}),
        (r"unknown keys \['env'\]", {'argv': ['--a'], 'env': {}}),
        ('"argv" is empty', {'argv': []}),
        (r'"argv"\[1\] is 5, expected a string', {'argv': ['--a', 5]}),
        (
            r'unknown placeholder \{model\}',
            {'argv': ['--model={model}']},
        ),
        (r'unknown placeholder \{\}', {'argv': ['--model={}']}),
        (r'unknown placeholder \{0\}', {'argv': ['--model={0}']}),
        (
            r'unknown placeholder \{frames\}',
            {'argv': ['--frames={frames:03d}']},
        ),
        ('is malformed', {'argv': ['--model={model_name']}),
        ('"output" is 5, expected a string', {'argv': ['--a'], 'output': 5}),
        (
            '"output" refers to {output}',
            {'argv': ['--a'], 'output': '{output}.npy'},
        ),
    ]
    for message, obj in cases:
      with self.subTest(obj=obj):
        with self.assertRaisesRegex(ValueError, r'profile\.json: .*' + message):
          protocol.load_runner_profile(self._profile_file(obj))

  def test_unreadable_profile_files(self):
    with self.assertRaisesRegex(ValueError, 'cannot be read'):
      protocol.load_runner_profile(self.path('absent.json'))
    with open(self.path('profile.json'), 'w', encoding='utf-8') as f:
      f.write('{"argv": [')
    with self.assertRaisesRegex(ValueError, 'not valid JSON'):
      protocol.load_runner_profile(self.path('profile.json'))
    for literal in ('NaN', 'Infinity', '-Infinity', '1e999'):
      with self.subTest(literal=literal):
        with open(self.path('profile.json'), 'w', encoding='utf-8') as f:
          f.write('{"argv": ["--a"], "extra": ' + literal + '}')
        with self.assertRaisesRegex(
            ValueError, r'profile\.json: not valid JSON'
        ):
          protocol.load_runner_profile(self.path('profile.json'))

  def test_literal_braces_can_be_escaped(self):
    profile = protocol.RunnerProfile(
        argv=('--json={{"n": {num_clips}}}',), output='{out_dir}/clip.npy'
    )
    arguments, _ = protocol.expand_runner_profile(profile, _runner_values())
    self.assertEqual(['--json={"n": 7}'], arguments)

  def test_clip_output_paths(self):
    self.assertEqual(
        ['/o/clip.npy'], protocol.clip_output_paths('/o/clip.npy', 1)
    )
    self.assertEqual(
        ['/o/clip_000.npy', '/o/clip_001.npy', '/o/clip_002.npy'],
        protocol.clip_output_paths('/o/clip.npy', 3),
    )
    self.assertEqual(
        '/o.d/clip_011', protocol.clip_output_paths('/o.d/clip', 12)[-1]
    )


def _summary(**changes: Any) -> dict[str, Any]:
  summary = {
      'n_frames': 10,
      'n_identical_frames': 0,
      'psnr_db': {'median': 30.0, 'min': 25.0, 'mean': 31.0},
      'ssim': {'median': 0.90, 'min': 0.80, 'mean': 0.9},
      'temporal_ssim': {'median': 0.80, 'min': 0.5},
  }
  summary.update(changes)
  return summary


class ParityLevelTest(unittest.TestCase):

  def test_thresholds(self):
    self.assertEqual(0.30, protocol.MISMATCH_SSIM)
    self.assertEqual(30.0, protocol.STRICT_MEDIAN_PSNR_DB)
    self.assertEqual(0.90, protocol.STRICT_MEDIAN_SSIM)
    self.assertEqual(0.80, protocol.STRICT_MIN_SSIM)
    self.assertEqual(0.80, protocol.STRICT_MEDIAN_TEMPORAL_SSIM)

  def test_identical(self):
    self.assertEqual(
        'identical',
        protocol.parity_level(
            _summary(
                n_identical_frames=10,
                psnr_db=None,
                ssim={'median': 1.0, 'min': 1.0, 'mean': 1.0},
            )
        ),
    )

  def test_strict_at_each_boundary(self):
    self.assertEqual('strict', protocol.parity_level(_summary()))
    self.assertEqual(
        'strict', protocol.parity_level(_summary(n_identical_frames=9))
    )

  def test_loose_just_below_each_strict_boundary(self):
    for changes in (
        {'psnr_db': {'median': 29.999, 'min': 25.0, 'mean': 31.0}},
        {'ssim': {'median': 0.8999, 'min': 0.80, 'mean': 0.9}},
        {'ssim': {'median': 0.90, 'min': 0.7999, 'mean': 0.9}},
        {'temporal_ssim': {'median': 0.7999, 'min': 0.5}},
        {'ssim': {'median': 0.30, 'min': 0.1, 'mean': 0.3}},
    ):
      with self.subTest(changes=changes):
        self.assertEqual('loose', protocol.parity_level(_summary(**changes)))

  def test_mismatch_below_the_ssim_floor(self):
    self.assertEqual(
        'mismatch',
        protocol.parity_level(
            _summary(ssim={'median': 0.2999, 'min': 0.1, 'mean': 0.3})
        ),
    )
    self.assertEqual(
        'mismatch',
        protocol.parity_level(
            _summary(
                ssim={'median': 0.0, 'min': 0.0, 'mean': 0.0},
                psnr_db={'median': 99.0, 'min': 99.0, 'mean': 99.0},
            )
        ),
    )

  def test_single_frame_clips_have_no_temporal_condition(self):
    self.assertEqual(
        'strict', protocol.parity_level(_summary(temporal_ssim=None))
    )
    self.assertEqual(
        'strict',
        protocol.parity_level(
            _summary(temporal_ssim={'median': None, 'min': None})
        ),
    )


if __name__ == '__main__':
  unittest.main()
