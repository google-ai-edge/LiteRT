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

import array
import hashlib
import json
import os
import struct
import tempfile
import unittest

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_CONTRACT_PROMPTS_SHA256 = (
    '7f710af807ae6162511b18a1dd16da370cd3d5a92f21d42ad0f4188328e3181d'
)
_VALID_PROMPT_LINES = tuple(f'Prompt number {word}' for word in 'abcdefgh')


def _npy_bytes(
    version: tuple[int, int],
    descr: str,
    fortran_order: bool,
    shape: tuple[int, ...],
    payload: bytes,
    pad_to: int = 64,
) -> bytes:
  """Builds a .npy file by hand, independent of the module under test."""
  dictionary = (
      f"{{'descr': '{descr}', 'fortran_order': {fortran_order},"
      f" 'shape': {shape!r}, }}"
  )
  length_format = '<H' if version == (1, 0) else '<I'
  preamble = 6 + 2 + struct.calcsize(length_format)
  padding = -(preamble + len(dictionary) + 1) % pad_to
  encoding = 'utf-8' if version == (3, 0) else 'latin1'
  text = (dictionary + ' ' * padding + '\n').encode(encoding)
  return (
      b'\x93NUMPY'
      + bytes(version)
      + struct.pack(length_format, len(text))
      + text
      + payload
  )


def _float32_payload(count: int) -> bytes:
  return struct.pack(f'<{count}f', *range(count))


class T2iProtocolTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def write(self, name: str, content: bytes) -> str:
    path = os.path.join(self.tmp, name)
    with open(path, 'wb') as f:
      f.write(content)
    return path


class PromptsTest(T2iProtocolTestCase):

  def test_package_prompts_match_the_contract(self):
    path = os.path.join(_PACKAGE_DIR, 'prompts.txt')
    prompts = t2i_protocol.load_prompts(path)
    self.assertEqual(8, len(prompts))
    with open(path, 'rb') as f:
      digest = hashlib.sha256(f.read()).hexdigest()
    self.assertEqual(_CONTRACT_PROMPTS_SHA256, digest)
    self.assertEqual(_CONTRACT_PROMPTS_SHA256, t2i_protocol.PROMPTS_SHA256)
    self.assertEqual(_CONTRACT_PROMPTS_SHA256, t2i_protocol.sha256_file(path))
    self.assertIn('OPEN DAILY', prompts[2])

  def test_valid_file_loads_in_line_order(self):
    content = ('\n'.join(_VALID_PROMPT_LINES) + '\n').encode('ascii')
    prompts = t2i_protocol.load_prompts(self.write('p.txt', content))
    self.assertEqual(list(_VALID_PROMPT_LINES), prompts)

  def _assert_rejected(self, content: bytes, message_regex: str):
    path = self.write('bad.txt', content)
    with self.assertRaisesRegex(ValueError, message_regex):
      t2i_protocol.load_prompts(path)

  def _lines_with(self, index: int, replacement: str) -> list[str]:
    lines = list(_VALID_PROMPT_LINES)
    lines[index] = replacement
    return lines

  def test_rejects_non_ascii(self):
    lines = self._lines_with(3, 'A caf\u00e9 at night')
    self._assert_rejected(
        ('\n'.join(lines) + '\n').encode('utf-8'), r'line 4: non-ASCII'
    )

  def test_rejects_double_quote(self):
    lines = self._lines_with(1, 'A sign that reads "OPEN"')
    self._assert_rejected(
        ('\n'.join(lines) + '\n').encode('ascii'), r'line 2: character \'"\''
    )

  def test_rejects_empty_line(self):
    lines = self._lines_with(5, '')
    self._assert_rejected(
        ('\n'.join(lines) + '\n').encode('ascii'), r'line 6: empty line'
    )

  def test_rejects_trailing_space(self):
    lines = self._lines_with(0, 'A red fox ')
    self._assert_rejected(
        ('\n'.join(lines) + '\n').encode('ascii'),
        r'line 1: leading or trailing space',
    )

  def test_rejects_crlf(self):
    self._assert_rejected(
        ('\r\n'.join(_VALID_PROMPT_LINES) + '\r\n').encode('ascii'),
        r'line 1: carriage return',
    )

  def test_rejects_missing_final_newline(self):
    self._assert_rejected(
        '\n'.join(_VALID_PROMPT_LINES).encode('ascii'),
        r'line 8: the file does not end with a newline',
    )

  def test_rejects_seven_lines(self):
    self._assert_rejected(
        ('\n'.join(_VALID_PROMPT_LINES[:7]) + '\n').encode('ascii'),
        r'expected 8 prompts, found 7',
    )


class ScheduleTest(unittest.TestCase):

  def test_formal_schedule(self):
    schedule = t2i_protocol.build_schedule(2, 10)
    self.assertEqual(12, len(schedule))
    for index, request in enumerate(schedule):
      self.assertEqual(index, request.index)
      self.assertEqual(index, request.seed)
      self.assertEqual(index, request.latent_slice)
      self.assertEqual(index % 8, request.prompt_index)
      self.assertEqual('warmup' if index < 2 else 'timed', request.kind)

  def test_single_timed_image(self):
    schedule = t2i_protocol.build_schedule(0, 1)
    self.assertEqual(
        [
            t2i_protocol.ImageRequest(
                index=0, kind='timed', seed=0, prompt_index=0, latent_slice=0
            )
        ],
        schedule,
    )

  def test_rejects_bad_counts(self):
    with self.assertRaisesRegex(ValueError, 'num_warmup'):
      t2i_protocol.build_schedule(-1, 1)
    with self.assertRaisesRegex(ValueError, 'num_timed'):
      t2i_protocol.build_schedule(2, 0)

  def test_latent_grid(self):
    self.assertEqual((16, 16), t2i_protocol.latent_grid(256, 256))
    self.assertEqual((32, 64), t2i_protocol.latent_grid(512, 1024))
    for height, width in ((0, 256), (250, 256), (256, -16), (256, 8)):
      with self.assertRaisesRegex(ValueError, 'multiple of 16'):
        t2i_protocol.latent_grid(height, width)

  def test_file_names(self):
    self.assertEqual(
        'init_latents_h256_w256_k16.npy',
        t2i_protocol.latents_filename(256, 256, 16),
    )
    self.assertEqual(
        'init_latents_h1024_w1024_k16.npy',
        t2i_protocol.latents_filename(1024, 1024, 16),
    )
    self.assertEqual(
        'pattern_h512_w512_k16.npy', t2i_protocol.pattern_filename(512, 512, 16)
    )


class NpyHeaderTest(T2iProtocolTestCase):

  def test_parses_versions_1_2_and_3(self):
    payload = _float32_payload(6)
    for version, pad_to in (((1, 0), 64), ((2, 0), 64), ((3, 0), 16)):
      with self.subTest(version=version):
        content = _npy_bytes(version, '<f4', False, (1, 2, 3), payload, pad_to)
        path = self.write(f'v{version[0]}.npy', content)
        header = t2i_protocol.read_npy_header(path)
        self.assertEqual(version, header.version)
        self.assertEqual('<f4', header.descr)
        self.assertFalse(header.fortran_order)
        self.assertEqual((1, 2, 3), header.shape)
        self.assertEqual(len(content) - len(payload), header.data_offset)
        self.assertEqual(payload, content[header.data_offset :])

  def test_version_2_offset_differs_from_version_1(self):
    # The length field is 2 bytes in 1.0 and 4 bytes in 2.0; unpadded headers
    # make the difference visible in the offset.
    v1 = _npy_bytes((1, 0), '<f4', False, (2,), b'', pad_to=1)
    v2 = _npy_bytes((2, 0), '<f4', False, (2,), b'', pad_to=1)
    self.assertEqual(
        len(v1), t2i_protocol.read_npy_header(self.write('a', v1)).data_offset
    )
    self.assertEqual(
        len(v1) + 2,
        t2i_protocol.read_npy_header(self.write('b', v2)).data_offset,
    )

  def test_rejects_non_npy_and_unknown_version(self):
    with self.assertRaisesRegex(ValueError, 'bad magic'):
      t2i_protocol.read_npy_header(self.write('x.npy', b'PK\x03\x04' * 8))
    content = _npy_bytes((1, 0), '<f4', False, (1,), b'')
    content = content[:6] + bytes((4, 0)) + content[8:]
    with self.assertRaisesRegex(ValueError, 'unsupported .npy version'):
      t2i_protocol.read_npy_header(self.write('y.npy', content))

  def test_rejects_bool_and_negative_dimensions(self):
    for shape_text in ('(True, 128, 2, 2)', '(2, -1)', "(2, '3')", '[2, 3]'):
      with self.subTest(shape=shape_text):
        dictionary = (
            "{'descr': '<f4', 'fortran_order': False,"
            f" 'shape': {shape_text}, }}\n"
        ).encode('latin1')
        content = (
            b'\x93NUMPY\x01\x00'
            + struct.pack('<H', len(dictionary))
            + dictionary
        )
        with self.assertRaisesRegex(
            ValueError, 'unexpected .npy header values'
        ):
          t2i_protocol.read_npy_header(self.write('bad.npy', content))

  def test_rejects_truncated_header(self):
    content = _npy_bytes((1, 0), '<f4', False, (1, 2, 3), b'')
    with self.assertRaisesRegex(ValueError, 'truncated'):
      t2i_protocol.read_npy_header(self.write('t.npy', content[:20]))


class CheckLatentsFileTest(T2iProtocolTestCase):

  def _latents(
      self,
      name='ok.npy',
      descr='<f4',
      fortran_order=False,
      shape=(3, 128, 2, 4),
      payload_bytes=None,
  ) -> str:
    count = 1
    for dimension in shape:
      count *= dimension
    size = count * 4 if payload_bytes is None else payload_bytes
    return self.write(
        name, _npy_bytes((1, 0), descr, fortran_order, shape, bytes(size))
    )

  def test_accepts_matching_file(self):
    header = t2i_protocol.check_latents_file(self._latents(), 32, 64, 3)
    self.assertEqual((3, 128, 2, 4), header.shape)

  def test_rejects_float64(self):
    path = self._latents(descr='<f8', payload_bytes=3 * 128 * 2 * 4 * 8)
    with self.assertRaisesRegex(ValueError, r"descr is '<f8'"):
      t2i_protocol.check_latents_file(path, 32, 64, 3)

  def test_rejects_big_endian(self):
    with self.assertRaisesRegex(ValueError, r"descr is '>f4'"):
      t2i_protocol.check_latents_file(self._latents(descr='>f4'), 32, 64, 3)

  def test_rejects_fortran_order(self):
    with self.assertRaisesRegex(ValueError, 'fortran_order is True'):
      t2i_protocol.check_latents_file(
          self._latents(fortran_order=True), 32, 64, 3
      )

  def test_rejects_rank_3(self):
    with self.assertRaisesRegex(ValueError, 'rank is 3'):
      t2i_protocol.check_latents_file(
          self._latents(shape=(3, 8, 128)), 32, 64, 3
      )

  def test_rejects_64_channels(self):
    with self.assertRaisesRegex(ValueError, 'channel count is 64'):
      t2i_protocol.check_latents_file(
          self._latents(shape=(3, 64, 2, 4)), 32, 64, 3
      )

  def test_rejects_grid_of_another_resolution(self):
    with self.assertRaisesRegex(ValueError, r'grid size is \(2, 4\)'):
      t2i_protocol.check_latents_file(self._latents(), 64, 64, 3)

  def test_rejects_too_few_slices(self):
    with self.assertRaisesRegex(ValueError, 'K is 3 slices, but 4 are needed'):
      t2i_protocol.check_latents_file(self._latents(), 32, 64, 4)

  def test_rejects_truncated_payload(self):
    path = self._latents(payload_bytes=3 * 128 * 2 * 4 * 4 - 1)
    with self.assertRaisesRegex(ValueError, 'payload size is 12287 bytes'):
      t2i_protocol.check_latents_file(path, 32, 64, 3)


class NpyRoundTripTest(T2iProtocolTestCase):

  def test_write_then_read(self):
    shape = (3, 2, 5)
    values = [index * 0.25 - 3.0 for index in range(30)]
    path = os.path.join(self.tmp, 'round.npy')
    t2i_protocol.write_npy_f4(path, shape, iter(values))
    header = t2i_protocol.read_npy_header(path)
    self.assertEqual((1, 0), header.version)
    self.assertEqual('<f4', header.descr)
    self.assertFalse(header.fortran_order)
    self.assertEqual(shape, header.shape)
    self.assertEqual(0, header.data_offset % 64)
    self.assertEqual(header.data_offset + 30 * 4, os.path.getsize(path))
    for k in range(3):
      self.assertEqual(
          array.array('f', values[k * 10 : (k + 1) * 10]),
          t2i_protocol.read_npy_f4_slice(path, header, k),
      )
    with open(path, 'rb') as f:
      f.seek(header.data_offset)
      self.assertEqual(struct.pack('<30f', *values), f.read())

  def test_write_rejects_wrong_count_and_leaves_no_file(self):
    path = os.path.join(self.tmp, 'short.npy')
    with self.assertRaisesRegex(ValueError, 'got 5 values'):
      t2i_protocol.write_npy_f4(path, (2, 3), [0.0] * 5)
    self.assertEqual([], os.listdir(self.tmp))

  def test_read_slice_rejects_out_of_range(self):
    path = os.path.join(self.tmp, 'two.npy')
    t2i_protocol.write_npy_f4(path, (2, 3), [0.0] * 6)
    header = t2i_protocol.read_npy_header(path)
    with self.assertRaisesRegex(ValueError, 'slice 2 is out of range'):
      t2i_protocol.read_npy_f4_slice(path, header, 2)


class ConfigIdTest(unittest.TestCase):

  def test_documented_form(self):
    self.assertEqual(
        'torch-eager-flux2-klein-4b-256x256-t256-ga-none',
        t2i_protocol.config_id(
            'torch',
            'eager',
            None,
            'flux2-klein-4b',
            256,
            256,
            256,
            'ga',
            'none',
        ),
    )
    self.assertEqual(
        'torch-trt_demo-enginecache-flux2-klein-4b-1024x1024-t512-ga17-warm',
        t2i_protocol.config_id(
            'torch',
            'trt_demo',
            'enginecache',
            'flux2-klein-4b',
            1024,
            1024,
            512,
            'ga17',
            'warm',
        ),
    )

  def test_rejects_other_characters(self):
    valid = dict(
        backend='litert',
        mode='npu',
        variant='v1.2',
        model='flux2-klein',
        env_name='ga',
        cache_state='cold',
    )

    def build(texts: dict[str, str]) -> str:
      return t2i_protocol.config_id(
          texts['backend'],
          texts['mode'],
          texts['variant'],
          texts['model'],
          512,
          512,
          512,
          texts['env_name'],
          texts['cache_state'],
      )

    self.assertEqual(
        'litert-npu-v1.2-flux2-klein-512x512-t512-ga-cold', build(valid)
    )
    for key, value in (
        ('backend', 'Torch'),
        ('mode', 'trt demo'),
        ('variant', 'a/b'),
        ('model', 'flux2:klein'),
        ('env_name', 'g\u00e4'),
        ('env_name', ''),
        ('cache_state', 'cold\n'),
    ):
      with self.subTest(key=key, value=value):
        with self.assertRaisesRegex(ValueError, key):
          build({**valid, key: value})


class ManifestTest(T2iProtocolTestCase):

  def _write_directory(self) -> list[str]:
    names = []
    for height, k in ((32, 2), (64, 3)):
      name = t2i_protocol.latents_filename(height, height, k)
      grid = height // 16
      count = k * 128 * grid * grid
      t2i_protocol.write_npy_f4(
          os.path.join(self.tmp, name), (k, 128, grid, grid), range(count)
      )
      names.append(name)
    entries = [
        t2i_protocol.manifest_entry(self.tmp, name, 'pattern', height, height)
        for name, height in zip(names, (32, 64))
    ]
    t2i_protocol.write_manifest(self.tmp, entries, {'generator': 'test'})
    return names

  def test_intact_directory_verifies(self):
    names = self._write_directory()
    for name in names:
      entry = t2i_protocol.verify_manifest(self.tmp, name)
      with open(os.path.join(self.tmp, name), 'rb') as f:
        content = f.read()
      self.assertEqual(hashlib.sha256(content).hexdigest(), entry['sha256'])
      self.assertEqual(len(content), entry['bytes'])
    manifest = t2i_protocol.read_manifest(self.tmp)
    self.assertEqual('t2i-latents/1', manifest['schema'])
    self.assertEqual('test', manifest['generator'])
    self.assertEqual(sorted(names), [e['file'] for e in manifest['files']])

  def test_flipped_byte_fails(self):
    names = self._write_directory()
    path = os.path.join(self.tmp, names[0])
    with open(path, 'r+b') as f:
      f.seek(os.path.getsize(path) - 5)
      byte = f.read(1)
      f.seek(-1, os.SEEK_CUR)
      f.write(bytes((byte[0] ^ 0x01,)))
    with self.assertRaisesRegex(ValueError, 'sha256 .* differs'):
      t2i_protocol.verify_manifest(self.tmp, names[0])
    t2i_protocol.verify_manifest(self.tmp, names[1])

  def _rewrite_manifest(self, change) -> None:
    path = os.path.join(self.tmp, t2i_protocol.MANIFEST_NAME)
    with open(path, encoding='utf-8') as f:
      manifest = json.load(f)
    change(manifest)
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(manifest, f)

  def test_manifest_entries_that_are_not_objects_fail(self):
    names = self._write_directory()
    for bad_entry in (
        123,
        'name.npy',
        None,
        [],
        {'kind': 'random'},
        {'file': 7},
    ):
      with self.subTest(bad_entry=bad_entry):
        self._rewrite_manifest(
            lambda manifest, bad_entry=bad_entry: manifest['files'].append(
                bad_entry
            )
        )
        with self.assertRaisesRegex(
            ValueError, 'entry 2 of "files" is not an object'
        ):
          t2i_protocol.read_manifest(self.tmp)
        with self.assertRaisesRegex(ValueError, 'entry 2 of "files"'):
          t2i_protocol.verify_manifest(self.tmp, names[0])
        self._rewrite_manifest(lambda manifest: manifest['files'].pop())

  def test_manifest_entry_with_values_of_the_wrong_type_fails(self):
    names = self._write_directory()
    original = {}
    for key, value in (
        ('height', '32'),
        ('width', None),
        ('k', True),
        ('bytes', 1.5),
        ('shape', '2x128x2x2'),
        ('sha256', 12),
    ):
      with self.subTest(key=key):

        def corrupt(manifest, key=key, value=value):
          entry = manifest['files'][0]
          original[key] = entry[key]
          entry[key] = value

        def restore(manifest, key=key):
          manifest['files'][0][key] = original[key]

        self._rewrite_manifest(corrupt)
        with self.assertRaisesRegex(
            ValueError, rf"values of the wrong type for \['{key}'\]"
        ):
          t2i_protocol.verify_manifest(self.tmp, sorted(names)[0])
        self._rewrite_manifest(restore)
    t2i_protocol.verify_manifest(self.tmp, sorted(names)[0])

  def test_unlisted_file_and_missing_manifest_fail(self):
    self._write_directory()
    with self.assertRaisesRegex(ValueError, '0 entries for other.npy'):
      t2i_protocol.verify_manifest(self.tmp, 'other.npy')
    os.remove(os.path.join(self.tmp, t2i_protocol.MANIFEST_NAME))
    with self.assertRaisesRegex(ValueError, 'no latent manifest'):
      t2i_protocol.read_manifest(self.tmp)


if __name__ == '__main__':
  unittest.main()
