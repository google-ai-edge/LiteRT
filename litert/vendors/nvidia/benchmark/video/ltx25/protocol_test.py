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
from typing import Any
import unittest
import wave
import zlib

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_CONTRACT_PROMPTS_SHA256 = (
    '239466d8bb4f63c6ac26347c066c1ba544b694cd8cb2eb0594ceacc3c510bc64'
)
_VALID_PROMPT_LINES = (
    'Prompt number one.',
    'Prompt number two.',
    'Prompt number three.',
    'Prompt number four.',
)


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


def _png_bytes(width: int, height: int) -> bytes:
  """Builds a minimal valid RGB PNG file using the standard library."""

  def chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return (
        struct.pack('>I', len(data))
        + body
        + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)
    )

  ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  raw = b''.join(b'\x00' + bytes(width * 3) for _ in range(height))
  return (
      b'\x89PNG\r\n\x1a\n'
      + chunk(b'IHDR', ihdr)
      + chunk(b'IDAT', zlib.compress(raw))
      + chunk(b'IEND', b'')
  )


def _write_wav(
    path: str,
    sample_rate: int = 48000,
    channels: int = 2,
    sample_width: int = 2,
    num_frames: int = 16,
) -> None:
  with wave.open(path, 'wb') as wf:
    wf.setnchannels(channels)
    wf.setsampwidth(sample_width)
    wf.setframerate(sample_rate)
    wf.writeframes(bytes(num_frames * channels * sample_width))


def _compressed_wav_bytes() -> bytes:
  """Builds a RIFF/WAVE header with audio format != 1 (compressed)."""
  data_chunk = b'data' + struct.pack('<I', 8) + bytes(8)
  # Format tag 3 (IEEE float / non-PCM) instead of 1 (PCM).
  fmt_body = struct.pack('<HHIIHH', 3, 2, 48000, 48000 * 4, 4, 16)
  fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt_body)) + fmt_body
  body = b'WAVE' + fmt_chunk + data_chunk
  return b'RIFF' + struct.pack('<I', len(body)) + body


def _valid_timing(
    profile: protocol.Profile | None = None,
    pipeline: str = 'one_stage',
    steps: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
  prof = profile or protocol.PRESETS['f25_512x768']
  return {
      'schema_version': 0,
      'model': protocol.MODEL,
      'pipeline': pipeline,
      'backend': 'npu',
      'width': prof.width,
      'height': prof.height,
      'num_frames': prof.frames,
      'fps': prof.fps,
      'audio_sample_rate': 48000,
      'steps': steps,
      'seed': seed,
      'prompt_tokens': 1024,
      'init_ms': 1200.0,
      'stage1_load_ms': 100.0,
      'text_encode_ms': 200.0,
      'stage1_unload_ms': 50.0,
      'stage2_load_ms': 300.0,
      'denoise_step_ms': [100.0] * steps,
      'denoise_ms': 100.0 * steps,
      'upscale_ms': 0.0,
      'stage2_unload_ms': 50.0,
      'stage3_load_ms': 80.0,
      'video_vae_decode_ms': 150.0,
      'audio_vae_decode_ms': 25.0,
      'stage3_unload_ms': 20.0,
      'total_ms': 100.0 * steps + 975.0,
      'write_ms': 40.0,
      'peak_vram_mb': 14200.0,
  }


class ProtocolTestCase(unittest.TestCase):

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


class PromptsTest(ProtocolTestCase):

  def test_package_prompts_match_the_contract(self):
    path = os.path.join(_PACKAGE_DIR, 'prompts.txt')
    prompts = protocol.load_prompts(path)
    self.assertEqual(4, len(prompts))
    with open(path, 'rb') as f:
      raw = f.read()
    self.assertEqual(1254, len(raw))
    digest = hashlib.sha256(raw).hexdigest()
    self.assertEqual(_CONTRACT_PROMPTS_SHA256, digest)
    self.assertEqual(_CONTRACT_PROMPTS_SHA256, protocol.PROMPTS_SHA256)
    self.assertEqual(_CONTRACT_PROMPTS_SHA256, protocol.sha256_file(path))
    self.assertIn('red fox', prompts[0])

  def test_valid_file_loads_in_line_order(self):
    content = ('\n'.join(_VALID_PROMPT_LINES) + '\n').encode('ascii')
    prompts = protocol.load_prompts(self.write('p.txt', content))
    self.assertEqual(list(_VALID_PROMPT_LINES), prompts)

  def _assert_rejected(self, content: bytes, regex: str):
    path = self.write('bad.txt', content)
    with self.assertRaisesRegex(ValueError, regex):
      protocol.load_prompts(path)

  def _lines_with(self, index: int, replacement: str) -> list[str]:
    lines = list(_VALID_PROMPT_LINES)
    lines[index] = replacement
    return lines

  def test_rejects_non_ascii(self):
    lines = self._lines_with(2, 'Caf\u00e9 street')
    self._assert_rejected(
        ('\n'.join(lines) + '\n').encode('utf-8'), r'line 3: non-ASCII'
    )

  def test_rejects_double_quote(self):
    lines = self._lines_with(1, 'Quote "hi"')
    self._assert_rejected(
        ('\n'.join(lines) + '\n').encode('ascii'), r'line 2: character \'"\''
    )

  def test_rejects_empty_line(self):
    lines = self._lines_with(3, '')
    self._assert_rejected(
        ('\n'.join(lines) + '\n').encode('ascii'), r'line 4: empty line'
    )

  def test_rejects_trailing_and_leading_space(self):
    self._assert_rejected(
        ('\n'.join(self._lines_with(0, 'A fox ')) + '\n').encode('ascii'),
        r'line 1: leading or trailing space',
    )
    self._assert_rejected(
        ('\n'.join(self._lines_with(1, ' A fox')) + '\n').encode('ascii'),
        r'line 2: leading or trailing space',
    )

  def test_rejects_crlf(self):
    self._assert_rejected(
        ('\r\n'.join(_VALID_PROMPT_LINES) + '\r\n').encode('ascii'),
        r'line 1: carriage return',
    )

  def test_rejects_missing_final_newline(self):
    self._assert_rejected(
        '\n'.join(_VALID_PROMPT_LINES).encode('ascii'),
        r'line 4: the file does not end with a newline',
    )

  def test_rejects_three_lines(self):
    self._assert_rejected(
        ('\n'.join(_VALID_PROMPT_LINES[:3]) + '\n').encode('ascii'),
        r'expected 4 prompts, found 3',
    )


class ProfileAndModeTest(unittest.TestCase):

  def test_presets_and_token_counts(self):
    expected = {
        'f121_512x768': (121, 512, 768, 24.0, 6144, 126),
        'f25_512x768': (25, 512, 768, 24.0, 1536, 26),
        'f25_384x512': (25, 384, 512, 24.0, 768, 26),
    }
    self.assertEqual(set(expected), set(protocol.PRESETS))
    for name, (f, h, w, fps, tv, ta) in expected.items():
      profile = protocol.PRESETS[name]
      protocol.validate_profile(profile)
      self.assertEqual(
          (f, h, w, fps),
          (profile.frames, profile.height, profile.width, profile.fps),
      )
      self.assertEqual(tv, protocol.video_tokens(profile))
      self.assertEqual(ta, protocol.audio_tokens(profile))

  def test_audio_tokens_uses_python_round_not_truncation(self):
    # (17 / 24.0) * 25.0 = 17.70833... -> round = 18, int = 17.
    prof = protocol.make_profile(17, 64, 64, 24.0)
    self.assertEqual(18, protocol.audio_tokens(prof))

  def test_custom_profile_names(self):
    self.assertEqual('f9_64x64', protocol.custom_profile_name(9, 64, 64, 24.0))
    self.assertEqual(
        'f25_512x768_fps30', protocol.custom_profile_name(25, 512, 768, 30.0)
    )
    self.assertEqual(
        'f25_512x768_fps23.976',
        protocol.custom_profile_name(25, 512, 768, 23.976),
    )

  def test_validate_profile_rejections(self):
    bad_bool: Any = True
    cases = (
        ('name', protocol.Profile('Bad Name', 25, 512, 768, 24.0)),
        ('frames', protocol.Profile('p', 1, 512, 768, 24.0)),
        ('frames', protocol.Profile('p', 8, 512, 768, 24.0)),
        ('frames', protocol.Profile('p', 24, 512, 768, 24.0)),
        ('frames', protocol.Profile('p', bad_bool, 512, 768, 24.0)),
        ('height', protocol.Profile('p', 25, 0, 768, 24.0)),
        ('height', protocol.Profile('p', 25, 500, 768, 24.0)),
        ('width', protocol.Profile('p', 25, 512, -64, 24.0)),
        ('width', protocol.Profile('p', 25, 512, 700, 24.0)),
        ('fps', protocol.Profile('p', 25, 512, 768, 0.0)),
        ('fps', protocol.Profile('p', 25, 512, 768, float('nan'))),
        ('fps', protocol.Profile('p', 25, 512, 768, float('inf'))),
        # frames=9, 64x64 -> Tv=8; fps=28.125 -> round(9/28.125*25)=8.
        ('video_tokens', protocol.Profile('p', 9, 64, 64, 28.125)),
        ('audio_tokens', protocol.Profile('p', 9, 64, 64, 1000.0)),
    )
    for field, prof in cases:
      with self.subTest(field=field, profile=prof):
        with self.assertRaisesRegex(ValueError, field):
          protocol.validate_profile(prof)

  def test_make_profile_rejects_bool_naming_field(self):
    with self.assertRaisesRegex(ValueError, 'frames'):
      protocol.make_profile(True, 64, 64, 24.0)
    with self.assertRaisesRegex(ValueError, 'height'):
      protocol.make_profile(9, True, 64, 24.0)
    with self.assertRaisesRegex(ValueError, 'width'):
      protocol.make_profile(9, 64, True, 24.0)

  def test_formal_steps(self):
    self.assertEqual(8, protocol.FORMAL_STEPS['one_stage'])
    self.assertEqual(11, protocol.FORMAL_STEPS['two_stage'])
    self.assertEqual('one_stage', protocol.FORMAL_PIPELINE)

  def test_torch_mode_table(self):
    self.assertEqual('eager_fp8', protocol.torch_mode('fp8-cast', 'none'))
    self.assertEqual(
        'eager_fp8mm', protocol.torch_mode('fp8-scaled-mm', 'none')
    )
    self.assertEqual('eager', protocol.torch_mode('none', 'none'))
    self.assertEqual('eager_stream', protocol.torch_mode('none', 'cpu'))
    self.assertEqual('eager_stream', protocol.torch_mode('none', 'disk'))
    self.assertEqual('eager_stream', protocol.torch_mode('fp8-cast', 'cpu'))
    with self.assertRaisesRegex(ValueError, 'quantization'):
      protocol.torch_mode('int8', 'none')
    with self.assertRaisesRegex(ValueError, 'offload'):
      protocol.torch_mode('none', 'nvme')


class ScheduleTest(unittest.TestCase):

  def test_formal_schedule(self):
    schedule = protocol.build_schedule(2, 5)
    self.assertEqual(7, len(schedule))
    self.assertEqual([0, 1, 2, 3, 0, 1, 2], [r.prompt_index for r in schedule])
    for i, req in enumerate(schedule):
      self.assertEqual(i, req.index)
      self.assertEqual(i, req.seed)
      self.assertEqual(i, req.noise_slice)
      self.assertEqual('warmup' if i < 2 else 'timed', req.kind)

  def test_single_timed_clip(self):
    schedule = protocol.build_schedule(0, 1)
    self.assertEqual(
        [
            protocol.ClipRequest(
                index=0, kind='timed', seed=0, noise_slice=0, prompt_index=0
            )
        ],
        schedule,
    )

  def test_rejects_bad_counts(self):
    with self.assertRaisesRegex(ValueError, 'num_warmup'):
      protocol.build_schedule(-1, 1)
    with self.assertRaisesRegex(ValueError, 'num_timed'):
      protocol.build_schedule(0, 0)
    with self.assertRaisesRegex(ValueError, 'num_prompts'):
      protocol.build_schedule(0, 1, num_prompts=0)


class NpyHeaderTest(ProtocolTestCase):

  def test_parses_versions_1_2_and_3(self):
    payload = _float32_payload(6)
    for version, pad_to in (((1, 0), 64), ((2, 0), 64), ((3, 0), 16)):
      with self.subTest(version=version):
        content = _npy_bytes(version, '<f4', False, (1, 2, 3), payload, pad_to)
        path = self.write(f'v{version[0]}.npy', content)
        header = protocol.read_npy_header(path)
        self.assertEqual(version, header.version)
        self.assertEqual('<f4', header.descr)
        self.assertFalse(header.fortran_order)
        self.assertEqual((1, 2, 3), header.shape)
        self.assertEqual(len(content) - len(payload), header.data_offset)
        self.assertEqual(payload, content[header.data_offset :])

  def test_version_2_offset_differs_from_version_1(self):
    v1 = _npy_bytes((1, 0), '<f4', False, (2,), b'', pad_to=1)
    v2 = _npy_bytes((2, 0), '<f4', False, (2,), b'', pad_to=1)
    self.assertEqual(
        len(v1), protocol.read_npy_header(self.write('a', v1)).data_offset
    )
    self.assertEqual(
        len(v1) + 2,
        protocol.read_npy_header(self.write('b', v2)).data_offset,
    )

  def test_rejects_non_npy_and_unknown_version(self):
    with self.assertRaisesRegex(ValueError, 'bad magic'):
      protocol.read_npy_header(self.write('x.npy', b'PK\x03\x04' * 8))
    content = _npy_bytes((1, 0), '<f4', False, (1,), b'')
    content = content[:6] + bytes((4, 0)) + content[8:]
    with self.assertRaisesRegex(ValueError, 'unsupported .npy version'):
      protocol.read_npy_header(self.write('y.npy', content))

  def test_rejects_bool_and_negative_dimensions(self):
    for shape_text in ('(True, 128)', '(2, -1)', "(2, '3')", '[2, 3]'):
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
          protocol.read_npy_header(self.write('bad.npy', content))

  def test_rejects_truncated_header(self):
    content = _npy_bytes((1, 0), '<f4', False, (1, 2, 3), b'')
    with self.assertRaisesRegex(ValueError, 'truncated'):
      protocol.read_npy_header(self.write('t.npy', content[:20]))


class CheckNpyFileTest(ProtocolTestCase):

  def _npy(
      self,
      name: str = 'ok.npy',
      descr: str = '<f4',
      fortran_order: bool = False,
      shape: tuple[int, ...] = (2, 8, 128),
      payload_bytes: int | None = None,
  ) -> str:
    count = 1
    for dim in shape:
      count *= dim
    size = count * 4 if payload_bytes is None else payload_bytes
    return self.write(
        name, _npy_bytes((1, 0), descr, fortran_order, shape, bytes(size))
    )

  def test_accepts_matching_file(self):
    hdr = protocol.check_npy_file(self._npy(), '<f4', (2, 8, 128))
    self.assertEqual((2, 8, 128), hdr.shape)

  def test_rejects_float64(self):
    path = self._npy(descr='<f8', payload_bytes=2 * 8 * 128 * 8)
    with self.assertRaisesRegex(ValueError, r"descr is '<f8'"):
      protocol.check_npy_file(path, '<f4', (2, 8, 128))

  def test_rejects_big_endian(self):
    with self.assertRaisesRegex(ValueError, r"descr is '>f4'"):
      protocol.check_npy_file(self._npy(descr='>f4'), '<f4', (2, 8, 128))

  def test_rejects_fortran_order(self):
    with self.assertRaisesRegex(ValueError, 'fortran_order is True'):
      protocol.check_npy_file(
          self._npy(fortran_order=True), '<f4', (2, 8, 128)
      )

  def test_rejects_wrong_shape(self):
    with self.assertRaisesRegex(ValueError, 'shape is'):
      protocol.check_npy_file(self._npy(shape=(2, 9, 128)), '<f4', (2, 8, 128))

  def test_rejects_truncated_and_oversized_payload(self):
    expected = 2 * 8 * 128 * 4
    short = self._npy('short.npy', payload_bytes=expected - 1)
    with self.assertRaisesRegex(ValueError, 'payload size'):
      protocol.check_npy_file(short, '<f4', (2, 8, 128))
    extra = self._npy('extra.npy', payload_bytes=expected + 1)
    with self.assertRaisesRegex(ValueError, 'payload size'):
      protocol.check_npy_file(extra, '<f4', (2, 8, 128))


class NpyRoundTripTest(ProtocolTestCase):

  def test_write_then_read(self):
    shape = (3, 2, 5)
    values = [index * 0.25 - 3.0 for index in range(30)]
    path = os.path.join(self.tmp, 'round.npy')
    protocol.write_npy_f4(path, shape, iter(values))
    header = protocol.read_npy_header(path)
    self.assertEqual((1, 0), header.version)
    self.assertEqual('<f4', header.descr)
    self.assertFalse(header.fortran_order)
    self.assertEqual(shape, header.shape)
    self.assertEqual(0, header.data_offset % 64)
    self.assertEqual(header.data_offset + 30 * 4, os.path.getsize(path))
    for k in range(3):
      self.assertEqual(
          array.array('f', values[k * 10 : (k + 1) * 10]),
          protocol.read_npy_f4_slice(path, header, k),
      )
    with open(path, 'rb') as f:
      f.seek(header.data_offset)
      self.assertEqual(struct.pack('<30f', *values), f.read())

  def test_write_u1_round_trip(self):
    path = os.path.join(self.tmp, 'u1.npy')
    protocol.write_npy(path, '|u1', (2, 2, 3), bytes(range(12)))
    hdr = protocol.check_npy_file(path, '|u1', (2, 2, 3))
    self.assertEqual((1, 0), hdr.version)
    self.assertEqual(0, hdr.data_offset % 64)

  def test_write_rejects_wrong_count_and_leaves_no_file(self):
    path = os.path.join(self.tmp, 'short.npy')
    with self.assertRaisesRegex(ValueError, 'got 5 values'):
      protocol.write_npy_f4(path, (2, 3), [0.0] * 5)
    self.assertEqual([], os.listdir(self.tmp))

  def test_read_slice_rejects_out_of_range(self):
    path = os.path.join(self.tmp, 'two.npy')
    protocol.write_npy_f4(path, (2, 3), [0.0] * 6)
    header = protocol.read_npy_header(path)
    with self.assertRaisesRegex(ValueError, 'slice 2 is out of range'):
      protocol.read_npy_f4_slice(path, header, 2)
    with self.assertRaisesRegex(ValueError, 'slice -1 is out of range'):
      protocol.read_npy_f4_slice(path, header, -1)


class ConfigIdTest(unittest.TestCase):

  def test_documented_form_and_strip_title(self):
    self.assertEqual(
        'torch-eager_fp8-ltx-2.5-distilled-f25_512x768-unnamed-none',
        protocol.config_id(
            'torch',
            'eager_fp8',
            None,
            protocol.MODEL,
            'f25_512x768',
            'unnamed',
            'none',
        ),
    )
    self.assertEqual(
        'litert-npu-int4-ltx-2.5-distilled-f121_512x768-lab-warm',
        protocol.config_id(
            'litert',
            'npu',
            'int4',
            protocol.MODEL,
            'f121_512x768',
            'lab',
            'warm',
        ),
    )
    self.assertEqual(
        'PyTorch Eager',
        protocol.strip_title({'backend': 'torch', 'mode': 'eager_fp8'}),
    )
    self.assertEqual(
        'LiteRT TRT-RTX',
        protocol.strip_title({'backend': 'litert', 'mode': 'npu'}),
    )
    self.assertEqual(
        'LiteRT TRT-RTX int4',
        protocol.strip_title(
            {'backend': 'litert', 'mode': 'npu', 'variant': 'int4'}
        ),
    )
    self.assertEqual(
        'torch compile v1',
        protocol.strip_title(
            {'backend': 'torch', 'mode': 'compile', 'variant': 'v1'}
        ),
    )

  def test_rejects_other_characters(self):
    valid = dict(
        backend='litert',
        mode='npu',
        variant='v1.2',
        model=protocol.MODEL,
        profile_name='f25_512x768',
        env_name='lab',
        cache_state='cold',
    )
    for key, label, value in (
        ('backend', 'backend', 'Torch'),
        ('mode', 'mode', 'eager fp8'),
        ('variant', 'variant', 'a/b'),
        ('model', 'model', 'ltx:2.5'),
        ('profile_name', 'profile', 'bad profile'),
        ('env_name', 'env_name', 'l\u00e4b'),
        ('env_name', 'env_name', ''),
        ('cache_state', 'cache_state', 'cold\n'),
    ):
      with self.subTest(key=key, value=value):
        params = {**valid, key: value}
        with self.assertRaisesRegex(ValueError, label):
          protocol.config_id(
              params['backend'],
              params['mode'],
              params['variant'],
              params['model'],
              params['profile_name'],
              params['env_name'],
              params['cache_state'],
          )


class ManifestTest(ProtocolTestCase):

  def _make_tiny_inputs(self, directory: str) -> protocol.Profile:
    os.makedirs(directory, exist_ok=True)
    profile = protocol.make_profile(9, 64, 64, 24.0)
    k = 2
    prompts_path = os.path.join(directory, protocol.PROMPTS_NAME)
    with open(prompts_path, 'wb') as f:
      f.write(('\n'.join(_VALID_PROMPT_LINES) + '\n').encode('ascii'))
    shapes = protocol.expected_noise_shapes(profile, k)
    for filename, shape in shapes.items():
      count = 1
      for dim in shape:
        count *= dim
      protocol.write_npy(
          os.path.join(directory, filename), '<f4', shape, bytes(count * 4)
      )
    entries = [
        protocol.manifest_entry(directory, protocol.PROMPTS_NAME, 'prompts')
    ]
    for filename in protocol.NOISE_FILES:
      entries.append(protocol.manifest_entry(directory, filename, 'noise'))
    manifest = protocol.build_manifest(profile, k, entries)
    protocol.write_manifest(directory, manifest)
    return profile

  def _fresh(self, tag: str) -> str:
    d = os.path.join(self.tmp, tag)
    self._make_tiny_inputs(d)
    return d

  def test_intact_directory_verifies(self):
    d = self._fresh('in_ok')
    manifest = protocol.verify_inputs(d)
    self.assertEqual(protocol.MANIFEST_SCHEMA, manifest['schema'])
    self.assertEqual(2, manifest['k'])

  def test_flipped_byte_and_truncated_and_missing_fail(self):
    d = self._fresh('missing')
    os.remove(os.path.join(d, protocol.VIDEO_INIT_NOISE_FILE))
    with self.assertRaisesRegex(
        ValueError, 'video_init_noise_f32.npy.*missing'
    ):
      protocol.verify_inputs(d)

    d = self._fresh('flipped')
    p = os.path.join(d, protocol.VIDEO_STEP_NOISE_FILE)
    with open(p, 'r+b') as f:
      f.seek(os.path.getsize(p) - 1)
      b = f.read(1)
      f.seek(-1, os.SEEK_CUR)
      f.write(bytes([b[0] ^ 0xFF]))
    with self.assertRaisesRegex(ValueError, 'video_step_noise_f32.npy.*sha256'):
      protocol.verify_inputs(d)

    d = self._fresh('truncated')
    p = os.path.join(d, protocol.AUDIO_INIT_NOISE_FILE)
    with open(p, 'r+b') as f:
      f.truncate(os.path.getsize(p) - 4)
    with self.assertRaisesRegex(
        ValueError, 'audio_init_noise_f32.npy.*payload'
    ):
      protocol.verify_inputs(d)

  def test_manifest_bytes_duplicate_unexpected_and_missing_manifest(self):
    # Manifest bytes mismatch caught explicitly.
    d = self._fresh('bytes_mismatch')
    m = protocol.read_manifest(d)
    for entry in m['files']:
      if entry['file'] == protocol.PROMPTS_NAME:
        entry['bytes'] += 1
    protocol.write_manifest(d, m)
    with self.assertRaisesRegex(ValueError, 'bytes size'):
      protocol.verify_inputs(d)

    # Duplicate entry caught.
    d = self._fresh('dup')
    m = protocol.read_manifest(d)
    m['files'].append(dict(m['files'][0]))
    protocol.write_manifest(d, m)
    with self.assertRaisesRegex(ValueError, 'duplicate entry'):
      protocol.verify_inputs(d)

    # Unexpected extra entry caught.
    d = self._fresh('unexpected')
    m = protocol.read_manifest(d)
    m['files'].append({
        'file': 'other.npy',
        'kind': 'noise',
        'dtype': '<f4',
        'shape': [2],
        'bytes': 8,
        'sha256': '0' * 64,
    })
    protocol.write_manifest(d, m)
    with self.assertRaisesRegex(ValueError, 'unexpected file entries'):
      protocol.verify_inputs(d)

    # Missing manifest caught.
    d = self._fresh('no_manifest')
    os.remove(os.path.join(d, protocol.MANIFEST_NAME))
    with self.assertRaisesRegex(ValueError, 'no inputs manifest'):
      protocol.read_manifest(d)

  def test_manifest_entries_not_objects_or_wrong_types_fail(self):
    bad_entries: tuple[Any, ...] = (
        123,
        'name.npy',
        None,
        [],
        {'kind': 'noise'},
        {'file': 7},
    )
    for bad_entry in bad_entries:
      with self.subTest(bad_entry=bad_entry):
        sub = self._fresh(f'bad_{type(bad_entry).__name__}_{id(bad_entry)}')
        m = protocol.read_manifest(sub)
        m['files'].append(bad_entry)
        protocol.write_manifest(sub, m)
        with self.assertRaisesRegex(ValueError, 'is not an object'):
          protocol.read_manifest(sub)

    for key, val, regex in (
        ('bytes', 1.5, 'invalid bytes'),
        ('bytes', True, 'invalid bytes'),
        ('sha256', 12, 'invalid sha256'),
        ('dtype', '<f8', 'manifest dtype'),
        ('shape', [2, 999, 128], 'manifest shape'),
    ):
      with self.subTest(key=key, val=val):
        sub = self._fresh(f'type_{key}_{type(val).__name__}')
        m = protocol.read_manifest(sub)
        for entry in m['files']:
          if entry['file'] == protocol.VIDEO_INIT_NOISE_FILE:
            entry[key] = val
        protocol.write_manifest(sub, m)
        with self.assertRaisesRegex(ValueError, regex):
          protocol.verify_inputs(sub)

    sub = self._fresh('bad_content_id')
    m = protocol.read_manifest(sub)
    m['content_id'] = '0' * 64
    protocol.write_manifest(sub, m)
    with self.assertRaisesRegex(ValueError, 'content_id'):
      protocol.verify_inputs(sub)

  def test_manifest_rejects_non_finite_json(self):
    for token in ('NaN', 'Infinity', '-Infinity', '1e999'):
      with self.subTest(token=token):
        sub = self._fresh(f'nonfinite_{token}')
        m = protocol.read_manifest(sub)
        m['tools'] = {'x': '__TOK__'}
        raw = json.dumps(m).replace('"__TOK__"', token)
        with open(
            os.path.join(sub, protocol.MANIFEST_NAME), 'w', encoding='utf-8'
        ) as f:
          f.write(raw)
        with self.assertRaisesRegex(ValueError, 'not valid JSON'):
          protocol.verify_inputs(sub)


class MarkerAndTimingTest(unittest.TestCase):

  def test_marker_word_rules_and_rejects_non_finite_json(self):
    self.assertEqual(
        {'a': 1},
        protocol.parse_marker_line(
            'I0000 12:00:00 OMNI_T2V_TIMING {"a": 1}', protocol.TIMING_MARKER
        ),
    )
    self.assertIsNone(
        protocol.parse_marker_line(
            'OMNI_T2V_TIMING_ENABLED=1', protocol.TIMING_MARKER
        )
    )
    line = 'OMNI_T2V_CONFIG {"note": "OMNI_T2V_TIMING here"}'
    self.assertIsNone(protocol.parse_marker_line(line, protocol.TIMING_MARKER))
    self.assertEqual(
        {'note': 'OMNI_T2V_TIMING here'},
        protocol.parse_marker_line(line, protocol.CONFIG_MARKER),
    )
    with self.assertRaisesRegex(ValueError, 'not JSON'):
      protocol.parse_marker_line('OMNI_T2V_TIMING {bad', protocol.TIMING_MARKER)
    with self.assertRaisesRegex(ValueError, 'not an object'):
      protocol.parse_marker_line(
          'OMNI_T2V_TIMING [1, 2]', protocol.TIMING_MARKER
      )
    for token in ('NaN', 'Infinity', '-Infinity', '1e999'):
      with self.subTest(token=token):
        with self.assertRaisesRegex(ValueError, 'not JSON'):
          protocol.parse_marker_line(
              f'OMNI_T2V_TIMING {{"x": {token}}}', protocol.TIMING_MARKER
          )
        with self.assertRaisesRegex(ValueError, 'not JSON'):
          protocol.parse_marker_line(
              f'OMNI_T2V_CONFIG {{"x": {token}}}', protocol.CONFIG_MARKER
          )

  def test_validate_timing_accepts_full_v0_and_rejects_errors(self):
    prof = protocol.PRESETS['f25_512x768']
    valid = _valid_timing(prof, 'one_stage', 8, 3)
    self.assertEqual(
        [], protocol.validate_timing(valid, prof, 'one_stage', 8, 3)
    )

    missing = dict(valid)
    del missing['denoise_ms']
    self.assertTrue(
        any(
            'denoise_ms' in f
            for f in protocol.validate_timing(missing, prof, 'one_stage', 8, 3)
        )
    )

    bad_ver = {**valid, 'schema_version': 1}
    self.assertTrue(
        any(
            'schema_version' in f
            for f in protocol.validate_timing(bad_ver, prof, 'one_stage', 8, 3)
        )
    )

    for key, bad_val in (
        ('pipeline', 'two_stage'),
        ('width', 512),
        ('height', 768),
        ('num_frames', 121),
        ('fps', 30.0),
        ('steps', 11),
        ('seed', 4),
        ('audio_sample_rate', 0),
    ):
      with self.subTest(key=key):
        findings = protocol.validate_timing(
            {**valid, key: bad_val}, prof, 'one_stage', 8, 3
        )
        self.assertTrue(any(key in f for f in findings), findings)

    for bad_steps in ([1.0] * 7, 'bad'):
      findings = protocol.validate_timing(
          {**valid, 'denoise_step_ms': bad_steps}, prof, 'one_stage', 8, 3
      )
      self.assertTrue(any('denoise_step_ms' in f for f in findings), findings)

    for key, bad_val in (
        ('total_ms', float('nan')),
        ('denoise_ms', float('inf')),
        ('text_encode_ms', -1.0),
        ('init_ms', True),
        ('stage1_load_ms', -0.5),
    ):
      with self.subTest(duration_key=key):
        findings = protocol.validate_timing(
            {**valid, key: bad_val}, prof, 'one_stage', 8, 3
        )
        self.assertTrue(any(key in f for f in findings), findings)

    # O1: total_ms below exec+load+unload must be rejected.
    too_short = {**valid, 'total_ms': 1.0}
    findings = protocol.validate_timing(too_short, prof, 'one_stage', 8, 3)
    self.assertTrue(any('total_ms' in f for f in findings), findings)

  def test_render_runner_argv(self):
    placeholders = {
        'model_name': 'ltx25',
        'model_path': '/m',
        'backend': 'npu',
        'dispatch_dir': None,
        'cache_dir': '/c',
        'pipeline': 'one_stage',
        'prompts': '/p.txt',
        'width': 768,
        'height': 512,
        'frames': 25,
        'fps': 24.0,
        'steps': 8,
        'num_clips': 7,
        'video_init_noise': None,
        'audio_init_noise': None,
        'video_step_noise': None,
        'audio_step_noise': None,
        'out_dir': '/out',
        'output_dir': '/out/outputs',
    }
    argv = protocol.render_runner_argv(
        protocol.DEFAULT_RUNNER_ARGV, placeholders
    )
    self.assertNotIn('--litert_dispatch_lib_dir', ' '.join(argv))
    self.assertNotIn('--init_video_noise_path', ' '.join(argv))
    self.assertIn('--fps=24.0', argv)
    self.assertIn('--output_dir=/out/outputs', argv)
    with self.assertRaisesRegex(ValueError, 'unknown runner placeholder'):
      protocol.validate_runner_templates(['--x={bogus}'])


class MediaHeaderAndParityTest(ProtocolTestCase):

  def test_read_png_size(self):
    p = self.write('ok.png', _png_bytes(16, 12))
    self.assertEqual((16, 12), protocol.read_png_size(p))
    with self.assertRaisesRegex(ValueError, 'not a PNG'):
      protocol.read_png_size(self.write('bad.png', b'nope'))

  def test_read_wav_info_including_compressed_rejection(self):
    p = os.path.join(self.tmp, 'ok.wav')
    _write_wav(p, sample_rate=48000, channels=2, sample_width=2, num_frames=48)
    info = protocol.read_wav_info(p)
    self.assertEqual(
        protocol.WavInfo(
            sample_rate=48000, channels=2, sample_width=2, num_frames=48
        ),
        info,
    )
    with self.assertRaisesRegex(ValueError, 'invalid WAV'):
      protocol.read_wav_info(self.write('bad.wav', b'not a wav'))
    with self.assertRaisesRegex(ValueError, 'invalid WAV|compressed'):
      protocol.read_wav_info(self.write('comp.wav', _compressed_wav_bytes()))

  def test_parity_level_boundaries(self):
    def summary(
        *,
        n_frames=5,
        n_id=0,
        psnr=35.0,
        ssim=0.95,
        ssim_min=0.90,
        t_ssim=0.90,
    ):
      return {
          'n_frames': n_frames,
          'n_identical_frames': n_id,
          'psnr_db': {'median': psnr, 'min': psnr, 'mean': psnr},
          'ssim': {'median': ssim, 'min': ssim_min, 'mean': ssim},
          'temporal_ssim': {'median': t_ssim, 'min': t_ssim},
      }

    self.assertEqual(
        'identical', protocol.parity_level(summary(n_id=5, psnr=None))
    )
    self.assertEqual('mismatch', protocol.parity_level(summary(ssim=0.2999)))
    self.assertEqual('loose', protocol.parity_level(summary(ssim=0.30)))
    self.assertEqual(
        'strict',
        protocol.parity_level(
            summary(psnr=30.0, ssim=0.90, ssim_min=0.80, t_ssim=0.80)
        ),
    )
    self.assertEqual('loose', protocol.parity_level(summary(psnr=29.99)))
    self.assertEqual('loose', protocol.parity_level(summary(ssim=0.8999)))
    self.assertEqual('loose', protocol.parity_level(summary(ssim_min=0.7999)))
    self.assertEqual('loose', protocol.parity_level(summary(t_ssim=0.7999)))

  def test_audio_parity_level_boundaries(self):
    def audio(mae=1.0, pearson=0.95, snr=25.0, mae_max=None, p_min=None):
      return {
          'snr_db': {'median': snr, 'min': snr},
          'log_mel_mae_db': {
              'median': mae,
              'max': mae if mae_max is None else mae_max,
          },
          'pearson_r': {
              'median': pearson,
              'min': pearson if p_min is None else p_min,
          },
      }

    self.assertEqual(
        'identical',
        protocol.audio_parity_level(audio(mae=0.0, pearson=1.0, snr=None)),
    )
    self.assertEqual(
        'strict', protocol.audio_parity_level(audio(mae=3.0, pearson=0.90))
    )
    self.assertEqual(
        'loose', protocol.audio_parity_level(audio(mae=3.01, pearson=0.95))
    )
    self.assertEqual(
        'loose', protocol.audio_parity_level(audio(mae=1.0, pearson=0.8999))
    )
    # Non-identical zero-vs-quiet clip (snr=None, pearson=None, mae=0.0,
    # n_identical_clips=0) must NOT be misclassified as identical.
    non_id_quiet = {
        **audio(mae=0.0, pearson=None, snr=None),
        'n_clips': 1,
        'n_identical_clips': 0,
    }
    self.assertEqual('loose', protocol.audio_parity_level(non_id_quiet))


if __name__ == '__main__':
  unittest.main()
