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

import contextlib
import filecmp
import hashlib
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np
import PIL
from PIL import Image

from litert.vendors.nvidia.benchmark.video.seedvr2 import make_video_inputs
from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol

# T=5, 16x16 -> 32x32, the tiny custom profile of the golden hashes.
_TINY_ARGS = (
    '--frames',
    '5',
    '--lr_size',
    '16x16',
    '--size',
    '32x32',
    '--k',
    '2',
)
_TINY = protocol.make_profile(5, 16, 16, 32, 32)
# sha256 of the files `make_video_inputs.py --frames 5 --lr_size 16x16 --size
# 32x32 --k 2` writes. They change only if the content of the benchmark
# changes, which invalidates every earlier result.
_GOLDEN_INPUT_F32_SHA256 = (
    '13124c52611b56de7d9583c6209d80fc1991d7648a44156346419838a47753fa'
)
_GOLDEN_DIT_NOISE_SHA256 = (
    'f339d53f97c7b52d55c1f16f4a87b6330b8096ff90699bb0a6290dac1f8f2be7'
)
_GOLDEN_CONTENT_ID = (
    'b3f15d1a7087b6ed5dfa239f6657b0fe62c841079ba680bfa01bdcb23c6fb354'
)
# sha256 of the PNG file of the 2 x 3 frame whose bytes are 0 .. 17.
_GOLDEN_SMALL_PNG_SHA256 = (
    'ca13b214d1b09bd432ccee0a81712c58e362ca29cd5076917e4217325f53a37a'
)


def _run(argv: list[str]) -> tuple[int, str, str]:
  """Runs the command line; returns status, stdout and stderr."""
  stdout = io.StringIO()
  stderr = io.StringIO()
  with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
    status = make_video_inputs.main(argv)
  return status, stdout.getvalue(), stderr.getvalue()


def _png_chunks(png: bytes) -> list[tuple[bytes, bytes]]:
  """Returns type and data of the chunks of a PNG file; checks the CRCs."""
  chunks = []
  offset = 8
  while offset < len(png):
    (size,) = struct.unpack('>I', png[offset : offset + 4])
    kind = png[offset + 4 : offset + 8]
    data = png[offset + 8 : offset + 8 + size]
    (crc,) = struct.unpack('>I', png[offset + 8 + size : offset + 12 + size])
    if crc != zlib.crc32(kind + data):
      raise ValueError(f'chunk {kind!r} has a wrong CRC')
    chunks.append((kind, data))
    offset += 12 + size
  return chunks


def _psnr(first: np.ndarray, second: np.ndarray) -> float:
  difference = first.astype(np.float64) - second.astype(np.float64)
  return 10.0 * math.log10(255.0**2 / float(np.mean(difference**2)))


class MakeVideoInputsTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.root = directory.name

  def make(self, name: str = 'a', extra: tuple[str, ...] = ()) -> str:
    out_dir = os.path.join(self.root, name)
    status, _, stderr = _run(['--out_dir', out_dir, *_TINY_ARGS, *extra])
    self.assertEqual(0, status, stderr)
    return out_dir

  def load(self, out_dir: str, file: str) -> np.ndarray:
    return np.load(os.path.join(out_dir, file), allow_pickle=False)


class ContentTest(MakeVideoInputsTestCase):

  def test_two_generations_are_byte_identical(self):
    first = self.make('a')
    second = self.make('b')
    names = []
    for directory, _, files in os.walk(first):
      for file in files:
        names.append(os.path.relpath(os.path.join(directory, file), first))
    names.sort()
    self.assertEqual(
        sorted(
            [
                'dit_noise_f32.npy',
                'input_f32.npy',
                'input_u8.npy',
                'inputs_manifest.json',
                'lr_u8.npy',
                'reference_u8.npy',
                'vae_eps_f32.npy',
            ]
            + [f'lr/frame_{t:04d}.png' for t in range(5)]
        ),
        names,
    )
    match, mismatch, errors = filecmp.cmpfiles(
        first, second, names, shallow=False
    )
    self.assertEqual((names, [], []), (sorted(match), mismatch, errors))

  def test_golden_hashes_of_the_tiny_profile(self):
    out_dir = self.make()
    self.assertEqual(
        {
            'input_f32.npy': _GOLDEN_INPUT_F32_SHA256,
            'dit_noise_f32.npy': _GOLDEN_DIT_NOISE_SHA256,
        },
        {
            file: protocol.sha256_file(os.path.join(out_dir, file))
            for file in ('input_f32.npy', 'dit_noise_f32.npy')
        },
    )

  def test_golden_content_id_of_the_tiny_profile(self):
    # The id covers every file, the PNG frames included. Every process must
    # give this value, whatever compression library it is linked with.
    out_dir = self.make()
    self.assertEqual(
        _GOLDEN_CONTENT_ID,
        protocol.read_manifest(out_dir)['content_id'],
    )

  def test_shapes_and_dtypes_of_every_file(self):
    out_dir = self.make()
    expected = {
        'reference_u8.npy': ('|u1', (5, 32, 32, 3)),
        'lr_u8.npy': ('|u1', (5, 16, 16, 3)),
        'input_u8.npy': ('|u1', (5, 32, 32, 3)),
        'input_f32.npy': ('<f4', (1, 3, 5, 32, 32)),
        'dit_noise_f32.npy': ('<f4', (2, 16, 2, 4, 4)),
        'vae_eps_f32.npy': ('<f4', (2, 16, 2, 4, 4)),
    }
    for file, (descr, shape) in expected.items():
      with self.subTest(file=file):
        array = self.load(out_dir, file)
        self.assertEqual(descr, array.dtype.str)
        self.assertEqual(shape, array.shape)
        self.assertTrue(array.flags['C_CONTIGUOUS'])
        header = protocol.check_npy_file(
            os.path.join(out_dir, file), descr, shape
        )
        self.assertEqual((1, 0), header.version)

  def test_files_are_the_bytes_numpy_save_writes(self):
    out_dir = self.make()
    for file in ('input_u8.npy', 'input_f32.npy', 'dit_noise_f32.npy'):
      with self.subTest(file=file):
        saved = io.BytesIO()
        np.save(saved, self.load(out_dir, file), allow_pickle=False)
        with open(os.path.join(out_dir, file), 'rb') as f:
          self.assertEqual(saved.getvalue(), f.read())

  def test_manifest_describes_the_directory(self):
    out_dir = self.make(extra=('--content_seed', '3'))
    manifest = protocol.verify_inputs(out_dir)
    self.assertEqual('v2v-inputs/1', manifest['schema'])
    self.assertEqual('make_video_inputs', manifest['generator'])
    self.assertEqual(1, manifest['generator_version'])
    self.assertEqual(3, manifest['content_seed'])
    self.assertEqual(2, manifest['k'])
    self.assertEqual(protocol.profile_to_dict(_TINY), manifest['profile'])
    self.assertEqual('t5_32x32', manifest['profile']['name'])
    self.assertEqual(
        {'numpy': np.__version__, 'pillow': PIL.__version__},
        manifest['tools'],
    )
    self.assertEqual(11, len(manifest['files']))
    self.assertEqual(
        protocol.content_id(manifest['files']), manifest['content_id']
    )
    with open(os.path.join(out_dir, 'inputs_manifest.json'), 'rb') as f:
      text = f.read()
    self.assertNotIn(self.root.encode(), text)
    self.assertEqual(protocol.manifest_text(manifest).encode('utf-8'), text)

  def test_model_input_is_the_normalised_8_bit_clip(self):
    out_dir = self.make()
    input_u8 = self.load(out_dir, 'input_u8.npy')
    input_f32 = self.load(out_dir, 'input_f32.npy')
    expected = input_u8.astype(np.float32) / np.float32(127.5) - np.float32(1.0)
    # [T, H, W, 3] -> [1, 3, T, H, W].
    self.assertTrue(
        np.array_equal(expected.transpose(3, 0, 1, 2)[np.newaxis], input_f32)
    )
    self.assertGreaterEqual(float(input_f32.min()), -1.0)
    self.assertLessEqual(float(input_f32.max()), 1.0)
    # The 8-bit value comes back exactly, as the runner contract promises.
    restored = np.rint((np.clip(input_f32, -1, 1) * 0.5 + 0.5) * 255)
    self.assertTrue(
        np.array_equal(
            input_u8, restored[0].transpose(1, 2, 3, 0).astype(np.uint8)
        )
    )

  def test_consecutive_frames_differ(self):
    out_dir = self.make()
    for file in ('reference_u8.npy', 'lr_u8.npy', 'input_u8.npy'):
      clip = self.load(out_dir, file).astype(np.int64)
      for t in range(1, clip.shape[0]):
        with self.subTest(file=file, t=t):
          changed = np.mean(clip[t] != clip[t - 1])
          self.assertGreater(float(changed), 0.25)

  def test_degraded_input_is_close_to_but_not_the_reference(self):
    out_dir = self.make()
    psnr = _psnr(
        self.load(out_dir, 'input_u8.npy'),
        self.load(out_dir, 'reference_u8.npy'),
    )
    self.assertGreater(psnr, 10.0)
    self.assertLess(psnr, 45.0)

  def test_reference_has_ramps_edges_texture_and_a_solid_shape(self):
    reference = self.load(self.make(), 'reference_u8.npy')
    frame = reference[0].astype(np.int64)
    # Checkerboard band (rows 8..15), right of the disc: two grey levels.
    self.assertEqual({25, 230}, set(np.unique(frame[8:16, 16:]).tolist()))
    # Stripe band (rows 24..31): the two stripe colours, 4 pixels wide.
    self.assertEqual([20, 30, 60], frame[24, 0].tolist())
    self.assertEqual([20, 30, 60], frame[24, 3].tolist())
    self.assertEqual([235, 225, 200], frame[24, 4].tolist())
    # The disc: one solid colour around its centre (8, 16) in frame 0.
    self.assertEqual([220, 64, 40], frame[16, 8].tolist())
    self.assertEqual([220, 64, 40], frame[20, 8].tolist())
    # Textured ramps: many distinct values in band 0.
    self.assertGreater(len(np.unique(frame[0:8])), 20)

  def test_low_resolution_frames_are_the_png_files(self):
    out_dir = self.make()
    low = self.load(out_dir, 'lr_u8.npy')
    for t in range(5):
      with Image.open(os.path.join(out_dir, 'lr', f'frame_{t:04d}.png')) as png:
        self.assertEqual('RGB', png.mode)
        self.assertTrue(np.array_equal(low[t], np.asarray(png)))

  def test_frame_png_is_filter_0_rows_in_stored_blocks(self):
    # 150 x 150 x 3 plus a filter byte per row is more than one stored block.
    frame = (np.arange(150 * 150 * 3) % 251).astype(np.uint8)
    frame = frame.reshape(150, 150, 3)
    rows = b''.join(b'\x00' + frame[y].tobytes() for y in range(150))
    self.assertEqual(67650, len(rows))
    png = make_video_inputs.frame_png(frame)
    self.assertEqual(
        b'\x89PNG\r\n\x1a\n'
        + b'\x00\x00\x00\rIHDR'
        + struct.pack('>IIBBBBB', 150, 150, 8, 2, 0, 0, 0),
        png[:29],
    )
    chunks = _png_chunks(png)
    self.assertEqual([b'IHDR', b'IDAT', b'IEND'], [kind for kind, _ in chunks])
    data = chunks[1][1]
    self.assertEqual(
        b'\x78\x01'
        + b'\x00\xff\xff\x00\x00'
        + rows[:65535]
        + b'\x01'
        + struct.pack('<HH', 2115, 2115 ^ 0xFFFF)
        + rows[65535:]
        + struct.pack('>I', zlib.adler32(rows)),
        data,
    )
    self.assertEqual(rows, zlib.decompress(data))
    with Image.open(io.BytesIO(png)) as decoded:
      self.assertEqual('RGB', decoded.mode)
      self.assertTrue(np.array_equal(frame, np.asarray(decoded)))

  def test_frame_png_golden_bytes(self):
    frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    self.assertEqual(
        _GOLDEN_SMALL_PNG_SHA256,
        hashlib.sha256(make_video_inputs.frame_png(frame)).hexdigest(),
    )

  def test_frame_png_rejects_other_arrays(self):
    for frame in (
        np.zeros((2, 3, 4), np.uint8),
        np.zeros((2, 3), np.uint8),
        np.zeros((2, 3, 3), np.float32),
    ):
      with self.assertRaisesRegex(ValueError, r'expected \|u1 \[h, w, 3\]'):
        make_video_inputs.frame_png(frame)

  def test_noise_slices_are_the_random_state_draws(self):
    out_dir = self.make()
    for file, base in (('dit_noise_f32.npy', 1000), ('vae_eps_f32.npy', 2000)):
      noise = self.load(out_dir, file)
      for k in range(2):
        with self.subTest(file=file, k=k):
          expected = (
              np.random.RandomState(base + k)
              .standard_normal((16, 2, 4, 4))
              .astype('<f4')
          )
          self.assertTrue(np.array_equal(expected, noise[k]))
    self.assertFalse(
        np.array_equal(
            self.load(out_dir, 'dit_noise_f32.npy'),
            self.load(out_dir, 'vae_eps_f32.npy'),
        )
    )

  def test_more_slices_keep_the_first_ones(self):
    two = self.load(self.make('a'), 'dit_noise_f32.npy')
    out_dir = os.path.join(self.root, 'b')
    status, _, stderr = _run(['--out_dir', out_dir, *_TINY_ARGS[:-1], '3'])
    self.assertEqual(0, status, stderr)
    three = self.load(out_dir, 'dit_noise_f32.npy')
    self.assertEqual((3, 16, 2, 4, 4), three.shape)
    self.assertTrue(np.array_equal(two, three[:2]))

  def test_content_seed_changes_only_the_degraded_clip(self):
    first = self.make('a')
    second = self.make('b', extra=('--content_seed', '1'))
    for file, same in (
        ('reference_u8.npy', True),
        ('dit_noise_f32.npy', True),
        ('vae_eps_f32.npy', True),
        ('lr_u8.npy', False),
        ('input_u8.npy', False),
        ('input_f32.npy', False),
    ):
      with self.subTest(file=file):
        self.assertEqual(
            same,
            filecmp.cmp(
                os.path.join(first, file),
                os.path.join(second, file),
                shallow=False,
            ),
        )


class StepsTest(unittest.TestCase):

  def test_degradation_is_blur_box_noise_and_clip(self):
    rng = np.random.RandomState(5)
    reference = rng.randint(0, 256, size=(2, 8, 12, 3)).astype(np.uint8)
    low = make_video_inputs.degrade(reference, 2, 9)
    self.assertEqual((2, 4, 6, 3), low.shape)
    self.assertEqual(np.uint8, low.dtype)
    weights = (1, 2, 1)
    noise = np.random.RandomState(9 + 7).randint(
        -6, 7, size=(2, 4, 6, 3), dtype=np.int64
    )
    for t, y, x, c in ((0, 0, 0, 0), (1, 3, 5, 2), (0, 2, 3, 1), (1, 0, 5, 0)):
      box = 0
      for row in (2 * y, 2 * y + 1):
        for column in (2 * x, 2 * x + 1):
          blurred = 0
          for dy in range(3):
            for dx in range(3):
              source_y = min(max(row + dy - 1, 0), 7)
              source_x = min(max(column + dx - 1, 0), 11)
              blurred += (
                  weights[dy]
                  * weights[dx]
                  * int(reference[t, source_y, source_x, c])
              )
          box += (blurred + 8) // 16
      expected = min(max((box + 2) // 4 + int(noise[t, y, x, c]), 0), 255)
      with self.subTest(t=t, y=y, x=x, c=c):
        self.assertEqual(expected, int(low[t, y, x, c]))

  def test_degradation_noise_stays_within_six_levels(self):
    reference = np.full((1, 8, 8, 3), 100, dtype=np.uint8)
    low = make_video_inputs.degrade(reference, 1, 0).astype(np.int64)
    self.assertEqual((1, 8, 8, 3), low.shape)
    self.assertEqual((94, 106), (int(low.min()), int(low.max())))

  def test_degradation_clips_to_8_bits(self):
    low = make_video_inputs.degrade(
        np.full((1, 16, 16, 3), 255, dtype=np.uint8), 4, 0
    )
    self.assertEqual(255, int(low.max()))
    low = make_video_inputs.degrade(np.zeros((1, 16, 16, 3), np.uint8), 4, 0)
    self.assertEqual(0, int(low.min()))

  def test_resize_is_pillow_bicubic_per_frame(self):
    rng = np.random.RandomState(1)
    low = rng.randint(0, 256, size=(2, 4, 6, 3)).astype(np.uint8)
    resized = make_video_inputs.resize_clip(low, 8, 12)
    self.assertEqual((2, 8, 12, 3), resized.shape)
    for t in range(2):
      expected = np.asarray(
          Image.fromarray(low[t]).resize((12, 8), Image.Resampling.BICUBIC)
      )
      self.assertTrue(np.array_equal(expected, resized[t]))

  def test_resize_to_the_same_size_is_the_identity(self):
    low = np.arange(2 * 4 * 6 * 3, dtype=np.uint8).reshape(2, 4, 6, 3)
    resized = make_video_inputs.resize_clip(low, 4, 6)
    self.assertTrue(np.array_equal(low, resized))
    self.assertIsNot(low, resized)

  def test_reference_clip_of_a_preset_has_the_profile_shape(self):
    clip = make_video_inputs.reference_clip(protocol.PROFILES['t5_512'])
    self.assertEqual((5, 512, 512, 3), clip.shape)
    self.assertEqual(np.uint8, clip.dtype)

  def test_profile_without_upscaling(self):
    profile = protocol.make_profile(1, 32, 48, 32, 48)
    files = make_video_inputs.generate(profile, 1, 0)
    self.assertEqual((1, 32, 48, 3), files['lr_u8.npy'].shape)
    self.assertEqual(files['lr_u8.npy'].content, files['input_u8.npy'].content)
    self.assertEqual((1, 16, 1, 4, 6), files['dit_noise_f32.npy'].shape)
    self.assertEqual(['lr/frame_0000.png'], [f for f in files if '/' in f])

  def test_parse_size(self):
    self.assertEqual((360, 640), make_video_inputs.parse_size('360x640'))
    for text in ('360', '360x', 'x640', '360x640x3', '-16x16', '1.5x2', 'axb'):
      with self.subTest(text=text):
        with self.assertRaisesRegex(ValueError, 'HEIGHTxWIDTH'):
          make_video_inputs.parse_size(text)


class CommandLineTest(MakeVideoInputsTestCase):

  def test_reports_what_it_wrote(self):
    out_dir = os.path.join(self.root, 'a')
    status, stdout, _ = _run(['--out_dir', out_dir, *_TINY_ARGS])
    self.assertEqual(0, status)
    lines = stdout.splitlines()
    self.assertEqual(
        12, len([line for line in lines if line.startswith('WROTE ')])
    )
    self.assertTrue(lines[-2].endswith('inputs_manifest.json'))
    self.assertRegex(
        lines[-1],
        r'^MANIFEST .*inputs_manifest\.json sha256=[0-9a-f]{64}'
        r' content_id=[0-9a-f]{64}$',
    )

  def test_rerun_leaves_identical_files_alone(self):
    out_dir = self.make()
    before = {
        file: os.stat(os.path.join(out_dir, file)).st_mtime_ns
        for file in os.listdir(out_dir)
        if file.endswith(('.npy', '.json'))
    }
    status, stdout, _ = _run(['--out_dir', out_dir, *_TINY_ARGS])
    self.assertEqual(0, status)
    unchanged = [
        line for line in stdout.splitlines() if line.startswith('UNCHANGED ')
    ]
    self.assertEqual(12, len(unchanged))
    self.assertNotIn('WROTE', stdout)
    after = {
        file: os.stat(os.path.join(out_dir, file)).st_mtime_ns
        for file in before
    }
    self.assertEqual(before, after)

  def test_refuses_to_replace_different_content(self):
    out_dir = self.make()
    path = os.path.join(out_dir, 'lr_u8.npy')
    with open(path, 'rb') as f:
      original = f.read()
    with open(path, 'wb') as f:
      f.write(original[:-1] + bytes([original[-1] ^ 1]))
    manifest_before = protocol.sha256_file(
        os.path.join(out_dir, 'inputs_manifest.json')
    )
    status, stdout, stderr = _run(['--out_dir', out_dir, *_TINY_ARGS])
    self.assertEqual(3, status)
    self.assertIn('lr_u8.npy exists with different content', stderr)
    self.assertIn('--overwrite', stderr)
    self.assertNotIn('WROTE', stdout)
    with open(path, 'rb') as f:
      self.assertNotEqual(original, f.read())
    self.assertEqual(
        manifest_before,
        protocol.sha256_file(os.path.join(out_dir, 'inputs_manifest.json')),
    )
    status, stdout, _ = _run(
        ['--out_dir', out_dir, '--overwrite', *_TINY_ARGS]
    )
    self.assertEqual(0, status)
    self.assertIn(f'WROTE {path}', stdout)
    with open(path, 'rb') as f:
      self.assertEqual(original, f.read())

  def test_refuses_another_profile_in_the_same_directory(self):
    out_dir = self.make()
    status, _, stderr = _run([
        '--out_dir',
        out_dir,
        '--frames',
        '5',
        '--lr_size',
        '32x32',
        '--size',
        '32x32',
        '--k',
        '2',
    ])
    self.assertEqual(3, status)
    self.assertIn('exists with different content', stderr)
    protocol.verify_inputs(out_dir)

  def test_verify_passes_on_an_intact_directory(self):
    out_dir = self.make()
    status, stdout, stderr = _run(['--out_dir', out_dir, '--verify'])
    self.assertEqual((0, ''), (status, stderr))
    self.assertRegex(
        stdout,
        rf'^VERIFIED {re.escape(out_dir)} profile=t5_32x32 k=2 files=11'
        r' content_id=[0-9a-f]{64}\n$',
    )

  def test_verify_needs_neither_numpy_nor_pillow(self):
    out_dir = self.make()
    blocked = {'numpy': None, 'PIL': None, 'PIL.Image': None, 'torch': None}
    with mock.patch.dict(sys.modules, blocked):
      status, _, stderr = _run(['--out_dir', out_dir, '--verify'])
    self.assertEqual((0, ''), (status, stderr))

  def test_verify_fails_after_corruption(self):
    out_dir = self.make()
    path = os.path.join(out_dir, 'input_f32.npy')
    with open(path, 'r+b') as f:
      f.seek(4096)
      byte = f.read(1)
      f.seek(4096)
      f.write(bytes([byte[0] ^ 0xFF]))
    status, stdout, stderr = _run(['--out_dir', out_dir, '--verify'])
    self.assertEqual(3, status)
    self.assertEqual('', stdout)
    self.assertRegex(
        stderr, r'make_video_inputs: error: .*input_f32\.npy: sha256 [0-9a-f]+'
    )

  def test_verify_fails_without_a_manifest_or_a_file(self):
    status, _, stderr = _run(['--out_dir', self.root, '--verify'])
    self.assertEqual(3, status)
    self.assertIn('no inputs manifest', stderr)
    out_dir = self.make()
    os.remove(os.path.join(out_dir, 'vae_eps_f32.npy'))
    status, _, stderr = _run(['--out_dir', out_dir, '--verify'])
    self.assertEqual(3, status)
    self.assertIn('vae_eps_f32.npy: listed in the manifest but missing', stderr)

  def test_verify_regenerate_reports_every_file(self):
    out_dir = self.make()
    status, stdout, stderr = _run(['--out_dir', out_dir, '--verify_regenerate'])
    self.assertEqual((0, ''), (status, stderr))
    lines = stdout.splitlines()
    self.assertTrue(lines[0].startswith('VERIFIED '))
    expected = [
        f'REGENERATE_MATCH {file}'
        for file in [
            'dit_noise_f32.npy',
            'input_f32.npy',
            'input_u8.npy',
            'lr_u8.npy',
            'reference_u8.npy',
            'vae_eps_f32.npy',
        ] + [f'lr/frame_{t:04d}.png' for t in range(5)]
    ]
    self.assertCountEqual(expected, lines[1:])

  def test_verify_regenerate_names_content_another_generator_made(self):
    # A directory that is consistent with its manifest but holds other noise:
    # --verify passes, the regeneration does not.
    out_dir = self.make()
    path = os.path.join(out_dir, 'dit_noise_f32.npy')
    other = np.random.RandomState(77).standard_normal((2, 16, 2, 4, 4))
    np.save(path, other.astype('<f4'), allow_pickle=False)
    with open(
        os.path.join(out_dir, 'inputs_manifest.json'), encoding='utf-8'
    ) as f:
      manifest = json.load(f)
    for entry in manifest['files']:
      if entry['file'] == 'dit_noise_f32.npy':
        entry['sha256'] = protocol.sha256_file(path)
    manifest['content_id'] = protocol.content_id(manifest['files'])
    protocol.write_manifest(out_dir, manifest)
    self.assertEqual(0, _run(['--out_dir', out_dir, '--verify'])[0])
    status, stdout, _ = _run(['--out_dir', out_dir, '--verify_regenerate'])
    self.assertEqual(3, status)
    self.assertIn('REGENERATE_MISMATCH dit_noise_f32.npy\n', stdout)
    self.assertIn('REGENERATE_MATCH input_f32.npy\n', stdout)
    self.assertEqual(1, stdout.count('REGENERATE_MISMATCH'))

  def test_verify_regenerate_compares_frame_pngs_by_pixels(self):
    out_dir = self.make()
    path = os.path.join(out_dir, 'lr', 'frame_0002.png')
    with Image.open(path) as png:
      pixels = np.asarray(png).copy()
    # Same pixels, other compression: other bytes, still a match.
    Image.fromarray(pixels).save(path, format='PNG', compress_level=1)
    self._relist(out_dir, 'lr/frame_0002.png')
    status, stdout, _ = _run(['--out_dir', out_dir, '--verify_regenerate'])
    self.assertEqual(0, status, stdout)
    pixels[0, 0, 0] ^= 1
    Image.fromarray(pixels).save(path, format='PNG')
    self._relist(out_dir, 'lr/frame_0002.png')
    status, stdout, _ = _run(['--out_dir', out_dir, '--verify_regenerate'])
    self.assertEqual(3, status)
    self.assertIn('REGENERATE_MISMATCH lr/frame_0002.png\n', stdout)

  def _relist(self, out_dir: str, file: str) -> None:
    """Makes the manifest entry of a file describe the file again."""
    manifest = protocol.read_manifest(out_dir)
    manifest['files'] = [
        protocol.manifest_entry(out_dir, file, entry['kind'])
        if entry['file'] == file
        else entry
        for entry in manifest['files']
    ]
    manifest['content_id'] = protocol.content_id(manifest['files'])
    protocol.write_manifest(out_dir, manifest)

  def test_usage_errors_exit_2(self):
    out_dir = os.path.join(self.root, 'a')
    for argv in (
        [],
        ['--out_dir', out_dir, '--profile', 'nope'],
        ['--out_dir', out_dir, '--profile', 't5_512', '--frames', '5'],
        ['--out_dir', out_dir, '--frames', '5'],
        ['--out_dir', out_dir, '--frames', '5', '--size', '32x32'],
        [
            '--out_dir',
            out_dir,
            '--frames',
            '4',
            '--lr_size',
            '16x16',
            '--size',
            '32x32',
        ],
        [
            '--out_dir',
            out_dir,
            '--frames',
            '5',
            '--lr_size',
            '16x16',
            '--size',
            '30x32',
        ],
        [
            '--out_dir',
            out_dir,
            '--frames',
            '5',
            '--lr_size',
            '16',
            '--size',
            '32x32',
        ],
        [
            '--out_dir',
            out_dir,
            '--frames',
            '5',
            '--lr_size',
            '8x16',
            '--size',
            '32x32',
        ],
        [
            '--out_dir',
            out_dir,
            '--frames',
            'five',
            '--lr_size',
            '16x16',
            '--size',
            '32x32',
        ],
        ['--out_dir', out_dir, '--k', '0', *_TINY_ARGS[:-2]],
        ['--out_dir', out_dir, '--content_seed', '-1', *_TINY_ARGS],
        ['--out_dir', out_dir, '--verify', '--verify_regenerate'],
        ['--out_dir', out_dir, '--unknown_flag'],
    ):
      with self.subTest(argv=argv):
        status, _, stderr = _run(argv)
        self.assertEqual(2, status)
        self.assertIn('error:', stderr)
    self.assertFalse(os.path.exists(out_dir))

  def test_help_exits_0(self):
    status, stdout, _ = _run(['--help'])
    self.assertEqual(0, status)
    self.assertIn('--verify_regenerate', stdout)

  def test_default_profile_is_the_primary_formal_one(self):
    self.assertEqual('t5_720p', make_video_inputs.DEFAULT_PROFILE)
    self.assertEqual(
        make_video_inputs.DEFAULT_PROFILE, protocol.FORMAL_PROFILES[0]
    )

  def test_unwritable_directory_exits_3(self):
    blocker = os.path.join(self.root, 'file')
    with open(blocker, 'w', encoding='utf-8') as f:
      f.write('x')
    status, _, stderr = _run(
        ['--out_dir', os.path.join(blocker, 'sub'), *_TINY_ARGS]
    )
    self.assertEqual(3, status)
    self.assertIn('make_video_inputs: error:', stderr)


if __name__ == '__main__':
  unittest.main()
