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
import io
import os
import tempfile
import unittest

import numpy as np

from litert.vendors.nvidia.benchmark.video.ltx25 import make_ltx25_inputs
from litert.vendors.nvidia.benchmark.video.ltx25 import protocol

# Golden sha256s for custom profile F=9, 64x64, fps=24.0, k=2 (Tv=8, Ta=9).
_GOLDEN_TINY_SHA256 = {
    protocol.PROMPTS_NAME: (
        '239466d8bb4f63c6ac26347c066c1ba544b694cd8cb2eb0594ceacc3c510bc64'
    ),
    protocol.VIDEO_INIT_NOISE_FILE: (
        '902bd788be3fbf87ee7fac185a81d13eb8b24b437eb9aac38bbb6f2313ad56b6'
    ),
    protocol.AUDIO_INIT_NOISE_FILE: (
        '562d781498bdb211ff7c4bffc62f94bd442898510639d8fd9ad47e63fdf07741'
    ),
    protocol.VIDEO_STEP_NOISE_FILE: (
        '5a56965c85b33e990793eefc2d0ce77fdae2370dbf75fbdbcbee1abf0baa5cdb'
    ),
    protocol.AUDIO_STEP_NOISE_FILE: (
        '113e88b52a085e0c40035e0919149fa59c2a47b276151da9dcf17fa6a9294a10'
    ),
}
_GOLDEN_TINY_CONTENT_ID = (
    'edabe5cdbe75b1bd7daf57640149d54d168475e64e02b91ea1b758469a8ff124'
)


class MakeLtx25InputsTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name

  def _run(self, argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
      code = make_ltx25_inputs.main(argv)
    return code, out.getvalue(), err.getvalue()

  def test_golden_sha256_and_byte_identical_regeneration(self):
    dir_a = os.path.join(self.tmp, 'a')
    dir_b = os.path.join(self.tmp, 'b')
    code_a, _, _ = self._run(
        ['--out_dir', dir_a, '--frames', '9', '--size', '64x64', '--k', '2']
    )
    code_b, _, _ = self._run(
        ['--out_dir', dir_b, '--frames', '9', '--size', '64x64', '--k', '2']
    )
    self.assertEqual(0, code_a)
    self.assertEqual(0, code_b)

    files_a = sorted(os.listdir(dir_a))
    files_b = sorted(os.listdir(dir_b))
    self.assertEqual(files_a, files_b)
    for name in files_a:
      with open(os.path.join(dir_a, name), 'rb') as fa:
        raw_a = fa.read()
      with open(os.path.join(dir_b, name), 'rb') as fb:
        raw_b = fb.read()
      self.assertEqual(raw_a, raw_b, f'differs for {name}')

    manifest = protocol.verify_inputs(dir_a)
    self.assertEqual(_GOLDEN_TINY_CONTENT_ID, manifest['content_id'])
    by_name = {e['file']: e['sha256'] for e in manifest['files']}
    self.assertEqual(_GOLDEN_TINY_SHA256, by_name)

  def test_shapes_dtypes_and_random_state_slices(self):
    out_dir = os.path.join(self.tmp, 'tiny')
    code, _, _ = self._run(
        ['--out_dir', out_dir, '--frames', '9', '--size', '64x64', '--k', '2']
    )
    self.assertEqual(0, code)

    expected_shapes = {
        protocol.VIDEO_INIT_NOISE_FILE: (2, 8, 128),
        protocol.AUDIO_INIT_NOISE_FILE: (2, 9, 128),
        protocol.VIDEO_STEP_NOISE_FILE: (2, 7, 8, 128),
        protocol.AUDIO_STEP_NOISE_FILE: (2, 7, 9, 128),
    }
    for name, shape in expected_shapes.items():
      arr = np.load(os.path.join(out_dir, name))
      self.assertEqual(shape, arr.shape, name)
      self.assertEqual(np.dtype('<f4'), arr.dtype, name)
      self.assertTrue(arr.flags['C_CONTIGUOUS'])

    v_init = np.load(os.path.join(out_dir, protocol.VIDEO_INIT_NOISE_FILE))
    a_init = np.load(os.path.join(out_dir, protocol.AUDIO_INIT_NOISE_FILE))
    v_step = np.load(os.path.join(out_dir, protocol.VIDEO_STEP_NOISE_FILE))
    a_step = np.load(os.path.join(out_dir, protocol.AUDIO_STEP_NOISE_FILE))

    np.testing.assert_array_equal(
        v_init[1],
        np.random.RandomState(3001).standard_normal((8, 128)).astype('<f4'),
    )
    np.testing.assert_array_equal(
        a_init[0],
        np.random.RandomState(5000).standard_normal((9, 128)).astype('<f4'),
    )
    np.testing.assert_array_equal(
        v_step[1, 4],
        np.random.RandomState(7104).standard_normal((8, 128)).astype('<f4'),
    )
    np.testing.assert_array_equal(
        a_step[0, 6],
        np.random.RandomState(8006).standard_normal((9, 128)).astype('<f4'),
    )

  def test_verify_regenerate_corruption_and_overwrite(self):
    out_dir = os.path.join(self.tmp, 'v')
    self.assertEqual(
        0,
        self._run([
            '--out_dir',
            out_dir,
            '--frames',
            '9',
            '--size',
            '64x64',
            '--k',
            '2',
        ])[0],
    )
    code, out, _ = self._run(['--out_dir', out_dir, '--verify'])
    self.assertEqual(0, code)
    self.assertIn('VERIFY_OK video_step_noise_f32.npy', out)

    code, out, _ = self._run(['--out_dir', out_dir, '--verify_regenerate'])
    self.assertEqual(0, code)
    for filename in protocol.INPUT_FILES:
      self.assertIn(f'REGENERATE_MATCH {filename}', out)

    # Re-running with identical profile succeeds without --overwrite.
    self.assertEqual(
        0,
        self._run([
            '--out_dir',
            out_dir,
            '--frames',
            '9',
            '--size',
            '64x64',
            '--k',
            '2',
        ])[0],
    )

    # Re-running with different k fails without --overwrite, succeeds with it.
    code, _, err = self._run(
        ['--out_dir', out_dir, '--frames', '9', '--size', '64x64', '--k', '3']
    )
    self.assertEqual(3, code)
    self.assertIn('--overwrite', err)
    self.assertEqual(
        0,
        self._run([
            '--out_dir', out_dir, '--frames', '9', '--size', '64x64',
            '--k', '3', '--overwrite',
        ])[0],
    )

    # Corrupt 1 byte of video_step_noise_f32.npy -> exit 3 naming file/sha256.
    p = os.path.join(out_dir, protocol.VIDEO_STEP_NOISE_FILE)
    with open(p, 'r+b') as f:
      f.seek(-1, os.SEEK_END)
      b = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes([b[0] ^ 0x01]))
    code, _, err = self._run(['--out_dir', out_dir, '--verify'])
    self.assertEqual(3, code)
    self.assertIn('video_step_noise_f32.npy', err)
    self.assertIn('sha256', err)
    code, out, _ = self._run(['--out_dir', out_dir, '--verify_regenerate'])
    self.assertEqual(3, code)
    self.assertIn('REGENERATE_MISMATCH', out)

  def test_usage_errors(self):
    d = os.path.join(self.tmp, 'u')
    for argv in (
        ['--out_dir', d, '--profile', 'f25_512x768', '--frames', '9'],
        ['--out_dir', d, '--frames', '9'],
        ['--out_dir', d, '--frames', '10', '--size', '64x64'],
        ['--out_dir', d, '--frames', '9', '--size', 'bad'],
        ['--out_dir', d, '--k', '0'],
        ['--out_dir', d, '--verify', '--profile', 'f25_512x768'],
    ):
      with self.subTest(argv=argv):
        code, _, _ = self._run(argv)
        self.assertEqual(2, code)


if __name__ == '__main__':
  unittest.main()
