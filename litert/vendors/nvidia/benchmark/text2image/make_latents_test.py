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
import hashlib
import io
import json
import os
import tempfile
from typing import Any
import unittest
from unittest import mock

import numpy as np
import torch

from litert.vendors.nvidia.benchmark.text2image import make_latents
from litert.vendors.nvidia.benchmark.text2image import t2i_protocol


def _run(*argv: str) -> tuple[int, str, str]:
  """Runs make_latents.main; returns (exit status, stdout, stderr)."""
  stdout = io.StringIO()
  stderr = io.StringIO()
  with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
    status = make_latents.main(list(argv))
  return status, stdout.getvalue(), stderr.getvalue()


def _read(path: str) -> bytes:
  with open(path, 'rb') as f:
    return f.read()


def _flip_last_byte(path: str) -> None:
  content = bytearray(_read(path))
  content[-1] ^= 0x01
  with open(path, 'wb') as f:
    f.write(bytes(content))


class MakeLatentsTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.out_dir = os.path.join(temporary.name, 'latents dir')

  def manifest(self) -> dict[str, Any]:
    with open(os.path.join(self.out_dir, 'latents_manifest.json')) as f:
      return json.load(f)


class PatternTest(MakeLatentsTestCase):

  def test_pattern_formula_and_token_major_layout(self):
    status, _, stderr = _run(
        '--out_dir',
        self.out_dir,
        '--pattern',
        '--resolutions',
        '32x48',
        '--k',
        '3',
    )
    self.assertEqual(0, status, stderr)
    path = os.path.join(self.out_dir, 'pattern_h32_w48_k3.npy')
    x = np.load(path, allow_pickle=False)
    grid_height, grid_width = 2, 3
    self.assertEqual((3, 128, grid_height, grid_width), x.shape)
    self.assertEqual(np.dtype('<f4'), x.dtype)
    k, p, i, j = np.meshgrid(
        np.arange(3),
        np.arange(128),
        np.arange(grid_height),
        np.arange(grid_width),
        indexing='ij',
    )
    expected = k * 524288 + p * 4096 + i * 64 + j
    np.testing.assert_array_equal(expected, x.astype(np.int64))
    for index in range(3):
      packed = x[index].reshape(128, grid_height * grid_width).transpose(1, 0)
      self.assertEqual((grid_height * grid_width, 128), packed.shape)
      for row in range(grid_height):
        for column in range(grid_width):
          np.testing.assert_array_equal(
              index * 524288 + np.arange(128) * 4096 + row * 64 + column,
              packed[row * grid_width + column].astype(np.int64),
          )

  def test_pattern_needs_no_rng_and_is_stable(self):
    self.assertEqual(
        0,
        _run(
            '--out_dir',
            self.out_dir,
            '--pattern',
            '--resolutions',
            '32x32',
            '--k',
            '2',
        )[0],
    )
    path = os.path.join(self.out_dir, 'pattern_h32_w32_k2.npy')
    first = _read(path)
    status, stdout, _ = _run(
        '--out_dir',
        self.out_dir,
        '--pattern',
        '--resolutions',
        '32x32',
        '--k',
        '2',
    )
    self.assertEqual(0, status)
    self.assertIn('UNCHANGED', stdout)
    self.assertEqual(first, _read(path))
    entry = self.manifest()['files'][0]
    self.assertEqual('pattern', entry['kind'])
    self.assertEqual(hashlib.sha256(first).hexdigest(), entry['sha256'])

  def test_repeated_resolution_is_written_and_listed_once(self):
    status, stdout, stderr = _run(
        '--out_dir',
        self.out_dir,
        '--pattern',
        '--resolutions',
        '32x32,48x32,32x32',
        '--k',
        '2',
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual(2, stdout.count('WROTE'))
    self.assertEqual(
        ['pattern_h32_w32_k2.npy', 'pattern_h48_w32_k2.npy'],
        [entry['file'] for entry in self.manifest()['files']],
    )
    status, stdout, stderr = _run('--out_dir', self.out_dir, '--verify')
    self.assertEqual(0, status, stdout + stderr)
    self.assertEqual(2, stdout.count('VERIFY_OK'))
    self.assertEqual(
        [(32, 32), (64, 32)],
        make_latents.parse_resolutions('32x32, 64x32,32x32,64x32'),
    )

  def test_pattern_rejects_sizes_it_cannot_encode(self):
    status, _, stderr = _run(
        '--out_dir',
        self.out_dir,
        '--pattern',
        '--resolutions',
        '32x32',
        '--k',
        '17',
    )
    self.assertEqual(2, status)
    self.assertIn('k <= 16', stderr)
    self.assertFalse(os.path.exists(self.out_dir))


class RandomTest(MakeLatentsTestCase):

  def _generate(self, out_dir: str, *extra: str) -> tuple[int, str, str]:
    return _run(
        '--out_dir', out_dir, '--resolutions', '64x64', '--k', '8', *extra
    )

  def test_file_format_and_values(self):
    status, _, stderr = self._generate(self.out_dir)
    self.assertEqual(0, status, stderr)
    path = os.path.join(self.out_dir, 'init_latents_h64_w64_k8.npy')
    header = t2i_protocol.read_npy_header(path)
    self.assertEqual((1, 0), header.version)
    self.assertEqual('<f4', header.descr)
    self.assertFalse(header.fortran_order)
    self.assertEqual((8, 128, 4, 4), header.shape)
    x = np.load(path, allow_pickle=False)

    generator = torch.Generator(device='cpu').manual_seed(5)
    slice_5 = torch.randn(
        (1, 128, 4, 4), generator=generator, dtype=torch.float32
    )
    np.testing.assert_array_equal(slice_5[0].numpy(), x[5])

    for first in range(8):
      for second in range(first + 1, 8):
        self.assertFalse(np.array_equal(x[first], x[second]))
    self.assertAlmostEqual(0.0, float(x.mean()), delta=0.05)
    self.assertAlmostEqual(1.0, float(x.std()), delta=0.05)

  def test_second_generation_is_byte_identical(self):
    other_dir = self.out_dir + ' again'
    self.assertEqual(0, self._generate(self.out_dir)[0])
    self.assertEqual(0, self._generate(other_dir)[0])
    name = 'init_latents_h64_w64_k8.npy'
    self.assertEqual(
        _read(os.path.join(self.out_dir, name)),
        _read(os.path.join(other_dir, name)),
    )

  def test_rerun_leaves_identical_file_untouched(self):
    self.assertEqual(0, self._generate(self.out_dir)[0])
    path = os.path.join(self.out_dir, 'init_latents_h64_w64_k8.npy')
    before = os.stat(path)
    status, stdout, _ = self._generate(self.out_dir)
    self.assertEqual(0, status)
    self.assertIn(f'UNCHANGED {path}', stdout)
    after = os.stat(path)
    self.assertEqual(before.st_ino, after.st_ino)
    self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)

  def test_different_existing_content_needs_overwrite(self):
    self.assertEqual(0, self._generate(self.out_dir)[0])
    path = os.path.join(self.out_dir, 'init_latents_h64_w64_k8.npy')
    original = _read(path)
    _flip_last_byte(path)
    corrupted = _read(path)
    status, _, stderr = self._generate(self.out_dir)
    self.assertEqual(3, status)
    self.assertIn('exists with different content', stderr)
    self.assertEqual(corrupted, _read(path))
    self.assertEqual(0, self._generate(self.out_dir, '--overwrite')[0])
    self.assertEqual(original, _read(path))

  def test_repeated_resolution_of_random_files(self):
    status, _, stderr = _run(
        '--out_dir', self.out_dir, '--resolutions', '32x32,32x32', '--k', '2'
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual(1, len(self.manifest()['files']))
    self.assertEqual(0, _run('--out_dir', self.out_dir, '--verify')[0])
    self.assertEqual(
        0, _run('--out_dir', self.out_dir, '--verify_regenerate')[0]
    )

  def test_default_k_at_256(self):
    status, _, stderr = _run(
        '--out_dir', self.out_dir, '--resolutions', '256x256'
    )
    self.assertEqual(0, status, stderr)
    path = os.path.join(self.out_dir, 'init_latents_h256_w256_k16.npy')
    x = np.load(path, allow_pickle=False)
    self.assertEqual((16, 128, 16, 16), x.shape)
    self.assertEqual(16 * 128 * 16 * 16 * 4, x.nbytes)
    manifest = self.manifest()
    self.assertEqual('t2i-latents/1', manifest['schema'])
    self.assertEqual(torch.__version__, manifest['torch_version'])
    self.assertEqual(np.__version__, manifest['numpy_version'])
    self.assertIn('manual_seed(k)', manifest['generator'])
    self.assertEqual(1, len(manifest['files']))
    entry = manifest['files'][0]
    content = _read(path)
    self.assertEqual(
        {
            'file': 'init_latents_h256_w256_k16.npy',
            'kind': 'random',
            'height': 256,
            'width': 256,
            'k': 16,
            'shape': [16, 128, 16, 16],
            'bytes': len(content),
            'sha256': hashlib.sha256(content).hexdigest(),
        },
        entry,
    )


class VerifyTest(MakeLatentsTestCase):

  def _populate(self) -> list[str]:
    """Writes two random files and one pattern file; returns random names."""
    self.assertEqual(
        0,
        _run(
            '--out_dir',
            self.out_dir,
            '--resolutions',
            '32x32,64x32',
            '--k',
            '4',
        )[0],
    )
    self.assertEqual(
        0,
        _run(
            '--out_dir',
            self.out_dir,
            '--pattern',
            '--resolutions',
            '32x32',
            '--k',
            '4',
        )[0],
    )
    return ['init_latents_h32_w32_k4.npy', 'init_latents_h64_w32_k4.npy']

  def test_manifest_keeps_random_and_pattern_entries(self):
    random_names = self._populate()
    self.assertEqual(
        sorted(random_names + ['pattern_h32_w32_k4.npy']),
        [entry['file'] for entry in self.manifest()['files']],
    )

  def test_verify_passes_then_fails_after_corruption(self):
    random_names = self._populate()
    status, stdout, _ = _run('--out_dir', self.out_dir, '--verify')
    self.assertEqual(0, status)
    self.assertEqual(3, stdout.count('VERIFY_OK'))
    _flip_last_byte(os.path.join(self.out_dir, random_names[1]))
    status, stdout, _ = _run('--out_dir', self.out_dir, '--verify')
    self.assertEqual(3, status)
    self.assertEqual(2, stdout.count('VERIFY_OK'))
    self.assertIn(f'VERIFY_FAIL {random_names[1]}', stdout)

  def test_verify_fails_without_manifest(self):
    os.makedirs(self.out_dir)
    status, _, stderr = _run('--out_dir', self.out_dir, '--verify')
    self.assertEqual(3, status)
    self.assertIn('no latent manifest', stderr)

  def test_verify_regenerate_matches_each_random_file(self):
    random_names = self._populate()
    status, stdout, _ = _run('--out_dir', self.out_dir, '--verify_regenerate')
    self.assertEqual(0, status)
    lines = [
        line for line in stdout.splitlines() if line.startswith('REGENERATE_')
    ]
    self.assertEqual(
        [f'REGENERATE_MATCH {name}' for name in random_names], lines
    )

  def test_verify_regenerate_reports_other_values(self):
    random_names = self._populate()
    # A file with other values but a consistent manifest: --verify passes and
    # only the regeneration can tell.
    path = os.path.join(self.out_dir, random_names[0])
    np.save(path, np.zeros((4, 128, 2, 2), dtype='<f4'), allow_pickle=False)
    entries = self.manifest()['files']
    for entry in entries:
      if entry['file'] == random_names[0]:
        entry['sha256'] = hashlib.sha256(_read(path)).hexdigest()
        entry['bytes'] = os.path.getsize(path)
    t2i_protocol.write_manifest(self.out_dir, entries, {})
    status, stdout, _ = _run('--out_dir', self.out_dir, '--verify_regenerate')
    self.assertEqual(3, status)
    self.assertIn(f'REGENERATE_MISMATCH {random_names[0]}', stdout)
    self.assertIn(f'REGENERATE_MATCH {random_names[1]}', stdout)


class NumpyAgreementTest(MakeLatentsTestCase):

  def test_header_and_slices_agree_with_numpy(self):
    os.makedirs(self.out_dir)
    path = os.path.join(self.out_dir, 'saved.npy')
    values = np.random.default_rng(7).standard_normal((3, 128, 2, 5))
    np.save(path, values.astype('<f4'), allow_pickle=False)
    loaded = np.load(path, allow_pickle=False)
    header = t2i_protocol.read_npy_header(path)
    self.assertEqual(loaded.shape, header.shape)
    self.assertEqual(loaded.dtype.str, header.descr)
    self.assertEqual(np.isfortran(loaded), header.fortran_order)
    self.assertEqual(loaded.tobytes(), _read(path)[header.data_offset :])
    t2i_protocol.check_latents_file(path, 32, 80, 3)
    for k in range(3):
      values_k = t2i_protocol.read_npy_f4_slice(path, header, k)
      np.testing.assert_array_equal(
          loaded[k].reshape(-1), np.frombuffer(values_k, dtype='<f4')
      )


class UsageTest(MakeLatentsTestCase):

  def test_usage_errors_exit_2(self):
    for argv in (
        (),
        ('--out_dir', self.out_dir, '--resolutions', '250x256'),
        ('--out_dir', self.out_dir, '--resolutions', '256'),
        ('--out_dir', self.out_dir, '--k', '0'),
        ('--out_dir', self.out_dir, '--pattern', '--verify'),
    ):
      with self.subTest(argv=argv):
        self.assertEqual(2, _run(*argv)[0])
    self.assertFalse(os.path.exists(self.out_dir))

  def test_missing_torch_is_reported_without_traceback(self):
    with mock.patch.object(
        make_latents,
        'write_random_files',
        autospec=True,
        side_effect=ModuleNotFoundError("No module named 'torch'"),
    ):
      status, _, stderr = _run('--out_dir', self.out_dir)
    self.assertEqual(3, status)
    self.assertIn('random latents need torch and NumPy', stderr)
    self.assertIn("No module named 'torch'", stderr)

  def test_help_exits_0(self):
    status, stdout, _ = _run('--help')
    self.assertEqual(0, status)
    self.assertIn('--verify_regenerate', stdout)


if __name__ == '__main__':
  unittest.main()
