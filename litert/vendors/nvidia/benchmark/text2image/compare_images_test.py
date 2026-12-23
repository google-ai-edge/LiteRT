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
import json
import math
import os
import statistics
import tempfile
from typing import Any
import unittest

import numpy as np
from PIL import Image
from skimage import metrics

from litert.vendors.nvidia.benchmark.text2image import compare_images
from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_testing

_SIZE = 32
_C1 = (0.01 * 255) ** 2
_C2 = (0.03 * 255) ** 2


def _random_image(seed: int, height: int = _SIZE, width: int = _SIZE):
  rng = np.random.default_rng(seed)
  return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _noisy(image, seed: int, amplitude: int):
  """The image with uniform noise of up to +-amplitude, clipped to 8 bit."""
  rng = np.random.default_rng(seed)
  noise = rng.integers(-amplitude, amplitude + 1, image.shape)
  return np.clip(image.astype(np.int64) + noise, 0, 255).astype(np.uint8)


def _brute_force_ssim(first, second) -> float:
  """SSIM written as plain loops over every 7x7 window."""
  channel_means = []
  for channel in range(3):
    x = first[:, :, channel].astype(np.float64)
    y = second[:, :, channel].astype(np.float64)
    values = []
    for top in range(x.shape[0] - 6):
      for left in range(x.shape[1] - 6):
        window_x = x[top : top + 7, left : left + 7].reshape(-1)
        window_y = y[top : top + 7, left : left + 7].reshape(-1)
        mean_x = window_x.mean()
        mean_y = window_y.mean()
        variance_x = window_x.var(ddof=1)
        variance_y = window_y.var(ddof=1)
        covariance = np.cov(window_x, window_y, ddof=1)[0, 1]
        values.append(
            (2 * mean_x * mean_y + _C1)
            * (2 * covariance + _C2)
            / ((mean_x**2 + mean_y**2 + _C1) * (variance_x + variance_y + _C2))
        )
    channel_means.append(np.mean(values))
  return float(np.mean(channel_means))


class MetricsTest(unittest.TestCase):

  def test_identical_images(self):
    image = _random_image(1)
    self.assertEqual(0.0, compare_images.mse(image, image.copy()))
    self.assertIsNone(compare_images.psnr_db(0.0))
    self.assertEqual(1.0, compare_images.ssim(image, image.copy()))

  def test_constant_difference(self):
    base = np.random.default_rng(2).integers(0, 200, (_SIZE, _SIZE, 3))
    for difference in (1, 7, 40):
      with self.subTest(difference=difference):
        first = base.astype(np.uint8)
        second = (base + difference).astype(np.uint8)
        error = compare_images.mse(first, second)
        self.assertEqual(float(difference**2), error)
        psnr = compare_images.psnr_db(error)
        self.assertIsNotNone(psnr)
        self.assertAlmostEqual(
            10 * math.log10(255**2 / difference**2), psnr, places=12
        )
        # The order does not matter, although uint8 cannot hold a negative
        # difference.
        self.assertEqual(error, compare_images.mse(second, first))

  def test_ssim_of_two_constant_images(self):
    for a, b in ((100, 100), (100, 140), (0, 255), (10, 0)):
      with self.subTest(a=a, b=b):
        first = np.full((16, 20, 3), a, dtype=np.uint8)
        second = np.full((16, 20, 3), b, dtype=np.uint8)
        self.assertAlmostEqual(
            (2 * a * b + _C1) / (a * a + b * b + _C1),
            compare_images.ssim(first, second),
            places=12,
        )

  def test_ssim_equals_a_brute_force_window_loop(self):
    for seed, (height, width) in enumerate(((12, 10), (7, 7), (9, 23))):
      with self.subTest(height=height, width=width):
        first = _random_image(seed, height, width)
        second = _noisy(first, seed + 100, 30)
        self.assertAlmostEqual(
            _brute_force_ssim(first, second),
            compare_images.ssim(first, second),
            delta=1e-9,
        )
    unrelated = _random_image(50, 12, 10), _random_image(51, 12, 10)
    self.assertAlmostEqual(
        _brute_force_ssim(*unrelated),
        compare_images.ssim(*unrelated),
        delta=1e-9,
    )

  def test_ssim_is_symmetric_and_drops_with_noise(self):
    image = _random_image(3)
    slightly = _noisy(image, 4, 4)
    heavily = _noisy(image, 5, 80)
    self.assertEqual(
        compare_images.ssim(image, slightly),
        compare_images.ssim(slightly, image),
    )
    self.assertLess(
        compare_images.ssim(image, heavily),
        compare_images.ssim(image, slightly),
    )
    self.assertLess(compare_images.ssim(image, slightly), 1.0)

  def test_ssim_matches_skimage(self):
    for seed, (height, width) in enumerate(((40, 33), (64, 64), (7, 9))):
      with self.subTest(height=height, width=width):
        first = _random_image(seed + 10, height, width)
        second = _noisy(first, seed + 20, 25)
        expected = metrics.structural_similarity(
            first, second, channel_axis=2, data_range=255
        )
        self.assertAlmostEqual(
            float(expected), compare_images.ssim(first, second), delta=1e-6
        )

  def test_ssim_rejects_unusable_shapes(self):
    with self.assertRaisesRegex(ValueError, 'shapes differ'):
      compare_images.ssim(_random_image(1, 8, 8), _random_image(1, 8, 9))
    with self.assertRaisesRegex(ValueError, 'sides >= 7'):
      compare_images.ssim(_random_image(1, 6, 20), _random_image(2, 6, 20))

  def test_sheet_size(self):
    self.assertEqual((4 * 20, 3 * 36), compare_images.sheet_size(10, 20, 4))
    self.assertEqual((4 * 20, 36), compare_images.sheet_size(4, 20, 4))
    self.assertEqual((256, 5 * 272), compare_images.sheet_size(5, 256, 1))


class CompareImagesTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.out_dir = os.path.join(self.tmp, 'compare out')
    # 2 warm-up images and 10 timed ones.
    self.images = [_random_image(index) for index in range(12)]

  def make_run(self, name: str, images, mode: str = 'eager', **changes) -> str:
    """Writes a run directory with these images; returns its path."""
    run_dir = os.path.join(self.tmp, name)
    result = t2i_testing.make_result(
        mode=mode, height=_SIZE, num_warmup=2, num_timed=len(images) - 2
    )
    for record, pixels in zip(result['images'], images):
      path = os.path.join(run_dir, record['png'])
      os.makedirs(os.path.dirname(path), exist_ok=True)
      Image.fromarray(pixels).save(path)
      record['png_sha256'] = t2i_protocol.sha256_file(path)
    for change in changes.values():
      change(result)
    t2i_result.write_json_atomic(os.path.join(run_dir, 'result.json'), result)
    return run_dir

  def run_main(self, *argv: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = compare_images.main(list(argv))
    return status, stdout.getvalue(), stderr.getvalue()

  def compare(
      self, reference: str, *tests: str, extra=()
  ) -> tuple[int, str, str]:
    argv = ['--ref', reference, '--out_dir', self.out_dir, *extra]
    for test in tests:
      argv += ['--test', test]
    return self.run_main(*argv)

  def document(self, name: str) -> dict[str, Any]:
    with open(os.path.join(self.out_dir, name), encoding='utf-8') as f:
      return json.load(f)


class OutputsTest(CompareImagesTestCase):

  def test_compare_document_and_summary(self):
    test_images = list(self.images)
    for index in (4, 7, 9):
      test_images[index] = _noisy(self.images[index], index, 5 * index)
    reference = self.make_run('ref run', self.images)
    test = self.make_run('test run', test_images, mode='trt_demo')
    status, stdout, stderr = self.compare(reference, test)
    self.assertEqual(0, status, stderr)
    name = (
        'compare__torch-trt_demo-flux2-klein-4b-32x32-t256-ga-none'
        '__vs__torch-eager-flux2-klein-4b-32x32-t256-ga-none.json'
    )
    self.assertIn(os.path.join(self.out_dir, name), stdout)
    document = self.document(name)
    self.assertEqual(
        {
            'schema',
            'created_utc',
            'include_warmup',
            'ref',
            'test',
            'pairs',
            'summary',
        },
        set(document),
    )
    self.assertEqual('t2i-bench-compare/1', document['schema'])
    self.assertFalse(document['include_warmup'])
    for key, run_dir in (('ref', reference), ('test', test)):
      result_path = os.path.join(run_dir, 'result.json')
      with open(result_path) as f:
        result = json.load(f)
      self.assertEqual(
          {
              'config_id': result['run']['config_id'],
              'run_id': result['run']['run_id'],
              'result_path': result_path,
              'result_sha256': t2i_protocol.sha256_file(result_path),
          },
          document[key],
      )
    # Warm-up images 0 and 1 are left out.
    self.assertEqual(
        list(range(2, 12)), [p['index'] for p in document['pairs']]
    )

    psnr_values = []
    ssim_values = []
    for pair in document['pairs']:
      index = pair['index']
      first = self.images[index].astype(np.float64)
      second = test_images[index].astype(np.float64)
      error = float(np.mean((first - second) ** 2))
      self.assertEqual(index, pair['seed'])
      self.assertEqual(f'images/img_{index:03d}.png', pair['ref_png'])
      self.assertEqual(f'images/img_{index:03d}.png', pair['test_png'])
      self.assertAlmostEqual(error, pair['mse'], places=9)
      self.assertEqual(index not in (4, 7, 9), pair['identical'])
      expected_ssim = float(
          metrics.structural_similarity(
              self.images[index],
              test_images[index],
              channel_axis=2,
              data_range=255,
          )
      )
      self.assertAlmostEqual(expected_ssim, pair['ssim'], delta=1e-6)
      ssim_values.append(pair['ssim'])
      if pair['identical']:
        self.assertIsNone(pair['psnr_db'])
        self.assertEqual(1.0, pair['ssim'])
      else:
        expected_psnr = 10 * math.log10(255**2 / error)
        self.assertAlmostEqual(expected_psnr, pair['psnr_db'], places=9)
        psnr_values.append(pair['psnr_db'])
    self.assertEqual(
        {
            'n': 10,
            'n_identical': 7,
            'psnr_db': {
                'median': statistics.median(psnr_values),
                'min': min(psnr_values),
            },
            'ssim': {
                'median': statistics.median(ssim_values),
                'min': min(ssim_values),
            },
        },
        document['summary'],
    )
    self.assertLess(document['summary']['ssim']['min'], 1.0)

  def test_all_identical(self):
    reference = self.make_run('ref', self.images)
    test = self.make_run('test', self.images, mode='trt_fp16')
    self.assertEqual(0, self.compare(reference, test)[0])
    (name,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    summary = self.document(name)['summary']
    self.assertEqual(
        {
            'n': 10,
            'n_identical': 10,
            'psnr_db': {'median': None, 'min': None},
            'ssim': {'median': 1.0, 'min': 1.0},
        },
        summary,
    )

  def test_include_warmup(self):
    reference = self.make_run('ref', self.images)
    test = self.make_run('test', self.images, mode='trt_fp16')
    self.assertEqual(
        0, self.compare(reference, test, extra=['--include_warmup'])[0]
    )
    (name,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    document = self.document(name)
    self.assertTrue(document['include_warmup'])
    self.assertEqual(list(range(12)), [p['index'] for p in document['pairs']])
    self.assertEqual('warmup', document['pairs'][0]['kind'])

  def test_sheets_and_side_by_side(self):
    reference = self.make_run('ref', self.images)
    first = self.make_run('first', self.images, mode='trt_demo')
    second = self.make_run('second', self.images, mode='trt_fp16')
    status, _, stderr = self.compare(
        reference, first, second, extra=['--thumb', '20', '--columns', '4']
    )
    self.assertEqual(0, status, stderr)
    names = sorted(os.listdir(self.out_dir))
    sheets = [name for name in names if name.startswith('sheet__')]
    self.assertEqual(
        [
            f'sheet__torch-{mode}-flux2-klein-4b-32x32-t256-ga-none.png'
            for mode in ('eager', 'trt_demo', 'trt_fp16')
        ],
        sheets,
    )
    # 10 timed images in rows of 4: 3 rows of 20 pixels plus a label strip.
    for name in sheets:
      with Image.open(os.path.join(self.out_dir, name)) as sheet:
        self.assertEqual((4 * 20, 3 * (20 + 16)), sheet.size)
    self.assertEqual(2, len([n for n in names if n.startswith('compare__')]))
    with Image.open(os.path.join(self.out_dir, 'side_by_side.png')) as image:
      width, height = image.size
      self.assertEqual(3 * 20, width)  # One column per run.
      self.assertGreater(height, 10 * 20)  # Ten rows below the headers.
      # The first row of thumbnails is not blank.
      rows = np.asarray(image.convert('RGB'))[height - 10 * 20 :]
      self.assertGreater(float(rows.std()), 10.0)
    # The first thumbnail of the reference sheet is image 2, resized.
    with Image.open(os.path.join(self.out_dir, sheets[0])) as sheet:
      cell = np.asarray(sheet.convert('RGB'))[:20, :20]
    expected = np.asarray(Image.fromarray(self.images[2]).resize((20, 20)))
    np.testing.assert_array_equal(expected, cell)

  def test_rgba_input_is_compared_as_rgb(self):
    reference = self.make_run('ref', self.images)
    test = self.make_run('test', self.images, mode='trt_fp16')
    with open(os.path.join(test, 'result.json')) as f:
      result = json.load(f)
    for record, pixels in zip(result['images'], self.images):
      alpha = np.full(pixels.shape[:2] + (1,), 77, dtype=np.uint8)
      path = os.path.join(test, record['png'])
      Image.fromarray(np.concatenate([pixels, alpha], axis=2)).save(path)
      with Image.open(path) as rgba:
        self.assertEqual('RGBA', rgba.mode)
      record['png_sha256'] = t2i_protocol.sha256_file(path)
    t2i_result.write_json_atomic(os.path.join(test, 'result.json'), result)
    status, _, stderr = self.compare(reference, test)
    self.assertEqual(0, status, stderr)
    (name,) = [n for n in os.listdir(self.out_dir) if n.endswith('.json')]
    self.assertEqual(10, self.document(name)['summary']['n_identical'])

  def test_two_test_runs_of_one_configuration_get_distinct_files(self):
    reference = self.make_run('ref', self.images)
    first = self.make_run('first', self.images, mode='trt_demo')
    second = self.make_run('second', self.images, mode='trt_demo')
    self.assertEqual(0, self.compare(reference, first, second)[0])
    stem = (
        'compare__torch-trt_demo-flux2-klein-4b-32x32-t256-ga-none'
        '__vs__torch-eager-flux2-klein-4b-32x32-t256-ga-none'
    )
    names = sorted(n for n in os.listdir(self.out_dir) if n.endswith('.json'))
    self.assertEqual([f'{stem}.json', f'{stem}__2.json'], names)
    self.assertEqual(
        os.path.join(second, 'result.json'),
        self.document(f'{stem}__2.json')['test']['result_path'],
    )


class NotComparableTest(CompareImagesTestCase):

  def assert_not_comparable(self, test: str, message: str, reference=None):
    reference = reference or self.make_run('ref', self.images)
    status, stdout, stderr = self.compare(reference, test)
    self.assertEqual(3, status)
    self.assertIn(message, stderr)
    self.assertEqual('', stdout)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_different_latent_file(self):
    def other_latents(result):
      result['inputs']['latents']['sha256'] = 'f' * 64

    test = self.make_run('test', self.images, change=other_latents)
    self.assert_not_comparable(test, 'the latents file differs')

  def test_different_prompt_file(self):
    def other_prompts(result):
      result['inputs']['prompts']['sha256'] = 'e' * 64

    test = self.make_run('test', self.images, change=other_prompts)
    self.assert_not_comparable(test, 'the prompts file differs')

  def test_different_seed(self):
    def other_seed(result):
      result['images'][5]['seed'] = 105

    test = self.make_run('test', self.images, change=other_seed)
    self.assert_not_comparable(test, 'image 5: seed is 5 in')

  def test_different_size(self):
    def other_size(result):
      result['config']['height'] = 64
      result['config']['width'] = 64

    test = self.make_run('test', self.images, change=other_size)
    self.assert_not_comparable(test, 'height is 32 in')

  def test_png_of_another_size(self):
    images = list(self.images)
    images[6] = _random_image(6, 16, 16)
    test = self.make_run('test', images)
    self.assert_not_comparable(test, 'image 6: the size is 32x32 in')

  def test_different_steps_and_text_length(self):
    def other_text_length(result):
      result['config']['max_sequence_length'] = 512

    test = self.make_run('test', self.images, change=other_text_length)
    self.assert_not_comparable(test, 'max_sequence_length is 256 in')

  def test_different_model(self):
    # X23
    def flux3(result):
      result['config']['model'] = 'flux3-image-klein'
      result['config']['max_sequence_length'] = 80
      result['config']['steps'] = 16
      result['config']['guidance_scale'] = None
      for image in result['images']:
        image['denoise_step_ms'] = [10.0] * 16
        image['total_ms'] = (
            image['text_encode_ms'] + 160.0 + image['vae_decode_ms']
        )
      result['summary'] = t2i_result.expected_summary(result)

    test = self.make_run('flux3', self.images, change=flux3)
    self.assert_not_comparable(test, 'model is flux2-klein-4b in')

  def test_failed_run(self):
    def failed(result):
      result['status'] = 'failed'
      result['error'] = t2i_result.error_record(
          'generate', RuntimeError('out of memory')
      )

    test = self.make_run('test', self.images, change=failed)
    self.assert_not_comparable(test, 'the run failed (out of memory)')
    # A failed reference is refused as well.
    good = self.make_run('good', self.images)
    self.assert_not_comparable(good, 'the run failed', reference=test)

  def test_missing_png(self):
    test = self.make_run('test', self.images)
    os.remove(os.path.join(test, 'images', 'img_008.png'))
    self.assert_not_comparable(test, 'img_008.png: the image file is missing')

  def test_png_changed_after_the_run(self):
    test = self.make_run('test', self.images)
    Image.fromarray(_random_image(99)).save(
        os.path.join(test, 'images', 'img_003.png')
    )
    self.assert_not_comparable(test, 'is not the one the run wrote')

  def _spoil_png(self, run_dir: str, name: str, content: bytes) -> None:
    """Replaces a PNG and records the new file as the one the run wrote."""
    path = os.path.join(run_dir, 'images', name)
    with open(path, 'wb') as f:
      f.write(content)
    result_path = os.path.join(run_dir, 'result.json')
    with open(result_path, encoding='utf-8') as f:
      result = json.load(f)
    for record in result['images']:
      if record['png'].endswith(name):
        record['png_sha256'] = t2i_protocol.sha256_file(path)
    t2i_result.write_json_atomic(result_path, result)

  def test_png_that_cannot_be_decoded(self):
    with open(
        os.path.join(
            self.make_run('good', self.images), 'images', 'img_004.png'
        ),
        'rb',
    ) as f:
      valid = f.read()
    cases = {
        'truncated': valid[:60],
        'header only': valid[:33],
        'not an image': b'this is not an image\n',
        'empty': b'',
    }
    for number, (name, content) in enumerate(cases.items()):
      with self.subTest(name):
        test = self.make_run(f'test{number}', self.images)
        self._spoil_png(test, 'img_004.png', content)
        reference = self.make_run(f'reference{number}', self.images)
        status, _, stderr = self.compare(reference, test)
        self.assertEqual(3, status, stderr)
        self.assertIn('img_004.png: cannot be decoded as an image', stderr)
        self.assertIn(test, stderr)
        self.assertNotIn('Traceback', stderr)
        # The same damage in the reference run.
        status, _, stderr = self.compare(test, reference)
        self.assertEqual(3, status, stderr)
        self.assertIn('img_004.png: cannot be decoded as an image', stderr)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_png_that_cannot_be_read(self):
    if os.geteuid() == 0:
      self.skipTest('root reads files without permissions')
    test = self.make_run('test', self.images)
    path = os.path.join(test, 'images', 'img_005.png')
    os.chmod(path, 0)
    self.addCleanup(os.chmod, path, 0o644)
    status, _, stderr = self.compare(
        self.make_run('reference', self.images), test
    )
    self.assertEqual(3, status, stderr)
    self.assertIn('img_005.png', stderr)
    self.assertNotIn('Traceback', stderr)

  def test_out_dir_that_is_a_file(self):
    reference = self.make_run('reference', self.images)
    test = self.make_run('test', self.images)
    self.out_dir = os.path.join(self.tmp, 'a file')
    with open(self.out_dir, 'w', encoding='utf-8') as f:
      f.write('kept')
    for out_dir in (self.out_dir, os.path.join(self.out_dir, 'below')):
      with self.subTest(out_dir=out_dir):
        status, _, stderr = self.run_main(
            '--ref', reference, '--test', test, '--out_dir', out_dir
        )
        self.assertEqual(3, status, stderr)
        self.assertIn('compare_images: error:', stderr)
        self.assertIn(self.out_dir, stderr)
        self.assertNotIn('Traceback', stderr)
    with open(self.out_dir, encoding='utf-8') as f:
      self.assertEqual('kept', f.read())

  def test_run_with_fewer_images(self):
    test = self.make_run('test', self.images[:8])
    self.assert_not_comparable(test, 'has no image 8')

  def test_missing_or_invalid_result(self):
    self.assert_not_comparable(
        os.path.join(self.tmp, 'no such run'), 'cannot use the run'
    )
    test = self.make_run('test', self.images)
    with open(os.path.join(test, 'result.json'), 'w') as f:
      f.write('{"schema": "t2i-bench-result/1"}')
    self.assert_not_comparable(test, 'invalid result')

  def test_usage_errors(self):
    self.assertEqual(2, self.run_main('--ref', 'a', '--out_dir', 'o')[0])
    self.assertEqual(
        2,
        self.run_main(
            '--ref', 'a', '--test', 'b', '--out_dir', 'o', '--columns', '0'
        )[0],
    )
    status, stdout, _ = self.run_main('--help')
    self.assertEqual(0, status)
    self.assertIn('--include_warmup', stdout)


if __name__ == '__main__':
  unittest.main()
