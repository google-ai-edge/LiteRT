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
"""Compares the images of benchmark runs: PSNR, SSIM and contact sheets.

  compare_images.py --ref RUN_DIR --test RUN_DIR [--test RUN_DIR]...
                    --out_dir DIR [--include_warmup] [--thumb 256]
                    [--columns 4]

Images are paired by index. Two runs are comparable only if they generated
the same thing: same model, image size, text length and step count, same prompt
file and latent file (by sha256) and, per image, the same seed, prompt index
and latent slice. Anything else is an error (exit 3) that names the first
difference; a failed run or a missing PNG is an error too, never a skip.

Per pair, over 8-bit RGB:
  mse       mean squared difference
  psnr_db   10 * log10(255^2 / mse); null for identical images
  ssim      structural similarity with a 7x7 uniform window over all fully
            contained positions, K1 = 0.01, K2 = 0.03, L = 255, sample
            variance and covariance, averaged over positions and then over
            the three channels (the defaults of
            skimage.metrics.structural_similarity with channel_axis=2 and
            data_range=255)

Written to --out_dir:
  compare__<test config id>__vs__<ref config id>.json   one per test run
  sheet__<config id>.png      thumbnails of one run, labelled with the index
  side_by_side.png            one row per image, one column per run

Warm-up images are left out unless --include_warmup is given.

Exit status: 0 success, 2 usage, 3 the runs are not comparable, an image
cannot be read or decoded, or the output cannot be written.
"""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import importlib
import math
import os
import statistics
import sys
from typing import Any

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result

SCHEMA = 't2i-bench-compare/1'
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NOT_COMPARABLE = 3

SSIM_WINDOW = 7
SSIM_K1 = 0.01
SSIM_K2 = 0.03
PIXEL_RANGE = 255.0
# Height of the strip below a thumbnail that holds its index.
LABEL_HEIGHT = 16
# Size of a character of Pillow's default font, for wrapping headers.
_CHARACTER_WIDTH = 6
_LINE_HEIGHT = 12
_BACKGROUND = (255, 255, 255)
_TEXT_COLOR = (0, 0, 0)
_CONFIG_KEYS = ('model', 'height', 'width', 'max_sequence_length', 'steps')
_IMAGE_KEYS = ('seed', 'prompt_index', 'latent_slice')


class NotComparableError(Exception):
  """Two runs did not generate the same images, or a run cannot be used."""


@dataclasses.dataclass(frozen=True)
class Run:
  """A successful benchmark run and where its files are.

  Attributes:
    run_dir: The run directory.
    result_path: Its `result.json`.
    result_sha256: sha256 of that file.
    result: The validated result.
  """

  run_dir: str
  result_path: str
  result_sha256: str
  result: Mapping[str, Any]

  @property
  def config_id(self) -> str:
    """Configuration id of the run."""
    return self.result['run']['config_id']

  def image(self, index: int) -> Mapping[str, Any] | None:
    """The record of image `index`, or None if the run has none."""
    for image in self.result['images']:
      if image['index'] == index:
        return image
    return None


def load_run(run_dir: str) -> Run:
  """Loads a run directory for comparison.

  Args:
    run_dir: The run directory.

  Returns:
    The loaded Run.

  Raises:
    NotComparableError: If the result is missing or invalid, or the run
      failed.
  """
  result_path = os.path.join(run_dir, t2i_result.RESULT_NAME)
  try:
    result = t2i_result.load_result(result_path)
  except (OSError, ValueError) as e:
    raise NotComparableError(f'{run_dir}: cannot use the run: {e}') from e
  if result['status'] != t2i_result.STATUS_OK:
    raise NotComparableError(
        f'{run_dir}: the run failed ({result["error"]["message"]}); a failed'
        ' run is not compared'
    )
  return Run(
      run_dir=run_dir,
      result_path=os.path.abspath(result_path),
      result_sha256=t2i_protocol.sha256_file(result_path),
      result=result,
  )


def mse(first: Any, second: Any) -> float:
  """Mean squared difference of two uint8 arrays of the same shape."""
  # Loaded by name so usage checks and metadata loading do not require numpy.
  np = importlib.import_module('numpy')

  difference = first.astype(np.float64) - second.astype(np.float64)
  return float(np.mean(difference * difference))


def psnr_db(mean_squared_error: float) -> float | None:
  """Peak signal-to-noise ratio in dB for 8-bit images; None if identical."""
  if mean_squared_error == 0:
    return None
  return 10.0 * math.log10(PIXEL_RANGE * PIXEL_RANGE / mean_squared_error)


def ssim(first: Any, second: Any) -> float:
  """Structural similarity of two `(height, width, 3)` uint8 arrays.

  Args:
    first: One image.
    second: The other image, of the same shape.

  Returns:
    The mean over the three channels of the mean SSIM over all 7x7 windows
    that lie fully inside the image.

  Raises:
    ValueError: If the shapes differ or a side is shorter than the window.
  """
  np = importlib.import_module('numpy')

  if first.shape != second.shape:
    raise ValueError(f'shapes differ: {first.shape} and {second.shape}')
  if first.ndim != 3 or min(first.shape[:2]) < SSIM_WINDOW:
    raise ValueError(
        f'need (height, width, channels) with sides >= {SSIM_WINDOW}, got'
        f' {first.shape}'
    )
  window_elements = SSIM_WINDOW * SSIM_WINDOW
  # Sample (not population) variance and covariance.
  sample_factor = window_elements / (window_elements - 1.0)
  c1 = (SSIM_K1 * PIXEL_RANGE) ** 2
  c2 = (SSIM_K2 * PIXEL_RANGE) ** 2
  channel_values = []
  for channel in range(first.shape[2]):
    x = first[:, :, channel].astype(np.float64)
    y = second[:, :, channel].astype(np.float64)
    mean_x = _window_mean(x)
    mean_y = _window_mean(y)
    variance_x = sample_factor * (_window_mean(x * x) - mean_x * mean_x)
    variance_y = sample_factor * (_window_mean(y * y) - mean_y * mean_y)
    covariance = sample_factor * (_window_mean(x * y) - mean_x * mean_y)
    numerator = (2.0 * mean_x * mean_y + c1) * (2.0 * covariance + c2)
    denominator = (mean_x * mean_x + mean_y * mean_y + c1) * (
        variance_x + variance_y + c2
    )
    channel_values.append(float(np.mean(numerator / denominator)))
  return float(np.mean(channel_values))


def sheet_size(count: int, thumb: int, columns: int) -> tuple[int, int]:
  """Returns `(width, height)` of a contact sheet of `count` thumbnails."""
  rows = max(1, math.ceil(count / columns))
  return columns * thumb, rows * (thumb + LABEL_HEIGHT)


def compare_runs(
    reference: Run, test: Run, include_warmup: bool
) -> dict[str, Any]:
  """Compares the images of a run with those of the reference run.

  Args:
    reference: The run the other is compared against.
    test: The run that is compared.
    include_warmup: Also compare the warm-up images.

  Returns:
    The `t2i-bench-compare/1` document.

  Raises:
    NotComparableError: Naming the first difference that makes the runs not
      comparable, or the image that is missing.
  """
  _check_same_inputs(reference, test)
  pairs = []
  for reference_image in reference.result['images']:
    if reference_image['kind'] != 'timed' and not include_warmup:
      continue
    index = reference_image['index']
    test_image = test.image(index)
    if test_image is None:
      raise NotComparableError(
          f'{test.run_dir}: has no image {index}, which {reference.run_dir} has'
      )
    for key in _IMAGE_KEYS:
      if reference_image[key] != test_image[key]:
        raise NotComparableError(
            f'image {index}: {key} is {reference_image[key]} in'
            f' {reference.run_dir} and {test_image[key]} in {test.run_dir}'
        )
    first = _load_image(reference, reference_image)
    second = _load_image(test, test_image)
    if first.shape != second.shape:
      raise NotComparableError(
          f'image {index}: the size is {first.shape[1]}x{first.shape[0]} in'
          f' {reference.run_dir} and {second.shape[1]}x{second.shape[0]} in'
          f' {test.run_dir}'
      )
    mean_squared_error = mse(first, second)
    pairs.append({
        'index': index,
        'kind': reference_image['kind'],
        'seed': reference_image['seed'],
        'prompt_index': reference_image['prompt_index'],
        'ref_png': reference_image['png'],
        'test_png': test_image['png'],
        'ref_png_sha256': reference_image['png_sha256'],
        'test_png_sha256': test_image['png_sha256'],
        'mse': mean_squared_error,
        'psnr_db': psnr_db(mean_squared_error),
        'identical': mean_squared_error == 0,
        'ssim': ssim(first, second),
    })
  if not pairs:
    raise NotComparableError(
        f'{reference.run_dir}: no images to compare (only warm-up images?)'
    )
  return {
      'schema': SCHEMA,
      'created_utc': t2i_result.utc_now(),
      'include_warmup': include_warmup,
      'ref': _run_record(reference),
      'test': _run_record(test),
      'pairs': pairs,
      'summary': summarize_pairs(pairs),
  }


def summarize_pairs(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  """Summarises the pairs of a comparison.

  Args:
    pairs: The `pairs` of a compare document; at least one.

  Returns:
    `n`, `n_identical`, `psnr_db` (`median` and `min` over the pairs that are
    not identical; both None if all are identical) and `ssim` (`median` and
    `min` over all pairs).
  """
  psnr_values = [pair['psnr_db'] for pair in pairs if not pair['identical']]
  ssim_values = [pair['ssim'] for pair in pairs]
  return {
      'n': len(pairs),
      'n_identical': sum(1 for pair in pairs if pair['identical']),
      'psnr_db': {
          'median': statistics.median(psnr_values) if psnr_values else None,
          'min': min(psnr_values) if psnr_values else None,
      },
      'ssim': {
          'median': statistics.median(ssim_values),
          'min': min(ssim_values),
      },
  }


def write_sheet(
    sheet_run: Run, indices: Sequence[int], path: str, thumb: int, columns: int
) -> None:
  """Writes a grid of thumbnails of a run, each labelled with its index.

  Args:
    sheet_run: The run.
    indices: The images to show, in order.
    path: The PNG file to write.
    thumb: Side of a thumbnail in pixels.
    columns: Thumbnails per row.
  """
  # Loaded by name so usage checks and metadata loading do not require Pillow.
  pil_image = importlib.import_module('PIL.Image')
  pil_image_draw = importlib.import_module('PIL.ImageDraw')
  pil_image_font = importlib.import_module('PIL.ImageFont')

  sheet = pil_image.new(
      'RGB', sheet_size(len(indices), thumb, columns), _BACKGROUND
  )
  draw = pil_image_draw.Draw(sheet)
  font = pil_image_font.load_default()
  for position, index in enumerate(indices):
    left = (position % columns) * thumb
    top = (position // columns) * (thumb + LABEL_HEIGHT)
    sheet.paste(_thumbnail(sheet_run, index, thumb), (left, top))
    draw.text(
        (left + 2, top + thumb + 2), str(index), fill=_TEXT_COLOR, font=font
    )
  sheet.save(path, format='PNG')


def write_side_by_side(
    runs: Sequence[Run], indices: Sequence[int], path: str, thumb: int
) -> None:
  """Writes one row per image and one column per run, reference first.

  Args:
    runs: The runs, the reference first.
    indices: The images to show, in order.
    path: The PNG file to write.
    thumb: Side of a thumbnail in pixels.
  """
  pil_image = importlib.import_module('PIL.Image')
  pil_image_draw = importlib.import_module('PIL.ImageDraw')
  pil_image_font = importlib.import_module('PIL.ImageFont')

  characters_per_line = max(1, (thumb - 4) // _CHARACTER_WIDTH)
  headers = [
      _wrap(sheet_run.config_id, characters_per_line) for sheet_run in runs
  ]
  header_height = _LINE_HEIGHT * max(len(lines) for lines in headers) + 4
  image = pil_image.new(
      'RGB',
      (len(runs) * thumb, header_height + len(indices) * thumb),
      _BACKGROUND,
  )
  draw = pil_image_draw.Draw(image)
  font = pil_image_font.load_default()
  for column, (sheet_run, lines) in enumerate(zip(runs, headers)):
    for line_number, line in enumerate(lines):
      draw.text(
          (column * thumb + 2, 2 + line_number * _LINE_HEIGHT),
          line,
          fill=_TEXT_COLOR,
          font=font,
      )
    for row, index in enumerate(indices):
      image.paste(
          _thumbnail(sheet_run, index, thumb),
          (column * thumb, header_height + row * thumb),
      )
  image.save(path, format='PNG')


def run(args: argparse.Namespace) -> int:
  """Compares the runs named on the command line; returns the exit status."""
  reference = load_run(args.ref)
  tests = [load_run(run_dir) for run_dir in args.test]
  documents = [
      compare_runs(reference, test, args.include_warmup) for test in tests
  ]
  indices = [pair['index'] for pair in documents[0]['pairs']]
  if os.path.exists(args.out_dir) and not os.path.isdir(args.out_dir):
    raise NotADirectoryError(f'--out_dir {args.out_dir} is not a directory')
  os.makedirs(args.out_dir, exist_ok=True)
  used_names: set[str] = set()
  for test, document in zip(tests, documents):
    name = _unique_name(
        f'compare__{test.config_id}__vs__{reference.config_id}', used_names
    )
    path = os.path.join(args.out_dir, f'{name}.json')
    t2i_result.write_json_atomic(path, document)
    summary = document['summary']
    print(
        f'COMPARE {path} n={summary["n"]}'
        f' identical={summary["n_identical"]}'
        f' psnr_db_median={summary["psnr_db"]["median"]}'
        f' ssim_median={summary["ssim"]["median"]}'
    )
  used_names = set()
  for sheet_run in [reference] + tests:
    name = _unique_name(f'sheet__{sheet_run.config_id}', used_names)
    write_sheet(
        sheet_run,
        indices,
        os.path.join(args.out_dir, f'{name}.png'),
        args.thumb,
        args.columns,
    )
  write_side_by_side(
      [reference] + tests,
      indices,
      os.path.join(args.out_dir, 'side_by_side.png'),
      args.thumb,
  )
  return EXIT_OK


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2.

  Args:
    argv: Command-line arguments, or None to read `sys.argv[1:]`.

  Returns:
    The parsed arguments namespace.
  """
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('--ref', required=True, help='Reference run directory.')
  parser.add_argument(
      '--test',
      action='append',
      required=True,
      help='Run directory to compare with the reference; repeatable.',
  )
  parser.add_argument('--out_dir', required=True, help='Output directory.')
  parser.add_argument(
      '--include_warmup',
      action='store_true',
      help='Also compare the warm-up images.',
  )
  parser.add_argument(
      '--thumb', type=int, default=256, help='Thumbnail side in pixels.'
  )
  parser.add_argument(
      '--columns', type=int, default=4, help='Thumbnails per sheet row.'
  )
  args = parser.parse_args(argv)
  if args.thumb < 16 or args.columns < 1:
    parser.error('--thumb must be >= 16 and --columns >= 1')
  return args


def main(argv: Sequence[str] | None = None) -> int:
  """Command-line entry point.

  Args:
    argv: Command-line arguments, or None to read `sys.argv[1:]`.

  Returns:
    The exit status.
  """
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  try:
    return run(args)
  except NotComparableError as e:
    print(f'compare_images: not comparable: {e}', file=sys.stderr)
    return EXIT_NOT_COMPARABLE
  except OSError as e:
    # A file that cannot be read or an output that cannot be written.
    print(f'compare_images: error: {e}', file=sys.stderr)
    return EXIT_NOT_COMPARABLE


def _window_mean(values: Any) -> Any:
  """Mean over every 7x7 window that lies fully inside a 2-D array."""
  np = importlib.import_module('numpy')

  windows = np.lib.stride_tricks.sliding_window_view(
      values, (SSIM_WINDOW, SSIM_WINDOW)
  )
  return windows.mean(axis=(-1, -2))


def _check_same_inputs(reference: Run, test: Run) -> None:
  """Raises NotComparableError unless both runs generated the same thing."""
  for key in _CONFIG_KEYS:
    first = reference.result['config'][key]
    second = test.result['config'][key]
    if first != second:
      raise NotComparableError(
          f'{key} is {first} in {reference.run_dir} and {second} in'
          f' {test.run_dir}'
      )
  for name in ('prompts', 'latents'):
    first = reference.result['inputs'][name]['sha256']
    second = test.result['inputs'][name]['sha256']
    if first != second:
      raise NotComparableError(
          f'the {name} file differs: sha256 {first} in {reference.run_dir}'
          f' and {second} in {test.run_dir}'
      )


def _load_image(run_: Run, image: Mapping[str, Any]) -> Any:
  """Loads the PNG of an image record as a `(height, width, 3)` array."""
  np = importlib.import_module('numpy')

  path = os.path.join(run_.run_dir, image['png'])
  if not os.path.isfile(path):
    raise NotComparableError(f'{path}: the image file is missing')
  recorded = image['png_sha256']
  if recorded is not None and t2i_protocol.sha256_file(path) != recorded:
    raise NotComparableError(
        f'{path}: the file is not the one the run wrote (sha256 differs from'
        ' result.json)'
    )
  return np.asarray(_decode_rgb(path))


def _decode_rgb(path: str) -> Any:
  """Opens an image file as an RGB Pillow image.

  Args:
    path: The file.

  Returns:
    The decoded RGB Pillow image.

  Raises:
    NotComparableError: If the file cannot be read or is not an image Pillow
      can decode.
  """
  pil_image = importlib.import_module('PIL.Image')

  try:
    with pil_image.open(path) as png:
      return png.convert('RGB')
  # Pillow reports a damaged file with OSError, SyntaxError, ValueError and
  # others, depending on where the damage is.
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise NotComparableError(
        f'{path}: cannot be decoded as an image: {type(e).__name__}: {e}'
    ) from e


def _thumbnail(run_: Run, index: int, thumb: int) -> Any:
  """Returns image `index` of a run, resized to a square thumbnail."""
  image = run_.image(index)
  if image is None:
    raise NotComparableError(f'{run_.run_dir}: has no image {index}')
  path = os.path.join(run_.run_dir, image['png'])
  return _decode_rgb(path).resize((thumb, thumb))


def _run_record(run_: Run) -> dict[str, Any]:
  return {
      'config_id': run_.config_id,
      'run_id': run_.result['run']['run_id'],
      'result_path': run_.result_path,
      'result_sha256': run_.result_sha256,
  }


def _unique_name(name: str, used: set[str]) -> str:
  """Returns `name`, with `__2`, `__3`, ... appended if already used."""
  candidate = name
  number = 1
  while candidate in used:
    number += 1
    candidate = f'{name}__{number}'
  used.add(candidate)
  return candidate


def _wrap(text: str, width: int) -> list[str]:
  return [text[start : start + width] for start in range(0, len(text), width)]


if __name__ == '__main__':
  sys.exit(main())
