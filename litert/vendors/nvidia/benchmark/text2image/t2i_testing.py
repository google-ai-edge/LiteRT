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
"""Helpers shared by the tests of the text2image benchmark.

The tests run in two places that start a Python program differently: under
Bazel there can be no Python executable (`sys.executable` is None), so each fake
program in testdata/ is built as its own binary; in a copied tree the script
is run with the interpreter. `program_argv` is the only place that knows.
"""

import os
import sys
from typing import Any

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_PATH = os.path.join(_PACKAGE_DIR, 'prompts.txt')


def program_argv(name: str) -> list[str]:
  """Returns the argv prefix that runs testdata/<name>.py as a program.

  Args:
    name: Name of the fake program, for example 'fake_nvidia_smi'.

  Returns:
    The built binary `<package dir>/<name>` if it exists (under Bazel, from
    the `data` of the test); otherwise the interpreter followed by the script
    `<package dir>/testdata/<name>.py`.

  Raises:
    RuntimeError: If there is neither a built binary nor an interpreter.
  """
  # abspath, not realpath: under Bazel the package directory is a tree of
  # symlinks, and the built binary lives in that tree, not at their targets.
  binary = os.path.join(_PACKAGE_DIR, name)
  script = os.path.join(_PACKAGE_DIR, 'testdata', f'{name}.py')
  if os.path.isfile(binary):
    return [binary]
  if sys.executable:
    return [sys.executable, script]
  raise RuntimeError(
      f'cannot run the test program {name}: there is no built binary at'
      f' {binary} and no Python executable to run {script}'
  )


def latent_value(k: int, element: int) -> float:
  """Value of element `element` of slice `k` in files of `write_latents`."""
  return k + element / 1024.0


def write_latents(
    directory: str, height: int, width: int, k: int, manifest: bool = True
) -> str:
  """Writes a small initial latent file with known values for tests.

  Args:
    directory: Directory to write into; created if missing.
    height: Image height in pixels.
    width: Image width in pixels.
    k: Number of slices.
    manifest: Also write the latent manifest of the directory.

  Returns:
    The path of the file, named as `make_latents.py` names it. Element `e` of
    slice `s` (in C order within the slice) is `latent_value(s, e)`, exact in
    float32 for the sizes tests use.
  """
  os.makedirs(directory, exist_ok=True)
  grid_height, grid_width = t2i_protocol.latent_grid(height, width)
  slice_elements = t2i_protocol.LATENT_CHANNELS * grid_height * grid_width
  filename = t2i_protocol.latents_filename(height, width, k)
  path = os.path.join(directory, filename)
  values = []
  for index in range(k):
    for element in range(slice_elements):
      values.append(latent_value(index, element))
  t2i_protocol.write_npy_f4(
      path,
      (k, t2i_protocol.LATENT_CHANNELS, grid_height, grid_width),
      values,
  )
  if manifest:
    t2i_protocol.write_manifest(
        directory,
        [
            t2i_protocol.manifest_entry(
                directory, filename, 'random', height, width
            )
        ],
        {'generator': 't2i_testing.write_latents'},
    )
  return path


def make_result(
    backend: str = 'torch',
    mode: str = 'eager',
    variant: str | None = None,
    model: str = 'flux2-klein-4b',
    height: int = 256,
    max_sequence_length: int = 256,
    env_name: str = 'ga',
    cache_state: str = 'none',
    num_warmup: int = 2,
    num_timed: int = 10,
    steps: int = 4,
    guidance_scale: float | None = 1.0,
    image_ms: float = 100.0,
    init_ms: float = 5000.0,
    gpu_name: str = 'Fake GPU 9000',
    peak_minus_idle_mib: int = 15000,
    finished_utc: str = '2026-01-02T03:05:05Z',
) -> dict[str, Any]:
  """Builds a synthetic successful result that validates.

  Image `i` spends 10 % of `image_ms` in the text encoder, 20 % plus
  `i % 3` ms in each of the steps and 10 % in the VAE; a warm-up image takes
  ten times as long. Every other value is a fixed placeholder.

  Args:
    backend: 'torch' or 'litert'.
    mode: Mode of the backend.
    variant: Optional variant label.
    model: Model name.
    height: Image side in pixels (the image is square).
    max_sequence_length: Text length.
    env_name: Environment name.
    cache_state: 'cold', 'warm' or 'none'.
    num_warmup: Warm-up images.
    num_timed: Timed images.
    steps: Denoising steps.
    guidance_scale: Guidance scale recorded in config (None for FLUX.3).
    image_ms: Nominal time of a timed image with 4 steps.
    init_ms: Total init time.
    gpu_name: Name of the GPU.
    peak_minus_idle_mib: Peak VRAM above idle.
    finished_utc: When the run finished.

  Returns:
    The result, as `t2i_result.load_result` would return it.
  """
  result = t2i_result.empty_result()
  config = result['config']
  config.update({
      'backend': backend,
      'mode': mode,
      'variant': variant,
      'model': model,
      'height': height,
      'width': height,
      'batch': 1,
      'steps': steps,
      'guidance_scale': guidance_scale,
      'max_sequence_length': max_sequence_length,
      'num_warmup': num_warmup,
      'num_timed': num_timed,
      'cache_state': cache_state,
      'env_name': env_name,
  })
  grid = height // t2i_protocol.LATENT_DOWNSCALE
  result['inputs'].update({
      'prompts': {
          'path': '/inputs/prompts.txt',
          'sha256': t2i_protocol.PROMPTS_SHA256,
          'count': t2i_protocol.NUM_PROMPTS,
      },
      'latents': {
          'path': f'/inputs/init_latents_h{height}_w{height}_k16.npy',
          'sha256': f'{height:064x}',
          'shape': [16, t2i_protocol.LATENT_CHANNELS, grid, grid],
          'k': 16,
      },
      'model': {'name': model},
  })
  config_id = t2i_protocol.config_id(
      backend,
      mode,
      variant,
      model,
      height,
      height,
      max_sequence_length,
      env_name,
      cache_state,
  )
  result['run'].update({
      'run_id': f'run-{config_id}-{finished_utc}',
      'config_id': config_id,
      'input_fingerprint': t2i_result.input_fingerprint(
          config, result['inputs']
      ),
      'script': f'bench_{backend}.py',
      'argv': [],
      'started_utc': '2026-01-02T03:04:05Z',
      'finished_utc': finished_utc,
      'hostname': 'testhost',
      'attempt': 1,
  })
  result['software'].update({
      'python': '3.12.0',
      'platform': 'Linux',
      'bench_files': {'bench_torch.py': 'ab' * 32, 'prompts.txt': 'cd' * 32},
  })
  result['gpu'].update({
      'index': 0,
      'name': gpu_name,
      'driver_version': '000.00.00',
      'memory_total_mib': 24564,
      'start': {'memory_used_mib': 500, 'compute_apps': []},
      'end': {'memory_used_mib': 500, 'compute_apps': []},
  })
  result['init'].update({'total_ms': init_ms})
  for index in range(num_warmup + num_timed):
    scale = 10.0 if index < num_warmup else 1.0
    step_ms = [scale * (0.2 * image_ms) + index % 3 for _ in range(steps)]
    text_ms = scale * 0.1 * image_ms
    vae_ms = scale * 0.1 * image_ms
    result['images'].append({
        'index': index,
        'kind': 'warmup' if index < num_warmup else 'timed',
        'seed': index,
        'prompt_index': index % t2i_protocol.NUM_PROMPTS,
        'prompt_sha256': f'{index:064x}',
        'latent_slice': index,
        'text_encode_ms': text_ms,
        'denoise_step_ms': step_ms,
        'vae_decode_ms': vae_ms,
        'total_ms': text_ms + sum(step_ms) + vae_ms,
        'postprocess_ms': 1.0,
        'png_ms': 10.0,
        'png': f'images/img_{index:03d}.png',
        'png_sha256': f'{index + 1000:064x}',
        'pixel_stats': {
            'mean': 120.0,
            'std': 60.0,
            'min': 0,
            'max': 255,
            'finite': True,
        },
        'degenerate': False,
    })
  result['vram'].update({
      'method': 'nvidia-smi',
      'interval_ms': 100,
      'idle_mib': 500,
      'peak_mib': 500 + peak_minus_idle_mib,
      'peak_minus_idle_mib': peak_minus_idle_mib,
      'peak_init_minus_idle_mib': peak_minus_idle_mib - 500,
      'peak_generate_minus_idle_mib': peak_minus_idle_mib,
      'idle_utilization_pct_max': 0,
      'n_samples': 600,
      'achieved_hz': 9.9,
      'max_gap_ms': 130.0,
      'max_recv_gap_ms': 130.0,
      'clock': 'nvidia-smi',
      'rate_ok': True,
      'bad_lines': 0,
      'samples_csv': 'vram_samples.csv',
      'tracked_pids': [4242],
      'process_peak_mib': peak_minus_idle_mib - 100,
      'others_min_mib': 0,
      'others_max_mib': 0,
      'process_n_samples': 600,
      'process_samples_csv': 'vram_process_samples.csv',
  })
  if cache_state != t2i_result.CACHE_NONE:
    result['cache'] = {
        'dir': '/cache/config',
        'state': cache_state,
        'files_before': [],
        'files_after': [{'path': 'runtime.cache', 'bytes': 12}],
    }
  result['status'] = t2i_result.STATUS_OK
  result['summary'] = t2i_result.expected_summary(result)
  return result
