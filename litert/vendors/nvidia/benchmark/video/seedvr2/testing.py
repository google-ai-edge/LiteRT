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
"""Helpers shared by the tests of the SeedVR2 benchmark.

The tests run in two places that start a Python program differently: under
Bazel there can be no Python executable (`sys.executable` is None), so each fake
program in testdata/ is built as its own binary; in a copied tree the script
is run with the interpreter. `program_argv` is the only place that knows.

Standard library only (no NumPy, Pillow or torch).
"""

from collections.abc import Callable, Mapping, Sequence
import os
import struct
import sys
from typing import Any
import zlib

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))

# Small valid profile (5 frames, 16x16 -> 32x32) for fast unit tests.
TINY_PROFILE = protocol.make_profile(5, 16, 16, 32, 32)

_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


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


def noise_value(k: int, element: int) -> float:
  """Value of element `element` of slice `k` in `dit_noise_f32.npy`."""
  return k + (element % 1024) / 1024.0


def eps_value(k: int, element: int) -> float:
  """Value of element `element` of slice `k` in `vae_eps_f32.npy`."""
  return -1.0 - k - (element % 1024) / 1024.0


def write_rgb_png(
    path: str, height: int, width: int, rgb_bytes: bytes
) -> None:
  """Writes an 8-bit RGB PNG file using the standard library only.

  Args:
    path: Output PNG file path.
    height: Image height in pixels.
    width: Image width in pixels.
    rgb_bytes: Raw RGB pixels in row-major order, `height * width * 3` bytes.

  Raises:
    ValueError: If `rgb_bytes` does not match `height * width * 3`.
  """
  row_bytes = width * 3
  if len(rgb_bytes) != height * row_bytes:
    raise ValueError(
        f'{path}: got {len(rgb_bytes)} RGB bytes, expected {height * row_bytes}'
    )
  scanlines = bytearray()
  for row in range(height):
    scanlines.append(0)  # Filter type 0 (None).
    start = row * row_bytes
    scanlines.extend(rgb_bytes[start : start + row_bytes])
  ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  idat = zlib.compress(bytes(scanlines))
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, 'wb') as f:
    f.write(_PNG_SIGNATURE)
    f.write(_png_chunk(b'IHDR', ihdr))
    f.write(_png_chunk(b'IDAT', idat))
    f.write(_png_chunk(b'IEND', b''))


def write_inputs(
    directory: str,
    profile: protocol.Profile = TINY_PROFILE,
    k: int = protocol.DEFAULT_K,
    content_seed: int = 0,
    include_lr_pngs: bool = True,
) -> dict[str, Any]:
  """Writes a tiny verified inputs directory for tests (stdlib only).

  Creates all six `.npy` files required by `protocol.input_files`, optional
  `lr/frame_XXXX.png` images, and `inputs_manifest.json`. Values are
  deterministic, vary across frames and spatial coordinates (non-degenerate),
  and keep `input_f32 == input_u8 / 127.5 - 1.0`. Noise slice `s` holds
  `noise_value(s, e)` in `dit_noise_f32.npy` and `eps_value(s, e)` in
  `vae_eps_f32.npy`.

  Args:
    directory: Target inputs directory; created if missing.
    profile: Clip profile (defaults to `TINY_PROFILE`).
    k: Number of noise slices.
    content_seed: Content seed recorded in the manifest and mixed into pixels.
    include_lr_pngs: Whether to also write `lr/frame_XXXX.png` files and list
      them in the manifest.

  Returns:
    The written manifest dictionary (passes `protocol.verify_inputs`).
  """
  protocol.validate_profile(profile)
  os.makedirs(directory, exist_ok=True)
  frames = profile.frames
  height, width = profile.height, profile.width
  lr_height, lr_width = profile.lr_height, profile.lr_width

  reference_u8 = _clip_u8_bytes(frames, height, width, content_seed, offset=5)
  input_u8 = _clip_u8_bytes(frames, height, width, content_seed, offset=0)
  lr_u8 = _clip_u8_bytes(frames, lr_height, lr_width, content_seed, offset=2)
  input_f32 = _u8_to_f32_ncthw_bytes(input_u8, frames, height, width)

  lat_shape = protocol.latent_shape(profile)
  slice_elements = lat_shape[0] * lat_shape[1] * lat_shape[2] * lat_shape[3]
  dit_noise = _noise_bytes(k, slice_elements, noise_value)
  vae_eps = _noise_bytes(k, slice_elements, eps_value)

  payloads = {
      protocol.REFERENCE_U8_NAME: reference_u8,
      protocol.LR_U8_NAME: lr_u8,
      protocol.INPUT_U8_NAME: input_u8,
      protocol.INPUT_F32_NAME: input_f32,
      protocol.DIT_NOISE_NAME: dit_noise,
      protocol.VAE_EPS_NAME: vae_eps,
  }
  entries = []
  for spec in protocol.input_files(profile, k):
    path = protocol.file_path(directory, spec.file)
    protocol.write_npy(path, spec.descr, spec.shape, payloads[spec.file])
    entries.append(protocol.manifest_entry(directory, spec.file, spec.kind))

  if include_lr_pngs:
    frame_bytes = lr_height * lr_width * 3
    for frame in range(frames):
      name = protocol.lr_frame_name(frame)
      path = protocol.file_path(directory, name)
      start = frame * frame_bytes
      write_rgb_png(
          path, lr_height, lr_width, lr_u8[start : start + frame_bytes]
      )
      entries.append(
          protocol.manifest_entry(directory, name, protocol.KIND_LR_FRAME)
      )

  manifest = protocol.build_manifest(
      profile=profile,
      k=k,
      content_seed=content_seed,
      tools={'numpy': 'test', 'pillow': 'test'},
      entries=entries,
  )
  protocol.write_manifest(directory, manifest)
  return manifest


def make_result(
    backend: str = 'torch',
    mode: str = 'eager',
    variant: str | None = None,
    model: str = protocol.MODEL,
    profile: protocol.Profile | str = 't5_720p',
    env_name: str = 'ga',
    cache_state: str = 'none',
    num_warmup: int = 2,
    num_timed: int = 5,
    steps: int = protocol.FORMAL_STEPS,
    cfg_scale: float | None = 1.0,
    clip_ms: float = 100.0,
    init_ms: float = 5000.0,
    gpu_name: str = 'Fake GPU 9000',
    peak_minus_idle_mib: int = 15000,
    finished_utc: str = '2026-01-02T03:05:05Z',
    settings: Mapping[str, Any] | None = None,
    deviations: Sequence[str] = (),
) -> dict[str, Any]:
  """Builds a synthetic successful result that validates.

  Clip `i` spends 20 % of `clip_ms` in VAE encode, 50 % plus `i % 3` ms in
  DiT and 30 % in VAE decode; a warm-up clip takes ten times as long. Every
  other value is a fixed placeholder.

  Args:
    backend: 'torch' or 'litert'.
    mode: Mode of the backend, for example 'eager' or 'npu'.
    variant: Optional variant label.
    model: Model name.
    profile: Preset name in `protocol.PROFILES` or a `protocol.Profile`.
    env_name: Environment name.
    cache_state: 'cold', 'warm' or 'none'.
    num_warmup: Warm-up clips.
    num_timed: Timed clips.
    steps: Denoising steps.
    cfg_scale: Guidance scale recorded in config.
    clip_ms: Nominal time of a timed clip in milliseconds.
    init_ms: Total init time in milliseconds.
    gpu_name: Name of the GPU.
    peak_minus_idle_mib: Peak VRAM above idle.
    finished_utc: When the run finished.
    settings: Optional `config.settings` override; None uses formal defaults
      for `backend`.
    deviations: Deviation ids recorded in `config.deviations`.

  Returns:
    The result, as `result.load_result` would return it.
  """
  if isinstance(profile, str):
    resolved_profile = protocol.PROFILES[profile]
  else:
    resolved_profile = profile
  protocol.validate_profile(resolved_profile)

  result = result_lib.empty_result()
  config = result['config']
  if settings is not None:
    resolved_settings = dict(settings)
  elif backend == result_lib.BACKEND_TORCH:
    resolved_settings = {
        'offload': 'none',
        'vae_posterior': 'mode',
        'dit_weights': 'bf16',
        'color_fix': 'off',
        'rope_table': 'bounded',
    }
  else:
    resolved_settings = {'vae_posterior': 'mode'}
  config.update({
      'backend': backend,
      'mode': mode,
      'variant': variant,
      'model': model,
      'profile': resolved_profile.name,
      'frames': resolved_profile.frames,
      'height': resolved_profile.height,
      'width': resolved_profile.width,
      'lr_height': resolved_profile.lr_height,
      'lr_width': resolved_profile.lr_width,
      'steps': steps,
      'cfg_scale': cfg_scale,
      'batch': 1,
      'num_warmup': num_warmup,
      'num_timed': num_timed,
      'env_name': env_name,
      'cache_state': cache_state,
      'settings': resolved_settings,
      'deviations': list(deviations),
  })

  k = max(protocol.DEFAULT_K, num_warmup + num_timed)
  noise_shape = [k, *protocol.latent_shape(resolved_profile)]
  input_shape = [
      1,
      3,
      resolved_profile.frames,
      resolved_profile.height,
      resolved_profile.width,
  ]
  content_digest = (
      f'{resolved_profile.frames:02x}{resolved_profile.height:04x}'
      f'{resolved_profile.width:04x}'
      + '0' * 54
  )
  result['inputs'].update({
      'dir': f'/inputs/{resolved_profile.name}',
      'manifest_sha256': '11' * 32,
      'content_id': content_digest,
      'content_seed': 0,
      'k': k,
      'profile': protocol.profile_to_dict(resolved_profile),
      'files': {
          'input_f32': {
              'file': protocol.INPUT_F32_NAME,
              'sha256': '22' * 32,
              'shape': input_shape,
          },
          'dit_noise': {
              'file': protocol.DIT_NOISE_NAME,
              'sha256': '33' * 32,
              'shape': noise_shape,
          },
          'vae_eps': {
              'file': protocol.VAE_EPS_NAME,
              'sha256': '44' * 32,
              'shape': noise_shape,
          },
      },
  })

  config_id = protocol.config_id(
      backend,
      mode,
      variant,
      model,
      resolved_profile.name,
      env_name,
      cache_state,
  )
  result['run'].update({
      'run_id': f'run-{config_id}-{finished_utc}',
      'config_id': config_id,
      'input_fingerprint': result_lib.input_fingerprint(
          config, result['inputs']
      ),
      'script': f'bench_seedvr2_{backend}.py',
      'argv': [],
      'started_utc': '2026-01-02T03:04:05Z',
      'finished_utc': finished_utc,
      'hostname': 'testhost',
      'attempt': 1,
  })
  result['software'].update({
      'python': '3.12.0',
      'platform': 'Linux',
      'bench_files': {f'bench_seedvr2_{backend}.py': 'ab' * 32},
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

  is_torch = backend == result_lib.BACKEND_TORCH
  stage_peaks = (
      {'vae_encode': 4000.0, 'dit': 14000.0, 'vae_decode': 6000.0}
      if is_torch
      else None
  )
  for index in range(num_warmup + num_timed):
    scale = 10.0 if index < num_warmup else 1.0
    vae_encode_ms = scale * 0.2 * clip_ms
    dit_ms = scale * 0.5 * clip_ms + (index % 3)
    vae_decode_ms = scale * 0.3 * clip_ms
    total_ms = vae_encode_ms + dit_ms + vae_decode_ms
    result['clips'].append({
        'index': index,
        'kind': 'warmup' if index < num_warmup else 'timed',
        'seed': index,
        'noise_slice': index,
        'vae_encode_ms': vae_encode_ms,
        'dit_ms': dit_ms,
        'vae_decode_ms': vae_decode_ms,
        'total_ms': total_ms,
        'wall_ms': total_ms,
        'offload_ms': None,
        'postprocess_ms': 1.0,
        'write_ms': 5.0,
        'output': f'{result_lib.OUTPUTS_DIR}/clip_{index:03d}.npy',
        'output_sha256': f'{index + 1000:064x}',
        'pixel_stats': {
            'mean': 120.0,
            'std': 60.0,
            'min': 0,
            'max': 255,
            'finite': True,
        },
        'degenerate': False,
        'torch_stage_peaks_mib': dict(stage_peaks) if stage_peaks else None,
        'extra': {},
    })

  result['vram'].update({
      'method': 'nvidia-smi',
      'interval_ms': 100,
      'clock': 'nvidia-smi',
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
      'rate_ok': True,
      'bad_lines': 0,
      'samples_csv': result_lib.VRAM_CSV_NAME,
      'tracked_pids': [4242],
      'process_peak_mib': peak_minus_idle_mib - 100,
      'others_min_mib': 0,
      'others_max_mib': 0,
      'process_n_samples': 600,
      'process_samples_csv': result_lib.VRAM_PROCESS_CSV_NAME,
      'torch_max_memory_allocated_mib': (
          float(peak_minus_idle_mib - 200) if is_torch else None
      ),
      'torch_max_memory_reserved_mib': (
          float(peak_minus_idle_mib) if is_torch else None
      ),
      'torch_stage_peaks_mib': dict(stage_peaks) if stage_peaks else None,
  })
  if cache_state != result_lib.CACHE_NONE:
    result['cache'] = {
        'dir': '/cache/config',
        'state': cache_state,
        'files_before': [],
        'files_after': [{'path': 'runtime.cache', 'bytes': 12}],
    }
  result['status'] = result_lib.STATUS_OK
  result['summary'] = result_lib.expected_summary(result)
  return result


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
  crc = zlib.crc32(chunk_type)
  crc = zlib.crc32(data, crc) & 0xFFFFFFFF
  return (
      struct.pack('>I', len(data))
      + chunk_type
      + data
      + struct.pack('>I', crc)
  )


def _clip_u8_bytes(
    frames: int, height: int, width: int, seed: int, offset: int
) -> bytes:
  """Generates deterministic non-flat RGB uint8 bytes of shape `[T,H,W,3]`."""
  out = bytearray(frames * height * width * 3)
  pos = 0
  base = seed * 11 + offset
  for frame in range(frames):
    frame_base = base + frame * 37
    for row in range(height):
      row_base = frame_base + row * 13
      for col in range(width):
        pixel_base = row_base + col * 7
        out[pos] = pixel_base & 0xFF
        out[pos + 1] = (pixel_base + 61) & 0xFF
        out[pos + 2] = (pixel_base + 122) & 0xFF
        pos += 3
  return bytes(out)


def _u8_to_f32_ncthw_bytes(
    u8_bytes: bytes, frames: int, height: int, width: int
) -> bytes:
  """Converts `[T,H,W,3]` uint8 bytes to `[1,3,T,H,W]` `<f4` in `[-1, 1]`."""
  values = []
  frame_stride = height * width * 3
  row_stride = width * 3
  for channel in range(3):
    for frame in range(frames):
      frame_offset = frame * frame_stride
      for row in range(height):
        row_offset = frame_offset + row * row_stride + channel
        for col in range(width):
          values.append(u8_bytes[row_offset + col * 3] / 127.5 - 1.0)
  return struct.pack(f'<{len(values)}f', *values)


def _noise_bytes(
    k: int, slice_elements: int, value_fn: Callable[[int, int], float]
) -> bytes:
  values = []
  for slice_index in range(k):
    for element in range(slice_elements):
      values.append(value_fn(slice_index, element))
  return struct.pack(f'<{len(values)}f', *values)
